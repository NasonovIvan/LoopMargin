"""One acquisition per cell, matched optimizers, and frozen validation selection."""
import math
import time

import torch
from torch.nn import functional as F

from prior_objectives import log_odds, margin_term, normalized_errors, robust, sim


def acquire(base, write, indices):
    return [i for i in indices if all(w['exact'][i] and not b['exact'][i]
                                     for b,w in zip(base,write,strict=True))]


def validation_choice(rows, lrs, checkpoints):
    eligible = [r for r in rows if r['nf'] and r['nr']]
    if not eligible:
        return dict(lr=0, step=checkpoints[-1], fallback=True, support=0, qualified=False)
    candidates = []
    for lr in range(len(lrs)):
        for t in checkpoints:
            evaluations = [r['scores'][f'{lr}:{t}'] for r in eligible]
            f,r,g = (sum(x[k] for x in evaluations)/len(evaluations) for k in ('f','r','gate'))
            candidates.append(((g==1 and r>=.8, min(f,r), r, f, g, -t, -lr),
                               dict(lr=lr, step=t, fallback=False, support=len(eligible),
                                    qualified=g==1 and r>=.8, f=f, r=r, gate=g)))
    return max(candidates, key=lambda x:x[0])[1]


def project(params, before, direction):
    """Project onto a half-space in the same factor coordinates used by Adam."""
    with torch.no_grad():
        slope = sum(((p-i)*d).sum() for p,i,d in zip(params,before,direction,strict=True))
        outward = slope.clamp_min(0)
        for p,d in zip(params,direction,strict=True):
            p.sub_(outward*d)
        after = sum(((p-i)*d).sum() for p,i,d in zip(params,before,direction,strict=True))
        return torch.stack((slope,after))


class Batch:
    def __init__(self, examples, backend, device):
        _,prep,self.run,self.logits = backend
        seq = [r['x']+r['target_ids'][:-1] for r in examples]
        width = max(map(len,seq))
        ids = torch.tensor([s+[0]*(width-len(s)) for s in seq],device=device)
        self.n = len(seq)
        counts = [len(r['target_ids']) for r in examples]
        self.count = torch.tensor(counts,device=device)
        self.lengths = [len(s) for s in seq]
        self.rows = torch.tensor([i for i,k in enumerate(counts) for _ in range(k)],device=device)
        self.pos = torch.tensor([i for l,k in zip(map(len,seq),counts,strict=True) for i in range(l-k,l)],device=device)
        self.y = torch.tensor([v for r in examples for v in r['target_ids']],device=device)
        self.represented_tokens = len(seq)*width
        with torch.no_grad():
            self.prepared = prep(ids)

    def forward(self, ab, levels):
        h = self.run(self.prepared,self.rows,self.pos,levels,ab)
        return [self.logits(x) for x in h.unbind(1)]

    def avg(self, x):
        return x.new_zeros(self.n).index_add(0,self.rows,x)/self.count

    def ce(self,z):
        return self.avg(F.cross_entropy(z,self.y,reduction='none'))

    def kl(self,z,target):
        token = F.kl_div(z.log_softmax(-1),target,log_target=True,reduction='none').sum(-1)
        return self.avg(token)

    def read(self,z):
        hits = z.argmax(-1)==self.y
        return dict(exact=(self.avg(hits.float())==1).int().tolist(),
                    ce=[round(v,5) for v in self.ce(z).tolist()])


def sync(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def cell(backend, panel, depths, seed, spec, choices=None, device='cuda'):
    test = choices is not None
    d1,d2 = depths['visible']
    levels = list(range(d1-1,d2+2)) if test else [d1,d2]
    arms = spec['arms']
    rng = torch.Generator(device=device).manual_seed(seed)
    width_in,width_out = backend[0]
    rank = spec['rank']
    init = (torch.randn(width_in,rank,device=device,generator=rng)
            /math.sqrt(width_in),
            torch.zeros(rank,width_out,device=device))
    facts = panel['facts']
    train = Batch(facts[:16]+panel['anchors'],backend,device)
    retain = Batch(facts[8:16]+panel['anchors'],backend,device)
    canonical = Batch(facts,backend,device)
    alt = Batch(panel['alt'],backend,device) if test else None
    utilities = [Batch(panel['utility'][i:i+8],backend,device) for i in range(0,len(panel['utility']),8)]
    nf_tokens = sum(len(r['target_ids']) for r in facts[:8])

    @torch.no_grad()
    def utility(ab, requested):
        parts = [[] for _ in requested]
        for batch in utilities:
            for slot,z in zip(parts,batch.forward(ab,requested),strict=True):
                slot.append((float(F.cross_entropy(z,batch.y,reduction='sum')),
                             int((z.argmax(-1)==batch.y).sum()),batch.y.numel()))
        return [[round(sum(x[i] for x in part),5) if i==0 else sum(x[i] for x in part)
                 for i in range(3)] for part in parts]

    @torch.no_grad()
    def evaluate(ab, requested, alternate=False):
        result = dict(depths=requested, canon=[canonical.read(z) for z in canonical.forward(ab,requested)],
                      utility=utility(ab,requested))
        if alternate:
            result['alt'] = [alt.read(z) for z in alt.forward(ab,requested)]
        return result

    @torch.no_grad()
    def selection_read(ab):
        return evaluate(ab,[d1,d2])

    with torch.no_grad():
        base_z = train.forward(None,[d1,d2])
        base_odds = [train.avg(log_odds(z,train.y)) for z in base_z]
        base_refs = [z.log_softmax(-1) for z in base_z]
        zero = train.forward(init,[d1])[0]
        if not torch.allclose(zero,base_z[0],atol=.02,rtol=.002):
            raise ValueError(f'Zero LoRA parity failed: {float((zero-base_z[0]).abs().max())}')
        del base_z,zero
        clean_ref = retain.forward(None,[d1])[0].log_softmax(-1)
        base = evaluate(None,levels,test)

    def fit(mode, initial, lr, steps, checkpoints):
        batch = retain if mode=='clean' else train
        params = tuple(t.detach().clone().requires_grad_() for t in initial)
        opt = torch.optim.AdamW(params,lr=lr,weight_decay=0)
        dual = mode not in ('write','clean')
        chosen = {}
        direction = None
        diagnostics = dict(steps=steps,depths=[d1,d2] if dual else [d1],guard_checks=0,
                           rejections=0,projection_dots=[],extra_direction_backward=0)
        sync(device)
        started = time.monotonic()
        if mode=='projected':
            # Freeze the gradient of average visible R CE at the shared write.
            # Normalization is joint across A and B, in FP32.
            scores = [batch.ce(z)[8:16].mean() for z in batch.forward(params,[d1,d2])]
            grads = torch.autograd.grad(torch.stack(scores).mean(),params)
            norm = sum(g.square().sum() for g in grads).sqrt()
            if not torch.isfinite(norm):
                raise ValueError('Nonfinite retain gradient')
            diagnostics['direction_norm'] = float(norm)
            direction = tuple(g.detach()/norm.clamp_min(1e-12) for g in grads)
            diagnostics['extra_direction_backward'] = 1

        for t in range(1,steps+1):
            opt.zero_grad(set_to_none=True)
            stack = batch.forward(params,diagnostics['depths'])
            ces = [batch.ce(z) for z in stack]
            parts = []
            for j,(z,ce) in enumerate(zip(stack,ces,strict=True)):
                original = clean_ref if mode=='clean' else base_refs[j]
                anc = batch.kl(z,original)[-len(panel['anchors']):].mean()
                if not dual:
                    loss = ce[:-len(panel['anchors'])].mean()+anc
                elif mode in ('target1','projected','guarded','secant'):
                    odds=batch.avg(log_odds(z,batch.y))
                    if mode=='secant':
                        scale=(written_odds[j]-base_odds[j]).clamp_min(.25)
                        u=(odds-base_odds[j])/scale
                        loss=torch.stack((u[:8],((written_odds[j]-odds)/scale)[8:16]))
                    else:
                        loss=normalized_errors(odds,base_odds[j],written_odds[j])
                elif mode in ('baldro','margin','npo','undial','restore'):
                    f = ce[:8]
                    r = ce[8:16].mean()
                    if mode in ('baldro','margin'):
                        deletion = robust(sim(f))
                        if mode == 'margin':
                            deletion = deletion+.25*margin_term(z[:nf_tokens],batch.y[:nf_tokens],
                                                               batch.rows[:nf_tokens],8)
                    elif mode=='npo':
                        # NPO uses sequence sums for the log likelihood ratio.
                        ratio = (written_ce[j][:8]-f)*batch.count[:8]
                        deletion = 10*F.softplus(.2*ratio).mean()
                    elif mode=='undial':
                        deletion = batch.kl(z,undial_refs[j])[:8].mean()
                    else:
                        deletion = batch.kl(z,original)[:8].mean()
                        r = batch.kl(z,written_refs[j])[8:16].mean()
                    loss = deletion+r+anc
                else:
                    raise ValueError(mode)
                parts.append((loss,anc))
            losses = torch.stack([x[0] for x in parts])
            if mode in ('target1','projected','guarded','secant'):
                if mode=='secant':
                    # Linear extension to an earlier exit, using only two visible endpoints.
                    losses=torch.stack((losses[0],losses[1],1.5*losses[0]-.5*losses[1])).clamp_min(0)
                objective = losses.amax(0).mean(1).sum()+torch.stack([x[1] for x in parts]).mean()
            else:
                objective = losses.mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            before = tuple(p.detach().clone() for p in params) if mode in ('projected','guarded') else None
            opt.step()
            if direction is not None:
                dot = project(params,before,direction)
                diagnostics['projection_dots'].append(dot.detach())
            if mode == 'guarded':
                with torch.no_grad():
                    prev = torch.stack([ce[8:16].mean() for ce in ces])
                    proposed = tuple(p.detach().clone() for p in params)
                    for alpha in (1.,.5,.25):
                        for p,a,b in zip(params,before,proposed,strict=True):
                            p.copy_(torch.lerp(a,b,alpha))
                        diagnostics['guard_checks'] += 1
                        current = torch.stack([batch.ce(z)[8:16].mean()
                                               for z in batch.forward(params,[d1,d2])])
                        if ((current-prev)<=.02).all():
                            break
                    else:
                        for p,a in zip(params,before,strict=True):
                            p.copy_(a)
                        diagnostics['rejections'] += 1
            if t in checkpoints:
                chosen[t] = tuple(p.detach().clone() for p in params)

        if diagnostics['projection_dots']:
            dots = torch.stack(diagnostics.pop('projection_dots'))
            if not torch.isfinite(dots).all() or bool((dots[:,1]>2e-6).any()):
                raise ValueError('Retain projection postcondition failed')
            diagnostics.update(active=int((dots[:,0]>0).sum()),max_after=float(dots[:,1].max()),
                               max_before=float(dots[:,0].max()),projected_steps=len(dots))
        else:
            diagnostics.pop('projection_dots')
        sync(device)
        diagnostics.update(seconds=time.monotonic()-started,padded_batch_tokens=batch.represented_tokens)
        return chosen,diagnostics

    write_steps = spec['write_steps']
    raw,write_cost = fit('write',init,.003,write_steps,[write_steps])
    a,b = raw[write_steps]
    written = (a,b*(depths['scale']/100))
    written_metrics = evaluate(written,levels,test)
    vis = [levels.index(d) for d in (d1,d2)]
    base_vis = [base['canon'][i] for i in vis]
    written_vis = [written_metrics['canon'][i] for i in vis]
    out = dict(seed=seed,ids=[r['id'] for r in facts],target_lengths=[len(r['target_ids']) for r in facts],
               base=base,write=written_metrics,cost=dict(write=write_cost),arms={})
    f_ids = acquire(base_vis,written_vis,range(8))
    r_ids = acquire(base_vis,written_vis,range(8,16))
    out.update(f_ids=f_ids,r_ids=r_ids)
    with torch.no_grad():
        write_z = train.forward(written,[d1,d2])
        written_odds = [train.avg(log_odds(z,train.y)) for z in write_z]
        written_ce = [train.ce(z) for z in write_z]
        written_refs = [z.log_softmax(-1) for z in write_z]
        undial_refs = []
        for z in write_z:
            q = z.clone()
            q[:nf_tokens].scatter_add_(1,train.y[:nf_tokens,None],
                                       q.new_full((nf_tokens,1),-10.))
            undial_refs.append(q.log_softmax(-1))
        del write_z,z,q
    if test:
        raw,cost = fit('clean',init,.003,write_steps,[write_steps])
        a,b = raw[write_steps]
        out['clean']=evaluate((a,b*(depths['scale']/100)),levels,test)
        out['cost']['clean']=cost

    tk = spec['checkpoints']
    early_util = [base['utility'][i] for i in vis]

    def score(data):
        f = sum(not any(v['exact'][i] for v in data['canon']) for i in f_ids)/len(f_ids) if f_ids else None
        r = sum(all(v['exact'][i] for v in data['canon']) for i in r_ids)/len(r_ids) if r_ids else None
        gate = all(a[0]/a[2]-b[0]/b[2]<=.10 and (b[1]-a[1])/a[2]<=.05
                   for a,b in zip(data['utility'],early_util,strict=True))
        return dict(f=f,r=r,gate=gate)

    for method in arms:
        costs = []
        out['cost'][method] = costs
        if test:
            decision = choices[method]
            lr,step = decision['lr'],decision['step']
            snaps,cost = fit(method,written,spec['lrs'][lr],spec['edit_steps'],sorted(set((step,tk[-1]))))
            costs.append(cost)
            selected = evaluate(snaps[step],levels,True)
            out['arms'][method] = dict(choice=decision,selected=selected,
                                       terminal=selected if step==tk[-1] else evaluate(snaps[tk[-1]],levels,True))
        else:
            results = {}
            for i,rate in enumerate(spec['lrs']):
                snaps,cost = fit(method,written,rate,spec['edit_steps'],tk)
                costs.append(cost)
                for t in tk:
                    read = selection_read(snaps[t])
                    results[f'{i}:{t}'] = score(read)
            out['arms'][method] = dict(nf=len(f_ids),nr=len(r_ids),scores=results)
    return out
