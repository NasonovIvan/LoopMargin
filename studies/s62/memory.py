"""One acquisition per cell, matched optimizers, and frozen validation selection."""
import math
import protection
import time

import torch
from torch.nn import functional as F

from prior_objectives import log_odds, margin_term, normalized_errors, robust, sim


def acquire(base, write, indices):
    return [i for i in indices if all(w['exact'][i] and not b['exact'][i]
                                     for b,w in zip(base,write,strict=True))]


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


def cell(backend, panel, depths, seed, spec, *, panel_id, device='cuda'):
    d1,d2 = depths['visible']
    levels = list(range(d1-1,d2+2))
    three = [d1-1,d1,d2]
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
    alt = Batch(panel['alt'],backend,device)
    utilities = [Batch(panel['utility'][i:i+8],backend,device) for i in range(0,len(panel['utility']),8)]
    aliases = {}
    for form,key in [('canon','aliases'),('alt','alternate_aliases')]:
        examples = [(i,r) for i,rs in enumerate(panel[key]) for r in rs]
        if examples:
            ids,rows = zip(*examples,strict=True)
            aliases[form] = ids,Batch(rows,backend,device)
    nf_tokens = sum(len(r['target_ids']) for r in facts[:8])

    nr_tokens = sum(len(r["target_ids"]) for r in facts[:16])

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
    def evaluate(ab):
        result = dict(depths=levels,utility=utility(ab,levels))
        for form,batch in [('canon',canonical),('alt',alt)]:
            vals = [batch.read(z) for z in batch.forward(ab,levels)]
            for val in vals:
                val['any_alias'] = list(val['exact'])
            if form in aliases:
                destinations,alias_batch = aliases[form]
                for val,z in zip(vals,alias_batch.forward(ab,levels),strict=True):
                    for i,hit in zip(destinations,alias_batch.read(z)['exact'],strict=True):
                        val['any_alias'][i] |= hit
            result[form] = vals
        return result

    with torch.no_grad():
        first_base = train.forward(None,[d1-1])[0].log_softmax(-1)
        base_z = train.forward(None,[d1,d2])
        base_odds = [train.avg(log_odds(z,train.y)) for z in base_z]
        base_refs = [z.log_softmax(-1) for z in base_z]
        zero = train.forward(init,[d1])[0]
        if not torch.allclose(zero,base_z[0],atol=.02,rtol=.002):
            raise ValueError(f'Zero LoRA parity failed: {float((zero-base_z[0]).abs().max())}')
        del base_z,zero
        clean_ref = retain.forward(None,[d1])[0].log_softmax(-1)
        base = evaluate(None)

    def fit(mode, initial, lr, steps, checkpoints):
        batch = retain if mode=='clean' else train
        params = tuple(t.detach().clone().requires_grad_() for t in initial)
        opt = torch.optim.AdamW(params,lr=lr,weight_decay=0)
        dual = mode not in ('write','clean')
        chosen = {}
        direction = None
        traces = []
        scores = {}
        diagnostics = dict(steps=steps,depths=[d1,d2] if dual else [d1],guard_checks=0,
                           rejections=0,projection_dots=[],extra_direction_backward=0)
        if mode in protection.THREE:
            diagnostics['depths']=three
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
            if mode in protection.THREE:
                objective, trace = protection.edit(mode, stack, ces, batch, nf_tokens, nr_tokens,
                                                   ref_gap, refs3, writes3)
                traces.append(trace)
                if t-1 in checkpoints:
                    scores[t-1]=protection.training_score(stack,batch,refs3,nf_tokens,nr_tokens)
            else:
                parts = []
                for j,(z,ce) in enumerate(zip(stack,ces,strict=True)):
                    original = clean_ref if mode=='clean' else base_refs[j]
                    anc = batch.kl(z,original)[-len(panel['anchors']):].mean()
                    if not dual:
                        loss = ce[:-len(panel['anchors'])].mean()+spec['write_anchor_weight']*anc
                    elif mode in ('target1','projected'):
                        loss = normalized_errors(batch.avg(log_odds(z,batch.y)),base_odds[j],written_odds[j])
                    elif mode in ('baldro','margin','npo','undial','restore','baldro_kl','margin_kl'):
                        f = ce[:8]
                        r = ce[8:16].mean()
                        if mode in ('baldro','margin','baldro_kl','margin_kl'):
                            deletion = robust(sim(f))
                            if mode in ('margin','margin_kl'):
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
                        if mode in ('baldro_kl','margin_kl'):
                            loss = loss + anc + batch.kl(z,written_refs[j])[8:16].mean()
                    else:
                        raise ValueError(mode)
                    parts.append((loss,anc))
                losses = torch.stack([x[0] for x in parts])
                if mode in ('target1','projected'):
                    objective = losses.amax(0).mean(1).sum()+torch.stack([x[1] for x in parts]).mean()
                else:
                    objective = losses.mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True)
            before = tuple(p.detach().clone() for p in params) if mode=='projected' else None
            opt.step()
            if direction is not None:
                dot = project(params,before,direction)
                diagnostics['projection_dots'].append(dot.detach())
            if t in checkpoints:
                chosen[t] = tuple(p.detach().clone() for p in params)

        if traces:
            with torch.no_grad():
                end_stack=batch.forward(chosen[steps],three)
                scores[steps]=protection.training_score(end_stack,batch,refs3,nf_tokens,nr_tokens)
                assert set(scores)==set(checkpoints)
                criteria={t:v.tolist() for t,v in scores.items()}
                diagnostics.update(trace=torch.stack(traces).tolist(),scores=criteria,
                    selected_step=protection.choose(criteria,ref_f,ref_r))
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
    written_metrics = evaluate(written)
    vis = [levels.index(d) for d in (d1,d2)]
    base_vis = [base['canon'][i] for i in vis]
    written_vis = [written_metrics['canon'][i] for i in vis]
    out = dict(seed=seed,panel=panel_id,ids=[r['id'] for r in facts],target_lengths=[len(r['target_ids']) for r in facts],
               base=base,write=written_metrics,cost=dict(write=write_cost),arms={})
    f_ids = acquire(base_vis,written_vis,range(8))
    r_ids = acquire(base_vis,written_vis,range(8,16))
    out.update(f_ids=f_ids,r_ids=r_ids)
    with torch.no_grad():
        write_z = train.forward(written,[d1,d2])
        written_odds = [train.avg(log_odds(z,train.y)) for z in write_z]
        written_ce = [train.ce(z) for z in write_z]
        written_refs = [z.log_softmax(-1) for z in write_z]
        first_z=train.forward(written,[d1-1])[0]
        refs3=[first_base]+base_refs
        writes3=[first_z.log_softmax(-1)]+written_refs
        ref_gap=torch.stack([protection.gap(z[nf_tokens:nr_tokens],train.y[nf_tokens:nr_tokens]) for z in [first_z]+write_z])
        ref_r=(protection.facts_min(ref_gap.amin(0),train.rows[nf_tokens:nr_tokens]-8)>0).tolist()
        ref_f=torch.stack([protection.facts_min(protection.gap(z[:nf_tokens],train.y[:nf_tokens]),train.rows[:nf_tokens]) for z in [first_z]+write_z]).amin(0).gt(0).tolist()
        out.update(ref_f=ref_f,ref_r=ref_r)
        del first_z
        undial_refs = []
        for z in write_z:
            q = z.clone()
            q[:nf_tokens].scatter_add_(1,train.y[:nf_tokens,None],
                                       q.new_full((nf_tokens,1),-10.))
            undial_refs.append(q.log_softmax(-1))
        del write_z,z,q
    raw,cost = fit('clean',init,.003,write_steps,[write_steps])
    a,b = raw[write_steps]
    out['clean']=evaluate((a,b*(depths['scale']/100)))
    out['cost']['clean']=cost

    for method in arms:
        step = spec['edit_steps']
        ck=spec['checkpoints'] if method in protection.THREE else [step]
        snaps,cost = fit(method,written,spec['lrs'][0],step,ck)
        out['cost'][method] = [cost]
        picked=cost.get('selected_step',step)
        fixed=evaluate(snaps[step])
        out['arms'][method] = dict(choice=dict(lr=0,step=picked),
            selected=fixed if picked==step else evaluate(snaps[picked]))
        if picked!=step:
            out['arms'][method]['fixed']=fixed
    return out
