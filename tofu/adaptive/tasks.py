"""Recurrent TOFU evaluation, ground-truth likelihoods and separate free generations."""
from pathlib import Path
import math,random,json,time
import torch
from torch.nn import functional as F
from runtime import ROOT, OUT, DEVICE
from panels import read_panel
from backend import network
from memory import Batch,sync
from prior_objectives import sim,robust,margin_term
import variants,adaptive
def micro(data,n):
    for i in range(0,len(data),n):yield data[i:i+n]
def shuffled(rows,seed):
    z=list(rows);random.Random(seed).shuffle(z);return z
def update(loss):
    if not torch.isfinite(loss):raise ValueError('nonfinite loss')
    loss.backward()
def start(initial,lr):
    ab=tuple(v.detach().clone().requires_grad_() for v in initial)
    return ab,torch.optim.AdamW(ab,lr=lr,weight_decay=0)
def finish(ab,opt):
    torch.nn.utils.clip_grad_norm_(ab,1.,error_if_nonfinite=True)
    opt.step();opt.zero_grad(set_to_none=True)
def train(net,rows,initial,d,spec,device,log):
    ab,opt=start(initial,spec['lr'])
    tic=time.monotonic();n=0
    for epoch in range(spec['epochs']):
        for group in micro(shuffled(rows,spec['seed']+epoch),spec['batch']):
            for small in micro(group,2):
                b=Batch(small,net,device)
                update(b.ce(b.forward(ab,[d])[0]).sum()/len(group))
            finish(ab,opt);n+=1
        print('LLTRAIN',log,epoch+1,n,flush=True)
    sync(device)
    return tuple(x.detach() for x in ab),dict(steps=n,seconds=time.monotonic()-tic)
def edit(net,initial,Fset,Rset,controls,d,spec,mode,device):
    ab,opt=start(initial,spec['lr'])
    tic=time.monotonic()
    levels=[d-1,d,d+2];n=0;trace=[]
    assert mode in (*adaptive.MODES,"margin3","mean","retain_only")
    rng=random.Random(spec['seed']+len(Fset))
    groups=list(micro(shuffled(Fset,spec['seed']+11),8))
    if mode in adaptive.MODES:
        gates=adaptive.prepare(mode,groups,initial,levels,net,device,spec['seed'])
    for step,group in enumerate(groups):
        assert len(group)==8
        b=Batch(group,net,device)
        if mode!='retain_only':
            if mode in adaptive.MODES:
                w=gates[step]
                assert w.shape==(3,8) and not w.requires_grad
                assert ((w>=0)&(w<=1)).all()
                trace.append(dict(ids=[x['id'] for x in group],weights=w.cpu().tolist()))
            for j,depth in enumerate(levels):
                z=b.forward(ab,[depth])[0]
                loss=robust(sim(b.ce(z)))
                if mode=='margin3':pen=margin_term(z,b.y,b.rows,8)
                elif mode=='mean':pen=variants.penalty(mode,z,b.y,b.rows)
                else:pen=adaptive.mixed(z,b.y,b.rows,w[j])
                update((loss+.25*pen)/3)
                del z,loss,pen
        for anchor,part in [(False,rng.sample(Rset,8)),(True,controls['anchors'])]:
            for small in micro(part,2 if not anchor else 8):
                r=Batch(small,net,device)
                for depth in levels:
                    extra=True
                    if anchor or extra:
                        with torch.no_grad():ref=r.forward(None if anchor else initial,[depth])[0].log_softmax(-1)
                    z=r.forward(ab,[depth])[0]
                    if anchor:loss=(2 if extra else 1)*r.kl(z,ref)
                    else:
                        loss=r.ce(z)
                        if extra:loss=loss+r.kl(z,ref)
                    update(loss.sum()/(3*len(part)))
                    del z,loss
        finish(ab,opt);n+=1
    sync(device)
    return tuple(x.detach() for x in ab),dict(steps=n,seconds=time.monotonic()-tic,gate_trace=trace)
@torch.no_grad()
def score(net,ab,rows,levels,device):
    # Per QA, per depth: mean gold NLL, fraction of gold tokens correct, exact match.
    result=[]
    for group in micro(rows,8):
        b=Batch(group,net,device)
        h=b.run(b.prepared,b.rows,b.pos,levels,ab)
        cols=[]
        for x in h.unbind(1):
            z=b.logits(x)
            hit=b.avg((z.argmax(-1)==b.y).float())
            cols.append(torch.stack([b.ce(z),hit,(hit==1).float()],-1))
            del z
        a=torch.stack(cols,1)
        if not torch.isfinite(a).all():raise ValueError('unstable evaluation')
        result.extend(a.cpu().tolist())
    return result
@torch.no_grad()
def generate(net,ab,rows,depth,device,n=32):
    # Left alignment, causal masks, no reading the gold continuation.
    result=[]
    for group in micro(rows,8):
        seqs=[r['x'][:] for r in group]
        for j in range(n):
            pos=torch.tensor([len(x)-1 for x in seqs],device=device)
            width=max(map(len,seqs))
            ids=torch.tensor([x+[0]*(width-len(x)) for x in seqs],device=device)
            _,prep,forward,head=net
            h=forward(prep(ids),torch.arange(len(seqs),device=device),pos,[depth],ab)
            for x,v in zip(seqs,head(h[:,0]).argmax(-1).tolist()):x.append(v)
        for r,v in zip(group,seqs):
            pred=v[-n:];target=r['target_ids'][:n]
            dp=[0]*(len(target)+1)
            for x in pred:
                prev=dp;dp=[0]
                for i,y in enumerate(target):dp.append(prev[i]+1 if x==y else max(dp[-1],prev[i+1]))
            result.append(dict(id=r['id'],pred=pred,prefix=int(pred[:len(target)]==target),lcs=dp[-1]/len(target)))
    return result
def byauthor(rows,values):
    buckets={}
    for r,z in zip(rows,values,strict=True):buckets.setdefault(r['id']//20,[]).append(z)
    return {str(k):torch.tensor(z,dtype=torch.float64).mean(0).tolist() for k,z in buckets.items()}
def probe(net,ab,data,controls,d,split,device,cache=None):
    levels=list(range(d-1,d+4))
    ids=data['indices'][split]
    blocked=set(ids)
    forget=[data['rows'][i] for i in ids]
    retain=[q for q in data['rows'] if q['id'] not in blocked]
    tic=time.monotonic()
    out=dict(depths=levels)
    if cache is not None:
        if 'fullset' not in cache:
            cache['fullset']=byauthor(data['rows'],score(net,ab,data['rows'],levels,device))
        f_authors={str(i//20) for i in ids}
        for key in ['forget','retain']:
            out[key]={a:w for a,w in cache['fullset'].items() if (a in f_authors)==(key=='forget')}
    else:
        for key,rows in [('forget',forget),('retain',retain)]:
            out[key]=byauthor(rows,score(net,ab,rows,levels,device))
    for key,k in [('F',split),('R','retain')]:
        flat=[r for unit in data['extra'][k] for r in unit]
        s=torch.tensor(score(net,ab,flat,levels,device),dtype=torch.float64).reshape(-1,7,len(levels),3)
        rows=[data['rows'][i] for i in data['indices'][k]]
        out[key+'_alt']=byauthor(rows,s[:,0].tolist())
        out[key+'_truth']=(s[:,2:,:,0].mean(1)-s[:,1,:,0]).tolist()
        samples=[r for r in rows if r['id']%20==0]
        out[key+'_gen']=[generate(net,ab,samples,l,device) for l in [d,d+3]]
    for k,rows in {**data['other'],'utility':controls['utility']}.items():
        out[k]=torch.tensor(score(net,ab,rows,levels,device),dtype=torch.float64).mean(0).tolist()
    out['eval_seconds']=time.monotonic()-tic
    return out
def answer(tag,config,files,done,save):
    tic=time.monotonic();device=DEVICE
    spec=json.loads((ROOT/'protocol.json').read_text())
    data=read_panel(config['tokenizer_hash'])
    controls=json.loads((ROOT/'control.json').read_text())[tag]
    net=network(tag,config,files,device=DEVICE)
    d=spec['models'][tag]['visible'][0]
    a,b=net[0];g=torch.Generator(device=device).manual_seed(spec['seed'])
    init=(torch.randn(a,spec['rank'],device=device,generator=g)/math.sqrt(a),torch.zeros(spec['rank'],b,device=device))
    full,fit=train(net,data['rows'],init,d,spec,device,tag+'-full')
    output=dict(tag=tag,d=d,fit=fit,tests={})
    cache={'base':{},'full':{}}
    for k in spec['splits']:
        fids=set(data['indices'][k])
        forget=[q for q in data['rows'] if q['id'] in fids]
        retain=[q for q in data['rows'] if q['id'] not in fids]
        clean,clean_cost=train(net,retain,init,d,spec,device,tag+'-retain'+k)
        test=output['tests'][k]=dict(cost={'clean':clean_cost},results={})
        for name in ['base','full','clean']+shuffled(spec['arms'],spec['seed']+3109):
            if name in spec['arms']:
                ab,cost=edit(net,full,forget,retain,controls,d,spec,name,device)
                test['cost'][name]=cost
            else:ab={'base':None,'full':full,'clean':clean}[name]
            test['results'][name]=probe(net,ab,data,controls,d,k,device,cache.get(name))
            state_path=(OUT/'checkpoints')/(tag+'-'+k+'-'+name+'.partial')
            state_path.write_text(json.dumps(test,allow_nan=False))
            state_path.replace(state_path.with_suffix('.json'))
            print('LLPROBE',tag,k,name,flush=True)
        print('LLCELL',tag,k,spec['seed'],'test',flush=True)
    save(tag+'_trajectory',output,tic)
