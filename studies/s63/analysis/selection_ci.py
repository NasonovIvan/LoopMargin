"""Exploratory paired selection analysis on S63; each outer fold holds out a whole panel."""
from pathlib import Path
import numpy as np,json
import sys
D=Path(sys.argv[1]).resolve()
def run(x,tags,families):
    # x[model,panel,seed,arm,metric] -> Fd, F5, R5.
    x=x[:,:,:,[0,6,7],:][:,:,:,:,[0,1,3]]
    mask=np.isfinite(x[...,0,0]);assert (np.isfinite(x)==mask[...,None,None]).all()
    raw=np.nan_to_num(x)
    rng=np.random.default_rng(20261215)
    g=sorted(set(families[t] for i,t in enumerate(tags) if mask[i].any()))
    groups=np.array([[a==families[t] for t in tags] for a in g],float)
    def div(a,b):return a/np.maximum(b,1)
    def calc(seed,panel,model):
        # Never count the held-out panel in the dev score, including repeated bootstrap draws.
        num=np.einsum('bi,tpiak->btpak',seed,raw,optimize=True)
        den=np.einsum('bi,tpi->btp',seed,mask.astype(float),optimize=True)
        vals=div(num,den[...,None,None])
        pw=panel[:,None,:]*(den>0)
        train=vals*pw[...,None,None]
        train=train.sum(2,keepdims=True)-train
        options=(abs(train[...,:2]-train[...,:2].max(-2,keepdims=True))<1e-8).astype(float)
        options/=options.sum(-2,keepdims=True)
        diff=(options[...,1]-options[...,0])
        delta=(diff[...,None]*vals).sum(-2)
        w=pw*((pw.sum(-1,keepdims=True)-pw)>0)
        per=div((delta*w[...,None]).sum(2),w.sum(2)[...,None])
        mw=model*(w.sum(2)>0)
        return div((per*mw[...,None]).sum(1),mw.sum(1,keepdims=True))[mw.sum(1)>0],per,w
    a,per,w=calc(np.ones((1,3)),np.ones((1,6)),np.ones((1,len(tags))))
    keep=w[0].sum(1)>0
    z=per[0,keep]
    def counts(y):return [int((y>1e-8).sum()),int((y< -1e-8).sum()),int((np.abs(y)<=1e-8).sum())]
    stats=dict(metrics=['Fd','F5','R5'],n=int(keep.sum()),folds=int(w.sum()),delta=a[0].tolist(),counts=[counts(e) for e in z.T])
    stats['leave_one_group']={k:z[groups[i,keep]==0].mean(0).tolist() for i,k in enumerate(g)}
    def draws(B,n):return rng.multinomial(n,[1/n]*n,B)
    samples=[]
    for j in range(100):
        seed=draws(100,3)
        panel=np.hstack([draws(100,2),draws(100,4)])
        m=draws(100,len(g))@groups
        samples.extend(calc(seed,panel,m)[0])
    stats['draws']=len(samples)
    stats['ci95']=np.quantile(samples,[.025,.975],axis=0).T.tolist()
    (D/'selection_ci.json').write_text(json.dumps(stats,indent=2))
    print({k:v for k,v in stats.items() if k!='leave_one_group'})
