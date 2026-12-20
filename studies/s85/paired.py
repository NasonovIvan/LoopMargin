"""Paired effects on one common set of all-depth acquisitions. Never condition on edit success."""
from pathlib import Path
import numpy as np
import csv,json
import sys
S=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()
(D/'analysis').mkdir(exist_ok=True)
read=lambda p:json.loads(p.read_bytes())
def norm(w):return w/np.maximum(w.sum(-1,keepdims=True),1)
def weights(f,p,s,ok):
 u=norm(s[:,None,None,:]*ok)
 h=norm(p[:,None,:]*(u.sum(-1)>0))
 b=norm(f*(h.sum(-1)>0))
 return (u*h[...,None]*b[...,None,None]).reshape(len(f),-1)
def avg(x,axis=0):
 n=np.isfinite(x).sum(axis)
 return np.divide(np.nansum(x,axis=axis),n,out=np.full_like(n,np.nan,dtype=float),where=n>0)
def macro(x):return avg(avg(x,2),1)
def estimate(tags,rows,design,spec,fam,B=20000):
 arms=spec['arms']
 metrics=['R_early','R_d','R_late','R_plus1','R_plus2','R','F','F_early','F_d','F_late','F_plus1','F_plus2','J','gate','reappear_joint','damage_joint','ext_return_joint','wide_F','cue1_joint_d','seconds','ce_max','acc_min']
 panels=spec['panels'];seeds=spec['seeds']['test']
 def cell(t,p,s):
  r=[rows[t,p,s,m] for m in arms]
  assert len({(z['acquired_F'],z['acquired_R']) for z in r})==1
  if r[0]['J']=='':return np.full((len(arms),len(metrics)),np.nan)
  return np.array([[float(z[k]) for k in metrics] for z in r])
 x=np.array([[[cell(t,p,s) for s in seeds] for p in panels] for t in tags])
 ok=np.isfinite(x[...,0,0]);assert (np.isfinite(x)==ok[...,None,None]).all() and ok.any()
 mask=ok.any((1,2));tags=np.array(tags)[mask].tolist();x=x[mask];ok=ok[mask]
 groups=sorted({fam[t] for t in tags})
 z=macro(x)
 output=dict(tags=tags,cells=int(ok.sum()),n=len(tags),groups=groups,
    means={m:dict(zip(metrics,z[:,j].mean(0).tolist())) for j,m in enumerate(arms)},contrasts={})
 contrasts=design['contrasts'];labels=list(contrasts)
 A=np.array([[contrasts[c].get(m,0.) for m in arms] for c in labels])
 assert (A.sum(1)==0).all() and (abs(A).sum(1)>0).all()
 diff=np.einsum('tpsmk,cm->tpsck',x,A)
 flat=np.nan_to_num(diff).reshape(ok.size,-1)
 per=macro(diff);obs=per.mean(0)
 const=[np.ones((1,k)) for k in ok.shape]
 np.testing.assert_allclose((weights(*const,ok)@flat).reshape(obs.shape),obs,atol=1e-8)
 rng=np.random.default_rng(850131);draws=[]
 for _ in range(B//250):
  def sample(k):return rng.multinomial(k,np.ones(k)/k,size=250)
  f=sample(len(groups))[:,[groups.index(fam[t]) for t in tags]]
  w=weights(f,sample(len(panels)),sample(len(seeds)),ok)
  draws.append(w[w.sum(1)>0]@flat)
 boot=np.concatenate(draws).reshape(-1,*obs.shape)
 lo,hi=np.quantile(boot,[.025,.975],axis=0)
 adj=np.quantile(boot,[.025/(3*len(labels)),1-.025/(3*len(labels))],axis=0)
 for j,label in enumerate(labels):
  q=output['contrasts'][label]={}
  for k,key in enumerate(metrics):
   by=per[:,j,k];g={name:float(by[[fam[t]==name for t in tags]].mean()) for name in groups}
   q[key]=dict(mean=float(obs[j,k]),ci=[float(lo[j,k]),float(hi[j,k])],across_contrasts=adj[:,j,k].tolist(),
     positive=int((by>1e-8).sum()),negative=int((by< -1e-8).sum()),by_model=dict(zip(tags,by.tolist())),groups=g,
     equal_group_mean=float(np.mean(list(g.values()))),seeds=avg(avg(diff[...,j,k],1)).tolist(),panels=avg(avg(diff[...,j,k],2)).tolist())
 return output
def main():
 spec=read(S/'protocol.json');design=read(S/'design.json');fam=read(S/'families.json')
 table=list(csv.DictReader((D/'policies.csv').open()))
 rows={(r['tag'],r['panel'],int(r['seed']),r['arm']):r for r in table}
 assert len(rows)==len(table)
 out={};lines=['# S85 · ComQA','Descriptive paired differences on common support. Times in seconds, accuracy in pp.']
 for name,tags in design['cohorts'].items():
  z=out[name]=estimate(tags,rows,design,spec,fam)
  lines+=['',f"## {name} · {z['n']} checkpoints, {z['cells']} cells",'','Contrast | R early | R nominal | R late | F | R | J | edit seconds','---|---|---|---|---|---|---|---']
  for c,v in z['contrasts'].items():
   lines.append(c+' | '+' | '.join(f"{r['mean']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]" for r in [v[k] for k in ['R_early','R_d','R_late','F','R','J','seconds']]))
 (D/'analysis/estimates.json').write_text(json.dumps(out,indent=2,allow_nan=False))
 (D/'analysis/REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
