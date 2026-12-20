"""Resample groups, panels and seeds jointly, recomputing the policy gate on every draw."""
from pathlib import Path
import numpy as np,csv,json,gzip
from analyze import read,hits
import sys
S=Path(__file__).resolve().parent
D=Path(sys.argv[1]).resolve()
(D/'analysis').mkdir(exist_ok=True)
B=['margin3','baldro','mean']
K=['F','R','J','gate','R_held','R_rest','return_joint','damage_joint','seconds','write_seconds','peak_bytes']+[f'{p}{i}' for p in ['F','R','return','damage','ce','acc'] for i in range(5)]
def norm(x):return x/np.maximum(x.sum(-1,keepdims=True),1)
def flags(y,edited):
 return np.stack([np.broadcast_to(edited,y.shape[:-1]),y[...,0]>=95-1e-10,y[...,1]>=95-1e-10,(y[...,-10:-5]<=.10+1e-12).all(-1),(y[...,-5:]>=-5-1e-10).all(-1)],-1)
def estimate(spec,rows,draws=100000):
 tags=spec['tags'];arms=spec['arms']+['B_'+m for m in B]
 def cell(t,p,s):
  rr=[rows[t,p,s,m] for m in arms]
  assert len({(z['acquired_F'],z['acquired_R'],z['status']) for z in rr})==1
  if rr[0]['status']!='ok':return np.full((len(arms),len(K)),np.nan)
  return np.array([[float(z[k]) for k in K] for z in rr])
 x=np.array([[[cell(t,p,s) for s in spec['seeds']['test']] for p in spec['panels']] for t in tags])
 ok=np.isfinite(x[...,0,0]);assert (np.isfinite(x)==ok[...,None,None]).all()
 keep=ok.any((1,2))
 coverage={t:int(q.sum()) for t,q in zip(tags,ok)}
 if not keep.any():return dict(coverage=coverage,status='no eligible writes')
 x=np.nan_to_num(x[keep]);ok=ok[keep];tags=np.array(tags)[keep].tolist()
 n,p,s=ok.shape;fam=spec['groups'];groups=sorted({fam[t] for t in tags})
 gi=np.array([groups.index(fam[t]) for t in tags])
 edited=np.array([[spec['policies'][t][m][0]>0 for m in B] for t in tags])
 def stats(g,panel,start,detail=False):
  w=norm(ok[None]*start[:,None,None,:])
  w*=norm(panel[:,None,:]*(w.sum(3)>0))[...,None]
  valid=w.sum((2,3))>0
  wt=norm(g[:,gi]*valid)
  def pool(y):return (wt[:,:,None]*y).sum(1)
  # Flatten panels and starts within each checkpoint, keeping draw multiplicities shared.
  y=(w.transpose(1,0,2,3).reshape(n,len(w),p*s)@x.reshape(n,p*s,-1)).transpose(1,0,2).reshape(len(w),n,len(arms),len(K))
  passed=flags(y[:,:,6:],edited)
  success=passed.all(-1)
  if detail:return y[0],passed[0],success[0]
  lm,bd=[[arms.index(m+'_'+a) for a in ('single','middle','early')] for m in ['lm','bd']]
  def diff(ix,a,b,k):return y[:,:,ix[a],K.index(k)]-y[:,:,ix[b],K.index(k)]
  a1=diff(lm,2,1,'R')
  delta=np.stack([a1,diff(lm,2,0,'R_held'),diff(lm,2,1,'R0'),diff(lm,2,1,'R_rest'),diff(lm,2,1,'R4'),diff(lm,2,0,'R'),diff(bd,2,0,'R'),a1-diff(bd,2,1,'R')],-1)
  bp=pool(success)*100
  return np.concatenate([pool(delta),bp[:,:1]-bp[:,1:]],1)[wt.sum(1)>0]
 ones=[np.ones((1,k)) for k in [len(groups),p,s]]
 y,checks,success=stats(*ones,detail=True)
 labels=['A1','A2','R_minus1','R_d_to_plus3','R_plus3','LM_early_single_R','BD_early_single_R','interaction_R','B_vs_BalDRO','B_vs_Mean']
 observed=stats(*ones)[0]
 per_model={t:{a:dict(zip(K,u.tolist())) for a,u in zip(arms,r)} for t,r in zip(tags,y)}
 bsummary={}
 for j,m in enumerate(B):
  bsummary[m]=dict(success=int(success[:,j].sum()),denominator=n,passed=[t for t,b in zip(tags,success[:,j]) if b],
    failures=dict(zip(['abstain','suppression','retention','language_ce','language_acc'],(~checks[:,j]).sum(0).tolist())),
    absent_dev=[t for t in spec['tags'] if spec['dev_status'][t][m]=='missing'],
    wins_vs_LM=int((success[:,j]&~success[:,0]).sum()),losses_vs_LM=int((~success[:,j]&success[:,0]).sum()))
  for i,t in enumerate(tags):per_model[t]['B_'+m].update(success=bool(success[i,j]),lr=spec['policies'][t][m][0],checks=checks[i,j].tolist())
 leave={}
 for j,k in enumerate(groups):
  g=ones[0].copy();g[:,j]=0
  v=stats(g,*ones[1:])
  leave[k]=dict(zip(labels,v[0].tolist())) if len(v) else None
 rng=np.random.default_rng(2026121831)
 boot=np.concatenate([stats(*(rng.multinomial(k,np.full(k,1/k),size=min(100,draws-a)) for k in [len(groups),p,s])) for a in range(0,draws,100)])
 intervals={}
 for j,k in enumerate(labels):
  q=np.quantile(boot[:,j],[.0125,.025,.975,.9875])
  intervals[k]=dict(pp=float(observed[j]),ci95=q[1:3].tolist())
  if j in (0,1,8,9):intervals[k].update(bonferroni=q[[0,3]].tolist(),positive=bool(q[0]>0))
 return dict(coverage=coverage,eligible=n,groups=groups,bootstrap_valid=len(boot),contrasts=intervals,
   means={a:dict(zip(K,r.tolist())) for a,r in zip(arms,y.mean(0))},B=bsummary,by_checkpoint=per_model,omit_group=leave)
def main():
 spec=read(S/'design.json');out=D/'analysis';out.mkdir(exist_ok=True)
 rows={(z['tag'],z['panel'],int(z['seed']),z['arm']):z for z in csv.DictReader(open(D/'policies.csv'))}
 assert len(rows)==len(spec['panels'])*3*27*9
 with (out/'question_masks.csv').open('w') as stream:
  w=csv.writer(stream);w.writerow(['tag','panel','seed','id','role','acquired','source','canonical_mask','alt_mask'])
  for t in spec['tags']:
   d=spec['models'][t]['visible'][0]
   for c in json.load(gzip.open(D/'checkpoints'/(t+'_trajectory')))['data']['value']['test']:
    for a,v in [('base',c['base']),('write',c['write'])]+[(k,b['value']) for k,b in c['arms'].items()]:
     masks=[hits(v,d,f).T for f in ('canon','alt')]
     for i,q in enumerate(c['ids']):
      w.writerow([t,c['panel'],c['seed'],q,['forget','retain','untouched'][i//8],int(c['eligible'][i]) if i<16 else '',a,*[''.join(map(str,h[i].astype(int))) for h in masks]])
 z=estimate(spec,rows)
 (out/'estimates.json').write_text(json.dumps(z,indent=2,allow_nan=False))
 (out/'REPORT.md').write_text('# S90\n\n'+json.dumps({k:v for k,v in z.items() if k not in ['by_checkpoint','omit_group']},indent=2,allow_nan=False))
if __name__=='__main__':main()
