"""Numerical replay from the supplied observations. No models or network."""
from pathlib import Path
import numpy as np
import csv, json
from collections import defaultdict
D=Path(__file__).resolve().parent
def read(n):
    with (D/(n+'.csv')).open() as f:return list(csv.DictReader(f))
def array(rows,fields):return np.array([[float(r[k]) for k in fields] for r in rows])
for f in ['main','objectives']:
    z=read(f)
    print(f,'F, R, J')
    for m in sorted(set(r['method'] for r in z)):
        by=defaultdict(lambda:defaultdict(list))
        for r in z:
            if r['method']==m and r['J']:
                by[r['tag']][r['panel']].append([float(r[k]) for k in ('F','R','J')])
        v=np.mean([np.mean([np.mean(x,0) for x in panels.values()],0) for panels in by.values()],0)
        print(m,len(by),v.round(3))
        if f=='main' and m=='margin3':np.testing.assert_allclose(v,[97.36,92.99,49.02],atol=.0051)
print('Development-selected rates, test F R J')
for m in sorted(set(r['method'] for r in read('rates'))):
    z=[r for r in read('rates') if r['method']==m and r['J'] and r['target']=='95' and r['criterion']=='F']
    assert len(z)==24
    print(m,array(z,['F','R','J']).mean(0).round(3))
z=[r for r in read('extrapolation') if r['both']==r['extra']==r['has_retain']=='1']
counts=array(z,['lm_at_extra','bd_at_extra']).sum(0)
assert len(z)==935 and counts.tolist()==[2,22]
print('Exploratory returns',len(z),counts)
print('Full answers, average worst-depth distance')
for m in sorted(set(r['method'] for r in read('transfer'))):
    z=[r for r in read('transfer') if r['method']==m]
    assert len(z)==27*3
    print(m,array(z,['truth_worst']).mean().round(6))
print('Full-answer placement, retained, target, difference, nominal, late, NLL selectivity')
for subset in ['additional','initial','all']:
    z=[r for r in read('long_placement') if subset=='all' or r['group']==subset]
    x=array(z,['retained','target','difference','nominal','late','selectivity'])
    b=np.random.default_rng(810331).integers(len(x),size=(50000,len(x)))
    print(subset,len(z),x.mean(0).round(6),np.quantile(x[b].mean(1),[.025,.975],axis=0).round(6))
    if subset=='additional':assert abs(x[:,0].mean()-1.027)<.0001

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
cfg=json.loads((D/'design.json').read_text())
obs={(r['tag'],r['panel'],int(r['seed']),r['arm']):r for r in read('placement')}
assert len(obs)==1458
for subset,tags in cfg['design']['cohorts'].items():
    y=estimate(tags,obs,cfg['design'],cfg['spec'],cfg['groups'])
    print(subset,y['n'],y['cells'])
    for arm,a in y['means'].items():print(arm,*(round(a[k],4) for k in ['R','F','J','seconds']))
    for label,q in y['contrasts'].items():
        for k in ['R','F','J']:
            v=q[k]
            print(label,k,np.round([v['mean'],*v['ci'],*v['across_contrasts']],4))
    if subset=='primary':
        assert y['n']==24 and y['cells']==192
        y_primary={k:v['R']['mean'] for k,v in y['contrasts'].items()}
        e=y['contrasts']['lm_early_vs_single']['R']
        np.testing.assert_allclose([e['mean'],*e['ci']],[17.888,6.002,43.346],atol=.00051)

# Post hoc record-level checks. Resample groups, panels and starts jointly
# across arms, using the same ordering and multiplicities as the primary run.
def paired_retention():
    rows = read('retention')
    cells = defaultdict(list)
    for r in rows:
        cells[r['tag'], r['panel'], int(r['seed'])].append(r)
    tags = [t for t in cfg['design']['cohorts']['primary'] if any(c[0] == t for c in cells)]
    panels = cfg['spec']['panels']
    seeds = cfg['spec']['seeds']['test']
    order = [(t,p,s) for t in tags for p in panels for s in seeds]
    ok = np.array([c in cells for c in order]).reshape(len(tags),len(panels),len(seeds))
    assert len(rows)==1152 and ok.sum()==192 and len(tags)==24
    # Same edit at the two endpoint depths, distinct from comparing two edits.
    endpoints = np.bincount([2*int(r['lm_single'][0]) + int(r['lm_single'][-1])
                             for r in rows], minlength=4)
    np.testing.assert_array_equal(endpoints, [6, 61, 53, 1032])
    print("LoopMargin Single endpoints (neither, late only, early only, both)", endpoints)
    family = cfg['groups']
    groups = sorted({family[t] for t in tags})
    rng = np.random.default_rng(850131)
    def sample(k):return rng.multinomial(k,np.ones(k)/k,size=250)
    w = []
    for _ in range(80):
        f=sample(len(groups))[:,[groups.index(family[t]) for t in tags]]
        b=weights(f,sample(len(panels)),sample(len(seeds)),ok)
        w.append(b[b.sum(1)>0])
    w=np.concatenate(w)
    point=weights(*(np.ones((1,k)) for k in ok.shape),ok)
    # Share cell mass equally among acquired protected records.
    for obj in ['lm','bd']:
        for control in ['single','middle']:
            a,b=obj+'_'+control,obj+'_early'
            tally=np.zeros(4,dtype=int)
            values=np.zeros((len(order),16))
            for j,c in enumerate(order):
                if c not in cells:continue
                results=[]
                for method in (a,b):
                    x=np.array([list(r[method]) for r in cells[c]],dtype=int)
                    y=np.column_stack([x,x.all(1)])
                    z=obs[c+(method,)]
                    np.testing.assert_allclose(100*y.mean(0),[float(z[k]) for k in
                        ('R_early','R_d','R_plus1','R_plus2','R_late','R')])
                    results.append(y)
                i,k=results
                counts=np.bincount(2*i[:,-1]+k[:,-1],minlength=4)
                tally+=counts
                values[j]=np.concatenate([counts/len(i),i.mean(0),k.mean(0)])*100
            def summary(weight):
                x=weight@values
                gain=x[:,1]-x[:,2]
                np.testing.assert_allclose(gain,x[:,15]-x[:,9],atol=1e-10)
                gap_a=x[:,4:9].min(1)-x[:,9]
                gap_b=x[:,10:15].min(1)-x[:,15]
                return np.column_stack([x[:,:4],gain,gap_a,gap_b])
            means=summary(point)[0]
            expected = {
                'lm_single': [6,119,5,1022], 'lm_middle': [5,47,6,1094],
                'bd_single': [2,114,3,1033], 'bd_middle': [3,53,2,1094]}
            np.testing.assert_array_equal(tally,expected[a])
            if a=='lm_single':
                np.testing.assert_allclose(means[5:],[8.16744,0.70988],atol=1e-5)
                np.testing.assert_allclose(np.quantile(summary(w),[.025,.975],axis=0)[:,5:],
                       [[1.95385,0],[16.56276,3.24786]],atol=1e-5)
            print(a,'vs',b,'raw 00 01 10 11',tally)
            print('Weighted 00 01 10 11, gain, gap before and after (pp)')
            print(np.vstack([means,np.quantile(summary(w),[.025,.975],axis=0)]).round(5))
            np.testing.assert_allclose(means[4],y_primary[obj+'_early_vs_'+control],atol=1e-9)
paired_retention()
