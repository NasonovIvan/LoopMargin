"""Exploratory paired checks of a read-only numerical supplement. Python + NumPy."""
import csv, json
from pathlib import Path
from collections import defaultdict
import numpy as np
root=Path(__file__).resolve().parent
def read(name):
    with (root/(name+'.csv')).open() as f: return list(csv.DictReader(f))
cfg=json.loads((root/'design.json').read_text())
masks=defaultdict(list)
records=defaultdict(list)
for row in read('retention'):
    masks[row['tag'],row['panel'],int(row['seed'])].append(row)
    records[row['panel'],row['record']].append(row)
arms=['lm_single','lm_middle','lm_early','bd_single','bd_middle','bd_early']
scores={(r['tag'],r['panel'],int(r['seed']),r['arm']):r for r in read('placement') if r['J']!=''}
tags=[t for t in cfg['design']['cohorts']['primary'] if any(k[0]==t for k in masks)]
panels=cfg['spec']['panels']; seeds=cfg['spec']['seeds']['test']
groups=sorted({cfg['groups'][t] for t in tags})
group=np.array([groups.index(cfg['groups'][t]) for t in tags])
assert (len(masks),len(tags),len(groups),len(scores))==(192,24,7,1152)
print('Protected panel-record ids',len(records),'observations',sum(map(len,masks.values())))
for comp in ['lm_single','lm_middle']:
    diffs=[sum(int(r['lm_early']=='11111')-int(r[comp]=='11111') for r in rs) for rs in records.values()]
    print('Pooled counts within record, LM early vs',comp,'(positive,equal,negative)',sum(d>0 for d in diffs),diffs.count(0),sum(d<0 for d in diffs))
def cell(t,p,s):
    key=(t,p,s)
    if key not in masks: return np.zeros((6,11))
    out=[]
    for arm in arms:
        r=scores[key+(arm,)]
        bits=np.array([[int(b) for b in a[arm]] for a in masks[key]])
        assert abs(float(r['R'])-bits.min(1).mean()*100)<1e-6
        assert bits[:,1].min()==1 and int(r['n_r'])==len(bits)
        out.append([bits[:,ids].min(1).mean()*100 for ids in ([0,1,2,3,4],[2,4],[1,2,3,4],[4],[0])]+[float(r[k]) for k in ('F','F_d','J','gate','seconds','n_f')])
    return np.array(out)
X=np.array([[[cell(t,p,s) for s in seeds] for p in panels] for t in tags])
ok=X[...,0,10]>0
def norm(y):return y/np.maximum(y.sum(-1,keepdims=True),1)
def weights(g,p,s):
    sw=norm(s[:,None,None,:]*ok)
    pw=norm(p[:,None,:]*sw.any(-1))
    tw=norm(g[:,group]*pw.any(-1))
    w=(tw[:,:,None,None]*pw[:,:,:,None]*sw).reshape(len(g),-1)
    return w[w.sum(1)>0]
def summarize(g,p,s):
    m=(weights(g,p,s)@X.reshape(ok.size,-1)).reshape(-1,6,11)
    ret,f,fd=m[:,:,0],m[:,:,5],m[:,:,6]
    return np.concatenate([m, (100-ret-(fd-f))[:,:,None], (100-ret-100*(fd-f)/fd)[:,:,None]],-1)
sizes=[len(groups),3,3]
obs=summarize(*[np.ones((1,n)) for n in sizes])[0]
rng=np.random.default_rng(850131)
draw=np.vstack([summarize(*[rng.multinomial(n,[1/n]*n,250) for n in sizes]) for _ in range(80)])
print('Macro: R5, both d+1 and d+3, all except d-1, d+3, d-1, F5, Fd, J, gate, seconds, mean NF, risk gap, conditional risk gap')
for arm,line in zip(arms,obs): print(arm, np.round(line,4))
for a,b in [(2,0),(2,1),(5,3),(5,4),(2,5)]:
    print(arms[a],'-',arms[b])
    for j,k in enumerate(['R5','joint(d+1,d+3)','excl(d-1)','d+3','d-1','F5','Fd','J']):
        print(k, np.round([obs[a,j]-obs[b,j],*np.quantile(draw[:,a,j]-draw[:,b,j],[.025,.975])],4))
print('Gaps as in Table 26 and conditional on initial success (ratio of weighted means).')
for j in (0,3):
    print(arms[j],np.round(np.quantile(draw[:,j,11:],[.025,.975],0),4))
n=X[...,0,10]
print('Targets pooled',n.sum())
for j in (0,3):
    print(arms[j],'pooled R lost / F returned / F absent at d',np.round([sum(a[arms[j]]!='11111' for v in masks.values() for a in v),((X[...,j,6]-X[...,j,5])*n/100).sum(),(X[...,j,6]*n/100).sum()]))
np.testing.assert_allclose(obs[2,0]-obs[0,0],17.888,atol=.00051)
np.testing.assert_allclose(obs[:,11],[16.07,5.41,1.95,8.46,-.58,-2.52],atol=.0051)
roster={(r["panel"],r["record"]):r["source_id"] for r in read('records') if r["study"]=="placement" and r["role"]=="protected"}
assert set(roster)==set(records) and len(set(roster.values()))==24
print('Question, number of writes, Early only, Single only, relative to Single')
for k in sorted(records,key=lambda k:(k[0],int(k[1]))):
    rs=records[k]
    win=sum(r["lm_early"]=="11111" and r["lm_single"]!="11111" for r in rs)
    loss=sum(r["lm_early"]!="11111" and r["lm_single"]=="11111" for r in rs)
    print(k[0]+str(int(k[1])-7),len(rs),win,loss)
targets=defaultdict(list)
for r in read('targets'):
    targets[r['tag'],r['panel'],int(r['seed'])].append(r)
assert targets.keys()==masks.keys()
arr=np.zeros((*ok.shape,6,2,6))
for key,rows in masks.items():
    tag,p,s=key
    for i,arm in enumerate(arms):
        row=scores[key+(arm,)]
        def hits(rs):
            return np.array([[x=='1' for x in a[arm]] for a in rs]).T
        pr,tf=hits(rows),hits(targets[key])
        assert tf.shape[1]==int(row['n_f'])
        for j,outcomes in enumerate([pr[1]&~pr,~tf[1]&tf]):
            rates=np.r_[outcomes.mean(1),outcomes.any(0).mean()]*100
            assert abs(rates[-1]-float(row[['damage_joint','reappear_joint'][j]]))<1e-6
            arr[tags.index(tag),panels.index(p),seeds.index(s),i,j]=rates
def compute(w):return (w@arr.reshape(ok.size,-1)).reshape(-1,6,2,6)
rawmean=compute(weights(*[np.ones((1,n)) for n in sizes]))[0]
np.testing.assert_allclose(rawmean[:,0,-1]-rawmean[:,1,-1],obs[:,11],atol=1e-8)
rng=np.random.default_rng(850131)
sam=np.vstack([compute(weights(*[rng.multinomial(n,[1/n]*n,250) for n in sizes])) for _ in range(80)])
for i in [0,3]:
    print('Single:',arms[i], 'from d to d-1, d, d+1, d+2, d+3, ANY and conditional successes at d')
    print('loss / return / return conditional / difference / 95% limits')
    print(np.vstack((rawmean[i],rawmean[i,1]*100/obs[i,6],rawmean[i,0]-rawmean[i,1],np.quantile(sam[:,i,0]-sam[:,i,1],[.025,.975],axis=0))).round(4))
# Enumerate all (group,panel,start) multinomial count vectors to remove Monte Carlo noise.
from itertools import combinations_with_replacement
from math import factorial,prod
def multinomial(n):
    v=np.array([np.bincount(u,minlength=n) for u in combinations_with_replacement(range(n),n)])
    freq=np.array([factorial(n)//prod(factorial(i) for i in r) for r in v])
    assert freq.sum()==n**n
    return v,freq
gv,gfreq=multinomial(7)
pv,pfreq=multinomial(3)
a=[]
for p,fp in zip(pv,pfreq):
    for s,fs in zip(pv,pfreq):
        sw=norm(s[None,None,:]*ok)
        pw=norm(p[None,:]*sw.any(-1))
        tw=gv[:,group]*pw.any(-1)
        w=norm(tw)
        idx=tw.any(-1)
        fields=np.stack([X[...,2,0]-X[...,0,0],X[...,2,0]-X[...,1,0],X[...,2,5]-X[...,5,5],X[...,5,0]-X[...,3,0]],axis=-1)
        a.append(np.column_stack([gfreq[idx]*fp*fs,w[idx]@(fields*sw[...,None]*pw[:,:,None,None]).sum((1,2))]))
a=np.vstack(a)
print('possible weighted combinations, draws after dropping empty support',len(a),int(a[:,0].sum()),'of',7**7*3**6)
for i,nm in enumerate(['LM R5 E-S','LM R5 E-M','Early LM-BD F5','BD R5 E-S'],1):
    ix=a[:,i].argsort()
    cdf=np.cumsum(a[ix,0])/a[:,0].sum()
    print('Exact percentiles',nm,'pointwise & adjusted family of 30',a[ix[np.searchsorted(cdf,[.025,.975,.025/30,1-.025/30])],i].round(5))
rr=[r for r in read('rates') if r['target']=='95' and r['criterion']=='F' and r['J']]
print('Descriptive utility pass AND nonzero edit AND threshold; all 24 test checkpoints, F >= 50,80,90,95,99,100')
for m in sorted(set(r['method'] for r in rr)):
    q=[r for r in rr if r['method']==m and int(r['test_ok']) and float(r['lr'])>0]
    print(m,len(q),[sum(float(r['F'])>=a-1e-8 for r in q) for a in (50,80,90,95,99,100)])
