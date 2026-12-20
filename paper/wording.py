from collections import defaultdict, Counter
from itertools import combinations_with_replacement
from math import factorial,prod
from pathlib import Path
import numpy as np,csv,json
d=Path('.');spec=json.load(open(d/'confirmation.json'))
m=defaultdict(lambda:defaultdict(dict))
for r in csv.DictReader(open(d/'confirmation_masks.csv')):
 if r['role']=='untouched':continue
 m[(r['tag'],r['panel'],int(r['seed']))][r['id']][r['source']]=(r['canonical_mask'],r['alt_mask'],r['role'])
def mult(n):
 x=np.array([np.bincount(u,minlength=n)for u in combinations_with_replacement(range(n),n)])
 return x,np.array([factorial(n)//prod(factorial(b) for b in a)for a in x])
def norm(x):return x/x.sum(-1,keepdims=True).clip(min=1)
q,pr=mult(3)
for both in [False,True]:
 units={}
 for k,v in m.items():
  F=[];R=[]
  for t,a in v.items():
   if all(a['base'][i]=='00000' and a['write'][i]=='11111' for i in range(1+both)):
    (F if a['base'][2]=='forget' else R).append(a)
  if F and R:
   def ret(arm,i,pos=(0,1,2,3,4)):
    return 100*sum(all(b[arm][i][l]=='1' for l in pos) for b in R)/len(R)
   def score(i):return [ret('lm_early',i),ret('lm_middle',i),ret('lm_early',i)-ret('lm_middle',i),ret('lm_early',i,(2,4))-ret('lm_single',i,(2,4)),ret('lm_early',i,(4,))-ret('lm_middle',i,(4,))]
   units[k]=score(0)+score(1)+[ret('lm_early',1,(1,)),ret('lm_early',1,(1,))-ret('lm_early',1)]
 tags=sorted({k[0]for k in units})
 fam=sorted({spec['groups'][t] for t in tags})
 gi=np.array([fam.index(spec['groups'][t]) for t in tags])
 G,gf=mult(len(fam))
 x=np.zeros((len(tags),3,3,12));ok=np.zeros(x.shape[:3])
 for (t,p,s),v in units.items():
  idx=tags.index(t),spec['panels'].index(p),spec['seeds']['test'].index(s)
  x[idx]=v;ok[idx]=1
 def stats(p,s,g):
  sw=norm(ok*s)
  pw=norm(sw.any(-1)*p)
  means=np.einsum('tij,tijk,ti->tk',sw,x,pw)
  wt=norm(g[:,gi]*pw.any(-1))
  return wt@means,wt.any(-1)
 point=stats(np.ones(3),np.ones(3),np.ones((1,len(fam))))[0][0]
 print('require acquisition on both?',both,'n',len(tags),len(units),len(fam),'canon and alt [Early, Middle, E-M, held E-S, last E-M], alternate Early at d, alternate loss missed at d',point.round(5))
 blocks=[]
 for p,f1 in zip(q,pr):
  for s,f2 in zip(q,pr):
   mat,valid=stats(p,s,G)
   blocks.append(np.c_[gf*f1*f2,mat][valid])
 a=np.vstack(blocks);print('nonempty multiplicities',len(a),a[:,0].sum())
 for j in [2,3,4,7,8,9,11]:
  ix=np.argsort(a[:,j+1]);v=a[ix,j+1];cdf=np.cumsum(a[ix,0])/a[:,0].sum()
  print(j,round(point[j],5),v[np.searchsorted(cdf,[.0125,.025,.975,.9875])].round(5),'mass nonpositive',round(a[a[:,j+1]<1e-10,0].sum()/a[:,0].sum(),6))

# Leave one protected question out of the scores, keeping all writes fixed.
answers = {}
for k, cell in m.items():
    eligible = {i:r for i,r in cell.items() if r['base'][0]=='00000' and r['write'][0]=='11111'}
    if not any(r['base'][2]=='forget' for r in eligible.values()):
        continue
    for i,r in eligible.items():
        if r['base'][2]=='retain':
            answers[k+(i,)]=int(r['lm_early'][0]=='11111')-int(r['lm_middle'][0]=='11111')
def mean_over_last(records):
    bucket=defaultdict(list)
    for key, value in records.items():
        bucket[key[:-1]].append(value)
    return {k:np.mean(v) for k,v in bucket.items()}
questions=sorted({key[-1] for key in answers})
assert len(questions)==24 and len(answers)==1197
omissions=[]
wins=Counter()
for i in questions:
    wins[int(np.sign(sum(v for key,v in answers.items() if key[-1]==i)))]+=1
    subset={key:v for key,v in answers.items() if key[-1]!=i}
    for _ in range(4): subset=mean_over_last(subset)
    omissions.append(100*subset[()])
print('Questions favoring Early, Middle, tied:',wins[1],wins[-1],wins[0])
print('Leave-one-question-out range:', min(omissions), max(omissions))
