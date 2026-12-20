from collections import defaultdict, Counter
import csv
rows=list(csv.DictReader(open('retention.csv')))
t=defaultdict(set);p=defaultdict(set);s=defaultdict(set)
for x in rows:
 a,b,c=x['tag'],x['panel'],x['seed']
 t[a].add(b);p[a,b].add(c);s[a,b,c].add(x['record'])
for field in ('lm_single','lm_early','lm_middle','bd_single','bd_middle','bd_early'):
 out=[]
 for idx in [(),('panel','record'),('tag','panel','record'),('tag','panel','record','seed')]:
  vals=defaultdict(lambda:[0]*5)
  for x in rows:
   a,b,c=x['tag'],x['panel'],x['seed']
   w=100/len(t)/len(t[a])/len(p[a,b])/len(s[a,b,c])
   z=vals[tuple(x[k] for k in idx)]
   for j,bit in enumerate(x[field]):z[j]+=w*int(bit)
  out.append((len(vals),round(sum(min(v) for v in vals.values()),5)))
 print(field,out)
