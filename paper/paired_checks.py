"""Exploratory paired diagnostics. Run from the extracted supplement directory."""
import csv
from collections import Counter, defaultdict
from statistics import mean

def rows(name):
    with open(name+'.csv') as f:
        return list(csv.DictReader(f))

def avg(values):
    while () not in values:
        groups=defaultdict(list)
        for key,value in values.items(): groups[key[:-1]].append(value)
        values={k:mean(v) for k,v in groups.items()}
    return values[()]

def switches():
    records=defaultdict(dict)
    for r in rows('confirmation_masks'):
        if r['role']=='untouched':continue
        k=(r['tag'],r['panel'],r['seed'],r['id'])
        records[k][r['source']]=r['canonical_mask']
        records[k]['role']=r['role']
    active={k:v for k,v in records.items() if v['base']=='00000' and v['write']=='11111'}
    eligible={k[:3]for k,v in active.items() if v['role']=='forget'}
    pairs={k:(v['lm_early'],v['lm_middle'])for k,v in active.items()if k[:3]in eligible and v['role']!='forget'}
    counts=Counter(pairs.values())
    diff=Counter((x=='11111')-(y=='11111')for x,y in pairs.values())
    assert diff=={1:44,0:1151,-1:2}
    assert (counts['11111','01111'],counts['01111','11111'])==(38,1)
    def contrast(f): return avg({k:100*(f(x)-f(y)) for k,(x,y) in pairs.items()})
    allfive=contrast(lambda x:x=='11111')
    lastfour=contrast(lambda x:x[1:]=='1111')
    print('Early only / tied / Middle only',diff[1],diff[0],diff[-1])
    direct=avg({k:100*(int(x=='11111' and y=='01111')-int(y=='11111' and x=='01111'))
                for k,(x,y) in pairs.items()})
    extra=sum(x!='11111' and y!='11111' and ((x[1:]=='1111')!=(y[1:]=='1111')) for x,y in pairs.values())
    assert extra==3 and round(direct,2)==4.66 and round(allfive-lastfour,2)==4.54
    print('Net 11111 vs 01111, gain on last four, change from four to five',direct,lastfour,allfive-lastfour)
    scores={t:tuple(avg({k[1:]:100*int(v[j]=='11111') for k,v in pairs.items() if k[0]==t})
                    for j in (0,1)) for t in sorted({k[0] for k in pairs})}
    perfect=[t for t,(e,m) in scores.items() if e==m==100]
    improved=[t for t,(e,m) in scores.items() if e>m]
    assert (len({k[:3] for k in pairs}),len(scores),len(perfect),len(improved))==(190,23,13,10)
    assert [round(mean(v),2) for v in zip(*scores.values())]==[98.04,92.68]
    assert sum(e==100 for e,m in scores.values())==20 and sum(m==100 for e,m in scores.values())==13
    print('Early and Middle at 100%, Early higher',perfect,improved)
    for t,(e,m) in scores.items(): print(t,round(e,2),round(m,2),round(e-m,2))
    uniform=[avg({k:20*v[j].count('1') for k,v in pairs.items()}) for j in (0,1)]
    assert [round(x,2) for x in uniform]==[99.61,98.37] and round(uniform[0]-uniform[1],2)==1.23
    print('Uniform depth, Early and Middle, difference',*uniform,uniform[0]-uniform[1])

def cues():
    r=rows('cue_controls')
    failed=[x for x in r if x['base']=='0']
    completed=[x for x in failed if x['edited']=='1']
    assert (len(r),sum(int(x['edited']) for x in r),len(failed),len(completed))==(2124,741,2053,699)
    assert sum(int(x['retain']) for x in completed)==3
    x={(i['tag'],i['panel'],i['seed'],i['record']):100*int(i['edited'])for i in failed}
    assert len({k[:3]for k in x})==353 and round(avg(x),2)==33.15
    print('Cued after base failure',len(completed),len(failed),avg(x))

def development():
    scores={}
    for arm in ['margin3','margin_kl']:
        v=[x for x in rows('development')if x['method']==arm and int(x['cells'])]
        assert len(v)==23 and sum(int(x['cells'])for x in v)==596
        scores[arm]=[mean(float(x[k])for x in v)for k in ('f','r','base')]
    print('Development F, R, J',scores,'gains',[a-b for a,b in zip(scores['margin3'],scores['margin_kl'])])

if __name__=='__main__':
    switches()
    cues()
    development()
