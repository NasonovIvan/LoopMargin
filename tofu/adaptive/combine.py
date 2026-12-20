"""Prespecified analysis for the three new seeds. No GPU or per-model selection."""
from pathlib import Path
import csv,hashlib,json,sys,zipfile,itertools
import numpy as np
import sys
ROOT=Path(sys.argv[1]).resolve()
BASE=Path(__file__).resolve().parents[2]
D=ROOT/('tofu_'+Path(__file__).parent.name)
D.mkdir(exist_ok=True,parents=True)
def source(n):
    folder=ROOT/f's{n}'
    spec=json.loads((BASE/f'studies/s{n}/protocol.json').read_bytes())
    assert spec==json.loads((folder/'protocol.json').read_bytes())
    digest=hashlib.sha256((folder/'policies.csv').read_bytes()).hexdigest()
    assert digest==(folder/'policies.sha256').read_text().strip()
    return folder,spec,digest
fixed=('margin3','fixed25','fixed375','fixed50','fixed75','mean')
controls=('flat','matched','shuffle')
seeds=(780311,790313,800317)
def read(p):return json.loads(p.read_bytes())
def sha(data):return hashlib.sha256(data).hexdigest()
def frontier(x,points):
    # Best expected R over lotteries of observed constant policies at this S.
    pool=[(r,k,k,0.) for k,(s,r) in points.items() if s==x]
    for (a,(s,r)),(b,(t,u)) in itertools.permutations(points.items(),2):
        if s<x<t:
            w=(x-s)/(t-s)
            pool.append((r+(u-r)*w,a,b,w))
    return max(pool) if pool else None
def write(p,rows):
    with p.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def analyze(cells,folder):
    tags=sorted({k[0] for k in cells})
    assert len(tags)==6 and set(cells)==set(itertools.product(tags,seeds))
    rows=[];direct=[];stats={}
    for (tag,seed),v in sorted(cells.items()):
        d=v['depth']
        points={k:(v[k]['S'],v[k]['R']) for k in fixed}
        item=dict(tag=tag,seed=seed,S=d['S'],R=d['R'],delta_truth=d['truth_worst']-v['margin3']['truth_worst'],F=d['F_delta_d'])
        for m in ('depth',*controls):
            best=frontier(v[m]['S'],points)
            item[m+'_gain']=None if best is None else v[m]['R']-best[0]
            item[m+'_pair']=None if best is None else [best[1],best[2],best[3]]
        for m in controls:
            item['vs_'+m]=None if None in (item['depth_gain'],item[m+'_gain']) else item['depth_gain']-item[m+'_gain']
        rows.append(item)
        for k,r in v.items():
            ds=d['S']-r['S'];dr=d['R']-r['R']
            direct.append(dict(tag=tag,seed=seed,control=k,delta_S=ds,delta_R=dr,win=int(ds>=0 and dr>=0 and ds+dr>0),loss=int(ds<=0 and dr<=0 and ds+dr<0),delta_seconds=d['train_seconds']-r['train_seconds'],delta_worst=d['truth_worst']-r['truth_worst']))
    rng=np.random.default_rng(780311)
    draw=rng.integers(6,size=(50000,6))
    for k in ('depth_gain','vs_flat','vs_matched','vs_shuffle','delta_truth','F'):
        obs=[r[k] for r in rows if r[k] is not None]
        stats[k]=dict(support=len(obs))
        if len(obs)!=18:continue
        a=np.array(obs).reshape(6,3)
        b=a.mean(1)
        stats[k].update(mean=float(b.mean()),checkpoint=dict(zip(tags,b.tolist())),seed=a.mean(0).tolist(),
             interval=np.quantile(b[draw].mean(1),[.025,.975]).tolist(),leave_one_out=((b.sum()-b)/5).tolist())
    p=stats['depth_gain']
    stats['promote_candidate']=bool(all(v['support']==18 for v in stats.values()) and p['interval'][0]>0
        and min(p['seed'])>0 and sum(x>0 for x in p['checkpoint'].values())>=4
        and all(stats['vs_'+k]['mean']>0 for k in controls)
        and stats['F']['mean']>0 and stats['delta_truth']['mean']<=0)
    write(folder/'frontier.csv',rows);write(folder/'paired.csv',direct)
    (folder/'decision.json').write_text(json.dumps(stats,indent=2,allow_nan=False))
    return stats
def main():
    cells={};allrows=[];receipts=[]
    out=D/'analysis';out.mkdir(exist_ok=True)
    for n,seed in enumerate(seeds,78):
        s,spec,receipt=source(n)
        receipts.append(receipt)
        assert seed==spec['seed']
        rows=list(csv.DictReader((s/'policies.csv').open()))
        assert len(rows)==84
        for r in rows:
            assert int(r['seed'])==seed and r['split']=='05' and r['tag'] in spec['tags']
            row=cells.setdefault((r['tag'],seed),{})
            assert r['method'] not in row
            row[r['method']]={k:float(v) for k,v in r.items() if k not in ('tag','method','split') and v!=''}
        for tag in spec['tags']:assert set(cells[tag,seed])==set(spec['arms'])|{'clean','full','base'}
        allrows+=rows
    write(out/'policies.csv',allrows)
    stats=analyze(cells,out)
    (out/'sources.json').write_text(json.dumps(receipts,indent=2))
    print(stats)
if __name__=='__main__':main()
