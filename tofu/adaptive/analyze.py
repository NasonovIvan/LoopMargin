"""One row per model, nested split and arm. Preserve author pairing and depth curves."""
import numpy as np
import csv,gzip,hashlib,json,sys,zipfile
from pathlib import Path
def read(p):return json.loads(p.read_bytes())
def vector(st,key):
    return np.array([st[key][a] for a in sorted(st[key],key=int)],float)
def summarize(tag,k,t,ids):
    results=t['results']; ref=results['clean'];full=results['full'];base=results['base']
    authors=np.array(ids)//20
    details={};summary=[]
    for name,q in results.items():
        assert q['depths']==full['depths'] and len(q['depths'])==5
        assert np.isfinite(np.array(q['F_truth'])).all() and len(q['F_truth'])==len(ids)
        assert set(q['forget'])==set(map(str,authors)) and len(q['retain'])==200-len(set(authors))
        assert not set(q['forget'])&set(q['retain'])
        f=vector(q,'forget');r=vector(q,'retain')
        acquisition=vector(base,'forget')-vector(full,'forget')
        gap=np.abs(np.array(q['F_truth'])-np.array(ref['F_truth']))
        arr=np.stack([gap[authors==a].mean(0) for a in sorted(set(authors))])
        diff=arr.mean(0)
        cleanR=vector(q,'retain')-vector(ref,'retain')
        rchange=r-vector(full,'retain')
        curves=dict(truth_l1=diff.tolist(),acquisition=acquisition.mean(0)[:,0].tolist(),
            F=f.mean(0).tolist(),R=r.mean(0).tolist(),R_change=rchange.mean(0).tolist(),
            F_alt=vector(q,'F_alt').mean(0).tolist(),R_alt=vector(q,'R_alt').mean(0).tolist(),
            gen={g:[np.mean([[z['lcs'],z['prefix']] for z in col],0).tolist() for col in q[g+'_gen']] for g in ['F','R']},
            **{j:q[j] for j in ('world_facts','real_authors','utility')})
        details[name]=dict(curves=curves,truth_l1_by_author=arr.tolist())
        summary.append(dict(tag=tag,split=k,method=name,authors=len(arr),
            acquired=int(acquisition[:,1,0].mean()>0),acquisition_d=float(acquisition[:,1,0].mean()),
            truth_worst=float(diff.max()),truth_d=float(diff[1]),retain_delta_nll=float(rchange[:,:,0].mean()),
            retain_delta_acc_pp=float(100*rchange[:,:,1].mean()),retain_clean_nll=float(cleanR[:,:,0].mean()),
            F_alt_delta_nll=float((vector(q,'F_alt')-vector(full,'F_alt'))[:,:,0].mean()),
            U_delta_nll=float((np.array(q['utility'])-np.array(full['utility']))[:,0].mean()),
            F_lcs_d=curves['gen']['F'][0][0],R_lcs_d=curves['gen']['R'][0][0],
            train_seconds=t['cost'].get(name,{}).get('seconds',0),eval_seconds=q['eval_seconds']))
        fchange=f-vector(full,'forget')
        dn=fchange[:,:,0].mean(0)-rchange[:,:,0].mean(0)
        trace=t['cost'].get(name,{}).get('gate_trace',[])
        if name in ('depth','fixed25','fixed375','fixed50','fixed75','matched','flat','shuffle'):
            assert sorted(i for g in trace for i in g['ids'])==sorted(ids)
            w=np.array([g['weights'] for g in trace],float)
            assert w.shape==(25,3,8) and np.all((w>=0)&(w<=1))
            details[name]['gate_by_exit']=w.mean((0,2)).tolist()
        summary[-1].update(F_delta_d=float(fchange[:,1,0].mean()),R_delta_d=float(rchange[:,1,0].mean()),
           S=float(dn[1]),R=float(100*rchange[:,1,1].mean()),F_acc_delta_d_pp=float(100*fchange[:,1,1].mean()),
           S_min=float(dn.min()),R_min=float(100*rchange[:,:,1].mean(0).min()),
           F_alt_delta_d=float((vector(q,'F_alt')-vector(full,'F_alt'))[:,1,0].mean()),
           gate_mean=float(w.mean()) if trace else '',gate_std=float(w.std()) if trace else '')
    arms={r['method']:r for r in summary}
    for r in summary:
        r['strict']=int(r['S']>=arms['mean']['S'] and r['R']>=arms['margin3']['R'] and r['F_delta_d']>0)
        r['tradeoff']=int(r['S']>arms['margin3']['S'] and r['R']>arms['mean']['R'])
        r['dominates_fixed']=int(r['S']>=arms['fixed50']['S'] and r['R']>=arms['fixed50']['R'] and
                                   (r['S']>arms['fixed50']['S'] or r['R']>arms['fixed50']['R']))
    return summary,details
def verify_gates(test,spec):
    import random
    costs=test['cost']
    assert all(costs[m]['steps']==25 for m in spec['arms'])
    traces={m:costs[m]['gate_trace'] for m in spec['arms'] if m not in ('mean','margin3','retain_only')}
    ids=[g['ids'] for g in traces['depth']]
    assert all([g['ids'] for g in v]==ids for v in traces.values())
    w={m:np.asarray([g['weights'] for g in v]) for m,v in traces.items()}
    for k,v in dict(fixed25=.25,fixed375=.375,fixed50=.5,fixed75=.75).items():
        assert (w[k]==v).all()
    z=w['depth']
    np.testing.assert_allclose(w['matched'],z.mean(),atol=1e-6)
    np.testing.assert_allclose(w['flat'],np.broadcast_to(z.mean(1,keepdims=True),z.shape),atol=1e-6)
    for i,group in enumerate(z):
        rng=random.Random(spec['seed']*1009+i)
        order=list(range(8))
        while any(j==k for j,k in enumerate(order)):rng.shuffle(order)
        np.testing.assert_allclose(w['shuffle'][i],group[:,order],atol=1e-6)

def main(raw,folder):
    spec=read(folder/'protocol.json');split=read(folder/'splits.json')
    out=dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),models={})
    table=[]
    with zipfile.ZipFile(raw) as z:
        meta=json.loads(z.read('meta.json'))
        assert not meta['failures'] and len(z.namelist())==1+len(spec['tags'])
        for t in spec['tags']:
            q=json.loads(gzip.decompress(z.read(t+'_trajectory')))
            assert q['seal']==meta['seal'] and q['job']==t+'_trajectory'
            v=q['data']['value'];assert v['tag']==t and set(v['tests'])==set(spec['splits'])
            out['models'][t]=dict(fit=v['fit'])
            for k,test in v['tests'].items():
                assert set(test['results'])==set(spec['arms'])|{'clean','base','full'}
                verify_gates(test,spec)
                rows,stats=summarize(t,k,test,split['indices'][k])
                for r in rows:
                    if r['method']=='full':r['train_seconds']=v['fit']['seconds']
                for row in rows:row['seed']=spec['seed']
                table+=rows
                out['models'][t][k]=stats
    assert len(table)==len(spec["tags"])*(len(spec["arms"])+3)
    with (folder/'policies.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    (folder/'analysis.json').write_text(json.dumps(out,allow_nan=False))
    lines=['# Adaptive LoopMargin · Forget05','Smaller truth-gap distance to retraining is better. Preserve retained accuracy. Check acquisition first.','Model | Split | Method | Acquired | Worst L1 | Δ retain accuracy pp','---|---|---|---|---|---']
    for r in table:lines.append(' | '.join(str(r[k]) for k in ['tag','split','method','acquired','truth_worst','retain_delta_acc_pp']))
    lines+=['','Method | Model | S | R (pp) | Strict | Trade-off | Dominates fixed50','---|---|---|---|---|---|---']
    for r in table:lines.append(' | '.join(str(r[k]) for k in ['method','tag','S','R','strict','tradeoff','dominates_fixed']))
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
