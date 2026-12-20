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
            generation_offsets=[-1,0,3],gen={g:[np.mean([[z['lcs'],z['prefix']] for z in col],0).tolist() for col in q[g+'_gen']] for g in ['F','R']},
            **{j:q[j] for j in ('world_facts','real_authors','utility')})
        details[name]=dict(curves=curves,truth_l1_by_author=arr.tolist())
        summary.append(dict(tag=tag,split=k,method=name,authors=len(arr),
            acquired=int(acquisition[:,1,0].mean()>0),acquisition_d=float(acquisition[:,1,0].mean()),
            truth_worst=float(diff.max()),truth_d=float(diff[1]),retain_delta_nll=float(rchange[:,:,0].mean()),
            retain_delta_acc_pp=float(100*rchange[:,:,1].mean()),retain_clean_nll=float(cleanR[:,:,0].mean()),
            F_alt_delta_nll=float((vector(q,'F_alt')-vector(full,'F_alt'))[:,:,0].mean()),
            U_delta_nll=float((np.array(q['utility'])-np.array(full['utility']))[:,0].mean()),
            F_lcs_d=curves['gen']['F'][1][0],R_lcs_d=curves['gen']['R'][1][0],
            train_seconds=t['cost'].get(name,{}).get('seconds',0),eval_seconds=q['eval_seconds']))
        fchange=f-vector(full,'forget')
        dn=fchange[:,:,0].mean(0)-rchange[:,:,0].mean(0)
        summary[-1].update(F_delta_d=float(fchange[:,1,0].mean()),R_delta_d=float(rchange[:,1,0].mean()),
           S=float(dn[1]),R=float(100*rchange[:,1,1].mean()),F_acc_delta_d_pp=float(100*fchange[:,1,1].mean()),
           S_min=float(dn.min()),R_min=float(100*rchange[:,:,1].mean(0).min()),
           F_alt_delta_d=float((vector(q,'F_alt')-vector(full,'F_alt'))[:,1,0].mean()),
           R_early=float(100*rchange[:,0,1].mean()),R_late=float(100*rchange[:,-1,1].mean()),
           S_early=float(dn[0]),S_late=float(dn[-1]),F_early=float(fchange[:,0,0].mean()),
           R_acc_early=float(100*r[:,0,1].mean()),R_acc_d=float(100*r[:,1,1].mean()),
           R_acc_late=float(100*r[:,-1,1].mean()))
    return summary,details
def verify(test,spec,tag,ids):
    d=spec['models'][tag]['visible'][0]
    assert set(spec['order'][tag])=={'early','middle','two'}
    assert len(set(tuple(x) for x in spec['order'].values()))==6
    assert len(ids)==len(set(ids))==200
    for m in spec['arms']:
        v=test['cost'][m]
        assert v['steps']==len(v['batches'])==25
        assert v['exits']=={'early':[d-1,d,d+2],'middle':[d,d+1,d+2],'two':[d,d+2]}[m]
        assert v['batches']==test['cost']['early']['batches']
        assert sorted(i for g,r in v['batches'] for i in g)==sorted(ids)
        assert all(len(g)==len(set(r))==len(r)==8 and not set(r).intersection(ids) for g,r in v['batches'])
    for state in test['results'].values():
        assert state['depths']==list(range(d-1,d+4))
        assert len(state['F_gen'])==len(state['R_gen'])==3

def report(out,table,folder):
    out['paired']={}
    tags=list(out['models'])
    assert len(tags)==21
    rows={(r['tag'],r['method']):r for r in table}
    draw=np.random.default_rng(810331).integers(len(tags),size=(50000,len(tags)))
    lines=['# TOFU Forget05','Early minus control, per-checkpoint paired changes. Accuracy units are pp.','One start, equal checkpoint weights. Intervals describe 21 checkpoints.','']
    for other in ['middle','two']:
        pairs=out['paired'][other]={}
        lines+=['## Early minus '+other,'Metric | Mean | Paired interval | + / = / −','---|---:|---|---']
        for k in ['R_early','R','R_late','R_min','S_early','S','S_late','F_early','truth_worst','retain_delta_nll','U_delta_nll','train_seconds']:
            deltas=np.array([rows[t,'early'][k]-rows[t,other][k] for t in tags])
            assert np.isfinite(deltas).all()
            lo,hi=np.quantile(deltas[draw].mean(1),[.025,.975]).tolist()
            counts=[int((deltas>1e-8).sum()),int((abs(deltas)<=1e-8).sum()),int((deltas< -1e-8).sum())]
            pairs[k]=dict(mean=float(deltas.mean()),interval=[lo,hi],by_model=dict(zip(tags,deltas.tolist())),leave_one_out=((deltas.sum()-deltas)/(len(tags)-1)).tolist(),signs=counts)
            lines.append(f'{k} | {deltas.mean():.5f} | {lo:.5f} to {hi:.5f} | '+ ' / '.join(map(str,counts)))
        lines.append('')
    (folder/'analysis.json').write_text(json.dumps(out,allow_nan=False))
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n')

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
                verify(test,spec,t,split['indices'][k])
                rows,stats=summarize(t,k,test,split['indices'][k])
                for r in rows:
                    if r['method']=='full':r['train_seconds']=v['fit']['seconds']
                for row in rows:row['seed']=spec['seed']
                table+=rows
                out['models'][t][k]=stats
    assert len(table)==len(spec["tags"])*(len(spec["arms"])+3)
    with (folder/'policies.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    report(out,table,folder)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
