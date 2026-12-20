"""Common-support paired ComQA evaluation, fixed before S85. No model selection by effect."""
import csv,hashlib,gzip,json,sys,zipfile
from pathlib import Path
import numpy as np
read=lambda p:json.loads(p.read_bytes())
def hits(v,d):
    assert len(set(v['depths']))==len(v['canon'])
    a=np.asarray([v['canon'][v['depths'].index(l)]['errors'] for l in range(d-1,d+4)])
    assert a.shape==(5,24,2) and ((a[:,:,0]<0)==(a[:,:,1]<0)).all()
    return a[:,:,1]<0
def measure(c,v,d,fg,rt):
    h=hits(v,d)
    u=np.array(v['utility']);b=np.array(c['base']['utility'])
    assert u.shape==b.shape==(5,3) and np.all(u[:,2]==b[:,2]) and (u[:,2]>0).all()
    delta=(u[:,:2]-b[:,:2])/b[:,2:3]
    assert np.isfinite(delta).all()
    gate=int((delta[:,0]<=.10).all() and (delta[:,1]*100>=-5).all())
    f=h[:,fg];r=h[:,rt]
    lost=~f[1]
    result=dict(gate=100*gate,ce_max=delta[:,0].max(),acc_min=100*delta[:,1].min(),lost=int(lost.sum()),
                returned=int((lost&f.any(0)).sum()),n_f=len(fg),n_r=len(rt))
    def pct(a):return float(100*a.mean()) if a.size else None
    good=len(fg)>0 and len(rt)>0
    F=pct(~f.any(0));R=pct(r.all(0))
    result.update(F=F,R=R,J=F*R/100*gate if good else None,
                  reappear_joint=pct(lost&f.any(0)),return_rate=pct(f[:,lost].any(0)))
    for i,name in enumerate(('early','d','plus1','plus2','late')):
        result['R_'+name]=pct(r[i]);result['F_'+name]=pct(~f[i])
        result['ce_'+name]=float(delta[i,0]);result['acc_'+name]=float(100*delta[i,1])
    kept=r[1];damaged=kept&~r.all(0)
    result.update(kept_d=int(kept.sum()),damaged=int(damaged.sum()),damage_joint=pct(damaged),
                  damage_rate=pct(damaged[kept]),status='ok' if good else 'missing_both' if not len(fg)+len(rt) else 'missing_F' if not len(fg) else 'missing_R')
    lev=v['depths']; assert lev==c['base']['depths']==c['write']['depths']
    def exact(x):return np.array([[err[0]<0 for err in item['errors']] for item in x['canon']])
    extra=np.array([l not in range(d-1,d+4) for l in lev])
    acquired=exact(c['write'])&~exact(c['base'])
    wide=exact(v)
    eligible=acquired[extra][:,fg].any(0)
    leaked=(acquired[extra]&wide[extra])[:,fg].any(0)
    suppressed=~f.any(0)
    result.update(n_ext=int(eligible.sum()),n_ext_suppressed=int((eligible&suppressed).sum()),
                  n_ext_return=int((leaked&suppressed).sum()),n_ext_hit=int(leaked.sum()),
                  ext_return_joint=pct(leaked&suppressed),wide_F=pct((~leaked)&suppressed))
    multi=np.array(c['target_lengths'])[fg]>1
    for j,key in enumerate(('early','d','plus1','plus2','late')):
        e=np.array(v['canon'][lev.index(d-1+j)]['errors'])[fg]
        restored=multi&(e[:,0]>=0)&(e[:,1]<1)
        result['cue1_eligible_'+key]=int(multi.sum())
        result['cue1_failed_'+key]=int((multi&~f[j]).sum())
        result['cue1_rescued_'+key]=int(restored.sum())
        result['cue1_joint_'+key]=pct(restored)
    return result
def process(q,t,spec):
    d=spec['models'][t]['visible'][0]
    cases=q['data']['value']['test']
    order=[(p,i) for p in spec['panels'] for i in spec['seeds']['test']]
    assert [(c['panel'],c['seed']) for c in cases]==order
    rows=[]
    for c in cases:
        known=hits(c['write'],d).all(0)&~hits(c['base'],d).any(0)
        fg=np.where(known[:8])[0];rt=8+np.where(known[8:16])[0]
        assert set(c['arms'])==set(spec['arms'])
        assert len({a['cost']['padded_batch_tokens'] for a in c['arms'].values()})==1
        for arm,a in c['arms'].items():
            cost=a['cost']
            assert cost['depths']==[d+x for x in spec['offsets'][arm]] and cost['steps']==spec['edit_steps']
            assert cost['lr']==.001 and cost['seconds']>0
            rows.append(dict(tag=t,panel=c['panel'],seed=c['seed'],arm=arm,depth=d,seconds=cost['seconds'],
                             acquired_F=';'.join(map(str,fg)),acquired_R=';'.join(map(str,rt)),
                             **measure(c,a['value'],d,fg,rt)))
    return rows
def main(raw,folder):
    spec=read(folder/'protocol.json');table=[]
    with zipfile.ZipFile(raw) as z:
        meta=json.loads(z.read('meta.json'))
        assert not meta['failures'] and len(z.namelist())==1+len(spec['tags'])
        for t in spec['tags']:
            q=json.loads(gzip.decompress(z.read(t+'_trajectory')))
            assert q['seal']==meta['seal'] and q['job']==t+'_trajectory' and q['data']['value']['tag']==t
            table.extend(process(q,t,spec))
    with (folder/'policies.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    supported={a['tag'] for a in table if a['J'] is not None}
    result=dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),models=spec['tags'],arms=spec['arms'],
                n_rows=len(table),paired=sorted(supported),seal=meta['seal'])
    (folder/'analysis.json').write_text(json.dumps(result,indent=2))
    (folder/'REPORT.md').write_text(f"# S85\n{len(table)} arms across cells, {len(supported)} checkpoints with eligible pairs. See paired analysis after export.\n")
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
