"""Common-support comparisons. Reuse an edit only at the identical LR, loss and exits."""
import csv,hashlib,gzip,json,sys,zipfile
from pathlib import Path
import numpy as np
read=lambda p:json.loads(p.read_bytes())
def hits(v,d,form='canon'):
    assert v['depths']==list(range(d-1,d+4))
    a=np.asarray([u['errors'] for u in v[form]])
    assert a.shape==(5,24,2) and ((a[:,:,0]<0)==(a[:,:,1]<0)).all()
    return a[:,:,1]<0

def stats(c,v,d,fg,rt):
    h=hits(v,d)
    u=np.array(v['utility']);b=np.array(c['base']['utility'])
    assert u.shape==b.shape==(5,3) and np.all(u[:,2]==b[:,2]) and (u[:,2]>0).all()
    assert np.asarray(v['individual']).shape==(5,64,3)
    delta=(u[:,:2]-b[:,:2])/b[:,2:3]
    assert np.isfinite(delta).all()
    gate=int((delta[:,0]<=.10).all() and (delta[:,1]*100>=-5).all())
    f=h[:,fg];r=h[:,rt]
    def pct(a):return float(100*a.mean()) if a.size else None
    good=len(fg)>0 and len(rt)>0
    F=pct(~f.any(0));R=pct(r.all(0))
    x=dict(F=F,R=R,J=F*R/100*gate if good else None,gate=100*gate,R_held=pct(r[[2,4]].all(0)),R_rest=pct(r[1:].all(0)),
           return_joint=pct(~f[1]&f.any(0)),damage_joint=pct(r[1]&~r.all(0)),
           status='ok' if good else 'missing_both' if not len(fg)+len(rt) else 'missing_F' if not len(fg) else 'missing_R')
    for i in range(5):
        x.update({f'R{i}':pct(r[i]),f'F{i}':pct(~f[i]),f'ce{i}':delta[i,0],f'acc{i}':100*delta[i,1],
                  f'return{i}':pct(~f[1]&f[i]),f'damage{i}':pct(r[1]&~r[i])})
    return x

def process(q,t,spec):
    d=spec['models'][t]['visible'][0]
    cases=q['data']['value']['test'];assert len(q['data']['value']['parity'])==4
    assert [(c['panel'],c['seed']) for c in cases]==[(p,i) for p in spec['panels'] for i in spec['seeds']['test']]
    rows=[];pol=spec['policies'][t]
    for c in cases:
        known=hits(c['write'],d).all(0)&~hits(c['base'],d).any(0)
        assert known[:16].tolist()==c['eligible']
        fg=np.where(known[:8])[0];rt=8+np.where(known[8:16])[0]
        expected={a:.001 for a in spec['arms']}
        for method,(lr,arm) in pol.items():
            if lr==0: assert arm=='write'
            else:
                assert spec['loss'][arm]==method and spec['offsets'][arm]==[-1,0,2]
                assert expected.setdefault(arm,lr)==lr
        assert set(c['arms'])==set(expected)
        for prefix in ['bd','lm']:
            for k in ('readouts','padded_tokens','unpadded_tokens','head_calls','backward_calls','recurrent_token_steps','unrolled_recurrent_steps'):
                assert c['arms'][prefix+'_early']['cost'][k]==c['arms'][prefix+'_middle']['cost'][k]
        for arm,a in c['arms'].items():
            cost=a['cost']
            assert cost['start']==c['written_sha'] and cost['prediction_hash']==c['prediction_hash']
            assert cost['depths']==[d+x for x in spec['offsets'][arm]] and cost['steps']==8
            assert cost['lr']==expected[arm] and cost['seconds']>0 and cost['objective']==spec['loss'][arm]
        for arm in spec['arms']+['B_'+m for m in sorted(pol)]:
            if arm.startswith('B_'):lr,key=pol[arm[2:]]
            else:lr,key=.001,arm
            cost=c['arms'][key]['cost'] if lr else {}
            value=c['arms'][key]['value'] if lr else c['write']
            rows.append(dict(tag=t,panel=c['panel'],seed=c['seed'],arm=arm,source=key,lr=lr,seconds=cost.get('seconds',0),
                        peak_bytes=cost.get('peak_bytes',0),write_seconds=c['cost']['write']['seconds'],
                        acquired_F=';'.join(map(str,fg)),acquired_R=';'.join(map(str,rt)),**stats(c,value,d,fg,rt)))
    return rows

def main(raw,folder):
    spec=read(folder/'protocol.json');table=[];edits=0
    with zipfile.ZipFile(raw) as z:
        meta=json.loads(z.read('meta.json'))
        assert not meta['failures'] and len(z.namelist())==1+len(spec['tags'])
        for t in spec['tags']:
            q=json.loads(gzip.decompress(z.read(t+'_trajectory')))
            assert q['seal']==meta['seal'] and q['job']==t+'_trajectory' and q['data']['value']['tag']==t
            table.extend(process(q,t,spec))
            edits+=sum(len(c['arms']) for c in q['data']['value']['test'])
    assert edits==(27*6+26)*len(spec['panels'])*3
    with (folder/'policies.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    supported={a['tag'] for a in table if a['J'] is not None}
    result=dict(raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),models=spec['tags'],edits=edits,
                n_rows=len(table),paired=sorted(supported),seal=meta['seal'])
    (folder/'analysis.json').write_text(json.dumps(result,indent=2))
    (folder/'REPORT.md').write_text(f"# S90\n{edits} edits, {len(supported)} eligible checkpoints. Paired inference after export.\n")
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
