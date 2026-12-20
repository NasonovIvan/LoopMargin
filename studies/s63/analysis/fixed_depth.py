"""Exploratory S63: matched support and deployment-depth selection. Never choose on held-out panel."""
import csv,io,gzip,zipfile,json,hashlib
import numpy as np
from pathlib import Path
from collections import Counter
import sys
D=Path(sys.argv[1]).resolve()
S=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_bytes())
def hits(x):return np.array([a['exact'] for a in x['canon']],bool)
def avg(x,axis=0):
    y=np.isfinite(x).sum(axis)
    return np.divide(np.nansum(x,axis),y,out=np.full_like(y,np.nan,dtype=float),where=y>0)
def main():
    spec=read(S/'protocol.json');methods=spec['arms']
    tags=read(S/'order.json')['tags']
    groups=read(S/'families.json')
    x=np.full((27,6,3,len(methods),4),np.nan)
    raw=(D/'raw.zip').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==read(D/'analysis.json')['raw_sha256']
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        for i,t in enumerate(tags):
            q=json.loads(gzip.decompress(z.read(t+'_trajectory')))
            assert q['seal']==read(D/'meta.json')['seal']
            for row in q['data']['value']['test']:
                p=spec['panels'].index(row['panel']);j=spec['seeds']['test'].index(row['seed'])
                learned=hits(row['write']).all(0)&~np.array([a['any_alias'] for a in row['base']['canon']],bool).any(0)
                f=np.where(learned[:8])[0];r=np.where(learned[8:16])[0]+8
                if not len(f) or not len(r):continue
                for m,method in enumerate(methods):
                    arm=row['arms'][method];y=hits(arm.get('fixed',arm['selected']))
                    x[i,p,j,m]=np.array([(~y[1,f]).mean(),(~y[:,f].any(0)).mean(),y[1,r].mean(),y[:,r].all(0).mean()])*100
    import selection_ci
    selection_ci.run(x,tags,groups)
    v=avg(avg(x,2),1);overall=avg(v)
    print('support',np.isfinite(x[...,0,0]).sum(),np.isfinite(v[:,0,0]).sum())
    for method,w in zip(methods,overall):print(method,w.round(3))
    assert np.isclose(overall[0,1],97.36,atol=.01) and np.isclose(overall[0,3],92.99,atol=.01)
    assert methods[0]=='margin3' and methods[-2:]==['margin_kl','middle']
    delta=v[:,0,3]-v[:,-2,3]
    gd={k:float(avg(delta[[groups[t]==k for t in tags]])) for k in sorted(set(groups.values())) if np.isfinite(delta[[groups[t]==k for t in tags]]).any()}
    print('groups',gd)
    # Strict reversal, ties tracked separately. Scores here are F only.
    counts={}
    for i,method in enumerate(methods[1:],1):
        a,b=(v[:,0,:2]-v[:,i,:2]).T
        counts[method]=dict(loses_then_wins=int(((a< -1e-8)&(b>1e-8)).sum()),wins_then_loses=int(((a>1e-8)&(b< -1e-8)).sum()),tied_at_d_then_wins=int(((abs(a)<=1e-8)&(b>1e-8)).sum()))
    print('middle',counts['middle'])
    # Cross-validated choice among 3 LoopMargin exits. Equal weight across exact ties.
    models=[]
    for i,t in enumerate(tags):
        w=x[i][:,:,[0,6,7],:]
        rows=[]
        for p in range(6):
            other=np.delete(w,p,0)
            a=avg(avg(other,1))
            test=avg(w[p])
            if not np.isfinite(a).all() or not np.isfinite(test).all():continue
            u=[test[np.isclose(a[:,k],a[:,k].max(),rtol=0,atol=1e-8)].mean(0) for k in (0,1)]
            rows.append(u[1]-u[0])
        if rows:models.append(dict(tag=t,panels=len(rows),F5=float(np.mean(rows,0)[1]),R5=float(np.mean(rows,0)[3])))
    print('LOPO',len(models),np.mean([[r['F5'],r['R5']] for r in models],0))
    out=dict(metric_order=['F_d','F_all','R_d','R_all'],means=dict(zip(methods,overall.tolist())),groups_R_vs_two=gd,against=counts,held_panel_delta=models)
    (D/'fixed_depth.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
