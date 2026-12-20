"""Audit conditional transitions among facts acquired at all five exits."""
import csv,gzip,json,sys,zipfile
from pathlib import Path
def run(path,out):
    spec=json.loads(Path(__file__).with_name('protocol.json').read_text())
    rows=[]
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('meta.json'))
        assert not meta['failures'] and len(z.namelist())==23
        for tag,d in spec['models'].items():
            pack=json.loads(gzip.decompress(z.read(tag+'_trajectory')))
            assert pack['seal']==meta['seal'] and pack['job']==tag+'_trajectory'
            v=pack['data']['value']
            assert v['depths']==d and [x['seed'] for x in v['test']]==spec['seeds']['test']
            for b in v['test']:
                assert b['target_lengths']==[1]*24
                assert b['base']['depths']==[d['held'],d['visible'][0],d['inside'],d['visible'][1],d['after']]
                for form in ('canon','alt'):
                    def learned(i):
                        return all(x['exact'][i] for x in b['write'][form]) and not any(x['exact'][i] for x in b['base'][form])
                    for m in spec['arms']+['clean']:
                        edit=b[m] if m=='clean' else b['arms'][m]['selected']
                        if m!='clean':assert b['arms'][m]['choice']==dict(lr=0,step=8)
                        assert edit['depths']==b['base']['depths']
                        row=dict(tag=tag,seed=b['seed'],method=m,form=form)
                        for kind,start,goal in [('f',0,0),('r',8,1)]:
                            def success(i,j):return edit[form][j]['exact'][i]==goal
                            all_ids=[i for i in range(start,start+8) if learned(i)]
                            vis=[i for i in all_ids if success(i,1) and success(i,3)]
                            row[kind+'_n']=len(all_ids)
                            row[kind+'_vis']=len(vis)
                            row[kind+'_all']=sum(all(success(i,j) for j in (0,2,4)) for i in vis)
                            for key,j in [('before',0),('inside',2),('after',4)]:
                                row[kind+'_'+key]=sum(not success(i,j) for i in vis)
                            row[kind+'_both']=sum(not success(i,0) and not success(i,2) for i in vis)
                        rows.append(row)
    assert len(rows)==22*3*2*8
    with (out/'policies.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    (out/'analysis.json').write_text(json.dumps(dict(meta=meta,rows=rows)))
    (out/'REPORT.md').write_text('S48. 22 чекпойнта, 3 старта, 5 выходов, 7 способов правки и переобучение. Подробный пересчёт в geometry.py.\n')
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
