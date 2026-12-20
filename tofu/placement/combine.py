"""Paired reporting for S84, original S81, and all 27. No selection by effect."""
from pathlib import Path
import numpy as np
import csv,hashlib,zipfile,json,io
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
read=lambda p:json.loads(p.read_bytes())
keys=['R_early','R','R_late','R_min','S_early','S','S_late','F_early','truth_worst','retain_delta_nll','U_delta_nll','train_seconds']
def inputs():
    rows={};cohorts={};receipts={}
    for n,size in ((81,6),(84,21)):
        p,spec,receipts[n]=source(n)
        assert len(spec['tags'])==size and spec['splits']==['05'] and spec['seed']==810331
        cohorts['S'+str(n)]=spec['tags']
        for row in csv.DictReader((p/'policies.csv').open()):
            t,m=row['tag'],row['method']
            assert t in spec['tags'] and row['split']=='05' and int(row['seed'])==spec['seed'] and (t,m) not in rows
            rows[t,m]=np.array([float(row[k]) for k in keys])
            assert np.isfinite(rows[t,m]).all()
    cohorts['all27']=cohorts['S81']+cohorts['S84']
    assert len(set(cohorts['all27']))==27 and set(cohorts['all27'])==set(read(BASE/'studies/s85/families.json')) and len(rows)==27*6
    return rows,cohorts,receipts
def summary(diff,tags,fam):
    n=len(tags)
    y=np.stack([diff[t] for t in tags]);v=y.mean(0)
    groups=sorted(set(fam[t] for t in tags))
    member=np.array([[fam[t]==g for t in tags] for g in groups],float)
    draws=np.random.default_rng(810331).integers(n,size=(50000,n))
    # Same bootstrap draws as the per-series report, small memory footprint.
    ci=np.quantile(np.stack([np.bincount(d,minlength=n) for d in draws])@y/n,[.025,.975],axis=0)
    w=np.random.default_rng(840331).multinomial(len(groups),np.ones(len(groups))/len(groups),50000)@member
    family_ci=np.quantile((w@y)/w.sum(1,keepdims=True),[.025,.975],axis=0)
    group_means=(member@y)/member.sum(1,keepdims=True)
    stats={}
    for j,k in enumerate(keys):
        x=y[:,j];loo=(y.sum(0)[j]-x)/(n-1)
        stats[k]=dict(mean=float(v[j]),median=float(np.median(x)),interval=ci[:,j].tolist(),family_interval=family_ci[:,j].tolist(),equal_group=float(group_means[:,j].mean()),by_group=dict(zip(groups,group_means[:,j].tolist())),signs=[int((x>1e-8).sum()),int((abs(x)<=1e-8).sum()),int((x< -1e-8).sum())],loo=[float(loo.min()),float(loo.max())])
    return dict(n=n,groups=groups,metrics=stats)
def run(rows,cohorts,receipts,folder):
    fam=read(BASE/'studies/s85/families.json')
    result={'receipts':receipts}
    detail=[]
    text=['# LoopMargin на полных ответах TOFU · S84','На первом месте дополнительные 21 модель. S81 приведена отдельно. Выборка из 27 включает обе серии. Для обеих серий использована одна инициализация и те же авторы. Интервалы по чекпойнтам и группам описательные.','Основное сравнение Early минус Middle по точности токенов защищаемых ответов на d−1, в п.п. S означает изменение NLL удаляемых ответов за вычетом изменения NLL сохраняемых относительно полной записи. Положительное S соответствует более избирательному подавлению. Отрицательная разность truth_worst означает уменьшение разрыва с переобученной моделью.']
    for baseline in ('middle','two'):
        section=result[baseline]={}
        diff={t:rows[t,'early']-rows[t,baseline] for t in cohorts['all27']}
        for t,z in diff.items():
            detail.append(dict(model=t,series='S81' if t in cohorts['S81'] else 'S84',family=fam[t],baseline=baseline,**dict(zip(keys,z))))
        text+=['','## Early минус '+baseline,'','| Выборка | n | Сохранность d−1 | 95% ДИ по моделям | 95% ДИ по группам | + / = / − | ΔS на d−1 | ΔS на d | ΔS на d+3 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for cohort in ('S84','S81','all27'):
            for remove in ([],['muon'],['ouro'],['muon','ouro']):
                tags=[t for t in cohorts[cohort] if fam[t] not in remove]
                name=cohort+(' без '+' и '.join(remove) if remove else '')
                item=section[name]=summary(diff,tags,fam)
                m=item['metrics'];v=m['R_early']
                fmt=lambda a:' … '.join(f'{x:+.4f}' for x in a)
                signs=' / '.join(map(str,v['signs']))
                text.append(f"| {name} | {len(tags)} | {v['mean']:+.4f} | {fmt(v['interval'])} | {fmt(v['family_interval'])} | {signs} | {m['S_early']['mean']:+.6f} | {m['S']['mean']:+.6f} | {m['S_late']['mean']:+.6f} |")
    (folder/'comparison.json').write_text(json.dumps(result,allow_nan=False,indent=2))
    (folder/'REPORT_RU.md').write_text('\n'.join(text)+'\n')
    with (folder/'paired.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=list(detail[0]));wr.writeheader();wr.writerows(detail)
    return result
if __name__=='__main__':run(*inputs(),D)
