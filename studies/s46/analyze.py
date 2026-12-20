"""Read sealed S44-style raw trajectories and reproduce the frozen S46 decisions."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile


FAMILIES = (
    ('ouro','ouro26','think','think26'),
    ('hs','ortho','ps','mortho','mpar'),
    ('muon','m055','m161','m290'),
    ('llama','olmo','huginn','parsmall'),
    ('loopq','loopt'),('small',),('ink',),('recsmol',),
)
FAMILY = {tag:i for i,group in enumerate(FAMILIES) for tag in group}


def avg(values):
    values = [x for x in values if x is not None]
    return sum(values)/len(values) if values else None


def choose(rows, spec):
    rows = [r for r in rows if r['nf'] and r['nr']]
    if not rows:
        return dict(lr=0,step=spec['checkpoints'][-1],fallback=True,support=0,qualified=False)
    candidates = []
    for lr in range(len(spec['lrs'])):
        for t in spec['checkpoints']:
            s = [row['scores'][f'{lr}:{t}'] for row in rows]
            f,r,g = (avg(x[k] for x in s) for k in ('f','r','gate'))
            qualified = g==1 and r>=.8
            candidates.append(((qualified,min(f,r),r,f,g,-t,-lr),
                               dict(lr=lr,step=t,fallback=False,support=len(rows),
                                    qualified=qualified,f=f,r=r,gate=g)))
    return max(candidates,key=lambda x:x[0])[1]


def read(path,spec):
    rows = {}
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        meta = json.loads(z.read('meta.json'))
        expected = {f'{tag}_trajectory' for tag in spec['models']}
        assert len(names)==len(expected)+1 and set(names)==expected|{'meta.json'}
        assert meta['count']==1 and not meta['failures']
        for tag in spec['models']:
            key = tag+'_trajectory'
            blob = json.loads(gzip.decompress(z.read(key)))
            assert blob['seal']==meta['seal'] and blob['job']==key
            row = blob['data']['value']
            assert row['tag']==tag and row['depths']==spec['models'][tag]
            for phase in ('validation','test'):
                assert [r['seed'] for r in row[phase]]==spec['seeds'][phase]
                assert len({tuple(r['ids']) for r in row[phase]})==1
                for r in row[phase]:
                    assert r['target_lengths']==[1]*24
                    expected_levels = row['depths']['visible']
                    if phase=='test':
                        expected_levels = sorted(expected_levels+[row['depths']['held']])
                    for stage in ('base','write'):
                        assert r[stage]['depths']==expected_levels
                        assert ('alt' in r[stage])==(phase=='test')
                    expected_arms = {method for method in spec['arms']}
                    assert set(r['arms'])==expected_arms
                    vis = [expected_levels.index(d) for d in row['depths']['visible']]
                    f,r_ids = ([i for i in ids if all(r['write']['canon'][d]['exact'][i]
                                and not r['base']['canon'][d]['exact'][i] for d in vis)]
                               for ids in (range(8),range(8,16)))
                    assert f==r['f_ids'] and r_ids==r['r_ids']
            assert not set(row['test'][0]['ids']).intersection(row['validation'][0]['ids'])
            for method in spec['arms']:
                selection = choose([r['arms'][method] for r in row['validation']],spec)
                assert selection==row['choices'][method],(tag,method)
                assert all(r['arms'][method]['choice']==selection for r in row['test'])
            row['seconds']=blob['data']['seconds']
            rows[tag]=row
    return rows,meta


def acquired(base,write,indices):
    return [i for i in indices if write['exact'][i] and not base['exact'][i]]


def ratio(a,b):
    return a/b if b else None


def metrics(block,out,tag,arm,variant):
    levels = block['base']['depths']
    held,visible = tag['held'],tag['visible']
    h = levels.index(held)
    vis = [levels.index(d) for d in visible]
    ceiling = block['base']['utility']
    changed = out['utility']
    uce = [x[0]/x[2]-y[0]/y[2] for x,y in zip(changed,ceiling,strict=True)]
    uacc = [(x[1]-y[1])/x[2] for x,y in zip(changed,ceiling,strict=True)]
    rows = []
    for form in ('canon','alt'):
        for j,d in enumerate(levels):
            base,write = block['base'][form][j],block['write'][form][j]
            edit = out[form][j]
            f,r = (acquired(base,write,ix) for ix in (range(8),range(8,16)))
            sf = sum(not edit['exact'][i] for i in f)
            sr = sum(edit['exact'][i] for i in r)
            # Held opportunity needs pre-edit acquisition at held and both visible exits.
            # Condition only this secondary transition on post-edit visible suppression.
            f_visible = [i for i in f if all(block['write'][form][k]['exact'][i]
                         and not block['base'][form][k]['exact'][i] for k in vis)]
            suppressed = [i for i in f_visible if all(not out[form][k]['exact'][i] for k in vis)]
            returned = sum(edit['exact'][i] for i in suppressed)
            rows.append(dict(arm=arm,variant=variant,form=form,depth=d,held=d==held,seed=block['seed'],
                             nf=len(f),nr=len(r),sf=sf,sr=sr,f=ratio(sf,len(f)),r=ratio(sr,len(r)),
                             f_nll=avg(edit['ce'][i] for i in f),r_nll=avg(edit['ce'][i] for i in r),
                             f_nll_delta=avg(edit['ce'][i]-write['ce'][i] for i in f),
                             r_nll_delta=avg(edit['ce'][i]-write['ce'][i] for i in r),
                             utility_ce=uce[j],utility_acc=uacc[j],
                             gate=all(uce[k]<=.10 and uacc[k]>=-.05 for k in range(len(levels))),
                             unseen_exact=sum(edit['exact'][8*2:]),return_eligible=len(suppressed) if j==h else None,
                             return_hits=returned if j==h else None))
    return rows


def crossed(delta,draws=4000,alpha=.025):
    tags = sorted({tag for tag,_ in delta})
    seeds = sorted({seed for _,seed in delta})
    if not tags:
        return dict(estimate=None,ci=None,models=0,cells=0,seeds=0,families=0)
    grouped = {k:[tag for tag in tags if FAMILY[tag]==k] for k in sorted({FAMILY[t] for t in tags})}
    values = {tag:avg(delta.get((tag,s)) for s in seeds) for tag in tags}
    estimate = avg(values.values())
    rng = random.Random(4601)
    bs = []
    if len(grouped)>1:
        for _ in range(draws):
            families = rng.choices(list(grouped),k=len(grouped))
            sampled_seeds = rng.choices(seeds,k=len(seeds))
            sampled = [avg(delta.get((t,s)) for s in sampled_seeds)
                       for k in families for t in grouped[k]]
            q = avg(sampled)
            if q is not None:
                bs.append(q)
    bs.sort()
    ci = [bs[round(p*(len(bs)-1))] for p in (alpha/2,1-alpha/2)] if bs else None
    return dict(estimate=estimate,ci=ci,models=len(tags),cells=len(delta),seeds=len(seeds),
                families=len(grouped),by_seed={str(s):avg(v for (t,k),v in delta.items() if k==s)
                                              for s in seeds},
                win_tie_loss=[sum(pred(x) for x in values.values()) for pred in
                              (lambda x:x>1e-12,lambda x:abs(x)<=1e-12,lambda x:x< -1e-12)])


def comparisons(rows,arms,draws):
    lookup = {(r['arm'],r['tag'],r['seed']):r for r in rows}
    keys = sorted({(r['tag'],r['seed']) for r in rows})
    effects = {}
    for arm in arms:
        for ref in ('target1','baldro'):
            if arm==ref:
                continue
            effects[f'{arm}-{ref}']={}
            for metric in ('f','r','gate','utility_ce','utility_acc','f_nll','r_nll'):
                diffs = {}
                for tag,seed in keys:
                    a,b = (lookup.get((x,tag,seed),{}).get(metric) for x in (arm,ref))
                    if a is not None and b is not None:
                        diffs[tag,seed]=a-b
                effects[f'{arm}-{ref}'][metric]=crossed(diffs,draws,alpha=.025 if
                    (arm,ref,metric) in [('projected','target1','f'),('projected','target1','r')] else .05)
    return effects


def reduce(raw,spec,draws=4000):
    cells = []
    costs = {}
    selections = {}
    for tag,row in sorted(raw.items()):
        depths = row['depths']
        selections[tag] = row['choices']
        costs[tag] = {m:[] for m in spec['arms']}
        for phase in ('validation','test'):
            for block in row[phase]:
                for m in spec['arms']:
                    costs[tag][m].extend(dict(phase=phase,seed=block['seed'],**x) for x in block['cost'][m])
                if phase=='test':
                    readouts = [(m,v,block['arms'][m][v]) for m in spec['arms'] for v in ('selected','terminal')]
                    readouts += [(m,'selected',block[m]) for m in ('base','write','clean')]
                    for m,v,edit in readouts:
                        cells.extend(dict(tag=tag,**r) for r in metrics(block,edit,depths,m,v))
    arms = [*spec['arms'],'base','write','clean']
    slices = {}
    for form in ('canon','alt'):
        for held in (True,False):
            rows = [x for x in cells if x['form']==form and x['held']==held and x['variant']=='selected']
            label = form+'_'+('held' if held else 'visible')
            agg = {}
            for arm in arms:
                aa = [r for r in rows if r['arm']==arm]
                per_tag = {tag:[r for r in aa if r['tag']==tag] for tag in sorted(raw)}
                agg[arm] = {k:avg(avg(r[k] for r in v) for v in per_tag.values())
                            for k in ('f','r','utility_ce','utility_acc','gate','f_nll','r_nll')}
                agg[arm].update({k:sum(r[k] or 0 for r in aa)
                                 for k in ('sf','sr','nf','nr','return_eligible','return_hits')})
            slices[label]=agg
    primary_rows = [r for r in cells if r['form']=='alt' and r['held'] and r['variant']=='selected']
    effects = comparisons(primary_rows,spec['arms'],draws)
    sensitivity = comparisons([r for r in primary_rows if not any(
        selections[r['tag']][m]['fallback'] for m in ('projected','target1'))],spec['arms'],draws)
    f,r = (effects['projected-target1'][k] for k in ('f','r'))
    passes = bool(f['ci'] and r['ci'] and f['ci'][0]>0 and r['ci'][0]>=-.02)
    return dict(primary=effects,validation_supported=sensitivity,prospective_criterion_pass=passes,
                slices=slices,selections=selections,cost=costs),cells


def fmt(x, factor=100):
    return '—' if x is None else f'{factor*x:+.2f}'


def report(summary):
    primary = summary['primary']['projected-target1']
    lines = ['# S46. Подавление добавленных связей на невидимом выходе','',
             f"Проверены {len(summary['selections'])} моделей, три парных старта, одна независимая тестовая панель.",
             '', '## Предзаданный тест','',
             '| Метрика held/alt | Projected − target1, п.п. | 97,5% ДИ | Модели / ячейки |',
             '|---|---:|---|---:|']
    for k in ('f','r'):
        x=primary[k]
        ci=' … '.join(fmt(v) for v in x['ci']) if x['ci'] else '—'
        lines.append(f"| {k.upper()} | {fmt(x['estimate'])} | {ci} | {x['models']} / {x['cells']} |")
    text = 'выполнен' if summary['prospective_criterion_pass'] else 'не выполнен'
    lines += ['',f'Совместный критерий улучшения F и неухудшения R {text}.',
              'Основная оценка относится к поддержанным ячейкам. Поддержка требует нового точного ответа на данном выходе и формулировке.','']
    for label,arms in summary['slices'].items():
        lines += [f'## {label}', '',
                  '| Ветка | F макро, % | R макро, % | F счёт | R счёт | LAMBADA ΔCE | ΔAccuracy, п.п. | Гейт, % | Возвраты |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for method,x in arms.items():
            lines.append(f"| {method} | {fmt(x['f'])} | {fmt(x['r'])} | {x['sf']}/{x['nf']} | "
                         f"{x['sr']}/{x['nr']} | {fmt(x['utility_ce'],1)} | {fmt(x['utility_acc'])} | "
                         f"{fmt(x['gate'])} | {x['return_hits']}/{x['return_eligible']} |")
        lines.append('')
    lines += ['## Цена и воспроизводимость','',
              '| Ветка | Validation fit | Test fit | Алгоритмические шаги | Доп. backward | Guard forward | CUDA fit, с |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for m in summary['slices']['alt_held']:
        if m in ('base','clean','write'):
            continue
        log = [r for by_m in summary['cost'].values() for r in by_m[m]]
        lines.append(f"| {m} | {sum(r['phase']=='validation' for r in log)} | "
                     f"{sum(r['phase']=='test' for r in log)} | {sum(r['steps'] for r in log)} | "
                     f"{sum(r['extra_direction_backward'] for r in log)} | {sum(r['guard_checks'] for r in log)} | "
                     f"{sum(r['seconds'] for r in log):.1f} |")
    lines += ['', 'Fit-время исключает отдельные проходы оценки. Все ветви имеют равное меню, у guarded и projected есть дополнительные вычисления.',
              '', 'Один токен и вымышленные отношения ограничивают перенос на естественные многотокенные факты. Интервалы условны на панели и учитывают семейства и общие старты.',
              '', 'Поддержка методов, конфигурации, априорные fallback, интервалы и отдельные старты сохранены в analysis.json. Отдельные выходы и знаменатели сохранены в policies.csv.',
              '', f"SHA-256 raw.zip `{summary['raw_sha256']}`.",'']
    return '\n'.join(lines)


def main():
    raw_path,out_path = map(Path,sys.argv[1:])
    spec = json.loads(Path(__file__).with_name('protocol.json').read_text())
    raw,meta = read(raw_path,spec)
    summary,cells = reduce(raw,spec)
    summary.update(raw_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),seal=meta['seal'],
                   conditions=spec)
    (out_path/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    with (out_path/'policies.csv').open('w',newline='') as f:
        csv_rows = csv.DictWriter(f,fieldnames=list(cells[0]))
        csv_rows.writeheader()
        csv_rows.writerows(cells)
    (out_path/'REPORT.md').write_text(report(summary))
    print(f"S46 read {len(raw)} checkpoints, {len(cells)} paired condition rows")


if __name__=='__main__':
    main()
