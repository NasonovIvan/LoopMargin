"""Combine complete TOFU runs without counting nested splits as independent experiments."""
from pathlib import Path
import csv,json,hashlib,statistics,math,io,zipfile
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
def validate(rows,tags):
    arms=['base','full','clean','margin3','baldro','mean','simnpo']
    expected={(t,k,m) for t in tags for k in ('01','05','10') for m in arms}
    assert len(rows)==len(expected) and {(r['tag'],r['split'],r['method']) for r in rows}==expected
    for r in rows:
        assert int(r['authors'])==2*int(r['split'])
        assert all(math.isfinite(float(r[f])) for f in ('truth_worst','retain_delta_acc_pp','U_delta_nll'))
    return arms
def merge():
    catalog=json.loads((BASE/'weights.json').read_bytes())
    models={}
    rows=[];receipts={}
    for n in range(67,76):
        folder,spec,receipts[n]=source(n)
        tags=models[n]={k:catalog[k]['name'] for k in spec['tags']}
        data=(folder/'policies.csv').read_bytes()
        z=list(csv.DictReader(io.StringIO(data.decode())))
        validate(z,tags)
        rows.extend(dict(series=n,checkpoint=tags[r['tag']],**r) for r in z)
    arms=validate(rows,[t for v in models.values() for t in v])
    assert len(rows)==567
    with (D/'all27.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (D/'receipts.json').write_text(json.dumps(receipts,indent=2))
    report=['# TOFU · 27 чекпойнтов','', 'Меньше разрыв с эталоном по глубинам лучше. Изменение точности на сохраняемых ответах рассчитано относительно адаптера, обученного на всех авторах. Среднее по всем моделям без исключения слабого усвоения. Доли авторов вложены друг в друга.']
    for k in ('01','05','10'):
        report+=['',f'## Forget {int(k)}%', '', 'Метод | Модели с усвоением | Худший разрыв | Δ сохранности, п.п. | Δ NLL контроля','---|---:|---:|---:|---:']
        for m in arms:
            g=[r for r in rows if r['split']==k and r['method']==m]
            report.append(' | '.join([m,f"{sum(int(r['acquired']) for r in g)}/27"]+[f"{statistics.mean(float(r[c]) for r in g):.4f}" for c in ('truth_worst','retain_delta_acc_pp','U_delta_nll')]))
    (D/'REPORT27.md').write_text('\n'.join(report)+'\n')
if __name__=='__main__':merge()
