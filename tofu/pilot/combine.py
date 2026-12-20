"""Combine complete paired results. No model-specific selection."""
from pathlib import Path
import csv,statistics,json,hashlib,io,zipfile,math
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
def read(p):return json.loads(p.read_bytes())
def main():
 rows=[];receipts={}
 for n in (76,77):
    folder,spec,receipts[n]=source(n)
    data=(folder/'policies.csv').read_bytes()
    names={k:read(BASE/'weights.json')[k]['name'] for k in spec['tags']}
    items=list(csv.DictReader(io.StringIO(data.decode())))
    arms=spec['arms']+['base','full','clean']
    assert len(items)==10*len(names)
    assert {(q['tag'],q['method'],q['split']) for q in items}=={(t,m,'05') for t in names for m in arms}
    rows.extend(dict(series=n,checkpoint=names[q['tag']],**q) for q in items)
 assert len(rows)==60 and len(set(r['tag'] for r in rows))==6
 with (D/'pilot6.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 (D/'receipts.json').write_text(json.dumps(receipts,indent=2))
 means={};counts={}
 metrics=('S','R','F_delta_d','R_delta_d','truth_worst','truth_d','S_min','R_min','U_delta_nll','train_seconds')
 for arm in arms:
    g=[x for x in rows if x['method']==arm]
    assert len(g)==6
    means[arm]={k:statistics.mean(float(x[k]) for x in g) for k in metrics}
    assert all(map(math.isfinite,means[arm].values()))
    counts[arm]={k:sum(int(x[k]) for x in g) for k in ('strict','tradeoff','dominates_fixed')}
 lines=['# Пилот Adaptive LoopMargin · TOFU Forget05','',
 'Средние по шести моделям. S — разность изменений NLL на удаляемых и сохраняемых фактах при штатной глубине. R — изменение точности сохраняемых токенов в п.п. при той же глубине. Для обеих величин больше лучше, с проверкой отклонения от эталона clean. Худший разрыв берётся по пяти глубинам, меньше лучше.','',
 'Метод | S | R | Худший разрыв | Строгий критерий из 6 | Компромисс из 6 | Лучше 50/50 по двум метрикам из 6 | Время правки, с',
 '---|---:|---:|---:|---:|---:|---:|---:']
 for arm in arms:
    a=means[arm];c=counts[arm]
    values=[str(c[k]) for k in ('strict','tradeoff','dominates_fixed')] if arm in ('length','confidence','depth') else ['—']*3
    lines.append(' | '.join([arm,f"{a['S']:.5f}",f"{a['R']:.3f}",f"{a['truth_worst']:.5f}",*values,f"{a['train_seconds']:.1f}"]))
 lines+=['','## Предварительный критерий','']
 for m in ('depth','length','confidence'):
    a=means[m]
    ok=counts[m]['tradeoff']>=4 and a['S']>means['fixed50']['S'] and a['R']>means['fixed50']['R'] and a['truth_worst']<=means['margin3']['truth_worst']
    lines.append(f"- {m} — "+('пройден' if ok else 'не пройден'))
 lines+=['','Основной вариант — depth. Один seed и только Forget05. Проверять индивидуальные результаты в pilot6.csv, включая поведение на других глубинах и сохранность контрольных ответов. Строгий критерий и компромисс заданы до запуска.']
 (D/'REPORT6_RU.md').write_text('\n'.join(lines)+'\n')
 print('verified 60 rows, 6 models')
if __name__=='__main__':main()
