"""Verify a sealed S65 raw archive, then score depth transitions offline."""

import csv
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import zipfile

HERE = Path(__file__).resolve().parent


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def ratio(a, b):
    return a / b if b else None


def transitions(block, metric, form, comparator, depths, subset):
    # Base knowledge is checked against every declared official spelling.
    base = block["base"][form]
    write = block["write"][form]
    out = comparator[form]
    counts = {}
    for kind, src, wanted in [("f", range(8), 0), ("r", range(8, 16), 1)]:
        cohort = [
            i
            for i in src
            if i in subset
            and all(r["exact"][i] for r in write)
            and not any(r["any_alias"][i] for r in base)
        ]
        visible = [
            i for i in cohort if all(out[j][metric][i] == wanted for j in (1, 3))
        ]
        counts.update(
            {
                kind + "_n": len(cohort),
                kind + "_vis": len(visible),
                kind
                + "_all": sum(
                    all(out[j][metric][i] == wanted for j in (0, 2, 4)) for i in visible
                ),
            }
        )
        for key, j in [("before", 0), ("inside", 2), ("after", 4)]:
            counts[kind + "_" + key] = sum(out[j][metric][i] != wanted for i in visible)
            if kind == "f":
                counts[kind + "_aliases_" + key] = sum(
                    out[j]["any_alias"][i] > 0 for i in visible
                )
    return counts


def quality(out, ref):
    pairs = list(zip(out, ref, strict=True))
    assert all(a[2] == b[2] and a[2] > 0 for a, b in pairs)
    ce = [(a[0] - b[0]) / a[2] for a, b in pairs]
    acc = [(a[1] - b[1]) / a[2] for a, b in pairs]
    return dict(
        gate=all(x <= 0.10 and y >= -0.05 for x, y in zip(ce, acc, strict=True)),
        ce=ce,
        acc=acc,
    )


def rows_read(path, spec):
    rows = []
    want = {f"{tag}_trajectory" for tag in spec["models"]}
    expected = [(p, s) for p in spec["panels"] for s in spec["seeds"]["test"]]
    panel_ids = {}
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == 28 and set(z.namelist()) == want | {"meta.json"}
        meta = json.loads(z.read("meta.json"))
        assert not meta["failures"] and meta["count"] == 1
        for tag, d in spec["models"].items():
            key = tag + "_trajectory"
            blob = json.loads(gzip.decompress(z.read(key)))
            assert blob["seal"] == meta["seal"] and blob["job"] == key
            v = blob["data"]["value"]
            assert v["tag"] == tag and v["depths"] == d
            assert [(b["panel"], b["seed"]) for b in v["test"]] == expected
            for b in v["test"]:
                panel, seed = b["panel"], b["seed"]
                assert len(set(b["ids"])) == 24 and len(b["target_lengths"]) == 24
                assert all(2 <= n <= 9 for n in b["target_lengths"])
                assert panel_ids.setdefault(panel, b["ids"]) == b["ids"]
                levels = [
                    d["held"],
                    d["visible"][0],
                    d["inside"],
                    d["visible"][1],
                    d["after"],
                ]
                assert levels == list(range(levels[0], levels[0] + 5))
                assert set(b["arms"]) == set(spec["arms"])
                methods = {m: b[m] for m in ("base", "write", "clean")}
                for m, arm in b["arms"].items():
                    assert (
                        arm["choice"]["lr"] == 0
                        and arm["choice"]["step"] in spec["checkpoints"]
                    )
                    methods[m] = arm["selected"]
                for method, output in methods.items():
                    assert output["depths"] == levels
                    metrics = {}
                    for ref in ("base", "write"):
                        q = quality(output["utility"], methods[ref]["utility"])
                        metrics.update(
                            {
                                ref + "_gate": q["gate"],
                                ref + "_ce": mean(q["ce"]),
                                ref + "_acc": mean(q["acc"]),
                            }
                        )
                        for j in range(len(levels)):
                            metrics[ref + f"_ce_{j}"] = q["ce"][j]
                            metrics[ref + f"_acc_{j}"] = q["acc"][j]
                    cost = b["cost"].get(method)
                    seconds = (
                        None
                        if cost is None
                        else (cost[0] if isinstance(cost, list) else cost)["seconds"]
                    )
                    for form in ("canon", "alt"):
                        for data in output[form]:
                            assert all(
                                len(data[k]) == 24 for k in ("exact", "ce", "any_alias")
                            )
                            assert all(
                                a <= c
                                for a, c in zip(
                                    data["exact"], data["any_alias"], strict=True
                                )
                            )
                        for subset, ids in [
                            ("all", range(24)),
                            (
                                "2-3",
                                [
                                    i
                                    for i, n in enumerate(b["target_lengths"])
                                    if n <= 3
                                ],
                            ),
                            (
                                "4-9",
                                [
                                    i
                                    for i, n in enumerate(b["target_lengths"])
                                    if n >= 4
                                ],
                            ),
                        ]:
                            for metric in ("exact", "any_alias"):
                                row = dict(
                                    tag=tag,
                                    panel=panel,
                                    seed=seed,
                                    method=method,
                                    form=form,
                                    metric=metric,
                                    length=subset,
                                    fit_seconds=seconds,
                                    **metrics,
                                )
                                row.update(
                                    transitions(b, metric, form, output, levels, ids)
                                )
                                rows.append(row)
    assert len(set(sum(panel_ids.values(), []))) == 24 * len(spec["panels"])
    return rows, meta


def contrast(rows, key, groups, *, alpha=0.05, panels_resampled=False, draws=4000):
    per = {
        (r["tag"], r["panel"], r["seed"]): r[key] for r in rows if r[key] is not None
    }
    tags = sorted({t for t, _, _ in per})
    families = {
        g: [t for t in tags if groups[t] == g]
        for g in sorted({groups[t] for t in tags})
    }
    panels = sorted({p for _, p, _ in per})
    seeds = sorted({s for _, _, s in per})

    def tag_mean(t, ps, ss):
        return mean(mean(per.get((t, p, s)) for s in ss[p]) for p in ps)

    by_model = {t: tag_mean(t, panels, {p: seeds for p in panels}) for t in tags}
    rng = random.Random(5109)
    samples = []
    if len(families) > 1:
        for _ in range(draws):
            ps = rng.choices(panels, k=len(panels)) if panels_resampled else panels
            ss = {p: rng.choices(seeds, k=len(seeds)) for p in panels}
            v = mean(
                tag_mean(t, ps, ss)
                for f in rng.choices(list(families), k=len(families))
                for t in families[f]
            )
            if v is not None:
                samples.append(v)
        samples.sort()
    bounds = (
        [samples[round(q * (len(samples) - 1))] for q in (alpha / 2, 1 - alpha / 2)]
        if samples
        else None
    )
    return dict(
        estimate=mean(by_model.values()),
        ci=bounds,
        models=len(tags),
        cells=len(per),
        by_model=by_model,
        by_panel={
            p: mean(mean(per.get((t, p, s)) for s in seeds) for t in tags)
            for p in panels
        },
        by_seed={
            s: mean(mean(per.get((t, p, s)) for p in panels) for t in tags)
            for s in seeds
        },
    )


def tallies(rows, kind):
    return {
        col: sum(r[kind + "_" + col] for r in rows)
        for col in ("n", "vis", "all", "before", "inside", "after")
    }


def summarize(rows, groups, methods, draws=4000):
    cube = {}
    for form in ("canon", "alt"):
        for modes in ("exact", "any_alias"):
            label = form + "_" + modes
            cube[label] = {}
            for method in methods:
                part = [
                    r
                    for r in rows
                    if r["form"] == form
                    and r["metric"] == modes
                    and r["method"] == method
                    and r["length"] == "all"
                ]
                for r in part:
                    for k in ("f", "r"):
                        r[k + "_contrast"] = ratio(
                            r[k + "_before"] - r[k + "_inside"], r[k + "_vis"]
                        )
                        r[k + "_all_rate"] = ratio(r[k + "_all"], r[k + "_n"])
                    a, b = r["f_all_rate"], r["r_all_rate"]
                    r["pair"] = a * b if a is not None and b is not None else None
                cube[label][method] = entry = dict(
                    pair=contrast(part, "pair", groups, draws=draws)
                )
                for k in ("f", "r"):
                    primary = form == "canon" and modes == "exact" and False
                    alpha = 0.025 if primary else 0.05
                    entry[k] = dict(
                        tally=tallies(part, k),
                        contrast=contrast(
                            part, k + "_contrast", groups, alpha=alpha, draws=draws
                        ),
                        all5=contrast(part, k + "_all_rate", groups, draws=draws),
                        panel={
                            p: tallies([r for r in part if r["panel"] == p], k)
                            for p in sorted({r["panel"] for r in part})
                        },
                        seed={
                            str(s): tallies([r for r in part if r["seed"] == s], k)
                            for s in sorted({r["seed"] for r in part})
                        },
                        base_gate=tallies([r for r in part if r["base_gate"]], k),
                        write_gate=tallies([r for r in part if r["write_gate"]], k),
                        no_extra=contrast(
                            [
                                r
                                for r in part
                                if groups[r["tag"]] not in ("ouro", "recsmol", "ink")
                            ],
                            k + "_contrast",
                            groups,
                            alpha=alpha,
                            draws=draws,
                        ),
                    )
                    if primary:
                        entry[k]["panel_sensitivity"] = contrast(
                            part,
                            k + "_contrast",
                            groups,
                            alpha=alpha,
                            panels_resampled=True,
                            draws=draws,
                        )
                entry["f_alias_returns_same_cohort"] = [
                    sum(r["f_aliases_" + p] for r in part)
                    for p in ("before", "inside", "after")
                ]
    qrows = [
        r
        for r in rows
        if r["form"] == "canon" and r["metric"] == "exact" and r["length"] == "all"
    ]
    quality_summary = {}
    for method in methods:
        q = [r for r in qrows if r["method"] == method]
        quality_summary[method] = dict(
            n=len(q), fit_seconds=sum(r["fit_seconds"] or 0 for r in q)
        )
        for ref in ("base", "write"):
            quality_summary[method][ref] = dict(
                passed=sum(r[ref + "_gate"] for r in q),
                ce=mean(r[ref + "_ce"] for r in q),
                acc=mean(r[ref + "_acc"] for r in q),
                ce_depth=[mean(r[ref + f"_ce_{j}"] for r in q) for j in range(5)],
                acc_depth=[mean(r[ref + f"_acc_{j}"] for r in q) for j in range(5)],
            )
    length = {
        m: {
            k: {
                group: tallies(
                    [
                        r
                        for r in rows
                        if r["method"] == m
                        and r["form"] == "canon"
                        and r["metric"] == "exact"
                        and r["length"] == group
                    ],
                    k,
                )
                for group in ("2-3", "4-9")
            }
            for k in ("f", "r")
        }
        for m in methods
    }
    return dict(depths=cube, quality=quality_summary, by_length=length)


def percent(x):
    return "—" if x is None else f"{100*x:.2f}"


def report(summary):
    lines = [
        "# S65. Скрытые выходы на публичных многотокенных фактах",
        "",
        "27 чекпойнтов, шесть непересекающихся панелей, три парных старта на панель.",
        "Числа ниже условны на фактах, приобретённых на всех пяти выходах.",
        "",
    ]
    for label, methods in summary["depths"].items():
        lines += [
            f"## {label}",
            "",
            "| Метод | Роль | Видимая успешность / приобретено | Ошибки раньше / внутри / позже | Δ раньше − внутри, п.п. [ДИ] | Модели / ячейки | Совместный F/R на 5 выходах, % |",
            "|---|---|---:|---|---|---|---:|",
        ]
        for m, v in methods.items():
            for kind in ("f", "r"):
                d = v[kind]
                a = d["tally"]
                c = d["contrast"]
                ci = " … ".join(map(percent, c["ci"])) if c["ci"] else "—"
                lines.append(
                    f"| {m} | {kind.upper()} | {a['vis']}/{a['n']} | {a['before']}/{a['inside']}/{a['after']} | "
                    f"{percent(c['estimate'])} [{ci}] | {c['models']}/{c['cells']} | "
                    f"{percent(v['pair']['estimate']) if kind=='r' else ''} |"
                )
        lines.append("")
    lines += [
        "В таблицах выше S65 первый выход открыт для всех десяти вариантов. Столбец «раньше» к скрытым выходам у них не относится. Смотрите раздельную проверку в локальном отчёте.",
        "",
    ]
    lines += [
        "## LAMBADA на пяти выходах",
        "",
        "| Метод | Гейт к base | Гейт к write | ΔCE к base / write | ΔAccuracy к base / write, п.п. | Fit, с |",
        "|---|---:|---:|---|---|---:|",
    ]
    for m, q in summary["quality"].items():
        a, b = q["base"], q["write"]
        lines.append(
            f"| {m} | {a['passed']}/{q['n']} | {b['passed']}/{q['n']} | "
            f"{a['ce']:+.3f} / {b['ce']:+.3f} | {percent(a['acc'])} / {percent(b['acc'])} | "
            f"{q['fit_seconds']:.1f} |"
        )
    lines += [
        "",
        "Интервалы в этом файле описательные, 95% (500 повторов). Основной тест с 20 000 повторами и проверка U выполняются отдельно.",
        "По панелям, стартам, длине, проверкам гейта и псевдонимам приведены отдельные знаменатели в analysis.json.",
        "Целевая последовательность — точный префикс ответа. Варианты имени ограничены разметкой источника.",
        "Геометрия оценивает разницу глубин в одной правке. Экстраполяция за штатную глубину отделена в анализе чувствительности.",
        "",
        f"SHA-256 raw.zip `{summary['raw_sha256']}`.",
        "",
    ]
    return "\n".join(lines)


def run(path, out):
    spec = json.loads(HERE.joinpath("protocol.json").read_text())
    groups = json.loads(HERE.joinpath("families.json").read_text())
    rows, meta = rows_read(path, spec)
    summary = summarize(
        rows, groups, ["base", "write", "clean", *spec["arms"]], draws=500
    )
    summary.update(meta=meta, raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with (out / "policies.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out / "analysis.json").write_text(json.dumps(summary, allow_nan=False))
    (out / "REPORT.md").write_text(report(summary))
    print(f"S65 verified 27 trajectories and {len(rows)} condition rows", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]))
