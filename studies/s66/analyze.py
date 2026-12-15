"""Only the dev panels enter choose(). The same fixed cohort is used for every arm."""

import csv, gzip, hashlib, json, sys, zipfile, statistics
from pathlib import Path
import numpy as np
from collections import defaultdict


def mean(v):
    x = [t for t in v if t is not None]
    return float(sum(x) / len(x)) if x else None


def pct(a):
    return mean([100 * int(i) for i in a])


def summarize(rows, keys):
    return {k: mean(r[k] for r in rows) for k in keys}


def read(p):
    return json.loads(p.read_bytes())


def valid(s, r):
    return (
        s.get("R") is not None
        and s["R"] + 1e-8 >= r
        and all(s["ce" + str(i)] <= 0.10 and s["acc" + str(i)] >= -5 for i in range(5))
    )


def choose(rows, r, field="F"):
    ok = [i for i, v in enumerate(rows) if valid(v, r)]
    if not ok:
        return 0, False
    return max(ok, key=lambda i: (rows[i][field], rows[i]["R"], -i)), True


def stats(c, v, d, ids):
    a, b = c["base"], c["write"]
    lev = list(range(d - 1, d + 4))

    def hit(x, i, l):
        return x["canon"][x["depths"].index(l)]["errors"][i][0] < 0

    F, R = ids
    f = pct(not any(hit(v, i, l) for l in lev) for i in F)
    r = pct(all(hit(v, i, l) for l in lev) for i in R)
    out = dict(
        F=f,
        R=r,
        Fd=pct(not hit(v, i, d) for i in F),
        Rd=pct(hit(v, i, d) for i in R),
        nf=len(F),
        nr=len(R),
    )
    for j, (u, w) in enumerate(zip(v["utility"], a["utility"])):
        assert u[2] == w[2] and u[2] > 0
        out["ce" + str(j)] = (u[0] - w[0]) / u[2]
        out["acc" + str(j)] = 100 * (u[1] - w[1]) / u[2]
    out["gate"] = int(valid(out, 0)) if R else 0
    out["J"] = f * r / 100 * out["gate"] if F and R else None
    if not (F and R):
        for k in ("F", "R", "Fd", "Rd"):
            out[k] = None
    return out


def extra(c, v, t, d, m):
    b = c["write"]
    a = c["base"]
    lev = v["depths"]

    def hit(x, i, l):
        return x["canon"][lev.index(l)]["errors"][i][0] < 0

    def gained(i, l):
        return hit(b, i, l) and not hit(a, i, l)

    known = [[i for i in rg if gained(i, d)] for rg in (range(8), range(8, 16))]
    F, R = known
    lost = [i for i in F if not hit(v, i, d)]
    item = dict(
        tag=t,
        panel=c["panel"],
        seed=c["seed"],
        method=m,
        d=d,
        depths=lev,
        acquired_d=[len(F), len(R)],
        lost=len(lost),
        returned=sum(any(hit(v, i, l) for l in lev if l != d) for i in lost),
    )
    strict = [[i for i in rg if all(gained(i, l) for l in lev)] for rg in known]
    item["strict"] = [len(z) for z in strict]
    item["wideF"] = pct(not any(hit(v, i, l) for l in lev) for i in strict[0])
    item["wideR"] = pct(all(hit(v, i, l) for l in lev) for i in strict[1])
    item["per_depth"] = []
    for j, l in enumerate(lev):
        pre = b["canon"][j]
        post = v["canon"][j]
        err = []
        weights = []
        for i in range(8):
            if not gained(i, l):
                continue
            g = pre["gradient"][i]
            assert len(g) == c["target_lengths"][i] and min(g) >= 0
            err.append((len(g), int(np.argmax(g)), *post["errors"][i]))
        failures = [q for q in err if q[2] >= 0]
        cues = {
            str(k): [
                sum(last < k for n, p, first, last in err if n > k),
                sum(n > k for n, p, first, last in err),
            ]
            for k in range(4)
        }
        common = [q for q in err if q[0] >= 4]
        u, w = v["wide_utility"][j], a["wide_utility"][j]
        item["per_depth"].append(
            dict(
                depth=l,
                n=len(err),
                errors=len(failures),
                match=sum(p == first for n, p, first, last in failures),
                first=sum(first == 0 for n, p, first, last in failures),
                chance=sum(1 / n for n, p, first, last in failures),
                cue=cues,
                n4=len(common),
                cue4=[sum(last < k for n, p, first, last in common) for k in range(4)],
                failed4=sum(first >= 0 for n, p, first, last in common),
                F=pct(not hit(v, i, l) for i in F),
                R=pct(hit(v, i, l) for i in R),
                Rwrite=pct(hit(b, i, l) for i in R),
                ce=(u[0] - w[0]) / u[2],
                acc=100 * (u[1] - w[1]) / u[2],
            )
        )
    return item


def process(t, cases, spec):
    d = spec["models"][t]["visible"][0]
    dev = spec["dev"]
    arms = spec["arms"]
    lrs = [0] + spec["lrs"]
    assert [(c["panel"], c["seed"]) for c in cases] == [
        (p, i)
        for p in spec["panels"]
        for i in spec["seeds"]["dev" if p in dev else "test"]
    ]
    table = []
    diagnostics = []
    for c in cases:

        def eligible(i):
            return all(
                all(
                    (x["canon"][x["depths"].index(l)]["errors"][i][0] < 0) == k
                    for x, k in [(c["write"], True), (c["base"], False)]
                )
                for l in range(d - 1, d + 4)
            )

        ids = [[i for i in rg if eligible(i)] for rg in (range(8), range(8, 16))]
        assert set(c["arms"]) == set(arms)
        for m in arms:
            assert [x["cost"]["lr"] for x in c["arms"][m]] == lrs[1:]
            for k, v in enumerate([c["write"]] + [x["value"] for x in c["arms"][m]]):
                table.append(
                    dict(
                        tag=t,
                        method=m,
                        panel=c["panel"],
                        seed=c["seed"],
                        idx=k,
                        lr=lrs[k],
                        **stats(c, v, d, ids),
                    )
                )
                if lrs[k] == 0.001 and c["panel"] not in dev:
                    diagnostics.append(extra(c, v, t, d, m))
        if c["panel"] not in dev:
            for m in ["write", "clean"]:
                diagnostics.append(extra(c, c[m], t, d, m))

    def agg(q):
        keys = list(q[0])[6:]
        return summarize(
            [
                summarize([x for x in q if x["panel"] == p], keys)
                for p in sorted({z["panel"] for z in q})
            ],
            keys,
        )

    policies = []
    selected = []
    for m in arms:
        by_lr = [
            [x for x in table if x["method"] == m and x["idx"] == i]
            for i in range(len(lrs))
        ]
        cal = [agg([x for x in q if x["panel"] in dev]) for q in by_lr]
        for r in spec["thresholds"]:
            for field in ["F", "Fd"]:
                k, ok = choose(cal, r, field)
                test = [x for x in by_lr[k] if x["panel"] not in dev]
                z = agg(test)
                policies.append(
                    dict(
                        tag=t,
                        method=m,
                        target=r,
                        criterion=field,
                        lr=lrs[k],
                        dev_ok=int(ok),
                        devF=cal[k]["F"],
                        devR=cal[k]["R"],
                        test_ok=int(valid(z, r)),
                        **z,
                    )
                )
                if r == 95 and field == "F":
                    selected.extend(test)
    return policies, table, diagnostics, selected


def bootstrap(rows, fam, arms, B=10000):
    # Shared random draws for all contrasts. Shapes: model, panel, seed, method, metric.
    lookup = {(r["tag"], r["panel"], r["seed"], r["method"]): r for r in rows}
    tags = sorted({x[0] for x in lookup})
    panels = sorted({x[1] for x in lookup})
    seeds = sorted({x[2] for x in lookup})
    x = np.array(
        [
            [
                [
                    [[lookup[t, p, i, m][k] for k in ("F", "R", "J")] for m in arms]
                    for i in seeds
                ]
                for p in panels
            ]
            for t in tags
        ],
        float,
    )
    assert (np.isfinite(x) == np.isfinite(x[..., :1, :1])).all()
    valid = np.isfinite(x[..., 0, 0])
    groups = sorted({fam[t] for t, f in zip(tags, valid) if f.any()})
    if not groups:
        return {}
    rng = np.random.default_rng(660102)
    v = np.nan_to_num(x[..., :1, :] - x[..., 1:, :]).reshape(valid.size, -1)
    draws = []
    for _ in range(B // 250):
        a = rng.multinomial(
            len(groups), [1 / len(groups)] * len(groups), 250
        ) @ np.array([[fam[t] == g for t in tags] for g in groups], float)
        b = rng.multinomial(len(panels), [1 / len(panels)] * len(panels), 250)
        w = (
            rng.multinomial(len(seeds), [1 / len(seeds)] * len(seeds), 250)[
                :, None, None, :
            ]
            * valid
        )
        j = w.sum(-1)
        h = b[:, None, :] * (j > 0)
        f = a * (h.sum(-1) > 0)

        def norm(y):
            return y / np.maximum(y.sum(-1, keepdims=True), 1)

        mult = norm(w) * norm(h)[..., None] * norm(f)[..., None, None]
        draws.extend((mult.reshape(250, -1) @ v)[f.sum(-1) > 0])
    if not draws:
        return {}
    z = np.quantile(
        draws,
        [0.025, 0.975, 0.025 / (len(arms) - 1), 1 - 0.025 / (len(arms) - 1)],
        axis=0,
    ).reshape(4, len(arms) - 1, 3)
    return {m: z[:, i].tolist() for i, m in enumerate(arms[1:])}


def main(raw, folder):
    here = Path(__file__).resolve().parent
    spec = read(here / "protocol.json")
    fam = read(here / "families.json")
    from selector import select

    sel_rows = []
    out = [[], [], [], []]
    with zipfile.ZipFile(raw) as z:
        meta = json.loads(z.read("meta.json"))
        assert not meta["failures"] and len(z.namelist()) == 1 + len(fam)
        for t in fam:
            q = json.loads(gzip.decompress(z.read(t + "_trajectory")))
            assert q["seal"] == meta["seal"] and q["job"] == t + "_trajectory"
            sel_rows.append(select(t, q["data"]["value"]["test"], spec, stats))
            for a, b in zip(out, process(t, q["data"]["value"]["test"], spec)):
                a.extend(b)
    rows, table, diag, sel = out
    with (folder / "policies.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    result = dict(
        fixed_selection=sel_rows,
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
        grid=table,
        stress=diag,
        bootstrap=bootstrap(sel, fam, spec["arms"]),
    )
    (folder / "analysis.json").write_text(
        json.dumps(result, allow_nan=False, separators=(",", ":"))
    )
    lines = [
        "# S66 · Development-selected settings",
        "Target | Method | n | F | R | J | dev feasible | test feasible",
        "---|---|---:|---:|---:|---:|---:|---:",
    ]
    for r in spec["thresholds"]:
        for m in spec["arms"]:
            z = [
                x
                for x in rows
                if x["method"] == m
                and x["target"] == r
                and x["criterion"] == "F"
                and x["F"] != None
            ]
            lines.append(
                " | ".join(
                    map(
                        str,
                        [r, m, len(z)]
                        + [
                            mean(q[k] for q in z)
                            for k in ["F", "R", "J", "dev_ok", "test_ok"]
                        ],
                    )
                )
            )
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
