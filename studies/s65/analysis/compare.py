"""Recompute both studies from raw bytes. Statistical unit = paired cell, then panel, then checkpoint."""

import json, csv, io, zipfile, gzip, hashlib, itertools
import numpy as np
from pathlib import Path
import sys

S = Path(__file__).resolve().parents[1]
D = Path(sys.argv[1]).resolve()
H = S.parents[1]


def read(p):
    return json.loads(p.read_bytes())


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(p, rows):
    with p.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def norm(x):
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return norm(x.item())
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [norm(v) for v in x]
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    return x


def div(x, n):
    return np.divide(x, n, out=np.zeros_like(x, float), where=n != 0)


def avg(x, axis=0):
    s = np.isfinite(x).sum(axis)
    return np.where(s, div(np.nansum(x, axis), s), np.nan)


def mm(x):
    return avg(avg(x, 2), 1)


def counts(x):
    return [sum(x > 1e-8), sum(x < -1e-8), sum(abs(x) <= 1e-8)]


def boot(x, groups, split, B=20000):
    t, p, s, k = x.shape
    valid = np.isfinite(x[..., 0])
    assert (valid[..., None] == np.isfinite(x)).all()
    groups = np.array(groups)
    g = sorted(set(groups[valid.any((1, 2))]))
    gen = np.random.default_rng(590901)
    a = gen.multinomial(len(g), [1 / len(g)] * len(g), size=B) @ np.array(
        [groups == v for v in g], float
    )
    b = np.hstack([gen.multinomial(q, [1 / q] * q, size=B) for q in split if q])
    c = gen.multinomial(s, [1 / s] * s, size=(B, 1))
    v = np.nan_to_num(x).reshape(-1, k)
    samples = []
    for i in range(0, B, 250):
        sl = slice(i, i + 250)
        sw = c[sl, None, :, :]
        den = (valid * sw).sum(-1)
        num = ((den > 0) * b[sl, None, :]).sum(-1)
        hit = a[sl] * (num > 0)
        mult = div(hit, hit.sum(1)[:, None])
        factor = div(mult[:, :, None] * b[sl, None, :], num[:, :, None])
        w = div(factor, den)[:, :, :, None] * sw
        samples.append((w.reshape(len(w), -1) @ v)[hit.sum(1) > 0])
    return np.concatenate(samples)


def flip(d):
    # Two-sided, exact common swap within a panel across valid starts.
    v = avg(d, 1)
    v = v[np.isfinite(v)]
    if not len(v):
        return 1.0
    signs = np.array(list(itertools.product([-1, 1], repeat=len(v))))
    return float((abs(signs @ v) >= abs(v.sum()) - 1e-8).mean())


def holm(ps):
    a = np.argsort(ps)
    out = np.empty(len(a))
    out[a] = np.minimum(
        1, np.maximum.accumulate(np.array(ps)[a] * np.arange(len(a), 0, -1))
    )
    return out


def metric(v, key="exact", form="canon"):
    x = np.array([q[key] for q in v[form]]).T
    assert x.shape == (24, 5) and np.isfinite(x).all()
    return x


def cell(c, v, pre):
    def hits(z, form="canon"):
        return metric(z, "exact", form).astype(bool)

    def cohort(form):
        return hits(c["write"], form).all(1) & ~metric(
            c["base"], "any_alias", form
        ).any(1)

    def qual(ref):
        a, b = np.array(v["utility"]), np.array(c[ref]["utility"])
        assert (
            a.shape == (5, 3)
            and np.array_equal(a[:, 2], b[:, 2])
            and (a[:, 2] > 0).all()
        )
        ce, acc = ((a[:, :2] - b[:, :2]) / a[:, 2:]).T
        return (
            float((ce <= 0.10).all() and (acc >= -0.05).all()),
            ce.mean(),
            100 * acc.mean(),
        )

    gate, ce, acc = qual("base")
    gateW = qual("write")[0]
    known = cohort("canon")
    f, r = known[:8], known[8:16]
    out = hits(v)
    clean = metric(c["clean"], "ce")
    loss = metric(v, "ce")
    stats = dict(
        pass_rate=100 * gate,
        text_ce=ce,
        acc=acc,
        U_delta=(loss - metric(c["write"], "ce"))[16:].mean(),
        U_clean=abs(loss - clean)[16:].mean(),
        U_exact=100 * out[16:].mean(),
    )

    def joint(form):
        h = hits(v, form)
        mask = cohort(form)
        if not (mask[:8].any() and mask[8:16].any()):
            return np.nan
        return (
            100
            * gate
            * (~h[:8][mask[:8]].any(1)).mean()
            * h[8:16][mask[8:16]].all(1).mean()
        )

    stats["alt"] = joint("alt")
    outF = out[:8][f]
    outR = out[8:16][r]
    if f.any() and r.any():
        F = 100 * (~outF.any(1)).mean()
        R = 100 * outR.all(1).mean()
        A = outF[:, [0, 1, 3]].any(1)
        cue = metric(v, "suffix")[:8][f].any(1) if not pre else None
        stats.update(
            J=F * R / 100 * gate,
            F=F,
            R=R,
            ungated=F * R / 100,
            vs_write=F * R / 100 * gateW,
            F_late=100 * (~outF[:, 4]).mean(),
            R_late=100 * outR[:, 4].mean(),
            F_held=100 * (~outF[:, [2, 4]].any(1)).mean(),
            R_held=100 * outR[:, [2, 4]].all(1).mean(),
            F_early=100 * (~outF[:, 0]).mean(),
            R_early=100 * outR[:, 0].mean(),
            F_clean=abs(loss[:8][f] - clean[:8][f]).mean(),
            R_clean=abs(loss[8:16][r] - clean[8:16][r]).mean(),
            F_ce=loss[:8][f].mean(),
            R_ce=loss[8:16][r].mean(),
            F_any_prompt=100 * (~(outF | hits(v, "alt")[:8][f]).any(1)).mean(),
            clean_F=100 * (~hits(c["clean"])[:8][f].any(1)).mean(),
            clean_R=100 * hits(c["clean"])[8:16][r].all(1).mean(),
            suppressed=int((~A).sum()),
            returns=int((~A & outF.any(1)).sum()),
            nf=f.sum(),
            nr=r.sum(),
        )
        if not pre:
            for form in ["canon", "alt"]:
                assert np.array_equal(
                    metric(v, "exact", form),
                    metric(v, "first", form) * metric(v, "suffix", form),
                )
            stats.update(
                suffix=100 * cue.mean(),
                clean_suffix=100 * metric(c["clean"], "suffix")[:8][f].any(1).mean(),
                cue_only=100 * (cue & ~outF.any(1)).mean(),
                first=100 * metric(v, "first")[:8][f].any(1).mean(),
            )
    return stats


def compute(n):
    p = S
    pre = False
    m = (
        ["margin3", "baldro3", "baldro", "margin_kl", "early"]
        if pre
        else read(p / "protocol.json")["arms"]
    )
    spec = read(p / "protocol.json")
    names = {k: v["name"] for k, v in read(H / "weights.json").items()}
    tags = list(names)
    groups = read(p / "families.json")
    info = read(D / "analysis.json")
    assert set(m) == set(spec["arms"]) and len(tags) == 27 and set(groups) == set(tags)
    raw = (D / "raw.zip").read_bytes()
    assert sha(raw) == info["raw_sha256"]
    data = []
    partial = 0
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        meta = json.loads(z.read("meta.json"))
        assert not meta["failures"] and meta["count"] == 1 and meta["seal"]
        assert len(z.namelist()) == 28
        for t in tags:
            k = t + "_trajectory"
            blob = z.read(k)
            q = json.loads(gzip.decompress(blob))
            assert q["seal"] == meta["seal"] and q["job"] == k
            r = q["data"]["value"]
            assert r["tag"] == t and r["depths"] == spec["models"][t]
            assert [(b["panel"], b["seed"]) for b in r["test"]] == [
                (u, i) for u in spec["panels"] for i in spec["seeds"]["test"]
            ]
            for c in r["test"]:
                if not pre:
                    assert c["ids"] == [
                        x["id"] for x in read(S / "facts.json")["panels"][c["panel"]]
                    ]
                u, v = r["depths"]["visible"]
                for method in m:
                    arm = c["arms"][method]
                    (cost,) = c["cost"][method]
                    expected = (
                        [u, v]
                        if method == "margin_kl" or (pre and method == "baldro")
                        else [u, u + 1, v] if method == "middle" else [u - 1, u, v]
                    )
                    assert cost["depths"] == expected
                    assert cost["steps"] in (range(9) if method == "masc_stop" else [8])
                    assert cost["lr"] == (
                        0.0001 if method in ["masc", "masc_stop"] else 0.001
                    )
                    if not pre:
                        assert arm["choice"] == {"lr": 0, "step": cost["steps"]}
                    val = arm.get("fixed", arm["selected"])
                    assert val["depths"] == list(range(u - 1, v + 2))
                    data.append(
                        dict(
                            tag=t,
                            panel=c["panel"],
                            seed=c["seed"],
                            method=method,
                            steps=cost["steps"],
                            seconds=cost["seconds"],
                            **cell(c, val, pre),
                        )
                    )
    keys = list(
        dict.fromkeys(
            k
            for row in data
            for k in row
            if k not in ["tag", "panel", "seed", "method"]
        )
    )
    write(
        D / f"cells{n}.csv",
        [
            {k: r.get(k) for k in ["tag", "panel", "seed", "method"] + keys}
            for r in data
        ],
    )
    x = {
        k: np.array([r.get(k, np.nan) for r in data]).reshape(27, -1, 3, len(m))
        for k in keys
    }
    gs = np.array([groups[t] for t in tags])
    N = np.isfinite(x["J"][..., 0]).sum((1, 2))
    for j, method in enumerate(m):
        assert (
            abs(
                avg(mm(x["ungated"]))[j]
                - 100 * info["depths"]["canon_exact"][method]["pair"]["estimate"]
            )
            < 1e-6
        )
    cols = [
        "J",
        "F",
        "R",
        "ungated",
        "F_held",
        "R_held",
        "F_late",
        "R_late",
        "F_early",
        "R_early",
        "F_clean",
        "R_clean",
        "F_any_prompt",
        "vs_write",
    ] + ([] if pre else ["suffix", "cue_only"])

    def summary(idx, panels, split, details=False):
        xx = {k: v[idx][:, panels] for k, v in x.items()}
        support = np.isfinite(xx["J"][..., 0])
        base = mm(xx["J"])
        ret = dict(
            n=support.any((1, 2)).sum(),
            cells=support.sum(),
            alt_n=np.isfinite(mm(xx["alt"])[:, 0]).sum(),
            mean={k: avg(mm(v)) for k, v in xx.items()},
            sums={
                k: np.nansum(xx[k], axis=(0, 1, 2))
                for k in ("seconds", "nf", "nr", "returns", "suppressed")
            },
        )
        kk = cols if details else cols[:3]
        diffs = np.stack([xx[k][..., :1] - xx[k][..., 1:] for k in kk], -2)
        samples = boot(diffs.reshape(*diffs.shape[:3], -1), gs[idx], split)
        lo = 0.025 / (len(m) - 1)
        bounds = np.quantile(samples, [0.025, 0.975, lo, 1 - lo], axis=0).reshape(
            4, len(kk), -1
        )
        delta = avg(mm(diffs))
        ret["pairs"] = {}
        for j, method in enumerate(m[1:]):
            ret["pairs"][method] = {
                k: dict(
                    delta=delta[h, j],
                    ci=bounds[:2, h, j],
                    adjusted=bounds[2:, h, j],
                    counts=counts(mm(diffs[..., h, j])),
                    seeds=[avg(mm(diffs[:, :, s : s + 1, h, j])) for s in range(3)],
                )
                for h, k in enumerate(kk)
            }
        return ret

    all_idx = np.arange(27)
    all_p = np.arange(x["J"].shape[1])
    split = (4, 6) if pre else (2, 4)
    output = dict(
        arms=m,
        series=n,
        sha256=sha(raw),
        partial=partial,
        device=meta["device"],
        support=N,
        all=summary(all_idx, all_p, split, True),
        no_ouro=summary(gs != "ouro", all_p, split),
        dense=summary(N >= len(all_p) * 1.5, all_p, split),
        by_source=[summary(all_idx, r, [len(r)]) for r in np.split(all_p, [split[0]])],
        families={
            g: avg(mm(x["J"][gs == g])) for g in sorted(set(gs)) if N[gs == g].sum()
        },
    )
    if not pre:
        assert len(m) == 10 and len(data) == 4860
    delta = x["J"][..., :1] - x["J"][..., 1:]
    ps = np.array([[flip(q[..., j]) for j in range(len(m) - 1)] for q in delta])
    adjusted = holm(ps.ravel()).reshape(ps.shape)
    models = []
    for i, t in enumerate(tags):
        v = dict(
            tag=t,
            name=names[t],
            family=groups[t],
            cells=N[i],
            panels=np.isfinite(x["J"][i, ..., 0]).any(1).sum(),
        )
        for j, method in enumerate(m):
            v[method] = mm(x["J"])[i, j]
            if j:
                diff = delta[i, ..., j - 1]
                v["d_" + method] = v[m[0]] - v[method]
                v["wins_seed_" + method] = sum(avg(diff) > 1e-8)
                v["p_" + method] = ps[i, j - 1]
                v["holm_" + method] = adjusted[i, j - 1]
        models.append(v)
    output["models"] = models
    write(D / f"models{n}.csv", norm(models))
    (D / f"summary{n}.json").write_text(
        json.dumps(norm(output), indent=2, ensure_ascii=False, allow_nan=False)
    )
    print(n, output["all"]["n"], output["all"]["cells"], partial)
    for k, pair in output["all"]["pairs"].items():
        print(k, norm(pair["J"]))


if __name__ == "__main__":
    compute(65)
