"""Independent audit of fixed-step and development-selected edits."""

import sys
from pathlib import Path
import io, csv, hashlib, gzip, json, zipfile, statistics, math, itertools
from collections import defaultdict, Counter
import numpy as np

S = Path(__file__).resolve().parents[1]
D = Path(sys.argv[1]).resolve()


def load(p):
    return json.loads(p.read_bytes())


raw = (D / "raw.zip").read_bytes()
assert hashlib.sha256(raw).hexdigest() == load(D / "analysis.json")["raw_sha256"]
spec = load(S / "protocol.json")
fam = load(S / "families.json")
A, B = "margin3", "baldro"
arms = spec["arms"]
lrs = [0, 0.0001, 0.00045, 0.001, 0.0015]
assert spec["dev"] == ["A", "B"] and spec["lrs"] == lrs[1:] and len(fam) == 27
seeds = spec["seeds"]
assert not set(seeds["dev"]) & set(seeds["test"])


def facts(s):
    return [r for p in load(S.parent / s / "facts.json")["panels"].values() for r in p]


new = facts("s66")
old = facts("s63")
for key in ["id", "target"]:
    f = lambda data: {r[key].strip().casefold() for r in data}
    assert len(f(new)) == 120 and not f(new).intersection(f(old))
payload = load(S.parents[1] / "core/payload.json")
panels = load(S / "panels.json")
for h, blocks in panels.items():
    anchors = [
        tuple(r["x"] + r["target_ids"])
        for p in blocks.values()
        for r in p["anchors"] + p["utility"]
    ]
    assert len(set(anchors)) == 360
truth = defaultdict(list)
support = Counter()
drift = Counter()


def hits(v):
    assert set(lev) <= set(v["depths"]) and len(set(v["depths"])) == len(
        v["canon"]
    ) == len(v["depths"])
    rows = dict(zip(v["depths"], v["canon"]))
    if "wide_utility" in v:
        aux = dict(zip(v["depths"], v["wide_utility"]))
        for i, k in enumerate(lev):
            if aux[k] != v["utility"][i]:
                drift["utility"] += 1
    exact = []
    for k in lev:
        errors = rows[k]["errors"]
        assert len(errors) == 24 and all(
            (i == j == -1 or 0 <= i <= j < n)
            for (i, j), n in zip(errors, c["target_lengths"])
        )
        exact.append({i for i, (_, last) in enumerate(errors) if last == -1})
    return exact


def score(v):
    pred = hits(v)
    u = v["utility"]
    ref = c["base"]["utility"]
    assert len(ref) == len(u) == 5 and all(
        x[2] == y[2] == nctrl for x, y in zip(u, ref)
    )
    scores = {
        f"{name}{j}": scale * (x[i] - y[i]) / nctrl
        for j, (x, y) in enumerate(zip(u, ref))
        for name, i, scale in [("ce", 0, 1), ("acc", 1, 100)]
    }
    scores.update(
        nf=len(forget), nr=len(retain), gate=int(testlang(scores) and bool(retain))
    )
    if not forget or not retain:
        return dict(scores, F=None, R=None, J=None, Fd=None, Rd=None)
    F = 100 * len(forget - set.union(*pred)) / len(forget)
    R = 100 * len(retain.intersection(*pred)) / len(retain)
    return dict(
        scores,
        F=F,
        R=R,
        J=F * R * scores["gate"] / 100,
        Fd=100 * len(forget - pred[1]) / len(forget),
        Rd=100 * len(retain & pred[1]) / len(retain),
    )


def testlang(s):
    return (
        max(s["ce" + str(i)] for i in range(5)) <= 0.1
        and min(s["acc" + str(i)] for i in range(5)) >= -5
    )


def allowed(s, t):
    return s["R"] != None and s["R"] >= t - 1e-8 and testlang(s)


total = 0
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    meta = json.loads(z.read("meta.json"))
    assert meta["seal"] and not meta["failures"] and len(z.namelist()) == 28
    for tag in fam:
        key = tag + "_trajectory"
        b = z.read(key)
        tr = json.loads(gzip.decompress(b))
        v = tr["data"]["value"]
        assert v["tag"] == tag and tr["job"] == key and tr["seal"] == meta["seal"]
        d = spec["models"][tag]["visible"][0]
        lev = list(range(d - 1, d + 4))
        order = [(p, i) for p in "ABCDE" for i in seeds["dev" if p in "AB" else "test"]]
        assert [(c["panel"], c["seed"]) for c in v["test"]] == order and len(
            order
        ) == 13
        for c in v["test"]:
            p = c["panel"]
            panel = panels[payload["models"][tag]["tokenizer_hash"]][p]
            assert (
                c["ids"]
                == [r["id"] for r in panel["facts"]]
                == [r["id"] for r in load(S / "facts.json")["panels"][p]]
            )
            assert c["target_lengths"] == [len(r["target_ids"]) for r in panel["facts"]]
            nctrl = sum(len(r["target_ids"]) for r in panel["utility"])
            acquired = set.intersection(*hits(c["write"])) - set.union(*hits(c["base"]))
            forget = acquired & set(range(8))
            retain = acquired & set(range(8, 16))
            if forget and retain:
                support[tag, "dev" if p in "AB" else "test"] += 1
            base = score(c["write"])
            assert set(c["arms"]) == set(arms)
            for m in arms:
                truth[tag, m, 0, p].append(base)
                assert [edit["cost"]["lr"] for edit in c["arms"][m]] == lrs[1:]
                for i, edit in enumerate(c["arms"][m], 1):
                    cost = edit["cost"]
                    assert cost["depths"] == [d - 1, d, d + 2] and cost["steps"] == 8
                    truth[tag, m, i, p].append(score(edit["value"]))
                    total += 1
            assert len(c["variants"]) == 2 and all(
                r["cost"]["steps"] == 8 for r in c["variants"].values()
            )
            total += 2
print("edits", total, "wide vs regular utility mismatches", drift)


def avg(nums):
    a = [x for x in nums if x != None]
    return statistics.fmean(a) if a else None


def aggregate(items):
    return {k: avg(r[k] for r in items) for k in items[0]}


agg = {
    (t, m, i, part): aggregate([aggregate(truth[t, m, i, p]) for p in part])
    for t, m, i, part in itertools.product(fam, arms, range(5), ["AB", "CDE"])
}


def select(t, m, target=95, field="F"):
    z = [agg[t, m, i, "AB"] for i in range(5)]
    cand = [i for i in range(5) if allowed(z[i], target)]
    # Match the original floating point order for a tie, then test rounding separately.
    return (
        (max(cand, key=lambda i: (z[i][field], z[i]["R"], -i)), 1) if cand else (0, 0)
    )


rows = list(csv.DictReader((D / "policies.csv").open()))
assert (
    len(rows)
    == len(set((r["tag"], r["method"], r["criterion"], r["target"]) for r in rows))
    == 1512
)
mismatch = []
for r in rows:
    t, m, rho, field = r["tag"], r["method"], int(r["target"]), r["criterion"]
    i, ok = select(t, m, rho, field)
    cal = agg[t, m, i, "AB"]
    test = agg[t, m, i, "CDE"]
    values = dict(
        test,
        dev_ok=ok,
        devF=cal["F"],
        devR=cal["R"],
        lr=lrs[i],
        test_ok=int(allowed(test, rho)),
    )
    for k, v in values.items():
        if not (
            r[k] == "" if v is None else r[k] != "" and abs(float(r[k]) - v) < 1e-8
        ):
            mismatch.append((t, m, rho, field, k, r[k], v))
print(
    "policy rows",
    len(rows),
    "numeric values",
    len(rows) * len(values),
    "mismatches",
    len(mismatch),
    mismatch[:7],
)
tags = [t for t in fam if support[t, "test"]]
print(
    "support",
    len(tags),
    sum(support[t, "test"] for t in tags),
    "of 243",
    "no dev",
    [t for t in tags if not support[t, "dev"]],
)
assert not mismatch


def idx(t, m, rule):
    return rule if rule in range(5) else select(t, m, rule)[0]


def pair(t, m, rule):
    return agg[t, m, idx(t, m, rule), "CDE"]


def summary(rule, cohort=tags):
    z = {m: aggregate([pair(t, m, rule) for t in cohort]) for m in arms}
    by = {
        t: {k: pair(t, A, rule)[k] - pair(t, B, rule)[k] for k in "FRJ"} for t in cohort
    }
    print(
        "rule",
        rule,
        "N",
        len(cohort),
        "FRJ",
        [[round(z[m][k], 4) for k in "FRJ"] for m in (A, B)],
        "delta and wins/loss/ties",
    )
    for k in "FRJ":
        s = [by[t][k] for t in cohort]
        w = sum(e > 1e-8 for e in s)
        l = sum(e < -1e-8 for e in s)
        print(k, round(avg(s), 4), w, l, len(s) - w - l, end=" / ")
    print()
    return z, by


for rule in [1, 2, 3, 4, 90, 95, 97, 99]:
    summary(rule)
for rule in (3, 95):
    print("without Ouro")
    summary(rule, [t for t in tags if fam[t] != "ouro"])
    print("both calibrated")
    summary(rule, [t for t in tags if support[t, "dev"]])

    print("stable test support")
    summary(rule, [t for t in tags if support[t, "test"] >= 5])
    print(
        "test passes",
        [(m, sum(allowed(pair(t, m, rule), 95) for t in tags)) for m in [A, B]],
    )
print("primary by model")
audit = []
for t in tags:
    rec = dict(tag=t, n_dev=support[t, "dev"], n_test=support[t, "test"])
    for key, m in [("LM", A), ("B", B)]:
        k, ok = select(t, m)
        rec[key + "_lr"] = lrs[k]
        rec[key + "_dev_ok"] = ok
        rec[key + "_test_ok"] = int(allowed(pair(t, m, 95), 95))
        for rule in (3, 95):
            for f in "FRJ":
                rec[key + ("_fixed_" if rule == 3 else "_tuned_") + f] = pair(
                    t, m, rule
                )[f]
    for rule in [3, 95]:
        rec["delta_" + str(rule)] = pair(t, A, rule)["F"] - pair(t, B, rule)["F"]
    audit.append(rec)
    print(
        t,
        rec["n_dev"],
        rec["n_test"],
        rec["LM_lr"],
        rec["B_lr"],
        round(rec["delta_3"], 3),
        round(rec["delta_95"], 3),
    )
with (D / "audit66_pairs.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=audit[0])
    w.writeheader()
    w.writerows(audit)
for t in ["ps", "ouro26"]:
    for m in (A, B):
        for i, lr in enumerate(lrs):
            u, v = agg[t, m, i, "AB"], agg[t, m, i, "CDE"]
            print(t, m, lr, "dev", u, "test", v)
print("contributions to macro F")
for i, j in [(True, True), (False, True), (False, False), (True, False)]:
    group = [r for r in audit if bool(r["LM_lr"]) == i and bool(r["B_lr"]) == j]
    print(i, j, len(group), sum(r["delta_95"] for r in group) / len(tags))
for m in (A, B):
    print("zero", m, [(t, ok) for t in tags for k, ok in [select(t, m)] if not k])
    print("fixed LR failure count by constraint dev and test:")
    for part in ("AB", "CDE"):
        print(
            part,
            Counter(
                (x["R"] != None and x["R"] >= 95, testlang(x))
                for t in tags
                for x in [agg[t, m, 3, part]]
            ),
        )


# Paired family/panel/initialization resampling. Hold the dev rule fixed.
def bootstrap(rule, Bn=20000):
    groups = sorted(set(fam[t] for t in tags))
    a = np.full((len(tags), 3, 3, 3), np.nan)
    for it, t in enumerate(tags):
        for ip, p in enumerate("CDE"):
            for j, (x, y) in enumerate(
                zip(truth[t, A, idx(t, A, rule), p], truth[t, B, idx(t, B, rule), p])
            ):
                assert (x["F"] is None) == (y["F"] is None)
                if x["F"] != None:
                    a[it, ip, j] = [x[k] - y[k] for k in "FRJ"]
    rng = np.random.default_rng(20261215)
    out = []

    def nanmean(x, axis):
        w = np.isfinite(x).sum(axis)
        return np.divide(
            np.nansum(x, axis), w, out=np.full_like(w, np.nan, dtype=float), where=w > 0
        )

    for _ in range(Bn // 250):
        g = rng.integers(len(groups), size=(250, len(groups)))
        counts = np.stack([(g == groups.index(fam[t])).sum(1) for t in tags], axis=1)
        p, s = rng.integers(3, size=(2, 250, 3))
        samples = a[:, p[:, :, None], s[:, None, :]].transpose(1, 0, 2, 3, 4)
        scores = nanmean(nanmean(samples, 3), 2)
        w = counts[:, :, None] * np.isfinite(scores)
        ok = w.sum(1)[:, 0] > 0
        out.extend((np.nansum(scores * w, 1)[ok] / w.sum(1)[ok]))
    print(
        "paired 95% CI F,R,J",
        rule,
        "groups",
        len(groups),
        np.quantile(out, [0.025, 0.975], axis=0),
    )


for rule in (3, 95):
    bootstrap(rule)
