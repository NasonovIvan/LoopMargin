"""Reproduce the learning-rate and full-answer intervals in Appendices H and M."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

HERE = Path(__file__).resolve().parent
groups = json.loads((HERE / "design.json").read_text())["groups"]


def read(name):
    with (HERE / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def average(rows, field):
    values = [float(r[field]) for r in rows if r[field]]
    return mean(values) if values else None


def development_score(rows, field):
    values = [average([r for r in rows if r["panel"] == p], field) for p in "AB"]
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def select(grid, tag, method):
    candidates = []
    for rate in (0, .0001, .00045, .001, .0015):
        rows = [r for r in grid[tag, method, rate] if r["panel"] in "AB"]
        f, r = (development_score(rows, field) for field in "FR")
        if r is None or r < 95 - 1e-8:
            continue
        if all(average(rows, f"ce{i}") <= .10 and average(rows, f"acc{i}") >= -5
               for i in range(5)):
            candidates.append((f, r, -rate))
    return -max(candidates, default=(0, 0, 0))[2]


def normalize(x):
    return x / x.sum(axis=-1, keepdims=True).clip(min=1)


def rate_comparison():
    grid = defaultdict(list)
    for row in read("rate_grid.csv"):
        grid[row["tag"], row["method"], float(row["lr"])].append(row)
    choices = [r for r in read("rates.csv") if r["criterion"] == "F" and r["target"] == "95"]
    rates = {(r["tag"], r["method"]): select(grid, r["tag"], r["method"]) for r in choices}
    assert len(rates) == 189 and all(rates[r["tag"], r["method"]] == float(r["lr"]) for r in choices)
    tags = sorted({r["tag"] for r in choices if r["J"]})
    families = sorted({groups[tag] for tag in tags})
    index = [families.index(groups[tag]) for tag in tags]
    starts = [6602081, 6603109, 6604151]
    assert len(tags) == 24 and len(families) == 7
    for fixed, seed, draws in [(False, 660102, 10000), (True, 20261215, 20000)]:
        rng = np.random.default_rng(seed)
        scores = np.full((2, len(tags), 3, 3, 3), np.nan)
        for i, method in enumerate(["margin3", "baldro"]):
            for j, tag in enumerate(tags):
                rate = .001 if fixed else rates[tag, method]
                for r in grid[tag, method, rate]:
                    if r["panel"] in "CDE" and r["J"]:
                        loc = "CDE".index(r["panel"]), starts.index(int(r["seed"]))
                        scores[i, j, *loc] = [float(r[k]) for k in "FRJ"]
        assert np.array_equal(np.isnan(scores[0]), np.isnan(scores[1]))
        diff = scores[0] - scores[1]
        ok = np.isfinite(diff[..., 0])
        assert ok.sum() == 191
        diff = np.nan_to_num(diff)

        def evaluate(group, panel, start):
            a = normalize(ok * start[:, None, None, :])
            b = normalize(a.any(-1) * panel[:, None, :])
            c = normalize(b.any(-1) * group[:, index])
            return np.einsum("ijkl,ijk,ij,jklm->im", a, b, c, diff)[c.any(-1)]

        sizes = (len(families), 3, 3)
        point = evaluate(*(np.ones((1, k)) for k in sizes))[0]

        def sample(k):
            if fixed:
                return np.eye(k)[rng.integers(k, size=(250, k))].sum(axis=1)
            return rng.multinomial(k, [1/k] * k, 250)

        boot = np.vstack([evaluate(*(sample(k) for k in sizes)) for _ in range(draws // 250)])
        out = np.vstack([point, np.quantile(boot, [.025, .975], axis=0)]).T
        print("Fixed 0.001" if fixed else "Selected", "F R J (estimate, lower, upper in points)")
        print(out.round(2))


def full_answers():
    rows = read("long_placement.csv")
    for group in ("additional", "initial", "all"):
        sub = [r for r in rows if group == "all" or r["group"] == group]
        n = len(sub)
        labels = sorted({groups[r["tag"]] for r in sub})
        y = np.array([[float(r[k]) for k in ("retained", "target", "difference", "nominal",
                                                "late", "selectivity")] for r in sub])
        ix = np.random.default_rng(810331).integers(n, size=(50000, n))
        draw = np.stack([np.bincount(v, minlength=n) for v in ix]) @ y / n
        member = np.array([[groups[r["tag"]] == g for r in sub] for g in labels], float)
        counts = np.random.default_rng(840331).multinomial(len(labels), [1/len(labels)] * len(labels), 50000)
        weights = counts @ member
        clustered = (weights @ y) / weights.sum(axis=1, keepdims=True)
        print(group, n, "retained, target, gap, nominal, late (points), selectivity (nats)")
        print("mean and 95% limits by checkpoint, then by group")
        print(np.vstack([y.mean(0), np.quantile(draw, [.025, .975], axis=0),
                         np.quantile(clustered, [.025, .975], axis=0)]).T.round(6))


if __name__ == "__main__":
    rate_comparison()
    full_answers()
