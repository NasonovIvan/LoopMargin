"""Fixed training budget. Two ranking rules share the same adapter variants."""

import numpy as np


def mean(x, axis=0):
    v = np.isfinite(x).sum(axis)
    return np.divide(
        np.nansum(x, axis), v, out=np.full_like(v, np.nan, dtype=float), where=v > 0
    )


def select(t, cases, spec, stats):
    d = spec["models"][t]["visible"][0]
    rows = {p: [] for p in spec["panels"]}
    for c in cases:

        def known(i):
            return all(
                all(
                    (x["canon"][x["depths"].index(l)]["errors"][i][0] < 0) == k
                    for x, k in [(c["write"], True), (c["base"], False)]
                )
                for l in range(d - 1, d + 4)
            )

        ids = [[i for i in rg if known(i)] for rg in (range(8), range(8, 16))]
        main = c["arms"]["margin3"][spec["lrs"].index(0.001)]["value"]
        other = c["variants"]
        assert other["middle"]["cost"]["depths"] == [d, d + 1, d + 2] and other[
            "margin_kl"
        ]["cost"]["depths"] == [d, d + 2]
        vals = [
            stats(c, v, d, ids)
            for v in [main, other["margin_kl"]["value"], other["middle"]["value"]]
        ]
        rows[c["panel"]].append([[v[k] for k in ("Fd", "F", "R", "J")] for v in vals])
    averages = {p: mean(np.array(v, float)) for p, v in rows.items()}
    cal = mean(np.stack([v for p, v in averages.items() if p in spec["dev"]]))
    test = mean(np.stack([v for p, v in averages.items() if p not in spec["dev"]]))
    if not (np.isfinite(cal).all() and np.isfinite(test).all()):
        return dict(tag=t, supported=False)
    mask = [np.isclose(cal[:, j], cal[:, j].max(), rtol=0, atol=1e-8) for j in (0, 1)]
    delta = test[mask[1]].mean(0) - test[mask[0]].mean(0)
    return dict(
        tag=t,
        supported=True,
        cal=cal.tolist(),
        test=test.tolist(),
        selected=[m.tolist() for m in mask],
        delta=delta.tolist(),
    )
