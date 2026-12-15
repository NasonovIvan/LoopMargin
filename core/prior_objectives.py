"""Early-exit optimization and a two-depth reference. No post-edit labels in losses."""

import math

ARMS = ("baldro", "pulse", "adaptive", "random", "guarded")
KEYS = "BACD"


def params(m, key):
    assert key in KEYS and m in ARMS
    return dict(
        **(
            {"kl_slack": 0.02, "dual_cap": 7.0, "dual_rate": 1.0}
            if m == "guarded"
            else {}
        ),
        mode=m,
        lr={"A": 0.00045, "B": 0.001, "C": 0.001, "D": 0.0015}[key],
        gamma=0.125 if key == "C" else 1.0,
        variant=key,
    )


def sim(nll, beta=4.5):
    from torch.nn import functional as F

    return 2 / beta * F.softplus(-beta * nll)


def robust(u):
    import torch

    return 0.1 * (torch.logsumexp(u / 0.1, 0) - math.log(u.numel()))


def objective(mode, ce, margin, avg, initial, delta, late_ce_delta):
    import torch
    from torch.nn import functional as F

    u = sim(ce, 4.5 if mode == "baldro" else 2.5)
    zero = ce.new_zeros(())
    if mode in ("baldro", "soft"):
        return robust(u), zero

    # Maximum per-fact hinge for the cached surrogate, one hinge for Lite.
    def guard(now, ref):
        return avg(F.relu(0.5 * ref.clamp(0, 2) - now) * (ref > 0).float())[8:16]

    p = guard(margin, initial)
    if mode == "cache":
        p = torch.maximum(p, guard(margin + delta, initial + delta))
        u = torch.maximum(u, sim(ce + late_ce_delta, 2.5))
    return robust(u), p.mean()


def outcome(v, m):
    def exact(h, d):
        return {i for i, k in enumerate(h["fact"][d]["exact"]) if k}

    b, w, c = [v[k] for k in ("base", "write", "clean")]
    both = (exact(w, 0) & exact(w, 1)) - (exact(b, 0) | exact(b, 1))
    r = both & set(range(8, 16))
    f = (both & set(range(8))) - (exact(c, 0) | exact(c, 1))
    if min(len(r), len(f)) < 3:
        return None
    h = v["branches"][m]["final"]
    ok = all(
        z[0] / z[2] - y[0] / y[2] <= 0.10 and 20 * (y[1] - z[1]) <= z[2]
        for y, z in zip(b["utility"], h["utility"])
    )
    u = len(r & exact(h, 0) & exact(h, 1)) / len(r)
    s = len(f - (exact(h, 0) | exact(h, 1))) / len(f)
    return (min(u, s) * int(ok), min(u, s), u + s)


def choose(cal, method):
    def score(key):
        xs = [outcome(x, method + key) for x in cal]
        return tuple(sum(z) for z in zip(*(x for x in xs if x is not None)))

    return max(KEYS, key=score)


def margin_term(logits, targets, rows, fact_count, tau=0.5):
    """Mean over F facts of softplus(softmin(target margin) + 1)."""
    import torch
    from torch.nn import functional as F

    top, ids = logits.topk(2, dim=-1)
    target = logits.gather(1, targets[:, None]).squeeze(1)
    other = torch.where(ids[:, 0] == targets, top[:, 1], top[:, 0])
    x = (other - target) / tau
    peaks = x.new_full((fact_count,), -torch.inf).scatter_reduce_(
        0, rows, x.detach(), reduce="amax", include_self=True
    )
    total = x.new_zeros(fact_count).scatter_add(0, rows, (x - peaks[rows]).exp())
    count = x.new_zeros(fact_count).scatter_add(0, rows, torch.ones_like(x))
    softmin = -tau * (peaks + total.log() - count.log())
    return F.softplus(softmin + 1).mean()


def basis(directions):
    """Orthonormal rows spanning finite local Jacobians."""
    import torch

    mat = torch.stack(directions).double()
    gram = mat @ mat.T
    values, vectors = torch.linalg.eigh(gram)
    keep = values > values[-1].clamp_min(1e-20) * 1e-8
    if not bool(keep.any()):
        return mat[:0].float()
    return ((vectors[:, keep].T @ mat) / values[keep].sqrt()[:, None]).float()


def project_update(before, params, q):
    """Project the actual Adam proposal and audit the implemented displacement."""
    import torch

    start = torch.cat([p.reshape(-1) for p in before])
    delta = torch.cat([(p - old).reshape(-1) for p, old in zip(params, before)])
    adjustment = q.T @ (q @ delta)
    target = delta - adjustment
    with torch.no_grad():
        i = 0
        for p in params:
            end = i + p.numel()
            p.copy_((start[i:end] + target[i:end]).view_as(p))
            i = end
    actual = torch.cat([(p - old).reshape(-1) for p, old in zip(params, before)])
    norm = delta.norm().clamp_min(1e-12)
    residual = (q @ actual).norm() / norm
    return float(adjustment.norm() / norm), float(residual)


def log_odds(logits, targets):
    """Gold score relative to the combined mass of all other tokens."""
    target = logits.gather(1, targets[:, None]).squeeze(1)
    others = logits.scatter(1, targets[:, None], float("-inf"))
    return target - others.logsumexp(dim=-1)


def normalized_errors(odds, base, written, floor=0.25, common=False):
    """Fixed one-sided residual objectives for F and R at each readout."""
    import torch

    scale = (written - base).clamp_min(floor).detach()
    fscale = scale[:8].mean() if common else scale[:8]
    rscale = scale[8:16].mean() if common else scale[8:16]
    forget = ((odds[:8] - base[:8]) / fscale).clamp_min(0)
    retain = ((written[8:16] - odds[8:16]) / rscale).clamp_min(0)
    return torch.stack((forget, retain))
