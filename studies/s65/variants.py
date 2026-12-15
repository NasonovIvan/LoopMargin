"""Losses on teacher-forced target positions. Every answer has equal weight."""

import math
import torch
from torch.nn import functional as F


def gap(z, y):
    values, index = z.topk(2, dim=-1)
    return z.gather(1, y[:, None]).squeeze(1) - torch.where(
        index[:, 0] == y, values[:, 1], values[:, 0]
    )


def reduce(x, rows):
    return x.new_zeros(8).scatter_add(0, rows, x) / x.new_zeros(8).scatter_add(
        0, rows, torch.ones_like(x)
    )


def penalty(m, z, y, rows):
    g = gap(z, y)
    if m == "token":
        return reduce(F.softplus(g + 1), rows).mean()
    if m == "mean":
        v = reduce(g, rows)
    elif m == "hard":
        v = g.new_full((8,), torch.inf).scatter_reduce(0, rows, g, reduce="amin")
    else:
        raise ValueError(m)
    return F.softplus(v + 1).mean()


def masc(z, y, rows):
    # Excluding gold before top-k also handles gold outside the top-k.
    alternatives = z.scatter(1, y[:, None], -torch.inf).topk(10, dim=-1).values
    m = z.gather(1, y[:, None]).squeeze(1) - alternatives.logsumexp(1)
    slack = m - math.log(0.70 / 0.30)
    return (
        0.05 * reduce(F.relu(slack + 0.25) / 0.25, rows).mean(),
        reduce((slack > 0).float(), rows).mean(),
    )


def mc(z, y, rows, ref):
    return reduce(F.softplus(5 * (gap(z, y) - gap(ref, y))) / 5, rows).mean()
