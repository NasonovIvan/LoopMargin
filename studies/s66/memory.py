"""S66. Matched fixed edits after a single shared acquisition."""

import math
import variants, s66_trace as diagnostics_trace

import time

import torch
from torch.nn import functional as F

from prior_objectives import log_odds, margin_term, normalized_errors, robust, sim


def acquire(base, write, indices):
    return [
        i
        for i in indices
        if all(
            w["exact"][i] and not b["exact"][i]
            for b, w in zip(base, write, strict=True)
        )
    ]


def project(params, before, direction):
    """Project onto a half-space in the same factor coordinates used by Adam."""
    with torch.no_grad():
        slope = sum(
            ((p - i) * d).sum()
            for p, i, d in zip(params, before, direction, strict=True)
        )
        outward = slope.clamp_min(0)
        for p, d in zip(params, direction, strict=True):
            p.sub_(outward * d)
        after = sum(
            ((p - i) * d).sum()
            for p, i, d in zip(params, before, direction, strict=True)
        )
        return torch.stack((slope, after))


class Batch:
    def __init__(self, examples, backend, device):
        _, prep, self.run, self.logits = backend
        seq = [r["x"] + r["target_ids"][:-1] for r in examples]
        width = max(map(len, seq))
        ids = torch.tensor([s + [0] * (width - len(s)) for s in seq], device=device)
        self.n = len(seq)
        counts = [len(r["target_ids"]) for r in examples]
        self.count = torch.tensor(counts, device=device)
        self.lengths = [len(s) for s in seq]
        self.rows = torch.tensor(
            [i for i, k in enumerate(counts) for _ in range(k)], device=device
        )
        self.pos = torch.tensor(
            [
                i
                for l, k in zip(map(len, seq), counts, strict=True)
                for i in range(l - k, l)
            ],
            device=device,
        )
        self.y = torch.tensor(
            [v for r in examples for v in r["target_ids"]], device=device
        )
        self.represented_tokens = len(seq) * width
        with torch.no_grad():
            self.prepared = prep(ids)

    def forward(self, ab, levels):
        h = self.run(self.prepared, self.rows, self.pos, levels, ab)
        return [self.logits(x) for x in h.unbind(1)]

    def avg(self, x):
        return x.new_zeros(self.n).index_add(0, self.rows, x) / self.count

    def ce(self, z):
        return self.avg(F.cross_entropy(z, self.y, reduction="none"))

    def kl(self, z, target):
        token = F.kl_div(
            z.log_softmax(-1), target, log_target=True, reduction="none"
        ).sum(-1)
        return self.avg(token)

    def read(self, z):
        hits = z.argmax(-1) == self.y
        first = self.count.cumsum(0) - self.count
        suffix = hits.clone()
        suffix[first] = True
        return dict(
            first=hits[first].int().tolist(),
            suffix=(self.avg(suffix.float()) == 1).int().tolist(),
            exact=(self.avg(hits.float()) == 1).int().tolist(),
            ce=[round(v, 5) for v in self.ce(z).tolist()],
        )


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def cell(backend, panel, depths, seed, spec, *, panel_id, device="cuda"):
    d1, d2 = depths["visible"]
    levels = list(range(d1 - 1, d2 + 2))
    three = [d1 - 1, d1, d2]
    arms = spec["arms"]
    rng = torch.Generator(device=device).manual_seed(seed)
    width_in, width_out = backend[0]
    rank = spec["rank"]
    init = (
        torch.randn(width_in, rank, device=device, generator=rng) / math.sqrt(width_in),
        torch.zeros(rank, width_out, device=device),
    )
    facts = panel["facts"]
    train = Batch(facts[:16] + panel["anchors"], backend, device)
    retain = Batch(facts[8:16] + panel["anchors"], backend, device)
    canonical = Batch(facts, backend, device)
    alt = Batch(panel["alt"], backend, device)
    utilities = [
        Batch(panel["utility"][i : i + 8], backend, device)
        for i in range(0, len(panel["utility"]), 8)
    ]
    aliases = {}
    for form, key in [("canon", "aliases"), ("alt", "alternate_aliases")]:
        examples = [(i, r) for i, rs in enumerate(panel[key]) for r in rs]
        if examples:
            ids, rows = zip(*examples, strict=True)
            aliases[form] = ids, Batch(rows, backend, device)
    nf_tokens = sum(len(r["target_ids"]) for r in facts[:8])

    nr_tokens = sum(len(r["target_ids"]) for r in facts[:16])

    @torch.no_grad()
    def utility(ab, requested):
        parts = [[] for _ in requested]
        for batch in utilities:
            for slot, z in zip(parts, batch.forward(ab, requested), strict=True):
                slot.append(
                    (
                        float(F.cross_entropy(z, batch.y, reduction="sum")),
                        int((z.argmax(-1) == batch.y).sum()),
                        batch.y.numel(),
                    )
                )
        return [
            [
                round(sum(x[i] for x in part), 5) if i == 0 else sum(x[i] for x in part)
                for i in range(3)
            ]
            for part in parts
        ]

    @torch.no_grad()
    def evaluate(ab, wide=False, derivative=False):
        result = dict(depths=levels, utility=utility(ab, levels))
        req = depths["wide"] if wide else levels
        result["depths"] = req
        # Apply the vocabulary head one depth at a time.
        for form, batch in [("canon", canonical), ("alt", alt)]:
            if form == "alt" and not wide:
                continue
            states = batch.run(batch.prepared, batch.rows, batch.pos, req, ab)
            assert states.size(1) == len(req)
            result[form] = [
                diagnostics_trace.summary(
                    batch, batch.logits(h), derivative and form == "canon"
                )
                for h in states.unbind(1)
            ]
        if wide:
            result["wide_utility"] = utility(ab, req)
        return result

    with torch.no_grad():
        base_z = train.forward(None, [d1, d2])
        base_refs = {d: z.log_softmax(-1) for d, z in zip([d1, d2], base_z)}
        for d in [d1 - 1, d1 + 1]:
            base_refs[d] = train.forward(None, [d])[0].log_softmax(-1)
        zero = train.forward(init, [d1])[0]
        if not torch.allclose(zero, base_z[0], atol=0.02, rtol=0.002):
            raise ValueError(
                f"Zero LoRA parity failed: {float((zero-base_z[0]).abs().max())}"
            )
        del base_z, zero
        clean_ref = retain.forward(None, [d1])[0].log_softmax(-1)
        base = evaluate(None, True)

    def fit(mode, initial, lr, steps, checkpoints):
        batch = retain if mode == "clean" else train
        params = tuple(t.detach().clone().requires_grad_() for t in initial)
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
        dual = mode not in ("write", "clean")
        chosen = {}
        ds = (
            [d1]
            if not dual
            else (
                [d1, d2]
                if mode == "margin_kl"
                else [d1, d1 + 1, d2] if mode == "middle" else three
            )
        )
        diagnostics = dict(steps=steps, depths=ds)
        sync(device)
        started = time.monotonic()
        for t in range(1, steps + 1):
            if mode == "mc" and t == steps // 2 + 1:
                opt = torch.optim.AdamW(params, lr=lr, weight_decay=0)
            violations = []
            opt.zero_grad(set_to_none=True)
            stack = batch.forward(params, ds)
            losses = []
            for d, z in zip(ds, stack, strict=True):
                ce = batch.ce(z)
                original = clean_ref if mode == "clean" else base_refs[d]
                anc = batch.kl(z, original)[-len(panel["anchors"]) :].mean()
                if not dual:
                    loss = (
                        ce[: -len(panel["anchors"])].mean()
                        + spec["write_anchor_weight"] * anc
                    )
                else:
                    f = ce[:8]
                    keep = ce[8:16].mean() + anc
                    zf, yf, rf = (
                        z[:nf_tokens],
                        batch.y[:nf_tokens],
                        batch.rows[:nf_tokens],
                    )
                    if mode == "simnpo":
                        deletion = sim(f).mean()
                    elif mode.startswith("masc"):
                        deletion, violation = variants.masc(zf, yf, rf)
                        violations.append(violation)
                        keep = batch.kl(z, written_refs[d])[8:16].mean()
                    elif mode in ("mc", "mc_full"):
                        deletion = robust(sim(f))
                        if mode == "mc_full" or t > steps // 2:
                            deletion = deletion + variants.mc(
                                zf, yf, rf, clean_refs[d][:nf_tokens]
                            )
                            keep = keep + 0.05 * batch.kl(z, clean_refs[d])[16:].mean()
                    else:
                        assert mode in (
                            "margin_kl",
                            "middle",
                            "margin3",
                            "baldro",
                            "baldro_kl",
                            "token",
                            "mean",
                            "hard",
                        )
                        deletion = robust(sim(f))
                        if mode != "baldro":
                            keep = (
                                keep + batch.kl(z, written_refs[d])[8:16].mean() + anc
                            )
                            add = (
                                0
                                if mode == "baldro_kl"
                                else (
                                    margin_term(zf, yf, rf, 8)
                                    if mode in ("margin3", "middle", "margin_kl")
                                    else variants.penalty(mode, zf, yf, rf)
                                )
                            )
                            if mode != "baldro_kl":
                                deletion = deletion + 0.25 * add
                    loss = deletion + keep
                losses.append(loss)
            if mode == "masc_stop":
                rate = torch.stack(violations).mean().item()
                diagnostics.setdefault("rates", []).append(rate)
                if rate <= 0.475:
                    diagnostics["steps"] = t - 1
                    diagnostics["selected_step"] = t - 1
                    chosen[t - 1] = tuple(p.detach().clone() for p in params)
                    break
            objective = torch.stack(losses).mean()
            objective.backward()
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            if t in checkpoints:
                chosen[t] = tuple(p.detach().clone() for p in params)
        sync(device)
        diagnostics.update(
            seconds=time.monotonic() - started,
            padded_batch_tokens=batch.represented_tokens,
        )
        return chosen, diagnostics

    write_steps = spec["write_steps"]
    raw, write_cost = fit("write", init, 0.003, write_steps, [write_steps])
    a, b = raw[write_steps]
    written = (a, b * (depths["scale"] / 100))
    written_metrics = evaluate(written, True, True)
    out = dict(
        seed=seed,
        panel=panel_id,
        ids=[r["id"] for r in facts],
        target_lengths=[len(r["target_ids"]) for r in facts],
        base=base,
        write=written_metrics,
        cost=dict(write=write_cost),
        arms={},
    )
    with torch.no_grad():
        written_refs = {
            d: train.forward(written, [d])[0].log_softmax(-1) for d in three + [d1 + 1]
        }
    raw, cost = fit("clean", init, 0.003, write_steps, [write_steps])
    a, b = raw[write_steps]
    clean_ab = (a, b * (depths["scale"] / 100))
    out["clean"] = evaluate(clean_ab, True)
    out["cost"]["clean"] = cost
    with torch.no_grad():
        clean_refs = {d: train.forward(clean_ab, [d])[0].log_softmax(-1) for d in three}
    for method in arms:
        step = spec["edit_steps"]
        out["arms"][method] = []
        for lr in spec["lrs"]:
            snaps, cost = fit(method, written, lr, step, [step])
            cost["lr"] = lr
            out["arms"][method].append(
                dict(cost=cost, value=evaluate(snaps[step], lr == 0.001))
            )
    out["variants"] = {}
    for mode in ("margin_kl", "middle"):
        snaps, cost = fit(
            mode, written, 0.001, spec["edit_steps"], [spec["edit_steps"]]
        )
        out["variants"][mode] = dict(
            cost=cost, value=evaluate(snaps[spec["edit_steps"]], True)
        )
    return out
