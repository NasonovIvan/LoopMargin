"""Fixed depth evaluation of three shared-block models. No dynamic imports of HF code."""

import torch, math
from torch.nn import functional as F
from extra import _tensors


def make(tag, files, device):
    w = {k: v.to(device) for k, v in _tensors(files).items()}

    def lin(x, p, params=None):
        out = F.linear(x, w[p + ".weight"], w.get(p + ".bias"))
        if params is not None:
            a, b = params
            out = out + ((x.float() @ a) @ b).to(out.dtype)
        return out

    def norm(x, p):
        return F.layer_norm(x, (x.size(-1),), w[p + ".weight"], w[p + ".bias"])

    def att(q, k, v, n, rot=None):
        def view(x):
            return x.unflatten(-1, (n, -1)).transpose(1, 2)

        q, k, v = map(view, (q, k, v))
        if rot is not None:
            c, s = rot

            def rr(v):
                a, b = v.chunk(2, -1)
                return torch.cat((a * c - b * s, b * c + a * s), -1)

            q, k = rr(q), rr(k)
        return (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .flatten(2)
        )

    if tag == "lat":

        def layer(x, p, ab):
            h = norm(x, p + ".norm1")
            states = [lin(h, p + ".attention." + m + "_proj") for m in "qkv"]
            x = x + lin(att(*states, 12), p + ".attention.o_proj", ab)
            return x + lin(
                F.gelu(lin(norm(x, p + ".norm2"), p + ".feed_forward.0")),
                p + ".feed_forward.2",
            )

        def prepare(ids):
            p = "latent_model.prelude"
            return layer(
                w[p + ".token_embedding.weight"][ids]
                + w[p + ".pos_encoding"][:, : ids.shape[1]],
                p,
                None,
            )

        def run(x, rows, pos, levels, ab):
            out = []
            state = torch.zeros_like(x)
            for d in range(1, max(levels) + 1):
                x = layer(
                    x + lin(state, "latent_model.recurrent.state_proj"),
                    "latent_model.recurrent",
                    ab,
                )
                state = x
                if d in levels:
                    out.append(norm(x[rows, pos], "latent_model.coda.norm"))
            return torch.stack(out, 1)

        return (
            (768, 768),
            prepare,
            run,
            lambda x: lin(x, "latent_model.coda.output_proj").float(),
        )
    if tag == "rec":

        def prepare(ids):
            phases = torch.outer(
                torch.arange(ids.size(1), device=device, dtype=torch.float),
                w["block.attn.rope.inv_freq"],
            )
            return w["tok_emb.weight"][ids], (phases.cos(), phases.sin())

        def run(data, rows, pos, levels, ab):
            x, rot = data
            out = []
            halt = torch.zeros_like(x[:, :, :1])
            for d in range(1, max(levels) + 1):
                h = x + w["step_emb"][d - 1]
                p = lin(norm(h, "halt_norm"), "halt").sigmoid()
                weight = torch.where(
                    halt < 0.99, torch.where(halt + p > 0.99, 1 - halt, p), 0.0
                )
                halt = halt + weight
                qkv = lin(norm(h, "block.norm1"), "block.attn.qkv").chunk(3, -1)
                h = h + lin(att(*qkv, 20, rot), "block.attn.proj", ab)
                y = norm(h, "block.norm2")
                h = h + lin(
                    F.silu(lin(y, "block.ff.w1")) * lin(y, "block.ff.w3"), "block.ff.w2"
                )
                x = h * weight + x * (1 - weight)
                if d in levels:
                    out.append(norm(x[rows, pos], "norm"))
            return torch.stack(out, 1)

        return (
            (1280, 1280),
            prepare,
            run,
            lambda x: F.linear(x, w["tok_emb.weight"]).float(),
        )
    assert tag == "former"
    root = "gpt.transformer."
    emb = w[root + "wte.weight"]

    def time(t, p):
        u = t * torch.exp(
            -math.log(10000)
            * torch.arange(128, dtype=torch.float32, device=device)
            / 128
        )
        h = torch.cat([u.cos(), u.sin()]).to(emb.dtype)
        return lin(F.silu(lin(h, p + ".mlp.0")), p + ".mlp.2")

    def prepare(ids):
        x = emb[ids] + w[root + "wpe.weight"][: ids.size(1)]
        return x

    def run(x, rows, pos, levels, ab):
        out = []
        for d in range(1, max(levels) + 1):
            c = time((d - 1) / 8, "gpt.time_embedder") + time(1 / 8, "gpt.dt_embedder")
            for i in range(3):
                p = root + "h.blocks." + str(i)
                g1, g2, s1, s2 = lin(F.silu(c), p + ".adaLN_modulation.1").chunk(4, -1)
                h = F.rms_norm(x, (2048,)) * (1 + s1)
                qkv = lin(h, p + ".attn.c_attn").chunk(3, -1)
                x = x + g1 * lin(
                    att(*qkv, 32), p + ".attn.c_proj", ab if i == 2 else None
                )
                h = F.rms_norm(x, (2048,)) * (1 + s2)
                x = x + g2 * lin(F.gelu(lin(h, p + ".mlp.c_fc")), p + ".mlp.c_proj")
            if d in levels:
                out.append(F.rms_norm(x[rows, pos], (2048,), w[root + "norm_f.weight"]))
        return torch.stack(out, 1)

    return (2048, 2048), prepare, run, lambda x: F.linear(x, emb).float()
