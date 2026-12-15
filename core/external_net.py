"""Variable depth inference for the authors' Recursive SmolLM rec4 middle-cycle."""

import hashlib
from pathlib import Path
import torch
from noise import perturb
from torch.nn import functional as F

SHA = "693812368b8fa9c3bc7fa5c09d99b5e6fa17f24a352d4ea9eb2f815b58380380"


def network(tag, config, files, device="cuda", *, trainable=False):
    assert tag == "recsmol" and len(files) == 1
    p = Path(files[0])
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == SHA
    raw = torch.load(p, weights_only=True, mmap=True, map_location="cpu")
    cfg = config.get("config", config)
    assert (
        cfg["num_hidden_layers"],
        cfg["num_attention_heads"],
        cfg["num_key_value_heads"],
    ) == (34, 15, 5)
    layers = []
    for i in [0, *range(1, 9), 33]:
        prefix = f"model.layers.{i}."
        w = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
        assert len(w) == 9
        if 1 <= i <= 8:
            for j in (8, 16, 24):
                assert all(
                    torch.equal(v, raw[f"model.layers.{i+j}.{k}"]) for k, v in w.items()
                )
        layers.append(
            {k: v.to(device=device, dtype=torch.float32) for k, v in w.items()}
        )
    emb = raw["model.embed_tokens.weight"].to(device=device, dtype=torch.float32)
    head = raw["lm_head.weight"].to(device=device, dtype=torch.float32)
    norm_weight = raw["model.norm.weight"].to(device=device, dtype=torch.float32)
    inv = 1.0 / (
        cfg["rope_theta"] ** (torch.arange(0, 64, 2, device=device).float() / 64)
    )

    def norm(x, w):
        return w * (
            x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + cfg["rms_norm_eps"])
        )

    def layer(x, w, cs, sn, params=None):
        y = norm(x, w["input_layernorm.weight"])

        def proj(q, heads):
            return (
                F.linear(y, w["self_attn." + q + "_proj.weight"])
                .reshape(*y.shape[:2], heads, 64)
                .transpose(1, 2)
            )

        def rotate(t):
            a, b = t.chunk(2, dim=-1)
            return t * cs + torch.cat((-b, a), dim=-1) * sn

        q, k, v = rotate(proj("q", 15)), rotate(proj("k", 5)), proj("v", 5)
        z = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(3, dim=1),
            v.repeat_interleave(3, dim=1),
            is_causal=True,
        )
        att = z.transpose(1, 2).reshape_as(y)
        update = F.linear(att, w["self_attn.o_proj.weight"])
        if params is not None:
            update = update + (att @ params[0]) @ params[1]
        x = x + update
        y = norm(x, w["post_attention_layernorm.weight"])
        gate = F.silu(F.linear(y, w["mlp.gate_proj.weight"]))
        return x + F.linear(
            gate * F.linear(y, w["mlp.up_proj.weight"]), w["mlp.down_proj.weight"]
        )

    def run(ids, rows, pos, depths, params=None):
        depths = tuple(depths)
        assert (
            tuple(sorted(set(depths))) == depths
            and 1 <= min(depths) <= max(depths) <= 6
        )
        x = perturb(F.embedding(ids, emb))
        angle = torch.outer(
            torch.arange(ids.shape[1], device=device).float(), inv
        ).repeat(1, 2)
        cs, sn = angle.cos(), angle.sin()
        x = layer(x, layers[0], cs, sn)
        states = []
        for d in range(1, max(depths) + 1):
            for index, w in enumerate(layers[1:9]):
                x = layer(x, w, cs, sn, params if index == 7 else None)
            if d in depths:
                states.append(
                    norm(layer(x, layers[-1], cs, sn)[rows, pos], norm_weight)
                )
        return torch.stack(states, dim=1)

    def logits(x):
        return F.linear(x, head)

    return (head.shape[1], run, logits) if trainable else (layers, run, logits)
