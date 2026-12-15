"""Static BF16 checkpoints. Native recurrent Ouro and a deliberately repeated Qwen3 block."""

import hashlib, os, json, struct
from pathlib import Path
import torch
from noise import perturb
from torch.nn import functional as F


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(files, device):
    w = {}
    for file in files:
        with file.open("rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            assert 0 < n < 2**26
            m = json.loads(f.read(n))
        raw = torch.from_file(
            str(file), size=file.stat().st_size // 2, dtype=torch.bfloat16
        )
        assert (
            max(r["data_offsets"][1] for k, r in m.items() if k != "__metadata__")
            + 8
            + n
            == file.stat().st_size
        )
        for k, r in m.items():
            if k == "__metadata__":
                continue
            assert k not in w and r["dtype"] == "BF16", (k, r["dtype"])
            a, b = r["data_offsets"]
            w[k] = (
                raw[(8 + n + a) // 2 : (8 + n + b) // 2].reshape(r["shape"]).to(device)
            )
    return w


class Model:
    def __init__(self, tag, w):
        self.tag = tag
        self.w = w
        self.ouro = tag in ("ouro", "ouro26")
        self.head = w["lm_head.weight"]
        self.device = self.head.device
        self.width = self.head.shape[-1]
        self.last = 47 if tag == "ouro26" else 23
        self.D = 4 if self.ouro else 1
        self.start = 0 if self.ouro else 24
        self.h = self.width // 128
        self.kv = self.h if self.ouro else 8
        self.total = self.last + 1
        if not self.ouro:
            self.total = {"qwen8": 36, "qwen14": 40}[tag]
            self.last = self.total - 5
            self.start = self.last - 7
        self.layers = [
            {
                k[len(f"model.layers.{i}.") : -7]: v
                for k, v in w.items()
                if k.startswith(f"model.layers.{i}.") and k.endswith(".weight")
            }
            for i in range(self.total)
        ]
        assert all(len(v) >= 9 for v in self.layers)
        theta = torch.arange(1024, device=self.device)[:, None] * 1e6 ** (
            -torch.arange(0, 128, 2, device=self.device) / 128.0
        )
        th = torch.cat((theta, theta), -1)
        self.cs = th.cos().to(self.head.dtype)
        self.sn = th.sin().to(self.head.dtype)

    def norm(self, x, w):
        return F.rms_norm(x, (x.shape[-1],), w, 1e-6)

    def read(self, x):
        return self.norm(x, self.w["model.norm.weight"])

    def layer(self, x, i, p=None):
        w = self.layers[i]
        b, l, h = x.shape
        u = self.norm(x, w["input_layernorm"])

        def proj(n):
            z = (
                F.linear(u, w["self_attn." + n + "_proj"])
                .view(b, l, -1, 128)
                .transpose(1, 2)
            )
            if n == "v":
                return z
            if not self.ouro:
                z = self.norm(z, w["self_attn." + n + "_norm"])
            a, c = z.chunk(2, -1)
            return z * self.cs[:l] + torch.cat((-c, a), -1) * self.sn[:l]

        q, k, v = [proj(n) for n in "qkv"]
        if self.h != self.kv:
            k = k.repeat_interleave(self.h // self.kv, 1)
            v = v.repeat_interleave(self.h // self.kv, 1)
        z = (
            F.scaled_dot_product_attention(q, k, v, is_causal=True)
            .transpose(1, 2)
            .reshape(b, l, h)
        )
        y = F.linear(z, w["self_attn.o_proj"])
        if p is not None:
            y = y + ((z.float() @ p[0]) @ p[1]).to(y.dtype)
        x = x + (self.norm(y, w["input_layernorm_2"]) if self.ouro else y)
        if i == self.last and getattr(self, "capture", None) is not None:
            self.capture(x)
        u = self.norm(x, w["post_attention_layernorm"])
        y = F.linear(
            F.silu(F.linear(u, w["mlp.gate_proj"])) * F.linear(u, w["mlp.up_proj"]),
            w["mlp.down_proj"],
        )
        return x + (self.norm(y, w["post_attention_layernorm_2"]) if self.ouro else y)

    def prepare(self, ids):
        x = perturb(self.w["model.embed_tokens.weight"][ids])
        for i in range(self.last):
            x = self.layer(x, i)
        return x

    def steps(self, prepared, p, max_d):
        x = prepared
        for d in range(1, max_d + 1):
            if d > 1:
                for i in range(self.start, self.last):
                    x = self.layer(x, i)
            x = self.layer(x, self.last, p)
            if self.ouro:
                x = self.read(x)
                yield x
            else:
                y = x
                for i in range(self.last + 1, self.total):
                    y = self.layer(y, i)
                yield self.read(y)


class SharedBlock:
    """Muon and IFM. The recurrent state excludes the final readout layers."""

    def __init__(self, tag, w):
        self.tag = tag
        self.w = w
        self.ifm = tag != "muon"
        self.head = w["output.output.weight" if self.ifm else "lm_head.weight"]
        self.device = self.head.device
        self.width = self.head.shape[1]
        self.D = 5 if self.ifm else 6
        self.dim = 64 if self.ifm else 128
        self.eps = 1e-6 if self.ifm else 1e-5
        theta = 1e6 if self.ifm else 5e5
        freq = 1 / theta ** (
            torch.arange(0, self.dim, 2, device=self.device).float() / self.dim
        )
        if not self.ifm:
            waves = 2 * torch.pi / freq
            smooth = (8192 / waves - 1) / 3
            freq = torch.where(
                waves > 8192,
                freq / 8,
                torch.where(
                    waves < 2048, freq, (1 - smooth) * freq / 8 + smooth * freq
                ),
            )
        phase = torch.outer(torch.arange(1024, device=self.device).float(), freq)
        phase = phase.repeat_interleave(2, -1) if self.ifm else phase.repeat(1, 2)
        self.cos, self.sin = phase.cos(), phase.sin()

    def norm(self, x, key=None):
        scale = None if key is None else self.w[key] + int(self.ifm)
        return F.rms_norm(x, (x.size(-1),), scale, self.eps)

    def rotate(self, x):
        length = x.size(2)
        if self.ifm:
            even, odd = x[..., ::2], x[..., 1::2]
            rotated = torch.stack((-odd, even), -1).flatten(-2)
        else:
            first, second = x.chunk(2, -1)
            rotated = torch.cat((-second, first), -1)
        return (x * self.cos[:length] + rotated * self.sin[:length]).to(x.dtype)

    def layer(self, x, prefix, params=None):
        def linear(v, name):
            return F.linear(v, self.w[prefix + name + ".weight"])

        a, b = (
            ("attention.norm", "nffn.norm")
            if self.ifm
            else ("input_layernorm", "post_attention_layernorm")
        )
        u = self.norm(x, prefix + a + ".weight")
        batch, length = u.shape[:2]

        def project(key):
            name = "attention.w" + key if self.ifm else "self_attn." + key + "_proj"
            return linear(u, name).view(batch, length, -1, self.dim).transpose(1, 2)

        q, k, v = self.rotate(project("q")), self.rotate(project("k")), project("v")
        copies = q.size(1) // k.size(1)
        att = F.scaled_dot_product_attention(
            q,
            k.repeat_interleave(copies, 1),
            v.repeat_interleave(copies, 1),
            is_causal=True,
        )
        att = att.transpose(1, 2).reshape(batch, length, self.width)
        y = linear(att, "attention.wo" if self.ifm else "self_attn.o_proj")
        if params is not None:
            y = y + ((att.float() @ params[0]) @ params[1]).to(y.dtype)
        x = x + y
        u = self.norm(x, prefix + b + ".weight")
        gate, up, down = (
            ("nffn.fc1", "nffn.fc3", "nffn.fc2")
            if self.ifm
            else ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
        )
        return x + linear(F.silu(linear(u, gate)) * linear(u, up), down)

    def prepare(self, ids):
        if self.ifm:
            e = self.layer(perturb(self.w["embed.weight"][ids]), "layers.0.")
            return (
                self.norm(e, "huginn_prelude_norm_module.weight")
                if self.tag == "ps"
                else e
            )
        e = perturb(self.w["model.embed_tokens.weight"][ids])
        for i in range(2):
            e = self.layer(e, f"model.prelude.layers.{i}.")
        return e

    def steps(self, e, params, max_d):
        x = torch.zeros_like(e) if self.ifm else e
        if self.tag in ("ps", "ortho"):
            dt = F.softplus(self.w["input_injection.dt_bias"].float())
            decay = torch.exp(-dt * self.w["input_injection.A_log"].float().exp())
            anchor = dt * F.linear(e, self.w["input_injection.input_adapter.weight"])
        for _ in range(max_d):
            if self.tag == "hs":
                x = F.linear(
                    torch.cat((x, e), -1),
                    self.w["input_injection.adapter.weight"],
                    self.w["input_injection.adapter.bias"],
                )
            elif self.ifm:
                retained = x * decay
                if self.tag == "ortho":
                    dot = (retained * anchor).sum(-1, keepdim=True)
                    retained = retained - anchor * (
                        dot / (anchor.square().sum(-1, keepdim=True) + 1e-6)
                    )
                x = (retained + anchor).to(e.dtype)
            if self.ifm:
                x = self.layer(x, "layers.1.")
                x = self.layer(x, "layers.2.", params)
                if self.tag == "hs":
                    x = self.norm(x)
                yield self.norm(self.layer(x, "layers.3."), "output.final_norm.weight")
            else:
                for i in range(3):
                    x = self.layer(
                        x, f"model.layers.layers.{i}.", params if i == 2 else None
                    )
                yield self.norm(x, "model.norm.weight")


class Huginn:
    """Huginn-0125 with zero initial state, matching the frozen MLX comparison."""

    def __init__(self, tag, w):
        self.tag = tag
        self.w = w
        self.head = w["lm_head.weight"]
        self.device = self.head.device
        self.width = 5280
        self.D = 8
        freq = 50000 ** (-torch.arange(0, 96, 2, device=self.device).float() / 96)
        phase = torch.outer(torch.arange(1024, device=self.device).float(), freq)
        self.cos = phase.cos()
        self.sin = phase.sin()

    def rotate(self, x):
        x = x.transpose(1, 2)
        a, b = x[..., ::2], x[..., 1::2]
        c, s = self.cos[: x.size(2)], self.sin[: x.size(2)]
        return torch.stack((a * c - b * s, b * c + a * s), -1).flatten(-2).to(x.dtype)

    def layer(self, x, section, i, params=None):
        w = self.w
        prefix = f"transformer.{section}.{i}."

        def norm(t, j):
            return F.rms_norm(t, (self.width,), w[prefix + f"norm_{j}.weight"], 1e-6)

        def lin(t, name):
            return F.linear(t, w[prefix + name + ".weight"])

        batch, length = x.shape[:2]
        q, k, v = lin(norm(x, 1), "attn.Wqkv").view(batch, length, 165, 96).chunk(3, 2)
        bias = w[prefix + "attn.qk_bias"]
        att = F.scaled_dot_product_attention(
            self.rotate(q + bias[0]),
            self.rotate(k + bias[1]),
            v.transpose(1, 2),
            is_causal=True,
        )
        att = att.transpose(1, 2).reshape(batch, length, self.width)
        proj = lin(att, "attn.proj")
        if params is not None:
            proj = proj + ((att.float() @ params[0]) @ params[1]).to(proj.dtype)
        x = norm(x + proj, 2)
        a, b = lin(norm(x, 3), "mlp.fc").chunk(2, -1)
        return norm(x + lin(F.silu(a) * b, "mlp.proj"), 4)

    def prepare(self, ids):
        e = perturb(self.w["transformer.wte.weight"][ids]) * self.width**0.5
        for j in range(2):
            e = self.layer(e, "prelude", j)
        return e

    def states(self, e, params, levels):
        last = self.w["transformer.ln_f.weight"]
        x = torch.zeros_like(e)
        for step in range(1, max(levels) + 1):
            x = F.linear(torch.cat((x, e), -1), self.w["transformer.adapter.weight"])
            for j in range(4):
                if torch.is_grad_enabled() and x.requires_grad:
                    from torch.utils.checkpoint import checkpoint

                    x = checkpoint(
                        self.layer,
                        x,
                        "core_block",
                        j,
                        params if j == 3 else None,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    x = self.layer(x, "core_block", j, params if j == 3 else None)
            if step in levels:
                y = F.rms_norm(x, (self.width,), last, 1e-6)
                for j in range(2):
                    y = self.layer(y, "coda", j)
                yield F.rms_norm(y, (self.width,), last, 1e-6)

    def steps(self, e, params, max_d):
        return self.states(e, params, range(1, max_d + 1))
