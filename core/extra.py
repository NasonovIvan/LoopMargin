"""Torch prefill ports of the six phase3 recurrent checkpoints."""

import json
import math
from pathlib import Path
import struct

import torch
from noise import perturb
from torch.nn import functional as F

DEPTHS = {
    "small": (1, 2, 3, 4),
    "loopt": (1, 2, 3, 4),
    "loopq": (1, 2, 3, 4),
    "llama": (2, 4, 8, 16),
    "olmo": (1, 2, 4, 8),
    "parsmall": (1, 2, 4, 8),
}
DEPTHS.update({t: (2, 4, 8) for t in ("gem", "tin", "oll", "exa", "q4")})
RAVEN = ("llama", "olmo", "gem", "tin", "oll")
LDS = ("loopt", "loopq", "exa", "q4")


def _tensors(files):
    """Memory map original tensors. All released shards here are BF16/F32."""
    types = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    out = {}
    for path in files:
        size = path.stat().st_size
        with path.open("rb") as stream:
            (n,) = struct.unpack("<Q", stream.read(8))
            if not 0 < n < min(2**27, size - 8):
                raise ValueError(f"{path.name}: invalid safetensors header length")
            header = json.loads(stream.read(n))
        raw = torch.from_file(str(path), size=size, dtype=torch.uint8)
        end = 0
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            start, stop = entry["data_offsets"]
            if not 0 <= start <= stop <= size - 8 - n or key in out:
                raise ValueError(f"{path.name}: invalid offset or duplicate key {key}")
            dtype = types[entry["dtype"]]
            out[key] = (
                raw[8 + n + start : 8 + n + stop].view(dtype).reshape(entry["shape"])
            )
            end = max(end, stop)
        if end != size - 8 - n:
            raise ValueError(f"{path.name}: safetensors payload size mismatch")
    return out


class Extra:
    """Full-prefix recurrent inference. Recurrent depth counts visits to the core."""

    def __init__(self, tag, files, device):
        self.tag = tag
        self.depths = DEPTHS[tag]
        self.D = self.depths[-1]
        self.device = torch.device(device)
        files = [Path(path) for path in files]
        if not files:
            raise ValueError(f"{tag}: no checkpoint shards")
        config = Path(__file__).with_name(f"{tag}-config.json")
        raw = json.loads(config.read_text())
        self.c = c = raw.get("base_config_dict", raw.get("model", raw))
        self.w = _tensors(files)
        self._layout(raw)
        self.width = c.get("hidden_size", c.get("n_embd"))
        self.heads = c.get("num_attention_heads", c.get("n_heads"))
        self.kv_heads = c["num_key_value_heads"]
        self.dim = c.get("head_dim", self.width // self.heads)
        self.eps = c.get("rms_norm_eps", c.get("norm_eps"))
        rope = c["rope_settings"] if tag == "parsmall" else c
        theta = rope.get(
            "rope_theta",
            rope.get("rope_base", rope.get("rope_parameters", {}).get("rope_theta")),
        )
        self.attn_width = self.heads * self.dim
        if self.heads % self.kv_heads or self.dim % 2:
            raise ValueError(f"{tag}: inconsistent head configuration")
        inv = float(theta) ** (
            -torch.arange(0, self.dim, 2, dtype=torch.float64) / self.dim
        )
        scaling = c.get("rope_parameters") if tag == "exa" else c.get("rope_scaling")
        if scaling:
            if scaling["rope_type"] != "llama3":
                raise ValueError(f"{tag}: unsupported RoPE scaling")
            ratio = scaling["original_max_position_embeddings"] * inv / (2 * math.pi)
            low, high = scaling["low_freq_factor"], scaling["high_freq_factor"]
            a = ((ratio - low) / (high - low)).clamp(0, 1)
            inv = inv * (a + (1 - a) / scaling["factor"])
        self.freq = inv.float().to(self.device)
        self._validate()
        self.w = {
            k: v.to(
                self.device,
                torch.bfloat16 if tag != "parsmall" and v.ndim == 2 else v.dtype,
            )
            for k, v in self.w.items()
            if not k.startswith("q_head.")
        }
        self.head = self.w[self.head_key]
        if tag == "small":
            self.input_gate = self.w["model.recurrent_gate"].float().sigmoid()
        if tag == "parsmall":
            self.dt = F.softplus(self.w["transformer.adapter.dt_bias"].float())
            self.retain = torch.exp(
                -self.dt * self.w["transformer.adapter.A_log"].float().exp()
            )
        if tag in LDS:
            self.decay = self.w["reasoning.gate.A_log"].float().exp()

    def _layout(self, raw):
        if self.tag in RAVEN or self.tag == "parsmall":
            sections = ("prelude", "core_block", "coda")
            counts = [
                self.c[f"n_layers_in_{name}"]
                for name in ("prelude", "recurrent_block", "coda")
            ]
            self.emb_key, self.final_key = (
                "transformer.wte.weight",
                "transformer.ln_f.weight",
            )
            self.head_key = "lm_head.weight"
            roots = [f"transformer.{name}" for name in sections]
        elif self.tag in LDS:
            sections = ("encoder", "reasoning", "decoder")
            counts = [len(raw[f"{name}_layer_indices"]) for name in sections]
            roots = [f"{name}.layers" for name in sections]
            self.emb_key, self.final_key = (
                "encoder.embed_tokens.weight",
                "decoder.norm.weight",
            )
            self.head_key = "decoder.lm_head.weight"
        else:
            sections = ("prelude", "core", "coda")
            counts = [self.c[f"num_{name}_layers"] for name in sections]
            roots = [f"model.{name}_layers" for name in sections]
            self.emb_key, self.final_key = (
                "model.embed_tokens.weight",
                "model.norm.weight",
            )
            self.head_key = "lm_head.weight"
        self.pre, self.core, self.post = [
            tuple(f"{prefix}.{i}." for i in range(count))
            for prefix, count in zip(roots, counts)
        ]
        if self.head_key not in self.w and self.c.get(
            "tie_word_embeddings", self.c.get("tie_embeddings")
        ):
            self.head_key = self.emb_key

    def _validate(self):
        h, kv, m = self.width, self.kv_heads * self.dim, self.c["intermediate_size"]
        vocab = self.c.get("padded_vocab_size", self.c["vocab_size"])
        required = {
            self.emb_key: (vocab, h),
            self.final_key: (h,),
            self.head_key: (vocab, h),
        }
        if self.tag in RAVEN:
            required["transformer.adapter.weight"] = (h, 2 * h)
            layer = {
                "norm_1": (h,),
                "norm_2": (h,),
                "attn.Wqkv": (self.attn_width + 2 * kv, h),
                "attn.proj": (h, self.attn_width),
                "mlp.fc": (2 * m, h),
                "mlp.proj": (h, m),
            }
            if self.tag in ("olmo", "oll"):
                layer.update({"attn.q_norm": (h,), "attn.k_norm": (kv,)})
            if self.tag == "gem":
                layer.update({"norm_3": (h,), "norm_4": (h,)})
        elif self.tag == "parsmall":
            required.update(
                {
                    "transformer.adapter.B": (h, h),
                    "transformer.adapter.A_log": (h,),
                    "transformer.adapter.dt_bias": (h,),
                    "transformer.ln_prelude.weight": (h,),
                    "transformer.C.weight": (h, h),
                }
            )
            layer = {
                "norm_1": (h,),
                "norm_2": (h,),
                "attn.c_q": (h, h),
                "attn.c_k": (kv, h),
                "attn.c_v": (kv, h),
                "attn.c_proj": (h, h),
                "mlp.fc": (m, h),
                "mlp.proj": (h, m),
            }
        else:
            layer = {
                "input_layernorm": (h,),
                "post_attention_layernorm": (h,),
                "self_attn.q_proj": (self.attn_width, h),
                "self_attn.k_proj": (kv, h),
                "self_attn.v_proj": (kv, h),
                "self_attn.o_proj": (h, self.attn_width),
                "mlp.gate_proj": (m, h),
                "mlp.up_proj": (m, h),
                "mlp.down_proj": (h, m),
            }
            if self.tag in ("loopq", "q4", "exa"):
                layer.update(
                    {"self_attn.q_norm": (self.dim,), "self_attn.k_norm": (self.dim,)}
                )
            if self.tag == "exa":
                layer["post_feedforward_layernorm"] = layer.pop("input_layernorm")
            if self.tag in LDS:
                p = "reasoning.gate."
                rank = self.w[p + "dt_input_proj.weight"].shape[0]
                required.update(
                    {
                        p + "dt_input_proj.weight": (rank, h),
                        p + "delta_proj.weight": (h, rank),
                        p + "delta_proj.bias": (h,),
                        p + "A_log": (h,),
                    }
                )
            else:
                required.update(
                    {"model.recurrent_gate": (h,), "model.recurrent_norm.weight": (h,)}
                )
        for prefix in self.pre + self.core + self.post:
            required.update(
                {prefix + key + ".weight": shape for key, shape in layer.items()}
            )
            if self.tag == "parsmall":
                index = {"prelude": 1, "core_block": 3, "coda": 5}[prefix.split(".")[1]]
                if prefix.endswith(".1."):
                    required[prefix + "attn.ve_gate.weight"] = (self.kv_heads, 32)
                    required[f"value_embeds.{index}.weight"] = (vocab, kv)
        for key, shape in required.items():
            if key not in self.w or tuple(self.w[key].shape) != shape:
                raise ValueError(
                    f"{self.tag}: expected tensor {key} with shape {shape}"
                )
        optional = (
            {
                "q_head.0.bias": (h,),
                "q_head.0.weight": (h,),
                "q_head.1.bias": (1,),
                "q_head.1.weight": (1, h),
            }
            if self.tag in LDS
            else {}
        )
        for key in self.w.keys() & optional.keys():
            if tuple(self.w[key].shape) != optional[key]:
                raise ValueError(f"{self.tag}: invalid halting head shape for {key}")
        extras = set(self.w) - required.keys() - optional.keys()
        if extras:
            raise ValueError(
                f"{self.tag}: unmapped checkpoint tensors {sorted(extras)}"
            )

    def _rms(self, x, key=None, eps=None):
        value = x.float()
        value = value * torch.rsqrt(
            value.square().mean(dim=-1, keepdim=True)
            + (self.eps if eps is None else eps)
        )
        if key is not None:
            value = value * (
                self.w[key].float() + 1
                if self.tag == "gem"
                else self.w[key].to(x.dtype).float()
            )
        return value.to(x.dtype)

    def _attn(self, q, k, v, cos, sin):
        def split(x):
            return x.unflatten(-1, (-1, self.dim)).transpose(1, 2)

        def rotate(x):
            x = split(x)
            if self.tag == "parsmall":
                a, b = x[..., ::2], x[..., 1::2]
                y = torch.stack((a * cos - b * sin, b * cos + a * sin), dim=-1).flatten(
                    -2
                )
                return self._rms(y.to(x.dtype), eps=torch.finfo(x.dtype).eps)
            a, b = x.chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).to(x.dtype)

        if self.tag == "gem":
            qq = rotate(q)
            kk = rotate(k).repeat_interleave(2, dim=1)
            vv = split(v).repeat_interleave(2, dim=1)
            attn = (
                torch.tanh(((qq @ kk.transpose(-2, -1)) * (self.dim**-0.5)) / 50) * 50
            )
            mask = torch.ones(attn.shape[-2:], device=q.device, dtype=torch.bool).triu(
                1
            )
            y = (
                attn.masked_fill(mask, torch.finfo(attn.dtype).min)
                .float()
                .softmax(-1)
                .to(q.dtype)
                @ vv
            )
            return y.transpose(1, 2).reshape(q.shape)
        out = F.scaled_dot_product_attention(
            rotate(q),
            rotate(k),
            split(v),
            is_causal=True,
            enable_gqa=self.heads != self.kv_heads,
        )
        return out.transpose(1, 2).reshape(q.shape)

    def _layer(self, x, prefix, ids, cos, sin, params):
        def norm(t, key):
            return self._rms(t, prefix + key + ".weight")

        def linear(t, key):
            return F.linear(t, self.w[prefix + key + ".weight"])

        def projection(t, key):
            out = linear(t, key)
            if params is not None:
                a, b = params
                out = out + ((t.float() @ a) @ b).to(out.dtype)
            return out

        def gated(a, b):
            return a * a.sigmoid() * b

        if self.tag in RAVEN:
            postnorm = self.tag in ("olmo", "oll")
            u = x if postnorm else norm(x, "norm_1")
            kv = self.kv_heads * self.dim
            q, k, v = linear(u, "attn.Wqkv").split((self.attn_width, kv, kv), dim=-1)
            if postnorm:
                q, k = norm(q, "attn.q_norm"), norm(k, "attn.k_norm")
            out = projection(self._attn(q, k, v, cos, sin), "attn.proj")
            if self.tag == "gem":
                x = x + norm(out, "norm_2")
                a, b = linear(norm(x, "norm_3"), "mlp.fc").chunk(2, -1)
                return x + norm(
                    linear(F.gelu(a, approximate="tanh") * b, "mlp.proj"), "norm_4"
                )
            x = x + (norm(out, "norm_1") if postnorm else out)
            a, b = linear(x if postnorm else norm(x, "norm_2"), "mlp.fc").chunk(
                2, dim=-1
            )
            out = linear(gated(a, b), "mlp.proj")
            return x + (norm(out, "norm_2") if postnorm else out)
        if self.tag == "parsmall":
            u = norm(x, "norm_1")
            q, k, v = [linear(u, "attn.c_" + name) for name in "qkv"]
            if prefix + "attn.ve_gate.weight" in self.w:
                index = {"prelude": 1, "core_block": 3, "coda": 5}[prefix.split(".")[1]]
                values = self.w[f"value_embeds.{index}.weight"][ids]
                gate = 2 * linear(u[..., :32], "attn.ve_gate").sigmoid()
                v = v + (
                    gate.unsqueeze(-1) * values.unflatten(-1, (self.kv_heads, self.dim))
                ).flatten(-2)
            x = x + projection(self._attn(q, k, v, cos, sin), "attn.c_proj")
            return x + linear(
                linear(norm(x, "norm_2"), "mlp.fc").relu().square(), "mlp.proj"
            )
        u = x if self.tag == "exa" else norm(x, "input_layernorm")
        q, k, v = [linear(u, f"self_attn.{name}_proj") for name in "qkv"]
        if self.tag in ("loopq", "q4", "exa"):
            q = norm(q.unflatten(-1, (-1, self.dim)), "self_attn.q_norm").flatten(-2)
            k = norm(k.unflatten(-1, (-1, self.dim)), "self_attn.k_norm").flatten(-2)
        if self.tag == "exa":
            x = x + norm(
                projection(self._attn(q, k, v, cos, sin), "self_attn.o_proj"),
                "post_attention_layernorm",
            )
            h = linear(
                gated(linear(x, "mlp.gate_proj"), linear(x, "mlp.up_proj")),
                "mlp.down_proj",
            )
            return x + norm(h, "post_feedforward_layernorm")
        x = x + projection(self._attn(q, k, v, cos, sin), "self_attn.o_proj")
        u = norm(x, "post_attention_layernorm")
        return x + linear(
            gated(linear(u, "mlp.gate_proj"), linear(u, "mlp.up_proj")), "mlp.down_proj"
        )

    def _stack(self, x, section, ids, cos, sin, params=None):
        for index, key in enumerate(section):
            x = self._layer(
                x, key, ids, cos, sin, params if index == len(section) - 1 else None
            )
        return x

    def prepare(self, ids):
        """Encode Long[B,L] input and package it with positional and value-embedding inputs."""
        angle = torch.outer(
            torch.arange(ids.shape[1], dtype=torch.float32, device=self.device),
            self.freq,
        )
        cos, sin = angle.cos(), angle.sin()
        e = self._stack(
            perturb(
                self.w[self.emb_key][ids] * 48
                if self.tag == "gem"
                else self.w[self.emb_key][ids]
            ),
            self.pre,
            ids,
            cos,
            sin,
        )
        if self.tag == "parsmall":
            e = self._rms(e, "transformer.ln_prelude.weight")
        return e, ids, cos, sin

    def states(self, prepared, params, levels):
        """Yield normalized [B,L,H] states at requested unique positive depths, ascending."""
        levels = sorted(levels)
        if not levels or len(set(levels)) != len(levels) or levels[0] < 1:
            raise ValueError("levels must be nonempty unique positive depths")
        e, ids, cos, sin = prepared
        x = torch.zeros_like(e) if self.tag in RAVEN or self.tag == "parsmall" else e
        if self.tag == "parsmall":
            update = self.dt * F.linear(e, self.w["transformer.adapter.B"])
        for step in range(1, levels[-1] + 1):
            if self.tag in RAVEN:
                x = F.linear(
                    torch.cat((x, e), dim=-1), self.w["transformer.adapter.weight"]
                )
            elif self.tag == "small":
                x = self._rms(
                    x.float() + self.input_gate * e, "model.recurrent_norm.weight"
                ).to(e.dtype)
            elif self.tag == "parsmall":
                x = (x * self.retain + update).to(e.dtype)
            old = x
            x = self._stack(x, self.core, ids, cos, sin, params)
            if self.tag in LDS:
                p = "reasoning.gate."
                delta = F.linear(x - old, self.w[p + "dt_input_proj.weight"])
                dt = (
                    F.linear(delta, self.w[p + "delta_proj.weight"]).float()
                    + self.w[p + "delta_proj.bias"]
                )
                retain = torch.exp(-F.softplus(dt) * self.decay)
                x = (retain * x + (1 - retain) * old).to(e.dtype)
            if step in levels:
                y = (
                    F.linear(x, self.w["transformer.C.weight"])
                    if self.tag == "parsmall"
                    else x
                )
                yield self._rms(
                    self._stack(y, self.post, ids, cos, sin), self.final_key
                )
