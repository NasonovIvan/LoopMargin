"""Recurrent-medium IFM and native BaseLoop Llama with checkpoint-specified prelude/core/coda."""

from pathlib import Path
import torch
from torch.nn import functional as F
from model import SharedBlock, digest, load


class MuonLayout(SharedBlock):
    def __init__(self, w, cfg):
        super().__init__("muon", w)
        b = cfg["baseloop"]
        assert b["loop_strategy"] == "naive_loop"
        assert all(
            b[k]["type"] == "none"
            for k in ("history_injection", "input_injection", "timestep_conditioning")
        )
        self.depths = (b["prelude_depth"], b["shared_depth"], b["coda_depth"])
        self.names = ("prelude.layers", "layers.layers", "coda.layers")
        for name, depth in zip(self.names, self.depths):
            actual = {
                int(k.split(".")[3]) for k in w if k.startswith("model." + name + ".")
            }
            assert actual == set(range(depth)), (name, actual, depth)

    def stack(self, x, index, params=None):
        for i in range(self.depths[index]):
            x = self.layer(
                x,
                f"model.{self.names[index]}.{i}.",
                params if i == self.depths[index] - 1 else None,
            )
        return x

    def prepare(self, ids):
        return self.stack(self.w["model.embed_tokens.weight"][ids], 0)

    def steps(self, e, params, max_d):
        x = e
        for _ in range(max_d):
            x = self.stack(x, 1, params)
            yield self.norm(self.stack(x, 2), "model.norm.weight")
