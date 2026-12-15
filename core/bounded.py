"""Bound CPU RSS by keeping at most three shard mappings in the lookup cache.
The protocol code and arithmetic in reader and worker are unchanged."""

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
import json, sys, struct, torch


class Bank(Mapping):
    def __init__(self, files):
        self.entries = {}
        dtype = dict(
            F32=torch.float32,
            F16=torch.float16,
            BF16=torch.bfloat16,
            F8_E4M3=torch.float8_e4m3fn,
            U8=torch.uint8,
            I8=torch.int8,
            I32=torch.int32,
            I64=torch.int64,
        )
        for p in files:
            with p.open("rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                assert 0 < n < 2**27
                header = json.loads(f.read(n))
            end = 0
            for k, v in header.items():
                if k == "__metadata__":
                    continue
                assert k not in self.entries, k
                a, b = v["data_offsets"]
                self.entries[k] = (
                    p,
                    n + 8 + a,
                    n + 8 + b,
                    dtype[v["dtype"]],
                    v["shape"],
                )
                end = max(end, b)
            assert end + 8 + n == p.stat().st_size

        @lru_cache(maxsize=3)
        def mapped(p):
            return torch.from_file(str(p), size=p.stat().st_size, dtype=torch.uint8)

        self.cache = mapped

    def __iter__(self):
        return iter(self.entries)

    def __len__(self):
        return len(self.entries)

    def __contains__(self, k):
        return k in self.entries

    def __getitem__(self, k):
        p, a, b, kind, shape = self.entries[k]
        return self.cache(p)[a:b].view(kind).view(shape)
