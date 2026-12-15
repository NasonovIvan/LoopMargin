"""Convert the pinned FP32 checkpoint to one deterministic BF16 safetensors file."""

from pathlib import Path
import hashlib
import json
import numpy as np
import struct

import sys

root = Path(sys.argv[1])
source = json.loads(
    Path(__file__).resolve().parents[1].joinpath("weights.json").read_text()
)["huginn"]
header = {}
parts = []
offset = 0
for entry in sorted(source["sources"], key=lambda item: item["name"]):
    name = entry["name"]
    if not name.endswith(".safetensors"):
        continue
    path = root / name
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"]
        f.seek(0)
        (length,) = struct.unpack("<Q", f.read(8))
        index = json.loads(f.read(length))
    for key, item in index.items():
        if key in ("__metadata__", "freqs_cis"):
            continue
        assert item["dtype"] == "F32" and key not in header
        lo, hi = item["data_offsets"]
        size = (hi - lo) // 2
        parts.append((path, 8 + length + lo, size // 2))
        header[key] = dict(
            dtype="BF16", shape=item["shape"], data_offsets=[offset, offset + size]
        )
        offset += size
encoded = json.dumps(header, separators=(",", ":")).encode()
encoded += b" " * (-len(encoded) % 8)
target = root / "converted.safetensors"
with target.with_suffix(".partial").open("wb") as dst:
    dst.write(struct.pack("<Q", len(encoded)) + encoded)
    for path, pos, count in parts:
        with path.open("rb") as stream:
            stream.seek(pos)
            while count:
                size = min(4194304, count)
                arr = np.fromfile(stream, dtype="<u4", count=size)
                assert len(arr) == size and np.isfinite(arr.view("<f4")).all()
                arr += 32767 + ((arr >> 16) & 1)
                (arr >> 16).astype("<u2").tofile(dst)
                count -= size
target.with_suffix(".partial").replace(target)
with target.open("rb") as f:
    checksum = hashlib.file_digest(f, "sha256").hexdigest()
assert checksum == source["converted"]["sha256"]
