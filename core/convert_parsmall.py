"""Convert the one legacy checkpoint to safetensors using weights-only torch.
Run with the torch interpreter. No pickle-based model loading by the inference code.
"""

from pathlib import Path
import hashlib, struct, torch, json

import sys

src = Path(sys.argv[1]) / "pytorch_model.bin"
exp = json.loads(
    Path(__file__).resolve().parents[1].joinpath("weights.json").read_text()
)["parsmall"]["sources"][0]["sha256"]
with src.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == exp
d = torch.load(src, map_location="cpu", weights_only=True)
meta = {}
blobs = []
off = 0
for k, v in d.items():
    assert isinstance(v, torch.Tensor)
    if k.endswith("freqs_cis"):
        continue
    v = v.detach().cpu().contiguous()
    blob = v.reshape(-1).view(torch.uint8).numpy()
    dt = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float16: "F16"}[v.dtype]
    meta[k] = dict(dtype=dt, shape=list(v.shape), data_offsets=[off, off + len(blob)])
    blobs.append(blob)
    off += len(blob)
header = json.dumps(meta, separators=(",", ":")).encode()
header += b" " * ((-len(header)) % 8)
dst = src.parent / "converted.safetensors"
with dst.with_suffix(".tmp").open("wb") as f:
    f.write(struct.pack("<Q", len(header)))
    f.write(header)
    for x in blobs:
        f.write(x)
dst.with_suffix(".tmp").replace(dst)
print(len(meta), list(meta)[:20])
