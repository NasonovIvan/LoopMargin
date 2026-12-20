"""Acquire only explicit public files and validate local weights before use."""

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

CORE = Path(__file__).resolve().parent
manifest = json.loads((CORE.parent / "weights.json").read_bytes())


pilot = json.loads((CORE / "pilot_weights.json").read_bytes())


def check(path, spec):
    if "size" in spec and path.stat().st_size != spec["size"]:
        raise ValueError(f"Unexpected size for {path}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if "sha256" in spec and digest != spec["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    if "sha256" not in spec:
        print("No historical digest, verified size only:", path, digest)
    return digest


def prepare(tag, root, fetch):
    info = (manifest | pilot)[tag]
    folder = root.resolve() / tag
    folder.mkdir(exist_ok=True, parents=True)
    if "converted" in info:
        final = folder / info["converted"]["name"]
        if final.exists():
            return [final], [check(final, info["converted"])]
    paths = []
    hashes = []
    for spec in info["sources"]:
        path = folder / spec["name"]
        if not path.exists():
            if not fetch:
                raise FileNotFoundError(
                    f"{path} missing. Supply it or use fetch --models {tag}"
                )
            print("Downloading", path, flush=True)
            tmp = path.with_suffix(".partial")
            with urlopen(spec["url"], timeout=180) as src, tmp.open("wb") as stream:
                shutil.copyfileobj(src, stream, 4 << 20)
            digest = check(tmp, spec)
            tmp.replace(path)
        else:
            digest = check(path, spec)
        paths.append(path)
        hashes.append(digest)
    if "converted" in info:
        subprocess.run([sys.executable, CORE / f"convert_{tag}.py", folder], check=True)
        return [final], [check(final, info["converted"])]
    return paths, hashes
