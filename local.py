"""One standalone experiment. No scheduler, remote execution or automatic downloads."""

import argparse
import gc
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

BASE = Path(__file__).resolve().parent
CORE = BASE / "core"
sys.path.insert(0, str(CORE))
from checkpoints import manifest, prepare, pilot


def cohort(study):
    protocol = study / "protocol.json"
    if not protocol.exists():
        return list(manifest)
    spec = json.loads(protocol.read_bytes())
    return list(spec.get("tags", spec["models"]))


def implementation(study):
    group = study / "group.txt"
    return BASE / "tofu" / group.read_text().strip() if group.exists() else study


def fingerprint(study):
    """Bind resumable observations to this code, panel, labels and settings."""
    files = [BASE / "local.py", BASE / "weights.json"]
    folders = [CORE, study, BASE / "data"]
    if implementation(study) != study:
        folders.append(BASE / "tofu")
        files.append(study / "group.txt")
    for folder in folders:
        files.extend(
            p for p in folder.rglob("*") if p.suffix in {".json", ".py", ".md"}
        )
    h = hashlib.sha256()
    for path in sorted(files):
        h.update(path.relative_to(BASE).as_posix().encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def persist(path, blob):
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(blob)
    tmp.replace(path)


def read_record(path, seal):
    record = json.loads(gzip.decompress(path.read_bytes()))
    if record["seal"] != seal or record["job"] != path.name:
        raise ValueError(f"{path} belongs to another run. Choose a new --out.")
    return record


def run(args, study, out, tags):
    import torch
    import numpy as np
    import runtime

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Use --device cpu for a functional run.")
    torch.manual_seed(7121)
    torch.set_num_threads(6)
    record_dir = out / "checkpoints"
    record_dir.mkdir(parents=True, exist_ok=True)
    spec = dict(
        study=study.name,
        code=fingerprint(study),
        torch=str(torch.__version__),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        backend=device,
        device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    )
    seal = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    spec.update(seal=seal, count=1, failures={})
    meta = out / "meta.json"
    if meta.exists() and json.loads(meta.read_bytes()) != spec:
        raise SystemExit("Configuration changed. Choose a new output directory.")
    persist(meta, json.dumps(spec, indent=2).encode())
    runtime.ROOT = study if (study / "protocol.json").is_file() else CORE
    runtime.DEVICE = device
    runtime.OUT = out
    runtime.SEAL = seal
    runtime.TOFU = args.tofu_dir.resolve()
    if implementation(study) != study:
        sys.path.insert(0, str(BASE / "tofu"))
    sys.path.insert(0, str(implementation(study)))
    from tasks import answer

    configs = json.loads((CORE / "payload.json").read_bytes())["models"]
    configs.update(json.loads((CORE / "pilot_models.json").read_bytes()))
    for tag in tags:
        target = record_dir / (tag + "_trajectory")
        if target.exists():
            read_record(target, seal)
            print("Already completed", tag)
            continue
        print("Starting", tag, flush=True)
        files, digests = prepare(tag, args.weights, fetch=False)
        runtime.MODEL_HASH = hashlib.sha256(json.dumps(digests).encode()).hexdigest()

        def save(name, value, start):
            runtime.sync()
            assert name == target.name and value["tag"] == tag
            row = dict(
                job=name,
                seal=seal,
                weights=digests,
                data=dict(value=value, seconds=time.monotonic() - start),
            )
            payload = json.dumps(row, allow_nan=False, separators=(",", ":")).encode()
            persist(target, gzip.compress(payload, compresslevel=4, mtime=0))

        answer(tag, configs[tag], files, {}, save)
        read_record(target, seal)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print("Saved", target, flush=True)


def score(study, out):
    """Only score a complete cohort. Partial runs cannot silently change the denominator."""
    meta = json.loads((out / "meta.json").read_bytes())
    if meta["study"] != study.name or meta["code"] != fingerprint(study):
        raise SystemExit("Use the checkout and study that produced these checkpoints.")
    paths = [out / "checkpoints" / (tag + "_trajectory") for tag in cohort(study)]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(
            "Missing trajectories for full comparison: " + ", ".join(missing)
        )
    raw = out / "raw.zip"
    tmp = raw.with_suffix(".partial")
    with zipfile.ZipFile(tmp, "w") as archive:
        archive.writestr("meta.json", json.dumps(meta))
        for path in paths:
            read_record(path, meta["seal"])
            archive.write(path, path.name)
    tmp.replace(raw)
    if (study / "paired.py").exists() or implementation(study) != study:
        for folder, name in [(study, "protocol.json"), (study, "families.json"), (BASE / "tofu", "splits.json")]:
            if (folder / name).exists() and (name != "splits.json" or implementation(study) != study):
                persist(out / name, (folder / name).read_bytes())
        analyzer = study / "analyze.py"
        if not analyzer.exists():
            analyzer = implementation(study) / "analyze.py"
        subprocess.run([sys.executable, analyzer, raw, out], check=True)
        if (study / "paired.py").exists():
            subprocess.run([sys.executable, study / "paired.py", out], check=True)
        persist(out / "policies.sha256", hashlib.sha256((out / "policies.csv").read_bytes()).hexdigest().encode())
        print("Saved", out / "policies.csv")
        return
    if (study / "analyze.py").is_file():
        subprocess.run([sys.executable, study / "analyze.py", raw, out], check=True)
    if not (study / "analysis/compare.py").exists():
        print("Saved", out)
        return
    with (out / "comparison.txt").open("w") as log:
        subprocess.run(
            [sys.executable, study / "analysis/compare.py", out], stdout=log, check=True
        )
    print((out / "comparison.txt").read_text())


def main():
    if not __debug__:
        raise SystemExit("Run without -O. Protocol checks require assertions.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["list", "fetch", "run", "score"])
    p.add_argument(
        "--study", type=int, choices=json.loads((BASE / "studies.json").read_text())
    )
    p.add_argument("--models", nargs="+", choices=list(manifest | pilot) + ["all"])
    p.add_argument("--weights", type=Path, default=BASE / "weights")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--out", type=Path, default=BASE / "runs")
    p.add_argument("--tofu-dir", type=Path, default=BASE / "inputs/tofu")
    a = p.parse_args()
    if a.action == "list":
        for tag, item in (manifest | pilot).items():
            print(f"{tag:12} {item['name']}")
        return
    if a.action != "score" and not a.models:
        p.error("Specify --models TAG [TAG ...] or --models all")
    if a.action == "score" and a.models:
        p.error("Scoring uses the full study cohort. Omit --models.")
    tags = list(manifest) if a.models == ["all"] else a.models
    if a.models and "all" in tags:
        p.error("Use --models all by itself")
    if a.action == "fetch" and a.study and a.models == ["all"]:
        tags = cohort(BASE / "studies" / f"s{a.study}")
    if a.action == "fetch":
        for tag in tags:
            prepare(tag, a.weights, fetch=True)
        return
    if a.study is None:
        p.error("--study is required")
    study = BASE / "studies" / f"s{a.study}"
    out = a.out.resolve() / study.name
    if a.action == "run":
        if a.models == ["all"]:
            tags = cohort(study)
        if not set(tags) <= set(cohort(study)):
            p.error(f"Choose models from {cohort(study)}")
        run(a, study, out, tags)
    else:
        score(study, out)


if __name__ == "__main__":
    main()
