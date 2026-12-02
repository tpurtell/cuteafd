"""Bounded G4 preflight: real pinned MTP shard, no local GPU or HF credentials."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from .shard_cache import ShardCache, digest_file
from .source_manifest import sha


def query(argv):
    try:
        result = subprocess.run(argv, text=True, capture_output=True, timeout=15)
    except FileNotFoundError:
        return {"exit": 127, "stdout": "unavailable"}
    return {"exit": result.returncode, "stdout": result.stdout.strip()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--expected-gpu", choices=("G4", "H100", "A100"), default="G4")
    args = p.parse_args()
    args.root.mkdir(mode=0o700, parents=True, exist_ok=False)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    gpu = query(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version",
                 "--format=csv,noheader"])
    names = {"G4": "RTX PRO 6000 Blackwell", "H100": "H100", "A100": "A100"}
    rows = gpu["stdout"].splitlines()
    if gpu["exit"] or len(rows) != 1 or names[args.expected_gpu] not in rows[0]:
        raise RuntimeError("unexpected accelerator; no source transfer")
    _, memory, capability, _ = (v.strip() for v in rows[0].split(","))
    if int(memory.split()[0]) < 76_000 or float(capability) < 8.0:
        raise RuntimeError("accelerator below 80GB-class CUDA requirement; no source transfer")
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    disk0 = shutil.disk_usage(args.root)
    cache = ShardCache(args.root / "public-source", manifest,
                       budget_bytes=16 << 30, reserve_bytes=8 << 30)
    start = time.monotonic()
    with cache.phase(["mtp.safetensors"]) as paths:
        shard = paths["mtp.safetensors"]
        elapsed = time.monotonic() - start
        digest = digest_file(shard)
        size = shard.stat().st_size
    receipt = {
        "schema": "inkling2-colab-source-probe-v1",
        "source_manifest_sha256": sha(raw), "gpu": gpu, "ram_bytes": ram,
        "disk_total_bytes": disk0.total, "disk_free_before_bytes": disk0.free,
        "disk_free_after_bytes": shutil.disk_usage(args.root).free,
        "source_shard": "mtp.safetensors", "source_sha256": digest,
        "source_bytes": size, "download_verify_seconds": elapsed,
        "source_mib_per_s": size / 2**20 / elapsed,
        "systemd_user": query(["systemctl", "--user", "is-system-running"]),
        "quantized": False,
    }
    if digest != manifest["shards"]["mtp.safetensors"]["sha256"]:
        raise ValueError("probe digest differs from exact manifest")
    args.receipt.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with args.receipt.open("x") as stream:
        json.dump(receipt, stream, sort_keys=True)
        stream.write("\n")
    print(f"verified public source {size} bytes in {elapsed:.2f} seconds; receipt saved")


if __name__ == "__main__":
    main()
