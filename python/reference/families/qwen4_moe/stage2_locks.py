"""CPU metadata and serial read-only payload verification for the official root.

The HF API response must be the immutable revision metadata from the trusted
official endpoint, not a local cache listing. No download or runtime install.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from . import sources


def lock_from_hf_metadata(metadata, snapshot):
    """Cross-check official revision blob/LFS records against pinned metadata."""
    snapshot = Path(snapshot)
    if (metadata.get("sha") != sources.REVISION or metadata.get("id") != sources.CHECKPOINT
            or metadata.get("private") is not False or metadata.get("gated") is not False):
        raise ValueError("not exact public official revision metadata")
    observed = sources.verify_metadata(snapshot)
    rows = metadata["siblings"]
    entries = {r["rfilename"]: r for r in rows}
    if len(entries) != len(rows) or {n for n in entries if n.endswith(".safetensors")} != set(sources.SHARDS):
        raise ValueError("official LFS record inventory differs")
    for name, sha in sources.METADATA.items():
        data = (snapshot / name).read_bytes()
        row = entries[name]
        if hashlib.sha256(data).hexdigest() != sha or len(data) != row["size"]:
            raise ValueError(f"local immutable metadata differs: {name}")
        if row.get("lfs"):
            if row["lfs"].get("sha256") != sha or row["lfs"]["size"] != len(data):
                raise ValueError(f"official metadata LFS identity differs: {name}")
        elif hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != row["blobId"]:
            raise ValueError(f"official metadata Git blob differs: {name}")
    shards = {}
    for name in sources.SHARDS:
        row = entries[name]
        if row["size"] != row.get("lfs",{}).get("size"):
            raise ValueError(f"missing official LFS extent: {name}")
        shards[name] = {"bytes": row["size"], "sha256": row["lfs"]["sha256"]}
    lock = {"schema":"cuteafd.qwen4_moe.bf16-lfs/1", "checkpoint":sources.CHECKPOINT,
            "revision":sources.REVISION,"metadata":sources.METADATA,"shards":shards}
    sources.locked_payload_inventory(lock)
    return lock, observed


def verify_serial(snapshot, lock, *, lock_sha, receipt_path):
    """Verify original actual full bytes sequentially; no cache files or copies.

    Caller supplies approved read-only source under durable job/build lease.
    Persist partial measured receipt, never mark a partial run passed.
    """
    snapshot, receipt_path = Path(snapshot), Path(receipt_path)
    if receipt_path.exists():
        raise ValueError("new immutable verification receipt required")
    expected = sources.sealed_json(lock, lock_sha)
    sources.locked_payload_inventory(expected)
    sources.verify_metadata(snapshot)
    rows = []
    for shard in sources.SHARDS:
        path = snapshot/shard
        before = path.stat()
        t = time.monotonic()
        digest = hashlib.sha256()
        count = 0
        with path.open("rb") as stream:
            while block := stream.read(8*1024*1024):
                digest.update(block)
                count += len(block)
        after = path.stat()
        actual = digest.hexdigest()
        ok = (count == before.st_size == expected["shards"][shard]["bytes"]
              and actual == expected["shards"][shard]["sha256"]
              and (before.st_dev,before.st_ino,before.st_mtime_ns) == (after.st_dev,after.st_ino,after.st_mtime_ns))
        row = {"path":shard,"bytes":count,"sha256":actual,"seconds":time.monotonic()-t,"matches":ok}
        rows.append(row)
        receipt = {"schema":"cuteafd.qwen4_moe.serial-lfs-verification/1","checkpoint":sources.CHECKPOINT,
                   "revision":sources.REVISION,"lfs_lock_sha256":lock_sha,"rows":rows,
                   "passed":len(rows)==33 and all(r["matches"] for r in rows)}
        part = receipt_path.with_suffix(receipt_path.suffix+".pending")
        with part.open("wb") as f:
            f.write(json.dumps(receipt,sort_keys=True).encode()+b"\n")
            f.flush();os.fsync(f.fileno())
        part.replace(receipt_path)
        print(f'{shard} {count} bytes {actual} {row["seconds"]:.2f}s match={ok}',flush=True)
        if not ok:
            raise ValueError(f"official BF16 payload mismatch: {shard}")
    return receipt



def verify_installed_record(distribution):
    """Verify every recorded installed file, with bounded streaming reads."""
    import base64
    import csv
    import io
    import sys
    record = distribution.read_text("RECORD")
    if not record:
        raise ValueError("installed distribution lacks RECORD")
    prefix = Path(sys.prefix).resolve()
    root = Path(distribution.locate_file("")).resolve()
    files = 0
    for name, encoded, size in csv.reader(io.StringIO(record)):
        if not encoded:
            continue
        algorithm, expected = encoded.split("=",1)
        path = Path(distribution.locate_file(name)).resolve()
        if (algorithm != "sha256" or not (path.is_relative_to(prefix) or path.is_relative_to(root))
                or not path.is_file() or path.stat().st_size != int(size)):
            raise ValueError("invalid installed distribution RECORD entry")
        actual = base64.urlsafe_b64encode(bytes.fromhex(sources.sha256(path))).decode().rstrip("=")
        if actual != expected:
            raise ValueError("installed package differs from RECORD")
        files += 1
    if not files:
        raise ValueError("installed distribution has no hashed files")
    return hashlib.sha256(record.encode()).hexdigest()


def runtime_lock_from_installed(vendor_manifest, *, manifest_sha, image, image_sha):
    """Pin provisioned environment only when exact reviewed vendor source exists."""
    from importlib.metadata import distribution, PackageNotFoundError
    import importlib.util
    from .qualification import DETERMINISM
    manifest = sources.sealed_json(vendor_manifest, manifest_sha)
    files = manifest.get("files",{})
    if (manifest.get("schema") != "cuteafd.qwen4_moe.vendor-source/1"
            or manifest.get("transformers_revision") != sources.TRANSFORMERS_REVISION
            or manifest.get("transformers_version") != sources.TRANSFORMERS_VERSION
            or any(files.get(k)!=v for k,v in sources.FP8_LOCK["transformers_files"].items())
            or "masking_utils.py" not in files
            or not all(sources.digest_is_sha256(x) for x in files.values())):
        raise ValueError("reviewed exact vendor-source manifest required")
    if (not sources.digest_is_sha256(image_sha) or not image.endswith("@sha256:"+image_sha)
            or os.environ.get("CUTEAFD_REFERENCE_IMAGE") != image
            or os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256","").removeprefix("sha256:") != image_sha):
        raise ValueError("reviewed immutable runtime image required")
    try:
        packages = {name:distribution(name) for name in
                    ("torch","transformers","tokenizers","safetensors","tiktoken","accelerate")}
    except PackageNotFoundError as e:
        raise ValueError(f"runtime provisioning missing {e.name}; no installation attempted") from None
    if packages["transformers"].version != sources.TRANSFORMERS_VERSION:
        raise ValueError("runtime provisioning is not exact Transformers 5.26.0")
    spec = importlib.util.find_spec("transformers")
    if spec is None or spec.origin is None:
        raise ValueError("installed Transformers source is unavailable")
    root = Path(spec.origin).parent.resolve()
    for name,sha in files.items():
        path=(root/name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sources.sha256(path)!=sha:
            raise ValueError(f"installed vendor source differs: {name}")
    records={k:verify_installed_record(d) for k,d in packages.items()}
    # NGC dist-info version and torch.__version__ legitimately differ. Both
    # are sealed, rather than falsely comparing package metadata to imports.
    import torch
    import transformers
    import tokenizers
    actual={"torch":str(torch.__version__),"cuda":str(torch.version.cuda),
            "transformers":transformers.__version__,"tokenizers":tokenizers.__version__}
    return {"schema":"cuteafd.qwen4_moe.f32-runtime/1",
            "transformers_revision":sources.TRANSFORMERS_REVISION,
            "transformers_version":sources.TRANSFORMERS_VERSION,"transformers_files":files,
            "image":image,"image_sha256":image_sha,"determinism":DETERMINISM,
            "packages":{k:d.version for k,d in packages.items()},
            "package_records_sha256":records,"runtime_versions":actual}


def runtime_main(argv=None):
    p=argparse.ArgumentParser(description="Verify installed runtime without installing/downloading")
    p.add_argument("--vendor-manifest",type=Path,required=True)
    p.add_argument("--manifest-sha",required=True)
    p.add_argument("--image",required=True)
    p.add_argument("--image-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(argv)
    lock=runtime_lock_from_installed(a.vendor_manifest,manifest_sha=a.manifest_sha,
                                    image=a.image,image_sha=a.image_sha)
    with a.out.open("xb") as f:
        f.write(json.dumps(lock,sort_keys=True,separators=(",",":")).encode()+b"\n")
    print("Verified installed runtime lock",sources.sha256(a.out))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot",type=Path,required=True)
    sub=p.add_subparsers(dest="action",required=True)
    derive=sub.add_parser("derive")
    derive.add_argument("--hf-metadata",type=Path,required=True)
    derive.add_argument("--out",type=Path,required=True)
    verify=sub.add_parser("verify")
    verify.add_argument("--lock",type=Path,required=True)
    verify.add_argument("--receipt",type=Path,required=True)
    verify.add_argument("--lock-sha",required=True)
    a=p.parse_args(argv)
    if a.action=="derive":
        lock,_=lock_from_hf_metadata(json.loads(a.hf_metadata.read_bytes()),a.snapshot)
        with a.out.open("xb") as stream:
            stream.write(json.dumps(lock,sort_keys=True,separators=(",",":")).encode()+b"\n")
        print("Independent official LFS lock", sources.sha256(a.out))
    else:
        receipt=verify_serial(a.snapshot,a.lock,lock_sha=a.lock_sha,receipt_path=a.receipt)
        if not receipt["passed"]:
            raise ValueError("payload verification incomplete")


if __name__=="__main__":
    import sys
    if sys.argv[1:2] == ["runtime"]:
        runtime_main(sys.argv[2:])
    else:
        main()
