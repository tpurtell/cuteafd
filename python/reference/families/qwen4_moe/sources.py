"""Immutable identity for the separate official BF16-root F32 adapter.

No Torch import and no network. The BF16 LFS lock is supplied only after review
of independent upstream revision metadata. A local cache symlink is not a lock.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

CHECKPOINT = "Qwen/Qwen4-35B-A3B"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
HEADERS_SHA256 = "57f173b1d8b84152dc203e0c9b86f095f777a1777fec0c786e1138d1dcba8fbf"
FP8_LOCK = json.loads(Path(__file__).with_name("reference-lock.json").read_text())
TRANSFORMERS_VERSION = FP8_LOCK["transformers_version"]
TRANSFORMERS_REVISION = FP8_LOCK["transformers_revision"]
ROOT_ARITHMETIC = {
    "source": "Pinned Transformers 5.26.0 Qwen4 MoE text source, deterministic layer-major adapter",
    "arithmetic": "Official BF16 values promoted to IEEE F32; fixed M128 causal tiles, ordered expert accumulation, native PLE rows, TF32/cache/MTP off.",
    "checkpoint_dtype": "bfloat16", "compute_dtype": "float32",
    "expert_arithmetic": "ordered_f32", "ple_arithmetic": "exact_bf16_to_f32",
    "geometry": "tiled",
}
METADATA = {
    "config.json": "14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba",
    "model.safetensors.index.json": "0e83dee470bca51ebfd44394ac57cd7136e3ce497660af7c47c171348242e947",
    "generation_config.json": FP8_LOCK["snapshot_files"]["generation_config.json"],
    "encoding_qwen4.py": FP8_LOCK["snapshot_files"]["encoding_qwen4.py"],
    "tokenization_qwen4.py": FP8_LOCK["snapshot_files"]["tokenization_qwen4.py"],
    "tokenizer_config.json": FP8_LOCK["snapshot_files"]["tokenizer_config.json"],
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    "README-tokenizer.md": FP8_LOCK["snapshot_files"]["README-tokenizer.md"],
    "LICENSE": "bbedc3fda3305820b977265f01b8619d87570a6739de3a5582c3464840f1e57a",
}
SHARDS = tuple(f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34))


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sealed_json(path, expected_sha256):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("reviewed lock digest mismatch")
    return json.loads(data)


def verify_metadata(snapshot):
    """Bind original BF16 native metadata before importing checkpoint Python."""
    snapshot = Path(snapshot)
    if snapshot.name != REVISION:
        raise ValueError("requires original BF16 snapshot revision")
    for name, digest in METADATA.items():
        if sha256(snapshot / name) != digest:
            raise ValueError(f"BF16 metadata differs: {name}")
    from checkpoint_tokenizer import tokenizer_identity
    identity = tokenizer_identity(snapshot)
    expected = {name: METADATA[name] for name in (
        "encoding_qwen4.py", "tokenization_qwen4.py", "tokenizer_config.json", "tiktoken.model")}
    if identity.get("tokenizer_files") != expected:
        raise ValueError("native tokenizer resources differ")
    return {**identity, "checkpoint": CHECKPOINT, "snapshot_revision": REVISION,
            "config_sha256": METADATA["config.json"]}


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                                     allow_nan=False).encode()).hexdigest()


def digest_is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def locked_payload_inventory(lock):
    """Validate an independently reviewed exact BF16 LFS lock, not a local alias."""
    if (lock.get("schema") != "cuteafd.qwen4_moe.bf16-lfs/1"
            or lock.get("checkpoint") != CHECKPOINT or lock.get("revision") != REVISION
            or lock.get("metadata") != METADATA
            or set(lock.get("shards", {})) != set(SHARDS)):
        raise ValueError("BF16 root or independently reviewed LFS inventory differs")
    shards = lock["shards"]
    if (any(not isinstance(row, dict) or set(row) != {"sha256", "bytes"}
            or not digest_is_sha256(row["sha256"]) or type(row["bytes"]) is not int or row["bytes"] <= 8
            for row in shards.values()) or sum(row["bytes"] for row in shards.values()) != 113_646_722_552):
        raise ValueError("invalid BF16 LFS payload inventory")
    return canonical_digest(shards)


def verify_snapshot(snapshot, lock_path, lock_sha):
    """Verify every actual BF16 shard payload before any model is loaded."""
    snapshot = Path(snapshot)
    lock = sealed_json(lock_path, lock_sha)
    inventory = locked_payload_inventory(lock)
    if snapshot.name != REVISION:
        raise ValueError("BF16 root or independently reviewed LFS inventory differs")
    if {p.name for p in snapshot.glob("*.safetensors")} != set(SHARDS):
        raise ValueError("snapshot shard inventory differs")
    verify_metadata(snapshot)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    found, combined = {}, hashlib.sha256()
    for name in SHARDS:
        path = snapshot / name
        item = lock["shards"][name]
        size = path.stat().st_size
        if size != item["bytes"]:
            raise ValueError(f"BF16 LFS extent differs: {name}")
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= min(100_000_000, size - 8):
                raise ValueError(f"invalid header: {name}")
            raw = stream.read(length)
        combined.update(f"{name}:{size}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        header = json.loads(raw)
        header.pop("__metadata__", None)
        last = 0
        for tensor, spec in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
            import math
            start, end = spec["data_offsets"]
            width = {"BF16": 2, "F32": 4, "I64": 8}.get(spec["dtype"])
            if (tensor in found or width is None or start != last
                    or end - start != math.prod(spec["shape"]) * width):
                raise ValueError(f"invalid tensor extent/dtype: {tensor}")
            found[tensor] = name
            last = end
        if 8 + length + last != size or sha256(path) != item["sha256"]:
            raise ValueError(f"BF16 LFS payload differs: {name}")
    if combined.hexdigest() != HEADERS_SHA256 or found != index or len(found) != 1466:
        raise ValueError("BF16 header or target inventory differs")
    return {"checkpoint": CHECKPOINT, "revision": REVISION, "lfs_lock_sha256": lock_sha,
            "headers_sha256": HEADERS_SHA256, "config_sha256": METADATA["config.json"],
            "payload_inventory_sha256": inventory}


def verify_vendor(runtime_lock, runtime_sha):
    """Validate installed sources before importing the family modeling module."""
    import importlib.util
    import os
    from importlib.metadata import distribution, version
    lock = sealed_json(runtime_lock, runtime_sha)
    if (lock.get("schema") != "cuteafd.qwen4_moe.f32-runtime/1"
            or lock.get("transformers_revision") != TRANSFORMERS_REVISION
            or lock.get("transformers_version") != TRANSFORMERS_VERSION
            or version("transformers") != TRANSFORMERS_VERSION):
        raise ValueError("requires the pinned independent Qwen4 MoE vendor runtime")
    image, image_sha = lock["image"], lock["image_sha256"]
    if (len(image_sha) != 64 or image_sha != os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", "").removeprefix("sha256:")
            or image != os.environ.get("CUTEAFD_REFERENCE_IMAGE")
            or not image.endswith("@sha256:" + image_sha)):
        raise ValueError("runtime image differs from independently reviewed digest")
    required_packages = {"torch", "transformers", "tokenizers", "safetensors", "tiktoken", "accelerate"}
    if not required_packages <= set(lock["packages"]):
        raise ValueError("runtime lock omits required distribution versions")
    if lock.get("determinism") != {"cublas_workspace_config": ":4096:8", "matmul_precision": "highest",
                                  "torch_matmul_tf32": False, "cudnn_tf32": False,
                                  "deterministic_algorithms": True, "cudnn_deterministic": True,
                                  "cudnn_benchmark": False}:
        raise ValueError("runtime lock omits deterministic F32 settings")
    required = FP8_LOCK["transformers_files"]
    files = lock["transformers_files"]
    if any(files.get(name) != digest for name, digest in required.items()) or "masking_utils.py" not in files:
        raise ValueError("runtime lock must include historical source pins and masking utils")
    spec = importlib.util.find_spec("transformers")
    if spec is None or spec.origin is None:
        raise ValueError("installed Transformers source is unavailable")
    root = Path(spec.origin).parent
    for name, digest in files.items():
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or sha256(path) != digest:
            raise ValueError(f"vendor source differs: {name}")
    if set(lock["package_records_sha256"]) != set(lock["packages"]):
        raise ValueError("runtime lock distribution inventory differs")
    for name, expected in lock["packages"].items():
        record = distribution(name).read_text("RECORD")
        if (version(name) != expected or record is None
                or hashlib.sha256(record.encode()).hexdigest() != lock["package_records_sha256"][name]):
            raise ValueError(f"runtime package record differs: {name}")
    # Exact source bytes and installed records were checked before importing.
    import torch
    import transformers
    import tokenizers
    actual={"torch":str(torch.__version__),"cuda":str(torch.version.cuda),
            "transformers":transformers.__version__,"tokenizers":tokenizers.__version__}
    if lock.get("runtime_versions") != actual:
        raise ValueError("actual runtime versions differ from reviewed lock")
    return {"transformers": TRANSFORMERS_VERSION, "transformers_revision": TRANSFORMERS_REVISION,
            "runtime_lock_sha256": runtime_sha,
            "modeling_qwen4_moe_sha256": files["models/qwen4_moe/modeling_qwen4_moe.py"],
            "configuration_qwen4_moe_sha256": files["models/qwen4_moe/configuration_qwen4_moe.py"],
            "masking_utils_sha256": files["masking_utils.py"]}
