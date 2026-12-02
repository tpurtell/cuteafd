"""Immutable public-HF source inventory for the bounded Colab Inkling reader.

Only fetch metadata and safetensors headers here. The VM must independently
verify each complete shard's size and LFS SHA-256 before exposing its bytes
to the quantizer. No credentials are used for this public source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
import urllib.request
from pathlib import Path
from urllib.parse import quote

REPO = "thinkingmachines/Inkling-2-Small-MXFP8"
REVISION = "14f2cb29a5d0f4c1fda8f645fa339e936c2147a2"
SHARDS = {f"model-{i:05d}-of-00048.safetensors" for i in range(1, 49)} | {"mtp.safetensors"}
MAX_HEADER_BYTES = 16 << 20
EXPECTED_PAYLOAD = 622_803_317_088
EXPECTED_TENSORS = 1694


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def url(name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("source path must be a basename")
    return f"https://huggingface.co/{REPO}/resolve/{REVISION}/{quote(name)}"


def fetch_metadata(name, size, *, opener=urllib.request.urlopen):
    with opener(url(name), timeout=60) as response:
        data = response.read(size + 1)
    if len(data) != size:
        raise ValueError(f"metadata size mismatch: {name}")
    return data


def read_range(name, start, stop, total, *, opener=urllib.request.urlopen):
    """Fail closed on an ignored/incorrect range. stop is inclusive."""
    if not 0 <= start <= stop < total:
        raise ValueError("invalid byte range")
    req = urllib.request.Request(url(name), headers={
        "Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity",
    })
    expected_len = stop - start + 1
    with opener(req, timeout=60) as response:
        if response.status != 206 or response.headers.get("Content-Range") != f"bytes {start}-{stop}/{total}":
            raise ValueError(f"source server did not honor exact range: {name}")
        data = response.read(expected_len + 1)
    if len(data) != expected_len:
        raise ValueError(f"truncated or oversized range: {name}")
    return data


def parse_header(name, raw, file_size):
    if len(raw) < 8:
        raise ValueError("missing safetensors header length")
    size, = struct.unpack("<Q", raw[:8])
    if not 2 <= size <= MAX_HEADER_BYTES or len(raw) != 8 + size or len(raw) >= file_size:
        raise ValueError(f"invalid safetensors header extent: {name}")
    def unique(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate header key: {name}")
            out[k] = v
        return out
    header = json.loads(raw[8:], object_pairs_hook=unique)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    entries = {k: v for k, v in header.items() if k != "__metadata__"}
    spans = []
    for key, spec in entries.items():
        if not isinstance(spec, dict) or set(spec) != {"dtype", "shape", "data_offsets"}:
            raise ValueError(f"invalid tensor metadata: {name}:{key}")
        shape, offsets = spec["shape"], spec["data_offsets"]
        if not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError(f"invalid tensor shape: {key}")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(n) is not int for n in offsets)
                or not 0 <= offsets[0] <= offsets[1] <= file_size-len(raw)):
            raise ValueError(f"invalid tensor offsets: {key}")
        spans.append(tuple(offsets))
    end = 0
    for start, finish in sorted(spans):
        if start != end:
            raise ValueError(f"noncontiguous tensor payload: {name}")
        end = finish
    if end != file_size - len(raw):
        raise ValueError(f"header does not account for whole shard: {name}")
    return header, len(raw)


def collect(*, opener=urllib.request.urlopen):
    api = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with opener(api, timeout=60) as response:
        meta = json.load(response)
    if meta.get("sha") != REVISION:
        raise ValueError("source revision differs")
    files = {x["rfilename"]: x for x in meta["siblings"]}
    if {p for p in files if p.endswith(".safetensors")} != SHARDS:
        raise ValueError("unexpected source shard inventory")
    metadata = {}
    for name in ("config.json", "hf_quant_config.json", "model.safetensors.index.json"):
        raw = fetch_metadata(name, files[name]["size"], opener=opener)
        metadata[name] = {"bytes": len(raw), "sha256": sha(raw), "json": json.loads(raw)}
    index = metadata["model.safetensors.index.json"]["json"]
    mapping = index["weight_map"]
    tensors, shards, payload = {}, {}, 0
    for name in sorted(SHARDS):
        info = files[name]
        total = info["size"]
        lfs = info["lfs"]
        digest = lfs["sha256"]
        if lfs["size"] != total or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"invalid LFS identity: {name}")
        prefix = read_range(name, 0, 7, total, opener=opener)
        length, = struct.unpack("<Q", prefix)
        if not 2 <= length <= MAX_HEADER_BYTES or 8 + length >= total:
            raise ValueError(f"invalid header length: {name}")
        raw = prefix + read_range(name, 8, 7 + length, total, opener=opener)
        header, offset = parse_header(name, raw, total)
        payload += total - offset
        keys = set(header) - {"__metadata__"}
        if name != "mtp.safetensors" and keys != {k for k, v in mapping.items() if v == name}:
            raise ValueError(f"source index disagrees with header: {name}")
        for key in keys:
            logical = "mtp." + key if name == "mtp.safetensors" else key
            if logical in tensors:
                raise ValueError(f"duplicate logical tensor: {logical}")
            tensors[logical] = {"shard": name, "source_name": key, **header[key]}
        shards[name] = {"bytes": total, "sha256": digest, "header_sha256": sha(raw),
                        "data_offset": offset}
    if len(tensors) != EXPECTED_TENSORS or payload != EXPECTED_PAYLOAD:
        raise ValueError("source inventory differs from the reviewed architecture")
    if sum(v["bytes"] - v["data_offset"] for n, v in shards.items() if n != "mtp.safetensors") != index["metadata"]["total_size"]:
        raise ValueError("source index payload differs")
    return {"schema": "inkling2-colab-source-v1", "repo": REPO, "revision": REVISION,
            "metadata": metadata, "shards": shards, "tensors": tensors,
            "payload_bytes": payload}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = collect()
    data = canonical(result) + b"\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        stream.write(data)
    print(f"{len(result['shards'])} shards, {len(result['tensors'])} tensors, "
          f"{result['payload_bytes']} payload bytes, manifest sha256 {sha(data)}")


if __name__ == "__main__":
    main()
