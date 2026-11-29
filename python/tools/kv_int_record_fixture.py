#!/usr/bin/env python3
"""Write scripts/fixtures/kv-int-records.json from SparkInfer's K1 integer KV oracle.

The fixture pins cuteafd-core's integer KV record layouts (`kv_cache/int_format.rs`)
to the frozen K1 format: every layout's field offsets as K1's `mla_record_layout`,
`gqa_record_layout` and `gqa_plane_layout` compute them, and records packed and
unpacked by K1's bit-exact Torch oracle (`pack_*_record_torch`,
`unpack_*_record_torch`) over K1's own adversarial input groups
(`tests/attention/test_kv_int_quant.py::_make_adversarial_groups`: zeros, -0.0,
ties, FP16-subnormal spans, scale overflow, the 2^126 clamp, NaN/inf, then seeded
random groups). The Rust test decodes each record with its own offsets and must
reproduce the oracle's BF16 values bit for bit.

CPU only. K1 is not in the SparkInfer pin yet, so stage its tree where the dev
container can read it, then run the generator inside the container:

    git -C <sparkinfer-glmrt checkout> archive <sha> b12x tests/__init__.py \\
        tests/conftest.py tests/_reference tests/attention/__init__.py \\
        tests/attention/test_kv_int_quant.py | tar -x -C <tree under peerswarm.state/work>
    scripts/build/cuteafd-dev.sh cpu -- python3 \\
        /workspace/cuteafd/python/tools/kv_int_record_fixture.py \\
        --b12x-root <tree> --sparkinfer-commit <sha> \\
        --out /workspace/cuteafd/scripts/fixtures/kv-int-records.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

GQA_HEAD_DIMS = ((64, 64), (128, 128), (192, 192), (256, 256), (192, 128))
GQA_KV_FORMATS = (("i8", "i8"), ("i8", "i4"), ("i4", "i4"))
PLANE_FORMATS = ("i8", "i4")
MLA_FORMATS = (("i8", "bf16"), ("i8", "i8"), ("i4", "bf16"), ("i4", "i8"), ("i8", None), ("i4", None))
# Layout grids: shipping widths plus non-512 latents whose RoPE pair needs an alignment gap.
MLA_LATENTS = (64, 128, 192, 256, 320, 448, 512)
GQA_LAYOUT_HEADS = (1, 2, 4, 8, 16)
# Record sets: every MLA layout at the shipping 512 latent, plus a 192 latent whose 3 scales
# leave a zero gap before the 8 B aligned RoPE pair (i4:i8 also has an odd zero-point count).
MLA_RECORD_SETS = tuple((c, r, 512) for c, r in MLA_FORMATS) + (("i8", "i8", 192), ("i4", "i8", 192))
RECORD_TOKENS = 2
RECORD_HEADS = 2
# K1 groups the RoPE key's two tokens take: constant -7.25 (an all-offset pair at scale 0)
# and the all-positive 10..12 ramp (a raw min offset and a non-zero scale), so its codes,
# scale and offset are all non-zero.
ROPE_GROUPS = (3, 11)
# Sets of only four groups per head-dim slice (D = 64) start past K1's two zero groups, so
# they hold the non-zero constants and the ties ramp.
SMALL_SET_FIRST_GROUP = 2


def load(root: Path):
    sys.path.insert(0, str(root))
    import b12x.attention._shared.kv_int_quant as kvq

    if not Path(kvq.__file__).resolve().is_relative_to(root.resolve()):
        raise SystemExit(f"kv_int_quant resolved outside {root}: {kvq.__file__}")
    test_path = root / "tests/attention/test_kv_int_quant.py"
    spec = importlib.util.spec_from_file_location("k1_kv_int_quant_tests", test_path)
    tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tests)
    return kvq, tests._make_adversarial_groups, test_path


def raw(tensor) -> bytes:
    import torch

    return tensor.contiguous().view(torch.uint8).flatten().numpy().tobytes()


def hexbytes(tensor) -> str:
    return raw(tensor).hex()


def digest(tensor) -> str:
    """SHA-256 of a decoded tensor's little-endian BF16 bytes."""
    return hashlib.sha256(raw(tensor)).hexdigest()


def mla_layout_row(lay) -> dict:
    return {
        "content": lay.content_fmt, "rope": lay.rope_fmt, "latent_dim": lay.latent_dim,
        "rope_dim": lay.rope_dim,
        "latent_payload": [lay.latent_payload_offset, lay.latent_payload_bytes],
        "rope_payload": [lay.rope_payload_offset, lay.rope_payload_bytes],
        "latent_scales": [lay.latent_scales_offset, lay.latent_scales_bytes],
        "rope_meta": [lay.rope_meta_offset, lay.rope_meta_bytes],
        "latent_zps": [lay.latent_zps_offset, lay.latent_zps_bytes],
        "unaligned_bytes": lay.unaligned_bytes, "record_bytes": lay.record_bytes,
    }


def gqa_section(lay, side: str) -> dict:
    get = lambda name: getattr(lay, f"{side}_{name}")  # noqa: E731
    return {
        "fmt": get("fmt"), "dim": get("dim"), "groups_per_head": get("groups_per_head"),
        "head_payload_bytes": get("head_payload_bytes"), "zp_bytes_per_head": get("zp_bytes_per_head"),
        "payload": [get("payload_offset"), get("payload_bytes")],
        "scales": [get("scales_offset"), get("scales_bytes")],
        "zps": [get("zps_offset"), get("zps_bytes")],
    }


def gqa_layout_row(lay) -> dict:
    return {"kv_heads": lay.kv_heads, "k": gqa_section(lay, "k"), "v": gqa_section(lay, "v"),
            "unaligned_bytes": lay.unaligned_bytes, "record_bytes": lay.record_bytes}


def plane_layout_row(lay) -> dict:
    return {
        "kv_heads": lay.kv_heads, "fmt": lay.fmt, "dim": lay.head_dim,
        "groups_per_head": lay.groups_per_head, "head_payload_bytes": lay.head_payload_bytes,
        "zp_bytes_per_head": lay.zp_bytes_per_head,
        "payload": [lay.payload_offset, lay.payload_bytes],
        "scales": [lay.scales_offset, lay.scales_bytes],
        "zps": [lay.zps_offset, lay.zps_bytes],
        "unaligned_bytes": lay.unaligned_bytes, "record_bytes": lay.record_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--b12x-root", type=Path, required=True)
    parser.add_argument("--sparkinfer-commit", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    kvq, adversarial, test_path = load(args.b12x_root)
    import torch

    cpu = torch.device("cpu")
    table = adversarial(cpu, 256)
    groups = iter(())
    assert len(ROPE_GROUPS) == RECORD_TOKENS

    def restart(first: int = 0) -> None:
        """Each record set starts again at K1's edge-case group `first`."""
        nonlocal groups
        groups = iter(table[first:])

    def draw(*shape: int):
        """The next adversarial 64-value BF16 groups, shaped [..., dims]."""
        count = 1
        for dim in shape:
            count *= dim
        rows = torch.stack([next(groups) for _ in range(count // 64)])
        return rows.reshape(*shape)

    out: dict = {
        "generator": "python/tools/kv_int_record_fixture.py",
        "command": ("scripts/build/cuteafd-dev.sh cpu -- python3 /workspace/cuteafd/python/tools/kv_int_record_fixture.py "
                    f"--b12x-root <b12x tree at {args.sparkinfer_commit}> --sparkinfer-commit {args.sparkinfer_commit} "
                    "--out /workspace/cuteafd/scripts/fixtures/kv-int-records.json"),
        "sparkinfer_commit": args.sparkinfer_commit,
        "kv_int_quant_sha256": hashlib.sha256(Path(kvq.__file__).read_bytes()).hexdigest(),
        "inputs_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "torch": torch.__version__,
        "layout_version": kvq.KV_INT_LAYOUT_VERSION,
    }

    out["mla_layouts"] = [
        mla_layout_row(kvq.mla_record_layout(c, r, latent_dim=latent, rope_dim=64 if r else 0))
        for latent in MLA_LATENTS for c, r in MLA_FORMATS
    ]
    out["gqa_row_layouts"] = [
        gqa_layout_row(kvq.gqa_record_layout(heads, k_dim, v_dim, k_fmt, v_fmt))
        for heads in GQA_LAYOUT_HEADS for k_dim, v_dim in GQA_HEAD_DIMS for k_fmt, v_fmt in GQA_KV_FORMATS
    ]
    out["gqa_plane_layouts"] = []
    for heads in GQA_LAYOUT_HEADS:
        for dim in (64, 128, 192, 256):
            for fmt in PLANE_FORMATS:
                plane = kvq.gqa_plane_layout(heads, dim, fmt)
                # A plane is the K half of a record with no V: the oracle packs planes that way.
                lone = kvq.gqa_record_layout(heads, dim, 0, fmt)
                assert (plane.payload_offset, plane.scales_offset, plane.zps_offset, plane.record_bytes) == (
                    lone.k_payload_offset, lone.k_scales_offset, lone.k_zps_offset, lone.record_bytes)
                out["gqa_plane_layouts"].append(plane_layout_row(plane))

    out["mla_records"] = []
    for c, r, latent_dim in MLA_RECORD_SETS:
        lay = kvq.mla_record_layout(c, r, latent_dim=latent_dim, rope_dim=64 if r else 0)
        restart()
        latent = draw(RECORD_TOKENS, latent_dim)
        rope = table[list(ROPE_GROUPS)] if r else None
        records = kvq.pack_mla_record_torch(latent, rope, lay)
        lat_hat, rope_hat = kvq.unpack_mla_record_torch(records, lay)
        out["mla_records"].append({
            "content": c, "rope": r, "latent_dim": latent_dim, "tokens": RECORD_TOKENS,
            "records": hexbytes(records), "latent_sha256": digest(lat_hat),
            "rope_sha256": digest(rope_hat) if rope_hat is not None else None,
        })

    out["gqa_row_records"] = []
    for k_dim, v_dim in GQA_HEAD_DIMS:
        for k_fmt, v_fmt in GQA_KV_FORMATS:
            lay = kvq.gqa_record_layout(RECORD_HEADS, k_dim, v_dim, k_fmt, v_fmt)
            restart(SMALL_SET_FIRST_GROUP if k_dim == 64 else 0)
            k = draw(RECORD_TOKENS, RECORD_HEADS, k_dim)
            v = draw(RECORD_TOKENS, RECORD_HEADS, v_dim)
            records = kvq.pack_gqa_record_torch(k, v, lay)
            k_hat, v_hat = kvq.unpack_gqa_record_torch(records, lay)
            out["gqa_row_records"].append({
                "k_fmt": k_fmt, "v_fmt": v_fmt, "kv_heads": RECORD_HEADS, "k_dim": k_dim, "v_dim": v_dim,
                "tokens": RECORD_TOKENS, "records": hexbytes(records), "k_sha256": digest(k_hat), "v_sha256": digest(v_hat),
            })

    out["gqa_plane_records"] = []
    for dim in (64, 128, 192, 256):
        for fmt in PLANE_FORMATS:
            lay = kvq.gqa_record_layout(RECORD_HEADS, dim, 0, fmt)
            restart(SMALL_SET_FIRST_GROUP if dim == 64 else 0)
            x = draw(RECORD_TOKENS, RECORD_HEADS, dim)
            records = kvq.pack_gqa_record_torch(x, None, lay)
            x_hat, _ = kvq.unpack_gqa_record_torch(records, lay)
            out["gqa_plane_records"].append({
                "fmt": fmt, "kv_heads": RECORD_HEADS, "dim": dim, "tokens": RECORD_TOKENS,
                "records": hexbytes(records), "values_sha256": digest(x_hat),
            })

    # One list entry per line keeps the fixture reviewable as a diff.
    lines = []
    for key, value in out.items():
        if isinstance(value, list):
            items = ",\n  ".join(json.dumps(item, separators=(",", ":")) for item in value)
            lines.append(f" {json.dumps(key)}: [\n  {items}\n ]")
        else:
            lines.append(f" {json.dumps(key)}: {json.dumps(value)}")
    args.out.write_text("{\n" + ",\n".join(lines) + "\n}\n")


if __name__ == "__main__":
    main()
