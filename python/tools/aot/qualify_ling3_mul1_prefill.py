"""Offline SM120 Ling routed prefill pairs for #912. No release or class-bank registration.

Run inside the coordinator development image with CUDA_VISIBLE_DEVICES="".
Each --world exports both layer classes. The resident checkpoint has only K4
experts. K5 is the empty second tier of Ling's existing mixed decoder ABI.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from ling3_decode_package import CLASSES, FORMATS, LingDecodeIdentity, candidate_root


def profile(world: int, activation_class: str) -> dict:
    if type(world) is not int or world not in (1, 2):
        raise ValueError("Ling SM120 qualification requires TP1 or TP2")
    # Use the same packed BF16, class-specific clamp and prefill tile as the
    # wide Spark bank for this width. The export target is separately SM120.
    return LingDecodeIdentity(FORMATS[0], "spark", world, 1280 // world,
                              activation_class, prefill=True).exl3_options()


def validate_pair(root: Path, world: int, activation_class: str, revision: str) -> None:
    opts = profile(world, activation_class)
    expected = dict(schema="cuteafd.v41-exl3-aot.v1", sparkinfer_revision=revision,
                    compute=[12, 0], hidden=opts["hidden"], intermediate=opts["intermediate"],
                    experts=opts["experts"], top_k=opts["topk"], bits=list(opts["bits"]),
                    codebook="mul1", capacity=opts["capacity"], decode_capacity=False,
                    output_dtype="bf16", swiglu_limit=opts["swiglu_limit"], tile=list(opts["tile"]),
                    route_block=opts["route_block"], warp_specialized=True, ws_dynamic_tiles=True,
                    direct=False, requires_route_preparation=True, native_execution_verified=False)
    for precision in ("a16", "a8"):
        meta = json.loads((root / precision / "v41_exl3.json").read_text())
        for field, value in expected.items():
            if field not in meta or type(meta[field]) is not type(value) or meta[field] != value:
                raise ValueError(f"Ling {precision} prefill mismatch in {field}")
        if (meta.get("activation", "silu") != opts["activation"]
                or meta.get("activations", "a16") != precision
                or (meta.get("a8_form") != "fc2_rows" if precision == "a8" else "a8_form" in meta)
                or meta.get("fc2_dtype", "fp16") != "fp16"
                or meta.get("buffers", {}).get("fc2", {}).get("dtype") != "torch.float16"
                or any(k in meta for k in ("ling_class", "descriptor_rows", "row_addresses",
                                           "input_format", "decode_schedule", "token_major_rotation",
                                           "fitq_ws_a8", "fitq_ws_a16_fused_sum"))):
            raise ValueError(f"Ling {precision} prefill requires the packed BF16 input and class activation")
        objects = meta.get("objects", [])
        if ([obj["label"] for obj in objects] != ["v41_exl3_core", "v41_exl3_sum"]
                or "output_ptr" not in objects[1]["pointer_slots"]
                or {"output_ptr", "down_svh_ptr", "accum_shift"}.intersection(
                    objects[0]["pointer_slots"] + objects[0]["scalar_slots"])):
            raise ValueError(f"Ling {precision} prefill requires a separate FC2 sum")


def check_policy(opts: dict) -> None:
    from b12x.moe._shared.kernels.w4a16.k4_mul1_policy import resolve_k4_mul1_ws_policy

    policy = resolve_k4_mul1_ws_policy(
        hidden_size=opts["hidden"], intermediate_size=opts["intermediate"], top_k=opts["topk"],
        tier0_bits=opts["bits"][0], tier1_bits=opts["bits"][1], codebook=opts["codebook"],
        activation=opts["activation"], has_swiglu_limit=opts["swiglu_limit"] is not None,
        compact_weights=False, row_addresses=False, ws_wire=False, activations="a8",
        capacity=opts["capacity"], block=opts["route_block"], capability=(12, 0))
    if policy.profile_id != "ling3_mul1_a8_sm120":
        raise ValueError("pinned kernel has no matching Ling SM120 MUL1 A8 policy")


def export_pairs(output: Path, world: int) -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("hide CUDA devices for offline qualification")
    output = candidate_root(output)
    if output.exists():
        raise FileExistsError(output)
    from export_b12x_exl3_aot import export
    import _pinned_sparkinfer
    from b12x._lib.aot_target import describe_target
    describe_target((12, 0), preserve_existing=False)
    import torch

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        for cls in CLASSES:
            opts = profile(world, cls)
            check_policy(opts)
            root = stage / f"tp{world}-{cls}"
            for precision in ("a16", "a8"):
                export(root / precision, **opts, activations=precision)
            validate_pair(root, world, cls, _pinned_sparkinfer.REVISION)
        if torch.cuda.is_initialized():
            raise RuntimeError("offline Ling prefill export initialized CUDA")
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--world", type=int, choices=(1, 2), required=True)
    args = parser.parse_args()
    export_pairs(args.output, args.world)
