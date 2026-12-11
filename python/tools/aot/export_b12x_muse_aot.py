#!/usr/bin/env python3
"""Export Muse Spark coordinator programs through the shared native dispatcher."""
from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer


EXPERT_WIDTH = 4096
WINDOW = 2048
# Ring rows beyond the window: the widest rollback step (decode/verify). The
# cache (`cache.rs` swa_ring) uses the same formula; a Rust test pins it.
SWA_RING_STEP = 64
# Per-row split-K policy for Muse decode attention (SWA window=2048 clamps
# compiled max_splits to ceil(2048 / 1024) = 2 inside compile_attention_aot).
# Restricted to the hardware-qualified KV formats (bf16, i8); fp8, i4, and
# i8:i4 remain single-split until qualified independently.
DECODE_MAX_SPLITS = 32
DECODE_SPLIT_CHUNK = 1024
DECODE_SPLIT_KV_FORMATS = ("bf16", "i8")
# Opt-in BMS page values of the full layers (`GQA_KV_CACHE=i4m`, `i8:i4m`).
BMS_KV_FORMATS = ("i4m", "i8:i4m")


def _decode_split_params(route: str, kv_cache: str = "bf16") -> dict[str, int]:
    if route == "decode" and kv_cache in DECODE_SPLIT_KV_FORMATS:
        return {"max_splits": DECODE_MAX_SPLITS, "split_chunk": DECODE_SPLIT_CHUNK}
    return {}


def compile_expert_input_quant_aot(*, live_rows: bool = False):
    """Expert-width BF16 rows -> the shared FP8 K32 Spark wire (E 4096, row 4224 bytes).

    ``live_rows`` appends the trailing ``live_rows_ptr`` operand of the zero-waste
    decode twin (#649); the exact program is unchanged."""
    from b12x.integration.cuteafd._common import AotProgram, Operand, Scalar
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x._lib.quant.mxfp8_rows import compile_mxfp8_rows_quant_aot
    import torch

    h = EXPERT_WIDTH
    compiled = compile_mxfp8_rows_quant_aot(size_k=h, expected_m=80, amax_floor=1e-4, wire_rows=True,
                                            live_rows=live_rows)
    operands = with_live_rows((Operand("source_ptr", torch.bfloat16, f"[rows,{h}]"),
                Operand("values_ptr", torch.uint32, f"[rows,{(h + h // 32) // 4}] (u8 [rows,{h + h // 32}])", "out"),
                Operand("scale_rows_ptr", torch.uint8, "values_ptr + H", "out"),
                Operand("scale_mma_ptr", torch.uint8, "unused", "in")), live_rows)
    return AotProgram(
        name="muse_expert_input_quant", compiled=compiled, operands=operands,
        scalars=(Scalar("m"), Scalar("grid_x")),
        geometry={"hidden": h, "row_bytes": h + h // 32, "expected_m": 80, "amax_floor": 1e-4,
                  "exact_row_cap": 2**31 - 1, **({"live_rows": True} if live_rows else {})},
        doc=compile_expert_input_quant_aot.__doc__,
    )


def builders(heads=128, group="pointwise", max_rows=4096):
    if heads not in (64, 128) or not 1 <= max_rows <= 4096:
        raise ValueError("Muse requires heads64/128 and max_rows in 1..4096")
    from b12x.integration.cuteafd import muse as m
    if group == "pointwise":
        from b12x.integration.cuteafd.rope import compile_rope_tables_aot
        result = {op: partial(m.compile_norm_aot, op=op) for op in m.NORMS}
        result["rope_s64_plain"] = partial(compile_rope_tables_aot, rotary_span=64, llama3=False)
        result.update(residual_gate=m.compile_residual_gate_aot,
                      route_select=m.compile_route_select_aot,
                      softcap=m.compile_softcap_aot,
                      qk_norm_rope_swa=partial(m.compile_qk_norm_rope_aot, heads=heads, kind="swa"),
                      qk_norm_nope_full=partial(m.compile_qk_norm_rope_aot, heads=heads, kind="full"),
                      attention_output=partial(m.compile_attention_output_aot, heads=heads),
                      expert_input_quant=compile_expert_input_quant_aot)
        result.update({name + "_kv_fp8": partial(m.compile_qk_norm_rope_aot,
            heads=heads, kind=kind, kv_cache="fp8") for name, kind in
            (("qk_norm_rope_swa", "swa"), ("qk_norm_nope_full", "full"))})
        return result
    if group == "tp-combine":
        from b12x.integration.cuteafd.muse_tp import compile_tp_combine_aot
        return {f"tp_combine_{format}": partial(compile_tp_combine_aot, format=format)
                for format in ("bf16", "nvfp4", "fp8")}
    if group == "projections":
        from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot
        return {"router": m.compile_router_aot,
                "gate_proj": partial(compile_bf16_projection_aot,
                                     width=8192, outputs=heads * 64)}
    if group == "attention":
        from b12x.integration.cuteafd import _muse_attention as a
        ring_rows = ((WINDOW + SWA_RING_STEP + 64 - 1) // 64) * 64
        result = {f"attention_{kind}_{route}": partial(a.compile_attention_aot,
                      heads=heads, kind=kind, route=route, max_rows=max_rows, ring_rows=ring_rows,
                      **_decode_split_params(route, "bf16"))
                  for kind in ("full", "swa") for route in ("prefill", "decode")}
        result["swa_commit"] = partial(a.compile_swa_commit_aot, heads=heads,
                                      max_rows=max_rows, ring_rows=ring_rows)
        result.update({f"attention_{kind}_{route}_kv_fp8": partial(a.compile_attention_aot,
            heads=heads, kind=kind, route=route, max_rows=max_rows, ring_rows=ring_rows, kv_cache="fp8",
            **_decode_split_params(route, "fp8"))
            for kind in ("full", "swa") for route in ("prefill", "decode")})
        result["swa_commit_kv_fp8"] = partial(a.compile_swa_commit_aot, heads=heads,
            max_rows=max_rows, ring_rows=ring_rows, kv_cache="fp8")
        return result
    raise ValueError(f"unknown Muse export group: {group}")


def k3_kv_programs(heads, max_rows):
    """Additional K3 cache writers/readers/commit; keep existing FP8/BF16 stems."""
    from b12x.integration.cuteafd import muse as m, _muse_attention as a
    ring_rows = ((WINDOW + SWA_RING_STEP + 64 - 1) // 64) * 64
    out = []
    for kind, choices in (("full", ("i8", "i8:i4", "i4")), ("swa", ("i8",))):
        for kv in choices:
            suffix = "_kv_" + kv.replace(":", "_")
            producer = "qk_norm_nope_full" if kind == "full" else "qk_norm_rope_swa"
            name = producer + suffix
            out.append((name, name, {"max_rows": max_rows, "kv_cache": kv},
                        partial(m.compile_qk_norm_rope_aot, heads=heads, kind=kind, kv_cache=kv)))
            for route in ("prefill", "decode"):
                name = f"attention_{kind}_{route}{suffix}"
                split_params = _decode_split_params(route, kv)
                out.append((name, name, {"max_rows": max_rows, "kv_cache": kv, **split_params},
                    partial(a.compile_attention_aot, heads=heads, kind=kind, route=route,
                            max_rows=max_rows, ring_rows=ring_rows, kv_cache=kv, **split_params)))
    out.append(("swa_commit_kv_i8", "swa_commit_kv_i8", {"max_rows": max_rows, "kv_cache": "i8"},
                partial(a.compile_swa_commit_aot, heads=heads, max_rows=max_rows, ring_rows=ring_rows, kv_cache="i8")))
    return out + bms_kv_programs(heads, max_rows)


def bms_kv_programs(heads, max_rows):
    """Opt-in BMS full-layer pages (RFC #402): per value, the writer and both readers under the
    value's suffix, then the staging seal and the launch-row seal. Sliding rings never take BMS,
    and the RHT-128 values do not apply to 64-dim heads. Single-split decode, like every
    unqualified integer format. A pin without the Muse BMS kernels exports none of them; on a pin
    that has them a partial set is an export error, not a silent fallback."""
    from b12x.integration.cuteafd import muse as m, _muse_attention as a
    if not hasattr(m, "muse_bms_seal_programs"):
        return []
    prefix = "muse" if heads == 128 else "muse2"
    ring_rows = ((WINDOW + SWA_RING_STEP + 64 - 1) // 64) * 64
    seals = m.muse_bms_seal_programs(heads=heads)
    out = []
    for kv in BMS_KV_FORMATS:
        suffix = "_kv_" + kv.replace(":", "_")
        name = "qk_norm_nope_full" + suffix
        out.append((name, name, {"max_rows": max_rows, "kv_cache": kv},
                    partial(m.compile_qk_norm_rope_aot, heads=heads, kind="full", kv_cache=kv)))
        for route in ("prefill", "decode"):
            name = f"attention_full_{route}{suffix}"
            out.append((name, name, {"max_rows": max_rows, "kv_cache": kv},
                        partial(a.compile_attention_aot, heads=heads, kind="full", route=route,
                                max_rows=max_rows, ring_rows=ring_rows, kv_cache=kv)))
        for stem in ("bms_seal", "bms_seal_from"):
            name = stem + suffix
            out.append((name, name, {"kv_cache": kv}, seals[f"{prefix}_{name}"]))
    return out


def programs(heads=128, max_rows=4096, *, p3c_k3_kv=False):
    groups = ("pointwise", "projections", "attention")
    if heads == 128:
        groups += ("tp-combine",)
    out = [(name, name,
            {"max_rows": max_rows,
             **(_decode_split_params("decode", "bf16")
                if name in ("attention_full_decode", "attention_swa_decode") else {})},
            build)
            for group in groups
            for name, build in builders(heads, group, max_rows).items()]
    return out + k3_kv_programs(heads, max_rows) if p3c_k3_kv else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--heads", type=int, choices=(64, 128), default=128)
    parser.add_argument("--group", choices=("pointwise", "projections", "attention", "tp-combine"), default="pointwise")
    parser.add_argument("--p3c-k3-kv", action="store_true")
    args = parser.parse_args()
    from export_b12x_dsv4_aot import main as export, require_p3c_k3_kv
    if args.p3c_k3_kv:
        require_p3c_k3_kv()
    heads = 128 if args.group == "tp-combine" else args.heads
    names = list(builders(heads, args.group))
    if args.p3c_k3_kv:
        names += [name for name, *_ in k3_kv_programs(heads, 4096)
                  if args.group == ("pointwise" if name.startswith("qk_norm") else "attention")]
    sys.argv = [sys.argv[0], "--geometry", "muse" if heads == 128 else "muse2",
                "--only", ",".join(names), "--output-dir", str(args.output_dir)]
    if args.p3c_k3_kv:
        sys.argv.append("--p3c-k3-kv")
    export()


if __name__ == "__main__":
    main()
