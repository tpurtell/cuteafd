"""Ergo attention, residual and routed TP expert programs for the union AOT exporter."""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer

FORMATS = ("bf16", "nvfp4", "fp8", "i8")
# Ergo normalizes each expert after the reply, so its NVFP4 reply is SparkInfer's row-scaled
# record. The tiled MXFP4 epilogue cannot write it (no row maximum): MXFP4 experts reply in
# BF16, FP8 or i8. Only the Spark (SM121) worker replies in i8; RTX onboarding binds BF16.
RECORDS = {"bf16": "bf16", "nvfp4": "nvfp4r", "fp8": "fp8", "i8": "i8"}
MXFP4_FORMATS = {120: ("bf16", "fp8"), 121: ("bf16", "fp8", "i8")}
FAMILIES = ("ergo_attention", "ergo_exl3", "ergo_mxfp4", "ergo_tp")
HEAD_MAX_ROWS = 128


def core_projections(ranks):
    """Official BF16 core (K,N,output); input-sharded products keep F32 until TP2 reduction."""
    if ranks not in (1, 2):
        raise ValueError("Ergo core supports RTX TP1 or TP2")
    h = 8192
    output = "bf16" if ranks == 1 else "f32"
    return {(h, 10240 // ranks, "bf16"), (h // ranks, h, output),
            (h, 32768 // ranks, "bf16"), (32768 // ranks, h, output),
            (h, h // ranks, "bf16"), (h, 256, "f32"), (h, 262144, "f32")}


def append_core_projections(work, factory, max_rows):
    for k, n, output in sorted(core_projections(1) | core_projections(2)):
        rows = HEAD_MAX_ROWS if n == 262144 else max_rows
        suffix = f"k{k}_n{n}" + ("_f32" if output == "f32" else "") + "_static"
        work.append(("draft_bf16", suffix, "bf16_projection", {"max_rows": rows},
                     partial(factory, k, n, output, static=True)))


def fp8_core_projections():
    # Router remains BF16 in every view. The whole vocabulary head keeps its
    # m64 static export for DECODE_ROWS<=64 and adds m128 for DECODE_ROWS<=128,
    # independent of prefill geometry.
    for k, n, output in sorted(core_projections(1) | core_projections(2)):
        if n != 256:
            for rows in ((64, HEAD_MAX_ROWS) if n == 262144 else (64, 4096)):
                yield k, n, output, rows


def append_fp8_core_projections(work, factory):
    for k, n, output, rows in fp8_core_projections():
        suffix = f"n{n}_k{k}_m{rows}" + ("_f32" if output == "f32" else "") + "_static"
        work.append(("native_attention", suffix, "attention_projection", {"max_rows": rows},
                     partial(factory, n, k, rows, output, static=True)))


def _attention(max_rows):
    from b12x.integration.cuteafd.ergo_attention import (
        compile_ergo_attention_aot, compile_ergo_qkv_post_aot, compile_ergo_swa_commit_aot,
    )
    from b12x.integration.cuteafd.ergo_residual import compile_ergo_norm_aot, compile_ergo_residual_gate_aot

    entries = []
    for heads in (32, 64):
        for kv_cache in ("bf16", "fp8", "i8"):
            for kind in ("full", "swa"):
                kw = dict(heads=heads, kind=kind, kv_cache=kv_cache)
                for op, factory in (("qkv_post", compile_ergo_qkv_post_aot), ("gqa", compile_ergo_attention_aot)):
                    entries.append((f"{op}_h{heads}_{kind}_{kv_cache}", f"ergo_{op}",
                                    {"max_rows": max_rows, **kw}, partial(factory, **kw)))
            kw = dict(heads=heads, kv_cache=kv_cache)
            entries.append((f"swa_commit_h{heads}_{kv_cache}", "ergo_swa_commit",
                            {"max_rows": max_rows, **kw}, partial(compile_ergo_swa_commit_aot, **kw)))
    for norm in ("pre", "post"):
        entries.append((f"norm_{norm}", "ergo_norm", {"max_rows": max_rows, "norm": norm},
                        partial(compile_ergo_norm_aot, op=norm)))
    entries.append(("residual_gate", "ergo_residual_gate", {"max_rows": max_rows}, compile_ergo_residual_gate_aot))
    return entries


def _wire_quantizer():
    # Reuse the existing MXFP8 K32 wire producer (scale_mma_ptr is unused
    # in wire_rows mode), with the checkpoint's exact hidden width.
    from dataclasses import replace
    from b12x.integration.cuteafd import MIMO_V2_FLASH
    from b12x.integration.cuteafd.mimo_ffn import compile_mimo_expert_input_quant_aot
    return compile_mimo_expert_input_quant_aot(replace(MIMO_V2_FLASH, hidden=8192))


def _exl3(max_rows):
    from b12x.integration.cuteafd.ergo_exl3_rank import (
        WIDTHS, compile_ergo_exl3_partial_aot, compile_ergo_exl3_rank_aot,
        compile_ergo_exl3_rot_partial_aot, compile_ergo_exl3_route_rows_aot,
    )

    entries = [(f"rank_{width}", "ergo_exl3_rank", {"max_rows": max_rows, "width": width},
                partial(compile_ergo_exl3_rank_aot, width=width, max_rows=max_rows)) for width in WIDTHS]
    for op, ingress in (("gather", True), ("scatter", False)):
        entries.append((op, f"ergo_exl3_{op}", {"max_rows": max_rows},
                        partial(compile_ergo_exl3_route_rows_aot, ingress=ingress, max_rows=max_rows)))
    for fmt in FORMATS:
        entries.append((f"partial_{fmt}", "ergo_exl3_partial", {"max_rows": max_rows, "format": fmt},
                        partial(compile_ergo_exl3_partial_aot, format=RECORDS[fmt])))
    for fmt in FORMATS:
        entries.append((f"rot_partial_{fmt}", "ergo_exl3_rot_partial",
                        {"max_rows": max_rows, "format": fmt, "fc2_dtype": "bf16"},
                        partial(compile_ergo_exl3_rot_partial_aot, format=RECORDS[fmt], fc2_dtype="bf16")))
    return entries


def programs(family, capability, max_rows):
    if capability not in (120, 121):
        raise ValueError(f"unsupported Ergo SM{capability}")
    if family == "ergo_attention":
        result = _attention(max_rows)
        if capability == 120:
            result.append(("expert_input_quant", "expert_input_quant", {"max_rows": max_rows}, _wire_quantizer))
            from b12x.integration.cuteafd.rope import compile_rope_tables_aot
            result.append(("rope_s128_plain", "rope_tables", {"rotary_span": 128},
                           partial(compile_rope_tables_aot, rotary_span=128, llama3=False)))
        return result
    if family == "ergo_exl3":
        entries = _exl3(max_rows)
        if capability == 120:
            from b12x.integration.cuteafd.ergo_exl3_grouped import LOCAL_WIDTHS, compile_ergo_exl3_grouped_aot
            entries.extend((f"grouped_{width}", "ergo_exl3_grouped",
                            {"max_rows": max_rows, "width": width},
                            partial(compile_ergo_exl3_grouped_aot, width=width, max_rows=max_rows))
                           for width in LOCAL_WIDTHS)
        return entries
    if family == "ergo_tp" and capability == 120:
        from b12x.integration.cuteafd.ergo_tp import compile_ergo_tp_combine_aot

        return [(f"combine_{format}", "ergo_tp_combine", {"max_rows": max_rows, "format": format},
                 partial(compile_ergo_tp_combine_aot, format=RECORDS[format])) for format in FORMATS]
    if family != "ergo_mxfp4":
        raise ValueError(f"unsupported Ergo AOT family {family} on SM{capability}")

    from b12x.integration.cuteafd.ergo_mxfp4 import compile_ergo_mxfp4_partials_aot
    from b12x.integration.cuteafd.ergo_mxfp4_a8 import compile_ergo_mxfp4_a8_partials_aot
    from package_fp8_moe_aot import exact_widths

    # RTX contiguous/TP2 onboarding receives BF16. The Spark TP4/6 worker
    # receives FP8 K32 records. Both TP6 widths have exact packed K32 rows.
    # ERGO_EXPERT_ACTIVATIONS selects the W4A4 (a4) or W4A8 (a8, ``a8_`` prefix) set.
    worlds, input_format = ((1, 2), "bf16") if capability == 120 else ((4, 6), "fp8")
    widths = sorted({w for world in worlds for w in exact_widths(4096, world, 32)})
    sets = (("", "a4", compile_ergo_mxfp4_partials_aot), ("a8_", "a8", compile_ergo_mxfp4_a8_partials_aot))
    return [(f"{prefix}{input_format}_w{width}_partials_{format}", "ergo_mxfp4_partials",
             {"max_rows": max_rows, "slice": width, "input_format": input_format, "partial_format": format,
              "activations": activations},
             partial(compile, slice_width=width, input_format=input_format, format=format, max_rows=max_rows))
            for prefix, activations, compile in sets for width in widths for format in MXFP4_FORMATS[capability]]
