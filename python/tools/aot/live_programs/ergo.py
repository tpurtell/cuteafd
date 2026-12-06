"""Zero-waste ``*_live`` decode programs for Ergo (#300 W2).

The twins of the SM120 coordinator programs an Ergo bucketed decode/verify
section launches (``cuteafd-daemon`` ``families/ergo/live_rows.rs``), already in
the worklist from ``export_b12x_ergo_aot``:

- ``ergo_attention_{qkv_post,gqa,swa_commit,norm,residual_gate,expert_input_quant}``;
- ``ergo_tp_combine_{bf16,fp8,nvfp4}`` (the local TP2 combine);
- ``ergo_mxfp4_bf16_w{W}_partials_{fmt}`` (RTX-onboarded MXFP4 experts);
- ``ergo_exl3_grouped_{W}`` (RTX-onboarded EXL3 experts);
- ``draft_bf16_k{K}_n{N}{_f32}_static``: the static BF16 core projections,
  except the vocabulary head, which runs eagerly at exact rows outside the
  bucketed graphs (``BucketedTailCapturePolicy::ExactRowOutsideGraph``).

A twin keeps the exact program's operands plus a trailing ``live_rows_ptr``,
its scalars, capacity and geometry plus ``live_rows: true``
(``validate_live_twin`` in cuteafd-ffi). The bucket ``rows`` scalar still picks
every route; ``*live_rows_ptr`` only bounds trip counts, row skips and masked
stores, so a live row keeps the bits of an exact-row launch.

Not exported (no live route at the SparkInfer pin): the static FP8 core
(``native_attention_*_static``, fp8-compact) and the static trellis core (MC
K6/K8 views); the runtime reports them ineligible. The Spark worker programs
(SM121, ``ergo_exl3`` rank/gather/scatter/partial) run outside the graphs. The
Ergo router select, ReLU2, F32 add, F32 -> BF16 narrow and shared add are
native CUDA in ``libcuteafd_native.so`` and need no export.
"""

from __future__ import annotations

from functools import partial

from live_programs import LiveExportContext
from live_programs._shared import _bootstrap_pinned_sparkinfer

# (family, op) of every Ergo program a bucketed section launches.
LIVE_OPS = frozenset({
    ("ergo_attention", "ergo_qkv_post"),
    ("ergo_attention", "ergo_gqa"),
    ("ergo_attention", "ergo_swa_commit"),
    ("ergo_attention", "ergo_norm"),
    ("ergo_attention", "ergo_residual_gate"),
    ("ergo_attention", "expert_input_quant"),
    ("ergo_tp", "ergo_tp_combine"),
    ("ergo_mxfp4", "ergo_mxfp4_partials"),
    ("ergo_exl3", "ergo_exl3_grouped"),
})
VOCAB = 262144


def compile_wire_quantizer_live():
    _bootstrap_pinned_sparkinfer()
    from dataclasses import replace
    from b12x.integration.cuteafd import MIMO_V2_FLASH
    from b12x.integration.cuteafd.mimo_ffn import compile_mimo_expert_input_quant_aot
    return compile_mimo_expert_input_quant_aot(replace(MIMO_V2_FLASH, hidden=8192), live_rows=True)


def compile_static_bf16_projection_live(k: int, n: int, output: str):
    """``draft_bf16_k{K}_n{N}{_f32}_static_live``: the static schedule (no decode
    tiles, the single K16 prefill kernel) with a trailing ``live_rows_ptr``; key
    and geometry are the exact ``_static`` program's plus the live marker."""
    _bootstrap_pinned_sparkinfer()
    import cutlass
    import torch
    from b12x.gemm.bf16_gemv._skinny import TmaBf16Projection
    from b12x.integration.cuteafd._common import Operand, Scalar, compile_program
    from b12x.integration.cuteafd._live_rows import with_live_rows
    from b12x.integration.cuteafd.native_projection import _Bf16LaunchLive

    if output not in ("bf16", "f32"):
        raise ValueError("projection output is bf16 or f32")
    dtype = torch.bfloat16 if output == "bf16" else torch.float32
    tiles = ()
    projection = TmaBf16Projection(n, k, out_dtype=cutlass.BFloat16 if output == "bf16" else cutlass.Float32,
                                   tiles_by_rows=tiles)
    launch = _Bf16LaunchLive(projection)
    key = (output, launch.key()) if output != "bf16" else launch.key()
    return compile_program(launch, name="draft_bf16_projection", operands=with_live_rows((
        Operand("x", torch.bfloat16, f"[rows,{k}]"),
        Operand("w", torch.bfloat16, f"[{n},{k}]"),
        Operand("out", dtype, f"[rows,{n}]", "out")), True),
        scalars=(Scalar("rows"),), key=key + ("live_rows",), geometry=dict(
            width=k, outputs=n, output_dtype=str(dtype), reduction="ordered_k16",
            tiles_by_rows=tiles, live_rows=True))


def _static_core_suffixes() -> dict[str, tuple[int, int, str]]:
    from export_b12x_ergo_aot import core_projections
    shapes = core_projections(1) | core_projections(2)
    return {f"k{k}_n{n}" + ("_f32" if output == "f32" else "") + "_static": (k, n, output)
            for k, n, output in shapes if n != VOCAB}


def _twin_factory(family: str, op: str, factory):
    if (family, op) == ("ergo_attention", "expert_input_quant"):
        return compile_wire_quantizer_live
    if isinstance(factory, partial):
        if "live_rows" in factory.keywords:
            raise ValueError(f"{family} {op}: exact factory already sets live_rows")
        return partial(factory.func, *factory.args, **factory.keywords, live_rows=True)
    return partial(factory, live_rows=True)


def ergo_live_twins(work) -> list:
    """Live twins of the worklist's Ergo coordinator entries, in worklist order, deduplicated."""
    work = list(work)
    existing = {(family, suffix) for family, suffix, *_ in work}
    static = _static_core_suffixes()
    out = []
    for family, suffix, op, params, factory in work:
        if params.get("live_rows") or suffix.endswith("_live"):
            continue
        if family == "draft_bf16" and op == "bf16_projection" and suffix in static:
            build = partial(compile_static_bf16_projection_live, *static[suffix])
        elif (family, op) in LIVE_OPS:
            if op == "ergo_mxfp4_partials" and params.get("input_format") != "bf16":
                continue  # the FP8-input Spark worker programs run outside the graphs
            build = _twin_factory(family, op, factory)
        else:
            continue
        twin = (family, f"{suffix}_live")
        if twin in existing:
            continue
        existing.add(twin)
        out.append((family, twin[1], op, {**params, "live_rows": True}, build))
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append Ergo ``*_live`` twins when an SM120 export carries the Ergo coordinator programs."""
    if "ergo_attention" not in ctx.geometries or ctx.props.minor != 0:
        return
    work += ergo_live_twins(work)
