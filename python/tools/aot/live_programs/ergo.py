"""Zero-waste ``*_live`` decode programs for Ergo (#300 W2).

The twins of the SM120 coordinator programs an Ergo bucketed decode/verify
section launches (``cuteafd-daemon`` ``families/ergo/live_rows.rs``), already in
the worklist from ``export_b12x_ergo_aot``:

- ``ergo_attention_{qkv_post,gqa,swa_commit,norm,residual_gate,expert_input_quant}``;
- ``ergo_tp_combine_{bf16,fp8,nvfp4,i8}`` (the local TP2 combine);
- ``ergo_mxfp4[_a8]_bf16_w{W}_partials_{bf16,fp8}`` (RTX-onboarded MXFP4 experts, A4 and A8);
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
from live_programs._shared import compile_ergo_static_bf16_projection_live, compile_ergo_wire_quantizer_live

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


def _static_core_suffixes() -> dict[str, tuple[int, int, str]]:
    from export_b12x_ergo_aot import core_projections
    shapes = core_projections(1) | core_projections(2)
    return {f"k{k}_n{n}" + ("_f32" if output == "f32" else "") + "_static": (k, n, output)
            for k, n, output in shapes if n != VOCAB}


def _twin_factory(family: str, op: str, factory):
    if (family, op) == ("ergo_attention", "expert_input_quant"):
        return compile_ergo_wire_quantizer_live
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
            build = partial(compile_ergo_static_bf16_projection_live, *static[suffix])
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
