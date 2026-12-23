"""Zero-waste ``*_live`` decode/verify AOT program definitions for Mistral 5 NemoChonk (#972).

Twins every SM120 coordinator program a bucketed NemoChonk decode/verify graph
launches, already in the worklist from ``export_b12x_nemochonk_aot``:

Capacity-bound live twins (compiler binds ``max_rows`` and emits ``geometry["max_rows"]``):
- Decode-bucketed (preserves exact decode ``max_rows`` in ``{64, 128}``):
  ``nemochonk_{nano,flash}_gdp_{core,full}_h{24,12,40,20}_m{64,128}`` (prefill ``m4096``
  and verify-by-replay ``gdp_commit`` stay exact-row),
  ``nemochonk_index_topk_decode_h{4,8}_m{64,128}`` (prefill stays exact-row), and
  ``nemochonk_{sparse,dense}_mqa_{bf16,fp8}_decode_h{8,16,32}_m{64,128}`` (prefill stays
  exact-row);
- Wide decode-capped (narrows both descriptor and compiler ``max_rows`` to
  ``wide_decode_rows=128``):
  ``nemochonk_router_{score,logit}``, plus Ask #301 Nano-only ``nemochonk_mxfp8_*`` and
  ``nemochonk_mxfp8_quant_*``.

Capacity-independent live twins (dynamic-row builders with NO compile-time ``max_rows``
parameter; live twins preserve the exact entry's params unchanged plus ``live_rows: true``
so the descriptor never fabricates a mismatched narrower capacity):
- ``nemochonk_wide_residual_{write,read_norm,write_read_norm}_s3_h{3072,5632}*``
  and ``nemochonk_add_rmsnorm_h{3072,5632}*``;
- ``nemochonk_layernorm_bf16_h{3072,5632}``, ``nemochonk_index_q_quant_h{4,8}``,
  ``nemochonk_index_k_write_p64[_i64]``, and ``nemochonk_kv_cache_write_{bf16,fp8}_p64[_i64]``;
- ``nemochonk_rmsnorm_h{768,1536,3072,5632}``, ``nemochonk_expert_input_quant_h{768,1536}``,
  and ``nemochonk_clamped_relu2_w*``;
- ``nemochonk_bf16_projection_k*_n*[_f32]`` (excluding ``lm_head`` ``output_features=262144``,
  which runs eager outside bucketed decode graphs) and ``nemochonk_f32_narrow_pack_w*``.

A twin preserves the exact program's operands plus a trailing ``live_rows_ptr``,
its scalars, and geometry plus ``live_rows: true`` without mutating any existing
family's worklist.
"""

from __future__ import annotations

from functools import partial
import inspect
from typing import Any

from live_programs import LiveExportContext, _shared

FAMILIES = frozenset({"nemochonk"})
GEOMETRY_TOKENS = frozenset({
    "nemochonk",
    "nemochonk_nano",
    "nemochonk_nano2",
    "nemochonk_flash",
    "nemochonk_flash2",
})
WIDE_DECODE_ROWS = 128
VOCAB_SIZE = 262_144

# Decode-bucketed ops whose SparkInfer builder binds ``max_rows`` at compile time
# and already carries the decode capacity (64 or 128) in the exact entry.
DECODE_CAPACITY_BOUND_LIVE_OPS = frozenset({
    "gdp_core",
    "gdp_full",
    "index_topk",
    "sparse_mqa",
})

# Shared (prefill+decode) ops whose SparkInfer builder binds ``max_rows`` at compile
# time and narrows its ``*_live`` twin to ``wide_decode_rows`` (default 128).
WIDE_CAPACITY_BOUND_LIVE_OPS = frozenset({
    "router",
    "dense_mxfp8",
    "dense_mxfp8_quant",
})

CAPACITY_BOUND_LIVE_OPS = DECODE_CAPACITY_BOUND_LIVE_OPS | WIDE_CAPACITY_BOUND_LIVE_OPS

# Dynamic-row ops whose SparkInfer builder has NO compile-time ``max_rows`` parameter
# (grid/loop bounds come strictly from the runtime ``rows`` scalar + ``*live_rows_ptr``).
# Their ``*_live`` twins preserve the exact entry's params unchanged plus ``live_rows: true``
# so the descriptor and manifest always match the compiled program.
CAPACITY_INDEPENDENT_LIVE_OPS = frozenset({
    "wide_residual_write",
    "wide_residual_read_norm",
    "wide_residual_write_read_norm",
    "add_rmsnorm",
    "layernorm_bf16",
    "index_q_quant",
    "index_k_write",
    "kv_cache_write",
    "rmsnorm",
    "expert_input_quant",
    "clamped_relu2",
    "bf16_projection",
    "f32_narrow_pack",
})

EXACT_ONLY_OPS = frozenset({
    "bf16_pair",
    "gdp_commit",
})


def _func_param_support(func, param_name: str) -> tuple[bool, bool]:
    """Return ``(explicitly_named, can_accept_kwarg)`` for ``param_name`` on ``func``.

    Fails closed when ``inspect.signature`` cannot inspect ``func`` so uninspectable
    callables never silently bypass ``live_rows`` / ``max_rows`` validation.
    """
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError):
        return (False, False)
    params = sig.parameters
    explicit = (
        param_name in params
        and params[param_name].kind
        in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    )
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return (explicit, explicit or has_var_kw)


def _native_live_eligible(family: str, suffix: str, op: str, params: dict[str, Any]) -> bool:
    """Return True if a NemoChonk worklist entry should receive a ``*_live`` twin."""
    if family not in FAMILIES or params.get("live_rows") or suffix.endswith("_live"):
        return False
    if op in EXACT_ONLY_OPS:
        return False
    if op in WIDE_CAPACITY_BOUND_LIVE_OPS:
        return True
    if op in CAPACITY_INDEPENDENT_LIVE_OPS:
        if op == "bf16_projection":
            return int(params.get("output_features", 0)) != VOCAB_SIZE
        return True
    if op in ("gdp_core", "gdp_full"):
        return bool(params.get("decode"))
    if op in ("index_topk", "sparse_mqa"):
        return params.get("mode") == "decode"
    return False


def _live_capacity(
    name: str,
    op: str,
    params: dict[str, Any],
    *,
    wide_decode_rows: int = WIDE_DECODE_ROWS,
) -> int | None:
    """Return compile-time ``max_rows`` to bind on the live twin, or ``None`` if capacity-independent."""
    if op in DECODE_CAPACITY_BOUND_LIVE_OPS:
        if "max_rows" not in params:
            raise ValueError(f"{name}: capacity-bound NemoChonk op {op!r} missing params['max_rows']")
        cap = params["max_rows"]
        if isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0:
            raise ValueError(f"{name}: invalid max_rows {cap!r} for {op!r}")
        return cap
    if op in WIDE_CAPACITY_BOUND_LIVE_OPS:
        if isinstance(wide_decode_rows, bool) or not isinstance(wide_decode_rows, int) or wide_decode_rows <= 0:
            raise ValueError(f"{name}: invalid wide_decode_rows {wide_decode_rows!r}")
        return wide_decode_rows
    if op in CAPACITY_INDEPENDENT_LIVE_OPS:
        return None
    raise ValueError(f"{name}: unclassified NemoChonk live op {op!r}")


def _twin_factory(name: str, op: str, factory, *, live_cap: int | None):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact NemoChonk factory is not a functools.partial")
    kw = dict(factory.keywords)
    if kw.get("live_rows") is True:
        raise ValueError(f"{name}: exact NemoChonk factory already enables live_rows")
    _, accepts_live_rows = _func_param_support(factory.func, "live_rows")
    if not accepts_live_rows:
        raise ValueError(f"{name}: NemoChonk factory {factory.func!r} does not accept live_rows")
    kw["live_rows"] = True

    explicit_max_rows, accepts_max_rows = _func_param_support(factory.func, "max_rows")
    if live_cap is not None:
        if "max_rows" not in kw:
            raise ValueError(
                f"{name}: capacity-bound NemoChonk factory ({op}) must bind max_rows explicitly"
            )
        if not accepts_max_rows:
            raise ValueError(
                f"{name}: capacity-bound NemoChonk factory ({op}) {factory.func!r} does not accept max_rows"
            )
        kw["max_rows"] = live_cap
    else:
        if "max_rows" in kw or explicit_max_rows:
            raise ValueError(
                f"{name}: capacity-independent NemoChonk factory ({op}) unexpectedly binds or accepts max_rows"
            )
    return partial(factory.func, *factory.args, **kw)


def nemochonk_live_twins(work, *, wide_decode_rows: int = WIDE_DECODE_ROWS) -> list:
    """Return deduplicated ``*_live`` twins for NemoChonk worklist entries in worklist order."""
    work = list(work)
    existing = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, factory in work:
        if not _native_live_eligible(family, suffix, op, params):
            continue
        twin = (family, f"{suffix}_live")
        if twin in existing:
            continue
        existing.add(twin)
        full_name = f"{family}_{suffix}"
        live_cap = _live_capacity(full_name, op, params, wide_decode_rows=wide_decode_rows)
        live_params = {**params, "live_rows": True}
        if live_cap is not None:
            live_params["max_rows"] = live_cap
        out.append(
            (
                family,
                twin[1],
                op,
                live_params,
                _twin_factory(full_name, op, factory, live_cap=live_cap),
            )
        )
    return out


def nemochonk_dense_selector():
    """Selector for ``_shared.append_live_twins`` covering NemoChonk FITQ 2.0 dense decode (#1148).

    Matches by geometry ``(input_features, output_features, sharded_side)`` rather than
    shape stem so union builds (where an earlier family such as ``hy4f`` owns a shared
    geometry like ``(3072, 4096, 1)``) still receive the live twins NemoChonk binds.
    Excludes ``LM_HEADS`` (eager outside bucketed decode graphs).
    """
    from export_b12x_dense_trellis_k6_aot import (
        LM_HEADS,
        NEMOCHONK_SHAPES,
        _is_fitq_codebook,
        output_dtype,
    )

    body_shapes = tuple(shape for shape in NEMOCHONK_SHAPES if not shape[0].endswith(LM_HEADS))
    geometries = frozenset((k, n, side) for _, k, n, side in body_shapes)
    inputs = frozenset(k for _, k, _, _ in body_shapes)
    outputs = frozenset((n, output_dtype(k, n, side)) for _, k, n, side in body_shapes)

    def select(entry) -> bool:
        family, _suffix, op, params, _factory = entry
        if family != "dense_trellis_k6" or params.get("groups", 1) != 1:
            return False
        if op == "trellis_linear":
            return (
                _is_fitq_codebook(params.get("codebook"))
                and (
                    params["input_features"],
                    params["output_features"],
                    params.get("sharded_side", 1),
                )
                in geometries
            )
        if op == "trellis_input":
            return bool(params.get("fitq2_order")) and params["features"] in inputs
        if op == "trellis_output":
            return (params["features"], params["output_dtype"]) in outputs
        return False

    return select


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append NemoChonk ``*_live`` twins on SM120 exports carrying NemoChonk or dense core."""
    if (ctx.props.major, ctx.props.minor) != (12, 0):
        return
    if any(geom in GEOMETRY_TOKENS for geom in ctx.geometries):
        work += nemochonk_live_twins(work)
    if "dense_trellis_k6" in ctx.geometries and "nemochonk" in getattr(ctx, "dense_families", ()):
        _shared.append_live_twins(work, nemochonk_dense_selector())
