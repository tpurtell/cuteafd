"""Zero-waste ``*_live`` decode/verify AOT program definitions for Mistral 5 NemoChonk (#972).

Twins every SM120 coordinator program a bucketed NemoChonk decode/verify graph
launches, already in the worklist from ``export_b12x_nemochonk_aot``:

- ``nemochonk_{nano,flash}_gdp_{core,full}_h{24,12,40,20}_m{64,128}`` (decode only;
  ``m4096`` prefill and verify-by-replay ``gdp_commit`` stay exact-row);
- ``nemochonk_wide_residual_{write,read_norm,write_read_norm}_s3_h{3072,5632}*``
  and ``nemochonk_add_rmsnorm_h{3072,5632}*``;
- ``nemochonk_layernorm_bf16_h{3072,5632}``, ``nemochonk_index_q_quant_h{4,8}``,
  ``nemochonk_index_k_write_p64[_i64]``, and ``nemochonk_index_topk_decode_h{4,8}_m{64,128}``
  (prefill ``index_topk`` stays exact-row);
- ``nemochonk_kv_cache_write_{bf16,fp8}_p64[_i64]`` and
  ``nemochonk_{sparse,dense}_mqa_{bf16,fp8}_decode_h{8,16,32}_m{64,128}``
  (prefill MQA stays exact-row);
- ``nemochonk_router_{score,logit}``, ``nemochonk_rmsnorm_h{768,1536,3072,5632}``,
  ``nemochonk_expert_input_quant_h{768,1536}``, and ``nemochonk_clamped_relu2_w*``;
- ``nemochonk_bf16_projection_k*_n*[_f32]`` (excluding ``lm_head`` ``output_features=262144``,
  which runs eager outside bucketed decode graphs), plus Ask #301 Nano-only
  ``nemochonk_mxfp8_*``, ``nemochonk_mxfp8_quant_*``, and ``nemochonk_f32_narrow_pack_w*``.

A twin preserves the exact program's operands plus a trailing ``live_rows_ptr``,
its scalars, and geometry plus ``live_rows: true`` without mutating any existing
family's worklist.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from live_programs import LiveExportContext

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

ROW_AGNOSTIC_LIVE_OPS = frozenset({
    "wide_residual_write",
    "wide_residual_read_norm",
    "wide_residual_write_read_norm",
    "add_rmsnorm",
    "layernorm_bf16",
    "index_q_quant",
    "index_k_write",
    "kv_cache_write",
    "router",
    "rmsnorm",
    "expert_input_quant",
    "clamped_relu2",
    "dense_mxfp8",
    "dense_mxfp8_quant",
    "f32_narrow_pack",
})

EXACT_ONLY_OPS = frozenset({
    "gdp_commit",
})


def _native_live_eligible(family: str, suffix: str, op: str, params: dict[str, Any]) -> bool:
    """Return True if a NemoChonk worklist entry should receive a ``*_live`` twin."""
    if family not in FAMILIES or params.get("live_rows") or suffix.endswith("_live"):
        return False
    if op in EXACT_ONLY_OPS:
        return False
    if op in ROW_AGNOSTIC_LIVE_OPS:
        return True
    if op in ("gdp_core", "gdp_full"):
        return bool(params.get("decode"))
    if op in ("index_topk", "sparse_mqa"):
        return params.get("mode") == "decode"
    if op == "bf16_projection":
        return int(params.get("output_features", 0)) != VOCAB_SIZE
    return False


def _live_capacity(op: str, params: dict[str, Any], wide_decode_rows: int = WIDE_DECODE_ROWS) -> int:
    if op in ("gdp_core", "gdp_full", "index_topk", "sparse_mqa"):
        return int(params["max_rows"])
    return wide_decode_rows


def _twin_factory(name: str, factory, *, live_cap: int):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact NemoChonk factory is not a functools.partial")
    kw = dict(factory.keywords)
    if kw.get("live_rows") is True:
        raise ValueError(f"{name}: exact NemoChonk factory already enables live_rows")
    kw["live_rows"] = True
    if "max_rows" in kw:
        kw["max_rows"] = live_cap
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
        live_cap = _live_capacity(op, params, wide_decode_rows=wide_decode_rows)
        live_params = {
            **params,
            "max_rows": live_cap,
            "live_rows": True,
        }
        out.append(
            (
                family,
                twin[1],
                op,
                live_params,
                _twin_factory(f"{family}_{suffix}", factory, live_cap=live_cap),
            )
        )
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append NemoChonk ``*_live`` twins when an SM120 export carries NemoChonk geometries."""
    if not any(geom in GEOMETRY_TOKENS for geom in ctx.geometries):
        return
    if (ctx.props.major, ctx.props.minor) != (12, 0):
        return
    work += nemochonk_live_twins(work)
