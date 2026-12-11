"""Zero-waste ``*_live`` decode/verify AOT program definitions for Ling-3.2-flash (#503).

Twins every SM120 coordinator program a bucketed Ling decode/verify section launches,
already in the worklist from ``export_b12x_ling3_aot``:

- ``ling3_kda_core_m{64,128}[_bf16]`` and ``ling32_kda_core_m{64,128}[_bf16]`` (decode only;
  chunked ``m4096`` prefill and verify-by-replay ``kda_commit`` stay exact-row);
- ``ling3_mla_{q_absorb,uv,gate_uv}_fp8_h{64,32}_decode`` (decode only; prefill stays exact-row);
- ``ling3_mla_rank_norm_pack_{bf16,fp8,i8,i8_i8,i4,i4_i8,i4m,i4m_i8}`` (all 8 KV modes, with
  BMS ``i4m``/``i4m_i8`` capped at 64 rows and non-BMS capped at 128 rows);
- ``ling3_dense_mla_decode_h{64,32}_{tag}_m{64,128}`` (all 8 KV modes; BMS ``i4m``/``i4m_i8``
  strictly ``m64`` only; ``dense_mla_extend`` stays exact-row);
- ``ling3_mla_bms_latent`` (64-row cap; ``bms_open_write``/``bms_seal``/``bms_seal_from`` stay
  exact-row);
- ``{ling3,ling32}_bf16_projection_k4096_n{64,32}`` (KDA ``b_proj`` and MLA/MTP ``g_proj``) and
  ``{ling3,ling32}_bf16_projection_k4096_n512_f32[_comp]`` (F32 router logits);
- ``{ling3,ling32}_swiglu_split_i*``, ``post_silu_split_w*_c10`` and ``rmsnorm_h4096``
  (coordinator FFN glue, 128-row twins);
- Ling's decode-capacity ``native_attention`` block-128 FP8 projections (``m64`` and ``m128``
  for ``qkv_a``, ``q_b``, ``qkv``, ``fg``, ``o_proj``/``dense`` and the dense/shared FFN
  gate, up and down).

A twin keeps the exact program's operands plus a trailing ``live_rows_ptr``, its scalars,
and geometry plus ``live_rows: true`` while never mutating any existing family's worklist.
"""

from __future__ import annotations

from functools import partial
from typing import Any

from live_programs import LiveExportContext
from live_programs._shared import NATIVE_FP8_SUFFIX, append_live_twins

FAMILIES = frozenset({"ling3", "ling32"})
BMS_MAX_DECODE_ROWS = 64
WIDE_DECODE_ROWS = 128

# Native Ling ops that support a trailing device ``live_rows_ptr``.
ALWAYS_LIVE_OPS = frozenset({
    "mla_rank_norm_pack",
    "mla_bms_latent",
    "bf16_projection",
    "swiglu_split",
    "post_silu_split",
    "rmsnorm",
})
# Row-agnostic exact programs whose twins serve the wide 128-row decode bucket.
WIDE_LIVE_OPS = frozenset({"bf16_projection", "swiglu_split", "post_silu_split", "rmsnorm"})
DECODE_ONLY_OPS = frozenset({
    "kda_core",
    "mla_q_absorb_fp8",
    "mla_uv_fp8",
    "mla_gate_uv_fp8",
    "dense_mla_decode",
})
EXACT_ONLY_OPS = frozenset({
    "kda_commit",
    "dense_mla_extend",
    "mla_bms_open_write",
    "mla_bms_seal",
    "mla_bms_seal_from",
    "expert_input_quant",
})


def _native_live_eligible(family: str, suffix: str, op: str, params: dict[str, Any]) -> bool:
    """Return True if a Ling worklist entry should receive a ``*_live`` twin."""
    if family not in FAMILIES or params.get("live_rows") or suffix.endswith("_live"):
        return False
    if op in EXACT_ONLY_OPS:
        return False
    if op in ALWAYS_LIVE_OPS:
        return True
    if op == "kda_core":
        return bool(params.get("decode"))
    if op in ("mla_q_absorb_fp8", "mla_uv_fp8", "mla_gate_uv_fp8"):
        return params.get("mode") == "decode"
    if op == "dense_mla_decode":
        if params.get("bms") and int(params.get("max_rows", 0)) > BMS_MAX_DECODE_ROWS:
            raise ValueError(
                f"{family}_{suffix}: BMS dense MLA decode live twin cannot exceed {BMS_MAX_DECODE_ROWS} rows"
            )
        return True
    return False


def _live_capacity(op: str, params: dict[str, Any]) -> int:
    if op == "mla_bms_latent":
        return BMS_MAX_DECODE_ROWS
    if op == "mla_rank_norm_pack":
        return BMS_MAX_DECODE_ROWS if params.get("bms") else WIDE_DECODE_ROWS
    if op in WIDE_LIVE_OPS:
        return WIDE_DECODE_ROWS
    return int(params["max_rows"])


def _twin_factory(name: str, factory):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact Ling factory is not a functools.partial")
    kw = dict(factory.keywords)
    if kw.get("live_rows") is True:
        raise ValueError(f"{name}: exact Ling factory already enables live_rows")
    kw["live_rows"] = True
    if "name" in kw and isinstance(kw["name"], str):
        kw["name"] = f"{kw['name']}_live"
    return partial(factory.func, *factory.args, **kw)


def ling3_live_twins(work) -> list:
    """Return deduplicated ``*_live`` twins for Ling KDA + Gated MLA entries in worklist order."""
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
        live_params = {
            **params,
            "max_rows": _live_capacity(op, params),
            "live_rows": True,
        }
        out.append((family, twin[1], op, live_params, _twin_factory(f"{family}_{suffix}", factory)))
    return out


def _ling3_fp8_decode_suffixes(tps: tuple[int, ...]) -> frozenset[str]:
    from export_b12x_ling3_aot import DECODE_ROWS, WIDE_DECODE_ROWS, fp8_projection_shapes

    suffixes: set[str] = set()
    for n, k, output in fp8_projection_shapes(tps):
        out_suffix = "_f32" if output == "f32" else ""
        for cap in (DECODE_ROWS, WIDE_DECODE_ROWS):
            suffixes.add(f"n{n}_k{k}_m{cap}{out_suffix}")
    return frozenset(suffixes)


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append Ling ``*_live`` twins when an SM120 export carries ``ling3`` and/or ``ling32``."""
    active_tps = tuple(
        tp
        for tp, name in ((1, "ling3"), (2, "ling32"))
        if name in ctx.geometries
    )
    if not active_tps or (ctx.props.major, ctx.props.minor) != (12, 0):
        return
    work += ling3_live_twins(work)

    decode_fp8 = _ling3_fp8_decode_suffixes(active_tps)

    def select_shared(entry) -> bool:
        family, suffix, op, _params, _factory = entry
        if family != "native_attention" or op != "attention_projection":
            return False
        return suffix in decode_fp8 and NATIVE_FP8_SUFFIX.fullmatch(suffix) is not None

    append_live_twins(work, select_shared)
