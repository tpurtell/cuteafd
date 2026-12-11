"""Zero-waste ``*_live`` decode programs for MiMo V2.6 Pro (#312, #300 W1).

Namespace ``mimo`` (``--live-rows mimo``; in the default ``CUTEAFD_LIVE_ROW_FAMILIES``
since MiMo V2.6 Pro qualified in #312).

The twins of the SM120 coordinator programs a bucketed MiMo Pro decode/verify
segment launches (``cuteafd-daemon`` ``families/mimo_v2/engine/live.rs``),
already in the worklist from ``export_b12x_dsv4_aot.mimo_programs`` for the
``mimop`` (one GPU) and ``mimop2`` (one GPU of a head split) geometries:

- every decode entry of ``norm``, ``router_scores``, ``expert_input_quant``,
  ``qkv_projection``, ``qkv_post``, ``attention``, ``o`` and ``ffn``, including
  the optional K3 cache formats;
- never a prefill entry (``route`` or ``fp8_only`` prefill, the BF16 prefill
  ``o``), the E4M3 head (MTP, draft taps, the vocabulary head and greedy
  selection run outside capture at exact rows), a BMS page writer or reader
  (``kv`` ``i4m``/``i8:i4m``: BMS launches stay exact-row, so ``auto`` never
  binds twins for them), or a V2 / V2.6 Flash geometry.

A twin is the exact entry's own ``functools.partial`` with ``live_rows=True``
(``qkv_post`` additionally compiled at the decode capacity: the exact entry is
the prefill-capacity program decode shares). It keeps the exact program's
operands plus a trailing ``live_rows_ptr`` and its scalars; the bucket ``rows``
scalar still picks every route, ``*live_rows_ptr`` only bounds trip counts,
row skips and masked stores. MiMo needs no shared projection twin: the TP2 sum
(``cuteafd_rtx_tp2_sum_live_async``), router select and embedding gather are
native ABI in ``libcuteafd_native.so``.
"""

from __future__ import annotations

from functools import partial

from live_programs import LiveExportContext

GEOMETRIES = ("mimop", "mimop2")
LIVE_OPS = frozenset({"norm", "router_scores", "expert_input_quant", "qkv_projection", "qkv_post",
                      "attention", "o", "ffn"})
# BMS page records (`GQA_KV_CACHE=i4m`, `i8:i4m`, rotated `i8:i4mr`) have no live twins.
BMS_KV = frozenset({"i4m", "i8:i4m", "i4mr", "i8:i4mr"})


def decode_entry(family: str, suffix: str, op: str, params: dict) -> bool:
    """Whether an exact MiMo Pro worklist entry has a live twin."""
    return (family in GEOMETRIES and op in LIVE_OPS and not params.get("live_rows")
            and not suffix.endswith("_live")
            and params.get("route") != "prefill" and params.get("fp8_only") != "prefill"
            and params.get("kv") not in BMS_KV
            and not (op == "o" and params.get("fp8") is False))


def _twin_factory(name: str, factory, **overrides):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact factory is not a partial")
    if "live_rows" in factory.keywords:
        raise ValueError(f"{name}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **{**factory.keywords, **overrides, "live_rows": True})


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append the MiMo Pro ``*_live`` twins when the export carries a Pro geometry."""
    if not set(GEOMETRIES).intersection(ctx.geometries):
        return
    present = {(family, suffix) for family, suffix, *_ in work}
    for family, suffix, op, params, factory in tuple(work):
        if not decode_entry(family, suffix, op, params) or (family, f"{suffix}_live") in present:
            continue
        overrides = {"max_rows": ctx.decode_rows} if op == "qkv_post" else {}
        present.add((family, f"{suffix}_live"))
        work.append((family, f"{suffix}_live", op, {**params, **overrides, "live_rows": True},
                     _twin_factory(f"{family}_{suffix}", factory, **overrides)))
