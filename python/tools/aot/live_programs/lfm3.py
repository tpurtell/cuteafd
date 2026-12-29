"""Zero-waste ``*_live`` decode programs for LFM3 1.7B NVFP4 (#322, #300 W2).

The twins of every SM120 coordinator program a bucketed LFM3 decode step
launches (``cuteafd-daemon`` ``families/lfm3/live_rows.rs``), already in the
worklist from ``lfm3_programs.programs``: the embedding, the RMS / post-norm
residual norms, the BF16 ``linear_{width}_{outputs}`` projections (conv input,
QKVG, output and the vocabulary head), the short conv, the full and sliding
QKVG post and gated attention, and the ``lfm3_dense_nvfp4`` W4A4 FFN, for both
TP ranks and every KV format.

A twin keeps the exact program's operands plus a trailing ``live_rows_ptr``,
its scalars, capacity, scratch and geometry plus ``live_rows: true``
(``validate_live_twin`` in cuteafd-ffi, ``lfm3::validate_record_entry``). The
one declared exception is the W4A4 FFN twin: it cuts 16-row chunks where the
exact program cuts 128-row chunks, so its scratch needs at most the exact
program's bytes (``LiveTwinScratch::WithinExact``, cuteafd-loader
``lfm3::programs::live_scratch_rule``). A live row keeps the bits of an
exact-row launch (SparkInfer ``test_lfm3_live_rows_367_aot.py``).

Not exported: ``rope_tables``, which fills once at startup.
"""

from __future__ import annotations

from functools import partial

from live_programs import LiveExportContext

FAMILY = "lfm3"
# Every op a bucketed step launches; ``rope_tables`` is startup-only, and BMS
# formats (``i4m``, ``i8:i4m``) stay exact-row with no live twins (#413).
LIVE_OPS = frozenset({
    "embedding", "rms_norm", "post_norm_residual", "post_norm_residual_pre_norm", "linear",
    "conv", "conv_spec", "ffn", "qkvg_post", "gqa", "swa",
})
BMS_KV = frozenset({"i4m", "i8:i4m"})
BMS_SUFFIXES = ("_i4m", "_i8_i4m")


def _is_bms_entry(suffix: str, factory) -> bool:
    if suffix.endswith(BMS_SUFFIXES):
        return True
    return isinstance(factory, partial) and factory.keywords.get("fmt") in BMS_KV


def _twin_factory(suffix: str, factory):
    if not isinstance(factory, partial):
        raise ValueError(f"{FAMILY}_{suffix}: exact factory is not a partial")
    if "live_rows" in factory.keywords:
        raise ValueError(f"{FAMILY}_{suffix}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **factory.keywords, live_rows=True)


def lfm3_live_twins(work) -> list:
    """Live twins of the worklist's LFM3 entries, in worklist order, deduplicated."""
    work = list(work)
    existing = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, factory in work:
        if (family != FAMILY or op not in LIVE_OPS or params.get("live_rows")
                or suffix.endswith("_live") or _is_bms_entry(suffix, factory)):
            continue
        twin = (family, f"{suffix}_live")
        if twin in existing:
            continue
        existing.add(twin)
        out.append((family, twin[1], op, {**params, "live_rows": True}, _twin_factory(suffix, factory)))
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append LFM3 ``*_live`` twins when an SM120 export carries the LFM3 coordinator programs."""
    if FAMILY not in ctx.geometries or (ctx.props.major, ctx.props.minor) != (12, 0):
        return
    work += lfm3_live_twins(work)
