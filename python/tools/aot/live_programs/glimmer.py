"""Zero-waste ``*_live`` decode programs for Muse-Glimmer-1.5-30B (#1085 Stage B).

Namespace ``glimmer`` (``--live-rows glimmer``): included in the default
``CUTEAFD_LIVE_ROW_FAMILIES`` set now that bucketed decode graphs are
SM120-qualified (`BUCKETS_QUALIFIED = true`).

Appends:
1. The 40 ``*_live`` decode twins per TP rank (80 total across ``glimmer``
   and ``glimmer2``) for every Muse-Glimmer attention/QK-norm/SWA-commit/attn-gate
   program a bucketed decode/verify graph launches — across all 9 full KV formats
   (including BMS ``i4m``/``i8:i4m`` and rotated BMS ``i4mr``/``i8:i4mr``) and all
   3 SWA KV formats for ``ring_rows=2112`` (D64), ``_r2176`` (D128), and
   ``_r2560`` (D512):
   - ``attn_gate``
   - ``qk_norm_nope_full_kv_*``
   - ``qk_norm_rope_swa_kv_*``
   - ``attention_full_decode_kv_*``
   - ``attention_swa_decode_kv_*`` (``ring_rows=2112``, ``_r2176``, ``_r2560``)
   - ``swa_commit_kv_*`` (``ring_rows=2112``, ``_r2176``, ``_r2560``)
2. When ``dense_trellis_k6`` with ``glimmer`` is in the export, the Muse-Glimmer
   FITQ2 dense exact A16 ``*_live`` decode twins (``trellis_glimmer_*_fitq_q4k6_live``,
   FITQ2-order ``trellis_input_k*_bf16_fitq2_live``, and ``trellis_output_n*_{bf16,f32}_live``).

Never twinned here: prefill attention (``attention_full_prefill``,
``attention_swa_prefill``), BMS page sealers (``bms_seal``, ``bms_seal_from``),
and FITQ A8 prefill (``*_fitq_q4k6_a8``). Opt-in `#1111` prequant FITQ A8
decode ``*_live`` twins (``trellis_input_fitq_a8_decode`` /
``trellis_linear_fitq_a8_decode_prequant``, `#1147`) are appended by
``add_fitq_a8_decode(..., live_families=live_namespaces)`` after exact dense
INT8 decode entries when ``--fitq-a8-decode`` is enabled on a ``live_rows``-capable
SparkInfer pin.
"""

from __future__ import annotations

from functools import partial

from live_programs import LiveExportContext, _shared

GEOMETRIES = ("glimmer", "glimmer2")
LIVE_OPS = frozenset({
    "attn_gate",
    "qk_norm_nope_full",
    "qk_norm_rope_swa",
    "attention_full_decode",
    "attention_swa_decode",
    "swa_commit",
})


def _twin_factory(name: str, factory):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact factory is not a partial")
    if "live_rows" in factory.keywords:
        raise ValueError(f"{name}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **factory.keywords, live_rows=True)


def glimmer_live_twins(work) -> list:
    """Live twins of the worklist's Muse-Glimmer decode entries, in order, deduplicated."""
    work = list(work)
    existing = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, factory in work:
        if (
            family not in GEOMETRIES
            or op not in LIVE_OPS
            or params.get("live_rows")
            or suffix.endswith("_live")
        ):
            continue
        twin = (family, f"{suffix}_live")
        if twin in existing:
            continue
        existing.add(twin)
        out.append((
            family,
            twin[1],
            op,
            {**params, "live_rows": True},
            _twin_factory(f"{family}_{suffix}", factory),
        ))
    return out


def glimmer_dense_selector():
    """Selector for ``_shared.append_live_twins`` covering Muse-Glimmer FITQ2 dense decode."""
    from export_b12x_dense_trellis_k6_aot import FITQ_EXTRA_CODES, GLIMMER_SHAPES, output_dtype

    books = {"fitq_q4k6", "fitq_plain8", *(book for book, _ in FITQ_EXTRA_CODES.values())}

    geometries = frozenset((k, n, side) for _, k, n, side in GLIMMER_SHAPES)
    inputs = frozenset(k for _, k, _, _ in GLIMMER_SHAPES)
    outputs = frozenset((n, output_dtype(k, n, side)) for _, k, n, side in GLIMMER_SHAPES)

    def select(entry) -> bool:
        family, suffix, op, params, _factory = entry
        if family != "dense_trellis_k6" or params.get("groups", 1) != 1:
            return False
        if op == "trellis_linear":
            return (
                suffix.startswith("trellis_glimmer_")
                and params.get("codebook") in books
                and (params["input_features"], params["output_features"], params.get("sharded_side", 1))
                in geometries
            )
        if op == "trellis_input":
            return bool(params.get("fitq2_order")) and params["features"] in inputs
        if op == "trellis_output":
            return (params["features"], params["output_dtype"]) in outputs
        return False

    return select


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append Muse-Glimmer ``*_live`` twins on SM120 exports carrying Glimmer attention or dense core."""
    if (ctx.props.major, ctx.props.minor) != (12, 0):
        return
    if set(GEOMETRIES).intersection(ctx.geometries):
        work += glimmer_live_twins(work)
    if "dense_trellis_k6" in ctx.geometries and "glimmer" in getattr(ctx, "dense_families", ()):
        _shared.append_live_twins(work, glimmer_dense_selector())
