"""Zero-waste ``*_live`` decode/verify AOT programs for DeepSeek V4 Flash 0731 / Pro 0813 (#317).

Namespace ``dsv4`` (``--live-rows dsv4``; in the default ``CUTEAFD_LIVE_ROW_FAMILIES`` since
V4 qualified): without it every DeepSeek V4 export is unchanged. Each twin is derived from the exact-row entry
already in the worklist, so names, params and card plans stay in step with the exact
programs: ``{suffix}_live`` with the exact params plus ``live_rows: true`` (sparse MLA's BF16
alternate ``{suffix}_bf16`` becomes ``{suffix}_bf16_live``, the name the runtime's precision
selection binds). Only the programs a bucketed decode segment launches get a twin
(``deepseek_v4/live_rows.rs`` lists the same set): mHC pre/post/post_pre, producer, index
producer, compressor decode/continuation, index top-k decode, sparse MLA decode
(win/C4/C128), wo, shared FFN, router scores and expert input quantization, plus the C4
context-split decode programs. Prefill routes, ``mhc_head`` (the exact-row tail) and the
eager dSpark drafter keep their exact programs only. DeepSeek V4 launches no shared
(``_shared.SHARED_LIVE_OPS``) projection inside its segments, so ``append_live_twins`` over
its families appends nothing today; it runs so a shared op added later gets its twin.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

from live_programs import LiveExportContext, _shared
from live_programs._shared import append_live_twins

#: Exporter geometry -> program family.
GEOMETRY_FAMILIES = {"flash": "dsv4f", "flash2": "dsv4f2", "pro": "dsv4p", "pro2": "dsv4p2"}


def _bootstrap_pinned_sparkinfer() -> None:
    """Verify and prepend CUTEAFD's pinned SparkInfer tree before b12x imports."""
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401


def _guarded_dsa_topk_compile(compile_fn, geometry, /, **kwargs):
    """Lazy-import ``_dsa_topk_guard`` strictly on DSA top-k compilation paths."""
    import _dsa_topk_guard
    return _dsa_topk_guard.guarded_dsa_topk_compile(compile_fn, geometry, **kwargs)


def family_geometries():
    """Program family -> b12x geometry (``*2``: one GPU's head-split share, as the exporter)."""
    import dataclasses

    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import FLASH, PRO

    half = {name: dataclasses.replace(base, name=f"{base.name}_tp2", heads=base.heads // 2,
                                      o_groups=base.o_groups // 2, moe_inter=base.moe_inter // 2)
            for name, base in (("dsv4f2", FLASH), ("dsv4p2", PRO))}
    return {"dsv4f": FLASH, "dsv4p": PRO, **half}


def _compilers():
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split
    from b12x.integration.cuteafd import dsv4_compressor as comp
    from b12x.integration.cuteafd import dsv4_ffn as ffn
    from b12x.integration.cuteafd import dsv4_indexer as idx
    from b12x.integration.cuteafd import dsv4_mhc as mhc
    from b12x.integration.cuteafd import dsv4_producer as prod
    from b12x.integration.cuteafd import dsv4_sparse_mla as mla
    from b12x.integration.cuteafd import dsv4_wo as wo
    return split, comp, ffn, idx, mhc, prod, mla, wo


def live_compile(op: str, params: dict, g, decode_rows: int):
    """The ``live_rows=True`` compile thunk of one exact-row decode entry, or ``None``."""
    split, comp, ffn, idx, mhc, prod, mla, wo = _compilers()
    rows = params.get("max_rows")
    decode = rows in {decode_rows, _shared.WIDE_DECODE_ROWS}
    precision = params.get("attention_precision", "fp8")
    if params.get("kv_cache", "fp8") != "fp8":
        return None
    if op == "mhc_pre":
        return partial(mhc.compile_dsv4_mhc_pre_aot, g, live_rows=True)
    if op == "mhc_post":
        return partial(mhc.compile_dsv4_mhc_post_aot, g, live_rows=True)
    if op == "router_scores":
        if rows == _shared.WIDE_DECODE_ROWS:
            return partial(_shared.compile_router_scores_m128, g, name="dsv4_router_scores", live_rows=True)
        return partial(ffn.compile_dsv4_router_scores_aot, g, live_rows=True)
    if op == "expert_input_quant":
        return partial(ffn.compile_dsv4_expert_input_quant_aot, g, live_rows=True)
    if op == "mhc_post_pre" and decode and params.get("route") in (None, "decode"):
        extra = {"route": "decode"} if params.get("route") == "decode" else {}
        return partial(mhc.compile_dsv4_mhc_post_pre_aot, g, max_rows=rows, live_rows=True, **extra)
    builders = {"producer": prod.compile_dsv4_producer_aot, "index_producer": prod.compile_dsv4_index_producer_aot,
                "wo": wo.compile_dsv4_wo_projection_aot, "shared_ffn": ffn.compile_dsv4_shared_ffn_aot}
    if op in builders and decode:
        return partial(builders[op], g, max_rows=rows, live_rows=True)
    if op == "compressor_decode":
        if rows == _shared.WIDE_DECODE_ROWS:
            return partial(_shared.compile_dsv4_compressor_m128, g, ratio=params["ratio"], mode="decode",
                           live_rows=True)
        return partial(comp.compile_dsv4_compressor_decode_aot, g, ratio=params["ratio"], live_rows=True)
    if op == "compressor_continuation":
        if rows == _shared.WIDE_DECODE_ROWS:
            return partial(_shared.compile_dsv4_compressor_m128, g, ratio=params["ratio"], mode="continuation",
                           live_rows=True)
        return partial(comp.compile_dsv4_compressor_continuation_aot, g, ratio=params["ratio"], live_rows=True)
    if op == "index_topk" and params.get("mode") == "decode" and decode:
        return partial(
            _guarded_dsa_topk_compile,
            idx.compile_dsv4_index_topk_aot,
            g,
            stem=f"index_topk_decode_m{rows}_live",
            max_rows=rows,
            max_pages=params["max_pages"],
            mode="decode",
            live_rows=True,
        )
    if op == "sparse_mla" and params.get("route") == "decode" and decode:
        if params.get("plan_capacity_rows") == 64:
            return partial(_shared.compile_dsv4_sparse_mla_decode_m128, g,
                           indexed_width=params["indexed_width"], indexed_page_rows=params["indexed_page_rows"],
                           precision=precision, live_rows=True)
        return partial(mla.compile_dsv4_sparse_mla_aot, g, route="decode", max_rows=rows,
                       indexed_width=params["indexed_width"], indexed_page_rows=params["indexed_page_rows"],
                       precision=precision, live_rows=True)
    if op == "scored_index_topk" and params.get("mode") == "decode" and decode:
        return partial(
            _guarded_dsa_topk_compile,
            split.compile_scored_index_topk_aot,
            g,
            stem=f"scored_index_topk_decode_m{rows}_live",
            scored_logical=True,
            max_rows=rows,
            max_pages=params["max_pages"],
            mode="decode",
            live_rows=True,
        )
    if op == "dsa_candidate_merge":
        return partial(split.compile_dsa_candidate_merge_aot, topk=params["topk"], live_rows=True)
    if op == "lse_combine2":
        return partial(split.compile_lse_combine2_aot, heads=params["heads"], has_sink=params["has_sink"],
                       live_rows=True)
    if op == "sparse_mla_partial" and decode:
        return partial(split.compile_sparse_mla_partial_aot, g, max_rows=rows, head_begin=params["head_begin"],
                       head_count=params["head_count"], num_splits=params["num_splits"], precision=precision,
                       live_rows=True)
    return None


def dsv4_live_twins(work, decode_rows: int, geometries=None) -> list:
    """The ``*_live`` twins of the DeepSeek V4 decode-segment entries in ``work``, in order."""
    geometries = family_geometries() if geometries is None else geometries
    existing = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, _thunk in list(work):
        if family not in geometries or params.get("live_rows") or suffix.endswith("_live"):
            continue
        build = live_compile(op, params, geometries[family], decode_rows)
        twin = (family, f"{suffix}_live")
        if build is None or twin in existing:
            continue
        existing.add(twin)
        out.append((family, twin[1], op, {**params, "live_rows": True}, build))
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append DeepSeek V4 ``*_live`` decode programs for the active V4 geometries."""
    families = {GEOMETRY_FAMILIES[name] for name in ctx.geometries if name in GEOMETRY_FAMILIES}
    if not families:
        return
    geometries = {family: g for family, g in family_geometries().items() if family in families}
    work += dsv4_live_twins(work, ctx.decode_rows, geometries)
    append_live_twins(work, lambda entry: entry[0] in families)
