"""Zero-waste ``*_live`` decode/verify AOT program definitions for Mistral Large 4 (#300 / #315).

Namespace ``ml4`` (``--live-rows ml4``; in the default ``CUTEAFD_LIVE_ROW_FAMILIES`` since
GLM 5.3 / ML4 qualified in #315).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

from live_programs import LiveExportContext, _shared
from live_programs._shared import mla_kv_live_variants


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

ML4_LIVE_DECODE_ROWS = 64


def _require_ml4_decode_rows(decode_rows: int) -> int:
    """Reject non-64 decode capacities up front for Mistral Large 4 ``*_live`` exports.

    ML4 runtime bucket admission looks up fixed ``*_m64_live`` program names across
    body, TP2 head-split, and context-split paths; emitting another ``_m{N}_live``
    capacity produces names runtime preflight can never resolve.
    """
    if isinstance(decode_rows, bool) or int(decode_rows) != ML4_LIVE_DECODE_ROWS:
        raise ValueError(
            f"Mistral Large 4 live decode export requires --decode-rows {ML4_LIVE_DECODE_ROWS} "
            f"(fixed *_m64_live runtime contract), got {decode_rows!r}"
        )
    return ML4_LIVE_DECODE_ROWS


def ml4_live_decode_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_live`` Mistral Large 4 decode/verify programs (#343 / #347 / #315).

    Covers both RoPE (656 B record) and NoPE (528 B record) layers, BF16 index
    key/weight projection (``index_kw_live``), format-neutral SwiGLU splits
    (whole and TP2 widths), FP8 index query (``index_q_m64_live``), and both
    FP8 and BF16 precision sparse MLA decode readers plus K2 record variants.
    The bundled ``mtp_dspark`` drafter runs outside target bucketed decode graphs
    under ``BucketedTailCapturePolicy::ExactRowOutsideGraph``.
    """
    r = _require_ml4_decode_rows(decode_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import mistral_large4 as ml4
    from b12x.integration.cuteafd.native_dense import compile_swiglu_split_aot
    from b12x.integration.cuteafd.pointwise import compile_bf16_projection_aot

    rope_g = ml4.rope_attention(g)
    index_pages = -(-int(max_context) // int(page_rows))
    kw = g.index_head_dim + g.index_heads
    out = [
        ("norm_live", "norm", {"live_rows": True},
         lambda: ffn.compile_glm_norm_aot(rope_g, live_rows=True)),
        ("index_kw_live", "bf16_projection", {"width": g.hidden, "outputs": kw, "live_rows": True},
         lambda: compile_bf16_projection_aot(width=g.hidden, outputs=kw, live_rows=True)),
        ("router_scores_live", "router_scores", {"live_rows": True},
         lambda: ffn.compile_glm_router_scores_aot(rope_g, live_rows=True)),
        ("expert_input_quant_live", "expert_input_quant", {"live_rows": True},
         lambda: ffn.compile_glm_expert_input_quant_aot(rope_g, live_rows=True)),
    ]
    for inter in sorted({g.dense_inter, g.moe_inter, g.dense_inter // 2, g.moe_inter // 2}):
        out.append((
            f"swiglu_i{inter}_live",
            "swiglu_split",
            {"inter": inter, "live_rows": True},
            lambda i=inter: compile_swiglu_split_aot(inter=i, live_rows=True),
        ))
    kv_entries = {True: [], False: []}
    for rope in (True, False):
        tag = "" if rope else "_nope"
        rp_params = {"rope": rope, "max_rows": r, "live_rows": True}
        rp_entry = (
            f"rank_pack{tag}_m{r}_live",
            "rank_pack",
            rp_params,
            partial(ml4.compile_rank_pack_aot, g, **rp_params),
        )
        mla_params = {"rope": rope, "route": "decode", "max_rows": r, "live_rows": True}
        mla_compile = partial(ml4.compile_sparse_mla_aot, g, rope=rope, route="decode", max_rows=r, live_rows=True)
        mla_entry = (f"sparse_mla{tag}_decode_m{r}_live", "sparse_mla", mla_params, mla_compile)
        out += [
            (f"query_scale{tag}_m{r}_live", "query_scale", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda r=r, rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r, live_rows=True)),
            rp_entry,
            (f"absorb{tag}_m{r}_live", "absorb", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda r=r, rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r, live_rows=True)),
            (f"index_post{tag}_m{r}_live", "index_post", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda r=r, rope=rope: ml4.compile_index_post_aot(g, rope=rope, max_rows=r, live_rows=True)),
            mla_entry,
            (f"sparse_mla{tag}_decode_m{r}_bf16_live", "sparse_mla",
             {**mla_params, "attention_precision": "bf16"},
             partial(mla_compile, precision="bf16")),
        ]
        kv_entries[rope].extend([rp_entry, mla_entry])
    out += [
        (f"values_m{r}_live", "values", {"max_rows": r, "live_rows": True},
         lambda r=r: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r, live_rows=True)),
        (f"index_query_scale_m{r}_live", "query_scale",
         {"rope": False, "heads": g.index_heads, "max_rows": r, "live_rows": True},
         lambda r=r: ml4.compile_query_scale_aot(
             g, rope=False, max_rows=r, heads=g.index_heads, head_dim=g.index_head_dim, live_rows=True
         )),
        (f"index_q_m{r}_live", "index_q",
         {"mode": "decode", "max_rows": r, "fp8_weights": "only", "live_rows": True},
         lambda r=r: ml4.compile_index_q_fp8_aot(g, mode="decode", max_rows=r, live_rows=True)),
        (f"index_layer_norm_m{r}_live", "layer_norm",
         {"width": g.hidden, "max_rows": r, "live_rows": True},
         lambda r=r: ml4.compile_layer_norm_aot(
             width=g.hidden, max_rows=r, eps=g.index_norm_eps, live_rows=True
         )),
        (f"index_topk_decode_m{r}_live", "index_topk",
         {"mode": "decode", "max_rows": r, "max_pages": index_pages, "live_rows": True},
         lambda r=r: _guarded_dsa_topk_compile(
             idx.compile_glm_index_topk_aot,
             rope_g,
             stem=f"index_topk_decode_m{r}_live",
             max_rows=r,
             max_pages=index_pages,
             mode="decode",
             live_rows=True,
         )),
    ]
    variants = []
    for rope in (True, False):
        variants += mla_kv_live_variants(kv_entries[rope], kv_caches, rope=rope)
    return out + variants


def ml4_head_split_live_programs(g, decode_rows: int, kv_caches=("fp8",)):
    """Zero-waste ``*_live`` TP2 head-split Mistral Large 4 decode programs (``ml42_*_live``)."""
    r = _require_ml4_decode_rows(decode_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import mistral_large4 as ml4

    out = []
    kv_entries = {True: [], False: []}
    for rope in (True, False):
        tag = "" if rope else "_nope"
        combined = 2 * g.heads * (g.kv_lora_rank + (g.qk_rope_dim if rope else 0))
        mla_params = {"rope": rope, "route": "decode", "max_rows": r, "live_rows": True}
        mla_compile = partial(ml4.compile_sparse_mla_aot, g, rope=rope, route="decode", max_rows=r, live_rows=True)
        mla_entry = (f"sparse_mla{tag}_decode_m{r}_live", "sparse_mla", mla_params, mla_compile)
        out += [
            (f"query_scale{tag}_m{r}_live", "query_scale", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda r=r, rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r, live_rows=True)),
            (f"absorb{tag}_m{r}_live", "absorb", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda r=r, rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r, live_rows=True)),
            (f"absorb{tag}_context_m{r}_live", "absorb",
             {"rope": rope, "max_rows": r, "query_row": combined, "live_rows": True},
             lambda r=r, rope=rope, c=combined: ml4.compile_kv_b_aot(
                 g, stage="absorb", rope=rope, max_rows=r, query_row=c, live_rows=True
             )),
            mla_entry,
            (f"sparse_mla{tag}_decode_m{r}_bf16_live", "sparse_mla",
             {**mla_params, "attention_precision": "bf16"},
             partial(mla_compile, precision="bf16")),
        ]
        if rope:
            out.append((
                f"query_scale_context_m{r}_live",
                "query_scale",
                {"rope": True, "max_rows": r, "query_row": combined, "live_rows": True},
                lambda r=r, c=combined: ml4.compile_query_scale_aot(
                    g, rope=True, max_rows=r, query_row=c, live_rows=True
                ),
            ))
        kv_entries[rope].append(mla_entry)
    out.append((
        f"values_m{r}_live",
        "values",
        {"max_rows": r, "live_rows": True},
        lambda r=r: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r, live_rows=True),
    ))
    variants = []
    for rope in (True, False):
        variants += mla_kv_live_variants(kv_entries[rope], kv_caches, rope=rope)
    return out + variants


def ml4_context_split_live_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_live`` context-split Mistral Large 4 decode programs (#310 / #347)."""
    r = _require_ml4_decode_rows(decode_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split
    from b12x.integration.cuteafd import mistral_large4 as ml4

    rope_g, nope_g = ml4.rope_attention(g), ml4.nope_attention(g)
    pages = -(-int(max_context) // int(page_rows))
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{r}_live", "scored_index_topk",
         {"max_rows": r, "max_pages": pages, "mode": "decode", "live_rows": True},
         lambda r=r: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot,
             rope_g,
             stem=f"scored_index_topk_decode_m{r}_live",
             scored_logical=True,
             max_rows=r,
             max_pages=pages,
             mode="decode",
             live_rows=True,
         )),
        ("dsa_candidate_merge_live", "dsa_candidate_merge",
         {"topk": g.index_topk, "live_rows": True},
         lambda: split.compile_dsa_candidate_merge_aot(topk=g.index_topk, live_rows=True)),
        ("lse_combine2_live", "lse_combine2",
         {"heads": half, "has_sink": False, "live_rows": True},
         lambda: split.compile_lse_combine2_aot(heads=half, has_sink=False, live_rows=True)),
    ]
    caps = sorted({cap for cap in (1, 8) if cap < r} | {r})
    kv_partials = {True: [], False: []}
    for tag, rope, attention in (("", True, rope_g), ("_nope", False, nope_g)):
        plans = {
            (sms, cap): split.sparse_mla_partial_split_plan(
                attention, max_rows=cap, head_count=half, sm_count=sms
            )
            for sms in (170, 188)
            for cap in caps
        }
        for begin in (0, half):
            for splits in sorted(set(plans.values())):
                served = sorted(key for key, s in plans.items() if s == splits)
                sms_served = sorted({sm for sm, _ in served})
                params = {
                    "max_rows": r,
                    "head_begin": begin,
                    "head_count": half,
                    "num_splits": splits,
                    "device_sm_counts": sms_served,
                    "rope": rope,
                    "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served},
                    "live_rows": True,
                }
                base_compile = partial(
                    split.compile_sparse_mla_partial_aot,
                    attention,
                    max_rows=r,
                    head_begin=begin,
                    head_count=half,
                    num_splits=splits,
                    live_rows=True,
                )
                entry = (
                    f"sparse_mla{tag}_partial_h{begin}_s{splits}_m{r}_live",
                    "sparse_mla_partial",
                    params,
                    base_compile,
                )
                out.append(entry)
                kv_partials[rope].append(entry)
                out.append((
                    f"sparse_mla{tag}_partial_h{begin}_s{splits}_m{r}_bf16_live",
                    "sparse_mla_partial",
                    {**params, "attention_precision": "bf16"},
                    partial(base_compile, precision="bf16"),
                ))
    variants = []
    for rope in (True, False):
        variants += mla_kv_live_variants(kv_partials[rope], kv_caches, rope=rope)
    return out + variants


def ml4_wide_live_decode_programs(
    g,
    decode_rows: int,
    wide_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_m128_live`` Mistral Large 4 decode/verify programs preserving m64 routes (#436)."""
    _require_ml4_decode_rows(decode_rows)
    if int(wide_rows) <= int(decode_rows):
        return []
    r = int(wide_rows)
    if r != _shared.WIDE_DECODE_ROWS:
        raise ValueError(f"Mistral Large 4 wide live decode expects {_shared.WIDE_DECODE_ROWS} rows, got {r}")
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import mistral_large4 as ml4

    rope_g = ml4.rope_attention(g)
    index_pages = -(-int(max_context) // int(page_rows))
    out = [
        (f"router_scores_m{r}_live", "router_scores",
         {"max_rows": r, "skinny_max_rows": r, "live_rows": True},
         lambda: _shared.compile_router_scores_m128(rope_g, name="glm_router_scores", live_rows=True)),
    ]
    kv_entries = {True: [], False: []}
    for rope in (True, False):
        tag = "" if rope else "_nope"
        rp_params = {"rope": rope, "max_rows": r, "live_rows": True}
        rp_entry = (f"rank_pack{tag}_m{r}_live", "rank_pack", rp_params,
                    partial(ml4.compile_rank_pack_aot, g, **rp_params))
        mla_params = {"rope": rope, "route": "decode", "max_rows": r, "plan_capacity_rows": 64, "live_rows": True}
        mla_compile = partial(ml4.compile_sparse_mla_aot, g, rope=rope, route="decode",
                              max_rows=r, plan_capacity_rows=64, live_rows=True)
        mla_entry = (f"sparse_mla{tag}_decode_m{r}_live", "sparse_mla", mla_params, mla_compile)
        out += [
            (f"query_scale{tag}_m{r}_live", "query_scale", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r, live_rows=True)),
            rp_entry,
            (f"absorb{tag}_m{r}_live", "absorb", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r, live_rows=True)),
            (f"index_post{tag}_m{r}_live", "index_post", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda rope=rope: ml4.compile_index_post_aot(g, rope=rope, max_rows=r, live_rows=True)),
            mla_entry,
            (f"sparse_mla{tag}_decode_m{r}_bf16_live", "sparse_mla",
             {**mla_params, "attention_precision": "bf16"},
             partial(mla_compile, precision="bf16")),
        ]
        kv_entries[rope].extend([rp_entry, mla_entry])
    out += [
        (f"values_m{r}_live", "values", {"max_rows": r, "live_rows": True},
         lambda: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r, live_rows=True)),
        (f"index_query_scale_m{r}_live", "query_scale",
         {"rope": False, "heads": g.index_heads, "max_rows": r, "live_rows": True},
         lambda: ml4.compile_query_scale_aot(
             g, rope=False, max_rows=r, heads=g.index_heads, head_dim=g.index_head_dim, live_rows=True)),
        (f"index_q_m{r}_live", "index_q",
         {"mode": "decode", "max_rows": r, "fp8_weights": "only", "decode_gemv_rows": r, "live_rows": True},
         lambda: _shared.compile_ml4_index_q_w8_m128(g, live_rows=True)),
        (f"index_layer_norm_m{r}_live", "layer_norm", {"width": g.hidden, "max_rows": r, "live_rows": True},
         lambda: ml4.compile_layer_norm_aot(width=g.hidden, max_rows=r, eps=g.index_norm_eps, live_rows=True)),
        (f"index_topk_decode_m{r}_live", "index_topk",
         {"mode": "decode", "max_rows": r, "max_pages": index_pages, "live_rows": True},
         lambda: _guarded_dsa_topk_compile(
             idx.compile_glm_index_topk_aot,
             rope_g,
             stem=f"index_topk_decode_m{r}_live",
             max_rows=r,
             max_pages=index_pages,
             mode="decode",
             live_rows=True,
         )),
    ]
    variants = []
    for rope in (True, False):
        variants += mla_kv_live_variants(kv_entries[rope], kv_caches, rope=rope)
    return out + variants


def ml4_head_split_wide_live_programs(g, decode_rows: int, wide_rows: int, kv_caches=("fp8",)):
    """Zero-waste ``*_m128_live`` TP2 head-split Mistral Large 4 decode programs (``ml42_*_m128_live``)."""
    _require_ml4_decode_rows(decode_rows)
    if int(wide_rows) <= int(decode_rows):
        return []
    r = int(wide_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import mistral_large4 as ml4

    out = []
    kv_entries = {True: [], False: []}
    for rope in (True, False):
        tag = "" if rope else "_nope"
        combined = 2 * g.heads * (g.kv_lora_rank + (g.qk_rope_dim if rope else 0))
        mla_params = {"rope": rope, "route": "decode", "max_rows": r, "plan_capacity_rows": 64, "live_rows": True}
        mla_compile = partial(ml4.compile_sparse_mla_aot, g, rope=rope, route="decode",
                              max_rows=r, plan_capacity_rows=64, live_rows=True)
        mla_entry = (f"sparse_mla{tag}_decode_m{r}_live", "sparse_mla", mla_params, mla_compile)
        out += [
            (f"query_scale{tag}_m{r}_live", "query_scale", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda rope=rope: ml4.compile_query_scale_aot(g, rope=rope, max_rows=r, live_rows=True)),
            (f"absorb{tag}_m{r}_live", "absorb", {"rope": rope, "max_rows": r, "live_rows": True},
             lambda rope=rope: ml4.compile_kv_b_aot(g, stage="absorb", rope=rope, max_rows=r, live_rows=True)),
            (f"absorb{tag}_context_m{r}_live", "absorb",
             {"rope": rope, "max_rows": r, "query_row": combined, "live_rows": True},
             lambda rope=rope, c=combined: ml4.compile_kv_b_aot(
                 g, stage="absorb", rope=rope, max_rows=r, query_row=c, live_rows=True)),
            mla_entry,
            (f"sparse_mla{tag}_decode_m{r}_bf16_live", "sparse_mla",
             {**mla_params, "attention_precision": "bf16"},
             partial(mla_compile, precision="bf16")),
        ]
        if rope:
            out.append((
                f"query_scale_context_m{r}_live",
                "query_scale",
                {"rope": True, "max_rows": r, "query_row": combined, "live_rows": True},
                lambda c=combined: ml4.compile_query_scale_aot(
                    g, rope=True, max_rows=r, query_row=c, live_rows=True),
            ))
        kv_entries[rope].append(mla_entry)
    out.append((
        f"values_m{r}_live",
        "values",
        {"max_rows": r, "live_rows": True},
        lambda: ml4.compile_kv_b_aot(g, stage="values", rope=True, max_rows=r, live_rows=True),
    ))
    variants = []
    for rope in (True, False):
        variants += mla_kv_live_variants(kv_entries[rope], kv_caches, rope=rope)
    return out + variants


def ml4_context_split_wide_live_programs(
    g,
    decode_rows: int,
    wide_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_m128_live`` context-split Mistral Large 4 decode programs preserving m64 split plans."""
    _require_ml4_decode_rows(decode_rows)
    if int(wide_rows) <= int(decode_rows):
        return []
    r = int(wide_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split
    from b12x.integration.cuteafd import mistral_large4 as ml4

    rope_g, nope_g = ml4.rope_attention(g), ml4.nope_attention(g)
    pages = -(-int(max_context) // int(page_rows))
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{r}_live", "scored_index_topk",
         {"max_rows": r, "max_pages": pages, "mode": "decode", "live_rows": True},
         lambda: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot,
             rope_g,
             stem=f"scored_index_topk_decode_m{r}_live",
             scored_logical=True,
             max_rows=r,
             max_pages=pages,
             mode="decode",
             live_rows=True,
         )),
    ]
    kv_partials = {True: [], False: []}
    for tag, rope, attention in (("", True, rope_g), ("_nope", False, nope_g)):
        plans = _shared.context_split_partial_plans(attention, r, half)
        for begin in (0, half):
            for splits in sorted(set(plans.values())):
                served = sorted(key for key, s in plans.items() if s == splits)
                sms_served = sorted({sm for sm, _ in served})
                params = {
                    "max_rows": r,
                    "head_begin": begin,
                    "head_count": half,
                    "num_splits": splits,
                    "device_sm_counts": sms_served,
                    "rope": rope,
                    "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served},
                    "live_rows": True,
                }
                base_compile = partial(
                    split.compile_sparse_mla_partial_aot,
                    attention,
                    max_rows=r,
                    head_begin=begin,
                    head_count=half,
                    num_splits=splits,
                    live_rows=True,
                )
                entry = (
                    f"sparse_mla{tag}_partial_h{begin}_s{splits}_m{r}_live",
                    "sparse_mla_partial",
                    params,
                    base_compile,
                )
                out.append(entry)
                kv_partials[rope].append(entry)
                out.append((
                    f"sparse_mla{tag}_partial_h{begin}_s{splits}_m{r}_bf16_live",
                    "sparse_mla_partial",
                    {**params, "attention_precision": "bf16"},
                    partial(base_compile, precision="bf16"),
                ))
    variants = []
    for rope in (True, False):
        variants += mla_kv_live_variants(kv_partials[rope], kv_caches, rope=rope)
    return out + variants


def ml4_shared_live_selector(*, wants_dense: bool):
    """Select exact-row shared programs (``native_attention``, ``draft_bf16``,
    ``dense_trellis_k6``) that Mistral Large 4 bucketed decode graphs launch (#309 / #315).

    Matches ``dense_trellis_k6`` by geometry rather than stem prefix so ML4 shapes
    canonicalized under ``glm`` (e.g. ``(6144, 640, 1)``, ``(6144, 6144, 1)``,
    ``(6144, 12288, 1)``) still emit their K6 live twins. Includes both RoPE
    (``(6144, 576)``) and NoPE (``(6144, 512)``) BF16 ``kv_a`` projections and
    excludes ``ml4_lm_head`` (``ExactRowOutsideGraph``).
    """
    import export_b12x_dense_trellis_k6_aot as dense_aot

    body = [item for item in dense_aot.shapes_for(("ml4",)) if item[2] not in dense_aot.F32_OUTPUTS]
    fp8_shapes = {(item[2], item[1]) for item in body if not item[0].startswith("ml4_kv_a")}
    bf16_shapes = {(item[1], item[2]) for item in body} | {(6144, 576)}
    trellis_geoms = {(item[1], item[2], item[3], dense_aot._bits(item)) for item in body}
    trellis_inputs = {item[1] for item in body}
    trellis_outputs = {(item[2], dense_aot.output_dtype(item[1], item[2], item[3])) for item in body}

    def select(entry) -> bool:
        family, suffix, op, params, _ = entry
        if family == "native_attention" and op == "attention_projection":
            match = _shared.NATIVE_FP8_SUFFIX.fullmatch(suffix)
            return (
                match is not None
                and int(match.group(3)) in (64, _shared.WIDE_DECODE_ROWS)
                and (int(match.group(1)), int(match.group(2))) in fp8_shapes
            )
        if family == "draft_bf16" and op == "bf16_projection":
            match = _shared.DRAFT_BF16_SUFFIX.fullmatch(suffix)
            return match is not None and (int(match.group(1)), int(match.group(2))) in bf16_shapes
        if wants_dense and family == "dense_trellis_k6":
            if op == "trellis_linear":
                return (
                    params["input_features"],
                    params["output_features"],
                    params.get("sharded_side", 1),
                    params.get("bits", 6),
                ) in trellis_geoms
            if op == "trellis_input":
                return params["features"] in trellis_inputs
            if op == "trellis_output":
                return (params["features"], params["output_dtype"]) in trellis_outputs
        return False

    return select


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append Mistral Large 4 (``ml4`` + ``ml42``) and shared ``*_live`` decode programs."""
    geometries = ctx.geometries
    wants_ml4_body = "ml4" in geometries
    wants_dense = "dense_trellis_k6" in geometries and "ml4" in ctx.dense_families
    wants_native_attn = "native_attention" in geometries
    if not wants_ml4_body and not wants_dense and not wants_native_attn:
        return
    decode_rows = _require_ml4_decode_rows(ctx.decode_rows) if wants_ml4_body else ctx.decode_rows
    _bootstrap_pinned_sparkinfer()
    if wants_ml4_body:
        from b12x.integration.cuteafd.mistral_large4 import ML4, ML4_TP2

        extent = ctx.geometry_context("ml4", ctx.max_context)
        kv_caches = ctx.kv_caches.get("ml4", ("fp8",))
        work += [
            ("ml4", *item)
            for item in ml4_live_decode_programs(
                ML4, decode_rows, extent, kv_caches, page_rows=ctx.page_rows
            )
        ]
        work += [
            ("ml42", *item)
            for item in ml4_head_split_live_programs(ML4_TP2, decode_rows, kv_caches)
        ]
        if ctx.context_split == "on":
            work += [
                ("ml4", *item)
                for item in ml4_context_split_live_programs(
                    ML4, decode_rows, extent, kv_caches, page_rows=ctx.page_rows
                )
            ]
        wide_rows = _shared.WIDE_DECODE_ROWS
        work += [
            ("ml4", *item)
            for item in ml4_wide_live_decode_programs(
                ML4, decode_rows, wide_rows, extent, kv_caches, page_rows=ctx.page_rows
            )
        ]
        work += [
            ("ml42", *item)
            for item in ml4_head_split_wide_live_programs(ML4_TP2, decode_rows, wide_rows, kv_caches)
        ]
        if ctx.context_split == "on":
            work += [
                ("ml4", *item)
                for item in ml4_context_split_wide_live_programs(
                    ML4, decode_rows, wide_rows, extent, kv_caches, page_rows=ctx.page_rows
                )
            ]
    _shared.append_live_twins(work, ml4_shared_live_selector(wants_dense=wants_dense))
