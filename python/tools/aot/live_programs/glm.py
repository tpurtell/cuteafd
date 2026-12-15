"""Zero-waste ``*_live`` decode/verify AOT program definitions for GLM 5.3 (#300 / #315).

Namespace ``glm`` (``--live-rows glm``; in the default ``CUTEAFD_LIVE_ROW_FAMILIES`` since
GLM 5.3 / ML4 qualified in #315).
"""

from __future__ import annotations

import dataclasses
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

GLM_LIVE_DECODE_ROWS = 64


def _require_glm_decode_rows(decode_rows: int) -> int:
    """Reject non-64 decode capacities up front for GLM ``*_live`` exports.

    GLM 5.3 runtime bucket admission looks up fixed ``*_m64_live`` program names across
    body, TP2 head-split, attention stages, and context-split paths; emitting another
    ``_m{N}_live`` capacity produces names runtime preflight can never resolve.
    """
    if isinstance(decode_rows, bool) or int(decode_rows) != GLM_LIVE_DECODE_ROWS:
        raise ValueError(
            f"GLM live decode export requires --decode-rows {GLM_LIVE_DECODE_ROWS} "
            f"(fixed *_m64_live runtime contract), got {decode_rows!r}"
        )
    return GLM_LIVE_DECODE_ROWS


def glm_live_decode_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_live`` GLM 5.3 decode/verify programs (#343 / #315).

    Every program appends the trailing ``live_rows_ptr`` device operand so padded
    bucket rows perform zero wasted compute or KV/index/route writes inside
    bucketed CUDA graphs. ModelOpt per-tensor static W8A8 dense FFN
    (``ffn_i*_pt_m64``) is intentionally excluded because ``#343`` fails closed on
    ``tensor_scales=True`` with ``live_rows=True``.
    """
    r = _require_glm_decode_rows(decode_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glm_attention as attn
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import glm_sparse_mla as mla

    index_pages = -(-int(max_context) // int(page_rows))
    out = [
        ("norm_live", "norm", {"live_rows": True},
         lambda: ffn.compile_glm_norm_aot(g, live_rows=True)),
        ("norm_head_split_live", "norm", {"head_split": True, "live_rows": True},
         lambda: ffn.compile_glm_norm_aot(g, head_split=True, live_rows=True)),
        ("router_scores_live", "router_scores", {"live_rows": True},
         lambda: ffn.compile_glm_router_scores_aot(g, live_rows=True)),
        ("expert_input_quant_live", "expert_input_quant", {"live_rows": True},
         lambda: ffn.compile_glm_expert_input_quant_aot(g, live_rows=True)),
        # FP8 weights (E4M3 + 128x128 FP32 scales; decode GEMV <= 16, W8A16 > 16).
        (f"producer_m{r}_live", "producer", {"max_rows": r, "fp8_only": "decode", "live_rows": True},
         lambda r=r: attn.compile_glm_producer_aot(g, max_rows=r, fp8_only="decode", live_rows=True)),
        (f"index_producer_m{r}_live", "index_producer", {"max_rows": r, "fp8_only": "decode", "live_rows": True},
         lambda r=r: attn.compile_glm_index_producer_aot(g, max_rows=r, fp8_only="decode", live_rows=True)),
        (f"o_m{r}_live", "o", {"max_rows": r, "fp8_only": "decode", "live_rows": True},
         lambda r=r: attn.compile_glm_o_aot(g, max_rows=r, fp8_only="decode", live_rows=True)),
    ]
    for inter in (g.moe_inter, g.dense_inter):
        out.append((
            f"ffn_i{inter}_m{r}_live",
            "ffn",
            {"max_rows": r, "inter": inter, "fp8_only": "decode", "live_rows": True},
            lambda r=r, i=inter: ffn.compile_glm_ffn_aot(
                g, inter=i, max_rows=r, fp8_only="decode", live_rows=True
            ),
        ))
    # BF16 weights (e.g. nvidia/GLM-5.3-NVFP4 attention, indexer, shared experts).
    out += [
        (f"producer_bf16_m{r}_live", "producer", {"max_rows": r, "weights": "bf16", "live_rows": True},
         lambda r=r: attn.compile_glm_producer_aot(g, max_rows=r, live_rows=True)),
        (f"index_producer_bf16_m{r}_live", "index_producer", {"max_rows": r, "weights": "bf16", "live_rows": True},
         lambda r=r: attn.compile_glm_index_producer_aot(g, max_rows=r, live_rows=True)),
        (f"o_bf16_m{r}_live", "o", {"max_rows": r, "weights": "bf16", "live_rows": True},
         lambda r=r: attn.compile_glm_o_aot(g, max_rows=r, live_rows=True)),
    ]
    for inter in dict.fromkeys((g.moe_inter, g.dense_inter)):
        out.append((
            f"ffn_i{inter}_bf16_m{r}_live",
            "ffn",
            {"max_rows": r, "inter": inter, "weights": "bf16", "live_rows": True},
            lambda r=r, i=inter: ffn.compile_glm_ffn_aot(g, inter=i, max_rows=r, live_rows=True),
        ))
    out += [
        (f"index_topk_decode_m{r}_live", "index_topk",
         {"mode": "decode", "max_rows": r, "max_pages": index_pages, "live_rows": True},
         lambda r=r: _guarded_dsa_topk_compile(
             idx.compile_glm_index_topk_aot,
             g,
             stem=f"index_topk_decode_m{r}_live",
             max_rows=r,
             max_pages=index_pages,
             mode="decode",
             live_rows=True,
         )),
        (f"sparse_mla_decode_m{r}_live", "sparse_mla",
         {"route": "decode", "max_rows": r, "live_rows": True},
         lambda r=r, sm_count=None: mla.compile_glm_sparse_mla_aot(
             g, route="decode", max_rows=r, sm_count=sm_count, live_rows=True
         )),
        (f"sparse_mla_decode_m{r}_bf16_live", "sparse_mla",
         {"route": "decode", "max_rows": r, "attention_precision": "bf16", "live_rows": True},
         lambda r=r, sm_count=None: mla.compile_glm_sparse_mla_aot(
             g, route="decode", max_rows=r, sm_count=sm_count, precision="bf16", live_rows=True
         )),
    ]
    # Per-K2 record variants for producers and FP8-base sparse MLA (K2 records have one reader).
    compilers = {"producer": attn.compile_glm_producer_aot, "sparse_mla": mla.compile_glm_sparse_mla_aot}
    kv_base = [
        (
            stem,
            op,
            params,
            partial(
                compilers[op],
                g,
                **{k: v for k, v in params.items() if k != "weights"},
            ),
        )
        for stem, op, params, _ in out
        if op in compilers and "attention_precision" not in params
    ]
    return out + mla_kv_live_variants(kv_base, kv_caches, rope=True)


def glm_head_split_live_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_live`` TP2 head-split GLM 5.3 decode programs (``glm2_*_live``)."""
    r = _require_glm_decode_rows(decode_rows)
    keep = (
        "producer_m",
        "producer_bf16_m",
        "producer_kv",
        "producer_bf16_kv",
        "o_m",
        "o_bf16_m",
        "ffn_i",
        "sparse_mla_",
    )
    return [
        item
        for item in glm_live_decode_programs(
            g, r, max_context, kv_caches, page_rows=page_rows
        )
        if item[0].startswith(keep)
    ]


def glm_stage_live_programs(g, decode_rows: int, kv_caches=("fp8",)):
    """Zero-waste ``*_live`` decode attention & SwiGLU stage programs (``glm[2]_stage_*_live``)."""
    r = _require_glm_decode_rows(decode_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot
    from b12x.integration.cuteafd.native_dense import compile_swiglu_split_aot

    out = []
    for stage in ("rank_pack", "query_rope", "index_post", "absorb", "values"):
        modes = (None, "decode") if stage in ("absorb", "values") else (None,)
        for weights in modes:
            params = dict(stage=stage, max_rows=r, fp8_only=weights, live_rows=True)
            suffix = "_bf16" if weights is None and stage in ("absorb", "values") else ""
            out.append((
                f"{stage}{suffix}_m{r}_live",
                "attention_stage",
                params,
                partial(compile_glm_attention_stage_aot, g, **params),
            ))
    if g.heads == 32:
        for stage in ("query_rope", "absorb"):
            modes = ("decode", None) if stage == "absorb" else (None,)
            for weights in modes:
                params = dict(
                    stage=stage,
                    max_rows=r,
                    query_row=2 * g.heads * g.latent_dim,
                    live_rows=True,
                )
                if stage == "absorb":
                    params["fp8_only"] = weights
                suffix = "_bf16" if stage == "absorb" and weights is None else ""
                out.append((
                    f"{stage}{suffix}_context_m{r}_live",
                    "attention_stage",
                    params,
                    partial(compile_glm_attention_stage_aot, g, **params),
                ))
    for inter in sorted({g.dense_inter, g.moe_inter}):
        params = dict(inter=inter, live_rows=True)
        out.append((
            f"swiglu_i{inter}_live",
            "swiglu_split",
            params,
            partial(compile_swiglu_split_aot, **params),
        ))
    rank_packs = [item for item in out if item[2].get("stage") == "rank_pack"]
    return out + mla_kv_live_variants(rank_packs, kv_caches, rope=True)


def glm_context_split_live_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_live`` context-split GLM 5.3 decode programs (#310 / #347)."""
    r = _require_glm_decode_rows(decode_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split

    pages = -(-int(max_context) // int(page_rows))
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{r}_live", "scored_index_topk",
         {"max_rows": r, "max_pages": pages, "mode": "decode", "live_rows": True},
         lambda r=r: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot,
             g,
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
    plans = {
        (sms, cap): split.sparse_mla_partial_split_plan(
            g, max_rows=cap, head_count=half, sm_count=sms
        )
        for sms in (170, 188)
        for cap in caps
    }
    partials = []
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
                "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served},
                "live_rows": True,
            }
            base_compile = partial(
                split.compile_sparse_mla_partial_aot,
                g,
                max_rows=r,
                head_begin=begin,
                head_count=half,
                num_splits=splits,
                live_rows=True,
            )
            entry = (
                f"sparse_mla_partial_h{begin}_s{splits}_m{r}_live",
                "sparse_mla_partial",
                params,
                base_compile,
            )
            out.append(entry)
            partials.append(entry)
            out.append((
                f"sparse_mla_partial_h{begin}_s{splits}_m{r}_bf16_live",
                "sparse_mla_partial",
                {**params, "attention_precision": "bf16"},
                partial(base_compile, precision="bf16"),
            ))
    return out + mla_kv_live_variants(partials, kv_caches, rope=True)


def glm_wide_live_decode_programs(
    g,
    decode_rows: int,
    wide_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_m128_live`` GLM 5.3 decode/verify programs preserving m64 routes (#436)."""
    _require_glm_decode_rows(decode_rows)
    if int(wide_rows) <= int(decode_rows):
        return []
    r = int(wide_rows)
    if r != _shared.WIDE_DECODE_ROWS:
        raise ValueError(f"GLM wide live decode expects {_shared.WIDE_DECODE_ROWS} rows, got {r}")
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glm_attention as attn
    from b12x.integration.cuteafd import glm_ffn as ffn
    from b12x.integration.cuteafd import glm_indexer as idx
    from b12x.integration.cuteafd import glm_sparse_mla as mla

    index_pages = -(-int(max_context) // int(page_rows))
    out = [
        (f"router_scores_m{r}_live", "router_scores",
         {"max_rows": r, "skinny_max_rows": r, "live_rows": True},
         lambda: _shared.compile_router_scores_m128(g, name="glm_router_scores", live_rows=True)),
        (f"producer_m{r}_live", "producer",
         {"max_rows": r, "fp8_only": "decode", "decode_gemv_rows": r, "live_rows": True},
         lambda: _shared.compile_glm_w8_m128("producer", g, live_rows=True)),
        (f"index_producer_m{r}_live", "index_producer",
         {"max_rows": r, "fp8_only": "decode", "decode_gemv_rows": r, "live_rows": True},
         lambda: _shared.compile_glm_w8_m128("index_producer", g, live_rows=True)),
        (f"o_m{r}_live", "o",
         {"max_rows": r, "fp8_only": "decode", "decode_gemv_rows": r, "live_rows": True},
         lambda: _shared.compile_glm_w8_m128("o", g, live_rows=True)),
    ]
    for inter in (g.moe_inter, g.dense_inter):
        out.append((
            f"ffn_i{inter}_m{r}_live",
            "ffn",
            {"max_rows": r, "inter": inter, "fp8_only": "decode", "decode_gemv_rows": r, "live_rows": True},
            lambda i=inter: _shared.compile_glm_ffn_w8_m128(g, inter=i, live_rows=True),
        ))
    out += [
        (f"producer_bf16_m{r}_live", "producer", {"max_rows": r, "weights": "bf16", "live_rows": True},
         lambda: attn.compile_glm_producer_aot(g, max_rows=r, live_rows=True)),
        (f"index_producer_bf16_m{r}_live", "index_producer", {"max_rows": r, "weights": "bf16", "live_rows": True},
         lambda: attn.compile_glm_index_producer_aot(g, max_rows=r, live_rows=True)),
        (f"o_bf16_m{r}_live", "o", {"max_rows": r, "weights": "bf16", "live_rows": True},
         lambda: attn.compile_glm_o_aot(g, max_rows=r, live_rows=True)),
    ]
    for inter in dict.fromkeys((g.moe_inter, g.dense_inter)):
        out.append((
            f"ffn_i{inter}_bf16_m{r}_live",
            "ffn",
            {"max_rows": r, "inter": inter, "weights": "bf16", "live_rows": True},
            lambda i=inter: ffn.compile_glm_ffn_aot(g, inter=i, max_rows=r, live_rows=True),
        ))
    out += [
        (f"index_topk_decode_m{r}_live", "index_topk",
         {"mode": "decode", "max_rows": r, "max_pages": index_pages, "live_rows": True},
         lambda: _guarded_dsa_topk_compile(
             idx.compile_glm_index_topk_aot,
             g,
             stem=f"index_topk_decode_m{r}_live",
             max_rows=r,
             max_pages=index_pages,
             mode="decode",
             live_rows=True,
         )),
        (f"sparse_mla_decode_m{r}_live", "sparse_mla",
         {"route": "decode", "max_rows": r, "plan_capacity_rows": 64, "live_rows": True},
         lambda sm_count=None: mla.compile_glm_sparse_mla_aot(
             g, route="decode", max_rows=r, plan_capacity_rows=64, sm_count=sm_count, live_rows=True)),
        (f"sparse_mla_decode_m{r}_bf16_live", "sparse_mla",
         {"route": "decode", "max_rows": r, "plan_capacity_rows": 64,
          "attention_precision": "bf16", "live_rows": True},
         lambda sm_count=None: mla.compile_glm_sparse_mla_aot(
             g, route="decode", max_rows=r, plan_capacity_rows=64,
             sm_count=sm_count, precision="bf16", live_rows=True)),
    ]
    kv_base = []
    for stem, op, params, _ in out:
        if op == "producer":
            if params.get("fp8_only") == "decode":
                kv_base.append((stem, op, params, partial(_shared.compile_glm_w8_m128, "producer", g, live_rows=True)))
            else:
                kv_base.append((stem, op, params, partial(attn.compile_glm_producer_aot, g, max_rows=r, live_rows=True)))
        elif op == "sparse_mla" and "attention_precision" not in params:
            kv_base.append((stem, op, params, partial(
                mla.compile_glm_sparse_mla_aot, g, route="decode", max_rows=r, plan_capacity_rows=64, live_rows=True)))
    return out + mla_kv_live_variants(kv_base, kv_caches, rope=True)


def glm_head_split_wide_live_programs(
    g,
    decode_rows: int,
    wide_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_m128_live`` TP2 head-split GLM 5.3 decode programs (``glm2_*_m128_live``)."""
    keep = (
        "producer_m",
        "producer_bf16_m",
        "producer_kv",
        "producer_bf16_kv",
        "o_m",
        "o_bf16_m",
        "ffn_i",
        "sparse_mla_",
    )
    return [
        item for item in glm_wide_live_decode_programs(
            g, decode_rows, wide_rows, max_context, kv_caches, page_rows=page_rows
        )
        if item[0].startswith(keep)
    ]


def glm_stage_wide_live_programs(g, decode_rows: int, wide_rows: int, kv_caches=("fp8",)):
    """Zero-waste ``*_m128_live`` decode attention stage programs (``glm[2]_stage_*_m128_live``)."""
    _require_glm_decode_rows(decode_rows)
    if int(wide_rows) <= int(decode_rows):
        return []
    r = int(wide_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.glm_attention import compile_glm_attention_stage_aot

    out = []
    for stage in ("rank_pack", "query_rope", "index_post", "absorb", "values"):
        modes = (None, "decode") if stage in ("absorb", "values") else (None,)
        for weights in modes:
            params = dict(stage=stage, max_rows=r, fp8_only=weights, live_rows=True)
            suffix = "_bf16" if weights is None and stage in ("absorb", "values") else ""
            out.append((
                f"{stage}{suffix}_m{r}_live",
                "attention_stage",
                params,
                partial(compile_glm_attention_stage_aot, g, **params),
            ))
    if g.heads == 32:
        for stage in ("query_rope", "absorb"):
            modes = ("decode", None) if stage == "absorb" else (None,)
            for weights in modes:
                params = dict(stage=stage, max_rows=r, query_row=2 * g.heads * g.latent_dim, live_rows=True)
                if stage == "absorb":
                    params["fp8_only"] = weights
                suffix = "_bf16" if stage == "absorb" and weights is None else ""
                out.append((
                    f"{stage}{suffix}_context_m{r}_live",
                    "attention_stage",
                    params,
                    partial(compile_glm_attention_stage_aot, g, **params),
                ))
    rank_packs = [item for item in out if item[2].get("stage") == "rank_pack"]
    return out + mla_kv_live_variants(rank_packs, kv_caches, rope=True)


def glm_context_split_wide_live_programs(
    g,
    decode_rows: int,
    wide_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int = 64,
):
    """Zero-waste ``*_m128_live`` context-split GLM 5.3 decode programs preserving m64 split plans."""
    _require_glm_decode_rows(decode_rows)
    if int(wide_rows) <= int(decode_rows):
        return []
    r = int(wide_rows)
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split

    pages = -(-int(max_context) // int(page_rows))
    half = g.heads // 2
    out = [
        (f"scored_index_topk_decode_m{r}_live", "scored_index_topk",
         {"max_rows": r, "max_pages": pages, "mode": "decode", "live_rows": True},
         lambda: _guarded_dsa_topk_compile(
             split.compile_scored_index_topk_aot,
             g,
             stem=f"scored_index_topk_decode_m{r}_live",
             scored_logical=True,
             max_rows=r,
             max_pages=pages,
             mode="decode",
             live_rows=True,
         )),
    ]
    plans = _shared.context_split_partial_plans(g, r, half)
    partials = []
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
                "row_caps": {str(sm): [cap for s2, cap in served if s2 == sm] for sm in sms_served},
                "live_rows": True,
            }
            base_compile = partial(
                split.compile_sparse_mla_partial_aot,
                g,
                max_rows=r,
                head_begin=begin,
                head_count=half,
                num_splits=splits,
                live_rows=True,
            )
            entry = (f"sparse_mla_partial_h{begin}_s{splits}_m{r}_live", "sparse_mla_partial", params, base_compile)
            out.append(entry)
            partials.append(entry)
            out.append((
                f"sparse_mla_partial_h{begin}_s{splits}_m{r}_bf16_live",
                "sparse_mla_partial",
                {**params, "attention_precision": "bf16"},
                partial(base_compile, precision="bf16"),
            ))
    return out + mla_kv_live_variants(partials, kv_caches, rope=True)


def glm_fused_k8_live_programs(*, families=("glm",), max_rows=4096):
    """Zero-waste ``*_live`` fused K8 decode programs for GLM 5.3 ``k8-compact`` cores.

    Mirrors ``export_b12x_dense_trellis_k6_aot.glmf_fused_k8_live_programs`` over
    ``glm``'s fused K8 geometries without editing the shared trellis exporter.
    """
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.trellis_linear import compile_trellis_linear_fused_aot
    import export_b12x_dense_trellis_k6_aot as dense_aot

    built = tuple(f for f in families if f != "ergo")
    glm_keys = {
        dense_aot._key(item)
        for item in dense_aot.shapes_for(("glm",))
        if dense_aot._bits(item) == 8 and item[2] not in dense_aot.F32_OUTPUTS
    }
    shared = dense_aot.shared_codebooks(built)
    result = []
    seen = set()
    fused_rows = min(max_rows, dense_aot.FUSED_K8_MAX_ROWS)
    for item in dense_aot.shapes_for(built):
        if dense_aot._key(item) not in glm_keys:
            continue
        name, k, n, side = item[:4]
        if dense_aot._bits(item) != 8 or (k, n, side) in dense_aot.FUSED_K8_EXCLUDED:
            continue
        fused_odt = "raw_f32" if side == 2 else dense_aot.output_dtype(k, n, side, dense_aot.F32_OUTPUTS)
        for codebook in dense_aot._fused_codebooks(name, shared):
            stem = f"trellis_{name}_{codebook}_k8_fused_live"
            if stem in seen:
                continue
            seen.add(stem)
            params = dict(
                input_features=k,
                output_features=n,
                bits=8,
                codebook=codebook,
                sharded_side=side,
                max_rows=fused_rows,
                input_dtype="bf16",
                output_dtype=fused_odt,
                live_rows=True,
            )
            result.append((
                stem,
                "trellis_linear_fused",
                params,
                partial(compile_trellis_linear_fused_aot, **params),
            ))
    return result


def glm_shared_live_selector(*, wants_dense: bool):
    """Select exact-row shared programs (``native_attention``, ``draft_bf16``,
    ``dense_trellis_k6``) that GLM 5.3 bucketed decode graphs launch (#309 / #315).

    Matches ``dense_trellis_k6`` by geometry rather than stem prefix so shared
    geometries canonicalized under another family still emit their live twins.
    Vocabulary heads (``F32_OUTPUTS``) run outside bucketed graphs
    (``BucketedTailCapturePolicy::ExactRowOutsideGraph``) and are excluded.
    """
    import export_b12x_dense_trellis_k6_aot as dense_aot

    body = [item for item in dense_aot.shapes_for(("glm",)) if item[2] not in dense_aot.F32_OUTPUTS]
    fp8_shapes = {(item[2], item[1]) for item in body}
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
    """Append GLM 5.3 and shared ``*_live`` decode programs for the active geometries."""
    geometries = ctx.geometries
    wants_glm_body = any(g in geometries for g in ("glm", "glm2", "glm_stage", "glm2_stage"))
    wants_dense = "dense_trellis_k6" in geometries and "glm" in ctx.dense_families
    wants_native_attn = "native_attention" in geometries
    if not wants_glm_body and not wants_dense and not wants_native_attn:
        return
    decode_rows = _require_glm_decode_rows(ctx.decode_rows) if wants_glm_body else ctx.decode_rows
    _bootstrap_pinned_sparkinfer()
    if wants_glm_body:
        from b12x.integration.cuteafd import GLM53

        glm2 = dataclasses.replace(
            GLM53,
            name="glm53_tp2",
            heads=GLM53.heads // 2,
            dense_inter=GLM53.dense_inter // 2,
            moe_inter=GLM53.moe_inter // 2,
        )
        if "glm" in geometries:
            work += [
                ("glm", *item)
                for item in glm_live_decode_programs(
                    GLM53,
                    decode_rows,
                    ctx.geometry_context("glm", ctx.max_context),
                    ctx.kv_caches.get("glm", ("fp8",)),
                    page_rows=ctx.page_rows,
                )
            ]
        if "glm2" in geometries:
            work += [
                ("glm2", *item)
                for item in glm_head_split_live_programs(
                    glm2,
                    decode_rows,
                    ctx.geometry_context("glm2", ctx.max_context),
                    ctx.kv_caches.get("glm2", ("fp8",)),
                    page_rows=ctx.page_rows,
                )
            ]
        if "glm_stage" in geometries:
            work += [
                ("glm_stage", *item)
                for item in glm_stage_live_programs(
                    GLM53,
                    decode_rows,
                    ctx.kv_caches.get("glm_stage", ("fp8",)),
                )
            ]
        if "glm2_stage" in geometries:
            work += [
                ("glm2_stage", *item)
                for item in glm_stage_live_programs(
                    glm2,
                    decode_rows,
                    ctx.kv_caches.get("glm2_stage", ("fp8",)),
                )
            ]
        if ctx.context_split == "on" and "glm" in geometries:
            work += [
                ("glm", *item)
                for item in glm_context_split_live_programs(
                    GLM53,
                    decode_rows,
                    ctx.geometry_context("glm", ctx.max_context),
                    ctx.kv_caches.get("glm", ("fp8",)),
                    page_rows=ctx.page_rows,
                )
            ]
        wide_rows = _shared.WIDE_DECODE_ROWS
        if "glm" in geometries:
            work += [
                ("glm", *item)
                for item in glm_wide_live_decode_programs(
                    GLM53, decode_rows, wide_rows,
                    ctx.geometry_context("glm", ctx.max_context),
                    ctx.kv_caches.get("glm", ("fp8",)),
                    page_rows=ctx.page_rows,
                )
            ]
        if "glm2" in geometries:
            work += [
                ("glm2", *item)
                for item in glm_head_split_wide_live_programs(
                    glm2, decode_rows, wide_rows,
                    ctx.geometry_context("glm2", ctx.max_context),
                    ctx.kv_caches.get("glm2", ("fp8",)),
                    page_rows=ctx.page_rows,
                )
            ]
        if "glm_stage" in geometries:
            work += [
                ("glm_stage", *item)
                for item in glm_stage_wide_live_programs(
                    GLM53, decode_rows, wide_rows, ctx.kv_caches.get("glm_stage", ("fp8",)),
                )
            ]
        if "glm2_stage" in geometries:
            work += [
                ("glm2_stage", *item)
                for item in glm_stage_wide_live_programs(
                    glm2, decode_rows, wide_rows, ctx.kv_caches.get("glm2_stage", ("fp8",)),
                )
            ]
        if ctx.context_split == "on" and "glm" in geometries:
            work += [
                ("glm", *item)
                for item in glm_context_split_wide_live_programs(
                    GLM53, decode_rows, wide_rows,
                    ctx.geometry_context("glm", ctx.max_context),
                    ctx.kv_caches.get("glm", ("fp8",)),
                    page_rows=ctx.page_rows,
                )
            ]
    if wants_dense:
        existing = {(family, stem) for family, stem, *_ in work}
        for item in glm_fused_k8_live_programs(families=ctx.dense_families):
            if ("dense_trellis_k6", item[0]) not in existing:
                work.append(("dense_trellis_k6", *item))
                existing.add(("dense_trellis_k6", item[0]))
    _shared.append_live_twins(work, glm_shared_live_selector(wants_dense=wants_dense))
