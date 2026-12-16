"""Zero-waste ``*_live`` decode/verify AOT program definitions for GLM 5.3 Flash (#299/#300)."""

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


def glmf_live_decode_programs(
    g,
    decode_rows: int,
    wide_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int,
):
    """Zero-waste ``*_live`` GLM 5.3 Flash decode/verify programs (#299).

    Every decode program reads ``*live_rows_ptr`` on device so padded rows
    ``live_rows..bucket_rows`` perform zero wasted compute or state writes
    inside bucketed CUDA graphs. Appended after all existing programs so
    legacy program indices remain unchanged.
    """
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import dsv4_mhc as mhc
    from b12x.integration.cuteafd import glm_sparse_mla as mla
    from b12x.integration.cuteafd import glmf

    mg = glmf.mhc_geometry(g)
    pool_pages = -(-max_context // (g.index_kpool * page_rows))
    out = [
        ("mhc_pre_live", "mhc_pre", {"live_rows": True},
         lambda: mhc.compile_dsv4_mhc_pre_aot(mg, live_rows=True)),
        ("mhc_post_live", "mhc_post", {"live_rows": True},
         lambda: mhc.compile_dsv4_mhc_post_aot(mg, live_rows=True)),
        ("head_live", "head", {"live_rows": True},
         lambda: glmf.compile_glmf_head_aot(g, live_rows=True)),
        ("head_fp8_live", "head_fp8", {"live_rows": True},
         lambda: glmf.compile_glmf_head_fp8_aot(g, live_rows=True)),
        ("add_live", "add", {"live_rows": True},
         lambda: glmf.compile_glmf_add_aot(g, live_rows=True)),
        ("router_scores_live", "router_scores", {"live_rows": True},
         lambda: glmf.compile_glmf_router_scores_aot(g, live_rows=True)),
        ("expert_input_quant_live", "expert_input_quant", {"live_rows": True},
         lambda: glmf.compile_glmf_expert_input_quant_aot(g, live_rows=True)),
        ("index_expand_live", "index_expand", {"live_rows": True},
         lambda: glmf.compile_glmf_index_expand_aot(g, live_rows=True)),
        ("index_expand_owned_live", "index_expand", {"live_rows": True, "owned": True},
         lambda: glmf.compile_glmf_index_expand_owned_aot(g, live_rows=True)),
    ]
    caps = [int(decode_rows)]
    if int(wide_rows) > int(decode_rows):
        caps.append(int(wide_rows))
    for r in caps:
        wide = r > int(decode_rows)
        mhc_route = "decode" if wide else None
        mhc_groups = ({"wide_partials_per_cta": 25, "wide_min_rows": 64}
                      if wide or mhc.mhc_post_pre_route(r) == "decode" else {})
        c_extra = {"verify_rows": r} if wide else {}
        c_params = {"replay_rows": r} if wide else {}
        plan_extra = {"plan_capacity_rows": 64} if wide else {}
        w8_128 = r == _shared.WIDE_DECODE_ROWS
        w8_meta = {"decode_gemv_rows": r} if w8_128 else {}
        out += [
            (f"index_producer_m{r}_live", "index_producer", {"max_rows": r, "live_rows": True},
             lambda r=r: glmf.compile_glmf_index_producer_aot(g, max_rows=r, live_rows=True)),
            (f"index_producer_c_m{r}_live", "index_producer",
             {"max_rows": r, "index_cache": "compact", "live_rows": True, **c_params},
             lambda r=r, ce=c_extra: glmf.compile_glmf_index_producer_c_aot(g, max_rows=r, live_rows=True, **ce)),
            (f"index_topk_decode_m{r}_live", "index_topk",
             {"mode": "decode", "max_rows": r, "max_pages": pool_pages, "live_rows": True},
             lambda r=r: _guarded_dsa_topk_compile(
                 glmf.compile_glmf_index_topk_aot, g, stem=f"index_topk_decode_m{r}_live",
                 max_rows=r, max_pages=pool_pages, mode="decode", live_rows=True)),
            (f"mhc_post_pre_m{r}_live", "mhc_post_pre",
             {"max_rows": r, "route": mhc_route, "live_rows": True, **mhc_groups},
             lambda r=r, rt=mhc_route, gr=mhc_groups: mhc.compile_dsv4_mhc_post_pre_aot(
                 mg, max_rows=r, route=rt, live_rows=True, **gr)),
            (f"kda_m{r}_live", "kda",
             {"max_rows": r, "fp8": True, "seq_ctas": 8, "decode_tiles": True, "live_rows": True},
             lambda r=r: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8=True, seq_ctas=8, decode_tiles=True,
                                                   live_rows=True)),
            (f"kda_w8_m{r}_live", "kda", {"max_rows": r, "fp8_only": "decode", "live_rows": True, **w8_meta},
             (lambda: _shared.compile_glmf_kda_w8_m128(g, live_rows=True)) if w8_128
             else (lambda r=r: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode", live_rows=True))),
            (f"kda_s16_m{r}_live", "kda",
             {"max_rows": r, "fp8": True, "state_dtype": "bfloat16", "state_rounding": "window",
              "seq_ctas": 8, "decode_tiles": True, "live_rows": True},
             lambda r=r: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8=True, state_dtype="bfloat16",
                                                   state_rounding="window", seq_ctas=8, decode_tiles=True,
                                                   live_rows=True)),
            (f"kda_w8_s16_m{r}_live", "kda",
             {"max_rows": r, "fp8_only": "decode", "state_dtype": "bfloat16", "state_rounding": "window",
              "live_rows": True, **w8_meta},
             (lambda: _shared.compile_glmf_kda_w8_m128(
                 g, state_dtype="bfloat16", state_rounding="window", live_rows=True)) if w8_128
             else (lambda r=r: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode", state_dtype="bfloat16",
                                                         state_rounding="window", live_rows=True))),
            (f"mla_producer_m{r}_live", "mla_producer",
             {"max_rows": r, "fp8_only": "decode", "live_rows": True, **w8_meta},
             (lambda: _shared.compile_glmf_mla_producer_w8_m128(g, live_rows=True)) if w8_128
             else (lambda r=r: glmf.compile_glmf_mla_producer_aot(g, max_rows=r, fp8_only="decode", live_rows=True))),
            (f"o_m{r}_live", "o", {"max_rows": r, "fp8_only": "decode", "live_rows": True, **w8_meta},
             (lambda: _shared.compile_glmf_o_w8_m128(g, live_rows=True)) if w8_128
             else (lambda r=r: glmf.compile_glmf_o_aot(g, max_rows=r, fp8_only="decode", live_rows=True))),
            (f"sparse_mla_decode_m{r}_live", "sparse_mla",
             {"route": "decode", "max_rows": r, "live_rows": True, **plan_extra},
             lambda r=r, pe=plan_extra, sm_count=None: mla.compile_glm_sparse_mla_aot(
                 g, route="decode", max_rows=r, name="glmf_sparse_mla", fp32_partials=True,
                 sm_count=sm_count, live_rows=True, **pe)),
            (f"sparse_mla_decode_m{r}_bf16_live", "sparse_mla",
             {"route": "decode", "max_rows": r, "attention_precision": "bf16", "live_rows": True, **plan_extra},
             lambda r=r, pe=plan_extra, sm_count=None: mla.compile_glm_sparse_mla_aot(
                 g, route="decode", max_rows=r, name="glmf_sparse_mla", fp32_partials=True,
                 sm_count=sm_count, precision="bf16", live_rows=True, **pe)),
        ]
        for inter in (g.moe_inter, g.dense_inter):
            out.append((f"ffn_i{inter}_m{r}_live", "ffn",
                        {"max_rows": r, "inter": inter, "fp8_only": "decode", "live_rows": True, **w8_meta},
                        (lambda i=inter: _shared.compile_glmf_ffn_w8_m128(g, inter=i, live_rows=True)) if w8_128
                        else (lambda r=r, i=inter: glmf.compile_glmf_ffn_aot(
                            g, inter=i, max_rows=r, fp8_only="decode", live_rows=True))))
    for record in kv_caches:
        if record == "fp8":
            continue
        tag = {"bf16": "kvbf16", "i8": "kvi8", "i4": "kvi4"}[record]
        for r in caps:
            plan_extra = {"plan_capacity_rows": 64} if r > int(decode_rows) else {}
            w8_128 = r == _shared.WIDE_DECODE_ROWS
            w8_meta = {"decode_gemv_rows": r} if w8_128 else {}
            out.append((f"mla_producer_{tag}_m{r}_live", "mla_producer",
                        {"max_rows": r, "fp8_only": "decode", "kv_cache": record, "live_rows": True, **w8_meta},
                        (lambda kv=record: _shared.compile_glmf_mla_producer_w8_m128(
                            g, kv_cache=kv, live_rows=True)) if w8_128
                        else (lambda r=r, kv=record: glmf.compile_glmf_mla_producer_aot(
                            g, max_rows=r, fp8_only="decode", kv_cache=kv, live_rows=True))))
            out.append((f"sparse_mla_decode_{tag}_m{r}_live", "sparse_mla",
                        {"route": "decode", "max_rows": r, "kv_cache": record, "live_rows": True, **plan_extra},
                        lambda r=r, kv=record, pe=plan_extra, sm_count=None: mla.compile_glm_sparse_mla_aot(
                            g, route="decode", max_rows=r, name="glmf_sparse_mla", fp32_partials=True,
                            kv_cache=kv, sm_count=sm_count, live_rows=True, **pe)))
    return out


def glmf_context_split_live_programs(
    g,
    decode_rows: int,
    max_context: int,
    *,
    page_rows: int,
    wide_rows: int = 0,
    kv_caches=("fp8",),
):
    """Zero-waste ``*_live`` context-split decode programs for GLM 5.3 Flash (#299 / #436)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split

    pool_pages = -(-max_context // (g.index_kpool * page_rows))
    k = getattr(g, "index_topk", 2048) // g.index_kpool
    half = g.heads // 2
    caps = [int(decode_rows)]
    if int(wide_rows) > int(decode_rows):
        caps.append(int(wide_rows))
    out = [
        ("dsa_candidate_merge_live", "dsa_candidate_merge",
         {"topk": k, "live_rows": True},
         lambda: split.compile_dsa_candidate_merge_aot(topk=k, live_rows=True)),
        ("lse_combine2_live", "lse_combine2",
         {"heads": half, "has_sink": False, "live_rows": True},
         lambda: split.compile_lse_combine2_aot(heads=half, has_sink=False, live_rows=True)),
    ]
    partials = []
    for r in caps:
        out.append((
            f"scored_index_topk_decode_m{r}_live", "scored_index_topk",
            {"max_rows": r, "max_pages": pool_pages, "mode": "decode", "live_rows": True},
            lambda r=r: _guarded_dsa_topk_compile(
                split.compile_scored_index_topk_aot,
                g, stem=f"scored_index_topk_decode_m{r}_live", scored_logical=True,
                max_rows=r, max_pages=pool_pages, mode="decode", live_rows=True),
        ))
        plans = _shared.context_split_partial_plans(g, r, half)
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
    return out + mla_kv_live_variants(partials, kv_caches, rope=False)


def glmf_head_split_live_programs(
    g,
    decode_rows: int,
    max_context: int,
    kv_caches=("fp8",),
    *,
    page_rows: int,
    wide_rows: int = 0,
):
    """Zero-waste ``*_live`` TP2 head-split GLM 5.3 Flash decode programs (#299 / #436)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import glmf

    keep = ("kda_m", "kda_w8_m", "mla_producer_m", "mla_producer_kv", "o_m", "sparse_mla_", "ffn_i")
    programs = [
        item for item in glmf_live_decode_programs(
            g, decode_rows, wide_rows, max_context, kv_caches, page_rows=page_rows
        )
        if item[0].startswith(keep) and "_s16" not in item[0]
    ]
    programs.append(("add_fp32_live", "add_fp32", {"live_rows": True},
                     lambda: glmf.compile_glmf_add_fp32_aot(g, live_rows=True)))
    programs.append(("join_heads_live", "join", {"half_width": g.kda_width, "live_rows": True},
                     lambda: glmf.compile_glmf_join_aot(g.kda_width, live_rows=True)))
    caps = [int(decode_rows)]
    if int(wide_rows) > int(decode_rows):
        caps.append(int(wide_rows))
    for r in caps:
        w8_128 = r == _shared.WIDE_DECODE_ROWS
        w8_meta = {"decode_gemv_rows": r} if w8_128 else {}
        programs.append((f"kda_w8_norm_m{r}_live", "kda",
                         {"max_rows": r, "fp8_only": "decode", "output_kind": "norm",
                          "live_rows": True, **w8_meta},
                         (lambda: _shared.compile_glmf_kda_w8_m128(g, output_kind="norm", live_rows=True)) if w8_128
                         else (lambda r=r: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode",
                                                                     output_kind="norm", live_rows=True))))
        programs.append((f"kda_w8_f32_m{r}_live", "kda",
                         {"max_rows": r, "fp8_only": "decode", "output_dtype": "float32",
                          "live_rows": True, **w8_meta},
                         (lambda: _shared.compile_glmf_kda_w8_m128(g, output_dtype="float32", live_rows=True)) if w8_128
                         else (lambda r=r: glmf.compile_glmf_kda_aot(g, max_rows=r, fp8_only="decode",
                                                                     output_dtype="float32", live_rows=True))))
    return programs


def glmf_stage_live_programs(g, decode_rows: int, kv_caches=("fp8",)):
    """Zero-waste ``*_live`` decode stage programs for native/trellis GLM 5.3 Flash cores (#299)."""
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.glmf_split import (
        compile_glmf_fp8_linear_aot,
        compile_glmf_fp8_stage_aot,
        compile_glmf_kda_core_aot,
        compile_glmf_projected_index_c_aot,
        compile_glmf_projected_index_keys_aot,
        compile_glmf_projected_kda_aot,
        compile_glmf_stage_aot,
    )

    out = []
    decode_caps = sorted({int(decode_rows)} | ({64} if int(decode_rows) == 128 else set()))
    for rows in decode_caps:
        out.append((f"kda_core_m{rows}_live", "kda_core", {"max_rows": rows, "decode": True, "live_rows": True},
                    partial(compile_glmf_kda_core_aot, g, max_rows=rows, decode=True, live_rows=True)))
        for stage in ("rank_norm", "absorb", "values"):
            out.append((f"{stage}_m{rows}_live", "attention_stage",
                        {"stage": stage, "max_rows": rows, "live_rows": True},
                        partial(compile_glmf_stage_aot, g, stage=stage, max_rows=rows, live_rows=True)))
        for inter in sorted({g.dense_inter, g.moe_inter}):
            out.append((f"swiglu_i{inter}_m{rows}_live", "swiglu_split",
                        {"stage": "swiglu", "max_rows": rows, "inter": inter, "live_rows": True},
                        partial(compile_glmf_stage_aot, g, stage="swiglu", max_rows=rows, inter=inter,
                                live_rows=True)))
        out.append((f"kda_projected_m{rows}_live", "kda_core",
                    {"max_rows": rows, "decode": True, "live_rows": True},
                    partial(compile_glmf_projected_kda_aot, g, max_rows=rows, decode=True, live_rows=True)))
        for stage in ("absorb", "values"):
            out.append((f"{stage}_fp8_m{rows}_live", "attention_stage",
                        {"stage": stage, "max_rows": rows, "mode": "decode", "live_rows": True},
                        partial(compile_glmf_fp8_stage_aot, g, stage=stage, max_rows=rows, mode="decode",
                                live_rows=True)))
        out.append((f"index_projected_c_m{rows}_live", "index_producer",
                    {"max_rows": rows, "verify_rows": rows, "live_rows": True},
                    partial(compile_glmf_projected_index_c_aot, g, max_rows=rows, verify_rows=rows, live_rows=True)))
        out.append((f"index_projected_keys_m{rows}_live", "index_producer",
                    {"max_rows": rows, "live_rows": True},
                    partial(compile_glmf_projected_index_keys_aot, g, max_rows=rows, live_rows=True)))
        shapes = {(g.hidden, g.dense_inter), (g.dense_inter, g.hidden),
                  (g.hidden, g.moe_inter), (g.moe_inter, g.hidden),
                  (g.q_lora_rank, g.heads * g.qk_nope_dim), (g.heads * g.v_head_dim, g.hidden),
                  (g.hidden, g.kda_width), (g.kda_width, g.hidden),
                  (g.hidden, g.q_lora_rank), (g.hidden, g.kv_lora_rank)}
        for k, n in sorted(shapes):
            if rows == _shared.WIDE_DECODE_ROWS:
                params = dict(input_features=k, output_features=n, max_rows=rows, decode=True,
                              decode_gemv_rows=rows, live_rows=True)
                out.append((f"fp8_linear_k{k}_n{n}_m{rows}_live", "attention_projection", params,
                            partial(_shared.compile_glmf_fp8_linear_m128,
                                    input_features=k, output_features=n, live_rows=True)))
            else:
                params = dict(input_features=k, output_features=n, max_rows=rows, decode=True, live_rows=True)
                out.append((f"fp8_linear_k{k}_n{n}_m{rows}_live", "attention_projection", params,
                            partial(compile_glmf_fp8_linear_aot, **params)))
        for record in kv_caches:
            if record == "fp8":
                continue
            tag = {"bf16": "kvbf16", "i8": "kvi8", "i4": "kvi4"}[record]
            out.append((f"rank_norm_{tag}_m{rows}_live", "attention_stage",
                        {"stage": "rank_norm", "max_rows": rows, "kv_cache": record, "live_rows": True},
                        partial(compile_glmf_stage_aot, g, stage="rank_norm", max_rows=rows, kv_cache=record,
                                live_rows=True)))
    return out


def glmf_core_geometries() -> dict[tuple[int, int, int], int]:
    """(K, N, side) -> FITQ input rotation of the body matrices; the LM head runs outside the graphs."""
    from export_b12x_dense_trellis_k6_aot import GLMF_SHAPES, WIDE_INPUTS
    return {(k, n, side): WIDE_INPUTS["glmf"].get(name, 128) for name, k, n, side in GLMF_SHAPES
            if name != "glmf_lm_head"}


def is_core_projection(entry, geometries) -> bool:
    """Whether a shared worklist entry is a program of the BF16 original core or of the non-fused trellis chain."""
    family, suffix, op, params, _factory = entry
    if op == "bf16_projection" and family == "draft_bf16":
        match = _shared.DRAFT_BF16_SUFFIX.fullmatch(suffix)
        return match is not None and match.group(3) is None and \
            (int(match.group(1)), int(match.group(2))) in {(k, n) for k, n, _ in geometries}
    if family != "dense_trellis_k6" or params.get("groups", 1) != 1:
        return False
    if op == "trellis_linear":
        return params.get("bits", 6) in (6, 8) and \
            (params["input_features"], params["output_features"], params.get("sharded_side", 1)) in geometries
    if op == "trellis_input":
        return params["features"] in {k for k, _, _ in geometries}
    return op == "trellis_output" and params["output_dtype"] == "bf16" and \
        params["features"] in {n for _, n, _ in geometries}


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append GLM 5.3 Flash ``*_live`` decode programs for the active geometries."""
    geometries = ctx.geometries
    wants_glmf_body = any(g in geometries for g in ("glmf", "glmf2", "glmf_stage", "glmf2_stage"))
    wants_dense = "dense_trellis_k6" in geometries and "glmf" in ctx.dense_families
    if not wants_glmf_body and not wants_dense:
        return
    _bootstrap_pinned_sparkinfer()
    if wants_glmf_body:
        from b12x.integration.cuteafd import GLM53_FLASH

        glmf2 = dataclasses.replace(
            GLM53_FLASH,
            name="glm53_flash_tp2",
            heads=GLM53_FLASH.heads // 2,
            kda_heads=GLM53_FLASH.kda_heads // 2,
            dense_inter=GLM53_FLASH.dense_inter // 2,
            moe_inter=GLM53_FLASH.moe_inter // 2,
        )
        if "glmf" in geometries:
            work += [("glmf", *item) for item in glmf_live_decode_programs(
                GLM53_FLASH, ctx.decode_rows, ctx.glmf_wide_decode_rows,
                ctx.geometry_context("glmf", ctx.max_context), ctx.kv_caches["glmf"],
                page_rows=ctx.page_rows)]
        if "glmf2" in geometries:
            work += [("glmf2", *item) for item in glmf_head_split_live_programs(
                glmf2, ctx.decode_rows, ctx.geometry_context("glmf2", ctx.max_context),
                ctx.kv_caches["glmf2"], page_rows=ctx.page_rows,
                wide_rows=ctx.glmf_wide_decode_rows)]
        stage_decode_rows = max(ctx.decode_rows, ctx.glmf_wide_decode_rows)
        if "glmf_stage" in geometries:
            work += [("glmf_stage", *item) for item in glmf_stage_live_programs(
                GLM53_FLASH, stage_decode_rows, ctx.kv_caches["glmf_stage"])]
        if "glmf2_stage" in geometries:
            work += [("glmf2_stage", *item) for item in glmf_stage_live_programs(
                glmf2, stage_decode_rows, ctx.kv_caches["glmf2_stage"])
                if not item[0].startswith("rank_norm_")]
            if "glmf_stage" not in geometries:
                work += [("glmf_stage", *item) for item in glmf_stage_live_programs(
                    GLM53_FLASH, stage_decode_rows, ctx.kv_caches["glmf2_stage"])
                    if item[0].startswith("rank_norm_")]
        if ctx.context_split == "on" and "glmf" in geometries:
            work += [("glmf", *item) for item in glmf_context_split_live_programs(
                GLM53_FLASH, ctx.decode_rows, ctx.geometry_context("glmf", ctx.max_context),
                page_rows=ctx.page_rows, wide_rows=ctx.glmf_wide_decode_rows,
                kv_caches=ctx.kv_caches["glmf"])]
    if wants_dense:
        from export_b12x_dense_trellis_k6_aot import glmf_fused_k8_live_programs
        # A shared geometry's fused twin may already come from another namespace
        # (ernie55f twins the union stems it decodes through); export it once.
        existing = {(family, suffix) for family, suffix, *_ in work}
        work += [("dense_trellis_k6", *item) for item in glmf_fused_k8_live_programs(families=ctx.dense_families)
                 if ("dense_trellis_k6", item[0]) not in existing]
    # The non-fused chain of K6 cores and the BF16 projections of the original core (#882). The output
    # twins also serve K-split (`side == 2`) fused K8 projections, whose raw F32 partials are summed
    # over the GPUs before H128/svh egress (`DenseTrellisDispatch::reduce_output_live`, #571).
    geometries = glmf_core_geometries()
    _shared.append_live_twins(
        work,
        lambda entry: is_core_projection(entry, geometries) and (wants_dense or entry[0] == "draft_bf16"),
        wide_inputs=frozenset((k, rotation) for (k, _, _), rotation in geometries.items() if rotation != 128))
