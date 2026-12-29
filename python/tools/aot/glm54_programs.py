"""GLM 5.4 (``glm_loop``) coordinator programs: attention, indexer, loop and router, for one card
(family ``glm54``) and a card's share of a two-card split (``glm54_tp2``).

The engine runs only these, the encoded core matrices (``dense_trellis_k6``) and the shared BF16
projections, so nothing here takes matrix weights except the ``kv_b`` halves and the router, all
BF16. ``compile_*`` calls take ``live_rows`` for the ``*_live`` twins of the decode programs.
"""
from __future__ import annotations

import dataclasses
from functools import partial

from live_programs import _shared

FAMILIES = ("glm54", "glm54_tp2")
DECODE_ROWS = 64
PAGE_ROWS = 64
# Two cards: the parts a row's selection is attended in. The rounding of the partial sums depends
# on it, so a build has one count for both attention widths, every card and every row capacity.
PARTIAL_SPLITS = 12


def geometries(family: str) -> dict:
    """``{"": geometry, "loop_": geometry}``: attention over one bank, and over both."""
    from b12x.integration.cuteafd._common import GLM54, GLM54_LOOP

    if family not in FAMILIES:
        raise ValueError(f"GLM 5.4 program families are {', '.join(FAMILIES)}, not {family}")
    banks = {"": GLM54, "loop_": GLM54_LOOP}
    if family == "glm54":
        return banks
    return {bank: dataclasses.replace(g, name=f"{g.name}_tp2", heads=g.heads // 2, dense_inter=g.dense_inter // 2,
                                      moe_inter=g.moe_inter // 2) for bank, g in banks.items()}


def bf16_shapes(family: str) -> set:
    """``(K, N, output)`` of the core and indexer matrices of one card, as shared ``draft_bf16``
    projections. On two cards ``o`` and ``down`` may be exact BF16 ordered-K16 partials."""
    g, whole = geometries(family)[""], family == "glm54"
    h, q, inters = g.hidden, g.q_lora_rank, (g.dense_inter, g.moe_inter)
    o_outputs = ("bf16",) if whole else ("bf16", "f32")
    return {(h, q, "bf16"), (h, g.latent_dim, "bf16"), (q, g.heads * g.qk_head_dim, "bf16"),
            *((g.heads * g.v_head_dim, h, out) for out in o_outputs),
            (q, g.index_heads * g.index_head_dim, "bf16"),
            (h, g.index_head_dim + g.index_heads, "bf16"), (h, g.index_heads, "bf16"),
            *((h, inter, "bf16") for inter in inters), *((inter, h, "bf16") for inter in inters)}


def _topk(compile_, g, **kwargs):
    import _dsa_topk_guard

    return _dsa_topk_guard.guarded_dsa_topk_compile(compile_, g, **kwargs)


def programs(family: str, decode_rows: int, prefill_rows: int, max_context: int, records, *,
             context_split: bool, live: bool = False) -> list:
    """``(stem suffix, op, params, thunk)`` of one family. ``records``: ``(stem tag, kv_cache)`` of
    each KV record, FP8's tag being empty. ``live``: the ``*_live`` twins, which prefill has none of."""
    if decode_rows != DECODE_ROWS:
        raise ValueError(f"GLM 5.4 exports decode programs of {DECODE_ROWS} and {_shared.WIDE_DECODE_ROWS} rows; "
                         f"--decode-rows must be {DECODE_ROWS}, not {decode_rows}")
    _shared._bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd import context_split as split
    from b12x.integration.cuteafd import glm54, glm_attention, glm_ffn, glm_indexer, glm_sparse_mla
    from b12x.integration.cuteafd.native_dense import compile_swiglu_split_aot

    banks = geometries(family)
    g, whole = banks[""], family == "glm54"
    wide = _shared.WIDE_DECODE_ROWS
    pages = -(-max_context // PAGE_ROWS)
    decode = (decode_rows, wide)
    modes = [("decode", rows) for rows in decode] + ([] if live else [("prefill", prefill_rows)])
    out = []

    def add(stem, op, params, compile_, /, *args, **fixed):
        extra = {"live_rows": True} if live else {}
        out.append((stem + ("_live" if live else ""), op, {**params, **extra},
                    partial(compile_, *args, **fixed, **extra)))

    def bms(kernel):
        return kernel.startswith("i4m")

    def written(mode, rows):
        """The records with a program of ``rows``: BMS pages take 64 rows a step and no graphs."""
        return [(tag, kernel) for tag, kernel in records
                if not bms(kernel) or not (live or (mode == "decode" and rows > decode_rows))]

    def kv(kernel):
        return {} if kernel == "fp8" else {"kv_cache": kernel}

    if whole:
        add("mrope_rows", "mrope_rows", {}, glm54.compile_glm54_mrope_rows_aot)
        add("loop_indices", "loop_indices", {}, glm54.compile_glm54_loop_indices_aot, banks["loop_"])
        for suffix, params in (("", {}), ("_head_split", {"head_split": True})):
            add(f"loop_boundary{suffix}", "loop_boundary", params, glm54.compile_glm54_loop_boundary_aot, g, **params)
            add(f"norm{suffix}", "norm", params, glm_ffn.compile_glm_norm_aot, g, **params)
        add("router_scores", "router_scores", {}, glm_ffn.compile_glm_router_scores_aot, g)
        add(f"router_scores_m{wide}", "router_scores", {"max_rows": wide, "skinny_max_rows": wide},
            _shared.compile_router_scores_m128, g, name="glm_router_scores")
        # The FP8 rows of the routed experts, on this card's and the other one alike.
        add("expert_input_quant", "expert_input_quant", {}, glm_ffn.compile_glm_expert_input_quant_aot, g)
    for inter in (g.dense_inter, g.moe_inter):
        add(f"stage_swiglu_i{inter}", "swiglu_split", {"inter": inter}, compile_swiglu_split_aot, inter=inter)
    for mode, rows in modes:
        def stage(name, stage_, tag="", **params):
            params = dict(stage=stage_, max_rows=rows, **params)
            add(f"stage_{name}{tag}_m{rows}", "attention_stage", params,
                glm_attention.compile_glm_attention_stage_aot, g, **params)

        for tag, kernel in written(mode, rows):
            stage("rank_pack", "rank_pack", tag, **kv(kernel))
        # Both cards need a decode row's whole query, so each writes its heads into the combined row.
        combined = {} if whole or mode == "prefill" else {"query_row": 2 * g.heads * g.latent_dim}
        context = "_context" if combined else ""
        stage(f"query_rope{context}", "query_rope", **combined)
        stage(f"absorb_bf16{context}", "absorb", **combined)
        stage("values_bf16", "values")
        if whole:
            stage("index_post", "index_post")
            stem = f"index_topk_{mode}_m{rows}"
            params = dict(mode=mode, max_rows=rows, max_pages=pages)
            add(stem, "index_topk", params, _topk, glm_indexer.compile_glm_index_topk_aot, g,
                stem=stem + ("_live" if live else ""), **params)
        if whole or mode == "prefill":
            for bank, bank_g in banks.items():
                for tag, kernel in written(mode, rows):
                    params = dict(route=mode, max_rows=rows, **({"plan_capacity_rows": decode_rows} if rows == wide else {}),
                                  **kv(kernel))
                    add(f"{bank}sparse_mla_{mode}{tag}_m{rows}", "sparse_mla", params,
                        glm_sparse_mla.compile_glm_sparse_mla_aot, bank_g, **params)
    if whole and context_split:
        half = g.heads // 2
        add("dsa_candidate_merge", "dsa_candidate_merge", {"topk": g.index_topk},
            split.compile_dsa_candidate_merge_aot, topk=g.index_topk)
        add("lse_combine2", "lse_combine2", {"heads": half, "has_sink": False},
            split.compile_lse_combine2_aot, heads=half, has_sink=False)
        for rows in decode:
            stem = f"scored_index_topk_decode_m{rows}"
            params = dict(max_rows=rows, max_pages=pages, mode="decode")
            add(stem, "scored_index_topk", params, _topk, split.compile_scored_index_topk_aot, g,
                stem=stem + ("_live" if live else ""), scored_logical=True, **params)
            for bank, bank_g in banks.items():
                for begin in (0, half):
                    for tag, kernel in written("decode", rows):
                        params = dict(max_rows=rows, head_begin=begin, head_count=half, num_splits=PARTIAL_SPLITS,
                                      **kv(kernel))
                        add(f"{bank}sparse_mla_partial_h{begin}_s{PARTIAL_SPLITS}{tag}_m{rows}", "sparse_mla_partial",
                            params, split.compile_sparse_mla_partial_aot, bank_g, **params)
        if not live:
            layout = dict(row_bytes=128, page_rows=PAGE_ROWS, page_bytes=PAGE_ROWS * 132)
            add("paged_staging_gather_index", "paged_staging_gather", layout,
                split.compile_paged_staging_gather_aot, **layout)
            for tag, kernel in records:
                if kernel == "fp8":
                    layout = dict(row_bytes=g.record_bytes, page_rows=g.page_rows, page_bytes=g.kv_page_bytes)
                    add("paged_staging_gather_kv", "paged_staging_gather", layout,
                        split.compile_paged_staging_gather_aot, **layout)
                else:
                    add(f"paged_staging_gather_kv{tag}", "paged_staging_gather",
                        {"page_rows": PAGE_ROWS, "kv_cache": kernel}, split.compile_mla_paged_staging_gather_aot,
                        kv_cache=kernel, rope_dim=64, page_rows=PAGE_ROWS)
    return out
