"""Decode/verify entries for HY4 and HY4-Flash, including TP2 and integer KV records."""

from functools import partial

# Prefixes include the concrete DSA/SWA format and TP head partition. Each
# selected compiler belongs to the exact export, including its record layout.
_RECORD_OPS = (
    "mla_rank_norm_pack_", "mla_dsa_decode_", "mla_dsa_partial_", "mla_swa_decode_",
    "mla_q_absorb_", "mla_sink_gate_uv_",
)
_OPS = frozenset("""
    ihc_pre ihc_post ihc_post_pre engram_head_norm engram_gate_add
    indexer_query_rope indexer_pool_group indexer_score_groups indexer_topk_expand
    indexer_scored_topk indexer_merge_expand_owned index_post index_topk_decode
    scored_index_topk_decode dsa_candidate_merge lse_combine2 mla_gate_uv_dsa
    post_silu_split_dense post_silu_split_shared rms_norm_3072 rms_norm_128 rms_norm_6144
    route_weights router expert_input_quant q_a kv_a q_b_dsa q_b_swa linear_gate_dsa linear_gate_swa
    o_proj_dsa o_proj_swa indexer_wq_b indexer_wk indexer_weights engram_key
    engram_value latent_down latent_up dense_gate_up dense_down shared_gate_up shared_down
""".split())


def _twinned(name, params):
    """Decode-row target programs with a live sibling. BMS pages (``i4m`` records, opt-in)
    and the ``*_m128`` wide decode exports have none: live buckets stop at 64 rows and a
    BMS launch keeps exact rows."""
    if name.endswith("_live") or name.endswith("_m128") or name.startswith("mla_bms_"):
        return False
    if str(params.get("kv_cache", "")).startswith("i4m"):
        return False
    return name in _OPS or name.startswith(_RECORD_OPS)


def append_target_work(work, ctx, family):
    """Add live siblings only for selected target geometries and installed records."""
    selected = set(ctx.geometries).intersection((family, family + "2"))
    additions = [
        (family, name + "_live", op, {**params, "live_rows": True}, partial(compile_, live_rows=True))
        for family, name, op, params, compile_ in work
        if family in selected and _twinned(name, params)
    ]
    work.extend(additions)

    if not selected and not ("dense_trellis_k6" in ctx.geometries and family in ctx.dense_families):
        return
    if not any(entry[0] in ("native_attention", "dense_trellis_k6") for entry in work):
        return
    from export_b12x_dense_trellis_k6_aot import HY4F_SHAPES, HY4_SHAPES
    from ._shared import NATIVE_FP8_SUFFIX, append_live_twins

    # Shapes can share another family's canonical export stem. Match by
    # geometry so mixed-family kits bind whichever stem the exporter retained.
    table = HY4_SHAPES if family == "hy4" else HY4F_SHAPES
    shapes = {(k, n, side) for name, k, n, side in table
              if name.startswith(tuple(family + "_" + op for op in ("q_", "kv_a", "gate_", "o_", "dense_", "shared_")))}
    inputs = {k for k, _, _ in shapes}
    outputs = {n for _, n, _ in shapes}
    fp8 = {(k, n) for k, n, _ in shapes}

    def projection(entry):
        kind, suffix, op, params, _ = entry
        if kind == "native_attention":
            match = NATIVE_FP8_SUFFIX.fullmatch(suffix)
            return bool(match and (int(match[2]), int(match[1])) in fp8)
        if kind != "dense_trellis_k6" or params.get("groups", 1) != 1:
            return False
        if op == "trellis_input":
            return params["features"] in inputs
        if op == "trellis_output":
            return params["features"] in outputs
        # Hy4-flash also has FITQ 2.0 cores (#1159). Hy4 has none: a FITQ core at one of its geometries is another
        # family's, whose own namespace twins it.
        codebook = str(params.get("codebook"))
        return ((codebook == "mul1" or family == "hy4f" and codebook.startswith("fitq_"))
                and (params.get("input_features"), params.get("output_features"), params.get("sharded_side")) in shapes)

    append_live_twins(work, projection)
    existing = {(kind, suffix) for kind, suffix, *_ in work}
    fused = [(kind, suffix + "_live", op, {**params, "live_rows": True}, partial(build, live_rows=True))
             for kind, suffix, op, params, build in work
             if op == "trellis_linear_fused" and not params.get("live_rows")
             and projection((kind, suffix, op, params, build)) and (kind, suffix + "_live") not in existing]
    work.extend(fused)
