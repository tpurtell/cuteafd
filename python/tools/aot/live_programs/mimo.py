"""Zero-waste MiMo V2.6 Pro decode stages, for one GPU or a head split."""

from dataclasses import replace
from functools import partial
from pathlib import Path
import sys

from . import LiveExportContext


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    if not {"mimop", "mimop2"}.intersection(ctx.geometries):
        return
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401
    from b12x.integration.cuteafd import MIMO_V26_PRO, mimo_attention, mimo_ffn

    g = MIMO_V26_PRO
    geometries = {"mimop": g, "mimop2": replace(
        g, name="mimo_v2_pro_tp2", heads=g.heads // 2, full_kv_heads=g.full_kv_heads // 2,
        swa_kv_heads=g.swa_kv_heads // 2, dense_inter=g.dense_inter // 2)}
    compilers = {
        "norm": mimo_ffn.compile_mimo_norm_aot,
        "router_scores": mimo_ffn.compile_mimo_router_scores_aot,
        "expert_input_quant": mimo_ffn.compile_mimo_expert_input_quant_aot,
        "ffn": mimo_ffn.compile_mimo_ffn_aot,
        "attention": mimo_attention.compile_mimo_attention_aot,
        "qkv_post": mimo_attention.compile_mimo_qkv_post_aot,
        "qkv_projection": mimo_attention.compile_mimo_qkv_projection_aot,
        "o": mimo_attention.compile_mimo_o_aot,
    }
    # Mirror the selected exact program inventory, including optional K3 formats.
    # MTP, draft taps and the vocabulary head run outside capture at exact rows.
    extra = []
    for family, stem, op, params, _ in work:
        if family not in geometries or op not in compilers:
            continue
        if params.get("route") == "prefill" or params.get("fp8_only") == "prefill":
            continue
        if op == "o" and params.get("fp8") is False:
            continue
        kwargs = dict(params, live_rows=True)
        if op == "qkv_post":
            kwargs["max_rows"] = ctx.decode_rows
        extra.append((family, stem + "_live", op, kwargs,
                      partial(compilers[op], geometries[family], **kwargs)))
    work.extend(extra)
