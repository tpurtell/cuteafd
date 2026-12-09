"""Decode-layer live exports for the native Qwen4 MoE coordinator."""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

from live_programs import LiveExportContext


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    if "qwen4moe" not in ctx.geometries or ctx.args.context_split_only:
        return
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401
    from b12x.integration.cuteafd.qwen4moe_core import compile_qwen4moe_core, program_inventory

    if (ctx.props.major, ctx.props.minor) != (12, 0):
        raise ValueError("Qwen4 MoE core exports require SM120")
    fixed = {"hc_pre", "hc_post_pre", "hc_post", "ple_fp8", "index_expand"}
    # FP8-only projection twins (opt-in FP8 copies made at load); the FP8 head stays eager.
    FP8_DECODE_STEMS = {"gdn_w8", "gdn_w8in", "gdn_w8out", "attn_projection_w8", "attn_o_w8"}
    for name, (capacity, _) in program_inventory().items():
        op = name.removeprefix("qwen4moe_")
        # Opt-in BMS pages stay exact-row (no *_live twins) so DECODE_GRAPH_BUCKETS=auto stays exact-row.
        if op.startswith("bms_seal") or "_kv_i4m" in op or "_kv_i8_i4m" in op:
            continue
        stem, _, cap = op.rpartition("_m")
        if op not in fixed and not op.startswith("attn_post") and not (
            cap in {"64", "128"}
            and (stem in {"gdn", "attn_projection", "attn_o", "index_topk", *FP8_DECODE_STEMS}
                 or stem.startswith("sparse_gqa"))
        ):
            continue
        suffix = f"{op}_live"
        work.append(("qwen4moe", suffix, suffix, {"max_rows": capacity, "live_rows": True},
                     partial(compile_qwen4moe_core, name, live_rows=True)))
