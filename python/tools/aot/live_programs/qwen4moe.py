"""Decode-layer live exports for the native Qwen4 MoE BF16 coordinator (``qwen4moe``)
and one GPU of its two-GPU head split (``qwen4moe2``)."""
from __future__ import annotations

from functools import partial
import inspect
from pathlib import Path
import sys

from live_programs import LiveExportContext

# The compact core's row-generic stages; `gdn_projected_m{64,128}` twin like `gdn_m{64,128}`.
COMPACT_ROW_STAGES = {"attn_pack", "attn_gate", "shared_act", "shared_gate", "mtp_norm"}

# The 8 SM120 two-GPU head-split live decode twins (`qwen4moe_core.head_split_program_inventory(include_live=True)`).
HEAD_SPLIT_LIVE_NAMES = (
    "qwen4moe2_attn_o_m64_live",
    "qwen4moe2_attn_post_c_kv_fp8_live",
    "qwen4moe2_attn_post_c_live",
    "qwen4moe2_attn_projection_m64_live",
    "qwen4moe2_gdn_m64_live",
    "qwen4moe2_shared_live",
    "qwen4moe2_sparse_gqa_kv_fp8_m64_live",
    "qwen4moe2_sparse_gqa_m64_live",
)


def accepts_compact(program_inventory) -> bool:
    """Whether the pinned `qwen4moe_core.program_inventory` offers the opt-in compact seams."""
    return "include_compact" in inspect.signature(program_inventory).parameters


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    if not {"qwen4moe", "qwen4moe2"} & set(ctx.geometries) or ctx.args.context_split_only:
        return
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401
    from b12x.integration.cuteafd import qwen4moe_core

    if (ctx.props.major, ctx.props.minor) != (12, 0):
        raise ValueError("Qwen4 MoE core exports require SM120")
    compile_qwen4moe_core = qwen4moe_core.compile_qwen4moe_core
    if "qwen4moe" in ctx.geometries:
        program_inventory = qwen4moe_core.program_inventory
        fixed = {"hc_pre", "hc_post_pre", "hc_post", "hc_normed", "ple_fp8", "index_expand"}
        # MC compact-core seams (K8/K6 trellis views) ride pins whose inventory accepts them.
        compact = accepts_compact(program_inventory)
        fixed |= COMPACT_ROW_STAGES if compact else set()
        inventory = program_inventory(index_tail=True, **({"include_compact": True} if compact else {}))
        for name, (capacity, _) in inventory.items():
            op = name.removeprefix("qwen4moe_")
            # Opt-in BMS pages stay exact-row (no *_live twins) so DECODE_GRAPH_BUCKETS=auto stays exact-row.
            if op.startswith("bms_seal") or "_kv_i4m" in op or "_kv_i8_i4m" in op:
                continue
            stem, _, cap = op.rpartition("_m")
            if op not in fixed and not op.startswith("attn_post_c") and not (
                cap in {"64", "128"}
                and (stem in {"gdn", "attn_projection", "attn_o", "index_topk", "gdn_projected"}
                     or stem.startswith("sparse_gqa"))
            ):
                continue
            suffix = f"{op}_live"
            work.append(("qwen4moe", suffix, suffix, {"max_rows": capacity, "live_rows": True},
                         partial(compile_qwen4moe_core, name, live_rows=True)))
    if "qwen4moe2" in ctx.geometries:
        if not hasattr(qwen4moe_core, "head_split_program_inventory"):
            raise ValueError("qwen4moe2 live exports require a SparkInfer pin providing qwen4moe_core.head_split_program_inventory")
        hs_inventory = qwen4moe_core.head_split_program_inventory(include_live=True)
        live_entries = {name: spec for name, spec in hs_inventory.items() if name.endswith("_live")}
        missing = [name for name in HEAD_SPLIT_LIVE_NAMES if name not in live_entries]
        extra = sorted(set(live_entries) - set(HEAD_SPLIT_LIVE_NAMES))
        if missing or extra:
            raise ValueError(f"qwen4moe2 live inventory mismatch: missing={missing}, extra={extra}")
        for name, (capacity, _) in live_entries.items():
            suffix = name.removeprefix("qwen4moe2_")
            base_name = name.removesuffix("_live")
            work.append(("qwen4moe2", suffix, suffix, {"max_rows": capacity, "live_rows": True},
                         partial(compile_qwen4moe_core, base_name, live_rows=True)))
