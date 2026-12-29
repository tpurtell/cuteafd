"""Native SM120 programs for the LiquidAI/LFM3-1.7B-NVFP4 coordinator."""
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer


def manifest_capacities(decode_rows: int, prefill_rows: int) -> dict[str, int]:
    # The standard SM120 role shares the 4096-row programs between prefill and
    # decode. Its head supports 128 rows even when mHC needs a 64-row route.
    # Leave narrower diagnostic builds at their requested capacities.
    if (decode_rows, prefill_rows) == (64, 4096):
        decode_rows = 128
    return {"decode_rows": decode_rows, "prefill_rows": prefill_rows}


def programs(decode_rows, prefill_rows):
    from b12x.integration.cuteafd import lfm3, pointwise, rope
    from b12x.integration.cuteafd.gqa_bms_seal import (
        compile_gqa_bms_seal_aot, compile_gqa_bms_seal_from_launch_rows_aot,
    )
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot

    capacity = max(decode_rows, prefill_rows)
    result = []

    def add(label, op, function, **kwargs):
        result.append((label, op, {"max_rows": capacity}, partial(function, **kwargs)))

    add("rope_tables", "rope_tables", rope.compile_rope_tables_aot, rotary_span=128)
    add("rms_norm", "rms_norm", lfm3.compile_rms_norm, width=2048, eps=1e-5)
    add("post_norm_residual", "post_norm_residual", lfm3.compile_post_norm_residual, width=2048, eps=1e-5)
    add(
        "post_norm_residual_pre_norm",
        "post_norm_residual_pre_norm",
        lfm3.compile_post_norm_residual_pre_norm,
        width=2048,
        eps=1e-5,
    )
    projections = set()
    for world in (1, 2):
        kv_heads, heads = 4 // world, 16 // world
        channels = 2048 // world
        qkvg_width = (heads + 2 * kv_heads) * 128 + heads
        # The embedding rows also serve as the output matrix on each rank.
        projections.update((
            (2048, 3 * channels),
            (channels, 2048),
            (2048, qkvg_width),
            (2048, 128000 // world),
        ))
        add(f"tp{world}_embed", "embedding", lfm3.compile_embedding, vocab=128000 // world)
        add(f"tp{world}_conv", "conv", lfm3.compile_short_conv, channels=channels, max_rows=capacity)
        add(
            f"tp{world}_ffn",
            "ffn",
            compile_fp8_moe_aot,
            g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world),
            route="stream",
            max_rows=capacity,
            wire=False,
        )
        for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4", "i8:i4m", "i4m"):
            tag = fmt.replace(":", "_")
            add(
                f"tp{world}_qkvg_post_full_{tag}",
                "qkvg_post",
                lfm3.compile_qkv_post,
                kv_heads=kv_heads,
                fmt=fmt,
                active_pairs=32,
                with_gate=True,
            )
            add(
                f"tp{world}_full_gated_{tag}",
                "gqa",
                lfm3.compile_gqa_gated,
                kv_heads=kv_heads,
                fmt=fmt,
                max_rows=capacity,
                sliding=False,
            )
            # These are private qualification exports. Public LFM3 admission
            # still refuses BMS; writer/seals form the exact r5 native ABI.
            if fmt in ("i8:i4m", "i4m"):
                for stem, compiler in (
                    ("bms_seal", compile_gqa_bms_seal_aot),
                    ("bms_seal_from", compile_gqa_bms_seal_from_launch_rows_aot),
                ):
                    add(
                        f"tp{world}_{stem}_kv_{tag}", stem, compiler,
                        kv_heads=kv_heads, head_dim=128, kv_format=fmt,
                    )
            if fmt in ("bf16", "fp8", "i8"):
                add(
                    f"tp{world}_qkvg_post_swa_{tag}",
                    "qkvg_post",
                    lfm3.compile_qkv_post,
                    kv_heads=kv_heads,
                    fmt=fmt,
                    active_pairs=64,
                    with_gate=True,
                )
                add(
                    f"tp{world}_swa_gated_{tag}",
                    "swa",
                    lfm3.compile_gqa_gated,
                    kv_heads=kv_heads,
                    fmt=fmt,
                    max_rows=capacity,
                    sliding=True,
                )
    for width, outputs in sorted(projections):
        add(
            f"linear_{width}_{outputs}",
            "linear",
            pointwise.compile_bf16_projection_aot,
            width=width,
            outputs=outputs,
        )
    # For the one card that runs the DFlash2 drafter, after everything else so that no index moves: the convolution
    # of a step whose rows may be rejected, which records them and leaves the histories, and the commit of the rows
    # that are kept.
    add("tp1_conv_spec", "conv_spec", lfm3.compile_short_conv_spec, channels=2048, max_rows=capacity)
    add("tp1_conv_commit", "conv_commit", lfm3.compile_short_conv_commit, channels=2048)
    return result


def draft_bf16_shapes():
    """The BF16 matrices of LiquidAI/LFM3-1.7B-DFlash2 as (inputs, outputs): five taps of 2,048 into 2,048, 16 query
    and 4 KV heads of 128, an MLP of 6,144, convolution kernels for groups of 16, and a selector of rank 256."""
    hidden, heads, kv_heads, head_dim, mlp, taps, group, rank = 2048, 16, 4, 128, 6144, 5, 16, 256
    return ((hidden * taps, hidden), (hidden, (heads + 2 * kv_heads) * head_dim), (hidden, 2 * kv_heads * head_dim),
            (heads * head_dim, hidden), (hidden, 2 * mlp), (mlp, hidden), (hidden, 4 * hidden // group), (hidden, rank))
