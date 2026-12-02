"""Native SM120 programs for the LiquidAI/LFM3-1.7B-NVFP4 coordinator."""
from functools import partial


def programs(decode_rows, prefill_rows):
    from b12x.integration.cuteafd import lfm3, media, pointwise, rope
    from b12x.integration.cuteafd.fp8_moe import GEOMETRIES, compile_fp8_moe_aot
    import torch

    capacity = max(decode_rows, prefill_rows)
    result = []

    def add(label, op, function, **kwargs):
        result.append((label, op, {"max_rows": capacity}, partial(function, **kwargs)))

    add("rope_tables", "rope_tables", rope.compile_rope_tables_aot, rotary_span=128)
    add("rms", "rms_norm", pointwise.compile_affine_norm_aot, width=2048, eps=1e-5,
        input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True)
    add("residual", "residual", media.compile_bf16_residual_add_aot, width=2048)
    projections = set()
    head_norms = set()
    for world in (1, 2):
        kv_heads, heads = 4 // world, 16 // world
        channels, kv_width = 2048 // world, kv_heads * 128
        # The embedding rows also serve as the output matrix on each rank.
        projections.update(((2048, 3 * channels), (channels, 2048), (2048, channels),
                            (2048, kv_width), (2048, heads), (2048, 128000 // world)))
        add(f"tp{world}_embed", "embedding", lfm3.compile_embedding, vocab=128000 // world)
        add(f"tp{world}_conv", "conv", lfm3.compile_short_conv, channels=channels, max_rows=capacity)
        add(f"tp{world}_gate", "head_gate", pointwise.compile_head_gate_aot, heads=heads, dim=128)
        add(f"tp{world}_ffn", "ffn", compile_fp8_moe_aot,
            g=GEOMETRIES["lfm3_dense_nvfp4"].with_tp(world), route="stream", max_rows=capacity, wire=False)
        head_norms.update((heads, kv_heads))
        for fmt in ("bf16", "fp8", "i8", "i8:i4", "i4"):
            tag = fmt.replace(":", "_")
            add(f"tp{world}_pack_{tag}", "kv_pack", lfm3.compile_kv_pack, kv_heads=kv_heads, fmt=fmt)
            add(f"tp{world}_full_{tag}", "gqa", lfm3.compile_gqa, kv_heads=kv_heads, fmt=fmt, max_rows=capacity)
            if fmt in ("bf16", "fp8", "i8"):
                add(f"tp{world}_swa_{tag}", "swa", lfm3.compile_gqa,
                    kv_heads=kv_heads, fmt=fmt, max_rows=capacity, sliding=True)
    for heads in sorted(head_norms):
        add(f"norm_h{heads}", "head_rms_norm", pointwise.compile_affine_norm_aot, width=128, heads=heads,
            eps=1e-5, input_dtype=torch.bfloat16, parameter_dtype=torch.bfloat16, round_normalized_before_weight=True)
        for pairs in (32, 64):
            add(f"rope_h{heads}_p{pairs}", "rotary", lfm3.compile_rotary, heads=heads, active_pairs=pairs)
    for width, outputs in sorted(projections):
        add(f"linear_{width}_{outputs}", "linear", pointwise.compile_bf16_projection_aot,
            width=width, outputs=outputs)
    return result
