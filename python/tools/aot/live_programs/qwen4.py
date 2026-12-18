"""Live FlashNext target-layer programs for bucketed decode and verify: the whole model's (``qwen4``)
and one GPU's of its two-GPU head split (``qwen42``)."""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

from live_programs import LiveExportContext


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    if not {"qwen4", "qwen42"} & set(ctx.geometries) or ctx.args.context_split_only:
        return
    tools_lib = str(Path(__file__).resolve().parents[2] / "lib")
    if tools_lib not in sys.path:
        sys.path.insert(0, tools_lib)
    import _pinned_sparkinfer  # noqa: F401
    from b12x.integration.cuteafd import QWEN38_FLASH_NEXT as geometry, qwen4
    from b12x.integration.cuteafd import qwen4_attention as attention
    from b12x.integration.cuteafd import qwen4_gdn as gdn
    from b12x.integration.cuteafd import qwen4_index_tail as index_tail

    def add(name, op, compile_fn, family="qwen4", geometry=geometry, **kwargs):
        params = {**kwargs, "live_rows": True}
        work.append((family, f"{name}_live", op, params, partial(compile_fn, geometry, **params)))

    formats = (("bf16", ""), ("fp8", "_kv_fp8"))
    if "qwen42" in ctx.geometries:
        from b12x.integration.cuteafd._common import qwen4_tp2_half

        half = partial(add, family="qwen42", geometry=qwen4_tp2_half())
        rows = ctx.decode_rows
        half(f"gdn_m{rows}", "gdn", gdn.compile_qwen4_gdn_aot, max_rows=rows, output_dtype="float32")
        half(f"attn_projection_m{rows}", "attn_projection", attention.compile_qwen4_attn_projection_aot, max_rows=rows)
        half(f"attn_o_m{rows}", "attn_o", attention.compile_qwen4_attn_o_aot, max_rows=rows, output_dtype="float32")
        for fmt, tag in formats:
            half(f"attn_post_c{tag}", "attn_post_c", index_tail.compile_qwen4_attn_post_c_aot,
                 max_rows=ctx.prefill_rows, kv_format=fmt)
            half(f"sparse_gqa{tag}_m{rows}", "sparse_gqa", attention.compile_qwen4_sparse_gqa_aot,
                 max_rows=rows, kv_format=fmt, route="decode")
    if "qwen4" not in ctx.geometries:
        return
    for op in ("hc_pre", "hc_post_pre", "hc_post"):
        add(op, op, getattr(qwen4, f"compile_qwen4_{op}_aot"))
    for fp8, tag in ((False, "bf16"), (True, "fp8")):
        add(f"ple_{tag}", "ple", qwen4.compile_qwen4_ple_aot, fp8=fp8)
        add(f"ple_{tag}_decode", "ple", qwen4.compile_qwen4_ple_aot, fp8=fp8, fixed_decode=True)
    add("index_expand", "index_expand", attention.compile_qwen4_index_expand_aot)
    for fmt, tag in formats:
        add(f"attn_post_c{tag}", "attn_post_c", index_tail.compile_qwen4_attn_post_c_aot,
            max_rows=ctx.prefill_rows, kv_format=fmt)

    for rows in dict.fromkeys((ctx.decode_rows, 128)):
        for op, compile_fn in (("gdn", gdn.compile_qwen4_gdn_aot),
                               ("attn_projection", attention.compile_qwen4_attn_projection_aot),
                               ("attn_o", attention.compile_qwen4_attn_o_aot)):
            options = {"decode": True} if op == "gdn" and rows > 64 else {}
            add(f"{op}_m{rows}", op, compile_fn, max_rows=rows, **options)
            add(f"{op}_w8_m{rows}", op, compile_fn, max_rows=rows, fp8_only="decode")
        add(f"index_topk_m{rows}", "index_topk", attention.compile_qwen4_index_topk_aot,
            max_rows=rows, max_context=ctx.geometry_context("qwen4", ctx.max_context))
        for fmt, tag in formats:
            add(f"sparse_gqa{tag}_m{rows}", "sparse_gqa", attention.compile_qwen4_sparse_gqa_aot,
                max_rows=rows, kv_format=fmt, route="decode")
