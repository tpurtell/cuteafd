"""Candidate-only K3 target cache programs; no changes to shipping worklists."""

import dataclasses
import inspect
from functools import partial

INTEGER_FORMATS = ("i8", "i8:i4", "i4")
FAMILIES = ("qwen4", "inkling2", "inkling2_mini", "minimax")


def require_p3d_k3(geometries):
    """Refuse incomplete/pre-K3 pins for the selected candidate families."""
    selected = set(geometries).intersection(FAMILIES)
    if not selected:
        return
    try:
        from b12x.attention._shared.gqa_int_cache import GQA_INT_FORMATS, SWA_INT_FORMATS
        from b12x.integration import cuteafd as c
        ok = GQA_INT_FORMATS == INTEGER_FORMATS and SWA_INT_FORMATS == ("i8",)
        if "qwen4" in selected:
            ok = ok and all(c.QWEN38_FLASH_NEXT.kv_record_bytes(fmt) > 0
                            for fmt in INTEGER_FORMATS)
        if selected.intersection(("inkling2", "inkling2_mini")):
            from b12x.integration.cuteafd.inkling2_attention import record_bytes
            owners = (getattr(c, symbol) for name, symbol in
                      (("inkling2", "INKLING2_SMALL"), ("inkling2_mini", "INKLING2_MINI"))
                      if name in selected)
            ok = ok and all(record_bytes(g, fmt) > 0 for g in owners for fmt in INTEGER_FORMATS)
        if "minimax" in selected:
            from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
            from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot
            ok = ok and all("kv_format" in inspect.signature(fn).parameters
                            for fn in (compile_minimax_kv_pack_aot, compile_minimax_attention_aot))
    except (ImportError, AttributeError, TypeError, ValueError):
        ok = False
    if not ok:
        raise SystemExit("--p3d-k3-kv needs the K3 kernels in the verified sparkinfer pin")


def programs(geometries, decode_rows, prefill_rows):
    """Append target writers/readers for the selected families, with legacy row bounds."""
    from b12x.integration import cuteafd as c

    work = []

    def add(family, stem, op, compiler, params, *positional):
        metadata = dict(params)
        work.append((family, stem, op, metadata, partial(compiler, *positional, **params)))

    for family in FAMILIES:
        if family not in geometries:
            continue
        if family == "qwen4":
            from b12x.integration.cuteafd import qwen4_attention as a
            for fmt in INTEGER_FORMATS:
                tag = fmt.replace(":", "_")
                add(family, f"attn_post_kv_{tag}", "attn_post", a.compile_qwen4_attn_post_aot,
                    dict(max_rows=prefill_rows, kv_format=fmt), c.QWEN38_FLASH_NEXT)
                routes = [("decode", decode_rows), ("prefill", prefill_rows)]
                if 128 not in (decode_rows, prefill_rows):
                    routes.append(("decode", 128))
                for route, rows in routes:
                    add(family, f"sparse_gqa_kv_{tag}_m{rows}", "sparse_gqa",
                        a.compile_qwen4_sparse_gqa_aot,
                        dict(max_rows=rows, kv_format=fmt, route=route), c.QWEN38_FLASH_NEXT)
        elif family in ("inkling2", "inkling2_mini"):
            import torch
            from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot
            from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot
            g = c.INKLING2_SMALL if family == "inkling2" else c.INKLING2_MINI
            parts = (1, 2) if family == "inkling2" else (1,)
            for part in parts:
                owner = dataclasses.replace(g, heads=24, kv_heads=4) if part == 2 else g
                suffix = "_tp2" if part == 2 else ""
                routes = [("decode", decode_rows), ("prefill", prefill_rows)]
                if decode_rows < 128:
                    routes.append(("decode", 128))
                for kind, formats in (("global", INTEGER_FORMATS), ("local", ("i8",))):
                    for fmt in formats:
                        tag = fmt.replace(":", "_")
                        for route, rows in routes:
                            add(family, f"{kind}_attention_{route}_{tag}_v2_m{rows}{suffix}", "attention",
                                compile_inkling2_attention_aot,
                                dict(kind=kind, route=route, max_rows=rows, kv_format=fmt), owner)
                for fmt in INTEGER_FORMATS:
                    for dtype, dtype_tag in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
                        tag = fmt.replace(":", "_")
                        params = dict(heads=owner.kv_heads, dim=128, input_dtype=dtype,
                                      max_rows=prefill_rows, kv_format=fmt)
                        add(family, f"kv_pack_{tag}_{dtype_tag}_v2{suffix}", "kv_pack",
                            compile_inkling2_kv_pack_aot, params)
                        work[-1][3]["input_dtype"] = str(dtype).removeprefix("torch.")
        else:
            from b12x.integration.cuteafd.minimax import compile_minimax_kv_pack_aot
            from b12x.integration.cuteafd.minimax_attention import compile_minimax_attention_aot
            for fmt in INTEGER_FORMATS:
                tag = fmt.replace(":", "_")
                for qh, kvh, suffix in ((64, 4, ""), (32, 2, "_h32")):
                    pack_suffix = "_h2" if kvh == 2 else ""
                    add(family, f"kv_pack{pack_suffix}_kv_{tag}", "minimax_kv_pack",
                        compile_minimax_kv_pack_aot, dict(heads=kvh, kv_format=fmt))
                    work[-1][3]["max_rows"] = prefill_rows
                    for mode, rows in (("decode", decode_rows), ("extend", prefill_rows)):
                        add(family, f"attention_{mode}{suffix}_kv_{tag}", "minimax_attention",
                            compile_minimax_attention_aot,
                            dict(max_rows=rows, max_batch=decode_rows, mode=mode,
                                 query_heads=qh, kv_heads=kvh, kv_format=fmt))
                    if decode_rows < 128:
                        add(family, f"attention_decode{suffix}_kv_{tag}_m128", "minimax_attention",
                            compile_minimax_attention_aot,
                            dict(max_rows=128, max_batch=128, mode="decode",
                                 query_heads=qh, kv_heads=kvh, kv_format=fmt))
    return work
