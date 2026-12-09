"""Private Inkling FP8 SWA reader inventory (#524).

The existing FP8 packers are shared with global attention. No producer,
global reader, i8/BF16 reader or fused Mini BF16 prep is replaced. The
shipping pin still refuses these local reader compilations.
"""
from dataclasses import replace
from functools import partial


def programs(family: str, decode_rows: int = 64, prefill_rows: int = 4096):
    from b12x.integration.cuteafd import INKLING2_MINI, INKLING2_SMALL
    from b12x.integration.cuteafd.inkling2_attention import compile_inkling2_attention_aot

    if family not in ("inkling2", "inkling2_mini"):
        raise ValueError(f"not an Inkling SWA family: {family}")
    if decode_rows not in (64, 128) or prefill_rows != 4096:
        raise ValueError("Inkling FP8 SWA candidate requires m64/m128 decode and m4096 prefill")
    base = INKLING2_SMALL if family == "inkling2" else INKLING2_MINI
    work = []
    for parts in ((1, 2) if family == "inkling2" else (1,)):
        geometry = replace(base, heads=24, kv_heads=4) if parts == 2 else base
        suffix = "_tp2" if parts == 2 else ""
        # Both decode capacities are required in the complete candidate,
        # including Mini's m64 twin when the admitted route is m128.
        for route, rows in (("decode", 64), ("decode", 128), ("prefill", 4096)):
            params = dict(kind="local", route=route, max_rows=rows, kv_format="fp8")
            work.append((family, f"local_attention_{route}_fp8_v2_m{rows}{suffix}",
                         "attention", params, partial(compile_inkling2_attention_aot, geometry, **params)))
    return work
