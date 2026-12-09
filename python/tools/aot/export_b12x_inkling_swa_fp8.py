"""Private Inkling FP8 SWA reader inventory (#524).

The existing FP8 packers are shared with global attention. No producer,
global reader, i8/BF16 reader or fused Mini BF16 prep is replaced. The
native pin supports these readers, but the public runtime remains disabled.
"""
from dataclasses import replace
from functools import partial
import os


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


def append_private_readers(work, geometries, decode_rows, prefill_rows, capability,
                           *, context_only=False, selected=None, mode="ON"):
    """Append a complete qualification inventory, never a partial native role."""
    if os.environ.get("CUTEAFD_BUILD_KIND", "development") != "development":
        raise ValueError("private Inkling FP8 SWA requires a development build")
    if capability != (12, 0) or context_only or selected is not None:
        raise ValueError("private Inkling FP8 SWA requires the complete SM120 program union")
    if mode == "MINI":
        if set(geometries) != {"inkling2_mini", "expert_reply"}:
            raise ValueError("private MINI FP8 SWA requires the exact Mini coordinator geometry union")
        families, count = ("inkling2_mini",), 3
    elif mode == "ON":
        if not {"inkling2", "inkling2_mini"}.issubset(geometries):
            raise ValueError("private Inkling FP8 SWA requires both Small and Mini")
        families, count = ("inkling2", "inkling2_mini"), 9
    else:
        raise ValueError("unknown private Inkling FP8 SWA mode")
    readers = [entry for family in families
               for entry in programs(family, decode_rows, prefill_rows)]
    existing = {(entry[0], entry[1]) for entry in work}
    keys = {(entry[0], entry[1]) for entry in readers}
    if len(readers) != count or len(keys) != count or keys & existing:
        raise ValueError(f"private Inkling FP8 SWA reader inventory is not {count} additive names")
    return work + readers
