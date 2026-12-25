"""Opt-in global BMS candidates for the Inkling Small and Mini target owners.

Only private global BMS prefill uses the bounded split queue.
"""
import dataclasses
from functools import partial
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
import _pinned_sparkinfer  # noqa: F401

FORMATS = ("i4m", "i8:i4m")


def programs(family, decode_rows, prefill_rows):
    import torch
    from b12x.integration import cuteafd as c
    from b12x.integration.cuteafd import inkling2_attention as a
    from b12x.integration.cuteafd.inkling2_glue import compile_inkling2_kv_pack_aot
    from importlib import import_module
    cache = import_module("b12x.attention._shared.gqa_int_cache")

    if not set(FORMATS).issubset(getattr(cache, "GQA_BMS_FORMATS", ())):
        return []
    if family not in ("inkling2", "inkling2_mini"):
        raise ValueError(f"not an Inkling BMS family: {family}")
    # On a BMS-capable pin a partial set is an export error, not silent fallback.
    seal = a.compile_inkling2_bms_seal_aot
    seal_rows = a.compile_inkling2_bms_seal_from_launch_rows_aot
    g = c.INKLING2_SMALL if family == "inkling2" else c.INKLING2_MINI
    work = []

    def add(stem, op, fn, params, *args):
        metadata = {k: str(v).removeprefix("torch.") if isinstance(v, torch.dtype) else v
                    for k, v in params.items()}
        work.append((family, stem, op, metadata, partial(fn, *args, **params)))

    for parts in ((1, 2) if family == "inkling2" else (1,)):
        owner = dataclasses.replace(g, heads=24, kv_heads=4) if parts == 2 else g
        tp = "_tp2" if parts == 2 else ""
        for fmt in FORMATS:
            tag = fmt.replace(":", "_")
            for dtype, precision in ((torch.bfloat16, "bf16"), (torch.float32, "f32")):
                add(f"kv_pack_{tag}_{precision}_v2{tp}", "kv_pack", compile_inkling2_kv_pack_aot,
                    dict(heads=owner.kv_heads, dim=128, input_dtype=dtype,
                         max_rows=prefill_rows, kv_format=fmt))
            for route, rows in (("decode", decode_rows), ("prefill", prefill_rows),
                                *((("decode", 128),) if decode_rows < 128 else ())):
                params = dict(kind="global", route=route, max_rows=rows, kv_format=fmt)
                if route == "prefill":
                    params["split_prefill"] = True
                add(f"global_attention_{route}_{tag}_v2_m{rows}{tp}", "attention",
                    a.compile_inkling2_attention_aot, params, owner)
            for stem, fn in (("bms_seal_kv", seal), ("bms_seal_from_kv", seal_rows)):
                name = f"{stem}_{tag}{tp}"
                add(name, stem, fn, dict(kv_format=fmt, name=f"{family}_{name}"), owner)
    return work
