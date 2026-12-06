"""Zero-waste ``*_live`` decode programs for MiniMax M3 (#321).

The twins of the MiniMax MXFP8 dense programs already in the worklist
(``export_b12x_exlr8_dense_aot.minimax_programs``): every ``dense_mxfp8``
GEMM and ``dense_mxfp8_quant`` quantizer, installed as
``exlr8_dense_{suffix}_live``. A twin keeps the exact program's operands plus a
trailing ``live_rows_ptr``, its scalars and its geometry plus ``live_rows: true``
(``validate_live_twin`` in cuteafd-ffi). The bucket ``rows`` scalar still picks
the record layout; ``*live_rows_ptr`` routes the split decode / prefill kernels by
the live count and masks padded rows, so a live row keeps the bits of an
exact-row launch (sparkinfer #371). Router select, the BF16 and BF16/F32 adds and
the F32 -> BF16 narrow are native CUDA in ``libcuteafd_native.so`` and need no export.
"""

from __future__ import annotations

from functools import partial

from live_programs import LiveExportContext

LIVE_OPS = frozenset({"dense_mxfp8", "dense_mxfp8_quant"})


def compile_dense_mxfp8_live(**params):
    from live_programs._shared import _bootstrap_pinned_sparkinfer
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.dense_mxfp8 import compile_dense_mxfp8_aot
    return compile_dense_mxfp8_aot(**params)


def compile_dense_mxfp8_quant_live(**params):
    from live_programs._shared import _bootstrap_pinned_sparkinfer
    _bootstrap_pinned_sparkinfer()
    from b12x.integration.cuteafd.dense_mxfp8 import compile_dense_mxfp8_quant_aot
    return compile_dense_mxfp8_quant_aot(**params)


def minimax_live_twins(work) -> list:
    """Live twins of the worklist's MiniMax MXFP8 entries, in worklist order, deduplicated."""
    work = list(work)
    existing = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, _factory in work:
        if family != "minimax" or op not in LIVE_OPS or params.get("live_rows") or suffix.endswith("_live"):
            continue
        twin = (family, f"{suffix}_live")
        if twin in existing:
            continue
        existing.add(twin)
        live_params = {**params, "live_rows": True}
        build = compile_dense_mxfp8_live if op == "dense_mxfp8" else compile_dense_mxfp8_quant_live
        out.append((family, twin[1], op, live_params, partial(build, **live_params)))
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append MiniMax ``*_live`` MXFP8 twins when the minimax geometry is exported."""
    if "minimax" not in ctx.geometries:
        return
    work += minimax_live_twins(work)
