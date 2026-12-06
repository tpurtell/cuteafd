"""Zero-waste ``*_live`` Step-5 decode section programs (#319, #300 W2).

Opt-in only (``--live-rows step5``): default exports are unchanged. For each
Step-5 geometry (``step5`` 64 heads, ``step52`` the two-GPU head split) this
appends the ``*_live`` twin of every program a bucketed decode section launches
(norms, rope norms, BF16 projections, pointwise joins, region scores and
selection, selected-GQA readers, router weights and the expert input quant),
built by the same compiler with the same arguments plus ``live_rows=True``
(``export_b12x_step5_aot.builders(..., live=True)``), and the shared #309 twins
of its native FP8 and BF16 projections and its non-fused K6 trellis chain
(``_shared.append_live_twins``).

Section programs only: KV plane packers and cache commits run in eager
staging, rope tables at load, and the final norm and MTP projection in the
eager head and predictor, so none of them has a twin.
"""

from __future__ import annotations

from pathlib import Path
import sys

from live_programs import LiveExportContext
from live_programs._shared import append_live_twins

GEOMETRIES = {"step5": 64, "step52": 32}
GROUPS = ("pointwise", "projections", "attention", "metadata", "native")
# Programs no bucketed section launches (eager staging, head and predictor).
EAGER = frozenset({"pack_fp8_kv_plane", "sliding_commit", "region_commit", "final_norm", "mtp_eh"})
# Native FP8 [N, K] and BF16 O [K, N] shapes, and K6 trellis (K, N, side) geometries,
# of the target layers (``export_b12x_dense_trellis_k6_aot.STEP5_SHAPES`` without MTP
# or the vocabulary head).
FP8_SHAPES = frozenset({(4096, 12288), (4096, 6144), (12288, 4096), (6144, 4096), (768, 4096),
                        (384, 4096), (1536, 4096), (4096, 1536), (13824, 4096), (4096, 13824),
                        (4096, 8192)})
DRAFT_O_SHAPES = frozenset({(12288, 4096), (6144, 4096)})
TRELLIS_GEOMETRIES = frozenset({(4096, 12288, 1), (4096, 6144, 1), (4096, 768, 1), (4096, 384, 1),
                                (12288, 4096, 1), (6144, 4096, 2), (4096, 1536, 1), (1536, 4096, 1),
                                (4096, 13824, 1), (13824, 4096, 1)})


def _exporter():
    aot = str(Path(__file__).resolve().parents[1])
    if aot not in sys.path:
        sys.path.insert(0, aot)
    import export_b12x_step5_aot
    return export_b12x_step5_aot


def step5_live_programs(heads: int, max_rows: int, max_context: int, *, p3c_k3_kv: bool = False) -> list:
    """``(suffix, op, params, build)`` twins of the exact ``programs(heads, max_rows, max_context)``."""
    step5 = _exporter()
    capacity = (max_context + 7) // 8
    maximum = (max_rows + 14) // 8
    out = []
    for group in GROUPS:
        for name, build in step5.builders(heads, group, capacity, maximum, live=True).items():
            if name in EAGER:
                continue
            out.append((f"{name}_live", f"{name}_live", {"max_rows": max_rows, "live_rows": True}, build))
    if p3c_k3_kv:
        out += step5.k3_kv_programs(heads, max_rows, live=True)
    return out


def is_section_projection(entry) -> bool:
    """Whether a shared worklist entry is one of the target sections' native projections."""
    family, suffix, op, params, _factory = entry
    if op == "attention_projection" and family == "native_attention":
        n, _, rest = suffix.removeprefix("n").partition("_k")
        k = rest.partition("_")[0]
        return n.isdigit() and k.isdigit() and (int(n), int(k)) in FP8_SHAPES
    if op == "bf16_projection" and family == "draft_bf16":
        k, _, n = suffix.removeprefix("k").partition("_n")
        n = n.partition("_")[0]
        return k.isdigit() and n.isdigit() and (int(k), int(n)) in DRAFT_O_SHAPES
    if op == "trellis_linear":
        return params.get("bits", 6) == 6 and (
            params["input_features"], params["output_features"], params.get("sharded_side", 1)) in TRELLIS_GEOMETRIES
    if op == "trellis_input":
        return params["features"] in {k for k, _, _ in TRELLIS_GEOMETRIES}
    if op == "trellis_output":
        return params["features"] in {n for _, n, _ in TRELLIS_GEOMETRIES}
    return False


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append the Step-5 section twins for the active Step-5 geometries."""
    active = [name for name in GEOMETRIES if name in ctx.geometries]
    if not active:
        return
    k3 = bool(getattr(ctx.args, "p3c_k3_kv", False))
    for name in active:
        work += [(name, *item) for item in step5_live_programs(
            GEOMETRIES[name], ctx.prefill_rows, ctx.geometry_context(name, ctx.max_context), p3c_k3_kv=k3)]
    append_live_twins(work, is_section_projection)
