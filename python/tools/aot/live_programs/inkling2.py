"""Zero-waste ``*_live`` decode programs for Inkling 2 (Small) (#650).

Namespace ``inkling2`` (``--live-rows inkling2``; opt-in, not in the default
``CUTEAFD_LIVE_ROW_FAMILIES`` until Inkling 2 qualifies): without it Inkling
exports are unchanged. Never Inkling 2 Mini (geometry ``inkling2_mini``).

The twins of every program a bucketed Inkling decode/verify section launches
(``cuteafd-daemon`` ``families/inkling2/live.rs``), already in the worklist from
``export_b12x_dsv4_aot``'s Inkling programs, for one GPU and the two-GPU head split:

- decode attention for every non-BMS record: local ``bf16``/``i8`` and global
  ``bf16``/``fp8``/``i8``/``i8:i4``/``i4`` (the integer entries come from
  ``export_b12x_p3d_k3``), ``m{decode_rows}`` and ``m128``, whole and ``_tp2`` head
  sets (never a prefill route);
- the decode producer stems: F32 clips, gate, value norm, the F32 KV writers of every
  non-BMS record, the BF16 attention-input norm, the one-query residual mix and the router;
- FIR: the strided bank and the replay sinks (``replay`` and ``replay_m128``);
- the expert input quantizer;
- the shared projection twins (``_shared.append_live_twins``): the section's
  ordered-K16 BF16 projections, its native FP8 decode projections and its compact
  trellis cores, never the vocabulary head (eager at exact rows) or the relative-bias
  ``k64_n1024`` projection (its documented exception keeps the exact program).

BMS pages (``i4m``, ``i8:i4m``: their writers, readers and seals) have no twins: those
launches stay exact-row and ``on`` refuses them by name. BF16-input KV writers are
prefill-only and get none either.

A twin is the exact entry's own ``functools.partial`` with ``live_rows=True``: the
exact operands plus a trailing ``live_rows_ptr`` and the same scalars; the bucket
``rows`` still picks every route, ``*live_rows_ptr`` only bounds trip counts, row
skips and masked stores.
"""

from __future__ import annotations

from functools import partial
import re

from live_programs import LiveExportContext
from live_programs._shared import append_live_twins

FAMILY = "inkling2"
# Non-BMS record tags (``kv_format.replace(":", "_")``); BMS ``i4m`` / ``i8_i4m`` never match.
GLOBAL_TAGS = "bf16|fp8|i8|i8_i4|i4"
LOCAL_TAGS = "bf16|i8"
ATTENTION = re.compile(
    rf"^(local_attention_decode_({LOCAL_TAGS})|global_attention_decode_({GLOBAL_TAGS}))_v2_m\d+(_tp2)?$")
FIR = re.compile(r"^conv_(static|dynamic)_h\d+_f32_(strided|replay|replay_m128)$")
PRODUCERS = re.compile(
    r"^(clip_(local|global)_[qr]_f32(_tp2)?|clip_local_k_f32(_tp2)?|gate_h\d+_f32|norm_v_h\d+_d128_f32"
    rf"|kv_pack_({GLOBAL_TAGS})_f32_v2(_tp2)?|norm_h4608_bf16|residual_q1_keep|router_e384_k8)$")
QUANT = "expert_input_quant"
# Section projections: (K, N) of every target BF16 projection a section launches at
# bucket rows, for one and two head parts (``live::section_projections``).
BF16_SHAPES = frozenset(
    shape for parts in (1, 2) for shape in (
        (4608, 6144 // parts), (4608, 768 // parts), (4608, 1024 // parts), (4608, 48 // parts),
        (4608, 32 // parts), (4608, 384), (6144 // parts, 4608)))
# ``export_b12x_dense_trellis_k6_aot.INKLING_SHAPES`` target layers without the vocabulary head.
CORE_SHAPES = frozenset({(4608, 6144, 1), (4608, 3072, 1), (4608, 768, 1), (4608, 384, 1),
                         (4608, 1024, 1), (4608, 512, 1), (6144, 4608, 1), (3072, 4608, 2)})
HEAD_N = frozenset({201088, 100608, 100480})


def decode_entry(family: str, suffix: str, op: str, params: dict) -> bool:
    """Whether an exact Inkling 2 worklist entry has a family live twin."""
    if family != FAMILY or params.get("live_rows") or suffix.endswith("_live"):
        return False
    if op == "attention":
        return params.get("route") == "decode" and ATTENTION.fullmatch(suffix) is not None
    if op in ("convolution_strided", "convolution_replay"):
        return FIR.fullmatch(suffix) is not None
    if op == QUANT:
        return suffix == QUANT
    return PRODUCERS.fullmatch(suffix) is not None


def is_section_projection(entry) -> bool:
    """Whether a shared worklist entry is one of the Inkling sections' projections."""
    family, suffix, op, params, _factory = entry
    if op == "bf16_projection" and family == "draft_bf16":
        match = re.fullmatch(r"k(\d+)_n(\d+)_f32", suffix)
        return match is not None and (int(match.group(1)), int(match.group(2))) in BF16_SHAPES
    if op == "attention_projection" and family == "native_attention":
        match = re.fullmatch(r"n(\d+)_k(\d+)_m64_f32", suffix)
        return (match is not None and int(match.group(1)) not in HEAD_N
                and (int(match.group(2)), int(match.group(1))) in {(k, n) for k, n, _ in CORE_SHAPES})
    if op == "trellis_linear":
        return (params["input_features"], params["output_features"], params.get("sharded_side", 1)) in CORE_SHAPES
    if op == "trellis_input":
        return params["features"] in {k for k, _, _ in CORE_SHAPES}
    if op == "trellis_output":
        return params["features"] in {n for _, n, _ in CORE_SHAPES}
    return False


def _twin_factory(name: str, factory):
    if not isinstance(factory, partial):
        raise ValueError(f"{name}: exact factory is not a partial")
    if "live_rows" in factory.keywords:
        raise ValueError(f"{name}: exact factory already sets live_rows")
    return partial(factory.func, *factory.args, **{**factory.keywords, "live_rows": True})


def inkling2_live_twins(work) -> list:
    """The family ``*_live`` twins of the exact Inkling 2 entries in ``work``, deduplicated."""
    present = {(family, suffix) for family, suffix, *_ in work}
    out = []
    for family, suffix, op, params, factory in work:
        if not decode_entry(family, suffix, op, params) or (family, f"{suffix}_live") in present:
            continue
        present.add((family, f"{suffix}_live"))
        out.append((family, f"{suffix}_live", op, {**params, "live_rows": True},
                    _twin_factory(f"{family}_{suffix}", factory)))
    return out


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    """Append the Inkling 2 section twins when the export carries the ``inkling2`` geometry."""
    if FAMILY not in ctx.geometries:
        return
    work += inkling2_live_twins(work)
    append_live_twins(work, is_section_projection)
