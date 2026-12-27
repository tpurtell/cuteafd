#!/usr/bin/env python3
"""Offline 4-arm route-trace replay simulator for CuteAFD v11 RTX Expert Paging (#1520).

Implements Step 1 of #1520 (design.md §4.1-§4.2, §6.1, §6.3) and supports Claude's #1523
GLM-5.3-Flash multi-minute recording schema out of the box:
  - Arm 1 (`static_max`): largest deterministic fixed fill (priority layers first, bottom-up, 0 swaps).
  - Arm 2 (`static_small`): smaller deterministic fixed fill (budget sensitivity / K_stage headroom, 0 swaps).
  - Arm 3 (`adaptive_per_layer`): immutable whole-pinned layers P + per-layer dynamic quota (<= 511 local
    slots/layer; zero b12x SLOT_ABI_VERSION=1 change) with dual-EWMA utility, hysteresis, hold time,
    net-benefit throttle, K_stage staging, epoch retirement delay, and real per-wave pull budget.
  - Arm 4 (`adaptive_global`): immutable whole-pinned layers P + globally pooled dynamic slots across
    L - P remote layers (models SLOT_ABI_VERSION=2 if global pooling meaningfully beats Arm 3).

Clock modes (`--clock steps|simulated|recording`, default `steps`):
  - `steps` (default): drives EWMA decay, hold time, and throttle strictly by decode step count
    (immune to slow all-Spark recording wall-clock timestamps and inter-turn user pauses).
  - `simulated`: drives EWMA/hold by each arm's simulated served-step latency.
  - `recording`: drives EWMA/hold by raw recording timestamps from the trace file.

Prefill handling (v1 unmasked contract):
  - Prefill waves (including `> 64`-row `rows_per_expert` / `expert_rows` summaries) are parsed cleanly
    and evaluated against live residency without triggering masked RTX splits or pull gaps: full layers
    (`resident_count == E`) skip the Spark wave, partial layers run a full unmasked Spark wave.

Pure Python stdlib (numpy optional for .npz; built-in stdlib NPY/NPZ reader/writer included).
"""
from __future__ import annotations

import argparse
import array
import ast
import bisect
import gzip
import json
import math
import random
import struct
import sys
import zipfile
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024
MAX_V1_LOCAL_SLOTS = 511
BINARY_MAGIC = b"EXRT0001"
BINARY_HEADER_STRUCT = struct.Struct("<8sIIII")  # magic, version, num_waves, num_experts, topk
BINARY_WAVE_STRUCT = struct.Struct("<IIHHd")     # step_idx, layer_id, batch_rows, topk, ts_ms
DEFAULT_PASS_BAR_PCT = 3.0
SHORT_TRACE_WARNING_S = 60.0
DECODE_KINDS = frozenset({"decode", "mtp_verify", "verify", "benchmark"})


@dataclass(frozen=True)
class CostModel:
    """Per-wave hit-to-time cost model (microseconds).

    - Full-layer resident (`resident_count == E`): skips Spark wave completely (`0 us` Spark RTT/compute);
      pays only local RTX compute `t_rtx_base_us + t_rtx_per_expert_us * D`.
    - Partial-layer (`0 < resident_count < E`):
        * If `d_cold == 0` and `skip_zero_cold_wave` is True: skips Spark wave (`t_rtx_hot + t_split_combine_us`).
        * Otherwise (`d_cold > 0`):
            T_spark = t_wave_rtt_us + t_spark_per_cold_expert_us * d_cold
            T_rtx   = t_rtx_base_us + t_rtx_per_expert_us * d_hot   (if d_hot > 0 else 0)
            T_moe   = max(T_spark, T_rtx) + (t_split_combine_us if d_hot > 0 else 0)
            + T_spark * (pull_overhead_pct / 100.0) if pull bytes transferred on this Spark wave.
    - Every wave also incurs `t_non_moe_per_layer_us` (attention, indexer, router, shared FFN, norms)
      equally across all arms so net step improvement reflects end-to-end step latency.
    """

    t_wave_rtt_us: float = 200.0
    t_spark_per_cold_expert_us: float = 22.0
    t_rtx_base_us: float = 40.0
    t_rtx_per_expert_us: float = 10.1
    t_split_combine_us: float = 20.0
    t_non_moe_per_layer_us: float = 120.0
    pull_overhead_pct: float = 1.0
    skip_zero_cold_wave: bool = True

    def wave_time_us(
        self,
        distinct_total: int,
        distinct_hot: int,
        *,
        is_full_layer: bool,
        pull_active: bool,
    ) -> Tuple[float, float, bool]:
        """Return `(moe_us, total_wave_us, spark_wave_executed)`."""
        distinct_cold = distinct_total - distinct_hot
        if is_full_layer:
            moe_us = self.t_rtx_base_us + self.t_rtx_per_expert_us * distinct_total
            return moe_us, moe_us + self.t_non_moe_per_layer_us, False

        if distinct_cold <= 0:
            rtx_us = self.t_rtx_base_us + self.t_rtx_per_expert_us * distinct_total
            if self.skip_zero_cold_wave:
                moe_us = rtx_us + self.t_split_combine_us
                return moe_us, moe_us + self.t_non_moe_per_layer_us, False
            spark_us = self.t_wave_rtt_us
            moe_us = max(spark_us, rtx_us) + self.t_split_combine_us
            if pull_active:
                moe_us += spark_us * (self.pull_overhead_pct / 100.0)
            return moe_us, moe_us + self.t_non_moe_per_layer_us, True

        spark_us = self.t_wave_rtt_us + self.t_spark_per_cold_expert_us * distinct_cold
        if distinct_hot > 0:
            rtx_us = self.t_rtx_base_us + self.t_rtx_per_expert_us * distinct_hot
            moe_us = max(spark_us, rtx_us) + self.t_split_combine_us
        else:
            moe_us = spark_us
        if pull_active:
            moe_us += spark_us * (self.pull_overhead_pct / 100.0)
        return moe_us, moe_us + self.t_non_moe_per_layer_us, True


@dataclass(frozen=True)
class FamilyPreset:
    """Hardware + model preset grounded in measured receipts."""

    name: str
    description: str
    routed_layers: Tuple[int, ...]
    num_experts: int
    topk: int
    expert_bytes: int
    priority_layers: Tuple[int, ...]
    layer_visits: Dict[int, int]
    default_vram_budget_gib: float
    default_cards: int
    default_p_min: int
    cost_model: CostModel
    receipt_note: str


def _build_presets() -> Dict[str, FamilyPreset]:
    glm53_layers = tuple(range(3, 45))  # 42 routed layers (expert_geometry.rs:446)
    glm53_expert_bytes = int(round((3478.0 * MIB) / 288))  # 3,478 MiB/layer RTX (PROPOSAL.md Appendix A)
    glm53_card_bytes = (glm53_expert_bytes + 1) // 2

    glm54_layers = tuple(range(3, 78))  # 75 routed layers (expert_geometry.rs:440, glm54/routed.rs)
    glm54_loop_layers = tuple(range(26, 54))  # 28 looped layers (2x visits/step)
    glm54_visits = {layer: (2 if 26 <= layer <= 53 else 1) for layer in glm54_layers}
    glm54_expert_bytes = int(round(18.9 * 1000 * 1000))  # 18.9 MB/expert (r1-claude.md §2, 91.9 GB*4 / 75 / 256)

    v41_layers = tuple(range(0, 40))  # 40 routed layers (expert_geometry.rs:436)
    v41_encoder_layers = tuple(range(0, 20))  # CED encoder priority layers (admission.rs:1387)
    v41_expert_bytes = 18_257_408  # exact MXFP4 whole expert bytes (PROPOSAL.md Appendix A)
    v41_card_bytes = (v41_expert_bytes + 1) // 2

    presets: Dict[str, FamilyPreset] = {
        "glm53_flash": FamilyPreset(
            name="glm53_flash",
            description="GLM-5.3-Flash 1x PRO 6000 + 2x Spark (TP2, FITQ2/EXL3 v1 anchor)",
            routed_layers=glm53_layers,
            num_experts=288,
            topk=8,
            expert_bytes=glm53_expert_bytes,
            priority_layers=(),
            layer_visits={l: 1 for l in glm53_layers},
            default_vram_budget_gib=19 * 288 * glm53_expert_bytes / GIB,  # exact 19/42 whole layers = 66,082 MiB
            default_cards=1,
            default_p_min=0,
            cost_model=CostModel(
                t_wave_rtt_us=200.0,
                t_spark_per_cold_expert_us=22.0,
                t_rtx_base_us=40.0,
                t_rtx_per_expert_us=10.1,
                t_split_combine_us=20.0,
                t_non_moe_per_layer_us=120.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="claude/timing_any.out glmf750 TP2 (1r=229us, 4r=577us, 8r=1063us; 3478 MiB/L); Probe 0-B +1%% pull.",
        ),
        "glm53_flash_2x2": FamilyPreset(
            name="glm53_flash_2x2",
            description="GLM-5.3-Flash 2x RTX (TP2) + 2x Spark (1 MiB/wave/card)",
            routed_layers=glm53_layers,
            num_experts=288,
            topk=8,
            expert_bytes=glm53_expert_bytes,
            priority_layers=(),
            layer_visits={l: 1 for l in glm53_layers},
            default_vram_budget_gib=19 * 288 * glm53_card_bytes / GIB,  # exact 19/42 whole layers/card (TP2)
            default_cards=2,
            default_p_min=0,
            cost_model=CostModel(
                t_wave_rtt_us=200.0,
                t_spark_per_cold_expert_us=22.0,
                t_rtx_base_us=40.0,
                t_rtx_per_expert_us=5.5,
                t_split_combine_us=25.0,
                t_non_moe_per_layer_us=120.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="GLM-5.3-Flash TP2 RTX + TP2 Spark; 1 MiB/wave per card (#1520 §4.2).",
        ),
        "glm54_1x4": FamilyPreset(
            name="glm54_1x4",
            description="GLM-5.4 K4 1x PRO 6000 + 4x Spark (TP4, 28 looped L26..53)",
            routed_layers=glm54_layers,
            num_experts=256,
            topk=8,
            expert_bytes=glm54_expert_bytes,
            priority_layers=glm54_loop_layers,
            layer_visits=glm54_visits,
            default_vram_budget_gib=45.0,  # Freed KV VRAM budget under v11 F1+F2
            default_cards=1,
            default_p_min=0,
            cost_model=CostModel(
                t_wave_rtt_us=220.0,
                t_spark_per_cold_expert_us=20.5,
                t_rtx_base_us=45.0,
                t_rtx_per_expert_us=14.5,
                t_split_combine_us=20.0,
                t_non_moe_per_layer_us=150.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="claude/timing_glm54.out + #1407 REPORT.md (20.5 us/distinct, r=0.973; 18.9 MB/expert).",
        ),
        "glm54_2x4": FamilyPreset(
            name="glm54_2x4",
            description="GLM-5.4 K4 2x PRO 6000 (TP2) + 4x Spark (#1407 layout)",
            routed_layers=glm54_layers,
            num_experts=256,
            topk=8,
            expert_bytes=glm54_expert_bytes,
            priority_layers=glm54_loop_layers,
            layer_visits=glm54_visits,
            default_vram_budget_gib=36.0,
            default_cards=2,
            default_p_min=0,
            cost_model=CostModel(
                t_wave_rtt_us=220.0,
                t_spark_per_cold_expert_us=20.5,
                t_rtx_base_us=45.0,
                t_rtx_per_expert_us=7.5,
                t_split_combine_us=25.0,
                t_non_moe_per_layer_us=150.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="GLM-5.4 2x4 TP2 RTX + TP4 Spark (#1407); 1 MiB/wave per card (#1520 §4.2).",
        ),
        "glm54_1x2_k3": FamilyPreset(
            name="glm54_1x2_k3",
            description="GLM-5.4 K3 1x PRO 6000 + 2x Spark (P_min=9 Spark-RAM floor)",
            routed_layers=glm54_layers,
            num_experts=256,
            topk=8,
            expert_bytes=int(round(14.5 * 1000 * 1000)),
            priority_layers=glm54_loop_layers,
            layer_visits=glm54_visits,
            default_vram_budget_gib=52.0,
            default_cards=1,
            default_p_min=9,
            cost_model=CostModel(
                t_wave_rtt_us=220.0,
                t_spark_per_cold_expert_us=34.0,
                t_rtx_base_us=45.0,
                t_rtx_per_expert_us=11.5,
                t_split_combine_us=20.0,
                t_non_moe_per_layer_us=150.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="GLM-5.4 K3 1x2 (PROPOSAL.md §6 row 1a: P_min=9 mandatory RTX pins).",
        ),
        "v41_1x3": FamilyPreset(
            name="v41_1x3",
            description="DeepSeek V4.1 1x PRO 6000 + 3x Spark (TP3, MXFP4, encoder L0..19)",
            routed_layers=v41_layers,
            num_experts=384,
            topk=6,
            expert_bytes=v41_expert_bytes,
            priority_layers=v41_encoder_layers,
            layer_visits={l: 1 for l in v41_layers},
            default_vram_budget_gib=9 * 384 * v41_expert_bytes / GIB,  # exact 9/40 whole layers = 63.10 GB
            default_cards=1,
            default_p_min=0,
            cost_model=CostModel(
                t_wave_rtt_us=210.0,
                t_spark_per_cold_expert_us=22.0,
                t_rtx_base_us=45.0,
                t_rtx_per_expert_us=14.5,
                t_split_combine_us=20.0,
                t_non_moe_per_layer_us=140.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="claude/timing_any.out xf-v41flash TP3 + Probe 0-B (783 us 8r wave; 18,257,408 B/expert).",
        ),
        "v41_2x6": FamilyPreset(
            name="v41_2x6",
            description="DeepSeek V4.1 2x PRO 6000 (TP2) + 6x Spark (TP6, MXFP4)",
            routed_layers=v41_layers,
            num_experts=384,
            topk=6,
            expert_bytes=v41_expert_bytes,
            priority_layers=v41_encoder_layers,
            layer_visits={l: 1 for l in v41_layers},
            default_vram_budget_gib=23 * 384 * v41_card_bytes / GIB,  # exact 23/40 whole layers/card (TP2)
            default_cards=2,
            default_p_min=0,
            cost_model=CostModel(
                t_wave_rtt_us=210.0,
                t_spark_per_cold_expert_us=13.0,
                t_rtx_base_us=45.0,
                t_rtx_per_expert_us=7.5,
                t_split_combine_us=25.0,
                t_non_moe_per_layer_us=140.0,
                pull_overhead_pct=1.0,
                skip_zero_cold_wave=True,
            ),
            receipt_note="DeepSeek V4.1 2x6 max layout (23/40L local baseline; 1 MiB/wave/card).",
        ),
    }
    presets["glm53_flash_1x2"] = presets["glm53_flash"]
    presets["glm54"] = presets["glm54_1x4"]
    presets["v41"] = presets["v41_1x3"]
    return presets


PRESETS: Dict[str, FamilyPreset] = _build_presets()


@dataclass(slots=True)
class WaveRecord:
    """Single MoE wave within a decode/verify or prefill step."""

    step_idx: int
    layer_id: int
    batch_rows: int
    ts_s: Optional[float]
    distinct_experts: Tuple[int, ...]
    route_counts: Tuple[Tuple[int, int], ...]
    total_routes: int
    kind: str = "decode"
    num_requests: int = 1


@dataclass(slots=True)
class PrefillWaveRecord:
    """Prefill wave positioned relative to decode steps (v1 unmasked contract)."""

    after_decode_step: int
    layer_id: int
    batch_rows: int
    ts_s: Optional[float]
    distinct_experts: Tuple[int, ...]
    total_routes: int
    num_requests: int = 1


@dataclass
class RouteTrace:
    """Parsed route trace grouped into decode/verify steps plus optional unmasked prefill waves."""

    name: str
    source_path: str
    format_name: str
    steps: List[List[WaveRecord]]
    layers: List[int]
    num_experts: int
    topk: int
    has_timestamps: bool
    recording_duration_s: float
    duplicate_half_detected: bool
    duplicate_half_deduped: bool
    observed_visits_per_step: Dict[int, float]
    prefill_waves: List[PrefillWaveRecord] = field(default_factory=list)
    mean_num_requests: float = 1.0
    max_num_requests: int = 1
    kinds_seen: Dict[str, int] = field(default_factory=dict)
    skipped_records: int = 0

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    @property
    def total_waves(self) -> int:
        return sum(len(s) for s in self.steps)

    @property
    def duration_s(self) -> float:
        return self.recording_duration_s


@dataclass
class PolicyConfig:
    """Online promotion/eviction & transport parameters (#1520 R2.1 §4.2).

    Clock mode (`clock_mode`):
      - `"steps"` (default): EWMA decay, hold time, and throttle evaluation run in decode step units.
        When `tau_short_steps` / `tau_long_steps` / `hold_steps` / `throttle_eval_steps` are `None`,
        they are calibrated from `tau_short_s` / `tau_long_s` / `hold_time_s` / `throttle_eval_s`
        using `ref_step_s` (Arm 1 `static_max` mean step time, or explicit `--ref-step-ms`).
      - `"simulated"`: EWMA/hold clock advances by each arm's simulated served-step time (seconds).
      - `"recording"`: EWMA/hold clock uses raw recording timestamps from the trace file (seconds).
    """

    tau_short_s: float = 5.0
    tau_long_s: float = 60.0
    tau_short_steps: Optional[float] = None
    tau_long_steps: Optional[float] = None
    short_weight: float = 0.65
    hysteresis: float = 1.35
    max_hysteresis: float = 2.5
    hold_time_s: float = 2.0
    hold_steps: Optional[float] = None
    k_stage: int = 2
    retire_delay_steps: int = 1
    max_in_flight: int = 4
    pull_mib_per_wave: float = 4.0
    enable_net_benefit_throttle: bool = True
    throttle_eval_s: float = 4.0
    throttle_eval_steps: Optional[float] = None
    throttle_min_swaps: int = 4
    global_init_fill: str = "bottom_up"  # "bottom_up" or "even"
    visits_mode: str = "auto"  # "auto", "multiply", or "raw"
    enforce_wave_break_guard: bool = True
    clock_mode: str = "steps"  # "steps", "simulated", or "recording"
    ref_step_ms: Optional[float] = None
    decision_interval_steps: int = 1
    victim_refresh_interval_units: float = 8.0  # steps (in steps mode) or 0.25s (in seconds modes)


@dataclass
class ArmResult:
    """Complete simulation output for a single arm (or P-sweep point)."""

    arm: str
    pinned_whole_layers: int
    remote_layers: int
    vram_budget_gib: float
    active_slots: int
    k_stage_slots: int
    max_per_layer_slots: int
    pull_mib_per_wave: float
    steps: int
    waves: int
    clock_mode: str
    served_duration_s: float
    recording_duration_s: float
    distinct_total: int
    distinct_hits: int
    distinct_hit_rate_pct: float
    remote_distinct_hit_rate_pct: float
    route_hit_rate_pct: float
    full_layer_wave_skip_pct: float
    all_resident_wave_skip_pct: float
    partial_all_hot_wave_skip_pct: float
    prefill_waves: int
    prefill_full_layer_skip_pct: float
    prefill_distinct_resident_pct: float
    total_swaps: int
    swaps_per_min: float
    mib_pulled: float
    pull_active_waves_pct: float
    final_hysteresis: float
    k_stage_stalls: int
    predicted_moe_step_us: float
    predicted_step_us: float
    p50_step_us: float
    p95_step_us: float
    p99_step_us: float
    moe_improvement_vs_static_max_pct: float = 0.0
    net_improvement_vs_static_max_pct: float = 0.0
    pass_bar_pct: float = DEFAULT_PASS_BAR_PCT
    passes_bar: bool = False
    pinned_layer_ids: Tuple[int, ...] = ()
    final_layer_resident_counts: Dict[int, int] = field(default_factory=dict)

    @property
    def duration_s(self) -> float:
        return self.served_duration_s


# ---------------------------------------------------------------------------
# Pure-stdlib NPY / NPZ & Compact Binary Trace I/O
# ---------------------------------------------------------------------------

_NPY_STRUCT_MAP: Dict[str, Tuple[str, int]] = {
    "|b1": ("?", 1),
    "|i1": ("b", 1),
    "|u1": ("B", 1),
    "<i2": ("<h", 2),
    ">i2": (">h", 2),
    "<u2": ("<H", 2),
    ">u2": (">H", 2),
    "<i4": ("<i", 4),
    ">i4": (">i", 4),
    "<u4": ("<I", 4),
    ">u4": (">I", 4),
    "<i8": ("<q", 8),
    ">i8": (">q", 8),
    "<u8": ("<Q", 8),
    ">u8": (">Q", 8),
    "<f4": ("<f", 4),
    ">f4": (">f", 4),
    "<f8": ("<d", 8),
    ">f8": (">d", 8),
}


def _read_npy_bytes_stdlib(raw: bytes) -> Tuple[Tuple[int, ...], List[Any]]:
    """Decode a NumPy .npy payload using Python stdlib only."""
    if len(raw) < 10 or raw[:6] != b"\x93NUMPY":
        raise ValueError("Invalid .npy magic header")
    major, minor = raw[6], raw[7]
    if major == 1:
        header_len = struct.unpack_from("<H", raw, 8)[0]
        offset = 10
    elif major in (2, 3):
        header_len = struct.unpack_from("<I", raw, 8)[0]
        offset = 12
    else:
        raise ValueError(f"Unsupported .npy format version {major}.{minor}")
    header_text = raw[offset : offset + header_len].decode("latin1").strip()
    header = ast.literal_eval(header_text)
    descr = str(header["descr"])
    fortran_order = bool(header.get("fortran_order", False))
    shape = tuple(int(d) for d in header["shape"])
    if fortran_order and len(shape) > 1:
        raise ValueError("Fortran-order multi-dimensional .npy arrays are not supported by stdlib reader")
    if descr not in _NPY_STRUCT_MAP:
        raise ValueError(f"Unsupported .npy dtype {descr!r}")
    fmt, itemsize = _NPY_STRUCT_MAP[descr]
    count = 1
    for dim in shape:
        count *= dim
    data_start = offset + header_len
    data_end = data_start + count * itemsize
    if len(raw) < data_end:
        raise ValueError(f"Truncated .npy payload: expected {data_end} bytes, got {len(raw)}")
    if count == 0:
        return shape, []
    endian = fmt[0] if fmt[0] in "<>" else ""
    code = fmt[-1]
    if endian == "<" and sys.byteorder == "little" and code in ("b", "B", "h", "H", "i", "I", "q", "Q", "f", "d"):
        arr = array.array(code)
        arr.frombytes(raw[data_start:data_end])
        return shape, arr.tolist()
    values = list(struct.unpack_from(f"{endian}{count}{code}", raw, data_start))
    return shape, values


def _encode_npy_bytes_stdlib(values: Sequence[Any], shape: Tuple[int, ...], descr: str) -> bytes:
    """Encode a C-contiguous NumPy .npy v1.0 payload using Python stdlib only."""
    if descr not in _NPY_STRUCT_MAP:
        raise ValueError(f"Unsupported .npy dtype {descr!r}")
    fmt, _ = _NPY_STRUCT_MAP[descr]
    endian = fmt[0] if fmt[0] in "<>" else ""
    code = fmt[-1]
    header_dict = f"{{'descr': {descr!r}, 'fortran_order': False, 'shape': {shape!r}, }}"
    header_bytes = header_dict.encode("latin1")
    pad_len = (64 - ((10 + len(header_bytes) + 1) % 64)) % 64
    header_padded = header_bytes + (b" " * pad_len) + b"\n"
    prefix = b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header_padded)) + header_padded
    if not values:
        return prefix
    if endian == "<" and sys.byteorder == "little" and code in ("b", "B", "h", "H", "i", "I", "q", "Q", "f", "d"):
        arr = array.array(code, values)
        return prefix + arr.tobytes()
    return prefix + struct.pack(f"{endian}{len(values)}{code}", *values)


def _load_npz_arrays(path: Path, *, force_stdlib: bool = False) -> Dict[str, Tuple[Tuple[int, ...], List[Any]]]:
    """Load arrays from a .npz archive as `{name: (shape, flat_list)}`."""
    if not force_stdlib:
        try:
            import numpy as np  # type: ignore

            out: Dict[str, Tuple[Tuple[int, ...], List[Any]]] = {}
            with np.load(path, allow_pickle=False) as data:
                for key in data.files:
                    arr = np.ascontiguousarray(data[key])
                    out[key] = (tuple(int(d) for d in arr.shape), arr.ravel().tolist())
            return out
        except ImportError:
            pass
    out = {}
    with zipfile.ZipFile(path, "r") as zf:
        for member in zf.namelist():
            if not member.endswith(".npy"):
                continue
            key = member[:-4]
            out[key] = _read_npy_bytes_stdlib(zf.read(member))
    return out


def write_npz_trace(
    path: Path,
    waves: Sequence[Tuple[int, int, int, Optional[float], Sequence[int]]],
    *,
    compressed: bool = True,
) -> None:
    """Write a trace of `(step_idx, layer_id, batch_rows, ts_ms, flat_topk_ids)` to `.npz` (stdlib-safe)."""
    step_idx: List[int] = []
    layer_id: List[int] = []
    batch_rows: List[int] = []
    ts_ms: List[float] = []
    has_ts = any(w[3] is not None for w in waves)
    offsets: List[int] = [0]
    flat_ids: List[int] = []
    for s, l, r, t, ids in waves:
        step_idx.append(int(s))
        layer_id.append(int(l))
        batch_rows.append(int(r))
        if has_ts:
            ts_ms.append(float(t if t is not None else 0.0))
        flat_ids.extend(int(e) for e in ids)
        offsets.append(len(flat_ids))
    n = len(waves)
    compression = zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED
    with zipfile.ZipFile(path, "w", compression=compression) as zf:
        zf.writestr("step_idx.npy", _encode_npy_bytes_stdlib(step_idx, (n,), "<i4"))
        zf.writestr("layer_id.npy", _encode_npy_bytes_stdlib(layer_id, (n,), "<i4"))
        zf.writestr("batch_rows.npy", _encode_npy_bytes_stdlib(batch_rows, (n,), "<i4"))
        zf.writestr("topk_ids.npy", _encode_npy_bytes_stdlib(flat_ids, (len(flat_ids),), "<i4"))
        zf.writestr("topk_offsets.npy", _encode_npy_bytes_stdlib(offsets, (len(offsets),), "<i8"))
        if has_ts:
            zf.writestr("ts_ms.npy", _encode_npy_bytes_stdlib(ts_ms, (n,), "<f8"))


def write_binary_trace(
    path: Path,
    waves: Sequence[Tuple[int, int, int, Optional[float], Sequence[int]]],
    *,
    num_experts: int = 0,
    topk: int = 0,
) -> None:
    """Write a compact `EXRT0001` binary trace file."""
    inferred_e = num_experts
    inferred_k = topk
    if not inferred_k and waves:
        r0 = max(1, int(waves[0][2]))
        inferred_k = len(waves[0][4]) // r0 if len(waves[0][4]) % r0 == 0 else len(waves[0][4])
    if not inferred_e:
        mx = -1
        for w in waves:
            for e in w[4]:
                if e > mx:
                    mx = e
        inferred_e = mx + 1 if mx >= 0 else 0
    for idx, (_s, _l, r, _t_ms, ids) in enumerate(waves):
        r_int = int(r)
        n_ids = len(ids)
        if r_int > 1 and n_ids % r_int != 0:
            raise ValueError(
                f"Cannot encode ragged binary wave {idx}: batch_rows={r_int} does not divide len(ids)={n_ids}"
            )
    with path.open("wb") as fh:
        fh.write(BINARY_HEADER_STRUCT.pack(BINARY_MAGIC, 1, len(waves), inferred_e, inferred_k))
        for s, l, r, t_ms, ids in waves:
            r_int = int(r)
            n_ids = len(ids)
            k_wave = (n_ids // r_int) if r_int > 0 else n_ids
            ts_val = float(t_ms) if t_ms is not None else math.nan
            fh.write(BINARY_WAVE_STRUCT.pack(int(s), int(l), r_int, int(k_wave), ts_val))
            if ids:
                fh.write(struct.pack(f"<{n_ids}H", *(int(e) for e in ids)))


# ---------------------------------------------------------------------------
# Flexible Trace Ingestion (JSONL, JSONL.GZ, NPZ, Compact Binary)
# ---------------------------------------------------------------------------


def _flatten_ids(raw_ids: Any, batch_rows: Optional[int]) -> Tuple[Counter[int], int, int, int]:
    """Normalize nested or flat expert IDs to `(counts, rows, topk, total_routes)`."""
    if not raw_ids:
        return Counter(), int(batch_rows or 0), 0, 0
    first = raw_ids[0]
    if isinstance(first, (list, tuple)):
        rows = len(raw_ids) if batch_rows is None else int(batch_rows)
        k = len(first)
        counts: Counter[int] = Counter()
        total = 0
        for row in raw_ids:
            for e in row:
                ei = int(e)
                if ei >= 0:
                    counts[ei] += 1
                    total += 1
        return counts, rows, k, total
    counts = Counter()
    total = 0
    for e in raw_ids:
        ei = int(e)
        if ei >= 0:
            counts[ei] += 1
            total += 1
    rows = int(batch_rows) if batch_rows is not None and int(batch_rows) > 0 else 1
    k = len(raw_ids) // rows if rows > 0 and len(raw_ids) % rows == 0 else total
    return counts, rows, k, total


def _parse_rows_per_expert(raw_rpe: Any, batch_rows: Optional[int]) -> Tuple[Counter[int], int, int, int]:
    """Parse wide-prefill `rows_per_expert` or `expert_rows` (dict, [[e, cnt], ...], or dense list)."""
    counts: Counter[int] = Counter()
    total = 0
    if isinstance(raw_rpe, dict):
        for k, v in raw_rpe.items():
            ei = int(k)
            ci = int(v)
            if ei >= 0 and ci > 0:
                counts[ei] += ci
                total += ci
    elif isinstance(raw_rpe, (list, tuple)):
        if raw_rpe and isinstance(raw_rpe[0], (list, tuple)):
            for pair in raw_rpe:
                if len(pair) >= 2:
                    ei = int(pair[0])
                    ci = int(pair[1])
                    if ei >= 0 and ci > 0:
                        counts[ei] += ci
                        total += ci
        else:
            for ei, ci_raw in enumerate(raw_rpe):
                ci = int(ci_raw)
                if ci > 0:
                    counts[ei] += ci
                    total += ci
    rows = int(batch_rows) if batch_rows is not None and int(batch_rows) > 0 else 1
    k_est = (total // rows) if (rows > 0 and total > 0 and total % rows == 0) else 0
    return counts, rows, k_est, total


def _parse_generic_time(val: Any) -> Optional[float]:
    """Parse `time` field in ISO-8601 string or numeric s/ms/us/ns."""
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return float(s)
        except ValueError:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()
    v = float(val)
    if not math.isfinite(v):
        return None
    if v > 1e17:
        return v * 1e-9  # Unix nanoseconds
    if v > 1e14:
        return v * 1e-6  # Unix microseconds
    if v > 1e11:
        return v * 1e-3  # Unix milliseconds
    return v  # seconds (Unix or relative)


def _extract_ts_seconds(rec: Dict[str, Any]) -> Optional[float]:
    if "ts_ms" in rec and rec["ts_ms"] is not None:
        return float(rec["ts_ms"]) * 1e-3
    if "ts_s" in rec and rec["ts_s"] is not None:
        return float(rec["ts_s"])
    if "ts_us" in rec and rec["ts_us"] is not None:
        return float(rec["ts_us"]) * 1e-6
    if "unix_ns" in rec and rec["unix_ns"] is not None:
        return float(rec["unix_ns"]) * 1e-9
    if "ts_ns" in rec and rec["ts_ns"] is not None:
        return float(rec["ts_ns"]) * 1e-9
    if "time" in rec and rec["time"] is not None:
        return _parse_generic_time(rec["time"])
    return None


def _extract_num_requests(rec: Dict[str, Any]) -> int:
    if "num_requests" in rec and rec["num_requests"] is not None:
        return max(1, int(rec["num_requests"]))
    reqs = rec.get("requests")
    if isinstance(reqs, list) and reqs:
        return len(reqs)
    return 1


@dataclass(slots=True)
class _RawWave:
    step_idx: Optional[int]
    layer_id: int
    batch_rows: int
    ts_s: Optional[float]
    counts: Counter[int]
    total_routes: int
    topk_wave: int
    kind: str
    num_requests: int


def _finalize_trace(
    raw_waves: List[_RawWave],
    *,
    name: str,
    source_path: str,
    format_name: str,
    preset: Optional[FamilyPreset],
    dedup_repeat_half: bool,
    max_steps: Optional[int],
    kinds_seen: Dict[str, int],
    skipped_records: int,
    header_num_experts: int = 0,
    header_topk: int = 0,
    treat_prefill_as_decode: bool = False,
) -> RouteTrace:
    """Group decode/verify waves into steps, attach unmasked prefill waves, detect duplicates."""
    if not raw_waves:
        raise ValueError(f"Route trace {source_path!r} contains 0 usable waves")

    decode_raw: List[_RawWave] = []
    prefill_raw: List[Tuple[int, _RawWave]] = []  # (decode_raw_index, wave)
    for rw in raw_waves:
        if not treat_prefill_as_decode and rw.kind == "prefill":
            prefill_raw.append((len(decode_raw), rw))
        else:
            decode_raw.append(rw)

    if not decode_raw:
        raise ValueError(
            f"Route trace {source_path!r} contains 0 decode/verify waves "
            f"(prefill_waves={len(prefill_raw)}; pass decode records or --include-prefill-as-decode)"
        )

    # Duplicate-half check on decode/verify waves (e.g. #1407 where second half repeats first half verbatim)
    dup_half = False
    n_dec = len(decode_raw)
    if n_dec >= 2 and n_dec % 2 == 0:
        half = n_dec // 2
        dup_half = all(
            decode_raw[i].layer_id == decode_raw[i + half].layer_id
            and decode_raw[i].batch_rows == decode_raw[i + half].batch_rows
            and decode_raw[i].counts == decode_raw[i + half].counts
            for i in range(half)
        )
    if dup_half and dedup_repeat_half:
        decode_raw = decode_raw[: n_dec // 2]
        prefill_raw = [(idx, pw) for idx, pw in prefill_raw if idx <= len(decode_raw)]

    has_ts = all(w.ts_s is not None and math.isfinite(w.ts_s) for w in decode_raw)
    t0 = decode_raw[0].ts_s if has_ts else 0.0
    assert t0 is not None

    expected_visits = preset.layer_visits if preset is not None else {}

    steps: List[List[WaveRecord]] = []
    cur_step_waves: List[WaveRecord] = []
    cur_step_id: Optional[int] = None
    inferred_step = 0
    prev_layer: Optional[int] = None
    seen_in_step: Dict[int, int] = defaultdict(int)
    raw_idx_to_step_ord: List[int] = []

    observed_layers: Set[int] = set()
    max_expert_id = -1
    max_k = header_topk
    num_req_sum = 0
    max_num_req = 1

    for rw in decode_raw:
        if rw.topk_wave > max_k:
            max_k = rw.topk_wave
        ts_s = (rw.ts_s - t0) if (has_ts and rw.ts_s is not None) else None
        if ts_s is not None and ts_s < 0.0:
            ts_s = 0.0

        if rw.step_idx is not None:
            step_idx = int(rw.step_idx)
            if cur_step_id is not None and step_idx != cur_step_id and cur_step_waves:
                steps.append(cur_step_waves)
                cur_step_waves = []
                if max_steps is not None and len(steps) >= max_steps:
                    break
            cur_step_id = step_idx
        else:
            limit_visits = expected_visits.get(rw.layer_id, 1)
            if prev_layer is not None and rw.layer_id <= prev_layer and seen_in_step[rw.layer_id] >= limit_visits:
                if cur_step_waves:
                    steps.append(cur_step_waves)
                    cur_step_waves = []
                    if max_steps is not None and len(steps) >= max_steps:
                        break
                inferred_step += 1
                seen_in_step.clear()
            step_idx = inferred_step
            seen_in_step[rw.layer_id] += 1
            prev_layer = rw.layer_id

        distinct = tuple(sorted(rw.counts.keys()))
        if distinct and distinct[-1] > max_expert_id:
            max_expert_id = distinct[-1]
        observed_layers.add(rw.layer_id)
        num_req_sum += rw.num_requests
        if rw.num_requests > max_num_req:
            max_num_req = rw.num_requests
        raw_idx_to_step_ord.append(len(steps))
        cur_step_waves.append(
            WaveRecord(
                step_idx=step_idx,
                layer_id=rw.layer_id,
                batch_rows=rw.batch_rows,
                ts_s=ts_s,
                distinct_experts=distinct,
                route_counts=tuple(rw.counts.items()),
                total_routes=rw.total_routes,
                kind=rw.kind,
                num_requests=rw.num_requests,
            )
        )

    if cur_step_waves and (max_steps is None or len(steps) < max_steps):
        steps.append(cur_step_waves)

    if not steps:
        raise ValueError(f"Route trace {source_path!r} yielded 0 steps after filtering")

    # Map prefill waves to the decode step index right before them (v1 unmasked prefill tracking)
    prefill_waves: List[PrefillWaveRecord] = []
    max_raw_kept = len(raw_idx_to_step_ord)
    for dec_pos, pw in prefill_raw:
        if dec_pos > max_raw_kept:
            continue
        if dec_pos == 0:
            after_step = -1
        else:
            after_step = raw_idx_to_step_ord[dec_pos - 1]
        distinct = tuple(sorted(pw.counts.keys()))
        if distinct and distinct[-1] > max_expert_id:
            max_expert_id = distinct[-1]
        observed_layers.add(pw.layer_id)
        pts = (pw.ts_s - t0) if (has_ts and pw.ts_s is not None) else None
        prefill_waves.append(
            PrefillWaveRecord(
                after_decode_step=after_step,
                layer_id=pw.layer_id,
                batch_rows=pw.batch_rows,
                ts_s=pts,
                distinct_experts=distinct,
                total_routes=pw.total_routes,
                num_requests=pw.num_requests,
            )
        )

    layer_step_occ: Dict[int, int] = defaultdict(int)
    total_dec_waves = 0
    for st in steps:
        for w in st:
            layer_step_occ[w.layer_id] += 1
            total_dec_waves += 1
    n_steps = len(steps)
    observed_visits = {l: (layer_step_occ[l] / n_steps if layer_step_occ[l] > 0 else 1.0) for l in observed_layers}

    num_experts = max(
        header_num_experts,
        preset.num_experts if preset is not None else 0,
        max_expert_id + 1,
    )
    topk = max(max_k, preset.topk if preset is not None else 0)

    if has_ts:
        first_ts = steps[0][0].ts_s or 0.0
        last_ts = steps[-1][-1].ts_s or 0.0
        rec_duration_s = max(0.0, last_ts - first_ts)
    else:
        rec_duration_s = 0.0

    return RouteTrace(
        name=name,
        source_path=source_path,
        format_name=format_name,
        steps=steps,
        layers=sorted(observed_layers),
        num_experts=num_experts,
        topk=topk,
        has_timestamps=has_ts and rec_duration_s > 0.0,
        recording_duration_s=rec_duration_s,
        duplicate_half_detected=dup_half,
        duplicate_half_deduped=bool(dup_half and dedup_repeat_half),
        observed_visits_per_step=observed_visits,
        prefill_waves=prefill_waves,
        mean_num_requests=num_req_sum / max(1, total_dec_waves),
        max_num_requests=max_num_req,
        kinds_seen=kinds_seen,
        skipped_records=skipped_records,
    )


def load_route_trace(
    path: Path | str,
    *,
    name: Optional[str] = None,
    fmt: str = "auto",
    preset: Optional[FamilyPreset] = None,
    allowed_kinds: Optional[Set[str]] = None,
    dedup_repeat_half: bool = False,
    max_steps: Optional[int] = None,
    force_stdlib_npz: bool = False,
    treat_prefill_as_decode: bool = False,
) -> RouteTrace:
    """Load a route trace from JSONL, JSONL.GZ, NPZ, or compact binary `EXRT0001`.

    Supports:
      1. Claude #1523 GLM-5.3-Flash recording JSONL:
         `{"time": ..., "layer": ..., "rows": ..., "kind": "decode"|"prefill",
           "expert_ids": [[...], ...] | [...], "rows_per_expert": {...}|[[e,c],...], "num_requests": ...}`
      2. Generic #1520 JSONL:
         `{"step_idx": ..., "layer_id": ..., "batch_rows": ..., "topk_ids": [...]}`
         or `{"step": ..., "layer": ..., "rows": ..., "experts": [...]}`
      3. CuteAFD `PROFILE=expert-routes` (`expert-routes-*.jsonl`):
         `{"event": "expert_routes", "unix_ns": ..., "kind": ..., "layer": ..., "rows": ..., "topk": ..., "expert_rows": ...}`
      4. Compact `.npz` and `EXRT0001` `.bin` / `.rtbin` binary traces.
    """
    p = Path(path)
    trace_name = name or p.stem
    # Default accepts decode/verify AND prefill (prefill routed to v1 unmasked handler cleanly)
    if allowed_kinds is None:
        allowed_kinds = set(DECODE_KINDS) | {"prefill"}

    resolved_fmt = fmt.lower()
    if resolved_fmt == "auto":
        suffixes = [s.lower() for s in p.suffixes]
        if suffixes and suffixes[-1] == ".npz":
            resolved_fmt = "npz"
        elif suffixes and suffixes[-1] in (".bin", ".rtbin"):
            resolved_fmt = "bin"
        else:
            resolved_fmt = "jsonl"

    raw_waves: List[_RawWave] = []
    kinds_seen: Dict[str, int] = defaultdict(int)
    skipped = 0
    header_e = 0
    header_k = 0

    if resolved_fmt == "jsonl":
        opener = gzip.open if p.suffix.lower() == ".gz" else open
        with opener(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                text = line.strip()
                if not text:
                    continue
                try:
                    rec = json.loads(text)
                except json.JSONDecodeError:
                    skipped += 1
                    continue
                if not isinstance(rec, dict):
                    skipped += 1
                    continue
                event = rec.get("event")
                if event is not None and event != "expert_routes":
                    skipped += 1
                    continue
                kind_raw = rec.get("kind")
                kind = str(kind_raw).lower() if kind_raw is not None else "decode"
                kinds_seen[kind] += 1
                if allowed_kinds and kind not in allowed_kinds:
                    skipped += 1
                    continue

                layer_val = rec.get("layer_id", rec.get("layer"))
                if layer_val is None:
                    skipped += 1
                    continue
                step_val = rec.get("step_idx", rec.get("step"))
                rows_val = rec.get("batch_rows", rec.get("rows"))
                num_req = _extract_num_requests(rec)
                ts_s = _extract_ts_seconds(rec)

                raw_ids = None
                for key in ("expert_ids", "topk_ids", "topk", "experts"):
                    if key in rec and rec[key] is not None:
                        raw_ids = rec[key]
                        break
                raw_rpe = None
                if raw_ids is None:
                    for key in ("rows_per_expert", "expert_rows"):
                        if key in rec and rec[key] is not None:
                            raw_rpe = rec[key]
                            break

                if raw_ids is not None:
                    counts, rows, k_wave, total_routes = _flatten_ids(raw_ids, rows_val)
                elif raw_rpe is not None:
                    counts, rows, k_wave, total_routes = _parse_rows_per_expert(raw_rpe, rows_val)
                else:
                    skipped += 1
                    continue

                raw_waves.append(
                    _RawWave(
                        step_idx=int(step_val) if step_val is not None else None,
                        layer_id=int(layer_val),
                        batch_rows=rows,
                        ts_s=ts_s,
                        counts=counts,
                        total_routes=total_routes,
                        topk_wave=k_wave,
                        kind=kind,
                        num_requests=num_req,
                    )
                )

    elif resolved_fmt == "npz":
        arrays = _load_npz_arrays(p, force_stdlib=force_stdlib_npz)
        step_arr = arrays.get("step_idx", arrays.get("step"))
        layer_arr = arrays.get("layer_id", arrays.get("layer"))
        rows_arr = arrays.get("batch_rows", arrays.get("rows"))
        ids_arr = arrays.get("expert_ids", arrays.get("topk_ids", arrays.get("topk", arrays.get("experts"))))
        offsets_arr = arrays.get("topk_offsets", arrays.get("row_offsets", arrays.get("offsets")))
        req_arr = arrays.get("num_requests")
        if layer_arr is None or ids_arr is None:
            raise ValueError(f"NPZ trace {p} must contain layer_id/layer and expert_ids/topk_ids/topk/experts arrays")
        layers_list = layer_arr[1]
        n_waves = len(layers_list)
        steps_list = step_arr[1] if step_arr is not None else [None] * n_waves
        rows_list = rows_arr[1] if rows_arr is not None else [1] * n_waves
        reqs_list = req_arr[1] if req_arr is not None else [1] * n_waves

        ts_list: List[Optional[float]] = [None] * n_waves
        if "ts_ms" in arrays:
            ts_list = [float(v) * 1e-3 for v in arrays["ts_ms"][1]]
        elif "ts_s" in arrays:
            ts_list = [float(v) for v in arrays["ts_s"][1]]
        elif "unix_ns" in arrays:
            ts_list = [float(v) * 1e-9 for v in arrays["unix_ns"][1]]
        elif "time" in arrays:
            ts_list = [_parse_generic_time(v) for v in arrays["time"][1]]

        ids_shape, ids_flat = ids_arr
        if offsets_arr is not None:
            offs = offsets_arr[1]
            if len(offs) != n_waves + 1:
                raise ValueError(f"NPZ topk_offsets length {len(offs)} != num_waves + 1 ({n_waves + 1})")
            for i in range(n_waves):
                seg = [int(e) for e in ids_flat[int(offs[i]) : int(offs[i + 1])] if int(e) >= 0]
                r = max(1, int(rows_list[i]))
                k_wave = len(seg) // r if len(seg) % r == 0 else len(seg)
                s_val = int(steps_list[i]) if steps_list[i] is not None else None
                raw_waves.append(
                    _RawWave(
                        step_idx=s_val,
                        layer_id=int(layers_list[i]),
                        batch_rows=r,
                        ts_s=ts_list[i],
                        counts=Counter(seg),
                        total_routes=len(seg),
                        topk_wave=k_wave,
                        kind="decode",
                        num_requests=max(1, int(reqs_list[i])),
                    )
                )
        elif len(ids_shape) >= 2 and ids_shape[0] == n_waves:
            stride = 1
            for d in ids_shape[1:]:
                stride *= d
            k_wave = ids_shape[-1] if len(ids_shape) == 3 else 0
            for i in range(n_waves):
                seg = [int(e) for e in ids_flat[i * stride : (i + 1) * stride] if int(e) >= 0]
                r = max(1, int(rows_list[i]))
                kw = k_wave if k_wave > 0 else (len(seg) // r if len(seg) % r == 0 else len(seg))
                s_val = int(steps_list[i]) if steps_list[i] is not None else None
                raw_waves.append(
                    _RawWave(
                        step_idx=s_val,
                        layer_id=int(layers_list[i]),
                        batch_rows=r,
                        ts_s=ts_list[i],
                        counts=Counter(seg),
                        total_routes=len(seg),
                        topk_wave=kw,
                        kind="decode",
                        num_requests=max(1, int(reqs_list[i])),
                    )
                )
        else:
            raise ValueError(f"NPZ topk_ids shape {ids_shape} needs topk_offsets or leading dim == {n_waves}")
        kinds_seen["decode"] = len(raw_waves)

    elif resolved_fmt == "bin":
        raw = p.read_bytes()
        if len(raw) < BINARY_HEADER_STRUCT.size:
            raise ValueError(f"Binary trace {p} is truncated")
        magic, version, n_waves, header_e, header_k = BINARY_HEADER_STRUCT.unpack_from(raw, 0)
        if magic != BINARY_MAGIC or version != 1:
            raise ValueError(f"Unsupported binary trace header magic={magic!r} version={version}")
        pos = BINARY_HEADER_STRUCT.size
        for _ in range(n_waves):
            s_idx, l_id, b_rows, k_wave, ts_ms = BINARY_WAVE_STRUCT.unpack_from(raw, pos)
            pos += BINARY_WAVE_STRUCT.size
            n_ids = b_rows * k_wave
            ids = list(struct.unpack_from(f"<{n_ids}H", raw, pos)) if n_ids else []
            pos += n_ids * 2
            ts_s = (ts_ms * 1e-3) if math.isfinite(ts_ms) else None
            raw_waves.append(
                _RawWave(
                    step_idx=s_idx,
                    layer_id=l_id,
                    batch_rows=b_rows,
                    ts_s=ts_s,
                    counts=Counter(ids),
                    total_routes=len(ids),
                    topk_wave=k_wave,
                    kind="decode",
                    num_requests=1,
                )
            )
        kinds_seen["decode"] = len(raw_waves)
    else:
        raise ValueError(f"Unknown trace format {fmt!r}; expected auto, jsonl, npz, or bin")

    return _finalize_trace(
        raw_waves,
        name=trace_name,
        source_path=str(p),
        format_name=resolved_fmt,
        preset=preset,
        dedup_repeat_half=dedup_repeat_half,
        max_steps=max_steps,
        kinds_seen=dict(kinds_seen),
        skipped_records=skipped,
        header_num_experts=header_e,
        header_topk=header_k,
        treat_prefill_as_decode=treat_prefill_as_decode,
    )


# ---------------------------------------------------------------------------
# Priority Ordering, Budget Geometry & Statistics Helpers
# ---------------------------------------------------------------------------


def build_layer_priority_order(
    layers: Sequence[int],
    preset: Optional[FamilyPreset],
    observed_visits: Optional[Dict[int, float]] = None,
) -> List[int]:
    """Deterministic startup fill priority order (#1520 §4.1):
    priority layers (looped/encoder) first, then remaining routed layers bottom-up.
    """
    prio_set = set(preset.priority_layers) if preset is not None else set()
    preset_visits = preset.layer_visits if preset is not None else {}

    def _sort_key(layer_id: int) -> Tuple[int, float, int]:
        is_prio = 0 if layer_id in prio_set else 1
        vis = float(preset_visits.get(layer_id, 0))
        if vis <= 0.0 and observed_visits is not None:
            vis = round(observed_visits.get(layer_id, 1.0), 3)
        return (is_prio, -vis, layer_id)

    return sorted(layers, key=_sort_key)


def _percentile(sorted_vals: Sequence[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _build_expert_maps(
    layers: Sequence[int],
    num_experts: int,
    default_expert_bytes: int,
    cards: int,
    expert_bytes_override: Optional[Dict[Tuple[int, int], int]] = None,
    expert_code_override: Optional[Dict[Tuple[int, int], int]] = None,
) -> Tuple[List[int], List[int], List[int], Dict[int, int]]:
    """Return flat per-cell arrays indexed by `cid = l_idx * E + e`:
    `(card_slot_bytes, pull_bytes, code_class, code_slot_bytes)`.
    """
    n_cells = len(layers) * num_experts
    card_slot_bytes = [0] * n_cells
    pull_bytes = [0] * n_cells
    code_class = [0] * n_cells
    code_slot_bytes: Dict[int, int] = {}

    for l_idx, layer_id in enumerate(layers):
        base = l_idx * num_experts
        for e in range(num_experts):
            full_b = (
                int(expert_bytes_override[(layer_id, e)])
                if expert_bytes_override and (layer_id, e) in expert_bytes_override
                else int(default_expert_bytes)
            )
            card_b = max(1, (full_b + cards - 1) // cards)
            cid = base + e
            card_slot_bytes[cid] = card_b
            # v1 pulls all Spark shares on each card before scattering TP2 half (design.md §3.2)
            pull_bytes[cid] = full_b
            cc = (
                int(expert_code_override[(layer_id, e)])
                if expert_code_override and (layer_id, e) in expert_code_override
                else 0
            )
            code_class[cid] = cc
            if cc not in code_slot_bytes or card_b > code_slot_bytes[cc]:
                code_slot_bytes[cc] = card_b
    return card_slot_bytes, pull_bytes, code_class, code_slot_bytes


def _effective_layer_visits(
    layers: Sequence[int],
    preset: Optional[FamilyPreset],
    observed_visits: Dict[int, float],
    visits_mode: str,
) -> List[float]:
    """Compute per-wave utility multiplier so each layer's total step weight equals `visits(L)`.

    - `auto`: if trace already emits `visits(L)` waves/step (e.g. GLM-5.4 2 waves/step),
      multiplier is `visits(L) / observed_visits(L)` (~1.0, preventing double-counting `visits^2`!).
      If trace emits 1 record/step for a looped layer with `visits(L)=2`, multiplier is `2.0`.
    - `multiply`: always multiply each wave by `visits(L)`.
    - `raw`: always `1.0`.
    """
    preset_visits = preset.layer_visits if preset is not None else {}
    out: List[float] = []
    for layer_id in layers:
        target = float(preset_visits.get(layer_id, max(1.0, observed_visits.get(layer_id, 1.0))))
        obs = max(1e-9, observed_visits.get(layer_id, 1.0))
        if visits_mode == "raw":
            out.append(1.0)
        elif visits_mode == "multiply":
            out.append(target)
        else:
            out.append(target / obs)
    return out


# ---------------------------------------------------------------------------
# Arm Simulation Core (Static & Adaptive Per-Layer / Global)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _InFlightPull:
    cand_cid: int
    victim_cid: Optional[int]
    pool_id: int
    remaining_bytes: float
    total_bytes: float
    enqueued_step: int
    enqueued_clock: float


@dataclass(slots=True)
class _SwapEvalRecord:
    cand_cid: int
    victim_cid: int
    eval_until_clock: float
    hits_gained: int = 0
    hits_lost: int = 0


def _fill_bottom_up(
    ordered_l_idxs: Sequence[int],
    num_experts: int,
    card_slot_bytes: Sequence[int],
    budget_bytes: int,
    *,
    per_layer_cap: Optional[int] = None,
) -> Tuple[List[bool], List[int], int]:
    """Deterministically fill layers in priority order bottom-up until `budget_bytes` is exhausted."""
    n_layers = len(ordered_l_idxs)
    resident = [False] * (n_layers * num_experts)
    res_counts = [0] * n_layers
    used_bytes = 0
    cap_e = num_experts if per_layer_cap is None else min(num_experts, per_layer_cap)
    for l_idx in ordered_l_idxs:
        base = l_idx * num_experts
        for e in range(cap_e):
            b = card_slot_bytes[base + e]
            if used_bytes + b > budget_bytes:
                return resident, res_counts, used_bytes
            resident[base + e] = True
            res_counts[l_idx] += 1
            used_bytes += b
    return resident, res_counts, used_bytes


def _estimate_ref_step_s(trace: RouteTrace, cost_model: CostModel) -> float:
    """Estimate reference served decode step period (seconds) from first few steps when not given."""
    sample = trace.steps[: min(8, len(trace.steps))]
    step_times = []
    for st in sample:
        t_us = 0.0
        for w in st:
            _, w_us, _ = cost_model.wave_time_us(
                len(w.distinct_experts), 0, is_full_layer=False, pull_active=False
            )
            t_us += w_us
        step_times.append(t_us * 1e-6)
    return max(1e-4, sum(step_times) / max(1, len(step_times)))


def simulate_arm(
    trace: RouteTrace,
    *,
    arm: str,
    vram_budget_bytes: int,
    cost_model: CostModel,
    policy: PolicyConfig,
    preset: Optional[FamilyPreset] = None,
    cards: int = 1,
    pinned_whole_layers: int = 0,
    expert_bytes_default: Optional[int] = None,
    expert_bytes_override: Optional[Dict[Tuple[int, int], int]] = None,
    expert_code_override: Optional[Dict[Tuple[int, int], int]] = None,
    non_promotable: Optional[Set[Tuple[int, int]]] = None,
    static_init_mode: str = "bottom_up",
    ref_step_s: Optional[float] = None,
    allow_below_p_min: bool = False,
) -> ArmResult:
    """Run one simulation arm on `trace`.

    Supported `arm` values:
      - `"static_max"` / `"static_small"` / `"static"`: zero swapping.
      - `"adaptive_per_layer"`: P whole-pinned layers + per-layer dynamic quota (<= 511 local slots/layer).
      - `"adaptive_global"`: P whole-pinned layers + global dynamic pool across L - P remote layers.
    """
    if arm not in ("static_max", "static_small", "static", "adaptive_per_layer", "adaptive_global"):
        raise ValueError(f"Unsupported arm {arm!r}")
    if policy.clock_mode not in ("steps", "simulated", "recording"):
        raise ValueError(f"Unsupported clock_mode {policy.clock_mode!r}; expected steps, simulated, or recording")

    layers = trace.layers
    n_layers = len(layers)
    num_experts = trace.num_experts
    layer_to_idx = {l: idx for idx, l in enumerate(layers)}
    priority_layers = build_layer_priority_order(layers, preset, trace.observed_visits_per_step)
    priority_l_idxs = [layer_to_idx[l] for l in priority_layers]

    if expert_bytes_default is None:
        expert_bytes_default = preset.expert_bytes if preset is not None else int(round(12.0 * MIB))

    card_slot_bytes, pull_bytes, code_class, code_slot_bytes = _build_expert_maps(
        layers, num_experts, expert_bytes_default, cards, expert_bytes_override, expert_code_override
    )
    non_promotable_cids: Set[int] = set()
    if non_promotable:
        for l_id, e_id in non_promotable:
            if l_id in layer_to_idx and 0 <= e_id < num_experts:
                non_promotable_cids.add(layer_to_idx[l_id] * num_experts + e_id)

    is_adaptive = arm in ("adaptive_per_layer", "adaptive_global")
    is_per_layer = arm == "adaptive_per_layer"

    # 1. Allocate immutable whole-pinned layers P (never evicted!)
    pinned_l_idxs: List[int] = []
    pinned_bytes = 0
    if is_adaptive:
        for l_idx in priority_l_idxs:
            if len(pinned_l_idxs) >= pinned_whole_layers:
                break
            base = l_idx * num_experts
            layer_b = sum(card_slot_bytes[base : base + num_experts])
            if pinned_bytes + layer_b <= vram_budget_bytes:
                pinned_l_idxs.append(l_idx)
                pinned_bytes += layer_b
            else:
                break
        required_p_min = preset.default_p_min if preset is not None else 0
        if required_p_min > 0 and len(pinned_l_idxs) < required_p_min and not allow_below_p_min:
            raise ValueError(
                f"Preset {preset.name!r} requires at least P_min={required_p_min} immutable whole-pinned layers, "
                f"but arm {arm!r} pinned only {len(pinned_l_idxs)} "
                f"(requested={pinned_whole_layers}, budget={vram_budget_bytes / GIB:.2f} GiB, layers={n_layers}). "
                "Increase VRAM budget/P or pass allow_below_p_min=True (--allow-below-p-min) for diagnostics only."
            )
    pinned_set: Set[int] = set(pinned_l_idxs)
    remote_l_idxs: List[int] = [l_idx for l_idx in priority_l_idxs if l_idx not in pinned_set]

    n_cells = n_layers * num_experts
    resident = [False] * n_cells
    res_counts = [0] * n_layers
    for l_idx in pinned_l_idxs:
        base = l_idx * num_experts
        for e in range(num_experts):
            resident[base + e] = True
        res_counts[l_idx] = num_experts

    rem_budget_bytes = max(0, vram_budget_bytes - pinned_bytes)

    pool_key_to_id: Dict[Tuple[int, int], int] = {}
    cell_pool_id = [-1] * n_cells
    pool_total_slots: List[int] = []
    pool_free_slots: List[int] = []
    pool_active_set: List[Set[int]] = []
    pool_staging_count: List[int] = []
    pool_retiring_count: List[int] = []
    k_stage_total = 0
    needs_staging = False
    layer_slot_caps = [0] * n_layers
    for l_idx in pinned_l_idxs:
        layer_slot_caps[l_idx] = num_experts

    def _get_or_create_pool(pk: Tuple[int, int]) -> int:
        pid = pool_key_to_id.get(pk)
        if pid is None:
            pid = len(pool_total_slots)
            pool_key_to_id[pk] = pid
            pool_total_slots.append(0)
            pool_free_slots.append(0)
            pool_active_set.append(set())
            pool_staging_count.append(0)
            pool_retiring_count.append(0)
        return pid

    if not is_adaptive:
        if static_init_mode == "even" and n_layers > 0:
            min_slot_b = min(card_slot_bytes) if card_slot_bytes else 1
            total_slots = rem_budget_bytes // min_slot_b
            q_base = total_slots // n_layers
            q_rem = total_slots % n_layers
            for pos, l_idx in enumerate(priority_l_idxs):
                q = min(num_experts, q_base + (1 if pos < q_rem else 0))
                base = l_idx * num_experts
                used_l = 0
                for e in range(q):
                    if card_slot_bytes[base + e] <= rem_budget_bytes:
                        resident[base + e] = True
                        res_counts[l_idx] += 1
                        rem_budget_bytes -= card_slot_bytes[base + e]
                        used_l += 1
                layer_slot_caps[l_idx] = used_l
        else:
            res_map, r_counts, _ = _fill_bottom_up(priority_l_idxs, num_experts, card_slot_bytes, vram_budget_bytes)
            resident = res_map
            res_counts = r_counts
            for l_idx in range(n_layers):
                layer_slot_caps[l_idx] = res_counts[l_idx]
        active_slots_init = sum(res_counts)
        k_stage_total = 0
    elif is_per_layer:
        # Arm 3: per-layer dynamic quota strictly <= MAX_V1_LOCAL_SLOTS (511)
        if remote_l_idxs and rem_budget_bytes > 0:
            avg_slot_b = sum(
                card_slot_bytes[l_idx * num_experts + e]
                for l_idx in remote_l_idxs
                for e in range(num_experts)
            ) / max(1, len(remote_l_idxs) * num_experts)
            total_dyn_slots = int(rem_budget_bytes // max(1, int(round(avg_slot_b))))
            max_cap_per_layer = min(num_experts, MAX_V1_LOCAL_SLOTS)

            quotas = {l_idx: 0 for l_idx in remote_l_idxs}
            remaining = min(total_dyn_slots, len(remote_l_idxs) * max_cap_per_layer)
            while remaining > 0:
                eligible = [l_idx for l_idx in remote_l_idxs if quotas[l_idx] < max_cap_per_layer]
                if not eligible:
                    break
                share = max(1, remaining // len(eligible))
                progressed = False
                for l_idx in eligible:
                    if remaining <= 0:
                        break
                    add = min(share, max_cap_per_layer - quotas[l_idx], remaining)
                    quotas[l_idx] += add
                    remaining -= add
                    if add > 0:
                        progressed = True
                if not progressed:
                    break

            for l_idx in remote_l_idxs:
                cap_l = quotas[l_idx]
                assert cap_l <= MAX_V1_LOCAL_SLOTS, f"Arm 3 exceeded 511 local slot cap: {cap_l}"
                layer_slot_caps[l_idx] = cap_l
                base = l_idx * num_experts
                cc_counts: Dict[int, List[int]] = defaultdict(list)
                for e in range(num_experts):
                    cc = code_class[base + e]
                    cc_counts[cc].append(base + e)
                    pid = _get_or_create_pool((l_idx, cc))
                    cell_pool_id[base + e] = pid

                if cap_l <= 0:
                    continue
                if cap_l == num_experts:
                    for cc, cids in cc_counts.items():
                        pid = pool_key_to_id[(l_idx, cc)]
                        pool_total_slots[pid] = len(cids)
                        for cid in cids:
                            resident[cid] = True
                            pool_active_set[pid].add(cid)
                    res_counts[l_idx] = num_experts
                    continue

                cc_order = sorted(cc_counts.keys())
                cc_caps: Dict[int, int] = {}
                assigned = 0
                for cc in cc_order:
                    c_share = (cap_l * len(cc_counts[cc])) // num_experts
                    cc_caps[cc] = min(len(cc_counts[cc]), c_share)
                    assigned += cc_caps[cc]
                rem_c = cap_l - assigned
                for cc in cc_order:
                    if rem_c <= 0:
                        break
                    room = len(cc_counts[cc]) - cc_caps[cc]
                    add = min(room, rem_c)
                    cc_caps[cc] += add
                    rem_c -= add

                for cc in cc_order:
                    c_cap = cc_caps[cc]
                    if c_cap <= 0:
                        continue
                    pid = pool_key_to_id[(l_idx, cc)]
                    pool_total_slots[pid] = c_cap
                    if c_cap < len(cc_counts[cc]):
                        needs_staging = True
                    ks = min(policy.k_stage, max(0, c_cap - 1)) if (policy.k_stage > 0 and c_cap >= 2) else 0
                    init_active = c_cap - ks
                    pool_free_slots[pid] = ks
                    k_stage_total += ks
                    for cid in cc_counts[cc][:init_active]:
                        resident[cid] = True
                        pool_active_set[pid].add(cid)
                        res_counts[l_idx] += 1
        active_slots_init = sum(res_counts)
    else:
        # Arm 4: global pool across all L - P remote layers (per code class)
        if remote_l_idxs and rem_budget_bytes > 0:
            cc_cells: Dict[int, List[int]] = defaultdict(list)
            for l_idx in remote_l_idxs:
                base = l_idx * num_experts
                for e in range(num_experts):
                    cid = base + e
                    cc = code_class[cid]
                    cc_cells[cc].append(cid)
                    pid = _get_or_create_pool((-1, cc))
                    cell_pool_id[cid] = pid

            cc_total_bytes = {
                cc: sum(card_slot_bytes[cid] for cid in cids) for cc, cids in cc_cells.items()
            }
            grand_remote_bytes = max(1, sum(cc_total_bytes.values()))
            cc_order = sorted(cc_cells.keys())
            bytes_left = rem_budget_bytes
            cc_slot_caps: Dict[int, int] = {}
            for cc in cc_order:
                slot_b = max(1, code_slot_bytes[cc])
                alloc_b = min(bytes_left, int(rem_budget_bytes * (cc_total_bytes[cc] / grand_remote_bytes)))
                cap_c = min(len(cc_cells[cc]), alloc_b // slot_b)
                cc_slot_caps[cc] = cap_c
                bytes_left -= cap_c * slot_b
            for cc in cc_order:
                slot_b = max(1, code_slot_bytes[cc])
                room = len(cc_cells[cc]) - cc_slot_caps[cc]
                extra = min(room, bytes_left // slot_b)
                if extra > 0:
                    cc_slot_caps[cc] += extra
                    bytes_left -= extra * slot_b

            for cc in cc_order:
                c_cap = cc_slot_caps[cc]
                if c_cap <= 0:
                    continue
                pid = pool_key_to_id[(-1, cc)]
                pool_total_slots[pid] = c_cap
                if c_cap < len(cc_cells[cc]):
                    needs_staging = True
                ks = min(policy.k_stage, max(0, c_cap - 1)) if (policy.k_stage > 0 and c_cap >= 2) else 0
                init_active = c_cap - ks
                pool_free_slots[pid] = ks
                k_stage_total += ks

                if policy.global_init_fill == "even":
                    by_layer: Dict[int, List[int]] = defaultdict(list)
                    for cid in cc_cells[cc]:
                        by_layer[cid // num_experts].append(cid)
                    picked = 0
                    round_idx = 0
                    while picked < init_active:
                        progressed = False
                        for l_idx in remote_l_idxs:
                            cids_l = by_layer.get(l_idx)
                            if cids_l and round_idx < len(cids_l):
                                cid = cids_l[round_idx]
                                resident[cid] = True
                                pool_active_set[pid].add(cid)
                                res_counts[l_idx] += 1
                                picked += 1
                                progressed = True
                                if picked >= init_active:
                                    break
                        if not progressed:
                            break
                        round_idx += 1
                else:
                    for cid in cc_cells[cc][:init_active]:
                        resident[cid] = True
                        pool_active_set[pid].add(cid)
                        res_counts[cid // num_experts] += 1
        active_slots_init = sum(res_counts)

    if is_per_layer:
        for l_idx in remote_l_idxs:
            assert res_counts[l_idx] <= MAX_V1_LOCAL_SLOTS

    if is_adaptive and policy.pull_mib_per_wave > 0.0 and needs_staging and k_stage_total == 0:
        raise ValueError(
            f"Adaptive arm {arm!r} has 0 free staging slots (k_stage={policy.k_stage}, "
            f"max_pool_capacity={max(pool_total_slots)}) while pull_mib_per_wave={policy.pull_mib_per_wave} > 0; "
            "every promotion requires at least 1 staging slot (set k_stage >= 1 with pool capacity >= 2, "
            "or set pull_mib_per_wave=0.0 for static comparison)."
        )

    # Clock setup:
    # - `steps`: clock unit = decode steps (`step_ord`, 1.0 per step).
    # - `simulated`: clock unit = simulated served seconds.
    # - `recording`: clock unit = trace recording wall-clock seconds (falls back to simulated if absent).
    effective_clock_mode = policy.clock_mode
    if effective_clock_mode == "recording" and not trace.has_timestamps:
        effective_clock_mode = "simulated"

    if effective_clock_mode == "steps":
        step_period_s = (
            policy.ref_step_ms * 1e-3
            if policy.ref_step_ms is not None and policy.ref_step_ms > 0.0
            else (ref_step_s if ref_step_s is not None and ref_step_s > 0.0 else _estimate_ref_step_s(trace, cost_model))
        )
        tau_short_u = (
            policy.tau_short_steps
            if policy.tau_short_steps is not None
            else max(1.0, policy.tau_short_s / step_period_s)
        )
        tau_long_u = (
            policy.tau_long_steps
            if policy.tau_long_steps is not None
            else max(tau_short_u, policy.tau_long_s / step_period_s)
        )
        hold_u_base = (
            policy.hold_steps
            if policy.hold_steps is not None
            else max(0.0, policy.hold_time_s / step_period_s)
        )
        throttle_eval_u = (
            policy.throttle_eval_steps
            if policy.throttle_eval_steps is not None
            else max(1.0, policy.throttle_eval_s / step_period_s)
        )
        victim_refresh_u = max(1.0, policy.victim_refresh_interval_units)
    else:
        tau_short_u = max(1e-6, policy.tau_short_s)
        tau_long_u = max(tau_short_u, policy.tau_long_s)
        hold_u_base = max(0.0, policy.hold_time_s)
        throttle_eval_u = max(1e-3, policy.throttle_eval_s)
        victim_refresh_u = min(policy.victim_refresh_interval_units, 0.25)

    ewma_short = [0.0] * n_cells
    ewma_long = [0.0] * n_cells
    last_clock = [0.0] * n_cells
    installed_clock = [0.0] * n_cells
    inv_tau_short = 1.0 / max(1e-6, tau_short_u)
    inv_tau_long = 1.0 / max(1e-6, tau_long_u)
    short_w = policy.short_weight
    long_w = 1.0 - short_w
    layer_visit_weights = _effective_layer_visits(layers, preset, trace.observed_visits_per_step, policy.visits_mode)

    cell_weight_per_mib = [0.0] * n_cells
    for l_idx in range(n_layers):
        vw = layer_visit_weights[l_idx]
        base = l_idx * num_experts
        for e in range(num_experts):
            cid = base + e
            cell_weight_per_mib[cid] = vw / (card_slot_bytes[cid] / MIB)

    in_flight: deque[_InFlightPull] = deque()
    in_flight_cands: Set[int] = set()
    earmarked_victims: Set[int] = set()
    ready_to_publish: List[_InFlightPull] = []
    retiring_queue: deque[Tuple[int, int]] = deque()
    pull_bytes_per_wave = max(0.0, policy.pull_mib_per_wave * MIB)

    effective_hysteresis = policy.hysteresis
    effective_hold_u = hold_u_base
    active_swap_evals: deque[_SwapEvalRecord] = deque()
    swap_eval_by_cand: Dict[int, List[_SwapEvalRecord]] = defaultdict(list)
    swap_eval_by_victim: Dict[int, List[_SwapEvalRecord]] = defaultdict(list)
    matured_swaps = 0
    matured_hits_gained = 0
    matured_hits_lost = 0
    pull_break_even_hits = max(
        1.0,
        (
            (expert_bytes_default / max(1.0, pull_bytes_per_wave if pull_bytes_per_wave > 0 else MIB))
            * (cost_model.t_wave_rtt_us * (cost_model.pull_overhead_pct / 100.0))
        )
        / max(1.0, cost_model.t_spark_per_cold_expert_us),
    )

    n_pools = len(pool_total_slots)
    pool_victim_cache: List[List[int]] = [[] for _ in range(n_pools)]
    pool_victim_cache_clock: List[float] = [-1e9] * n_pools

    def _cell_short_long_rates(cid: int, now_u: float, elapsed_u: float) -> Tuple[float, float]:
        dt = now_u - last_clock[cid]
        if dt > 0.0:
            s_val = ewma_short[cid] * math.exp(-dt * inv_tau_short)
            l_val = ewma_long[cid] * math.exp(-dt * inv_tau_long)
        else:
            s_val = ewma_short[cid]
            l_val = ewma_long[cid]
        if s_val <= 0.0 and l_val <= 0.0:
            return 0.0, 0.0
        eff_t = max(elapsed_u, 1e-3)
        norm_s = tau_short_u * (1.0 - math.exp(-eff_t * inv_tau_short))
        norm_l = tau_long_u * (1.0 - math.exp(-eff_t * inv_tau_long))
        return s_val / max(1e-6, norm_s), l_val / max(1e-6, norm_l)

    def _cell_utility(cid: int, now_u: float, elapsed_u: float) -> float:
        r_s, r_l = _cell_short_long_rates(cid, now_u, elapsed_u)
        if r_s <= 0.0 and r_l <= 0.0:
            return 0.0
        return (short_w * r_s + long_w * r_l) * cell_weight_per_mib[cid]

    def _select_victim(
        pid: int,
        now_u: float,
        elapsed_u: float,
        *,
        blocked_full_layers: Optional[Set[int]] = None,
        extra_excluded: Optional[Set[int]] = None,
    ) -> Tuple[Optional[int], float]:
        active = pool_active_set[pid]
        if not active:
            return None, float("inf")
        if len(active) <= 1024:
            best_v: Optional[int] = None
            best_u = float("inf")
            for cid in active:
                if cid in earmarked_victims or (extra_excluded and cid in extra_excluded):
                    continue
                if blocked_full_layers and (cid // num_experts) in blocked_full_layers:
                    continue
                if now_u - installed_clock[cid] < effective_hold_u:
                    continue
                u = _cell_utility(cid, now_u, elapsed_u)
                if u < best_u or (u == best_u and (best_v is None or cid < best_v)):
                    best_u = u
                    best_v = cid
            return best_v, best_u

        if not pool_victim_cache[pid] or (now_u - pool_victim_cache_clock[pid] >= victim_refresh_u):
            scored = [
                (_cell_utility(cid, now_u, elapsed_u), cid)
                for cid in active
                if cid not in earmarked_victims and (now_u - installed_clock[cid] >= effective_hold_u)
            ]
            scored.sort()
            pool_victim_cache[pid] = [cid for _, cid in scored[:128]]
            pool_victim_cache_clock[pid] = now_u

        best_v = None
        best_u = float("inf")
        keep: List[int] = []
        for cid in pool_victim_cache[pid]:
            if cid not in active or cid in earmarked_victims:
                continue
            if now_u - installed_clock[cid] < effective_hold_u:
                continue
            keep.append(cid)
            if extra_excluded and cid in extra_excluded:
                continue
            if blocked_full_layers and (cid // num_experts) in blocked_full_layers:
                continue
            u = _cell_utility(cid, now_u, elapsed_u)
            if u < best_u or (u == best_u and (best_v is None or cid < best_v)):
                best_u = u
                best_v = cid
        pool_victim_cache[pid] = keep
        if best_v is None and blocked_full_layers:
            for cid in active:
                if cid in earmarked_victims or (extra_excluded and cid in extra_excluded):
                    continue
                if (cid // num_experts) in blocked_full_layers:
                    continue
                if now_u - installed_clock[cid] < effective_hold_u:
                    continue
                u = _cell_utility(cid, now_u, elapsed_u)
                if u < best_u or (u == best_u and (best_v is None or cid < best_v)):
                    best_u = u
                    best_v = cid
        return best_v, best_u

    def _allow_full_s_layer_break(
        victim_l_idx: int,
        pid: int,
        cand_pool_list: Sequence[Tuple[float, int]],
        now_u: float,
        elapsed_u: float,
        layer_wave_rate_per_clock_unit: float,
    ) -> bool:
        """Check whether breaking open a currently-full layer inside S is net latency positive.

        Uses a 1.5-sigma Poisson LCB/UCB guard after >= 1 `tau_short` warmup window so sampling
        variance on flat uniform traffic never falsely destroys a full-layer Spark wave skip.
        """
        if not policy.enforce_wave_break_guard:
            return True
        if elapsed_u < tau_short_u:
            return False
        base = victim_l_idx * num_experts
        eff_n = max(1.0, min(elapsed_u, tau_long_u))
        z_sigma = 1.5

        layer_victims: List[float] = []
        for e in range(num_experts):
            cid = base + e
            if resident[cid] and cell_pool_id[cid] == pid and cid not in earmarked_victims:
                if now_u - installed_clock[cid] >= effective_hold_u:
                    r_s, r_l = _cell_short_long_rates(cid, now_u, elapsed_u)
                    r_hi = max(r_s, r_l)
                    v_ucb = r_hi + z_sigma * math.sqrt((r_hi + 1.0 / eff_n) / eff_n)
                    layer_victims.append(v_ucb * cell_weight_per_mib[cid])
        if not layer_victims:
            return False
        layer_victims.sort()

        cand_conservative: List[float] = []
        for _, c_cid in cand_pool_list:
            r_s, r_l = _cell_short_long_rates(c_cid, now_u, elapsed_u)
            r_lo = min(r_s, r_l)
            c_lcb = max(0.0, r_lo - z_sigma * math.sqrt((r_lo + 1.0 / eff_n) / eff_n))
            if c_lcb > 0.0:
                cand_conservative.append(c_lcb * cell_weight_per_mib[c_cid])
        if not cand_conservative:
            return False
        cand_conservative.sort(reverse=True)

        b_count = min(len(layer_victims), len(cand_conservative), max(1, num_experts // 2))
        if b_count <= 0:
            return False
        slot_mib = card_slot_bytes[base] / MIB
        net_hit_rate_gain = 0.0
        for i in range(b_count):
            c_u = cand_conservative[i]
            v_u = layer_victims[i]
            if c_u > effective_hysteresis * v_u:
                net_hit_rate_gain += (c_u - v_u) * slot_mib
        saving_us_per_unit = net_hit_rate_gain * cost_model.t_spark_per_cold_expert_us
        break_cost_us_per_unit = layer_wave_rate_per_clock_unit * cost_model.t_wave_rtt_us
        return saving_us_per_unit > break_cost_us_per_unit

    def _allow_empty_layer_open(
        cand_l_idx: int,
        pid: int,
        cand_pool_list: Sequence[Tuple[float, int]],
        now_u: float,
        elapsed_u: float,
        layer_wave_rate_per_clock_unit: float,
    ) -> bool:
        """Check whether opening a 0-resident remote layer is worth its `t_split_combine_us` overhead.

        Pairs 1.5-sigma LCB top candidates in `cand_l_idx` 1-to-1 against UCB coldest eligible
        non-full-layer victims in `pid` so flat uniform noise does not turn empty Spark layers
        into fragmented split layers.
        """
        if not policy.enforce_wave_break_guard or cost_model.t_split_combine_us <= 0.0:
            return True
        if elapsed_u < tau_short_u:
            return False
        eff_n = max(1.0, min(elapsed_u, tau_long_u))
        z_sigma = 1.5
        base = cand_l_idx * num_experts
        slot_mib = card_slot_bytes[base] / MIB

        cand_conservative: List[float] = []
        for _, c_cid in cand_pool_list:
            if c_cid // num_experts != cand_l_idx:
                continue
            r_s, r_l = _cell_short_long_rates(c_cid, now_u, elapsed_u)
            r_lo = min(r_s, r_l)
            c_lcb = max(0.0, r_lo - z_sigma * math.sqrt((r_lo + 1.0 / eff_n) / eff_n))
            if c_lcb > 0.0:
                cand_conservative.append(c_lcb * cell_weight_per_mib[c_cid])
        if not cand_conservative:
            return False
        cand_conservative.sort(reverse=True)

        # Only compare against eligible victims in NON-FULL layers (full layers have their own guard)
        victim_protective: List[float] = []
        active = pool_active_set[pid]
        sample_pool = active if len(active) <= 1024 else pool_victim_cache[pid]
        for v_cid in sample_pool:
            if v_cid in earmarked_victims or now_u - installed_clock[v_cid] < effective_hold_u:
                continue
            if res_counts[v_cid // num_experts] == num_experts:
                continue
            r_s, r_l = _cell_short_long_rates(v_cid, now_u, elapsed_u)
            r_hi = max(r_s, r_l)
            v_ucb = r_hi + z_sigma * math.sqrt((r_hi + 1.0 / eff_n) / eff_n)
            victim_protective.append(v_ucb * cell_weight_per_mib[v_cid])
        if not victim_protective:
            return False
        victim_protective.sort()

        b_count = min(len(cand_conservative), len(victim_protective), max(1, num_experts // 2))
        net_hit_rate_gain = 0.0
        for i in range(b_count):
            c_u = cand_conservative[i]
            v_u = victim_protective[i]
            if c_u > effective_hysteresis * v_u:
                net_hit_rate_gain += (c_u - v_u) * slot_mib
        saving_us_per_unit = net_hit_rate_gain * cost_model.t_spark_per_cold_expert_us
        open_cost_us_per_unit = layer_wave_rate_per_clock_unit * cost_model.t_split_combine_us
        return saving_us_per_unit > open_cost_us_per_unit
    # Prefill waves grouped by the decode step right before them (v1 unmasked contract!)
    prefill_by_after_step: Dict[int, List[PrefillWaveRecord]] = defaultdict(list)
    for pw in trace.prefill_waves:
        prefill_by_after_step[pw.after_decode_step].append(pw)
    prefill_waves_count = 0
    prefill_full_skips = 0
    prefill_distinct_total = 0
    prefill_distinct_resident = 0

    def _eval_prefill_waves(after_step_ord: int) -> None:
        nonlocal prefill_waves_count, prefill_full_skips, prefill_distinct_total, prefill_distinct_resident
        pws = prefill_by_after_step.get(after_step_ord)
        if not pws:
            return
        for pw in pws:
            l_idx = layer_to_idx[pw.layer_id]
            base = l_idx * num_experts
            prefill_waves_count += 1
            is_full = res_counts[l_idx] == num_experts
            if is_full:
                prefill_full_skips += 1
                prefill_distinct_total += len(pw.distinct_experts)
                prefill_distinct_resident += len(pw.distinct_experts)
            else:
                # v1 unmasked prefill: partial layer executes full Spark wave (0 pull gaps, 0 partial split)
                prefill_distinct_total += len(pw.distinct_experts)
                prefill_distinct_resident += sum(1 for e in pw.distinct_experts if resident[base + e])

    # Evaluate any prefill waves occurring before decode step 0
    _eval_prefill_waves(-1)

    sim_clock_s = 0.0
    distinct_total = 0
    distinct_hits = 0
    remote_distinct_total = 0
    remote_distinct_hits = 0
    route_total = 0
    route_hits = 0
    total_waves = 0
    full_layer_waves = 0
    all_resident_waves = 0
    partial_waves = 0
    partial_all_hot_waves = 0
    pull_active_waves = 0
    total_swaps = 0
    total_bytes_pulled = 0.0
    k_stage_stalls = 0
    step_moe_us_list: List[float] = []
    step_total_us_list: List[float] = []
    max_observed_per_layer = max(res_counts) if res_counts else 0
    recent_cold_cids: Dict[int, int] = {}

    for step_ord, step_waves in enumerate(trace.steps):
        # 1. Retire slots whose epoch delay has elapsed at step start
        while retiring_queue and retiring_queue[0][0] <= step_ord:
            _, r_pid = retiring_queue.popleft()
            pool_retiring_count[r_pid] -= 1
            pool_free_slots[r_pid] += 1

        step_moe_us = 0.0
        step_total_us = 0.0
        step_cold_touched: Set[int] = set()
        step_end_rec_s = sim_clock_s
        n_w_step = max(1, len(step_waves))

        for w_pos, w in enumerate(step_waves):
            total_waves += 1
            l_idx = layer_to_idx[w.layer_id]
            base = l_idx * num_experts

            if effective_clock_mode == "steps":
                now_u = float(step_ord) + (w_pos / n_w_step)
            elif effective_clock_mode == "recording" and w.ts_s is not None:
                now_u = w.ts_s
                step_end_rec_s = w.ts_s
            else:
                now_u = sim_clock_s

            is_full = res_counts[l_idx] == num_experts
            d_total = len(w.distinct_experts)
            d_hot = 0
            if is_full:
                d_hot = d_total
                r_hit = w.total_routes
                full_layer_waves += 1
                all_resident_waves += 1
            else:
                for e in w.distinct_experts:
                    cid = base + e
                    if resident[cid]:
                        d_hot += 1
                    elif is_adaptive and l_idx not in pinned_set and cid not in non_promotable_cids:
                        step_cold_touched.add(cid)
                r_hit = 0
                for e, cnt in w.route_counts:
                    if resident[base + e]:
                        r_hit += cnt
                partial_waves += 1
                if d_hot == d_total:
                    all_resident_waves += 1
                    partial_all_hot_waves += 1

            distinct_total += d_total
            distinct_hits += d_hot
            route_total += w.total_routes
            route_hits += r_hit
            if l_idx not in pinned_set:
                remote_distinct_total += d_total
                remote_distinct_hits += d_hot

            d_cold = d_total - d_hot
            spark_will_run = (not is_full) and (d_cold > 0 or not cost_model.skip_zero_cold_wave)
            pull_active_wave = False
            if is_adaptive and spark_will_run and pull_bytes_per_wave > 0.0 and in_flight:
                wave_budget = pull_bytes_per_wave
                while wave_budget > 0.0 and in_flight:
                    cur = in_flight[0]
                    xfer = min(wave_budget, cur.remaining_bytes)
                    if xfer > 0.0:
                        cur.remaining_bytes -= xfer
                        wave_budget -= xfer
                        total_bytes_pulled += xfer
                        pull_active_wave = True
                    if cur.remaining_bytes <= 1e-9:
                        in_flight.popleft()
                        ready_to_publish.append(cur)
                if pull_active_wave:
                    pull_active_waves += 1

            moe_us, wave_us, _ = cost_model.wave_time_us(
                d_total,
                d_hot,
                is_full_layer=is_full,
                pull_active=pull_active_wave,
            )
            step_moe_us += moe_us
            step_total_us += wave_us
            sim_clock_s += wave_us * 1e-6

            if is_adaptive:
                for e in w.distinct_experts:
                    cid = base + e
                    dt = now_u - last_clock[cid]
                    if dt > 0.0:
                        ewma_short[cid] *= math.exp(-dt * inv_tau_short)
                        ewma_long[cid] *= math.exp(-dt * inv_tau_long)
                        last_clock[cid] = now_u
                    ewma_short[cid] += 1.0
                    ewma_long[cid] += 1.0
                    if swap_eval_by_cand:
                        recs = swap_eval_by_cand.get(cid)
                        if recs:
                            for rec in recs:
                                rec.hits_gained += 1
                    if swap_eval_by_victim:
                        recs = swap_eval_by_victim.get(cid)
                        if recs:
                            for rec in recs:
                                rec.hits_lost += 1

        step_moe_us_list.append(step_moe_us)
        step_total_us_list.append(step_total_us)

        if not is_adaptive:
            _eval_prefill_waves(step_ord)
            continue

        if effective_clock_mode == "steps":
            end_now_u = float(step_ord + 1)
            elapsed_u = end_now_u
        elif effective_clock_mode == "recording":
            end_now_u = step_end_rec_s
            elapsed_u = max(end_now_u, 1e-3)
        else:
            end_now_u = sim_clock_s
            elapsed_u = max(end_now_u, 1e-3)

        # 2. Atomic step-boundary publication of completed pulls
        if ready_to_publish:
            for done in ready_to_publish:
                pid = done.pool_id
                pool_staging_count[pid] -= 1
                in_flight_cands.discard(done.cand_cid)

                c_l = done.cand_cid // num_experts
                assert c_l not in pinned_set, "Cannot publish into immutable pinned layer"
                if not resident[done.cand_cid]:
                    resident[done.cand_cid] = True
                    res_counts[c_l] += 1
                    pool_active_set[pid].add(done.cand_cid)
                    installed_clock[done.cand_cid] = end_now_u
                else:
                    pool_free_slots[pid] += 1

                if done.victim_cid is not None:
                    v_cid = done.victim_cid
                    earmarked_victims.discard(v_cid)
                    v_l = v_cid // num_experts
                    assert v_l not in pinned_set, "Immutable whole-pinned layer must NEVER be evicted!"
                    if resident[v_cid]:
                        resident[v_cid] = False
                        res_counts[v_l] -= 1
                        pool_active_set[pid].discard(v_cid)
                        delay = max(1, policy.retire_delay_steps)
                        pool_retiring_count[pid] += 1
                        retiring_queue.append((step_ord + delay, pid))
                    if policy.enable_net_benefit_throttle:
                        ev = _SwapEvalRecord(
                            cand_cid=done.cand_cid,
                            victim_cid=v_cid,
                            eval_until_clock=end_now_u + throttle_eval_u,
                        )
                        active_swap_evals.append(ev)
                        swap_eval_by_cand[ev.cand_cid].append(ev)
                        swap_eval_by_victim[ev.victim_cid].append(ev)
                total_swaps += 1
                if res_counts[c_l] > max_observed_per_layer:
                    max_observed_per_layer = res_counts[c_l]
                if is_per_layer:
                    assert res_counts[c_l] <= MAX_V1_LOCAL_SLOTS
            ready_to_publish.clear()

        # 3. Mature shadow swap evaluations & update net-benefit throttle
        if policy.enable_net_benefit_throttle and active_swap_evals:
            while active_swap_evals and active_swap_evals[0].eval_until_clock <= end_now_u:
                ev = active_swap_evals.popleft()
                c_list = swap_eval_by_cand.get(ev.cand_cid)
                if c_list:
                    c_list.remove(ev)
                    if not c_list:
                        del swap_eval_by_cand[ev.cand_cid]
                v_list = swap_eval_by_victim.get(ev.victim_cid)
                if v_list:
                    v_list.remove(ev)
                    if not v_list:
                        del swap_eval_by_victim[ev.victim_cid]
                matured_swaps += 1
                matured_hits_gained += ev.hits_gained
                matured_hits_lost += ev.hits_lost
                if matured_swaps >= policy.throttle_min_swaps:
                    denom = matured_hits_lost + matured_swaps * pull_break_even_hits
                    ratio = matured_hits_gained / max(1.0, denom)
                    if ratio < 1.10:
                        effective_hysteresis = min(policy.max_hysteresis, effective_hysteresis * 1.40)
                        effective_hold_u = min(hold_u_base * 2.0, effective_hold_u * 1.25)
                    elif ratio >= 1.35:
                        effective_hysteresis = max(policy.hysteresis, effective_hysteresis * 0.90)
                        effective_hold_u = max(hold_u_base, effective_hold_u * 0.95)
                    matured_swaps = 0
                    matured_hits_gained = 0
                    matured_hits_lost = 0

        # 4. Track recently touched cold candidates & enqueue promotions at step boundary
        for cid in step_cold_touched:
            recent_cold_cids[cid] = step_ord

        if step_ord % 64 == 63 and len(recent_cold_cids) > 2048:
            cutoff_step = max(0, step_ord - 256)
            recent_cold_cids = {c: s for c, s in recent_cold_cids.items() if s >= cutoff_step and not resident[c]}

        if (
            pull_bytes_per_wave > 0.0
            and n_pools > 0
            and (step_ord % max(1, policy.decision_interval_steps) == 0)
            and len(in_flight) < policy.max_in_flight
            and recent_cold_cids
        ):
            slots_to_fill = policy.max_in_flight - len(in_flight)
            by_pool: Dict[int, List[Tuple[float, int]]] = defaultdict(list)
            for cid in list(recent_cold_cids.keys()):
                if resident[cid] or cid in in_flight_cands:
                    recent_cold_cids.pop(cid, None)
                    continue
                pid = cell_pool_id[cid]
                if pid < 0 or pool_total_slots[pid] <= 0:
                    continue
                u = _cell_utility(cid, end_now_u, elapsed_u)
                if u > 0.0:
                    by_pool[pid].append((u, cid))

            proposals: List[Tuple[float, int, int, Optional[int]]] = []
            # Step rate in the EXACT same clock units as EWMA utilities!
            if effective_clock_mode == "steps":
                step_rate_per_unit = 1.0  # 1 decode step per clock unit
            elif effective_clock_mode == "recording":
                step_rate_per_unit = (step_ord + 1) / max(elapsed_u, 1e-3)
            else:
                step_rate_per_unit = 1e6 / max(1.0, step_total_us)

            for pid, cand_list in by_pool.items():
                if not cand_list:
                    continue
                avail_free = pool_free_slots[pid]
                if avail_free <= 0:
                    k_stage_stalls += 1
                    continue
                cand_list.sort(reverse=True)
                max_picks = min(slots_to_fill, avail_free, len(cand_list))
                live_after = len(pool_active_set[pid]) + pool_staging_count[pid] + pool_retiring_count[pid]
                ks_reserve = min(policy.k_stage, max(0, pool_total_slots[pid] - 1)) if policy.k_stage > 0 else 0
                max_live = pool_total_slots[pid] - ks_reserve
                blocked_full: Set[int] = set()
                blocked_empty_cands: Set[int] = set()
                chosen_victims: Set[int] = set()
                cand_cursor = 0

                for _ in range(max_picks):
                    while cand_cursor < len(cand_list) and (cand_list[cand_cursor][1] // num_experts) in blocked_empty_cands:
                        cand_cursor += 1
                    if cand_cursor >= len(cand_list):
                        break
                    c_u, c_cid = cand_list[cand_cursor]
                    if live_after < max_live:
                        proposals.append((c_u, pid, c_cid, None))
                        live_after += 1
                        cand_cursor += 1
                        continue

                    chosen_v: Optional[int] = None
                    chosen_vu = float("inf")
                    while True:
                        v_cid, v_u = _select_victim(
                            pid,
                            end_now_u,
                            elapsed_u,
                            blocked_full_layers=blocked_full if blocked_full else None,
                            extra_excluded=chosen_victims if chosen_victims else None,
                        )
                        if v_cid is None or c_u < effective_hysteresis * v_u:
                            break
                        v_l_idx = v_cid // num_experts
                        if not is_per_layer and res_counts[v_l_idx] == num_experts:
                            layer_wave_rate = step_rate_per_unit * max(
                                1.0, trace.observed_visits_per_step.get(layers[v_l_idx], 1.0)
                            )
                            if not _allow_full_s_layer_break(
                                v_l_idx, pid, cand_list[cand_cursor:], end_now_u, elapsed_u, layer_wave_rate
                            ):
                                blocked_full.add(v_l_idx)
                                continue
                        c_l_idx = c_cid // num_experts
                        if not is_per_layer and res_counts[c_l_idx] == 0 and res_counts[v_l_idx] > 1:
                            c_wave_rate = step_rate_per_unit * max(
                                1.0, trace.observed_visits_per_step.get(layers[c_l_idx], 1.0)
                            )
                            if not _allow_empty_layer_open(
                                c_l_idx, pid, cand_list[cand_cursor:], end_now_u, elapsed_u, c_wave_rate
                            ):
                                blocked_empty_cands.add(c_l_idx)
                                chosen_v = None
                                break
                        chosen_v = v_cid
                        chosen_vu = v_u
                        break

                    if chosen_v is None:
                        if (c_cid // num_experts) in blocked_empty_cands:
                            cand_cursor += 1
                            continue
                        break
                    chosen_victims.add(chosen_v)
                    proposals.append((c_u - chosen_vu, pid, c_cid, chosen_v))
                    cand_cursor += 1

            proposals.sort(reverse=True)
            for _, pid, c_cid, v_cid in proposals:
                if slots_to_fill <= 0:
                    break
                if pool_free_slots[pid] <= 0:
                    k_stage_stalls += 1
                    continue
                if c_cid in in_flight_cands or (v_cid is not None and v_cid in earmarked_victims):
                    continue
                pool_free_slots[pid] -= 1
                pool_staging_count[pid] += 1
                in_flight_cands.add(c_cid)
                if v_cid is not None:
                    earmarked_victims.add(v_cid)
                p_bytes = float(pull_bytes[c_cid])
                in_flight.append(
                    _InFlightPull(
                        cand_cid=c_cid,
                        victim_cid=v_cid,
                        pool_id=pid,
                        remaining_bytes=p_bytes,
                        total_bytes=p_bytes,
                        enqueued_step=step_ord,
                        enqueued_clock=end_now_u,
                    )
                )
                slots_to_fill -= 1

        # Evaluate any unmasked prefill waves interleaved after this decode step
        _eval_prefill_waves(step_ord)

        # Verify hard pool slot conservation & immutable P invariants
        for pid in range(n_pools):
            occupied = (
                len(pool_active_set[pid])
                + pool_staging_count[pid]
                + pool_retiring_count[pid]
                + pool_free_slots[pid]
            )
            assert occupied == pool_total_slots[pid], (
                f"Pool {pid} slot conservation violated: {occupied} != {pool_total_slots[pid]}"
            )
        for l_idx in pinned_l_idxs:
            assert res_counts[l_idx] == num_experts, "Immutable whole-pinned layer lost an expert!"

    served_duration_s = sum(step_total_us_list) * 1e-6
    rec_duration_s = trace.recording_duration_s if trace.has_timestamps else 0.0
    rate_basis_s = rec_duration_s if (effective_clock_mode == "recording" and rec_duration_s > 0.0) else served_duration_s
    duration_min = max(rate_basis_s / 60.0, 1e-9)

    mean_moe_us = sum(step_moe_us_list) / max(1, len(step_moe_us_list))
    mean_total_us = sum(step_total_us_list) / max(1, len(step_total_us_list))
    sorted_steps = sorted(step_total_us_list)

    final_layer_counts = {layers[l_idx]: res_counts[l_idx] for l_idx in range(n_layers)}
    if is_per_layer:
        max_per_layer_slots = max((layer_slot_caps[l_idx] for l_idx in remote_l_idxs), default=0)
    else:
        max_per_layer_slots = max(max_observed_per_layer, max(res_counts) if res_counts else 0)

    return ArmResult(
        arm=arm,
        pinned_whole_layers=len(pinned_l_idxs),
        remote_layers=len(remote_l_idxs),
        vram_budget_gib=vram_budget_bytes / GIB,
        active_slots=active_slots_init,
        k_stage_slots=k_stage_total,
        max_per_layer_slots=max_per_layer_slots,
        pull_mib_per_wave=policy.pull_mib_per_wave if is_adaptive else 0.0,
        steps=trace.total_steps,
        waves=total_waves,
        clock_mode=effective_clock_mode,
        served_duration_s=served_duration_s,
        recording_duration_s=rec_duration_s,
        distinct_total=distinct_total,
        distinct_hits=distinct_hits,
        distinct_hit_rate_pct=100.0 * distinct_hits / max(1, distinct_total),
        remote_distinct_hit_rate_pct=100.0 * remote_distinct_hits / max(1, remote_distinct_total),
        route_hit_rate_pct=100.0 * route_hits / max(1, route_total),
        full_layer_wave_skip_pct=100.0 * full_layer_waves / max(1, total_waves),
        all_resident_wave_skip_pct=100.0 * all_resident_waves / max(1, total_waves),
        partial_all_hot_wave_skip_pct=100.0 * partial_all_hot_waves / max(1, partial_waves),
        prefill_waves=prefill_waves_count,
        prefill_full_layer_skip_pct=100.0 * prefill_full_skips / max(1, prefill_waves_count),
        prefill_distinct_resident_pct=100.0 * prefill_distinct_resident / max(1, prefill_distinct_total),
        total_swaps=total_swaps,
        swaps_per_min=total_swaps / duration_min,
        mib_pulled=total_bytes_pulled / MIB,
        pull_active_waves_pct=100.0 * pull_active_waves / max(1, total_waves),
        final_hysteresis=effective_hysteresis if is_adaptive else 0.0,
        k_stage_stalls=k_stage_stalls,
        predicted_moe_step_us=mean_moe_us,
        predicted_step_us=mean_total_us,
        p50_step_us=_percentile(sorted_steps, 50.0),
        p95_step_us=_percentile(sorted_steps, 95.0),
        p99_step_us=_percentile(sorted_steps, 99.0),
        pinned_layer_ids=tuple(layers[l_idx] for l_idx in pinned_l_idxs),
        final_layer_resident_counts=final_layer_counts,
    )


def _attach_baseline_comparison(result: ArmResult, baseline: ArmResult, pass_bar_pct: float) -> ArmResult:
    moe_imp = 100.0 * (baseline.predicted_moe_step_us - result.predicted_moe_step_us) / max(1e-9, baseline.predicted_moe_step_us)
    net_imp = 100.0 * (baseline.predicted_step_us - result.predicted_step_us) / max(1e-9, baseline.predicted_step_us)
    result.moe_improvement_vs_static_max_pct = moe_imp
    result.net_improvement_vs_static_max_pct = net_imp
    result.pass_bar_pct = pass_bar_pct
    result.passes_bar = net_imp >= pass_bar_pct
    return result


def run_four_arm_replay(
    trace: RouteTrace,
    *,
    vram_budget_bytes: int,
    small_vram_budget_bytes: Optional[int],
    small_budget_fraction: float = 0.85,
    cost_model: CostModel,
    policy: PolicyConfig,
    preset: Optional[FamilyPreset] = None,
    cards: int = 1,
    p_values: Optional[Sequence[int]] = None,
    pass_bar_pct: float = DEFAULT_PASS_BAR_PCT,
    expert_bytes_default: Optional[int] = None,
    expert_bytes_override: Optional[Dict[Tuple[int, int], int]] = None,
    expert_code_override: Optional[Dict[Tuple[int, int], int]] = None,
    non_promotable: Optional[Set[Tuple[int, int]]] = None,
    allow_below_p_min: bool = False,
) -> Dict[str, Any]:
    """Run all 4 #1520 R2.1 arms (plus optional P sweep for Arms 3 & 4) on one trace."""
    exp_b = expert_bytes_default
    if exp_b is None:
        exp_b = preset.expert_bytes if preset is not None else int(round(12.0 * MIB))
    card_exp_b = max(1, (exp_b + cards - 1) // cards)
    layer_bytes = card_exp_b * trace.num_experts
    p_max_fit = min(len(trace.layers), vram_budget_bytes // max(1, layer_bytes))

    if small_vram_budget_bytes is None:
        k_stage_reserve = max(1, policy.k_stage) * card_exp_b
        small_vram_budget_bytes = min(
            int(vram_budget_bytes * small_budget_fraction),
            max(0, vram_budget_bytes - k_stage_reserve),
        )

    required_p_min = preset.default_p_min if preset is not None else 0
    raw_p_values = [int(p) for p in p_values] if p_values else [required_p_min]
    if any(p < 0 for p in raw_p_values):
        raise ValueError(f"p_values must be non-negative, got {raw_p_values}")

    p_min_violations: List[str] = []
    if required_p_min > 0:
        below_req = sorted({p for p in raw_p_values if p < required_p_min})
        if below_req:
            p_min_violations.append(
                f"requested P={below_req} below preset {preset.name!r} mandatory P_min={required_p_min}"
            )
        if p_max_fit < required_p_min:
            p_min_violations.append(
                f"budget {vram_budget_bytes / GIB:.2f} GiB / {len(trace.layers)} layers fits at most "
                f"P_max_fit={p_max_fit} whole layers, below preset {preset.name!r} mandatory P_min={required_p_min}"
            )
        if p_min_violations and not allow_below_p_min:
            raise ValueError(
                "Mandatory P_min floor violated: "
                + "; ".join(p_min_violations)
                + ". Increase P/--vram-budget-gib or pass --allow-below-p-min for diagnostics only."
            )

    p_list = sorted({max(0, min(p_max_fit, p)) for p in raw_p_values})

    common_kwargs = dict(
        cost_model=cost_model,
        policy=policy,
        preset=preset,
        cards=cards,
        expert_bytes_default=exp_b,
        expert_bytes_override=expert_bytes_override,
        expert_code_override=expert_code_override,
        non_promotable=non_promotable,
        allow_below_p_min=allow_below_p_min,
    )

    arm1 = simulate_arm(trace, arm="static_max", vram_budget_bytes=vram_budget_bytes, **common_kwargs)
    _attach_baseline_comparison(arm1, arm1, pass_bar_pct)

    # Calibrate step-based clock consistently to Arm 1's served step time (or explicit --ref-step-ms)
    ref_step_s = (
        policy.ref_step_ms * 1e-3
        if policy.ref_step_ms is not None and policy.ref_step_ms > 0.0
        else max(1e-4, arm1.predicted_step_us * 1e-6)
    )

    arm2 = simulate_arm(
        trace, arm="static_small", vram_budget_bytes=small_vram_budget_bytes, ref_step_s=ref_step_s, **common_kwargs
    )
    _attach_baseline_comparison(arm2, arm1, pass_bar_pct)

    arm3_sweep: List[ArmResult] = []
    arm4_sweep: List[ArmResult] = []
    for p_val in p_list:
        r3 = simulate_arm(
            trace,
            arm="adaptive_per_layer",
            vram_budget_bytes=vram_budget_bytes,
            pinned_whole_layers=p_val,
            ref_step_s=ref_step_s,
            **common_kwargs,
        )
        _attach_baseline_comparison(r3, arm1, pass_bar_pct)
        arm3_sweep.append(r3)

        r4 = simulate_arm(
            trace,
            arm="adaptive_global",
            vram_budget_bytes=vram_budget_bytes,
            pinned_whole_layers=p_val,
            ref_step_s=ref_step_s,
            **common_kwargs,
        )
        _attach_baseline_comparison(r4, arm1, pass_bar_pct)
        arm4_sweep.append(r4)

    if required_p_min > 0:
        short_arms = [
            f"{r.arm}(P={r.pinned_whole_layers})"
            for r in (*arm3_sweep, *arm4_sweep)
            if r.pinned_whole_layers < required_p_min
        ]
        if short_arms:
            p_min_violations.append(
                f"actual pinned whole layers below P_min={required_p_min}: {', '.join(short_arms)}"
            )
            for r in (*arm3_sweep, *arm4_sweep):
                if r.pinned_whole_layers < required_p_min:
                    r.passes_bar = False
    p_min_violated = bool(p_min_violations)

    best_arm3 = min(arm3_sweep, key=lambda r: r.predicted_step_us)
    best_arm4 = min(arm4_sweep, key=lambda r: r.predicted_step_us)
    arm3_passes = best_arm3.passes_bar and not p_min_violated
    arm4_passes = best_arm4.passes_bar and not p_min_violated

    all_distinct = [len(w.distinct_experts) for st in trace.steps for w in st]
    mean_distinct = sum(all_distinct) / max(1, len(all_distinct))
    remote_wave_us = cost_model.t_wave_rtt_us + cost_model.t_spark_per_cold_expert_us * mean_distinct
    full_rtx_us = cost_model.t_rtx_base_us + cost_model.t_rtx_per_expert_us * mean_distinct
    full_skip_saving_us = remote_wave_us - full_rtx_us

    resolved_tau_short_steps = (
        policy.tau_short_steps if policy.tau_short_steps is not None else max(1.0, policy.tau_short_s / ref_step_s)
    )
    resolved_tau_long_steps = (
        policy.tau_long_steps
        if policy.tau_long_steps is not None
        else max(resolved_tau_short_steps, policy.tau_long_s / ref_step_s)
    )
    resolved_hold_steps = (
        policy.hold_steps if policy.hold_steps is not None else max(0.0, policy.hold_time_s / ref_step_s)
    )

    warnings: List[str] = []
    notes: List[str] = []
    check_dur_s = max(arm1.served_duration_s, arm1.recording_duration_s)
    if check_dur_s < SHORT_TRACE_WARNING_S:
        warnings.append(
            f"SHORT TRACE (served={arm1.served_duration_s:.2f}s, rec={arm1.recording_duration_s:.2f}s < {SHORT_TRACE_WARNING_S:.0f}s): "
            "diagnostic/smoke only — NOT valid for the multi-minute #1520 R2.1 online-policy gate."
        )
    if trace.duplicate_half_detected:
        if trace.duplicate_half_deduped:
            notes.append(
                f"EXACT DUPLICATE HALF detected and deduplicated via --dedup-repeat-half "
                f"({trace.total_steps} unique decode steps retained)."
            )
        else:
            warnings.append(
                "EXACT DUPLICATE HALF detected (waves[:N/2] == waves[N/2:]); pass --dedup-repeat-half for unique steps."
            )
    if p_min_violated:
        warnings.append(
            f"BELOW MANDATORY P_min={required_p_min} (diagnostic --allow-below-p-min override active): "
            + "; ".join(p_min_violations)
            + ". Deployment gate verdict forced to FAIL."
        )
    if preset is not None and len(trace.layers) < len(preset.routed_layers):
        warnings.append(
            f"PARTIAL LAYER TRACE: trace observed {len(trace.layers)}/{len(preset.routed_layers)} routed layers "
            f"of preset {preset.name!r} (likely pre-pinned layers omitted during capture)."
        )

    return {
        "trace": {
            "name": trace.name,
            "source_path": trace.source_path,
            "format": trace.format_name,
            "steps": trace.total_steps,
            "waves": trace.total_waves,
            "prefill_waves": len(trace.prefill_waves),
            "layers_observed": len(trace.layers),
            "layer_ids": trace.layers,
            "num_experts": trace.num_experts,
            "topk": trace.topk,
            "mean_num_requests": trace.mean_num_requests,
            "max_num_requests": trace.max_num_requests,
            "has_timestamps": trace.has_timestamps,
            "recording_duration_s": arm1.recording_duration_s,
            "served_duration_s": arm1.served_duration_s,
            "mean_distinct_per_wave": mean_distinct,
            "effective_full_layer_skip_saving_us": full_skip_saving_us,
            "duplicate_half_detected": trace.duplicate_half_detected,
            "duplicate_half_deduped": trace.duplicate_half_deduped,
            "kinds_seen": trace.kinds_seen,
            "skipped_records": trace.skipped_records,
        },
        "config": {
            "preset": preset.name if preset is not None else "custom",
            "cards": cards,
            "vram_budget_gib": vram_budget_bytes / GIB,
            "small_vram_budget_gib": small_vram_budget_bytes / GIB,
            "p_max_fit": p_max_fit,
            "p_min_required": required_p_min,
            "allow_below_p_min": allow_below_p_min,
            "p_values": p_list,
            "pass_bar_pct": pass_bar_pct,
            "clock_mode": best_arm3.clock_mode,
            "ref_step_ms": ref_step_s * 1e3,
            "resolved_tau_short_steps": resolved_tau_short_steps,
            "resolved_tau_long_steps": resolved_tau_long_steps,
            "resolved_hold_steps": resolved_hold_steps,
            "cost_model": asdict(cost_model),
            "policy": asdict(policy),
        },
        "warnings": warnings,
        "notes": notes,
        "arms": {
            "static_max": arm1,
            "static_small": arm2,
            "adaptive_per_layer": best_arm3,
            "adaptive_global": best_arm4,
        },
        "p_sweep": {
            "adaptive_per_layer": arm3_sweep,
            "adaptive_global": arm4_sweep,
        },
        "gate": {
            "pass_bar_pct": pass_bar_pct,
            "arm3_passes": arm3_passes,
            "arm4_passes": arm4_passes,
            "p_min_required": required_p_min,
            "p_min_satisfied": not p_min_violated,
            "global_advantage_over_per_layer_pct": (
                best_arm4.net_improvement_vs_static_max_pct - best_arm3.net_improvement_vs_static_max_pct
            ),
        },
    }


def evaluate_multi_workload_gate(
    reports: Sequence[Dict[str, Any]],
    *,
    pass_bar_pct: float = DEFAULT_PASS_BAR_PCT,
    global_abi_v2_threshold_pct: float = 1.0,
) -> Dict[str, Any]:
    """Evaluate the joint #1520 R2.1 pass bar across multiple workloads (e.g. single-domain + mixed)."""
    if not reports:
        raise ValueError("Need at least one workload report")
    arm3_all_pass = all(r["gate"]["arm3_passes"] for r in reports)
    arm4_all_pass = all(r["gate"]["arm4_passes"] for r in reports)
    min_arm3 = min(r["arms"]["adaptive_per_layer"].net_improvement_vs_static_max_pct for r in reports)
    min_arm4 = min(r["arms"]["adaptive_global"].net_improvement_vs_static_max_pct for r in reports)
    mean_global_delta = sum(r["gate"]["global_advantage_over_per_layer_pct"] for r in reports) / len(reports)
    return {
        "workloads": [r["trace"]["name"] for r in reports],
        "pass_bar_pct": pass_bar_pct,
        "arm3_min_net_improvement_pct": min_arm3,
        "arm4_min_net_improvement_pct": min_arm4,
        "arm3_joint_pass": arm3_all_pass,
        "arm4_joint_pass": arm4_all_pass,
        "recommend_online_policy": arm3_all_pass or arm4_all_pass,
        "mean_global_advantage_over_per_layer_pct": mean_global_delta,
        "recommend_slot_abi_v2": arm4_all_pass and (mean_global_delta >= global_abi_v2_threshold_pct),
    }


# ---------------------------------------------------------------------------
# Deterministic Synthetic Workload Generators (Tests & Sanity Checks)
# ---------------------------------------------------------------------------


def _sample_zipf_rows(
    rng: random.Random,
    cum_weights: Sequence[float],
    perm: Sequence[int],
    batch_rows: int,
    topk: int,
) -> List[int]:
    out: List[int] = []
    n_e = len(perm)
    for _ in range(batch_rows):
        picked: Set[int] = set()
        attempts = 0
        while len(picked) < topk:
            u = rng.random()
            idx = bisect.bisect_left(cum_weights, u)
            if idx >= n_e:
                idx = n_e - 1
            e = perm[idx]
            if e not in picked:
                picked.add(e)
                out.append(e)
            else:
                attempts += 1
                if attempts > topk * 8:
                    for fallback_idx in range(n_e):
                        cand = perm[fallback_idx]
                        if cand not in picked:
                            picked.add(cand)
                            out.append(cand)
                            break
    return out


def _zipf_cdf(num_experts: int, alpha: float) -> List[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(num_experts)]
    total = sum(weights)
    cdf: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def generate_zipf_domain_shift_trace(
    *,
    name: str = "synthetic_zipf_shift",
    num_layers: int = 12,
    num_experts: int = 128,
    topk: int = 4,
    batch_rows: int = 4,
    num_steps: int = 1200,
    step_ms: float = 100.0,
    zipf_alpha: float = 1.25,
    num_phases: int = 3,
    seed: int = 1520,
) -> RouteTrace:
    """Generate a multi-phase Zipf domain-shift trace where hot experts shift cleanly across phases."""
    rng = random.Random(seed)
    cdf = _zipf_cdf(num_experts, zipf_alpha)

    phase_perms: List[List[List[int]]] = []
    for phase in range(num_phases):
        layer_perms: List[List[int]] = []
        for l_id in range(num_layers):
            shift = ((phase + 1) * (num_experts // (num_phases + 1)) + l_id * 7) % num_experts
            perm = [(shift + i) % num_experts for i in range(num_experts)]
            layer_perms.append(perm)
        phase_perms.append(layer_perms)

    raw_waves: List[_RawWave] = []
    phase_len = max(1, num_steps // num_phases)
    for s in range(num_steps):
        phase = min(num_phases - 1, s // phase_len)
        base_t_s = s * (step_ms * 1e-3)
        for l_id in range(num_layers):
            ids = _sample_zipf_rows(rng, cdf, phase_perms[phase][l_id], batch_rows, topk)
            ts_s = base_t_s + (l_id / max(1, num_layers)) * (step_ms * 1e-3)
            raw_waves.append(
                _RawWave(
                    step_idx=s,
                    layer_id=l_id,
                    batch_rows=batch_rows,
                    ts_s=ts_s,
                    counts=Counter(ids),
                    total_routes=len(ids),
                    topk_wave=topk,
                    kind="decode",
                    num_requests=1,
                )
            )

    return _finalize_trace(
        raw_waves,
        name=name,
        source_path=f"synthetic://{name}",
        format_name="synthetic",
        preset=None,
        dedup_repeat_half=False,
        max_steps=None,
        kinds_seen={"decode": len(raw_waves)},
        skipped_records=0,
        header_num_experts=num_experts,
        header_topk=topk,
    )


def generate_uniform_trace(
    *,
    name: str = "synthetic_uniform",
    num_layers: int = 12,
    num_experts: int = 128,
    topk: int = 4,
    batch_rows: int = 4,
    num_steps: int = 1200,
    step_ms: float = 100.0,
    seed: int = 1521,
) -> RouteTrace:
    """Generate a flat uniform random trace (tests net-benefit throttle suppressing churn)."""
    rng = random.Random(seed)
    population = list(range(num_experts))
    raw_waves: List[_RawWave] = []
    for s in range(num_steps):
        base_t_s = s * (step_ms * 1e-3)
        for l_id in range(num_layers):
            ids: List[int] = []
            for _ in range(batch_rows):
                ids.extend(rng.sample(population, topk))
            ts_s = base_t_s + (l_id / max(1, num_layers)) * (step_ms * 1e-3)
            raw_waves.append(
                _RawWave(
                    step_idx=s,
                    layer_id=l_id,
                    batch_rows=batch_rows,
                    ts_s=ts_s,
                    counts=Counter(ids),
                    total_routes=len(ids),
                    topk_wave=topk,
                    kind="decode",
                    num_requests=1,
                )
            )

    return _finalize_trace(
        raw_waves,
        name=name,
        source_path=f"synthetic://{name}",
        format_name="synthetic",
        preset=None,
        dedup_repeat_half=False,
        max_steps=None,
        kinds_seen={"decode": len(raw_waves)},
        skipped_records=0,
        header_num_experts=num_experts,
        header_topk=topk,
    )


def generate_mixed_multidomain_trace(
    *,
    name: str = "synthetic_mixed",
    num_layers: int = 12,
    num_experts: int = 128,
    topk: int = 4,
    batch_rows: int = 8,
    num_steps: int = 1200,
    step_ms: float = 100.0,
    zipf_alpha: float = 1.05,
    num_domains: int = 4,
    seed: int = 1522,
) -> RouteTrace:
    """Generate a C8 mixed multi-domain trace with concurrent requests across domains."""
    rng = random.Random(seed)
    cdf = _zipf_cdf(num_experts, zipf_alpha)
    domain_perms: List[List[List[int]]] = []
    for dom in range(num_domains):
        layer_perms: List[List[int]] = []
        for l_id in range(num_layers):
            if l_id < max(1, num_layers // 4):
                shift = (num_experts // 2 + l_id * 5) % num_experts
            else:
                shift = ((dom + 1) * (num_experts // (num_domains + 1)) + l_id * 11) % num_experts
            layer_perms.append([(shift + i) % num_experts for i in range(num_experts)])
        domain_perms.append(layer_perms)

    raw_waves: List[_RawWave] = []
    for s in range(num_steps):
        base_t_s = s * (step_ms * 1e-3)
        active_doms = [((s // max(1, num_steps // 3)) + r) % num_domains for r in range(batch_rows)]
        for l_id in range(num_layers):
            ids: List[int] = []
            for dom in active_doms:
                ids.extend(_sample_zipf_rows(rng, cdf, domain_perms[dom][l_id], 1, topk))
            ts_s = base_t_s + (l_id / max(1, num_layers)) * (step_ms * 1e-3)
            raw_waves.append(
                _RawWave(
                    step_idx=s,
                    layer_id=l_id,
                    batch_rows=batch_rows,
                    ts_s=ts_s,
                    counts=Counter(ids),
                    total_routes=len(ids),
                    topk_wave=topk,
                    kind="decode",
                    num_requests=batch_rows,
                )
            )

    return _finalize_trace(
        raw_waves,
        name=name,
        source_path=f"synthetic://{name}",
        format_name="synthetic",
        preset=None,
        dedup_repeat_half=False,
        max_steps=None,
        kinds_seen={"decode": len(raw_waves)},
        skipped_records=0,
        header_num_experts=num_experts,
        header_topk=topk,
    )


# ---------------------------------------------------------------------------
# Human-Readable Report & JSON Serialization
# ---------------------------------------------------------------------------


def format_report_text(report: Dict[str, Any]) -> str:
    """Format a single-workload 4-arm replay report as a compact readable table."""
    tr = report["trace"]
    cfg = report["config"]
    lines: List[str] = []
    lines.append(
        f"=== #1520 Expert Cache Replay: {tr['name']} "
        f"(preset={cfg['preset']}, cards={cfg['cards']}, budget={cfg['vram_budget_gib']:.2f} GiB, clock={cfg['clock_mode']}) ==="
    )
    clock_detail = ""
    if cfg["clock_mode"] == "steps":
        clock_detail = (
            f" | step_clock(ref={cfg['ref_step_ms']:.2f}ms: "
            f"tau={cfg['resolved_tau_short_steps']:.0f}/{cfg['resolved_tau_long_steps']:.0f}st, "
            f"hold={cfg['resolved_hold_steps']:.0f}st)"
        )
    prefill_detail = f" prefill_waves={tr['prefill_waves']}" if tr["prefill_waves"] else ""
    lines.append(
        f"Trace: {tr['source_path']} [{tr['format']}] | steps={tr['steps']} waves={tr['waves']}{prefill_detail} "
        f"layers={tr['layers_observed']} E={tr['num_experts']} K={tr['topk']} reqs={tr['mean_num_requests']:.1f} "
        f"served={tr['served_duration_s']:.2f}s rec={tr['recording_duration_s']:.2f}s "
        f"mean_D={tr['mean_distinct_per_wave']:.2f} full_skip_saving={tr['effective_full_layer_skip_saving_us']:.1f}us"
        f"{clock_detail}"
    )
    for w in report["warnings"]:
        lines.append(f"WARNING: {w}")
    for note in report.get("notes", ()):
        lines.append(f"INFO: {note}")

    header = (
        f"{'Arm':<20} {'P':>3} {'Slots':>6} {'Hit%':>6} {'Skip%':>6} {'PullMiB':>8} "
        f"{'Sw/min':>7} {'StepUs':>9} {'vsMax%':>8} {'Gate':>6}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    gate = report["gate"]
    for key in ("static_max", "static_small", "adaptive_per_layer", "adaptive_global"):
        r: ArmResult = report["arms"][key]
        if key == "static_max":
            gate_str = "BASE"
        elif key == "static_small":
            gate_str = "-"
        elif key == "adaptive_per_layer":
            gate_str = "PASS" if gate["arm3_passes"] else "FAIL"
        else:
            gate_str = "PASS" if gate["arm4_passes"] else "FAIL"
        lines.append(
            f"{r.arm:<20} {r.pinned_whole_layers:>3} {r.active_slots:>6} "
            f"{r.distinct_hit_rate_pct:>6.2f} {r.all_resident_wave_skip_pct:>6.2f} "
            f"{r.mib_pulled:>8.1f} {r.swaps_per_min:>7.1f} {r.predicted_step_us:>9.1f} "
            f"{r.net_improvement_vs_static_max_pct:>+8.2f} {gate_str:>6}"
        )

    if tr["prefill_waves"] > 0:
        pf_parts = []
        for key in ("static_max", "adaptive_per_layer", "adaptive_global"):
            r = report["arms"][key]
            pf_parts.append(f"{key}: full_skip={r.prefill_full_layer_skip_pct:.1f}%")
        lines.append(f"Prefill (v1 unmasked, {tr['prefill_waves']} waves): " + " | ".join(pf_parts))

    sweep3: List[ArmResult] = report["p_sweep"]["adaptive_per_layer"]
    sweep4: List[ArmResult] = report["p_sweep"]["adaptive_global"]
    stall_parts = [
        f"{r.arm}(P={r.pinned_whole_layers})={r.k_stage_stalls}"
        for r in (*sweep3, *sweep4)
        if r.k_stage_stalls > 0
    ]
    if stall_parts:
        lines.append("Staging stalls (k_stage_stalls): " + ", ".join(stall_parts))

    if len(sweep3) > 1 or len(sweep4) > 1:
        lines.append("")
        lines.append("P-Sweep (immutable whole layers vs dynamic cache slots):")
        lines.append(
            f"{'Arm':<20} {'P':>3} {'RemL':>4} {'Hit%':>6} {'FullSkip%':>9} "
            f"{'PullMiB':>8} {'Sw/min':>7} {'StepUs':>9} {'vsMax%':>8} {'Gate':>6}"
        )
        for r in (*sweep3, *sweep4):
            gate_str = "PASS" if r.passes_bar else "FAIL"
            lines.append(
                f"{r.arm:<20} {r.pinned_whole_layers:>3} {r.remote_layers:>4} "
                f"{r.distinct_hit_rate_pct:>6.2f} {r.full_layer_wave_skip_pct:>9.2f} "
                f"{r.mib_pulled:>8.1f} {r.swaps_per_min:>7.1f} {r.predicted_step_us:>9.1f} "
                f"{r.net_improvement_vs_static_max_pct:>+8.2f} {gate_str:>6}"
            )

    p_min_suffix = (
        f" [below P_min={gate['p_min_required']}]"
        if not gate.get("p_min_satisfied", True)
        else ""
    )
    lines.append(
        f"Gate (>={gate['pass_bar_pct']:.1f}% vs static_max): "
        f"Arm3={'PASS' if gate['arm3_passes'] else 'FAIL'} | "
        f"Arm4={'PASS' if gate['arm4_passes'] else 'FAIL'} | "
        f"Global-vs-PerLayer={gate['global_advantage_over_per_layer_pct']:+.2f}%{p_min_suffix}"
    )
    return "\n".join(lines)


def report_to_jsonable(report: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a report containing `ArmResult` dataclasses into JSON-serializable dicts."""
    out = dict(report)
    out["arms"] = {k: asdict(v) for k, v in report["arms"].items()}
    out["p_sweep"] = {k: [asdict(v) for v in vs] for k, vs in report["p_sweep"].items()}
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_p_values(
    args: argparse.Namespace,
    p_max_fit: int,
    default_p_min: int,
    *,
    allow_below_p_min: bool = False,
) -> List[int]:
    if args.p_values:
        return [int(x.strip()) for x in args.p_values.split(",") if x.strip()]
    if args.sweep_p:
        p_lo = args.p_min if args.p_min is not None else default_p_min
        p_hi = args.p_max if args.p_max is not None else p_max_fit
        if args.p_max is None and allow_below_p_min and args.p_min is None and p_hi < p_lo:
            return [p_hi]
        if p_hi < p_lo:
            raise ValueError(f"Invalid P sweep range: p_max ({p_hi}) < p_min ({p_lo})")
        step = max(1, args.p_step)
        vals = list(range(p_lo, p_hi + 1, step))
        if p_hi not in vals and p_hi >= p_lo:
            vals.append(p_hi)
        return vals
    if args.p_min is not None:
        return [args.p_min]
    return [default_p_min]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CuteAFD #1520 4-arm offline route-trace replay simulator (pure Python)."
    )
    p.add_argument("traces", nargs="*", help="Trace path(s) (optionally labeled as name=path).")
    p.add_argument("--trace", dest="trace_flags", action="append", default=[], help="Additional trace path (or name=path).")
    p.add_argument(
        "--synthetic",
        choices=("zipf_shift", "uniform", "mixed"),
        action="append",
        default=[],
        help="Run built-in synthetic workload(s) for sanity validation.",
    )
    p.add_argument(
        "--preset",
        choices=tuple(sorted(PRESETS.keys())) + ("custom",),
        default="glm53_flash",
        help="Model/hardware preset (default: glm53_flash).",
    )
    p.add_argument("--format", choices=("auto", "jsonl", "npz", "bin"), default="auto", help="Trace file format.")
    p.add_argument(
        "--kinds",
        default="decode,mtp_verify,verify,benchmark,prefill",
        help="Comma-separated JSONL kinds to load (prefill is handled as v1 unmasked separately from decode).",
    )
    p.add_argument(
        "--include-prefill-as-decode",
        action="store_true",
        help="Treat prefill waves as decode/verify waves instead of routing them through the v1 unmasked prefill handler.",
    )
    p.add_argument("--dedup-repeat-half", action="store_true", help="Deduplicate exact repeated second half (e.g. #1407).")
    p.add_argument("--max-steps", type=int, default=None, help="Cap decode steps loaded per trace.")

    # Hardware & VRAM budget
    p.add_argument("--cards", type=int, default=None, help="Coordinator RTX card count (1 or 2; sets default pull budget).")
    p.add_argument("--vram-budget-gib", type=float, default=None, help="Per-card expert cache VRAM budget in GiB.")
    p.add_argument("--slots-budget", type=int, default=None, help="Specify Arm 1 budget directly as expert slot count.")
    p.add_argument("--small-budget-gib", type=float, default=None, help="Arm 2 (static_small) VRAM budget in GiB.")
    p.add_argument("--small-budget-fraction", type=float, default=0.85, help="Arm 2 fraction of Arm 1 budget (default: 0.85).")
    p.add_argument("--expert-mib", type=float, default=None, help="Override full expert size in MiB.")

    # Whole-layer P sweep
    p.add_argument("--p-min", type=int, default=None, help="Minimum immutable whole-pinned layers P.")
    p.add_argument("--p-max", type=int, default=None, help="Maximum P for --sweep-p.")
    p.add_argument("--p-step", type=int, default=1, help="Step size for --sweep-p.")
    p.add_argument("--p-values", default=None, help="Explicit comma-separated P values (e.g. 0,4,8,12,16).")
    p.add_argument("--sweep-p", action="store_true", help="Sweep P from p-min to p-max in Arms 3 and 4.")
    p.add_argument(
        "--allow-below-p-min",
        action="store_true",
        help="Diagnostic override: allow P or VRAM budget below preset mandatory P_min (warns and forces gate FAIL).",
    )

    # Clock, online policy & pull transport knobs
    p.add_argument(
        "--clock",
        choices=("steps", "simulated", "recording"),
        default="steps",
        help="Clock driving EWMA decay and hold time (default: steps — immune to slow all-Spark recording timestamps).",
    )
    p.add_argument("--ref-step-ms", type=float, default=None, help="Reference served step time (ms) for converting s->steps in --clock steps.")
    p.add_argument("--pull-mib-per-wave", type=float, default=None, help="Pull budget MiB/wave/card (default: 4.0 for 1 card, 1.0 for 2 cards).")
    p.add_argument("--tau-short-s", type=float, default=5.0, help="Short EWMA decay tau in seconds (default: 5.0).")
    p.add_argument("--tau-long-s", type=float, default=60.0, help="Long EWMA decay tau in seconds (default: 60.0).")
    p.add_argument("--tau-short-steps", type=float, default=None, help="Explicit short EWMA tau in decode steps (overrides --tau-short-s in --clock steps).")
    p.add_argument("--tau-long-steps", type=float, default=None, help="Explicit long EWMA tau in decode steps (overrides --tau-long-s in --clock steps).")
    p.add_argument("--hysteresis", type=float, default=1.35, help="Base promotion hysteresis ratio (default: 1.35).")
    p.add_argument("--max-hysteresis", type=float, default=2.5, help="Max throttle hysteresis ratio (default: 2.5).")
    p.add_argument("--hold-time-s", type=float, default=2.0, help="Minimum resident hold time in seconds (default: 2.0).")
    p.add_argument("--hold-steps", type=float, default=None, help="Explicit minimum hold time in decode steps (overrides --hold-time-s in --clock steps).")
    p.add_argument("--throttle-eval-steps", type=float, default=None, help="Explicit throttle evaluation window in decode steps.")
    p.add_argument("--k-stage", type=int, default=2, help="Free staging slots reserved per active pool (default: 2).")
    p.add_argument("--retire-delay-steps", type=int, default=1, help="Epoch retirement delay in steps (>= 1).")
    p.add_argument("--max-in-flight", type=int, default=4, help="Max concurrent in-flight pulls per card (default: 4).")
    p.add_argument("--no-throttle", action="store_true", help="Disable online net-benefit throttle.")
    p.add_argument("--global-init-fill", choices=("bottom_up", "even"), default="bottom_up", help="Arm 4 initial fill.")

    # Cost model overrides
    p.add_argument("--t-wave-rtt-us", type=float, default=None, help="Spark wave fixed RTT/launch overhead (us).")
    p.add_argument("--t-spark-per-cold-us", type=float, default=None, help="Spark marginal time per cold distinct expert (us).")
    p.add_argument("--t-rtx-base-us", type=float, default=None, help="RTX fixed routed kernel overhead (us).")
    p.add_argument("--t-rtx-per-expert-us", type=float, default=None, help="RTX marginal time per hot distinct expert (us).")
    p.add_argument("--t-split-combine-us", type=float, default=None, help="Split/combine overhead on partial waves (us).")
    p.add_argument("--t-non-moe-per-layer-us", type=float, default=None, help="Non-MoE per-layer step latency (us).")
    p.add_argument("--pull-overhead-pct", type=float, default=None, help="p50 Spark wave overhead %% on active pull waves (default: 1.0).")
    p.add_argument("--no-skip-zero-cold-wave", action="store_true", help="Do not skip Spark RTT when partial wave has 0 cold experts.")

    # Gate & output
    p.add_argument("--pass-bar-pct", type=float, default=DEFAULT_PASS_BAR_PCT, help="Pre-declared net pass bar %% (default: 3.0).")
    p.add_argument("--json-out", type=Path, default=None, help="Write full JSON report to this path.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    preset = None if args.preset == "custom" else PRESETS[args.preset]
    cards = args.cards if args.cards is not None else (preset.default_cards if preset is not None else 1)
    if cards < 1:
        parser.error("--cards must be >= 1")

    pull_mib = args.pull_mib_per_wave
    if pull_mib is None:
        pull_mib = 4.0 if cards == 1 else 1.0

    base_cost = preset.cost_model if preset is not None else CostModel()
    cost_model = CostModel(
        t_wave_rtt_us=args.t_wave_rtt_us if args.t_wave_rtt_us is not None else base_cost.t_wave_rtt_us,
        t_spark_per_cold_expert_us=(
            args.t_spark_per_cold_us if args.t_spark_per_cold_us is not None else base_cost.t_spark_per_cold_expert_us
        ),
        t_rtx_base_us=args.t_rtx_base_us if args.t_rtx_base_us is not None else base_cost.t_rtx_base_us,
        t_rtx_per_expert_us=(
            args.t_rtx_per_expert_us if args.t_rtx_per_expert_us is not None else base_cost.t_rtx_per_expert_us
        ),
        t_split_combine_us=(
            args.t_split_combine_us if args.t_split_combine_us is not None else base_cost.t_split_combine_us
        ),
        t_non_moe_per_layer_us=(
            args.t_non_moe_per_layer_us
            if args.t_non_moe_per_layer_us is not None
            else base_cost.t_non_moe_per_layer_us
        ),
        pull_overhead_pct=args.pull_overhead_pct if args.pull_overhead_pct is not None else base_cost.pull_overhead_pct,
        skip_zero_cold_wave=not args.no_skip_zero_cold_wave,
    )

    policy = PolicyConfig(
        tau_short_s=args.tau_short_s,
        tau_long_s=args.tau_long_s,
        tau_short_steps=args.tau_short_steps,
        tau_long_steps=args.tau_long_steps,
        hysteresis=args.hysteresis,
        max_hysteresis=args.max_hysteresis,
        hold_time_s=args.hold_time_s,
        hold_steps=args.hold_steps,
        throttle_eval_steps=args.throttle_eval_steps,
        k_stage=args.k_stage,
        retire_delay_steps=max(1, args.retire_delay_steps),
        max_in_flight=max(1, args.max_in_flight),
        pull_mib_per_wave=pull_mib,
        enable_net_benefit_throttle=not args.no_throttle,
        global_init_fill=args.global_init_fill,
        clock_mode=args.clock,
        ref_step_ms=args.ref_step_ms,
    )

    allowed_kinds = {k.strip().lower() for k in args.kinds.split(",") if k.strip()}

    trace_specs = list(args.traces) + list(args.trace_flags)
    loaded_traces: List[RouteTrace] = []
    for spec in trace_specs:
        if "=" in spec and not Path(spec).exists():
            label, raw_path = spec.split("=", 1)
        else:
            label, raw_path = None, spec
        loaded_traces.append(
            load_route_trace(
                raw_path,
                name=label,
                fmt=args.format,
                preset=preset,
                allowed_kinds=allowed_kinds,
                dedup_repeat_half=args.dedup_repeat_half,
                max_steps=args.max_steps,
                treat_prefill_as_decode=args.include_prefill_as_decode,
            )
        )

    for synth in args.synthetic:
        if synth == "zipf_shift":
            loaded_traces.append(generate_zipf_domain_shift_trace())
        elif synth == "uniform":
            loaded_traces.append(generate_uniform_trace())
        elif synth == "mixed":
            loaded_traces.append(generate_mixed_multidomain_trace())

    if not loaded_traces:
        parser.error("Provide at least one trace path or --synthetic workload.")

    exp_bytes = (
        int(round(args.expert_mib * MIB))
        if args.expert_mib is not None
        else (preset.expert_bytes if preset is not None else int(round(12.0 * MIB)))
    )
    card_exp_bytes = max(1, (exp_bytes + cards - 1) // cards)

    reports: List[Dict[str, Any]] = []
    for tr in loaded_traces:
        if args.slots_budget is not None:
            budget_bytes = args.slots_budget * card_exp_bytes
        elif args.vram_budget_gib is not None:
            budget_bytes = int(round(args.vram_budget_gib * GIB))
        elif tr.format_name == "synthetic":
            budget_bytes = int(round(0.25 * len(tr.layers) * tr.num_experts * card_exp_bytes))
        else:
            default_gib = preset.default_vram_budget_gib if preset is not None else 48.0
            budget_bytes = int(round(default_gib * GIB))

        small_bytes = int(round(args.small_budget_gib * GIB)) if args.small_budget_gib is not None else None
        layer_bytes = card_exp_bytes * tr.num_experts
        p_max_fit = min(len(tr.layers), budget_bytes // max(1, layer_bytes))
        default_p = preset.default_p_min if (preset is not None and tr.format_name != "synthetic") else 0
        try:
            p_vals = _parse_p_values(
                args,
                p_max_fit,
                default_p,
                allow_below_p_min=args.allow_below_p_min,
            )
            rep = run_four_arm_replay(
                tr,
                vram_budget_bytes=budget_bytes,
                small_vram_budget_bytes=small_bytes,
                small_budget_fraction=args.small_budget_fraction,
                cost_model=cost_model,
                policy=policy,
                preset=preset if tr.format_name != "synthetic" else None,
                cards=cards,
                p_values=p_vals,
                pass_bar_pct=args.pass_bar_pct,
                expert_bytes_default=exp_bytes,
                allow_below_p_min=args.allow_below_p_min,
            )
        except ValueError as exc:
            parser.error(str(exc))
        reports.append(rep)
        print(format_report_text(rep))
        print()

    joint = None
    if len(reports) > 1:
        joint = evaluate_multi_workload_gate(reports, pass_bar_pct=args.pass_bar_pct)
        print(
            f"=== Joint Multi-Workload Gate ({', '.join(joint['workloads'])}) ===\n"
            f"Arm3 min={joint['arm3_min_net_improvement_pct']:+.2f}% ({'PASS' if joint['arm3_joint_pass'] else 'FAIL'}) | "
            f"Arm4 min={joint['arm4_min_net_improvement_pct']:+.2f}% ({'PASS' if joint['arm4_joint_pass'] else 'FAIL'}) | "
            f"OnlinePolicy={'GO' if joint['recommend_online_policy'] else 'NO-GO'} | "
            f"SLOT_ABI_V2={'RECOMMEND' if joint['recommend_slot_abi_v2'] else 'KEEP_V1'}"
        )

    if args.json_out is not None:
        payload: Dict[str, Any] = {
            "workloads": [report_to_jsonable(r) for r in reports],
            "joint_gate": joint,
        }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
