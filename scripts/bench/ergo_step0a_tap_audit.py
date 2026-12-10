#!/usr/bin/env python3
"""Step 0A (#574 RFC Rev 3 §4.1A): Ergo EXL3 K4 MUL1 5-Tap Headroom Audit tool.

Three subcommands:
  1. `drive`     Send authentic real-traffic workloads (8K code-agent prefill,
                 long-context prefill >= 8192, sink/first-token stress, and
                 M=1..128 decode batches) to a live Ergo server launched with
                 `PROFILE=ergo-tap-audit PROFILE_DIR=<dir>`.
  2. `collect`   Copy `ergo-tap-audit-*.json` snapshots back from all 6 Sparks.
  3. `aggregate` Merge all Spark rank/owner JSON snapshots (exact additive monoid
                 for counts, L2 squared sums, maxes, and 2051-bin IEEE-754 log
                 histograms for p99.99), verify all 63 layers & 6 ranks, and
                 emit the RFC §4.1A Step 0A static precision & independent Tap 4
                 activated-buffer ABI verdict (`JSON` + `Markdown`).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from typing import Any

FP16_MAX = 65_504.0
BF16_MAX = 3.389_531_389_251_535_5e38
FP16_HEADROOM_MAX = 32_768.0
BF16_HEADROOM_MAX = BF16_MAX * 0.5
COUNT_GT_2P14_THRESHOLD = 16_384.0
MAX_UNDERFLOW_RATE = 1e-3  # <= 0.1%
MAX_REL_L2 = 1e-3

HIST_MIN_EXP = -32
HIST_OCTAVES = 64
HIST_SUBBINS = 32
HIST_BINS = 2 + HIST_OCTAVES * HIST_SUBBINS + 1  # 2051

PAIRED_TAPS = (
    ("tap1_fc1_fp16", "fp16"),
    ("tap1_fc1_bf16", "bf16"),
    ("tap2_pre_relu2_bf16", "bf16"),
    ("tap2_pre_relu2_from_fp16_fc1", "bf16"),
    ("tap3_relu2_shipping_bf16", "bf16"),
    ("tap3_relu2_from_fp16_fc1", "bf16"),
    ("tap4_activated_shipping_fp16", "fp16"),
    ("tap4_activated_sim_bf16", "bf16"),
    ("tap5_fc2_fp16", "fp16"),
    ("tap5_fc2_bf16", "bf16"),
    ("tap5_restored_fp16", "fp16"),
    ("tap5_restored_bf16", "bf16"),
)

WIRE_CODECS = (
    "wire_i8_fp16",
    "wire_i8_bf16",
    "wire_fp8_fp16",
    "wire_fp8_bf16",
    "wire_nvfp4r_fp16",
    "wire_nvfp4r_bf16",
)

WORKLOAD_BUCKETS = ("all", "prefill", "sink_first_token", "long_context", "decode")


def format_max(fmt: str) -> float:
    if fmt == "fp16":
        return FP16_MAX
    if fmt == "bf16":
        return BF16_MAX
    raise ValueError(f"unsupported stored format: {fmt!r}")


def headroom_max(fmt: str) -> float:
    if fmt == "fp16":
        return FP16_HEADROOM_MAX
    if fmt == "bf16":
        return BF16_HEADROOM_MAX
    raise ValueError(f"unsupported stored format: {fmt!r}")


def hist_bin_upper(bin_idx: int) -> float:
    if bin_idx == 0:
        return 0.0
    if bin_idx == 1:
        return 2.0 ** HIST_MIN_EXP
    if bin_idx >= HIST_BINS - 1:
        return math.inf
    idx = bin_idx - 2
    rel_exp = idx // HIST_SUBBINS
    sub = idx % HIST_SUBBINS
    exp = HIST_MIN_EXP + rel_exp
    return (1.0 + (sub + 1.0) / float(HIST_SUBBINS)) * (2.0 ** exp)


def empty_tap(fmt: str) -> dict[str, Any]:
    return {
        "format": fmt,
        "total_elements": 0,
        "nonfinite_prenarrow": 0,
        "nonfinite_stored": 0,
        "overflow_count": 0,
        "genuine_zero_count": 0,
        "nonzero_prenarrow_count": 0,
        "underflow_nonzero_to_zero_count": 0,
        "count_gt_2p14": 0,
        "count_gt_fp16_max": 0,
        "max_abs_prenarrow": 0.0,
        "max_abs_stored": 0.0,
        "sum_prenarrow_sq": 0.0,
        "sum_diff_sq": 0.0,
        "_hist": {},
    }


def merge_tap(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["total_elements"] += int(src["total_elements"])
    dst["nonfinite_prenarrow"] += int(src["nonfinite_prenarrow"])
    dst["nonfinite_stored"] += int(src["nonfinite_stored"])
    dst["overflow_count"] += int(src["overflow_count"])
    dst["genuine_zero_count"] += int(src["genuine_zero_count"])
    dst["nonzero_prenarrow_count"] += int(src["nonzero_prenarrow_count"])
    dst["underflow_nonzero_to_zero_count"] += int(src["underflow_nonzero_to_zero_count"])
    dst["count_gt_2p14"] += int(src["count_gt_2p14"])
    dst["count_gt_fp16_max"] += int(src["count_gt_fp16_max"])
    dst["max_abs_prenarrow"] = max(float(dst["max_abs_prenarrow"]), float(src["max_abs_prenarrow"]))
    dst["max_abs_stored"] = max(float(dst["max_abs_stored"]), float(src["max_abs_stored"]))
    dst["sum_prenarrow_sq"] += float(src["sum_prenarrow_sq"])
    dst["sum_diff_sq"] += float(src["sum_diff_sq"])
    hist = dst["_hist"]
    for bin_idx, count in src.get("hist_sparse", []):
        b = int(bin_idx)
        c = int(count)
        if c > 0:
            hist[b] = hist.get(b, 0) + c


def finalize_tap(raw: dict[str, Any]) -> dict[str, Any]:
    fmt = raw["format"]
    total = raw["total_elements"]
    nf_pre = raw["nonfinite_prenarrow"]
    nf_st = raw["nonfinite_stored"]
    ovf = raw["overflow_count"]
    nz = raw["nonzero_prenarrow_count"]
    uf_cnt = raw["underflow_nonzero_to_zero_count"]
    max_pre = float(raw["max_abs_prenarrow"])
    max_st = float(raw["max_abs_stored"])
    sum_pre_sq = float(raw["sum_prenarrow_sq"])
    sum_diff_sq = float(raw["sum_diff_sq"])

    # Compute merged p99.99(|x|) from merged IEEE-754 log histogram
    finite_n = max(0, total - nf_pre)
    p99_99 = 0.0
    if finite_n > 0:
        target = max(1, math.ceil(finite_n * 0.9999))
        cum = 0
        p99_99 = max_pre
        for b in sorted(raw["_hist"].keys()):
            cum += raw["_hist"][b]
            if cum >= target:
                p99_99 = min(hist_bin_upper(b), max_pre)
                break

    margin_65504 = None if max_pre == 0.0 else (FP16_MAX / max_pre)
    margin_fmt = None if max_pre == 0.0 else (format_max(fmt) / max_pre)
    uf_rate = 0.0 if nz == 0 else (uf_cnt / float(nz))
    if nf_pre > 0 or nf_st > 0 or ovf > 0:
        rel_l2 = None
    elif sum_pre_sq == 0.0:
        rel_l2 = 0.0 if sum_diff_sq == 0.0 else math.inf
    else:
        rel_l2 = math.sqrt(sum_diff_sq / sum_pre_sq)

    failed_bars: list[str] = []
    if total == 0:
        failed_bars.append("empty_no_samples")
    if nf_pre > 0:
        failed_bars.append(f"nonfinite_prenarrow={nf_pre}")
    if nf_st > 0:
        failed_bars.append(f"nonfinite_stored={nf_st}")
    if ovf > 0:
        failed_bars.append(f"overflow_count={ovf}")
    hmax = headroom_max(fmt)
    if max_pre > hmax:
        failed_bars.append(f"headroom_exceeded(max={max_pre:.6e}>{hmax:.6e})")
    if uf_rate > MAX_UNDERFLOW_RATE:
        failed_bars.append(f"underflow_rate={uf_rate:.6e}>{MAX_UNDERFLOW_RATE:.6e}")
    if rel_l2 is None:
        failed_bars.append("rel_l2_nonfinite_or_overflow")
    elif not math.isfinite(rel_l2) or rel_l2 > MAX_REL_L2:
        failed_bars.append(f"rel_l2={rel_l2:.6e}>{MAX_REL_L2:.6e}")

    return {
        "format": fmt,
        "total_elements": total,
        "nonfinite_prenarrow": nf_pre,
        "nonfinite_stored": nf_st,
        "overflow_count": ovf,
        "genuine_zero_count": raw["genuine_zero_count"],
        "nonzero_prenarrow_count": nz,
        "underflow_nonzero_to_zero_count": uf_cnt,
        "underflow_rate": uf_rate,
        "count_gt_2p14": raw["count_gt_2p14"],
        "count_gt_fp16_max": raw["count_gt_fp16_max"],
        "max_abs_prenarrow": max_pre,
        "max_abs_stored": max_st,
        "p99_99_prenarrow": p99_99,
        "margin_to_65504": margin_65504,
        "margin_to_format_max": margin_fmt,
        "sum_prenarrow_sq": sum_pre_sq,
        "sum_diff_sq": sum_diff_sq,
        "rel_l2": rel_l2,
        "evaluation": {
            "format": fmt,
            "pass": len(failed_bars) == 0,
            "failed_bars": failed_bars,
        },
    }


def empty_wire() -> dict[str, Any]:
    return {
        "rows_audited": 0,
        "scale_nonfinite_count": 0,
        "scale_overflow_count": 0,
        "max_abs_scale_ref": 0.0,
        "max_abs_scale_cand": 0.0,
        "sum_scale_ref_sq": 0.0,
        "sum_scale_diff_sq": 0.0,
        "sum_dequant_ref_sq": 0.0,
        "sum_dequant_diff_sq": 0.0,
        "sum_restored_f32_sq": 0.0,
        "sum_cand_vs_f32_sq": 0.0,
    }


def merge_wire(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["rows_audited"] += int(src["rows_audited"])
    dst["scale_nonfinite_count"] += int(src["scale_nonfinite_count"])
    dst["scale_overflow_count"] += int(src["scale_overflow_count"])
    dst["max_abs_scale_ref"] = max(float(dst["max_abs_scale_ref"]), float(src["max_abs_scale_ref"]))
    dst["max_abs_scale_cand"] = max(float(dst["max_abs_scale_cand"]), float(src["max_abs_scale_cand"]))
    for key in (
        "sum_scale_ref_sq",
        "sum_scale_diff_sq",
        "sum_dequant_ref_sq",
        "sum_dequant_diff_sq",
        "sum_restored_f32_sq",
        "sum_cand_vs_f32_sq",
    ):
        dst[key] += float(src[key])


def finalize_wire(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    nf = raw["scale_nonfinite_count"]
    if nf > 0:
        out["scale_rel_l2"] = None
        out["dequant_rel_l2_vs_f32_wire"] = None
        out["cand_vs_restored_f32_rel_l2"] = None
    else:
        out["scale_rel_l2"] = (
            0.0 if raw["sum_scale_ref_sq"] == 0.0 else math.sqrt(raw["sum_scale_diff_sq"] / raw["sum_scale_ref_sq"])
        )
        out["dequant_rel_l2_vs_f32_wire"] = (
            0.0
            if raw["sum_dequant_ref_sq"] == 0.0
            else math.sqrt(raw["sum_dequant_diff_sq"] / raw["sum_dequant_ref_sq"])
        )
        out["cand_vs_restored_f32_rel_l2"] = (
            0.0
            if raw["sum_restored_f32_sq"] == 0.0
            else math.sqrt(raw["sum_cand_vs_f32_sq"] / raw["sum_restored_f32_sq"])
        )
    return out


def empty_bundle() -> dict[str, Any]:
    b: dict[str, Any] = {
        "routed_rows": 0,
        "crosscheck_tap3_gpu_vs_cpu_max_abs": 0.0,
        "crosscheck_tap4_gpu_vs_cpu_max_abs": 0.0,
    }
    for name, fmt in PAIRED_TAPS:
        b[name] = empty_tap(fmt)
    for name in WIRE_CODECS:
        b[name] = empty_wire()
    return b


def merge_bundle(dst: dict[str, Any], src: dict[str, Any]) -> None:
    dst["routed_rows"] += int(src.get("routed_rows", 0))
    dst["crosscheck_tap3_gpu_vs_cpu_max_abs"] = max(
        float(dst["crosscheck_tap3_gpu_vs_cpu_max_abs"]),
        float(src.get("crosscheck_tap3_gpu_vs_cpu_max_abs", 0.0)),
    )
    dst["crosscheck_tap4_gpu_vs_cpu_max_abs"] = max(
        float(dst["crosscheck_tap4_gpu_vs_cpu_max_abs"]),
        float(src.get("crosscheck_tap4_gpu_vs_cpu_max_abs", 0.0)),
    )
    for name, _fmt in PAIRED_TAPS:
        if name in src:
            merge_tap(dst[name], src[name])
    for name in WIRE_CODECS:
        if name in src:
            merge_wire(dst[name], src[name])


def finalize_bundle(raw: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "routed_rows": raw["routed_rows"],
        "crosscheck_tap3_gpu_vs_cpu_max_abs": raw["crosscheck_tap3_gpu_vs_cpu_max_abs"],
        "crosscheck_tap4_gpu_vs_cpu_max_abs": raw["crosscheck_tap4_gpu_vs_cpu_max_abs"],
    }
    for name, _fmt in PAIRED_TAPS:
        out[name] = finalize_tap(raw[name])
    for name in WIRE_CODECS:
        out[name] = finalize_wire(raw[name])
    return out


def evaluate_step0a_decision(bundle: dict[str, Any]) -> dict[str, Any]:
    """Exact mirror of Rust `evaluate_step0a_decision` (RFC §4.1A, #1828-R2-4, #1829-I2)."""
    t1_fp16 = bundle["tap1_fc1_fp16"]["evaluation"]
    t1_bf16 = bundle["tap1_fc1_bf16"]["evaluation"]
    if t1_fp16["pass"]:
        tap1 = "lock_fp16_fc1"
    elif t1_bf16["pass"]:
        tap1 = "lock_bf16_fc1"
    else:
        tap1 = "hold"

    # Tap 4 (activated pre-fc2) evaluated STRICTLY INDEPENDENTLY of Tap 1 (fc1).
    t4_fp16 = bundle["tap4_activated_shipping_fp16"]["evaluation"]
    t4_bf16 = bundle["tap4_activated_sim_bf16"]["evaluation"]
    tap4 = "pass_fp16_activated" if t4_fp16["pass"] else "hold_explicit_activated_abi"

    # Tap 5 (fc2_dtype) decided strictly on Tap 5 range & error alone in Step 0.
    t5_fp16 = bundle["tap5_fc2_fp16"]["evaluation"]
    t5_bf16 = bundle["tap5_fc2_bf16"]["evaluation"]
    if t5_fp16["pass"]:
        tap5 = "lock_fp16_fc2"
    elif t5_bf16["pass"]:
        tap5 = "lock_bf16_fc2"
    else:
        tap5 = "hold"

    reasons: list[str] = []
    if tap1 != "lock_fp16_fc1":
        reasons.append(f"tap1_fc1_fp16 failed {t1_fp16['failed_bars']} -> {tap1}")
    if tap4 != "pass_fp16_activated":
        reasons.append(
            f"tap4_activated_fp16 failed {t4_fp16['failed_bars']} "
            f"(independent of fc1; sim_bf16 pass={t4_bf16['pass']})"
        )
    if tap5 != "lock_fp16_fc2":
        reasons.append(f"tap5_fc2_fp16 failed {t5_fp16['failed_bars']} -> {tap5}")

    if tap1 == "hold" or tap4 == "hold_explicit_activated_abi" or tap5 == "hold":
        overall = "hold"
    elif tap5 == "lock_fp16_fc2":
        overall = "go_fp16_fc2"
    else:
        overall = "go_bf16_fc2"

    return {
        "tap1_fc1": tap1,
        "tap1_fp16_eval": t1_fp16,
        "tap1_bf16_eval": t1_bf16,
        "tap4_activated_independent": tap4,
        "tap4_fp16_eval": t4_fp16,
        "tap4_bf16_eval": t4_bf16,
        "tap5_fc2": tap5,
        "tap5_fp16_eval": t5_fp16,
        "tap5_bf16_eval": t5_bf16,
        "overall": overall,
        "reasons": reasons,
    }


def aggregate_reports(
    reports: list[dict[str, Any]],
    *,
    expected_layers: int = 63,
    expected_ranks: int = 6,
    allow_partial: bool = False,
) -> dict[str, Any]:
    if not reports:
        raise ValueError("no ergo-tap-audit-*.json reports supplied")

    ranks_seen: set[int] = set()
    hosts_seen: set[str] = set()
    owners_seen: set[str] = set()
    waves_total = 0
    global_raw = empty_bundle()
    buckets_raw = {k: empty_bundle() for k in WORKLOAD_BUCKETS}
    per_layer_raw: dict[int, dict[str, Any]] = {}

    for rep in reports:
        if int(rep.get("schema_version", 0)) != 1:
            raise ValueError(f"unsupported tap audit schema_version: {rep.get('schema_version')!r}")
        ranks_seen.add(int(rep["rank"]))
        hosts_seen.add(str(rep["host"]))
        owners_seen.add(str(rep["owner"]))
        waves_total += int(rep.get("waves_audited", 0))
        merge_bundle(global_raw, rep["global"])
        for bname in WORKLOAD_BUCKETS:
            if bname in rep.get("buckets", {}):
                merge_bundle(buckets_raw[bname], rep["buckets"][bname])
        for l_str, l_bundle in rep.get("per_layer", {}).items():
            layer = int(l_str)
            if layer not in per_layer_raw:
                per_layer_raw[layer] = empty_bundle()
            merge_bundle(per_layer_raw[layer], l_bundle)

    expected_layer_set = set(range(1, expected_layers + 1))
    missing_layers = sorted(expected_layer_set - set(per_layer_raw.keys()))
    expected_rank_set = set(range(expected_ranks))
    missing_ranks = sorted(expected_rank_set - ranks_seen)

    coverage_issues: list[str] = []
    if missing_layers:
        coverage_issues.append(f"missing_layers({len(missing_layers)}): {missing_layers[:10]}")
    if missing_ranks:
        coverage_issues.append(f"missing_ranks: {missing_ranks}")
    for required_bucket in ("prefill", "sink_first_token", "long_context", "decode"):
        if buckets_raw[required_bucket]["routed_rows"] == 0:
            coverage_issues.append(f"empty_workload_bucket:{required_bucket}")

    if coverage_issues and not allow_partial:
        raise ValueError("incomplete Step 0A coverage (pass --allow-partial to inspect anyway): " + "; ".join(coverage_issues))

    global_fin = finalize_bundle(global_raw)
    buckets_fin = {k: finalize_bundle(v) for k, v in buckets_raw.items()}
    per_layer_fin = {str(l): finalize_bundle(per_layer_raw[l]) for l in sorted(per_layer_raw.keys())}

    decision = evaluate_step0a_decision(global_fin)
    bucket_decisions = {
        k: evaluate_step0a_decision(buckets_fin[k])
        for k in WORKLOAD_BUCKETS
        if buckets_fin[k]["routed_rows"] > 0
    }

    # Find worst layer per primary tap (by max_abs_prenarrow and by rel_l2)
    worst_layers: dict[str, dict[str, Any]] = {}
    for tap_name, _fmt in PAIRED_TAPS:
        if not per_layer_fin:
            continue
        by_max = max(per_layer_fin.items(), key=lambda kv: kv[1][tap_name]["max_abs_prenarrow"])
        by_uf = max(per_layer_fin.items(), key=lambda kv: kv[1][tap_name]["underflow_rate"])
        by_rl2 = max(
            per_layer_fin.items(),
            key=lambda kv: math.inf if kv[1][tap_name]["rel_l2"] is None else kv[1][tap_name]["rel_l2"],
        )
        worst_layers[tap_name] = {
            "worst_max_layer": int(by_max[0]),
            "worst_max_abs": by_max[1][tap_name]["max_abs_prenarrow"],
            "worst_underflow_layer": int(by_uf[0]),
            "worst_underflow_rate": by_uf[1][tap_name]["underflow_rate"],
            "worst_rel_l2_layer": int(by_rl2[0]),
            "worst_rel_l2": by_rl2[1][tap_name]["rel_l2"],
        }

    return {
        "schema_version": 1,
        "report_files": len(reports),
        "hosts": sorted(hosts_seen),
        "ranks_present": sorted(ranks_seen),
        "missing_ranks": missing_ranks,
        "owners_present": sorted(owners_seen),
        "layers_present": sorted(per_layer_raw.keys()),
        "missing_layers": missing_layers,
        "coverage_issues": coverage_issues,
        "waves_audited_total": waves_total,
        "thresholds": {
            "fp16_max": FP16_MAX,
            "fp16_headroom_max": FP16_HEADROOM_MAX,
            "bf16_max": BF16_MAX,
            "bf16_headroom_max": BF16_HEADROOM_MAX,
            "count_gt_threshold": COUNT_GT_2P14_THRESHOLD,
            "max_underflow_rate": MAX_UNDERFLOW_RATE,
            "max_rel_l2": MAX_REL_L2,
        },
        "decision": decision,
        "bucket_decisions": bucket_decisions,
        "worst_layers": worst_layers,
        "global": global_fin,
        "buckets": buckets_fin,
        "per_layer": per_layer_fin,
    }


def _fmt_num(val: float | None, sci: bool = False) -> str:
    if val is None:
        return "NON-FINITE"
    if not math.isfinite(val):
        return "inf"
    if sci:
        return f"{val:.3e}"
    if abs(val) >= 1000.0:
        return f"{val:,.2f}"
    return f"{val:.4f}"


def render_markdown(summary: dict[str, Any]) -> str:
    dec = summary["decision"]
    g = summary["global"]
    lines = [
        "# Step 0A (#574 RFC Rev 3 §4.1A): Ergo EXL3 K4 MUL1 5-Tap Headroom Audit Report",
        "",
        f"- **Overall Step 0A Verdict**: **`{dec['overall'].upper()}`**",
        f"- **Tap 1 (`fc1`) Verdict**: `{dec['tap1_fc1']}`",
        f"- **Tap 4 (`activated` pre-`fc2`, Independent of `fc1`) Verdict**: `{dec['tap4_activated_independent']}`",
        f"- **Tap 5 (`fc2` Static Range/Error Decision)**: **`{dec['tap5_fc2']}`**",
        f"- **Coverage**: {len(summary['layers_present'])} layers ({summary['layers_present'][0] if summary['layers_present'] else '-'}..{summary['layers_present'][-1] if summary['layers_present'] else '-'}), {len(summary['ranks_present'])} ranks ({summary['ranks_present']}), hosts={summary['hosts']}, owners={summary['owners_present']}, total routed rows={g['routed_rows']:,}, waves={summary['waves_audited_total']:,}",
        f"- **Live GPU-vs-CPU H128/ReLU² Crosscheck**: Tap 3 max abs diff = `{g['crosscheck_tap3_gpu_vs_cpu_max_abs']:.3e}`, Tap 4 max abs diff = `{g['crosscheck_tap4_gpu_vs_cpu_max_abs']:.3e}`",
    ]
    if summary["coverage_issues"]:
        lines.append(f"- **Coverage Warnings**: `{'; '.join(summary['coverage_issues'])}`")
    if dec["reasons"]:
        lines.append(f"- **Decision Notes**: `{'; '.join(dec['reasons'])}`")

    lines.extend([
        "",
        "## Global 5-Tap Paired Pre-Narrow vs Stored Summary",
        "",
        "| Tap | Format | Elements | `max(|x|)` | `p99.99(|x|)` | `> 2^14` | Margin to `65504` | Overflows | Non-Finite | Genuine Zeros | `nz -> 0` Underflow (`<= 0.1%`) | Paired Rel-L2 (`<= 1e-3`) | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for tap_name, _fmt in PAIRED_TAPS:
        t = g[tap_name]
        margin = "inf" if t["margin_to_65504"] is None else f"{t['margin_to_65504']:.2f}x"
        uf_pct = f"{t['underflow_rate'] * 100.0:.4f}%"
        rl2 = _fmt_num(t["rel_l2"], sci=True)
        nf = t["nonfinite_prenarrow"] + t["nonfinite_stored"]
        status = "PASS" if t["evaluation"]["pass"] else f"FAIL ({', '.join(t['evaluation']['failed_bars'])})"
        lines.append(
            f"| `{tap_name}` | `{t['format']}` | {t['total_elements']:,} | "
            f"{_fmt_num(t['max_abs_prenarrow'])} | {_fmt_num(t['p99_99_prenarrow'])} | "
            f"{t['count_gt_2p14']:,} | {margin} | {t['overflow_count']:,} | {nf:,} | "
            f"{t['genuine_zero_count']:,} | {uf_pct} | {rl2} | {status} |"
        )

    lines.extend([
        "",
        "## Workload Slice Breakdown (`Tap 1 FP16`, `Tap 4 FP16`, `Tap 5 FP16`, `Tap 5 BF16`)",
        "",
        "| Slice | Routed Rows | Tap 1 FP16 max / rel-L2 | Tap 4 FP16 max / uf / rel-L2 | Tap 5 FP16 max / uf / rel-L2 | Tap 5 BF16 max / rel-L2 | Slice Decision |",
        "|---|---:|---|---|---|---|---|",
    ])
    for bname in WORKLOAD_BUCKETS:
        b = summary["buckets"][bname]
        if b["routed_rows"] == 0:
            lines.append(f"| `{bname}` | 0 | — | — | — | — | *(no rows)* |")
            continue
        t1 = b["tap1_fc1_fp16"]
        t4 = b["tap4_activated_shipping_fp16"]
        t5f = b["tap5_fc2_fp16"]
        t5b = b["tap5_fc2_bf16"]
        bd = summary["bucket_decisions"][bname]
        lines.append(
            f"| `{bname}` | {b['routed_rows']:,} | "
            f"{_fmt_num(t1['max_abs_prenarrow'])} / {_fmt_num(t1['rel_l2'], True)} | "
            f"{_fmt_num(t4['max_abs_prenarrow'])} / {t4['underflow_rate']*100:.4f}% / {_fmt_num(t4['rel_l2'], True)} | "
            f"{_fmt_num(t5f['max_abs_prenarrow'])} / {t5f['underflow_rate']*100:.4f}% / {_fmt_num(t5f['rel_l2'], True)} | "
            f"{_fmt_num(t5b['max_abs_prenarrow'])} / {_fmt_num(t5b['rel_l2'], True)} | "
            f"`{bd['overall']}` (`{bd['tap5_fc2']}`) |"
        )

    lines.extend([
        "",
        "## Tap 5 Downstream Restored + Wire Quantization (`i8`, `fp8`, `nvfp4r`)",
        "",
        "| Wire Codec & `fc2` Candidate | Rows Audited | Scale Non-Finite | Scale Overflow | Max Scale (Ref / Cand) | Scale Rel-L2 | Dequant Rel-L2 vs F32-Wire | Dequant Rel-L2 vs Unquant F32 |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ])
    for wname in WIRE_CODECS:
        w = g[wname]
        lines.append(
            f"| `{wname}` | {w['rows_audited']:,} | {w['scale_nonfinite_count']:,} | "
            f"{w['scale_overflow_count']:,} | "
            f"{_fmt_num(w['max_abs_scale_ref'], True)} / {_fmt_num(w['max_abs_scale_cand'], True)} | "
            f"{_fmt_num(w['scale_rel_l2'], True)} | "
            f"{_fmt_num(w['dequant_rel_l2_vs_f32_wire'], True)} | "
            f"{_fmt_num(w['cand_vs_restored_f32_rel_l2'], True)} |"
        )

    lines.extend([
        "",
        "## Per-Layer Worst Cases (All Audited Layers)",
        "",
        "| Layer | Routed Rows | Tap 1 FP16 `max` / `rel-L2` | Tap 4 FP16 `max` / `uf%` / `rel-L2` | Tap 5 FP16 `max` / `margin` / `ovf` / `rel-L2` | Tap 5 BF16 `rel-L2` |",
        "|---:|---:|---|---|---|---|",
    ])
    for l_str, lb in summary["per_layer"].items():
        t1 = lb["tap1_fc1_fp16"]
        t4 = lb["tap4_activated_shipping_fp16"]
        t5f = lb["tap5_fc2_fp16"]
        t5b = lb["tap5_fc2_bf16"]
        m5 = "inf" if t5f["margin_to_65504"] is None else f"{t5f['margin_to_65504']:.2f}x"
        lines.append(
            f"| {l_str} | {lb['routed_rows']:,} | "
            f"{_fmt_num(t1['max_abs_prenarrow'])} / {_fmt_num(t1['rel_l2'], True)} | "
            f"{_fmt_num(t4['max_abs_prenarrow'])} / {t4['underflow_rate']*100:.4f}% / {_fmt_num(t4['rel_l2'], True)} | "
            f"{_fmt_num(t5f['max_abs_prenarrow'])} / {m5} / {t5f['overflow_count']} / {_fmt_num(t5f['rel_l2'], True)} | "
            f"{_fmt_num(t5b['rel_l2'], True)} |"
        )
    lines.append("")
    return "\n".join(lines)


# =============================================================================
# Authentic Real-Traffic Workload Driver (for live Ergo server)
# =============================================================================

def _build_code_agent_prompt(repo_root: Path, target_chars: int) -> str:
    """Build an authentic code-agent prompt from real repository Rust/Python sources."""
    sources = [
        repo_root / "rust/crates/cuteafd-daemon/src/shared/experts/exl3/ergo.rs",
        repo_root / "rust/crates/cuteafd-daemon/src/families/ergo/exchange.rs",
        repo_root / "rust/crates/cuteafd-daemon/src/families/ergo/tap_check.rs",
        repo_root / "rust/crates/cuteafd-daemon/src/families/ergo/operators.rs",
        repo_root / "rust/crates/cuteafd-transport/src/route_log.rs",
        repo_root / "rust/crates/cuteafd-daemon/src/shared/experts/exl3/worker.rs",
        repo_root / "rust/crates/cuteafd-daemon/src/families/ergo/serve.rs",
        repo_root / "rust/crates/cuteafd-daemon/src/families/ergo/execution.rs",
    ]
    chunks = [
        "You are an expert systems engineer auditing a distributed Rust/CUDA inference engine.\n"
        "Review the following source excerpts for memory safety, stream ordering, and numeric headroom bugs, "
        "then list the top 5 findings with exact file and symbol references:\n\n"
    ]
    total = len(chunks[0])
    idx = 0
    while total < target_chars:
        src = sources[idx % len(sources)]
        idx += 1
        text = src.read_text(encoding="utf-8", errors="replace") if src.is_file() else f"// missing {src}\n"
        header = f"\n--- FILE #{idx}: {src.name} ---\n"
        take = min(len(text), max(0, target_chars - total - len(header)))
        if take <= 0:
            break
        chunks.append(header + text[:take])
        total += len(header) + take
    chunks.append("\n\nProvide a concise, numbered technical audit now.\n")
    return "".join(chunks)


def _post_chat(url: str, model: str, prompt: str, max_tokens: int, timeout_s: float) -> dict[str, Any]:
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    usage = body.get("usage", {})
    return {
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
    }


def _detect_model(url: str, timeout_s: float) -> str:
    with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    models = data.get("data", [])
    if not models:
        raise RuntimeError(f"no models served at {url}/v1/models")
    return str(models[0]["id"])


def cmd_drive(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    model = args.model or _detect_model(args.url, args.timeout_s)
    print(f"[drive] target={args.url} model={model}", flush=True)

    # 1. Sink / first-token stress (diverse short prompts exercising positions 0..15)
    sink_prompts = [
        "Explain IEEE-754 half-precision subnormal rounding in one paragraph.",
        '{"tool":"search_code","args":{"query":"ErgoRank::enqueue","limit":5}}',
        "Prove that the Sylvester Hadamard matrix H_128 / sqrt(128) is orthogonal and involutory.",
        "Write a minimal Rust function implementing round-to-nearest-even f32 to bf16 conversion.",
        "Summarize the trade-offs between RoCEv2 RDMA ring depth and tail latency.",
        "def fib(n: int) -> int:\n    # Optimize with fast doubling\n",
        "Translate to Japanese, French, and German: 'Memory bandwidth is the physical roofline.'",
        "List every edge case when quantizing ReLU-squared activations to FP16.",
    ]
    print(f"[drive] 1/4 sink/first-token prompts ({len(sink_prompts)} requests)...", flush=True)
    for i, prompt in enumerate(sink_prompts):
        r = _post_chat(args.url, model, prompt, max_tokens=16, timeout_s=args.timeout_s)
        print(f"  sink[{i}]: prompt_toks={r['prompt_tokens']} gen={r['completion_tokens']} ({r['elapsed_s']}s)", flush=True)

    # 2. 8K code-agent prefill (~30,000 chars ~ 8,192 tokens)
    print(f"[drive] 2/4 8K code-agent prefill (~{args.prefill_8k_chars} chars)...", flush=True)
    prompt_8k = _build_code_agent_prompt(repo_root, args.prefill_8k_chars)
    r8k = _post_chat(args.url, model, prompt_8k, max_tokens=32, timeout_s=args.timeout_s)
    print(f"  8k_code_agent: prompt_toks={r8k['prompt_tokens']} gen={r8k['completion_tokens']} ({r8k['elapsed_s']}s)", flush=True)

    # 3. Long-context prefill (>= 8192 tokens, default ~56,000 chars ~ 14K-16K tokens)
    print(f"[drive] 3/4 long-context prefill (~{args.long_context_chars} chars)...", flush=True)
    prompt_long = _build_code_agent_prompt(repo_root, args.long_context_chars)
    rlong = _post_chat(args.url, model, prompt_long, max_tokens=32, timeout_s=args.timeout_s)
    print(f"  long_context: prompt_toks={rlong['prompt_tokens']} gen={rlong['completion_tokens']} ({rlong['elapsed_s']}s)", flush=True)

    # 4. Concurrent decode rows (M=1..decode_concurrency)
    print(f"[drive] 4/4 concurrent decode batch (concurrency={args.decode_concurrency}, max_tokens={args.decode_tokens})...", flush=True)
    decode_prompts = [
        f"Request #{i}: Write a detailed step-by-step analysis of CUDA warp specialization for MoE GEMM topic {i % 17}."
        for i in range(args.decode_concurrency)
    ]
    with ThreadPoolExecutor(max_workers=args.decode_concurrency) as pool:
        futs = [
            pool.submit(_post_chat, args.url, model, p, args.decode_tokens, args.timeout_s)
            for p in decode_prompts
        ]
        done = 0
        for fut in as_completed(futs):
            fut.result()
            done += 1
    print(f"  decode_batch: completed {done}/{args.decode_concurrency} concurrent requests", flush=True)
    print(f"[drive] waiting {args.drain_wait_s}s for Spark tap-audit background pools to flush atomic JSON...", flush=True)
    time.sleep(args.drain_wait_s)
    return 0


def cmd_collect(args: argparse.Namespace) -> int:
    dest = Path(args.dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    hosts = [h.strip() for h in args.hosts.split(",") if h.strip()]
    copied = 0
    for host in hosts:
        remote_glob = f"{host}:{args.remote_dir.rstrip('/')}/ergo-tap-audit-*.json"
        res = subprocess.run(
            ["scp", "-o", "BatchMode=yes", "-q", remote_glob, str(dest) + "/"],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            print(f"[collect] WARN {host}: {res.stderr.strip()}", file=sys.stderr)
        else:
            copied += 1
            print(f"[collect] pulled reports from {host}", flush=True)
    files = sorted(dest.glob("ergo-tap-audit-*.json"))
    print(f"[collect] total files in {dest}: {len(files)} (from {copied}/{len(hosts)} hosts)", flush=True)
    return 0 if files else 1


def cmd_aggregate(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    files = sorted(input_dir.glob("ergo-tap-audit-*.json"))
    if not files:
        print(f"ERROR: no ergo-tap-audit-*.json files in {input_dir}", file=sys.stderr)
        return 2
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    summary = aggregate_reports(
        reports,
        expected_layers=args.expected_layers,
        expected_ranks=args.expected_ranks,
        allow_partial=args.allow_partial,
    )
    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[aggregate] wrote {out_json}", flush=True)
    md = render_markdown(summary)
    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
        print(f"[aggregate] wrote {out_md}", flush=True)
    else:
        print(md)
    dec = summary["decision"]
    print(
        f"[verdict] overall={dec['overall']} tap1={dec['tap1_fc1']} "
        f"tap4_independent={dec['tap4_activated_independent']} tap5={dec['tap5_fc2']}",
        flush=True,
    )
    return 0 if dec["overall"] != "hold" else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ergo #574 Step 0A 5-Tap Headroom Audit tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_drive = sub.add_parser("drive", help="Drive real-traffic 8K/long-context/sink/decode workloads")
    p_drive.add_argument("--url", default="http://127.0.0.1:8777")
    p_drive.add_argument("--model", default="")
    p_drive.add_argument("--prefill-8k-chars", type=int, default=30_000)
    p_drive.add_argument("--long-context-chars", type=int, default=56_000)
    p_drive.add_argument("--decode-concurrency", type=int, default=32)
    p_drive.add_argument("--decode-tokens", type=int, default=32)
    p_drive.add_argument("--timeout-s", type=float, default=600.0)
    p_drive.add_argument("--drain-wait-s", type=float, default=3.0)
    p_drive.set_defaults(func=cmd_drive)

    p_col = sub.add_parser("collect", help="Collect ergo-tap-audit-*.json files from Spark hosts")
    p_col.add_argument("--hosts", default="ostrich,dodo,emu,kiwi,rhea,moa")
    p_col.add_argument("--remote-dir", required=True)
    p_col.add_argument("--dest-dir", required=True)
    p_col.set_defaults(func=cmd_collect)

    p_agg = sub.add_parser("aggregate", help="Merge all rank/owner tap-audit JSON reports & evaluate Step 0A")
    p_agg.add_argument("--input-dir", required=True)
    p_agg.add_argument("--output-json", default="")
    p_agg.add_argument("--output-md", default="")
    p_agg.add_argument("--expected-layers", type=int, default=63)
    p_agg.add_argument("--expected-ranks", type=int, default=6)
    p_agg.add_argument("--allow-partial", action="store_true")
    p_agg.set_defaults(func=cmd_aggregate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
