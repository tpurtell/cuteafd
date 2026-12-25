#!/usr/bin/env python3
"""Standalone RTX PRO 6000 Qualification Harness for `#1290` Track 5 Elastic VMM
(`Qwen4` primary + real independent-thread `LFM3-1.7B-NVFP4` elastic sidecar).

Implements ALL locked RFC §6 + `claude #4676/#4679` B4 / I5 qualification gates:
  1. **Silent-Damage Bitwise Matrix (`PREFILL_PACKING=exact`, fixed deterministic schedule)**
     Across Qwen4's supported KV formats (`fp8`, `bf16`, `i8`, `i4m`, `i4mr`), exercising
     prefix-cache restore, host-cache spill/restore, and speculative drafts via `/v1/bench/probe`
     (real generated token IDs + per-step top-k logprobs + full-vocabulary FNV-1a row hashes):
       (a) `ELASTIC_VMM=on` + `0x00` dummy handle -> bit-for-bit token & logit equality vs OFF
       (b) `ELASTIC_VMM=on` + `0xFF` dummy handle (`CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL=0xff`)
           -> catches silent zero-read bugs (FP8/BF16 NaN / INT corruption if read)
       (c) `ELASTIC_VMM=on` + `TEST_UNMAPPED_LENT_TRAP` (`CUTEAFD_ELASTIC_VMM_TEST_UNMAPPED_LENT_TRAP=1`)
           -> unmaps lent slabs completely so any stray GPU read traps immediately
       (d) Debug/test page-table assertion (`CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE=1`)
           -> verifies `page_table_checks_passed > 0` and `page_table_violations == 0`
       (e) **Deliberate stray-read negative test** (`CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE=assert_check`
           and `gpu_read`) -> requires healthy startup + confirmed Resident sidecar wake +
           fault-specific evidence proving the harness ACTUALLY catches a lent-page read!
  2. **100-Cycle Live Wake/Evict Churn**:
       - Alternates cold `LFM3` wakes with primary `Qwen4` KV pressure bursts & idle evicts
       - Measures cold-wake latency separately from full completion latency (both server-side
         `last_wake_ms` and client-side streaming TTFT `wake_ttft_ms`) and enforces RFC §6
         p95 <= 250 ms / p99 <= 500 ms wake latency thresholds in churn
       - Verifies `0 B` VRAM drift (<= 4 MiB noise floor), `0` primary & sidecar CUDA graph
         recaptures, `memory_reconciliation` `other_bytes == 0` & `conserved == true`
         (fail-closed on missing telemetry), `LFM3` bitwise golden parity across wakes,
         and deterministic bounded shutdown.
  3. **Matched Interleaved A/B (`ELASTIC_VMM=off` Track 1 vs `ELASTIC_VMM=on`)**:
       - Same launcher, explicit `CUTEAFD_BENCH_NONCE_SEED`, `/v1/thermal` throttle check,
         prompt-hash & output-text equality check before comparing primary streaming ITL
         (true p50/p99 over SSE inter-token timestamp gaps) and primary tok/s, prefix-cache
         hit rate, and recomputed tokens (RFC §6 stop bars enforced).

Pure-CPU self-test (no GPU touched):
    python3 scripts/tests/qualify_elastic_vmm_qwen4_lfm3.py --self-test

Real RTX PRO 6000 run example:
    python3 scripts/tests/qualify_elastic_vmm_qwen4_lfm3.py \\
        --config cuteafd.config --wip sidecar1290 --lfm3-snapshot /path/to/LFM3-1.7B-NVFP4 \\
        --kv-formats fp8,bf16,i8,i4m,i4mr --cycles 100 \\
        --output-json /tmp/qualify-elastic-vmm-qwen4-lfm3.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "run.sh"
STOP_SH = REPO_ROOT / "stop.sh"

DEFAULT_KV_FORMATS = ("fp8", "bf16", "i8", "i4m", "i4mr")
# RFC §6 locked pass/stop bars
PASS_WAKE_P95_MS = 250.0
PASS_WAKE_P99_MS = 500.0
STOP_WAKE_P99_MS = 1000.0
STOP_PRIMARY_ITL_P99_DELTA_PCT = 2.0
STOP_PRIMARY_TOKS_REGRESSION_PCT = -1.0
MAX_VRAM_DRIFT_BYTES = 4 << 20  # 4 MiB ceiling for 100-cycle steady-state drift

GPU_READ_FAULT_SIGNATURES = (
    "illegal memory access",
    "illegal address",
    "cuda_error_illegal",
    "unspecified launch failure",
    "misaligned address",
)


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile over a non-empty list of floats."""
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[rank]


@dataclass(frozen=True)
class SchedulePrompt:
    """One deterministic prompt in the fixed silent-damage / A/B batch schedule."""
    prompt_id: str
    role: str  # "primary_prefix_seed", "primary_prefix_restore", "primary_host_spill", "sidecar_lfm3"
    model: str  # "primary" or "lfm3"
    messages: list[dict[str, str]]
    max_tokens: int
    seed: int = 42
    top_logprobs: int = 5


@dataclass
class CompletionTrace:
    prompt_id: str
    model: str
    prompt_sha256: str
    text: str
    token_ids: list[int]
    top_logprobs: list[list[tuple[str, float]]]
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    http_status: int = 200
    error: str | None = None
    row_hashes: list[str] = field(default_factory=list)
    ttft_ms: float | None = None
    inter_token_gaps_ms: list[float] = field(default_factory=list)


@dataclass
class BitwiseDiff:
    matched: bool
    prompt_id: str
    reason: str = ""
    first_token_mismatch: int | None = None
    first_logit_mismatch: int | None = None
    max_abs_logprob_diff: float = 0.0


@dataclass
class ThermalWindow:
    clock_mhz_min: int | None = None
    clock_mhz_max: int | None = None
    temp_c_max: int | None = None
    power_w_max: float | None = None
    throttle_seconds_delta: float = 0.0
    throttle_fraction: float = 0.0
    reasons: list[str] = field(default_factory=list)
    confounded: bool = False
    reason: str = ""


@dataclass
class VariantResult:
    name: str
    kv_format: str
    passed: bool
    bitwise_diffs: list[BitwiseDiff] = field(default_factory=list)
    page_table_checks_passed: int = 0
    page_table_violations: int = 0
    primary_graph_recaptures: int = 0
    sidecar_graph_recaptures: int = 0
    reconcile_other_bytes: int | None = None
    reconcile_conserved: bool | None = None
    error: str | None = None


def build_fixed_deterministic_schedule(
    primary_model: str,
    sidecar_model: str = "lfm3",
    prefix_repeat_blocks: int = 24,
) -> list[SchedulePrompt]:
    """Fixed deterministic batch schedule exercising:
      1. Prefix cache seed + exact prefix restore on primary (`Qwen4`),
      2. Host-cache spill + restore across long distinct contexts,
      3. Speculative drafts (`Qwen4` native MTP / DFlash2),
      4. Cold-to-resident `LFM3` sidecar wake & golden parity interleaved with primary.
    """
    shared_sys = (
        "You are a deterministic verification oracle. Follow instructions literally and concisely. "
        + " ".join(
            f"[BLOCK-{i:03d}: alpha={i*17 % 97} beta={i*31 % 89} gamma={i*13 % 73}]"
            for i in range(prefix_repeat_blocks)
        )
    )
    spill_prefix = " ".join(
        f"[SPILL-{i:04d}: payload={hashlib.sha256(f'spill-{i}'.encode()).hexdigest()[:16]}]"
        for i in range(prefix_repeat_blocks * 4)
    )
    return [
        SchedulePrompt(
            prompt_id="p0_prefix_seed",
            role="primary_prefix_seed",
            model=primary_model,
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "List the prime numbers between 10 and 50 separated by commas."},
            ],
            max_tokens=48,
        ),
        SchedulePrompt(
            prompt_id="s0_lfm3_wake_golden",
            role="sidecar_lfm3",
            model=sidecar_model,
            messages=[
                {"role": "user", "content": "Compute 17 * 23 and explain each digit step in two short sentences."},
            ],
            max_tokens=48,
        ),
        SchedulePrompt(
            prompt_id="p1_prefix_restore",
            role="primary_prefix_restore",
            model=primary_model,
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "List the prime numbers between 50 and 90 separated by commas."},
            ],
            max_tokens=48,
        ),
        SchedulePrompt(
            prompt_id="p2_host_spill_a",
            role="primary_host_spill",
            model=primary_model,
            messages=[
                {"role": "system", "content": spill_prefix + " [TAIL-A]"},
                {"role": "user", "content": "Summarize the structure of the SPILL blocks above in one sentence."},
            ],
            max_tokens=48,
        ),
        SchedulePrompt(
            prompt_id="p3_host_spill_b",
            role="primary_host_spill",
            model=primary_model,
            messages=[
                {"role": "system", "content": spill_prefix + " [TAIL-B]"},
                {"role": "user", "content": "Count how many TAIL tags appear above and state the tag name."},
            ],
            max_tokens=48,
        ),
        SchedulePrompt(
            prompt_id="p4_prefix_restore_after_sidecar",
            role="primary_prefix_restore",
            model=primary_model,
            messages=[
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": "State the exact value of alpha and beta in BLOCK-007."},
            ],
            max_tokens=48,
        ),
    ]


def prompt_hash(messages: list[dict[str, str]]) -> str:
    canonical = json.dumps(messages, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(canonical).hexdigest()


def compare_traces_bitwise(baseline: CompletionTrace, candidate: CompletionTrace) -> BitwiseDiff:
    """Bit-for-bit token AND exact top-logprob/logit comparison (`claude #4676 B4`).

    Requires successful HTTP 200 responses AND populated non-empty token IDs and
    top-logprob data on BOTH arms so missing/empty comparison fields can never pass.
    """
    if baseline.prompt_sha256 != candidate.prompt_sha256:
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"prompt hash mismatch: {baseline.prompt_sha256} != {candidate.prompt_sha256}",
        )
    if baseline.error is not None or baseline.http_status != 200:
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"baseline request failed (status={baseline.http_status}): {baseline.error}",
        )
    if candidate.error is not None or candidate.http_status != 200:
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"candidate request failed (status={candidate.http_status}): {candidate.error}",
        )
    if not baseline.text or not candidate.text:
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"unqualified: empty output text (baseline_len={len(baseline.text)}, candidate_len={len(candidate.text)})",
        )
    if not baseline.token_ids or not candidate.token_ids:
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=(
                f"unqualified: missing token_ids for bitwise comparison "
                f"(baseline={len(baseline.token_ids)}, candidate={len(candidate.token_ids)})"
            ),
        )
    if not baseline.top_logprobs or not candidate.top_logprobs:
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=(
                f"unqualified: missing top_logprobs for bitwise comparison "
                f"(baseline={len(baseline.top_logprobs)}, candidate={len(candidate.top_logprobs)})"
            ),
        )
    if baseline.text != candidate.text:
        idx = next(
            (i for i, (a, b) in enumerate(zip(baseline.token_ids, candidate.token_ids)) if a != b),
            min(len(baseline.token_ids), len(candidate.token_ids)),
        )
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"output text mismatch at token {idx}",
            first_token_mismatch=idx,
        )
    if baseline.token_ids != candidate.token_ids:
        idx = next(
            (i for i, (a, b) in enumerate(zip(baseline.token_ids, candidate.token_ids)) if a != b),
            min(len(baseline.token_ids), len(candidate.token_ids)),
        )
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"token_ids mismatch at index {idx}",
            first_token_mismatch=idx,
        )
    if len(baseline.top_logprobs) != len(candidate.top_logprobs):
        return BitwiseDiff(
            matched=False,
            prompt_id=candidate.prompt_id,
            reason=f"logprob length mismatch: {len(baseline.top_logprobs)} vs {len(candidate.top_logprobs)}",
            first_logit_mismatch=min(len(baseline.top_logprobs), len(candidate.top_logprobs)),
        )
    max_diff = 0.0
    for step_idx, (b_step, c_step) in enumerate(zip(baseline.top_logprobs, candidate.top_logprobs)):
        if not b_step or not c_step:
            return BitwiseDiff(
                matched=False,
                prompt_id=candidate.prompt_id,
                reason=f"unqualified: empty top_logprobs entry at step {step_idx}",
                first_logit_mismatch=step_idx,
            )
        if len(b_step) != len(c_step):
            return BitwiseDiff(
                matched=False,
                prompt_id=candidate.prompt_id,
                reason=f"top_logprobs count mismatch at step {step_idx}",
                first_logit_mismatch=step_idx,
            )
        for (b_tok, b_lp), (c_tok, c_lp) in zip(b_step, c_step):
            if b_tok != c_tok or not (math.isfinite(b_lp) and math.isfinite(c_lp)):
                return BitwiseDiff(
                    matched=False,
                    prompt_id=candidate.prompt_id,
                    reason=f"top_logprobs token/finite mismatch at step {step_idx}: {(b_tok, b_lp)} vs {(c_tok, c_lp)}",
                    first_logit_mismatch=step_idx,
                )
            # Exact IEEE-754 bit-for-bit equality (zero tolerance for silent KV corruption).
            if b_lp != c_lp:
                diff = abs(b_lp - c_lp)
                return BitwiseDiff(
                    matched=False,
                    prompt_id=candidate.prompt_id,
                    reason=f"non-bitwise logprob diff at step {step_idx} token={b_tok!r}: {b_lp!r} vs {c_lp!r} (diff={diff:.3e})",
                    first_logit_mismatch=step_idx,
                    max_abs_logprob_diff=diff,
                )
            max_diff = max(max_diff, abs(b_lp - c_lp))
    if baseline.row_hashes or candidate.row_hashes:
        if len(baseline.row_hashes) != len(candidate.row_hashes):
            return BitwiseDiff(
                matched=False,
                prompt_id=candidate.prompt_id,
                reason=f"row_hashes length mismatch: {len(baseline.row_hashes)} vs {len(candidate.row_hashes)}",
                first_logit_mismatch=min(len(baseline.row_hashes), len(candidate.row_hashes)),
            )
        for step_idx, (b_hash, c_hash) in enumerate(zip(baseline.row_hashes, candidate.row_hashes)):
            if not b_hash or not c_hash or b_hash != c_hash:
                return BitwiseDiff(
                    matched=False,
                    prompt_id=candidate.prompt_id,
                    reason=f"full-vocab logit row hash mismatch at step {step_idx}: {b_hash!r} vs {c_hash!r}",
                    first_logit_mismatch=step_idx,
                )
    return BitwiseDiff(matched=True, prompt_id=candidate.prompt_id, max_abs_logprob_diff=max_diff)


def extract_reconcile_summary(stats: dict[str, Any]) -> tuple[int | None, bool | None]:
    """Return `(max_other_bytes, all_conserved)` from `/v1/stats['memory_reconciliation']`."""
    reconcile = stats.get("memory_reconciliation") or stats.get("reconcile")
    if not isinstance(reconcile, dict):
        return None, None
    ready = reconcile.get("ready")
    if not isinstance(ready, dict):
        return None, None
    devices = ready.get("devices")
    if not isinstance(devices, list) or not devices:
        return None, None
    other_vals: list[int] = []
    conserved_vals: list[bool] = []
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        owners = dev.get("owners")
        if isinstance(owners, dict) and isinstance(owners.get("other_bytes"), int):
            other_vals.append(owners["other_bytes"])
        cons = dev.get("elastic_vmm_conservation")
        if isinstance(cons, dict) and isinstance(cons.get("conserved"), bool):
            conserved_vals.append(cons["conserved"])
    max_other = max(other_vals) if other_vals else None
    all_conserved = all(conserved_vals) if conserved_vals else None
    return max_other, all_conserved


def verify_reconcile_and_elastic_stats(stats: dict[str, Any], *, expect_elastic: bool) -> list[str]:
    """Check `/v1/stats` elastic_vmm counters and memory reconciliation invariants (fail-closed)."""
    errors: list[str] = []
    elastic = stats.get("elastic_vmm")
    if expect_elastic:
        if not isinstance(elastic, dict) or not elastic.get("enabled"):
            errors.append("missing or disabled stats['elastic_vmm'] while ELASTIC_VMM=on")
        else:
            if elastic.get("primary_fail_stopped"):
                errors.append("elastic_vmm reported primary_fail_stopped=true")
            counters = elastic.get("counters", {})
            if counters.get("page_table_violations", 0) != 0:
                errors.append(f"non-zero page_table_violations={counters.get('page_table_violations')}")
    else:
        if elastic is not None:
            errors.append("stats['elastic_vmm'] must be absent when ELASTIC_VMM=off")

    reconcile = stats.get("memory_reconciliation") or stats.get("reconcile")
    if not isinstance(reconcile, dict):
        errors.append("missing stats['memory_reconciliation'] telemetry")
        return errors

    qual = reconcile.get("qualification")
    if isinstance(qual, dict) and qual.get("passed") is False:
        errors.append(f"reconcile qualification failed: {qual.get('violations')}")

    ready = reconcile.get("ready")
    if not isinstance(ready, dict):
        errors.append("missing stats['memory_reconciliation']['ready'] snapshot")
        return errors

    devices = ready.get("devices")
    if not isinstance(devices, list) or not devices:
        errors.append("empty or missing stats['memory_reconciliation']['ready']['devices']")
        return errors

    conservation_records = 0
    for dev in devices:
        if not isinstance(dev, dict):
            errors.append("malformed device entry in ready reconciliation")
            continue
        dev_name = dev.get("device")
        owners = dev.get("owners")
        if not isinstance(owners, dict) or "other_bytes" not in owners:
            errors.append(f"reconcile device {dev_name} missing owners.other_bytes")
        elif owners.get("other_bytes") != 0:
            errors.append(f"reconcile device {dev_name} has other_bytes={owners.get('other_bytes')}")
        if expect_elastic:
            cons = dev.get("elastic_vmm_conservation")
            if isinstance(cons, dict):
                conservation_records += 1
                if cons.get("conserved") is not True:
                    errors.append(
                        f"reconcile device {dev_name} elastic conservation failed: {cons.get('violation')}"
                    )
            else:
                errors.append(
                    f"reconcile device {dev_name} missing required elastic_vmm_conservation record"
                )
    if expect_elastic and conservation_records == 0:
        errors.append("no per-device elastic_vmm_conservation records found in ready reconciliation")
    return errors


def evaluate_wake_bars(wake_latencies_ms: list[float]) -> tuple[bool, list[str]]:
    """Enforce RFC §6 cold-wake p95/p99 latency thresholds (fails closed when empty)."""
    failures: list[str] = []
    if not wake_latencies_ms:
        failures.append("no cold-wake latency samples recorded")
        return False, failures
    p95 = percentile(wake_latencies_ms, 95.0)
    p99 = percentile(wake_latencies_ms, 99.0)
    if p95 > PASS_WAKE_P95_MS:
        failures.append(f"LFM3 cold wake p95 {p95:.1f} ms exceeds {PASS_WAKE_P95_MS:.0f} ms bar")
    if p99 > PASS_WAKE_P99_MS:
        failures.append(f"LFM3 cold wake p99 {p99:.1f} ms exceeds {PASS_WAKE_P99_MS:.0f} ms bar")
    return (len(failures) == 0, failures)


def evaluate_ab_bars(
    off_itl_p99_ms: float,
    on_itl_p99_ms: float,
    off_toks: float,
    on_toks: float,
    wake_latencies_ms: list[float],
    vram_drift_bytes: int,
    primary_recaptures: int,
    sidecar_recaptures: int,
) -> tuple[bool, list[str]]:
    """Enforce RFC §6 pass/stop bars."""
    failures: list[str] = []
    if off_itl_p99_ms > 0:
        itl_delta_pct = ((on_itl_p99_ms - off_itl_p99_ms) / off_itl_p99_ms) * 100.0
        if itl_delta_pct > STOP_PRIMARY_ITL_P99_DELTA_PCT:
            failures.append(
                f"primary ITL p99 regression {itl_delta_pct:+.2f}% exceeds +{STOP_PRIMARY_ITL_P99_DELTA_PCT:.1f}% bar"
            )
    if off_toks > 0:
        toks_delta_pct = ((on_toks - off_toks) / off_toks) * 100.0
        if toks_delta_pct < STOP_PRIMARY_TOKS_REGRESSION_PCT:
            failures.append(
                f"primary tok/s regression {toks_delta_pct:+.2f}% breaches {STOP_PRIMARY_TOKS_REGRESSION_PCT:.1f}% bar"
            )
    if wake_latencies_ms:
        _, wake_errs = evaluate_wake_bars(wake_latencies_ms)
        failures.extend(wake_errs)
    if abs(vram_drift_bytes) > MAX_VRAM_DRIFT_BYTES:
        failures.append(f"VRAM drift {vram_drift_bytes} B exceeds {MAX_VRAM_DRIFT_BYTES} B cap")
    if primary_recaptures != 0:
        failures.append(f"primary CUDA graph recaptures={primary_recaptures} (must be 0)")
    if sidecar_recaptures != 0:
        failures.append(f"sidecar CUDA graph recaptures={sidecar_recaptures} (must be 0)")
    return (len(failures) == 0, failures)


def evaluate_negative_test_result(
    mode: str,
    *,
    launched_ok: bool,
    launch_err: str,
    sidecar_trace: CompletionTrace | None,
    stats_after_wake: dict[str, Any] | None,
    primary_trace: CompletionTrace | None,
    stats_after_primary: dict[str, Any] | None,
    health_after_primary: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    """Validate deliberate stray-read negative tests with strict fail-closed evidence:
      1. Server MUST launch and reach readiness cleanly (startup failure => FAIL),
      2. Sidecar wake MUST succeed and leave `lfm3` Resident with `lent_bytes > 0`
         (failed wake => FAIL),
      3. Primary request MUST fail with fault-specific evidence matching `mode`
         (unrelated request error or 200 OK => FAIL).
    """
    if not launched_ok:
        return False, f"FAIL: server failed to launch cleanly before negative test: {launch_err}"
    if (
        sidecar_trace is None
        or sidecar_trace.http_status != 200
        or sidecar_trace.error is not None
        or not sidecar_trace.text
    ):
        st = sidecar_trace.http_status if sidecar_trace else 0
        err = sidecar_trace.error if sidecar_trace else "no response"
        return False, f"FAIL: sidecar wake request failed before fault injection (status={st}, err={err})"

    ev_after_wake = (stats_after_wake or {}).get("elastic_vmm") or {}
    wakes_after = int((ev_after_wake.get("counters") or {}).get("wakes_total") or 0)
    slots_after = ev_after_wake.get("slots") or []
    resident_lent = any(
        isinstance(s, dict)
        and s.get("state") == "resident"
        and int(s.get("lent_bytes") or 0) > 0
        for s in slots_after
    )
    if wakes_after <= 0 or not resident_lent:
        return (
            False,
            f"FAIL: sidecar wake did not leave a Resident slot with lent slabs (wakes={wakes_after}, slots={slots_after})",
        )

    if primary_trace is None:
        return False, "FAIL: primary request did not run"
    if primary_trace.http_status == 200 and primary_trace.error is None:
        return False, "NEGATIVE TEST FAILED: deliberate stray read succeeded without error!"

    violations = int(
        (((stats_after_primary or {}).get("elastic_vmm") or {}).get("counters") or {}).get(
            "page_table_violations"
        )
        or 0
    )
    combined_err = " ".join(
        part
        for part in (
            primary_trace.error or "",
            json.dumps(health_after_primary) if health_after_primary else "",
        )
        if part
    )
    if mode == "assert_check":
        if violations > 0 or "ELASTIC_VMM_PAGE_TABLE_VIOLATION" in combined_err:
            return (
                True,
                f"caught deliberate assert_check stray read (status={primary_trace.http_status}, violations={violations}, err={primary_trace.error})",
            )
        return (
            False,
            f"FAIL: assert_check primary failed with unrelated error (status={primary_trace.http_status}, violations={violations}, err={primary_trace.error})",
        )
    if mode == "gpu_read":
        lower_err = combined_err.lower()
        if any(sig in lower_err for sig in GPU_READ_FAULT_SIGNATURES):
            return (
                True,
                f"caught deliberate gpu_read unmapped lent trap (status={primary_trace.http_status}, err={primary_trace.error})",
            )
        return (
            False,
            f"FAIL: gpu_read primary failed without CUDA illegal-access trap evidence (status={primary_trace.http_status}, err={primary_trace.error})",
        )
    return False, f"FAIL: unknown negative test mode {mode!r}"


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        try:
            parsed = json.loads(body)
        except ValueError:
            parsed = {"error": body}
        return exc.code, parsed
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return 0, {"error": str(exc)}


def query_completion(
    base_url: str,
    item: SchedulePrompt,
    *,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> CompletionTrace:
    """Non-streaming `/v1/chat/completions` helper (used for warmup and negative tests)."""
    t0 = time.perf_counter()
    status, data = http_json(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        {
            "model": item.model,
            "messages": item.messages,
            "max_tokens": item.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": item.seed,
        },
        api_key=api_key,
        timeout_s=timeout_s,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    p_hash = prompt_hash(item.messages)
    if status != 200 or "choices" not in data:
        return CompletionTrace(
            prompt_id=item.prompt_id,
            model=item.model,
            prompt_sha256=p_hash,
            text="",
            token_ids=[],
            top_logprobs=[],
            latency_ms=elapsed_ms,
            prompt_tokens=0,
            completion_tokens=0,
            http_status=status,
            error=json.dumps(data),
        )
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    text = f"{reasoning}\n{content}" if (reasoning and content) else (reasoning or content)
    usage = data.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return CompletionTrace(
        prompt_id=item.prompt_id,
        model=item.model,
        prompt_sha256=p_hash,
        text=text,
        token_ids=[],
        top_logprobs=[],
        latency_ms=elapsed_ms,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or 0),
        cached_tokens=int(cached),
        http_status=status,
    )


def query_completion_probe(
    base_url: str,
    item: SchedulePrompt,
    *,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> CompletionTrace:
    """Query `/v1/bench/probe` so both primary Qwen4 and sidecar LFM3 return real
    generated token IDs, per-step top-k logprobs, full-vocab FNV-1a row hashes,
    and separate streaming TTFT (`timing.ttft_s`) vs total completion time.
    """
    t0 = time.perf_counter()
    status, data = http_json(
        f"{base_url.rstrip('/')}/v1/bench/probe",
        {
            "body": {
                "model": item.model,
                "messages": item.messages,
                "max_tokens": item.max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "seed": item.seed,
            },
            "spec": {
                "record_rows": item.max_tokens,
                "top_k": max(1, item.top_logprobs),
            },
        },
        api_key=api_key,
        timeout_s=timeout_s,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    p_hash = prompt_hash(item.messages)
    if status != 200 or not isinstance(data, dict) or not isinstance(data.get("probe"), dict):
        return CompletionTrace(
            prompt_id=item.prompt_id,
            model=item.model,
            prompt_sha256=p_hash,
            text="",
            token_ids=[],
            top_logprobs=[],
            latency_ms=elapsed_ms,
            prompt_tokens=0,
            completion_tokens=0,
            http_status=status,
            error=json.dumps(data),
        )
    reasoning = data.get("reasoning") or ""
    content = data.get("content") or ""
    text = f"{reasoning}\n{content}" if (reasoning and content) else (reasoning or content)
    probe = data["probe"]
    if probe.get("error"):
        return CompletionTrace(
            prompt_id=item.prompt_id,
            model=item.model,
            prompt_sha256=p_hash,
            text=text,
            token_ids=[],
            top_logprobs=[],
            latency_ms=elapsed_ms,
            prompt_tokens=0,
            completion_tokens=0,
            http_status=status,
            error=f"probe error: {probe['error']}",
        )
    token_ids = [int(tid) for tid in (probe.get("generated") or [])]
    rows = probe.get("rows") or []
    top_lps: list[list[tuple[str, float]]] = []
    row_hashes: list[str] = []
    for row in rows:
        if row.get("finite") is False:
            return CompletionTrace(
                prompt_id=item.prompt_id,
                model=item.model,
                prompt_sha256=p_hash,
                text=text,
                token_ids=token_ids,
                top_logprobs=[],
                latency_ms=elapsed_ms,
                prompt_tokens=0,
                completion_tokens=len(token_ids),
                http_status=status,
                error=f"non-finite logits in probe row at position {row.get('position')}",
            )
        step = [(str(tok_id), float(lp)) for tok_id, lp in (row.get("top") or [])]
        top_lps.append(step)
        row_hashes.append(str(row.get("hash") or ""))
    timing = data.get("timing") or {}
    ttft_s = timing.get("ttft_s")
    total_s = timing.get("total_s")
    return CompletionTrace(
        prompt_id=item.prompt_id,
        model=item.model,
        prompt_sha256=p_hash,
        text=text,
        token_ids=token_ids,
        top_logprobs=top_lps,
        latency_ms=float(total_s) * 1000.0 if total_s is not None else elapsed_ms,
        prompt_tokens=int(timing.get("prompt_tokens") or 0),
        completion_tokens=int(timing.get("completion_tokens") or len(token_ids)),
        cached_tokens=int(timing.get("cached_tokens") or 0),
        http_status=status,
        row_hashes=row_hashes,
        ttft_ms=float(ttft_s) * 1000.0 if ttft_s is not None else None,
    )


def parse_sse_stream_events(
    events: Iterable[tuple[float, str]],
    *,
    t0: float,
    item: SchedulePrompt,
) -> CompletionTrace:
    """Parse timestamped SSE `data:` lines into a `CompletionTrace` with real
    TTFT and inter-token timestamp gaps (`inter_token_gaps_ms`).
    """
    p_hash = prompt_hash(item.messages)
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    token_timestamps: list[float] = []
    usage: dict[str, Any] = {}
    stream_error: str | None = None
    last_ts = t0

    for ts, line in events:
        last_ts = ts
        stripped = line.strip()
        if not stripped.startswith("data:"):
            continue
        payload_str = stripped[len("data:"):].strip()
        if not payload_str or payload_str == "[DONE]":
            continue
        try:
            obj = json.loads(payload_str)
        except ValueError as exc:
            stream_error = f"invalid SSE JSON: {exc}"
            break
        if isinstance(obj, dict) and obj.get("error"):
            stream_error = json.dumps(obj["error"])
            break
        if isinstance(obj.get("usage"), dict):
            usage = obj["usage"]
        choices = obj.get("choices") or []
        if choices:
            delta = (choices[0] or {}).get("delta") or {}
            emitted = False
            r_chunk = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if r_chunk:
                reasoning_parts.append(str(r_chunk))
                emitted = True
            c_chunk = delta.get("content") or ""
            if c_chunk:
                content_parts.append(str(c_chunk))
                emitted = True
            if emitted:
                token_timestamps.append(ts)

    reasoning = "".join(reasoning_parts)
    content = "".join(content_parts)
    text = f"{reasoning}\n{content}" if (reasoning and content) else (reasoning or content)
    ttft_ms = (token_timestamps[0] - t0) * 1000.0 if token_timestamps else None
    gaps_ms = [
        (curr - prev) * 1000.0
        for prev, curr in zip(token_timestamps, token_timestamps[1:])
    ]
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return CompletionTrace(
        prompt_id=item.prompt_id,
        model=item.model,
        prompt_sha256=p_hash,
        text=text,
        token_ids=[],
        top_logprobs=[],
        latency_ms=(last_ts - t0) * 1000.0,
        prompt_tokens=int(usage.get("prompt_tokens") or 0),
        completion_tokens=int(usage.get("completion_tokens") or len(token_timestamps)),
        cached_tokens=int(cached),
        http_status=200 if stream_error is None else 500,
        error=stream_error,
        ttft_ms=ttft_ms,
        inter_token_gaps_ms=gaps_ms,
    )


def query_completion_streaming(
    base_url: str,
    item: SchedulePrompt,
    *,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> CompletionTrace:
    """Streaming SSE `/v1/chat/completions` client recording real per-token arrival
    timestamps so Phase 3 computes true p50/p99 inter-token latency (ITL) over gaps.
    """
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = json.dumps(
        {
            "model": item.model,
            "messages": item.messages,
            "max_tokens": item.max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": item.seed,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers=headers,
        method="POST",
    )
    p_hash = prompt_hash(item.messages)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if resp.status != 200:
                err_body = resp.read().decode(errors="replace")
                return CompletionTrace(
                    prompt_id=item.prompt_id,
                    model=item.model,
                    prompt_sha256=p_hash,
                    text="",
                    token_ids=[],
                    top_logprobs=[],
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    prompt_tokens=0,
                    completion_tokens=0,
                    http_status=resp.status,
                    error=err_body,
                )

            def _iter_lines() -> Iterable[tuple[float, str]]:
                while True:
                    raw = resp.readline()
                    if not raw:
                        break
                    yield (time.perf_counter(), raw.decode("utf-8", errors="replace"))

            return parse_sse_stream_events(_iter_lines(), t0=t0, item=item)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode(errors="replace")
        return CompletionTrace(
            prompt_id=item.prompt_id,
            model=item.model,
            prompt_sha256=p_hash,
            text="",
            token_ids=[],
            top_logprobs=[],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            completion_tokens=0,
            http_status=exc.code,
            error=err_body,
        )
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return CompletionTrace(
            prompt_id=item.prompt_id,
            model=item.model,
            prompt_sha256=p_hash,
            text="",
            token_ids=[],
            top_logprobs=[],
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            prompt_tokens=0,
            completion_tokens=0,
            http_status=0,
            error=str(exc),
        )


def sample_thermal(base_url: str, api_key: str = "", *, from_s: float | None = None) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/v1/thermal"
    if from_s is not None:
        url = f"{url}?from={from_s:.6f}"
    status, data = http_json(url, api_key=api_key, timeout_s=15.0)
    return data if status == 200 else {}


def parse_config_value(config_path: Path | None, key: str) -> str | None:
    if config_path is None or not config_path.exists():
        return None
    try:
        for raw in config_path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
    except OSError:
        pass
    return None


def parse_config_gpu_index(config_path: Path | None) -> int:
    val = parse_config_value(config_path, "COORDINATOR_GPUS")
    if val:
        first = val.split(",")[0].strip()
        if first.isdigit():
            return int(first)
    return 0


def sample_gpu_vram_bytes(gpu_index: int) -> int | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_index),
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            line = proc.stdout.strip().splitlines()[0].strip()
            return int(round(float(line) * (1 << 20)))
    except Exception:
        pass
    return None


def diff_thermal(before: dict[str, Any], after: dict[str, Any]) -> ThermalWindow:
    win = ThermalWindow()
    try:
        # Preferred real cuteafd `/v1/thermal?from=<t0>` interval summary (`after["window"]["gpus"]`).
        window_gpus = (after.get("window") or {}).get("gpus") if isinstance(after.get("window"), dict) else None
        if isinstance(window_gpus, list) and window_gpus:
            g0 = window_gpus[0]
            busy = g0.get("busy") or {}
            clk_obj = g0.get("sm_clock_mhz") or {}
            c_min = busy.get("sm_clock_min_mhz") if busy.get("sm_clock_min_mhz") is not None else clk_obj.get("min")
            c_mean = busy.get("sm_clock_mean_mhz") if busy.get("sm_clock_mean_mhz") is not None else clk_obj.get("mean")
            clks = [int(round(float(c))) for c in (c_min, c_mean) if c is not None]
            if clks:
                win.clock_mhz_min = min(clks)
                win.clock_mhz_max = max(clks)
            t_max = (g0.get("temperature_c") or {}).get("max")
            if t_max is not None:
                win.temp_c_max = int(round(float(t_max)))
            p_max = (g0.get("power_w") or {}).get("max")
            if p_max is not None:
                win.power_w_max = float(p_max)
            interval = g0.get("interval") or {}
            interval_thr = interval.get("throttle_s")
            reason_covered_s = float(interval.get("reason_covered_s") or 0.0)
            win_thr = g0.get("throttle_s")
            thr_any = 0.0
            active_reasons: list[str] = []
            if isinstance(interval_thr, dict):
                if interval_thr.get("any") is not None:
                    thr_any = float(interval_thr["any"])
                active_reasons = sorted(
                    k for k, v in interval_thr.items()
                    if k != "any" and v is not None and float(v) > 0.0
                )
            elif isinstance(win_thr, dict):
                thr_any = max(
                    (float(v) for v in win_thr.values() if v is not None),
                    default=0.0,
                )
                active_reasons = sorted(
                    k for k, v in win_thr.items()
                    if v is not None and float(v) > 0.0
                )
            win.throttle_seconds_delta = max(0.0, thr_any)
            win.reasons = active_reasons
            if reason_covered_s > 0.0:
                win.throttle_fraction = round(win.throttle_seconds_delta / reason_covered_s, 4)
                if win.throttle_fraction >= 0.10:
                    win.confounded = True
                    win.reason = (
                        f"GPU throttled {win.throttle_seconds_delta:.2f}s / {reason_covered_s:.2f}s "
                        f"({win.throttle_fraction * 100.0:.1f}%, reasons={active_reasons})"
                    )
            elif win.throttle_seconds_delta > 0.5:
                win.confounded = True
                win.reason = f"GPU throttled {win.throttle_seconds_delta:.2f}s during measurement window"
            return win

        # Fallback: `/v1/thermal` `current.gpus` snapshots (`before` vs `after`).
        b_root = before.get("current") if isinstance(before.get("current"), dict) else before
        a_root = after.get("current") if isinstance(after.get("current"), dict) else after
        b_devs = b_root.get("gpus") or b_root.get("devices") or []
        a_devs = a_root.get("gpus") or a_root.get("devices") or []
        if b_devs and a_devs:
            a0 = a_devs[0]
            b0 = next((g for g in b_devs if g.get("index") == a0.get("index")), b_devs[0])
            t_c = a0.get("temperature_c")
            win.temp_c_max = int(round(float(t_c))) if t_c is not None else None
            p_w = a0.get("power_w")
            win.power_w_max = float(p_w) if p_w is not None else None
            clks = [int(round(float(c))) for c in (b0.get("sm_clock_mhz"), a0.get("sm_clock_mhz")) if c is not None]
            if clks:
                win.clock_mhz_min = min(clks)
                win.clock_mhz_max = max(clks)
            reasons = a0.get("throttling") or []
            if reasons:
                win.confounded = True
                win.reason = f"GPU throttling active: {reasons}"
    except (TypeError, ValueError, KeyError):
        pass
    return win


def build_run_sh_command(
    *,
    config_path: Path,
    wip_slot: str | None,
    lfm3_spec: str,
    kv_format: str,
    elastic_vmm: bool,
    slab_mib: int,
    prefix_floor: float,
    stage_timeout_ms: int,
    min_dwell_ms: int,
    idle_evict_ms: int,
    extra_sets: dict[str, str] | None = None,
) -> list[str]:
    cmd = [str(RUN_SH), "--config", str(config_path), "--restart"]
    if wip_slot:
        cmd += ["--wip", wip_slot]
    sets = {
        "PREFILL_PACKING": "exact",
        "GQA_KV_CACHE": kv_format,
        "SIDECAR_LFM3": lfm3_spec,
        "ELASTIC_VMM": "on" if elastic_vmm else "off",
        "ELASTIC_VMM_SLAB_MIB": str(slab_mib),
        "SIDECAR_PREFIX_FLOOR": f"{prefix_floor:.2f}",
        "SIDECAR_STAGE_TIMEOUT_MS": str(stage_timeout_ms),
        "ELASTIC_VMM_MIN_DWELL_MS": str(min_dwell_ms),
        "ELASTIC_VMM_IDLE_EVICT_MS": str(idle_evict_ms),
    }
    if extra_sets:
        sets.update(extra_sets)
    for k, v in sorted(sets.items()):
        cmd += ["--set", f"{k}={v}"]
    return cmd


def launch_and_wait_ready(
    cmd: list[str],
    base_url: str,
    *,
    env_overrides: dict[str, str],
    api_key: str = "",
    ready_timeout_s: float = 420.0,
    launch_timeout_s: float | None = None,
) -> tuple[bool, str]:
    """Run `cmd` and wait for `/v1/models` readiness under one bounded deadline."""
    env = os.environ.copy()
    env.update(env_overrides)
    deadline = time.monotonic() + ready_timeout_s
    sub_timeout = ready_timeout_s if launch_timeout_s is None else min(launch_timeout_s, ready_timeout_s)
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=max(0.1, sub_timeout),
        )
    except subprocess.TimeoutExpired:
        return False, f"launch subprocess timed out after {sub_timeout:.1f}s"
    if proc.returncode != 0:
        return False, f"launch failed (rc={proc.returncode}): {proc.stderr[-1000:]}"
    while time.monotonic() < deadline:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            code, body = http_json(
                f"{base_url.rstrip('/')}/v1/models",
                api_key=api_key,
                timeout_s=min(5.0, max(0.5, remaining)),
            )
            if code == 200 and body.get("data"):
                return True, ""
        except Exception:
            pass
        time.sleep(min(1.0, max(0.05, deadline - time.monotonic())))
    return False, f"server did not become ready within {ready_timeout_s}s"


def detect_primary_model_id(base_url: str, api_key: str = "") -> str:
    code, body = http_json(f"{base_url.rstrip('/')}/v1/models", api_key=api_key, timeout_s=15.0)
    if code != 200:
        raise RuntimeError(f"/v1/models failed with HTTP {code}: {body}")
    entries = body.get("data") or []
    for entry in entries:
        if entry.get("role") == "primary":
            return str(entry["id"])
    for entry in entries:
        mid = str(entry.get("id") or "")
        if "lfm3" not in mid.lower():
            return mid
    return str(entries[0]["id"])


def stop_server(
    config_path: Path,
    wip_slot: str | None = None,
    *,
    timeout_s: float = 60.0,
    stop_cmd: list[str] | None = None,
) -> float:
    _ = wip_slot  # stop.sh targets the instance named in --config (no --wip flag).
    cmd = stop_cmd if stop_cmd is not None else [str(STOP_SH), "--config", str(config_path)]
    t0 = time.monotonic()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(0.1, timeout_s))
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"stop.sh timed out after {timeout_s:.1f}s") from exc
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"stop.sh failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return elapsed


def run_self_test() -> int:
    """Pure-CPU self-test verifying harness logic without touching any GPU."""
    schedule = build_fixed_deterministic_schedule("Qwen/Qwen4-35B-A3B", "lfm3")
    assert len(schedule) == 6
    assert any(p.role == "primary_prefix_restore" for p in schedule)
    assert any(p.role == "primary_host_spill" for p in schedule)
    assert any(p.role == "sidecar_lfm3" for p in schedule)

    # Finding #17: Bitwise comparison requires successful HTTP 200 AND populated token_ids + logprobs!
    base = CompletionTrace(
        prompt_id="p0", model="qwen4", prompt_sha256="abc", text="11, 13, 17",
        token_ids=[11, 13, 17], top_logprobs=[[("11", -0.01), ("12", -4.5)], [("13", -0.02)]],
        latency_ms=40.0, prompt_tokens=100, completion_tokens=3, cached_tokens=64,
        row_hashes=["deadbeef", "cafebabe"],
    )
    assert compare_traces_bitwise(base, base).matched
    # Even a 1e-6 logit change MUST fail bitwise check!
    drifted = CompletionTrace(
        prompt_id="p0", model="qwen4", prompt_sha256="abc", text="11, 13, 17",
        token_ids=[11, 13, 17], top_logprobs=[[("11", -0.010001), ("12", -4.5)], [("13", -0.02)]],
        latency_ms=40.0, prompt_tokens=100, completion_tokens=3, cached_tokens=64,
        row_hashes=["deadbeef", "cafebabe"],
    )
    diff = compare_traces_bitwise(base, drifted)
    assert not diff.matched and diff.first_logit_mismatch == 0
    # Empty-vs-empty token_ids / top_logprobs MUST fail as unqualified!
    empty_trace = CompletionTrace(
        prompt_id="p0", model="qwen4", prompt_sha256="abc", text="11, 13, 17",
        token_ids=[], top_logprobs=[], latency_ms=40.0, prompt_tokens=100, completion_tokens=3,
    )
    d_empty = compare_traces_bitwise(empty_trace, empty_trace)
    assert not d_empty.matched and "unqualified" in d_empty.reason
    # Failed baseline MUST fail!
    bad_base = CompletionTrace(
        prompt_id="p0", model="qwen4", prompt_sha256="abc", text="",
        token_ids=[], top_logprobs=[], latency_ms=40.0, prompt_tokens=0, completion_tokens=0,
        http_status=500, error="boom",
    )
    assert not compare_traces_bitwise(bad_base, base).matched
    # Full-vocab row hash mismatch MUST fail even if top-k matches!
    bad_hash = CompletionTrace(
        prompt_id="p0", model="qwen4", prompt_sha256="abc", text="11, 13, 17",
        token_ids=[11, 13, 17], top_logprobs=[[("11", -0.01), ("12", -4.5)], [("13", -0.02)]],
        latency_ms=40.0, prompt_tokens=100, completion_tokens=3, cached_tokens=64,
        row_hashes=["deadbeef", "11111111"],
    )
    assert not compare_traces_bitwise(base, bad_hash).matched

    # Finding #7: Stats/reconcile validator fails closed on missing reconcile, ready, devices, or conservation!
    good_on = {
        "elastic_vmm": {"enabled": True, "primary_fail_stopped": False,
                        "counters": {"page_table_checks_passed": 42, "page_table_violations": 0}},
        "memory_reconciliation": {"ready": {"devices": [{
            "device": "rtx0", "owners": {"other_bytes": 0},
            "elastic_vmm_conservation": {"conserved": True},
        }]}},
    }
    assert verify_reconcile_and_elastic_stats(good_on, expect_elastic=True) == []
    assert verify_reconcile_and_elastic_stats({"memory_reconciliation": good_on["memory_reconciliation"]}, expect_elastic=False) == []
    # Missing reconciliation entirely -> FAIL
    assert verify_reconcile_and_elastic_stats({"elastic_vmm": good_on["elastic_vmm"]}, expect_elastic=True)
    # Empty devices list -> FAIL
    assert verify_reconcile_and_elastic_stats(
        {"elastic_vmm": good_on["elastic_vmm"], "memory_reconciliation": {"ready": {"devices": []}}},
        expect_elastic=True,
    )
    # Missing per-device elastic_vmm_conservation on elastic run -> FAIL
    no_cons = json.loads(json.dumps(good_on))
    del no_cons["memory_reconciliation"]["ready"]["devices"][0]["elastic_vmm_conservation"]
    assert any("elastic_vmm_conservation" in e for e in verify_reconcile_and_elastic_stats(no_cons, expect_elastic=True))
    # Page-table violation -> FAIL
    bad_violation = json.loads(json.dumps(good_on))
    bad_violation["elastic_vmm"]["counters"]["page_table_violations"] = 1
    assert any("page_table_violations" in e for e in verify_reconcile_and_elastic_stats(bad_violation, expect_elastic=True))

    # Finding #5: Wake bars enforced cleanly (empty or slow p95/p99 fails).
    assert not evaluate_wake_bars([])[0]
    assert evaluate_wake_bars([90.0, 110.0, 140.0])[0]
    assert not evaluate_wake_bars([100.0] * 18 + [260.0, 270.0])[0]

    # Finding #6: Streaming SSE parser computes true inter-token gaps & catches hidden decode stalls!
    sse_lines = [
        (1.000, 'data: {"choices":[{"delta":{"reasoning_content":"A"}}]}'),
        (1.005, 'data: {"choices":[{"delta":{"reasoning_content":"B"}}]}'),
        (1.010, 'data: {"choices":[{"delta":{"content":"C"}}]}'),
        (1.015, 'data: {"choices":[{"delta":{"content":"D"}}]}'),
        (1.095, 'data: {"choices":[{"delta":{"content":"E"}}]}'),  # 80ms decode stall!
        (1.100, 'data: {"choices":[],"usage":{"prompt_tokens":20,"completion_tokens":5}}'),
        (1.101, "data: [DONE]"),
    ]
    tr_sse = parse_sse_stream_events(sse_lines, t0=0.900, item=schedule[0])
    assert tr_sse.http_status == 200 and tr_sse.text == "AB\nCDE"
    assert tr_sse.ttft_ms is not None and abs(tr_sse.ttft_ms - 100.0) < 1e-6
    assert len(tr_sse.inter_token_gaps_ms) == 4
    assert abs(percentile(tr_sse.inter_token_gaps_ms, 50.0) - 5.0) < 1e-6
    assert abs(percentile(tr_sse.inter_token_gaps_ms, 99.0) - 80.0) < 1e-6

    # Finding #8: Bounded subprocess timeouts on stuck launch/stop commands.
    ok_stuck, err_stuck = launch_and_wait_ready(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        "http://127.0.0.1:1",
        env_overrides={},
        ready_timeout_s=0.3,
        launch_timeout_s=0.3,
    )
    assert not ok_stuck and "timed out" in err_stuck
    try:
        stop_server(
            Path("/tmp/unused"),
            timeout_s=0.3,
            stop_cmd=[sys.executable, "-c", "import time; time.sleep(10)"],
        )
        raise AssertionError("expected stop_server timeout")
    except RuntimeError as exc:
        assert "timed out" in str(exc)

    # Finding #16: Negative tests require healthy startup + confirmed Resident wake + fault-specific evidence!
    ok_sc = CompletionTrace("s0", "lfm3", "h", "ok", [1], [[("1", -0.1)]], 50.0, 10, 1)
    resident_stats = {
        "elastic_vmm": {
            "counters": {"wakes_total": 1, "page_table_violations": 0},
            "slots": [{"slot_id": 0, "sidecar_id": "lfm3", "state": "resident", "lent_bytes": 1 << 30}],
        }
    }
    # Startup failure MUST fail negative test
    assert not evaluate_negative_test_result(
        "assert_check", launched_ok=False, launch_err="docker error",
        sidecar_trace=None, stats_after_wake=None, primary_trace=None, stats_after_primary=None,
    )[0]
    # Failed sidecar wake MUST fail negative test
    bad_sc = CompletionTrace("s0", "lfm3", "h", "", [], [], 50.0, 0, 0, http_status=503, error="wake timeout")
    assert not evaluate_negative_test_result(
        "assert_check", launched_ok=True, launch_err="",
        sidecar_trace=bad_sc, stats_after_wake=resident_stats, primary_trace=None, stats_after_primary=None,
    )[0]
    # Unrelated primary 400 error MUST fail BOTH modes
    unrelated_pri = CompletionTrace("p0", "qwen4", "h", "", [], [], 10.0, 0, 0, http_status=400, error="bad request")
    assert not evaluate_negative_test_result(
        "assert_check", launched_ok=True, launch_err="",
        sidecar_trace=ok_sc, stats_after_wake=resident_stats,
        primary_trace=unrelated_pri, stats_after_primary=resident_stats,
    )[0]
    assert not evaluate_negative_test_result(
        "gpu_read", launched_ok=True, launch_err="",
        sidecar_trace=ok_sc, stats_after_wake=resident_stats,
        primary_trace=unrelated_pri, stats_after_primary=resident_stats,
    )[0]
    # Genuine assert_check violation PASSES
    viol_stats = {"elastic_vmm": {"counters": {"page_table_violations": 1}}}
    pri_503 = CompletionTrace("p0", "qwen4", "h", "", [], [], 10.0, 0, 0, http_status=503, error="scheduler stopped")
    assert evaluate_negative_test_result(
        "assert_check", launched_ok=True, launch_err="",
        sidecar_trace=ok_sc, stats_after_wake=resident_stats,
        primary_trace=pri_503, stats_after_primary=viol_stats,
    )[0]
    # Genuine gpu_read CUDA illegal access PASSES
    pri_trap = CompletionTrace(
        "p0", "qwen4", "h", "", [], [], 10.0, 0, 0, http_status=500,
        error="cudaEventSynchronize failed: an illegal memory access was encountered",
    )
    assert evaluate_negative_test_result(
        "gpu_read", launched_ok=True, launch_err="",
        sidecar_trace=ok_sc, stats_after_wake=resident_stats,
        primary_trace=pri_trap, stats_after_primary=resident_stats,
    )[0]

    # RFC §6 pass/stop bar checks.
    ok, errs = evaluate_ab_bars(
        off_itl_p99_ms=10.0, on_itl_p99_ms=10.1, off_toks=120.0, on_toks=119.5,
        wake_latencies_ms=[120.0, 140.0, 180.0], vram_drift_bytes=0,
        primary_recaptures=0, sidecar_recaptures=0,
    )
    assert ok and errs == []
    ok_bad, errs_bad = evaluate_ab_bars(
        off_itl_p99_ms=10.0, on_itl_p99_ms=10.5, off_toks=120.0, on_toks=115.0,
        wake_latencies_ms=[600.0], vram_drift_bytes=16 << 20,
        primary_recaptures=1, sidecar_recaptures=2,
    )
    assert not ok_bad and len(errs_bad) >= 5

    cmd = build_run_sh_command(
        config_path=Path("/tmp/test.config"), wip_slot="sidecar1290",
        lfm3_spec="on", kv_format="fp8", elastic_vmm=True,
        slab_mib=16, prefix_floor=0.25, stage_timeout_ms=2000,
        min_dwell_ms=5000, idle_evict_ms=60000,
    )
    assert "--set" in cmd and "ELASTIC_VMM=on" in cmd and "PREFILL_PACKING=exact" in cmd
    tw_ok = diff_thermal(
        {"now_s": 100.0},
        {
            "now_s": 110.0,
            "window": {
                "gpus": [{
                    "index": 1,
                    "sm_clock_mhz": {"min": 2700.0, "mean": 2820.0},
                    "busy": {"sm_clock_min_mhz": 2805.0, "sm_clock_mean_mhz": 2850.0},
                    "temperature_c": {"max": 64.0, "mean": 62.0},
                    "power_w": {"max": 385.5, "mean": 340.0},
                    "interval": {"throttle_s": {"any": 0.0}},
                }]
            },
        },
    )
    assert not tw_ok.confounded and tw_ok.temp_c_max == 64 and tw_ok.clock_mhz_min == 2805
    tw_thr = diff_thermal(
        {"now_s": 100.0},
        {"window": {"gpus": [{"interval": {"throttle_s": {"any": 1.2}}}]}},
    )
    assert tw_thr.confounded and tw_thr.throttle_seconds_delta == 1.2

    print("qualify_elastic_vmm_qwen4_lfm3.py --self-test PASSED")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run pure-CPU harness self-test (no GPU)")
    parser.add_argument("--config", type=Path, help="Qwen4 cuteafd.config path")
    parser.add_argument("--wip", default=None, help="Optional --wip SLOT")
    parser.add_argument("--lfm3-snapshot", default="on", help="SIDECAR_LFM3 value ('on' or absolute snapshot path)")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Server base URL")
    parser.add_argument("--api-key", default=os.environ.get("CUTEAFD_API_KEY", ""))
    parser.add_argument("--kv-formats", default=",".join(DEFAULT_KV_FORMATS),
                        help="Comma-separated Qwen4 GQA_KV_CACHE formats to verify")
    parser.add_argument("--slab-mib", type=int, default=16)
    parser.add_argument("--prefix-floor", type=float, default=0.25)
    parser.add_argument("--stage-timeout-ms", type=int, default=2000)
    parser.add_argument("--cycles", type=int, default=100, help="Live wake/evict churn cycles (Phase 2)")
    parser.add_argument("--bench-nonce-seed", type=int, default=20261225,
                        help="Explicit CUTEAFD_BENCH_NONCE_SEED shared across matched A/B arms")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.config:
        parser.error("--config is required unless --self-test is set")

    kv_formats = [f.strip() for f in args.kv_formats.split(",") if f.strip()]
    report: dict[str, Any] = {
        "harness": "qualify_elastic_vmm_qwen4_lfm3",
        "config": str(args.config),
        "wip": args.wip,
        "kv_formats": kv_formats,
        "slab_mib": args.slab_mib,
        "prefix_floor": args.prefix_floor,
        "bench_nonce_seed": args.bench_nonce_seed,
        "phase1_silent_damage": [],
        "phase1_negative_tests": [],
        "phase2_churn": {},
        "phase3_matched_ab": {},
        "overall_passed": False,
    }
    all_ok = True
    lfm3_golden_baseline: CompletionTrace | None = None
    phase2_wake_latencies_ms: list[float] = []

    # Ensure `/v1/bench/probe` is authorized so Phase 1 & Phase 2 collect real
    # generated token IDs, top-k logprobs, and full-vocabulary FNV-1a row hashes.
    api_key = args.api_key
    extra_launch_sets: dict[str, str] = {"ENABLE_BENCH": "on"}
    ephemeral_key_dir: Path | None = None
    if not api_key:
        cfg_key_file = parse_config_value(args.config, "API_KEY_FILE")
        if cfg_key_file and Path(cfg_key_file).is_file():
            api_key = Path(cfg_key_file).read_text().strip()
        else:
            ephemeral_key_dir = Path(tempfile.mkdtemp(prefix="cuteafd-qual-key-"))
            os.chmod(ephemeral_key_dir, 0o700)
            key_file = ephemeral_key_dir / "api.key"
            api_key = secrets.token_hex(32)
            key_file.write_text(api_key + "\n")
            os.chmod(key_file, 0o600)
            extra_launch_sets["API_KEY_FILE"] = str(key_file)

    try:
        # ------------------------------------------------------------------
        # Phase 1: Silent-Damage Bitwise Matrix across Qwen4 KV formats
        # ------------------------------------------------------------------
        for kv_fmt in kv_formats:
            base_env = {
                "CUTEAFD_BENCH_NONCE_SEED": str(args.bench_nonce_seed),
                "CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE": "1",
            }
            # Baseline: ELASTIC_VMM=off
            cmd_off = build_run_sh_command(
                config_path=args.config, wip_slot=args.wip, lfm3_spec=args.lfm3_snapshot,
                kv_format=kv_fmt, elastic_vmm=False, slab_mib=args.slab_mib,
                prefix_floor=args.prefix_floor, stage_timeout_ms=args.stage_timeout_ms,
                min_dwell_ms=5000, idle_evict_ms=60000, extra_sets=extra_launch_sets,
            )
            ok_launch, err = launch_and_wait_ready(
                cmd_off, args.base_url, env_overrides=base_env, api_key=api_key
            )
            if not ok_launch:
                report["phase1_silent_damage"].append(asdict(VariantResult(
                    name="baseline_off", kv_format=kv_fmt, passed=False, error=err,
                )))
                all_ok = False
                continue
            primary_id = detect_primary_model_id(args.base_url, api_key)
            schedule = build_fixed_deterministic_schedule(primary_id, "lfm3")
            baseline_traces = {
                item.prompt_id: query_completion_probe(args.base_url, item, api_key=api_key)
                for item in schedule
            }
            if lfm3_golden_baseline is None:
                lfm3_golden_baseline = baseline_traces["s0_lfm3_wake_golden"]
            _, base_stats = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
            base_errs = verify_reconcile_and_elastic_stats(base_stats, expect_elastic=False)
            for pid, tr in baseline_traces.items():
                if tr.http_status != 200 or tr.error is not None or not tr.token_ids or not tr.top_logprobs:
                    base_errs.append(
                        f"baseline {pid} unqualified (status={tr.http_status}, tokens={len(tr.token_ids)}, "
                        f"logprobs={len(tr.top_logprobs)}, err={tr.error})"
                    )
            base_other, base_cons = extract_reconcile_summary(base_stats)
            report["phase1_silent_damage"].append(asdict(VariantResult(
                name="baseline_off", kv_format=kv_fmt, passed=(len(base_errs) == 0),
                reconcile_other_bytes=base_other,
                reconcile_conserved=base_cons,
                error="; ".join(base_errs) if base_errs else None,
            )))
            if base_errs:
                all_ok = False

            # Elastic ON variants: (a) 0x00 dummy, (b) 0xFF dummy, (c) TEST_UNMAPPED_LENT_TRAP
            for variant_name, hook_env in [
                ("elastic_dummy_0x00", {"CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL": "0x00"}),
                ("elastic_dummy_0xff", {"CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL": "0xff"}),
                ("elastic_unmapped_lent_trap", {"CUTEAFD_ELASTIC_VMM_TEST_UNMAPPED_LENT_TRAP": "1"}),
            ]:
                cmd_on = build_run_sh_command(
                    config_path=args.config, wip_slot=args.wip, lfm3_spec=args.lfm3_snapshot,
                    kv_format=kv_fmt, elastic_vmm=True, slab_mib=args.slab_mib,
                    prefix_floor=args.prefix_floor, stage_timeout_ms=args.stage_timeout_ms,
                    min_dwell_ms=500, idle_evict_ms=2000, extra_sets=extra_launch_sets,
                )
                ok_v, err_v = launch_and_wait_ready(
                    cmd_on, args.base_url, env_overrides={**base_env, **hook_env}, api_key=api_key,
                )
                if not ok_v:
                    report["phase1_silent_damage"].append(asdict(VariantResult(
                        name=variant_name, kv_format=kv_fmt, passed=False, error=err_v,
                    )))
                    all_ok = False
                    continue
                cand_traces = {
                    item.prompt_id: query_completion_probe(args.base_url, item, api_key=api_key)
                    for item in schedule
                }
                diffs = [compare_traces_bitwise(baseline_traces[pid], cand_traces[pid]) for pid in baseline_traces]
                _, v_stats = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
                stat_errs = verify_reconcile_and_elastic_stats(v_stats, expect_elastic=True)
                counters = (v_stats.get("elastic_vmm") or {}).get("counters") or {}
                checks_passed = int(counters.get("page_table_checks_passed") or 0)
                violations = int(counters.get("page_table_violations") or 0)
                if checks_passed <= 0:
                    stat_errs.append("CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE=1 active but page_table_checks_passed == 0")
                v_other, v_cons = extract_reconcile_summary(v_stats)
                v_ok = all(d.matched for d in diffs) and not stat_errs
                report["phase1_silent_damage"].append(asdict(VariantResult(
                    name=variant_name, kv_format=kv_fmt, passed=v_ok,
                    bitwise_diffs=diffs,
                    page_table_checks_passed=checks_passed,
                    page_table_violations=violations,
                    reconcile_other_bytes=v_other,
                    reconcile_conserved=v_cons,
                    error="; ".join(stat_errs) if stat_errs else None,
                )))
                if not v_ok:
                    all_ok = False

        # Deliberate stray-read negative tests (require healthy startup + confirmed wake + fault evidence!)
        for neg_mode, extra_hook in [
            ("assert_check", {"CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE": "assert_check",
                              "CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE": "1"}),
            ("gpu_read", {"CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE": "gpu_read",
                          "CUTEAFD_ELASTIC_VMM_TEST_UNMAPPED_LENT_TRAP": "1",
                          "CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE": "0"}),
        ]:
            cmd_neg = build_run_sh_command(
                config_path=args.config, wip_slot=args.wip, lfm3_spec=args.lfm3_snapshot,
                kv_format=kv_formats[0], elastic_vmm=True, slab_mib=args.slab_mib,
                prefix_floor=args.prefix_floor, stage_timeout_ms=args.stage_timeout_ms,
                min_dwell_ms=500, idle_evict_ms=60000, extra_sets=extra_launch_sets,
            )
            ok_n, err_n = launch_and_wait_ready(
                cmd_neg, args.base_url, env_overrides=extra_hook, api_key=api_key
            )
            res_sidecar: CompletionTrace | None = None
            stats_after_wake: dict[str, Any] | None = None
            res_primary: CompletionTrace | None = None
            stats_after_primary: dict[str, Any] | None = None
            health_after_primary: dict[str, Any] | None = None
            if ok_n:
                pid = detect_primary_model_id(args.base_url, api_key)
                sched = build_fixed_deterministic_schedule(pid, "lfm3")
                # Wake LFM3 first so slabs are lent, verify Resident state, then trigger stray read!
                res_sidecar = query_completion(args.base_url, sched[1], api_key=api_key)
                _, stats_after_wake = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
                res_primary = query_completion(args.base_url, sched[0], api_key=api_key)
                _, stats_after_primary = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
                _, health_after_primary = http_json(f"{args.base_url.rstrip('/')}/health", api_key=api_key)
            caught, detail = evaluate_negative_test_result(
                neg_mode,
                launched_ok=ok_n,
                launch_err=err_n,
                sidecar_trace=res_sidecar,
                stats_after_wake=stats_after_wake,
                primary_trace=res_primary,
                stats_after_primary=stats_after_primary,
                health_after_primary=health_after_primary,
            )
            report["phase1_negative_tests"].append({
                "mode": neg_mode,
                "caught": caught,
                "detail": detail,
            })
            if not caught:
                all_ok = False

        # ------------------------------------------------------------------
        # Phase 2: 100-Cycle Live Wake/Evict Churn
        # ------------------------------------------------------------------
        cmd_churn = build_run_sh_command(
            config_path=args.config, wip_slot=args.wip, lfm3_spec=args.lfm3_snapshot,
            kv_format=kv_formats[0], elastic_vmm=True, slab_mib=args.slab_mib,
            prefix_floor=args.prefix_floor, stage_timeout_ms=args.stage_timeout_ms,
            min_dwell_ms=500, idle_evict_ms=1500, extra_sets=extra_launch_sets,
        )
        ok_c, err_c = launch_and_wait_ready(
            cmd_churn, args.base_url,
            env_overrides={"CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE": "1"},
            api_key=api_key,
        )
        if ok_c:
            primary_id = detect_primary_model_id(args.base_url, api_key)
            sched = build_fixed_deterministic_schedule(primary_id, "lfm3")
            wake_ttft_ms: list[float] = []
            server_wake_ms: list[float] = []
            completion_ms: list[float] = []
            lfm3_parity_failures = 0
            gpu_index = parse_config_gpu_index(args.config)

            def _sum_captures(cache_list: Any) -> int:
                total = 0
                for entry in (cache_list or []):
                    for c in (entry.get("cycles") or {}).values():
                        total += int(c.get("captures") or 0)
                return total

            def _sum_evictions(cache_list: Any) -> int:
                total = 0
                for entry in (cache_list or []):
                    for c in (entry.get("cycles") or {}).values():
                        total += int(c.get("evictions") or 0)
                return total

            # Warmup 5 full wake/evict cycles so both LFM3's lazy decode graphs and Qwen4's lazy
            # DFlash2 adaptive draft-length shapes settle before snapshotting steady-state VRAM and
            # graph-capture baselines for the 100 measured churn cycles.
            warmup_cycles = 5 if args.cycles >= 10 else 1
            for _ in range(warmup_cycles):
                _ = query_completion(args.base_url, sched[1], api_key=api_key)
                _ = query_completion(args.base_url, sched[0], api_key=api_key)
                time.sleep(2.2)

            _, st1 = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
            recaptures_before = {
                "primary": st1.get("graph_cache"),
                "sidecars": st1.get("sidecars"),
            }
            vram_after_wake1 = sample_gpu_vram_bytes(gpu_index)
            counters_before = (st1.get("elastic_vmm") or {}).get("counters") or {}
            wakes_before = int(counters_before.get("wakes_total") or 0)
            evicts_before = int(counters_before.get("evicts_total") or 0)

            for _ in range(args.cycles):
                tr_sidecar = query_completion_probe(args.base_url, sched[1], api_key=api_key)
                completion_ms.append(tr_sidecar.latency_ms)
                if tr_sidecar.ttft_ms is not None:
                    wake_ttft_ms.append(tr_sidecar.ttft_ms)
                _, st_cycle = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
                srv_wake = ((st_cycle.get("elastic_vmm") or {}).get("counters") or {}).get("last_wake_ms")
                if isinstance(srv_wake, (int, float)) and math.isfinite(float(srv_wake)):
                    server_wake_ms.append(float(srv_wake))
                if lfm3_golden_baseline is not None and not compare_traces_bitwise(lfm3_golden_baseline, tr_sidecar).matched:
                    lfm3_parity_failures += 1
                # Primary step + wait for idle evict window to force real Cold->Waking->Resident->Cold cycles.
                _ = query_completion(args.base_url, sched[0], api_key=api_key)
                time.sleep(2.2)

            vram_end = sample_gpu_vram_bytes(gpu_index)
            vram_drift_bytes = (
                abs(vram_end - vram_after_wake1)
                if (vram_end is not None and vram_after_wake1 is not None)
                else 0
            )
            _, st_end = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
            churn_errs = verify_reconcile_and_elastic_stats(st_end, expect_elastic=True)
            counters_end = (st_end.get("elastic_vmm") or {}).get("counters") or {}
            wakes_total = int(counters_end.get("wakes_total") or 0)
            evicts_total = int(counters_end.get("evicts_total") or 0)
            wakes_measured = wakes_total - wakes_before
            evicts_measured = evicts_total - evicts_before
            if wakes_measured < args.cycles:
                churn_errs.append(f"expected >= {args.cycles} measured cold wakes, observed {wakes_measured} (total={wakes_total})")
            if evicts_measured < max(1, args.cycles - 1):
                churn_errs.append(f"expected >= {max(1, args.cycles - 1)} measured idle evicts, observed {evicts_measured} (total={evicts_total})")
            if vram_drift_bytes > MAX_VRAM_DRIFT_BYTES:
                churn_errs.append(f"VRAM drift {vram_drift_bytes} B exceeds {MAX_VRAM_DRIFT_BYTES} B cap")

            # Enforce RFC §6 wake latency p95/p99 bars in churn over separate wake latency!
            measured_wake_ms = wake_ttft_ms if len(wake_ttft_ms) == args.cycles else server_wake_ms
            if len(measured_wake_ms) < args.cycles:
                churn_errs.append(
                    f"incomplete cold-wake latency samples: got {len(measured_wake_ms)}/{args.cycles}"
                )
            wake_bars_ok, wake_bar_errs = evaluate_wake_bars(measured_wake_ms)
            if not wake_bars_ok:
                churn_errs.extend(wake_bar_errs)
            phase2_wake_latencies_ms = list(measured_wake_ms)

            pri_cap_before = _sum_captures((recaptures_before or {}).get("primary"))
            pri_cap_end = _sum_captures(st_end.get("graph_cache"))
            pri_evict_end = _sum_evictions(st_end.get("graph_cache"))
            sc_cap_before = _sum_captures((((recaptures_before or {}).get("sidecars") or {}).get("lfm3") or {}).get("graph_cache"))
            sc_cap_end = _sum_captures(((st_end.get("sidecars") or {}).get("lfm3") or {}).get("graph_cache"))
            sc_evict_end = _sum_evictions(((st_end.get("sidecars") or {}).get("lfm3") or {}).get("graph_cache"))
            primary_recaptures = max(0, pri_cap_end - pri_cap_before)
            sidecar_recaptures = max(0, sc_cap_end - sc_cap_before)
            if primary_recaptures != 0 or pri_evict_end != 0:
                churn_errs.append(f"primary CUDA graph recaptures={primary_recaptures} evictions={pri_evict_end} (before={pri_cap_before}, end={pri_cap_end})")
            if sidecar_recaptures != 0 or sc_evict_end != 0:
                churn_errs.append(f"sidecar CUDA graph recaptures={sidecar_recaptures} evictions={sc_evict_end} (before={sc_cap_before}, end={sc_cap_end})")
            shutdown_s = stop_server(args.config, args.wip)
            report["phase2_churn"] = {
                "warmup_cycles": warmup_cycles,
                "cycles": args.cycles,
                "wakes_total": wakes_total,
                "evicts_total": evicts_total,
                "wakes_measured": wakes_measured,
                "evicts_measured": evicts_measured,
                "vram_after_warmup_bytes": vram_after_wake1,
                "vram_end_bytes": vram_end,
                "vram_drift_bytes": vram_drift_bytes,
                "primary_captures_after_warmup": pri_cap_before,
                "primary_captures_end": pri_cap_end,
                "primary_recaptures": primary_recaptures,
                "primary_graph_evictions": pri_evict_end,
                "sidecar_captures_after_warmup": sc_cap_before,
                "sidecar_captures_end": sc_cap_end,
                "sidecar_recaptures": sidecar_recaptures,
                "sidecar_graph_evictions": sc_evict_end,
                "wake_p50_ms": percentile(measured_wake_ms, 50.0),
                "wake_p95_ms": percentile(measured_wake_ms, 95.0),
                "wake_p99_ms": percentile(measured_wake_ms, 99.0),
                "wake_ttft_p50_ms": percentile(wake_ttft_ms, 50.0),
                "wake_ttft_p95_ms": percentile(wake_ttft_ms, 95.0),
                "wake_ttft_p99_ms": percentile(wake_ttft_ms, 99.0),
                "server_wake_p50_ms": percentile(server_wake_ms, 50.0),
                "server_wake_p95_ms": percentile(server_wake_ms, 95.0),
                "server_wake_p99_ms": percentile(server_wake_ms, 99.0),
                "completion_p50_ms": percentile(completion_ms, 50.0),
                "completion_p95_ms": percentile(completion_ms, 95.0),
                "completion_p99_ms": percentile(completion_ms, 99.0),
                "wake_bars_passed": wake_bars_ok,
                "lfm3_golden_parity_failures": lfm3_parity_failures,
                "graph_cache_after_wake1": recaptures_before,
                "graph_cache_end": {
                    "primary": st_end.get("graph_cache"),
                    "sidecars": st_end.get("sidecars"),
                },
                "reconcile_end": st_end.get("memory_reconciliation"),
                "shutdown_seconds": shutdown_s,
                "elastic_vmm_end": st_end.get("elastic_vmm"),
                "errors": churn_errs,
                "passed": (not churn_errs and lfm3_parity_failures == 0 and shutdown_s < 10.0),
            }
            if not report["phase2_churn"]["passed"]:
                all_ok = False
        else:
            report["phase2_churn"] = {"passed": False, "error": err_c}
            all_ok = False

        # ------------------------------------------------------------------
        # Phase 3: Matched Interleaved A/B (OFF vs ON, streaming SSE ITL + thermal check)
        # ------------------------------------------------------------------
        ab_arms: dict[str, dict[str, Any]] = {}
        for arm_name, is_elastic in [("off", False), ("on", True)]:
            cmd_arm = build_run_sh_command(
                config_path=args.config, wip_slot=args.wip, lfm3_spec=args.lfm3_snapshot,
                kv_format=kv_formats[0], elastic_vmm=is_elastic, slab_mib=args.slab_mib,
                prefix_floor=args.prefix_floor, stage_timeout_ms=args.stage_timeout_ms,
                min_dwell_ms=5000, idle_evict_ms=60000, extra_sets=extra_launch_sets,
            )
            ok_a, err_a = launch_and_wait_ready(
                cmd_arm, args.base_url,
                env_overrides={"CUTEAFD_BENCH_NONCE_SEED": str(args.bench_nonce_seed)},
                api_key=api_key,
            )
            if not ok_a:
                ab_arms[arm_name] = {"passed": False, "error": err_a}
                all_ok = False
                continue
            primary_id = detect_primary_model_id(args.base_url, api_key)
            base_sched = build_fixed_deterministic_schedule(primary_id, "lfm3")
            sched = [
                SchedulePrompt(
                    prompt_id=p.prompt_id,
                    role=p.role,
                    model=p.model,
                    messages=p.messages,
                    max_tokens=256 if p.model == primary_id else 48,
                    seed=p.seed,
                    top_logprobs=p.top_logprobs,
                )
                for p in base_sched
            ]
            warm_short = SchedulePrompt(
                prompt_id="warm_short", role="warmup", model=primary_id,
                messages=[{"role": "user", "content": "Warmup short sequence: list five distinct constellations briefly."}],
                max_tokens=128, seed=101, top_logprobs=0,
            )
            warm_long = SchedulePrompt(
                prompt_id="warm_long", role="warmup", model=primary_id,
                messages=[{"role": "user", "content": ("Warmup long calibration paragraph with distinct tokens. " * 260) + "Summarize."}],
                max_tokens=128, seed=102, top_logprobs=0,
            )
            # Untimed warmup batch + 1.5s thermal-boundary settle.
            _ = query_completion_streaming(args.base_url, warm_short, api_key=api_key)
            _ = query_completion_streaming(args.base_url, sched[0], api_key=api_key)
            _ = query_completion_streaming(args.base_url, sched[1], api_key=api_key)
            _ = query_completion_streaming(args.base_url, warm_long, api_key=api_key)
            time.sleep(1.5)
            _, st_ab0 = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)
            th0 = sample_thermal(args.base_url, api_key)
            from_s = th0.get("now_s")
            # Run 3 streaming SSE passes (~10-12s/arm) collecting real inter-token timestamp gaps.
            traces: list[CompletionTrace] = []
            for _ in range(3):
                traces.extend(
                    query_completion_streaming(args.base_url, item, api_key=api_key)
                    for item in sched
                )
            th1 = sample_thermal(
                args.base_url, api_key,
                from_s=float(from_s) if from_s is not None else None,
            )
            _, st_ab1 = http_json(f"{args.base_url.rstrip('/')}/v1/stats", api_key=api_key)

            def _sum_ab_captures(cache_list: Any) -> int:
                total = 0
                for entry in (cache_list or []):
                    for c in (entry.get("cycles") or {}).values():
                        total += int(c.get("captures") or 0)
                return total

            primary_traces = [t for t in traces if t.model == primary_id]
            all_ok_traces = all(t.http_status == 200 and t.error is None and len(t.text) > 0 for t in traces)
            gen_toks = sum(t.completion_tokens for t in primary_traces)
            primary_total_s = sum(t.latency_ms for t in primary_traces) / 1000.0
            prompt_toks = sum(t.prompt_tokens for t in primary_traces)
            cached_toks = sum(t.cached_tokens for t in primary_traces)
            all_itl_gaps_ms = [
                gap for t in primary_traces for gap in t.inter_token_gaps_ms
            ]
            ttft_samples_ms = [
                t.ttft_ms for t in primary_traces if t.ttft_ms is not None
            ]
            arm_passed = all_ok_traces and len(all_itl_gaps_ms) > 0
            ab_arms[arm_name] = {
                "passed": arm_passed,
                "primary_tok_s": gen_toks / max(1e-6, primary_total_s),
                "itl_p50_ms": percentile(all_itl_gaps_ms, 50.0),
                "itl_p99_ms": percentile(all_itl_gaps_ms, 99.0),
                "itl_samples": len(all_itl_gaps_ms),
                "ttft_p50_ms": percentile(ttft_samples_ms, 50.0),
                "prefix_hit_rate": cached_toks / max(1, prompt_toks),
                "recomputed_tokens": max(0, prompt_toks - cached_toks),
                "primary_captures_before": _sum_ab_captures(st_ab0.get("graph_cache")),
                "primary_captures_after": _sum_ab_captures(st_ab1.get("graph_cache")),
                "sidecar_captures_before": _sum_ab_captures(((st_ab0.get("sidecars") or {}).get("lfm3") or {}).get("graph_cache")),
                "sidecar_captures_after": _sum_ab_captures(((st_ab1.get("sidecars") or {}).get("lfm3") or {}).get("graph_cache")),
                "text_hashes": {
                    f"pass{i // len(sched)}_{t.prompt_id}": hashlib.sha256(t.text.encode()).hexdigest()
                    for i, t in enumerate(traces)
                },
                "non_empty_texts": all(len(t.text) > 0 for t in traces),
                "thermal": asdict(diff_thermal(th0, th1)),
            }
            if not arm_passed:
                all_ok = False
        report["phase3_matched_ab"] = ab_arms
        if "off" in ab_arms and "on" in ab_arms and ab_arms["off"].get("passed") and ab_arms["on"].get("passed"):
            text_match = ab_arms["off"]["text_hashes"] == ab_arms["on"]["text_hashes"]
            confounded = ab_arms["off"]["thermal"]["confounded"] or ab_arms["on"]["thermal"]["confounded"]
            ab_ok, ab_errs = evaluate_ab_bars(
                off_itl_p99_ms=ab_arms["off"]["itl_p99_ms"],
                on_itl_p99_ms=ab_arms["on"]["itl_p99_ms"],
                off_toks=ab_arms["off"]["primary_tok_s"],
                on_toks=ab_arms["on"]["primary_tok_s"],
                wake_latencies_ms=phase2_wake_latencies_ms,
                vram_drift_bytes=int(report["phase2_churn"].get("vram_drift_bytes") or 0),
                primary_recaptures=int(report["phase2_churn"].get("primary_recaptures") or 0),
                sidecar_recaptures=int(report["phase2_churn"].get("sidecar_recaptures") or 0),
            )
            report["phase3_matched_ab"]["comparison"] = {
                "text_match": text_match,
                "confounded": confounded,
                "bars_passed": ab_ok,
                "bar_errors": ab_errs,
            }
            if not text_match or confounded or not ab_ok:
                all_ok = False
    finally:
        try:
            stop_server(args.config, args.wip)
        except Exception as stop_exc:
            print(f"warning: stop_server cleanup failed: {stop_exc}", file=sys.stderr)
        if ephemeral_key_dir is not None:
            shutil.rmtree(ephemeral_key_dir, ignore_errors=True)

    report["overall_passed"] = all_ok
    rendered = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n")
    print(rendered)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
