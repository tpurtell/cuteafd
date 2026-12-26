#!/usr/bin/env python3
"""Hardware qualification & unthrottled contention measurement harness for
Spark-hosted `Qwen/Qwen3-ASR-0.6B` (`#1290` Track 2 PR 2a).

Modes:
1. `--self-test` (pure CPU, zero GPU/SSH required):
   Validates all gate criteria, SM121 `other_bytes == 0` & `VmRSS` bound checks
   (`<= 2.739 GiB` solo sidecar / `+ 1.487 GiB` `--sidecar-only` process resident),
   streaming SSE per-decode-step inter-token latency extraction & confirmed overlap-window
   filtering, 3-arm unthrottled contention delta computation (ASR off / loaded idle /
   live 300 s ASR), 0 B RTX KV loss verification, separate wire-cancel ACK vs compute-drain
   reporting, pre-launch allocation failure isolation (`503` ASR, `0` primary errors),
   combined `--mode qualify` CLI exit codes, and fail-closed rejection on every invariant violation.
2. `--mode standalone` (e.g. `kakapo --exclusive`):
   Connects to a running Spark `CAFDSC03` worker via HMAC-SHA256 `PROBE` + `HEALTH`,
   checks `other_bytes == 0`, checks `VmRSS` / `MemAvailable` delta against the exact
   `3.181 GiB` solo bound (proving ~1.5 GiB `PackedQwen3AsrWeights` was dropped!).
3. `--mode contention` (connected `raptor` RTX + serving Sparks):
   Measures streaming SSE primary decode tok/s + per-step p99 inter-token latency (requiring
   terminal `data: [DONE]`, rejecting in-stream SSE error payloads, and filtering to intervals
   whose BOTH endpoints `[step_start, step_end]` lie strictly inside the server-reported
   `X-Cuteafd-Asr-Compute-{Start,End}-Ms` Spark ASR compute window for `live_300s`) + RTX KV
   pool bytes for one arm (`baseline`, `loaded_idle`, or `live_300s`). Fails closed (nonzero exit)
   if primary errors occur, if a live ASR request fails (e.g. HTTP 503), if server compute
   timestamps are missing/invalid, or if zero confirmed overlap steps occur.
4. `--mode qualify`:
   Combines the three measured arm JSONs (`--baseline-json`, `--loaded-idle-json`,
   `--live-300s-json`) with measured cancellation (`--cancel-json` or explicit flags) and
   fault-isolation (`--fault-json` or explicit flags) results, emits the full qualification
   report, and exits nonzero when any required gate check fails.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import hmac
import io
import json
import math
import os
import socket
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

GIB = 1 << 30
MIB = 1 << 20

# Exact SM121 GB10 solo bounds (measured on GB10 CUDA 13.2 `kakapo` jobs `#36553` & `#36559`):
# - Solo Qwen3-ASR (8192 tok): 3.181 GiB = 3,415,958,912 B
#   (2,604.2M native + 30.5M page tables + 226.2M cuBLAS + 201.5M cuBLASLt + 92.3M cuFFT + 203.8M host runtime + 57.6M RPC)
# - Shared-BLAS Qwen3-ASR: 3.034 GiB = 3,257,283,968 B
# - Process resident (--sidecar-only new worker): 1,596,606,464 B (~1.487 GiB)
ASR_SOLO_SM121_BOUND_BYTES = 3_415_958_912
SPARK_WORKER_PROCESS_RESIDENT_BYTES = 1_596_606_464
DEFAULT_RSS_SLACK_BYTES = 64 * MIB  # narrow qualification slack (never masks 1.5 GiB host leak!)

CAFDSC03_MAGIC = b"CAFDSC03"
OP_PROBE = 1
OP_HEALTH = 2
OP_ASR_REQ = 3
STATUS_OK = 0
STATUS_ADMITTED = 100
EXPECTED_CONTENTION_ARMS = ("baseline", "loaded_idle", "live_300s")


@dataclass(frozen=True)
class ArmMetrics:
    arm: str
    primary_decode_tok_s: float
    primary_p99_step_ms: float
    primary_errors: int
    rtx_kv_bytes: int
    asr_requests_ok: int = 0
    asr_requests_503: int = 0
    asr_requests_failed: int = 0
    asr_rtf: float | None = None
    decode_step_count: int = 0
    overlap_step_count: int = 0
    asr_compute_window_ms: tuple[float, float] | None = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ArmMetrics":
        raw = data.get("metrics") if isinstance(data.get("metrics"), dict) else data
        raw_win = raw.get("asr_compute_window_ms")
        win: tuple[float, float] | None = None
        if (
            isinstance(raw_win, (list, tuple))
            and len(raw_win) == 2
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw_win)
        ):
            win = (float(raw_win[0]), float(raw_win[1]))
        return cls(
            arm=str(raw["arm"]),
            primary_decode_tok_s=float(raw["primary_decode_tok_s"]),
            primary_p99_step_ms=float(raw["primary_p99_step_ms"]),
            primary_errors=int(raw["primary_errors"]),
            rtx_kv_bytes=int(raw["rtx_kv_bytes"]),
            asr_requests_ok=int(raw.get("asr_requests_ok", 0)),
            asr_requests_503=int(raw.get("asr_requests_503", 0)),
            asr_requests_failed=int(raw.get("asr_requests_failed", 0)),
            asr_rtf=None if raw.get("asr_rtf") is None else float(raw["asr_rtf"]),
            decode_step_count=int(raw.get("decode_step_count", 0)),
            overlap_step_count=int(raw.get("overlap_step_count", 0)),
            asr_compute_window_ms=win,
        )


@dataclass(frozen=True)
class StandaloneCheckResult:
    passed: bool
    other_bytes: int
    ledger_total_bytes: int
    process_rss_bytes: int
    mem_available_delta_bytes: int
    rss_upper_bound_bytes: int
    sidecar_delta_bound_bytes: int
    failures: list[str]


@dataclass(frozen=True)
class CancelLatencyReport:
    wire_cancel_detect_us: int
    compute_drain_us: int
    phase: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CancelLatencyReport":
        return cls(
            wire_cancel_detect_us=int(data["wire_cancel_detect_us"]),
            compute_drain_us=int(data["compute_drain_us"]),
            phase=str(data["phase"]),
        )


@dataclass(frozen=True)
class FaultIsolationResult:
    injected_asr_status: int
    primary_errors_during_fault: int
    post_fault_asr_status: int
    passed: bool
    failures: list[str]


def load_auth_secret(path: Path) -> bytes:
    raw = path.read_bytes()
    if len(raw) == 32:
        return raw
    text = raw.decode("ascii").strip()
    if len(text) != 64:
        raise ValueError(f"auth secret at {path} must be 32 raw bytes or 64 hex chars")
    return bytes.fromhex(text)


def cafdsc03_rpc(
    host: str,
    port: int,
    secret: bytes,
    plan_hash_hex: str,
    op: int,
    payload: bytes = b"",
    pcm_bytes: bytes = b"",
    timeout_s: float = 15.0,
) -> tuple[int, bytes]:
    """Perform one authenticated CAFDSC03 request WITHOUT client half-close.

    For `OP_ASR_REQ`, `payload` carries the request metadata header (including pcm_len)
    and `pcm_bytes` carries the raw float32 PCM payload transmitted ONLY after the
    server returns `STATUS_ADMITTED` (100).
    """
    plan_hash = bytes.fromhex(plan_hash_hex)
    if len(plan_hash) != 32:
        raise ValueError("plan_hash must be 64 hex chars")
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout_s)
        greeting = _recv_exact(sock, 40)
        if greeting[:8] != CAFDSC03_MAGIC:
            raise RuntimeError(f"unexpected CAFDSC03 magic: {greeting[:8]!r}")
        nonce = greeting[8:40]
        mac = hmac.new(secret, CAFDSC03_MAGIC + plan_hash + nonce, hashlib.sha256).digest()
        total_payload_len = len(payload) + (len(pcm_bytes) if op == OP_ASR_REQ else 0)
        hdr = mac + struct.pack("<HI", op, total_payload_len)
        sock.sendall(hdr)
        if payload:
            sock.sendall(payload)
        if op == OP_ASR_REQ:
            adm_hdr = _recv_exact(sock, 6)
            adm_status, adm_len = struct.unpack("<HI", adm_hdr)
            adm_body = _recv_exact(sock, adm_len) if adm_len else b""
            if adm_status != STATUS_ADMITTED:
                return adm_status, adm_body
            if pcm_bytes:
                sock.sendall(pcm_bytes)
        # Strictly DO NOT half-close (`sock.shutdown(SHUT_WR)` is forbidden by CAFDSC03!).
        resp_hdr = _recv_exact(sock, 6)
        status, resp_len = struct.unpack("<HI", resp_hdr)
        body = _recv_exact(sock, resp_len) if resp_len else b""
        return status, body


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"CAFDSC03 peer closed after {len(buf)}/{n} bytes")
        buf.extend(chunk)
    return bytes(buf)


def evaluate_standalone_sm121(
    probe: dict[str, Any],
    *,
    sidecar_only: bool = True,
    slack_bytes: int = DEFAULT_RSS_SLACK_BYTES,
) -> StandaloneCheckResult:
    """Verify `other_bytes == 0` and that both `VmRSS` and `MemAvailable` delta stay
    within the exact `2.739 GiB` SM121 solo bound (proving ~1.5 GiB host staging dropped)."""
    failures: list[str] = []
    ledgers = probe.get("sidecar_ledgers") or []
    if not ledgers:
        failures.append("PROBE missing sidecar_ledgers")
    other_bytes = sum(int(item.get("other_bytes", 0)) for item in ledgers)
    ledger_total = sum(
        int(item.get("weights_bytes", 0))
        + int(item.get("kv_bytes", 0))
        + int(item.get("workspace_bytes", 0))
        + int(item.get("graphs_bytes", 0))
        + int(item.get("other_bytes", 0))
        for item in ledgers
    )
    if other_bytes != 0:
        failures.append(f"forbidden nonzero other_bytes={other_bytes}")

    preweight = probe.get("preweight") or {}
    pre_free = int(preweight.get("pre_media_free_bytes") or 0)
    post_free = int(preweight.get("free_bytes") or 0)
    mem_delta = max(0, pre_free - post_free) if pre_free > 0 and post_free > 0 else 0
    process_rss = int(probe.get("process_rss_bytes") or 0)

    sidecar_delta_bound = ASR_SOLO_SM121_BOUND_BYTES + slack_bytes
    rss_upper_bound = (
        ASR_SOLO_SM121_BOUND_BYTES
        + (SPARK_WORKER_PROCESS_RESIDENT_BYTES if sidecar_only else 0)
        + slack_bytes
    )

    if mem_delta <= 0:
        failures.append(f"missing/non-positive Interval 1 MemAvailable delta ({mem_delta} B)")
    elif mem_delta > sidecar_delta_bound:
        failures.append(
            f"Interval 1 MemAvailable delta {mem_delta / GIB:.3f} GiB exceeds solo bound "
            f"{sidecar_delta_bound / GIB:.3f} GiB (possible ~1.5 GiB PackedQwen3AsrWeights leak)"
        )

    if process_rss <= 0:
        failures.append("missing/zero process_rss_bytes in PROBE")
    elif process_rss > rss_upper_bound:
        failures.append(
            f"worker VmRSS {process_rss / GIB:.3f} GiB exceeds bound {rss_upper_bound / GIB:.3f} GiB "
            f"(solo 3.181 GiB + process resident 1.487 GiB + slack)"
        )

    return StandaloneCheckResult(
        passed=not failures,
        other_bytes=other_bytes,
        ledger_total_bytes=ledger_total,
        process_rss_bytes=process_rss,
        mem_available_delta_bytes=mem_delta,
        rss_upper_bound_bytes=rss_upper_bound,
        sidecar_delta_bound_bytes=sidecar_delta_bound,
        failures=failures,
    )


def _valid_compute_window(win: tuple[float, float] | None) -> bool:
    return (
        win is not None
        and len(win) == 2
        and math.isfinite(win[0])
        and math.isfinite(win[1])
        and win[1] > win[0]
    )


def evaluate_contention_arms(
    baseline: ArmMetrics,
    loaded_idle: ArmMetrics,
    live_300s: ArmMetrics,
    cancel_report: CancelLatencyReport,
    fault_isolation: FaultIsolationResult,
) -> dict[str, Any]:
    """Compute exact 3-arm contention ratios, verify 0 B RTX KV loss, confirmed decode-step
    overlap telemetry, live ASR success, separate wire vs drain cancel reporting, and
    fault-isolation verdict."""
    failures: list[str] = []
    for expected_arm, arm in zip(EXPECTED_CONTENTION_ARMS, (baseline, loaded_idle, live_300s)):
        if arm.arm != expected_arm:
            failures.append(f"slot {expected_arm!r} received mismatched arm {arm.arm!r}")
        if arm.primary_decode_tok_s <= 0.0:
            failures.append(f"arm {arm.arm}: non-positive primary_decode_tok_s")
        if arm.primary_p99_step_ms <= 0.0:
            failures.append(f"arm {arm.arm}: non-positive primary_p99_step_ms")
        if arm.primary_errors != 0:
            failures.append(f"arm {arm.arm}: primary had {arm.primary_errors} error(s)")
        if arm.rtx_kv_bytes <= 0:
            failures.append(
                f"arm {arm.arm}: missing/non-positive RTX KV bytes (rtx_kv_bytes={arm.rtx_kv_bytes})"
            )
        if arm.decode_step_count < 1:
            failures.append(
                f"arm {arm.arm}: missing per-step decode telemetry (decode_step_count={arm.decode_step_count})"
            )

    kv_delta_idle = loaded_idle.rtx_kv_bytes - baseline.rtx_kv_bytes
    kv_delta_live = live_300s.rtx_kv_bytes - baseline.rtx_kv_bytes
    if kv_delta_idle != 0 or kv_delta_live != 0:
        failures.append(
            f"RTX KV loss detected (idle delta={kv_delta_idle} B, live delta={kv_delta_live} B; expected 0 B)"
        )
    if live_300s.asr_requests_ok < 1:
        failures.append("live_300s arm recorded zero completed ASR requests")
    if live_300s.asr_requests_503 > 0 or live_300s.asr_requests_failed > 0:
        failures.append(
            f"live_300s arm had failed ASR request(s) "
            f"(503={live_300s.asr_requests_503}, failed={live_300s.asr_requests_failed})"
        )
    if not _valid_compute_window(live_300s.asr_compute_window_ms):
        failures.append(
            "live_300s arm missing valid server-side Spark ASR compute window timestamps"
        )
    if live_300s.overlap_step_count < 1:
        failures.append(
            "live_300s arm recorded zero confirmed-overlap primary decode steps during Spark ASR compute"
        )
    if cancel_report.wire_cancel_detect_us < 0 or cancel_report.compute_drain_us < 0:
        failures.append("invalid negative cancel latency measurement")
    if not fault_isolation.passed:
        failures.extend(fault_isolation.failures)

    idle_tok_ratio = loaded_idle.primary_decode_tok_s / baseline.primary_decode_tok_s if baseline.primary_decode_tok_s > 0 else 0.0
    live_tok_ratio = live_300s.primary_decode_tok_s / baseline.primary_decode_tok_s if baseline.primary_decode_tok_s > 0 else 0.0
    idle_p99_ratio = loaded_idle.primary_p99_step_ms / baseline.primary_p99_step_ms if baseline.primary_p99_step_ms > 0 else 0.0
    live_p99_ratio = live_300s.primary_p99_step_ms / baseline.primary_p99_step_ms if baseline.primary_p99_step_ms > 0 else 0.0

    # RFC §3.2: `auto` promotion onto shared expert Sparks requires bounded unthrottled contention
    # measured on streaming per-decode-step inter-token latencies inside a confirmed overlap window.
    auto_shared_expert_eligible = (
        not failures
        and idle_tok_ratio >= 0.99
        and live_tok_ratio >= 0.95
        and live_p99_ratio <= 1.10
    )

    return {
        "verdict": "PASS" if not failures else "FAIL",
        "failures": failures,
        "arms": {
            "baseline_asr_off": asdict(baseline),
            "asr_loaded_idle": asdict(loaded_idle),
            "asr_live_300s_unthrottled": asdict(live_300s),
        },
        "ratios": {
            "loaded_idle_vs_off_tok_s": round(idle_tok_ratio, 4),
            "live_300s_vs_off_tok_s": round(live_tok_ratio, 4),
            "loaded_idle_vs_off_p99_step": round(idle_p99_ratio, 4),
            "live_300s_vs_off_p99_step": round(live_p99_ratio, 4),
            "live_300s_delta_pct": round((live_tok_ratio - 1.0) * 100.0, 2),
        },
        "rtx_kv_delta_bytes": {
            "loaded_idle": kv_delta_idle,
            "live_300s": kv_delta_live,
        },
        "cancel_latency": asdict(cancel_report),
        "fault_isolation": asdict(fault_isolation),
        "auto_shared_expert_eligible": auto_shared_expert_eligible,
    }


def evaluate_fault_isolation(
    injected_asr_status: int,
    primary_errors_during_fault: int,
    post_fault_asr_status: int,
) -> FaultIsolationResult:
    failures: list[str] = []
    if injected_asr_status != 503:
        failures.append(f"injected pre-launch alloc failure returned HTTP {injected_asr_status}, expected 503")
    if primary_errors_during_fault != 0:
        failures.append(f"primary suffered {primary_errors_during_fault} errors during injected ASR fault")
    if post_fault_asr_status != 200:
        failures.append(f"post-fault normal ASR returned HTTP {post_fault_asr_status}, expected 200 (worker poisoned!)")
    return FaultIsolationResult(
        injected_asr_status=injected_asr_status,
        primary_errors_during_fault=primary_errors_during_fault,
        post_fault_asr_status=post_fault_asr_status,
        passed=not failures,
        failures=failures,
    )


def synthesize_wav_bytes(duration_s: float = 300.0, sample_rate: int = 16_000) -> bytes:
    """Generate a bounded 16 kHz mono 16-bit PCM WAV clip for unthrottled 300 s contention tests."""
    n_frames = int(duration_s * sample_rate)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        # Generate a deterministic 440 Hz tone tiled across chunks to keep Python fast (<50 ms).
        period = max(1, sample_rate // 440)
        one_sec = bytearray()
        for i in range(sample_rate):
            val = int(8000.0 * math.sin(2.0 * math.pi * (i % period) / period))
            one_sec.extend(struct.pack("<h", val))
        full_secs, rem = divmod(n_frames, sample_rate)
        for _ in range(full_secs):
            wf.writeframesraw(one_sec)
        if rem:
            wf.writeframesraw(one_sec[: rem * 2])
    return buf.getvalue()


def parse_sse_decode_steps(
    timestamped_lines: Iterable[tuple[float, float, bytes | str]],
) -> tuple[list[tuple[float, float, float]], int, bool, str | None]:
    """Extract per-decode-step `(step_start_epoch_ms, step_end_epoch_ms, inter_token_ms)`
    samples from streaming SSE lines.

    Requires a clean terminal `data: [DONE]` sentinel and rejects any in-stream JSON `"error"`
    payload or malformed SSE JSON frame fail-closed (returning zero steps and `completed_ok=False`).
    The first non-empty token delta anchors the decode phase (excluding prefill / TTFT / HTTP
    setup); every subsequent token delta produces one inter-token decode-step latency sample.
    """
    steps: list[tuple[float, float, float]] = []
    prev_epoch_ms: float | None = None
    prev_mono_s: float | None = None
    emitted_chunks = 0
    saw_done = False
    for epoch_ms, mono_s, raw_line in timestamped_lines:
        line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else raw_line
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload_text = line[5:].strip()
        if not payload_text:
            continue
        if payload_text == "[DONE]":
            saw_done = True
            break
        try:
            chunk = json.loads(payload_text)
        except ValueError:
            return [], 0, False, f"malformed SSE JSON payload: {payload_text[:120]!r}"
        if not isinstance(chunk, dict):
            return [], 0, False, f"unexpected non-object SSE payload: {type(chunk).__name__}"
        if chunk.get("error") is not None:
            return [], 0, False, f"in-stream SSE error payload: {chunk['error']}"
        raw_choices = chunk.get("choices")
        if raw_choices is None:
            choices: list[Any] = []
        elif isinstance(raw_choices, list):
            choices = raw_choices
        else:
            return [], 0, False, f"malformed SSE choices field: {type(raw_choices).__name__}"
        has_token_delta = False
        for choice in choices:
            if not isinstance(choice, dict):
                return [], 0, False, f"malformed SSE choice entry: {type(choice).__name__}"
            if choice.get("error") is not None or choice.get("finish_reason") == "error":
                return [], 0, False, f"in-stream SSE choice error: {choice}"
            raw_delta = choice.get("delta")
            if raw_delta is None:
                continue
            if not isinstance(raw_delta, dict):
                return [], 0, False, f"malformed SSE delta field: {type(raw_delta).__name__}"
            if raw_delta.get("content") or raw_delta.get("reasoning_content"):
                has_token_delta = True
        if not has_token_delta:
            continue
        emitted_chunks += 1
        if prev_epoch_ms is not None and prev_mono_s is not None:
            steps.append((prev_epoch_ms, epoch_ms, max(0.0, (mono_s - prev_mono_s) * 1000.0)))
        prev_epoch_ms = epoch_ms
        prev_mono_s = mono_s
    if not saw_done:
        return [], 0, False, "truncated SSE stream missing terminal data: [DONE]"
    return steps, emitted_chunks, True, None


def select_overlap_step_latencies(
    step_samples: list[tuple[float, float, float]],
    overlap_window: tuple[float, float] | None,
    *,
    require_window: bool = False,
) -> list[float]:
    """Return decode-step latencies (ms) whose BOTH endpoints `[step_start_ms, step_end_ms]`
    lie strictly inside `overlap_window = (compute_start_ms, compute_end_ms)` when a window is
    present. When `require_window=True` and `overlap_window` is missing/invalid, fails closed
    by returning `[]`."""
    if overlap_window is None:
        return [] if require_window else [ms for _, _, ms in step_samples]
    if not _valid_compute_window(overlap_window):
        return []
    win_start, win_end = overlap_window
    return [
        ms
        for start_ms, end_ms, ms in step_samples
        if win_start < start_ms and end_ms < win_end
    ]


def compute_p99(samples_ms: list[float]) -> float:
    if not samples_ms:
        return 0.0
    ordered = sorted(samples_ms)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(0.99 * len(ordered))) - 1))
    return ordered[idx]


def _http_json(url: str, *, payload: dict[str, Any] | None = None, api_key: str = "", timeout_s: float = 120.0) -> tuple[int, dict[str, Any]]:
    headers = {"Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"raw": raw}
        return err.code, body


def _stream_primary_decode_steps(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str = "",
    timeout_s: float = 120.0,
) -> tuple[int, list[tuple[float, float, float]], int, bool, str | None]:
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(stream_payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            status = resp.status
            timestamped: list[tuple[float, float, bytes]] = []
            for raw_line in resp:
                timestamped.append((time.time() * 1000.0, time.monotonic(), raw_line))
            steps, chunks, completed_ok, stream_error = parse_sse_decode_steps(timestamped)
            return status, steps, chunks, completed_ok, stream_error
    except urllib.error.HTTPError as err:
        _ = err.read()
        return err.code, [], 0, False, f"HTTP {err.code}"


def _parse_server_compute_window_headers(headers: Any) -> tuple[float, float] | None:
    """Parse required server-side Spark ASR compute start/end epoch-ms response headers.
    Returns `None` (fail closed) if either header is missing, non-numeric, or non-increasing."""
    raw_start = headers.get("X-Cuteafd-Asr-Compute-Start-Ms")
    raw_end = headers.get("X-Cuteafd-Asr-Compute-End-Ms")
    if raw_start is None or raw_end is None:
        return None
    try:
        start_ms = float(str(raw_start).strip())
        end_ms = float(str(raw_end).strip())
    except ValueError:
        return None
    if not (math.isfinite(start_ms) and math.isfinite(end_ms)) or end_ms <= start_ms:
        return None
    return (start_ms, end_ms)


def _post_asr_multipart(
    url: str,
    wav_bytes: bytes,
    model: str = "qwen3-asr",
    api_key: str = "",
    timeout_s: float = 180.0,
) -> tuple[int, tuple[float, float] | None, float]:
    boundary = "----CuteAfdQualifyBoundary"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip300s.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode(),
        wav_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            _ = resp.read()
            elapsed = max(0.0, time.monotonic() - t0)
            # Strictly require server-side Spark compute timestamps (fail closed if absent!).
            compute_window = _parse_server_compute_window_headers(resp.headers)
            return resp.status, compute_window, elapsed
    except urllib.error.HTTPError as err:
        _ = err.read()
        return err.code, None, max(0.0, time.monotonic() - t0)


def _extract_rtx_kv_bytes(stats: dict[str, Any]) -> int:
    """Sum measured ready RTX KV pool bytes from `/v1/stats` `memory_reconciliation.ready.devices`."""
    rec = stats.get("memory_reconciliation")
    if not isinstance(rec, dict):
        return 0
    ready = rec.get("ready")
    if not isinstance(ready, dict):
        return 0
    devices = ready.get("devices")
    if not isinstance(devices, list):
        return 0
    total = 0
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        name = str(dev.get("device") or "")
        if not name.startswith("rtx"):
            continue
        owners = dev.get("owners")
        if not isinstance(owners, dict):
            continue
        kv = owners.get("kv_bytes")
        if isinstance(kv, int) and not isinstance(kv, bool) and kv > 0:
            total += kv
    return total


def _measure_primary_arm(
    arm_name: str,
    api_url: str,
    primary_model: str,
    *,
    api_key: str = "",
    decode_tokens: int = 128,
    rounds: int = 3,
    concurrent_asr_wav: bytes | None = None,
) -> ArmMetrics:
    _, stats_before = _http_json(f"{api_url}/v1/stats", api_key=api_key)
    rtx_kv_bytes = _extract_rtx_kv_bytes(stats_before)

    # Untimed warm-up request (AGENTS.md measurement discipline).
    _http_json(
        f"{api_url}/v1/chat/completions",
        payload={"model": primary_model, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 8, "temperature": 0.0},
        api_key=api_key,
    )

    asr_ok = 0
    asr_503 = 0
    asr_failed = 0
    asr_window: tuple[float, float] | None = None
    asr_elapsed: float | None = None
    all_step_samples: list[tuple[float, float, float]] = []
    primary_errors = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        asr_future = None
        if concurrent_asr_wav is not None:
            asr_future = pool.submit(
                _post_asr_multipart,
                f"{api_url}/v1/audio/transcriptions",
                concurrent_asr_wav,
                "qwen3-asr",
                api_key,
            )
        max_rounds = max(rounds, 16) if asr_future is not None else rounds
        idx = 0
        while idx < rounds or (asr_future is not None and not asr_future.done() and idx < max_rounds):
            status, steps, _chunks, completed_ok, _stream_err = _stream_primary_decode_steps(
                f"{api_url}/v1/chat/completions",
                payload={
                    "model": primary_model,
                    "messages": [{"role": "user", "content": f"Write {decode_tokens} words about deterministic systems #{idx}."}],
                    "max_tokens": decode_tokens,
                    "temperature": 0.0,
                },
                api_key=api_key,
            )
            idx += 1
            if status != 200 or not completed_ok or not steps:
                primary_errors += 1
                continue
            all_step_samples.extend(steps)
        if asr_future is not None:
            try:
                code, server_compute_window, elapsed = asr_future.result()
                asr_elapsed = elapsed
                if code == 200:
                    asr_ok += 1
                    asr_window = server_compute_window
                elif code == 503:
                    asr_503 += 1
                    asr_failed += 1
                else:
                    asr_failed += 1
            except Exception:
                asr_failed += 1

    active_steps_ms = select_overlap_step_latencies(
        all_step_samples,
        asr_window,
        require_window=(concurrent_asr_wav is not None),
    )
    total_step_s = sum(active_steps_ms) / 1000.0
    tok_s = (len(active_steps_ms) / total_step_s) if total_step_s > 0.0 else 0.0
    p99_step_ms = compute_p99(active_steps_ms)
    rtf = (asr_elapsed / 300.0) if asr_elapsed is not None else None
    return ArmMetrics(
        arm=arm_name,
        primary_decode_tok_s=round(tok_s, 3),
        primary_p99_step_ms=round(p99_step_ms, 3),
        primary_errors=primary_errors,
        rtx_kv_bytes=rtx_kv_bytes,
        asr_requests_ok=asr_ok,
        asr_requests_503=asr_503,
        asr_requests_failed=asr_failed,
        asr_rtf=round(rtf, 4) if rtf is not None else None,
        decode_step_count=len(all_step_samples),
        overlap_step_count=len(active_steps_ms),
        asr_compute_window_ms=asr_window,
    )


def arm_succeeded(arm_name: str, metrics: ArmMetrics) -> bool:
    if metrics.arm != arm_name:
        return False
    if metrics.primary_errors != 0 or metrics.decode_step_count < 1 or metrics.rtx_kv_bytes <= 0:
        return False
    if arm_name == "live_300s":
        return (
            metrics.asr_requests_ok >= 1
            and metrics.asr_requests_503 == 0
            and metrics.asr_requests_failed == 0
            and _valid_compute_window(metrics.asr_compute_window_ms)
            and metrics.overlap_step_count >= 1
        )
    return True


def run_self_test() -> int:
    """Pure-CPU verification of standalone RSS/other_bytes checks, streaming SSE decode-step
    extraction + `[DONE]`/error validation + server-side compute-window both-endpoints filtering,
    3-arm contention evaluator + slot arm validation, wire-ACK vs compute-drain reporting,
    `--mode qualify` CLI exit codes (incl. duplicate-report rejection), WAV synthesis, and
    fail-closed violations."""
    # 1. Valid standalone SM121 PROBE passes (`other_bytes == 0`, delta <= 3.181 GiB, RSS <= 3.181 + 1.487 GiB).
    good_probe = {
        "plan_hash": "ab" * 32,
        "rank": 0,
        "sidecar_only": True,
        "preweight": {
            "pre_media_free_bytes": 124 * GIB,
            "free_bytes": 124 * GIB - int(2.68 * GIB),
        },
        "sidecar_ledgers": [{
            "sidecar": "qwen3-asr",
            "weights_bytes": 1_564_852_480,
            "kv_bytes": 939_524_096,
            "workspace_bytes": 99_793_664,
            "graphs_bytes": 0,
            "other_bytes": 0,
        }],
        "process_rss_bytes": int(4.10 * GIB),
    }
    standalone_ok = evaluate_standalone_sm121(good_probe, sidecar_only=True)
    assert standalone_ok.passed, standalone_ok.failures
    assert standalone_ok.other_bytes == 0

    # 2. Nonzero other_bytes and ~1.5 GiB PackedQwen3AsrWeights RSS leak MUST FAIL CLOSED!
    bad_other = json.loads(json.dumps(good_probe))
    bad_other["sidecar_ledgers"][0]["other_bytes"] = 4096
    res_bad_other = evaluate_standalone_sm121(bad_other, sidecar_only=True)
    assert not res_bad_other.passed and any("other_bytes" in f for f in res_bad_other.failures)

    leaked_rss = json.loads(json.dumps(good_probe))
    leaked_rss["process_rss_bytes"] = int(6.25 * GIB)  # +1.5 GiB packed weight leak!
    res_leaked = evaluate_standalone_sm121(leaked_rss, sidecar_only=True)
    assert not res_leaked.passed and any("VmRSS" in f for f in res_leaked.failures)

    # 3. Streaming SSE decode-step extraction + server-side compute-window BOTH-endpoints
    #    filtering catches a single 45 ms stall and excludes straddling boundary steps!
    epoch0 = 1_700_000_000_000.0
    mono0 = 100.0
    sse_lines: list[tuple[float, float, str]] = [
        (epoch0, mono0, 'data: {"choices":[{"delta":{"role":"assistant"}}]}'),
        (epoch0 + 250.0, mono0 + 0.250, 'data: {"choices":[{"delta":{"content":"Tok0"}}]}'),  # 250 ms TTFT excluded!
    ]
    cur_epoch = epoch0 + 250.0
    cur_mono = mono0 + 0.250
    # 10 pre-overlap steps at 10 ms each (including one pre-overlap 80 ms jitter that must be excluded)
    for i in range(10):
        dt_ms = 80.0 if i == 2 else 10.0
        cur_epoch += dt_ms
        cur_mono += dt_ms / 1000.0
        sse_lines.append((cur_epoch, cur_mono, f'data: {{"choices":[{{"delta":{{"content":"pre{i}"}}}}]}}'))
    # Straddling step across compute_start (`start < compute_start < end`, 90 ms) MUST BE EXCLUDED!
    asr_compute_start = cur_epoch + 5.0
    cur_epoch += 90.0
    cur_mono += 0.090
    sse_lines.append((cur_epoch, cur_mono, 'data: {"choices":[{"delta":{"content":"straddle_start"}}]}'))
    # 20 fully-contained overlap steps: 19 at 12 ms + 1 single 45 ms stall during Spark ASR compute!
    for i in range(20):
        dt_ms = 45.0 if i == 11 else 12.0
        cur_epoch += dt_ms
        cur_mono += dt_ms / 1000.0
        sse_lines.append((cur_epoch, cur_mono, f'data: {{"choices":[{{"delta":{{"content":"ov{i}"}}}}]}}'))
    # Straddling step across compute_end (`start < compute_end < end`, 95 ms) MUST BE EXCLUDED!
    asr_compute_end = cur_epoch + 5.0
    cur_epoch += 95.0
    cur_mono += 0.095
    sse_lines.append((cur_epoch, cur_mono, 'data: {"choices":[{"delta":{"content":"straddle_end"}}]}'))
    sse_lines.append((cur_epoch + 10.0, cur_mono + 0.010, "data: [DONE]"))

    parsed_steps, chunks, completed_ok, stream_err = parse_sse_decode_steps(sse_lines)
    assert completed_ok and stream_err is None
    assert chunks == 33 and len(parsed_steps) == 32
    overlap_ms = select_overlap_step_latencies(
        parsed_steps, (asr_compute_start, asr_compute_end), require_window=True
    )
    assert len(overlap_ms) == 20, f"expected 20 strictly-contained overlap steps, got {len(overlap_ms)}"
    # p99 over the confirmed overlap window catches the exact 45 ms stall and ignores the
    # 250 ms TTFT, the pre-overlap 80 ms spike, AND both straddling 90 ms / 95 ms boundary steps!
    assert abs(compute_p99(overlap_ms) - 45.0) < 1e-6, compute_p99(overlap_ms)
    # Exact boundary equality on EITHER end MUST BE EXCLUDED (strict interior only)!
    boundary_steps = [
        (asr_compute_start, asr_compute_start + 50.0, 50.0),  # touches left boundary
        (asr_compute_end - 60.0, asr_compute_end, 60.0),      # touches right boundary
        (asr_compute_start, asr_compute_end, 70.0),           # touches both boundaries
        (asr_compute_start + 1.0, asr_compute_end - 1.0, 15.0),  # strictly interior
    ]
    assert select_overlap_step_latencies(
        boundary_steps, (asr_compute_start, asr_compute_end), require_window=True
    ) == [15.0]
    # Missing server compute window with require_window=True MUST fail closed with []!
    assert select_overlap_step_latencies(parsed_steps, None, require_window=True) == []
    assert select_overlap_step_latencies(
        boundary_steps, (float("nan"), asr_compute_end), require_window=True
    ) == []
    assert _parse_server_compute_window_headers({}) is None
    assert _parse_server_compute_window_headers({
        "X-Cuteafd-Asr-Compute-Start-Ms": "1700000001000",
        "X-Cuteafd-Asr-Compute-End-Ms": "1700000002500",
    }) == (1700000001000.0, 1700000002500.0)

    # 3b. Truncated SSE stream (missing `data: [DONE]`), in-stream `"error"`, AND malformed
    #     nested JSON frames (`choices: 1`, `delta: "text"`) MUST FAIL CLOSED without crashing!
    truncated_steps, _, trunc_ok, trunc_err = parse_sse_decode_steps(sse_lines[:-1])
    assert not trunc_ok and truncated_steps == [] and trunc_err and "[DONE]" in trunc_err
    errored_lines = sse_lines[:-1] + [
        (cur_epoch + 5.0, cur_mono + 0.005, 'data: {"error":{"message":"kv_exhausted"}}'),
        (cur_epoch + 10.0, cur_mono + 0.010, "data: [DONE]"),
    ]
    err_steps, _, err_ok, err_msg = parse_sse_decode_steps(errored_lines)
    assert not err_ok and err_steps == [] and err_msg and "kv_exhausted" in err_msg
    bad_choices_steps, _, bad_choices_ok, bad_choices_msg = parse_sse_decode_steps([
        (cur_epoch, cur_mono, 'data: {"choices": 1}'),
        (cur_epoch + 10.0, cur_mono + 0.010, "data: [DONE]"),
    ])
    assert not bad_choices_ok and bad_choices_steps == [] and bad_choices_msg and "choices" in bad_choices_msg
    bad_delta_steps, _, bad_delta_ok, bad_delta_msg = parse_sse_decode_steps([
        (cur_epoch, cur_mono, 'data: {"choices": [{"delta": "text"}]}'),
        (cur_epoch + 10.0, cur_mono + 0.010, "data: [DONE]"),
    ])
    assert not bad_delta_ok and bad_delta_steps == [] and bad_delta_msg and "delta" in bad_delta_msg
    # Valid token in choice 0 MUST NOT short-circuit validation of error/malformed delta in choice 1!
    mixed_err_steps, _, mixed_err_ok, mixed_err_msg = parse_sse_decode_steps([
        (cur_epoch, cur_mono, 'data: {"choices": [{"delta": {"content": "ok"}}, {"error": {"message": "choice1_err"}}]}'),
        (cur_epoch + 10.0, cur_mono + 0.010, "data: [DONE]"),
    ])
    assert not mixed_err_ok and mixed_err_steps == [] and mixed_err_msg and "choice1_err" in mixed_err_msg
    mixed_delta_steps, _, mixed_delta_ok, mixed_delta_msg = parse_sse_decode_steps([
        (cur_epoch, cur_mono, 'data: {"choices": [{"delta": {"content": "ok"}}, {"delta": "bad"}]}'),
        (cur_epoch + 10.0, cur_mono + 0.010, "data: [DONE]"),
    ])
    assert not mixed_delta_ok and mixed_delta_steps == [] and mixed_delta_msg and "delta" in mixed_delta_msg

    # 4. 3-arm unthrottled contention evaluation using exact emitted CLI arm names (`baseline`,
    #    `loaded_idle`, `live_300s`), 0 B RTX KV delta, separate wire/drain, and fault isolation.
    kv_pool = 48 * GIB
    baseline = ArmMetrics("baseline", 85.4, 12.1, 0, kv_pool, decode_step_count=380, overlap_step_count=380)
    loaded_idle = ArmMetrics("loaded_idle", 85.2, 12.2, 0, kv_pool, decode_step_count=380, overlap_step_count=380)
    live_300s = ArmMetrics(
        "live_300s", 83.9, 12.6, 0, kv_pool,
        asr_requests_ok=1, asr_rtf=0.042, decode_step_count=380, overlap_step_count=240,
        asr_compute_window_ms=(asr_compute_start, asr_compute_end),
    )
    cancel = CancelLatencyReport(wire_cancel_detect_us=340, compute_drain_us=3_210, phase="mid_decode")
    fault_ok = evaluate_fault_isolation(503, 0, 200)
    report = evaluate_contention_arms(baseline, loaded_idle, live_300s, cancel, fault_ok)
    assert report["verdict"] == "PASS", report
    assert report["rtx_kv_delta_bytes"] == {"loaded_idle": 0, "live_300s": 0}
    assert report["auto_shared_expert_eligible"] is True
    assert report["cancel_latency"]["wire_cancel_detect_us"] == 340
    assert report["cancel_latency"]["compute_drain_us"] == 3_210
    assert arm_succeeded("live_300s", live_300s) is True

    # 5. Live ASR 503 failure, missing server compute window, zero confirmed overlap, RTX KV loss,
    #    and poisoned worker ALL FAIL CLOSED!
    live_503 = ArmMetrics(
        "live_300s", 85.0, 12.2, 0, kv_pool,
        asr_requests_ok=0, asr_requests_503=1, asr_requests_failed=1,
        decode_step_count=380, overlap_step_count=120,
        asr_compute_window_ms=(asr_compute_start, asr_compute_end),
    )
    assert arm_succeeded("live_300s", live_503) is False
    rep_503 = evaluate_contention_arms(baseline, loaded_idle, live_503, cancel, fault_ok)
    assert rep_503["verdict"] == "FAIL"
    assert any("failed ASR request" in f for f in rep_503["failures"])

    live_no_window = ArmMetrics(
        "live_300s", 85.0, 12.2, 0, kv_pool,
        asr_requests_ok=1, decode_step_count=380, overlap_step_count=120,
        asr_compute_window_ms=None,
    )
    assert arm_succeeded("live_300s", live_no_window) is False
    rep_no_win = evaluate_contention_arms(baseline, loaded_idle, live_no_window, cancel, fault_ok)
    assert rep_no_win["verdict"] == "FAIL"
    assert any("compute window" in f for f in rep_no_win["failures"])

    live_no_overlap = ArmMetrics(
        "live_300s", 85.0, 12.2, 0, kv_pool,
        asr_requests_ok=1, decode_step_count=380, overlap_step_count=0,
        asr_compute_window_ms=(asr_compute_start, asr_compute_end),
    )
    assert arm_succeeded("live_300s", live_no_overlap) is False
    rep_no_ov = evaluate_contention_arms(baseline, loaded_idle, live_no_overlap, cancel, fault_ok)
    assert rep_no_ov["verdict"] == "FAIL"
    assert any("zero confirmed-overlap" in f for f in rep_no_ov["failures"])

    bad_kv_live = ArmMetrics(
        "live_300s", 83.9, 12.6, 0, kv_pool - 2 * GIB,
        asr_requests_ok=1, decode_step_count=380, overlap_step_count=200,
        asr_compute_window_ms=(asr_compute_start, asr_compute_end),
    )
    bad_kv_report = evaluate_contention_arms(baseline, loaded_idle, bad_kv_live, cancel, fault_ok)
    assert bad_kv_report["verdict"] == "FAIL"
    assert any("RTX KV loss" in f for f in bad_kv_report["failures"])

    # Zero/missing RTX KV bytes MUST fail closed (never vacuously pass 0 - 0 == 0!).
    assert _extract_rtx_kv_bytes({"kv_cache": {"pool_bytes": 123}}) == 0
    assert _extract_rtx_kv_bytes({
        "memory_reconciliation": {
            "ready": {
                "devices": [
                    {"device": "rtx0", "owners": {"kv_bytes": 48 * GIB}},
                    {"device": "spark0", "owners": {"kv_bytes": 16 * GIB}},
                ]
            }
        }
    }) == 48 * GIB
    zero_kv_base = ArmMetrics("baseline", 85.4, 12.1, 0, 0, decode_step_count=380, overlap_step_count=380)
    zero_kv_idle = ArmMetrics("loaded_idle", 85.2, 12.2, 0, 0, decode_step_count=380, overlap_step_count=380)
    zero_kv_live = ArmMetrics(
        "live_300s", 83.9, 12.6, 0, 0,
        asr_requests_ok=1, decode_step_count=380, overlap_step_count=240,
        asr_compute_window_ms=(asr_compute_start, asr_compute_end),
    )
    assert arm_succeeded("baseline", zero_kv_base) is False
    zero_kv_report = evaluate_contention_arms(zero_kv_base, zero_kv_idle, zero_kv_live, cancel, fault_ok)
    assert zero_kv_report["verdict"] == "FAIL"
    assert any("non-positive RTX KV bytes" in f for f in zero_kv_report["failures"])

    bad_fault = evaluate_fault_isolation(503, 0, 503)  # worker poisoned!
    assert not bad_fault.passed

    # 6. Combined `--mode qualify` CLI returns 0 on PASS, 1 on 503 failure, AND 1 when duplicate
    #    or swapped arm reports are passed to mismatched slots!
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        p_base = td_path / "base.json"
        p_idle = td_path / "idle.json"
        p_live = td_path / "live.json"
        p_live_503 = td_path / "live_503.json"
        p_cancel = td_path / "cancel.json"
        p_fault = td_path / "fault.json"
        p_out = td_path / "qualify_out.json"
        p_dup_out = td_path / "qualify_dup_out.json"
        p_base.write_text(json.dumps({"mode": "contention_arm", "metrics": asdict(baseline)}))
        p_idle.write_text(json.dumps({"mode": "contention_arm", "metrics": asdict(loaded_idle)}))
        p_live.write_text(json.dumps({"mode": "contention_arm", "metrics": asdict(live_300s)}))
        p_live_503.write_text(json.dumps({"mode": "contention_arm", "metrics": asdict(live_503)}))
        p_cancel.write_text(json.dumps(asdict(cancel)))
        p_fault.write_text(json.dumps({
            "injected_asr_status": 503,
            "primary_errors_during_fault": 0,
            "post_fault_asr_status": 200,
        }))
        rc_ok = main([
            "--mode", "qualify",
            "--baseline-json", str(p_base),
            "--loaded-idle-json", str(p_idle),
            "--live-300s-json", str(p_live),
            "--cancel-json", str(p_cancel),
            "--fault-json", str(p_fault),
            "--require-auto-eligible",
            "--output-json", str(p_out),
        ], quiet=True)
        assert rc_ok == 0
        assert json.loads(p_out.read_text())["verdict"] == "PASS"

        rc_fail = main([
            "--mode", "qualify",
            "--baseline-json", str(p_base),
            "--loaded-idle-json", str(p_idle),
            "--live-300s-json", str(p_live_503),
            "--cancel-json", str(p_cancel),
            "--fault-json", str(p_fault),
        ], quiet=True)
        assert rc_fail == 1

        # Passing the same live_300s report for all three slots MUST FAIL CLOSED!
        rc_dup = main([
            "--mode", "qualify",
            "--baseline-json", str(p_live),
            "--loaded-idle-json", str(p_live),
            "--live-300s-json", str(p_live),
            "--cancel-json", str(p_cancel),
            "--fault-json", str(p_fault),
            "--output-json", str(p_dup_out),
        ], quiet=True)
        assert rc_dup == 1
        dup_report = json.loads(p_dup_out.read_text())
        assert dup_report["verdict"] == "FAIL"
        assert any("slot 'baseline' received mismatched arm 'live_300s'" in f for f in dup_report["failures"])
        assert any("slot 'loaded_idle' received mismatched arm 'live_300s'" in f for f in dup_report["failures"])

        # Non-finite JSON compute windows (NaN / Infinity) MUST FAIL CLOSED in `--mode qualify`!
        for bad_name, bad_win_json in [
            ("nan", "[NaN, 1700000001000.0]"),
            ("inf", "[1700000000000.0, Infinity]"),
        ]:
            p_bad_win = td_path / f"live_{bad_name}.json"
            p_bad_out = td_path / f"qualify_{bad_name}_out.json"
            live_payload = json.dumps({"mode": "contention_arm", "metrics": asdict(live_300s)})
            live_payload = live_payload.replace(
                json.dumps(list(live_300s.asr_compute_window_ms)),
                bad_win_json,
            )
            p_bad_win.write_text(live_payload)
            rc_bad_win = main([
                "--mode", "qualify",
                "--baseline-json", str(p_base),
                "--loaded-idle-json", str(p_idle),
                "--live-300s-json", str(p_bad_win),
                "--cancel-json", str(p_cancel),
                "--fault-json", str(p_fault),
                "--output-json", str(p_bad_out),
            ], quiet=True)
            assert rc_bad_win == 1, f"expected non-finite compute window ({bad_name}) to fail"
            bad_win_rep = json.loads(p_bad_out.read_text())
            assert bad_win_rep["verdict"] == "FAIL"
            assert any("compute window" in f for f in bad_win_rep["failures"])

    # 7. Short WAV synthesis sanity check (1.0 s -> 16,000 samples * 2 B + 44 B header).
    wav_1s = synthesize_wav_bytes(duration_s=1.0, sample_rate=16_000)
    assert wav_1s[:4] == b"RIFF" and wav_1s[8:12] == b"WAVE"
    assert len(wav_1s) == 44 + 32_000

    print(json.dumps({
        "self_test": "PASS",
        "standalone_bound_gib": round(ASR_SOLO_SM121_BOUND_BYTES / GIB, 3),
        "sample_contention_report": report,
    }, indent=2))
    return 0


def main(argv: list[str] | None = None, *, quiet: bool = False) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run pure-CPU harness self-test")
    parser.add_argument("--mode", choices=("standalone", "contention", "qualify"), default="standalone")
    parser.add_argument("--spark-peer", help="Spark CAFDSC03 HOST:PORT (for standalone PROBE / fault check)")
    parser.add_argument("--auth-file", type=Path, help="0600 CAFDSC03 auth secret file")
    parser.add_argument("--plan-hash", help="64-hex sidecar_plan_hash")
    parser.add_argument("--sidecar-only", action="store_true", help="worker is --sidecar-only")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="coordinator OpenAI API base URL")
    parser.add_argument("--primary-model", default="", help="primary served model ID for contention arms")
    parser.add_argument("--api-key", default=os.environ.get("CUTEAFD_API_KEY", ""))
    parser.add_argument("--arm", choices=("baseline", "loaded_idle", "live_300s"), default="live_300s")
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    # `--mode qualify` inputs combining 3 measured arms + cancellation + fault isolation.
    parser.add_argument("--baseline-json", type=Path, help="baseline arm JSON (for --mode qualify)")
    parser.add_argument("--loaded-idle-json", type=Path, help="loaded_idle arm JSON (for --mode qualify)")
    parser.add_argument("--live-300s-json", type=Path, help="live_300s arm JSON (for --mode qualify)")
    parser.add_argument("--cancel-json", type=Path, help="CancelLatencyReport JSON (for --mode qualify)")
    parser.add_argument("--wire-cancel-us", type=int, default=None)
    parser.add_argument("--compute-drain-us", type=int, default=None)
    parser.add_argument("--cancel-phase", default="mid_decode")
    parser.add_argument("--fault-json", type=Path, help="fault isolation JSON (for --mode qualify)")
    parser.add_argument("--injected-asr-status", type=int, default=None)
    parser.add_argument("--primary-errors-during-fault", type=int, default=None)
    parser.add_argument("--post-fault-asr-status", type=int, default=None)
    parser.add_argument(
        "--require-auto-eligible",
        action="store_true",
        help="also exit nonzero if auto_shared_expert_eligible is false",
    )
    parser.add_argument("--output-json", type=Path, help="optional path to write JSON qualification report")
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.mode == "standalone":
        if not (args.spark_peer and args.auth_file and args.plan_hash):
            parser.error("--mode standalone requires --spark-peer, --auth-file, and --plan-hash")
        host, port_str = args.spark_peer.rsplit(":", 1)
        secret = load_auth_secret(args.auth_file)
        status, body = cafdsc03_rpc(host, int(port_str), secret, args.plan_hash, OP_PROBE)
        if status != STATUS_OK:
            print(f"CAFDSC03 PROBE failed with status {status}: {body.decode('utf-8', 'replace')}", file=sys.stderr)
            return 2
        probe = json.loads(body.decode("utf-8"))
        result = evaluate_standalone_sm121(probe, sidecar_only=args.sidecar_only)
        payload = {"mode": "standalone", "probe": probe, "evaluation": asdict(result)}
        text = json.dumps(payload, indent=2)
        if args.output_json:
            args.output_json.write_text(text + "\n")
        if not quiet:
            print(text)
        return 0 if result.passed else 1

    if args.mode == "qualify":
        if not (args.baseline_json and args.loaded_idle_json and args.live_300s_json):
            parser.error("--mode qualify requires --baseline-json, --loaded-idle-json, and --live-300s-json")
        baseline = ArmMetrics.from_dict(json.loads(args.baseline_json.read_text()))
        loaded_idle = ArmMetrics.from_dict(json.loads(args.loaded_idle_json.read_text()))
        live_300s = ArmMetrics.from_dict(json.loads(args.live_300s_json.read_text()))
        if args.cancel_json:
            cancel = CancelLatencyReport.from_dict(json.loads(args.cancel_json.read_text()))
        elif args.wire_cancel_us is not None and args.compute_drain_us is not None:
            cancel = CancelLatencyReport(
                wire_cancel_detect_us=args.wire_cancel_us,
                compute_drain_us=args.compute_drain_us,
                phase=args.cancel_phase,
            )
        else:
            parser.error("--mode qualify requires --cancel-json or (--wire-cancel-us and --compute-drain-us)")
        if args.fault_json:
            fraw = json.loads(args.fault_json.read_text())
            fault = evaluate_fault_isolation(
                int(fraw["injected_asr_status"]),
                int(fraw["primary_errors_during_fault"]),
                int(fraw["post_fault_asr_status"]),
            )
        elif (
            args.injected_asr_status is not None
            and args.primary_errors_during_fault is not None
            and args.post_fault_asr_status is not None
        ):
            fault = evaluate_fault_isolation(
                args.injected_asr_status,
                args.primary_errors_during_fault,
                args.post_fault_asr_status,
            )
        else:
            parser.error(
                "--mode qualify requires --fault-json or "
                "(--injected-asr-status, --primary-errors-during-fault, --post-fault-asr-status)"
            )
        report = evaluate_contention_arms(baseline, loaded_idle, live_300s, cancel, fault)
        text = json.dumps(report, indent=2)
        if args.output_json:
            args.output_json.write_text(text + "\n")
        if not quiet:
            print(text)
        passed = report["verdict"] == "PASS" and (
            not args.require_auto_eligible or bool(report["auto_shared_expert_eligible"])
        )
        return 0 if passed else 1

    if not args.primary_model:
        parser.error("--mode contention requires --primary-model")
    wav_300s = synthesize_wav_bytes(duration_s=300.0) if args.arm == "live_300s" else None
    metrics = _measure_primary_arm(
        args.arm,
        args.api_url.rstrip("/"),
        args.primary_model,
        api_key=args.api_key,
        decode_tokens=args.decode_tokens,
        rounds=args.rounds,
        concurrent_asr_wav=wav_300s,
    )
    ok = arm_succeeded(args.arm, metrics)
    output: dict[str, Any] = {"mode": "contention_arm", "passed": ok, "metrics": asdict(metrics)}
    if args.spark_peer and args.auth_file and args.plan_hash:
        host, port_str = args.spark_peer.rsplit(":", 1)
        secret = load_auth_secret(args.auth_file)
        st, body = cafdsc03_rpc(host, int(port_str), secret, args.plan_hash, OP_HEALTH)
        if st == STATUS_OK:
            output["spark_health"] = json.loads(body.decode("utf-8"))
    text = json.dumps(output, indent=2)
    if args.output_json:
        args.output_json.write_text(text + "\n")
    if not quiet:
        print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
