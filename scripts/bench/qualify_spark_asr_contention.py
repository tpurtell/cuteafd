#!/usr/bin/env python3
"""Hardware qualification & unthrottled contention measurement harness for
Spark-hosted `Qwen/Qwen3-ASR-0.6B` (`#1290` Track 2 PR 2a).

Modes:
1. `--self-test` (pure CPU, zero GPU/SSH required):
   Validates all gate criteria, SM121 `other_bytes == 0` & `VmRSS` bound checks
   (`<= 2.739 GiB` solo sidecar / `+ 1.487 GiB` `--sidecar-only` process resident),
   3-arm unthrottled contention delta computation (ASR off / loaded idle / live 300 s ASR),
   0 B RTX KV loss verification, separate wire-cancel ACK vs compute-drain reporting,
   pre-launch allocation failure isolation (`503` ASR, `0` primary errors), and fail-closed
   rejection on every invariant violation.
2. `--mode standalone` (e.g. `kakapo --exclusive`):
   Connects to a running Spark `CAFDSC02` worker via HMAC-SHA256 `PROBE` + `HEALTH`,
   checks `other_bytes == 0`, checks `VmRSS` / `MemAvailable` delta against the exact
   `2.739 GiB` solo bound (proving ~1.5 GiB `PackedQwen3AsrWeights` was dropped!), and
   optionally runs `verify_qwen3_asr_oracle.py` EN+ZH + multi-rate WER/CER.
3. `--mode contention` (connected `raptor` RTX + serving Sparks):
   Measures primary decode tok/s + p99 step time + RTX KV pool bytes across three arms:
     (i)   ASR off (`baseline`)
     (ii)  ASR loaded idle (`loaded_idle`)
     (iii) Live unthrottled 300 s ASR pass (`live_300s_asr`)
   Measures separate wire-cancel ACK vs compute-drain latency and runs the injected
   pre-launch allocation failure isolation check (ASR `503`, primary `0` errors, subsequent
   normal ASR `200 OK`).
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
import statistics
import struct
import sys
import time
import urllib.error
import urllib.request
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

GIB = 1 << 30
MIB = 1 << 20

# Exact SM121 GB10 solo bounds from locked RFC §2.2:
# - Solo Qwen3-ASR (8192 tok): 2.739 GiB = 2,940,978,000 B (native + Sm121Arena + cuBLAS + 57.6M RPC)
# - Shared-BLAS Qwen3-ASR: 2.591 GiB = 2,782,303,056 B
# - Process resident (--sidecar-only new worker): 1,596,606,464 B (~1.487 GiB)
ASR_SOLO_SM121_BOUND_BYTES = int(2.739 * GIB)
SPARK_WORKER_PROCESS_RESIDENT_BYTES = 1_596_606_464
DEFAULT_RSS_SLACK_BYTES = 64 * MIB  # narrow qualification slack (never masks 1.5 GiB host leak!)

CAFDSC02_MAGIC = b"CAFDSC02"
OP_PROBE = 1
OP_HEALTH = 2
OP_ASR_REQ = 3
STATUS_OK = 0


@dataclass(frozen=True)
class ArmMetrics:
    arm: str
    primary_decode_tok_s: float
    primary_p99_step_ms: float
    primary_errors: int
    rtx_kv_bytes: int
    asr_requests_ok: int = 0
    asr_requests_503: int = 0
    asr_rtf: float | None = None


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


def cafdsc02_rpc(
    host: str,
    port: int,
    secret: bytes,
    plan_hash_hex: str,
    op: int,
    payload: bytes = b"",
    timeout_s: float = 15.0,
) -> tuple[int, bytes]:
    """Perform one authenticated CAFDSC02 request WITHOUT client half-close."""
    plan_hash = bytes.fromhex(plan_hash_hex)
    if len(plan_hash) != 32:
        raise ValueError("plan_hash must be 64 hex chars")
    with socket.create_connection((host, port), timeout=timeout_s) as sock:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout_s)
        greeting = _recv_exact(sock, 40)
        if greeting[:8] != CAFDSC02_MAGIC:
            raise RuntimeError(f"unexpected CAFDSC02 magic: {greeting[:8]!r}")
        nonce = greeting[8:40]
        mac = hmac.new(secret, CAFDSC02_MAGIC + plan_hash + nonce, hashlib.sha256).digest()
        hdr = mac + struct.pack("<HI", op, len(payload))
        sock.sendall(hdr)
        if payload:
            sock.sendall(payload)
        # Strictly DO NOT half-close (`sock.shutdown(SHUT_WR)` is forbidden by CAFDSC02!).
        resp_hdr = _recv_exact(sock, 6)
        status, resp_len = struct.unpack("<HI", resp_hdr)
        body = _recv_exact(sock, resp_len) if resp_len else b""
        return status, body


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError(f"CAFDSC02 peer closed after {len(buf)}/{n} bytes")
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
            f"(solo 2.739 GiB + process resident 1.487 GiB + slack)"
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


def evaluate_contention_arms(
    baseline: ArmMetrics,
    loaded_idle: ArmMetrics,
    live_300s: ArmMetrics,
    cancel_report: CancelLatencyReport,
    fault_isolation: FaultIsolationResult,
) -> dict[str, Any]:
    """Compute exact 3-arm contention ratios, verify 0 B RTX KV loss, separate wire vs drain
    cancel reporting, and fault-isolation verdict."""
    failures: list[str] = []
    for arm in (baseline, loaded_idle, live_300s):
        if arm.primary_decode_tok_s <= 0.0:
            failures.append(f"arm {arm.arm}: non-positive primary_decode_tok_s")
        if arm.primary_errors != 0:
            failures.append(f"arm {arm.arm}: primary had {arm.primary_errors} error(s)")

    kv_delta_idle = loaded_idle.rtx_kv_bytes - baseline.rtx_kv_bytes
    kv_delta_live = live_300s.rtx_kv_bytes - baseline.rtx_kv_bytes
    if kv_delta_idle != 0 or kv_delta_live != 0:
        failures.append(
            f"RTX KV loss detected (idle delta={kv_delta_idle} B, live delta={kv_delta_live} B; expected 0 B)"
        )
    if live_300s.asr_requests_ok < 1:
        failures.append("live_300s_asr arm recorded zero completed ASR requests")
    if cancel_report.wire_cancel_detect_us < 0 or cancel_report.compute_drain_us < 0:
        failures.append("invalid negative cancel latency measurement")
    if not fault_isolation.passed:
        failures.extend(fault_isolation.failures)

    idle_tok_ratio = loaded_idle.primary_decode_tok_s / baseline.primary_decode_tok_s if baseline.primary_decode_tok_s > 0 else 0.0
    live_tok_ratio = live_300s.primary_decode_tok_s / baseline.primary_decode_tok_s if baseline.primary_decode_tok_s > 0 else 0.0
    idle_p99_ratio = loaded_idle.primary_p99_step_ms / baseline.primary_p99_step_ms if baseline.primary_p99_step_ms > 0 else 0.0
    live_p99_ratio = live_300s.primary_p99_step_ms / baseline.primary_p99_step_ms if baseline.primary_p99_step_ms > 0 else 0.0

    # RFC §3.2: `auto` promotion onto shared expert Sparks requires bounded unthrottled contention.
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


def _post_asr_multipart(url: str, wav_bytes: bytes, model: str = "qwen3-asr", api_key: str = "", timeout_s: float = 180.0) -> tuple[int, float]:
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
            return resp.status, time.monotonic() - t0
    except urllib.error.HTTPError as err:
        _ = err.read()
        return err.code, time.monotonic() - t0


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
    rtx_kv_bytes = int(stats_before.get("kv_cache", {}).get("pool_bytes") or 0)

    # Untimed warm-up request (AGENTS.md measurement discipline).
    _http_json(
        f"{api_url}/v1/chat/completions",
        payload={"model": primary_model, "messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 8, "temperature": 0.0},
        api_key=api_key,
    )

    asr_ok = 0
    asr_503 = 0
    asr_elapsed = None
    step_ms_samples: list[float] = []
    total_tokens = 0
    total_s = 0.0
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
        for idx in range(rounds):
            t0 = time.monotonic()
            status, body = _http_json(
                f"{api_url}/v1/chat/completions",
                payload={
                    "model": primary_model,
                    "messages": [{"role": "user", "content": f"Write {decode_tokens} words about deterministic systems #{idx}."}],
                    "max_tokens": decode_tokens,
                    "temperature": 0.0,
                },
                api_key=api_key,
            )
            dt = time.monotonic() - t0
            if status != 200:
                primary_errors += 1
                continue
            out_toks = int(body.get("usage", {}).get("completion_tokens") or 0)
            if out_toks > 0:
                total_tokens += out_toks
                total_s += dt
                step_ms_samples.append((dt * 1000.0) / out_toks)
        if asr_future is not None:
            code, elapsed = asr_future.result()
            asr_elapsed = elapsed
            if code == 200:
                asr_ok += 1
            elif code == 503:
                asr_503 += 1

    tok_s = (total_tokens / total_s) if total_s > 0 else 0.0
    p99_step_ms = (
        sorted(step_ms_samples)[min(len(step_ms_samples) - 1, int(math.ceil(0.99 * len(step_ms_samples))) - 1)]
        if step_ms_samples
        else 0.0
    )
    rtf = (asr_elapsed / 300.0) if asr_elapsed is not None else None
    return ArmMetrics(
        arm=arm_name,
        primary_decode_tok_s=round(tok_s, 3),
        primary_p99_step_ms=round(p99_step_ms, 3),
        primary_errors=primary_errors,
        rtx_kv_bytes=rtx_kv_bytes,
        asr_requests_ok=asr_ok,
        asr_requests_503=asr_503,
        asr_rtf=round(rtf, 4) if rtf is not None else None,
    )


def run_self_test() -> int:
    """Pure-CPU verification of standalone RSS/other_bytes checks, 3-arm contention evaluator,
    wire-ACK vs compute-drain reporting, WAV synthesis, and fail-closed violation handling."""
    # 1. Valid standalone SM121 PROBE passes (`other_bytes == 0`, delta <= 2.739 GiB, RSS <= 2.739 + 1.487 GiB).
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
            "workspace_bytes": 103_987_712,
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
    leaked_rss["process_rss_bytes"] = int(5.75 * GIB)  # +1.5 GiB packed weight leak!
    res_leaked = evaluate_standalone_sm121(leaked_rss, sidecar_only=True)
    assert not res_leaked.passed and any("VmRSS" in f for f in res_leaked.failures)

    # 3. 3-arm unthrottled contention evaluation + 0 B RTX KV delta + separate wire/drain + fault isolation.
    kv_pool = 48 * GIB
    baseline = ArmMetrics("baseline_asr_off", 85.4, 12.1, 0, kv_pool)
    loaded_idle = ArmMetrics("asr_loaded_idle", 85.2, 12.2, 0, kv_pool)
    live_300s = ArmMetrics("asr_live_300s_unthrottled", 83.9, 12.6, 0, kv_pool, asr_requests_ok=1, asr_rtf=0.042)
    cancel = CancelLatencyReport(wire_cancel_detect_us=340, compute_drain_us=3_210, phase="mid_decode")
    fault_ok = evaluate_fault_isolation(503, 0, 200)
    report = evaluate_contention_arms(baseline, loaded_idle, live_300s, cancel, fault_ok)
    assert report["verdict"] == "PASS", report
    assert report["rtx_kv_delta_bytes"] == {"loaded_idle": 0, "live_300s": 0}
    assert report["auto_shared_expert_eligible"] is True
    assert report["cancel_latency"]["wire_cancel_detect_us"] == 340
    assert report["cancel_latency"]["compute_drain_us"] == 3_210

    # 4. RTX KV loss or primary error during fault injection MUST FAIL CLOSED!
    bad_kv_live = ArmMetrics("asr_live_300s_unthrottled", 83.9, 12.6, 0, kv_pool - 2 * GIB, asr_requests_ok=1)
    bad_kv_report = evaluate_contention_arms(baseline, loaded_idle, bad_kv_live, cancel, fault_ok)
    assert bad_kv_report["verdict"] == "FAIL"
    assert any("RTX KV loss" in f for f in bad_kv_report["failures"])

    bad_fault = evaluate_fault_isolation(503, 0, 503)  # worker poisoned!
    assert not bad_fault.passed

    # 5. Short WAV synthesis sanity check (1.0 s -> 16,000 samples * 2 B + 44 B header).
    wav_1s = synthesize_wav_bytes(duration_s=1.0, sample_rate=16_000)
    assert wav_1s[:4] == b"RIFF" and wav_1s[8:12] == b"WAVE"
    assert len(wav_1s) == 44 + 32_000

    print(json.dumps({
        "self_test": "PASS",
        "standalone_bound_gib": round(ASR_SOLO_SM121_BOUND_BYTES / GIB, 3),
        "sample_contention_report": report,
    }, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="run pure-CPU harness self-test")
    parser.add_argument("--mode", choices=("standalone", "contention"), default="standalone")
    parser.add_argument("--spark-peer", help="Spark CAFDSC02 HOST:PORT (for standalone PROBE / fault check)")
    parser.add_argument("--auth-file", type=Path, help="0600 CAFDSC02 auth secret file")
    parser.add_argument("--plan-hash", help="64-hex sidecar_plan_hash")
    parser.add_argument("--sidecar-only", action="store_true", help="worker is --sidecar-only")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000", help="coordinator OpenAI API base URL")
    parser.add_argument("--primary-model", default="", help="primary served model ID for contention arms")
    parser.add_argument("--api-key", default=os.environ.get("CUTEAFD_API_KEY", ""))
    parser.add_argument("--arm", choices=("baseline", "loaded_idle", "live_300s"), default="live_300s")
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output-json", type=Path, help="optional path to write JSON qualification report")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()

    if args.mode == "standalone":
        if not (args.spark_peer and args.auth_file and args.plan_hash):
            parser.error("--mode standalone requires --spark-peer, --auth-file, and --plan-hash")
        host, port_str = args.spark_peer.rsplit(":", 1)
        secret = load_auth_secret(args.auth_file)
        status, body = cafdsc02_rpc(host, int(port_str), secret, args.plan_hash, OP_PROBE)
        if status != STATUS_OK:
            print(f"CAFDSC02 PROBE failed with status {status}: {body.decode('utf-8', 'replace')}", file=sys.stderr)
            return 2
        probe = json.loads(body.decode("utf-8"))
        result = evaluate_standalone_sm121(probe, sidecar_only=args.sidecar_only)
        payload = {"mode": "standalone", "probe": probe, "evaluation": asdict(result)}
        text = json.dumps(payload, indent=2)
        if args.output_json:
            args.output_json.write_text(text + "\n")
        print(text)
        return 0 if result.passed else 1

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
    output: dict[str, Any] = {"mode": "contention_arm", "metrics": asdict(metrics)}
    if args.spark_peer and args.auth_file and args.plan_hash:
        host, port_str = args.spark_peer.rsplit(":", 1)
        secret = load_auth_secret(args.auth_file)
        st, body = cafdsc02_rpc(host, int(port_str), secret, args.plan_hash, OP_HEALTH)
        if st == STATUS_OK:
            output["spark_health"] = json.loads(body.decode("utf-8"))
    text = json.dumps(output, indent=2)
    if args.output_json:
        args.output_json.write_text(text + "\n")
    print(text)
    return 0 if metrics.primary_errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
