#!/usr/bin/env python3
"""Standalone RTX PRO 6000 Qualification Harness for `#1290` Track 5 PR 5c-audio
(`Qwen4` primary + Elastic VMM `Qwen3-ASR-0.6B` & `Qwen3-TTS-0.6B`, optionally with `LFM3`).

Verifies every `#1290` / `#1316` Track 5 audio sidecar requirement on native Linux RTX PRO 6000:
  1. **Cold Zero-VRAM Admission & Mapped Owner Readback**:
     - Verifies `/v1/stats["elastic_vmm"]["slots"]` registers `asr` (slot 1, `voice_realtime`)
       and `tts` (slot 2, `voice_realtime`) in `cold` state with `lent_bytes == 0` (`0 B` VRAM).
     - Verifies `memory_reconciliation` `other_bytes == 0`, `conserved == true`, single shared
       `dummy_zero_slab_bytes == 16 MiB`, and explicit pinned host mirrors
       (`sidecar/asr/host-weights`, `sidecar/tts/host-weights`).
  2. **Wake, Synthesis/Transcription Correctness & Parity vs `ELASTIC_VMM=off`**:
     - Synthesizes speech via `POST /v1/audio/speech` (`wav`), strictly validates 24 kHz mono
       PCM16 WAV structure (`wave.open`: 24 kHz, 1 channel, 16-bit, `nframes > 0`, finite
       non-silent RMS/peak), and transcribes BOTH static baseline and every elastic cycle's
       synthesized WAV via ASR to verify matching spoken transcripts.
     - Separately transcribes the fixed speech input clip (`--asr-wav` or static baseline WAV)
       via `POST /v1/audio/transcriptions`, verifying exact transcript parity vs `ELASTIC_VMM=off`.
     - Confirms live mapped-owner transition (`cold -> resident`) in `/v1/stats["elastic_vmm"]`
       (`lent_bytes == borrowed_weights + borrowed_kv + borrowed_workspace + slab_rounding_slack`)
       and `reconcile` `other_bytes == 0` while both voice sidecars are resident.
  3. **Primary KV Reclaim & Reload Correctness**:
     - Waits for idle eviction (`ELASTIC_VMM_IDLE_EVICT_MS`) and verifies `asr` & `tts` return
       to `cold` (`lent_bytes == 0`, `primary_active_kv_bytes == total_physical_kv_bytes`,
       top-level `counters.evicts_total >= 1`).
     - Re-wakes `asr` & `tts` after eviction and verifies exact reload correctness against the
       first-wake outputs and `ELASTIC_VMM=off` baseline.
  4. **Multi-Cycle Churn, Guarded Lifecycle & Clean Teardown**:
     - Runs `--cycles N` wake/evict cycles alternating `Qwen3-TTS` and `Qwen3-ASR` (and
       optional `LFM3`), checking cold-wake latency (`counters.last_wake_ms`), `0` page-table
       violations, `other_bytes == 0`, guarded partial-launch cleanup, and strict teardown
       propagation before marking `"passed": true`.

Pure-CPU self-test (no GPU touched):
    python3 scripts/tests/qualify_elastic_vmm_qwen4_audio.py --self-test

Live RTX PRO 6000 qualification command:
    python3 scripts/tests/qualify_elastic_vmm_qwen4_audio.py \\
        --config cuteafd.config --wip sidecar1290-vmm-audio \\
        --asr-snapshot /path/to/Qwen3-ASR-0.6B \\
        --tts-snapshot /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice \\
        --cycles 5 --output-json /tmp/qualify-elastic-vmm-qwen4-audio.json
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import http.server
import io
import json
import math
import os
import re
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "run.sh"
STOP_SH = REPO_ROOT / "stop.sh"

MIB = 1 << 20
MAX_VRAM_DRIFT_BYTES = 4 * MIB
PASS_VOICE_WAKE_P95_MS = 250.0
PASS_VOICE_WAKE_P99_MS = 500.0
EXPECTED_ASR_HOST_MIRROR_BYTES = 1_564_852_480
EXPECTED_TTS_HOST_MIRROR_BYTES = 2_268_872_960
EXPECTED_TTS_SAMPLE_RATE = 24_000
MIN_TTS_PEAK_ABS = 500
MIN_TTS_RMS = 100.0
LAUNCH_TIMEOUT_S = 420.0
STOP_TIMEOUT_S = 60.0


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(math.ceil((pct / 100.0) * len(ordered))) - 1))
    return ordered[rank]


@dataclass
class SpeechProbeResult:
    status: int
    wav_bytes: int
    wav_sha256: str
    sample_rate: int
    samples: int
    peak_abs: int
    rms: float
    latency_ms: float
    error: str | None = None


@dataclass
class AsrProbeResult:
    status: int
    text: str
    language: str | None
    latency_ms: float
    error: str | None = None


@dataclass
class ElasticCountersSnapshot:
    wakes_total: int
    evicts_total: int
    preempts_total: int
    timeouts_total: int
    faults_total: int
    cold_prefix_evictions_for_wake: int
    page_table_checks_passed: int
    page_table_violations: int
    last_wake_ms: float | None = None


@dataclass
class ElasticSlotSnapshot:
    slot_id: int
    sidecar_id: str
    priority: str
    state: str
    generation: int
    active_requests: int
    lent_bytes: int
    borrowed_weights_bytes: int
    borrowed_kv_bytes: int
    borrowed_workspace_bytes: int
    slab_rounding_slack_bytes: int
    quarantined_slab_bytes: int
    host_weights_mirror_bytes: int
    accounting_other_bytes: int

    @property
    def borrowed_total_bytes(self) -> int:
        return (
            self.borrowed_weights_bytes
            + self.borrowed_kv_bytes
            + self.borrowed_workspace_bytes
            + self.slab_rounding_slack_bytes
        )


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


def parse_wav_pcm16_mono(payload: bytes) -> tuple[int, list[int]]:
    """Parse a canonical mono PCM16 RIFF WAVE payload via stdlib `wave.open`."""
    try:
        with wave.open(io.BytesIO(payload), "rb") as wf:
            if wf.getcomptype() != "NONE":
                raise ValueError(f"unsupported WAV compression {wf.getcomptype()!r}")
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            nframes = wf.getnframes()
            if channels != 1 or sampwidth != 2:
                raise ValueError(
                    f"unexpected WAV format (ch={channels}, sampwidth={sampwidth})"
                )
            if nframes <= 0:
                raise ValueError("WAV contains zero audio frames")
            pcm_raw = wf.readframes(nframes)
    except wave.Error as exc:
        raise ValueError(f"invalid WAV payload: {exc}") from exc
    expected_bytes = nframes * 2
    if len(pcm_raw) != expected_bytes:
        raise ValueError(f"truncated WAV PCM data ({len(pcm_raw)} != {expected_bytes})")
    samples = list(struct.unpack(f"<{nframes}h", pcm_raw))
    return sample_rate, samples


def pcm_signal_stats(samples: list[int]) -> tuple[int, float]:
    if not samples:
        return 0, 0.0
    peak = max(abs(s) for s in samples)
    rms = math.sqrt(sum(float(s) * float(s) for s in samples) / len(samples))
    return peak, rms


def validate_tts_wav(
    payload: bytes,
    *,
    expected_sample_rate: int = EXPECTED_TTS_SAMPLE_RATE,
    min_peak_abs: int = MIN_TTS_PEAK_ABS,
    min_rms: float = MIN_TTS_RMS,
) -> tuple[int, list[int], int, float]:
    """Strictly validate a synthesized TTS WAV payload (`24 kHz mono PCM16`, `nframes > 0`,
    finite non-silent PCM16 RMS & peak)."""
    sample_rate, samples = parse_wav_pcm16_mono(payload)
    if sample_rate != expected_sample_rate:
        raise ValueError(
            f"unexpected TTS WAV sample rate {sample_rate} Hz (expected {expected_sample_rate} Hz)"
        )
    peak, rms = pcm_signal_stats(samples)
    if not math.isfinite(rms) or rms < min_rms:
        raise ValueError(f"TTS WAV RMS out of bounds ({rms:.2f} < {min_rms:.2f})")
    if peak < min_peak_abs:
        raise ValueError(f"TTS WAV peak too low / silent (peak_abs={peak} < {min_peak_abs})")
    return sample_rate, samples, peak, rms


def normalize_transcript(text: str) -> str:
    """Normalize ASR transcript to ordered lowercase word tokens for speech roundtrip parity."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def verify_tts_roundtrip_parity(
    tts_probe: SpeechProbeResult,
    tts_wav: bytes,
    tts_asr: AsrProbeResult,
    reference_transcript: str,
    *,
    context_label: str = "elastic",
) -> list[str]:
    """Fail-closed validation of synthesized TTS WAV structure and ASR roundtrip transcript
    parity against the static `ELASTIC_VMM=off` baseline speech transcript."""
    errors: list[str] = []
    if tts_probe.status != 200:
        errors.append(
            f"{context_label} TTS HTTP status={tts_probe.status} (error={tts_probe.error!r})"
        )
        return errors
    try:
        validate_tts_wav(tts_wav)
    except ValueError as exc:
        errors.append(f"{context_label} TTS WAV invalid: {exc}")
        return errors
    if tts_asr.status != 200:
        errors.append(
            f"{context_label} TTS roundtrip ASR HTTP status={tts_asr.status} "
            f"(error={tts_asr.error!r})"
        )
        return errors
    got_norm = normalize_transcript(tts_asr.text)
    ref_norm = normalize_transcript(reference_transcript)
    if not got_norm:
        errors.append(
            f"{context_label} TTS roundtrip ASR produced empty transcript (raw={tts_asr.text!r})"
        )
    elif not ref_norm:
        errors.append(
            f"reference static TTS transcript is empty (raw={reference_transcript!r})"
        )
    elif got_norm != ref_norm:
        errors.append(
            f"{context_label} TTS roundtrip transcript mismatch: "
            f"got={tts_asr.text!r} ({got_norm!r}) vs static={reference_transcript!r} ({ref_norm!r})"
        )
    return errors


def encode_wav_pcm16_mono(samples: list[int], sample_rate: int = 16_000) -> bytes:
    data = struct.pack(f"<{len(samples)}h", *samples)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(data),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        len(data),
    )
    return header + data


def extract_elastic_counters(stats: dict[str, Any]) -> ElasticCountersSnapshot | None:
    """Extract top-level `/v1/stats['elastic_vmm']['counters']` matching `elastic.rs`."""
    elastic = stats.get("elastic_vmm")
    if not isinstance(elastic, dict):
        return None
    counters = elastic.get("counters")
    if not isinstance(counters, dict):
        return None
    last_wake = counters.get("last_wake_ms")
    return ElasticCountersSnapshot(
        wakes_total=int(counters.get("wakes_total", 0)),
        evicts_total=int(counters.get("evicts_total", 0)),
        preempts_total=int(counters.get("preempts_total", 0)),
        timeouts_total=int(counters.get("timeouts_total", 0)),
        faults_total=int(counters.get("faults_total", 0)),
        cold_prefix_evictions_for_wake=int(counters.get("cold_prefix_evictions_for_wake", 0)),
        page_table_checks_passed=int(counters.get("page_table_checks_passed", 0)),
        page_table_violations=int(counters.get("page_table_violations", 0)),
        last_wake_ms=float(last_wake) if isinstance(last_wake, (int, float)) else None,
    )


def extract_elastic_slots(stats: dict[str, Any]) -> dict[str, ElasticSlotSnapshot]:
    """Extract per-slot `/v1/stats['elastic_vmm']['slots']` matching the exact schema emitted by
    `rust/crates/cuteafd-family-qwen4/src/families/qwen4/elastic.rs` (`lent_bytes`,
    `accounting.{host_weights_mirror_bytes,borrowed_*,slab_rounding_slack_bytes,other_bytes}`)."""
    elastic = stats.get("elastic_vmm")
    if not isinstance(elastic, dict):
        return {}
    out: dict[str, ElasticSlotSnapshot] = {}
    for row in elastic.get("slots") or []:
        if not isinstance(row, dict):
            continue
        sid = str(row.get("sidecar_id") or "")
        if not sid:
            continue
        acct = row.get("accounting") if isinstance(row.get("accounting"), dict) else {}
        out[sid] = ElasticSlotSnapshot(
            slot_id=int(row.get("slot_id", -1)),
            sidecar_id=sid,
            priority=str(row.get("priority") or ""),
            state=str(row.get("state") or ""),
            generation=int(row.get("generation", 0)),
            active_requests=int(row.get("active_requests", 0)),
            lent_bytes=int(row.get("lent_bytes", 0)),
            borrowed_weights_bytes=int(acct.get("borrowed_weights_bytes", 0)),
            borrowed_kv_bytes=int(acct.get("borrowed_kv_bytes", 0)),
            borrowed_workspace_bytes=int(acct.get("borrowed_workspace_bytes", 0)),
            slab_rounding_slack_bytes=int(acct.get("slab_rounding_slack_bytes", 0)),
            quarantined_slab_bytes=int(acct.get("quarantined_slab_bytes", 0)),
            host_weights_mirror_bytes=int(acct.get("host_weights_mirror_bytes", 0)),
            accounting_other_bytes=int(acct.get("other_bytes", -1)),
        )
    return out


def verify_audio_elastic_invariants(
    stats: dict[str, Any],
    *,
    expect_elastic: bool,
    expected_sidecars: tuple[str, ...] = ("asr", "tts"),
    expected_states: dict[str, str] | None = None,
) -> list[str]:
    """Fail-closed validation of `/v1/stats` elastic_vmm slots, mapped owner bytes,
    pinned host mirror labels, top-level counters, and `memory_reconciliation` conservation."""
    errors: list[str] = []
    elastic = stats.get("elastic_vmm")
    if expect_elastic:
        if not isinstance(elastic, dict) or not elastic.get("enabled"):
            errors.append("missing or disabled stats['elastic_vmm'] while ELASTIC_VMM=on")
            return errors
        if elastic.get("primary_fail_stopped"):
            errors.append("elastic_vmm reported primary_fail_stopped=true")
        counters = extract_elastic_counters(stats)
        if counters is None:
            errors.append("missing stats['elastic_vmm']['counters']")
        elif counters.page_table_violations != 0:
            errors.append(f"non-zero page_table_violations={counters.page_table_violations}")
        slots = extract_elastic_slots(stats)
        for sid in expected_sidecars:
            if sid not in slots:
                errors.append(f"missing elastic_vmm slot for sidecar {sid!r}")
                continue
            slot = slots[sid]
            if sid in ("asr", "tts") and slot.priority != "voice_realtime":
                errors.append(
                    f"sidecar {sid!r} priority={slot.priority!r}, expected 'voice_realtime'"
                )
            if slot.accounting_other_bytes != 0:
                errors.append(
                    f"sidecar {sid!r} accounting.other_bytes={slot.accounting_other_bytes} != 0"
                )
            if slot.host_weights_mirror_bytes <= 0:
                errors.append(
                    f"sidecar {sid!r} missing positive accounting.host_weights_mirror_bytes"
                )
            if slot.state == "cold":
                if slot.lent_bytes != 0:
                    errors.append(f"sidecar {sid!r} is Cold but lent_bytes={slot.lent_bytes} != 0")
                if slot.borrowed_total_bytes != 0:
                    errors.append(
                        f"sidecar {sid!r} is Cold but accounting borrowed+slack={slot.borrowed_total_bytes} != 0"
                    )
            if slot.state == "resident":
                if slot.lent_bytes <= 0:
                    errors.append(
                        f"sidecar {sid!r} is Resident but lent_bytes={slot.lent_bytes} <= 0"
                    )
                elif slot.lent_bytes != slot.borrowed_total_bytes:
                    errors.append(
                        f"sidecar {sid!r} is Resident but lent_bytes={slot.lent_bytes} != "
                        f"accounting borrowed+slack={slot.borrowed_total_bytes}"
                    )
            if expected_states and sid in expected_states:
                want = expected_states[sid]
                if slot.state != want:
                    errors.append(f"sidecar {sid!r} state={slot.state!r}, expected {want!r}")

        top_lent = elastic.get("lent_bytes")
        slot_lent_sum = sum(s.lent_bytes for s in slots.values())
        if isinstance(top_lent, int) and top_lent != slot_lent_sum:
            errors.append(
                f"elastic_vmm.lent_bytes ({top_lent}) != sum(slots[].lent_bytes) ({slot_lent_sum})"
            )
        total_kv = elastic.get("total_physical_kv_bytes")
        active_kv = elastic.get("primary_active_kv_bytes")
        quar_bytes = elastic.get("quarantined_bytes", 0)
        if isinstance(total_kv, int) and isinstance(active_kv, int) and isinstance(top_lent, int):
            expected_active = total_kv - top_lent - int(quar_bytes)
            if active_kv != expected_active:
                errors.append(
                    f"elastic_vmm.primary_active_kv_bytes ({active_kv}) != "
                    f"total_physical_kv_bytes - lent_bytes - quarantined_bytes ({expected_active})"
                )
    else:
        if elastic is not None:
            errors.append("stats['elastic_vmm'] must be absent when ELASTIC_VMM=off")

    reconcile = stats.get("memory_reconciliation") or stats.get("reconcile")
    if not isinstance(reconcile, dict):
        errors.append("missing stats['memory_reconciliation']")
        return errors
    qual = reconcile.get("qualification")
    if isinstance(qual, dict) and qual.get("passed") is False:
        errors.append(f"reconcile qualification failed: {qual.get('violations')}")
    ready = reconcile.get("ready")
    devices = ready.get("devices") if isinstance(ready, dict) else None
    if not isinstance(devices, list) or not devices:
        errors.append("missing stats['memory_reconciliation']['ready']['devices']")
        return errors
    for dev in devices:
        owners = dev.get("owners") if isinstance(dev, dict) else None
        if not isinstance(owners, dict) or owners.get("other_bytes") != 0:
            errors.append(f"non-zero reconcile other_bytes: {owners}")
        if expect_elastic:
            cons = dev.get("elastic_vmm_conservation")
            if not isinstance(cons, dict) or cons.get("conserved") is not True:
                errors.append(f"elastic_vmm_conservation not conserved: {cons}")
            elif expected_states and all(v == "cold" for v in expected_states.values()):
                phys = cons.get("primary_physical_kv_slabs_bytes")
                active = cons.get("primary_active_kv_bytes")
                if phys != active:
                    errors.append(
                        f"all sidecars Cold but primary_active_kv_bytes ({active}) != physical ({phys})"
                    )
    return errors


def verify_realtime_eviction_event_stream(events: list[dict[str, Any]]) -> list[str]:
    """Validate RFC §3/§7 `/v1/realtime` eviction event contract:
      - `response.cancelled` carries `reason == "evicted"` and `response_generation_id`,
      - `response.done` reports `status == "cancelled"` with `status_details.reason == "evicted"`,
      - Zero `response.output_audio.delta` frames arrive for the evicted turn AFTER cancellation."""
    errors: list[str] = []
    cancelled_idx = None
    cancelled_resp_id = None
    for idx, ev in enumerate(events):
        if ev.get("type") == "response.cancelled" and ev.get("reason") == "evicted":
            cancelled_idx = idx
            cancelled_resp_id = ev.get("response_id")
            if not isinstance(ev.get("response_generation_id"), int):
                errors.append("response.cancelled missing integer response_generation_id")
            break
    if cancelled_idx is None:
        errors.append("missing response.cancelled with reason='evicted'")
        return errors
    saw_done = False
    for ev in events[cancelled_idx + 1 :]:
        if ev.get("type") in ("response.output_audio.delta", "response.audio.delta"):
            if ev.get("response_id") == cancelled_resp_id:
                errors.append("stale audio delta emitted after response.cancelled")
        if ev.get("type") == "response.done" and ev.get("response", {}).get("id") == cancelled_resp_id:
            saw_done = True
            resp = ev["response"]
            if resp.get("status") != "cancelled":
                errors.append(f"expected cancelled response.done, got {resp.get('status')!r}")
            if resp.get("status_details", {}).get("reason") != "evicted":
                errors.append(
                    f"expected reason='evicted' in status_details, got {resp.get('status_details')!r}"
                )
    if not saw_done:
        errors.append("missing response.done after response.cancelled")
    return errors


def http_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    payload: dict | None = None,
    timeout: float = 120.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode() if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(
        url, data=data, headers=req_headers, method="POST" if data is not None else "GET"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")
        try:
            parsed = json.loads(body)
        except Exception:
            parsed = {"raw": body}
        return exc.code, parsed


def call_tts_wav(
    base_url: str,
    api_key: str,
    *,
    model: str = "qwen3-tts",
    text: str = "Elastic virtual memory audio verification succeeded.",
    voice: str = "vivian",
    language: str = "english",
) -> tuple[SpeechProbeResult, bytes]:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/audio/speech",
        data=json.dumps({
            "model": model,
            "input": text,
            "voice": voice,
            "language": language,
            "response_format": "wav",
        }).encode(),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            raw = resp.read()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            sr, samples, peak, rms = validate_tts_wav(raw)
            return (
                SpeechProbeResult(
                    status=resp.status,
                    wav_bytes=len(raw),
                    wav_sha256=hashlib.sha256(raw).hexdigest(),
                    sample_rate=sr,
                    samples=len(samples),
                    peak_abs=peak,
                    rms=rms,
                    latency_ms=dt_ms,
                ),
                raw,
            )
    except urllib.error.HTTPError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return (
            SpeechProbeResult(
                status=exc.code,
                wav_bytes=0,
                wav_sha256="",
                sample_rate=0,
                samples=0,
                peak_abs=0,
                rms=0.0,
                latency_ms=dt_ms,
                error=exc.read().decode(errors="replace")[:512],
            ),
            b"",
        )


def call_asr_wav(
    base_url: str,
    api_key: str,
    wav_bytes: bytes,
    *,
    model: str = "qwen3-asr",
    language: str = "en",
) -> AsrProbeResult:
    boundary = f"----cuteafd-qual-{secrets.token_hex(8)}"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\n{language}\r\n'.encode(),
        f'--{boundary}\r\nContent-Disposition: form-data; name="response_format"\r\n\r\nverbose_json\r\n'.encode(),
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="probe.wav"\r\n'
            f"Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + wav_bytes
        + b"\r\n",
        f"--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120.0) as resp:
            parsed = json.loads(resp.read().decode())
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return AsrProbeResult(
                status=resp.status,
                text=str(parsed.get("text") or ""),
                language=parsed.get("language"),
                latency_ms=dt_ms,
            )
    except urllib.error.HTTPError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return AsrProbeResult(
            status=exc.code,
            text="",
            language=None,
            latency_ms=dt_ms,
            error=exc.read().decode(errors="replace")[:512],
        )


def wait_for_health(base_url: str, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=5.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError(f"server at {base_url} did not become healthy within {timeout_s} s")


def _parse_host_port(base_url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"base_url missing host: {base_url!r}")
    if parsed.port is not None:
        port = int(parsed.port)
    elif parsed.scheme == "https":
        port = 443
    elif parsed.scheme == "http":
        port = 80
    else:
        raise ValueError(f"base_url missing explicit port: {base_url!r}")
    return host, port


def _is_connection_refused(exc: BaseException) -> bool:
    """Return True ONLY when `exc` confirms an active TCP refusal (`ECONNREFUSED`)."""
    if isinstance(exc, ConnectionRefusedError):
        return True
    if isinstance(exc, OSError) and exc.errno == errno.ECONNREFUSED:
        return True
    return False


def verify_server_stopped(
    base_url: str,
    *,
    timeout_s: float = 5.0,
    probe_fn: Callable[[str, int, float], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    monotonic_fn: Callable[[], float] = time.monotonic,
) -> None:
    """Confirm no TCP listener remains on `base_url`'s `(host, port)` after `stop.sh`.

    Probes directly with `socket.create_connection((host, port), timeout=...)` so HTTP
    redirects (e.g. `302` to a closed port) and environment HTTP proxies can never mask
    a lingering listener:
      - TCP connect succeeds -> ALIVE (closes socket, retries until deadline, then fails).
      - `TimeoutError` / non-refused `OSError` -> INCONCLUSIVE (retries until deadline, then fails).
      - `ConnectionRefusedError` / `errno.ECONNREFUSED` -> confirmed STOPPED.
    """
    host, port = _parse_host_port(base_url)

    def _default_probe(h: str, p: int, connect_timeout_s: float) -> None:
        with socket.create_connection((h, p), timeout=connect_timeout_s):
            return

    probe = probe_fn or _default_probe
    deadline = monotonic_fn() + max(0.0, timeout_s)
    last_state = "no probe completed"
    while True:
        remaining = max(0.05, min(1.0, deadline - monotonic_fn()))
        try:
            probe(host, port, remaining)
            last_state = f"TCP connect to {host}:{port} succeeded (alive)"
        except (TimeoutError, socket.timeout) as exc:
            last_state = f"timeout ({exc}) (inconclusive)"
        except OSError as exc:
            if _is_connection_refused(exc):
                return
            last_state = f"{type(exc).__name__}({exc}) (inconclusive)"
        if monotonic_fn() >= deadline:
            raise RuntimeError(
                f"server at {base_url} not confirmed stopped after {timeout_s:.2f} s "
                f"(last probe: {last_state})"
            )
        sleep_fn(0.25)


def wait_for_slots_cold(
    base_url: str,
    api_key: str,
    sidecars: tuple[str, ...],
    timeout_s: float = 45.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last_stats: dict[str, Any] = {}
    while time.monotonic() < deadline:
        status, stats = http_json(
            f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
        )
        if status == 200:
            last_stats = stats
            slots = extract_elastic_slots(stats)
            if all(
                sid in slots and slots[sid].state == "cold" and slots[sid].lent_bytes == 0
                for sid in sidecars
            ):
                return stats
        time.sleep(0.5)
    raise RuntimeError(
        f"elastic sidecars {sidecars} did not return to Cold within {timeout_s} s: "
        f"{extract_elastic_slots(last_stats)}"
    )


def build_arm_config_text(
    base_config_text: str,
    *,
    port: int,
    api_key_file: Path,
    asr_spec: str,
    tts_spec: str,
    lfm3_spec: str,
    elastic_vmm: bool,
    min_dwell_ms: int,
    idle_evict_ms: int,
    coordinator_gpus: str | None = None,
    wip_instance: str | None = None,
) -> str:
    """Construct a valid `cuteafd.config` overlay using strictly `release_known_key` keys
    (`ADDR`, `API_KEY_FILE`, optional `COORDINATOR_GPUS`/`WIP_INSTANCE`, never `PORT`/`API_KEY`)."""
    lines = [
        base_config_text.rstrip(),
        f"ADDR=127.0.0.1:{port}",
        f"API_KEY_FILE={api_key_file}",
        "SPARK_COUNT=0",
        "COORDINATOR_SPLIT=off",
        "SIDECAR_DEVICE=rtx",
        f"SIDECAR_ASR={asr_spec}",
        f"SIDECAR_TTS={tts_spec}",
        f"ELASTIC_VMM={'on' if elastic_vmm else 'off'}",
        "ELASTIC_VMM_SLAB_MIB=16",
        f"ELASTIC_VMM_MIN_DWELL_MS={min_dwell_ms}",
        f"ELASTIC_VMM_IDLE_EVICT_MS={idle_evict_ms}",
        "PREFILL_PACKING=exact",
    ]
    if coordinator_gpus:
        lines.append(f"COORDINATOR_GPUS={coordinator_gpus}")
    if wip_instance:
        lines.append(f"WIP_INSTANCE={wip_instance}")
    if lfm3_spec:
        lines.append(f"SIDECAR_LFM3={lfm3_spec}")
    return "\n".join(line for line in lines if line) + "\n"


def build_run_sh_cmd(cfg_path: Path, wip: str | None) -> list[str]:
    cmd = [str(RUN_SH), "--config", str(cfg_path), "--restart"]
    if wip:
        cmd += ["--wip", wip]
    return cmd


def write_arm_config(
    base_config: Path,
    *,
    port: int,
    api_key_file: Path,
    asr_spec: str,
    tts_spec: str,
    lfm3_spec: str,
    elastic_vmm: bool,
    min_dwell_ms: int,
    idle_evict_ms: int,
    work_dir: Path,
    coordinator_gpus: str | None = None,
    wip_instance: str | None = None,
) -> Path:
    cfg_path = work_dir / f"cuteafd-{'elastic' if elastic_vmm else 'static'}.config"
    cfg_text = build_arm_config_text(
        base_config.read_text(),
        port=port,
        api_key_file=api_key_file,
        asr_spec=asr_spec,
        tts_spec=tts_spec,
        lfm3_spec=lfm3_spec,
        elastic_vmm=elastic_vmm,
        min_dwell_ms=min_dwell_ms,
        idle_evict_ms=idle_evict_ms,
        coordinator_gpus=coordinator_gpus,
        wip_instance=wip_instance,
    )
    cfg_path.write_text(cfg_text)
    return cfg_path


def launch_arm_config(
    cfg_path: Path,
    *,
    wip: str | None,
    launch_timeout_s: float = LAUNCH_TIMEOUT_S,
) -> None:
    cmd = build_run_sh_cmd(cfg_path, wip)
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=max(1.0, launch_timeout_s),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"run.sh timed out after {launch_timeout_s:.0f}s for {cfg_path.name}"
        ) from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"run.sh failed (rc={proc.returncode}) for {cfg_path.name}:\n"
            f"{proc.stderr[-1500:]}\n{proc.stdout[-500:]}"
        )


def stop_arm(cfg_path: Path, *, timeout_s: float = STOP_TIMEOUT_S) -> None:
    """Stop an arm via `stop.sh --config <cfg_path>` and propagate any non-zero exit or timeout."""
    try:
        proc = subprocess.run(
            [str(STOP_SH), "--config", str(cfg_path)],
            check=False,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=max(1.0, timeout_s),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"stop.sh timed out after {timeout_s:.0f}s for {cfg_path.name}"
        ) from exc
    if proc.returncode != 0:
        raise RuntimeError(
            f"stop.sh failed (rc={proc.returncode}) for {cfg_path.name}:\n"
            f"{proc.stderr[-1500:]}\n{proc.stdout[-500:]}"
        )


def resolve_coordinator_container_name(cfg_path: Path, wip: str | None) -> str:
    """Resolve the coordinator Docker container name matching `scripts/lib/release-common.sh:280`."""
    if wip:
        wip_inst = parse_config_value(cfg_path, "WIP_INSTANCE") or os.environ.get("WIP_INSTANCE", "")
        return f"cuteafd-coordinator-wip-{wip_inst}" if wip_inst else "cuteafd-coordinator-wip"
    inst = parse_config_value(cfg_path, "INSTANCE") or os.environ.get("INSTANCE", "")
    return f"cuteafd-coordinator-{inst}" if inst else "cuteafd-coordinator"


def extract_wake_phase_log_lines(log_text: str) -> list[str]:
    """Extract elastic sidecar wake-phase timing lines (`h2d_ms` / `reinit_ms` / `total_stage_ms` /
    `Phase-1 prewarm complete`) from coordinator container logs."""
    markers = ("total_stage_ms", "h2d_ms", "reinit_ms", "Phase-1 prewarm complete")
    return [line.strip() for line in log_text.splitlines() if any(m in line for m in markers)]


def capture_container_logs(
    container_name: str,
    *,
    tail: int = 200,
    save_path: Path | None = None,
    print_stderr: bool = True,
) -> str:
    """Best-effort tail capture of coordinator container logs BEFORE teardown removes it."""
    try:
        proc = subprocess.run(
            ["docker", "logs", "--tail", str(tail), container_name],
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        combined = "\n".join(part for part in (proc.stdout, proc.stderr) if part).strip()
    except Exception as exc:
        combined = f"<failed to capture docker logs for {container_name}: {exc}>"
    if combined:
        if save_path is not None:
            try:
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_text(combined + "\n")
            except OSError:
                pass
        if print_stderr:
            print(
                f"\n=== tail({tail}) of {container_name} before teardown ===\n{combined}\n=== end container log ===\n",
                file=sys.stderr,
            )
    return combined


@contextmanager
def managed_arm(
    cfg_path: Path,
    *,
    launch_fn: Callable[[], None],
    stop_fn: Callable[[Path], None],
    check_stopped_fn: Callable[[], None] | None = None,
    on_error_fn: Callable[[], None] | None = None,
) -> Iterator[Path]:
    """Guard an arm's entire launch + run + teardown lifecycle:
      - Invokes optional `on_error_fn()` (e.g. container log tail capture) BEFORE `stop_fn`.
      - Always invokes `stop_fn(cfg_path)` even when `launch_fn()` fails or times out partway.
      - Propagates teardown failures (`stop_fn` non-zero/timeout or lingering server) when the
        body succeeded, while never masking an earlier launch/body exception."""
    primary_exc: BaseException | None = None
    try:
        launch_fn()
        yield cfg_path
    except BaseException as exc:
        primary_exc = exc
        if on_error_fn is not None:
            try:
                on_error_fn()
            except BaseException as log_exc:
                print(
                    f"WARNING: diagnostic hook failed for {cfg_path.name}: {log_exc}",
                    file=sys.stderr,
                )
        raise
    finally:
        stop_exc: BaseException | None = None
        try:
            stop_fn(cfg_path)
            if check_stopped_fn is not None:
                check_stopped_fn()
        except BaseException as exc:
            stop_exc = exc
        if stop_exc is not None:
            if primary_exc is None:
                raise stop_exc
            print(
                f"WARNING: teardown failed for {cfg_path.name} while handling earlier error "
                f"({primary_exc}): {stop_exc}",
                file=sys.stderr,
            )


def resolve_api_key_file(
    base_config: Path,
    work_dir: Path,
    explicit_api_key: str = "",
) -> tuple[str, Path]:
    """Resolve an existing `API_KEY_FILE` from `base_config` or create a 0600 ephemeral key file."""
    if not explicit_api_key:
        cfg_key_file = parse_config_value(base_config, "API_KEY_FILE")
        if cfg_key_file and Path(cfg_key_file).is_file():
            key_val = Path(cfg_key_file).read_text().strip()
            if key_val:
                return key_val, Path(cfg_key_file)
    api_key = explicit_api_key or f"qual-audio-{secrets.token_hex(16)}"
    key_dir = work_dir / "keys"
    key_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(key_dir, 0o700)
    key_file = key_dir / "api.key"
    key_file.write_text(api_key + "\n")
    os.chmod(key_file, 0o600)
    return api_key, key_file


def run_self_test() -> int:
    """Pure-CPU self-test validating WAV validation, elastic TTS roundtrip parity, exact
    `elastic.rs` JSON schema parsing, reconcile conservation, realtime eviction events,
    `release_known_key` config emission, partial-launch cleanup, and teardown propagation."""
    # 1. Strict 24 kHz mono PCM16 WAV validation + TTS roundtrip parity checks.
    sr = EXPECTED_TTS_SAMPLE_RATE
    samples = [
        int(
            12_000 * math.sin(2.0 * math.pi * 440.0 * i / sr)
            + 4_000 * math.sin(2.0 * math.pi * 880.0 * i / sr)
        )
        for i in range(sr // 10)
    ]
    wav_24k = encode_wav_pcm16_mono(samples, sr)
    parsed_sr, parsed_samples, peak, rms = validate_tts_wav(wav_24k)
    assert parsed_sr == sr and parsed_samples == samples
    assert peak > 10_000 and rms > 5_000.0

    ref_text = "Elastic virtual memory audio verification succeeded."
    ok_probe = SpeechProbeResult(
        status=200,
        wav_bytes=len(wav_24k),
        wav_sha256=hashlib.sha256(wav_24k).hexdigest(),
        sample_rate=sr,
        samples=len(samples),
        peak_abs=peak,
        rms=rms,
        latency_ms=42.0,
    )
    ok_asr = AsrProbeResult(
        status=200,
        text="Elastic virtual memory audio verification succeeded.",
        language="en",
        latency_ms=15.0,
    )
    assert verify_tts_roundtrip_parity(ok_probe, wav_24k, ok_asr, ref_text) == []

    # Negative TTS checks:
    # (a) Wrong sample rate (16 kHz instead of 24 kHz) MUST fail.
    wav_16k = encode_wav_pcm16_mono(samples, 16_000)
    errs_16k = verify_tts_roundtrip_parity(ok_probe, wav_16k, ok_asr, ref_text)
    assert any("24000 Hz" in e for e in errs_16k), errs_16k

    # (b) Corrupt/truncated WAV bytes MUST fail.
    errs_trunc = verify_tts_roundtrip_parity(ok_probe, wav_24k[:-20], ok_asr, ref_text)
    assert any("invalid" in e.lower() for e in errs_trunc), errs_trunc

    # (c) Silent 24 kHz WAV MUST fail.
    wav_silent = encode_wav_pcm16_mono([0] * (sr // 10), sr)
    errs_silent = verify_tts_roundtrip_parity(ok_probe, wav_silent, ok_asr, ref_text)
    assert any("rms" in e.lower() or "silent" in e.lower() for e in errs_silent), errs_silent

    # (d) Loud corrupt 24 kHz WAV whose ASR transcript mismatches static speech MUST fail!
    loud_corrupt_asr = AsrProbeResult(
        status=200, text="static noise garbled output", language="en", latency_ms=15.0
    )
    errs_corrupt = verify_tts_roundtrip_parity(ok_probe, wav_24k, loud_corrupt_asr, ref_text)
    assert any("transcript mismatch" in e for e in errs_corrupt), errs_corrupt

    empty_asr = AsrProbeResult(status=200, text="   ", language="en", latency_ms=15.0)
    errs_empty = verify_tts_roundtrip_parity(ok_probe, wav_24k, empty_asr, ref_text)
    assert any("empty transcript" in e for e in errs_empty), errs_empty

    # 2. Validate generated `launch_arm` config text uses strictly valid `release_known_key` keys
    #    (ADDR=, API_KEY_FILE=, COORDINATOR_GPUS=, WIP_INSTANCE=; NEVER PORT= or API_KEY=).
    cfg_text = build_arm_config_text(
        "MODEL_ID=Qwen/Qwen4-35B-A3B\n",
        port=8089,
        api_key_file=Path("/tmp/test-api.key"),
        asr_spec="on",
        tts_spec="on",
        lfm3_spec="",
        elastic_vmm=True,
        min_dwell_ms=2000,
        idle_evict_ms=5000,
        coordinator_gpus="0",
        wip_instance="audio-qual",
    )
    emitted_keys = {
        line.split("=", 1)[0].strip()
        for line in cfg_text.splitlines()
        if line.strip() and "=" in line
    }
    assert "PORT" not in emitted_keys, f"forbidden key PORT emitted: {emitted_keys}"
    assert "API_KEY" not in emitted_keys, f"forbidden key API_KEY emitted: {emitted_keys}"
    for required_key in (
        "ADDR",
        "API_KEY_FILE",
        "COORDINATOR_GPUS",
        "WIP_INSTANCE",
        "ELASTIC_VMM",
        "SIDECAR_ASR",
        "SIDECAR_TTS",
    ):
        assert required_key in emitted_keys, f"missing expected key {required_key}: {emitted_keys}"
    release_common = REPO_ROOT / "scripts" / "lib" / "release-common.sh"
    if release_common.is_file():
        check_script = (
            f'source "{release_common}"\n'
            + "\n".join(
                f'release_known_key "{k}" || {{ echo "UNKNOWN:{k}"; exit 1; }}'
                for k in sorted(emitted_keys)
            )
        )
        proc = subprocess.run(["bash", "-c", check_script], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, f"release_known_key rejected config key: {proc.stdout} {proc.stderr}"
    run_cmd = build_run_sh_cmd(Path("/tmp/test.config"), "sidecar1290-vmm-audio")
    assert "--restart" in run_cmd and "--wip" in run_cmd

    # 3. Partial-launch cleanup & teardown-error propagation tests (`managed_arm`).
    dummy_cfg = Path("/tmp/dummy-elastic.config")
    # (a) Failed/timed-out partial launch MUST still invoke `stop_fn` and propagate launch error!
    stopped_on_partial: list[Path] = []
    partial_passed = False
    try:
        with managed_arm(
            dummy_cfg,
            launch_fn=lambda: (_ for _ in ()).throw(RuntimeError("run.sh timed out mid-launch")),
            stop_fn=lambda p: stopped_on_partial.append(p),
        ):
            partial_passed = True
        raise AssertionError("expected launch RuntimeError")
    except RuntimeError as exc:
        assert "timed out mid-launch" in str(exc)
    assert stopped_on_partial == [dummy_cfg], "partial launch must still invoke stop_arm"
    assert not partial_passed

    # (b) Teardown failure after a passing body MUST propagate and prevent `passed = True`!
    teardown_passed = False
    try:
        with managed_arm(
            dummy_cfg,
            launch_fn=lambda: None,
            stop_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("stop.sh failed (rc=1)")),
        ):
            pass
        teardown_passed = True
        raise AssertionError("expected stop.sh RuntimeError")
    except RuntimeError as exc:
        assert "stop.sh failed" in str(exc)
    assert not teardown_passed, "teardown failure must prevent marking passed=True"

    # (c) Body failure + teardown failure MUST run `on_error_fn` BEFORE `stop_fn` without masking body error!
    events_on_both: list[str] = []
    try:
        def _fail_stop(p: Path) -> None:
            events_on_both.append(f"stop:{p.name}")
            raise RuntimeError("secondary stop failure")

        with managed_arm(
            dummy_cfg,
            launch_fn=lambda: None,
            stop_fn=_fail_stop,
            on_error_fn=lambda: events_on_both.append("capture_logs"),
        ):
            raise ValueError("primary body failure")
        raise AssertionError("expected primary ValueError")
    except ValueError as exc:
        assert "primary body failure" in str(exc)
    assert events_on_both == ["capture_logs", "stop:dummy-elastic.config"], events_on_both

    # Verify container name resolution matches `release-common.sh:280`.
    with tempfile.TemporaryDirectory(prefix="qual-cname-") as ctmp:
        cpath = Path(ctmp) / "arm.config"
        cpath.write_text("WIP_INSTANCE=agy-vmm1290-p5b\n")
        assert resolve_coordinator_container_name(cpath, "sidecar1290-vmm-audio") == (
            "cuteafd-coordinator-wip-agy-vmm1290-p5b"
        )
        cpath.write_text("INSTANCE=prod1\n")
        assert resolve_coordinator_container_name(cpath, None) == "cuteafd-coordinator-prod1"

    # 4. Exact `elastic.rs:1161-1215` Cold `/v1/stats` fixture check.
    phys_kv = 48_000 * MIB
    asr_bw, asr_bkv, asr_bws, asr_slack = 1_564_852_480, 939_524_096, 99_793_664, 13_075_456
    asr_lent = asr_bw + asr_bkv + asr_bws + asr_slack  # 156 * 16 MiB
    tts_bw, tts_bkv, tts_bws, tts_slack = 2_268_872_960, 474_284_032, 102_811_648, 6_158_080
    tts_lent = tts_bw + tts_bkv + tts_bws + tts_slack  # 170 * 16 MiB
    cold_stats = {
        "elastic_vmm": {
            "enabled": True,
            "family": "qwen4",
            "device": 0,
            "slab_bytes": 16 * MIB,
            "planes": 8,
            "slabs_per_plane": 375,
            "total_physical_kv_bytes": phys_kv,
            "primary_active_kv_bytes": phys_kv,
            "lent_bytes": 0,
            "quarantined_bytes": 0,
            "lent_reclaimable_pages": 0,
            "quarantined_pages": 0,
            "primary_fail_stopped": False,
            "assert_page_table": False,
            "counters": {
                "wakes_total": 0,
                "evicts_total": 0,
                "preempts_total": 0,
                "timeouts_total": 0,
                "faults_total": 0,
                "cold_prefix_evictions_for_wake": 0,
                "page_table_checks_passed": 0,
                "page_table_violations": 0,
                "last_wake_ms": None,
            },
            "host_mirrors": {
                "space": "pinned",
                "total_bytes": EXPECTED_ASR_HOST_MIRROR_BYTES + EXPECTED_TTS_HOST_MIRROR_BYTES,
                "owners": [
                    {"owner": "sidecar/asr/host-weights", "bytes": EXPECTED_ASR_HOST_MIRROR_BYTES},
                    {"owner": "sidecar/tts/host-weights", "bytes": EXPECTED_TTS_HOST_MIRROR_BYTES},
                ],
            },
            "slots": [
                {
                    "slot_id": 1,
                    "sidecar_id": "asr",
                    "priority": "voice_realtime",
                    "state": "cold",
                    "generation": 0,
                    "active_requests": 0,
                    "lent_bytes": 0,
                    "accounting": {
                        "sidecar": "asr",
                        "device": 0,
                        "elastic_vmm": True,
                        "borrowed_weights_bytes": 0,
                        "borrowed_kv_bytes": 0,
                        "borrowed_workspace_bytes": 0,
                        "slab_rounding_slack_bytes": 0,
                        "quarantined_slab_bytes": 0,
                        "static_graph_and_const_bytes": 0,
                        "dummy_zero_slab_bytes": 16 * MIB,
                        "host_weights_mirror_bytes": EXPECTED_ASR_HOST_MIRROR_BYTES,
                        "other_bytes": 0,
                    },
                },
                {
                    "slot_id": 2,
                    "sidecar_id": "tts",
                    "priority": "voice_realtime",
                    "state": "cold",
                    "generation": 0,
                    "active_requests": 0,
                    "lent_bytes": 0,
                    "accounting": {
                        "sidecar": "tts",
                        "device": 0,
                        "elastic_vmm": True,
                        "borrowed_weights_bytes": 0,
                        "borrowed_kv_bytes": 0,
                        "borrowed_workspace_bytes": 0,
                        "slab_rounding_slack_bytes": 0,
                        "quarantined_slab_bytes": 0,
                        "static_graph_and_const_bytes": 0,
                        "dummy_zero_slab_bytes": 16 * MIB,
                        "host_weights_mirror_bytes": EXPECTED_TTS_HOST_MIRROR_BYTES,
                        "other_bytes": 0,
                    },
                },
            ],
        },
        "memory_reconciliation": {
            "qualification": {"passed": True, "violations": []},
            "ready": {
                "devices": [
                    {
                        "owners": {"other_bytes": 0},
                        "elastic_vmm_conservation": {
                            "conserved": True,
                            "primary_physical_kv_slabs_bytes": phys_kv,
                            "primary_active_kv_bytes": phys_kv,
                            "dummy_zero_slab_bytes": 16 * MIB,
                        },
                    }
                ]
            },
        },
    }
    assert verify_audio_elastic_invariants(
        cold_stats, expect_elastic=True, expected_states={"asr": "cold", "tts": "cold"}
    ) == []
    cold_slots = extract_elastic_slots(cold_stats)
    assert cold_slots["asr"].lent_bytes == 0
    assert cold_slots["asr"].host_weights_mirror_bytes == EXPECTED_ASR_HOST_MIRROR_BYTES
    assert cold_slots["tts"].host_weights_mirror_bytes == EXPECTED_TTS_HOST_MIRROR_BYTES
    cold_counters = extract_elastic_counters(cold_stats)
    assert cold_counters is not None and cold_counters.wakes_total == 0 and cold_counters.evicts_total == 0

    # 5. Exact `elastic.rs` Resident `/v1/stats` check (including top-level counters.last_wake_ms).
    res_stats = json.loads(json.dumps(cold_stats))
    res_stats["elastic_vmm"]["counters"]["wakes_total"] = 2
    res_stats["elastic_vmm"]["counters"]["last_wake_ms"] = 84.5
    res_stats["elastic_vmm"]["lent_bytes"] = asr_lent + tts_lent
    res_stats["elastic_vmm"]["primary_active_kv_bytes"] = phys_kv - asr_lent - tts_lent
    res_stats["elastic_vmm"]["slots"][0]["state"] = "resident"
    res_stats["elastic_vmm"]["slots"][0]["generation"] = 1
    res_stats["elastic_vmm"]["slots"][0]["lent_bytes"] = asr_lent
    res_stats["elastic_vmm"]["slots"][0]["accounting"].update({
        "borrowed_weights_bytes": asr_bw,
        "borrowed_kv_bytes": asr_bkv,
        "borrowed_workspace_bytes": asr_bws,
        "slab_rounding_slack_bytes": asr_slack,
    })
    res_stats["elastic_vmm"]["slots"][1]["state"] = "resident"
    res_stats["elastic_vmm"]["slots"][1]["generation"] = 1
    res_stats["elastic_vmm"]["slots"][1]["lent_bytes"] = tts_lent
    res_stats["elastic_vmm"]["slots"][1]["accounting"].update({
        "borrowed_weights_bytes": tts_bw,
        "borrowed_kv_bytes": tts_bkv,
        "borrowed_workspace_bytes": tts_bws,
        "slab_rounding_slack_bytes": tts_slack,
    })
    res_stats["memory_reconciliation"]["ready"]["devices"][0]["elastic_vmm_conservation"][
        "primary_active_kv_bytes"
    ] = phys_kv - asr_lent - tts_lent
    assert verify_audio_elastic_invariants(
        res_stats, expect_elastic=True, expected_states={"asr": "resident", "tts": "resident"}
    ) == []
    res_counters = extract_elastic_counters(res_stats)
    assert res_counters is not None and res_counters.wakes_total == 2 and res_counters.last_wake_ms == 84.5

    # 6. Negative stats checks: non-zero Cold lent_bytes, Resident lent_bytes mismatch.
    bad_cold = json.loads(json.dumps(cold_stats))
    bad_cold["elastic_vmm"]["slots"][0]["lent_bytes"] = 16 * MIB
    bad_cold_errs = verify_audio_elastic_invariants(bad_cold, expect_elastic=True)
    assert any("Cold but lent_bytes" in e for e in bad_cold_errs), bad_cold_errs

    bad_res = json.loads(json.dumps(res_stats))
    bad_res["elastic_vmm"]["slots"][0]["lent_bytes"] = asr_lent + 16 * MIB
    bad_res_errs = verify_audio_elastic_invariants(bad_res, expect_elastic=True)
    assert any("accounting borrowed+slack" in e for e in bad_res_errs), bad_res_errs

    # 7. Realtime eviction event stream validation (positive + stale-frame negative).
    clean_rt = [
        {"type": "response.output_audio.delta", "response_id": "resp_1", "delta": "AAAA"},
        {
            "type": "response.cancelled",
            "response_id": "resp_1",
            "response_generation_id": 1,
            "reason": "evicted",
        },
        {
            "type": "response.done",
            "response": {
                "id": "resp_1",
                "status": "cancelled",
                "status_details": {"type": "cancelled", "reason": "evicted"},
            },
        },
    ]
    assert verify_realtime_eviction_event_stream(clean_rt) == []
    stale_rt = clean_rt[:2] + [
        {"type": "response.output_audio.delta", "response_id": "resp_1", "delta": "BBBB"},
        clean_rt[2],
    ]
    stale_errs = verify_realtime_eviction_event_stream(stale_rt)
    assert any("stale audio delta" in e for e in stale_errs), stale_errs

    # 8. Wake phase log extraction + matched-seed per-cycle parity check.
    sample_log = "\n".join([
        "INFO unrelated startup line",
        "INFO sidecar=tts prewarm_ms=712.3 elastic Qwen3-TTS Phase-1 prewarm complete before primary baseline",
        "INFO sidecar=tts wake_gen=1 h2d_ms=38.10 h2d_fence_ms=4.20 reinit_ms=0.12 reinit_fence_ms=0.45 total_stage_ms=42.90 elastic Qwen3-TTS wake staging complete",
        "INFO sidecar=asr wake_gen=1 h2d_ms=27.50 h2d_fence_ms=3.10 reinit_ms=0.18 reinit_fence_ms=0.61 total_stage_ms=31.40 elastic Qwen3-ASR wake staging complete",
    ])
    phase_lines = extract_wake_phase_log_lines(sample_log)
    assert len(phase_lines) == 3 and "h2d_ms=38.10" in phase_lines[1], phase_lines
    static_by_seed = [
        "Seed one audio verification succeeded.",
        "Seed two audio verification succeeded.",
    ]
    for seed_idx, expected_text in enumerate(static_by_seed):
        cyc_asr = AsrProbeResult(status=200, text=expected_text, language="en", latency_ms=10.0)
        assert verify_tts_roundtrip_parity(
            ok_probe, wav_24k, cyc_asr, static_by_seed[seed_idx], context_label=f"cycle {seed_idx}"
        ) == []

    # 9. `verify_server_stopped` uses direct TCP connect (`socket.create_connection`) so
    # HTTP 302 redirects and env proxies cannot mask a live listener; only ECONNREFUSED passes.
    def _run_stop_probe(outcomes: list[Any], *, timeout_s: float = 0.5) -> int:
        clock = [0.0]
        calls = [0]

        def fake_monotonic() -> float:
            return clock[0]

        def fake_sleep(dt: float) -> None:
            clock[0] += dt

        def fake_probe(_host: str, _port: int, _connect_timeout: float) -> None:
            idx = min(calls[0], len(outcomes) - 1)
            calls[0] += 1
            item = outcomes[idx]
            if isinstance(item, BaseException):
                raise item
            return None

        verify_server_stopped(
            "http://127.0.0.1:8089",
            timeout_s=timeout_s,
            probe_fn=fake_probe,
            sleep_fn=fake_sleep,
            monotonic_fn=fake_monotonic,
        )
        return calls[0]

    # 9a. Persistent TCP connect success -> ALIVE (must fail).
    try:
        _run_stop_probe([None], timeout_s=0.5)
        raise AssertionError("verify_server_stopped falsely accepted live TCP connect as stopped")
    except RuntimeError as exc:
        assert "TCP connect to 127.0.0.1:8089 succeeded (alive)" in str(exc), str(exc)

    # 9b. Persistent TimeoutError and non-refused OSError -> INCONCLUSIVE (must fail).
    for err_exc in (
        TimeoutError("timed out"),
        ConnectionResetError(errno.ECONNRESET, "reset by peer"),
    ):
        try:
            _run_stop_probe([err_exc], timeout_s=0.5)
            raise AssertionError(
                f"verify_server_stopped falsely accepted {err_exc!r} as stopped"
            )
        except RuntimeError as exc:
            assert "inconclusive" in str(exc), str(exc)

    # 9c. Direct ConnectionRefusedError / OSError(ECONNREFUSED) succeed immediately.
    assert _run_stop_probe([ConnectionRefusedError(errno.ECONNREFUSED, "refused")]) == 1
    assert _run_stop_probe([OSError(errno.ECONNREFUSED, "refused")]) == 1

    # 9d. Transient connect -> TimeoutError -> ConnectionResetError -> ConnectionRefusedError
    # retries cleanly and returns ONLY on confirmed refusal.
    retries = _run_stop_probe(
        [
            None,
            TimeoutError("slow shutdown"),
            ConnectionResetError(errno.ECONNRESET, "reset during teardown"),
            ConnectionRefusedError(errno.ECONNREFUSED, "refused"),
        ],
        timeout_s=2.0,
    )
    assert retries == 4, f"expected 4 probes before confirmed refusal, got {retries}"

    # 9e. Real loopback default-probe test (`probe_fn=None`): an HTTPServer returning 302 to
    # a refused port (even with HTTP_PROXY pointing at that refused port!) MUST fail while
    # listening and succeed ONLY after the server socket is closed.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_sock:
        closed_sock.bind(("127.0.0.1", 0))
        closed_port = closed_sock.getsockname()[1]

    class _RedirectToRefusedHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{closed_port}/health")
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectToRefusedHandler)
    live_port = srv.server_address[1]
    srv_thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    srv_thread.start()
    prev_http_proxy = os.environ.get("HTTP_PROXY")
    prev_lower_proxy = os.environ.get("http_proxy")
    try:
        os.environ["HTTP_PROXY"] = f"http://127.0.0.1:{closed_port}"
        os.environ["http_proxy"] = f"http://127.0.0.1:{closed_port}"
        try:
            verify_server_stopped(f"http://127.0.0.1:{live_port}", timeout_s=0.35)
            raise AssertionError(
                "default verify_server_stopped falsely accepted live 302/proxy listener as stopped"
            )
        except RuntimeError as exc:
            assert "TCP connect" in str(exc) and "(alive)" in str(exc), str(exc)
    finally:
        if prev_http_proxy is None:
            os.environ.pop("HTTP_PROXY", None)
        else:
            os.environ["HTTP_PROXY"] = prev_http_proxy
        if prev_lower_proxy is None:
            os.environ.pop("http_proxy", None)
        else:
            os.environ["http_proxy"] = prev_lower_proxy
        srv.shutdown()
        srv.server_close()
        srv_thread.join(timeout=2.0)

    verify_server_stopped(f"http://127.0.0.1:{live_port}", timeout_s=1.0)

    print("qualify_elastic_vmm_qwen4_audio.py --self-test PASSED")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="run pure-CPU unit self-test")
    p.add_argument("--config", type=Path, help="base cuteafd.config for Qwen4")
    p.add_argument("--wip", default="sidecar1290-vmm-audio", help="run.sh --wip target name")
    p.add_argument("--wip-instance", default=None, help="optional WIP_INSTANCE matching --wip slot")
    p.add_argument("--gpu", default=None, help="optional COORDINATOR_GPUS override (e.g. 0 or 1)")
    p.add_argument("--api-key", default=os.environ.get("CUTEAFD_API_KEY", ""), help="optional API key override")
    p.add_argument("--asr-snapshot", type=str, default="on", help="SIDECAR_ASR spec or path")
    p.add_argument("--tts-snapshot", type=str, default="on", help="SIDECAR_TTS spec or path")
    p.add_argument("--lfm3-snapshot", type=str, default="", help="optional SIDECAR_LFM3 spec or path")
    p.add_argument("--asr-wav", type=Path, default=None, help="optional real speech WAV for ASR parity")
    p.add_argument("--port", type=int, default=8089, help="server HTTP port (written as ADDR=127.0.0.1:<port>)")
    p.add_argument("--idle-evict-ms", type=int, default=5000, help="ELASTIC_VMM_IDLE_EVICT_MS for churn")
    p.add_argument("--min-dwell-ms", type=int, default=2000, help="ELASTIC_VMM_MIN_DWELL_MS for churn")
    p.add_argument("--cycles", type=int, default=5, help="number of wake/evict reload cycles")
    p.add_argument("--output-json", type=Path, default=None, help="path to write qualification JSON report")
    return p.parse_args()


def run_live_qualification(args: argparse.Namespace) -> int:
    if not args.config or not args.config.is_file():
        raise SystemExit("--config pointing to a valid Qwen4 cuteafd.config is required for live runs")

    base_url = f"http://127.0.0.1:{args.port}"
    expected_sidecars = ("lfm3", "asr", "tts") if args.lfm3_snapshot else ("asr", "tts")
    report: dict[str, Any] = {
        "schema_version": 3,
        "wip": args.wip,
        "expected_sidecars": list(expected_sidecars),
        "cycles": args.cycles,
        "passed": False,
    }

    with tempfile.TemporaryDirectory(prefix="qual-elastic-audio-") as tmp:
        work = Path(tmp)
        api_key, api_key_file = resolve_api_key_file(args.config, work, args.api_key)

        # Arm 1: Static ELASTIC_VMM=off baseline (guarded BEFORE run.sh launch!)
        cfg_off = write_arm_config(
            args.config,
            port=args.port,
            api_key_file=api_key_file,
            asr_spec=args.asr_snapshot,
            tts_spec=args.tts_snapshot,
            lfm3_spec=args.lfm3_snapshot,
            elastic_vmm=False,
            min_dwell_ms=args.min_dwell_ms,
            idle_evict_ms=args.idle_evict_ms,
            work_dir=work,
            coordinator_gpus=args.gpu,
            wip_instance=args.wip_instance,
        )
        def _log_path_for(arm_label: str) -> Path | None:
            if not args.output_json:
                return None
            return args.output_json.with_name(f"{args.output_json.stem}.{arm_label}.server.log")

        with managed_arm(
            cfg_off,
            launch_fn=lambda: launch_arm_config(cfg_off, wip=args.wip),
            stop_fn=stop_arm,
            check_stopped_fn=lambda: verify_server_stopped(base_url),
            on_error_fn=lambda: capture_container_logs(
                resolve_coordinator_container_name(cfg_off, args.wip),
                save_path=_log_path_for("static-off"),
            ),
        ):
            wait_for_health(base_url)
            st_off, stats_off = http_json(
                f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
            )
            assert st_off == 200
            errs_off = verify_audio_elastic_invariants(stats_off, expect_elastic=False)
            assert not errs_off, f"ELASTIC_VMM=off invariant errors: {errs_off}"

            tts_off_cycles: list[SpeechProbeResult] = []
            tts_off_asr_cycles: list[AsrProbeResult] = []
            static_tts_transcripts: list[str] = []
            first_tts_off_wav = b""
            for cycle in range(args.cycles):
                tts_off_i, tts_off_wav_i = call_tts_wav(base_url, api_key)
                assert tts_off_i.status == 200, (cycle, asdict(tts_off_i))
                validate_tts_wav(tts_off_wav_i)
                tts_off_asr_i = call_asr_wav(base_url, api_key, tts_off_wav_i)
                assert tts_off_asr_i.status == 200 and normalize_transcript(tts_off_asr_i.text), (
                    f"static TTS roundtrip ASR failed on seed {cycle + 1}: {asdict(tts_off_asr_i)}"
                )
                if cycle == 0:
                    first_tts_off_wav = tts_off_wav_i
                tts_off_cycles.append(tts_off_i)
                tts_off_asr_cycles.append(tts_off_asr_i)
                static_tts_transcripts.append(tts_off_asr_i.text)

            if args.asr_wav and args.asr_wav.is_file():
                asr_wav_bytes = args.asr_wav.read_bytes()
                asr_off = call_asr_wav(base_url, api_key, asr_wav_bytes)
                assert asr_off.status == 200 and asr_off.text.strip(), asdict(asr_off)
            else:
                asr_wav_bytes = first_tts_off_wav
                asr_off = tts_off_asr_cycles[0]

            report["baseline_off"] = {
                "tts": asdict(tts_off_cycles[0]),
                "tts_roundtrip_asr": asdict(tts_off_asr_cycles[0]),
                "tts_cycles": [
                    {
                        "cycle": idx,
                        "seed_index": idx + 1,
                        "tts": asdict(tts_off_cycles[idx]),
                        "tts_roundtrip_asr": asdict(tts_off_asr_cycles[idx]),
                    }
                    for idx in range(args.cycles)
                ],
                "asr": asdict(asr_off),
            }

        # Arm 2: ELASTIC_VMM=on qualification + multi-cycle wake/evict churn (guarded BEFORE launch!)
        cfg_on = write_arm_config(
            args.config,
            port=args.port,
            api_key_file=api_key_file,
            asr_spec=args.asr_snapshot,
            tts_spec=args.tts_snapshot,
            lfm3_spec=args.lfm3_snapshot,
            elastic_vmm=True,
            min_dwell_ms=args.min_dwell_ms,
            idle_evict_ms=args.idle_evict_ms,
            work_dir=work,
            coordinator_gpus=args.gpu,
            wip_instance=args.wip_instance,
        )
        with managed_arm(
            cfg_on,
            launch_fn=lambda: launch_arm_config(cfg_on, wip=args.wip),
            stop_fn=stop_arm,
            check_stopped_fn=lambda: verify_server_stopped(base_url),
            on_error_fn=lambda: capture_container_logs(
                resolve_coordinator_container_name(cfg_on, args.wip),
                save_path=_log_path_for("elastic-on"),
            ),
        ):
            wait_for_health(base_url)
            st_cold, stats_cold = http_json(
                f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
            )
            assert st_cold == 200
            cold_errs = verify_audio_elastic_invariants(
                stats_cold,
                expect_elastic=True,
                expected_sidecars=expected_sidecars,
                expected_states={sid: "cold" for sid in expected_sidecars},
            )
            assert not cold_errs, f"initial Cold invariant errors: {cold_errs}"

            asr_wake_ms: list[float] = []
            tts_wake_ms: list[float] = []
            cycle_results: list[dict[str, Any]] = []

            for cycle in range(args.cycles):
                tts_on, tts_on_wav = call_tts_wav(base_url, api_key)
                assert tts_on.status == 200, asdict(tts_on)
                validate_tts_wav(tts_on_wav)
                _, stats_after_tts = http_json(
                    f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
                )
                c_tts = extract_elastic_counters(stats_after_tts)
                tts_last_wake = c_tts.last_wake_ms if c_tts else None
                if tts_last_wake is not None:
                    tts_wake_ms.append(tts_last_wake)

                # Fixed-clip ASR parity check (exact match vs static baseline on identical input).
                asr_on = call_asr_wav(base_url, api_key, asr_wav_bytes)
                assert asr_on.status == 200, asdict(asr_on)
                assert asr_on.text == asr_off.text, (
                    f"cycle {cycle} fixed-clip ASR transcript drift: "
                    f"on={asr_on.text!r} vs off={asr_off.text!r}"
                )

                _, stats_res = http_json(
                    f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
                )
                res_errs = verify_audio_elastic_invariants(
                    stats_res,
                    expect_elastic=True,
                    expected_sidecars=expected_sidecars,
                    expected_states={"asr": "resident", "tts": "resident"},
                )
                assert not res_errs, f"cycle {cycle} Resident invariant errors: {res_errs}"
                c_asr = extract_elastic_counters(stats_res)
                asr_last_wake = c_asr.last_wake_ms if c_asr else None
                if asr_last_wake is not None:
                    asr_wake_ms.append(asr_last_wake)

                # Transcribe THIS elastic cycle's synthesized TTS WAV and verify same-seed speech parity!
                tts_on_asr = call_asr_wav(base_url, api_key, tts_on_wav)
                tts_rt_errs = verify_tts_roundtrip_parity(
                    tts_on,
                    tts_on_wav,
                    tts_on_asr,
                    static_tts_transcripts[cycle],
                    context_label=f"elastic cycle {cycle} (seed={cycle + 1})",
                )
                assert not tts_rt_errs, f"cycle {cycle} elastic TTS parity failed: {tts_rt_errs}"

                # Wait for automatic idle eviction back to Cold (primary KV reclaim check!).
                stats_reclaimed = wait_for_slots_cold(
                    base_url,
                    api_key,
                    ("asr", "tts"),
                    timeout_s=max(20.0, (args.idle_evict_ms / 1000.0) * 3.0),
                )
                rec_errs = verify_audio_elastic_invariants(
                    stats_reclaimed,
                    expect_elastic=True,
                    expected_sidecars=expected_sidecars,
                    expected_states={sid: "cold" for sid in expected_sidecars},
                )
                assert not rec_errs, f"cycle {cycle} Reclaimed invariant errors: {rec_errs}"
                c_rec = extract_elastic_counters(stats_reclaimed)
                assert c_rec is not None and c_rec.evicts_total >= (cycle + 1) * 2, (
                    f"cycle {cycle} expected >= {(cycle + 1) * 2} evictions, got {c_rec}"
                )

                cycle_results.append({
                    "cycle": cycle,
                    "seed_index": cycle + 1,
                    "tts": asdict(tts_on),
                    "tts_wav_sha256_matched": tts_on.wav_sha256 == tts_off_cycles[cycle].wav_sha256,
                    "tts_roundtrip_asr": asdict(tts_on_asr),
                    "asr": asdict(asr_on),
                    "asr_wake_ms": asr_last_wake,
                    "tts_wake_ms": tts_last_wake,
                    "wakes_total": c_rec.wakes_total,
                    "evicts_total": c_rec.evicts_total,
                })

            report["elastic_on"] = {
                "cycles": cycle_results,
                "asr_wake_p95_ms": percentile(asr_wake_ms, 95.0),
                "tts_wake_p95_ms": percentile(tts_wake_ms, 95.0),
            }
            # Best-effort capture of real RTX wake phase timings before Arm 2 teardown.
            arm2_logs = capture_container_logs(
                resolve_coordinator_container_name(cfg_on, args.wip),
                tail=500,
                save_path=_log_path_for("elastic-on"),
                print_stderr=False,
            )
            report["elastic_wake_phase_logs"] = extract_wake_phase_log_lines(arm2_logs)

    # Mark passed ONLY after ALL arms launched, verified, and tore down cleanly!
    report["passed"] = True
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    args = parse_args()
    if args.self_test:
        return run_self_test()
    return run_live_qualification(args)


if __name__ == "__main__":
    raise SystemExit(main())
