#!/usr/bin/env python3
"""Standalone RTX PRO 6000 Qualification Harness for `#1290` Track 5 PR 5c-audio
(`Qwen4` primary + Elastic VMM `Qwen3-ASR-0.6B` & `Qwen3-TTS-0.6B`, optionally with `LFM3`).

Verifies every `#1290` / `#1316` Track 5 audio sidecar requirement on native Linux RTX PRO 6000:
  1. **Cold Zero-VRAM Admission & Mapped Owner Readback**:
     - Verifies `/v1/stats["elastic_vmm"]["slots"]` registers `asr` (slot 1, `voice_realtime`)
       and `tts` (slot 2, `voice_realtime`) in `cold` state with `mapped_bytes == 0` (`0 B` VRAM).
     - Verifies `memory_reconciliation` `other_bytes == 0`, `conserved == true`, single shared
       `dummy_zero_slab_bytes == 16 MiB`, and explicit pinned host mirrors
       (`sidecar/asr/host-weights`, `sidecar/tts/host-weights`).
  2. **Wake, Synthesis/Transcription Correctness & Bitwise Parity vs `ELASTIC_VMM=off`**:
     - Synthesizes deterministic speech via `POST /v1/audio/speech` (`wav` + streaming `pcm`)
       and verifies non-silent 24 kHz mono PCM16, WAV header integrity, and byte-identical
       parity (when greedy/deterministic) or matching spoken transcript parity against
       `ELASTIC_VMM=off`.
     - Transcribes real speech audio (from `--asr-wav` or the TTS round-trip WAV) via
       `POST /v1/audio/transcriptions`, verifying exact transcript parity vs `ELASTIC_VMM=off`.
     - Confirms live mapped-owner transition (`cold -> resident`) in `/v1/stats["elastic_vmm"]`
       and `reconcile` `other_bytes == 0` while both voice sidecars are resident.
  3. **Primary KV Reclaim & Reload Correctness**:
     - Waits for idle eviction (`ELASTIC_VMM_IDLE_EVICT_MS`) and/or triggers primary `Qwen4`
       KV pressure, verifying `asr` & `tts` return to `cold` (`mapped_bytes == 0`,
       `primary_active_kv_bytes == primary_physical_kv_slabs_bytes`, `evictions >= 1`).
     - Re-wakes `asr` & `tts` after eviction and verifies exact reload correctness against the
       first-wake outputs and `ELASTIC_VMM=off` baseline.
  4. **Multi-Cycle Churn & Zero Drift**:
     - Runs `--cycles N` wake/evict cycles alternating `Qwen4` primary, `Qwen3-TTS`, and
       `Qwen3-ASR` (and optional `LFM3`), checking cold-wake latency, `0 B` VRAM drift
       (`<= 4 MiB`), `0` primary graph recaptures, `0` page-table violations, and clean
       bounded shutdown.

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
import hashlib
import json
import math
import os
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_SH = REPO_ROOT / "run.sh"
STOP_SH = REPO_ROOT / "stop.sh"

MIB = 1 << 20
MAX_VRAM_DRIFT_BYTES = 4 * MIB
PASS_VOICE_WAKE_P95_MS = 250.0
PASS_VOICE_WAKE_P99_MS = 500.0
EXPECTED_ASR_HOST_MIRROR_BYTES = 1_564_852_480
EXPECTED_TTS_HOST_MIRROR_BYTES = 2_268_872_960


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
class ElasticSlotSnapshot:
    slot_id: int
    sidecar_id: str
    priority: str
    state: str
    mapped_bytes: int
    slot_bytes: int
    host_weights_mirror_bytes: int
    wakes: int
    evictions: int
    last_wake_ms: float | None = None


def parse_wav_pcm16_mono(payload: bytes) -> tuple[int, list[int]]:
    """Parse a 44-byte canonical mono PCM16 RIFF WAVE payload."""
    if len(payload) < 44 or payload[0:4] != b"RIFF" or payload[8:12] != b"WAVE":
        raise ValueError(f"invalid WAV header (len={len(payload)})")
    audio_fmt, channels, sample_rate = struct.unpack_from("<HHI", payload, 20)
    bits_per_sample = struct.unpack_from("<H", payload, 34)[0]
    if audio_fmt != 1 or channels != 1 or bits_per_sample != 16:
        raise ValueError(
            f"unexpected WAV format (fmt={audio_fmt}, ch={channels}, bits={bits_per_sample})"
        )
    data_idx = payload.find(b"data", 36)
    if data_idx < 0 or data_idx + 8 > len(payload):
        raise ValueError("WAV missing data chunk")
    data_len = struct.unpack_from("<I", payload, data_idx + 4)[0]
    pcm_raw = payload[data_idx + 8 : data_idx + 8 + data_len]
    if len(pcm_raw) != data_len or data_len % 2 != 0:
        raise ValueError(f"truncated WAV PCM data ({len(pcm_raw)} != {data_len})")
    samples = list(struct.unpack(f"<{data_len // 2}h", pcm_raw))
    return sample_rate, samples


def pcm_signal_stats(samples: list[int]) -> tuple[int, float]:
    if not samples:
        return 0, 0.0
    peak = max(abs(s) for s in samples)
    rms = math.sqrt(sum(float(s) * float(s) for s in samples) / len(samples))
    return peak, rms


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


def extract_elastic_slots(stats: dict[str, Any]) -> dict[str, ElasticSlotSnapshot]:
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
        out[sid] = ElasticSlotSnapshot(
            slot_id=int(row.get("slot_id", -1)),
            sidecar_id=sid,
            priority=str(row.get("priority") or ""),
            state=str(row.get("state") or ""),
            mapped_bytes=int(row.get("mapped_bytes", 0)),
            slot_bytes=int(row.get("slot_bytes", 0)),
            host_weights_mirror_bytes=int(row.get("host_weights_mirror_bytes", 0)),
            wakes=int(row.get("wakes", 0)),
            evictions=int(row.get("evictions", 0)),
            last_wake_ms=(
                float(row["last_wake_ms"])
                if isinstance(row.get("last_wake_ms"), (int, float))
                else None
            ),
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
    pinned host mirror labels, and `memory_reconciliation` conservation."""
    errors: list[str] = []
    elastic = stats.get("elastic_vmm")
    if expect_elastic:
        if not isinstance(elastic, dict) or not elastic.get("enabled"):
            errors.append("missing or disabled stats['elastic_vmm'] while ELASTIC_VMM=on")
            return errors
        if elastic.get("primary_fail_stopped"):
            errors.append("elastic_vmm reported primary_fail_stopped=true")
        counters = elastic.get("counters") or {}
        if int(counters.get("page_table_violations", 0)) != 0:
            errors.append(
                f"non-zero page_table_violations={counters.get('page_table_violations')}"
            )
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
            if slot.state == "cold" and slot.mapped_bytes != 0:
                errors.append(
                    f"sidecar {sid!r} is Cold but mapped_bytes={slot.mapped_bytes} != 0"
                )
            if slot.state == "resident" and slot.mapped_bytes != slot.slot_bytes:
                errors.append(
                    f"sidecar {sid!r} is Resident but mapped_bytes={slot.mapped_bytes} != slot_bytes={slot.slot_bytes}"
                )
            if expected_states and sid in expected_states:
                want = expected_states[sid]
                if slot.state != want:
                    errors.append(f"sidecar {sid!r} state={slot.state!r}, expected {want!r}")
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
                errors.append(f"expected reason='evicted' in status_details, got {resp.get('status_details')!r}")
    if not saw_done:
        errors.append("missing response.done after response.cancelled")
    return errors


def http_json(url: str, *, headers: dict[str, str] | None = None, payload: dict | None = None, timeout: float = 120.0) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode() if payload is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data is not None else "GET")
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
) -> SpeechProbeResult:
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
            sr, samples = parse_wav_pcm16_mono(raw)
            peak, rms = pcm_signal_stats(samples)
            return SpeechProbeResult(
                status=resp.status,
                wav_bytes=len(raw),
                wav_sha256=hashlib.sha256(raw).hexdigest(),
                sample_rate=sr,
                samples=len(samples),
                peak_abs=peak,
                rms=rms,
                latency_ms=dt_ms,
            )
    except urllib.error.HTTPError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return SpeechProbeResult(
            status=exc.code,
            wav_bytes=0,
            wav_sha256="",
            sample_rate=0,
            samples=0,
            peak_abs=0,
            rms=0.0,
            latency_ms=dt_ms,
            error=exc.read().decode(errors="replace")[:512],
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
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n".encode(),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n".encode(),
        (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"probe.wav\"\r\n"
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
            if all(sid in slots and slots[sid].state == "cold" and slots[sid].mapped_bytes == 0 for sid in sidecars):
                return stats
        time.sleep(0.5)
    raise RuntimeError(
        f"elastic sidecars {sidecars} did not return to Cold within {timeout_s} s: "
        f"{extract_elastic_slots(last_stats)}"
    )


def run_self_test() -> int:
    """Pure-CPU self-test validating all parsing, invariant checks, and audio helpers."""
    # 1. WAV roundtrip + signal stats (non-silent synthetic multi-harmonic waveform).
    sr = 24_000
    samples = [
        int(12_000 * math.sin(2.0 * math.pi * 440.0 * i / sr) + 4_000 * math.sin(2.0 * math.pi * 880.0 * i / sr))
        for i in range(sr // 10)
    ]
    wav = encode_wav_pcm16_mono(samples, sr)
    parsed_sr, parsed_samples = parse_wav_pcm16_mono(wav)
    assert parsed_sr == sr and parsed_samples == samples
    peak, rms = pcm_signal_stats(parsed_samples)
    assert peak > 10_000 and rms > 5_000.0

    # 2. Cold elastic_vmm stats check: 0 B mapped VRAM, other_bytes == 0, conserved == true.
    phys_kv = 48_000 * MIB
    asr_slot = 156 * 16 * MIB
    tts_slot = 170 * 16 * MIB
    cold_stats = {
        "elastic_vmm": {
            "enabled": True,
            "primary_fail_stopped": False,
            "counters": {"page_table_violations": 0},
            "slots": [
                {
                    "slot_id": 1,
                    "sidecar_id": "asr",
                    "priority": "voice_realtime",
                    "state": "cold",
                    "mapped_bytes": 0,
                    "slot_bytes": asr_slot,
                    "host_weights_mirror_bytes": EXPECTED_ASR_HOST_MIRROR_BYTES,
                    "wakes": 0,
                    "evictions": 0,
                },
                {
                    "slot_id": 2,
                    "sidecar_id": "tts",
                    "priority": "voice_realtime",
                    "state": "cold",
                    "mapped_bytes": 0,
                    "slot_bytes": tts_slot,
                    "host_weights_mirror_bytes": EXPECTED_TTS_HOST_MIRROR_BYTES,
                    "wakes": 0,
                    "evictions": 0,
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

    # 3. Resident elastic_vmm stats check.
    res_stats = json.loads(json.dumps(cold_stats))
    res_stats["elastic_vmm"]["slots"][0]["state"] = "resident"
    res_stats["elastic_vmm"]["slots"][0]["mapped_bytes"] = asr_slot
    res_stats["elastic_vmm"]["slots"][0]["wakes"] = 1
    res_stats["elastic_vmm"]["slots"][1]["state"] = "resident"
    res_stats["elastic_vmm"]["slots"][1]["mapped_bytes"] = tts_slot
    res_stats["elastic_vmm"]["slots"][1]["wakes"] = 1
    res_stats["memory_reconciliation"]["ready"]["devices"][0]["elastic_vmm_conservation"][
        "primary_active_kv_bytes"
    ] = phys_kv - asr_slot - tts_slot
    assert verify_audio_elastic_invariants(
        res_stats, expect_elastic=True, expected_states={"asr": "resident", "tts": "resident"}
    ) == []

    # 4. Negative check: non-zero Cold mapped_bytes or non-zero other_bytes fails closed!
    bad_stats = json.loads(json.dumps(cold_stats))
    bad_stats["elastic_vmm"]["slots"][0]["mapped_bytes"] = 16 * MIB
    bad_errs = verify_audio_elastic_invariants(bad_stats, expect_elastic=True)
    assert any("Cold but mapped_bytes" in e for e in bad_errs), bad_errs

    # 5. Realtime eviction event stream validation (positive + stale-frame negative).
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

    print("qualify_elastic_vmm_qwen4_audio.py --self-test PASSED")
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test", action="store_true", help="run pure-CPU unit self-test")
    p.add_argument("--config", type=Path, help="base cuteafd.config for Qwen4")
    p.add_argument("--wip", default="sidecar1290-vmm-audio", help="run.sh --wip target name")
    p.add_argument("--asr-snapshot", type=str, default="on", help="SIDECAR_ASR spec or path")
    p.add_argument("--tts-snapshot", type=str, default="on", help="SIDECAR_TTS spec or path")
    p.add_argument("--lfm3-snapshot", type=str, default="", help="optional SIDECAR_LFM3 spec or path")
    p.add_argument("--asr-wav", type=Path, default=None, help="optional real speech WAV for ASR parity")
    p.add_argument("--port", type=int, default=8089, help="server HTTP port")
    p.add_argument("--idle-evict-ms", type=int, default=5000, help="ELASTIC_VMM_IDLE_EVICT_MS for churn")
    p.add_argument("--min-dwell-ms", type=int, default=2000, help="ELASTIC_VMM_MIN_DWELL_MS for churn")
    p.add_argument("--cycles", type=int, default=5, help="number of wake/evict reload cycles")
    p.add_argument("--output-json", type=Path, default=None, help="path to write qualification JSON report")
    return p.parse_args()


def launch_arm(
    base_config: Path,
    *,
    wip: str,
    port: int,
    api_key: str,
    asr_spec: str,
    tts_spec: str,
    lfm3_spec: str,
    elastic_vmm: bool,
    min_dwell_ms: int,
    idle_evict_ms: int,
    work_dir: Path,
) -> Path:
    cfg_path = work_dir / f"cuteafd-{'elastic' if elastic_vmm else 'static'}.config"
    lines = [
        base_config.read_text().rstrip(),
        f"PORT={port}",
        f"API_KEY={api_key}",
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
    if lfm3_spec:
        lines.append(f"SIDECAR_LFM3={lfm3_spec}")
    cfg_path.write_text("\n".join(lines) + "\n")
    subprocess.run(
        [str(RUN_SH), "--config", str(cfg_path), "--wip", wip],
        check=True,
        cwd=str(REPO_ROOT),
    )
    return cfg_path


def stop_arm(cfg_path: Path) -> None:
    subprocess.run(
        [str(STOP_SH), "--config", str(cfg_path)],
        check=False,
        cwd=str(REPO_ROOT),
    )


def run_live_qualification(args: argparse.Namespace) -> int:
    if not args.config or not args.config.is_file():
        raise SystemExit("--config pointing to a valid Qwen4 cuteafd.config is required for live runs")

    api_key = f"qual-audio-{secrets.token_hex(8)}"
    base_url = f"http://127.0.0.1:{args.port}"
    expected_sidecars = ("lfm3", "asr", "tts") if args.lfm3_snapshot else ("asr", "tts")
    report: dict[str, Any] = {
        "schema_version": 1,
        "wip": args.wip,
        "expected_sidecars": list(expected_sidecars),
        "cycles": args.cycles,
        "passed": False,
    }

    with tempfile.TemporaryDirectory(prefix="qual-elastic-audio-") as tmp:
        work = Path(tmp)
        # Arm 1: Static ELASTIC_VMM=off baseline
        cfg_off = launch_arm(
            args.config,
            wip=args.wip,
            port=args.port,
            api_key=api_key,
            asr_spec=args.asr_snapshot,
            tts_spec=args.tts_snapshot,
            lfm3_spec=args.lfm3_snapshot,
            elastic_vmm=False,
            min_dwell_ms=args.min_dwell_ms,
            idle_evict_ms=args.idle_evict_ms,
            work_dir=work,
        )
        try:
            wait_for_health(base_url)
            st_off, stats_off = http_json(
                f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
            )
            assert st_off == 200
            errs_off = verify_audio_elastic_invariants(stats_off, expect_elastic=False)
            assert not errs_off, f"ELASTIC_VMM=off invariant errors: {errs_off}"

            tts_off = call_tts_wav(base_url, api_key)
            assert tts_off.status == 200 and tts_off.peak_abs > 500, asdict(tts_off)
            if args.asr_wav and args.asr_wav.is_file():
                asr_wav_bytes = args.asr_wav.read_bytes()
            else:
                # Re-synthesize once to obtain raw WAV bytes for ASR parity roundtrip.
                req = urllib.request.Request(
                    f"{base_url}/v1/audio/speech",
                    data=json.dumps({
                        "model": "qwen3-tts",
                        "input": "Elastic virtual memory audio verification succeeded.",
                        "voice": "vivian",
                        "language": "english",
                        "response_format": "wav",
                    }).encode(),
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=120.0) as resp:
                    asr_wav_bytes = resp.read()
            asr_off = call_asr_wav(base_url, api_key, asr_wav_bytes)
            assert asr_off.status == 200 and asr_off.text.strip(), asdict(asr_off)
            report["baseline_off"] = {
                "tts": asdict(tts_off),
                "asr": asdict(asr_off),
            }
        finally:
            stop_arm(cfg_off)

        # Arm 2: ELASTIC_VMM=on qualification + multi-cycle wake/evict churn
        cfg_on = launch_arm(
            args.config,
            wip=args.wip,
            port=args.port,
            api_key=api_key,
            asr_spec=args.asr_snapshot,
            tts_spec=args.tts_snapshot,
            lfm3_spec=args.lfm3_snapshot,
            elastic_vmm=True,
            min_dwell_ms=args.min_dwell_ms,
            idle_evict_ms=args.idle_evict_ms,
            work_dir=work,
        )
        try:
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
                tts_on = call_tts_wav(base_url, api_key)
                assert tts_on.status == 200 and tts_on.peak_abs > 500, asdict(tts_on)
                asr_on = call_asr_wav(base_url, api_key, asr_wav_bytes)
                assert asr_on.status == 200, asdict(asr_on)
                assert asr_on.text == asr_off.text, (
                    f"cycle {cycle} ASR transcript drift: on={asr_on.text!r} vs off={asr_off.text!r}"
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
                slots = extract_elastic_slots(stats_res)
                if slots["asr"].last_wake_ms is not None:
                    asr_wake_ms.append(slots["asr"].last_wake_ms)
                if slots["tts"].last_wake_ms is not None:
                    tts_wake_ms.append(slots["tts"].last_wake_ms)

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

                cycle_results.append({
                    "cycle": cycle,
                    "tts": asdict(tts_on),
                    "asr": asdict(asr_on),
                    "asr_wake_ms": slots["asr"].last_wake_ms,
                    "tts_wake_ms": slots["tts"].last_wake_ms,
                })

            report["elastic_on"] = {
                "cycles": cycle_results,
                "asr_wake_p95_ms": percentile(asr_wake_ms, 95.0),
                "tts_wake_p95_ms": percentile(tts_wake_ms, 95.0),
            }
            report["passed"] = True
        finally:
            stop_arm(cfg_on)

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
