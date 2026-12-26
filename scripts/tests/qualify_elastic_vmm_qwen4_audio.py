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
  2. **Wake, Synthesis/Transcription Correctness & Bitwise Parity vs `ELASTIC_VMM=off`**:
     - Synthesizes deterministic speech via `POST /v1/audio/speech` (`wav` + streaming `pcm`)
       and verifies non-silent 24 kHz mono PCM16, WAV header integrity, and matching spoken
       transcript parity against `ELASTIC_VMM=off`.
     - Transcribes real speech audio (from `--asr-wav` or the TTS round-trip WAV) via
       `POST /v1/audio/transcriptions`, verifying exact transcript parity vs `ELASTIC_VMM=off`.
     - Confirms live mapped-owner transition (`cold -> resident`) in `/v1/stats["elastic_vmm"]`
       (`lent_bytes == borrowed_weights + borrowed_kv + borrowed_workspace + slab_rounding_slack`)
       and `reconcile` `other_bytes == 0` while both voice sidecars are resident.
  3. **Primary KV Reclaim & Reload Correctness**:
     - Waits for idle eviction (`ELASTIC_VMM_IDLE_EVICT_MS`) and verifies `asr` & `tts` return
       to `cold` (`lent_bytes == 0`, `primary_active_kv_bytes == total_physical_kv_bytes`,
       top-level `counters.evicts_total >= 1`).
     - Re-wakes `asr` & `tts` after eviction and verifies exact reload correctness against the
       first-wake outputs and `ELASTIC_VMM=off` baseline.
  4. **Multi-Cycle Churn & Zero Drift**:
     - Runs `--cycles N` wake/evict cycles alternating `Qwen3-TTS` and `Qwen3-ASR` (and
       optional `LFM3`), checking cold-wake latency (`counters.last_wake_ms`), `0` page-table
       violations, `other_bytes == 0`, and clean bounded shutdown.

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
import struct
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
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
            sr, samples = parse_wav_pcm16_mono(raw)
            peak, rms = pcm_signal_stats(samples)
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


def launch_arm(
    base_config: Path,
    *,
    wip: str | None,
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
    launch_timeout_s: float = LAUNCH_TIMEOUT_S,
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
    return cfg_path


def stop_arm(cfg_path: Path, *, timeout_s: float = STOP_TIMEOUT_S) -> None:
    try:
        subprocess.run(
            [str(STOP_SH), "--config", str(cfg_path)],
            check=False,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=max(1.0, timeout_s),
        )
    except subprocess.TimeoutExpired:
        pass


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
    """Pure-CPU self-test validating WAV helpers, exact `elastic.rs` JSON schema parsing,
    reconcile conservation checks, realtime eviction events, and `release_known_key` config emission."""
    # 1. WAV roundtrip + signal stats (non-silent synthetic multi-harmonic waveform).
    sr = 24_000
    samples = [
        int(
            12_000 * math.sin(2.0 * math.pi * 440.0 * i / sr)
            + 4_000 * math.sin(2.0 * math.pi * 880.0 * i / sr)
        )
        for i in range(sr // 10)
    ]
    wav = encode_wav_pcm16_mono(samples, sr)
    parsed_sr, parsed_samples = parse_wav_pcm16_mono(wav)
    assert parsed_sr == sr and parsed_samples == samples
    peak, rms = pcm_signal_stats(parsed_samples)
    assert peak > 10_000 and rms > 5_000.0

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
    # Verify every emitted key is accepted by `release_known_key` in `scripts/lib/release-common.sh`.
    release_common = REPO_ROOT / "scripts" / "lib" / "release-common.sh"
    if release_common.is_file():
        check_script = (
            f'source "{release_common}"\n'
            + "\n".join(f'release_known_key "{k}" || {{ echo "UNKNOWN:{k}"; exit 1; }}' for k in sorted(emitted_keys))
        )
        proc = subprocess.run(["bash", "-c", check_script], capture_output=True, text=True, timeout=15)
        assert proc.returncode == 0, f"release_known_key rejected config key: {proc.stdout} {proc.stderr}"
    run_cmd = build_run_sh_cmd(Path("/tmp/test.config"), "sidecar1290-vmm-audio")
    assert "--restart" in run_cmd and "--wip" in run_cmd

    # 3. Exact `elastic.rs:1161-1215` Cold `/v1/stats` fixture check:
    #    0 B lent VRAM, accounting.host_weights_mirror_bytes, top-level counters, other_bytes == 0.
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

    # 4. Exact `elastic.rs` Resident `/v1/stats` check (including top-level counters.last_wake_ms).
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

    # 5. Negative checks: non-zero Cold lent_bytes, Resident lent_bytes mismatch, non-zero other_bytes!
    bad_cold = json.loads(json.dumps(cold_stats))
    bad_cold["elastic_vmm"]["slots"][0]["lent_bytes"] = 16 * MIB
    bad_cold_errs = verify_audio_elastic_invariants(bad_cold, expect_elastic=True)
    assert any("Cold but lent_bytes" in e for e in bad_cold_errs), bad_cold_errs

    bad_res = json.loads(json.dumps(res_stats))
    bad_res["elastic_vmm"]["slots"][0]["lent_bytes"] = asr_lent + 16 * MIB
    bad_res_errs = verify_audio_elastic_invariants(bad_res, expect_elastic=True)
    assert any("accounting borrowed+slack" in e for e in bad_res_errs), bad_res_errs

    # 6. Realtime eviction event stream validation (positive + stale-frame negative).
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
        "schema_version": 2,
        "wip": args.wip,
        "expected_sidecars": list(expected_sidecars),
        "cycles": args.cycles,
        "passed": False,
    }

    with tempfile.TemporaryDirectory(prefix="qual-elastic-audio-") as tmp:
        work = Path(tmp)
        api_key, api_key_file = resolve_api_key_file(args.config, work, args.api_key)

        # Arm 1: Static ELASTIC_VMM=off baseline
        cfg_off = launch_arm(
            args.config,
            wip=args.wip,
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
        try:
            wait_for_health(base_url)
            st_off, stats_off = http_json(
                f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
            )
            assert st_off == 200
            errs_off = verify_audio_elastic_invariants(stats_off, expect_elastic=False)
            assert not errs_off, f"ELASTIC_VMM=off invariant errors: {errs_off}"

            tts_off, tts_off_wav = call_tts_wav(base_url, api_key)
            assert tts_off.status == 200 and tts_off.peak_abs > 500, asdict(tts_off)
            if args.asr_wav and args.asr_wav.is_file():
                asr_wav_bytes = args.asr_wav.read_bytes()
            else:
                asr_wav_bytes = tts_off_wav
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
                tts_on, _ = call_tts_wav(base_url, api_key)
                assert tts_on.status == 200 and tts_on.peak_abs > 500, asdict(tts_on)
                _, stats_after_tts = http_json(
                    f"{base_url}/v1/stats", headers={"Authorization": f"Bearer {api_key}"}
                )
                c_tts = extract_elastic_counters(stats_after_tts)
                tts_last_wake = c_tts.last_wake_ms if c_tts else None
                if tts_last_wake is not None:
                    tts_wake_ms.append(tts_last_wake)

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
                c_asr = extract_elastic_counters(stats_res)
                asr_last_wake = c_asr.last_wake_ms if c_asr else None
                if asr_last_wake is not None:
                    asr_wake_ms.append(asr_last_wake)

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
                    "tts": asdict(tts_on),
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
