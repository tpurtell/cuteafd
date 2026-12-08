#!/usr/bin/env python3
"""Real-model 6-Spark hardware qualification harness for RemoteArena (G2-G4, #407 / RFC #425 R2).

Qualifies live serving of Remote Engram (`ENGRAM_PLACEMENT=spark`, SparkNest host-push and
coordinator RDMA_WRITE fallback) and Spark HostCache (`HOST_CACHE_PLACEMENT=spark`, GPUDirect
dma-buf spill & exact prefix restore), plus fail-closed placement refusal and unconditional
container / pinned-RAM teardown hygiene.

Locked G0 hardware defaults (#460):
  - `EngineConfig.max_inflight_write_bytes = unbounded` (`None`)
  - `REMOTE_ARENA_USE_RO1_WRITE_SOURCE = false` (`RO=0`)
  - Omit `--spark-gid-index` by default so each Spark discovers its own IPv4 RoCEv2 GID.

Hardware leases are NEVER auto-acquired by this script; wrap real hardware runs inside:
    peerswarm resource exec --locks <canonical-locks> --max-run 3600 -- \\
        python3 scripts/bench/remote-arena-qual.py \\
            --config cuteafd.config --wip <slot> --nonce-seed <seed> \\
            --stages g2-engram,g3-hostcache,g4-hygiene --output-dir <dir>

Use `--dry-run` to inspect the exact planned launch commands, env wiring, seed provenance,
and stage plan without touching Docker, SSH, or GPUs.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import datetime
import hashlib
import http.client
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import statistics
import subprocess
import sys
import time
import traceback
from typing import Any, Callable, Iterable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]

SCHEMA_VERSION = 1
VALID_STAGES: tuple[str, ...] = ("g2-engram", "g3-hostcache", "g4-hygiene")
VALID_ENGRAM_FILLS: tuple[str, ...] = ("sparknest", "rdma", "both")
VALID_PLACEMENT_MODES: tuple[str, ...] = ("auto", "local", "spark")

OWNER_REMOTE_ARENA_ENGRAM = "remote-arena/engram"
OWNER_REMOTE_ARENA_KV = "remote-arena/kv"
OWNER_REMOTE_ARENA_REGISTRATION = "remote-arena/registration"

LOCKED_RDMA_DEFAULTS: dict[str, Any] = {
    "max_inflight_write_bytes": "unbounded",
    "use_ro1_write_source": False,
    "spark_gid_auto_discover": True,
}

BYTE_SIZE_RE = re.compile(r"^[0-9]+(?:\.[0-9]{1,6})?(?:B|MB|GB|MiB|GiB)?$")
WIP_SLOT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
INSTANCE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
MAX_SPARK_SLOTS = 8  # run.sh / release_known_key accepts SPARK_[0-7]_{HOST,LANE_A,LANE_B}
SPARK_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
SPARK_OVERRIDE_KEY_RE = re.compile(r"^(?:SPARK_COUNT|SPARK_HOSTS|SPARK_[0-7]_(?:HOST|LANE_A|LANE_B))$")
LEASE_COMMAND_EXCLUDED_DESTS: frozenset[str] = frozenset({"dry_run", "allow_unleased"})
LEASE_COMMAND_ALWAYS_EMIT_DESTS: frozenset[str] = frozenset(
    {"config", "wip", "stages", "engram_fill", "nonce_seed", "repeats", "output_dir"}
)

SSH_COMMON_OPTS: tuple[str, ...] = (
    "ssh",
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "StrictHostKeyChecking=yes",
    "-o",
    "ForwardAgent=no",
    "-o",
    "ForwardX11=no",
    "-o",
    "ClearAllForwardings=yes",
    "-o",
    "ConnectTimeout=10",
)

PRIOR_ARTIFACTS: tuple[str, ...] = (
    "manifest.json",
    "results.json",
    "g2-engram.json",
    "g3-hostcache.json",
    "g4-hygiene.json",
    "REPORT.md",
    "SHA256SUMS",
)

# Exact launcher/planner/daemon refusal patterns (matching run-family.sh, release-common.sh,
# cuteafd-core/src/remote_arena.rs, cuteafd-loader/src/placement/families/deepseek_v41/admission.rs,
# v41_native_serve/admission.rs, and shared/prefix/host_copy.rs). Each entry is either a single
# verbatim substring or an ordered tuple of verbatim substrings that must all appear in order.
# Never match generic words ("Spark", "peer", "fit", "refused") or bare configuration key names alone.
RefusalPattern = str | Sequence[str]

EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT: tuple[RefusalPattern, ...] = (
    # scripts/launch/run-family.sh (`launch_deepseek_v41`)
    "ENGRAM_PLACEMENT must be auto, local or spark",
    # rust/crates/cuteafd-core/src/remote_arena.rs (`EngramPlacementMode::from_str`)
    ("invalid ENGRAM_PLACEMENT `", "`: must be auto, local, or spark"),
)
EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT: tuple[RefusalPattern, ...] = (
    # scripts/launch/run-family.sh & scripts/lib/release-common.sh
    "HOST_CACHE_PLACEMENT must be auto, local or spark",
    # rust/crates/cuteafd-core/src/remote_arena.rs (`HostCachePlacementMode::from_str`)
    ("invalid HOST_CACHE_PLACEMENT `", "`: must be auto, local, or spark"),
)
EXACT_REFUSAL_ENGRAM_WARM_CONFLICT: tuple[RefusalPattern, ...] = (
    # scripts/launch/run-family.sh, cuteafd-loader admission.rs & engram_pipeline.rs
    "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on",
)
EXACT_REFUSAL_ENGRAM_MISSING_PEERS: tuple[RefusalPattern, ...] = (
    # rust/crates/cuteafd-loader/src/placement/families/deepseek_v41/admission.rs
    "ENGRAM_PLACEMENT=spark requires at least one Spark rank",
    "ENGRAM_PLACEMENT=spark refused:",
    # rust/crates/cuteafd-daemon/src/families/deepseek_v41/v41_native_serve/admission.rs
    "V4.1 remote layers, Remote Engram, and HOST_CACHE_PLACEMENT=spark require Spark peers",
    # scripts/launch/run-family.sh
    "planner requested more Spark ranks than configured:",
    # rust/crates/cuteafd-loader/src/placement/families/deepseek_v41/admission.rs
    "mandatory V4.1 expert prefix does not fit",
)
EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS: tuple[RefusalPattern, ...] = (
    # rust/crates/cuteafd-daemon/src/shared/prefix/host_copy.rs & v41_native_serve/admission.rs
    "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer",
    "HOST_CACHE_PLACEMENT=spark requires Spark peers and a committed Spark remote-arena/kv grant",
    # rust/crates/cuteafd-daemon/src/families/deepseek_v41/v41_native_serve/admission.rs
    "HOST_CACHE_PLACEMENT=spark requires a Spark RemoteArena plan across live Spark peers",
    "HOST_CACHE_PLACEMENT=spark refused:",
    "V4.1 remote layers, Remote Engram, and HOST_CACHE_PLACEMENT=spark require Spark peers",
    # scripts/launch/run-family.sh
    "planner requested more Spark ranks than configured:",
    # rust/crates/cuteafd-loader/src/placement/families/deepseek_v41/admission.rs
    "mandatory V4.1 expert prefix does not fit",
)

# Parser/CLI/unknown-key errors that MUST fail closed (never allow a vacuous PASS when a checkout
# predates #473 or a flag/config parse error triggers before placement validation).
FORBIDDEN_REFUSAL_ERROR_PATTERNS: tuple[str, ...] = (
    "unknown configuration key",
    "unknown key",
    "unsupported key",
    "unused configuration key",
    "unused key",
    "unrecognized option",
    "unexpected argument",
    "unknown argument",
    "usage:",
)

# Deterministic greedy benchmark prompt templates (prompt nonces derived strictly from pair seed).
G2_PROMPT_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "code_cache",
        "Write a concise Python function `lru_evict(order, capacity)` that trims the oldest keys "
        "from a list until its length is at most capacity, preserving order. Explain in 2 sentences.",
    ),
    (
        "systems_rdma",
        "Summarize in three numbered bullet points why RDMA memory registration uses huge pages "
        "to keep HCA translation tables compact.",
    ),
    (
        "math_exact",
        "Compute the exact sum of squares 1^2 + 2^2 + ... + 18^2 step by step and state the final integer.",
    ),
    (
        "reasoning_state",
        "A ring buffer has 64 slots, head=58, tail=6. How many slots are occupied and how many are free? "
        "Show the modular arithmetic.",
    ),
    (
        "sql_query",
        "Write a standard SQL query that returns the top 3 departments by total salary from table "
        "`employees(id, dept, salary)`, breaking ties alphabetically by `dept`.",
    ),
    (
        "json_schema",
        "Output a valid compact JSON object with keys `stage`, `checksum_algo`, and `retries` set to "
        "`qual`, `sha256`, and `0`.",
    ),
)

G3_SYSTEM_DOC_PARAGRAPHS: tuple[str, ...] = (
    "Section {idx}.1 Storage Admission: Every retained prefix snapshot is byte-accounted under "
    "explicit device and host tiers. Device pages reside in fixed preplanned pools, while spilled "
    "snapshots reside in contiguous 2 MiB-striped arenas registered for one-sided RDMA transfers.",
    "Section {idx}.2 Exact Prefix Restore: Re-submitting an exact prefix must restore identical KV "
    "blocks and recurrent or positional marks so greedy generation produces byte-identical content "
    "and reasoning output without silent drift.",
    "Section {idx}.3 Congestion and Ordering: Writes run with unbounded inflight pacing and strict "
    "RO=0 landing semantics on GPUDirect dma-buf exports; completion barriers drain before storage "
    "publication or release.",
    "Section {idx}.4 Telemetry Conservation: At idle after draining all active requests, retained "
    "plus free pages must equal total pool pages, host store and restore failure counters must "
    "remain zero, and unnamed memory accounting (`other_bytes`) must stay strictly zero.",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterTopology:
    config_path: str
    model_id: str
    model_revision: str
    addr: str
    base_url: str
    expert_port: int
    instance: str
    rtx_gpus: str
    coordinator_gpus: list[int]
    spark_hosts: list[str]
    spark_lane_a: dict[str, str]
    spark_count: int
    api_key_file: str | None
    host_cache_bytes: str
    spark_override_set_pairs: list[tuple[str, str]] = field(default_factory=list)


@dataclass(frozen=True)
class ArmSpec:
    stage: str
    pair_index: int
    arm_id: str
    role: str  # "baseline" or "candidate"
    label: str
    engram_placement: str | None
    engram_fill: str | None
    host_cache_placement: str | None
    host_cache_bytes: str | None
    nonce_seed: str
    config_path: str
    launch_command: list[str]
    stop_command: list[str]
    launch_env: dict[str, str]
    expected_spark_owners: list[str]
    fallback_cleanup_commands: list[list[str]] = field(default_factory=list)
    rdma_hf_home_note: str | None = None


@dataclass(frozen=True)
class FailClosedCheckSpec:
    case_id: str
    description: str
    command: list[str]
    env: dict[str, str]
    expected_error_patterns: list[RefusalPattern]
    live_launch: bool = False
    requires_host_cache_placement: bool = False


@dataclass(frozen=True)
class QualPlan:
    schema_version: int
    session_id: str
    git_sha: str
    git_dirty: bool
    wip_slot: str
    stages: list[str]
    engram_fill: str
    engram_fill_modes: list[str]
    repeats: int
    interleave: bool
    nonce_seed: str
    pair_seeds: dict[str, list[str]]
    topology: ClusterTopology
    locked_rdma_defaults: dict[str, Any]
    rdma_overrides: dict[str, Any]
    required_locks: list[str]
    lease_command: list[str]
    output_dir: str
    memory_endpoint: str
    g2_arms: list[ArmSpec]
    g3_arms: list[ArmSpec]
    g4_checks: list[FailClosedCheckSpec]
    container_probe_commands: dict[str, list[str]] = field(default_factory=dict)
    container_probe_cleanups: dict[str, list[str]] = field(default_factory=dict)
    g2_prompt_count: int = 4
    max_tokens: int = 64
    g3_prefix_chars: int = 12000
    g3_eviction_fillers: int = 4
    g3_pool_tokens: int | None = None
    g3_prefix_entries: int | None = None
    ready_timeout_s: float = 900.0
    request_timeout_s: float = 300.0
    max_throttle_fraction: float = 0.10
    strict_zero_power_cap: bool = False
    max_host_load_ratio: float = 0.0
    memory_leak_tolerance_bytes: int = 0
    host_cache_placement_supported: bool = False
    host_cache_placement_detail: str = ""


# ---------------------------------------------------------------------------
# Config, topology, git & lease helpers
# ---------------------------------------------------------------------------


def parse_config_file(path: Path) -> dict[str, str]:
    """Parses shell-style KEY=VALUE configuration files (matching cuteafd.config)."""
    if not path.is_file():
        raise FileNotFoundError(f"configuration file not found: {path}")
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError(f"malformed config line {path}:{lineno}: missing '='")
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif "#" in val:
            # Strip inline comments only after whitespace (preserve URLs/revisions).
            parts = re.split(r"\s+#", val, maxsplit=1)
            val = parts[0].strip()
        values[key] = val
    return values


def normalize_base_url(addr: str) -> str:
    """Converts a daemon ADDR (`HOST:PORT` or URL) into a local probe base URL."""
    raw = addr.strip()
    if raw.startswith(("http://", "https://")):
        return raw.rstrip("/")
    if ":" not in raw:
        raise ValueError(f"ADDR must be HOST:PORT or http(s)://URL, got {addr!r}")
    host, port = raw.rsplit(":", 1)
    if not port.isdigit() or not (1 <= int(port) <= 65535):
        raise ValueError(f"invalid port in ADDR {addr!r}")
    if host in ("0.0.0.0", "", "::", "[::]"):
        host = "127.0.0.1"
    return f"http://{host}:{port}"


def _validate_ipv4(value: str, *, context: str) -> str:
    """Validates a strict dotted-quad IPv4 address matching run.sh's SPARK_<n>_LANE_A check."""
    cleaned = value.strip()
    if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+", cleaned):
        raise ValueError(f"invalid IPv4 address {value!r} for {context}")
    try:
        ipaddress.IPv4Address(cleaned)
    except ValueError as exc:
        raise ValueError(f"invalid IPv4 address {value!r} for {context}: {exc}") from exc
    return cleaned


def parse_coordinator_gpus(coord_gpus_raw: str, rtx_gpus_raw: str) -> list[int]:
    """Resolves coordinator CUDA device ordinals from COORDINATOR_GPUS / RTX_GPUS.

    Fails closed when RTX_GPUS=auto (or unset) and COORDINATOR_GPUS is unset so hardware
    locking can never silently under-lock a dual-GPU coordinator to [0].
    """
    rtx = rtx_gpus_raw.strip()
    if rtx not in ("", "auto") and not (rtx.isdigit() and int(rtx) > 0):
        raise ValueError(
            f"invalid RTX_GPUS={rtx_gpus_raw!r}; expected 'auto' or a positive integer GPU count"
        )
    cleaned = coord_gpus_raw.strip()
    if cleaned:
        out: list[int] = []
        for tok in cleaned.split(","):
            tok = tok.strip()
            if not tok.isdigit():
                raise ValueError(f"invalid GPU ordinal {tok!r} in COORDINATOR_GPUS={coord_gpus_raw!r}")
            idx = int(tok)
            if idx in out:
                raise ValueError(f"duplicate GPU ordinal {idx} in COORDINATOR_GPUS={coord_gpus_raw!r}")
            out.append(idx)
        if rtx.isdigit() and len(out) != int(rtx):
            raise ValueError(
                f"COORDINATOR_GPUS={coord_gpus_raw!r} names {len(out)} GPU(s), "
                f"but RTX_GPUS={rtx} requires {rtx}"
            )
        return out
    if rtx in ("", "auto"):
        raise ValueError(
            "RTX_GPUS=auto without explicit COORDINATOR_GPUS is ambiguous for hardware locking "
            "(run.sh may select 1 or 2 GPUs); set COORDINATOR_GPUS explicitly (e.g. 0 or 0,1) "
            "or set numeric RTX_GPUS (1 or 2)"
        )
    return list(range(int(rtx)))


def extract_topology(
    config_path: Path,
    config: Mapping[str, str],
    *,
    base_url_override: str | None = None,
    model_id_override: str | None = None,
    model_revision_override: str | None = None,
    instance_override: str | None = None,
    hosts_override: str | None = None,
    peer_ips_override: str | None = None,
) -> ClusterTopology:
    """Builds cluster topology from config values plus optional explicit CLI overrides."""
    model_id = (model_id_override or config.get("MODEL_ID") or "").strip()
    if not model_id or "/" not in model_id or any(ch.isspace() for ch in model_id):
        raise ValueError(f"MODEL_ID must be a Hugging Face repo ID (`org/model`), got {model_id!r}")
    model_revision = (model_revision_override or config.get("MODEL_REVISION") or "").strip()
    addr = (config.get("ADDR") or "0.0.0.0:8000").strip()
    base_url = normalize_base_url(base_url_override or addr)
    port_raw = (config.get("EXPERT_PORT") or "19441").strip()
    if not port_raw.isdigit() or not (1 <= int(port_raw) <= 65535):
        raise ValueError(f"invalid EXPERT_PORT {port_raw!r}")
    expert_port = int(port_raw)

    instance = (instance_override if instance_override is not None else config.get("INSTANCE", "")).strip()
    if instance and not INSTANCE_RE.fullmatch(instance):
        raise ValueError(f"invalid INSTANCE {instance!r}; expected [A-Za-z0-9_.-]")

    rtx_gpus = (config.get("RTX_GPUS") or "auto").strip()
    coordinator_gpus = parse_coordinator_gpus(config.get("COORDINATOR_GPUS", ""), rtx_gpus)

    indexed_hosts: list[tuple[int, str]] = []
    lane_map: dict[str, str] = {}
    lane_b_map: dict[str, str] = {}
    configured_host_slots: set[int] = set()
    configured_lane_a_slots: set[int] = set()
    configured_lane_b_slots: set[int] = set()
    for key, value in config.items():
        val = value.strip()
        if not val:
            continue
        m_host = re.fullmatch(r"SPARK_(\d+)_HOST", key)
        if m_host:
            idx = int(m_host.group(1))
            configured_host_slots.add(idx)
            indexed_hosts.append((idx, val))
            lane_ip = config.get(f"SPARK_{idx}_LANE_A", "").strip()
            if lane_ip:
                lane_map[val] = lane_ip
            lane_b_ip = config.get(f"SPARK_{idx}_LANE_B", "").strip()
            if lane_b_ip:
                lane_b_map[val] = lane_b_ip
            continue
        m_lane_a = re.fullmatch(r"SPARK_(\d+)_LANE_A", key)
        if m_lane_a:
            configured_lane_a_slots.add(int(m_lane_a.group(1)))
            continue
        m_lane_b = re.fullmatch(r"SPARK_(\d+)_LANE_B", key)
        if m_lane_b:
            configured_lane_b_slots.add(int(m_lane_b.group(1)))
    indexed_hosts.sort(key=lambda item: item[0])

    config_spark_hosts_raw = config.get("SPARK_HOSTS", "").strip()
    if hosts_override is not None:
        raw_hosts = [h.strip() for h in hosts_override.split(",")]
        if not hosts_override.strip() or any(not h for h in raw_hosts):
            raise ValueError(
                f"--hosts must be a non-empty comma-separated Spark host list, got {hosts_override!r}"
            )
        for host in raw_hosts:
            if not SPARK_HOST_RE.fullmatch(host):
                raise ValueError(
                    f"invalid Spark host {host!r} in --hosts; expected [A-Za-z0-9][A-Za-z0-9_.-]*"
                )
        if len(set(raw_hosts)) != len(raw_hosts):
            raise ValueError(f"duplicate Spark host in --hosts: {raw_hosts}")
        if len(raw_hosts) > MAX_SPARK_SLOTS:
            raise ValueError(
                f"--hosts specifies {len(raw_hosts)} Spark hosts, exceeding run.sh's "
                f"maximum of {MAX_SPARK_SLOTS} slots (SPARK_0..SPARK_{MAX_SPARK_SLOTS - 1})"
            )
        spark_hosts = raw_hosts
    elif config_spark_hosts_raw:
        spark_hosts = [h.strip() for h in config_spark_hosts_raw.split(",") if h.strip()]
    else:
        spark_hosts = [h for _, h in indexed_hosts]
        spark_count_raw = config.get("SPARK_COUNT", "").strip()
        if spark_count_raw.isdigit():
            requested = int(spark_count_raw)
            if requested == 0:
                spark_hosts = []
            elif spark_hosts and requested <= len(spark_hosts):
                spark_hosts = spark_hosts[:requested]

    if peer_ips_override is not None:
        raw_ips = [ip.strip() for ip in peer_ips_override.split(",")]
        if not peer_ips_override.strip() or any(not ip for ip in raw_ips):
            raise ValueError(
                f"--peer-ips must be a non-empty comma-separated IPv4 list, got {peer_ips_override!r}"
            )
        validated_ips = [_validate_ipv4(ip, context="--peer-ips") for ip in raw_ips]
        if len(set(validated_ips)) != len(validated_ips):
            raise ValueError(f"duplicate IPv4 address in --peer-ips: {validated_ips}")
        if len(validated_ips) > MAX_SPARK_SLOTS:
            raise ValueError(
                f"--peer-ips specifies {len(validated_ips)} addresses, exceeding run.sh's "
                f"maximum of {MAX_SPARK_SLOTS} slots (SPARK_0..SPARK_{MAX_SPARK_SLOTS - 1})"
            )
        if len(validated_ips) != len(spark_hosts):
            raise ValueError(
                f"--peer-ips count ({len(validated_ips)}) must match Spark host count ({len(spark_hosts)})"
            )
        lane_map = dict(zip(spark_hosts, validated_ips))

    spark_override_set_pairs: list[tuple[str, str]] = []
    if hosts_override is not None or peer_ips_override is not None:
        if len(spark_hosts) > MAX_SPARK_SLOTS:
            raise ValueError(
                f"Spark override requires {len(spark_hosts)} slots, exceeding run.sh's "
                f"maximum of {MAX_SPARK_SLOTS} slots (SPARK_0..SPARK_{MAX_SPARK_SLOTS - 1})"
            )
        missing_ips = [h for h in spark_hosts if not lane_map.get(h)]
        if missing_ips:
            raise ValueError(
                f"--hosts includes Spark host(s) {missing_ips} without a configured SPARK_<n>_LANE_A "
                "IPv4 address; pass --peer-ips with one IPv4 address per Spark host"
            )
        for host in spark_hosts:
            lane_map[host] = _validate_ipv4(lane_map[host], context=f"SPARK Lane-A IP for host {host!r}")

        if config_spark_hosts_raw:
            spark_override_set_pairs.append(("SPARK_HOSTS", ""))
        spark_override_set_pairs.append(("SPARK_COUNT", str(len(spark_hosts))))
        for idx, host in enumerate(spark_hosts):
            spark_override_set_pairs.append((f"SPARK_{idx}_HOST", host))
            spark_override_set_pairs.append((f"SPARK_{idx}_LANE_A", lane_map[host]))
        stale_slots = sorted(
            idx
            for idx in (configured_host_slots | configured_lane_a_slots)
            if len(spark_hosts) <= idx < MAX_SPARK_SLOTS
        )
        for idx in stale_slots:
            if idx in configured_host_slots:
                spark_override_set_pairs.append((f"SPARK_{idx}_HOST", ""))
            if idx in configured_lane_a_slots:
                spark_override_set_pairs.append((f"SPARK_{idx}_LANE_A", ""))
        if configured_lane_b_slots:
            if all(h in lane_b_map for h in spark_hosts):
                for idx, host in enumerate(spark_hosts):
                    spark_override_set_pairs.append((f"SPARK_{idx}_LANE_B", lane_b_map[host]))
                for idx in sorted(configured_lane_b_slots):
                    if len(spark_hosts) <= idx < MAX_SPARK_SLOTS:
                        spark_override_set_pairs.append((f"SPARK_{idx}_LANE_B", ""))
            else:
                for idx in sorted(configured_lane_b_slots):
                    if 0 <= idx < MAX_SPARK_SLOTS:
                        spark_override_set_pairs.append((f"SPARK_{idx}_LANE_B", ""))

    api_key_file = (config.get("API_KEY_FILE") or "").strip() or None
    host_cache_bytes = (config.get("HOST_CACHE_BYTES") or "auto").strip()

    return ClusterTopology(
        config_path=str(config_path),
        model_id=model_id,
        model_revision=model_revision,
        addr=addr,
        base_url=base_url,
        expert_port=expert_port,
        instance=instance,
        rtx_gpus=rtx_gpus,
        coordinator_gpus=coordinator_gpus,
        spark_hosts=spark_hosts,
        spark_lane_a={h: lane_map[h] for h in spark_hosts if h in lane_map},
        spark_count=len(spark_hosts),
        api_key_file=api_key_file,
        host_cache_bytes=host_cache_bytes,
        spark_override_set_pairs=spark_override_set_pairs,
    )


def git_provenance(repo_root: Path = REPO_ROOT) -> tuple[str, bool]:
    """Returns (git HEAD sha, dirty flag) without failing if git is unavailable."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=5,
                check=True,
            ).stdout.strip()
        )
        return sha or "unknown", dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def compute_required_locks(
    topology: ClusterTopology,
    explicit_locks_csv: str | None = None,
) -> list[str]:
    """Computes PeerSwarm hardware locks in canonical acquisition order."""
    if explicit_locks_csv is not None:
        raw_locks = [tok.strip() for tok in explicit_locks_csv.split(",") if tok.strip()]
        if not raw_locks:
            raise ValueError("--locks cannot be empty when specified")
    else:
        raw_locks = []
        if topology.spark_count > 0:
            raw_locks.append("sparks")
        for gpu_idx in topology.coordinator_gpus:
            raw_locks.append(f"gpu{gpu_idx}")

    deduped = list(dict.fromkeys(raw_locks))
    # Honor PeerSwarm's canonical order module when every lock is recognized there.
    try:
        hw_dir = str(REPO_ROOT / "scripts" / "hw")
        if hw_dir not in sys.path:
            sys.path.insert(0, hw_dir)
        import peerswarm_resource as pr  # type: ignore[import-not-found]

        if all(lock in pr.ORDER for lock in deduped):
            return list(pr.canonical(deduped))
    except Exception:
        pass

    priority = ("sparks", "gpu0", "gpu1")
    ordered = [lock for lock in priority if lock in deduped]
    ordered.extend(lock for lock in deduped if lock not in priority)
    return ordered


def check_enclosing_lease(required_locks: Sequence[str], env: Mapping[str, str] | None = None) -> None:
    """Verifies `PEERSWARM_LOCKS_HELD` covers every required hardware lock."""
    if not required_locks:
        return
    environ = os.environ if env is None else env
    held = {
        tok.strip()
        for tok in environ.get("PEERSWARM_LOCKS_HELD", "").split(",")
        if tok.strip()
    }
    missing = [lock for lock in required_locks if lock not in held]
    if missing:
        locks_csv = ",".join(required_locks)
        raise RuntimeError(
            f"missing required PeerSwarm hardware locks {missing} in PEERSWARM_LOCKS_HELD "
            f"(held={sorted(held)}). Run inside: "
            f"peerswarm resource exec --locks {locks_csv} --max-run 3600 -- ..."
        )


def parse_stages(stages_csv: str) -> list[str]:
    """Parses and validates `--stages` (`all` or comma-separated subset of g2-engram,g3-hostcache,g4-hygiene)."""
    raw = stages_csv.strip()
    if not raw:
        raise ValueError("--stages cannot be empty")
    if raw == "all":
        return list(VALID_STAGES)
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--stages must name at least one stage")
    unknown = [p for p in parts if p not in VALID_STAGES]
    if unknown:
        raise ValueError(
            f"unknown stage(s) {unknown}; expected 'all' or comma-separated subset of {list(VALID_STAGES)}"
        )
    if len(set(parts)) != len(parts):
        raise ValueError(f"duplicate stage(s) in --stages: {parts}")
    return parts


def resolve_nonce_seed(cli_seed: str | None, env: Mapping[str, str] | None = None) -> str:
    """Enforces an explicit non-empty CUTEAFD_BENCH_NONCE_SEED (CLI --nonce-seed or env)."""
    environ = os.environ if env is None else env
    raw = cli_seed if cli_seed is not None else environ.get("CUTEAFD_BENCH_NONCE_SEED")
    if raw is None or not raw.strip():
        raise ValueError(
            "explicit CUTEAFD_BENCH_NONCE_SEED is required for matched A/B qualification: "
            "pass --nonce-seed <seed> or export CUTEAFD_BENCH_NONCE_SEED=<seed>"
        )
    seed = raw.strip()
    if any(ch.isspace() for ch in seed):
        raise ValueError(f"CUTEAFD_BENCH_NONCE_SEED must not contain whitespace: {seed!r}")
    return seed


def derive_pair_seeds(base_seed: str, stage: str, repeats: int) -> list[str]:
    """Derives one deterministic explicit seed per matched pair (identical across both arms, distinct across pairs)."""
    if repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {repeats}")
    return [f"{base_seed}-{stage}-p{idx}" for idx in range(repeats)]


def validate_host_cache_bytes(value: str, *, require_enabled: bool = False) -> str:
    raw = value.strip()
    if raw != "auto" and not BYTE_SIZE_RE.fullmatch(raw):
        raise ValueError(f"HOST_CACHE_BYTES must be 'auto', '0', or a byte size (B/MB/GB/MiB/GiB), got {value!r}")
    if require_enabled and raw != "auto":
        num_match = re.match(r"[0-9.]+", raw)
        if num_match is None or float(num_match.group(0)) == 0.0:
            raise ValueError(f"g3-hostcache requires enabled HOST_CACHE_BYTES (cannot be zero, got {value!r})")
    return raw


def check_host_cache_placement_support(repo_root: Path = REPO_ROOT) -> tuple[bool, str]:
    """Verifies `scripts/lib/release-common.sh` recognizes `HOST_CACHE_PLACEMENT` (#473 dependency) via real bash."""
    release_common = repo_root / "scripts" / "lib" / "release-common.sh"
    if not release_common.is_file():
        return (
            False,
            f"missing launcher library {release_common}; cannot verify HOST_CACHE_PLACEMENT support (#473 dependency)",
        )
    try:
        proc = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1" && declare -F release_known_key >/dev/null && release_known_key HOST_CACHE_PLACEMENT',
                "_",
                str(release_common),
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return (
            False,
            f"failed to probe release_known_key() in {release_common} via bash ({type(exc).__name__}: {exc}); "
            "cannot verify HOST_CACHE_PLACEMENT support (#473 dependency)",
        )
    if proc.returncode != 0:
        stderr_tail = (proc.stderr or "").strip()[-200:]
        detail_suffix = f" ({stderr_tail})" if stderr_tail else ""
        return (
            False,
            f"HOST_CACHE_PLACEMENT is not recognized by release_known_key() in {release_common}{detail_suffix}; "
            "this checkout predates #473 (rebase onto or merge #473 before running G3 or G4 HOST_CACHE_PLACEMENT checks)",
        )
    return True, "ok"


def _match_refusal_pattern(lowered_output: str, pattern: RefusalPattern) -> str | None:
    if isinstance(pattern, str):
        return pattern if pattern.lower() in lowered_output else None
    parts = [p for p in pattern if p]
    if not parts:
        return None
    cursor = 0
    for part in parts:
        idx = lowered_output.find(part.lower(), cursor)
        if idx < 0:
            return None
        cursor = idx + len(part)
    return " ... ".join(parts)


def evaluate_fail_closed_output(
    returncode: int,
    combined_output: str,
    expected_patterns: Sequence[RefusalPattern],
    *,
    forbidden_patterns: Sequence[str] = FORBIDDEN_REFUSAL_ERROR_PATTERNS,
) -> dict[str, Any]:
    """Evaluates a G4 fail-closed command output against exact refusal patterns while rejecting unknown-key/CLI errors."""
    refused = returncode != 0
    lowered = combined_output.lower()
    forbidden_matched = next((pat for pat in forbidden_patterns if pat.lower() in lowered), None)
    matched_pattern: str | None = None
    for pat in expected_patterns:
        matched_pattern = _match_refusal_pattern(lowered, pat)
        if matched_pattern is not None:
            break
    passed = refused and forbidden_matched is None and bool(expected_patterns) and matched_pattern is not None
    return {
        "refused_fail_closed": refused,
        "matched_pattern": matched_pattern,
        "forbidden_error_matched": forbidden_matched,
        "passed": passed,
    }


def build_container_probe_command(
    *,
    host: str,
    rank: int,
    session_id: str,
    spark_image: str,
    probe_argv: Sequence[str],
    watchdog_seconds: int = 300,
) -> tuple[list[str], list[str]]:
    """Builds a containerized Spark probe command using `--gpus all` + InfiniBand + memlock hygiene."""
    safe_sess = re.sub(r"[^a-zA-Z0-9_.-]+", "-", session_id)
    cname = f"cuteafd-qual-{safe_sess}-r{rank}"
    docker_argv = [
        "timeout",
        "--signal=TERM",
        "--kill-after=5s",
        str(int(watchdog_seconds)),
        "docker",
        "run",
        "--rm",
        "--name",
        cname,
        "--gpus",
        "all",
        "--network",
        "host",
        "--ipc",
        "host",
        "--ulimit",
        "memlock=-1:-1",
        "--cap-add",
        "IPC_LOCK",
        "--device=/dev/infiniband",
        "-e",
        f"CUTEAFD_QUAL_SESSION_ID={session_id}",
        "-e",
        "RUST_LOG=info",
        spark_image,
        *probe_argv,
    ]
    launch = [*SSH_COMMON_OPTS, host, shlex.join(docker_argv)]
    cleanup = [
        *SSH_COMMON_OPTS,
        host,
        f"docker rm -f {shlex.quote(cname)} >/dev/null 2>&1 || true",
    ]
    return launch, cleanup


def _build_rdma_env_overrides(args: argparse.Namespace, topology: ClusterTopology) -> tuple[dict[str, Any], dict[str, str]]:
    """Collects optional RDMA overrides while keeping Spark GID auto-discovery unless explicitly pinned."""
    overrides: dict[str, Any] = {
        "rdma_device": args.rdma_device,
        "rdma_port": args.rdma_port,
        "gid_index": args.gid_index,
        "spark_rdma_device": args.spark_rdma_device,
        "spark_rdma_port": args.spark_rdma_port,
        "spark_gid_index": args.spark_gid_index,
        "spark_gid_auto_discover": args.spark_gid_index is None,
    }
    env: dict[str, str] = {}
    if args.verbs_host_device_map:
        env["CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP"] = args.verbs_host_device_map
        overrides["verbs_host_device_map"] = args.verbs_host_device_map
    if args.rdma_device:
        env["CUTEAFD_REMOTE_ARENA_RDMA_DEVICE"] = args.rdma_device
    if args.rdma_port is not None:
        env["CUTEAFD_REMOTE_ARENA_RDMA_PORT"] = str(args.rdma_port)
    if args.gid_index is not None:
        env["CUTEAFD_REMOTE_ARENA_GID_INDEX"] = str(args.gid_index)
    if args.spark_rdma_device:
        env["CUTEAFD_REMOTE_ARENA_SPARK_RDMA_DEVICE"] = args.spark_rdma_device
    if args.spark_rdma_port is not None:
        env["CUTEAFD_REMOTE_ARENA_SPARK_RDMA_PORT"] = str(args.spark_rdma_port)
    # Intentionally omit spark_gid_index env when unset so each Spark discovers its own IPv4 RoCEv2 GID.
    if args.spark_gid_index is not None:
        env["CUTEAFD_REMOTE_ARENA_SPARK_GID_INDEX"] = str(args.spark_gid_index)
    return overrides, env


def _make_launch_and_stop(
    *,
    repo_root: Path,
    config_path: str,
    wip_slot: str,
    topology: ClusterTopology,
    set_pairs: Sequence[tuple[str, str]],
    extra_env: Mapping[str, str],
    ready_timeout_s: float,
    explicit_instance_or_hosts: bool = False,
) -> tuple[list[str], list[str], dict[str, str], list[list[str]]]:
    launch_cmd = [
        str(repo_root / "run.sh"),
        "--config",
        config_path,
        "--wip",
        wip_slot,
        "--restart",
    ]
    if topology.model_id:
        launch_cmd += ["--set", f"MODEL_ID={topology.model_id}"]
    if topology.model_revision:
        launch_cmd += ["--set", f"MODEL_REVISION={topology.model_revision}"]
    if topology.instance:
        launch_cmd += ["--set", f"INSTANCE={topology.instance}"]
    if topology.spark_override_set_pairs:
        if len(topology.spark_hosts) != topology.spark_count or topology.spark_count > MAX_SPARK_SLOTS:
            raise ValueError(
                f"inconsistent Spark override topology: spark_count={topology.spark_count}, "
                f"len(spark_hosts)={len(topology.spark_hosts)}, max_slots={MAX_SPARK_SLOTS}"
            )
        for key, val in topology.spark_override_set_pairs:
            if not SPARK_OVERRIDE_KEY_RE.fullmatch(key):
                raise ValueError(f"unmappable Spark override key {key!r} for run.sh --set")
            launch_cmd += ["--set", f"{key}={val}"]
    for key, val in set_pairs:
        launch_cmd += ["--set", f"{key}={val}"]

    stop_cmd = [
        str(repo_root / "stop.sh"),
        "--config",
        config_path,
    ]
    fallback_cleanups: list[list[str]] = []
    if explicit_instance_or_hosts:
        coord = f"cuteafd-coordinator-{topology.instance}" if topology.instance else "cuteafd-coordinator"
        fallback_cleanups.append(["docker", "rm", "-f", coord])
        for host in topology.spark_hosts:
            worker = f"cuteafd-spark-expert-{host}-{topology.expert_port}"
            fallback_cleanups.append(
                [*SSH_COMMON_OPTS, host, f"docker rm -f {shlex.quote(worker)} >/dev/null 2>&1 || true"]
            )
    env = {
        "CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS": str(max(30, int(ready_timeout_s))),
        **extra_env,
    }
    return launch_cmd, stop_cmd, env, fallback_cleanups


def _append_option_value(argv: list[str], flag: str, value: Any) -> None:
    text = str(value)
    if text.startswith("-"):
        argv.append(f"{flag}={text}")
    else:
        argv.extend([flag, text])


def build_lease_self_argv(
    args: argparse.Namespace,
    *,
    config_path: Path,
    stages: Sequence[str],
    nonce_seed: str,
) -> list[str]:
    """Rebuilds the complete self-invocation argv for `lease_command` from every non-excluded parser option."""
    parser = build_parser()
    canonical_values: dict[str, Any] = {
        "config": str(config_path),
        "stages": ",".join(stages),
        "nonce_seed": nonce_seed,
    }
    argv: list[str] = ["python3", "scripts/bench/remote-arena-qual.py"]
    for action in parser._actions:
        if isinstance(action, argparse._HelpAction) or action.dest in LEASE_COMMAND_EXCLUDED_DESTS:
            continue
        if not action.option_strings:
            raise TypeError(f"unsupported positional parser action in lease_command builder: {action.dest!r}")
        flag = action.option_strings[0]
        val = (
            canonical_values[action.dest]
            if action.dest in canonical_values
            else getattr(args, action.dest, action.default)
        )
        if isinstance(action, argparse._StoreTrueAction):
            if val:
                argv.append(flag)
        elif isinstance(action, argparse._StoreFalseAction):
            if not val:
                argv.append(flag)
        elif isinstance(action, argparse._AppendAction):
            if val:
                for item in val:
                    _append_option_value(argv, flag, item)
        elif isinstance(action, argparse._StoreAction):
            if action.dest in LEASE_COMMAND_ALWAYS_EMIT_DESTS or action.required:
                if val is not None:
                    _append_option_value(argv, flag, val)
            elif val is not None and val != action.default:
                _append_option_value(argv, flag, val)
        else:
            raise TypeError(
                f"unsupported argparse action type {type(action).__name__} for {action.dest!r} "
                "in lease_command builder"
            )
    return argv


def build_qual_plan(
    args: argparse.Namespace,
    *,
    session_id: str,
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> QualPlan:
    """Validates all CLI inputs and constructs the complete deterministic qualification plan."""
    stages = parse_stages(args.stages)
    if args.engram_fill not in VALID_ENGRAM_FILLS:
        raise ValueError(f"--engram-fill must be one of {list(VALID_ENGRAM_FILLS)}, got {args.engram_fill!r}")
    if not args.wip or not WIP_SLOT_RE.fullmatch(args.wip):
        raise ValueError(f"--wip slot must match {WIP_SLOT_RE.pattern}, got {args.wip!r}")
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")
    if args.max_tokens < 1:
        raise ValueError(f"--max-tokens must be >= 1, got {args.max_tokens}")
    if args.g2_prompts < 1:
        raise ValueError(f"--g2-prompts must be >= 1, got {args.g2_prompts}")
    if args.g3_prefix_chars < 256:
        raise ValueError(f"--g3-prefix-chars must be >= 256, got {args.g3_prefix_chars}")
    if args.g3_eviction_fillers < 1:
        raise ValueError(f"--g3-eviction-fillers must be >= 1, got {args.g3_eviction_fillers}")
    if not (0.0 <= args.max_throttle_fraction <= 1.0):
        raise ValueError(f"--max-throttle-fraction must be in [0.0, 1.0], got {args.max_throttle_fraction}")
    if args.memory_leak_tolerance_bytes < 0:
        raise ValueError(f"--memory-leak-tolerance-bytes must be >= 0, got {args.memory_leak_tolerance_bytes}")
    if getattr(args, "live_fail_closed", False) and getattr(args, "dry_run_fail_closed", False):
        raise ValueError("--live-fail-closed and --dry-run-fail-closed are mutually exclusive")

    nonce_seed = resolve_nonce_seed(args.nonce_seed, env=env)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (repo_root / config_path).resolve()
    config = parse_config_file(config_path)
    topology = extract_topology(
        config_path,
        config,
        base_url_override=args.base_url,
        model_id_override=args.model_id,
        model_revision_override=args.model_revision,
        instance_override=args.instance,
        hosts_override=args.hosts,
        peer_ips_override=args.peer_ips,
    )

    host_cache_bytes = validate_host_cache_bytes(
        args.host_cache_bytes,
        require_enabled=("g3-hostcache" in stages),
    )

    rdma_overrides, rdma_env = _build_rdma_env_overrides(args, topology)
    engram_fill_modes = ["sparknest", "rdma"] if args.engram_fill == "both" else [args.engram_fill]
    interleave = not args.no_interleave
    explicit_override = (args.instance is not None) or (args.hosts is not None)

    pair_seeds: dict[str, list[str]] = {}
    g2_arms: list[ArmSpec] = []
    if "g2-engram" in stages:
        seeds = derive_pair_seeds(nonce_seed, "g2", args.repeats)
        pair_seeds["g2-engram"] = seeds
        for pair_idx, pseed in enumerate(seeds):
            baseline_cmd, baseline_stop, baseline_env, baseline_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=str(config_path),
                wip_slot=args.wip,
                topology=topology,
                set_pairs=[
                    ("ENGRAM_PLACEMENT", "local"),
                    ("ENGRAM_WARM", "off"),
                ],
                extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": pseed},
                ready_timeout_s=args.ready_timeout_s,
                explicit_instance_or_hosts=explicit_override,
            )
            baseline = ArmSpec(
                stage="g2-engram",
                pair_index=pair_idx,
                arm_id=f"g2-p{pair_idx}-local",
                role="baseline",
                label="ENGRAM_PLACEMENT=local",
                engram_placement="local",
                engram_fill=None,
                host_cache_placement=None,
                host_cache_bytes=None,
                nonce_seed=pseed,
                config_path=str(config_path),
                launch_command=baseline_cmd,
                stop_command=baseline_stop,
                launch_env=baseline_env,
                expected_spark_owners=[],
                fallback_cleanup_commands=baseline_fb,
            )
            candidates: list[ArmSpec] = []
            for fill_mode in engram_fill_modes:
                cand_extra = {**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": pseed}
                rdma_note: str | None = None
                if fill_mode == "rdma":
                    cand_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-rdma-fill"
                    if args.rdma_hf_home:
                        cand_extra["HF_HOME"] = str(Path(args.rdma_hf_home).expanduser())
                    else:
                        rdma_note = (
                            "CUTEAFD_SPARKNEST_RUN_DIR disabled; supply --rdma-hf-home pointing at a "
                            "non-SparkNest checkpoint mirror on real hardware to guarantee CoordinatorRdmaWrite"
                        )
                cand_cmd, cand_stop, cand_env, cand_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=str(config_path),
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=[
                        ("ENGRAM_PLACEMENT", "spark"),
                        ("ENGRAM_WARM", "off"),
                    ],
                    extra_env=cand_extra,
                    ready_timeout_s=args.ready_timeout_s,
                    explicit_instance_or_hosts=explicit_override,
                )
                candidates.append(
                    ArmSpec(
                        stage="g2-engram",
                        pair_index=pair_idx,
                        arm_id=f"g2-p{pair_idx}-spark-{fill_mode}",
                        role="candidate",
                        label=f"ENGRAM_PLACEMENT=spark ({fill_mode})",
                        engram_placement="spark",
                        engram_fill=fill_mode,
                        host_cache_placement=None,
                        host_cache_bytes=None,
                        nonce_seed=pseed,
                        config_path=str(config_path),
                        launch_command=cand_cmd,
                        stop_command=cand_stop,
                        launch_env=cand_env,
                        expected_spark_owners=[OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION],
                        fallback_cleanup_commands=cand_fb,
                        rdma_hf_home_note=rdma_note,
                    )
                )
            if interleave and pair_idx % 2 == 1:
                g2_arms.extend(candidates)
                g2_arms.append(baseline)
            else:
                g2_arms.append(baseline)
                g2_arms.extend(candidates)

    g3_arms: list[ArmSpec] = []
    if "g3-hostcache" in stages:
        seeds = derive_pair_seeds(nonce_seed, "g3", args.repeats)
        pair_seeds["g3-hostcache"] = seeds
        for pair_idx, pseed in enumerate(seeds):
            common_pairs: list[tuple[str, str]] = [("HOST_CACHE_BYTES", host_cache_bytes)]
            if args.g3_pool_tokens is not None:
                common_pairs.append(("POOL_TOKENS", str(args.g3_pool_tokens)))
            if args.g3_prefix_entries is not None:
                common_pairs.append(("PREFIX_CACHE_ENTRIES", str(args.g3_prefix_entries)))

            local_cmd, local_stop, local_env, local_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=str(config_path),
                wip_slot=args.wip,
                topology=topology,
                set_pairs=[("HOST_CACHE_PLACEMENT", "local"), *common_pairs],
                extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": pseed},
                ready_timeout_s=args.ready_timeout_s,
                explicit_instance_or_hosts=explicit_override,
            )
            local_arm = ArmSpec(
                stage="g3-hostcache",
                pair_index=pair_idx,
                arm_id=f"g3-p{pair_idx}-local",
                role="baseline",
                label="HOST_CACHE_PLACEMENT=local",
                engram_placement=None,
                engram_fill=None,
                host_cache_placement="local",
                host_cache_bytes=host_cache_bytes,
                nonce_seed=pseed,
                config_path=str(config_path),
                launch_command=local_cmd,
                stop_command=local_stop,
                launch_env=local_env,
                expected_spark_owners=[],
                fallback_cleanup_commands=local_fb,
            )
            spark_cmd, spark_stop, spark_env, spark_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=str(config_path),
                wip_slot=args.wip,
                topology=topology,
                set_pairs=[("HOST_CACHE_PLACEMENT", "spark"), *common_pairs],
                extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": pseed},
                ready_timeout_s=args.ready_timeout_s,
                explicit_instance_or_hosts=explicit_override,
            )
            spark_arm = ArmSpec(
                stage="g3-hostcache",
                pair_index=pair_idx,
                arm_id=f"g3-p{pair_idx}-spark",
                role="candidate",
                label="HOST_CACHE_PLACEMENT=spark",
                engram_placement=None,
                engram_fill=None,
                host_cache_placement="spark",
                host_cache_bytes=host_cache_bytes,
                nonce_seed=pseed,
                config_path=str(config_path),
                launch_command=spark_cmd,
                stop_command=spark_stop,
                launch_env=spark_env,
                expected_spark_owners=[OWNER_REMOTE_ARENA_KV, OWNER_REMOTE_ARENA_REGISTRATION],
                fallback_cleanup_commands=spark_fb,
            )
            if interleave and pair_idx % 2 == 1:
                g3_arms.extend([spark_arm, local_arm])
            else:
                g3_arms.extend([local_arm, spark_arm])

    g4_checks: list[FailClosedCheckSpec] = []
    if "g4-hygiene" in stages:
        run_sh = str(repo_root / "run.sh")
        base_dry = [run_sh, "--config", str(config_path), "--wip", args.wip, "--dry-run"]
        for key, val in topology.spark_override_set_pairs:
            base_dry += ["--set", f"{key}={val}"]
        # Default to --dry-run for missing-peer refusal checks so G4 never launches a real coordinator
        # just to assert refusal; opt into live daemon-side refusal checks via --live-fail-closed.
        live_peer_checks = bool(getattr(args, "live_fail_closed", False))
        peer_mode = "--restart" if live_peer_checks else "--dry-run"
        base_peer = [run_sh, "--config", str(config_path), "--wip", args.wip, peer_mode]
        if topology.instance:
            base_peer += ["--set", f"INSTANCE={topology.instance}"]
        spark_hosts_cleared = False
        for key, val in topology.spark_override_set_pairs:
            if key == "SPARK_COUNT":
                continue
            if key == "SPARK_HOSTS":
                spark_hosts_cleared = True
            base_peer += ["--set", f"{key}={val}"]
        if not spark_hosts_cleared and config.get("SPARK_HOSTS", "").strip():
            base_peer += ["--set", "SPARK_HOSTS="]
        g4_env = {"CUTEAFD_BENCH_NONCE_SEED": f"{nonce_seed}-g4"}
        g4_peer_env = {
            **g4_env,
            "CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS": "60",
        }
        g4_checks = [
            FailClosedCheckSpec(
                case_id="invalid_engram_placement",
                description="Invalid ENGRAM_PLACEMENT value fails closed before launch",
                command=[*base_dry, "--set", "ENGRAM_PLACEMENT=invalid_mode"],
                env=g4_env,
                expected_error_patterns=list(EXACT_REFUSAL_INVALID_ENGRAM_PLACEMENT),
                live_launch=False,
                requires_host_cache_placement=False,
            ),
            FailClosedCheckSpec(
                case_id="invalid_host_cache_placement",
                description="Invalid HOST_CACHE_PLACEMENT value fails closed before launch",
                command=[*base_dry, "--set", "HOST_CACHE_PLACEMENT=invalid_mode"],
                env=g4_env,
                expected_error_patterns=list(EXACT_REFUSAL_INVALID_HOST_CACHE_PLACEMENT),
                live_launch=False,
                requires_host_cache_placement=True,
            ),
            FailClosedCheckSpec(
                case_id="engram_spark_with_warm_on",
                description="ENGRAM_PLACEMENT=spark combined with ENGRAM_WARM=on fails closed",
                command=[*base_dry, "--set", "ENGRAM_PLACEMENT=spark", "--set", "ENGRAM_WARM=on"],
                env=g4_env,
                expected_error_patterns=list(EXACT_REFUSAL_ENGRAM_WARM_CONFLICT),
                live_launch=False,
                requires_host_cache_placement=False,
            ),
            FailClosedCheckSpec(
                case_id="engram_spark_missing_peers",
                description="ENGRAM_PLACEMENT=spark with SPARK_COUNT=0 (missing Spark peers) fails closed",
                command=[
                    *base_peer,
                    "--set",
                    "SPARK_COUNT=0",
                    "--set",
                    "VISION=off",
                    "--set",
                    "ENGRAM_PLACEMENT=spark",
                    "--set",
                    "ENGRAM_WARM=off",
                ],
                env=g4_peer_env,
                expected_error_patterns=list(EXACT_REFUSAL_ENGRAM_MISSING_PEERS),
                live_launch=live_peer_checks,
                requires_host_cache_placement=False,
            ),
            FailClosedCheckSpec(
                case_id="host_cache_spark_missing_peers",
                description="HOST_CACHE_PLACEMENT=spark with SPARK_COUNT=0 (missing Spark peers) fails closed",
                command=[
                    *base_peer,
                    "--set",
                    "SPARK_COUNT=0",
                    "--set",
                    "VISION=off",
                    "--set",
                    "HOST_CACHE_PLACEMENT=spark",
                    "--set",
                    f"HOST_CACHE_BYTES={host_cache_bytes}",
                ],
                env=g4_peer_env,
                expected_error_patterns=list(EXACT_REFUSAL_HOST_CACHE_MISSING_PEERS),
                live_launch=live_peer_checks,
                requires_host_cache_placement=True,
            ),
        ]

    container_probes: dict[str, list[str]] = {}
    container_cleanups: dict[str, list[str]] = {}
    if args.spark_image and topology.spark_hosts:
        for rank, host in enumerate(topology.spark_hosts):
            launch, cleanup = build_container_probe_command(
                host=host,
                rank=rank,
                session_id=session_id,
                spark_image=args.spark_image,
                probe_argv=["/opt/cuteafd/bin/cuteafd", "--version"],
            )
            container_probes[host] = launch
            container_cleanups[host] = cleanup

    required_locks = compute_required_locks(topology, args.locks)
    self_argv = build_lease_self_argv(
        args,
        config_path=config_path,
        stages=stages,
        nonce_seed=nonce_seed,
    )

    lease_command = (
        [
            "peerswarm",
            "resource",
            "exec",
            "--locks",
            ",".join(required_locks),
            "--max-run",
            "3600",
            "--",
            *self_argv,
        ]
        if required_locks
        else self_argv
    )

    git_sha, git_dirty = git_provenance(repo_root)
    hc_supported, hc_detail = check_host_cache_placement_support(repo_root)
    return QualPlan(
        schema_version=SCHEMA_VERSION,
        session_id=session_id,
        git_sha=git_sha,
        git_dirty=git_dirty,
        wip_slot=args.wip,
        stages=stages,
        engram_fill=args.engram_fill,
        engram_fill_modes=engram_fill_modes,
        repeats=args.repeats,
        interleave=interleave,
        nonce_seed=nonce_seed,
        pair_seeds=pair_seeds,
        topology=topology,
        locked_rdma_defaults=dict(LOCKED_RDMA_DEFAULTS),
        rdma_overrides=rdma_overrides,
        required_locks=required_locks,
        lease_command=lease_command,
        output_dir=str(args.output_dir),
        memory_endpoint=args.memory_endpoint,
        g2_arms=g2_arms,
        g3_arms=g3_arms,
        g4_checks=g4_checks,
        container_probe_commands=container_probes,
        container_probe_cleanups=container_cleanups,
        g2_prompt_count=args.g2_prompts,
        max_tokens=args.max_tokens,
        g3_prefix_chars=args.g3_prefix_chars,
        g3_eviction_fillers=args.g3_eviction_fillers,
        g3_pool_tokens=args.g3_pool_tokens,
        g3_prefix_entries=args.g3_prefix_entries,
        ready_timeout_s=args.ready_timeout_s,
        request_timeout_s=args.request_timeout_s,
        max_throttle_fraction=args.max_throttle_fraction,
        strict_zero_power_cap=args.strict_zero_power_cap,
        max_host_load_ratio=args.max_host_load_ratio,
        memory_leak_tolerance_bytes=args.memory_leak_tolerance_bytes,
        host_cache_placement_supported=hc_supported,
        host_cache_placement_detail=hc_detail,
    )


# ---------------------------------------------------------------------------
# Pure verification & analytics helpers (exactness, memory, thermal, hostcache)
# ---------------------------------------------------------------------------


def build_g2_prompts(pair_seed: str, count: int) -> list[dict[str, str]]:
    """Generates deterministic greedy prompts carrying explicit pair-seed nonces."""
    prompts: list[dict[str, str]] = []
    for idx in range(count):
        base_id, template = G2_PROMPT_TEMPLATES[idx % len(G2_PROMPT_TEMPLATES)]
        prompt_id = f"{base_id}_{idx}"
        nonce = hashlib.sha256(f"{pair_seed}:g2:{idx}:{base_id}".encode("utf-8")).hexdigest()[:16]
        text = f"[qual-nonce:{nonce}] {template}"
        prompts.append(
            {
                "id": prompt_id,
                "nonce": nonce,
                "prompt": text,
                "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
    return prompts


def build_g3_workload(pair_seed: str, prefix_chars: int, eviction_fillers: int) -> dict[str, Any]:
    """Builds a deterministic long target prefix + distinct eviction filler prompts."""
    target_nonce = hashlib.sha256(f"{pair_seed}:g3:target".encode("utf-8")).hexdigest()[:16]
    blocks: list[str] = [f"[g3-target:{target_nonce}] Technical specification reference dossier.\n"]
    section = 1
    while sum(len(b) for b in blocks) < prefix_chars:
        for para in G3_SYSTEM_DOC_PARAGRAPHS:
            blocks.append(para.format(idx=section))
        section += 1
    system_text = "\n\n".join(blocks)[:prefix_chars]
    user_text = (
        "Based strictly on the specification above, summarize the four core invariants "
        "(Storage Admission, Exact Prefix Restore, Congestion and Ordering, Telemetry Conservation) "
        "in four numbered sentences."
    )
    target_messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    target_hash = hashlib.sha256(json.dumps(target_messages, sort_keys=True).encode("utf-8")).hexdigest()

    fillers: list[dict[str, Any]] = []
    for idx in range(eviction_fillers):
        fnonce = hashlib.sha256(f"{pair_seed}:g3:filler:{idx}".encode("utf-8")).hexdigest()[:16]
        fblocks = [f"[g3-evict-filler-{idx}:{fnonce}] Independent cold eviction payload #{idx}.\n"]
        fsec = 1000 * (idx + 1)
        while sum(len(b) for b in fblocks) < prefix_chars:
            fblocks.append(
                f"Record {fsec} ({fnonce}): payload token stream block {fsec} carries distinct "
                f"unshared state for device KV pool pressure testing across eviction round {idx}."
            )
            fsec += 1
        fsystem = "\n\n".join(fblocks)[:prefix_chars]
        fmessages = [
            {"role": "system", "content": fsystem},
            {"role": "user", "content": f"Acknowledge cold filler #{idx} ({fnonce}) in one short sentence."},
        ]
        fillers.append(
            {
                "id": f"filler_{idx}",
                "nonce": fnonce,
                "messages": fmessages,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(fmessages, sort_keys=True).encode("utf-8")
                ).hexdigest(),
            }
        )
    return {
        "target": {
            "id": "target_prefix",
            "nonce": target_nonce,
            "messages": target_messages,
            "prompt_sha256": target_hash,
        },
        "fillers": fillers,
    }


def first_diff_index(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    for i in range(limit):
        if a[i] != b[i]:
            return i
    return limit


def compare_greedy_outputs(
    baseline_records: Sequence[Mapping[str, Any]],
    candidate_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compares matched greedy prompt outputs for exact prompt hash and bit-exact generated text/tokens."""
    base_by_id = {str(r["id"]): r for r in baseline_records}
    cand_by_id = {str(r["id"]): r for r in candidate_records}
    all_ids = sorted(set(base_by_id) | set(cand_by_id))
    prompt_mismatches: list[dict[str, Any]] = []
    output_mismatches: list[dict[str, Any]] = []

    if not all_ids:
        return {
            "prompts_checked": 0,
            "prompts_matched": False,
            "text_exact": False,
            "confounded": True,
            "confound_reason": "no_prompts_recorded",
            "prompt_mismatches": [],
            "output_mismatches": [],
        }

    for pid in all_ids:
        if pid not in base_by_id or pid not in cand_by_id:
            prompt_mismatches.append(
                {"id": pid, "reason": "missing_in_arm", "in_baseline": pid in base_by_id, "in_candidate": pid in cand_by_id}
            )
            continue
        b = base_by_id[pid]
        c = cand_by_id[pid]
        if b.get("prompt_sha256") != c.get("prompt_sha256"):
            prompt_mismatches.append(
                {
                    "id": pid,
                    "reason": "prompt_sha256_mismatch",
                    "baseline_sha256": b.get("prompt_sha256"),
                    "candidate_sha256": c.get("prompt_sha256"),
                }
            )
            continue

        for field_name in ("content", "reasoning_content"):
            bv = str(b.get(field_name) or "")
            cv = str(c.get(field_name) or "")
            if bv != cv:
                at = first_diff_index(bv, cv)
                output_mismatches.append(
                    {
                        "id": pid,
                        "field": field_name,
                        "first_diff_char": at,
                        "baseline_len": len(bv),
                        "candidate_len": len(cv),
                        "baseline_sha256": hashlib.sha256(bv.encode("utf-8")).hexdigest(),
                        "candidate_sha256": hashlib.sha256(cv.encode("utf-8")).hexdigest(),
                        "baseline_excerpt": bv[max(0, at - 24) : at + 48],
                        "candidate_excerpt": cv[max(0, at - 24) : at + 48],
                    }
                )

        if b.get("finish_reason") != c.get("finish_reason"):
            output_mismatches.append(
                {
                    "id": pid,
                    "field": "finish_reason",
                    "baseline": b.get("finish_reason"),
                    "candidate": c.get("finish_reason"),
                }
            )

        btoks = b.get("completion_tokens")
        ctoks = c.get("completion_tokens")
        if btoks != ctoks:
            output_mismatches.append(
                {
                    "id": pid,
                    "field": "completion_tokens",
                    "baseline": btoks,
                    "candidate": ctoks,
                }
            )

        if "token_ids" in b or "token_ids" in c:
            if b.get("token_ids") != c.get("token_ids"):
                output_mismatches.append(
                    {
                        "id": pid,
                        "field": "token_ids",
                        "baseline_len": len(b.get("token_ids") or []),
                        "candidate_len": len(c.get("token_ids") or []),
                    }
                )

    prompts_matched = len(prompt_mismatches) == 0
    text_exact = prompts_matched and len(output_mismatches) == 0
    confound_reason = None
    if not prompts_matched:
        confound_reason = "prompt_hash_mismatch"
    elif not text_exact:
        confound_reason = "generated_text_mismatch_not_like_for_like"

    return {
        "prompts_checked": len(all_ids),
        "prompts_matched": prompts_matched,
        "text_exact": text_exact,
        "confounded": not text_exact,
        "confound_reason": confound_reason,
        "prompt_mismatches": prompt_mismatches,
        "output_mismatches": output_mismatches,
    }


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _extract_memory_stages(payload: Mapping[str, Any]) -> tuple[list[tuple[str, list[dict[str, Any]]]], str]:
    """Normalizes `/v1/memory`, `/v1/stats` (`memory_reconciliation`), and `/console/memory` payloads.

    Returns ordered `(stage_name, devices)` pairs so violations in either `ready` or `first_request`
    are caught rather than shadowed.
    """
    if not isinstance(payload, Mapping):
        return [], "invalid_payload"

    # Case 1: `/console/memory` envelope {"stats": {"memory_reconciliation": ...}}
    stats_obj = payload.get("stats")
    if isinstance(stats_obj, Mapping) and isinstance(stats_obj.get("memory_reconciliation"), Mapping):
        payload = stats_obj

    # Case 2: `/v1/stats` or direct `memory_reconciliation` envelope
    mr = payload.get("memory_reconciliation")
    if isinstance(mr, Mapping):
        stages: list[tuple[str, list[dict[str, Any]]]] = []
        for stage_key in ("ready", "first_request"):
            stage = mr.get(stage_key)
            if isinstance(stage, Mapping) and isinstance(stage.get("devices"), list) and stage["devices"]:
                stages.append(
                    (stage_key, [d for d in stage["devices"] if isinstance(d, Mapping)])
                )
        if stages:
            return stages, "memory_reconciliation"
        return [], "memory_reconciliation.empty"

    # Case 3: direct `/v1/memory` payload with top-level `devices` and optional `spark_ranks`
    devices: list[dict[str, Any]] = []
    raw_devices = payload.get("devices")
    if isinstance(raw_devices, list):
        devices.extend(d for d in raw_devices if isinstance(d, Mapping))
    raw_sparks = payload.get("spark_ranks")
    if isinstance(raw_sparks, list):
        for s in raw_sparks:
            if isinstance(s, Mapping):
                row = dict(s)
                row.setdefault("kind", "spark")
                if "device" not in row and "rank" in row:
                    row["device"] = f"spark{row['rank']}"
                devices.append(row)
    if devices:
        return [("direct", devices)], "direct.devices"

    return [], "missing_devices"


def _extract_memory_devices(payload: Mapping[str, Any]) -> tuple[list[dict[str, Any]], str]:
    stages, source = _extract_memory_stages(payload)
    if not stages:
        return [], source
    return stages[-1][1], f"{source}.{stages[-1][0]}"


def _collect_spark_owner_entries(device_row: Mapping[str, Any]) -> list[tuple[str, int]]:
    """Extracts all pinned/host remote-arena owner (scope, bytes) entries for one Spark device row."""
    entries: list[tuple[str, int]] = []

    # Shipped CuteAFD reconciliation provenance path:
    # provenance.owner_ledger.runtime.detail.allocations[] -> {space, scope, bytes}
    prov = device_row.get("provenance")
    if isinstance(prov, Mapping):
        ledger = prov.get("owner_ledger")
        if isinstance(ledger, Mapping):
            runtime = ledger.get("runtime")
            if isinstance(runtime, Mapping):
                detail = runtime.get("detail")
                if isinstance(detail, Mapping) and isinstance(detail.get("allocations"), list):
                    for alloc in detail["allocations"]:
                        if isinstance(alloc, Mapping):
                            scope = alloc.get("scope")
                            nbytes = alloc.get("bytes")
                            if isinstance(scope, str) and _is_nonneg_int(nbytes):
                                entries.append((scope, int(nbytes)))

    # Direct `allocations` list on device row (e.g. direct `/v1/memory` format)
    direct_allocs = device_row.get("allocations")
    if isinstance(direct_allocs, list):
        for alloc in direct_allocs:
            if isinstance(alloc, Mapping):
                scope = alloc.get("scope") or alloc.get("owner") or alloc.get("name")
                nbytes = alloc.get("bytes")
                if isinstance(scope, str) and _is_nonneg_int(nbytes):
                    entries.append((scope, int(nbytes)))

    # Direct `pinned.scopes` dict or list on device row
    pinned = device_row.get("pinned")
    if isinstance(pinned, Mapping):
        scopes = pinned.get("scopes")
        if isinstance(scopes, Mapping):
            for scope, nbytes in scopes.items():
                if isinstance(scope, str) and _is_nonneg_int(nbytes):
                    entries.append((scope, int(nbytes)))
        elif isinstance(scopes, list):
            for item in scopes:
                if isinstance(item, Mapping):
                    scope = item.get("scope") or item.get("owner")
                    nbytes = item.get("bytes")
                    if isinstance(scope, str) and _is_nonneg_int(nbytes):
                        entries.append((scope, int(nbytes)))

    return entries


def audit_memory_ledger(
    payload: Mapping[str, Any],
    *,
    expected_spark_ranks: int = 0,
    require_owners: Sequence[str] = (),
) -> dict[str, Any]:
    """Validates `other_bytes == 0` on every device/stage and single-counted Spark remote-arena owners."""
    stages, source = _extract_memory_stages(payload)
    violations: list[str] = []
    device_other_bytes: dict[str, int | None] = {}
    spark_owners: dict[str, dict[str, list[int]]] = {}

    if not stages:
        violations.append(f"memory ledger has no device rows (source={source})")
        return {
            "ok": False,
            "source": source,
            "devices_checked": 0,
            "spark_ranks_checked": 0,
            "other_bytes_total": None,
            "device_other_bytes": {},
            "spark_owners": {},
            "pinned_tracked_bytes": None,
            "violations": violations,
        }

    total_other = 0
    devices_checked = 0
    multi_stage = len(stages) > 1
    for stage_name, devices in stages:
        for idx, row in enumerate(devices):
            devices_checked += 1
            dev_name = str(row.get("device") or f"device_{idx}")
            dev_key = f"{stage_name}:{dev_name}" if multi_stage else dev_name
            owners_obj = row.get("owners")
            other_val: Any = None
            if isinstance(owners_obj, Mapping) and "other_bytes" in owners_obj:
                other_val = owners_obj["other_bytes"]
            elif "other_bytes" in row:
                other_val = row["other_bytes"]

            if not _is_nonneg_int(other_val):
                device_other_bytes[dev_key] = None
                violations.append(f"{dev_key}: missing or invalid other_bytes ({other_val!r})")
            else:
                device_other_bytes[dev_key] = int(other_val)
                total_other += int(other_val)
                if int(other_val) != 0:
                    violations.append(f"{dev_key}: forbidden nonzero other_bytes={int(other_val)}")

            is_spark = dev_name.startswith("spark") or row.get("kind") == "spark" or row.get("rank") is not None
            if is_spark:
                raw_entries = _collect_spark_owner_entries(row)
                by_scope: dict[str, list[int]] = {}
                for scope, nbytes in raw_entries:
                    if scope.startswith("remote-arena/"):
                        by_scope.setdefault(scope, []).append(nbytes)
                # Prefer stage with populated allocations, or update from later stage if present.
                if dev_name not in spark_owners or by_scope:
                    spark_owners[dev_name] = by_scope

    # Also inspect optional top-level `pinned.scopes` if reported directly by `/v1/memory`
    pinned_tracked: int | None = None
    top_pinned = payload.get("pinned")
    if isinstance(top_pinned, Mapping) and _is_nonneg_int(top_pinned.get("tracked")):
        pinned_tracked = int(top_pinned["tracked"])

    if require_owners:
        if expected_spark_ranks > 0 and len(spark_owners) < expected_spark_ranks:
            violations.append(
                f"expected at least {expected_spark_ranks} Spark rank(s) in memory ledger, found {len(spark_owners)}"
            )
        if not spark_owners:
            violations.append(f"required Spark remote-arena owners {list(require_owners)} but found 0 Spark devices")
        for spark_dev, by_scope in sorted(spark_owners.items()):
            for req in require_owners:
                hits = by_scope.get(req, [])
                if len(hits) == 0:
                    violations.append(f"{spark_dev}: missing required Spark owner `{req}`")
                elif len(hits) > 1:
                    violations.append(
                        f"{spark_dev}: duplicate Spark owner `{req}` counted {len(hits)} times ({hits})"
                    )
                elif hits[0] <= 0:
                    violations.append(f"{spark_dev}: Spark owner `{req}` has non-positive bytes ({hits[0]})")

    return {
        "ok": len(violations) == 0,
        "source": source,
        "devices_checked": devices_checked,
        "spark_ranks_checked": len(spark_owners),
        "other_bytes_total": total_other if all(v is not None for v in device_other_bytes.values()) else None,
        "device_other_bytes": device_other_bytes,
        "spark_owners": spark_owners,
        "pinned_tracked_bytes": pinned_tracked,
        "violations": violations,
    }


def check_memory_leak(
    before_audit: Mapping[str, Any],
    after_audit: Mapping[str, Any],
    *,
    tolerance_bytes: int = 0,
) -> dict[str, Any]:
    """Verifies zero `other_bytes`, zero Spark RemoteArena growth/duplication, and bounded pinned RAM across requests."""
    violations: list[str] = []
    if not before_audit.get("ok"):
        violations.extend(f"before: {v}" for v in before_audit.get("violations", []))
    if not after_audit.get("ok"):
        violations.extend(f"after: {v}" for v in after_audit.get("violations", []))

    before_sparks = before_audit.get("spark_owners") or {}
    after_sparks = after_audit.get("spark_owners") or {}
    if set(before_sparks) != set(after_sparks):
        violations.append(
            f"Spark rank set changed across requests: before={sorted(before_sparks)} after={sorted(after_sparks)}"
        )
    for spark_dev in sorted(set(before_sparks) & set(after_sparks)):
        b_scopes = before_sparks[spark_dev]
        a_scopes = after_sparks[spark_dev]
        for scope in sorted(set(b_scopes) | set(a_scopes)):
            b_vals = b_scopes.get(scope, [])
            a_vals = a_scopes.get(scope, [])
            if b_vals != a_vals:
                violations.append(
                    f"{spark_dev}: `{scope}` drifted across requests (before={b_vals}, after={a_vals})"
                )

    b_pinned = before_audit.get("pinned_tracked_bytes")
    a_pinned = after_audit.get("pinned_tracked_bytes")
    pinned_delta: int | None = None
    if isinstance(b_pinned, int) and isinstance(a_pinned, int):
        pinned_delta = a_pinned - b_pinned
        if pinned_delta > tolerance_bytes:
            violations.append(
                f"pinned host tracked bytes grew by {pinned_delta} B (tolerance={tolerance_bytes} B)"
            )

    return {
        "ok": len(violations) == 0,
        "pinned_delta_bytes": pinned_delta,
        "violations": violations,
    }


def sample_host_load() -> dict[str, Any]:
    """Captures host load averages and CPU count for matched A/B confounding reporting."""
    cpus = os.cpu_count() or 1
    try:
        l1, l5, l15 = os.getloadavg()
        return {
            "loadavg_1m": round(l1, 3),
            "loadavg_5m": round(l5, 3),
            "loadavg_15m": round(l15, 3),
            "cpu_count": cpus,
            "load_per_cpu_1m": round(l1 / cpus, 4),
        }
    except OSError:
        return {
            "loadavg_1m": None,
            "loadavg_5m": None,
            "loadavg_15m": None,
            "cpu_count": cpus,
            "load_per_cpu_1m": None,
        }


def evaluate_thermal_window(
    thermal_payload: Mapping[str, Any] | None,
    *,
    max_throttle_fraction: float = 0.10,
    strict_zero_power_cap: bool = False,
    host_load: Mapping[str, Any] | None = None,
    max_host_load_ratio: float = 0.0,
    fetch_error: str | None = None,
) -> dict[str, Any]:
    """Evaluates `/v1/thermal?from=...&to=...` for thermal slowdown, power cap, coverage, and confounding."""
    reasons: list[str] = []
    gpu_summaries: list[dict[str, Any]] = []

    if not isinstance(thermal_payload, Mapping):
        missing_reasons = ["thermal_payload_missing"]
        if fetch_error:
            missing_reasons.append(f"thermal_fetch_error({fetch_error})")
        out: dict[str, Any] = {
            "available": False,
            "confounded": True,
            "reasons": missing_reasons,
            "seconds": None,
            "gpus": [],
            "host_load": dict(host_load) if host_load else None,
        }
        if fetch_error:
            out["fetch_error"] = fetch_error
        return out

    available = thermal_payload.get("available")
    if available is False:
        reasons.append("thermal_sampler_unavailable")

    window = thermal_payload.get("window")
    if not isinstance(window, Mapping):
        # Accept passing the window dict directly in unit tests.
        if "gpus" in thermal_payload and ("seconds" in thermal_payload or "from_s" in thermal_payload):
            window = thermal_payload
        else:
            reasons.append("thermal_window_missing")
            return {
                "available": bool(available),
                "confounded": True,
                "reasons": reasons,
                "seconds": None,
                "gpus": [],
                "host_load": dict(host_load) if host_load else None,
            }

    seconds = window.get("seconds")
    window_s = float(seconds) if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) else 0.0
    gpus = window.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        reasons.append("thermal_window_has_no_gpus")

    for gpu in (gpus if isinstance(gpus, list) else []):
        if not isinstance(gpu, Mapping):
            continue
        idx = gpu.get("index")
        uuid = gpu.get("uuid")
        interval = gpu.get("interval") if isinstance(gpu.get("interval"), Mapping) else {}
        throttle_s = interval.get("throttle_s") if isinstance(interval.get("throttle_s"), Mapping) else gpu.get("throttle_s")
        covered_s = interval.get("covered_s", gpu.get("covered_s"))
        reason_covered_s = interval.get("reason_covered_s", covered_s)

        sw_power_cap = 0.0
        sw_thermal = 0.0
        hw_thermal = 0.0
        hw_power_brake = 0.0
        any_throttle = 0.0
        throttle_unknown = False

        if not isinstance(throttle_s, Mapping):
            throttle_unknown = True
            reasons.append(f"gpu{idx}:throttle_reasons_unknown")
        else:
            sw_power_cap = float(throttle_s.get("sw_power_cap") or 0.0)
            sw_thermal = float(throttle_s.get("sw_thermal") or 0.0)
            hw_thermal = float(throttle_s.get("hw_thermal") or 0.0)
            hw_power_brake = float(throttle_s.get("hw_power_brake") or 0.0)
            any_throttle = float(
                throttle_s.get("any")
                if throttle_s.get("any") is not None
                else max(sw_power_cap, sw_thermal, hw_thermal, hw_power_brake)
            )

        if isinstance(covered_s, (int, float)) and isinstance(reason_covered_s, (int, float)):
            if covered_s > 0 and reason_covered_s + 1e-6 < covered_s:
                throttle_unknown = True
                reasons.append(f"gpu{idx}:incomplete_reason_coverage({reason_covered_s:.3f}s/{covered_s:.3f}s)")

        thermal_slowdown_s = sw_thermal + hw_thermal
        power_cap_s = sw_power_cap + hw_power_brake
        denom = float(covered_s) if isinstance(covered_s, (int, float)) and covered_s > 0 else window_s
        throttle_frac = (any_throttle / denom) if denom > 0 else 0.0

        if thermal_slowdown_s > 0.0:
            reasons.append(f"gpu{idx}:thermal_slowdown({thermal_slowdown_s:.3f}s)")
        if hw_power_brake > 0.0:
            reasons.append(f"gpu{idx}:hw_power_brake({hw_power_brake:.3f}s)")
        if strict_zero_power_cap and sw_power_cap > 0.0:
            reasons.append(f"gpu{idx}:sw_power_cap({sw_power_cap:.3f}s)")
        elif not throttle_unknown and throttle_frac >= max_throttle_fraction and any_throttle > 0.0:
            reasons.append(
                f"gpu{idx}:throttle_fraction({throttle_frac:.3f}>={max_throttle_fraction:.3f})"
            )

        busy = gpu.get("busy") if isinstance(gpu.get("busy"), Mapping) else {}
        sm_clock = gpu.get("sm_clock_mhz") if isinstance(gpu.get("sm_clock_mhz"), Mapping) else {}
        temp = gpu.get("temperature_c") if isinstance(gpu.get("temperature_c"), Mapping) else {}
        margin = gpu.get("tlimit_margin_c") if isinstance(gpu.get("tlimit_margin_c"), Mapping) else {}
        power = gpu.get("power_w") if isinstance(gpu.get("power_w"), Mapping) else {}
        plim = gpu.get("power_limit_w") if isinstance(gpu.get("power_limit_w"), Mapping) else {}

        gpu_summaries.append(
            {
                "index": idx,
                "uuid": uuid,
                "pci_bus_id": gpu.get("pci_bus_id"),
                "samples": gpu.get("samples"),
                "covered_s": covered_s,
                "reason_covered_s": reason_covered_s,
                "sw_power_cap_s": round(sw_power_cap, 3),
                "thermal_slowdown_s": round(thermal_slowdown_s, 3),
                "hw_power_brake_s": round(hw_power_brake, 3),
                "power_cap_s": round(power_cap_s, 3),
                "throttle_any_s": round(any_throttle, 3),
                "throttle_fraction": round(throttle_frac, 4),
                "busy_sm_clock_mean_mhz": busy.get("sm_clock_mean_mhz") or sm_clock.get("mean"),
                "busy_sm_clock_min_mhz": busy.get("sm_clock_min_mhz") or sm_clock.get("min"),
                "max_temperature_c": temp.get("max"),
                "min_tlimit_headroom_c": margin.get("min"),
                "power_mean_w": power.get("mean"),
                "power_limit_mean_w": plim.get("mean") or interval.get("power_limit_mean_w"),
            }
        )

    if host_load and max_host_load_ratio > 0.0:
        ratio = host_load.get("load_per_cpu_1m")
        if isinstance(ratio, (int, float)) and ratio > max_host_load_ratio:
            reasons.append(f"host_load_per_cpu({ratio:.2f}>{max_host_load_ratio:.2f})")

    return {
        "available": available is not False,
        "confounded": len(reasons) > 0,
        "reasons": reasons,
        "seconds": round(window_s, 3),
        "governor_name": window.get("governor_name"),
        "gpus": gpu_summaries,
        "host_load": dict(host_load) if host_load else None,
    }


def compute_hostcache_metrics(
    before_stats: Mapping[str, Any],
    after_stats: Mapping[str, Any],
) -> dict[str, Any]:
    """Computes HostCache spill/restore deltas, latency, effective GB/s, and idle page conservation."""
    b_hc = before_stats.get("host_cache") if isinstance(before_stats.get("host_cache"), Mapping) else {}
    a_hc = after_stats.get("host_cache") if isinstance(after_stats.get("host_cache"), Mapping) else {}
    a_pc = after_stats.get("prefix_cache") if isinstance(after_stats.get("prefix_cache"), Mapping) else {}

    def delta(key: str) -> int:
        bv = int(b_hc.get(key) or 0)
        av = int(a_hc.get(key) or 0)
        return av - bv

    stores_completed = delta("stores_completed")
    store_bytes = delta("store_bytes")
    store_latency_ns = delta("store_latency_sum_ns")
    stores_failed = delta("stores_failed")
    store_drain_timeouts = delta("store_drain_timeouts")
    device_evictions = delta("device_evictions")

    host_hits = delta("host_hits")
    restores = delta("restores")
    restore_bytes = delta("restore_bytes")
    restore_latency_ns = delta("restore_latency_sum_ns")
    restore_failures = delta("restore_failures")
    restore_timeouts = delta("restore_timeouts")

    spill_mean_ms = (store_latency_ns / stores_completed / 1e6) if stores_completed > 0 else None
    spill_gbps = (store_bytes / store_latency_ns) if store_latency_ns > 0 else None  # B/ns == GB/s (decimal 1e9)
    restore_mean_ms = (restore_latency_ns / restores / 1e6) if restores > 0 else None
    restore_gbps = (restore_bytes / restore_latency_ns) if restore_latency_ns > 0 else None

    violations: list[str] = []
    if not a_hc:
        violations.append("missing host_cache telemetry in /v1/stats")
    if stores_completed <= 0 or store_bytes <= 0:
        violations.append(
            f"expected nonzero host-tier spill (stores_completed={stores_completed}, store_bytes={store_bytes})"
        )
    if restores <= 0 or restore_bytes <= 0 or host_hits <= 0:
        violations.append(
            f"expected nonzero host-tier restore (restores={restores}, restore_bytes={restore_bytes}, host_hits={host_hits})"
        )
    if stores_failed != 0:
        violations.append(f"nonzero host stores_failed={stores_failed}")
    if store_drain_timeouts != 0:
        violations.append(f"nonzero host store_drain_timeouts={store_drain_timeouts}")
    if restore_failures != 0:
        violations.append(f"nonzero host restore_failures={restore_failures}")
    if restore_timeouts != 0:
        violations.append(f"nonzero host restore_timeouts={restore_timeouts}")

    pages_conserved: bool | None = None
    if all(k in a_pc for k in ("pages", "pages_free", "pages_retained")):
        pages_conserved = (int(a_pc["pages"]) - int(a_pc["pages_free"])) == int(a_pc["pages_retained"])
        if not pages_conserved:
            violations.append(
                f"idle prefix_cache pages leaked: pages={a_pc['pages']} "
                f"pages_free={a_pc['pages_free']} pages_retained={a_pc['pages_retained']}"
            )

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "stores_completed": stores_completed,
        "store_bytes": store_bytes,
        "store_latency_sum_ns": store_latency_ns,
        "spill_mean_ms": round(spill_mean_ms, 3) if spill_mean_ms is not None else None,
        "spill_gbps": round(spill_gbps, 3) if spill_gbps is not None else None,
        "stores_failed": stores_failed,
        "store_drain_timeouts": store_drain_timeouts,
        "device_evictions": device_evictions,
        "host_hits": host_hits,
        "restores": restores,
        "restore_bytes": restore_bytes,
        "restore_latency_sum_ns": restore_latency_ns,
        "restore_mean_ms": round(restore_mean_ms, 3) if restore_mean_ms is not None else None,
        "restore_gbps": round(restore_gbps, 3) if restore_gbps is not None else None,
        "restore_failures": restore_failures,
        "restore_timeouts": restore_timeouts,
        "resident_snapshots": a_hc.get("resident_snapshots"),
        "bytes_used": a_hc.get("bytes_used"),
        "quota_bytes": a_hc.get("quota_bytes"),
        "pages_conserved": pages_conserved,
    }


def summarize_prompt_timings(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Computes aggregate prefill/decode throughput and median latencies across greedy prompts."""
    if not records:
        return {
            "prompt_count": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "median_ttft_s": None,
            "median_decode_s": None,
            "median_total_s": None,
            "prefill_tok_s": None,
            "decode_tok_s": None,
        }
    ttfts = [float(r["ttft_s"]) for r in records if isinstance(r.get("ttft_s"), (int, float)) and r["ttft_s"] > 0]
    decodes = [float(r["decode_s"]) for r in records if isinstance(r.get("decode_s"), (int, float)) and r["decode_s"] > 0]
    totals = [float(r["total_s"]) for r in records if isinstance(r.get("total_s"), (int, float)) and r["total_s"] > 0]

    sum_ptok = sum(int(r.get("prompt_tokens") or 0) for r in records)
    sum_ctok = sum(int(r.get("completion_tokens") or 0) for r in records)
    sum_decode_tok = sum(max(int(r.get("completion_tokens") or 0) - 1, 0) for r in records)
    sum_ttft = sum(ttfts)
    sum_decode = sum(decodes)

    # If single-token outputs only, fall back to completion_tokens / decode_s when positive.
    if sum_decode_tok == 0 and sum_ctok > 0:
        sum_decode_tok = sum_ctok

    return {
        "prompt_count": len(records),
        "total_prompt_tokens": sum_ptok,
        "total_completion_tokens": sum_ctok,
        "median_ttft_s": round(statistics.median(ttfts), 4) if ttfts else None,
        "median_decode_s": round(statistics.median(decodes), 4) if decodes else None,
        "median_total_s": round(statistics.median(totals), 4) if totals else None,
        "prefill_tok_s": round(sum_ptok / sum_ttft, 2) if sum_ttft > 0 and sum_ptok > 0 else None,
        "decode_tok_s": round(sum_decode_tok / sum_decode, 2) if sum_decode > 0 and sum_decode_tok > 0 else None,
    }


def _safe_ratio(num: Any, den: Any) -> float | None:
    if (
        isinstance(num, (int, float))
        and isinstance(den, (int, float))
        and not isinstance(num, bool)
        and not isinstance(den, bool)
        and math.isfinite(num)
        and math.isfinite(den)
        and den > 0
    ):
        return round(float(num) / float(den), 4)
    return None


def compute_paired_ratios(
    baseline_summary: Mapping[str, Any],
    candidate_summary: Mapping[str, Any],
) -> dict[str, Any]:
    """Computes explicit `candidate / baseline` (`spark / local`) performance ratios."""
    return {
        "direction": "candidate / baseline (spark / local)",
        "interpretation": {
            "tok_s_ratio": "> 1.0 means spark faster",
            "latency_ratio": "< 1.0 means spark lower latency",
        },
        "decode_tok_s_ratio": _safe_ratio(candidate_summary.get("decode_tok_s"), baseline_summary.get("decode_tok_s")),
        "prefill_tok_s_ratio": _safe_ratio(candidate_summary.get("prefill_tok_s"), baseline_summary.get("prefill_tok_s")),
        "median_ttft_ratio": _safe_ratio(candidate_summary.get("median_ttft_s"), baseline_summary.get("median_ttft_s")),
        "median_decode_latency_ratio": _safe_ratio(
            candidate_summary.get("median_decode_s"), baseline_summary.get("median_decode_s")
        ),
    }


# ---------------------------------------------------------------------------
# HTTP client & deployment / teardown management
# ---------------------------------------------------------------------------


def read_api_key(
    cli_api_key_file: str | None = None,
    config_api_key_file: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Loads bearer API key from file or env; never logged or persisted."""
    environ = os.environ if env is None else env
    for candidate in (cli_api_key_file, environ.get("CUTEAFD_API_KEY_FILE"), config_api_key_file):
        if candidate and Path(candidate).expanduser().is_file():
            return Path(candidate).expanduser().read_text(encoding="utf-8").strip()
    return environ.get("CUTEAFD_API_KEY", "").strip()


class ServeHttpClient:
    """Stdlib-only HTTP client for CuteAFD serving endpoints (/health, /v1/models, /v1/stats, /v1/memory, /v1/thermal, /v1/chat/completions)."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        memory_endpoint: str = "/v1/memory",
        console_secret_file: str | None = None,
        request_timeout_s: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.memory_endpoint = memory_endpoint
        self.console_secret_file = console_secret_file
        self.request_timeout_s = request_timeout_s
        self._console_cookie: str | None = None

    def _headers(self, *, content_type: str | None = None, cookie: str | None = None) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.api_key:
            hdrs["Authorization"] = f"Bearer {self.api_key}"
        if content_type:
            hdrs["Content-Type"] = content_type
        if cookie:
            hdrs["Cookie"] = cookie
        return hdrs

    def get_json(self, path: str, *, timeout: float = 30.0, cookie: str | None = None) -> dict[str, Any]:
        req = urllib.request.Request(self.base_url + path, headers=self._headers(cookie=cookie))
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def wait_ready(self, timeout_s: float = 900.0, poll_interval_s: float = 1.0) -> None:
        deadline = time.monotonic() + timeout_s
        last_err: str = "no response"
        while time.monotonic() < deadline:
            try:
                req = urllib.request.Request(self.base_url + "/health", headers=self._headers())
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    if resp.status == 200:
                        return
                    last_err = f"HTTP {resp.status}"
            except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
                last_err = str(exc)
            time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
        raise TimeoutError(f"server at {self.base_url}/health did not become ready within {timeout_s:.1f}s ({last_err})")

    def get_model_id(self) -> str:
        data = self.get_json("/v1/models", timeout=30.0)
        models = data.get("data") or []
        if not models or not isinstance(models[0], Mapping) or not models[0].get("id"):
            raise RuntimeError(f"/v1/models returned no model ID: {data!r}")
        return str(models[0]["id"])

    def get_stats(self) -> dict[str, Any]:
        return self.get_json("/v1/stats", timeout=30.0)

    def get_thermal(self, *, from_s: float | None = None, to_s: float | None = None) -> dict[str, Any]:
        path = "/v1/thermal"
        if from_s is not None:
            params = {"from": f"{from_s:.6f}"}
            if to_s is not None:
                params["to"] = f"{to_s:.6f}"
            path = f"{path}?{urllib.parse.urlencode(params)}"
        return self.get_json(path, timeout=30.0)

    def _unlock_console_cookie(self) -> str | None:
        if self._console_cookie:
            return self._console_cookie
        if not self.console_secret_file:
            return None
        path = Path(self.console_secret_file).expanduser()
        if not path.is_file():
            return None
        token = path.read_text(encoding="utf-8").strip()
        if not token:
            return None
        url = f"{self.base_url}/console/unlock?{urllib.parse.urlencode({'token': token})}"
        req = urllib.request.Request(url, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=10.0) as resp:
                raw_cookie = resp.headers.get("Set-Cookie") or ""
                if raw_cookie:
                    self._console_cookie = raw_cookie.split(";", 1)[0].strip()
                    return self._console_cookie
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            return None
        return None

    def get_memory_snapshot(self) -> dict[str, Any]:
        """Reads `/v1/memory` (configured memory endpoint), falling back cleanly to `/v1/stats` or `/console/memory`."""
        try:
            data = self.get_json(self.memory_endpoint, timeout=30.0)
            devices, _ = _extract_memory_devices(data)
            if devices:
                return data
        except urllib.error.HTTPError as exc:
            if exc.code not in (401, 404, 405):
                raise
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            raise

        stats = self.get_stats()
        devices, _ = _extract_memory_devices(stats)
        if devices:
            return stats

        cookie = self._unlock_console_cookie()
        if cookie:
            return self.get_json("/console/memory", timeout=30.0, cookie=cookie)
        return stats

    def chat_completion_greedy(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int,
    ) -> dict[str, Any]:
        """Executes one deterministic greedy completion (streaming SSE with plain-JSON fallback)."""
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "min_p": 0.0,
            "max_tokens": int(max_tokens),
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(content_type="application/json"),
            method="POST",
        )
        t_start = time.monotonic()
        t_first: float | None = None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        usage: dict[str, Any] = {}
        token_ids: list[int] | None = None

        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "application/json" in ctype:
                body = json.loads(resp.read().decode("utf-8"))
                t_end = time.monotonic()
                choice = (body.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or "")
                finish_reason = choice.get("finish_reason")
                usage = dict(body.get("usage") or {})
                if isinstance(choice.get("token_ids"), list):
                    token_ids = list(choice["token_ids"])
                total_s = max(t_end - t_start, 1e-9)
                ttft_s = float(body.get("ttft_s", total_s * 0.5))
                decode_s = float(body.get("decode_s", max(total_s - ttft_s, 1e-9)))
            else:
                for raw_line in resp:
                    if not raw_line.startswith(b"data: "):
                        continue
                    chunk = raw_line[6:].strip()
                    if chunk == b"[DONE]":
                        break
                    event = json.loads(chunk.decode("utf-8"))
                    if event.get("error"):
                        raise RuntimeError(f"SSE stream error: {event['error']}")
                    if isinstance(event.get("usage"), Mapping):
                        usage = dict(event["usage"])
                    for choice in event.get("choices") or ():
                        delta = choice.get("delta") or {}
                        rc = delta.get("reasoning_content")
                        ct = delta.get("content")
                        if (rc or ct) and t_first is None:
                            t_first = time.monotonic()
                        if rc:
                            reasoning_parts.append(str(rc))
                        if ct:
                            content_parts.append(str(ct))
                        if choice.get("finish_reason"):
                            finish_reason = str(choice["finish_reason"])
                        if isinstance(choice.get("token_ids"), list):
                            token_ids = (token_ids or []) + list(choice["token_ids"])
                t_end = time.monotonic()
                content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
                total_s = max(t_end - t_start, 1e-9)
                ttft_s = max((t_first - t_start) if t_first is not None else total_s, 1e-9)
                decode_s = max((t_end - t_first) if t_first is not None else total_s, 1e-9)

        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        hit_tokens = int(usage.get("prompt_cache_hit_tokens") or 0)
        rec: dict[str, Any] = {
            "content": content,
            "reasoning_content": reasoning,
            "finish_reason": finish_reason,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_cache_hit_tokens": hit_tokens,
            "ttft_s": round(ttft_s, 6),
            "decode_s": round(decode_s, 6),
            "total_s": round(total_s, 6),
        }
        if token_ids is not None:
            rec["token_ids"] = token_ids
        return rec


def safe_get_thermal(
    client: ServeHttpClient,
    *,
    from_s: float | None = None,
    to_s: float | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Guarded `/v1/thermal` fetch returning `(None, error)` so transport/HTTP/JSON errors map cleanly to CONFOUNDED."""
    try:
        payload = client.get_thermal(from_s=from_s, to_s=to_s)
    except (
        urllib.error.HTTPError,
        urllib.error.URLError,
        http.client.HTTPException,
        TimeoutError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(payload, Mapping):
        return None, f"TypeError: expected JSON object from /v1/thermal, got {type(payload).__name__}"
    return dict(payload), None


def _decode_proc_stream(data: str | bytes | None) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def _format_timeout_output(exc: subprocess.TimeoutExpired) -> str:
    return (_decode_proc_stream(exc.stderr) + "\n" + _decode_proc_stream(exc.stdout)).strip()


def _format_stage_exception(
    stage: str,
    exc: BaseException,
    *,
    teardown_events: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2000:]
    events = list(teardown_events) if teardown_events is not None else []
    return {
        "stage": stage,
        "verdict": "FAIL",
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": tb_tail,
        },
        "teardown_events": events,
        "teardown_ok": all(ev.get("ok", False) for ev in events),
    }


class TeardownTracker:
    """Tracks every started local/Spark deployment and guarantees clean teardown in `finally:`."""

    def __init__(
        self,
        run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self._run = run_subprocess
        self._stop_commands: list[tuple[str, list[str]]] = []
        self._seen_keys: set[tuple[str, ...]] = set()
        self.events: list[dict[str, Any]] = []

    def register_stop(self, label: str, command: Sequence[str]) -> None:
        key = tuple(command)
        if key not in self._seen_keys:
            self._seen_keys.add(key)
            self._stop_commands.append((label, list(command)))

    def teardown_all(self, *, timeout_s: float = 120.0) -> list[dict[str, Any]]:
        """Executes every registered stop/cleanup command in LIFO order, never aborting on a single failure."""
        results: list[dict[str, Any]] = []
        while self._stop_commands:
            label, cmd = self._stop_commands.pop()
            self._seen_keys.discard(tuple(cmd))
            started = time.monotonic()
            try:
                proc = self._run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    check=False,
                )
                entry = {
                    "label": label,
                    "command": cmd,
                    "returncode": proc.returncode,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "ok": proc.returncode == 0,
                }
                if proc.returncode != 0:
                    entry["stderr_tail"] = (proc.stderr or "")[-400:]
            except (OSError, subprocess.SubprocessError) as exc:
                entry = {
                    "label": label,
                    "command": cmd,
                    "returncode": -1,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(entry)
            self.events.append(entry)
        return results


def query_gpu_inventory(
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[dict[str, Any]]:
    """Queries local GPU UUIDs, product names, persistence/power mode, and power caps via nvidia-smi."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,pci.bus_id,persistence_mode,power.limit,pstate",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = run_subprocess(cmd, capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.SubprocessError):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    gpus: list[dict[str, Any]] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        gpus.append(
            {
                "index": int(parts[0]) if parts[0].isdigit() else parts[0],
                "uuid": parts[1],
                "name": parts[2],
                "pci_bus_id": parts[3],
                "persistence_mode": parts[4],
                "power_limit_w": float(parts[5]) if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[5]) else parts[5],
                "pstate": parts[6],
            }
        )
    return gpus


def verify_post_run_idle(
    topology: ClusterTopology,
    *,
    session_id: str,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Verifies zero leftover local/Spark CuteAFD serving containers and zero lingering GPU compute apps."""
    coord_name = f"cuteafd-coordinator-{topology.instance}" if topology.instance else "cuteafd-coordinator"
    safe_sess = re.sub(r"[^a-zA-Z0-9_.-]+", "-", session_id)
    local_leftovers: list[str] = []
    local_docker_ok = True
    try:
        proc = run_subprocess(
            ["docker", "ps", "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            for name in proc.stdout.splitlines():
                cname = name.strip()
                if cname == coord_name or cname.startswith(f"cuteafd-qual-{safe_sess}"):
                    local_leftovers.append(cname)
        else:
            local_docker_ok = False
    except (OSError, subprocess.SubprocessError):
        local_docker_ok = False

    spark_leftovers: dict[str, list[str]] = {}
    spark_check_errors: dict[str, str] = {}
    for host in topology.spark_hosts:
        prefix = f"cuteafd-spark-expert-{host}-{topology.expert_port}"
        try:
            proc = run_subprocess(
                [*SSH_COMMON_OPTS, host, "docker ps --format '{{.Names}}'"],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
            if proc.returncode == 0:
                found = [
                    line.strip()
                    for line in proc.stdout.splitlines()
                    if line.strip() == prefix or line.strip().startswith(f"cuteafd-qual-{safe_sess}")
                ]
                spark_leftovers[host] = found
            else:
                spark_check_errors[host] = f"rc={proc.returncode}"
                spark_leftovers[host] = []
        except (OSError, subprocess.SubprocessError) as exc:
            spark_check_errors[host] = f"{type(exc).__name__}: {exc}"
            spark_leftovers[host] = []

    gpu_compute_apps: list[str] = []
    gpu_idle_checked = True
    try:
        proc = run_subprocess(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                txt = line.strip()
                if txt and "cuteafd" in txt.lower():
                    gpu_compute_apps.append(txt)
        else:
            gpu_idle_checked = False
    except (OSError, subprocess.SubprocessError):
        gpu_idle_checked = False

    clean = (
        local_docker_ok
        and not local_leftovers
        and not spark_check_errors
        and all(not v for v in spark_leftovers.values())
        and gpu_idle_checked
        and not gpu_compute_apps
    )
    return {
        "clean": clean,
        "local_docker_ok": local_docker_ok,
        "local_leftover_containers": local_leftovers,
        "spark_leftover_containers": spark_leftovers,
        "spark_check_errors": spark_check_errors,
        "gpu_idle_checked": gpu_idle_checked,
        "gpu_leftover_cuteafd_apps": gpu_compute_apps,
    }


# ---------------------------------------------------------------------------
# Stage execution runners (G2, G3, G4)
# ---------------------------------------------------------------------------


def _launch_arm(
    arm: ArmSpec,
    tracker: TeardownTracker,
    client: ServeHttpClient,
    *,
    ready_timeout_s: float,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> float:
    """Stops prior state, launches one arm, registers unconditional teardown, and waits for /health."""
    # Pre-clean before arm start so arms never inherit stale containers.
    try:
        run_subprocess(
            arm.stop_command,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        tail = _format_timeout_output(exc)[-1000:]
        raise RuntimeError(
            f"arm {arm.arm_id} pre-launch stop timed out after {exc.timeout}s"
            + (f": {tail}" if tail else "")
        ) from exc
    tracker.register_stop(f"stop:{arm.arm_id}", arm.stop_command)
    for idx, fb_cmd in enumerate(arm.fallback_cleanup_commands):
        tracker.register_stop(f"fallback-cleanup:{arm.arm_id}:{idx}", fb_cmd)
    merged_env = {**os.environ, **arm.launch_env}
    started = time.monotonic()
    try:
        proc = run_subprocess(
            arm.launch_command,
            env=merged_env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=max(120.0, ready_timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        tail = _format_timeout_output(exc)[-1000:]
        raise RuntimeError(
            f"arm {arm.arm_id} launch timed out after {exc.timeout}s"
            + (f": {tail}" if tail else "")
        ) from exc
    if proc.returncode != 0:
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()[-1000:]
        raise RuntimeError(f"arm {arm.arm_id} launch failed (rc={proc.returncode}): {tail}")
    client.wait_ready(timeout_s=ready_timeout_s)
    return round(time.monotonic() - started, 3)


def run_g2_engram_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G2: V4.1 Remote Engram Live Serving Parity & Matched A/B."""
    arm_receipts: dict[str, dict[str, Any]] = {}
    prompts_by_pair: dict[int, list[dict[str, str]]] = {
        idx: build_g2_prompts(seed, plan.g2_prompt_count)
        for idx, seed in enumerate(plan.pair_seeds.get("g2-engram", ()))
    }

    for arm in plan.g2_arms:
        try:
            ready_s = _launch_arm(
                arm,
                tracker,
                client,
                ready_timeout_s=plan.ready_timeout_s,
                run_subprocess=run_subprocess,
            )
            served_model = client.get_model_id()
            mem_before = client.get_memory_snapshot()
            mem_before_audit = audit_memory_ledger(
                mem_before,
                expected_spark_ranks=plan.topology.spark_count if arm.expected_spark_owners else 0,
                require_owners=arm.expected_spark_owners,
            )

            # 1 untimed warm-up request (discarded from timed metrics per AGENTS.md).
            _ = client.chat_completion_greedy(
                model=served_model,
                messages=[{"role": "user", "content": f"[warmup:{arm.nonce_seed}] Reply with OK."}],
                max_tokens=min(16, plan.max_tokens),
            )

            thermal_start, thermal_start_err = safe_get_thermal(client)
            t0 = thermal_start.get("now_s") if isinstance(thermal_start, Mapping) else None
            load_before = sample_host_load()

            prompt_records: list[dict[str, Any]] = []
            for pspec in prompts_by_pair[arm.pair_index]:
                reply = client.chat_completion_greedy(
                    model=served_model,
                    messages=[{"role": "user", "content": pspec["prompt"]}],
                    max_tokens=plan.max_tokens,
                )
                prompt_records.append(
                    {
                        "id": pspec["id"],
                        "nonce": pspec["nonce"],
                        "prompt_sha256": pspec["prompt_sha256"],
                        **reply,
                    }
                )

            thermal_end, thermal_end_err = safe_get_thermal(
                client,
                from_s=float(t0) if isinstance(t0, (int, float)) and not isinstance(t0, bool) else None,
            )
            load_after = sample_host_load()
            thermal_audit = evaluate_thermal_window(
                thermal_end,
                max_throttle_fraction=plan.max_throttle_fraction,
                strict_zero_power_cap=plan.strict_zero_power_cap,
                host_load=load_after,
                max_host_load_ratio=plan.max_host_load_ratio,
                fetch_error=thermal_end_err,
            )
            if thermal_start_err:
                thermal_audit["start_fetch_error"] = thermal_start_err
                thermal_audit["confounded"] = True
                thermal_audit["reasons"].append(f"thermal_start_error({thermal_start_err})")

            mem_after = client.get_memory_snapshot()
            mem_after_audit = audit_memory_ledger(
                mem_after,
                expected_spark_ranks=plan.topology.spark_count if arm.expected_spark_owners else 0,
                require_owners=arm.expected_spark_owners,
            )
            leak_audit = check_memory_leak(
                mem_before_audit,
                mem_after_audit,
                tolerance_bytes=plan.memory_leak_tolerance_bytes,
            )
            stats_after = client.get_stats()
            timing_summary = summarize_prompt_timings(prompt_records)

            arm_receipts[arm.arm_id] = {
                "arm": asdict(arm),
                "served_model": served_model,
                "ready_s": ready_s,
                "prompts": prompt_records,
                "timing": timing_summary,
                "memory_before": mem_before_audit,
                "memory_after": mem_after_audit,
                "memory_leak": leak_audit,
                "thermal": thermal_audit,
                "host_load_before": load_before,
                "host_load_after": load_after,
                "mapped_tables": stats_after.get("mapped_tables"),
            }
        finally:
            tracker.teardown_all()

    comparisons: list[dict[str, Any]] = []
    for pair_idx in range(plan.repeats):
        base_id = f"g2-p{pair_idx}-local"
        base_rec = arm_receipts[base_id]
        for fill_mode in plan.engram_fill_modes:
            cand_id = f"g2-p{pair_idx}-spark-{fill_mode}"
            cand_rec = arm_receipts[cand_id]
            exactness = compare_greedy_outputs(base_rec["prompts"], cand_rec["prompts"])
            ratios = compute_paired_ratios(base_rec["timing"], cand_rec["timing"])
            thermal_confounded = bool(base_rec["thermal"]["confounded"] or cand_rec["thermal"]["confounded"])
            mem_ok = bool(base_rec["memory_leak"]["ok"] and cand_rec["memory_leak"]["ok"])
            pair_confounded = bool(exactness["confounded"] or thermal_confounded)
            confound_reasons: list[str] = []
            if exactness.get("confound_reason"):
                confound_reasons.append(str(exactness["confound_reason"]))
            if base_rec["thermal"]["confounded"]:
                confound_reasons.extend(f"baseline:{r}" for r in base_rec["thermal"]["reasons"])
            if cand_rec["thermal"]["confounded"]:
                confound_reasons.extend(f"candidate:{r}" for r in cand_rec["thermal"]["reasons"])

            verdict = "PASS" if (exactness["text_exact"] and mem_ok and not thermal_confounded) else (
                "CONFOUNDED" if (exactness["text_exact"] and mem_ok and thermal_confounded) else "FAIL"
            )
            comparisons.append(
                {
                    "pair_index": pair_idx,
                    "nonce_seed": base_rec["arm"]["nonce_seed"],
                    "fill_mode": fill_mode,
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": cand_id,
                    "exactness": exactness,
                    "memory_ok": mem_ok,
                    "thermal_confounded": thermal_confounded,
                    "confounded": pair_confounded,
                    "confound_reasons": confound_reasons,
                    "baseline_timing": base_rec["timing"],
                    "candidate_timing": cand_rec["timing"],
                    "ratios": ratios,
                    "verdict": verdict,
                }
            )

    if any(c["verdict"] == "FAIL" for c in comparisons):
        stage_verdict = "FAIL"
    elif any(c["verdict"] == "CONFOUNDED" for c in comparisons):
        stage_verdict = "CONFOUNDED"
    else:
        stage_verdict = "PASS"

    return {
        "stage": "g2-engram",
        "verdict": stage_verdict,
        "engram_fill_modes": list(plan.engram_fill_modes),
        "arms": arm_receipts,
        "comparisons": comparisons,
    }


def run_g3_hostcache_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    repo_root: Path = REPO_ROOT,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G3: Spark HostCache GPUDirect dmabuf Spill & Exact Prefix Restore."""
    hc_supported, hc_reason = check_host_cache_placement_support(repo_root)
    if not hc_supported:
        raise RuntimeError(hc_reason)

    arm_receipts: dict[str, dict[str, Any]] = {}
    workloads_by_pair: dict[int, dict[str, Any]] = {
        idx: build_g3_workload(seed, plan.g3_prefix_chars, plan.g3_eviction_fillers)
        for idx, seed in enumerate(plan.pair_seeds.get("g3-hostcache", ()))
    }

    for arm in plan.g3_arms:
        try:
            ready_s = _launch_arm(
                arm,
                tracker,
                client,
                ready_timeout_s=plan.ready_timeout_s,
                run_subprocess=run_subprocess,
            )
            served_model = client.get_model_id()
            mem_before = client.get_memory_snapshot()
            mem_before_audit = audit_memory_ledger(
                mem_before,
                expected_spark_ranks=plan.topology.spark_count if arm.expected_spark_owners else 0,
                require_owners=arm.expected_spark_owners,
            )
            stats_before = client.get_stats()
            thermal_start, thermal_start_err = safe_get_thermal(client)
            t0 = thermal_start.get("now_s") if isinstance(thermal_start, Mapping) else None
            load_before = sample_host_load()

            workload = workloads_by_pair[arm.pair_index]
            target = workload["target"]

            # Step A: Seed long target prefix.
            seed_reply = client.chat_completion_greedy(
                model=served_model,
                messages=target["messages"],
                max_tokens=plan.max_tokens,
            )
            seed_record = {
                "id": target["id"],
                "nonce": target["nonce"],
                "prompt_sha256": target["prompt_sha256"],
                **seed_reply,
            }

            # Step B: Send distinct cold prompts to force device KV eviction into host tier.
            filler_records: list[dict[str, Any]] = []
            for filler in workload["fillers"]:
                freply = client.chat_completion_greedy(
                    model=served_model,
                    messages=filler["messages"],
                    max_tokens=min(24, plan.max_tokens),
                )
                filler_records.append(
                    {
                        "id": filler["id"],
                        "nonce": filler["nonce"],
                        "prompt_sha256": filler["prompt_sha256"],
                        **freply,
                    }
                )
            stats_post_evict = client.get_stats()

            # Step C: Re-submit exact target prefix to trigger host-tier restore & verify byte-exact reply.
            restore_reply = client.chat_completion_greedy(
                model=served_model,
                messages=target["messages"],
                max_tokens=plan.max_tokens,
            )
            restore_record = {
                "id": target["id"],
                "nonce": target["nonce"],
                "prompt_sha256": target["prompt_sha256"],
                **restore_reply,
            }

            thermal_end, thermal_end_err = safe_get_thermal(
                client,
                from_s=float(t0) if isinstance(t0, (int, float)) and not isinstance(t0, bool) else None,
            )
            load_after = sample_host_load()
            thermal_audit = evaluate_thermal_window(
                thermal_end,
                max_throttle_fraction=plan.max_throttle_fraction,
                strict_zero_power_cap=plan.strict_zero_power_cap,
                host_load=load_after,
                max_host_load_ratio=plan.max_host_load_ratio,
                fetch_error=thermal_end_err,
            )
            if thermal_start_err:
                thermal_audit["start_fetch_error"] = thermal_start_err
                thermal_audit["confounded"] = True
                thermal_audit["reasons"].append(f"thermal_start_error({thermal_start_err})")

            stats_after = client.get_stats()
            hc_metrics = compute_hostcache_metrics(stats_before, stats_after)
            within_exact = compare_greedy_outputs([seed_record], [restore_record])

            hit_tokens = int(restore_record.get("prompt_cache_hit_tokens") or 0)
            prompt_tokens = int(restore_record.get("prompt_tokens") or 0)
            prefix_hit_ok = hit_tokens > 0 and (prompt_tokens == 0 or hit_tokens <= prompt_tokens)

            mem_after = client.get_memory_snapshot()
            mem_after_audit = audit_memory_ledger(
                mem_after,
                expected_spark_ranks=plan.topology.spark_count if arm.expected_spark_owners else 0,
                require_owners=arm.expected_spark_owners,
            )
            leak_audit = check_memory_leak(
                mem_before_audit,
                mem_after_audit,
                tolerance_bytes=plan.memory_leak_tolerance_bytes,
            )

            arm_receipts[arm.arm_id] = {
                "arm": asdict(arm),
                "served_model": served_model,
                "ready_s": ready_s,
                "seed": seed_record,
                "fillers": filler_records,
                "restore": restore_record,
                "within_arm_exactness": within_exact,
                "prefix_hit_ok": prefix_hit_ok,
                "prefix_hit_ratio": _safe_ratio(hit_tokens, prompt_tokens),
                "host_cache": hc_metrics,
                "post_evict_host_cache": stats_post_evict.get("host_cache"),
                "memory_before": mem_before_audit,
                "memory_after": mem_after_audit,
                "memory_leak": leak_audit,
                "thermal": thermal_audit,
                "host_load_before": load_before,
                "host_load_after": load_after,
            }
        finally:
            tracker.teardown_all()

    comparisons: list[dict[str, Any]] = []
    for pair_idx in range(plan.repeats):
        local_id = f"g3-p{pair_idx}-local"
        spark_id = f"g3-p{pair_idx}-spark"
        local_rec = arm_receipts[local_id]
        spark_rec = arm_receipts[spark_id]

        cross_arm_exact = compare_greedy_outputs([local_rec["restore"]], [spark_rec["restore"]])
        exact_ok = bool(
            local_rec["within_arm_exactness"]["text_exact"]
            and spark_rec["within_arm_exactness"]["text_exact"]
            and cross_arm_exact["text_exact"]
        )
        hc_ok = bool(
            local_rec["host_cache"]["ok"]
            and spark_rec["host_cache"]["ok"]
            and local_rec["prefix_hit_ok"]
            and spark_rec["prefix_hit_ok"]
        )
        mem_ok = bool(local_rec["memory_leak"]["ok"] and spark_rec["memory_leak"]["ok"])
        thermal_confounded = bool(local_rec["thermal"]["confounded"] or spark_rec["thermal"]["confounded"])
        confound_reasons: list[str] = []
        if local_rec["thermal"]["confounded"]:
            confound_reasons.extend(f"local:{r}" for r in local_rec["thermal"]["reasons"])
        if spark_rec["thermal"]["confounded"]:
            confound_reasons.extend(f"spark:{r}" for r in spark_rec["thermal"]["reasons"])

        ratios = {
            "direction": "candidate / baseline (spark / local)",
            "spill_gbps_ratio": _safe_ratio(
                spark_rec["host_cache"].get("spill_gbps"), local_rec["host_cache"].get("spill_gbps")
            ),
            "restore_gbps_ratio": _safe_ratio(
                spark_rec["host_cache"].get("restore_gbps"), local_rec["host_cache"].get("restore_gbps")
            ),
            "restore_ttft_ratio": _safe_ratio(
                spark_rec["restore"].get("ttft_s"), local_rec["restore"].get("ttft_s")
            ),
        }
        verdict = "PASS" if (exact_ok and hc_ok and mem_ok and not thermal_confounded) else (
            "CONFOUNDED" if (exact_ok and hc_ok and mem_ok and thermal_confounded) else "FAIL"
        )
        comparisons.append(
            {
                "pair_index": pair_idx,
                "nonce_seed": local_rec["arm"]["nonce_seed"],
                "local_arm_id": local_id,
                "spark_arm_id": spark_id,
                "exact_ok": exact_ok,
                "cross_arm_exactness": cross_arm_exact,
                "host_cache_ok": hc_ok,
                "memory_ok": mem_ok,
                "thermal_confounded": thermal_confounded,
                "confound_reasons": confound_reasons,
                "ratios": ratios,
                "verdict": verdict,
            }
        )

    if any(c["verdict"] == "FAIL" for c in comparisons):
        stage_verdict = "FAIL"
    elif any(c["verdict"] == "CONFOUNDED" for c in comparisons):
        stage_verdict = "CONFOUNDED"
    else:
        stage_verdict = "PASS"

    return {
        "stage": "g3-hostcache",
        "verdict": stage_verdict,
        "arms": arm_receipts,
        "comparisons": comparisons,
    }


def run_g4_hygiene_stage(
    plan: QualPlan,
    tracker: TeardownTracker,
    *,
    repo_root: Path = REPO_ROOT,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G4: fail-closed placement/missing-peer checks, optional Spark container probes, and hygiene."""
    check_results: list[dict[str, Any]] = []
    container_probe_results: list[dict[str, Any]] = []
    loop_teardown_events: list[dict[str, Any]] = []
    stop_cmd = [str(repo_root / "stop.sh"), "--config", plan.topology.config_path]
    hc_supported, hc_reason = check_host_cache_placement_support(repo_root)

    try:
        for spec in plan.g4_checks:
            if spec.requires_host_cache_placement and not hc_supported:
                check_results.append(
                    {
                        "case_id": spec.case_id,
                        "description": spec.description,
                        "command": spec.command,
                        "returncode": -1,
                        "elapsed_s": 0.0,
                        "refused_fail_closed": False,
                        "matched_pattern": None,
                        "forbidden_error_matched": None,
                        "preflight_error": hc_reason,
                        "output_excerpt": hc_reason[:400],
                        "passed": False,
                    }
                )
                continue

            if spec.live_launch:
                tracker.register_stop(f"g4:{spec.case_id}", stop_cmd)
                if plan.topology.instance:
                    tracker.register_stop(
                        f"g4-fallback:{spec.case_id}",
                        ["docker", "rm", "-f", f"cuteafd-coordinator-{plan.topology.instance}"],
                    )
            merged_env = {**os.environ, **spec.env}
            started = time.monotonic()
            try:
                try:
                    proc = run_subprocess(
                        spec.command,
                        env=merged_env,
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=False,
                    )
                except (subprocess.TimeoutExpired, OSError) as exc:
                    excerpt = _format_timeout_output(exc) if isinstance(exc, subprocess.TimeoutExpired) else ""
                    check_results.append(
                        {
                            "case_id": spec.case_id,
                            "description": spec.description,
                            "command": spec.command,
                            "returncode": -1,
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "refused_fail_closed": False,
                            "matched_pattern": None,
                            "forbidden_error_matched": None,
                            "timed_out": isinstance(exc, subprocess.TimeoutExpired),
                            "error": f"{type(exc).__name__}: {exc}",
                            "output_excerpt": excerpt[:400],
                            "passed": False,
                        }
                    )
                else:
                    combined = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip()
                    verdict_info = evaluate_fail_closed_output(
                        proc.returncode,
                        combined,
                        spec.expected_error_patterns,
                    )
                    check_results.append(
                        {
                            "case_id": spec.case_id,
                            "description": spec.description,
                            "command": spec.command,
                            "returncode": proc.returncode,
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "refused_fail_closed": verdict_info["refused_fail_closed"],
                            "matched_pattern": verdict_info["matched_pattern"],
                            "forbidden_error_matched": verdict_info["forbidden_error_matched"],
                            "output_excerpt": combined[:400],
                            "passed": verdict_info["passed"],
                        }
                    )
            finally:
                if spec.live_launch:
                    loop_teardown_events.extend(tracker.teardown_all())

        # Execute containerized Spark probes when --spark-image is set, with guaranteed container cleanup.
        for host, probe_cmd in plan.container_probe_commands.items():
            cleanup_cmd = plan.container_probe_cleanups.get(host)
            if cleanup_cmd:
                tracker.register_stop(f"spark-probe-cleanup:{host}", cleanup_cmd)
            started = time.monotonic()
            try:
                proc = run_subprocess(
                    probe_cmd,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=330,
                    check=False,
                )
            except (subprocess.TimeoutExpired, OSError) as exc:
                stdout_txt = _decode_proc_stream(getattr(exc, "stdout", None))[-400:]
                stderr_txt = _decode_proc_stream(getattr(exc, "stderr", None))[-400:]
                container_probe_results.append(
                    {
                        "host": host,
                        "command": probe_cmd,
                        "returncode": -1,
                        "elapsed_s": round(time.monotonic() - started, 3),
                        "stdout": stdout_txt,
                        "stderr": stderr_txt,
                        "timed_out": isinstance(exc, subprocess.TimeoutExpired),
                        "error": f"{type(exc).__name__}: {exc}",
                        "passed": False,
                    }
                )
            else:
                container_probe_results.append(
                    {
                        "host": host,
                        "command": probe_cmd,
                        "returncode": proc.returncode,
                        "elapsed_s": round(time.monotonic() - started, 3),
                        "stdout": (proc.stdout or "")[-400:],
                        "stderr": (proc.stderr or "")[-400:],
                        "passed": proc.returncode == 0,
                    }
                )

        # Register any remaining container probe cleanups not paired with a probe command.
        for host, cleanup_cmd in plan.container_probe_cleanups.items():
            tracker.register_stop(f"spark-probe-cleanup:{host}", cleanup_cmd)
    finally:
        teardown_events = tracker.teardown_all()

    all_teardown = [*loop_teardown_events, *teardown_events]
    idle_report = verify_post_run_idle(
        plan.topology,
        session_id=plan.session_id,
        run_subprocess=run_subprocess,
    )
    all_checks_ok = all(r["passed"] for r in check_results)
    probes_ok = all(r["passed"] for r in container_probe_results)
    teardown_ok = all(ev.get("ok", False) for ev in all_teardown)
    verdict = "PASS" if (all_checks_ok and probes_ok and teardown_ok and idle_report["clean"]) else "FAIL"

    return {
        "stage": "g4-hygiene",
        "verdict": verdict,
        "host_cache_placement_supported": hc_supported,
        "fail_closed_checks": check_results,
        "container_probes": container_probe_results,
        "teardown_ok": teardown_ok,
        "teardown_events": all_teardown,
        "post_run_idle": idle_report,
    }


# ---------------------------------------------------------------------------
# Artifact rendering & sealing (manifest.json, REPORT.md, SHA256SUMS)
# ---------------------------------------------------------------------------


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def invalidate_prior_artifacts(output_dir: Path) -> None:
    """Removes prior run artifacts before writing a new manifest so stale reports never pair with a new run."""
    for name in PRIOR_ARTIFACTS:
        p = output_dir / name
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.exists():
            raise IsADirectoryError(f"expected artifact file {p}, found directory")


def seal_sha256sums(output_dir: Path, filenames: Iterable[str]) -> Path:
    names = sorted(set(filenames))
    missing = [n for n in names if not (output_dir / n).is_file()]
    if missing:
        raise FileNotFoundError(f"cannot seal SHA256SUMS in {output_dir}: missing {missing}")
    lines = []
    for name in names:
        digest = hashlib.sha256((output_dir / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}\n")
    sums_path = output_dir / "SHA256SUMS"
    _atomic_write_text(sums_path, "".join(lines))
    return sums_path


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    if isinstance(val, float):
        return f"{val:.3f}{suffix}"
    return f"{val}{suffix}"


def _md_code(text: str) -> str:
    if "`" not in text:
        return f"`{text}`"
    return f"`` {text} ``"


def _append_stage_error_lines(lines: list[str], stage_data: Mapping[str, Any]) -> bool:
    err = stage_data.get("error")
    if not isinstance(err, Mapping):
        return False
    lines.extend(
        [
            "",
            f"- **Stage Error (`{err.get('type', 'Exception')}`):** `{err.get('message', '')}`",
        ]
    )
    if "teardown_events" in stage_data or "teardown_ok" in stage_data:
        td_events = stage_data.get("teardown_events") or []
        td_ok = bool(stage_data.get("teardown_ok", all(ev.get("ok", False) for ev in td_events)))
        td_passed = sum(1 for ev in td_events if ev.get("ok", False))
        lines.append(
            f"- **Stage Exception Teardown:** `{'PASS' if td_ok else 'FAIL'}` "
            f"({td_passed}/{len(td_events)} teardown command(s) succeeded)"
        )
        for ev in td_events:
            if not ev.get("ok", False):
                detail = ev.get("error") or ev.get("stderr_tail") or f"rc={ev.get('returncode')}"
                lines.append(f"  - Failed teardown `{ev.get('label')}`: {_md_code(str(detail))}")
    tb = err.get("traceback_tail")
    if tb:
        lines.extend(["", "```text", str(tb).rstrip(), "```"])
    return True


def render_report_md(manifest: Mapping[str, Any], results: Mapping[str, Any]) -> str:
    """Renders self-contained qualification REPORT.md with full provenance, thermal, memory, ratios, and verdicts."""
    topo = manifest["topology"]
    lines: list[str] = [
        "# RemoteArena Real-Model Hardware Qualification Report (G2-G4)",
        "",
        f"- **Overall Verdict:** `{results['overall_verdict']}`",
        f"- **Session ID:** `{manifest['session_id']}`",
        f"- **Timestamp (UTC):** `{results['completed_utc']}`",
        f"- **Git SHA:** `{manifest['git_sha']}` (dirty=`{manifest['git_dirty']}`)",
        f"- **WIP Slot:** `{manifest['wip_slot']}`",
        f"- **Model:** `{topo['model_id']}` (revision `{topo['model_revision'] or 'config-default'}`)",
        f"- **Stages:** `{', '.join(manifest['stages'])}`",
        f"- **Explicit `CUTEAFD_BENCH_NONCE_SEED`:** `{manifest['nonce_seed']}`",
        f"- **Locked Hardware Defaults (#460):** `max_inflight_write_bytes={manifest['locked_rdma_defaults']['max_inflight_write_bytes']}`, "
        f"`RO={1 if manifest['locked_rdma_defaults']['use_ro1_write_source'] else 0}`, "
        f"`spark_gid_auto_discover={manifest['rdma_overrides'].get('spark_gid_auto_discover', True)}`",
    ]

    gpus = manifest.get("gpu_inventory") or []
    if gpus:
        lines.append("")
        lines.append("## Coordinator GPU Inventory")
        lines.append("")
        lines.append("| GPU | Name | UUID | PCI Bus | Persistence | Power Cap (W) | P-State |")
        lines.append("|---:|---|---|---|---|---:|---|")
        for g in gpus:
            lines.append(
                f"| {g.get('index')} | `{g.get('name')}` | `{g.get('uuid')}` | `{g.get('pci_bus_id')}` | "
                f"{g.get('persistence_mode')} | {g.get('power_limit_w')} | {g.get('pstate')} |"
            )

    stages_data = results.get("stages") or {}

    if "g2-engram" in stages_data:
        g2 = stages_data["g2-engram"]
        lines.extend(
            [
                "",
                f"## G2 — V4.1 Remote Engram Live Serving Parity & Matched A/B (`{g2['verdict']}`)",
            ]
        )
        if not _append_stage_error_lines(lines, g2):
            lines.extend(
                [
                    "",
                    "Ratios are **`candidate / baseline` (`spark / local`)**: `> 1.0x` means spark higher tok/s, `< 1.0x` means spark lower latency.",
                    "",
                    "| Pair | Seed | Fill | Prompts | Exact Text | Memory OK | Thermal Confounded | Local Decode tok/s | Spark Decode tok/s | Decode Ratio (spark/local) | Local TTFT (s) | Spark TTFT (s) | TTFT Ratio (spark/local) | Verdict |",
                    "|---:|---|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
                ]
            )
            for comp in g2.get("comparisons") or []:
                ex = comp["exactness"]
                bt = comp["baseline_timing"]
                ct = comp["candidate_timing"]
                rt = comp["ratios"]
                lines.append(
                    f"| {comp['pair_index']} | `{comp['nonce_seed']}` | `{comp['fill_mode']}` | {ex['prompts_checked']} | "
                    f"{'PASS' if ex['text_exact'] else 'FAIL'} | {'PASS' if comp['memory_ok'] else 'FAIL'} | "
                    f"{'YES' if comp['thermal_confounded'] else 'NO'} | {_fmt(bt.get('decode_tok_s'))} | "
                    f"{_fmt(ct.get('decode_tok_s'))} | {_fmt(rt.get('decode_tok_s_ratio'), 'x')} | "
                    f"{_fmt(bt.get('median_ttft_s'))} | {_fmt(ct.get('median_ttft_s'))} | "
                    f"{_fmt(rt.get('median_ttft_ratio'), 'x')} | `{comp['verdict']}` |"
                )
                if comp.get("confound_reasons"):
                    lines.append(
                        f"  - Pair {comp['pair_index']} (`{comp['fill_mode']}`) notes: {', '.join(comp['confound_reasons'])}"
                    )

            lines.extend(["", "### G2 Arm Memory & Thermal Telemetry", ""])
            lines.append(
                "| Arm | Placement | `other_bytes` | Spark Owners OK | Leak OK | Thermal Confounded | Max Temp (C) | Power Cap (s) | Load (1m) |"
            )
            lines.append("|---|---|---:|---|---|---|---:|---:|---:|")
            for arm_id, rec in (g2.get("arms") or {}).items():
                th = rec["thermal"]
                max_temp = max(
                    (g["max_temperature_c"] for g in th.get("gpus") or [] if g.get("max_temperature_c") is not None),
                    default=None,
                )
                pcap = max(
                    (g["power_cap_s"] for g in th.get("gpus") or [] if g.get("power_cap_s") is not None),
                    default=None,
                )
                load1 = (rec.get("host_load_after") or {}).get("loadavg_1m")
                lines.append(
                    f"| `{arm_id}` | `{rec['arm']['engram_placement']}` | "
                    f"{rec['memory_after'].get('other_bytes_total')} | "
                    f"{'PASS' if rec['memory_after'].get('ok') else 'FAIL'} | "
                    f"{'PASS' if rec['memory_leak'].get('ok') else 'FAIL'} | "
                    f"{'YES' if th.get('confounded') else 'NO'} | {_fmt(max_temp)} | {_fmt(pcap)} | {_fmt(load1)} |"
                )

    if "g3-hostcache" in stages_data:
        g3 = stages_data["g3-hostcache"]
        lines.extend(
            [
                "",
                f"## G3 — Spark HostCache GPUDirect dma-buf Spill & Prefix Restore (`{g3['verdict']}`)",
            ]
        )
        if not _append_stage_error_lines(lines, g3):
            lines.extend(
                [
                    "",
                    "Ratios are **`candidate / baseline` (`spark / local`)**.",
                    "",
                    "| Pair | Seed | Byte-Exact Restore | HostCache OK | Memory OK | Thermal Confounded | Spill GB/s Ratio | Restore GB/s Ratio | Restore TTFT Ratio | Verdict |",
                    "|---:|---|---|---|---|---|---:|---:|---:|---|",
                ]
            )
            for comp in g3.get("comparisons") or []:
                rt = comp["ratios"]
                lines.append(
                    f"| {comp['pair_index']} | `{comp['nonce_seed']}` | "
                    f"{'PASS' if comp['exact_ok'] else 'FAIL'} | {'PASS' if comp['host_cache_ok'] else 'FAIL'} | "
                    f"{'PASS' if comp['memory_ok'] else 'FAIL'} | {'YES' if comp['thermal_confounded'] else 'NO'} | "
                    f"{_fmt(rt.get('spill_gbps_ratio'), 'x')} | {_fmt(rt.get('restore_gbps_ratio'), 'x')} | "
                    f"{_fmt(rt.get('restore_ttft_ratio'), 'x')} | `{comp['verdict']}` |"
                )
                if comp.get("confound_reasons"):
                    lines.append(
                        f"  - Pair {comp['pair_index']} notes: {', '.join(comp['confound_reasons'])}"
                    )

            lines.extend(["", "### G3 Arm Spill / Restore Counters", ""])
            lines.append(
                "| Arm | Placement | Stores | Store MiB | Spill ms | Spill GB/s | Restores | Restore MiB | Restore ms | Restore GB/s | Prefix Hit Ratio | `other_bytes` |"
            )
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
            for arm_id, rec in (g3.get("arms") or {}).items():
                hc = rec["host_cache"]
                store_mib = (hc["store_bytes"] / (1 << 20)) if isinstance(hc.get("store_bytes"), int) else None
                restore_mib = (hc["restore_bytes"] / (1 << 20)) if isinstance(hc.get("restore_bytes"), int) else None
                lines.append(
                    f"| `{arm_id}` | `{rec['arm']['host_cache_placement']}` | {hc.get('stores_completed')} | "
                    f"{_fmt(store_mib)} | {_fmt(hc.get('spill_mean_ms'))} | {_fmt(hc.get('spill_gbps'))} | "
                    f"{hc.get('restores')} | {_fmt(restore_mib)} | {_fmt(hc.get('restore_mean_ms'))} | "
                    f"{_fmt(hc.get('restore_gbps'))} | {_fmt(rec.get('prefix_hit_ratio'))} | "
                    f"{rec['memory_after'].get('other_bytes_total')} |"
                )

    if "g4-hygiene" in stages_data:
        g4 = stages_data["g4-hygiene"]
        lines.extend(
            [
                "",
                f"## G4 — Fail-Closed Placement & Container / Pinned-RAM Hygiene (`{g4['verdict']}`)",
            ]
        )
        if not _append_stage_error_lines(lines, g4):
            lines.extend(
                [
                    "",
                    "| Check | Exit Code | Refused | Matched Pattern | Verdict |",
                    "|---|---:|---|---|---|",
                ]
            )
            for chk in g4.get("fail_closed_checks") or []:
                lines.append(
                    f"| `{chk['case_id']}` | {chk['returncode']} | {chk['refused_fail_closed']} | "
                    f"{_md_code(str(chk.get('matched_pattern') or 'none'))} | {'PASS' if chk['passed'] else 'FAIL'} |"
                )
                if chk.get("preflight_error"):
                    lines.append(f"  - `{chk['case_id']}` preflight error: `{chk['preflight_error']}`")
                elif chk.get("forbidden_error_matched"):
                    lines.append(
                        f"  - `{chk['case_id']}` rejected forbidden error pattern: `{chk['forbidden_error_matched']}`"
                    )
                elif chk.get("error"):
                    lines.append(f"  - `{chk['case_id']}` error: `{chk['error']}`")

            probes = g4.get("container_probes") or []
            if probes:
                lines.extend(
                    [
                        "",
                        "### G4 Containerized Spark Probes",
                        "",
                        "| Host | Exit Code | Elapsed (s) | Verdict |",
                        "|---|---:|---:|---|",
                    ]
                )
                for pr in probes:
                    lines.append(
                        f"| `{pr['host']}` | {pr['returncode']} | {_fmt(pr.get('elapsed_s'))} | "
                        f"{'PASS' if pr['passed'] else 'FAIL'} |"
                    )
                    if pr.get("error"):
                        lines.append(f"  - `{pr['host']}` probe error: `{pr['error']}`")

            td_events = g4.get("teardown_events") or []
            td_ok = g4.get("teardown_ok", all(ev.get("ok", False) for ev in td_events))
            td_passed = sum(1 for ev in td_events if ev.get("ok", False))
            idle = g4.get("post_run_idle") or {}
            lines.extend(
                [
                    "",
                    f"- **Teardown Hygiene:** `{'PASS' if td_ok else 'FAIL'}` "
                    f"({td_passed}/{len(td_events)} teardown command(s) succeeded)",
                ]
            )
            for ev in td_events:
                if not ev.get("ok", False):
                    detail = ev.get("error") or ev.get("stderr_tail") or f"rc={ev.get('returncode')}"
                    lines.append(f"  - Failed teardown `{ev.get('label')}`: `{detail}`")
            lines.append(
                f"- **Post-Run Idle Clean:** `{idle.get('clean')}` "
                f"(local leftovers=`{idle.get('local_leftover_containers')}`, "
                f"spark leftovers=`{idle.get('spark_leftover_containers')}`, "
                f"gpu compute apps=`{idle.get('gpu_leftover_cuteafd_apps')}`)"
            )

    lines.append("")
    return "\n".join(lines)


def run_qualification(
    plan: QualPlan,
    *,
    api_key: str = "",
    console_secret_file: str | None = None,
    http_client: ServeHttpClient | None = None,
    teardown_tracker: TeardownTracker | None = None,
    repo_root: Path = REPO_ROOT,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Runs all planned stages with unconditional teardown, writes artifacts, and seals SHA256SUMS."""
    output_dir = Path(plan.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    invalidate_prior_artifacts(output_dir)

    gpu_inv = query_gpu_inventory(run_subprocess=run_subprocess)
    hc_supported, hc_reason = check_host_cache_placement_support(repo_root)
    manifest = {
        **asdict(plan),
        "gpu_inventory": gpu_inv,
        "host_cache_placement_preflight": {
            "supported": hc_supported,
            "detail": hc_reason,
        },
    }
    _atomic_write_text(output_dir / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    client = http_client or ServeHttpClient(
        plan.topology.base_url,
        api_key=api_key,
        memory_endpoint=plan.memory_endpoint,
        console_secret_file=console_secret_file,
        request_timeout_s=plan.request_timeout_s,
    )
    tracker = teardown_tracker if teardown_tracker is not None else TeardownTracker(run_subprocess=run_subprocess)
    stage_results: dict[str, Any] = {}
    written_files = ["manifest.json"]

    interrupted = False
    try:
        for stage in plan.stages:
            stage_filename = f"{stage}.json"
            stage_events_start = len(tracker.events)
            try:
                if stage == "g2-engram":
                    res = run_g2_engram_stage(plan, client, tracker, run_subprocess=run_subprocess)
                elif stage == "g3-hostcache":
                    res = run_g3_hostcache_stage(
                        plan,
                        client,
                        tracker,
                        repo_root=repo_root,
                        run_subprocess=run_subprocess,
                    )
                elif stage == "g4-hygiene":
                    res = run_g4_hygiene_stage(
                        plan,
                        tracker,
                        repo_root=repo_root,
                        run_subprocess=run_subprocess,
                    )
                else:
                    raise ValueError(f"unsupported stage {stage!r}")
            except BaseException as exc:
                tracker.teardown_all()
                teardown_events = list(tracker.events[stage_events_start:])
                res = _format_stage_exception(stage, exc, teardown_events=teardown_events)
                if isinstance(exc, (KeyboardInterrupt, SystemExit)):
                    interrupted = True
            stage_results[stage] = res
            _atomic_write_text(output_dir / stage_filename, json.dumps(res, indent=2, sort_keys=True) + "\n")
            written_files.append(stage_filename)
            if interrupted:
                break
    finally:
        # Unconditional safety net: tear down any remaining registered deployment even on BaseException.
        tracker.teardown_all()

    verdicts = [res["verdict"] for res in stage_results.values()]
    if not verdicts or any(v == "FAIL" for v in verdicts):
        overall_verdict = "FAIL"
    elif any(v == "CONFOUNDED" for v in verdicts):
        overall_verdict = "CONFOUNDED"
    else:
        overall_verdict = "PASS"

    results = {
        "schema_version": SCHEMA_VERSION,
        "session_id": plan.session_id,
        "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "overall_verdict": overall_verdict,
        "interrupted": interrupted,
        "stages": stage_results,
        "teardown_events": tracker.events,
    }
    _atomic_write_text(output_dir / "results.json", json.dumps(results, indent=2, sort_keys=True) + "\n")
    written_files.append("results.json")

    report_md = render_report_md(manifest, results)
    _atomic_write_text(output_dir / "REPORT.md", report_md)
    written_files.append("REPORT.md")

    seal_sha256sums(output_dir, written_files)
    return results


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Real-model 6-Spark hardware qualification harness for RemoteArena (G2-G4)."
    )
    parser.add_argument(
        "--config",
        default="cuteafd.config",
        help="Serving configuration file defining MODEL_ID, Spark topology, and ports (default: cuteafd.config)",
    )
    parser.add_argument(
        "--wip",
        "--wip-slot",
        dest="wip",
        required=True,
        help="WIP slot name built by ./wip.sh --slot <slot> --role both (both arms share this exact slot)",
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Stages to run: 'all' or comma-separated subset of g2-engram,g3-hostcache,g4-hygiene",
    )
    parser.add_argument(
        "--engram-fill",
        default="sparknest",
        choices=VALID_ENGRAM_FILLS,
        help="G2 Remote Engram fill mode(s): sparknest, rdma, or both (default: sparknest)",
    )
    parser.add_argument(
        "--rdma-hf-home",
        default=None,
        help="Optional non-SparkNest HF_HOME directory for --engram-fill rdma|both (CoordinatorRdmaWrite path)",
    )
    parser.add_argument(
        "--nonce-seed",
        default=None,
        help="Explicit CUTEAFD_BENCH_NONCE_SEED for matched A/B pairs (falls back only to env CUTEAFD_BENCH_NONCE_SEED)",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Number of matched A/B pairs per stage (default: 1)")
    parser.add_argument(
        "--no-interleave",
        action="store_true",
        help="Disable alternating AB/BA arm order across repeated pairs",
    )
    parser.add_argument("--max-tokens", type=int, default=64, help="Max greedy generated tokens per prompt (default: 64)")
    parser.add_argument("--g2-prompts", type=int, default=4, help="Number of deterministic greedy prompts per G2 arm")
    parser.add_argument(
        "--host-cache-bytes",
        default="4GiB",
        help="HOST_CACHE_BYTES for G3 local vs spark comparison (byte size or 'auto'; default: 4GiB)",
    )
    parser.add_argument("--g3-prefix-chars", type=int, default=12000, help="Target prefix character length for G3")
    parser.add_argument(
        "--g3-eviction-fillers",
        type=int,
        default=4,
        help="Number of cold filler prompts sent to force device KV eviction into host tier in G3",
    )
    parser.add_argument(
        "--g3-pool-tokens",
        type=int,
        default=None,
        help="Optional POOL_TOKENS cap for G3 to bound device KV capacity and guarantee host eviction",
    )
    parser.add_argument(
        "--g3-prefix-entries",
        type=int,
        default=None,
        help="Optional PREFIX_CACHE_ENTRIES override for G3",
    )
    parser.add_argument("--base-url", default=None, help="Override HTTP base URL (default derived from config ADDR)")
    parser.add_argument(
        "--memory-endpoint",
        default="/v1/memory",
        help="Primary memory ledger HTTP path (falls back to /v1/stats and /console/memory on 404/401)",
    )
    parser.add_argument("--api-key-file", default=None, help="Optional API key file for Bearer auth")
    parser.add_argument("--console-secret-file", default=None, help="Optional console secret file for /console/memory")
    parser.add_argument("--model-id", default=None, help="Override MODEL_ID from config")
    parser.add_argument("--model-revision", default=None, help="Override MODEL_REVISION from config")
    parser.add_argument("--instance", default=None, help="Override INSTANCE container namespace from config")
    parser.add_argument("--hosts", default=None, help="Optional comma-separated Spark host override")
    parser.add_argument("--peer-ips", default=None, help="Optional comma-separated Spark Lane-A IP override")
    parser.add_argument(
        "--locks",
        default=None,
        help="Explicit comma-separated PeerSwarm hardware locks (default derived from config GPUs + sparks)",
    )
    parser.add_argument("--rdma-device", default=None, help="Optional coordinator RDMA device override")
    parser.add_argument("--rdma-port", type=int, default=None, help="Optional coordinator RDMA port override")
    parser.add_argument("--gid-index", type=int, default=None, help="Optional coordinator RoCEv2 GID index override")
    parser.add_argument("--spark-rdma-device", default=None, help="Optional Spark RDMA device override")
    parser.add_argument("--spark-rdma-port", type=int, default=None, help="Optional Spark RDMA port override")
    parser.add_argument(
        "--spark-gid-index",
        type=int,
        default=None,
        help="Optional Spark GID override (omit by default so each Spark discovers its own IPv4 RoCEv2 GID)",
    )
    parser.add_argument(
        "--verbs-host-device-map",
        default=None,
        help="Optional CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP forwarded to run.sh",
    )
    parser.add_argument(
        "--spark-image",
        default=None,
        help="Optional Spark Docker image for containerized auxiliary probes (mounts --gpus all & /dev/infiniband)",
    )
    parser.add_argument("--ready-timeout-s", type=float, default=900.0)
    parser.add_argument("--request-timeout-s", type=float, default=300.0)
    parser.add_argument(
        "--max-throttle-fraction",
        type=float,
        default=0.10,
        help="Maximum allowed GPU throttle fraction before marking a thermal window confounded (default: 0.10)",
    )
    parser.add_argument(
        "--strict-zero-power-cap",
        action="store_true",
        help="Mark any nonzero sw_power_cap seconds as confounded",
    )
    parser.add_argument(
        "--max-host-load-ratio",
        type=float,
        default=0.0,
        help="Optional 1m loadavg/CPU ceiling above which an arm is flagged confounded (0 disables)",
    )
    parser.add_argument(
        "--memory-leak-tolerance-bytes",
        type=int,
        default=0,
        help="Maximum permitted pinned tracked RAM delta across requests (default: 0)",
    )
    parser.add_argument(
        "--dry-run-fail-closed",
        action="store_true",
        help="Explicitly run G4 missing-Spark-peer checks with --dry-run (default; avoids launching a real coordinator)",
    )
    parser.add_argument(
        "--live-fail-closed",
        action="store_true",
        help="Run G4 missing-Spark-peer checks with live ./run.sh --restart instead of --dry-run (tears down after each check)",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for manifest, receipts, REPORT.md, SHA256SUMS")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact planned launch commands, env wiring, and seed provenance as JSON without touching Docker/SSH/GPUs",
    )
    parser.add_argument(
        "--allow-unleased",
        action="store_true",
        help="Bypass PEERSWARM_LOCKS_HELD check (never use on shared fleet hardware)",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, repo_root: Path | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    resolved_root = REPO_ROOT if repo_root is None else repo_root
    session_id = f"qual-{os.getpid()}-{int(time.time())}-{secrets.token_hex(4)}"
    try:
        plan = build_qual_plan(args, session_id=session_id, repo_root=resolved_root)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(asdict(plan), indent=2, sort_keys=True))
        return 0

    if not args.allow_unleased:
        try:
            check_enclosing_lease(plan.required_locks)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    def _on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    try:
        api_key = read_api_key(args.api_key_file, plan.topology.api_key_file)
        results = run_qualification(
            plan,
            api_key=api_key,
            console_secret_file=args.console_secret_file,
            repo_root=resolved_root,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
    return 0 if results["overall_verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
