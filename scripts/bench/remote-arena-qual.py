#!/usr/bin/env python3
"""Real-model hardware qualification harness for RemoteArena (G2-G6, #407 / #570 / RFC #425 R2).

Qualifies live serving of Remote Engram (`ENGRAM_PLACEMENT=spark|auto`, SparkNest host-push and
Spark-local parallel mount read across FP8 and StridedPLE on qualified 1x/2x RTX + 4x Spark
topologies) and Spark HostCache (`HOST_CACHE_PLACEMENT=spark`, GPUDirect dma-buf spill & exact
prefix restore), plus:
  - G2 (`g2-fidelity`): Standard-tier fidelity `verdict()` (KL == 0 vs local), `spec_lossless_set`,
    `cache_exact`, greedy byte-exactness, and `other_bytes == 0`.
  - G3 (`g3-perf`): 21-pair balanced ABBA/alternating 8K prefill A/B + 32K A/A power sizing +
    C1/C8/C16 decode (`>= 0.95x` stop bar, zero steady-state graph captures, mean log difference,
    paired t 95% CI, explicit `"not settled"` on unclear/confounded windows, text-mismatch refusal).
  - G4 (`g4-interference`): Concurrent prefill burst + active decode (`<= 50 us/rank` decode READ
    latency, `< 2%` Spark CPU delta, `<= 5%` MoE TPOT p99 regression, `/v1/thermal` snapshots).
  - G5 (`g5-fault`): (a) mid-burst Spark kill (`#408` drain `<= 500 ms` + local `MappedTable`
    failover + zero hung requests); (b) real Spark memory-occupancy refusal under
    `ENGRAM_PLACEMENT=auto` (default build on qualified Cell 1, ZERO test-only
    refusal hooks) with strict 4-transition `#1715` receipt verification.
  - G6 (`g6-accounting`): Exact coordinator GPU/host + Spark `other_bytes == 0`, zero retained
    Engram bytes after shutdown/fallback, and `RemoteArenaTelemetryGuard` owner reconciliation.

Locked G0 hardware defaults (#460):
  - `EngineConfig.max_inflight_write_bytes = unbounded` (`None`)
  - `REMOTE_ARENA_USE_RO1_WRITE_SOURCE = false` (`RO=0`)
  - Omit `--spark-gid-index` by default so each Spark discovers its own IPv4 RoCEv2 GID.

Hardware leases are NEVER auto-acquired by this script; wrap real hardware runs inside:
    peerswarm resource exec --locks <canonical-locks> --max-run 3600 -- \\
        python3 scripts/bench/remote-arena-qual.py \\
            --config cuteafd.config --wip <slot> --nonce-seed <seed> \\
            --stages g2-g6 --output-dir <dir>

Use `--dry-run` to inspect the exact planned launch commands, env wiring, seed provenance,
and stage plan without touching Docker, SSH, or GPUs.
"""

from __future__ import annotations

import argparse
import codecs
import concurrent.futures
from dataclasses import asdict, dataclass, field, replace
import datetime
import errno
import functools
import hashlib
import http.client
import io
import ipaddress
import json
import math
import os
from pathlib import Path
import queue
import re
import secrets
import select
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[2]

SCHEMA_VERSION = 1
LEGACY_STAGES: tuple[str, ...] = ("g2-engram", "g3-hostcache", "g4-hygiene")
ENGRAM_QUAL_STAGES: tuple[str, ...] = (
    "g2-fidelity",
    "g3-perf",
    "g4-interference",
    "g5-fault",
    "g6-accounting",
)
VALID_STAGES: tuple[str, ...] = (*LEGACY_STAGES, *ENGRAM_QUAL_STAGES)
STAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "all": LEGACY_STAGES,
    "g2-g6": ENGRAM_QUAL_STAGES,
    "engram-qual": ENGRAM_QUAL_STAGES,
    "full": VALID_STAGES,
}
VALID_ENGRAM_FILLS: tuple[str, ...] = ("sparknest", "mount", "both")
VALID_ENGRAM_ENCODINGS: tuple[str, ...] = ("fp8", "strided-ple")
VALID_PLACEMENT_MODES: tuple[str, ...] = ("auto", "local", "spark")
G3_PERF_ATOMIC_MODES: tuple[str, ...] = ("ab-8k", "aa-32k", "ab-32k", "decode")
VALID_G3_PERF_MODES: tuple[str, ...] = (*G3_PERF_ATOMIC_MODES, "all")
VALID_G3_PAIR_ORDERS: tuple[str, ...] = ("abba", "alternating")
VALID_G5_SUBTESTS: tuple[str, ...] = ("kill", "memory-refusal", "both")

WIP_CARGO_FEATURE_RE = re.compile(r"^(?:jemalloc|dev-[a-z0-9-]+)$")

# Forbidden test-only refusal hooks / fault-injection switches that MUST NEVER be used for G5(b).
FORBIDDEN_SYNTHETIC_REFUSAL_HOOKS: tuple[str, ...] = (
    "dev-fault-hooks",
    "CUTEAFD_TEST_FORCE_ENGRAM_DECLINE",
    "CUTEAFD_INJECT_ENGRAM_DECLINE",
    "CUTEAFD_FAULT_INJECT",
    "CUTEAFD_MOCK_ENGRAM_REFUSAL",
    "force_engram_decline",
    "inject_engram_refusal",
)

# Hardware-verified (rtx_count, spark_count, encoding, card_class) cells for default
# ENGRAM_PLACEMENT=auto. Must stay in lockstep with `VERIFIED_AUTO_ENGRAM_CELLS` in
# `rust/crates/cuteafd-loader/src/placement/families/deepseek_v41/admission.rs` (enforced by
# `test_verified_auto_engram_cells_match_rust_constant` in `test_remote_arena_qual.py`).
# Other feasible Spark topologies/card classes/cells still promote under ENGRAM_PLACEMENT=auto
# when Spark RAM fits after remote-arena/kv and emit a structured `[UNQUALIFIED_WORK]` warning.
VERIFIED_AUTO_ENGRAM_CELLS: tuple[tuple[int, int, str, str], ...] = (
    (1, 4, "fp8", "96gb"),
    (1, 4, "strided-ple", "96gb"),
)
VERIFIED_AUTO_ENGRAM_96GB_MIN_BYTES = 90 << 30
VERIFIED_AUTO_ENGRAM_32GB_MAX_BYTES = 34 << 30

OWNER_REMOTE_ARENA_ENGRAM = "remote-arena/engram"
OWNER_REMOTE_ARENA_KV = "remote-arena/kv"
OWNER_REMOTE_ARENA_REGISTRATION = "remote-arena/registration"
OWNER_V41_ENGRAM_ROW_CACHE = "v41/engram-row-cache"
OWNER_V41_ENGRAM_UNCACHED_SCRATCH = "v41/engram-uncached-scratch"

ENGRAM_FP8_ROW_BYTES = 264  # rust/crates/cuteafd-core/src/remote_arena.rs: 256 weight + 8 UE8M0 scale
ENGRAM_NVFP4_ROW_BYTES = 144  # rust/crates/cuteafd-core/src/remote_arena.rs: 128 weight + 16 E4M3 scale
# Verified against:
#   - rust/crates/cuteafd-core/src/remote_arena.rs (ENGRAM_FP8_ROW_BYTES=264, ENGRAM_NVFP4_ROW_BYTES=144)
#   - rust/crates/cuteafd-loader/src/families/deepseek_v41/v41_config.rs (fp8_row_interleaved_v1: 256+8=264)
#   - rust/crates/cuteafd-loader/src/families/deepseek_v41/v41_catalog.rs (engram_row_bytes -> 264 for strided)
#   - rust/crates/cuteafd-loader/src/families/deepseek_v41/engram_prefetch.rs (EngramTable::new_strided -> 264)
#   - rust/crates/cuteafd-loader/src/push_load/builder/engram.rs (strided=[rows,264], fp8=(256,8), nvfp4=(128,16))
# Full known row-byte table across all V4.1 encodings; CLI/qualification gates restrict to
# VALID_ENGRAM_ENCODINGS (the 264 B/row FP8/StridedPLE Engram table encodings wired in
# OfficialV41Catalog::map_engram; 144 B/row NVFP4 Engram tables are not yet wired in map_engram).
ENGRAM_ENCODING_ROW_BYTES: dict[str, int] = {
    "fp8": ENGRAM_FP8_ROW_BYTES,
    "strided-ple": ENGRAM_FP8_ROW_BYTES,
    "nvfp4": ENGRAM_NVFP4_ROW_BYTES,
}
assert set(VALID_ENGRAM_ENCODINGS).issubset(ENGRAM_ENCODING_ROW_BYTES)
REMOTE_ARENA_THP_BYTES = 2 * 1024 * 1024

# RFC #425 R2 / Item #570 G2-G6 budget constants.
G3_DEFAULT_8K_PAIRS = 21  # per 2026-11-30 A/A power analysis (95% upper bound for 5% effect, 80% power)
G3_DEFAULT_32K_AA_LAUNCHES = 9
G3_DEFAULT_DECODE_CONCURRENCIES: tuple[int, ...] = (1, 8, 16)
G3_STOP_BAR_RATIO = 0.95  # spark / local >= 0.95x on settled cells
# G3 matched decode launches pin `PREFILL_PACKING=exact` (preventing concurrent arrival-skew
# nondeterminism across C8/C16 prompts) and `DECODE_ROWS=64` (keeping V4.1 verify widths within
# the 1..=64 prewarm reserve so `warm_extension` prewarms every exact-row width at startup).
G3_DECODE_SET_OVERRIDES: tuple[tuple[str, str], ...] = (
    ("PREFILL_PACKING", "exact"),
    ("DECODE_ROWS", "64"),
)
# `v41_prewarm.json` prewarms `dspark_chain` for requests=1..=8; higher concurrencies warm each
# intermediate active request count before timing so staggered tails capture zero graphs.
G3_DECODE_PREWARMED_DRAFT_REQUESTS = 8
G4_MAX_DECODE_READ_US_PER_RANK = 50.0  # <= 50 us/rank under prefill burst
G4_MAX_SPARK_CPU_DELTA_PCT = 2.0  # strict < 2% Spark worker CPU delta
G4_MAX_MOE_TPOT_P99_REGRESSION_PCT = 5.0  # <= 5% MoE decode TPOT p99 regression
G5_MAX_DRAIN_MS = 500.0  # #408 drain <= 500 ms
G5A_MODE_COUPLED_MOE_SPARK = "coupled_moe_terminal_drain"
G5A_MODE_DEDICATED_ENGRAM = "dedicated_engram_failover"
VALID_G5A_FAULT_MODES: tuple[str, ...] = (
    G5A_MODE_COUPLED_MOE_SPARK,
    G5A_MODE_DEDICATED_ENGRAM,
)
VALID_G5A_FAULT_MODE_ARGS: tuple[str, ...] = ("auto", *VALID_G5A_FAULT_MODES)
# Provisional post-kill in-flight request drain bound (derived from Cell 1's 2.05s observed drain
# vs the prior 119.2s deadlock); applies to both coupled and dedicated G5(a) fault modes.
G5A_MAX_POST_KILL_INFLIGHT_DRAIN_MS = 15000.0
# G5(a) sustained mid-burst workload parameters so target Spark death occurs strictly while
# RemoteArena Engram RDMA READs (prefill look-ahead + decode) are actively in flight across the
# remote SSH kill window (~2-6s), rather than after short prompts have already drained.
G5A_BURST_PROMPT_TOKENS = 8192
G5A_BURST_MIN_MAX_TOKENS = 256
G5A_KILL_LEAD_S = 0.25
G5A_WAVE_INTERVAL_S = 0.45
G5A_MAX_STAGGERED_WAVES = 12
G5A_STAGGERED_WAVE_PROMPTS = 2
G5A_MAX_CONCURRENT_INFLIGHT = 12
G5_DEFAULT_OCCUPY_GIB = 80.0
G5_DEFAULT_OCCUPY_SAFETY_FLOOR_GIB = 16.0
G5_MIN_OCCUPY_SAFETY_FLOOR_GIB = 8.0
G5_DEFAULT_PRE_STAGE_HEADROOM_GIB = 74.0  # preserves >= 74 GiB before routed-expert admit_worker_peak on 128 GiB Sparks
G5_DEFAULT_OCCUPY_TTL_S = 600
G5_MAX_OCCUPY_TTL_S = 1800
G5_OCCUPIER_READY_TIMEOUT_S = 60.0  # base readiness timeout; scaled by occupy_gib via g5_occupier_ready_timeout_s()
G5_OCCUPIER_READY_PER_GIB_S = 2.0  # additional readiness allowance per GiB faulted on Spark hardware
G5B_POST_PROBE_BARRIER_ENV = "CUTEAFD_TEST_POST_PROBE_BARRIER_DIR"
G5B_POST_PROBE_BARRIER_MARKER = "== waiting for post-probe barrier acknowledgment =="
G5B_WORKER_START_MARKERS: tuple[str, ...] = (
    "== starting native Spark experts ==",
    "== starting native RTX coordinator ==",
)
G5B_POST_PROBE_LAUNCH_TRIGGERS: tuple[str, ...] = (
    G5B_POST_PROBE_BARRIER_MARKER,
    *G5B_WORKER_START_MARKERS,
)
G5B_WORKER_EXPERT_LOAD_MARKERS: tuple[str, ...] = (
    "Spark native push rank joined",
    "Spark native push committed; publishing ready rank arena",
    "Spark native planes push rank joining load group",
    "Spark native planes push committed; publishing ready rank arena",
    "Spark push rank joining load group",
    "Qwen4 MoE Spark push rank joining load group",
    "FP8 expert layer resident",
    "native expert layer loaded",
    "compressed EXL3 expert layer loaded",
    "released load-time pinned upload staging",
)
G6_DEFAULT_CENSUS_TOLERANCE_MIB = 16.0  # <= 16 MiB census tolerance

# Families whose prefix-cache partial/fresh-continuation restore uses documented bounded-replay
# approximation (AGENTS.md: DeepSeek V4.1 Encoder SWA Bounded Replay §3.2.2) and whose `baseline.rs`
# `cache_exact` check therefore legitimately reports `status="info"` when whole-prompt and whole-turn
# restores pass byte-identically (`exact(2)`) and ONLY `continuation_covered` is False.
# Exact families MUST continue to require `status="pass"`.
APPROXIMATE_PREFIX_REPLAY_FAMILIES: frozenset[str] = frozenset({"deepseek_v41"})

_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_G5A_EXPLICIT_FAULT_LINE_TOKENS: tuple[str, ...] = (
    "failing over explicitly to local mappedtable",
    "spark remotearena engram read failed",
    "spark remotearena engram read unavailable",
    "remotearena terminal failure",
    "remotearena dma quiescence",
    "remotearena work completion error",
    "remotearena ib_drain_sq",
    "fail_and_drain",
    "drain_qp",
    "ib_drain_sq",
    "drain_elapsed",
    "health::record_failure",
    "process-terminal",
    "native target worker stopped",
    "expert receive failed",
    "expert waves abandoned",
    "spark exchange:",
)
_G5A_REMOTE_ARENA_FAULT_QUALIFIERS: tuple[str, ...] = (
    "fail",
    "error",
    "terminal",
    "drain",
    "quiesc",
    "timeout",
    "disconnect",
    "unavailable",
    "broken",
    "mid-burst",
)
_G5A_HEALTH_TERMINAL_REASONS: tuple[str, ...] = (
    "remotearena terminal failure",
    "health::record_failure",
    "expert receive failed",
    "expert waves abandoned",
    "spark exchange",
    "scheduler stopped",
    "native tp roce",
    "expert dispatch failed",
    "expert response failed",
    "expert session teardown failed",
)
_G5A_TERMINAL_SSE_REASONS: tuple[str, ...] = (
    *_G5A_HEALTH_TERMINAL_REASONS,
    "expert wire unavailable",
    "admission unavailable until restart",
    "serve loop stopped",
    "native target worker stopped",
)
_G5A_SUBSEC_ISO_TS_RE = re.compile(
    r"(?P<ts>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3,9}(?:Z|[+-]\d{2}:\d{2}))"
)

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
    "g2-fidelity.json",
    "g3-perf.json",
    "g4-interference.json",
    "g5-fault.json",
    "g6-accounting.json",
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
    console_secret_file: str | None = None
    base_url_overridden: bool = False
    gpu_memory_cap: str | None = None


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
    mount_hf_home_note: str | None = None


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
    engram_encoding: str = "fp8"
    wip_cargo_features: str | None = None
    candidate_auto: bool = False
    topology_summary: dict[str, Any] = field(default_factory=dict)
    g2_fidelity_arms: list[ArmSpec] = field(default_factory=list)
    g2_max_kl_delta: float = 0.0
    g3_perf_plan: dict[str, Any] = field(default_factory=dict)
    g4_interference_plan: dict[str, Any] = field(default_factory=dict)
    g5_fault_plan: dict[str, Any] = field(default_factory=dict)
    g6_accounting_plan: dict[str, Any] = field(default_factory=dict)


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


def _canonical_http_origin(url: str) -> tuple[str, str, int] | None:
    """Returns `(scheme, canonical_host, port)` for an http(s) URL, or None if malformed."""
    try:
        parsed = urllib.parse.urlsplit(url.strip())
    except ValueError:
        return None
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    if port is None:
        port = 443 if scheme == "https" else 80
    try:
        host = str(ipaddress.ip_address(host))
    except ValueError:
        pass
    return (scheme, host, port)


def is_loopback_base_url(url: str) -> bool:
    """Returns True strictly when `url` is an http(s) URL targeting a loopback address."""
    origin = _canonical_http_origin(url)
    if origin is None:
        return False
    _scheme, host, _port = origin
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_local_managed_base_url(
    base_url: str | None,
    *,
    managed_base_url: str | None = None,
    base_url_overridden: bool = False,
) -> bool:
    """Returns True strictly when `base_url` targets the known local managed loopback deployment."""
    if not base_url or base_url_overridden:
        return False
    if not is_loopback_base_url(base_url):
        return False
    if managed_base_url is not None:
        if not is_loopback_base_url(managed_base_url):
            return False
        if _canonical_http_origin(base_url) != _canonical_http_origin(managed_base_url):
            return False
    return True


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


def _load_peerswarm_resource_module():
    try:
        hw_dir = str(REPO_ROOT / "scripts" / "hw")
        if hw_dir not in sys.path:
            sys.path.insert(0, hw_dir)
        import peerswarm_resource as pr  # type: ignore[import-not-found]
        return pr
    except Exception:
        return None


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
    pr = _load_peerswarm_resource_module()
    managed_ident = pr.managed_lease_identity() if pr is not None and hasattr(pr, "managed_lease_identity") else None
    raw_addr = (config.get("ADDR") or "").strip()
    if managed_ident is not None and (not raw_addr or raw_addr.rsplit(":", 1)[-1] == "8000"):
        bind_host = (
            raw_addr.rsplit(":", 1)[0]
            if (raw_addr and ":" in raw_addr)
            else str(managed_ident["addr"]).rsplit(":", 1)[0]
        )
        addr = f"{bind_host}:{managed_ident['api_port']}"
    else:
        addr = raw_addr or "0.0.0.0:8000"
    local_base_url = normalize_base_url(addr)
    base_url = normalize_base_url(base_url_override or addr)
    base_url_overridden = (
        base_url_override is not None
        and _canonical_http_origin(base_url) != _canonical_http_origin(local_base_url)
    )
    raw_port = (config.get("EXPERT_PORT") or "").strip()
    if managed_ident is not None and (not raw_port or raw_port == "19441"):
        port_raw = str(managed_ident["expert_port"])
    else:
        port_raw = raw_port or "19441"
    if not port_raw.isdigit() or not (1 <= int(port_raw) <= 65535):
        raise ValueError(f"invalid EXPERT_PORT {port_raw!r}")
    expert_port = int(port_raw)

    instance = (instance_override if instance_override is not None else config.get("INSTANCE", "")).strip()
    if not instance and managed_ident is not None:
        instance = str(managed_ident["instance"])
    if instance and not INSTANCE_RE.fullmatch(instance):
        raise ValueError(f"invalid INSTANCE {instance!r}; expected [A-Za-z0-9_.-]")

    rtx_gpus = (config.get("RTX_GPUS") or "auto").strip()
    coord_raw = config.get("COORDINATOR_GPUS", "")
    if not coord_raw.strip() and managed_ident is not None and managed_ident.get("coordinator_gpus"):
        leased_g = list(managed_ident["coordinator_gpus"])
        if rtx_gpus.isdigit() and int(rtx_gpus) > 0:
            coordinator_gpus = leased_g[: int(rtx_gpus)]
            if len(coordinator_gpus) < int(rtx_gpus):
                coordinator_gpus = parse_coordinator_gpus(coord_raw, rtx_gpus)
        else:
            coordinator_gpus = leased_g
    else:
        coordinator_gpus = parse_coordinator_gpus(coord_raw, rtx_gpus)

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
    console_secret_file = (config.get("CONSOLE_SECRET_FILE") or "").strip() or None
    host_cache_bytes = (config.get("HOST_CACHE_BYTES") or "auto").strip()
    gpu_memory_cap = (config.get("GPU_MEMORY_CAP") or "").strip() or None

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
        console_secret_file=console_secret_file,
        base_url_overridden=base_url_overridden,
        gpu_memory_cap=gpu_memory_cap,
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


def check_enclosing_lease(
    required_locks: Sequence[str],
    env: Mapping[str, str] | None = None,
    *,
    spark_hosts: Sequence[str] = (),
) -> None:
    """Verifies `PEERSWARM_LOCKS_HELD` / `CUTEAFD_HW_LOCKS_HELD` covers every required hardware lock."""
    if not required_locks:
        return
    environ = os.environ if env is None else env
    pr = _load_peerswarm_resource_module()
    if pr is not None and hasattr(pr, "held_locks") and hasattr(pr, "locks_cover_layout"):
        held_list = pr.held_locks(environ)
        if spark_hosts:
            sparks_inferred = any(h not in pr.DEDICATED_SPARK_HOSTS for h in spark_hosts)
            extra = [
                lk for lk in required_locks
                if lk not in spark_hosts and not (lk == "sparks" and sparks_inferred)
            ]
            missing = pr.locks_cover_layout(held_list, spark_hosts=spark_hosts, extra_locks=extra)
        else:
            missing = pr.locks_cover_layout(held_list, extra_locks=required_locks)
        held = set(held_list)
    else:
        held = {
            tok.strip()
            for key in ("PEERSWARM_LOCKS_HELD", "CUTEAFD_HW_LOCKS_HELD")
            for tok in environ.get(key, "").split(",")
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
    """Parses and validates `--stages` (`all`, `g2-g6`, `engram-qual`, `full`, or comma-separated subset)."""
    raw = stages_csv.strip()
    if not raw:
        raise ValueError("--stages cannot be empty")
    if raw in STAGE_ALIASES:
        return list(STAGE_ALIASES[raw])
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--stages must name at least one stage")
    expanded: list[str] = []
    for part in parts:
        if part in STAGE_ALIASES:
            expanded.extend(STAGE_ALIASES[part])
        elif part in VALID_STAGES:
            expanded.append(part)
        else:
            raise ValueError(
                f"unknown stage(s) {[part]}; expected one of {sorted(STAGE_ALIASES)} "
                f"or comma-separated subset of {list(VALID_STAGES)}"
            )
    if len(set(expanded)) != len(expanded):
        raise ValueError(f"duplicate stage(s) in --stages: {expanded}")
    return expanded


def validate_wip_cargo_features(raw: str | None, *, forbid_fault_hooks: bool = False) -> str | None:
    """Validates CUTEAFD_WIP_CARGO_FEATURES against wip.sh's allowlist (`jemalloc` or `dev-[a-z0-9-]+`)."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    tokens = [tok.strip() for tok in cleaned.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(f"invalid --wip-cargo-features {raw!r}: empty feature token")
    for tok in tokens:
        if not WIP_CARGO_FEATURE_RE.fullmatch(tok):
            raise ValueError(
                f"invalid --wip-cargo-features token {tok!r}; expected 'jemalloc' or 'dev-[a-z0-9-]+'"
            )
        if forbid_fault_hooks and tok in FORBIDDEN_SYNTHETIC_REFUSAL_HOOKS:
            raise ValueError(
                f"forbidden synthetic refusal hook feature {tok!r}: G5(b) requires real Spark memory pressure"
            )
    if len(set(tokens)) != len(tokens):
        raise ValueError(f"duplicate feature in --wip-cargo-features: {tokens}")
    return ",".join(tokens)


def parse_g3_perf_modes(raw: str) -> list[str]:
    """Parses `--g3-perf-mode` (`all` or comma-separated subset of ab-8k, aa-32k, ab-32k, decode), deduplicating in order."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("--g3-perf-mode cannot be empty")
    tokens = [tok.strip() for tok in cleaned.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(f"invalid --g3-perf-mode {raw!r}: empty mode token")
    invalid = [tok for tok in tokens if tok not in VALID_G3_PERF_MODES]
    if invalid:
        raise ValueError(
            f"unknown --g3-perf-mode token(s) {invalid}; expected 'all' or comma-separated subset of "
            f"{list(G3_PERF_ATOMIC_MODES)}"
        )
    modes: list[str] = []
    for tok in tokens:
        expanded = G3_PERF_ATOMIC_MODES if tok == "all" else (tok,)
        for item in expanded:
            if item not in modes:
                modes.append(item)
    return modes


def parse_decode_concurrencies(raw: str) -> list[int]:
    """Parses comma-separated decode concurrency widths (e.g. '1,8,16')."""
    cleaned = raw.strip()
    if not cleaned:
        raise ValueError("--g3-decode-concurrencies cannot be empty")
    values: list[int] = []
    for tok in cleaned.split(","):
        tok = tok.strip()
        if not tok.isdigit() or int(tok) < 1:
            raise ValueError(
                f"invalid concurrency {tok!r} in --g3-decode-concurrencies={raw!r}; expected positive integers"
            )
        val = int(tok)
        if val in values:
            raise ValueError(f"duplicate concurrency {val} in --g3-decode-concurrencies={raw!r}")
        values.append(val)
    return values


@functools.lru_cache(maxsize=32)
def expected_v41_engram_bytes_per_rank(spark_count: int, encoding: str = "fp8") -> int | None:
    """Computes exact 2 MiB THP-aligned per-rank Engram arena bytes matching EngramColumnMap::for_v41.

    Row widths follow `cuteafd_core::remote_arena` and `cuteafd_loader::families::deepseek_v41`:
      - `fp8`: paired FP8 weight (256 B) + UE8M0 scale (8 B) = 264 B/row (`ENGRAM_FP8_ROW_BYTES`)
      - `strided-ple`: `fp8_row_interleaved_v1` opaque U8 rows `[weight(256)|scale(8)]` = 264 B/row
      - `nvfp4`: paired NVFP4 weight (128 B) + E4M3 scale (16 B) = 144 B/row (`ENGRAM_NVFP4_ROW_BYTES`)
    """
    if spark_count <= 0:
        return None
    row_bytes = ENGRAM_ENCODING_ROW_BYTES.get(encoding)
    if row_bytes is None:
        raise ValueError(
            f"unsupported Engram encoding {encoding!r}; expected one of {list(ENGRAM_ENCODING_ROW_BYTES)}"
        )

    def _is_prime(n: int) -> bool:
        if n < 2 or n % 2 == 0:
            return n == 2
        d = 3
        while d * d <= n:
            if n % d == 0:
                return False
            d += 2
        return True

    cand = 16_000_000
    cols: list[tuple[int, int, int]] = []
    for layer in range(2):
        for col in range(24):
            cand += 1
            while not _is_prime(cand):
                cand += 1
            cols.append((cand * row_bytes, layer, col))
    # LPT assignment tie-broken deterministically by (layer, col), matching remote_arena.rs.
    cols.sort(key=lambda item: (-item[0], item[1], item[2]))
    loads = [0] * spark_count
    for col_bytes, _, _ in cols:
        rank = min(range(spark_count), key=lambda r: (loads[r], r))
        loads[rank] += col_bytes
    max_load = max(loads)
    return ((max_load + REMOTE_ARENA_THP_BYTES - 1) // REMOTE_ARENA_THP_BYTES) * REMOTE_ARENA_THP_BYTES


def _parse_byte_size_optional(raw: str | None) -> int | None:
    """Parses positive byte-size strings (`31.8GiB`, `96GB`, `32768MiB`, raw bytes); returns None if unset/auto/invalid."""
    if not raw:
        return None
    text = raw.strip()
    if not text or text.lower() == "auto":
        return None
    m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]*)", text)
    if not m:
        return None
    val = float(m.group(1))
    if not math.isfinite(val) or val <= 0.0:
        return None
    units = {
        "": 1,
        "b": 1,
        "kb": 1000,
        "mb": 1000**2,
        "gb": 1000**3,
        "tb": 1000**4,
        "kib": 1 << 10,
        "mib": 1 << 20,
        "gib": 1 << 30,
        "tib": 1 << 40,
    }
    scale = units.get(m.group(2).lower())
    if scale is None:
        return None
    return int(val * scale)


def classify_rtx_card_class(min_rtx_bytes: int | None) -> str:
    """Classifies minimum coordinator GPU VRAM into the card-class key matching Rust `v41_rtx_card_class`."""
    if min_rtx_bytes is None or min_rtx_bytes <= 0:
        return "unknown"
    if min_rtx_bytes >= VERIFIED_AUTO_ENGRAM_96GB_MIN_BYTES:
        return "96gb"
    if min_rtx_bytes <= VERIFIED_AUTO_ENGRAM_32GB_MAX_BYTES:
        return "32gb"
    return "other"


def detect_rtx_card_class(
    coordinator_gpus: Sequence[int],
    *,
    gpu_inventory: Sequence[Mapping[str, Any]] | None = None,
    gpu_memory_cap: str | None = None,
) -> str:
    """Detects coordinator card class from live GPU inventory and/or config `GPU_MEMORY_CAP`, or `'unknown'`."""
    cap_bytes = _parse_byte_size_optional(gpu_memory_cap)
    hw_bytes: int | None = None
    if gpu_inventory and coordinator_gpus:
        by_idx: dict[int, int] = {}
        for gpu in gpu_inventory:
            idx = gpu.get("index")
            mem_mib = gpu.get("memory_total_mib")
            if isinstance(idx, int) and isinstance(mem_mib, (int, float)) and mem_mib > 0:
                by_idx[idx] = int(round(float(mem_mib) * (1 << 20)))
        selected = [by_idx[idx] for idx in coordinator_gpus if idx in by_idx]
        if len(selected) == len(coordinator_gpus):
            hw_bytes = min(selected)
    if hw_bytes is not None and cap_bytes is not None:
        effective_bytes: int | None = min(hw_bytes, cap_bytes)
    else:
        effective_bytes = hw_bytes if hw_bytes is not None else cap_bytes
    return classify_rtx_card_class(effective_bytes)


def build_topology_summary(
    topology: ClusterTopology,
    *,
    encoding: str = "fp8",
    rtx_card_class: str = "unknown",
) -> dict[str, Any]:
    """Summarizes topology label, fit-driven auto eligibility, verification state, and Engram sizing."""
    rtx_count = len(topology.coordinator_gpus)
    spark_count = topology.spark_count
    label = f"{rtx_count}xRTX+{spark_count}xSpark"
    eligible = spark_count > 0 and encoding in VALID_ENGRAM_ENCODINGS
    verified = (rtx_count, spark_count, encoding, rtx_card_class) in VERIFIED_AUTO_ENGRAM_CELLS
    per_rank = expected_v41_engram_bytes_per_rank(spark_count, encoding) if spark_count > 0 else None
    return {
        "label": label,
        "rtx_count": rtx_count,
        "rtx_card_class": rtx_card_class,
        "spark_count": spark_count,
        "encoding": encoding,
        "eligible_for_engram_auto": eligible,
        "verified_engram_cell": verified,
        "emits_unqualified_work_warning": eligible and not verified,
        "expected_engram_bytes_per_rank": per_rank,
        "expected_engram_gib_per_rank": round(per_rank / (1 << 30), 3) if per_rank is not None else None,
    }


def build_balanced_pair_order(pair_count: int, *, mode: str = "abba") -> list[str]:
    """Generates a balanced AB / BA pair execution schedule (`abba` or `alternating`)."""
    if pair_count < 1:
        raise ValueError(f"pair_count must be >= 1, got {pair_count}")
    if mode not in VALID_G3_PAIR_ORDERS:
        raise ValueError(f"pair order mode must be one of {list(VALID_G3_PAIR_ORDERS)}, got {mode!r}")
    if mode == "alternating":
        return ["AB" if idx % 2 == 0 else "BA" for idx in range(pair_count)]
    # Repeating ABBA blocks: (AB, BA, BA, AB) cancels both linear drift and pair-order bias.
    pattern = ("AB", "BA", "BA", "AB")
    return [pattern[idx % 4] for idx in range(pair_count)]


def g5_occupier_ready_timeout_s(occupy_gib: float) -> float:
    """Computes the G5(b) occupier readiness timeout scaled with target occupy size (GiB)."""
    size = max(0.0, float(occupy_gib)) if math.isfinite(occupy_gib) else 0.0
    return G5_OCCUPIER_READY_TIMEOUT_S + size * G5_OCCUPIER_READY_PER_GIB_S


def build_spark_memory_occupier_commands(
    *,
    host: str,
    session_id: str,
    occupy_gib: float = G5_DEFAULT_OCCUPY_GIB,
    safety_floor_gib: float = G5_DEFAULT_OCCUPY_SAFETY_FLOOR_GIB,
    ttl_s: int = G5_DEFAULT_OCCUPY_TTL_S,
    worker_container: str | None = None,
    pre_stage_headroom_gib: float = G5_DEFAULT_PRE_STAGE_HEADROOM_GIB,
) -> tuple[list[str], list[str], str]:
    """Builds a bounded, self-cleaning SSH host-RAM occupier helper for G5(b) real Spark refusal.

    Returns `(launch_cmd, cleanup_cmd, pid_file_template)`. Note that `pid_file_template` is the
    `mktemp -d` template path; the resolved per-run `run_dir` and `pid_file` are emitted by the
    remote helper in its readiness JSON line and recorded in the live G5(b) receipt.

    When `worker_container` is supplied, uses a deterministic two-phase occupancy schedule after
    `run-family.sh`'s `spark-memory-probe.py` has already completed:
      1. Phase 1 (`pre_stage`): faults host RAM immediately down to `pre_stage_headroom_gib`
         (default `74 GiB` free on 128 GiB Sparks) so the target Spark's routed-expert
         `admit_worker_peak` ALWAYS succeeds while already consuming most of the excess headroom.
      2. Phase 2 (`post_expert_topup`): watches `docker logs -f <worker_container>` for the
         post-admission routed-expert load markers (plus a live `MemAvailable` drop fallback) and
         tops up remaining chunks toward `occupy_gib` while strictly honoring `safety_floor_gib`,
         so `ThpHostArena` genuinely fails with `InsufficientHeadroom` during `SparkNestPush` /
         `RemoteArenaStart(Engram)` without ever threatening routed-expert admission or OOM.

    Guarantees:
      - Zero `mlock` and strict OS safety floor (`>= 8 GiB`) so Linux OOM-killer is never triggered.
      - Self-terminates via `timeout` + internal watchdog TTL (`<= 1800 s`) and `SIGTERM`/`SIGINT` traps.
      - Paired with an unconditional remote cleanup command registered in `TeardownTracker`.
      - Zero test-only refusal hooks: induces genuine Linux `MemAvailable` pressure on one target Spark.
    """
    if not SPARK_HOST_RE.fullmatch(host):
        raise ValueError(f"invalid target Spark host {host!r} for memory occupier")
    if not math.isfinite(occupy_gib) or occupy_gib <= 0.0:
        raise ValueError(f"--g5-occupy-gib must be > 0, got {occupy_gib!r}")
    if not math.isfinite(safety_floor_gib) or safety_floor_gib < G5_MIN_OCCUPY_SAFETY_FLOOR_GIB:
        raise ValueError(
            f"--g5-occupy-safety-floor-gib must be >= {G5_MIN_OCCUPY_SAFETY_FLOOR_GIB}, got {safety_floor_gib!r}"
        )
    if not (10 <= int(ttl_s) <= G5_MAX_OCCUPY_TTL_S):
        raise ValueError(f"--g5-occupy-ttl-s must be in [10, {G5_MAX_OCCUPY_TTL_S}], got {ttl_s!r}")
    if not math.isfinite(pre_stage_headroom_gib) or pre_stage_headroom_gib < safety_floor_gib:
        raise ValueError(
            f"pre_stage_headroom_gib must be >= safety_floor_gib ({safety_floor_gib}), got {pre_stage_headroom_gib!r}"
        )
    if worker_container is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", worker_container):
        raise ValueError(f"invalid target Spark worker container name {worker_container!r}")

    safe_sess = re.sub(r"[^a-zA-Z0-9_.-]+", "-", session_id).strip(".-")[:48] or "run"
    run_token = secrets.token_hex(8)
    marker = f"cuteafd-qual-memocc-{safe_sess}-{run_token}"
    dir_template = f"/tmp/{marker}.XXXXXX"
    pid_file_template = f"{dir_template}/occupier.pid"
    req_bytes = int(occupy_gib * (1 << 30))
    floor_bytes = int(safety_floor_gib * (1 << 30))
    pre_stage_headroom_bytes = int(pre_stage_headroom_gib * (1 << 30))
    ttl_int = int(ttl_s)
    worker_markers = list(G5B_WORKER_EXPERT_LOAD_MARKERS)

    # Inline self-cleaning Python helper: validates private mode-0700 mktemp dir, writes PID/state
    # atomically with O_EXCL|O_NOFOLLOW, allocates bounded anonymous mmap chunks without mlock,
    # touches 4 KiB pages to commit physical RAM, emits readiness JSON, optionally runs Phase 2
    # post-expert-admission top-up, and cleans up on signal/exit.
    helper_py = "\n".join(
        [
            "import json, mmap, os, pathlib, signal, stat, subprocess, sys, threading, time",
            f"marker = {marker!r}",
            f"worker_container = {worker_container!r}",
            f"worker_markers = {worker_markers!r}",
            "occ_dir = pathlib.Path(os.environ['CUTEAFD_MEMOCC_DIR'])",
            "st = os.lstat(occ_dir)",
            "if (not stat.S_ISDIR(st.st_mode)) or stat.S_ISLNK(st.st_mode) or st.st_uid != os.getuid() or (st.st_mode & 0o777) != 0o700:",
            "  raise RuntimeError(f'unsafe occupier directory: {occ_dir}')",
            "pid_path = occ_dir / 'occupier.pid'",
            "state_path = occ_dir / 'state.json'",
            "state_tmp_path = occ_dir / 'state.json.phase2'",
            "def _write_excl(p, txt):",
            "  fd = os.open(str(p), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)",
            "  with os.fdopen(fd, 'w', encoding='utf-8') as fh:",
            "    fh.write(txt)",
            f"req_bytes, floor_bytes, pre_stage_headroom_bytes, ttl_s = {req_bytes}, {floor_bytes}, {pre_stage_headroom_bytes}, {ttl_int}",
            "stop = [False]",
            "log_proc_ref = [None]",
            "def _on_sig(_s, _f):",
            "  stop[0] = True",
            "signal.signal(signal.SIGTERM, _on_sig)",
            "signal.signal(signal.SIGINT, _on_sig)",
            "def _mem_avail():",
            "  for ln in pathlib.Path('/proc/meminfo').read_text().splitlines():",
            "    if ln.startswith('MemAvailable:'):",
            "      return int(ln.split()[1]) * 1024",
            "  return 0",
            "def _stop_log_proc():",
            "  lp = log_proc_ref[0]",
            "  log_proc_ref[0] = None",
            "  if lp is not None:",
            "    try:",
            "      lp.terminate()",
            "      lp.wait(timeout=2)",
            "    except Exception:",
            "      try:",
            "        lp.kill()",
            "      except Exception:",
            "        pass",
            "bufs = []",
            "chunk = 64 * 1024 * 1024",
            "occ_state = {'occupied': 0}",
            "def _fault_until(target_bytes, active_floor_bytes):",
            "  while occ_state['occupied'] < target_bytes and not stop[0]:",
            "    cur = _mem_avail()",
            "    avail_for_occ = cur - active_floor_bytes",
            "    if avail_for_occ < 4096:",
            "      break",
            "    sz = min(chunk, target_bytes - occ_state['occupied'], avail_for_occ)",
            "    sz = (sz // 4096) * 4096",
            "    if sz <= 0:",
            "      break",
            "    m = mmap.mmap(-1, sz, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)",
            "    mv = memoryview(m)",
            "    mv[::4096] = b'\\x01' * (sz // 4096)",
            "    mv.release()",
            "    bufs.append(m)",
            "    occ_state['occupied'] += sz",
            "before = _mem_avail()",
            "full_target = min(req_bytes, max(0, before - floor_bytes))",
            "pre_stage_floor = max(floor_bytes, pre_stage_headroom_bytes)",
            "active_phase1_floor = pre_stage_floor if worker_container else floor_bytes",
            "insufficient_headroom = (before <= active_phase1_floor)",
            "if worker_container:",
            "  phase1_target = 0 if insufficient_headroom else min(req_bytes, max(0, before - pre_stage_floor))",
            "  two_phase = (not insufficient_headroom) and (phase1_target < full_target)",
            "else:",
            "  phase1_target = 0 if insufficient_headroom else full_target",
            "  two_phase = False",
            "_write_excl(pid_path, str(os.getpid()) + '\\n')",
            "def _emit_aborted(after_bytes, err_msg):",
            "  info = {",
            "    'status': 'aborted', 'phase': 'aborted_insufficient_starting_headroom',",
            "    'error': err_msg,",
            "    'two_phase': bool(worker_container), 'pid': os.getpid(), 'marker': marker,",
            "    'run_dir': str(occ_dir), 'pid_file': str(pid_path), 'requested_bytes': req_bytes,",
            "    'safety_floor_bytes': floor_bytes,",
            "    'occupied_bytes': 0, 'phase1_occupied_bytes': 0,",
            "    'mem_available_before_bytes': before, 'mem_available_after_bytes': after_bytes, 'ttl_s': ttl_s,",
            "  }",
            "  if worker_container:",
            "    info['worker_container'] = worker_container",
            "    info['pre_stage_headroom_bytes'] = pre_stage_headroom_bytes",
            "  _write_excl(state_path, json.dumps(info) + '\\n')",
            "  print(json.dumps(info), flush=True)",
            "try:",
            "  if insufficient_headroom:",
            "    floor_label = 'pre_stage_headroom' if worker_container else 'safety_floor'",
            "    _emit_aborted(before, f'insufficient starting MemAvailable ({before / (1 << 30):.2f} GiB <= required {floor_label} {active_phase1_floor / (1 << 30):.2f} GiB)')",
            "  else:",
            "    deadline = time.monotonic() + ttl_s",
            "    _fault_until(phase1_target, active_phase1_floor)",
            "    phase1_occupied = occ_state['occupied']",
            "    after = _mem_avail()",
            "    if phase1_occupied <= 0:",
            "      floor_label = 'pre_stage_headroom' if worker_container else 'safety_floor'",
            "      _emit_aborted(after, f'Phase 1 occupied 0 bytes (MemAvailable before={before / (1 << 30):.2f} GiB, after={after / (1 << 30):.2f} GiB, required {floor_label}={active_phase1_floor / (1 << 30):.2f} GiB)')",
            "    else:",
            "      if worker_container and phase1_occupied < full_target:",
            "        two_phase = True",
            "      info = {",
            "        'status': 'occupied', 'phase': 'pre_stage' if two_phase else 'complete',",
            "        'two_phase': two_phase, 'pid': os.getpid(), 'marker': marker,",
            "        'run_dir': str(occ_dir), 'pid_file': str(pid_path), 'requested_bytes': req_bytes,",
            "        'safety_floor_bytes': floor_bytes, 'occupied_bytes': phase1_occupied,",
            "        'phase1_occupied_bytes': phase1_occupied,",
            "        'mem_available_before_bytes': before, 'mem_available_after_bytes': after, 'ttl_s': ttl_s,",
            "      }",
            "      if worker_container:",
            "        info['worker_container'] = worker_container",
            "        info['pre_stage_headroom_bytes'] = pre_stage_headroom_bytes",
            "      _write_excl(state_path, json.dumps(info) + '\\n')",
            "      print(json.dumps(info), flush=True)",
            "      if two_phase and worker_container and not stop[0] and time.monotonic() < deadline:",
            "        phase2_trigger = [None]",
            "        def _watch_worker_logs():",
            "          while not stop[0] and time.monotonic() < deadline and phase2_trigger[0] is None:",
            "            try:",
            "              chk = subprocess.run(['docker', 'inspect', '-f', '{{.State.Running}}', worker_container], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=5, check=False)",
            "            except Exception:",
            "              time.sleep(0.25)",
            "              continue",
            "            if chk.returncode != 0 or chk.stdout.strip().lower() != 'true':",
            "              time.sleep(0.25)",
            "              continue",
            "            try:",
            "              lp = subprocess.Popen(['docker', 'logs', '-f', worker_container], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)",
            "              log_proc_ref[0] = lp",
            "              if lp.stdout is not None:",
            "                for ln in lp.stdout:",
            "                  if stop[0] or time.monotonic() >= deadline:",
            "                    break",
            "                  for mk in worker_markers:",
            "                    if mk in ln:",
            "                      phase2_trigger[0] = f'log:{mk}'",
            "                      return",
            "            except Exception:",
            "              time.sleep(0.25)",
            "            finally:",
            "              _stop_log_proc()",
            "            if phase2_trigger[0] is None:",
            "              time.sleep(0.25)",
            "        wt = threading.Thread(target=_watch_worker_logs, daemon=True)",
            "        wt.start()",
            "        while not stop[0] and time.monotonic() < deadline and phase2_trigger[0] is None:",
            "          if after - _mem_avail() >= (12 << 30):",
            "            phase2_trigger[0] = 'mem_drop_12gib'",
            "            break",
            "          time.sleep(0.1)",
            "        _stop_log_proc()",
            "        if phase2_trigger[0] is not None and not stop[0] and time.monotonic() < deadline:",
            "          if phase2_trigger[0].startswith('log:'):",
            "            wait_end = min(deadline, time.monotonic() + 1.5)",
            "            while not stop[0] and time.monotonic() < wait_end and (after - _mem_avail()) < (4 << 30):",
            "              time.sleep(0.05)",
            "          _fault_until(req_bytes, floor_bytes)",
            "          after2 = _mem_avail()",
            "          info2 = dict(info, phase='post_expert_topup', occupied_bytes=occ_state['occupied'], mem_available_after_bytes=after2, phase2_trigger=phase2_trigger[0])",
            "          try:",
            "            state_tmp_path.unlink(missing_ok=True)",
            "            _write_excl(state_tmp_path, json.dumps(info2) + '\\n')",
            "            os.replace(state_tmp_path, state_path)",
            "          except Exception:",
            "            pass",
            "          print(json.dumps(info2), flush=True)",
            "      while not stop[0] and time.monotonic() < deadline:",
            "        time.sleep(0.25)",
            "finally:",
            "  _stop_log_proc()",
            "  for m in bufs:",
            "    try:",
            "      m.close()",
            "    except Exception:",
            "      pass",
            "  for p in (pid_path, state_path, state_tmp_path):",
            "    try:",
            "      p.unlink(missing_ok=True)",
            "    except Exception:",
            "      pass",
            "  try:",
            "    occ_dir.rmdir()",
            "  except Exception:",
            "    pass",
        ]
    )
    quoted_marker = shlex.quote(marker)
    remote_exec = shlex.join(
        [
            "timeout",
            "--signal=TERM",
            "--kill-after=5s",
            str(ttl_int + 15),
            "python3",
            "-c",
            helper_py,
        ]
    )
    remote_launch = (
        f"set -eu; "
        f"occ_dir=$(mktemp -d {shlex.quote(dir_template)}); "
        f'chmod 700 "$occ_dir"; '
        f'exec env CUTEAFD_MEMOCC_DIR="$occ_dir" CUTEAFD_MEMOCC_MARKER={quoted_marker} {remote_exec}'
    )
    launch_cmd = [*SSH_COMMON_OPTS, host, remote_launch]
    cleanup_shell = (
        "uid=$(id -u); "
        f"for d in /tmp/{marker}.*; do "
        'if [ -d "$d" ] && [ ! -L "$d" ] && [ "$(stat -c \'%u\' "$d" 2>/dev/null || true)" = "$uid" ]; then '
        'pf="$d/occupier.pid"; '
        'if [ -f "$pf" ] && [ ! -L "$pf" ] && [ "$(stat -c \'%u\' "$pf" 2>/dev/null || true)" = "$uid" ]; then '
        'pid=$(cat "$pf" 2>/dev/null || true); '
        'case "$pid" in \'\'|*[!0-9]*) pid="";; esac; '
        'if [ -n "$pid" ] && [ -d "/proc/$pid" ] '
        '&& [ "$(stat -c \'%u\' "/proc/$pid" 2>/dev/null || true)" = "$uid" ] '
        f'&& tr \'\\0\' \' \' < "/proc/$pid/cmdline" 2>/dev/null | grep -Fq -- {quoted_marker}; then '
        'kill -TERM "$pid" >/dev/null 2>&1 || true; '
        "sleep 1; "
        'if [ -d "/proc/$pid" ] '
        '&& [ "$(stat -c \'%u\' "/proc/$pid" 2>/dev/null || true)" = "$uid" ] '
        f'&& tr \'\\0\' \' \' < "/proc/$pid/cmdline" 2>/dev/null | grep -Fq -- {quoted_marker}; then '
        'kill -KILL "$pid" >/dev/null 2>&1 || true; '
        "fi; "
        "fi; "
        "fi; "
        'rm -rf -- "$d" >/dev/null 2>&1 || true; '
        "fi; "
        "done"
    )
    cleanup_cmd = [*SSH_COMMON_OPTS, host, cleanup_shell]
    return launch_cmd, cleanup_cmd, pid_file_template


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


MAX_CONTEXT_TOKENS_LIMIT = 1_048_576


def g3_context_tokens(config: Mapping[str, str], pool_tokens: int) -> int | None:
    """`MAX_CONTEXT_TOKENS` cap for a G3 arm whose pool is bounded at `pool_tokens`.

    A serving launch refuses a selected context larger than its pool (`pool.maximum_tokens() <
    context` in V4.1 admission; V4.1's default `auto` context reaches 1M tokens). Cap
    `MAX_CONTEXT_TOKENS` to `min(existing_max_context, pool_tokens)`, or `pool_tokens` when
    unset/`auto` and below `MAX_CONTEXT_TOKENS_LIMIT` (`1048576`, the launcher's upper bound).
    Returns `None` only when `MAX_CONTEXT_TOKENS` is unset/`auto` and `pool_tokens >= 1048576`
    (so `auto` already fits without exceeding `run-family.sh`'s `1..1048576` validator).
    """
    if pool_tokens < 1:
        raise ValueError(f"--g3-pool-tokens must be >= 1, got {pool_tokens}")
    raw = config.get("MAX_CONTEXT_TOKENS", "").strip()
    if not raw or raw == "auto":
        return pool_tokens if pool_tokens < MAX_CONTEXT_TOKENS_LIMIT else None
    try:
        explicit = int(raw)
    except ValueError:
        raise ValueError(
            f"--g3-pool-tokens {pool_tokens}: the config's MAX_CONTEXT_TOKENS={raw!r} is not a token count"
        ) from None
    if explicit < 1:
        raise ValueError(
            f"--g3-pool-tokens {pool_tokens}: the config's MAX_CONTEXT_TOKENS={raw!r} must be >= 1"
        )
    return min(explicit, pool_tokens)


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
    if topology.addr and topology.addr != "0.0.0.0:8000":
        launch_cmd += ["--set", f"ADDR={topology.addr}"]
    if topology.expert_port and topology.expert_port != 19441:
        launch_cmd += ["--set", f"EXPERT_PORT={topology.expert_port}"]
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
    if args.g3_pool_tokens is not None and args.g3_pool_tokens < 1:
        raise ValueError(f"--g3-pool-tokens must be >= 1, got {args.g3_pool_tokens}")
    if not (0.0 <= args.max_throttle_fraction <= 1.0):
        raise ValueError(f"--max-throttle-fraction must be in [0.0, 1.0], got {args.max_throttle_fraction}")
    if args.memory_leak_tolerance_bytes < 0:
        raise ValueError(f"--memory-leak-tolerance-bytes must be >= 0, got {args.memory_leak_tolerance_bytes}")
    if getattr(args, "live_fail_closed", False) and getattr(args, "dry_run_fail_closed", False):
        raise ValueError("--live-fail-closed and --dry-run-fail-closed are mutually exclusive")

    engram_encoding = getattr(args, "engram_encoding", "fp8")
    if engram_encoding not in VALID_ENGRAM_ENCODINGS:
        raise ValueError(
            f"--engram-encoding must be one of {list(VALID_ENGRAM_ENCODINGS)}, got {engram_encoding!r}"
        )
    g5_subtests = getattr(args, "g5_subtests", "both")
    if g5_subtests not in VALID_G5_SUBTESTS:
        raise ValueError(f"--g5-subtests must be one of {list(VALID_G5_SUBTESTS)}, got {g5_subtests!r}")
    forbid_fault_hooks = "g5-fault" in stages and g5_subtests in ("memory-refusal", "both")
    candidate_auto = bool(getattr(args, "candidate_auto", False))
    wip_cargo_features = validate_wip_cargo_features(
        getattr(args, "wip_cargo_features", None),
        forbid_fault_hooks=forbid_fault_hooks,
    )

    g2_max_kl_delta = float(getattr(args, "g2_max_kl_delta", 0.0))
    if not math.isfinite(g2_max_kl_delta) or g2_max_kl_delta < 0.0:
        raise ValueError(f"--g2-max-kl-delta must be finite and >= 0.0, got {g2_max_kl_delta!r}")

    g3_perf_modes = parse_g3_perf_modes(str(getattr(args, "g3_perf_mode", "all")))
    g3_perf_mode = (
        "all"
        if len(g3_perf_modes) == len(G3_PERF_ATOMIC_MODES) and set(g3_perf_modes) == set(G3_PERF_ATOMIC_MODES)
        else ",".join(g3_perf_modes)
    )
    g3_8k_pairs = int(getattr(args, "g3_8k_pairs", G3_DEFAULT_8K_PAIRS))
    if g3_8k_pairs < 1:
        raise ValueError(f"--g3-8k-pairs must be >= 1, got {g3_8k_pairs}")
    g3_32k_aa_launches = int(getattr(args, "g3_32k_aa_launches", G3_DEFAULT_32K_AA_LAUNCHES))
    if g3_32k_aa_launches < 3:
        raise ValueError(f"--g3-32k-aa-launches must be >= 3, got {g3_32k_aa_launches}")
    g3_32k_pairs = int(getattr(args, "g3_32k_pairs", G3_DEFAULT_8K_PAIRS))
    if g3_32k_pairs < 1:
        raise ValueError(f"--g3-32k-pairs must be >= 1, got {g3_32k_pairs}")
    g3_pair_order = getattr(args, "g3_pair_order", "abba")
    if g3_pair_order not in VALID_G3_PAIR_ORDERS:
        raise ValueError(f"--g3-pair-order must be one of {list(VALID_G3_PAIR_ORDERS)}, got {g3_pair_order!r}")
    g3_decode_concurrencies = parse_decode_concurrencies(
        getattr(args, "g3_decode_concurrencies", ",".join(str(c) for c in G3_DEFAULT_DECODE_CONCURRENCIES))
    )
    g3_stop_bar_ratio = float(getattr(args, "g3_stop_bar_ratio", G3_STOP_BAR_RATIO))
    if not math.isfinite(g3_stop_bar_ratio) or not (0.0 < g3_stop_bar_ratio <= 1.0):
        raise ValueError(f"--g3-stop-bar-ratio must be in (0.0, 1.0], got {g3_stop_bar_ratio!r}")

    g4_max_read_us = float(getattr(args, "g4_max_read_us_per_rank", G4_MAX_DECODE_READ_US_PER_RANK))
    if not math.isfinite(g4_max_read_us) or g4_max_read_us <= 0.0:
        raise ValueError(f"--g4-max-read-us-per-rank must be > 0, got {g4_max_read_us!r}")
    g4_max_cpu_delta = float(getattr(args, "g4_max_spark_cpu_delta_pct", G4_MAX_SPARK_CPU_DELTA_PCT))
    if not math.isfinite(g4_max_cpu_delta) or g4_max_cpu_delta <= 0.0:
        raise ValueError(f"--g4-max-spark-cpu-delta-pct must be > 0, got {g4_max_cpu_delta!r}")
    g4_max_tpot_reg = float(getattr(args, "g4_max_tpot_p99_regression_pct", G4_MAX_MOE_TPOT_P99_REGRESSION_PCT))
    if not math.isfinite(g4_max_tpot_reg) or g4_max_tpot_reg < 0.0:
        raise ValueError(f"--g4-max-tpot-p99-regression-pct must be >= 0, got {g4_max_tpot_reg!r}")

    g5_max_drain_ms = float(getattr(args, "g5_max_drain_ms", G5_MAX_DRAIN_MS))
    if not math.isfinite(g5_max_drain_ms) or g5_max_drain_ms <= 0.0:
        raise ValueError(f"--g5-max-drain-ms must be > 0, got {g5_max_drain_ms!r}")
    g5_max_inflight_drain_ms = float(
        getattr(args, "g5_max_inflight_drain_ms", G5A_MAX_POST_KILL_INFLIGHT_DRAIN_MS)
    )
    if not math.isfinite(g5_max_inflight_drain_ms) or g5_max_inflight_drain_ms <= 0.0:
        raise ValueError(
            f"--g5-max-inflight-drain-ms must be > 0, got {g5_max_inflight_drain_ms!r}"
        )
    g5a_fault_mode_arg = str(getattr(args, "g5a_fault_mode", "auto"))
    if g5a_fault_mode_arg not in VALID_G5A_FAULT_MODE_ARGS:
        raise ValueError(
            f"--g5a-fault-mode must be one of {list(VALID_G5A_FAULT_MODE_ARGS)}, got {g5a_fault_mode_arg!r}"
        )
    g5_occupy_gib = float(getattr(args, "g5_occupy_gib", G5_DEFAULT_OCCUPY_GIB))
    g5_occupy_safety_floor_gib = float(
        getattr(args, "g5_occupy_safety_floor_gib", G5_DEFAULT_OCCUPY_SAFETY_FLOOR_GIB)
    )
    g5_occupy_ttl_s = int(getattr(args, "g5_occupy_ttl_s", G5_DEFAULT_OCCUPY_TTL_S))

    g6_census_tol_mib = float(getattr(args, "g6_census_tolerance_mib", G6_DEFAULT_CENSUS_TOLERANCE_MIB))
    if not math.isfinite(g6_census_tol_mib) or g6_census_tol_mib < 0.0:
        raise ValueError(f"--g6-census-tolerance-mib must be >= 0, got {g6_census_tol_mib!r}")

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
    detected_card_class = detect_rtx_card_class(
        topology.coordinator_gpus,
        gpu_memory_cap=topology.gpu_memory_cap,
    )
    topo_summary = build_topology_summary(
        topology,
        encoding=engram_encoding,
        rtx_card_class=detected_card_class,
    )

    host_cache_bytes = validate_host_cache_bytes(
        args.host_cache_bytes,
        require_enabled=("g3-hostcache" in stages),
    )

    rdma_overrides, rdma_env = _build_rdma_env_overrides(args, topology)
    candidate_feature_env: dict[str, str] = (
        {"CUTEAFD_WIP_CARGO_FEATURES": wip_cargo_features} if wip_cargo_features else {}
    )
    candidate_engram_mode = "auto" if candidate_auto else "spark"
    engram_fill_modes = ["sparknest", "mount"] if args.engram_fill == "both" else [args.engram_fill]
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
                cand_extra = {**rdma_env, **candidate_feature_env, "CUTEAFD_BENCH_NONCE_SEED": pseed}
                mount_note: str | None = None
                if fill_mode == "mount":
                    cand_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
                    if args.mount_hf_home:
                        cand_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
                    else:
                        mount_note = (
                            "CUTEAFD_SPARKNEST_RUN_DIR disabled; supply --mount-hf-home pointing at a "
                            "non-SparkNest checkpoint mirror on real hardware to guarantee SparkLocalMount"
                        )
                cand_cmd, cand_stop, cand_env, cand_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=str(config_path),
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=[
                        ("ENGRAM_PLACEMENT", candidate_engram_mode),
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
                        label=f"ENGRAM_PLACEMENT={candidate_engram_mode} ({fill_mode})",
                        engram_placement=candidate_engram_mode,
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
                        mount_hf_home_note=mount_note,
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
                capped_ctx = g3_context_tokens(config, args.g3_pool_tokens)
                if capped_ctx is not None:
                    common_pairs.append(("MAX_CONTEXT_TOKENS", str(capped_ctx)))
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

    g2_fidelity_arms: list[ArmSpec] = []
    if "g2-fidelity" in stages:
        seeds = derive_pair_seeds(nonce_seed, "g2-fidelity", args.repeats)
        pair_seeds["g2-fidelity"] = seeds
        for pair_idx, pseed in enumerate(seeds):
            base_cmd, base_stop, base_env, base_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=str(config_path),
                wip_slot=args.wip,
                topology=topology,
                set_pairs=[
                    ("ENGRAM_PLACEMENT", "local"),
                    ("ENGRAM_WARM", "off"),
                    ("ENABLE_BENCH", "on"),
                ],
                extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": pseed},
                ready_timeout_s=args.ready_timeout_s,
                explicit_instance_or_hosts=explicit_override,
            )
            base_arm = ArmSpec(
                stage="g2-fidelity",
                pair_index=pair_idx,
                arm_id=f"g2-fidelity-p{pair_idx}-local",
                role="baseline",
                label=f"G2 Fidelity local ({topo_summary['label']} {engram_encoding})",
                engram_placement="local",
                engram_fill=None,
                host_cache_placement=None,
                host_cache_bytes=None,
                nonce_seed=pseed,
                config_path=str(config_path),
                launch_command=base_cmd,
                stop_command=base_stop,
                launch_env=base_env,
                expected_spark_owners=[],
                fallback_cleanup_commands=base_fb,
            )
            fid_cands: list[ArmSpec] = []
            for fill_mode in engram_fill_modes:
                cand_extra = {**rdma_env, **candidate_feature_env, "CUTEAFD_BENCH_NONCE_SEED": pseed}
                mount_note = None
                if fill_mode == "mount":
                    cand_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
                    if args.mount_hf_home:
                        cand_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
                    else:
                        mount_note = (
                            "CUTEAFD_SPARKNEST_RUN_DIR disabled; supply --mount-hf-home pointing at a "
                            "non-SparkNest checkpoint mirror on real hardware to guarantee SparkLocalMount"
                        )
                cand_cmd, cand_stop, cand_env, cand_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=str(config_path),
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=[
                        ("ENGRAM_PLACEMENT", candidate_engram_mode),
                        ("ENGRAM_WARM", "off"),
                        ("ENABLE_BENCH", "on"),
                    ],
                    extra_env=cand_extra,
                    ready_timeout_s=args.ready_timeout_s,
                    explicit_instance_or_hosts=explicit_override,
                )
                fid_cands.append(
                    ArmSpec(
                        stage="g2-fidelity",
                        pair_index=pair_idx,
                        arm_id=f"g2-fidelity-p{pair_idx}-{candidate_engram_mode}-{fill_mode}",
                        role="candidate",
                        label=f"G2 Fidelity {candidate_engram_mode} ({fill_mode}, {topo_summary['label']} {engram_encoding})",
                        engram_placement=candidate_engram_mode,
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
                        mount_hf_home_note=mount_note,
                    )
                )
            if interleave and pair_idx % 2 == 1:
                g2_fidelity_arms.extend(fid_cands)
                g2_fidelity_arms.append(base_arm)
            else:
                g2_fidelity_arms.append(base_arm)
                g2_fidelity_arms.extend(fid_cands)

    g3_perf_plan: dict[str, Any] = {}
    if "g3-perf" in stages:
        primary_fill = engram_fill_modes[0]
        run_8k = "ab-8k" in g3_perf_modes
        run_32k_aa = "aa-32k" in g3_perf_modes
        run_32k_ab = "ab-32k" in g3_perf_modes
        run_decode = "decode" in g3_perf_modes

        def _build_perf_pair_specs(
            cell_name: str,
            n_pairs: int,
            *,
            extra_set_pairs: Sequence[tuple[str, str]] = (),
        ) -> list[dict[str, Any]]:
            seeds_cell = derive_pair_seeds(nonce_seed, f"g3-perf-{cell_name}", n_pairs)
            pair_seeds[f"g3-perf:{cell_name}"] = seeds_cell
            orders = build_balanced_pair_order(n_pairs, mode=g3_pair_order)
            specs: list[dict[str, Any]] = []
            for p_idx, (pseed, order) in enumerate(zip(seeds_cell, orders)):
                base_cmd, base_stop, base_env, base_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=str(config_path),
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=[("ENGRAM_PLACEMENT", "local"), ("ENGRAM_WARM", "off"), *extra_set_pairs],
                    extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": pseed},
                    ready_timeout_s=args.ready_timeout_s,
                    explicit_instance_or_hosts=explicit_override,
                )
                cand_extra = {**rdma_env, **candidate_feature_env, "CUTEAFD_BENCH_NONCE_SEED": pseed}
                if primary_fill == "mount":
                    cand_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
                    if args.mount_hf_home:
                        cand_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
                cand_cmd, cand_stop, cand_env, cand_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=str(config_path),
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=[("ENGRAM_PLACEMENT", candidate_engram_mode), ("ENGRAM_WARM", "off"), *extra_set_pairs],
                    extra_env=cand_extra,
                    ready_timeout_s=args.ready_timeout_s,
                    explicit_instance_or_hosts=explicit_override,
                )
                base_arm = ArmSpec(
                    stage="g3-perf",
                    pair_index=p_idx,
                    arm_id=f"g3-perf-{cell_name}-p{p_idx}-local",
                    role="baseline",
                    label=f"G3 {cell_name} local",
                    engram_placement="local",
                    engram_fill=None,
                    host_cache_placement=None,
                    host_cache_bytes=None,
                    nonce_seed=pseed,
                    config_path=str(config_path),
                    launch_command=base_cmd,
                    stop_command=base_stop,
                    launch_env=base_env,
                    expected_spark_owners=[],
                    fallback_cleanup_commands=base_fb,
                )
                cand_arm = ArmSpec(
                    stage="g3-perf",
                    pair_index=p_idx,
                    arm_id=f"g3-perf-{cell_name}-p{p_idx}-{candidate_engram_mode}-{primary_fill}",
                    role="candidate",
                    label=f"G3 {cell_name} {candidate_engram_mode} ({primary_fill})",
                    engram_placement=candidate_engram_mode,
                    engram_fill=primary_fill,
                    host_cache_placement=None,
                    host_cache_bytes=None,
                    nonce_seed=pseed,
                    config_path=str(config_path),
                    launch_command=cand_cmd,
                    stop_command=cand_stop,
                    launch_env=cand_env,
                    expected_spark_owners=[OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION],
                    fallback_cleanup_commands=cand_fb,
                )
                ordered_arms = [asdict(base_arm), asdict(cand_arm)] if order == "AB" else [asdict(cand_arm), asdict(base_arm)]
                specs.append(
                    {
                        "pair_index": p_idx,
                        "nonce_seed": pseed,
                        "order": order,
                        "arms": ordered_arms,
                    }
                )
            return specs

        aa_32k_launches: list[dict[str, Any]] = []
        if run_32k_aa:
            aa_seeds = derive_pair_seeds(nonce_seed, "g3-perf-aa32k", g3_32k_aa_launches)
            pair_seeds["g3-perf:aa-32k"] = aa_seeds
            for l_idx, lseed in enumerate(aa_seeds):
                aa_cmd, aa_stop, aa_env, aa_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=str(config_path),
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=[("ENGRAM_PLACEMENT", "local"), ("ENGRAM_WARM", "off")],
                    extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": lseed},
                    ready_timeout_s=args.ready_timeout_s,
                    explicit_instance_or_hosts=explicit_override,
                )
                aa_32k_launches.append(
                    asdict(
                        ArmSpec(
                            stage="g3-perf",
                            pair_index=l_idx,
                            arm_id=f"g3-perf-aa32k-l{l_idx}-local",
                            role="baseline",
                            label=f"G3 32K A/A launch {l_idx}",
                            engram_placement="local",
                            engram_fill=None,
                            host_cache_placement=None,
                            host_cache_bytes=None,
                            nonce_seed=lseed,
                            config_path=str(config_path),
                            launch_command=aa_cmd,
                            stop_command=aa_stop,
                            launch_env=aa_env,
                            expected_spark_owners=[],
                            fallback_cleanup_commands=aa_fb,
                        )
                    )
                )

        g3_perf_plan = {
            "mode": g3_perf_mode,
            "modes": list(g3_perf_modes),
            "pair_order": g3_pair_order,
            "stop_bar_ratio": g3_stop_bar_ratio,
            "require_zero_steady_state_graph_captures": True,
            "exclude_warmup_batch_per_concurrency": True,
            "prefill_8k_pairs_count": g3_8k_pairs if run_8k else 0,
            "prefill_8k_pairs": _build_perf_pair_specs("prefill-8k", g3_8k_pairs) if run_8k else [],
            "aa_32k_launch_count": g3_32k_aa_launches if run_32k_aa else 0,
            "aa_32k_launches": aa_32k_launches,
            "prefill_32k_pairs_count": g3_32k_pairs if run_32k_ab else 0,
            "prefill_32k_pairs": _build_perf_pair_specs("prefill-32k", g3_32k_pairs) if run_32k_ab else [],
            "decode_concurrencies": g3_decode_concurrencies if run_decode else [],
            "decode_set_overrides": dict(G3_DECODE_SET_OVERRIDES) if run_decode else {},
            "decode_pairs": (
                _build_perf_pair_specs(
                    "decode",
                    max(args.repeats, 3),
                    extra_set_pairs=G3_DECODE_SET_OVERRIDES,
                )
                if run_decode
                else []
            ),
        }

    g4_interference_plan: dict[str, Any] = {}
    if "g4-interference" in stages:
        primary_fill = engram_fill_modes[0]
        g4_seed = f"{nonce_seed}-g4-interference"
        pair_seeds["g4-interference"] = [g4_seed]
        g4_extra = {**rdma_env, **candidate_feature_env, "CUTEAFD_BENCH_NONCE_SEED": g4_seed}
        if primary_fill == "mount":
            g4_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
            if args.mount_hf_home:
                g4_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
        g4_base_cmd, g4_base_stop, g4_base_env, g4_base_fb = _make_launch_and_stop(
            repo_root=repo_root,
            config_path=str(config_path),
            wip_slot=args.wip,
            topology=topology,
            set_pairs=[("ENGRAM_PLACEMENT", "local"), ("ENGRAM_WARM", "off")],
            extra_env=dict(g4_extra),
            ready_timeout_s=args.ready_timeout_s,
            explicit_instance_or_hosts=explicit_override,
        )
        g4_base_arm = ArmSpec(
            stage="g4-interference",
            pair_index=0,
            arm_id="g4-interference-local",
            role="baseline",
            label=f"G4 Interference local baseline ({topo_summary['label']})",
            engram_placement="local",
            engram_fill=None,
            host_cache_placement=None,
            host_cache_bytes=None,
            nonce_seed=g4_seed,
            config_path=str(config_path),
            launch_command=g4_base_cmd,
            stop_command=g4_base_stop,
            launch_env=g4_base_env,
            expected_spark_owners=[],
            fallback_cleanup_commands=g4_base_fb,
        )
        g4_cmd, g4_stop, g4_env_full, g4_fb = _make_launch_and_stop(
            repo_root=repo_root,
            config_path=str(config_path),
            wip_slot=args.wip,
            topology=topology,
            set_pairs=[("ENGRAM_PLACEMENT", candidate_engram_mode), ("ENGRAM_WARM", "off")],
            extra_env=dict(g4_extra),
            ready_timeout_s=args.ready_timeout_s,
            explicit_instance_or_hosts=explicit_override,
        )
        g4_arm = ArmSpec(
            stage="g4-interference",
            pair_index=0,
            arm_id=f"g4-interference-{candidate_engram_mode}-{primary_fill}",
            role="candidate",
            label=f"G4 Interference {candidate_engram_mode} ({primary_fill}, {topo_summary['label']})",
            engram_placement=candidate_engram_mode,
            engram_fill=primary_fill,
            host_cache_placement=None,
            host_cache_bytes=None,
            nonce_seed=g4_seed,
            config_path=str(config_path),
            launch_command=g4_cmd,
            stop_command=g4_stop,
            launch_env=g4_env_full,
            expected_spark_owners=[OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION],
            fallback_cleanup_commands=g4_fb,
        )
        g4_interference_plan = {
            "comparison_mode": "matched_burst_spark_vs_local",
            "baseline_arm": asdict(g4_base_arm),
            "arm": asdict(g4_arm),
            "budgets": {
                "max_decode_read_us_per_rank": g4_max_read_us,
                "max_spark_cpu_delta_pct": g4_max_cpu_delta,
                "max_moe_tpot_p99_regression_pct": g4_max_tpot_reg,
            },
            "spark_cpu_probe_commands": {
                host: [*SSH_COMMON_OPTS, host, "head -n 1 /proc/stat"]
                for host in topology.spark_hosts
            },
        }

    g5_fault_plan: dict[str, Any] = {}
    if "g5-fault" in stages:
        if not topology.spark_hosts:
            raise ValueError("g5-fault requires at least one configured Spark host")
        target_spark = getattr(args, "g5_target_spark", None) or topology.spark_hosts[-1]
        if target_spark not in topology.spark_hosts:
            raise ValueError(
                f"--g5-target-spark={target_spark!r} must be one of configured Spark hosts {topology.spark_hosts}"
            )
        target_rank = topology.spark_hosts.index(target_spark)
        sibling_sparks = [h for h in topology.spark_hosts if h != target_spark]
        coord_container = f"cuteafd-coordinator-{topology.instance}" if topology.instance else "cuteafd-coordinator"
        target_worker_container = f"cuteafd-spark-expert-{target_spark}-{topology.expert_port}"
        primary_fill = engram_fill_modes[0]

        g5_seed = f"{nonce_seed}-g5-fault"
        pair_seeds["g5-fault"] = [g5_seed]

        g5a_plan: dict[str, Any] | None = None
        if g5_subtests in ("kill", "both"):
            g5a_extra = {**rdma_env, **candidate_feature_env, "CUTEAFD_BENCH_NONCE_SEED": f"{g5_seed}-g5a"}
            if primary_fill == "mount":
                g5a_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
                if args.mount_hf_home:
                    g5a_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
            g5a_cmd, g5a_stop, g5a_env, g5a_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=str(config_path),
                wip_slot=args.wip,
                topology=topology,
                set_pairs=[("ENGRAM_PLACEMENT", "spark"), ("ENGRAM_WARM", "off")],
                extra_env=g5a_extra,
                ready_timeout_s=args.ready_timeout_s,
                explicit_instance_or_hosts=explicit_override,
            )
            g5a_arm = ArmSpec(
                stage="g5-fault",
                pair_index=0,
                arm_id="g5a-mid-burst-kill",
                role="candidate",
                label=f"G5(a) Mid-burst Spark kill ({target_spark})",
                engram_placement="spark",
                engram_fill=primary_fill,
                host_cache_placement=None,
                host_cache_bytes=None,
                nonce_seed=f"{g5_seed}-g5a",
                config_path=str(config_path),
                launch_command=g5a_cmd,
                stop_command=g5a_stop,
                launch_env=g5a_env,
                expected_spark_owners=[OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION],
                fallback_cleanup_commands=g5a_fb,
            )
            g5a_fault_mode = resolve_g5a_fault_mode(g5a_fault_mode_arg, config, topology)
            g5a_plan = {
                "arm": asdict(g5a_arm),
                "fault_mode": g5a_fault_mode,
                "target_spark_host": target_spark,
                "target_spark_rank": target_rank,
                "target_worker_container": target_worker_container,
                "coordinator_container": coord_container,
                "kill_command": [*SSH_COMMON_OPTS, target_spark, f"docker kill {shlex.quote(target_worker_container)}"],
                "coordinator_logs_command": ["docker", "logs", coord_container],
                "max_drain_ms": g5_max_drain_ms,
                "max_post_kill_inflight_drain_ms": g5_max_inflight_drain_ms,
            }

        g5b_plan: dict[str, Any] | None = None
        if g5_subtests in ("memory-refusal", "both"):
            # G5(b) runs ENGRAM_PLACEMENT=auto on the default build (plus any optional non-fault
            # --wip-cargo-features) and NEVER uses synthetic refusal hooks.
            g5b_features_csv = validate_wip_cargo_features(wip_cargo_features, forbid_fault_hooks=True)
            occ_launch, occ_cleanup, occ_pid_file = build_spark_memory_occupier_commands(
                host=target_spark,
                session_id=session_id,
                occupy_gib=g5_occupy_gib,
                safety_floor_gib=g5_occupy_safety_floor_gib,
                ttl_s=g5_occupy_ttl_s,
                worker_container=target_worker_container,
            )
            g5b_extra: dict[str, str] = {
                **rdma_env,
                "CUTEAFD_BENCH_NONCE_SEED": f"{g5_seed}-g5b",
            }
            if g5b_features_csv:
                g5b_extra["CUTEAFD_WIP_CARGO_FEATURES"] = g5b_features_csv
            if primary_fill == "mount":
                g5b_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
                if args.mount_hf_home:
                    g5b_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
            g5b_cmd, g5b_stop, g5b_env, g5b_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=str(config_path),
                wip_slot=args.wip,
                topology=topology,
                set_pairs=[
                    ("ENGRAM_PLACEMENT", "auto"),
                    ("ENGRAM_WARM", "off"),
                    ("ENABLE_BENCH", "on"),
                ],
                extra_env=g5b_extra,
                ready_timeout_s=args.ready_timeout_s,
                explicit_instance_or_hosts=explicit_override,
            )
            g5b_arm = ArmSpec(
                stage="g5-fault",
                pair_index=1,
                arm_id="g5b-real-memory-refusal",
                role="candidate",
                label=f"G5(b) Real Spark memory refusal ENGRAM_PLACEMENT=auto ({target_spark})",
                engram_placement="auto",
                engram_fill=primary_fill,
                host_cache_placement=None,
                host_cache_bytes=None,
                nonce_seed=f"{g5_seed}-g5b",
                config_path=str(config_path),
                launch_command=g5b_cmd,
                stop_command=g5b_stop,
                launch_env=g5b_env,
                expected_spark_owners=[],  # Post-fallback must retain 0 B on every Spark rank!
                fallback_cleanup_commands=g5b_fb,
            )
            g5b_plan = {
                "arm": asdict(g5b_arm),
                "wip_cargo_features": g5b_features_csv,
                "wip_build_command": [str(repo_root / "wip.sh"), "--slot", args.wip, "--role", "both"],
                "wip_build_env": ({"CUTEAFD_WIP_CARGO_FEATURES": g5b_features_csv} if g5b_features_csv else {}),
                "synthetic_refusal_hooks_allowed": False,
                "target_spark_host": target_spark,
                "target_spark_rank": target_rank,
                "sibling_spark_hosts": sibling_sparks,
                "coordinator_container": coord_container,
                "coordinator_logs_command": ["docker", "logs", coord_container],
                "occupier": {
                    "host": target_spark,
                    "worker_container": target_worker_container,
                    "trigger_mode": "post_probe_barrier_two_phase",
                    "barrier_env": G5B_POST_PROBE_BARRIER_ENV,
                    "barrier_marker": G5B_POST_PROBE_BARRIER_MARKER,
                    "post_probe_triggers": list(G5B_POST_PROBE_LAUNCH_TRIGGERS),
                    "pre_stage_headroom_gib": G5_DEFAULT_PRE_STAGE_HEADROOM_GIB,
                    "occupy_gib": g5_occupy_gib,
                    "safety_floor_gib": g5_occupy_safety_floor_gib,
                    "ttl_s": g5_occupy_ttl_s,
                    "ready_timeout_s": g5_occupier_ready_timeout_s(g5_occupy_gib),
                    "pid_file_template": occ_pid_file,
                    "launch_command": occ_launch,
                    "cleanup_command": occ_cleanup,
                },
                "sibling_worker_liveness_commands": {
                    h: [
                        *SSH_COMMON_OPTS,
                        h,
                        f"docker inspect -f '{{{{.State.Running}}}}' {shlex.quote(f'cuteafd-spark-expert-{h}-{topology.expert_port}')}",
                    ]
                    for h in sibling_sparks
                },
                "required_transitions": [
                    "t1_selected_spark_initially",
                    "t2_target_spark_declined",
                    "t3_siblings_released_zero_bytes",
                    "t4_local_fallback_republished_and_served",
                ],
            }

        g5_fault_plan = {
            "subtests": g5_subtests,
            "g5a_mid_burst_kill": g5a_plan,
            "g5b_real_memory_refusal": g5b_plan,
        }

    g6_accounting_plan: dict[str, Any] = {}
    if "g6-accounting" in stages:
        primary_fill = engram_fill_modes[0]
        g6_seed = f"{nonce_seed}-g6-accounting"
        pair_seeds["g6-accounting"] = [g6_seed]
        g6_spark_extra = {**rdma_env, **candidate_feature_env, "CUTEAFD_BENCH_NONCE_SEED": g6_seed}
        if primary_fill == "mount":
            g6_spark_extra["CUTEAFD_SPARKNEST_RUN_DIR"] = "/nonexistent/remote-arena-local-mount"
            if args.mount_hf_home:
                g6_spark_extra["HF_HOME"] = str(Path(args.mount_hf_home).expanduser())
        s_cmd, s_stop, s_env, s_fb = _make_launch_and_stop(
            repo_root=repo_root,
            config_path=str(config_path),
            wip_slot=args.wip,
            topology=topology,
            set_pairs=[
                ("ENGRAM_PLACEMENT", candidate_engram_mode),
                ("ENGRAM_WARM", "off"),
                ("ENABLE_BENCH", "on"),
            ],
            extra_env=g6_spark_extra,
            ready_timeout_s=args.ready_timeout_s,
            explicit_instance_or_hosts=explicit_override,
        )
        l_cmd, l_stop, l_env, l_fb = _make_launch_and_stop(
            repo_root=repo_root,
            config_path=str(config_path),
            wip_slot=args.wip,
            topology=topology,
            set_pairs=[
                ("ENGRAM_PLACEMENT", "local"),
                ("ENGRAM_WARM", "off"),
                ("ENABLE_BENCH", "on"),
            ],
            extra_env={**rdma_env, "CUTEAFD_BENCH_NONCE_SEED": g6_seed},
            ready_timeout_s=args.ready_timeout_s,
            explicit_instance_or_hosts=explicit_override,
        )
        g6_accounting_plan = {
            "active_spark_arm": asdict(
                ArmSpec(
                    stage="g6-accounting",
                    pair_index=0,
                    arm_id=f"g6-active-{candidate_engram_mode}-{primary_fill}",
                    role="candidate",
                    label=f"G6 Active Spark Engram ({primary_fill}, {topo_summary['label']})",
                    engram_placement=candidate_engram_mode,
                    engram_fill=primary_fill,
                    host_cache_placement=None,
                    host_cache_bytes=None,
                    nonce_seed=g6_seed,
                    config_path=str(config_path),
                    launch_command=s_cmd,
                    stop_command=s_stop,
                    launch_env=s_env,
                    expected_spark_owners=[OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION],
                    fallback_cleanup_commands=s_fb,
                )
            ),
            "post_restart_local_arm": asdict(
                ArmSpec(
                    stage="g6-accounting",
                    pair_index=1,
                    arm_id="g6-post-restart-local",
                    role="baseline",
                    label=f"G6 Post-restart Local ({topo_summary['label']})",
                    engram_placement="local",
                    engram_fill=None,
                    host_cache_placement=None,
                    host_cache_bytes=None,
                    nonce_seed=g6_seed,
                    config_path=str(config_path),
                    launch_command=l_cmd,
                    stop_command=l_stop,
                    launch_env=l_env,
                    expected_spark_owners=[],
                    fallback_cleanup_commands=l_fb,
                )
            ),
            "expected_engram_bytes_per_rank": topo_summary["expected_engram_bytes_per_rank"],
            "census_tolerance_bytes": int(g6_census_tol_mib * (1 << 20)),
            "expected_coordinator_spark_owners": [
                OWNER_V41_ENGRAM_ROW_CACHE,
                OWNER_V41_ENGRAM_UNCACHED_SCRATCH,
            ],
            "expected_spark_owners": [
                OWNER_REMOTE_ARENA_ENGRAM,
                OWNER_REMOTE_ARENA_REGISTRATION,
            ],
        }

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
        engram_encoding=engram_encoding,
        wip_cargo_features=wip_cargo_features,
        candidate_auto=candidate_auto,
        topology_summary=topo_summary,
        g2_fidelity_arms=g2_fidelity_arms,
        g2_max_kl_delta=g2_max_kl_delta,
        g3_perf_plan=g3_perf_plan,
        g4_interference_plan=g4_interference_plan,
        g5_fault_plan=g5_fault_plan,
        g6_accounting_plan=g6_accounting_plan,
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
                # A short window may have clock samples but none at >=50% utilization.
                "busy_fraction": busy.get("fraction"),
                "busy_sm_clock_mean_mhz": busy.get("sm_clock_mean_mhz"),
                "busy_sm_clock_min_mhz": busy.get("sm_clock_min_mhz"),
                "sm_clock_mean_mhz": sm_clock.get("mean"),
                "sm_clock_min_mhz": sm_clock.get("min"),
                "interval_sm_clock_mean_mhz": interval.get("sm_clock_mean_mhz"),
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
    # Generic families export `prefix_cache`; DeepSeek V4.1 native serve exports `prefix`.
    a_pc = (
        after_stats.get("prefix_cache")
        if isinstance(after_stats.get("prefix_cache"), Mapping)
        else (after_stats.get("prefix") if isinstance(after_stats.get("prefix"), Mapping) else {})
    )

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
# G2 Standard-tier fidelity, spec_lossless_set & cache_exact verification
# ---------------------------------------------------------------------------


def _find_bench_panel_result(report: Mapping[str, Any], panel_id: str) -> Mapping[str, Any] | None:
    """Extracts the latest pass result dict for `panel_id` from a `/v1/bench/runs/:id` report."""
    if not isinstance(report, Mapping):
        return None
    # Allow compact test fixtures passing panel_id directly at top level.
    direct = report.get(panel_id)
    if isinstance(direct, Mapping):
        return direct
    panels = report.get("panels")
    if isinstance(panels, list):
        for panel in panels:
            if not isinstance(panel, Mapping) or panel.get("id") != panel_id:
                continue
            passes = panel.get("passes")
            if isinstance(passes, list) and passes:
                last = passes[-1]
                if isinstance(last, Mapping):
                    res = last.get("result")
                    if isinstance(res, Mapping):
                        return res
                    return last
            res = panel.get("result")
            if isinstance(res, Mapping):
                return res
    return None


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)):
        return float(value)
    return None


def extract_bench_fidelity_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extracts Standard-tier fidelity `verdict()`, KL, and top-1 from a bench report."""
    panel = _find_bench_panel_result(report, "fidelity")
    decode_pass: bool | None = None
    decode_kl: float | None = None
    decode_top1: float | None = None
    prefill_pass: bool | None = None
    prefill_kl: float | None = None

    if isinstance(panel, Mapping):
        verdict_obj = panel.get("verdict")
        if isinstance(verdict_obj, Mapping) and isinstance(verdict_obj.get("pass"), bool):
            decode_pass = verdict_obj["pass"]
        elif isinstance(panel.get("pass"), bool):
            decode_pass = panel["pass"]

        decode_obj = panel.get("decode")
        if isinstance(decode_obj, Mapping):
            score = decode_obj.get("score") if isinstance(decode_obj.get("score"), Mapping) else decode_obj
            decode_kl = _as_finite_float(score.get("kl"))
            decode_top1 = _as_finite_float(score.get("top1"))
        if decode_kl is None:
            decode_kl = _as_finite_float(panel.get("kl"))
        if decode_top1 is None:
            decode_top1 = _as_finite_float(panel.get("top1"))

        pre_verdict = panel.get("prefill_verdict")
        if isinstance(pre_verdict, Mapping) and isinstance(pre_verdict.get("pass"), bool):
            prefill_pass = pre_verdict["pass"]
        pre_obj = panel.get("prefill")
        if isinstance(pre_obj, Mapping):
            pre_score = pre_obj.get("score") if isinstance(pre_obj.get("score"), Mapping) else pre_obj
            prefill_kl = _as_finite_float(pre_score.get("kl"))

    # Fallback: check baseline.quality.checks["fidelity"] if panel wasn't attached directly.
    if decode_pass is None or decode_kl is None:
        baseline = report.get("baseline") if isinstance(report, Mapping) else None
        quality = baseline.get("quality") if isinstance(baseline, Mapping) else None
        checks = quality.get("checks") if isinstance(quality, Mapping) else None
        if isinstance(checks, list):
            for chk in checks:
                if isinstance(chk, Mapping) and chk.get("id") == "fidelity":
                    metrics = chk.get("metrics") if isinstance(chk.get("metrics"), Mapping) else {}
                    if decode_pass is None:
                        v = metrics.get("verdict")
                        if isinstance(v, Mapping) and isinstance(v.get("pass"), bool):
                            decode_pass = v["pass"]
                        elif isinstance(chk.get("status"), str):
                            decode_pass = chk["status"].lower() == "pass"
                    if decode_kl is None:
                        decode_kl = _as_finite_float(metrics.get("kl"))
                    if decode_top1 is None:
                        decode_top1 = _as_finite_float(metrics.get("top1"))

    return {
        "present": decode_pass is not None or decode_kl is not None,
        "decode_verdict_pass": decode_pass,
        "decode_kl": decode_kl,
        "decode_top1": decode_top1,
        "prefill_verdict_pass": prefill_pass,
        "prefill_kl": prefill_kl,
    }


def extract_spec_lossless_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extracts `spec_lossless_set` verdict and passed/total counts from a bench report."""
    panel = _find_bench_panel_result(report, "spec_lossless_set")
    passed: bool | None = None
    cases_passed: int | None = None
    cases_total: int | None = None

    if isinstance(panel, Mapping):
        if isinstance(panel.get("pass"), bool):
            passed = panel["pass"]
        verdicts = panel.get("verdicts") or panel.get("cases")
        if isinstance(verdicts, list) and verdicts:
            cases_total = len(verdicts)
            cases_passed = sum(1 for v in verdicts if isinstance(v, Mapping) and v.get("pass") is True)
            if passed is None:
                passed = cases_passed == cases_total
        else:
            if _is_nonneg_int(panel.get("passed")):
                cases_passed = int(panel["passed"])
            if _is_nonneg_int(panel.get("total")):
                cases_total = int(panel["total"])
            if passed is None and cases_passed is not None and cases_total is not None and cases_total > 0:
                passed = cases_passed == cases_total

    if passed is None:
        baseline = report.get("baseline") if isinstance(report, Mapping) else None
        quality = baseline.get("quality") if isinstance(baseline, Mapping) else None
        checks = quality.get("checks") if isinstance(quality, Mapping) else None
        if isinstance(checks, list):
            for chk in checks:
                if isinstance(chk, Mapping) and chk.get("id") in ("spec_lossless", "spec_lossless_set"):
                    status = str(chk.get("status") or "").lower()
                    if status in ("pass", "fail"):
                        passed = status == "pass"

    return {
        "present": passed is not None,
        "pass": passed,
        "cases_passed": cases_passed,
        "cases_total": cases_total,
    }


def extract_cache_exact_summary(report: Mapping[str, Any]) -> dict[str, Any]:
    """Extracts `cache_exact` verification status from a bench report.

    Preserves strict `status == "pass"` requirements for all exact prefix-cache families.
    For documented bounded-replay families (`APPROXIMATE_PREFIX_REPLAY_FAMILIES`, currently
    `deepseek_v41`), `cuteafd-bench/src/baseline.rs` downgrades `CheckStatus::Pass` to
    `CheckStatus::Info` strictly when all whole-prompt and whole-turn restores passed
    byte-identically (`exact(2)`), ONLY `continuation_covered` is False (`short fresh
    continuation path not covered`), and `continuation_vs_cold` argmax/KL parity is present
    and valid. Accept that exact `"info"` shape only when every whole-restore metric,
    summary invariant, and `continuation_vs_cold` parity check is positively proven.
    """
    srv = report.get("server") if isinstance(report, Mapping) else None
    family = str(srv.get("family") or "").strip().lower() if isinstance(srv, Mapping) else ""

    ce: Mapping[str, Any] | None = None
    if isinstance(report, Mapping) and isinstance(report.get("cache_exact"), Mapping):
        ce = report["cache_exact"]
    if ce is None and isinstance(report, Mapping):
        baseline = report.get("baseline")
        quality = baseline.get("quality") if isinstance(baseline, Mapping) else None
        checks = quality.get("checks") if isinstance(quality, Mapping) else None
        if isinstance(checks, list):
            for chk in checks:
                if isinstance(chk, Mapping) and chk.get("id") in ("cache_exact", "cache"):
                    ce = chk
                    break
    if ce is None and isinstance(report, Mapping):
        ce = _find_bench_panel_result(report, "cache_exact")

    if not isinstance(ce, Mapping):
        return {"present": False, "pass": None, "status": "missing", "family": family or None}

    if isinstance(ce.get("pass"), bool):
        return {
            "present": True,
            "pass": ce["pass"],
            "status": "pass" if ce["pass"] else "fail",
            "family": family or None,
        }

    status = str(ce.get("status") or "").strip().lower()
    summary = str(ce.get("summary") or "")
    metrics = ce.get("metrics") if isinstance(ce.get("metrics"), Mapping) else {}
    cvc = metrics.get("continuation_vs_cold")
    cvc_kl = _as_finite_float(cvc.get("kl")) if isinstance(cvc, Mapping) else None

    if status == "pass":
        return {
            "present": True,
            "pass": True,
            "status": "pass",
            "family": family or None,
            "continuation_vs_cold_kl": cvc_kl,
        }
    if status == "fail":
        return {
            "present": True,
            "pass": False,
            "status": "fail",
            "family": family or None,
            "continuation_vs_cold_kl": cvc_kl,
            "summary": summary or None,
        }
    if status == "info":
        is_approx_family = family in APPROXIMATE_PREFIX_REPLAY_FAMILIES
        prompt_tokens = metrics.get("prompt_tokens")
        prompt_restored = metrics.get("prompt_restored")
        prompt_rows_compared = metrics.get("prompt_rows_compared")
        turn_tokens = metrics.get("turn_tokens")
        turn_restored = metrics.get("turn_restored")
        turn_rows_compared = metrics.get("turn_rows_compared")
        turn_prompt_rows_compared = metrics.get("turn_prompt_rows_compared")
        continuation_covered = metrics.get("continuation_covered")

        metrics_exact = (
            _is_nonneg_int(prompt_tokens)
            and int(prompt_tokens) > 0
            and _is_nonneg_int(prompt_restored)
            and int(prompt_restored) == int(prompt_tokens)
            and _is_nonneg_int(prompt_rows_compared)
            and int(prompt_rows_compared) >= 2
            and _is_nonneg_int(turn_tokens)
            and int(turn_tokens) > 0
            and _is_nonneg_int(turn_restored)
            and int(turn_restored) == int(turn_tokens)
            and _is_nonneg_int(turn_rows_compared)
            and int(turn_rows_compared) >= 2
            and _is_nonneg_int(turn_prompt_rows_compared)
            and int(turn_prompt_rows_compared) >= 2
        )
        continuation_uncovered = continuation_covered is False

        m_prompt = re.search(r"prompt end:\s*(\d+)\s+restored,\s*(\d+)\s+rows byte-identical", summary)
        m_turn = re.search(r"turn end:\s*(\d+)\s+restored,\s*(\d+)\s+rows byte-identical", summary)
        summary_has_failure = any(
            bad in summary
            for bad in (
                "DIFFER",
                "no whole restore",
                "did not reproduce",
                "no decode rows recorded",
                "turn's prompt:",
            )
        )
        summary_exact = (
            metrics_exact
            and not summary_has_failure
            and "short fresh continuation path not covered" in summary
            and m_prompt is not None
            and m_turn is not None
            and int(m_prompt.group(1)) == int(prompt_tokens)
            and int(m_prompt.group(2)) == int(prompt_rows_compared)
            and int(m_turn.group(1)) == int(turn_tokens)
            and int(m_turn.group(2)) == int(turn_rows_compared)
        )
        if isinstance(cvc, Mapping):
            top1_raw = cvc.get("top1")
            top1_ok = top1_raw is True or (_is_nonneg_int(top1_raw) and int(top1_raw) == 1)
            warm_arg = cvc.get("warm_argmax")
            cold_arg = cvc.get("cold_argmax")
            argmax_ok = (
                _is_nonneg_int(warm_arg)
                and _is_nonneg_int(cold_arg)
                and int(warm_arg) == int(cold_arg)
            )
            cvc_ok = cvc_kl is not None and cvc_kl >= 0.0 and top1_ok and argmax_ok
        else:
            cvc_ok = False

        whole_restores_exact = bool(metrics_exact and summary_exact)
        passed = bool(is_approx_family and whole_restores_exact and continuation_uncovered and cvc_ok)
        if passed:
            reason = "approximate_replay_exact_whole_restores_continuation_uncovered"
        elif not is_approx_family:
            reason = "info_status_disallowed_for_exact_family"
        elif not continuation_uncovered:
            reason = "continuation_covered_not_false_under_info_status"
        elif not isinstance(cvc, Mapping):
            reason = "continuation_vs_cold_missing"
        elif not cvc_ok:
            reason = "continuation_vs_cold_argmax_or_kl_invalid"
        else:
            reason = "incomplete_whole_restore_evidence_under_info_status"

        return {
            "present": True,
            "pass": passed,
            "status": "info",
            "family": family or None,
            "exact_whole_restores": whole_restores_exact,
            "continuation_covered": continuation_covered if isinstance(continuation_covered, bool) else None,
            "continuation_vs_cold_kl": cvc_kl,
            "approximate_replay_family": is_approx_family,
            "reason": reason,
            "summary": summary or None,
        }

    return {
        "present": True,
        "pass": False,
        "status": status or "unknown",
        "family": family or None,
        "continuation_vs_cold_kl": cvc_kl,
        "summary": summary or None,
    }


def evaluate_g2_fidelity_comparison(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    *,
    greedy_comparison: Mapping[str, Any] | None = None,
    baseline_memory: Mapping[str, Any] | None = None,
    candidate_memory: Mapping[str, Any] | None = None,
    max_kl_delta: float = 0.0,
    require_spec_lossless: bool = True,
    require_cache_exact: bool = True,
) -> dict[str, Any]:
    """Evaluates G2 Standard-tier fidelity (`verdict()` & KL delta vs local), `spec_lossless_set`, `cache_exact`, and `other_bytes == 0`."""
    base_fid = extract_bench_fidelity_summary(baseline_report)
    cand_fid = extract_bench_fidelity_summary(candidate_report)
    cand_spec = extract_spec_lossless_summary(candidate_report)
    base_cache = extract_cache_exact_summary(baseline_report)
    cand_cache = extract_cache_exact_summary(candidate_report)

    violations: list[str] = []
    if base_fid["decode_verdict_pass"] is not True:
        violations.append(f"baseline Standard-tier fidelity verdict did not pass ({base_fid['decode_verdict_pass']!r})")
    if cand_fid["decode_verdict_pass"] is not True:
        violations.append(f"candidate Standard-tier fidelity verdict did not pass ({cand_fid['decode_verdict_pass']!r})")
    if cand_fid["prefill_verdict_pass"] is False:
        violations.append("candidate Standard-tier prefill fidelity verdict failed")

    kl_delta: float | None = None
    abs_kl_delta: float | None = None
    if base_fid["decode_kl"] is None or cand_fid["decode_kl"] is None:
        violations.append(
            f"missing Standard-tier KL metric (baseline={base_fid['decode_kl']!r}, candidate={cand_fid['decode_kl']!r})"
        )
    else:
        kl_delta = cand_fid["decode_kl"] - base_fid["decode_kl"]
        abs_kl_delta = abs(kl_delta)
        if abs_kl_delta > max_kl_delta + 1e-12:
            violations.append(
                f"Standard-tier KL delta vs local |{kl_delta:.8f}| exceeds max_kl_delta={max_kl_delta:.8f}"
            )

    prefill_kl_delta: float | None = None
    if base_fid["prefill_kl"] is not None and cand_fid["prefill_kl"] is not None:
        prefill_kl_delta = cand_fid["prefill_kl"] - base_fid["prefill_kl"]
        if abs(prefill_kl_delta) > max_kl_delta + 1e-12:
            violations.append(
                f"Standard-tier prefill KL delta vs local |{prefill_kl_delta:.8f}| exceeds max_kl_delta={max_kl_delta:.8f}"
            )

    if require_spec_lossless:
        if cand_spec["pass"] is not True:
            violations.append(
                f"spec_lossless_set failed or missing (pass={cand_spec['pass']!r}, "
                f"{cand_spec['cases_passed']}/{cand_spec['cases_total']})"
            )
    if require_cache_exact:
        if cand_cache["pass"] is not True:
            reason_suffix = f", reason={cand_cache['reason']!r}" if cand_cache.get("reason") else ""
            violations.append(f"cache_exact failed or missing (status={cand_cache['status']!r}{reason_suffix})")
        else:
            if base_cache.get("status") == "pass" and cand_cache.get("status") != "pass":
                violations.append(
                    f"cache_exact regressed from baseline status='pass' to candidate status={cand_cache['status']!r}"
                )
            base_cvc_kl = base_cache.get("continuation_vs_cold_kl")
            cand_cvc_kl = cand_cache.get("continuation_vs_cold_kl")
            if base_cvc_kl is not None and cand_cvc_kl is not None:
                cvc_kl_delta = cand_cvc_kl - base_cvc_kl
                if abs(cvc_kl_delta) > max_kl_delta + 1e-12:
                    violations.append(
                        f"cache_exact continuation_vs_cold KL delta vs local |{cvc_kl_delta:.8f}| "
                        f"exceeds max_kl_delta={max_kl_delta:.8f}"
                    )

    if greedy_comparison is not None and not greedy_comparison.get("text_exact"):
        violations.append(
            f"greedy byte-exact parity failed ({greedy_comparison.get('confound_reason') or 'mismatch'})"
        )

    for label, mem in (("baseline", baseline_memory), ("candidate", candidate_memory)):
        if mem is not None:
            if not mem.get("ok") or mem.get("other_bytes_total") != 0:
                violations.append(
                    f"{label} memory ledger failed (ok={mem.get('ok')!r}, other_bytes_total={mem.get('other_bytes_total')!r})"
                )

    return {
        "ok": len(violations) == 0,
        "verdict": "PASS" if not violations else "FAIL",
        "baseline_fidelity": base_fid,
        "candidate_fidelity": cand_fid,
        "kl_delta": round(kl_delta, 10) if kl_delta is not None else None,
        "abs_kl_delta": round(abs_kl_delta, 10) if abs_kl_delta is not None else None,
        "prefill_kl_delta": round(prefill_kl_delta, 10) if prefill_kl_delta is not None else None,
        "max_kl_delta": max_kl_delta,
        "spec_lossless_set": cand_spec,
        "baseline_cache_exact": base_cache,
        "cache_exact": cand_cache,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# G3 Statistical A/B & 32K A/A power analysis (pure stdlib, per 2026-11-30 A/A)
# ---------------------------------------------------------------------------


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) via Lentz's continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _betainc(b, a, 1.0 - x)
    front = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    ) / a

    def _safe(v: float) -> float:
        return v if abs(v) > 1e-300 else 1e-300

    c = 1.0
    d = 1.0 / _safe(1.0 - (a + b) * x / (a + 1.0))
    h = d
    for m in range(1, 1000):
        num1 = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 / _safe(1.0 + num1 * d)
        c = _safe(1.0 + num1 / c)
        h *= d * c
        num2 = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 / _safe(1.0 + num2 * d)
        c = _safe(1.0 + num2 / c)
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            return front * h
    raise ArithmeticError("regularized incomplete beta function did not converge")


def _gammainc_lower(a: float, x: float) -> float:
    """Regularized lower incomplete gamma function P(a, x) supporting any positive real a."""
    if x <= 0.0:
        return 0.0
    log_pref = a * math.log(x) - x - math.lgamma(a)
    if x < a + 1.0:
        # Series representation
        ap = a
        term = 1.0 / a
        total = term
        for _ in range(1, 1000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                return min(1.0, max(0.0, total * math.exp(log_pref)))
        raise ArithmeticError("incomplete gamma series did not converge")

    # Modified Lentz continued fraction for Q(a, x) = 1 - P(a, x)
    def _safe(v: float) -> float:
        return v if abs(v) > 1e-300 else 1e-300

    b = x + 1.0 - a
    c = 1.0 / 1e-300
    d = 1.0 / _safe(b)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = _safe(an * d + b)
        c = _safe(b + an / c)
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            q = h * math.exp(log_pref)
            return min(1.0, max(0.0, 1.0 - q))
    raise ArithmeticError("incomplete gamma continued fraction did not converge")


def _bisect_root(func: Callable[[float], float], lo: float, hi: float, steps: int = 160) -> float:
    """Finds root of a monotone-increasing function on [lo, hi] via bisection."""
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if func(mid) < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _f_cdf(x: float, d1: int, d2: int) -> float:
    return _betainc(d1 / 2.0, d2 / 2.0, (d1 * x) / (d1 * x + d2))


def _student_t_critical(df: int, *, alpha: float = 0.05) -> float:
    """Two-sided critical value t_{df, 1 - alpha/2}."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    return _bisect_root(lambda t: alpha - _betainc(df / 2.0, 0.5, df / (df + t * t)), 0.0, 1e4)


def _chi2_quantile(p: float, df: int) -> float:
    if df < 1 or not (0.0 < p < 1.0):
        raise ValueError(f"invalid chi2_quantile args p={p}, df={df}")
    hi = max(100.0, df * 10.0)
    while _gammainc_lower(df / 2.0, hi / 2.0) < p:
        hi *= 2.0
    return _bisect_root(lambda x: _gammainc_lower(df / 2.0, x / 2.0) - p, 0.0, hi)


def _normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _paired_t_power(n: int, effect_sd: float, *, alpha: float = 0.05) -> float:
    """Exact power of a two-sided paired t-test with n pairs for mean diff = effect_sd * pair_sd."""
    df = n - 1
    t_crit = _student_t_critical(df, alpha=alpha)
    shift = effect_sd * math.sqrt(n)
    steps = 2000
    top = 10.0
    log_c = math.log(2.0) + (df / 2.0) * math.log(df / 2.0) - math.lgamma(df / 2.0)

    def _integrand(w: float) -> float:
        if w <= 0.0:
            return 0.0
        return math.exp(log_c + (df - 1) * math.log(w) - df * w * w / 2.0) * (
            _normal_cdf(shift - t_crit * w) + _normal_cdf(-shift - t_crit * w)
        )

    h = top / steps
    total = _integrand(0.0) + _integrand(top)
    for idx in range(1, steps):
        total += (4.0 if idx % 2 else 2.0) * _integrand(idx * h)
    return (h / 3.0) * total


def aa_pairs_needed(
    launch_log_sd: float,
    *,
    target_delta_ratio: float = 1.05,
    power: float = 0.80,
    alpha: float = 0.05,
    min_pairs: int = 3,
    max_pairs: int = 1000,
) -> int | str:
    """Fewest pairs (>= min_pairs) for two-sided paired t-test to detect target_delta_ratio with given power."""
    if launch_log_sd <= 0.0:
        return min_pairs
    delta = abs(math.log(target_delta_ratio))
    effect = delta / (math.sqrt(2.0) * launch_log_sd)
    if _paired_t_power(min_pairs, effect, alpha=alpha) >= power:
        return min_pairs
    lo, hi = min_pairs, max_pairs
    if _paired_t_power(hi, effect, alpha=alpha) < power:
        return f"more than {max_pairs}"
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _paired_t_power(mid, effect, alpha=alpha) >= power:
            hi = mid
        else:
            lo = mid
    return hi


def compute_aa_power_analysis(
    launch_ttft_matrix: Sequence[Sequence[float]],
    *,
    target_delta_ratio: float = 1.05,
    power: float = 0.80,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Exact 2026-11-30 A/A launch-effect & noncentral-t pair-sizing analysis (for 32K/8K prefill)."""
    n_launches = len(launch_ttft_matrix)
    if n_launches < 3:
        raise ValueError(f"A/A power analysis requires at least 3 launches, got {n_launches}")
    n_prompts = len(launch_ttft_matrix[0])
    if n_prompts < 2:
        raise ValueError(f"A/A power analysis requires at least 2 timed prompts per launch, got {n_prompts}")
    for l_idx, row in enumerate(launch_ttft_matrix):
        if len(row) != n_prompts:
            raise ValueError(f"launch {l_idx} has {len(row)} prompts, expected {n_prompts}")
        if any(not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v <= 0.0 for v in row):
            raise ValueError(f"launch {l_idx} contains non-positive or non-finite TTFT sample")

    medians = [statistics.median(row) for row in launch_ttft_matrix]
    grand_median = statistics.median(medians)
    y = [[math.log(v) for v in row] for row in launch_ttft_matrix]
    grand_mean = statistics.fmean(v for row in y for v in row)
    launch_means = [statistics.fmean(row) for row in y]
    prompt_means = [statistics.fmean(y[l][p] for l in range(n_launches)) for p in range(n_prompts)]

    df_err = (n_launches - 1) * (n_prompts - 1)
    ms_e = (
        sum(
            (y[l][p] - launch_means[l] - prompt_means[p] + grand_mean) ** 2
            for l in range(n_launches)
            for p in range(n_prompts)
        )
        / df_err
    )
    ms_l = n_prompts * sum((m - grand_mean) ** 2 for m in launch_means) / (n_launches - 1)
    launch_f = (ms_l / ms_e) if ms_e > 0.0 else float("inf")
    f_5pct = _bisect_root(lambda x: _f_cdf(x, n_launches - 1, df_err) - 0.95, 0.0, 1e4)

    df_launch = n_launches - 1
    s_measured = statistics.stdev(math.log(m) for m in medians)
    upper_80 = s_measured * math.sqrt(df_launch / _chi2_quantile(0.20, df_launch))
    upper_95 = s_measured * math.sqrt(df_launch / _chi2_quantile(0.05, df_launch))
    spreads = {
        "as_measured": s_measured,
        "upper_80": upper_80,
        "upper_95": upper_95,
    }
    pairs_exact = {
        k: aa_pairs_needed(v, target_delta_ratio=target_delta_ratio, power=power, alpha=alpha)
        for k, v in spreads.items()
    }
    return {
        "launches": n_launches,
        "prompts_per_launch": n_prompts,
        "launch_median_ttft_s": [round(m, 6) for m in medians],
        "median_of_launch_medians_s": round(grand_median, 6),
        "single_request_noise_pct": round(100.0 * math.sqrt(ms_e), 4),
        "launch_f": round(launch_f, 4) if math.isfinite(launch_f) else None,
        "f_5pct_point": round(f_5pct, 4),
        "launch_effect_detected": launch_f > f_5pct,
        "spread_of_launch_medians_pct": {k: round(100.0 * v, 4) for k, v in spreads.items()},
        "pairs_for_target_exact": pairs_exact,
        "recommended_pairs_95pct_upper": pairs_exact["upper_95"],
        "target_delta_ratio": target_delta_ratio,
        "power": power,
        "alpha": alpha,
    }


def analyze_paired_log_diff(
    pairs: Sequence[Mapping[str, Any]],
    *,
    stop_bar_ratio: float = G3_STOP_BAR_RATIO,
    higher_is_better: bool = True,
    alpha: float = 0.05,
    min_settled_pairs: int = 3,
    require_zero_graph_captures: bool = True,
) -> dict[str, Any]:
    """Evaluates matched paired A/B speed metrics using mean log difference `mean(log(cand / base))`.

    Strict fail-closed / statistical discipline (#1712 I8):
      - Any prompt-hash or output-text mismatch -> `verdict="CONFOUNDED"` (not like-for-like refusal).
      - Any nonzero steady-state CUDA graph captures -> `verdict="FAIL"`.
      - Any thermal/clock/power-cap confounding -> `verdict="not settled"`, `confounded=True`.
      - Insufficient pairs (`n < min_settled_pairs`) -> `verdict="not settled"`.
      - Entire 95% Student-t CI at/better than stop bar -> `verdict="PASS"`, `settled=True`.
      - Entire 95% Student-t CI strictly worse than stop bar -> `verdict="FAIL"`, `settled=True`.
      - 95% CI straddling the stop bar -> `verdict="not settled"`, `settled=False`.
    """
    if not (0.0 < stop_bar_ratio <= 1.0):
        raise ValueError(f"stop_bar_ratio must be in (0, 1], got {stop_bar_ratio}")
    if not pairs:
        return {
            "verdict": "not settled",
            "classification": "not settled",
            "settled": False,
            "confounded": True,
            "reason": "no_pairs_recorded",
            "pair_count": 0,
            "stop_bar_ratio": stop_bar_ratio,
            "higher_is_better": higher_is_better,
            "mean_log_diff": None,
            "stdev_log_diff": None,
            "se_log_diff": None,
            "ci_95_log": None,
            "ci_95_ratio": None,
            "geom_mean_ratio": None,
            "paired_median_ratio": None,
            "order_counts": {"AB": 0, "BA": 0},
            "order_balanced": False,
            "confound_reasons": ["no_pairs_recorded"],
            "graph_capture_violations": [],
        }

    order_counts = {"AB": 0, "BA": 0}
    text_mismatches: list[int] = []
    prompt_mismatches: list[int] = []
    thermal_confound_reasons: list[str] = []
    graph_violations: list[str] = []
    invalid_metric_pairs: list[int] = []
    ratios: list[float] = []
    log_diffs: list[float] = []

    for idx, pair in enumerate(pairs):
        p_idx = int(pair.get("pair_index", idx))
        order = str(pair.get("order") or ("AB" if idx % 2 == 0 else "BA")).upper()
        if order in order_counts:
            order_counts[order] += 1

        if pair.get("prompts_matched") is False:
            prompt_mismatches.append(p_idx)
        if pair.get("text_exact") is False:
            text_mismatches.append(p_idx)

        if pair.get("thermal_confounded"):
            reasons = pair.get("confound_reasons") or [f"pair_{p_idx}:thermal_confounded"]
            thermal_confound_reasons.extend(str(r) for r in reasons)

        if require_zero_graph_captures:
            for side_key in ("baseline_graph_captures_delta", "candidate_graph_captures_delta"):
                gc = pair.get(side_key)
                if not _is_nonneg_int(gc):
                    graph_violations.append(f"pair_{p_idx}:{side_key}_invalid({gc!r})")
                elif int(gc) > 0:
                    graph_violations.append(f"pair_{p_idx}:{side_key}={int(gc)}>0")

        base_v = _as_finite_float(pair.get("baseline_value"))
        cand_v = _as_finite_float(pair.get("candidate_value"))
        if base_v is None or cand_v is None or base_v <= 0.0 or cand_v <= 0.0:
            invalid_metric_pairs.append(p_idx)
            continue
        ratio = cand_v / base_v
        ratios.append(ratio)
        log_diffs.append(math.log(ratio))

    n = len(log_diffs)
    order_balanced = abs(order_counts["AB"] - order_counts["BA"]) <= 1 and (
        n < 2 or (order_counts["AB"] > 0 and order_counts["BA"] > 0)
    )

    mean_log_diff: float | None = statistics.fmean(log_diffs) if n >= 1 else None
    stdev_log_diff: float | None = statistics.stdev(log_diffs) if n >= 2 else None
    se_log_diff: float | None = (stdev_log_diff / math.sqrt(n)) if (stdev_log_diff is not None and n >= 2) else None
    geom_mean_ratio: float | None = math.exp(mean_log_diff) if mean_log_diff is not None else None
    paired_median_ratio: float | None = statistics.median(ratios) if ratios else None

    ci_95_log: list[float] | None = None
    ci_95_ratio: list[float] | None = None
    t_crit: float | None = None
    if mean_log_diff is not None and se_log_diff is not None and n >= 2:
        t_crit = _student_t_critical(n - 1, alpha=alpha)
        half = t_crit * se_log_diff
        lo_log = mean_log_diff - half
        hi_log = mean_log_diff + half
        ci_95_log = [round(lo_log, 6), round(hi_log, 6)]
        ci_95_ratio = [round(math.exp(lo_log), 4), round(math.exp(hi_log), 4)]

    # Strict decision precedence:
    # 1. Prompt / generated text mismatch -> CONFOUNDED refusal (not like-for-like; NEVER pass!)
    # 2. Invalid metrics or nonzero steady-state graph captures -> FAIL
    # 3. Thermal confounding -> "not settled" (confounded=True)
    # 4. Too few pairs or missing CI -> "not settled"
    # 5. Settled PASS / settled FAIL / straddling CI -> "not settled"
    confound_reasons: list[str] = []
    if prompt_mismatches:
        confound_reasons.append(f"prompt_hash_mismatch(pairs={prompt_mismatches})")
    if text_mismatches:
        confound_reasons.append(f"generated_text_mismatch_not_like_for_like(pairs={text_mismatches})")
    confound_reasons.extend(thermal_confound_reasons)

    if prompt_mismatches or text_mismatches:
        verdict = "CONFOUNDED"
        classification = "confounded"
        settled = False
        confounded = True
        reason = (
            "prompt_hash_mismatch" if prompt_mismatches else "generated_text_mismatch_not_like_for_like"
        )
    elif invalid_metric_pairs:
        verdict = "FAIL"
        classification = "fail"
        settled = False
        confounded = False
        reason = f"invalid_non_positive_metric(pairs={invalid_metric_pairs})"
    elif graph_violations:
        verdict = "FAIL"
        classification = "fail"
        settled = False
        confounded = False
        reason = (
            "nonzero_steady_state_graph_captures"
            if any(">0" in v for v in graph_violations)
            else "missing_or_invalid_graph_captures"
        )
    elif thermal_confound_reasons:
        verdict = "not settled"
        classification = "not settled"
        settled = False
        confounded = True
        reason = "thermal_or_clock_confounded"
    elif n < min_settled_pairs or ci_95_log is None:
        verdict = "not settled"
        classification = "not settled"
        settled = False
        confounded = False
        reason = f"insufficient_pairs(n={n}<{min_settled_pairs})"
    else:
        lo_log, hi_log = mean_log_diff - (t_crit * se_log_diff), mean_log_diff + (t_crit * se_log_diff)  # type: ignore[operator]
        if higher_is_better:
            log_bar = math.log(stop_bar_ratio)
            if lo_log >= log_bar - 1e-12:
                verdict = "PASS"
                classification = "pass"
                settled = True
                confounded = False
                reason = "ci_above_stop_bar"
            elif hi_log < log_bar - 1e-12:
                verdict = "FAIL"
                classification = "fail"
                settled = True
                confounded = False
                reason = "ci_below_stop_bar"
            else:
                verdict = "not settled"
                classification = "not settled"
                settled = False
                confounded = False
                reason = "confidence_interval_straddles_stop_bar"
        else:
            # Lower is better (TTFT/TPOT latency): throughput >= stop_bar_ratio <=> latency <= 1/stop_bar_ratio.
            log_bar = math.log(1.0 / stop_bar_ratio)
            if hi_log <= log_bar + 1e-12:
                verdict = "PASS"
                classification = "pass"
                settled = True
                confounded = False
                reason = "ci_within_latency_stop_bar"
            elif lo_log > log_bar + 1e-12:
                verdict = "FAIL"
                classification = "fail"
                settled = True
                confounded = False
                reason = "ci_exceeds_latency_stop_bar"
            else:
                verdict = "not settled"
                classification = "not settled"
                settled = False
                confounded = False
                reason = "confidence_interval_straddles_stop_bar"

    return {
        "verdict": verdict,
        "classification": classification,
        "settled": settled,
        "confounded": confounded,
        "reason": reason,
        "pair_count": n,
        "stop_bar_ratio": stop_bar_ratio,
        "higher_is_better": higher_is_better,
        "mean_log_diff": round(mean_log_diff, 6) if mean_log_diff is not None else None,
        "stdev_log_diff": round(stdev_log_diff, 6) if stdev_log_diff is not None else None,
        "se_log_diff": round(se_log_diff, 6) if se_log_diff is not None else None,
        "t_critical": round(t_crit, 4) if t_crit is not None else None,
        "ci_95_log": ci_95_log,
        "ci_95_ratio": ci_95_ratio,
        "geom_mean_ratio": round(geom_mean_ratio, 4) if geom_mean_ratio is not None else None,
        "paired_median_ratio": round(paired_median_ratio, 4) if paired_median_ratio is not None else None,
        "order_counts": order_counts,
        "order_balanced": order_balanced,
        "confound_reasons": confound_reasons,
        "graph_capture_violations": graph_violations,
    }


def build_g3_prefill_prompts(
    pair_seed: str,
    *,
    target_tokens: int,
    count: int = 4,
) -> list[dict[str, Any]]:
    """Builds deterministic cold 8K/32K prefill prompts with per-pair nonces and SHA-256 hashes."""
    if target_tokens < 64:
        raise ValueError(f"target_tokens must be >= 64, got {target_tokens}")
    target_chars = target_tokens * 4
    prompts: list[dict[str, Any]] = []
    for idx in range(count):
        nonce = hashlib.sha256(f"{pair_seed}:prefill-{target_tokens}:{idx}".encode("utf-8")).hexdigest()[:16]
        blocks = [f"[g3-prefill-{target_tokens}:{nonce}:p{idx}] Cold prefill benchmark corpus.\n"]
        sec = 1
        while sum(len(b) for b in blocks) < target_chars:
            for para in G3_SYSTEM_DOC_PARAGRAPHS:
                blocks.append(f"[{nonce}:{sec}] " + para.format(idx=sec))
            sec += 1
        body = "\n\n".join(blocks)[:target_chars]
        text = f"{body}\n\nRespond with a single concise sentence summarizing section 1."
        prompts.append(
            {
                "id": f"prefill_{target_tokens}_{idx}",
                "nonce": nonce,
                "target_tokens": target_tokens,
                "prompt": text,
                "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
    return prompts


# ---------------------------------------------------------------------------
# G4 Interference & Telemetry helpers
# ---------------------------------------------------------------------------


def parse_proc_stat_cpu(text: str) -> dict[str, int]:
    """Parses the aggregate `cpu ...` line of `/proc/stat` into (busy, total) jiffies."""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("cpu "):
            parts = line.split()
            nums = [int(x) for x in parts[1:] if x.isdigit()]
            if len(nums) < 4:
                raise ValueError(f"malformed /proc/stat cpu line: {line!r}")
            idle = nums[3] + (nums[4] if len(nums) > 4 else 0)
            total = sum(nums)
            return {"busy": total - idle, "idle": idle, "total": total}
    raise ValueError("missing aggregate 'cpu ' line in /proc/stat output")


def compute_cpu_utilization_pct(before: Mapping[str, int], after: Mapping[str, int]) -> float | None:
    """Computes CPU utilization percentage [0, 100] between two `/proc/stat` snapshots."""
    dt = int(after["total"]) - int(before["total"])
    db = int(after["busy"]) - int(before["busy"])
    if dt <= 0 or db < 0:
        return None
    return round(100.0 * db / dt, 4)


def extract_decode_engram_read_latency_us_per_rank(
    stats_before: Mapping[str, Any] | None,
    stats_after: Mapping[str, Any] | None,
    *,
    spark_ranks: int,
    explicit_read_us_per_rank: float | None = None,
) -> dict[str, Any]:
    """Extracts decode Engram RDMA READ latency (us/rank) from explicit telemetry or `/v1/stats` deltas."""
    if explicit_read_us_per_rank is not None:
        val = _as_finite_float(explicit_read_us_per_rank)
        return {
            "us_per_rank": round(val, 3) if val is not None else None,
            "source": "explicit",
            "samples": 1 if val is not None else 0,
        }

    # Preferred: direct remote_arena decode read latency telemetry if emitted by daemon.
    if isinstance(stats_after, Mapping):
        ra = stats_after.get("remote_arena")
        if isinstance(ra, Mapping):
            direct_us = _as_finite_float(ra.get("decode_engram_read_us_per_rank"))
            if direct_us is not None:
                return {
                    "us_per_rank": round(direct_us, 3),
                    "source": "stats.remote_arena.decode_engram_read_us_per_rank",
                    "samples": int(ra.get("decode_engram_reads") or 1),
                }

    # Fallback: `/v1/stats` mapped_tables cumulative deltas (decode_stall_ns / decode_steps / spark_ranks).
    def _engram_cum(stats: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
        if not isinstance(stats, Mapping):
            return None
        tables = stats.get("mapped_tables")
        if not isinstance(tables, list) or not tables:
            return None
        for tbl in tables:
            if isinstance(tbl, Mapping) and isinstance(tbl.get("cumulative"), Mapping):
                return tbl["cumulative"]
        return None

    b_cum = _engram_cum(stats_before)
    a_cum = _engram_cum(stats_after)
    if a_cum is not None:
        d_steps = int(a_cum.get("decode_steps") or 0) - int((b_cum or {}).get("decode_steps") or 0)
        d_stall_ns = int(a_cum.get("decode_stall_ns") or 0) - int((b_cum or {}).get("decode_stall_ns") or 0)
        ranks_div = max(1, int(spark_ranks))
        if d_steps > 0 and d_stall_ns >= 0:
            us_per_rank = (d_stall_ns / d_steps / 1000.0) / ranks_div
            return {
                "us_per_rank": round(us_per_rank, 3),
                "source": "stats.mapped_tables.decode_stall_ns_per_step_rank",
                "samples": d_steps,
            }
    return {"us_per_rank": None, "source": "missing", "samples": 0}


def evaluate_g4_interference(
    quiet_metrics: Mapping[str, Any],
    burst_metrics: Mapping[str, Any],
    *,
    baseline_burst_metrics: Mapping[str, Any] | None = None,
    burst_prompt_parity: Mapping[str, Any] | None = None,
    max_decode_read_us_per_rank: float = G4_MAX_DECODE_READ_US_PER_RANK,
    max_spark_cpu_delta_pct: float = G4_MAX_SPARK_CPU_DELTA_PCT,
    max_moe_tpot_p99_regression_pct: float = G4_MAX_MOE_TPOT_P99_REGRESSION_PCT,
) -> dict[str, Any]:
    """Enforces G4 interference budgets at matched burst load (`spark` vs `local`):
    decode READ <= 50 us/rank, Spark CPU delta (burst - quiet) < 2%, matched-load MoE TPOT p99
    regression <= 5% (`spark_burst` vs `local_burst`), matched burst prompt/output parity
    (like-for-like greedy outputs), `other_bytes == 0`, and clean thermal windows.
    """
    violations: list[str] = []

    read_us = _as_finite_float(burst_metrics.get("decode_read_latency_us_per_rank"))
    read_budget_ok = read_us is not None and 0.0 <= read_us <= max_decode_read_us_per_rank
    if read_us is None:
        violations.append("missing decode_read_latency_us_per_rank telemetry")
    elif read_us < 0.0 or read_us > max_decode_read_us_per_rank:
        violations.append(
            f"decode Engram RDMA READ latency {read_us:.3f} us/rank exceeds budget <= {max_decode_read_us_per_rank:.3f} us/rank"
        )

    quiet_cpu = quiet_metrics.get("spark_cpu_pct")
    burst_cpu = burst_metrics.get("spark_cpu_pct")
    spark_cpu_deltas: dict[str, float | None] = {}
    if not isinstance(quiet_cpu, Mapping) or not isinstance(burst_cpu, Mapping) or not burst_cpu:
        violations.append("missing Spark worker CPU telemetry for quiet/burst windows")
    else:
        for host in sorted(set(quiet_cpu) | set(burst_cpu)):
            qv = _as_finite_float(quiet_cpu.get(host))
            bv = _as_finite_float(burst_cpu.get(host))
            if qv is None or bv is None:
                spark_cpu_deltas[host] = None
                violations.append(f"{host}: missing quiet/burst Spark CPU percentage")
            else:
                delta = round(bv - qv, 4)
                spark_cpu_deltas[host] = delta
                # Strictly `< 2%` per RFC #425 R2 §5 G4!
                if delta >= max_spark_cpu_delta_pct:
                    violations.append(
                        f"{host}: Spark CPU delta {delta:.3f}% violates budget < {max_spark_cpu_delta_pct:.3f}%"
                    )

    # Matched-load spark-burst vs local-burst MoE TPOT p99 comparison (NEVER quiet vs burst!).
    matched_load_ok = True
    baseline_p99: float | None = None
    burst_p99 = _as_finite_float(burst_metrics.get("moe_tpot_p99_ms"))
    tpot_regression_pct: float | None = None

    if not isinstance(baseline_burst_metrics, Mapping):
        matched_load_ok = False
        violations.append(
            "missing matched-load local baseline burst metrics (refusing unmatched quiet-vs-burst MoE TPOT p99 comparison)"
        )
    else:
        base_lp = baseline_burst_metrics.get("load_profile")
        cand_lp = burst_metrics.get("load_profile")
        if base_lp is not None or cand_lp is not None:
            if not isinstance(base_lp, Mapping) or not isinstance(cand_lp, Mapping) or dict(base_lp) != dict(cand_lp):
                matched_load_ok = False
                violations.append(
                    f"unmatched G4 load_profile between local baseline ({base_lp!r}) and spark burst ({cand_lp!r})"
                )
            elif str(cand_lp.get("mode") or "").lower() == "quiet" or (
                _is_nonneg_int(cand_lp.get("prefill_burst_count")) and int(cand_lp["prefill_burst_count"]) <= 0
            ):
                matched_load_ok = False
                violations.append(
                    f"invalid G4 burst load_profile (expected concurrent prefill burst, got {dict(cand_lp)!r})"
                )

        base_conc = baseline_burst_metrics.get("concurrency")
        cand_conc = burst_metrics.get("concurrency")
        if base_conc is not None or cand_conc is not None:
            if not (
                _is_nonneg_int(base_conc)
                and _is_nonneg_int(cand_conc)
                and int(base_conc) > 0
                and int(base_conc) == int(cand_conc)
            ):
                matched_load_ok = False
                violations.append(
                    f"unmatched G4 concurrency between local baseline ({base_conc!r}) and spark burst ({cand_conc!r})"
                )

        for hash_key in ("prompt_sha256s", "prefill_prompt_sha256s"):
            base_hashes = baseline_burst_metrics.get(hash_key)
            cand_hashes = burst_metrics.get(hash_key)
            if base_hashes is not None or cand_hashes is not None:
                if (
                    not isinstance(base_hashes, list)
                    or not isinstance(cand_hashes, list)
                    or not base_hashes
                    or base_hashes != cand_hashes
                ):
                    matched_load_ok = False
                    violations.append(
                        f"unmatched G4 {hash_key} between local baseline and spark burst"
                    )

        baseline_p99 = _as_finite_float(baseline_burst_metrics.get("moe_tpot_p99_ms"))
        if baseline_p99 is None or baseline_p99 <= 0.0 or burst_p99 is None or burst_p99 <= 0.0:
            violations.append(
                f"missing or non-positive matched-load MoE TPOT p99 telemetry "
                f"(local_burst={baseline_p99!r}, spark_burst={burst_p99!r})"
            )
        else:
            tpot_regression_pct = round(100.0 * (burst_p99 - baseline_p99) / baseline_p99, 4)
            if tpot_regression_pct > max_moe_tpot_p99_regression_pct:
                violations.append(
                    f"MoE TPOT p99 regression {tpot_regression_pct:.3f}% "
                    f"(spark={burst_p99:.4f} ms vs local={baseline_p99:.4f} ms) "
                    f"exceeds budget <= {max_moe_tpot_p99_regression_pct:.3f}%"
                )

    # Enforce matched-burst prompt & greedy output parity (fail closed when not like-for-like).
    effective_parity: Mapping[str, Any] | None = None
    if burst_prompt_parity is not None:
        effective_parity = burst_prompt_parity
    elif isinstance(baseline_burst_metrics, Mapping) and (
        baseline_burst_metrics.get("decode_outputs") is not None
        or burst_metrics.get("decode_outputs") is not None
    ):
        effective_parity = compare_greedy_outputs(
            baseline_burst_metrics.get("decode_outputs") or [],
            burst_metrics.get("decode_outputs") or [],
        )

    burst_prompt_parity_ok: bool = False
    if effective_parity is None:
        matched_load_ok = False
        burst_prompt_parity_ok = False
        violations.append("missing G4 burst prompt/output parity evidence (fail closed)")
    elif not isinstance(effective_parity, Mapping):
        matched_load_ok = False
        burst_prompt_parity_ok = False
        violations.append(f"invalid G4 burst_prompt_parity payload: {effective_parity!r}")
    else:
        prompts_matched = effective_parity.get("prompts_matched")
        text_exact = effective_parity.get("text_exact")
        prompts_checked = effective_parity.get("prompts_checked")
        if prompts_matched is not True:
            matched_load_ok = False
            burst_prompt_parity_ok = False
            reason = effective_parity.get("confound_reason") or "prompts_matched_false"
            pm = effective_parity.get("prompt_mismatches") or []
            violations.append(
                f"G4 burst prompt parity failed (prompts_matched={prompts_matched!r}, "
                f"reason={reason}, prompt_mismatches={len(pm) if isinstance(pm, list) else pm!r})"
            )
        elif text_exact is not True:
            matched_load_ok = False
            burst_prompt_parity_ok = False
            reason = effective_parity.get("confound_reason") or "generated_text_mismatch_not_like_for_like"
            om = effective_parity.get("output_mismatches") or []
            violations.append(
                f"G4 burst greedy output texts diverged between local and spark arms "
                f"(not like-for-like: text_exact={text_exact!r}, reason={reason}, "
                f"output_mismatches={len(om) if isinstance(om, list) else om!r})"
            )
        elif prompts_checked is not None and not (_is_nonneg_int(prompts_checked) and int(prompts_checked) > 0):
            matched_load_ok = False
            burst_prompt_parity_ok = False
            violations.append(
                f"G4 burst prompt parity recorded invalid prompts_checked={prompts_checked!r}"
            )
        elif effective_parity.get("confounded") is True:
            matched_load_ok = False
            burst_prompt_parity_ok = False
            reason = effective_parity.get("confound_reason") or "parity_confounded"
            violations.append(f"G4 burst prompt parity confounded ({reason})")
        else:
            burst_prompt_parity_ok = True

    window_records: list[tuple[str, Mapping[str, Any]]] = [("quiet", quiet_metrics), ("burst", burst_metrics)]
    if isinstance(baseline_burst_metrics, Mapping):
        window_records.append(("baseline_burst", baseline_burst_metrics))

    # Check memory other_bytes == 0 across all measured windows.
    for label, rec in window_records:
        mem = rec.get("memory")
        if isinstance(mem, Mapping) and (not mem.get("ok") or mem.get("other_bytes_total") != 0):
            violations.append(
                f"{label}: memory audit failed (ok={mem.get('ok')!r}, other_bytes_total={mem.get('other_bytes_total')!r})"
            )

    # Check thermal snapshots on quiet, burst, AND matched local baseline burst windows.
    thermal_confound_reasons: list[str] = []
    for label, rec in window_records:
        th = rec.get("thermal")
        if not isinstance(th, Mapping):
            thermal_confound_reasons.append(f"{label}:thermal_snapshot_missing")
        elif th.get("confounded"):
            thermal_confound_reasons.extend(f"{label}:{r}" for r in (th.get("reasons") or ["confounded"]))

    thermal_confounded = len(thermal_confound_reasons) > 0
    if violations:
        verdict = "FAIL"
    elif thermal_confounded:
        verdict = "CONFOUNDED"
    else:
        verdict = "PASS"

    return {
        "ok": verdict == "PASS",
        "verdict": verdict,
        "comparison_mode": "matched_burst_spark_vs_local",
        "matched_load_verified": matched_load_ok,
        "burst_prompt_parity_ok": burst_prompt_parity_ok,
        "burst_prompt_parity": dict(effective_parity) if isinstance(effective_parity, Mapping) else None,
        "decode_read_latency_us_per_rank": read_us,
        "read_latency_budget_ok": read_budget_ok,
        "spark_cpu_delta_pct": spark_cpu_deltas,
        "max_observed_spark_cpu_delta_pct": (
            max(v for v in spark_cpu_deltas.values() if v is not None)
            if any(v is not None for v in spark_cpu_deltas.values())
            else None
        ),
        "baseline_moe_tpot_p99_ms": baseline_p99,
        "candidate_moe_tpot_p99_ms": burst_p99,
        "moe_tpot_p99_regression_pct": tpot_regression_pct,
        "budgets": {
            "max_decode_read_us_per_rank": max_decode_read_us_per_rank,
            "max_spark_cpu_delta_pct": max_spark_cpu_delta_pct,
            "max_moe_tpot_p99_regression_pct": max_moe_tpot_p99_regression_pct,
        },
        "thermal_confounded": thermal_confounded,
        "thermal_confound_reasons": thermal_confound_reasons,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# G5 Fault Injection (a: mid-burst Spark kill; b: real memory refusal #1715)
# ---------------------------------------------------------------------------


def _parse_iso_subsec_epoch_s(ts_text: str) -> float | None:
    """Parses a sub-second ISO-8601 timestamp string into POSIX epoch seconds."""
    cleaned = ts_text.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    m_frac = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\.(\d+)([+-]\d{2}:\d{2})$", cleaned)
    if not m_frac:
        return None
    frac_us = (m_frac.group(2) + "000000")[:6]
    normalized = f"{m_frac.group(1)}.{frac_us}{m_frac.group(3)}"
    try:
        return datetime.datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return None


def parse_g5a_health_response(health_status: int | None, health_detail: str) -> dict[str, Any]:
    """Parses CuteAFD `/health` HTTP 503 JSON (`{"status":"unavailable","reason":"..."}`).

    `cuteafd_transport::health::record_failure()` stores the process-terminal failure reason in
    a `OnceLock<String>` surfaced directly by `/health` HTTP 503 JSON without necessarily emitting
    a `tracing` log line. A bare HTTP 503 (or `None` connection error) without CuteAFD's structured
    unavailable JSON + recognized terminal reason does NOT satisfy `terminal_health_recorded`.
    """
    unhealthy = isinstance(health_status, int) and not isinstance(health_status, bool) and health_status != 200
    reason: str | None = None
    remote_arena_terminal = False
    terminal_recorded = False
    if health_status == 503 and isinstance(health_detail, str) and health_detail.strip().startswith("{"):
        try:
            payload = json.loads(health_detail)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, Mapping) and str(payload.get("status") or "").strip().lower() == "unavailable":
            raw_reason = payload.get("reason")
            if isinstance(raw_reason, str) and raw_reason.strip():
                reason = raw_reason.strip()
                lowered = reason.lower()
                remote_arena_terminal = "remotearena terminal failure" in lowered
                terminal_recorded = any(tok in lowered for tok in _G5A_HEALTH_TERMINAL_REASONS)
    return {
        "health_post_kill_unhealthy": unhealthy,
        "health_reason": reason,
        "remote_arena_terminal": remote_arena_terminal,
        "terminal_health_recorded": terminal_recorded,
    }


def parse_g5a_coordinator_logs(log_text: str) -> dict[str, Any]:
    """Parses real coordinator logs for G5(a) `#408` drain timing, local `MappedTable` failover, and terminal health."""
    clean = _ANSI_ESCAPE_RE.sub("", log_text or "")
    lines = clean.splitlines()

    failover_observed = False
    terminal_health_recorded = False
    drain_ms_samples: list[float] = []
    fault_timestamps: list[float] = []
    fault_log_lines = 0

    for line in lines:
        lowered = line.lower()
        is_direct_failover = "failing over explicitly to local mappedtable" in lowered
        is_lookahead_failover = (
            ("token-table decode look-ahead read failed; rows load on demand" in lowered
             or "token-table look-ahead stopped for a request; its rows load on demand" in lowered)
            and "remotearena" in lowered
        )
        if is_direct_failover or is_lookahead_failover:
            failover_observed = True

        is_terminal_line = (
            "remotearena terminal failure" in lowered
            or "health::record_failure" in lowered
            or "process-terminal" in lowered
            or "native target worker stopped" in lowered
        )
        if is_terminal_line:
            terminal_health_recorded = True

        # Strictly scope fault-context lines so normal startup INFO lines (e.g.
        # "V4.1 Spark RemoteArena admission planned") or unrelated debug timing lines
        # NEVER pollute fault timestamps or drain metrics.
        is_explicit_fault = any(tok in lowered for tok in _G5A_EXPLICIT_FAULT_LINE_TOKENS)
        is_qualified_ra_fault = (
            ("remotearena" in lowered or "mappedtable" in lowered)
            and any(q in lowered for q in _G5A_REMOTE_ARENA_FAULT_QUALIFIERS)
        )
        is_fault_context = is_direct_failover or is_lookahead_failover or is_terminal_line or is_explicit_fault or is_qualified_ra_fault
        if is_fault_context:
            fault_log_lines += 1
            m_ts = _G5A_SUBSEC_ISO_TS_RE.search(line)
            if m_ts:
                ts_val = _parse_iso_subsec_epoch_s(m_ts.group("ts"))
                if ts_val is not None:
                    fault_timestamps.append(ts_val)

            line_drain: float | None = None
            m_drain = re.search(r"\bdrain(?:_elapsed)?_ms\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\b", line)
            if m_drain:
                line_drain = float(m_drain.group(1))
            else:
                m_us = re.search(r"\bdrain(?:_elapsed)?_us\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\b", line)
                if m_us:
                    line_drain = float(m_us.group(1)) / 1000.0
                else:
                    m_ns = re.search(r"\bdrain(?:_elapsed)?_ns\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\b", line)
                    if m_ns:
                        line_drain = float(m_ns.group(1)) / 1_000_000.0
                    else:
                        m_dur = re.search(
                            r"\bdrain(?:_elapsed|_duration)?\s*[=:]\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|us|µs|ns|s)\b",
                            line,
                        )
                        if m_dur:
                            val = float(m_dur.group(1))
                            unit = m_dur.group(2)
                            if unit == "ms":
                                line_drain = val
                            elif unit in ("us", "µs"):
                                line_drain = val / 1000.0
                            elif unit == "ns":
                                line_drain = val / 1_000_000.0
                            elif unit == "s":
                                line_drain = val * 1000.0
            if line_drain is not None:
                drain_ms_samples.append(line_drain)

    drain_ms = max(drain_ms_samples) if drain_ms_samples else None
    log_fault_span_ms: float | None = None
    if len(fault_timestamps) >= 2:
        span_s = max(fault_timestamps) - min(fault_timestamps)
        if span_s > 0.0:
            log_fault_span_ms = round(span_s * 1000.0, 3)

    return {
        "local_failover_observed": failover_observed,
        "terminal_health_recorded": terminal_health_recorded,
        "log_drain_ms": round(drain_ms, 3) if drain_ms is not None else None,
        "log_fault_span_ms": log_fault_span_ms,
        "informational_fault_span_ms": log_fault_span_ms,
        "fault_log_lines_count": fault_log_lines,
    }


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    """Safely reads (and caches) an `HTTPError` response body when present."""
    cached = getattr(exc, "_cuteafd_body_cache", None)
    if isinstance(cached, str):
        return cached
    body = ""
    if getattr(exc, "fp", None) is not None:
        try:
            raw = exc.read()
            if isinstance(raw, bytes):
                body = raw.decode("utf-8", errors="replace").strip()[:1000]
            elif isinstance(raw, str):
                body = raw.strip()[:1000]
        except Exception:
            body = ""
    try:
        setattr(exc, "_cuteafd_body_cache", body)
    except Exception:
        pass
    return body


def _classify_g5a_request_exception(
    exc: BaseException,
    *,
    kill_effect_confirmed: bool,
) -> tuple[str, str]:
    """Classifies a G5(a) request exception strictly into `hung`, `terminal_aborted`, or `failed`.

    On multi-Spark topologies where the killed Spark also serves MoE layers and `#408`
    `fail_and_drain` marks process health terminal, in-flight/post-kill requests terminate
    promptly via CuteAFD's structured HTTP 503 unavailable JSON or terminal SSE error frame
    instead of hanging. Bare 503s, HTTP 500s, socket resets, non-terminal SSE errors, and ANY
    error occurring before the Spark kill has demonstrably taken effect remain classified as
    unexpected `failed` and fail closed.
    """
    if _is_timeout_exception(exc):
        return "hung", f"{type(exc).__name__}: {exc}"

    if kill_effect_confirmed:
        if isinstance(exc, urllib.error.HTTPError) and exc.code == 503:
            body = _read_http_error_body(exc)
            parsed = parse_g5a_health_response(503, body)
            if parsed["terminal_health_recorded"]:
                return "terminal_aborted", f"HTTP 503 terminal: {parsed['health_reason']}"
        elif isinstance(exc, SseStreamError) or (
            isinstance(exc, RuntimeError) and str(exc).startswith("SSE stream error:")
        ):
            payload = getattr(exc, "error_payload", None)
            if isinstance(payload, Mapping):
                msg_text = str(payload.get("message") or payload)
            else:
                msg_text = str(exc)
            lowered = msg_text.lower()
            if any(tok in lowered for tok in _G5A_TERMINAL_SSE_REASONS):
                return "terminal_aborted", f"SSE terminal: {msg_text[:300]}"

    return "failed", f"{type(exc).__name__}: {exc}"


def resolve_g5a_fault_mode(
    requested_mode: str,
    config: Mapping[str, str],
    topology: ClusterTopology,
) -> str:
    """Resolves whether G5(a) kills a coupled MoE+Engram Spark or a dedicated Engram-only Spark.

    On standard multi-Spark topologies (`1xRTX+4xSpark`, `2xRTX+4xSpark`, `2xRTX+6xSpark`),
    killing `cuteafd-spark-expert-<host>-<port>` terminates an active MoE routed-expert rank
    (inherently terminal for the cluster -> `coupled_moe_terminal_drain`). Only when all 40 V4.1
    MoE layers live onboard on RTX (`RTX_EXPERT_LAYERS >= 40`) or the caller explicitly selects
    `dedicated_engram_failover` does killing the target Spark leave MoE ranks live for local
    `MappedTable` completion failover.
    """
    if requested_mode in VALID_G5A_FAULT_MODES:
        return requested_mode
    if requested_mode != "auto":
        raise ValueError(
            f"invalid G5(a) fault mode {requested_mode!r}; expected one of {list(VALID_G5A_FAULT_MODE_ARGS)}"
        )
    rtx_layers_raw = (config.get("RTX_EXPERT_LAYERS") or "").strip()
    if rtx_layers_raw.isdigit() and int(rtx_layers_raw) >= 40:
        return G5A_MODE_DEDICATED_ENGRAM
    if topology.spark_count > 0:
        return G5A_MODE_COUPLED_MOE_SPARK
    return G5A_MODE_DEDICATED_ENGRAM


def evaluate_g5a_mid_burst_kill(
    receipt: Mapping[str, Any],
    *,
    max_drain_ms: float = G5_MAX_DRAIN_MS,
    fault_mode: str | None = None,
    max_post_kill_inflight_drain_ms: float = G5A_MAX_POST_KILL_INFLIGHT_DRAIN_MS,
) -> dict[str, Any]:
    """Validates G5(a) mid-burst Spark kill for dedicated Engram failover or coupled MoE+Engram terminal drain.

    - `dedicated_engram_failover`: Engram-only Spark fault where MoE ranks stay live; requires
      `#408` `drain_ms <= max_drain_ms`, `hung_requests == 0`, `failed_requests == []`,
      `completed_requests > 0`, `local_failover_observed == True`, `inflight_exact_ok != False`,
      and `terminal_health_recorded == True`.
    - `coupled_moe_terminal_drain`: coupled MoE+Engram Spark kill (e.g., Cell 1 `1xRTX+4xSpark`
      killing MoE rank 3); MoE rank death is inherently terminal for the cluster, so G5(a)
      requires `#408` `drain_ms <= max_drain_ms`, `hung_requests == 0`, `failed_requests == []`
      (zero HTTP 500s — only structured 503 or terminal SSE), `inflight_exact_ok == True`,
      `terminal_health_recorded == True` with `/health` HTTP `503`, and bounded
      `post_kill_inflight_drain_ms <= max_post_kill_inflight_drain_ms` — without falsely
      requiring MoE requests to complete after an MoE rank died.
    """
    violations: list[str] = []
    resolved_mode = str(fault_mode or receipt.get("fault_mode") or "")
    if resolved_mode not in VALID_G5A_FAULT_MODES:
        violations.append(
            f"missing or invalid G5(a) fault_mode={resolved_mode!r}; expected one of {list(VALID_G5A_FAULT_MODES)}"
        )

    if not receipt.get("kill_executed"):
        violations.append("target Spark worker kill did not execute cleanly")

    logs_captured = receipt.get("coordinator_logs_captured")
    if logs_captured is False:
        violations.append(
            f"coordinator logs capture failed or empty "
            f"(rc={receipt.get('coordinator_logs_rc')!r}, container={receipt.get('coordinator_container')!r})"
        )

    drain_ms = _as_finite_float(receipt.get("drain_ms"))
    drain_ms_source = str(receipt.get("drain_ms_source") or ("unknown" if drain_ms is not None else "missing"))
    informational_fault_span_ms = _as_finite_float(
        receipt.get("informational_fault_span_ms")
        if receipt.get("informational_fault_span_ms") is not None
        else receipt.get("log_fault_span_ms")
    )
    if drain_ms_source == "coordinator_log_fault_span":
        violations.append(
            "disallowed heuristic drain_ms_source='coordinator_log_fault_span' "
            "(broad fault-line timestamp spans are informational only and cannot satisfy gated #408 drain_ms)"
        )
    elif drain_ms is None:
        diag_notes: list[str] = []
        if informational_fault_span_ms is not None:
            diag_notes.append(f"informational_fault_span_ms={informational_fault_span_ms:.3f} ms")
        kw = _as_finite_float(receipt.get("kill_command_wall_ms"))
        if kw is not None:
            diag_notes.append(f"kill_command_wall_ms={kw:.3f} ms")
        note_str = f" ({', '.join(diag_notes)})" if diag_notes else ""
        violations.append(f"missing #408 server-side drain_ms measurement{note_str}")
    elif drain_ms < 0.0 or drain_ms > max_drain_ms:
        violations.append(
            f"#408 drain {drain_ms:.3f} ms (source={drain_ms_source}) exceeds budget <= {max_drain_ms:.3f} ms"
        )

    post_kill_inflight_drain_ms = _as_finite_float(receipt.get("post_kill_inflight_drain_ms"))
    if resolved_mode == G5A_MODE_COUPLED_MOE_SPARK:
        if post_kill_inflight_drain_ms is None:
            violations.append("missing post_kill_inflight_drain_ms measurement for coupled MoE Spark kill")
        elif post_kill_inflight_drain_ms < 0.0 or post_kill_inflight_drain_ms > max_post_kill_inflight_drain_ms:
            violations.append(
                f"post-kill in-flight drain {post_kill_inflight_drain_ms:.3f} ms exceeds budget <= "
                f"{max_post_kill_inflight_drain_ms:.3f} ms"
            )
    elif post_kill_inflight_drain_ms is not None and (
        post_kill_inflight_drain_ms < 0.0 or post_kill_inflight_drain_ms > max_post_kill_inflight_drain_ms
    ):
        violations.append(
            f"post-kill in-flight drain {post_kill_inflight_drain_ms:.3f} ms exceeds budget <= "
            f"{max_post_kill_inflight_drain_ms:.3f} ms"
        )

    hung = receipt.get("hung_requests")
    if not _is_nonneg_int(hung) or int(hung) != 0:
        violations.append(f"expected zero hung requests during mid-burst kill, got {hung!r}")

    failed = receipt.get("failed_requests")
    if failed is not None:
        if not isinstance(failed, list):
            violations.append(f"invalid failed_requests payload: {failed!r}")
        elif len(failed) > 0:
            violations.append(
                f"expected zero failed requests during mid-burst kill, got {len(failed)}: {failed[:3]!r}"
            )

    terminal_aborted = receipt.get("terminal_aborted_requests")
    if terminal_aborted is not None and not isinstance(terminal_aborted, list):
        violations.append(f"invalid terminal_aborted_requests payload: {terminal_aborted!r}")

    completed = receipt.get("completed_requests")
    if completed is not None and not _is_nonneg_int(completed):
        violations.append(f"invalid completed_requests payload: {completed!r}")

    inflight_exact = receipt.get("inflight_exact_ok")
    health_status = receipt.get("health_post_kill_status")
    health_unhealthy = (
        isinstance(health_status, int) and not isinstance(health_status, bool) and health_status != 200
    )
    health_is_503 = (
        isinstance(health_status, int) and not isinstance(health_status, bool) and health_status == 503
    )

    if resolved_mode == G5A_MODE_DEDICATED_ENGRAM:
        if completed is not None and _is_nonneg_int(completed) and int(completed) == 0:
            violations.append("no mid-burst requests completed; terminal aborts alone do not satisfy G5(a)")
        if not receipt.get("local_failover_observed"):
            violations.append("local MappedTable failover not observed in coordinator telemetry/logs")
        if inflight_exact is False:
            violations.append("in-flight failover response diverged from exact local oracle")
    elif resolved_mode == G5A_MODE_COUPLED_MOE_SPARK:
        aborted_count = len(terminal_aborted) if isinstance(terminal_aborted, list) else 0
        completed_count = int(completed) if _is_nonneg_int(completed) else 0
        if (completed is not None or terminal_aborted is not None) and (completed_count + aborted_count == 0):
            violations.append(
                "coupled MoE Spark kill observed zero completed or cleanly terminal-aborted requests"
            )
        if inflight_exact is False:
            violations.append("in-flight failover response diverged from exact local oracle")
        elif inflight_exact is not True:
            violations.append(
                f"coupled MoE Spark kill requires inflight_exact_ok=True "
                f"(verified full or partial prefix match against pre-kill oracle), got {inflight_exact!r}"
            )
        if not health_is_503:
            violations.append(
                f"coupled MoE Spark kill requires post-kill /health HTTP 503, got {health_status!r}"
            )

    terminal_ok = bool(receipt.get("terminal_health_recorded"))
    if not terminal_ok:
        violations.append("process-terminal health::record_failure not observed in coordinator logs or /health 503 reason")

    if isinstance(terminal_aborted, list) and len(terminal_aborted) > 0 and not terminal_ok:
        violations.append(
            "terminal_aborted_requests recorded without confirmed process-terminal coordinator health"
        )

    return {
        "ok": len(violations) == 0,
        "verdict": "PASS" if not violations else "FAIL",
        "fault_mode": resolved_mode,
        "drain_ms": drain_ms,
        "drain_ms_source": drain_ms_source,
        "informational_fault_span_ms": informational_fault_span_ms,
        "kill_command_wall_ms": _as_finite_float(receipt.get("kill_command_wall_ms")),
        "post_kill_inflight_drain_ms": post_kill_inflight_drain_ms,
        "max_post_kill_inflight_drain_ms": max_post_kill_inflight_drain_ms,
        "teardown_wall_ms": _as_finite_float(receipt.get("teardown_wall_ms")),
        "coordinator_logs_captured": logs_captured if isinstance(logs_captured, bool) else None,
        "max_drain_ms": max_drain_ms,
        "hung_requests": hung,
        "failed_requests": list(failed) if isinstance(failed, list) else failed,
        "terminal_aborted_requests": list(terminal_aborted) if isinstance(terminal_aborted, list) else terminal_aborted,
        "local_failover_observed": bool(receipt.get("local_failover_observed")),
        "inflight_exact_ok": inflight_exact,
        "terminal_health_recorded": terminal_ok,
        "health_post_kill_status": health_status,
        "health_post_kill_unhealthy": health_unhealthy,
        "violations": violations,
    }


def extract_resolved_setting(payload: Mapping[str, Any] | None, name: str) -> str | None:
    """Extracts a resolved setting value (e.g. `engram-placement`) from `/v1/bench/status`, bench report, or dict."""
    if not isinstance(payload, Mapping):
        return None
    # Direct flat dict {"engram-placement": "local"} or {"resolved_settings": {"engram-placement": ...}}
    if isinstance(payload.get(name), str):
        return str(payload[name])
    rs = payload.get("resolved_settings")
    if isinstance(rs, Mapping):
        val = rs.get(name)
        if isinstance(val, str):
            return val
        if isinstance(val, Mapping) and isinstance(val.get("value"), str):
            return str(val["value"])

    # Shipped CuteAFD list-of-Setting format in `/v1/bench/status` (`settings: [...]`)
    # or `report.server.configuration.settings`.
    candidates: list[Any] = [payload.get("settings")]
    srv = payload.get("server")
    if isinstance(srv, Mapping):
        cfg = srv.get("configuration")
        if isinstance(cfg, Mapping):
            candidates.append(cfg.get("settings"))
    cfg_top = payload.get("configuration")
    if isinstance(cfg_top, Mapping):
        candidates.append(cfg_top.get("settings"))

    for settings_list in candidates:
        if isinstance(settings_list, list):
            for item in settings_list:
                if isinstance(item, Mapping) and item.get("name") == name:
                    val = item.get("value")
                    if isinstance(val, str):
                        return val
        elif isinstance(settings_list, Mapping):
            val = settings_list.get(name)
            if isinstance(val, str):
                return val
            if isinstance(val, Mapping) and isinstance(val.get("value"), str):
                return str(val["value"])
    return None


def extract_preloaded_bytes(payload: Mapping[str, Any] | None) -> int | None:
    """Extracts `mapped_placement.preloaded_bytes` from bench report, `/v1/memory`, or compact dict."""
    if not isinstance(payload, Mapping):
        return None
    if _is_nonneg_int(payload.get("preloaded_bytes")):
        return int(payload["preloaded_bytes"])
    mp = payload.get("mapped_placement")
    if isinstance(mp, Mapping) and _is_nonneg_int(mp.get("preloaded_bytes")):
        return int(mp["preloaded_bytes"])
    srv = payload.get("server")
    if isinstance(srv, Mapping):
        cfg = srv.get("configuration")
        if isinstance(cfg, Mapping):
            cfg_mp = cfg.get("mapped_placement")
            if isinstance(cfg_mp, Mapping) and _is_nonneg_int(cfg_mp.get("preloaded_bytes")):
                return int(cfg_mp["preloaded_bytes"])
    ha = payload.get("host_admission")
    if isinstance(ha, Mapping):
        if _is_nonneg_int(ha.get("preloaded_bytes")):
            return int(ha["preloaded_bytes"])
        mapped = ha.get("mapped")
        if isinstance(mapped, Mapping) and _is_nonneg_int(mapped.get("preloaded_bytes")):
            return int(mapped["preloaded_bytes"])
    return None


def detect_synthetic_refusal_hooks(
    *,
    launch_env: Mapping[str, str] | None = None,
    wip_cargo_features: str | None = None,
    coordinator_logs: str | None = None,
) -> list[str]:
    """Detects any forbidden test-only refusal hook in env, Cargo features, or daemon logs."""
    found: list[str] = []
    if launch_env:
        for k, v in launch_env.items():
            combined = f"{k}={v}"
            for needle in FORBIDDEN_SYNTHETIC_REFUSAL_HOOKS:
                if needle.lower() in combined.lower():
                    found.append(f"env:{k}({needle})")
    if wip_cargo_features:
        for needle in FORBIDDEN_SYNTHETIC_REFUSAL_HOOKS:
            if needle.lower() in wip_cargo_features.lower():
                found.append(f"cargo_feature:{needle}")
    if coordinator_logs:
        lowered = coordinator_logs.lower()
        for needle in FORBIDDEN_SYNTHETIC_REFUSAL_HOOKS:
            if needle.lower() in lowered:
                found.append(f"log:{needle}")
    return found


def parse_g5b_coordinator_logs(log_text: str) -> dict[str, Any]:
    """Parses real PR 1b coordinator logs for G5(b) initial Spark selection, decline, and mapped-only fallback."""
    engram_granted: bool | None = None
    engram_resolved_initial: str | None = None
    for line in log_text.splitlines():
        if "V4.1 Spark RemoteArena admission planned" in line:
            m_g = re.search(r"engram_granted\s*=\s*(true|false)", line)
            if m_g:
                engram_granted = m_g.group(1) == "true"
            m_r = re.search(r"engram_resolved\s*=\s*\"?([a-zA-Z0-9_-]+)\"?", line)
            if m_r:
                engram_resolved_initial = m_r.group(1).lower()

    fallback_line: str | None = None
    for line in log_text.splitlines():
        if "ENGRAM_PLACEMENT=auto fell back to mapped-only local after confirmed all-rank Spark" in line:
            fallback_line = line
            break

    decline_reason: str | None = None
    log_preloaded_bytes: int | None = None
    if fallback_line:
        m_pre = re.search(r"preloaded_bytes\s*=\s*(\d+)", fallback_line)
        if m_pre:
            log_preloaded_bytes = int(m_pre.group(1))
        m_reason = re.search(r'reason\s*=\s*"([^"]+)"', fallback_line)
        if m_reason:
            decline_reason = m_reason.group(1).strip()
        else:
            # tracing_subscriber Display formatting (`%reason`) emits unquoted text until the next `key=` field.
            m_reason2 = re.search(
                r"\breason\s*=\s*(.+?)(?=\s+[a-z_][a-z0-9_]*\s*=|$)",
                fallback_line,
            )
            if m_reason2:
                decline_reason = m_reason2.group(1).strip()

    declined_observed = bool(
        fallback_line
        or "RemoteEngramAdmissionOutcome::Declined" in log_text
        or "DeclinedAndReleased" in log_text
        or "CompletedEngramAdmission::Declined" in log_text
        or "EngramHostPushOutcome::Declined" in log_text
    )
    return {
        "initial_admission": {
            "engram_granted": engram_granted,
            "engram_resolved": engram_resolved_initial,
        },
        "declined_observed": declined_observed,
        "decline_reason": decline_reason,
        "fallback_logged": fallback_line is not None,
        "log_preloaded_bytes": log_preloaded_bytes,
    }


def verify_g5b_real_memory_refusal_receipt(
    receipt: Mapping[str, Any],
    *,
    expected_spark_ranks: int,
    target_spark_host: str | None = None,
) -> dict[str, Any]:
    """Strict `#1715` fail-closed verifier for G5(b) real Spark memory refusal under `ENGRAM_PLACEMENT=auto`.

    Asserts ZERO test-only refusal hooks, real bounded Spark memory occupancy + cleanup, AND ALL 4 transitions:
      1. Candidate actually selected Spark offload initially (FAIL if candidate stayed local initially!).
      2. Target Spark genuinely declined THP/host-arena allocation/push.
      3. All sibling Sparks released/unmapped `0 B` retained (zero `remote-arena/engram` or `registration`,
         workers stayed alive).
      4. Server republished `ResolvedSettings` (`engram-placement = local` + explicit fallback reason),
         kept `preloaded_bytes == 0`, preserved `other_bytes == 0`, and passed live serving smoke!
    """
    violations: list[str] = []
    t1_reasons: list[str] = []
    t2_reasons: list[str] = []
    t3_reasons: list[str] = []
    t4_reasons: list[str] = []

    # Optionally enrich missing structured fields from raw coordinator logs.
    raw_logs = str(receipt.get("coordinator_logs") or "")
    parsed_logs = parse_g5b_coordinator_logs(raw_logs) if raw_logs else {}

    # Pre-check A: Zero test-only synthetic refusal hooks!
    hooks_found = detect_synthetic_refusal_hooks(
        launch_env=receipt.get("launch_env") if isinstance(receipt.get("launch_env"), Mapping) else None,
        wip_cargo_features=receipt.get("wip_cargo_features"),
        coordinator_logs=raw_logs or None,
    )
    if hooks_found:
        violations.append(f"forbidden synthetic refusal hook detected: {hooks_found}")

    # Pre-check B: ENGRAM_PLACEMENT=auto + real occupier ran & cleaned up (works on default builds
    # after PR 2 promotion as well as historical sealed `dev-engram-auto-candidate` receipts).
    req_mode = str(receipt.get("engram_placement_requested") or "").lower()
    if req_mode != "auto":
        violations.append(f"G5(b) must run ENGRAM_PLACEMENT=auto, got {req_mode!r}")

    occ = receipt.get("occupier")
    if not isinstance(occ, Mapping):
        violations.append("missing real Spark memory occupier telemetry")
    else:
        if occ.get("ready_timed_out"):
            violations.append(
                f"real Spark memory occupier readiness timed out ({occ.get('error') or 'timeout'})"
            )
        if (
            occ.get("status") == "aborted"
            or occ.get("phase") == "aborted_insufficient_starting_headroom"
            or occ.get("aborted") is True
        ):
            violations.append(
                f"real Spark memory occupier aborted before pre-stage ({occ.get('error') or occ.get('phase')})"
            )
        elif occ.get("error") and not occ.get("ready_timed_out"):
            violations.append(f"real Spark memory occupier failed ({occ.get('error')})")
        occ_bytes = occ.get("occupied_bytes")
        if not _is_nonneg_int(occ_bytes) or int(occ_bytes) <= 0:
            violations.append(f"real Spark memory occupier must occupy > 0 bytes, got {occ_bytes!r}")
        if occ.get("cleaned_up") is not True:
            violations.append("real Spark memory occupier cleanup was not confirmed (cleaned_up != True)")
        if target_spark_host and occ.get("host") and occ.get("host") != target_spark_host:
            violations.append(
                f"memory occupier ran on {occ.get('host')!r}, expected target_spark_host={target_spark_host!r}"
            )

    # Transition 1: Candidate ACTUALLY selected Spark offload initially (never stayed local!).
    init_adm = receipt.get("initial_admission")
    if not isinstance(init_adm, Mapping):
        init_adm = parsed_logs.get("initial_admission") if isinstance(parsed_logs.get("initial_admission"), Mapping) else {}
    init_granted = init_adm.get("engram_granted")
    init_resolved = str(init_adm.get("engram_resolved") or "").lower()
    if init_granted is not True:
        t1_reasons.append(f"initial admission did not grant Spark Engram (engram_granted={init_granted!r})")
    if init_resolved != "spark":
        t1_reasons.append(
            f"candidate did not select Spark offload initially (engram_resolved={init_resolved!r}, expected 'spark')"
        )
    t1_ok = len(t1_reasons) == 0

    # Transition 2: Target Spark genuinely declined.
    decline = receipt.get("target_decline")
    if isinstance(decline, Mapping):
        declined_flag = decline.get("declined") is True
        decline_reason = str(decline.get("reason") or "").strip()
        decline_synthetic = decline.get("synthetic_hook") is True
        if decline_synthetic:
            t2_reasons.append("target decline was generated by a synthetic hook rather than real memory pressure")
    else:
        declined_flag = bool(parsed_logs.get("declined_observed"))
        decline_reason = str(parsed_logs.get("decline_reason") or "").strip()
    if not declined_flag:
        t2_reasons.append("target Spark Declined refusal was not observed")
    if not decline_reason:
        t2_reasons.append("missing explicit target Spark decline reason")
    t2_ok = len(t2_reasons) == 0

    # Transition 3: All sibling Sparks released/unmapped 0 B retained (and workers stayed alive).
    mem_payload = receipt.get("memory_after_fallback")
    if not isinstance(mem_payload, Mapping):
        t3_reasons.append("missing post-fallback /v1/memory ledger payload")
        mem_audit: dict[str, Any] = {"ok": False, "other_bytes_total": None, "spark_ranks_checked": 0, "spark_owners": {}}
    else:
        mem_audit = audit_memory_ledger(mem_payload, expected_spark_ranks=0, require_owners=())
        spark_owners = mem_audit.get("spark_owners") or {}
        if expected_spark_ranks > 0 and len(spark_owners) < expected_spark_ranks:
            t3_reasons.append(
                f"expected {expected_spark_ranks} Spark rank(s) in post-fallback ledger, found {len(spark_owners)}"
            )
        for sdev, by_scope in sorted(spark_owners.items()):
            for forbidden_scope in (OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION):
                retained = sum(by_scope.get(forbidden_scope, []))
                if retained != 0:
                    t3_reasons.append(
                        f"{sdev}: retained {retained} B under `{forbidden_scope}` after fallback (must be 0 B)"
                    )

    sibling_liveness = receipt.get("sibling_workers_alive")
    if isinstance(sibling_liveness, Mapping):
        dead = [h for h, alive in sorted(sibling_liveness.items()) if alive is not True]
        if dead:
            t3_reasons.append(f"sibling Spark worker(s) died instead of staying alive on decline: {dead}")
    elif sibling_liveness is False:
        t3_reasons.append("sibling Spark workers did not stay alive on decline")
    t3_ok = len(t3_reasons) == 0

    # Transition 4: Server republished ResolvedSettings (`engram-placement = local` + reason),
    # kept `preloaded_bytes == 0`, preserved `other_bytes == 0`, and passed live serving smoke!
    resolved_payload = receipt.get("resolved_settings")
    if not isinstance(resolved_payload, Mapping):
        resolved_payload = receipt.get("bench_status") if isinstance(receipt.get("bench_status"), Mapping) else None
    effective_placement = extract_resolved_setting(resolved_payload, "engram-placement")
    if effective_placement is None or effective_placement.lower() != "local":
        t4_reasons.append(
            f"ResolvedSettings engram-placement must be 'local' after fallback, got {effective_placement!r}"
        )

    fallback_reason = str(
        receipt.get("fallback_reason")
        or (
            (receipt.get("mapped_placement") or {}).get("reason")
            if isinstance(receipt.get("mapped_placement"), Mapping)
            else ""
        )
        or decline_reason
        or ""
    ).strip()
    if not fallback_reason:
        t4_reasons.append("missing explicit fallback reason after auto -> local transition")

    preloaded = extract_preloaded_bytes(
        receipt.get("mapped_placement") if isinstance(receipt.get("mapped_placement"), Mapping) else receipt
    )
    if preloaded is None:
        preloaded = parsed_logs.get("log_preloaded_bytes")
    if preloaded is None:
        t4_reasons.append("missing mapped_placement.preloaded_bytes telemetry after fallback")
    elif preloaded != 0:
        t4_reasons.append(f"fallback must remain mapped-only (preloaded_bytes == 0), got {preloaded}")

    if not mem_audit.get("ok") or mem_audit.get("other_bytes_total") != 0:
        t4_reasons.append(
            f"post-fallback memory ledger failed (ok={mem_audit.get('ok')!r}, "
            f"other_bytes_total={mem_audit.get('other_bytes_total')!r})"
        )

    smoke = receipt.get("serving_smoke")
    if not isinstance(smoke, Mapping) or smoke.get("ok") is not True or int(smoke.get("prompts_passed") or 0) < 1:
        t4_reasons.append(f"post-fallback live serving smoke did not pass ({smoke!r})")
    t4_ok = len(t4_reasons) == 0

    all_violations = [*violations, *t1_reasons, *t2_reasons, *t3_reasons, *t4_reasons]
    return {
        "ok": len(all_violations) == 0,
        "verdict": "PASS" if not all_violations else "FAIL",
        "no_synthetic_refusal_hooks": len(hooks_found) == 0,
        "synthetic_hooks_found": hooks_found,
        "transitions": {
            "t1_selected_spark_initially": {"ok": t1_ok, "reasons": t1_reasons},
            "t2_target_spark_declined": {"ok": t2_ok, "reasons": t2_reasons, "decline_reason": decline_reason or None},
            "t3_siblings_released_zero_bytes": {"ok": t3_ok, "reasons": t3_reasons},
            "t4_local_fallback_republished_and_served": {
                "ok": t4_ok,
                "reasons": t4_reasons,
                "effective_engram_placement": effective_placement,
                "preloaded_bytes": preloaded,
                "fallback_reason": fallback_reason or None,
            },
        },
        "memory_after_fallback_audit": mem_audit,
        "violations": all_violations,
    }


# ---------------------------------------------------------------------------
# G6 Exact Memory Accounting & Leak Verification
# ---------------------------------------------------------------------------


def extract_coordinator_host_owners(payload: Mapping[str, Any]) -> dict[str, int]:
    """Extracts coordinator pinned/host named owner byte totals (e.g. `v41/engram-row-cache`, `v41/engram-uncached-scratch`)."""
    owners: dict[str, int] = {}
    if not isinstance(payload, Mapping):
        return owners
    # 1. `/v1/memory` or `/console/memory`: `pinned.scopes` dict
    pinned = payload.get("pinned")
    if isinstance(pinned, Mapping):
        scopes = pinned.get("scopes")
        if isinstance(scopes, Mapping):
            for scope, nbytes in scopes.items():
                if isinstance(scope, str) and _is_nonneg_int(nbytes):
                    owners[scope] = int(nbytes)
    # 2. `host_admission.items` / `host_ledger.items` list of {group/owner/scope, bytes}
    for key in ("host_admission", "host_ledger"):
        obj = payload.get(key)
        if isinstance(obj, Mapping):
            items = obj.get("items") or obj.get("owners")
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, Mapping):
                        name = item.get("group") or item.get("owner") or item.get("scope") or item.get("name")
                        nbytes = item.get("bytes")
                        if isinstance(name, str) and _is_nonneg_int(nbytes):
                            owners[name] = owners.get(name, 0) + int(nbytes)
    return owners


def audit_g6_memory_accounting(
    payload: Mapping[str, Any],
    *,
    mode: str,
    expected_spark_ranks: int,
    expected_engram_bytes_per_rank: int | None = None,
    census_tolerance_bytes: int = int(G6_DEFAULT_CENSUS_TOLERANCE_MIB * (1 << 20)),
    mapped_placement: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Audits G6 exact coordinator GPU/host + Spark `RemoteArenaTelemetryGuard` owner accounting."""
    if mode not in ("spark", "local_fallback", "local"):
        raise ValueError(f"mode must be 'spark', 'local_fallback', or 'local', got {mode!r}")

    require_spark_owners: tuple[str, ...] = (
        (OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION) if mode == "spark" else ()
    )
    ledger = audit_memory_ledger(
        payload,
        expected_spark_ranks=expected_spark_ranks if mode == "spark" else 0,
        require_owners=require_spark_owners,
    )
    violations = list(ledger["violations"])
    coord_owners = extract_coordinator_host_owners(payload)

    # Check coordinator host_admission / host_ledger other_bytes == 0 if present.
    for key in ("host_admission", "host_ledger"):
        obj = payload.get(key)
        if isinstance(obj, Mapping) and "other_bytes" in obj:
            hb_other = obj.get("other_bytes")
            if not _is_nonneg_int(hb_other) or int(hb_other) != 0:
                violations.append(f"coordinator {key}: forbidden nonzero other_bytes={hb_other!r}")

    preloaded = extract_preloaded_bytes(mapped_placement if mapped_placement is not None else payload)
    if mode in ("spark", "local_fallback"):
        if preloaded is not None and preloaded != 0:
            violations.append(f"mode={mode}: expected preloaded_bytes == 0, got {preloaded}")

    if mode == "spark":
        if coord_owners:
            for req in (OWNER_V41_ENGRAM_ROW_CACHE, OWNER_V41_ENGRAM_UNCACHED_SCRATCH):
                if coord_owners.get(req, 0) <= 0:
                    violations.append(f"coordinator host ledger missing active Spark owner `{req}`")
        if expected_engram_bytes_per_rank is not None:
            for sdev, by_scope in sorted((ledger.get("spark_owners") or {}).items()):
                hits = by_scope.get(OWNER_REMOTE_ARENA_ENGRAM, [])
                if len(hits) != 1:
                    violations.append(
                        f"{sdev}: expected exactly one `{OWNER_REMOTE_ARENA_ENGRAM}` entry for exact census, got {len(hits)} ({hits})"
                    )
                else:
                    diff = abs(hits[0] - expected_engram_bytes_per_rank)
                    if diff > census_tolerance_bytes:
                        violations.append(
                            f"{sdev}: `{OWNER_REMOTE_ARENA_ENGRAM}`={hits[0]} B differs from expected "
                            f"{expected_engram_bytes_per_rank} B by {diff} B (tolerance={census_tolerance_bytes} B)"
                        )
    else:
        # Local or post-fallback/restart: ZERO retained Engram/registration bytes on Sparks,
        # and zero uncached RDMA scratch on coordinator.
        spark_owners = ledger.get("spark_owners") or {}
        if expected_spark_ranks > 0 and len(spark_owners) < expected_spark_ranks:
            violations.append(
                f"expected {expected_spark_ranks} Spark rank(s) in post-fallback/local ledger, found {len(spark_owners)}"
            )
        for sdev, by_scope in sorted(spark_owners.items()):
            for scope in (OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION):
                retained = sum(by_scope.get(scope, []))
                if retained != 0:
                    violations.append(
                        f"{sdev}: leaked {retained} B under `{scope}` when Remote Engram is inactive (must be 0 B)"
                    )
        if coord_owners.get(OWNER_V41_ENGRAM_UNCACHED_SCRATCH, 0) != 0:
            violations.append(
                f"coordinator retained {coord_owners[OWNER_V41_ENGRAM_UNCACHED_SCRATCH]} B under "
                f"`{OWNER_V41_ENGRAM_UNCACHED_SCRATCH}` while local"
            )

    return {
        "ok": len(violations) == 0,
        "verdict": "PASS" if not violations else "FAIL",
        "mode": mode,
        "other_bytes_total": ledger.get("other_bytes_total"),
        "spark_ranks_checked": ledger.get("spark_ranks_checked"),
        "coordinator_host_owners": coord_owners,
        "preloaded_bytes": preloaded,
        "ledger": ledger,
        "violations": violations,
    }


def evaluate_g6_accounting_cycle(
    active_before_payload: Mapping[str, Any],
    active_after_payload: Mapping[str, Any],
    post_restart_or_fallback_payload: Mapping[str, Any],
    *,
    expected_spark_ranks: int,
    expected_engram_bytes_per_rank: int | None = None,
    census_tolerance_bytes: int = int(G6_DEFAULT_CENSUS_TOLERANCE_MIB * (1 << 20)),
    leak_tolerance_bytes: int = 0,
    active_mapped_placement: Mapping[str, Any] | None = None,
    post_mapped_placement: Mapping[str, Any] | None = None,
    post_run_idle: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Verifies G6 end-to-end: active Spark RemoteArena accounting, zero request leak, zero post-shutdown/fallback retention, idle clean."""
    active_before = audit_g6_memory_accounting(
        active_before_payload,
        mode="spark",
        expected_spark_ranks=expected_spark_ranks,
        expected_engram_bytes_per_rank=expected_engram_bytes_per_rank,
        census_tolerance_bytes=census_tolerance_bytes,
        mapped_placement=active_mapped_placement,
    )
    active_after = audit_g6_memory_accounting(
        active_after_payload,
        mode="spark",
        expected_spark_ranks=expected_spark_ranks,
        expected_engram_bytes_per_rank=expected_engram_bytes_per_rank,
        census_tolerance_bytes=census_tolerance_bytes,
        mapped_placement=active_mapped_placement,
    )
    active_leak = check_memory_leak(
        active_before["ledger"],
        active_after["ledger"],
        tolerance_bytes=leak_tolerance_bytes,
    )
    post_zero = audit_g6_memory_accounting(
        post_restart_or_fallback_payload,
        mode="local_fallback",
        expected_spark_ranks=expected_spark_ranks,
        mapped_placement=post_mapped_placement,
    )

    violations: list[str] = []
    violations.extend(f"active_before: {v}" for v in active_before["violations"])
    violations.extend(f"active_after: {v}" for v in active_after["violations"])
    violations.extend(f"active_leak: {v}" for v in active_leak["violations"])
    violations.extend(f"post_shutdown_or_fallback: {v}" for v in post_zero["violations"])
    if post_run_idle is not None and not post_run_idle.get("clean"):
        violations.append(f"post_run_idle not clean: {post_run_idle}")

    return {
        "ok": len(violations) == 0,
        "verdict": "PASS" if not violations else "FAIL",
        "active_before": active_before,
        "active_after": active_after,
        "active_leak": active_leak,
        "post_shutdown_or_fallback": post_zero,
        "post_run_idle": dict(post_run_idle) if isinstance(post_run_idle, Mapping) else None,
        "violations": violations,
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


def default_console_secret_file(env: Mapping[str, str] | None = None) -> Path:
    """Returns CuteAFD's default persistent console secret path provisioned by release-common.sh."""
    environ = os.environ if env is None else env
    home_raw = environ.get("HOME")
    home = Path(home_raw).expanduser() if home_raw else Path.home()
    return home / ".cache/cuteafd/console/secret"


def resolve_console_secret_file(
    cli_console_secret_file: str | None = None,
    config_console_secret_file: str | None = None,
    env: Mapping[str, str] | None = None,
    *,
    base_url: str | None = None,
    managed_base_url: str | None = None,
    base_url_overridden: bool = False,
) -> str | None:
    """Resolves console secret file from explicit CLI/env, or from config/default ONLY for the
    known local managed loopback deployment.

    Fails closed (returns None) for remote or overridden origins unless explicit console
    credentials were provided via CLI or environment.
    """
    environ = os.environ if env is None else env
    explicit_candidates: list[str | None] = [
        cli_console_secret_file,
        environ.get("CUTEAFD_CONSOLE_SECRET_FILE"),
        environ.get("CONSOLE_SECRET_FILE"),
    ]
    for candidate in explicit_candidates:
        if candidate and str(candidate).strip():
            return str(Path(str(candidate).strip()).expanduser())
    if is_local_managed_base_url(
        base_url,
        managed_base_url=managed_base_url,
        base_url_overridden=base_url_overridden,
    ):
        if config_console_secret_file and str(config_console_secret_file).strip():
            return str(Path(str(config_console_secret_file).strip()).expanduser())
        return str(default_console_secret_file(env=environ))
    return None


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Prevents urllib from following 303 redirects on /console/unlock so Set-Cookie headers are preserved."""

    def redirect_request(self, req: Any, fp: Any, code: Any, msg: Any, headers: Any, newurl: Any) -> Any:
        return None


def _extract_console_cookie_header(headers: Any) -> str | None:
    """Extracts the `cuteafd_console=...` cookie pair (or first Set-Cookie pair) from HTTP response headers."""
    if headers is None:
        return None
    raw_values: list[str] = []
    if hasattr(headers, "get_all"):
        raw_values = [str(v) for v in (headers.get_all("Set-Cookie") or ()) if v]
    elif hasattr(headers, "get"):
        single = headers.get("Set-Cookie")
        if single:
            raw_values = [str(single)]
    fallback: str | None = None
    for raw in raw_values:
        pair = raw.split(";", 1)[0].strip()
        if "=" not in pair:
            continue
        name, value = pair.split("=", 1)
        name = name.strip()
        value = value.strip()
        if not name or not value:
            continue
        if name == "cuteafd_console":
            return f"{name}={value}"
        if fallback is None:
            fallback = f"{name}={value}"
    return fallback


class SseStreamError(RuntimeError):
    """SSE stream error event carrying any partial tokens emitted before the server error frame."""

    def __init__(
        self,
        error_payload: Any,
        *,
        partial_content: str = "",
        partial_reasoning: str = "",
    ) -> None:
        super().__init__(f"SSE stream error: {error_payload}")
        self.error_payload = error_payload
        self.partial_content = partial_content
        self.partial_reasoning = partial_reasoning


class ServeHttpClient:
    """Stdlib-only HTTP client for CuteAFD serving endpoints (/health, /v1/models, /v1/stats, /v1/memory, /v1/thermal, /v1/bench/*, /v1/chat/completions)."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        memory_endpoint: str = "/v1/memory",
        console_secret_file: str | None = None,
        base_url_overridden: bool = False,
        request_timeout_s: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.memory_endpoint = memory_endpoint
        self._base_url_overridden = bool(base_url_overridden)
        if console_secret_file and str(console_secret_file).strip():
            self.console_secret_file: str | None = str(Path(str(console_secret_file).strip()).expanduser())
        else:
            self.console_secret_file = None
        self.request_timeout_s = request_timeout_s
        self._console_cookie: str | None = None
        self._last_console_unlock_error: str | None = None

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

    def _post_json(
        self,
        path: str,
        payload: Mapping[str, Any],
        *,
        timeout: float = 30.0,
        cookie: str | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + path,
            data=body,
            headers=self._headers(content_type="application/json", cookie=cookie),
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _format_auth_failure(self, method: str, path: str, exc: urllib.error.HTTPError) -> str:
        detail = ""
        try:
            raw = exc.read()
            if raw:
                detail = raw.decode("utf-8", errors="replace").strip()[:300]
        except Exception:
            detail = ""
        unlock_note = self._last_console_unlock_error or "none"
        secret_note = self.console_secret_file or "<unset>"
        return (
            f"{method} {path} rejected with HTTP {exc.code}"
            + (f" ({detail})" if detail else "")
            + f"; authentication failed (api_key_configured={bool(self.api_key)}, "
            + f"console_secret_file={secret_note!r}, console_unlock={unlock_note})"
        )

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

    def check_health(self, *, timeout: float = 5.0) -> tuple[int | None, str]:
        """Single non-retrying `/health` probe returning `(http_status_or_none, detail)`.

        Preserves the HTTP error response body (e.g. CuteAFD's HTTP 503 JSON
        `{"status":"unavailable","reason":"..."}`) rather than discarding it.
        """
        req = urllib.request.Request(self.base_url + "/health", headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return int(resp.status), resp.read().decode("utf-8", errors="replace")[:500]
        except urllib.error.HTTPError as exc:
            body = ""
            try:
                raw = exc.read()
                if raw:
                    body = raw.decode("utf-8", errors="replace").strip()[:500]
            except Exception:
                body = ""
            return int(exc.code), (body or str(exc))
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            return None, f"{type(exc).__name__}: {exc}"

    def get_bench_status(self) -> dict[str, Any]:
        """Reads `/v1/bench/status` (public endpoint exposing live `ResolvedSettings` `settings`)."""
        return self.get_json("/v1/bench/status", timeout=30.0)

    def run_bench_panels(
        self,
        panels: Sequence[str],
        *,
        baseline: bool = True,
        timeout_s: float = 3600.0,
        poll_interval_s: float = 1.0,
    ) -> dict[str, Any]:
        """Starts a `/v1/bench/runs` panel run and polls `/v1/bench/runs/<id>` until completion.

        Authenticates strictly via Bearer `api_key` when configured (never falling back to
        `/console/unlock` on Bearer 401/403), or unlocks and attaches the CuteAFD console cookie
        (`GET /console/unlock`) when `api_key` is absent. Retries once with a refreshed console
        cookie on HTTP 401/403 in keyless cookie mode (e.g. after server restart/cookie expiry),
        and fails closed with a clear diagnostic if authentication still fails.
        """
        payload = {"panels": list(panels), "baseline": bool(baseline)}
        cookie: str | None = None
        if self.api_key:
            try:
                started = self._post_json("/v1/bench/runs", payload, timeout=30.0)
            except urllib.error.HTTPError as exc:
                if exc.code in (401, 403):
                    raise RuntimeError(self._format_auth_failure("POST", "/v1/bench/runs", exc)) from exc
                raise
        else:
            had_cached = bool(self._console_cookie)
            cookie = self._unlock_console_cookie()
            fresh_unlock = (not had_cached) and bool(cookie)
            try:
                started = self._post_json("/v1/bench/runs", payload, timeout=30.0, cookie=cookie)
            except urllib.error.HTTPError as exc:
                if exc.code not in (401, 403):
                    raise
                if not fresh_unlock:
                    refreshed = self._unlock_console_cookie(force_refresh=True)
                    if refreshed:
                        cookie = refreshed
                        try:
                            started = self._post_json("/v1/bench/runs", payload, timeout=30.0, cookie=cookie)
                        except urllib.error.HTTPError as exc2:
                            if exc2.code in (401, 403):
                                raise RuntimeError(
                                    self._format_auth_failure("POST", "/v1/bench/runs", exc2)
                                ) from exc2
                            raise
                    else:
                        raise RuntimeError(self._format_auth_failure("POST", "/v1/bench/runs", exc)) from exc
                else:
                    raise RuntimeError(self._format_auth_failure("POST", "/v1/bench/runs", exc)) from exc

        run_id = started.get("id")
        if not run_id:
            raise RuntimeError(f"POST /v1/bench/runs did not return a run id: {started!r}")

        run_path = f"/v1/bench/runs/{urllib.parse.quote(str(run_id))}"
        deadline = time.monotonic() + timeout_s
        poll_refreshed = False
        while time.monotonic() < deadline:
            try:
                report = self.get_json(run_path, timeout=30.0, cookie=cookie)
                if isinstance(report, Mapping) and (
                    report.get("finished") is True
                    or report.get("completed_at") is not None
                    or report.get("panels") is not None
                ):
                    status_obj = self.get_bench_status()
                    active = status_obj.get("active") if isinstance(status_obj, Mapping) else None
                    if not isinstance(active, Mapping) or active.get("id") != run_id:
                        return dict(report)
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    pass
                elif exc.code in (401, 403) and (not self.api_key) and not poll_refreshed:
                    poll_refreshed = True
                    refreshed = self._unlock_console_cookie(force_refresh=True)
                    if refreshed:
                        cookie = refreshed
                        continue
                    raise RuntimeError(self._format_auth_failure("GET", run_path, exc)) from exc
                elif exc.code in (401, 403):
                    raise RuntimeError(self._format_auth_failure("GET", run_path, exc)) from exc
                else:
                    raise
            time.sleep(min(poll_interval_s, max(0.05, deadline - time.monotonic())))
        raise TimeoutError(f"bench run {run_id} (panels={list(panels)}) did not complete within {timeout_s:.1f}s")

    def get_thermal(self, *, from_s: float | None = None, to_s: float | None = None) -> dict[str, Any]:
        path = "/v1/thermal"
        if from_s is not None:
            params = {"from": f"{from_s:.6f}"}
            if to_s is not None:
                params["to"] = f"{to_s:.6f}"
            path = f"{path}?{urllib.parse.urlencode(params)}"
        return self.get_json(path, timeout=30.0)

    def _unlock_console_cookie(self, *, force_refresh: bool = False) -> str | None:
        if force_refresh:
            self._console_cookie = None
        if self._console_cookie:
            return self._console_cookie
        self._last_console_unlock_error = None
        if not self.console_secret_file:
            if self._base_url_overridden or not is_loopback_base_url(self.base_url):
                self._last_console_unlock_error = (
                    "local console secret auto-discovery disabled for remote or overridden base_url; "
                    "pass --console-secret-file or --api-key-file"
                )
            else:
                self._last_console_unlock_error = "console_secret_file is unset"
            return None
        path = Path(self.console_secret_file).expanduser()
        if not path.is_file():
            self._last_console_unlock_error = f"console secret file not found: {path}"
            return None
        try:
            token = path.read_text(encoding="utf-8").strip()
        except OSError as exc:
            self._last_console_unlock_error = f"could not read console secret file {path}: {exc}"
            return None
        if not token:
            self._last_console_unlock_error = f"console secret file is empty: {path}"
            return None
        url = f"{self.base_url}/console/unlock?{urllib.parse.urlencode({'token': token})}"
        req = urllib.request.Request(url, headers=self._headers())
        opener = urllib.request.build_opener(_NoRedirectHandler)
        headers_obj: Any = None
        try:
            with opener.open(req, timeout=10.0) as resp:
                headers_obj = resp.headers
        except urllib.error.HTTPError as exc:
            try:
                if exc.code in (301, 302, 303, 307, 308):
                    headers_obj = exc.headers
                else:
                    self._last_console_unlock_error = f"HTTP {exc.code} from /console/unlock"
                    return None
            finally:
                exc.close()
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            # Never echo `url` or `token` in diagnostics.
            self._last_console_unlock_error = f"{type(exc).__name__} contacting /console/unlock"
            return None

        cookie = _extract_console_cookie_header(headers_obj)
        if cookie:
            self._console_cookie = cookie
            self._last_console_unlock_error = None
            return self._console_cookie
        self._last_console_unlock_error = "/console/unlock response omitted Set-Cookie header"
        return None

    def get_memory_snapshot(self) -> dict[str, Any]:
        """Reads `/v1/memory` (configured memory endpoint), falling back cleanly to `/v1/stats` or `/console/memory`."""
        mem_cookie = None if self.api_key else self._console_cookie
        if (not self.api_key) and self.memory_endpoint.startswith("/console/") and not mem_cookie:
            mem_cookie = self._unlock_console_cookie()
        try:
            data = self.get_json(self.memory_endpoint, timeout=30.0, cookie=mem_cookie)
            devices, _ = _extract_memory_devices(data)
            if devices:
                return data
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403):
                if self.api_key:
                    raise RuntimeError(self._format_auth_failure("GET", self.memory_endpoint, exc)) from exc
                refreshed = self._unlock_console_cookie(force_refresh=True)
                if refreshed:
                    try:
                        data = self.get_json(self.memory_endpoint, timeout=30.0, cookie=refreshed)
                        devices, _ = _extract_memory_devices(data)
                        if devices:
                            return data
                    except urllib.error.HTTPError as exc2:
                        if exc2.code not in (401, 403, 404, 405):
                            raise
            elif exc.code not in (404, 405):
                raise
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            raise

        stats = self.get_stats()
        devices, _ = _extract_memory_devices(stats)
        if devices:
            return stats

        if not self.api_key:
            had_cached = bool(self._console_cookie)
            cookie = self._unlock_console_cookie()
            if cookie:
                try:
                    return self.get_json("/console/memory", timeout=30.0, cookie=cookie)
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403) and had_cached:
                        refreshed = self._unlock_console_cookie(force_refresh=True)
                        if refreshed:
                            return self.get_json("/console/memory", timeout=30.0, cookie=refreshed)
                    raise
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
                        raise SseStreamError(
                            event["error"],
                            partial_content="".join(content_parts),
                            partial_reasoning="".join(reasoning_parts),
                        )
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
        "--query-gpu=index,uuid,name,pci.bus_id,persistence_mode,power.limit,pstate,memory.total",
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
        entry: dict[str, Any] = {
            "index": int(parts[0]) if parts[0].isdigit() else parts[0],
            "uuid": parts[1],
            "name": parts[2],
            "pci_bus_id": parts[3],
            "persistence_mode": parts[4],
            "power_limit_w": float(parts[5]) if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[5]) else parts[5],
            "pstate": parts[6],
        }
        if len(parts) >= 8 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", parts[7]):
            entry["memory_total_mib"] = float(parts[7])
        gpus.append(entry)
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


def _arm_from_dict(raw: Mapping[str, Any]) -> ArmSpec:
    return ArmSpec(
        stage=str(raw["stage"]),
        pair_index=int(raw["pair_index"]),
        arm_id=str(raw["arm_id"]),
        role=str(raw["role"]),
        label=str(raw["label"]),
        engram_placement=raw.get("engram_placement"),
        engram_fill=raw.get("engram_fill"),
        host_cache_placement=raw.get("host_cache_placement"),
        host_cache_bytes=raw.get("host_cache_bytes"),
        nonce_seed=str(raw["nonce_seed"]),
        config_path=str(raw["config_path"]),
        launch_command=[str(x) for x in raw["launch_command"]],
        stop_command=[str(x) for x in raw["stop_command"]],
        launch_env={str(k): str(v) for k, v in (raw.get("launch_env") or {}).items()},
        expected_spark_owners=[str(x) for x in (raw.get("expected_spark_owners") or [])],
        fallback_cleanup_commands=[[str(y) for y in cmd] for cmd in (raw.get("fallback_cleanup_commands") or [])],
        mount_hf_home_note=raw.get("mount_hf_home_note"),
    )


def _stats_graph_captures(stats: Mapping[str, Any] | None) -> int | None:
    if isinstance(stats, Mapping) and _is_nonneg_int(stats.get("graph_captures")):
        return int(stats["graph_captures"])
    return None


def _graph_captures_delta(before: int | None, after: int | None) -> int | None:
    if before is None or after is None:
        return None
    return after - before


def _is_timeout_exception(exc: BaseException) -> bool:
    if isinstance(exc, (concurrent.futures.TimeoutError, TimeoutError, socket.timeout)):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, (concurrent.futures.TimeoutError, TimeoutError, socket.timeout)):
            return True
    return False


def _read_line_with_timeout(stream: Any, timeout_s: float) -> tuple[str | None, bool]:
    """Reads one line from `stream` on a daemon thread within `timeout_s`.

    Returns `(line, timed_out)`. When `timed_out` is True, `line` is `None`.
    """
    if stream is None:
        return "", False
    result: list[str] = []
    errors: list[BaseException] = []

    def _reader() -> None:
        try:
            result.append(stream.readline())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    reader.join(timeout=max(float(timeout_s), 0.001))
    if reader.is_alive():
        return None, True
    if errors:
        raise errors[0]
    return (result[0] if result else ""), False


def run_g2_fidelity_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G2 (`g2-fidelity`): Standard-tier fidelity verdict (KL == 0 vs local), spec_lossless_set, cache_exact, other_bytes == 0."""
    arm_receipts: dict[str, dict[str, Any]] = {}
    prompts_by_pair: dict[int, list[dict[str, str]]] = {
        idx: build_g2_prompts(seed, plan.g2_prompt_count)
        for idx, seed in enumerate(plan.pair_seeds.get("g2-fidelity", ()))
    }

    for arm in plan.g2_fidelity_arms:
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

            # Untimed warm-up request before greedy exactness + panels.
            _ = client.chat_completion_greedy(
                model=served_model,
                messages=[{"role": "user", "content": f"[warmup:{arm.nonce_seed}] Reply with OK."}],
                max_tokens=min(16, plan.max_tokens),
            )

            thermal_start, thermal_start_err = safe_get_thermal(client)
            t0 = thermal_start.get("now_s") if isinstance(thermal_start, Mapping) else None
            load_before = sample_host_load()

            prompt_records: list[dict[str, Any]] = []
            for pspec in prompts_by_pair.get(arm.pair_index, ()):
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

            # Run Standard-tier fidelity + spec_lossless_set + baseline quick quality (cache_exact).
            panels = ["configuration", "fidelity", "spec_lossless_set"]
            bench_report = client.run_bench_panels(
                panels,
                baseline=True,
                timeout_s=max(plan.ready_timeout_s, 3600.0),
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

            arm_receipts[arm.arm_id] = {
                "arm": asdict(arm),
                "served_model": served_model,
                "ready_s": ready_s,
                "prompts": prompt_records,
                "bench_report": bench_report,
                "fidelity": extract_bench_fidelity_summary(bench_report),
                "spec_lossless_set": extract_spec_lossless_summary(bench_report),
                "cache_exact": extract_cache_exact_summary(bench_report),
                "memory_before": mem_before_audit,
                "memory_after": mem_after_audit,
                "memory_leak": leak_audit,
                "thermal": thermal_audit,
                "host_load_before": load_before,
                "host_load_after": load_after,
            }
        finally:
            tracker.teardown_all()

    cand_mode = "auto" if plan.candidate_auto else "spark"
    comparisons: list[dict[str, Any]] = []
    for pair_idx in range(plan.repeats):
        base_id = f"g2-fidelity-p{pair_idx}-local"
        base_rec = arm_receipts[base_id]
        for fill_mode in plan.engram_fill_modes:
            cand_id = f"g2-fidelity-p{pair_idx}-{cand_mode}-{fill_mode}"
            cand_rec = arm_receipts[cand_id]
            greedy_cmp = compare_greedy_outputs(base_rec["prompts"], cand_rec["prompts"])
            fid_eval = evaluate_g2_fidelity_comparison(
                base_rec["bench_report"],
                cand_rec["bench_report"],
                greedy_comparison=greedy_cmp,
                baseline_memory=base_rec["memory_after"],
                candidate_memory=cand_rec["memory_after"],
                max_kl_delta=plan.g2_max_kl_delta,
                require_spec_lossless=True,
                require_cache_exact=True,
            )
            mem_ok = bool(base_rec["memory_leak"]["ok"] and cand_rec["memory_leak"]["ok"])
            thermal_confounded = bool(base_rec["thermal"]["confounded"] or cand_rec["thermal"]["confounded"])
            confound_reasons: list[str] = []
            if base_rec["thermal"]["confounded"]:
                confound_reasons.extend(f"baseline:{r}" for r in base_rec["thermal"]["reasons"])
            if cand_rec["thermal"]["confounded"]:
                confound_reasons.extend(f"candidate:{r}" for r in cand_rec["thermal"]["reasons"])
            verdict = (
                "PASS"
                if (fid_eval["ok"] and mem_ok and not thermal_confounded)
                else ("CONFOUNDED" if (fid_eval["ok"] and mem_ok and thermal_confounded) else "FAIL")
            )
            comparisons.append(
                {
                    "pair_index": pair_idx,
                    "nonce_seed": base_rec["arm"]["nonce_seed"],
                    "topology": plan.topology_summary,
                    "fill_mode": fill_mode,
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": cand_id,
                    "greedy_exactness": greedy_cmp,
                    "fidelity_evaluation": fid_eval,
                    "memory_ok": mem_ok,
                    "thermal_confounded": thermal_confounded,
                    "confound_reasons": confound_reasons,
                    "verdict": verdict,
                }
            )

    if not comparisons or any(c["verdict"] == "FAIL" for c in comparisons):
        stage_verdict = "FAIL"
    elif any(c["verdict"] == "CONFOUNDED" for c in comparisons):
        stage_verdict = "CONFOUNDED"
    else:
        stage_verdict = "PASS"
    return {
        "stage": "g2-fidelity",
        "verdict": stage_verdict,
        "topology": plan.topology_summary,
        "engram_encoding": plan.engram_encoding,
        "engram_fill_modes": list(plan.engram_fill_modes),
        "arms": arm_receipts,
        "comparisons": comparisons,
    }


def _run_concurrent_decode_batch(
    client: ServeHttpClient,
    *,
    model: str,
    prompts: Sequence[Mapping[str, Any]],
    concurrency: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Executes `concurrency` greedy chat completions concurrently, returning ordered per-prompt records."""
    if concurrency <= 1:
        out: list[dict[str, Any]] = []
        for pspec in prompts[:1]:
            reply = client.chat_completion_greedy(
                model=model,
                messages=[{"role": "user", "content": pspec["prompt"]}],
                max_tokens=max_tokens,
            )
            out.append({"id": pspec["id"], "nonce": pspec["nonce"], "prompt_sha256": pspec["prompt_sha256"], **reply})
        return out

    batch = [prompts[idx % len(prompts)] for idx in range(concurrency)]
    results: list[dict[str, Any] | None] = [None] * concurrency
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_map = {
            pool.submit(
                client.chat_completion_greedy,
                model=model,
                messages=[{"role": "user", "content": pspec["prompt"]}],
                max_tokens=max_tokens,
            ): idx
            for idx, pspec in enumerate(batch)
        }
        for fut in concurrent.futures.as_completed(future_map):
            idx = future_map[fut]
            pspec = batch[idx]
            reply = fut.result()
            results[idx] = {
                "id": f"{pspec['id']}_c{concurrency}_{idx}",
                "nonce": pspec["nonce"],
                "prompt_sha256": pspec["prompt_sha256"],
                **reply,
            }
    return [r for r in results if r is not None]


def run_g3_perf_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G3 (`g3-perf`): 21-pair 8K prefill, 32K A/A power sizing, 32K A/B, and C1/C8/C16 decode."""
    g3_cfg = plan.g3_perf_plan
    stop_bar = float(g3_cfg.get("stop_bar_ratio", G3_STOP_BAR_RATIO))
    cells: dict[str, Any] = {}

    def _run_prefill_cell(cell_name: str, pair_specs: Sequence[Mapping[str, Any]], target_tokens: int) -> dict[str, Any]:
        pair_records: list[dict[str, Any]] = []
        for pspec in pair_specs:
            p_idx = int(pspec["pair_index"])
            pseed = str(pspec["nonce_seed"])
            order = str(pspec["order"])
            prompts = build_g3_prefill_prompts(pseed, target_tokens=target_tokens, count=max(2, plan.g2_prompt_count))
            arm_data: dict[str, dict[str, Any]] = {}
            for raw_arm in pspec["arms"]:
                arm = _arm_from_dict(raw_arm)
                try:
                    ready_s = _launch_arm(
                        arm,
                        tracker,
                        client,
                        ready_timeout_s=plan.ready_timeout_s,
                        run_subprocess=run_subprocess,
                    )
                    served_model = client.get_model_id()
                    prefill_max_tokens = min(16, plan.max_tokens)
                    # Untimed warm-up requests excluded from timed prefill metrics:
                    # - Warm with the exact timed `max_tokens` (not `1`) so decode/verify/index-selection
                    #   graphs at the target context length are captured before `gc_before`.
                    # - Use dedicated cold-nonce warmup prompts spanning the target length and both adjacent
                    #   512-token width buckets (spacing <= 384 target tokens so no 512-token bucket is skipped
                    #   even at ~1.25x token expansion) so distinct cold prompts never cross an uncaptured width
                    #   bucket during timing AND `prompts[0]` stays a true cold prefill rather than a cache hit.
                    if target_tokens >= 16384:
                        warmup_targets = (target_tokens - 384, target_tokens, target_tokens + 384)
                    elif target_tokens >= 2048:
                        warmup_targets = (target_tokens - 256, target_tokens, target_tokens + 256)
                    else:
                        warmup_targets = (target_tokens,)
                    for w_idx, w_target in enumerate(warmup_targets):
                        w_prompt = build_g3_prefill_prompts(
                            f"{pseed}-warmup-{w_idx}",
                            target_tokens=max(64, w_target),
                            count=1,
                        )[0]
                        _ = client.chat_completion_greedy(
                            model=served_model,
                            messages=[{"role": "user", "content": w_prompt["prompt"]}],
                            max_tokens=prefill_max_tokens,
                        )
                    stats_before = client.get_stats()
                    gc_before = _stats_graph_captures(stats_before)
                    thermal_start, thermal_start_err = safe_get_thermal(client)
                    t0 = thermal_start.get("now_s") if isinstance(thermal_start, Mapping) else None

                    timed_records: list[dict[str, Any]] = []
                    for pr in prompts:
                        reply = client.chat_completion_greedy(
                            model=served_model,
                            messages=[{"role": "user", "content": pr["prompt"]}],
                            max_tokens=prefill_max_tokens,
                        )
                        timed_records.append(
                            {"id": pr["id"], "nonce": pr["nonce"], "prompt_sha256": pr["prompt_sha256"], **reply}
                        )

                    stats_after = client.get_stats()
                    gc_after = _stats_graph_captures(stats_after)
                    thermal_end, thermal_end_err = safe_get_thermal(
                        client,
                        from_s=float(t0) if isinstance(t0, (int, float)) and not isinstance(t0, bool) else None,
                    )
                    th_audit = evaluate_thermal_window(
                        thermal_end,
                        max_throttle_fraction=plan.max_throttle_fraction,
                        strict_zero_power_cap=plan.strict_zero_power_cap,
                        host_load=sample_host_load(),
                        max_host_load_ratio=plan.max_host_load_ratio,
                        fetch_error=thermal_end_err,
                    )
                    if thermal_start_err:
                        th_audit["confounded"] = True
                        th_audit["reasons"].append(f"thermal_start_error({thermal_start_err})")
                    timing = summarize_prompt_timings(timed_records)
                    arm_data[arm.role] = {
                        "arm_id": arm.arm_id,
                        "ready_s": ready_s,
                        "prompts": timed_records,
                        "timing": timing,
                        "graph_captures_delta": _graph_captures_delta(gc_before, gc_after),
                        "thermal": th_audit,
                    }
                finally:
                    tracker.teardown_all()

            base = arm_data["baseline"]
            cand = arm_data["candidate"]
            exact = compare_greedy_outputs(base["prompts"], cand["prompts"])
            th_conf = bool(base["thermal"]["confounded"] or cand["thermal"]["confounded"])
            reasons: list[str] = []
            if base["thermal"]["confounded"]:
                reasons.extend(f"baseline:{r}" for r in base["thermal"]["reasons"])
            if cand["thermal"]["confounded"]:
                reasons.extend(f"candidate:{r}" for r in cand["thermal"]["reasons"])
            pair_records.append(
                {
                    "pair_index": p_idx,
                    "nonce_seed": pseed,
                    "order": order,
                    "baseline_value": base["timing"].get("prefill_tok_s"),
                    "candidate_value": cand["timing"].get("prefill_tok_s"),
                    "baseline_median_ttft_s": base["timing"].get("median_ttft_s"),
                    "candidate_median_ttft_s": cand["timing"].get("median_ttft_s"),
                    "prompts_matched": exact["prompts_matched"],
                    "text_exact": exact["text_exact"],
                    "exactness": exact,
                    "thermal_confounded": th_conf,
                    "confound_reasons": reasons,
                    "baseline_graph_captures_delta": base["graph_captures_delta"],
                    "candidate_graph_captures_delta": cand["graph_captures_delta"],
                }
            )
        summary = analyze_paired_log_diff(
            pair_records,
            stop_bar_ratio=stop_bar,
            higher_is_better=True,
            min_settled_pairs=3,
        )
        return {"cell": cell_name, "target_tokens": target_tokens, "pairs": pair_records, "statistics": summary}

    if g3_cfg.get("prefill_8k_pairs"):
        cells["prefill_8k"] = _run_prefill_cell("prefill_8k", g3_cfg["prefill_8k_pairs"], 8192)

    if g3_cfg.get("aa_32k_launches"):
        ttft_matrix: list[list[float]] = []
        aa_prompt_set = build_g3_prefill_prompts(f"{plan.nonce_seed}-aa32k-fixed", target_tokens=32768, count=max(2, plan.g2_prompt_count))
        for raw_arm in g3_cfg["aa_32k_launches"]:
            arm = _arm_from_dict(raw_arm)
            try:
                _launch_arm(arm, tracker, client, ready_timeout_s=plan.ready_timeout_s, run_subprocess=run_subprocess)
                served_model = client.get_model_id()
                aa_warmup = build_g3_prefill_prompts(
                    f"{plan.nonce_seed}-aa32k-warmup", target_tokens=32768, count=1
                )[0]
                _ = client.chat_completion_greedy(
                    model=served_model,
                    messages=[{"role": "user", "content": aa_warmup["prompt"]}],
                    max_tokens=1,
                )
                row_ttfts: list[float] = []
                for pr in aa_prompt_set:
                    reply = client.chat_completion_greedy(
                        model=served_model,
                        messages=[{"role": "user", "content": pr["prompt"]}],
                        max_tokens=1,
                    )
                    row_ttfts.append(float(reply["ttft_s"]))
                ttft_matrix.append(row_ttfts)
            finally:
                tracker.teardown_all()
        cells["aa_32k_power_sizing"] = {
            "cell": "aa_32k_power_sizing",
            "verdict": "PASS",
            "analysis": compute_aa_power_analysis(ttft_matrix),
        }

    if g3_cfg.get("prefill_32k_pairs"):
        cells["prefill_32k"] = _run_prefill_cell("prefill_32k", g3_cfg["prefill_32k_pairs"], 32768)

    if g3_cfg.get("decode_pairs") and g3_cfg.get("decode_concurrencies"):
        concurrencies = [int(c) for c in g3_cfg["decode_concurrencies"]]
        per_c_pairs: dict[int, list[dict[str, Any]]] = {c: [] for c in concurrencies}
        for pspec in g3_cfg["decode_pairs"]:
            p_idx = int(pspec["pair_index"])
            pseed = str(pspec["nonce_seed"])
            order = str(pspec["order"])
            prompts = build_g2_prompts(pseed, max(max(concurrencies), plan.g2_prompt_count))
            arm_by_c: dict[int, dict[str, dict[str, Any]]] = {c: {} for c in concurrencies}
            for raw_arm in pspec["arms"]:
                arm = _arm_from_dict(raw_arm)
                try:
                    _launch_arm(arm, tracker, client, ready_timeout_s=plan.ready_timeout_s, run_subprocess=run_subprocess)
                    served_model = client.get_model_id()
                    warmed_draft_max_c = G3_DECODE_PREWARMED_DRAFT_REQUESTS
                    for conc in concurrencies:
                        # 1 full-shape untimed warm-up batch per concurrency level (AGENTS.md):
                        # match the timed concurrency and full `max_tokens` so prefix cache and
                        # decode trajectory are fully warm before measuring `graph_captures`.
                        _ = _run_concurrent_decode_batch(
                            client,
                            model=served_model,
                            prompts=prompts,
                            concurrency=conc,
                            max_tokens=plan.max_tokens,
                        )
                        if conc > warmed_draft_max_c:
                            # `v41_prewarm.json` prewarms dSpark draft graphs only for requests=1..=8;
                            # warm each higher active request count (using already prefix-cached prompts
                            # from the full warmup above) so staggered tails never capture during timing.
                            draft_warmup_tokens = min(16, plan.max_tokens)
                            for req_count in range(warmed_draft_max_c + 1, conc + 1):
                                _ = _run_concurrent_decode_batch(
                                    client,
                                    model=served_model,
                                    prompts=prompts,
                                    concurrency=req_count,
                                    max_tokens=draft_warmup_tokens,
                                )
                            warmed_draft_max_c = conc
                        stats_before = client.get_stats()
                        gc_before = _stats_graph_captures(stats_before)
                        th_start, th_start_err = safe_get_thermal(client)
                        t0 = th_start.get("now_s") if isinstance(th_start, Mapping) else None

                        t_wall_0 = time.monotonic()
                        recs = _run_concurrent_decode_batch(
                            client,
                            model=served_model,
                            prompts=prompts,
                            concurrency=conc,
                            max_tokens=plan.max_tokens,
                        )
                        wall_s = max(time.monotonic() - t_wall_0, 1e-9)
                        stats_after = client.get_stats()
                        gc_after = _stats_graph_captures(stats_after)
                        th_end, th_end_err = safe_get_thermal(
                            client,
                            from_s=float(t0) if isinstance(t0, (int, float)) and not isinstance(t0, bool) else None,
                        )
                        th_audit = evaluate_thermal_window(
                            th_end,
                            max_throttle_fraction=plan.max_throttle_fraction,
                            strict_zero_power_cap=plan.strict_zero_power_cap,
                            host_load=sample_host_load(),
                            max_host_load_ratio=plan.max_host_load_ratio,
                            fetch_error=th_end_err,
                        )
                        if th_start_err:
                            th_audit["confounded"] = True
                            th_audit["reasons"].append(f"thermal_start_error({th_start_err})")
                        timing = summarize_prompt_timings(recs)
                        agg_tok_s = round(
                            sum(max(int(r.get("completion_tokens") or 0), 1) for r in recs) / wall_s, 3
                        )
                        arm_by_c[conc][arm.role] = {
                            "prompts": recs,
                            "decode_tok_s": timing.get("decode_tok_s") if conc == 1 else agg_tok_s,
                            "graph_captures_delta": _graph_captures_delta(gc_before, gc_after),
                            "thermal": th_audit,
                        }
                finally:
                    tracker.teardown_all()

            for conc in concurrencies:
                base = arm_by_c[conc]["baseline"]
                cand = arm_by_c[conc]["candidate"]
                exact = compare_greedy_outputs(base["prompts"], cand["prompts"])
                th_conf = bool(base["thermal"]["confounded"] or cand["thermal"]["confounded"])
                reasons = [
                    *(f"baseline:{r}" for r in (base["thermal"]["reasons"] if base["thermal"]["confounded"] else ())),
                    *(f"candidate:{r}" for r in (cand["thermal"]["reasons"] if cand["thermal"]["confounded"] else ())),
                ]
                per_c_pairs[conc].append(
                    {
                        "pair_index": p_idx,
                        "nonce_seed": pseed,
                        "order": order,
                        "baseline_value": base["decode_tok_s"],
                        "candidate_value": cand["decode_tok_s"],
                        "prompts_matched": exact["prompts_matched"],
                        "text_exact": exact["text_exact"],
                        "exactness": exact,
                        "thermal_confounded": th_conf,
                        "confound_reasons": reasons,
                        "baseline_graph_captures_delta": base["graph_captures_delta"],
                        "candidate_graph_captures_delta": cand["graph_captures_delta"],
                    }
                )
        for conc in concurrencies:
            stats_res = analyze_paired_log_diff(
                per_c_pairs[conc],
                stop_bar_ratio=stop_bar,
                higher_is_better=True,
                min_settled_pairs=3,
            )
            cells[f"decode_c{conc}"] = {"cell": f"decode_c{conc}", "concurrency": conc, "pairs": per_c_pairs[conc], "statistics": stats_res}

    cell_verdicts = [
        (c.get("statistics") or {}).get("verdict", c.get("verdict", "not settled"))
        for c in cells.values()
    ]
    if not cell_verdicts or any(v == "FAIL" for v in cell_verdicts):
        stage_verdict = "FAIL"
    elif any(v == "CONFOUNDED" for v in cell_verdicts):
        stage_verdict = "CONFOUNDED"
    elif any(v == "not settled" for v in cell_verdicts):
        stage_verdict = "not settled"
    else:
        stage_verdict = "PASS"

    return {
        "stage": "g3-perf",
        "verdict": stage_verdict,
        "topology": plan.topology_summary,
        "stop_bar_ratio": stop_bar,
        "cells": cells,
    }


def _sample_spark_proc_stat(
    probe_commands: Mapping[str, Sequence[str]],
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, dict[str, int] | None]:
    samples: dict[str, dict[str, int] | None] = {}
    for host, cmd in probe_commands.items():
        try:
            proc = run_subprocess(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                samples[host] = parse_proc_stat_cpu(proc.stdout)
            else:
                samples[host] = None
        except (OSError, subprocess.SubprocessError, ValueError):
            samples[host] = None
    return samples


def run_g4_interference_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G4 (`g4-interference`): matched-load concurrent prefill burst + active decode (`spark` vs `local`)."""
    g4_cfg = plan.g4_interference_plan
    if not isinstance(g4_cfg.get("baseline_arm"), Mapping):
        raise ValueError("g4_interference_plan requires `baseline_arm` for matched-load local vs spark TPOT p99 comparison")
    baseline_arm = _arm_from_dict(g4_cfg["baseline_arm"])
    arm = _arm_from_dict(g4_cfg["arm"])
    budgets = g4_cfg["budgets"]
    cpu_probes = g4_cfg.get("spark_cpu_probe_commands") or {}

    shared_seed = arm.nonce_seed
    quiet_decode_prompts = build_g2_prompts(f"{shared_seed}-quiet", max(4, plan.g2_prompt_count))
    burst_decode_prompts = build_g2_prompts(f"{shared_seed}-burst", max(4, plan.g2_prompt_count))
    prefill_prompts = build_g3_prefill_prompts(shared_seed, target_tokens=8192, count=2)

    def _run_arm_windows(
        target_arm: ArmSpec,
        *,
        probe_spark_cpu: bool,
        collect_read_latency: bool,
    ) -> tuple[float, dict[str, Any], dict[str, Any]]:
        try:
            ready_s = _launch_arm(
                target_arm,
                tracker,
                client,
                ready_timeout_s=plan.ready_timeout_s,
                run_subprocess=run_subprocess,
            )
            served_model = client.get_model_id()
            _ = client.chat_completion_greedy(
                model=served_model,
                messages=[{"role": "user", "content": f"[warmup:{target_arm.nonce_seed}] Reply with OK."}],
                max_tokens=min(16, plan.max_tokens),
            )

            def _measure_window(with_prefill_burst: bool) -> dict[str, Any]:
                active_decode_prompts = burst_decode_prompts if with_prefill_burst else quiet_decode_prompts
                load_profile = {
                    "mode": "burst" if with_prefill_burst else "quiet",
                    "decode_concurrency": 1,
                    "decode_prompt_count": len(active_decode_prompts),
                    "prefill_burst_count": len(prefill_prompts) if with_prefill_burst else 0,
                    "prefill_target_tokens": 8192 if with_prefill_burst else 0,
                    "max_tokens": plan.max_tokens,
                }
                mem_snap = client.get_memory_snapshot()
                mem_audit = audit_memory_ledger(
                    mem_snap,
                    expected_spark_ranks=plan.topology.spark_count if target_arm.expected_spark_owners else 0,
                    require_owners=target_arm.expected_spark_owners,
                )
                stats_before = client.get_stats() if collect_read_latency else {}
                cpu_before = (
                    _sample_spark_proc_stat(cpu_probes, run_subprocess=run_subprocess)
                    if probe_spark_cpu
                    else {}
                )
                th_start, th_start_err = safe_get_thermal(client)
                t0 = th_start.get("now_s") if isinstance(th_start, Mapping) else None

                tpot_ms_samples: list[float] = []
                decode_outputs: list[dict[str, Any]] = []
                if with_prefill_burst:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prefill_prompts) + 1) as pool:
                        burst_futs = [
                            pool.submit(
                                client.chat_completion_greedy,
                                model=served_model,
                                messages=[{"role": "user", "content": pp["prompt"]}],
                                max_tokens=4,
                            )
                            for pp in prefill_prompts
                        ]
                        for dp in active_decode_prompts:
                            rep = client.chat_completion_greedy(
                                model=served_model,
                                messages=[{"role": "user", "content": dp["prompt"]}],
                                max_tokens=plan.max_tokens,
                            )
                            ct = max(int(rep.get("completion_tokens") or 1) - 1, 1)
                            tpot_ms_samples.append(1000.0 * float(rep["decode_s"]) / ct)
                            decode_outputs.append(
                                {
                                    "id": dp["id"],
                                    "prompt_sha256": dp["prompt_sha256"],
                                    "content": rep.get("content", ""),
                                    "reasoning_content": rep.get("reasoning_content", ""),
                                    "finish_reason": rep.get("finish_reason"),
                                    "completion_tokens": rep.get("completion_tokens"),
                                }
                            )
                        for fut in burst_futs:
                            fut.result()
                else:
                    for dp in active_decode_prompts:
                        rep = client.chat_completion_greedy(
                            model=served_model,
                            messages=[{"role": "user", "content": dp["prompt"]}],
                            max_tokens=plan.max_tokens,
                        )
                        ct = max(int(rep.get("completion_tokens") or 1) - 1, 1)
                        tpot_ms_samples.append(1000.0 * float(rep["decode_s"]) / ct)
                        decode_outputs.append(
                            {
                                "id": dp["id"],
                                "prompt_sha256": dp["prompt_sha256"],
                                "content": rep.get("content", ""),
                                "reasoning_content": rep.get("reasoning_content", ""),
                                "finish_reason": rep.get("finish_reason"),
                                "completion_tokens": rep.get("completion_tokens"),
                            }
                        )

                cpu_after = (
                    _sample_spark_proc_stat(cpu_probes, run_subprocess=run_subprocess)
                    if probe_spark_cpu
                    else {}
                )
                stats_after = client.get_stats() if collect_read_latency else {}
                th_end, th_end_err = safe_get_thermal(
                    client,
                    from_s=float(t0) if isinstance(t0, (int, float)) and not isinstance(t0, bool) else None,
                )
                th_audit = evaluate_thermal_window(
                    th_end,
                    max_throttle_fraction=plan.max_throttle_fraction,
                    strict_zero_power_cap=plan.strict_zero_power_cap,
                    host_load=sample_host_load(),
                    max_host_load_ratio=plan.max_host_load_ratio,
                    fetch_error=th_end_err,
                )
                if th_start_err:
                    th_audit["confounded"] = True
                    th_audit["reasons"].append(f"thermal_start_error({th_start_err})")

                spark_cpu_pct: dict[str, float | None] = {}
                if probe_spark_cpu:
                    for host in cpu_probes:
                        b = cpu_before.get(host)
                        a = cpu_after.get(host)
                        spark_cpu_pct[host] = compute_cpu_utilization_pct(b, a) if (b and a) else None

                read_lat = (
                    extract_decode_engram_read_latency_us_per_rank(
                        stats_before,
                        stats_after,
                        spark_ranks=max(1, plan.topology.spark_count),
                    )
                    if collect_read_latency
                    else {"us_per_rank": None, "source": "not_applicable_local", "samples": 0}
                )
                ordered_tpot = sorted(tpot_ms_samples)
                p99_idx = min(len(ordered_tpot) - 1, max(0, math.ceil(0.99 * len(ordered_tpot)) - 1))
                return {
                    "arm_id": target_arm.arm_id,
                    "engram_placement": target_arm.engram_placement,
                    "load_profile": load_profile,
                    "concurrency": load_profile["decode_concurrency"] + load_profile["prefill_burst_count"],
                    "prompt_sha256s": [dp["prompt_sha256"] for dp in active_decode_prompts],
                    "prefill_prompt_sha256s": [pp["prompt_sha256"] for pp in prefill_prompts] if with_prefill_burst else [],
                    "decode_outputs": decode_outputs,
                    "decode_read_latency_us_per_rank": read_lat["us_per_rank"],
                    "decode_read_latency_detail": read_lat,
                    "spark_cpu_pct": spark_cpu_pct,
                    "moe_tpot_p99_ms": round(ordered_tpot[p99_idx], 4) if ordered_tpot else None,
                    "moe_tpot_median_ms": round(statistics.median(ordered_tpot), 4) if ordered_tpot else None,
                    "moe_tpot_samples_ms": [round(v, 4) for v in tpot_ms_samples],
                    "memory": mem_audit,
                    "thermal": th_audit,
                }

            quiet_rec = _measure_window(with_prefill_burst=False)
            burst_rec = _measure_window(with_prefill_burst=True)
            return ready_s, quiet_rec, burst_rec
        finally:
            tracker.teardown_all()

    baseline_ready_s, baseline_quiet_metrics, baseline_burst_metrics = _run_arm_windows(
        baseline_arm,
        probe_spark_cpu=False,
        collect_read_latency=False,
    )
    ready_s, quiet_metrics, burst_metrics = _run_arm_windows(
        arm,
        probe_spark_cpu=True,
        collect_read_latency=True,
    )

    burst_prompt_parity = compare_greedy_outputs(
        baseline_burst_metrics.get("decode_outputs") or [],
        burst_metrics.get("decode_outputs") or [],
    )

    evaluation = evaluate_g4_interference(
        quiet_metrics,
        burst_metrics,
        baseline_burst_metrics=baseline_burst_metrics,
        burst_prompt_parity=burst_prompt_parity,
        max_decode_read_us_per_rank=float(budgets["max_decode_read_us_per_rank"]),
        max_spark_cpu_delta_pct=float(budgets["max_spark_cpu_delta_pct"]),
        max_moe_tpot_p99_regression_pct=float(budgets["max_moe_tpot_p99_regression_pct"]),
    )
    return {
        "stage": "g4-interference",
        "verdict": evaluation["verdict"],
        "ready_s": ready_s,
        "baseline_ready_s": baseline_ready_s,
        "topology": plan.topology_summary,
        "baseline_quiet": baseline_quiet_metrics,
        "baseline_burst": baseline_burst_metrics,
        "quiet": quiet_metrics,
        "burst": burst_metrics,
        "burst_prompt_parity": burst_prompt_parity,
        "evaluation": evaluation,
    }


class _CompletedProcessStreamAdapter:
    """Adapts a synchronous `subprocess.CompletedProcess` result to a Popen-like stdout stream for mocked tests."""

    def __init__(self, proc: subprocess.CompletedProcess[str]) -> None:
        combined = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
        self.stdout = io.StringIO(combined)
        self.returncode: int | None = int(proc.returncode)

    def poll(self) -> int | None:
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        return None

    def kill(self) -> None:
        return None


def _iter_stream_lines(
    stream: Any,
    stop_event: threading.Event,
    *,
    poll_s: float = 0.05,
) -> Iterator[str]:
    """Yields lines from `stream`, stopping promptly when `stop_event` is set.

    For real OS pipe/file descriptors (`fileno()` available), uses `select.select` + `os.read`
    with incremental UTF-8 decoding so cancellation wakes within `poll_s` without holding
    `TextIOWrapper` locks even if a descendant still holds the write end open.
    """
    if stream is None:
        return
    fd: int | None = None
    try:
        raw_fd = stream.fileno()
        if isinstance(raw_fd, int) and raw_fd >= 0:
            fd = raw_fd
    except (AttributeError, io.UnsupportedOperation, ValueError, OSError):
        fd = None

    if fd is None:
        if hasattr(stream, "readline"):
            while not stop_event.is_set():
                raw_ln = stream.readline()
                if not raw_ln:
                    break
                yield raw_ln
        else:
            for raw_ln in stream:
                yield raw_ln
                if stop_event.is_set():
                    return
        return

    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    buf = ""
    while not stop_event.is_set():
        try:
            ready, _, _ = select.select([fd], [], [], poll_s)
        except (ValueError, OSError):
            break
        if not ready:
            continue
        try:
            chunk = os.read(fd, 4096)
        except InterruptedError:
            continue
        except OSError:
            break
        if not chunk:
            tail = decoder.decode(b"", final=True)
            if tail:
                buf += tail
            if buf:
                yield buf
            break
        buf += decoder.decode(chunk, final=False)
        while True:
            nl = buf.find("\n")
            if nl < 0:
                break
            yield buf[: nl + 1]
            buf = buf[nl + 1 :]
            if stop_event.is_set():
                return


def _dedicated_pgid(proc: Any) -> int | None:
    """Returns `proc.pid` when `proc` is a real subprocess.Popen in its own dedicated process group."""
    if not isinstance(proc, subprocess.Popen):
        return None
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 0:
        return None
    try:
        own_pgrp = os.getpgrp()
    except OSError:
        return None
    if pid == own_pgrp:
        return None
    try:
        pgid = os.getpgid(pid)
    except OSError:
        return None
    return pgid if pgid == pid and pgid != own_pgrp else None


def _pgid_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _pgid_has_live_members(pgid: int, *, exclude_pid: int | None = None) -> bool:
    """Checks if a process group has any non-zombie members (optionally excluding an unreaped leader PID)."""
    if not _pgid_alive(pgid):
        return False
    proc_root = Path("/proc")
    if proc_root.is_dir():
        try:
            for entry in os.scandir(proc_root):
                if not entry.name.isdigit():
                    continue
                pid = int(entry.name)
                if exclude_pid is not None and pid == exclude_pid:
                    continue
                try:
                    if os.getpgid(pid) != pgid:
                        continue
                except OSError:
                    continue
                try:
                    stat_text = (proc_root / entry.name / "stat").read_text(encoding="utf-8", errors="replace")
                    rparen = stat_text.rfind(")")
                    if rparen != -1:
                        state_fields = stat_text[rparen + 2 :].split()
                        if state_fields and state_fields[0] == "Z":
                            continue
                except OSError:
                    continue
                return True
            return False
        except OSError:
            pass
    return _pgid_alive(pgid)


def _wait_pid_exit_without_reap(proc: Any, timeout_s: float) -> bool | None:
    """Waits for a real subprocess to exit without reaping it (Linux pidfd_open or POSIX waitid WNOWAIT), pinning its PID/PGID.

    Returns True if exited, False if timed out, or None if non-reaping wait is unavailable (e.g. mocks).
    """
    pid = getattr(proc, "pid", None)
    if not isinstance(proc, subprocess.Popen) or not isinstance(pid, int) or pid <= 0:
        return None
    if getattr(proc, "returncode", None) is not None:
        return None

    deadline = time.monotonic() + max(0.0, float(timeout_s))

    pidfd_open = getattr(os, "pidfd_open", None)
    if callable(pidfd_open):
        pfd = None
        while True:
            try:
                pfd = pidfd_open(pid, 0)
                break
            except InterruptedError:
                if time.monotonic() >= deadline:
                    return False
                continue
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    if time.monotonic() >= deadline:
                        return False
                    continue
                pfd = None
                break
        if pfd is not None:
            try:
                while True:
                    remaining = max(0.0, deadline - time.monotonic())
                    try:
                        ready, _, _ = select.select([pfd], [], [], remaining)
                        return bool(ready)
                    except InterruptedError:
                        if time.monotonic() >= deadline:
                            return False
                        continue
                    except OSError as exc:
                        if exc.errno == errno.EINTR:
                            if time.monotonic() >= deadline:
                                return False
                            continue
                        raise
            finally:
                try:
                    os.close(pfd)
                except OSError:
                    pass

    waitid = getattr(os, "waitid", None)
    p_pid = getattr(os, "P_PID", None)
    wexited = getattr(os, "WEXITED", None)
    wnowait = getattr(os, "WNOWAIT", None)
    wnohang = getattr(os, "WNOHANG", None)
    if callable(waitid) and None not in (p_pid, wexited, wnowait, wnohang):
        flags = int(wexited) | int(wnowait) | int(wnohang)
        while True:
            try:
                info = waitid(int(p_pid), pid, flags)
            except InterruptedError:
                if time.monotonic() >= deadline:
                    return False
                continue
            except ChildProcessError:
                return None
            except OSError as exc:
                if exc.errno == errno.EINTR:
                    if time.monotonic() >= deadline:
                        return False
                    continue
                if exc.errno in (errno.ENOSYS, errno.EINVAL, errno.EPERM, errno.EACCES, errno.ECHILD):
                    return None
                raise
            if info is not None:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return False
            time.sleep(min(0.02, remaining))

    return None


def _terminate_pgid_members_while_pinned(
    pgid: int,
    *,
    exclude_pid: int | None = None,
    term_timeout_s: float = 5.0,
    kill_timeout_s: float = 5.0,
    force_kill: bool = False,
) -> None:
    """Stops all non-leader members of a dedicated PGID while the unreaped leader pins that PGID."""
    try:
        if pgid <= 0 or pgid == os.getpgrp():
            return
    except OSError:
        return
    if not _pgid_has_live_members(pgid, exclude_pid=exclude_pid):
        return
    if not force_kill:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except OSError:
            return
        grace_end = time.monotonic() + min(0.5, max(0.0, term_timeout_s))
        while time.monotonic() < grace_end and _pgid_has_live_members(pgid, exclude_pid=exclude_pid):
            time.sleep(0.02)
        if not _pgid_has_live_members(pgid, exclude_pid=exclude_pid):
            return
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        return
    grace_end = time.monotonic() + min(0.5, max(0.0, kill_timeout_s))
    while time.monotonic() < grace_end and _pgid_has_live_members(pgid, exclude_pid=exclude_pid):
        time.sleep(0.02)


def _wait_launch_and_clean_pgid(
    proc: Any,
    *,
    pgid: int | None,
    timeout_s: float,
    term_timeout_s: float = 5.0,
    kill_timeout_s: float = 5.0,
) -> int:
    """Waits for the launcher to exit, stops any surviving PGID descendants BEFORE reaping (preventing PGID reuse), then reaps."""
    safe_pgid: int | None = None
    if isinstance(pgid, int) and pgid > 0:
        try:
            if pgid != os.getpgrp():
                safe_pgid = pgid
        except OSError:
            safe_pgid = None

    pid = getattr(proc, "pid", None) if isinstance(getattr(proc, "pid", None), int) else None
    exited_unreaped = _wait_pid_exit_without_reap(proc, timeout_s)
    if exited_unreaped is False:
        raise subprocess.TimeoutExpired(getattr(proc, "args", []), timeout_s)
    if exited_unreaped is True:
        if safe_pgid is not None:
            _terminate_pgid_members_while_pinned(
                safe_pgid,
                exclude_pid=pid,
                term_timeout_s=term_timeout_s,
                kill_timeout_s=kill_timeout_s,
            )
        return int(proc.wait(timeout=max(1.0, kill_timeout_s)))

    # Without non-reaping wait support (mocks / non-POSIX), never signal a PGID after reaping its leader.
    return int(proc.wait(timeout=timeout_s))


def _stop_process_group(
    proc: Any,
    *,
    pgid: int | None = None,
    term_timeout_s: float = 5.0,
    kill_timeout_s: float = 5.0,
    force_kill: bool = False,
) -> None:
    """Stops a subprocess and (when it owns a dedicated process group) every descendant before reaping the leader."""
    safe_pgid: int | None = None
    if isinstance(pgid, int) and pgid > 0:
        try:
            if pgid != os.getpgrp():
                safe_pgid = pgid
        except OSError:
            safe_pgid = None

    pid = getattr(proc, "pid", None) if isinstance(getattr(proc, "pid", None), int) else None
    already_reaped = getattr(proc, "returncode", None) is not None

    if already_reaped:
        # Never signal a potentially recycled PGID after the leader was already reaped.
        return

    if force_kill:
        if safe_pgid is not None:
            try:
                os.killpg(safe_pgid, signal.SIGKILL)
            except OSError:
                pass
        try:
            proc.kill()
        except Exception:
            pass
        if safe_pgid is not None:
            _terminate_pgid_members_while_pinned(
                safe_pgid,
                exclude_pid=pid,
                term_timeout_s=0.0,
                kill_timeout_s=kill_timeout_s,
                force_kill=True,
            )
        try:
            proc.wait(timeout=kill_timeout_s)
        except Exception:
            pass
        return

    if safe_pgid is not None:
        try:
            os.killpg(safe_pgid, signal.SIGTERM)
        except OSError:
            pass
    try:
        proc.terminate()
    except Exception:
        pass

    exited_unreaped = _wait_pid_exit_without_reap(proc, term_timeout_s)
    if exited_unreaped is True:
        if safe_pgid is not None:
            _terminate_pgid_members_while_pinned(
                safe_pgid,
                exclude_pid=pid,
                term_timeout_s=term_timeout_s,
                kill_timeout_s=kill_timeout_s,
            )
        try:
            proc.wait(timeout=kill_timeout_s)
        except Exception:
            pass
        return

    if exited_unreaped is False:
        if safe_pgid is not None:
            try:
                os.killpg(safe_pgid, signal.SIGKILL)
            except OSError:
                pass
        try:
            proc.kill()
        except Exception:
            pass
        if safe_pgid is not None:
            _terminate_pgid_members_while_pinned(
                safe_pgid,
                exclude_pid=pid,
                term_timeout_s=0.0,
                kill_timeout_s=kill_timeout_s,
                force_kill=True,
            )
        try:
            proc.wait(timeout=kill_timeout_s)
        except Exception:
            pass
        return

    # Fallback for mocks / non-POSIX platforms without pidfd_open or waitid(WNOWAIT):
    # clean any surviving PGID members strictly BEFORE reaping proc, never after proc.wait().
    if safe_pgid is not None:
        _terminate_pgid_members_while_pinned(
            safe_pgid,
            exclude_pid=pid,
            term_timeout_s=term_timeout_s,
            kill_timeout_s=kill_timeout_s,
        )
    wait_failed = False
    try:
        proc.wait(timeout=term_timeout_s)
    except Exception:
        wait_failed = True
    if wait_failed:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=kill_timeout_s)
        except Exception:
            pass


def _start_g5b_launch_proc(
    command: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout_s: float,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]],
    launch_popen_factory: Callable[..., Any] | None,
) -> Any:
    """Starts G5(b)'s `run.sh` launcher in its own process group so barrier/timeout teardown kills all descendants."""
    if launch_popen_factory is not None:
        return launch_popen_factory(
            list(command),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    if run_subprocess is subprocess.run:
        return subprocess.Popen(
            list(command),
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
    proc = run_subprocess(
        list(command),
        env=dict(env),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        check=False,
    )
    return _CompletedProcessStreamAdapter(proc)


def _capture_g5a_coordinator_logs(
    g5a_cfg: Mapping[str, Any],
    *,
    instance: str,
    output_dir: Path,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Captures coordinator logs strictly BEFORE container stop/removal, resolving container name if needed."""
    configured_cmd = [str(x) for x in g5a_cfg["coordinator_logs_command"]]
    coord_container = str(g5a_cfg.get("coordinator_container") or (configured_cmd[-1] if configured_cmd else ""))

    def _run_docker_logs(cmd: Sequence[str]) -> tuple[int, str, str]:
        proc = run_subprocess(
            list(cmd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = stdout + (("\n" + stderr) if stderr else "")
        return int(proc.returncode), combined, stderr.strip()

    rc, log_text, err_text = _run_docker_logs(configured_cmd)
    resolved_container = coord_container

    # If the configured container name failed or returned empty logs, query `docker ps -a`
    # to resolve the actual coordinator container for THIS instance (never another instance!).
    if rc != 0 or not _ANSI_ESCAPE_RE.sub("", log_text).strip():
        ps_proc = run_subprocess(
            ["docker", "ps", "-a", "--filter", "name=cuteafd-coordinator", "--format", "{{.Names}}"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if ps_proc.returncode == 0:
            found_names = [ln.strip() for ln in (ps_proc.stdout or "").splitlines() if ln.strip()]
            candidate: str | None = None
            if instance:
                allowed = [
                    coord_container,
                    f"cuteafd-coordinator-{instance}",
                    f"cuteafd-coordinator-wip-{instance}",
                ]
                for name in allowed:
                    if name and name in found_names:
                        candidate = name
                        break
            else:
                # Without an explicit instance, only match the exact un-instanced
                # `cuteafd-coordinator` container; never guess a sole `cuteafd-coordinator-*`
                # container on a shared host (would attribute another instance's logs).
                if "cuteafd-coordinator" in found_names:
                    candidate = "cuteafd-coordinator"
            if candidate and (candidate != coord_container or rc != 0):
                alt_rc, alt_text, alt_err = _run_docker_logs(["docker", "logs", candidate])
                if alt_rc == 0 and (_ANSI_ESCAPE_RE.sub("", alt_text).strip() or rc != 0):
                    rc, log_text, err_text = alt_rc, alt_text, alt_err
                    resolved_container = candidate

    clean_text = _ANSI_ESCAPE_RE.sub("", log_text)
    captured = rc == 0 and bool(clean_text.strip())
    log_path: str | None = None
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        dest = output_dir / "g5a-coordinator.log"
        dest.write_text(log_text, encoding="utf-8", errors="replace")
        log_path = str(dest)
    except OSError:
        log_path = None

    error_detail: str | None = None
    if rc != 0:
        error_detail = err_text[-400:] if err_text else f"docker logs exited rc={rc}"
    elif not clean_text.strip():
        error_detail = "coordinator logs empty"

    return {
        "container": resolved_container,
        "returncode": rc,
        "log_text": log_text,
        "clean_log_text": clean_text,
        "bytes": len(log_text.encode("utf-8", errors="replace")),
        "captured": captured,
        "path": log_path,
        "tail": clean_text.strip()[-2000:] if clean_text.strip() else "",
        "error": error_detail,
    }


def run_g5_fault_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    popen_factory: Callable[..., Any] | None = None,
    launch_popen_factory: Callable[..., Any] | None = None,
    occupier_ready_timeout_s: float | None = None,
    launch_timeout_override_s: float | None = None,
    require_post_probe_barrier: bool | None = None,
) -> dict[str, Any]:
    """Executes G5 (`g5-fault`): (a) mid-burst Spark kill and (b) real Spark memory refusal under `auto`."""
    popen_fn = subprocess.Popen if popen_factory is None else popen_factory
    g5_cfg = plan.g5_fault_plan
    sub_results: dict[str, Any] = {}

    g5a_cfg = g5_cfg.get("g5a_mid_burst_kill")
    if isinstance(g5a_cfg, Mapping):
        arm = _arm_from_dict(g5a_cfg["arm"])
        ref_prompts = build_g2_prompts(arm.nonce_seed, max(2, plan.g2_prompt_count))
        burst_prompt_tokens = max(64, int(G5A_BURST_PROMPT_TOKENS))
        burst_max_tokens = max(G5A_BURST_MIN_MAX_TOKENS, int(plan.max_tokens))
        ref_max_tokens = burst_max_tokens
        kill_lead_s = max(0.0, float(G5A_KILL_LEAD_S))
        wave_interval_s = max(0.005, float(G5A_WAVE_INTERVAL_S))
        max_staggered_waves = max(0, int(G5A_MAX_STAGGERED_WAVES))

        # Wave 0 carries the exact pre-kill reference prompt (`ref_prompts[0]`, full `burst_max_tokens`
        # so it stays in flight across the kill window) plus cold-nonce multi-kilotoken Engram prompts
        # (`ref_prompts[1:]` replaced with 8K cold prompts at `burst_max_tokens`) so `engram-lookahead`
        # streams hundreds of thousands of fresh Engram RDMA READ rows across every Spark rank right
        # through the remote SSH kill window.
        cold_wave0 = build_g3_prefill_prompts(
            f"{arm.nonce_seed}-g5a-w0",
            target_tokens=burst_prompt_tokens,
            count=max(1, len(ref_prompts) - 1),
        )
        wave0_specs: list[dict[str, Any]] = [
            {
                "id": ref_prompts[0]["id"],
                "prompt": ref_prompts[0]["prompt"],
                "prompt_sha256": ref_prompts[0]["prompt_sha256"],
                "max_tokens": ref_max_tokens,
                "is_reference": True,
                "wave": 0,
            }
        ]
        for c_idx, cpr in enumerate(cold_wave0[: len(ref_prompts) - 1]):
            wave0_specs.append(
                {
                    "id": f"g5a_w0_cold_{c_idx}",
                    "prompt": cpr["prompt"],
                    "prompt_sha256": cpr["prompt_sha256"],
                    "max_tokens": burst_max_tokens,
                    "is_reference": False,
                    "wave": 0,
                }
            )

        g5a_receipt: dict[str, Any] | None = None
        try:
            _launch_arm(arm, tracker, client, ready_timeout_s=plan.ready_timeout_s, run_subprocess=run_subprocess)
            served_model = client.get_model_id()
            # Capture pre-kill golden response for the reference prompt to verify zero wrong bytes.
            baseline_reply = client.chat_completion_greedy(
                model=served_model,
                messages=[{"role": "user", "content": ref_prompts[0]["prompt"]}],
                max_tokens=ref_max_tokens,
            )
            kill_executed = False
            hung_requests = 0
            failed_requests: list[str] = []
            terminal_aborted_requests: list[str] = []
            completed_replies: list[dict[str, Any]] = []
            ref_partial_abort: tuple[str, str] | None = None
            t_burst_start = time.monotonic()
            t_kill_start = t_burst_start
            t_kill_done = t_burst_start
            t_burst_done = t_burst_start
            inflight_at_kill_start = 0
            inflight_at_kill_done = 0
            ref_inflight_at_kill_start = False
            waves_submitted = 1

            state_lock = threading.Lock()
            health_probe_cond = threading.Condition()
            health_probe_in_flight = False
            last_health_probe_result = False
            wave0_entered = 0
            wave0_finished = 0
            wave0_all_entered = threading.Event()
            wave0_all_done = threading.Event()
            kill_issued_event = threading.Event()
            kill_done_event = threading.Event()
            kill_effect_event = threading.Event()
            terminal_seen_event = threading.Event()
            kill_result: dict[str, Any] = {
                "executed": False,
                "t_start": t_burst_start,
                "t_done": t_burst_start,
                "error": None,
            }

            def _confirm_kill_effect_for_error(exc: BaseException, err_ts: float) -> bool:
                """Returns True ONLY if the remote Spark kill has demonstrably taken effect at `err_ts`.

                - Before `kill_command` is invoked (`not kill_issued_event.is_set()` or `err_ts < t_start`):
                  ALWAYS False (pre-kill errors fail closed).
                - Non-terminal or timeout exceptions: ALWAYS False (bucketed as `hung` or `failed`).
                - After `kill_command` exits cleanly (`kill_done_event.is_set()` and `err_ts >= t_done`):
                  True iff `kill_result["executed"]` (and still cross-checked against post-kill
                  coordinator logs / `/health` before final bucketing).
                - While `kill_command` is still in flight (multi-second SSH latency window): ONLY True if
                  a live `/health` probe confirms CuteAFD has already entered process-terminal 503 state
                  (cached in `kill_effect_event` once observed). Errors arriving while `/health` is still
                  healthy (`200 OK`) return False and fail closed as `failed_requests`.
                """
                nonlocal health_probe_in_flight, last_health_probe_result
                if not kill_issued_event.is_set():
                    return False
                if err_ts < float(kill_result["t_start"]):
                    return False
                if _classify_g5a_request_exception(exc, kill_effect_confirmed=True)[0] != "terminal_aborted":
                    return False
                if kill_effect_event.is_set():
                    return True
                if kill_done_event.is_set():
                    if not kill_result["executed"]:
                        return False
                    if err_ts >= float(kill_result["t_done"]):
                        return True
                probe_timeout = min(0.5, max(float(plan.request_timeout_s) * 0.25, 0.1))
                with health_probe_cond:
                    while health_probe_in_flight:
                        health_probe_cond.wait(timeout=probe_timeout)
                        if kill_effect_event.is_set():
                            return True
                        if not health_probe_in_flight:
                            return bool(last_health_probe_result)
                    if kill_effect_event.is_set():
                        return True
                    if kill_done_event.is_set():
                        if not kill_result["executed"]:
                            return False
                        if err_ts >= float(kill_result["t_done"]):
                            return True
                    health_probe_in_flight = True
                is_terminal = False
                try:
                    h_code, h_detail = client.check_health(timeout=probe_timeout)
                    is_terminal = bool(parse_g5a_health_response(h_code, h_detail)["terminal_health_recorded"])
                except Exception:  # noqa: BLE001
                    is_terminal = False
                finally:
                    with health_probe_cond:
                        health_probe_in_flight = False
                        last_health_probe_result = is_terminal
                        if is_terminal:
                            kill_effect_event.set()
                        health_probe_cond.notify_all()
                return is_terminal

            def _exec_g5a_request(spec: Mapping[str, Any]) -> tuple[str, Any, bool]:
                nonlocal wave0_entered, wave0_finished
                is_w0 = int(spec["wave"]) == 0
                if is_w0:
                    with state_lock:
                        wave0_entered += 1
                        if wave0_entered >= len(wave0_specs):
                            wave0_all_entered.set()
                try:
                    reply = client.chat_completion_greedy(
                        model=served_model,
                        messages=[{"role": "user", "content": spec["prompt"]}],
                        max_tokens=int(spec["max_tokens"]),
                    )
                    return (
                        "ok",
                        reply,
                        bool(kill_effect_event.is_set() or (kill_done_event.is_set() and kill_result["executed"])),
                    )
                except Exception as exc:  # noqa: BLE001
                    err_ts = time.monotonic()
                    kill_effect_at_err = _confirm_kill_effect_for_error(exc, err_ts)
                    if kill_effect_at_err:
                        terminal_seen_event.set()
                    return "exc", exc, kill_effect_at_err
                finally:
                    if is_w0:
                        with state_lock:
                            wave0_finished += 1
                            if wave0_finished >= len(wave0_specs):
                                wave0_all_done.set()

            max_workers = max(len(wave0_specs), G5A_MAX_CONCURRENT_INFLIGHT)
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
            submitted: list[tuple[concurrent.futures.Future[tuple[str, Any, bool]], dict[str, Any]]] = []
            collected_outcomes: list[tuple[dict[str, Any], str, Any, bool]] = []
            try:
                for spec in wave0_specs:
                    submitted.append((pool.submit(_exec_g5a_request, spec), spec))

                # Confirm Wave 0 threads are actively executing before initiating the Spark kill.
                enter_wait_s = min(2.0, max(float(plan.request_timeout_s) * 0.5, 0.05))
                wave0_all_entered.wait(timeout=enter_wait_s)
                effective_lead_s = min(kill_lead_s, max(float(plan.request_timeout_s) * 0.5, 0.01))
                if effective_lead_s > 0.0:
                    # Wake immediately if all Wave 0 requests already completed (e.g. instant mocks).
                    wave0_all_done.wait(timeout=effective_lead_s)

                inflight_at_kill_start = sum(1 for fut, _ in submitted if not fut.done())
                ref_inflight_at_kill_start = bool(submitted and not submitted[0][0].done())

                def _run_kill() -> None:
                    kill_result["t_start"] = time.monotonic()
                    kill_issued_event.set()
                    try:
                        proc = run_subprocess(
                            g5a_cfg["kill_command"],
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=30,
                            check=False,
                        )
                        kill_result["executed"] = proc.returncode == 0
                    except Exception as exc:  # noqa: BLE001
                        kill_result["error"] = exc
                    finally:
                        kill_result["t_done"] = time.monotonic()
                        kill_done_event.set()

                kill_thread = threading.Thread(target=_run_kill, daemon=True)
                kill_thread.start()
                kill_issued_event.wait(timeout=1.0)

                # Keep fresh cold-nonce Engram look-ahead waves arriving while `kill_command` is in
                # flight so RemoteArena RDMA READs stay active across multi-second SSH kill latency.
                staggered_idx = 0
                while not kill_done_event.is_set():
                    if kill_done_event.wait(timeout=wave_interval_s):
                        break
                    if terminal_seen_event.is_set() or staggered_idx >= max_staggered_waves:
                        break
                    live_inflight = sum(1 for fut, _ in submitted if not fut.done())
                    if live_inflight >= G5A_MAX_CONCURRENT_INFLIGHT:
                        continue
                    staggered_idx += 1
                    wave_prompts = build_g3_prefill_prompts(
                        f"{arm.nonce_seed}-g5a-w{staggered_idx}",
                        target_tokens=burst_prompt_tokens,
                        count=G5A_STAGGERED_WAVE_PROMPTS,
                    )
                    for p_i, wpr in enumerate(wave_prompts):
                        if sum(1 for fut, _ in submitted if not fut.done()) >= G5A_MAX_CONCURRENT_INFLIGHT:
                            break
                        wspec = {
                            "id": f"g5a_w{staggered_idx}_cold_{p_i}",
                            "prompt": wpr["prompt"],
                            "prompt_sha256": wpr["prompt_sha256"],
                            "max_tokens": burst_max_tokens,
                            "is_reference": False,
                            "wave": staggered_idx,
                        }
                        submitted.append((pool.submit(_exec_g5a_request, wspec), wspec))
                    waves_submitted += 1

                kill_thread.join(timeout=35.0)
                if kill_result["error"] is not None:
                    raise kill_result["error"]
                kill_executed = bool(kill_result["executed"])
                t_kill_start = float(kill_result["t_start"])
                t_kill_done = float(kill_result["t_done"])
                inflight_at_kill_done = sum(1 for fut, _ in submitted if not fut.done())

                all_futs = [fut for fut, _ in submitted]
                deadline = t_kill_done + max(float(plan.request_timeout_s), 0.001)
                _done_futs, not_done_futs = concurrent.futures.wait(
                    all_futs,
                    timeout=max(0.0, deadline - time.monotonic()),
                )
                t_burst_done = time.monotonic()
                for fut, spec in submitted:
                    if fut in not_done_futs:
                        hung_requests += 1
                        fut.cancel()
                        continue
                    remaining = max(0.0, deadline - time.monotonic())
                    try:
                        outcome, payload, kill_effect_at_outcome = fut.result(timeout=remaining)
                    except (concurrent.futures.TimeoutError, TimeoutError, socket.timeout):
                        hung_requests += 1
                        continue
                    collected_outcomes.append((spec, outcome, payload, kill_effect_at_outcome))
            finally:
                pool.shutdown(wait=False, cancel_futures=True)

            health_code, health_detail = client.check_health(timeout=5.0)
            parsed_health = parse_g5a_health_response(health_code, health_detail)

            # Capture coordinator logs strictly BEFORE container stop/removal in finally!
            captured_logs = _capture_g5a_coordinator_logs(
                g5a_cfg,
                instance=plan.topology.instance,
                output_dir=Path(plan.output_dir),
                run_subprocess=run_subprocess,
            )
            parsed_a = parse_g5a_coordinator_logs(captured_logs["log_text"])

            kill_command_wall_ms = round(max(0.0, (t_kill_done - t_kill_start) * 1000.0), 3)
            post_kill_inflight_drain_ms = round(max(0.0, (t_burst_done - t_kill_done) * 1000.0), 3)
            burst_wall_ms = round(max(0.0, (t_burst_done - t_burst_start) * 1000.0), 3)

            # Strictly separate server-side #408 drain timing from outer SSH/kill/teardown wall-clock
            # and broad heuristic fault-line timestamp spans (`log_fault_span_ms` is informational only).
            if parsed_a["log_drain_ms"] is not None:
                measured_drain_ms: float | None = parsed_a["log_drain_ms"]
                drain_ms_source = "coordinator_log_metric"
            else:
                measured_drain_ms = None
                drain_ms_source = "missing"

            log_terminal = bool(parsed_a["terminal_health_recorded"])
            health_terminal = bool(parsed_health["terminal_health_recorded"])
            terminal_health_recorded = bool(log_terminal or health_terminal)
            if log_terminal and health_terminal:
                terminal_source = "both"
            elif log_terminal:
                terminal_source = "coordinator_logs"
            elif health_terminal:
                terminal_source = "health_503_reason"
            else:
                terminal_source = "none"

            # Finalize request classification in one unified path after post-kill coordinator health
            # and logs are known: a structured terminal error counts as `terminal_aborted` ONLY when
            # BOTH the per-request outcome occurred after confirmed kill effect AND post-kill telemetry
            # confirms `kill_executed` + process-terminal coordinator health.
            kill_effect_verified_post = bool(kill_executed and terminal_health_recorded)
            for spec, outcome, payload, kill_effect_at_outcome in collected_outcomes:
                if outcome == "ok":
                    completed_replies.append(
                        {
                            "id": spec["id"],
                            "prompt_sha256": spec["prompt_sha256"],
                            **payload,
                        }
                    )
                else:
                    exc = payload
                    bucket, detail = _classify_g5a_request_exception(
                        exc,
                        kill_effect_confirmed=bool(kill_effect_at_outcome and kill_effect_verified_post),
                    )
                    if bucket == "hung":
                        hung_requests += 1
                    elif bucket == "terminal_aborted":
                        terminal_aborted_requests.append(f"{spec['id']}: {detail}")
                        if spec.get("is_reference") and isinstance(exc, SseStreamError):
                            if exc.partial_content or exc.partial_reasoning:
                                ref_partial_abort = (exc.partial_content, exc.partial_reasoning)
                    else:
                        failed_requests.append(f"{spec['id']}: {detail}")

            inflight_exact_ok: bool | None = None
            inflight_exact_mode = "none_emitted"
            first_match = next((r for r in completed_replies if r["id"] == ref_prompts[0]["id"]), None)
            if first_match is not None:
                cmp_res = compare_greedy_outputs(
                    [{"id": ref_prompts[0]["id"], "prompt_sha256": ref_prompts[0]["prompt_sha256"], **baseline_reply}],
                    [first_match],
                )
                inflight_exact_ok = bool(cmp_res["text_exact"])
                inflight_exact_mode = "full_exact"
            elif ref_partial_abort is not None:
                part_content, part_reasoning = ref_partial_abort
                base_content = str(baseline_reply.get("content") or "")
                base_reasoning = str(baseline_reply.get("reasoning_content") or "")
                reasoning_ok = (
                    (part_reasoning == base_reasoning)
                    if (part_content and base_reasoning)
                    else base_reasoning.startswith(part_reasoning)
                )
                content_ok = base_content.startswith(part_content)
                inflight_exact_ok = bool(reasoning_ok and content_ok)
                inflight_exact_mode = "partial_prefix_exact"

            g5a_fault_mode = (
                str(g5a_cfg["fault_mode"]) if g5a_cfg.get("fault_mode") is not None else None
            )
            g5a_receipt = {
                "fault_mode": g5a_fault_mode,
                "target_spark_host": g5a_cfg["target_spark_host"],
                "coordinator_container": captured_logs["container"],
                "coordinator_logs_rc": captured_logs["returncode"],
                "coordinator_logs_bytes": captured_logs["bytes"],
                "coordinator_logs_captured": captured_logs["captured"],
                "coordinator_logs_path": captured_logs["path"],
                "coordinator_logs_tail": captured_logs["tail"],
                "coordinator_logs_error": captured_logs["error"],
                "kill_executed": kill_executed,
                "drain_ms": measured_drain_ms,
                "drain_ms_source": drain_ms_source,
                "log_drain_ms": parsed_a["log_drain_ms"],
                "log_fault_span_ms": parsed_a["log_fault_span_ms"],
                "informational_fault_span_ms": parsed_a["log_fault_span_ms"],
                "kill_command_wall_ms": kill_command_wall_ms,
                "post_kill_inflight_drain_ms": post_kill_inflight_drain_ms,
                "burst_wall_ms": burst_wall_ms,
                "burst_prompt_tokens": burst_prompt_tokens,
                "burst_max_tokens": burst_max_tokens,
                "waves_submitted": waves_submitted,
                "inflight_at_kill_start": inflight_at_kill_start,
                "inflight_at_kill_done": inflight_at_kill_done,
                "ref_inflight_at_kill_start": ref_inflight_at_kill_start,
                "hung_requests": hung_requests,
                "failed_requests": failed_requests,
                "terminal_aborted_requests": terminal_aborted_requests,
                "completed_requests": len(completed_replies),
                "total_requests": len(submitted),
                "local_failover_observed": parsed_a["local_failover_observed"],
                "terminal_health_recorded": terminal_health_recorded,
                "terminal_health_source": terminal_source,
                "health_post_kill_status": health_code,
                "health_post_kill_unhealthy": parsed_health["health_post_kill_unhealthy"],
                "health_post_kill_detail": health_detail,
                "health_post_kill_reason": parsed_health["health_reason"],
                "inflight_exact_ok": inflight_exact_ok,
                "inflight_exact_mode": inflight_exact_mode,
            }
        finally:
            t_td_start = time.monotonic()
            tracker.teardown_all()
            teardown_wall_ms = round(max(0.0, (time.monotonic() - t_td_start) * 1000.0), 3)
            if g5a_receipt is not None:
                g5a_receipt["teardown_wall_ms"] = teardown_wall_ms

        if g5a_receipt is not None:
            sub_results["g5a_mid_burst_kill"] = {
                "receipt": g5a_receipt,
                "evaluation": evaluate_g5a_mid_burst_kill(
                    g5a_receipt,
                    max_drain_ms=float(g5a_cfg["max_drain_ms"]),
                    fault_mode=str(g5a_cfg["fault_mode"]) if g5a_cfg.get("fault_mode") is not None else None,
                    max_post_kill_inflight_drain_ms=float(
                        g5a_cfg.get("max_post_kill_inflight_drain_ms", G5A_MAX_POST_KILL_INFLIGHT_DRAIN_MS)
                    ),
                ),
            }

    g5b_cfg = g5_cfg.get("g5b_real_memory_refusal")
    if isinstance(g5b_cfg, Mapping):
        arm = _arm_from_dict(g5b_cfg["arm"])
        occ_cfg = g5b_cfg["occupier"]
        post_probe_triggers = tuple(
            str(t) for t in (occ_cfg.get("post_probe_triggers") or G5B_POST_PROBE_LAUNCH_TRIGGERS) if str(t)
        )
        # Register unconditional remote occupier cleanup BEFORE launching anything!
        tracker.register_stop(f"g5b-occupier-cleanup:{occ_cfg['host']}", occ_cfg["cleanup_command"])
        launch_proc: Any = None
        launch_pgid: int | None = None
        launch_log_fh: Any = None
        launch_reader_thread: threading.Thread | None = None
        launch_reader_stop = threading.Event()
        occ_proc: Any = None
        occ_pgid: int | None = None
        occ_stderr_fh: Any = None
        occ_reader_thread: threading.Thread | None = None
        occ_reader_stop = threading.Event()
        occ_timed_out = False
        barrier_dir: Path | None = None
        barrier_ready_path: Path | None = None
        barrier_ack_path: Path | None = None
        barrier_acked = False
        barrier_engaged = False
        occ_out_dir = Path(plan.output_dir)
        occ_out_dir.mkdir(parents=True, exist_ok=True)
        occ_stderr_path = occ_out_dir / "g5b-occupier-stderr.log"
        launch_log_path = occ_out_dir / "g5b-launch.log"
        occ_info_lock = threading.Lock()
        occ_info: dict[str, Any] = {
            "host": occ_cfg["host"],
            "occupied_bytes": 0,
            "cleaned_up": False,
            "ready_timed_out": False,
            "launched_after_probe": False,
            "barrier_engaged": False,
            "barrier_acknowledged": False,
            "stderr_log": str(occ_stderr_path),
            "launch_log": str(launch_log_path),
        }
        mem_after_fallback: dict[str, Any] = {}
        bench_status: dict[str, Any] = {}
        mapped_placement: dict[str, Any] | None = None
        sibling_alive: dict[str, bool] = {}
        coord_logs = ""
        smoke_prompts = build_g2_prompts(arm.nonce_seed, 2)
        smoke_passed = 0

        def _write_barrier_ack(status: str) -> bool:
            nonlocal barrier_acked
            if barrier_acked or barrier_dir is None or barrier_ack_path is None or not barrier_dir.is_dir():
                return False
            tmp_ack = barrier_dir / f".ack.{os.getpid()}.{secrets.token_hex(4)}.tmp"
            try:
                fd = os.open(str(tmp_ack), os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(f"{status}\n")
                os.replace(tmp_ack, barrier_ack_path)
                barrier_acked = True
                return True
            except OSError:
                try:
                    tmp_ack.unlink(missing_ok=True)
                except OSError:
                    pass
                return False

        def _barrier_ready_exists() -> bool:
            return (
                barrier_ready_path is not None
                and barrier_ready_path.is_file()
                and not barrier_ready_path.is_symlink()
            )

        enforce_barrier = (
            bool(require_post_probe_barrier)
            if require_post_probe_barrier is not None
            else ((launch_popen_factory is not None) or (run_subprocess is subprocess.run))
        )

        try:
            # 1. Pre-clean prior deployment BEFORE run.sh probes idle Spark memory so
            #    spark-memory-probe.py observes healthy full RAM and initial admission selects Spark!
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

            # 2. Launch run.sh FIRST (zero occupier running yet) with an explicit post-probe
            #    acknowledgment barrier (`CUTEAFD_TEST_POST_PROBE_BARRIER_DIR`) so `run-family.sh`
            #    pauses strictly AFTER `spark-memory-probe.py` + `cuteafd plan` and strictly BEFORE
            #    starting any Spark worker or coordinator container until occupier Phase 1 completes.
            barrier_dir = Path(tempfile.mkdtemp(prefix="cuteafd-qual-g5b-barrier-"))
            os.chmod(barrier_dir, 0o700)
            barrier_ready_path = barrier_dir / "ready"
            barrier_ack_path = barrier_dir / "ack"
            merged_env = {**os.environ, **arm.launch_env, G5B_POST_PROBE_BARRIER_ENV: str(barrier_dir)}
            launch_timeout_s = (
                max(0.05, float(launch_timeout_override_s))
                if launch_timeout_override_s is not None
                else max(120.0, float(plan.ready_timeout_s))
            )
            launch_deadline = time.monotonic() + launch_timeout_s
            launch_log_fh = open(launch_log_path, "w", encoding="utf-8")
            launch_proc = _start_g5b_launch_proc(
                arm.launch_command,
                env=merged_env,
                timeout_s=launch_timeout_s,
                run_subprocess=run_subprocess,
                launch_popen_factory=launch_popen_factory,
            )
            launch_pgid = _dedicated_pgid(launch_proc)

            launch_cond = threading.Condition()
            launch_state: dict[str, Any] = {
                "trigger_line": None,
                "barrier_line": None,
                "worker_start_line": None,
                "eof": False,
                "lines": [],
            }

            def _drain_launch_stdout() -> None:
                stream = getattr(launch_proc, "stdout", None)
                try:
                    for raw_ln in _iter_stream_lines(stream, launch_reader_stop):
                        try:
                            launch_log_fh.write(raw_ln)
                            launch_log_fh.flush()
                        except Exception:
                            pass
                        stripped = raw_ln.strip()
                        with launch_cond:
                            launch_state["lines"].append(stripped)
                            if len(launch_state["lines"]) > 200:
                                del launch_state["lines"][:100]
                            notify = False
                            if (
                                launch_state["barrier_line"] is None
                                and G5B_POST_PROBE_BARRIER_MARKER in stripped
                            ):
                                launch_state["barrier_line"] = stripped
                                notify = True
                            if launch_state["worker_start_line"] is None and any(
                                mk in stripped for mk in G5B_WORKER_START_MARKERS
                            ):
                                launch_state["worker_start_line"] = stripped
                                notify = True
                            if launch_state["trigger_line"] is None and any(
                                mk in stripped for mk in post_probe_triggers
                            ):
                                launch_state["trigger_line"] = stripped
                                notify = True
                            if notify:
                                launch_cond.notify_all()
                finally:
                    with launch_cond:
                        launch_state["eof"] = True
                        launch_cond.notify_all()

            launch_reader_thread = threading.Thread(target=_drain_launch_stdout, daemon=True)
            launch_reader_thread.start()

            barrier_bypassed = False
            with launch_cond:
                while True:
                    if enforce_barrier:
                        if _barrier_ready_exists():
                            barrier_engaged = True
                            break
                        if launch_state["worker_start_line"] is not None:
                            if _barrier_ready_exists():
                                barrier_engaged = True
                            else:
                                barrier_bypassed = True
                            break
                        if launch_state["eof"]:
                            if _barrier_ready_exists():
                                barrier_engaged = True
                            break
                    else:
                        if launch_state["trigger_line"] is not None or launch_state["eof"]:
                            barrier_engaged = _barrier_ready_exists()
                            break
                    rem = launch_deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    launch_cond.wait(timeout=min(0.05, rem))
                trigger_line = launch_state["barrier_line"] or launch_state["trigger_line"]
                worker_start_line = launch_state["worker_start_line"]
                launch_eof = bool(launch_state["eof"])
                launch_tail = "\n".join(launch_state["lines"][-25:])[-1000:]

            if barrier_bypassed:
                _stop_process_group(launch_proc, pgid=launch_pgid, force_kill=True)
                launch_pgid = None
                raise RuntimeError(
                    f"arm {arm.arm_id} launcher bypassed post-probe barrier before starting workers "
                    f"(saw {worker_start_line!r} without {barrier_ready_path})"
                )

            ready_for_occupier = barrier_engaged if enforce_barrier else (trigger_line is not None)
            if not ready_for_occupier:
                if not launch_eof:
                    _stop_process_group(launch_proc, pgid=launch_pgid, force_kill=True)
                    launch_pgid = None
                    wait_desc = (
                        f"post-probe barrier ({G5B_POST_PROBE_BARRIER_ENV})"
                        if enforce_barrier
                        else f"post-probe trigger ({list(post_probe_triggers)})"
                    )
                    raise RuntimeError(
                        f"arm {arm.arm_id} launch timed out after {launch_timeout_s:.1f}s waiting for {wait_desc}"
                        + (f": {launch_tail}" if launch_tail else "")
                    )
                try:
                    launch_rc = _wait_launch_and_clean_pgid(
                        launch_proc,
                        pgid=launch_pgid,
                        timeout_s=10.0,
                        term_timeout_s=5.0,
                        kill_timeout_s=5.0,
                    )
                    launch_pgid = None
                except Exception:
                    _stop_process_group(launch_proc, pgid=launch_pgid, force_kill=True)
                    launch_pgid = None
                    launch_rc = -1
                if launch_rc != 0:
                    raise RuntimeError(
                        f"arm {arm.arm_id} launch failed before post-probe occupier barrier (rc={launch_rc})"
                        + (f": {launch_tail}" if launch_tail else "")
                    )
                with occ_info_lock:
                    occ_info["error"] = (
                        f"launcher exited 0 without engaging post-probe barrier ({G5B_POST_PROBE_BARRIER_ENV})"
                        if enforce_barrier
                        else f"launcher exited 0 without emitting a post-probe trigger line ({list(post_probe_triggers)})"
                    )
            else:
                with occ_info_lock:
                    occ_info["launched_after_probe"] = True
                    occ_info["barrier_engaged"] = barrier_engaged
                    occ_info["trigger_line"] = trigger_line or (
                        G5B_POST_PROBE_BARRIER_MARKER if barrier_engaged else None
                    )

                # 3. Spawn the real Spark memory occupier strictly AFTER spark-memory-probe.py
                #    completed while the launcher stays paused at the post-probe barrier.
                occ_stderr_fh = open(occ_stderr_path, "w", encoding="utf-8")
                occ_proc = popen_fn(
                    occ_cfg["launch_command"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=occ_stderr_fh,
                    text=True,
                    start_new_session=True,
                )
                occ_pgid = _dedicated_pgid(occ_proc)
                effective_ready_timeout = (
                    float(occupier_ready_timeout_s)
                    if occupier_ready_timeout_s is not None
                    else float(
                        occ_cfg.get(
                            "ready_timeout_s",
                            g5_occupier_ready_timeout_s(float(occ_cfg.get("occupy_gib", G5_DEFAULT_OCCUPY_GIB))),
                        )
                    )
                )
                ready_timeout_s = max(effective_ready_timeout, 0.001)

                # Single cancellable reader thread owns occ_proc.stdout in strict stream order so
                # Phase 1 readiness and Phase 2 top-up JSON updates never race or hold stream locks.
                occ_first_line_q: queue.Queue[tuple[str | None, dict[str, Any] | None]] = queue.Queue(maxsize=1)

                def _drain_occ_stdout() -> None:
                    first_sent = False
                    stream = getattr(occ_proc, "stdout", None)
                    try:
                        for upd_ln in _iter_stream_lines(stream, occ_reader_stop):
                            txt = (upd_ln or "").strip()
                            parsed_obj: dict[str, Any] | None = None
                            if txt:
                                try:
                                    loaded = json.loads(txt)
                                    if isinstance(loaded, Mapping):
                                        parsed_obj = dict(loaded)
                                except json.JSONDecodeError:
                                    parsed_obj = None
                            if not first_sent:
                                first_sent = True
                                with occ_info_lock:
                                    if parsed_obj is not None:
                                        occ_info.update(parsed_obj)
                                    elif txt:
                                        occ_info["raw_stdout"] = txt[:300]
                                occ_first_line_q.put((upd_ln, parsed_obj))
                                continue
                            if parsed_obj is not None:
                                with occ_info_lock:
                                    occ_info.update(parsed_obj)
                    except Exception:
                        pass
                    finally:
                        if not first_sent:
                            first_sent = True
                            occ_first_line_q.put((None, None))

                occ_reader_thread = threading.Thread(target=_drain_occ_stdout, daemon=True)
                occ_reader_thread.start()

                ready_line: str | None = None
                parsed_occ: dict[str, Any] | None = None
                try:
                    ready_line, parsed_occ = occ_first_line_q.get(timeout=ready_timeout_s)
                except queue.Empty:
                    occ_timed_out = True

                occ_occupied_bytes = (
                    parsed_occ.get("occupied_bytes") if isinstance(parsed_occ, Mapping) else None
                )
                occ_phase1_bytes = (
                    parsed_occ.get("phase1_occupied_bytes")
                    if isinstance(parsed_occ, Mapping) and "phase1_occupied_bytes" in parsed_occ
                    else occ_occupied_bytes
                )
                occ_positive_bytes = (
                    _is_nonneg_int(occ_occupied_bytes)
                    and int(occ_occupied_bytes) > 0
                    and _is_nonneg_int(occ_phase1_bytes)
                    and int(occ_phase1_bytes) > 0
                )

                if occ_timed_out:
                    with occ_info_lock:
                        occ_info["ready_timed_out"] = True
                        occ_info["error"] = f"occupier readiness timed out after {ready_timeout_s:.3f}s"
                    _write_barrier_ack("abort")
                    _stop_process_group(launch_proc, pgid=launch_pgid, term_timeout_s=5.0, kill_timeout_s=5.0)
                    launch_pgid = None
                elif isinstance(parsed_occ, Mapping) and (
                    parsed_occ.get("status") == "aborted"
                    or parsed_occ.get("phase") == "aborted_insufficient_starting_headroom"
                ):
                    with occ_info_lock:
                        occ_info["aborted"] = True
                        if not occ_info.get("error"):
                            occ_info["error"] = str(parsed_occ.get("phase") or "occupier aborted before pre-stage")
                    _write_barrier_ack("abort")
                    _stop_process_group(launch_proc, pgid=launch_pgid, term_timeout_s=5.0, kill_timeout_s=5.0)
                    launch_pgid = None
                elif (
                    ready_line is None
                    or not ready_line.strip()
                    or not isinstance(parsed_occ, Mapping)
                    or parsed_occ.get("status") != "occupied"
                    or not occ_positive_bytes
                ):
                    with occ_info_lock:
                        occ_info["aborted"] = True
                        if ready_line is None or not ready_line.strip():
                            occ_info["error"] = "occupier exited before emitting Phase 1 readiness JSON"
                        elif isinstance(parsed_occ, Mapping) and parsed_occ.get("status") == "occupied":
                            occ_info["error"] = (
                                "occupier reported status='occupied' without positive Phase 1 occupied_bytes "
                                f"(occupied_bytes={occ_occupied_bytes!r}, phase1_occupied_bytes={occ_phase1_bytes!r})"
                            )
                        else:
                            occ_info["error"] = (
                                f"occupier emitted unexpected readiness payload "
                                f"(status={parsed_occ.get('status') if isinstance(parsed_occ, Mapping) else None!r})"
                            )
                    _write_barrier_ack("abort")
                    _stop_process_group(launch_proc, pgid=launch_pgid, term_timeout_s=5.0, kill_timeout_s=5.0)
                    launch_pgid = None
                else:
                    # 4. Phase 1 pre-staging is now committed in physical Spark RAM (> 0 bytes):
                    #    acknowledge the launcher barrier so Spark workers and coordinator start under active pressure!
                    acked_ok = _write_barrier_ack("ok")
                    with occ_info_lock:
                        occ_info["barrier_acknowledged"] = bool(barrier_engaged and acked_ok)
                    if barrier_engaged and not acked_ok:
                        _stop_process_group(launch_proc, pgid=launch_pgid, force_kill=True)
                        launch_pgid = None
                        raise RuntimeError(f"arm {arm.arm_id} failed to write post-probe barrier ack ({barrier_ack_path})")

                    # 5. Wait for run.sh + coordinator /health readiness (while occupier holds memory pressure!).
                    #    Clean up any surviving launcher PGID descendants BEFORE reaping launch_proc so its
                    #    PGID is pinned by the kernel during cleanup and cleared immediately before health/smoke.
                    remaining_launch_s = max(0.05, launch_deadline - time.monotonic())
                    try:
                        launch_rc = _wait_launch_and_clean_pgid(
                            launch_proc,
                            pgid=launch_pgid,
                            timeout_s=remaining_launch_s,
                            term_timeout_s=5.0,
                            kill_timeout_s=5.0,
                        )
                        launch_pgid = None
                    except subprocess.TimeoutExpired as exc:
                        _stop_process_group(launch_proc, pgid=launch_pgid, force_kill=True)
                        launch_pgid = None
                        with launch_cond:
                            tail = "\n".join(launch_state["lines"][-25:])[-1000:]
                        raise RuntimeError(
                            f"arm {arm.arm_id} launch timed out after {launch_timeout_s:.1f}s"
                            + (f": {tail}" if tail else "")
                        ) from exc
                    if launch_reader_thread is not None:
                        launch_reader_thread.join(timeout=2.0)
                    if launch_rc != 0:
                        with launch_cond:
                            tail = "\n".join(launch_state["lines"][-25:])[-1000:]
                        raise RuntimeError(f"arm {arm.arm_id} launch failed (rc={launch_rc}): {tail}")

                    client.wait_ready(timeout_s=plan.ready_timeout_s)
                    served_model = client.get_model_id()
                    mem_after_fallback = client.get_memory_snapshot()
                    try:
                        bench_status = client.get_bench_status()
                    except Exception:
                        bench_status = {}
                    try:
                        cfg_report = client.run_bench_panels(["configuration"], baseline=False, timeout_s=120.0)
                        srv_cfg = ((cfg_report.get("server") or {}).get("configuration")) or {}
                        if isinstance(srv_cfg.get("mapped_placement"), Mapping):
                            mapped_placement = dict(srv_cfg["mapped_placement"])
                    except Exception:
                        pass

                    for sp in smoke_prompts:
                        rep = client.chat_completion_greedy(
                            model=served_model,
                            messages=[{"role": "user", "content": sp["prompt"]}],
                            max_tokens=min(32, plan.max_tokens),
                        )
                        if rep.get("content") or rep.get("reasoning_content"):
                            smoke_passed += 1

                    for host, cmd in (g5b_cfg.get("sibling_worker_liveness_commands") or {}).items():
                        proc = run_subprocess(
                            cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=15, check=False
                        )
                        sibling_alive[host] = proc.returncode == 0 and proc.stdout.strip().lower() == "true"

                    logs_proc = run_subprocess(
                        g5b_cfg["coordinator_logs_command"],
                        stdin=subprocess.DEVNULL,
                        capture_output=True,
                        text=True,
                        timeout=30,
                        check=False,
                    )
                    coord_logs = (logs_proc.stdout or "") + "\n" + (logs_proc.stderr or "")
        finally:
            # 1. Release any blocked post-probe barrier and cancel stream readers immediately.
            _write_barrier_ack("abort")
            launch_reader_stop.set()
            occ_reader_stop.set()

            # 2. Stop any still-unreaped launcher or occupier process groups (never signaling a reaped PGID).
            if launch_proc is not None and launch_pgid is not None:
                _stop_process_group(
                    launch_proc,
                    pgid=launch_pgid,
                    term_timeout_s=5.0,
                    kill_timeout_s=5.0,
                )
                launch_pgid = None
            elif launch_proc is not None:
                _stop_process_group(launch_proc, pgid=None, term_timeout_s=5.0, kill_timeout_s=5.0)
            if occ_proc is not None:
                _stop_process_group(
                    occ_proc,
                    pgid=occ_pgid,
                    term_timeout_s=5.0,
                    kill_timeout_s=5.0,
                    force_kill=occ_timed_out,
                )
                occ_pgid = None

            # 3. Run remote occupier cleanup + stop.sh UNCONDITIONALLY — never gated on closing streams!
            td_events = tracker.teardown_all()
            occ_td = [
                ev
                for ev in td_events
                if str(ev.get("label", "")).startswith("g5b-occupier-cleanup:")
            ]
            cleanup_ok = bool(occ_td) and all(ev.get("ok", False) for ev in occ_td)

            # 4. Bounded join of cancellable readers; only close streams/logs once their readers exited.
            if launch_reader_thread is not None:
                launch_reader_thread.join(timeout=2.0)
            if launch_proc is not None and getattr(launch_proc, "stdout", None) is not None:
                if launch_reader_thread is None or not launch_reader_thread.is_alive():
                    try:
                        launch_proc.stdout.close()
                    except Exception:
                        pass
            if launch_log_fh is not None:
                if launch_reader_thread is None or not launch_reader_thread.is_alive():
                    try:
                        launch_log_fh.close()
                    except Exception:
                        pass

            if occ_reader_thread is not None:
                occ_reader_thread.join(timeout=2.0)
            if occ_proc is not None and getattr(occ_proc, "stdout", None) is not None:
                if occ_reader_thread is None or not occ_reader_thread.is_alive():
                    try:
                        occ_proc.stdout.close()
                    except Exception:
                        pass
            if occ_stderr_fh is not None:
                try:
                    occ_stderr_fh.close()
                except Exception:
                    pass
            try:
                if occ_stderr_path.is_file():
                    err_text = occ_stderr_path.read_text(encoding="utf-8", errors="replace").strip()
                    if err_text:
                        with occ_info_lock:
                            occ_info["stderr_tail"] = err_text[-500:]
            except Exception:
                pass
            if barrier_dir is not None:
                shutil.rmtree(barrier_dir, ignore_errors=True)
            with occ_info_lock:
                occ_info["cleaned_up"] = cleanup_ok
                occ_snapshot = dict(occ_info)

        g5b_receipt = {
            "engram_placement_requested": arm.engram_placement,
            "wip_cargo_features": g5b_cfg["wip_cargo_features"],
            "launch_env": arm.launch_env,
            "occupier": occ_snapshot,
            "coordinator_logs": coord_logs,
            "memory_after_fallback": mem_after_fallback,
            "bench_status": bench_status,
            "mapped_placement": mapped_placement,
            "sibling_workers_alive": sibling_alive,
            "serving_smoke": {
                "ok": smoke_passed == len(smoke_prompts) and smoke_passed > 0,
                "prompts_passed": smoke_passed,
                "prompts_total": len(smoke_prompts),
            },
        }
        g5b_eval = verify_g5b_real_memory_refusal_receipt(
            g5b_receipt,
            expected_spark_ranks=plan.topology.spark_count,
            target_spark_host=g5b_cfg["target_spark_host"],
        )
        sub_results["g5b_real_memory_refusal"] = {
            "receipt": {k: v for k, v in g5b_receipt.items() if k != "coordinator_logs"},
            "evaluation": g5b_eval,
        }

    sub_verdicts = [sr["evaluation"]["verdict"] for sr in sub_results.values()]
    stage_verdict = "PASS" if (sub_verdicts and all(v == "PASS" for v in sub_verdicts)) else "FAIL"
    return {
        "stage": "g5-fault",
        "verdict": stage_verdict,
        "topology": plan.topology_summary,
        "subtests": sub_results,
    }


def run_g6_accounting_stage(
    plan: QualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G6 (`g6-accounting`): full GPU+host+Spark ledger check, leak check, and post-restart zero retention."""
    g6_cfg = plan.g6_accounting_plan
    active_arm = _arm_from_dict(g6_cfg["active_spark_arm"])
    post_arm = _arm_from_dict(g6_cfg["post_restart_local_arm"])

    active_mapped: dict[str, Any] | None = None
    post_mapped: dict[str, Any] | None = None

    try:
        _launch_arm(active_arm, tracker, client, ready_timeout_s=plan.ready_timeout_s, run_subprocess=run_subprocess)
        served_model = client.get_model_id()
        active_before = client.get_memory_snapshot()
        try:
            cfg_rep = client.run_bench_panels(["configuration"], baseline=False, timeout_s=120.0)
            srv_cfg = ((cfg_rep.get("server") or {}).get("configuration")) or {}
            if isinstance(srv_cfg.get("mapped_placement"), Mapping):
                active_mapped = dict(srv_cfg["mapped_placement"])
        except Exception:
            pass
        for pr in build_g2_prompts(active_arm.nonce_seed, 2):
            _ = client.chat_completion_greedy(
                model=served_model,
                messages=[{"role": "user", "content": pr["prompt"]}],
                max_tokens=min(32, plan.max_tokens),
            )
        active_after = client.get_memory_snapshot()
    finally:
        tracker.teardown_all()

    try:
        _launch_arm(post_arm, tracker, client, ready_timeout_s=plan.ready_timeout_s, run_subprocess=run_subprocess)
        post_snapshot = client.get_memory_snapshot()
        try:
            cfg_rep2 = client.run_bench_panels(["configuration"], baseline=False, timeout_s=120.0)
            srv_cfg2 = ((cfg_rep2.get("server") or {}).get("configuration")) or {}
            if isinstance(srv_cfg2.get("mapped_placement"), Mapping):
                post_mapped = dict(srv_cfg2["mapped_placement"])
        except Exception:
            pass
    finally:
        tracker.teardown_all()

    idle_report = verify_post_run_idle(plan.topology, session_id=plan.session_id, run_subprocess=run_subprocess)
    evaluation = evaluate_g6_accounting_cycle(
        active_before,
        active_after,
        post_snapshot,
        expected_spark_ranks=plan.topology.spark_count,
        expected_engram_bytes_per_rank=g6_cfg.get("expected_engram_bytes_per_rank"),
        census_tolerance_bytes=int(g6_cfg.get("census_tolerance_bytes", int(G6_DEFAULT_CENSUS_TOLERANCE_MIB * (1 << 20)))),
        leak_tolerance_bytes=plan.memory_leak_tolerance_bytes,
        active_mapped_placement=active_mapped,
        post_mapped_placement=post_mapped,
        post_run_idle=idle_report,
    )
    return {
        "stage": "g6-accounting",
        "verdict": evaluation["verdict"],
        "topology": plan.topology_summary,
        "evaluation": evaluation,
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

    if "g2-fidelity" in stages_data:
        g2f = stages_data["g2-fidelity"]
        lines.extend(["", f"## G2 — Exactness & Standard-Tier Fidelity (`{g2f['verdict']}`)"])
        if not _append_stage_error_lines(lines, g2f):
            lines.extend(
                [
                    "",
                    "| Pair | Topology | Encoding | Fill | Greedy Exact | KL Delta | `spec_lossless_set` | `cache_exact` | Memory OK | Thermal Confounded | Verdict |",
                    "|---:|---|---|---|---|---:|---|---|---|---|---|",
                ]
            )
            for comp in g2f.get("comparisons") or []:
                fe = comp["fidelity_evaluation"]
                topo_lbl = (comp.get("topology") or {}).get("label", "n/a")
                enc = (comp.get("topology") or {}).get("encoding", g2f.get("engram_encoding", "n/a"))
                ce_info = fe.get("cache_exact") or {}
                if ce_info.get("pass") and ce_info.get("status") == "info":
                    ce_cell = "PASS (info: exact restores)"
                elif ce_info.get("pass"):
                    ce_cell = "PASS"
                else:
                    ce_cell = "FAIL"
                lines.append(
                    f"| {comp['pair_index']} | `{topo_lbl}` | `{enc}` | `{comp['fill_mode']}` | "
                    f"{'PASS' if comp['greedy_exactness']['text_exact'] else 'FAIL'} | {_fmt(fe.get('kl_delta'))} | "
                    f"{'PASS' if (fe.get('spec_lossless_set') or {}).get('pass') else 'FAIL'} | "
                    f"{ce_cell} | "
                    f"{'PASS' if comp['memory_ok'] else 'FAIL'} | {'YES' if comp.get('thermal_confounded') else 'NO'} | `{comp['verdict']}` |"
                )
                if comp.get("confound_reasons"):
                    lines.append(
                        f"  - Pair {comp['pair_index']} notes: {', '.join(comp['confound_reasons'])}"
                    )

    if "g3-perf" in stages_data:
        g3p = stages_data["g3-perf"]
        lines.extend(["", f"## G3 — Matched Interleaved A/B & Statistical Discipline (`{g3p['verdict']}`)"])
        if not _append_stage_error_lines(lines, g3p):
            lines.extend(
                [
                    "",
                    "| Cell | Pairs | Order (AB/BA) | Mean Log Diff | Geom Mean Ratio | Paired Median Ratio | 95% CI Ratio | Settled | Verdict |",
                    "|---|---:|---|---:|---:|---:|---|---|---|",
                ]
            )
            for cell_name, cdata in (g3p.get("cells") or {}).items():
                if "statistics" in cdata:
                    st = cdata["statistics"]
                    oc = st.get("order_counts") or {}
                    ci_r = st.get("ci_95_ratio")
                    ci_str = f"[{ci_r[0]:.4f}x, {ci_r[1]:.4f}x]" if isinstance(ci_r, list) and len(ci_r) == 2 else "n/a"
                    lines.append(
                        f"| `{cell_name}` | {st.get('pair_count')} | {oc.get('AB', 0)}/{oc.get('BA', 0)} | "
                        f"{_fmt(st.get('mean_log_diff'))} | {_fmt(st.get('geom_mean_ratio'), 'x')} | "
                        f"{_fmt(st.get('paired_median_ratio'), 'x')} | `{ci_str}` | `{st.get('settled')}` | `{st.get('verdict')}` |"
                    )
                elif "analysis" in cdata:
                    an = cdata["analysis"]
                    lines.append(
                        f"| `{cell_name}` | {an.get('launches')} launches | A/A | n/a | n/a | n/a | "
                        f"95% upper pairs=`{an.get('recommended_pairs_95pct_upper')}` | `True` | `{cdata.get('verdict')}` |"
                    )

    if "g4-interference" in stages_data:
        g4i = stages_data["g4-interference"]
        lines.extend(["", f"## G4 — Interference & Telemetry (`{g4i['verdict']}`)"])
        if not _append_stage_error_lines(lines, g4i):
            ev = g4i.get("evaluation") or {}
            lines.extend(
                [
                    "",
                    f"- **Decode Engram RDMA READ Latency:** `{_fmt(ev.get('decode_read_latency_us_per_rank'), ' us/rank')}` "
                    f"(budget `<= {(ev.get('budgets') or {}).get('max_decode_read_us_per_rank')} us/rank`)",
                    f"- **Max Spark CPU Delta:** `{_fmt(ev.get('max_observed_spark_cpu_delta_pct'), '%')}` "
                    f"(budget `< {(ev.get('budgets') or {}).get('max_spark_cpu_delta_pct')}%`)",
                    f"- **MoE TPOT p99 Regression (spark vs local matched burst):** `{_fmt(ev.get('moe_tpot_p99_regression_pct'), '%')}` "
                    f"(spark=`{_fmt(ev.get('candidate_moe_tpot_p99_ms'), ' ms')}`, "
                    f"local=`{_fmt(ev.get('baseline_moe_tpot_p99_ms'), ' ms')}`, "
                    f"budget `<= {(ev.get('budgets') or {}).get('max_moe_tpot_p99_regression_pct')}%`)",
                    f"- **Burst Prompt/Output Parity:** `{ev.get('burst_prompt_parity_ok')}`",
                    f"- **Thermal Confounded:** `{ev.get('thermal_confounded')}`",
                ]
            )

    if "g5-fault" in stages_data:
        g5 = stages_data["g5-fault"]
        lines.extend(["", f"## G5 — Fault Injection & Real Memory-Occupancy Refusal (`{g5['verdict']}`)"])
        if not _append_stage_error_lines(lines, g5):
            subs = g5.get("subtests") or {}
            if "g5a_mid_burst_kill" in subs:
                ev_a = subs["g5a_mid_burst_kill"]["evaluation"]
                failed_a = ev_a.get("failed_requests")
                failed_cnt = len(failed_a) if isinstance(failed_a, list) else failed_a
                term_a = ev_a.get("terminal_aborted_requests")
                term_part = f", terminal_aborted=`{len(term_a)}`" if isinstance(term_a, list) else ""
                lines.append(
                    f"- **G5(a) Mid-Burst Spark Kill:** `{ev_a['verdict']}` "
                    f"(mode=`{ev_a.get('fault_mode') or 'unknown'}`, "
                    f"drain=`{_fmt(ev_a.get('drain_ms'), ' ms')}` [{ev_a.get('drain_ms_source') or 'unknown'}], "
                    f"inflight_drain=`{_fmt(ev_a.get('post_kill_inflight_drain_ms'), ' ms')}`, "
                    f"info_fault_span=`{_fmt(ev_a.get('informational_fault_span_ms'), ' ms')}`, "
                    f"kill_wall=`{_fmt(ev_a.get('kill_command_wall_ms'), ' ms')}`, "
                    f"teardown_wall=`{_fmt(ev_a.get('teardown_wall_ms'), ' ms')}`, "
                    f"logs_captured=`{ev_a.get('coordinator_logs_captured')}`, "
                    f"hung=`{ev_a.get('hung_requests')}`, failed=`{failed_cnt}`{term_part}, "
                    f"inflight_exact=`{ev_a.get('inflight_exact_ok')}`, "
                    f"local_failover=`{ev_a.get('local_failover_observed')}`, "
                    f"terminal_health=`{ev_a.get('terminal_health_recorded')}`, "
                    f"health_status=`{ev_a.get('health_post_kill_status')}`)"
                )
            if "g5b_real_memory_refusal" in subs:
                ev_b = subs["g5b_real_memory_refusal"]["evaluation"]
                tr = ev_b.get("transitions") or {}
                lines.append(
                    f"- **G5(b) Real Spark Memory Refusal (`ENGRAM_PLACEMENT=auto`):** `{ev_b['verdict']}` "
                    f"(zero_synthetic_hooks=`{ev_b.get('no_synthetic_refusal_hooks')}`)"
                )
                for tname, tval in tr.items():
                    lines.append(f"  - `{tname}`: `{'PASS' if tval.get('ok') else 'FAIL'}`")

    if "g6-accounting" in stages_data:
        g6 = stages_data["g6-accounting"]
        lines.extend(["", f"## G6 — Exact Memory Accounting & Leak Check (`{g6['verdict']}`)"])
        if not _append_stage_error_lines(lines, g6):
            ev6 = g6.get("evaluation") or {}
            lines.extend(
                [
                    "",
                    f"- **Active Spark `other_bytes`:** `{(ev6.get('active_after') or {}).get('other_bytes_total')}`",
                    f"- **Post-Shutdown/Fallback Zero Engram Retained:** `{(ev6.get('post_shutdown_or_fallback') or {}).get('ok')}`",
                    f"- **Active Request Leak Check:** `{(ev6.get('active_leak') or {}).get('ok')}`",
                    f"- **Post-Run Idle Clean:** `{(ev6.get('post_run_idle') or {}).get('clean')}`",
                ]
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
    popen_factory: Callable[..., Any] | None = None,
    launch_popen_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Runs all planned stages with unconditional teardown, writes artifacts, and seals SHA256SUMS."""
    output_dir = Path(plan.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    invalidate_prior_artifacts(output_dir)

    gpu_inv = query_gpu_inventory(run_subprocess=run_subprocess)
    detected_card_class = detect_rtx_card_class(
        plan.topology.coordinator_gpus,
        gpu_inventory=gpu_inv,
        gpu_memory_cap=plan.topology.gpu_memory_cap,
    )
    if detected_card_class != plan.topology_summary.get("rtx_card_class"):
        plan = replace(
            plan,
            topology_summary=build_topology_summary(
                plan.topology,
                encoding=plan.engram_encoding,
                rtx_card_class=detected_card_class,
            ),
        )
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

    managed_base_url = normalize_base_url(plan.topology.addr)
    resolved_console_secret = resolve_console_secret_file(
        console_secret_file,
        plan.topology.console_secret_file,
        base_url=plan.topology.base_url,
        managed_base_url=managed_base_url,
        base_url_overridden=plan.topology.base_url_overridden,
    )
    client = http_client or ServeHttpClient(
        plan.topology.base_url,
        api_key=api_key,
        memory_endpoint=plan.memory_endpoint,
        console_secret_file=resolved_console_secret,
        base_url_overridden=plan.topology.base_url_overridden,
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
                elif stage == "g2-fidelity":
                    res = run_g2_fidelity_stage(plan, client, tracker, run_subprocess=run_subprocess)
                elif stage == "g3-perf":
                    res = run_g3_perf_stage(plan, client, tracker, run_subprocess=run_subprocess)
                elif stage == "g4-interference":
                    res = run_g4_interference_stage(plan, client, tracker, run_subprocess=run_subprocess)
                elif stage == "g5-fault":
                    res = run_g5_fault_stage(
                        plan,
                        client,
                        tracker,
                        run_subprocess=run_subprocess,
                        popen_factory=popen_factory,
                        launch_popen_factory=launch_popen_factory,
                    )
                elif stage == "g6-accounting":
                    res = run_g6_accounting_stage(plan, client, tracker, run_subprocess=run_subprocess)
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
    elif any(v == "not settled" for v in verdicts):
        overall_verdict = "not settled"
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
        description="Real-model hardware qualification harness for RemoteArena (G2-G6)."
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
        help="Stages to run: 'all' (M2e G2-G4), 'g2-g6'/'engram-qual' (RFC #425 V4.1 G2-G6), 'full', or comma-separated subset",
    )
    parser.add_argument(
        "--engram-fill",
        default="sparknest",
        choices=VALID_ENGRAM_FILLS,
        help="Remote Engram load mode(s): sparknest (SparkNestPush), mount (SparkLocalMount), or both (default: sparknest)",
    )
    parser.add_argument(
        "--engram-encoding",
        default="fp8",
        choices=VALID_ENGRAM_ENCODINGS,
        help="Qualified Engram checkpoint encoding metadata: fp8 or strided-ple (default: fp8)",
    )
    parser.add_argument(
        "--wip-cargo-features",
        default=None,
        help="Optional CUTEAFD_WIP_CARGO_FEATURES forwarded to candidate runs (e.g. jemalloc)",
    )
    parser.add_argument(
        "--candidate-auto",
        action="store_true",
        help="Launch G2/G3/G4/G6 candidate arms with ENGRAM_PLACEMENT=auto instead of explicit spark",
    )
    parser.add_argument(
        "--g2-max-kl-delta",
        type=float,
        default=0.0,
        help="Maximum allowed |KL_spark - KL_local| in g2-fidelity Standard-tier comparison (default: 0.0)",
    )
    parser.add_argument(
        "--g3-perf-mode",
        default="all",
        help="G3 performance sub-mode(s): 'all' or comma-separated subset of ab-8k, aa-32k, ab-32k, decode (default: all)",
    )
    parser.add_argument(
        "--g3-8k-pairs",
        type=int,
        default=G3_DEFAULT_8K_PAIRS,
        help="Number of balanced seeded A/B pairs for 8K prefill in g3-perf (default: 21 per 2026-11-30 A/A)",
    )
    parser.add_argument(
        "--g3-32k-aa-launches",
        type=int,
        default=G3_DEFAULT_32K_AA_LAUNCHES,
        help="Number of cold 32K A/A launches for power sizing in g3-perf (default: 9)",
    )
    parser.add_argument(
        "--g3-32k-pairs",
        type=int,
        default=G3_DEFAULT_8K_PAIRS,
        help="Number of balanced seeded A/B pairs for 32K prefill in g3-perf (default: 21)",
    )
    parser.add_argument(
        "--g3-pair-order",
        default="abba",
        choices=VALID_G3_PAIR_ORDERS,
        help="Balanced pair order schedule for g3-perf: abba or alternating (default: abba)",
    )
    parser.add_argument(
        "--g3-decode-concurrencies",
        default=",".join(str(c) for c in G3_DEFAULT_DECODE_CONCURRENCIES),
        help="Comma-separated decode concurrency levels for g3-perf (default: 1,8,16)",
    )
    parser.add_argument(
        "--g3-stop-bar-ratio",
        type=float,
        default=G3_STOP_BAR_RATIO,
        help="Minimum spark / local stop bar ratio for g3-perf settled PASS (default: 0.95)",
    )
    parser.add_argument(
        "--g4-max-read-us-per-rank",
        type=float,
        default=G4_MAX_DECODE_READ_US_PER_RANK,
        help="Maximum decode Engram RDMA READ latency in us/rank for g4-interference (default: 50.0)",
    )
    parser.add_argument(
        "--g4-max-spark-cpu-delta-pct",
        type=float,
        default=G4_MAX_SPARK_CPU_DELTA_PCT,
        help="Strict upper bound (< X%%) for Spark worker CPU delta in g4-interference (default: 2.0)",
    )
    parser.add_argument(
        "--g4-max-tpot-p99-regression-pct",
        type=float,
        default=G4_MAX_MOE_TPOT_P99_REGRESSION_PCT,
        help="Maximum allowed MoE decode TPOT p99 regression %% in g4-interference (default: 5.0)",
    )
    parser.add_argument(
        "--g5-subtests",
        default="both",
        choices=VALID_G5_SUBTESTS,
        help="G5 fault subtests to run: kill (G5a), memory-refusal (G5b), or both (default: both)",
    )
    parser.add_argument(
        "--g5-target-spark",
        default=None,
        help="Target Spark host for G5(a) mid-burst kill and G5(b) real memory occupancy (default: last configured Spark)",
    )
    parser.add_argument(
        "--g5-max-drain-ms",
        type=float,
        default=G5_MAX_DRAIN_MS,
        help="Maximum allowed #408 drain duration in ms for G5(a) mid-burst kill (default: 500.0)",
    )
    parser.add_argument(
        "--g5-max-inflight-drain-ms",
        type=float,
        default=G5A_MAX_POST_KILL_INFLIGHT_DRAIN_MS,
        help="Maximum allowed post-kill in-flight request drain duration in ms for G5(a) (default: 15000.0)",
    )
    parser.add_argument(
        "--g5a-fault-mode",
        default="auto",
        choices=VALID_G5A_FAULT_MODE_ARGS,
        help=(
            "G5(a) fault topology semantics: 'auto' selects coupled_moe_terminal_drain on multi-Spark "
            "MoE+Engram topologies (or dedicated_engram_failover when RTX_EXPERT_LAYERS >= 40), "
            "or force coupled_moe_terminal_drain / dedicated_engram_failover explicitly (default: auto)"
        ),
    )
    parser.add_argument(
        "--g5-occupy-gib",
        type=float,
        default=G5_DEFAULT_OCCUPY_GIB,
        help="Target host RAM in GiB to occupy on --g5-target-spark during G5(b) real memory refusal (default: 80.0)",
    )
    parser.add_argument(
        "--g5-occupy-safety-floor-gib",
        type=float,
        default=G5_DEFAULT_OCCUPY_SAFETY_FLOOR_GIB,
        help="Minimum free host RAM floor in GiB preserved on target Spark during G5(b) occupancy (default: 16.0)",
    )
    parser.add_argument(
        "--g5-occupy-ttl-s",
        type=int,
        default=G5_DEFAULT_OCCUPY_TTL_S,
        help="Hard self-cleaning watchdog TTL in seconds for the G5(b) Spark memory occupier (default: 600)",
    )
    parser.add_argument(
        "--g6-census-tolerance-mib",
        type=float,
        default=G6_DEFAULT_CENSUS_TOLERANCE_MIB,
        help="Spark RemoteArena per-rank census tolerance in MiB for g6-accounting (default: 16.0)",
    )
    parser.add_argument(
        "--mount-hf-home",
        default=None,
        help="Optional non-SparkNest HF_HOME directory for --engram-fill mount|both (SparkLocalMount path)",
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
        help="Optional POOL_TOKENS cap for G3 to bound device KV capacity and guarantee host eviction (also caps MAX_CONTEXT_TOKENS to fit)",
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
    parser.add_argument(
        "--console-secret-file",
        default=None,
        help="Optional console secret file for /console/unlock (defaults to CONSOLE_SECRET_FILE or CuteAFD's persistent console secret)",
    )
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
            check_enclosing_lease(plan.required_locks, spark_hosts=plan.topology.spark_hosts)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    def _on_signal(signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt(f"received signal {signum}")

    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    try:
        api_key = read_api_key(args.api_key_file, plan.topology.api_key_file)
        console_secret_file = resolve_console_secret_file(
            args.console_secret_file,
            plan.topology.console_secret_file,
            base_url=plan.topology.base_url,
            managed_base_url=normalize_base_url(plan.topology.addr),
            base_url_overridden=plan.topology.base_url_overridden,
        )
        results = run_qualification(
            plan,
            api_key=api_key,
            console_secret_file=console_secret_file,
            repo_root=resolved_root,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
    return 0 if results["overall_verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
