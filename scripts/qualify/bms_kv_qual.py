#!/usr/bin/env python3
"""Shared BMS B5 (Design B 16-token Block-Mean Subtraction) G8-G11 Hardware Qualification Harness.

Qualifies live serving of Design B 16-token INT4 Block-Mean Subtraction (`i4m`, `i8:i4m`, `i4m:i8`;
RFC #402 R3 / #406) across all eligible GQA and MLA families using one unified, reproducible runner:

  - G8 (`g8-invariance`): Strict `spec == decode` bitwise invariance, batch-width invariance
    (`1/4/16/64` within legal `DECODE_ROWS <= 64`), and fail-closed refusal checks (rotated
    `i4mr`/`i8:i4mr`, `SWA_KV_CACHE=i4m`, `DRAFT_KV_CACHE=i4m`, native MTP + BMS on Qwen4/Qwen3.8
    per RFC C2, `DECODE_ROWS > 64`, and NoPE `i4m:i8`) matching exact verbatim refusal messages.
  - G9 (`g9-prefix-host`): Exact prefix-cache restore and host offload (`HOST_CACHE_BYTES > 0`)
    verifying byte-identical outputs (within-arm & vs chunk-1 reference), prefix-hit telemetry,
    zero store/restore errors, and idle page conservation.
  - G10 (`g10-fidelity-memory`): Generated-row `fidelity.rs` `verdict()` ONLY (refusing all-rows
    or context-row substitution), launch-matched golden `N=1` vs `N` boundary coverage at
    `64/65/128/8192` (opt-in exact reference probes packing sensitivity instead), and
    `/v1/memory` reconciliation (`other_bytes == 0` across all devices/stages + single-counted
    named BMS owners).
  - G11 (`g11-matched-ab`): Alternating AB/BA matched performance and VRAM headroom curve
    (baseline vs candidate BMS format) with explicit per-pair `CUTEAFD_BENCH_NONCE_SEED`, prompt
    hash & generated-text comparison (explicitly flagging not-like-for-like when text differs),
    guarded `safe_get_thermal()` window auditing (`CONFOUNDED` on unavailable/throttled windows),
    and explicit `bms / baseline` ratio direction.

Hardware leases are NEVER auto-acquired by this script; wrap real hardware runs inside:
    peerswarm resource exec --locks <canonical-locks> --max-run 3600 -- \\
        python3 scripts/qualify/bms_kv_qual.py \\
            --family qwen4_moe --config cuteafd.config --wip <slot> \\
            --nonce-seed <seed> --host-role formal-sm120 \\
            --stages all --output-dir <dir>

Use `--dry-run` to inspect the exact planned launch commands, env wiring, seed provenance,
host-role attestation, and stage plan without touching Docker, SSH, or GPUs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
import datetime
import hashlib
import http.client
import http.cookiejar
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import shlex
import signal
import socket
import threading
import unicodedata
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
VALID_STAGES: tuple[str, ...] = (
    "g8-invariance",
    "g9-prefix-host",
    "g10-fidelity-memory",
    "g11-matched-ab",
)
VALID_HOST_ROLES: tuple[str, ...] = (
    "correctness-indicative",
    "formal-sm121",
    "formal-sm120",
)
VALID_FIDELITY_TIERS: tuple[str, ...] = ("quick", "standard", "full")
VALID_SCORING_POLICIES: tuple[str, ...] = (
    "calibrated-generated",
    "minimax-generated-aggregate",
)
LEASE_COMMAND_EXCLUDED_DESTS: frozenset[str] = frozenset({"dry_run", "allow_unleased"})
LEASE_COMMAND_ALWAYS_EMIT_DESTS: frozenset[str] = frozenset(
    {
        "family",
        "config",
        "wip",
        "bms_format",
        "baseline_format",
        "host_role",
        "stages",
        "nonce_seed",
        "repeats",
        "output_dir",
    }
)

KV_BMS_SEAL_ROWS = 64
KV_BMS_BLOCK_ROWS = 16
THERMAL_COVERAGE_TOLERANCE_S = 0.005
KV_BMS_STAGING_OWNER = "kv bms open pages"
KV_BMS_LAUNCH_ROWS_OWNER = "kv bms launch rows"
KV_BMS_SEAL_LIST_OWNER = "kv bms seal list"
KV_BMS_STAGING_SLOTS_OWNER = "kv bms staging slots"
KV_BMS_MARK_SEGMENTS_OWNER = "kv bms mark segments"
RHT128_SIGN_TABLES_OWNER = "rht128-sign-tables"
KNOWN_BMS_OWNERS: tuple[str, ...] = (
    KV_BMS_STAGING_OWNER,
    KV_BMS_LAUNCH_ROWS_OWNER,
    KV_BMS_SEAL_LIST_OWNER,
    KV_BMS_STAGING_SLOTS_OWNER,
    KV_BMS_MARK_SEGMENTS_OWNER,
    RHT128_SIGN_TABLES_OWNER,
)

BYTE_SIZE_RE = re.compile(r"^[0-9]+(?:\.[0-9]{1,6})?(?:B|MB|GB|MiB|GiB)?$")
WIP_SLOT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
INSTANCE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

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
    "effective.config",
    "manifest.json",
    "results.json",
    "g8-invariance.json",
    "g9-prefix-host.json",
    "g10-fidelity-memory.json",
    "g11-matched-ab.json",
    "REPORT.md",
    "SHA256SUMS",
)

# Parser/CLI/unknown-key errors that MUST fail closed on refusal checks (never allow a vacuous
# PASS when a usage error or unknown configuration key fires before BMS validation).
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

# RFC #402 Q9: DeepSeek V4 / V4.1 use `KvRecords::Native` and are explicitly excluded from BMS B5 (#406).
EXCLUDED_FAMILIES: dict[str, str] = {
    "deepseek_v4": "excluded from BMS B5 (#406) per RFC #402 Q9 (KvRecords::Native)",
    "deepseek_v41": "excluded from BMS B5 (#406) per RFC #402 Q9 (KvRecords::Native)",
    "dsv4": "excluded from BMS B5 (#406) per RFC #402 Q9 (KvRecords::Native; alias of deepseek_v4)",
    "v4": "excluded from BMS B5 (#406) per RFC #402 Q9 (KvRecords::Native; alias of deepseek_v4)",
    "v41": "excluded from BMS B5 (#406) per RFC #402 Q9 (KvRecords::Native; alias of deepseek_v41)",
}


@dataclass(frozen=True)
class FamilyKvSpec:
    family: str
    canonical_family: str
    checkpoint_family: str
    attention_kind: str  # "gqa" or "mla"
    kv_key: str  # "GQA_KV_CACHE" or "MLA_KV_CACHE"
    golden_kv_flag: str  # "--gqa-kv-cache" or "--mla-kv-cache"
    default_baseline: str
    allowed_baselines: tuple[str, ...]
    default_bms: str
    supported_bms: tuple[str, ...]
    rotated_refusal_formats: tuple[str, ...]
    # Private `--allow-rotated-bms` opt-in candidate rotated formats (never unlocked publicly
    # until live G8-G11 + Standard-v2 verdict() + matched A/B promotion clears).
    candidate_rotated_bms: tuple[str, ...] = ()
    swa_key: str | None = None
    swa_default: str | None = None
    draft_key: str | None = None
    nope: bool = False
    native_mtp_refused_with_bms: bool = False
    default_g8_speculator: str = "auto"
    reuse_rule: str = "exact"  # "exact" or "paged(64)"
    golden_family: str | None = None
    rtx_only: bool = False
    supports_prefill_waves: bool = True
    # Extra accepted G8 `refuse_decode_rows_gt_64` messages (a family's own placement or engine
    # refusal of DECODE_ROWS=128 on a BMS slot).
    decode_rows_refusal_patterns: tuple[str, ...] = ()
    # The G8 `refuse_decode_rows_gt_64` probe keeps the family's default speculator instead of
    # forcing SPECULATOR=off. A family that serves DECODE_ROWS=128 needs the speculator's verify
    # demand for 128 rows to be legal; without it the plan refuses on boot demand before the
    # BMS check runs (#421 Hy4 / Hy4-flash).
    decode_rows_refusal_keeps_speculator: bool = False
    # G9: why this family publishes no `host_cache` stats in /v1/stats yet (cite the item). Only
    # when the stats are absent are the host_cache-derived checks recorded as not measured; every
    # other G9 check (exactness, prefix-hit tokens, prefix page/mark conservation, memory) stays.
    host_cache_stats_exempt: str | None = None
    # Optional family BMS serving constraints (enforced at plan time, wired into BMS arm launches,
    # and covered by G8 fail-closed checks; e.g. GLM-5.4 #1206/#1239/#1252: 1 RTX,
    # DECODE_GRAPHS=off, PREFILL_WAVES=1, and valid Spark worlds 2 or 4).
    bms_max_rtx_gpus: int | None = None
    bms_require_decode_graphs_off: bool = False
    bms_decode_graphs_refusal_patterns: tuple[str, ...] = ()
    bms_max_prefill_waves: int | None = None
    bms_prefill_waves_refusal_patterns: tuple[str, ...] = ()
    allowed_spark_counts: tuple[int, ...] = ()


# Data-driven family registry matching `scripts/lib/family-keys.sh` and `docs/options.md`.
# Never uses the unknown `KV_CACHE` key; always emits exact `GQA_KV_CACHE` or `MLA_KV_CACHE`.
FAMILY_REGISTRY: dict[str, FamilyKvSpec] = {
    # --- GQA families ---
    "qwen4": FamilyKvSpec(
        family="qwen4",
        canonical_family="qwen4",
        checkpoint_family="qwen4",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m"),
        rotated_refusal_formats=("i4mr", "i8:i4mr"),
        candidate_rotated_bms=("i4mr",),
        native_mtp_refused_with_bms=True,
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="qwen4",
    ),
    "qwen4_moe": FamilyKvSpec(
        family="qwen4_moe",
        canonical_family="qwen4_moe",
        checkpoint_family="qwen4_moe",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m", "i4mr"),
        rotated_refusal_formats=("i8:i4mr",),
        draft_key="DRAFT_KV_CACHE",
        native_mtp_refused_with_bms=True,
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="qwen4",
    ),
    "qwen3_5": FamilyKvSpec(
        family="qwen3_5",
        canonical_family="qwen3_5",
        checkpoint_family="qwen3_5",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m", "i4mr"),
        rotated_refusal_formats=("i8:i4mr",),
        draft_key="DRAFT_KV_CACHE",
        native_mtp_refused_with_bms=True,
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="qwen35",
        rtx_only=True,
        supports_prefill_waves=False,
    ),
    "qwen3_8": FamilyKvSpec(
        family="qwen3_8",
        canonical_family="qwen3_5",
        checkpoint_family="qwen3_5",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m", "i4mr"),
        rotated_refusal_formats=("i8:i4mr",),
        draft_key="DRAFT_KV_CACHE",
        native_mtp_refused_with_bms=True,
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="qwen35",
        rtx_only=True,
        supports_prefill_waves=False,
    ),
    "lfm3": FamilyKvSpec(
        family="lfm3",
        canonical_family="lfm3",
        checkpoint_family="lfm3",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i4", "i4"),
        default_bms="i8:i4m",
        supported_bms=("i8:i4m", "i4m"),
        rotated_refusal_formats=("i8:i4mr", "i4mr"),
        candidate_rotated_bms=("i4mr",),
        swa_key="SWA_KV_CACHE",
        swa_default="fp8",
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="lfm3",
        rtx_only=True,
    ),
    "muse_spark": FamilyKvSpec(
        family="muse_spark",
        canonical_family="muse_spark",
        checkpoint_family="muse_spark",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m"),
        rotated_refusal_formats=("i4mr", "i8:i4mr"),
        swa_key="SWA_KV_CACHE",
        swa_default="i8",
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="dflash2",
        reuse_rule="exact",
        golden_family="muse",
    ),
    "inkling2": FamilyKvSpec(
        family="inkling2",
        canonical_family="inkling2",
        checkpoint_family="inkling2",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m"),
        rotated_refusal_formats=("i4mr", "i8:i4mr"),
        swa_key="SWA_KV_CACHE",
        swa_default="i8",
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="auto",
        reuse_rule="exact",
        golden_family="inkling2",
    ),
    "inkling2_mini": FamilyKvSpec(
        family="inkling2_mini",
        canonical_family="inkling2_mini",
        checkpoint_family="inkling2_mini",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m"),
        rotated_refusal_formats=("i4mr", "i8:i4mr"),
        swa_key="SWA_KV_CACHE",
        swa_default="i8",
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="dspark",
        reuse_rule="exact",
        golden_family="inkling2_mini",
    ),
    "mimo_v2": FamilyKvSpec(
        family="mimo_v2",
        canonical_family="mimo_v2",
        checkpoint_family="mimo_v2",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m", "i8:i4mr"),
        rotated_refusal_formats=("i4mr",),
        swa_key="SWA_KV_CACHE",
        swa_default="i8",
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="dflash2",
        reuse_rule="exact",
        golden_family="mimo",
    ),
    "minimax_m3": FamilyKvSpec(
        family="minimax_m3",
        canonical_family="minimax_m3",
        checkpoint_family="minimax_m3",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m", "i4mr"),
        rotated_refusal_formats=("i8:i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="auto",
        reuse_rule="paged(64)",
        golden_family="minimax",
    ),
    "ergo": FamilyKvSpec(
        family="ergo",
        canonical_family="ergo",
        checkpoint_family="ergo",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m"),
        rotated_refusal_formats=("i4mr", "i8:i4mr"),
        swa_key="SWA_KV_CACHE",
        swa_default="i8",
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="ergo",
    ),
    "step5": FamilyKvSpec(
        family="step5",
        canonical_family="step5",
        checkpoint_family="step5",
        attention_kind="gqa",
        kv_key="GQA_KV_CACHE",
        golden_kv_flag="--gqa-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i4", "i4"),
        default_bms="i4m",
        supported_bms=("i4m", "i8:i4m"),
        rotated_refusal_formats=("i4mr", "i8:i4mr"),
        swa_key="SWA_KV_CACHE",
        swa_default="fp8",
        default_g8_speculator="off",
        reuse_rule="exact",
        golden_family="step5",
    ),
    # --- MLA families ---
    "glm5": FamilyKvSpec(
        family="glm5",
        canonical_family="glm5",
        checkpoint_family="glm5",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="dflash2",
        reuse_rule="paged(64)",
        golden_family="glm",
        decode_rows_refusal_patterns=(
            # #419 GLM 5.3 step 1 (#8797): a BMS slot exports no 128-row step programs
            # (bms_omits_base), so placement refuses before the engine's BMS check.
            "GLM step needs program glm_producer_m128",
        ),
    ),
    "mistral_large4": FamilyKvSpec(
        family="mistral_large4",
        canonical_family="glm5",
        checkpoint_family="mistral_large4",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="dspark",
        reuse_rule="paged(64)",
        golden_family="glm",
        decode_rows_refusal_patterns=(
            # The same placement-first refusal on Mistral Large 4's BMS slot (#419 CPU dry-run).
            "Mistral Large 4 K6 requires ml4_rank_pack_m128",
        ),
    ),
    "glm5_flash": FamilyKvSpec(
        family="glm5_flash",
        canonical_family="glm5_flash",
        checkpoint_family="glm5_flash",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i4"),
        default_bms="i4m",
        supported_bms=("i4m",),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        nope=True,
        default_g8_speculator="dflash2",
        reuse_rule="exact",
        golden_family="glmf",
        decode_rows_refusal_patterns=(
            # Placement refuses first on a BMS slot: no 128-row BMS step programs exist.
            "GLM Flash program manifest lacks the requested step scratch geometry",
            # glm5_flash/mod.rs bms_flash_gap, should placement pass.
            "its BMS engine decodes at most 64 rows a step",
        ),
        host_cache_stats_exempt="GLM Flash publishes no host_cache stats yet: item #494",
    ),
    "glm54": FamilyKvSpec(
        family="glm54",
        canonical_family="glm54",
        checkpoint_family="glm54",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="dflash2",
        reuse_rule="exact",
        golden_family="glm54",
        decode_rows_refusal_patterns=(
            # GLM-5.4 INT8 routed experts stop at 64 decode rows (routed.rs check_request) before
            # StepPrograms / bms::check, so placement refuses with this message first.
            "DECODE_ROWS is 128, and the INT8 decode kernels of GLM-5.4's experts stop at 64",
            # StepPrograms::resolve_with (programs.rs) and bms::check (bms.rs) BMS row limits.
            "{bms_format} pages take at most 64 decode rows, not 128",
            "GLM-5.4 decodes up to 64 rows a step with {bms_format} KV, not 128",
        ),
        bms_max_rtx_gpus=1,
        bms_require_decode_graphs_off=True,
        bms_decode_graphs_refusal_patterns=(
            "GLM-5.4 decodes without graphs with {bms_format} KV: DECODE_GRAPHS=off",
        ),
        bms_max_prefill_waves=1,
        bms_prefill_waves_refusal_patterns=(
            "GLM-5.4 prefills one unit at a time with {bms_format} KV, not {waves}",
            "GLM-5.4 prefills one unit at a time with {bms_format} KV: PREFILL_WAVES=1, not {waves}",
        ),
        allowed_spark_counts=(2, 4),
    ),
    "kimi_k3": FamilyKvSpec(
        family="kimi_k3",
        canonical_family="kimi_k3",
        checkpoint_family="kimi_k3",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="auto",
        reuse_rule="exact",
        golden_family="kimi",
    ),
    "kimi_k31": FamilyKvSpec(
        family="kimi_k31",
        canonical_family="kimi_k3",
        checkpoint_family="kimi_k31",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="auto",
        reuse_rule="exact",
        golden_family="kimi",
    ),
    "hy4": FamilyKvSpec(
        family="hy4",
        canonical_family="hy4",
        checkpoint_family="hy4",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="fp8",
        allowed_baselines=("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        default_g8_speculator="auto",
        reuse_rule="exact",
        golden_family="hy4",
        decode_rows_refusal_keeps_speculator=True,
    ),
    "hy4_flash": FamilyKvSpec(
        family="hy4_flash",
        canonical_family="hy4_flash",
        checkpoint_family="hy4_flash",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        swa_key="SWA_KV_CACHE",
        swa_default="i8",
        default_g8_speculator="auto",
        reuse_rule="exact",
        golden_family="hy4f",
        decode_rows_refusal_keeps_speculator=True,
    ),
    "ernie55_flash": FamilyKvSpec(
        family="ernie55_flash",
        canonical_family="ernie55_flash",
        checkpoint_family="ernie55_flash",
        attention_kind="mla",
        kv_key="MLA_KV_CACHE",
        golden_kv_flag="--mla-kv-cache",
        default_baseline="i8",
        allowed_baselines=("i8", "bf16", "fp8", "i8:i8", "i4", "i4:i8"),
        default_bms="i4m",
        supported_bms=("i4m", "i4m:i8"),
        rotated_refusal_formats=("i4mr",),
        draft_key="DRAFT_KV_CACHE",
        default_g8_speculator="auto",
        reuse_rule="exact",
        golden_family=None,
    ),
}

# Deterministic greedy prompt templates (explicit nonces derived strictly from pair seed).
GREEDY_PROMPT_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "bms_seal_boundary",
        "Write a concise Python function `seal_pages(tokens, page_rows=64)` that groups a sequence "
        "into complete 64-token pages and returns `(sealed_pages, open_tail_len)`. Explain in 2 sentences.",
    ),
    (
        "kv_quant_math",
        "Compute the exact sum of cubes 1^3 + 2^3 + ... + 12^3 step by step and state the final integer.",
    ),
    (
        "ring_buffer_mod",
        "A circular KV buffer has 64 slots, head=61, tail=5. How many slots are occupied and how many "
        "remain free before wraparound? Show the modular arithmetic.",
    ),
    (
        "sql_ranking",
        "Write a standard SQL query that returns the top 3 models by throughput from table "
        "`benchmarks(model, stage, tok_s)`, breaking ties alphabetically by `model`.",
    ),
    (
        "json_contract",
        "Output a valid compact JSON object with keys `codec`, `block_rows`, and `seal_rows` set to "
        "`sealkv_i4`, `16`, and `64`.",
    ),
    (
        "prefix_frontier",
        "Explain in three numbered bullet points why a page-aligned write frontier prevents silent "
        "corruption when prefix snapshots fork an open KV page.",
    ),
)

G9_DOC_PARAGRAPHS: tuple[str, ...] = (
    "Section {idx}.1 Block-Mean Sealing: Every 64-token KV page remains open with all-zero mean "
    "headers until 64 committed tokens fill it, then seals once with four 16-token sealkv_i4 headers.",
    "Section {idx}.2 Open-Page Marks: Exact-reuse families snapshot open-page BF16 staging rows "
    "inside fixed-width positional marks so mid-page restores continue bit-identically.",
    "Section {idx}.3 Host Offload Round-Trip: Spilled pages include their trailing header records "
    "in full page_stride_bytes, guaranteeing zero silent format drift across device-host-device copies.",
    "Section {idx}.4 Conservation Accounting: At idle, retained plus free pages equal total pool "
    "pages, store/restore failure counters stay zero, and unnamed other_bytes stays strictly zero.",
)


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HostRoleProvenance:
    host_role: str
    formal_perf_eligible: bool
    indicative_only: bool
    exclusive_attested: bool
    arch_target: str
    claim_policy: str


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


@dataclass(frozen=True)
class ArmSpec:
    stage: str
    pair_index: int
    arm_id: str
    role: str  # "baseline", "candidate", "decode_ref", "spec_cand", "chunk1_ref"
    label: str
    kv_key: str
    kv_format: str
    is_bms: bool
    speculator: str | None
    decode_rows: int | None
    host_cache_bytes: str | None
    nonce_seed: str
    config_path: str
    launch_command: list[str]
    stop_command: list[str]
    launch_env: dict[str, str]
    expected_bms_owners: list[str] = field(default_factory=list)
    forbidden_bms_owners: list[str] = field(default_factory=list)
    fallback_cleanup_commands: list[list[str]] = field(default_factory=list)
    # A G10 `--golden-control-format` arm: its verdict and errors are reported, never gated; its
    # cleanup gates like every arm's, and the run stops if its server outlives its stop.
    golden_control: bool = False


@dataclass(frozen=True)
class FailClosedCheckSpec:
    case_id: str
    description: str
    command: list[str]
    env: dict[str, str]
    expected_error_patterns: list[str]
    live_launch: bool = False


@dataclass(frozen=True)
class GoldenBoundarySpec:
    prompt_len: int
    bms_format: str
    command: list[str] | None
    mode: str  # "command" or "http-n1-vs-batch"
    batch_n: int = 4
    # A `--golden-control-format` check: reported beside the BMS checks, never gated.
    control: bool = False


@dataclass(frozen=True)
class BmsQualPlan:
    schema_version: int
    session_id: str
    git_sha: str
    git_dirty: bool
    family: str
    family_spec: FamilyKvSpec
    baseline_format: str
    bms_formats: list[str]
    wip_slot: str
    stages: list[str]
    host_role_provenance: HostRoleProvenance
    repeats: int
    interleave: bool
    nonce_seed: str
    pair_seeds: dict[str, list[str]]
    batch_widths: list[int]
    golden_prompt_lens: list[int]
    fidelity_tier: str
    topology: ClusterTopology
    required_locks: list[str]
    lease_command: list[str]
    output_dir: str
    memory_endpoint: str
    g8_arms: list[ArmSpec]
    g8_refusal_checks: list[FailClosedCheckSpec]
    g9_arms: list[ArmSpec]
    g10_arms: list[ArmSpec]
    g10_golden_checks: list[GoldenBoundarySpec]
    g11_arms: list[ArmSpec]
    effective_config_path: str = ""
    effective_config_text: str | None = None
    inferred_locks: list[str] = field(default_factory=list)
    golden_batch_n: int = 4
    max_tokens: int = 64
    g8_prompt_count: int = 3
    mini_g8_role_receipt: str | None = None
    mini_g9_role_receipt: str | None = None
    g9_prefix_chars: int = 12000
    g9_eviction_fillers: int = 4
    g9_filler_chars: int = 65536
    g9_pool_tokens: int | None = None
    g9_prefix_entries: int | None = None
    g9_use_chunk1_ref: bool = True
    g11_prompt_count: int = 4
    cuteafd_bin: str | None = None
    g10_dump_root: str = ""
    fidelity_baseline_json: str | None = None
    fidelity_candidate_json_map: dict[str, str] = field(default_factory=dict)
    strict_like_for_like: bool = False
    ready_timeout_s: float = 900.0
    request_timeout_s: float = 300.0
    max_throttle_fraction: float = 0.10
    strict_zero_power_cap: bool = False
    max_host_load_ratio: float = 0.0
    memory_leak_tolerance_bytes: int = 0
    # `matched`: default N=1 golden reference uses the batch arm's own settings, so only
    # the request count differs. `exact`: opt-in packing-sensitivity probe with a separate cold
    # launch. `command`: an external golden command replaces the HTTP reference.
    golden_reference: str = "matched"
    golden_control_format: str | None = None
    allow_rotated_bms: bool = False
    boundary_reasoning_effort: str | None = None


GOLDEN_REFERENCE_MODES: tuple[str, ...] = ("exact", "matched")


# ---------------------------------------------------------------------------
# Family registry, host-role provenance, config & validation helpers
# ---------------------------------------------------------------------------


def resolve_family_spec(family: str) -> FamilyKvSpec:
    """Resolves an eligible BMS B5 family or fails closed on excluded/unknown families (RFC Q9)."""
    key = family.strip().lower()
    if not key:
        raise ValueError("--family cannot be empty")
    if key in EXCLUDED_FAMILIES:
        raise ValueError(f"family {key!r} is refused: {EXCLUDED_FAMILIES[key]}")
    spec = FAMILY_REGISTRY.get(key)
    if spec is None:
        supported = ", ".join(sorted(FAMILY_REGISTRY))
        raise ValueError(f"unknown BMS B5 family {family!r}; eligible families: {supported}")
    return spec


def resolve_host_role_provenance(host_role: str, *, exclusive: bool = False) -> HostRoleProvenance:
    """Builds RFC #402 Q7 host-role provenance and enforces `--exclusive` on `formal-sm121`."""
    role = host_role.strip()
    if role not in VALID_HOST_ROLES:
        raise ValueError(f"--host-role must be one of {list(VALID_HOST_ROLES)}, got {host_role!r}")
    if role == "formal-sm121":
        if not exclusive:
            raise ValueError(
                "--host-role formal-sm121 requires explicit --exclusive attestation per RFC #402 Q7 "
                "(shared SM121 runs are not formal perf evidence)"
            )
        return HostRoleProvenance(
            host_role=role,
            formal_perf_eligible=True,
            indicative_only=False,
            exclusive_attested=True,
            arch_target="sm121",
            claim_policy="formal SM121 timing (RFC #402 Q7, --exclusive attested)",
        )
    if role == "formal-sm120":
        return HostRoleProvenance(
            host_role=role,
            formal_perf_eligible=True,
            indicative_only=False,
            exclusive_attested=bool(exclusive),
            arch_target="sm120",
            claim_policy="formal SM120 matched A/B timing (RFC #402 Q7)",
        )
    return HostRoleProvenance(
        host_role=role,
        formal_perf_eligible=False,
        indicative_only=True,
        exclusive_attested=bool(exclusive),
        arch_target="indicative",
        claim_policy="correctness & indicative timings ONLY (RFC #402 Q7; never cite as formal A/B perf claims)",
    )


def expected_bms_owners_for_format(kv_format: str, *, is_bms: bool) -> tuple[list[str], list[str]]:
    """Returns `(required_owners, forbidden_owners)` for `/v1/memory` auditing of `kv_format`."""
    if not is_bms:
        return [], [RHT128_SIGN_TABLES_OWNER]
    if kv_format in ("i4mr", "i8:i4mr"):
        return [KV_BMS_STAGING_OWNER, RHT128_SIGN_TABLES_OWNER], []
    return [KV_BMS_STAGING_OWNER], [RHT128_SIGN_TABLES_OWNER]


def parse_bms_formats(
    raw_formats: str | None,
    spec: FamilyKvSpec,
    *,
    allow_rotated_bms: bool = False,
) -> list[str]:
    """Parses and validates one or more candidate BMS formats against the family's KV contract."""
    if raw_formats is None or not raw_formats.strip():
        return [spec.default_bms]
    parts = [tok.strip() for tok in raw_formats.split(",") if tok.strip()]
    if not parts:
        raise ValueError("--bms-format cannot be empty")
    if len(set(parts)) != len(parts):
        raise ValueError(f"duplicate BMS format(s) in --bms-format: {parts}")
    allowed = list(spec.supported_bms)
    if allow_rotated_bms:
        for cand_fmt in spec.candidate_rotated_bms:
            if cand_fmt not in allowed:
                allowed.append(cand_fmt)
    for fmt in parts:
        if fmt not in allowed:
            raise ValueError(
                f"BMS format {fmt!r} is unsupported for {spec.family} ({spec.kv_key}); "
                f"supported BMS formats: {allowed}"
            )
    return parts


def resolve_baseline_format(raw_baseline: str | None, spec: FamilyKvSpec) -> str:
    """Resolves and validates the non-BMS baseline KV format for a family."""
    if raw_baseline is None or not raw_baseline.strip():
        return spec.default_baseline
    val = raw_baseline.strip()
    if val not in spec.allowed_baselines:
        raise ValueError(
            f"baseline format {val!r} is unsupported for {spec.family} ({spec.kv_key}); "
            f"allowed baselines: {list(spec.allowed_baselines)}"
        )
    return val


def resolve_golden_control_format(
    raw: str | None, spec: FamilyKvSpec, *, bms_formats: Sequence[str]
) -> str | None:
    """`--golden-control-format`: a non-BMS record of the family (one of its baselines) whose
    golden N=1 vs N check runs as an ungated control beside the BMS formats'."""
    if raw is None or not raw.strip():
        return None
    val = raw.strip()
    if val in bms_formats or val in spec.supported_bms:
        raise ValueError(f"--golden-control-format {val!r} is a BMS format; the control is a non-BMS record")
    if val not in spec.allowed_baselines:
        raise ValueError(
            f"--golden-control-format {val!r} is unsupported for {spec.family} ({spec.kv_key}); "
            f"allowed: {list(spec.allowed_baselines)}"
        )
    return val


def parse_batch_widths(raw: str) -> list[int]:
    """Parses G8 decode batch widths (e.g. '1,4,16,64'), requiring width 1 and max <= 64."""
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not parts:
        raise ValueError("--batch-widths cannot be empty")
    widths: list[int] = []
    for tok in parts:
        if not tok.isdigit():
            raise ValueError(f"invalid integer width {tok!r} in --batch-widths={raw!r}")
        w = int(tok)
        if w < 1 or w > KV_BMS_SEAL_ROWS:
            raise ValueError(f"G8 batch width must be in 1..={KV_BMS_SEAL_ROWS} (RFC C5), got {w}")
        if w in widths:
            raise ValueError(f"duplicate width {w} in --batch-widths={raw!r}")
        widths.append(w)
    if 1 not in widths:
        raise ValueError(f"--batch-widths must include 1 as single-row decode reference, got {widths}")
    return widths


def parse_golden_prompt_lens(raw: str) -> list[int]:
    """Parses G10 golden N=1 vs N boundary prompt lengths (default 64,65,128,8192)."""
    parts = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not parts:
        raise ValueError("--golden-prompt-lens cannot be empty")
    lens: list[int] = []
    for tok in parts:
        if not tok.isdigit() or int(tok) < 1:
            raise ValueError(f"invalid positive prompt length {tok!r} in --golden-prompt-lens={raw!r}")
        n = int(tok)
        if n in lens:
            raise ValueError(f"duplicate prompt length {n} in --golden-prompt-lens={raw!r}")
        lens.append(n)
    return lens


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


def parse_coordinator_gpus(
    coord_gpus_raw: str,
    rtx_gpus_raw: str,
    coordinator_split_raw: str = "",
) -> list[int]:
    """Resolves coordinator CUDA device ordinals from COORDINATOR_GPUS / RTX_GPUS / COORDINATOR_SPLIT."""
    cleaned = coord_gpus_raw.strip()
    if cleaned:
        out: list[int] = []
        for tok in cleaned.split(","):
            tok = tok.strip()
            if not tok.isdigit():
                raise ValueError(f"invalid GPU ordinal {tok!r} in COORDINATOR_GPUS={coord_gpus_raw!r}")
            idx = int(tok)
            if idx not in out:
                out.append(idx)
        return out
    rtx = rtx_gpus_raw.strip()
    pr = _load_peerswarm_resource_module()
    leased_gpus = pr.leased_gpu_devices() if pr is not None and hasattr(pr, "leased_gpu_devices") else None
    if rtx.isdigit() and int(rtx) > 0:
        n = int(rtx)
        if leased_gpus and len(leased_gpus) >= n and not set(range(n)).issubset(set(leased_gpus)):
            return list(leased_gpus[:n])
        return list(range(n))
    split = coordinator_split_raw.strip().lower()
    if split in ("heads", "context", "tp2"):
        return [0, 1]
    if leased_gpus and 0 not in leased_gpus:
        return [leased_gpus[0]]
    return [0]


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
    api_key_file_override: str | None = None,
) -> ClusterTopology:
    """Builds cluster topology from config values plus optional explicit CLI overrides."""
    model_id = (model_id_override or config.get("MODEL_ID") or "").strip()
    if not model_id or "/" not in model_id or any(ch.isspace() for ch in model_id):
        raise ValueError(f"MODEL_ID must be a Hugging Face repo ID (`org/model`), got {model_id!r}")
    model_revision = (model_revision_override or config.get("MODEL_REVISION") or "").strip()
    explicit_instance = (instance_override if instance_override is not None else config.get("INSTANCE", "")).strip()
    instance = explicit_instance
    if not instance:
        # A config that sets only WIP_INSTANCE must not launch under the shared default
        # container (cuteafd-coordinator), which concurrent launches would collide on.
        instance = (config.get("WIP_INSTANCE") or "").strip()
    if not instance:
        raise ValueError(
            "no INSTANCE or WIP_INSTANCE: refusing to launch under the shared default "
            "container name; set INSTANCE (or pass --instance)"
        )
    if not INSTANCE_RE.fullmatch(instance):
        raise ValueError(f"invalid INSTANCE {instance!r}; expected [A-Za-z0-9_.-]")

    pr = _load_peerswarm_resource_module()
    managed_ident = pr.managed_lease_identity() if pr is not None and hasattr(pr, "managed_lease_identity") else None
    raw_addr = (config.get("ADDR") or "").strip()
    if managed_ident is not None and (
        not raw_addr or raw_addr.rsplit(":", 1)[-1] == "8000"
    ):
        bind_host = (
            raw_addr.rsplit(":", 1)[0]
            if (raw_addr and ":" in raw_addr)
            else str(managed_ident["addr"]).rsplit(":", 1)[0]
        )
        addr = f"{bind_host}:{managed_ident['api_port']}"
    else:
        addr = raw_addr or "0.0.0.0:8000"
    base_url = normalize_base_url(base_url_override or addr)
    raw_port = (config.get("EXPERT_PORT") or "").strip()
    if managed_ident is not None and (
        not raw_port or raw_port == "19441"
    ):
        port_raw = str(managed_ident["expert_port"])
    else:
        port_raw = raw_port or "19441"
    if not port_raw.isdigit() or not (1 <= int(port_raw) <= 65535):
        raise ValueError(f"invalid EXPERT_PORT {port_raw!r}")
    expert_port = int(port_raw)

    rtx_gpus = (config.get("RTX_GPUS") or "auto").strip()
    coordinator_gpus = parse_coordinator_gpus(
        config.get("COORDINATOR_GPUS", ""),
        rtx_gpus,
        config.get("COORDINATOR_SPLIT", ""),
    )

    indexed_hosts: list[tuple[int, str]] = []
    lane_map: dict[str, str] = {}
    for key, value in config.items():
        m = re.fullmatch(r"SPARK_(\d+)_HOST", key)
        if m and value.strip():
            idx = int(m.group(1))
            host = value.strip()
            indexed_hosts.append((idx, host))
            lane_ip = config.get(f"SPARK_{idx}_LANE_A", "").strip()
            if lane_ip:
                lane_map[host] = lane_ip
    indexed_hosts.sort(key=lambda item: item[0])

    if hosts_override is not None:
        spark_hosts = [h.strip() for h in hosts_override.split(",") if h.strip()]
        if len(set(spark_hosts)) != len(spark_hosts):
            raise ValueError(f"duplicate Spark host in --hosts: {spark_hosts}")
    else:
        spark_hosts_cfg = config.get("SPARK_HOSTS", "").strip()
        if spark_hosts_cfg:
            spark_hosts = [h.strip() for h in spark_hosts_cfg.split(",") if h.strip()]
            if len(set(spark_hosts)) != len(spark_hosts):
                raise ValueError(f"duplicate Spark host in SPARK_HOSTS: {spark_hosts}")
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
        ips = [ip.strip() for ip in peer_ips_override.split(",") if ip.strip()]
        if len(ips) != len(spark_hosts):
            raise ValueError(
                f"--peer-ips count ({len(ips)}) must match Spark host count ({len(spark_hosts)})"
            )
        lane_map = dict(zip(spark_hosts, ips))

    api_key_file = (api_key_file_override or config.get("API_KEY_FILE") or "").strip() or None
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
    )


def git_provenance(repo_root: Path = REPO_ROOT) -> tuple[str, bool]:
    """Returns (git HEAD sha, dirty flag) without failing if git is unavailable."""
    try:
        sha = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-C", str(repo_root), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            ).stdout.strip()
        )
        return sha or "unknown", dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def _format_config_value(value: str) -> str:
    """Formats one KEY=VALUE entry safely for scripts/lib/release-common.sh config loading."""
    if any(ch.isspace() for ch in value) or "#" in value:
        escaped = value.replace('"', '\\"')
        return f'"{escaped}"'
    return value


def g9_context_tokens(config: Mapping[str, str], pool_tokens: int) -> int:
    """`MAX_CONTEXT_TOKENS` for a G9 arm whose pool is capped at `pool_tokens`.

    A serving launch refuses a selected context larger than its pool (GLM 5.3's default context is
    1M), so the cap must also cap the context: the config's explicit `MAX_CONTEXT_TOKENS` when it
    already fits, else the pool. A non-numeric explicit value is refused here, by name, rather
    than at launch.
    """
    if pool_tokens < 1:
        raise ValueError(f"--g9-pool-tokens must be >= 1, got {pool_tokens}")
    raw = config.get("MAX_CONTEXT_TOKENS", "").strip()
    if not raw or raw == "auto":
        return pool_tokens
    try:
        explicit = int(raw)
    except ValueError:
        raise ValueError(
            f"--g9-pool-tokens {pool_tokens}: the config's MAX_CONTEXT_TOKENS={raw!r} is not a token count"
        ) from None
    return min(explicit, pool_tokens)


def synthesize_effective_config(
    config_path: Path,
    config: Mapping[str, str],
    topology: ClusterTopology,
    output_dir: Path,
    *,
    model_id_override: str | None = None,
    model_revision_override: str | None = None,
    instance_override: str | None = None,
    hosts_override: str | None = None,
    peer_ips_override: str | None = None,
    api_key_file_override: str | None = None,
) -> tuple[str, str | None]:
    """Synthesizes one effective config file incorporating all CLI topology/instance overrides.

    When no overrides are supplied, returns `(str(config_path), None)` so the source config is used
    verbatim. When any override is supplied, returns `(str(output_dir / 'effective.config'), text)`
    so pre-launch `stop.sh`, `run.sh`, teardown `stop.sh`, and live refusal checks all target the
    exact same effective `INSTANCE` and Spark host/peer-IP topology (never stopping an unrelated
    deployment from the original config).
    """
    raw_cfg_addr = (config.get("ADDR") or "").strip()
    raw_cfg_port = (config.get("EXPERT_PORT") or "").strip()
    managed_addr_needed = topology.addr != (raw_cfg_addr or "0.0.0.0:8000")
    managed_port_needed = str(topology.expert_port) != (raw_cfg_port or "19441")
    has_override = any(
        val is not None
        for val in (
            model_id_override,
            model_revision_override,
            instance_override,
            hosts_override,
            peer_ips_override,
            api_key_file_override,
        )
    ) or managed_addr_needed or managed_port_needed
    if not has_override:
        return str(config_path), None

    effective: dict[str, str] = dict(config)
    if managed_addr_needed:
        effective["ADDR"] = topology.addr
    if managed_port_needed:
        effective["EXPERT_PORT"] = str(topology.expert_port)
    if model_id_override is not None:
        effective["MODEL_ID"] = topology.model_id
    if model_revision_override is not None:
        if topology.model_revision:
            effective["MODEL_REVISION"] = topology.model_revision
        else:
            effective.pop("MODEL_REVISION", None)
    if instance_override is not None:
        if topology.instance:
            effective["INSTANCE"] = topology.instance
        else:
            effective.pop("INSTANCE", None)
    if api_key_file_override is not None:
        if topology.api_key_file:
            effective["API_KEY_FILE"] = topology.api_key_file
        else:
            effective.pop("API_KEY_FILE", None)

    if hosts_override is not None or peer_ips_override is not None:
        lane_b_by_host: dict[str, str] = {}
        for key, value in config.items():
            m = re.fullmatch(r"SPARK_(\d+)_HOST", key)
            if m and value.strip():
                idx = int(m.group(1))
                lb = config.get(f"SPARK_{idx}_LANE_B", "").strip()
                if lb:
                    lane_b_by_host[value.strip()] = lb

        for key in list(effective):
            if key in ("SPARK_HOSTS", "SPARK_COUNT") or re.fullmatch(r"SPARK_\d+_(?:HOST|LANE_A|LANE_B)", key):
                effective.pop(key, None)

        effective["SPARK_COUNT"] = str(len(topology.spark_hosts))
        if topology.spark_hosts:
            all_have_lane_a = all(h in topology.spark_lane_a for h in topology.spark_hosts)
            if all_have_lane_a:
                for idx, host in enumerate(topology.spark_hosts):
                    effective[f"SPARK_{idx}_HOST"] = host
                    effective[f"SPARK_{idx}_LANE_A"] = topology.spark_lane_a[host]
                    if peer_ips_override is None and host in lane_b_by_host:
                        effective[f"SPARK_{idx}_LANE_B"] = lane_b_by_host[host]
            else:
                effective["SPARK_HOSTS"] = ",".join(topology.spark_hosts)
                for idx, host in enumerate(topology.spark_hosts):
                    if host in topology.spark_lane_a:
                        effective[f"SPARK_{idx}_HOST"] = host
                        effective[f"SPARK_{idx}_LANE_A"] = topology.spark_lane_a[host]

    lines = ["# Synthesized effective configuration for BMS B5 qualification"]
    for key in sorted(effective):
        val = effective[key]
        lines.append(f"{key}={_format_config_value(val)}")
    rendered = "\n".join(lines) + "\n"
    eff_path = (output_dir if output_dir.is_absolute() else output_dir.resolve()) / "effective.config"
    return str(eff_path), rendered


def ensure_effective_config_written(plan: BmsQualPlan) -> Path | None:
    """Materializes synthesized effective.config atomically before any stop/launch command runs."""
    if plan.effective_config_text is None:
        return None
    target = Path(plan.effective_config_path)
    _atomic_write_text(target, plan.effective_config_text)
    return target


def _load_peerswarm_resource_module() -> Any | None:
    try:
        hw_dir = str(REPO_ROOT / "scripts" / "hw")
        if hw_dir not in sys.path:
            sys.path.insert(0, hw_dir)
        import peerswarm_resource as pr  # type: ignore[import-not-found]

        return pr
    except Exception:
        return None


def _canonicalize_locks(locks: Sequence[str]) -> list[str]:
    deduped = list(dict.fromkeys(locks))
    pr = _load_peerswarm_resource_module()
    if pr is not None:
        try:
            if all(lock in pr.ORDER for lock in deduped):
                return list(pr.canonical(deduped))
        except Exception:
            pass
    priority = ("sparks", "gpu0", "gpu1")
    ordered = [lock for lock in priority if lock in deduped]
    ordered.extend(lock for lock in deduped if lock not in priority)
    return ordered


def infer_required_locks(topology: ClusterTopology, spec: FamilyKvSpec) -> list[str]:
    """Infers minimum required PeerSwarm hardware locks from the effective launcher topology."""
    raw_locks: list[str] = []
    if topology.spark_count > 0 and not spec.rtx_only:
        pr = _load_peerswarm_resource_module()
        dedicated_host_locks = set(getattr(pr, "DEDICATED_SPARK_HOSTS", ())) if pr is not None else set()
        for host in topology.spark_hosts:
            if host in dedicated_host_locks:
                raw_locks.append(host)
            else:
                raw_locks.append("sparks")
    for gpu_idx in topology.coordinator_gpus:
        raw_locks.append(f"gpu{gpu_idx}")
    return _canonicalize_locks(raw_locks)


def compute_required_locks(
    topology: ClusterTopology,
    spec: FamilyKvSpec,
    explicit_locks_csv: str | None = None,
) -> list[str]:
    """Computes PeerSwarm hardware locks in canonical order; explicit --locks may equal, specialize concretely, or widen inferred locks."""
    inferred = infer_required_locks(topology, spec)
    if explicit_locks_csv is None:
        return inferred

    raw_locks = [tok.strip() for tok in explicit_locks_csv.split(",") if tok.strip()]
    if not raw_locks:
        raise ValueError("--locks cannot be empty when specified")

    pr = _load_peerswarm_resource_module()
    spark_hosts = topology.spark_hosts if (topology.spark_count > 0 and not spec.rtx_only) else ()
    if pr is not None and hasattr(pr, "locks_cover_layout"):
        missing_required = pr.locks_cover_layout(
            raw_locks, gpus=topology.coordinator_gpus, spark_hosts=spark_hosts
        )
    else:
        explicit_set = set(raw_locks)
        missing_required = [lock for lock in inferred if lock not in explicit_set]
    if missing_required:
        raise ValueError(
            f"--locks {raw_locks!r} omits required hardware lock(s) {missing_required} "
            f"inferred from effective topology (required: {inferred}); "
            "explicit --locks may only equal or be a superset of inferred topology locks"
        )

    return _canonicalize_locks(raw_locks)


def _resolve_fidelity_dir_file(directory: Path, *, kv_format: str, role: str) -> Path:
    """Resolves one per-format fidelity artifact inside a directory mapping or fails closed."""
    safe_fmt = kv_format.replace(":", "_")
    arm_prefix = f"fidelity-g10-baseline-{safe_fmt}.json" if role == "baseline" else f"fidelity-g10-bms-{safe_fmt}.json"
    candidates = [
        directory / arm_prefix,
        directory / f"{safe_fmt}.json",
        directory / f"{kv_format}.json",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"missing fidelity artifact for {role} format {kv_format!r} in directory {directory}; "
        f"expected one of {[c.name for c in candidates]}"
    )


def parse_fidelity_artifact_bindings(
    *,
    baseline_format: str,
    bms_formats: Sequence[str],
    baseline_json_raw: str | None = None,
    candidate_json_raw: Sequence[str] | None = None,
    fidelity_json_raw: Sequence[str] | None = None,
) -> tuple[str | None, dict[str, str]]:
    """Parses per-format precomputed fidelity JSON bindings, refusing shared reuse across formats."""
    allowed_all = {baseline_format, *bms_formats}
    candidate_set = set(bms_formats)
    bindings: dict[str, str] = {}

    def _bind(fmt: str, path_str: str, source_flag: str) -> None:
        cleaned_fmt = fmt.strip()
        cleaned_path = path_str.strip()
        if not cleaned_fmt or not cleaned_path:
            raise ValueError(f"{source_flag} requires non-empty <format>=<path>, got {fmt!r}={path_str!r}")
        if cleaned_fmt in bindings:
            raise ValueError(f"duplicate fidelity artifact binding for format {cleaned_fmt!r} via {source_flag}")
        bindings[cleaned_fmt] = cleaned_path

    if baseline_json_raw is not None and baseline_json_raw.strip():
        raw = baseline_json_raw.strip()
        if "=" in raw:
            fmt, pstr = raw.split("=", 1)
            if fmt.strip() != baseline_format:
                raise ValueError(
                    f"--fidelity-baseline-json format {fmt.strip()!r} does not match baseline format {baseline_format!r}"
                )
            _bind(baseline_format, pstr, "--fidelity-baseline-json")
        else:
            p = Path(raw)
            if p.is_dir():
                _bind(
                    baseline_format,
                    str(_resolve_fidelity_dir_file(p, kv_format=baseline_format, role="baseline")),
                    "--fidelity-baseline-json",
                )
            else:
                _bind(baseline_format, raw, "--fidelity-baseline-json")

    for entry in candidate_json_raw or ():
        raw = entry.strip()
        if not raw:
            continue
        if "=" in raw:
            fmt, pstr = raw.split("=", 1)
            if fmt.strip() not in candidate_set:
                raise ValueError(
                    f"--fidelity-candidate-json format {fmt.strip()!r} is not in candidate --bms-format {list(bms_formats)}"
                )
            _bind(fmt.strip(), pstr, "--fidelity-candidate-json")
        else:
            p = Path(raw)
            if p.is_dir():
                for fmt in bms_formats:
                    _bind(
                        fmt,
                        str(_resolve_fidelity_dir_file(p, kv_format=fmt, role="candidate")),
                        "--fidelity-candidate-json",
                    )
            else:
                if len(bms_formats) > 1:
                    raise ValueError(
                        "bare --fidelity-candidate-json path is refused when qualifying multiple candidate formats "
                        f"({list(bms_formats)}); pass repeatable --fidelity-candidate-json <format>=<path> or "
                        "--fidelity-json <format>=<path> for each format"
                    )
                _bind(bms_formats[0], raw, "--fidelity-candidate-json")

    for entry in fidelity_json_raw or ():
        raw = entry.strip()
        if not raw:
            continue
        if "=" in raw:
            fmt, pstr = raw.split("=", 1)
            if fmt.strip() not in allowed_all:
                raise ValueError(
                    f"--fidelity-json format {fmt.strip()!r} is not qualified in this run (expected one of {sorted(allowed_all)})"
                )
            _bind(fmt.strip(), pstr, "--fidelity-json")
        else:
            p = Path(raw)
            if p.is_dir():
                if baseline_format not in bindings:
                    _bind(
                        baseline_format,
                        str(_resolve_fidelity_dir_file(p, kv_format=baseline_format, role="baseline")),
                        "--fidelity-json",
                    )
                for fmt in bms_formats:
                    if fmt not in bindings:
                        _bind(
                            fmt,
                            str(_resolve_fidelity_dir_file(p, kv_format=fmt, role="candidate")),
                            "--fidelity-json",
                        )
            else:
                raise ValueError(
                    "bare --fidelity-json file path is refused because G10 qualifies multiple formats; "
                    "pass repeatable --fidelity-json <format>=<path> or a directory of per-format artifacts"
                )

    bound_candidates = {fmt: bindings[fmt] for fmt in bms_formats if fmt in bindings}
    if bound_candidates and len(bound_candidates) != len(bms_formats):
        missing = [fmt for fmt in bms_formats if fmt not in bound_candidates]
        raise ValueError(
            f"incomplete per-format candidate fidelity bindings: missing artifact(s) for {missing}; "
            "every qualified BMS format must have its own fidelity artifact"
        )

    # Refuse aliasing one file across two distinct formats (baseline vs candidate, or candidate A vs B).
    seen_resolved: dict[Path, str] = {}
    for fmt, pstr in bindings.items():
        resolved = Path(pstr).expanduser().resolve()
        if resolved in seen_resolved:
            other = seen_resolved[resolved]
            raise ValueError(
                f"fidelity artifact reuse refused: formats {other!r} and {fmt!r} both reference {resolved}"
            )
        seen_resolved[resolved] = fmt

    return bindings.get(baseline_format), bound_candidates


def check_enclosing_lease(
    required_locks: Sequence[str],
    env: Mapping[str, str] | None = None,
    *,
    topology: ClusterTopology | None = None,
    spec: FamilyKvSpec | None = None,
) -> None:
    """Verifies `PEERSWARM_LOCKS_HELD` / `CUTEAFD_HW_LOCKS_HELD` covers every required hardware lock.

    Accepts concrete Spark locks matching `topology.spark_hosts` alongside legacy
    `sparks`, and rejects partial grants missing any requested Spark or GPU.
    """
    if not required_locks:
        return
    environ = os.environ if env is None else env
    pr = _load_peerswarm_resource_module()
    if pr is not None and hasattr(pr, "held_locks") and hasattr(pr, "locks_cover_layout"):
        held_list = pr.held_locks(environ)
        if topology is not None:
            spark_hosts = (
                topology.spark_hosts
                if topology.spark_count > 0 and (spec is None or not spec.rtx_only)
                else ()
            )
            sparks_inferred = any(h not in pr.DEDICATED_SPARK_HOSTS for h in spark_hosts)
            extra = [
                lk for lk in required_locks
                if lk not in spark_hosts and not (lk == "sparks" and sparks_inferred)
            ]
            missing = pr.locks_cover_layout(
                held_list,
                gpus=topology.coordinator_gpus,
                spark_hosts=spark_hosts,
                extra_locks=extra,
            )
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
    """Parses and validates `--stages` (`all` or comma-separated subset of G8-G11)."""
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


def require_g10_api_key(
    *,
    baseline_format: str,
    bms_formats: Sequence[str],
    fidelity_baseline_json: str | None,
    fidelity_candidate_json_map: Mapping[str, str],
    api_key_file: str | None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Refuses a G10 plan whose live fidelity arms could not authenticate.

    `cuteafd bench fidelity run` calls the control-key-guarded `/v1/bench/probe`; without the
    server API key it gets 403 (seen by the client as a broken pipe) after a full arm launch.
    The harness passes the topology's `API_KEY_FILE` (`--api-key-file`); the CLI also reads
    `CUTEAFD_API_KEY`. Arms with a precomputed `--fidelity-*-json` artifact need neither.
    """
    live = [baseline_format] if not fidelity_baseline_json else []
    live += [fmt for fmt in bms_formats if not fidelity_candidate_json_map.get(fmt)]
    if not live:
        return
    environ = os.environ if env is None else env
    if api_key_file:
        path = Path(api_key_file).expanduser()
        try:
            key: str | None = cli_api_key_file_text(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError):
            key = None
        if key is None or not valid_cli_api_key(key):
            # Never echo the key itself.
            raise ValueError(
                f"G10 live fidelity for {', '.join(live)}: API_KEY_FILE {str(path)!r} is missing, unreadable, empty "
                "or not one token without whitespace or control characters"
            )
        return
    env_key = environ.get("CUTEAFD_API_KEY")
    if env_key is not None:
        if not valid_cli_api_key(env_key):
            raise ValueError(
                f"G10 live fidelity for {', '.join(live)}: CUTEAFD_API_KEY must be non-empty without whitespace "
                "or control characters (the fidelity CLI does not trim it)"
            )
        return
    raise ValueError(
        f"G10 live fidelity for {', '.join(live)} needs the server API key (/v1/bench/probe answers 403 "
        "without it): set API_KEY_FILE in the config or pass --api-key-file, export CUTEAFD_API_KEY, "
        "or bind precomputed --fidelity-*-json artifacts"
    )


# Rust `char::is_whitespace` / `str::trim` (Unicode White_Space). Python's `str.isspace` and
# `str.strip` also take the C0 separators U+001C-U+001F, which Rust keeps (and then refuses as
# control characters).
RUST_WHITESPACE = "".join(map(chr, (
    *range(0x09, 0x0E), 0x20, 0x85, 0xA0, 0x1680, *range(0x2000, 0x200B), 0x2028, 0x2029, 0x202F, 0x205F, 0x3000,
)))


def cli_api_key_file_text(text: str) -> str:
    """The key `cuteafd bench fidelity run` reads from `--api-key-file`: the file trimmed as Rust does."""
    return text.strip(RUST_WHITESPACE)


def valid_cli_api_key(key: str) -> bool:
    """`cuteafd bench fidelity run`'s key rule (fidelity_cli.rs `api_key`): non-empty with no
    whitespace or control characters (after the file's trim; CUTEAFD_API_KEY is not trimmed)."""
    return bool(key) and not any(ch in RUST_WHITESPACE or unicodedata.category(ch) == "Cc" for ch in key)


def resolve_nonce_seed(cli_seed: str | None, env: Mapping[str, str] | None = None) -> str:
    """Enforces an explicit non-empty CUTEAFD_BENCH_NONCE_SEED (CLI --nonce-seed or env)."""
    environ = os.environ if env is None else env
    raw = cli_seed if cli_seed is not None else environ.get("CUTEAFD_BENCH_NONCE_SEED")
    if raw is None or not raw.strip():
        raise ValueError(
            "explicit CUTEAFD_BENCH_NONCE_SEED is required for BMS B5 qualification: "
            "pass --nonce-seed <seed> or export CUTEAFD_BENCH_NONCE_SEED=<seed>"
        )
    seed = raw.strip()
    if any(ch.isspace() for ch in seed):
        raise ValueError(f"CUTEAFD_BENCH_NONCE_SEED must not contain whitespace: {seed!r}")
    return seed


def derive_pair_seeds(base_seed: str, stage: str, repeats: int) -> list[str]:
    """Derives one deterministic explicit seed per matched pair (identical across arms, distinct across pairs)."""
    if repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {repeats}")
    return [f"{base_seed}-{stage}-p{idx}" for idx in range(repeats)]


def validate_host_cache_bytes(value: str, *, require_enabled: bool = False) -> str:
    """Validates HOST_CACHE_BYTES and rejects numeric zero ('0', '0B', '0.0GiB', etc.) when required."""
    raw = value.strip()
    if raw != "auto" and not BYTE_SIZE_RE.fullmatch(raw):
        raise ValueError(
            f"HOST_CACHE_BYTES must be 'auto', '0', or a byte size (B/MB/GB/MiB/GiB), got {value!r}"
        )
    if require_enabled and raw != "auto":
        num_match = re.match(r"[0-9.]+", raw)
        if num_match is None or float(num_match.group(0)) == 0.0:
            raise ValueError(
                f"g9-prefix-host requires enabled HOST_CACHE_BYTES (cannot be zero, got {value!r})"
            )
    return raw


def evaluate_fail_closed_output(
    returncode: int,
    combined_output: str,
    expected_patterns: Sequence[str],
    *,
    forbidden_patterns: Sequence[str] = FORBIDDEN_REFUSAL_ERROR_PATTERNS,
) -> dict[str, Any]:
    """Evaluates a refusal check against exact verbatim substrings while rejecting unknown-key/usage errors."""
    refused = returncode != 0
    lowered = combined_output.lower()
    forbidden_matched = next((pat for pat in forbidden_patterns if pat.lower() in lowered), None)
    matched_pattern = next((pat for pat in expected_patterns if pat.lower() in lowered), None)
    passed = refused and forbidden_matched is None and bool(expected_patterns) and matched_pattern is not None
    return {
        "refused_fail_closed": refused,
        "matched_pattern": matched_pattern,
        "forbidden_error_matched": forbidden_matched,
        "passed": passed,
    }


def validate_family_bms_constraints(
    spec: FamilyKvSpec,
    config: Mapping[str, str],
    topology: ClusterTopology,
    bms_formats: Sequence[str],
    *,
    hosts_override: str | None = None,
) -> None:
    """Enforces family-specific BMS serving topology and option constraints before launching."""
    if spec.bms_max_rtx_gpus is not None:
        rtx_ok = topology.rtx_gpus.isdigit() and 1 <= int(topology.rtx_gpus) <= spec.bms_max_rtx_gpus
        if not rtx_ok or not (1 <= len(topology.coordinator_gpus) <= spec.bms_max_rtx_gpus):
            raise ValueError(
                f"BMS formats {list(bms_formats)} on {spec.family} require 1..={spec.bms_max_rtx_gpus} RTX GPU "
                f"(got RTX_GPUS={topology.rtx_gpus!r}, COORDINATOR_GPUS={topology.coordinator_gpus}); "
                f"set RTX_GPUS={spec.bms_max_rtx_gpus} and pin coordinator GPUs accordingly"
            )

    if spec.bms_require_decode_graphs_off:
        raw_graphs = config.get("DECODE_GRAPHS", "").strip()
        if raw_graphs and raw_graphs.lower() != "off":
            raise ValueError(
                f"DECODE_GRAPHS={raw_graphs!r} is unsupported for BMS formats {list(bms_formats)} "
                f"on {spec.family}; set DECODE_GRAPHS=off or leave it unset"
            )

    if spec.bms_max_prefill_waves is not None:
        raw_waves = config.get("PREFILL_WAVES", "").strip()
        if raw_waves and raw_waves.lower() != "auto":
            if not raw_waves.isdigit() or not (1 <= int(raw_waves) <= spec.bms_max_prefill_waves):
                raise ValueError(
                    f"PREFILL_WAVES={raw_waves!r} is unsupported for BMS formats {list(bms_formats)} "
                    f"on {spec.family} (max {spec.bms_max_prefill_waves}); "
                    f"set PREFILL_WAVES={spec.bms_max_prefill_waves} or leave it unset"
                )

    if spec.allowed_spark_counts:
        if hosts_override is None:
            raw_sparks = config.get("SPARK_COUNT", "").strip()
            if raw_sparks and raw_sparks.lower() != "auto":
                if not raw_sparks.isdigit() or int(raw_sparks) not in spec.allowed_spark_counts:
                    raise ValueError(
                        f"SPARK_COUNT={raw_sparks!r} is unsupported for {spec.family}; "
                        f"allowed Spark counts: {list(spec.allowed_spark_counts)}"
                    )
                if int(raw_sparks) != topology.spark_count:
                    raise ValueError(
                        f"SPARK_COUNT={raw_sparks} on {spec.family} does not match resolved Spark host count "
                        f"{topology.spark_count}"
                    )
        if topology.spark_count not in spec.allowed_spark_counts:
            raise ValueError(
                f"{spec.family} requires {list(spec.allowed_spark_counts)} Spark hosts "
                f"(resolved {topology.spark_count} from config/overrides)"
            )


def _kv_launch_pairs(spec: FamilyKvSpec, kv_format: str) -> list[tuple[str, str]]:
    """Builds exact family launcher KV key=value overrides (handling BMS constraints & hy4_flash SWA pairing)."""
    pairs: list[tuple[str, str]] = [(spec.kv_key, kv_format)]
    if spec.canonical_family == "hy4_flash" and spec.swa_key:
        if kv_format in ("fp8", "bf16"):
            pairs.append((spec.swa_key, kv_format))
        else:
            # Integer/BMS MLA pairs with SWA_KV_CACHE=i8 on hy4_flash.
            pairs.append((spec.swa_key, "i8"))
    if kv_format in spec.supported_bms or kv_format in spec.candidate_rotated_bms:
        if spec.bms_require_decode_graphs_off:
            pairs.append(("DECODE_GRAPHS", "off"))
        if spec.bms_max_prefill_waves is not None:
            pairs.append(("PREFILL_WAVES", str(spec.bms_max_prefill_waves)))
    return pairs


def _build_g8_refusal_checks(
    *,
    repo_root: Path,
    config_path: str,
    wip_slot: str,
    spec: FamilyKvSpec,
    primary_bms: str,
    nonce_seed: str,
    live_fail_closed: bool,
    bms_formats: Sequence[str] = (),
) -> list[FailClosedCheckSpec]:
    """Builds exact verbatim fail-closed refusal checks for G8."""
    run_sh = str(repo_root / "run.sh")
    base_dry = [run_sh, "--config", config_path, "--wip", wip_slot, "--dry-run"]
    runtime_mode = "--restart" if live_fail_closed else "--dry-run"
    base_runtime = [run_sh, "--config", config_path, "--wip", wip_slot, runtime_mode]
    env_dry = {"CUTEAFD_BENCH_NONCE_SEED": f"{nonce_seed}-g8-refusal"}
    env_runtime = {**env_dry, "CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS": "60"}

    checks: list[FailClosedCheckSpec] = []
    cache_label = "GQA" if spec.attention_kind == "gqa" else "MLA"

    # 1. Rotated BMS refusal (`i4mr`, `i8:i4mr` for GQA; `i4mr` for MLA per RFC C7).
    # In private `--allow-rotated-bms` qualification, skip the actively qualified rotated format
    # while keeping every other rotated format (such as `i8:i4mr`) fail-closed.
    for rot_fmt in spec.rotated_refusal_formats:
        if rot_fmt in bms_formats:
            continue
        safe_id = rot_fmt.replace(":", "_")
        patterns = [
            f"{spec.kv_key}={rot_fmt} is not a {spec.canonical_family} KV cache format",
            f"{cache_label} KV cache {rot_fmt} is a BMS page format (Design B i4m) that no family serves in this build yet",
            f"rotated BMS layout {rot_fmt} is unsupported",
            f"{cache_label} KV cache has no {rot_fmt} layout",
        ]
        checks.append(
            FailClosedCheckSpec(
                case_id=f"refuse_rotated_{safe_id}",
                description=f"Rotated BMS value {spec.kv_key}={rot_fmt} fails closed on {spec.family}",
                command=[*base_dry, "--set", f"{spec.kv_key}={rot_fmt}"],
                env=env_dry,
                expected_error_patterns=patterns,
                live_launch=False,
            )
        )

    # 2. NoPE MLA refusal for RoPE-qualified `i4m:i8` (e.g. glm5_flash).
    if spec.attention_kind == "mla" and spec.nope:
        checks.append(
            FailClosedCheckSpec(
                case_id="refuse_nope_rope_i4m_i8",
                description=f"NoPE MLA family {spec.family} refuses RoPE-qualified {spec.kv_key}=i4m:i8",
                command=[*base_dry, "--set", f"{spec.kv_key}=i4m:i8"],
                env=env_dry,
                expected_error_patterns=[
                    f"{spec.kv_key}=i4m:i8: {spec.canonical_family} MLA records have no RoPE key (NoPE)",
                    "MLA records here have no RoPE key (NoPE)",
                    f"{spec.kv_key}=i4m:i8 is not a {spec.canonical_family} KV cache format",
                ],
                live_launch=False,
            )
        )

    # 3. Single-valued SWA / DRAFT cache keys refuse `i4m` (RFC C2 & C7).
    if spec.swa_key:
        checks.append(
            FailClosedCheckSpec(
                case_id="refuse_swa_i4m",
                description=f"{spec.swa_key}=i4m fails closed on {spec.family} (RFC #402 C2)",
                command=[*base_dry, "--set", f"{spec.swa_key}=i4m"],
                env=env_dry,
                expected_error_patterns=[
                    f"{spec.swa_key}=i4m is not a {spec.canonical_family} KV cache format",
                    f"{spec.swa_key}=i4m is not a {spec.canonical_family} windowed KV cache format",
                    'unknown KV cache precision "i4m": expected bf16, fp8, i8 or i4',
                ],
                live_launch=False,
            )
        )
    if spec.draft_key:
        checks.append(
            FailClosedCheckSpec(
                case_id="refuse_draft_i4m",
                description=f"{spec.draft_key}=i4m fails closed on {spec.family} (RFC #402 C2)",
                command=[*base_dry, "--set", f"{spec.draft_key}=i4m"],
                env=env_dry,
                expected_error_patterns=[
                    f"{spec.draft_key}=i4m is not a {spec.canonical_family} KV cache format",
                    'unknown KV cache precision "i4m": expected bf16, fp8, i8 or i4',
                ],
                live_launch=False,
            )
        )

    # 4. RFC C2: native MTP (`--mtp > 0` / `SPECULATOR=mtp`) refused with BMS on Qwen4 / dense Qwen.
    if spec.native_mtp_refused_with_bms:
        mtp_cmd = [
            *base_runtime,
            "--set",
            f"{spec.kv_key}={primary_bms}",
            "--set",
            "SPECULATOR=mtp",
            "--set",
            "SPECULATOR_DEPTH=1",
        ]
        checks.append(
            FailClosedCheckSpec(
                case_id="refuse_native_mtp_with_bms",
                description=f"Native MTP + {spec.kv_key}={primary_bms} fails closed on {spec.family} (RFC #402 C2)",
                command=mtp_cmd,
                env=env_runtime,
                expected_error_patterns=[
                    "BMS KV cache refuses native MTP (RFC #402 C2)",
                    f"GQA_KV_CACHE={primary_bms} does not support native MTP (RFC #402 C2)",
                    "refuses native MTP (RFC #402 C2)",
                ],
                live_launch=live_fail_closed,
            )
        )

    # 5. RFC C5 / BmsError::DecodeRows: `DECODE_ROWS > 64` refused with BMS.
    decode_rows_cmd = [*base_runtime, "--set", f"{spec.kv_key}={primary_bms}"]
    if spec.bms_require_decode_graphs_off:
        decode_rows_cmd += ["--set", "DECODE_GRAPHS=off"]
    if spec.bms_max_prefill_waves is not None:
        decode_rows_cmd += ["--set", f"PREFILL_WAVES={spec.bms_max_prefill_waves}"]
    if not spec.decode_rows_refusal_keeps_speculator:
        decode_rows_cmd += ["--set", "SPECULATOR=off"]
    decode_rows_cmd += ["--set", "DECODE_ROWS=128"]
    checks.append(
        FailClosedCheckSpec(
            case_id="refuse_decode_rows_gt_64",
            description=f"DECODE_ROWS=128 with {spec.kv_key}={primary_bms} fails closed (RFC #402 C5)",
            command=decode_rows_cmd,
            env=env_runtime,
            expected_error_patterns=[
                f"BMS KV pages need DECODE_ROWS of at most {KV_BMS_SEAL_ROWS} (got 128)",
                f"DECODE_ROWS of at most {KV_BMS_SEAL_ROWS}",
                "does not support DECODE_ROWS > 64",
                # The shared plan refusal (cuteafd-loader plan::Error) of a family whose decode
                # exports stop at 64 rows, for every KV format before any BMS check (Step-5, Hy4-flash).
                f"unsupported --decode-rows=128 for {spec.canonical_family} (supported up to {KV_BMS_SEAL_ROWS})",
                *(pat.format(bms_format=primary_bms) for pat in spec.decode_rows_refusal_patterns),
            ],
            live_launch=live_fail_closed,
        )
    )

    # 6. BMS decode-graph refusal (e.g. GLM-5.4 #1206: DECODE_GRAPHS=on refused with i4m / i4m:i8).
    selected_bms = list(dict.fromkeys(bms_formats or (primary_bms,)))
    if spec.bms_require_decode_graphs_off:
        for bms_fmt in selected_bms:
            safe_id = bms_fmt.replace(":", "_")
            graphs_cmd = [*base_runtime, "--set", f"{spec.kv_key}={bms_fmt}"]
            if spec.bms_max_prefill_waves is not None:
                graphs_cmd += ["--set", f"PREFILL_WAVES={spec.bms_max_prefill_waves}"]
            graphs_cmd += ["--set", "DECODE_GRAPHS=on"]
            checks.append(
                FailClosedCheckSpec(
                    case_id=f"refuse_decode_graphs_on_with_bms_{safe_id}",
                    description=f"DECODE_GRAPHS=on with {spec.kv_key}={bms_fmt} fails closed on {spec.family}",
                    command=graphs_cmd,
                    env=env_runtime,
                    expected_error_patterns=[
                        pat.format(bms_format=bms_fmt) for pat in spec.bms_decode_graphs_refusal_patterns
                    ],
                    live_launch=live_fail_closed,
                )
            )

    # 7. BMS multi-wave prefill refusal (e.g. GLM-5.4 #1252: PREFILL_WAVES>1 refused with i4m / i4m:i8).
    if spec.bms_max_prefill_waves is not None:
        bad_waves = spec.bms_max_prefill_waves + 1
        for bms_fmt in selected_bms:
            safe_id = bms_fmt.replace(":", "_")
            waves_cmd = [*base_runtime, "--set", f"{spec.kv_key}={bms_fmt}"]
            if spec.bms_require_decode_graphs_off:
                waves_cmd += ["--set", "DECODE_GRAPHS=off"]
            waves_cmd += ["--set", f"PREFILL_WAVES={bad_waves}"]
            checks.append(
                FailClosedCheckSpec(
                    case_id=f"refuse_multi_wave_prefill_with_bms_{safe_id}",
                    description=(
                        f"PREFILL_WAVES={bad_waves} with {spec.kv_key}={bms_fmt} fails closed on "
                        f"{spec.family} (#1252)"
                    ),
                    command=waves_cmd,
                    env=env_runtime,
                    expected_error_patterns=[
                        pat.format(bms_format=bms_fmt, waves=bad_waves)
                        for pat in spec.bms_prefill_waves_refusal_patterns
                    ],
                    live_launch=live_fail_closed,
                )
            )

    return checks


def _make_launch_and_stop(
    *,
    repo_root: Path,
    config_path: str,
    wip_slot: str,
    topology: ClusterTopology,
    set_pairs: Sequence[tuple[str, str]],
    extra_env: Mapping[str, str],
    ready_timeout_s: float,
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
    for key, val in set_pairs:
        launch_cmd += ["--set", f"{key}={val}"]

    stop_cmd = [
        str(repo_root / "stop.sh"),
        "--config",
        config_path,
    ]
    env = {
        "CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS": str(max(30, int(ready_timeout_s))),
        **extra_env,
    }
    return launch_cmd, stop_cmd, env, []


def _append_option_value(argv: list[str], flag: str, value: Any) -> None:
    text = str(value)
    if text.startswith("-"):
        argv.append(f"{flag}={text}")
    else:
        argv.extend([flag, text])


def build_lease_self_argv(
    args: argparse.Namespace,
    *,
    family: str,
    config_path: Path,
    bms_formats: Sequence[str],
    baseline_format: str,
    host_role: str,
    stages: Sequence[str],
    nonce_seed: str,
) -> list[str]:
    """Rebuilds the complete self-invocation argv for `lease_command` from every non-excluded parser option."""
    parser = build_parser()
    canonical_values: dict[str, Any] = {
        "family": family,
        "config": str(config_path),
        "bms_format": ",".join(bms_formats),
        "baseline_format": baseline_format,
        "host_role": host_role,
        "stages": ",".join(stages),
        "nonce_seed": nonce_seed,
        "output_dir": str(args.output_dir),
    }
    argv: list[str] = ["python3", "scripts/qualify/bms_kv_qual.py"]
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


def build_bms_qual_plan(
    args: argparse.Namespace,
    *,
    session_id: str,
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> BmsQualPlan:
    """Validates all CLI inputs and constructs the complete deterministic BMS B5 qualification plan."""
    spec = resolve_family_spec(args.family)
    host_role_prov = resolve_host_role_provenance(args.host_role, exclusive=bool(args.exclusive))
    allow_rotated_bms = bool(getattr(args, "allow_rotated_bms", False))
    boundary_reasoning_effort = getattr(args, "boundary_reasoning_effort", None)
    if boundary_reasoning_effort is not None:
        boundary_reasoning_effort = str(boundary_reasoning_effort).strip() or None
    stages = parse_stages(args.stages)
    bms_formats = parse_bms_formats(args.bms_format, spec, allow_rotated_bms=allow_rotated_bms)
    baseline_format = resolve_baseline_format(args.baseline_format, spec)
    batch_widths = parse_batch_widths(args.batch_widths)
    golden_prompt_lens = parse_golden_prompt_lens(args.golden_prompt_lens)
    golden_batch_n = int(getattr(args, "golden_batch_n", 4))

    if args.fidelity_tier not in VALID_FIDELITY_TIERS:
        raise ValueError(
            f"--fidelity-tier must be one of {list(VALID_FIDELITY_TIERS)}, got {args.fidelity_tier!r}"
        )
    if not args.wip or not WIP_SLOT_RE.fullmatch(args.wip):
        raise ValueError(f"--wip slot must match {WIP_SLOT_RE.pattern}, got {args.wip!r}")
    if args.repeats < 1:
        raise ValueError(f"--repeats must be >= 1, got {args.repeats}")
    if args.max_tokens < 1:
        raise ValueError(f"--max-tokens must be >= 1, got {args.max_tokens}")
    if args.g8_prompts < 1:
        raise ValueError(f"--g8-prompts must be >= 1, got {args.g8_prompts}")
    if args.g9_prefix_chars < 256:
        raise ValueError(f"--g9-prefix-chars must be >= 256, got {args.g9_prefix_chars}")
    if args.g9_eviction_fillers < 1:
        raise ValueError(f"--g9-eviction-fillers must be >= 1, got {args.g9_eviction_fillers}")
    if args.g9_eviction_fillers > G9_MAX_EVICTION_FILLERS:
        raise ValueError(f"--g9-eviction-fillers must be <= {G9_MAX_EVICTION_FILLERS}, got {args.g9_eviction_fillers}")
    if args.g9_filler_chars < 256:
        raise ValueError(f"--g9-filler-chars must be >= 256, got {args.g9_filler_chars}")
    if args.g11_prompts < 1:
        raise ValueError(f"--g11-prompts must be >= 1, got {args.g11_prompts}")
    if golden_batch_n < 2 or golden_batch_n > KV_BMS_SEAL_ROWS:
        raise ValueError(
            f"--golden-batch-n must be in 2..={KV_BMS_SEAL_ROWS} for distinct N=1 vs N>1 golden checks, got {golden_batch_n}"
        )
    if args.golden_command and "{prompt_len}" not in args.golden_command:
        raise ValueError("--golden-command template must include {prompt_len} so every boundary length is exercised")
    explicit_reference = getattr(args, "golden_reference", None)
    if explicit_reference is not None and explicit_reference not in GOLDEN_REFERENCE_MODES:
        raise ValueError(f"--golden-reference must be one of {list(GOLDEN_REFERENCE_MODES)}, got {explicit_reference!r}")
    golden_reference = explicit_reference or "matched"
    golden_control_format = resolve_golden_control_format(
        getattr(args, "golden_control_format", None), spec, bms_formats=bms_formats
    )
    if args.golden_command:
        if explicit_reference == "matched" or golden_control_format is not None:
            raise ValueError(
                "--golden-reference matched and --golden-control-format apply to the HTTP N=1 vs N check; "
                "--golden-command replaces it"
            )
        golden_reference = "command"
    if golden_control_format is not None and "g10-fidelity-memory" not in stages:
        raise ValueError("--golden-control-format runs in G10: add g10-fidelity-memory to --stages")
    if not (0.0 <= args.max_throttle_fraction <= 1.0):
        raise ValueError(f"--max-throttle-fraction must be in [0.0, 1.0], got {args.max_throttle_fraction}")
    if args.memory_leak_tolerance_bytes < 0:
        raise ValueError(f"--memory-leak-tolerance-bytes must be >= 0, got {args.memory_leak_tolerance_bytes}")
    if getattr(args, "live_fail_closed", False) and getattr(args, "dry_run_fail_closed", False):
        raise ValueError("--live-fail-closed and --dry-run-fail-closed are mutually exclusive")

    raw_cand_fid = getattr(args, "fidelity_candidate_json", None)
    if isinstance(raw_cand_fid, str):
        raw_cand_fid = [raw_cand_fid]
    raw_fid_json = getattr(args, "fidelity_json", None)
    if isinstance(raw_fid_json, str):
        raw_fid_json = [raw_fid_json]
    fidelity_baseline_json, fidelity_candidate_json_map = parse_fidelity_artifact_bindings(
        baseline_format=baseline_format,
        bms_formats=bms_formats,
        baseline_json_raw=getattr(args, "fidelity_baseline_json", None),
        candidate_json_raw=raw_cand_fid,
        fidelity_json_raw=raw_fid_json,
    )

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
        api_key_file_override=args.api_key_file,
    )
    if (
        spec.family in ("qwen3_8", "qwen3_5", "qwen4_moe")
        and "i4mr" in bms_formats
        and not allow_rotated_bms
        and (
            not (topology.rtx_gpus.isdigit() and int(topology.rtx_gpus) == 1)
            or len(topology.coordinator_gpus) >= 2
            or topology.spark_count > 0
            or bool(topology.spark_hosts)
        )
    ):
        raise ValueError(
            f"BMS format 'i4mr' on {spec.family} is publicly supported on no-Spark 1x RTX only; "
            "pass --allow-rotated-bms for private multi-GPU/Spark qualification"
        )
    validate_family_bms_constraints(spec, config, topology, bms_formats, hosts_override=args.hosts)
    if "g10-fidelity-memory" in stages:
        require_g10_api_key(
            baseline_format=baseline_format,
            bms_formats=bms_formats,
            fidelity_baseline_json=fidelity_baseline_json,
            fidelity_candidate_json_map=fidelity_candidate_json_map,
            api_key_file=topology.api_key_file,
            env=env,
        )
    effective_config_path, effective_config_text = synthesize_effective_config(
        config_path,
        config,
        topology,
        Path(args.output_dir),
        model_id_override=args.model_id,
        model_revision_override=args.model_revision,
        instance_override=args.instance,
        hosts_override=args.hosts,
        peer_ips_override=args.peer_ips,
        api_key_file_override=args.api_key_file,
    )

    host_cache_bytes = validate_host_cache_bytes(
        args.host_cache_bytes,
        require_enabled=("g9-prefix-host" in stages),
    )

    interleave = not args.no_interleave
    g8_speculator = (
        args.g8_speculator.strip() if args.g8_speculator is not None else spec.default_g8_speculator
    )
    if spec.native_mtp_refused_with_bms and g8_speculator == "mtp":
        raise ValueError(
            f"--g8-speculator=mtp is invalid for BMS on {spec.family} (native MTP is refused per RFC #402 C2; "
            "tested automatically as a G8 fail-closed refusal check)"
        )
    g11_speculator = (
        args.speculator.strip()
        if args.speculator is not None
        else ("off" if spec.native_mtp_refused_with_bms else None)
    )
    if spec.native_mtp_refused_with_bms and g11_speculator == "mtp":
        raise ValueError(
            f"--speculator=mtp is invalid for BMS on {spec.family} (native MTP is refused per RFC #402 C2)"
        )

    pair_seeds: dict[str, list[str]] = {}
    g8_arms: list[ArmSpec] = []
    g8_refusal_checks: list[FailClosedCheckSpec] = []
    if "g8-invariance" in stages:
        g8_seed = derive_pair_seeds(nonce_seed, "g8", 1)[0]
        pair_seeds["g8-invariance"] = [g8_seed]
        for bms_fmt in bms_formats:
            safe_fmt = bms_fmt.replace(":", "_")
            dec_pairs = [
                *_kv_launch_pairs(spec, bms_fmt),
                ("SPECULATOR", "off"),
                ("DECODE_ROWS", str(KV_BMS_SEAL_ROWS)),
            ]
            dec_cmd, dec_stop, dec_env, dec_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=effective_config_path,
                wip_slot=args.wip,
                topology=topology,
                set_pairs=dec_pairs,
                extra_env={"CUTEAFD_BENCH_NONCE_SEED": g8_seed},
                ready_timeout_s=args.ready_timeout_s,
            )
            req_owners, forbid_owners = expected_bms_owners_for_format(bms_fmt, is_bms=True)
            g8_arms.append(
                ArmSpec(
                    stage="g8-invariance",
                    pair_index=0,
                    arm_id=f"g8-{safe_fmt}-decode",
                    role="decode_ref",
                    label=f"{spec.kv_key}={bms_fmt} SPECULATOR=off DECODE_ROWS={KV_BMS_SEAL_ROWS}",
                    kv_key=spec.kv_key,
                    kv_format=bms_fmt,
                    is_bms=True,
                    speculator="off",
                    decode_rows=KV_BMS_SEAL_ROWS,
                    host_cache_bytes=None,
                    nonce_seed=g8_seed,
                    config_path=effective_config_path,
                    launch_command=dec_cmd,
                    stop_command=dec_stop,
                    launch_env=dec_env,
                    expected_bms_owners=list(req_owners),
                    forbidden_bms_owners=list(forbid_owners),
                    fallback_cleanup_commands=dec_fb,
                )
            )
            if g8_speculator and g8_speculator != "off":
                spec_pairs = [
                    *_kv_launch_pairs(spec, bms_fmt),
                    ("SPECULATOR", g8_speculator),
                    ("DECODE_ROWS", str(KV_BMS_SEAL_ROWS)),
                ]
                sp_cmd, sp_stop, sp_env, sp_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=effective_config_path,
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=spec_pairs,
                    extra_env={"CUTEAFD_BENCH_NONCE_SEED": g8_seed},
                    ready_timeout_s=args.ready_timeout_s,
                )
                g8_arms.append(
                    ArmSpec(
                        stage="g8-invariance",
                        pair_index=0,
                        arm_id=f"g8-{safe_fmt}-spec",
                        role="spec_cand",
                        label=f"{spec.kv_key}={bms_fmt} SPECULATOR={g8_speculator} DECODE_ROWS={KV_BMS_SEAL_ROWS}",
                        kv_key=spec.kv_key,
                        kv_format=bms_fmt,
                        is_bms=True,
                        speculator=g8_speculator,
                        decode_rows=KV_BMS_SEAL_ROWS,
                        host_cache_bytes=None,
                        nonce_seed=g8_seed,
                        config_path=effective_config_path,
                        launch_command=sp_cmd,
                        stop_command=sp_stop,
                        launch_env=sp_env,
                        expected_bms_owners=list(req_owners),
                        forbidden_bms_owners=list(forbid_owners),
                        fallback_cleanup_commands=sp_fb,
                    )
                )
        g8_refusal_checks = _build_g8_refusal_checks(
            repo_root=repo_root,
            config_path=effective_config_path,
            wip_slot=args.wip,
            spec=spec,
            primary_bms=bms_formats[0],
            nonce_seed=nonce_seed,
            live_fail_closed=bool(getattr(args, "live_fail_closed", False)),
            bms_formats=bms_formats,
        )

    g9_arms: list[ArmSpec] = []
    use_chunk1_ref = not bool(getattr(args, "g9_skip_chunk1_ref", False))
    if "g9-prefix-host" in stages:
        g9_seed = derive_pair_seeds(nonce_seed, "g9", 1)[0]
        pair_seeds["g9-prefix-host"] = [g9_seed]
        for bms_fmt in bms_formats:
            safe_fmt = bms_fmt.replace(":", "_")
            g9_req_owners, g9_forbid_owners = expected_bms_owners_for_format(bms_fmt, is_bms=True)
            if use_chunk1_ref:
                ref_pairs: list[tuple[str, str]] = [
                    *_kv_launch_pairs(spec, bms_fmt),
                    ("SPECULATOR", "off"),
                    ("PREFIX_CACHE_ENTRIES", "4" if spec.canonical_family == "inkling2_mini" else "0"),
                    ("HOST_CACHE_BYTES", "0"),
                    # Mini's bounded G9 recipe pins both arms to unrestricted (read_mini_g9_role).
                    ("PREFILL_PACKING", "unrestricted" if spec.canonical_family == "inkling2_mini" else "exact"),
                ]
                # Keep the cache arm's PREFILL_WAVES (do not force PREFILL_WAVES=1): on Spark
                # families, forcing PREFILL_WAVES=1 changes prefill unit_rows (4096 vs 2752) and
                # shifts prefill workspace (~2.82 GiB), which can diverge prefill chunking or
                # onboard_layers vs the hostcache arm (#493).
                # The reference keeps the cache arm's pool and context caps: the pool size decides
                # how many expert layers the plan onboards onto the RTX (#421 Hy4: 0 uncapped vs
                # 11 at 262144), and that placement changes the expert numerics.
                if args.g9_pool_tokens is not None:
                    ref_pairs.append(("POOL_TOKENS", str(args.g9_pool_tokens)))
                    ref_pairs.append(("MAX_CONTEXT_TOKENS", str(g9_context_tokens(config, args.g9_pool_tokens))))
                ref_cmd, ref_stop, ref_env, ref_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=effective_config_path,
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=ref_pairs,
                    extra_env={"CUTEAFD_BENCH_NONCE_SEED": g9_seed},
                    ready_timeout_s=args.ready_timeout_s,
                )
                g9_arms.append(
                    ArmSpec(
                        stage="g9-prefix-host",
                        pair_index=0,
                        arm_id=f"g9-{safe_fmt}-chunk1-ref",
                        role="chunk1_ref",
                        label=(f"{spec.kv_key}={bms_fmt} fresh cold reference and device-only repeat"
                               if spec.canonical_family == "inkling2_mini" else
                               f"{spec.kv_key}={bms_fmt} chunk-1 cold reference (cache off)"),
                        kv_key=spec.kv_key,
                        kv_format=bms_fmt,
                        is_bms=True,
                        speculator="off",
                        decode_rows=KV_BMS_SEAL_ROWS,
                        host_cache_bytes="0",
                        nonce_seed=g9_seed,
                        config_path=effective_config_path,
                        launch_command=ref_cmd,
                        stop_command=ref_stop,
                        launch_env=ref_env,
                        expected_bms_owners=list(g9_req_owners),
                        forbidden_bms_owners=list(g9_forbid_owners),
                        fallback_cleanup_commands=ref_fb,
                    )
                )

            hc_pairs: list[tuple[str, str]] = [
                *_kv_launch_pairs(spec, bms_fmt),
                ("SPECULATOR", "off"),
                ("HOST_CACHE_BYTES", host_cache_bytes),
            ]
            if args.g9_pool_tokens is not None:
                hc_pairs.append(("POOL_TOKENS", str(args.g9_pool_tokens)))
                hc_pairs.append(("MAX_CONTEXT_TOKENS", str(g9_context_tokens(config, args.g9_pool_tokens))))
            if args.g9_prefix_entries is not None:
                hc_pairs.append(("PREFIX_CACHE_ENTRIES", str(args.g9_prefix_entries)))
            hc_cmd, hc_stop, hc_env, hc_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=effective_config_path,
                wip_slot=args.wip,
                topology=topology,
                set_pairs=hc_pairs,
                extra_env={"CUTEAFD_BENCH_NONCE_SEED": g9_seed},
                ready_timeout_s=args.ready_timeout_s,
            )
            g9_arms.append(
                ArmSpec(
                    stage="g9-prefix-host",
                    pair_index=0,
                    arm_id=f"g9-{safe_fmt}-hostcache",
                    role="candidate",
                    label=f"{spec.kv_key}={bms_fmt} HOST_CACHE_BYTES={host_cache_bytes}",
                    kv_key=spec.kv_key,
                    kv_format=bms_fmt,
                    is_bms=True,
                    speculator="off",
                    decode_rows=KV_BMS_SEAL_ROWS,
                    host_cache_bytes=host_cache_bytes,
                    nonce_seed=g9_seed,
                    config_path=effective_config_path,
                    launch_command=hc_cmd,
                    stop_command=hc_stop,
                    launch_env=hc_env,
                    expected_bms_owners=list(g9_req_owners),
                    forbidden_bms_owners=list(g9_forbid_owners),
                    fallback_cleanup_commands=hc_fb,
                )
            )

    g10_arms: list[ArmSpec] = []
    g10_golden_checks: list[GoldenBoundarySpec] = []
    # Fidelity-scored arms let the server write probe rows under the run's output directory.
    g10_dump_dir = str(g10_dump_root(session_id, env=env))
    g10_dump_pair = ("PROBE_DUMP_ROOT", g10_dump_dir)
    if "g10-fidelity-memory" in stages:
        g10_seed = derive_pair_seeds(nonce_seed, "g10", 1)[0]
        pair_seeds["g10-fidelity-memory"] = [g10_seed]
        base_pairs = [*_kv_launch_pairs(spec, baseline_format), ("SPECULATOR", "off"), g10_dump_pair]
        b_cmd, b_stop, b_env, b_fb = _make_launch_and_stop(
            repo_root=repo_root,
            config_path=effective_config_path,
            wip_slot=args.wip,
            topology=topology,
            set_pairs=base_pairs,
            extra_env={"CUTEAFD_BENCH_NONCE_SEED": g10_seed},
            ready_timeout_s=args.ready_timeout_s,
        )
        g10_arms.append(
            ArmSpec(
                stage="g10-fidelity-memory",
                pair_index=0,
                arm_id=f"g10-baseline-{baseline_format.replace(':', '_')}",
                role="baseline",
                label=f"{spec.kv_key}={baseline_format} (baseline fidelity + memory)",
                kv_key=spec.kv_key,
                kv_format=baseline_format,
                is_bms=False,
                speculator="off",
                decode_rows=None,
                host_cache_bytes=None,
                nonce_seed=g10_seed,
                config_path=effective_config_path,
                launch_command=b_cmd,
                stop_command=b_stop,
                launch_env=b_env,
                expected_bms_owners=[],
                forbidden_bms_owners=[RHT128_SIGN_TABLES_OWNER],
                fallback_cleanup_commands=b_fb,
            )
        )
        # One N=1 reference and one batch arm per golden format: every BMS format (gated), then
        # the optional non-BMS `--golden-control-format` (golden check only, never gated).
        golden_formats = [(fmt, False) for fmt in bms_formats]
        if golden_control_format is not None:
            golden_formats.append((golden_control_format, True))
        for golden_fmt, control in golden_formats:
            safe_fmt = golden_fmt.replace(":", "_")
            arm_id = f"g10-control-{safe_fmt}" if control else f"g10-bms-{safe_fmt}"
            owners, forbid_owners = expected_bms_owners_for_format(golden_fmt, is_bms=not control)
            batch_pairs = [
                *_kv_launch_pairs(spec, golden_fmt),
                ("SPECULATOR", "off"),
                ("DECODE_ROWS", str(KV_BMS_SEAL_ROWS)),
                g10_dump_pair,
            ]
            if not args.golden_command:
                if golden_reference == "matched":
                    # The batch arm's own launch, so only the request count differs.
                    n1_pairs = list(batch_pairs)
                    n1_label = "G10 N=1 golden ref, launched as the batch arm"
                else:
                    n1_pairs = [
                        *_kv_launch_pairs(spec, golden_fmt),
                        ("SPECULATOR", "off"),
                        ("DECODE_ROWS", str(KV_BMS_SEAL_ROWS)),
                        ("CONCURRENCY", "1"),
                        ("PREFIX_CACHE_ENTRIES", "0"),
                        ("PREFILL_PACKING", "exact"),
                    ]
                    if spec.supports_prefill_waves and not any(k == "PREFILL_WAVES" for k, _ in n1_pairs):
                        n1_pairs.append(("PREFILL_WAVES", "1"))
                    n1_label = "G10 N=1 packing-sensitivity probe (separate cold launch)"
                n1_cmd, n1_stop, n1_env, n1_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=effective_config_path,
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=n1_pairs,
                    extra_env={"CUTEAFD_BENCH_NONCE_SEED": g10_seed},
                    ready_timeout_s=args.ready_timeout_s,
                )
                g10_arms.append(
                    ArmSpec(
                        stage="g10-fidelity-memory",
                        pair_index=0,
                        arm_id=f"{arm_id}-n1-ref",
                        role="golden_n1_ref",
                        label=f"{spec.kv_key}={golden_fmt} ({n1_label}{', control' if control else ''})",
                        kv_key=spec.kv_key,
                        kv_format=golden_fmt,
                        is_bms=not control,
                        speculator="off",
                        decode_rows=KV_BMS_SEAL_ROWS,
                        host_cache_bytes=None,
                        nonce_seed=g10_seed,
                        config_path=effective_config_path,
                        launch_command=n1_cmd,
                        stop_command=n1_stop,
                        launch_env=n1_env,
                        expected_bms_owners=list(owners),
                        forbidden_bms_owners=list(forbid_owners),
                        fallback_cleanup_commands=n1_fb,
                        golden_control=control,
                    )
                )
            c_cmd, c_stop, c_env, c_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=effective_config_path,
                wip_slot=args.wip,
                topology=topology,
                set_pairs=batch_pairs,
                extra_env={"CUTEAFD_BENCH_NONCE_SEED": g10_seed},
                ready_timeout_s=args.ready_timeout_s,
            )
            g10_arms.append(
                ArmSpec(
                    stage="g10-fidelity-memory",
                    pair_index=0,
                    arm_id=arm_id,
                    role="golden_control" if control else "candidate",
                    label=(
                        f"{spec.kv_key}={golden_fmt} (N={golden_batch_n} batch golden control, not gated)"
                        if control
                        else f"{spec.kv_key}={golden_fmt} (BMS fidelity + memory + N={golden_batch_n} batch golden)"
                    ),
                    kv_key=spec.kv_key,
                    kv_format=golden_fmt,
                    is_bms=not control,
                    speculator="off",
                    decode_rows=KV_BMS_SEAL_ROWS,
                    host_cache_bytes=None,
                    nonce_seed=g10_seed,
                    config_path=effective_config_path,
                    launch_command=c_cmd,
                    stop_command=c_stop,
                    launch_env=c_env,
                    expected_bms_owners=list(owners),
                    forbidden_bms_owners=list(forbid_owners),
                    fallback_cleanup_commands=c_fb,
                    golden_control=control,
                )
            )
            for plen in golden_prompt_lens:
                if args.golden_command:
                    rendered = shlex.split(
                        args.golden_command.format(
                            prompt_len=plen,
                            bms_format=golden_fmt,
                            kv_flag=spec.golden_kv_flag,
                            family=spec.golden_family or spec.canonical_family,
                            wip_slot=args.wip,
                            config_path=effective_config_path,
                        )
                    )
                    g10_golden_checks.append(
                        GoldenBoundarySpec(
                            prompt_len=plen,
                            bms_format=golden_fmt,
                            command=rendered,
                            mode="command",
                            batch_n=golden_batch_n,
                        )
                    )
                else:
                    g10_golden_checks.append(
                        GoldenBoundarySpec(
                            prompt_len=plen,
                            bms_format=golden_fmt,
                            command=None,
                            mode="http-n1-vs-batch",
                            batch_n=golden_batch_n,
                            control=control,
                        )
                    )

    g11_arms: list[ArmSpec] = []
    if "g11-matched-ab" in stages:
        seeds = derive_pair_seeds(nonce_seed, "g11", args.repeats)
        pair_seeds["g11-matched-ab"] = seeds
        for pair_idx, pseed in enumerate(seeds):
            base_pairs = list(_kv_launch_pairs(spec, baseline_format))
            if g11_speculator is not None:
                base_pairs.append(("SPECULATOR", g11_speculator))
            base_pairs.append(("DECODE_ROWS", str(KV_BMS_SEAL_ROWS)))
            b_cmd, b_stop, b_env, b_fb = _make_launch_and_stop(
                repo_root=repo_root,
                config_path=effective_config_path,
                wip_slot=args.wip,
                topology=topology,
                set_pairs=base_pairs,
                extra_env={"CUTEAFD_BENCH_NONCE_SEED": pseed},
                ready_timeout_s=args.ready_timeout_s,
            )
            base_arm = ArmSpec(
                stage="g11-matched-ab",
                pair_index=pair_idx,
                arm_id=f"g11-p{pair_idx}-baseline",
                role="baseline",
                label=f"{spec.kv_key}={baseline_format}",
                kv_key=spec.kv_key,
                kv_format=baseline_format,
                is_bms=False,
                speculator=g11_speculator,
                decode_rows=KV_BMS_SEAL_ROWS,
                host_cache_bytes=None,
                nonce_seed=pseed,
                config_path=effective_config_path,
                launch_command=b_cmd,
                stop_command=b_stop,
                launch_env=b_env,
                expected_bms_owners=[],
                forbidden_bms_owners=[RHT128_SIGN_TABLES_OWNER],
                fallback_cleanup_commands=b_fb,
            )
            cand_arms: list[ArmSpec] = []
            for bms_fmt in bms_formats:
                safe_fmt = bms_fmt.replace(":", "_")
                cand_pairs = list(_kv_launch_pairs(spec, bms_fmt))
                if g11_speculator is not None:
                    cand_pairs.append(("SPECULATOR", g11_speculator))
                cand_pairs.append(("DECODE_ROWS", str(KV_BMS_SEAL_ROWS)))
                c_cmd, c_stop, c_env, c_fb = _make_launch_and_stop(
                    repo_root=repo_root,
                    config_path=effective_config_path,
                    wip_slot=args.wip,
                    topology=topology,
                    set_pairs=cand_pairs,
                    extra_env={"CUTEAFD_BENCH_NONCE_SEED": pseed},
                    ready_timeout_s=args.ready_timeout_s,
                )
                cand_req_owners, cand_forbid_owners = expected_bms_owners_for_format(bms_fmt, is_bms=True)
                cand_arms.append(
                    ArmSpec(
                        stage="g11-matched-ab",
                        pair_index=pair_idx,
                        arm_id=f"g11-p{pair_idx}-bms-{safe_fmt}",
                        role="candidate",
                        label=f"{spec.kv_key}={bms_fmt}",
                        kv_key=spec.kv_key,
                        kv_format=bms_fmt,
                        is_bms=True,
                        speculator=g11_speculator,
                        decode_rows=KV_BMS_SEAL_ROWS,
                        host_cache_bytes=None,
                        nonce_seed=pseed,
                        config_path=effective_config_path,
                        launch_command=c_cmd,
                        stop_command=c_stop,
                        launch_env=c_env,
                        expected_bms_owners=list(cand_req_owners),
                        forbidden_bms_owners=list(cand_forbid_owners),
                        fallback_cleanup_commands=c_fb,
                    )
                )
            if interleave and pair_idx % 2 == 1:
                g11_arms.extend(cand_arms)
                g11_arms.append(base_arm)
            else:
                g11_arms.append(base_arm)
                g11_arms.extend(cand_arms)

    inferred_locks = infer_required_locks(topology, spec)
    required_locks = compute_required_locks(topology, spec, args.locks)
    self_argv = build_lease_self_argv(
        args,
        family=spec.family,
        config_path=config_path,
        bms_formats=bms_formats,
        baseline_format=baseline_format,
        host_role=host_role_prov.host_role,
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
    return BmsQualPlan(
        schema_version=SCHEMA_VERSION,
        session_id=session_id,
        git_sha=git_sha,
        git_dirty=git_dirty,
        family=spec.family,
        family_spec=spec,
        baseline_format=baseline_format,
        bms_formats=bms_formats,
        wip_slot=args.wip,
        stages=stages,
        host_role_provenance=host_role_prov,
        repeats=args.repeats,
        interleave=interleave,
        nonce_seed=nonce_seed,
        pair_seeds=pair_seeds,
        batch_widths=batch_widths,
        golden_prompt_lens=golden_prompt_lens,
        fidelity_tier=args.fidelity_tier,
        topology=topology,
        required_locks=required_locks,
        lease_command=lease_command,
        output_dir=str(args.output_dir),
        memory_endpoint=args.memory_endpoint,
        g8_arms=g8_arms,
        g8_refusal_checks=g8_refusal_checks,
        g9_arms=g9_arms,
        g10_arms=g10_arms,
        g10_golden_checks=g10_golden_checks,
        g11_arms=g11_arms,
        effective_config_path=effective_config_path,
        effective_config_text=effective_config_text,
        inferred_locks=inferred_locks,
        golden_batch_n=golden_batch_n,
        max_tokens=args.max_tokens,
        g8_prompt_count=args.g8_prompts,
        mini_g8_role_receipt=getattr(args, "mini_g8_role_receipt", None),
        mini_g9_role_receipt=getattr(args, "mini_g9_role_receipt", None),
        g9_prefix_chars=args.g9_prefix_chars,
        g9_eviction_fillers=args.g9_eviction_fillers,
        g9_filler_chars=args.g9_filler_chars,
        g9_pool_tokens=args.g9_pool_tokens,
        g9_prefix_entries=args.g9_prefix_entries,
        g9_use_chunk1_ref=use_chunk1_ref,
        g11_prompt_count=args.g11_prompts,
        cuteafd_bin=args.cuteafd_bin,
        g10_dump_root=g10_dump_dir,
        fidelity_baseline_json=fidelity_baseline_json,
        fidelity_candidate_json_map=fidelity_candidate_json_map,
        strict_like_for_like=bool(args.strict_like_for_like),
        ready_timeout_s=args.ready_timeout_s,
        request_timeout_s=args.request_timeout_s,
        max_throttle_fraction=args.max_throttle_fraction,
        strict_zero_power_cap=bool(args.strict_zero_power_cap),
        max_host_load_ratio=args.max_host_load_ratio,
        memory_leak_tolerance_bytes=args.memory_leak_tolerance_bytes,
        golden_reference=golden_reference,
        golden_control_format=golden_control_format,
        allow_rotated_bms=allow_rotated_bms,
        boundary_reasoning_effort=boundary_reasoning_effort,
    )


# ---------------------------------------------------------------------------
# Pure verification & analytics helpers
# ---------------------------------------------------------------------------


def build_greedy_prompts(pair_seed: str, stage: str, count: int) -> list[dict[str, str]]:
    """Generates deterministic greedy prompts carrying explicit pair-seed nonces."""
    prompts: list[dict[str, str]] = []
    for idx in range(count):
        base_id, template = GREEDY_PROMPT_TEMPLATES[idx % len(GREEDY_PROMPT_TEMPLATES)]
        prompt_id = f"{base_id}_{idx}"
        nonce = hashlib.sha256(f"{pair_seed}:{stage}:{idx}:{base_id}".encode("utf-8")).hexdigest()[:16]
        text = f"[bms-qual:{nonce}] {template}"
        prompts.append(
            {
                "id": prompt_id,
                "nonce": nonce,
                "prompt": text,
                "prompt_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            }
        )
    return prompts


def build_g9_filler(pair_seed: str, idx: int, chars: int) -> dict[str, Any]:
    """Builds G9 eviction filler `idx`: a deterministic, unshared `chars`-character prompt."""
    fnonce = hashlib.sha256(f"{pair_seed}:g9:filler:{idx}".encode("utf-8")).hexdigest()[:16]
    fblocks = [f"[g9-bms-filler-{idx}:{fnonce}] Cold eviction stream #{idx}.\n"]
    fsec = 1000 * (idx + 1)
    while sum(len(b) for b in fblocks) < chars:
        fblocks.append(
            f"Block {fsec} ({fnonce}): unshared token sequence {fsec} for BMS page pool "
            f"eviction and host offload pressure round {idx}."
        )
        fsec += 1
    fsystem = "\n\n".join(fblocks)[:chars]
    fmessages = [
        {"role": "system", "content": fsystem},
        {"role": "user", "content": f"Acknowledge cold BMS filler #{idx} ({fnonce}) in one sentence."},
    ]
    return {
        "id": f"filler_{idx}",
        "nonce": fnonce,
        "messages": fmessages,
        "prompt_sha256": hashlib.sha256(json.dumps(fmessages, sort_keys=True).encode("utf-8")).hexdigest(),
    }


def build_g9_workload(pair_seed: str, prefix_chars: int, eviction_fillers: int) -> dict[str, Any]:
    """Builds a deterministic long target prefix + distinct eviction filler prompts for G9."""
    target_nonce = hashlib.sha256(f"{pair_seed}:g9:target".encode("utf-8")).hexdigest()[:16]
    blocks: list[str] = [f"[g9-bms-target:{target_nonce}] Design B BMS Prefix & Host-Offload Specification.\n"]
    section = 1
    while sum(len(b) for b in blocks) < prefix_chars:
        for para in G9_DOC_PARAGRAPHS:
            blocks.append(para.format(idx=section))
        section += 1
    system_text = "\n\n".join(blocks)[:prefix_chars]
    user_text = (
        "Based strictly on the BMS specification above, summarize the four core invariants "
        "(Block-Mean Sealing, Open-Page Marks, Host Offload Round-Trip, Conservation Accounting) "
        "in four numbered sentences."
    )
    target_messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    target_hash = hashlib.sha256(json.dumps(target_messages, sort_keys=True).encode("utf-8")).hexdigest()

    fillers = [build_g9_filler(pair_seed, idx, prefix_chars) for idx in range(eviction_fillers)]
    return {
        "target": {
            "id": "target_prefix",
            "nonce": target_nonce,
            "messages": target_messages,
            "prompt_sha256": target_hash,
        },
        "fillers": fillers,
    }


_BOUNDARY_SINGLE_TOKEN_WORDS: tuple[str, ...] = (
    "the",
    "of",
    "to",
    "in",
    "for",
    "on",
    "with",
    "at",
    "by",
    "from",
)


def build_boundary_prompt(seed: str, prompt_len: int, *, filler_tokens: int | None = None) -> dict[str, Any]:
    """Builds a deterministic prompt targeting an exact R2 prefill boundary (64/65/128/8192)."""
    nonce = hashlib.sha256(f"{seed}:boundary:{prompt_len}".encode("utf-8")).hexdigest()[:12]
    header = f"[bms-boundary-{prompt_len}:{nonce}]"
    suffix = "summarize."
    if prompt_len <= 1 and filler_tokens is None:
        prompt_text = header
        used_filler = 0
    else:
        used_filler = max(0, (prompt_len - 2) if filler_tokens is None else int(filler_tokens))
        words = _BOUNDARY_SINGLE_TOKEN_WORDS
        nwords = len(words)
        tokens = [words[i % nwords] for i in range(used_filler)]
        prompt_text = " ".join([header, *tokens, suffix]) if tokens else f"{header} {suffix}"
    return {
        "id": f"boundary_{prompt_len}",
        "prompt_len": prompt_len,
        "filler_tokens": used_filler,
        "nonce": nonce,
        "prompt": prompt_text,
        "prompt_sha256": hashlib.sha256(prompt_text.encode("utf-8")).hexdigest(),
    }


def calibrate_boundary_prompt(
    client: ServeHttpClient,
    served_model: str,
    seed: str,
    prompt_len: int,
    *,
    max_calibration_steps: int = 16,
    reasoning_effort: str | None = None,
) -> tuple[dict[str, Any], bool, int, int]:
    """Finds a deterministic prompt whose server-reported `usage.prompt_tokens` equals `prompt_len`.

    Returns `(prompt_spec, matched_exact, observed_prompt_tokens, attempts)`. Fails closed cleanly
    (returning `matched_exact=False`) if the tokenizer/server cannot hit exact `prompt_len`.
    """
    lo = 0
    hi: int | None = None
    cur_filler = max(0, prompt_len - 2) if prompt_len > 1 else 0
    seen: dict[int, int] = {}
    last_bp = build_boundary_prompt(seed, prompt_len, filler_tokens=cur_filler)
    last_pt = 0
    attempts = 0

    for _ in range(max(1, max_calibration_steps)):
        bp = build_boundary_prompt(seed, prompt_len, filler_tokens=cur_filler)
        chat_kwargs: dict[str, Any] = {}
        if reasoning_effort is not None:
            chat_kwargs["reasoning_effort"] = reasoning_effort
        reply = client.chat_completion_greedy(
            model=served_model,
            messages=[{"role": "user", "content": bp["prompt"]}],
            max_tokens=1,
            **chat_kwargs,
        )
        attempts += 1
        actual_pt = int(reply["prompt_tokens"])
        last_bp = bp
        last_pt = actual_pt
        seen[cur_filler] = actual_pt
        if actual_pt == prompt_len:
            return bp, True, actual_pt, attempts

        if actual_pt > prompt_len:
            hi = cur_filler - 1
            if hi < lo:
                break
            if lo in seen and seen[lo] == actual_pt:
                break
            next_filler = max(lo, cur_filler - (actual_pt - prompt_len))
            if next_filler == cur_filler or next_filler in seen:
                next_filler = (lo + hi) // 2
        else:
            prev_lo = lo
            lo = cur_filler + 1
            if hi is not None and lo > hi:
                break
            # Detect non-responsive / constant prompt_tokens server early.
            if any(f < cur_filler and pt == actual_pt for f, pt in seen.items()):
                break
            if hi is not None:
                next_filler = (lo + hi) // 2
            else:
                step = max(1, prompt_len - actual_pt)
                next_filler = cur_filler + step
                if next_filler > max(prompt_len * 8, 65536):
                    break
            if next_filler == cur_filler and prev_lo == cur_filler:
                break

        if next_filler in seen or next_filler < 0:
            break
        cur_filler = next_filler

    return last_bp, False, last_pt, attempts


# Slack above the measured template floor. A boundary prompt's header differs from the floor
# probe's in its length digits and in its nonce, which also hashes the prompt length, so its token
# count can differ by a few. A heuristic: the two-arm checks still require the exact length, so a
# miss fails the check, never passes it.
GOLDEN_FLOOR_SLACK_TOKENS = 8


class GoldenBoundaryUnreachable(ValueError):
    """A requested golden length outside the short classes sits below the template's floor."""


def measure_boundary_prompt_floor(
    client: ServeHttpClient,
    served_model: str,
    seed: str,
    prompt_len: int,
    *,
    reasoning_effort: str | None = None,
) -> int:
    """The fewest prompt tokens a boundary prompt renders to on the served chat template: the
    prompt with no filler, as `usage.prompt_tokens` reports it."""
    bp = build_boundary_prompt(seed, prompt_len, filler_tokens=0)
    chat_kwargs: dict[str, Any] = {}
    if reasoning_effort is not None:
        chat_kwargs["reasoning_effort"] = reasoning_effort
    reply = client.chat_completion_greedy(
        model=served_model,
        messages=[{"role": "user", "content": bp["prompt"]}],
        max_tokens=1,
        **chat_kwargs,
    )
    return int(reply["prompt_tokens"])


def template_aware_boundaries(
    requested: Sequence[int],
    floor_tokens: int,
    *,
    page_rows: int = KV_BMS_SEAL_ROWS,
    slack: int = GOLDEN_FLOOR_SLACK_TOKENS,
) -> dict[int, int]:
    """Maps each requested golden prompt length to the one the check runs at.

    A template's fixed prefix can put even the shortest prompt past the short boundary classes
    (MiniMax renders 206+ tokens, #416). The short classes are the requested lengths of at most
    two pages (page end, page end + 1, the next page end: 64/65/128); when the smallest of them is
    below `floor_tokens + slack` they move together by whole pages to the first page boundary at
    or above it. Longer lengths are explicit context targets and never move: one below that
    minimum fails closed (`GoldenBoundaryUnreachable`), never runs as other coverage. A family
    whose minimum allows the short lengths keeps them."""
    chosen = {n: n for n in requested}
    short = [n for n in requested if n <= 2 * page_rows]
    need = floor_tokens + slack
    unreachable = sorted(n for n in requested if n > 2 * page_rows and n < need)
    if unreachable:
        raise GoldenBoundaryUnreachable(
            f"golden prompt length(s) {unreachable} unreachable under this template: its shortest "
            f"rendered prompt is {floor_tokens} tokens (+{slack} slack), and only the short boundary "
            f"classes (<= {2 * page_rows} tokens) move above it"
        )
    if short and min(short) < need:
        shift = -(-(need - min(short)) // page_rows) * page_rows
        chosen.update({n: n + shift for n in short})
    if len(set(chosen.values())) != len(chosen):
        raise ValueError(f"template-aware golden lengths collide: {chosen} (floor {floor_tokens})")
    return chosen


def evaluate_golden_boundary_check(
    *,
    target_prompt_len: int,
    n1_record: Mapping[str, Any],
    batch_record: Mapping[str, Any],
    n1_mode: Mapping[str, Any],
    batch_mode: Mapping[str, Any],
    intra_batch_diverged: bool = False,
) -> dict[str, Any]:
    """Validates a G10 golden `N=1` vs `N > 1` boundary check with strict exact `prompt_tokens`."""
    violations: list[str] = []

    n1_width = n1_mode.get("width")
    batch_width = batch_mode.get("width")
    n1_arm = n1_mode.get("arm_id")
    batch_arm = batch_mode.get("arm_id")
    if (
        dict(n1_mode) == dict(batch_mode)
        or n1_width != 1
        or not (isinstance(batch_width, int) and not isinstance(batch_width, bool) and batch_width >= 2)
        or (n1_arm is not None and batch_arm is not None and n1_arm == batch_arm and n1_mode.get("mode") == batch_mode.get("mode"))
    ):
        violations.append(
            f"identical_or_non_batched_golden_mode(n1={dict(n1_mode)}, batch={dict(batch_mode)})"
        )

    n1_pt = n1_record.get("prompt_tokens")
    batch_pt = batch_record.get("prompt_tokens")
    if not (isinstance(n1_pt, int) and not isinstance(n1_pt, bool) and n1_pt == target_prompt_len):
        violations.append(f"n1_prompt_tokens_mismatch(expected={target_prompt_len},got={n1_pt!r})")
    if not (isinstance(batch_pt, int) and not isinstance(batch_pt, bool) and batch_pt == target_prompt_len):
        violations.append(f"batch_prompt_tokens_mismatch(expected={target_prompt_len},got={batch_pt!r})")

    if intra_batch_diverged:
        violations.append("intra_batch_diverged")

    cmp_res = compare_greedy_outputs([n1_record], [batch_record])
    if not cmp_res["text_exact"]:
        violations.append(f"n1_vs_batch_output_mismatch({cmp_res.get('confound_reason')})")

    return {
        "target_prompt_len": target_prompt_len,
        "n1_prompt_tokens": n1_pt,
        "batch_prompt_tokens": batch_pt,
        "n1_mode": dict(n1_mode),
        "batch_mode": dict(batch_mode),
        "intra_batch_diverged": bool(intra_batch_diverged),
        "comparison": cmp_res,
        "violations": violations,
        "passed": len(violations) == 0,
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
            "like_for_like": False,
            "confounded": True,
            "confound_reason": "no_prompts_recorded",
            "prompt_mismatches": [],
            "output_mismatches": [],
        }

    for pid in all_ids:
        if pid not in base_by_id or pid not in cand_by_id:
            prompt_mismatches.append(
                {
                    "id": pid,
                    "reason": "missing_in_arm",
                    "in_baseline": pid in base_by_id,
                    "in_candidate": pid in cand_by_id,
                }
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
        "like_for_like": text_exact,
        "confounded": not text_exact,
        "confound_reason": confound_reason,
        "prompt_mismatches": prompt_mismatches,
        "output_mismatches": output_mismatches,
    }


def _is_nonneg_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _parse_single_verdict_obj(obj: Any, *, label: str) -> dict[str, Any]:
    """Strictly validates one `fidelity.rs::Verdict` JSON object (generated rows ONLY)."""
    if not isinstance(obj, Mapping):
        raise ValueError(
            f"{label}: missing generated-row fidelity.rs verdict() object "
            "(refusing all-rows or context-row substitution)"
        )
    if "pass" not in obj or not isinstance(obj["pass"], bool):
        raise ValueError(f"{label}: verdict missing strict boolean 'pass' field")

    policy = obj.get("scoring_policy")
    if policy is not None and (not isinstance(policy, str) or policy not in VALID_SCORING_POLICIES):
        raise ValueError(f"{label}: unrecognized scoring_policy {policy!r}")

    generated = obj.get("generated")
    if not isinstance(generated, Mapping):
        raise ValueError(
            f"{label}: verdict missing 'generated' Fidelity block "
            "(refusing all-rows score or context-row substitution)"
        )

    positions = generated.get("positions")
    if not isinstance(positions, int) or isinstance(positions, bool) or positions <= 0:
        raise ValueError(f"{label}: generated-row verdict must have positions > 0, got {positions!r}")

    top1 = generated.get("top1")
    kl = generated.get("kl")
    if not _is_finite_number(top1) or not _is_finite_number(kl):
        raise ValueError(f"{label}: generated-row verdict requires finite top1 and kl (got top1={top1!r}, kl={kl!r})")

    top1_min = obj.get("top1_min")
    kl_max = obj.get("kl_max")
    if not _is_finite_number(top1_min) or not _is_finite_number(kl_max):
        raise ValueError(f"{label}: verdict missing finite tier bars top1_min/kl_max")

    reasons = obj.get("reasons")
    if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
        raise ValueError(f"{label}: verdict missing list[str] 'reasons'")

    # Enforce consistency: a pass=True verdict with non-empty failure reasons is malformed.
    if obj["pass"] and reasons:
        raise ValueError(f"{label}: malformed verdict reports pass=True with non-empty reasons={reasons}")

    nll = generated.get("nll")
    ref_nll = generated.get("ref_nll")
    top3 = generated.get("top3_contained")
    conf_top1 = generated.get("confident_top1")

    return {
        "pass": obj["pass"],
        "scoring_policy": policy or "calibrated-generated",
        "active_tier": obj.get("active_tier"),
        "label": obj.get("label"),
        "top1_min": float(top1_min),
        "kl_max": float(kl_max),
        "reasons": list(reasons),
        "generated": {
            "positions": int(positions),
            "top1": float(top1),
            "kl": float(kl),
            "nll": float(nll) if _is_finite_number(nll) else None,
            "ref_nll": float(ref_nll) if _is_finite_number(ref_nll) else None,
            "top3_contained": float(top3) if _is_finite_number(top3) else None,
            "confident_top1": float(conf_top1) if _is_finite_number(conf_top1) else None,
        },
        # Context rows are explicitly NOT gated (AGENTS.md).
        "context_gated": False,
        "all_rows_gated": False,
    }


def parse_generated_row_verdict(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Parses `fidelity.rs` `verdict()` output strictly from generated rows ONLY.

    Refuses raw all-rows `score` envelopes (without `verdict`) and refuses context-only payloads.
    When both `verdict` (decode) and `prefill_verdict` (prefill) are present, BOTH must pass.
    """
    if not isinstance(payload, Mapping):
        raise ValueError("fidelity payload must be a JSON object")

    # Case 1: envelope containing `verdict` (e.g. `cuteafd fidelity run --tier standard`,
    # `panels/fidelity.rs::record`, `baseline.rs::fidelity`, `minimax_golden_report`).
    if "verdict" in payload and payload["verdict"] is not None:
        decode_v = _parse_single_verdict_obj(payload["verdict"], label="decode_verdict")
        prefill_v: dict[str, Any] | None = None
        if "prefill_verdict" in payload and payload["prefill_verdict"] is not None:
            prefill_v = _parse_single_verdict_obj(payload["prefill_verdict"], label="prefill_verdict")
        passed = decode_v["pass"] and (prefill_v["pass"] if prefill_v is not None else True)
        return {
            "pass": passed,
            "gated_rows": "generated_only",
            "decode_verdict": decode_v,
            "prefill_verdict": prefill_v,
        }

    # Case 2: direct `fidelity.rs::Verdict` object (must have `generated`, `top1_min`, `kl_max`, `pass`, `reasons`).
    if "generated" in payload and "pass" in payload and "top1_min" in payload and "kl_max" in payload:
        decode_v = _parse_single_verdict_obj(payload, label="verdict")
        return {
            "pass": decode_v["pass"],
            "gated_rows": "generated_only",
            "decode_verdict": decode_v,
            "prefill_verdict": None,
        }

    # Fail closed on all-rows `score` / context-only payloads so they NEVER masquerade as `verdict()`.
    if "score" in payload or "context" in payload:
        raise ValueError(
            "fidelity payload lacks generated-row fidelity.rs verdict(); refusing all-rows `score` "
            "or `context`-row substitution (AGENTS.md)"
        )
    raise ValueError("fidelity payload missing generated-row fidelity.rs verdict()")


def _extract_fidelity_setting(payload: Mapping[str, Any], names: Sequence[str]) -> str | None:
    """Extracts a string metadata field across top-level, server, metadata, and CuteAFD Run.settings shapes."""
    lower_names = {n.lower() for n in names}
    for container in (
        payload,
        payload.get("metadata"),
        payload.get("arm_metadata"),
        payload.get("server"),
        payload.get("settings"),
    ):
        if not isinstance(container, Mapping):
            continue
        for k, v in container.items():
            if isinstance(k, str) and k.lower() in lower_names and isinstance(v, str) and v.strip():
                return v.strip()
        nested = container.get("settings")
        if isinstance(nested, list):
            for entry in nested:
                if not isinstance(entry, Mapping):
                    continue
                ename = entry.get("name")
                eval_v = entry.get("value")
                if isinstance(ename, str) and ename.lower() in lower_names and isinstance(eval_v, str) and eval_v.strip():
                    return eval_v.strip()
    return None


def validate_fidelity_artifact_metadata(
    payload: Mapping[str, Any],
    *,
    expected_kv_format: str,
    expected_kv_key: str,
    expected_model_id: str,
    expected_model_revision: str,
    expected_tier: str,
    strict_required: bool = True,
    source_label: str = "fidelity artifact",
) -> dict[str, Any]:
    """Validates recorded `kv_format`/`format`, `model`/`revision`, and `tier` against the qualified arm.

    A `cuteafd bench fidelity run` artifact records each scored run's server identity under
    `<decode|prefill>.settings` (the CuteAFD Run.settings shape), and its top-level `revision` is
    the reference dataset's (`dataset.revision`), not the served checkpoint's. Such artifacts are
    checked per run section; every section must match the arm.
    """
    kv_lower = expected_kv_key.lower()
    kv_dash = kv_lower.replace("_", "-")
    format_names = ("kv_format", "kv-format", "format", expected_kv_key, kv_lower, kv_dash)
    recorded_tier = _extract_fidelity_setting(payload, ("tier",))
    runs = _fidelity_run_sections(payload)
    errors: list[str] = []
    if runs is None:
        identities = [("", _recorded_fidelity_identity(payload, format_names, revision_keys=("revision", "model_revision")))]
    else:
        identities = []
        for name, run in runs:
            if run is None:
                errors.append(f"{name}: scored run records no settings (model, snapshot, KV format)")
            else:
                identities.append(
                    (f"{name}: ", _recorded_fidelity_identity(run, format_names, revision_keys=("model_revision",)))
                )

    # A fidelity-run artifact always records its runs' identity: a missing field there fails.
    strict_identity = strict_required or runs is not None
    for prefix, (recorded_format, recorded_model, recorded_revision) in identities:
        _check_fidelity_identity(
            errors,
            prefix,
            recorded_format=recorded_format,
            recorded_model=recorded_model,
            recorded_revision=recorded_revision,
            expected_kv_format=expected_kv_format,
            expected_kv_key=expected_kv_key,
            expected_model_id=expected_model_id,
            expected_model_revision=expected_model_revision,
            strict_required=strict_identity,
        )
    allowed_tiers = {
        "standard": {"standard", "standard-v2"},
        "quick": {"quick"},
        "full": {"full"},
    }.get(expected_tier.strip().lower(), {expected_tier.strip().lower()})
    if recorded_tier is None:
        if strict_required:
            errors.append(f"missing tier metadata (expected {expected_tier!r})")
    elif recorded_tier.lower() not in allowed_tiers:
        errors.append(
            f"tier mismatch: artifact records {recorded_tier!r}, expected {expected_tier!r} (allowed={sorted(allowed_tiers)})"
        )

    if errors:
        raise ValueError(f"{source_label} metadata validation failed: {'; '.join(errors)}")

    recorded_format, recorded_model, recorded_revision = identities[0][1]
    return {
        "kv_format": recorded_format,
        "model": recorded_model,
        "revision": recorded_revision,
        "tier": recorded_tier,
        "runs": [name for name, _run in runs] if runs is not None else [],
    }


FIDELITY_RUN_SECTIONS = ("decode", "prefill")


def _fidelity_run_sections(payload: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any] | None]] | None:
    """Every scored run of a `cuteafd bench fidelity run` artifact with its settings
    (`<section>.settings`; None when absent or malformed), in section order; None for a legacy
    flat artifact (no `dataset`, `decode` or `prefill` envelope). Decode is always scored (the
    top-level `verdict`); prefill when the artifact carries a `prefill` run or `prefill_verdict`."""
    if not any(key in payload for key in ("dataset", *FIDELITY_RUN_SECTIONS)):
        return None
    scored = ["decode"] + (["prefill"] if ("prefill" in payload or "prefill_verdict" in payload) else [])
    out: list[tuple[str, Mapping[str, Any] | None]] = []
    for name in scored:
        section = payload.get(name)
        settings = section.get("settings") if isinstance(section, Mapping) else None
        out.append((name, settings if isinstance(settings, Mapping) and settings else None))
    return out


def _recorded_fidelity_identity(
    container: Mapping[str, Any],
    format_names: Sequence[str],
    *,
    revision_keys: Sequence[str],
) -> tuple[str | None, str | None, str | None]:
    """(kv format, model, model revision) one container records; the revision falls back to the
    HF snapshot directory name."""
    recorded_format = _extract_fidelity_setting(container, format_names)
    recorded_model = _extract_fidelity_setting(container, ("model", "model_id", "checkpoint"))
    recorded_revision = _extract_fidelity_setting(container, revision_keys)
    if recorded_revision is None:
        snapshot = _extract_fidelity_setting(container, ("snapshot",))
        if snapshot and "/snapshots/" in snapshot:
            tail = snapshot.rsplit("/snapshots/", 1)[1].strip("/").split("/", 1)[0]
            if tail:
                recorded_revision = tail
    return recorded_format, recorded_model, recorded_revision


def _check_fidelity_identity(
    errors: list[str],
    prefix: str,
    *,
    recorded_format: str | None,
    recorded_model: str | None,
    recorded_revision: str | None,
    expected_kv_format: str,
    expected_kv_key: str,
    expected_model_id: str,
    expected_model_revision: str,
    strict_required: bool,
) -> None:
    if recorded_format is None:
        if strict_required:
            errors.append(
                f"{prefix}missing kv_format/format metadata (expected {expected_kv_format!r} / {expected_kv_key})"
            )
    elif recorded_format.lower() != expected_kv_format.strip().lower():
        errors.append(
            f"{prefix}kv_format mismatch: artifact records {recorded_format!r}, expected {expected_kv_format!r}"
        )

    if recorded_model is None:
        if strict_required:
            errors.append(f"{prefix}missing model/checkpoint metadata (expected {expected_model_id!r})")
    elif recorded_model != expected_model_id.strip():
        errors.append(f"{prefix}model mismatch: artifact records {recorded_model!r}, expected {expected_model_id!r}")

    if expected_model_revision.strip():
        if recorded_revision is None:
            if strict_required:
                errors.append(
                    f"{prefix}missing revision/model_revision metadata (topology pins {expected_model_revision!r})"
                )
        elif recorded_revision != expected_model_revision.strip():
            errors.append(
                f"{prefix}revision mismatch: artifact records {recorded_revision!r}, expected {expected_model_revision!r}"
            )


def compare_generated_fidelity(
    baseline_verdict: Mapping[str, Any],
    candidate_verdict: Mapping[str, Any],
) -> dict[str, Any]:
    """Compares candidate BMS generated-row fidelity verdict against family baseline generated-row verdict."""
    b_gen = baseline_verdict["decode_verdict"]["generated"]
    c_gen = candidate_verdict["decode_verdict"]["generated"]
    out: dict[str, Any] = {
        "gated_rows": "generated_only",
        "baseline_pass": bool(baseline_verdict["pass"]),
        "candidate_pass": bool(candidate_verdict["pass"]),
        "decode_top1_delta": round(c_gen["top1"] - b_gen["top1"], 6),
        "decode_kl_delta": round(c_gen["kl"] - b_gen["kl"], 6),
        "decode_nll_delta": (
            round(c_gen["nll"] - b_gen["nll"], 6)
            if c_gen.get("nll") is not None and b_gen.get("nll") is not None
            else None
        ),
        "baseline_decode_generated": dict(b_gen),
        "candidate_decode_generated": dict(c_gen),
    }
    b_pf = baseline_verdict.get("prefill_verdict")
    c_pf = candidate_verdict.get("prefill_verdict")
    if isinstance(b_pf, Mapping) and isinstance(c_pf, Mapping):
        bg = b_pf["generated"]
        cg = c_pf["generated"]
        out["prefill_top1_delta"] = round(cg["top1"] - bg["top1"], 6)
        out["prefill_kl_delta"] = round(cg["kl"] - bg["kl"], 6)
    return out


def _extract_memory_stages(payload: Mapping[str, Any]) -> tuple[list[tuple[str, list[dict[str, Any]]]], str]:
    """Normalizes `/v1/memory`, `/v1/stats` (`memory_reconciliation`), and `/console/memory` payloads."""
    if not isinstance(payload, Mapping):
        return [], "invalid_payload"

    stats_obj = payload.get("stats")
    if isinstance(stats_obj, Mapping) and isinstance(stats_obj.get("memory_reconciliation"), Mapping):
        payload = stats_obj

    mr = payload.get("memory_reconciliation")
    if isinstance(mr, Mapping):
        stages: list[tuple[str, list[dict[str, Any]]]] = []
        for stage_key in ("ready", "first_request"):
            stage = mr.get(stage_key)
            if isinstance(stage, Mapping) and isinstance(stage.get("devices"), list) and stage["devices"]:
                stages.append((stage_key, [d for d in stage["devices"] if isinstance(d, Mapping)]))
        if stages:
            return stages, "memory_reconciliation"
        return [], "memory_reconciliation.empty"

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


def _collect_device_allocations(device_row: Mapping[str, Any]) -> list[tuple[str, int]]:
    """Extracts all named allocation `(owner/scope, bytes)` entries for one device row."""
    entries: list[tuple[str, int]] = []

    prov = device_row.get("provenance")
    if isinstance(prov, Mapping):
        ledger = prov.get("owner_ledger")
        if isinstance(ledger, Mapping):
            for section_key in ("runtime", "kv", "workspace", "reserve"):
                sec = ledger.get(section_key)
                if isinstance(sec, Mapping):
                    detail = sec.get("detail")
                    if isinstance(detail, Mapping) and isinstance(detail.get("allocations"), list):
                        for alloc in detail["allocations"]:
                            if isinstance(alloc, Mapping):
                                scope = alloc.get("scope") or alloc.get("owner") or alloc.get("name")
                                nbytes = alloc.get("bytes")
                                if isinstance(scope, str) and _is_nonneg_int(nbytes):
                                    entries.append((scope, int(nbytes)))
            if isinstance(ledger.get("allocations"), list):
                for alloc in ledger["allocations"]:
                    if isinstance(alloc, Mapping):
                        scope = alloc.get("scope") or alloc.get("owner") or alloc.get("name")
                        nbytes = alloc.get("bytes")
                        if isinstance(scope, str) and _is_nonneg_int(nbytes):
                            entries.append((scope, int(nbytes)))

    direct_allocs = device_row.get("allocations")
    if isinstance(direct_allocs, list):
        for alloc in direct_allocs:
            if isinstance(alloc, Mapping):
                scope = alloc.get("scope") or alloc.get("owner") or alloc.get("name")
                nbytes = alloc.get("bytes")
                if isinstance(scope, str) and _is_nonneg_int(nbytes):
                    entries.append((scope, int(nbytes)))

    owners_obj = device_row.get("owners")
    if isinstance(owners_obj, Mapping):
        components = owners_obj.get("components")
        if isinstance(components, list):
            for comp in components:
                if isinstance(comp, Mapping):
                    scope = comp.get("name") or comp.get("owner") or comp.get("scope")
                    nbytes = comp.get("bytes")
                    if isinstance(scope, str) and _is_nonneg_int(nbytes):
                        entries.append((scope, int(nbytes)))

    return entries


def _is_bms_owner_name(name: str) -> bool:
    low = name.strip().lower()
    return low.startswith("kv bms") or "/bms-" in low or low in KNOWN_BMS_OWNERS


def audit_bms_memory_ledger(
    payload: Mapping[str, Any],
    *,
    require_bms_owners: Sequence[str] = (),
    forbid_bms_owners: Sequence[str] = (),
) -> dict[str, Any]:
    """Validates `other_bytes == 0` across every device & stage and single-counted BMS owners."""
    stages, source = _extract_memory_stages(payload)
    violations: list[str] = []
    device_other_bytes: dict[str, int | None] = {}
    device_kv_bytes: dict[str, int] = {}
    bms_owners_by_device: dict[str, dict[str, list[int]]] = {}
    bms_owners_by_stage: dict[str, list[tuple[str, dict[str, list[int]]]]] = {}

    if not stages:
        violations.append(f"memory ledger has no device rows (source={source})")
        return {
            "ok": False,
            "source": source,
            "devices_checked": 0,
            "other_bytes_total": None,
            "kv_bytes_total": 0,
            "bms_staging_bytes_total": 0,
            "device_other_bytes": {},
            "device_kv_bytes": {},
            "bms_owners": {},
            "pinned_tracked_bytes": None,
            "violations": violations,
        }

    total_other = 0
    devices_checked = 0
    multi_stage = len(stages) > 1
    for stage_name, devices in stages:
        stage_entries = bms_owners_by_stage.setdefault(stage_name, [])
        for idx, row in enumerate(devices):
            devices_checked += 1
            dev_name = str(row.get("device") or f"device_{idx}")
            dev_key = f"{stage_name}:{dev_name}" if multi_stage else dev_name
            owners_obj = row.get("owners")
            other_val: Any = None
            kv_val: Any = None
            if isinstance(owners_obj, Mapping):
                if "other_bytes" in owners_obj:
                    other_val = owners_obj["other_bytes"]
                if "kv_bytes" in owners_obj:
                    kv_val = owners_obj["kv_bytes"]
            if other_val is None and "other_bytes" in row:
                other_val = row["other_bytes"]
            if kv_val is None and "kv_bytes" in row:
                kv_val = row["kv_bytes"]

            if not _is_nonneg_int(other_val):
                device_other_bytes[dev_key] = None
                violations.append(f"{dev_key}: missing or invalid other_bytes ({other_val!r})")
            else:
                device_other_bytes[dev_key] = int(other_val)
                total_other += int(other_val)
                if int(other_val) != 0:
                    violations.append(f"{dev_key}: forbidden nonzero other_bytes={int(other_val)}")

            if _is_nonneg_int(kv_val):
                device_kv_bytes[dev_name] = int(kv_val)

            raw_entries = _collect_device_allocations(row)
            bms_map: dict[str, list[int]] = {}
            for scope, nbytes in raw_entries:
                if _is_bms_owner_name(scope):
                    bms_map.setdefault(scope, []).append(nbytes)
            if bms_map:
                stage_entries.append((dev_name, bms_map))
                bms_owners_by_device[dev_name] = {
                    owner_name: list(hits)
                    for owner_name, hits in sorted(bms_map.items())
                }
                for owner_name, hits in sorted(bms_map.items()):
                    if len(hits) > 1:
                        violations.append(
                            f"{dev_key}: duplicate BMS owner `{owner_name}` counted {len(hits)} times ({hits})"
                        )
                    elif hits[0] <= 0:
                        violations.append(f"{dev_key}: BMS owner `{owner_name}` has non-positive bytes ({hits[0]})")
            else:
                bms_owners_by_device.pop(dev_name, None)

    pinned_tracked: int | None = None
    top_pinned = payload.get("pinned")
    if isinstance(top_pinned, Mapping) and _is_nonneg_int(top_pinned.get("tracked")):
        pinned_tracked = int(top_pinned["tracked"])

    if require_bms_owners:
        for req in require_bms_owners:
            for stage_name, stage_entries in bms_owners_by_stage.items():
                matching_devs = [dev for dev, owners in stage_entries if req in owners]
                if not matching_devs:
                    stage_suffix = f" in stage `{stage_name}`" if multi_stage else ""
                    violations.append(
                        f"missing required BMS memory owner `{req}` across all devices{stage_suffix}"
                    )

    if forbid_bms_owners:
        for forb in forbid_bms_owners:
            matching_devs = [
                (f"{stage_name}:{dev}" if multi_stage else dev, owners[forb])
                for stage_name, stage_entries in bms_owners_by_stage.items()
                for dev, owners in stage_entries
                if forb in owners and any(v > 0 for v in owners[forb])
            ]
            if matching_devs:
                violations.append(f"forbidden BMS memory owner `{forb}` present on devices: {matching_devs}")

    bms_staging_total = sum(
        sum(vals)
        for owners in bms_owners_by_device.values()
        for vals in owners.values()
    )

    return {
        "ok": len(violations) == 0,
        "source": source,
        "devices_checked": devices_checked,
        "other_bytes_total": total_other if all(v is not None for v in device_other_bytes.values()) else None,
        "kv_bytes_total": sum(device_kv_bytes.values()),
        "bms_staging_bytes_total": bms_staging_total,
        "device_other_bytes": device_other_bytes,
        "device_kv_bytes": device_kv_bytes,
        "bms_owners": bms_owners_by_device,
        "pinned_tracked_bytes": pinned_tracked,
        "violations": violations,
    }


def check_bms_memory_leak(
    before_audit: Mapping[str, Any],
    after_audit: Mapping[str, Any],
    *,
    tolerance_bytes: int = 0,
) -> dict[str, Any]:
    """Verifies zero `other_bytes`, stable BMS owners, and bounded pinned RAM across requests."""
    violations: list[str] = []
    if not before_audit.get("ok"):
        violations.extend(f"before: {v}" for v in before_audit.get("violations", []))
    if not after_audit.get("ok"):
        violations.extend(f"after: {v}" for v in after_audit.get("violations", []))

    b_owners = before_audit.get("bms_owners") or {}
    a_owners = after_audit.get("bms_owners") or {}
    if b_owners != a_owners:
        violations.append(f"BMS memory owners drifted across requests: before={b_owners} after={a_owners}")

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


KV_POOL_CAPACITY_UNREPORTED = (
    "kv_pool_capacity_unreported: /v1/stats published no KV pool token count and no page size "
    "(kv_geometry.tokens_per_page)"
)


def _positive_int(value: Any) -> int | None:
    return int(value) if _is_nonneg_int(value) and int(value) > 0 else None


def extract_kv_pool_capacity(stats: Mapping[str, Any] | None) -> dict[str, Any]:
    """KV pool token/page capacity for G11 VRAM headroom deltas, from `/v1/stats` (whose
    `kv_geometry` is the family's admitted page geometry).

    Page sizes are family-specific (ERNIE pages hold 256 tokens, most families 64), so the token count
    is either reported (`pool_tokens`/`capacity_tokens`) or `pages x` a page size the server reports
    (`kv_geometry.tokens_per_page`, `page_rows`). Nothing is guessed: without either, `pool_tokens` is
    None and `pool_error` names what is missing (G11 fails closed on it)."""
    stats = stats if isinstance(stats, Mapping) else {}
    pc = stats.get("prefix_cache") if isinstance(stats.get("prefix_cache"), Mapping) else {}
    kv = stats.get("kv_pool") if isinstance(stats.get("kv_pool"), Mapping) else {}
    kv_cache = stats.get("kv_cache") if isinstance(stats.get("kv_cache"), Mapping) else {}
    geometry = stats.get("kv_geometry") if isinstance(stats.get("kv_geometry"), Mapping) else {}

    def first(*values: Any) -> int | None:
        return next((v for v in map(_positive_int, values) if v is not None), None)

    pages = first(pc.get("pages"), kv.get("pages"), geometry.get("pages"))
    page_rows = first(geometry.get("tokens_per_page"), pc.get("page_rows"), kv.get("page_rows"))
    pool_tokens = first(
        kv.get("pool_tokens"),
        kv.get("capacity_tokens"),
        kv_cache.get("pool_tokens"),
        kv_cache.get("capacity_tokens"),
        pc.get("pool_tokens"),
        stats.get("pool_tokens"),
        geometry.get("capacity_tokens"),
    )
    if pool_tokens is None and pages is not None and page_rows is not None:
        pool_tokens = pages * page_rows
    return {
        "pool_tokens": pool_tokens,
        "pages": pages,
        "page_rows": page_rows,
        "pool_error": None if pool_tokens is not None else KV_POOL_CAPACITY_UNREPORTED,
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
    window_s = float(seconds) if _is_finite_number(seconds) else 0.0
    if window_s <= 0.0:
        reasons.append(f"thermal_window_nonpositive_duration({seconds!r})")
    gpus = window.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        reasons.append("thermal_window_has_no_gpus")

    known_throttle_keys = ("any", "sw_power_cap", "sw_thermal", "hw_thermal", "hw_power_brake")

    for gpu in (gpus if isinstance(gpus, list) else []):
        if not isinstance(gpu, Mapping):
            continue
        idx = gpu.get("index")
        uuid = gpu.get("uuid")
        interval = gpu.get("interval") if isinstance(gpu.get("interval"), Mapping) else {}
        throttle_s = interval.get("throttle_s") if isinstance(interval.get("throttle_s"), Mapping) else gpu.get("throttle_s")
        covered_s = interval.get("covered_s", gpu.get("covered_s"))
        reason_covered_s = interval.get("reason_covered_s") if "reason_covered_s" in interval else gpu.get("reason_covered_s")

        sw_power_cap = 0.0
        sw_thermal = 0.0
        hw_thermal = 0.0
        hw_power_brake = 0.0
        any_throttle = 0.0
        throttle_unknown = False

        if not isinstance(throttle_s, Mapping) or not any(k in throttle_s for k in known_throttle_keys):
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

        covered_f = float(covered_s) if _is_finite_number(covered_s) else 0.0
        reason_f = float(reason_covered_s) if _is_finite_number(reason_covered_s) else 0.0

        if not _is_finite_number(covered_s) or covered_f <= 0.0:
            throttle_unknown = True
            reasons.append(f"gpu{idx}:missing_or_zero_coverage({covered_s!r})")
        elif window_s > 0.0 and covered_f + THERMAL_COVERAGE_TOLERANCE_S < window_s:
            throttle_unknown = True
            reasons.append(f"gpu{idx}:incomplete_sample_coverage({covered_f:.3f}s/{window_s:.3f}s)")

        if not _is_finite_number(reason_covered_s) or reason_f <= 0.0:
            throttle_unknown = True
            reasons.append(f"gpu{idx}:missing_or_zero_reason_coverage({reason_covered_s!r})")
        else:
            needed_s = max(window_s, covered_f)
            if needed_s > 0.0 and reason_f + THERMAL_COVERAGE_TOLERANCE_S < needed_s:
                throttle_unknown = True
                reasons.append(f"gpu{idx}:incomplete_reason_coverage({reason_f:.3f}s/{needed_s:.3f}s)")

        thermal_slowdown_s = sw_thermal + hw_thermal
        power_cap_s = sw_power_cap + hw_power_brake
        denom = reason_f if reason_f > 0.0 else (covered_f if covered_f > 0.0 else window_s)
        throttle_frac = (any_throttle / denom) if denom > 0.0 else 0.0

        if thermal_slowdown_s > 0.0:
            reasons.append(f"gpu{idx}:thermal_slowdown({thermal_slowdown_s:.3f}s)")
        if hw_power_brake > 0.0:
            reasons.append(f"gpu{idx}:hw_power_brake({hw_power_brake:.3f}s)")
        if strict_zero_power_cap and sw_power_cap > 0.0:
            reasons.append(f"gpu{idx}:sw_power_cap({sw_power_cap:.3f}s)")
        elif not throttle_unknown and throttle_frac >= max_throttle_fraction and any_throttle > 0.0:
            reasons.append(f"gpu{idx}:throttle_fraction({throttle_frac:.3f}>={max_throttle_fraction:.3f})")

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


def host_tier_exercise(hc_metrics: Mapping[str, Any], *, eviction_target: int, filler_tokens: int) -> dict[str, Any]:
    """Whether G9 really drove the target prefix through the host tier: a device eviction, a host
    spill and a host restore. Anything less fails G9 by name, with how far the fillers went.
    `exercised` is None (not measured) only for a family exempted from host_cache stats that
    published none (`compute_hostcache_metrics` `telemetry_exempt`)."""
    unmeasured = hc_metrics.get("telemetry_exempt") or hc_metrics.get("telemetry_incomplete")
    if unmeasured:
        return {
            "exercised": None,
            "reason": f"host tier not measured: {unmeasured} (fillers sent {filler_tokens} prompt tokens; "
                      f"eviction bound {eviction_target})",
        }
    missing: list[str] = []
    for key, label in (("device_evictions", "device eviction"), ("stores_completed", "host spill"), ("restores", "host restore"), ("host_hits", "host hit")):
        value = hc_metrics.get(key)
        if not isinstance(value, int) or value <= 0:
            missing.append(f"no {label} ({key}={value!r})")
    if missing:
        reason = (
            "host tier not exercised: " + "; ".join(missing)
            + f" (fillers sent {filler_tokens} prompt tokens; eviction bound {eviction_target})"
        )
    else:
        reason = None
    return {"exercised": not missing, "reason": reason}


def compute_hostcache_metrics(
    before_stats: Mapping[str, Any],
    after_stats: Mapping[str, Any],
    *,
    post_evict_stats: Mapping[str, Any] | None = None,
    stats_exempt: str | None = None,
) -> dict[str, Any]:
    """Computes HostCache spill/restore deltas, zero-error checks, and idle page/mark conservation.

    `stats_exempt` (a family's `host_cache_stats_exempt`) applies only when no snapshot carries
    `host_cache` at all: the host_cache-derived checks are then recorded as not measured
    (`telemetry_exempt`), while page/mark conservation still applies. Any published host_cache
    stats are checked in full.

    When `post_evict_stats` is supplied, requires strictly positive `host_hits`, `restores`, and
    `restore_bytes` specifically across `post_evict_stats -> after_stats` (the final target replay),
    while retaining whole-workload (`before_stats -> after_stats`) spill and zero-error checks.
    """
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
    spill_gbps = (store_bytes / store_latency_ns) if store_latency_ns > 0 else None
    restore_mean_ms = (restore_latency_ns / restores / 1e6) if restores > 0 else None
    restore_gbps = (restore_bytes / restore_latency_ns) if restore_latency_ns > 0 else None

    violations: list[str] = []
    snapshots = (before_stats, after_stats, *((post_evict_stats,) if post_evict_stats is not None else ()))
    # Genuine absence only: a null, empty or non-mapping host_cache is malformed, never exempt.
    labels = ("before", "after", "post_evict")
    absent = [label for label, snap in zip(labels, snapshots) if "host_cache" not in snap]
    telemetry_exempt = stats_exempt if stats_exempt and len(absent) == len(snapshots) else None
    # Some snapshots publish host_cache and others do not: the deltas have no measured endpoint
    # (no implicit zero), so the host tier is INCOMPLETE rather than measured.
    telemetry_incomplete = (
        f"host_cache missing from the {', '.join(absent)} /v1/stats snapshot(s) while others publish it"
        if absent and len(absent) < len(snapshots) else None
    )
    if not telemetry_exempt:
        for label, snap in zip(labels, snapshots):
            if "host_cache" in snap and not (isinstance(snap["host_cache"], Mapping) and snap["host_cache"]):
                violations.append(f"malformed host_cache telemetry in /v1/stats ({label}: {snap['host_cache']!r})")
    if not telemetry_exempt and not telemetry_incomplete:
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

    post_evict_host_hits: int | None = None
    post_evict_restores: int | None = None
    post_evict_restore_bytes: int | None = None
    post_evict_restore_mean_ms: float | None = None
    post_evict_restore_gbps: float | None = None
    if post_evict_stats is not None and not telemetry_exempt and not telemetry_incomplete:
        pe_hc = post_evict_stats.get("host_cache") if isinstance(post_evict_stats.get("host_cache"), Mapping) else {}
        if not pe_hc:
            violations.append("missing post_evict host_cache telemetry in /v1/stats")
        else:
            post_evict_host_hits = int(a_hc.get("host_hits") or 0) - int(pe_hc.get("host_hits") or 0)
            post_evict_restores = int(a_hc.get("restores") or 0) - int(pe_hc.get("restores") or 0)
            post_evict_restore_bytes = int(a_hc.get("restore_bytes") or 0) - int(pe_hc.get("restore_bytes") or 0)
            pe_lat_ns = int(a_hc.get("restore_latency_sum_ns") or 0) - int(pe_hc.get("restore_latency_sum_ns") or 0)
            if post_evict_restores > 0 and pe_lat_ns >= 0:
                post_evict_restore_mean_ms = round(pe_lat_ns / post_evict_restores / 1e6, 3)
            if pe_lat_ns > 0 and post_evict_restore_bytes > 0:
                post_evict_restore_gbps = round(post_evict_restore_bytes / pe_lat_ns, 3)
            if post_evict_host_hits <= 0 or post_evict_restores <= 0 or post_evict_restore_bytes <= 0:
                violations.append(
                    "expected strictly positive post-eviction host restore delta across stats_post_evict -> stats_after "
                    f"(host_hits_delta={post_evict_host_hits}, restores_delta={post_evict_restores}, "
                    f"restore_bytes_delta={post_evict_restore_bytes})"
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
    else:
        violations.append("missing idle prefix_cache page conservation counters (pages/pages_free/pages_retained)")

    marks_conserved: bool | None = None
    if "entries_prompt" in a_pc or "entries_turn" in a_pc:
        entries = int(a_pc.get("entries_prompt") or 0) + int(a_pc.get("entries_turn") or 0)
        mark_family = bool(a_pc.get("mark_family", bool(a_pc.get("mark_slots", 0))))
        marks = int(a_pc.get("marks_in_use") or 0) + int(a_pc.get("marks_on_host") or 0)
        marks_conserved = (marks == (entries if mark_family else 0)) and (
            mark_family or not int(a_pc.get("marks_in_use") or 0)
        )
        if not marks_conserved:
            violations.append(
                f"idle prefix_cache marks leaked: mark_family={mark_family} entries={entries} marks={marks}"
            )

    return {
        "ok": len(violations) == 0,
        "violations": violations,
        "telemetry_exempt": telemetry_exempt,
        "telemetry_incomplete": telemetry_incomplete,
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
        "post_evict_checked": post_evict_stats is not None,
        "post_evict_host_hits": post_evict_host_hits,
        "post_evict_restores": post_evict_restores,
        "post_evict_restore_bytes": post_evict_restore_bytes,
        "post_evict_restore_mean_ms": post_evict_restore_mean_ms,
        "post_evict_restore_gbps": post_evict_restore_gbps,
        "restore_failures": restore_failures,
        "restore_timeouts": restore_timeouts,
        "resident_snapshots": a_hc.get("resident_snapshots"),
        "bytes_used": a_hc.get("bytes_used"),
        "quota_bytes": a_hc.get("quota_bytes"),
        "pages_conserved": pages_conserved,
        "marks_conserved": marks_conserved,
    }


def _extract_stats_spec_counter(stats: Mapping[str, Any] | None, key: str) -> int | None:
    if not isinstance(stats, Mapping):
        return None
    for section_key in ("totals", "speculation", "verify"):
        sec = stats.get(section_key)
        if isinstance(sec, Mapping) and _is_nonneg_int(sec.get(key)):
            return int(sec[key])
    if _is_nonneg_int(stats.get(key)):
        return int(stats[key])
    return None


def extract_speculation_activity(
    stats_before: Mapping[str, Any] | None,
    stats_after: Mapping[str, Any] | None,
    prompt_records: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Extracts active speculation evidence from `/v1/stats` deltas and per-response `usage.speculation`."""
    def _delta(key: str) -> int | None:
        after_v = _extract_stats_spec_counter(stats_after, key)
        if after_v is None:
            return None
        before_v = _extract_stats_spec_counter(stats_before, key)
        return after_v - (0 if before_v is None else before_v)

    stats_drafted = _delta("drafted_tokens")
    stats_verified = _delta("verified_drafts")
    stats_accepted = _delta("accepted_drafts")
    stats_passes = _delta("draft_verify_passes")

    resp_proposed = 0
    resp_accepted = 0
    resp_cycles = 0
    resp_telemetry_count = 0
    for rec in prompt_records:
        spec_obj = rec.get("speculation")
        if isinstance(spec_obj, Mapping):
            resp_telemetry_count += 1
            if _is_nonneg_int(spec_obj.get("proposed")):
                resp_proposed += int(spec_obj["proposed"])
            if _is_nonneg_int(spec_obj.get("accepted")):
                resp_accepted += int(spec_obj["accepted"])
            if _is_nonneg_int(spec_obj.get("cycles")):
                resp_cycles += int(spec_obj["cycles"])

    drafted_tokens = max(stats_drafted or 0, resp_proposed)
    has_drafted = drafted_tokens > 0

    verify_reported = (stats_verified is not None) or (stats_passes is not None) or (resp_telemetry_count > 0)
    verified_count = max(stats_verified or 0, stats_passes or 0, resp_cycles)
    has_verified = (verified_count > 0) if verify_reported else has_drafted
    active = bool(has_drafted and has_verified)

    return {
        "active": active,
        "drafted_tokens": drafted_tokens,
        "verified_drafts": stats_verified,
        "accepted_drafts": max(stats_accepted or 0, resp_accepted) if (stats_accepted is not None or resp_telemetry_count > 0) else None,
        "draft_verify_passes": stats_passes,
        "stats_drafted_tokens_delta": stats_drafted,
        "response_proposed_tokens": resp_proposed,
        "response_accepted_tokens": resp_accepted,
        "response_cycles": resp_cycles,
        "response_telemetry_records": resp_telemetry_count,
    }


def evaluate_g8_spec_parity(
    spec_checks: Sequence[Mapping[str, Any]],
    *,
    spec_arms_planned: int | None = None,
) -> dict[str, Any]:
    """Evaluates G8 `spec == decode` parity; never awards PASS on an empty list or inactive speculation."""
    if not spec_checks:
        if spec_arms_planned == 0:
            return {
                "spec_decode_parity": "UNTESTED",
                "spec_vs_decode_tested": False,
                "spec_vs_decode_ok": False,
                "blocks_stage": False,
            }
        return {
            "spec_decode_parity": "UNTESTED" if spec_arms_planned is None else "FAIL",
            "spec_vs_decode_tested": False,
            "spec_vs_decode_ok": False,
            "blocks_stage": True,
        }

    missing_planned = spec_arms_planned is not None and len(spec_checks) < spec_arms_planned
    any_inactive = any(not bool(c.get("speculation_active", False)) for c in spec_checks)
    any_diverged = any(not bool((c.get("comparison") or {}).get("text_exact", False)) for c in spec_checks)
    all_passed = (not missing_planned) and all(bool(c.get("passed", False)) for c in spec_checks)

    if any_diverged or missing_planned:
        status = "FAIL"
    elif any_inactive:
        status = "INACTIVE_SPECULATION"
    elif all_passed:
        status = "PASS"
    else:
        status = "FAIL"

    return {
        "spec_decode_parity": status,
        "spec_vs_decode_tested": True,
        "spec_vs_decode_ok": status == "PASS",
        "blocks_stage": status != "PASS",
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
    ttfts = [float(r["ttft_s"]) for r in records if _is_finite_number(r.get("ttft_s")) and float(r["ttft_s"]) > 0]
    decodes = [float(r["decode_s"]) for r in records if _is_finite_number(r.get("decode_s")) and float(r["decode_s"]) > 0]
    totals = [float(r["total_s"]) for r in records if _is_finite_number(r.get("total_s")) and float(r["total_s"]) > 0]

    sum_ptok = sum(int(r.get("prompt_tokens") or 0) for r in records)
    sum_ctok = sum(int(r.get("completion_tokens") or 0) for r in records)
    sum_decode_tok = sum(max(int(r.get("completion_tokens") or 0) - 1, 0) for r in records)
    sum_ttft = sum(ttfts)
    sum_decode = sum(decodes)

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
    if _is_finite_number(num) and _is_finite_number(den) and float(den) > 0:
        return round(float(num) / float(den), 4)
    return None


def compute_bms_ab_ratios(
    baseline_summary: Mapping[str, Any],
    candidate_summary: Mapping[str, Any],
    *,
    baseline_vram: Mapping[str, Any] | None = None,
    candidate_vram: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Computes explicit `bms / baseline` performance and VRAM capacity headroom ratios."""
    b_kv = (baseline_vram or {}).get("kv_bytes_total")
    c_kv = (candidate_vram or {}).get("kv_bytes_total")
    b_toks = (baseline_vram or {}).get("pool_tokens")
    c_toks = (candidate_vram or {}).get("pool_tokens")
    b_bpt = _safe_ratio(b_kv, b_toks)
    c_bpt = _safe_ratio(c_kv, c_toks)

    return {
        "direction": "candidate / baseline (bms / baseline)",
        "interpretation": {
            "tok_s_ratio": "> 1.0 means bms faster",
            "latency_ratio": "< 1.0 means bms lower latency",
            "kv_capacity_headroom_ratio": "> 1.0 means bms holds more KV tokens",
            "bytes_per_token_ratio": "< 1.0 means bms more compact per KV token",
        },
        "decode_tok_s_ratio": _safe_ratio(candidate_summary.get("decode_tok_s"), baseline_summary.get("decode_tok_s")),
        "prefill_tok_s_ratio": _safe_ratio(candidate_summary.get("prefill_tok_s"), baseline_summary.get("prefill_tok_s")),
        "median_ttft_ratio": _safe_ratio(candidate_summary.get("median_ttft_s"), baseline_summary.get("median_ttft_s")),
        "median_decode_latency_ratio": _safe_ratio(
            candidate_summary.get("median_decode_s"), baseline_summary.get("median_decode_s")
        ),
        "kv_bytes_delta": (int(c_kv) - int(b_kv)) if _is_nonneg_int(b_kv) and _is_nonneg_int(c_kv) else None,
        "kv_bytes_ratio": _safe_ratio(c_kv, b_kv),
        "kv_pool_tokens_delta": (
            (int(c_toks) - int(b_toks)) if _is_nonneg_int(b_toks) and _is_nonneg_int(c_toks) else None
        ),
        "kv_capacity_headroom_ratio": _safe_ratio(c_toks, b_toks),
        "bytes_per_token_baseline": b_bpt,
        "bytes_per_token_bms": c_bpt,
        "bytes_per_token_ratio": _safe_ratio(c_bpt, b_bpt),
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


class UnsettledStatsError(RuntimeError):
    """`/v1/stats` never showed an idle scheduler (`active == 0`, `prefilling == 0`) in time."""


STATS_SETTLE_TIMEOUT_S = 30.0
STATS_SETTLE_POLL_S = 0.05
STATS_SETTLE_MIN_FETCH_S = 0.5


def wait_settled_stats(
    fetch: Callable[[float], Mapping[str, Any]],
    *,
    timeout_s: float = STATS_SETTLE_TIMEOUT_S,
    poll_s: float = STATS_SETTLE_POLL_S,
    min_fetch_s: float = STATS_SETTLE_MIN_FETCH_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """The first `/v1/stats` snapshot of an idle scheduler: `active == 0` and `prefilling == 0`.

    A finished stream reaches the client before the scheduler captures its turn snapshot,
    releases its placement and republishes, so a snapshot read right after a reply can still
    count that request's pages and marks. Every stats-based check reads through this.

    `timeout_s` bounds the whole wait: each `fetch(request_timeout_s)` gets the remaining budget
    (at least `min_fetch_s`), and a snapshot that arrives after the deadline is rejected. Raises
    `UnsettledStatsError` when no idle snapshot arrives in time, or when the stats publish no
    integer `active`/`prefilling` (settledness cannot be shown).
    """
    deadline = clock() + timeout_s
    while True:
        stats = dict(fetch(max(deadline - clock(), min_fetch_s)))
        if clock() > deadline:
            raise UnsettledStatsError(f"unsettled: no idle /v1/stats snapshot within {timeout_s:g}s")
        active, prefilling = stats.get("active"), stats.get("prefilling")
        if not (_is_nonneg_int(active) and _is_nonneg_int(prefilling)):
            raise UnsettledStatsError(
                f"unsettled: /v1/stats publishes no integer active/prefilling (active={active!r}, prefilling={prefilling!r})"
            )
        if active == 0 and prefilling == 0:
            return stats
        if clock() + poll_s > deadline:
            raise UnsettledStatsError(
                f"unsettled: /v1/stats still active={active} prefilling={prefilling} after {timeout_s:g}s"
            )
        sleep(poll_s)


class ServeHttpClient:
    """Stdlib-only HTTP client for CuteAFD serving endpoints."""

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
        last_err = "no response"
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

    def get_stats(self, timeout: float = 30.0) -> dict[str, Any]:
        return self.get_json("/v1/stats", timeout=timeout)

    def get_settled_stats(self) -> dict[str, Any]:
        """`/v1/stats` once the scheduler is idle ([`wait_settled_stats`])."""
        return wait_settled_stats(lambda timeout: self.get_stats(timeout=timeout))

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
        # The console sets the cookie on the 303 to /, not the landing page.
        jar = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
        try:
            with opener.open(req, timeout=10.0):
                memory = urllib.request.Request(f"{self.base_url}/console/memory")
                jar.add_cookie_header(memory)
                self._console_cookie = memory.get_header("Cookie")
                return self._console_cookie
        except (urllib.error.URLError, http.client.HTTPException, OSError):
            return None

    def get_memory_snapshot(self) -> dict[str, Any]:
        """Reads `/v1/memory`, falling back cleanly to `/v1/stats` or `/console/memory`."""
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

    def preflight_mini_g9_console_secret(self) -> None:
        """Check the configured local secret before launching; no HTTP or secret output."""
        try:
            if self.console_secret_file:
                path = Path(self.console_secret_file).expanduser()
                if path.is_file() and path.read_text(encoding="utf-8").strip():
                    return
        except (OSError, UnicodeError, ValueError):
            pass
        raise RuntimeError("Mini G9 requires a readable nonempty configured console secret") from None

    def get_mini_g9_pinned_inventory(self, timeout: float = 10.0) -> Any:
        """Read the existing console inventory, never a fabricated zero from /v1/stats."""
        cookie = self._unlock_console_cookie()
        if not cookie:
            raise RuntimeError("Mini G9 requires configured console authentication for measured pinned bytes")
        return self.get_json("/console/memory", timeout=timeout, cookie=cookie)

    @staticmethod
    def _greedy_payload(*, model: str, messages: Sequence[Mapping[str, Any]],
                        max_tokens: int, reasoning_effort: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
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
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort
        return payload

    def count_greedy_prompt_tokens(self, *, model: str, messages: Sequence[Mapping[str, Any]],
                                   max_tokens: int) -> Any:
        """Serving tokenizer count for the identical text-only Chat body; no inference admission."""
        payload = self._greedy_payload(model=model, messages=messages, max_tokens=max_tokens)
        req = urllib.request.Request(
            self.base_url + "/v1/bench/count_tokens",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(content_type="application/json"), method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def mini_g8_probe(self, model: str, prompts: Sequence[Mapping[str, str]], max_tokens: int,
                      *, prompt_ids: Sequence[list[int]] | None = None) -> list[dict[str, Any]]:
        """Ordinary single probe, or one ordered batch replaying the single probes' prompt IDs."""
        bodies = [self._greedy_payload(model=model, messages=[{"role": "user", "content": p["prompt"]}],
                                       max_tokens=max_tokens) for p in prompts]
        if prompt_ids is None:
            body, = bodies
            endpoint, payload = "probe", {"body": body, "spec": {}}
        else:
            endpoint = "probe-batch"
            payload = {"members": [{"body": body, "prompt_ids": ids}
                                   for body, ids in zip(bodies, prompt_ids, strict=True)]}
        req = urllib.request.Request(
            self.base_url + "/v1/bench/" + endpoint, data=json.dumps(payload).encode(),
            headers=self._headers(content_type="application/json"), method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.request_timeout_s) as resp:
            result = json.load(resp)
        replies = [result] if prompt_ids is None else result
        if (not isinstance(replies, list) or len(replies) != len(prompts)
                or not all(isinstance(r, dict) for r in replies)):
            raise RuntimeError(f"Mini G8 invalid {endpoint} response for {len(prompts)} requests")
        return replies

    def chat_completion_greedy(
        self,
        *,
        model: str,
        messages: Sequence[Mapping[str, Any]],
        max_tokens: int,
        reasoning_effort: str | None = None,
        raw_cache_usage: bool = False,
    ) -> dict[str, Any]:
        """Executes one deterministic greedy completion (streaming SSE with plain-JSON fallback)."""
        payload = self._greedy_payload(model=model, messages=messages, max_tokens=max_tokens,
                                       reasoning_effort=reasoning_effort)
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
                if not isinstance(body, Mapping):
                    raise RuntimeError("JSON completion response must be an object")
                choices = body.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
                    raise RuntimeError("JSON completion response missing choices[0]")
                choice = choices[0]
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or "")
                raw_fr = choice.get("finish_reason")
                if not isinstance(raw_fr, str) or not raw_fr.strip():
                    raise RuntimeError(f"JSON completion response missing terminal finish_reason (got {raw_fr!r})")
                finish_reason = raw_fr.strip()
                raw_usage = body.get("usage")
                usage = dict(raw_usage) if isinstance(raw_usage, Mapping) else {}
                if isinstance(choice.get("token_ids"), list):
                    token_ids = list(choice["token_ids"])
                total_s = max(t_end - t_start, 1e-9)
                ttft_s = float(body.get("ttft_s", total_s * 0.5))
                decode_s = float(body.get("decode_s", max(total_s - ttft_s, 1e-9)))
            else:
                saw_done = False
                saw_event = False
                for raw_line in resp:
                    if not raw_line.startswith(b"data:"):
                        continue
                    chunk = raw_line[5:].strip()
                    if chunk == b"[DONE]":
                        saw_done = True
                        break
                    event = json.loads(chunk.decode("utf-8"))
                    if event.get("error"):
                        raise RuntimeError(f"SSE stream error: {event['error']}")
                    saw_event = True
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
                if not saw_done:
                    raise RuntimeError(
                        "SSE stream truncated before terminal data: [DONE] marker "
                        f"(finish_reason={finish_reason!r}, content_chars={sum(len(p) for p in content_parts)})"
                    )
                if not saw_event:
                    raise RuntimeError("SSE stream reached [DONE] with no completion events")
                if not isinstance(finish_reason, str) or not finish_reason.strip():
                    raise RuntimeError(
                        f"SSE stream reached [DONE] without terminal finish_reason (got {finish_reason!r})"
                    )
                content = "".join(content_parts)
                reasoning = "".join(reasoning_parts)
                total_s = max(t_end - t_start, 1e-9)
                ttft_s = max((t_first - t_start) if t_first is not None else total_s, 1e-9)
                decode_s = max((t_end - t_first) if t_first is not None else total_s, 1e-9)

        if not usage:
            raise RuntimeError("completion response missing required usage object (prompt_tokens, completion_tokens)")
        raw_pt = usage.get("prompt_tokens")
        raw_ct = usage.get("completion_tokens")
        if not (isinstance(raw_pt, int) and not isinstance(raw_pt, bool) and raw_pt > 0):
            raise RuntimeError(f"completion usage missing valid positive integer prompt_tokens (got {raw_pt!r})")
        if not (isinstance(raw_ct, int) and not isinstance(raw_ct, bool) and raw_ct > 0):
            raise RuntimeError(f"completion usage missing valid positive integer completion_tokens (got {raw_ct!r})")
        prompt_tokens = int(raw_pt)
        completion_tokens = int(raw_ct)
        raw_hit = usage.get("prompt_cache_hit_tokens", 0)
        hit_tokens = int(raw_hit) if _is_nonneg_int(raw_hit) else 0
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
        if raw_cache_usage:
            # Mini G9 must distinguish missing/malformed cache hit telemetry
            # from an actual typed zero; other stages keep their old contract.
            rec["raw_usage"] = dict(usage)
        if isinstance(usage.get("speculation"), Mapping):
            rec["speculation"] = dict(usage["speculation"])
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


def output_tails(stderr: str | bytes | None, stdout: str | bytes | None, limit: int) -> str:
    """The last `limit` characters of each stream, labeled, stderr first.

    A failing launcher writes its error to stderr. Its stdout can still end with many
    `verified SparkInfer` provenance lines, so taking one tail of the joined streams kept
    only those lines (#419, ML4 G9 rc=1). Each stream therefore keeps its own tail.
    """
    tails = []
    for name, stream in (("stderr", stderr), ("stdout", stdout)):
        text = _decode_proc_stream(stream).strip()
        if text:
            tails.append(f"[{name}] {text[-limit:]}")
    return "\n".join(tails)


def _format_timeout_output(exc: subprocess.TimeoutExpired, limit: int) -> str:
    return output_tails(exc.stderr, exc.stdout, limit)


def _format_stage_exception(stage: str, exc: BaseException, *, interrupted: bool = False) -> dict[str, Any]:
    tb_tail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))[-2000:]
    return {
        "stage": stage,
        "verdict": "FAIL",
        "interrupted": interrupted,
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback_tail": tb_tail,
        },
    }


# Removes one session scratch directory directly under a `bms-qual` root. Exits non-zero (a failed
# teardown event, so teardown_ok is false) for any other path or when the directory survives.
_REMOVE_SESSION_SCRATCH = """
import shutil, sys
from pathlib import Path
path, root = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
if root.name != "bms-qual" or path.parent != root:
    sys.exit(f"refusing to remove {path}: not a session directory directly under a bms-qual root ({root})")
if path.exists():
    shutil.rmtree(path)
if path.exists():
    sys.exit(f"{path} still exists after removal")
"""


def remove_tree_command(path: str, root: str) -> list[str]:
    """A teardown command removing session scratch `path`, which must sit directly under the
    `bms-qual` dump root `root`; absent is fine, anything left behind fails teardown."""
    return [sys.executable, "-c", _REMOVE_SESSION_SCRATCH, path, root]


class TeardownTracker:
    """Tracks every started deployment and guarantees LIFO cleanup in `finally:` while accumulating events."""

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
        """Executes every registered stop/cleanup command in LIFO order, never aborting on a single failure.

        SIGTERM and SIGINT are deferred meanwhile: a second signal (a job stop sends one to the
        whole unit) must not abandon a stop command already taken off the list, which would
        leave its server running. They are delivered once teardown returns. Blocking them in
        this thread alone is not enough: the kernel hands a process-directed signal to any
        thread that leaves it unblocked (an HTTP or worker thread), and Python then runs the
        handler on the main thread anyway, so the handlers themselves defer too."""
        deferred: list[int] = []
        swapped: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGTERM, signal.SIGINT):
                swapped[signum] = signal.signal(signum, lambda received, _frame: deferred.append(received))
        blockable = hasattr(signal, "pthread_sigmask")
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM, signal.SIGINT}) if blockable else None
        try:
            return self._teardown_all(timeout_s=timeout_s)
        finally:
            if previous is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous)
            for signum, handler in swapped.items():
                signal.signal(signum, handler)
            for signum in dict.fromkeys(deferred):
                signal.raise_signal(signum)

    def _teardown_all(self, *, timeout_s: float) -> list[dict[str, Any]]:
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
                entry: dict[str, Any] = {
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


# The launcher's dry-run report for an arm's exact launch: what the server will admit.
LAUNCH_REPORT_TIMEOUT_S = 600.0
# G9 fillers stop at the first device eviction into the host tier, and never go past prompt
# A G9 comparison/stage whose every measured check passed but whose host tier could not be
# measured (a family exempted from host_cache stats published none): never a full PASS; the run's
# overall verdict is then INCOMPLETE (exit 3).
G9_PASS_HOST_NOT_MEASURED = "PASS_HOST_NOT_MEASURED"


def g9_comparison_verdict(
    *, within_ok: bool, chunk1_ok: bool, memory_ok: bool, host_checks_ok: bool, exercised: bool | None
) -> tuple[str, bool | None, str]:
    """(verdict, host_cache_ok, host tier status) of one G9 format. `exercised` None means a family
    exempted from host_cache stats published none: the host tier is NOT_MEASURED (host_cache_ok
    None), never a host-cache pass, and the verdict is at best PASS_HOST_NOT_MEASURED."""
    status = "NOT_MEASURED" if exercised is None else ("PASS" if exercised else "FAIL")
    host_ok: bool | None = None if (exercised is None and host_checks_ok) else bool(host_checks_ok and exercised)
    if not (within_ok and chunk1_ok and memory_ok and host_checks_ok) or exercised is False:
        return "FAIL", host_ok, status
    return (G9_PASS_HOST_NOT_MEASURED if exercised is None else "PASS"), host_ok, status


class EndpointNotCleanError(RuntimeError):
    """A stopped server is still there (its container runs or its port is bound): no later arm or
    stage may launch on that endpoint, so the run stops."""


def endpoint_listening(base_url: str, *, timeout_s: float = 2.0) -> bool:
    """Whether anything accepts TCP connections at the server's address."""
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or "127.0.0.1"
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def coordinator_container_name(instance: str) -> str:
    """stop.sh/run.sh: cuteafd-coordinator-INSTANCE, else the shared cuteafd-coordinator."""
    return f"cuteafd-coordinator-{instance}" if instance else "cuteafd-coordinator"


def server_gone_violations(
    plan: BmsQualPlan,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> list[str]:
    """Why the arm's server is not provably gone: its coordinator container still listed by
    `docker ps` (or docker unanswerable), or its address still accepting connections."""
    violations: list[str] = []
    name = coordinator_container_name(plan.topology.instance)
    try:
        proc = run_subprocess(
            ["docker", "ps", "-q", "--filter", f"name=^{name}$"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if proc.returncode != 0:
            violations.append(f"docker ps for {name} failed (rc={proc.returncode})")
        elif (proc.stdout or "").strip():
            violations.append(f"container {name} is still running")
    except (OSError, subprocess.SubprocessError) as exc:
        violations.append(f"docker ps for {name} failed: {type(exc).__name__}: {exc}")
    if endpoint_listening(plan.topology.base_url):
        violations.append(f"{plan.topology.base_url} still accepts connections")
    return violations


def g9_stage_verdict(verdicts: Sequence[str], *, teardown_ok: bool) -> str:
    if not verdicts or not teardown_ok or any(v == "FAIL" for v in verdicts):
        return "FAIL"
    if any(v == G9_PASS_HOST_NOT_MEASURED for v in verdicts):
        return G9_PASS_HOST_NOT_MEASURED
    return "PASS"


def overall_verdict_of(verdicts: Sequence[str], *, interrupted: bool, teardown_ok: bool) -> str:
    """FAIL, CONFOUNDED, INCOMPLETE (every measured check passed but the G9 host tier was not
    measured; exit 3) or PASS."""
    if interrupted or not teardown_ok or not verdicts or any(v == "FAIL" for v in verdicts):
        return "FAIL"
    if any(v == "CONFOUNDED" for v in verdicts):
        return "CONFOUNDED"
    if any(v == G9_PASS_HOST_NOT_MEASURED for v in verdicts):
        return "INCOMPLETE"
    return "PASS"
# tokens of this factor times the admitted pool (by then the pool alone must have evicted).
G9_EVICTION_POOL_FACTOR = 1.25
# Upper bound on G9 fillers, so a server that never reports prompt tokens cannot loop forever.
G9_MAX_EVICTION_FILLERS = 4096


@dataclass(frozen=True)
class LaunchReport:
    """What an arm's launch admits, from `run.sh --dry-run` (the plan `run.sh --restart` executes)."""

    concurrency: int
    pool_tokens: int
    # Routed-expert layers the plan onboards onto the RTX (`report.onboard_layers`; None when the
    # family's plan has no onboarding). It moves those layers' expert math between devices.
    onboard_layers: int | None = None


def parse_launch_report(text: str) -> LaunchReport:
    """Reads the admitted concurrency (`report.cache_requirements.concurrency`) and KV pool
    (`report.memory_layout.pool_tokens`) from the launcher's dry-run plan JSON."""
    match = re.search(r"(?m)^\{$", text)
    if match is None:
        raise ValueError("launch report has no plan JSON object")
    payload, _ = json.JSONDecoder().raw_decode(text[match.start():])
    report = payload.get("report") if isinstance(payload, Mapping) else None
    requirements = report.get("cache_requirements") if isinstance(report, Mapping) else None
    concurrency = requirements.get("concurrency") if isinstance(requirements, Mapping) else None
    layout = report.get("memory_layout") if isinstance(report, Mapping) else None
    pool_tokens = layout.get("pool_tokens") if isinstance(layout, Mapping) else None
    if not _is_nonneg_int(concurrency) or int(concurrency) < 1:
        raise ValueError(f"launch report has no admitted concurrency (report.cache_requirements.concurrency={concurrency!r})")
    if not _is_nonneg_int(pool_tokens) or int(pool_tokens) < 1:
        raise ValueError(f"launch report has no admitted pool (report.memory_layout.pool_tokens={pool_tokens!r})")
    onboard = report.get("onboard_layers") if isinstance(report, Mapping) else None
    if onboard is not None and not _is_nonneg_int(onboard):
        raise ValueError(f"launch report has an invalid onboard count (report.onboard_layers={onboard!r})")
    return LaunchReport(concurrency=int(concurrency), pool_tokens=int(pool_tokens),
                        onboard_layers=None if onboard is None else int(onboard))


def _read_launch_report_text(
    arm: ArmSpec,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> str:
    """Runs the arm's own launch command as `--dry-run` and retains its stdout."""
    cmd = [part for part in arm.launch_command if part != "--restart"] + ["--dry-run"]
    try:
        proc = run_subprocess(
            cmd,
            env={**os.environ, **arm.launch_env},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=LAUNCH_REPORT_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"arm {arm.arm_id} launch report timed out after {exc.timeout}s") from exc
    if proc.returncode != 0:
        tail = output_tails(proc.stderr, proc.stdout, 600)
        raise RuntimeError(f"arm {arm.arm_id} launch report failed (rc={proc.returncode}): {tail}")
    return proc.stdout or ""



def read_launch_report(
    arm: ArmSpec,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> LaunchReport:
    text = _read_launch_report_text(arm, run_subprocess=run_subprocess)
    try:
        return parse_launch_report(text)
    except ValueError as exc:
        raise RuntimeError(f"arm {arm.arm_id}: {exc}") from exc


def cap_batch_widths(widths: Sequence[int], admitted: int) -> list[int]:
    """The G8 widths a server admitting `admitted` concurrent requests serves without 429: the
    requested widths below it, plus `admitted` itself as the top width."""
    if admitted < 1:
        raise ValueError(f"admitted concurrency must be >= 1, got {admitted}")
    return sorted({w for w in widths if w < admitted} | {1, admitted})


def _launch_arm(
    arm: ArmSpec,
    tracker: TeardownTracker,
    client: ServeHttpClient,
    *,
    ready_timeout_s: float,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> float:
    """Stops prior state, launches one arm, registers unconditional teardown, and waits for /health."""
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
        tail = _format_timeout_output(exc, 1000)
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
        tail = _format_timeout_output(exc, 1000)
        raise RuntimeError(
            f"arm {arm.arm_id} launch timed out after {exc.timeout}s"
            + (f": {tail}" if tail else "")
        ) from exc
    if proc.returncode != 0:
        tail = output_tails(proc.stderr, proc.stdout, 1000)
        raise RuntimeError(f"arm {arm.arm_id} launch failed (rc={proc.returncode}): {tail}")
    client.wait_ready(timeout_s=ready_timeout_s)
    return round(time.monotonic() - started, 3)


def _run_concurrent_width(
    client: ServeHttpClient,
    served_model: str,
    prompts: Sequence[Mapping[str, str]],
    *,
    width: int,
    max_tokens: int,
    reasoning_effort: str | None = None,
) -> list[dict[str, Any]]:
    """Dispatches prompts at concurrency `width` (replicated to fill width) and returns one record per unique prompt."""
    chat_kwargs: dict[str, Any] = {}
    if reasoning_effort is not None:
        chat_kwargs["reasoning_effort"] = reasoning_effort
    if width <= 1:
        records: list[dict[str, Any]] = []
        for pspec in prompts:
            reply = client.chat_completion_greedy(
                model=served_model,
                messages=[{"role": "user", "content": pspec["prompt"]}],
                max_tokens=max_tokens,
                **chat_kwargs,
            )
            records.append(
                {
                    "id": pspec["id"],
                    "nonce": pspec["nonce"],
                    "prompt_sha256": pspec["prompt_sha256"],
                    **reply,
                }
            )
        return records

    batch_specs = [prompts[i % len(prompts)] for i in range(max(width, len(prompts)))]

    def _call(pspec: Mapping[str, str]) -> dict[str, Any]:
        reply = client.chat_completion_greedy(
            model=served_model,
            messages=[{"role": "user", "content": pspec["prompt"]}],
            max_tokens=max_tokens,
            **chat_kwargs,
        )
        return {
            "id": pspec["id"],
            "nonce": pspec["nonce"],
            "prompt_sha256": pspec["prompt_sha256"],
            **reply,
        }

    with ThreadPoolExecutor(max_workers=width) as pool:
        all_results = list(pool.map(_call, batch_specs))

    # Verify every duplicate replica inside the same concurrent batch agreed too, returning per-prompt records.
    by_id: dict[str, list[dict[str, Any]]] = {}
    for rec in all_results:
        by_id.setdefault(str(rec["id"]), []).append(rec)

    selected: list[dict[str, Any]] = []
    for pspec in prompts:
        pid = str(pspec["id"])
        group = by_id[pid]
        first = group[0]
        # If any replica diverged inside the same width batch, surface the diverging replica so compare flags it.
        diverged = next(
            (
                other
                for other in group[1:]
                if (
                    other.get("content") != first.get("content")
                    or other.get("reasoning_content") != first.get("reasoning_content")
                    or other.get("token_ids") != first.get("token_ids")
                    or other.get("finish_reason") != first.get("finish_reason")
                    or other.get("prompt_tokens") != first.get("prompt_tokens")
                    or other.get("completion_tokens") != first.get("completion_tokens")
                )
            ),
            None,
        )
        if diverged is not None:
            out = dict(diverged)
            out["intra_batch_diverged"] = True
            selected.append(out)
        else:
            selected.append(first)
    return selected


# ---------------------------------------------------------------------------
# Stage execution runners (G8, G9, G10, G11)
# ---------------------------------------------------------------------------


def placement_verdict(first: int | None, second: int | None, *, spark_count: int,
                      names: tuple[str, str]) -> tuple[bool, str | None]:
    """Two arms compare like for like only when their plans onboard the same known number of
    expert layers. A topology without Sparks runs every expert locally, so plans that report no
    onboarding there are one placement; with Sparks a missing count leaves placement unverified."""
    label = f"onboard_layers {names[0]}={first!r} {names[1]}={second!r}"
    if first is None and second is None and spark_count == 0:
        return True, None
    if first is None or second is None:
        return False, f"placement unverified: {label}"
    if first != second:
        return False, f"placement differs: {label}"
    return True, None


def pin_pair_placement(
    first: ArmSpec,
    second: ArmSpec,
    *,
    spark_count: int,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> tuple[ArmSpec, ArmSpec, dict[str, Any]]:
    """Gives two compared arms the same expert placement. A drafter's VRAM can cost the spec arm an
    onboarded expert layer (#483 Hy4 2 RTX: decode 18, spec 17), and a layer whose experts run on
    the Sparks in one arm and on the RTX in the other is a different computation. When the plans
    differ, both arms pin RTX_EXPERT_LAYERS to the smaller count; `matched` is False when the pinned
    plans still disagree."""
    names = ("decode", "spec")
    try:
        before = (read_launch_report(first, run_subprocess=run_subprocess).onboard_layers,
                  read_launch_report(second, run_subprocess=run_subprocess).onboard_layers)
    except Exception as exc:  # a failed preflight leaves placement unverified, never a crash
        return first, second, {"onboard_layers_before": None, "pinned_rtx_expert_layers": None,
                               "onboard_layers": None, "matched": False,
                               "reason": f"placement unverified: launch report failed: {exc}"}
    matched, reason = placement_verdict(*before, spark_count=spark_count, names=names)
    info: dict[str, Any] = {"onboard_layers_before": list(before), "pinned_rtx_expert_layers": None,
                            "onboard_layers": list(before), "matched": matched, "reason": reason}
    if matched or None in before:
        return first, second, info
    pin = min(before)

    def pinned(arm: ArmSpec) -> ArmSpec:
        return replace(arm, launch_command=[*arm.launch_command, "--set", f"RTX_EXPERT_LAYERS={pin}"])

    pinned_first, pinned_second = pinned(first), pinned(second)
    info["pinned_rtx_expert_layers"] = pin
    try:
        after = (read_launch_report(pinned_first, run_subprocess=run_subprocess).onboard_layers,
                 read_launch_report(pinned_second, run_subprocess=run_subprocess).onboard_layers)
    except Exception as exc:
        # A pin whose plan never verified is never launched: keep the original arms.
        info.update(pinned_rtx_expert_layers=None, onboard_layers=list(before), matched=False,
                    reason=f"placement unverified: pinned launch report failed (RTX_EXPERT_LAYERS={pin}): {exc}")
        return first, second, info
    matched, reason = placement_verdict(*after, spark_count=spark_count, names=names)
    if matched and after[0] != pin:
        matched, reason = False, f"placement differs: RTX_EXPERT_LAYERS={pin} planned onboard_layers={after[0]!r}"
    info.update(onboard_layers=list(after), matched=matched, reason=reason)
    return pinned_first, pinned_second, info


# Mini's storage-only plan has no CacheRequirements. Do not infer concurrency from its
# requested config, cache bytes, default, or a successful memory forecast. The ready
# runtime reconciliation carries the actual admitted sequences and identity.
MINI_G8_EVIDENCE_PREFIX = "mini-g8-evidence-"
MINI_G9_EVIDENCE_PREFIX = "mini-g9-evidence-"


@dataclass(frozen=True)
class MiniG8Role:
    source_commit: str
    ordinary_sha256: str
    native_sha256: str
    programs_sha256: str
    slot: str
    wip_instance: str


def _read_mini_role_identity(
    plan: BmsQualPlan, receipt: str | None, scope: str, *, required_feature: str
) -> MiniG8Role:
    if not receipt:
        raise ValueError(f"live Mini {scope} requires --mini-{scope.lower()}-role-receipt")
    value = json.loads(Path(receipt).read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("ordinary_feature") != required_feature:
        raise ValueError(f"Mini {scope} requires a sealed role receipt with ordinary_feature={required_feature!r}")
    role = MiniG8Role(value.get("source_commit"), value.get("ordinary_executable_sha256"),
                      value.get("dso_sha256"), value.get("program_manifest_sha256"),
                      value.get("slot"), value.get("wip_instance"))
    for key, length in (("source_commit", 40), ("ordinary_sha256", 64),
                        ("native_sha256", 64), ("programs_sha256", 64)):
        v = getattr(role, key)
        if not isinstance(v, str) or not re.fullmatch(f"[0-9a-f]{{{length}}}", v):
            raise ValueError(f"invalid Mini {scope} role {key}")
    config = parse_config_file(Path(plan.effective_config_path or plan.topology.config_path))
    if (role.slot != plan.wip_slot or not isinstance(role.wip_instance, str)
            or not WIP_SLOT_RE.fullmatch(role.wip_instance)
            or config.get("WIP_INSTANCE") != role.wip_instance):
        raise ValueError(f"Mini {scope} WIP slot/instance differs from sealed ordinary role")
    return role


def read_mini_g8_role(plan: BmsQualPlan) -> MiniG8Role:
    role = _read_mini_role_identity(plan, plan.mini_g8_role_receipt, "G8", required_feature="none")
    config = parse_config_file(Path(plan.effective_config_path or plan.topology.config_path))
    if (plan.topology.rtx_gpus != "1" or len(plan.topology.coordinator_gpus) != 1
            or plan.topology.spark_count != 0 or plan.topology.spark_hosts
            or plan.batch_widths != [1, 4, 16, 64]
            or { (a.kv_format, a.speculator) for a in plan.g8_arms }
               != {(kv, spec) for kv in ("i4m", "i8:i4m") for spec in ("off", "dspark")}
            or len(plan.g8_arms) != 4):
        raise ValueError("Mini G8 requires exact TP1/C64 four-arm scope")
    expected = {"CONCURRENCY": "64", "DECODE_ROWS": "64", "PREFILL_ROWS": "64",
                "PREFILL_WAVES": "1", "SWA_KV_CACHE": "i8", "DRAFT_KV_CACHE": "fp8",
                "VISION": "off", "AUDIO": "off", "HOST_CACHE_BYTES": "0",
                "DECODE_GRAPHS": "off", "EXPERT_BACKEND": "local"}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Mini G8 effective config differs from exact C64 text-only recipe")
    return role


def _mini_g8_positive_int(value: Any) -> bool:
    return _is_nonneg_int(value) and value > 0


def _parse_mini_plan(text: str, topology: ClusterTopology, arm: ArmSpec, *,
                     host_budget: int, scope: str) -> dict[str, Any]:
    """Fit/pool/topology only: deliberately does not return a concurrency."""
    match = re.search(r"(?m)^\{$", text)
    if match is None:
        raise ValueError(f"Mini {scope} launch report has no plan JSON")
    payload, _ = json.JSONDecoder().raw_decode(text[match.start():])
    if not isinstance(payload, dict):
        raise ValueError(f"invalid Mini {scope} plan object")
    report = payload.get("report")
    if not isinstance(report, dict):
        raise ValueError(f"Mini {scope} plan lacks report")
    layout = report.get("memory_layout")
    devices = layout.get("devices") if isinstance(layout, dict) else None
    pool = layout.get("pool_tokens") if isinstance(layout, dict) else None
    snapshot = payload.get("snapshot")
    expected_suffix = f"/models--{topology.model_id.replace('/', '--')}/snapshots/{topology.model_revision}"
    valid = (payload.get("family") == "inkling2_mini"
             and isinstance(snapshot, str) and snapshot.endswith(expected_suffix)
             and report.get("snapshot") == snapshot
             and payload.get("executable") is True and payload.get("wip_launchable") is True
             and report.get("fits") is True and "config_error" in report and report["config_error"] is None
             and report.get("missing_shards") == [] and report.get("unclassified") == []
             and type(payload.get("rtx_gpus")) is int and payload["rtx_gpus"] == 1
             and type(payload.get("spark_ranks")) is int and payload["spark_ranks"] == 0
             and type(payload.get("spark_expert_world")) is int and payload["spark_expert_world"] == 0
             and payload.get("peers") == []
             and payload.get("spark_roles") == []
             and report.get("placement") == {"kind": "local"}
             and report.get("onboard_layers") == 24
             and payload.get("prefill_unit_rows") == 64
             and type(payload.get("prefill_waves")) is int and payload["prefill_waves"] == 1
             and payload.get("decode_rows") == 64
             and report.get("vision") == "off" and report.get("audio") == "off"
             and type(report.get("host_budget_bytes")) is int and report["host_budget_bytes"] == host_budget
             and payload.get("speculator") == arm.speculator
             and _mini_g8_positive_int(pool)
             and isinstance(devices, list) and len(devices) == 1
             and isinstance(devices[0], dict) and devices[0].get("kind") == "rtx"
             and type(devices[0].get("index")) is int and devices[0]["index"] == 0
             and devices[0].get("kv_tokens") == pool
             and payload.get("memory_layout") == layout)
    if not valid:
        raise ValueError(f"Mini {scope} {arm.arm_id} invalid fit/pool/TP1/recipe plan")
    return {"pool_tokens": pool, "onboard_layers": report["onboard_layers"], "snapshot": snapshot}


def parse_mini_g8_plan(text: str, topology: ClusterTopology, arm: ArmSpec) -> dict[str, Any]:
    return _parse_mini_plan(text, topology, arm, host_budget=0, scope="G8")

def _parse_mini_ready(stats: Mapping[str, Any], role: MiniG8Role, arm: ArmSpec, *,
                      sequences: int, host_budget: int, scope: str) -> dict[str, Any]:
    """Only the server's solved READY witness admits the bound sequence count."""
    rec = stats.get("memory_reconciliation")
    ready = rec.get("ready") if isinstance(rec, Mapping) else None
    rows = ready.get("devices") if isinstance(ready, Mapping) else None
    if (not isinstance(rec, Mapping) or type(rec.get("schema_version")) is not int
            or rec["schema_version"] != 1 or "first_request" not in rec
            or not isinstance(ready, Mapping) or ready.get("stage") != "ready"
            or rec["first_request"] is not None
            or not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], Mapping)
            or rows[0].get("device") != "rtx0"):
        raise ValueError(f"Mini {scope} requires fresh sole RTX0 READY reconciliation")
    row = rows[0]
    prov = row.get("provenance")
    if not isinstance(prov, Mapping):
        raise ValueError(f"Mini {scope} missing READY provenance")
    expected = {"schema_version": 1, "family": "inkling2_mini", "source_commit": role.source_commit,
                "source_dirty": "0", "native_sha256": role.native_sha256,
                "programs_sha256": role.programs_sha256, "spark_world": 0,
                "decode_rows": 64, "sequences": sequences, "host_cache_bytes": host_budget,
                "gqa_kv_cache": arm.kv_format, "swa_kv_cache": "i8", "decode_graphs": False,
                "prefill": {"unit_rows": 64, "waves": 1}}
    for key, value in expected.items():
        if type(prov.get(key)) is not type(value) or prov[key] != value:
            raise ValueError(f"Mini {scope} READY {key} differs from admitted role/recipe: {prov.get(key)!r}")
    devices = prov.get("devices")
    sample = prov.get("device_sample")
    if (not isinstance(devices, list) or len(devices) != 1
            or not isinstance(sample, Mapping) or sample != devices[0]
            or type(sample.get("device")) is not int or sample["device"] != 0
            or not _mini_g8_positive_int(row.get("measured_bytes"))):
        raise ValueError(f"Mini {scope} READY lacks sole measured logical RTX0")
    pool = prov.get("pool_tokens")
    geometry = stats.get("kv_geometry")
    if (not _mini_g8_positive_int(pool) or not _mini_g8_positive_int(prov.get("context_tokens"))
            or not isinstance(geometry, Mapping) or type(geometry.get("capacity_tokens")) is not int
            or geometry["capacity_tokens"] != pool
            or type(geometry.get("tokens_per_page")) is not int or geometry["tokens_per_page"] != 64
            or not _mini_g8_positive_int(geometry.get("pages")) or geometry["pages"] * 64 != pool):
        raise ValueError(f"Mini {scope} READY pool disagrees with admitted page geometry")
    draft = stats.get("drafter")
    if (not isinstance(draft, Mapping) or draft.get("kind") != ("dspark" if arm.speculator == "dspark" else "none")
            or (arm.speculator == "dspark" and
                (draft.get("placement") != "whole" or draft.get("ranks") != [{"cuda_rank": 0}]))
            or (arm.speculator == "off" and draft.get("ranks") != [])):
        raise ValueError(f"Mini {scope} READY drafter differs from requested arm")
    if type(prov["prefill"].get("unit_rows")) is not int or type(prov["prefill"].get("waves")) is not int:
        raise ValueError(f"Mini {scope} READY invalid prefill shape")
    return {"concurrency": prov["sequences"], "pool_tokens": pool}


def parse_mini_g8_ready(stats: Mapping[str, Any], role: MiniG8Role, arm: ArmSpec) -> dict[str, Any]:
    return _parse_mini_ready(stats, role, arm, sequences=64, host_budget=0, scope="G8")

def _mini_g8_command(cmd: list[str], run_subprocess: Callable[..., subprocess.CompletedProcess[str]],
                     scope: str = "G8") -> str:
    proc = run_subprocess(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise RuntimeError(f"Mini {scope} identity command failed: {cmd!r}: {proc.stderr}")
    return proc.stdout.strip()


def _verify_mini_container(plan: BmsQualPlan, role: MiniG8Role,
                           run_subprocess: Callable[..., subprocess.CompletedProcess[str]],
                           scope: str) -> dict[str, Any]:
    """Same actual stock launcher, then independent device and mounted bytes before prompts."""
    container = f"cuteafd-coordinator-{plan.topology.instance}"
    cmd = ["nvidia-smi", "--query-gpu=uuid", "--format=csv,noheader,nounits"]
    # Physical grant ordinal may differ from rank-local CUDA device 0.
    physical = plan.topology.coordinator_gpus[0]
    expected_uuid = _mini_g8_command(["nvidia-smi", "-i", str(physical), *cmd[1:]], run_subprocess, scope)
    visible = _mini_g8_command(["docker", "exec", container, *cmd], run_subprocess, scope)
    if not re.fullmatch(r"GPU-[0-9a-fA-F-]+", expected_uuid) or visible != expected_uuid:
        raise RuntimeError(f"Mini {scope} actual container GPU UUID differs from sole GPU{physical}")
    paths = ["/opt/cuteafd/bin/cuteafd", "/opt/cuteafd/lib/libcuteafd_native.so",
             "/opt/cuteafd/share/PROGRAMS.json"]
    hashes = _mini_g8_command(["docker", "exec", container, "sha256sum", *paths], run_subprocess, scope)
    expected = dict(zip(paths, (role.ordinary_sha256, role.native_sha256, role.programs_sha256)))
    observed = {line.split(maxsplit=1)[1]: line.split(maxsplit=1)[0] for line in hashes.splitlines()
                if len(line.split(maxsplit=1)) == 2}
    if len(hashes.splitlines()) != len(paths) or observed != expected:
        raise RuntimeError(f"Mini {scope} actual loaded role artifact hashes differ")
    return {"container": container, "gpu_uuid": visible, "artifact_sha256": observed}


def verify_mini_g8_container(plan: BmsQualPlan, role: MiniG8Role,
                             run_subprocess: Callable[..., subprocess.CompletedProcess[str]]) -> dict[str, Any]:
    return _verify_mini_container(plan, role, run_subprocess, "G8")

def _mini_g8_evidence(plan: BmsQualPlan, arm: ArmSpec, kind: str, value: Any) -> None:
    path = Path(plan.output_dir) / f"{MINI_G8_EVIDENCE_PREFIX}{arm.arm_id}-{kind}.json"
    _atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def _mini_g8_primary(reply: Mapping[str, Any], model: str, prompt: Mapping[str, str]) -> dict[str, Any]:
    """Bind the IDs and ordinary chat output to the same successful primary-model request."""
    probe, usage, timing, server = (reply.get(k) for k in ("probe", "usage", "timing", "server"))
    if (not all(isinstance(x, dict) for x in (probe, usage, timing, server))
            or server.get("model") != model or probe.get("engine") != "inkling2_mini"
            or probe.get("error") is not None or probe.get("no_speculation") is not False
            or probe.get("cold") is not False):
        raise RuntimeError("Mini G8 invalid primary probe identity, error or overrides")
    for field, count in (("generated", "completion_tokens"), ("prompt_ids", "prompt_tokens")):
        ids = probe.get(field)
        if (not isinstance(ids, list) or not ids or not _mini_g8_positive_int(usage.get(count))
                or len(ids) != usage[count] or any(type(t) is not int or not 0 <= t < 2**32 for t in ids)):
            raise RuntimeError(f"Mini G8 missing or invalid {field} IDs for {prompt['id']}")
    finish = timing.get("finish_reason")
    if (not isinstance(finish, str) or not finish.strip()
            or not all(isinstance(reply.get(k), str) for k in ("content", "reasoning"))):
        raise RuntimeError("Mini G8 incomplete primary chat output")
    return {"id": prompt["id"], "prompt_sha256": prompt["prompt_sha256"],
            "prompt_ids": probe["prompt_ids"], "token_ids": probe["generated"],
            "completion_tokens": usage["completion_tokens"], "finish_reason": finish,
            "content": reply["content"], "reasoning_content": reply["reasoning"],
            "speculation": usage.get("speculation")}


# ProbeBatch::validate accepts 2..=16 members. Splitting W64 into four batches
# would only test W16. These are submission widths, not scheduler occupancy.
MINI_G8_ID_WIDTHS = (4, 16)


def _check_mini_g8_members(records: Sequence[Mapping[str, Any]], expected: Sequence[Mapping[str, Any]],
                           label: str) -> None:
    # Compare in submission order. Indexing by prompt ID would discard divergent replicas.
    if not records or len(records) != len(expected):
        raise RuntimeError(f"Mini G8 {label} wrong member count")
    for slot, (record, ref) in enumerate(zip(records, expected)):
        for key in ("prompt_ids", "token_ids", "content", "reasoning_content", "finish_reason", "completion_tokens"):
            if record[key] != ref[key]:
                raise RuntimeError(f"Mini G8 {label} member {slot} differs in {key}")


def _mini_g8_batches(client: ServeHttpClient, model: str, prompts: Sequence[Mapping[str, str]],
                     primary: Sequence[Mapping[str, Any]], max_tokens: int, arm: ArmSpec) -> dict[str, Any]:
    checks = {}
    for width in MINI_G8_ID_WIDTHS:
        batches = []
        for start in range(0, len(prompts), width):
            indices = [(start + i) % len(prompts) for i in range(width)]
            panel = [prompts[i] for i in indices]
            expected = [primary[i] for i in indices]
            before = client.get_settled_stats()
            replies = client.mini_g8_probe(model, panel, max_tokens,
                                           prompt_ids=[p["prompt_ids"] for p in expected])
            records = [_mini_g8_primary(r, model, p) for r, p in zip(replies, panel, strict=True)]
            activity = extract_speculation_activity(before, client.get_settled_stats(), records)
            if arm.role == "spec_cand" and not activity["active"]:
                raise RuntimeError(f"Mini G8 {arm.arm_id} W{width} inactive dSpark batch")
            _check_mini_g8_members(records, expected, f"{arm.arm_id} W{width}")
            batches.append({"records": records, "activity": activity})
        checks[str(width)] = batches
    return checks


def run_g8_invariance_stage(
    plan: BmsQualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    repo_root: Path = REPO_ROOT,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G8: batch-width invariance (1/4/16/64), spec == decode exactness, and fail-closed refusals."""
    ensure_effective_config_written(plan)
    td_start = len(tracker.events)
    g8_seed = plan.pair_seeds["g8-invariance"][0]
    prompts = build_greedy_prompts(g8_seed, "g8", plan.g8_prompt_count)
    arm_receipts: dict[str, dict[str, Any]] = {}
    width_checks: list[dict[str, Any]] = []
    spec_checks: list[dict[str, Any]] = []
    refusal_results: list[dict[str, Any]] = []
    effective_cfg = plan.effective_config_path or plan.topology.config_path
    stop_cmd = [str(repo_root / "stop.sh"), "--config", effective_cfg]

    try:
        # 0. Each format's decode and spec arms compare like for like: same expert placement.
        g8_arms = list(plan.g8_arms)
        placements: dict[str, dict[str, Any]] = {}
        mini_role = read_mini_g8_role(plan) if plan.family == "inkling2_mini" else None
        if mini_role is not None:
            for arm in g8_arms:
                text = _read_launch_report_text(arm, run_subprocess=run_subprocess)
                _mini_g8_evidence(plan, arm, "plan", {"stdout": text})
                fitted = parse_mini_g8_plan(text, plan.topology, arm)
                placements[arm.arm_id] = fitted
            for fmt in plan.bms_formats:
                prefix = f"g8-{fmt.replace(':', '_')}"
                pair = [placements[prefix + suffix] for suffix in ("-decode", "-spec")]
                matched, reason = placement_verdict(*(a["onboard_layers"] for a in pair),
                                                     spark_count=0, names=("decode", "spec"))
                if not matched:
                    raise RuntimeError(f"Mini G8 placement differs: {reason}")
                placements[fmt] = {"matched": True, "reason": None, "onboard_layers": [24, 24],
                                   "onboard_layers_before": [24, 24], "pinned_rtx_expert_layers": None}
        for bms_fmt in ([] if mini_role is not None else plan.bms_formats):
            safe_fmt = bms_fmt.replace(":", "_")
            ids = (f"g8-{safe_fmt}-decode", f"g8-{safe_fmt}-spec")
            idx = [next((i for i, a in enumerate(g8_arms) if a.arm_id == arm_id), None) for arm_id in ids]
            if None in idx:
                continue
            g8_arms[idx[0]], g8_arms[idx[1]], placements[bms_fmt] = pin_pair_placement(
                g8_arms[idx[0]], g8_arms[idx[1]], spark_count=plan.topology.spark_count,
                run_subprocess=run_subprocess)

        # 1. Execute decode reference + batch widths and optional spec arm per BMS format.
        for arm in g8_arms:
            try:
                admitted: int | None = None
                widths = list(plan.batch_widths)
                if arm.role == "decode_ref" and mini_role is None:
                    admitted = read_launch_report(arm, run_subprocess=run_subprocess).concurrency
                    widths = cap_batch_widths(plan.batch_widths, admitted)
                ready_s = _launch_arm(
                    arm,
                    tracker,
                    client,
                    ready_timeout_s=plan.ready_timeout_s,
                    run_subprocess=run_subprocess,
                )
                if mini_role is not None:
                    raw_ready = client.get_stats()
                    _mini_g8_evidence(plan, arm, "ready", {"expected_role": asdict(mini_role), "stats": raw_ready})
                    identity = verify_mini_g8_container(plan, mini_role, run_subprocess)
                    _mini_g8_evidence(plan, arm, "container", identity)
                    live = parse_mini_g8_ready(raw_ready, mini_role, arm)
                    admitted = live["concurrency"] if arm.role == "decode_ref" else None
                served_model = client.get_model_id()
                if mini_role is not None and served_model != plan.topology.model_id:
                    raise RuntimeError(f"Mini G8 unexpected live model: {served_model!r}")
                mem_before = audit_bms_memory_ledger(
                    raw_ready if mini_role is not None else client.get_memory_snapshot(),
                    require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                )
                if mini_role is not None:
                    _mini_g8_evidence(plan, arm, "owners", mem_before)
                    if not mem_before["ok"]:
                        raise RuntimeError(f"Mini G8 {arm.arm_id} READY BMS owners failed")
                if arm.role == "decode_ref":
                    by_width: dict[str, list[dict[str, Any]]] = {}
                    for width in widths:
                        by_width[str(width)] = _run_concurrent_width(
                            client,
                            served_model,
                            prompts,
                            width=width,
                            max_tokens=plan.max_tokens,
                        )
                        if mini_role is not None:
                            records = by_width[str(width)]
                            _mini_g8_evidence(plan, arm, f"width-{width}", records)
                            if width != 1:
                                cmp = compare_greedy_outputs(by_width["1"], records)
                                if not cmp["text_exact"] or any(r.get("intra_batch_diverged") for r in records):
                                    raise RuntimeError(f"Mini G8 {arm.arm_id} width {width} diverged")
                    ref_records = by_width["1"]
                    for width in widths:
                        if width == 1:
                            continue
                        w_records = by_width[str(width)]
                        intra_bad = any(r.get("intra_batch_diverged") for r in w_records)
                        cmp_res = compare_greedy_outputs(ref_records, w_records)
                        passed = bool(cmp_res["text_exact"]) and not intra_bad
                        width_checks.append(
                            {
                                "bms_format": arm.kv_format,
                                "arm_id": arm.arm_id,
                                "width": width,
                                "intra_batch_diverged": intra_bad,
                                "comparison": cmp_res,
                                "passed": passed,
                            }
                        )
                    arm_receipts[arm.arm_id] = {
                        "arm": asdict(arm),
                        "served_model": served_model,
                        "ready_s": ready_s,
                        "memory_before": mem_before,
                        "admitted_concurrency": admitted,
                        "batch_widths": widths,
                        "by_width": by_width,
                    }
                else:
                    spec_stats_before = client.get_settled_stats()
                    spec_records = _run_concurrent_width(
                        client,
                        served_model,
                        prompts,
                        width=1,
                        max_tokens=plan.max_tokens,
                    )
                    spec_stats_after = client.get_settled_stats()
                    spec_activity = extract_speculation_activity(
                        spec_stats_before,
                        spec_stats_after,
                        spec_records,
                    )
                    if mini_role is not None:
                        reference = arm_receipts[arm.arm_id.removesuffix("-spec") + "-decode"]["by_width"]["1"]
                        parity = compare_greedy_outputs(reference, spec_records)
                        _mini_g8_evidence(plan, arm, "spec", {"comparison": parity, "activity": spec_activity,
                                                            "records": spec_records})
                        if not spec_activity.get("active") or not parity["text_exact"]:
                            raise RuntimeError(f"Mini G8 {arm.arm_id} spec parity/activity failed")
                    arm_receipts[arm.arm_id] = {
                        "arm": asdict(arm),
                        "served_model": served_model,
                        "ready_s": ready_s,
                        "memory_before": mem_before,
                        "prompts": spec_records,
                        "speculation_activity": spec_activity,
                    }
                if mini_role is not None:
                    # Probes reserve the bench exclusively. Keep the concurrent chat gates intact
                    # and measure primary decode vs dSpark separately, with its own activity window.
                    before = client.get_settled_stats()
                    primary = [_mini_g8_primary(client.mini_g8_probe(served_model, [p], plan.max_tokens)[0],
                                                served_model, p) for p in prompts]
                    activity = extract_speculation_activity(before, client.get_settled_stats(), primary)
                    _mini_g8_evidence(plan, arm, "primary", {"records": primary, "activity": activity})
                    ordinary = by_width["1"] if arm.role == "decode_ref" else spec_records
                    # Tie each probe back to its original greedy stream, including IDs if exposed.
                    if len(ordinary) != len(primary) or any(
                            any(r.get(k) != p[k] for k in ("id", "prompt_sha256", "content", "finish_reason", "completion_tokens"))
                            or (r.get("reasoning_content") or "") != p["reasoning_content"]
                            or ("token_ids" in r and r["token_ids"] != p["token_ids"])
                            for r, p in zip(ordinary, primary)):
                        raise RuntimeError(f"Mini G8 {arm.arm_id} primary differs from greedy chat")
                    arm_receipts[arm.arm_id]["primary"] = primary
                    arm_receipts[arm.arm_id]["primary_activity"] = activity
                    if arm.role == "spec_cand":
                        reference = arm_receipts[arm.arm_id.removesuffix("-spec") + "-decode"]["primary"]
                        if not activity["active"]:
                            raise RuntimeError(f"Mini G8 {arm.arm_id} W1 inactive dSpark")
                        _check_mini_g8_members(primary, reference, f"{arm.arm_id} W1")
                    arm_receipts[arm.arm_id]["probe_batches"] = _mini_g8_batches(
                        client, served_model, prompts, primary, plan.max_tokens, arm)
            finally:
                tracker.teardown_all()

        # Pair decode_ref vs spec_cand for each BMS format when spec arm ran.
        for bms_fmt in plan.bms_formats:
            safe_fmt = bms_fmt.replace(":", "_")
            dec_id = f"g8-{safe_fmt}-decode"
            sp_id = f"g8-{safe_fmt}-spec"
            if dec_id in arm_receipts and sp_id in arm_receipts:
                dec_records = arm_receipts[dec_id]["by_width"]["1"]
                sp_records = arm_receipts[sp_id]["prompts"]
                spec_activity = arm_receipts[sp_id].get("speculation_activity") or {
                    "active": False,
                    "drafted_tokens": 0,
                }
                spec_active = bool(spec_activity.get("active", False))
                placement = placements.get(bms_fmt)
                if placement is not None and not placement["matched"]:
                    # A different expert placement is a different computation: never compare the text.
                    cmp_res = {
                        "text_exact": False, "confounded": True, "like_for_like": False,
                        "confound_reason": placement["reason"],
                        "output_mismatches": [], "prompt_mismatches": [], "prompts_checked": 0, "prompts_matched": False,
                    }
                else:
                    cmp_res = compare_greedy_outputs(dec_records, sp_records)
                text_exact = bool(cmp_res["text_exact"])
                if not text_exact:
                    check_status = "FAIL"
                elif not spec_active:
                    check_status = "INACTIVE_SPECULATION"
                else:
                    check_status = "PASS"
                spec_checks.append(
                    {
                        "bms_format": bms_fmt,
                        "decode_arm_id": dec_id,
                        "spec_arm_id": sp_id,
                        "comparison": cmp_res,
                        "speculation_active": spec_active,
                        "speculation_activity": spec_activity,
                        "placement": placement,
                        "status": check_status,
                        "passed": check_status == "PASS",
                    }
                )

        # 2. Execute fail-closed refusal checks.
        for spec in plan.g8_refusal_checks:
            if spec.live_launch:
                tracker.register_stop(f"g8-refusal:{spec.case_id}", stop_cmd)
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
                    excerpt = _format_timeout_output(exc, 400) if isinstance(exc, subprocess.TimeoutExpired) else ""
                    refusal_results.append(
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
                    eval_res = evaluate_fail_closed_output(
                        proc.returncode,
                        combined,
                        spec.expected_error_patterns,
                    )
                    refusal_results.append(
                        {
                            "case_id": spec.case_id,
                            "description": spec.description,
                            "command": spec.command,
                            "returncode": proc.returncode,
                            "elapsed_s": round(time.monotonic() - started, 3),
                            "refused_fail_closed": eval_res["refused_fail_closed"],
                            "matched_pattern": eval_res["matched_pattern"],
                            "forbidden_error_matched": eval_res["forbidden_error_matched"],
                            "output_excerpt": combined[:400],
                            "passed": eval_res["passed"],
                        }
                    )
            finally:
                if spec.live_launch:
                    tracker.teardown_all()
    finally:
        tracker.teardown_all()

    stage_teardown = list(tracker.events[td_start:])
    teardown_ok = all(ev.get("ok", False) for ev in stage_teardown)
    mem_ok = all(rec["memory_before"]["ok"] for rec in arm_receipts.values())
    widths_ok = bool(width_checks) and all(c["passed"] for c in width_checks)
    planned_spec_arms = sum(1 for a in plan.g8_arms if a.role == "spec_cand")
    spec_parity = evaluate_g8_spec_parity(spec_checks, spec_arms_planned=planned_spec_arms)
    refusals_ok = bool(refusal_results) and all(c["passed"] for c in refusal_results)
    verdict = (
        "PASS"
        if (widths_ok and (not spec_parity["blocks_stage"]) and refusals_ok and mem_ok and teardown_ok)
        else "FAIL"
    )

    return {
        "stage": "g8-invariance",
        "verdict": verdict,
        "batch_widths": list(plan.batch_widths),
        "admitted_widths": {
            rec["arm"]["kv_format"]: {"admitted_concurrency": rec["admitted_concurrency"], "batch_widths": rec["batch_widths"]}
            for rec in arm_receipts.values()
            if rec.get("admitted_concurrency") is not None
        },
        **({"primary_token_ids": "PASS", "concurrent_token_ids": {
            str(w): "PASS" if w in MINI_G8_ID_WIDTHS else "UNTESTED" for w in plan.batch_widths if w > 1
        }} if mini_role else {}),
        "widths_ok": widths_ok,
        "spec_decode_parity": spec_parity["spec_decode_parity"],
        "spec_vs_decode_ok": spec_parity["spec_vs_decode_ok"],
        "spec_vs_decode_tested": spec_parity["spec_vs_decode_tested"],
        "refusals_ok": refusals_ok,
        "memory_ok": mem_ok,
        "teardown_ok": teardown_ok,
        "teardown_events": stage_teardown,
        "width_checks": width_checks,
        "spec_checks": spec_checks,
        "fail_closed_checks": refusal_results,
        "arms": arm_receipts,
    }


# The G9 grant is deliberately one host/cold i4m pair. It is not a general
# Mini admission fallback, nor an authorization for hybrid, G10/G11 or G8.
MINI_G9_POOL = 8192
MINI_G9_CONTEXT = 4096
MINI_G9_HOST_BYTES = 4 << 30


def read_mini_g9_role(plan: BmsQualPlan) -> MiniG8Role:
    role = _read_mini_role_identity(
        plan, plan.mini_g9_role_receipt, "G9", required_feature="dev-mini-bms-host-qualification"
    )
    config = parse_config_file(Path(plan.effective_config_path or plan.topology.config_path))
    if (plan.family != "inkling2_mini" or plan.stages != ["g9-prefix-host"]
            or plan.topology.rtx_gpus != "1" or plan.topology.coordinator_gpus != [0]
            or plan.topology.spark_count != 0 or plan.topology.spark_hosts
            or plan.git_dirty or role.source_commit != plan.git_sha
            or plan.topology.model_id != "thinkingmachines/Inkling-2-Mini"
            or plan.topology.model_revision != "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"
            or plan.bms_formats not in (["i4m"], ["i8:i4m"]) or len(plan.g9_arms) != 2
            or not plan.g9_use_chunk1_ref or plan.g9_pool_tokens != MINI_G9_POOL
            or plan.g9_prefix_entries != 4 or plan.g9_prefix_chars != 4096
            or plan.g9_filler_chars != 8192 or plan.g9_eviction_fillers != 4
            or plan.max_tokens != 64 or plan.memory_leak_tolerance_bytes != 0):
        raise ValueError("Mini G9 requires exact current TP1 GPU0 i4m or i8:i4m cold/host pair")
    fmt = plan.bms_formats[0]
    safe_fmt = fmt.replace(":", "_")
    expected = {"CONCURRENCY": "4", "DECODE_ROWS": "64", "PREFILL_ROWS": "64",
                "PREFILL_WAVES": "1", "PREFILL_PACKING": "unrestricted",
                "MAX_CONTEXT_TOKENS": str(MINI_G9_CONTEXT), "SWA_KV_CACHE": "i8",
                "DRAFT_KV_CACHE": "fp8", "VISION": "off", "AUDIO": "off",
                "DECODE_GRAPHS": "off", "GRAPH_PREWARM": "off", "EXPERT_BACKEND": "local"}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("Mini G9 effective config differs from exact bounded recipe")
    for arm, (kind, suffix, quota, entries) in zip(plan.g9_arms, (
            ("chunk1_ref", "chunk1-ref", "0", "4"), ("candidate", "hostcache", "4GiB", "4"))):
        if (arm.stage != "g9-prefix-host" or arm.arm_id != f"g9-{safe_fmt}-{suffix}"
                or arm.role != kind or arm.kv_key != "GQA_KV_CACHE" or arm.kv_format != fmt
                or not arm.is_bms or arm.speculator != "off" or arm.decode_rows != 64
                or arm.host_cache_bytes != quota):
            raise ValueError("Mini G9 arm differs from exact cold/host pair")
        # Verify actual command overrides, not just ArmSpec labels. Preserve #493
        # matching prefill waves and all effective configuration values.
        overrides = {}
        for i, value in enumerate(arm.launch_command):
            if value == "--set":
                if i + 1 >= len(arm.launch_command) or "=" not in arm.launch_command[i + 1]:
                    raise ValueError("Mini G9 malformed launch override")
                key, val = arm.launch_command[i + 1].split("=", 1)
                if key in overrides:
                    raise ValueError(f"Mini G9 duplicate launch override {key}")
                overrides[key] = val
        settings = {**config, **overrides}
        bound = {**expected, "GQA_KV_CACHE": fmt, "SPECULATOR": "off",
                 "POOL_TOKENS": str(MINI_G9_POOL), "HOST_CACHE_BYTES": quota,
                 "PREFIX_CACHE_ENTRIES": entries, "MODEL_ID": plan.topology.model_id,
                 "MODEL_REVISION": plan.topology.model_revision, "INSTANCE": plan.topology.instance,
                 "WIP_INSTANCE": role.wip_instance, "RTX_GPUS": "1", "COORDINATOR_GPUS": "0",
                 "SPARK_COUNT": "0"}
        if any(settings.get(k) != v for k, v in bound.items()):
            raise ValueError("Mini G9 launch settings differ from exact bounded arm")
    return role


def _mini_g9_host_budget(arm: ArmSpec) -> int:
    if arm.role == "chunk1_ref" and arm.host_cache_bytes == "0":
        return 0
    if arm.role == "candidate" and arm.host_cache_bytes == "4GiB":
        return MINI_G9_HOST_BYTES
    raise ValueError("Mini G9 unbound host budget")


def parse_mini_g9_plan(text: str, topology: ClusterTopology, arm: ArmSpec) -> dict[str, Any]:
    fitted = _parse_mini_plan(text, topology, arm, host_budget=_mini_g9_host_budget(arm), scope="G9")
    if fitted["pool_tokens"] != MINI_G9_POOL:
        raise ValueError("Mini G9 fixed pool differs from actual fitted pool")
    # Nothing infers concurrency from the requested configuration or null cache_requirements.
    return fitted


def parse_mini_g9_ready(stats: Mapping[str, Any], role: MiniG8Role, arm: ArmSpec,
                        fitted: Mapping[str, Any]) -> dict[str, Any]:
    host_budget = _mini_g9_host_budget(arm)
    live = _parse_mini_ready(stats, role, arm, sequences=4, host_budget=host_budget, scope="G9")
    row = stats["memory_reconciliation"]["ready"]["devices"][0]
    if (live["pool_tokens"] != MINI_G9_POOL or live["pool_tokens"] != fitted["pool_tokens"]
            or row["provenance"]["context_tokens"] != MINI_G9_CONTEXT
            or any(not _is_nonneg_int(stats.get(k)) or stats[k] != 0
                   for k in ("active", "prefilling", "requests", "generated_tokens"))):
        raise ValueError("Mini G9 READY differs from fixed pool/context or is not fresh/idle")
    cfg, host = stats.get("host_cache_config"), stats.get("host_cache")
    if host_budget:
        if (not isinstance(cfg, Mapping) or not isinstance(host, Mapping) or not host
                or not _is_nonneg_int(cfg.get("bytes")) or cfg["bytes"] != host_budget
                or not _mini_g8_positive_int(cfg.get("chunk_bytes")) or cfg["chunk_bytes"] != 256 << 20):
            raise ValueError("Mini G9 READY lacks the actual configured host tier")
    elif "host_cache" not in stats or "host_cache_config" not in stats or host is not None or cfg is not None:
        raise ValueError("Mini G9 cold reference unexpectedly has a host tier")
    _validate_mini_g9_memory_row(row)
    return live


def _validate_mini_g9_memory_row(row: Mapping[str, Any]) -> None:
    """Strict measured READY/first-request reconciliation, not an inferred allocation claim."""
    fields = ("raw_used_bytes", "observer_bytes", "measured_bytes", "charged_bytes", "padding_bytes",
              "graph_reserve_bytes", "graph_arena_bytes", "graph_reserve_slack", "graph_arena_high_water_bytes")
    owners = row.get("owners")
    if (any(not _is_nonneg_int(row.get(k)) for k in fields)
            or row.get("drift_flag_eligible") is not True or row.get("beyond_half_padding") is not False
            or any(k not in row or row[k] is not None for k in
                   ("unavailable_reason", "drift_flag_unavailable_reason", "graph_measurement_unavailable_reason"))
            or not isinstance(owners, Mapping)
            or owners.get("device") != "rtx0" or owners.get("reserve_overridden") is not False
            or any(not _is_nonneg_int(owners.get(k)) for k in
                   ("other_bytes", "weights_bytes", "workspace_bytes", "kv_bytes"))
            or owners["other_bytes"] != 0):
        raise ValueError("Mini G9 measured reconciliation unavailable or drifted")
    actual_allocs = _collect_device_allocations(row)
    for name in (KV_BMS_STAGING_OWNER, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER):
        sizes = [size for scope, size in actual_allocs if scope == name]
        if len(sizes) != 1 or sizes[0] <= 0:
            raise ValueError(f"Mini G9 missing or duplicate BMS owner {name}")
    if any(name == RHT128_SIGN_TABLES_OWNER for name, _ in actual_allocs):
        raise ValueError("Mini G9 forbidden RHT128 owner")
    reserve = owners.get("reserve")
    if (not isinstance(reserve, list) or any(not isinstance(r, Mapping)
            or not isinstance(r.get("name"), str) or not r["name"]
            or not _is_nonneg_int(r.get("bytes")) for r in reserve)
            or len({r["name"] for r in reserve}) != len(reserve)):
        raise ValueError("Mini G9 invalid or duplicate named reserve")
    amounts = {r["name"]: r["bytes"] for r in reserve}
    delta = row["measured_bytes"] - row["charged_bytes"]
    if (row["raw_used_bytes"] - row["observer_bytes"] != row["measured_bytes"]
            or not isinstance(row.get("observer_provenance"), Mapping)
            or row["observer_provenance"].get("present") is not (row["observer_bytes"] > 0)
            or amounts.get("release padding") != row["padding_bytes"]
            or row["padding_bytes"] == 0
            or any(row[k] != 0 for k in ("graph_reserve_bytes", "graph_arena_bytes",
                                        "graph_reserve_slack", "graph_arena_high_water_bytes"))
            or sum(owners[k] for k in ("weights_bytes", "workspace_bytes", "kv_bytes", "other_bytes"))
               + sum(amounts.values()) - row["padding_bytes"] != row["charged_bytes"]
            or type(row.get("delta_vs_admitted")) is not int or row["delta_vs_admitted"] != delta
            or type(row.get("delta_vs_measured")) is not int or row["delta_vs_measured"] != delta
            or 2 * abs(delta) > row["padding_bytes"]):
        raise ValueError("Mini G9 measured named-owner reconciliation arithmetic failed")


def _validate_mini_g9_after(stats: Mapping[str, Any], ready: Mapping[str, Any]) -> None:
    rec = stats.get("memory_reconciliation")
    if (not isinstance(rec, Mapping) or type(rec.get("schema_version")) is not int
            or rec["schema_version"] != 1):
        raise ValueError("Mini G9 missing measured reconciliation")
    initial = ready["memory_reconciliation"]["ready"]["devices"][0]["provenance"]
    for stage in ("ready", "first_request"):
        snapshot = rec.get(stage)
        rows = snapshot.get("devices") if isinstance(snapshot, Mapping) else None
        if (not isinstance(snapshot, Mapping) or snapshot.get("stage") != stage
                or not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], Mapping)
                or rows[0].get("device") != "rtx0" or rows[0].get("provenance") != initial):
            raise ValueError(f"Mini G9 missing or changed measured {stage} provenance")
        _validate_mini_g9_memory_row(rows[0])


def _mini_g9_evidence(plan: BmsQualPlan, arm: ArmSpec, kind: str, value: Any) -> None:
    path = Path(plan.output_dir) / f"{MINI_G9_EVIDENCE_PREFIX}{arm.arm_id}-{kind}.json"
    _atomic_write_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def wait_mini_g9_snapshot(
    fetch: Callable[[float], Any],
    record: Callable[[Any], None],
    *,
    after_request: bool,
    expected_requests: int | None = None,
    timeout_s: float = STATS_SETTLE_TIMEOUT_S,
    poll_s: float = STATS_SETTLE_POLL_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Wait only for Mini G9 publication races, retaining the last raw reply.

    /health precedes the first scheduler publication; the stats route can overlay
    diagnostics onto its initially null value. After a request retires, the
    scheduler publishes idle counters before capturing first_request outside
    its stats lock. Neither transient qualifies an arm. A malformed published
    sample is rejected, not retried into a pass. Other stages are unchanged.
    """
    deadline = clock() + timeout_s
    while True:
        remaining = deadline - clock()
        if remaining <= 0:
            break
        raw = fetch(remaining)
        record(raw)
        if clock() > deadline:
            break
        counters = ("active", "prefilling", "requests", "generated_tokens")
        # All absent is the initial unpublished scheduler, including the
        # diagnostics-only object returned by the API. Partial/malformed
        # counters are never treated as an unpublished sample.
        unpublished = not after_request and (
            raw is None or (isinstance(raw, Mapping) and not any(k in raw for k in counters))
        )
        if not unpublished:
            if not isinstance(raw, Mapping) or any(not _is_nonneg_int(raw.get(k)) for k in counters):
                raise UnsettledStatsError("Mini G9 malformed scheduler counters")
            rec = raw.get("memory_reconciliation")
            if (not isinstance(rec, Mapping) or type(rec.get("schema_version")) is not int
                    or rec["schema_version"] != 1 or "first_request" not in rec):
                raise UnsettledStatsError("Mini G9 malformed reconciliation publication")
            if not after_request and (raw["requests"] != 0 or raw["generated_tokens"] != 0
                                      or rec["first_request"] is not None):
                raise UnsettledStatsError("Mini G9 READY is not fresh")
            if expected_requests is not None and raw["requests"] > expected_requests:
                raise UnsettledStatsError("Mini G9 unexpected concurrent retired requests")
            if raw["active"] == 0 and raw["prefilling"] == 0:
                exact = expected_requests is None or raw["requests"] == expected_requests
                if exact and (not after_request or (raw["requests"] >= 1 and rec["first_request"] is not None)):
                    return dict(raw)
        elif isinstance(raw, Mapping):
            rec = raw.get("memory_reconciliation")
            if isinstance(rec, Mapping) and rec.get("first_request") is not None:
                raise UnsettledStatsError("Mini G9 unpublished READY has stale first_request")
        if clock() + poll_s >= deadline:
            break
        sleep(poll_s)
    phase = "first_request" if after_request else "READY"
    raise UnsettledStatsError(f"Mini G9 {phase} publication not settled within {timeout_s:g}s")


def _wait_mini_g9_evidence(plan: BmsQualPlan, arm: ArmSpec, client: ServeHttpClient,
                           role: MiniG8Role, kind: str, *, after_request: bool,
                           expected_requests: int | None = None) -> dict[str, Any]:
    def record(raw: Any) -> None:
        value = raw if after_request else {"expected_role": asdict(role), "stats": raw}
        _mini_g9_evidence(plan, arm, kind, value)
    return wait_mini_g9_snapshot(client.get_stats, record, after_request=after_request,
                                 expected_requests=expected_requests)


_MINI_G9_PREFIX_COUNTERS = (
    "hits", "hit_tokens", "device_hits", "host_hits", "promotions", "mark_promotions", "captures_prompt",
    "restore_failures", "approximate_replay_hits", "approximate_lineage_hits",
    "dead_marks", "quarantined", "captures_aborted",
)
_MINI_G9_HOST_COUNTERS = (
    "device_evictions", "stores_completed", "store_bytes", "stores_failed",
    "store_drain_timeouts", "restores", "host_hits", "restore_bytes",
    "restore_failures", "restore_timeouts", "store_latency_sum_ns", "restore_latency_sum_ns",
)
_MINI_G9_PREFIX_GAUGES = (
    "pages", "pages_free", "pages_retained", "entries_prompt", "entries_turn",
    "marks_in_use", "marks_on_host", "marks_lost",
)


def _mini_g9_counters(stats: Mapping[str, Any], *, host: bool) -> dict[str, int]:
    """Typed raw counters only; no missing/null/boolean/string-to-zero coercion."""
    pc = stats.get("prefix_cache")
    hc = stats.get("host_cache")
    if (not isinstance(pc, Mapping)
            or any(not _is_nonneg_int(pc.get(k)) for k in _MINI_G9_PREFIX_COUNTERS + _MINI_G9_PREFIX_GAUGES)
            or type(pc.get("mark_family")) is not bool
            or pc["pages"] != pc["pages_free"] + pc["pages_retained"]
            or pc["marks_in_use"] + pc["marks_on_host"] !=
               (pc["entries_prompt"] + pc["entries_turn"] if pc["mark_family"] else 0)
            or any(pc[k] != 0 for k in ("restore_failures", "approximate_replay_hits",
                "approximate_lineage_hits", "dead_marks", "marks_lost", "quarantined", "captures_aborted"))):
        raise ValueError("Mini G9 invalid typed idle prefix counters/conservation")
    out = {f"prefix.{k}": pc[k] for k in _MINI_G9_PREFIX_COUNTERS}
    if host:
        cfg = stats.get("host_cache_config")
        if (not isinstance(hc, Mapping) or pc.get("host") != hc
                or not isinstance(cfg, Mapping) or not _is_nonneg_int(cfg.get("bytes"))
                or cfg["bytes"] != MINI_G9_HOST_BYTES or not _is_nonneg_int(cfg.get("chunk_bytes"))
                or cfg["chunk_bytes"] <= 0 or not _is_nonneg_int(hc.get("quota_bytes"))
                or hc["quota_bytes"] != MINI_G9_HOST_BYTES
                or any(not _is_nonneg_int(hc.get(k)) for k in _MINI_G9_HOST_COUNTERS)
                or any(hc[k] != 0 for k in ("stores_failed", "store_drain_timeouts",
                                           "restore_failures", "restore_timeouts"))):
            raise ValueError("Mini G9 invalid typed host counters or nonzero errors")
        out.update({f"host.{k}": hc[k] for k in _MINI_G9_HOST_COUNTERS})
    elif ("host_cache" not in stats or hc is not None or "host" not in pc or pc["host"] is not None
          or "host_cache_config" not in stats or stats["host_cache_config"] is not None):
        raise ValueError("Mini G9 cold arm unexpectedly reports host counters")
    return out


def _mini_g9_transition(before: Mapping[str, Any], after: Mapping[str, Any], *,
                        host: bool, hit_tokens: int, source: str) -> dict[str, int]:
    b, a = _mini_g9_counters(before, host=host), _mini_g9_counters(after, host=host)
    delta = {key: a[key] - b[key] for key in b}
    if (any(v < 0 for v in delta.values())
            or after["requests"] != before["requests"] + 1
            or after["generated_tokens"] <= before["generated_tokens"]):
        raise ValueError(f"Mini G9 stale/reset counters or unexpected request transition for {source}")
    expected = {
        "prefix.hits": int(hit_tokens > 0),
        "prefix.hit_tokens": hit_tokens,
        "prefix.device_hits": int(source == "device"),
        "prefix.host_hits": int(source in ("mark", "host")),
    }
    if any(delta[k] != v for k, v in expected.items()):
        raise ValueError(f"Mini G9 {source} hit/counter disagreement")
    if source in ("mark", "host"):
        if (delta["prefix.promotions"] != int(source == "host")
                or delta["prefix.mark_promotions"] != int(source == "mark")
                or delta["host.restores"] != 1 or delta["host.host_hits"] != 1
                or delta["host.restore_bytes"] <= 0):
            raise ValueError(f"Mini G9 inconsistent {source} promotion/hit/restore")
    else:
        if delta["prefix.promotions"] != 0 or delta["prefix.mark_promotions"] != 0:
            raise ValueError("Mini G9 unexpected promotion outside host replay")
        if host and any(delta[f"host.{k}"] != 0 for k in ("host_hits", "restores", "restore_bytes")):
            raise ValueError("Mini G9 unexpected host restore outside target replay")
    return delta


def _mini_g9_reply(reply: Mapping[str, Any], *, expected_prompt: int, hit: bool) -> int:
    usage = reply.get("raw_usage")
    if (not isinstance(usage, Mapping)
            or not _is_nonneg_int(usage.get("prompt_cache_hit_tokens"))
            or not _is_nonneg_int(usage.get("prompt_tokens"))
            or not _is_nonneg_int(usage.get("completion_tokens"))
            or usage["prompt_tokens"] != expected_prompt
            or reply.get("prompt_tokens") != expected_prompt
            or not _is_nonneg_int(reply.get("completion_tokens"))
            or reply["completion_tokens"] <= 0
            or usage["completion_tokens"] != reply["completion_tokens"]
            or usage["prompt_cache_hit_tokens"] != reply.get("prompt_cache_hit_tokens")
            or not isinstance(reply.get("content"), str)
            or not isinstance(reply.get("reasoning_content"), str)
            or not (reply["content"] or reply["reasoning_content"])
            or not isinstance(reply.get("finish_reason"), str) or not reply["finish_reason"].strip()):
        raise ValueError("Mini G9 malformed/empty completion or exact count mismatch")
    actual_hit = usage["prompt_cache_hit_tokens"]
    if not (0 <= actual_hit <= expected_prompt) or (actual_hit > 0) != hit:
        raise ValueError("Mini G9 unexpected zero/positive or invalid prefix hit")
    return actual_hit


def _mini_g9_exact_count(raw: Any) -> int:
    if (not isinstance(raw, Mapping) or raw.get("exact_token_count") is not True
            or not _is_nonneg_int(raw.get("input_tokens")) or raw["input_tokens"] <= 0):
        raise ValueError("Mini G9 missing exact serving-tokenizer count")
    return raw["input_tokens"]


def _mini_g9_filler_preflight(plan: BmsQualPlan, arm: ArmSpec, client: ServeHttpClient,
                              served_model: str, seed: str, idx: int, remaining: int
                              ) -> tuple[dict[str, Any], int]:
    """Only send a filler whose identical Chat body was exactly counted within budget."""
    attempts = []
    chars = plan.g9_filler_chars
    maximum = min(24, plan.max_tokens)
    limit = min(remaining, MINI_G9_CONTEXT - maximum)
    while chars >= 256 and limit > 0:
        filler = build_g9_filler(seed, idx, chars)
        raw = client.count_greedy_prompt_tokens(model=served_model, messages=filler["messages"], max_tokens=maximum)
        attempts.append({"chars": chars, "remaining": remaining, "prompt_sha256": filler["prompt_sha256"], "count": raw})
        _mini_g9_evidence(plan, arm, f"filler-{idx}-count", attempts)
        count = _mini_g9_exact_count(raw)
        if count <= limit:
            return filler, count
        # Count again after reducing characters. Character length is merely a
        # candidate generator, never a token estimate or authorization.
        chars //= 2
    raise RuntimeError("Mini G9 no exact-count filler fits remaining eviction budget")


def wait_mini_g9_pinned_inventory(
    fetch: Callable[[float], Any], record: Callable[[Any], None], *, not_before: float,
    timeout_s: float = 30.0, clock: Callable[[], float] = time.monotonic,
    wall: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Require two fresh periodic console inventory publications after a settled cut.

    The inventory timestamp is publish time, not sample start; the first new
    publication may straddle the cut. The next distinct coordinator sample
    starts after that publication. No prompts run while this bounded wait polls.
    """
    deadline = clock() + timeout_s
    first: float | None = None
    while clock() < deadline:
        raw = fetch(min(10.0, deadline - clock()))
        record(raw)
        if clock() > deadline:
            break
        inv = raw.get("inventory") if isinstance(raw, Mapping) else None
        if not isinstance(inv, Mapping):
            raise ValueError("Mini G9 missing pinned console inventory")
        stamp = inv.get("sampled_unix_s")
        pinned = inv.get("pinned")
        if (not _is_finite_number(stamp) or stamp > wall() + 1
                or not isinstance(pinned, Mapping) or not _is_nonneg_int(pinned.get("tracked"))):
            raise ValueError("Mini G9 invalid typed pinned inventory")
        if inv.get("stage") == "coordinator" and stamp >= not_before:
            if first is None:
                first = stamp
            elif stamp < first:
                raise ValueError("Mini G9 pinned inventory timestamp reset")
            elif stamp > first and clock() <= deadline:
                return pinned["tracked"]
        if clock() + 0.25 >= deadline:
            break
        sleep(0.25)
    raise UnsettledStatsError("Mini G9 pinned inventory did not refresh after settled cut")


def _mini_g9_pinned(plan: BmsQualPlan, arm: ArmSpec, client: ServeHttpClient, kind: str) -> int:
    cut = time.time()
    first: Any = None
    def record(raw: Any) -> None:
        nonlocal first
        inv = raw.get("inventory") if isinstance(raw, Mapping) else None
        if (first is None and isinstance(inv, Mapping) and inv.get("stage") == "coordinator"
                and _is_finite_number(inv.get("sampled_unix_s")) and inv["sampled_unix_s"] >= cut):
            first = raw
        _mini_g9_evidence(plan, arm, f"{kind}-pinned",
                          {"not_before": cut, "first_fresh": first, "latest": raw})
    return wait_mini_g9_pinned_inventory(client.get_mini_g9_pinned_inventory, record, not_before=cut)


def _mini_g9_quiet_recheck(plan: BmsQualPlan, arm: ArmSpec, client: ServeHttpClient,
                            role: MiniG8Role, before: Mapping[str, Any], *, host: bool) -> None:
    n = before["requests"]
    after = _wait_mini_g9_evidence(plan, arm, client, role, "after-pinned-cut" if n > 0 else "before-pinned-cut",
                                   after_request=n > 0, expected_requests=n)
    counters_before = _mini_g9_counters(before, host=host)
    counters_after = _mini_g9_counters(after, host=host)
    # Store completions can settle asynchronously, but no new hit/restore
    # or generated rows may occur during the pinned inventory observation.
    exact = ("prefix.hits", "prefix.hit_tokens", "prefix.device_hits", "prefix.host_hits",
             "prefix.promotions", "prefix.mark_promotions")
    if host:
        exact += ("host.host_hits", "host.restores", "host.restore_bytes")
    if (after["generated_tokens"] != before["generated_tokens"]
            or after.get("memory_reconciliation") != before.get("memory_reconciliation")
            or any(counters_after[k] < v for k, v in counters_before.items())
            or any(counters_after[k] != counters_before[k] for k in exact)):
        raise ValueError("Mini G9 unexpected traffic/reset during pinned inventory observation")


def _mini_g9_state(plan: BmsQualPlan, arm: ArmSpec, hit: int, run_subprocess: Callable) -> dict:
    """Compare a fresh seed with either one device hit or mark-only and full host hits."""
    proc = run_subprocess(["docker", "logs", coordinator_container_name(plan.topology.instance)],
                          capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode:
        raise RuntimeError("Mini G9 could not read coordinator state witnesses")
    records = []
    for line in proc.stderr.splitlines() + proc.stdout.splitlines():
        if not line.startswith("MINI_G9_STATE "):
            continue
        _, event, fmt, pos, *hashes = line.split()
        if (fmt != arm.kv_format or event not in ("capture", "restore") or len(hashes) != 4
                or not all(re.fullmatch("[0-9a-f]{64}", h) for h in hashes)):
            raise ValueError("Mini G9 malformed state witness")
        records.append({"event": event, "format": fmt, "position": int(pos),
                        **dict(zip(("kv", "staging", "swa", "conv"), hashes))})
    _mini_g9_evidence(plan, arm, "state", {"hit": hit, "records": records})
    return _validate_mini_g9_state(records, arm.role, hit)


def _validate_mini_g9_state(records: list[dict], role: str, hit: int) -> dict:
    restores = [i for i, r in enumerate(records) if r["event"] == "restore"]
    sources = ("device",) if role == "chunk1_ref" else ("mark", "host")
    if len(restores) != len(sources) or hit <= 64 or hit % 64 == 0:
        raise ValueError("Mini G9 requires all state restores with sealed pages and live staging")
    # Ignore turn-end marks and later captures, even if fillers have the same length.
    seeds = [r for r in records[:restores[0]] if r["position"] == hit]
    if len(seeds) != 1:
        raise ValueError("Mini G9 missing or ambiguous cold seed at restored position")
    for source, index in zip(sources, restores):
        if records[index] != {**seeds[0], "event": "restore"}:
            raise ValueError(f"Mini G9 {source} state differs from cold seed at {hit}")
    return seeds[0]


def run_g9_prefix_host_stage(
    plan: BmsQualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G9: Exact Prefix-Cache Restore + Host Offload (`HOST_CACHE_BYTES > 0`)."""
    ensure_effective_config_written(plan)
    td_start = len(tracker.events)
    g9_seed = plan.pair_seeds["g9-prefix-host"][0]
    workload = build_g9_workload(g9_seed, plan.g9_prefix_chars, plan.g9_eviction_fillers)
    target = workload["target"]
    arm_receipts: dict[str, dict[str, Any]] = {}

    try:
        mini_role = read_mini_g9_role(plan) if plan.family == "inkling2_mini" else None
        mini_fits = {}
        arms = plan.g9_arms
        control_state = None
        if mini_role is not None:
            client.preflight_mini_g9_console_secret()
            arms = [replace(arm, launch_env={**arm.launch_env, "CUTEAFD_PRIVATE_MINI_G9": "1"})
                    for arm in arms]
            for arm in arms:
                text = _read_launch_report_text(arm, run_subprocess=run_subprocess)
                _mini_g9_evidence(plan, arm, "plan", {"stdout": text})
                mini_fits[arm.arm_id] = parse_mini_g9_plan(text, plan.topology, arm)
        for arm in arms:
            try:
                if mini_role is None:
                    launch_report = read_launch_report(arm, run_subprocess=run_subprocess)
                    pool_tokens = None if arm.role == "chunk1_ref" else launch_report.pool_tokens
                    onboard_layers = launch_report.onboard_layers
                else:
                    fitted = mini_fits[arm.arm_id]
                    pool_tokens = None  # supplied only by fresh READY, below
                    onboard_layers = fitted["onboard_layers"]
                ready_s = _launch_arm(
                    arm,
                    tracker,
                    client,
                    ready_timeout_s=plan.ready_timeout_s,
                    run_subprocess=run_subprocess,
                )
                raw_ready = None
                if mini_role is not None:
                    raw_ready = _wait_mini_g9_evidence(plan, arm, client, mini_role, "ready", after_request=False)
                    identity = _verify_mini_container(plan, mini_role, run_subprocess, "G9")
                    _mini_g9_evidence(plan, arm, "container", identity)
                    live = parse_mini_g9_ready(raw_ready, mini_role, arm, fitted)
                    if arm.role != "chunk1_ref":
                        pool_tokens = live["pool_tokens"]
                    ready_owners = audit_bms_memory_ledger(
                        raw_ready, require_bms_owners=arm.expected_bms_owners,
                        forbid_bms_owners=arm.forbidden_bms_owners,
                    )
                    _mini_g9_evidence(plan, arm, "ready-owners", ready_owners)
                    if not ready_owners["ok"]:
                        raise RuntimeError(f"Mini G9 {arm.arm_id} READY BMS owners failed")
                served_model = client.get_model_id()
                if mini_role is not None and served_model != plan.topology.model_id:
                    raise RuntimeError(f"Mini G9 unexpected live model: {served_model!r}")
                mem_before = audit_bms_memory_ledger(
                    client.get_memory_snapshot(),
                    require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                )
                target_count = None
                raw_kwargs = {"raw_cache_usage": True} if mini_role is not None else {}
                if mini_role is not None:
                    if not mem_before["ok"]:
                        raise RuntimeError(f"Mini G9 {arm.arm_id} READY memory ledger failed")
                    initial = _mini_g9_counters(raw_ready, host=arm.role == "candidate")
                    prefix = raw_ready["prefix_cache"]
                    if any(initial.values()) or any(prefix[k] for k in ("entries_prompt", "entries_turn", "pages_retained")):
                        raise ValueError("Mini G9 READY cache counters are not fresh")
                    mem_before["pinned_tracked_bytes"] = _mini_g9_pinned(plan, arm, client, "before")
                    _mini_g9_quiet_recheck(plan, arm, client, mini_role, raw_ready, host=arm.role == "candidate")
                    raw_count = client.count_greedy_prompt_tokens(
                        model=served_model, messages=target["messages"], max_tokens=plan.max_tokens)
                    _mini_g9_evidence(plan, arm, "target-count",
                                      {"prompt_sha256": target["prompt_sha256"], "count": raw_count})
                    target_count = _mini_g9_exact_count(raw_count)
                    if target_count + plan.max_tokens > MINI_G9_CONTEXT:
                        raise ValueError("Mini G9 exact target count exceeds context")
                if arm.role == "chunk1_ref":
                    ref_reply = client.chat_completion_greedy(
                        model=served_model,
                        messages=target["messages"],
                        max_tokens=plan.max_tokens, **raw_kwargs,
                    )
                    ref_record = {
                        "id": target["id"],
                        "nonce": target["nonce"],
                        "prompt_sha256": target["prompt_sha256"],
                        **ref_reply,
                    }
                    if mini_role is not None:
                        _mini_g9_evidence(plan, arm, "reference-reply", ref_record)
                        _mini_g9_reply(ref_record, expected_prompt=target_count, hit=False)
                        after = _wait_mini_g9_evidence(plan, arm, client, mini_role, "after",
                                                      after_request=True, expected_requests=1)
                        _validate_mini_g9_after(after, raw_ready)
                        _mini_g9_transition(raw_ready, after, host=False, hit_tokens=0, source="cold")
                        device = {
                            "id": target["id"],
                            "nonce": target["nonce"],
                            "prompt_sha256": target["prompt_sha256"],
                            **client.chat_completion_greedy(
                                model=served_model, messages=target["messages"], max_tokens=plan.max_tokens, **raw_kwargs),
                        }
                        _mini_g9_evidence(plan, arm, "device-only-reply", device)
                        control_hit = _mini_g9_reply(device, expected_prompt=target_count, hit=True)
                        if not compare_greedy_outputs([ref_record], [device])["text_exact"]:
                            raise ValueError("Mini G9 device-only repeat differs from cold reference")
                        seed_cut = after
                        after = _wait_mini_g9_evidence(plan, arm, client, mini_role, "device-only",
                                                      after_request=True, expected_requests=2)
                        _validate_mini_g9_after(after, raw_ready)
                        device_delta = _mini_g9_transition(seed_cut, after, host=False, hit_tokens=control_hit,
                                                           source="device")
                        control_state = _mini_g9_state(plan, arm, control_hit, run_subprocess)
                    mem_after = audit_bms_memory_ledger(
                        client.get_memory_snapshot(),
                        require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                    )
                    if mini_role is not None:
                        mem_after["pinned_tracked_bytes"] = _mini_g9_pinned(plan, arm, client, "after")
                        _mini_g9_quiet_recheck(plan, arm, client, mini_role, after, host=False)
                    leak_audit = check_bms_memory_leak(
                        mem_before, mem_after, tolerance_bytes=plan.memory_leak_tolerance_bytes
                    )
                    if mini_role is not None and not leak_audit["ok"]:
                        raise ValueError("Mini G9 cold memory/pinned reconciliation drift")
                    arm_receipts[arm.arm_id] = {
                        "arm": asdict(arm),
                        "served_model": served_model,
                        "ready_s": ready_s,
                        "reference": ref_record,
                        **({"device_only": device, "device_delta": device_delta,
                            "state": control_state} if mini_role is not None else {}),
                        "onboard_layers": onboard_layers,
                        "memory_before": mem_before,
                        "memory_after": mem_after,
                        "memory_leak": leak_audit,
                    }
                    continue

                stats_before = raw_ready if raw_ready is not None else client.get_settled_stats()
                # Step A: Seed long target prefix.
                seed_reply = client.chat_completion_greedy(
                    model=served_model,
                    messages=target["messages"],
                    max_tokens=plan.max_tokens, **raw_kwargs,
                )
                seed_record = {
                    "id": target["id"],
                    "nonce": target["nonce"],
                    "prompt_sha256": target["prompt_sha256"],
                    **seed_reply,
                }
                if mini_role is not None:
                    _mini_g9_evidence(plan, arm, "seed-reply", seed_record)
                    _mini_g9_reply(seed_record, expected_prompt=target_count, hit=False)
                    cold = arm_receipts[plan.g9_arms[0].arm_id]["reference"]
                    if (cold["prompt_tokens"] != target_count
                            or not compare_greedy_outputs([cold], [seed_record])["text_exact"]):
                        raise ValueError("Mini G9 candidate seed differs from exact cold reference")
                    after_seed = _wait_mini_g9_evidence(plan, arm, client, mini_role, "after-seed",
                                                       after_request=True, expected_requests=1)
                    _validate_mini_g9_after(after_seed, raw_ready)
                    _mini_g9_transition(raw_ready, after_seed, host=True, hit_tokens=0, source="cold")
                # Step B: The KV is resident. Mini restores its positional mark from host.
                device_repeat_reply = client.chat_completion_greedy(
                    model=served_model,
                    messages=target["messages"],
                    max_tokens=plan.max_tokens, **raw_kwargs,
                )
                device_repeat_record = {
                    "id": target["id"],
                    "nonce": target["nonce"],
                    "prompt_sha256": target["prompt_sha256"],
                    **device_repeat_reply,
                }
                if mini_role is not None:
                    _mini_g9_evidence(plan, arm, "device-repeat-reply", device_repeat_record)
                    device_hit = _mini_g9_reply(device_repeat_record, expected_prompt=target_count, hit=True)
                    if not compare_greedy_outputs([seed_record], [device_repeat_record])["text_exact"]:
                        raise ValueError("Mini G9 immediate host-mark repeat differs from seed")
                    after_repeat = _wait_mini_g9_evidence(plan, arm, client, mini_role, "after-repeat",
                                                         after_request=True, expected_requests=2)
                    _validate_mini_g9_after(after_repeat, raw_ready)
                    if device_hit != control_hit:
                        raise ValueError("Mini G9 mark-only and device-only hit lengths differ")
                    mark_delta = _mini_g9_transition(after_seed, after_repeat, host=True, hit_tokens=device_hit, source="mark")
                    latest = after_repeat
                # Step C: Send distinct cold fillers until the device evicts into the host tier
                # (the target is the least recently used entry, so it spills first, and stopping
                # there keeps it resident on the host), bounded by prompts past the admitted pool.
                assert pool_tokens is not None
                eviction_target = ((5 * pool_tokens) // 4 if mini_role is not None
                                   else math.ceil(G9_EVICTION_POOL_FACTOR * pool_tokens))
                base_hc = stats_before.get("host_cache") if isinstance(stats_before.get("host_cache"), Mapping) else {}
                filler_records: list[dict[str, Any]] = []
                filler_tokens = 0
                evicted = False
                filler_chars = plan.g9_filler_chars
                while not evicted and (filler_tokens < eviction_target if mini_role is not None
                                       else (len(filler_records) < plan.g9_eviction_fillers or filler_tokens < eviction_target)):
                    if len(filler_records) >= G9_MAX_EVICTION_FILLERS:
                        break
                    counted = None
                    if mini_role is not None:
                        filler, counted = _mini_g9_filler_preflight(
                            plan, arm, client, served_model, g9_seed, len(filler_records), eviction_target - filler_tokens)
                    else:
                        if filler_records and len(filler_records) >= plan.g9_eviction_fillers:
                            # Generic families retain the nominal character sizing target.
                            chars_per_token = filler_chars / filler_records[-1]["prompt_tokens"]
                            remaining = eviction_target - filler_tokens
                            filler_chars = max(256, min(plan.g9_filler_chars, math.ceil(remaining * chars_per_token)))
                        filler = build_g9_filler(g9_seed, len(filler_records), filler_chars)
                    freply = client.chat_completion_greedy(
                        model=served_model,
                        messages=filler["messages"],
                        max_tokens=min(24, plan.max_tokens), **raw_kwargs,
                    )
                    if mini_role is not None:
                        _mini_g9_evidence(plan, arm, f"filler-{len(filler_records)}-reply",
                                          {"prompt_sha256": filler["prompt_sha256"], **freply})
                        _mini_g9_reply(freply, expected_prompt=counted, hit=False)
                        if filler_tokens + counted > eviction_target:
                            raise ValueError("Mini G9 exact filler budget exceeded")
                    prompt_tokens_f = int(freply.get("prompt_tokens") or 0)
                    if prompt_tokens_f <= 0:
                        raise RuntimeError(f"G9 filler {filler['id']} reported no prompt_tokens; cannot size eviction")
                    filler_tokens += prompt_tokens_f
                    filler_records.append(
                        {
                            "id": filler["id"],
                            "nonce": filler["nonce"],
                            "prompt_sha256": filler["prompt_sha256"],
                            "prompt_tokens": prompt_tokens_f,
                            "prompt_cache_hit_tokens": freply.get("prompt_cache_hit_tokens"),
                            "finish_reason": freply.get("finish_reason"),
                        }
                    )
                    if mini_role is not None:
                        now = _wait_mini_g9_evidence(plan, arm, client, mini_role,
                                                    f"after-filler-{len(filler_records)-1}", after_request=True,
                                                    expected_requests=2 + len(filler_records))
                        _validate_mini_g9_after(now, raw_ready)
                        _mini_g9_transition(latest, now, host=True, hit_tokens=0, source="cold")
                        latest = now
                        hc_now = now["host_cache"]
                        # Turn-only eviction cannot establish prompt displacement.
                        pc, start = now["prefix_cache"], after_repeat["prefix_cache"]
                        captured = pc["captures_prompt"] - start["captures_prompt"]
                        evicted = (pc["entries_prompt"] < start["entries_prompt"] + captured
                                   and hc_now["device_evictions"] > after_repeat["host_cache"]["device_evictions"]
                                   and hc_now["stores_completed"] > base_hc["stores_completed"]
                                   and hc_now["store_bytes"] > base_hc["store_bytes"])
                    else:
                        hc_now = client.get_stats().get("host_cache")
                        if isinstance(hc_now, Mapping):
                            evicted = all(
                                int(hc_now.get(key) or 0) > int(base_hc.get(key) or 0)
                                for key in ("device_evictions", "stores_completed")
                            )
                if mini_role is not None:
                    if not evicted:
                        raise RuntimeError("Mini G9 eviction not exercised within exact filler budget")
                    stats_post_evict = latest
                    _mini_g9_evidence(plan, arm, "post-evict", stats_post_evict)
                else:
                    stats_post_evict = client.get_settled_stats()
                # Step D: Re-submit exact target prefix to trigger host-tier restore.
                restore_reply = client.chat_completion_greedy(
                    model=served_model,
                    messages=target["messages"],
                    max_tokens=plan.max_tokens, **raw_kwargs,
                )
                restore_record = {
                    "id": target["id"],
                    "nonce": target["nonce"],
                    "prompt_sha256": target["prompt_sha256"],
                    **restore_reply,
                }

                if mini_role is not None:
                    _mini_g9_evidence(plan, arm, "restore-reply", restore_record)
                    restore_hit = _mini_g9_reply(restore_record, expected_prompt=target_count, hit=True)
                    stats_after = _wait_mini_g9_evidence(plan, arm, client, mini_role, "after", after_request=True,
                                                        expected_requests=3 + len(filler_records))
                    _validate_mini_g9_after(stats_after, raw_ready)
                    full_delta = _mini_g9_transition(stats_post_evict, stats_after, host=True, hit_tokens=restore_hit, source="host")
                    if full_delta["host.restore_bytes"] <= mark_delta["host.restore_bytes"]:
                        raise ValueError("Mini G9 full restore did not exceed mark-only bytes")
                    if arm.kv_format == "i8:i4m":
                        # Mini positional marks carry SWA rings and the open BMS page.
                        # Fully evicted entries leave the device table (and its marks_on_host gauge).
                        for cut in (after_repeat, stats_after):
                            pc = cut["prefix_cache"]
                            if not pc["mark_family"] or not (pc["marks_in_use"] + pc["marks_on_host"]):
                                raise ValueError("Mini G9 missing mixed-format positional marks")
                    if restore_hit != device_hit:
                        raise ValueError("Mini G9 host restore did not reuse the full mark-repeat hit")
                    host_state = _mini_g9_state(plan, arm, restore_hit, run_subprocess)
                    if host_state != control_state:
                        raise ValueError("Mini G9 host seed state differs from device-only control")
                    if not compare_greedy_outputs([seed_record], [restore_record])["text_exact"]:
                        raise ValueError("Mini G9 host restore differs from seed/cold reference")
                else:
                    stats_after = client.get_settled_stats()
                hc_metrics = compute_hostcache_metrics(
                    stats_before,
                    stats_after,
                    post_evict_stats=stats_post_evict,
                    stats_exempt=plan.family_spec.host_cache_stats_exempt,
                )
                device_exact = compare_greedy_outputs([seed_record], [device_repeat_record])
                host_exact = compare_greedy_outputs([seed_record], [restore_record])

                hit_tokens = int(restore_record.get("prompt_cache_hit_tokens") or 0)
                prompt_tokens = int(restore_record.get("prompt_tokens") or 0)
                prefix_hit_ok = hit_tokens > 0 and (prompt_tokens == 0 or hit_tokens <= prompt_tokens)

                mem_after = audit_bms_memory_ledger(
                    client.get_memory_snapshot(),
                    require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                )
                if mini_role is not None:
                    mem_after["pinned_tracked_bytes"] = _mini_g9_pinned(plan, arm, client, "after")
                    _mini_g9_quiet_recheck(plan, arm, client, mini_role, stats_after, host=True)
                leak_audit = check_bms_memory_leak(
                    mem_before, mem_after, tolerance_bytes=plan.memory_leak_tolerance_bytes
                )

                if mini_role is not None and not leak_audit["ok"]:
                    raise ValueError("Mini G9 candidate memory/pinned reconciliation drift")
                host_tier = host_tier_exercise(hc_metrics, eviction_target=eviction_target, filler_tokens=filler_tokens)
                arm_receipts[arm.arm_id] = {
                    "arm": asdict(arm),
                    "served_model": served_model,
                    "ready_s": ready_s,
                    "onboard_layers": onboard_layers,
                    "eviction": {
                        "admitted_pool_tokens": pool_tokens,
                        "target_tokens": eviction_target,
                        "filler_tokens": filler_tokens,
                        "fillers": len(filler_records),
                        "evicted": evicted,
                    },
                    "host_tier": host_tier,
                    "seed": seed_record,
                    "device_repeat": device_repeat_record,
                    **({"repeat_source": "device KV with host mark", "mark_delta": mark_delta,
                        "full_delta": full_delta, "state": host_state} if mini_role is not None else {}),
                    "fillers": filler_records,
                    "restore": restore_record,
                    "within_arm_device_exact": device_exact,
                    "within_arm_host_exact": host_exact,
                    "prefix_hit_ok": prefix_hit_ok,
                    "prefix_hit_ratio": _safe_ratio(hit_tokens, prompt_tokens),
                    "host_cache": hc_metrics,
                    "post_evict_host_cache": stats_post_evict.get("host_cache"),
                    "memory_before": mem_before,
                    "memory_after": mem_after,
                    "memory_leak": leak_audit,
                }
            finally:
                tracker.teardown_all()
    finally:
        tracker.teardown_all()

    comparisons: list[dict[str, Any]] = []
    for bms_fmt in plan.bms_formats:
        safe_fmt = bms_fmt.replace(":", "_")
        hc_id = f"g9-{safe_fmt}-hostcache"
        ref_id = f"g9-{safe_fmt}-chunk1-ref"
        hc_rec = arm_receipts[hc_id]
        ref_rec = arm_receipts.get(ref_id)
        vs_chunk1_exact: dict[str, Any] | None = None
        chunk1_ok = True
        placement_ok, placement_reason = (True, None) if ref_rec is None else placement_verdict(
            ref_rec.get("onboard_layers"), hc_rec.get("onboard_layers"),
            spark_count=plan.topology.spark_count, names=("reference", "cache arm"))
        if not placement_ok:
            # A different or unknown expert placement is a different computation: never compare the text.
            vs_chunk1_exact = {
                "text_exact": False, "confounded": True, "like_for_like": False,
                "confound_reason": placement_reason,
                "output_mismatches": [], "prompt_mismatches": [], "prompts_checked": 0, "prompts_matched": False,
            }
            chunk1_ok = False
        elif ref_rec is not None:
            vs_chunk1_exact = compare_greedy_outputs([ref_rec["reference"]], [hc_rec["restore"]])
            chunk1_ok = bool(vs_chunk1_exact["text_exact"]) and bool(ref_rec["memory_leak"]["ok"])

        within_ok = bool(
            hc_rec["within_arm_device_exact"]["text_exact"]
            and hc_rec["within_arm_host_exact"]["text_exact"]
        )
        exercised = hc_rec["host_tier"]["exercised"]
        mem_ok = bool(hc_rec["memory_leak"]["ok"])
        verdict, hc_ok, host_tier_status = g9_comparison_verdict(
            within_ok=within_ok,
            chunk1_ok=chunk1_ok,
            memory_ok=mem_ok,
            host_checks_ok=bool(hc_rec["host_cache"]["ok"] and hc_rec["prefix_hit_ok"]),
            exercised=exercised,
        )
        comparisons.append(
            {
                "bms_format": bms_fmt,
                "hostcache_arm_id": hc_id,
                "chunk1_ref_arm_id": ref_id if ref_rec is not None else None,
                "within_arm_exact_ok": within_ok,
                "vs_chunk1_ref_exact": vs_chunk1_exact,
                "chunk1_ref_ok": chunk1_ok,
                "host_cache_ok": hc_ok,
                "host_tier_exercised": exercised,
                "host_tier_status": host_tier_status,
                "host_tier_reason": hc_rec["host_tier"]["reason"],
                "memory_ok": mem_ok,
                "verdict": verdict,
            }
        )

    stage_teardown = list(tracker.events[td_start:])
    teardown_ok = all(ev.get("ok", False) for ev in stage_teardown)
    stage_verdict = g9_stage_verdict([c["verdict"] for c in comparisons], teardown_ok=teardown_ok)

    return {
        "stage": "g9-prefix-host",
        "verdict": stage_verdict,
        "reuse_rule": plan.family_spec.reuse_rule,
        "teardown_ok": teardown_ok,
        "teardown_events": stage_teardown,
        "comparisons": comparisons,
        "arms": arm_receipts,
    }


def _cuteafd_paths() -> Any:
    """scripts/lib/cuteafd_paths.py: the swarm's cache and build roots."""
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "lib"))
    try:
        import cuteafd_paths  # noqa: PLC0415
    finally:
        sys.path.pop(0)
    return cuteafd_paths


def g10_dump_root(session_id: str, *, env: Mapping[str, str] | None = None) -> Path:
    """Where G10 fidelity arms' servers write probe rows (`PROBE_DUMP_ROOT`, `--dump-dir`): this
    session's scratch under the cache root, on the coordinator's local disk. Teardown removes it."""
    environ = dict(os.environ if env is None else env)
    return _cuteafd_paths().cache_root(start=REPO_ROOT, env=environ) / "bms-qual" / session_id


def resolve_cuteafd_bin(plan: BmsQualPlan, *, which: Callable[[str], str | None] = shutil.which) -> str:
    """The cuteafd that runs G10 `bench fidelity run`: --cuteafd-bin as given, else cuteafd on
    PATH, else the sealed WIP slot's own binary (the runner that slot's build shipped)."""
    if plan.cuteafd_bin:
        return plan.cuteafd_bin
    found = which("cuteafd")
    if found:
        return found
    config = parse_config_file(Path(plan.effective_config_path or plan.topology.config_path))
    root = config.get("WIP_ROOT", "").strip()
    if not root:
        instance = config.get("WIP_INSTANCE", "").strip()
        root = str(_cuteafd_paths().builds_root(REPO_ROOT) / ("wip" + (f"-{instance}" if instance else "")))
    binary = Path(root) / "slots" / plan.wip_slot / "coordinator" / "workspace" / ".cuteafd-wip" / "cuteafd"
    if not binary.is_file():
        raise FileNotFoundError(
            f"cuteafd is not on PATH and WIP slot {plan.wip_slot!r} has no sealed binary at {binary}; "
            "pass --cuteafd-bin"
        )
    return str(binary)


def _invoke_fidelity_for_arm(
    plan: BmsQualPlan,
    arm: ArmSpec,
    *,
    output_dir: Path,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]],
) -> dict[str, Any]:
    """Obtains, validates metadata, and strictly parses generated-row `fidelity.rs` `verdict()` for one G10 arm."""
    precomputed = (
        plan.fidelity_baseline_json
        if arm.role == "baseline"
        else plan.fidelity_candidate_json_map.get(arm.kv_format)
    )
    if precomputed:
        raw_payload = json.loads(Path(precomputed).read_text(encoding="utf-8"))
        meta = validate_fidelity_artifact_metadata(
            raw_payload,
            expected_kv_format=arm.kv_format,
            expected_kv_key=arm.kv_key,
            expected_model_id=plan.topology.model_id,
            expected_model_revision=plan.topology.model_revision,
            expected_tier=plan.fidelity_tier,
            strict_required=True,
            source_label=f"precomputed fidelity artifact {precomputed} ({arm.arm_id})",
        )
        parsed = parse_generated_row_verdict(raw_payload)
        return {"source": str(precomputed), "metadata": meta, "parsed": parsed}

    fid_out = output_dir / f"fidelity-{arm.arm_id}.json"
    cmd = [
        resolve_cuteafd_bin(plan),
        "bench",
        "fidelity",
        "run",
        "--url",
        plan.topology.base_url,
        "--tier",
        plan.fidelity_tier,
        "--arm",
        arm.arm_id,
        "--out",
        str(fid_out),
        "--dump-dir",
        str(Path(plan.g10_dump_root) / arm.arm_id),
    ]
    extra: dict[str, Any] = {}
    if plan.topology.api_key_file:
        # The CLI takes the path verbatim (no ~ expansion).
        cmd += ["--api-key-file", str(Path(plan.topology.api_key_file).expanduser())]
        # The CLI refuses --api-key-file together with CUTEAFD_API_KEY.
        if "CUTEAFD_API_KEY" in os.environ:
            extra["env"] = {k: v for k, v in os.environ.items() if k != "CUTEAFD_API_KEY"}

    proc = run_subprocess(
        cmd,
        **extra,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=max(300.0, plan.request_timeout_s * 3.0),
        check=False,
    )
    if proc.returncode != 0 and not fid_out.is_file():
        tail = output_tails(proc.stderr, proc.stdout, 600)
        raise RuntimeError(f"fidelity command failed for {arm.arm_id} (rc={proc.returncode}): {tail}")
    if not fid_out.is_file():
        raise FileNotFoundError(f"fidelity command did not write expected output file {fid_out}")
    raw_payload = json.loads(fid_out.read_text(encoding="utf-8"))
    meta = validate_fidelity_artifact_metadata(
        raw_payload,
        expected_kv_format=arm.kv_format,
        expected_kv_key=arm.kv_key,
        expected_model_id=plan.topology.model_id,
        expected_model_revision=plan.topology.model_revision,
        expected_tier=plan.fidelity_tier,
        strict_required=False,
        source_label=f"live fidelity artifact {fid_out} ({arm.arm_id})",
    )
    parsed = parse_generated_row_verdict(raw_payload)
    # Fail closed if the binary returned non-zero even if JSON claimed pass.
    if proc.returncode != 0 and parsed["pass"]:
        raise RuntimeError(
            f"fidelity command exited rc={proc.returncode} while JSON reported pass=True for {arm.arm_id}"
        )
    return {
        "source": str(fid_out),
        "command": cmd,
        "returncode": proc.returncode,
        "metadata": meta,
        "parsed": parsed,
    }


# Only inspect inherited launch knobs. The process environment may contain credentials.
_G10_INHERITED_KEYS = (
    "CONCURRENCY", "PREFIX_CACHE_ENTRIES", "PREFILL_PACKING", "PREFILL_WAVES",
    "PREFILL_BATCH_TOKENS", "DECODE_ROWS", "DECODE_GRAPHS", "ATTENTION_PRECISION",
    "POOL_TOKENS", "KV_POOL_SIZE", "HOST_CACHE_BYTES", "MAX_CONTEXT_TOKENS",
    "MAX_OUTPUT_TOKENS", "RTX_EXPERT_LAYERS", "SPECULATOR", "MODEL_ID", "MODEL_REVISION",
    "GQA_KV_CACHE", "MLA_KV_CACHE", "SWA_KV_CACHE", "DRAFT_KV_CACHE",
)


def _matched_g10_inputs(arm: ArmSpec) -> dict[str, Any]:
    """Snapshot launch inputs before calibration, cold N=1 and batch (including in-place edits)."""
    return {
        "launch_command": tuple(arm.launch_command),
        "launch_env": {**{key: os.environ.get(key) for key in _G10_INHERITED_KEYS},
                       **arm.launch_env},
        "config_path": arm.config_path,
        "config_sha256": hashlib.sha256(Path(arm.config_path).read_bytes()).hexdigest(),
        "nonce_seed": arm.nonce_seed,
        "kv_key": arm.kv_key,
        "golden_control": arm.golden_control,
    }


def _require_matched_g10_inputs(arm: ArmSpec, reference: Mapping[str, Any]) -> None:
    current = _matched_g10_inputs(arm)
    changed = [key for key in current if current[key] != reference[key]]
    if changed:
        # Avoid logging command/environment values which may contain secrets.
        raise ValueError(f"{arm.arm_id}: stale matched G10 reference, changed {', '.join(changed)}")


def run_g10_fidelity_memory_stage(
    plan: BmsQualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    output_dir: Path,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G10: Generated-row `fidelity.rs` `verdict()`, Golden N=1 vs N boundaries, and `/v1/memory` reconcile."""
    ensure_effective_config_written(plan)
    td_start = len(tracker.events)
    g10_seed = plan.pair_seeds["g10-fidelity-memory"][0]
    arm_receipts: dict[str, dict[str, Any]] = {}
    golden_results: list[dict[str, Any]] = []
    n1_boundaries: dict[str, dict[int, dict[str, Any]]] = {}
    matched_inputs: dict[str, dict[str, Any]] = {}
    control_errors: dict[str, str] = {}

    try:
        for arm in plan.g10_arms:
            events_start = len(tracker.events)
            try:
                try:
                    matched = plan.golden_reference == "matched" and arm.role != "baseline"
                    if matched:
                        if arm.role == "golden_n1_ref":
                            if arm.kv_format in matched_inputs:
                                raise ValueError(f"{arm.arm_id}: duplicate matched G10 reference")
                            matched_inputs[arm.kv_format] = _matched_g10_inputs(arm)
                        elif arm.golden_control and f"{arm.arm_id}-n1-ref" in control_errors:
                            raise ValueError(f"{arm.arm_id}: skipped batch because its N=1 control reference failed")
                        elif arm.kv_format not in matched_inputs:
                            raise ValueError(f"{arm.arm_id}: missing matched G10 reference")
                        else:
                            _require_matched_g10_inputs(arm, matched_inputs[arm.kv_format])
                    if any(part == f"PROBE_DUMP_ROOT={plan.g10_dump_root}" for part in arm.launch_command):
                        # The launcher mounts an existing directory; teardown removes it after the
                        # arm's server stops (registered first, so it runs after the stop).
                        Path(plan.g10_dump_root).mkdir(parents=True, exist_ok=True)
                        tracker.register_stop(
                            f"cleanup:{arm.arm_id}:probe-rows",
                            remove_tree_command(plan.g10_dump_root, str(Path(plan.g10_dump_root).parent)),
                        )
                    ready_s = _launch_arm(
                        arm,
                        tracker,
                        client,
                        ready_timeout_s=plan.ready_timeout_s,
                        run_subprocess=run_subprocess,
                    )
                    if matched:
                        _require_matched_g10_inputs(arm, matched_inputs[arm.kv_format])
                    # Each launch intentionally replaces the process. /v1/models exposes a model
                    # ID, which cannot certify process freshness or checkpoint contents.
                    served_model = client.get_model_id()
                    mem_before = audit_bms_memory_ledger(
                        client.get_memory_snapshot(),
                        require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                    )

                    if matched and arm.role != "golden_n1_ref":
                        ref = arm_receipts.get(f"{arm.arm_id}-n1-ref")
                        if ref is None or ref["served_model"] != served_model:
                            raise ValueError(f"{arm.arm_id}: missing or mismatched G10 reference model ID")

                    if arm.role == "golden_n1_ref":
                        fmt_map = n1_boundaries.setdefault(arm.kv_format, {})
                        if plan.golden_reference == "matched":
                            n1_mode_meta = {
                                "mode": "n1_matched_ref",
                                "arm_id": arm.arm_id,
                                "width": 1,
                                "launch": "batch_arm",
                                "prefill_packing": "default",
                            }
                        else:
                            n1_mode_meta = {
                                "mode": "n1_exact_ref",
                                "comparison_scope": "packing_sensitivity",
                                "arm_id": arm.arm_id,
                                "width": 1,
                                "concurrency": 1,
                                "prefix_cache_entries": 0,
                                "prefill_packing": "exact",
                            }
                        n1_checks = [
                            chk
                            for chk in plan.g10_golden_checks
                            if chk.bms_format == arm.kv_format and chk.mode == "http-n1-vs-batch"
                        ]
                        floor_tokens = (
                            measure_boundary_prompt_floor(
                                client,
                                served_model,
                                g10_seed,
                                max(chk.prompt_len for chk in n1_checks),
                                reasoning_effort=plan.boundary_reasoning_effort,
                            )
                            if n1_checks
                            else 0
                        )
                        chosen = template_aware_boundaries([chk.prompt_len for chk in n1_checks], floor_tokens)
                        calibrated = {
                            chk.prompt_len: calibrate_boundary_prompt(
                                client,
                                served_model,
                                g10_seed,
                                chosen[chk.prompt_len],
                                reasoning_effort=plan.boundary_reasoning_effort,
                            )
                            for chk in n1_checks
                        }
                        if plan.golden_reference == "matched":
                            # Calibration sent each boundary prompt, and a matched launch keeps the prefix
                            # cache on: relaunch so every N=1 request meets the cold cache the batch arm's
                            # requests meet.
                            _require_matched_g10_inputs(arm, matched_inputs[arm.kv_format])
                            ready_s = _launch_arm(
                                arm,
                                tracker,
                                client,
                                ready_timeout_s=plan.ready_timeout_s,
                                run_subprocess=run_subprocess,
                            )
                            _require_matched_g10_inputs(arm, matched_inputs[arm.kv_format])
                            if client.get_model_id() != served_model:
                                raise ValueError(f"{arm.arm_id}: served model changed after G10 calibration")
                            mem_before = audit_bms_memory_ledger(
                                client.get_memory_snapshot(),
                                require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                            )
                        for chk in n1_checks:
                            bp, cal_matched, cal_pt, cal_attempts = calibrated[chk.prompt_len]
                            n1_chat_kwargs: dict[str, Any] = {}
                            if plan.boundary_reasoning_effort is not None:
                                n1_chat_kwargs["reasoning_effort"] = plan.boundary_reasoning_effort
                            r_n1 = client.chat_completion_greedy(
                                model=served_model,
                                messages=[{"role": "user", "content": bp["prompt"]}],
                                max_tokens=min(32, plan.max_tokens),
                                **n1_chat_kwargs,
                            )
                            rec_n1 = {
                                "id": bp["id"],
                                "nonce": bp["nonce"],
                                "prompt_sha256": bp["prompt_sha256"],
                                **r_n1,
                            }
                            fmt_map[chk.prompt_len] = {
                                "prompt": bp,
                                "record": rec_n1,
                                "mode_meta": n1_mode_meta,
                                "effective_prompt_len": chosen[chk.prompt_len],
                                "template_floor_tokens": floor_tokens,
                                "calibration_matched": cal_matched,
                                "calibration_prompt_tokens": cal_pt,
                                "calibration_attempts": cal_attempts,
                            }
                        mem_after = audit_bms_memory_ledger(
                            client.get_memory_snapshot(),
                            require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                        )
                        leak_audit = check_bms_memory_leak(
                            mem_before, mem_after, tolerance_bytes=plan.memory_leak_tolerance_bytes
                        )
                        if matched:
                            _require_matched_g10_inputs(arm, matched_inputs[arm.kv_format])
                        arm_receipts[arm.arm_id] = {
                            "arm": asdict(arm),
                            "served_model": served_model,
                            "ready_s": ready_s,
                            "n1_boundaries": {
                                str(k): {
                                    "prompt_len": v["effective_prompt_len"],
                                    "requested_prompt_len": k,
                                    "template_floor_tokens": v["template_floor_tokens"],
                                    "observed_prompt_tokens": v["record"]["prompt_tokens"],
                                    "calibration_matched": v["calibration_matched"],
                                    "calibration_attempts": v["calibration_attempts"],
                                }
                                for k, v in fmt_map.items()
                            },
                            "memory_before": mem_before,
                            "memory_after": mem_after,
                            "memory_leak": leak_audit,
                        }
                        continue

                    # Boundary checks (64/65/128/8192) run first, on a server that has served no other
                    # request since launch, as its N=1 reference did; fidelity follows.
                    if arm.is_bms or arm.golden_control:
                        for chk in plan.g10_golden_checks:
                            if chk.bms_format != arm.kv_format:
                                continue
                            if chk.mode == "command" and chk.command:
                                started = time.monotonic()
                                proc = run_subprocess(
                                    chk.command,
                                    stdin=subprocess.DEVNULL,
                                    capture_output=True,
                                    text=True,
                                    timeout=max(300.0, plan.request_timeout_s * 2.0),
                                    check=False,
                                )
                                combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
                                passed = proc.returncode == 0
                                golden_results.append(
                                    {
                                        "bms_format": chk.bms_format,
                                        "prompt_len": chk.prompt_len,
                                        "mode": "command",
                                        "command": chk.command,
                                        "returncode": proc.returncode,
                                        "elapsed_s": round(time.monotonic() - started, 3),
                                        "output_excerpt": combined[:400],
                                        "passed": passed,
                                    }
                                )
                            else:
                                n1_entry = n1_boundaries.get(arm.kv_format, {}).get(chk.prompt_len)
                                if n1_entry is None:
                                    golden_results.append(
                                        {
                                            "bms_format": chk.bms_format,
                                            "prompt_len": chk.prompt_len,
                                            "mode": "http-n1-vs-batch",
                                            "control": chk.control,
                                            "violations": ["missing_n1_golden_reference_arm"],
                                            "passed": False,
                                        }
                                    )
                                    continue
                                bp = n1_entry["prompt"]
                                batch_records = _run_concurrent_width(
                                    client,
                                    served_model,
                                    [bp],
                                    width=chk.batch_n,
                                    max_tokens=min(32, plan.max_tokens),
                                    reasoning_effort=plan.boundary_reasoning_effort,
                                )
                                batch_rec = batch_records[0]
                                batch_mode_meta = {
                                    "mode": "batched_n",
                                    "arm_id": arm.arm_id,
                                    "width": chk.batch_n,
                                    "prefill_packing": "default",
                                }
                                eval_res = evaluate_golden_boundary_check(
                                    target_prompt_len=n1_entry["effective_prompt_len"],
                                    n1_record=n1_entry["record"],
                                    batch_record=batch_rec,
                                    n1_mode=n1_entry["mode_meta"],
                                    batch_mode=batch_mode_meta,
                                    intra_batch_diverged=bool(batch_rec.get("intra_batch_diverged")),
                                )
                                golden_results.append(
                                    {
                                        "bms_format": chk.bms_format,
                                        "prompt_len": n1_entry["effective_prompt_len"],
                                        "requested_prompt_len": chk.prompt_len,
                                        "template_floor_tokens": n1_entry["template_floor_tokens"],
                                        "mode": "http-n1-vs-batch",
                                        "control": chk.control,
                                        "calibration_matched": n1_entry["calibration_matched"],
                                        "calibration_attempts": n1_entry["calibration_attempts"],
                                        **eval_res,
                                    }
                                )

                    # A golden control arm runs only its N=1 vs N boundaries; fidelity is the BMS arms'.
                    fidelity_res = (
                        None
                        if arm.golden_control
                        else _invoke_fidelity_for_arm(plan, arm, output_dir=output_dir, run_subprocess=run_subprocess)
                    )

                    mem_after = audit_bms_memory_ledger(
                        client.get_memory_snapshot(),
                        require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                    )
                    leak_audit = check_bms_memory_leak(
                        mem_before, mem_after, tolerance_bytes=plan.memory_leak_tolerance_bytes
                    )
                    if matched:
                        _require_matched_g10_inputs(arm, matched_inputs[arm.kv_format])
                    arm_receipts[arm.arm_id] = {
                        "arm": asdict(arm),
                        "served_model": served_model,
                        "ready_s": ready_s,
                        "fidelity": fidelity_res,
                        "memory_before": mem_before,
                        "memory_after": mem_after,
                        "memory_leak": leak_audit,
                    }
                except Exception as exc:
                    if not arm.golden_control:
                        raise
                    # The control is a diagnostic: its failure is reported, never gated.
                    control_errors[arm.arm_id] = f"{type(exc).__name__}: {exc}"
            finally:
                tracker.teardown_all()
                if arm.golden_control:
                    for event in tracker.events[events_start:]:
                        event["golden_control"] = True
                    # Its cleanup gates: a control server that outlived its stop could answer the
                    # next arm or stage on this endpoint. Keep the stop queued for retry and stop
                    # the run. (An exception already propagating, e.g. an interrupt, wins.)
                    if sys.exc_info()[1] is None:
                        stops_ok = all(ev.get("ok", False) for ev in tracker.events[events_start:])
                        gone = server_gone_violations(plan, run_subprocess=run_subprocess)
                        if not stops_ok or gone:
                            tracker.register_stop(f"retry-stop:{arm.arm_id}", arm.stop_command)
                            for idx, fb_cmd in enumerate(arm.fallback_cleanup_commands):
                                tracker.register_stop(f"retry-fallback-cleanup:{arm.arm_id}:{idx}", fb_cmd)
                            raise EndpointNotCleanError(
                                f"golden control arm {arm.arm_id} left its server behind "
                                f"(stop ok={stops_ok}; {'; '.join(gone) or 'stop command failed'}); "
                                "stopping the run before another arm reuses the endpoint"
                            )
    finally:
        tracker.teardown_all()

    base_arm_id = f"g10-baseline-{plan.baseline_format.replace(':', '_')}"
    base_rec = arm_receipts[base_arm_id]
    comparisons: list[dict[str, Any]] = []
    for bms_fmt in plan.bms_formats:
        safe_fmt = bms_fmt.replace(":", "_")
        cand_id = f"g10-bms-{safe_fmt}"
        n1_ref_id = f"g10-bms-{safe_fmt}-n1-ref"
        cand_rec = arm_receipts[cand_id]
        n1_ref_rec = arm_receipts.get(n1_ref_id)
        fid_cmp = compare_generated_fidelity(
            base_rec["fidelity"]["parsed"],
            cand_rec["fidelity"]["parsed"],
        )
        fmt_golden = [g for g in golden_results if g["bms_format"] == bms_fmt and not g.get("control")]
        golden_ok = bool(fmt_golden) and all(g["passed"] for g in fmt_golden)
        mem_ok = bool(
            base_rec["memory_leak"]["ok"]
            and cand_rec["memory_leak"]["ok"]
            and (n1_ref_rec["memory_leak"]["ok"] if n1_ref_rec is not None else True)
        )
        fid_ok = bool(fid_cmp["candidate_pass"])
        verdict = "PASS" if (fid_ok and golden_ok and mem_ok) else "FAIL"
        comparisons.append(
            {
                "bms_format": bms_fmt,
                "baseline_arm_id": base_arm_id,
                "candidate_arm_id": cand_id,
                "golden_n1_ref_arm_id": n1_ref_id if n1_ref_rec is not None else None,
                "fidelity_comparison": fid_cmp,
                "golden_boundaries_ok": golden_ok,
                "memory_ok": mem_ok,
                "verdict": verdict,
            }
        )

    stage_teardown = list(tracker.events[td_start:])
    # The control's checks, errors and teardown are reported here, never gated.
    golden_controls = []
    if plan.golden_control_format:
        rows = [g for g in golden_results if g.get("control")]
        errors = {a.arm_id: control_errors[a.arm_id] for a in plan.g10_arms if a.arm_id in control_errors}
        control_teardown = [ev for ev in stage_teardown if ev.get("golden_control")]
        golden_controls.append(
            {
                "format": plan.golden_control_format,
                "gated": False,
                "boundaries_ok": bool(rows) and all(g["passed"] for g in rows),
                "errors": errors,
                "teardown_ok": all(ev.get("ok", False) for ev in control_teardown),
                "passed": bool(rows) and all(g["passed"] for g in rows) and not errors
                and all(ev.get("ok", False) for ev in control_teardown),
            }
        )
    teardown_ok = all(ev.get("ok", False) for ev in stage_teardown)
    all_pass = bool(comparisons) and all(c["verdict"] == "PASS" for c in comparisons)
    stage_verdict = "PASS" if (all_pass and teardown_ok) else "FAIL"

    return {
        "stage": "g10-fidelity-memory",
        "verdict": stage_verdict,
        "gated_rows": "generated_only",
        "golden_reference": plan.golden_reference,
        "golden_controls": golden_controls,
        "golden_prompt_lens": list(plan.golden_prompt_lens),
        "teardown_ok": teardown_ok,
        "teardown_events": stage_teardown,
        "golden_boundaries": golden_results,
        "comparisons": comparisons,
        "arms": arm_receipts,
    }


def run_g11_matched_ab_stage(
    plan: BmsQualPlan,
    client: ServeHttpClient,
    tracker: TeardownTracker,
    *,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Executes G11: Alternating AB/BA Matched Perf & VRAM Headroom Curve."""
    ensure_effective_config_written(plan)
    td_start = len(tracker.events)
    arm_receipts: dict[str, dict[str, Any]] = {}
    prompts_by_pair: dict[int, list[dict[str, str]]] = {
        idx: build_greedy_prompts(seed, "g11", plan.g11_prompt_count)
        for idx, seed in enumerate(plan.pair_seeds.get("g11-matched-ab", ()))
    }

    try:
        for arm in plan.g11_arms:
            try:
                ready_s = _launch_arm(
                    arm,
                    tracker,
                    client,
                    ready_timeout_s=plan.ready_timeout_s,
                    run_subprocess=run_subprocess,
                )
                served_model = client.get_model_id()
                mem_before = audit_bms_memory_ledger(
                    client.get_memory_snapshot(),
                    require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                )

                # 1 untimed warm-up request (excluded from timed metrics per AGENTS.md).
                _ = client.chat_completion_greedy(
                    model=served_model,
                    messages=[{"role": "user", "content": f"[warmup:{arm.nonce_seed}] Reply with OK."}],
                    max_tokens=min(16, plan.max_tokens),
                )

                thermal_start, thermal_start_err = safe_get_thermal(client)
                t0 = thermal_start.get("now_s") if isinstance(thermal_start, Mapping) else None
                t0_valid = _is_finite_number(t0) and float(t0) >= 0.0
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

                load_after = sample_host_load()
                if thermal_start_err or not t0_valid:
                    # Never fall back to an unbounded /v1/thermal query when start now_s is missing/invalid.
                    start_reason = (
                        f"thermal_start_error({thermal_start_err})"
                        if thermal_start_err
                        else f"missing_or_invalid_thermal_start_now_s({t0!r})"
                    )
                    thermal_audit = evaluate_thermal_window(
                        None,
                        max_throttle_fraction=plan.max_throttle_fraction,
                        strict_zero_power_cap=plan.strict_zero_power_cap,
                        host_load=load_after,
                        max_host_load_ratio=plan.max_host_load_ratio,
                        fetch_error=thermal_start_err or start_reason,
                    )
                    if thermal_start_err:
                        thermal_audit["start_fetch_error"] = thermal_start_err
                    if start_reason not in thermal_audit["reasons"]:
                        thermal_audit["reasons"].append(start_reason)
                else:
                    thermal_end, thermal_end_err = safe_get_thermal(client, from_s=float(t0))
                    thermal_audit = evaluate_thermal_window(
                        thermal_end,
                        max_throttle_fraction=plan.max_throttle_fraction,
                        strict_zero_power_cap=plan.strict_zero_power_cap,
                        host_load=load_after,
                        max_host_load_ratio=plan.max_host_load_ratio,
                        fetch_error=thermal_end_err,
                    )

                mem_after = audit_bms_memory_ledger(
                    client.get_memory_snapshot(),
                    require_bms_owners=arm.expected_bms_owners, forbid_bms_owners=arm.forbidden_bms_owners,
                )
                leak_audit = check_bms_memory_leak(
                    mem_before, mem_after, tolerance_bytes=plan.memory_leak_tolerance_bytes
                )
                stats_after = client.get_settled_stats()
                kv_cap = extract_kv_pool_capacity(stats_after)
                vram_summary = {
                    "kv_bytes_total": mem_after["kv_bytes_total"],
                    "bms_staging_bytes_total": mem_after["bms_staging_bytes_total"],
                    **kv_cap,
                }
                timing_summary = summarize_prompt_timings(prompt_records)

                arm_receipts[arm.arm_id] = {
                    "arm": asdict(arm),
                    "served_model": served_model,
                    "ready_s": ready_s,
                    "prompts": prompt_records,
                    "timing": timing_summary,
                    "vram": vram_summary,
                    "memory_before": mem_before,
                    "memory_after": mem_after,
                    "memory_leak": leak_audit,
                    "thermal": thermal_audit,
                    "host_load_before": load_before,
                    "host_load_after": load_after,
                }
            finally:
                tracker.teardown_all()
    finally:
        tracker.teardown_all()

    comparisons: list[dict[str, Any]] = []
    for pair_idx in range(plan.repeats):
        base_id = f"g11-p{pair_idx}-baseline"
        base_rec = arm_receipts[base_id]
        for bms_fmt in plan.bms_formats:
            cand_id = f"g11-p{pair_idx}-bms-{bms_fmt.replace(':', '_')}"
            cand_rec = arm_receipts[cand_id]
            exactness = compare_greedy_outputs(base_rec["prompts"], cand_rec["prompts"])
            ratios = compute_bms_ab_ratios(
                base_rec["timing"],
                cand_rec["timing"],
                baseline_vram=base_rec["vram"],
                candidate_vram=cand_rec["vram"],
            )
            thermal_confounded = bool(base_rec["thermal"]["confounded"] or cand_rec["thermal"]["confounded"])
            mem_ok = bool(base_rec["memory_leak"]["ok"] and cand_rec["memory_leak"]["ok"])
            prompts_matched = bool(exactness["prompts_matched"])
            like_for_like = bool(exactness["text_exact"])
            throughput_ok = (
                ratios.get("decode_tok_s_ratio") is not None
                and ratios.get("prefill_tok_s_ratio") is not None
            )

            confound_reasons: list[str] = []
            notes: list[str] = []
            if not prompts_matched:
                confound_reasons.append("prompt_hash_mismatch")
            if not throughput_ok:
                confound_reasons.append("missing_throughput_ratio")
            if not like_for_like and prompts_matched:
                notes.append("generated_text_mismatch_not_like_for_like")
                if plan.strict_like_for_like:
                    confound_reasons.append("generated_text_mismatch_not_like_for_like")
            if base_rec["thermal"]["confounded"]:
                confound_reasons.extend(f"baseline:{r}" for r in base_rec["thermal"]["reasons"])
            if cand_rec["thermal"]["confounded"]:
                confound_reasons.extend(f"candidate:{r}" for r in cand_rec["thermal"]["reasons"])
            if plan.host_role_provenance.indicative_only:
                notes.append("host_role=correctness-indicative (timings indicative only; not formal A/B perf claims)")

            capacity_errors = [
                f"{role}:{rec['vram']['pool_error']}"
                for role, rec in (("baseline", base_rec), ("candidate", cand_rec))
                if rec["vram"].get("pool_error")
            ]
            if not prompts_matched or not mem_ok or not throughput_ok or capacity_errors:
                verdict = "FAIL"
            elif thermal_confounded or (plan.strict_like_for_like and not like_for_like):
                verdict = "CONFOUNDED"
            else:
                verdict = "PASS"

            comparisons.append(
                {
                    "pair_index": pair_idx,
                    "nonce_seed": base_rec["arm"]["nonce_seed"],
                    "baseline_format": plan.baseline_format,
                    "bms_format": bms_fmt,
                    "baseline_arm_id": base_id,
                    "candidate_arm_id": cand_id,
                    "prompts_matched": prompts_matched,
                    "like_for_like": like_for_like,
                    "throughput_ok": throughput_ok,
                    "not_like_for_like_warning": None
                    if like_for_like
                    else "Generated output text differs between BMS and baseline; decode tok/s is NOT like-for-like.",
                    "exactness": exactness,
                    "memory_ok": mem_ok,
                    "thermal_confounded": thermal_confounded,
                    "confounded": bool(confound_reasons),
                    "confound_reasons": confound_reasons,
                    "capacity_errors": capacity_errors,
                    "notes": notes,
                    "baseline_timing": base_rec["timing"],
                    "candidate_timing": cand_rec["timing"],
                    "baseline_vram": base_rec["vram"],
                    "candidate_vram": cand_rec["vram"],
                    "ratios": ratios,
                    "verdict": verdict,
                }
            )

    stage_teardown = list(tracker.events[td_start:])
    teardown_ok = all(ev.get("ok", False) for ev in stage_teardown)

    if not teardown_ok or any(c["verdict"] == "FAIL" for c in comparisons):
        stage_verdict = "FAIL"
    elif any(c["verdict"] == "CONFOUNDED" for c in comparisons):
        stage_verdict = "CONFOUNDED"
    else:
        stage_verdict = "PASS"

    return {
        "stage": "g11-matched-ab",
        "verdict": stage_verdict,
        "host_role_provenance": asdict(plan.host_role_provenance),
        "teardown_ok": teardown_ok,
        "teardown_events": stage_teardown,
        "comparisons": comparisons,
        "arms": arm_receipts,
    }


# ---------------------------------------------------------------------------
# Artifact rendering & atomic SHA256SUMS sealing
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
    for p in [*output_dir.glob("fidelity-*.json"), *output_dir.glob(f"{MINI_G8_EVIDENCE_PREFIX}*.json"),
              *output_dir.glob(f"{MINI_G9_EVIDENCE_PREFIX}*.json")]:
        if p.is_symlink() or p.is_file():
            p.unlink()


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
        return f"{val:.4f}{suffix}"
    return f"{val}{suffix}"


def _append_stage_error_lines(lines: list[str], stage_data: Mapping[str, Any]) -> bool:
    err = stage_data.get("error")
    if not isinstance(err, Mapping):
        return False
    tag = "Stage Interrupted" if stage_data.get("interrupted") else "Stage Error"
    lines.extend(
        [
            "",
            f"- **{tag} (`{err.get('type', 'BaseException')}`):** `{err.get('message', '')}`",
        ]
    )
    tb = err.get("traceback_tail")
    if tb:
        lines.extend(["", "```text", str(tb).rstrip(), "```"])
    return True


def render_report_md(manifest: Mapping[str, Any], results: Mapping[str, Any]) -> str:
    """Renders self-contained BMS B5 qualification REPORT.md with provenance, verdicts, and ratios."""
    topo = manifest["topology"]
    fspec = manifest["family_spec"]
    hrole = manifest["host_role_provenance"]
    lines: list[str] = [
        "# BMS B5 (Design B 16-Token Block-Mean Subtraction) Qualification Report (G8-G11)",
        "",
        f"- **Overall Verdict:** `{results['overall_verdict']}`",
        f"- **Teardown Hygiene (`teardown_ok`):** `{'PASS' if results.get('teardown_ok') else 'FAIL'}`",
        f"- **Interrupted:** `{bool(results.get('interrupted', False))}`",
        f"- **Endpoint Left Unclean (run stopped):** `{bool(results.get('endpoint_unclean', False))}`",
        f"- **Session ID:** `{manifest['session_id']}`",
        f"- **Timestamp (UTC):** `{results['completed_utc']}`",
        f"- **Git SHA:** `{manifest['git_sha']}` (dirty=`{manifest['git_dirty']}`)",
        f"- **Family:** `{manifest['family']}` (canonical=`{fspec['canonical_family']}`, key=`{fspec['kv_key']}`, reuse=`{fspec['reuse_rule']}`)",
        f"- **Baseline vs Candidate BMS:** `{manifest['baseline_format']}` vs `{', '.join(manifest['bms_formats'])}`",
        f"- **WIP Slot:** `{manifest['wip_slot']}`",
        f"- **Model:** `{topo['model_id']}` (revision `{topo['model_revision'] or 'config-default'}`)",
        f"- **Host Role (RFC #402 Q7):** `{hrole['host_role']}` "
        f"(formal_perf_eligible=`{hrole['formal_perf_eligible']}`, "
        f"indicative_only=`{hrole['indicative_only']}`, "
        f"exclusive_attested=`{hrole['exclusive_attested']}`)",
        f"- **Claim Policy:** {hrole['claim_policy']}",
        f"- **Stages:** `{', '.join(manifest['stages'])}`",
        f"- **Explicit `CUTEAFD_BENCH_NONCE_SEED`:** `{manifest['nonce_seed']}`",
    ]

    gpus = manifest.get("gpu_inventory") or []
    if gpus:
        lines.extend(
            [
                "",
                "## Coordinator GPU Inventory",
                "",
                "| GPU | Name | UUID | PCI Bus | Persistence | Power Cap (W) | P-State |",
                "|---:|---|---|---|---|---:|---|",
            ]
        )
        for g in gpus:
            lines.append(
                f"| {g.get('index')} | `{g.get('name')}` | `{g.get('uuid')}` | `{g.get('pci_bus_id')}` | "
                f"{g.get('persistence_mode')} | {g.get('power_limit_w')} | {g.get('pstate')} |"
            )

    stages_data = results.get("stages") or {}

    if "g8-invariance" in stages_data:
        g8 = stages_data["g8-invariance"]
        lines.extend(["", f"## G8 — Batch-Width Invariance, `spec == decode`, and Fail-Closed Refusals (`{g8['verdict']}`)"])
        if not _append_stage_error_lines(lines, g8):
            if g8.get("concurrent_token_ids"):
                lines.append("Mini decode and dSpark checks compare width-1 prompt and generated IDs "
                             "with every member of width-4 and width-16 probe batches. "
                             "Widths describe submitted requests, not measured scheduler occupancy. "
                             "Width 64 checks decode chat only. Concurrent IDs at width 64 are untested.")
            lines.extend(
                [
                    "",
                    "| BMS Format | Width vs 1 | Prompts | Exact | Intra-Batch Clean | Verdict |",
                    "|---|---:|---:|---|---|---|",
                ]
            )
            for wc in g8.get("width_checks") or []:
                cmp_res = wc["comparison"]
                lines.append(
                    f"| `{wc['bms_format']}` | {wc['width']} | {cmp_res['prompts_checked']} | "
                    f"{'PASS' if cmp_res['text_exact'] else 'FAIL'} | "
                    f"{'PASS' if not wc['intra_batch_diverged'] else 'FAIL'} | "
                    f"{'PASS' if wc['passed'] else 'FAIL'} |"
                )
            parity_status = g8.get("spec_decode_parity") or ("PASS" if g8.get("spec_vs_decode_ok") else "UNTESTED")
            lines.extend(
                [
                    "",
                    f"### G8 `spec == decode` Bitwise Invariance (`{parity_status}`)",
                ]
            )
            if g8.get("spec_checks"):
                lines.extend(
                    [
                        "",
                        "| BMS Format | Prompts | Drafted Tokens | Active Speculation | Exact Match | Status |",
                        "|---|---:|---:|---|---|---|",
                    ]
                )
                for sc in g8["spec_checks"]:
                    act = sc.get("speculation_activity") or {}
                    lines.append(
                        f"| `{sc['bms_format']}` | {sc['comparison']['prompts_checked']} | "
                        f"{act.get('drafted_tokens', 0)} | "
                        f"{'YES' if sc.get('speculation_active') else 'NO'} | "
                        f"{'PASS' if sc['comparison']['text_exact'] else 'FAIL'} | "
                        f"`{sc.get('status', 'PASS' if sc['passed'] else 'FAIL')}` |"
                    )
            else:
                lines.extend(["", f"- `spec == decode` parity: `{parity_status}` (no speculative arm exercised)."])
            lines.extend(
                [
                    "",
                    "### G8 Fail-Closed Refusal Checks",
                    "",
                    "| Check | Exit Code | Refused | Matched Pattern | Verdict |",
                    "|---|---:|---|---|---|",
                ]
            )
            for chk in g8.get("fail_closed_checks") or []:
                lines.append(
                    f"| `{chk['case_id']}` | {chk['returncode']} | {chk['refused_fail_closed']} | "
                    f"`{chk.get('matched_pattern') or 'none'}` | {'PASS' if chk['passed'] else 'FAIL'} |"
                )
                if chk.get("forbidden_error_matched"):
                    lines.append(
                        f"  - `{chk['case_id']}` rejected forbidden error pattern: `{chk['forbidden_error_matched']}`"
                    )

    if "g9-prefix-host" in stages_data:
        g9 = stages_data["g9-prefix-host"]
        lines.extend(["", f"## G9 — Exact Prefix-Cache Restore & Host Offload (`{g9['verdict']}`)"])
        if not _append_stage_error_lines(lines, g9):
            lines.extend(
                [
                    "",
                    "| BMS Format | Within-Arm Exact | vs Chunk-1 Ref | HostCache OK | Memory OK | Verdict |",
                    "|---|---|---|---|---|---|",
                ]
            )
            for comp in g9.get("comparisons") or []:
                host = {True: "PASS", False: "FAIL", None: "NOT_MEASURED"}[comp["host_cache_ok"]]
                lines.append(
                    f"| `{comp['bms_format']}` | {'PASS' if comp['within_arm_exact_ok'] else 'FAIL'} | "
                    f"{'PASS' if comp['chunk1_ref_ok'] else 'FAIL'} | "
                    f"{host} | "
                    f"{'PASS' if comp['memory_ok'] else 'FAIL'} | `{comp['verdict']}` |"
                )
            for comp in g9.get("comparisons") or []:
                arm = g9.get("arms", {}).get(comp.get("hostcache_arm_id"), {})
                if "mark_delta" in arm:
                    lines.append(
                        f"- `{comp['bms_format']}` matched {arm['mark_delta']['prefix.hit_tokens']} cached tokens "
                        f"on device, with a host mark ({arm['mark_delta']['host.restore_bytes']} bytes), "
                        f"and after full host restore ({arm['full_delta']['host.restore_bytes']} bytes)."
                    )
                if arm.get("state"):
                    lines.append("- KV records and headers, staging, SWA and convolution state matched "
                                 "across cold captures and device, mark and full host restores.")
                if comp.get("host_tier_reason"):
                    lines.append(f"- `{comp['bms_format']}` host tier {comp.get('host_tier_status', '')}: "
                                 f"{comp['host_tier_reason']}")

    if "g10-fidelity-memory" in stages_data:
        g10 = stages_data["g10-fidelity-memory"]
        lines.extend(["", f"## G10 — Generated-Row Fidelity `verdict()`, Golden Boundaries, and `/v1/memory` (`{g10['verdict']}`)"])
        if not _append_stage_error_lines(lines, g10):
            lines.extend(
                [
                    "",
                    "Fidelity gates **generated rows only** (`fidelity.rs` `verdict()`); context and all-rows metrics are excluded from gating.",
                    "",
                    "| BMS Format | Gen Positions | Baseline Top-1 | BMS Top-1 | Δ Top-1 | Baseline KL | BMS KL | Δ KL | Fidelity `verdict()` | Golden Boundaries | `other_bytes == 0` | Verdict |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|",
                ]
            )
            for comp in g10.get("comparisons") or []:
                fc = comp["fidelity_comparison"]
                bg = fc["baseline_decode_generated"]
                cg = fc["candidate_decode_generated"]
                lines.append(
                    f"| `{comp['bms_format']}` | {cg['positions']} | {_fmt(bg['top1'])} | {_fmt(cg['top1'])} | "
                    f"{_fmt(fc['decode_top1_delta'])} | {_fmt(bg['kl'])} | {_fmt(cg['kl'])} | "
                    f"{_fmt(fc['decode_kl_delta'])} | {'PASS' if fc['candidate_pass'] else 'FAIL'} | "
                    f"{'PASS' if comp['golden_boundaries_ok'] else 'FAIL'} | "
                    f"{'PASS' if comp['memory_ok'] else 'FAIL'} | `{comp['verdict']}` |"
                )
            boundaries = g10.get("golden_boundaries") or []
            if boundaries:
                # Historic receipts without a reference field predate matched mode.
                reference = g10.get("golden_reference", "exact")
                reference_description = {
                    "matched": "launch-matched; only the request count differs",
                    "exact": "packing-sensitivity probe, not like-for-like: separate cold launch, "
                             "CONCURRENCY=1, no prefix cache, exact prefill packing; "
                             "selected checks still gate this run",
                    "command": "external golden command replaces the HTTP reference",
                }.get(reference, "unknown reference mode")
                lines.extend(
                    [
                        "",
                        "### G10 Golden `N=1` vs `N` Prefill Boundaries",
                        "",
                        f"N=1 reference: `{reference}` ({reference_description}). "
                        "Control rows are reported, never gated; a control's cleanup gates like every arm's.",
                        "",
                        "Target tokens are template-aware: when the chat template's shortest rendered prompt "
                        "(the floor) exceeds the requested short lengths, they move by whole pages to the first "
                        "page boundary above it.",
                        "",
                        "| BMS Format | Requested | Template Floor | Target Tokens | N=1 Tokens | Batch (N) Tokens | Mode | Verdict |",
                        "|---|---:|---:|---:|---:|---:|---|---|",
                    ]
                )
                for bchk in boundaries:
                    fmt_cell = f"`{bchk['bms_format']}` (control)" if bchk.get("control") else f"`{bchk['bms_format']}`"
                    lines.append(
                        f"| {fmt_cell} | {bchk.get('requested_prompt_len', bchk['prompt_len'])} | "
                        f"{_fmt(bchk.get('template_floor_tokens'))} | {bchk['prompt_len']} | "
                        f"{_fmt(bchk.get('n1_prompt_tokens'))} | "
                        f"{_fmt(bchk.get('batch_prompt_tokens'))} | "
                        f"`{bchk['mode']}` | {'PASS' if bchk['passed'] else 'FAIL'} |"
                    )
            for ctl in g10.get("golden_controls") or []:
                lines.append("")
                lines.append(
                    f"- **Golden control `{ctl['format']}` (not gated):** boundaries "
                    f"`{'PASS' if ctl['boundaries_ok'] else 'FAIL'}`, teardown "
                    f"`{'PASS' if ctl['teardown_ok'] else 'FAIL'}`"
                    + (f", errors: {'; '.join(f'{k}: {v}' for k, v in ctl['errors'].items())}" if ctl["errors"] else "")
                )

    if "g11-matched-ab" in stages_data:
        g11 = stages_data["g11-matched-ab"]
        lines.extend(["", f"## G11 — Matched A/B Performance & VRAM Headroom Curve (`{g11['verdict']}`)"])
        if not _append_stage_error_lines(lines, g11):
            lines.extend(
                [
                    "",
                    "Ratios are **`candidate / baseline` (`bms / baseline`)**: `> 1.0x` means BMS higher tok/s or larger KV pool capacity; `< 1.0x` means BMS lower latency or fewer bytes/token.",
                    "",
                    "| Pair | Seed | BMS Format | Prompts Match | Like-for-Like | Memory OK | Thermal Confounded | Base Decode tok/s | BMS Decode tok/s | Decode Ratio (bms/base) | KV Headroom Ratio (bms/base) | B/tok Ratio (bms/base) | Verdict |",
                    "|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|",
                ]
            )
            for comp in g11.get("comparisons") or []:
                bt = comp["baseline_timing"]
                ct = comp["candidate_timing"]
                rt = comp["ratios"]
                lines.append(
                    f"| {comp['pair_index']} | `{comp['nonce_seed']}` | `{comp['bms_format']}` | "
                    f"{'PASS' if comp['prompts_matched'] else 'FAIL'} | "
                    f"{'YES' if comp['like_for_like'] else 'NO (text differs)'} | "
                    f"{'PASS' if comp['memory_ok'] else 'FAIL'} | "
                    f"{'YES' if comp['thermal_confounded'] else 'NO'} | "
                    f"{_fmt(bt.get('decode_tok_s'))} | {_fmt(ct.get('decode_tok_s'))} | "
                    f"{_fmt(rt.get('decode_tok_s_ratio'), 'x')} | "
                    f"{_fmt(rt.get('kv_capacity_headroom_ratio'), 'x')} | "
                    f"{_fmt(rt.get('bytes_per_token_ratio'), 'x')} | `{comp['verdict']}` |"
                )
                if comp.get("not_like_for_like_warning"):
                    lines.append(f"  - Pair {comp['pair_index']} warning: {comp['not_like_for_like_warning']}")
                if comp.get("confound_reasons"):
                    lines.append(
                        f"  - Pair {comp['pair_index']} confound reasons: {', '.join(comp['confound_reasons'])}"
                    )
                if comp.get("capacity_errors"):
                    lines.append(
                        f"  - Pair {comp['pair_index']} KV pool capacity: {'; '.join(comp['capacity_errors'])}"
                    )

    lines.append("")
    return "\n".join(lines)


def run_qualification(
    plan: BmsQualPlan,
    *,
    api_key: str = "",
    console_secret_file: str | None = None,
    http_client: ServeHttpClient | None = None,
    teardown_tracker: TeardownTracker | None = None,
    repo_root: Path = REPO_ROOT,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    """Runs all planned stages with BaseException-safe unconditional teardown and atomic SHA256SUMS sealing."""
    output_dir = Path(plan.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    invalidate_prior_artifacts(output_dir)

    written_files = ["manifest.json"]
    eff_written = ensure_effective_config_written(plan)
    if eff_written is not None and eff_written.parent.resolve() == output_dir.resolve():
        written_files.append(eff_written.name)

    gpu_inv = query_gpu_inventory(run_subprocess=run_subprocess)
    manifest = {
        **asdict(plan),
        "gpu_inventory": gpu_inv,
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
    interrupted = False
    endpoint_unclean = False

    try:
        for stage in plan.stages:
            stage_filename = f"{stage}.json"
            try:
                if stage == "g8-invariance":
                    res = run_g8_invariance_stage(
                        plan, client, tracker, repo_root=repo_root, run_subprocess=run_subprocess
                    )
                elif stage == "g9-prefix-host":
                    res = run_g9_prefix_host_stage(plan, client, tracker, run_subprocess=run_subprocess)
                elif stage == "g10-fidelity-memory":
                    res = run_g10_fidelity_memory_stage(
                        plan, client, tracker, output_dir=output_dir, run_subprocess=run_subprocess
                    )
                elif stage == "g11-matched-ab":
                    res = run_g11_matched_ab_stage(plan, client, tracker, run_subprocess=run_subprocess)
                else:
                    raise ValueError(f"unsupported stage {stage!r}")
            except EndpointNotCleanError as exc:
                # No later stage may launch on an endpoint a server still holds.
                tracker.teardown_all()
                res = _format_stage_exception(stage, exc, interrupted=False)
                endpoint_unclean = True
            except Exception as exc:
                tracker.teardown_all()
                res = _format_stage_exception(stage, exc, interrupted=False)
            except BaseException as exc:
                tracker.teardown_all()
                res = _format_stage_exception(stage, exc, interrupted=True)
                interrupted = True
            stage_results[stage] = res
            _atomic_write_text(output_dir / stage_filename, json.dumps(res, indent=2, sort_keys=True) + "\n")
            written_files.append(stage_filename)
            if interrupted or endpoint_unclean:
                break
    finally:
        tracker.teardown_all()
        all_teardown = list(tracker.events)
        teardown_ok = all(ev.get("ok", False) for ev in all_teardown)
        overall_verdict = overall_verdict_of(
            [res["verdict"] for res in stage_results.values()], interrupted=interrupted, teardown_ok=teardown_ok
        )

        results = {
            "schema_version": SCHEMA_VERSION,
            "session_id": plan.session_id,
            "family": plan.family,
            "host_role_provenance": asdict(plan.host_role_provenance),
            "completed_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "overall_verdict": overall_verdict,
            "interrupted": interrupted,
            "endpoint_unclean": endpoint_unclean,
            "teardown_ok": teardown_ok,
            "stages": stage_results,
            "teardown_events": all_teardown,
        }
        _atomic_write_text(output_dir / "results.json", json.dumps(results, indent=2, sort_keys=True) + "\n")
        written_files.append("results.json")

        report_md = render_report_md(manifest, results)
        _atomic_write_text(output_dir / "REPORT.md", report_md)
        written_files.append("REPORT.md")

        written_files.extend(p.name for p in output_dir.glob(f"{MINI_G8_EVIDENCE_PREFIX}*.json"))
        written_files.extend(p.name for p in output_dir.glob(f"{MINI_G9_EVIDENCE_PREFIX}*.json"))
        seal_sha256sums(output_dir, written_files)

    return results


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Shared BMS B5 (Design B 16-token Block-Mean Subtraction) G8-G11 qualification harness."
    )
    parser.add_argument(
        "--family",
        required=True,
        help="Target BMS B5 model family (e.g. qwen4_moe, qwen3_8, lfm3, muse_spark, glm5, glm54, kimi_k3, hy4, ernie55_flash)",
    )
    parser.add_argument(
        "--config",
        default="cuteafd.config",
        help="Serving configuration file defining MODEL_ID, topology, and ports (default: cuteafd.config)",
    )
    parser.add_argument(
        "--wip",
        "--wip-slot",
        dest="wip",
        required=True,
        help="WIP slot name built by ./wip.sh --slot <slot> --role both (shared across all matched arms)",
    )
    parser.add_argument(
        "--bms-format",
        default=None,
        help="Candidate BMS format(s), comma-separated (default: family default, e.g. i4m or i8:i4m)",
    )
    parser.add_argument(
        "--allow-rotated-bms",
        action="store_true",
        help=(
            "Private qualification opt-in for candidate rotated BMS formats "
            "(i4mr on Qwen4 FlashNext/LFM3, 2x RTX dense Qwen, and 2x RTX/Spark Qwen4-MoE; "
            "keeps unsupported rotated formats refused and requires rht128-sign-tables owner)"
        ),
    )
    parser.add_argument(
        "--boundary-reasoning-effort",
        default=None,
        help="Optional reasoning_effort sent on G10 HTTP boundary calibration/N=1/batch prompts (e.g. 'medium' for Qwen3.8 so 64/65 calibrate)",
    )
    parser.add_argument(
        "--baseline-format",
        default=None,
        help="Baseline non-BMS KV format for G10/G11 comparison (default: family default, e.g. fp8 or i8)",
    )
    parser.add_argument(
        "--host-role",
        default="correctness-indicative",
        choices=VALID_HOST_ROLES,
        help="RFC #402 Q7 host role provenance (default: correctness-indicative)",
    )
    parser.add_argument(
        "--exclusive",
        action="store_true",
        help="Attest exclusive host ownership (required for --host-role formal-sm121 per RFC #402 Q7)",
    )
    parser.add_argument(
        "--stages",
        default="all",
        help="Stages to run: 'all' or comma-separated subset of g8-invariance,g9-prefix-host,g10-fidelity-memory,g11-matched-ab",
    )
    parser.add_argument(
        "--nonce-seed",
        default=None,
        help="Explicit CUTEAFD_BENCH_NONCE_SEED (falls back only to env CUTEAFD_BENCH_NONCE_SEED)",
    )
    parser.add_argument("--repeats", type=int, default=1, help="Number of matched A/B pairs in G11 (default: 1)")
    parser.add_argument("--no-interleave", action="store_true", help="Disable AB/BA alternation across G11 repeats")
    parser.add_argument(
        "--batch-widths",
        default="1,4,16,64",
        help="Comma-separated G8 decode batch widths within legal DECODE_ROWS<=64 (default: 1,4,16,64)",
    )
    parser.add_argument(
        "--g8-speculator",
        default=None,
        help="Optional speculator mode for G8 spec==decode check (default: family-dependent; 'off' disables spec arm)",
    )
    parser.add_argument("--g8-prompts", type=int, default=3, help="Number of greedy prompts per G8 width check")
    parser.add_argument("--mini-g8-role-receipt", default=None,
                        help="Sealed ordinary Mini WIP role identity JSON; required for live Mini G8")
    parser.add_argument("--mini-g9-role-receipt", default=None,
                        help="Sealed current ordinary Mini WIP role JSON; required for the bounded i4m or i8:i4m G9 pair")
    parser.add_argument(
        "--speculator",
        default=None,
        help="Optional matched SPECULATOR setting for both G11 arms (default: 'off' on native-MTP families, config default otherwise)",
    )
    parser.add_argument(
        "--host-cache-bytes",
        default="4GiB",
        help="HOST_CACHE_BYTES for G9 host-offload qualification (byte size or 'auto'; non-zero required for G9)",
    )
    parser.add_argument("--g9-prefix-chars", type=int, default=12000, help="Target prefix char length for G9")
    parser.add_argument(
        "--g9-eviction-fillers",
        type=int,
        default=4,
        help="Minimum cold eviction fillers for G9 unless the device spills first; without a spill, more are sent up to 1.25x the arm's admitted pool",
    )
    parser.add_argument(
        "--g9-filler-chars",
        type=int,
        default=65536,
        help="Characters per G9 eviction filler prompt (default 65536)",
    )
    parser.add_argument(
        "--g9-pool-tokens", type=int, default=None,
        help="Optional POOL_TOKENS cap for the G9 host-cache arm; also caps its MAX_CONTEXT_TOKENS to fit",
    )
    parser.add_argument("--g9-prefix-entries", type=int, default=None, help="Optional PREFIX_CACHE_ENTRIES for G9")
    parser.add_argument(
        "--g9-skip-chunk1-ref",
        action="store_true",
        help="Skip separate cold chunk-1 reference arm in G9 (keeps within-arm seed/repeat/host-restore checks)",
    )
    parser.add_argument(
        "--golden-prompt-lens",
        default="64,65,128,8192",
        help="Comma-separated G10 golden N=1 vs N prompt boundary lengths (default: 64,65,128,8192)",
    )
    parser.add_argument(
        "--golden-batch-n",
        type=int,
        default=4,
        help="Batched N > 1 concurrency for G10 HTTP N=1 vs N golden boundary checks (default: 4, range 2..=64)",
    )
    parser.add_argument(
        "--golden-command",
        default=None,
        help="Optional shell command template for G10 golden N=1 vs N boundary checks ({prompt_len}, {bms_format}, {kv_flag}, {family}, {wip_slot}, {config_path})",
    )
    parser.add_argument(
        "--golden-reference",
        default=None,
        choices=GOLDEN_REFERENCE_MODES,
        help="G10 HTTP golden N=1 reference: 'matched' (default, batch arm's own launch settings; only the request "
        "count differs) or 'exact' (opt-in packing-sensitivity probe: separate cold launch with CONCURRENCY=1, "
        "no prefix cache, exact prefill packing)",
    )
    parser.add_argument(
        "--golden-control-format",
        default=None,
        help="Optional non-BMS KV format (one of the family's baselines, e.g. fp8) whose G10 golden N=1 vs N check "
        "runs as an ungated control beside the BMS formats'",
    )
    parser.add_argument(
        "--fidelity-tier",
        default="standard",
        choices=VALID_FIDELITY_TIERS,
        help="Fidelity tier passed to `cuteafd bench fidelity run` in G10 (default: standard, emits fidelity.rs verdict())",
    )
    parser.add_argument(
        "--cuteafd-bin",
        default=None,
        help="cuteafd binary for G10 `bench fidelity run` (default: cuteafd on PATH, else the sealed WIP slot's binary)",
    )
    parser.add_argument(
        "--fidelity-json",
        action="append",
        default=None,
        help="Repeatable per-format fidelity.rs verdict artifact binding (`<format>=<path>` or directory mapping); bare file path refused",
    )
    parser.add_argument(
        "--fidelity-baseline-json",
        default=None,
        help="Optional pre-generated baseline fidelity.rs verdict JSON (`<path>` or `<format>=<path>`) for G10 scoring",
    )
    parser.add_argument(
        "--fidelity-candidate-json",
        action="append",
        default=None,
        help="Repeatable per-format candidate BMS fidelity.rs verdict JSON (`<format>=<path>` or directory; bare path refused when >1 BMS format)",
    )
    parser.add_argument("--g11-prompts", type=int, default=4, help="Number of deterministic greedy prompts per G11 arm")
    parser.add_argument("--max-tokens", type=int, default=64, help="Max greedy generated tokens per prompt (default: 64)")
    parser.add_argument(
        "--strict-like-for-like",
        action="store_true",
        help="Mark G11 pair CONFOUNDED (in addition to not-like-for-like warning) when BMS vs baseline text differs",
    )
    parser.add_argument("--base-url", default=None, help="Override HTTP base URL (default derived from config ADDR)")
    parser.add_argument(
        "--memory-endpoint",
        default="/v1/memory",
        help="Primary memory ledger HTTP path (falls back to /v1/stats and /console/memory)",
    )
    parser.add_argument("--api-key-file", default=None, help="Optional API key file for Bearer auth")
    parser.add_argument("--console-secret-file", default=None, help="Optional console secret file for /console/memory")
    parser.add_argument("--model-id", default=None, help="Override MODEL_ID from config")
    parser.add_argument("--model-revision", default=None, help="Override MODEL_REVISION from config")
    parser.add_argument("--instance", default=None, help="Override INSTANCE container namespace from config")
    parser.add_argument("--hosts", default=None, help="Optional comma-separated Spark host override")
    parser.add_argument("--peer-ips", default=None, help="Optional comma-separated Spark Lane-A IP override")
    parser.add_argument("--locks", default=None, help="Explicit comma-separated PeerSwarm hardware locks")
    parser.add_argument("--ready-timeout-s", type=float, default=900.0)
    parser.add_argument("--request-timeout-s", type=float, default=300.0)
    parser.add_argument("--max-throttle-fraction", type=float, default=0.10)
    parser.add_argument("--strict-zero-power-cap", action="store_true")
    parser.add_argument("--max-host-load-ratio", type=float, default=0.0)
    parser.add_argument("--memory-leak-tolerance-bytes", type=int, default=0)
    parser.add_argument(
        "--dry-run-fail-closed",
        action="store_true",
        help="Run G8 runtime refusal checks (MTP+BMS, DECODE_ROWS>64) via --dry-run (default)",
    )
    parser.add_argument(
        "--live-fail-closed",
        action="store_true",
        help="Run G8 runtime refusal checks (MTP+BMS, DECODE_ROWS>64) via live ./run.sh --restart with guaranteed stop",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for manifest.json, stage receipts, results.json, REPORT.md, and SHA256SUMS",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print exact planned launch commands, env wiring, host-role provenance, and seeds as JSON without touching Docker/SSH/GPUs",
    )
    parser.add_argument(
        "--allow-unleased",
        action="store_true",
        help="Bypass PEERSWARM_LOCKS_HELD check (never use on shared fleet hardware)",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path | None = None,
    http_client: ServeHttpClient | None = None,
    run_subprocess: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    resolved_root = REPO_ROOT if repo_root is None else repo_root
    session_id = f"bms-qual-{os.getpid()}-{int(time.time())}-{secrets.token_hex(4)}"
    try:
        plan = build_bms_qual_plan(args, session_id=session_id, repo_root=resolved_root)
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        print(json.dumps(asdict(plan), indent=2, sort_keys=True))
        return 0

    if not args.allow_unleased:
        try:
            check_enclosing_lease(plan.required_locks, topology=plan.topology, spec=plan.family_spec)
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
            http_client=http_client,
            repo_root=resolved_root,
            run_subprocess=subprocess.run if run_subprocess is None else run_subprocess,
        )
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)

    if results.get("interrupted"):
        return 130
    return {"PASS": 0, "INCOMPLETE": 3}.get(results["overall_verdict"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
