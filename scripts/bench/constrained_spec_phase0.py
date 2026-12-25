#!/usr/bin/env python3
"""Phase 0 Constrained Speculation Measurement & Go/No-Go Harness (#1289).

Stdlib-only harness for measuring speculative decoding under active xgrammar
constraints across CuteAFD's OpenAI-compatible `/v1/chat/completions` endpoint,
verifying real-grammar bitwise `spec == decode` parity, and analyzing CuteAFD's
Phase 1 `SPECULATION_TRACE` JSONL output against the locked Phase 2a / Phase 2b
Go/No-Go stop bars from `rfc-1289-constrained-spec-r2.md`, `claude #4644`,
`codex #4645`, and `claude #42660`.

Subcommands:
  run               Drive a live endpoint across structured-output, tool-call,
                    compact-extraction, and unconstrained-control suites;
                    optionally verify lossless parity (`--verify-lossless`) and
                    analyze a live `SPECULATION_TRACE` JSONL file.
  analyze           Analyze one or more `SPECULATION_TRACE` JSONL files offline
                    and emit machine-readable JSON + Markdown Go/No-Go reports.
  compare-lossless  Compare two saved `run` JSON reports (e.g. DRAFT_POLICY=off
                    vs DRAFT_POLICY=history) for exact real-grammar parity and
                    delivered tok/s ratio (`claude #42660` #4).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Locked thresholds from `rfc-1289-constrained-spec-r2.md` §3.2.
PHASE2A_FORCED_UNACCEPTED_THRESHOLD = 0.05  # >= 5.0% of whole-request emitted tokens
PHASE2B_NET_CEILING_THRESHOLD = 0.05  # >= +5.0% whole-request upper-bound ceiling after mask overhead
DEFAULT_MASK_OVERHEAD_US_PER_REQ = 50.0  # ~50 us at C1, up to ~0.8 ms at C16 (RFC §3.2)
DEFAULT_NONCE_SEED = 20261225
DEFAULT_SEED = 12345
DEFAULT_MAX_TOKENS = 512

VALID_TRUNCATION_REASONS = ("none", "stop_token", "grammar_violation", "terminated", "shadow_error")
VALID_TRUNCATED_SOURCES = ("none", "neural", "copy")
VALID_GRAMMAR_KINDS = ("none", "json_schema", "tool_call")
VALID_PHASES = ("reasoning", "answer")


# ---------------------------------------------------------------------------
# Strict JSON Schema validation (mirrors rust/crates/cuteafd-api/src/schema.rs)
# ---------------------------------------------------------------------------


def validate_strict_json_schema(schema: dict[str, Any], path: str = "schema", depth: int = 0) -> None:
    """Validate that `schema` obeys OpenAI/CuteAFD strict JSON Schema rules."""
    if depth > 64:
        raise ValueError(f"{path}: exceeds max nesting depth")
    if not isinstance(schema, dict):
        raise ValueError(f"{path}: schema node must be an object")
    if depth == 0:
        root_type = schema.get("type")
        if root_type != "object" and "properties" not in schema:
            raise ValueError(f"{path}: root type must be object")

    kind = schema.get("type")
    is_object = (
        kind == "object"
        or (isinstance(kind, list) and "object" in kind)
        or "properties" in schema
    )
    if is_object:
        props = schema.get("properties")
        if not isinstance(props, dict):
            raise ValueError(f"{path}.properties must be an object in strict mode")
        if schema.get("additionalProperties") is not False:
            raise ValueError(f"{path}.additionalProperties must be false in strict mode")
        req = schema.get("required")
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            raise ValueError(f"{path}.required must be a list of strings in strict mode")
        if len(set(req)) != len(req) or set(req) != set(props.keys()):
            raise ValueError(
                f"{path}.required must contain every property exactly once in strict mode"
            )
        for name, prop in props.items():
            validate_strict_json_schema(prop, f"{path}.properties.{name}", depth + 1)

    if "items" in schema:
        validate_strict_json_schema(schema["items"], f"{path}.items", depth + 1)
    for kw in ("anyOf", "oneOf", "allOf"):
        variants = schema.get(kw)
        if isinstance(variants, list):
            for idx, variant in enumerate(variants):
                validate_strict_json_schema(variant, f"{path}.{kw}[{idx}]", depth + 1)
    for kw in ("$defs", "definitions"):
        defs = schema.get(kw)
        if isinstance(defs, dict):
            for name, defn in defs.items():
                validate_strict_json_schema(defn, f"{path}.{kw}.{name}", depth + 1)


# ---------------------------------------------------------------------------
# Built-in Phase 0 Workload Suites
# ---------------------------------------------------------------------------

_STRICT_SCHEMAS: dict[str, dict[str, Any]] = {
    "incident_triage": {
        "name": "incident_triage_report",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["incident_id", "service", "severity", "root_cause", "actions"],
            "properties": {
                "incident_id": {"type": "string"},
                "service": {"type": "string"},
                "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3", "sev4"]},
                "root_cause": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["category", "confidence", "summary"],
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": ["memory", "network", "storage", "config", "kernel"],
                        },
                        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                        "summary": {"type": "string"},
                    },
                },
                "actions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["owner", "priority", "step", "rollback_safe"],
                        "properties": {
                            "owner": {"type": "string"},
                            "priority": {"type": "string", "enum": ["p0", "p1", "p2"]},
                            "step": {"type": "string"},
                            "rollback_safe": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
    "deployment_plan": {
        "name": "service_deployment_plan",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["release_id", "target_env", "stages", "approvals"],
            "properties": {
                "release_id": {"type": "string"},
                "target_env": {"type": "string", "enum": ["staging", "canary", "production"]},
                "stages": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["name", "traffic_pct", "auto_rollback", "checks"],
                        "properties": {
                            "name": {"type": "string"},
                            "traffic_pct": {"type": "integer"},
                            "auto_rollback": {"type": "boolean"},
                            "checks": {"type": "array", "items": {"type": "string"}},
                        },
                    },
                },
                "approvals": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["role", "required"],
                        "properties": {
                            "role": {
                                "type": "string",
                                "enum": ["sre", "security", "release_manager", "tech_lead"],
                            },
                            "required": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
    "code_review_findings": {
        "name": "code_review_findings",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["verdict", "risk", "findings"],
            "properties": {
                "verdict": {
                    "type": "string",
                    "enum": ["approve", "changes_requested", "comment"],
                },
                "risk": {"type": "string", "enum": ["low", "medium", "high"]},
                "findings": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["file", "line", "severity", "category", "detail"],
                        "properties": {
                            "file": {"type": "string"},
                            "line": {"type": "integer"},
                            "severity": {
                                "type": "string",
                                "enum": ["blocker", "important", "nit"],
                            },
                            "category": {
                                "type": "string",
                                "enum": ["correctness", "concurrency", "memory", "perf", "style"],
                            },
                            "detail": {"type": "string"},
                        },
                    },
                },
            },
        },
    },
    "api_contract_audit": {
        "name": "api_contract_audit",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["endpoint", "method", "backward_compatible", "changes", "status_codes"],
            "properties": {
                "endpoint": {"type": "string"},
                "method": {"type": "string", "enum": ["GET", "POST", "PUT", "DELETE"]},
                "backward_compatible": {"type": "boolean"},
                "changes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["field", "kind", "migration"],
                        "properties": {
                            "field": {"type": "string"},
                            "kind": {
                                "type": "string",
                                "enum": ["added", "removed", "renamed", "type_changed"],
                            },
                            "migration": {"type": "string"},
                        },
                    },
                },
                "status_codes": {"type": "array", "items": {"type": "integer"}},
            },
        },
    },
}

_COMPACT_EXTRACTION_SCHEMAS: dict[str, dict[str, Any]] = {
    "telemetry_record": {
        "name": "compact_telemetry_record",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "schema_version",
                "host",
                "gpu_index",
                "thermal_state",
                "throttle_active",
                "power_cap_w",
                "temp_c",
                "action",
            ],
            "properties": {
                "schema_version": {"type": "integer", "enum": [1]},
                "host": {"type": "string", "enum": ["raptor", "maxq", "kakapo", "cassowary"]},
                "gpu_index": {"type": "integer", "enum": [0, 1, 2, 3]},
                "thermal_state": {"type": "string", "enum": ["nominal", "warm", "throttled"]},
                "throttle_active": {"type": "boolean"},
                "power_cap_w": {"type": "integer"},
                "temp_c": {"type": "integer"},
                "action": {"type": "string", "enum": ["none", "log", "drain", "halt"]},
            },
        },
    },
    "alert_batch": {
        "name": "compact_alert_batch",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["version", "cluster", "items"],
            "properties": {
                "version": {"type": "integer", "enum": [2]},
                "cluster": {"type": "string", "enum": ["prod-us", "prod-eu", "staging"]},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["code", "level", "ack", "retry"],
                        "properties": {
                            "code": {
                                "type": "string",
                                "enum": ["OOM", "ECC", "RDMA_DROP", "NVLINK_CRC", "TEMP_HIGH"],
                            },
                            "level": {"type": "string", "enum": ["info", "warn", "crit"]},
                            "ack": {"type": "boolean"},
                            "retry": {"type": "boolean"},
                        },
                    },
                },
            },
        },
    },
    "benchmark_verdict": {
        "name": "compact_benchmark_verdict",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": [
                "kind",
                "family",
                "concurrency",
                "lossless",
                "confounded",
                "gate",
                "delta_pct",
            ],
            "properties": {
                "kind": {"type": "string", "enum": ["phase0_eval"]},
                "family": {
                    "type": "string",
                    "enum": ["qwen4", "deepseek_v41", "glm5_flash", "mimo_v2", "hy4_flash"],
                },
                "concurrency": {"type": "integer", "enum": [1, 4, 8, 16]},
                "lossless": {"type": "boolean"},
                "confounded": {"type": "boolean"},
                "gate": {"type": "string", "enum": ["GO", "NO_GO"]},
                "delta_pct": {"type": "number"},
            },
        },
    },
    "packet_classification": {
        "name": "compact_packet_classification",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["protocol", "direction", "priority", "drop", "ecn", "queue_id"],
            "properties": {
                "protocol": {"type": "string", "enum": ["roce_v2", "tcp", "udp", "icmp"]},
                "direction": {"type": "string", "enum": ["ingress", "egress"]},
                "priority": {"type": "integer", "enum": [0, 1, 2, 3]},
                "drop": {"type": "boolean"},
                "ecn": {"type": "boolean"},
                "queue_id": {"type": "integer", "enum": [0, 1, 2, 3, 4, 5, 6, 7]},
            },
        },
    },
}

_STRICT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query time-series telemetry metrics for a service or GPU node.",
            "strict": True,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["metric", "host", "window_minutes", "aggregation"],
                "properties": {
                    "metric": {
                        "type": "string",
                        "enum": [
                            "gpu_util_pct",
                            "kv_cache_used_pct",
                            "decode_tok_s",
                            "ttft_ms",
                            "pcie_rx_gbps",
                        ],
                    },
                    "host": {"type": "string"},
                    "window_minutes": {"type": "integer"},
                    "aggregation": {"type": "string", "enum": ["mean", "p50", "p95", "p99", "max"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_logs",
            "description": "Fetch recent structured log lines matching a service and severity filter.",
            "strict": True,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["service", "level", "limit", "contains"],
                "properties": {
                    "service": {"type": "string"},
                    "level": {"type": "string", "enum": ["debug", "info", "warn", "error"]},
                    "limit": {"type": "integer"},
                    "contains": {"type": "string"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident_ticket",
            "description": "File a tracked incident ticket with severity, owner, and remediation flag.",
            "strict": True,
            "parameters": {
                "type": "object",
                "additionalProperties": False,
                "required": ["title", "severity", "component", "page_oncall", "summary"],
                "properties": {
                    "title": {"type": "string"},
                    "severity": {"type": "string", "enum": ["sev1", "sev2", "sev3"]},
                    "component": {
                        "type": "string",
                        "enum": ["scheduler", "kv_cache", "rdma", "drafter", "gateway"],
                    },
                    "page_oncall": {"type": "boolean"},
                    "summary": {"type": "string"},
                },
            },
        },
    },
]


@dataclasses.dataclass(frozen=True)
class PromptCase:
    suite: str
    case_id: str
    prompt: str
    constrained: bool
    expected_grammar_kind: str  # "none" | "json_schema" | "tool_call"
    response_format: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None


def build_suites() -> dict[str, list[PromptCase]]:
    """Construct the canonical Phase 0 workload suites."""
    strict_json_cases = [
        PromptCase(
            suite="strict_json_schema",
            case_id="incident_triage",
            prompt=(
                "Triage this production incident and return ONLY a JSON object matching the schema: "
                "Service 'v41-decode-lane' on node-04 experienced a 40% decode tok/s drop after an "
                "RDMA queue depth change; kernel logs show ECN bursts and 3 retransmissions per second. "
                "Provide 3 concrete remediation actions."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={"type": "json_schema", "json_schema": _STRICT_SCHEMAS["incident_triage"]},
        ),
        PromptCase(
            suite="strict_json_schema",
            case_id="deployment_plan",
            prompt=(
                "Create a 3-stage rollout plan for release 'cuteafd-v11.0-rc2' targeting production "
                "with canary, 25%, and 100% traffic stages, explicit health checks, and required "
                "approvals. Return ONLY JSON matching the schema."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={"type": "json_schema", "json_schema": _STRICT_SCHEMAS["deployment_plan"]},
        ),
        PromptCase(
            suite="strict_json_schema",
            case_id="code_review_findings",
            prompt=(
                "Review a speculative decoding patch where probe rows were logged inside the per-member "
                "loop before later members could return RequestFailure, and a comment claimed "
                "RequestFailure only fired pre-execution. Return 2 structured findings in strict JSON."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": _STRICT_SCHEMAS["code_review_findings"],
            },
        ),
        PromptCase(
            suite="strict_json_schema",
            case_id="api_contract_audit",
            prompt=(
                "Audit changing POST /v1/chat/completions to add an optional 'grammar_trace_id' field "
                "while removing legacy 'deprecated_mode'. List the changes, backward compatibility, "
                "and HTTP status codes strictly matching the schema."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": _STRICT_SCHEMAS["api_contract_audit"],
            },
        ),
    ]

    tool_required_cases = [
        PromptCase(
            suite="tool_call_required",
            case_id="metrics_p99_ttft",
            prompt=(
                "Check the p99 time-to-first-token metric on host 'node-gpu-01' over the last 30 minutes "
                "using the appropriate tool."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="required",
        ),
        PromptCase(
            suite="tool_call_required",
            case_id="logs_kv_errors",
            prompt=(
                "Inspect the latest 25 error logs from service 'prefix-cache' mentioning 'eviction' "
                "using the log inspection tool."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="required",
        ),
        PromptCase(
            suite="tool_call_required",
            case_id="ticket_drafter_collapse",
            prompt=(
                "File a sev2 incident ticket against component 'drafter' without paging oncall: "
                "JSON schema decoding causes 60% position-0 draft collapse on strict enum keys."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="required",
        ),
        PromptCase(
            suite="tool_call_required",
            case_id="metrics_decode_tps",
            prompt=(
                "Fetch mean decode_tok_s on host 'node-gpu-02' over the last 15 minutes so we can "
                "compare against our baseline card."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="required",
        ),
    ]

    tool_auto_cases = [
        PromptCase(
            suite="tool_call_auto",
            case_id="auto_need_metrics",
            prompt=(
                "Our latency dashboard looks flat, but users report slow responses on 'node-gpu-03'. "
                "If a tool call helps verify current p95 ttft_ms over the past 20 minutes, call it; "
                "otherwise explain next steps."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="auto",
        ),
        PromptCase(
            suite="tool_call_auto",
            case_id="auto_direct_explanation",
            prompt=(
                "Explain in 3 concise sentences why speculative decoding must verify forced tokens "
                "through the target model to preserve strict bitwise decode invariance. No tool call "
                "is needed unless you must inspect live cluster state."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="auto",
        ),
        PromptCase(
            suite="tool_call_auto",
            case_id="auto_inspect_warn_logs",
            prompt=(
                "Check recent warning logs (limit 10) for service 'gateway' containing 'timeout' "
                "before suggesting a mitigation."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="auto",
        ),
        PromptCase(
            suite="tool_call_auto",
            case_id="auto_file_sev3",
            prompt=(
                "If this warrants tracking, open a sev3 ticket on component 'scheduler' (no page) "
                "noting that C8 mixed batches can reclaim trimmed draft rows after pre-settlement."
            ),
            constrained=True,
            expected_grammar_kind="tool_call",
            tools=_STRICT_TOOLS,
            tool_choice="auto",
        ),
    ]

    compact_extraction_cases = [
        PromptCase(
            suite="compact_json_extraction",
            case_id="telemetry_record",
            prompt=(
                "Extract the compact telemetry record from this status line as strict JSON: "
                "'raptor gpu1 temp=74C cap=425W state=warm throttle=false -> log'."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": _COMPACT_EXTRACTION_SCHEMAS["telemetry_record"],
            },
        ),
        PromptCase(
            suite="compact_json_extraction",
            case_id="alert_batch",
            prompt=(
                "Convert these prod-us alerts into compact strict JSON (version 2): "
                "(1) ECC critical unacknowledged no-retry; (2) RDMA_DROP warning acknowledged retry; "
                "(3) TEMP_HIGH warning acknowledged no-retry."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": _COMPACT_EXTRACTION_SCHEMAS["alert_batch"],
            },
        ),
        PromptCase(
            suite="compact_json_extraction",
            case_id="benchmark_verdict",
            prompt=(
                "Encode this benchmark verdict in compact strict JSON: kind=phase0_eval, "
                "family=qwen4, concurrency=8, lossless=true, confounded=false, gate=GO, delta_pct=7.4."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": _COMPACT_EXTRACTION_SCHEMAS["benchmark_verdict"],
            },
        ),
        PromptCase(
            suite="compact_json_extraction",
            case_id="packet_classification",
            prompt=(
                "Classify this NIC descriptor into compact strict JSON: RoCE v2 egress traffic, "
                "priority 3, ECN marked, not dropped, assigned to queue 5."
            ),
            constrained=True,
            expected_grammar_kind="json_schema",
            response_format={
                "type": "json_schema",
                "json_schema": _COMPACT_EXTRACTION_SCHEMAS["packet_classification"],
            },
        ),
    ]

    # Matched unconstrained control on identical prompts from strict_json_schema + compact_json_extraction.
    unconstrained_control_cases = [
        PromptCase(
            suite="unconstrained_control",
            case_id=f"ctrl_{c.suite}_{c.case_id}",
            prompt=c.prompt,
            constrained=False,
            expected_grammar_kind="none",
        )
        for c in (strict_json_cases + compact_extraction_cases)
    ]

    return {
        "strict_json_schema": strict_json_cases,
        "tool_call_required": tool_required_cases,
        "tool_call_auto": tool_auto_cases,
        "compact_json_extraction": compact_extraction_cases,
        "unconstrained_control": unconstrained_control_cases,
    }


DEFAULT_SUITES = (
    "strict_json_schema",
    "tool_call_required",
    "tool_call_auto",
    "compact_json_extraction",
    "unconstrained_control",
)


# ---------------------------------------------------------------------------
# Trace Data Structures & Parser (matches cuteafd-daemon-shared/src/shared/constraints.rs)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ConstrainedMemberRecord:
    family: str
    lane: int
    request_id: int
    grammar_kind: str
    stop_ids: tuple[int, ...]
    min_tokens: int
    ignore_eos: bool
    # Upper bound on remaining emitted tokens (counts bonus token, ignores verify row limits,
    # and outside V4.1 is 1 too high when KV context capacity binds — see claude #42660 #3).
    remaining_capacity: int
    in_reasoning: bool
    phase: str
    raw_draft_len: int
    verified_draft_len: int
    accepted_drafts: int
    truncation_reason: str
    grammar_truncated_at: int | None
    grammar_truncated_source: str
    all_masks_none: bool
    forced_unaccepted_tokens: int
    batch_constrained_seqs: int = 1
    batch_total_seqs: int = 1


@dataclasses.dataclass(frozen=True)
class RoundTimingSample:
    round_ms: float
    draft_ms: float | None
    verify_ms: float | None
    seqs: int | None
    rows: int | None


@dataclasses.dataclass
class ParsedTrace:
    members: list[ConstrainedMemberRecord]
    timings: list[RoundTimingSample]
    constrained_round_records: int
    ignored_lines: int
    families: list[str]


def _norm_enum(value: Any, default: str) -> str:
    if value is None:
        return default
    text = str(value).strip().lower()
    return text if text else default


def _parse_json_object_from_line(line: str) -> dict[str, Any] | None:
    s = line.strip()
    if not s:
        return None
    if not s.startswith("{"):
        brace = s.find("{")
        if brace < 0:
            return None
        s = s[brace:]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_trace_lines(lines: list[str] | Any) -> ParsedTrace:
    """Parse CuteAFD `SPECULATION_TRACE` JSONL lines (`constrained_round` + timing records)."""
    members: list[ConstrainedMemberRecord] = []
    timings: list[RoundTimingSample] = []
    constrained_round_records = 0
    ignored_lines = 0
    families_seen: set[str] = set()

    for raw_line in lines:
        if not raw_line or not raw_line.strip():
            continue
        obj = _parse_json_object_from_line(raw_line)
        if obj is None:
            ignored_lines += 1
            continue

        rec_type = obj.get("type")
        if rec_type == "constrained_round":
            reqs = obj.get("requests")
            if not isinstance(reqs, list):
                ignored_lines += 1
                continue
            constrained_round_records += 1
            family = str(obj.get("family", "unknown"))
            families_seen.add(family)
            lane = int(obj.get("lane", 0))
            batch_total_seqs = len(reqs)
            batch_constrained_seqs = sum(
                1
                for r in reqs
                if isinstance(r, dict) and _norm_enum(r.get("grammar_kind"), "none") != "none"
            )
            for req in reqs:
                if not isinstance(req, dict):
                    continue
                in_reasoning = bool(req.get("in_reasoning", False))
                raw_phase = req.get("phase")
                if raw_phase is not None:
                    phase = _norm_enum(raw_phase, "answer")
                else:
                    phase = "reasoning" if in_reasoning else "answer"
                if phase not in VALID_PHASES:
                    phase = "reasoning" if in_reasoning else "answer"

                trunc_at_raw = req.get("grammar_truncated_at")
                trunc_at = None if trunc_at_raw is None else int(trunc_at_raw)
                stop_ids_raw = req.get("stop_ids") or []
                stop_ids = tuple(int(t) for t in stop_ids_raw if isinstance(t, int))

                members.append(
                    ConstrainedMemberRecord(
                        family=family,
                        lane=lane,
                        request_id=int(req.get("id", 0)),
                        grammar_kind=_norm_enum(req.get("grammar_kind"), "none"),
                        stop_ids=stop_ids,
                        min_tokens=int(req.get("min_tokens", 0)),
                        ignore_eos=bool(req.get("ignore_eos", False)),
                        remaining_capacity=max(0, int(req.get("remaining_capacity", 0))),
                        in_reasoning=in_reasoning,
                        phase=phase,
                        raw_draft_len=max(0, int(req.get("raw_draft_len", 0))),
                        verified_draft_len=max(0, int(req.get("verified_draft_len", 0))),
                        accepted_drafts=max(0, int(req.get("accepted_drafts", 0))),
                        truncation_reason=_norm_enum(req.get("truncation_reason"), "none"),
                        grammar_truncated_at=trunc_at,
                        grammar_truncated_source=_norm_enum(
                            req.get("grammar_truncated_source"), "none"
                        ),
                        all_masks_none=bool(req.get("all_masks_none", False)),
                        forced_unaccepted_tokens=max(
                            0, int(req.get("forced_unaccepted_tokens", 0))
                        ),
                        batch_constrained_seqs=batch_constrained_seqs,
                        batch_total_seqs=batch_total_seqs,
                    )
                )
        elif rec_type == "draft_round":
            round_us = obj.get("round_us")
            if isinstance(round_us, (int, float)) and round_us > 0:
                draft_us = obj.get("draft_us")
                verify_us = obj.get("verify_us")
                reqs = obj.get("requests")
                timings.append(
                    RoundTimingSample(
                        round_ms=float(round_us) / 1000.0,
                        draft_ms=float(draft_us) / 1000.0
                        if isinstance(draft_us, (int, float))
                        else None,
                        verify_ms=float(verify_us) / 1000.0
                        if isinstance(verify_us, (int, float))
                        else None,
                        seqs=len(reqs) if isinstance(reqs, list) else None,
                        rows=None,
                    )
                )
        elif isinstance(obj.get("cycle_ms"), (int, float)) and obj["cycle_ms"] > 0:
            verify_ms = obj.get("verify_ms")
            draft_ms = obj.get("draft_ms")
            seqs = obj.get("seqs")
            rows = obj.get("rows")
            timings.append(
                RoundTimingSample(
                    round_ms=float(obj["cycle_ms"]),
                    draft_ms=float(draft_ms) if isinstance(draft_ms, (int, float)) else None,
                    verify_ms=float(verify_ms) if isinstance(verify_ms, (int, float)) else None,
                    seqs=int(seqs) if isinstance(seqs, int) else None,
                    rows=int(rows) if isinstance(rows, int) else None,
                )
            )

    return ParsedTrace(
        members=members,
        timings=timings,
        constrained_round_records=constrained_round_records,
        ignored_lines=ignored_lines,
        families=sorted(families_seen),
    )


def parse_trace_file(
    path: Path,
    start_offset: int = 0,
    end_offset: int | None = None,
) -> ParsedTrace:
    """Read a whole `SPECULATION_TRACE` JSONL file or an exact byte range."""
    with path.open("rb") as fh:
        fh.seek(start_offset)
        if end_offset is None:
            raw = fh.read()
        else:
            raw = fh.read(max(0, end_offset - start_offset))
    text = raw.decode("utf-8", errors="replace")
    return parse_trace_lines(text.splitlines())


# ---------------------------------------------------------------------------
# Phase 0 Metrics & Strict Go/No-Go Analysis
# ---------------------------------------------------------------------------


def _summarize_records(recs: list[ConstrainedMemberRecord]) -> dict[str, Any]:
    rounds = len(recs)
    emitted = sum(1 + r.accepted_drafts for r in recs)
    accepted_total = sum(r.accepted_drafts for r in recs)
    pre_trim_total = sum(r.raw_draft_len for r in recs)
    kept_total = sum(r.verified_draft_len for r in recs)

    reason_counts = {reason: 0 for reason in VALID_TRUNCATION_REASONS}
    for r in recs:
        reason_counts[r.truncation_reason] = reason_counts.get(r.truncation_reason, 0) + 1

    truncated_any = sum(1 for r in recs if r.grammar_truncated_at is not None)
    violations = [r for r in recs if r.truncation_reason == "grammar_violation"]
    violation_at0 = [r for r in violations if r.grammar_truncated_at == 0]
    violation_at0_neural = [
        r for r in violation_at0 if r.grammar_truncated_source == "neural"
    ]
    violation_at0_copy = [r for r in violation_at0 if r.grammar_truncated_source == "copy"]
    violation_later = [
        r for r in violations if r.grammar_truncated_at is None or r.grammar_truncated_at > 0
    ]

    hist: dict[str, dict[str, int]] = {}
    for r in violations:
        key = "null" if r.grammar_truncated_at is None else str(r.grammar_truncated_at)
        bucket = hist.setdefault(key, {"total": 0, "neural": 0, "copy": 0, "none": 0})
        bucket["total"] += 1
        src = r.grammar_truncated_source if r.grammar_truncated_source in ("neural", "copy") else "none"
        bucket[src] += 1

    all_masks_none_count = sum(1 for r in recs if r.all_masks_none)
    forced_unaccepted = sum(r.forced_unaccepted_tokens for r in recs)
    violation_with_forced = sum(1 for r in violations if r.forced_unaccepted_tokens > 0)

    return {
        "rounds": rounds,
        "emitted_tokens": emitted,
        "accepted_drafts_total": accepted_total,
        "mean_accepted_per_round": (accepted_total / rounds) if rounds else 0.0,
        "mean_emitted_per_round": (emitted / rounds) if rounds else 0.0,
        "mean_pre_trim_drafts": (pre_trim_total / rounds) if rounds else 0.0,
        "mean_kept_drafts": (kept_total / rounds) if rounds else 0.0,
        "truncation_reason_counts": reason_counts,
        "grammar_truncated_rounds": truncated_any,
        "grammar_truncation_rate": (truncated_any / rounds) if rounds else 0.0,
        "grammar_violation_rounds": len(violations),
        "grammar_violation_miss_rate": (len(violations) / rounds) if rounds else 0.0,
        "grammar_violation_at0_rounds": len(violation_at0),
        "grammar_violation_at0_rate": (len(violation_at0) / rounds) if rounds else 0.0,
        "grammar_violation_at0_neural_rounds": len(violation_at0_neural),
        "grammar_violation_at0_neural_rate": (len(violation_at0_neural) / rounds) if rounds else 0.0,
        "grammar_violation_at0_copy_rounds": len(violation_at0_copy),
        "grammar_violation_later_rounds": len(violation_later),
        "truncation_index_histogram": dict(sorted(hist.items(), key=lambda kv: (kv[0] == "null", int(kv[0]) if kv[0].isdigit() else 999999))),
        "all_masks_none_rounds": all_masks_none_count,
        "all_masks_none_rate": (all_masks_none_count / rounds) if rounds else 0.0,
        "forced_unaccepted_tokens": forced_unaccepted,
        "forced_unaccepted_rate": (forced_unaccepted / emitted) if emitted else 0.0,
        "forced_on_violation_rounds": violation_with_forced,
        "forced_on_violation_rate": (violation_with_forced / len(violations)) if violations else 0.0,
    }


def _compute_phase_credit(
    phase_name: str,
    phase_recs: list[ConstrainedMemberRecord],
) -> dict[str, Any]:
    """Compute strict Phase 2b credit for a single generation phase (`answer` or `reasoning`).

    Rules enforced (`claude #4644` #4, `codex #4645`, `claude #42660` #3):
      - Credit ONLY rounds with `truncation_reason == "grammar_violation"`,
        `grammar_truncated_at == 0`, AND `grammar_truncated_source == "neural"`.
      - NEVER credit `copy` source or `grammar_truncated_at > 0`.
      - Build comparator ONLY from uncut rounds in this same phase (`truncation_reason == "none"`,
        `grammar_truncated_at is None`, `verified_draft_len > 0`).
      - Bound each credited round's optimistic accepted drafts by
        `max(0, remaining_capacity - 1)` (treated explicitly as an upper bound because
        `remaining_capacity` includes the bonus token, ignores verify row limits, and outside
        V4.1 is +1 when context binds).
      - Explicitly handle missing comparators instead of silently returning 0 or faking a match.
    """
    uncut = [
        r
        for r in phase_recs
        if r.truncation_reason == "none"
        and r.grammar_truncated_at is None
        and r.verified_draft_len > 0
    ]
    uncut_zero_draft = [
        r
        for r in phase_recs
        if r.truncation_reason == "none"
        and r.grammar_truncated_at is None
        and r.verified_draft_len == 0
    ]
    per_req_uncut: dict[int, list[int]] = collections.defaultdict(list)
    for r in uncut:
        per_req_uncut[r.request_id].append(r.accepted_drafts)
    req_comparator = {
        req_id: (sum(vals) / len(vals)) for req_id, vals in per_req_uncut.items()
    }
    workload_comparator = (
        (sum(r.accepted_drafts for r in uncut) / len(uncut)) if uncut else None
    )

    violations = [r for r in phase_recs if r.truncation_reason == "grammar_violation"]
    eligible = [
        r
        for r in violations
        if r.grammar_truncated_at == 0 and r.grammar_truncated_source == "neural"
    ]
    excluded_at0_copy = sum(
        1 for r in violations if r.grammar_truncated_at == 0 and r.grammar_truncated_source == "copy"
    )
    excluded_at0_other = sum(
        1
        for r in violations
        if r.grammar_truncated_at == 0
        and r.grammar_truncated_source not in ("neural", "copy")
    )
    excluded_later_neural = sum(
        1
        for r in violations
        if (r.grammar_truncated_at is None or r.grammar_truncated_at > 0)
        and r.grammar_truncated_source == "neural"
    )
    excluded_later_copy = sum(
        1
        for r in violations
        if (r.grammar_truncated_at is None or r.grammar_truncated_at > 0)
        and r.grammar_truncated_source == "copy"
    )
    excluded_later_other = (
        len(violations)
        - len(eligible)
        - excluded_at0_copy
        - excluded_at0_other
        - excluded_later_neural
        - excluded_later_copy
    )

    used_request_comparator = 0
    used_workload_comparator = 0
    used_missing_comparator_fallback = 0
    capacity_clamped_rounds = 0
    unbounded_credit_tokens = 0.0
    capacity_bounded_credit_tokens = 0.0

    for r in eligible:
        if r.request_id in req_comparator:
            comp_mean = req_comparator[r.request_id]
            used_request_comparator += 1
        elif workload_comparator is not None:
            comp_mean = workload_comparator
            used_workload_comparator += 1
        else:
            # Explicit missing-comparator upper-bound fallback (`codex #4645`):
            # when 100% of rounds in this phase collapsed and zero uncut comparators exist,
            # use the drafter's pre-trim proposal length `raw_draft_len` (still bounded by
            # feasible remaining capacity) and flag `comparator_status` explicitly.
            comp_mean = float(r.raw_draft_len)
            used_missing_comparator_fallback += 1

        # `remaining_capacity` is an upper bound on remaining emitted tokens (includes bonus
        # token -> max feasible accepted drafts <= max(0, remaining_capacity - 1)).
        feasible_draft_upper_bound = float(max(0, r.remaining_capacity - 1))
        raw_credit = max(0.0, comp_mean - float(r.accepted_drafts))
        bounded_opt = max(float(r.accepted_drafts), min(comp_mean, feasible_draft_upper_bound))
        bounded_credit = max(0.0, bounded_opt - float(r.accepted_drafts))
        if bounded_credit + 1e-12 < raw_credit:
            capacity_clamped_rounds += 1
        unbounded_credit_tokens += raw_credit
        capacity_bounded_credit_tokens += bounded_credit

    if not eligible:
        comparator_status = "no_eligible_misses"
    elif used_missing_comparator_fallback > 0:
        comparator_status = "missing_comparator_heuristic_upper_bound"
    elif used_workload_comparator > 0 and used_request_comparator == 0:
        comparator_status = "workload_uncut_heuristic_upper_bound"
    elif used_workload_comparator > 0:
        comparator_status = "mixed_request_and_workload_uncut_upper_bound"
    else:
        comparator_status = "request_uncut_upper_bound"

    phase_emitted = sum(1 + r.accepted_drafts for r in phase_recs)
    return {
        "phase": phase_name,
        "phase_rounds": len(phase_recs),
        "phase_emitted_tokens": phase_emitted,
        "total_grammar_violations": len(violations),
        "eligible_at0_neural_rounds": len(eligible),
        "excluded_violations": {
            "at0_copy": excluded_at0_copy,
            "at0_other_source": excluded_at0_other,
            "later_index_neural": excluded_later_neural,
            "later_index_copy": excluded_later_copy,
            "later_index_other": excluded_later_other,
        },
        "comparator": {
            "status": comparator_status,
            "uncut_active_rounds": len(uncut),
            "uncut_zero_draft_rounds": len(uncut_zero_draft),
            "workload_uncut_mean_accepted": workload_comparator,
            "eligible_using_request_comparator": used_request_comparator,
            "eligible_using_workload_comparator": used_workload_comparator,
            "eligible_using_missing_fallback": used_missing_comparator_fallback,
            "note": (
                "Uncut mean acceptance is an optimistic upper-bound heuristic; "
                "remaining_capacity is treated strictly as an upper bound "
                "(feasible_draft_upper_bound = max(0, remaining_capacity - 1))."
            ),
        },
        "capacity_clamped_rounds": capacity_clamped_rounds,
        "unbounded_credit_tokens": unbounded_credit_tokens,
        "capacity_bounded_credit_tokens": capacity_bounded_credit_tokens,
        "phase_only_token_gain": (
            (capacity_bounded_credit_tokens / phase_emitted) if phase_emitted else 0.0
        ),
    }


def analyze_trace_slice(
    name: str,
    parsed: ParsedTrace,
    *,
    phase2a_threshold: float = PHASE2A_FORCED_UNACCEPTED_THRESHOLD,
    phase2b_threshold: float = PHASE2B_NET_CEILING_THRESHOLD,
    mask_overhead_us_per_req: float = DEFAULT_MASK_OVERHEAD_US_PER_REQ,
    round_ms_override: float | None = None,
    concurrency_override: float | None = None,
) -> dict[str, Any]:
    """Compute complete Phase 0 metrics and Phase 2a / Phase 2b Go/No-Go verdicts for one slice."""
    all_recs = parsed.members
    constrained_recs = [r for r in all_recs if r.grammar_kind != "none"]
    unconstrained_recs = [r for r in all_recs if r.grammar_kind == "none"]

    reasoning_recs = [r for r in constrained_recs if r.phase == "reasoning"]
    answer_recs = [r for r in constrained_recs if r.phase == "answer"]

    all_summary = _summarize_records(all_recs)
    constrained_summary = _summarize_records(constrained_recs)
    unconstrained_summary = _summarize_records(unconstrained_recs)
    reasoning_summary = _summarize_records(reasoning_recs)
    answer_summary = _summarize_records(answer_recs)

    answer_credit = _compute_phase_credit("answer", answer_recs)
    reasoning_credit = _compute_phase_credit("reasoning", reasoning_recs)

    whole_req_emitted = constrained_summary["emitted_tokens"]

    # Primary Phase 2b gate credits ONLY post-reasoning (`answer` phase) index-0 neural misses
    # against post-reasoning uncut comparators, over the whole-request emitted-token denominator.
    gross_whole_req_gain = (
        (answer_credit["capacity_bounded_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    unbounded_whole_req_gain = (
        (answer_credit["unbounded_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    reasoning_only_credit_whole_req_gain = (
        (reasoning_credit["capacity_bounded_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )

    # Estimate mask-fill + H2D latency overhead Delta T_m / T_round.
    measured_round_ms = (
        (sum(t.round_ms for t in parsed.timings) / len(parsed.timings))
        if parsed.timings
        else None
    )
    effective_round_ms = round_ms_override if round_ms_override is not None else measured_round_ms
    if concurrency_override is not None:
        effective_concurrency = float(concurrency_override)
    elif constrained_recs:
        effective_concurrency = sum(r.batch_constrained_seqs for r in constrained_recs) / len(
            constrained_recs
        )
    else:
        effective_concurrency = 1.0

    estimated_mask_overhead_ms = (mask_overhead_us_per_req * effective_concurrency) / 1000.0
    if effective_round_ms is not None and effective_round_ms > 0.0:
        overhead_applied = True
        overhead_ratio = estimated_mask_overhead_ms / effective_round_ms
        net_whole_req_gain = (1.0 + gross_whole_req_gain) / (1.0 + overhead_ratio) - 1.0
    else:
        overhead_applied = False
        overhead_ratio = None
        net_whole_req_gain = gross_whole_req_gain

    phase2b_go = bool(whole_req_emitted > 0 and net_whole_req_gain >= phase2b_threshold)
    phase2a_rate = constrained_summary["forced_unaccepted_rate"]
    phase2a_go = bool(whole_req_emitted > 0 and phase2a_rate >= phase2a_threshold)

    grammar_kinds = dict(collections.Counter(r.grammar_kind for r in all_recs))

    return {
        "slice": name,
        "families": parsed.families,
        "constrained_round_records": parsed.constrained_round_records,
        "ignored_lines": parsed.ignored_lines,
        "grammar_kind_counts": grammar_kinds,
        "all_rounds": all_summary,
        "constrained": constrained_summary,
        "unconstrained": unconstrained_summary,
        "phases": {
            "reasoning": reasoning_summary,
            "answer": answer_summary,
        },
        "timing": {
            "samples": len(parsed.timings),
            "measured_mean_round_ms": measured_round_ms,
            "effective_round_ms": effective_round_ms,
            "effective_constrained_concurrency": effective_concurrency,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
            "estimated_mask_overhead_ms": estimated_mask_overhead_ms,
            "overhead_applied": overhead_applied,
            "overhead_fraction_of_round": overhead_ratio,
        },
        "phase2a": {
            "verdict": "GO" if phase2a_go else "NO-GO",
            "threshold": phase2a_threshold,
            "whole_request_forced_unaccepted_tokens": constrained_summary["forced_unaccepted_tokens"],
            "whole_request_emitted_tokens": whole_req_emitted,
            "whole_request_forced_unaccepted_rate": phase2a_rate,
            "reasoning_forced_unaccepted_tokens": reasoning_summary["forced_unaccepted_tokens"],
            "reasoning_forced_unaccepted_rate": reasoning_summary["forced_unaccepted_rate"],
            "answer_forced_unaccepted_tokens": answer_summary["forced_unaccepted_tokens"],
            "answer_forced_unaccepted_rate": answer_summary["forced_unaccepted_rate"],
            "forced_on_violation_rate": constrained_summary["forced_on_violation_rate"],
        },
        "phase2b": {
            "verdict": "GO" if phase2b_go else "NO-GO",
            "threshold": phase2b_threshold,
            "credit_rule": (
                "Credit ONLY answer-phase (post-reasoning) grammar_violation rounds with "
                "grammar_truncated_at == 0 and grammar_truncated_source == 'neural', "
                "bounded by max(0, remaining_capacity - 1) upper bound, over whole-request "
                "emitted tokens."
            ),
            "whole_request_emitted_tokens": whole_req_emitted,
            "gross_whole_request_ceiling": gross_whole_req_gain,
            "unbounded_whole_request_ceiling": unbounded_whole_req_gain,
            "net_whole_request_ceiling": net_whole_req_gain,
            "overhead_applied": overhead_applied,
            "missing_answer_comparator": (
                answer_credit["comparator"]["eligible_using_missing_fallback"] > 0
            ),
            "answer_phase": answer_credit,
            "reasoning_phase": reasoning_credit,
            "reasoning_phase_credit_whole_request_fraction": reasoning_only_credit_whole_req_gain,
        },
    }


def evaluate_phase0_report(
    slices: dict[str, ParsedTrace],
    *,
    phase2a_threshold: float = PHASE2A_FORCED_UNACCEPTED_THRESHOLD,
    phase2b_threshold: float = PHASE2B_NET_CEILING_THRESHOLD,
    mask_overhead_us_per_req: float = DEFAULT_MASK_OVERHEAD_US_PER_REQ,
    round_ms_override: float | None = None,
    concurrency_override: float | None = None,
    lossless_report: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all slices plus an aggregate view and render the overall Go/No-Go decision."""
    per_slice: dict[str, dict[str, Any]] = {}
    all_members: list[ConstrainedMemberRecord] = []
    all_timings: list[RoundTimingSample] = []
    total_records = 0
    total_ignored = 0
    families_seen: set[str] = set()

    for name, parsed in slices.items():
        per_slice[name] = analyze_trace_slice(
            name,
            parsed,
            phase2a_threshold=phase2a_threshold,
            phase2b_threshold=phase2b_threshold,
            mask_overhead_us_per_req=mask_overhead_us_per_req,
            round_ms_override=round_ms_override,
            concurrency_override=concurrency_override,
        )
        all_members.extend(parsed.members)
        all_timings.extend(parsed.timings)
        total_records += parsed.constrained_round_records
        total_ignored += parsed.ignored_lines
        families_seen.update(parsed.families)

    aggregate_parsed = ParsedTrace(
        members=all_members,
        timings=all_timings,
        constrained_round_records=total_records,
        ignored_lines=total_ignored,
        families=sorted(families_seen),
    )
    aggregate = analyze_trace_slice(
        "aggregate",
        aggregate_parsed,
        phase2a_threshold=phase2a_threshold,
        phase2b_threshold=phase2b_threshold,
        mask_overhead_us_per_req=mask_overhead_us_per_req,
        round_ms_override=round_ms_override,
        concurrency_override=concurrency_override,
    )

    constrained_slices = [
        s for s in per_slice.values() if s["constrained"]["emitted_tokens"] > 0
    ]
    phase2a_go_slices = [
        s["slice"] for s in constrained_slices if s["phase2a"]["verdict"] == "GO"
    ]
    phase2b_go_slices = [
        s["slice"] for s in constrained_slices if s["phase2b"]["verdict"] == "GO"
    ]

    best_2b_slice = None
    best_2b_ceiling = None
    for s in constrained_slices:
        val = s["phase2b"]["net_whole_request_ceiling"]
        if best_2b_ceiling is None or val > best_2b_ceiling:
            best_2b_ceiling = val
            best_2b_slice = s["slice"]

    best_2a_slice = None
    best_2a_rate = None
    for s in constrained_slices:
        val = s["phase2a"]["whole_request_forced_unaccepted_rate"]
        if best_2a_rate is None or val > best_2a_rate:
            best_2a_rate = val
            best_2a_slice = s["slice"]

    lossless_status = "NOT_RUN"
    if lossless_report is not None:
        lossless_status = "PASS" if lossless_report.get("passed") else "FAIL"

    overall_2a = "GO" if phase2a_go_slices else "NO-GO"
    overall_2b = "GO" if phase2b_go_slices else "NO-GO"

    return {
        "schema_version": 1,
        "rfc": "rfc-1289-constrained-spec-r2.md",
        "thresholds": {
            "phase2a_forced_unaccepted_rate": phase2a_threshold,
            "phase2b_net_whole_request_ceiling": phase2b_threshold,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
        },
        "decision": {
            "phase2a": overall_2a,
            "phase2a_qualifying_slices": phase2a_go_slices,
            "phase2a_best_slice": best_2a_slice,
            "phase2a_best_rate": best_2a_rate,
            "phase2b": overall_2b,
            "phase2b_qualifying_slices": phase2b_go_slices,
            "phase2b_best_slice": best_2b_slice,
            "phase2b_best_net_ceiling": best_2b_ceiling,
            "real_grammar_lossless_gate": lossless_status,
            "claude_42660_hardware_check_required": lossless_status != "PASS",
        },
        "aggregate": aggregate,
        "slices": per_slice,
        "lossless": lossless_report,
        "run_metadata": run_metadata,
    }


# ---------------------------------------------------------------------------
# Markdown Go/No-Go Report Renderer
# ---------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.2f}%"


def _fmt(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise, auditable Markdown Phase 0 Go/No-Go report."""
    dec = report["decision"]
    thr = report["thresholds"]
    lines: list[str] = []
    lines.append("# Spec `#1289` Phase 0 Constrained Speculation Go/No-Go Report")
    lines.append("")
    lines.append("## Overall Verdict")
    lines.append("")
    lines.append(f"- **Phase 2a (`popcount == 1` forced-token splicing, bar >= {_pct(thr['phase2a_forced_unaccepted_rate'])} whole-request):** **{dec['phase2a']}** (best: `{dec['phase2a_best_slice']}` @ {_pct(dec['phase2a_best_rate'])})")
    lines.append(f"- **Phase 2b (step-0 GPU mask, bar >= +{_pct(thr['phase2b_net_whole_request_ceiling'])} net whole-request ceiling):** **{dec['phase2b']}** (best: `{dec['phase2b_best_slice']}` @ {_pct(dec['phase2b_best_net_ceiling'])})")
    lines.append(f"- **Real-grammar `spec == decode` lossless check (`claude #42660` #4):** **{dec['real_grammar_lossless_gate']}**")
    if dec["claude_42660_hardware_check_required"]:
        lines.append(
            "  - *Reminder (`claude #42660` #4): Run one real-grammar drafts-on vs drafts-off hardware check (same greedy tokens + speed of both) before locking Phase 0 conclusions or opening Phase 2b.*"
        )
    lines.append("")

    ordered_slices = list(report["slices"].values()) + [report["aggregate"]]

    lines.append("## Per-Slice Speculation & Truncation Summary (Constrained Rounds)")
    lines.append("")
    lines.append(
        "| Slice | Families | Rounds | Emitted | Mean Acc/Rnd | Pre-Trim | Kept | Trunc Rate | Violation Rate | k=0 Neural Rate | All-Masks-None |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in ordered_slices:
        c = s["constrained"]
        fams = ",".join(s["families"]) or "-"
        lines.append(
            f"| `{s['slice']}` | {fams} | {c['rounds']} | {c['emitted_tokens']} | "
            f"{_fmt(c['mean_accepted_per_round'])} | {_fmt(c['mean_pre_trim_drafts'])} | "
            f"{_fmt(c['mean_kept_drafts'])} | {_pct(c['grammar_truncation_rate'])} | "
            f"{_pct(c['grammar_violation_miss_rate'])} | {_pct(c['grammar_violation_at0_neural_rate'])} | "
            f"{_pct(c['all_masks_none_rate'])} |"
        )
    lines.append("")

    lines.append("## Reasoning vs. Answer Phase Split")
    lines.append("")
    lines.append(
        "| Slice | Phase | Rounds | Emitted | Mean Acc/Rnd | Violation Rate | k=0 Neural | Forced Unacc Rate |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for s in ordered_slices:
        for phase_name in ("reasoning", "answer"):
            p = s["phases"][phase_name]
            lines.append(
                f"| `{s['slice']}` | `{phase_name}` | {p['rounds']} | {p['emitted_tokens']} | "
                f"{_fmt(p['mean_accepted_per_round'])} | {_pct(p['grammar_violation_miss_rate'])} | "
                f"{p['grammar_violation_at0_neural_rounds']} | {_pct(p['forced_unaccepted_rate'])} |"
            )
    lines.append("")

    lines.append("## Phase 2b Strict Credit Audit (`index == 0` & `source == neural` Post-Reasoning Only)")
    lines.append("")
    lines.append(
        "| Slice | Ans Viol | Eligible k=0 Neural | Excl k=0 Copy | Excl k>0 | Comparator (Status / Mean) | Cap-Clamped | Credit Tok | Gross Ceil | Mask Ovh | Net Ceil | Verdict |"
    )
    lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---|")
    for s in ordered_slices:
        p2b = s["phase2b"]
        ans = p2b["answer_phase"]
        excl = ans["excluded_violations"]
        excl_later = (
            excl["later_index_neural"] + excl["later_index_copy"] + excl["later_index_other"]
        )
        comp = ans["comparator"]
        comp_desc = f"{comp['status']} ({_fmt(comp['workload_uncut_mean_accepted'])})"
        t = s["timing"]
        ovh_desc = (
            f"{_fmt(t['estimated_mask_overhead_ms'], 3)}ms / {_fmt(t['effective_round_ms'], 2)}ms"
            if t["overhead_applied"]
            else "unapplied (no round_ms)"
        )
        lines.append(
            f"| `{s['slice']}` | {ans['total_grammar_violations']} | {ans['eligible_at0_neural_rounds']} | "
            f"{excl['at0_copy']} | {excl_later} | {comp_desc} | {ans['capacity_clamped_rounds']} | "
            f"{_fmt(ans['capacity_bounded_credit_tokens'])} | {_pct(p2b['gross_whole_request_ceiling'])} | "
            f"{ovh_desc} | {_pct(p2b['net_whole_request_ceiling'])} | **{p2b['verdict']}** |"
        )
    lines.append("")

    lines.append("## Phase 2a Forced-Token Density Audit (`popcount == 1` Unaccepted)")
    lines.append("")
    lines.append(
        "| Slice | Forced Unacc Tok | Whole-Req Emitted | Whole-Req Rate | Answer Rate | Viol-Forced Overlap | Verdict |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---|")
    for s in ordered_slices:
        p2a = s["phase2a"]
        lines.append(
            f"| `{s['slice']}` | {p2a['whole_request_forced_unaccepted_tokens']} | "
            f"{p2a['whole_request_emitted_tokens']} | {_pct(p2a['whole_request_forced_unaccepted_rate'])} | "
            f"{_pct(p2a['answer_forced_unaccepted_rate'])} | {_pct(p2a['forced_on_violation_rate'])} | "
            f"**{p2a['verdict']}** |"
        )
    lines.append("")

    if report.get("lossless") is not None:
        ll = report["lossless"]
        lines.append("## Real-Grammar Bitwise `spec == decode` Check")
        lines.append("")
        lines.append(
            f"- **Verdict:** **{'PASS' if ll['passed'] else 'FAIL'}** "
            f"({ll['exact_matches']}/{ll['total_cases']} exact matches, "
            f"{ll['mismatches']} mismatches, {ll['missing']} missing)"
        )
        lines.append(
            f"- **Delivered tok/s:** reference (spec OFF) = {_fmt(ll['reference_tps'])} tok/s, "
            f"candidate (spec ON) = {_fmt(ll['candidate_tps'])} tok/s, "
            f"ratio (ON/OFF) = {_fmt(ll['speedup_ratio'], 3)}x"
        )
        if ll.get("failures"):
            lines.append("")
            lines.append("| Suite | C | Case | Kind | Detail |")
            lines.append("|---|---:|---|---|---|")
            for f in ll["failures"][:20]:
                lines.append(
                    f"| `{f['suite']}` | {f['concurrency']} | `{f['case_id']}` | `{f['kind']}` | {f['detail']} |"
                )
        lines.append("")

    lines.append("## Upper-Bound Caveats (`claude #4644`, `codex #4645`, `claude #42660`)")
    lines.append("")
    lines.append(
        "- `remaining_capacity` is treated strictly as an **upper bound** (`feasible_draft_upper_bound = max(0, remaining_capacity - 1)`): it includes the bonus token, ignores per-round `DECODE_ROWS` limits, and outside V4.1 is 1 too high when KV context capacity binds."
    )
    lines.append(
        "- Uncut post-reasoning mean acceptance is an **optimistic upper-bound heuristic**; any slice with zero uncut post-reasoning rounds is flagged as `missing_comparator_heuristic_upper_bound`."
    )
    lines.append(
        "- Only `grammar_truncated_at == 0` misses from `grammar_truncated_source == 'neural'` in the post-reasoning `answer` phase receive Phase 2b credit; `copy` misses and `index > 0` misses receive zero credit."
    )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live HTTP Client & Lossless Parity Comparison
# ---------------------------------------------------------------------------


def read_api_key(explicit: str | None = None) -> str:
    if explicit:
        return explicit
    path = os.environ.get("CUTEAFD_API_KEY_FILE")
    if path and os.path.exists(path):
        return Path(path).read_text(encoding="utf-8").strip()
    return os.environ.get("CUTEAFD_API_KEY", "")


def http_json(
    url: str,
    *,
    api_key: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None
    method = "GET"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_optional_json(url: str, api_key: str = "", timeout: float = 15.0) -> dict[str, Any] | None:
    try:
        return http_json(url, api_key=api_key, timeout=timeout)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def discover_model(base_url: str, api_key: str) -> str:
    models = http_json(f"{base_url}/v1/models", api_key=api_key, timeout=30.0)
    data = models.get("data") or []
    if not data or not isinstance(data[0], dict) or not data[0].get("id"):
        raise RuntimeError(f"Unable to discover model ID from {base_url}/v1/models")
    return str(data[0]["id"])


def canonicalize_tool_calls(tool_calls: Any) -> list[dict[str, Any]]:
    if not isinstance(tool_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function")
        if isinstance(fn, dict):
            name = fn.get("name", "")
            arguments = fn.get("arguments", "")
        else:
            name = call.get("name", "")
            arguments = call.get("arguments", "")
        out.append(
            {
                "type": call.get("type", "function"),
                "name": name,
                "arguments": arguments,
            }
        )
    return out


def format_prompt(case: PromptCase, *, concurrency: int, nonce_seed: int | None) -> str:
    if nonce_seed is None:
        return case.prompt
    return f"[phase0:{nonce_seed}:{case.suite}:{case.case_id}:c{concurrency}] {case.prompt}"


def build_chat_payload(
    case: PromptCase,
    *,
    model: str,
    concurrency: int,
    nonce_seed: int | None,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> tuple[dict[str, Any], str]:
    prompt_text = format_prompt(case, concurrency=concurrency, nonce_seed=nonce_seed)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if case.response_format is not None:
        payload["response_format"] = case.response_format
    if case.tools is not None:
        payload["tools"] = case.tools
    if case.tool_choice is not None:
        payload["tool_choice"] = case.tool_choice
    prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    return payload, prompt_sha256


def complete_case(
    base_url: str,
    api_key: str,
    model: str,
    case: PromptCase,
    *,
    concurrency: int,
    nonce_seed: int | None,
    max_tokens: int,
    temperature: float,
    seed: int,
    timeout: float = 300.0,
) -> dict[str, Any]:
    payload, prompt_sha256 = build_chat_payload(
        case,
        model=model,
        concurrency=concurrency,
        nonce_seed=nonce_seed,
        max_tokens=max_tokens,
        temperature=temperature,
        seed=seed,
    )
    t0 = time.perf_counter()
    resp = http_json(
        f"{base_url}/v1/chat/completions",
        api_key=api_key,
        payload=payload,
        timeout=timeout,
    )
    wall_s = time.perf_counter() - t0
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning_content = msg.get("reasoning_content") or ""
    tool_calls = canonicalize_tool_calls(msg.get("tool_calls"))
    usage = resp.get("usage") or {}
    completion_tokens = int(usage.get("completion_tokens", 0))
    prompt_tokens = int(usage.get("prompt_tokens", 0))

    json_valid: bool | None = None
    if case.response_format is not None:
        try:
            json.loads(content)
            json_valid = True
        except json.JSONDecodeError:
            json_valid = False

    return {
        "suite": case.suite,
        "concurrency": concurrency,
        "case_id": case.case_id,
        "constrained": case.constrained,
        "expected_grammar_kind": case.expected_grammar_kind,
        "prompt_sha256": prompt_sha256,
        "wall_s": wall_s,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": choice.get("finish_reason"),
        "content": content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls,
        "tool_call_count": len(tool_calls),
        "json_valid": json_valid,
    }


def _extract_constrained_stats(stats: dict[str, Any] | None) -> dict[str, int] | None:
    if not isinstance(stats, dict):
        return None
    # Support both top-level `constrained` and nested under `speculation` / `draft_policy`.
    for container in (stats, stats.get("speculation"), stats.get("draft_policy")):
        if isinstance(container, dict) and isinstance(container.get("constrained"), dict):
            return {
                str(k): int(v)
                for k, v in container["constrained"].items()
                if isinstance(v, int)
            }
    return None


def _diff_stats(before: dict[str, int] | None, after: dict[str, int] | None) -> dict[str, int] | None:
    if before is None or after is None:
        return None
    return {k: after.get(k, 0) - before.get(k, 0) for k in after}


def run_benchmark_against_endpoint(
    base_url: str,
    *,
    api_key: str,
    model: str | None,
    suite_names: list[str],
    concurrencies: list[int],
    max_tokens: int,
    temperature: float,
    seed: int,
    nonce_seed: int | None,
    warmup: int,
    trace_file: Path | None,
    trace_flush_ms: int,
    timeout: float,
) -> dict[str, Any]:
    """Execute selected Phase 0 suites against a live endpoint and record responses + trace offsets."""
    base_url = base_url.rstrip("/")
    resolved_model = model or discover_model(base_url, api_key)
    all_suites = build_suites()
    for name in suite_names:
        if name not in all_suites:
            raise ValueError(f"Unknown suite {name!r}; available: {sorted(all_suites)}")

    thermal_before = fetch_optional_json(f"{base_url}/v1/thermal", api_key)
    results: list[dict[str, Any]] = []
    suite_runs: list[dict[str, Any]] = []

    for level in concurrencies:
        if warmup > 0:
            warm_case = all_suites[suite_names[0]][0]
            for w in range(warmup):
                warm_seed = None if nonce_seed is None else (nonce_seed + 100000 + level * 100 + w)
                complete_case(
                    base_url,
                    api_key,
                    resolved_model,
                    warm_case,
                    concurrency=level,
                    nonce_seed=warm_seed,
                    max_tokens=min(max_tokens, 64),
                    temperature=temperature,
                    seed=seed,
                    timeout=timeout,
                )

        for suite_name in suite_names:
            cases = all_suites[suite_name]
            stats_before = _extract_constrained_stats(
                fetch_optional_json(f"{base_url}/v1/stats", api_key)
            )
            if trace_file is not None and trace_flush_ms > 0:
                time.sleep(trace_flush_ms / 1000.0)
            start_offset = trace_file.stat().st_size if (trace_file and trace_file.exists()) else 0

            batch_t0 = time.perf_counter()
            if level <= 1:
                batch_results = [
                    complete_case(
                        base_url,
                        api_key,
                        resolved_model,
                        c,
                        concurrency=level,
                        nonce_seed=nonce_seed,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        seed=seed,
                        timeout=timeout,
                    )
                    for c in cases
                ]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
                    futs = [
                        pool.submit(
                            complete_case,
                            base_url,
                            api_key,
                            resolved_model,
                            c,
                            concurrency=level,
                            nonce_seed=nonce_seed,
                            max_tokens=max_tokens,
                            temperature=temperature,
                            seed=seed,
                            timeout=timeout,
                        )
                        for c in cases
                    ]
                    batch_results = [f.result() for f in futs]
            batch_wall_s = time.perf_counter() - batch_t0

            if trace_file is not None and trace_flush_ms > 0:
                time.sleep(trace_flush_ms / 1000.0)
            end_offset = trace_file.stat().st_size if (trace_file and trace_file.exists()) else 0
            stats_after = _extract_constrained_stats(
                fetch_optional_json(f"{base_url}/v1/stats", api_key)
            )

            total_completion_tokens = sum(r["completion_tokens"] for r in batch_results)
            suite_runs.append(
                {
                    "slice": f"{suite_name}_c{level}",
                    "suite": suite_name,
                    "concurrency": level,
                    "cases": len(batch_results),
                    "batch_wall_s": batch_wall_s,
                    "completion_tokens": total_completion_tokens,
                    "delivered_tok_s": (
                        (total_completion_tokens / batch_wall_s) if batch_wall_s > 0 else 0.0
                    ),
                    "json_valid_count": sum(1 for r in batch_results if r["json_valid"] is True),
                    "json_checked_count": sum(1 for r in batch_results if r["json_valid"] is not None),
                    "tool_call_responses": sum(1 for r in batch_results if r["tool_call_count"] > 0),
                    "stats_delta": _diff_stats(stats_before, stats_after),
                    "trace_range": (
                        {"start_offset": start_offset, "end_offset": end_offset}
                        if trace_file is not None
                        else None
                    ),
                }
            )
            results.extend(batch_results)

    thermal_after = fetch_optional_json(f"{base_url}/v1/thermal", api_key)
    total_wall_s = sum(sr["batch_wall_s"] for sr in suite_runs)
    total_tokens = sum(sr["completion_tokens"] for sr in suite_runs)
    return {
        "base_url": base_url,
        "model": resolved_model,
        "suites": suite_names,
        "concurrencies": concurrencies,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "nonce_seed": nonce_seed,
        "total_completion_tokens": total_tokens,
        "total_batch_wall_s": total_wall_s,
        "overall_delivered_tok_s": (total_tokens / total_wall_s) if total_wall_s > 0 else 0.0,
        "suite_runs": suite_runs,
        "cases": results,
        "thermal_before": thermal_before,
        "thermal_after": thermal_after,
    }


def _first_divergence(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def compare_lossless_reports(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    context: int = 40,
    constrained_only: bool = False,
) -> dict[str, Any]:
    """Compare two run reports (`spec OFF` reference vs `spec ON` candidate) for exact parity."""

    def index_cases(rep: dict[str, Any]) -> dict[tuple[str, int, str], dict[str, Any]]:
        out: dict[tuple[str, int, str], dict[str, Any]] = {}
        for c in rep.get("cases", []):
            if constrained_only and not c.get("constrained", False):
                continue
            key = (str(c["suite"]), int(c["concurrency"]), str(c["case_id"]))
            out[key] = c
        return out

    ref_map = index_cases(reference)
    cand_map = index_cases(candidate)
    all_keys = sorted(set(ref_map) | set(cand_map))

    exact_matches = 0
    mismatches = 0
    missing = 0
    failures: list[dict[str, Any]] = []

    ref_tokens = 0
    ref_wall = 0.0
    cand_tokens = 0
    cand_wall = 0.0

    for suite, conc, cid in all_keys:
        key = (suite, conc, cid)
        if key not in ref_map or key not in cand_map:
            missing += 1
            side = "reference" if key not in ref_map else "candidate"
            failures.append(
                {
                    "suite": suite,
                    "concurrency": conc,
                    "case_id": cid,
                    "kind": "missing",
                    "detail": f"missing in {side}",
                }
            )
            continue

        r = ref_map[key]
        c = cand_map[key]
        ref_tokens += int(r.get("completion_tokens", 0))
        ref_wall += float(r.get("wall_s", 0.0))
        cand_tokens += int(c.get("completion_tokens", 0))
        cand_wall += float(c.get("wall_s", 0.0))

        diffs: list[str] = []
        if r.get("prompt_sha256") != c.get("prompt_sha256"):
            diffs.append("prompt_sha256 differs (prompts were not identical)")
        if r.get("finish_reason") != c.get("finish_reason"):
            diffs.append(
                f"finish_reason ref={r.get('finish_reason')!r} != cand={c.get('finish_reason')!r}"
            )
        for field in ("content", "reasoning_content"):
            rs = str(r.get(field) or "")
            cs = str(c.get(field) or "")
            if rs != cs:
                idx = _first_divergence(rs, cs)
                lo = max(0, idx - context)
                diffs.append(
                    f"{field} differs at offset {idx} (len ref={len(rs)} cand={len(cs)}): "
                    f"ref={rs[lo:idx + context]!r} vs cand={cs[lo:idx + context]!r}"
                )
        rt = canonicalize_tool_calls(r.get("tool_calls"))
        ct = canonicalize_tool_calls(c.get("tool_calls"))
        if rt != ct:
            diffs.append(f"tool_calls differ: ref={rt!r} vs cand={ct!r}")

        if diffs:
            mismatches += 1
            failures.append(
                {
                    "suite": suite,
                    "concurrency": conc,
                    "case_id": cid,
                    "kind": "mismatch",
                    "detail": "; ".join(diffs),
                }
            )
        else:
            exact_matches += 1

    # Prefer batch wall times from suite_runs when available (accurately captures concurrency > 1).
    def batch_tps(rep: dict[str, Any], fallback_tok: int, fallback_wall: float) -> float:
        runs = [
            sr
            for sr in rep.get("suite_runs", [])
            if not constrained_only or sr.get("suite") != "unconstrained_control"
        ]
        if runs:
            tok = sum(int(sr.get("completion_tokens", 0)) for sr in runs)
            wall = sum(float(sr.get("batch_wall_s", 0.0)) for sr in runs)
            return (tok / wall) if wall > 0 else 0.0
        return (fallback_tok / fallback_wall) if fallback_wall > 0 else 0.0

    ref_tps = batch_tps(reference, ref_tokens, ref_wall)
    cand_tps = batch_tps(candidate, cand_tokens, cand_wall)
    ratio = (cand_tps / ref_tps) if ref_tps > 0 else None

    return {
        "passed": len(all_keys) > 0 and mismatches == 0 and missing == 0,
        "total_cases": len(all_keys),
        "exact_matches": exact_matches,
        "mismatches": mismatches,
        "missing": missing,
        "reference_tps": ref_tps,
        "candidate_tps": cand_tps,
        "speedup_ratio": ratio,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# CLI Entry Points
# ---------------------------------------------------------------------------


def _parse_concurrency_args(values: list[str]) -> list[int]:
    out: list[int] = []
    for item in values:
        for part in item.split(","):
            part = part.strip()
            if not part:
                continue
            val = int(part)
            if val < 1:
                raise argparse.ArgumentTypeError(f"invalid positive concurrency: {val!r}")
            out.append(val)
    if not out:
        raise argparse.ArgumentTypeError("at least one positive concurrency value is required")
    return out


def _write_outputs(report: dict[str, Any], json_out: Path | None, md_out: Path | None) -> None:
    md_text = render_markdown_report(report)
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if md_out is not None:
        md_out.parent.mkdir(parents=True, exist_ok=True)
        md_out.write_text(md_text, encoding="utf-8")
    if json_out is None and md_out is None:
        print(md_text)


def cmd_run(args: argparse.Namespace) -> int:
    api_key = read_api_key(args.api_key)
    nonce_seed: int | None
    if args.no_nonce:
        nonce_seed = None
    elif args.nonce_seed is not None:
        nonce_seed = args.nonce_seed
    elif os.environ.get("CUTEAFD_BENCH_NONCE_SEED"):
        nonce_seed = int(os.environ["CUTEAFD_BENCH_NONCE_SEED"])
    else:
        nonce_seed = DEFAULT_NONCE_SEED

    concurrencies = _parse_concurrency_args(args.concurrency)
    trace_path = Path(args.trace_file) if args.trace_file else None
    run_data = run_benchmark_against_endpoint(
        args.base_url,
        api_key=api_key,
        model=args.model,
        suite_names=args.suites,
        concurrencies=concurrencies,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        nonce_seed=nonce_seed,
        warmup=args.warmup,
        trace_file=trace_path,
        trace_flush_ms=args.trace_flush_ms,
        timeout=args.timeout,
    )

    lossless_report: dict[str, Any] | None = None
    if args.verify_lossless:
        if args.reference_url:
            ref_data = run_benchmark_against_endpoint(
                args.reference_url,
                api_key=read_api_key(args.reference_api_key or args.api_key),
                model=args.reference_model or args.model,
                suite_names=args.suites,
                concurrencies=concurrencies,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                nonce_seed=nonce_seed,
                warmup=args.warmup,
                trace_file=None,
                trace_flush_ms=0,
                timeout=args.timeout,
            )
        elif args.reference_report:
            ref_payload = json.loads(Path(args.reference_report).read_text(encoding="utf-8"))
            ref_data = ref_payload.get("run_metadata") or ref_payload
        else:
            raise SystemExit(
                "--verify-lossless requires either --reference-url or --reference-report"
            )
        lossless_report = compare_lossless_reports(ref_data, run_data)

    slices: dict[str, ParsedTrace] = {}
    if trace_path is not None and trace_path.exists():
        for sr in run_data["suite_runs"]:
            tr = sr.get("trace_range")
            if tr is not None:
                slices[sr["slice"]] = parse_trace_file(
                    trace_path,
                    start_offset=int(tr["start_offset"]),
                    end_offset=int(tr["end_offset"]),
                )

    report = evaluate_phase0_report(
        slices,
        phase2a_threshold=args.phase2a_threshold,
        phase2b_threshold=args.phase2b_threshold,
        mask_overhead_us_per_req=args.mask_overhead_us_per_req,
        round_ms_override=args.round_ms,
        lossless_report=lossless_report,
        run_metadata=run_data,
    )
    _write_outputs(
        report,
        Path(args.json_out) if args.json_out else None,
        Path(args.markdown_out) if args.markdown_out else None,
    )
    if lossless_report is not None and not lossless_report["passed"]:
        return 1
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    slices: dict[str, ParsedTrace] = {}
    if args.suite_trace:
        for spec in args.suite_trace:
            if "=" not in spec:
                raise SystemExit(f"--suite-trace must be NAME=PATH, got {spec!r}")
            name, raw_path = spec.split("=", 1)
            slices[name.strip()] = parse_trace_file(Path(raw_path.strip()))
    elif args.trace_file:
        trace_path = Path(args.trace_file)
        if args.run_report:
            raw_rep = json.loads(Path(args.run_report).read_text(encoding="utf-8"))
            meta = raw_rep.get("run_metadata") or raw_rep
            for sr in meta.get("suite_runs", []):
                tr = sr.get("trace_range")
                if tr is not None:
                    slices[sr["slice"]] = parse_trace_file(
                        trace_path,
                        start_offset=int(tr["start_offset"]),
                        end_offset=int(tr["end_offset"]),
                    )
        if not slices:
            parsed = parse_trace_file(trace_path)
            if args.group_by_grammar_kind:
                by_kind: dict[str, list[ConstrainedMemberRecord]] = collections.defaultdict(list)
                for m in parsed.members:
                    by_kind[m.grammar_kind].append(m)
                for kind, recs in sorted(by_kind.items()):
                    slices[kind] = ParsedTrace(
                        members=recs,
                        timings=parsed.timings,
                        constrained_round_records=parsed.constrained_round_records,
                        ignored_lines=0,
                        families=sorted({r.family for r in recs}),
                    )
            else:
                slices[trace_path.stem] = parsed
    else:
        raise SystemExit("analyze requires --trace-file or --suite-trace NAME=PATH")

    report = evaluate_phase0_report(
        slices,
        phase2a_threshold=args.phase2a_threshold,
        phase2b_threshold=args.phase2b_threshold,
        mask_overhead_us_per_req=args.mask_overhead_us_per_req,
        round_ms_override=args.round_ms,
        concurrency_override=args.concurrency_override,
    )
    _write_outputs(
        report,
        Path(args.json_out) if args.json_out else None,
        Path(args.markdown_out) if args.markdown_out else None,
    )
    return 0


def cmd_compare_lossless(args: argparse.Namespace) -> int:
    ref_raw = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    cand_raw = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    ref_data = ref_raw.get("run_metadata") or ref_raw
    cand_data = cand_raw.get("run_metadata") or cand_raw
    result = compare_lossless_reports(
        ref_data,
        cand_data,
        context=args.context,
        constrained_only=args.constrained_only,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"lossless: {'PASS' if result['passed'] else 'FAIL'} "
        f"({result['exact_matches']}/{result['total_cases']} exact, "
        f"mismatches={result['mismatches']}, missing={result['missing']}) | "
        f"ref={_fmt(result['reference_tps'])} tok/s, cand={_fmt(result['candidate_tps'])} tok/s, "
        f"ratio={_fmt(result['speedup_ratio'], 3)}x"
    )
    for fail in result["failures"]:
        print(
            f"  [{fail['kind'].upper()}] {fail['suite']} c{fail['concurrency']} {fail['case_id']}: "
            f"{fail['detail']}"
        )
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="drive a live CuteAFD endpoint across Phase 0 suites")
    r.add_argument("--base-url", default="http://127.0.0.1:8000")
    r.add_argument("--api-key", default=None)
    r.add_argument("--model", default=None, help="override auto-discovered /v1/models id")
    r.add_argument(
        "--suites",
        nargs="+",
        default=list(DEFAULT_SUITES),
        choices=list(DEFAULT_SUITES),
    )
    r.add_argument(
        "--concurrency",
        nargs="+",
        default=["1"],
        help="concurrency levels (e.g. --concurrency 1 8 or --concurrency 1,8)",
    )
    r.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--nonce-seed", type=int, default=None)
    r.add_argument("--no-nonce", action="store_true")
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--trace-file", default=None, help="live CUTEAFD_SPECULATION_TRACE jsonl path")
    r.add_argument("--trace-flush-ms", type=int, default=50)
    r.add_argument(
        "--verify-lossless",
        action="store_true",
        help="verify exact spec==decode parity against --reference-url or --reference-report",
    )
    r.add_argument("--reference-url", default=None)
    r.add_argument("--reference-api-key", default=None)
    r.add_argument("--reference-model", default=None)
    r.add_argument("--reference-report", default=None)
    r.add_argument("--phase2a-threshold", type=float, default=PHASE2A_FORCED_UNACCEPTED_THRESHOLD)
    r.add_argument("--phase2b-threshold", type=float, default=PHASE2B_NET_CEILING_THRESHOLD)
    r.add_argument(
        "--mask-overhead-us-per-req", type=float, default=DEFAULT_MASK_OVERHEAD_US_PER_REQ
    )
    r.add_argument("--round-ms", type=float, default=None)
    r.add_argument("--json-out", default=None)
    r.add_argument("--markdown-out", default=None)
    r.set_defaults(fn=cmd_run)

    a = sub.add_parser("analyze", help="analyze SPECULATION_TRACE jsonl offline")
    a.add_argument("--trace-file", default=None)
    a.add_argument("--run-report", default=None, help="optional run json with trace_range slices")
    a.add_argument(
        "--suite-trace",
        action="append",
        default=[],
        help="NAME=PATH trace file for one suite (repeatable)",
    )
    a.add_argument(
        "--group-by-grammar-kind",
        action="store_true",
        help="split a single trace file into slices by grammar_kind",
    )
    a.add_argument("--phase2a-threshold", type=float, default=PHASE2A_FORCED_UNACCEPTED_THRESHOLD)
    a.add_argument("--phase2b-threshold", type=float, default=PHASE2B_NET_CEILING_THRESHOLD)
    a.add_argument(
        "--mask-overhead-us-per-req", type=float, default=DEFAULT_MASK_OVERHEAD_US_PER_REQ
    )
    a.add_argument("--round-ms", type=float, default=None)
    a.add_argument("--concurrency-override", type=float, default=None)
    a.add_argument("--json-out", default=None)
    a.add_argument("--markdown-out", default=None)
    a.set_defaults(fn=cmd_analyze)

    c = sub.add_parser(
        "compare-lossless", help="compare saved spec-OFF vs spec-ON run reports for exact parity"
    )
    c.add_argument("reference", help="spec-OFF run JSON report")
    c.add_argument("candidate", help="spec-ON run JSON report")
    c.add_argument("--context", type=int, default=40)
    c.add_argument("--constrained-only", action="store_true")
    c.add_argument("--json-out", default=None)
    c.set_defaults(fn=cmd_compare_lossless)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
