#!/usr/bin/env python3
"""Phase 0 Constrained Speculation Measurement & Go/No-Go Harness (#1289).

Stdlib-only harness for measuring speculative decoding under active xgrammar
constraints across CuteAFD's OpenAI-compatible `/v1/chat/completions` endpoint,
verifying real-grammar bitwise `spec == decode` parity, running clean matched
ABBA decode-speed A/Bs, and analyzing CuteAFD's post-shutdown Phase 1
`SPECULATION_TRACE` JSONL output against the locked Phase 2a / Phase 2b
Go/No-Go stop bars from `rfc-1289-constrained-spec-r2.md`, `claude #4644`,
`codex #4645`, `claude #42660`, and `claude #4719`.

Workflow separation (enforced fail-closed):
  1. `run`              Execute HTTP workload against a live server and save
                        per-request `request_id` (from `usage.speculation`),
                        responses, `token_ids` (when returned), schema
                        validation results, `/v1/stats` deltas, `/v1/thermal`
                        power limits, and streaming TTFT/decode timings.
                        NEVER reads a live `SPECULATION_TRACE` file (the
                        engine writes through a 256 KiB `BufWriter` flushed
                        only on server shutdown in `speculation_trace.rs`).
  2. `analyze`          Run AFTER server shutdown has flushed
                        `SPECULATION_TRACE`. Joins `constrained_round` and
                        timing records strictly by `request_id` (via direct
                        `request_id` or `draft_round` engine-id bridge), never
                        by file offsets. Emits distinct `NO_DATA` + exit code 1
                        when data is missing, malformed, or under-sampled.
  3. `compare-lossless` Compare spec-OFF vs spec-ON run reports together with
                        the post-shutdown candidate `SPECULATION_TRACE` to
                        prove all four lossless invariants: expected grammar
                        kind active, drafts accepted on ON / zero on OFF,
                        JSON + schema validity, and exact text/tool/token-id
                        parity.
  4. `speed-ab`         Run or evaluate clean matched speed A/Bs with tracing
                        OFF, constrained suites ONLY, balanced ABBA order
                        (`on-off-off-on`), decode-only tok/s (post-TTFT), and
                        strict GPU power-limit parity checks (fails closed as
                        `CONFOUNDED` on mismatches such as 425 W vs 600 W).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

# Locked thresholds from `rfc-1289-constrained-spec-r2.md` §3.2.
PHASE2A_FORCED_UNACCEPTED_THRESHOLD = 0.05  # >= 5.0% of whole-request emitted tokens
PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD = 0.05  # >= +5.0% net whole-request gain after mask overhead
DEFAULT_MASK_OVERHEAD_US_PER_REQ = 50.0  # ~50 us at C1, up to ~0.8 ms at C16 (RFC §3.2)
DEFAULT_NONCE_SEED = 20261225
DEFAULT_SEED = 12345
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MIN_ROUNDS_PER_SUITE = 10
DEFAULT_POWER_LIMIT_TOLERANCE_W = 5.0

VALID_TRUNCATION_REASONS = ("none", "stop_token", "grammar_violation", "terminated", "shadow_error")
VALID_TRUNCATED_SOURCES = ("none", "neural", "copy")
VALID_GRAMMAR_KINDS = ("none", "json_schema", "tool_call")
VALID_PHASES = ("reasoning", "answer")

REQUIRED_MEMBER_FIELDS = (
    "id",
    "grammar_kind",
    "stop_ids",
    "min_tokens",
    "ignore_eos",
    "remaining_capacity",
    "in_reasoning",
    "phase",
    "raw_draft_len",
    "verified_draft_len",
    "accepted_drafts",
    "truncation_reason",
    "grammar_truncated_at",
    "grammar_truncated_source",
    "all_masks_none",
    "forced_unaccepted_tokens",
)

CONSTRAINED_SUITES = (
    "strict_json_schema",
    "tool_call_required",
    "tool_call_auto",
    "compact_json_extraction",
)

DEFAULT_SUITES = CONSTRAINED_SUITES + ("unconstrained_control",)

ABBA_ORDERS: dict[str, tuple[str, ...]] = {
    "abba": ("on", "off", "off", "on"),
    "baab": ("off", "on", "on", "off"),
}


class TraceDataError(ValueError):
    """Raised when trace data is missing, malformed, incomplete, or inconsistent."""


# ---------------------------------------------------------------------------
# Strict JSON Schema Definition & Instance Validation (stdlib-only)
# ---------------------------------------------------------------------------


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _json_value_equal(a: Any, b: Any) -> bool:
    """Type-aware JSON equality (never equating Python bool `True` with `1`)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_json_value_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(
            _json_value_equal(a[k], b[k]) for k in a
        )
    return a == b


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


def _matches_json_type(value: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return _is_strict_int(value)
    if expected_type == "number":
        return _is_strict_number(value)
    if expected_type == "null":
        return value is None
    raise ValueError(f"unsupported JSON Schema type {expected_type!r}")


def _resolve_local_ref(root_schema: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise ValueError(f"unsupported non-local $ref {ref!r}")
    node: Any = root_schema
    for part in ref[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"unresolvable $ref {ref!r}")
        node = node[part]
    if not isinstance(node, dict):
        raise ValueError(f"$ref {ref!r} did not resolve to schema object")
    return node


def validate_json_against_schema(
    value: Any,
    schema: dict[str, Any],
    path: str = "$",
    *,
    root_schema: dict[str, Any] | None = None,
    depth: int = 0,
) -> None:
    """Validate a decoded JSON value against a JSON Schema (strict subset + standard keywords)."""
    if depth > 64:
        raise ValueError(f"{path}: exceeded max validation depth")
    if root_schema is None:
        root_schema = schema

    if "$ref" in schema:
        target = _resolve_local_ref(root_schema, str(schema["$ref"]))
        validate_json_against_schema(
            value, target, path, root_schema=root_schema, depth=depth + 1
        )
        return

    if "const" in schema:
        if not _json_value_equal(value, schema["const"]):
            raise ValueError(f"{path}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not any(
            _json_value_equal(value, item) for item in enum_vals
        ):
            raise ValueError(f"{path}: value {value!r} not in enum {enum_vals!r}")

    if "type" in schema:
        expected = schema["type"]
        allowed_types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_json_type(value, t) for t in allowed_types):
            raise ValueError(
                f"{path}: expected type {expected!r}, got {type(value).__name__} ({value!r})"
            )

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            validate_json_against_schema(
                value, sub, f"{path}.allOf[{idx}]", root_schema=root_schema, depth=depth + 1
            )
    if "anyOf" in schema:
        errors: list[str] = []
        matched = False
        for sub in schema["anyOf"]:
            try:
                validate_json_against_schema(
                    value, sub, path, root_schema=root_schema, depth=depth + 1
                )
                matched = True
                break
            except ValueError as exc:
                errors.append(str(exc))
        if not matched:
            raise ValueError(f"{path}: matched none of anyOf ({'; '.join(errors[:3])})")
    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            try:
                validate_json_against_schema(
                    value, sub, path, root_schema=root_schema, depth=depth + 1
                )
                matches += 1
            except ValueError:
                pass
        if matches != 1:
            raise ValueError(f"{path}: expected exactly 1 oneOf match, got {matches}")

    if isinstance(value, dict):
        props = schema.get("properties")
        req = schema.get("required")
        if isinstance(req, list):
            for key in req:
                if key not in value:
                    raise ValueError(f"{path}: missing required key {key!r}")
        if isinstance(props, dict):
            if schema.get("additionalProperties") is False:
                extra = sorted(set(value.keys()) - set(props.keys()))
                if extra:
                    raise ValueError(f"{path}: unexpected additionalProperties {extra!r}")
            for key, sub_schema in props.items():
                if key in value:
                    validate_json_against_schema(
                        value[key],
                        sub_schema,
                        f"{path}.{key}",
                        root_schema=root_schema,
                        depth=depth + 1,
                    )
        elif isinstance(schema.get("additionalProperties"), dict):
            for key, sub_val in value.items():
                validate_json_against_schema(
                    sub_val,
                    schema["additionalProperties"],
                    f"{path}.{key}",
                    root_schema=root_schema,
                    depth=depth + 1,
                )

    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        item_schema = schema["items"]
        for idx, item in enumerate(value):
            validate_json_against_schema(
                item, item_schema, f"{path}[{idx}]", root_schema=root_schema, depth=depth + 1
            )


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

_STRICT_TOOLS_BY_NAME: dict[str, dict[str, Any]] = {
    tool["function"]["name"]: tool["function"]["parameters"] for tool in _STRICT_TOOLS
}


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
    """Construct and strict-schema-validate the canonical Phase 0 workload suites."""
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

    suites = {
        "strict_json_schema": strict_json_cases,
        "tool_call_required": tool_required_cases,
        "tool_call_auto": tool_auto_cases,
        "compact_json_extraction": compact_extraction_cases,
        "unconstrained_control": unconstrained_control_cases,
    }
    # Always validate built-in schemas in production paths too (BLOCKER 2 / NIT).
    for suite_name, cases in suites.items():
        for case in cases:
            if case.response_format is not None:
                validate_strict_json_schema(
                    case.response_format["json_schema"]["schema"],
                    f"{suite_name}.{case.case_id}",
                )
            if case.tools is not None:
                for tool in case.tools:
                    fn = tool["function"]
                    validate_strict_json_schema(
                        fn["parameters"],
                        f"{suite_name}.{fn['name']}",
                    )
    return suites


def lookup_case_definition(suite: str, base_case_id: str) -> PromptCase | None:
    suites = build_suites()
    for case in suites.get(suite, ()):
        if case.case_id == base_case_id:
            return case
    return None


def validate_case_output(
    case: PromptCase,
    content: str,
    tool_calls: list[dict[str, Any]],
) -> tuple[bool | None, bool, str | None]:
    """Validate response content/tool_calls against the case's exact strict schema.

    Returns `(json_valid, schema_valid, error_message)`.
    """
    if case.response_format is not None:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            return False, False, f"invalid JSON response: {exc}"
        schema = case.response_format["json_schema"]["schema"]
        try:
            validate_json_against_schema(parsed, schema, "$")
        except ValueError as exc:
            return True, False, f"JSON schema violation: {exc}"
        return True, True, None

    if case.tools is not None:
        tools_by_name = {
            t["function"]["name"]: t["function"]["parameters"] for t in case.tools
        }
        if case.tool_choice == "required" and not tool_calls:
            return False, False, "tool_choice='required' but response contained 0 tool_calls"
        if tool_calls:
            for idx, call in enumerate(tool_calls):
                name = str(call.get("name") or "")
                if name not in tools_by_name:
                    return False, False, f"tool_calls[{idx}] unknown tool name {name!r}"
                raw_args = call.get("arguments")
                if isinstance(raw_args, dict):
                    parsed_args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError as exc:
                        return False, False, f"tool_calls[{idx}]({name}) invalid JSON arguments: {exc}"
                else:
                    return False, False, f"tool_calls[{idx}]({name}) non-string arguments: {type(raw_args).__name__}"
                try:
                    validate_json_against_schema(
                        parsed_args, tools_by_name[name], f"tool_calls[{idx}].arguments"
                    )
                except ValueError as exc:
                    return True, False, f"tool_calls[{idx}]({name}) schema violation: {exc}"
            return True, True, None
        # tool_choice == "auto" without a tool call: require non-empty content.
        if not content.strip():
            return None, False, "tool_choice='auto' returned neither tool_calls nor non-empty content"
        return None, True, None

    return None, True, None


def expand_cases_for_concurrency(
    cases: list[PromptCase],
    concurrency: int,
    *,
    min_waves: int = 2,
) -> list[tuple[PromptCase, int, str]]:
    """Expand a suite so concurrency C ALWAYS holds >= C requests in flight (`IMPORTANT 5`).

    Returns tuples of `(PromptCase, replica_index, instance_case_id)`.
    """
    if not cases:
        return []
    if concurrency <= 1:
        return [(c, 0, c.case_id) for c in cases]
    target = max(len(cases), max(1, min_waves) * concurrency)
    expanded: list[tuple[PromptCase, int, str]] = []
    per_case_counts: dict[str, int] = collections.defaultdict(int)
    for idx in range(target):
        base = cases[idx % len(cases)]
        rep = per_case_counts[base.case_id]
        per_case_counts[base.case_id] += 1
        instance_id = base.case_id if rep == 0 else f"{base.case_id}__r{rep}"
        expanded.append((base, rep, instance_id))
    return expanded


# ---------------------------------------------------------------------------
# Trace Data Structures & Strict Fail-Closed Parser
# (matches rust/crates/cuteafd-daemon-shared/src/shared/constraints.rs
#  and rust/crates/cuteafd-daemon-shared/src/shared/draft/history.rs)
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ConstrainedMemberRecord:
    family: str
    lane: int
    engine_request_id: int
    http_request_id: str | None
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

    @property
    def request_id(self) -> int:
        """Engine ticket id (kept for compatibility with internal comparators)."""
        return self.engine_request_id


@dataclasses.dataclass(frozen=True)
class RoundTimingSample:
    round_ms: float
    draft_ms: float | None
    verify_ms: float | None
    seqs: int | None
    rows: int | None
    engine_request_ids: tuple[int, ...] = ()
    http_request_ids: tuple[str, ...] = ()


@dataclasses.dataclass
class ParsedTrace:
    members: list[ConstrainedMemberRecord]
    timings: list[RoundTimingSample]
    constrained_round_records: int
    draft_round_records: int
    ignored_lines: int
    families: list[str]
    engine_to_http_id: dict[int, str]
    draft_accepted_by_http_id: dict[str, int]
    draft_proposed_by_http_id: dict[str, int]
    draft_rounds_by_http_id: dict[str, int]


def _require_enum(obj: dict[str, Any], field: str, valid: tuple[str, ...], ctx: str) -> str:
    if field not in obj:
        raise TraceDataError(f"{ctx}: missing required field {field!r}")
    raw = obj[field]
    if not isinstance(raw, str) or not raw.strip():
        raise TraceDataError(f"{ctx}: field {field!r} must be a non-empty string, got {raw!r}")
    norm = raw.strip().lower()
    if norm not in valid:
        raise TraceDataError(f"{ctx}: invalid {field!r}={raw!r} (expected one of {valid})")
    return norm


def _require_nonneg_int(obj: dict[str, Any], field: str, ctx: str) -> int:
    if field not in obj:
        raise TraceDataError(f"{ctx}: missing required field {field!r}")
    raw = obj[field]
    if not _is_strict_int(raw) or raw < 0:
        raise TraceDataError(f"{ctx}: field {field!r} must be a non-negative integer, got {raw!r}")
    return int(raw)


def _require_bool(obj: dict[str, Any], field: str, ctx: str) -> bool:
    if field not in obj:
        raise TraceDataError(f"{ctx}: missing required field {field!r}")
    raw = obj[field]
    if not isinstance(raw, bool):
        raise TraceDataError(f"{ctx}: field {field!r} must be a boolean, got {raw!r}")
    return raw


def _parse_json_object_from_line(line: str, line_no: int) -> dict[str, Any]:
    s = line.strip()
    if not s.startswith("{"):
        brace = s.find("{")
        if brace < 0:
            raise TraceDataError(f"line {line_no}: non-JSON trace line: {s[:80]!r}")
        s = s[brace:]
    try:
        obj = json.loads(s)
    except json.JSONDecodeError as exc:
        raise TraceDataError(f"line {line_no}: malformed JSON trace line: {exc}") from exc
    if not isinstance(obj, dict):
        raise TraceDataError(f"line {line_no}: trace record must be a JSON object")
    return obj


def parse_trace_lines(lines: list[str] | Any) -> ParsedTrace:
    """Strictly parse post-shutdown CuteAFD `SPECULATION_TRACE` JSONL lines.

    Fails closed (`TraceDataError`) on malformed JSON lines, missing required
    fields in `constrained_round`, invalid enum values, or colliding
    `engine_id -> http_request_id` mappings across `draft_round` records.
    """
    raw_constrained_members: list[tuple[dict[str, Any], str, int, int, int]] = []
    raw_timings: list[dict[str, Any]] = []
    constrained_round_records = 0
    draft_round_records = 0
    families_seen: set[str] = set()
    engine_to_http_id: dict[int, str] = {}
    draft_accepted_by_http_id: dict[str, int] = collections.defaultdict(int)
    draft_proposed_by_http_id: dict[str, int] = collections.defaultdict(int)
    draft_rounds_by_http_id: dict[str, int] = collections.defaultdict(int)

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line or not raw_line.strip():
            continue
        obj = _parse_json_object_from_line(raw_line, line_no)
        rec_type = obj.get("type")

        if rec_type == "constrained_round":
            reqs = obj.get("requests")
            if not isinstance(reqs, list):
                raise TraceDataError(
                    f"line {line_no}: constrained_round missing list 'requests'"
                )
            family_raw = obj.get("family")
            if not isinstance(family_raw, str) or not family_raw.strip():
                raise TraceDataError(
                    f"line {line_no}: constrained_round missing non-empty string 'family'"
                )
            lane = _require_nonneg_int(obj, "lane", f"line {line_no} constrained_round")
            constrained_round_records += 1
            family = family_raw.strip()
            families_seen.add(family)

            batch_total_seqs = len(reqs)
            parsed_batch_kinds: list[str] = []
            for idx, req in enumerate(reqs):
                ctx = f"line {line_no} constrained_round.requests[{idx}]"
                if not isinstance(req, dict):
                    raise TraceDataError(f"{ctx}: entry must be a JSON object")
                gkind = _require_enum(req, "grammar_kind", VALID_GRAMMAR_KINDS, ctx)
                parsed_batch_kinds.append(gkind)
            batch_constrained_seqs = sum(1 for k in parsed_batch_kinds if k != "none")

            for idx, req in enumerate(reqs):
                ctx = f"line {line_no} constrained_round.requests[{idx}]"
                for required_key in REQUIRED_MEMBER_FIELDS:
                    if required_key not in req:
                        raise TraceDataError(f"{ctx}: missing required field {required_key!r}")
                engine_id = _require_nonneg_int(req, "id", ctx)
                gkind = _require_enum(req, "grammar_kind", VALID_GRAMMAR_KINDS, ctx)
                stop_ids_raw = req["stop_ids"]
                if not isinstance(stop_ids_raw, list) or not all(
                    _is_strict_int(t) and t >= 0 for t in stop_ids_raw
                ):
                    raise TraceDataError(f"{ctx}: 'stop_ids' must be a list of non-negative ints")
                min_tokens = _require_nonneg_int(req, "min_tokens", ctx)
                ignore_eos = _require_bool(req, "ignore_eos", ctx)
                remaining_capacity = _require_nonneg_int(req, "remaining_capacity", ctx)
                in_reasoning = _require_bool(req, "in_reasoning", ctx)
                phase = _require_enum(req, "phase", VALID_PHASES, ctx)
                raw_draft_len = _require_nonneg_int(req, "raw_draft_len", ctx)
                verified_draft_len = _require_nonneg_int(req, "verified_draft_len", ctx)
                accepted_drafts = _require_nonneg_int(req, "accepted_drafts", ctx)
                truncation_reason = _require_enum(
                    req, "truncation_reason", VALID_TRUNCATION_REASONS, ctx
                )
                trunc_at_raw = req["grammar_truncated_at"]
                if trunc_at_raw is None:
                    trunc_at = None
                elif _is_strict_int(trunc_at_raw) and trunc_at_raw >= 0:
                    trunc_at = int(trunc_at_raw)
                else:
                    raise TraceDataError(
                        f"{ctx}: 'grammar_truncated_at' must be null or non-negative int, got {trunc_at_raw!r}"
                    )
                trunc_source = _require_enum(
                    req, "grammar_truncated_source", VALID_TRUNCATED_SOURCES, ctx
                )
                all_masks_none = _require_bool(req, "all_masks_none", ctx)
                forced_unaccepted_tokens = _require_nonneg_int(
                    req, "forced_unaccepted_tokens", ctx
                )

                direct_rid_raw = req.get("request_id")
                direct_rid: str | None = None
                if direct_rid_raw is not None:
                    if not isinstance(direct_rid_raw, str) or not direct_rid_raw.strip():
                        raise TraceDataError(
                            f"{ctx}: optional 'request_id' must be non-empty string when present"
                        )
                    direct_rid = direct_rid_raw.strip()
                    prev = engine_to_http_id.get(engine_id)
                    if prev is not None and prev != direct_rid:
                        raise TraceDataError(
                            f"{ctx}: engine id {engine_id} mapped to conflicting request_ids "
                            f"{prev!r} vs {direct_rid!r}"
                        )
                    engine_to_http_id[engine_id] = direct_rid

                raw_constrained_members.append(
                    (
                        {
                            "engine_request_id": engine_id,
                            "direct_http_request_id": direct_rid,
                            "grammar_kind": gkind,
                            "stop_ids": tuple(int(t) for t in stop_ids_raw),
                            "min_tokens": min_tokens,
                            "ignore_eos": ignore_eos,
                            "remaining_capacity": remaining_capacity,
                            "in_reasoning": in_reasoning,
                            "phase": phase,
                            "raw_draft_len": raw_draft_len,
                            "verified_draft_len": verified_draft_len,
                            "accepted_drafts": accepted_drafts,
                            "truncation_reason": truncation_reason,
                            "grammar_truncated_at": trunc_at,
                            "grammar_truncated_source": trunc_source,
                            "all_masks_none": all_masks_none,
                            "forced_unaccepted_tokens": forced_unaccepted_tokens,
                        },
                        family,
                        lane,
                        batch_constrained_seqs,
                        batch_total_seqs,
                    )
                )

        elif rec_type == "draft_round":
            draft_round_records += 1
            reqs = obj.get("requests")
            eids: list[int] = []
            hids: list[str] = []
            if isinstance(reqs, list):
                for idx, r in enumerate(reqs):
                    if not isinstance(r, dict):
                        continue
                    eid = r.get("id")
                    rid = r.get("request_id")
                    if _is_strict_int(eid) and eid >= 0:
                        eids.append(int(eid))
                    if isinstance(rid, str) and rid.strip():
                        rid_s = rid.strip()
                        hids.append(rid_s)
                        if _is_strict_int(eid) and eid >= 0:
                            prev = engine_to_http_id.get(int(eid))
                            if prev is not None and prev != rid_s:
                                raise TraceDataError(
                                    f"line {line_no} draft_round.requests[{idx}]: engine id "
                                    f"{eid} mapped to conflicting request_ids {prev!r} vs {rid_s!r}"
                                )
                            engine_to_http_id[int(eid)] = rid_s
                        draft_rounds_by_http_id[rid_s] += 1
                        acc = r.get("accepted_drafts")
                        if _is_strict_int(acc) and acc >= 0:
                            draft_accepted_by_http_id[rid_s] += int(acc)
                        prop = r.get("proposed")
                        if _is_strict_int(prop) and prop >= 0:
                            draft_proposed_by_http_id[rid_s] += int(prop)
            round_us = obj.get("round_us")
            if _is_strict_number(round_us) and round_us > 0:
                draft_us = obj.get("draft_us")
                verify_us = obj.get("verify_us")
                raw_timings.append(
                    {
                        "round_ms": float(round_us) / 1000.0,
                        "draft_ms": float(draft_us) / 1000.0 if _is_strict_number(draft_us) else None,
                        "verify_ms": float(verify_us) / 1000.0 if _is_strict_number(verify_us) else None,
                        "seqs": len(reqs) if isinstance(reqs, list) else None,
                        "rows": None,
                        "engine_request_ids": tuple(eids),
                        "http_request_ids": tuple(hids),
                    }
                )

        elif _is_strict_number(obj.get("cycle_ms")) and float(obj["cycle_ms"]) > 0:
            verify_ms = obj.get("verify_ms")
            draft_ms = obj.get("draft_ms")
            seqs = obj.get("seqs")
            rows = obj.get("rows")
            ids_raw = obj.get("ids") or obj.get("request_ids") or []
            eids = [int(i) for i in ids_raw if _is_strict_int(i) and i >= 0]
            hids = [str(i).strip() for i in ids_raw if isinstance(i, str) and i.strip()]
            raw_timings.append(
                {
                    "round_ms": float(obj["cycle_ms"]),
                    "draft_ms": float(draft_ms) if _is_strict_number(draft_ms) else None,
                    "verify_ms": float(verify_ms) if _is_strict_number(verify_ms) else None,
                    "seqs": int(seqs) if _is_strict_int(seqs) else None,
                    "rows": int(rows) if _is_strict_int(rows) else None,
                    "engine_request_ids": tuple(eids),
                    "http_request_ids": tuple(hids),
                }
            )

    # Resolve all engine_request_id -> http_request_id links across the complete post-shutdown trace.
    members: list[ConstrainedMemberRecord] = []
    for item, family, lane, batch_constrained_seqs, batch_total_seqs in raw_constrained_members:
        eid = item["engine_request_id"]
        resolved_hid = item["direct_http_request_id"] or engine_to_http_id.get(eid)
        members.append(
            ConstrainedMemberRecord(
                family=family,
                lane=lane,
                engine_request_id=eid,
                http_request_id=resolved_hid,
                grammar_kind=item["grammar_kind"],
                stop_ids=item["stop_ids"],
                min_tokens=item["min_tokens"],
                ignore_eos=item["ignore_eos"],
                remaining_capacity=item["remaining_capacity"],
                in_reasoning=item["in_reasoning"],
                phase=item["phase"],
                raw_draft_len=item["raw_draft_len"],
                verified_draft_len=item["verified_draft_len"],
                accepted_drafts=item["accepted_drafts"],
                truncation_reason=item["truncation_reason"],
                grammar_truncated_at=item["grammar_truncated_at"],
                grammar_truncated_source=item["grammar_truncated_source"],
                all_masks_none=item["all_masks_none"],
                forced_unaccepted_tokens=item["forced_unaccepted_tokens"],
                batch_constrained_seqs=batch_constrained_seqs,
                batch_total_seqs=batch_total_seqs,
            )
        )

    timings: list[RoundTimingSample] = []
    for t in raw_timings:
        hids_set = list(dict.fromkeys(t["http_request_ids"]))
        for eid in t["engine_request_ids"]:
            mapped = engine_to_http_id.get(eid)
            if mapped and mapped not in hids_set:
                hids_set.append(mapped)
        timings.append(
            RoundTimingSample(
                round_ms=t["round_ms"],
                draft_ms=t["draft_ms"],
                verify_ms=t["verify_ms"],
                seqs=t["seqs"],
                rows=t["rows"],
                engine_request_ids=t["engine_request_ids"],
                http_request_ids=tuple(hids_set),
            )
        )

    return ParsedTrace(
        members=members,
        timings=timings,
        constrained_round_records=constrained_round_records,
        draft_round_records=draft_round_records,
        ignored_lines=0,
        families=sorted(families_seen),
        engine_to_http_id=engine_to_http_id,
        draft_accepted_by_http_id=dict(draft_accepted_by_http_id),
        draft_proposed_by_http_id=dict(draft_proposed_by_http_id),
        draft_rounds_by_http_id=dict(draft_rounds_by_http_id),
    )


def parse_trace_file(path: Path) -> ParsedTrace:
    """Read and strictly parse a complete post-shutdown `SPECULATION_TRACE` JSONL file."""
    if not path.exists():
        raise TraceDataError(f"trace file does not exist: {path}")
    if not path.is_file():
        raise TraceDataError(f"trace path is not a regular file: {path}")
    raw = path.read_bytes()
    if not raw.strip():
        raise TraceDataError(
            f"trace file is empty ({path}); ensure the CuteAFD server has shut down cleanly "
            "to flush its 256 KiB SPECULATION_TRACE BufWriter"
        )
    text = raw.decode("utf-8", errors="strict")
    return parse_trace_lines(text.splitlines())


def slice_trace_by_run_report(
    parsed: ParsedTrace,
    run_meta: dict[str, Any],
) -> tuple[dict[str, ParsedTrace], dict[str, bool], list[str]]:
    """Assign post-shutdown trace rounds strictly by `request_id` (NEVER file offsets).

    Returns `(slices_by_name, slice_is_constrained, no_data_reasons)`.
    """
    reasons: list[str] = []
    cases = run_meta.get("cases") or []
    suite_runs = run_meta.get("suite_runs") or []
    warmup_ids = {
        str(rid) for rid in (run_meta.get("warmup_request_ids") or []) if isinstance(rid, str) and rid
    }

    if not cases:
        reasons.append("run_report contains zero timed cases")
        return {}, {}, reasons

    # Fail closed if any constrained request in the run hit finish_reason == "length" (IMPORTANT 6).
    for c in cases:
        if c.get("constrained") and c.get("finish_reason") == "length":
            reasons.append(
                f"constrained case {c.get('suite')}_c{c.get('concurrency')}/{c.get('case_id')} "
                "terminated with finish_reason='length' (raise --max-tokens or pass --disable-thinking)"
            )

    rid_to_slice: dict[str, str] = {}
    rid_to_case: dict[str, dict[str, Any]] = {}
    slice_is_constrained: dict[str, bool] = {}
    ordered_slices: list[str] = []

    for sr in suite_runs:
        sname = str(sr["slice"])
        ordered_slices.append(sname)
        slice_is_constrained[sname] = str(sr.get("suite")) != "unconstrained_control"

    for c in cases:
        sname = f"{c['suite']}_c{int(c['concurrency'])}"
        if sname not in slice_is_constrained:
            ordered_slices.append(sname)
            slice_is_constrained[sname] = bool(c.get("constrained", True))
        rid = c.get("request_id")
        if not isinstance(rid, str) or not rid.strip():
            reasons.append(
                f"case {sname}/{c.get('case_id')} is missing speculation request_id "
                "(was speculation enabled on the traced server?)"
            )
            continue
        rid = rid.strip()
        if rid in rid_to_slice:
            reasons.append(f"duplicate request_id {rid!r} in run_report")
            continue
        rid_to_slice[rid] = sname
        rid_to_case[rid] = c

    members_by_slice: dict[str, list[ConstrainedMemberRecord]] = {s: [] for s in ordered_slices}
    timings_by_slice: dict[str, list[RoundTimingSample]] = {s: [] for s in ordered_slices}
    matched_rids: set[str] = set()
    grammar_kinds_by_rid: dict[str, set[str]] = collections.defaultdict(set)
    unresolved_members = 0

    for m in parsed.members:
        hid = m.http_request_id
        if hid is None:
            unresolved_members += 1
            continue
        if hid in warmup_ids:
            continue
        target_slice = rid_to_slice.get(hid)
        if target_slice is None:
            continue
        members_by_slice[target_slice].append(m)
        matched_rids.add(hid)
        grammar_kinds_by_rid[hid].add(m.grammar_kind)

    if unresolved_members > 0:
        reasons.append(
            f"{unresolved_members} constrained_round member records lacked a resolvable "
            "request_id (missing draft_round id->request_id mapping)"
        )

    unmatched_rids = sorted(set(rid_to_slice.keys()) - matched_rids)
    if unmatched_rids:
        sample = ", ".join(unmatched_rids[:5])
        reasons.append(
            f"{len(unmatched_rids)}/{len(rid_to_slice)} timed request_ids from run_report had "
            f"zero matching constrained_round records in trace (e.g. {sample})"
        )

    # Verify expected_grammar_kind matches observed constrained_round records per request.
    for rid, case in rid_to_case.items():
        if rid not in matched_rids:
            continue
        expected_kind = str(case.get("expected_grammar_kind") or "none")
        seen_kinds = grammar_kinds_by_rid.get(rid, set())
        if expected_kind != "none" and expected_kind not in seen_kinds:
            reasons.append(
                f"request_id {rid} ({case['suite']}/{case['case_id']}) expected grammar_kind="
                f"{expected_kind!r}, but trace recorded {sorted(seen_kinds)!r}"
            )
        if expected_kind == "none" and any(k != "none" for k in seen_kinds):
            reasons.append(
                f"request_id {rid} ({case['suite']}/{case['case_id']}) expected unconstrained "
                f"grammar_kind='none', but trace recorded {sorted(seen_kinds)!r}"
            )

    for sample in parsed.timings:
        touched_slices = {
            rid_to_slice[hid] for hid in sample.http_request_ids if hid in rid_to_slice
        }
        for sname in touched_slices:
            timings_by_slice[sname].append(sample)

    slices: dict[str, ParsedTrace] = {}
    for sname in ordered_slices:
        mems = members_by_slice[sname]
        slices[sname] = ParsedTrace(
            members=mems,
            timings=timings_by_slice[sname],
            constrained_round_records=len(mems),
            draft_round_records=parsed.draft_round_records,
            ignored_lines=0,
            families=sorted({m.family for m in mems}),
            engine_to_http_id=parsed.engine_to_http_id,
            draft_accepted_by_http_id=parsed.draft_accepted_by_http_id,
            draft_proposed_by_http_id=parsed.draft_proposed_by_http_id,
            draft_rounds_by_http_id=parsed.draft_rounds_by_http_id,
        )

    return slices, slice_is_constrained, reasons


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
        "truncation_index_histogram": dict(
            sorted(
                hist.items(),
                key=lambda kv: (kv[0] == "null", int(kv[0]) if kv[0].isdigit() else 999999),
            )
        ),
        "all_masks_none_rounds": all_masks_none_count,
        "all_masks_none_rate": (all_masks_none_count / rounds) if rounds else 0.0,
        "forced_unaccepted_tokens": forced_unaccepted,
        "forced_unaccepted_rate": (forced_unaccepted / emitted) if emitted else 0.0,
        "forced_on_violation_rounds": violation_with_forced,
        "forced_on_violation_rate": (violation_with_forced / len(violations)) if violations else 0.0,
    }


def _request_key(r: ConstrainedMemberRecord) -> str:
    if r.http_request_id:
        return f"http:{r.http_request_id}"
    return f"eng:{r.family}:{r.engine_request_id}"


def _compute_phase_credit(
    phase_name: str,
    phase_recs: list[ConstrainedMemberRecord],
) -> dict[str, Any]:
    """Compute Phase 2b uncut-mean estimate AND true `raw_draft_len` upper bound.

    Rules enforced (`claude #4644` #4, `codex #4645`, `claude #42660` #3, `claude #4719` #7):
      - Credit ONLY rounds with `truncation_reason == "grammar_violation"`,
        `grammar_truncated_at == 0`, AND `grammar_truncated_source == "neural"`.
      - NEVER credit `copy` source or `grammar_truncated_at > 0`.
      - Build comparator ONLY from uncut rounds in this same phase (`truncation_reason == "none"`,
        `grammar_truncated_at is None`, `verified_draft_len > 0`).
      - Bound EVERY credited round by `feasible_draft_upper_bound = max(0, remaining_capacity - 1)`
        AND by `raw_draft_len` (cannot recover more drafts than proposed).
      - Report BOTH:
          1. `capacity_bounded_estimated_credit_tokens` (uncut-mean model estimate), and
          2. `raw_draft_len_upper_bound_credit_tokens` (true `min(raw_draft_len, remaining_capacity - 1)` upper bound).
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
    per_req_uncut: dict[str, list[int]] = collections.defaultdict(list)
    for r in uncut:
        per_req_uncut[_request_key(r)].append(r.accepted_drafts)
    req_comparator = {
        rk: (sum(vals) / len(vals)) for rk, vals in per_req_uncut.items()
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
    raw_draft_len_ub_capacity_clamped_rounds = 0
    unbounded_estimated_credit_tokens = 0.0
    capacity_bounded_estimated_credit_tokens = 0.0
    raw_draft_len_upper_bound_credit_tokens = 0.0

    for r in eligible:
        rk = _request_key(r)
        if rk in req_comparator:
            comp_mean = req_comparator[rk]
            used_request_comparator += 1
        elif workload_comparator is not None:
            comp_mean = workload_comparator
            used_workload_comparator += 1
        else:
            comp_mean = float(r.raw_draft_len)
            used_missing_comparator_fallback += 1

        # `remaining_capacity` is an upper bound on remaining emitted tokens (includes bonus
        # token -> max feasible accepted drafts <= max(0, remaining_capacity - 1)).
        feasible_draft_upper_bound = float(max(0, r.remaining_capacity - 1))
        raw_draft_cap = float(r.raw_draft_len)

        # 1. Uncut-mean model estimate (bounded by both proposed raw_draft_len and remaining capacity).
        raw_est_credit = max(0.0, min(comp_mean, raw_draft_cap) - float(r.accepted_drafts))
        bounded_est_opt = max(
            float(r.accepted_drafts), min(comp_mean, raw_draft_cap, feasible_draft_upper_bound)
        )
        bounded_est_credit = max(0.0, bounded_est_opt - float(r.accepted_drafts))
        if bounded_est_credit + 1e-12 < raw_est_credit:
            capacity_clamped_rounds += 1
        unbounded_estimated_credit_tokens += raw_est_credit
        capacity_bounded_estimated_credit_tokens += bounded_est_credit

        # 2. True `raw_draft_len` upper bound (bounded by max(0, remaining_capacity - 1)).
        raw_ub_credit = max(0.0, raw_draft_cap - float(r.accepted_drafts))
        bounded_ub_opt = max(
            float(r.accepted_drafts), min(raw_draft_cap, feasible_draft_upper_bound)
        )
        bounded_ub_credit = max(0.0, bounded_ub_opt - float(r.accepted_drafts))
        if bounded_ub_credit + 1e-12 < raw_ub_credit:
            raw_draft_len_ub_capacity_clamped_rounds += 1
        raw_draft_len_upper_bound_credit_tokens += bounded_ub_credit

    if not eligible:
        comparator_status = "no_eligible_misses"
    elif used_missing_comparator_fallback > 0:
        comparator_status = "missing_comparator_raw_draft_len_fallback"
    elif used_workload_comparator > 0 and used_request_comparator == 0:
        comparator_status = "workload_uncut_mean_estimate"
    elif used_workload_comparator > 0:
        comparator_status = "mixed_request_and_workload_uncut_mean_estimate"
    else:
        comparator_status = "request_uncut_mean_estimate"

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
                "Uncut mean acceptance is an uncut-mean model estimate, NOT a mathematical "
                "upper bound; the true upper bound is reported alongside it from "
                "min(raw_draft_len, max(0, remaining_capacity - 1))."
            ),
        },
        "capacity_clamped_rounds": capacity_clamped_rounds,
        "raw_draft_len_ub_capacity_clamped_rounds": raw_draft_len_ub_capacity_clamped_rounds,
        "unbounded_estimated_credit_tokens": unbounded_estimated_credit_tokens,
        "capacity_bounded_estimated_credit_tokens": capacity_bounded_estimated_credit_tokens,
        "raw_draft_len_upper_bound_credit_tokens": raw_draft_len_upper_bound_credit_tokens,
        "phase_only_estimated_token_gain": (
            (capacity_bounded_estimated_credit_tokens / phase_emitted) if phase_emitted else 0.0
        ),
        "phase_only_raw_draft_len_upper_bound_gain": (
            (raw_draft_len_upper_bound_credit_tokens / phase_emitted) if phase_emitted else 0.0
        ),
    }


def analyze_trace_slice(
    name: str,
    parsed: ParsedTrace,
    *,
    phase2a_threshold: float = PHASE2A_FORCED_UNACCEPTED_THRESHOLD,
    phase2b_threshold: float = PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD,
    mask_overhead_us_per_req: float = DEFAULT_MASK_OVERHEAD_US_PER_REQ,
    round_ms_override: float | None = None,
    concurrency_override: float | None = None,
    min_rounds_per_suite: int = DEFAULT_MIN_ROUNDS_PER_SUITE,
    expect_constrained: bool | None = None,
) -> dict[str, Any]:
    """Compute Phase 0 metrics and Phase 2a / Phase 2b verdicts (including `NO_DATA`) for one slice."""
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
    # over the whole-request emitted-token denominator.
    gross_estimated_gain = (
        (answer_credit["capacity_bounded_estimated_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    unbounded_estimated_gain = (
        (answer_credit["unbounded_estimated_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    gross_raw_draft_len_ub = (
        (answer_credit["raw_draft_len_upper_bound_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    reasoning_only_estimated_gain = (
        (reasoning_credit["capacity_bounded_estimated_credit_tokens"] / whole_req_emitted)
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
        net_estimated_gain = (1.0 + gross_estimated_gain) / (1.0 + overhead_ratio) - 1.0
        net_raw_draft_len_ub = (1.0 + gross_raw_draft_len_ub) / (1.0 + overhead_ratio) - 1.0
    else:
        overhead_applied = False
        overhead_ratio = None
        net_estimated_gain = gross_estimated_gain
        net_raw_draft_len_ub = gross_raw_draft_len_ub

    if min_rounds_per_suite < 1:
        raise ValueError(f"min_rounds_per_suite must be >= 1, got {min_rounds_per_suite}")
    slice_no_data_reasons: list[str] = []
    is_constrained_slice = (
        expect_constrained
        if expect_constrained is not None
        else (constrained_summary["rounds"] > 0 or unconstrained_summary["rounds"] == 0)
    )
    if all_summary["rounds"] < min_rounds_per_suite:
        slice_no_data_reasons.append(
            f"slice {name!r} has only {all_summary['rounds']} rounds (< min_rounds_per_suite={min_rounds_per_suite})"
        )
    if is_constrained_slice and constrained_summary["rounds"] < min_rounds_per_suite:
        slice_no_data_reasons.append(
            f"constrained slice {name!r} has only {constrained_summary['rounds']} constrained rounds "
            f"(< min_rounds_per_suite={min_rounds_per_suite})"
        )
    if is_constrained_slice and whole_req_emitted <= 0:
        slice_no_data_reasons.append(f"constrained slice {name!r} has 0 emitted tokens")

    phase2a_rate = constrained_summary["forced_unaccepted_rate"]
    if slice_no_data_reasons:
        phase2a_verdict = "NO_DATA"
        phase2b_verdict = "NO_DATA"
    elif not is_constrained_slice:
        phase2a_verdict = "N/A_CONTROL"
        phase2b_verdict = "N/A_CONTROL"
    else:
        phase2a_verdict = "GO" if phase2a_rate >= phase2a_threshold else "NO-GO"
        phase2b_verdict = "GO" if net_estimated_gain >= phase2b_threshold else "NO-GO"

    grammar_kinds = dict(collections.Counter(r.grammar_kind for r in all_recs))

    return {
        "slice": name,
        "is_constrained_slice": is_constrained_slice,
        "min_rounds_per_suite": min_rounds_per_suite,
        "no_data_reasons": slice_no_data_reasons,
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
            "verdict": phase2a_verdict,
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
            "verdict": phase2b_verdict,
            "threshold": phase2b_threshold,
            "credit_rule": (
                "Credit ONLY answer-phase (post-reasoning) grammar_violation rounds with "
                "grammar_truncated_at == 0 and grammar_truncated_source == 'neural', "
                "over whole-request emitted tokens. Reports BOTH the uncut-mean model "
                "estimate (`estimated_gain_pct`) and the true `raw_draft_len` upper bound "
                "(`raw_draft_len_upper_bound_pct`), each bounded by max(0, remaining_capacity - 1)."
            ),
            "whole_request_emitted_tokens": whole_req_emitted,
            "gross_estimated_gain": gross_estimated_gain,
            "gross_estimated_gain_pct": 100.0 * gross_estimated_gain,
            "unbounded_estimated_gain": unbounded_estimated_gain,
            "net_estimated_gain": net_estimated_gain,
            "estimated_gain_pct": 100.0 * net_estimated_gain,
            "gross_raw_draft_len_upper_bound": gross_raw_draft_len_ub,
            "gross_raw_draft_len_upper_bound_pct": 100.0 * gross_raw_draft_len_ub,
            "net_raw_draft_len_upper_bound": net_raw_draft_len_ub,
            "raw_draft_len_upper_bound_pct": 100.0 * net_raw_draft_len_ub,
            "overhead_applied": overhead_applied,
            "missing_answer_comparator": (
                answer_credit["comparator"]["eligible_using_missing_fallback"] > 0
            ),
            "answer_phase": answer_credit,
            "reasoning_phase": reasoning_credit,
            "reasoning_phase_estimated_gain_whole_request_fraction": reasoning_only_estimated_gain,
        },
    }


def build_no_data_report(
    reasons: list[str],
    *,
    phase2a_threshold: float = PHASE2A_FORCED_UNACCEPTED_THRESHOLD,
    phase2b_threshold: float = PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD,
    mask_overhead_us_per_req: float = DEFAULT_MASK_OVERHEAD_US_PER_REQ,
    min_rounds_per_suite: int = DEFAULT_MIN_ROUNDS_PER_SUITE,
    lossless_report: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a structured `NO_DATA` report (NEVER misrepresenting missing data as `NO-GO`)."""
    empty_parsed = ParsedTrace(
        members=[],
        timings=[],
        constrained_round_records=0,
        draft_round_records=0,
        ignored_lines=0,
        families=[],
        engine_to_http_id={},
        draft_accepted_by_http_id={},
        draft_proposed_by_http_id={},
        draft_rounds_by_http_id={},
    )
    aggregate = analyze_trace_slice(
        "aggregate",
        empty_parsed,
        phase2a_threshold=phase2a_threshold,
        phase2b_threshold=phase2b_threshold,
        mask_overhead_us_per_req=mask_overhead_us_per_req,
        min_rounds_per_suite=min_rounds_per_suite,
        expect_constrained=True,
    )
    lossless_status = "NOT_RUN"
    if lossless_report is not None:
        lossless_status = "PASS" if lossless_report.get("passed") else "FAIL"
    return {
        "schema_version": 2,
        "rfc": "rfc-1289-constrained-spec-r2.md",
        "thresholds": {
            "phase2a_forced_unaccepted_rate": phase2a_threshold,
            "phase2b_net_estimated_gain": phase2b_threshold,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
            "min_rounds_per_suite": min_rounds_per_suite,
        },
        "decision": {
            "status": "NO_DATA",
            "no_data_reasons": list(reasons),
            "phase2a": "NO_DATA",
            "phase2a_qualifying_slices": [],
            "phase2a_best_slice": None,
            "phase2a_best_rate": None,
            "phase2b": "NO_DATA",
            "phase2b_qualifying_slices": [],
            "phase2b_best_slice": None,
            "phase2b_best_estimated_gain": None,
            "phase2b_best_estimated_gain_pct": None,
            "phase2b_best_raw_draft_len_upper_bound": None,
            "phase2b_best_raw_draft_len_upper_bound_pct": None,
            "real_grammar_lossless_gate": lossless_status,
            "claude_42660_hardware_check_required": lossless_status != "PASS",
        },
        "aggregate": aggregate,
        "slices": {},
        "lossless": lossless_report,
        "run_metadata": run_metadata,
    }


def evaluate_phase0_report(
    slices: dict[str, ParsedTrace],
    *,
    phase2a_threshold: float = PHASE2A_FORCED_UNACCEPTED_THRESHOLD,
    phase2b_threshold: float = PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD,
    mask_overhead_us_per_req: float = DEFAULT_MASK_OVERHEAD_US_PER_REQ,
    round_ms_override: float | None = None,
    concurrency_override: float | None = None,
    min_rounds_per_suite: int = DEFAULT_MIN_ROUNDS_PER_SUITE,
    slice_is_constrained: dict[str, bool] | None = None,
    extra_no_data_reasons: list[str] | None = None,
    lossless_report: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate all slices plus an aggregate view and render the overall Go/No-Go/NO_DATA decision."""
    no_data_reasons: list[str] = list(extra_no_data_reasons or [])
    if not slices:
        no_data_reasons.append("no trace slices provided")
        return build_no_data_report(
            no_data_reasons,
            phase2a_threshold=phase2a_threshold,
            phase2b_threshold=phase2b_threshold,
            mask_overhead_us_per_req=mask_overhead_us_per_req,
            min_rounds_per_suite=min_rounds_per_suite,
            lossless_report=lossless_report,
            run_metadata=run_metadata,
        )

    per_slice: dict[str, dict[str, Any]] = {}
    all_members: list[ConstrainedMemberRecord] = []
    all_timings: list[RoundTimingSample] = []
    total_records = 0
    total_draft_records = 0
    families_seen: set[str] = set()
    merged_id_map: dict[int, str] = {}
    merged_acc: dict[str, int] = {}
    merged_prop: dict[str, int] = {}
    merged_dr: dict[str, int] = {}

    for name, parsed in slices.items():
        expect_constrained = (
            slice_is_constrained.get(name) if slice_is_constrained is not None else None
        )
        evaluated = analyze_trace_slice(
            name,
            parsed,
            phase2a_threshold=phase2a_threshold,
            phase2b_threshold=phase2b_threshold,
            mask_overhead_us_per_req=mask_overhead_us_per_req,
            round_ms_override=round_ms_override,
            concurrency_override=concurrency_override,
            min_rounds_per_suite=min_rounds_per_suite,
            expect_constrained=expect_constrained,
        )
        per_slice[name] = evaluated
        if evaluated["no_data_reasons"]:
            no_data_reasons.extend(evaluated["no_data_reasons"])
        all_members.extend(parsed.members)
        all_timings.extend(parsed.timings)
        total_records += parsed.constrained_round_records
        total_draft_records += parsed.draft_round_records
        families_seen.update(parsed.families)
        merged_id_map.update(parsed.engine_to_http_id)
        merged_acc.update(parsed.draft_accepted_by_http_id)
        merged_prop.update(parsed.draft_proposed_by_http_id)
        merged_dr.update(parsed.draft_rounds_by_http_id)

    aggregate_parsed = ParsedTrace(
        members=all_members,
        timings=all_timings,
        constrained_round_records=total_records,
        draft_round_records=total_draft_records,
        ignored_lines=0,
        families=sorted(families_seen),
        engine_to_http_id=merged_id_map,
        draft_accepted_by_http_id=merged_acc,
        draft_proposed_by_http_id=merged_prop,
        draft_rounds_by_http_id=merged_dr,
    )
    aggregate = analyze_trace_slice(
        "aggregate",
        aggregate_parsed,
        phase2a_threshold=phase2a_threshold,
        phase2b_threshold=phase2b_threshold,
        mask_overhead_us_per_req=mask_overhead_us_per_req,
        round_ms_override=round_ms_override,
        concurrency_override=concurrency_override,
        min_rounds_per_suite=min_rounds_per_suite,
        expect_constrained=True,
    )

    constrained_slices = [
        s for s in per_slice.values() if s["is_constrained_slice"]
    ]
    if not constrained_slices:
        no_data_reasons.append("no constrained trace slices found (cannot decide Phase 2a/2b)")

    valid_constrained_slices = [
        s for s in constrained_slices if not s["no_data_reasons"] and s["constrained"]["emitted_tokens"] > 0
    ]

    best_2b_slice = None
    best_2b_est = None
    best_2b_ub = None
    for s in valid_constrained_slices:
        val = s["phase2b"]["net_estimated_gain"]
        if best_2b_est is None or val > best_2b_est:
            best_2b_est = val
            best_2b_ub = s["phase2b"]["net_raw_draft_len_upper_bound"]
            best_2b_slice = s["slice"]

    best_2a_slice = None
    best_2a_rate = None
    for s in valid_constrained_slices:
        val = s["phase2a"]["whole_request_forced_unaccepted_rate"]
        if best_2a_rate is None or val > best_2a_rate:
            best_2a_rate = val
            best_2a_slice = s["slice"]

    lossless_status = "NOT_RUN"
    if lossless_report is not None:
        lossless_status = "PASS" if lossless_report.get("passed") else "FAIL"

    if no_data_reasons:
        overall_status = "NO_DATA"
        overall_2a = "NO_DATA"
        overall_2b = "NO_DATA"
        phase2a_go_slices: list[str] = []
        phase2b_go_slices: list[str] = []
    else:
        overall_status = "OK"
        phase2a_go_slices = [
            s["slice"] for s in valid_constrained_slices if s["phase2a"]["verdict"] == "GO"
        ]
        phase2b_go_slices = [
            s["slice"] for s in valid_constrained_slices if s["phase2b"]["verdict"] == "GO"
        ]
        overall_2a = "GO" if phase2a_go_slices else "NO-GO"
        overall_2b = "GO" if phase2b_go_slices else "NO-GO"

    return {
        "schema_version": 2,
        "rfc": "rfc-1289-constrained-spec-r2.md",
        "thresholds": {
            "phase2a_forced_unaccepted_rate": phase2a_threshold,
            "phase2b_net_estimated_gain": phase2b_threshold,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
            "min_rounds_per_suite": min_rounds_per_suite,
        },
        "decision": {
            "status": overall_status,
            "no_data_reasons": no_data_reasons,
            "phase2a": overall_2a,
            "phase2a_qualifying_slices": phase2a_go_slices,
            "phase2a_best_slice": best_2a_slice,
            "phase2a_best_rate": best_2a_rate,
            "phase2b": overall_2b,
            "phase2b_qualifying_slices": phase2b_go_slices,
            "phase2b_best_slice": best_2b_slice,
            "phase2b_best_estimated_gain": best_2b_est,
            "phase2b_best_estimated_gain_pct": (100.0 * best_2b_est) if best_2b_est is not None else None,
            "phase2b_best_raw_draft_len_upper_bound": best_2b_ub,
            "phase2b_best_raw_draft_len_upper_bound_pct": (
                (100.0 * best_2b_ub) if best_2b_ub is not None else None
            ),
            "real_grammar_lossless_gate": lossless_status,
            "claude_42660_hardware_check_required": lossless_status != "PASS",
        },
        "aggregate": aggregate,
        "slices": per_slice,
        "lossless": lossless_report,
        "run_metadata": run_metadata,
    }


# ---------------------------------------------------------------------------
# Markdown Report Renderers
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
    """Render a concise, auditable Markdown Phase 0 Go/No-Go/NO_DATA report."""
    dec = report["decision"]
    thr = report["thresholds"]
    lines: list[str] = []
    lines.append("# Spec `#1289` Phase 0 Constrained Speculation Go/No-Go Report")
    lines.append("")
    lines.append("## Overall Verdict")
    lines.append("")
    lines.append(f"- **Data Status:** **{dec['status']}**")
    if dec.get("no_data_reasons"):
        for reason in dec["no_data_reasons"]:
            lines.append(f"  - `NO_DATA`: {reason}")
    lines.append(
        f"- **Phase 2a (`popcount == 1` forced-token splicing, bar >= {_pct(thr['phase2a_forced_unaccepted_rate'])} whole-request):** "
        f"**{dec['phase2a']}** (best: `{dec['phase2a_best_slice']}` @ {_pct(dec['phase2a_best_rate'])})"
    )
    lines.append(
        f"- **Phase 2b (step-0 GPU mask, bar >= +{_pct(thr['phase2b_net_estimated_gain'])} net whole-request):** "
        f"**{dec['phase2b']}** "
        f"(best: `{dec['phase2b_best_slice']}` | "
        f"Estimated Phase 2b Gain (uncut-mean model) = {_pct(dec['phase2b_best_estimated_gain'])}, "
        f"True `raw_draft_len` Upper Bound = {_pct(dec['phase2b_best_raw_draft_len_upper_bound'])})"
    )
    lines.append(
        f"- **Real-grammar `spec == decode` lossless check (`claude #42660` #4 / `#4719`):** **{dec['real_grammar_lossless_gate']}**"
    )
    if dec["claude_42660_hardware_check_required"]:
        lines.append(
            "  - *Reminder (`claude #42660` #4): Run post-shutdown `compare-lossless` with candidate `SPECULATION_TRACE` plus clean untraced `speed-ab` before locking Phase 0 conclusions.*"
        )
    lines.append("")

    ordered_slices = list(report["slices"].values())
    if ordered_slices:
        ordered_slices.append(report["aggregate"])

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

        lines.append(
            "## Phase 2b Audit: Estimated Phase 2b Gain (uncut-mean model) vs. True `raw_draft_len` Upper Bound"
        )
        lines.append("")
        lines.append(
            "| Slice | Ans Viol | Eligible k=0 Neural | Excl k=0 Copy | Excl k>0 | Comparator (Status / Mean) | Cap-Clamped | Est. Credit Tok | Gross Est. Gain | Net Est. Gain | Raw-Draft UB (Gross / Net) | Mask Ovh | Verdict |"
        )
        lines.append("|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|")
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
            ub_desc = (
                f"{_pct(p2b['gross_raw_draft_len_upper_bound'])} / "
                f"{_pct(p2b['net_raw_draft_len_upper_bound'])}"
            )
            lines.append(
                f"| `{s['slice']}` | {ans['total_grammar_violations']} | {ans['eligible_at0_neural_rounds']} | "
                f"{excl['at0_copy']} | {excl_later} | {comp_desc} | {ans['capacity_clamped_rounds']} | "
                f"{_fmt(ans['capacity_bounded_estimated_credit_tokens'])} | {_pct(p2b['gross_estimated_gain'])} | "
                f"{_pct(p2b['net_estimated_gain'])} | {ub_desc} | {ovh_desc} | **{p2b['verdict']}** |"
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
            f"{ll['mismatches']} mismatches, {ll['missing']} missing, "
            f"token_ids checked on {ll['token_ids_checked_cases']}/{ll['total_cases']} cases)"
        )
        act = ll.get("activity_checks") or {}
        lines.append(
            f"- **Draft & Grammar Activity:** ON accepted_drafts={act.get('on_accepted_drafts')}, "
            f"OFF accepted_drafts={act.get('off_accepted_drafts')} (OFF proposed={act.get('off_proposed_drafts')}), "
            f"schema_valid={act.get('schema_valid_all')}, grammar_kind_verified={act.get('grammar_kind_verified')}"
        )
        if ll.get("failures"):
            lines.append("")
            lines.append("| Suite | C | Case | Kind | Detail |")
            lines.append("|---|---:|---|---|---|")
            for f in ll["failures"][:25]:
                lines.append(
                    f"| `{f['suite']}` | {f['concurrency']} | `{f['case_id']}` | `{f['kind']}` | {f['detail']} |"
                )
        lines.append("")

    lines.append("## Methodology Caveats (`claude #4644`, `codex #4645`, `claude #42660`, `claude #4719`)")
    lines.append("")
    lines.append(
        "- **Uncut-mean model estimate vs. true upper bound:** `estimated_gain_pct` (`Estimated Phase 2b Gain (uncut-mean model)`) uses the mean acceptance of uncut post-reasoning rounds as an estimate, NOT a strict upper bound. The true upper bound on recoverable tokens for eligible rounds is reported right beside it as `raw_draft_len_upper_bound_pct` (`min(raw_draft_len, max(0, remaining_capacity - 1))`)."
    )
    lines.append(
        "- `remaining_capacity` is treated strictly as an upper bound (`feasible_draft_upper_bound = max(0, remaining_capacity - 1)`): it includes the bonus token, ignores per-round `DECODE_ROWS` limits, and outside V4.1 is 1 too high when KV context capacity binds."
    )
    lines.append(
        "- Only `grammar_truncated_at == 0` misses from `grammar_truncated_source == 'neural'` in the post-reasoning `answer` phase receive Phase 2b credit; `copy` misses and `index > 0` misses receive zero credit."
    )
    lines.append(
        "- Speed comparisons belong exclusively in `speed-ab` (untraced, constrained-only, ABBA `on-off-off-on`, decode-only tok/s, matched GPU power caps)."
    )
    lines.append("")
    return "\n".join(lines)


def render_speed_ab_markdown(result: dict[str, Any]) -> str:
    """Render a concise Markdown report for `speed-ab`."""
    lines = [
        "# Spec `#1289` Phase 0 Matched Constrained Decode Speed A/B (ABBA)",
        "",
        f"- **Verdict:** **{result['verdict']}** (confounded=`{result['confounded']}`)",
        f"- **Order:** `{' -> '.join(result['order'])}` (traced=`False` on all arms, constrained suites only)",
        f"- **Decode-only tok/s (post-TTFT):** OFF mean={_fmt(result['off_decode_tok_s'])} tok/s, "
        f"ON mean={_fmt(result['on_decode_tok_s'])} tok/s, "
        f"ratio (ON/OFF)={_fmt(result['decode_speedup_ratio'], 3)}x "
        f"(paired geom mean={_fmt(result['paired_decode_speedup_geom_mean'], 3)}x)",
        f"- **Prefill / TTFT median:** OFF={_fmt(result['off_median_ttft_ms'], 1)} ms, "
        f"ON={_fmt(result['on_median_ttft_ms'], 1)} ms",
        "",
    ]
    if result.get("confound_reasons"):
        lines.append("## Confound / Failure Reasons")
        lines.append("")
        for reason in result["confound_reasons"]:
            lines.append(f"- {reason}")
        lines.append("")
    lines.append("## Per-Arm Breakdown")
    lines.append("")
    lines.append("| Pass | Role | Traced | Decode tok/s | Median TTFT (ms) | Accepted Drafts | Power Limit (W) |")
    lines.append("|---:|---|---|---:|---:|---:|---|")
    for arm in result.get("arms", []):
        plims = arm.get("power_limits_w") or {}
        plim_str = ", ".join(
            f"{k}:{_fmt(v['min_w'], 1)}-{_fmt(v['max_w'], 1)}W" for k, v in sorted(plims.items())
        ) or "missing"
        lines.append(
            f"| {arm['pass_index']} | `{arm['role']}` | `{arm['traced']}` | "
            f"{_fmt(arm['decode_tok_s'])} | {_fmt(arm['median_ttft_ms'], 1)} | "
            f"{arm['accepted_drafts']} | {plim_str} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Live HTTP Client, Thermal Power-Limit Extraction & SSE Streaming
# ---------------------------------------------------------------------------


def read_api_key(api_key_file: str | None = None) -> str:
    """Read API key strictly from a file or environment variable (never CLI value args)."""
    if api_key_file:
        path = Path(api_key_file)
        if not path.is_file():
            raise SystemExit(f"API key file does not exist: {path}")
        return path.read_text(encoding="utf-8").strip()
    env_path = os.environ.get("CUTEAFD_API_KEY_FILE")
    if env_path and os.path.exists(env_path):
        return Path(env_path).read_text(encoding="utf-8").strip()
    return os.environ.get("CUTEAFD_API_KEY", "")


def http_json(
    url: str,
    *,
    api_key: str = "",
    payload: dict[str, Any] | None = None,
    timeout: float = 300.0,
) -> tuple[dict[str, Any], dict[str, str]]:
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
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        body = json.loads(resp.read().decode("utf-8"))
        return body, resp_headers


def fetch_optional_json(url: str, api_key: str = "", timeout: float = 15.0) -> dict[str, Any] | None:
    try:
        body, _ = http_json(url, api_key=api_key, timeout=timeout)
        return body if isinstance(body, dict) else None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
        return None


def fetch_nvidia_smi_power_limits() -> dict[str, dict[str, float]] | None:
    """Optional host fallback to read per-GPU power limits via nvidia-smi."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,power.limit",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    out: dict[str, dict[str, float]] = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        idx, uuid, plim_str = parts[0], parts[1], parts[2]
        try:
            watts = float(plim_str)
        except ValueError:
            continue
        if not math.isfinite(watts) or watts <= 0:
            continue
        key = uuid or f"gpu{idx}"
        out[key] = {"min_w": watts, "max_w": watts, "mean_w": watts}
    return out or None


def extract_gpu_power_limits(
    *thermal_payloads: dict[str, Any] | None,
) -> dict[str, dict[str, float]]:
    """Extract per-GPU power limit ranges (W) from CuteAFD `/v1/thermal` snapshots/windows."""
    buckets: dict[str, list[float]] = collections.defaultdict(list)

    def _add(gpu_key: str, val: Any) -> None:
        if _is_strict_number(val) and float(val) > 0:
            buckets[gpu_key].append(float(val))

    def _scan_gpus(gpus: Any) -> None:
        if not isinstance(gpus, list):
            return
        for idx, gpu in enumerate(gpus):
            if not isinstance(gpu, dict):
                continue
            gpu_key = str(gpu.get("uuid") or f"gpu{gpu.get('index', idx)}")
            plim = gpu.get("power_limit_w")
            if isinstance(plim, dict):
                for k in ("min", "max", "mean"):
                    _add(gpu_key, plim.get(k))
            else:
                _add(gpu_key, plim)
            _add(gpu_key, gpu.get("power_cap_w"))
            interval = gpu.get("interval")
            if isinstance(interval, dict):
                _add(gpu_key, interval.get("power_limit_mean_w"))

    for payload in thermal_payloads:
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("window"), dict):
            _scan_gpus(payload["window"].get("gpus"))
        if isinstance(payload.get("current"), dict):
            _scan_gpus(payload["current"].get("gpus"))
        _scan_gpus(payload.get("gpus"))
        # Support flat single-GPU thermal snapshots (e.g. {"power_limit_w": 425} or {"power_cap_w": 425}).
        if "gpus" not in payload and "current" not in payload and "window" not in payload:
            plim = payload.get("power_limit_w")
            if isinstance(plim, dict):
                for k in ("min", "max", "mean"):
                    _add("gpu0", plim.get(k))
            else:
                _add("gpu0", plim)
            _add("gpu0", payload.get("power_cap_w"))

    return {
        gpu_key: {
            "min_w": min(vals),
            "max_w": max(vals),
            "mean_w": sum(vals) / len(vals),
        }
        for gpu_key, vals in sorted(buckets.items())
        if vals
    }


def extract_thermal_throttling_reasons(thermal_window: dict[str, Any] | None) -> list[str]:
    """Detect thermal/power-brake throttling from `/v1/thermal?from=...&to=...`."""
    if not isinstance(thermal_window, dict):
        return []
    win = thermal_window.get("window") if isinstance(thermal_window.get("window"), dict) else thermal_window
    gpus = win.get("gpus") if isinstance(win, dict) else None
    reasons: list[str] = []
    if isinstance(gpus, list):
        for idx, gpu in enumerate(gpus):
            if not isinstance(gpu, dict):
                continue
            gkey = str(gpu.get("uuid") or f"gpu{gpu.get('index', idx)}")
            th = gpu.get("throttle_s")
            if isinstance(th, dict):
                for cause in ("sw_thermal", "hw_thermal", "hw_power_brake"):
                    sec = th.get(cause)
                    if _is_strict_number(sec) and float(sec) > 0.0:
                        reasons.append(f"{gkey}:{cause}={float(sec):.3f}s")
    return reasons


def discover_model(base_url: str, api_key: str) -> str:
    models, _ = http_json(f"{base_url}/v1/models", api_key=api_key, timeout=30.0)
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
        # Normalize valid JSON argument strings so canonicalization is whitespace-independent.
        if isinstance(arguments, str) and arguments.strip():
            try:
                arguments = json.dumps(
                    json.loads(arguments), sort_keys=True, separators=(",", ":")
                )
            except json.JSONDecodeError:
                pass
        elif isinstance(arguments, dict):
            arguments = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        out.append(
            {
                "type": call.get("type", "function"),
                "name": name,
                "arguments": arguments,
            }
        )
    return out


def format_prompt(
    case: PromptCase,
    *,
    concurrency: int,
    nonce_seed: int | None,
    replica: int = 0,
) -> str:
    if nonce_seed is None:
        if replica > 0:
            return f"[phase0:rep{replica}:{case.suite}:{case.case_id}:c{concurrency}] {case.prompt}"
        return case.prompt
    suffix = f":r{replica}" if replica > 0 else ""
    return f"[phase0:{nonce_seed}:{case.suite}:{case.case_id}:c{concurrency}{suffix}] {case.prompt}"


def build_chat_payload(
    case: PromptCase,
    *,
    model: str,
    concurrency: int,
    nonce_seed: int | None,
    max_tokens: int,
    temperature: float,
    seed: int,
    replica: int = 0,
    thinking_mode: str = "default",
    stream: bool = False,
) -> tuple[dict[str, Any], str]:
    prompt_text = format_prompt(
        case, concurrency=concurrency, nonce_seed=nonce_seed, replica=replica
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if thinking_mode == "off" or (thinking_mode == "constrained-off" and case.constrained):
        payload["enable_thinking"] = False
    elif thinking_mode == "on":
        payload["enable_thinking"] = True
    if case.response_format is not None:
        payload["response_format"] = case.response_format
    if case.tools is not None:
        payload["tools"] = case.tools
    if case.tool_choice is not None:
        payload["tool_choice"] = case.tool_choice
    prompt_sha256 = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    return payload, prompt_sha256


def _extract_token_ids_from_choice(choice: dict[str, Any], root: dict[str, Any] | None = None) -> list[int] | None:
    for container in (choice, root or {}):
        raw = container.get("token_ids")
        if isinstance(raw, list) and all(_is_strict_int(x) for x in raw):
            return [int(x) for x in raw]
        raw_comp = container.get("completion_token_ids")
        if isinstance(raw_comp, list) and all(_is_strict_int(x) for x in raw_comp):
            return [int(x) for x in raw_comp]
    logprobs = choice.get("logprobs")
    if isinstance(logprobs, dict) and isinstance(logprobs.get("content"), list):
        lp_ids: list[int] = []
        for entry in logprobs["content"]:
            if isinstance(entry, dict) and _is_strict_int(entry.get("token_id")):
                lp_ids.append(int(entry["token_id"]))
            else:
                lp_ids = []
                break
        if lp_ids:
            return lp_ids
    return None


def _execute_chat_request(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float,
) -> dict[str, Any]:
    """Execute `/v1/chat/completions` (streaming SSE or JSON) and collect exact timings."""
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if payload.get("stream") else "application/json",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_token: float | None = None
    response_id: str | None = None
    header_request_id: str | None = None
    content = ""
    reasoning_content = ""
    tool_calls_raw: list[dict[str, Any]] = []
    finish_reason: str | None = None
    usage: dict[str, Any] = {}
    token_ids: list[int] | None = None
    streaming_observed = False

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        resp_headers = {k.lower(): v for k, v in resp.headers.items()}
        header_request_id = resp_headers.get("x-request-id") or resp_headers.get("request-id")
        ctype = (resp_headers.get("content-type") or "").lower()

        if "text/event-stream" in ctype:
            streaming_observed = True
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            tool_calls_by_index: dict[int, dict[str, Any]] = {}
            stream_token_ids: list[int] = []
            saw_token_ids = False

            for raw_line in resp:
                if not raw_line.startswith(b"data:"):
                    continue
                chunk = raw_line[5:].strip()
                if not chunk or chunk == b"[DONE]":
                    if chunk == b"[DONE]":
                        break
                    continue
                event = json.loads(chunk.decode("utf-8"))
                if event.get("error"):
                    raise RuntimeError(f"SSE error from server: {event['error']}")
                if response_id is None and event.get("id"):
                    response_id = str(event["id"])
                if isinstance(event.get("usage"), dict):
                    usage = dict(event["usage"])
                for choice in event.get("choices") or ():
                    if not isinstance(choice, dict):
                        continue
                    delta = choice.get("delta") or {}
                    ct = delta.get("content")
                    rc = delta.get("reasoning_content")
                    tcs = delta.get("tool_calls")
                    if (ct or rc or tcs) and t_first_token is None:
                        t_first_token = time.perf_counter()
                    if ct:
                        content_parts.append(str(ct))
                    if rc:
                        reasoning_parts.append(str(rc))
                    if isinstance(tcs, list):
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = tool_calls_by_index.setdefault(
                                idx,
                                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            if tc.get("type"):
                                slot["type"] = str(tc["type"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                slot["function"]["arguments"] += str(fn["arguments"])
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
                    chunk_ids = _extract_token_ids_from_choice(choice, event)
                    if chunk_ids is not None:
                        saw_token_ids = True
                        stream_token_ids.extend(chunk_ids)
            t_end = time.perf_counter()
            content = "".join(content_parts)
            reasoning_content = "".join(reasoning_parts)
            tool_calls_raw = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]
            if saw_token_ids:
                token_ids = stream_token_ids
        else:
            body = json.loads(resp.read().decode("utf-8"))
            t_end = time.perf_counter()
            response_id = str(body["id"]) if body.get("id") else None
            choice = (body.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            reasoning_content = str(msg.get("reasoning_content") or "")
            tool_calls_raw = msg.get("tool_calls") or []
            finish_reason = choice.get("finish_reason")
            usage = dict(body.get("usage") or {})
            token_ids = _extract_token_ids_from_choice(choice, body)

    wall_s = max(t_end - t_start, 1e-9)
    ttft_s: float | None = None
    decode_s: float | None = None
    if streaming_observed and t_first_token is not None:
        ttft_s = max(t_first_token - t_start, 1e-9)
        decode_s = max(t_end - t_first_token, 1e-9)

    spec_usage = usage.get("speculation") if isinstance(usage.get("speculation"), dict) else None
    spec_rid = (
        str(spec_usage["request_id"]).strip()
        if isinstance(spec_usage, dict)
        and isinstance(spec_usage.get("request_id"), str)
        and spec_usage["request_id"].strip()
        else None
    )

    return {
        "response_id": response_id,
        "header_request_id": header_request_id,
        "request_id": spec_rid or header_request_id,
        "speculation_usage": spec_usage,
        "t_start": t_start,
        "t_first_token": t_first_token,
        "t_end": t_end,
        "wall_s": wall_s,
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "streaming_observed": streaming_observed,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "finish_reason": finish_reason,
        "content": content,
        "reasoning_content": reasoning_content,
        "tool_calls": canonicalize_tool_calls(tool_calls_raw),
        "token_ids": token_ids,
    }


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
    replica: int = 0,
    instance_case_id: str | None = None,
    thinking_mode: str = "default",
    stream: bool = False,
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
        replica=replica,
        thinking_mode=thinking_mode,
        stream=stream,
    )
    res = _execute_chat_request(base_url, api_key, payload, timeout=timeout)
    json_valid, schema_valid, schema_error = validate_case_output(
        case, res["content"], res["tool_calls"]
    )
    decode_tokens = max(0, res["completion_tokens"] - 1) if res["completion_tokens"] > 0 else 0
    decode_tok_s = (
        (decode_tokens / res["decode_s"])
        if (res["decode_s"] is not None and res["decode_s"] > 0 and decode_tokens > 0)
        else None
    )

    return {
        "suite": case.suite,
        "concurrency": concurrency,
        "case_id": instance_case_id or case.case_id,
        "base_case_id": case.case_id,
        "replica": replica,
        "constrained": case.constrained,
        "expected_grammar_kind": case.expected_grammar_kind,
        "prompt_sha256": prompt_sha256,
        "request_id": res["request_id"],
        "response_id": res["response_id"],
        "speculation_usage": res["speculation_usage"],
        "wall_s": res["wall_s"],
        "ttft_s": res["ttft_s"],
        "decode_s": res["decode_s"],
        "t_start": res["t_start"],
        "t_first_token": res["t_first_token"],
        "t_end": res["t_end"],
        "streaming_observed": res["streaming_observed"],
        "prompt_tokens": res["prompt_tokens"],
        "completion_tokens": res["completion_tokens"],
        "decode_tokens": decode_tokens,
        "decode_tok_s": decode_tok_s,
        "finish_reason": res["finish_reason"],
        "content": res["content"],
        "reasoning_content": res["reasoning_content"],
        "tool_calls": res["tool_calls"],
        "tool_call_count": len(res["tool_calls"]),
        "token_ids": res["token_ids"],
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "schema_error": schema_error,
    }


def _extract_stats_counters(stats: dict[str, Any] | None) -> dict[str, dict[str, int] | None]:
    """Extract BOTH `constrained` and `draft_policy` counters from `/v1/stats`."""
    if not isinstance(stats, dict):
        return {"constrained": None, "draft_policy": None}

    constrained: dict[str, int] | None = None
    for container in (stats, stats.get("draft_policy"), stats.get("speculation")):
        if isinstance(container, dict) and isinstance(container.get("constrained"), dict):
            constrained = {
                str(k): int(v)
                for k, v in container["constrained"].items()
                if _is_strict_int(v)
            }
            break

    draft_policy: dict[str, int] | None = None
    dp = stats.get("draft_policy")
    if isinstance(dp, dict):
        extracted = {
            k: int(dp[k])
            for k in ("rounds", "verified_drafts", "accepted_drafts")
            if _is_strict_int(dp.get(k))
        }
        if extracted:
            draft_policy = extracted

    return {"constrained": constrained, "draft_policy": draft_policy}


def _diff_counter_dict(
    before: dict[str, int] | None, after: dict[str, int] | None
) -> dict[str, int] | None:
    if after is None:
        return None
    base = before or {}
    return {k: after.get(k, 0) - base.get(k, 0) for k in after}


def _sum_speculation_usage(cases: list[dict[str, Any]]) -> dict[str, int]:
    proposed = 0
    accepted = 0
    cycles = 0
    present = 0
    for c in cases:
        su = c.get("speculation_usage")
        if isinstance(su, dict):
            present += 1
            if _is_strict_int(su.get("proposed")):
                proposed += int(su["proposed"])
            if _is_strict_int(su.get("accepted")):
                accepted += int(su["accepted"])
            if _is_strict_int(su.get("cycles")):
                cycles += int(su["cycles"])
    return {
        "cases_with_speculation": present,
        "proposed": proposed,
        "accepted": accepted,
        "cycles": cycles,
    }


def _interval_union_s(intervals: list[tuple[float, float]]) -> float:
    """Total wall-clock duration covered by the union of `[start, end]` decode intervals.

    At C=1 (sequential requests), intervals are disjoint so this equals `sum(decode_s)`,
    excluding every subsequent request's prefill time. At C>1 (concurrent requests),
    overlapping decode intervals are merged cleanly without double-counting.
    """
    if not intervals:
        return 0.0
    ordered = sorted(intervals)
    total = 0.0
    cur_start, cur_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= cur_end:
            if end > cur_end:
                cur_end = end
        else:
            total += max(0.0, cur_end - cur_start)
            cur_start, cur_end = start, end
    total += max(0.0, cur_end - cur_start)
    return total


def _compute_batch_decode_metrics(batch_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute post-TTFT decode-only tok/s separate from prefill."""
    ttfts = [r["ttft_s"] for r in batch_results if r.get("ttft_s") is not None]
    decode_spans = [
        (float(r["t_first_token"]), float(r["t_end"]))
        for r in batch_results
        if r.get("t_first_token") is not None and r.get("t_end") is not None
    ]
    all_streamed = bool(batch_results) and all(
        r.get("streaming_observed") and r.get("decode_s") is not None for r in batch_results
    )
    total_decode_tokens = sum(int(r.get("decode_tokens", 0)) for r in batch_results)
    batch_decode_s: float | None = None
    batch_decode_tok_s: float | None = None
    if all_streamed and decode_spans:
        batch_decode_s = max(_interval_union_s(decode_spans), 1e-9)
        batch_decode_tok_s = total_decode_tokens / batch_decode_s
    per_req_decode = [r["decode_tok_s"] for r in batch_results if r.get("decode_tok_s") is not None]
    return {
        "all_streamed": all_streamed,
        "decode_tokens": total_decode_tokens,
        "batch_decode_s": batch_decode_s,
        "batch_decode_tok_s": batch_decode_tok_s,
        "mean_per_req_decode_tok_s": (
            statistics.fmean(per_req_decode) if per_req_decode else None
        ),
        "median_ttft_ms": (1000.0 * statistics.median(ttfts)) if ttfts else None,
    }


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
    timeout: float,
    thinking_mode: str = "default",
    stream: bool = False,
    traced: bool = False,
    min_concurrency_waves: int = 2,
    nvidia_smi_fallback: bool = False,
    arm_role: str | None = None,
) -> dict[str, Any]:
    """Execute selected Phase 0 suites against a live endpoint (NEVER slices live trace files)."""
    base_url = base_url.rstrip("/")
    resolved_model = model or discover_model(base_url, api_key)
    all_suites = build_suites()
    for name in suite_names:
        if name not in all_suites:
            raise ValueError(f"Unknown suite {name!r}; available: {sorted(all_suites)}")

    thermal_before = fetch_optional_json(f"{base_url}/v1/thermal", api_key)
    thermal_from_s = (
        float(thermal_before["now_s"])
        if isinstance(thermal_before, dict) and _is_strict_number(thermal_before.get("now_s"))
        else None
    )

    results: list[dict[str, Any]] = []
    suite_runs: list[dict[str, Any]] = []
    warmup_request_ids: list[str] = []

    for level in concurrencies:
        if warmup > 0:
            warm_case = all_suites[suite_names[0]][0]
            for w in range(warmup):
                warm_seed = None if nonce_seed is None else (nonce_seed + 100000 + level * 100 + w)
                warm_res = complete_case(
                    base_url,
                    api_key,
                    resolved_model,
                    warm_case,
                    concurrency=level,
                    nonce_seed=warm_seed,
                    max_tokens=min(max_tokens, 64),
                    temperature=temperature,
                    seed=seed,
                    thinking_mode=thinking_mode,
                    stream=stream,
                    timeout=timeout,
                )
                if warm_res.get("request_id"):
                    warmup_request_ids.append(str(warm_res["request_id"]))

        for suite_name in suite_names:
            expanded = expand_cases_for_concurrency(
                all_suites[suite_name], level, min_waves=min_concurrency_waves
            )
            stats_before = _extract_stats_counters(
                fetch_optional_json(f"{base_url}/v1/stats", api_key)
            )

            inflight_lock = threading.Lock()
            current_inflight = 0
            peak_inflight = 0

            def _run_one(item: tuple[PromptCase, int, str]) -> dict[str, Any]:
                nonlocal current_inflight, peak_inflight
                c, rep, inst_id = item
                with inflight_lock:
                    current_inflight += 1
                    if current_inflight > peak_inflight:
                        peak_inflight = current_inflight
                try:
                    return complete_case(
                        base_url,
                        api_key,
                        resolved_model,
                        c,
                        concurrency=level,
                        nonce_seed=nonce_seed,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        seed=seed,
                        replica=rep,
                        instance_case_id=inst_id,
                        thinking_mode=thinking_mode,
                        stream=stream,
                        timeout=timeout,
                    )
                finally:
                    with inflight_lock:
                        current_inflight -= 1

            batch_t0 = time.perf_counter()
            if level <= 1:
                batch_results = [_run_one(item) for item in expanded]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=level) as pool:
                    futs = [pool.submit(_run_one, item) for item in expanded]
                    batch_results = [f.result() for f in futs]
            batch_wall_s = time.perf_counter() - batch_t0

            stats_after = _extract_stats_counters(
                fetch_optional_json(f"{base_url}/v1/stats", api_key)
            )
            decode_metrics = _compute_batch_decode_metrics(batch_results)
            spec_totals = _sum_speculation_usage(batch_results)
            total_completion_tokens = sum(r["completion_tokens"] for r in batch_results)
            length_truncated = sum(
                1 for r in batch_results if r["constrained"] and r["finish_reason"] == "length"
            )
            schema_invalid = sum(
                1 for r in batch_results if r["constrained"] and not r["schema_valid"]
            )

            suite_runs.append(
                {
                    "slice": f"{suite_name}_c{level}",
                    "suite": suite_name,
                    "constrained": suite_name != "unconstrained_control",
                    "concurrency": level,
                    "cases": len(batch_results),
                    "peak_inflight": peak_inflight,
                    "request_ids": [r["request_id"] for r in batch_results if r.get("request_id")],
                    "batch_wall_s": batch_wall_s,
                    "completion_tokens": total_completion_tokens,
                    "delivered_tok_s": (
                        (total_completion_tokens / batch_wall_s) if batch_wall_s > 0 else 0.0
                    ),
                    "decode_metrics": decode_metrics,
                    "speculation_usage_totals": spec_totals,
                    "json_valid_count": sum(1 for r in batch_results if r["json_valid"] is True),
                    "json_checked_count": sum(1 for r in batch_results if r["json_valid"] is not None),
                    "schema_valid_count": sum(1 for r in batch_results if r["schema_valid"] is True),
                    "schema_invalid_count": schema_invalid,
                    "length_truncated_count": length_truncated,
                    "tool_call_responses": sum(1 for r in batch_results if r["tool_call_count"] > 0),
                    "stats_delta": _diff_counter_dict(
                        stats_before["constrained"], stats_after["constrained"]
                    ),
                    "draft_policy_delta": _diff_counter_dict(
                        stats_before["draft_policy"], stats_after["draft_policy"]
                    ),
                }
            )
            results.extend(batch_results)

    thermal_after = fetch_optional_json(f"{base_url}/v1/thermal", api_key)
    thermal_window: dict[str, Any] | None = None
    if thermal_from_s is not None:
        to_param = (
            f"&to={float(thermal_after['now_s']):.3f}"
            if isinstance(thermal_after, dict) and _is_strict_number(thermal_after.get("now_s"))
            else ""
        )
        thermal_window = fetch_optional_json(
            f"{base_url}/v1/thermal?from={thermal_from_s:.3f}{to_param}",
            api_key,
        )

    gpu_power_limits = extract_gpu_power_limits(thermal_before, thermal_after, thermal_window)
    if not gpu_power_limits and nvidia_smi_fallback:
        gpu_power_limits = fetch_nvidia_smi_power_limits() or {}

    total_wall_s = sum(sr["batch_wall_s"] for sr in suite_runs)
    total_tokens = sum(sr["completion_tokens"] for sr in suite_runs)
    total_decode_tokens = sum(
        int(sr["decode_metrics"]["decode_tokens"]) for sr in suite_runs
    )
    all_streamed = bool(suite_runs) and all(
        sr["decode_metrics"]["all_streamed"] for sr in suite_runs
    )
    total_decode_s = (
        sum(float(sr["decode_metrics"]["batch_decode_s"]) for sr in suite_runs)
        if all_streamed
        else None
    )
    overall_decode_tok_s = (
        (total_decode_tokens / total_decode_s)
        if (total_decode_s is not None and total_decode_s > 0)
        else None
    )

    # Drop monotonic perf_counter timestamps before persisting JSON (durations remain exact).
    persisted_cases = [
        {k: v for k, v in r.items() if k not in ("t_start", "t_first_token", "t_end")}
        for r in results
    ]

    length_truncation_failures = [
        f"{c['suite']}_c{c['concurrency']}/{c['case_id']}"
        for c in persisted_cases
        if c["constrained"] and c["finish_reason"] == "length"
    ]
    schema_validation_failures = [
        {
            "suite": c["suite"],
            "concurrency": c["concurrency"],
            "case_id": c["case_id"],
            "error": c["schema_error"],
        }
        for c in persisted_cases
        if c["constrained"] and not c["schema_valid"]
    ]

    return {
        "schema_version": 2,
        "base_url": base_url,
        "model": resolved_model,
        "arm_role": arm_role,
        "traced": traced,
        "stream": stream,
        "thinking_mode": thinking_mode,
        "suites": suite_names,
        "concurrencies": concurrencies,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "nonce_seed": nonce_seed,
        "warmup_request_ids": warmup_request_ids,
        "total_completion_tokens": total_tokens,
        "total_batch_wall_s": total_wall_s,
        "overall_delivered_tok_s": (total_tokens / total_wall_s) if total_wall_s > 0 else 0.0,
        "all_streamed": all_streamed,
        "total_decode_tokens": total_decode_tokens,
        "total_decode_s": total_decode_s,
        "overall_decode_tok_s": overall_decode_tok_s,
        "speculation_usage_totals": _sum_speculation_usage(persisted_cases),
        "length_truncation_failures": length_truncation_failures,
        "schema_validation_failures": schema_validation_failures,
        "suite_runs": suite_runs,
        "cases": persisted_cases,
        "thermal_before": thermal_before,
        "thermal_after": thermal_after,
        "thermal_window": thermal_window,
        "gpu_power_limits_w": gpu_power_limits,
    }


# ---------------------------------------------------------------------------
# Strict 4-Invariant Real-Grammar Lossless Comparison (BLOCKER 2 + NIT)
# ---------------------------------------------------------------------------


def _first_divergence(a: str, b: str) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _first_list_divergence(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def _arm_draft_activity(
    rep: dict[str, Any],
    cases: list[dict[str, Any]],
    trace: ParsedTrace | None = None,
    *,
    constrained_only: bool = False,
) -> dict[str, int]:
    """Aggregate draft activity from per-request `usage.speculation`, `/v1/stats`, and trace."""
    spec_usage = _sum_speculation_usage(cases)
    stats_accepted = 0
    stats_proposed = 0
    stats_rounds = 0
    for sr in rep.get("suite_runs", []):
        if constrained_only and not sr.get("constrained", sr.get("suite") != "unconstrained_control"):
            continue
        dp = sr.get("draft_policy_delta")
        if isinstance(dp, dict):
            stats_accepted += max(0, int(dp.get("accepted_drafts", 0)))
            stats_proposed += max(0, int(dp.get("verified_drafts", 0)))
            stats_rounds += max(0, int(dp.get("rounds", 0)))

    trace_accepted = 0
    trace_proposed = 0
    trace_rounds = 0
    if trace is not None:
        rids = {str(c["request_id"]) for c in cases if c.get("request_id")}
        for m in trace.members:
            if m.http_request_id in rids:
                trace_accepted += m.accepted_drafts
                trace_proposed += m.raw_draft_len
                trace_rounds += 1
        dr_accepted = sum(trace.draft_accepted_by_http_id.get(rid, 0) for rid in rids)
        dr_proposed = sum(trace.draft_proposed_by_http_id.get(rid, 0) for rid in rids)
        dr_rounds = sum(trace.draft_rounds_by_http_id.get(rid, 0) for rid in rids)
        trace_accepted = max(trace_accepted, dr_accepted)
        trace_proposed = max(trace_proposed, dr_proposed)
        trace_rounds = max(trace_rounds, dr_rounds)

    return {
        "usage_accepted_drafts": spec_usage["accepted"],
        "usage_proposed_drafts": spec_usage["proposed"],
        "usage_cycles": spec_usage["cycles"],
        "stats_accepted_drafts": stats_accepted,
        "stats_proposed_drafts": stats_proposed,
        "stats_rounds": stats_rounds,
        "trace_accepted_drafts": trace_accepted,
        "trace_proposed_drafts": trace_proposed,
        "trace_rounds": trace_rounds,
        "effective_accepted_drafts": max(spec_usage["accepted"], stats_accepted, trace_accepted),
        "effective_proposed_drafts": max(spec_usage["proposed"], stats_proposed, trace_proposed),
        "effective_draft_rounds": max(spec_usage["cycles"], stats_rounds, trace_rounds),
    }


def compare_lossless_reports(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    candidate_trace: ParsedTrace | None = None,
    context: int = 40,
    constrained_only: bool = False,
) -> dict[str, Any]:
    """Compare spec-OFF reference vs spec-ON candidate enforcing ALL FOUR invariants (`BLOCKER 2`):

    1. Constrained suites recorded `constrained_round` entries in post-shutdown
       `candidate_trace` matching `expected_grammar_kind` (`json_schema` / `tool_call`).
    2. ON arm (candidate) has `accepted_drafts > 0`; OFF arm (reference) has
       `accepted_drafts == 0`, `proposed_drafts == 0`, and `draft_rounds == 0`.
    3. Every constrained response on BOTH arms parses as valid JSON (where applicable),
       passes the actual strict JSON Schema validator, and did NOT truncate on
       `finish_reason == "length"`.
    4. Exact parity on `prompt_sha256`, `finish_reason`, `content`, `reasoning_content`,
       canonicalized `tool_calls`, AND `token_ids` (whenever returned by either arm).
    """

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
    token_ids_checked_cases = 0
    failures: list[dict[str, Any]] = []

    ref_cases_compared: list[dict[str, Any]] = []
    cand_cases_compared: list[dict[str, Any]] = []

    # Build trace index by http_request_id when candidate_trace is provided.
    trace_by_rid: dict[str, list[ConstrainedMemberRecord]] = collections.defaultdict(list)
    if candidate_trace is not None:
        for m in candidate_trace.members:
            if m.http_request_id:
                trace_by_rid[m.http_request_id].append(m)

    schema_valid_all = True
    grammar_kind_verified = True
    has_constrained_cases = False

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
        ref_cases_compared.append(r)
        cand_cases_compared.append(c)

        is_constrained = bool(c.get("constrained", r.get("constrained", False)))
        expected_gkind = str(c.get("expected_grammar_kind") or r.get("expected_grammar_kind") or "none")
        if is_constrained:
            has_constrained_cases = True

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

        # NIT: Compare token_ids whenever returned on either arm.
        r_tids = r.get("token_ids")
        c_tids = c.get("token_ids")
        if r_tids is not None or c_tids is not None:
            token_ids_checked_cases += 1
            if not isinstance(r_tids, list) or not isinstance(c_tids, list):
                diffs.append(
                    f"token_ids presence differs: ref={type(r_tids).__name__} vs cand={type(c_tids).__name__}"
                )
            elif r_tids != c_tids:
                idx = _first_list_divergence(r_tids, c_tids)
                diffs.append(
                    f"token_ids differ at index {idx} (len ref={len(r_tids)} cand={len(c_tids)}): "
                    f"ref={r_tids[idx:idx + 5]!r} vs cand={c_tids[idx:idx + 5]!r}"
                )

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

        # Invariant 3 & IMPORTANT 6: length truncation + real JSON/schema validation on BOTH arms.
        if is_constrained:
            for side_name, rec in (("reference", r), ("candidate", c)):
                if rec.get("finish_reason") == "length":
                    schema_valid_all = False
                    failures.append(
                        {
                            "suite": suite,
                            "concurrency": conc,
                            "case_id": cid,
                            "kind": "length_truncation",
                            "detail": (
                                f"{side_name} constrained request ended with finish_reason='length'"
                            ),
                        }
                    )
                base_cid = str(rec.get("base_case_id") or cid.split("__r", 1)[0])
                case_def = lookup_case_definition(suite, base_cid)
                if case_def is not None:
                    jv, sv, err = validate_case_output(
                        case_def,
                        str(rec.get("content") or ""),
                        canonicalize_tool_calls(rec.get("tool_calls")),
                    )
                    if (case_def.response_format is not None and jv is not True) or not sv:
                        schema_valid_all = False
                        failures.append(
                            {
                                "suite": suite,
                                "concurrency": conc,
                                "case_id": cid,
                                "kind": "schema_invalid",
                                "detail": f"{side_name}: {err or 'schema validation failed'}",
                            }
                        )
                else:
                    if rec.get("json_valid") is False or rec.get("schema_valid") is False:
                        schema_valid_all = False
                        failures.append(
                            {
                                "suite": suite,
                                "concurrency": conc,
                                "case_id": cid,
                                "kind": "schema_invalid",
                                "detail": f"{side_name}: {rec.get('schema_error') or 'invalid JSON/schema'}",
                            }
                        )

            # Invariant 1: Expected grammar kind actually ran in post-shutdown candidate trace.
            if candidate_trace is not None:
                cand_rid = c.get("request_id")
                matched_recs = trace_by_rid.get(str(cand_rid), []) if cand_rid else []
                seen_kinds = {m.grammar_kind for m in matched_recs}
                if not matched_recs or expected_gkind not in seen_kinds:
                    grammar_kind_verified = False
                    failures.append(
                        {
                            "suite": suite,
                            "concurrency": conc,
                            "case_id": cid,
                            "kind": "grammar_inactive",
                            "detail": (
                                f"candidate request_id={cand_rid!r} expected constrained_round "
                                f"grammar_kind={expected_gkind!r}, observed={sorted(seen_kinds)!r}"
                            ),
                        }
                    )

    if has_constrained_cases and candidate_trace is None:
        grammar_kind_verified = False
        failures.append(
            {
                "suite": "*",
                "concurrency": 0,
                "case_id": "*",
                "kind": "missing_candidate_trace",
                "detail": (
                    "post-shutdown --candidate-trace is required to verify constrained_round "
                    "entries matched expected_grammar_kind (BLOCKER 2)"
                ),
            }
        )

    # Also verify `/v1/stats` constrained_rounds delta > 0 on constrained candidate suites when present.
    for sr in candidate.get("suite_runs", []):
        if constrained_only and not sr.get("constrained", sr.get("suite") != "unconstrained_control"):
            continue
        if not sr.get("constrained", sr.get("suite") != "unconstrained_control"):
            continue
        sd = sr.get("stats_delta")
        if isinstance(sd, dict) and "constrained_rounds" in sd and int(sd["constrained_rounds"]) <= 0:
            grammar_kind_verified = False
            failures.append(
                {
                    "suite": str(sr["suite"]),
                    "concurrency": int(sr["concurrency"]),
                    "case_id": "*",
                    "kind": "grammar_inactive",
                    "detail": (
                        f"candidate /v1/stats delta reported constrained_rounds={sd['constrained_rounds']} <= 0"
                    ),
                }
            )

    # Invariant 2: ON arm has accepted_drafts > 0 (including on constrained cases when present);
    # OFF arm has accepted_drafts == 0, proposed == 0, and draft_rounds == 0.
    off_activity = _arm_draft_activity(
        reference, ref_cases_compared, trace=None, constrained_only=constrained_only
    )
    on_activity = _arm_draft_activity(
        candidate, cand_cases_compared, trace=candidate_trace, constrained_only=constrained_only
    )
    cand_constrained_cases = [c for c in cand_cases_compared if c.get("constrained", False)]
    on_constrained_activity = (
        _arm_draft_activity(
            candidate, cand_constrained_cases, trace=candidate_trace, constrained_only=True
        )
        if cand_constrained_cases
        else on_activity
    )

    on_drafts_active = (
        on_activity["effective_accepted_drafts"] > 0
        and (not has_constrained_cases or on_constrained_activity["effective_accepted_drafts"] > 0)
    )
    if not on_drafts_active:
        failures.append(
            {
                "suite": "*",
                "concurrency": 0,
                "case_id": "*",
                "kind": "drafts_inactive_on_arm",
                "detail": (
                    "ON arm (candidate) had accepted_drafts == 0 on constrained suites "
                    f"(all_accepted={on_activity['effective_accepted_drafts']}, "
                    f"constrained_accepted={on_constrained_activity['effective_accepted_drafts']})"
                ),
            }
        )

    off_drafts_disabled = (
        off_activity["effective_accepted_drafts"] == 0
        and off_activity["effective_proposed_drafts"] == 0
        and off_activity["effective_draft_rounds"] == 0
    )
    if not off_drafts_disabled:
        failures.append(
            {
                "suite": "*",
                "concurrency": 0,
                "case_id": "*",
                "kind": "drafts_active_off_arm",
                "detail": (
                    "OFF arm (reference) must have 0 accepted/proposed drafts and 0 draft rounds, "
                    f"got accepted={off_activity['effective_accepted_drafts']}, "
                    f"proposed={off_activity['effective_proposed_drafts']}, "
                    f"rounds={off_activity['effective_draft_rounds']}"
                ),
            }
        )

    passed = (
        len(all_keys) > 0
        and mismatches == 0
        and missing == 0
        and schema_valid_all
        and grammar_kind_verified
        and on_drafts_active
        and off_drafts_disabled
        and len(failures) == 0
    )

    return {
        "passed": passed,
        "total_cases": len(all_keys),
        "exact_matches": exact_matches,
        "mismatches": mismatches,
        "missing": missing,
        "token_ids_checked_cases": token_ids_checked_cases,
        "activity_checks": {
            "grammar_kind_verified": grammar_kind_verified,
            "schema_valid_all": schema_valid_all,
            "on_drafts_active": on_drafts_active,
            "off_drafts_disabled": off_drafts_disabled,
            "on_accepted_drafts": on_activity["effective_accepted_drafts"],
            "on_proposed_drafts": on_activity["effective_proposed_drafts"],
            "on_draft_rounds": on_activity["effective_draft_rounds"],
            "off_accepted_drafts": off_activity["effective_accepted_drafts"],
            "off_proposed_drafts": off_activity["effective_proposed_drafts"],
            "off_draft_rounds": off_activity["effective_draft_rounds"],
        },
        "speed_note": (
            "compare-lossless validates exact parity, schema validity, grammar activation, and "
            "draft activity only. Run `speed-ab` (untraced, constrained-only, ABBA on-off-off-on, "
            "decode-only tok/s, matched GPU power caps) for on/off speed numbers."
        ),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Clean Matched Speed A/B (`speed-ab`: IMPORTANT 4)
# ---------------------------------------------------------------------------


def check_power_limit_parity(
    arms: list[dict[str, Any]],
    *,
    tolerance_w: float = DEFAULT_POWER_LIMIT_TOLERANCE_W,
) -> list[str]:
    """Fail closed if any arm lacks GPU power limit data or arms differ in power cap."""
    reasons: list[str] = []
    if not arms:
        return ["no arms provided for power-limit check"]

    per_arm_limits: list[tuple[str, dict[str, dict[str, float]]]] = []
    for arm in arms:
        label = f"{arm['role']}_{arm['pass_index']}"
        plims = arm.get("power_limits_w") or {}
        if not plims:
            reasons.append(f"arm {label}: missing GPU power_limit_w reading (/v1/thermal)")
            continue
        for gkey, bounds in sorted(plims.items()):
            lo, hi = float(bounds["min_w"]), float(bounds["max_w"])
            if hi - lo > tolerance_w:
                reasons.append(
                    f"arm {label} {gkey}: intra-arm power_limit_w shifted {lo:.1f}W..{hi:.1f}W "
                    f"(delta={hi - lo:.1f}W > {tolerance_w:.1f}W)"
                )
        per_arm_limits.append((label, plims))

    if len(per_arm_limits) < 2:
        return reasons

    ref_label, ref_plims = per_arm_limits[0]
    ref_keys = sorted(ref_plims.keys())
    for label, plims in per_arm_limits[1:]:
        keys = sorted(plims.keys())
        common = sorted(set(ref_keys) & set(keys))
        pairs = (
            [(k, k) for k in common]
            if common
            else list(zip(ref_keys, keys))
        )
        if not pairs:
            reasons.append(f"power_limit_mismatch: unable to pair GPUs between {ref_label} and {label}")
            continue
        for rk, ck in pairs:
            r_b = ref_plims[rk]
            c_b = plims[ck]
            delta = abs(float(r_b["mean_w"]) - float(c_b["mean_w"]))
            disjoint = (
                float(r_b["max_w"]) + tolerance_w < float(c_b["min_w"])
                or float(c_b["max_w"]) + tolerance_w < float(r_b["min_w"])
            )
            if delta > tolerance_w or disjoint:
                reasons.append(
                    f"power_limit_mismatch: {ref_label}({rk})={r_b['mean_w']:.1f}W "
                    f"[{r_b['min_w']:.1f}..{r_b['max_w']:.1f}W] vs "
                    f"{label}({ck})={c_b['mean_w']:.1f}W "
                    f"[{c_b['min_w']:.1f}..{c_b['max_w']:.1f}W] "
                    f"(delta={delta:.1f}W > {tolerance_w:.1f}W)"
                )
    return reasons


def evaluate_speed_ab_arms(
    arm_reports: list[tuple[str, dict[str, Any]]],
    *,
    order: tuple[str, ...] = ABBA_ORDERS["abba"],
    power_limit_tolerance_w: float = DEFAULT_POWER_LIMIT_TOLERANCE_W,
) -> dict[str, Any]:
    """Evaluate 4 ABBA untraced constrained-only runs for decode-only tok/s + confounding."""
    confound_reasons: list[str] = []

    if len(arm_reports) != len(order):
        confound_reasons.append(
            f"expected {len(order)} ABBA arm passes ({'->'.join(order)}), got {len(arm_reports)}"
        )

    actual_roles = tuple(role for role, _ in arm_reports)
    if actual_roles != order:
        confound_reasons.append(
            f"arm order mismatch: expected {'->'.join(order)}, got {'->'.join(actual_roles)}"
        )

    arm_summaries: list[dict[str, Any]] = []
    for idx, (role, rep) in enumerate(arm_reports, start=1):
        label = f"{role}_{idx}"
        if rep.get("traced"):
            confound_reasons.append(
                f"arm {label}: SPECULATION_TRACE was active (traced=True); speed-ab forbids tracing"
            )
        suites = rep.get("suites") or []
        unconstrained_present = any(s == "unconstrained_control" for s in suites) or any(
            not c.get("constrained", True) for c in (rep.get("cases") or [])
        )
        if unconstrained_present:
            confound_reasons.append(
                f"arm {label}: speed-ab requires constrained suites ONLY (unconstrained cases detected)"
            )
        if not rep.get("all_streamed") or rep.get("overall_decode_tok_s") is None:
            confound_reasons.append(
                f"arm {label}: missing streaming decode-only tok/s (prefill must be excluded via SSE TTFT)"
            )
        if rep.get("length_truncation_failures"):
            confound_reasons.append(
                f"arm {label}: constrained requests truncated on finish_reason='length': "
                f"{rep['length_truncation_failures'][:5]}"
            )
        if rep.get("schema_validation_failures"):
            confound_reasons.append(
                f"arm {label}: constrained requests failed schema validation "
                f"({len(rep['schema_validation_failures'])} failures)"
            )

        activity = _arm_draft_activity(rep, rep.get("cases") or [], trace=None)
        if role == "on" and activity["effective_accepted_drafts"] <= 0:
            confound_reasons.append(
                f"arm {label}: ON arm recorded accepted_drafts == 0 (speculation was not active)"
            )
        if role == "off" and (
            activity["effective_accepted_drafts"] > 0
            or activity["effective_proposed_drafts"] > 0
            or activity["effective_draft_rounds"] > 0
        ):
            confound_reasons.append(
                f"arm {label}: OFF arm recorded draft activity "
                f"(accepted={activity['effective_accepted_drafts']}, "
                f"proposed={activity['effective_proposed_drafts']}, "
                f"rounds={activity['effective_draft_rounds']})"
            )

        plims = rep.get("gpu_power_limits_w") or extract_gpu_power_limits(
            rep.get("thermal_before"), rep.get("thermal_after"), rep.get("thermal_window")
        )
        throttle_reasons = extract_thermal_throttling_reasons(rep.get("thermal_window"))
        for tr in throttle_reasons:
            confound_reasons.append(f"arm {label}: thermal throttling ({tr})")

        ttfts = [
            float(c["ttft_s"]) * 1000.0
            for c in (rep.get("cases") or [])
            if c.get("ttft_s") is not None
        ]
        arm_summaries.append(
            {
                "pass_index": idx,
                "role": role,
                "traced": bool(rep.get("traced")),
                "nonce_seed": rep.get("nonce_seed"),
                "decode_tok_s": rep.get("overall_decode_tok_s"),
                "delivered_wall_tok_s": rep.get("overall_delivered_tok_s"),
                "decode_tokens": rep.get("total_decode_tokens"),
                "decode_s": rep.get("total_decode_s"),
                "median_ttft_ms": statistics.median(ttfts) if ttfts else None,
                "accepted_drafts": activity["effective_accepted_drafts"],
                "proposed_drafts": activity["effective_proposed_drafts"],
                "power_limits_w": plims,
            }
        )

    confound_reasons.extend(
        check_power_limit_parity(arm_summaries, tolerance_w=power_limit_tolerance_w)
    )

    # Check matched pair output parity (pair 1: passes 1&2; pair 2: passes 3&4).
    pair_ratios: list[float] = []
    for pair_idx in range(0, len(arm_reports) - 1, 2):
        (r0, rep0), (r1, rep1) = arm_reports[pair_idx], arm_reports[pair_idx + 1]
        if {r0, r1} != {"on", "off"}:
            continue
        on_rep = rep0 if r0 == "on" else rep1
        off_rep = rep0 if r0 == "off" else rep1

        # Verify identical prompts & identical outputs within each matched pair.
        ref_idx = {
            (str(c["suite"]), int(c["concurrency"]), str(c["case_id"])): c
            for c in (off_rep.get("cases") or [])
        }
        cand_idx = {
            (str(c["suite"]), int(c["concurrency"]), str(c["case_id"])): c
            for c in (on_rep.get("cases") or [])
        }
        if set(ref_idx.keys()) != set(cand_idx.keys()):
            confound_reasons.append(
                f"pair {pair_idx // 2 + 1}: mismatched case sets between ON and OFF arms"
            )
        else:
            for k in sorted(ref_idx.keys()):
                rc, cc = ref_idx[k], cand_idx[k]
                if rc.get("prompt_sha256") != cc.get("prompt_sha256"):
                    confound_reasons.append(
                        f"pair {pair_idx // 2 + 1} {k}: prompt_sha256 differs between ON and OFF"
                    )
                    break
                if (
                    rc.get("content") != cc.get("content")
                    or rc.get("reasoning_content") != cc.get("reasoning_content")
                    or canonicalize_tool_calls(rc.get("tool_calls"))
                    != canonicalize_tool_calls(cc.get("tool_calls"))
                    or rc.get("finish_reason") != cc.get("finish_reason")
                    or (
                        (rc.get("token_ids") is not None or cc.get("token_ids") is not None)
                        and rc.get("token_ids") != cc.get("token_ids")
                    )
                ):
                    confound_reasons.append(
                        f"pair {pair_idx // 2 + 1} {k}: TEXT-DIFF between ON and OFF arms "
                        "(decode speed is not like-for-like)"
                    )
                    break

        on_tps = on_rep.get("overall_decode_tok_s")
        off_tps = off_rep.get("overall_decode_tok_s")
        if _is_strict_number(on_tps) and _is_strict_number(off_tps) and float(off_tps) > 0:
            pair_ratios.append(float(on_tps) / float(off_tps))

    on_decode = [a["decode_tok_s"] for a in arm_summaries if a["role"] == "on" and a["decode_tok_s"]]
    off_decode = [a["decode_tok_s"] for a in arm_summaries if a["role"] == "off" and a["decode_tok_s"]]
    on_ttft = [a["median_ttft_ms"] for a in arm_summaries if a["role"] == "on" and a["median_ttft_ms"] is not None]
    off_ttft = [a["median_ttft_ms"] for a in arm_summaries if a["role"] == "off" and a["median_ttft_ms"] is not None]

    on_mean = statistics.fmean(on_decode) if on_decode else None
    off_mean = statistics.fmean(off_decode) if off_decode else None
    ratio = (on_mean / off_mean) if (on_mean is not None and off_mean is not None and off_mean > 0) else None
    geom_mean = (
        math.exp(sum(math.log(r) for r in pair_ratios) / len(pair_ratios))
        if pair_ratios and all(r > 0 for r in pair_ratios)
        else None
    )

    per_slice_on: dict[str, list[float]] = collections.defaultdict(list)
    per_slice_off: dict[str, list[float]] = collections.defaultdict(list)
    for role, rep in arm_reports:
        for sr in rep.get("suite_runs", []):
            sname = str(sr["slice"])
            tps = (sr.get("decode_metrics") or {}).get("batch_decode_tok_s")
            if _is_strict_number(tps) and float(tps) > 0:
                if role == "on":
                    per_slice_on[sname].append(float(tps))
                elif role == "off":
                    per_slice_off[sname].append(float(tps))

    per_slice_decode: dict[str, dict[str, float | None]] = {}
    for sname in sorted(set(per_slice_on) | set(per_slice_off)):
        s_on = statistics.fmean(per_slice_on[sname]) if per_slice_on[sname] else None
        s_off = statistics.fmean(per_slice_off[sname]) if per_slice_off[sname] else None
        per_slice_decode[sname] = {
            "on_decode_tok_s": s_on,
            "off_decode_tok_s": s_off,
            "decode_speedup_ratio": (s_on / s_off) if (s_on and s_off and s_off > 0) else None,
        }

    confounded = len(confound_reasons) > 0 or ratio is None
    return {
        "schema_version": 2,
        "verdict": "CONFOUNDED" if confounded else "CLEAN",
        "confounded": confounded,
        "confound_reasons": confound_reasons,
        "order": list(order),
        "power_limit_tolerance_w": power_limit_tolerance_w,
        "on_decode_tok_s": on_mean,
        "off_decode_tok_s": off_mean,
        "decode_speedup_ratio": ratio,
        "paired_decode_speedup_ratios": pair_ratios,
        "paired_decode_speedup_geom_mean": geom_mean,
        "on_median_ttft_ms": statistics.median(on_ttft) if on_ttft else None,
        "off_median_ttft_ms": statistics.median(off_ttft) if off_ttft else None,
        "per_slice_decode": per_slice_decode,
        "arms": arm_summaries,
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


def _resolve_nonce_seed(args: argparse.Namespace) -> int | None:
    if getattr(args, "no_nonce", False):
        return None
    if getattr(args, "nonce_seed", None) is not None:
        return int(args.nonce_seed)
    if os.environ.get("CUTEAFD_BENCH_NONCE_SEED"):
        return int(os.environ["CUTEAFD_BENCH_NONCE_SEED"])
    return DEFAULT_NONCE_SEED


def _resolve_thinking_mode(args: argparse.Namespace) -> str:
    if getattr(args, "disable_thinking", False):
        return "constrained-off"
    return str(getattr(args, "thinking", "default"))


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
    api_key = read_api_key(args.api_key_file)
    nonce_seed = _resolve_nonce_seed(args)
    thinking_mode = _resolve_thinking_mode(args)
    concurrencies = _parse_concurrency_args(args.concurrency)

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
        timeout=args.timeout,
        thinking_mode=thinking_mode,
        stream=args.stream,
        traced=args.traced,
        min_concurrency_waves=args.min_concurrency_waves,
        nvidia_smi_fallback=args.nvidia_smi_fallback,
        arm_role=args.arm_role,
    )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(run_data, indent=2) + "\n", encoding="utf-8")
    else:
        print(
            json.dumps(
                {
                    "model": run_data["model"],
                    "traced": run_data["traced"],
                    "suites": run_data["suites"],
                    "concurrencies": run_data["concurrencies"],
                    "cases": len(run_data["cases"]),
                    "overall_delivered_tok_s": run_data["overall_delivered_tok_s"],
                    "overall_decode_tok_s": run_data["overall_decode_tok_s"],
                    "speculation_usage_totals": run_data["speculation_usage_totals"],
                    "gpu_power_limits_w": run_data["gpu_power_limits_w"],
                    "length_truncation_failures": run_data["length_truncation_failures"],
                    "schema_validation_failures": len(run_data["schema_validation_failures"]),
                },
                indent=2,
            )
        )

    exit_code = 0
    if run_data["length_truncation_failures"]:
        print(
            f"ERROR: {len(run_data['length_truncation_failures'])} constrained requests "
            f"terminated with finish_reason='length': {run_data['length_truncation_failures'][:10]}",
            file=sys.stderr,
        )
        exit_code = 1
    if run_data["schema_validation_failures"]:
        print(
            f"ERROR: {len(run_data['schema_validation_failures'])} constrained requests "
            f"failed JSON/schema validation: {run_data['schema_validation_failures'][:5]}",
            file=sys.stderr,
        )
        exit_code = 1
    return exit_code


def cmd_analyze(args: argparse.Namespace) -> int:
    json_out = Path(args.json_out) if args.json_out else None
    md_out = Path(args.markdown_out) if args.markdown_out else None

    slices: dict[str, ParsedTrace] = {}
    slice_is_constrained: dict[str, bool] | None = None
    extra_no_data_reasons: list[str] = []
    run_meta: dict[str, Any] | None = None
    lossless_report: dict[str, Any] | None = None
    parsed_main_trace: ParsedTrace | None = None

    try:
        if args.suite_trace:
            for spec in args.suite_trace:
                if "=" not in spec:
                    raise TraceDataError(f"--suite-trace must be NAME=PATH, got {spec!r}")
                name, raw_path = spec.split("=", 1)
                slices[name.strip()] = parse_trace_file(Path(raw_path.strip()))
        elif args.trace_file:
            trace_path = Path(args.trace_file)
            parsed_main_trace = parse_trace_file(trace_path)
            if args.run_report:
                raw_rep = json.loads(Path(args.run_report).read_text(encoding="utf-8"))
                run_meta = raw_rep.get("run_metadata") or raw_rep
                slices, slice_is_constrained, extra_no_data_reasons = slice_trace_by_run_report(
                    parsed_main_trace, run_meta
                )
            elif args.group_by_grammar_kind:
                by_kind: dict[str, list[ConstrainedMemberRecord]] = collections.defaultdict(list)
                for m in parsed_main_trace.members:
                    by_kind[m.grammar_kind].append(m)
                slice_is_constrained = {}
                for kind, recs in sorted(by_kind.items()):
                    slice_is_constrained[kind] = kind != "none"
                    slices[kind] = ParsedTrace(
                        members=recs,
                        timings=parsed_main_trace.timings,
                        constrained_round_records=len(recs),
                        draft_round_records=parsed_main_trace.draft_round_records,
                        ignored_lines=0,
                        families=sorted({r.family for r in recs}),
                        engine_to_http_id=parsed_main_trace.engine_to_http_id,
                        draft_accepted_by_http_id=parsed_main_trace.draft_accepted_by_http_id,
                        draft_proposed_by_http_id=parsed_main_trace.draft_proposed_by_http_id,
                        draft_rounds_by_http_id=parsed_main_trace.draft_rounds_by_http_id,
                    )
            else:
                slices[trace_path.stem] = parsed_main_trace
        else:
            raise TraceDataError("analyze requires --trace-file or --suite-trace NAME=PATH")
    except (TraceDataError, OSError, json.JSONDecodeError) as exc:
        report = build_no_data_report(
            [str(exc)],
            phase2a_threshold=args.phase2a_threshold,
            phase2b_threshold=args.phase2b_threshold,
            mask_overhead_us_per_req=args.mask_overhead_us_per_req,
            min_rounds_per_suite=args.min_rounds_per_suite,
            run_metadata=run_meta,
        )
        _write_outputs(report, json_out, md_out)
        print(f"NO_DATA: {exc}", file=sys.stderr)
        return 1

    if args.reference_report:
        if run_meta is None:
            extra_no_data_reasons.append(
                "--reference-report requires --run-report so candidate responses can be compared"
            )
        else:
            ref_raw = json.loads(Path(args.reference_report).read_text(encoding="utf-8"))
            ref_meta = ref_raw.get("run_metadata") or ref_raw
            lossless_report = compare_lossless_reports(
                ref_meta,
                run_meta,
                candidate_trace=parsed_main_trace,
            )

    report = evaluate_phase0_report(
        slices,
        phase2a_threshold=args.phase2a_threshold,
        phase2b_threshold=args.phase2b_threshold,
        mask_overhead_us_per_req=args.mask_overhead_us_per_req,
        round_ms_override=args.round_ms,
        concurrency_override=args.concurrency_override,
        min_rounds_per_suite=args.min_rounds_per_suite,
        slice_is_constrained=slice_is_constrained,
        extra_no_data_reasons=extra_no_data_reasons,
        lossless_report=lossless_report,
        run_metadata=run_meta,
    )
    _write_outputs(report, json_out, md_out)

    if report["decision"]["status"] == "NO_DATA":
        return 1
    if lossless_report is not None and not lossless_report["passed"]:
        return 1
    return 0


def cmd_compare_lossless(args: argparse.Namespace) -> int:
    ref_raw = json.loads(Path(args.reference).read_text(encoding="utf-8"))
    cand_raw = json.loads(Path(args.candidate).read_text(encoding="utf-8"))
    ref_data = ref_raw.get("run_metadata") or ref_raw
    cand_data = cand_raw.get("run_metadata") or cand_raw

    candidate_trace: ParsedTrace | None = None
    if args.candidate_trace:
        try:
            candidate_trace = parse_trace_file(Path(args.candidate_trace))
        except (TraceDataError, OSError) as exc:
            print(f"lossless: FAIL (invalid candidate trace: {exc})", file=sys.stderr)
            return 1

    result = compare_lossless_reports(
        ref_data,
        cand_data,
        candidate_trace=candidate_trace,
        context=args.context,
        constrained_only=args.constrained_only,
    )
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    act = result["activity_checks"]
    print(
        f"lossless: {'PASS' if result['passed'] else 'FAIL'} "
        f"({result['exact_matches']}/{result['total_cases']} exact, "
        f"mismatches={result['mismatches']}, missing={result['missing']}, "
        f"token_ids_checked={result['token_ids_checked_cases']}) | "
        f"ON_acc={act['on_accepted_drafts']} OFF_acc={act['off_accepted_drafts']} "
        f"schema_ok={act['schema_valid_all']} grammar_ok={act['grammar_kind_verified']}"
    )
    for fail in result["failures"]:
        print(
            f"  [{fail['kind'].upper()}] {fail['suite']} c{fail['concurrency']} {fail['case_id']}: "
            f"{fail['detail']}"
        )
    return 0 if result["passed"] else 1


def cmd_speed_ab(args: argparse.Namespace) -> int:
    order = ABBA_ORDERS[args.order]
    arm_reports: list[tuple[str, dict[str, Any]]] = []

    if args.arm_reports:
        if len(args.arm_reports) != len(order):
            raise SystemExit(
                f"--arm-reports requires exactly {len(order)} reports matching order {args.order!r}"
            )
        for role, raw_path in zip(order, args.arm_reports):
            raw = json.loads(Path(raw_path).read_text(encoding="utf-8"))
            rep = raw.get("run_metadata") or raw
            arm_reports.append((role, rep))
    else:
        if not args.on_url or not args.off_url:
            raise SystemExit("speed-ab requires either --arm-reports (4 files) OR --on-url and --off-url")
        for s in args.suites:
            if s == "unconstrained_control":
                raise SystemExit(
                    "speed-ab measures constrained suites ONLY; remove 'unconstrained_control'"
                )
        on_key = read_api_key(args.on_api_key_file or args.api_key_file)
        off_key = read_api_key(args.off_api_key_file or args.api_key_file)
        concurrencies = _parse_concurrency_args(args.concurrency)
        thinking_mode = _resolve_thinking_mode(args)
        base_nonce = _resolve_nonce_seed(args)

        for idx, role in enumerate(order):
            pair_num = idx // 2
            pair_nonce = None if base_nonce is None else (base_nonce + pair_num * 10000)
            url = args.on_url if role == "on" else args.off_url
            key = on_key if role == "on" else off_key
            model = (args.on_model or args.model) if role == "on" else (args.off_model or args.model)
            rep = run_benchmark_against_endpoint(
                url,
                api_key=key,
                model=model,
                suite_names=args.suites,
                concurrencies=concurrencies,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
                nonce_seed=pair_nonce,
                warmup=args.warmup,
                timeout=args.timeout,
                thinking_mode=thinking_mode,
                stream=True,
                traced=False,
                min_concurrency_waves=args.min_concurrency_waves,
                nvidia_smi_fallback=args.nvidia_smi_fallback,
                arm_role=role,
            )
            arm_reports.append((role, rep))

    result = evaluate_speed_ab_arms(
        arm_reports,
        order=order,
        power_limit_tolerance_w=args.power_limit_tolerance_w,
    )
    md_text = render_speed_ab_markdown(result)
    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out:
        out = Path(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md_text, encoding="utf-8")
    if not args.json_out and not args.markdown_out:
        print(md_text)
    return 0 if not result["confounded"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # 1. `run`: Live HTTP workload runner (NEVER slices live SPECULATION_TRACE).
    r = sub.add_parser(
        "run",
        help="drive a live CuteAFD endpoint and save per-request request_ids, outputs, stats, and thermal limits",
        allow_abbrev=False,
    )
    r.add_argument("--base-url", default="http://127.0.0.1:8000")
    r.add_argument(
        "--api-key-file",
        default=None,
        help="path to file containing API key (or set CUTEAFD_API_KEY / CUTEAFD_API_KEY_FILE; never pass key in argv)",
    )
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
        help="concurrency levels (e.g. --concurrency 1 8 16 or --concurrency 1,8,16)",
    )
    r.add_argument(
        "--min-concurrency-waves",
        type=int,
        default=2,
        help="minimum waves per concurrency level C>1 (launches max(len(suite), waves*C) requests)",
    )
    r.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    r.add_argument("--temperature", type=float, default=0.0)
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--nonce-seed", type=int, default=None)
    r.add_argument("--no-nonce", action="store_true")
    r.add_argument(
        "--disable-thinking",
        action="store_true",
        help="send enable_thinking=false on constrained suites to prevent thinking-budget truncation",
    )
    r.add_argument(
        "--thinking",
        choices=("default", "constrained-off", "off", "on"),
        default="default",
        help="explicit thinking control (default: server default; overridden by --disable-thinking)",
    )
    r.add_argument(
        "--stream",
        action="store_true",
        help="use SSE streaming to measure per-request TTFT and decode-only tok/s",
    )
    r.add_argument(
        "--traced",
        action="store_true",
        help="mark this run as collected with CUTEAFD_SPECULATION_TRACE enabled (excluded from speed-ab)",
    )
    r.add_argument(
        "--arm-role",
        choices=("on", "off"),
        default=None,
        help="optional role label for offline speed-ab / compare-lossless reports",
    )
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument(
        "--nvidia-smi-fallback",
        action="store_true",
        help="fallback to local nvidia-smi if /v1/thermal omits GPU power limits",
    )
    r.add_argument("--json-out", default=None, help="output path for run JSON report")
    r.set_defaults(fn=cmd_run)

    # 2. `analyze`: Post-shutdown offline SPECULATION_TRACE evaluator (joins strictly by request_id).
    a = sub.add_parser(
        "analyze",
        help="analyze post-shutdown SPECULATION_TRACE jsonl offline (assigns rounds strictly by request_id)",
        allow_abbrev=False,
    )
    a.add_argument("--trace-file", default=None, help="post-shutdown flushed SPECULATION_TRACE jsonl")
    a.add_argument(
        "--run-report",
        "--report",
        dest="run_report",
        default=None,
        help="saved `run` JSON report for strict request_id-based suite slicing",
    )
    a.add_argument(
        "--reference-report",
        default=None,
        help="optional spec-OFF `run` JSON report to run full 4-invariant lossless check alongside Go/No-Go",
    )
    a.add_argument(
        "--suite-trace",
        action="append",
        default=[],
        help="NAME=PATH post-shutdown trace file for one suite (repeatable)",
    )
    a.add_argument(
        "--group-by-grammar-kind",
        action="store_true",
        help="split a single trace file into slices by grammar_kind (when --run-report is omitted)",
    )
    a.add_argument(
        "--min-rounds-per-suite",
        type=int,
        default=DEFAULT_MIN_ROUNDS_PER_SUITE,
        help="minimum rounds required per slice before emitting GO/NO-GO (otherwise NO_DATA + exit 1)",
    )
    a.add_argument("--phase2a-threshold", type=float, default=PHASE2A_FORCED_UNACCEPTED_THRESHOLD)
    a.add_argument("--phase2b-threshold", type=float, default=PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD)
    a.add_argument(
        "--mask-overhead-us-per-req", type=float, default=DEFAULT_MASK_OVERHEAD_US_PER_REQ
    )
    a.add_argument("--round-ms", type=float, default=None)
    a.add_argument("--concurrency-override", type=float, default=None)
    a.add_argument("--json-out", default=None)
    a.add_argument("--markdown-out", default=None)
    a.set_defaults(fn=cmd_analyze)

    # 3. `compare-lossless`: Strict 4-invariant real-grammar parity check.
    c = sub.add_parser(
        "compare-lossless",
        help="compare spec-OFF vs spec-ON run reports with post-shutdown candidate trace (all 4 invariants)",
        allow_abbrev=False,
    )
    c.add_argument("reference", help="spec-OFF run JSON report")
    c.add_argument("candidate", help="spec-ON run JSON report")
    c.add_argument(
        "--candidate-trace",
        default=None,
        help="post-shutdown candidate SPECULATION_TRACE jsonl (required to verify constrained_round grammar_kind)",
    )
    c.add_argument("--context", type=int, default=40)
    c.add_argument("--constrained-only", action="store_true")
    c.add_argument("--json-out", default=None)
    c.set_defaults(fn=cmd_compare_lossless)

    # 4. `speed-ab`: Clean matched ABBA decode-speed comparison (untraced, constrained-only, power-cap checked).
    s = sub.add_parser(
        "speed-ab",
        help="run or evaluate clean matched ABBA decode-speed A/B (untraced, constrained-only, power-cap checked)",
        allow_abbrev=False,
    )
    s.add_argument("--on-url", default=None, help="spec-ON untraced endpoint URL")
    s.add_argument("--off-url", default=None, help="spec-OFF untraced endpoint URL")
    s.add_argument("--api-key-file", default=None, help="shared API key file path")
    s.add_argument("--on-api-key-file", default=None, help="spec-ON API key file path")
    s.add_argument("--off-api-key-file", default=None, help="spec-OFF API key file path")
    s.add_argument("--model", default=None)
    s.add_argument("--on-model", default=None)
    s.add_argument("--off-model", default=None)
    s.add_argument(
        "--arm-reports",
        nargs=4,
        default=None,
        help="4 pre-recorded untraced streaming run JSON reports in ABBA order (for sequential single-GPU runs)",
    )
    s.add_argument(
        "--order",
        choices=tuple(ABBA_ORDERS.keys()),
        default="abba",
        help="balanced arm ordering (abba=on-off-off-on, baab=off-on-on-off)",
    )
    s.add_argument(
        "--suites",
        nargs="+",
        default=list(CONSTRAINED_SUITES),
        choices=list(CONSTRAINED_SUITES),
        help="constrained suites ONLY (unconstrained_control is forbidden in speed-ab)",
    )
    s.add_argument("--concurrency", nargs="+", default=["1"])
    s.add_argument("--min-concurrency-waves", type=int, default=2)
    s.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    s.add_argument("--temperature", type=float, default=0.0)
    s.add_argument("--seed", type=int, default=DEFAULT_SEED)
    s.add_argument("--nonce-seed", type=int, default=None)
    s.add_argument("--no-nonce", action="store_true")
    s.add_argument("--disable-thinking", action="store_true")
    s.add_argument(
        "--thinking",
        choices=("default", "constrained-off", "off", "on"),
        default="default",
    )
    s.add_argument("--warmup", type=int, default=1)
    s.add_argument("--timeout", type=float, default=300.0)
    s.add_argument(
        "--power-limit-tolerance-w",
        type=float,
        default=DEFAULT_POWER_LIMIT_TOLERANCE_W,
        help="max allowed GPU power_limit_w delta (W) before marking CONFOUNDED",
    )
    s.add_argument("--nvidia-smi-fallback", action="store_true")
    s.add_argument("--json-out", default=None)
    s.add_argument("--markdown-out", default=None)
    s.set_defaults(fn=cmd_speed_ab)

    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
