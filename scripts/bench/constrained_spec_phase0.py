#!/usr/bin/env python3
"""Phase 0 Constrained Speculation Measurement & Go/No-Go Harness (#1289).

Stdlib-only harness for measuring speculative decoding under active xgrammar
constraints across CuteAFD's OpenAI-compatible `/v1/chat/completions` endpoint:
  1. `run`              Drive a live CuteAFD server and save per-request
                        `request_id` + `usage.speculation` (`proposed`,
                        `accepted`, `cycles`), outputs, `token_ids` (when
                        returned), strict JSON/schema validation, timings, and
                        `/v1/thermal` GPU power limits. NEVER reads a live
                        `SPECULATION_TRACE` file (the engine buffers writes in
                        a 256 KiB `BufWriter` flushed only on clean shutdown).
  2. `analyze`          Run AFTER the spec-ON server shuts down cleanly.
                        Requires BOTH `--trace-file` and `--run-report`.
                        Assigns `constrained_round` records strictly by
                        `request_id`, verifies per-request trace round count
                        equals `usage.speculation.cycles`, requires at least
                        `--min-rounds-per-suite` answer-phase rounds per
                        constrained slice, and emits Go/No-Go verdicts or
                        distinct `NO_DATA` (exit 1).
  3. `compare-lossless` Compare a spec-OFF run report against a spec-ON run
                        report plus the post-shutdown spec-ON trace to prove
                        real-grammar bitwise `spec == decode` parity, strict
                        schema validity, grammar activation, and per-request
                        draft activity (ON accepted > 0; OFF proposed == 0 and
                        accepted == 0).

Server setup:
  - Spec-ON (traced):   launch with `SPECULATION_TRACE=/abs/path/trace.jsonl`
                        (forwarded to the engine as `CUTEAFD_SPECULATION_TRACE`)
                        and shut the server down cleanly before `analyze` or
                        `compare-lossless`.
  - Spec-OFF reference: launch the same checkpoint with `DRAFT_POLICY=off`
                        (and `SPECULATION_TRACE` unset).
  - Speed comparisons:  run one matched on/off pair of separate untraced runs
                        (`SPECULATION_TRACE` unset on both arms) with identical
                        constrained prompts, reading the engine's timings next
                        to the recorded `/v1/thermal` GPU power limits.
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
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Locked thresholds from `rfc-1289-constrained-spec-r2.md` §3.2.
PHASE2A_FORCED_UNACCEPTED_THRESHOLD = 0.05  # >= 5.0% honest estimated whole-request saving
PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD = 0.05  # >= +5.0% net whole-request time gain after verify rows + mask overhead
DEFAULT_MASK_OVERHEAD_US_PER_REQ = 50.0  # ~50 us at C1, up to ~0.8 ms at C16 (RFC §3.2)
DEFAULT_NONCE_SEED = 20261225
DEFAULT_SEED = 12345
DEFAULT_MAX_TOKENS = 2048
DEFAULT_MIN_ROUNDS_PER_SUITE = 10
DEFAULT_MIN_UNCUT_ROUNDS = 10
DEFAULT_MIN_UNCUT_PER_CASE = 2
DEFAULT_MAX_SINGLE_CASE_UNCUT_SHARE = 0.75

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
        return set(a.keys()) == set(b.keys()) and all(_json_value_equal(a[k], b[k]) for k in a)
    return a == b


def validate_strict_json_schema(schema: dict[str, Any], path: str = "schema", depth: int = 0) -> None:
    """Validate that `schema` obeys OpenAI/CuteAFD strict JSON Schema rules."""
    if depth > 64:
        raise ValueError(f"{path}: exceeds max nesting depth")
    if not isinstance(schema, dict):
        raise ValueError(f"{path}: schema node must be an object")
    if depth == 0 and schema.get("type") != "object" and "properties" not in schema:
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
    checks = {
        "object": lambda v: isinstance(v, dict),
        "array": lambda v: isinstance(v, list),
        "string": lambda v: isinstance(v, str),
        "boolean": lambda v: isinstance(v, bool),
        "integer": _is_strict_int,
        "number": _is_strict_number,
        "null": lambda v: v is None,
    }
    fn = checks.get(expected_type)
    if fn is None:
        raise ValueError(f"unsupported JSON Schema type {expected_type!r}")
    return fn(value)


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
        validate_json_against_schema(value, target, path, root_schema=root_schema, depth=depth + 1)
        return

    if "const" in schema and not _json_value_equal(value, schema["const"]):
        raise ValueError(f"{path}: expected const {schema['const']!r}, got {value!r}")

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, list) or not any(_json_value_equal(value, item) for item in enum_vals):
            raise ValueError(f"{path}: value {value!r} not in enum {enum_vals!r}")

    if "type" in schema:
        expected = schema["type"]
        allowed_types = [expected] if isinstance(expected, str) else list(expected)
        if not any(_matches_json_type(value, t) for t in allowed_types):
            raise ValueError(f"{path}: expected type {expected!r}, got {type(value).__name__} ({value!r})")

    if "allOf" in schema:
        for idx, sub in enumerate(schema["allOf"]):
            validate_json_against_schema(value, sub, f"{path}.allOf[{idx}]", root_schema=root_schema, depth=depth + 1)
    if "anyOf" in schema:
        errors: list[str] = []
        matched = False
        for sub in schema["anyOf"]:
            try:
                validate_json_against_schema(value, sub, path, root_schema=root_schema, depth=depth + 1)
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
                validate_json_against_schema(value, sub, path, root_schema=root_schema, depth=depth + 1)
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
                        value[key], sub_schema, f"{path}.{key}", root_schema=root_schema, depth=depth + 1
                    )
        elif isinstance(schema.get("additionalProperties"), dict):
            for key, sub_val in value.items():
                validate_json_against_schema(
                    sub_val, schema["additionalProperties"], f"{path}.{key}", root_schema=root_schema, depth=depth + 1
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


def _strict_obj(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(properties.keys()),
        "properties": properties,
    }


def _str_enum(*values: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(values)}


def _int_enum(*values: int) -> dict[str, Any]:
    return {"type": "integer", "enum": list(values)}


_STRICT_SCHEMAS: dict[str, dict[str, Any]] = {
    "incident_triage": {
        "name": "incident_triage_report",
        "strict": True,
        "schema": _strict_obj({
            "incident_id": {"type": "string"},
            "service": {"type": "string"},
            "severity": _str_enum("sev1", "sev2", "sev3", "sev4"),
            "root_cause": _strict_obj({
                "category": _str_enum("memory", "network", "storage", "config", "kernel"),
                "confidence": _str_enum("low", "medium", "high"),
                "summary": {"type": "string"},
            }),
            "actions": {
                "type": "array",
                "items": _strict_obj({
                    "owner": {"type": "string"},
                    "priority": _str_enum("p0", "p1", "p2"),
                    "step": {"type": "string"},
                    "rollback_safe": {"type": "boolean"},
                }),
            },
        }),
    },
    "deployment_plan": {
        "name": "service_deployment_plan",
        "strict": True,
        "schema": _strict_obj({
            "release_id": {"type": "string"},
            "target_env": _str_enum("staging", "canary", "production"),
            "stages": {
                "type": "array",
                "items": _strict_obj({
                    "name": {"type": "string"},
                    "traffic_pct": {"type": "integer"},
                    "auto_rollback": {"type": "boolean"},
                    "checks": {"type": "array", "items": {"type": "string"}},
                }),
            },
            "approvals": {
                "type": "array",
                "items": _strict_obj({
                    "role": _str_enum("sre", "security", "release_manager", "tech_lead"),
                    "required": {"type": "boolean"},
                }),
            },
        }),
    },
    "code_review_findings": {
        "name": "code_review_findings",
        "strict": True,
        "schema": _strict_obj({
            "verdict": _str_enum("approve", "changes_requested", "comment"),
            "risk": _str_enum("low", "medium", "high"),
            "findings": {
                "type": "array",
                "items": _strict_obj({
                    "file": {"type": "string"},
                    "line": {"type": "integer"},
                    "severity": _str_enum("blocker", "important", "nit"),
                    "category": _str_enum("correctness", "concurrency", "memory", "perf", "style"),
                    "detail": {"type": "string"},
                }),
            },
        }),
    },
    "api_contract_audit": {
        "name": "api_contract_audit",
        "strict": True,
        "schema": _strict_obj({
            "endpoint": {"type": "string"},
            "method": _str_enum("GET", "POST", "PUT", "DELETE"),
            "backward_compatible": {"type": "boolean"},
            "changes": {
                "type": "array",
                "items": _strict_obj({
                    "field": {"type": "string"},
                    "kind": _str_enum("added", "removed", "renamed", "type_changed"),
                    "migration": {"type": "string"},
                }),
            },
            "status_codes": {"type": "array", "items": {"type": "integer"}},
        }),
    },
}

_COMPACT_EXTRACTION_SCHEMAS: dict[str, dict[str, Any]] = {
    "telemetry_record": {
        "name": "compact_telemetry_record",
        "strict": True,
        "schema": _strict_obj({
            "schema_version": _int_enum(1),
            "host": _str_enum("raptor", "maxq", "kakapo", "cassowary"),
            "gpu_index": _int_enum(0, 1, 2, 3),
            "thermal_state": _str_enum("nominal", "warm", "throttled"),
            "throttle_active": {"type": "boolean"},
            "power_cap_w": {"type": "integer"},
            "temp_c": {"type": "integer"},
            "action": _str_enum("none", "log", "drain", "halt"),
        }),
    },
    "alert_batch": {
        "name": "compact_alert_batch",
        "strict": True,
        "schema": _strict_obj({
            "version": _int_enum(2),
            "cluster": _str_enum("prod-us", "prod-eu", "staging"),
            "items": {
                "type": "array",
                "items": _strict_obj({
                    "code": _str_enum("OOM", "ECC", "RDMA_DROP", "NVLINK_CRC", "TEMP_HIGH"),
                    "level": _str_enum("info", "warn", "crit"),
                    "ack": {"type": "boolean"},
                    "retry": {"type": "boolean"},
                }),
            },
        }),
    },
    "benchmark_verdict": {
        "name": "compact_benchmark_verdict",
        "strict": True,
        "schema": _strict_obj({
            "kind": _str_enum("phase0_eval"),
            "family": _str_enum("qwen4", "deepseek_v41", "glm5_flash", "mimo_v2", "hy4_flash"),
            "concurrency": _int_enum(1, 4, 8, 16),
            "lossless": {"type": "boolean"},
            "confounded": {"type": "boolean"},
            "gate": _str_enum("GO", "NO_GO"),
            "delta_pct": {"type": "number"},
        }),
    },
    "packet_classification": {
        "name": "compact_packet_classification",
        "strict": True,
        "schema": _strict_obj({
            "protocol": _str_enum("roce_v2", "tcp", "udp", "icmp"),
            "direction": _str_enum("ingress", "egress"),
            "priority": _int_enum(0, 1, 2, 3),
            "drop": {"type": "boolean"},
            "ecn": {"type": "boolean"},
            "queue_id": _int_enum(0, 1, 2, 3, 4, 5, 6, 7),
        }),
    },
}

_STRICT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "query_metrics",
            "description": "Query time-series telemetry metrics for a service or GPU node.",
            "strict": True,
            "parameters": _strict_obj({
                "metric": _str_enum(
                    "gpu_util_pct", "kv_cache_used_pct", "decode_tok_s", "ttft_ms", "pcie_rx_gbps"
                ),
                "host": {"type": "string"},
                "window_minutes": {"type": "integer"},
                "aggregation": _str_enum("mean", "p50", "p95", "p99", "max"),
            }),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_logs",
            "description": "Fetch recent structured log lines matching a service and severity filter.",
            "strict": True,
            "parameters": _strict_obj({
                "service": {"type": "string"},
                "level": _str_enum("debug", "info", "warn", "error"),
                "limit": {"type": "integer"},
                "contains": {"type": "string"},
            }),
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_incident_ticket",
            "description": "File a tracked incident ticket with severity, owner, and remediation flag.",
            "strict": True,
            "parameters": _strict_obj({
                "title": {"type": "string"},
                "severity": _str_enum("sev1", "sev2", "sev3"),
                "component": _str_enum("scheduler", "kv_cache", "rdma", "drafter", "gateway"),
                "page_oncall": {"type": "boolean"},
                "summary": {"type": "string"},
            }),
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
                "with canary, 25%, and 100% traffic stages, 2 concise health checks per stage, and "
                "2 required approvals. Return ONLY JSON matching the schema."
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
            response_format={"type": "json_schema", "json_schema": _STRICT_SCHEMAS["code_review_findings"]},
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
            response_format={"type": "json_schema", "json_schema": _STRICT_SCHEMAS["api_contract_audit"]},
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
    for suite_name, cases in suites.items():
        for case in cases:
            if case.response_format is not None:
                validate_strict_json_schema(
                    case.response_format["json_schema"]["schema"], f"{suite_name}.{case.case_id}"
                )
            if case.tools is not None:
                for tool in case.tools:
                    fn = tool["function"]
                    validate_strict_json_schema(fn["parameters"], f"{suite_name}.{fn['name']}")
    return suites


def lookup_case_definition(suite: str, base_case_id: str) -> PromptCase | None:
    for case in build_suites().get(suite, ()):
        if case.case_id == base_case_id:
            return case
    return None


def validate_case_output(
    case: PromptCase,
    content: str,
    tool_calls: list[dict[str, Any]],
) -> tuple[bool | None, bool, str | None]:
    """Validate response content/tool_calls against the case's exact strict schema."""
    if case.response_format is not None:
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            return False, False, f"invalid JSON response: {exc}"
        try:
            validate_json_against_schema(parsed, case.response_format["json_schema"]["schema"], "$")
        except ValueError as exc:
            return True, False, f"JSON schema violation: {exc}"
        return True, True, None

    if case.tools is not None:
        tools_by_name = {t["function"]["name"]: t["function"]["parameters"] for t in case.tools}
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
                    validate_json_against_schema(parsed_args, tools_by_name[name], f"tool_calls[{idx}].arguments")
                except ValueError as exc:
                    return True, False, f"tool_calls[{idx}]({name}) schema violation: {exc}"
            return True, True, None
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
    """Expand a suite so concurrency C holds >= C requests in flight."""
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
    # Upper bound on remaining emitted tokens (counts bonus token; max accepted drafts <= max(0, cap - 1)).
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
    neural_tokens: tuple[int, ...] | None = None
    committed_tokens: tuple[int, ...] | None = None
    round_cycle_ms: float | None = None
    round_verify_ms: float | None = None
    round_rows: int | None = None
    round_seqs: int | None = None

    @property
    def request_id(self) -> int:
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
    families: list[str]
    engine_to_http_id: dict[int, str]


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
    """Strictly parse post-shutdown CuteAFD `SPECULATION_TRACE` JSONL lines."""
    raw_members: list[ConstrainedMemberRecord] = []
    raw_timings: list[dict[str, Any]] = []
    cycle_by_eid: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    draft_timing_by_eid: dict[int, list[tuple[float, float | None, int | None]]] = collections.defaultdict(list)
    constrained_round_records = 0
    draft_round_records = 0
    families_seen: set[str] = set()
    engine_to_http_id: dict[int, str] = {}

    for line_no, raw_line in enumerate(lines, start=1):
        if not raw_line or not raw_line.strip():
            continue
        obj = _parse_json_object_from_line(raw_line, line_no)
        rec_type = obj.get("type")

        if rec_type == "constrained_round":
            reqs = obj.get("requests")
            if not isinstance(reqs, list):
                raise TraceDataError(f"line {line_no}: constrained_round missing list 'requests'")
            family_raw = obj.get("family")
            if not isinstance(family_raw, str) or not family_raw.strip():
                raise TraceDataError(f"line {line_no}: constrained_round missing non-empty string 'family'")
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
                parsed_batch_kinds.append(_require_enum(req, "grammar_kind", VALID_GRAMMAR_KINDS, ctx))
            batch_constrained_seqs = sum(1 for k in parsed_batch_kinds if k != "none")

            for idx, req in enumerate(reqs):
                ctx = f"line {line_no} constrained_round.requests[{idx}]"
                for required_key in REQUIRED_MEMBER_FIELDS:
                    if required_key not in req:
                        raise TraceDataError(f"{ctx}: missing required field {required_key!r}")
                engine_id = _require_nonneg_int(req, "id", ctx)
                gkind = _require_enum(req, "grammar_kind", VALID_GRAMMAR_KINDS, ctx)
                stop_ids_raw = req["stop_ids"]
                if not isinstance(stop_ids_raw, list) or not all(_is_strict_int(t) and t >= 0 for t in stop_ids_raw):
                    raise TraceDataError(f"{ctx}: 'stop_ids' must be a list of non-negative ints")
                trunc_at_raw = req["grammar_truncated_at"]
                if trunc_at_raw is None:
                    trunc_at = None
                elif _is_strict_int(trunc_at_raw) and trunc_at_raw >= 0:
                    trunc_at = int(trunc_at_raw)
                else:
                    raise TraceDataError(
                        f"{ctx}: 'grammar_truncated_at' must be null or non-negative int, got {trunc_at_raw!r}"
                    )

                direct_rid_raw = req.get("request_id")
                direct_rid: str | None = None
                if direct_rid_raw is not None:
                    if not isinstance(direct_rid_raw, str) or not direct_rid_raw.strip():
                        raise TraceDataError(f"{ctx}: optional 'request_id' must be non-empty string")
                    direct_rid = direct_rid_raw.strip()
                    prev = engine_to_http_id.get(engine_id)
                    if prev is not None and prev != direct_rid:
                        raise TraceDataError(
                            f"{ctx}: engine id {engine_id} mapped to conflicting request_ids {prev!r} vs {direct_rid!r}"
                        )
                    engine_to_http_id[engine_id] = direct_rid

                raw_members.append(
                    ConstrainedMemberRecord(
                        family=family,
                        lane=lane,
                        engine_request_id=engine_id,
                        http_request_id=direct_rid,
                        grammar_kind=gkind,
                        stop_ids=tuple(int(t) for t in stop_ids_raw),
                        min_tokens=_require_nonneg_int(req, "min_tokens", ctx),
                        ignore_eos=_require_bool(req, "ignore_eos", ctx),
                        remaining_capacity=_require_nonneg_int(req, "remaining_capacity", ctx),
                        in_reasoning=_require_bool(req, "in_reasoning", ctx),
                        phase=_require_enum(req, "phase", VALID_PHASES, ctx),
                        raw_draft_len=_require_nonneg_int(req, "raw_draft_len", ctx),
                        verified_draft_len=_require_nonneg_int(req, "verified_draft_len", ctx),
                        accepted_drafts=_require_nonneg_int(req, "accepted_drafts", ctx),
                        truncation_reason=_require_enum(req, "truncation_reason", VALID_TRUNCATION_REASONS, ctx),
                        grammar_truncated_at=trunc_at,
                        grammar_truncated_source=_require_enum(
                            req, "grammar_truncated_source", VALID_TRUNCATED_SOURCES, ctx
                        ),
                        all_masks_none=_require_bool(req, "all_masks_none", ctx),
                        forced_unaccepted_tokens=_require_nonneg_int(req, "forced_unaccepted_tokens", ctx),
                        batch_constrained_seqs=batch_constrained_seqs,
                        batch_total_seqs=batch_total_seqs,
                    )
                )

        elif rec_type == "draft_round":
            draft_round_records += 1
            reqs = obj.get("requests")
            eids: list[int] = []
            hids: list[str] = []
            draft_rows: int | None = None
            if isinstance(reqs, list):
                proposed_vals: list[int] = []
                all_proposed_valid = len(reqs) > 0
                for idx, r in enumerate(reqs):
                    if not isinstance(r, dict):
                        all_proposed_valid = False
                        continue
                    eid = r.get("id")
                    rid = r.get("request_id")
                    prop = r.get("proposed")
                    if _is_strict_int(prop) and int(prop) >= 0:
                        proposed_vals.append(int(prop))
                    else:
                        all_proposed_valid = False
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
                if all_proposed_valid:
                    draft_rows = sum(1 + p for p in proposed_vals)
            round_us = obj.get("round_us")
            if _is_strict_number(round_us) and round_us > 0:
                draft_us = obj.get("draft_us")
                verify_us = obj.get("verify_us")
                round_ms_f = float(round_us) / 1000.0
                verify_ms_f = float(verify_us) / 1000.0 if _is_strict_number(verify_us) else None
                seqs_i = len(reqs) if isinstance(reqs, list) else None
                for eid in eids:
                    draft_timing_by_eid[eid].append((round_ms_f, verify_ms_f, seqs_i))
                raw_timings.append(
                    {
                        "source": "draft_round",
                        "round_ms": round_ms_f,
                        "draft_ms": float(draft_us) / 1000.0 if _is_strict_number(draft_us) else None,
                        "verify_ms": verify_ms_f,
                        "seqs": seqs_i,
                        "rows": None,
                        "draft_rows": draft_rows,
                        "engine_request_ids": tuple(eids),
                        "http_request_ids": tuple(hids),
                    }
                )

        elif _is_strict_number(obj.get("cycle_ms")) and float(obj["cycle_ms"]) > 0:
            ids_raw = obj.get("ids") or obj.get("request_ids") or []
            eids = [int(i) for i in ids_raw if _is_strict_int(i) and i >= 0]
            hids = [str(i).strip() for i in ids_raw if isinstance(i, str) and i.strip()]
            cyc_ms = float(obj["cycle_ms"])
            ver_ms = float(obj["verify_ms"]) if _is_strict_number(obj.get("verify_ms")) else None
            drf_ms = float(obj["draft_ms"]) if _is_strict_number(obj.get("draft_ms")) else None
            seqs_val = int(obj["seqs"]) if _is_strict_int(obj.get("seqs")) else None
            rows_val = int(obj["rows"]) if _is_strict_int(obj.get("rows")) else None
            raw_timings.append(
                {
                    "source": "cycle",
                    "round_ms": cyc_ms,
                    "draft_ms": drf_ms,
                    "verify_ms": ver_ms,
                    "seqs": seqs_val,
                    "rows": rows_val,
                    "draft_rows": None,
                    "engine_request_ids": tuple(eids),
                    "http_request_ids": tuple(hids),
                }
            )
            neural_raw = obj.get("neural_tokens")
            committed_raw = obj.get("committed_tokens")
            if eids and isinstance(ids_raw, list) and len(eids) == len(ids_raw):
                has_nt = isinstance(neural_raw, list) and len(neural_raw) == len(eids)
                has_ct = isinstance(committed_raw, list) and len(committed_raw) == len(eids)
                for idx_e, eid in enumerate(eids):
                    nt_tuple: tuple[int, ...] | None = None
                    ct_tuple: tuple[int, ...] | None = None
                    if has_nt:
                        if neural_raw[idx_e] is None:
                            nt_tuple = ()
                        elif isinstance(neural_raw[idx_e], list) and all(_is_strict_int(t) for t in neural_raw[idx_e]):
                            nt_tuple = tuple(int(t) for t in neural_raw[idx_e])
                    if has_ct and isinstance(committed_raw[idx_e], list) and all(_is_strict_int(t) for t in committed_raw[idx_e]):
                        ct_tuple = tuple(int(t) for t in committed_raw[idx_e])
                    cycle_by_eid[eid].append(
                        {
                            "neural_tokens": nt_tuple,
                            "committed_tokens": ct_tuple,
                            "round_cycle_ms": cyc_ms,
                            "round_verify_ms": ver_ms,
                            "round_rows": rows_val,
                            "round_seqs": seqs_val,
                        }
                    )

        elif rec_type is None and isinstance(obj.get("committed_tokens"), list):
            # Custom-loop families (`glm5`, `glm5_flash`, `mimo_v2`) emit a raw
            # per-round token record without `cycle_ms` (round timings & verified
            # `proposed` row counts live on each `draft_round`). Join its
            # `neural_tokens`/`committed_tokens` per request for direct trace
            # replay without ever cross-round backfilling `raw_timings`.
            ids_raw = obj.get("ids") if isinstance(obj.get("ids"), list) else obj.get("request_ids")
            if isinstance(ids_raw, list):
                eids = [int(i) for i in ids_raw if _is_strict_int(i) and i >= 0]
                if eids and len(eids) == len(ids_raw):
                    seqs_val = len(eids)
                    rows_val: int | None = None
                    if _is_strict_int(obj.get("rows")) and int(obj["rows"]) > 0:
                        rows_val = int(obj["rows"])
                    elif (
                        isinstance(obj.get("lengths"), list)
                        and len(obj["lengths"]) == len(eids)
                        and all(_is_strict_int(v) and v >= 0 for v in obj["lengths"])
                    ):
                        rows_val = sum(1 + int(v) for v in obj["lengths"])
                    neural_raw = obj.get("neural_tokens")
                    committed_raw = obj.get("committed_tokens")
                    has_nt = isinstance(neural_raw, list) and len(neural_raw) == len(eids)
                    has_ct = isinstance(committed_raw, list) and len(committed_raw) == len(eids)
                    for idx_e, eid in enumerate(eids):
                        nt_tuple = None
                        ct_tuple = None
                        if has_nt:
                            if neural_raw[idx_e] is None:
                                nt_tuple = ()
                            elif isinstance(neural_raw[idx_e], list) and all(_is_strict_int(t) for t in neural_raw[idx_e]):
                                nt_tuple = tuple(int(t) for t in neural_raw[idx_e])
                        if has_ct and isinstance(committed_raw[idx_e], list) and all(_is_strict_int(t) for t in committed_raw[idx_e]):
                            ct_tuple = tuple(int(t) for t in committed_raw[idx_e])
                        cycle_by_eid[eid].append(
                            {
                                "neural_tokens": nt_tuple,
                                "committed_tokens": ct_tuple,
                                "round_cycle_ms": None,
                                "round_verify_ms": None,
                                "round_rows": rows_val,
                                "round_seqs": seqs_val,
                            }
                        )

    member_count_by_eid: dict[int, int] = collections.Counter(m.engine_request_id for m in raw_members)
    cycle_cursor_by_eid: dict[int, int] = collections.defaultdict(int)
    draft_cursor_by_eid: dict[int, int] = collections.defaultdict(int)
    members: list[ConstrainedMemberRecord] = []
    for m in raw_members:
        eid = m.engine_request_id
        updates: dict[str, Any] = {}
        if m.http_request_id is None:
            mapped_hid = engine_to_http_id.get(eid)
            if mapped_hid is not None:
                updates["http_request_id"] = mapped_hid

        dr_list = draft_timing_by_eid.get(eid)
        dr_timing: tuple[float, float | None, int | None] | None = None
        if dr_list is not None and len(dr_list) == member_count_by_eid[eid]:
            d_idx = draft_cursor_by_eid[eid]
            draft_cursor_by_eid[eid] = d_idx + 1
            dr_timing = dr_list[d_idx]

        cyc_list = cycle_by_eid.get(eid)
        if cyc_list is not None and len(cyc_list) == member_count_by_eid[eid]:
            c_idx = cycle_cursor_by_eid[eid]
            cycle_cursor_by_eid[eid] = c_idx + 1
            cyc_entry = dict(cyc_list[c_idx])
            if dr_timing is not None:
                r_ms, v_ms, s_i = dr_timing
                if cyc_entry.get("round_cycle_ms") is None:
                    cyc_entry["round_cycle_ms"] = r_ms
                if cyc_entry.get("round_verify_ms") is None:
                    cyc_entry["round_verify_ms"] = v_ms
                if cyc_entry.get("round_seqs") is None:
                    cyc_entry["round_seqs"] = s_i
            updates.update(cyc_entry)
        elif dr_timing is not None:
            r_ms, v_ms, s_i = dr_timing
            updates["round_cycle_ms"] = r_ms
            updates["round_verify_ms"] = v_ms
            updates["round_seqs"] = s_i

        members.append(dataclasses.replace(m, **updates) if updates else m)

    has_cycle_rows = any(t["source"] == "cycle" and t["rows"] is not None for t in raw_timings)
    timings: list[RoundTimingSample] = []
    for t in raw_timings:
        hids_set = list(dict.fromkeys(t["http_request_ids"]))
        for eid in t["engine_request_ids"]:
            mapped = engine_to_http_id.get(eid)
            if mapped and mapped not in hids_set:
                hids_set.append(mapped)
        resolved_rows = t["rows"] if has_cycle_rows else (t["rows"] if t["rows"] is not None else t["draft_rows"])
        timings.append(
            RoundTimingSample(
                round_ms=t["round_ms"],
                draft_ms=t["draft_ms"],
                verify_ms=t["verify_ms"],
                seqs=t["seqs"],
                rows=resolved_rows,
                engine_request_ids=t["engine_request_ids"],
                http_request_ids=tuple(hids_set),
            )
        )

    return ParsedTrace(
        members=members,
        timings=timings,
        constrained_round_records=constrained_round_records,
        draft_round_records=draft_round_records,
        families=sorted(families_seen),
        engine_to_http_id=engine_to_http_id,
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
    return parse_trace_lines(raw.decode("utf-8", errors="strict").splitlines())


def slice_trace_by_run_report(
    parsed: ParsedTrace,
    run_meta: dict[str, Any],
) -> tuple[dict[str, ParsedTrace], dict[str, bool], list[str]]:
    """Assign post-shutdown trace rounds strictly by `request_id` and verify cycle completeness.

    Fails closed (`NO_DATA`) if:
      - Any constrained request hit `finish_reason == "length"`.
      - Any timed request lacks `request_id` or `usage.speculation.cycles`.
      - Any timed request's `constrained_round` trace count disagrees with
        `usage.speculation.cycles` (catches line-boundary trace truncation).
      - Any `constrained_round` record lacks a resolvable `http_request_id`.
      - Observed `grammar_kind` mismatches `expected_grammar_kind`.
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
    rounds_by_rid: dict[str, int] = collections.defaultdict(int)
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
        rounds_by_rid[hid] += 1
        grammar_kinds_by_rid[hid].add(m.grammar_kind)

    if unresolved_members > 0:
        reasons.append(
            f"{unresolved_members} constrained_round member records lacked a resolvable "
            "request_id (missing draft_round id->request_id mapping)"
        )

    # IMPORTANT 2: Compare per-request trace rounds against usage.speculation.cycles.
    for rid, case in rid_to_case.items():
        sname = rid_to_slice[rid]
        cid = case.get("case_id")
        observed = rounds_by_rid.get(rid, 0)
        su = case.get("speculation_usage")
        if not isinstance(su, dict) or not _is_strict_int(su.get("cycles")) or int(su["cycles"]) < 0:
            reasons.append(
                f"request_id {rid} ({sname}/{cid}) is missing integer usage.speculation.cycles "
                "(cannot verify trace completeness)"
            )
            continue
        expected_cycles = int(su["cycles"])
        if observed != expected_cycles:
            reasons.append(
                f"request_id {rid} ({sname}/{cid}): trace recorded {observed} constrained_round "
                f"entries != usage.speculation.cycles={expected_cycles} (trace truncated or incomplete)"
            )
            continue
        if observed > 0:
            expected_kind = str(case.get("expected_grammar_kind") or "none")
            seen_kinds = grammar_kinds_by_rid.get(rid, set())
            if expected_kind != "none" and expected_kind not in seen_kinds:
                reasons.append(
                    f"request_id {rid} ({sname}/{cid}) expected grammar_kind={expected_kind!r}, "
                    f"but trace recorded {sorted(seen_kinds)!r}"
                )
            if expected_kind == "none" and any(k != "none" for k in seen_kinds):
                reasons.append(
                    f"request_id {rid} ({sname}/{cid}) expected unconstrained grammar_kind='none', "
                    f"but trace recorded {sorted(seen_kinds)!r}"
                )

    for sample in parsed.timings:
        touched_slices = {rid_to_slice[hid] for hid in sample.http_request_ids if hid in rid_to_slice}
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
            families=sorted({m.family for m in mems}),
            engine_to_http_id=parsed.engine_to_http_id,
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
    violation_at0_neural = [r for r in violation_at0 if r.grammar_truncated_source == "neural"]
    violation_at0_copy = [r for r in violation_at0 if r.grammar_truncated_source == "copy"]
    violation_later = [r for r in violations if r.grammar_truncated_at is None or r.grammar_truncated_at > 0]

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
            sorted(hist.items(), key=lambda kv: (kv[0] == "null", int(kv[0]) if kv[0].isdigit() else 999999))
        ),
        "all_masks_none_rounds": all_masks_none_count,
        "all_masks_none_rate": (all_masks_none_count / rounds) if rounds else 0.0,
        "forced_unaccepted_tokens": forced_unaccepted,
        "forced_unaccepted_rate": (forced_unaccepted / emitted) if emitted else 0.0,
        "forced_on_violation_rounds": violation_with_forced,
        "forced_on_violation_rate": (violation_with_forced / len(violations)) if violations else 0.0,
    }


def _request_key(r: ConstrainedMemberRecord) -> str:
    return f"http:{r.http_request_id}" if r.http_request_id else f"eng:{r.family}:{r.engine_request_id}"


def _estimate_per_row_slope_ms(timings: list[RoundTimingSample]) -> dict[str, Any]:
    """Estimate marginal per-verified-row round/verify time slope (ms/row) via within-`seqs` OLS."""
    by_seqs: dict[int, list[tuple[int, float, float | None]]] = collections.defaultdict(list)
    for t in timings:
        if t.rows is not None and t.rows > 0 and t.round_ms > 0:
            s = int(t.seqs) if t.seqs is not None and t.seqs > 0 else 1
            v = t.verify_ms if t.verify_ms is not None and t.verify_ms > 0 else None
            by_seqs[s].append((int(t.rows), float(t.round_ms), v))

    if not by_seqs:
        return {
            "available": False,
            "samples": 0,
            "seqs_used": None,
            "cycle_slope_ms_per_row": None,
            "verify_slope_ms_per_row": None,
            "cycle_intercept_ms": None,
            "rows1_cycle_ms": None,
        }

    # Prefer C1 (`seqs == 1`) when it has >= 2 distinct row counts; else pool demeaned across seqs groups.
    c1_pts = by_seqs.get(1, [])
    if len({r for r, _, _ in c1_pts}) >= 2:
        groups = {1: c1_pts}
        seqs_used: Any = 1
    else:
        groups = {s: pts for s, pts in by_seqs.items() if len({r for r, _, _ in pts}) >= 2}
        seqs_used = sorted(groups.keys()) if groups else None

    if not groups:
        return {
            "available": False,
            "samples": sum(len(pts) for pts in by_seqs.values()),
            "seqs_used": None,
            "cycle_slope_ms_per_row": None,
            "verify_slope_ms_per_row": None,
            "cycle_intercept_ms": None,
            "rows1_cycle_ms": None,
        }

    num_c = den_c = 0.0
    num_v = den_v = 0.0
    total_n = 0
    for pts in groups.values():
        n = len(pts)
        total_n += n
        mr = sum(r for r, _, _ in pts) / n
        mc = sum(c for _, c, _ in pts) / n
        for r, c, _ in pts:
            dr = r - mr
            num_c += dr * (c - mc)
            den_c += dr * dr
        v_pts = [(r, v) for r, _, v in pts if v is not None]
        if len({r for r, _ in v_pts}) >= 2:
            mv_r = sum(r for r, _ in v_pts) / len(v_pts)
            mv_y = sum(v for _, v in v_pts) / len(v_pts)
            for r, v in v_pts:
                dr = r - mv_r
                num_v += dr * (v - mv_y)
                den_v += dr * dr

    cycle_slope = max(0.0, num_c / den_c) if den_c > 0.0 else 0.0
    verify_slope = max(0.0, num_v / den_v) if den_v > 0.0 else None
    cycle_intercept: float | None = None
    rows1_cycle_ms: float | None = None
    if 1 in groups:
        pts1 = groups[1]
        mr1 = sum(r for r, _, _ in pts1) / len(pts1)
        mc1 = sum(c for _, c, _ in pts1) / len(pts1)
        cycle_intercept = mc1 - cycle_slope * mr1
        r1_samples = [c for r, c, _ in pts1 if r == 1]
        rows1_cycle_ms = (sum(r1_samples) / len(r1_samples)) if r1_samples else (cycle_intercept + cycle_slope)

    return {
        "available": True,
        "samples": total_n,
        "seqs_used": seqs_used,
        "cycle_slope_ms_per_row": cycle_slope,
        "verify_slope_ms_per_row": verify_slope,
        "cycle_intercept_ms": cycle_intercept,
        "rows1_cycle_ms": rows1_cycle_ms,
    }


def _compute_phase_credit(
    phase_name: str,
    phase_recs: list[ConstrainedMemberRecord],
    *,
    min_uncut_rounds: int = DEFAULT_MIN_UNCUT_ROUNDS,
    min_uncut_per_case: int = DEFAULT_MIN_UNCUT_PER_CASE,
    max_single_case_uncut_share: float = DEFAULT_MAX_SINGLE_CASE_UNCUT_SHARE,
) -> dict[str, Any]:
    """Compute Phase 2b uncut-mean model estimate AND true `raw_draft_len` upper bound.

    Credits ONLY rounds with `truncation_reason == "grammar_violation"`,
    `grammar_truncated_at == 0`, AND `grammar_truncated_source == "neural"`.
    Bounds every credited round by `max(0, remaining_capacity - 1)` and `raw_draft_len`.
    Guards the uncut-mean comparator against sparse or single-case-concentrated uncut rounds.
    """
    all_req_keys = {_request_key(r) for r in phase_recs}
    total_requests = len(all_req_keys)

    uncut = [
        r for r in phase_recs
        if r.truncation_reason == "none" and r.grammar_truncated_at is None and r.verified_draft_len > 0
    ]
    uncut_zero_draft = [
        r for r in phase_recs
        if r.truncation_reason == "none" and r.grammar_truncated_at is None and r.verified_draft_len == 0
    ]
    per_req_uncut: dict[str, list[int]] = collections.defaultdict(list)
    for r in uncut:
        per_req_uncut[_request_key(r)].append(r.accepted_drafts)
    # Require >= min_uncut_per_case uncut rounds in a request before using its request-local mean
    # (prevents a single lucky 7/7 uncut round from extrapolating across every violation in that case).
    req_comparator = {
        rk: (sum(vals) / len(vals))
        for rk, vals in per_req_uncut.items()
        if len(vals) >= min_uncut_per_case
    }
    workload_comparator = (sum(r.accepted_drafts for r in uncut) / len(uncut)) if uncut else None

    uncut_count = len(uncut)
    cases_with_any_uncut = len(per_req_uncut)
    cases_with_min_uncut = sum(1 for vals in per_req_uncut.values() if len(vals) >= min_uncut_per_case)
    max_case_uncut = max((len(vals) for vals in per_req_uncut.values()), default=0)
    max_case_uncut_share = (max_case_uncut / uncut_count) if uncut_count > 0 else 1.0
    min_required_cases = min(2, total_requests) if total_requests >= 2 else 1

    uncut_guard_reasons: list[str] = []
    if uncut_count < min_uncut_rounds:
        uncut_guard_reasons.append(
            f"only {uncut_count} uncut {phase_name} rounds (< min_uncut_rounds={min_uncut_rounds})"
        )
    if total_requests >= 2:
        if cases_with_min_uncut < min_required_cases:
            uncut_guard_reasons.append(
                f"only {cases_with_min_uncut}/{total_requests} cases have >= {min_uncut_per_case} uncut rounds "
                f"(need >= {min_required_cases} cases for spread)"
            )
        if uncut_count > 0 and max_case_uncut_share > max_single_case_uncut_share:
            uncut_guard_reasons.append(
                f"single case holds {max_case_uncut}/{uncut_count} ({100.0 * max_case_uncut_share:.1f}%) "
                f"of uncut rounds (> {100.0 * max_single_case_uncut_share:.0f}% spread limit)"
            )
    uncut_sample_sufficient = len(uncut_guard_reasons) == 0

    violations = [r for r in phase_recs if r.truncation_reason == "grammar_violation"]
    eligible = [
        r for r in violations
        if r.grammar_truncated_at == 0 and r.grammar_truncated_source == "neural"
    ]
    excluded_at0_copy = sum(1 for r in violations if r.grammar_truncated_at == 0 and r.grammar_truncated_source == "copy")
    excluded_at0_other = sum(
        1 for r in violations
        if r.grammar_truncated_at == 0 and r.grammar_truncated_source not in ("neural", "copy")
    )
    excluded_later_neural = sum(
        1 for r in violations
        if (r.grammar_truncated_at is None or r.grammar_truncated_at > 0) and r.grammar_truncated_source == "neural"
    )
    excluded_later_copy = sum(
        1 for r in violations
        if (r.grammar_truncated_at is None or r.grammar_truncated_at > 0) and r.grammar_truncated_source == "copy"
    )
    excluded_later_other = (
        len(violations) - len(eligible) - excluded_at0_copy - excluded_at0_other
        - excluded_later_neural - excluded_later_copy
    )

    used_req = used_wk = used_fallback = 0
    cap_clamped = ub_cap_clamped = 0
    unbounded_est = bounded_est = raw_ub = 0.0

    for r in eligible:
        rk = _request_key(r)
        if rk in req_comparator:
            comp_mean = req_comparator[rk]
            used_req += 1
        elif workload_comparator is not None:
            comp_mean = workload_comparator
            used_wk += 1
        else:
            comp_mean = float(r.raw_draft_len)
            used_fallback += 1

        feasible_cap = float(max(0, r.remaining_capacity - 1))
        raw_cap = float(r.raw_draft_len)
        acc = float(r.accepted_drafts)

        raw_est = max(0.0, min(comp_mean, raw_cap) - acc)
        b_est = max(0.0, max(acc, min(comp_mean, raw_cap, feasible_cap)) - acc)
        if b_est + 1e-12 < raw_est:
            cap_clamped += 1
        unbounded_est += raw_est
        bounded_est += b_est

        raw_ub_r = max(0.0, raw_cap - acc)
        b_ub = max(0.0, max(acc, min(raw_cap, feasible_cap)) - acc)
        if b_ub + 1e-12 < raw_ub_r:
            ub_cap_clamped += 1
        raw_ub += b_ub

    if not eligible:
        comp_status = "no_eligible_misses"
    elif not uncut_sample_sufficient:
        comp_status = "insufficient_uncut_samples_undecided"
    elif used_fallback > 0:
        comp_status = "missing_comparator_raw_draft_len_fallback"
    elif used_wk > 0 and used_req == 0:
        comp_status = "workload_uncut_mean_estimate"
    elif used_wk > 0:
        comp_status = "mixed_request_and_workload_uncut_mean_estimate"
    else:
        comp_status = "request_uncut_mean_estimate"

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
            "status": comp_status,
            "uncut_active_rounds": uncut_count,
            "uncut_zero_draft_rounds": len(uncut_zero_draft),
            "total_requests": total_requests,
            "cases_with_any_uncut": cases_with_any_uncut,
            "cases_with_min_uncut": cases_with_min_uncut,
            "min_uncut_rounds_required": min_uncut_rounds,
            "min_uncut_per_case_required": min_uncut_per_case,
            "max_single_case_uncut_rounds": max_case_uncut,
            "max_single_case_uncut_share": max_case_uncut_share if uncut_count > 0 else None,
            "uncut_sample_sufficient": uncut_sample_sufficient,
            "uncut_sample_guard_reasons": uncut_guard_reasons,
            "workload_uncut_mean_accepted": workload_comparator,
            "eligible_using_request_comparator": used_req,
            "eligible_using_workload_comparator": used_wk,
            "eligible_using_missing_fallback": used_fallback,
            "note": (
                "Uncut mean acceptance is an uncut-mean model estimate, NOT a mathematical "
                "upper bound; requires >= min_uncut_rounds spread across cases to avoid "
                "extrapolating from a few easy rounds (otherwise UNDECIDED). The true upper "
                "bound is reported alongside from min(raw_draft_len, max(0, remaining_capacity - 1))."
            ),
        },
        "capacity_clamped_rounds": cap_clamped,
        "raw_draft_len_ub_capacity_clamped_rounds": ub_cap_clamped,
        "unbounded_estimated_credit_tokens": unbounded_est,
        "capacity_bounded_estimated_credit_tokens": bounded_est,
        "raw_draft_len_upper_bound_credit_tokens": raw_ub,
        "phase_only_estimated_token_gain": (bounded_est / phase_emitted) if phase_emitted else 0.0,
        "phase_only_raw_draft_len_upper_bound_gain": (raw_ub / phase_emitted) if phase_emitted else 0.0,
    }


def _compute_phase2b_trace_replay(
    constrained_recs: list[ConstrainedMemberRecord],
    *,
    effective_round_ms: float | None,
    round_ms_override: float | None,
    per_row_slope_ms: float | None,
    mask_overhead_us_per_req: float,
    concurrency_override: float | None,
) -> dict[str, Any]:
    """Direct step-0 sequential trace-replay estimator for Phase 2b.

    For each answer-phase `grammar_violation` at `grammar_truncated_at == 0` with
    `grammar_truncated_source == "neural"`:
      - Simulates correcting ONLY position 0 to the actual emitted token at that offset.
      - Keeps the remaining raw neural draft tokens `neural_tokens[1:use_len]` unchanged
        and compares them sequentially against the actual subsequent emitted tokens of the
        same request.
      - Advances the request's token cursor, skipping subsequent trace rounds whose entire
        emitted span was already consumed.
      - Accounts for the verify-time cost of the extra verified rows (`added_rows *
        per_row_slope_ms`) plus per-round GPU mask overhead (`mask_overhead_us_per_req`).

    Caveat: NOT a strict lower bound, because re-drafting after position-0 correction
    could accept more tokens than keeping the uncorrected raw draft tail.
    """
    caveat = (
        "Direct step-0 trace replay corrects only position 0, keeps the remaining raw drafts "
        "against actual subsequent emitted tokens, and charges extra verified rows plus GPU "
        "mask overhead. It is NOT a strict lower bound because re-drafting after position-0 "
        "correction could do better."
    )
    if not constrained_recs:
        return {"available": False, "reason": "no constrained rounds", "caveat": caveat}

    missing_committed = sum(1 for r in constrained_recs if r.committed_tokens is None)
    elig_recs = [
        r for r in constrained_recs
        if r.phase == "answer"
        and r.truncation_reason == "grammar_violation"
        and r.grammar_truncated_at == 0
        and r.grammar_truncated_source == "neural"
    ]
    missing_neural = sum(1 for r in elig_recs if r.neural_tokens is None)
    if missing_committed > 0 or missing_neural > 0:
        return {
            "available": False,
            "reason": (
                f"cycle token arrays unavailable (missing committed_tokens on {missing_committed} rounds, "
                f"neural_tokens on {missing_neural} eligible k=0 rounds)"
            ),
            "caveat": caveat,
        }

    by_req: dict[str, list[ConstrainedMemberRecord]] = collections.defaultdict(list)
    for r in constrained_recs:
        by_req[_request_key(r)].append(r)

    timing_available = (
        (round_ms_override is not None and round_ms_override > 0.0)
        or any(r.round_cycle_ms is not None and r.round_cycle_ms > 0.0 for r in constrained_recs)
        or (effective_round_ms is not None and effective_round_ms > 0.0)
    )
    slope_ms = float(per_row_slope_ms) if (timing_available and per_row_slope_ms is not None and per_row_slope_ms >= 0.0) else 0.0

    def _base_ms(rec: ConstrainedMemberRecord) -> float:
        if round_ms_override is not None and round_ms_override > 0.0:
            return float(round_ms_override)
        if rec.round_cycle_ms is not None and rec.round_cycle_ms > 0.0:
            return float(rec.round_cycle_ms)
        if effective_round_ms is not None and effective_round_ms > 0.0:
            return float(effective_round_ms)
        return 1.0

    def _mask_ovh_ms(rec: ConstrainedMemberRecord) -> float:
        if not timing_available:
            return 0.0
        conc = float(concurrency_override) if concurrency_override is not None else float(max(1, rec.batch_constrained_seqs))
        return (mask_overhead_us_per_req * conc) / 1000.0

    baseline_rounds = 0
    replay_rounds = 0
    baseline_emitted = 0
    eligible_total = 0
    replayed_eligible = 0
    skipped_rounds = 0
    extra_accepted_replayed = 0
    extra_verified_rows = 0
    baseline_total_ms = 0.0
    replay_total_ms = 0.0
    extra_verify_total_ms = 0.0
    mask_overhead_total_ms = 0.0

    for rounds in by_req.values():
        full_stream: list[int] = []
        round_offsets: list[int] = []
        for r in rounds:
            ct = r.committed_tokens or ()
            round_offsets.append(len(full_stream))
            full_stream.extend(ct)
            baseline_rounds += 1
            baseline_total_ms += _base_ms(r)
        baseline_emitted += len(full_stream)

        cursor = 0
        for idx, r in enumerate(rounds):
            ct = r.committed_tokens or ()
            off = round_offsets[idx]
            end = off + len(ct)
            is_elig = (
                r.phase == "answer"
                and r.truncation_reason == "grammar_violation"
                and r.grammar_truncated_at == 0
                and r.grammar_truncated_source == "neural"
            )
            if is_elig:
                eligible_total += 1
            if end <= cursor:
                skipped_rounds += 1
                continue
            b_ms = _base_ms(r)
            ovh_ms = _mask_ovh_ms(r)
            if off < cursor:
                replay_rounds += 1
                replay_total_ms += b_ms + ovh_ms
                mask_overhead_total_ms += ovh_ms
                cursor = end
                continue

            if is_elig:
                cap = max(0, r.remaining_capacity - 1)
                use_len = min(r.raw_draft_len, cap)
                if use_len > 0:
                    replayed_eligible += 1
                    nt = r.neural_tokens or ()
                    tail_matches = 0
                    for k in range(1, min(use_len, len(nt))):
                        if off + k < len(full_stream) and nt[k] == full_stream[off + k]:
                            tail_matches += 1
                        else:
                            break
                    accepted_here = min(use_len, 1 + tail_matches)
                    emitted_here = min(len(full_stream) - off, 1 + accepted_here)
                    extra_accepted_replayed += max(0, emitted_here - len(ct))
                    added_rows = max(0, use_len - r.verified_draft_len)
                    extra_verified_rows += added_rows
                    v_ms = added_rows * slope_ms
                    extra_verify_total_ms += v_ms
                    mask_overhead_total_ms += ovh_ms
                    replay_rounds += 1
                    replay_total_ms += b_ms + v_ms + ovh_ms
                    cursor = off + emitted_here
                    continue

            replay_rounds += 1
            replay_total_ms += b_ms + ovh_ms
            mask_overhead_total_ms += ovh_ms
            cursor = end

    base_tpr = (baseline_emitted / baseline_rounds) if baseline_rounds else 0.0
    rep_tpr = (baseline_emitted / replay_rounds) if replay_rounds else 0.0
    tpr_gain = ((rep_tpr / base_tpr) - 1.0) if base_tpr > 0.0 else 0.0
    time_gain = ((baseline_total_ms / replay_total_ms) - 1.0) if replay_total_ms > 0.0 else 0.0
    time_saved = (1.0 - (replay_total_ms / baseline_total_ms)) if baseline_total_ms > 0.0 else 0.0

    return {
        "available": True,
        "timing_available": timing_available,
        "per_row_slope_ms": slope_ms if timing_available else None,
        "baseline_rounds": baseline_rounds,
        "replay_rounds": replay_rounds,
        "rounds_saved": baseline_rounds - replay_rounds,
        "skipped_rounds": skipped_rounds,
        "baseline_emitted_tokens": baseline_emitted,
        "eligible_at0_neural_rounds": eligible_total,
        "replayed_at0_neural_rounds": replayed_eligible,
        "extra_accepted_tokens_replayed": extra_accepted_replayed,
        "extra_verified_rows": extra_verified_rows,
        "baseline_tokens_per_round": base_tpr,
        "replay_tokens_per_round": rep_tpr,
        "tokens_per_round_gain": tpr_gain,
        "tokens_per_round_gain_pct": 100.0 * tpr_gain,
        "baseline_total_ms": baseline_total_ms if timing_available else None,
        "replay_total_ms": replay_total_ms if timing_available else None,
        "extra_verify_total_ms": extra_verify_total_ms if timing_available else None,
        "mask_overhead_total_ms": mask_overhead_total_ms if timing_available else None,
        "time_gain": time_gain,
        "time_gain_pct": 100.0 * time_gain,
        "time_saved": time_saved,
        "time_saved_pct": 100.0 * time_saved,
        "caveat": caveat,
    }


def _compute_phase2a_savings(
    constrained_recs: list[ConstrainedMemberRecord],
    *,
    effective_round_ms: float | None,
    round_ms_override: float | None,
    per_row_slope_ms: float | None,
) -> dict[str, Any]:
    """Compute honest Phase 2a (`popcount == 1` forced-token splicing) savings.

    A forced token saves ~1 token inside its round (not a whole decode step), and
    splicing it before verification costs an extra verified row. Reports:
      - `analytical_round_saving`: round-normalized saving `sum(f / (e + f)) / N`.
      - `analytical_time_saving`: round-normalized saving adjusted for extra verify-row slope.
      - `replay`: direct sequential trace replay (when cycle `committed_tokens` are present),
        accounting for cursor advancement into subsequent rounds and extra verified rows.
      - `estimated_saving`: primary honest saving used for the Phase 2a Go/No-Go verdict
        (`replay.time_gain` when replay is available, else `analytical_time_saving`).
    """
    n_rounds = len(constrained_recs)
    if n_rounds == 0:
        return {
            "basis": "analytical_round_normalized_saving",
            "estimated_saving": 0.0,
            "estimated_saving_pct": 0.0,
            "analytical_round_saving": 0.0,
            "analytical_time_saving": 0.0,
            "replay": {"available": False, "reason": "no constrained rounds"},
        }

    timing_available = (
        (round_ms_override is not None and round_ms_override > 0.0)
        or any(r.round_cycle_ms is not None and r.round_cycle_ms > 0.0 for r in constrained_recs)
        or (effective_round_ms is not None and effective_round_ms > 0.0)
    )
    slope_ms = float(per_row_slope_ms) if (timing_available and per_row_slope_ms is not None and per_row_slope_ms >= 0.0) else 0.0

    def _base_ms(rec: ConstrainedMemberRecord) -> float:
        if round_ms_override is not None and round_ms_override > 0.0:
            return float(round_ms_override)
        if rec.round_cycle_ms is not None and rec.round_cycle_ms > 0.0:
            return float(rec.round_cycle_ms)
        if effective_round_ms is not None and effective_round_ms > 0.0:
            return float(effective_round_ms)
        return 1.0

    round_frac_sum = 0.0
    total_base_ms = 0.0
    saved_ms_sum = 0.0
    for r in constrained_recs:
        e_r = 1 + r.accepted_drafts
        f_r = r.forced_unaccepted_tokens
        b_ms = _base_ms(r)
        total_base_ms += b_ms
        if f_r > 0:
            round_frac_sum += f_r / (e_r + f_r)
            saved_ms_sum += (f_r * b_ms - e_r * f_r * slope_ms) / (e_r + f_r)

    analytical_round_saving = round_frac_sum / n_rounds
    analytical_time_saving = (saved_ms_sum / total_base_ms) if (timing_available and total_base_ms > 0.0) else analytical_round_saving

    missing_committed = sum(1 for r in constrained_recs if r.committed_tokens is None)
    if missing_committed > 0:
        replay: dict[str, Any] = {
            "available": False,
            "reason": f"committed_tokens unavailable on {missing_committed} rounds",
        }
        return {
            "basis": "analytical_round_normalized_saving",
            "estimated_saving": analytical_time_saving,
            "estimated_saving_pct": 100.0 * analytical_time_saving,
            "analytical_round_saving": analytical_round_saving,
            "analytical_time_saving": analytical_time_saving,
            "replay": replay,
        }

    by_req: dict[str, list[ConstrainedMemberRecord]] = collections.defaultdict(list)
    for r in constrained_recs:
        by_req[_request_key(r)].append(r)

    baseline_rounds = replay_rounds = extra_rows = 0
    baseline_total_ms = replay_total_ms = 0.0

    for rounds in by_req.values():
        full_stream: list[int] = []
        round_offsets: list[int] = []
        for r in rounds:
            ct = r.committed_tokens or ()
            round_offsets.append(len(full_stream))
            full_stream.extend(ct)
            baseline_rounds += 1
            baseline_total_ms += _base_ms(r)

        cursor = 0
        for idx, r in enumerate(rounds):
            ct = r.committed_tokens or ()
            off = round_offsets[idx]
            end = off + len(ct)
            if end <= cursor:
                continue
            b_ms = _base_ms(r)
            if off < cursor:
                replay_rounds += 1
                replay_total_ms += b_ms
                cursor = end
                continue
            f_r = r.forced_unaccepted_tokens
            if f_r > 0:
                emitted_here = min(len(full_stream) - off, len(ct) + f_r)
                added = max(0, emitted_here - len(ct))
                extra_rows += added
                replay_rounds += 1
                replay_total_ms += b_ms + added * slope_ms
                cursor = off + emitted_here
            else:
                replay_rounds += 1
                replay_total_ms += b_ms
                cursor = end

    replay_time_gain = ((baseline_total_ms / replay_total_ms) - 1.0) if replay_total_ms > 0.0 else 0.0
    replay_time_saved = (1.0 - (replay_total_ms / baseline_total_ms)) if baseline_total_ms > 0.0 else 0.0
    replay = {
        "available": True,
        "timing_available": timing_available,
        "per_row_slope_ms": slope_ms if timing_available else None,
        "baseline_rounds": baseline_rounds,
        "replay_rounds": replay_rounds,
        "rounds_saved": baseline_rounds - replay_rounds,
        "extra_verified_rows": extra_rows,
        "time_gain": replay_time_gain,
        "time_gain_pct": 100.0 * replay_time_gain,
        "time_saved": replay_time_saved,
        "time_saved_pct": 100.0 * replay_time_saved,
    }
    return {
        "basis": "direct_trace_replay_time_gain",
        "estimated_saving": replay_time_gain,
        "estimated_saving_pct": 100.0 * replay_time_gain,
        "analytical_round_saving": analytical_round_saving,
        "analytical_time_saving": analytical_time_saving,
        "replay": replay,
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
    min_uncut_rounds: int = DEFAULT_MIN_UNCUT_ROUNDS,
    min_uncut_per_case: int = DEFAULT_MIN_UNCUT_PER_CASE,
    max_single_case_uncut_share: float = DEFAULT_MAX_SINGLE_CASE_UNCUT_SHARE,
    row_slope_ms_override: float | None = None,
    expect_constrained: bool | None = None,
) -> dict[str, Any]:
    """Compute Phase 0 metrics and Phase 2a / Phase 2b verdicts (including `NO_DATA` / `UNDECIDED`) for one slice."""
    if min_rounds_per_suite < 1:
        raise ValueError(f"min_rounds_per_suite must be >= 1, got {min_rounds_per_suite}")
    if min_uncut_rounds < 1:
        raise ValueError(f"min_uncut_rounds must be >= 1, got {min_uncut_rounds}")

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

    answer_credit = _compute_phase_credit(
        "answer",
        answer_recs,
        min_uncut_rounds=min_uncut_rounds,
        min_uncut_per_case=min_uncut_per_case,
        max_single_case_uncut_share=max_single_case_uncut_share,
    )
    reasoning_credit = _compute_phase_credit(
        "reasoning",
        reasoning_recs,
        min_uncut_rounds=min_uncut_rounds,
        min_uncut_per_case=min_uncut_per_case,
        max_single_case_uncut_share=max_single_case_uncut_share,
    )
    whole_req_emitted = constrained_summary["emitted_tokens"]

    gross_est = (
        (answer_credit["capacity_bounded_estimated_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    unbounded_est = (
        (answer_credit["unbounded_estimated_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    gross_ub = (
        (answer_credit["raw_draft_len_upper_bound_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )
    reasoning_only_est = (
        (reasoning_credit["capacity_bounded_estimated_credit_tokens"] / whole_req_emitted)
        if whole_req_emitted > 0
        else 0.0
    )

    measured_round_ms = (
        (sum(t.round_ms for t in parsed.timings) / len(parsed.timings)) if parsed.timings else None
    )
    effective_round_ms = round_ms_override if round_ms_override is not None else measured_round_ms
    slope_info = _estimate_per_row_slope_ms(parsed.timings)
    effective_row_slope_ms = (
        float(row_slope_ms_override)
        if row_slope_ms_override is not None
        else slope_info["cycle_slope_ms_per_row"]
    )
    if concurrency_override is not None:
        effective_concurrency = float(concurrency_override)
    elif constrained_recs:
        effective_concurrency = sum(r.batch_constrained_seqs for r in constrained_recs) / len(constrained_recs)
    else:
        effective_concurrency = 1.0

    estimated_mask_overhead_ms = (mask_overhead_us_per_req * effective_concurrency) / 1000.0
    if effective_round_ms is not None and effective_round_ms > 0.0:
        overhead_applied = True
        overhead_ratio = estimated_mask_overhead_ms / effective_round_ms
        net_est = (1.0 + gross_est) / (1.0 + overhead_ratio) - 1.0
        net_ub = (1.0 + gross_ub) / (1.0 + overhead_ratio) - 1.0
    else:
        overhead_applied = False
        overhead_ratio = None
        net_est = gross_est
        net_ub = gross_ub

    phase2b_replay = _compute_phase2b_trace_replay(
        constrained_recs,
        effective_round_ms=effective_round_ms,
        round_ms_override=round_ms_override,
        per_row_slope_ms=effective_row_slope_ms,
        mask_overhead_us_per_req=mask_overhead_us_per_req,
        concurrency_override=concurrency_override,
    )
    phase2a_savings = _compute_phase2a_savings(
        constrained_recs,
        effective_round_ms=effective_round_ms,
        round_ms_override=round_ms_override,
        per_row_slope_ms=effective_row_slope_ms,
    )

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
    if is_constrained_slice:
        if constrained_summary["rounds"] < min_rounds_per_suite:
            slice_no_data_reasons.append(
                f"constrained slice {name!r} has only {constrained_summary['rounds']} constrained rounds "
                f"(< min_rounds_per_suite={min_rounds_per_suite})"
            )
        # IMPORTANT 3: Require minimum answer-phase constrained rounds (reasoning-only cannot decide Phase 2b).
        if answer_summary["rounds"] < min_rounds_per_suite:
            slice_no_data_reasons.append(
                f"constrained slice {name!r} has only {answer_summary['rounds']} answer-phase rounds "
                f"(< min_rounds_per_suite={min_rounds_per_suite}; reasoning rounds alone cannot give a verdict)"
            )
        if whole_req_emitted <= 0 or answer_summary["emitted_tokens"] <= 0:
            slice_no_data_reasons.append(f"constrained slice {name!r} has 0 answer emitted tokens")

    phase2a_raw_rate = constrained_summary["forced_unaccepted_rate"]
    phase2a_est_saving = float(phase2a_savings["estimated_saving"])
    uncut_sufficient = bool(answer_credit["comparator"]["uncut_sample_sufficient"])
    eligible_k0 = int(answer_credit["eligible_at0_neural_rounds"])

    if slice_no_data_reasons:
        phase2a_verdict = "NO_DATA"
        uncut_mean_verdict = "NO_DATA"
        phase2b_verdict = "NO_DATA"
        phase2b_verdict_basis = "no_data"
    elif not is_constrained_slice:
        phase2a_verdict = "N/A_CONTROL"
        uncut_mean_verdict = "N/A_CONTROL"
        phase2b_verdict = "N/A_CONTROL"
        phase2b_verdict_basis = "unconstrained_control"
    else:
        phase2a_verdict = "GO" if phase2a_est_saving >= phase2a_threshold else "NO-GO"
        if eligible_k0 == 0:
            uncut_mean_verdict = "NO-GO"
        elif not uncut_sufficient:
            uncut_mean_verdict = "UNDECIDED"
        else:
            uncut_mean_verdict = "GO" if net_est >= phase2b_threshold else "NO-GO"

        if phase2b_replay["available"]:
            phase2b_verdict = "GO" if float(phase2b_replay["time_gain"]) >= phase2b_threshold else "NO-GO"
            phase2b_verdict_basis = "direct_trace_replay_time_gain"
        else:
            phase2b_verdict = uncut_mean_verdict
            phase2b_verdict_basis = "uncut_mean_estimate_fallback_no_cycle_tokens"

    return {
        "slice": name,
        "is_constrained_slice": is_constrained_slice,
        "min_rounds_per_suite": min_rounds_per_suite,
        "no_data_reasons": slice_no_data_reasons,
        "families": parsed.families,
        "constrained_round_records": parsed.constrained_round_records,
        "grammar_kind_counts": dict(collections.Counter(r.grammar_kind for r in all_recs)),
        "all_rounds": all_summary,
        "constrained": constrained_summary,
        "unconstrained": unconstrained_summary,
        "phases": {"reasoning": reasoning_summary, "answer": answer_summary},
        "timing": {
            "samples": len(parsed.timings),
            "measured_mean_round_ms": measured_round_ms,
            "effective_round_ms": effective_round_ms,
            "per_row_slope_ms": effective_row_slope_ms,
            "per_row_slope_detail": slope_info,
            "effective_constrained_concurrency": effective_concurrency,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
            "estimated_mask_overhead_ms": estimated_mask_overhead_ms,
            "overhead_applied": overhead_applied,
            "overhead_fraction_of_round": overhead_ratio,
        },
        "phase2a": {
            "verdict": phase2a_verdict,
            "threshold": phase2a_threshold,
            "saving_basis": phase2a_savings["basis"],
            "estimated_saving": phase2a_est_saving,
            "estimated_saving_pct": 100.0 * phase2a_est_saving,
            "analytical_round_saving": phase2a_savings["analytical_round_saving"],
            "analytical_time_saving": phase2a_savings["analytical_time_saving"],
            "replay": phase2a_savings["replay"],
            "whole_request_forced_unaccepted_tokens": constrained_summary["forced_unaccepted_tokens"],
            "whole_request_emitted_tokens": whole_req_emitted,
            "whole_request_forced_unaccepted_rate": phase2a_raw_rate,
            "reasoning_forced_unaccepted_tokens": reasoning_summary["forced_unaccepted_tokens"],
            "reasoning_forced_unaccepted_rate": reasoning_summary["forced_unaccepted_rate"],
            "answer_forced_unaccepted_tokens": answer_summary["forced_unaccepted_tokens"],
            "answer_forced_unaccepted_rate": answer_summary["forced_unaccepted_rate"],
            "forced_on_violation_rate": constrained_summary["forced_on_violation_rate"],
        },
        "phase2b": {
            "verdict": phase2b_verdict,
            "verdict_basis": phase2b_verdict_basis,
            "uncut_mean_verdict": uncut_mean_verdict,
            "threshold": phase2b_threshold,
            "credit_rule": (
                "Verdict is driven by direct step-0 trace replay time gain (correcting only "
                "position 0, matching kept raw drafts against subsequent emitted tokens, and "
                "charging extra verified rows + mask overhead) whenever cycle token arrays are "
                "present. Reports the guarded uncut-mean estimate (`UNDECIDED` unless >= 10 "
                "uncut rounds spread across cases) and true `raw_draft_len` upper bound alongside."
            ),
            "whole_request_emitted_tokens": whole_req_emitted,
            "replay": phase2b_replay,
            "gross_estimated_gain": gross_est,
            "gross_estimated_gain_pct": 100.0 * gross_est,
            "unbounded_estimated_gain": unbounded_est,
            "net_estimated_gain": net_est,
            "estimated_gain_pct": 100.0 * net_est,
            "gross_raw_draft_len_upper_bound": gross_ub,
            "gross_raw_draft_len_upper_bound_pct": 100.0 * gross_ub,
            "net_raw_draft_len_upper_bound": net_ub,
            "raw_draft_len_upper_bound_pct": 100.0 * net_ub,
            "overhead_applied": overhead_applied,
            "missing_answer_comparator": answer_credit["comparator"]["eligible_using_missing_fallback"] > 0,
            "answer_phase": answer_credit,
            "reasoning_phase": reasoning_credit,
            "reasoning_phase_estimated_gain_whole_request_fraction": reasoning_only_est,
        },
    }


def _format_power_limits_brief(plims: dict[str, dict[str, float]] | None) -> str:
    if not plims:
        return "unknown W"
    parts: list[str] = []
    for _, v in sorted(plims.items()):
        lo = float(v["min_w"])
        hi = float(v["max_w"])
        if abs(hi - lo) < 0.5:
            parts.append(f"{lo:.0f}W")
        else:
            parts.append(f"{lo:.0f}-{hi:.0f}W")
    return "/".join(parts)


def build_rough_speed_comparison(
    reference_meta: dict[str, Any] | None,
    candidate_meta: dict[str, Any] | None,
    *,
    candidate_traced: bool = True,
    reference_traced: bool = False,
) -> dict[str, Any] | None:
    """Build an explicit non-matched ON vs OFF throughput/power-limit context block."""
    if not isinstance(reference_meta, dict) or not isinstance(candidate_meta, dict):
        return None
    on_tps = candidate_meta.get("overall_delivered_tok_s")
    off_tps = reference_meta.get("overall_delivered_tok_s")
    on_plims = candidate_meta.get("gpu_power_limits_w") or {}
    off_plims = reference_meta.get("gpu_power_limits_w") or {}
    if not _is_strict_number(on_tps) and not _is_strict_number(off_tps) and not on_plims and not off_plims:
        return None

    on_tps_f = float(on_tps) if _is_strict_number(on_tps) else None
    off_tps_f = float(off_tps) if _is_strict_number(off_tps) else None
    ratio = (on_tps_f / off_tps_f) if (on_tps_f is not None and off_tps_f is not None and off_tps_f > 0.0) else None

    on_p_str = _format_power_limits_brief(on_plims)
    off_p_str = _format_power_limits_brief(off_plims)
    power_varies_or_differs = False
    if on_plims or off_plims:
        if on_p_str != off_p_str:
            power_varies_or_differs = True
        for pl in (on_plims, off_plims):
            for v in pl.values():
                if abs(float(v["max_w"]) - float(v["min_w"])) >= 0.5:
                    power_varies_or_differs = True

    trace_differs = bool(candidate_traced) != bool(reference_traced)
    on_label = "traced" if candidate_traced else "untraced"
    off_label = "traced" if reference_traced else "untraced"
    on_tps_s = f" ({on_tps_f:.1f} tok/s)" if on_tps_f is not None else ""
    off_tps_s = f" ({off_tps_f:.1f} tok/s)" if off_tps_f is not None else ""
    ratio_s = f" [{ratio:.2f}x]" if ratio is not None else ""

    reasons: list[str] = []
    if trace_differs:
        reasons.append("trace state differs")
    if power_varies_or_differs:
        reasons.append("GPU power limit differs/varies")
    reason_clause = f" ({'; '.join(reasons)})" if reasons else ""
    summary = (
        f"ON {on_label} @ {on_p_str}{on_tps_s} vs OFF {off_label} @ {off_p_str}{off_tps_s}{ratio_s} "
        f"— rough figure only, not a matched speed A/B{reason_clause}"
    )

    return {
        "on_delivered_tok_s": on_tps_f,
        "off_delivered_tok_s": off_tps_f,
        "ratio": ratio,
        "on_traced": bool(candidate_traced),
        "off_traced": bool(reference_traced),
        "on_power_limits_w": on_plims,
        "off_power_limits_w": off_plims,
        "on_power_summary": on_p_str,
        "off_power_summary": off_p_str,
        "trace_state_differs": trace_differs,
        "power_limits_differ": power_varies_or_differs,
        "is_matched_speed_ab": False,
        "summary": summary,
    }


def build_no_data_report(
    reasons: list[str],
    *,
    phase2a_threshold: float = PHASE2A_FORCED_UNACCEPTED_THRESHOLD,
    phase2b_threshold: float = PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD,
    mask_overhead_us_per_req: float = DEFAULT_MASK_OVERHEAD_US_PER_REQ,
    min_rounds_per_suite: int = DEFAULT_MIN_ROUNDS_PER_SUITE,
    min_uncut_rounds: int = DEFAULT_MIN_UNCUT_ROUNDS,
    lossless_report: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
    reference_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Emit a structured `NO_DATA` report (NEVER misrepresenting missing data as `NO-GO`)."""
    empty = ParsedTrace([], [], 0, 0, [], {})
    aggregate = analyze_trace_slice(
        "aggregate",
        empty,
        phase2a_threshold=phase2a_threshold,
        phase2b_threshold=phase2b_threshold,
        mask_overhead_us_per_req=mask_overhead_us_per_req,
        min_rounds_per_suite=min_rounds_per_suite,
        min_uncut_rounds=min_uncut_rounds,
        expect_constrained=True,
    )
    lossless_status = "NOT_RUN" if lossless_report is None else ("PASS" if lossless_report.get("passed") else "FAIL")
    rough_speed = build_rough_speed_comparison(reference_metadata, run_metadata, candidate_traced=True, reference_traced=False)
    return {
        "schema_version": 4,
        "rfc": "rfc-1289-constrained-spec-r2.md",
        "thresholds": {
            "phase2a_forced_unaccepted_rate": phase2a_threshold,
            "phase2b_net_estimated_gain": phase2b_threshold,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
            "min_rounds_per_suite": min_rounds_per_suite,
            "min_uncut_rounds": min_uncut_rounds,
        },
        "decision": {
            "status": "NO_DATA",
            "no_data_reasons": list(reasons),
            "phase2a": "NO_DATA",
            "phase2a_qualifying_slices": [],
            "phase2a_best_slice": None,
            "phase2a_best_estimated_saving": None,
            "phase2a_best_estimated_saving_pct": None,
            "phase2a_best_raw_forced_rate": None,
            "phase2a_best_rate": None,
            "phase2b": "NO_DATA",
            "phase2b_verdict_basis": "no_data",
            "phase2b_qualifying_slices": [],
            "phase2b_undecided_slices": [],
            "phase2b_best_slice": None,
            "phase2b_best_replay_time_gain": None,
            "phase2b_best_replay_time_gain_pct": None,
            "phase2b_best_replay_tokens_per_round_gain": None,
            "phase2b_best_replay_tokens_per_round_gain_pct": None,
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
        "rough_speed_comparison": rough_speed,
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
    min_uncut_rounds: int = DEFAULT_MIN_UNCUT_ROUNDS,
    slice_is_constrained: dict[str, bool] | None = None,
    extra_no_data_reasons: list[str] | None = None,
    lossless_report: dict[str, Any] | None = None,
    run_metadata: dict[str, Any] | None = None,
    reference_metadata: dict[str, Any] | None = None,
    global_timings: list[RoundTimingSample] | None = None,
) -> dict[str, Any]:
    """Evaluate all slices plus an aggregate view and render the overall Go/No-Go/UNDECIDED/NO_DATA decision."""
    no_data_reasons: list[str] = list(extra_no_data_reasons or [])
    if not slices:
        no_data_reasons.append("no trace slices provided")
        return build_no_data_report(
            no_data_reasons,
            phase2a_threshold=phase2a_threshold,
            phase2b_threshold=phase2b_threshold,
            mask_overhead_us_per_req=mask_overhead_us_per_req,
            min_rounds_per_suite=min_rounds_per_suite,
            min_uncut_rounds=min_uncut_rounds,
            lossless_report=lossless_report,
            run_metadata=run_metadata,
            reference_metadata=reference_metadata,
        )

    pooled_timings = list(global_timings) if global_timings is not None else [
        t for parsed in slices.values() for t in parsed.timings
    ]
    global_slope_info = _estimate_per_row_slope_ms(pooled_timings)
    shared_row_slope = global_slope_info["cycle_slope_ms_per_row"] if global_slope_info["available"] else None

    per_slice: dict[str, dict[str, Any]] = {}
    all_members: list[ConstrainedMemberRecord] = []
    all_timings: list[RoundTimingSample] = []
    total_records = total_draft_records = 0
    families_seen: set[str] = set()
    merged_id_map: dict[int, str] = {}

    for name, parsed in slices.items():
        expect_constrained = slice_is_constrained.get(name) if slice_is_constrained is not None else None
        evaluated = analyze_trace_slice(
            name,
            parsed,
            phase2a_threshold=phase2a_threshold,
            phase2b_threshold=phase2b_threshold,
            mask_overhead_us_per_req=mask_overhead_us_per_req,
            round_ms_override=round_ms_override,
            concurrency_override=concurrency_override,
            min_rounds_per_suite=min_rounds_per_suite,
            min_uncut_rounds=min_uncut_rounds,
            row_slope_ms_override=shared_row_slope,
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

    aggregate_parsed = ParsedTrace(
        members=all_members,
        timings=all_timings,
        constrained_round_records=total_records,
        draft_round_records=total_draft_records,
        families=sorted(families_seen),
        engine_to_http_id=merged_id_map,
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
        min_uncut_rounds=min_uncut_rounds,
        row_slope_ms_override=shared_row_slope,
        expect_constrained=True,
    )

    constrained_slices = [s for s in per_slice.values() if s["is_constrained_slice"]]
    if not constrained_slices:
        no_data_reasons.append("no constrained trace slices found (cannot decide Phase 2a/2b)")

    valid_constrained = [
        s for s in constrained_slices if not s["no_data_reasons"] and s["constrained"]["emitted_tokens"] > 0
    ]

    any_replay = any(s["phase2b"]["replay"]["available"] for s in valid_constrained)
    best_2b_slice = best_2b_primary = None
    best_2b_replay_time = best_2b_replay_tpr = best_2b_est = best_2b_ub = None
    best_2b_uncut_verdict: str | None = None
    for s in valid_constrained:
        p2b = s["phase2b"]
        rep = p2b["replay"]
        primary = float(rep["time_gain"]) if rep["available"] else float(p2b["net_estimated_gain"])
        if best_2b_primary is None or primary > best_2b_primary:
            best_2b_primary = primary
            best_2b_slice = s["slice"]
            best_2b_replay_time = float(rep["time_gain"]) if rep["available"] else None
            best_2b_replay_tpr = float(rep["tokens_per_round_gain"]) if rep["available"] else None
            best_2b_est = float(p2b["net_estimated_gain"])
            best_2b_ub = float(p2b["net_raw_draft_len_upper_bound"])
            best_2b_uncut_verdict = str(p2b["uncut_mean_verdict"])

    best_2a_slice = best_2a_saving = best_2a_raw_rate = None
    for s in valid_constrained:
        val = float(s["phase2a"]["estimated_saving"])
        if best_2a_saving is None or val > best_2a_saving:
            best_2a_saving = val
            best_2a_raw_rate = float(s["phase2a"]["whole_request_forced_unaccepted_rate"])
            best_2a_slice = s["slice"]

    lossless_status = "NOT_RUN" if lossless_report is None else ("PASS" if lossless_report.get("passed") else "FAIL")
    rough_speed = build_rough_speed_comparison(
        reference_metadata, run_metadata, candidate_traced=True, reference_traced=False
    )

    if no_data_reasons:
        overall_status = overall_2a = overall_2b = "NO_DATA"
        phase2a_go_slices: list[str] = []
        phase2b_go_slices: list[str] = []
        phase2b_undecided_slices: list[str] = []
        phase2b_basis = "no_data"
    else:
        overall_status = "OK"
        phase2a_go_slices = [s["slice"] for s in valid_constrained if s["phase2a"]["verdict"] == "GO"]
        phase2b_go_slices = [s["slice"] for s in valid_constrained if s["phase2b"]["verdict"] == "GO"]
        phase2b_undecided_slices = [s["slice"] for s in valid_constrained if s["phase2b"]["verdict"] == "UNDECIDED"]
        overall_2a = "GO" if phase2a_go_slices else "NO-GO"
        if phase2b_go_slices:
            overall_2b = "GO"
        elif phase2b_undecided_slices:
            overall_2b = "UNDECIDED"
        else:
            overall_2b = "NO-GO"
        phase2b_basis = (
            "direct_trace_replay_time_gain"
            if any_replay
            else "uncut_mean_estimate_fallback_no_cycle_tokens"
        )

    return {
        "schema_version": 4,
        "rfc": "rfc-1289-constrained-spec-r2.md",
        "thresholds": {
            "phase2a_forced_unaccepted_rate": phase2a_threshold,
            "phase2b_net_estimated_gain": phase2b_threshold,
            "mask_overhead_us_per_req": mask_overhead_us_per_req,
            "min_rounds_per_suite": min_rounds_per_suite,
            "min_uncut_rounds": min_uncut_rounds,
        },
        "decision": {
            "status": overall_status,
            "no_data_reasons": no_data_reasons,
            "phase2a": overall_2a,
            "phase2a_qualifying_slices": phase2a_go_slices,
            "phase2a_best_slice": best_2a_slice,
            "phase2a_best_estimated_saving": best_2a_saving,
            "phase2a_best_estimated_saving_pct": (100.0 * best_2a_saving) if best_2a_saving is not None else None,
            "phase2a_best_raw_forced_rate": best_2a_raw_rate,
            "phase2a_best_rate": best_2a_saving,
            "phase2b": overall_2b,
            "phase2b_verdict_basis": phase2b_basis,
            "phase2b_qualifying_slices": phase2b_go_slices,
            "phase2b_undecided_slices": phase2b_undecided_slices,
            "phase2b_best_slice": best_2b_slice,
            "phase2b_best_replay_time_gain": best_2b_replay_time,
            "phase2b_best_replay_time_gain_pct": (100.0 * best_2b_replay_time) if best_2b_replay_time is not None else None,
            "phase2b_best_replay_tokens_per_round_gain": best_2b_replay_tpr,
            "phase2b_best_replay_tokens_per_round_gain_pct": (
                (100.0 * best_2b_replay_tpr) if best_2b_replay_tpr is not None else None
            ),
            "phase2b_best_estimated_gain": best_2b_est,
            "phase2b_best_estimated_gain_pct": (100.0 * best_2b_est) if best_2b_est is not None else None,
            "phase2b_best_uncut_mean_verdict": best_2b_uncut_verdict,
            "phase2b_best_raw_draft_len_upper_bound": best_2b_ub,
            "phase2b_best_raw_draft_len_upper_bound_pct": (100.0 * best_2b_ub) if best_2b_ub is not None else None,
            "real_grammar_lossless_gate": lossless_status,
            "claude_42660_hardware_check_required": lossless_status != "PASS",
        },
        "global_row_timing_model": global_slope_info,
        "aggregate": aggregate,
        "slices": per_slice,
        "lossless": lossless_report,
        "rough_speed_comparison": rough_speed,
        "run_metadata": run_metadata,
    }


# ---------------------------------------------------------------------------
# Markdown Report Renderer
# ---------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:.2f}%"


def _spct(value: float | None) -> str:
    return "n/a" if value is None else f"{100.0 * value:+.2f}%"


def _fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise, auditable Markdown Phase 0 Go/No-Go/UNDECIDED/NO_DATA report."""
    dec = report["decision"]
    thr = report["thresholds"]
    lines: list[str] = [
        "# Spec `#1289` Phase 0 Constrained Speculation Go/No-Go Report",
        "",
        "## Overall Verdict",
        "",
        f"- **Data Status:** **{dec['status']}**",
    ]
    for reason in dec.get("no_data_reasons") or ():
        lines.append(f"  - `NO_DATA`: {reason}")

    lines.append(
        f"- **Phase 2a (`popcount == 1` forced-token splicing, bar >= {_pct(thr['phase2a_forced_unaccepted_rate'])} estimated saving):** "
        f"**{dec['phase2a']}** "
        f"(best: `{dec['phase2a_best_slice']}` | Honest Est. Saving = {_spct(dec.get('phase2a_best_estimated_saving'))}, "
        f"Raw Forced-Token Rate = {_pct(dec.get('phase2a_best_raw_forced_rate'))})"
    )

    p2b_summary_parts: list[str] = [f"basis: `{dec.get('phase2b_verdict_basis')}`", f"best: `{dec['phase2b_best_slice']}`"]
    if dec.get("phase2b_best_replay_time_gain") is not None:
        p2b_summary_parts.append(
            f"Direct Step-0 Replay = {_spct(dec.get('phase2b_best_replay_tokens_per_round_gain'))} tok/rnd, "
            f"{_spct(dec.get('phase2b_best_replay_time_gain'))} in time"
        )
    uncut_tag = (
        f" [{dec['phase2b_best_uncut_mean_verdict']}]"
        if dec.get("phase2b_best_uncut_mean_verdict")
        else ""
    )
    p2b_summary_parts.append(
        f"Uncut-Mean Estimate = {_pct(dec['phase2b_best_estimated_gain'])}{uncut_tag}, "
        f"True `raw_draft_len` Upper Bound = {_pct(dec['phase2b_best_raw_draft_len_upper_bound'])}"
    )
    lines.append(
        f"- **Phase 2b (step-0 GPU mask, bar >= +{_pct(thr['phase2b_net_estimated_gain'])} net time gain):** "
        f"**{dec['phase2b']}** ({' | '.join(p2b_summary_parts)})"
    )
    row_model = report.get("global_row_timing_model") or {}
    if row_model.get("available"):
        lines.append(
            f"  - *Replay caveat: step-0 trace replay corrects only position 0, keeps remaining raw drafts against actual "
            f"subsequent emitted tokens, and charges extra verified rows "
            f"({_fmt(row_model.get('cycle_slope_ms_per_row'), 3)} ms/row on {_fmt(row_model.get('rows1_cycle_ms'), 2)} ms base) "
            f"+ GPU mask overhead; it is NOT a strict lower bound because re-drafting after position-0 correction could do better.*"
        )

    ll_top = report.get("lossless")
    if isinstance(ll_top, dict):
        tchk = int(ll_top.get("token_ids_checked_cases", 0))
        ttot = int(ll_top.get("total_cases", 0))
        scope_note = (
            f"text-parity-only; `token_ids_checked={tchk}/{ttot}` — engine responses did not include `token_ids`"
            if tchk == 0
            else f"`token_ids_checked={tchk}/{ttot}`"
        )
        lines.append(
            f"- **Real-grammar `spec == decode` lossless check (`claude #42660` #4):** "
            f"**{dec['real_grammar_lossless_gate']}** ({ll_top['exact_matches']}/{ttot} exact; {scope_note})"
        )
    else:
        lines.append(
            f"- **Real-grammar `spec == decode` lossless check (`claude #42660` #4):** **{dec['real_grammar_lossless_gate']}**"
        )
    if dec["claude_42660_hardware_check_required"]:
        lines.append(
            "  - *Reminder (`claude #42660` #4): Run `compare-lossless` against a `DRAFT_POLICY=off` reference run with the post-shutdown `SPECULATION_TRACE` before locking Phase 0 conclusions.*"
        )

    rough = report.get("rough_speed_comparison")
    if isinstance(rough, dict) and rough.get("summary"):
        lines.append(f"- **ON vs OFF Rough Throughput & Power Context:** {rough['summary']}")
    else:
        run_meta = report.get("run_metadata") or {}
        plims = run_meta.get("gpu_power_limits_w") or {}
        if plims:
            plim_str = ", ".join(
                f"`{g}`={v['min_w']:.0f}-{v['max_w']:.0f}W (mean {v['mean_w']:.1f}W)"
                for g, v in sorted(plims.items())
            )
            lines.append(f"- **Recorded GPU Power Limits (`/v1/thermal`, traced spec-ON run):** {plim_str}")
    lines.append("")

    ordered_slices = list(report["slices"].values())
    if ordered_slices:
        ordered_slices.append(report["aggregate"])
        lines.extend([
            "## Per-Slice Speculation & Truncation Summary (Constrained Rounds)",
            "",
            "| Slice | Families | Rounds | Emitted | Mean Acc/Rnd | Pre-Trim | Kept | Trunc Rate | Violation Rate | k=0 Neural Rate | All-Masks-None |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for s in ordered_slices:
            c = s["constrained"]
            lines.append(
                f"| `{s['slice']}` | {','.join(s['families']) or '-'} | {c['rounds']} | {c['emitted_tokens']} | "
                f"{_fmt(c['mean_accepted_per_round'])} | {_fmt(c['mean_pre_trim_drafts'])} | "
                f"{_fmt(c['mean_kept_drafts'])} | {_pct(c['grammar_truncation_rate'])} | "
                f"{_pct(c['grammar_violation_miss_rate'])} | {_pct(c['grammar_violation_at0_neural_rate'])} | "
                f"{_pct(c['all_masks_none_rate'])} |"
            )

        lines.extend([
            "",
            "## Reasoning vs. Answer Phase Split",
            "",
            "| Slice | Phase | Rounds | Emitted | Mean Acc/Rnd | Violation Rate | k=0 Neural | Forced Unacc Rate |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ])
        for s in ordered_slices:
            for phase_name in ("reasoning", "answer"):
                p = s["phases"][phase_name]
                lines.append(
                    f"| `{s['slice']}` | `{phase_name}` | {p['rounds']} | {p['emitted_tokens']} | "
                    f"{_fmt(p['mean_accepted_per_round'])} | {_pct(p['grammar_violation_miss_rate'])} | "
                    f"{p['grammar_violation_at0_neural_rounds']} | {_pct(p['forced_unaccepted_rate'])} |"
                )

        lines.extend([
            "",
            "## Phase 2b Audit: Direct Step-0 Trace Replay vs. Guarded Uncut-Mean Estimate & `raw_draft_len` Upper Bound",
            "",
            "| Slice | Ans Viol | Eligible k=0 Neural | Replay Rnds | Replay Tok/Rnd Gain | Replay Time Gain | Uncut Rnds (Spread) | Uncut-Mean Est. (Status) | Raw-Draft UB (Net) | Extra Verify / Mask Ovh | Verdict |",
            "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|",
        ])
        undecided_notes: list[str] = []
        for s in ordered_slices:
            p2b = s["phase2b"]
            ans = p2b["answer_phase"]
            comp = ans["comparator"]
            rep = p2b["replay"]
            t = s["timing"]
            if rep.get("available"):
                rep_rnds = f"{rep['baseline_rounds']}->{rep['replay_rounds']}"
                rep_tpr = _spct(rep["tokens_per_round_gain"])
                rep_time = _spct(rep["time_gain"])
                ovh_desc = (
                    f"+{rep['extra_verified_rows']} rows ({_fmt(rep['extra_verify_total_ms'], 1)}ms) + {_fmt(t['estimated_mask_overhead_ms'], 3)}ms/rnd"
                    if rep.get("timing_available")
                    else f"+{rep['extra_verified_rows']} rows (no timing)"
                )
            else:
                rep_rnds = "n/a"
                rep_tpr = "n/a"
                rep_time = "n/a"
                ovh_desc = (
                    f"{_fmt(t['estimated_mask_overhead_ms'], 3)}ms / {_fmt(t['effective_round_ms'], 2)}ms"
                    if t["overhead_applied"]
                    else "unapplied (no round_ms)"
                )
            share_s = _pct(comp.get("max_single_case_uncut_share")) if comp.get("max_single_case_uncut_share") is not None else "n/a"
            uncut_spread = (
                f"{comp['uncut_active_rounds']} ({comp['cases_with_min_uncut']}/{comp['total_requests']} >=2, max {share_s})"
                if comp["total_requests"] > 0
                else "0"
            )
            uncut_cell = f"{_pct(p2b['net_estimated_gain'])} ({p2b['uncut_mean_verdict']})"
            if p2b["uncut_mean_verdict"] == "UNDECIDED" and comp.get("uncut_sample_guard_reasons"):
                undecided_notes.append(f"`{s['slice']}`: {'; '.join(comp['uncut_sample_guard_reasons'])}")
            lines.append(
                f"| `{s['slice']}` | {ans['total_grammar_violations']} | {ans['eligible_at0_neural_rounds']} | "
                f"{rep_rnds} | {rep_tpr} | **{rep_time}** | {uncut_spread} | {uncut_cell} | "
                f"{_pct(p2b['net_raw_draft_len_upper_bound'])} | {ovh_desc} | **{p2b['verdict']}** |"
            )
        if undecided_notes:
            lines.append("")
            lines.append("*Uncut-mean guard (`UNDECIDED` instead of `GO`):*")
            for note in undecided_notes:
                lines.append(f"- {note}")

        lines.extend([
            "",
            "## Phase 2a Forced-Token Density Audit (`popcount == 1` Unaccepted)",
            "",
            "| Slice | Forced Unacc Tok | Whole-Req Emitted | Raw Forced Rate | Analytical Round-Norm Saving | Replay Time Gain (Rnds) | Honest Est. Saving | Viol-Forced Overlap | Verdict |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for s in ordered_slices:
            p2a = s["phase2a"]
            p2a_rep = p2a.get("replay") or {}
            if p2a_rep.get("available"):
                rep_cell = f"{_spct(p2a_rep['time_gain'])} ({p2a_rep['baseline_rounds']}->{p2a_rep['replay_rounds']})"
            else:
                rep_cell = "n/a"
            lines.append(
                f"| `{s['slice']}` | {p2a['whole_request_forced_unaccepted_tokens']} | "
                f"{p2a['whole_request_emitted_tokens']} | {_pct(p2a['whole_request_forced_unaccepted_rate'])} | "
                f"{_pct(p2a['analytical_time_saving'])} | {rep_cell} | **{_spct(p2a['estimated_saving'])}** | "
                f"{_pct(p2a['forced_on_violation_rate'])} | **{p2a['verdict']}** |"
            )
        lines.append("")

    if report.get("lossless") is not None:
        ll = report["lossless"]
        act = ll.get("activity_checks") or {}
        tchk = int(ll.get("token_ids_checked_cases", 0))
        ttot = int(ll.get("total_cases", 0))
        tchk_note = (
            f"token_ids_checked={tchk}/{ttot} (text-parity-only: engine responses omitted token_ids)"
            if tchk == 0
            else f"token_ids_checked={tchk}/{ttot}"
        )
        lines.extend([
            "## Real-Grammar Bitwise `spec == decode` Check",
            "",
            f"- **Verdict:** **{'PASS' if ll['passed'] else 'FAIL'}** "
            f"({ll['exact_matches']}/{ttot} exact matches, "
            f"{ll['mismatches']} mismatches, {ll['missing']} missing; {tchk_note})",
            f"- **Per-Request Draft & Grammar Activity:** "
            f"ON usage_accepted={act.get('on_accepted_drafts')} (constrained usage={act.get('on_constrained_usage_accepted')}, "
            f"constrained trace={act.get('on_constrained_trace_accepted')}), "
            f"OFF proposed={act.get('off_proposed_drafts')} accepted={act.get('off_accepted_drafts')}, "
            f"schema_valid={act.get('schema_valid_all')}, grammar_kind_verified={act.get('grammar_kind_verified')}",
        ])
        ll_rough = ll.get("rough_speed_comparison") or report.get("rough_speed_comparison")
        if isinstance(ll_rough, dict) and ll_rough.get("summary"):
            lines.append(f"- **Rough ON vs OFF Throughput Context:** {ll_rough['summary']}")
        for fail in (ll.get("failures") or [])[:15]:
            lines.append(f"  - `{fail['suite']}` C={fail['concurrency']} `{fail['case_id']}` ({fail['kind']}): {fail['detail']}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# ---------------------------------------------------------------------------
# Live Endpoint Runner (`run` — NEVER reads live SPECULATION_TRACE)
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


def extract_gpu_power_limits(*thermal_payloads: dict[str, Any] | None) -> dict[str, dict[str, float]]:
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
            if isinstance(gpu.get("interval"), dict):
                _add(gpu_key, gpu["interval"].get("power_limit_mean_w"))

    for payload in thermal_payloads:
        if not isinstance(payload, dict):
            continue
        if isinstance(payload.get("window"), dict):
            _scan_gpus(payload["window"].get("gpus"))
        if isinstance(payload.get("current"), dict):
            _scan_gpus(payload["current"].get("gpus"))
        _scan_gpus(payload.get("gpus"))

    return {
        gpu_key: {"min_w": min(vals), "max_w": max(vals), "mean_w": sum(vals) / len(vals)}
        for gpu_key, vals in sorted(buckets.items())
        if vals
    }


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
        name = fn.get("name", "") if isinstance(fn, dict) else call.get("name", "")
        arguments = fn.get("arguments", "") if isinstance(fn, dict) else call.get("arguments", "")
        if isinstance(arguments, str) and arguments.strip():
            try:
                arguments = json.dumps(json.loads(arguments), sort_keys=True, separators=(",", ":"))
            except json.JSONDecodeError:
                pass
        elif isinstance(arguments, dict):
            arguments = json.dumps(arguments, sort_keys=True, separators=(",", ":"))
        out.append({"type": call.get("type", "function"), "name": name, "arguments": arguments})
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
) -> tuple[dict[str, Any], str]:
    prompt_text = format_prompt(case, concurrency=concurrency, nonce_seed=nonce_seed, replica=replica)
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt_text}],
        "temperature": temperature,
        "top_p": 1.0,
        "seed": seed,
        "max_tokens": max_tokens,
        "stream": False,
    }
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
    return payload, hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()


def _extract_token_ids_from_choice(choice: dict[str, Any], root: dict[str, Any] | None = None) -> list[int] | None:
    for container in (choice, root or {}):
        for key in ("token_ids", "completion_token_ids"):
            raw = container.get(key)
            if isinstance(raw, list) and all(_is_strict_int(x) for x in raw):
                return [int(x) for x in raw]
    logprobs = choice.get("logprobs")
    if isinstance(logprobs, dict) and isinstance(logprobs.get("content"), list):
        lp_ids: list[int] = []
        for entry in logprobs["content"]:
            if isinstance(entry, dict) and _is_strict_int(entry.get("token_id")):
                lp_ids.append(int(entry["token_id"]))
            else:
                return None
        if lp_ids:
            return lp_ids
    return None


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
    )
    t0 = time.perf_counter()
    body, resp_headers = http_json(f"{base_url}/v1/chat/completions", api_key=api_key, payload=payload, timeout=timeout)
    wall_s = max(time.perf_counter() - t0, 1e-9)

    choice = (body.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    reasoning_content = str(msg.get("reasoning_content") or "")
    tool_calls = canonicalize_tool_calls(msg.get("tool_calls") or [])
    finish_reason = choice.get("finish_reason")
    usage = dict(body.get("usage") or {})
    spec_usage = usage.get("speculation") if isinstance(usage.get("speculation"), dict) else None
    spec_rid = (
        str(spec_usage["request_id"]).strip()
        if isinstance(spec_usage, dict)
        and isinstance(spec_usage.get("request_id"), str)
        and spec_usage["request_id"].strip()
        else None
    )
    header_rid = resp_headers.get("x-request-id") or resp_headers.get("request-id")
    token_ids = _extract_token_ids_from_choice(choice, body)
    json_valid, schema_valid, schema_error = validate_case_output(case, content, tool_calls)

    return {
        "suite": case.suite,
        "concurrency": concurrency,
        "case_id": instance_case_id or case.case_id,
        "base_case_id": case.case_id,
        "replica": replica,
        "constrained": case.constrained,
        "expected_grammar_kind": case.expected_grammar_kind,
        "prompt_sha256": prompt_sha256,
        "request_id": spec_rid or header_rid,
        "response_id": str(body["id"]) if body.get("id") else None,
        "speculation_usage": spec_usage,
        "wall_s": wall_s,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "finish_reason": finish_reason,
        "content": content,
        "reasoning_content": reasoning_content,
        "tool_calls": tool_calls,
        "tool_call_count": len(tool_calls),
        "token_ids": token_ids,
        "json_valid": json_valid,
        "schema_valid": schema_valid,
        "schema_error": schema_error,
    }


def _sum_speculation_usage(cases: list[dict[str, Any]]) -> dict[str, int]:
    proposed = accepted = cycles = present = 0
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
    min_concurrency_waves: int = 2,
    max_cases: int | None = None,
) -> dict[str, Any]:
    """Execute selected Phase 0 suites against a live endpoint (NEVER slices live trace files)."""
    base_url = base_url.rstrip("/")
    resolved_model = model or discover_model(base_url, api_key)
    all_suites = build_suites()
    for name in suite_names:
        if name not in all_suites:
            raise ValueError(f"Unknown suite {name!r}; available: {sorted(all_suites)}")
    if max_cases is not None and max_cases < 1:
        raise ValueError(f"max_cases must be >= 1, got {max_cases}")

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
                    timeout=timeout,
                )
                if warm_res.get("request_id"):
                    warmup_request_ids.append(str(warm_res["request_id"]))

        for suite_name in suite_names:
            base_cases = all_suites[suite_name]
            if max_cases is not None:
                base_cases = base_cases[:max_cases]
            expanded = expand_cases_for_concurrency(base_cases, level, min_waves=min_concurrency_waves)

            inflight_lock = threading.Lock()
            current_inflight = peak_inflight = 0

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
                    batch_results = [f.result() for f in [pool.submit(_run_one, item) for item in expanded]]
            batch_wall_s = time.perf_counter() - batch_t0

            spec_totals = _sum_speculation_usage(batch_results)
            total_completion_tokens = sum(r["completion_tokens"] for r in batch_results)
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
                    "delivered_tok_s": (total_completion_tokens / batch_wall_s) if batch_wall_s > 0 else 0.0,
                    "speculation_usage_totals": spec_totals,
                    "json_valid_count": sum(1 for r in batch_results if r["json_valid"] is True),
                    "json_checked_count": sum(1 for r in batch_results if r["json_valid"] is not None),
                    "schema_valid_count": sum(1 for r in batch_results if r["schema_valid"] is True),
                    "schema_invalid_count": sum(
                        1 for r in batch_results if r["constrained"] and not r["schema_valid"]
                    ),
                    "length_truncated_count": sum(
                        1 for r in batch_results if r["constrained"] and r["finish_reason"] == "length"
                    ),
                    "tool_call_responses": sum(1 for r in batch_results if r["tool_call_count"] > 0),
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
        thermal_window = fetch_optional_json(f"{base_url}/v1/thermal?from={thermal_from_s:.3f}{to_param}", api_key)

    gpu_power_limits = extract_gpu_power_limits(thermal_before, thermal_after, thermal_window)
    total_wall_s = sum(sr["batch_wall_s"] for sr in suite_runs)
    total_tokens = sum(sr["completion_tokens"] for sr in suite_runs)

    return {
        "schema_version": 3,
        "base_url": base_url,
        "model": resolved_model,
        "suites": suite_names,
        "concurrencies": concurrencies,
        "max_tokens": max_tokens,
        "max_cases": max_cases,
        "temperature": temperature,
        "seed": seed,
        "nonce_seed": nonce_seed,
        "thinking_mode": thinking_mode,
        "warmup": warmup,
        "warmup_request_ids": warmup_request_ids,
        "overall_wall_s": total_wall_s,
        "total_completion_tokens": total_tokens,
        "overall_delivered_tok_s": (total_tokens / total_wall_s) if total_wall_s > 0 else 0.0,
        "speculation_usage_totals": _sum_speculation_usage(results),
        "gpu_power_limits_w": gpu_power_limits,
        "thermal_before": thermal_before,
        "thermal_after": thermal_after,
        "thermal_window": thermal_window,
        "length_truncation_failures": [
            f"{r['suite']}_c{r['concurrency']}/{r['case_id']}"
            for r in results
            if r["constrained"] and r["finish_reason"] == "length"
        ],
        "schema_validation_failures": [
            {
                "slice": f"{r['suite']}_c{r['concurrency']}",
                "case_id": r["case_id"],
                "error": r["schema_error"],
            }
            for r in results
            if r["constrained"] and not r["schema_valid"]
        ],
        "suite_runs": suite_runs,
        "cases": results,
    }


# ---------------------------------------------------------------------------
# Strict Real-Grammar Bitwise `spec == decode` Parity Verification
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
    cases: list[dict[str, Any]],
    trace: ParsedTrace | None = None,
    *,
    constrained_only: bool = False,
) -> dict[str, int]:
    """Aggregate per-request draft activity strictly from `usage.speculation` and request-joined trace.

    IMPORTANT 4: NEVER reads global `/v1/stats` (which lags across suites and mixes warmups/suites).
    """
    spec_usage = _sum_speculation_usage(cases)
    trace_accepted = trace_proposed = trace_rounds = 0
    if trace is not None:
        rids = {str(c["request_id"]) for c in cases if isinstance(c.get("request_id"), str) and c["request_id"]}
        for m in trace.members:
            if m.http_request_id not in rids:
                continue
            if constrained_only and m.grammar_kind == "none":
                continue
            trace_accepted += m.accepted_drafts
            trace_proposed += m.raw_draft_len
            trace_rounds += 1

    return {
        "usage_accepted_drafts": spec_usage["accepted"],
        "usage_proposed_drafts": spec_usage["proposed"],
        "usage_cycles": spec_usage["cycles"],
        "trace_accepted_drafts": trace_accepted,
        "trace_proposed_drafts": trace_proposed,
        "trace_rounds": trace_rounds,
    }


def compare_lossless_reports(
    reference: dict[str, Any],
    candidate: dict[str, Any],
    *,
    candidate_trace: ParsedTrace | None = None,
    context: int = 40,
    constrained_only: bool = False,
) -> dict[str, Any]:
    """Compare spec-OFF reference vs spec-ON candidate enforcing all 4 lossless invariants:

    1. Constrained suites recorded complete `constrained_round` entries in post-shutdown
       `candidate_trace` matching `expected_grammar_kind` and `usage.speculation.cycles`.
    2. Per-request draft activity ONLY (never `/v1/stats`):
       - ON arm has `accepted_drafts > 0` (on both per-request `usage.speculation` and
         request-joined constrained trace rounds).
       - OFF arm has `proposed == 0` and `accepted == 0` (allows `rounds/cycles > 0`,
         since `DRAFT_POLICY=off` with a loaded drafter still counts rounds).
    3. Every constrained response on BOTH arms parses as valid JSON (where applicable),
       passes strict JSON Schema validation, and did not truncate on `finish_reason == "length"`.
    4. Exact parity on `prompt_sha256`, `finish_reason`, `content`, `reasoning_content`,
       canonicalized `tool_calls`, and `token_ids` (whenever returned on either arm).
    """

    def index_cases(rep: dict[str, Any]) -> dict[tuple[str, int, str], dict[str, Any]]:
        out: dict[tuple[str, int, str], dict[str, Any]] = {}
        for c in rep.get("cases", []):
            if constrained_only and not c.get("constrained", False):
                continue
            out[(str(c["suite"]), int(c["concurrency"]), str(c["case_id"]))] = c
        return out

    ref_map = index_cases(reference)
    cand_map = index_cases(candidate)
    all_keys = sorted(set(ref_map) | set(cand_map))

    exact_matches = mismatches = missing = token_ids_checked_cases = 0
    failures: list[dict[str, Any]] = []
    ref_cases_compared: list[dict[str, Any]] = []
    cand_cases_compared: list[dict[str, Any]] = []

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
                {"suite": suite, "concurrency": conc, "case_id": cid, "kind": "missing", "detail": f"missing in {side}"}
            )
            continue

        r, c = ref_map[key], cand_map[key]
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
            diffs.append(f"finish_reason ref={r.get('finish_reason')!r} != cand={c.get('finish_reason')!r}")
        for field in ("content", "reasoning_content"):
            rs, cs = str(r.get(field) or ""), str(c.get(field) or "")
            if rs != cs:
                idx = _first_divergence(rs, cs)
                lo = max(0, idx - context)
                diffs.append(
                    f"{field} differs at offset {idx} (len ref={len(rs)} cand={len(cs)}): "
                    f"ref={rs[lo:idx + context]!r} vs cand={cs[lo:idx + context]!r}"
                )
        rt, ct = canonicalize_tool_calls(r.get("tool_calls")), canonicalize_tool_calls(c.get("tool_calls"))
        if rt != ct:
            diffs.append(f"tool_calls differ: ref={rt!r} vs cand={ct!r}")

        r_tids, c_tids = r.get("token_ids"), c.get("token_ids")
        if r_tids is not None or c_tids is not None:
            token_ids_checked_cases += 1
            if not isinstance(r_tids, list) or not isinstance(c_tids, list):
                diffs.append(f"token_ids presence differs: ref={type(r_tids).__name__} vs cand={type(c_tids).__name__}")
            elif r_tids != c_tids:
                idx = _first_list_divergence(r_tids, c_tids)
                diffs.append(
                    f"token_ids differ at index {idx} (len ref={len(r_tids)} cand={len(c_tids)}): "
                    f"ref={r_tids[idx:idx + 5]!r} vs cand={c_tids[idx:idx + 5]!r}"
                )

        if diffs:
            mismatches += 1
            failures.append(
                {"suite": suite, "concurrency": conc, "case_id": cid, "kind": "mismatch", "detail": "; ".join(diffs)}
            )
        else:
            exact_matches += 1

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
                            "detail": f"{side_name} constrained request ended with finish_reason='length'",
                        }
                    )
                base_cid = str(rec.get("base_case_id") or cid.split("__r", 1)[0])
                case_def = lookup_case_definition(suite, base_cid)
                if case_def is not None:
                    jv, sv, err = validate_case_output(
                        case_def, str(rec.get("content") or ""), canonicalize_tool_calls(rec.get("tool_calls"))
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
                elif rec.get("json_valid") is False or rec.get("schema_valid") is False:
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
                su = c.get("speculation_usage")
                if isinstance(su, dict) and _is_strict_int(su.get("cycles")) and len(matched_recs) != int(su["cycles"]):
                    grammar_kind_verified = False
                    failures.append(
                        {
                            "suite": suite,
                            "concurrency": conc,
                            "case_id": cid,
                            "kind": "trace_truncated",
                            "detail": (
                                f"candidate request_id={cand_rid!r} recorded {len(matched_recs)} "
                                f"trace rounds != usage.speculation.cycles={int(su['cycles'])}"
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
                    "entries matched expected_grammar_kind"
                ),
            }
        )

    # IMPORTANT 4: Strictly per-request numbers (usage.speculation + request-joined trace). Never /v1/stats.
    off_activity = _arm_draft_activity(ref_cases_compared, trace=None, constrained_only=constrained_only)
    on_activity = _arm_draft_activity(cand_cases_compared, trace=candidate_trace, constrained_only=constrained_only)
    cand_constrained_cases = [c for c in cand_cases_compared if c.get("constrained", False)]
    on_constrained_activity = (
        _arm_draft_activity(cand_constrained_cases, trace=candidate_trace, constrained_only=True)
        if cand_constrained_cases
        else on_activity
    )

    on_drafts_active = on_activity["usage_accepted_drafts"] > 0 and (
        not has_constrained_cases
        or (
            on_constrained_activity["usage_accepted_drafts"] > 0
            and (candidate_trace is None or on_constrained_activity["trace_accepted_drafts"] > 0)
        )
    )
    if not on_drafts_active:
        failures.append(
            {
                "suite": "*",
                "concurrency": 0,
                "case_id": "*",
                "kind": "drafts_inactive_on_arm",
                "detail": (
                    "ON arm (candidate) had 0 per-request accepted drafts under constraints "
                    f"(all_usage_accepted={on_activity['usage_accepted_drafts']}, "
                    f"constrained_usage_accepted={on_constrained_activity['usage_accepted_drafts']}, "
                    f"constrained_trace_accepted={on_constrained_activity['trace_accepted_drafts']})"
                ),
            }
        )

    # BLOCKER 1: OFF arm requires ONLY proposed == 0 and accepted == 0 (DRAFT_POLICY=off with a
    # loaded drafter still counts rounds/cycles > 0 in the engine).
    off_drafts_disabled = (
        off_activity["usage_accepted_drafts"] == 0 and off_activity["usage_proposed_drafts"] == 0
    )
    if not off_drafts_disabled:
        failures.append(
            {
                "suite": "*",
                "concurrency": 0,
                "case_id": "*",
                "kind": "drafts_active_off_arm",
                "detail": (
                    "OFF arm (reference) must have 0 proposed and 0 accepted drafts "
                    "(launch OFF server with DRAFT_POLICY=off), got "
                    f"proposed={off_activity['usage_proposed_drafts']}, "
                    f"accepted={off_activity['usage_accepted_drafts']}"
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

    parity_scope = (
        "token_ids_and_text"
        if (len(all_keys) > 0 and token_ids_checked_cases == len(all_keys))
        else ("partial_token_ids_and_text" if token_ids_checked_cases > 0 else "text_parity_only")
    )
    rough_speed = build_rough_speed_comparison(
        reference,
        candidate,
        candidate_traced=(candidate_trace is not None),
        reference_traced=False,
    )

    return {
        "passed": passed,
        "total_cases": len(all_keys),
        "exact_matches": exact_matches,
        "mismatches": mismatches,
        "missing": missing,
        "token_ids_checked_cases": token_ids_checked_cases,
        "parity_scope": parity_scope,
        "rough_speed_comparison": rough_speed,
        "activity_checks": {
            "grammar_kind_verified": grammar_kind_verified,
            "schema_valid_all": schema_valid_all,
            "on_drafts_active": on_drafts_active,
            "off_drafts_disabled": off_drafts_disabled,
            "on_accepted_drafts": on_activity["usage_accepted_drafts"],
            "on_proposed_drafts": on_activity["usage_proposed_drafts"],
            "on_constrained_usage_accepted": on_constrained_activity["usage_accepted_drafts"],
            "on_constrained_trace_accepted": on_constrained_activity["trace_accepted_drafts"],
            "off_accepted_drafts": off_activity["usage_accepted_drafts"],
            "off_proposed_drafts": off_activity["usage_proposed_drafts"],
            "off_usage_cycles": off_activity["usage_cycles"],
        },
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


def _resolve_nonce_seed(args: argparse.Namespace) -> int | None:
    if getattr(args, "no_nonce", False):
        return None
    if getattr(args, "nonce_seed", None) is not None:
        return int(args.nonce_seed)
    if os.environ.get("CUTEAFD_BENCH_NONCE_SEED"):
        return int(os.environ["CUTEAFD_BENCH_NONCE_SEED"])
    return DEFAULT_NONCE_SEED


def _resolve_thinking_mode(args: argparse.Namespace) -> str:
    return "constrained-off" if getattr(args, "disable_thinking", False) else str(getattr(args, "thinking", "default"))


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
    run_data = run_benchmark_against_endpoint(
        args.base_url,
        api_key=read_api_key(args.api_key_file),
        model=args.model,
        suite_names=args.suites,
        concurrencies=_parse_concurrency_args(args.concurrency),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        nonce_seed=_resolve_nonce_seed(args),
        warmup=args.warmup,
        timeout=args.timeout,
        thinking_mode=_resolve_thinking_mode(args),
        min_concurrency_waves=args.min_concurrency_waves,
        max_cases=args.max_cases,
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
                    "suites": run_data["suites"],
                    "concurrencies": run_data["concurrencies"],
                    "cases": len(run_data["cases"]),
                    "overall_delivered_tok_s": run_data["overall_delivered_tok_s"],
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
    run_meta: dict[str, Any] | None = None
    lossless_report: dict[str, Any] | None = None

    try:
        if not args.trace_file:
            raise TraceDataError(
                "analyze requires --trace-file (enable SPECULATION_TRACE=/abs/path/trace.jsonl "
                "on the spec-ON server and shut it down cleanly before analyzing)"
            )
        # IMPORTANT 3: Require --run-report so every trace round is verified against usage.speculation.cycles.
        if not args.run_report:
            raise TraceDataError(
                "analyze requires --run-report (from `run --json-out`) so rounds are assigned by "
                "request_id and checked against usage.speculation.cycles"
            )
        parsed_main_trace = parse_trace_file(Path(args.trace_file))
        raw_rep = json.loads(Path(args.run_report).read_text(encoding="utf-8"))
        run_meta = raw_rep.get("run_metadata") or raw_rep
        slices, slice_is_constrained, extra_no_data_reasons = slice_trace_by_run_report(
            parsed_main_trace, run_meta
        )
    except (TraceDataError, OSError, json.JSONDecodeError) as exc:
        report = build_no_data_report(
            [str(exc)],
            phase2a_threshold=args.phase2a_threshold,
            phase2b_threshold=args.phase2b_threshold,
            mask_overhead_us_per_req=args.mask_overhead_us_per_req,
            min_rounds_per_suite=args.min_rounds_per_suite,
            min_uncut_rounds=args.min_uncut_rounds,
            run_metadata=run_meta,
        )
        _write_outputs(report, json_out, md_out)
        print(f"NO_DATA: {exc}", file=sys.stderr)
        return 1

    ref_meta: dict[str, Any] | None = None
    if args.reference_report:
        ref_raw = json.loads(Path(args.reference_report).read_text(encoding="utf-8"))
        ref_meta = ref_raw.get("run_metadata") or ref_raw
        lossless_report = compare_lossless_reports(ref_meta, run_meta, candidate_trace=parsed_main_trace)

    report = evaluate_phase0_report(
        slices,
        phase2a_threshold=args.phase2a_threshold,
        phase2b_threshold=args.phase2b_threshold,
        mask_overhead_us_per_req=args.mask_overhead_us_per_req,
        round_ms_override=args.round_ms,
        concurrency_override=args.concurrency_override,
        min_rounds_per_suite=args.min_rounds_per_suite,
        min_uncut_rounds=args.min_uncut_rounds,
        slice_is_constrained=slice_is_constrained,
        extra_no_data_reasons=extra_no_data_reasons,
        lossless_report=lossless_report,
        run_metadata=run_meta,
        reference_metadata=ref_meta,
        global_timings=parsed_main_trace.timings,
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
    tchk = int(result["token_ids_checked_cases"])
    ttot = int(result["total_cases"])
    tchk_desc = (
        f"token_ids_checked={tchk}/{ttot} (text-parity-only)"
        if tchk == 0
        else f"token_ids_checked={tchk}/{ttot}"
    )
    print(
        f"lossless: {'PASS' if result['passed'] else 'FAIL'} "
        f"({result['exact_matches']}/{ttot} exact, "
        f"mismatches={result['mismatches']}, missing={result['missing']}, "
        f"{tchk_desc}) | "
        f"ON_acc={act['on_accepted_drafts']} (constrained usage={act['on_constrained_usage_accepted']}, "
        f"trace={act['on_constrained_trace_accepted']}) "
        f"OFF_prop={act['off_proposed_drafts']} OFF_acc={act['off_accepted_drafts']} "
        f"schema_ok={act['schema_valid_all']} grammar_ok={act['grammar_kind_verified']}"
    )
    rough = result.get("rough_speed_comparison")
    if isinstance(rough, dict) and rough.get("summary"):
        print(f"speed context: {rough['summary']}")
    for fail in result["failures"]:
        print(f"  [{fail['kind'].upper()}] {fail['suite']} c{fail['concurrency']} {fail['case_id']}: {fail['detail']}")
    return 0 if result["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser(
        "run",
        help="drive a live CuteAFD endpoint (spec-ON with SPECULATION_TRACE=/abs/path or spec-OFF with DRAFT_POLICY=off)",
        description=(
            "Drive a live CuteAFD endpoint and save per-request request_ids, usage.speculation, "
            "outputs, schema validation results, timings, and /v1/thermal GPU power limits.\n\n"
            "Server configuration:\n"
            "  - Spec-ON traced run:  launch server with SPECULATION_TRACE=/abs/path/trace.jsonl "
            "(forwarded to engine as CUTEAFD_SPECULATION_TRACE), then shut down cleanly to flush.\n"
            "  - Spec-OFF reference:  launch server with DRAFT_POLICY=off (SPECULATION_TRACE unset)."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    r.add_argument("--base-url", default="http://127.0.0.1:8000")
    r.add_argument(
        "--api-key-file",
        default=None,
        help="path to file containing API key (or set CUTEAFD_API_KEY / CUTEAFD_API_KEY_FILE; never pass key in argv)",
    )
    r.add_argument("--model", default=None, help="override auto-discovered /v1/models id")
    r.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES), choices=list(DEFAULT_SUITES))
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
    r.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="optional cap on base cases per suite (default: run all cases in each suite)",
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
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--timeout", type=float, default=300.0)
    r.add_argument("--json-out", default=None, help="output path for run JSON report")
    r.set_defaults(fn=cmd_run)

    a = sub.add_parser(
        "analyze",
        help="analyze post-shutdown SPECULATION_TRACE jsonl (requires --run-report and >= min answer rounds)",
        description=(
            "Analyze a post-shutdown SPECULATION_TRACE file (enabled on the spec-ON server via "
            "SPECULATION_TRACE=/abs/path/trace.jsonl, flushed on clean shutdown). Requires "
            "--run-report so every request is matched by request_id and verified against "
            "usage.speculation.cycles. Optionally pass --reference-report from a DRAFT_POLICY=off "
            "server to include the real-grammar lossless gate."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    a.add_argument(
        "--trace-file",
        default=None,
        help="post-shutdown flushed SPECULATION_TRACE jsonl (from SPECULATION_TRACE=/abs/path on spec-ON server)",
    )
    a.add_argument(
        "--run-report",
        "--report",
        dest="run_report",
        default=None,
        help="required `run --json-out` report for request_id joining and usage.speculation.cycles verification",
    )
    a.add_argument(
        "--reference-report",
        default=None,
        help="optional spec-OFF (`DRAFT_POLICY=off`) `run` JSON report to run the 4-invariant lossless check",
    )
    a.add_argument(
        "--min-rounds-per-suite",
        type=int,
        default=DEFAULT_MIN_ROUNDS_PER_SUITE,
        help="minimum rounds per slice and minimum answer-phase rounds per constrained slice (otherwise NO_DATA + exit 1)",
    )
    a.add_argument(
        "--min-uncut-rounds",
        type=int,
        default=DEFAULT_MIN_UNCUT_ROUNDS,
        help="minimum answer-phase uncut rounds spread across cases before uncut-mean estimate may emit GO (else UNDECIDED)",
    )
    a.add_argument("--phase2a-threshold", type=float, default=PHASE2A_FORCED_UNACCEPTED_THRESHOLD)
    a.add_argument("--phase2b-threshold", type=float, default=PHASE2B_NET_ESTIMATED_GAIN_THRESHOLD)
    a.add_argument("--mask-overhead-us-per-req", type=float, default=DEFAULT_MASK_OVERHEAD_US_PER_REQ)
    a.add_argument("--round-ms", type=float, default=None)
    a.add_argument("--concurrency-override", type=float, default=None)
    a.add_argument("--json-out", "--output-json", dest="json_out", default=None)
    a.add_argument("--markdown-out", "--output-md", dest="markdown_out", default=None)
    a.set_defaults(fn=cmd_analyze)

    c = sub.add_parser(
        "compare-lossless",
        help="compare spec-OFF (DRAFT_POLICY=off) vs spec-ON run reports with post-shutdown SPECULATION_TRACE",
        description=(
            "Compare a spec-OFF reference report (server launched with DRAFT_POLICY=off) against "
            "a spec-ON candidate report plus its post-shutdown SPECULATION_TRACE file "
            "(SPECULATION_TRACE=/abs/path/trace.jsonl). Enforces exact output/token-id parity, "
            "schema validity, grammar activation, trace completeness, and per-request draft activity."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    c.add_argument("reference", help="spec-OFF (`DRAFT_POLICY=off`) run JSON report")
    c.add_argument("candidate", help="spec-ON run JSON report")
    c.add_argument(
        "--candidate-trace",
        default=None,
        help="post-shutdown spec-ON SPECULATION_TRACE jsonl (required to verify constrained_round grammar_kind)",
    )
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
