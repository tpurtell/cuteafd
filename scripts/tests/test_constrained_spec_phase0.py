"""CPU-only unit tests for Phase 0 Constrained Speculation Harness (#1289)."""
from __future__ import annotations

import ast
import http.server
import importlib.util
import json
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import pytest

HARNESS_PATH = Path(__file__).resolve().parents[1] / "bench" / "constrained_spec_phase0.py"
SPEC = importlib.util.spec_from_file_location("constrained_spec_phase0", HARNESS_PATH)
assert SPEC is not None and SPEC.loader is not None
p0 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = p0
SPEC.loader.exec_module(p0)


# ---------------------------------------------------------------------------
# Schema-Valid Fixture Responses for Every Built-In Constrained Case
# ---------------------------------------------------------------------------

_SCHEMA_VALID_JSON_RESPONSES: dict[str, dict[str, Any]] = {
    "incident_triage_report": {
        "incident_id": "INC-2026-1289",
        "service": "v41-decode-lane",
        "severity": "sev1",
        "root_cause": {
            "category": "network",
            "confidence": "high",
            "summary": "RDMA queue depth change triggered ECN bursts and retransmissions.",
        },
        "actions": [
            {
                "owner": "sre-net",
                "priority": "p0",
                "step": "Restore prior RDMA queue depth on node-04.",
                "rollback_safe": True,
            },
            {
                "owner": "serving",
                "priority": "p1",
                "step": "Verify decode tok/s returns to baseline.",
                "rollback_safe": True,
            },
        ],
    },
    "service_deployment_plan": {
        "release_id": "cuteafd-v11.0-rc2",
        "target_env": "production",
        "stages": [
            {
                "name": "canary",
                "traffic_pct": 5,
                "auto_rollback": True,
                "checks": ["ttft_p99", "error_rate"],
            },
            {
                "name": "ramp_25",
                "traffic_pct": 25,
                "auto_rollback": True,
                "checks": ["decode_tok_s"],
            },
            {
                "name": "full",
                "traffic_pct": 100,
                "auto_rollback": False,
                "checks": ["thermal_ok"],
            },
        ],
        "approvals": [
            {"role": "sre", "required": True},
            {"role": "release_manager", "required": True},
        ],
    },
    "code_review_findings": {
        "verdict": "changes_requested",
        "risk": "high",
        "findings": [
            {
                "file": "scheduler.rs",
                "line": 2705,
                "severity": "blocker",
                "category": "correctness",
                "detail": "Probe rows recorded before later member failure could trigger retry.",
            },
            {
                "file": "serve.rs",
                "line": 120,
                "severity": "important",
                "category": "style",
                "detail": "Comment claimed RequestFailure only fired pre-execution.",
            },
        ],
    },
    "api_contract_audit": {
        "endpoint": "/v1/chat/completions",
        "method": "POST",
        "backward_compatible": False,
        "changes": [
            {
                "field": "grammar_trace_id",
                "kind": "added",
                "migration": "Optional response metadata; older clients ignore it.",
            },
            {
                "field": "deprecated_mode",
                "kind": "removed",
                "migration": "Remove deprecated_mode from client requests.",
            },
        ],
        "status_codes": [200, 400, 503],
    },
    "compact_telemetry_record": {
        "schema_version": 1,
        "host": "raptor",
        "gpu_index": 1,
        "thermal_state": "warm",
        "throttle_active": False,
        "power_cap_w": 425,
        "temp_c": 74,
        "action": "log",
    },
    "compact_alert_batch": {
        "version": 2,
        "cluster": "prod-us",
        "items": [
            {"code": "ECC", "level": "crit", "ack": False, "retry": False},
            {"code": "RDMA_DROP", "level": "warn", "ack": True, "retry": True},
            {"code": "TEMP_HIGH", "level": "warn", "ack": True, "retry": False},
        ],
    },
    "compact_benchmark_verdict": {
        "kind": "phase0_eval",
        "family": "qwen4",
        "concurrency": 8,
        "lossless": True,
        "confounded": False,
        "gate": "GO",
        "delta_pct": 7.4,
    },
    "compact_packet_classification": {
        "protocol": "roce_v2",
        "direction": "egress",
        "priority": 3,
        "drop": False,
        "ecn": True,
        "queue_id": 5,
    },
}


def make_member(
    *,
    req_id: int = 1,
    http_request_id: str | None = None,
    grammar_kind: str = "json_schema",
    stop_ids: list[int] | None = None,
    min_tokens: int = 0,
    ignore_eos: bool = False,
    remaining_capacity: int = 128,
    in_reasoning: bool = False,
    phase: str | None = None,
    raw_draft_len: int = 5,
    verified_draft_len: int = 5,
    accepted_drafts: int = 3,
    truncation_reason: str = "none",
    grammar_truncated_at: int | None = None,
    grammar_truncated_source: str = "none",
    all_masks_none: bool = False,
    forced_unaccepted_tokens: int = 0,
) -> dict[str, Any]:
    """Build a dict matching the exact Rust `ConstrainedMemberTrace` JSON schema."""
    resolved_phase = phase if phase is not None else ("reasoning" if in_reasoning else "answer")
    out: dict[str, Any] = {
        "id": req_id,
        "grammar_kind": grammar_kind,
        "stop_ids": [151645] if stop_ids is None else stop_ids,
        "min_tokens": min_tokens,
        "ignore_eos": ignore_eos,
        "remaining_capacity": remaining_capacity,
        "in_reasoning": in_reasoning,
        "phase": resolved_phase,
        "raw_draft_len": raw_draft_len,
        "verified_draft_len": verified_draft_len,
        "accepted_drafts": accepted_drafts,
        "truncation_reason": truncation_reason,
        "grammar_truncated_at": grammar_truncated_at,
        "grammar_truncated_source": grammar_truncated_source,
        "all_masks_none": all_masks_none,
        "forced_unaccepted_tokens": forced_unaccepted_tokens,
    }
    if http_request_id is not None:
        out["request_id"] = http_request_id
    return out


def make_round_line(
    requests: list[dict[str, Any]],
    *,
    family: str = "qwen4",
    lane: int = 0,
) -> str:
    """Serialize one exact Rust `ConstrainedRoundRecord` JSONL line."""
    return json.dumps(
        {
            "type": "constrained_round",
            "family": family,
            "lane": lane,
            "requests": requests,
        }
    )


def make_draft_round_line(
    members: list[tuple[int, str, int, int]],
    *,
    round_idx: int = 0,
    lane: int = 0,
    round_us: int = 12000,
    draft_us: int = 1500,
    verify_us: int = 10000,
) -> str:
    """Serialize one exact Rust `draft_round` JSONL line (maps engine `id` -> HTTP `request_id`)."""
    return json.dumps(
        {
            "type": "draft_round",
            "round": round_idx,
            "lane": lane,
            "policy": "history",
            "block": 6,
            "round_us": round_us,
            "draft_us": draft_us,
            "verify_us": verify_us,
            "requests": [
                {
                    "id": eid,
                    "request_id": hid,
                    "proposed": prop,
                    "accepted_drafts": acc,
                    "censored": False,
                    "positions": [],
                }
                for eid, hid, prop, acc in members
            ],
        }
    )


# ---------------------------------------------------------------------------
# Pure Unit Tests (Stdlib, Schema Validation, Strict Parsing, Phase 2a/2b Math)
# ---------------------------------------------------------------------------


def test_harness_uses_stdlib_only_imports():
    tree = ast.parse(HARNESS_PATH.read_text(encoding="utf-8"))
    stdlib = sys.stdlib_module_names
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    non_stdlib = sorted(m for m in imported if m not in stdlib)
    assert non_stdlib == [], f"Harness must be stdlib-only, found non-stdlib imports: {non_stdlib}"


def test_builtin_suites_satisfy_strict_json_schema_and_control_contract():
    suites = p0.build_suites()
    assert set(suites.keys()) == set(p0.DEFAULT_SUITES)
    for name in ("strict_json_schema", "compact_json_extraction"):
        assert len(suites[name]) >= 4
        for case in suites[name]:
            assert case.constrained is True
            assert case.expected_grammar_kind == "json_schema"
            assert case.response_format is not None
            js = case.response_format["json_schema"]
            assert js["strict"] is True
            p0.validate_strict_json_schema(js["schema"], f"{name}.{case.case_id}")
            # Confirm every mock response fixture validates cleanly against the real schema.
            fixture = _SCHEMA_VALID_JSON_RESPONSES[js["name"]]
            p0.validate_json_against_schema(fixture, js["schema"], "$")

    for name, expected_choice in (("tool_call_required", "required"), ("tool_call_auto", "auto")):
        assert len(suites[name]) >= 4
        for case in suites[name]:
            assert case.constrained is True
            assert case.expected_grammar_kind == "tool_call"
            assert case.tool_choice == expected_choice
            assert case.tools and len(case.tools) >= 3
            for tool in case.tools:
                fn = tool["function"]
                assert fn["strict"] is True
                p0.validate_strict_json_schema(fn["parameters"], f"{name}.{fn['name']}")

    constrained_prompts = {
        c.prompt for c in suites["strict_json_schema"] + suites["compact_json_extraction"]
    }
    control_prompts = {c.prompt for c in suites["unconstrained_control"]}
    assert control_prompts == constrained_prompts


def test_json_schema_instance_validator_catches_all_violation_classes():
    schema = p0._COMPACT_EXTRACTION_SCHEMAS["telemetry_record"]["schema"]
    valid = dict(_SCHEMA_VALID_JSON_RESPONSES["compact_telemetry_record"])
    p0.validate_json_against_schema(valid, schema)

    # Missing required property
    missing_req = dict(valid)
    del missing_req["action"]
    with pytest.raises(ValueError, match="missing required key"):
        p0.validate_json_against_schema(missing_req, schema)

    # Disallowed additionalProperties
    extra_prop = dict(valid, extra_field=1)
    with pytest.raises(ValueError, match="additionalProperties"):
        p0.validate_json_against_schema(extra_prop, schema)

    # Invalid enum value
    bad_enum = dict(valid, host="unknown_host")
    with pytest.raises(ValueError, match="not in enum"):
        p0.validate_json_against_schema(bad_enum, schema)

    # Python bool MUST NOT satisfy integer or integer enum [1]!
    bool_as_int = dict(valid, schema_version=True)
    with pytest.raises(ValueError, match="not in enum|expected type"):
        p0.validate_json_against_schema(bool_as_int, schema)


def test_parse_exact_rust_trace_lines_and_request_id_bridge():
    lines = [
        make_draft_round_line([(11, "http-uuid-11", 6, 4), (12, "http-uuid-12", 7, 0)], round_idx=0, round_us=12500),
        make_round_line(
            [
                make_member(
                    req_id=11,
                    grammar_kind="json_schema",
                    in_reasoning=True,
                    phase="reasoning",
                    raw_draft_len=6,
                    verified_draft_len=6,
                    accepted_drafts=4,
                    all_masks_none=True,
                ),
                make_member(
                    req_id=12,
                    grammar_kind="tool_call",
                    in_reasoning=False,
                    phase="answer",
                    raw_draft_len=7,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    truncation_reason="grammar_violation",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                    forced_unaccepted_tokens=1,
                ),
            ],
            family="deepseek_v41",
            lane=1,
        ),
        json.dumps({"cycle_ms": 15.0, "draft_ms": 2.0, "verify_ms": 12.0, "seqs": 2, "rows": 8, "ids": [11, 12]}),
        # Prefixed log line wrapping a valid JSON record should still parse cleanly.
        "2026-12-25T10:00:00Z INFO trace: " + make_round_line([make_member(req_id=12, accepted_drafts=2)], family="qwen4"),
    ]
    parsed = p0.parse_trace_lines(lines)
    assert parsed.constrained_round_records == 2
    assert parsed.draft_round_records == 1
    assert parsed.families == ["deepseek_v41", "qwen4"]
    assert len(parsed.members) == 3
    assert len(parsed.timings) == 2
    assert parsed.members[0].http_request_id == "http-uuid-11"
    assert parsed.members[1].http_request_id == "http-uuid-12"
    assert parsed.members[2].http_request_id == "http-uuid-12"
    assert parsed.timings[0].http_request_ids == ("http-uuid-11", "http-uuid-12")
    assert parsed.timings[1].http_request_ids == ("http-uuid-11", "http-uuid-12")

    # Conflicting engine_id -> http_request_id mapping MUST fail closed.
    bad_lines = [
        make_draft_round_line([(11, "uuid-A", 4, 2)], round_idx=0),
        make_draft_round_line([(11, "uuid-B", 4, 2)], round_idx=1),
    ]
    with pytest.raises(p0.TraceDataError, match="conflicting request_ids"):
        p0.parse_trace_lines(bad_lines)


@pytest.mark.parametrize(
    "missing_field",
    [
        "grammar_truncated_at",
        "grammar_truncated_source",
        "accepted_drafts",
        "raw_draft_len",
        "remaining_capacity",
        "phase",
        "forced_unaccepted_tokens",
        "truncation_reason",
    ],
)
def test_blocker3_missing_required_trace_field_fails_closed_no_data_exit1(
    tmp_path: Path, missing_field: str
):
    member = make_member(req_id=1)
    del member[missing_field]
    trace_path = tmp_path / f"missing_{missing_field}.jsonl"
    trace_path.write_text(make_round_line([member]) + "\n", encoding="utf-8")
    json_out = tmp_path / "out.json"

    with pytest.raises(p0.TraceDataError, match=missing_field):
        p0.parse_trace_file(trace_path)

    rc = p0.main(["analyze", "--trace-file", str(trace_path), "--json-out", str(json_out)])
    assert rc == 1
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["decision"]["status"] == "NO_DATA"
    assert rep["decision"]["phase2a"] == "NO_DATA"
    assert rep["decision"]["phase2b"] == "NO_DATA"
    assert any(missing_field in r for r in rep["decision"]["no_data_reasons"])


def test_blocker3_missing_empty_corrupt_and_under_min_rounds_return_no_data_exit1(tmp_path: Path):
    # 1. Wrong/non-existent trace path -> NO_DATA + exit 1 (NEVER NO-GO + exit 0!)
    out1 = tmp_path / "missing.json"
    rc1 = p0.main(["analyze", "--trace-file", str(tmp_path / "does_not_exist.jsonl"), "--json-out", str(out1)])
    assert rc1 == 1
    rep1 = json.loads(out1.read_text(encoding="utf-8"))
    assert rep1["decision"]["status"] == "NO_DATA"
    assert rep1["decision"]["phase2a"] == "NO_DATA"
    assert rep1["decision"]["phase2b"] == "NO_DATA"

    # 2. Empty trace file (e.g. server still live / unflushed 256 KiB BufWriter) -> NO_DATA + exit 1
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    out2 = tmp_path / "empty_out.json"
    rc2 = p0.main(["analyze", "--trace-file", str(empty), "--json-out", str(out2)])
    assert rc2 == 1
    rep2 = json.loads(out2.read_text(encoding="utf-8"))
    assert rep2["decision"]["status"] == "NO_DATA"

    # 3. Truncated/corrupt JSON line -> NO_DATA + exit 1
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text('{"type":"constrained_round","family":"qwen4","requests":[\n', encoding="utf-8")
    out3 = tmp_path / "corrupt_out.json"
    rc3 = p0.main(["analyze", "--trace-file", str(corrupt), "--json-out", str(out3)])
    assert rc3 == 1
    assert json.loads(out3.read_text(encoding="utf-8"))["decision"]["status"] == "NO_DATA"

    # 4. Under-minimum rounds (3 rounds < default min_rounds_per_suite=10) -> NO_DATA + exit 1
    short = tmp_path / "short.jsonl"
    short.write_text(
        "\n".join(make_round_line([make_member(req_id=1, accepted_drafts=3)]) for _ in range(3)) + "\n",
        encoding="utf-8",
    )
    out4 = tmp_path / "short_out.json"
    rc4 = p0.main(["analyze", "--trace-file", str(short), "--json-out", str(out4)])
    assert rc4 == 1
    rep4 = json.loads(out4.read_text(encoding="utf-8"))
    assert rep4["decision"]["status"] == "NO_DATA"
    assert rep4["decision"]["phase2a"] == "NO_DATA"
    assert rep4["decision"]["phase2b"] == "NO_DATA"
    assert any("min_rounds_per_suite" in r for r in rep4["decision"]["no_data_reasons"])

    # 5. Unmatched request_id between run report and trace -> NO_DATA + exit 1
    run_rep_path = tmp_path / "unmatched_run.json"
    run_rep_path.write_text(
        json.dumps(
            {
                "suite_runs": [{"slice": "strict_json_schema_c1", "suite": "strict_json_schema", "concurrency": 1}],
                "cases": [
                    {
                        "suite": "strict_json_schema",
                        "concurrency": 1,
                        "case_id": "incident_triage",
                        "constrained": True,
                        "expected_grammar_kind": "json_schema",
                        "request_id": "uuid-never-in-trace",
                        "finish_reason": "stop",
                    }
                ],
                "warmup_request_ids": [],
            }
        ),
        encoding="utf-8",
    )
    other_trace = tmp_path / "other_trace.jsonl"
    other_trace.write_text(
        "\n".join(
            [
                make_draft_round_line([(1, "uuid-different", 6, 3)], round_idx=i)
                + "\n"
                + make_round_line([make_member(req_id=1, accepted_drafts=3)])
                for i in range(12)
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out5 = tmp_path / "unmatched_out.json"
    rc5 = p0.main(
        [
            "analyze",
            "--report",
            str(run_rep_path),
            "--trace-file",
            str(other_trace),
            "--json-out",
            str(out5),
        ]
    )
    assert rc5 == 1
    rep5 = json.loads(out5.read_text(encoding="utf-8"))
    assert rep5["decision"]["status"] == "NO_DATA"
    assert any("zero matching constrained_round records" in r for r in rep5["decision"]["no_data_reasons"])


def test_phase2b_never_credits_copy_or_later_indices_or_non_violation_reasons():
    lines = [
        *[
            make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)])
            for _ in range(4)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        raw_draft_len=6,
                        verified_draft_len=0,
                        accepted_drafts=0,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=0,
                        grammar_truncated_source="copy",
                    )
                ]
            )
            for _ in range(5)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        raw_draft_len=6,
                        verified_draft_len=idx,
                        accepted_drafts=idx,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=idx,
                        grammar_truncated_source="neural",
                    )
                ]
            )
            for idx in (1, 2, 1, 2, 3)
        ],
        make_round_line(
            [
                make_member(
                    req_id=1,
                    raw_draft_len=5,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    truncation_reason="stop_token",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                )
            ]
        ),
        make_round_line(
            [
                make_member(
                    req_id=1,
                    raw_draft_len=5,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    truncation_reason="shadow_error",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                )
            ]
        ),
    ]
    parsed = p0.parse_trace_lines(lines)
    res = p0.analyze_trace_slice("non_eligible", parsed, min_rounds_per_suite=1)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert ans["total_grammar_violations"] == 10
    assert ans["eligible_at0_neural_rounds"] == 0
    assert ans["excluded_violations"]["at0_copy"] == 5
    assert ans["excluded_violations"]["later_index_neural"] == 5
    assert ans["capacity_bounded_estimated_credit_tokens"] == 0.0
    assert ans["raw_draft_len_upper_bound_credit_tokens"] == 0.0
    assert p2b["estimated_gain_pct"] == 0.0
    assert p2b["raw_draft_len_upper_bound_pct"] == 0.0
    assert p2b["verdict"] == "NO-GO"


def test_phase2b_splits_reasoning_and_answer_and_uses_post_reasoning_comparator():
    lines = [
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        in_reasoning=True,
                        phase="reasoning",
                        raw_draft_len=5,
                        verified_draft_len=5,
                        accepted_drafts=1,
                    )
                ]
            )
            for _ in range(20)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        in_reasoning=True,
                        phase="reasoning",
                        raw_draft_len=5,
                        verified_draft_len=0,
                        accepted_drafts=0,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=0,
                        grammar_truncated_source="neural",
                    )
                ]
            )
            for _ in range(2)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        in_reasoning=False,
                        phase="answer",
                        raw_draft_len=6,
                        verified_draft_len=6,
                        accepted_drafts=4,
                    )
                ]
            )
            for _ in range(4)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        in_reasoning=False,
                        phase="answer",
                        raw_draft_len=6,
                        verified_draft_len=0,
                        accepted_drafts=0,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=0,
                        grammar_truncated_source="neural",
                        remaining_capacity=100,
                    )
                ]
            )
            for _ in range(2)
        ],
    ]
    parsed = p0.parse_trace_lines(lines)
    res = p0.analyze_trace_slice("reasoning_answer_split", parsed, min_rounds_per_suite=1)

    assert res["phases"]["reasoning"]["emitted_tokens"] == 42
    assert res["phases"]["answer"]["emitted_tokens"] == 22
    assert res["constrained"]["emitted_tokens"] == 64

    p2b = res["phase2b"]
    assert p2b["answer_phase"]["comparator"]["workload_uncut_mean_accepted"] == pytest.approx(4.0)
    assert p2b["reasoning_phase"]["comparator"]["workload_uncut_mean_accepted"] == pytest.approx(1.0)
    # Estimated gain (uncut mean 4.0): 2 * 4.0 / 64 = 12.5%
    assert p2b["answer_phase"]["capacity_bounded_estimated_credit_tokens"] == pytest.approx(8.0)
    assert p2b["estimated_gain_pct"] == pytest.approx(100.0 * 8.0 / 64.0)
    # True raw_draft_len upper bound (raw_draft_len 6): 2 * 6.0 / 64 = 18.75%
    assert p2b["answer_phase"]["raw_draft_len_upper_bound_credit_tokens"] == pytest.approx(12.0)
    assert p2b["raw_draft_len_upper_bound_pct"] == pytest.approx(100.0 * 12.0 / 64.0)
    assert p2b["verdict"] == "GO"


def test_important7_honest_estimated_gain_vs_true_raw_draft_len_upper_bound():
    # Uncut mean = 2.0 while raw_draft_len = 6 -> uncut-mean estimate is 1/3 of true raw_draft_len UB!
    lines = [
        *[
            make_round_line(
                [make_member(req_id=1, raw_draft_len=6, verified_draft_len=6, accepted_drafts=2, remaining_capacity=100)]
            )
            for _ in range(10)
        ],
        # 2 eligible rounds: one with plenty of capacity (ub=6, est=2), one with remaining_capacity=4 (cap=3 -> ub=3, est=2).
        make_round_line(
            [
                make_member(
                    req_id=1,
                    raw_draft_len=6,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    remaining_capacity=100,
                    truncation_reason="grammar_violation",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                )
            ]
        ),
        make_round_line(
            [
                make_member(
                    req_id=1,
                    raw_draft_len=6,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    remaining_capacity=4,
                    truncation_reason="grammar_violation",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                )
            ]
        ),
    ]
    parsed = p0.parse_trace_lines(lines)
    report = p0.evaluate_phase0_report({"s": parsed}, min_rounds_per_suite=1)
    p2b = report["slices"]["s"]["phase2b"]

    # Emitted: 10*(1+2) + 2*(1+0) = 32
    # Est credit: 2 + 2 = 4 -> 12.5%
    # True raw_draft_len UB credit: min(6, 99) + min(6, 3) = 6 + 3 = 9 -> 28.125%
    assert p2b["estimated_gain_pct"] == pytest.approx(100.0 * 4.0 / 32.0)
    assert p2b["raw_draft_len_upper_bound_pct"] == pytest.approx(100.0 * 9.0 / 32.0)
    assert p2b["raw_draft_len_upper_bound_pct"] > p2b["estimated_gain_pct"]
    # Confirm old misleading "ceiling" keys are gone.
    for key in p2b:
        assert "ceiling" not in key
    for key in report["decision"]:
        assert "ceiling" not in key

    md = p0.render_markdown_report(report)
    assert "Estimated Phase 2b Gain (uncut-mean model)" in md
    assert "raw_draft_len" in md
    assert "Raw-Draft UB" in md


def test_phase2b_bounds_credit_by_remaining_capacity_upper_bound():
    lines = [
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        raw_draft_len=6,
                        verified_draft_len=6,
                        accepted_drafts=5,
                        remaining_capacity=100,
                    )
                ]
            )
            for _ in range(10)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        raw_draft_len=6,
                        verified_draft_len=0,
                        accepted_drafts=0,
                        remaining_capacity=rem,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=0,
                        grammar_truncated_source="neural",
                    )
                ]
            )
            for rem in (2, 1, 0)
        ],
    ]
    parsed = p0.parse_trace_lines(lines)
    res = p0.analyze_trace_slice("capacity_clamped", parsed, min_rounds_per_suite=1)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert ans["capacity_clamped_rounds"] == 3
    assert ans["unbounded_estimated_credit_tokens"] == pytest.approx(15.0)
    assert ans["capacity_bounded_estimated_credit_tokens"] == pytest.approx(1.0)
    assert ans["raw_draft_len_upper_bound_credit_tokens"] == pytest.approx(1.0)
    assert p2b["net_estimated_gain"] == pytest.approx(1.0 / 63.0)
    assert p2b["net_raw_draft_len_upper_bound"] == pytest.approx(1.0 / 63.0)
    assert p2b["verdict"] == "NO-GO"


def test_phase2b_handles_missing_answer_comparator_explicitly():
    lines = [
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        in_reasoning=True,
                        phase="reasoning",
                        raw_draft_len=5,
                        verified_draft_len=5,
                        accepted_drafts=1,
                    )
                ]
            )
            for _ in range(10)
        ],
        *[
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        in_reasoning=False,
                        phase="answer",
                        raw_draft_len=4,
                        verified_draft_len=0,
                        accepted_drafts=0,
                        remaining_capacity=30,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=0,
                        grammar_truncated_source="neural",
                    )
                ]
            )
            for _ in range(3)
        ],
    ]
    parsed = p0.parse_trace_lines(lines)
    res = p0.analyze_trace_slice("all_answer_collapsed", parsed, min_rounds_per_suite=1)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert p2b["missing_answer_comparator"] is True
    assert ans["comparator"]["status"] == "missing_comparator_raw_draft_len_fallback"
    assert ans["comparator"]["uncut_active_rounds"] == 0
    assert ans["comparator"]["eligible_using_missing_fallback"] == 3
    assert ans["capacity_bounded_estimated_credit_tokens"] == pytest.approx(12.0)
    assert ans["raw_draft_len_upper_bound_credit_tokens"] == pytest.approx(12.0)
    assert p2b["verdict"] == "GO"


def test_phase2b_mask_overhead_flips_borderline_go_to_nogo_at_c16():
    lines: list[str] = []
    for _ in range(27):
        lines.append(
            make_round_line(
                [
                    make_member(req_id=i, raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)
                    for i in range(16)
                ]
            )
        )
    for _ in range(2):
        lines.append(
            make_round_line(
                [
                    make_member(
                        req_id=i,
                        raw_draft_len=6,
                        verified_draft_len=0,
                        accepted_drafts=0,
                        truncation_reason="grammar_violation",
                        grammar_truncated_at=0,
                        grammar_truncated_source="neural",
                    )
                    for i in range(16)
                ]
            )
        )
    lines.append(json.dumps({"cycle_ms": 10.0, "seqs": 16, "rows": 64}))
    parsed = p0.parse_trace_lines(lines)

    c16_fast = p0.analyze_trace_slice("c16_10ms", parsed, mask_overhead_us_per_req=50.0, min_rounds_per_suite=1)
    assert c16_fast["phase2b"]["gross_estimated_gain"] == pytest.approx(8.0 / 137.0)
    assert c16_fast["timing"]["estimated_mask_overhead_ms"] == pytest.approx(0.8)
    assert c16_fast["phase2b"]["net_estimated_gain"] < 0.0
    assert c16_fast["phase2b"]["verdict"] == "NO-GO"

    c16_slow = p0.analyze_trace_slice(
        "c16_200ms",
        parsed,
        mask_overhead_us_per_req=50.0,
        round_ms_override=200.0,
        min_rounds_per_suite=1,
    )
    assert c16_slow["phase2b"]["net_estimated_gain"] > 0.05
    assert c16_slow["phase2b"]["verdict"] == "GO"


def test_phase2a_go_vs_nogo_flip():
    def build(forced_total: int) -> dict[str, Any]:
        lines = [
            make_round_line(
                [
                    make_member(
                        req_id=1,
                        accepted_drafts=4,
                        forced_unaccepted_tokens=(forced_total if i == 0 else 0),
                    )
                ]
            )
            for i in range(20)
        ]
        return p0.analyze_trace_slice(f"f{forced_total}", p0.parse_trace_lines(lines), min_rounds_per_suite=1)

    nogo = build(4)  # 4/100 = 4.0% < 5.0%
    go = build(5)  # 5/100 = 5.0% >= 5.0%
    assert nogo["phase2a"]["whole_request_forced_unaccepted_rate"] == pytest.approx(0.04)
    assert nogo["phase2a"]["verdict"] == "NO-GO"
    assert go["phase2a"]["whole_request_forced_unaccepted_rate"] == pytest.approx(0.05)
    assert go["phase2a"]["verdict"] == "GO"


# ---------------------------------------------------------------------------
# Realistic Local HTTP Mock Server (Buffered Post-Shutdown Trace + Schema-Valid JSON + SSE)
# ---------------------------------------------------------------------------


class _PooledHTTPServer(http.server.ThreadingHTTPServer):
    """ThreadingHTTPServer with a realistic listen backlog so C16 tests never drop SYNs."""

    request_queue_size = 128


class _MockCuteAfdServer:
    """Real local stdlib HTTP mock of CuteAFD `/v1/*`.

    Faithfully mirrors production CuteAFD invariants (`claude #4719`):
      - Emits schema-valid JSON matching every built-in strict schema & tool schema.
      - Buffers ALL `draft_round` + `constrained_round` trace lines in memory and
        flushes to `trace_file` ONLY on server shutdown (`__exit__`) — matching
        the 256 KiB `BufWriter` in `speculation_trace.rs:115,126`.
      - Returns `usage.speculation` (`request_id`, `proposed`, `accepted`, `cycles`)
        only when `speculation_enabled=True`.
      - Supports SSE streaming (`stream=True`) with separate prefill + decode delays.
      - Returns realistic `/v1/thermal` `now_s`, `current.gpus[].power_limit_w`, and
        `window.gpus[].power_limit_w`.
      - Tracks real concurrent `peak_inflight` requests on the server.
    """

    def __init__(
        self,
        *,
        model_id: str = "mock-qwen4",
        trace_file: Path | None = None,
        speculation_enabled: bool = True,
        prefill_delay_s: float = 0.0,
        decode_delay_s: float = 0.0,
        power_limit_w: float = 425.0,
        power_limit_w_after: float | None = None,
        mutate_case: str | None = None,
        mutate_mode: str = "content",
        wrong_grammar_kind: str | None = None,
        expected_api_key: str | None = None,
        concurrency_barrier: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.trace_file = trace_file
        self.speculation_enabled = speculation_enabled
        self.prefill_delay_s = prefill_delay_s
        self.decode_delay_s = decode_delay_s
        self.power_limit_w = power_limit_w
        self.power_limit_w_after = power_limit_w_after
        self.mutate_case = mutate_case
        self.mutate_mode = mutate_mode
        self.wrong_grammar_kind = wrong_grammar_kind
        self.expected_api_key = expected_api_key
        self._barrier_target = concurrency_barrier
        self._barrier_event = threading.Event() if concurrency_barrier is not None else None

        self.requests_seen: list[dict[str, Any]] = []
        self.auth_headers_seen: list[str | None] = []
        self.peak_inflight = 0
        self._current_inflight = 0
        self._lock = threading.Lock()
        self._trace_buffer: list[str] = []
        self._stats_constrained_rounds = 0
        self._stats_violations = 0
        self._stats_forced = 0
        self._stats_draft_rounds = 0
        self._stats_verified_drafts = 0
        self._stats_accepted_drafts = 0
        self._req_counter = 0
        self._start_t = time.monotonic()
        self._thermal_queries = 0

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _check_auth(self) -> bool:
                auth = self.headers.get("Authorization")
                with parent._lock:
                    parent.auth_headers_seen.append(auth)
                if parent.expected_api_key is not None:
                    if auth != f"Bearer {parent.expected_api_key}":
                        self._send_json({"error": "unauthorized"}, code=401)
                        return False
                return True

            def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if not self._check_auth():
                    return
                parsed_url = urllib.parse.urlparse(self.path)
                if parsed_url.path == "/v1/models":
                    self._send_json({"data": [{"id": parent.model_id}]})
                elif parsed_url.path == "/v1/stats":
                    with parent._lock:
                        if parent.speculation_enabled:
                            draft_policy: Any = {
                                "policy": "history",
                                "rounds": parent._stats_draft_rounds,
                                "verified_drafts": parent._stats_verified_drafts,
                                "accepted_drafts": parent._stats_accepted_drafts,
                                "constrained": {
                                    "constrained_rounds": parent._stats_constrained_rounds,
                                    "grammar_truncated_rounds": parent._stats_violations,
                                    "stop_truncated_rounds": 0,
                                    "all_masks_none_rounds": 0,
                                    "forced_unaccepted_tokens": parent._stats_forced,
                                },
                            }
                        else:
                            draft_policy = None
                        self._send_json({"draft_policy": draft_policy})
                elif parsed_url.path == "/v1/thermal":
                    with parent._lock:
                        parent._thermal_queries += 1
                        qnum = parent._thermal_queries
                    now_s = time.monotonic() - parent._start_t
                    lo_w = parent.power_limit_w
                    hi_w = parent.power_limit_w_after if parent.power_limit_w_after is not None else lo_w
                    cur_w = hi_w if (qnum >= 2 and parent.power_limit_w_after is not None) else lo_w
                    payload: dict[str, Any] = {
                        "now_s": round(now_s, 3),
                        "available": True,
                        "current": {
                            "queried_s": round(now_s, 3),
                            "gpus": [
                                {
                                    "index": 0,
                                    "uuid": "GPU-mock-0",
                                    "name": "RTX PRO 6000",
                                    "power_w": cur_w - 40.0,
                                    "power_limit_w": cur_w,
                                    "temperature_c": 61,
                                    "sm_clock_mhz": 2400,
                                    "throttling": [],
                                }
                            ],
                        },
                    }
                    qs = urllib.parse.parse_qs(parsed_url.query)
                    if "from" in qs:
                        payload["window"] = {
                            "from_s": float(qs["from"][0]),
                            "to_s": round(now_s, 3),
                            "seconds": max(0.001, now_s - float(qs["from"][0])),
                            "gpus": [
                                {
                                    "index": 0,
                                    "uuid": "GPU-mock-0",
                                    "throttle_s": {
                                        "sw_power_cap": 0.0,
                                        "sw_thermal": 0.0,
                                        "hw_thermal": 0.0,
                                        "hw_power_brake": 0.0,
                                    },
                                    "power_limit_w": {
                                        "min": min(lo_w, hi_w),
                                        "max": max(lo_w, hi_w),
                                        "mean": 0.5 * (lo_w + hi_w),
                                    },
                                }
                            ],
                        }
                    self._send_json(payload)
                else:
                    self._send_json({"error": "not found"}, code=404)

            def do_POST(self) -> None:
                if not self._check_auth():
                    return
                if self.path != "/v1/chat/completions":
                    self._send_json({"error": "not found"}, code=404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))

                with parent._lock:
                    parent._current_inflight += 1
                    if parent._current_inflight > parent.peak_inflight:
                        parent.peak_inflight = parent._current_inflight
                    if (
                        parent._barrier_target is not None
                        and parent._barrier_event is not None
                        and parent._current_inflight >= parent._barrier_target
                    ):
                        parent._barrier_event.set()
                try:
                    if parent._barrier_event is not None and not parent._barrier_event.is_set():
                        parent._barrier_event.wait(timeout=5.0)
                    if parent.prefill_delay_s > 0:
                        time.sleep(parent.prefill_delay_s)

                    prompt = body["messages"][0]["content"]
                    has_schema = "response_format" in body
                    has_tools = "tools" in body
                    thinking_disabled = body.get("enable_thinking") is False
                    finish_reason = "stop"
                    reasoning_content = "" if thinking_disabled else "Checking constraints carefully."
                    content = ""
                    tool_calls: list[dict[str, Any]] | None = None

                    if has_schema:
                        schema_name = body["response_format"]["json_schema"]["name"]
                        content = json.dumps(
                            _SCHEMA_VALID_JSON_RESPONSES[schema_name],
                            separators=(",", ":"),
                        )
                    elif has_tools:
                        finish_reason = "tool_calls"
                        tool_calls = [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "query_metrics",
                                    "arguments": json.dumps(
                                        {
                                            "metric": "ttft_ms",
                                            "host": "node-gpu-01",
                                            "window_minutes": 30,
                                            "aggregation": "p99",
                                        },
                                        separators=(",", ":"),
                                    ),
                                },
                            }
                        ]
                    else:
                        content = "Unconstrained response matching prompt."

                    # Deterministic synthetic token IDs derived from output payload.
                    sig = f"{reasoning_content}|{content}|{json.dumps(tool_calls)}".encode("utf-8")
                    token_ids = [1000 + b for b in sig[:24]]

                    should_mutate = parent.mutate_case is not None and (
                        parent.mutate_case == "*" or parent.mutate_case in prompt
                    )
                    if should_mutate:
                        if parent.mutate_mode == "content":
                            # Keep JSON valid for schema if possible, or mutate a string value.
                            if has_schema:
                                obj = json.loads(content)
                                if "service" in obj:
                                    obj["service"] = obj["service"] + "-MUT"
                                elif "release_id" in obj:
                                    obj["release_id"] = obj["release_id"] + "-MUT"
                                content = json.dumps(obj, separators=(",", ":"))
                            else:
                                content = content + "X"
                        elif parent.mutate_mode == "bad_schema":
                            content = json.dumps({"schema": "wrong", "ok": True}, separators=(",", ":"))
                        elif parent.mutate_mode == "bad_json":
                            content = "{not valid json"
                        elif parent.mutate_mode == "finish_reason":
                            finish_reason = "length"
                        elif parent.mutate_mode == "reasoning":
                            reasoning_content = "Diverged reasoning."
                        elif parent.mutate_mode == "tool_calls" and tool_calls:
                            tool_calls[0]["function"]["arguments"] = json.dumps(
                                {
                                    "metric": "decode_tok_s",
                                    "host": "node-gpu-01",
                                    "window_minutes": 30,
                                    "aggregation": "p99",
                                },
                                separators=(",", ":"),
                            )
                        elif parent.mutate_mode == "token_ids":
                            token_ids = list(token_ids)
                            token_ids[3] = token_ids[3] + 99

                    http_rid = str(uuid.uuid4())
                    with parent._lock:
                        parent.requests_seen.append(body)
                        parent._req_counter += 1
                        req_id = parent._req_counter

                        usage_spec: dict[str, Any] | None = None
                        if parent.speculation_enabled:
                            usage_spec = {
                                "request_id": http_rid,
                                "proposed": 17,
                                "accepted": 6,
                                "cycles": 3,
                            }
                            parent._stats_draft_rounds += 3
                            parent._stats_verified_drafts += 17
                            parent._stats_accepted_drafts += 6

                            if has_schema or has_tools:
                                gkind = parent.wrong_grammar_kind or (
                                    "json_schema" if has_schema else "tool_call"
                                )
                                parent._stats_constrained_rounds += 3
                                parent._stats_violations += 1
                                parent._stats_forced += 3 if "compact" in prompt else 0
                                if parent.trace_file is not None:
                                    # Buffer in memory — DO NOT flush until server shutdown!
                                    parent._trace_buffer.extend(
                                        [
                                            make_draft_round_line([(req_id, http_rid, 5, 2)], round_idx=req_id * 10 + 0, round_us=12000),
                                            make_round_line(
                                                [
                                                    make_member(
                                                        req_id=req_id,
                                                        grammar_kind=gkind,
                                                        in_reasoning=not thinking_disabled,
                                                        phase=("answer" if thinking_disabled else "reasoning"),
                                                        raw_draft_len=5,
                                                        verified_draft_len=5,
                                                        accepted_drafts=2,
                                                    )
                                                ]
                                            ),
                                            make_draft_round_line([(req_id, http_rid, 6, 4)], round_idx=req_id * 10 + 1, round_us=12000),
                                            make_round_line(
                                                [
                                                    make_member(
                                                        req_id=req_id,
                                                        grammar_kind=gkind,
                                                        in_reasoning=False,
                                                        phase="answer",
                                                        raw_draft_len=6,
                                                        verified_draft_len=6,
                                                        accepted_drafts=4,
                                                        forced_unaccepted_tokens=(2 if "compact" in prompt else 0),
                                                    )
                                                ]
                                            ),
                                            make_draft_round_line([(req_id, http_rid, 6, 0)], round_idx=req_id * 10 + 2, round_us=12000),
                                            make_round_line(
                                                [
                                                    make_member(
                                                        req_id=req_id,
                                                        grammar_kind=gkind,
                                                        in_reasoning=False,
                                                        phase="answer",
                                                        raw_draft_len=6,
                                                        verified_draft_len=0,
                                                        accepted_drafts=0,
                                                        truncation_reason="grammar_violation",
                                                        grammar_truncated_at=0,
                                                        grammar_truncated_source="neural",
                                                        forced_unaccepted_tokens=(1 if "compact" in prompt else 0),
                                                    )
                                                ]
                                            ),
                                        ]
                                    )
                            elif parent.trace_file is not None:
                                parent._trace_buffer.extend(
                                    [
                                        make_draft_round_line([(req_id, http_rid, 6, 4)], round_idx=req_id * 10 + 0, round_us=12000),
                                        make_round_line(
                                            [
                                                make_member(
                                                    req_id=req_id,
                                                    grammar_kind="none",
                                                    raw_draft_len=6,
                                                    verified_draft_len=6,
                                                    accepted_drafts=4,
                                                )
                                            ]
                                        ),
                                        make_draft_round_line([(req_id, http_rid, 6, 4)], round_idx=req_id * 10 + 1, round_us=12000),
                                        make_round_line(
                                            [
                                                make_member(
                                                    req_id=req_id,
                                                    grammar_kind="none",
                                                    raw_draft_len=6,
                                                    verified_draft_len=6,
                                                    accepted_drafts=4,
                                                )
                                            ]
                                        ),
                                    ]
                                )

                    usage_obj: dict[str, Any] = {
                        "prompt_tokens": 32,
                        "completion_tokens": len(token_ids),
                        "total_tokens": 32 + len(token_ids),
                    }
                    if usage_spec is not None:
                        usage_obj["speculation"] = usage_spec

                    if body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-cache")
                        self.end_headers()

                        def _emit(ev: dict[str, Any]) -> None:
                            self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        # Emit first chunk immediately after prefill_delay_s (sets TTFT).
                        first_delta: dict[str, Any] = {}
                        if reasoning_content:
                            first_delta["reasoning_content"] = reasoning_content
                        elif content:
                            first_delta["content"] = content[: max(1, len(content) // 2)]
                        elif tool_calls:
                            tc = tool_calls[0]
                            args_str = tc["function"]["arguments"]
                            mid = max(1, len(args_str) // 2)
                            first_delta["tool_calls"] = [
                                {
                                    "index": 0,
                                    "id": tc["id"],
                                    "type": "function",
                                    "function": {
                                        "name": tc["function"]["name"],
                                        "arguments": args_str[:mid],
                                    },
                                }
                            ]
                        _emit(
                            {
                                "id": f"chatcmpl-{req_id}",
                                "object": "chat.completion.chunk",
                                "model": parent.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": first_delta,
                                        "finish_reason": None,
                                        "token_ids": token_ids[:4],
                                    }
                                ],
                            }
                        )

                        # Simulate decode time strictly between first token and final chunk.
                        if parent.decode_delay_s > 0:
                            time.sleep(parent.decode_delay_s)

                        second_delta: dict[str, Any] = {}
                        if reasoning_content and content:
                            second_delta["content"] = content
                        elif not reasoning_content and content:
                            second_delta["content"] = content[max(1, len(content) // 2) :]
                        if tool_calls:
                            tc = tool_calls[0]
                            args_str = tc["function"]["arguments"]
                            if reasoning_content:
                                second_delta["tool_calls"] = [
                                    {
                                        "index": 0,
                                        "id": tc["id"],
                                        "type": "function",
                                        "function": {
                                            "name": tc["function"]["name"],
                                            "arguments": args_str,
                                        },
                                    }
                                ]
                            else:
                                mid = max(1, len(args_str) // 2)
                                second_delta["tool_calls"] = [
                                    {
                                        "index": 0,
                                        "function": {"arguments": args_str[mid:]},
                                    }
                                ]

                        _emit(
                            {
                                "id": f"chatcmpl-{req_id}",
                                "object": "chat.completion.chunk",
                                "model": parent.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": second_delta,
                                        "finish_reason": finish_reason,
                                        "token_ids": token_ids[4:],
                                    }
                                ],
                            }
                        )
                        _emit(
                            {
                                "id": f"chatcmpl-{req_id}",
                                "object": "chat.completion.chunk",
                                "model": parent.model_id,
                                "choices": [],
                                "usage": usage_obj,
                            }
                        )
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    else:
                        if parent.decode_delay_s > 0:
                            time.sleep(parent.decode_delay_s)
                        msg: dict[str, Any] = {
                            "role": "assistant",
                            "content": content,
                            "reasoning_content": reasoning_content,
                        }
                        if tool_calls is not None:
                            msg["tool_calls"] = tool_calls
                        self._send_json(
                            {
                                "id": f"chatcmpl-{req_id}",
                                "object": "chat.completion",
                                "model": parent.model_id,
                                "choices": [
                                    {
                                        "index": 0,
                                        "message": msg,
                                        "finish_reason": finish_reason,
                                        "token_ids": token_ids,
                                    }
                                ],
                                "usage": usage_obj,
                            }
                        )
                finally:
                    with parent._lock:
                        parent._current_inflight -= 1

        self.httpd = _PooledHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockCuteAfdServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)
        # Flush buffered trace lines ONLY on server shutdown (simulating 256 KiB BufWriter).
        if self.trace_file is not None and self._trace_buffer:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            self.trace_file.write_text("\n".join(self._trace_buffer) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# End-to-End Integration Tests Covering Every Review #4719 Finding
# ---------------------------------------------------------------------------


def test_blocker1_post_shutdown_buffered_trace_joined_by_request_id(tmp_path: Path):
    trace_file = tmp_path / "speculation-trace.jsonl"
    off_run = tmp_path / "off_run.json"
    on_run = tmp_path / "on_run.json"
    summary_json = tmp_path / "phase0_summary.json"
    summary_md = tmp_path / "phase0_report.md"

    # Verify live `--trace-file` is no longer accepted on `run`!
    with pytest.raises(SystemExit) as exc_info:
        p0.build_parser().parse_args(["run", "--trace-file", str(trace_file)])
    assert exc_info.value.code == 2

    # 1. Run spec-OFF reference server and shut down.
    with _MockCuteAfdServer(speculation_enabled=False) as off_srv:
        rc_off = p0.main(
            [
                "run",
                "--base-url",
                off_srv.url,
                "--suites",
                "strict_json_schema",
                "tool_call_required",
                "compact_json_extraction",
                "unconstrained_control",
                "--concurrency",
                "1",
                "2",
                "--warmup",
                "1",
                "--nonce-seed",
                "777",
                "--json-out",
                str(off_run),
            ]
        )
    assert rc_off == 0

    # 2. Run spec-ON traced server; verify trace file is UNFLUSHED while server is live!
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=trace_file) as on_srv:
        rc_on = p0.main(
            [
                "run",
                "--base-url",
                on_srv.url,
                "--traced",
                "--suites",
                "strict_json_schema",
                "tool_call_required",
                "compact_json_extraction",
                "unconstrained_control",
                "--concurrency",
                "1",
                "2",
                "--warmup",
                "1",
                "--nonce-seed",
                "777",
                "--json-out",
                str(on_run),
            ]
        )
        assert rc_on == 0
        # While server is live, 256 KiB BufWriter has NOT flushed yet!
        assert not trace_file.exists() or trace_file.stat().st_size == 0

    # Server has now shut down and flushed `trace_file`!
    assert trace_file.exists() and trace_file.stat().st_size > 0

    # 3. Run post-shutdown `analyze` joining strictly by `request_id` + full 4-invariant lossless check.
    rc_analyze = p0.main(
        [
            "analyze",
            "--report",
            str(on_run),
            "--trace-file",
            str(trace_file),
            "--reference-report",
            str(off_run),
            "--json-out",
            str(summary_json),
            "--markdown-out",
            str(summary_md),
        ]
    )
    assert rc_analyze == 0
    report = json.loads(summary_json.read_text(encoding="utf-8"))
    md = summary_md.read_text(encoding="utf-8")

    assert report["decision"]["status"] == "OK"
    assert report["decision"]["real_grammar_lossless_gate"] == "PASS"
    assert report["lossless"]["passed"] is True
    assert report["lossless"]["token_ids_checked_cases"] == report["lossless"]["total_cases"]
    assert report["lossless"]["activity_checks"]["on_accepted_drafts"] > 0
    assert report["lossless"]["activity_checks"]["off_accepted_drafts"] == 0
    assert report["lossless"]["activity_checks"]["grammar_kind_verified"] is True
    assert report["lossless"]["activity_checks"]["schema_valid_all"] is True

    # Strict request_id assignment separated every suite cleanly and excluded warmup requests.
    assert report["slices"]["strict_json_schema_c1"]["constrained"]["rounds"] == 12
    assert report["slices"]["compact_json_extraction_c1"]["constrained"]["rounds"] == 12
    assert report["slices"]["unconstrained_control_c1"]["constrained"]["rounds"] == 0
    assert report["slices"]["unconstrained_control_c1"]["unconstrained"]["rounds"] == 16
    assert report["slices"]["strict_json_schema_c1"]["phase2b"]["verdict"] == "GO"
    assert report["slices"]["compact_json_extraction_c1"]["phase2a"]["verdict"] == "GO"
    assert report["decision"]["phase2a"] == "GO"
    assert report["decision"]["phase2b"] == "GO"

    assert "Estimated Phase 2b Gain (uncut-mean model)" in md
    assert "raw_draft_len" in md


def test_blocker2_rejects_two_drafts_off_wrong_grammar_and_bad_schema(tmp_path: Path):
    # (a) Two drafts-off servers with identical schema-valid outputs MUST FAIL lossless!
    off1 = tmp_path / "off1.json"
    off2 = tmp_path / "off2.json"
    with (
        _MockCuteAfdServer(speculation_enabled=False) as s1,
        _MockCuteAfdServer(speculation_enabled=False) as s2,
    ):
        assert p0.main(["run", "--base-url", s1.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(off1)]) == 0
        assert p0.main(["run", "--base-url", s2.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(off2)]) == 0

    cmp_off_off = p0.compare_lossless_reports(
        json.loads(off1.read_text(encoding="utf-8")),
        json.loads(off2.read_text(encoding="utf-8")),
        candidate_trace=None,
    )
    assert cmp_off_off["passed"] is False
    kinds = {f["kind"] for f in cmp_off_off["failures"]}
    assert "drafts_inactive_on_arm" in kinds
    assert "missing_candidate_trace" in kinds

    # (b) Wrong grammar_kind emitted in trace ("none" when "json_schema" expected) MUST FAIL!
    on_wrong_g = tmp_path / "on_wrong_g.json"
    wrong_trace = tmp_path / "wrong_g.jsonl"
    with _MockCuteAfdServer(
        speculation_enabled=True, trace_file=wrong_trace, wrong_grammar_kind="none"
    ) as s_wrong:
        assert p0.main(["run", "--base-url", s_wrong.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(on_wrong_g)]) == 0

    rc_wrong_g = p0.main(
        ["compare-lossless", str(off1), str(on_wrong_g), "--candidate-trace", str(wrong_trace)]
    )
    assert rc_wrong_g == 1
    cmp_wrong_g = p0.compare_lossless_reports(
        json.loads(off1.read_text(encoding="utf-8")),
        json.loads(on_wrong_g.read_text(encoding="utf-8")),
        candidate_trace=p0.parse_trace_file(wrong_trace),
    )
    assert cmp_wrong_g["passed"] is False
    assert any(f["kind"] == "grammar_inactive" for f in cmp_wrong_g["failures"])

    # (c) Schema-violating JSON (even if valid JSON AND identical on both arms!) MUST FAIL!
    bad_off = tmp_path / "bad_off.json"
    bad_on = tmp_path / "bad_on.json"
    bad_trace = tmp_path / "bad_trace.jsonl"
    with (
        _MockCuteAfdServer(speculation_enabled=False, mutate_case="*", mutate_mode="bad_schema") as s_boff,
        _MockCuteAfdServer(speculation_enabled=True, trace_file=bad_trace, mutate_case="*", mutate_mode="bad_schema") as s_bon,
    ):
        assert p0.main(["run", "--base-url", s_boff.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(bad_off)]) == 1
        assert p0.main(["run", "--base-url", s_bon.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(bad_on)]) == 1

    cmp_bad_schema = p0.compare_lossless_reports(
        json.loads(bad_off.read_text(encoding="utf-8")),
        json.loads(bad_on.read_text(encoding="utf-8")),
        candidate_trace=p0.parse_trace_file(bad_trace),
    )
    assert cmp_bad_schema["passed"] is False
    assert cmp_bad_schema["exact_matches"] == 4  # Texts matched, yet schema validation caught it!
    assert any(f["kind"] == "schema_invalid" for f in cmp_bad_schema["failures"])

    # (d) OFF arm accidentally having drafts ON MUST FAIL!
    on_as_off = tmp_path / "on_as_off.json"
    on_good = tmp_path / "on_good.json"
    good_trace = tmp_path / "good_trace.jsonl"
    with (
        _MockCuteAfdServer(speculation_enabled=True) as s_on1,
        _MockCuteAfdServer(speculation_enabled=True, trace_file=good_trace) as s_on2,
    ):
        assert p0.main(["run", "--base-url", s_on1.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(on_as_off)]) == 0
        assert p0.main(["run", "--base-url", s_on2.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(on_good)]) == 0

    cmp_on_on = p0.compare_lossless_reports(
        json.loads(on_as_off.read_text(encoding="utf-8")),
        json.loads(on_good.read_text(encoding="utf-8")),
        candidate_trace=p0.parse_trace_file(good_trace),
    )
    assert cmp_on_on["passed"] is False
    assert any(f["kind"] == "drafts_active_off_arm" for f in cmp_on_on["failures"])


@pytest.mark.parametrize(
    ("suite", "mutate_case", "mutate_mode", "expected_snippet"),
    [
        ("strict_json_schema", "incident_triage", "content", "content differs at offset"),
        ("strict_json_schema", "incident_triage", "finish_reason", "finish_reason"),
        ("strict_json_schema", "incident_triage", "reasoning", "reasoning_content differs"),
        ("tool_call_required", "metrics_p99_ttft", "tool_calls", "tool_calls differ"),
        ("strict_json_schema", "incident_triage", "token_ids", "token_ids differ at index"),
    ],
)
def test_lossless_verification_detects_every_divergence_mode_including_token_ids(
    tmp_path: Path,
    suite: str,
    mutate_case: str,
    mutate_mode: str,
    expected_snippet: str,
):
    ref_out = tmp_path / "ref.json"
    cand_out = tmp_path / "cand.json"
    trace_file = tmp_path / "trace.jsonl"
    diff_out = tmp_path / "diff.json"

    with _MockCuteAfdServer(speculation_enabled=False) as ref_srv:
        assert p0.main(["run", "--base-url", ref_srv.url, "--suites", suite, "--warmup", "0", "--nonce-seed", "999", "--json-out", str(ref_out)]) == 0

    with _MockCuteAfdServer(
        speculation_enabled=True,
        trace_file=trace_file,
        mutate_case=mutate_case,
        mutate_mode=mutate_mode,
    ) as cand_srv:
        expected_run_rc = 1 if mutate_mode == "finish_reason" else 0
        assert (
            p0.main(["run", "--base-url", cand_srv.url, "--suites", suite, "--warmup", "0", "--nonce-seed", "999", "--json-out", str(cand_out)])
            == expected_run_rc
        )

    rc_cmp = p0.main(
        [
            "compare-lossless",
            str(ref_out),
            str(cand_out),
            "--candidate-trace",
            str(trace_file),
            "--json-out",
            str(diff_out),
        ]
    )
    assert rc_cmp == 1
    diff = json.loads(diff_out.read_text(encoding="utf-8"))
    assert diff["passed"] is False
    assert diff["mismatches"] == 1
    assert any(expected_snippet in f["detail"] for f in diff["failures"])


def test_important4_speed_ab_clean_abba_decode_only_and_power_cap_confounding(tmp_path: Path):
    # (a) Clean ABBA (on-off-off-on), matching 425 W power limit, SSE decode-only speedup.
    # Give both arms identical long prefill (30ms), fast ON decode (4ms) vs slow OFF decode (16ms).
    clean_json = tmp_path / "speed_clean.json"
    clean_md = tmp_path / "speed_clean.md"
    with (
        _MockCuteAfdServer(
            speculation_enabled=True,
            prefill_delay_s=0.025,
            decode_delay_s=0.004,
            power_limit_w=425.0,
        ) as on_srv,
        _MockCuteAfdServer(
            speculation_enabled=False,
            prefill_delay_s=0.025,
            decode_delay_s=0.016,
            power_limit_w=425.0,
        ) as off_srv,
    ):
        rc = p0.main(
            [
                "speed-ab",
                "--on-url",
                on_srv.url,
                "--off-url",
                off_srv.url,
                "--order",
                "abba",
                "--suites",
                "strict_json_schema",
                "compact_json_extraction",
                "--concurrency",
                "1",
                "--warmup",
                "0",
                "--json-out",
                str(clean_json),
                "--markdown-out",
                str(clean_md),
            ]
        )
    assert rc == 0
    res = json.loads(clean_json.read_text(encoding="utf-8"))
    assert res["verdict"] == "CLEAN"
    assert res["confounded"] is False
    assert res["order"] == ["on", "off", "off", "on"]
    assert [a["role"] for a in res["arms"]] == ["on", "off", "off", "on"]
    assert all(a["traced"] is False for a in res["arms"])
    # Decode-only speedup must clearly separate fast decode (4ms vs 16ms -> ~3-4x), not diluted by 25ms prefill!
    assert res["decode_speedup_ratio"] > 2.0
    assert res["on_median_ttft_ms"] >= 20.0
    assert res["off_median_ttft_ms"] >= 20.0
    assert "on -> off -> off -> on" in clean_md.read_text(encoding="utf-8")

    # (b) Mismatched GPU power limits (600 W ON vs 425 W OFF) MUST fail closed as CONFOUNDED (exit 1)!
    confounded_json = tmp_path / "speed_confounded.json"
    with (
        _MockCuteAfdServer(
            speculation_enabled=True,
            prefill_delay_s=0.005,
            decode_delay_s=0.003,
            power_limit_w=600.0,
        ) as on_600w,
        _MockCuteAfdServer(
            speculation_enabled=False,
            prefill_delay_s=0.005,
            decode_delay_s=0.008,
            power_limit_w=425.0,
        ) as off_425w,
    ):
        rc_conf = p0.main(
            [
                "speed-ab",
                "--on-url",
                on_600w.url,
                "--off-url",
                off_425w.url,
                "--order",
                "abba",
                "--suites",
                "strict_json_schema",
                "--concurrency",
                "1",
                "--warmup",
                "0",
                "--json-out",
                str(confounded_json),
            ]
        )
    assert rc_conf == 1
    conf_res = json.loads(confounded_json.read_text(encoding="utf-8"))
    assert conf_res["verdict"] == "CONFOUNDED"
    assert conf_res["confounded"] is True
    assert any("power_limit_mismatch" in r for r in conf_res["confound_reasons"])

    # (c) Traced arm report in offline ABBA mode MUST be rejected as CONFOUNDED!
    arm_paths = []
    with (
        _MockCuteAfdServer(speculation_enabled=True, decode_delay_s=0.002, power_limit_w=425.0) as on_srv,
        _MockCuteAfdServer(speculation_enabled=False, decode_delay_s=0.004, power_limit_w=425.0) as off_srv,
    ):
        for i, (role, srv, is_traced) in enumerate(
            [("on", on_srv, True), ("off", off_srv, False), ("off", off_srv, False), ("on", on_srv, False)]
        ):
            p = tmp_path / f"arm_{i}.json"
            cmd = [
                "run",
                "--base-url",
                srv.url,
                "--suites",
                "strict_json_schema",
                "--stream",
                "--warmup",
                "0",
                "--nonce-seed",
                str(1000 + (i // 2) * 100),
                "--json-out",
                str(p),
            ]
            if is_traced:
                cmd.append("--traced")
            assert p0.main(cmd) == 0
            arm_paths.append(str(p))

    traced_out = tmp_path / "speed_traced.json"
    rc_traced = p0.main(["speed-ab", "--arm-reports", *arm_paths, "--json-out", str(traced_out)])
    assert rc_traced == 1
    traced_res = json.loads(traced_out.read_text(encoding="utf-8"))
    assert traced_res["verdict"] == "CONFOUNDED"
    assert any("traced=True" in r for r in traced_res["confound_reasons"])

    # (d) Unconstrained suite is rejected on `speed-ab` CLI.
    with pytest.raises(SystemExit) as exc_info:
        p0.build_parser().parse_args(["speed-ab", "--suites", "unconstrained_control"])
    assert exc_info.value.code == 2

    # (e) Intra-arm GPU power-limit shift (425 W -> 600 W mid-arm) MUST fail closed as CONFOUNDED!
    shift_json = tmp_path / "speed_shift.json"
    with (
        _MockCuteAfdServer(
            speculation_enabled=True,
            decode_delay_s=0.002,
            power_limit_w=425.0,
            power_limit_w_after=600.0,
        ) as on_shift,
        _MockCuteAfdServer(
            speculation_enabled=False,
            decode_delay_s=0.005,
            power_limit_w=425.0,
        ) as off_flat,
    ):
        rc_shift = p0.main(
            [
                "speed-ab",
                "--on-url",
                on_shift.url,
                "--off-url",
                off_flat.url,
                "--order",
                "abba",
                "--suites",
                "strict_json_schema",
                "--concurrency",
                "1",
                "--warmup",
                "0",
                "--json-out",
                str(shift_json),
            ]
        )
    assert rc_shift == 1
    shift_res = json.loads(shift_json.read_text(encoding="utf-8"))
    assert shift_res["verdict"] == "CONFOUNDED"
    assert any("intra-arm power_limit_w shifted" in r for r in shift_res["confound_reasons"])


@pytest.mark.parametrize("concurrency", [8, 16])
def test_important5_real_concurrency_saturation_at_c8_and_c16(tmp_path: Path, concurrency: int):
    # Suite has only 4 base cases; harness MUST replicate with unique deterministic nonces so
    # >= C requests execute concurrently in flight (never capping C8/C16 at 4 requests!).
    out_json = tmp_path / f"run_c{concurrency}.json"
    with _MockCuteAfdServer(
        speculation_enabled=True,
        concurrency_barrier=concurrency,
    ) as srv:
        rc = p0.main(
            [
                "run",
                "--base-url",
                srv.url,
                "--suites",
                "strict_json_schema",
                "--concurrency",
                str(concurrency),
                "--warmup",
                "0",
                "--nonce-seed",
                "5555",
                "--json-out",
                str(out_json),
            ]
        )
    assert rc == 0
    assert srv.peak_inflight == concurrency
    data = json.loads(out_json.read_text(encoding="utf-8"))
    sr = data["suite_runs"][0]
    assert sr["cases"] == 2 * concurrency
    assert sr["peak_inflight"] == concurrency
    # Every launched request must have a unique prompt hash (unique deterministic replica nonce).
    prompt_hashes = [c["prompt_sha256"] for c in data["cases"]]
    assert len(set(prompt_hashes)) == 2 * concurrency


def test_important6_max_tokens_default_disable_thinking_and_fail_on_length(tmp_path: Path):
    assert p0.DEFAULT_MAX_TOKENS == 2048

    # 1. --disable-thinking sends enable_thinking=False ONLY on constrained suites and uses max_tokens=2048.
    ok_out = tmp_path / "ok_think_off.json"
    with _MockCuteAfdServer(speculation_enabled=True) as srv:
        rc = p0.main(
            [
                "run",
                "--base-url",
                srv.url,
                "--suites",
                "strict_json_schema",
                "unconstrained_control",
                "--disable-thinking",
                "--warmup",
                "0",
                "--json-out",
                str(ok_out),
            ]
        )
    assert rc == 0
    constrained_reqs = [r for r in srv.requests_seen if "response_format" in r]
    unconstrained_reqs = [r for r in srv.requests_seen if "response_format" not in r]
    assert len(constrained_reqs) == 4 and len(unconstrained_reqs) == 8
    assert all(r["max_tokens"] == 2048 for r in srv.requests_seen)
    assert all(r.get("enable_thinking") is False for r in constrained_reqs)
    assert all("enable_thinking" not in r for r in unconstrained_reqs)

    # 2. finish_reason == "length" on a constrained request MUST fail closed in run AND analyze!
    trunc_run = tmp_path / "trunc_run.json"
    trunc_trace = tmp_path / "trunc_trace.jsonl"
    with _MockCuteAfdServer(
        speculation_enabled=True,
        trace_file=trunc_trace,
        mutate_case="incident_triage",
        mutate_mode="finish_reason",
    ) as trunc_srv:
        rc_run = p0.main(
            [
                "run",
                "--base-url",
                trunc_srv.url,
                "--suites",
                "strict_json_schema",
                "--warmup",
                "0",
                "--json-out",
                str(trunc_run),
            ]
        )
    assert rc_run == 1
    run_rep = json.loads(trunc_run.read_text(encoding="utf-8"))
    assert len(run_rep["length_truncation_failures"]) == 1

    trunc_analysis = tmp_path / "trunc_analysis.json"
    rc_an = p0.main(
        [
            "analyze",
            "--report",
            str(trunc_run),
            "--trace-file",
            str(trunc_trace),
            "--json-out",
            str(trunc_analysis),
        ]
    )
    assert rc_an == 1
    an_rep = json.loads(trunc_analysis.read_text(encoding="utf-8"))
    assert an_rep["decision"]["status"] == "NO_DATA"
    assert any("finish_reason='length'" in r for r in an_rep["decision"]["no_data_reasons"])


def test_nit_api_key_file_and_env_only_rejects_cli_value_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # CLI --api-key value flag MUST NOT exist (never expose secrets in process argv!).
    with pytest.raises(SystemExit) as exc_info:
        p0.build_parser().parse_args(["run", "--api-key", "secret-in-argv"])
    assert exc_info.value.code == 2

    # --api-key-file reads secret cleanly from disk.
    key_file = tmp_path / "api.key"
    key_file.write_text("file-secret-token\n", encoding="utf-8")
    out1 = tmp_path / "auth_file.json"
    with _MockCuteAfdServer(expected_api_key="file-secret-token") as srv1:
        rc1 = p0.main(
            [
                "run",
                "--base-url",
                srv1.url,
                "--api-key-file",
                str(key_file),
                "--suites",
                "strict_json_schema",
                "--warmup",
                "0",
                "--json-out",
                str(out1),
            ]
        )
    assert rc1 == 0
    assert all(h == "Bearer file-secret-token" for h in srv1.auth_headers_seen)

    # CUTEAFD_API_KEY env var works cleanly without CLI flag.
    monkeypatch.setenv("CUTEAFD_API_KEY", "env-secret-token")
    monkeypatch.delenv("CUTEAFD_API_KEY_FILE", raising=False)
    out2 = tmp_path / "auth_env.json"
    with _MockCuteAfdServer(expected_api_key="env-secret-token") as srv2:
        rc2 = p0.main(
            [
                "run",
                "--base-url",
                srv2.url,
                "--suites",
                "strict_json_schema",
                "--warmup",
                "0",
                "--json-out",
                str(out2),
            ]
        )
    assert rc2 == 0
    assert all(h == "Bearer env-secret-token" for h in srv2.auth_headers_seen)


def test_offline_analyze_cli_subcommand_group_by_grammar_kind(tmp_path: Path):
    trace_path = tmp_path / "offline.jsonl"
    json_out = tmp_path / "offline_summary.json"
    md_out = tmp_path / "offline_report.md"
    lines = [
        *[
            make_round_line(
                [make_member(req_id=1, grammar_kind="json_schema", accepted_drafts=3)],
                family="mimo_v2",
            )
            for _ in range(10)
        ],
        make_round_line(
            [
                make_member(
                    req_id=1,
                    grammar_kind="json_schema",
                    raw_draft_len=6,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    truncation_reason="grammar_violation",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                    forced_unaccepted_tokens=1,
                )
            ],
            family="mimo_v2",
        ),
        *[
            make_round_line(
                [make_member(req_id=2, grammar_kind="tool_call", accepted_drafts=2)],
                family="mimo_v2",
            )
            for _ in range(10)
        ],
    ]
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = p0.main(
        [
            "analyze",
            "--trace-file",
            str(trace_path),
            "--group-by-grammar-kind",
            "--min-rounds-per-suite",
            "10",
            "--round-ms",
            "15.0",
            "--json-out",
            str(json_out),
            "--markdown-out",
            str(md_out),
        ]
    )
    assert rc == 0
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["decision"]["status"] == "OK"
    assert set(rep["slices"].keys()) == {"json_schema", "tool_call"}
    # json_schema: 10*4 + 1 = 41 emitted; 1 k=0 neural miss est=3.0 (7.317%) / raw_ub=6.0 (14.634%)
    assert rep["slices"]["json_schema"]["phase2b"]["verdict"] == "GO"
    assert rep["slices"]["json_schema"]["phase2b"]["raw_draft_len_upper_bound_pct"] > (
        rep["slices"]["json_schema"]["phase2b"]["estimated_gain_pct"]
    )
    assert rep["slices"]["tool_call"]["phase2b"]["verdict"] == "NO-GO"
    assert rep["decision"]["phase2b"] == "GO"
    assert rep["decision"]["phase2b_qualifying_slices"] == ["json_schema"]
    assert rep["decision"]["real_grammar_lossless_gate"] == "NOT_RUN"
    assert "claude #42660" in md_out.read_text(encoding="utf-8")
