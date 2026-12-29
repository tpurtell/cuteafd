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
            {"owner": "sre-net", "priority": "p0", "step": "Restore prior RDMA queue depth.", "rollback_safe": True},
            {"owner": "serving", "priority": "p1", "step": "Verify decode tok/s returns to baseline.", "rollback_safe": True},
        ],
    },
    "service_deployment_plan": {
        "release_id": "cuteafd-v11.0-rc2",
        "target_env": "production",
        "stages": [
            {"name": "canary", "traffic_pct": 5, "auto_rollback": True, "checks": ["ttft_p99", "error_rate"]},
            {"name": "ramp_25", "traffic_pct": 25, "auto_rollback": True, "checks": ["decode_tok_s"]},
            {"name": "full", "traffic_pct": 100, "auto_rollback": False, "checks": ["thermal_ok"]},
        ],
        "approvals": [{"role": "sre", "required": True}, {"role": "release_manager", "required": True}],
    },
    "code_review_findings": {
        "verdict": "changes_requested",
        "risk": "high",
        "findings": [
            {"file": "scheduler.rs", "line": 2705, "severity": "blocker", "category": "correctness", "detail": "Probe rows recorded before retry."},
            {"file": "serve.rs", "line": 120, "severity": "important", "category": "style", "detail": "Comment claimed RequestFailure only fired pre-execution."},
        ],
    },
    "api_contract_audit": {
        "endpoint": "/v1/chat/completions",
        "method": "POST",
        "backward_compatible": False,
        "changes": [
            {"field": "grammar_trace_id", "kind": "added", "migration": "Optional response metadata."},
            {"field": "deprecated_mode", "kind": "removed", "migration": "Remove deprecated_mode from client requests."},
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


def make_round_line(requests: list[dict[str, Any]], *, family: str = "qwen4", lane: int = 0) -> str:
    return json.dumps({"type": "constrained_round", "family": family, "lane": lane, "requests": requests})


def make_draft_round_line(
    members: list[tuple[int, str, int, int]],
    *,
    round_idx: int = 0,
    lane: int = 0,
    round_us: int = 12000,
    draft_us: int = 1500,
    verify_us: int = 10000,
) -> str:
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


def make_cycle_line(
    entries: list[tuple[int, list[int], list[int], int]],
    *,
    cycle_ms: float = 8.0,
    verify_ms: float = 6.5,
    draft_ms: float = 1.3,
) -> str:
    """Build a CuteAFD `<no-type>` cycle trace record aligned with `constrained_round`."""
    ids = [e[0] for e in entries]
    neural_tokens = [e[1] for e in entries]
    committed_tokens = [e[2] for e in entries]
    verified_lens = [e[3] for e in entries]
    return json.dumps(
        {
            "rows": sum(1 + v for v in verified_lens),
            "seqs": len(entries),
            "ids": ids,
            "verify_ms": verify_ms,
            "draft_ms": draft_ms,
            "cycle_ms": cycle_ms,
            "neural_tokens": neural_tokens,
            "committed_tokens": committed_tokens,
            "neural_lengths": verified_lens,
            "copy_windows": [{"start": None, "matched_suffix": 0, "tokens": []} for _ in entries],
        }
    )


def make_run_report(
    *,
    suite: str = "strict_json_schema",
    case_id: str = "incident_triage",
    request_id: str = "req-1",
    cycles: int = 12,
    proposed: int = 48,
    accepted: int = 24,
    grammar_kind: str = "json_schema",
    constrained: bool = True,
    finish_reason: str = "stop",
    include_speculation: bool = True,
) -> dict[str, Any]:
    spec_usage = (
        {"request_id": request_id, "proposed": proposed, "accepted": accepted, "cycles": cycles}
        if include_speculation
        else None
    )
    return {
        "suite_runs": [{"slice": f"{suite}_c1", "suite": suite, "constrained": constrained, "concurrency": 1}],
        "cases": [
            {
                "suite": suite,
                "concurrency": 1,
                "case_id": case_id,
                "base_case_id": case_id,
                "constrained": constrained,
                "expected_grammar_kind": grammar_kind,
                "request_id": request_id,
                "speculation_usage": spec_usage,
                "finish_reason": finish_reason,
                "prompt_sha256": "deadbeef",
                "content": json.dumps(_SCHEMA_VALID_JSON_RESPONSES["incident_triage_report"], separators=(",", ":")),
                "reasoning_content": "",
                "tool_calls": [],
                "token_ids": [1001, 1002, 1003],
            }
        ],
        "warmup_request_ids": [],
    }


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
    assert non_stdlib == [], f"Harness must be stdlib-only, found: {non_stdlib}"


def test_review4723_speed_ab_removed_and_nit_help_documented():
    parser = p0.build_parser()

    # speed-ab subcommand must be completely removed.
    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["speed-ab"])
    assert exc_info.value.code == 2

    # NIT: --help on top-level and every subcommand documents SPECULATION_TRACE and DRAFT_POLICY=off.
    top_help = parser.format_help()
    assert "SPECULATION_TRACE" in top_help
    assert "DRAFT_POLICY=off" in top_help
    assert "speed-ab" not in top_help

    subparsers_action = next(a for a in parser._actions if a.dest == "cmd")
    assert set(subparsers_action.choices.keys()) == {"run", "analyze", "compare-lossless"}
    for sub_name, sub_parser in subparsers_action.choices.items():
        sub_help = sub_parser.format_help()
        assert "SPECULATION_TRACE" in sub_help, f"{sub_name} --help must document SPECULATION_TRACE"
        assert "DRAFT_POLICY=off" in sub_help, f"{sub_name} --help must document DRAFT_POLICY=off"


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
            p0.validate_json_against_schema(_SCHEMA_VALID_JSON_RESPONSES[js["name"]], js["schema"], "$")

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
    assert {c.prompt for c in suites["unconstrained_control"]} == constrained_prompts


def test_json_schema_instance_validator_catches_all_violation_classes():
    schema = p0._COMPACT_EXTRACTION_SCHEMAS["telemetry_record"]["schema"]
    valid = dict(_SCHEMA_VALID_JSON_RESPONSES["compact_telemetry_record"])
    p0.validate_json_against_schema(valid, schema)

    missing_req = dict(valid)
    del missing_req["action"]
    with pytest.raises(ValueError, match="missing required key"):
        p0.validate_json_against_schema(missing_req, schema)

    with pytest.raises(ValueError, match="additionalProperties"):
        p0.validate_json_against_schema(dict(valid, extra_field=1), schema)

    with pytest.raises(ValueError, match="not in enum"):
        p0.validate_json_against_schema(dict(valid, host="unknown_host"), schema)

    with pytest.raises(ValueError, match="not in enum|expected type"):
        p0.validate_json_against_schema(dict(valid, schema_version=True), schema)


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
def test_missing_required_trace_field_fails_closed_no_data_exit1(tmp_path: Path, missing_field: str):
    member = make_member(req_id=1, http_request_id="req-1")
    del member[missing_field]
    trace_path = tmp_path / f"missing_{missing_field}.jsonl"
    trace_path.write_text(make_round_line([member]) + "\n", encoding="utf-8")
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(make_run_report(cycles=1)), encoding="utf-8")
    json_out = tmp_path / "out.json"

    with pytest.raises(p0.TraceDataError, match=missing_field):
        p0.parse_trace_file(trace_path)

    rc = p0.main(["analyze", "--trace-file", str(trace_path), "--run-report", str(run_path), "--json-out", str(json_out)])
    assert rc == 1
    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert rep["decision"]["status"] == "NO_DATA"
    assert any(missing_field in r for r in rep["decision"]["no_data_reasons"])


def test_review4723_important2_line_truncated_trace_caught_via_cycles_no_data_exit1(tmp_path: Path):
    """[IMPORTANT 2] A trace cut cleanly at a line boundary (12 of 30 rounds left) MUST emit NO_DATA + exit 1."""
    trace_path = tmp_path / "truncated_12_of_30.jsonl"
    lines = []
    for i in range(12):
        lines.append(make_draft_round_line([(1, "req-trunc", 5, 3)], round_idx=i))
        lines.append(make_round_line([make_member(req_id=1, accepted_drafts=3, phase="answer")]))
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    run_path = tmp_path / "run_30_cycles.json"
    run_path.write_text(json.dumps(make_run_report(request_id="req-trunc", cycles=30)), encoding="utf-8")
    out_json = tmp_path / "trunc_analysis.json"

    rc = p0.main(
        ["analyze", "--trace-file", str(trace_path), "--run-report", str(run_path), "--json-out", str(out_json)]
    )
    assert rc == 1
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["decision"]["status"] == "NO_DATA"
    assert rep["decision"]["phase2a"] == "NO_DATA"
    assert rep["decision"]["phase2b"] == "NO_DATA"
    assert any("12 constrained_round entries != usage.speculation.cycles=30" in r for r in rep["decision"]["no_data_reasons"])

    # Also verify compare-lossless rejects a line-boundary truncated candidate trace.
    off_rep = make_run_report(request_id="req-off", cycles=30, proposed=0, accepted=0)
    cand_rep = json.loads(run_path.read_text(encoding="utf-8"))
    cmp = p0.compare_lossless_reports(off_rep, cand_rep, candidate_trace=p0.parse_trace_file(trace_path))
    assert cmp["passed"] is False
    assert any(f["kind"] == "trace_truncated" for f in cmp["failures"])


def test_review4723_important3_analyze_requires_run_report_and_min_answer_rounds(tmp_path: Path):
    """[IMPORTANT 3] analyze without --run-report, or with only reasoning rounds, MUST emit NO_DATA + exit 1."""
    # (a) analyze WITHOUT --run-report -> NO_DATA + exit 1 (even with 20 valid answer rounds in trace).
    good_trace = tmp_path / "good_trace.jsonl"
    good_lines = []
    for i in range(20):
        good_lines.append(make_draft_round_line([(1, "req-1", 5, 3)], round_idx=i))
        good_lines.append(make_round_line([make_member(req_id=1, accepted_drafts=3, phase="answer")]))
    good_trace.write_text("\n".join(good_lines) + "\n", encoding="utf-8")

    no_report_out = tmp_path / "no_report.json"
    rc_no_rep = p0.main(["analyze", "--trace-file", str(good_trace), "--json-out", str(no_report_out)])
    assert rc_no_rep == 1
    rep_no_rep = json.loads(no_report_out.read_text(encoding="utf-8"))
    assert rep_no_rep["decision"]["status"] == "NO_DATA"
    assert rep_no_rep["decision"]["phase2a"] == "NO_DATA"
    assert rep_no_rep["decision"]["phase2b"] == "NO_DATA"
    assert any("--run-report" in r for r in rep_no_rep["decision"]["no_data_reasons"])

    # (b) analyze WITH --run-report where all 20 rounds are `reasoning` (0 `answer` rounds) -> NO_DATA + exit 1!
    reasoning_only_trace = tmp_path / "reasoning_only.jsonl"
    r_lines = []
    for i in range(20):
        r_lines.append(make_draft_round_line([(1, "req-reason", 5, 3)], round_idx=i))
        r_lines.append(make_round_line([make_member(req_id=1, in_reasoning=True, phase="reasoning", accepted_drafts=3)]))
    reasoning_only_trace.write_text("\n".join(r_lines) + "\n", encoding="utf-8")

    r_run = tmp_path / "reasoning_run.json"
    r_run.write_text(json.dumps(make_run_report(request_id="req-reason", cycles=20)), encoding="utf-8")
    r_out = tmp_path / "reasoning_out.json"

    rc_reason = p0.main(
        ["analyze", "--trace-file", str(reasoning_only_trace), "--run-report", str(r_run), "--json-out", str(r_out)]
    )
    assert rc_reason == 1
    rep_reason = json.loads(r_out.read_text(encoding="utf-8"))
    assert rep_reason["decision"]["status"] == "NO_DATA"
    assert rep_reason["decision"]["phase2b"] == "NO_DATA"
    assert any("answer-phase rounds" in r for r in rep_reason["decision"]["no_data_reasons"])

    # (c) 15 reasoning + 5 answer rounds (< default min_rounds_per_suite=10) -> STILL NO_DATA + exit 1!
    mixed_trace = tmp_path / "few_answer.jsonl"
    m_lines = []
    for i in range(20):
        m_lines.append(make_draft_round_line([(1, "req-mix", 5, 3)], round_idx=i))
        is_reason = i < 15
        m_lines.append(
            make_round_line([make_member(req_id=1, in_reasoning=is_reason, phase=("reasoning" if is_reason else "answer"), accepted_drafts=3)])
        )
    mixed_trace.write_text("\n".join(m_lines) + "\n", encoding="utf-8")
    m_run = tmp_path / "mix_run.json"
    m_run.write_text(json.dumps(make_run_report(request_id="req-mix", cycles=20)), encoding="utf-8")
    m_out = tmp_path / "mix_out.json"
    rc_mix = p0.main(
        ["analyze", "--trace-file", str(mixed_trace), "--run-report", str(m_run), "--json-out", str(m_out)]
    )
    assert rc_mix == 1
    rep_mix = json.loads(m_out.read_text(encoding="utf-8"))
    assert rep_mix["decision"]["status"] == "NO_DATA"
    assert any("5 answer-phase rounds" in r for r in rep_mix["decision"]["no_data_reasons"])


def test_missing_empty_corrupt_and_under_min_rounds_return_no_data_exit1(tmp_path: Path):
    run_path = tmp_path / "run.json"
    run_path.write_text(json.dumps(make_run_report(cycles=3)), encoding="utf-8")

    # 1. Missing trace file
    out1 = tmp_path / "missing.json"
    assert p0.main(["analyze", "--trace-file", str(tmp_path / "nope.jsonl"), "--run-report", str(run_path), "--json-out", str(out1)]) == 1
    assert json.loads(out1.read_text(encoding="utf-8"))["decision"]["status"] == "NO_DATA"

    # 2. Empty trace file
    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    out2 = tmp_path / "empty_out.json"
    assert p0.main(["analyze", "--trace-file", str(empty), "--run-report", str(run_path), "--json-out", str(out2)]) == 1
    assert json.loads(out2.read_text(encoding="utf-8"))["decision"]["status"] == "NO_DATA"

    # 3. Corrupt JSON line
    corrupt = tmp_path / "corrupt.jsonl"
    corrupt.write_text('{"type":"constrained_round","family":"qwen4","requests":[\n', encoding="utf-8")
    out3 = tmp_path / "corrupt_out.json"
    assert p0.main(["analyze", "--trace-file", str(corrupt), "--run-report", str(run_path), "--json-out", str(out3)]) == 1
    assert json.loads(out3.read_text(encoding="utf-8"))["decision"]["status"] == "NO_DATA"

    # 4. Complete trace but only 3 answer rounds (< default min_rounds_per_suite=10)
    short = tmp_path / "short.jsonl"
    short_lines = []
    for i in range(3):
        short_lines.append(make_draft_round_line([(1, "req-1", 5, 3)], round_idx=i))
        short_lines.append(make_round_line([make_member(req_id=1, accepted_drafts=3)]))
    short.write_text("\n".join(short_lines) + "\n", encoding="utf-8")
    out4 = tmp_path / "short_out.json"
    assert p0.main(["analyze", "--trace-file", str(short), "--run-report", str(run_path), "--json-out", str(out4)]) == 1
    rep4 = json.loads(out4.read_text(encoding="utf-8"))
    assert rep4["decision"]["status"] == "NO_DATA"
    assert any("min_rounds_per_suite" in r for r in rep4["decision"]["no_data_reasons"])


def test_phase2b_never_credits_copy_or_later_indices_or_non_violation_reasons():
    lines = [
        *[make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)]) for _ in range(4)],
        *[
            make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="copy")])
            for _ in range(5)
        ],
        *[
            make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=idx, accepted_drafts=idx, truncation_reason="grammar_violation", grammar_truncated_at=idx, grammar_truncated_source="neural")])
            for idx in (1, 2, 1, 2, 3)
        ],
        make_round_line([make_member(req_id=1, raw_draft_len=5, verified_draft_len=0, accepted_drafts=0, truncation_reason="stop_token", grammar_truncated_at=0, grammar_truncated_source="neural")]),
        make_round_line([make_member(req_id=1, raw_draft_len=5, verified_draft_len=0, accepted_drafts=0, truncation_reason="shadow_error", grammar_truncated_at=0, grammar_truncated_source="neural")]),
    ]
    res = p0.analyze_trace_slice("non_eligible", p0.parse_trace_lines(lines), min_rounds_per_suite=1)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert ans["total_grammar_violations"] == 10
    assert ans["eligible_at0_neural_rounds"] == 0
    assert ans["excluded_violations"]["at0_copy"] == 5
    assert ans["excluded_violations"]["later_index_neural"] == 5
    assert p2b["estimated_gain_pct"] == 0.0
    assert p2b["raw_draft_len_upper_bound_pct"] == 0.0
    assert p2b["verdict"] == "NO-GO"


def test_phase2b_splits_reasoning_and_answer_and_honest_ub():
    # With only 4 answer uncut rounds (< min_uncut_rounds=10), uncut-mean math still computes
    # cleanly while the uncut-sample guard returns UNDECIDED instead of GO.
    sparse_lines = [
        *[make_round_line([make_member(req_id=1, in_reasoning=True, phase="reasoning", raw_draft_len=5, verified_draft_len=5, accepted_drafts=1)]) for _ in range(20)],
        *[make_round_line([make_member(req_id=1, in_reasoning=True, phase="reasoning", raw_draft_len=5, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural")]) for _ in range(2)],
        *[make_round_line([make_member(req_id=1, in_reasoning=False, phase="answer", raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)]) for _ in range(4)],
        *[make_round_line([make_member(req_id=1, in_reasoning=False, phase="answer", raw_draft_len=6, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural", remaining_capacity=100)]) for _ in range(2)],
    ]
    res_sparse = p0.analyze_trace_slice("reasoning_answer_split", p0.parse_trace_lines(sparse_lines), min_rounds_per_suite=1)
    assert res_sparse["phases"]["reasoning"]["emitted_tokens"] == 42
    assert res_sparse["phases"]["answer"]["emitted_tokens"] == 22
    p2b = res_sparse["phase2b"]
    assert p2b["answer_phase"]["comparator"]["workload_uncut_mean_accepted"] == pytest.approx(4.0)
    assert p2b["estimated_gain_pct"] == pytest.approx(100.0 * 8.0 / 64.0)
    assert p2b["raw_draft_len_upper_bound_pct"] == pytest.approx(100.0 * 12.0 / 64.0)
    assert p2b["uncut_mean_verdict"] == "UNDECIDED"
    assert p2b["verdict"] == "UNDECIDED"

    # With >= 10 answer uncut rounds spread across 2 cases, uncut-mean fallback is allowed to emit GO.
    spread_lines = [
        *[make_round_line([make_member(req_id=rid, in_reasoning=True, phase="reasoning", raw_draft_len=5, verified_draft_len=5, accepted_drafts=1)]) for rid in (1, 2) for _ in range(10)],
        *[make_round_line([make_member(req_id=rid, in_reasoning=False, phase="answer", raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)]) for rid in (1, 2) for _ in range(6)],
        *[make_round_line([make_member(req_id=rid, in_reasoning=False, phase="answer", raw_draft_len=6, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural", remaining_capacity=100)]) for rid in (1, 2) for _ in range(2)],
    ]
    res_spread = p0.analyze_trace_slice("reasoning_answer_spread", p0.parse_trace_lines(spread_lines), min_rounds_per_suite=1)
    assert res_spread["phase2b"]["answer_phase"]["comparator"]["uncut_sample_sufficient"] is True
    assert res_spread["phase2b"]["uncut_mean_verdict"] == "GO"
    assert res_spread["phase2b"]["verdict"] == "GO"


def test_phase2b_bounds_credit_by_remaining_capacity_and_mask_overhead():
    lines = [
        *[make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=6, accepted_drafts=5, remaining_capacity=100)]) for _ in range(10)],
        *[make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=0, accepted_drafts=0, remaining_capacity=rem, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural")]) for rem in (2, 1, 0)],
    ]
    res = p0.analyze_trace_slice("capacity_clamped", p0.parse_trace_lines(lines), min_rounds_per_suite=1)
    assert res["phase2b"]["answer_phase"]["capacity_clamped_rounds"] == 3
    assert res["phase2b"]["answer_phase"]["capacity_bounded_estimated_credit_tokens"] == pytest.approx(1.0)
    assert res["phase2b"]["verdict"] == "NO-GO"

    # C16 mask overhead flips borderline GO to NO-GO at 10ms round time.
    c16_lines = [
        *[make_round_line([make_member(req_id=i, raw_draft_len=6, verified_draft_len=6, accepted_drafts=4) for i in range(16)]) for _ in range(27)],
        *[make_round_line([make_member(req_id=i, raw_draft_len=6, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural") for i in range(16)]) for _ in range(2)],
        json.dumps({"cycle_ms": 10.0, "seqs": 16, "rows": 64}),
    ]
    parsed_c16 = p0.parse_trace_lines(c16_lines)
    assert p0.analyze_trace_slice("c16_10ms", parsed_c16, min_rounds_per_suite=1)["phase2b"]["verdict"] == "NO-GO"
    assert p0.analyze_trace_slice("c16_200ms", parsed_c16, round_ms_override=200.0, min_rounds_per_suite=1)["phase2b"]["verdict"] == "GO"


def test_phase2a_go_vs_nogo_flip():
    # Raw 5/100 = 5.0% forced tokens inside 5-token rounds (e_r = 1 + 4 = 5) saves only
    # 1 / (5 + 1) = 1/6 of a round per forced round -> 5 * (1/6) / 20 = 4.17% < 5% -> NO-GO!
    lines_raw5_nogo = [
        make_round_line([make_member(req_id=1, accepted_drafts=4, forced_unaccepted_tokens=(1 if i < 5 else 0))])
        for i in range(20)
    ]
    res_nogo = p0.analyze_trace_slice("raw5_honest_nogo", p0.parse_trace_lines(lines_raw5_nogo), min_rounds_per_suite=1)
    assert res_nogo["phase2a"]["whole_request_forced_unaccepted_rate"] == pytest.approx(0.05)
    assert res_nogo["phase2a"]["estimated_saving"] == pytest.approx(5.0 / 6.0 / 20.0)
    assert res_nogo["phase2a"]["verdict"] == "NO-GO"

    # 7 forced rounds out of 20 (each e_r=5 -> 1/6 round saved) => 7 * (1/6) / 20 = 5.83% -> GO!
    lines_honest_go = [
        make_round_line([make_member(req_id=1, accepted_drafts=4, forced_unaccepted_tokens=(1 if i < 7 else 0))])
        for i in range(20)
    ]
    res_go = p0.analyze_trace_slice("honest_go", p0.parse_trace_lines(lines_honest_go), min_rounds_per_suite=1)
    assert res_go["phase2a"]["estimated_saving"] == pytest.approx(7.0 / 6.0 / 20.0)
    assert res_go["phase2a"]["verdict"] == "GO"


def test_review4743_important1_uncut_sample_guard_sparse_and_concentrated_gives_undecided():
    """[Review #4743 IMPORTANT 1] < 10 uncut rounds OR concentrated in 1 case MUST return UNDECIDED, never GO."""
    # Case A: 9 uncut rounds spread over 3 cases (< 10) -> UNDECIDED!
    lines_sparse = []
    for rid in (1, 2, 3):
        for _ in range(3):
            lines_sparse.append(make_round_line([make_member(req_id=rid, raw_draft_len=7, verified_draft_len=7, accepted_drafts=7)]))
        for _ in range(4):
            lines_sparse.append(
                make_round_line(
                    [make_member(req_id=rid, raw_draft_len=7, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural")]
                )
            )
    res_sparse = p0.analyze_trace_slice("sparse_9", p0.parse_trace_lines(lines_sparse), min_rounds_per_suite=1)
    assert res_sparse["phase2b"]["answer_phase"]["comparator"]["uncut_active_rounds"] == 9
    assert res_sparse["phase2b"]["answer_phase"]["comparator"]["uncut_sample_sufficient"] is False
    assert res_sparse["phase2b"]["uncut_mean_verdict"] == "UNDECIDED"
    assert res_sparse["phase2b"]["verdict"] == "UNDECIDED"

    # Case B: Exact tool_call_required failure mode (13 uncut rounds total >= 10, BUT [1, 1, 10, 1] across 4 cases!)
    lines_conc = []
    for rid, n_uncut in ((1, 1), (2, 1), (3, 10), (4, 1)):
        for _ in range(n_uncut):
            lines_conc.append(make_round_line([make_member(req_id=rid, raw_draft_len=7, verified_draft_len=7, accepted_drafts=7)]))
        for _ in range(6):
            lines_conc.append(
                make_round_line(
                    [make_member(req_id=rid, raw_draft_len=7, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural")]
                )
            )
    res_conc = p0.analyze_trace_slice("concentrated_13", p0.parse_trace_lines(lines_conc), min_rounds_per_suite=1)
    comp = res_conc["phase2b"]["answer_phase"]["comparator"]
    assert comp["uncut_active_rounds"] == 13
    assert comp["cases_with_min_uncut"] == 1
    assert comp["max_single_case_uncut_share"] == pytest.approx(10.0 / 13.0)
    assert comp["uncut_sample_sufficient"] is False
    assert res_conc["phase2b"]["uncut_mean_verdict"] == "UNDECIDED"
    assert res_conc["phase2b"]["verdict"] == "UNDECIDED"

    # Case C: 12 uncut rounds evenly spread across 4 cases ([3, 3, 3, 3]) -> guard passes!
    lines_ok = []
    for rid in (1, 2, 3, 4):
        for _ in range(3):
            lines_ok.append(make_round_line([make_member(req_id=rid, raw_draft_len=7, verified_draft_len=7, accepted_drafts=6)]))
        for _ in range(2):
            lines_ok.append(
                make_round_line(
                    [make_member(req_id=rid, raw_draft_len=7, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural")]
                )
            )
    res_ok = p0.analyze_trace_slice("spread_12", p0.parse_trace_lines(lines_ok), min_rounds_per_suite=1)
    assert res_ok["phase2b"]["answer_phase"]["comparator"]["uncut_sample_sufficient"] is True
    assert res_ok["phase2b"]["uncut_mean_verdict"] == "GO"


def test_review4743_important1_direct_trace_replay_time_gain_drives_phase2b_verdict():
    """[Review #4743 IMPORTANT 1] Direct step-0 trace replay (tokens + verify-row cost) drives Phase 2b verdict."""
    # Scenario 1: Inflated uncut-mean (7/7 on 1 uncut round per case), BUT kept raw drafts after pos 0
    # mostly miss subsequent tokens while extra verified rows cost 0.34 ms/row on 7.1 ms base -> NO-GO!
    base_ms = 7.1
    slope = 0.34
    miss_raw: list[str] = []
    go_raw: list[str] = []
    for tail_flag, dest in ((False, miss_raw), (True, go_raw)):
        ridx = 0
        for rid, hid in ((1, "req-a"), (2, "req-b")):
            t_uncut = base_ms + slope * 7
            dest.append(make_draft_round_line([(rid, hid, 7, 7)], round_idx=ridx, round_us=int(t_uncut * 1000)))
            dest.append(make_round_line([make_member(req_id=rid, raw_draft_len=7, verified_draft_len=7, accepted_drafts=7)]))
            dest.append(make_cycle_line([(rid, [10, 11, 12, 13, 14, 15, 16], [10, 11, 12, 13, 14, 15, 16, 17], 7)], cycle_ms=t_uncut, verify_ms=t_uncut - 1.3))
            ridx += 1
            for blk in range(3):
                b = 100 + blk * 20
                nt = [999, b + 1, b + 2, b + 3, 888, 887, 886] if tail_flag else [999, 998, 997, 996, 995, 994, 993]
                dest.append(make_draft_round_line([(rid, hid, 7, 0)], round_idx=ridx, round_us=int(base_ms * 1000)))
                dest.append(make_round_line([make_member(req_id=rid, raw_draft_len=7, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="neural")]))
                dest.append(make_cycle_line([(rid, nt, [b], 0)], cycle_ms=base_ms, verify_ms=base_ms - 1.3))
                ridx += 1
                for step in (1, 2, 3):
                    dest.append(make_draft_round_line([(rid, hid, 2, 0)], round_idx=ridx, round_us=int(base_ms * 1000)))
                    dest.append(make_round_line([make_member(req_id=rid, raw_draft_len=2, verified_draft_len=0, accepted_drafts=0, truncation_reason="grammar_violation", grammar_truncated_at=0, grammar_truncated_source="copy")]))
                    dest.append(make_cycle_line([(rid, [777, 776], [b + step], 0)], cycle_ms=base_ms, verify_ms=base_ms - 1.3))
                    ridx += 1
                t_m = base_ms + slope * 2
                dest.append(make_draft_round_line([(rid, hid, 2, 2)], round_idx=ridx, round_us=int(t_m * 1000)))
                dest.append(make_round_line([make_member(req_id=rid, raw_draft_len=2, verified_draft_len=2, accepted_drafts=2, truncation_reason="grammar_violation", grammar_truncated_at=2, grammar_truncated_source="neural")]))
                dest.append(make_cycle_line([(rid, [b + 4, b + 5], [b + 4, b + 5, b + 6], 2)], cycle_ms=t_m, verify_ms=t_m - 1.3))
                ridx += 1
            for j in range(25):
                t_m = base_ms + slope * 3
                dest.append(make_draft_round_line([(rid, hid, 3, 2)], round_idx=ridx, round_us=int(t_m * 1000)))
                dest.append(make_round_line([make_member(req_id=rid, raw_draft_len=3, verified_draft_len=3, accepted_drafts=2, truncation_reason="grammar_violation", grammar_truncated_at=3, grammar_truncated_source="neural")]))
                dest.append(make_cycle_line([(rid, [500 + j, 501 + j, 502 + j], [500 + j, 501 + j, 502 + j], 3)], cycle_ms=t_m, verify_ms=t_m - 1.3))
                ridx += 1

    res_miss = p0.analyze_trace_slice("replay_nogo", p0.parse_trace_lines(miss_raw), min_rounds_per_suite=1)
    rep_miss = res_miss["phase2b"]["replay"]
    assert rep_miss["available"] is True
    assert rep_miss["per_row_slope_ms"] == pytest.approx(slope, abs=1e-3)
    assert rep_miss["baseline_rounds"] == 82
    assert rep_miss["replay_rounds"] == 76  # 6 at0 rounds each skip 1 subsequent 1-token round
    assert rep_miss["extra_verified_rows"] == 42  # 6 * 7 extra verified rows
    assert rep_miss["tokens_per_round_gain"] == pytest.approx(82.0 / 76.0 - 1.0)
    # Time gain is penalized by 42 * 0.34ms = 14.28ms + 76 * 0.05ms = 3.8ms -> < 5% -> NO-GO!
    assert rep_miss["time_gain"] < 0.05
    assert res_miss["phase2b"]["verdict_basis"] == "direct_trace_replay_time_gain"
    assert res_miss["phase2b"]["verdict"] == "NO-GO"
    assert res_miss["phase2b"]["uncut_mean_verdict"] == "UNDECIDED"  # only 2 uncut rounds total!
    assert "strict lower bound" in rep_miss["caveat"]

    # Match case: kept raw drafts match 3 subsequent tokens each -> skips 18 rounds -> > +20% time gain -> GO!
    res_go = p0.analyze_trace_slice("replay_go", p0.parse_trace_lines(go_raw), min_rounds_per_suite=1)
    rep_go = res_go["phase2b"]["replay"]
    assert rep_go["available"] is True
    assert rep_go["baseline_rounds"] == 82
    assert rep_go["replay_rounds"] == 64  # 6 at0 rounds each skip 3 subsequent 1-token rounds!
    assert rep_go["time_gain"] > 0.15
    assert res_go["phase2b"]["verdict"] == "GO"

    # Markdown renders BOTH replay gain (tok/rnd & time %) and guarded uncut-mean status side by side.
    report = p0.evaluate_phase0_report(
        {"replay_nogo": p0.parse_trace_lines(miss_raw)},
        min_rounds_per_suite=1,
        slice_is_constrained={"replay_nogo": True},
    )
    md = p0.render_markdown_report(report)
    assert "Replay Tok/Rnd Gain" in md
    assert "Replay Time Gain" in md
    assert "UNDECIDED" in md
    assert "NOT a strict lower bound" in md
    assert report["decision"]["phase2b"] == "NO-GO"


def test_review4743_nit1_phase2a_honest_per_token_and_replay_savings():
    """[Review #4743 NIT 1] Forced token saves ~1 token in its round (not a whole step); raw 5.7% -> ~3.1% NO-GO."""
    # Construct 20 rounds emitting 60 tokens (3 tokens/round) with 4 forced tokens (raw = 4/60 = 6.67% > 5%).
    # Every forced round precedes a 3-token round, so splicing +1 token lands mid-round (0 whole rounds eliminated,
    # while costing +0.34 ms extra verify row!) -> honest replay saving < 5% -> NO-GO!
    lines: list[str] = []
    base_ms = 7.1
    slope = 0.34
    for i in range(20):
        ver = 2
        t_ms = base_ms + slope * ver
        forced = 1 if i in (0, 5, 10, 15) else 0
        lines.append(make_draft_round_line([(1, "req-2a", 2, 2)], round_idx=i, round_us=int(t_ms * 1000)))
        lines.append(make_round_line([make_member(req_id=1, raw_draft_len=2, verified_draft_len=ver, accepted_drafts=2, forced_unaccepted_tokens=forced)]))
        lines.append(make_cycle_line([(1, [10 + i, 20 + i], [10 + i, 20 + i, 30 + i], ver)], cycle_ms=t_ms, verify_ms=t_ms - 1.3))
    # Add 1 extra round with ver=7 so OLS slope is exact (0.34 ms/row).
    t7 = base_ms + slope * 7
    lines.append(make_draft_round_line([(1, "req-2a", 7, 2)], round_idx=20, round_us=int(t7 * 1000)))
    lines.append(make_round_line([make_member(req_id=1, raw_draft_len=7, verified_draft_len=7, accepted_drafts=2, forced_unaccepted_tokens=0)]))
    lines.append(make_cycle_line([(1, [1, 2, 3, 4, 5, 6, 7], [1, 2, 3], 7)], cycle_ms=t7, verify_ms=t7 - 1.3))

    res = p0.analyze_trace_slice("nit1_2a", p0.parse_trace_lines(lines), min_rounds_per_suite=1)
    p2a = res["phase2a"]
    # Raw rate is 4/63 = 6.35% (> 5%), yet honest analytical saving is < 5% and replay saving is <= 0% -> NO-GO!
    assert p2a["whole_request_forced_unaccepted_rate"] > 0.05
    assert p2a["analytical_round_saving"] < 0.05
    assert p2a["estimated_saving"] < 0.05
    assert p2a["verdict"] == "NO-GO"


def test_review4743_nit2_token_ids_checked_and_rough_speed_disclaimer(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """[Review #4743 NIT 2] Explicitly report token_ids_checked=0/N (text-parity-only) & rough non-matched speed disclaimer."""
    off_rep = make_run_report(request_id="req-off", cycles=12, proposed=0, accepted=0)
    on_rep = make_run_report(request_id="req-on", cycles=12, proposed=48, accepted=24)
    # Engine responses omit token_ids -> 0/1 checked (text-parity-only).
    off_rep["cases"][0]["token_ids"] = None
    on_rep["cases"][0]["token_ids"] = None
    off_rep["overall_delivered_tok_s"] = 162.3
    on_rep["overall_delivered_tok_s"] = 301.8
    off_rep["gpu_power_limits_w"] = {"GPU-1": {"min_w": 425.0, "max_w": 425.0, "mean_w": 425.0}}
    on_rep["gpu_power_limits_w"] = {"GPU-1": {"min_w": 425.0, "max_w": 525.0, "mean_w": 469.2}}

    trace_lines = []
    for i in range(12):
        trace_lines.append(make_draft_round_line([(1, "req-on", 4, 2)], round_idx=i, round_us=8000))
        trace_lines.append(make_round_line([make_member(req_id=1, raw_draft_len=4, verified_draft_len=4, accepted_drafts=2)]))
        trace_lines.append(make_cycle_line([(1, [1, 2, 3, 4], [1, 2, 3], 4)], cycle_ms=8.0))
    trace_path = tmp_path / "nit2.jsonl"
    trace_path.write_text("\n".join(trace_lines) + "\n", encoding="utf-8")
    off_path = tmp_path / "off.json"
    on_path = tmp_path / "on.json"
    off_path.write_text(json.dumps(off_rep), encoding="utf-8")
    on_path.write_text(json.dumps(on_rep), encoding="utf-8")

    # 1. compare-lossless stdout + JSON
    rc_cmp = p0.main(["compare-lossless", str(off_path), str(on_path), "--candidate-trace", str(trace_path)])
    assert rc_cmp == 0
    out_cmp = capsys.readouterr().out
    assert "token_ids_checked=0/1 (text-parity-only)" in out_cmp
    assert "ON traced @ 425-525W (301.8 tok/s) vs OFF untraced @ 425W (162.3 tok/s)" in out_cmp
    assert "rough figure only, not a matched speed A/B" in out_cmp

    # 2. analyze Markdown + JSON
    md_path = tmp_path / "nit2.md"
    json_path = tmp_path / "nit2.json"
    rc_an = p0.main(
        [
            "analyze",
            "--run-report",
            str(on_path),
            "--trace-file",
            str(trace_path),
            "--reference-report",
            str(off_path),
            "--output-json",
            str(json_path),
            "--output-md",
            str(md_path),
        ]
    )
    assert rc_an == 0
    md = md_path.read_text(encoding="utf-8")
    rep = json.loads(json_path.read_text(encoding="utf-8"))
    assert rep["lossless"]["parity_scope"] == "text_parity_only"
    assert rep["lossless"]["token_ids_checked_cases"] == 0
    assert rep["rough_speed_comparison"]["is_matched_speed_ab"] is False
    assert rep["rough_speed_comparison"]["power_limits_differ"] is True
    assert rep["rough_speed_comparison"]["trace_state_differs"] is True
    assert "token_ids_checked=0/1" in md
    assert "text-parity-only" in md
    assert "425-525W" in md
    assert "425W" in md
    assert "rough figure only, not a matched speed A/B" in md


# ---------------------------------------------------------------------------
# Realistic Local HTTP Mock Server (Buffered Post-Shutdown Trace + Realistic OFF Arm)
# ---------------------------------------------------------------------------


class _PooledHTTPServer(http.server.ThreadingHTTPServer):
    request_queue_size = 128


class _MockCuteAfdServer:
    """Real local stdlib HTTP mock of CuteAFD `/v1/*`.

    Models production CuteAFD semantics:
      - Buffers ALL `draft_round` + `constrained_round` trace lines in memory and
        flushes to `trace_file` ONLY on clean shutdown (`__exit__`).
      - OFF arm (`speculation_enabled=False`) realistically models `DRAFT_POLICY=off`
        with a loaded drafter: `/v1/stats` counts `rounds > 0` with `verified_drafts=0`,
        `accepted_drafts=0`; optional `emit_off_usage_cycles=True` also emits
        `usage.speculation` with `proposed=0, accepted=0, cycles=N`.
      - ON arm emits exact matching `usage.speculation.cycles` == trace rounds per request.
    """

    def __init__(
        self,
        *,
        model_id: str = "mock-qwen4",
        trace_file: Path | None = None,
        speculation_enabled: bool = True,
        emit_off_usage_cycles: bool = False,
        zero_constrained_accepted: bool = False,
        power_limit_w: float = 425.0,
        mutate_case: str | None = None,
        mutate_mode: str = "content",
        wrong_grammar_kind: str | None = None,
        expected_api_key: str | None = None,
        concurrency_barrier: int | None = None,
    ) -> None:
        self.model_id = model_id
        self.trace_file = trace_file
        self.speculation_enabled = speculation_enabled
        self.emit_off_usage_cycles = emit_off_usage_cycles
        self.zero_constrained_accepted = zero_constrained_accepted
        self.power_limit_w = power_limit_w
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
        self._stats_draft_rounds = 0
        self._stats_verified_drafts = 0
        self._stats_accepted_drafts = 0
        self._req_counter = 0
        self._start_t = time.monotonic()

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _check_auth(self) -> bool:
                auth = self.headers.get("Authorization")
                with parent._lock:
                    parent.auth_headers_seen.append(auth)
                if parent.expected_api_key is not None and auth != f"Bearer {parent.expected_api_key}":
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
                        # Realistic DRAFT_POLICY=off with loaded drafter STILL counts rounds > 0!
                        self._send_json(
                            {
                                "draft_policy": {
                                    "policy": "history" if parent.speculation_enabled else "off",
                                    "rounds": parent._stats_draft_rounds,
                                    "verified_drafts": parent._stats_verified_drafts,
                                    "accepted_drafts": parent._stats_accepted_drafts,
                                }
                            }
                        )
                elif parsed_url.path == "/v1/thermal":
                    now_s = time.monotonic() - parent._start_t
                    payload: dict[str, Any] = {
                        "now_s": round(now_s, 3),
                        "current": {
                            "gpus": [{"index": 0, "uuid": "GPU-mock-0", "power_limit_w": parent.power_limit_w}]
                        },
                    }
                    qs = urllib.parse.parse_qs(parsed_url.query)
                    if "from" in qs:
                        payload["window"] = {
                            "gpus": [
                                {
                                    "index": 0,
                                    "uuid": "GPU-mock-0",
                                    "power_limit_w": {
                                        "min": parent.power_limit_w,
                                        "max": parent.power_limit_w,
                                        "mean": parent.power_limit_w,
                                    },
                                }
                            ]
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
                        content = json.dumps(_SCHEMA_VALID_JSON_RESPONSES[schema_name], separators=(",", ":"))
                    elif has_tools:
                        finish_reason = "tool_calls"
                        tool_calls = [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "query_metrics",
                                    "arguments": json.dumps(
                                        {"metric": "ttft_ms", "host": "node-gpu-01", "window_minutes": 30, "aggregation": "p99"},
                                        separators=(",", ":"),
                                    ),
                                },
                            }
                        ]
                    else:
                        content = "Unconstrained response matching prompt."

                    sig = f"{reasoning_content}|{content}|{json.dumps(tool_calls)}".encode("utf-8")
                    token_ids = [1000 + b for b in sig[:24]]

                    should_mutate = parent.mutate_case is not None and (
                        parent.mutate_case == "*" or parent.mutate_case in prompt
                    )
                    if should_mutate:
                        if parent.mutate_mode == "content":
                            if has_schema:
                                obj = json.loads(content)
                                for key in ("service", "release_id"):
                                    if key in obj:
                                        obj[key] = obj[key] + "-MUT"
                                content = json.dumps(obj, separators=(",", ":"))
                            else:
                                content = content + "X"
                        elif parent.mutate_mode == "bad_schema":
                            content = json.dumps({"schema": "wrong", "ok": True}, separators=(",", ":"))
                        elif parent.mutate_mode == "finish_reason":
                            finish_reason = "length"
                        elif parent.mutate_mode == "reasoning":
                            reasoning_content = "Diverged reasoning."
                        elif parent.mutate_mode == "tool_calls" and tool_calls:
                            tool_calls[0]["function"]["arguments"] = json.dumps(
                                {"metric": "decode_tok_s", "host": "node-gpu-01", "window_minutes": 30, "aggregation": "p99"},
                                separators=(",", ":"),
                            )
                        elif parent.mutate_mode == "token_ids":
                            token_ids = list(token_ids)
                            token_ids[3] += 99

                    http_rid = str(uuid.uuid4())
                    is_constrained = has_schema or has_tools
                    with parent._lock:
                        parent.requests_seen.append(body)
                        parent._req_counter += 1
                        req_id = parent._req_counter

                        usage_spec: dict[str, Any] | None = None
                        if parent.speculation_enabled:
                            if is_constrained:
                                # 4 rounds per constrained case (1 reasoning + 3 answer) -> 4 cases = 12 answer rounds >= 10!
                                gkind = parent.wrong_grammar_kind or ("json_schema" if has_schema else "tool_call")
                                acc_ans = 0 if parent.zero_constrained_accepted else 4
                                acc_reas = 0 if parent.zero_constrained_accepted else 2
                                total_acc = acc_reas + acc_ans + acc_ans
                                usage_spec = {"request_id": http_rid, "proposed": 23, "accepted": total_acc, "cycles": 4}
                                parent._stats_draft_rounds += 4
                                parent._stats_verified_drafts += 23
                                parent._stats_accepted_drafts += total_acc
                                if parent.trace_file is not None:
                                    # Emit realistic 3-record triplets (draft_round, constrained_round, cycle)
                                    # with 1 reasoning + 4 answer rounds (3 uncut + 1 at0_neural violation).
                                    # Across 4 cases this yields 12 uncut answer rounds spread evenly (3 each).
                                    # On the at0_neural round, kept raw drafts [999, 201, 202, 203, 204, 205] match
                                    # subsequent tokens to exercise real direct trace replay.
                                    r_specs = [
                                        (not thinking_disabled, "answer" if thinking_disabled else "reasoning", 5, 5, acc_reas, "none", None, "none", 0, [10, 11, 12, 13, 14], [10 + k for k in range(1 + acc_reas)], 8.8),
                                        (False, "answer", 6, 0, 0, "grammar_violation", 0, "neural", 0, [999, 201, 202, 203, 204, 205], [200], 7.1),
                                        (False, "answer", 6, 6, acc_ans, "none", None, "none", 1 if "compact" in prompt else 0, [201, 202, 203, 204, 205, 206], [201 + k for k in range(1 + acc_ans)], 9.14),
                                        (False, "answer", 6, 6, acc_ans, "none", None, "none", 1 if "compact" in prompt else 0, [301, 302, 303, 304, 305, 306], [301 + k for k in range(1 + acc_ans)], 9.14),
                                    ]
                                    for r_idx, (in_r, ph, raw_l, ver_l, acc_l, tr_r, tr_at, tr_src, f_tok, nt, ct, cyc_ms) in enumerate(r_specs):
                                        parent._trace_buffer.append(
                                            make_draft_round_line([(req_id, http_rid, raw_l, acc_l)], round_idx=req_id * 10 + r_idx, round_us=int(cyc_ms * 1000))
                                        )
                                        parent._trace_buffer.append(
                                            make_round_line(
                                                [
                                                    make_member(
                                                        req_id=req_id,
                                                        grammar_kind=gkind,
                                                        in_reasoning=in_r,
                                                        phase=ph,
                                                        raw_draft_len=raw_l,
                                                        verified_draft_len=ver_l,
                                                        accepted_drafts=acc_l,
                                                        truncation_reason=tr_r,
                                                        grammar_truncated_at=tr_at,
                                                        grammar_truncated_source=tr_src,
                                                        forced_unaccepted_tokens=f_tok,
                                                    )
                                                ]
                                            )
                                        )
                                        parent._trace_buffer.append(
                                            make_cycle_line([(req_id, nt, ct, ver_l)], cycle_ms=cyc_ms, verify_ms=cyc_ms - 1.3)
                                        )
                            else:
                                # Unconstrained control: 2 rounds per request (8 cases = 16 rounds >= 10), cycles == 2!
                                usage_spec = {"request_id": http_rid, "proposed": 12, "accepted": 8, "cycles": 2}
                                parent._stats_draft_rounds += 2
                                parent._stats_verified_drafts += 12
                                parent._stats_accepted_drafts += 8
                                if parent.trace_file is not None:
                                    for r_idx in range(2):
                                        parent._trace_buffer.append(
                                            make_draft_round_line([(req_id, http_rid, 6, 4)], round_idx=req_id * 10 + r_idx, round_us=9140)
                                        )
                                        parent._trace_buffer.append(
                                            make_round_line([make_member(req_id=req_id, grammar_kind="none", raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)])
                                        )
                                        parent._trace_buffer.append(
                                            make_cycle_line([(req_id, [1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5], 6)], cycle_ms=9.14, verify_ms=7.84)
                                        )
                        else:
                            # Realistic DRAFT_POLICY=off with loaded drafter: rounds > 0, proposed == 0, accepted == 0!
                            parent._stats_draft_rounds += 4
                            if parent.emit_off_usage_cycles:
                                usage_spec = {"request_id": http_rid, "proposed": 0, "accepted": 0, "cycles": 4}

                    usage_obj: dict[str, Any] = {
                        "prompt_tokens": 32,
                        "completion_tokens": len(token_ids),
                        "total_tokens": 32 + len(token_ids),
                    }
                    if usage_spec is not None:
                        usage_obj["speculation"] = usage_spec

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
                            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason, "token_ids": token_ids}],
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
        if self.trace_file is not None and self._trace_buffer:
            self.trace_file.parent.mkdir(parents=True, exist_ok=True)
            self.trace_file.write_text("\n".join(self._trace_buffer) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# End-to-End Integration Tests Covering Every Review #4719 + #4723 Finding
# ---------------------------------------------------------------------------


def test_end_to_end_post_shutdown_trace_join_and_realistic_off_arm(tmp_path: Path):
    """Covers post-shutdown request_id join, cycles match, answer rounds, and [BLOCKER 1] realistic OFF arm."""
    trace_file = tmp_path / "speculation-trace.jsonl"
    off_run = tmp_path / "off_run.json"
    on_run = tmp_path / "on_run.json"
    summary_json = tmp_path / "phase0_summary.json"
    summary_md = tmp_path / "phase0_report.md"

    with pytest.raises(SystemExit) as exc_info:
        p0.build_parser().parse_args(["run", "--trace-file", str(trace_file)])
    assert exc_info.value.code == 2

    # 1. Realistic DRAFT_POLICY=off server with loaded drafter (rounds > 0, proposed == 0, accepted == 0).
    with _MockCuteAfdServer(speculation_enabled=False, emit_off_usage_cycles=True) as off_srv:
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
        assert off_srv._stats_draft_rounds > 0
    assert rc_off == 0
    off_data = json.loads(off_run.read_text(encoding="utf-8"))
    assert off_data["speculation_usage_totals"]["cycles"] > 0
    assert off_data["speculation_usage_totals"]["proposed"] == 0
    assert off_data["speculation_usage_totals"]["accepted"] == 0

    # 2. Spec-ON traced server; trace remains unflushed until shutdown.
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=trace_file) as on_srv:
        rc_on = p0.main(
            [
                "run",
                "--base-url",
                on_srv.url,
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
        assert not trace_file.exists() or trace_file.stat().st_size == 0

    assert trace_file.exists() and trace_file.stat().st_size > 0

    # 3. Post-shutdown analyze + lossless check MUST PASS (including realistic OFF arm with cycles > 0!).
    rc_analyze = p0.main(
        [
            "analyze",
            "--run-report",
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
    assert report["decision"]["status"] == "OK"
    assert report["decision"]["real_grammar_lossless_gate"] == "PASS"
    assert report["lossless"]["passed"] is True
    assert report["lossless"]["activity_checks"]["off_usage_cycles"] > 0
    assert report["lossless"]["activity_checks"]["off_proposed_drafts"] == 0
    assert report["lossless"]["activity_checks"]["off_accepted_drafts"] == 0
    assert report["lossless"]["activity_checks"]["on_constrained_usage_accepted"] > 0
    assert report["lossless"]["activity_checks"]["on_constrained_trace_accepted"] > 0
    assert report["slices"]["strict_json_schema_c1"]["phases"]["answer"]["rounds"] == 12
    assert report["slices"]["unconstrained_control_c1"]["unconstrained"]["rounds"] == 16
    assert report["decision"]["phase2b_verdict_basis"] == "direct_trace_replay_time_gain"
    assert report["slices"]["strict_json_schema_c1"]["phase2b"]["replay"]["available"] is True
    assert report["decision"]["phase2b"] == "GO"
    assert report["decision"]["phase2a"] == "NO-GO"  # Honest Phase 2a saving on mock compact rounds < 5%!
    md_text = summary_md.read_text(encoding="utf-8")
    assert "Direct Step-0 Replay" in md_text
    assert "rough figure only, not a matched speed A/B" in md_text


def test_review4723_blocker1_off_arm_accepts_nonzero_rounds_rejects_nonzero_proposed(tmp_path: Path):
    """[BLOCKER 1] OFF arm allows rounds/cycles > 0 when proposed==0 & accepted==0, but rejects proposed > 0."""
    off_no_usage = tmp_path / "off_no_usage.json"
    off_with_cycles = tmp_path / "off_with_cycles.json"
    on_run = tmp_path / "on_run.json"
    trace_file = tmp_path / "trace.jsonl"

    with _MockCuteAfdServer(speculation_enabled=False, emit_off_usage_cycles=False) as s_off1:
        assert p0.main(["run", "--base-url", s_off1.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(off_no_usage)]) == 0
        assert s_off1._stats_draft_rounds == 16
    with _MockCuteAfdServer(speculation_enabled=False, emit_off_usage_cycles=True) as s_off2:
        assert p0.main(["run", "--base-url", s_off2.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(off_with_cycles)]) == 0
        assert s_off2._stats_draft_rounds == 16
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=trace_file) as s_on:
        assert p0.main(["run", "--base-url", s_on.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(on_run)]) == 0

    assert p0.main(["compare-lossless", str(off_no_usage), str(on_run), "--candidate-trace", str(trace_file)]) == 0
    assert p0.main(["compare-lossless", str(off_with_cycles), str(on_run), "--candidate-trace", str(trace_file)]) == 0

    # OFF arm with proposed > 0 (even with accepted == 0!) MUST FAIL!
    bad_off = json.loads(off_with_cycles.read_text(encoding="utf-8"))
    bad_off["cases"][0]["speculation_usage"]["proposed"] = 3
    bad_off_path = tmp_path / "bad_off.json"
    bad_off_path.write_text(json.dumps(bad_off), encoding="utf-8")
    assert p0.main(["compare-lossless", str(bad_off_path), str(on_run), "--candidate-trace", str(trace_file)]) == 1


def test_review4723_important4_per_request_activity_rejects_zero_constrained_accepted(tmp_path: Path):
    """[IMPORTANT 4] 0 accepted drafts under a grammar MUST FAIL even if unconstrained suite or /v1/stats accepted drafts."""
    off_run = tmp_path / "off.json"
    on_run = tmp_path / "on.json"
    trace_file = tmp_path / "trace.jsonl"

    with _MockCuteAfdServer(speculation_enabled=False) as s_off:
        assert p0.main(["run", "--base-url", s_off.url, "--suites", "strict_json_schema", "unconstrained_control", "--warmup", "0", "--json-out", str(off_run)]) == 0
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=trace_file, zero_constrained_accepted=True) as s_on:
        assert p0.main(["run", "--base-url", s_on.url, "--suites", "strict_json_schema", "unconstrained_control", "--warmup", "0", "--json-out", str(on_run)]) == 0

    # Inject a fake lagging /v1/stats delta into the saved report to prove it is ignored.
    on_data = json.loads(on_run.read_text(encoding="utf-8"))
    for sr in on_data["suite_runs"]:
        sr["draft_policy_delta"] = {"rounds": 100, "verified_drafts": 400, "accepted_drafts": 250}
    on_run.write_text(json.dumps(on_data), encoding="utf-8")

    # Unconstrained control had 64 accepted drafts and fake /v1/stats had 250, yet constrained cases had 0 -> MUST FAIL!
    cmp = p0.compare_lossless_reports(
        json.loads(off_run.read_text(encoding="utf-8")),
        on_data,
        candidate_trace=p0.parse_trace_file(trace_file),
    )
    assert cmp["passed"] is False
    assert cmp["activity_checks"]["on_accepted_drafts"] > 0
    assert cmp["activity_checks"]["on_constrained_usage_accepted"] == 0
    assert cmp["activity_checks"]["on_constrained_trace_accepted"] == 0
    assert any(f["kind"] == "drafts_inactive_on_arm" for f in cmp["failures"])


def test_rejects_two_drafts_off_wrong_grammar_and_bad_schema(tmp_path: Path):
    off1 = tmp_path / "off1.json"
    off2 = tmp_path / "off2.json"
    with _MockCuteAfdServer(speculation_enabled=False) as s1, _MockCuteAfdServer(speculation_enabled=False) as s2:
        assert p0.main(["run", "--base-url", s1.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(off1)]) == 0
        assert p0.main(["run", "--base-url", s2.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(off2)]) == 0

    cmp_off = p0.compare_lossless_reports(json.loads(off1.read_text()), json.loads(off2.read_text()), candidate_trace=None)
    assert cmp_off["passed"] is False
    assert {"drafts_inactive_on_arm", "missing_candidate_trace"}.issubset({f["kind"] for f in cmp_off["failures"]})

    on_wrong_g = tmp_path / "on_wrong_g.json"
    wrong_trace = tmp_path / "wrong_g.jsonl"
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=wrong_trace, wrong_grammar_kind="none") as s_wrong:
        assert p0.main(["run", "--base-url", s_wrong.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(on_wrong_g)]) == 0
    assert p0.main(["compare-lossless", str(off1), str(on_wrong_g), "--candidate-trace", str(wrong_trace)]) == 1

    bad_off = tmp_path / "bad_off.json"
    bad_on = tmp_path / "bad_on.json"
    bad_trace = tmp_path / "bad_trace.jsonl"
    with (
        _MockCuteAfdServer(speculation_enabled=False, mutate_case="*", mutate_mode="bad_schema") as s_boff,
        _MockCuteAfdServer(speculation_enabled=True, trace_file=bad_trace, mutate_case="*", mutate_mode="bad_schema") as s_bon,
    ):
        assert p0.main(["run", "--base-url", s_boff.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(bad_off)]) == 1
        assert p0.main(["run", "--base-url", s_bon.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(bad_on)]) == 1
    cmp_bad = p0.compare_lossless_reports(json.loads(bad_off.read_text()), json.loads(bad_on.read_text()), candidate_trace=p0.parse_trace_file(bad_trace))
    assert cmp_bad["passed"] is False
    assert any(f["kind"] == "schema_invalid" for f in cmp_bad["failures"])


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
def test_lossless_detects_every_divergence_mode_including_token_ids(
    tmp_path: Path, suite: str, mutate_case: str, mutate_mode: str, expected_snippet: str
):
    ref_out = tmp_path / "ref.json"
    cand_out = tmp_path / "cand.json"
    trace_file = tmp_path / "trace.jsonl"
    diff_out = tmp_path / "diff.json"

    with _MockCuteAfdServer(speculation_enabled=False) as ref_srv:
        assert p0.main(["run", "--base-url", ref_srv.url, "--suites", suite, "--warmup", "0", "--nonce-seed", "999", "--json-out", str(ref_out)]) == 0
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=trace_file, mutate_case=mutate_case, mutate_mode=mutate_mode) as cand_srv:
        expected_rc = 1 if mutate_mode == "finish_reason" else 0
        assert p0.main(["run", "--base-url", cand_srv.url, "--suites", suite, "--warmup", "0", "--nonce-seed", "999", "--json-out", str(cand_out)]) == expected_rc

    assert p0.main(["compare-lossless", str(ref_out), str(cand_out), "--candidate-trace", str(trace_file), "--json-out", str(diff_out)]) == 1
    diff = json.loads(diff_out.read_text(encoding="utf-8"))
    assert diff["passed"] is False
    assert diff["mismatches"] == 1
    assert any(expected_snippet in f["detail"] for f in diff["failures"])


@pytest.mark.parametrize("concurrency", [8, 16])
def test_real_concurrency_saturation_at_c8_and_c16(tmp_path: Path, concurrency: int):
    out_json = tmp_path / f"run_c{concurrency}.json"
    with _MockCuteAfdServer(speculation_enabled=True, concurrency_barrier=concurrency) as srv:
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
    assert data["suite_runs"][0]["peak_inflight"] == concurrency
    assert len({c["prompt_sha256"] for c in data["cases"]}) == 2 * concurrency


def test_max_tokens_default_disable_thinking_max_cases_and_fail_on_length(tmp_path: Path):
    assert p0.DEFAULT_MAX_TOKENS == 2048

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
                "--max-cases",
                "2",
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
    assert len(constrained_reqs) == 2 and len(unconstrained_reqs) == 2
    assert all(r["max_tokens"] == 2048 for r in srv.requests_seen)
    assert all(r.get("enable_thinking") is False for r in constrained_reqs)
    assert all("enable_thinking" not in r for r in unconstrained_reqs)

    trunc_run = tmp_path / "trunc_run.json"
    trunc_trace = tmp_path / "trunc_trace.jsonl"
    with _MockCuteAfdServer(speculation_enabled=True, trace_file=trunc_trace, mutate_case="incident_triage", mutate_mode="finish_reason") as trunc_srv:
        assert p0.main(["run", "--base-url", trunc_srv.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(trunc_run)]) == 1
    trunc_analysis = tmp_path / "trunc_analysis.json"
    assert p0.main(["analyze", "--run-report", str(trunc_run), "--trace-file", str(trunc_trace), "--json-out", str(trunc_analysis)]) == 1
    an_rep = json.loads(trunc_analysis.read_text(encoding="utf-8"))
    assert an_rep["decision"]["status"] == "NO_DATA"
    assert any("finish_reason='length'" in r for r in an_rep["decision"]["no_data_reasons"])


def test_api_key_file_and_env_only_rejects_cli_value_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    with pytest.raises(SystemExit) as exc_info:
        p0.build_parser().parse_args(["run", "--api-key", "secret-in-argv"])
    assert exc_info.value.code == 2

    key_file = tmp_path / "api.key"
    key_file.write_text("file-secret-token\n", encoding="utf-8")
    with _MockCuteAfdServer(expected_api_key="file-secret-token") as srv1:
        assert p0.main(["run", "--base-url", srv1.url, "--api-key-file", str(key_file), "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(tmp_path / "a1.json")]) == 0
        assert all(h == "Bearer file-secret-token" for h in srv1.auth_headers_seen)

    monkeypatch.setenv("CUTEAFD_API_KEY", "env-secret-token")
    monkeypatch.delenv("CUTEAFD_API_KEY_FILE", raising=False)
    with _MockCuteAfdServer(expected_api_key="env-secret-token") as srv2:
        assert p0.main(["run", "--base-url", srv2.url, "--suites", "strict_json_schema", "--warmup", "0", "--json-out", str(tmp_path / "a2.json")]) == 0
        assert all(h == "Bearer env-secret-token" for h in srv2.auth_headers_seen)


def test_parse_glm5_flash_and_mimo_custom_loop_trace_enables_replay_and_row_slope():
    # Custom-loop families (`glm5`, `glm5_flash`, `mimo_v2`) emit a raw token line
    # with `request_ids`, `lengths`, `neural_tokens` (nullable per member), and
    # `committed_tokens`, WITHOUT `cycle_ms`; timings come from `draft_round`.
    lines: list[str] = []
    for r in range(12):
        # Alternate 1-row violation round and 5-row uncut round across two requests so OLS slope > 0.
        is_viol = (r % 2 == 0)
        rid = 1 if r < 6 else 2
        hid = f"http-{rid}"
        round_us = 7000 if is_viol else 8600
        verify_us = 5200 if is_viol else 6800
        lines.append(
            json.dumps(
                {
                    "type": "draft_round",
                    "round": r,
                    "lane": 0,
                    "round_us": round_us,
                    "draft_us": 1500,
                    "verify_us": verify_us,
                    "requests": [{"id": rid, "request_id": hid, "proposed": 0 if is_viol else 4, "accepted_drafts": 0 if is_viol else 3}],
                }
            )
        )
        lines.append(
            json.dumps(
                {
                    "round": r + 1,
                    "spec": not is_viol,
                    "request_ids": [rid],
                    "lengths": [0 if is_viol else 4],
                    "accepted": [0 if is_viol else 3],
                    "neural_tokens": [[999, 102, 103, 104]] if is_viol else [[102, 103, 104, 105]],
                    "committed_tokens": [[101]] if is_viol else [[102, 103, 104, 106]],
                    "finished": [False],
                }
            )
        )
        lines.append(
            make_round_line(
                [
                    make_member(
                        req_id=rid,
                        grammar_kind="tool_call",
                        phase="answer",
                        raw_draft_len=4,
                        verified_draft_len=0 if is_viol else 4,
                        accepted_drafts=0 if is_viol else 3,
                        truncation_reason="grammar_violation" if is_viol else "none",
                        grammar_truncated_at=0 if is_viol else None,
                        grammar_truncated_source="neural" if is_viol else "none",
                    )
                ],
                family="glm5_flash",
            )
        )
    # Also include one undrafted member (`neural_tokens: [None]`) to verify null-safe parsing.
    lines.append(
        json.dumps(
            {
                "type": "draft_round",
                "round": 12,
                "lane": 0,
                "round_us": 7000,
                "draft_us": 0,
                "verify_us": 6500,
                "requests": [{"id": 2, "request_id": "http-2", "proposed": 0, "accepted_drafts": 0}],
            }
        )
    )
    lines.append(
        json.dumps(
            {
                "round": 13,
                "spec": False,
                "request_ids": [2],
                "lengths": [0],
                "accepted": [0],
                "neural_tokens": [None],
                "committed_tokens": [[200]],
                "finished": [True],
            }
        )
    )
    lines.append(
        make_round_line(
            [
                make_member(
                    req_id=2,
                    grammar_kind="tool_call",
                    phase="answer",
                    raw_draft_len=0,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    truncation_reason="none",
                    grammar_truncated_at=None,
                    grammar_truncated_source="none",
                )
            ],
            family="glm5_flash",
        )
    )

    parsed = p0.parse_trace_lines(lines)
    assert parsed.families == ["glm5_flash"]
    assert all(m.committed_tokens is not None for m in parsed.members)
    assert all(m.neural_tokens is not None for m in parsed.members)
    assert parsed.members[-1].neural_tokens == ()
    assert all(t.rows is not None for t in parsed.timings)

    rep = p0.analyze_trace_slice(
        "tool_call_required_c1",
        parsed,
        expect_constrained=True,
        min_rounds_per_suite=10,
    )
    assert rep["no_data_reasons"] == []
    assert rep["phase2b"]["replay"]["available"] is True
    assert rep["phase2a"]["replay"]["available"] is True
    assert rep["timing"]["per_row_slope_detail"]["available"] is True
    assert rep["timing"]["per_row_slope_detail"]["cycle_slope_ms_per_row"] == pytest.approx(0.4, abs=1e-6)


def test_parse_partial_trace_never_backfills_rows_across_rounds():
    # Regression for Review #5528: when round A's token record is missing and
    # round B's `draft_round` is missing/skipped (`round_us == 0`), round B's
    # raw token record must NEVER overwrite round A's verify width. Rows come
    # strictly from the same `draft_round`'s per-request `proposed` counts
    # when no `cycle_ms` records carry `rows`.
    lines = [
        # Round A: 1-row round (`proposed == 0`), token record missing.
        json.dumps(
            {
                "type": "draft_round",
                "round": 0,
                "lane": 0,
                "round_us": 7000,
                "draft_us": 1500,
                "verify_us": 5200,
                "requests": [{"id": 1, "request_id": "http-1", "proposed": 0, "accepted_drafts": 0}],
            }
        ),
        # Round B: `round_us == 0` (skipped by timing parser), 5-row token record emitted.
        json.dumps(
            {
                "type": "draft_round",
                "round": 1,
                "lane": 0,
                "round_us": 0,
                "draft_us": 1500,
                "verify_us": 0,
                "requests": [{"id": 1, "request_id": "http-1", "proposed": 4, "accepted_drafts": 3}],
            }
        ),
        json.dumps(
            {
                "round": 2,
                "spec": True,
                "request_ids": [1],
                "lengths": [4],
                "accepted": [3],
                "neural_tokens": [[10, 11, 12, 13]],
                "committed_tokens": [[10, 11, 12, 14]],
                "finished": [False],
            }
        ),
        # Round C: `draft_round` lacks `proposed` field -> rows must stay None (never borrowed from B).
        json.dumps(
            {
                "type": "draft_round",
                "round": 2,
                "lane": 0,
                "round_us": 8600,
                "draft_us": 1500,
                "verify_us": 6800,
                "requests": [{"id": 1, "request_id": "http-1", "accepted_drafts": 3}],
            }
        ),
        json.dumps(
            {
                "round": 3,
                "spec": True,
                "request_ids": [1],
                "lengths": [4],
                "accepted": [3],
                "neural_tokens": [[20, 21, 22, 23]],
                "committed_tokens": [[20, 21, 22, 24]],
                "finished": [False],
            }
        ),
    ]
    parsed = p0.parse_trace_lines(lines)
    assert len(parsed.timings) == 2
    assert parsed.timings[0].round_ms == pytest.approx(7.0)
    assert parsed.timings[0].rows == 1  # From round A's own proposed=0, NOT round B's 5!
    assert parsed.timings[1].round_ms == pytest.approx(8.6)
    assert parsed.timings[1].rows is None  # Missing proposed stays None, never borrowed!

