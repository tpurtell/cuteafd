"""CPU-only unit tests for Phase 0 Constrained Speculation Harness (#1289)."""
from __future__ import annotations

import ast
import http.server
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

HARNESS_PATH = Path(__file__).resolve().parents[1] / "bench" / "constrained_spec_phase0.py"
SPEC = importlib.util.spec_from_file_location("constrained_spec_phase0", HARNESS_PATH)
assert SPEC is not None and SPEC.loader is not None
p0 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = p0
SPEC.loader.exec_module(p0)


def make_member(
    *,
    req_id: int = 1,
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
    return {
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
            assert case.response_format["type"] == "json_schema"
            js = case.response_format["json_schema"]
            assert js["strict"] is True
            p0.validate_strict_json_schema(js["schema"], f"{name}.{case.case_id}")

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
    for case in suites["unconstrained_control"]:
        assert case.constrained is False
        assert case.expected_grammar_kind == "none"
        assert case.response_format is None
        assert case.tools is None
        assert case.tool_choice is None


def test_parse_exact_rust_trace_lines_and_companion_timings():
    lines = [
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
        json.dumps({"type": "draft_round", "round_us": 12500, "draft_us": 1500, "verify_us": 10000, "requests": [{"id": 11}, {"id": 12}]}),
        json.dumps({"cycle_ms": 15.0, "draft_ms": 2.0, "verify_ms": 12.0, "seqs": 2, "rows": 8}),
        # Prefixed log line wrapping a valid JSON record should still parse cleanly.
        "2026-12-25T10:00:00Z INFO trace: " + make_round_line([make_member(req_id=12, accepted_drafts=2)], family="qwen4"),
        # Truncated trailing JSON line (like a live file mid-flush) must be ignored cleanly.
        '{"type":"constrained_round","family":"qwen4","requests":[',
    ]
    parsed = p0.parse_trace_lines(lines)
    assert parsed.constrained_round_records == 2
    assert parsed.ignored_lines == 1
    assert parsed.families == ["deepseek_v41", "qwen4"]
    assert len(parsed.members) == 3
    assert len(parsed.timings) == 2
    assert parsed.timings[0].round_ms == pytest.approx(12.5)
    assert parsed.timings[1].round_ms == pytest.approx(15.0)
    m0, m1, m2 = parsed.members
    assert (m0.family, m0.lane, m0.phase, m0.all_masks_none, m0.batch_constrained_seqs) == (
        "deepseek_v41",
        1,
        "reasoning",
        True,
        2,
    )
    assert (m1.grammar_truncated_at, m1.grammar_truncated_source, m1.truncation_reason) == (
        0,
        "neural",
        "grammar_violation",
    )
    assert m2.family == "qwen4" and m2.accepted_drafts == 2


def test_phase2b_never_credits_copy_or_later_indices_or_non_violation_reasons():
    lines = [
        # Uncut comparator rounds in answer phase: accepted_drafts = 4.
        *[
            make_round_line([make_member(req_id=1, raw_draft_len=6, verified_draft_len=6, accepted_drafts=4)])
            for _ in range(4)
        ],
        # High-volume non-eligible truncations that MUST receive ZERO Phase 2b credit:
        # 1) index 0 but source == "copy"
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
        # 2) neural source, but index > 0 (positions 1 and 2)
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
        # 3) index 0 neural, but stop_token / shadow_error / terminated (not grammar_violation)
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
    res = p0.analyze_trace_slice("non_eligible", parsed)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert ans["total_grammar_violations"] == 10
    assert ans["eligible_at0_neural_rounds"] == 0
    assert ans["excluded_violations"]["at0_copy"] == 5
    assert ans["excluded_violations"]["later_index_neural"] == 5
    assert ans["capacity_bounded_credit_tokens"] == 0.0
    assert p2b["gross_whole_request_ceiling"] == 0.0
    assert p2b["net_whole_request_ceiling"] == 0.0
    assert p2b["verdict"] == "NO-GO"


def test_phase2b_splits_reasoning_and_answer_and_uses_post_reasoning_comparator():
    lines = [
        # 20 reasoning rounds: low uncut acceptance = 1, plus 2 reasoning-phase k=0 neural misses.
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
        # 4 answer uncut rounds: high post-reasoning acceptance = 4.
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
        # 2 answer k=0 neural misses.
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
    res = p0.analyze_trace_slice("reasoning_answer_split", parsed)

    # Reasoning emitted: 20*(1+1) + 2*(1+0) = 42
    # Answer emitted: 4*(1+4) + 2*(1+0) = 22
    # Whole-request emitted: 64
    assert res["phases"]["reasoning"]["emitted_tokens"] == 42
    assert res["phases"]["answer"]["emitted_tokens"] == 22
    assert res["constrained"]["emitted_tokens"] == 64

    p2b = res["phase2b"]
    assert p2b["answer_phase"]["comparator"]["workload_uncut_mean_accepted"] == pytest.approx(4.0)
    assert p2b["reasoning_phase"]["comparator"]["workload_uncut_mean_accepted"] == pytest.approx(1.0)
    # Answer credit = 2 * 4.0 = 8.0 (never polluted by reasoning comparator 1.0 or reasoning misses).
    assert p2b["answer_phase"]["capacity_bounded_credit_tokens"] == pytest.approx(8.0)
    # Reasoning credit reported separately: 2 * 1.0 = 2.0.
    assert p2b["reasoning_phase"]["capacity_bounded_credit_tokens"] == pytest.approx(2.0)
    assert p2b["gross_whole_request_ceiling"] == pytest.approx(8.0 / 64.0)
    assert p2b["verdict"] == "GO"


def test_phase2b_bounds_credit_by_remaining_capacity_upper_bound():
    lines = [
        # 10 uncut answer rounds with accepted_drafts = 5 (emitted = 60).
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
        # 3 eligible k=0 neural misses near end of generation (emitted = 3, total = 63):
        # Unbounded credit = 3 * 5 = 15 (15/63 = 23.8% -> would look GO!).
        # Capacity upper bound = max(0, remaining_capacity - 1):
        #   rem=2 -> 1 draft, rem=1 -> 0 drafts, rem=0 -> 0 drafts => total bounded credit = 1.0 (1.59% -> NO-GO!).
        make_round_line(
            [
                make_member(
                    req_id=1,
                    raw_draft_len=6,
                    verified_draft_len=0,
                    accepted_drafts=0,
                    remaining_capacity=2,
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
                    remaining_capacity=1,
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
                    remaining_capacity=0,
                    truncation_reason="grammar_violation",
                    grammar_truncated_at=0,
                    grammar_truncated_source="neural",
                )
            ]
        ),
    ]
    parsed = p0.parse_trace_lines(lines)
    res = p0.analyze_trace_slice("capacity_clamped", parsed)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert ans["capacity_clamped_rounds"] == 3
    assert ans["unbounded_credit_tokens"] == pytest.approx(15.0)
    assert ans["capacity_bounded_credit_tokens"] == pytest.approx(1.0)
    assert p2b["unbounded_whole_request_ceiling"] == pytest.approx(15.0 / 63.0)
    assert p2b["gross_whole_request_ceiling"] == pytest.approx(1.0 / 63.0)
    assert p2b["verdict"] == "NO-GO"


def test_phase2b_handles_missing_answer_comparator_explicitly():
    lines = [
        # Reasoning has uncut rounds, but answer has 100% k=0 neural collapse (zero uncut answer rounds).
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
    res = p0.analyze_trace_slice("all_answer_collapsed", parsed)
    p2b = res["phase2b"]
    ans = p2b["answer_phase"]
    assert p2b["missing_answer_comparator"] is True
    assert ans["comparator"]["status"] == "missing_comparator_heuristic_upper_bound"
    assert ans["comparator"]["uncut_active_rounds"] == 0
    assert ans["comparator"]["eligible_using_missing_fallback"] == 3
    # Fallback uses raw_draft_len=4 (bounded by remaining_capacity-1=29): 3 * 4 = 12 credit over 20+3=23 emitted.
    assert ans["capacity_bounded_credit_tokens"] == pytest.approx(12.0)
    assert p2b["verdict"] == "GO"


def test_phase2b_mask_overhead_flips_borderline_go_to_nogo_at_c16():
    # Construct a C16 batch with gross ceiling = 5.8% (> 5.0% bar before overhead).
    # Per request: 16 uncut rounds * (1+4)=80 emitted + 2 k=0 neural misses * (1+0)=2 emitted = 82 emitted?
    # Let's make exact math simple: 100 emitted total, 1.5 * 4 = 6.0 credit => 6.0% gross ceiling!
    # 19 uncut rounds (accepted=4 -> 95 emitted) + 5 rounds:
    #   actually: 18 uncut (accepted=4 -> 90 emitted), 2 k=0 misses (accepted=0 -> 2 emitted)? 8/92=8.7%.
    #   Use 22 uncut (accepted=4 -> 110 emitted) + 2 k=0 misses -> 8 / 112 = 7.14%.
    #   Use 27 uncut (accepted=4 -> 135 emitted) + 2 k=0 misses -> 8 / 137 = 5.8394%!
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
    # 10 ms round time at C16 => 16 * 50 us = 0.80 ms overhead => 8% latency tax -> flips 5.84% to -2.0%!
    lines.append(json.dumps({"cycle_ms": 10.0, "seqs": 16, "rows": 64}))
    parsed = p0.parse_trace_lines(lines)

    c16_fast = p0.analyze_trace_slice("c16_10ms", parsed, mask_overhead_us_per_req=50.0)
    assert c16_fast["phase2b"]["gross_whole_request_ceiling"] == pytest.approx(8.0 / 137.0)
    assert c16_fast["timing"]["estimated_mask_overhead_ms"] == pytest.approx(0.8)
    assert c16_fast["phase2b"]["net_whole_request_ceiling"] < 0.0
    assert c16_fast["phase2b"]["verdict"] == "NO-GO"

    # Same trace at 200 ms round latency => 0.80 / 200 = 0.4% tax => net ~ +5.42% -> GO!
    c16_slow = p0.analyze_trace_slice(
        "c16_200ms", parsed, mask_overhead_us_per_req=50.0, round_ms_override=200.0
    )
    assert c16_slow["phase2b"]["net_whole_request_ceiling"] > 0.05
    assert c16_slow["phase2b"]["verdict"] == "GO"


def test_phase2a_go_vs_nogo_flip():
    def build(forced_total: int) -> dict[str, Any]:
        # 20 rounds * (1 + 4) = 100 emitted tokens.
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
        return p0.analyze_trace_slice(f"f{forced_total}", p0.parse_trace_lines(lines))

    nogo = build(4)  # 4/100 = 4.0% < 5.0%
    go = build(5)  # 5/100 = 5.0% >= 5.0%
    assert nogo["phase2a"]["whole_request_forced_unaccepted_rate"] == pytest.approx(0.04)
    assert nogo["phase2a"]["verdict"] == "NO-GO"
    assert go["phase2a"]["whole_request_forced_unaccepted_rate"] == pytest.approx(0.05)
    assert go["phase2a"]["verdict"] == "GO"


class _MockCuteAfdServer:
    """Real local stdlib HTTP mock of CuteAFD `/v1/*` + optional live trace emission."""

    def __init__(
        self,
        *,
        model_id: str = "mock-qwen4",
        trace_file: Path | None = None,
        delay_s: float = 0.0,
        mutate_case: str | None = None,
        mutate_mode: str = "content",
    ) -> None:
        self.model_id = model_id
        self.trace_file = trace_file
        self.delay_s = delay_s
        self.mutate_case = mutate_case
        self.mutate_mode = mutate_mode
        self.requests_seen: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._stats_rounds = 0
        self._stats_violations = 0
        self._stats_forced = 0
        self._req_counter = 0

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, obj: dict[str, Any], code: int = 200) -> None:
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._send_json({"data": [{"id": parent.model_id}]})
                elif self.path == "/v1/stats":
                    with parent._lock:
                        self._send_json(
                            {
                                "speculation": {
                                    "constrained": {
                                        "constrained_rounds": parent._stats_rounds,
                                        "grammar_truncated_rounds": parent._stats_violations,
                                        "stop_truncated_rounds": 0,
                                        "all_masks_none_rounds": 0,
                                        "forced_unaccepted_tokens": parent._stats_forced,
                                    }
                                }
                            }
                        )
                elif self.path == "/v1/thermal":
                    self._send_json({"slowdown": False, "temp_c": 61, "power_cap_w": 425})
                else:
                    self._send_json({"error": "not found"}, code=404)

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json({"error": "not found"}, code=404)
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if parent.delay_s > 0:
                    time.sleep(parent.delay_s)

                prompt = body["messages"][0]["content"]
                has_schema = "response_format" in body
                has_tools = "tools" in body
                finish_reason = "stop"
                reasoning_content = "Checking constraints carefully."
                content = ""
                tool_calls: list[dict[str, Any]] | None = None

                if has_schema:
                    schema_name = body["response_format"]["json_schema"]["name"]
                    content = json.dumps({"schema": schema_name, "ok": True}, separators=(",", ":"))
                elif has_tools:
                    finish_reason = "tool_calls"
                    tool_calls = [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "query_metrics",
                                "arguments": '{"metric":"ttft_ms","host":"node-gpu-01","window_minutes":30,"aggregation":"p99"}',
                            },
                        }
                    ]
                else:
                    content = "Unconstrained response matching prompt."

                if parent.mutate_case and parent.mutate_case in prompt:
                    if parent.mutate_mode == "content":
                        content = content + "X"
                    elif parent.mutate_mode == "finish_reason":
                        finish_reason = "length"
                    elif parent.mutate_mode == "reasoning":
                        reasoning_content = "Diverged reasoning."
                    elif parent.mutate_mode == "tool_calls" and tool_calls:
                        tool_calls[0]["function"]["arguments"] = '{"metric":"decode_tok_s"}'

                with parent._lock:
                    parent.requests_seen.append(body)
                    parent._req_counter += 1
                    req_id = parent._req_counter
                    if has_schema or has_tools:
                        gkind = "json_schema" if has_schema else "tool_call"
                        parent._stats_rounds += 4
                        parent._stats_violations += 1
                        parent._stats_forced += 2 if "compact" in prompt else 0
                        if parent.trace_file is not None:
                            trace_lines = [
                                make_round_line(
                                    [
                                        make_member(
                                            req_id=req_id,
                                            grammar_kind=gkind,
                                            in_reasoning=True,
                                            phase="reasoning",
                                            raw_draft_len=5,
                                            verified_draft_len=5,
                                            accepted_drafts=2,
                                        )
                                    ]
                                ),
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
                                json.dumps({"cycle_ms": 12.0, "seqs": 1, "rows": 7}),
                            ]
                            with parent.trace_file.open("a", encoding="utf-8") as fh:
                                fh.write("\n".join(trace_lines) + "\n")
                                fh.flush()
                    elif parent.trace_file is not None:
                        with parent.trace_file.open("a", encoding="utf-8") as fh:
                            fh.write(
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
                                )
                                + "\n"
                            )
                            fh.flush()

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
                            }
                        ],
                        "usage": {
                            "prompt_tokens": 32,
                            "completion_tokens": 24,
                            "total_tokens": 56,
                        },
                    }
                )

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "_MockCuteAfdServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)


def test_live_http_server_e2e_run_trace_slicing_and_lossless_pass(tmp_path: Path):
    trace_file = tmp_path / "speculation-trace.jsonl"
    json_out = tmp_path / "phase0_summary.json"
    md_out = tmp_path / "phase0_report.md"

    with (
        _MockCuteAfdServer(delay_s=0.004) as ref_srv,
        _MockCuteAfdServer(trace_file=trace_file, delay_s=0.001) as cand_srv,
    ):
        rc = p0.main(
            [
                "run",
                "--base-url",
                cand_srv.url,
                "--reference-url",
                ref_srv.url,
                "--verify-lossless",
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
                "--trace-file",
                str(trace_file),
                "--trace-flush-ms",
                "5",
                "--json-out",
                str(json_out),
                "--markdown-out",
                str(md_out),
            ]
        )
    assert rc == 0
    report = json.loads(json_out.read_text(encoding="utf-8"))
    md = md_out.read_text(encoding="utf-8")

    # Lossless parity must pass across every suite x concurrency cell.
    assert report["lossless"]["passed"] is True
    assert report["decision"]["real_grammar_lossless_gate"] == "PASS"
    assert report["decision"]["claude_42660_hardware_check_required"] is False
    assert report["lossless"]["mismatches"] == 0
    assert report["lossless"]["missing"] == 0
    assert report["lossless"]["total_cases"] == (4 + 4 + 4 + 8) * 2
    assert report["lossless"]["speedup_ratio"] > 1.0

    # Verify byte-offset trace slicing cleanly separated constrained vs unconstrained suites.
    assert "strict_json_schema_c1" in report["slices"]
    assert "compact_json_extraction_c1" in report["slices"]
    assert "unconstrained_control_c1" in report["slices"]
    assert report["slices"]["unconstrained_control_c1"]["constrained"]["rounds"] == 0
    assert report["slices"]["unconstrained_control_c1"]["unconstrained"]["rounds"] == 8
    assert report["slices"]["strict_json_schema_c1"]["phase2b"]["verdict"] == "GO"
    assert report["slices"]["compact_json_extraction_c1"]["phase2a"]["verdict"] == "GO"
    assert report["decision"]["phase2a"] == "GO"
    assert report["decision"]["phase2b"] == "GO"

    # Verify `/v1/stats` delta and `/v1/thermal` snapshots captured.
    sr0 = report["run_metadata"]["suite_runs"][0]
    assert sr0["stats_delta"]["constrained_rounds"] == 16
    assert sr0["json_valid_count"] == 4
    assert report["run_metadata"]["thermal_before"]["power_cap_w"] == 425

    # Verify Markdown report includes Go/No-Go sections and caveats.
    assert "## Overall Verdict" in md
    assert "## Phase 2b Strict Credit Audit" in md
    assert "## Phase 2a Forced-Token Density Audit" in md
    assert "remaining_capacity" in md


@pytest.mark.parametrize(
    ("suite", "mutate_case", "mutate_mode", "expected_snippet"),
    [
        ("strict_json_schema", "incident_triage", "content", "content differs at offset"),
        ("strict_json_schema", "incident_triage", "finish_reason", "finish_reason"),
        ("strict_json_schema", "incident_triage", "reasoning", "reasoning_content differs"),
        ("tool_call_required", "metrics_p99_ttft", "tool_calls", "tool_calls differ"),
    ],
)
def test_lossless_verification_detects_every_divergence_mode(
    tmp_path: Path,
    suite: str,
    mutate_case: str,
    mutate_mode: str,
    expected_snippet: str,
):
    ref_out = tmp_path / "ref.json"
    cand_out = tmp_path / "cand.json"
    diff_out = tmp_path / "diff.json"

    with (
        _MockCuteAfdServer() as ref_srv,
        _MockCuteAfdServer(mutate_case=mutate_case, mutate_mode=mutate_mode) as cand_srv,
    ):
        assert (
            p0.main(
                [
                    "run",
                    "--base-url",
                    ref_srv.url,
                    "--suites",
                    suite,
                    "--concurrency",
                    "1",
                    "--warmup",
                    "0",
                    "--nonce-seed",
                    "999",
                    "--json-out",
                    str(ref_out),
                ]
            )
            == 0
        )
        rc_inline = p0.main(
            [
                "run",
                "--base-url",
                cand_srv.url,
                "--verify-lossless",
                "--reference-report",
                str(ref_out),
                "--suites",
                suite,
                "--concurrency",
                "1",
                "--warmup",
                "0",
                "--nonce-seed",
                "999",
                "--json-out",
                str(cand_out),
            ]
        )
    assert rc_inline == 1
    cand_rep = json.loads(cand_out.read_text(encoding="utf-8"))
    assert cand_rep["lossless"]["passed"] is False
    assert cand_rep["lossless"]["mismatches"] == 1
    assert expected_snippet in cand_rep["lossless"]["failures"][0]["detail"]

    # Standalone `compare-lossless` CLI subcommand must also detect and return exit code 1.
    rc_cmp = p0.main(["compare-lossless", str(ref_out), str(cand_out), "--json-out", str(diff_out)])
    assert rc_cmp == 1
    diff = json.loads(diff_out.read_text(encoding="utf-8"))
    assert diff["passed"] is False
    assert diff["mismatches"] == 1
    assert expected_snippet in diff["failures"][0]["detail"]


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
        make_round_line(
            [make_member(req_id=2, grammar_kind="tool_call", accepted_drafts=2)],
            family="mimo_v2",
        ),
    ]
    trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    rc = p0.main(
        [
            "analyze",
            "--trace-file",
            str(trace_path),
            "--group-by-grammar-kind",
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
    assert set(rep["slices"].keys()) == {"json_schema", "tool_call"}
    # json_schema: 10*4 + 1 = 41 emitted; 1 k=0 neural miss credited 3.0 -> gross = 3/41 = 7.317%
    # overhead = 0.05 ms / 15 ms = 0.333% -> net = 1.07317 / 1.00333 - 1 = 6.96% >= 5% -> GO!
    assert rep["slices"]["json_schema"]["phase2b"]["verdict"] == "GO"
    assert rep["slices"]["tool_call"]["phase2b"]["verdict"] == "NO-GO"
    assert rep["decision"]["phase2b"] == "GO"
    assert rep["decision"]["phase2b_qualifying_slices"] == ["json_schema"]
    assert rep["decision"]["real_grammar_lossless_gate"] == "NOT_RUN"
    assert "claude #42660" in md_out.read_text(encoding="utf-8")
