"""Physical-observation schema unit tests, not checkpoint fidelity fixtures."""
import importlib.util
import json
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "ergo_census", Path(__file__).resolve().parents[1] / "bench" / "ergo-graph-reserve-census.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def observations(rank=0, ranks=1):
    # Arbitrary arithmetic values only; these must never become admission rows.
    unit = MODULE.CHUNK
    common = dict(schema=MODULE.SCHEMA, session_id="unit-test", family="ergo",
                  rank=rank, device=rank, device_uuid=f"unit-test-{rank}", sm="sm_120",
                  site="ergo.segment")
    health = dict(measurement_failed=False, unmeasured_after=False, hard_stopped=False)
    bounds = dict(event_pending_cycles=0, pending_count_after=0, pending_bytes_after=0)
    counters = dict.fromkeys(MODULE.COUNTERS, 0)
    return [
        {**common, **health, "seq": 1, "record_kind": "seed", "charged_after_bytes": 0},
        {**common, **health, "seq": 2, "record_kind": "isolated_capture",
         "charged_after_bytes": unit, "settled_count": 1,
         "capture_delta_attribution": "isolated_single_capture",
         "isolated_single_capture_delta_bytes": unit},
        {**common, **health, **bounds, "seq": 3, "record_kind": "completed_cycle",
         "phase": "decode-c1-r1", "charged_before_bytes": 0, "charged_after_bytes": unit,
         "counters_delta": {**counters, "captures": 1}},
        {**common, "seq": 4, "record_kind": "summary", "status": "ok", "live": False,
         "layout": {"checkpoint": "unit-test", "gpus": ranks, "programs": "a" * 64,
                    "physical_sms": [1, 1 if ranks == 2 else 0]},
         "stats": {"records_emitted": 3, "any_unisolated_capture": False,
                   "multi_capture_refused_settlements": 0, "isolated_capture_count": 1,
                   "largest_isolated_single_capture_growth_bytes": unit,
                   "high_water_charged_bytes": unit,
                   "max_observed_complete_step_growth_bytes": unit}},
    ]


def save(tmp_path, rank, rows):
    path = tmp_path / f"rank-{rank}.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_rank_set_is_not_qualification(tmp_path):
    paths = [save(tmp_path, rank, observations(rank, 2)) for rank in range(2)]
    result = MODULE.collect(paths)
    assert result["status"] == "observed_not_qualified"
    assert len(result["ranks"]) == 2
    assert result["ranks"][0]["working_set"] == dict.fromkeys(
        ("w1", "step_growth", "capture_growth"), MODULE.CHUNK)


@pytest.mark.parametrize("index,key,value", [
    (1, "capture_delta_attribution", "multi_capture_aggregate_refused"),
    (1, "measurement_failed", True), (2, "pending_count_after", 1),
    (2, "seq", 4), (2, "measurement_failed", 0), (3, "status", "failed"), (3, "record_kind", "failure"),
])
def test_refuses_invalid_observation(index, key, value):
    rows = observations()
    rows[index][key] = value
    with pytest.raises(ValueError):
        MODULE.rank_observation(rows)


def test_refuses_incomplete_or_mixed_rank_set(tmp_path):
    first = save(tmp_path, 0, observations(0, 2))
    with pytest.raises(ValueError, match="incomplete rank"):
        MODULE.collect([first])
    rows = observations(1, 2)
    rows[-1]["live"] = True
    with pytest.raises(ValueError, match="differ"):
        MODULE.collect([first, save(tmp_path, 1, rows)])


def test_refuses_truncated_ready_only_or_donor_observation():
    with pytest.raises(ValueError):
        MODULE.rank_observation(observations()[:1])
    rows = observations()
    rows[2]["counters_delta"]["donor_rekeys"] = 1
    with pytest.raises(ValueError, match="discarded"):
        MODULE.rank_observation(rows)


def test_refuses_rank_outside_physical_set():
    with pytest.raises(ValueError, match="invalid coordinator rank"):
        MODULE.rank_observation(observations(2, 2))
