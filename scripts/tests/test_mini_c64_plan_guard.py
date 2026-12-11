"""Offline qualification guard over projected, sealed Mini dry-run receipts.

Negative/fixed-request cases below mutate recorded fields solely to exercise
the guard contract. They are not observed plans or runtime quality evidence.
"""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
sys.path.insert(0, str(ROOT / "scripts/bench"))

from mini_c64_plan_guard import TARGET, PoolForecast, extract_deployment, guard


def recorded(job=9952):
    return json.loads((FIXTURES / f"mini-c64-plan-{job}.json").read_text())["deployment_projection"]


def set_field(plan, path, value):
    node = plan
    for name in path[:-1]:
        node = node[name]
    node[path[-1]] = value


def resolved(plan, value):
    for path in (
        ("memory_layout", "pool_tokens"),
        ("estimated_placement", "pool_tokens"),
        ("report", "memory_layout", "pool_tokens"),
    ):
        set_field(plan, path, value)


def ledger(plan):
    return plan["report"]["phase_ledger"]


@pytest.mark.parametrize("job,pool", [(9952, 3999616), (10021, 3995712)])
def test_recorded_auto_plan(job, pool):
    # #9952 failed its old envelope check on the zero sentinel. #10021's
    # corrected envelope passed; both saved forecasts have positive margins.
    assert guard(recorded(job)) == PoolForecast("auto", 0, pool, 3758419)


@pytest.mark.parametrize("requested", [TARGET, TARGET + 1])
def test_fixed_plan_accepts_exact_aligned_pool(requested):
    plan = recorded()
    policy = ledger(plan)["pool_policy"]
    unit = policy["unit_rows"]
    aligned = ((requested + unit - 1) // unit) * unit
    plan["admission"]["pool_tokens"] = requested
    policy.update(raw_requested=requested, requested=aligned)
    resolved(plan, aligned)
    assert guard(plan) == PoolForecast("fixed", requested, aligned, 3758419)
    resolved(plan, aligned + unit)
    with pytest.raises(ValueError, match="fixed request disagrees"):
        guard(plan)


@pytest.mark.parametrize("requested", [False, True, None, "auto", "0", 0.0, -1, 1, TARGET - 1, 2**64])
def test_invalid_request(requested):
    plan = recorded()
    plan["admission"]["pool_tokens"] = requested
    with pytest.raises(ValueError, match="requested pool"):
        guard(plan)


@pytest.mark.parametrize("value", [TARGET - 64, 0, -1, True, float(TARGET), str(TARGET)])
def test_auto_does_not_excuse_short_or_untyped_resolved_pool(value):
    plan = recorded()
    resolved(plan, value)
    with pytest.raises(ValueError, match="pool"):
        guard(plan)


@pytest.mark.parametrize("path,value,reason", [
    (("admission", "kv_pool_size"), 1024, "byte-size"),
    (("estimated_placement", "pool_tokens"), TARGET, "inconsistent"),
    (("report", "memory_layout", "pool_tokens"), TARGET, "inconsistent"),
    (("report", "phase_ledger", "pool_policy", "raw_requested"), 0, "auto request"),
    (("report", "phase_ledger", "pool_policy", "requested"), TARGET, "auto request"),
    (("report", "phase_ledger", "pool_policy", "target"), TARGET - 64, "changed pool target"),
    (("report", "phase_ledger", "pool_policy", "unit_rows"), 0, "unaligned"),
    (("report", "phase_ledger", "pool_policy", "unit_rows"), 3, "unaligned"),
    (("rtx_gpus",), 2, "1RTX"),
    (("spark_ranks",), 1, "1RTX"),
    (("wip_launchable",), False, "not executable"),
    (("report", "fits"), False, "not executable"),
    (("report", "placement_supported"), False, "not executable"),
    (("decode_rows",), 32, "text-only"),
    (("report", "audio"), "auto", "text-only"),
    (("report", "missing_shards"), ["missing"], "incomplete"),
])
def test_other_requirements_continue_to_refuse(path, value, reason):
    plan = recorded()
    set_field(plan, path, value)
    with pytest.raises(ValueError, match=reason):
        guard(plan)


def test_phase_boundary_does_not_pad_or_relax_margin():
    plan = recorded()
    row = ledger(plan)["phases"][0]
    row["opaque"] = row["available"] - row["owned"]
    assert guard(plan).minimum_phase_margin_bytes == 0
    row["opaque"] += 1
    with pytest.raises(ValueError, match="negative phase margin"):
        guard(plan)


@pytest.mark.parametrize("field", ["owned", "opaque", "available"])
@pytest.mark.parametrize("value", [-1, True, None, 1.0, "1", 2**64])
def test_phase_counts_are_unsigned_integers(field, value):
    plan = recorded()
    ledger(plan)["phases"][0][field] = value
    with pytest.raises(ValueError, match=f"phase {field}"):
        guard(plan)


def test_incomplete_duplicate_and_unexpected_phases():
    original = recorded()
    for index in (0, -1):
        plan = deepcopy(original)
        ledger(plan)["phases"].pop(index)
        with pytest.raises(ValueError, match="incomplete phase ledger"):
            guard(plan)
    plan = deepcopy(original)
    ledger(plan)["phases"].append(ledger(plan)["phases"][0])
    with pytest.raises(ValueError, match="duplicate phase"):
        guard(plan)
    plan = deepcopy(original)
    ledger(plan)["phases"][0]["budget"] = "rtx1"
    with pytest.raises(ValueError, match="unexpected/duplicate phase"):
        guard(plan)
    plan = deepcopy(original)
    ledger(plan)["budgets"].pop()
    with pytest.raises(ValueError, match="combined host"):
        guard(plan)


def test_extract_ignores_non_deployment_log_json_and_requires_one_plan():
    plan = recorded()
    text = json.dumps(plan, indent=2)
    assert extract_deployment(text) == plan
    assert extract_deployment('launcher log\n{"diagnostic":true}\n' + text + "\nlauncher done") == plan
    for bad in ("not a plan", text + "\n" + text, '{"spark_roles":'):
        with pytest.raises(ValueError, match="missing or ambiguous"):
            extract_deployment(bad)


def test_cli_cannot_disable_guard_under_optimized_python(tmp_path):
    plan = recorded()
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    cmd = [sys.executable, "-O", str(ROOT / "scripts/bench/mini_c64_plan_guard.py"), str(path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 0
    assert "not live readiness" in result.stdout
    resolved(plan, TARGET - 64)
    path.write_text(json.dumps(plan))
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 1
    assert "resolved pool below target" in result.stderr
    assert not result.stdout
