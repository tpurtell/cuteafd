"""Offline Spark load-balance scorer for PROFILE=expert-routes logs (#408)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('expert_route_balance', ROOT / 'scripts/bench/expert-route-balance.py')
erb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(erb)


def _uniform(tp, rule, unique, steps=8000):
    result = erb.score(erb.synthetic_uniform([unique], steps, 408), [tp], [rule], 'unique', False, None, 0)
    return result['rules'][rule][str(tp)]


def test_rules_place_every_unit_once():
    for rule in erb.RULES:
        for tp in (4, 6):
            for expert in (0, 1, 2, 255):
                assert sum(erb.rank_units(rule, expert, 40, tp)) == erb.UNITS


def test_uniform_routes_reproduce_408():
    assert _uniform(6, 'exl3-k4', 8)['mean'] == pytest.approx(0.1875)
    assert _uniform(6, 'exl3-k4', 43)['p99'] == pytest.approx(0.1875)
    assert _uniform(4, 'exl3-k4', 23)['mean'] == pytest.approx(0.25)


def test_log_records_score_from_topk_and_expert_rows(tmp_path):
    log = tmp_path / 'expert-routes-raptor.jsonl'
    records = [
        {'event': 'expert_routes', 'kind': 'mtp_verify', 'layer': 3, 'rows': 2, 'topk': [[0, 1], [1, 2]],
         'weights': [[0.5, 0.5], [0.5, 0.5]]},
        {'event': 'expert_routes', 'kind': 'prefill', 'layer': 4, 'rows': 100, 'expert_rows': [[5, 60], [9, 140]]},
        {'event': 'expert_timing'},
    ]
    log.write_text('\n'.join(json.dumps(r) for r in records) + '\n{"event": "expert_rou')
    out = tmp_path / 'score.json'
    assert erb.main([str(log), '--tp', '6', '--rule', 'exl3-k4', '--json', str(out)]) == 0
    result = json.loads(out.read_text())
    assert result['kinds_seen'] == {'mtp_verify': 1, 'prefill': 1}
    assert result['rules']['exl3-k4']['6']['layer_steps'] == 2
    assert erb.record_experts(records[0]) == {0: 1, 1: 2, 2: 1}
    # Kind filter and row weighting.
    assert erb.main([str(log), '--tp', '4', '--kind', 'decode']) == 2
    rows = erb.score(erb.read_log([log]), [6], ['exl3-k4'], 'rows', False, {'prefill'}, 0)
    loads, _ = erb.step_loads({5: 60, 9: 140}, 4, 'exl3-k4', 6, 'rows', False)
    assert rows['rules']['exl3-k4']['6']['mean'] == pytest.approx(max(loads) / sum(loads))


def test_shared_expert_joins_every_layer_step():
    loads, placed = erb.step_loads({1: 1}, 40, 'exl3-k4', 6, 'unique', True)
    assert len(placed) == 2 and sum(loads) == 32


def test_cli_refuses_bad_arguments(capsys):
    for argv in (['--synthetic-uniform', '8', '--rule', 'nope'], ['--synthetic-uniform', '8', '--tp', '0'], []):
        with pytest.raises(SystemExit):
            erb.main(argv)
