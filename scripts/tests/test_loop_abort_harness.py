"""Offline loop-abort evidence must use the shipped rules and fail closed."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
TESTS = ROOT / "rust/crates/cuteafd-daemon/tests"
spec = importlib.util.spec_from_file_location("loop_harness", TESTS / "loop-abort-fidelity-harness.py")
harness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(harness)


@pytest.mark.parametrize("period,length,position,rule", [
    (1, 2000, 1025, "Fast"),
    (8, 2000, 1032, "Fast"),
    (256, 3000, 2048, "Fast"),
    (257, 3000, 2342, "Repeat"),
    (300, 3000, 2643, "Repeat"),
])
def test_shipped_boundary_matches_rust(period, length, position, rule):
    ids = [i % period for i in range(length)]
    assert harness.feed(harness.shipped_guard(), ids) == (position, (rule, period))
    assert harness.feed(harness.RepeatGuard(0, 8, 0, 8), ids) is None


def test_fixture_is_the_full_rust_fixture():
    fixture = ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/repeat_guard_fixture.json"
    assert harness.run_fixture(fixture) == 0


def write_windows(tmp_path, tokens, roles):
    path = tmp_path / "windows.json"
    path.write_text(json.dumps({"windows": [{"id": "test", "tokens": tokens, "roles": roles}]}))
    return path


def test_eligibility_uses_period_gate_and_ignores_context(tmp_path):
    assert harness.rule_r_min_tokens() == 2342
    assert harness.rule_f_min_tokens() == 1025
    path = write_windows(tmp_path, [0] * 3000 + list(range(1024)), ["ctx"] * 3000 + ["gen"] * 1024)
    metrics = harness.fidelity_metrics(path)
    assert metrics["tokens"] == 1024
    assert metrics["fires"] == metrics["rule_r_eligible"] == metrics["rule_f_eligible"] == 0
    path = write_windows(tmp_path, list(range(2342)), ["gen"] * 2342)
    metrics = harness.fidelity_metrics(path)
    assert metrics["rule_r_eligible"] == metrics["rule_f_eligible"] == 1


def test_replay_stops_on_first_false_positive(tmp_path):
    path = write_windows(tmp_path, [0] * 2000, ["gen"] * 2000)
    with pytest.raises(ValueError, match=r"FIRE .*#test at token 1025 rule=Fast period=1"):
        harness.fidelity_metrics(path)


@pytest.mark.parametrize("tokens,roles", [([1], []), ([1], ["unknown"]), ([-1], ["gen"]), (["1"], ["gen"])])
def test_malformed_windows_are_not_silently_skipped(tmp_path, tokens, roles):
    with pytest.raises(ValueError, match="malformed"):
        harness.fidelity_metrics(write_windows(tmp_path, tokens, roles))


def test_config_inventory_is_pinned_and_excludes_media_and_retired():
    registry = ROOT / "rust/crates/cuteafd-bench/src/fidelity_dataset.rs"
    configs = list(harness.registered_configs(registry))
    assert len(configs) == 32
    assert ("ling33-flash-v2_20261230_own-text-fp8-f32",
            "050aa7a54658173bac5afe672bda524f599d4736") in configs
    assert ("nemochonk-nano-v2_20261230_own-text-mxfp4-f32",
            "e6414089b5373c2cecf4fa58aa7a637b5831d686") in configs
    assert ("muse-glimmer-1.5-30b-v1_20261221_own-text-bf16-f32",
            "1510556f3e0c93d982bed5bcd7dcee45ef742ddc") in configs
    assert ("hy4.1-flash-v1_20261225_own-text-bf16-f32",
            "3b04613dc523c2ab28496000f5d1b620e260d16a") in configs
    assert ("glm54-v2_20261224_own-text-bf16-f32",
            "662d576afa625bb1ba822b8bc27114dcfa8a429b") in configs
    assert ("nemochonk-flash-v2_20261222_own-text-mxfp4-f32",
            "66b91261e0ecf8ca6fd70165ef5657596fb8e43e") in configs
    assert ("deepseek_v41-v2_20261214_1214",
            "11ae471b0ff4220d442b94824f351002aa3978ef") in configs
    assert ("qwen4-35b-a3b-v2_20261211_own-text-bf16-f32",
            "9b60ff33e1d232bf1570c1aad53e1d0b2fc4e007") in configs
    assert ("ergo-bf16-v1_20261202_own-text",
            "76bdd92f086c5a1ab1b740d5e28385eb681b2fed") in configs
    assert ("lfm3-1.7b-v2_20261202_own-text-bf16-full",
            "cd191c884b71b2804956a8ac31238dc059a3ea4c") in configs
    assert ("ernie55-flash-v1_20261126_own-text-bf16-f32",
            "9a56c66355e8927559a4f8ffde912ab6354157bf") in configs
    assert ("inkling2-mini-v1_20261124_own-text-native",
            "eabfaec64c7e96206ac1dffbbe51ad6deb73f635") in configs
    assert ("hy4-v1_20261122_own-text-bf16-f32",
            "ac045b800155a747ac4292a48ea9155728f5863a") in configs
    assert ("hy4-flash-v1_20261118_own-text-bf16-f32",
            "0b1a914773c77072e768ee20ea2899806f554476") in configs
    assert ("inkling2-small-v1_20261113_own-text-mxfp8-f32",
            "a09a542737757710542b2460b5e1334ef6f79853") in configs
    assert ("kimi-k31-v1_20261105_own-text-effort-matched-mxfp4-f32",
            "777591fb926da184844a9d44fa95017cd9128133") in configs
    assert ("minimax-m3_1-flash-v1_20261105_own-text-native",
            "87e0e905e8cf787e4471dfb1ae92eb9219c90fbf") in configs
    assert len({name for name, _ in configs}) == len(configs)
    assert all(len(revision) == 40 for _, revision in configs)
    assert all(not name.endswith("_media") for name, _ in configs)
