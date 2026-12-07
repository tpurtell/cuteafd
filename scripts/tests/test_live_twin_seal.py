"""Every family's WIP AOT seal (scripts/lib/wip_aot_scopes.py check_programs) validates each
``*_live`` entry against its exact-row program: same op (or op plus ``_live``), params, geometry
(KV record and layout included), scalars and pointers plus one trailing ``live_rows_ptr``. Only
``live_rows: true`` and a trellis core's 64-row capacity may differ. The fixture holds real exact
and live pairs from sealed HY4, ERNIE, LFM3, Step 5, DSV4 and MiniMax WIP slots."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PAIRS = json.loads((ROOT / "scripts" / "tests" / "fixtures" / "live-twin-pairs.json").read_text())
SEAL_FAMILIES = {"dense_trellis_k6": "hy4", "hy4": "hy4", "hy4f2": "hy4_flash", "ernie55": "ernie55_flash",
                 "lfm3": "lfm3", "step5": "step5", "dsv4p": "deepseek_v4", "minimax": "minimax_m3"}


@pytest.fixture(scope="module")
def scopes():
    spec = importlib.util.spec_from_file_location("_wip_aot_scopes_live_twin",
                                                  ROOT / "scripts" / "lib" / "wip_aot_scopes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ids(pairs):
    return [pair["live"]["name"] for pair in pairs]


def test_fixture_covers_every_live_family_slot():
    assert {pair["slot"] for pair in PAIRS} == {
        "claude-hy4live318", "claude-ernielive314b", "claude-lfm3live322c", "claude-step5live319f",
        "claude-dsv4live317c", "claude-minimaxlive321"}
    ops = {pair["exact"]["op"] for pair in PAIRS}
    assert {"trellis_linear", "mla_dsa_decode_fp8", "csa_attention_kv_i8_i4", "mla_rank_pack_fp8"} <= ops


@pytest.mark.parametrize("pair", PAIRS, ids=_ids(PAIRS))
def test_real_twins_pass(scopes, pair):
    assert scopes.live_twin_mismatch(pair["exact"], pair["live"]) is None
    assert scopes.live_twin_mismatches({"programs": [pair["exact"], pair["live"]]}) == {}


def _mutations(pair):
    exact = pair["exact"]
    yield "op", lambda live: live.update(op=f"{exact['op']}_other")
    yield "op of another program", lambda live: live.update(op="rms_norm")
    yield "params", lambda live: live["params"].update(max_rows=live["params"]["max_rows"] * 2)
    yield "params key", lambda live: live["params"].update(kv_format="i4")
    yield "params live_rows", lambda live: live["params"].pop("live_rows")
    geometry = sorted(k for k in exact.get("geometry") or {} if k != "max_rows")
    yield "geometry", lambda live: live["geometry"].update({geometry[0]: "changed"})
    yield "geometry live_rows", lambda live: live["geometry"].pop("live_rows")
    yield "pointer shape", lambda live: live["pointers"][0].update(shape="[rows,1]")
    yield "no live_rows_ptr", lambda live: live["pointers"].pop()
    yield "pointer order", lambda live: live["pointers"].insert(0, live["pointers"].pop())
    yield "scalars", lambda live: live["scalars"].append({"name": "extra", "type": "int32"})
    yield "capacity", lambda live: live.update(capacity_rows=live["capacity_rows"] + 1)


CASES = [(pair, label, mutate) for pair in PAIRS for label, mutate in _mutations(pair)]


@pytest.mark.parametrize("pair,label,mutate", CASES,
                         ids=[f"{pair['live']['name']}-{label}" for pair, label, _ in CASES])
def test_a_mismatched_twin_fails(scopes, pair, label, mutate):
    live = copy.deepcopy(pair["live"])
    mutate(live)
    if label == "params live_rows":
        # No longer a live entry: the exact program then appears twice, and nothing is a twin.
        assert scopes.live_twin_mismatch(pair["exact"], live) is not None
        return
    assert scopes.live_twin_mismatch(pair["exact"], live) is not None
    bad = scopes.live_twin_mismatches({"programs": [pair["exact"], live]})
    assert list(bad) == [live["name"]]


def test_kv_record_or_layout_change_fails(scopes):
    pair = next(p for p in PAIRS if p["exact"]["op"] == "csa_attention_kv_i8_i4")
    for key, value in (("record_bytes", 656), ("key_strides", [52224, 816, 1]), ("kv_format", "i8")):
        live = copy.deepcopy(pair["live"])
        live["geometry"][key] = value
        assert scopes.live_twin_mismatch(pair["exact"], live) == f"geometry ['{key}']"
    live = copy.deepcopy(pair["live"])
    live["pointers"][1]["shape"] = "[num_cache_pages,64,656]"
    assert scopes.live_twin_mismatch(pair["exact"], live) == "pointers"


def test_trellis_cap_is_the_only_capacity_change(scopes):
    pair = next(p for p in PAIRS if p["exact"]["op"] == "trellis_linear")
    assert pair["exact"]["params"]["max_rows"] == 4096 and pair["live"]["params"]["max_rows"] == 64
    for rows in (4096, 128, 32):
        live = copy.deepcopy(pair["live"])
        live["params"]["max_rows"] = live["geometry"]["max_rows"] = live["capacity_rows"] = rows
        assert scopes.live_twin_mismatch(pair["exact"], live) is not None
    other = next(p for p in PAIRS if p["exact"]["op"] == "mla_dsa_decode_fp8")
    live = copy.deepcopy(other["live"])
    live["params"]["max_rows"] = live["geometry"]["max_rows"] = 64
    assert scopes.live_twin_mismatch(other["exact"], live) is not None
    live = copy.deepcopy(pair["live"])
    live["scratch_bytes_at_capacity"] = {k: v * 1024 for k, v in pair["exact"]["scratch_bytes_at_capacity"].items()}
    assert scopes.live_twin_mismatch(pair["exact"], live) == "scratch_bytes_at_capacity"


def test_orphan_duplicate_and_wrong_family_fail(scopes):
    pair = PAIRS[1]
    exact, live = pair["exact"], pair["live"]
    assert scopes.live_twin_mismatches({"programs": [live]}) == {live["name"]: "no exact-row program"}
    assert scopes.live_twin_mismatches({"programs": [exact, live, live]}) == {live["name"]: "duplicate"}
    moved = {**live, "family": "hy42"}
    assert scopes.live_twin_mismatches({"programs": [exact, moved]}) == {live["name"]: "no exact-row program"}


@pytest.mark.parametrize("pair", PAIRS, ids=_ids(PAIRS))
def test_every_family_seal_refuses_a_bad_twin(scopes, pair, tmp_path):
    family = SEAL_FAMILIES[pair["live"]["family"]]
    live = copy.deepcopy(pair["live"])
    live["op"] = "wrong_op"
    path = tmp_path / "PROGRAMS.json"
    path.write_text(json.dumps({"programs": [pair["exact"], live]}))
    with pytest.raises(ValueError, match=r"not the twin of their exact-row program: .*_live \(op 'wrong_op'"):
        scopes.check_programs(family, path)


@pytest.mark.parametrize("family", ["ergo", "lfm3", "ernie55_flash", "mimo_v2", "deepseek_v4", "minimax_m3",
                                    "step5", "hy4", "hy4_flash"])
def test_shared_check_runs_before_every_family_inventory(scopes, family, tmp_path):
    pair = PAIRS[0]
    live = copy.deepcopy(pair["live"])
    live["params"]["kv_format"] = "i4"
    path = tmp_path / "PROGRAMS.json"
    path.write_text(json.dumps({"programs": [pair["exact"], live]}))
    with pytest.raises(ValueError, match="not the twin of their exact-row program"):
        scopes.check_programs(family, path)
