"""CPU-only worklist & contract tests for ``qwen4moe2``, Qwen4 MoE's two-GPU head split.

No CUDA compilation. Mirrors ``test_qwen4_head_split_exports.py`` and verifies the
exact 22-stem (14 exact + 8 ``*_live``) SparkInfer contract, fail-closed checks on
older pins or incomplete inventories, SM120 enforcement, and OFF-by-default CMake/WIP
and placement gating.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"

EXPECTED_EXACT_CAPS = {
    "qwen4moe2_gdn_commit": 64,
    "qwen4moe2_shared": 4096,
    "qwen4moe2_attn_post_c": 4096,
    "qwen4moe2_attn_post_c_kv_fp8": 4096,
    "qwen4moe2_gdn_m64": 64,
    "qwen4moe2_gdn_m4096": 4096,
    "qwen4moe2_attn_projection_m64": 64,
    "qwen4moe2_attn_projection_m4096": 4096,
    "qwen4moe2_attn_o_m64": 64,
    "qwen4moe2_attn_o_m4096": 4096,
    "qwen4moe2_sparse_gqa_m64": 64,
    "qwen4moe2_sparse_gqa_m4096": 4096,
    "qwen4moe2_sparse_gqa_kv_fp8_m64": 64,
    "qwen4moe2_sparse_gqa_kv_fp8_m4096": 4096,
}

EXPECTED_LIVE_CAPS = {
    "qwen4moe2_shared_live": 4096,
    "qwen4moe2_attn_post_c_live": 4096,
    "qwen4moe2_attn_post_c_kv_fp8_live": 4096,
    "qwen4moe2_gdn_m64_live": 64,
    "qwen4moe2_attn_projection_m64_live": 64,
    "qwen4moe2_attn_o_m64_live": 64,
    "qwen4moe2_sparse_gqa_m64_live": 64,
    "qwen4moe2_sparse_gqa_kv_fp8_m64_live": 64,
}


@pytest.fixture
def exporter(monkeypatch):
    def module(name, **attrs):
        stub = ModuleType(name)
        stub.__path__ = []
        vars(stub).update(attrs)
        monkeypatch.setitem(sys.modules, name, stub)
        return stub

    prefix = "b12x.integration.cuteafd"
    module("_pinned_sparkinfer", REVISION="test-pin")
    module("b12x")
    module("b12x.integration")
    module(prefix)
    module(f"{prefix}._qwen4moe_topology", program_inventory=lambda capacities=(): [])
    module(f"{prefix}.qwen4moe_w8a8", compile_qwen4moe_w8a8_aot=lambda **kw: kw)
    core = module(
        f"{prefix}.qwen4moe_core",
        program_inventory=lambda *, index_tail=False: {"qwen4moe_hc_pre": (4096, None)},
        compile_qwen4moe_core=lambda name, *, live_rows=False: (name, live_rows),
    )
    monkeypatch.syspath_prepend(str(AOT))
    spec = importlib.util.spec_from_file_location("qwen4moe2_exporter", AOT / "export_b12x_dsv4_aot.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded, core


def live_work(geometries, *, major=12, minor=0, context_split_only=False):
    from live_programs import LiveExportContext
    from live_programs.qwen4moe import append_live_work

    work = []
    append_live_work(
        work,
        LiveExportContext(
            geometries=tuple(geometries),
            decode_rows=64,
            prefill_rows=4096,
            max_context=1 << 20,
            context_split="off",
            kv_caches={},
            dense_families=(),
            glmf_wide_decode_rows=128,
            geometry_context=lambda name, requested: requested,
            page_rows=64,
            args=SimpleNamespace(context_split_only=context_split_only),
            props=SimpleNamespace(major=major, minor=minor),
        ),
    )
    return work


def _attach_head_split_inventory(core_mod, *, exact=None, live=None):
    exact_map = EXPECTED_EXACT_CAPS if exact is None else exact
    live_map = EXPECTED_LIVE_CAPS if live is None else live

    def head_split_program_inventory(*, include_live=False):
        out = {name: (cap, None) for name, cap in exact_map.items()}
        if include_live:
            out.update({name: (cap, None) for name, cap in live_map.items()})
        return out

    core_mod.head_split_program_inventory = head_split_program_inventory


def test_qwen4moe2_exports_exact_14_plus_8_live_22_stem_contract(exporter):
    mod, core = exporter
    _attach_head_split_inventory(core)

    exact_work = mod.qwen4moe_work(("qwen4moe2",), 120)
    assert len(exact_work) == 14
    exact_stems = {mod.program_stem(*row[:3]): row for row in exact_work}
    assert set(exact_stems) == set(EXPECTED_EXACT_CAPS)
    for name, cap in EXPECTED_EXACT_CAPS.items():
        family, suffix, op, params, build = exact_stems[name]
        assert family == "qwen4moe2"
        assert suffix == op == name.removeprefix("qwen4moe2_")
        assert params == {"max_rows": cap}
        assert build() == (name, False)

    live = live_work(("qwen4moe2",))
    assert len(live) == 8
    live_stems = {mod.program_stem(*row[:3]): row for row in live}
    assert set(live_stems) == set(EXPECTED_LIVE_CAPS)
    for name, cap in EXPECTED_LIVE_CAPS.items():
        family, suffix, op, params, build = live_stems[name]
        assert family == "qwen4moe2"
        assert suffix == op == name.removeprefix("qwen4moe2_")
        assert params == {"max_rows": cap, "live_rows": True}
        assert build() == (name.removesuffix("_live"), True)

    assert len(exact_stems | live_stems) == 22
    assert not any(n.endswith("_m4096_live") or n.endswith("gdn_commit_live") for n in live_stems)


def test_qwen4moe2_fails_closed_on_old_pin_sm121_and_inventory_drift(exporter):
    mod, core = exporter
    # Pre-head-split pin lacks head_split_program_inventory.
    with pytest.raises(ValueError, match="head_split_program_inventory"):
        mod.qwen4moe_work(("qwen4moe2",), 120)
    with pytest.raises(ValueError, match="head_split_program_inventory"):
        live_work(("qwen4moe2",))

    # Older pin still exports qwen4moe untouched when qwen4moe2 is not requested.
    assert len(mod.qwen4moe_work(("qwen4moe",), 120)) == 1
    assert len(live_work(("qwen4moe",))) == 1

    # SM121 Spark target refuses qwen4moe2.
    _attach_head_split_inventory(core)
    with pytest.raises(ValueError, match="SM120"):
        mod.qwen4moe_work(("qwen4moe2",), 121)
    with pytest.raises(ValueError, match="SM120"):
        live_work(("qwen4moe2",), major=12, minor=1)

    # Missing exact stem refuses.
    _attach_head_split_inventory(core, exact={k: v for k, v in EXPECTED_EXACT_CAPS.items() if k != "qwen4moe2_shared"})
    with pytest.raises(ValueError, match="qwen4moe2_shared"):
        mod.qwen4moe_work(("qwen4moe2",), 120)

    # Extra unexpected exact stem refuses.
    _attach_head_split_inventory(core, exact={**EXPECTED_EXACT_CAPS, "qwen4moe2_extra": 64})
    with pytest.raises(ValueError, match="qwen4moe2_extra"):
        mod.qwen4moe_work(("qwen4moe2",), 120)

    # Missing live twin or illegal _m4096_live twin refuses.
    _attach_head_split_inventory(core, live={k: v for k, v in EXPECTED_LIVE_CAPS.items() if k != "qwen4moe2_shared_live"})
    with pytest.raises(ValueError, match="qwen4moe2_shared_live"):
        live_work(("qwen4moe2",))
    _attach_head_split_inventory(core, live={**EXPECTED_LIVE_CAPS, "qwen4moe2_gdn_m4096_live": 4096})
    with pytest.raises(ValueError, match="qwen4moe2_gdn_m4096_live"):
        live_work(("qwen4moe2",))


def test_qwen4moe2_registration_and_off_by_default_gating(exporter):
    mod, _ = exporter
    assert "qwen4moe2" in mod.VALID_GEOMETRIES
    assert mod.geometry_context("qwen4moe2", 1 << 20) == 1 << 20

    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        from placement_groups.catalog import OWNERS
    finally:
        sys.path.pop(0)
    # Keep scripts/lib/placement_groups/catalog.py untouched until the SparkInfer pin bump:
    # catalog.py is hashed into store._implementation("assembler") and every native worker's
    # bootstrap closure, so adding qwen4moe2 early would invalidate all existing placement keys.
    assert OWNERS["qwen4moe"] == "qwen"
    assert "qwen4moe2" not in OWNERS

    # Default placement-jobs.json keeps qwen4moe2 OFF until the SparkInfer pin bump.
    jobs = json.loads((ROOT / "scripts/build/placement-jobs.json").read_text())
    for kind, entries in jobs.items():
        for name, _, args in entries:
            assert "qwen4moe2" not in " ".join(args), f"unexpected qwen4moe2 in default placement job {kind}/{name}"

    # CMake & WIP build keep qwen4moe2 gated OFF by default and opt-in ON via explicit switch.
    cmake_root = (ROOT / "native/CMakeLists.txt").read_text()
    assert 'option(CUTEAFD_ENABLE_QWEN4_MOE_HEAD_SPLIT_AOT' in cmake_root and 'OFF)' in cmake_root
    cmake_dsv4 = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    assert "if(CUTEAFD_ENABLE_QWEN4_MOE_HEAD_SPLIT_AOT)" in cmake_dsv4
    assert 'set(qwen4_moe_geometries "${qwen4_moe_geometries},qwen4moe2")' in cmake_dsv4
    wip = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    assert 'CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT:-OFF' in wip
    assert '-DCUTEAFD_ENABLE_QWEN4_MOE_HEAD_SPLIT_AOT=' in wip
