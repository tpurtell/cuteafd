"""LFM3 zero-waste ``*_live`` twins (python/tools/aot/live_programs/lfm3.py, #322),
listed from the real LFM3 coordinator worklist without SparkInfer or a GPU."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"


class _Geometry:
    def __init__(self, world=1):
        self.world = world

    def with_tp(self, world):
        return _Geometry(world)

    def __eq__(self, other):
        return isinstance(other, _Geometry) and other.world == self.world

    def __repr__(self):
        return f"lfm3_dense_nvfp4/tp{self.world}"


@pytest.fixture()
def lfm3(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="test"))

    def stub(name, *symbols, **attrs):
        mod = ModuleType(name)
        for symbol in symbols:
            setattr(mod, symbol, lambda _symbol=symbol, **kw: (_symbol, kw))
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    lfm3_mod = stub("b12x.integration.cuteafd.lfm3", "compile_rms_norm", "compile_post_norm_residual",
                    "compile_post_norm_residual_pre_norm", "compile_embedding", "compile_short_conv",
                    "compile_short_conv_spec", "compile_short_conv_commit", "compile_qkv_post", "compile_gqa_gated")
    pointwise = stub("b12x.integration.cuteafd.pointwise", "compile_bf16_projection_aot")
    rope = stub("b12x.integration.cuteafd.rope", "compile_rope_tables_aot")
    gqa_bms_seal = stub("b12x.integration.cuteafd.gqa_bms_seal",
                        "compile_gqa_bms_seal_aot", "compile_gqa_bms_seal_from_launch_rows_aot")
    stub("b12x.integration.cuteafd.fp8_moe", "compile_fp8_moe_aot",
         GEOMETRIES={"lfm3_dense_nvfp4": _Geometry()})
    stub("b12x")
    stub("b12x.integration")
    stub("b12x.integration.cuteafd", lfm3=lfm3_mod, pointwise=pointwise, rope=rope,
         gqa_bms_seal=gqa_bms_seal)
    monkeypatch.delitem(sys.modules, "lfm3_programs", raising=False)
    import lfm3_programs
    import live_programs.lfm3 as live
    return lfm3_programs, live


def _worklist(lfm3_programs):
    return [("lfm3", *item) for item in lfm3_programs.programs(64, 4096)]


def _context(geometries, minor):
    import live_programs
    return live_programs.LiveExportContext(
        geometries=tuple(geometries), decode_rows=64, prefill_rows=4096, max_context=1 << 18,
        context_split="off", kv_caches={}, dense_families=(), glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context, page_rows=64, args=None,
        props=SimpleNamespace(major=12, minor=minor))


def test_lfm3_twins_cover_every_program_a_bucketed_step_launches(lfm3):
    lfm3_programs, live = lfm3
    work = _worklist(lfm3_programs)
    assert len(work) == 68
    # The drafter's pair comes last, so no earlier index moves; only the recording convolution runs in a step.
    assert [(suffix, op) for _, suffix, op, _, _ in work[-2:]] == [
        ("tp1_conv_spec", "conv_spec"), ("tp1_conv_commit", "conv_commit")]
    assert work[-2][4]() == ("compile_short_conv_spec", {"channels": 2048, "max_rows": 4096})
    assert work[-1][4]() == ("compile_short_conv_commit", {"channels": 2048})
    bms_names = {
        f"lfm3_tp{world}_{stem}_{tag}"
        for world in (1, 2)
        for tag in ("i8_i4m", "i4m")
        for stem in ("qkvg_post_full", "full_gated", "bms_seal_kv", "bms_seal_from_kv")
    }
    twins = live.lfm3_live_twins(work)
    by_name = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in twins}
    assert len(by_name) == len(twins) == 50, "deduplicated; every non-BMS program of a step"
    exact = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in work}
    assert bms_names < set(exact)
    assert set(by_name) == {f"{name}_live" for name in exact if name not in bms_names} - {
        "lfm3_rope_tables_live", "lfm3_tp1_conv_commit_live"}
    assert "lfm3_tp1_conv_spec_live" in by_name
    assert all(f"{name}_live" not in by_name for name in bms_names), "BMS stays exact-row (zero live twins)"
    for world, vocab in ((1, 128000), (2, 64000)):
        for name in (f"tp{world}_embed", f"tp{world}_conv", f"tp{world}_ffn", f"tp{world}_qkvg_post_full_i8_i4",
                     f"tp{world}_full_gated_i4", f"tp{world}_qkvg_post_swa_fp8", f"tp{world}_swa_gated_bf16"):
            assert f"lfm3_{name}_live" in by_name, name
        assert f"lfm3_linear_2048_{vocab}_live" in by_name, "the vocabulary head"
    for name, (op, params, factory) in by_name.items():
        base_op, base_params, base_factory = exact[name.removesuffix("_live")]
        assert op == base_op and params == {**base_params, "live_rows": True}, name
        # The exact SparkInfer compile with live_rows=True and nothing else changed:
        # same capacity, KV format, TP geometry and FFN route.
        symbol, kwargs = factory()
        base_symbol, base_kwargs = base_factory()
        assert symbol == base_symbol and kwargs == {**base_kwargs, "live_rows": True}, name
        assert "live_rows" not in base_kwargs, name
    assert by_name["lfm3_tp2_ffn_live"][2]()[1] == {
        "g": _Geometry(2), "route": "stream", "max_rows": 4096, "wire": False, "live_rows": True}


def test_lfm3_twins_are_sm120_only_idempotent_and_scoped_to_the_geometry(lfm3):
    lfm3_programs, live = lfm3
    work = _worklist(lfm3_programs)
    before = list(work)
    live.append_live_work(work, _context(("glmf",), 0))
    assert work == before, "no LFM3 geometry, no twins"
    live.append_live_work(work, _context(("lfm3",), 1))
    assert work == before, "LFM3 is an SM120 RTX coordinator only"
    live.append_live_work(work, _context(("flash", "lfm3"), 0))
    assert work[:len(before)] == before and len(work) == len(before) + 50
    live.append_live_work(work, _context(("lfm3",), 0))
    assert len(work) == len(before) + 50, "re-appending adds nothing"
    other = [("glmf", "rms_norm", "rms_norm", {"max_rows": 64}, lambda: None)]
    assert not live.lfm3_live_twins(other), "only the LFM3 family"


def test_lfm3_namespace_is_registered_default_and_hashed_for_placement(lfm3):
    import live_programs
    assert "lfm3" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf,lfm3") == ("glmf", "lfm3")
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/lfm3.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
    # Default (#651): CMake and WIP builds export the LFM3 twins, so a default build can
    # bucket the measured two-GPU NVFP4 profile (#358). The namespace activates only on
    # the lfm3 program geometry, so other families' exports are unchanged.
    wip = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    default_wip = wip.split('CUTEAFD_WIP_LIVE_ROW_FAMILIES-', 1)[1].split('}', 1)[0].split(',')
    assert {'glmf', 'minimax', 'dsv4', 'glm', 'ml4', 'lfm3'} <= set(default_wip)
    cmake_defaults = (ROOT / "native/CMakeLists.txt").read_text().split('set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1].split('"', 1)[0].split(';')
    assert cmake_defaults == default_wip
    # The generic CMake branch activates the namespace on the `lfm3` program geometry.
    cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text()
    assert 'string(APPEND CUTEAFD_PROGRAM_GEOMETRY ",lfm3")' in cmake
    assert 'MATCHES "(^|,)(${_ns}|${_ns}2|${_ns}_stage|${_ns}2_stage)(,|$)"' in cmake


def test_lfm3_seal_accepts_exactly_the_exported_twins(lfm3):
    """wip_aot_scopes.lfm3_manifest_ok seals the 68 exact programs (50 base + 16 BMS + the
    drafter's two) plus exactly the 50 non-BMS twins this exporter appends: a live-row build seals, a build
    missing or adding any twin (including a spurious BMS live twin) does not."""
    lfm3_programs, live = lfm3
    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        import wip_aot_scopes
    finally:
        sys.path.remove(str(ROOT / "scripts" / "lib"))
    work = _worklist(lfm3_programs)
    exact = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params} for f, s, op, params, _ in work]
    twins = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params}
             for f, s, op, params, _ in live.lfm3_live_twins(work)]
    manifest = lambda programs: {"families": {"lfm3": {"decode_rows": 64, "prefill_rows": 4096}},
                                 "programs": programs}
    assert wip_aot_scopes.lfm3_manifest_ok(manifest(exact))
    assert wip_aot_scopes.lfm3_manifest_ok(manifest(exact + twins))
    for i in range(len(twins)):
        assert not wip_aot_scopes.lfm3_manifest_ok(manifest(exact + twins[:i] + twins[i + 1:])), twins[i]["name"]
    rope = next(p for p in exact if p["name"] == "lfm3_rope_tables")
    extra = dict(rope, name="lfm3_rope_tables_live", params={**rope["params"], "live_rows": True})
    assert not wip_aot_scopes.lfm3_manifest_ok(manifest(exact + twins + [extra]))
    bms_reader = next(p for p in exact if p["name"] == "lfm3_tp1_full_gated_i8_i4m")
    extra_bms = dict(bms_reader, name="lfm3_tp1_full_gated_i8_i4m_live",
                     params={**bms_reader["params"], "live_rows": True})
    assert not wip_aot_scopes.lfm3_manifest_ok(manifest(exact + twins + [extra_bms]))
    assert not wip_aot_scopes.lfm3_manifest_ok(manifest(exact[1:] + twins))


def test_lfm3_head_capacity_is_local_to_the_family(tmp_path, monkeypatch):
    """Configure the native export recipe without loading CUDA."""
    import subprocess

    monkeypatch.syspath_prepend(str(AOT))
    from lfm3_programs import manifest_capacities

    module = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(lfm3_qualification NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_ENABLE_LFM3_AOT ON)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_DSV4_GEOMETRY flash)
set(CUTEAFD_DSV4_DECODE_ROWS 64)
set(CUTEAFD_DSV4_PREFILL_ROWS 4096)
set(CUTEAFD_DSV4_MAX_CONTEXT 1048576)
set(CUTEAFD_LIVE_ROW_FAMILIES lfm3)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{module}")
if(NOT CUTEAFD_DSV4_DECODE_ROWS EQUAL 64)
  message(FATAL_ERROR "changed the shared mHC decode recipe")
endif()
""")
    build = tmp_path / "build"
    for kind in ("development", "release"):
        for mixed in ("ON", "OFF"):
            result = subprocess.run([
                "cmake", "-S", str(tmp_path), "-B", str(build),
                f"-DCUTEAFD_BUILD_KIND={kind}", f"-DCUTEAFD_ENABLE_DSV4_AOT={mixed}",
            ], capture_output=True, text=True, timeout=60)
            assert result.returncode == 0, result.stdout + result.stderr
            args = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
            decode = int(args[args.index("--decode-rows") + 1])
            prefill = int(args[args.index("--prefill-rows") + 1])
            assert (decode, prefill) == (64, 4096)
            assert args[args.index("--live-rows") + 1] == "lfm3"
            assert manifest_capacities(decode, prefill) == {"decode_rows": 128, "prefill_rows": 4096}
    for decode, prefill in ((64, 64), (32, 4096), (128, 4096)):
        assert manifest_capacities(decode, prefill) == {"decode_rows": decode, "prefill_rows": prefill}


def test_lfm3_drafter_matrices_are_those_of_its_checkpoint(lfm3):
    # The loader's own list is compared with this one in cuteafd-loader-lfm3 (draft.rs).
    lfm3_programs, _ = lfm3
    assert lfm3_programs.draft_bf16_shapes() == (
        (10240, 2048), (2048, 3072), (2048, 1024), (2048, 2048), (2048, 12288), (6144, 2048), (2048, 512), (2048, 256))


def test_every_lfm3_export_has_the_drafters_bf16_matrices(lfm3, monkeypatch):
    """What a start with SPECULATOR_FP8=off binds, in an export of LFM3 alone."""
    lfm3_programs, _ = lfm3
    torch = ModuleType("torch")
    torch.bfloat16, torch.float32, torch.uint32, torch.uint8 = "bf16", "f32", "u32", "u8"
    monkeypatch.setitem(sys.modules, "torch", torch)
    package = sys.modules["b12x.integration.cuteafd"]
    for name in ("FLASH", "GLM53", "GLM53_FLASH", "MIMO_V2_FLASH", "MIMO_V26_FLASH", "MIMO_V26_PRO", "PRO", "QWEN35_9B",
                 "QWEN38_27B", "QWEN38_FLASH_NEXT"):
        monkeypatch.setattr(package, name, SimpleNamespace(name=name.lower()), raising=False)
    spec = importlib.util.spec_from_file_location("export_b12x_dsv4_aot_lfm3", AOT / "export_b12x_dsv4_aot.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)
    wanted = {f"k{k}_n{n}" for k, n in lfm3_programs.draft_bf16_shapes()}
    args = exporter.parse_args(["--output-dir", "/nonexistent", "--geometry", "lfm3", "--decode-rows", "64",
                                "--prefill-rows", "4096"])
    _, work = exporter.build_worklist(args, SimpleNamespace(major=12, minor=0, multi_processor_count=188))
    rows = [(suffix, params["max_rows"]) for family, suffix, _, params, _ in work if family == "draft_bf16"]
    # The drafter reads 2,048 context rows at a time.
    assert sorted(rows) == sorted((suffix, 4096) for suffix in wanted)
    # Beside a family that brings the shared list, the same line adds only what that list lacks.
    shared = {suffix for _, suffix, *_ in exporter.shared_draft_bf16_work()}
    assert wanted - shared == {"k10240_n2048", "k2048_n1024", "k2048_n3072"}
