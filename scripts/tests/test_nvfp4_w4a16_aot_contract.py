"""CPU-only contract tests for ModelOpt W4A16_NVFP4 dense linear AOT export (#1098)."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

from capability_stub import capability_stub

ROOT = Path(__file__).resolve().parents[2]
AOT_DIR = ROOT / "python/tools/aot"
LIB_DIR = ROOT / "python/tools/lib"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_supports_nvfp4_w4a16_linear_probe(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "path", [str(LIB_DIR), *sys.path])
    sys.modules.pop("_sparkinfer_capabilities", None)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(REVISION="test"))
    caps = _load("_caps_nvfp4_under_test", LIB_DIR / "_sparkinfer_capabilities.py")

    # Minimal _pinned_sparkinfer stub without SOURCE gracefully returns False.
    assert caps.supports_nvfp4_w4a16_linear() is False

    # Empty source tree -> False.
    assert caps.supports_nvfp4_w4a16_linear(tmp_path) is False

    # File present without compile_nvfp4_w4a16_linear_aot -> False.
    target = tmp_path / "b12x/integration/cuteafd/nvfp4_w4a16_linear.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# incomplete\n", encoding="utf-8")
    assert caps.supports_nvfp4_w4a16_linear(tmp_path) is False

    # File with compile_nvfp4_w4a16_linear_aot -> True.
    target.write_text("def compile_nvfp4_w4a16_linear_aot(**kw):\n    return None\n", encoding="utf-8")
    assert caps.supports_nvfp4_w4a16_linear(tmp_path) is True


def _load_dsv4_exporter(monkeypatch, *, supports_nvfp4: bool):
    monkeypatch.setattr(sys, "path", [str(AOT_DIR), str(LIB_DIR), *sys.path])
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="test", LOCK_DATA={"source_tree_sha256": "0" * 64}))
    monkeypatch.setitem(
        sys.modules,
        "_sparkinfer_capabilities",
        capability_stub(supports_nvfp4_w4a16_linear=supports_nvfp4),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(uint8="uint8", bfloat16="bfloat16", float16="float16", float32="float32", int32="int32"),
    )
    calls: list[dict] = []

    def fake_compile(**kw):
        calls.append(dict(kw))
        return ("nvfp4_w4a16_linear", kw)

    b12x = types.ModuleType("b12x")
    integration = types.ModuleType("b12x.integration")
    cuteafd = types.ModuleType("b12x.integration.cuteafd")
    for geom_name in (
        "FLASH",
        "GLM53",
        "GLM53_FLASH",
        "MIMO_V2_FLASH",
        "MIMO_V26_FLASH",
        "MIMO_V26_PRO",
        "PRO",
        "QWEN35_9B",
        "QWEN38_27B",
        "QWEN38_FLASH_NEXT",
    ):
        setattr(cuteafd, geom_name, SimpleNamespace(name=geom_name))
    nvfp4_mod = types.ModuleType("b12x.integration.cuteafd.nvfp4_w4a16_linear")
    nvfp4_mod.compile_nvfp4_w4a16_linear_aot = fake_compile
    for name, mod in (
        ("b12x", b12x),
        ("b12x.integration", integration),
        ("b12x.integration.cuteafd", cuteafd),
        ("b12x.integration.cuteafd.nvfp4_w4a16_linear", nvfp4_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    mod = _load("export_b12x_dsv4_aot_nvfp4_test", AOT_DIR / "export_b12x_dsv4_aot.py")
    return mod, calls


def test_nvfp4_w4a16_standalone_worklist_and_capability_gating(monkeypatch, tmp_path: Path) -> None:
    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)

    # Disabled on older SparkInfer pin -> empty worklist cleanly.
    mod_off, _ = _load_dsv4_exporter(monkeypatch, supports_nvfp4=False)
    args_off = mod_off.parse_args(["--output-dir", str(tmp_path), "--geometry", "nvfp4_w4a16"])
    _, work_off = mod_off.build_worklist(args_off, props)
    assert work_off == []

    # Enabled on capable pin -> exports exact + live twin with verified factory args.
    mod_on, calls = _load_dsv4_exporter(monkeypatch, supports_nvfp4=True)
    assert "nvfp4_w4a16" in mod_on.VALID_GEOMETRIES
    args_on = mod_on.parse_args(["--output-dir", str(tmp_path), "--geometry", "nvfp4_w4a16"])
    _, work_on = mod_on.build_worklist(args_on, props)
    stems = [mod_on.program_stem(f, s, op) for f, s, op, *_ in work_on]
    assert stems == ["nvfp4_w4a16_linear_bf16", "nvfp4_w4a16_linear_bf16_live"]
    for _family, _suffix, op, params, thunk in work_on:
        assert op == "nvfp4_w4a16_linear"
        assert params["max_rows"] == 4096
        assert params["output"] == "bf16"
        assert params["global_scale_kind"] == "multiplier"
        thunk()
    assert calls == [
        {"output": "bf16", "global_scale_kind": "multiplier", "live_rows": False},
        {"output": "bf16", "global_scale_kind": "multiplier", "live_rows": True},
    ]

    # SM121 build skips SM120 coordinator nvfp4_w4a16 exports cleanly.
    _, work_sm121 = mod_on.build_worklist(args_on, SimpleNamespace(major=12, minor=1, multi_processor_count=48))
    assert work_sm121 == []


def test_nvfp4_w4a16_combined_with_ergo_attention_preserves_every_ergo_index(monkeypatch, tmp_path: Path) -> None:
    """Regression (#4091 Finding #2): selecting nvfp4_w4a16 + ergo_attention on SM120
    must append nvfp4_w4a16 strictly after the Ergo tail so zero Ergo indices shift."""
    mod, _ = _load_dsv4_exporter(monkeypatch, supports_nvfp4=True)
    # Stub Ergo producer modules just enough for CPU-only build_worklist enumeration.
    import export_b12x_ergo_aot as ergo

    monkeypatch.setattr(ergo, "_wire_quantizer", lambda: ("wire", {"hidden": 8192}))
    widths = (512, 640, 768, 1024, 2048, 4096)
    for submod, symbols in {
        "integration.cuteafd.ergo_attention": (
            "compile_ergo_qkv_post_aot",
            "compile_ergo_attention_aot",
            "compile_ergo_swa_commit_aot",
        ),
        "integration.cuteafd.ergo_residual": (
            "compile_ergo_norm_aot",
            "compile_ergo_residual_gate_aot",
        ),
        "integration.cuteafd.rope": ("compile_rope_tables_aot",),
    }.items():
        stub = types.ModuleType("b12x." + submod)
        stub.WIDTHS = widths
        stub.LOCAL_WIDTHS = (2048, 4096)
        for symbol in symbols:
            setattr(stub, symbol, lambda _symbol=symbol, **kw: (_symbol, kw))
        monkeypatch.setitem(sys.modules, stub.__name__, stub)

    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    args_ergo = mod.parse_args(["--output-dir", str(tmp_path), "--geometry", "ergo_attention"])
    _, work_ergo = mod.build_worklist(args_ergo, props)
    stems_ergo = [mod.program_stem(f, s, op) for f, s, op, *_ in work_ergo]
    assert "ergo_attention_gqa_h64_full_bf16" in stems_ergo
    assert "draft_bf16_k8192_n32768" in stems_ergo
    assert "draft_bf16_k16384_n8192" in stems_ergo

    args_combined = mod.parse_args(
        ["--output-dir", str(tmp_path), "--geometry", "ergo_attention,nvfp4_w4a16"]
    )
    _, work_combined = mod.build_worklist(args_combined, props)
    stems_combined = [mod.program_stem(f, s, op) for f, s, op, *_ in work_combined]

    assert stems_combined[: len(stems_ergo)] == stems_ergo
    assert stems_combined[len(stems_ergo) :] == [
        "nvfp4_w4a16_linear_bf16",
        "nvfp4_w4a16_linear_bf16_live",
    ]
    for stem in (
        "ergo_attention_gqa_h64_full_bf16",
        "draft_bf16_k8192_n32768",
        "draft_bf16_k16384_n8192",
    ):
        assert stems_combined.index(stem) == stems_ergo.index(stem)


def test_nvfp4_w4a16_placement_group_assignment_and_manifest_fixture() -> None:
    sys.path.insert(0, str(ROOT / "scripts/lib"))
    from placement_groups import catalog

    assert catalog.OWNERS["nvfp4_w4a16"] == "shared-core"
    assert catalog._job({"family": "nvfp4_w4a16", "name": "nvfp4_w4a16_linear_bf16", "op": "nvfp4_w4a16_linear"}, "all") == (
        "all/programs/shared-core/nvfp4_w4a16"
    )

    fixture_path = ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/nvfp4_w4a16_linear_sm120.json"
    manifest = json.loads(fixture_path.read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in manifest["programs"]}
    assert set(by_name) == {"nvfp4_w4a16_linear_bf16", "nvfp4_w4a16_linear_bf16_live"}
    base = by_name["nvfp4_w4a16_linear_bf16"]
    live = by_name["nvfp4_w4a16_linear_bf16_live"]
    assert [p["name"] for p in base["pointers"]] == ["x", "weight", "weight_scale", "weight_scale_2", "out"]
    assert [p["name"] for p in live["pointers"]] == ["x", "weight", "weight_scale", "weight_scale_2", "out", "live_rows_ptr"]
    assert [(s["name"], s["type"]) for s in base["scalars"]] == [
        ("rows", "int32"),
        ("k", "int32"),
        ("n", "int32"),
        ("out_stride", "int32"),
    ]
    assert base["scratch_bytes_at_capacity"] == {}
    assert live["scratch_bytes_at_capacity"] == {}
    assert base["geometry"]["exact_row_cap"] == 2**31 - 1
    assert live["geometry"]["live_rows"] is True


def test_nvfp4_w4a16_with_glimmer_exports_dflash2_bf16_conv_selector_and_assistant_shapes(
    monkeypatch, tmp_path: Path
) -> None:
    """When both `nvfp4_w4a16` and `glimmer` dense-trellis family are selected on SM120,
    the exporter appends `nvfp4_w4a16_linear_bf16[_live]` plus all 13 Muse-Glimmer
    DFlash-2 BF16 projections (conv/selector for NVFP4 + TP1/TP2 BF16 assistant shapes)."""
    mod, _ = _load_dsv4_exporter(monkeypatch, supports_nvfp4=True)
    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    args_glimmer = mod.parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--geometry",
            "nvfp4_w4a16",
            "--dense-trellis-families",
            "glimmer",
        ]
    )
    _, work = mod.build_worklist(args_glimmer, props)
    stems = [mod.program_stem(f, s, op) for f, s, op, *_ in work]
    assert stems[:2] == ["nvfp4_w4a16_linear_bf16", "nvfp4_w4a16_linear_bf16_live"]
    draft_stems = set(stems[2:])
    expected = {
        f"draft_bf16_k{k}_n{n}"
        for k, n in {
            (6656, 1664),
            (6656, 256),
            (33280, 6656),
            (6656, 6144),
            (6656, 2048),
            (4096, 6656),
            (6656, 39936),
            (19968, 6656),
            (6656, 3072),
            (6656, 1024),
            (2048, 6656),
            (6656, 19968),
            (9984, 6656),
        }
    }
    assert draft_stems == expected
    assert len(stems) == 2 + len(expected)

    # Union placement jobs include nvfp4_w4a16 so standard PROGRAMS.json carries the kernel.
    jobs = json.loads((ROOT / "scripts/build/placement-jobs.json").read_text(encoding="utf-8"))
    prog_args = jobs["all"][0][2]
    geoms = prog_args[prog_args.index("--geometry") + 1].split(",")
    assert "nvfp4_w4a16" in geoms
