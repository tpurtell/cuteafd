"""Muse-Glimmer Stage B SparkInfer AOT exporter & live-rows contract tests (#1085)."""
from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
LIB = ROOT / "python" / "tools" / "lib"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def glimmer_env(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(AOT), str(LIB), *sys.path])
    pinned = types.SimpleNamespace(
        REVISION="test-glimmer-stageb",
        LOCK_DATA={"revision": "test-glimmer-stageb", "source_tree_sha256": "0" * 64},
        SOURCE=ROOT / "third_party/sparkinfer",
    )
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)

    # Stub b12x.integration.cuteafd.muse_glimmer so compiler thunks record exact call kwargs.
    for mod_name in ("b12x", "b12x.integration", "b12x.integration.cuteafd"):
        pkg = types.ModuleType(mod_name)
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, mod_name, pkg)
    mg = types.ModuleType("b12x.integration.cuteafd.muse_glimmer")
    mg.MUSE_GLIMMER = types.SimpleNamespace(name="muse_glimmer", heads=32, kv_heads=2, head_dim=128)
    mg.MUSE_GLIMMER_TP2 = types.SimpleNamespace(name="muse_glimmer_tp2", heads=16, kv_heads=1, head_dim=128)
    for fn in (
        "compile_muse_glimmer_attn_gate_aot",
        "compile_muse_glimmer_qk_norm_rope_aot",
        "compile_muse_glimmer_attention_aot",
        "compile_muse_glimmer_swa_commit_aot",
        "compile_muse_glimmer_bms_seal_aot",
    ):
        setattr(mg, fn, lambda *args, _fn=fn, **kwargs: (_fn, args, kwargs))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.muse_glimmer", mg)
    setattr(sys.modules["b12x.integration.cuteafd"], "muse_glimmer", mg)

    for key in list(sys.modules):
        if key in ("export_b12x_muse_glimmer_aot", "live_programs", "live_programs.glimmer"):
            monkeypatch.delitem(sys.modules, key, raising=False)

    import export_b12x_muse_glimmer_aot as exporter
    import live_programs
    import live_programs.glimmer as live_glimmer

    return exporter, live_programs, live_glimmer, mg


def test_exact_program_catalog_covers_tp1_tp2_all_kv_formats_and_rings(glimmer_env):
    exporter, _, _, mg = glimmer_env
    for tp, expected_geom in ((1, mg.MUSE_GLIMMER), (2, mg.MUSE_GLIMMER_TP2)):
        items = exporter.programs(tp, prefill_rows=4096)
        assert len(items) == 62, f"tp={tp} expected 62 exact programs, got {len(items)}"
        stems = [suffix for suffix, *_ in items]
        assert len(stems) == len(set(stems)), "duplicate stems"
        by_stem = {suffix: (op, params, thunk) for suffix, op, params, thunk in items}

        # 1. attn_gate
        op, params, thunk = by_stem["attn_gate"]
        assert op == "attn_gate" and params == {"max_rows": 4096}
        fn, args, kwargs = thunk()
        assert fn == "compile_muse_glimmer_attn_gate_aot"
        assert args == (expected_geom,) and kwargs == {"live_rows": False}

        # 2. All 9 full KV formats: qk_norm_nope_full + prefill + per-row split-K decode (m128, s32, c1024)
        for kv in exporter.FULL_KV_FORMATS:
            tag = kv.replace(":", "_")
            op, params, thunk = by_stem[f"qk_norm_nope_full_kv_{tag}"]
            assert op == "qk_norm_nope_full" and params["kv_cache"] == kv
            fn, args, kwargs = thunk()
            assert (fn, args, kwargs) == (
                "compile_muse_glimmer_qk_norm_rope_aot",
                (expected_geom,),
                {"kind": "full", "kv_cache": kv, "live_rows": False},
            )

            op, params, thunk = by_stem[f"attention_full_prefill_kv_{tag}"]
            assert op == "attention_full_prefill" and params["max_splits"] == 1 and params["max_rows"] == 4096
            fn, args, kwargs = thunk()
            assert fn == "compile_muse_glimmer_attention_aot"
            assert kwargs["kind"] == "full" and kwargs["route"] == "prefill" and kwargs["kv_cache"] == kv
            assert kwargs["max_splits"] == 1 and kwargs["live_rows"] is False

            op, params, thunk = by_stem[f"attention_full_decode_kv_{tag}"]
            assert (
                op == "attention_full_decode"
                and params["max_rows"] == 512
                and params["max_splits"] == 32
                and params["split_chunk"] == 1024
            )
            fn, args, kwargs = thunk()
            assert fn == "compile_muse_glimmer_attention_aot"
            assert kwargs["kind"] == "full" and kwargs["route"] == "decode" and kwargs["kv_cache"] == kv
            assert kwargs["max_rows"] == 512 and kwargs["max_splits"] == 32 and kwargs["split_chunk"] == 1024
            assert kwargs["live_rows"] is False

        # 3. All 3 SWA KV formats x ring_rows (2112 for D64, 2176 for D128, 2560 for D512)
        for kv in exporter.SWA_KV_FORMATS:
            tag = kv.replace(":", "_")
            op, params, thunk = by_stem[f"qk_norm_rope_swa_kv_{tag}"]
            assert op == "qk_norm_rope_swa" and params["kv_cache"] == kv
            fn, args, kwargs = thunk()
            assert fn == "compile_muse_glimmer_qk_norm_rope_aot" and kwargs["kind"] == "swa"

            for ring_rows, dec_cap, rs in ((2112, 64, ""), (2176, 128, "_r2176"), (2560, 512, "_r2560")):
                op, params, thunk = by_stem[f"attention_swa_prefill_kv_{tag}{rs}"]
                assert op == "attention_swa_prefill" and params["ring_rows"] == ring_rows and params["max_splits"] == 1
                fn, args, kwargs = thunk()
                assert kwargs["kind"] == "swa" and kwargs["route"] == "prefill" and kwargs["ring_rows"] == ring_rows

                op, params, thunk = by_stem[f"attention_swa_decode_kv_{tag}{rs}"]
                assert (
                    op == "attention_swa_decode"
                    and params["ring_rows"] == ring_rows
                    and params["max_rows"] == dec_cap
                    and params["max_splits"] == 2
                    and params["split_chunk"] == 1024
                )
                fn, args, kwargs = thunk()
                assert kwargs["kind"] == "swa" and kwargs["route"] == "decode" and kwargs["ring_rows"] == ring_rows
                assert kwargs["max_rows"] == dec_cap and kwargs["max_splits"] == 2

                op, params, thunk = by_stem[f"swa_commit_kv_{tag}{rs}"]
                assert op == "swa_commit" and params["ring_rows"] == ring_rows
                fn, args, kwargs = thunk()
                assert fn == "compile_muse_glimmer_swa_commit_aot" and kwargs["ring_rows"] == ring_rows

        # 4. BMS sealers (reused by rotated formats)
        expected_prefix = "glimmer" if tp == 1 else "glimmer2"
        for kv in ("i4m", "i8:i4m"):
            tag = kv.replace(":", "_")
            for stem, from_rows in ((f"bms_seal_kv_{tag}", False), (f"bms_seal_from_kv_{tag}", True)):
                fn, args, kwargs = by_stem[stem][2]()
                assert fn == "compile_muse_glimmer_bms_seal_aot"
                assert args == (expected_geom,)
                assert kwargs == {
                    "kv_format": kv,
                    "from_launch_rows": from_rows,
                    "prefix": expected_prefix,
                }


def test_live_twins_cover_all_decode_ops_and_stay_opt_in(glimmer_env):
    exporter, live_programs, live_glimmer, _ = glimmer_env
    assert "glimmer" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glimmer") == ("glimmer",)

    work = []
    for tp, fam in ((1, "glimmer"), (2, "glimmer2")):
        work.extend((fam, *item) for item in exporter.programs(tp))
    assert len(work) == 124

    twins = live_glimmer.glimmer_live_twins(work)
    assert len(twins) == 80  # 40 per TP rank
    twin_names = [f"{fam}_{suf}" for fam, suf, *_ in twins]
    assert len(twin_names) == len(set(twin_names))
    assert all(name.endswith("_live") for name in twin_names)
    assert not any("prefill" in name or "bms_seal" in name for name in twin_names)
    # BMS & rotated BMS writers and decode readers DO get live twins (qualified on SM120).
    for fam in ("glimmer", "glimmer2"):
        for tag in ("bf16", "fp8", "i8", "i8_i4", "i4", "i8_i4m", "i4m", "i8_i4mr", "i4mr"):
            assert f"{fam}_qk_norm_nope_full_kv_{tag}_live" in twin_names
            assert f"{fam}_attention_full_decode_kv_{tag}_live" in twin_names
        for tag in ("bf16", "fp8", "i8"):
            assert f"{fam}_qk_norm_rope_swa_kv_{tag}_live" in twin_names
            for rs in ("", "_r2176", "_r2560"):
                assert f"{fam}_attention_swa_decode_kv_{tag}{rs}_live" in twin_names
                assert f"{fam}_swa_commit_kv_{tag}{rs}_live" in twin_names
        assert f"{fam}_attn_gate_live" in twin_names

    for fam, suf, op, params, thunk in twins:
        assert params["live_rows"] is True
        _, _, kwargs = thunk()
        assert kwargs["live_rows"] is True

    # Idempotent and SM120-only.
    ctx_sm121 = types.SimpleNamespace(geometries=("glimmer", "glimmer2"), props=types.SimpleNamespace(major=12, minor=1))
    before = list(work)
    live_glimmer.append_live_work(work, ctx_sm121)
    assert work == before

    ctx_sm120 = types.SimpleNamespace(geometries=("glimmer", "glimmer2"), props=types.SimpleNamespace(major=12, minor=0))
    live_glimmer.append_live_work(work, ctx_sm120)
    assert len(work) == 124 + 80
    live_glimmer.append_live_work(work, ctx_sm120)
    assert len(work) == 124 + 80

    # Qualified (#1085): default CMake & WIP live-row family lists include glimmer.
    cmake_defaults = (
        (ROOT / "native/CMakeLists.txt")
        .read_text()
        .split('set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1]
        .split('"', 1)[0]
        .split(";")
    )
    assert "glimmer" in cmake_defaults
    wip_text = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    wip_defaults = re.search(r"CUTEAFD_WIP_LIVE_ROW_FAMILIES-([a-z0-9_,]+)\}", wip_text)
    assert wip_defaults and "glimmer" in wip_defaults.group(1).split(",")
    assert "glimmer) [[ \"${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF}\" == ON ]]" in wip_text


def test_glimmer_live_work_and_prequant_a8_decode_export_on_sm120(monkeypatch, glimmer_env):
    """When `dense_trellis_k6` + `glimmer` dense family are selected on SM120:
    1. `live_programs/glimmer.py` appends the 33 exact A16 Glimmer FITQ2 `_live` twins
       (20 A16 + 5 fitq2 inputs + 8 outputs) without touching other families.
    2. Opt-in `add_fitq_a8_decode(..., a8_families=("glimmer",))` appends the 10 input steps +
       20 prequant cores (Wave 117 #1111 ABI) with `a8_decode_input` + `a8_decode_program` in
       `row_policies`.
    3. `bind_fitq_abi` tags every FITQ `trellis_linear*` entry (exact, A8 prefill, live, A8 decode)
       with `fitq_abi=1`."""
    exporter, _, live_glimmer, _ = glimmer_env
    from capability_stub import capability_stub

    caps = capability_stub(
        supports_dense_fitq=True,
        supports_dense_fitq_q4k6=True,
        supports_fused_fitq=True,
        supports_fitq_a8=True,
        supports_fitq_a8_decode=True,
    )
    caps.require_fitq_a8_decode = lambda source=None: None
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.ModuleType("_pinned_sparkinfer"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
    tl = types.ModuleType("b12x.integration.cuteafd.trellis_linear")
    tl.compile_trellis_linear_aot = lambda **params: ("trellis_linear", params)
    tl.compile_trellis_linear_fused_aot = lambda **params: ("trellis_linear_fused", params)
    tl.compile_trellis_linear_h128_a8_aot = lambda **params: ("trellis_linear_a8", params)
    tl.compile_trellis_input_a8_decode_aot = lambda **params: ("trellis_input_a8_decode", params)
    tl.compile_trellis_linear_a8_decode_prequant_aot = lambda **params: ("trellis_linear_a8_decode_prequant", params)
    tl.compile_trellis_linear_a8_decode_stacked_aot = lambda **params: ("trellis_linear_a8_decode_stacked", params)
    monkeypatch.setitem(sys.modules, tl.__name__, tl)
    tt = types.ModuleType("b12x.integration.cuteafd.trellis_transform")
    tt.compile_trellis_input_aot = lambda **params: ("trellis_input", params)
    tt.compile_trellis_output_aot = lambda **params: ("trellis_output", params)
    tt.compile_trellis_output_stacked_aot = lambda **params: ("trellis_output_stacked", params)
    monkeypatch.setitem(sys.modules, tt.__name__, tt)
    q4s = types.ModuleType("b12x.integration.cuteafd.qwen4moe_split")
    q4s.compile_qwen4moe_shared_act_joined_aot = lambda **params: ("qwen4moe_shared_act_joined", params)
    monkeypatch.setitem(sys.modules, q4s.__name__, q4s)

    import export_b12x_dense_trellis_k6_aot as dense_mod

    monkeypatch.setitem(dense_mod.row_policies.__globals__, "_sparkinfer_capabilities_module", lambda: caps)
    monkeypatch.setitem(dense_mod.add_fitq_a8_decode.__globals__, "_sparkinfer_capabilities_module", lambda: caps)
    work = [("dense_trellis_k6", *item) for item in dense_mod.programs(families=("glimmer",), input_dtype="bf16")]
    assert len(work) == 53  # 20 A16 + 20 A8 prefill + 5 inputs + 8 outputs

    # Explicit narrowing to qwen4moe alone leaves glimmer-only untouched, while default
    # add_fitq_a8_decode (a8_families=None) exports glimmer's 40 exact dense INT8 programs (#1221).
    narrow_manifest = {"row_policies": dense_mod.row_policies(("glimmer",))}
    before_narrow = list(work)
    dense_mod.add_fitq_a8_decode(work, narrow_manifest, ("glimmer",), a8_families=("qwen4moe",))
    assert work == before_narrow
    assert not any("a8_decode_program" in p for p in narrow_manifest["row_policies"])

    default_work = list(work)
    default_manifest = {"row_policies": dense_mod.row_policies(("glimmer",))}
    dense_mod.add_fitq_a8_decode(default_work, default_manifest, ("glimmer",))
    assert len(default_work) == 53 + 40
    assert all("a8_decode_program" in p for p in default_manifest["row_policies"])

    # Live twins run before opt-in add_fitq_a8_decode, matching export_b12x_dsv4_aot.py,
    # and export_b12x_dsv4_aot gates live_families to active engine consumers
    # (holding back unused Qwen4 MoE twins from default SM120 builds until #881).
    dsv4_src = (ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text(encoding="utf-8")
    assert dsv4_src.count("add_fitq_a8_decode(") == 1
    assert dsv4_src.index("live_programs.append_live_programs(") < dsv4_src.index("add_fitq_a8_decode(")
    assert dsv4_src.index("add_fitq_a8_decode(") < dsv4_src.index("bind_fitq_abi(")
    assert "FITQ_A8_DECODE_LIVE_CONSUMERS" in dsv4_src
    assert dense_mod.FITQ_A8_DECODE_LIVE_CONSUMERS == ("glimmer", "glm54", "ling33")

    ctx = types.SimpleNamespace(
        geometries=("dense_trellis_k6",),
        dense_families=("glimmer",),
        props=types.SimpleNamespace(major=12, minor=0),
    )
    live_glimmer.append_live_work(work, ctx)
    added_live = work[53:]
    assert len(added_live) == 33  # 20 A16_live + 5 input_live + 8 output_live
    assert {suf for _, suf, *_ in added_live if "plain8" in suf} == {
        f"trellis_{name}_fitq_plain8_k8_live" for name, *_ in dense_mod.GLIMMER_SHAPES
    }
    added_names = [f"{fam}_{suf}" for fam, suf, *_ in added_live]
    assert len(added_names) == len(set(added_names))
    assert all(name.endswith("_live") for name in added_names)
    assert all(len(name.encode("utf-8")) < 128 for name in added_names)

    # Idempotent live append.
    live_glimmer.append_live_work(work, ctx)
    assert len(work) == 86

    # Opt-in --fitq-a8-decode-families glimmer on a pre-#1147 pin (supports_fitq_a8_decode_live=False)
    # appends 40 exact programs and zero *_a8_decode_live twins.
    old_work = list(work)
    old_manifest = {"row_policies": dense_mod.row_policies(("glimmer",))}
    dense_mod.add_fitq_a8_decode(
        old_work, old_manifest, ("glimmer",), a8_families=("glimmer",), live_families=("glimmer",),
    )
    assert len(old_work) == 86 + 40
    assert not any(suf.endswith("_a8_decode_live") for _, suf, *_ in old_work)

    # Opt-in --fitq-a8-decode-families glimmer on a #1147 pin (supports_fitq_a8_decode_live=True)
    # appends 40 exact programs and their live twins.
    caps.supports_fitq_a8_decode_live = lambda source=None: True
    fam_manifest = {"row_policies": dense_mod.row_policies(("glimmer",))}
    dense_mod.add_fitq_a8_decode(
        work, fam_manifest, ("glimmer",), a8_families=("glimmer",), live_families=("glimmer",),
    )
    added_a8d = work[86:]
    assert len(added_a8d) == 80  # 40 exact + 40 _live
    a8d_inputs = [entry for entry in added_a8d if entry[2] == "trellis_input_fitq_a8_decode" and not entry[1].endswith("_live")]
    a8d_cores = [entry for entry in added_a8d if entry[2] == "trellis_linear_fitq_a8_decode_prequant" and not entry[1].endswith("_live")]
    a8d_inputs_live = [entry for entry in added_a8d if entry[2] == "trellis_input_fitq_a8_decode" and entry[1].endswith("_live")]
    a8d_cores_live = [entry for entry in added_a8d if entry[2] == "trellis_linear_fitq_a8_decode_prequant" and entry[1].endswith("_live")]
    assert len(a8d_inputs) == 14 and len(a8d_inputs_live) == 14  # K in {2048, 4096, 6656, 9984, 19968}
    assert len(a8d_cores) == 20 and len(a8d_cores_live) == 20
    stacks = fam_manifest["a8_decode_stacks"]
    assert len(stacks) == 4
    assert {tuple(s["output_widths"]) for s in stacks} == {(4096, 256, 256, 4096), (2048, 128, 128, 2048)}
    by_name = {name: (params, thunk) for _, name, _, params, thunk in added_a8d}
    for stack in stacks:
        assert stack["planar"] and stack["input_owner"] == sum(stack["output_widths"])
        for suffix in ("", "_live"):
            params, thunk = by_name[stack["output_program"] + suffix]
            assert params["planar"] and thunk()[1]["planar"]
            assert by_name[stack["core_program"] + suffix][0]["counter_owner"]
    assert all(
        p.get("a8_decode_program", "").endswith("_a8_decode")
        and p.get("a8_decode_input", "").startswith("trellis_input_k")
        for p in fam_manifest["row_policies"]
    )
    # K=6656 owner is N=19968 (glimmer_mlp_gu); only that core per code (exact and live) is counter_owner=True.
    k6656_cores = {suf: params["counter_owner"] for _, suf, _, params, _ in a8d_cores if params["input_features"] == 6656}
    assert k6656_cores["trellis_glimmer_mlp_gu_fitq_q4k6_a8_decode"] is True
    assert k6656_cores["trellis_glimmer_mlp_gu_fitq_plain8_k8_a8_decode"] is True
    assert sum(k6656_cores.values()) == 2
    k6656_live = {suf: params["counter_owner"] for _, suf, _, params, _ in a8d_cores_live if params["input_features"] == 6656}
    assert k6656_live["trellis_glimmer_mlp_gu_fitq_q4k6_a8_decode_live"] is True
    assert k6656_live["trellis_glimmer_mlp_gu_fitq_plain8_k8_a8_decode_live"] is True
    assert sum(k6656_live.values()) == 2
    for fam, suf, _op, params, thunk in a8d_inputs_live + a8d_cores_live:
        assert params["live_rows"] is True
        assert len(f"{fam}_{suf}".encode("utf-8")) < 128
        assert thunk()[1]["live_rows"] is True

    # bind_fitq_abi tags all 108 FITQ linears (20 A16 + 20 A8 prefill + 20 A16_live + 24 A8 decode + 24 A8 decode_live) with fitq_abi=1.
    dense_mod.bind_fitq_abi(work, fam_manifest)
    fitq_linears = [entry for entry in work if entry[2].startswith("trellis_linear")]
    assert len(fitq_linears) == 108
    assert all(entry[3]["fitq_abi"] == 1 for entry in fitq_linears)
    assert fam_manifest["fitq_abi"] == 1


def test_python_and_rust_stageb_constants_are_in_lockstep(glimmer_env):
    exporter, _, _, _ = glimmer_env
    workspace_rs = (
        ROOT / "rust/crates/cuteafd-loader-muse-glimmer/src/families/muse_glimmer/workspace.rs"
    ).read_text()
    for rust_const, expected in (
        ("DECODE_MAX_SPLITS", exporter.DECODE_MAX_SPLITS),
        ("DECODE_SPLIT_CHUNK", exporter.DECODE_SPLIT_CHUNK),
        ("SWA_DECODE_MAX_SPLITS", exporter.SWA_DECODE_MAX_SPLITS),
        ("DEFAULT_DECODE_MAX_ROWS", exporter.DEFAULT_DECODE_MAX_ROWS),
        ("HEAD_DIM", exporter.HEAD_DIM),
    ):
        assert f"pub const {rust_const}: usize = {expected};" in workspace_rs
