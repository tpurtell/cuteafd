"""Step-5 zero-waste ``*_live`` section twins (python/tools/aot/live_programs/step5.py, #319),
listed from the real exporter code with stub SparkInfer compilers: no SparkInfer, torch or GPU."""
from __future__ import annotations

import re
import sys
import types

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

from test_glmf_wide_decode_export import ROOT, _Compilers, exporter  # noqa: F401 (fixture)

AOT = ROOT / "python" / "tools" / "aot"
STEP5_RUST = ROOT / "rust" / "crates" / "cuteafd-family-step5" / "src" / "families" / "step5"
STEP5_MODULES = ("pointwise", "region_attention", "region_selection", "cache_transactions", "dsv4_ffn", "rope")


@pytest.fixture()
def step5(monkeypatch, exporter):  # noqa: F811
    """``live_programs.step5`` and the Step-5 exporter over stub compilers."""
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    package = sys.modules["b12x.integration.cuteafd"]
    for name in STEP5_MODULES:
        module = _Compilers(f"b12x.integration.cuteafd.{name}")
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32 = "bfloat16", "float32"
    monkeypatch.setitem(sys.modules, "torch", torch)
    for name in ("export_b12x_step5_aot", "live_programs.step5"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import live_programs.step5 as module
    return module


@pytest.mark.parametrize("heads", [32, 64])
def test_live_builders_add_only_live_rows_to_the_exact_calls(step5, heads):
    exporter = step5._exporter()
    for group in step5.GROUPS:
        exact = exporter.builders(heads, group, 131072, 513)
        live = exporter.builders(heads, group, 131072, 513, live=True)
        # Rope tables are load-time only (their compiler refuses live_rows).
        assert set(live) == {name for name in exact if not name.startswith("rope_")}
        for name, build in live.items():
            module, function, args, kwargs = build()
            exact_call = exact[name]()
            assert "live_rows" not in exact_call[3], (group, name)
            assert (module, function, args) == exact_call[:3], (group, name)
            assert kwargs == {**exact_call[3], "live_rows": True}, (group, name)


@pytest.mark.parametrize("heads", [32, 64])
def test_section_twins_follow_the_exact_programs(step5, heads):
    exporter = step5._exporter()
    exact = {name: params for name, _, params, _ in exporter.programs(heads, 4096, 1 << 20)}
    twins = step5.step5_live_programs(heads, 4096, 1 << 20)
    names = [suffix for suffix, *_ in twins]
    assert len(names) == len(set(names)) and all(name.endswith("_live") for name in names)
    stems = {name.removesuffix("_live") for name in names}
    eager = {name for name in exact if name in step5.EAGER or name.startswith("rope_")}
    assert stems == set(exact) - eager
    assert eager >= {"pack_fp8_kv_plane", "sliding_commit", "region_commit", "final_norm", "mtp_eh"}
    for suffix, op, params, _build in twins:
        assert op == suffix and params == {**exact[suffix.removesuffix("_live")], "live_rows": True}
    # K3 integer readers get twins; their eager packers do not.
    k3 = {suffix for suffix, *_ in step5.step5_live_programs(heads, 4096, 1 << 20, p3c_k3_kv=True)} - set(names)
    assert k3 and all("attention_kv_" in name and name.endswith("_live") for name in k3)


def test_every_runtime_section_program_has_an_exported_twin(step5):
    """Names the Rust section owners load (`LiveProgram::load`) resolve to exported twins."""
    exported = {f"step5_{suffix}" for suffix, *_ in step5.step5_live_programs(64, 4096, 1 << 20)}
    loaded = set()
    for source in ("swa.rs", "csa.rs", "ffn.rs", "routed.rs"):
        text = (STEP5_RUST / source).read_text()
        loaded |= set(re.findall(r'\(\s*"(step5_[a-z0-9_]+)",', text))
        assert "LiveProgram::load(" in text, source
    loaded -= {"step5_final_norm"}  # the head owner, never a section
    assert loaded, "no section program names found"
    missing = {f"{name}_live" for name in loaded} - exported
    assert not missing, sorted(missing)
    for stem in ("post_silu_w13824_c7", "post_silu_split_w1536_c10", "swa_attention_fp8", "csa_attention_fp8",
                 "attn_out_partial", "expert_input_quant"):
        assert f"step5_{stem}_live" in exported, stem


def test_shared_twins_are_selected_by_step5_target_shapes(step5, exporter, monkeypatch):  # noqa: F811
    from functools import partial
    work = [("native_attention", *item) for item in exporter.native_attention_programs()]
    work += [("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096},
              partial(exporter.compile_draft_bf16_projection, k, n)) for k, n in sorted(exporter.draft_bf16_shapes())]
    for name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, f"b12x.integration.cuteafd.{name}", _Compilers(f"b12x.integration.cuteafd.{name}"))
    monkeypatch.delitem(sys.modules, "export_b12x_dense_trellis_k6_aot", raising=False)
    import export_b12x_dense_trellis_k6_aot as trellis
    work += [("dense_trellis_k6", *item) for item in trellis.programs(families=("glmf", "step5"), input_dtype="bf16")]
    selected = [entry for entry in work if step5.is_section_projection(entry)]
    fp8 = {suffix for family, suffix, *_ in selected if family == "native_attention"}
    assert {"n4096_k12288_m64", "n4096_k12288_m4096", "n13824_k4096_m64", "n4096_k6144_m64_f32"} & fp8
    assert all(re.fullmatch(r"n\d+_k\d+_m(64|4096)(_f32)?(_a8|_static)?", s) for s in fp8)
    trellis_cores = [(params["input_features"], params["output_features"], params["sharded_side"])
                     for _, _, op, params, _ in selected if op == "trellis_linear"]
    assert trellis_cores and set(trellis_cores) <= step5.TRELLIS_GEOMETRIES
    assert all(params["bits"] == 6 for _, _, op, params, _ in selected if op == "trellis_linear")
    # A GLM Flash-only geometry is never selected.
    glmf_only = [entry for entry in work if entry[2] == "trellis_linear"
                 and (entry[3]["input_features"], entry[3]["output_features"], entry[3]["sharded_side"])
                 not in step5.TRELLIS_GEOMETRIES]
    assert glmf_only and not any(step5.is_section_projection(entry) for entry in glmf_only)

    ctx = types.SimpleNamespace(geometries=("step5", "dense_trellis_k6"), prefill_rows=4096, max_context=1 << 20,
                                dense_families=("glmf", "step5"),
                                geometry_context=lambda name, context: context, args=types.SimpleNamespace())
    before = {(family, suffix) for family, suffix, *_ in work}
    step5.append_live_work(work, ctx)
    added = [(family, suffix) for family, suffix, *_ in work if (family, suffix) not in before]
    assert ("step5", "hidden_norm_live") in added and not any(family == "step52" for family, _ in added)
    shared = [f"{family}_{suffix}" for family, suffix in added if family != "step5"]
    assert any(name.startswith("native_attention_n4096_k12288") for name in shared)
    assert any(name.startswith("trellis_") or "trellis" in name for name in shared)
    assert all(name.endswith("_live") for name in shared)


@pytest.mark.parametrize("fitq", [False, True])
@pytest.mark.parametrize("families", [("step5",), ("glmf", "step5"), ("step5", "glmf", "kimik3")])
def test_fused_k8_live_twins_match_the_target_fused_row_policies(step5, monkeypatch, families, fitq):
    """MC K8 compact cores decode through ``{fused_program}_live`` in the bucketed arm (#319)."""
    for name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, f"b12x.integration.cuteafd.{name}", _Compilers(f"b12x.integration.cuteafd.{name}"))
    pinned = types.SimpleNamespace(REVISION="test")
    caps = capability_stub(supports_dense_fitq=fitq, supports_dense_fitq_q4k6=fitq, supports_fused_fitq=fitq)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
    monkeypatch.delitem(sys.modules, "export_b12x_dense_trellis_k6_aot", raising=False)
    import export_b12x_dense_trellis_k6_aot as dense_aot
    expected = {}
    for policy in dense_aot.row_policies(families):
        geometry = (policy["input_features"], policy["output_features"], policy["sharded_side"])
        if policy.get("bits") == 8 and policy.get("fused_program") and geometry in step5.TRELLIS_GEOMETRIES:
            expected[f"{policy['fused_program']}_live"] = (*geometry, policy["codebook"])
    live = step5.step5_fused_k8_live_programs(families)
    actual = {stem: (p["input_features"], p["output_features"], p["sharded_side"], p["codebook"])
              for stem, _, p, _ in live}
    assert len(actual) == len(live) and actual == expected
    exact = {stem: params for stem, op, params, _ in dense_aot.programs(families=families, input_dtype="bf16")
             if op == "trellis_linear_fused"}
    for stem, op, params, build in live:
        assert op == "trellis_linear_fused" and build.keywords == params
        assert params == {**exact[stem.removesuffix("_live")], "live_rows": True}, stem
    if families[0] == "step5":
        # The runtime names the on arm refused without (min card, mcg codebook).
        for name in ("q", "kv", "o", "shared_gate_up", "shared_down", "dense_gate_up", "dense_down"):
            assert f"trellis_step5_{name}_mcg_k8_fused_live" in actual
        assert "trellis_step5_o_tp2_mcg_k8_fused_live" in actual
    assert not any("lm_head" in stem or "mtp" in stem for stem in actual)

    # append_live_work emits each twin once, also beside GLM Flash's fused twins.
    ctx = types.SimpleNamespace(geometries=("step5", "dense_trellis_k6"), prefill_rows=4096, max_context=1 << 20,
                                dense_families=families,
                                geometry_context=lambda name, context: context, args=types.SimpleNamespace())
    work = [("dense_trellis_k6", *item) for item in dense_aot.programs(families=families, input_dtype="bf16")]
    if "glmf" in families:
        work += [("dense_trellis_k6", *item) for item in dense_aot.glmf_fused_k8_live_programs(families=families)]
    step5.append_live_work(work, ctx)
    names = [(family, suffix) for family, suffix, *_ in work]
    assert len(names) == len(set(names))
    assert {("dense_trellis_k6", stem) for stem in expected} <= set(names)


def test_step5_namespace_appends_nothing_without_its_geometry(step5):
    import json
    import live_programs
    assert "step5" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("") == ()
    assert live_programs.parse_live_rows_namespaces("step5") == ("step5",)
    work = []
    ctx = types.SimpleNamespace(geometries=("glmf",), prefill_rows=4096, max_context=1 << 20,
                                geometry_context=lambda name, context: context, args=types.SimpleNamespace())
    step5.append_live_work(work, ctx)
    assert work == [], "no Step-5 geometry, no twins"
    # The installed placement jobs never pass --live-rows, and the module is a hashed compiled input.
    jobs = (ROOT / "scripts/build/placement-jobs.json").read_text()
    assert "--live-rows" not in jobs
    sources = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert sources.count("python/tools/aot/live_programs/step5.py") == sources.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
