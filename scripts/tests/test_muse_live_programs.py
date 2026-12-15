"""Muse Spark zero-waste ``*_live`` section twins (python/tools/aot/live_programs/muse.py, #649),
listed from the real exporter code with stub SparkInfer compilers: no SparkInfer, torch or GPU."""
from __future__ import annotations

from functools import partial
import re
import sys
import types

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

from test_glmf_wide_decode_export import ROOT, _Compilers, exporter  # noqa: F401 (fixture)

AOT = ROOT / "python" / "tools" / "aot"
MUSE_RUST = ROOT / "rust" / "crates" / "cuteafd-family-muse-spark" / "src" / "families" / "muse_spark"
MUSE_MODULES = ("muse", "_muse_attention", "muse_tp", "rope", "pointwise")
NORMS = ("embed_norm", "input_norm", "pre_ffn_norm", "pre_expert_norm", "post_attn_norm", "post_ffn_norm",
         "final_norm")


@pytest.fixture()
def muse(monkeypatch, exporter):  # noqa: F811
    """``live_programs.muse`` and the Muse exporter over stub compilers (with BMS seals)."""
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    package = sys.modules["b12x.integration.cuteafd"]
    for name in MUSE_MODULES:
        module = _Compilers(f"b12x.integration.cuteafd.{name}")
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    package.muse.NORMS = dict.fromkeys(NORMS)
    package.muse.muse_bms_seal_programs = lambda *, heads: {
        f"{'muse' if heads == 128 else 'muse2'}_{stem}_kv_{kv}": partial(package.muse.compile_bms_seal_aot, stem=stem)
        for stem in ("bms_seal", "bms_seal_from") for kv in ("i4m", "i8_i4m")}
    for name in ("export_b12x_muse_aot", "live_programs.muse"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import export_b12x_muse_aot
    import live_programs.muse as module
    return module, export_b12x_muse_aot


def _work(exporter_module, *, p3c_k3_kv=True):
    return [(family, *item) for family, heads in (("muse", 128), ("muse2", 64))
            for item in exporter_module.programs(heads, 4096, p3c_k3_kv=p3c_k3_kv)]


def _rust_section_stems() -> set[str]:
    text = (MUSE_RUST / "programs.rs").read_text()
    body = re.search(r"SECTION_STEMS: \[&str; \d+\] = \[(.*?)\];", text, re.S)
    assert body, "programs.rs SECTION_STEMS not found"
    return set(re.findall(r'"([a-z0-9_]+)"', body.group(1)))


def test_twin_stems_are_the_runtime_section_stems(muse):
    live, _ = muse
    assert live.POINTWISE | set(live.PER_HEADS) == _rust_section_stems()


def test_expert_input_quant_twin_is_the_exact_wire_plus_the_live_pointer(muse, monkeypatch):
    """The live wire quantizer mirrors the exact one: same compile arguments and operands plus
    ``live_rows``, named for the twin, with ``live_rows`` in its geometry."""
    live, exporter_module = muse
    calls = []
    common = types.ModuleType("b12x.integration.cuteafd._common")
    common.AotProgram = lambda **kw: kw
    common.Operand = lambda *args: args
    common.Scalar = lambda name: name
    live_rows = types.ModuleType("b12x.integration.cuteafd._live_rows")
    live_rows.with_live_rows = lambda operands, on: (*operands, "live_rows_ptr") if on else operands
    quant = types.ModuleType("b12x._lib.quant.mxfp8_rows")
    quant.compile_mxfp8_rows_quant_aot = lambda **kw: calls.append(kw) or "compiled"
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.uint32, torch.uint8 = "bf16", "u32", "u8"
    for module in (common, live_rows, quant, torch):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(live, "_bootstrap_pinned_sparkinfer", lambda: None)
    exact = exporter_module.compile_expert_input_quant_aot()
    twin = live.compile_expert_input_quant_live()
    assert calls == [{**calls[0]}, {**calls[0], "live_rows": True}] and "live_rows" not in calls[0]
    assert twin["name"] == exact["name"] + "_live" and twin["scalars"] == exact["scalars"]
    assert twin["operands"] == (*exact["operands"], "live_rows_ptr")
    assert twin["geometry"] == {**exact["geometry"], "live_rows": True}


@pytest.mark.parametrize("p3c_k3_kv", [False, True])
def test_section_twins_follow_the_exact_programs(muse, p3c_k3_kv):
    live, exporter_module = muse
    work = _work(exporter_module, p3c_k3_kv=p3c_k3_kv)
    exact = {(family, suffix): (op, params, factory) for family, suffix, op, params, factory in work}
    twins = live.muse_live_twins(work)
    keys = [(family, suffix) for family, suffix, *_ in twins]
    assert len(keys) == len(set(keys)) and all(suffix.endswith("_live") for _, suffix in keys)
    for family, suffix, op, params, factory in twins:
        exact_op, exact_params, exact_factory = exact[(family, suffix.removesuffix("_live"))]
        assert op == exact_op and params == {**exact_params, "live_rows": True}, suffix
        if suffix == "expert_input_quant_live":
            # The exact compiler takes no live_rows (the exact export sources stay unchanged).
            assert factory is live.compile_expert_input_quant_live
            continue
        assert isinstance(factory, partial) and factory.keywords.get("live_rows") is True, suffix
        if isinstance(exact_factory, partial):
            assert factory.func is exact_factory.func and factory.args == exact_factory.args
            assert factory.keywords == {**exact_factory.keywords, "live_rows": True}, suffix
        else:
            assert factory.func is exact_factory, suffix
    stems = {(family, suffix.removesuffix("_live")) for family, suffix in keys}
    # Geometry-free section programs twin once, under the ``muse_`` prefix both layouts bind.
    for stem in live.POINTWISE:
        assert ("muse", stem) in stems and ("muse2", stem) not in stems, stem
    for family in live.GEOMETRIES:
        for stem in ("attention_full_decode", "attention_swa_decode", "swa_commit", "qk_norm_rope_swa",
                     "qk_norm_nope_full", "attention_output", "gate_proj", "attention_full_decode_kv_fp8",
                     "qk_norm_nope_full_kv_fp8", "swa_commit_kv_fp8"):
            assert (family, stem) in stems, (family, stem)
        if p3c_k3_kv:
            for stem in ("attention_full_decode_kv_i8", "attention_full_decode_kv_i8_i4", "attention_swa_decode_kv_i8",
                         "qk_norm_nope_full_kv_i4", "swa_commit_kv_i8"):
                assert (family, stem) in stems, (family, stem)
    # Never a twin: prefill attention, the eager head, rotary tables, the combine and BMS pages.
    for _, suffix in stems:
        assert "_prefill" not in suffix and not suffix.startswith(("rope_", "tp_combine_", "bms_seal")), suffix
        assert suffix not in ("softcap", "embed_norm", "final_norm") and not suffix.endswith(live.BMS_SUFFIXES), suffix
    if p3c_k3_kv:
        assert any(suffix.endswith("_kv_i4m") for _, suffix, *_ in work), "the stub exports BMS pages"
    # Idempotent: a second pass over the extended worklist adds nothing.
    assert live.muse_live_twins(work + twins) == []


def test_every_runtime_section_program_has_an_exported_twin(muse):
    """Every `{prefix}_{stem}` name `RankPrograms` binds for a section resolves to an exported twin."""
    live, exporter_module = muse
    exported = {f"{family}_{suffix}" for family, suffix, *_ in live.muse_live_twins(_work(exporter_module))}
    formats = {"": ("bf16",), "_kv_fp8": ("fp8",), "_kv_i8": ("i8",), "_kv_i8_i4": ("i8:i4",), "_kv_i4": ("i4",)}
    swa = {"qk_norm_rope_swa", "attention_swa_decode", "swa_commit"}
    full = {"qk_norm_nope_full", "attention_full_decode"}
    for prefix in ("muse", "muse2"):
        for stem in _rust_section_stems():
            if stem in live.POINTWISE:
                assert f"muse_{stem}_live" in exported, stem
                continue
            suffixes = [""] if stem not in swa | full else [s for s in formats if stem in full or s in ("", "_kv_fp8", "_kv_i8")]
            for suffix in suffixes:
                assert f"{prefix}_{stem}{suffix}_live" in exported, (prefix, stem, suffix)


def test_shared_twins_are_selected_by_muse_core_shapes(muse, exporter, monkeypatch):  # noqa: F811
    live, _ = muse
    work = [("native_attention", *item) for item in exporter.native_attention_programs()]
    work += [("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096},
              partial(exporter.compile_draft_bf16_projection, k, n)) for k, n in sorted(exporter.draft_bf16_shapes())]
    for name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, f"b12x.integration.cuteafd.{name}", _Compilers(f"b12x.integration.cuteafd.{name}"))
    monkeypatch.delitem(sys.modules, "export_b12x_dense_trellis_k6_aot", raising=False)
    import export_b12x_dense_trellis_k6_aot as trellis
    work += [("dense_trellis_k6", *item) for item in trellis.programs(families=("muse",), input_dtype="bf16")]
    selected = [entry for entry in work if live.is_section_projection(entry)]
    fp8 = {suffix for family, suffix, *_ in selected if family == "native_attention"}
    assert fp8 and all(re.fullmatch(r"n\d+_k\d+_m(64|4096)", suffix) for suffix in fp8)
    assert {"n8192_k8192_m64", "n8192_k8192_m4096"} <= fp8
    bf16 = {suffix for family, suffix, *_ in selected if family == "draft_bf16"}
    assert {"k8192_n8192", "k8192_n1024", "k4096_n8192"} <= bf16
    trellis_cores = [(params["input_features"], params["output_features"], params["sharded_side"])
                     for _, _, op, params, _ in selected if op == "trellis_linear"]
    assert trellis_cores and set(trellis_cores) <= live.TRELLIS_GEOMETRIES
    # The K-split (input-split, side 2) cores of a pair meet eagerly: never selected.
    assert not any(params.get("sharded_side") == 2 for _, _, op, params, _ in selected if op == "trellis_linear")

    ctx = types.SimpleNamespace(geometries=("muse", "muse2", "dense_trellis_k6"), prefill_rows=4096,
                                max_context=1 << 20, dense_families=("muse",),
                                geometry_context=lambda name, context: context, args=types.SimpleNamespace())
    before = {(family, suffix) for family, suffix, *_ in work}
    live.append_live_work(work, ctx)
    added = [(family, suffix) for family, suffix, *_ in work if (family, suffix) not in before]
    assert all(suffix.endswith("_live") for _, suffix in added)
    shared = {f"{family}_{suffix}" for family, suffix in added if family not in live.GEOMETRIES}
    assert "native_attention_n8192_k8192_m64_live" in shared and "draft_bf16_k8192_n8192_live" in shared
    assert any("trellis" in name for name in shared)
    # Without a Muse geometry or the Muse dense tables, nothing is added.
    other = types.SimpleNamespace(geometries=("glmf",), dense_families=("glmf",))
    unchanged = list(work)
    live.append_live_work(unchanged, other)
    assert unchanged == work


@pytest.mark.parametrize("fitq", [False, True])
@pytest.mark.parametrize("families", [("muse",), ("glmf", "muse"), ("ergo", "glmf", "muse")])
def test_fused_k8_live_twins_match_the_muse_fused_row_policies(muse, monkeypatch, families, fitq):
    live, _ = muse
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
        if policy.get("bits") == 8 and policy.get("fused_program") and geometry in live.TRELLIS_GEOMETRIES:
            expected[f"{policy['fused_program']}_live"] = (*geometry, policy["codebook"])
    twins = live.muse_fused_k8_live_programs(families)
    actual = {stem: (p["input_features"], p["output_features"], p["sharded_side"], p["codebook"])
              for stem, _, p, _ in twins}
    assert len(actual) == len(twins) and actual == expected
    exact = {stem: params for stem, op, params, _ in dense_aot.programs(families=families, input_dtype="bf16")
             if op == "trellis_linear_fused"}
    for stem, op, params, build in twins:
        assert op == "trellis_linear_fused" and build.keywords == params
        assert params == {**exact[stem.removesuffix("_live")], "live_rows": True}, stem
    assert not any("lm_head" in stem or "head" in stem.split("_")[2:3] for stem in actual)
