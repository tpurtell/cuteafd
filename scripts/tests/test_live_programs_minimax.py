"""MiniMax M3 zero-waste ``*_live`` MXFP8 twins (python/tools/aot/live_programs/minimax.py, #321),
listed from the real MiniMax dense worklist without SparkInfer or a GPU."""
from __future__ import annotations

import json
import sys
import types

import pytest

from test_glmf_wide_decode_export import ROOT, _Compilers, exporter  # noqa: F401 (fixture)

AOT = ROOT / "python" / "tools" / "aot"


@pytest.fixture()
def minimax(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    module = _Compilers("b12x.integration.cuteafd.dense_mxfp8")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(REVISION="test"))
    import export_b12x_exlr8_dense_aot as dense
    import live_programs.minimax as live
    return dense, live


def _context(geometries):
    import live_programs
    return live_programs.LiveExportContext(
        geometries=tuple(geometries), decode_rows=64, prefill_rows=4096, max_context=1 << 20,
        context_split="off", kv_caches={}, dense_families=(), glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context, page_rows=64, args=None, props=None)


def test_minimax_twins_cover_every_mxfp8_gemm_and_quantizer(exporter, minimax):  # noqa: F811
    dense, live = minimax
    work = [("minimax", *item) for item in dense.minimax_programs()]
    work.append(("minimax", "residual_norm", "minimax_residual_norm", {}, None))
    work.append(("native_attention", "n4096_k8192_m64", "attention_projection", {"max_rows": 64}, None))
    exact = {suffix: (op, params) for _family, suffix, op, params, _ in work}
    twins = live.minimax_live_twins(work)
    by_suffix = {suffix: (family, op, params, factory) for family, suffix, op, params, factory in twins}
    expected = {f"{suffix}_live" for suffix, (op, _) in exact.items() if op in live.LIVE_OPS}
    assert expected and set(by_suffix) == expected
    for suffix, (family, op, params, factory) in by_suffix.items():
        base_op, base_params = exact[suffix.removesuffix("_live")]
        assert family == "minimax" and op == base_op
        assert params == {**base_params, "live_rows": True}
        assert factory.keywords == params
        assert factory.func is (live.compile_dense_mxfp8_live if op == "dense_mxfp8"
                                else live.compile_dense_mxfp8_quant_live)
    # The installed names are the runtime's exact names plus `_live` (Mxfp8A8::bind).
    names = {exporter.program_stem("minimax", suffix, op) for suffix, (_f, op, _p, _x) in by_suffix.items()}
    assert "exlr8_dense_mxfp8_k6144_n8192_s1_a8_live" in names
    assert "exlr8_dense_quant_k6144_bf16_a8_live" in names
    # A twin compiles the exact program with live_rows=True only.
    _family, _op, params, factory = by_suffix["mxfp8_k6144_n8192_s1_a8_live"]
    assert factory() == ("dense_mxfp8", "compile_dense_mxfp8_aot", (), params)


def test_minimax_twins_are_idempotent_and_scoped_to_the_geometry(minimax):
    dense, live = minimax
    work = [("minimax", *item) for item in dense.minimax_programs()]
    before = list(work)
    live.append_live_work(work, _context(("glmf",)))
    assert work == before, "no minimax geometry, no twins"
    live.append_live_work(work, _context(("minimax",)))
    assert work[:len(before)] == before and len(work) > len(before)
    appended = len(work)
    live.append_live_work(work, _context(("minimax",)))
    assert len(work) == appended, "re-appending adds nothing"


def test_minimax_namespace_is_registered_and_hashed_for_placement(minimax):
    import live_programs
    assert "minimax" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf,minimax") == ("glmf", "minimax")
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/minimax.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
