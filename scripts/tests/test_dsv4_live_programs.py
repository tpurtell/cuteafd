"""DeepSeek V4's zero-waste ``*_live`` decode programs (python/tools/aot/live_programs/dsv4.py,
#317), listed from the real exporter worklists without SparkInfer or a GPU: the compile functions
are stubs that return their call."""
from __future__ import annotations

import re
import sys
import types

import pytest

from test_glmf_wide_decode_export import ROOT, _Compilers, exporter  # noqa: F401 (fixture)

AOT = ROOT / "python" / "tools" / "aot"
RUNTIME = ROOT / "rust/crates/cuteafd-family-deepseek-v4/src/families/deepseek_v4/live_rows.rs"
V4 = types.SimpleNamespace(name="flash", heads=64, o_groups=8, moe_inter=2048, index_topk=512, hidden=4096)
V4_HALF = types.SimpleNamespace(name="flash_tp2", heads=32, o_groups=4, moe_inter=1024, index_topk=512, hidden=4096)
DSV4_MODULES = ("dsv4_compressor", "dsv4_ffn", "weights", "dsv4_indexer", "dsv4_producer", "dsv4_sparse_mla", "dsv4_wo")


@pytest.fixture()
def dsv4(exporter, monkeypatch):  # noqa: F811
    """The exporter plus the ``dsv4`` live namespace, every V4 compiler a stub."""
    package = sys.modules["b12x.integration.cuteafd"]
    for name in DSV4_MODULES:
        module = _Compilers(f"b12x.integration.cuteafd.{name}")
        monkeypatch.setattr(package, name, module, raising=False)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(package, "FLASH", V4, raising=False)
    monkeypatch.setattr(package, "PRO", V4, raising=False)
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    for name in [m for m in sys.modules if m == "live_programs" or m.startswith("live_programs.")]:
        monkeypatch.delitem(sys.modules, name)
    import live_programs.dsv4 as module
    return exporter, module


def _worklist(exporter, decode_rows=64):
    """dsv4f + its head split + context split, with the BF16 sparse MLA alternates."""
    work = [("dsv4f", *item) for item in exporter.programs(V4, decode_rows, 2048, 1 << 20)]
    work += [("dsv4f2", *item) for item in exporter.head_split_programs(V4_HALF, decode_rows, 2048, 1 << 20)]
    work += [("dsv4f", *item) for item in exporter.context_split_programs(V4, decode_rows, 1 << 20)]
    for family, suffix, op, params, _ in list(work):
        if op in ("sparse_mla", "sparse_mla_partial"):
            work.append((family, f"{suffix}_bf16", op, {**params, "attention_precision": "bf16"}, None))
    return work


def test_twins_cover_exactly_the_decode_segment_programs(dsv4):
    exporter, live = dsv4
    work = _worklist(exporter)
    twins = live.dsv4_live_twins(work, 64, {"dsv4f": V4, "dsv4f2": V4_HALF})
    names = [f"{family}_{suffix}" for family, suffix, *_ in twins]
    assert len(names) == len(set(names)) and all(name.endswith("_live") for name in names)
    exact = {f"{family}_{suffix}": params for family, suffix, _, params, _ in work}
    partials = sorted(name.removesuffix("_live") for name in names if "_partial_h" in name and "_bf16" not in name)
    assert partials and all(re.fullmatch(r"dsv4f_sparse_mla_partial_h(0|32)_s\d+_m64", name) for name in partials)
    expected = {f"dsv4f_{stem}" for stem in (
        "mhc_pre", "mhc_post", "router_scores", "expert_input_quant", "mhc_post_pre_m64", "producer_m64",
        "index_producer_m64", "wo_m64", "shared_ffn_m64", "index_topk_decode_m64",
        "compressor_decode_c4", "compressor_decode_c128", "compressor_continuation_c4",
        "compressor_continuation_c128", "scored_index_topk_decode_m64", "dsa_candidate_merge", "lse_combine2")}
    expected |= {f"dsv4f2_{stem}_m64" for stem in ("producer", "wo", "shared_ffn")}
    for family in ("dsv4f", "dsv4f2"):
        expected |= {f"{family}_sparse_mla_decode_{kind}_m64{tag}" for kind in ("win", "c4", "c128")
                     for tag in ("", "_bf16")}
    expected |= {f"{name}{tag}" for name in partials for tag in ("", "_bf16")}
    assert {name.removesuffix("_live") for name in names} == expected
    # Prefill routes, the exact-row tail head and load-time helpers keep exact programs only.
    assert not any("prefill" in name or "mhc_head" in name or "scale_prep" in name or "i64_to_i32" in name
                   for name in names)
    for family, suffix, op, params, build in twins:
        base = exact[f"{family}_{suffix.removesuffix('_live')}"]
        assert params == {**base, "live_rows": True}, suffix
        module, function, args, kwargs = build()
        assert kwargs["live_rows"] is True and function.startswith("compile_"), suffix
        if "_bf16" in suffix:
            assert kwargs["precision"] == "bf16", suffix
        elif op in ("sparse_mla", "sparse_mla_partial"):
            assert kwargs["precision"] == "fp8", suffix
        if family == "dsv4f2":
            assert args[0] is V4_HALF
    # A second pass appends nothing: twins are never twinned.
    assert live.dsv4_live_twins(work + twins, 64, {"dsv4f": V4, "dsv4f2": V4_HALF}) == []


def test_runtime_lists_the_same_segment_programs(dsv4):
    """live_rows.rs `live_program_bases` names the stems this exporter twins."""
    source = RUNTIME.read_text()
    bases = source.split("pub fn live_program_bases(", 1)[1].split("\n}\n", 1)[0]
    for stem in ("mhc_pre", "mhc_post", "router_scores", "expert_input_quant", "mhc_post_pre", "producer",
                 "index_producer", "wo", "shared_ffn", "index_topk_decode", "compressor_", "sparse_mla_decode_",
                 "scored_index_topk_decode", "dsa_candidate_merge", "lse_combine2"):
        assert f'"{stem}' in bases or f"_{stem}" in bases, stem
    assert "mhc_head" not in bases and "prefill" not in bases


def test_exports_are_unchanged_without_the_namespace_and_default_on(dsv4):
    exporter, live = dsv4
    import live_programs
    assert "dsv4" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf") == ("glmf",)
    cmake = (ROOT / "native" / "CMakeLists.txt").read_text()
    # DeepSeek V4 (#317), GLM 5.3 / ML4 (#315), Step-5 (#319), MiMo V2.6 Pro (#312),
    # Qwen4 (#313), Kimi K3 / K3.1 (#316), and ERNIE Flash (#314) are qualified: release builds export their twins by default.
    assert 'set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;minimax;dsv4;glm;glm54;ml4;step5;mimo;qwen4;qwen4moe;kimik3;ernie55f;lfm3;hy4;hy4f;muse;ergo;inkling2;glimmer;ling33" CACHE STRING' in cmake
    work = _worklist(exporter)
    before = list(work)
    ctx = types.SimpleNamespace(geometries=("glm",), decode_rows=64)
    live.append_live_work(work, ctx)
    assert work == before, "no V4 geometry: nothing appended"
    ctx = types.SimpleNamespace(geometries=("flash", "flash2"), decode_rows=64)
    monkeypatched = {"dsv4f": V4, "dsv4f2": V4_HALF}
    live_family_geometries = live.family_geometries
    try:
        live.family_geometries = lambda: monkeypatched
        live.append_live_work(work, ctx)
    finally:
        live.family_geometries = live_family_geometries
    assert work[:len(before)] == before, "twins append after every exact program"
    assert len(work) > len(before) and all(suffix.endswith("_live") for _, suffix, *_ in work[len(before):])


def test_dsv4_wide_decode_m128_exact_and_live_twins(dsv4):
    """#436 Track A: DeepSeek V4 exports complete m128 exact programs and *_m128_live twins
    for whole, head-split (dsv4f2), context-split, router_scores, and compressors."""
    exporter, live = dsv4
    v4_ctx = types.SimpleNamespace(**{**vars(V4), "record_bytes": 584, "page_rows": 64, "kv_page_bytes": 584 * 64})
    work = _worklist(exporter)
    work += [("dsv4f", *item) for item in exporter.dsv4_wide_decode_programs(v4_ctx, 64, 128, 1 << 20)]
    work += [("dsv4f2", *item) for item in exporter.dsv4_head_split_wide_decode_programs(V4_HALF, 64, 128, 1 << 20)]
    work += [("dsv4f", *item) for item in exporter.context_split_wide_decode_programs(v4_ctx, 64, 128, 1 << 20)]
    for family, suffix, op, params, _ in list(work):
        if op in ("sparse_mla", "sparse_mla_partial") and "_m128" in suffix and not suffix.endswith("_bf16"):
            work.append((family, f"{suffix}_bf16", op, {**params, "attention_precision": "bf16"}, None))

    exact_map = {f"{fam}_{suf}": params for fam, suf, _, params, _ in work}
    expected_m128 = {
        "dsv4f_router_scores_m128",
        "dsv4f_mhc_post_pre_m128",
        "dsv4f_producer_m128",
        "dsv4f_index_producer_m128",
        "dsv4f_wo_m128",
        "dsv4f_shared_ffn_m128",
        "dsv4f_index_topk_decode_m128",
        "dsv4f_compressor_decode_c4_m128",
        "dsv4f_compressor_decode_c128_m128",
        "dsv4f_compressor_continuation_c4_m128",
        "dsv4f_compressor_continuation_c128_m128",
        "dsv4f_scored_index_topk_decode_m128",
        "dsv4f_sparse_mla_decode_c4_m128",
        "dsv4f_sparse_mla_decode_c4_m128_bf16",
        "dsv4f_sparse_mla_partial_h0_s4_m128",
        "dsv4f_sparse_mla_partial_h0_s4_m128_bf16",
        "dsv4f2_producer_m128",
        "dsv4f2_wo_m128",
        "dsv4f2_shared_ffn_m128",
        "dsv4f2_sparse_mla_decode_c4_m128",
        "dsv4f2_sparse_mla_decode_c4_m128_bf16",
    }
    assert expected_m128 <= set(exact_map)
    assert exact_map["dsv4f_sparse_mla_decode_c4_m128"]["plan_capacity_rows"] == 64
    assert exact_map["dsv4f_sparse_mla_partial_h0_s4_m128"]["row_caps"] == {"188": [64, 128]}

    twins = live.dsv4_live_twins(work, 64, {"dsv4f": v4_ctx, "dsv4f2": V4_HALF})
    twin_map = {f"{fam}_{suf}": (op, params, build) for fam, suf, op, params, build in twins}
    for base in expected_m128:
        live_name = f"{base}_live"
        assert live_name in twin_map, live_name
        op, params, build = twin_map[live_name]
        assert params == {**exact_map[base], "live_rows": True}, live_name
        _, fn, _, kw = build()
        assert kw["live_rows"] is True and fn.startswith("compile_"), live_name
