"""Ergo zero-waste ``*_live`` twins (python/tools/aot/live_programs/ergo.py, #300 W2),
listed from the real Ergo coordinator worklist without SparkInfer or a GPU."""
from __future__ import annotations

from functools import partial
import json
import re
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
FORMATS = ("bf16", "fp8", "nvfp4", "i8")


@pytest.fixture()
def ergo(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="test"))
    for module, symbols in {
        "integration.cuteafd.ergo_attention": ("compile_ergo_qkv_post_aot", "compile_ergo_attention_aot",
                                               "compile_ergo_swa_commit_aot"),
        "integration.cuteafd.ergo_residual": ("compile_ergo_norm_aot", "compile_ergo_residual_gate_aot"),
        "integration.cuteafd.rope": ("compile_rope_tables_aot",),
        "integration.cuteafd.ergo_exl3_rank": ("compile_ergo_exl3_rank_aot", "compile_ergo_exl3_route_rows_aot",
                                               "compile_ergo_exl3_partial_aot",
                                               "compile_ergo_exl3_rot_partial_aot"),
        "integration.cuteafd.ergo_exl3_grouped": ("compile_ergo_exl3_grouped_aot",),
        "integration.cuteafd.ergo_tp": ("compile_ergo_tp_combine_aot",),
        "integration.cuteafd.ergo_mxfp4": ("compile_ergo_mxfp4_partials_aot",),
        "integration.cuteafd.ergo_mxfp4_a8": ("compile_ergo_mxfp4_a8_partials_aot",),
    }.items():
        mod = ModuleType("b12x." + module)
        mod.WIDTHS = (512, 1024, 2048)
        mod.LOCAL_WIDTHS = (2048, 4096)
        for symbol in symbols:
            setattr(mod, symbol, lambda _symbol=symbol, **kw: (_symbol, kw))
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    import export_b12x_ergo_aot as exact
    import live_programs._shared as shared
    import live_programs.ergo as live
    monkeypatch.setattr(exact, "_wire_quantizer", lambda: ("wire", {}))
    monkeypatch.setattr(shared, "_bootstrap_pinned_sparkinfer", lambda: None)
    return exact, live, shared


def _worklist(exact, capability):
    work = []
    for family in exact.FAMILIES:
        try:
            work += [(family, *item) for item in exact.programs(family, capability, 4096)]
        except ValueError:
            pass  # ergo_tp is SM120-only
    exact.append_core_projections(work, lambda k, n, output, static=False: ("static", k, n, output), 4096)
    exact.append_fp8_core_projections(work, lambda n, k, rows, output, static=False: ("fp8", n, k, rows))
    return work


def _context(geometries, minor):
    import live_programs
    return live_programs.LiveExportContext(
        geometries=tuple(geometries), decode_rows=64, prefill_rows=4096, max_context=1 << 20,
        context_split="off", kv_caches={}, dense_families=(), glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context, page_rows=64, args=None,
        props=SimpleNamespace(major=12, minor=minor))


def test_ergo_twins_cover_every_bucketed_section_program_and_nothing_else(ergo):
    exact, live, shared = ergo
    work = _worklist(exact, 120)
    twins = live.ergo_live_twins(work)
    by_name = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in twins}
    assert len(by_name) == len(twins), "deduplicated"
    expected = set()
    for heads in (32, 64):
        for kv in ("bf16", "fp8", "i8"):
            for kind in ("full", "swa"):
                expected |= {f"ergo_attention_qkv_post_h{heads}_{kind}_{kv}_live",
                             f"ergo_attention_gqa_h{heads}_{kind}_{kv}_live"}
            expected.add(f"ergo_attention_swa_commit_h{heads}_{kv}_live")
    expected |= {"ergo_attention_norm_pre_live", "ergo_attention_norm_post_live",
                 "ergo_attention_residual_gate_live", "ergo_attention_expert_input_quant_live"}
    expected |= {f"ergo_tp_combine_{fmt}_live" for fmt in FORMATS}
    expected |= {f"ergo_mxfp4_{prefix}bf16_w{w}_partials_{fmt}_live"
                 for prefix in ("", "a8_") for w in (2048, 4096) for fmt in ("bf16", "fp8")}
    expected |= {"ergo_exl3_grouped_2048_live", "ergo_exl3_grouped_4096_live"}
    head = "draft_bf16_k8192_n262144_f32_static_live"
    static = {f"draft_bf16_k{k}_n{n}" + ("_f32" if o == "f32" else "") + "_static_live"
              for k, n, o in exact.core_projections(1) | exact.core_projections(2)}
    assert head in static
    expected |= static - {head}
    assert set(by_name) == expected
    # No Spark worker, rope, FP8 or vocabulary-head twin: those run outside the graphs or have no live route.
    assert not any("rope" in n or "native_attention" in n or "_rank_" in n or "_fp8_w" in n
                   or "gather" in n or "scatter" in n or "partial_" in n for n in by_name)
    exact_by_name = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in work}
    for name, (op, params, factory) in by_name.items():
        base_op, base_params, base_factory = exact_by_name[name.removesuffix("_live")]
        assert op == base_op and params == {**base_params, "live_rows": True}, name
        if name.startswith("draft_bf16_"):
            assert factory.func is shared.compile_ergo_static_bf16_projection_live
        elif name == "ergo_attention_expert_input_quant_live":
            assert factory is shared.compile_ergo_wire_quantizer_live
        else:
            # The exact SparkInfer compile with live_rows=True and nothing else changed.
            symbol, kwargs = factory()
            base_symbol, base_kwargs = base_factory()
            assert symbol == base_symbol and kwargs == {**base_kwargs, "live_rows": True}, name


def test_ergo_twins_are_sm120_only_idempotent_and_scoped_to_the_geometry(ergo):
    exact, live, shared = ergo
    work = _worklist(exact, 120)
    before = list(work)
    live.append_live_work(work, _context(("glmf",), 0))
    assert work == before, "no Ergo geometry, no twins"
    live.append_live_work(work, _context(("ergo_attention",), 1))
    assert work == before, "the SM121 Spark export carries no bucketed coordinator section"
    live.append_live_work(work, _context(("ergo_attention", "ergo_tp", "ergo_mxfp4", "ergo_exl3"), 0))
    assert work[:len(before)] == before and len(work) > len(before)
    appended = len(work)
    live.append_live_work(work, _context(("ergo_attention",), 0))
    assert len(work) == appended, "re-appending adds nothing"
    # The FP8-input MXFP4 programs are the Spark worker's: never twinned.
    spark = [entry for entry in _worklist(exact, 121) if entry[0] == "ergo_mxfp4"]
    assert spark and not live.ergo_live_twins(spark)


def test_static_core_twin_is_the_static_schedule_with_a_trailing_live_word(ergo, monkeypatch):
    _exact, _live, shared = ergo
    calls = {}

    class Projection:
        def __init__(self, n, k, out_dtype, tiles_by_rows):
            calls["projection"] = (n, k, out_dtype, tiles_by_rows)

        def key(self):
            return ("tma", calls["projection"][:2])

    class LaunchLive:
        def __init__(self, projection):
            self.projection = projection

        def key(self):
            return self.projection.key()

    def module(name, **attrs):
        mod = ModuleType(name)
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)

    module("cutlass", BFloat16="bf16", Float32="f32")
    module("torch", bfloat16="torch.bfloat16", float32="torch.float32")
    tiles = ((16, 1, 4, 16, 64, 8), (64, 2, 2, 32, 64, 6))
    module("b12x.gemm.bf16_gemv._skinny", TmaBf16Projection=Projection,
           ergo_static_tiles=lambda n, k: tiles if (n, k) == (8192, 4096) else ())
    module("b12x.integration.cuteafd._common",
           Operand=lambda *a: a, Scalar=lambda *a: a,
           compile_program=lambda launch, **kw: (launch, kw))
    module("b12x.integration.cuteafd._live_rows", with_live_rows=lambda ops, live: (*ops, "live_rows_ptr") if live else ops)
    module("b12x.integration.cuteafd.native_projection", _Bf16LaunchLive=LaunchLive)
    launch, kw = shared.compile_ergo_static_bf16_projection_live(4096, 8192, "f32")
    assert calls["projection"] == (8192, 4096, "f32", tiles), "the static schedule: Ergo's MMA row tiles"
    assert isinstance(launch, LaunchLive)
    assert kw["operands"][-1] == "live_rows_ptr" and len(kw["operands"]) == 4
    assert kw["key"] == ("f32", ("tma", (8192, 4096)), "live_rows")
    assert kw["geometry"] == dict(width=4096, outputs=8192, output_dtype="torch.float32",
                                  reduction="ordered_k16", tiles_by_rows=tiles, live_rows=True)
    assert kw["name"] == "draft_bf16_projection"
    with pytest.raises(ValueError):
        shared.compile_ergo_static_bf16_projection_live(4096, 8192, "fp8")


def test_ergo_namespace_is_registered_opt_in_and_hashed_for_placement(ergo):
    import live_programs
    assert "ergo" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf,ergo") == ("glmf", "ergo")
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/ergo.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
    # Opt-in: the WIP default families are the qualified ones, without ergo, so default exports are unchanged.
    wip = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    default = re.search(r'CUTEAFD_WIP_LIVE_ROW_FAMILIES-([a-z0-9_,]+)\}', wip)
    assert default and "ergo" not in default.group(1).split(","), default
