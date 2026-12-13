"""Inkling 2 (Small) zero-waste ``*_live`` twins (python/tools/aot/live_programs/inkling2.py, #650),
listed from the real Inkling coordinator program builders without SparkInfer or a GPU."""
from __future__ import annotations

import ast
import dataclasses
from functools import partial
import json
from pathlib import Path
import sys
import types
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
# Non-BMS record tags, including the ``i8`` / ``i8`` launcher defaults.
GLOBAL = ("bf16", "fp8", "i8", "i8_i4", "i4")
LOCAL = ("bf16", "i8")
BUILDERS = ("inkling2_attention_programs", "inkling2_producer_programs", "inkling_fir_programs",
            "inkling2_input_quant_program")


@dataclasses.dataclass(frozen=True)
class _Geometry:
    heads: int = 48
    kv_heads: int = 8


@pytest.fixture()
def inkling(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="test"))

    class Dtype:
        def __init__(self, name): self.name = name
        def __str__(self): return "torch." + self.name
    torch = types.ModuleType("torch")
    torch.dtype = Dtype
    torch.bfloat16, torch.float32, torch.uint32, torch.uint8 = (Dtype(n) for n in ("bfloat16", "float32", "uint32", "uint8"))
    monkeypatch.setitem(sys.modules, "torch", torch)

    def stub(name, *symbols, **attrs):
        mod = types.ModuleType(name)
        for symbol in symbols:
            setattr(mod, symbol, lambda *args, _symbol=symbol, **kw: (_symbol, args, kw))
        for key, value in attrs.items():
            setattr(mod, key, value)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    stub("b12x")
    stub("b12x.integration")
    stub("b12x.integration.cuteafd", INKLING2_SMALL=_Geometry())
    stub("b12x.integration.cuteafd.inkling2_attention", "compile_inkling2_attention_aot",
         "compile_inkling2_bms_seal_aot", "compile_inkling2_bms_seal_from_launch_rows_aot")
    stub("b12x.attention")
    stub("b12x.attention._shared")
    stub("b12x.attention._shared.gqa_int_cache", GQA_BMS_FORMATS=("i4m", "i8:i4m"))
    stub("b12x.integration.cuteafd.inkling2_convolution", "compile_inkling2_convolution_aot")
    stub("b12x.integration.cuteafd.inkling2_clip", "compile_inkling2_clip_aot")
    stub("b12x.integration.cuteafd.inkling2_residual", "compile_inkling2_residual_aot")
    stub("b12x.integration.cuteafd.inkling2_router", "compile_inkling2_router_aot", "compile_inkling2_gate_aot")
    stub("b12x.integration.cuteafd.inkling2_glue", "compile_inkling2_norm_aot", "compile_inkling2_kv_pack_aot")
    stub("b12x.integration.cuteafd.fir_history", "compile_fir_history_commit_aot")
    stub("b12x.integration.cuteafd.inkling2_convolution_replay", "compile_inkling2_convolution_replay_aot")
    stub("b12x.integration.cuteafd.inkling2_convolution_strided", "compile_inkling2_convolution_strided_aot")
    stub("b12x._lib")
    stub("b12x._lib.quant")
    stub("b12x._lib.quant.mxfp8_rows", "compile_mxfp8_rows_quant_aot")

    @dataclasses.dataclass
    class Operand:
        name: str
        dtype: object
        shape: str
        role: str = "in"
        align: int = 16

    @dataclasses.dataclass
    class AotProgram:
        name: str
        compiled: object
        operands: tuple
        scalars: tuple
        geometry: dict

    stub("b12x.integration.cuteafd._common", AotProgram=AotProgram, Operand=Operand,
         Scalar=lambda name: ("scalar", name))
    stub("b12x.integration.cuteafd._live_rows",
         with_live_rows=lambda operands, live: tuple(operands) + ((Operand("live_rows_ptr", torch.uint32, "[1]"),) if live else ()))
    tree = ast.parse((AOT / "export_b12x_dsv4_aot.py").read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in BUILDERS]
    assert len(body) == len(BUILDERS)
    scope = {}
    exec(compile(ast.Module(body=body, type_ignores=[]), "<inkling>", "exec"), scope)
    for name in ("live_programs.inkling2", "export_b12x_p3d_k3", "export_b12x_inkling_bms"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import export_b12x_p3d_k3
    scope["p3d_programs"] = export_b12x_p3d_k3.programs
    import live_programs.inkling2 as live
    return scope, live


def _worklist(scope, decode_rows=64):
    work = [("inkling2", *item) for item in scope["inkling2_attention_programs"](decode_rows, 4096)]
    for parts in (1, 2):
        work += [("inkling2", *item) for item in scope["inkling2_producer_programs"](4096, parts)]
    for suffix, op, params, compile_ in scope["inkling_fir_programs"]():
        family = "fir" if suffix.startswith("fir_history_commit") else "inkling2"
        work.append((family, suffix.removeprefix("fir_") if family == "fir" else suffix, op, params, compile_))
    work.append(("inkling2", "expert_input_quant", "expert_input_quant", {"max_rows": 4096},
                 partial(scope["inkling2_input_quant_program"])))
    # Integer and BMS records (``export_b12x_p3d_k3``, appended before the live namespaces).
    work += scope["p3d_programs"](("inkling2",), decode_rows, 4096)
    # Shared entries as the exporter lists them (``inkling2_projection_shapes`` and the
    # Inkling native FP8 target shapes), plus another family's projection.
    for k, n in sorted({(4608, w // p) for w in (6144, 768, 1024, 48, 32) for p in (1, 2)}
                       | {(6144, 4608), (3072, 4608), (4608, 384), (64, 1024), (9728, 768)}):
        work.append(("draft_bf16", f"k{k}_n{n}_f32", "bf16_projection", {"max_rows": 4096}, lambda: None))
    for k, n in ((4608, 6144), (4608, 3072), (4608, 1024), (6144, 4608), (4608, 201088), (4608, 100608)):
        for rows in (64, 4096):
            work.append(("native_attention", f"n{n}_k{k}_m{rows}_f32", "attention_projection",
                         {"max_rows": rows}, lambda: None))
    return work


def _required(decode_rows):
    """The family twins ``cuteafd-loader`` ``inkling2::live_twins::section_programs`` names for
    every eligible launch (every non-BMS global and SWA record, one or two head parts)."""
    cap = 64 if decode_rows <= 64 else 128
    out = set()
    for parts in (1, 2):
        tp = "_tp2" if parts == 2 else ""
        kv = 1024 // parts
        out |= {f"inkling2_norm_h4608_bf16_live", f"inkling2_norm_v_h{8 // parts}_d128_f32_live",
                f"inkling2_gate_h{6144 // parts}_f32_live", "inkling2_residual_q1_keep_live",
                "inkling2_router_e384_k8_live", "inkling2_expert_input_quant_live"}
        out |= {f"inkling2_clip_{kind}_{name}_f32{tp}_live"
                for kind, name in (("local", "q"), ("global", "q"), ("local", "r"), ("global", "r"), ("local", "k"))}
        out |= {f"inkling2_kv_pack_{fmt}_f32_v2{tp}_live" for fmt in GLOBAL}
        for width, kind in ((4608, "static"), (kv, "static"), (kv, "dynamic")):
            out |= {f"inkling2_conv_{kind}_h{width}_f32_strided_live",
                    f"inkling2_conv_{kind}_h{width}_f32_replay{'' if cap == 64 else '_m128'}_live"}
        out |= {f"inkling2_local_attention_decode_{fmt}_v2_m{cap}{tp}_live" for fmt in LOCAL}
        out |= {f"inkling2_global_attention_decode_{fmt}_v2_m{cap}{tp}_live" for fmt in GLOBAL}
    return out


def test_inkling2_twins_cover_every_program_a_bucketed_section_launches(inkling):
    scope, live = inkling
    work = _worklist(scope)
    twins = live.inkling2_live_twins(work)
    by_name = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in twins}
    assert len(by_name) == len(twins), "deduplicated"
    # Exactly the daemon's required twins at both decode capacities: never a prefill
    # attention, a BF16-wire or unused producer, a conv producer, the replay commit, or a
    # BMS writer, reader or seal.
    assert set(by_name) == _required(64) | _required(128)
    bms = {f"{family}_{suffix}" for family, suffix, *_ in work if "i4m" in suffix}
    assert any("global_attention_decode_i4m" in name for name in bms) and any("bms_seal" in name for name in bms)
    assert not {f"{name}_live" for name in bms} & set(by_name), "BMS stays exact-row"
    exact = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in work}
    for name, (op, params, factory) in by_name.items():
        base_op, base_params, base_factory = exact[name.removesuffix("_live")]
        assert op == base_op and params == {**base_params, "live_rows": True}, name
        assert json.dumps(params)
        assert factory.keywords["live_rows"] is True and "live_rows" not in base_factory.keywords, name
        assert factory.func is base_factory.func and factory.args == base_factory.args, name
        assert {k: v for k, v in factory.keywords.items() if k != "live_rows"} == base_factory.keywords, name
    # The TP2 attention keeps its half head-set geometry; the quantizer is renamed and gains the header.
    split = by_name["inkling2_global_attention_decode_fp8_v2_m64_tp2_live"][2]()
    assert split[2]["g"] == _Geometry(heads=24, kv_heads=4) and split[2]["live_rows"] is True
    quant = by_name["inkling2_expert_input_quant_live"][2]()
    assert quant.name == "inkling2_expert_input_quant_live" and quant.geometry["live_rows"] is True
    assert [o.name for o in quant.operands][-1] == "live_rows_ptr" and quant.compiled[2]["live_rows"] is True
    exact_quant = exact["inkling2_expert_input_quant"][2]()
    assert exact_quant.name == "inkling2_expert_input_quant" and "live_rows" not in exact_quant.geometry
    assert [o.name for o in exact_quant.operands] == ["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"]


def test_inkling2_shared_twins_exclude_the_head_and_relative_bias(inkling):
    scope, live = inkling
    work = _worklist(scope)
    before = len(work)
    live.append_live_work(work, _context(("inkling2",)))
    names = {f"{family}_{suffix}" for family, suffix, *_ in work[before:]}
    for parts in (1, 2):
        for k, n in ((4608, 6144 // parts), (4608, 768 // parts), (4608, 1024 // parts), (4608, 48 // parts),
                     (4608, 32 // parts), (4608, 384), (6144 // parts, 4608)):
            assert f"draft_bf16_k{k}_n{n}_f32_live" in names, (k, n)
    assert "draft_bf16_k64_n1024_f32_live" not in names, "relative-bias projection stays exact"
    assert "draft_bf16_k9728_n768_f32_live" not in names, "drafter projections run eager"
    assert {"native_attention_n6144_k4608_m64_f32_live", "native_attention_n4608_k6144_m64_f32_live"} <= names
    assert not any("m4096" in name or "201088" in name or "100608" in name for name in names)


def _context(geometries):
    import live_programs
    return live_programs.LiveExportContext(
        geometries=tuple(geometries), decode_rows=64, prefill_rows=4096, max_context=1 << 18,
        context_split="off", kv_caches={}, dense_families=(), glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context, page_rows=64, args=None,
        props=SimpleNamespace(major=12, minor=0))


def test_inkling2_twins_are_scoped_idempotent_and_opt_in(inkling):
    scope, live = inkling
    work = _worklist(scope)
    before = list(work)
    live.append_live_work(work, _context(("inkling2_mini", "glmf")))
    assert work == before, "no Inkling 2 Small geometry, no twins (never Inkling 2 Mini)"
    live.append_live_work(work, _context(("inkling2",)))
    added = len(work) - len(before)
    assert work[:len(before)] == before and added > 0
    live.append_live_work(work, _context(("inkling2",)))
    assert len(work) == len(before) + added, "re-appending adds nothing"
    other = [("inkling2_mini", "router_e384_k8", "router", {"max_rows": 4096}, partial(lambda **kw: kw))]
    assert not live.inkling2_live_twins(other), "only the Inkling 2 Small family"
    import live_programs
    assert "inkling2" in live_programs.available_namespaces()
    cmake_defaults = (ROOT / "native/CMakeLists.txt").read_text().split(
        'set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1].split('"', 1)[0].split(";")
    assert "inkling2" in cmake_defaults, "Inkling 2 qualified (#650): its twins export by default"
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/inkling2.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
