"""Inkling 2 Mini zero-waste ``*_live`` twins (python/tools/aot/live_programs/inkling2_mini.py, #650),
listed from the real Inkling 2 Mini program builders without SparkInfer or a GPU."""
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
INTEGER = ("i8", "i8_i4", "i4")
BUILDERS = ("inkling2_mini_attention_programs", "inkling2_mini_producer_programs", "inkling2_mini_fir_programs",
            "inkling2_mini_input_quant_program")


@dataclasses.dataclass(frozen=True)
class _Geometry:
    heads: int = 24
    kv_heads: int = 8


@pytest.fixture()
def mini(monkeypatch):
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
    stub("b12x.integration.cuteafd", INKLING2_MINI=_Geometry(), INKLING2_SMALL=_Geometry(heads=48))
    stub("b12x.integration.cuteafd.inkling2_attention", "compile_inkling2_attention_aot",
         "compile_inkling2_bms_seal_aot", "compile_inkling2_bms_seal_from_launch_rows_aot")
    stub("b12x.attention")
    stub("b12x.attention._shared")
    stub("b12x.attention._shared.gqa_int_cache", GQA_BMS_FORMATS=("i4m", "i8:i4m"))
    stub("b12x.integration.cuteafd.inkling2_convolution", "compile_inkling2_convolution_aot")
    stub("b12x.integration.cuteafd.inkling2_clip", "compile_inkling2_clip_aot")
    stub("b12x.integration.cuteafd.inkling2_residual", "compile_inkling2_residual_aot")
    stub("b12x.integration.cuteafd.inkling2_loop_controller", "compile_inkling2_loop_pair_norm_aot",
         "compile_inkling2_loop_blend_norm_aot", "compile_inkling2_mini_controller_down_aot",
         "compile_inkling2_mini_controller_up_aot")
    stub("b12x.integration.cuteafd.inkling2_router", "compile_inkling2_router_aot", "compile_inkling2_gate_aot")
    stub("b12x.integration.cuteafd.inkling2_glue", "compile_inkling2_norm_aot", "compile_inkling2_kv_pack_aot")
    stub("b12x.integration.cuteafd.inkling2_mini_glue", "compile_inkling2_mini_fast_norm_aot",
         "compile_inkling2_mini_residual_norm_aot", "compile_inkling2_mini_loop_blend_norm_aot",
         "compile_inkling2_mini_residual_pair_norm_aot", "compile_inkling2_mini_attn_cross_pair_norm_aot",
         "compile_inkling2_mini_attn_prep_aot", "compile_inkling2_mini_post_attn_conv_aot",
         "compile_inkling2_mini_post_mlp_conv_residual_aot", "compile_inkling2_mini_fast_router_aot")
    stub("b12x.integration.cuteafd.inkling2_mini_projections", "compile_inkling2_mini_attn_in_proj_global_aot",
         "compile_inkling2_mini_attn_in_proj_local_aot")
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
    exec(compile(ast.Module(body=body, type_ignores=[]), "<inkling2_mini>", "exec"), scope)
    for name in ("live_programs.inkling2_mini", "export_b12x_p3d_k3", "export_b12x_inkling_bms"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import export_b12x_p3d_k3
    scope["p3d_programs"] = export_b12x_p3d_k3.programs
    import live_programs.inkling2_mini as live
    return scope, live


def _worklist(scope, decode_rows=64):
    """The Mini worklist as ``export_b12x_dsv4_aot`` assembles it for the ``inkling2_mini`` geometry."""
    work = [("inkling2_mini", *item) for item in scope["inkling2_mini_attention_programs"](decode_rows, 4096)]
    work += [("inkling2_mini", *item) for item in scope["inkling2_mini_producer_programs"](4096)]
    for suffix, op, params, compile_ in scope["inkling2_mini_fir_programs"]():
        family = "fir" if suffix.startswith("fir_history_commit") else "inkling2"
        work.append((family, suffix.removeprefix("fir_") if family == "fir" else suffix, op, params, compile_))
    work.append(("inkling2_mini", "expert_input_quant", "expert_input_quant", {"max_rows": 4096},
                 partial(scope["inkling2_mini_input_quant_program"])))
    # Shared BF16 projections as ``inkling2_mini_projection_shapes`` lists them (a subset).
    for k, n, f32 in ((3072, 2304, False), (3072, 2304, True), (2304, 128, True), (64, 1024, False),
                      (64, 1024, True), (2304, 3072, False), (64, 4608, True), (9216, 2304, False)):
        work.append(("draft_bf16", f"k{k}_n{n}{'_f32' if f32 else ''}", "bf16_projection", {"max_rows": 4096},
                     lambda: None))
    # Integer and BMS records (``export_b12x_p3d_k3``, appended before the live namespaces).
    work += scope["p3d_programs"](("inkling2_mini",), decode_rows, 4096)
    return work


def _required():
    """The family twins ``cuteafd-loader`` ``inkling2_mini::live_twins::section_programs`` names
    across every eligible launch (every non-BMS global and SWA record, ``DECODE_ROWS <= 64``)."""
    out = {f"inkling2_mini_{name}_live" for name in (
        "fast_norm_h2304_bf16", "residual_norm_q1_c5", "residual_norm_q3_c5", "residual_pair_norm_s1",
        "loop_blend_norm_fast_s1", "loop_blend_norm_fast_s3", "loop_blend_norm_fast_s3_bcast",
        "attn_cross_pair_norm", "attn_cross_pair_norm_bcast", "controller_down", "controller_up",
        "attn_in_proj_local", "attn_in_proj_global", "gate_h3072_bf16", "router_e128_k8", "expert_input_quant",
        "clip_local_q_bf16", "clip_local_r_bf16", "clip_global_q_bf16", "clip_global_r_bf16",
        "clip_local_k_bf16", "norm_v_h8_d128_bf16")}
    out |= {f"inkling2_mini_post_attn_conv_{block}_{route}_live" for block in ("start", "cont")
            for route in ("replay", "strided")}
    out |= {f"inkling2_mini_post_mlp_conv_residual_{route}_live" for route in ("replay", "strided")}
    out |= {f"inkling2_mini_attn_prep_{record}_{route}_live" for record in ("local_bf16", "global_fp8", "global_bf16")
            for route in ("replay", "strided")}
    out |= {f"inkling2_mini_kv_pack_{tag}_bf16_v2_live" for tag in INTEGER}
    out |= {f"inkling2_conv_{kind}_h1024_f32_{route}_live" for kind in ("static", "dynamic")
            for route in ("strided", "replay")}
    out |= {f"inkling2_mini_local_attention_decode_{tag}_v2_m64_live" for tag in LOCAL}
    out |= {f"inkling2_mini_global_attention_decode_{tag}_v2_m64_live" for tag in GLOBAL}
    return out


def test_mini_twins_cover_every_program_the_bucketed_graph_launches(mini):
    scope, live = mini
    work = _worklist(scope)
    twins = live.inkling2_mini_live_twins(work)
    by_name = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in twins}
    assert len(by_name) == len(twins), "deduplicated"
    # Exactly the daemon's required family twins: never a prefill or m128 attention, an
    # F32 or stock producer, the h2304 FIR, an F32 or BF16/FP8 KV writer, the wide router,
    # the replay commit, or a BMS writer, reader or seal.
    assert set(by_name) == _required()
    bms = {f"{family}_{suffix}" for family, suffix, *_ in work if "i4m" in suffix}
    assert any("global_attention_decode_i4m" in name for name in bms)
    assert not {f"{name}_live" for name in bms} & set(by_name), "BMS stays exact-row"
    exact = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in work}
    for name, (op, params, factory) in by_name.items():
        base_op, base_params, base_factory = exact[name.removesuffix("_live")]
        assert op == base_op and params == {**base_params, "live_rows": True}, name
        assert json.dumps(params)
        assert factory.keywords["live_rows"] is True and "live_rows" not in base_factory.keywords, name
        assert factory.func is base_factory.func and factory.args == base_factory.args, name
        assert {k: v for k, v in factory.keywords.items() if k != "live_rows"} == base_factory.keywords, name
    # The integer attention keeps the Mini geometry; the 64-row fused glue keeps its capacity.
    integer = by_name["inkling2_mini_global_attention_decode_i8_v2_m64_live"][2]()
    assert integer[1] == (_Geometry(),) and integer[2]["live_rows"] is True and integer[2]["kv_format"] == "i8"
    assert by_name["inkling2_mini_attn_prep_local_bf16_replay_live"][1]["max_rows"] == 64
    # The quantizer is renamed and gains the header.
    quant = by_name["inkling2_mini_expert_input_quant_live"][2]()
    assert quant.name == "inkling2_mini_expert_input_quant_live" and quant.geometry["live_rows"] is True
    assert [o.name for o in quant.operands][-1] == "live_rows_ptr" and quant.compiled[2]["live_rows"] is True
    exact_quant = exact["inkling2_mini_expert_input_quant"][2]()
    assert exact_quant.name == "inkling2_mini_expert_input_quant" and "live_rows" not in exact_quant.geometry
    assert exact_quant.compiled[2]["live_rows"] is False
    assert [o.name for o in exact_quant.operands] == ["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"]


def test_mini_wide_decode_exports_no_attention_twin(mini):
    scope, live = mini
    names = {f"{family}_{suffix}" for family, suffix, *_ in live.inkling2_mini_live_twins(_worklist(scope, 128))}
    assert not any("attention" in name for name in names), "DECODE_ROWS above 64 stays exact-row"


def _context(geometries):
    import live_programs
    return live_programs.LiveExportContext(
        geometries=tuple(geometries), decode_rows=64, prefill_rows=4096, max_context=1 << 18,
        context_split="off", kv_caches={}, dense_families=(), glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context, page_rows=64, args=None,
        props=SimpleNamespace(major=12, minor=0))


def test_mini_shared_twins_are_wo_and_router_logits_only(mini):
    scope, live = mini
    work = _worklist(scope)
    before = len(work)
    live.append_live_work(work, _context(("inkling2_mini",)))
    shared = {f"{family}_{suffix}" for family, suffix, *_ in work[before:] if family == "draft_bf16"}
    assert shared == {"draft_bf16_k3072_n2304_live", "draft_bf16_k2304_n128_f32_live"}
    assert len(work) - before == len(_required()) + 2


def test_mini_twins_are_scoped_idempotent_and_opt_in(mini):
    scope, live = mini
    work = _worklist(scope)
    before = list(work)
    live.append_live_work(work, _context(("inkling2", "glmf")))
    assert work == before, "no Inkling 2 Mini geometry, no twins (never Inkling 2 Small)"
    live.append_live_work(work, _context(("inkling2_mini",)))
    added = len(work) - len(before)
    assert work[:len(before)] == before and added > 0
    live.append_live_work(work, _context(("inkling2_mini",)))
    assert len(work) == len(before) + added, "re-appending adds nothing"
    other = [("inkling2", "router_e384_k8", "router", {"max_rows": 4096}, partial(lambda **kw: kw))]
    assert not live.inkling2_mini_live_twins(other), "only the Inkling 2 Mini family and its FIR"
    import live_programs
    assert "inkling2_mini" in live_programs.available_namespaces()
    cmake_defaults = (ROOT / "native/CMakeLists.txt").read_text().split(
        'set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1].split('"', 1)[0].split(";")
    assert "inkling2_mini" in cmake_defaults, "Inkling 2 Mini qualified (#650): its twins export by default"
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/inkling2_mini.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
