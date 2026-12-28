"""GLM 5.3 Flash's wide decode programs in the coordinator exporter
(python/tools/aot/export_b12x_dsv4_aot.py), listed without SparkInfer or a GPU: the compile
functions are stubs that return their call."""
from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import importlib.util
import json
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python" / "tools" / "aot" / "export_b12x_dsv4_aot.py"
GEOMETRY = types.SimpleNamespace(moe_inter=2048, dense_inter=12288, index_kpool=4, kda_width=8192, hidden=4096,
                                 q_lora_rank=1536, kv_lora_rank=512, heads=64, qk_nope_dim=256, v_head_dim=256)
WIDE_STEMS = {
    "index_producer_m128", "index_producer_c_m128", "index_topk_decode_m128", "mhc_post_pre_m128", "kda_m128",
    "kda_w8_m128", "kda_s16_m128", "kda_w8_s16_m128", "mla_producer_m128", "o_m128", "sparse_mla_decode_m128", "ffn_i2048_m128",
    "ffn_i12288_m128", "kda_commit_m128", "kda_commit_s16_m128", "kda_commit_c_m128", "kda_commit_c_s16_m128",
}


class _Compilers(types.ModuleType):
    """A SparkInfer module whose ``compile_*`` functions return (module, function, args, kwargs)."""

    def __getattr__(self, name):
        if name.startswith("compile_"):
            return lambda *args, **kwargs: (self.__name__.rsplit(".", 1)[-1], name, args, kwargs)
        raise AttributeError(name)


@pytest.fixture()
def exporter(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(EXPORTER.parent), *sys.path])
    for name in ("B12X_COMPILE_DISK_CACHE", "B12X_COMPILE_MEMORY_CACHE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(REVISION="test"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub())
    package = types.ModuleType("b12x.integration.cuteafd")
    for name in ("glmf", "glmf_split", "glm_ffn", "glm_attention", "glm_indexer", "dsv4_mhc", "glm_sparse_mla", "context_split", "qwen4", "qwen4_gdn", "qwen4_attention", "qwen4_index_tail", "qwen_dense", "qwen_dense_fp8", "kimi_mla", "kimi_dsa", "kimi_residual", "pointwise", "mimo_attention", "mimo_ffn", "native_dense"):
        module = _Compilers(f"b12x.integration.cuteafd.{name}")
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    class KimiGeometry(types.SimpleNamespace):
        @property
        def record_bytes(self):
            return 656 if self.kv_cache == "fp8" else 1152
    package.kimi_dsa.KimiDsaGeometry = lambda: types.SimpleNamespace(index_heads=32, index_head_dim=128,
        index_topk=2048, index_norm_eps=1e-5, hidden=7168, q_lora_rank=1536, page_rows=64,
        sparse_mla_row_chunk_size=64)
    package.kimi_mla.KimiMlaGeometry = lambda **kw: KimiGeometry(**kw)
    package.kimi_mla.MlaDraftGeometry = lambda **kw: KimiGeometry(heads=64, **kw)
    package.kimi_mla.CausalMlaDraftGeometry = lambda **kw: KimiGeometry(heads=96, window_size=1024, **kw)
    package.kimi_mla.kimi_context_heads_per_tile = lambda *, rows: 8
    @dataclasses.dataclass(frozen=True)
    class PartialProgram:
        call: tuple
        geometry: dict
    for fn in ("compile_kimi_index_topk_aot", "compile_kimi_context_index_topk_aot"):
        setattr(package.kimi_dsa, fn, lambda *args, _fn=fn, **kw: PartialProgram(
            ("kimi_dsa", _fn, args, kw), {}))
    package.kimi_mla.compile_kimi_mla_partial_aot = lambda *args, **kw: PartialProgram(
        ("kimi_mla", "compile_kimi_mla_partial_aot", args, kw), dict(kw))
    package.glmf.mhc_geometry = lambda g: ("mhc geometry", g)
    package.dsv4_mhc.mhc_post_pre_route = lambda rows: "decode" if rows < 96 else "block_m"
    # The real planner's shape at 32 heads: more splits for fewer rows (188 SMs: s32/s11/s4).
    package.context_split.sparse_mla_partial_split_plan = lambda g, **kw: {
        (170, 1): 32, (170, 8): 8, (170, 64): 1, (188, 1): 32, (188, 8): 11, (188, 64): 4}[(kw["sm_count"], kw["max_rows"])]
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", package)
    spec = importlib.util.spec_from_file_location("export_b12x_dsv4_aot_under_test", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "compile_glmf_head_block_fp8",
        lambda g: ("glmf", "compile_glmf_head_block_fp8", (g,), {}))
    return module


def test_block_fp8_head_keeps_exact_w8a16_wide_route():
    tree = ast.parse(EXPORTER.read_text())
    compiler = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "compile_glmf_head_block_fp8")
    source = ast.get_source_segment(EXPORTER.read_text(), compiler)
    assert 'TmaFp8Gemm(vocab, g.hidden, scales="block", out_dtype=cutlass.Float32)' in source
    assert 'if rows <= Int32(16):' in source
    assert 'self.gemv(x, w_fp8, scale, logits, rows, stream)' in source
    assert 'self.gemm(x, w_fp8, scale, logits, rows, stream)' in source
    assert 'max_rows=4096' in source
    assert 'launch.gemm.key()' in source
    assert 'BlockFp8Projection' not in source
    runtime = (ROOT / "rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/head.rs").read_text()
    single = runtime.split('        if block {', 1)[1].split('        for (first, n)', 1)[0]
    assert 'Scalar::I32(rows as i32)' in single
    assert 'return Ok(());' in single


def test_native_fp8_decode_keeps_one_program_to_128_rows_for_kimi_muse_and_inkling(exporter):
    """Above 64 decode rows these families launch the m128 stage: an m4096 program without one would change a row's
    K order between 64 and 65 rows. The names are the ones the runtimes load for whole and two-GPU layers."""
    stages = {suffix: (params, compile_.args) for suffix, _, params, compile_ in
              exporter.native_attention_wide_decode_programs() + exporter.inkling_native_fp8_programs()}
    kimi = {"n18432_k1536", "n9216_k1536", "n7168_k12288", "n7168_k6144_f32", "n1536_k7168", "n640_k7168",
            "n12288_k7168", "n6144_k7168", "n3072_k7168", "n7168_k6144", "n7168_k3072", "n7168_k3072_f32", "n3584_k7168",
            "n7168_k3584", "n33792_k7168", "n16896_k7168", "n7168_k33792", "n7168_k16896_f32"}
    muse = {"n8192_k8192", "n8192_k4096", "n8192_k4096_f32", "n4096_k8192", "n1024_k8192", "n512_k8192", "n2048_k8192",
            "n8192_k2048", "n8192_k2048_f32"}
    inkling = {f"n{n}_k{k}_f32" for n, k in ((6144, 4608), (3072, 4608), (768, 4608), (384, 4608), (1024, 4608), (512, 4608),
                                             (4608, 6144), (4608, 3072))}
    for name in kimi | muse | inkling:
        shape = name.removesuffix("_f32")
        params, call = stages[f"{shape}_m128{'_f32' if '_f32' in name else ''}"]
        n, k = (int(part[1:]) for part in shape.split("_"))
        assert params == {"max_rows": 128, "decode_rows": 128}
        assert call == (n, k, 128, "f32" if "_f32" in name else "bf16")
    assert not any(suffix.startswith(("n201088", "n100608", "n100480", "n163840", "n202112")) and "_m128" in suffix
                   for suffix in stages), "the heads run in tiles of at most 64 rows"


def test_ml4_context_fc_exports_the_canonical_bf16_projection(exporter, monkeypatch):
    package = sys.modules["b12x.integration.cuteafd"]
    ml4 = _Compilers("b12x.integration.cuteafd.mistral_large4")
    ml4.rope_attention = lambda g: g
    ml4.ML4_DRAFT = types.SimpleNamespace(kv_cache="fp8", window_size=2048)
    ml4.ML4_DRAFT_TP2 = types.SimpleNamespace(kv_cache="fp8", window_size=2048)
    monkeypatch.setattr(package, "mistral_large4", ml4, raising=False)
    monkeypatch.setitem(sys.modules, ml4.__name__, ml4)
    g = types.SimpleNamespace(hidden=6144, index_head_dim=128, index_heads=32,
                              dense_inter=24576, moe_inter=6144, index_norm_eps=1e-5)
    programs = exporter.ml4_programs(g, 64, 4096, 1048576)
    stems = {stem for stem, _, _, _ in programs}
    assert {"draft2_producer_m64", "draft2_attention_m64", "draft2_output_m64"} <= stems
    op, params, build = next((op, params, build) for stem, op, params, build in programs
                            if stem == "draft_context_fc")
    assert op == "bf16_projection"
    assert params == {"width": 30720, "outputs": 6144, "max_rows": 2048}
    assert build() == ("pointwise", "compile_bf16_projection_aot", (), {"width": 30720, "outputs": 6144})
    source = (ROOT / "third_party/sparkinfer/b12x/integration/cuteafd/pointwise.py").read_text()
    canonical = source.split("def compile_bf16_projection_aot(", 1)[1].split("\ndef ", 1)[0]
    assert "max_skinny_rows=0" in canonical
    assert '"exact_row_cap"' in canonical


@pytest.mark.parametrize("intermediates", [(12288, 2048), (6144, 1024)])
@pytest.mark.parametrize("decode_rows,prefill_rows", [(64, 4096), (128, 4096), (64, 64)])
def test_flash_native_stage_catalog_preserves_projection_boundaries(exporter, intermediates, decode_rows, prefill_rows):
    geometry = types.SimpleNamespace(**{**vars(GEOMETRY), "dense_inter": intermediates[0], "moe_inter": intermediates[1]})
    programs = exporter.glmf_stage_programs(geometry, decode_rows, prefill_rows)
    calls = {stem: (op, params, thunk()) for stem, op, params, thunk in programs}
    decode_caps = {decode_rows} | ({64} if decode_rows == 128 else set())
    caps = decode_caps | {prefill_rows}
    assert len(calls) == len(programs)
    existing = []
    for rows in sorted(caps):
        existing.extend([f"kda_core_m{rows}", *[f"{stage}_m{rows}" for stage in ("rank_norm", "absorb", "values")],
                         *[f"swiglu_i{inter}_m{rows}" for inter in sorted(intermediates)]])
    for rows in sorted(caps):
        existing.extend([f"kda_projected_m{rows}", f"absorb_fp8_m{rows}", f"values_fp8_m{rows}"])
    existing.extend(f"index_projected_c_m{rows}" for rows in sorted(caps))
    existing += [f"index_projected_keys_m{rows}" for rows in sorted(caps)]
    shapes = sorted({(1536, 16384), (16384, 4096), (4096, 8192), (8192, 4096),
                     (4096, 1536), (4096, 512),
                     *[(k, n) for inter in intermediates for k, n in ((4096, inter), (inter, 4096))]})
    assert len(calls) == (11 + len(shapes)) * len(caps)
    added = [f"fp8_linear_k{k}_n{n}_m{rows}" for rows in sorted(caps) for k, n in shapes]
    assert list(calls) == existing + added
    for rows in caps:
        for k, n in shapes:
            op, params, call = calls[f"fp8_linear_k{k}_n{n}_m{rows}"]
            assert op == "attention_projection"
            expected_kw = dict(input_features=k, output_features=n, max_rows=rows, decode=rows in decode_caps)
            expected_params = {**expected_kw, **({"decode_gemv_rows": 128} if rows > 64 and rows in decode_caps else {})}
            assert params == expected_params
            assert call == ("glmf_split", "compile_glmf_fp8_linear_aot", (), expected_kw)
    for rows in caps:
        op, params, (module, compiler, args, kwargs) = calls[f"kda_core_m{rows}"]
        assert (op, module, compiler) == ("kda_core", "glmf_split", "compile_glmf_kda_core_aot")
        assert args == (geometry,)
        assert params == kwargs == {"max_rows": rows, "decode": rows in decode_caps}
        for stage in ("rank_norm", "absorb", "values"):
            op, params, (module, compiler, args, kwargs) = calls[f"{stage}_m{rows}"]
            assert op == "attention_stage"
            assert (module, compiler, args) == ("glmf_split", "compile_glmf_stage_aot", (geometry,))
            assert params == kwargs == {"stage": stage, "max_rows": rows}
        op, params, (module, compiler, args, kwargs) = calls[f"kda_projected_m{rows}"]
        assert (op, module, compiler, args) == (
            "kda_core", "glmf_split", "compile_glmf_projected_kda_aot", (geometry,))
        assert params == kwargs == {"max_rows": rows, "decode": rows in decode_caps}
        for stage in ("absorb", "values"):
            op, params, (module, compiler, args, kwargs) = calls[f"{stage}_fp8_m{rows}"]
            assert (op, module, compiler, args) == (
                "attention_stage", "glmf_split", "compile_glmf_fp8_stage_aot", (geometry,))
            assert params == kwargs == {"stage": stage, "max_rows": rows,
                                       "mode": "decode" if rows in decode_caps else "prefill"}
        op, params, (module, compiler, args, kwargs) = calls[f"index_projected_c_m{rows}"]
        assert (op, module, compiler, args) == (
            "index_producer", "glmf_split", "compile_glmf_projected_index_c_aot", (geometry,))
        assert params == kwargs == {"max_rows": rows, "verify_rows": rows if rows in decode_caps else 64}
        op, params, (module, compiler, args, kwargs) = calls[f"index_projected_keys_m{rows}"]
        assert (op, module, compiler, args) == (
            "index_producer", "glmf_split", "compile_glmf_projected_index_keys_aot", (geometry,))
        assert params == kwargs == {"max_rows": rows}
        for inter in intermediates:
            op, params, (_, compiler, args, kwargs) = calls[f"swiglu_i{inter}_m{rows}"]
            assert op == "swiglu_split"
            assert compiler == "compile_glmf_stage_aot" and args == (geometry,)
            assert params == kwargs == {"stage": "swiglu", "max_rows": rows, "inter": inter}


@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("rows", [1, 17, 64, 129, 4096])
@pytest.mark.parametrize("chunked", [0, 12345])
def test_projected_kda_pack_aliases_admitted_body_scratch(heads, rows, chunked):
    fork = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"
    align = lambda n: (n + 1023) // 1024 * 1024
    d = heads * 128
    g = types.SimpleNamespace(kda_width=d, kda_in_width=3*d+256+heads)
    tree = ast.parse((fork / "glmf.py").read_text())
    scratch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kda_scratch_bytes")
    scratch.body = [n for n in scratch.body if not isinstance(n, ast.ImportFrom)]
    scope = {"GLMFGeometry": object, "_align": align}
    exec(compile(ast.Module(body=[scratch], type_ignores=[]), "kda_scratch", "exec"), scope)
    admitted = scope["kda_scratch_bytes"](g, rows, chunked)
    body = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_Kda")
    body = next(n for n in body.body if isinstance(n, ast.FunctionDef) and n.name == "body")
    env = dict(self=types.SimpleNamespace(d=d, p=g.kda_in_width, chunked_bytes=chunked),
               rows=rows, Int64=int, _align=align, _align_i64=align,
               scratch=types.SimpleNamespace(toint=lambda: 0))
    offsets = {"d", "m", "base", "fg_off", "qkv_off", "o_off", "y_off", "qscratch"}
    for assignment in body.body:
        if isinstance(assignment, ast.Assign):
            names = {n.id for target in assignment.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
            if names & offsets:
                exec(compile(ast.Module(body=[assignment], type_ignores=[]), "body_offsets", "exec"), env)
    assert env["qscratch"] == admitted
    intervals = [(0, rows*g.kda_in_width*2), (env["fg_off"], rows*2*d*2),
                 (env["qkv_off"], rows*3*d*2), (env["o_off"], rows*d*2),
                 (env["y_off"], rows*d*2), (env["y_off"]+align(rows*d*2), chunked)]
    assert all(begin + size <= admitted for begin, size in intervals)
    assert all(begin + size <= following for (begin, size), (following, _) in zip(intervals, intervals[1:]))
    shared = ast.parse((fork / "kimi_split.py").read_text())
    core = next(n for n in shared.body if isinstance(n, ast.ClassDef) and n.name == "_ProjectedKdaCore")
    call = next(n for n in core.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    pack_env = dict(env, self=types.SimpleNamespace(p=g.kda_in_width),
                    BFloat16=object, _ptr=lambda dtype, address: address)
    for assignment in call.body:
        if isinstance(assignment, ast.Assign):
            exec(compile(ast.Module(body=[assignment], type_ignores=[]), "pack_offsets", "exec"), pack_env)
    assert pack_env["base"] == 0 and pack_env["fg"] == env["fg_off"]
    compiler = next(n for n in shared.body if isinstance(n, ast.FunctionDef)
                    and n.name == "compile_projected_kda_core_aot")
    allocation = next(n for n in ast.walk(compiler) if isinstance(n, ast.Call)
                      and isinstance(n.func, ast.Name) and n.func.id == "compile_program")
    callback = next(kw.value for kw in allocation.keywords if kw.arg == "scratch")
    builder = dict(scope, g=g, launch=types.SimpleNamespace(core=types.SimpleNamespace(chunked_bytes=chunked)))
    assert eval(compile(ast.Expression(callback), "scratch_metadata", "eval"), builder)["scratch"](rows) == admitted
    assert admitted == (align(rows*g.kda_in_width*2) + align(rows*2*d*2)
                        + align(rows*3*d*2) + 2*align(rows*d*2) + align(chunked))


def test_flash_wide_native_stages_preserve_narrow_catalog(exporter):
    narrow = exporter.glmf_stage_programs(GEOMETRY, 64, 4096)
    wide = exporter.glmf_stage_programs(GEOMETRY, 128, 4096)
    describe = lambda programs: {name: (op, params, thunk()) for name, op, params, thunk in programs}
    narrow, wide = describe(narrow), describe(wide)
    assert len(narrow) == 42 and len(wide) == 63
    assert {name: wide[name] for name in narrow} == narrow
    assert all(name.endswith("_m128") for name in wide.keys() - narrow.keys())
    assert "max(args.decode_rows, args.glmf_wide_decode_rows), args.prefill_rows," in EXPORTER.read_text()


@pytest.mark.parametrize("whole_requested", [False, True])
def test_flash_native_rank_writer_shared_across_head_layouts(exporter, whole_requested):
    whole = GEOMETRY
    half = types.SimpleNamespace(**{**vars(whole), "heads": whole.heads // 2,
                                   "dense_inter": whole.dense_inter // 2,
                                   "moe_inter": whole.moe_inter // 2})
    work = exporter.glmf_stage_worklist("glmf2_stage", half, whole, 128, 4096, whole_requested)
    if whole_requested:
        work += exporter.glmf_stage_worklist("glmf_stage", whole, whole, 128, 4096, True)
    nextn = [(family, suffix, thunk()) for family, suffix, _, _, thunk in work
             if suffix.startswith("nextn_index_")]
    assert nextn == [
        ("glmf_stage", f"nextn_index_m{rows}", ("glmf", "compile_glmf_index_producer_aot",
                                                (whole,), {"max_rows": rows, "compensated_wk": True}))
        for rows in (64, 128)]
    writers = [(family, suffix, thunk()) for family, suffix, _, _, thunk in work
               if suffix.startswith("rank_norm_")]
    assert [(family, suffix) for family, suffix, _ in writers] == [
        ("glmf_stage", f"rank_norm_m{rows}") for rows in (64, 128, 4096)]
    assert all(call[2] == (whole,) for _, _, call in writers)
    assert any(family == "glmf2_stage" and suffix.startswith("absorb_")
               for family, suffix, *_ in work)
    assert len({(family, suffix) for family, suffix, *_ in work}) == len(work)


@pytest.mark.parametrize("geometry,checkpoint,limit", [
    ("flash", "deepseek-ai/DeepSeek-V4-Flash-0731", 1048576),
    ("pro", "deepseek-ai/DeepSeek-V4-Pro-0813", 1048576),
    ("glm", "zai-org/GLM-5.3", 1048576),
    ("glmf", "zai-org/GLM-5.3-Flash", 1048576),
    ("qwen4", "Qwen/Qwen3.8-Flash-Next", 262144),
    ("qwen35", "Qwen/Qwen3.5-9B", 262144),
    ("qwen38", "Qwen/Qwen3.8-27B", 262144),
    ("step5", "stepfun-ai/Step-5-Preview", 1048576),
    ("kimik3", "moonshotai/Kimi-K3", 1048576),
])
def test_checkpoint_extent_table_and_head_splits(exporter, geometry, checkpoint, limit):
    assert exporter.CHECKPOINT_CONTEXTS[geometry] == (checkpoint, limit)
    for name in (geometry, geometry + "2") if not geometry.startswith("qwen") else (geometry,):
        assert exporter.geometry_context(name, 131072) == 131072
        assert exporter.geometry_context(name, 1048576) == limit
        assert exporter.geometry_context(name, 2097152) == limit
    with pytest.raises(ValueError, match="positive"):
        exporter.geometry_context(geometry, 0)


@pytest.mark.parametrize("split", [False, True])
def test_mimo_swa_exports_each_record_without_changing_full_formats(exporter, split):
    make = exporter.mimo_head_split_programs if split else exporter.mimo_programs
    programs = make(GEOMETRY, 64, 4096, 1048576)
    calls = {stem: (params, thunk()[3]) for stem, _, params, thunk in programs}
    assert len(calls) == len(programs)
    for kind, formats in [("full", [("bf16", ""), ("int8", "_kvint8")]),
                          ("swa", [("bf16", ""), ("int8", "_kvint8"), ("fp8", "_kvfp8")])]:
        for mode, rows in [("decode", 64), ("prefill", 4096)]:
            projection = dict(kind=kind, max_rows=rows, fp8_only=mode)
            assert calls[f"{kind}_qkv_projection_m{rows}"] == (projection, projection)
            for fmt, tag in formats:
                reader = dict(kind=kind, route=mode, max_rows=rows, kv=fmt)
                assert calls[f"{kind}_attention{tag}_{mode}_m{rows}"] == (reader, reader)
        for fmt, tag in formats:
            post = dict(kind=kind, max_rows=4096, kv=fmt)
            assert calls[f"{kind}_qkv_post{tag}"] == (post, post)
    assert not any("producer" in stem for stem in calls)
    assert len([stem for stem in calls if "_qkv_" in stem]) == 9
    assert "full_qkv_post_kvfp8" not in calls


def test_qwen_fp8_kv_exports_preserve_bf16_and_weight_variants(exporter):
    programs = exporter.qwen4_programs(GEOMETRY, 64, 4096, 262144)
    calls = {stem: thunk()[3] for stem, _, _, thunk in programs}
    assert len(calls) == len(programs)
    for table, fp8 in (("bf16", False), ("fp8", True)):
        assert calls[f"ple_{table}"] == {"fp8": fp8}
        assert calls[f"ple_{table}_decode"] == {"fp8": fp8, "fixed_decode": True}
    for cap in (64, 128, 4096):
        mode = "prefill" if cap == 4096 else "decode"
        assert calls[f"attn_projection_m{cap}"] == {"max_rows": cap}
        assert calls[f"attn_projection_w8_m{cap}"] == {"max_rows": cap, "fp8_only": mode}
        assert calls[f"sparse_gqa_m{cap}"] == {"max_rows": cap, "route": mode}
        assert calls[f"sparse_gqa_kv_fp8_m{cap}"] == {"max_rows": cap, "kv_format": "fp8", "route": mode}
    for cap in (64, 128):
        assert calls[f"attn_projection_fp8_m{cap}"] == {"max_rows": cap, "fp8": True}
    assert calls["attn_post_c"] == {"max_rows": 4096, "kv_format": "bf16"}
    assert calls["attn_post_c_kv_fp8"] == {"max_rows": 4096, "kv_format": "fp8"}
    assert calls["index_commit"] == {} and calls["index_commit_m128"] == {"replay_rows": 128}
    assert len([stem for stem in calls if stem.startswith(("attn_projection", "attn_post"))]) == 10
    assert not any("attn_producer" in stem for stem in calls)
    assert calls["ple_commit_m128"] == {"replay_rows": 128}
    assert calls["gdn_commit_m128"] == {"replay_rows": 128}
    assert calls["gdn_m128"] == {"max_rows": 128, "decode": True}
    assert calls["index_topk_m128"] == {"max_rows": 128, "max_context": 262144}
    assert calls["attn_o_m128"] == {"max_rows": 128}
    assert calls["gdn_fp8_m128"] == {"max_rows": 128, "fp8": True}
    assert calls["attn_o_fp8_m128"] == {"max_rows": 128, "fp8": True}
    assert calls["gdn_w8_m128"] == {"max_rows": 128, "fp8_only": "decode"}
    assert calls["attn_o_w8_m128"] == {"max_rows": 128, "fp8_only": "decode"}


@pytest.mark.parametrize("name", ["qwen35_9b", "qwen38_27b"])
@pytest.mark.parametrize("norm_dtype", ["torch.float32", "torch.bfloat16"])
@pytest.mark.parametrize("decode_rows,prefill_rows", [(64, 4096), (64, 64)])
def test_dense_qwen_exports_only_native_dense_programs(exporter, name, norm_dtype, decode_rows, prefill_rows):
    geometry = types.SimpleNamespace(**vars(GEOMETRY), name=name)
    programs = exporter.qwen_dense_programs(geometry, decode_rows, prefill_rows, 262144,
                                             norm_dtype=norm_dtype)
    calls = {stem: (op, params, thunk()) for stem, op, params, thunk in programs}
    caps = set((decode_rows, prefill_rows))
    fp8 = {f"{op}_fp8_m{cap}" for cap in caps for op in ("gdn", "attn_projection", "attn_o", "ffn")}
    if name != "qwen38_27b":
        fp8 = set()
    assert len(calls) == len(programs) == 6 + 5 * len(caps) + len(fp8)
    assert set(calls) == {"norm", "add", "gdn_commit", f"attn_projection_m{prefill_rows}",
                         "attn_post", "attn_post_kv_fp8"} | {
        f"{op}_m{cap}" for cap in caps for op in ("gdn", "full_gqa", "attn_o", "ffn")} | {
        f"full_gqa_kv_fp8_m{cap}" for cap in caps} | fp8
    for stem, (op, params, call) in calls.items():
        module, function, args, kwargs = call
        assert args == (geometry,)
        expected_function = {"attn_projection": "projection", "attn_post": "post"}.get(op, op)
        if stem in fp8:
            assert module == "qwen_dense_fp8"
            assert function == f"compile_qwen_dense_{expected_function}_fp8_aot"
            assert params == {**kwargs, "fp8_weights": "only"}
        else:
            assert module == "qwen_dense"
            assert function == f"compile_qwen_dense_{expected_function}_aot"
            assert params == {k: str(v) if k == "norm_dtype" else v for k, v in kwargs.items()}
    assert calls[f"attn_projection_m{prefill_rows}"][2][3] == {"max_rows": prefill_rows}
    assert calls["attn_post"][2][3] == {"max_rows": prefill_rows, "kv_format": "bf16"}
    assert calls["attn_post_kv_fp8"][2][3] == {"max_rows": prefill_rows, "kv_format": "fp8"}
    for cap in caps:
        assert calls[f"gdn_m{cap}"][2][3] == {"max_rows": cap, "norm_dtype": norm_dtype}
        assert calls[f"full_gqa_m{cap}"][2][3] == {"max_rows": cap, "max_splits": 1}
        assert calls[f"full_gqa_kv_fp8_m{cap}"][2][3] == {"max_rows": cap, "kv_format": "fp8", "max_splits": 1}


def test_glm_declared_static_w8a8_exports_decode_and_prefill(exporter):
    for make in (exporter.glm_programs, exporter.glm_head_split_programs):
        programs = make(GEOMETRY, 64, 4096, 1048576)
        calls = {stem: (params, thunk()[3]) for stem, _, params, thunk in programs}
        for rows in (64, 4096):
            params, kwargs = calls[f"ffn_i12288_pt_m{rows}"]
            expected = {"inter": 12288, "max_rows": rows, "fp8_only": "prefill", "tensor_scales": True}
            assert params == kwargs == expected


def test_wide_index_uses_clamped_extent(exporter):
    extent = exporter.geometry_context("glmf", 2097152)
    base = exporter.glmf_programs(GEOMETRY, 64, 4096, extent)
    wide = exporter.glmf_wide_decode_programs(GEOMETRY, 64, 128, extent)
    for _, op, params, thunk in base + wide:
        if op == "index_topk":
            assert params["max_pages"] == 4096
            assert thunk()[3]["max_pages"] == 4096


def test_builds_pass_the_extent_explicitly(exporter):
    cmake = (ROOT / "native/CMakeLists.txt").read_text()
    assert 'set(CUTEAFD_DSV4_MAX_CONTEXT "1048576" CACHE STRING' in cmake
    assert exporter.DEFAULT_MAX_CONTEXT == 1048576
    for mode, entry in (("RELEASE", "build.sh"), ("WIP", "wip.sh")):
        variable = f'CUTEAFD_{mode}_DSV4_MAX_CONTEXT'
        assert f'-DCUTEAFD_DSV4_MAX_CONTEXT="${{{variable}:-1048576}}"' in (
            ROOT / f'scripts/build/build-{mode.lower()}-artifacts.sh').read_text()
        assert f'-e "{variable}=${{{variable}:-1048576}}"' in (ROOT / entry).read_text()
    source = EXPORTER.read_text()
    assert '"max_context": args.max_context' in source
    assert 'manifest["family_capacities"][family] = {"max_context": extent}' in source
    assert 'make(g, args.decode_rows, args.prefill_rows, extent)' in source


def test_the_wide_programs_are_new_m128_stems(exporter):
    base = exporter.glmf_programs(GEOMETRY, 64, 4096, 131072)
    wide = exporter.glmf_wide_decode_programs(GEOMETRY, 64, 128, 131072)
    stems = [stem for stem, *_ in wide]
    assert len(stems) == len(set(stems)) and set(stems) == WIDE_STEMS
    assert not set(stems) & {stem for stem, *_ in base}, "an existing stem would change"
    # The 64-row decode programs they widen are all in the base list.
    assert {stem.replace("_m128", "_m64") for stem in stems if not stem.startswith("kda_commit")} \
        <= {stem for stem, *_ in base}
    for stem, op, params, thunk in wide:
        module, function, args, kwargs = thunk()
        assert args == (("mhc geometry", GEOMETRY) if module == "dsv4_mhc" else GEOMETRY,), stem
        if stem.startswith("kda_commit"):
            # Capacity rows stay the prefill rows' (no scratch); the records hold 128 rows.
            assert op == "kda_commit" and "max_rows" not in params and params["replay_rows"] == 128
            assert kwargs["replay_rows"] == 128 and kwargs["state_dtype"] == ("bfloat16" if "_s16" in stem else "float32")
            assert function == ("compile_glmf_kda_commit_c_aot" if stem.startswith("kda_commit_c")
                                else "compile_glmf_kda_commit_aot")
        else:
            assert params["max_rows"] == 128 and kwargs["max_rows"] == 128, stem


def test_the_wide_programs_keep_the_decode_routes(exporter):
    calls = {stem: thunk() for stem, _, _, thunk in exporter.glmf_wide_decode_programs(GEOMETRY, 64, 128, 131072)}
    kwargs = {stem: call[3] for stem, call in calls.items()}
    assert kwargs["kda_m128"] == {"max_rows": 128, "fp8": True, "seq_ctas": 8, "decode_tiles": True}
    assert kwargs["kda_w8_m128"] == {"max_rows": 128, "fp8_only": "decode"}
    assert kwargs["kda_s16_m128"] == {"max_rows": 128, "fp8": True, "state_dtype": "bfloat16",
                                      "state_rounding": "window", "seq_ctas": 8, "decode_tiles": True}
    assert kwargs["mhc_post_pre_m128"] == {"max_rows": 128, "route": "decode",
                                            "wide_partials_per_cta": 25, "wide_min_rows": 64}
    # Wide execution shares the m64 numerical recipe domain.
    assert kwargs["sparse_mla_decode_m128"] == {"route": "decode", "max_rows": 128, "name": "glmf_sparse_mla",
                                                "fp32_partials": True, "plan_capacity_rows": 64, "sm_count": None}
    mla = next(thunk for stem, _, _, thunk in exporter.glmf_wide_decode_programs(
        GEOMETRY, 64, 128, 131072) if stem == "sparse_mla_decode_m128")
    for sms in (170, 188):
        planned = mla(sm_count=sms)[3]
        assert planned == {**kwargs["sparse_mla_decode_m128"], "sm_count": sms}
    assert kwargs["index_topk_decode_m128"] == {"max_rows": 128, "max_pages": 512, "mode": "decode"}
    assert kwargs["index_producer_c_m128"] == {"max_rows": 128, "verify_rows": 128}
    for stem in ("mla_producer_m128", "o_m128"):
        assert kwargs[stem] == {"max_rows": 128, "fp8_only": "decode"}
    assert kwargs["ffn_i2048_m128"] == {"inter": 2048, "max_rows": 128, "fp8_only": "decode"}
    assert kwargs["ffn_i12288_m128"] == {"inter": 12288, "max_rows": 128, "fp8_only": "decode"}


def test_glmf_decode_partial_fusion_is_opt_in_and_prefill_unchanged(exporter):
    groups = {"glmf": exporter.glmf_programs(GEOMETRY, 64, 4096, 1048576)
              + exporter.glmf_wide_decode_programs(GEOMETRY, 64, 128, 1048576),
              "glmf2": exporter.glmf_head_split_programs(GEOMETRY, 64, 4096, 1048576)}
    changed = set()
    for prefix, programs in groups.items():
        for stem, op, params, thunk in programs:
            if op != "mhc_post_pre":
                continue
            kwargs = thunk()[3]
            if stem in ("mhc_post_pre_m64", "mhc_post_pre_m128"):
                assert params["wide_partials_per_cta"] == kwargs["wide_partials_per_cta"] == 25
                assert params["wide_min_rows"] == kwargs["wide_min_rows"] == 64
                changed.add(f"{prefix}_{stem}")
            else:
                assert "wide_partials_per_cta" not in params
                assert "wide_partials_per_cta" not in kwargs
    assert changed == {"glmf_mhc_post_pre_m64", "glmf_mhc_post_pre_m128"}


@pytest.mark.parametrize("hidden,index_topk", [(4096, 512), (7168, 1024)])
@pytest.mark.parametrize("decode_rows,prefill_rows", [(64, 4096), (64, 2752)])
def test_dsv4_prefill_mhc_post_pre_takes_the_glmf_tf32_route(exporter, monkeypatch, hidden, index_topk,
                                                             decode_rows, prefill_rows):
    # V4 Flash (4096) and Pro (7168) share programs(): prefill fused mHC takes GLM Flash's TF32
    # route at the same ABI; decode keeps the capacity's prepared route, unchanged.
    package = sys.modules["b12x.integration.cuteafd"]
    for name in ("dsv4_compressor", "dsv4_ffn", "weights", "dsv4_indexer", "dsv4_producer", "dsv4_sparse_mla",
                 "dsv4_wo"):
        module = _Compilers(f"b12x.integration.cuteafd.{name}")
        monkeypatch.setattr(package, name, module, raising=False)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    g = types.SimpleNamespace(hidden=hidden, index_topk=index_topk)
    programs = exporter.programs(g, decode_rows, prefill_rows, 1048576)
    fused = {stem: (params, thunk()) for stem, op, params, thunk in programs if op == "mhc_post_pre"}
    assert set(fused) == {f"mhc_post_pre_m{decode_rows}", f"mhc_post_pre_m{prefill_rows}"}
    params, call = fused[f"mhc_post_pre_m{prefill_rows}"]
    assert params == {"max_rows": prefill_rows, "route": "tf32"}
    assert call == ("dsv4_mhc", "compile_dsv4_mhc_post_pre_aot", (g,), {"max_rows": prefill_rows, "route": "tf32"})
    params, call = fused[f"mhc_post_pre_m{decode_rows}"]
    assert params == {"max_rows": decode_rows}
    assert call == ("dsv4_mhc", "compile_dsv4_mhc_post_pre_aot", (g,), {"max_rows": decode_rows})
    glmf = {stem: params for stem, op, params, _ in exporter.glmf_programs(GEOMETRY, decode_rows, prefill_rows, 1048576)
            if op == "mhc_post_pre"}
    assert glmf[f"mhc_post_pre_m{prefill_rows}"]["route"] == fused[f"mhc_post_pre_m{prefill_rows}"][0]["route"]
    # The standalone pre and post (layer 0's pre, the last layer's post) are unchanged.
    standalone = {stem: thunk() for stem, op, _, thunk in programs if op in ("mhc_pre", "mhc_post")}
    assert standalone == {"mhc_pre": ("dsv4_mhc", "compile_dsv4_mhc_pre_aot", (g,), {}),
                          "mhc_post": ("dsv4_mhc", "compile_dsv4_mhc_post_aot", (g,), {})}
    # Head splits keep the whole model's mHC programs.
    split = exporter.head_split_programs(g, decode_rows, prefill_rows, 1048576)
    assert split and not any(op.startswith("mhc") for _, op, _, _ in split)


def test_only_five_bf16_decode_stems_use_parallel_tiled_kda(exporter):
    groups = {
        "glmf": exporter.glmf_programs(GEOMETRY, 64, 4096, 1048576)
                + exporter.glmf_wide_decode_programs(GEOMETRY, 64, 128, 1048576),
        "glmf2": exporter.glmf_head_split_programs(GEOMETRY, 64, 4096, 1048576),
    }
    qualified = {"glmf_kda_m64", "glmf_kda_m128", "glmf_kda_s16_m64",
                 "glmf_kda_s16_m128", "glmf2_kda_m64"}
    changed = set()
    for prefix, programs in groups.items():
        for stem, _, params, thunk in programs:
            kwargs = thunk()[3]
            name = f"{prefix}_{stem}"
            for key in ("seq_ctas", "decode_tiles"):
                assert (key in params) == (key in kwargs), name
            if name in qualified:
                assert params["seq_ctas"] == kwargs["seq_ctas"] == 8, name
                assert params["decode_tiles"] is kwargs["decode_tiles"] is True, name
                changed.add(name)
            else:
                assert "seq_ctas" not in kwargs and "decode_tiles" not in kwargs, name
    assert changed == qualified


def test_no_wide_programs_unless_wider_than_the_decode_programs(exporter):
    for decode_rows, wide_rows in ((64, 0), (64, 64), (128, 128), (128, 64)):
        assert exporter.glmf_wide_decode_programs(GEOMETRY, decode_rows, wide_rows, 131072) == []


def test_the_head_split_takes_no_wide_program(exporter):
    stems = [stem for stem, *_ in exporter.glmf_head_split_programs(GEOMETRY, 64, 4096, 131072)]
    assert stems and not any("m128" in stem for stem in stems)


def test_build_stamp_tracks_build_kind_and_wide_decode_rows(tmp_path):
    """Configure the real module without CUDA; both inputs invalidate its stamp."""
    source = tmp_path / "source"
    source.mkdir()
    module = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    (source / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(stamp_contract NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_ENABLE_GLMF_AOT ON)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_DSV4_DECODE_ROWS 64)
set(CUTEAFD_DSV4_PREFILL_ROWS 4096)
set(CUTEAFD_DSV4_MAX_CONTEXT 1048576)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{module}")
""")
    build = tmp_path / "build"
    stamps = {}
    for kind in ("development", "release"):
        for rows in (128, 0):
            result = subprocess.run(
                ["cmake", "-S", str(source), "-B", str(build),
                 f"-DCUTEAFD_BUILD_KIND={kind}", f"-DCUTEAFD_GLMF_WIDE_DECODE_ROWS={rows}"],
                capture_output=True, text=True, timeout=120,
            )
            assert result.returncode == 0, result.stdout + result.stderr
            stamp = (build / "dsv4_programs.stamp").read_text()
            identity, arguments = stamp.strip().split("|", 1)
            assert identity == kind
            argv = arguments.split(";")
            assert argv[argv.index("--glmf-wide-decode-rows") + 1] == str(rows)
            assert argv[argv.index("--geometry") + 1].startswith("glmf,glmf2,")
            stamps[kind, rows] = stamp
    assert len(set(stamps.values())) == 4


@pytest.mark.parametrize("family,heads,index_topk,pool,record_bytes", [
    ("glm", 64, 2048, 1, 656), ("glmf", 64, 2048, 4, 528),
    ("flash", 64, 512, 4, 584), ("pro", 128, 1024, 4, 584),
])
def test_context_split_opt_in_geometry(exporter, family, heads, index_topk, pool, record_bytes):
    g = types.SimpleNamespace(heads=heads, index_topk=index_topk, record_bytes=record_bytes,
                              page_rows=64, kv_page_bytes=record_bytes*64)
    if family == "glmf":
        g.index_kpool = pool
    if family in ("flash", "pro"):
        g.o_groups = 8
    work = exporter.context_split_programs(g, 64, 1048576)
    calls = {stem: (params, thunk()) for stem, _, params, thunk in work}
    assert len(calls) == len(work)
    assert calls["dsa_candidate_merge"][1][3]["topk"] == (index_topk//pool if family=="glmf" else index_topk)
    assert calls["lse_combine2"][1][3] == {"heads":heads//2,"has_sink":family in ("flash","pro")}
    assert calls["scored_index_topk_decode_m64"][1][3]["max_pages"] == 1048576//pool//64
    # One variant per split count across (SM count, row cap); each records what it serves.
    for begin in (0,heads//2):
        variants = {stem for stem in calls if stem.startswith(f"sparse_mla_partial_h{begin}_s")}
        assert variants == {f"sparse_mla_partial_h{begin}_s{s}_m64" for s in (1, 4, 8, 11, 32)}
        for splits, caps in ((1, {"170": [64]}), (4, {"188": [64]}), (8, {"170": [8]}), (11, {"188": [8]}),
                             (32, {"170": [1], "188": [1]})):
            params, call = calls[f"sparse_mla_partial_h{begin}_s{splits}_m64"]
            assert call[3] == {"max_rows":64,"head_begin":begin,"head_count":heads//2,"num_splits":splits}
            assert params["row_caps"] == caps
            assert params["device_sm_counts"] == sorted(int(sm) for sm in caps)
    layouts = {stem: call[3]["page_bytes"] for stem, (_, call) in calls.items() if "gather" in stem}
    assert layouts["paged_staging_gather_index"] == 8448
    if family in ("flash","pro"):
        assert layouts["paged_staging_gather_c4"] == 37440
        assert layouts["paged_staging_gather_swa"] == 149760
    else:
        assert layouts["paged_staging_gather_kv"] == record_bytes*64
    # GLM Flash alone: one GPU's selection over its own units (glmf_index_expand_owned).
    assert ("index_expand_owned" in calls) == (family == "glmf")
    if family == "glmf":
        assert calls["index_expand_owned"][1][:2] == ("glmf", "compile_glmf_index_expand_owned_aot")


@pytest.mark.parametrize("name", ["flash", "pro", "glm", "glmf", "kimik3"])
def test_context_only_dispatches_native_geometry_without_other_programs(exporter, name):
    tree = ast.parse(EXPORTER.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    validation = next(node for node in main.body if isinstance(node, ast.If)
                      and any(isinstance(child, ast.Constant) and isinstance(child.value, str)
                              and child.value.startswith("--context-split-only takes") for child in ast.walk(node)))
    dispatch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                    and ast.unparse(node.test) == "args.context_split_only"
                    and any(isinstance(child, ast.Name) and child.id == "family_work" for child in ast.walk(node)))
    geometry = types.SimpleNamespace(heads=64, index_topk=2048, record_bytes=656,
                                     page_rows=64, kv_page_bytes=656*64, index_kpool=4, o_groups=8)
    def unexpected(*args):
        pytest.fail("context-only mode must not enumerate ordinary KDA/MLA programs")
    scope = {"args": types.SimpleNamespace(context_split_only=True, decode_rows=64, prefill_rows=4096),
             "name": name, "geometries": [name], "g": geometry, "extent": 1048576,
             "make": unexpected, "kimi_context_programs": exporter.kimi_context_programs,
             "context_split_programs": exporter.context_split_programs}
    exec(compile(ast.Module(body=[validation, dispatch], type_ignores=[]), str(EXPORTER), "exec"), scope)
    expected = (exporter.kimi_context_programs(64, 1048576) if name == "kimik3" else
                exporter.context_split_programs(geometry, 64, 1048576))
    assert [item[:3] for item in scope["family_work"]] == [item[:3] for item in expected]
    if name == "kimik3":
        assert len(scope["family_work"]) == 11
    scope["geometries"] = ["qwen4"]
    with pytest.raises(SystemExit, match="--context-split-only takes"):
        exec(compile(ast.Module(body=[validation], type_ignores=[]), str(EXPORTER), "exec"), scope)


def test_context_split_programs_append_after_every_other_program_when_switched_on():
    """CUTEAFD_CONTEXT_SPLIT_AOT (default OFF) reaches the exporter; ON appends the primitives after
    the glmf wide programs so no existing stem or table index moves, ONLY exports nothing else."""
    cmake = (ROOT / "native" / "CMakeLists.txt").read_text()
    assert 'set(CUTEAFD_CONTEXT_SPLIT_AOT "OFF" CACHE STRING' in cmake
    programs = (ROOT / "native" / "cmake" / "shared" / "dsv4_programs.cmake").read_text()
    assert '--context-split "${context_split_aot}"' in programs
    source = EXPORTER.read_text()
    assert 'parser.add_argument("--context-split", choices=("off", "on", "only"), default="off",' in source
    wide = source.index("glmf_wide_decode_programs(GLM53_FLASH, args.decode_rows,")
    appended = source.index('if args.context_split == "on":')
    assert appended > wide, "context-split programs must come after every existing program"
    assert 'context_split_programs(\n                bases[name], args.decode_rows, geometry_context(name, args.max_context))' in source
    # glmf2's compact commit (context keeps the compact index cache on two GPUs) comes last too.
    assert source.index('work.append(("glmf2", "kda_commit_c", "kda_commit"') > appended


def test_glmf_w8_state_is_orthogonal_and_canonical(exporter):
    programs = exporter.glmf_programs(GEOMETRY, 64, 4096, 131072)
    programs += exporter.glmf_wide_decode_programs(GEOMETRY, 64, 128, 131072)
    calls = {stem: (params, thunk()[3]) for stem, _, params, thunk in programs}
    for cap, mode in ((64, "decode"), (128, "decode"), (4096, "prefill")):
        params, kw = calls[f"kda_w8_s16_m{cap}"]
        expected = {"max_rows": cap, "fp8_only": mode, "state_dtype": "bfloat16", "state_rounding": "window"}
        expected_params = {**expected, **({"decode_gemv_rows": 128} if cap == 128 else {})}
        assert params == expected_params
        assert kw == expected
        # Decode and prefill differ only in their row capacity: one canonical FP8 route per
        # load covers the whole decode range, so no recipe key selects a second one.
        assert "decode_recipe" not in params
    assert calls["kda_w8_s16t_m4096"][1]["state_rounding"] == "tile"


@pytest.mark.parametrize("decode_rows,prefill_rows", [(64, 4096), (64, 64)])
def test_kimi_kda_exports_share_glmf_program_and_native_tp2_abi(exporter, decode_rows, prefill_rows):
    programs = exporter.kimi_kda_programs(GEOMETRY, decode_rows, prefill_rows, 1048576)
    kda = [p for p in programs if p[1] in ("kda", "kda_commit")]
    calls = {stem: (op, params, thunk()) for stem, op, params, thunk in kda}
    decode_caps = {decode_rows, 128} if decode_rows < 128 else {decode_rows}
    all_rows = decode_caps | {prefill_rows}
    assert len(calls) == len(kda) == len(decode_caps) + len(all_rows)
    for stem, (op, params, call) in calls.items():
        module, function, args, kwargs = call
        assert module == "glmf" and args == (GEOMETRY,)
        assert function == f"compile_glmf_{op}_aot"
        assert params == kwargs
        if op == "kda":
            assert kwargs["output_kind"] == "norm"
            assert kwargs["decode"] == (kwargs["max_rows"] in decode_caps)
            # The wide route is a prefill route; decode programs keep their shape.
            assert kwargs["bf16_wide"] == (kwargs["max_rows"] not in decode_caps)
        else:
            assert kwargs == ({} if stem == "kda_commit" else {"replay_rows": 128})
    # KDA reuses the identical shared-FFN down projection, without a second export.
    output = [p for p in programs if p[0] == "ffn_down_i6144"]
    assert len(output) == 1
    _, op, params, thunk = output[0]
    assert op == "bf16_projection" and params == {"width": 6144, "outputs": 7168, "wide": True}
    assert thunk() == ("pointwise", "compile_bf16_projection_aot", (), params)


@pytest.mark.parametrize("decode_rows,prefill_rows", [(64, 4096), (64, 64)])
def test_kimi_nope_mla_exports_both_head_layouts_and_all_modes(exporter, decode_rows, prefill_rows):
    programs = exporter.kimi_kda_programs(GEOMETRY, decode_rows, prefill_rows, 1048576)
    calls = {stem: (op, params, thunk()) for stem, op, params, thunk in programs
             if op in ("mla_output", "dense_mla", "mla_stock_qkv", "mla_stock_query", "mla_packed_rank_norm")}
    decode_caps = {decode_rows, 128} if decode_rows < 128 else {decode_rows}
    all_rows = decode_caps | {prefill_rows}
    assert len([p for p in programs if p[1].startswith("mla_draft_")]) == 14
    assert len(calls) == 5 * len(all_rows) + 8 * len(decode_caps) + 6
    assert not any("mla_producer" in stem for stem in calls)
    for rows in all_rows:
        assert calls[f"mla_stock_qkv_m{rows}"][2][3] == {"max_rows": rows}
        for heads in (48, 96):
            assert calls[f"mla_stock_query_h{heads}_m{rows}"][2][3] == {"max_rows": rows, "heads": heads}
    for cache, cs in (("bf16", ""), ("fp8", "_fp8")):
        op, params, (module, fn, args, kwargs) = calls[f"mla_packed_rank_norm{cs}_m4096"]
        assert (op, module, fn) == ("mla_packed_rank_norm", "kimi_mla", "compile_kimi_mla_packed_rank_norm_aot")
        assert vars(args[0]) == {"kv_cache": cache, "norm_eps": 1e-6}
        assert kwargs == {"max_rows": 4096}
        assert params == {"max_rows": 4096, "kv_cache": cache, "norm_eps": 1e-6}
    for heads in (48, 96):
        suffix = "" if heads == 48 else "_h96"
        for cache in ("bf16", "fp8"):
            cs = "" if cache == "bf16" else "_fp8"
            for rows in all_rows:
                if cache == "bf16":
                    op, params, (module, fn, args, kwargs) = calls[f"mla_output{suffix}_m{rows}"]
                    assert fn == "compile_kimi_mla_output_aot"
                    assert params == {"max_rows": rows, "heads": heads}
            modes = [(mode, r) for r in sorted(decode_caps) for mode in ("decode", "verify")]
            modes.append(("extend", prefill_rows))
            for mode, rows in modes:
                op, params, (module, fn, args, kwargs) = calls[f"dense_mla_{mode}{suffix}{cs}_m{rows}"]
                assert op == "dense_mla" and module == "kimi_mla" and fn == "compile_kimi_dense_mla_aot"
                assert vars(args[0]) == {"heads": heads, "kv_cache": cache}
                assert kwargs == {"max_rows": rows, "max_context": 1048576, "mode": mode}
                assert params == {"mode": mode, "max_rows": rows, "heads": heads, "kv_cache": cache}


@pytest.mark.parametrize("decode_rows,prefill_rows", [(64, 4096), (128, 2048)])
def test_kimi_k31_exports_native_dsa_and_causal_draft_without_changing_k3(exporter, decode_rows, prefill_rows):
    programs = exporter.kimi_k31_programs(GEOMETRY, decode_rows, prefill_rows, 1048576)
    catalog = {stem: (op, params, build) for stem, op, params, build in programs}
    assert len(catalog) == len(programs)
    assert not any("dense_mla" in stem for stem in catalog)
    draft_stems = {stem for stem in catalog if "draft" in stem}
    assert draft_stems == ({stem for stem, *_ in exporter.causal_mla_draft_programs(64, 1048576)} |
        {stem for stem, *_ in exporter.mla_draft_fp8_weight_programs(64, causal=True)})
    assert all("causal" in stem and stem.endswith("_m64") for stem in draft_stems)
    assert {"kda_commit", "lse_combine2", "dsa_candidate_merge"} <= catalog.keys()
    for suffix, row_bytes in [("", 1152), ("_fp8", 656)]:
        module, function, args, kwargs = catalog[f"paged_staging_gather{suffix}"][2]()
        assert (module, function, args) == ("context_split", "compile_paged_staging_gather_aot", ())
        assert kwargs == {"row_bytes": row_bytes, "page_rows": 64}
    for rows, mode in [(decode_rows, "decode"), (prefill_rows, "prefill")]:
        module, function, args, kwargs = catalog[f"index_producer_m{rows}"][2]()
        assert (module, function, kwargs) == ("kimi_dsa", "compile_kimi_index_producer_aot", {"max_rows": rows})
        assert args[0].index_norm_eps == 1e-5
        for stem, function in [("index_topk", "compile_kimi_index_topk_aot"),
                               ("scored_index_topk", "compile_kimi_context_index_topk_aot")]:
            selected = catalog[f"{stem}_{mode}_m{rows}"][2]()
            module, actual, args, kwargs = selected.call
            assert (module, actual) == ("kimi_dsa", function)
            assert kwargs == {"max_rows": rows, "max_pages": 16384, "mode": mode}
            assert selected.geometry == kwargs
        for heads in (48, 96):
            suffix = "" if heads == 48 else "_h96"
            for cache in ("bf16", "fp8"):
                cache_suffix = "" if cache == "bf16" else "_fp8"
                for stem in (f"sparse_mla{suffix}{cache_suffix}_m{rows}",):
                    module, function, args, kwargs = catalog[stem][2]()
                    assert args[0].norm_eps == 1e-5
                    assert (args[0].heads, args[0].kv_cache, kwargs["max_rows"]) == (heads, cache, rows)
                    if stem.startswith("sparse_mla"):
                        assert kwargs["row_chunk_size"] == 64
                if heads == 96:
                    for begin in (0, 48):
                        module, function, args, kwargs = catalog[f"sparse_mla_partial{cache_suffix}_h{begin}_m{rows}"][2]()
                        assert (module, function) == ("kimi_dsa", "compile_kimi_sparse_mla_partial_aot")
                        assert args[0].norm_eps == 1e-5
                        assert kwargs == {"max_rows": rows, "head_begin": begin, "row_chunk_size": 64}
    for cache, suffix in (("bf16", ""), ("fp8", "_fp8")):
        op, params, build = catalog[f"mla_packed_rank_norm{suffix}_m4096"]
        assert op == "mla_packed_rank_norm"
        assert vars(build()[2][0]) == {"norm_eps": 1e-5, "kv_cache": cache}
        assert params == {"max_rows": 4096, "norm_eps": 1e-5, "kv_cache": cache}
    assert not any("mla_stock_" in stem or "mla_producer" in stem for stem in catalog)


def test_kimi_k31_shared_programs_keep_one_existing_runtime_namespace(exporter):
    shared = exporter.kimi_shared_programs()
    k3 = exporter.kimi_kda_programs(GEOMETRY, 64, 4096, 1048576)
    k31 = exporter.kimi_k31_programs(GEOMETRY, 64, 4096, 1048576)
    shared_names = {stem for stem, *_ in shared}
    assert shared_names <= {stem for stem, *_ in k3}
    assert shared_names.isdisjoint(stem for stem, *_ in k31)
    assert {"rmsnorm_h7168", "latent_down", "router_scores", "expert_input_quant"} <= shared_names
    source = EXPORTER.read_text()
    assert '"kimik31" in geometries and not args.context_split_only and "kimik3" not in geometries' in source
    assert 'work += [("kimik3", *item) for item in kimi_shared_programs() +' in source
    assert 'stock_projection_programs(args.decode_rows, args.prefill_rows)' in source


def test_kimi_context_exports_native_partial_ranges_and_shared_primitives(exporter, monkeypatch):
    package = sys.modules["b12x.integration.cuteafd"]
    programs = exporter.kimi_context_programs(64, 1048576)
    assert len(programs) == 11
    for stem, op, params, thunk in programs:
        result = thunk()
        module, fn, args, kw = result.call if op == "mla_partial" else result
        if op == "mla_partial":
            assert result.geometry["context_heads_per_tile"] == [8] * 64
            assert result.geometry["heads_per_tile"] == params["heads_per_tile"]
            assert f'_t{params["heads_per_tile"]}_' in stem
            assert params["heads_per_tile"] in (8, 16)
            assert module == "kimi_mla" and fn == "compile_kimi_mla_partial_aot"
            assert kw == {k: v for k, v in params.items() if k != "kv_cache"}
            assert args[0].kv_cache == params["kv_cache"]
            assert params["head_begin"] in (0, 48) and params["head_count"] == 48
            assert params["num_splits"] == 16
            assert params["device_splits"] is True
            assert params["per_row_splits"] is True
            assert result.geometry["per_row_splits"] is True
        else:
            assert module == "context_split"
            assert fn == f"compile_{op}_aot"
            assert kw == params
    catalog = {stem for stem, *_ in exporter.kimi_kda_programs(GEOMETRY, 64, 4096, 1048576)}
    assert {stem for stem, *_ in programs} <= catalog


@pytest.mark.parametrize("cap", [64, 128])
def test_kimi_context_integer_base_exports_constant_t8_both_objects(exporter, cap):
    programs = exporter.kimi_context_kv_variants(cap, 1048576, ("i8", "i8:i8", "i4", "i4:i8"), gather=False)
    assert len(programs) == 16
    for stem, op, params, thunk in programs:
        result = thunk()
        assert result.geometry["context_heads_per_tile"] == [8] * cap
        assert params["per_row_splits"] is True
        assert result.geometry["per_row_splits"] is True
        assert result.geometry["heads_per_tile"] == params["heads_per_tile"]
        assert f'_t{params["heads_per_tile"]}_' in stem
    assert {params["heads_per_tile"] for _, _, params, _ in programs} == {8, 16}


@pytest.mark.parametrize("cap", [64, 128])
@pytest.mark.parametrize("policy", [lambda *, rows: 8 if rows < 4 else 16, lambda *, rows: 16])
def test_kimi_context_base_producers_reject_nonconstant_t8(exporter, monkeypatch, cap, policy):
    package = sys.modules["b12x.integration.cuteafd"]
    monkeypatch.setattr(package.kimi_mla, "kimi_context_heads_per_tile", policy)
    with pytest.raises(ValueError, match="constant t8"):
        exporter.kimi_context_programs(cap, 1048576)
    with pytest.raises(ValueError, match="constant t8"):
        exporter.kimi_context_kv_variants(cap, 1048576, ("i8", "i8:i8", "i4", "i4:i8"))


def test_causal_mla_drafter_export_keeps_native_geometry_and_separate_names(exporter):
    programs = exporter.causal_mla_draft_programs(64, 1048576)
    assert len(programs) == 5
    for stem, op, params, build in programs:
        module, function, args, kwargs = build()
        assert module == "kimi_mla" and function == f"compile_{op}_aot"
        assert args[0].heads == 96 and args[0].window_size == 1024
        assert kwargs["max_rows"] == 64
        if op == "mla_draft_attention":
            assert params["is_causal"] and params["window_size"] == 1024
            assert kwargs["max_context"] == 1048576
        assert stem.startswith("mla_draft_") and "causal" in stem
    target = types.SimpleNamespace(index_heads=32)
    catalog = {stem for stem, *_ in exporter.kimi_k31_programs(target,64,4096,1048576)}
    assert {stem for stem, *_ in programs} <= catalog
    legacy = {stem for stem, *_ in exporter.mla_draft_programs(64,1048576)}
    assert not legacy.intersection(stem for stem, *_ in programs)


@pytest.mark.parametrize("causal", [False, True])
def test_mla_fp8_weight_exports_are_additive_and_cache_independent(exporter, causal):
    wrappers = exporter.mla_draft_fp8_weight_programs(64, causal=causal)
    assert len(wrappers) == 3 and len({stem for stem, *_ in wrappers}) == 3
    for stem, op, params, build in wrappers:
        module, function, args, kwargs = build()
        assert module == "kimi_mla" and function == f"compile_{op}_aot"
        assert args[0].heads == (96 if causal else 64)
        assert kwargs == {"max_rows": 64}
        assert "fp8_weights" in stem
        if "producer" in stem:
            assert args[0].kv_cache == params["kv_cache"]
    if not causal:
        assert not {stem for stem, *_ in wrappers}.intersection(
            stem for stem, *_ in exporter.mla_draft_programs(64, 1048576))


@pytest.mark.parametrize("namespace", ["kimik3"])
def test_shared_mla_drafter_requested_names_exist_in_family_catalog(exporter, namespace):
    ffi = (ROOT / "rust/crates/cuteafd-ffi/src/shared/mla_draft.rs").read_text()
    implementation = ffi.split("impl<'a> MlaDraft<'a> {", 1)[1]
    load = implementation.split("fn load_precision(", 1)[1].split("pub fn cache_format(", 1)[0]
    requested = re.findall(r'programs\.program\(&format!\("([^"]+)"', load)
    assert len(requested) == 3
    catalog = {f"{namespace}_{stem}" for stem, *_ in
               exporter.kimi_kda_programs(GEOMETRY, 64, 4096, 1048576)}
    for weight_tag in ("", "_fp8_weights"):
        for window in ("full", "w4096"):
            names = {name.replace("{namespace}", namespace).replace("{weight_tag}", weight_tag)
                         .replace("{geometry}", "").replace("{}", window).replace("{cache}", "_fp8")
                     for name in requested}
            assert names <= catalog, sorted(names - catalog)
            assert all(name.startswith(namespace + "_") for name in names)
    from daemon_sources import family_dir, shared_dir
    kimi = family_dir(ROOT, "kimi_k3")
    startup = (kimi / "startup.rs").read_text()
    admission = (kimi / "admission.rs").read_text()
    dflash2 = (shared_dir(ROOT) / "speculation/dflash_dflash2.rs").read_text()
    assert "MlaDraft::load_fp8_weights(programs, namespace, window, cache)" in startup
    assert "MlaDraft::load(programs, namespace, window, cache)" in startup
    assert f'load("{namespace}", MlaDraftWindow::Full)' in startup
    assert f'load("{namespace}", MlaDraftWindow::Sliding4096)' in startup
    assert re.search(r'DflashDrafter::load_mla_with\(device\.library, programs,\s*'
                     r'target_projection, namespace,', admission)
    assert "MlaDraft::load(programs, program_namespace," in dflash2
    assert "MlaDraft::load_fp8_weights(programs, program_namespace," in dflash2


def test_shared_ml4_drafter_requested_names_exist_in_family_catalog(exporter, monkeypatch):
    package = sys.modules["b12x.integration.cuteafd"]
    ml4 = _Compilers("b12x.integration.cuteafd.mistral_large4")
    ml4.rope_attention = lambda g: g
    ml4.ML4_DRAFT = types.SimpleNamespace(kv_cache="fp8", window_size=2048)
    ml4.ML4_DRAFT_TP2 = types.SimpleNamespace(kv_cache="fp8", window_size=2048)
    monkeypatch.setattr(package, "mistral_large4", ml4, raising=False)
    monkeypatch.setitem(sys.modules, ml4.__name__, ml4)
    g = types.SimpleNamespace(hidden=6144, index_head_dim=128, index_heads=32,
                              dense_inter=24576, moe_inter=6144, index_norm_eps=1e-5)
    catalog = {f"ml4_{stem}" for stem, *_ in exporter.ml4_programs(g, 64, 4096, 1048576)}
    ffi = (ROOT / "rust/crates/cuteafd-ffi/src/shared/mla_draft.rs").read_text()
    implementation = ffi.split("impl<'a> Ml4Draft<'a> {", 1)[1]
    load = implementation.split("fn load_spec(", 1)[1].split("pub fn cache_format(", 1)[0]
    requested = re.findall(r'programs\.program\(&format!\("([^"]+)"', load)
    assert len(requested) == 3
    for name_prefix in ("ml4_draft", "ml4_draft2"):
        names = {name.replace("{}", name_prefix).replace("{suffix}", "") for name in requested}
        assert names <= catalog, sorted(names - catalog)
    from daemon_sources import shared_dir
    dflash_ml4 = (shared_dir(ROOT) / "speculation/dflash_ml4.rs").read_text()
    assert "Ml4Draft::load(programs," in dflash_ml4
    assert "Ml4Draft::load_tp2(programs," in dflash_ml4


@pytest.mark.parametrize("family", ["glm5", "glm5_flash"])
def test_shared_gqa_drafter_requested_symbols_exist_in_native_catalog(family):
    # GQA uses the common native C ABI, not the family-prefixed AOT table.
    from daemon_sources import family_dir, shared_dir
    speculation = shared_dir(ROOT) / "speculation"
    files = sorted(speculation.glob("dflash*.rs"))
    assert {path.name for path in files} >= {"dflash.rs", "dflash_dflash2.rs", "dflash_ml4.rs"}
    shared = "\n".join(path.read_text() for path in files)
    requested = set(re.findall(r"\.((?:glm_dflash_)[a-z0-9_]+)\(", shared))
    assert {"glm_dflash_attention", "glm_dflash_qk_rope", "glm_dflash_conv",
            "glm_dflash_rmsnorm", "glm_dflash_silu_mul"} <= requested
    ffi = (ROOT / "rust/crates/cuteafd-ffi/src/families/glm5/glm_dflash.rs").read_text()
    # One entry per wrapper; a wrapper may resolve several symbols (format variants).
    symbols = {m.group(1): set(re.findall(r'b"(cuteafd_glm_dflash_\w+)"', m.group(2)))
               for m in re.finditer(r'\n    pub (?:unsafe )?fn (glm_dflash_\w+)\b(.*?)(?=\n    pub |\Z)', ffi, re.S)}
    assert requested <= symbols.keys(), sorted(requested - symbols.keys())
    assert all(symbols[name] for name in requested), sorted(n for n in requested if not symbols[n])
    native = ROOT / "native"
    source = "families/glm5/cuda/glm_dflash.cu"
    catalog = set(re.findall(r'extern "C" \w+ (cuteafd_glm_dflash_\w+)\(',
                             (native / source).read_text()))
    assert set().union(*(symbols[name] for name in requested)) <= catalog
    cmake = (native / "CMakeLists.txt").read_text()
    common_sources = cmake.split("list(APPEND CUTEAFD_NATIVE_SOURCES\n", 1)[1].split(")", 1)[0]
    assert source in common_sources
    adapter = family_dir(ROOT, family)
    assert any("DflashDrafter" in path.read_text() for path in adapter.glob("*.rs"))


def test_kimi_w8_exports_every_residual_transition_and_situ_width(exporter):
    programs = exporter.kimi_w8_programs()
    calls = {stem: (op, params, thunk()) for stem, op, params, thunk in programs}
    assert len(calls) == len(programs) == 56
    for stem, (op, params, (module, fn, args, kwargs)) in calls.items():
        assert args == () and kwargs == params
        if op == "bf16_projection":
            assert module == "pointwise" and fn == "compile_bf16_projection_aot"
            width = int(stem.rsplit("_i", 1)[1].removesuffix("_comp"))
            expected = ({"width": 7168, "outputs": 2 * width}
                        if "gate_up" in stem else {"width": width, "outputs": 7168})
            if stem.endswith("_comp"):
                expected["compensated"] = True
            elif (expected["outputs"], expected["width"]) in ((6144, 7168), (7168, 3072), (7168, 6144)):
                expected["wide"] = True
            assert params == expected
            continue
        assert module == "kimi_residual"
        if op == "attn_res_stream":
            assert fn == "compile_kimi_attn_res_stream_aot"
            assert params == {"hidden": 7168, "candidates": int(stem.removeprefix("attn_res_stream_c"))}
        elif op == "situ":
            assert fn == "compile_kimi_situ_aot"
            assert params == {"intermediate": int(stem.removeprefix("situ_i"))}
        else:
            assert op == "attn_res_rmsnorm" and fn == "compile_kimi_attn_res_rmsnorm_aot"
            assert params["hidden"] == 7168
            assert params["has_mix"] == (params["candidates"] != 1)
            assert params["append"] == stem.endswith("_append")
    # Only the owned Kimi BF16 shapes have a measured wide-route floor.
    assert {stem for stem, (_, params, _) in calls.items() if params.get("wide")} == {
        "ffn_gate_up_i3072", "ffn_down_i3072", "ffn_down_i6144"}
    for width in (3072, 6144, 16896, 33792):
        assert f"ffn_gate_up_i{width}" in calls
        assert f"ffn_gate_up_i{width}_comp" in calls
    for candidates in range(2, 10):
        for mode in ("keep", "add", "replace"):
            assert f"attn_res_c{candidates}_{mode}" in calls
    assert {params["intermediate"] for _, op, params, _ in programs if op == "situ"} == {
        3072, 6144, 16896, 33792}


def test_kimi_routes_reuse_shared_kernels_at_hidden_and_latent_widths(exporter):
    programs = exporter.kimi_kda_programs(GEOMETRY, 64, 4096, 1048576)
    calls = {stem: (op, params, thunk) for stem, op, params, thunk in programs}
    assert len(calls) == len(programs)
    for stem, geometry in (("router_scores", {"hidden": 7168, "routed_experts": 896, "top_k": 16}),
                           ("expert_input_quant", {"hidden": 3584})):
        op, params, thunk = calls[stem]
        module, function, args, kwargs = thunk()
        assert op == stem and params == {} and kwargs == {}
        assert module == "glmf" and function == f"compile_glmf_{stem}_aot"
        assert len(args) == 1 and vars(args[0]) == geometry
    # KDA output already uses this canonical BF16 projection; no duplicate export.
    op, params, thunk = calls["ffn_down_i6144"]
    assert op == "bf16_projection" and params == {"width": 6144, "outputs": 7168, "wide": True}
    assert thunk() == ("pointwise", "compile_bf16_projection_aot", (), params)


@pytest.mark.parametrize("heads,count", [(64, 16), (32, 22)])
def test_glm_dormant_stage_catalog(exporter, heads, count):
    @dataclasses.dataclass(frozen=True)
    class Geometry:
        name: str = "glm53"
        heads: int = 64
        latent_dim: int = 576
        dense_inter: int = 12288
        moe_inter: int = 2048

    dense, shared = ((12288, 2048) if heads == 64 else (6144, 1024))
    geometry = exporter.glm_stage_geometry(Geometry(), heads == 32)
    assert (geometry.heads, geometry.dense_inter, geometry.moe_inter) == (heads, dense, shared)
    entries = exporter.glm_stage_programs(geometry, 64, 4096)
    assert len(entries) == count
    assert len({name for name, _, _, _ in entries}) == count
    for name, op, params, thunk in entries:
        if op == "swiglu_split":
            assert params in ({"inter": dense}, {"inter": shared})
            assert name == f"swiglu_i{params['inter']}"
            assert thunk() == ("native_dense", "compile_swiglu_split_aot", (), params)
            continue
        assert op == "attention_stage"
        rows = params["max_rows"]
        assert rows in (64, 4096) and name.endswith(f"_m{rows}")
        assert thunk() == ("glm_attention", "compile_glm_attention_stage_aot", (geometry,), params)
        stage = params["stage"]
        if "_context_" in name:
            assert heads == 32 and stage in ("query_rope", "absorb")
            assert params["query_row"] == 36864
        else:
            assert "query_row" not in params
        if stage in ("absorb", "values") and "_bf16_" not in name:
            assert params["fp8_only"] == ("decode" if rows == 64 else "prefill")
        else:
            assert params.get("fp8_only") is None
    for rows in (64, 4096):
        names = {name for name, _, _, _ in entries if name.endswith(f"_m{rows}")}
        expected = {f"{stage}_m{rows}" for stage in (
            "rank_pack", "query_rope", "index_post", "absorb", "values",
            "absorb_bf16", "values_bf16")}
        if heads == 32:
            expected |= {f"{stage}_context_m{rows}" for stage in ("query_rope", "absorb", "absorb_bf16")}
        assert names == expected


def test_real_glm_stage_runtime_fixture_matches_pinned_manifest_builders(exporter, monkeypatch):
    fork = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"

    def definitions(filename, names, namespace):
        tree = ast.parse((fork / filename).read_text())
        nodes = [node for node in tree.body
                 if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        assert {node.name for node in nodes} == names
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(fork / filename), "exec"), namespace)

    # Execute the real descriptor builders; only CUDA primitive compilation is
    # replaced. Operand/Scalar and ABI serialization remain the fork's code.
    namespace = dict(dataclass=dataclasses.dataclass, torch=types.SimpleNamespace(
        dtype=str, bfloat16="torch.bfloat16", int64="torch.int64", float32="torch.float32",
        uint8="torch.uint8", float8_e4m3fn="torch.float8_e4m3fn"))
    definitions("_common.py", {"GLMGeometry", "Operand", "Scalar"}, namespace)
    aot = ast.parse((fork / "_common.py").read_text())
    cls = next(node for node in aot.body if isinstance(node, ast.ClassDef) and node.name == "AotProgram")
    abi = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "abi")
    exec(compile(ast.Module(body=[abi], type_ignores=[]), str(fork / "_common.py"), "exec"), namespace)

    def compile_program(launch, **kwargs):
        program = types.SimpleNamespace(**kwargs)
        return dict(geometry=program.geometry, **namespace["abi"].fget(program))

    namespace.update(GLM53=namespace["GLMGeometry"](), compile_program=compile_program)
    namespace["GlmRankNormPackKV"] = lambda *, page_rows=64, kv_cache="fp8", **kwargs: types.SimpleNamespace(
        is_bms=False,
        kv_cache=kv_cache,
        record_bytes=namespace["GLM53"].record_bytes,
        page_stride_bytes=int(page_rows) * namespace["GLM53"].record_bytes,
    )
    for name in ("GlmQueryRope", "GlmIndexPost", "BatchedBf16Gemm", "BatchedFp8Gemm"):
        namespace[name] = lambda **kwargs: None
    namespace["_SwiGLUSplit"] = lambda inter: None
    definitions("glm_attention.py", {"_check_rows", "_rank_pack", "_query_rope", "_index_post",
        "_hadamard_geometry", "_kv_projection", "kv_b_fp8_operands", "_w8_batched_warps",
        "compile_glm_attention_stage_aot"}, namespace)
    definitions("native_dense.py", {"_positive", "compile_swiglu_split_aot"}, namespace)
    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.glm_attention"],
                        "compile_glm_attention_stage_aot", namespace["compile_glm_attention_stage_aot"])
    monkeypatch.setattr(sys.modules["b12x.integration.cuteafd.native_dense"],
                        "compile_swiglu_split_aot", namespace["compile_swiglu_split_aot"])
    fixture = json.loads((ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/glm_stage_programs_sm120.json").read_text())
    actual = {entry["name"]: entry for entry in fixture["programs"]}
    expected = {}
    for split in (False, True):
        family = "glm2_stage" if split else "glm_stage"
        geometry = exporter.glm_stage_geometry(namespace["GLM53"], split)
        for suffix, op, params, thunk in exporter.glm_stage_programs(geometry, 64, 4096):
            program = thunk()
            name = f"{family}_{suffix}"
            expected[name] = dict(name=name, family=family, op=op, params=params,
                geometry=program["geometry"],
                pointers=[dict(zip(("name", "dtype", "shape", "role"), p)) for p in program["pointers"]],
                scalars=[dict(zip(("name", "type"), s)) for s in program["scalars"]],
                capacity_rows=params.get("max_rows", 4096), scratch_bytes_at_capacity={})
    assert actual.keys() == expected.keys() and len(expected) == 38
    for name, entry in expected.items():
        assert {key: actual[name][key] for key in entry} == entry, name


def test_glm_official_catalog_stays_fused(exporter):
    geometry = types.SimpleNamespace(moe_inter=2048, dense_inter=12288)
    entries = exporter.glm_programs(geometry, 64, 4096, 1048576)
    names = {name for name, _, _, _ in entries}
    assert len(names) == len(entries) == 30
    assert {"norm", "norm_head_split"} <= names
    for rows in (64, 4096):
        for stem in ("producer", "index_producer", "o"):
            assert f"{stem}_m{rows}" in names
            assert f"{stem}_bf16_m{rows}" in names
    assert not any(op == "attention_stage" for _, op, _, _ in entries)


def test_kimi_latent_exports_native_norm_and_canonical_projections(exporter):
    programs = exporter.kimi_latent_programs()
    calls = {stem: (op, params, thunk()) for stem, op, params, thunk in programs}
    assert set(calls) == {"rmsnorm_h3584", "rmsnorm_h7168", "latent_down", "latent_up"}
    for hidden in (3584, 7168):
        assert calls[f"rmsnorm_h{hidden}"] == ("rmsnorm", {"hidden": hidden},
            ("kimi_residual", "compile_kimi_rmsnorm_aot", (), {"hidden": hidden}))
    for direction, width, outputs in (("down", 7168, 3584), ("up", 3584, 7168)):
        params = dict(width=width, outputs=outputs, wide=True)
        assert calls[f"latent_{direction}"] == ("bf16_projection", params,
            ("pointwise", "compile_bf16_projection_aot", (), params))


def _route_property(relative, owner):
    """Exercise exported arithmetic metadata without importing CUDA/CuTe."""
    source = ROOT / "third_party/sparkinfer/b12x" / relative
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner)
    prop = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "exact_row_cap")
    prop.decorator_list = []
    module = ast.Module(body=[prop], type_ignores=[])
    scope = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    scope[target.id] = node.value.value
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), scope)
    return scope["exact_row_cap"]


def test_coordinator_first_route_metadata_is_derived_from_projection_dispatch():
    bf16 = _route_property("gemm/bf16_gemv/_skinny.py", "RoutedBf16Projection")
    assert bf16(types.SimpleNamespace(max_skinny_rows=64)) == 64
    assert bf16(types.SimpleNamespace(max_skinny_rows=160)) == 160
    assert bf16(types.SimpleNamespace(max_skinny_rows=0)) == 2**31 - 1
    fp8 = _route_property("integration/cuteafd/_fp8_weights.py", "Fp8Projection")
    assert fp8(types.SimpleNamespace(prefill=True)) == 2**31 - 1
    assert fp8(types.SimpleNamespace(prefill=False)) == 0  # runtime fp8_rows is unbounded metadata
    switch = _route_property("integration/cuteafd/glmf.py", "_Fp8Switch")
    assert switch(types.SimpleNamespace(prefill=object(), bf16=types.SimpleNamespace(exact_row_cap=64),
                                        activation_quant_row_threshold=8)) == 8
    assert switch(types.SimpleNamespace(prefill=None, bf16=types.SimpleNamespace(exact_row_cap=64), fp8=None)) == 64
    assert switch(types.SimpleNamespace(prefill=None, bf16=types.SimpleNamespace(exact_row_cap=64), fp8=object())) == 0


def test_native_trellis_first_arithmetic_routes():
    cap = _route_property("gemm/trellis_linear/_native.py", "NativeTrellisLinear")
    for bits, e4m3, splits, bf16, expected in [
        (4, True, 2, False, 16), (4, True, 6, False, 8),
        (4, True, 6, True, 64), (6, False, 6, True, 129),
        (6, True, 6, True, 64),
    ]:
        assert cap(types.SimpleNamespace(bits=bits, e4m3=e4m3, splits=splits,
                                         input_bf16=bf16)) == expected


@pytest.mark.parametrize("filename,functions", [
    ("trellis_linear.py", {"compile_trellis_linear_aot", "compile_trellis_linear_fused_aot"}),
    ("scaled_linear.py", {"compile_scaled_linear_aot"}),
    ("trellis_transform.py", {"compile_trellis_input_aot", "compile_trellis_output_aot"}),
    ("native_dense.py", {"compile_swiglu_split_aot", "compile_f32_narrow_pack_aot"}),
    ("dense_mxfp8.py", {"compile_dense_mxfp8_quant_aot", "compile_dense_mxfp8_aot"}),
    ("pointwise.py", {"compile_bf16_projection_aot"}),
])
def test_every_native_dense_export_publishes_cap_without_rekeying(filename, functions):
    tree = ast.parse((ROOT / "third_party/sparkinfer/b12x/integration/cuteafd" / filename).read_text())
    found = set()
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef) or fn.name not in functions:
            continue
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Name) and n.func.id == "compile_program"]
        assert calls
        for call in calls:
            geometry = next(kw.value for kw in call.keywords if kw.arg == "geometry")
            if isinstance(geometry, ast.Dict):
                assert "exact_row_cap" in [k.value for k in geometry.keys if isinstance(k, ast.Constant)]
            else:
                assert isinstance(geometry, ast.Call) and any(k.arg == "exact_row_cap" for k in geometry.keywords)
            key = next(kw.value for kw in call.keywords if kw.arg == "key")
            assert "exact_row_cap" not in ast.unparse(key)
        found.add(fn.name)
    assert found == functions


@pytest.mark.parametrize("filename,programs", [
    ("mimo_ffn.py", {"compile_mimo_norm_aot", "compile_mimo_ffn_aot", "compile_mimo_router_scores_aot"}),
    ("glmf.py", {"compile_glmf_mla_producer_aot", "compile_glmf_ffn_aot", "compile_glmf_o_aot",
                  "compile_glmf_router_scores_aot", "compile_glmf_add_aot", "compile_glmf_head_aot"}),
    ("glm_ffn.py", {"compile_glm_router_scores_aot", "_compile_glm_ffn_w8", "compile_glm_norm_aot", "_compile_glm_ffn_tensor_w8"}),
    ("dsv4_ffn.py", {"compile_dsv4_router_scores_aot", "compile_dsv4_shared_ffn_aot"}),
])
def test_coordinator_composites_publish_first_route_caps(filename, programs):
    source = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd" / filename
    tree = ast.parse(source.read_text())
    found = set()
    for function in tree.body:
        if not isinstance(function, ast.FunctionDef) or function.name not in programs:
            continue
        local_dicts = {
            target.id: stmt.value
            for stmt in ast.walk(function)
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Dict)
            for target in stmt.targets
            if isinstance(target, ast.Name)
        }
        for call in ast.walk(function):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != "compile_program":
                continue
            geometry = next(kw.value for kw in call.keywords if kw.arg == "geometry")
            if isinstance(geometry, ast.Name) and geometry.id in local_dicts:
                geometry = local_dicts[geometry.id]
            assert isinstance(geometry, ast.Dict)
            assert "exact_row_cap" in [key.value for key in geometry.keys if isinstance(key, ast.Constant)], function.name
        found.add(function.name)
    assert found == programs


def _rust_methods(source, names):
    methods = re.split(r"\n    (?=(?:pub(?:\([^)]*\))? )?fn )", source)
    selected = {}
    for method in methods:
        match = re.match(r"(?:pub(?:\([^)]*\))? )?fn (\w+)\(", method)
        if match and match[1] in names:
            selected[match[1]] = method
    assert set(selected) == set(names)
    return selected


@pytest.mark.parametrize("family,methods,launches,inventory_names", [
    ("mimo_v2", {"norm_full", "attention_part", "dense_ffn", "moe_front_on", "moe_front_on_accounted"},
     {"mimo_norm", "mimo_norm_head_split", "mimo_{k}_qkv_projection_{cap}", "mimo_{k}_qkv_post{tag}",
      "mimo_o_w8_{cap}", "mimo_o_{cap}", "mimo_ffn_{cap}", "mimo_router_scores", "mimo_expert_input_quant"},
     {"mimo_norm", "mimo_norm_head_split", "mimo_{k}_qkv_projection_m4096", "mimo_{k}_qkv_post{kv}", "mimo_{k}_attention{kv}_prefill_m4096",
      "mimo_o{}_m4096", "mimo_ffn_m4096", "mimo_router_scores", "mimo_expert_input_quant"}),
    ("glm5_flash", {"pre_at", "post_pre_at", "mhc_post_at", "kda_on", "kda_w8", "ffn_on",
                   "mla_producer_into", "index_producer_part", "mla_output", "mla_over", "moe_front", "moe_experts"},
     {"mhc_pre", "mhc_post_pre_{cap}", "mhc_post", "kda_w8{dtype}{expanded}_{cap}",
      "ffn_i{inter}_{cap}", "mla_producer_{cap}", "index_producer_{cap}", "index_producer_c_{cap}",
      "o_{cap}", "index_topk_{mode}_{cap}", "index_expand", "sparse_mla_{mode}_{cap}",
      "router_scores", "expert_input_quant", "add"},
     {"mhc_pre", "mhc_post", "mhc_post_pre_m4096", "head", "kda_w8{}_m4096", "mla_producer_m4096",
      "o_m4096", "index_producer{}_m4096", "index_topk_prefill_m4096", "index_expand",
      "sparse_mla_prefill_m4096", "ffn_i{inter}_m4096", "router_scores", "add", "expert_input_quant"}),
])
def test_packed_program_catalogue_and_explicit_inventory_stay_in_sync(family, methods, launches, inventory_names):
    from daemon_sources import family_dir
    source = (family_dir(ROOT, family) / "engine.rs").read_text()
    selected = _rust_methods(source, methods)
    # Pin every literal program template in the audited packed launch helpers.
    # Dynamic KDA state variants are selected explicitly by the inventory too.
    actual = set()
    for method in selected.values():
        for line in method.splitlines():
            if "let program = if " in line:
                actual.update(re.findall(r'"([a-z][a-z0-9_{}]*)"', line))
            if re.search(r"self\.run(?:_on)?\(", line) or "let name = format!(" in line or "let name = if " in line:
                if "self.run" in line:
                    line = re.split(r",\s*&\[", line[line.index("self.run"):])[0]
                match = re.search(r'"([a-z][a-z0-9_{}]*)"', line)
                if match:
                    actual.add(match[1])
    actual.discard("rank")
    assert actual == launches
    inventory = _rust_methods(source, {"packed_program_inventory"})["packed_program_inventory"]
    names = set(re.findall(r'"([a-z][a-z0-9_{}]*)"', inventory))
    assert names - {"w_o_fp8", "w_in_fp8", "nvfp4_w1", "glmf_{name}"} == inventory_names
    assert "PackedRows" in inventory and "SequenceLocal" in inventory
    assert "self.packed_programs.check(" in source
    assert "self.packed_programs.enter(|| self.packed_program_inventory())?" in source
    if family == "mimo_v2":
        # Attention programs (decode or prefill by the step's tables) are named in one place.
        assert 'let name = attention_program(k, ' in selected["attention_part"]
        assert 'format!("mimo_{kind}_attention{tag}_{}_{cap}", if tables.decode { "decode" } else { "prefill" })' in source
        assert "rank != 0" not in inventory
        assert 'self.program_name(&name, split)' in inventory
        assert 'layer.split, PackedRows' in inventory
        assert 'false, SequenceLocal' in inventory
    else:
        # Final mean/norm runs across the pack, unlike per-member mHC sites.
        assert 'add("head".into(), PackedRows)' in inventory
        units = (family_dir(ROOT, "glm5_flash") / "engine/units.rs").read_text()
        assert 'e.run("head"' in units


def test_projection_norm_mode_does_not_change_moe_or_ml4():
    source = (ROOT / "rust/crates/cuteafd-family-glm5/src/families/glm5/engine/native_dense.rs").read_text()
    methods = _rust_methods(source, {"projection_norm", "ffn_norm"})
    projection = methods["projection_norm"]
    assert 'else if self.cfg.variant.is_glm()' in projection
    assert 'self.run_on(rank, "glm_norm_head_split"' in projection
    assert 'else { self.norm_full(rank, w, weight, 2, rows, first, second) }' in projection
    moe = methods["ffn_norm"].split("else {", 1)[1]
    assert "norm_head_split" not in moe and "self.norm_full(" in moe
    mimo = (ROOT / "rust/crates/cuteafd-family-mimo-v2/src/families/mimo_v2/engine.rs").read_text()
    norm = _rust_methods(mimo, {"norm_full"})["norm_full"]
    assert 'if deltas == 2 { "mimo_norm_head_split" } else { "mimo_norm" }' in norm


def test_projected_operand_data_contract_matches_exporter_declarations():
    """Read declarations as data; never import a GPU exporter or parse Rust source."""
    base = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"
    trees = {name: ast.parse((base / name).read_text()) for name in
             ("_common.py", "_kda_contract.py", "glmf.py", "kimi_split.py", "glmf_split.py")}
    contracts = json.loads((ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/"
                           "projected_operand_contracts.json").read_text())

    def declaration(tree, kind, name):
        return next(n for n in tree.body if isinstance(n, kind) and n.name == name)

    def assignment(body, name):
        return next(n.value for n in body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))

    def same(node, expression):
        assert ast.dump(node) == ast.dump(ast.parse(expression, mode="eval").body)

    operand = declaration(trees["_common.py"], ast.ClassDef, "Operand")
    align_default = next(n.value.value for n in operand.body if isinstance(n, ast.AnnAssign)
                         and n.target.id == "align")
    geometry = declaration(trees["_common.py"], ast.ClassDef, "GLMFGeometry")
    assert not any(isinstance(n, ast.AnnAssign) and n.target.id == "o_norm_dtype"
                   for n in geometry.body)
    kda = declaration(trees["kimi_split.py"], ast.FunctionDef, "compile_projected_kda_core_aot")
    defaults = dict(zip((a.arg for a in kda.args.kwonlyargs), kda.args.kw_defaults))
    state_default = defaults["state_dtype"].value
    same(assignment(kda.body, "state_torch"), "_kda_state(state_dtype, state_rounding)[1]")
    state_types = assignment(trees["glmf.py"].body, "_STATE_TYPES")
    state_type = next(v.elts[1] for k, v in zip(state_types.keys, state_types.values)
                      if k.value == state_default)
    state_helper = declaration(trees["glmf.py"], ast.FunctionDef, "_kda_state")
    state_return = next(n.value for n in state_helper.body if isinstance(n, ast.Return))
    same(state_return.elts[0].value, "_STATE_TYPES[state_dtype]")
    assert isinstance(state_return.elts[0], ast.Starred)
    layout = declaration(trees["_kda_contract.py"], ast.FunctionDef, "kda_layout")
    layout_dict = next(n.value for n in layout.body if isinstance(n, ast.Return))
    norm = next(v for k, v in zip(layout_dict.keys, layout_dict.values) if k.value == "o_norm_dtype")
    assert isinstance(norm, ast.Call) and isinstance(norm.func, ast.Name) and norm.func.id == "getattr"
    same(norm.args[0], "g")
    assert [arg.value for arg in norm.args[1:]] == ["o_norm_dtype", "bfloat16"]
    norm_default = norm.args[2].value

    def dtype(node):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "torch":
            return node.attr
        if isinstance(node, ast.Name) and node.id == "state_torch":
            return dtype(state_type)
        same(node, 'getattr(torch, kda_layout(g)["o_norm_dtype"])')
        return norm_default

    def pointer(call, bindings):
        assert isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "Operand"
        name = call.args[0]
        name = bindings[name.id] if isinstance(name, ast.Name) else name.value
        explicit = [k.value.value for k in call.keywords if k.arg == "align"]
        assert len(explicit) <= 1
        return {"name": name, "dtype": dtype(call.args[1]),
                "align": explicit[0] if explicit else align_default}

    def declared(fn):
        operands = assignment(fn.body, "operands")
        assert isinstance(operands, ast.Tuple)
        result = []
        for node in operands.elts:
            if isinstance(node, ast.Starred):
                generator = node.value
                assert isinstance(generator, ast.GeneratorExp) and len(generator.generators) == 1
                clause = generator.generators[0]
                assert not clause.ifs and not clause.is_async and isinstance(clause.target, ast.Name)
                assert isinstance(clause.iter, ast.Tuple)
                for value in clause.iter.elts:
                    assert isinstance(value, ast.Constant) and isinstance(value.value, str)
                    result.append(pointer(generator.elt, {clause.target.id: value.value}))
            else:
                result.append(pointer(node, {}))
        assert len({p["name"] for p in result}) == len(result)
        return result

    actual = {"projected_kda": declared(kda)}
    for key, name in (("projected_index_compact", "compile_glmf_projected_index_c_aot"),
                      ("projected_index_keys", "compile_glmf_projected_index_keys_aot")):
        actual[key] = declared(declaration(trees["glmf_split.py"], ast.FunctionDef, name))
    assert actual == contracts


def test_kimi_k31_dspark_exports_checkpoint_native_gqa_projections(exporter):
    shapes = exporter.draft_bf16_shapes()
    expected = {(35840, 7168), (7168, 8192), (7168, 2048),
                (6144, 7168), (7168, 28672), (14336, 7168)}
    assert {shape for shape, families in shapes.items() if "dspark-kimi-k31" in families} == expected
    old = {shape for shape, families in shapes.items() if "dspark-kimi" in families}
    assert expected - old == {(7168, 8192), (6144, 7168)}
    split = {(35840, 7168), (7168, 4096), (7168, 1024),
             (3072, 7168), (7168, 14336), (7168, 7168)}
    assert {shape for shape, families in shapes.items() if "dspark-kimi-k31-tp2" in families} == split


def test_ergo_dspark_exports_checkpoint_native_gqa_projections(exporter):
    """Amazon-FMR/Ergo-dspark: H8192, 64/8 heads x 128, I16384, 5 taps (#530)."""
    shapes = exporter.draft_bf16_shapes()
    expected = {(40960, 8192), (8192, 10240), (8192, 2048),
                (8192, 8192), (8192, 32768), (16384, 8192)}
    assert {shape for shape, families in shapes.items() if "dspark-ergo" in families} == expected
    shared = {shape for shape, families in shapes.items() if set(families) - {"dspark-ergo"}}
    assert expected - shared == {(8192, 32768), (16384, 8192)}
    work = exporter.shared_draft_bf16_work(ergo=True)
    rows = {suffix: params["max_rows"] for _, suffix, _, params, _ in work}
    assert rows["k8192_n32768"] == rows["k16384_n8192"] == 2048
    # The Ergo coordinator takes its draft projections after every earlier union
    # object, and additive post-Ergo tails (`nvfp4_w4a16`, `qwen_dense` wide
    # decode) append strictly after Ergo so neither pre-Ergo nor Ergo indices
    # move in combined exports.
    tree = ast.parse(EXPORTER.read_text())
    build = next(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "build_worklist")
    *_, appended, nvfp4_tail, qwen_dense_tail, returned = build.body
    assert isinstance(returned, ast.Return) and isinstance(appended, ast.If) and isinstance(nvfp4_tail, ast.If)
    assert isinstance(qwen_dense_tail, ast.If)
    assert ast.unparse(appended.test) == "'ergo_attention' in geometries and props.minor == 0"
    assert "shared_draft_bf16_work(ergo=True)" in ast.unparse(appended) and "not in existing" in ast.unparse(appended)
    assert "'nvfp4_w4a16' in geometries" in ast.unparse(nvfp4_tail) and "not in existing" in ast.unparse(nvfp4_tail)
    assert "append_qwen_dense_wide_decode" in ast.unparse(qwen_dense_tail)


def test_shared_draft_exports_keep_their_table_order_and_ergo_appends_last(exporter):
    """Review #1482 nit: the shared drafter list keeps every pre-#530 shape in sorted order,
    so union exports keep their table indices; only the Ergo coordinator appends its two
    shapes, after everything else."""
    shapes = exporter.draft_bf16_shapes()
    own = [(8192, 32768), (16384, 8192)]
    assert exporter.ergo_only_draft_bf16_shapes() == sorted(own)
    pre_530 = sorted(shape for shape in shapes if shape not in own)
    suffix = lambda work: [item[1] for item in work]
    assert suffix(exporter.shared_draft_bf16_work()) == [f"k{k}_n{n}" for k, n in pre_530]
    assert suffix(exporter.shared_draft_bf16_work(ergo=True)) == (
        [f"k{k}_n{n}" for k, n in pre_530] + [f"k{k}_n{n}" for k, n in sorted(own)])
    # The union branch takes the shared list without Ergo's shapes.
    tree = ast.parse(EXPORTER.read_text())
    build = next(node for node in tree.body
                 if isinstance(node, ast.FunctionDef) and node.name == "build_worklist")
    calls = [ast.unparse(node) for node in ast.walk(build)
             if isinstance(node, ast.Call) and ast.unparse(node.func) == "shared_draft_bf16_work"]
    assert sorted(calls) == ["shared_draft_bf16_work()", "shared_draft_bf16_work(ergo=True)"]


# sha256 of repr([(suffix, max_rows), ...]) of the shared drafter worklist at dev 93b7944a7b
# (before #530): 100 projections in table order.
DEV_BASE_SHARED_DRAFT_WORK = (100, "5d16235f57042947a9dbfadd50bbd2abd0f6ef2ed9e253898170963c87f0bfc9")


def test_default_shared_draft_worklist_equals_the_dev_base(exporter):
    """Review #1489 (2): the default (non-Ergo) worklist is exactly dev's, item for item and
    in order, so no other export's object indices move; Ergo's shapes join only its own export."""
    work = [(item[1], item[3]["max_rows"]) for item in exporter.shared_draft_bf16_work()]
    assert (len(work), hashlib.sha256(repr(work).encode()).hexdigest()) == DEV_BASE_SHARED_DRAFT_WORK
    ergo = [(item[1], item[3]["max_rows"]) for item in exporter.shared_draft_bf16_work(ergo=True)]
    assert ergo[:len(work)] == work and [suffix for suffix, _ in ergo[len(work):]] == ["k8192_n32768", "k16384_n8192"]


@pytest.mark.parametrize("targets,extra", [
    (("glm",), []),
    (("glm2",), ["k6144_n5120"]),
    (("glm54",), ["k6144_n7680"]),
    (("glm54_tp2",), ["k6144_n7680"]),
    (("glmf",), ["k24576_n4096"]),
    (("glmf2",), ["k24576_n4096"]),
    (("glm", "glm2", "glm54", "glm54_tp2", "glmf", "glmf2"),
     ["k6144_n5120", "k6144_n7680", "k24576_n4096"]),
])
def test_glm_draft_programs_append_only_missing_coordinator_shapes(exporter, targets, extra):
    work = exporter.shared_draft_bf16_work()
    original = work.copy()
    exporter.append_glm_draft_projections(work, targets)
    exporter.append_glm_draft_projections(work, targets)
    assert work[:len(original)] == original
    assert [(family, suffix, params["max_rows"]) for family, suffix, _, params, _ in work[len(original):]] == [
        ("draft_bf16", suffix, 2048) for suffix in extra]


def test_glmf_tp2_drafter_exports_every_rank_local_projection(exporter):
    shapes = exporter.draft_bf16_shapes()
    expected = {(20480, 4096), (4096, 3072), (4096, 1024),
                (2048, 4096), (4096, 12288), (6144, 4096)}
    assert {shape for shape, families in shapes.items() if "dflash2-glmf-tp2" in families} == expected
    assert "dflash-convolution" in shapes[4096, 1024]
    assert "dflash-selector" in shapes[4096, 256]


@pytest.mark.parametrize("family,heads,kv,intermediate", [
    ("dflash2-muse-radix", 64, 8, 28672),
    ("dflash2-muse-nvidia", 128, 16, 24576),
])
def test_muse_tp2_drafter_exports_every_rank_local_projection(exporter, family, heads, kv, intermediate):
    shapes = exporter.draft_bf16_shapes()
    expected = {(40960, 8192), (8192, (heads // 2 + kv) * (128 if heads == 64 else 64)),
                (8192, kv * (128 if heads == 64 else 64)),
                (heads // 2 * (128 if heads == 64 else 64), 8192),
                (8192, intermediate), (intermediate // 2, 8192)}
    assert {shape for shape, families in shapes.items() if family + "-tp2" in families} == expected


def test_expanded_channel_siblings_keep_explicit_contract_and_row128_fallback(exporter):
    programs = {stem: (op, params, thunk) for stem, op, params, thunk in
                exporter.glmf_head_split_programs(GEOMETRY, 64, 4096, 131072)}
    channel = {stem for stem in programs if '_expanded_channel_' in stem}
    assert channel == {'kda_w8_expanded_channel_m4096',
                       'kda_w8_norm_expanded_channel_m4096',
                       'kda_output_rows_expanded_channel_m4096'}
    for stem in channel:
        _, params, thunk = programs[stem]
        assert params['scale_granularity'] == 'channel'
        assert params['prefill_expanded']
        assert thunk()[3] == {**params, 'fp8_only': 'prefill'}
        fallback = stem.replace('_expanded_channel_', '_expanded_')
        assert 'scale_granularity' not in programs[fallback][1]
        assert programs[fallback][1].get('scale_granularity', 'row128') == 'row128'
    # Program geometry's absent field is the original Row128 schema, not Channel.
    fork = ROOT / 'third_party/sparkinfer/b12x/integration/cuteafd'
    for name in ('glmf.py', '_glmf_output_rows.py', '_glmf_output_shard.py'):
        source = (fork / name).read_text()
        # The new descriptor API arrives with the batched fork pin.
        if 'scale_granularity' in source:
            assert 'if scale_granularity == "channel" else {}' in source
    weights = (ROOT / 'rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/weights.rs').read_text()
    assert 'kda_channel: self.kda_fp8 == super::fp8::KdaFp8::Channel' in weights
    assert 'kda_channel: false' in weights
    engine = (ROOT / 'rust/crates/cuteafd-family-glm5-flash/src/families/glm5_flash/engine.rs').read_text()
    assert 'layer.kda_channel && !self.precise_attention(layer)' in engine


def test_qwen4_live_exports_match_exact_layer_abis(exporter, monkeypatch):
    from live_programs import append_live_programs

    package = sys.modules["b12x.integration.cuteafd"]
    monkeypatch.setattr(package, "QWEN38_FLASH_NEXT", GEOMETRY, raising=False)
    ctx = types.SimpleNamespace(geometries=("qwen4",), decode_rows=64, prefill_rows=4096,
                                args=types.SimpleNamespace(context_split_only=False), max_context=262144,
                                geometry_context=lambda family, maximum: maximum)
    base = {stem: thunk for stem, _, _, thunk in exporter.qwen4_programs(GEOMETRY, 64, 4096, 262144)}
    work = []
    append_live_programs(work, ("qwen4",), ctx)
    assert len(work) == len({item[1] for item in work}) == 28
    for family, stem, op, params, thunk in work:
        assert family == "qwen4" and stem.endswith("_live")
        assert op in {"hc_pre", "hc_post_pre", "hc_post", "ple", "attn_post_c", "gdn", "index_topk",
                      "attn_projection", "attn_o", "index_expand", "sparse_gqa"}
        module, fn, args, kw = thunk()
        exact_module, exact_fn, exact_args, exact_kw = base[stem.removesuffix("_live")]()
        assert (module, fn, args) == (exact_module, exact_fn, exact_args)
        assert params["live_rows"] and kw.pop("live_rows") is True
        if op == "sparse_gqa" and "kv_format" not in exact_kw:
            assert kw.pop("kv_format") == "bf16"
        assert kw == exact_kw
        if op == "ple":
            assert kw.get("fixed_decode", False) == stem.endswith("_decode_live")
            assert kw["fp8"] == stem.startswith("ple_fp8")
    ctx.args.context_split_only = True
    untouched = []
    append_live_programs(untouched, ("qwen4",), ctx)
    assert untouched == []


def test_qwen4moe_live_exports_use_native_core_templates(exporter, monkeypatch):
    import json
    from live_programs import append_live_programs

    core = json.loads((ROOT / "rust/crates/cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json").read_text())
    native = types.ModuleType("b12x.integration.cuteafd.qwen4moe_core")
    native.program_inventory = lambda *, index_tail: {p["name"]: (p["capacity_rows"], None) for p in core}
    native.compile_qwen4moe_core = lambda name, *, live_rows: (name, live_rows)
    monkeypatch.setitem(sys.modules, native.__name__, native)
    ctx = types.SimpleNamespace(geometries=("qwen4moe",), args=types.SimpleNamespace(context_split_only=False),
                                props=types.SimpleNamespace(major=12, minor=0))
    work = []
    append_live_programs(work, ("qwen4moe",), ctx)
    names = {stem for _, stem, _, _, _ in work}
    expected = {"hc_pre", "hc_post_pre", "hc_post", "hc_normed", "ple_fp8", "index_expand"}
    formats = ("", "_kv_fp8", "_kv_i8", "_kv_i8_i4", "_kv_i4")
    expected.update(f"attn_post_c{tag}" for tag in formats)
    for cap in (64, 128):
        expected.update(f"{op}_m{cap}" for op in ("gdn", "attn_o", "attn_projection", "index_topk"))
        expected.update(f"sparse_gqa{tag}_m{cap}" for tag in formats)
    assert names == {f"{base}_live" for base in expected}
    for ns, stem, op, params, thunk in work:
        assert ns == "qwen4moe" and stem == op and params["live_rows"]
        original = stem.removesuffix("_live")
        assert thunk() == (f"qwen4moe_{original}", True)
    ctx.props.minor = 1
    with pytest.raises(ValueError, match="SM120"):
        append_live_programs([], ("qwen4moe",), ctx)
    ctx.geometries = ("qwen4moe_fp8",)
    spark = []
    append_live_programs(spark, ("qwen4moe",), ctx)
    assert spark == []


def test_glmf_live_rows_export_lists_stay_additive_and_set_live_rows(exporter):
    import live_programs
    import live_programs.glmf as glmf_live

    assert "glmf" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("") == ()
    assert live_programs.parse_live_rows_namespaces("off") == ()
    assert live_programs.parse_live_rows_namespaces("none") == ()
    assert live_programs.parse_live_rows_namespaces("glmf") == ("glmf",)
    assert live_programs.parse_live_rows_namespaces("glmf,glmf") == ("glmf",)
    assert live_programs.parse_live_rows_namespaces("all") == live_programs.available_namespaces()
    for bogus in ("unknown_family", "glmf,", "glmf,bogus"):
        with pytest.raises(ValueError):
            live_programs.parse_live_rows_namespaces(bogus)

    live = glmf_live.glmf_live_decode_programs(
        GEOMETRY, 64, 128, 131072, kv_caches=("fp8", "bf16", "i8", "i4"), page_rows=64
    )
    live_map = {stem: (op, params, thunk) for stem, op, params, thunk in live}
    assert len(live_map) == len(live)
    for stem, (_, params, thunk) in live_map.items():
        assert stem.endswith("_live"), stem
        assert params.get("live_rows") is True, stem
        call = thunk()
        assert call[3].get("live_rows") is True, (stem, call)
    for required in (
        "mhc_pre_live", "mhc_post_live", "head_live", "add_live", "router_scores_live",
        "expert_input_quant_live", "index_expand_live", "index_expand_owned_live",
        "kda_m64_live", "kda_w8_m64_live", "mla_producer_m64_live", "o_m64_live",
        "sparse_mla_decode_m64_live", "sparse_mla_decode_m64_bf16_live",
        "index_producer_c_m64_live", "index_topk_decode_m64_live", "mhc_post_pre_m64_live",
        "ffn_i2048_m64_live", "ffn_i12288_m64_live", "kda_w8_m128_live",
        "mla_producer_kvi8_m64_live", "sparse_mla_decode_kvi8_m64_live",
    ):
        assert required in live_map, required
    split_live = glmf_live.glmf_head_split_live_programs(GEOMETRY, 64, 131072, page_rows=64)
    split_stems = {stem for stem, *_ in split_live}
    assert {"add_fp32_live", "join_heads_live", "kda_w8_m64_live", "kda_w8_norm_m64_live",
            "kda_w8_f32_m64_live", "mla_producer_m64_live", "o_m64_live",
            "sparse_mla_decode_m64_live"} <= split_stems
    stage_live = glmf_live.glmf_stage_live_programs(GEOMETRY, 64)
    stage_stems = {stem for stem, *_ in stage_live}
    assert {"kda_core_m64_live", "rank_norm_m64_live", "absorb_m64_live", "values_m64_live",
            "swiglu_i2048_m64_live", "kda_projected_m64_live", "absorb_fp8_m64_live",
            "values_fp8_m64_live", "index_projected_c_m64_live", "index_projected_keys_m64_live",
            "fp8_linear_k4096_n2048_m64_live"} <= stage_stems
    ctx_live = glmf_live.glmf_context_split_live_programs(GEOMETRY, 64, 131072, page_rows=64)
    ctx_map = {stem: (op, params, thunk) for stem, op, params, thunk in ctx_live}
    assert {"dsa_candidate_merge_live", "lse_combine2_live", "scored_index_topk_decode_m64_live",
            "sparse_mla_partial_h0_s4_m64_live", "sparse_mla_partial_h0_s4_m64_bf16_live"} <= set(ctx_map)
    op, params, thunk = ctx_map["scored_index_topk_decode_m64_live"]
    assert op == "scored_index_topk"
    assert params == {"max_rows": 64, "max_pages": 512, "mode": "decode", "live_rows": True}
    assert thunk() == ("context_split", "compile_scored_index_topk_aot", (GEOMETRY,),
                       {"max_rows": 64, "max_pages": 512, "mode": "decode", "live_rows": True})

    # Verify the top-level exporter uses the generalized --live-rows switch and delegates to live_programs.
    parsed_default = exporter.parse_args(["--output-dir", "/tmp/out"])
    assert parsed_default.live_rows == ""
    parsed_glmf = exporter.parse_args(["--output-dir", "/tmp/out", "--live-rows", "glmf"])
    assert parsed_glmf.live_rows == "glmf"
    exporter_src = EXPORTER.read_text()
    assert "--glmf-live-rows" not in exporter_src
    assert "live_programs.append_live_programs(work, live_namespaces, live_ctx)" in exporter_src


@pytest.mark.parametrize("families", [
    ("kimik3", "glm", "glmf", "step5", "muse", "ml4", "inkling2", "hy4f", "hy4", "ernie55f"),
    ("step5", "ernie55f", "glmf", "kimik3", "glm", "muse", "ml4", "inkling2", "hy4f", "hy4"),
    ("step5", "ernie55f", "glmf", "qwen4moe"),
])
@pytest.mark.parametrize("fitq", [False, True])
def test_glmf_fused_k8_live_stems_match_multi_family_row_policies(exporter, monkeypatch, families, fitq):
    """Multi-family deduplication must emit {fused_program}_live matching row_policies(families)."""
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub(supports_dense_fitq=fitq,
        supports_dense_fitq_q4k6=fitq, supports_fused_fitq=fitq))
    package = sys.modules["b12x.integration.cuteafd"]
    for mod_name in ("trellis_linear", "trellis_transform"):
        trellis_mod = _Compilers(f"b12x.integration.cuteafd.{mod_name}")
        monkeypatch.setattr(package, mod_name, trellis_mod, raising=False)
        monkeypatch.setitem(sys.modules, trellis_mod.__name__, trellis_mod)
    import export_b12x_dense_trellis_k6_aot as dense_aot

    glmf_keys = {dense_aot._key(item) for item in dense_aot.shapes_for(("glmf",)) if dense_aot._bits(item) == 8}
    policies = dense_aot.row_policies(families)
    expected = {}
    for policy in policies:
        if policy.get("bits") != 8:
            continue
        key = (policy["input_features"], policy["output_features"], policy["sharded_side"], 8)
        if key not in glmf_keys:
            continue
        expected[f"{policy['fused_program']}_live"] = (
            policy["input_features"], policy["output_features"], policy["sharded_side"], policy["codebook"]
        )
    live = dense_aot.glmf_fused_k8_live_programs(families=families)
    actual = {}
    for stem, op, params, thunk in live:
        assert op == "trellis_linear_fused"
        assert params["live_rows"] is True
        assert thunk()[3]["live_rows"] is True
        actual[stem] = (params["input_features"], params["output_features"], params["sharded_side"], params["codebook"])
    assert actual == expected
    assert not any(params.get("rotation") or params.get("prerotated") for _, _, params, _ in live)
    assert any(params["codebook"].startswith("fitq") for _, _, params, _ in live) == fitq
    # When step5 and ernie55f precede glmf, shared geometries take their canonical stems; the
    # owner exports every selected family's codebooks (ERNIE's MUL1-only hca_o also carries the
    # MCG that GLM Flash's kda_o needs; review #2008).
    if families[0] == "step5":
        assert "trellis_step5_q_mcg_k8_fused_live" in actual
        assert "trellis_step5_q_mul1_k8_fused_live" in actual
        assert "trellis_step5_o_tp2_mcg_k8_fused_live" in actual
        assert "trellis_ernie55f_hca_o_mul1_k8_fused_live" in actual
        assert "trellis_ernie55f_hca_o_mcg_k8_fused_live" in actual
        assert "trellis_glmf_dense_gate_up_mcg_k8_fused_live" not in actual
    # Verify the split glmf live module passes ctx.dense_families into glmf_fused_k8_live_programs.
    glmf_live_src = (ROOT / "python/tools/aot/live_programs/glmf.py").read_text()
    assert "glmf_fused_k8_live_programs(families=ctx.dense_families)" in glmf_live_src


def test_glmf_live_work_exports_tp2_trellis_output_live_without_duplicating_union(exporter, monkeypatch):
    """#571: glmf-only dense live exports MUST emit trellis_output_n4096_bf16_live for TP2 K-split
    fused K8 egress (`reduce_output_live`), and union exports must not duplicate it."""
    from types import SimpleNamespace
    import live_programs
    import live_programs.glmf as glmf_live
    import live_programs._shared as shared

    for mod_name in ("trellis_linear", "trellis_transform"):
        mod = _Compilers(f"b12x.integration.cuteafd.{mod_name}")
        monkeypatch.setattr(sys.modules["b12x.integration.cuteafd"], mod_name, mod, raising=False)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    import export_b12x_dense_trellis_k6_aot as dense_aot

    monkeypatch.setattr(glmf_live, "_bootstrap_pinned_sparkinfer", lambda: None)
    monkeypatch.setattr(shared, "_bootstrap_pinned_sparkinfer", lambda: None)

    work = [("dense_trellis_k6", *item) for item in dense_aot.programs(families=("glmf",), input_dtype="bf16")]
    ctx = live_programs.LiveExportContext(
        geometries=("dense_trellis_k6",),
        decode_rows=64,
        prefill_rows=4096,
        max_context=131072,
        context_split="off",
        kv_caches={},
        dense_families=("glmf",),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, m: m,
        page_rows=64,
        args=SimpleNamespace(),
        props=SimpleNamespace(major=12, minor=0),
    )
    glmf_live.append_live_work(work, ctx)

    names = [f"{fam}_{suf}" for fam, suf, *_ in work]
    assert len(names) == len(set(names)), "glmf.append_live_work emitted duplicate entries"
    out_live_entries = [e for e in work if (e[0], e[1]) == ("dense_trellis_k6", "trellis_output_n4096_bf16_live")]
    assert len(out_live_entries) == 1, "TP2 K-split output_live twin must be exported for glmf-only builds"
    _, _, op, params, factory = out_live_entries[0]
    assert op == "trellis_output"
    assert params == {"features": 4096, "output_dtype": "bf16", "max_rows": 4096, "live_rows": True}
    assert factory.func is shared.compile_trellis_output_live
    assert factory() == (
        "trellis_transform",
        "compile_trellis_output_aot",
        (),
        {"features": 4096, "output_dtype": "bf16", "max_rows": 4096, "live_rows": True},
    )
    # Every BF16 output of the body has its twin (#882); the LM head's F32 output never does.
    out_live_all = {suf for fam, suf, op_, *_ in work if fam == "dense_trellis_k6" and op_ == "trellis_output" and suf.endswith("_live")}
    assert out_live_all == {f"trellis_output_n{n}_bf16_live" for n in (512, 1024, 1536, 2048, 4096, 6144, 8192, 12288, 16384)}
    # Calling append_live_work a second time (simulating union exports where another family already
    # exported trellis_output_n4096_bf16_live) is idempotent with zero duplicates.
    before = len(work)
    glmf_live.append_live_work(work, ctx)
    assert len(work) == before


@pytest.mark.parametrize("families", [("glmf",), ("step5", "glmf"), ("kimik3", "glm", "glmf", "step5", "hy4", "qwen4moe", "v41")])
def test_every_program_of_the_k6_and_bf16_cores_has_its_live_twin(exporter, monkeypatch, families):
    """#882: a live graph launches the twin of each program the exact step launches. A core twin comes with the twin of
    every input GLM Flash pairs it with, or the engine can't run that matrix live."""
    from types import SimpleNamespace
    from capability_stub import capability_stub
    import live_programs
    import live_programs.glmf as glmf_live
    import live_programs._shared as shared

    for mod_name in ("trellis_linear", "trellis_transform"):
        mod = _Compilers(f"b12x.integration.cuteafd.{mod_name}")
        monkeypatch.setattr(sys.modules["b12x.integration.cuteafd"], mod_name, mod, raising=False)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub(
        supports_dense_fitq=True, supports_dense_fitq_q4k6=True, supports_fused_fitq=True, supports_fitq_a8=True))
    import export_b12x_dense_trellis_k6_aot as dense_aot
    monkeypatch.setattr(glmf_live, "_bootstrap_pinned_sparkinfer", lambda: None)
    monkeypatch.setattr(shared, "_bootstrap_pinned_sparkinfer", lambda: None)

    exact = [("dense_trellis_k6", *item) for item in dense_aot.programs(families=families, input_dtype="bf16")]
    exact += [("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096}, None)
              for k, n in sorted(exporter.draft_bf16_shapes())]
    work = list(exact)
    glmf_live.append_live_work(work, live_programs.LiveExportContext(
        geometries=("dense_trellis_k6",), decode_rows=64, prefill_rows=4096, max_context=131072, context_split="off",
        kv_caches={}, dense_families=families, glmf_wide_decode_rows=128, geometry_context=lambda _g, m: m,
        page_rows=64, args=SimpleNamespace(), props=SimpleNamespace(major=12, minor=0)))
    assert work[:len(exact)] == exact, "exact programs keep their indices"
    added = {f"{family}_{suffix}": params for family, suffix, _, params, _ in work[len(exact):]}
    assert len(added) == len(work) - len(exact) and all(p["live_rows"] is True for p in added.values())
    key = lambda p: (p["input_features"], p["output_features"], p["sharded_side"], p.get("bits", 6), p["codebook"])
    own = {key(p) for p in dense_aot.row_policies(("glmf",)) if p["shape"] != "glmf_lm_head"}
    checked = 0
    for policy in dense_aot.row_policies(families):
        stages = {f"dense_trellis_k6_{policy[name]}_live"
                  for name in ("native_input", "native_program", "output_program")
                  if name in policy}
        if key(policy) not in own:
            continue
        if "fused_program" in policy:
            assert f"dense_trellis_k6_{policy['fused_program']}_live" in added
            continue
        assert stages <= set(added), (policy["shape"], policy["codebook"], stages - set(added))
        assert added[f"dense_trellis_k6_{policy['native_program']}_live"]["max_rows"] == 64
        checked += 1
    assert checked == len([p for p in own if p[3] == 6]) == 54  # 18 K6 body geometries x MCG, MUL1, FITQ q4k6
    bf16 = {(k, n) for name, k, n, _ in dense_aot.GLMF_SHAPES if name != "glmf_lm_head"}
    assert {name for name in added if name.startswith("draft_bf16_")} == {f"draft_bf16_k{k}_n{n}_live" for k, n in bf16}
    assert not [name for name in added if "154880" in name or "lm_head" in name and "fused" not in name]
    # Narrower bit widths from sibling families (Step-5 K4 MTP, V4.1 K3/K4/K5) must not leak into GLM Flash twins.
    assert not [name for name, p in added.items() if p.get("bits") not in (None, 6, 8)]


def test_ling33_inventory_scope(exporter):
    props = types.SimpleNamespace(major=12, minor=0)
    args = exporter.parse_args(["--output-dir", ".", "--geometry", "ling33"])
    assert exporter.validated_geometries(args, props) == ["ling33"]
    with pytest.raises(ValueError, match="SM120"):
        exporter.validated_geometries(args, types.SimpleNamespace(major=12, minor=1))
    for key, value in (("prefill_rows", 64), ("prefill_rows", 128), ("decode_rows", 129)):
        with pytest.raises(ValueError, match="reserves m64/m128"):
            exporter.validated_geometries(types.SimpleNamespace(**{**vars(args), key: value}), props)


def test_cmake_live_row_families_scoping_and_default_qualified(tmp_path):
    """CUTEAFD_LIVE_ROW_FAMILIES replaces CUTEAFD_GLMF_LIVE_ROWS and scopes --live-rows per namespace."""
    top = (ROOT / "native/CMakeLists.txt").read_text()
    assert "CUTEAFD_GLMF_LIVE_ROWS" not in top
    assert 'set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;minimax;dsv4;glm;glm54;ml4;step5;mimo;qwen4;qwen4moe;kimik3;ernie55f;lfm3;hy4;hy4f;muse;ergo;inkling2;glimmer;ling33" CACHE STRING' in top

    default = top.split('set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1].split('"', 1)[0]
    module = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    cases = [
        # (enable_flags, live_families, context_split, expected_live_rows)
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)", "glmf", "OFF", "glmf"),
        # The default list activates only the namespaces of the enabled geometries:
        # lfm3 (#651) reaches the LFM3 export alone and no other family's.
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)", default, "OFF", "glmf"),
        ("set(CUTEAFD_ENABLE_LFM3_AOT ON)", default, "OFF", "lfm3"),
        # ling3 (#506) exports its twins only when a build names the namespace.
        ("set(CUTEAFD_ENABLE_LING3_AOT ON)", default, "OFF", None),
        ("set(CUTEAFD_ENABLE_LING3_AOT ON)", default + ";ling3", "OFF", "ling3"),
        ("set(CUTEAFD_ENABLE_LING33_AOT ON)", default, "OFF", "ling33"),
        ("set(CUTEAFD_ENABLE_LING33_AOT ON)", "all", "OFF", "all"),
        ("set(CUTEAFD_ENABLE_LING33_AOT ON)", "ling3,ling33", "OFF", "ling33"),
        ("set(CUTEAFD_ENABLE_LING3_AOT ON)", "ling3,ling33", "OFF", "ling3"),
        ("set(CUTEAFD_ENABLE_ERNIE55F_AOT ON)", default, "OFF", "ernie55f"),
        # ergo (#651) reaches the Ergo coordinator export alone.
        ("set(CUTEAFD_ENABLE_ERGO_AOT ON)", default, "OFF", "ergo"),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)\nset(CUTEAFD_ENABLE_ERGO_AOT ON)",
         default, "OFF", "glmf,ergo"),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)\nset(CUTEAFD_ENABLE_LFM3_AOT ON)", default, "OFF", "glmf,lfm3"),
        ("set(CUTEAFD_ENABLE_ERNIE55F_AOT ON)", "glmf,ernie55f", "OFF", "ernie55f"),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)\nset(CUTEAFD_ENABLE_ERNIE55F_AOT ON)", "glmf,ernie55f", "OFF", "glmf,ernie55f"),
        ("set(CUTEAFD_ENABLE_GLM_AOT ON)", "glmf", "OFF", None),
        ("set(CUTEAFD_ENABLE_MUSE_AOT ON)", "glmf", "OFF", None),
        ("set(CUTEAFD_ENABLE_HY4_AOT ON)", "hy4,hy4f", "OFF", "hy4"),
        ("set(CUTEAFD_ENABLE_HY4F_AOT ON)", "hy4,hy4f", "OFF", "hy4f"),
        ("set(CUTEAFD_ENABLE_HY4_AOT ON)\nset(CUTEAFD_ENABLE_HY4F_AOT ON)", "hy4,hy4f", "OFF", "hy4,hy4f"),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)", "", "OFF", None),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)", "OFF", "OFF", None),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)", "all", "OFF", "all"),
        ("set(CUTEAFD_ENABLE_GLMF_AOT ON)", "glmf", "ONLY", None),
    ]
    for idx, (enables, live_families, ctx_split, expected) in enumerate(cases):
        source = tmp_path / f"src_{idx}"
        build = tmp_path / f"bld_{idx}"
        source.mkdir()
        (source / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(live_rows_scope NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_GLM_GEOMETRIES "glm;glm2")
set(CUTEAFD_MIMO_GEOMETRIES "mimo")
{enables}
set(CUTEAFD_LIVE_ROW_FAMILIES "{live_families}")
set(CUTEAFD_FITQ_A8_DECODE ling33)
set(CUTEAFD_CONTEXT_SPLIT_AOT "{ctx_split}")
set(CUTEAFD_DSV4_DECODE_ROWS 64)
set(CUTEAFD_DSV4_PREFILL_ROWS 4096)
set(CUTEAFD_GLMF_WIDE_DECODE_ROWS 128)
set(CUTEAFD_DSV4_MAX_CONTEXT 1048576)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{module}")
""")
        result = subprocess.run(
            ["cmake", "-S", str(source), "-B", str(build)],
            capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0, (idx, result.stdout, result.stderr)
        stamp = (build / "dsv4_programs.stamp").read_text().strip()
        argv = stamp.split("|", 1)[1].split(";")
        if "CUTEAFD_ENABLE_LING33_AOT" in enables:
            assert argv[argv.index("--dense-trellis-families") + 1] == "ling33"
            assert argv[argv.index("--fitq-a8-decode-families") + 1] == "ling33"
            assert "dense_trellis_k6" in argv[argv.index("--geometry") + 1].split(",")
        assert "--glmf-live-rows" not in argv
        if expected is None:
            assert "--live-rows" not in argv, (idx, argv)
        else:
            assert argv[argv.index("--live-rows") + 1] == expected, (idx, argv)

    # Configuring an unregistered live-row namespace fails closed at CMake configure time
    # against the exact same python/tools/aot/live_programs/*.py registry as the exporter.
    bad_src = tmp_path / "src_unknown"
    bad_bld = tmp_path / "bld_unknown"
    bad_src.mkdir()
    (bad_src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(live_rows_scope_bad NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_ENABLE_GLMF_AOT ON)
set(CUTEAFD_ENABLE_MIMO_AOT ON)
set(CUTEAFD_MIMO_GEOMETRIES "mimo")
set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;missing_test_namespace")
set(CUTEAFD_CONTEXT_SPLIT_AOT "OFF")
set(CUTEAFD_DSV4_DECODE_ROWS 64)
set(CUTEAFD_DSV4_PREFILL_ROWS 4096)
set(CUTEAFD_GLMF_WIDE_DECODE_ROWS 128)
set(CUTEAFD_DSV4_MAX_CONTEXT 1048576)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{module}")
""")
    bad = subprocess.run(
        ["cmake", "-S", str(bad_src), "-B", str(bad_bld)],
        capture_output=True, text=True, timeout=120,
    )
    assert bad.returncode != 0
    assert "unknown/unregistered namespace 'missing_test_namespace'" in " ".join(bad.stderr.split())


@pytest.mark.parametrize("k3", [False, True])
def test_mimo_live_export_mirrors_only_pro_decode_work(exporter, k3):
    """MiMo Pro twins are the exact decode entries' own partials plus live_rows (no SparkInfer import)."""
    from live_programs import mimo as live

    @dataclasses.dataclass
    class Geometry:
        name: str
        heads: int
        full_kv_heads: int
        swa_kv_heads: int
        dense_inter: int

    g = Geometry("mimo_v2_pro", 128, 8, 8, 16384)
    split = dataclasses.replace(g, heads=64, full_kv_heads=4, swa_kv_heads=4, dense_inter=8192)
    work = [(family, *item) for family, geometry, build in [("mimop", g, exporter.mimo_programs),
            ("mimop2", split, exporter.mimo_head_split_programs), ("mimo", g, exporter.mimo_programs),
            ("mimof", g, exporter.mimo_programs)]
            for item in build(geometry, 64, 4096, 131072, p3c_k3_kv=k3)]
    assert all(isinstance(entry[4], functools.partial) for entry in work)
    exact = list(work)
    live.append_live_work(work, types.SimpleNamespace(geometries=("mimop", "mimop2", "mimo"), decode_rows=64))
    twins = work[len(exact):]
    expected = {(family, stem + "_live") for family, stem, _, _, _ in exact
                if family in ("mimop", "mimop2") and "m4096" not in stem and stem != "head_fp8"}
    assert expected == {(family, stem) for family, stem, *_ in twins}
    assert len(twins) == len(expected)
    by_name = {(family, stem): (params, build) for family, stem, _, params, build in exact}
    for family, stem, op, params, build in twins:
        exact_params, exact_build = by_name[(family, stem[:-len("_live")])]
        params, exact_params = dict(params), dict(exact_params)
        module, function, args, kwargs = build()
        _, exact_function, exact_args, exact_kwargs = exact_build()
        assert (function, args) == (exact_function, exact_args)
        assert args[0] is (g if family == "mimop" else split)
        assert kwargs.pop("live_rows") is True and params.pop("live_rows") is True
        if op == "qkv_post":
            assert kwargs.pop("max_rows") == params.pop("max_rows") == 64
            assert exact_kwargs.pop("max_rows") == exact_params["max_rows"] == 4096
            del exact_params["max_rows"]
        assert kwargs == exact_kwargs and params == exact_params
    # Twice is idempotent; a Flash-only export twins nothing.
    again = list(work)
    live.append_live_work(work, types.SimpleNamespace(geometries=("mimop",), decode_rows=64))
    assert work == again
    flash = [entry for entry in exact if entry[0] == "mimof"]
    live.append_live_work(flash, types.SimpleNamespace(geometries=("mimof",), decode_rows=64))
    assert len(flash) == len([entry for entry in exact if entry[0] == "mimof"])


def test_mimo_live_namespace_imports_no_sparkinfer():
    tree = ast.parse((ROOT / "python/tools/aot/live_programs/mimo.py").read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert imported == {"__future__", "functools", "live_programs"}, imported


def test_mimo_live_twins_are_default_and_sealed_exactly(exporter):
    """CMake and WIP builds export the MiMo twins by default (MiMo V2.6 Pro qualified, #312) and
    placement builds never do; the WIP seal accepts either none or exactly the twins the mimo
    namespace appends, with their exact params."""
    from live_programs import mimo as live
    import live_programs
    assert "mimo" in live_programs.available_namespaces()
    assert 'CUTEAFD_WIP_LIVE_ROW_FAMILIES-glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33}' in (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    assert 'set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;minimax;dsv4;glm;glm54;ml4;step5;mimo;qwen4;qwen4moe;kimik3;ernie55f;lfm3;hy4;hy4f;muse;ergo;inkling2;glimmer;ling33" CACHE STRING' in (ROOT / "native/CMakeLists.txt").read_text()
    assert "--live-rows" not in (ROOT / "scripts/build/placement-jobs.json").read_text()
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/mimo.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2

    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        import wip_aot_scopes
    finally:
        sys.path.remove(str(ROOT / "scripts" / "lib"))
    g = types.SimpleNamespace(name="pro", heads=128, full_kv_heads=8, swa_kv_heads=8, dense_inter=16384)
    work = [(family, *item) for family, build in [("mimop", exporter.mimo_programs),
            ("mimop2", exporter.mimo_head_split_programs), ("mimof", exporter.mimo_programs)]
            for item in build(g, 64, 4096, 131072, p3c_k3_kv=True)]
    entry = lambda f, s, op, params: {"family": f, "name": f"{f}_{s}", "op": op, "params": params}
    exact = [entry(f, s, op, params) for f, s, op, params, _ in work]
    live.append_live_work(work, types.SimpleNamespace(geometries=("mimop", "mimop2", "mimof"), decode_rows=64))
    twins = [entry(f, s, op, params) for f, s, op, params, _ in work[len(exact):]]
    names = {t["name"] for t in twins}
    # Everything engine/live.rs requires for a Pro decode step (both K3 and legacy records).
    for family in ("mimop", "mimop2"):
        for kind in ("full", "swa"):
            assert f"{family}_{kind}_qkv_projection_m64_live" in names
            assert f"{family}_{kind}_qkv_post_kvint8_live" in names
            assert f"{family}_{kind}_attention_kv_i8_decode_m64_live" in names
        assert {f"{family}_o_w8_m64_live", f"{family}_o_m64_live", f"{family}_ffn_m64_live"} <= names
    assert {"mimop_norm_live", "mimop_norm_head_split_live", "mimop_router_scores_live",
            "mimop_expert_input_quant_live"} <= names
    assert not any(n.startswith("mimof") or "m4096" in n or "prefill" in n or "head_fp8" in n for n in names)

    seal = wip_aot_scopes.mimo_live_manifest_ok
    manifest = lambda programs: {"programs": programs}
    assert seal(manifest(exact))
    assert seal(manifest(exact + twins))
    for i in range(len(twins)):
        assert not seal(manifest(exact + twins[:i] + twins[i + 1:])), twins[i]["name"]
    assert not seal(manifest(exact + twins + [twins[0]])), "a duplicate twin"
    for name, family, op in (("mimof_norm_live", "mimof", "norm"), ("mimop_head_fp8_live", "mimop", "head_fp8"),
                             ("mimop_ffn_m4096_live", "mimop", "ffn")):
        extra = {"family": family, "name": name, "op": op, "params": {"live_rows": True}}
        assert not seal(manifest(exact + twins + [extra])), name
    post = next(i for i, t in enumerate(twins) if t["op"] == "qkv_post")
    wrong = dict(twins[post], params={**twins[post]["params"], "max_rows": 4096})
    assert not seal(manifest(exact + twins[:post] + [wrong] + twins[post + 1:])), "qkv_post twin at prefill capacity"
    assert not seal(manifest([p for p in exact if p["name"] != "mimop_norm"] + twins)), "orphan twin"


def test_mimo_bms_pages_export_on_a_bms_pin_without_live_twins(exporter, monkeypatch):
    """#416: a SparkInfer pin with the MiMo BMS kernels adds, per value (`i4m`, `i8:i4m`), the
    full-layer writer and both readers and the geometry family's two seals, under the names
    `mimo_v2/bms.rs` `program_names` binds; the seals compile under that family's prefix. The
    live namespace twins none of them (BMS launches stay exact-row), and an older pin, or a
    worklist without the K3 records, exports none."""
    from live_programs import mimo as live

    g = types.SimpleNamespace(name="mimo_v2_pro", heads=128, full_kv_heads=8, swa_kv_heads=8, dense_inter=16384)
    split = types.SimpleNamespace(name="mimo_v2_pro_tp2", heads=64, full_kv_heads=4, swa_kv_heads=4, dense_inter=8192)

    def work(k3=True):
        return [(family, *item) for family, geometry, build in [("mimop", g, exporter.mimo_programs),
                ("mimop2", split, exporter.mimo_head_split_programs)]
                for item in build(geometry, 64, 4096, 131072, p3c_k3_kv=k3, family=family)]

    assert not any("i4m" in stem for _, stem, *_ in work())
    attention = sys.modules["b12x.integration.cuteafd.mimo_attention"]
    calls = []

    def seals(geometry, *, prefix):
        calls.append((geometry, prefix))
        return {f"{prefix}_{stem}_kv_{tag}": functools.partial(lambda *a: a, prefix, stem, tag)
                for tag in ("i4m", "i8_i4m") for stem in ("bms_seal", "bms_seal_from")}

    monkeypatch.setattr(attention, "mimo_bms_seal_programs", seals, raising=False)
    assert not any("i4m" in stem for _, stem, *_ in work(k3=False))
    calls.clear()
    exact = work()
    assert calls == [(g, "mimop"), (split, "mimop2")]
    bms = {f"{family}_{stem}": (op, params, build) for family, stem, op, params, build in exact if "i4m" in stem}
    expected = set()
    for family in ("mimop", "mimop2"):
        for tag in ("_kv_i4m", "_kv_i8_i4m"):
            expected |= {f"{family}_full_qkv_post{tag}", f"{family}_full_attention{tag}_decode_m64",
                         f"{family}_full_attention{tag}_prefill_m4096", f"{family}_bms_seal{tag}",
                         f"{family}_bms_seal_from{tag}"}
    assert set(bms) == expected
    for name, (op, params, build) in bms.items():
        family = name.split("_", 1)[0]
        kv = "i8:i4m" if "_i8_i4m" in name else "i4m"
        assert params["kind"] == "full" and params["kv"] == kv, name
        if op in ("bms_seal", "bms_seal_from"):
            assert build() == (family, op, kv.replace(":", "_")), name
            continue
        _, function, args, kwargs = build()
        assert args == ((g if family == "mimop" else split),) and kwargs["kv"] == kv and kwargs["kind"] == "full", name
        assert function == ("compile_mimo_qkv_post_aot" if op == "qkv_post" else "compile_mimo_attention_aot"), name
    live.append_live_work(exact, types.SimpleNamespace(geometries=("mimop", "mimop2"), decode_rows=64))
    twins = {f"{family}_{stem}" for family, stem, *_ in exact if stem.endswith("_live")}
    assert twins and not any("i4m" in name for name in twins)
    assert {"mimop_full_qkv_post_kv_i4_live", "mimop2_full_attention_kv_i8_decode_m64_live"} <= twins
    # The WIP seal accepts that manifest: it expects no twin of a BMS program, and still refuses one.
    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        import wip_aot_scopes
    finally:
        sys.path.remove(str(ROOT / "scripts" / "lib"))
    entries = [{"family": family, "name": f"{family}_{stem}", "op": op, "params": params}
               for family, stem, op, params, _ in exact]
    assert wip_aot_scopes.mimo_live_manifest_ok({"programs": entries})
    bms_twin = next(dict(e, name=e["name"] + "_live", params={**e["params"], "live_rows": True, "max_rows": 64})
                    for e in entries if e["name"] == "mimop_full_qkv_post_kv_i4m")
    assert not wip_aot_scopes.mimo_live_manifest_ok({"programs": entries + [bms_twin]})


def test_minimax_bms_pages_export_on_a_bms_pin(exporter):
    """#416: a SparkInfer pin with the MiniMax BMS kernels adds, per value and rank geometry, the
    plane writer, the decode and extend readers (no `_m128`: BMS caps DECODE_ROWS at 64) and both
    seals, under the names `minimax_m3/bms.rs` `program_names` binds; an older pin adds none."""
    spec = importlib.util.spec_from_file_location("export_b12x_p3d_k3_under_test", EXPORTER.parent / "export_b12x_p3d_k3.py")
    p3d = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p3d)
    pack = lambda **kw: ("pack", kw)
    attention = lambda **kw: ("attention", kw)
    assert p3d.minimax_bms_programs(types.SimpleNamespace(), pack, attention, 64, 4096) == []

    def seals(*, heads):
        prefix = "minimax_h2" if heads == 2 else "minimax"
        return {f"{prefix}_{stem}_kv_{tag}": functools.partial(lambda *a: a, heads, stem, tag)
                for tag in ("i4m", "i8_i4m") for stem in ("bms_seal", "bms_seal_from")}

    work = p3d.minimax_bms_programs(types.SimpleNamespace(minimax_bms_seal_programs=seals), pack, attention, 64, 4096)
    names = {exporter.program_stem(family, stem, op): (params, build()) for family, stem, op, params, build in work}
    assert len(names) == len(work) == 20
    expected = {}
    for fmt in ("i4m", "i8:i4m"):
        tag = fmt.replace(":", "_")
        for qh, kvh, suffix, pack_suffix, seal in ((64, 4, "", "", "minimax"), (32, 2, "_h32", "_h2", "minimax_h2")):
            expected[f"minimax_kv_pack{pack_suffix}_kv_{tag}"] = ("pack", {"heads": kvh, "kv_format": fmt})
            for mode, rows in (("decode", 64), ("extend", 4096)):
                expected[f"minimax_attention_{mode}{suffix}_kv_{tag}"] = ("attention", {
                    "max_rows": rows, "max_batch": 64, "mode": mode, "query_heads": qh, "kv_heads": kvh, "kv_format": fmt})
            for stem in ("bms_seal", "bms_seal_from"):
                expected[f"{seal}_{stem}_kv_{tag}"] = (kvh, stem, tag)
    assert {name: call for name, (_, call) in names.items()} == expected


def test_track_a_wide_decode_m128_exports_and_invariance_metadata(exporter):
    """#436 Track A: verify m128 exact & live exports across glmf2, glm5, ml4, and dsv4,
    plus _shared.py invariance invariants (decode_rows=128 / plan_capacity_rows=64)."""
    import live_programs.glmf as glmf_live
    import live_programs._shared as shared

    # 1. glmf2 wide decode (2xRTX GLM 5.3 Flash) and context-split wide decode.
    glmf2_wide = exporter.glmf2_wide_decode_programs(GEOMETRY, 64, 128, 131072)
    glmf2_map = {stem: (op, params, thunk) for stem, op, params, thunk in glmf2_wide}
    assert {
        "kda_m128", "kda_w8_m128", "kda_w8_norm_m128", "kda_w8_f32_m128",
        "kda_commit_m128", "mla_producer_m128", "o_m128",
        "sparse_mla_decode_m128", "ffn_i2048_m128", "ffn_i12288_m128",
    } <= set(glmf2_map)
    assert 'work.append(("glmf2", f"kda_commit_c_m{r}", "kda_commit",' in EXPORTER.read_text()
    for stem in ("kda_w8_m128", "kda_w8_norm_m128", "kda_w8_f32_m128"):
        assert glmf2_map[stem][1].get("decode_gemv_rows") == 128, stem
    assert glmf2_map["kda_m128"][1]["seq_ctas"] == 8
    assert glmf2_map["kda_m128"][1]["decode_tiles"] is True
    assert glmf2_map["sparse_mla_decode_m128"][1]["plan_capacity_rows"] == 64

    # glmf2 live twins include m128_live when wide_rows=128.
    glmf2_live = glmf_live.glmf_head_split_live_programs(GEOMETRY, 64, 131072, page_rows=64, wide_rows=128)
    glmf2_live_stems = {stem for stem, *_ in glmf2_live}
    assert {
        "kda_m128_live", "kda_w8_m128_live", "kda_w8_norm_m128_live", "kda_w8_f32_m128_live",
        "mla_producer_m128_live", "o_m128_live", "sparse_mla_decode_m128_live",
        "sparse_mla_decode_m128_bf16_live", "ffn_i2048_m128_live", "ffn_i12288_m128_live",
    } <= glmf2_live_stems

    # glmf context-split wide decode (exact & live) keeps 64-row split plans under row_caps=[128].
    glmf_ctx_geom = types.SimpleNamespace(**{**vars(GEOMETRY), "index_topk": 2048, "record_bytes": 528,
                                             "page_rows": 64, "kv_page_bytes": 528 * 64})
    ctx_wide = exporter.context_split_wide_decode_programs(glmf_ctx_geom, 64, 128, 131072)
    ctx_wide_map = {stem: params for stem, _, params, _ in ctx_wide}
    assert "scored_index_topk_decode_m128" in ctx_wide_map
    assert "sparse_mla_partial_h0_s1_m128" in ctx_wide_map
    assert "sparse_mla_partial_h0_s4_m128" in ctx_wide_map
    assert ctx_wide_map["sparse_mla_partial_h0_s4_m128"]["row_caps"] == {"188": [64, 128]}
    assert ctx_wide_map["sparse_mla_partial_h0_s1_m128"]["row_caps"] == {"170": [64, 128]}

    ctx_live = glmf_live.glmf_context_split_live_programs(glmf_ctx_geom, 64, 131072, page_rows=64, wide_rows=128)
    ctx_live_stems = {stem for stem, *_ in ctx_live}
    assert {"scored_index_topk_decode_m128_live", "sparse_mla_partial_h0_s4_m128_live",
            "sparse_mla_partial_h0_s4_m128_bf16_live"} <= ctx_live_stems

    # 2. _shared.py real compiler code pins decode_rows / max_skinny_rows / plan_capacity_rows=64.
    shared_src = (ROOT / "python/tools/aot/live_programs/_shared.py").read_text()
    assert "WIDE_DECODE_ROWS = 128" in shared_src
    assert "decode_rows=cap" in shared_src or "decode_rows=128" in shared_src
    assert "plan_capacity_rows=64" in shared_src or "plan_capacity_rows" in shared_src
    assert callable(shared.compile_glmf_kda_w8_m128)
    assert callable(shared.compile_router_scores_m128)
    assert callable(shared.compile_dsv4_compressor_m128)
    assert callable(shared.compile_native_fp8_projection_128)


def test_qwen4moe_bms_pages_export_on_a_bms_pin_with_no_live_twins(exporter, monkeypatch):
    """#412: `qwen4moe_work` exports all 61 core programs (51 base + 10 exact BMS) when
    `qwen4moe_core.program_inventory` accepts `include_bms=True`, keeps 51 on older pins, and
    `live_programs/qwen4moe.py` appends only the 29 non-BMS live twins (zero BMS live twins)."""
    import live_programs.qwen4moe as q4m_live

    kit_spec = importlib.util.spec_from_file_location(
        "package_qwen4moe_program_kit_under_test", ROOT / "scripts/build/package-qwen4moe-program-kit.py"
    )
    kit_mod = importlib.util.module_from_spec(kit_spec)
    kit_spec.loader.exec_module(kit_mod)

    base_inv = {
        name: (64 if (name.endswith("_m64") or name.endswith("_commit")) else 128 if name.endswith("_m128") else 4096,
               lambda n=name: n)
        for name in kit_mod.EXPECTED_CORE_NAMES
    }
    bms_inv = {
        name: (64 if (name.endswith("_m64") or "_bms_seal_kv_" in name) else 4096, lambda n=name: n)
        for name in kit_mod.EXPECTED_BMS_CORE_NAMES
    }

    topo_mod = types.ModuleType("b12x.integration.cuteafd._qwen4moe_topology")
    topo_mod.program_inventory = lambda capacities=(): []
    w8a8_mod = types.ModuleType("b12x.integration.cuteafd.qwen4moe_w8a8")
    w8a8_mod.compile_qwen4moe_w8a8_aot = lambda **kw: kw
    core_mod = types.ModuleType("b12x.integration.cuteafd.qwen4moe_core")
    core_mod.compile_qwen4moe_core = lambda name, *, live_rows=False: (name, live_rows)

    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._qwen4moe_topology", topo_mod)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_w8a8", w8a8_mod)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_core", core_mod)

    # Pre-BMS pin: neither BMS_KV_SUFFIXES nor gqa_bms_seal exposed -> 51 exact programs cleanly.
    core_mod.program_inventory = lambda *, index_tail: dict(base_inv)
    old_work = exporter.qwen4moe_work(("qwen4moe",), 120)
    assert len(old_work) == 51
    assert not any("i4m" in row[1] or "bms_seal" in row[1] for row in old_work)

    # I3 (#1337): BMS-capable pin missing include_bms parameter fails loudly (no silent fallback).
    core_mod.BMS_KV_SUFFIXES = {"i8:i4m": "_kv_i8_i4m", "i4m": "_kv_i4m"}
    with pytest.raises(TypeError, match="include_bms"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    # BMS-capable pin whose program_inventory(include_bms=True) raises propagates loudly.
    def failing_inventory(*, include_bms: bool = False, index_tail: bool):
        raise RuntimeError("broken qwen4moe BMS inventory")

    core_mod.program_inventory = failing_inventory
    with pytest.raises(RuntimeError, match="broken qwen4moe BMS inventory"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    # BMS-capable pin whose program_inventory(include_bms=True) omits a BMS entry fails closed.
    core_mod.program_inventory = lambda *, include_bms=False, index_tail: dict(base_inv)
    with pytest.raises(ValueError, match="incomplete BMS core inventory"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    # BMS-capable pin exposing gqa_bms_seal without BMS_KV_SUFFIXES also fails closed.
    delattr(core_mod, "BMS_KV_SUFFIXES")
    core_mod.gqa_bms_seal = types.ModuleType("b12x.integration.cuteafd.gqa_bms_seal")
    core_mod.program_inventory = lambda *, include_bms=False, index_tail: {**base_inv, **bms_inv}
    with pytest.raises(ValueError, match="empty BMS_KV_SUFFIXES"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    # BMS pin: BMS_KV_SUFFIXES + program_inventory(*, include_bms=False) -> 61 exact programs (51 + 10 BMS).
    core_mod.BMS_KV_SUFFIXES = {"i8:i4m": "_kv_i8_i4m", "i4m": "_kv_i4m"}
    def pin_inventory(*, include_bms: bool = False, index_tail: bool):
        return {**base_inv, **(bms_inv if include_bms else {})}

    core_mod.program_inventory = pin_inventory
    new_work = exporter.qwen4moe_work(("qwen4moe",), 120)
    assert len(new_work) == 61
    stems = {exporter.program_stem(*row[:3]): row for row in new_work}
    assert set(stems) == kit_mod.BMS_CORE_SET
    for name in kit_mod.EXPECTED_BMS_CORE_NAMES:
        family, suffix, op, params, build = stems[name]
        expected_cap = 64 if (name.endswith("_m64") or "_bms_seal_kv_" in name) else 4096
        assert family == "qwen4moe"
        assert suffix == op == name.removeprefix("qwen4moe_")
        assert params == {"max_rows": expected_cap}
        assert build() == (name, False)

    # Live rows append exactly 29 non-BMS twins and zero BMS twins (even if inventory returns BMS).
    live_work = list(new_work)
    ctx = types.SimpleNamespace(
        geometries=("qwen4moe",),
        args=types.SimpleNamespace(context_split_only=False),
        props=types.SimpleNamespace(major=12, minor=0),
    )
    q4m_live.append_live_work(live_work, ctx)
    assert len(live_work) == 90
    twins = [exporter.program_stem(*row[:3]) for row in live_work[61:]]
    assert len(twins) == 29 and set(twins) == {f"{name}_live" for name in kit_mod.LIVE_CORE_BASES}
    assert not any("i4m" in name or "bms_seal" in name for name in twins)

    # Defensive guard: even if program_inventory() returned BMS entries by default, zero BMS twins emit.
    core_mod.program_inventory = lambda *, index_tail: {**base_inv, **bms_inv}
    defensive_work = list(new_work)
    q4m_live.append_live_work(defensive_work, ctx)
    assert len(defensive_work) == 90
    assert not any("i4m" in row[1] or "bms_seal" in row[1] for row in defensive_work[61:])

    # #493 PR 1: S1 pin with RHT_BMS_KV_SUFFIXES exports 64 exact programs (51 base + 10 BMS + 3 i4mr),
    # explicitly filtering out i8:i4mr, and appends still exactly 29 live twins (93 total, zero i4mr_live).
    rht_inv = {
        name: (64 if name.endswith("_m64") else 4096, lambda n=name: n)
        for name in kit_mod.EXPECTED_RHT128_CORE_NAMES
    }
    i8_i4mr_extra = {
        "qwen4moe_attn_post_c_kv_i8_i4mr": (4096, lambda: "i8_i4mr"),
        "qwen4moe_sparse_gqa_kv_i8_i4mr_m64": (64, lambda: "i8_i4mr"),
        "qwen4moe_sparse_gqa_kv_i8_i4mr_m4096": (4096, lambda: "i8_i4mr"),
    }
    core_mod.RHT_BMS_KV_SUFFIXES = {"i8:i4mr": "_kv_i8_i4mr", "i4mr": "_kv_i4mr"}

    # Missing include_rht128 on an RHT pin fails loudly.
    core_mod.program_inventory = pin_inventory
    with pytest.raises(TypeError, match="include_rht128"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    # Incomplete RHT inventory fails closed.
    core_mod.program_inventory = lambda *, include_bms=False, include_rht128=False, index_tail: {**base_inv, **bms_inv}
    with pytest.raises(ValueError, match="incomplete i4mr core inventory"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    def rht_pin_inventory(*, include_bms: bool = False, include_rht128: bool = False, index_tail: bool):
        out = dict(base_inv)
        if include_bms:
            out.update(bms_inv)
        if include_rht128:
            out.update(rht_inv)
            out.update(i8_i4mr_extra)
        return out

    core_mod.program_inventory = rht_pin_inventory
    rht_work = exporter.qwen4moe_work(("qwen4moe",), 120)
    assert len(rht_work) == 64
    rht_stems = {exporter.program_stem(*row[:3]): row for row in rht_work}
    assert set(rht_stems) == kit_mod.BMS_RHT128_CORE_SET
    assert not any("i8_i4mr" in name for name in rht_stems)
    for name in kit_mod.EXPECTED_RHT128_CORE_NAMES:
        family, suffix, op, params, build = rht_stems[name]
        expected_cap = 64 if name.endswith("_m64") else 4096
        assert family == "qwen4moe"
        assert suffix == op == name.removeprefix("qwen4moe_")
        assert params == {"max_rows": expected_cap}
        assert build() == (name, False)

    live_rht_work = list(rht_work)
    q4m_live.append_live_work(live_rht_work, ctx)
    assert len(live_rht_work) == 93
    assert not any("i4m" in row[1] or "bms_seal" in row[1] for row in live_rht_work[64:])


def test_qwen4moe_program_kit_accepts_61_and_90_entry_bms_inventories(tmp_path):
    """`package-qwen4moe-program-kit.py` packages and verifies 61-entry (v2) and 90-entry (v3)
    BMS coordinator kits and rejects partial BMS or BMS live-twin inventories fail-closed."""
    import hashlib
    import struct

    kit_spec = importlib.util.spec_from_file_location(
        "package_qwen4moe_program_kit_test", ROOT / "scripts/build/package-qwen4moe-program-kit.py"
    )
    kit_mod = importlib.util.module_from_spec(kit_spec)
    kit_spec.loader.exec_module(kit_mod)

    def make_elf(e_type: int, e_machine: int) -> bytes:
        buf = bytearray(64)
        buf[:6] = b"\x7fELF\x02\x01"
        struct.pack_into("<HH", buf, 16, e_type, e_machine)
        return bytes(buf)

    native_lib = tmp_path / "libcuteafd_native.so"
    native_lib.write_bytes(make_elf(3, 62))
    lock_path = tmp_path / "sparkinfer.lock.json"
    lock_path.write_text(json.dumps({
        "revision": "32c99937849040ce89c5b7dacd3b4258fbd44c93",
        "source_tree_sha256": "a" * 64,
    }))

    objects_dir = tmp_path / "objects"
    objects_dir.mkdir()
    routed_entries = []
    for rows, units, owned in kit_mod.WIDENED_GEOMETRIES:
        label = f"qwen4moe_fp8_r{rows}_u{units}_n{owned}"
        obj_bytes = make_elf(1, 62) + label.encode()
        (objects_dir / f"{label}.o").write_bytes(obj_bytes)
        obj_sha = kit_mod.sha256_bytes(obj_bytes)
        hdr_bytes = f"/* {label} */\n".encode()
        (objects_dir / f"{label}.h").write_bytes(hdr_bytes)
        hdr_sha = kit_mod.sha256_bytes(hdr_bytes)
        scratch = 4096
        rank_geom = {
            "recipe": kit_mod.PACKAGE, "hidden": 2048, "intermediate": 512, "experts": 256,
            "top_k": 8, "tile_m": 16, "unit_order": "ascending_expert_then_logical_unit",
            "activation": "dynamic_e4m3_f32_k128", "weight_scale": "f32_128x128", "wire": "bf16",
            "max_rows": rows, "units_per_expert": units, "owned_units": owned,
            "scratch_regions": {"main": [0, scratch]},
        }
        receipt_doc = {
            "schema": "qwen4moe.union-rank-program.v1",
            "label": label, "arch": 120, "geometry": rank_geom,
            "scratch_bytes": {"scratch": scratch}, "object_sha256": obj_sha,
            "header_sha256": hdr_sha,
            "abi": {
                "pointers": [[p[k] for k in ("name", "dtype", "shape", "role")]
                             for p in kit_mod.expected_routed_pointers(owned)],
                "scalars": [["rows", "int32"]], "stream": "stream",
            },
            "rank_bindings": [{"world": 1}],
        }
        receipt_bytes = kit_mod.canonical_json_bytes(receipt_doc)
        (objects_dir / f"{label}.rank-receipt.json").write_bytes(receipt_bytes)
        receipt_sha = kit_mod.sha256_bytes(receipt_bytes)
        routed_entries.append({
            "name": kit_mod.expected_table_name(receipt_sha),
            "family": "qwen4moe", "op": "routed_w8a8",
            "params": {"max_rows": rows, "units_per_expert": units, "owned_units": owned},
            "capacity_rows": rows,
            "scratch_bytes_at_capacity": {"scratch": scratch},
            "pointers": kit_mod.expected_routed_pointers(owned),
            "scalars": [{"name": "rows", "type": "int32"}],
            "geometry": {"arch": 120, "receipt_sha256": receipt_sha, "object_sha256": obj_sha, "rank_geometry": rank_geom},
            "object_file": f"{label}.o", "rank_receipt_file": f"{label}.rank-receipt.json",
            "object_sha256": obj_sha,
        })

    def make_core_entry(name: str, *, live: bool = False) -> dict:
        base_name = name.removesuffix("_live")
        cap = 64 if (base_name.endswith("_m64") or base_name.endswith("_commit") or "_bms_seal_kv_" in base_name) else 128 if base_name.endswith("_m128") else 4096
        has_scratch = "sparse_gqa" in base_name
        ptrs = [{"name": "x", "dtype": "bfloat16", "shape": "[rows]", "role": "in"}]
        if has_scratch:
            ptrs.append({"name": "scratch", "dtype": "uint8", "shape": "[scratch_bytes]", "role": "scratch"})
        if live:
            ptrs.append(kit_mod.LIVE_ROWS_OPERAND)
        obj_bytes = make_elf(1, 62) + name.encode()
        (objects_dir / f"{name}.o").write_bytes(obj_bytes)
        return {
            "name": name, "family": "qwen4moe", "op": name.removeprefix("qwen4moe_"),
            "params": {"max_rows": cap, **({"live_rows": True} if live else {})},
            "capacity_rows": cap,
            "scratch_bytes_at_capacity": {"scratch": 16384} if has_scratch else {},
            "pointers": ptrs,
            "scalars": [{"name": "rows", "type": "int32"}],
            "geometry": {"max_rows": cap, **({"live_rows": True} if live else {})},
            "entry": f"_mlir_cuteafd_{name}__entry",
            "object_sha256": hashlib.sha256(obj_bytes).hexdigest(),
        }

    # 1. 61-entry exact+BMS kit (v2 core receipt) packages & verifies.
    manifest_61 = tmp_path / "PROGRAMS_61.json"
    entries_61 = [make_core_entry(n) for n in sorted(kit_mod.BMS_CORE_SET)]
    manifest_61.write_text(json.dumps({"schema": 1, "programs": entries_61 + routed_entries}))
    kit_61 = kit_mod.package_kit(
        role="coordinator", manifest_path=manifest_61, native_lib_path=native_lib,
        output_dir=tmp_path / "kit_61", sparkinfer_lock_path=lock_path, objects_dir=objects_dir,
    )
    assert kit_61["core"]["program_count"] == 61
    kit_mod.verify_kit(role="coordinator", manifest_path=manifest_61, kit_dir=tmp_path / "kit_61",
                       native_lib_path=native_lib, sparkinfer_lock_path=lock_path)

    # 2. 90-entry live+BMS kit (v3 core receipt) packages & verifies.
    manifest_90 = tmp_path / "PROGRAMS_90.json"
    entries_90 = entries_61 + [make_core_entry(f"{n}_live", live=True) for n in sorted(kit_mod.LIVE_CORE_BASES)]
    manifest_90.write_text(json.dumps({"schema": 1, "programs": entries_90 + routed_entries}))
    kit_90 = kit_mod.package_kit(
        role="coordinator", manifest_path=manifest_90, native_lib_path=native_lib,
        output_dir=tmp_path / "kit_90", sparkinfer_lock_path=lock_path, objects_dir=objects_dir,
    )
    assert kit_90["core"]["program_count"] == 90
    core_doc = json.loads((tmp_path / "kit_90/core/core-receipt.json").read_text())
    assert core_doc["schema"] == kit_mod.LIVE_CORE_RECEIPT_SCHEMA
    kit_mod.verify_kit(role="coordinator", manifest_path=manifest_90, kit_dir=tmp_path / "kit_90",
                       native_lib_path=native_lib, sparkinfer_lock_path=lock_path)

    # 3. Partial BMS sets (55 or 83 entries) and BMS live twins fail closed.
    with pytest.raises(ValueError, match="incomplete SM120 core inventory"):
        kit_mod.extract_manifest_qwen4moe(
            {"programs": [e for e in entries_61 if e["name"] != "qwen4moe_bms_seal_kv_i4m"] + routed_entries},
            "coordinator",
        )
    with pytest.raises(ValueError, match="incomplete SM120 core inventory"):
        kit_mod.extract_manifest_qwen4moe(
            {"programs": [e for e in entries_90 if e["name"] != "qwen4moe_bms_seal_kv_i4m"] + routed_entries},
            "coordinator",
        )
    with pytest.raises(ValueError, match="unexpected Qwen4 MoE core program"):
        kit_mod.extract_manifest_qwen4moe(
            {"programs": entries_90 + [make_core_entry("qwen4moe_attn_post_c_kv_i4m_live", live=True)] + routed_entries},
            "coordinator",
        )

    # 4. #493 PR 1: 64-entry exact+BMS+i4mr kit (v2) and 93-entry live+BMS+i4mr kit (v3) package & verify;
    #    partial RHT sets (58/86), duplicate i4mr sealers, and i4mr live twins fail closed.
    manifest_64 = tmp_path / "PROGRAMS_64.json"
    entries_64 = [make_core_entry(n) for n in sorted(kit_mod.BMS_RHT128_CORE_SET)]
    manifest_64.write_text(json.dumps({"schema": 1, "programs": entries_64 + routed_entries}))
    kit_64 = kit_mod.package_kit(
        role="coordinator", manifest_path=manifest_64, native_lib_path=native_lib,
        output_dir=tmp_path / "kit_64", sparkinfer_lock_path=lock_path, objects_dir=objects_dir,
    )
    assert kit_64["core"]["program_count"] == 64
    kit_mod.verify_kit(role="coordinator", manifest_path=manifest_64, kit_dir=tmp_path / "kit_64",
                       native_lib_path=native_lib, sparkinfer_lock_path=lock_path)

    manifest_93 = tmp_path / "PROGRAMS_93.json"
    entries_93 = entries_64 + [make_core_entry(f"{n}_live", live=True) for n in sorted(kit_mod.LIVE_CORE_BASES)]
    manifest_93.write_text(json.dumps({"schema": 1, "programs": entries_93 + routed_entries}))
    kit_93 = kit_mod.package_kit(
        role="coordinator", manifest_path=manifest_93, native_lib_path=native_lib,
        output_dir=tmp_path / "kit_93", sparkinfer_lock_path=lock_path, objects_dir=objects_dir,
    )
    assert kit_93["core"]["program_count"] == 93
    core_doc_93 = json.loads((tmp_path / "kit_93/core/core-receipt.json").read_text())
    assert core_doc_93["schema"] == kit_mod.LIVE_CORE_RECEIPT_SCHEMA
    kit_mod.verify_kit(role="coordinator", manifest_path=manifest_93, kit_dir=tmp_path / "kit_93",
                       native_lib_path=native_lib, sparkinfer_lock_path=lock_path)

    for partial in (
        [e for e in entries_64 if e["name"] != "qwen4moe_sparse_gqa_kv_i4mr_m64"],
        [e for e in entries_93 if e["name"] != "qwen4moe_attn_post_c_kv_i4mr"],
    ):
        with pytest.raises(ValueError, match="incomplete SM120 core inventory"):
            kit_mod.extract_manifest_qwen4moe({"programs": partial + routed_entries}, "coordinator")
    for forbidden in (
        make_core_entry("qwen4moe_attn_post_c_kv_i4mr_live", live=True),
        make_core_entry("qwen4moe_bms_seal_kv_i4mr"),
    ):
        with pytest.raises(ValueError, match="unexpected Qwen4 MoE core program"):
            kit_mod.extract_manifest_qwen4moe({"programs": entries_93 + [forbidden] + routed_entries}, "coordinator")

    # 5. #610: the optional MC compact-core set (7 exact + 6 live twins) packages and verifies beside
    #    every base set (51/61/64 -> 58/68/71 exact, 80/90/93 -> 93/103/106 live); partial compact
    #    sets, a missing compact twin and a gdn_projected_m4096 twin fail closed.
    assert len(kit_mod.EXPECTED_COMPACT_CORE_SET) == 7 and len(kit_mod.LIVE_COMPACT_CORE_SET) == 13
    compact_exact = [make_core_entry(n) for n in kit_mod.EXPECTED_COMPACT_CORE_NAMES]
    compact_live = [make_core_entry(f"{n}_live", live=True) for n in sorted(kit_mod.LIVE_COMPACT_CORE_BASES)]
    base_exact = {51: [make_core_entry(n) for n in sorted(kit_mod.EXPECTED_CORE_SET)], 61: entries_61, 64: entries_64}
    live_twins = [make_core_entry(f"{n}_live", live=True) for n in sorted(kit_mod.LIVE_CORE_BASES)]
    for count, base in base_exact.items():
        for live in (False, True):
            entries = base + compact_exact + (live_twins + compact_live if live else [])
            total = count + 7 + (29 + 6 if live else 0)
            assert len(entries) == total
            manifest = tmp_path / f"PROGRAMS_compact_{total}.json"
            manifest.write_text(json.dumps({"schema": 1, "programs": entries + routed_entries}))
            kit = kit_mod.package_kit(
                role="coordinator", manifest_path=manifest, native_lib_path=native_lib,
                output_dir=tmp_path / f"kit_compact_{total}", sparkinfer_lock_path=lock_path, objects_dir=objects_dir,
            )
            assert kit["core"]["program_count"] == total
            doc = json.loads((tmp_path / f"kit_compact_{total}/core/core-receipt.json").read_text())
            assert doc["schema"] == (kit_mod.LIVE_CORE_RECEIPT_SCHEMA if live else kit_mod.CORE_RECEIPT_SCHEMA)
            assert doc["expected_core_programs"] == total
            assert [row["name"] for row in doc["programs"]] == sorted(e["name"] for e in entries)
            kit_mod.verify_kit(role="coordinator", manifest_path=manifest, kit_dir=tmp_path / f"kit_compact_{total}",
                               native_lib_path=native_lib, sparkinfer_lock_path=lock_path)
    norm = make_core_entry(kit_mod.MTP_NORM)
    norm_live = make_core_entry(f"{kit_mod.MTP_NORM}_live", live=True)
    compact_90 = entries_90 + compact_exact + compact_live
    for entries in (entries_61 + compact_exact + [norm], compact_90 + [norm, norm_live]):
        kit_mod.extract_manifest_qwen4moe({"programs": entries + routed_entries}, "coordinator")
    for partial in (
        entries_61 + [e for e in compact_exact if e["name"] != "qwen4moe_attn_pack"],
        [e for e in compact_90 if e["name"] != "qwen4moe_shared_gate_live"],
        [e for e in compact_90 if e["name"] != "qwen4moe_gdn_projected_m4096"],
        entries_90 + compact_exact,
        compact_90 + [norm], compact_90 + [norm_live], entries_61 + [norm],
    ):
        with pytest.raises(ValueError, match="incomplete SM120 core inventory"):
            kit_mod.extract_manifest_qwen4moe({"programs": partial + routed_entries}, "coordinator")
    with pytest.raises(ValueError, match="unexpected Qwen4 MoE core program"):
        kit_mod.extract_manifest_qwen4moe({"programs": compact_90 + [
            make_core_entry("qwen4moe_gdn_projected_m4096_live", live=True)] + routed_entries}, "coordinator")
    broken_twin = make_core_entry("qwen4moe_attn_gate_live", live=True)
    broken_twin["capacity_rows"] = 64
    with pytest.raises(ValueError, match="incompatible live core ABI"):
        kit_mod.extract_manifest_qwen4moe({"programs": [e for e in compact_90 if e["name"] != broken_twin["name"]]
                                           + [broken_twin] + routed_entries}, "coordinator")


def test_qwen4moe_compact_core_seams_export_only_on_pins_that_offer_them(exporter, monkeypatch):
    """#610: `qwen4moe_work` requests `include_compact=True` (and fails closed on an incomplete
    compact inventory) only when the pinned `program_inventory` accepts it, and
    `live_programs/qwen4moe.py` then adds exactly the 6 compact live twins; older pins are unchanged."""
    import live_programs.qwen4moe as q4m_live

    kit_spec = importlib.util.spec_from_file_location(
        "package_qwen4moe_program_kit_compact", ROOT / "scripts/build/package-qwen4moe-program-kit.py"
    )
    kit_mod = importlib.util.module_from_spec(kit_spec)
    kit_spec.loader.exec_module(kit_mod)
    assert set(exporter.QWEN4MOE_COMPACT_CORE_NAMES) == kit_mod.EXPECTED_COMPACT_CORE_SET

    def capacity(name: str) -> int:
        return 64 if (name.endswith("_m64") or name.endswith("_commit")) else 128 if name.endswith("_m128") else 4096

    base_inv = {name: (capacity(name), None) for name in kit_mod.EXPECTED_CORE_NAMES}
    compact_inv = {name: (capacity(name), None) for name in kit_mod.EXPECTED_COMPACT_CORE_NAMES}
    topo_mod = types.ModuleType("b12x.integration.cuteafd._qwen4moe_topology")
    topo_mod.program_inventory = lambda capacities=(): []
    w8a8_mod = types.ModuleType("b12x.integration.cuteafd.qwen4moe_w8a8")
    w8a8_mod.compile_qwen4moe_w8a8_aot = lambda **kw: kw
    core_mod = types.ModuleType("b12x.integration.cuteafd.qwen4moe_core")
    core_mod.compile_qwen4moe_core = lambda name, *, live_rows=False: (name, live_rows)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._qwen4moe_topology", topo_mod)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_w8a8", w8a8_mod)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.qwen4moe_core", core_mod)
    ctx = types.SimpleNamespace(geometries=("qwen4moe",), args=types.SimpleNamespace(context_split_only=False),
                                props=types.SimpleNamespace(major=12, minor=0))

    # Today's pin: no include_compact parameter -> 51 exact programs and 29 live twins, unchanged.
    core_mod.program_inventory = lambda *, index_tail: dict(base_inv)
    old_work = exporter.qwen4moe_work(("qwen4moe",), 120)
    q4m_live.append_live_work(old_work, ctx)
    assert len(old_work) == 51 + 29
    assert not any("projected" in row[1] or row[1].startswith(("attn_pack", "attn_gate", "shared_")) for row in old_work)

    # A compact-capable pin: +7 exact programs, +6 live twins (no gdn_projected_m4096 twin).
    def compact_pin(*, include_compact: bool = False, index_tail: bool):
        return {**base_inv, **(compact_inv if include_compact else {})}

    core_mod.program_inventory = compact_pin
    work = exporter.qwen4moe_work(("qwen4moe",), 120)
    assert len(work) == 58
    stems = {exporter.program_stem(*row[:3]): row for row in work}
    assert set(stems) == kit_mod.EXPECTED_CORE_SET | kit_mod.EXPECTED_COMPACT_CORE_SET
    for name in kit_mod.EXPECTED_COMPACT_CORE_NAMES:
        family, suffix, op, params, build = stems[name]
        assert family == "qwen4moe" and suffix == op == name.removeprefix("qwen4moe_")
        assert params == {"max_rows": capacity(name)} and build() == (name, False)
    q4m_live.append_live_work(work, ctx)
    twins = {exporter.program_stem(*row[:3]) for row in work[58:]}
    assert twins == {f"{name}_live" for name in kit_mod.LIVE_CORE_BASES | kit_mod.LIVE_COMPACT_CORE_BASES}
    for row in work[58:]:
        if row[1].removesuffix("_live") in {n.removeprefix("qwen4moe_") for n in kit_mod.LIVE_COMPACT_CORE_BASES}:
            assert row[3]["live_rows"] and row[4]() == (f"qwen4moe_{row[1].removesuffix('_live')}", True)

    compact_inv[kit_mod.MTP_NORM] = (4096, None)
    split = exporter.qwen4moe_work(("qwen4moe",), 120)
    q4m_live.append_live_work(split, ctx)
    assert [row[4]() for row in split if row[1].startswith("mtp_norm")] == [
        (kit_mod.MTP_NORM, False), (kit_mod.MTP_NORM, True)
    ]

    # A compact-capable pin whose compact inventory drops a seam fails closed.
    core_mod.program_inventory = lambda *, include_compact=False, index_tail: dict(base_inv)
    with pytest.raises(ValueError, match="incomplete inventory"):
        exporter.qwen4moe_work(("qwen4moe",), 120)

    # BMS + RHT pins combine every opt-in set in one request.
    seen = []
    core_mod.RHT_BMS_KV_SUFFIXES = {"i4mr": "_kv_i4mr"}
    core_mod.BMS_KV_SUFFIXES = {"i4m": "_kv_i4m"}

    def full_pin(*, include_bms=False, include_rht128=False, include_compact=False, index_tail: bool):
        seen.append((include_bms, include_rht128, include_compact))
        out = {**base_inv, **(compact_inv if include_compact else {})}
        if include_bms:
            out.update({f"qwen4moe_{stem}": (4096, None) for stem in (
                "attn_post_c_kv_i4m", "sparse_gqa_kv_i4m_m64", "sparse_gqa_kv_i4m_m4096",
                "bms_seal_kv_i4m", "bms_seal_from_kv_i4m")})
        if include_rht128:
            out.update({name: (4096, None) for name in kit_mod.EXPECTED_RHT128_CORE_NAMES})
        return out

    core_mod.program_inventory = full_pin
    full = exporter.qwen4moe_work(("qwen4moe",), 120)
    assert seen == [(True, True, True)]
    assert kit_mod.EXPECTED_COMPACT_CORE_SET <= {exporter.program_stem(*row[:3]) for row in full}


def test_qwen4moe_fp8_compact_native_projections_match_the_engine_abi(exporter):
    """#613: fp8-compact binds `native_attention_n{N}_k{K}_m{cap}[_f32]` (cuteafd-ffi
    `native_attention::name_scheduled`, row-tiled): per keep-list shape the m64 decode GEMV
    stage and the m4096 prefill stage in BF16, the F32 vocabulary head's m64 decode stage, and
    the m128 GEMV stages only when the build's decode rows exceed 64. Every shape is whole
    128x128 blocks, and another family's identical export is never duplicated."""
    shapes = set(exporter.QWEN4MOE_FP8_CORE_SHAPES)
    # The engine's keep-list (families/qwen4/core.rs compact_core_shape): H2048, GDN conv 8192,
    # value 4096, attention 16x256 with the gate in q, KV 2x256, index (4+1)x128, shared I512.
    assert shapes == {(2048, 2048), (8192, 2048), (4096, 2048), (2048, 4096), (512, 2048), (640, 2048), (2048, 512)}
    assert exporter.QWEN4MOE_FP8_HEAD_SHAPE == (248320, 2048)
    assert all(n % 128 == 0 and k % 128 == 0 for n, k in shapes | {exporter.QWEN4MOE_FP8_HEAD_SHAPE})

    work = exporter.qwen4moe_native_fp8_work(64)
    names = {f"{family}_{suffix}": (op, params, build) for family, suffix, op, params, build in work}
    expected = {f"native_attention_n{n}_k{k}_m{rows}" for n, k in shapes for rows in (64, 4096)}
    expected.add("native_attention_n248320_k2048_m64_f32")
    assert set(names) == expected and len(work) == 15
    for name, (op, params, build) in names.items():
        n, k, rows = (int(part[1:]) for part in name.removeprefix("native_attention_").split("_")[:3])
        assert op == "attention_projection" and params == {"max_rows": rows}
        assert build.func is exporter.compile_native_attention_projection
        assert build.args == (n, k, rows, "f32" if name.endswith("_f32") else "bf16") and not build.keywords

    wide = exporter.qwen4moe_native_fp8_work(128)
    wide_names = {f"{family}_{suffix}": params for family, suffix, _, params, _ in wide}
    added = set(wide_names) - expected
    assert added == {f"native_attention_n{n}_k{k}_m128" for n, k in shapes} | {"native_attention_n248320_k2048_m128_f32"}
    assert all(wide_names[name] == {"max_rows": 128, "decode_rows": 128} for name in added)

    # GLM/Muse already export n8192_k2048 at m64/m4096: those entries are not repeated.
    shared = exporter.qwen4moe_native_fp8_work(64, {"n8192_k2048_m64", "n8192_k2048_m4096"})
    assert {suffix for _, suffix, *_ in shared} == {name.removeprefix("native_attention_") for name in expected} \
        - {"n8192_k2048_m64", "n8192_k2048_m4096"}


def test_pinned_sparkinfer_qwen4_and_dense_qwen_bms_worklist_matches_rust_bindings():
    """CPU-only verification against the real pinned `third_party/sparkinfer` checkout: every one
    of the 40 BMS program names (`qwen4`, `qwen4moe`, `qwen35`, `qwen38` x 2 formats x 5 ops),
    their capacities, ops, params, and exact-row (no-live-twin) invariants match Rust bindings
    without initializing CUDA."""
    sparkinfer_root = ROOT / "third_party" / "sparkinfer"
    if not (sparkinfer_root / "b12x" / "integration" / "cuteafd" / "gqa_bms_seal.py").is_file():
        pytest.skip("third_party/sparkinfer checkout unavailable")
    script = """
import importlib.abc, importlib.machinery, importlib.util, json, sys, types
from pathlib import Path
from types import SimpleNamespace

# CPU-only gate-venv has no GPU wheels (`cutlass`, `cuda`, `triton`, `torch`); stub only those
# external packages so the real pinned `third_party/sparkinfer` Python modules execute unmodified.
class _AnyMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name in ("jit", "kernel", "constexpr", "disable", "no_grad", "inference_mode"):
            return lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
        return _Any
    def __call__(cls, *a, **kw):
        if len(a) == 1 and callable(a[0]) and not kw:
            return a[0]
        return super().__call__()
    def __getitem__(cls, item): return _Any
    def __or__(cls, other): return _Any
    def __ror__(cls, other): return _Any

class _Any(metaclass=_AnyMeta):
    def __init__(self, *a, **kw): pass
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Any
    def __call__(self, *a, **kw): return _Any
    def __getitem__(self, item): return _Any

class _FakeMod(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name in ("jit", "kernel", "constexpr", "disable", "no_grad", "inference_mode"):
            return lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
        if name == "HostTarget":
            return type("HostTarget", (), {
                "_parse_target": staticmethod(lambda t: ("x86_64-unknown-linux-gnu", "x86-64", "")),
                "from_target": classmethod(lambda cls, t: cls()),
            })
        return _Any

class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in ("cutlass", "cuda", "triton", "torch"):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec): return _FakeMod(spec.name)
    def exec_module(self, module): pass

if importlib.util.find_spec("cutlass") is None or importlib.util.find_spec("torch") is None:
    sys.meta_path.insert(0, _StubFinder())
    import cutlass, torch
    cutlass.Float32 = float
    cutlass.Int32 = int
    cutlass.Int64 = int
    torch.cuda.is_initialized = staticmethod(lambda: False)
    torch.finfo = staticmethod(lambda dtype: SimpleNamespace(max=448.0, min=-448.0, eps=0.0625))
    rp = types.ModuleType("b12x._lib.runtime_patches")
    rp.apply_cutlass_runtime_patches = lambda: None
    sys.modules["b12x._lib.runtime_patches"] = rp

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "python" / "tools" / "aot"))
sys.path.insert(0, str(root / "python" / "tools" / "lib"))
sys.path.insert(0, str(root / "third_party" / "sparkinfer"))

import export_b12x_dsv4_aot as exporter
import export_b12x_p3d_k3 as p3d
import live_programs.qwen4 as q4_live
import live_programs.qwen4moe as q4m_live

p3d_work = p3d.programs(("qwen4", "qwen35", "qwen38"), 64, 4096)
q4m_work = exporter.qwen4moe_work(("qwen4moe",), 120)

q4_live_work = []
q4_ctx = SimpleNamespace(
    geometries=("qwen4",),
    decode_rows=64,
    prefill_rows=4096,
    max_context=262144,
    geometry_context=lambda g, c: c,
    args=SimpleNamespace(context_split_only=False),
    props=SimpleNamespace(major=12, minor=0),
)
q4_live.append_live_work(q4_live_work, q4_ctx)

q4m_live_work = []
q4m_ctx = SimpleNamespace(geometries=("qwen4moe",), args=SimpleNamespace(context_split_only=False),
                          props=SimpleNamespace(major=12, minor=0))
q4m_live.append_live_work(q4m_live_work, q4m_ctx)

bms_entries = {}
for row in p3d_work + q4m_work:
    family, suffix, op, params, _ = row
    stem = exporter.program_stem(family, suffix, op)
    if "i4m" in stem or "bms_seal" in stem:
        bms_entries[stem] = {
            "family": family, "op": op, "params": params,
            "capacity": int(params.get("max_rows", 4096)),
        }

cuda_init = False
if "torch" in sys.modules:
    cuda_init = bool(sys.modules["torch"].cuda.is_initialized())

print(json.dumps({
    "bms": bms_entries,
    "q4_live_bms": [exporter.program_stem(*r[:3]) for r in q4_live_work if "i4m" in r[1] or "bms_seal" in r[1]],
    "q4m_live_bms": [exporter.program_stem(*r[:3]) for r in q4m_live_work if "i4m" in r[1] or "bms_seal" in r[1]],
    "q4m_total": len(q4m_work),
    "q4m_live_total": len(q4m_live_work),
    "cuda_initialized": cuda_init,
}))
"""
    import subprocess
    result = subprocess.run(
        [sys.executable, "-B", "-c", script, str(ROOT)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["cuda_initialized"] is False
    assert payload["q4_live_bms"] == []
    assert payload["q4m_live_bms"] == []
    assert payload["q4m_total"] == 64 + 8  # the pinned fork's MC compact-core + MTP norm seams (#610, #1080)
    assert payload["q4m_live_total"] == 29 + 7  # and their seven live decode twins
    bms = payload["bms"]
    expected = {}
    for tag, fmt in (("i4m", "i4m"), ("i8_i4m", "i8:i4m")):
        expected[f"qwen4_attn_post_c_kv_{tag}"] = ("qwen4", "attn_post_c", 4096, {"max_rows": 4096, "kv_format": fmt})
        expected[f"qwen4_sparse_gqa_kv_{tag}_m64"] = ("qwen4", "sparse_gqa", 64, {"max_rows": 64, "kv_format": fmt, "route": "decode"})
        expected[f"qwen4_sparse_gqa_kv_{tag}_m4096"] = ("qwen4", "sparse_gqa", 4096, {"max_rows": 4096, "kv_format": fmt, "route": "prefill"})
        expected[f"qwen4_bms_seal_kv_{tag}"] = ("qwen4", "bms_seal", 64, {"max_rows": 64, "kv_format": fmt, "mode": "staging"})
        expected[f"qwen4_bms_seal_from_kv_{tag}"] = ("qwen4", "bms_seal_from", 4096, {"max_rows": 4096, "kv_format": fmt, "mode": "launch_rows"})

        expected[f"qwen4moe_attn_post_c_kv_{tag}"] = ("qwen4moe", f"attn_post_c_kv_{tag}", 4096, {"max_rows": 4096})
        expected[f"qwen4moe_sparse_gqa_kv_{tag}_m64"] = ("qwen4moe", f"sparse_gqa_kv_{tag}_m64", 64, {"max_rows": 64})
        expected[f"qwen4moe_sparse_gqa_kv_{tag}_m4096"] = ("qwen4moe", f"sparse_gqa_kv_{tag}_m4096", 4096, {"max_rows": 4096})
        expected[f"qwen4moe_bms_seal_kv_{tag}"] = ("qwen4moe", f"bms_seal_kv_{tag}", 64, {"max_rows": 64})
        expected[f"qwen4moe_bms_seal_from_kv_{tag}"] = ("qwen4moe", f"bms_seal_from_kv_{tag}", 4096, {"max_rows": 4096})

        for fam in ("qwen35", "qwen38"):
            expected[f"{fam}_attn_post_kv_{tag}"] = (fam, "attn_post", 4096, {"max_rows": 4096, "kv_format": fmt})
            expected[f"{fam}_full_gqa_kv_{tag}_m64"] = (fam, "full_gqa", 64, {"max_rows": 64, "max_splits": 1, "kv_format": fmt})
            expected[f"{fam}_full_gqa_kv_{tag}_m4096"] = (fam, "full_gqa", 4096, {"max_rows": 4096, "max_splits": 1, "kv_format": fmt})
            expected[f"{fam}_bms_seal_kv_{tag}"] = (fam, "bms_seal", 64, {"max_rows": 64, "kv_format": fmt, "mode": "staging"})
            expected[f"{fam}_bms_seal_from_kv_{tag}"] = (fam, "bms_seal_from", 4096, {"max_rows": 4096, "kv_format": fmt, "mode": "launch_rows"})

    # #493 PR 1: +12 rotated i4mr programs (qwen4 +3, qwen4moe +3, qwen35 +3, qwen38 +3),
    # zero duplicate sealers, zero i8:i4mr.
    expected["qwen4_attn_post_c_kv_i4mr"] = ("qwen4", "attn_post_c", 4096, {"max_rows": 4096, "kv_format": "i4mr"})
    expected["qwen4_sparse_gqa_kv_i4mr_m64"] = ("qwen4", "sparse_gqa", 64, {"max_rows": 64, "kv_format": "i4mr", "route": "decode"})
    expected["qwen4_sparse_gqa_kv_i4mr_m4096"] = ("qwen4", "sparse_gqa", 4096, {"max_rows": 4096, "kv_format": "i4mr", "route": "prefill"})
    expected["qwen4moe_attn_post_c_kv_i4mr"] = ("qwen4moe", "attn_post_c_kv_i4mr", 4096, {"max_rows": 4096})
    expected["qwen4moe_sparse_gqa_kv_i4mr_m64"] = ("qwen4moe", "sparse_gqa_kv_i4mr_m64", 64, {"max_rows": 64})
    expected["qwen4moe_sparse_gqa_kv_i4mr_m4096"] = ("qwen4moe", "sparse_gqa_kv_i4mr_m4096", 4096, {"max_rows": 4096})
    for fam in ("qwen35", "qwen38"):
        expected[f"{fam}_attn_post_kv_i4mr"] = (fam, "attn_post", 4096, {"max_rows": 4096, "kv_format": "i4mr"})
        expected[f"{fam}_full_gqa_kv_i4mr_m64"] = (fam, "full_gqa", 64, {"max_rows": 64, "max_splits": 1, "kv_format": "i4mr"})
        expected[f"{fam}_full_gqa_kv_i4mr_m4096"] = (fam, "full_gqa", 4096, {"max_rows": 4096, "max_splits": 1, "kv_format": "i4mr"})

    assert len(expected) == 52
    assert {k: (v["family"], v["op"], v["capacity"], v["params"]) for k, v in bms.items()} == expected
