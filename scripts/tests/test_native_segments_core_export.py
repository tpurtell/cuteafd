"""The native core-only merged-wave program (#667) shares the segments program's ABI.

Compressed (FP8/NVFP4) Spark replies merge by running the ordered pipeline once
(`native_experts_*_segments_core`) and then each member's own
`expert_reply_native_*` producer over its rows of the `partial` FP32 route
plane. The worker binds the core with the segments operand names minus
`output_rows` and serves both from one arena, so both programs must declare the
same operands, scratch planes and geometry. No GPU or CuTe needed: the pinned
SparkInfer and CuteAFD compile functions run against recording stand-ins.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
PIPELINE = ROOT / "third_party/sparkinfer/b12x/moe/_shared/kernels/v4_stream_pipeline.py"
NATIVE_REPLY = ROOT / "python/tools/lib/native_reply.py"
EXPORTER = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"


def functions(path, names, namespace):
    """Execute only the named top-level functions of `path` in `namespace`."""
    tree = ast.parse(path.read_text())
    body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert sorted(node.name for node in body) == sorted(names), path
    exec(compile(ast.Module(body=body, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def recorder():
    def operand(name, dtype, shape, role="in", align=16):
        return SimpleNamespace(name=name, dtype=dtype, shape=shape, role=role, align=align)
    def program(launch, **kw):
        return SimpleNamespace(launch=launch, **kw)
    torch = SimpleNamespace(int64="i64", uint32="u32", int32="i32", float32="f32", uint8="u8")
    return operand, program, torch


@pytest.mark.parametrize("hidden,experts,width,scale_codes", [
    (5120, 384, 512, True), (4096, 256, 1024, False), (7168, 384, 768, False)])
def test_core_program_matches_segments_program_minus_the_row_scatter(monkeypatch, hidden, experts, width, scale_codes):
    import sys
    operand, program, torch = recorder()
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._common",
                        SimpleNamespace(Operand=operand, Scalar=lambda name: name, compile_program=program))
    # The pinned plane specs, sized by recording stand-ins for the tile census.
    pipeline = functions(PIPELINE, ["stream_scratch_specs", "stream_scratch_layout", "compile_v4_stream_segments_aot"], {
        "meta_words": lambda experts, tiles: 4 * experts + 2 * tiles,
        "stream_max_tiles": lambda experts, pairs: (pairs + 127) // 128 + min(pairs, experts),
        "mxfp8_down_row_bytes": lambda width: width + width // 32,
        "V4StreamSegments": lambda capacity, **kw: SimpleNamespace(kind="segments", capacity=capacity, **kw)})
    monkeypatch.setitem(sys.modules, "b12x.moe._shared.kernels.v4_stream_pipeline", SimpleNamespace(
        V4StreamPipeline=lambda capacity, **kw: SimpleNamespace(kind="pipeline", capacity=capacity, **kw),
        stream_scratch_specs=pipeline["stream_scratch_specs"], stream_scratch_layout=pipeline["stream_scratch_layout"]))
    core = functions(NATIVE_REPLY, ["compile_native_segments_core_aot"], {
        "Operand": operand, "Scalar": lambda name: name, "compile_program": program, "torch": torch,
        "NativeSegmentsCore": lambda pipeline: SimpleNamespace(kind="core", pipeline=pipeline)})
    kw = dict(hidden=hidden, intermediate=width, experts=experts, topk=6, scale_codes=scale_codes)
    segments = pipeline["compile_v4_stream_segments_aot"](**kw)
    ours = core["compile_native_segments_core_aot"](**kw)

    names = [o.name for o in segments.operands]
    assert names[-1] == "output_rows" and [o.name for o in ours.operands] == names[:-1]
    assert [(o.dtype, o.shape, o.role, o.align) for o in ours.operands] == \
        [(o.dtype, o.shape, o.role, o.align) for o in segments.operands[:-1]]
    assert next(o for o in ours.operands if o.name == "partial").role == "scratch"
    assert {name: size(8192) for name, size in ours.scratch.items()} == \
        {name: size(8192) for name, size in segments.scratch.items()}
    assert ours.geometry == segments.geometry and ours.geometry["row_addresses"] is True
    assert ours.scalars == segments.scalars == ("rows",)
    # The core is the pipeline the segments program wraps, with its row-addressed input gather.
    pipeline_ = ours.launch.pipeline
    assert ours.launch.kind == "core" and pipeline_.kind == "pipeline" and pipeline_.row_addresses is True
    assert (pipeline_.capacity, pipeline_.scale_codes) == (8192, scale_codes)
    assert ours.key != segments.key and ours.name != segments.name


def test_core_wrapper_parameters_are_the_operand_names():
    """The exporter checks the generated C wrapper's parameters against the operand names."""
    import inspect
    namespace = {"cute": SimpleNamespace(jit=lambda f: f, Pointer=object), "Int32": int,
                 "cuda": SimpleNamespace(CUstream=object)}
    tree = ast.parse(NATIVE_REPLY.read_text())
    body = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "NativeSegmentsCore"]
    exec(compile(ast.Module(body=body, type_ignores=[]), str(NATIVE_REPLY), "exec"), namespace)
    calls = []
    core = namespace["NativeSegmentsCore"](lambda *args: calls.append(args))
    names = list(inspect.signature(core.__call__).parameters)
    assert names == ["input_rows", "w13", "s13", "w2", "s2", "ids", "routing", "meta", "pair_row", "pair_pos",
                     "act", "grouped_routing", "grouped_route", "partial", "rows", "stream"]
    core(*names)
    assert calls == [tuple(names)]


def test_core_programs_export_only_beside_release_reply_producers():
    tree = ast.parse(EXPORTER.read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.If)
             and "CUTEAFD_BUILD_KIND" in ast.unparse(node.test) and "release" in ast.unparse(node.test)]
    core = [node for node in calls if "_segments_core" in ast.unparse(node)]
    replies = [node for node in calls if "compile_native_reply_aot" in ast.unparse(node)]
    assert len(core) == 1 and len(replies) == 1
    source = ast.unparse(core[0])
    assert 'f"{family}_w{width}_segments_core"' in source.replace("'", '"')
    assert "compile_native_segments_core_aot" in source and "scale_codes=f == \"v41\"" in source.replace("'", '"')
