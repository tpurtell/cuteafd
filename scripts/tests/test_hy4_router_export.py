"""CPU contract tests for Hy4 and Hy4-flash skinny-GEMV + TMA router exports."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python" / "tools" / "aot" / "export_b12x_hy4_aot.py"

HY4_ROUTER_TILES = ((16, 2, 4, 128), (64, 8, 4, 128))


class _Compilers(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("compile_"):
            return lambda *args, **kwargs: (self.__name__.rsplit(".", 1)[-1], name, args, kwargs)
        raise AttributeError(name)


class _FakeRoutedBf16Projection:
    def __init__(self, n, k, *, out_dtype, max_skinny_rows=None, skinny_tiles_by_rows=()):
        self.n = n
        self.k = k
        self.out_dtype = out_dtype
        self.max_skinny_rows = max_skinny_rows
        self.skinny_tiles_by_rows = tuple(skinny_tiles_by_rows)

    @property
    def exact_row_cap(self):
        return self.max_skinny_rows if self.max_skinny_rows > 0 else 2**31 - 1

    def key(self):
        return (self.n, self.k, self.out_dtype, self.max_skinny_rows, self.skinny_tiles_by_rows)


@pytest.fixture()
def hy4_exporter(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(LOCK_DATA={}))
    torch_stub = types.SimpleNamespace(bfloat16="bf16", float32="f32")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    cutlass_mod = types.ModuleType("cutlass")
    cutlass_mod.Float32 = "cutlass.Float32"
    cutlass_mod.Int32 = "cutlass.Int32"
    cute_mod = types.ModuleType("cutlass.cute")
    cute_mod.Pointer = object
    cute_mod.jit = lambda fn: fn
    cutlass_mod.cute = cute_mod
    monkeypatch.setitem(sys.modules, "cutlass", cutlass_mod)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute_mod)

    cuda_mod = types.ModuleType("cuda")
    cuda_bindings = types.ModuleType("cuda.bindings")
    cuda_driver = types.ModuleType("cuda.bindings.driver")
    cuda_driver.CUstream = object
    cuda_mod.bindings = cuda_bindings
    cuda_bindings.driver = cuda_driver
    monkeypatch.setitem(sys.modules, "cuda", cuda_mod)
    monkeypatch.setitem(sys.modules, "cuda.bindings", cuda_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", cuda_driver)

    skinny_mod = types.ModuleType("b12x.gemm.bf16_gemv._skinny")
    skinny_mod.ROUTER_TILES_BY_ROWS = {(256, 6144): HY4_ROUTER_TILES}
    skinny_mod.RoutedBf16Projection = _FakeRoutedBf16Projection

    common_mod = types.ModuleType("b12x.integration.cuteafd._common")
    common_mod.Operand = lambda name, dtype, shape, role="in", note="": (name, dtype, shape, role, note)
    common_mod.Scalar = lambda name: ("scalar", name)
    common_mod.compile_program = lambda launch, **kwargs: types.SimpleNamespace(launch=launch, **kwargs)

    package = types.ModuleType("b12x.integration.cuteafd")
    pointwise = _Compilers("b12x.integration.cuteafd.pointwise")
    package.pointwise = pointwise
    package._common = common_mod
    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.gemm", types.ModuleType("b12x.gemm"))
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf16_gemv", types.ModuleType("b12x.gemm.bf16_gemv"))
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf16_gemv._skinny", skinny_mod)
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", package)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd.pointwise", pointwise)
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._common", common_mod)

    spec = importlib.util.spec_from_file_location("export_b12x_hy4_aot_under_test", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("tp", [1, 2])
def test_hy4_router_exports_routed_bf16_projection_with_tuned_tiles(hy4_exporter, tp):
    projs = hy4_exporter.hy4_builders(tp, "projections")
    prog = projs["router"]()
    proj = prog.launch.proj
    assert isinstance(proj, _FakeRoutedBf16Projection)
    assert (proj.n, proj.k, proj.out_dtype, proj.max_skinny_rows) == (256, 6144, "cutlass.Float32", 64)
    assert proj.skinny_tiles_by_rows == HY4_ROUTER_TILES
    assert prog.name == "hy4_router_scores"
    assert [op[0] for op in prog.operands] == ["x", "w", "logits"]
    assert [op[1] for op in prog.operands] == ["bf16", "bf16", "f32"]
    assert prog.scalars == (("scalar", "rows"),)
    assert prog.geometry == {
        "hidden": 6144,
        "experts": 256,
        "skinny_max_rows": 64,
        "exact_row_cap": 64,
    }


@pytest.mark.parametrize("flash", [False, True])
def test_router_live_twin_appends_the_live_rows_pointer_and_keeps_the_route(hy4_exporter, monkeypatch, flash):
    live_rows = types.ModuleType("b12x.integration.cuteafd._live_rows")
    live_rows.live_rows_operand = lambda: ("live_rows_ptr", "i32", "[1]", "in", "")
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd._live_rows", live_rows)
    projs = (hy4_exporter.builders if flash else hy4_exporter.hy4_builders)(1, "projections")
    exact, live = projs["router"](), projs["router"](live_rows=True)
    assert live.name == exact.name == "hy4_router_scores"
    assert [op[0] for op in live.operands] == ["x", "w", "logits", "live_rows_ptr"]
    assert live.operands[:3] == exact.operands and live.scalars == exact.scalars
    assert live.key == exact.key + ("live_rows",)
    assert live.geometry == {**exact.geometry, "live_rows": True}
    assert (live.launch.proj.n, live.launch.proj.k) == (exact.launch.proj.n, exact.launch.proj.k)
    assert live.launch.proj.skinny_tiles_by_rows == exact.launch.proj.skinny_tiles_by_rows


@pytest.mark.parametrize("tp", [1, 2])
def test_hy4_flash_router_exports_routed_bf16_projection_with_generic_skinny(hy4_exporter, tp):
    projs = hy4_exporter.builders(tp, "projections")
    prog = projs["router"]()
    proj = prog.launch.proj
    assert isinstance(proj, _FakeRoutedBf16Projection)
    assert (proj.n, proj.k, proj.out_dtype, proj.max_skinny_rows) == (512, 3072, "cutlass.Float32", 64)
    assert proj.skinny_tiles_by_rows == ()
    assert prog.name == "hy4_router_scores"
    assert [op[0] for op in prog.operands] == ["x", "w", "logits"]
    assert [op[1] for op in prog.operands] == ["bf16", "bf16", "f32"]
    assert prog.scalars == (("scalar", "rows"),)
    assert prog.geometry == {
        "hidden": 3072,
        "experts": 512,
        "skinny_max_rows": 64,
        "exact_row_cap": 64,
    }


@pytest.mark.parametrize("tp", [1, 2])
def test_hy4_and_hy4_flash_wide_decode_router_exports_128_cap(hy4_exporter, tp):
    for family, hidden, experts, tiles in (
        ("hy4", 6144, 256, HY4_ROUTER_TILES),
        ("hy4f", 3072, 512, ()),
    ):
        entries = {
            name: (op, params, factory)
            for name, op, params, factory in hy4_exporter.wide_decode_programs(family, tp, 64, 128, 262144)
        }
        assert "router_m128" in entries
        op, params, factory = entries["router_m128"]
        assert op == "router" and params == {"max_rows": 128, "skinny_max_rows": 128}
        prog = factory()
        proj = prog.launch.proj
        assert isinstance(proj, _FakeRoutedBf16Projection)
        assert (proj.n, proj.k, proj.out_dtype, proj.max_skinny_rows) == (experts, hidden, "cutlass.Float32", 128)
        assert proj.skinny_tiles_by_rows == tiles
        assert prog.geometry["skinny_max_rows"] == 128 and prog.geometry["exact_row_cap"] == 128
        assert "mla_sink_gate_uv_dsa_m128" in entries
        if family == "hy4f":
            assert {"mla_sink_gate_uv_swa_m128", "mla_swa_decode_bf16_m128", "mla_swa_decode_fp8_m128"} <= set(entries)
        else:
            assert "index_topk_decode_m128" in entries
            if tp == 2:
                assert "scored_index_topk_decode_m128" in entries


@pytest.mark.parametrize(
    "family,hidden,experts",
    [("hy4", 6144, 256), ("hy4_flash", 3072, 512)],
)
def test_hy4_program_loaders_require_router_logits_abi(family, hidden, experts):
    src = (ROOT / f"rust/crates/cuteafd-family-hy4/src/families/{family}/programs.rs").read_text()
    assert 'load("router", &["x", "w", "logits"])?' in src
    assert f"validate_router_spec(proj_router.spec(), {hidden}, {experts})?" in src
    assert 'load("router_m128", &["x", "w", "logits"])?' in src
    assert f"p.spec(), {hidden}, {experts}, ROUTER_WIDE_SKINNY_MAX_ROWS" in src


@pytest.mark.parametrize("family,tp", [("hy4", 1), ("hy42", 2), ("hy4f", 1), ("hy4f2", 2)])
def test_live_registry_keeps_projection_shape_dtype_and_exact_tail(hy4_exporter, monkeypatch, family, tp):
    monkeypatch.syspath_prepend(str(EXPORTER.parent))
    namespace = "hy4f" if family.startswith("hy4f") else "hy4"
    registry = __import__("live_programs." + namespace, fromlist=["append_live_work"])
    builders = hy4_exporter.builders if family.startswith("hy4f") else hy4_exporter.hy4_builders
    projections = builders(tp, "projections")
    entries = [(family, name, name, {"max_rows": 64}, build) for name, build in projections.items()]
    entries.append((family, "draft_proj_gate_up", "projection", {}, None))
    ctx = types.SimpleNamespace(geometries=(family,))
    registry.append_live_work(entries, ctx)
    live = {name: (params, build) for _, name, _, params, build in entries if name.endswith("_live")}
    assert set(live) == {name + "_live" for name in projections}
    for name, (params, build) in live.items():
        if name == "router_live":  # the exporter's own router compiler (live form tested above)
            assert params == {"max_rows": 64, "live_rows": True}
            continue
        exact_op, exact_compiler, args, kwargs = projections[name.removesuffix("_live")]()
        assert build() == (exact_op, exact_compiler, args, dict(kwargs, live_rows=True))
        assert params == {"max_rows": 64, "live_rows": True}


@pytest.mark.parametrize("namespace,tp", [("hy4", 1), ("hy4", 2), ("hy4f", 1), ("hy4f", 2)])
def test_live_integer_mla_records_preserve_heads_layout_and_capacity(hy4_exporter, monkeypatch, namespace, tp):
    monkeypatch.syspath_prepend(str(EXPORTER.parent))
    mla = _Compilers("b12x.integration.cuteafd.hy4_mla")
    mla.Hy4MlaGeometry = dict
    monkeypatch.setitem(sys.modules, mla.__name__, mla)
    registry = __import__("live_programs." + namespace, fromlist=["append_live_work"])
    family = namespace + ("2" if tp == 2 else "")
    records = [("i4:i8", "i4_i8"), ("i8:bf16", "i8")]
    builders = hy4_exporter.kv_builders(
        namespace, tp, records, decode_rows=48, max_rows=512, max_context=16384,
    )
    entries = [(family, name, name, {"kv_cache": kv}, build) for name, (kv, build) in builders.items()]
    registry.append_live_work(entries, types.SimpleNamespace(geometries=(family,)))
    live = {name: (params, build) for _, name, _, params, build in entries if name.endswith("_live")}
    target = {name for name in builders if name.startswith(("mla_rank_norm_pack_", "mla_dsa_", "mla_swa_decode_"))}
    assert set(live) == {name + "_live" for name in target}
    for name in target:
        params, build = live[name + "_live"]
        kv, exact_builder = builders[name]
        op, compiler, (geometry,), attrs = exact_builder()
        assert params == {"kv_cache": kv, "live_rows": True}
        assert geometry["kv_cache"] == kv
        assert build() == (op, compiler, (geometry,), dict(attrs, live_rows=True))
        if name.startswith("mla_swa_decode_"):
            assert geometry["window_size"] == 512
            assert geometry["heads"] == 64 // tp
            assert attrs["max_rows"] == 48
        if name.startswith("mla_dsa_partial_"):
            assert geometry["heads"] == 2 * attrs["head_count"]
            assert attrs["head_begin"] in (0, attrs["head_count"])
