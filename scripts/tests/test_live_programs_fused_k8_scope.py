"""Full multi-family release-scope regression tests for fused K8 dense-trellis live programs (#806).

Enumerates dense-trellis exact and ``*_live`` programs under the full multi-family release scope
(``scripts/bench/release-smoke-v7.json --scope all`` and all 12 ``dense_family_scopes`` together
with ``CUTEAFD_LIVE_ROW_FAMILIES`` from ``native/CMakeLists.txt``) and validates every emitted
``trellis_linear_fused`` and ``trellis_linear`` entry directly against the pinned SparkInfer
``fused_geometry(...)`` and ``geometry(...)`` validators — on CPU, without CUDA/CuTe or GPU.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import importlib.util
from pathlib import Path
import re
import sys
import types

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
SPARKINFER_B12X = ROOT / "third_party" / "sparkinfer" / "b12x"


class _StubCompilers(types.ModuleType):
    """Stub SparkInfer module whose ``compile_*`` entry points record their call."""

    def __getattr__(self, name: str):
        if name.startswith("compile_"):
            return lambda *args, _name=name, **kwargs: (self.__name__.rsplit(".", 1)[-1], _name, args, kwargs)
        raise AttributeError(name)


def _exec_ast_symbols(source: Path, *, names: set[str], extra_scope: dict | None = None) -> dict:
    """Evaluate pure-Python top-level assignments and functions without importing CUDA/CuTe."""
    tree = ast.parse(source.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
    scope = dict(extra_scope or {})
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(source), "exec"), scope)
    return scope


def _load_sparkinfer_trellis_validators(monkeypatch):
    """Load real ``geometry`` and ``fused_geometry`` from pinned SparkInfer ``trellis_linear.py``."""
    fitq_py = SPARKINFER_B12X / "gemm" / "trellis_linear" / "_fitq.py"
    fused_k8_py = SPARKINFER_B12X / "gemm" / "trellis_linear" / "_fused_k8.py"
    wide_input_py = SPARKINFER_B12X / "gemm" / "trellis_linear" / "_wide_input.py"
    trellis_aot_py = SPARKINFER_B12X / "integration" / "cuteafd" / "trellis_linear.py"
    if not trellis_aot_py.is_file():
        pytest.skip(f"pinned SparkInfer submodule not checked out at {SPARKINFER_B12X}")

    fitq_scope = _exec_ast_symbols(
        fitq_py,
        names={"FITQ_T4", "FITQ_T6", "FITQ_PLAIN8", "FITQ_Q4K6", "FITQ_BITS", "FITQ_CODEBOOKS", "is_fitq"},
    )
    fused_k8_scope = _exec_ast_symbols(
        fused_k8_py,
        names={"FUSED_DECODE_MAX_ROWS", "fused_scratch_bytes"},
    )
    for mod_name in ("b12x", "b12x.gemm", "b12x.gemm.trellis_linear"):
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            mod.__path__ = []
            monkeypatch.setitem(sys.modules, mod_name, mod)
    fused_mod = types.ModuleType("b12x.gemm.trellis_linear._fused_k8")
    fused_mod.FUSED_DECODE_MAX_ROWS = fused_k8_scope["FUSED_DECODE_MAX_ROWS"]
    fused_mod.fused_scratch_bytes = fused_k8_scope["fused_scratch_bytes"]
    monkeypatch.setitem(sys.modules, fused_mod.__name__, fused_mod)
    if wide_input_py.is_file():
        wide_scope = _exec_ast_symbols(wide_input_py, names={"BLOCK", "MAX_ROTATION", "check_rotation"})
        wide_mod = types.ModuleType("b12x.gemm.trellis_linear._wide_input")
        wide_mod.BLOCK, wide_mod.check_rotation = wide_scope["BLOCK"], wide_scope["check_rotation"]
        monkeypatch.setitem(sys.modules, wide_mod.__name__, wide_mod)

    trellis_scope = _exec_ast_symbols(
        trellis_aot_py,
        names={"ABI_VERSION", "CTAS_PER_SM", "geometry", "_wide_rotation", "fused_geometry"},
        extra_scope=fitq_scope,
    )
    return trellis_scope["geometry"], trellis_scope["fused_geometry"]


def _cmake_live_row_families() -> tuple[str, ...]:
    cmake = (ROOT / "native" / "CMakeLists.txt").read_text()
    match = re.search(r'set\(CUTEAFD_LIVE_ROW_FAMILIES "([^"]+)" CACHE STRING', cmake)
    assert match is not None, "CUTEAFD_LIVE_ROW_FAMILIES not found in native/CMakeLists.txt"
    return tuple(match.group(1).split(";"))


def _release_v7_dense_families() -> tuple[str, ...]:
    """Derive the dense-trellis families enabled by ``release-smoke-v7.json --scope all``."""
    spec = importlib.util.spec_from_file_location("release_scope_under_test", ROOT / "scripts/build/release-scope.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    env, _ = rs.derive(ROOT, ROOT / "scripts/bench/release-smoke-v7.json", scope="all", environ={})
    # Exact CMake CUTEAFD_ENABLE_*_AOT -> CUTEAFD_DENSE_TRELLIS_FAMILIES mapping (dsv4_programs.cmake)
    # canonicalized in export_b12x_dsv4_aot.dense_family_scopes order.
    switch_map = (
        ("kimik3", "CUTEAFD_RELEASE_KIMIK3_AOT"),
        ("glm", "CUTEAFD_RELEASE_GLM_AOT"),
        ("glmf", "CUTEAFD_RELEASE_GLMF_AOT"),
        ("step5", "CUTEAFD_RELEASE_STEP5_AOT"),
        ("muse", "CUTEAFD_RELEASE_MUSE_AOT"),
        ("ml4", "CUTEAFD_RELEASE_ML4_AOT"),
        ("inkling2", "CUTEAFD_RELEASE_INKLING2_AOT"),
        ("hy4f", "CUTEAFD_RELEASE_HY4F_AOT"),
        ("hy4", "CUTEAFD_RELEASE_HY4_AOT"),
        ("ernie55f", "CUTEAFD_RELEASE_ERNIE55F_AOT"),
        ("ergo", "CUTEAFD_RELEASE_ERGO_AOT"),
        ("qwen4moe", "CUTEAFD_RELEASE_QWEN4_MOE_AOT"),
    )
    enabled = tuple(family for family, key in switch_map if env.get(key) == "ON")
    assert {"glmf", "step5", "muse", "glm", "kimik3", "ml4", "ernie55f", "hy4", "hy4f", "inkling2"} <= set(enabled)
    return enabled


_RELEASE_V7_DENSE_FAMILIES: tuple[str, ...] | None = None


def _cached_release_v7_dense_families() -> tuple[str, ...]:
    global _RELEASE_V7_DENSE_FAMILIES
    if _RELEASE_V7_DENSE_FAMILIES is None:
        _RELEASE_V7_DENSE_FAMILIES = _release_v7_dense_families()
    return _RELEASE_V7_DENSE_FAMILIES


@contextmanager
def _isolated_aot_env(monkeypatch, *, dense_fitq: bool, fused_fitq: bool, fitq_a8: bool, wide: bool | None = None):
    """Import dense-trellis exporter and ``live_programs`` with stub SparkInfer compilers,
    restoring newly imported AOT/live modules on exit so tests remain order-independent."""
    before_modules = set(sys.modules)
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    pinned = types.ModuleType("_pinned_sparkinfer")
    pinned.REVISION = "test"
    caps = capability_stub(supports_dense_fitq=dense_fitq, supports_dense_fitq_q4k6=dense_fitq,
                           supports_fused_fitq=fused_fitq, supports_fitq_a8=fitq_a8, supports_wide_rotation=dense_fitq if wide is None else wide)
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)

    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32, torch.uint32, torch.uint8 = "bf16", "f32", "u32", "u8"
    monkeypatch.setitem(sys.modules, "torch", torch)

    for pkg in ("b12x", "b12x.integration", "b12x.integration.cuteafd"):
        mod = types.ModuleType(pkg)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, pkg, mod)
    cuteafd = sys.modules["b12x.integration.cuteafd"]
    for sub in (
        "trellis_linear",
        "trellis_transform",
        "pointwise",
        "region_attention",
        "region_selection",
        "cache_transactions",
        "dsv4_ffn",
        "rope",
        "muse",
        "_muse_attention",
        "muse_tp",
    ):
        mod = _StubCompilers(f"b12x.integration.cuteafd.{sub}")
        setattr(cuteafd, sub, mod)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    prefixes = ("export_b12x_", "live_programs")
    for name in list(sys.modules):
        if name == "live_programs" or name.startswith(("export_b12x_", "live_programs.")):
            monkeypatch.delitem(sys.modules, name, raising=False)

    try:
        import export_b12x_dense_trellis_k6_aot as dense_aot
        import live_programs

        yield dense_aot, live_programs
    finally:
        for name in list(sys.modules):
            if name not in before_modules and (
                name == "live_programs"
                or name.startswith(prefixes)
                or name.startswith(("b12x.", "live_programs."))
            ):
                sys.modules.pop(name, None)


def _validate_trellis_entry(op: str, params: dict, geometry_fn, fused_geometry_fn, label: str) -> None:
    if op == "trellis_linear_fused":
        fused_geometry_fn(
            params["input_features"],
            params["output_features"],
            bits=params["bits"],
            codebook=params["codebook"],
            sharded_side=params["sharded_side"],
            max_rows=params["max_rows"],
            input_dtype=params["input_dtype"],
            output_dtype=params["output_dtype"],
        )
        assert params.get("bits") == 8, f"{label}: fused trellis must be K8, got {params}"
        assert params.get("codebook") not in ("fitq_t4", "fitq_t6"), f"{label}: illegal FITQ fused codebook {params}"
    elif op == "trellis_linear":
        geometry_fn(
            params["input_features"],
            params["output_features"],
            bits=params.get("bits", 6),
            codebook=params["codebook"],
            sharded_side=params.get("sharded_side", 1),
            rotation_count=params.get("rotation_count", 1),
            max_rows=params.get("max_rows", 4096),
            groups=params.get("groups", 1),
            input_dtype=params.get("input_dtype", "bf16"),
            compact_head_shard=params.get("compact_head_shard", False),
        )


def _full_live_context(live_programs, dense_families):
    """An export of ``dense_families`` with every geometry that has dense-trellis live programs."""
    # Activate every geometry that triggers dense-trellis live emission across CUTEAFD_LIVE_ROW_FAMILIES
    # (glmf, glm, ml4, step5, kimik3, ernie55f, hy4, hy4f, muse, inkling2, plus all other namespaces).
    geometries = (
        "dense_trellis_k6",
        "step5",
        "step52",
        "muse",
        "muse2",
        "ernie55f",
        "inkling2",
        "hy4",
        "hy42",
        "hy4f",
        "hy4f2",
    )
    return live_programs.LiveExportContext(
        geometries=geometries,
        decode_rows=64,
        prefill_rows=4096,
        max_context=1 << 20,
        context_split="off",
        kv_caches={},
        dense_families=dense_families,
        glmf_wide_decode_rows=128,
        geometry_context=lambda _name, cap: cap,
        page_rows=64,
        args=types.SimpleNamespace(context_split_only=False, p3c_k3_kv=False),
        props=types.SimpleNamespace(major=12, minor=0),
    )


def test_pinned_sparkinfer_fused_geometry_rejects_fitq_t6(monkeypatch):
    """Sanity check: real SparkInfer ``fused_geometry`` rejects ``bits=8, codebook='fitq_t6'``."""
    _geometry, fused_geometry = _load_sparkinfer_trellis_validators(monkeypatch)
    with pytest.raises(ValueError, match="fused trellis decode requires K8, mcg/mul1/fitq_plain8, and sharded_side 1/2"):
        fused_geometry(
            4096,
            12288,
            bits=8,
            codebook="fitq_t6",
            sharded_side=1,
            max_rows=129,
            input_dtype="bf16",
            output_dtype="bf16",
        )
    result = fused_geometry(
        4096,
        12288,
        bits=8,
        codebook="fitq_plain8",
        sharded_side=1,
        max_rows=129,
        input_dtype="bf16",
        output_dtype="bf16",
    )
    assert result["bits"] == 8 and result["codebook"] == "fitq_plain8"


@pytest.mark.parametrize(
    "fitq_label,dense_fitq,fused_fitq",
    [
        ("fitq_fused_on", True, True),
        ("fitq_unfused_only", True, False),
        ("fitq_off", False, False),
    ],
)
@pytest.mark.parametrize(
    "scope_label",
    [
        "release_v7_all",
        "all_13_canonical",
        "all_13_reversed",
    ],
)
def test_full_release_scope_live_programs_validate_every_fused_k8_geometry(
    monkeypatch, fitq_label, dense_fitq, fused_fitq, scope_label
):
    """Run ALL ``CUTEAFD_LIVE_ROW_FAMILIES`` together over the full multi-family dense trellis
    worklist and validate every exact and ``*_live`` fused/unfused trellis program against real
    SparkInfer ``fused_geometry(...)`` / ``geometry(...)`` and ``row_policies(...)``."""
    geometry_fn, fused_geometry_fn = _load_sparkinfer_trellis_validators(monkeypatch)
    with _isolated_aot_env(
        monkeypatch, dense_fitq=dense_fitq, fused_fitq=fused_fitq, fitq_a8=dense_fitq
    ) as (dense_aot, live_programs):
        all_13 = (
            "kimik3", "glm", "glmf", "step5", "muse", "ml4",
            "inkling2", "hy4f", "hy4", "ernie55f", "ergo", "qwen4moe", "v41", "nemochonk",
        )
        assert set(all_13) == set(dense_aot.FAMILY_SHAPES)
        if scope_label == "release_v7_all":
            dense_families = _cached_release_v7_dense_families()
        elif scope_label == "all_13_canonical":
            dense_families = all_13
        else:
            dense_families = tuple(reversed(all_13))

        live_namespaces = _cmake_live_row_families()
        assert set(live_namespaces) <= set(live_programs.available_namespaces())
        work = [("dense_trellis_k6", *item) for item in dense_aot.programs(families=dense_families, input_dtype="bf16")]
        exact_fused = {
            suffix: params
            for family, suffix, op, params, _ in work
            if family == "dense_trellis_k6" and op == "trellis_linear_fused"
        }
        assert exact_fused

        ctx = _full_live_context(live_programs, dense_families)
        live_programs.append_live_programs(work, live_namespaces, ctx)

        # 1. No duplicate (family, suffix) across the full multi-family worklist.
        keys = [(family, suffix) for family, suffix, *_ in work]
        assert len(keys) == len(set(keys)), f"duplicate live programs emitted ({fitq_label}, {scope_label})"

        # 2. Every fused and unfused dense-trellis program (exact and live) passes real SparkInfer validation.
        fused_live = {}
        for family, suffix, op, params, build in work:
            if family != "dense_trellis_k6":
                continue
            _validate_trellis_entry(op, params, geometry_fn, fused_geometry_fn, f"{fitq_label}/{scope_label}:{suffix}")
            if op == "trellis_linear_fused" and params.get("live_rows"):
                assert suffix.endswith("_live"), suffix
                base = suffix.removesuffix("_live")
                assert base in exact_fused, f"{fitq_label}/{scope_label}: orphan fused live twin {suffix} ({params})"
                assert params == {**exact_fused[base], "live_rows": True}, (
                    f"{fitq_label}/{scope_label}: params mismatch for {suffix}"
                )
                mod, fn, _args, kwargs = build()
                assert mod == "trellis_linear" and fn == "compile_trellis_linear_fused_aot", (suffix, mod, fn)
                assert kwargs == params, suffix
                fused_live[suffix] = params

        assert fused_live, "expected fused K8 live programs in full release scope"
        if dense_fitq and fused_fitq:
            assert any(p["codebook"] == "fitq_plain8" for p in fused_live.values())
        else:
            assert not any(p["codebook"].startswith("fitq") for p in fused_live.values())


@pytest.mark.parametrize("families", [
    ("step5", "hy4", "ernie55f", "qwen4moe"),
    ("step5", "glmf"), ("glmf", "step5"), ("kimik3", "glmf"), ("muse", "glmf"), ("glm", "glmf"),
    ("kimik3", "glm", "glmf", "step5", "muse", "ml4", "inkling2", "hy4f", "hy4", "ernie55f", "ergo", "qwen4moe"),
])
def test_only_glm_flash_wide_inputs_get_live_twins_in_a_build_of_several_families(monkeypatch, families):
    """The families share one worklist, and a family's live twins are picked from it by width and op alone. The wide
    inputs of Qwen4 MoE (exact-row graphs only) and GLM Flash must add nothing to the twins of the families built
    beside them: the only wide live programs are GLM Flash's own fused K8 ones and its inputs (#882)."""
    def worklist(wide):
        with _isolated_aot_env(monkeypatch, dense_fitq=True, fused_fitq=True, fitq_a8=True, wide=wide) as (aot, live):
            work = [("dense_trellis_k6", *item) for item in aot.programs(families=families, input_dtype="bf16")]
            live.append_live_programs(work, _cmake_live_row_families(), _full_live_context(live, families))
            # GLM Flash's own widths: a geometry it shares with Qwen4 MoE is also built in that family's width.
            key = lambda p: (p["input_features"], p["output_features"], p["sharded_side"], p["codebook"], p.get("rotation"))
            own = {key(p) for p in aot.row_policies(("glmf",)) if "rotation" in p}
            fused = {name for p in aot.row_policies(families) if key(p) in own and "fused_program" in p
                     for name in (p["fused_program"], *([p[k] for k in ("native_input", "input_mix_program") if k in p]
                                                        if p["fused_program"].endswith("_prerotated") else []))}
            return {f"{family}_{suffix}": params for family, suffix, _op, params, _ in work}, fused

    (plain, _), (wide, glmf_fused) = worklist(False), worklist(True)
    added = set(wide) - set(plain)
    inputs = {(wide[name]["features"], wide[name]["rotation"]) for name in added if "trellis_input" in name}
    assert inputs == {*([(2048, 2048)] if "qwen4moe" in families else []),
                      *([(4096, 4096), (1536, 512)] if "glmf" in families else [])}
    assert any(name.endswith("_live") for name in plain), "the scope builds live twins"
    live = {name for name in added if name.endswith("_live") or wide[name].get("live_rows")}
    glmf_inputs = {"trellis_input_k4096_r4096_bf16", "trellis_input_k1536_r512_bf16"}
    assert live == ({f"dense_trellis_k6_{name}_live" for name in glmf_fused | glmf_inputs} if "glmf" in families else set())
    assert live or "glmf" not in families
    # The cores that read rows another program rotated state no rotation.
    assert all(name.endswith("_a8_prequant") or wide[name].get("prerotated") or wide[name]["rotation"] in {rotation for _, rotation in inputs} for name in added)
    assert {name: wide[name] for name in plain} == plain


@pytest.mark.parametrize(
    "dense_fitq,fused_fitq",
    [(True, True), (True, False), (False, False)],
)
@pytest.mark.parametrize(
    "families",
    [
        ("kimik3", "glm", "glmf", "step5", "muse", "ml4", "inkling2", "hy4f", "hy4", "ernie55f", "ergo", "qwen4moe"),
        ("qwen4moe", "ergo", "ernie55f", "hy4", "hy4f", "inkling2", "ml4", "muse", "step5", "glmf", "glm", "kimik3"),
        ("ergo", "muse", "glmf", "step5", "glm", "qwen4moe", "kimik3"),
        ("glmf", "step5", "muse"),
        ("glm", "qwen4moe"),
    ],
)
def test_every_fused_k8_live_emitter_matches_row_policies_and_fused_geometry(
    monkeypatch, dense_fitq, fused_fitq, families
):
    """Every per-family fused K8 live emitter stays in exact lockstep with ``row_policies(families)``
    and ``programs(families)`` regardless of family order, ``ergo`` presence, or FITQ pin support."""
    geometry_fn, fused_geometry_fn = _load_sparkinfer_trellis_validators(monkeypatch)
    with _isolated_aot_env(
        monkeypatch, dense_fitq=dense_fitq, fused_fitq=fused_fitq, fitq_a8=dense_fitq
    ) as (dense_aot, _live_programs):
        import live_programs.glm as glm_live
        import live_programs.kimik3 as kimik3_live
        import live_programs.muse as muse_live
        import live_programs.step5 as step5_live

        policies = dense_aot.row_policies(families)
        exact_fused = {
            suffix: params
            for suffix, op, params, _ in dense_aot.programs(families=families, input_dtype="bf16")
            if op == "trellis_linear_fused"
        }

        emitters = [
            (
                "glmf",
                "glmf" in families,
                lambda: dense_aot.glmf_fused_k8_live_programs(families=families),
                {dense_aot._key(i) for i in dense_aot.shapes_for(("glmf",)) if dense_aot._bits(i) == 8},
            ),
            (
                "glm",
                "glm" in families,
                lambda: glm_live.glm_fused_k8_live_programs(families=families),
                {
                    dense_aot._key(i)
                    for i in dense_aot.shapes_for(("glm",))
                    if dense_aot._bits(i) == 8 and i[2] not in dense_aot.F32_OUTPUTS
                },
            ),
            (
                "kimik3",
                "kimik3" in families,
                lambda: kimik3_live.kimik3_fused_k8_live_programs(families=families),
                {
                    dense_aot._key(i)
                    for i in dense_aot.shapes_for(("kimik3",))
                    if dense_aot._bits(i) == 8 and i[2] != kimik3_live._KIMI_LM_HEAD_OUTPUTS
                },
            ),
            (
                "step5",
                "step5" in families,
                lambda: step5_live.step5_fused_k8_live_programs(families),
                {(*g, 8) for g in step5_live.TRELLIS_GEOMETRIES},
            ),
            (
                "muse",
                "muse" in families,
                lambda: muse_live.muse_fused_k8_live_programs(families),
                {(*g, 8) for g in muse_live.TRELLIS_GEOMETRIES},
            ),
        ]

        for label, active, emit, fam_keys in emitters:
            if not active:
                continue
            items = emit()
            expected = {
                f"{p['fused_program']}_live": (
                    p["input_features"],
                    p["output_features"],
                    p["sharded_side"],
                    p["codebook"],
                )
                for p in policies
                if p.get("bits") == 8
                and "fused_program" in p
                # Only GLM Flash runs live graphs over wide inputs, in its own widths; Qwen4 MoE's graphs are exact-row.
                and ("rotation" not in p or label == "glmf" and p["rotation"] in (4096, 512))
                and (p["input_features"], p["output_features"], p["sharded_side"], 8) in fam_keys
            }
            actual = {}
            # GLM Flash's fused cores over rotated rows come with the live inputs that store them.
            inputs = {suffix for suffix, op, params, _ in items if op == "trellis_input" and params["rotation"] == 4096}
            assert bool(inputs) == (label == "glmf" and any(params.get("prerotated") for _, _, params, _ in items))
            items = [item for item in items if item[0] not in inputs]
            for suffix, op, params, build in items:
                assert op == "trellis_linear_fused", (label, suffix, op)
                _validate_trellis_entry(op, params, geometry_fn, fused_geometry_fn, f"{label}:{suffix}")
                base = suffix.removesuffix("_live")
                assert base in exact_fused, (label, suffix, params)
                assert params == {**exact_fused[base], "live_rows": True}, (label, suffix)
                mod, fn, _args, kwargs = build()
                assert mod == "trellis_linear" and fn == "compile_trellis_linear_fused_aot", (label, suffix, mod, fn)
                assert kwargs == params, (label, suffix)
                actual[suffix] = (
                    params["input_features"],
                    params["output_features"],
                    params["sharded_side"],
                    params["codebook"],
                )
            assert len(actual) == len(items), f"{label}: duplicate fused K8 live stems"
            assert actual == expected, f"{label} ({families}, fitq={dense_fitq}/{fused_fitq})"


def test_no_aot_module_outside_dense_exporter_calls_codebooks_with_default_bits():
    """Static guard: callers outside ``export_b12x_dense_trellis_k6_aot.py`` must never call
    ``_codebooks(name)`` relying on its default ``bits=6`` (fused K8 emitters must use
    ``_fused_codebooks(name, shared)``)."""
    offenders = []
    for path in sorted(AOT.rglob("*.py")):
        if path.name == "export_b12x_dense_trellis_k6_aot.py":
            continue
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else None
            if name == "_codebooks":
                has_bits = len(node.args) >= 2 or any(kw.arg == "bits" for kw in node.keywords)
                if not has_bits:
                    offenders.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert not offenders, f"bare _codebooks(name) calls default to bits=6: {offenders}"
