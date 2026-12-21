"""Dense operand export catalog checks without importing CUDA."""
import ast
from functools import partial
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
import wip_aot_scopes as aot  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment


def cmake_flags(role, env):
    """The CMake -D flags build-wip-artifacts.sh passes for ROLE under ENV (no build)."""
    script = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    roles = script[script.index('case "$role" in'):script.index('[[ "$cuda_arch" =~')]
    cmake = "cmake \\\n" + script.split("\ncmake \\\n", 1)[1].split("\n# One process budget", 1)[0]
    command = ('set -euo pipefail\nrole=$1; cuda_arch=$2; source_dir=fixture; build_dir=fixture\n'
               'spark_tp_roles="${CUTEAFD_WIP_SPARK_TP_ROLES:-}"; compiler_cache_cmake_args=()\n'
               'cmake() { printf "%s\\n" "$@"; }\n'
               + roles[roles.index("esac") + len("esac"):] + "\n" + cmake)
    clean = {key: value for key, value in minimal_env().items() if not key.startswith("CUTEAFD_WIP_")}
    result = subprocess.run(["bash", "-c", command, "test", role, "120" if role == "coordinator" else "121"],
                            env={**clean, **env, "coordinator_aot": "ON" if role == "coordinator" else "OFF",
                                 "xgrammar": "OFF"},
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return dict(line[2:].split("=", 1) for line in result.stdout.splitlines() if line.startswith("-D"))


def catalog(monkeypatch, families=("glm", "glmf")):
    path = ROOT / "python/tools/aot/export_b12x_exlr8_dense_aot.py"
    tree = ast.parse(path.read_text())
    namespace = {"partial": partial}
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float32="torch.float32"))
    nodes = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.Assign))]
    for name, compilers in (
        ("trellis_linear", ("compile_trellis_linear_aot",)),
        ("scaled_linear", ("compile_scaled_linear_aot",)),
        ("dense_mxfp8", ("compile_dense_mxfp8_aot", "compile_dense_mxfp8_quant_aot")),
        ("fp8_row_embedding", ("compile_fp8_row_embedding_aot",)),
        ("trellis_transform", ("compile_trellis_input_aot", "compile_trellis_output_aot")),
        ("native_dense", ("compile_swiglu_split_aot",
                          "compile_f32_narrow_pack_aot")),
        ("pointwise", ("compile_bf16_projection_aot",)),
    ):
        fake = types.ModuleType("b12x.integration.cuteafd." + name)
        for compiler in compilers:
            setattr(fake, compiler, lambda **kwargs: kwargs)
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["programs"](families=families)


def test_segmented_group_launch_covers_the_pinned_expert_domain():
    path = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd/exlr8_glue.py"
    tree = ast.parse(path.read_text())
    group = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_Group")
    initializer = next(node for node in group.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    domain = next(node.value for node in initializer.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Attribute) and target.attr == "expert_domain"
                          for target in node.targets))
    expression = compile(ast.Expression(domain), str(path), "eval")
    for experts in (1, 256, 257, 288, 512):
        block = eval(expression, {"experts": experts})
        assert experts <= block <= 1024
        assert block == (256 if experts <= 256 else 512)
    segments = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_GroupSegments")
    launch = next(node for node in ast.walk(segments) if isinstance(node, ast.Call)
                  and isinstance(node.func, ast.Attribute) and node.func.attr == "launch")
    block = next(keyword.value for keyword in launch.keywords if keyword.arg == "block")
    assert ast.unparse(block) == "(self.expert_domain, 1, 1)"


def test_dense_trellis_catalog_has_native_full_shapes(monkeypatch):
    entries = catalog(monkeypatch)[:4]
    assert [name for name, _, _, _ in entries] == [
        "trellis_q_b", "trellis_o", "trellis_gate_up", "trellis_down"]
    assert [(p["input_features"], p["output_features"], p["sharded_side"])
            for _, _, p, _ in entries] == [
        (2048, 16384, 1), (16384, 6144, 2), (6144, 12288, 1), (12288, 6144, 2)]
    for _, op, params, thunk in entries:
        assert op == "trellis_linear"
        assert params["max_rows"] == 4096
        assert params["bits"] == 4 and params["codebook"] == "e4m3"
        assert params["rotation_count"] == 4
        assert thunk() == params


def test_dense_a8_catalog_is_additive_and_quantizes_each_width_once(monkeypatch):
    entries = catalog(monkeypatch, ("glm",))
    first_a8 = next(i for i, (_, op, _, _) in enumerate(entries) if op == "dense_mxfp8")
    assert all(not name.endswith("_a8") for name, *_ in entries[:first_a8])
    assert all(op in ("dense_mxfp8", "dense_mxfp8_quant") for _, op, _, _ in entries[first_a8:])
    cores = [(name, p, thunk) for name, op, p, thunk in entries if op == "dense_mxfp8"]
    assert len(cores) == 8
    assert {p["input_features"] for _, p, _ in cores} == {2048, 6144, 8192, 12288, 16384}
    for name, params, thunk in cores:
        assert name.endswith("_a8") and params["input_dtype"] == "f16"
        assert params["encoding"] == "trellis" and params["rotation_count"] == 4
        assert thunk() == params
    quant = [(name, p, thunk) for name, op, p, thunk in entries if op == "dense_mxfp8_quant"]
    assert len(quant) == 5
    assert {p["input_features"] for _, p, _ in quant} == {p["input_features"] for _, p, _ in cores}
    assert all(thunk() == params for _, params, thunk in quant)


def test_dense_tp2_catalog_halves_only_the_owned_axis(monkeypatch):
    entries = {name: (op, params, thunk)
               for name, op, params, thunk in catalog(monkeypatch, ("glm",))}
    assert len(entries) == 60
    for name in ("trellis_q_b", "trellis_o", "trellis_gate_up", "trellis_down",
                 "int4_q_b", "int4_o"):
        op, full, _ = entries[name]
        half_op, half, thunk = entries[name + "_tp2"]
        axis = "output_features" if full["sharded_side"] == 1 else "input_features"
        expected = dict(full, **{axis: full[axis] // 2})
        assert half_op == op
        assert half == expected
        assert half["max_rows"] == 4096
        assert thunk() == half
    assert not any(name.endswith("_tp2") and name.startswith(("mxfp8", "fp8_row"))
                   for name in entries)


def test_dense_has_opt_in_sm_comparison_group(monkeypatch):
    spec = importlib.util.spec_from_file_location("sm_exports", ROOT / "scripts/build/compare-sm-exports.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    name, exporter, args = next(j for j in module.jobs("all") if j[0] == "exlr8-dense-trellis")
    assert exporter == "export_b12x_dsv4_aot.py"
    assert args[:2] == ["--geometry", "exlr8_dense"]
    assert args[3].split(",") == [name for name, _, _, _ in catalog(monkeypatch)[:4]]
    groups = [j for j in module.jobs("all") if j[0].startswith("exlr8-dense-")
              and not j[0].startswith("exlr8-dense-scope-")]
    for group, _, args in groups:
        assert args[-2:] == ["--dense-trellis-families",
                             "glm,glmf" if "-geometry-" in group else "glm"]
    scopes = [j for j in module.jobs("all") if j[0].startswith("exlr8-dense-scope-")]
    assert [args for _, _, args in scopes] == [
        ["--geometry", "exlr8_dense", "--dense-trellis-families", family] for family in ("glm", "glmf")]
    selected = [name for _, _, args in groups for name in args[3].split(",")]
    assert sorted(selected) == sorted(name for name, _, _, _ in catalog(monkeypatch))
    assert "exlr8_dense" not in module.GEOMETRIES

def test_exlr8_coordinator_enables_dense_and_both_stage_geometries(tmp_path):
    import subprocess

    cmake = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    # The shared stages must be present exactly once with or without GLM.
    for glm in (False, True):
        source = tmp_path / str(glm)
        source.mkdir()
        (source / "CMakeLists.txt").write_text("\n".join([
            "cmake_minimum_required(VERSION 3.18)",
            "project(exlr8_scope NONE)",
            "set(CUTEAFD_CUDA_ARCHITECTURES 120)",
            "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)",
            'set(CUTEAFD_GLM_GEOMETRIES "glm;glm2")',
            f'set(CUTEAFD_ENABLE_GLM_AOT {"ON" if glm else "OFF"})',
            "set(CUTEAFD_ENABLE_EXLR8_AOT ON)",
            "set(CUTEAFD_EXLR8_FAMILIES glm)",
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            f'include("{cmake}")',
            'file(WRITE "${CMAKE_BINARY_DIR}/scope.txt" "${CUTEAFD_PROGRAM_GEOMETRY}")',
        ]))
        build = source / "build"
        result = subprocess.run(["cmake", "-S", str(source), "-B", str(build)],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        geometries = (build / "scope.txt").read_text().split(",")
        assert len(geometries) == len(set(geometries))
        for geometry in ("exlr8", "exlr8_dense", "glm_stage", "glm2_stage"):
            assert geometries.count(geometry) == 1
        assert ("glm" in geometries) == glm


def test_bf16_core_is_static_and_matches_f16_geometry(monkeypatch):
    entries = {name: (op, params, thunk)
               for name, op, params, thunk in catalog(monkeypatch)}
    for name, (op, params, thunk) in entries.items():
        if name.startswith("trellis_") and name.endswith("_bf16") and op == "trellis_linear":
            base = entries[name.removesuffix("_bf16")][1]
            assert params == dict(base, input_dtype="bf16")
            assert thunk() == params
    assert sum(op == "trellis_linear" and p.get("input_dtype") == "bf16"
               for op, p, _ in entries.values()) == 17


def test_geometry_catalog_is_deduplicated_and_a16_only(monkeypatch):
    import hashlib
    import json

    entries = catalog(monkeypatch)
    legacy = [(name, op, params) for name, op, params, _ in entries[:60]]
    assert hashlib.sha256(json.dumps(legacy, sort_keys=True).encode()).hexdigest() == (
        "a35a432bf52b58c0611ae59aa05bddcc27eadbacc83e0d199077cd53fef6addd")
    assert len(entries) == 102
    assert len({name for name, *_ in entries}) == len(entries)
    geometries = []
    for name, op, params, thunk in entries:
        if op in ("trellis_linear", "scaled_linear", "fp8_row_embedding"):
            geometries.append((op, tuple(sorted(params.items()))))
        assert thunk() == params
    assert len(geometries) == len(set(geometries))
    new = entries[60:]
    assert len([1 for _, op, _, _ in new if op == "trellis_linear"]) == 18
    assert len([1 for _, op, p, _ in new if op == "scaled_linear" and p["encoding"] == "mxfp8"]) == 10
    assert not any("glmf" in name or name.endswith("_a8") for name, *_ in new)
    assert not any(op in ("dense_mxfp8", "dense_mxfp8_quant") for _, op, _, _ in new)
    shapes = {(p["input_features"], p["output_features"], p["sharded_side"])
              for _, op, p, _ in new if op == "scaled_linear"}
    assert (4096, 32, 1) in shapes and (128, 8192, 1) in shapes
    assert sum(name == "trellis_k8192_n4096_s2" for name, *_ in new) == 1


def test_dense_family_scope_preserves_legacy_and_unions_shared_geometry(monkeypatch):
    import hashlib
    import json
    import pytest

    glm = catalog(monkeypatch, ("glm",))
    flash = catalog(monkeypatch, ("glmf",))
    union = catalog(monkeypatch, ("glm", "glmf"))
    triples = lambda entries: [(name, op, params) for name, op, params, _ in entries]
    assert len(glm) == 60
    assert hashlib.sha256(json.dumps(triples(glm), sort_keys=True).encode()).hexdigest() == (
        "a35a432bf52b58c0611ae59aa05bddcc27eadbacc83e0d199077cd53fef6addd")
    assert triples(union[:len(glm)]) == triples(glm)
    assert len(flash) == 58
    assert len(union) == 102
    glm_names = {name for name, *_ in glm}
    flash_names = {name for name, *_ in flash}
    assert glm_names | flash_names == {name for name, *_ in union}
    reused = glm_names & flash_names
    assert len(reused) == 16
    assert {"swiglu_split_i6144", "swiglu_split_i12288",
            "f32_narrow_pack_n128_p160", "f32_narrow_pack_n32_p160"} <= reused
    assert not any(op in ("dense_mxfp8", "dense_mxfp8_quant") for _, op, _, _ in flash)
    assert triples(catalog(monkeypatch, ("glmf", "glm", "glmf"))) == triples(union)
    for families in ((), ("kimik3",), ("glm", "unknown")):
        with pytest.raises(ValueError, match="families"):
            catalog(monkeypatch, families)


def test_minimax_native_mxfp8_a8_catalog_preserves_shipping_exlr8(monkeypatch):
    triples = lambda entries: [(name, op, params) for name, op, params, _ in entries]
    shipping = catalog(monkeypatch)
    native = catalog(monkeypatch, ("minimax",))
    assert len(native) == 20
    assert len({name for name, *_ in native}) == len(native)
    gemms = [(name, params) for name, op, params, _ in native if op == "dense_mxfp8"]
    assert {(p["input_features"], p["output_features"]) for _, p in gemms} == {
        (6144, 8192), (6144, 512), (6144, 128), (8192, 6144),
        (6144, 12288), (12288, 6144), (6144, 3072), (3072, 6144),
        (6144, 4096), (6144, 256), (6144, 6144), (6144, 1536), (4096, 6144), (1536, 6144)}
    for name, op, params, thunk in native:
        assert params["input_dtype"] == "bf16"
        assert params["rotation_count"] == 1 and params["max_rows"] == 4096
        assert thunk() == params
        if op == "dense_mxfp8":
            assert params["encoding"] == "mxfp8" and params["sharded_side"] == 1
            assert params["decode"] == "auto"
            assert name == f"mxfp8_k{params['input_features']}_n{params['output_features']}_s1_a8"
        else:
            assert op == "dense_mxfp8_quant"
            assert name == f"quant_k{params['input_features']}_bf16_a8"
    assert {p["input_features"] for _, op, p, _ in native if op == "dense_mxfp8_quant"} == {
        1536, 3072, 4096, 6144, 8192, 12288}
    whole_shapes = ((6144, 8192), (6144, 512), (6144, 128), (8192, 6144),
                    (6144, 12288), (12288, 6144), (6144, 3072), (3072, 6144))
    whole_names = [f"mxfp8_k{k}_n{n}_s1_a8" for k, n in whole_shapes]
    whole_names += [f"quant_k{k}_bf16_a8" for k in (3072, 6144, 8192, 12288)]
    assert [name for name, *_ in native if name in whole_names] == whole_names
    assert {name for name, *_ in native if name not in whole_names} == {
        "mxfp8_k6144_n4096_s1_a8", "mxfp8_k6144_n256_s1_a8", "mxfp8_k6144_n6144_s1_a8",
        "mxfp8_k6144_n1536_s1_a8", "mxfp8_k4096_n6144_s1_a8", "mxfp8_k1536_n6144_s1_a8",
        "quant_k4096_bf16_a8", "quant_k1536_bf16_a8"}
    union = catalog(monkeypatch, ("minimax", "glmf", "glm", "minimax"))
    assert triples(union) == triples(shipping) + triples(native)
    assert len({name for name, *_ in union}) == len(union)


def test_flash_index_companions_pack_native_bf16_weights_without_quantization(monkeypatch):
    entries = {name: (op, params, thunk)
               for name, op, params, thunk in catalog(monkeypatch, ("glmf",))}
    for outputs in (32, 128):
        op, params, thunk = entries[f"bf16_projection_k4096_n{outputs}"]
        assert op == "bf16_projection"
        assert params == {"width": 4096, "outputs": outputs, "output_dtype": "torch.float32"}
        assert thunk() == params
    # MXFP8 key projection occupies columns0:128; native BF16 weights/gate
    # projections fill128:160 and160:288 without touching those key columns.
    for width, column in ((32, 128), (128, 160)):
        op, params, thunk = entries[f"f32_narrow_pack_n{width}_p288"]
        assert op == "f32_narrow_pack"
        assert params == {"width": width, "pitch": 288}
        assert column + width <= params["pitch"]
        assert thunk() == params
    glm_names = {name for name, *_ in catalog(monkeypatch, ("glm",))}
    assert "bf16_projection_k4096_n128" not in glm_names
    assert "f32_narrow_pack_n128_p288" not in glm_names
    assert "f32_narrow_pack_n32_p288" not in glm_names


def test_shared_scope_knob_keeps_k6_default_and_native_family_fallback():
    import pytest

    path = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
    node = next(node for node in ast.parse(path.read_text()).body
                if isinstance(node, ast.FunctionDef) and node.name == "dense_family_scopes")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    scope = namespace["dense_family_scopes"]
    assert scope(None, "glm") == (("kimik3",), ("glm",))
    assert scope(None, "glmf") == (("kimik3",), ("glmf",))
    assert scope("glm", "glmf") == (("glm",), ("glm",))
    assert scope("glmf", "glm") == (("glmf",), ("glmf",))
    assert scope("glmf,kimik3,glm,glm", "glm") == (("kimik3", "glm", "glmf"), ("glm", "glmf"))
    assert scope("kimik3", "glm") == (("kimik3",), ())
    assert scope("step5", "glm") == (("step5",), ())
    assert scope("ml4", "glm") == (("ml4",), ())
    assert scope("ml4,glmf,step5,glm", "glm") == (("glm", "glmf", "step5", "ml4"), ("glm", "glmf"))
    assert scope("step5,glmf,glm", "glm") == (("glm", "glmf", "step5"), ("glm", "glmf"))
    assert scope("ernie55f", None) == (("ernie55f",), ())
    assert scope("ernie55f,hy4,kimik3,glmf", "glm") == (
        ("kimik3", "glmf", "hy4", "ernie55f"), ("glmf",))
    for families in ("", "glm,", "other"):
        with pytest.raises(ValueError, match="dense-trellis-families"):
            scope(families, "glm")


def test_native_dense_scope_preserves_existing_table_metadata():
    path = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
    tree = ast.parse(path.read_text())
    branch = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                  and ast.unparse(node.test) == "name == 'exlr8_dense'")
    assignment = next(node for node in branch.body if isinstance(node, ast.Assign))
    assert ast.literal_eval(assignment.value) == {"abi_version": 1}



def test_native_shared_owner_is_family_neutral_and_glm_keeps_its_buffers():
    shared = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/exlr8/shared.rs").read_text()
    engine = (ROOT / "rust/crates/cuteafd-family-glm5/src/families/glm5/engine.rs").read_text()
    family = (ROOT / "rust/crates/cuteafd-family-glm5/src/families/glm5/mod.rs").read_text()
    assert "family: KernelFamily" in shared
    assert "shared_workspace_bytes(programs, family, ROWS)" in shared
    assert "programs, self.family, ROWS, self.workspace" in shared
    production = shared.split("#[cfg(test)]", 1)[0]
    assert "Workspace" not in production and "KernelFamily::Glm" not in production
    assert "residency::shared_arena(&plans)" in production
    assert "Exlr8Weights::load_into" in production
    assert "execution.seal_graph_storage()?" in shared
    assert "w.x.buffer,\n                w.shared.buffer" in engine
    assert "cuteafd_ffi::exlr8::KernelFamily::Glm,\n                devices.len(), rank" in family


def _minimax_bms_constant_modules():
    """Read BMS constants from the pinned SparkInfer AST without importing cutlass."""
    shared = ROOT / "third_party/sparkinfer/b12x/attention/_shared"

    def constant(filename, name):
        tree = ast.parse((shared / filename).read_text())
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == name:
                        return ast.literal_eval(node.value)
        raise AssertionError(f"{name} not found in {filename}")

    gqa_int_cache = types.ModuleType("b12x.attention._shared.gqa_int_cache")
    gqa_int_cache.GQA_BMS_FORMATS = constant("gqa_int_cache.py", "GQA_BMS_FORMATS")
    kv_int_quant = types.ModuleType("b12x.attention._shared.kv_int_quant")
    kv_int_quant.KV_BMS_PAGE_VERSION = constant("kv_int_quant.py", "KV_BMS_PAGE_VERSION")
    patched = {}
    for pkg in ("b12x", "b12x.attention", "b12x.attention._shared"):
        if pkg not in sys.modules:
            mod = types.ModuleType(pkg)
            mod.__path__ = []
            patched[pkg] = mod
    patched[gqa_int_cache.__name__] = gqa_int_cache
    patched[kv_int_quant.__name__] = kv_int_quant
    return patched


def test_minimax_msa_fixture_matches_pinned_fork_without_cuda():
    import json
    import unittest.mock

    base = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"
    expected = []
    with unittest.mock.patch.dict(sys.modules, _minimax_bms_constant_modules()):
        for module, compiler, extent_name, modes, operation in (
            ("minimax_indexer", "compile_minimax_index_aot", "max_pages",
             ((64, 16384, "decode"), (4096, 16384, "prefill")), "minimax_index"),
            ("minimax_attention", "compile_minimax_attention_aot", "max_batch",
             ((64, 64, "decode"), (4096, 64, "extend")), "minimax_attention"),
        ):
            tree = ast.parse((base / (module + ".py")).read_text())
            nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                     and node.name in ("_layout", "_validate_live_rows", compiler)]
            namespace = {
                "torch": types.SimpleNamespace(**{name: name for name in
                         ("float8_e4m3fn", "float32", "uint8", "int32", "bfloat16")}),
                "Operand": lambda name, dtype, shape, role="in", **kwargs:
                    dict(name=name, dtype=dtype, shape=shape, role=role),
                "Scalar": lambda name, kind="int32", *args: dict(name=name, type=kind),
                "compile_program": lambda launch, **kwargs: kwargs,
            }
            exec(compile(ast.Module(body=nodes, type_ignores=[]), module, "exec"), namespace)
            def launch(rows, extent, mode, *args):
                return types.SimpleNamespace(nbytes=namespace["_layout"](rows, extent, mode)[2])
            namespace.update(_Decode=launch, _Prefill=launch, _Attention=launch)
            for rows, extent, mode in modes:
                params = dict(max_rows=rows, mode=mode, **{extent_name: extent})
                program = namespace[compiler](**params)
                expected.append(dict(name=program["name"], family="minimax", op=operation,
                    params=params, capacity_rows=rows, geometry=program["geometry"],
                    pointers=list(program["operands"]), scalars=list(program["scalars"]),
                    scratch_bytes_at_capacity={key: fn(rows) for key, fn in program["scratch"].items()}))
    fixture = ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/minimax_msa_programs.json"
    assert json.loads(fixture.read_text()) == {"programs": expected}


def test_minimax_dispatch_cmake_release_and_placement_scopes_agree(monkeypatch, tmp_path):
    import json
    import subprocess
    import pytest

    native = catalog(monkeypatch, ("minimax",))
    tree = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "'minimax' in geometries")
    fake = types.ModuleType("export_b12x_exlr8_dense_aot")
    fake.minimax_programs = lambda: native
    monkeypatch.setitem(sys.modules, fake.__name__, fake)
    for module_name, compiler in (("minimax_indexer", "compile_minimax_index_aot"),
                                  ("minimax_attention", "compile_minimax_attention_aot")):
        module = types.ModuleType("b12x.integration.cuteafd." + module_name)
        setattr(module, compiler, lambda **kwargs: kwargs)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    module = types.ModuleType("b12x.integration.cuteafd.minimax_producer")
    for compiler in ("compile_minimax_norm_rope_aot", "compile_minimax_index_producer_aot",
                     "compile_minimax_oai_split_aot"):
        setattr(module, compiler, lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module = types.ModuleType("b12x.integration.cuteafd.minimax")
    for compiler in ("compile_minimax_norm_aot", "compile_minimax_router_scores_aot",
                     "compile_minimax_kv_pack_aot"):
        setattr(module, compiler, lambda **kwargs: kwargs)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module = types.ModuleType("b12x.integration.cuteafd.index_cache")
    module.compile_index_cache_gather_aot = lambda: {}
    monkeypatch.setitem(sys.modules, module.__name__, module)
    module = types.ModuleType("b12x.integration.cuteafd.nvfp4_wire")
    module.compile_nvfp4_wire_rows_aot = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, module.__name__, module)
    namespace = {"geometries": ["minimax"], "manifest": {"families": {}, "family_capacities": {}},
                 "work": [], "CHECKPOINT_CONTEXTS": {},
                 "args": types.SimpleNamespace(decode_rows=64, prefill_rows=4096, max_context=1048576)}
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in ("geometry_context", "minimax_sparse_programs", "minimax_producer_programs",
                                 "minimax_forward_programs", "minimax_wire_programs")]
    exec(compile(ast.Module(body=helpers + [branch], type_ignores=[]), "dispatch", "exec"), namespace)
    assert namespace["manifest"]["families"] == {"minimax": {"abi_version": 1}}
    assert namespace["manifest"]["family_capacities"] == {"minimax": {"max_context": 1048576}}
    sparse = namespace["work"][len(native):len(native) + 4]
    assert [(suffix, op, params, thunk()) for _, suffix, op, params, thunk in sparse] == [
        ("index_decode", "minimax_index", dict(max_rows=64, max_pages=16384, mode="decode"),
         dict(max_rows=64, max_pages=16384, mode="decode")),
        ("index_prefill", "minimax_index", dict(max_rows=4096, max_pages=16384, mode="prefill"),
         dict(max_rows=4096, max_pages=16384, mode="prefill")),
        ("attention_decode", "minimax_attention", dict(max_rows=64, max_batch=64, mode="decode"),
         dict(max_rows=64, max_batch=64, mode="decode")),
        ("attention_extend", "minimax_attention", dict(max_rows=4096, max_batch=64, mode="extend"),
         dict(max_rows=4096, max_batch=64, mode="extend")),
    ]
    # Non-default capacities must flow all the way into the pinned compilers.
    custom = namespace["minimax_sparse_programs"](16, 2048, 2049)
    assert custom[0][3]() == dict(max_rows=16, max_pages=33, mode="decode")
    assert custom[1][3]() == dict(max_rows=2048, max_pages=33, mode="prefill")
    assert custom[3][3]() == dict(max_rows=2048, max_batch=16, mode="extend")
    assert [(suffix, op, params, thunk()) for suffix, op, params, thunk in custom[4:8]] == [
        ("index_decode_h2", "minimax_index",
         dict(max_rows=16, max_pages=33, mode="decode", heads=2),
         dict(max_rows=16, max_pages=33, mode="decode", heads=2)),
        ("index_prefill_h2", "minimax_index",
         dict(max_rows=2048, max_pages=33, mode="prefill", heads=2),
         dict(max_rows=2048, max_pages=33, mode="prefill", heads=2)),
        ("attention_decode_h32", "minimax_attention",
         dict(max_rows=16, max_batch=16, mode="decode", query_heads=32, kv_heads=2),
         dict(max_rows=16, max_batch=16, mode="decode", query_heads=32, kv_heads=2)),
        ("attention_extend_h32", "minimax_attention",
         dict(max_rows=2048, max_batch=16, mode="extend", query_heads=32, kv_heads=2),
         dict(max_rows=2048, max_batch=16, mode="extend", query_heads=32, kv_heads=2)),
    ]
    assert [(suffix, op, params, thunk()) for suffix, op, params, thunk in custom[8:]] == [
        ("index_decode_m128", "minimax_index",
         dict(max_rows=128, max_pages=33, mode="decode"),
         dict(max_rows=128, max_pages=33, mode="decode")),
        ("attention_decode_m128", "minimax_attention",
         dict(max_rows=128, max_batch=128, mode="decode"),
         dict(max_rows=128, max_batch=128, mode="decode")),
        ("index_decode_h2_m128", "minimax_index",
         dict(max_rows=128, max_pages=33, mode="decode", heads=2),
         dict(max_rows=128, max_pages=33, mode="decode", heads=2)),
        ("attention_decode_h32_m128", "minimax_attention",
         dict(max_rows=128, max_batch=128, mode="decode", query_heads=32, kv_heads=2),
         dict(max_rows=128, max_batch=128, mode="decode", query_heads=32, kv_heads=2)),
    ]
    producers = namespace["minimax_producer_programs"](2048)
    assert len(producers) == 10
    assert [(suffix, op, params, thunk()) for suffix, op, params, thunk in producers[5:]] == [
        ("norm_rope_h32", "minimax_norm_rope", dict(heads=32, max_rows=2048), dict(heads=32)),
        ("norm_rope_h2", "minimax_norm_rope", dict(heads=2, max_rows=2048), dict(heads=2)),
        ("index_producer_h2", "minimax_index_producer", dict(heads=2, max_rows=2048), dict(heads=2)),
        ("oai_split_i1536", "minimax_oai_split", dict(width=1536, max_rows=2048), dict(width=1536)),
        ("oai_split_i6144", "minimax_oai_split", dict(width=6144, max_rows=2048), dict(width=6144)),
    ]
    forward = namespace["minimax_forward_programs"](2048)
    assert len(forward) == 5
    suffix, op, params, thunk = forward[-1]
    assert (suffix, op, params, thunk()) == (
        "kv_pack_h2", "minimax_kv_pack", dict(heads=2, max_rows=2048), dict(heads=2))
    stem = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "stem" for target in node.targets)
                and "kimi_split" in ast.unparse(node.value))
    names = []
    for family, suffix, op, *_ in namespace["work"]:
        namespace.update(family=family, suffix=suffix, op=op)
        exec(compile(ast.Module(body=[stem], type_ignores=[]), "stem", "exec"), namespace)
        names.append(namespace["stem"])
    assert names[:len(native)] == ["exlr8_dense_" + name for name, *_ in native]
    assert names[len(native):] == ["minimax_index_decode", "minimax_index_prefill",
                                  "minimax_attention_decode", "minimax_attention_extend",
                                  "minimax_index_decode_h2", "minimax_index_prefill_h2",
                                  "minimax_attention_decode_h32", "minimax_attention_extend_h32",
                                  "minimax_index_decode_m128", "minimax_attention_decode_m128",
                                  "minimax_index_decode_h2_m128", "minimax_attention_decode_h32_m128",
                                  "minimax_norm_rope_h64", "minimax_norm_rope_h4",
                                  "minimax_index_producer", "minimax_oai_split_i3072",
                                  "minimax_oai_split_i12288", "minimax_norm_rope_h32",
                                  "minimax_norm_rope_h2", "minimax_index_producer_h2",
                                  "minimax_oai_split_i1536", "minimax_oai_split_i6144",
                                  "minimax_residual_norm",
                                  "minimax_router_scores", "minimax_kv_pack",
                                  "minimax_index_cache_gather", "minimax_kv_pack_h2",
                                  "minimax_nvfp4_wire_rows"]
    assert len(names) == len(set(names))
    assert all(params == {"max_rows": 4096} and thunk() == {}
               for _, _, _, params, thunk in namespace["work"][-6:-2])
    wire = dict(hidden=6144, max_rows=4096, mode="calibrated", scale_convention="divisor")
    assert namespace["work"][-1][1:4] == ("nvfp4_wire_rows", "nvfp4_wire_rows", wire)
    assert namespace["work"][-1][4]() == wire
    namespace.update(family="glmf", suffix="sentinel", op="attention")
    exec(compile(ast.Module(body=[stem], type_ignores=[]), "stem", "exec"), namespace)
    assert namespace["stem"] == "glmf_sentinel"
    # MiniMax cannot accidentally enter either pre-existing family scope.
    scope_node = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                      and node.name == "dense_family_scopes")
    exec(compile(ast.Module(body=[scope_node], type_ignores=[]), "scope", "exec"), namespace)
    with pytest.raises(ValueError):
        namespace["dense_family_scopes"]("minimax", None)

    _, scopes = aot.config_scopes(dict(FAMILY="minimax_m3", MODEL_ID="fixture/minimax", SPARK_COUNT="2"))
    assert scopes["CUTEAFD_WIP_MINIMAX_AOT"] == "ON"
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == "minimax:nvfp4a4"
    assert scopes.get("CUTEAFD_WIP_EXLR8_AOT", "OFF") == "OFF"
    assert cmake_flags("coordinator", scopes)["CUTEAFD_ENABLE_MINIMAX_AOT"] == "ON"
    assert cmake_flags("expert", scopes)["CUTEAFD_ENABLE_MINIMAX_AOT"] == "OFF"

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    release = load("minimax_release_scope", "scripts/build/release-scope.py")
    monkeypatch.setattr(release, "scopes_module", lambda _: aot)
    (tmp_path / "minimax.config").write_text("FAMILY=minimax_m3\nMODEL_ID=fixture/minimax\nSPARK_COUNT=2\n")
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"entries": [{"name": "minimax", "family": "minimax_m3", "config": "minimax.config"}]}))
    derived, _ = release.derive(tmp_path, matrix, "minimax", {})
    assert derived["CUTEAFD_RELEASE_MINIMAX_AOT"] == "ON"
    assert derived["CUTEAFD_RELEASE_EXLR8_AOT"] == "OFF"
    assert release.requirements(tmp_path, matrix, "minimax")[0]["programs"] == ["minimax"]
    placement = load("minimax_placement_inputs", "scripts/build/export-placement-inputs.py")
    args = next(args for name, _, args in placement.export_jobs() if name == "programs")
    assert "minimax" in args[args.index("--geometry") + 1].split(",")
    assert "minimax" not in args[args.index("--dense-trellis-families") + 1].split(",")
    assert "minimax" not in args[args.index("--exlr8-family") + 1].split(",")

    (tmp_path / "CMakeLists.txt").write_text("\n".join([
        "cmake_minimum_required(VERSION 3.18)", "project(minimax_scope NONE)",
        "set(CUTEAFD_CUDA_ARCHITECTURES 120)", "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)",
        "set(CUTEAFD_ENABLE_MINIMAX_AOT ON)",
        "add_custom_target(cuteafd_verify_sparkinfer_source)",
        f'include("{ROOT / "native/cmake/shared/dsv4_programs.cmake"}")',
        'file(WRITE "${CMAKE_BINARY_DIR}/scope.json" "${CUTEAFD_PROGRAM_GEOMETRY}|${CUTEAFD_DENSE_TRELLIS_FAMILIES}|${CUTEAFD_EXLR8_FAMILIES}")',
    ]))
    build = tmp_path / "build"
    result = subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build)],
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (build / "scope.json").read_text() == "minimax,expert_reply||"


def minimax_forward_fixture():
    base = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"
    namespace = {
        "torch": types.SimpleNamespace(**{name: name for name in
                 ("bfloat16", "int64", "int32", "float32", "uint8")}),
        "Operand": lambda name, dtype, shape, role="in", **kwargs:
            dict(name=name, dtype=dtype, shape=shape, role=role),
        "Scalar": lambda name, kind="int32": dict(name=name, type=kind),
        "compile_program": lambda launch, **kwargs: kwargs,
        "_dtype": lambda dtype: dtype, "AffineNorm": lambda *args: None,
        "_ResidualNorm": lambda **kwargs: None,
        "_RouterScores": lambda: None, "_KvPack": lambda heads=4, kv_format="fp8": None, "_IndexCacheGather": lambda: None,
    }
    modules = {}
    for source, names in (("pointwise", ("compile_affine_norm_aot",)),
                          ("minimax", ("_validate_live_rows", "compile_minimax_norm_aot", "compile_minimax_router_scores_aot",
                                       "compile_minimax_kv_pack_aot")),
                          ("index_cache", ("compile_index_cache_gather_aot",))):
        path = base / (source + ".py")
        nodes = [node for node in ast.parse(path.read_text()).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        module = types.ModuleType("b12x.integration.cuteafd." + source)
        for name in names:
            setattr(module, name, namespace[name])
        modules[module.__name__] = module
    exporter = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    helper = next(node for node in exporter.body if isinstance(node, ast.FunctionDef)
                  and node.name == "minimax_forward_programs")
    dispatch = {"partial": partial}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "forward", "exec"), dispatch)
    import unittest.mock
    expected = []
    with unittest.mock.patch.dict(sys.modules, {**_minimax_bms_constant_modules(), **modules}):
        for suffix, op, params, thunk in dispatch["minimax_forward_programs"](4096)[:4]:
            program = thunk()
            expected.append(dict(name="minimax_" + suffix, family="minimax", op=op,
                params=params, capacity_rows=4096, geometry=program["geometry"],
                pointers=list(program["operands"]), scalars=list(program["scalars"]),
                scratch_bytes_at_capacity={}))
    return {"programs": expected}


def test_minimax_forward_fixture_matches_pinned_fork_without_cuda():
    import json
    fixture = ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/minimax_forward_programs.json"
    assert json.loads(fixture.read_text()) == minimax_forward_fixture()


def test_minimax_producer_fixture_matches_pinned_fork_without_cuda():
    import json

    path = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd/minimax_producer.py"
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and (n.name.startswith("compile_minimax_") or n.name in ("_positive_int", "_validate_live_rows"))]
    namespace = {
        "torch": types.SimpleNamespace(**{name: name for name in
                 ("bfloat16", "int64", "float32", "uint8", "float8_e4m3fn")}),
        "Operand": lambda name, dtype, shape, role="in", **kwargs:
            dict(name=name, dtype=dtype, shape=shape, role=role),
        "Scalar": lambda name, kind="int32": dict(name=name, type=kind),
        "compile_program": lambda launch, **kwargs: kwargs,
        "_NormRope": lambda heads: None, "_Index": lambda heads=4: None, "_OaiSplit": lambda width: None,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    exporter = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    helper = next(n for n in exporter.body if isinstance(n, ast.FunctionDef)
                  and n.name == "minimax_producer_programs")
    dispatch = {}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "producers", "exec"), dispatch)
    # The catalog selects exactly these compiler specializations, in append-only order.
    import unittest.mock
    module = types.ModuleType("b12x.integration.cuteafd.minimax_producer")
    for name, fn in namespace.items():
        if name.startswith("compile_minimax_"): setattr(module, name, fn)
    expected = []
    with unittest.mock.patch.dict(sys.modules, {module.__name__: module}):
        for suffix, op, params, thunk in dispatch["minimax_producer_programs"](4096)[:5]:
            program = thunk()
            expected.append(dict(name="minimax_" + suffix, family="minimax", op=op,
                params=params, capacity_rows=4096, geometry=program["geometry"],
                pointers=list(program["operands"]), scalars=list(program["scalars"]),
                scratch_bytes_at_capacity={key: fn(4096) for key, fn in program.get("scratch", {}).items()}))
    fixture = ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/minimax_producer_programs.json"
    assert json.loads(fixture.read_text()) == {"programs": expected}


def test_inkling2_dispatch_package_codes_cmake_and_placement_scopes_agree(monkeypatch, tmp_path):
    import dataclasses
    import functools
    import json
    import subprocess
    import pytest

    tree = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    branch = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                  and ast.unparse(node.test) == "'inkling2' in geometries")
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "inkling2_attention_programs")

    @dataclasses.dataclass(frozen=True)
    class Geometry:
        heads: int = 48
        kv_heads: int = 8

    package = types.ModuleType("b12x.integration.cuteafd")
    package.INKLING2_SMALL = Geometry()
    attention = types.ModuleType("b12x.integration.cuteafd.inkling2_attention")
    attention.compile_inkling2_attention_aot = lambda **kwargs: kwargs
    for name in ("b12x", "b12x.integration"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, package.__name__, package)
    monkeypatch.setitem(sys.modules, attention.__name__, attention)
    shapes = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                  and node.name == "inkling2_projection_shapes")
    compact_file = ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py"
    compact = types.ModuleType(compact_file.stem)
    compact_defs = [node for node in ast.parse(compact_file.read_text()).body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in {"INKLING_SHAPES", "INKLING_TARGET_SHAPES"}
                for target in node.targets)]
    exec(compile(ast.Module(body=compact_defs, type_ignores=[]), str(compact_file), "exec"), vars(compact))
    monkeypatch.setitem(sys.modules, compact.__name__, compact)
    namespace = {"geometries": ["inkling2"], "manifest": {"families": {}}, "work": [], "dataclasses": dataclasses,
                 "args": types.SimpleNamespace(decode_rows=64, prefill_rows=4096), "functools": functools,
                 "compile_native_attention_projection": lambda n, k, rows, output: (k, n, rows, output),
                 # Full producer inventory is checked by test_inkling2_producer_exports;
                 # this isolated dispatcher test needs no CUDA/compiler imports.
                 "inkling2_producer_programs": lambda rows, parts: [],
                 "inkling2_load_programs": lambda: [],
                 # Recurrent primitive and TP geometry inventories have their own tests.
                 "inkling_draft_programs": lambda: [],
                 "inkling_fir_programs": lambda: [],
                 "inkling_draft_projection_shapes": lambda ranks: set(),
                 "inkling2_input_quant_program": lambda: "native-wire",
                 "compile_draft_bf16_projection": lambda k, n, output="bf16": (k, n, output)}
    exec(compile(ast.Module(body=[helper, shapes, branch], type_ignores=[]), "dispatch", "exec"), namespace)
    assert namespace["manifest"]["families"] == {"inkling2": {"heads": 48, "kv_heads": 8}}
    stem = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "stem" for target in node.targets)
                and "kimi_split" in ast.unparse(node.value))
    names = []
    fp8 = set()
    draft_head_shards = set()
    for family, suffix, op, params, thunk in namespace["work"]:
        namespace.update(family=family, suffix=suffix, op=op)
        exec(compile(ast.Module(body=[stem], type_ignores=[]), "stem", "exec"), namespace)
        if op == "attention":
            actual = thunk()
            geo = actual.pop("g", None)
            assert geo == (Geometry(24, 4) if suffix.endswith("_tp2") else None)
            assert actual == params
            names.append((namespace["stem"], params))
        elif op == "expert_input_quant":
            assert namespace["stem"] == "inkling2_expert_input_quant" and thunk() == "native-wire"
        elif op == "attention_projection":
            assert family == "native_attention"
            k, n, rows, output = thunk()
            assert params == {"max_rows": rows}
            assert namespace["stem"] == f"native_attention_n{n}_k{k}_m{rows}" + ("_f32" if output == "f32" else "")
            fp8.add((k, n, rows, output))
        else:
            assert op == "bf16_projection" and family == "draft_bf16"
            k, n, output = thunk()
            if output == "bf16":
                draft_head_shards.add((k, n))
            else:
                assert output == "f32"
    assert draft_head_shards == {(4608, 100608), (4608, 100416)}
    expected_fp8 = {(k, n, rows, "f32") for _, k, n, _ in compact.INKLING_TARGET_SHAPES
        for rows in (64, 4096)}
    expected_fp8.update((k, n, rows, "bf16") for _, k, n, _ in compact.INKLING_SHAPES
        if n not in (201088, 100608, 100480) for rows in (64, 4096))
    assert fp8 == expected_fp8
    assert len(namespace["work"]) == 24 + 1 + 13 + 2 + len(expected_fp8) + len(draft_head_shards)
    expected_m128 = [
        (f"inkling2_{kind}_attention_decode_{fmt}_v2_m128{tp}",
         dict(kind=kind, route="decode", max_rows=128, kv_format=fmt))
        for tp in ("", "_tp2")
        for kind in ("local", "global")
        for fmt in ("bf16", "fp8")
    ]
    assert names == [
        (f"inkling2_{kind}_attention_{route}_{fmt}_v2_m{rows}{tp}",
         dict(kind=kind, route=route, max_rows=rows, kv_format=fmt))
        for tp in ("", "_tp2")
        for kind in ("local", "global")
        for fmt in ("bf16", "fp8")
        for route, rows in (("decode", 64), ("prefill", 4096))
    ] + expected_m128
    # Non-default capacities reach the pinned compiler and the stem.
    custom = namespace["inkling2_attention_programs"](16, 2048)
    assert [(suffix, thunk()["max_rows"]) for suffix, _, _, thunk in custom] == [
        (f"{kind}_attention_{route}_{fmt}_v2_m{rows}{tp}", rows)
        for tp in ("", "_tp2")
        for kind in ("local", "global")
        for fmt in ("bf16", "fp8")
        for route, rows in (("decode", 16), ("prefill", 2048))
    ] + [
        (f"{kind}_attention_decode_{fmt}_v2_m128{tp}", 128)
        for tp in ("", "_tp2")
        for kind in ("local", "global")
        for fmt in ("bf16", "fp8")
    ]
    # Appended after every existing program, like MiniMax: the per-geometry loop skips it.
    source = (ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text()
    assert 'if name in ("minimax", "inkling2", "inkling2_mini"):\n            continue' in source
    assert source.index('if "minimax" in geometries:') < source.index('if "inkling2" in geometries:')

    spec = importlib.util.spec_from_file_location("inkling2_fp8_package", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    packager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packager)
    assert packager.STORAGE == {"fp8": 1, "mxfp4": 2, "mxfp4a8": 2, "nvfp4a4": 4, "bf16": 5, "mxfp8": 6, "nvfp4dyn": 7}
    assert packager.ACTIVATION == {"silu_bf16_product": 1, "silu_post_clamp_fp32_product": 2, "swigluoai": 3, "situ": 4,
                                  "silu_fp32_once": 6, "clamped_relu2": 7}
    # W8A8: FP8 K32 wire rows on every role, including the coordinator.
    assert packager.input_kind("coordinator", "mxfp8") == packager.input_kind("spark", "mxfp8") == "wire"
    with pytest.raises(ValueError, match="wire"):
        packager.input_kind("coordinator", "mxfp8", "bf16")
    assert packager.activation_params("situ", "mxfp8", None, None, 0.0) == (1.0, 0.0)
    assert packager.activation_params("situ", "nvfp4", None, None, 0.0) == (1.0, 0.0)
    assert packager.input_kind("coordinator", "nvfp4") == "bf16"
    for activation, weights in (("situ", "fp8"), ("situ", "mxfp4"), ("silu_bf16_product", "mxfp8")):
        with pytest.raises(ValueError, match="SiTU"):
            packager.activation_params(activation, weights, None, None, 0.0)
    g = types.SimpleNamespace(kind="mxfp8", weights="mxfp8", activation="situ", projection="bf16", swiglu_limit=0.0,
                              hidden=4608, slice=1152, experts=384, top_k=8, intermediate=2304, tp=2)
    words = packager.info_words(g, [1, 16, 80, 128, 256, 1024, 4096], True)
    assert words[0] == packager.ABI_VERSION | 6 << 8 | 4 << 16 | 1 << 24
    assert words[1:8] == [4608, 1152, 384, 8, 2304, 2, 7] and len(words) == packager.INFO_WORDS
    assert words[9:18] == [7, 1, 16, 80, 128, 256, 1024, 4096, 0]
    g = types.SimpleNamespace(kind="nvfp4dyn", weights="nvfp4", activation="situ", projection="bf16", swiglu_limit=0.0,
                              hidden=4608, slice=2304, experts=384, top_k=8, intermediate=2304, tp=1)
    words = packager.info_words(g, [1, 16, 80, 128, 256, 1024, 4096], False)
    assert words[0] == packager.ABI_VERSION | 7 << 8 | 4 << 16 | 1 << 24 and words[7] == 1
    assert words[9:18] == [7, 1, 16, 80, 128, 256, 1024, 4096, 0]

    _, scopes = aot.config_scopes(dict(FAMILY="inkling2", MODEL_ID="fixture/Inkling-2-Small-MXFP8", SPARK_COUNT="4"))
    assert scopes["CUTEAFD_WIP_INKLING2_AOT"] == "ON"
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == "inkling2:mxfp8"
    assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == "inkling2:mxfp8"
    assert cmake_flags("coordinator", scopes)["CUTEAFD_ENABLE_INKLING2_AOT"] == "ON"

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, ROOT / relative)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    release = load("inkling2_release_scope", "scripts/build/release-scope.py")
    monkeypatch.setattr(release, "scopes_module", lambda _: aot)
    (tmp_path / "inkling2.config").write_text("FAMILY=inkling2\nMODEL_ID=fixture/Inkling-2-Small-MXFP8\nSPARK_COUNT=4\n")
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"entries": [{"name": "inkling2", "family": "inkling2", "config": "inkling2.config"}]}))
    derived, _ = release.derive(tmp_path, matrix, "inkling2", {})
    assert derived["CUTEAFD_RELEASE_INKLING2_AOT"] == "ON"
    assert derived["CUTEAFD_RELEASE_MINIMAX_AOT"] == "OFF"
    assert derived["CUTEAFD_RELEASE_EXPERT_FAMILIES"] == "inkling2:mxfp8"
    required = release.requirements(tmp_path, matrix, "inkling2")[0]
    assert required["programs"] == ["dense_trellis_k6", "inkling2", "native_attention"] and required["experts"] == ["inkling2:mxfp8"]
    assert required["spark_experts"] == ["inkling2:mxfp8"]

    placement = load("inkling2_placement_inputs", "scripts/build/export-placement-inputs.py")
    jobs = {name: (exporter, args) for name, exporter, args in placement.export_jobs()}
    args = jobs["programs"][1]
    geometries = args[args.index("--geometry") + 1].split(",")
    start = geometries.index("minimax")
    assert geometries[start:start + 6] == ["minimax", "inkling2", "inkling2_mini", "native_experts", "ernie55f", "lfm3"]
    for package, geometry in (("fp8-inkling2-mxfp8", "inkling2_mxfp8"), ("fp8-inkling2-nvfp4a4", "inkling2_nvfp4")):
        assert jobs["fp8/" + package] == ("package_fp8_moe_aot.py", [
            "--geometry", geometry, "--capacities", placement.fp8_capacities(),
            "--layouts", "tp1,tp2", "--role", "coordinator"])
        assert f'set(package "${{CMAKE_CURRENT_BINARY_DIR}}/fp8/{package}")' in (
            ROOT / "native/cmake/shared/fp8_moe.cmake").read_text()

    for flags, expected in (({"CUTEAFD_ENABLE_INKLING2_AOT": "ON"}, "dense_trellis_k6,inkling2,expert_reply"),
                            ({"CUTEAFD_ENABLE_MINIMAX_AOT": "ON", "CUTEAFD_ENABLE_INKLING2_AOT": "ON"},
                             "minimax,dense_trellis_k6,inkling2,expert_reply")):
        root = tmp_path / "-".join(sorted(flags))
        root.mkdir()
        (root / "CMakeLists.txt").write_text("\n".join([
            "cmake_minimum_required(VERSION 3.18)", "project(inkling2_scope NONE)",
            "set(CUTEAFD_CUDA_ARCHITECTURES 120)", "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)",
            *(f"set({key} {value})" for key, value in flags.items()),
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            f'include("{ROOT / "native/cmake/shared/dsv4_programs.cmake"}")',
            'file(WRITE "${CMAKE_BINARY_DIR}/scope.json" "${CUTEAFD_PROGRAM_GEOMETRY}|${CUTEAFD_DENSE_TRELLIS_FAMILIES}|${CUTEAFD_EXLR8_FAMILIES}")',
        ]))
        result = subprocess.run(["cmake", "-S", str(root), "-B", str(root / "build")],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (root / "build/scope.json").read_text() == expected + "|inkling2|"
    fp8 = (ROOT / "native/cmake/shared/fp8_moe.cmake").read_text()
    assert 'set(package "${CMAKE_CURRENT_BINARY_DIR}/fp8/fp8-inkling2-mxfp8")' in fp8
    for script in ("build-wip-artifacts.sh", "build-release-artifacts.sh"):
        assert "*:nvfp4|*:nvfp4a4|*:mxfp8)" in (ROOT / "scripts/build" / script).read_text()


def test_qwen4_moe_coordinator_exports_the_mc_compact_dense_trellis_core(tmp_path):
    """#610: the SM120 Qwen4 MoE coordinator scope carries qwen4moe's K6/K8 dense trellis shapes
    (the MC compact views); the SM121 Spark scope stays routed W8A8 only. The placement export
    requests the same family."""
    import subprocess
    cmake = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    for role, expected in (("coordinator", "qwen4moe,qwen4moe_fp8,dense_trellis_k6,expert_reply|qwen4moe"),
                           ("spark", "qwen4moe_fp8,expert_reply|")):
        source = tmp_path / role
        source.mkdir()
        (source / "CMakeLists.txt").write_text("\n".join([
            "cmake_minimum_required(VERSION 3.18)", "project(qwen4moe_scope NONE)",
            f"set(CUTEAFD_CUDA_ARCHITECTURES {120 if role == 'coordinator' else 121})",
            "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)", "set(CUTEAFD_ENABLE_QWEN4_MOE_AOT ON)",
            f"set(CUTEAFD_EXLR8_ROLE {role})",
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            f'include("{cmake}")',
            'file(WRITE "${CMAKE_BINARY_DIR}/scope.txt" "${CUTEAFD_PROGRAM_GEOMETRY}|${CUTEAFD_DENSE_TRELLIS_FAMILIES}")',
        ]))
        build = source / "build"
        result = subprocess.run(["cmake", "-S", str(source), "-B", str(build)],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (build / "scope.txt").read_text() == expected
    spec = importlib.util.spec_from_file_location("qwen4moe_placement_inputs", ROOT / "scripts/build/export-placement-inputs.py")
    placement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(placement)
    programs = {name: args for name, _, args in placement.export_jobs()}["programs"]
    assert "qwen4moe" in programs[programs.index("--dense-trellis-families") + 1].split(",")


def test_native_segment_geometry_is_in_coordinator_and_spark_manifests(tmp_path):
    import subprocess
    cmake = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    for arch in (120, 121):
        source = tmp_path / str(arch)
        source.mkdir()
        (source / "CMakeLists.txt").write_text("\n".join([
            "cmake_minimum_required(VERSION 3.18)", "project(native_segments NONE)",
            f"set(CUTEAFD_CUDA_ARCHITECTURES {arch})",
            "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)", "set(CUTEAFD_ENABLE_V41_EXPERT_AOT ON)",
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            f'include("{cmake}")',
            'file(WRITE "${CMAKE_BINARY_DIR}/scope.txt" "${CUTEAFD_PROGRAM_GEOMETRY}")',
        ]))
        build = source / "build"
        result = subprocess.run(["cmake", "-S", str(source), "-B", str(build)],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
        assert (build / "scope.txt").read_text().split(",").count("native_experts") == 1


def test_routed_fitq_markers_select_the_glm_flash_k46_fitq_package(tmp_path, monkeypatch):
    """Routed .fitq markers select exl3-glmf-k4q4k6-fitq on both scopes; mixed or non-Flash FITQ fails closed."""
    import json
    import pytest
    monkeypatch.setenv('HF_HOME', str(tmp_path))
    routed = 'model.layers.1.mlp.experts.0.gate_proj'

    def scopes(family, model, weight_map):
        snap = tmp_path / ('hub/models--' + model.replace('/', '--') + '/snapshots/rev')
        snap.mkdir(parents=True, exist_ok=True)
        (snap / 'config.json').write_text(json.dumps({'quantization_config': {'quant_method': 'exl3', 'codebook': 'fitq'}}))
        (snap / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': weight_map}))
        values = dict(MODEL_ID=model, MODEL_REVISION='rev', SPARK_COUNT='4', RTX_GPUS='1')
        return aot.family_scopes([dict(family=family, name='card', config=None)], lambda _: values)

    fitq = {f'{routed}.{suffix}': 's1.safetensors' for suffix in ('trellis', 'fitq', 'fitq_srow')}
    flash = scopes('glm5_flash', 'test/GLM-5.3-Flash-FITQ', fitq)
    for key in ('CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES', 'CUTEAFD_WIP_EXPERT_FAMILIES'):
        families = set(flash[key].split(';'))
        assert 'glmf:exl3-k4q4k6-fitq' in families and not {'glmf:exl3-k34', 'glmf:exl3-k34-mul1'} & families
    with pytest.raises(ValueError, match='GLM 5.3 Flash, Qwen4 MoE and NemoChonk only'):
        scopes('glm5', 'test/GLM-5.3-FITQ', fitq)
    with pytest.raises(ValueError, match=r'mixed routed EXL3 codebooks \(\.mul1 and \.fitq\)'):
        scopes('glm5_flash', 'test/GLM-5.3-Flash-mixed', {**fitq, 'model.layers.1.mlp.experts.1.up_proj.mul1': 's1.safetensors'})
    with pytest.raises(ValueError, match=r'no routed \.mcg, \.mul1 or \.fitq markers'):
        scopes('glm5_flash', 'test/GLM-5.3-Flash-dense', {'language_model.lm_head.fitq': 's0.safetensors'})


def test_fitq_wip_uses_stored_row_scale_dtype_and_native_codebook_tags(tmp_path, monkeypatch):
    import json
    import pytest

    monkeypatch.setenv('HF_HOME', str(tmp_path))
    src = ROOT / 'rust/crates/cuteafd-loader-placement/tests/fitq_3p5/goldens/quantize_config.json'
    metadata = json.loads(src.read_text())
    first, = metadata['tensor_storage']
    second = first.replace('.up_proj', '.gate_proj')
    for case, (dtype, width, codes, tag) in enumerate([
            ('float16', '2', ('fitq_t4', 'fitq_t4'), '4q4k6'),
            ('float32', '4', ('fitq_t4', 'fitq_q4k6'), '4q4k6'),
            ('float32', '4', ('fitq_q4k6', 'fitq_q4k6'), '4q4k6'),
            ('float32', '4', ('fitq_q3k2p5', 'fitq_q2k3p5'), 'q3k2p5q2k3p5'),
            ('float32', '4', ('fitq_fq2', 'fitq_fq2'), 'fq2fq3'),
            ('float32', '4', ('fitq_fq3', 'fitq_fq3'), 'fq2fq3'),
            ('float32', '4', ('fitq_fq3', 'fitq_fq2'), 'fq2fq3'),
            ('float32', '4', ('fitq_fq2', 'fitq_q3k2p5'), 'fq2q3k2p5'),
            ('float32', '4', ('fitq_q3k2p5', 'fitq_fq3'), 'q3k2p5fq3'),
            ('float32', '4', ('fitq_fq3', 'fitq_q2k3p5'), 'fq3q2k3p5'),
            ('float32', '4', ('fitq_t4', 'fitq_fq3'), 'fq34'),
            ('float32', '4', ('fitq_q2k3p5', 'fitq_t4'), 'q2k3p54'),
            ('float32', '4', ('fitq_q2k3p5', 'fitq_q3k4p5'), 'q2k3p5q3k4p5'),
            ('float32', '4', ('fitq_t4', 'fitq_q3k4p5'), '4q3k4p5'),
            ('float32', '4', ('fitq_t4', 'fitq_q3k5'), '4q3k5'),
            ('float32', '4', ('fitq_q3k4p5', 'fitq_q3k5'), 'q3k4p5q3k5'),
            # Flat half steps map to their canonical exported pair with an empty second tier (#929).
            ('float32', '4', ('fitq_q3k2p5', 'fitq_q3k2p5'), 'q3k2p5fq3'),
            ('float32', '4', ('fitq_q2k3p5', 'fitq_q2k3p5'), 'q2k3p54'),
            ('float32', '4', ('fitq_q3k4p5', 'fitq_q3k4p5'), '4q3k4p5'),
            ('float32', '4', ('fitq_q3k5', 'fitq_q3k5'), '4q3k5')]):
        model = f'test/FITQ-{case}'
        snap = tmp_path / ('hub/models--' + model.replace('/', '--') + '/snapshots/rev')
        snap.mkdir(parents=True)
        fmt = 2 if width == '2' else 3
        quant = {'quant_method': 'exl3', 'fitq_format': fmt}
        config = {'quantization_config': quant, 'text_config': {'quantization_config': quant.copy()}}
        (snap / 'config.json').write_text(json.dumps(config))
        storage = {name: dict(codebook=code, stored_tensors={name + '.fitq_srow': dict(torch_dtype=dtype)})
                   for name, code in zip((first, second), codes)}
        (snap / 'quantize_config.json').write_text(json.dumps({'fitq_format': fmt, 'tensor_storage': storage}))
        (snap / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {
            f'{name}.{suffix}': 's1.safetensors' for name in storage for suffix in ('trellis', 'fitq', 'fitq_srow')}}))
        values = dict(MODEL_ID=model, MODEL_REVISION='rev', SPARK_COUNT='2', RTX_GPUS='1')
        for family, geometry in [('glm5_flash', 'glmf'), ('qwen4_moe', 'qwen4moe')]:
            env = aot.family_scopes([dict(family=family, resolved_values=values)], None)
            assert env['CUTEAFD_WIP_FITQ_SROW_BYTES'] == width
            for role, key in [('coordinator', 'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'),
                              ('expert', 'CUTEAFD_WIP_EXPERT_FAMILIES')]:
                assert f'{geometry}:exl3-k{tag}-fitq' in env[key].split(';')
                assert cmake_flags(role, env)['CUTEAFD_FITQ_SROW_BYTES'] == width
    with pytest.raises(ValueError, match='different row-scale widths'):
        aot.family_scopes([dict(family='qwen4_moe', resolved_values=dict(values, MODEL_ID=f'test/FITQ-{case}'))
                           for case in (0, 1)], None)
    for invalid in (2, 4, '3', 3.0, None):
        config['text_config']['quantization_config']['fitq_format'] = invalid
        (snap / 'config.json').write_text(json.dumps(config))
        with pytest.raises(ValueError, match='fitq_format'):
            aot.fitq_native_scope(values, {})
    del config['text_config']['quantization_config']['fitq_format']
    (snap / 'config.json').write_text(json.dumps(config))
    with pytest.raises(ValueError, match='conflicting fitq_format'):
        aot.fitq_native_scope(values, {})
    (snap / "config.json").write_text("{}")
    (snap / "quantize_config.json").write_text(json.dumps({"tensor_storage": storage}))
    with pytest.raises(ValueError, match="declares no fitq_format: format 1.0 is retired"):
        aot.fitq_native_scope(values, {})
    for version, dtype in ((2, 'float32'), (3, 'float16')):
        (snap / 'config.json').write_text(json.dumps({'quantization_config': {'fitq_format': version}}))
        storage[first]['stored_tensors'][first + '.fitq_srow']['torch_dtype'] = dtype
        (snap / 'quantize_config.json').write_text(json.dumps({'fitq_format': version, 'tensor_storage': storage}))
        with pytest.raises(ValueError, match='fitq_format'):
            aot.fitq_native_scope(values, {})
    # Dense-only FITQ codes (e.g. fitq_q3k5p5) must still fail closed as routed experts.
    (snap / 'config.json').write_text(json.dumps({'quantization_config': {'fitq_format': 3}}))
    bad_storage = {first: dict(codebook='fitq_q3k5p5', stored_tensors={first + '.fitq_srow': dict(torch_dtype='float32')})}
    (snap / 'quantize_config.json').write_text(json.dumps({'fitq_format': 3, 'tensor_storage': bad_storage}))
    with pytest.raises(ValueError, match='Expected a supported FITQ 2.0 expert pair'):
        aot.fitq_native_scope(values, {})


def test_qwen4_moe_mc_scopes_select_the_codebook_package_at_even_spark_worlds(tmp_path, monkeypatch):
    """Qwen4 MoE MC quants (#610, #614, #726) scope their exl3-qwen4moe package on the coordinator
    and, with Sparks, on the Spark workers at that card's even world (1, 2 or 4; no compact
    storage) for K4 (MCG/MUL1/FITQ). MCG/MUL1 K2 stay RTX-only until
    they have Spark layouts (#630)."""
    import json
    import pytest
    monkeypatch.setenv('HF_HOME', str(tmp_path))
    routed = 'model.language_model.layers.1.mlp.experts.0.gate_proj'

    def scopes(codebook, sparks, bits=4, codes=None, storage=True, fitq_format=2):
        if codes is None and storage and codebook == 'fitq' and bits in (2, 3):
            codes = (f'fitq_t{bits}',)
        model = (f'test/Qwen4-35B-A3B-{codebook.upper()}-K{bits}-MC' + (f'-{codes[0]}' if codes else '')
                 + ('' if fitq_format else '-unstated'))
        snap = tmp_path / ('hub/models--' + model.replace('/', '--') + '/snapshots/rev')
        snap.mkdir(parents=True, exist_ok=True)
        # FITQ packages state their format in every declaration; format 1.0 states none (#874: retired).
        stated = {'fitq_format': fitq_format} if codebook == 'fitq' and fitq_format else {}
        (snap / 'config.json').write_text(json.dumps(
            {'quantization_config': {'quant_method': 'exl3', 'codebook': codebook, 'bits': bits, **stated}}))
        if codes is not None:
            # quantize_config.json names each routed module's storage code (FITQ Q codes, #796).
            (snap / 'quantize_config.json').write_text(json.dumps({**stated, 'tensor_storage': {
                f'model.language_model.layers.1.mlp.experts.{expert}.down_proj': {'codebook': code}
                for expert, code in enumerate(codes)} | {
                'mtp.layers.0.mlp.experts.0.down_proj': {'codebook': 'fitq_t4'},
                'model.language_model.layers.1.self_attn.q_proj': {'codebook': 'fitq_q4k6'}}}))
        markers = ('trellis', codebook) + (('fitq_srow',) if codebook == 'fitq' else ())
        (snap / 'model.safetensors.index.json').write_text(json.dumps(
            {'weight_map': {f'{routed}.{suffix}': 's1.safetensors' for suffix in markers}}))
        values = dict(MODEL_ID=model, MODEL_REVISION='rev', SPARK_COUNT=str(sparks), RTX_GPUS='1')
        return aot.family_scopes([dict(family='qwen4_moe', name='card', config=None)], lambda _: values)

    for codebook, bits, package in (
        ('mcg', 4, 'qwen4moe:exl3-k45'),
        ('mul1', 4, 'qwen4moe:exl3-k45-mul1'),
        ('fitq', 4, 'qwen4moe:exl3-k4q4k6-fitq'),
    ):
        local = scopes(codebook, 0, bits)
        assert local['CUTEAFD_WIP_QWEN4_MOE_AOT'] == 'ON'
        assert local['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == package
        assert local['CUTEAFD_WIP_EXPERT_FAMILIES'] == '' and local['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == ''
        for sparks in (1, 2, 4):
            spark = scopes(codebook, sparks, bits)
            assert spark['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == package
            assert spark['CUTEAFD_WIP_EXPERT_FAMILIES'] == package
            assert spark['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == f'qwen4moe={sparks}'
        for sparks in (3, 6):
            with pytest.raises(ValueError, match='need 1, 2 or 4 Sparks'):
                scopes(codebook, sparks, bits)
    for codebook, bits, package in (('mcg', 2, 'qwen4moe:exl3-k23'), ('mul1', 2, 'qwen4moe:exl3-k23-mul1')):
        local = scopes(codebook, 0, bits)
        assert local['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == package
        assert local['CUTEAFD_WIP_EXPERT_FAMILIES'] == '' and local['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == ''
        with pytest.raises(ValueError, match='no Spark layout yet'):
            scopes(codebook, 2, bits)
    # Uniform MCG/MUL1 K3 runs on the K2/K3 package's K3 tier (#796 C4), RTX only.
    for codebook, package in (('mcg', 'qwen4moe:exl3-k23'), ('mul1', 'qwen4moe:exl3-k23-mul1')):
        assert scopes(codebook, 0, 3)['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == package
        with pytest.raises(ValueError, match='no Spark layout yet'):
            scopes(codebook, 2, 3)
    for bits, codes in ((2, ("fitq_q3k2",)), (3, ("fitq_q3k3",)), (3, ("fitq_t3", "fitq_t2"))):
        with pytest.raises(ValueError, match="supported FITQ 2.0 expert pair"):
            scopes("fitq", 0, bits, codes)
    for bits in (2, 3):
        with pytest.raises(ValueError, match='supported FITQ 2.0 expert pair'):
            scopes('fitq', 0, bits, storage=False)
    assert scopes('fitq', 0, 4, storage=False)['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'qwen4moe:exl3-k4q4k6-fitq'
    with pytest.raises(ValueError, match='declares no fitq_format: format 1.0 is retired'):
        scopes('fitq', 0, 4, ('fitq_t4',), fitq_format=None)


def test_qwen4_moe_release_scopes_without_local_config_use_recorded_bits(tmp_path, monkeypatch):
    """Without a local config.json (only model.safetensors.index.json present), known Qwen4 MoE
    MC releases use their recorded routed width and codebook, while unknown MC checkpoints fail closed."""
    import json
    import pytest
    monkeypatch.setenv('HF_HOME', str(tmp_path))
    monkeypatch.setenv('CUTEAFD_NAMESPACE_ROOT', str(tmp_path / 'empty-ns'))
    routed = 'model.language_model.layers.1.mlp.experts.0.gate_proj'

    def load_cfg_index_only(name, markers, model_id=None):
        raw = (ROOT / 'examples/configs' / name).read_text().splitlines()
        values = dict(line.split('=', 1) for line in raw if line and not line.startswith('#') and '=' in line)
        if model_id is not None:
            values['MODEL_ID'] = model_id
        snap = tmp_path / ('hub/models--' + values['MODEL_ID'].replace('/', '--') + '/snapshots/' + values['MODEL_REVISION'])
        snap.mkdir(parents=True, exist_ok=True)
        (snap / 'model.safetensors.index.json').write_text(json.dumps(
            {'weight_map': {f'{routed}.{s}': 's1.safetensors' for s in markers}}))
        return values

    for config, model_id, markers, package in (
            ('qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-1spark.config', 'wrldsuksgo2mars/Qwen4-35B-A3B-FITQp-K4-MC', ('trellis', 'fitq', 'fitq_srow'), 'k4q4k6-fitq'),
            ('qwen4-35b-a3b-exl3-k4-mc-mul1-1rtx-1spark.config', None, ('trellis', 'mul1'), 'k45-mul1')):
        values = load_cfg_index_only(config, markers, model_id=model_id)
        release = values['MODEL_ID']
        assert release in aot.QWEN4_MOE_RELEASES
        family, scopes = aot.config_scopes(values)
        assert family == 'qwen4_moe'
        assert scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == f'qwen4moe:exl3-{package}', release
        assert scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] == f'qwen4moe:exl3-{package}', release
        assert scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'qwen4moe=1'

    with pytest.raises(ValueError, match='config.json is missing'):
        aot.qwen4_moe_exl3_bits({'MODEL_ID': 'example/Qwen4-35B-A3B-FITQ-Unknown-MC'})


def test_ling_fp8_once0_is_explicit_abi7_byte6_not_legacy_post_clamp():
    import pytest

    spec = importlib.util.spec_from_file_location("ling_fp8_package", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    packager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packager)
    g = types.SimpleNamespace(kind="fp8", weights="fp8", activation="silu_fp32_once", projection="bf16",
                              swiglu_limit=0.0, hidden=4096, slice=640, experts=512, top_k=8,
                              intermediate=1280, tp=2)
    words = packager.info_words(g, [1, 64], False)
    assert words[0] == 7 | 1 << 8 | 6 << 16 | 1 << 24 and words[8] == 0
    for limit in (-0.0, 1e-100, 10.0, float("nan")):
        g.swiglu_limit = limit
        with pytest.raises(ValueError):
            packager.info_words(g, [1, 64], False)
    g.swiglu_limit = 0.0
    g.weights = "bf16"
    with pytest.raises(ValueError):
        packager.info_words(g, [1, 64], False)
    g.weights = "fp8"
    g.activation = "silu_post_clamp_fp32_product"
    assert packager.info_words(g, [1, 64], False)[0] == 7 | 1 << 8 | 2 << 16 | 1 << 24


def test_nemochonk_dense_and_fp8_aot_cmake_placement_and_filtered_worklist(tmp_path, monkeypatch):
    """Review #3393 Blocker #1: wire NemoChonk dense K6/K8 and native FP8 through CMake,
    placement export, and actual export_b12x_dsv4_aot worklists (including filtered
    --only n262144_k5632_m64_f32), with zero diff on non-NemoChonk worklists."""
    import subprocess
    import sys
    import pytest

    cmake = ROOT / "native/cmake/shared/dsv4_programs.cmake"
    # SM120 coordinator with CUTEAFD_ENABLE_NEMOCHONK_AOT=ON adds dense_trellis_k6 + nemochonk.
    src_sm120 = tmp_path / "sm120"
    src_sm120.mkdir()
    (src_sm120 / "CMakeLists.txt").write_text("\n".join([
        "cmake_minimum_required(VERSION 3.18)", "project(nemochonk_scope NONE)",
        "set(CUTEAFD_CUDA_ARCHITECTURES 120)", "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)",
        "set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)",
        "add_custom_target(cuteafd_verify_sparkinfer_source)",
        f'include("{cmake}")',
        'file(WRITE "${CMAKE_BINARY_DIR}/scope.txt" "${CUTEAFD_PROGRAM_GEOMETRY}|${CUTEAFD_DENSE_TRELLIS_FAMILIES}")',
    ]))
    res = subprocess.run(["cmake", "-S", str(src_sm120), "-B", str(src_sm120 / "build")],
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stdout + res.stderr
    assert (src_sm120 / "build/scope.txt").read_text() == "dense_trellis_k6,expert_reply|nemochonk"

    # SM121 and context-split ONLY fail closed when CUTEAFD_ENABLE_NEMOCHONK_AOT=ON.
    for label, arch, split, needle in (
        ("sm121", 121, "OFF", "coordinator programs require the SM120 build"),
        ("split_only", 120, "ONLY", "NemoChonk dense/FP8 core programs cannot be exported with context-split ONLY"),
    ):
        src = tmp_path / label
        src.mkdir()
        (src / "CMakeLists.txt").write_text("\n".join([
            "cmake_minimum_required(VERSION 3.18)", f"project(nemochonk_{label} NONE)",
            f"set(CUTEAFD_CUDA_ARCHITECTURES {arch})", f"set(CUTEAFD_CONTEXT_SPLIT_AOT {split})",
            "set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)",
            "add_custom_target(cuteafd_verify_sparkinfer_source)",
            f'include("{cmake}")',
        ]))
        bad = subprocess.run(["cmake", "-S", str(src), "-B", str(src / "build")],
                             capture_output=True, text=True, timeout=120)
        normalized = " ".join((bad.stdout + bad.stderr).split())
        assert bad.returncode != 0 and needle in normalized, bad.stdout + bad.stderr

    # Placement export includes nemochonk in --dense-trellis-families.
    spec = importlib.util.spec_from_file_location("nemochonk_placement_inputs", ROOT / "scripts/build/export-placement-inputs.py")
    placement = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(placement)
    programs_args = {name: args for name, _, args in placement.export_jobs()}["programs"]
    assert "nemochonk" in programs_args[programs_args.index("--dense-trellis-families") + 1].split(",")

    dsv4, build_for = _dense_worklist(tmp_path, monkeypatch)
    assert dsv4.dense_family_scopes("nemochonk", None) == (("nemochonk",), ())

    # Actual emitted NemoChonk worklist at the shipped decode_rows=64 recipe:
    # both m64 and m128 head (F32) and body (BF16) stages plus m4096 prefill are emitted
    # independently of DSV4 decode_rows=64 so 128-row NemoChonk decode always binds cleanly.
    _, (manifest64, work64) = build_for("nemochonk", decode_rows=64)
    assert manifest64["families"]["dense_trellis_k6"]["architectures"] == ("nemochonk",)
    dense_suffixes = {suffix for fam, suffix, *_ in work64 if fam == "dense_trellis_k6"}
    fp8_items64 = {suffix: (op, params) for fam, suffix, op, params, _ in work64 if fam == "native_attention"}
    for n, k in dsv4.NEMOCHONK_FP8_HEAD_SHAPES:
        assert fp8_items64[f"n{n}_k{k}_m64_f32"] == ("attention_projection", {"max_rows": 64})
        assert fp8_items64[f"n{n}_k{k}_m128_f32"] == ("attention_projection", {"max_rows": 128, "decode_rows": 128})
    assert "n262144_k5632_m64_f32" in fp8_items64
    assert "n262144_k3072_m64_f32" in fp8_items64
    assert "n262144_k5632_m128_f32" in fp8_items64
    assert "n262144_k3072_m128_f32" in fp8_items64
    for n, k in dsv4.NEMOCHONK_FP8_CORE_SHAPES:
        assert fp8_items64[f"n{n}_k{k}_m64"] == ("attention_projection", {"max_rows": 64})
        assert fp8_items64[f"n{n}_k{k}_m128"] == ("attention_projection", {"max_rows": 128, "decode_rows": 128})
        assert fp8_items64[f"n{n}_k{k}_m4096"] == ("attention_projection", {"max_rows": 4096})
    assert {
        "trellis_nemochonk_flash_lm_head_fitq_q4k6",
        "trellis_nemochonk_flash_lm_head_fitq_plain8_k8",
        "trellis_nemochonk_nano_lm_head_fitq_q4k6",
        "trellis_input_k5632_bf16",
        "trellis_input_k3072_bf16",
    } <= dense_suffixes
    assert not any("_r512_" in suffix or "_r1024_" in suffix or "_r4096_" in suffix for suffix in dense_suffixes)

    # Filtered --only worklist matches exact m64 and m128 F32 head suffixes under decode_rows=64.
    args_only, (_, work_only) = build_for(
        "nemochonk", decode_rows=64, only="n262144_k5632_m64_f32,n262144_k5632_m128_f32"
    )
    selected = set(args_only.only.split(","))
    filtered = [(fam, suffix, dsv4.program_stem(fam, suffix, op))
                for fam, suffix, op, _, _ in work_only if suffix in selected]
    assert filtered == [
        ("native_attention", "n262144_k5632_m64_f32", "native_attention_n262144_k5632_m64_f32"),
        ("native_attention", "n262144_k5632_m128_f32", "native_attention_n262144_k5632_m128_f32"),
    ]

    # decode_rows=128 emits the exact same m64 + m128 + m4096 NemoChonk native FP8 inventory.
    _, (_, work128) = build_for("nemochonk", decode_rows=128)
    fp8_items128 = {suffix: (op, params) for fam, suffix, op, params, _ in work128 if fam == "native_attention"}
    assert fp8_items128 == fp8_items64

    # Zero unintended diff on non-NemoChonk dense worklists.
    _, (_, work_glm) = build_for("glm,glmf", decode_rows=64)
    assert not any(fam == "native_attention" for fam, *_ in work_glm)
    assert not any("nemochonk" in suffix for _, suffix, *_ in work_glm)

    # Combined worklist appends nemochonk native FP8 (m64 + m128) without duplicating earlier suffixes.
    _, (_, work_combo) = build_for("glm,glmf,nemochonk", decode_rows=64)
    stems_combo = [dsv4.program_stem(fam, suffix, op) for fam, suffix, op, _, _ in work_combo]
    assert len(stems_combo) == len(set(stems_combo))
    assert "native_attention_n262144_k5632_m64_f32" in stems_combo
    assert "native_attention_n262144_k5632_m128_f32" in stems_combo
    assert "native_attention_n262144_k3072_m128_f32" in stems_combo


def _dense_worklist(tmp_path, monkeypatch):
    from types import ModuleType, SimpleNamespace

    # Build actual worklists in export_b12x_dsv4_aot with stubbed b12x compilers (CPU-only).
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/aot"))
    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION = "0" * 40
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    caps = ModuleType("_sparkinfer_capabilities")
    for probe in ("supports_dense_fitq", "supports_dense_fitq_q4k6", "supports_fused_fitq", "supports_fitq_a8"):
        setattr(caps, probe, lambda: True)
    for probe in ("supports_v41_core", "supports_v41_mul1_decode", "supports_mul1_prefill"):
        setattr(caps, probe, lambda: False)
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)

    fake_torch = ModuleType("torch")
    fake_torch.bfloat16, fake_torch.float32, fake_torch.uint32, fake_torch.uint8 = "bf16", "f32", "u32", "u8"
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    fake_b12x = ModuleType("b12x")
    fake_b12x.__path__ = []
    fake_int = ModuleType("b12x.integration")
    fake_int.__path__ = []
    fake_cute = ModuleType("b12x.integration.cuteafd")
    fake_cute.__path__ = []
    for sym in ("FLASH", "GLM53", "GLM53_FLASH", "MIMO_V2_FLASH", "MIMO_V26_FLASH", "MIMO_V26_PRO",
                "PRO", "QWEN35_9B", "QWEN38_27B", "QWEN38_FLASH_NEXT"):
        setattr(fake_cute, sym, SimpleNamespace(name=sym.lower()))
    fake_lin = ModuleType("b12x.integration.cuteafd.trellis_linear")
    for fn in ("compile_trellis_linear_aot", "compile_trellis_linear_fused_aot",
               "compile_trellis_linear_static_aot", "compile_trellis_linear_h128_a8_aot"):
        setattr(fake_lin, fn, lambda **params: params)
    fake_xf = ModuleType("b12x.integration.cuteafd.trellis_transform")
    fake_xf.compile_trellis_input_aot = lambda **params: params
    fake_xf.compile_trellis_output_aot = lambda **params: params
    for name, mod in (
        ("b12x", fake_b12x),
        ("b12x.integration", fake_int),
        ("b12x.integration.cuteafd", fake_cute),
        ("b12x.integration.cuteafd.trellis_linear", fake_lin),
        ("b12x.integration.cuteafd.trellis_transform", fake_xf),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, "export_b12x_dense_trellis_k6_aot", raising=False)

    dsv4_spec = importlib.util.spec_from_file_location("dsv4_dense_test", ROOT / "python/tools/aot/export_b12x_dsv4_aot.py")
    dsv4 = importlib.util.module_from_spec(dsv4_spec)
    dsv4_spec.loader.exec_module(dsv4)

    props = SimpleNamespace(major=12, minor=0, multi_processor_count=188)

    def build_for(families, *, decode_rows=64, only=None):
        argv = [
            "--output-dir", str(tmp_path / "out"),
            "--geometry", "dense_trellis_k6",
            "--dense-trellis-families", families,
            "--decode-rows", str(decode_rows),
            "--prefill-rows", "4096",
        ]
        if only is not None:
            argv += ["--only", only]
        args = dsv4.parse_args(argv)
        return args, dsv4.build_worklist(args, props)

    return dsv4, build_for


def test_glimmer_static_bf16_projection_worklist(tmp_path, monkeypatch):
    import json

    exporter, build = _dense_worklist(tmp_path, monkeypatch)
    config = json.loads((ROOT / "rust/crates/cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json").read_text())["text_config"]
    h = config["hidden_size"]
    expected = set()
    for ranks in (1, 2):
        q = config["num_attention_heads"] * config["head_dim"] // ranks
        kv = config["num_key_value_heads"] * config["head_dim"] // ranks
        inner = config["intermediate_size"] // ranks
        expected.update((h, n, "bf16") for n in (q, kv, inner))
        expected.update((k, h, "f32" if ranks == 2 else "bf16") for k in (q, inner))
        expected.add((h, config["vocab_size"] // ranks, "f32"))

    for width in (64, 128):
        _, (_, work) = build("glimmer", decode_rows=width)
        projections = [item for item in work if item[0] == "draft_bf16"]
        assert len(projections) == len(expected) == 12
        assert {factory.args for *_, factory in projections} == expected
        for family, suffix, op, params, factory in projections:
            k, n, output = factory.args
            assert exporter.program_stem(family, suffix, op) == (
                f"draft_bf16_k{k}_n{n}" + ("_f32" if output == "f32" else "") + "_static")
            assert factory.func is exporter.compile_draft_bf16_projection
            assert factory.keywords == {"static": True}
            assert params["max_rows"] == 128
