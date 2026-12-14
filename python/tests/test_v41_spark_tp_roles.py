"""CPU-only static checks for the Spark TP2/TP3 native roles.

No torch, CUDA or SparkInfer import happens here: the authoritative role tables
are pure literals inside the exporters, and the native/CMake wiring is checked
from source text. These tests prove the plan-time role geometry and guards
without a GPU so they can run before any export/build lease.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLICES = ROOT / "python" / "tools" / "aot" / "export_b12x_slices_aot.py"
EXPERTS = ROOT / "python" / "tools" / "aot" / "export_b12x_v41_experts_aot.py"
CMAKE = ROOT / "native" / "CMakeLists.txt"
CMAKE_TP = ROOT / "native" / "cmake" / "families" / "deepseek_v41" / "v41_spark_tp_experts.cmake"
HEADER = ROOT / "native" / "shared" / "include" / "cuteafd_experts.h"
REDUCE = ROOT / "native" / "shared" / "cuda" / "route_reduce.cu"
PACK = ROOT / "native" / "shared" / "cuda" / "expert_pack.cu"


def _literal_assignments(path: Path, names: set[str]) -> dict[str, object]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict[str, object] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if isinstance(target, ast.Name) and target.id in names:
            found[target.id] = ast.literal_eval(node.value)
    return found


def _derived_tables(path: Path, names: set[str]) -> dict[str, object]:
    """Evaluate the exporter's role tables, which derive Spark roles from the package ranges."""
    sys.path.insert(0, str(ROOT / "python" / "tools" / "lib"))
    try:
        from spark_packages import native_spark_artifacts
    finally:
        sys.path.pop(0)
    namespace: dict[str, object] = {"native_spark_artifacts": native_spark_artifacts}
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            selected = isinstance(target, ast.Name) and target.id in names
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            selected = (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                        and func.value.id in names)
        else:
            selected = False
        if selected:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def test_spark_tp2_tp3_geometry_is_exact_and_padding_free() -> None:
    tables = _derived_tables(
        SLICES, {"ROLE_GEOMETRY", "ROLE_SM", "ROLE_NATIVE_ID", "SPARK_TP_DEGREE"}
    )
    geometry = tables["ROLE_GEOMETRY"]
    sm = tables["ROLE_SM"]
    native_id = tables["ROLE_NATIVE_ID"]
    degree = tables["SPARK_TP_DEGREE"]

    assert geometry["spark_tp2"] == (384, 1152, 1152, 6)
    assert geometry["spark_tp3"] == (384, 768, 768, 6)
    # Kernel extent equals logical extent for both new roles: no storage padding.
    for role in ("spark_tp2", "spark_tp3"):
        experts, logical, kernel, topk = geometry[role]
        assert experts == 384 and topk == 6
        assert kernel == logical and logical % 32 == 0

    assert sm["spark_tp2"] == (12, 1)
    assert sm["spark_tp3"] == (12, 1)
    assert native_id["spark_tp2"] == 5
    assert native_id["spark_tp3"] == 6
    # TP6 (role 7) is covered by its own contract test; the historical
    # Spark TP degrees must not be disturbed by its addition.
    assert {k: degree[k] for k in ("spark", "spark_tp2", "spark_tp3")} == {
        "spark": 4, "spark_tp2": 2, "spark_tp3": 3
    }
    assert "spark_tp6" not in degree or degree["spark_tp6"] == 6


def test_existing_tp4_and_rtx_roles_are_unchanged() -> None:
    tables = _derived_tables(SLICES, {"ROLE_GEOMETRY", "ROLE_SM", "ROLE_NATIVE_ID"})
    geometry = tables["ROLE_GEOMETRY"]
    sm = tables["ROLE_SM"]
    native_id = tables["ROLE_NATIVE_ID"]

    # Spark TP4 stores its 576 logical columns exactly (no kernel padding) on SM121.
    assert geometry["spark"] == (384, 576, 576, 6)
    assert sm["spark"] == (12, 1)
    assert native_id["spark"] == 1
    # RTX TP2 keeps its SM120 semantics and 1152 extent.
    assert geometry["rtx_tp2"] == (384, 1152, 1152, 6)
    assert sm["rtx_tp2"] == (12, 0)
    assert native_id["rtx_tp2"] == 3
    # Full RTX backbone and coordinator dSpark unchanged.
    assert geometry["rtx_backbone"] == (384, 2304, 2304, 6)
    assert geometry["coordinator"] == (128, 2304, 2304, 3)
    assert geometry["dspark_tp2"] == (128, 1152, 1152, 3)


def test_dsv4_coordinator_roles_share_per_device_handles_and_tp2_symbols() -> None:
    family = (ROOT / 'native/cmake/shared/expert_families.cmake').read_text()
    assert '^(dsv4f|dsv4p):(spark|spark_tp[2-8]|rtx_backbone|rtx_tp2)$' in family
    assert 'if(role MATCHES "^rtx_")' in family
    assert '#define CUTEAFD_EXPERT_PER_DEVICE_HANDLES 1' in family
    assert 'set(symbol "cuteafd_${family}_tp2")' in family
    assert 'set(symbol "cuteafd_${family}_local")' in family
    assert '--geometry "${family}" --role "${role}"' in family
    source = (ROOT / 'native/shared/src/v41_experts.cc').read_text()
    assert '#if defined(CUTEAFD_V41_TP2_EXPERTS) && !defined(CUTEAFD_EXPERT_PER_DEVICE_HANDLES)' in source
    assert 'Variant peer_variants[] = {CUTEAFD_V41_VARIANTS};' in source
    assert 'auto* library_ptr = &module_owner->library;' in source
    # Generated roles omit the canonical input quantizer; that existing
    # quantizer already has two device handles backed by one library.
    assert '!defined(CUTEAFD_EXPERT_VARIANTS_HEADER)' in source
    assert '} input_quant, peer_input_quant;' in source


def test_ordinary_exporter_routes_new_roles_only_through_fp8_slices() -> None:
    tables = _literal_assignments(EXPERTS, {"SPARK_ROLES", "SPARK_TP_DEGREES"})
    roles = tables["SPARK_ROLES"]
    degrees = tables["SPARK_TP_DEGREES"]
    # The Spark TP roles are present with their plan-time degrees; TP6
    # (degree 6) has its own contract test and must not renumber TP2/TP3.
    for role in ("spark", "spark_tp2", "spark_tp3", "spark_tp6"):
        assert role in roles
    assert {k: degrees[k] for k in ("spark", "spark_tp2", "spark_tp3")} == {
        "spark": 4, "spark_tp2": 2, "spark_tp3": 3
    }
    assert degrees.get("spark_tp6") == 6
    source = EXPERTS.read_text(encoding="utf-8")
    assert "Spark TP2/TP3/TP6 use the native FP8 K32 slice export only" in source


def test_cmake_wiring_is_opt_in_and_precompiles_capacities() -> None:
    cmake = CMAKE.read_text(encoding="utf-8")
    assert 'set(CUTEAFD_SPARK_TP_ROLES "" CACHE STRING' in cmake
    assert "include(cmake/families/deepseek_v41/v41_spark_tp_experts.cmake)" in cmake
    assert "CUTEAFD_V41_SPARK_TP_EXPERT_TARGETS" in cmake

    tp = CMAKE_TP.read_text(encoding="utf-8")
    assert "SM121 Spark expert build" in tp
    assert 'set(CUTEAFD_V41_SPARK_TP_EXPERT_ROWS_ARG "${CUTEAFD_V41_TARGET_ROWS_ARG}")' in tp
    assert "--atomic-min-capacity" not in tp
    assert "--role \"${role}\"" in tp
    assert "v41_spark_tp2_experts.cc" in tp
    assert "v41_spark_tp3_experts.cc" in tp
    # The extra artifacts are opt-in: the include only runs for a non-empty list.
    assert 'if(NOT CUTEAFD_SPARK_TP_ROLES STREQUAL "")' in cmake


def test_native_role_ids_and_reducer_abi_are_declared() -> None:
    header = HEADER.read_text(encoding="utf-8")
    assert "5: Spark TP2 shard (intermediate 1152)" in header
    assert "6: Spark TP3 shard (intermediate 768)" in header
    assert "cuteafd_reduce_compact_bf16_eight_planes_async" in header
    assert "const uint16_t* const planes[8]" in header
    assert "cuteafd_reduce_compact_bf16_planes_async" not in header
    assert "uint32_t ranks" in header

    reduce_source = REDUCE.read_text(encoding="utf-8")
    assert "if constexpr (Ranks >= 6)" in reduce_source
    assert "ranks > 8" in reduce_source
    assert "cuteafd_reduce_compact_bf16_planes_async" not in reduce_source
    # The two historical fixed entry points must remain.
    assert "cuteafd_reduce_compact_bf16_async" in reduce_source
    assert "cuteafd_reduce_tp2_compact_bf16_async" in reduce_source


def test_packer_accepts_tp3_extent_and_requires_scale_alignment() -> None:
    # The packer accepts any K32-aligned per-rank extent, including TP3's 768.
    pack = PACK.read_text(encoding="utf-8")
    assert "intermediate % 32 != 0" in pack


def test_spark_tp_width_maps_derive_defaults_and_take_per_role_overrides() -> None:
    tp = CMAKE_TP.read_text(encoding="utf-8")
    # Defaults are derived on every configure (a cached map could retain retired
    # capacities); an explicit per-role *_OVERRIDE variable replaces the default.
    assert 'list(APPEND default_width_map "${rows}:192")' in tp
    assert 'list(APPEND default_wide_width_map "${rows}:192")' in tp
    assert "foreach(world 2 3 6 8)" in tp
    assert 'set(width_var "CUTEAFD_V41_SPARK_TP${world}_SLICE_WIDTH")' in tp
    assert "if(DEFINED ${width_var}_OVERRIDE)" in tp
    assert 'set(${width_var} "${${width_var}_OVERRIDE}")' in tp
    # TP6/TP8 also cover the wide decode rows; TP2/TP3 use the target rows.
    assert "if(world EQUAL 6 OR world EQUAL 8)" in tp
    assert "CUTEAFD_V41_SPARK_TP_SLICE_WIDTH" not in tp


def test_each_role_forwards_its_own_width_map_to_the_exporter() -> None:
    tp = CMAKE_TP.read_text(encoding="utf-8")
    for degree in (2, 3, 6, 8):
        assert f'set(width_map "${{CUTEAFD_V41_SPARK_TP{degree}_SLICE_WIDTH}}")' in tp
    # One shared exporter invocation consumes the role-selected map, so a TP2
    # override cannot leak into the TP3 export or vice versa.
    assert tp.count('--width "${width_map}"') == 1
    assert '--role "${role}"' in tp


def test_spark_tp_width_knobs_leave_the_generic_tp4_knob_untouched() -> None:
    tp = CMAKE_TP.read_text(encoding="utf-8")
    assert "CUTEAFD_V41_EXPERT_SLICE_WIDTH" not in tp
    experts_cmake = (ROOT / "native" / "cmake" / "families" / "deepseek_v41" / "v41_experts.cmake").read_text(
        encoding="utf-8"
    )
    assert 'set(CUTEAFD_V41_EXPERT_SLICE_WIDTH "" CACHE STRING' in experts_cmake


def test_invalid_width_maps_fail_in_the_existing_exporter_validator() -> None:
    # CMake forwards the map untouched; the exporter owns the parser. A map that
    # does not cover every precompiled capacity, or a width outside 32/64/128/192,
    # is a hard parser error before any export runs.
    slices = SLICES.read_text(encoding="utf-8")
    assert "width map must cover every capacity exactly once" in slices
    assert "width must be 32, 64, 128 or 192" in slices
    assert "parser.error(str(error))" in slices
    # No duplicated domain parser in the Spark TP2/TP3 CMake.
    # (Role-list validation may use MATCHES; no line may validate a width map.)
    for line in CMAKE_TP.read_text(encoding="utf-8").splitlines():
        assert not ("MATCHES" in line and "width" in line.lower()), line


def test_width_override_invalidates_stale_exports_without_reconfigure_churn() -> None:
    tp = CMAKE_TP.read_text(encoding="utf-8")
    # Output stems are constant v41_{role}_m{capacity}, so a width change must
    # still invalidate an existing export. A content-stable per-role stamp is a
    # dependency, giving Make (timestamp-driven) the same re-export trigger Ninja
    # gets from the changed command line.
    assert (
        'set(width_stamp "${CMAKE_CURRENT_BINARY_DIR}/v41_${role}_width.stamp")'
        in tp
    )
    assert 'file(GENERATE OUTPUT "${width_stamp}"' in tp
    assert "width=${width_map}" in tp
    assert "atomic_min_capacity=none" in tp
    assert '"${width_stamp}"' in tp
    # Content-stable generation only: no unconditional write that would churn the
    # AOT objects on every unchanged configure.
    assert "file(WRITE" not in tp
    assert "configure_file" not in tp


def test_atomic_threshold_survives_a_width_override() -> None:
    tp = CMAKE_TP.read_text(encoding="utf-8")
    # The width map and the atomic threshold travel in the same exporter command,
    # so overriding a width cannot silently drop direct token accumulation.
    assert '--width "${width_map}"' in tp
    assert "--atomic-min-capacity" not in tp


# --------------------------------------------------------------------------- #
# Real bounded CPU behavior tests (toy CMake/Make fixture + exporter CLI AST)
# --------------------------------------------------------------------------- #

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

import pytest  # noqa: E402


def _load_width_fixture():
    path = Path(__file__).with_name("spark_tp_width_cmake_fixture.py")
    spec = importlib.util.spec_from_file_location("spark_tp_width_cmake_fixture", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cmake_make_width_override_invalidation() -> None:
    if shutil.which("cmake") is None or shutil.which("make") is None:
        pytest.skip("cmake and make are required for the toy fixture")
    fixture = _load_width_fixture()
    steps = fixture.run_width_override_scenario()

    # Initial defaults: both roles export the unchanged map with atomic 256.
    assert len(steps["after_default"]["spark_tp2"]) == 1
    assert len(steps["after_default"]["spark_tp3"]) == 1
    for role in ("spark_tp2", "spark_tp3"):
        assert steps["default_manifests"][role]["width"] == fixture.DEFAULT_MAP
        assert steps["default_manifests"][role]["atomic_min_capacity"] is None

    # TP2 cap80 -> 128 alone: TP2 re-exports, TP3 does not, atomic stays.
    assert len(steps["after_override"]["spark_tp2"]) == 2
    assert steps["override_manifests"]["spark_tp2"]["width"] == fixture.TP2_CAP80_128
    assert steps["override_manifests"]["spark_tp2"]["atomic_min_capacity"] is None
    assert len(steps["after_override"]["spark_tp3"]) == 1
    assert steps["override_manifests"]["spark_tp3"]["width"] == fixture.DEFAULT_MAP

    # Unchanged override reconfigure: no re-export at all (content-stable stamp).
    assert len(steps["after_unchanged"]["spark_tp2"]) == 2
    assert len(steps["after_unchanged"]["spark_tp3"]) == 1

    # Restoring the default invalidates TP2 again (both directions).
    assert len(steps["after_restore"]["spark_tp2"]) == 3
    assert steps["after_restore"]["spark_tp2"][-1]["width"] == fixture.DEFAULT_MAP
    assert len(steps["after_restore"]["spark_tp3"]) == 1


def _exporter_main_block():
    tree = ast.parse(SLICES.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = node.test.left
            if isinstance(left, ast.Name) and left.id == "__name__":
                return node.body
    raise AssertionError("exporter has no __main__ block")


def _run_exporter_cli(argv: list[str]) -> list:
    calls: list = []
    namespace = {
        "argparse": argparse,
        "Path": Path,
        "export": lambda *args, **kwargs: calls.append((args, kwargs)),
        "__doc__": "cli test",
        **_literal_assignments(SLICES, {"FAMILY_GEOMETRY"}),
    }
    module = ast.Module(body=_exporter_main_block(), type_ignores=[])
    code = compile(ast.fix_missing_locations(module), str(SLICES), "exec")
    previous = sys.argv
    sys.argv = ["export_b12x_slices_aot.py"] + argv
    try:
        exec(code, namespace)  # noqa: S102 - executing the exporter's own CLI block
    finally:
        sys.argv = previous
    return calls


def _exporter_argv(width: str, rows: str = "1,16,80") -> list[str]:
    return [
        "--output-dir", "cli-test-output",
        "--role", "spark_tp2",
        "--rows", rows,
        "--width", width,
        "--atomic-min-capacity", "256",
        "--standard-names",
    ]


def test_exporter_cli_accepts_valid_width_maps_and_scalars() -> None:
    calls = _run_exporter_cli(_exporter_argv("1:64,16:192,80:192"))
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert str(args[0]) == "cli-test-output"
    assert args[1] == (1, 16, 80)
    assert args[2] == {1: 64, 16: 192, 80: 192}
    assert args[3] == 256 and args[4] == "spark_tp2"
    assert kwargs["standard_names"] is True
    assert kwargs["family"] == "v41"

    scalar = _run_exporter_cli(_exporter_argv("192"))
    assert scalar[0][0][2] == 192


def test_exporter_cli_rejects_invalid_width_maps(
    capsys: pytest.CaptureFixture
) -> None:
    duplicate_key = ["1:64,1:128,80:192"]
    missing_capacity = ["1:64,80:192", "1:64,16:192"]
    bad_width = ["1:64,16:193,80:192", "1:64,16:0,80:192"]
    for width in duplicate_key + missing_capacity:
        with pytest.raises(SystemExit) as excinfo:
            _run_exporter_cli(_exporter_argv(width))
        assert excinfo.value.code == 2
        assert "width map must cover every capacity exactly once" in capsys.readouterr().err
    for width in bad_width:
        with pytest.raises(SystemExit) as excinfo:
            _run_exporter_cli(_exporter_argv(width))
        assert excinfo.value.code == 2
        assert "width must be 32, 64, 128 or 192" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        _run_exporter_cli(_exporter_argv("1:64,16:192,80:192", rows="1,1,80"))
    assert excinfo.value.code == 2
    assert "rows must be unique capacities in 1..4096" in capsys.readouterr().err


def _slice_recipe():
    tree = ast.parse(SLICES.read_text())
    node = next(node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "numerical_recipe")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SLICES), "exec"), namespace)
    return namespace["numerical_recipe"]


def test_decode_width_recipe_uses_wide_arithmetic_for_m1() -> None:
    tree = ast.parse(EXPERTS.read_text())
    widths = next(node.value for node in ast.walk(tree)
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "widths"
                          for target in node.targets))
    rows = (1, 16, 80, 256, 1024, 4096)
    selected = eval(compile(ast.Expression(widths), str(EXPERTS), "eval"), {"rows": rows})
    assert selected == {capacity: 192 for capacity in rows}
    tp = CMAKE_TP.read_text()
    # The CMake default map selects the 192 wide arithmetic for every capacity.
    assert 'list(APPEND default_width_map "${rows}:192")' in tp



def test_output_decode_recipe_uses_unsplit_m16_for_every_capacity() -> None:
    source = ROOT / "python/tools/aot/export_b12x_v41_fp8_aot.py"
    tree = ast.parse(source.read_text())
    body = next(node.body for node in ast.walk(tree)
                if isinstance(node, ast.If) and isinstance(node.test, ast.Name)
                and node.test.id == "fixed_output")
    recipe = compile(ast.Module(body=body, type_ignores=[]), str(source), "exec")
    for capacity in (1, 16, 64, 80):
        namespace = {"capacity": capacity, "expected_m": capacity}
        exec(recipe, namespace)
        assert namespace["expected_m"] == 16
    text = source.read_text()
    assert "v41_fp8_aot_expected_m(capacity=capacity, input_dim=k, output_dim=n," in text
    assert "decode=decode_mode)" in text
    assert "if fixed_output and split_k != 1:" in text
    assert "if fixed_narrow and split_k != 4:" in text
    assert "if name in (\"q_a\", \"kv\") and not decode_mode and split_k != 1:" in text
    assert "if name in (\"q_a\", \"kv\") and capacity in (64, 256):" in text
    assert "all_m = fixed_narrow" in text
    assert "'plan_sms': 0" in text
    assert "'decode_only': decode_only" in text
    assert "'all_rows': fixed_output or fixed_narrow or capacity == 1" in text


def test_native_manifest_records_inner_accumulation_and_outer_fold() -> None:
    recipe = _slice_recipe()
    for intermediate, planes in ((576, 3), (1152, 6), (768, 4), (384, 2)):
        serial = recipe(192, intermediate, atomic=False, compact=False)
        assert serial["fc2_k_steps"] == 6
        assert serial["plane_count"] == planes
        assert serial["plane_fold"] == "ascending_fp32"
        assert serial["output_kind"] == "fp32_routes"
        prefill = recipe(192, intermediate, atomic=True, compact=False)
        assert prefill["fc2_k_steps"] == 6
        assert prefill["plane_count"] == planes
        assert prefill["plane_fold"] == "atomic_tokens"
        assert prefill["output_kind"] == "fp32_tokens"
        assert prefill != serial
    hybrid = recipe(64, 576, atomic=False, compact=True)
    assert hybrid["implementation"] == "hybrid"
    assert hybrid["plane_fold"] == "hybrid_live_rows"
    source = SLICES.read_text()
    assert "recipe = numerical_recipe(selected_width, intermediate, atomic=atomic, compact=compact)" in source
    assert "numerical_recipe=recipe," in source


def test_compiled_numerical_attestation_is_additive_and_role_scoped() -> None:
    source = SLICES.read_text()
    assert "#define CUTEAFD_EXPERT_REDUCTION_CASES " in source
    assert "recipe['fc2_k_steps']" in source
    assert "{planes},{3 if compact else 2 if atomic else 1},{2 if compact else 1},32,128,128" in source
    native = (ROOT / "native/shared/src/v41_experts.cc").read_text()
    assert "CUTEAFD_JOIN(cuteafd_expert_info, _reduction)" in native
    assert "static_assert(sizeof(cuteafd_expert_info_t) == 64)" in native
    header = HEADER.read_text()
    for prefix in ("v41", "v41_local", "v41_tp2", "v41_spark_tp2", "v41_spark_tp3", "v41_spark_tp6"):
        assert f"cuteafd_{prefix}_expert_info_reduction" in header


def test_native_family_decode_uses_one_wide_recipe_and_shared_admission() -> None:
    cmake = (ROOT / "native/cmake/shared/expert_families.cmake").read_text()
    wide = "1:128,16:128,80:128,256:128,1024:128,4096:128"
    assert f'CUTEAFD_EXPERT_FAMILY_WIDTH "{wide}"' in cmake
    # A cached recipe survives a reused CMakeCache.txt and silently overrides the
    # source (a stale m1 width 64 shipped that way after the wide-recipe change).
    for name, path in (("CUTEAFD_EXPERT_FAMILY_WIDTH", "native/cmake/shared/expert_families.cmake"),
                       ("CUTEAFD_FP8_MOE_CAPACITIES", "native/cmake/shared/fp8_moe.cmake"),
                       ("CUTEAFD_DSV4_DECODE_ROWS", "native/CMakeLists.txt"),
                       ("CUTEAFD_DSV4_PREFILL_ROWS", "native/CMakeLists.txt")):
        line = next(l for l in (ROOT / path).read_text().splitlines() if l.startswith(f"set({name} "))
        assert "CACHE" not in line, name
    assert wide in (ROOT / "scripts/build/compare-sm-exports.py").read_text()
    recipe = _slice_recipe()
    for intermediate in (512, 768, 1024, 1536, 2048, 3072):
        serial = recipe(128, intermediate, atomic=False, compact=False)
        assert serial["fc2_k_steps"] == 4
        assert serial["plane_count"] == intermediate // 128
        assert serial["plane_fold"] == "ascending_fp32"
    ffi = (ROOT / "rust/crates/cuteafd-ffi/src/shared/v41_experts.rs").read_text()
    attestation = ffi.split("pub fn native_expert_reduction", 1)[1].split("fn expert_info_for", 1)[0]
    assert "let name = family_symbol(name)?;" in attestation
    for prefix in ("v41", "v41_local", "v41_tp2", "v41_spark_tp2", "v41_spark_tp3", "v41_spark_tp6"):
        assert f"cuteafd_{prefix}_expert_info_reduction" in attestation
    shared = ROOT / "rust/crates/cuteafd-daemon-shared/src/shared"
    execution = (shared / "experts/execution.rs").read_text()
    admission = execution.split("fn native_reduction_plan", 1)[1].split("#[derive", 1)[0]
    assert "expert_geometry().family()" not in admission
    assert "ExpertReductionPlan::native" in admission
    assert "ExpertReductionPlan::native" in (shared / "experts/rtx/native.rs").read_text()
    assert "ExpertReductionPlan::native" in (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/exl3/local.rs").read_text()


def test_native_m1_fc2_partition_changes_launch_only() -> None:
    tree = ast.parse(SLICES.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "fc2_n_splits")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SLICES), "exec"), namespace)
    select = namespace["fc2_n_splits"]
    assert select("spark", 1, 128, 4096) == 2
    assert select("spark", 1, 128, 7168) == 2
    assert select("rtx_tp2", 1, 128, 4096) == 2
    assert select("rtx_tp2", 1, 128, 7168) == 2
    for role in ("rtx_backbone", "coordinator", "spark_tp2", "spark_tp3", "spark_tp6"):
        assert select(role, 1, 128, 4096) == 1
    for capacity in (2, 16, 80, 256, 1024, 4096):
        assert select("spark", capacity, 128, 4096) == 1
        assert select("rtx_tp2", capacity, 128, 4096) == 1
    assert select("spark", 1, 64, 4096) == 1
    assert select("spark", 1, 128, 384) == 1
    assert select("rtx_tp2", 1, 64, 4096) == 1
    assert select("rtx_tp2", 1, 128, 384) == 1
    recipe = _slice_recipe()(128, 512, atomic=False, compact=False)
    assert recipe["fc2_k_steps"] == 4 and recipe["plane_count"] == 4
    assert recipe["plane_fold"] == "ascending_fp32"
    recipe = _slice_recipe()(128, 1024, atomic=False, compact=False)
    assert recipe["fc2_k_steps"] == 4 and recipe["plane_count"] == 8
    assert recipe["plane_fold"] == "ascending_fp32"
