"""Pure-Python V4.1 exporter, shared planner recipe, and capacity contract crosschecks."""
import ast
import importlib.util
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]


def test_v41_export_capacity_contract():
    path = ROOT / "python/tools/lib/v41_capacities.py"
    spec = importlib.util.spec_from_file_location("v41_capacities", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source = (ROOT / "rust/crates/cuteafd-core/src/dspark_verify.rs").read_text()
    assert re.search(r"V41_DECODE_CAPACITIES: \[usize; 3\] = \[1, 16, V41_VERIFY_ROWS\]", source)
    assert module.DECODE_CAPACITIES == (1, 16, module.VERIFY_ROWS)
    assert module.TARGET_CAPACITIES[:3] == module.DECODE_CAPACITIES
    assert module.DRAFT_LEGACY_ROWS not in module.DECODE_CAPACITIES
    assert module.DRAFT_WIDE_ROWS not in module.DECODE_CAPACITIES
    assert module.DRAFT_LEGACY_ROWS == 16 * 5
    assert 32 * 7 <= module.DRAFT_WIDE_ROWS
    cmake = (ROOT / "native/CMakeLists.txt").read_text()
    assert "V41_${name}: usize" in cmake
    assert "set(CUTEAFD_V41_TARGET_ROWS 1 16 ${CUTEAFD_V41_VERIFY_ROWS}" in cmake
    for name in ("v41_tp2_experts", "v41_local_experts", "v41_spark_tp_experts"):
        text = (ROOT / f"native/cmake/families/deepseek_v41/{name}.cmake").read_text()
        assert "CUTEAFD_V41_TARGET_ROWS" in text
        assert "1,16,80,256" not in text


def test_native_manifest_decode_contract_matches_shared_planner_recipe():
    path = ROOT / "python/tools/lib/mxfp4_layouts.py"
    spec = importlib.util.spec_from_file_location("capacity_recipe", path)
    recipe = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(recipe)
    source = ast.parse((ROOT / "python/tools/aot/export_b12x_slices_aot.py").read_text())
    export = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "export")
    record = next(n for n in ast.walk(export) if isinstance(n, ast.keyword) and n.arg == "decode_capacities")
    expression = compile(ast.Expression(record.value), "manifest-decode-capacities", "eval")
    for family in ("v41", "dsv4f", "dsv4p"):
        for role in (
            "spark", "spark_tp2", "spark_tp3", "spark_tp6", "spark_tp8",
            "spark_w320", "rtx_backbone", "rtx_tp2", "coordinator", "dspark_tp2",
        ):
            capacities, decode = recipe.native_export_capacities(family, role)
            actual = eval(
                expression,
                {"native_export_capacities": recipe.native_export_capacities,
                 "capacities": capacities, "family": family, "role": role},
            )
            assert actual == list(decode)
            expected = (80 if family != "v41" or role in ("coordinator", "dspark_tp2")
                        else 256 if role in ("spark", "spark_tp6", "spark_tp8") else 64)
            assert decode[-1] == expected
    # V4.1 hidden 5120 inherits m80's tile/split recipe at m64 (not measured/tuned).
    # Follow-up: screen E384/top6 on kakapo/maxq.
    for row in recipe.layouts()["native_slices"]:
        if row["hidden"] == 5120 and 80 in row["capacities"]:
            assert recipe.native_slice_width(5120, row["width"], row["sm"], 64, 192) == recipe.native_slice_width(5120, row["width"], row["sm"], 80, 192)
            assert recipe.native_fc1_k_splits(5120, row["width"], row["sm"], 64) == recipe.native_fc1_k_splits(5120, row["width"], row["sm"], 80)


def test_v41_terminal_head_bound_is_derived_for_wide_lanes():
    source = (ROOT / "rust/crates/cuteafd-core/src/dspark_verify.rs").read_text()
    assert "V41_VOCAB_ROWS: usize = V41_MAX_DRAFT_MEMBERS * (MAX_DSPARK_PROPOSALS + 1)" in source
    cmake = (ROOT / "native/CMakeLists.txt").read_text()
    assert 'CUTEAFD_V41_VOCAB_ROWS "${CUTEAFD_V41_MAX_DRAFT_MEMBERS} * (${CMAKE_MATCH_1} + 1)"' in cmake
    native = (ROOT / "native/families/deepseek_v41/cuda/v41_dspark.cu").read_text()
    assert "rows > CUTEAFD_V41_VOCAB_ROWS" in native
    assert "vocabulary_merge_greedy<<<1, CUTEAFD_V41_VOCAB_ROWS" in native
    assert "output, 5120, 128" not in native


def test_nvfp4_wave_capacity_metadata_is_format_specific():
    local = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/local.rs").read_text()
    rank = (ROOT / "rust/crates/cuteafd-daemon-shared/src/shared/experts/rtx/native.rs").read_text()
    assert local.count("if nvfp4 { library.nvfp4_expert_exports(2)? }") == 2
    assert "if nvfp4 { Self::capacities(capacity)? }" not in local
    assert "if nvfp4 { library.nvfp4_expert_exports(3)? }" in rank
    assert "if nvfp4 { device.library.nvfp4_expert_exports(3)? }" in rank


def test_decode_recipe_bound_is_the_wide_spark_decode_cover():
    """mxfp4_layouts' decode-recipe bound is the Rust V41_SPARK_DECODE_ROWS literal."""
    source = (ROOT / "rust/crates/cuteafd-core/src/dspark_verify.rs").read_text()
    rows = int(re.search(r"pub const V41_SPARK_DECODE_ROWS: usize = (\d+);", source)[1])
    spec = importlib.util.spec_from_file_location("decode_recipe_bound", ROOT / "python/tools/lib/mxfp4_layouts.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.DECODE_RECIPE_ROWS == rows == 128
    for width, role, split in [(576, "spark", 1), (384, "spark_tp6", 2), (288, "spark_tp8", 1)]:
        assert module.native_export_capacities("v41", role)[1] == (1, 16, 64, rows, 256)
        assert module.native_slice_width(5120, width, 121, rows, 192) == module.native_slice_width(5120, width, 121, 1, 192) == 128
        assert module.native_fc1_k_splits(5120, width, 121, rows) == module.native_fc1_k_splits(5120, width, 121, 1) == split
        assert module.native_slice_width(5120, width, 121, 256, 192) == 128
        assert module.native_fc1_k_splits(5120, width, 121, 256) == split
        assert not module.native_prefill(5120, width, 121, 256, 384, 6)


def test_v41_wide_recipe_matches_exact_native_world_artifacts():
    """Fixed V41 geometry makes 4/6/8 single-width worlds, never spark_w*."""
    import pytest

    def load(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "python/tools/lib" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    capacities, packages, recipe = map(load, ("v41_capacities", "spark_packages", "mxfp4_layouts"))
    intermediate = packages.package_entry("v41", "mxfp4")["intermediate"]
    assert intermediate == 2304
    artifacts = packages.native_spark_artifacts("v41")
    wide_rows = {capacities.SPARK_DECODE_ROWS, capacities.SPARK_MAX_DECODE_ROWS}
    derived_keys = set()
    for world, role in [(4, "spark"), (6, "spark_tp6"), (8, "spark_tp8")]:
        unit = recipe.ownership_unit(intermediate, world)
        assert unit == 32 and (intermediate // unit) % world == 0
        artifact, = artifacts[world]
        assert artifact.name == role and artifact.logical == intermediate // world
        assert artifact.stored == artifact.logical
        assert role in capacities.SPARK_WIDE_ROLES
        assert wide_rows <= set(recipe.native_export_capacities("v41", role)[1])
        derived_keys.add((5120, artifact.logical, 121))

    assert {a.name for w in (4, 6, 8) for a in artifacts[w]} == set(capacities.SPARK_WIDE_ROLES)
    assert len(derived_keys) == len(capacities.SPARK_WIDE_ROLES)
    for key in derived_keys:
        for removed in wide_rows:
            data = recipe.layouts()
            row, = [r for r in data["native_slices"] if (r["hidden"], r["width"], r["sm"]) == key]
            index = row["capacities"].index(removed)
            row["capacities"].pop(index)
            row["slices"].pop(index)
            if "fc1_k_splits" in row:
                row["fc1_k_splits"].pop(index)
            with pytest.raises(ValueError, match="must explicitly cover m128 and m256"):
                recipe.validate(data)
        data = recipe.layouts()
        row, = [r for r in data["native_slices"] if (r["hidden"], r["width"], r["sm"]) == key]
        row.setdefault("prefill", []).append(capacities.SPARK_MAX_DECODE_ROWS)
        with pytest.raises(ValueError, match="without STREAM"):
            recipe.validate(data)


def test_spark_wide_cmake_rows_stamps_and_override_coverage(tmp_path):
    """Configure the real two role producers and exercise the invalid CLI only."""
    import shlex
    import subprocess
    import sys

    source, build = tmp_path / "native", tmp_path / "build"
    source.mkdir()
    # These exact repo inputs are read by the real role CMake file. Configuration
    # alone generates its export commands; no native compiler/export is launched.
    for name in ("python", "scripts"):
        (tmp_path / name).symlink_to(ROOT / name, target_is_directory=True)
    for name in ("families", "shared"):
        (source / name).symlink_to(ROOT / "native" / name, target_is_directory=True)
    cmake = ROOT / "native/cmake/families/deepseek_v41/v41_spark_tp_experts.cmake"
    capacity_source = ROOT / "rust/crates/cuteafd-core/src/dspark_verify.rs"
    (source / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(wide_decode_roles NONE)
set(CUTEAFD_ENABLE_V41_EXPERT_AOT ON)
set(CUTEAFD_V41_EXPERT_ROLE spark)
set(CUTEAFD_SPARK_TP_ROLES tp6 tp8)
set(CUTEAFD_NATIVE_ARTIFACTS_v41_6 spark_tp6)
set(CUTEAFD_NATIVE_ARTIFACTS_v41_8 spark_tp8)
set(CUTEAFD_V41_CAPACITY_SOURCE "{capacity_source.as_posix()}")
set(CUTEAFD_V41_TARGET_ROWS 1 16 64 256 1024 4096)
list(JOIN CUTEAFD_V41_TARGET_ROWS "," CUTEAFD_V41_TARGET_ROWS_ARG)
set(CUTEAFD_V41_SPARK_WIDE_ROWS ${{CUTEAFD_V41_TARGET_ROWS}} 128)
list(SORT CUTEAFD_V41_SPARK_WIDE_ROWS COMPARE NATURAL)
list(REMOVE_DUPLICATES CUTEAFD_V41_SPARK_WIDE_ROWS)
list(JOIN CUTEAFD_V41_SPARK_WIDE_ROWS "," CUTEAFD_V41_SPARK_WIDE_ROWS_ARG)
set(Python3_EXECUTABLE "{sys.executable}")
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{cmake.as_posix()}")
""")

    def configure(*args):
        result = subprocess.run(["cmake", "-G", "Unix Makefiles", "-S", str(source), "-B", str(build), *args],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr

    def export_command(world):
        commands = [shlex.split(line.strip()) for path in build.glob("CMakeFiles/*.dir/build.make")
                    for line in path.read_text().splitlines()
                    if line.startswith("\t") and "export_b12x_slices_aot.py" in line
                    and f"--role spark_tp{world} " in line]
        command, = commands
        return command

    rows = "1,16,64,128,256,1024,4096"
    width = ",".join(f"{n}:192" for n in rows.split(","))
    configure()
    for world in (6, 8):
        role = f"spark_tp{world}"
        assert (build / f"v41_{role}_width.stamp").read_text() == f"role={role}\nwidth={width}\natomic_min_capacity=none\n"
        command = export_command(world)
        assert command[command.index("--rows") + 1] == rows
        assert command[command.index("--width") + 1] == width

    missing = width.replace("128:192,", "")
    configure(f"-DCUTEAFD_V41_SPARK_TP6_SLICE_WIDTH_OVERRIDE={missing}",
              f"-DCUTEAFD_V41_SPARK_TP8_SLICE_WIDTH_OVERRIDE={missing}")
    for world in (6, 8):
        role = f"spark_tp{world}"
        assert (build / f"v41_{role}_width.stamp").read_text() == f"role={role}\nwidth={missing}\natomic_min_capacity=none\n"
        command = export_command(world)
        assert command[command.index("--rows") + 1] == rows
        assert command[command.index("--width") + 1] == missing
        # The parser must fail before export() is called (no valid kernel launch).
        start = next(i for i, v in enumerate(command) if v.endswith("export_b12x_slices_aot.py"))
        result = subprocess.run([sys.executable, *command[start:]], capture_output=True, text=True, timeout=120)
        assert result.returncode == 2 and "width map must cover every capacity exactly once" in result.stderr
