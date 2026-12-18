"""One arithmetic for every decode capacity of an expert package (#951).

A row may run in any decode capacity (1, 16, 80, 128), because the launch takes
the first one the wave fits in. These tests need no card: they read what the
kernel classes of the pinned SparkInfer state about themselves, for every layout
the release builds, and check that a package which breaks the rule is refused.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = load("decode_recipe_package", "python/tools/aot/package_fp8_moe_aot.py")

# Runs in its own process: describe_target replaces torch's device for one compute target.
# Builds each route the exporter would compile and stops before the compiler.
STATE = """
import argparse, json, sys
sys.path[:0] = [sys.argv[1] + "/python/tools/aot", sys.argv[1] + "/python/tools/lib"]
role, jobs = sys.argv[2], json.loads(sys.argv[3])
import _pinned_sparkinfer
from b12x._lib.aot_target import describe_target
import package_fp8_moe_aot as package
describe_target(package.ROLE_COMPUTE[role])
from b12x.integration.cuteafd import fp8_moe
fp8_moe.compile_program = lambda launch, *, geometry, **_: geometry
found = {}
for command in jobs:
    args = package.command_line().parse_args(["build", "--role", role, *command, "--build-dir", "x", "--output", "x",
                                              "--cuda-include", "x", "--cuda-libdir", "x", "--runtime", "x"])
    base = fp8_moe.GEOMETRIES[args.geometry]
    kind = package.input_kind(role, base.weights, args.input)
    capacities = [int(c) for c in args.capacities.split(",") if int(c) <= package.DECODE_ROWS]
    for layout in package.package_layouts(base, args):
        _, g = package.layout_geometry(base, layout)
        programs = []
        for capacity in capacities:
            for form in ("auto", *fp8_moe.prefill_forms(g, capacity, kind == "wire")):
                stated = fp8_moe.compile_fp8_moe_aot(g, route="auto", max_rows=capacity, wire=kind == "wire", prefill=form,
                    **({"input_kind": "nvfp4"} if kind == "nvfp4" else {}))["decode_recipes"]
                programs.append(dict(stem=f"{layout}_m{capacity}_{form}", capacity=capacity,
                    decode_recipe=package.decode_recipe(stated, {kernel["kernel"] for kernel in stated})))
        found[f"{args.geometry}/{kind}/{layout}"] = package.decode_recipes(programs)
print(json.dumps(found))
"""


@pytest.fixture(scope="module", params=["spark", "coordinator"])
def release(request):
    pytest.importorskip("cutlass")
    jobs = load("decode_recipe_jobs", "scripts/build/compare-sm-exports.py").jobs("all")
    commands = []
    for _, exporter, args in jobs:
        if exporter != "package_fp8_moe_aot.py" or "--row-addresses" in args:
            continue
        role = args[args.index("--role") + 1] if "--role" in args else "coordinator"
        if role == request.param:
            commands.append([a for a in args if a not in ("--role", role)])
    # MiniMax Sparks also take the exact NVFP4 rows (fp8_moe.cmake).
    commands += [[*c[:c.index("--input")], "--input", "nvfp4"] for c in commands if "minimax_nvfp4a4" in c and "--input" in c]
    result = subprocess.run([sys.executable, "-c", STATE, str(ROOT), request.param, json.dumps(commands)], text=True,
                            capture_output=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES=""))
    assert result.returncode == 0, result.stderr[-3000:]
    return json.loads(result.stdout.splitlines()[-1])


def test_every_release_layout_computes_a_row_one_way_in_all_decode_capacities(release):
    assert len(release) >= 35
    for name, recipes in release.items():
        assert [entry["capacity"] for entry in recipes] == [1, 16, 80, 128], name
        package.check_decode_recipes(name, [1, 16, 80, 128, 256, 4096], recipes)
        recipe = recipes[0]["recipe"]
        assert {"placement", "gate_up", "activation", "down", "combine"} <= set(recipe), name
        # The sums say how often FP32 partials are folded, and over which K.
        assert all(recipe[stage]["k"] > 0 and recipe[stage]["accumulators"] > 0 for stage in ("gate_up", "down")), name


def test_any_single_changed_statement_in_one_capacity_is_refused(release):
    recipes = release[next(name for name in release if name.startswith("glm/"))]
    capacities = [1, 16, 80, 128, 4096]
    for index in range(1, 4):
        for stage, statement in recipes[0]["recipe"].items():
            for key in statement:
                wrong = copy.deepcopy(recipes)
                wrong[index]["recipe"][stage][key] = "other"
                with pytest.raises(ValueError, match=rf"m{recipes[index]['capacity']} computes \['{stage}'\]"):
                    package.check_decode_recipes("wrong", capacities, wrong)


RECIPE = {"gate_up": {"k": 4096, "accumulators": 4}, "down": {"k": 2048, "accumulators": 4}, "combine": {"slots": 8}}


def manifest_package(tmp_path, recipes):
    root = tmp_path / "pkg"
    (root / "tp2").mkdir(parents=True)
    library = root / "tp2" / package.LIBRARY
    library.write_bytes(b"library")
    info = {"tp": 2, "hidden": 4096, "slice": 1024, "experts": 288, "top_k": 8, "intermediate": 2048, "swiglu_limit": 0.0,
            "input": "wire", "weights": "fp8", "activation": "silu_bf16_product", "projection": "bf16",
            "abi_version": package.ABI_VERSION, "swiglu_alpha": 1.0, "swiglu_beta": 0.0,
            "capacities": [{"capacity": c, "scratch_bytes": 1} for c in (1, 16, 80, 128, 4096)], "reply_producers": [],
            "segments": [], **({"decode_recipe": recipes} if recipes is not None else {})}
    (root / "manifest.json").write_text(json.dumps({"schema": package.SCHEMA, "role": "spark", "layouts": {"tp2": info},
        "files": {f"tp2/{package.LIBRARY}": {"bytes": 7, "sha256": package.digest(library)}}}))
    return root


def test_verify_refuses_a_manifest_with_another_or_no_decode_recipe(tmp_path):
    good = [{"capacity": c, "recipe": copy.deepcopy(RECIPE)} for c in (1, 16, 80, 128)]
    package.verify(manifest_package(tmp_path / "good", good))
    wrong = copy.deepcopy(good)
    wrong[2]["recipe"]["down"]["accumulators"] = 8
    with pytest.raises(ValueError, match=r"tp2: m80 computes \['down'\] differently from m1"):
        package.verify(manifest_package(tmp_path / "wrong", wrong))
    with pytest.raises(ValueError, match=r"decode capacities \[128\] have no decode recipe"):
        package.verify(manifest_package(tmp_path / "short", good[:3]))
    with pytest.raises(ValueError, match=r"decode capacities \[1, 16, 80, 128\] have no decode recipe; export the package again"):
        package.verify(manifest_package(tmp_path / "old", None))


def recipes_of(*capacities, **changed):
    return [{"capacity": c, "recipe": {**RECIPE, **({"down": {"k": 1}} if changed.get("odd") == c else {})}} for c in capacities]


@pytest.mark.parametrize("capacities,stated", [  # the engine's test has the same table (fp8_moe.rs)
    ([1, 16, 80, 128, 256, 4096], [1, 16, 80, 128]), ([256, 4096], []), ([2752], []), ([4096], []), ([64], [64]), ([1, 128], [1, 128])])
def test_capacities_no_decode_wave_can_tell_apart_are_accepted(capacities, stated):
    package.check_decode_recipes("layout", capacities, recipes_of(*stated))


@pytest.mark.parametrize("capacities,stated,error", [
    ([1, 16, 256], [1, 16], r"waves of 17 to 128 rows would run in m256, which has no decode recipe; export m128"),
    ([1, 256], [1], r"waves of 2 to 128 rows would run in m256"),
    ([16, 4096], [16], r"waves of 17 to 128 rows would run in m4096"),
    ([16, 64], [16, 64], "no m1 to compare with"), ([64], [], r"\[64\] have no decode recipe"),
    ([1, 16, 128], [1, 128], r"\[16\] have no decode recipe"), ([], [], "no capacity")])
def test_every_capacity_a_decode_wave_can_run_in_is_compared(capacities, stated, error):
    with pytest.raises(ValueError, match=error):
        package.check_decode_recipes("layout", capacities, recipes_of(*stated))
    if 256 in capacities:  # stating a recipe is not enough, it must be m1's
        package.check_decode_recipes("layout", capacities, recipes_of(*capacities))
        with pytest.raises(ValueError, match=r"m256 computes \['down'\] differently from m1"):
            package.check_decode_recipes("layout", capacities, recipes_of(*capacities, odd=256))


def test_a_malformed_manifest_entry_is_named():
    good = recipes_of(1, 16)
    for bad in ("text", {"capacity": 16}, {"recipe": RECIPE}, {"capacity": "16", "recipe": RECIPE},
                {"capacity": True, "recipe": RECIPE},
                {"capacity": 16, "recipe": []}, {"capacity": 16, "recipe": {}}, good[0]):
        with pytest.raises(ValueError, match="layout: malformed decode recipe entry"):
            package.check_decode_recipes("layout", [1, 16], [good[0], bad])
    with pytest.raises(ValueError, match="malformed"):
        package.check_decode_recipes("layout", [1, 16], {"capacity": 1})


def test_a_failed_export_names_the_program(tmp_path):
    from types import SimpleNamespace
    with pytest.raises(ValueError, match="fp8moe_x_m64: this SparkInfer source states no decode recipes"):
        package.program_decode_recipe("fp8moe_x_m64", SimpleNamespace(geometry={}), tmp_path / "p.o")
    (tmp_path / "p.o").write_bytes(b"\0.nv.info.kernel_cutlass_kernel_b12xaSilent_object_at__tensor\0")
    stated = {"decode_recipes": [{"kernel": "b12xaSilent", "recipe": None}]}
    with pytest.raises(ValueError, match="fp8moe_x_m64: no decode recipe from .*b12xaSilent"):
        package.program_decode_recipe("fp8moe_x_m64", SimpleNamespace(geometry=stated), tmp_path / "p.o")


def test_the_recipe_comes_from_the_kernels_in_the_object(tmp_path):
    stated = [{"kernel": "b12xaWide", "recipe": {"down": {"k_step": 64}}},
              {"kernel": "b12xaNarrow", "recipe": {"down": {"k_step": 64}}},
              {"kernel": "b12xaNeverLaunched", "recipe": {"down": {"k_step": 32}}},
              {"kernel": "b12xaSilent", "recipe": None}]
    assert package.decode_recipe(stated, {"b12xaWide", "b12xaNarrow"}) == {"down": {"k_step": 64}}
    with pytest.raises(ValueError, match="no decode recipe from .*b12xaSilent"):
        package.decode_recipe(stated, {"b12xaWide", "b12xaSilent"})
    with pytest.raises(ValueError, match="no decode recipe from .*b12xaUnknown"):
        package.decode_recipe(stated, {"b12xaUnknown"})
    with pytest.raises(ValueError, match="another kernel of the same program"):
        package.decode_recipe(stated, {"b12xaWide", "b12xaNeverLaunched"})
    stated.append({"kernel": "b12xaGate", "recipe": {"gate_up": {"k_step": 64}}})
    with pytest.raises(ValueError, match="no launched kernel computes .*gate_up"):
        package.decode_recipe(stated, {"b12xaWide"})

    symbol = b"\0.nv.info.kernel_cutlass_%s_b12xintegrationcuteafd_moe%s_object_at__tensor\0"
    (tmp_path / "p.o").write_bytes(symbol % (b"kernel", b"Down") + symbol % (b"fused_dyn", b"GateUp"))
    assert package.object_kernels(tmp_path / "p.o") == {"b12xintegrationcuteafd_moeDown", "b12xintegrationcuteafd_moeGateUp"}
    (tmp_path / "p.o").write_bytes(symbol % (b"kernel", b"Down") + b"\0.nv.info.kernel_cutlass_other\0")
    with pytest.raises(ValueError, match="no known SparkInfer kernel class: .*kernel_cutlass_other.*on purpose"):
        package.object_kernels(tmp_path / "p.o")
    (tmp_path / "p.o").write_bytes(b"no device code")
    with pytest.raises(ValueError, match="no SparkInfer kernel found"):
        package.object_kernels(tmp_path / "p.o")


def program(capacity, recipe, **changes):
    return dict(stem=f"m{capacity}", capacity=capacity, form="auto", decode_recipe=recipe, **changes)


def test_forms_and_the_core_only_variant_state_the_capacitys_recipe():
    core = {stage: RECIPE[stage] for stage in ("gate_up", "down")}
    programs = [program(1, RECIPE), program(1, core, core_only=True), program(4096, None), program(8192, None, segmented=True)]
    assert package.decode_recipes(programs) == [{"capacity": 1, "recipe": RECIPE}]
    for bad in (program(1, {**core, "down": {"k": 1}}, core_only=True), program(1, {"down": RECIPE["down"]}, core_only=True),
                program(1, RECIPE, core_only=True), program(1, {**RECIPE, "down": {"k": 1}}), program(16, None), program(16, core)):
        with pytest.raises(ValueError, match="decode recipe"):
            package.decode_recipes([*programs, bad])
