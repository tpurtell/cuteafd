"""Lockstep checks ensuring every FITQ 2.0 family with INT8 decode programs ships by default (#1221)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
CMAKE_LISTS = ROOT / "native/CMakeLists.txt"
DSV4_CMAKE = ROOT / "native/cmake/shared/dsv4_programs.cmake"
EXL3_CMAKE = ROOT / "native/cmake/shared/exl3.cmake"
WIP_SH = ROOT / "wip.sh"
BUILD_WIP = ROOT / "scripts/build/build-wip-artifacts.sh"
RELEASE_SCOPE = ROOT / "scripts/build/release-scope.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_dense_exporter(monkeypatch):
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.ModuleType("_pinned_sparkinfer"))
    return _load_module("fitq_a8_defaults_dense_trellis",
                        ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")


def _cmake_fitq_a8_decode_tokens() -> tuple[list[str], list[str]]:
    text = CMAKE_LISTS.read_text(encoding="utf-8")
    default_match = re.search(r'^set\(CUTEAFD_FITQ_A8_DECODE\s+"([^"]*)"\s+CACHE STRING', text, re.M)
    assert default_match is not None, "missing CUTEAFD_FITQ_A8_DECODE cache default in native/CMakeLists.txt"
    allowed_match = re.search(r'^set\(fitq_a8_decode_families\s+([^)]+)\)', text, re.M)
    assert allowed_match is not None, "missing fitq_a8_decode_families in native/CMakeLists.txt"
    default_tokens = [tok for tok in default_match.group(1).split(";") if tok]
    allowed_tokens = allowed_match.group(1).split()
    return default_tokens, allowed_tokens


def test_every_fitq_a8_decode_family_is_in_exporter_and_cmake_defaults(monkeypatch):
    """Fail if any FITQ 2.0 family with dense or paired routed INT8 decode programs is omitted from defaults."""
    dense = _load_dense_exporter(monkeypatch)
    fitq_aot = _load_module("fitq_a8_defaults_registry", ROOT / "python/tools/lib/_fitq_aot.py")

    # 1. Dense exporter: every family in FITQ_A8_DECODE_FAMILIES (and every stacked/live/FITQ dense family
    #    with dense INT8 decode programs) must ship in FITQ_A8_DECODE_DEFAULT_FAMILIES.
    assert set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES) == set(dense.FITQ_A8_DECODE_FAMILIES)
    assert dense.FITQ_A8_DECODE_DEFAULT_FAMILIES == dense.FITQ_A8_DECODE_FAMILIES
    assert set(dense.A8_DECODE_STACKS) <= set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES)
    assert set(dense.FITQ_A8_DECODE_LIVE_CONSUMERS) <= set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES)
    assert set(dense.FITQ_DENSE_FAMILIES) <= set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES)
    # glmf and nemochonk do not consume dense INT8 *_live twins on dev (#1148/#40391/#40394).
    assert dense.FITQ_A8_DECODE_LIVE_CONSUMERS == ("glimmer",)

    # 2. native/CMakeLists.txt: default CUTEAFD_FITQ_A8_DECODE must include every dense family and
    #    every paired routed FITQ INT8 decode geometry, with no supported family left opt-in.
    cmake_default, cmake_allowed = _cmake_fitq_a8_decode_tokens()
    assert set(cmake_default) == set(cmake_allowed), (
        f"families with FITQ INT8 decode support missing from CUTEAFD_FITQ_A8_DECODE default: "
        f"{sorted(set(cmake_allowed) - set(cmake_default))}"
    )
    assert set(dense.FITQ_A8_DECODE_FAMILIES) <= set(cmake_default), (
        f"dense FITQ INT8 decode families missing from CUTEAFD_FITQ_A8_DECODE default: "
        f"{sorted(set(dense.FITQ_A8_DECODE_FAMILIES) - set(cmake_default))}"
    )
    assert set(fitq_aot.FITQ_A8_DECODE_GEOMETRIES) <= set(cmake_default), (
        f"routed paired FITQ INT8 decode geometries missing from CUTEAFD_FITQ_A8_DECODE default: "
        f"{sorted(set(fitq_aot.FITQ_A8_DECODE_GEOMETRIES) - set(cmake_default))}"
    )

    # 3. The release check runs without a checkout, so it repeats the exporter's lists.
    release = _load_module("fitq_a8_defaults_release_lists", RELEASE_SCOPE)
    assert release.FITQ_ROUTED_A8_DECODE_GEOMETRIES == fitq_aot.FITQ_A8_DECODE_GEOMETRIES
    assert release.FITQ_SLOT_ROUTED_A8_DECODE_GEOMETRIES == fitq_aot.FITQ_SLOT_A8_DECODE_GEOMETRIES
    assert release.FITQ_ROUTED_A8_DECODE_CAPACITIES == fitq_aot.FITQ_A8_DECODE_CAPACITIES


def test_wip_scripts_align_with_cmake_fitq_a8_decode_default():
    """wip.sh and build-wip-artifacts.sh must mirror native/CMakeLists.txt CUTEAFD_FITQ_A8_DECODE default."""
    cmake_default, _ = _cmake_fitq_a8_decode_tokens()
    expected_str = ";".join(cmake_default)

    wip_text = WIP_SH.read_text(encoding="utf-8")
    build_text = BUILD_WIP.read_text(encoding="utf-8")

    # wip.sh build-key default and container env default.
    wip_env = re.search(r'-e "CUTEAFD_WIP_FITQ_A8_DECODE=\$\{CUTEAFD_WIP_FITQ_A8_DECODE-([^}]+)\}"', wip_text)
    assert wip_env is not None and wip_env.group(1) == expected_str, f"wip.sh env default mismatch: {wip_env}"
    wip_key = re.search(r'default_fitq_a8_decode="([^"]+)"', wip_text)
    assert wip_key is not None and wip_key.group(1) == expected_str, f"wip.sh key default mismatch: {wip_key}"

    # build-wip-artifacts.sh variable default and wip_native_key default.
    build_var = re.search(r'^fitq_a8_decode="\$\{CUTEAFD_WIP_FITQ_A8_DECODE-([^}]+)\}"', build_text, re.M)
    assert build_var is not None and build_var.group(1) == expected_str, f"build-wip-artifacts.sh var mismatch: {build_var}"
    build_key = re.search(r'local default_fitq_a8_decode="([^"]+)"', build_text)
    assert build_key is not None and build_key.group(1) == expected_str, f"build-wip-artifacts.sh key mismatch: {build_key}"

    # Verify bash syntax of edited shell scripts and wip_native_key normalization/differentiation.
    subprocess.run(["bash", "-n", str(WIP_SH), str(BUILD_WIP), str(ROOT / "scripts/lib/release-common.sh")], check=True)
    m = re.search(r"(_wip_sorted_tokens\(\) \{.*?\n\})\nif \[\[ \"\$phase\" == export \]\]; then", build_text, re.S)
    assert m is not None
    # Exercise effective_fitq_a8_decode normalization in wip_native_key directly.
    probe = f"""
set -euo pipefail
_wip_sorted_tokens() {{
  local raw="${{1//,/ }}"
  raw="${{raw//;/ }}"
  printf '%s\\n' $raw | awk 'NF' | LC_ALL=C sort -u | paste -sd' ' -
}}
eval_line() {{
  local role="$1"
  local fitq_a8_decode="$2"
  local default_fitq_a8_decode="{expected_str}"
  local effective_fitq_a8_decode="${{fitq_a8_decode-$default_fitq_a8_decode}}"
  effective_fitq_a8_decode="${{effective_fitq_a8_decode//,/;}}"
  [[ "$(_wip_sorted_tokens "$effective_fitq_a8_decode")" == "$(_wip_sorted_tokens "$default_fitq_a8_decode")" || "$role" != coordinator ]] || printf 'fitq-a8-decode %s\\n' "$(_wip_sorted_tokens "$effective_fitq_a8_decode")"
}}
printf 'default=[%s]\\n' "$(eval_line coordinator "{expected_str}")"
printf 'reordered=[%s]\\n' "$(eval_line coordinator "glimmer,hy4f,glmf;qwen4moe;nemochonk_flash,nemochonk_nano;nemochonk")"
printf 'qwen_only=[%s]\\n' "$(eval_line coordinator "qwen4moe")"
printf 'empty=[%s]\\n' "$(eval_line coordinator "")"
printf 'expert=[%s]\\n' "$(eval_line expert "")"
"""
    res = subprocess.run(["bash", "-c", probe], capture_output=True, text=True, check=True)
    lines = dict(line.split("=", 1) for line in res.stdout.strip().splitlines())
    assert lines["default"] == "[]"
    assert lines["reordered"] == "[]"
    assert lines["qwen_only"] == "[fitq-a8-decode qwen4moe]"
    assert lines["empty"] == "[fitq-a8-decode ]"
    assert lines["expert"] == "[]"


@pytest.mark.skipif(not (shutil.which("cmake") and shutil.which("ninja")), reason="requires CMake and Ninja")
def test_cmake_default_enables_dense_and_paired_routed_a8_decode_and_respects_narrowing(tmp_path: Path):
    """Real CMake configure with native/CMakeLists.txt default block enables every dense family
    and paired routed FITQ packages, while explicit narrowing never leaks other families."""
    lists_text = CMAKE_LISTS.read_text(encoding="utf-8")
    block, = re.findall(r'^set\(CUTEAFD_FITQ_A8_DECODE .*?^endforeach\(\)\n', lists_text, flags=re.S | re.M)

    # 1. Dense coordinator union with default CUTEAFD_FITQ_A8_DECODE activates every dense family.
    dense_src = tmp_path / "dense_default"
    dense_src.mkdir()
    (dense_src / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(fitq_a8_dense_default NONE)
{block}
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / 'native'}")
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES "120")
set(CUTEAFD_ENABLE_QWEN4_MOE_AOT ON)
set(CUTEAFD_ENABLE_GLMF_AOT ON)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON)
set(CUTEAFD_ENABLE_HY4F_AOT ON)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_LIVE_ROW_FAMILIES "glmf;qwen4moe;glimmer")
set(Python3_EXECUTABLE python3)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{DSV4_CMAKE}")
""")
    build_default = dense_src / "build_default"
    subprocess.run(["cmake", "-S", str(dense_src), "-B", str(build_default), "-G", "Ninja"], check=True, timeout=60)
    argv_default = (build_default / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert "--fitq-a8-decode" in argv_default
    fams_default = argv_default[argv_default.index("--fitq-a8-decode-families") + 1].split(",")
    assert set(fams_default) == {"qwen4moe", "glimmer", "glmf", "nemochonk", "hy4f"}

    # Narrowing to qwen4moe alone must pass --fitq-a8-decode-families qwen4moe explicitly (no leak to glmf/glimmer/nemochonk).
    build_narrow = dense_src / "build_narrow"
    subprocess.run([
        "cmake", "-S", str(dense_src), "-B", str(build_narrow), "-G", "Ninja",
        "-DCUTEAFD_FITQ_A8_DECODE=qwen4moe",
    ], check=True, timeout=60)
    argv_narrow = (build_narrow / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert "--fitq-a8-decode" in argv_narrow
    assert argv_narrow[argv_narrow.index("--fitq-a8-decode-families") + 1] == "qwen4moe"

    # 2. Routed EXL3 coordinator build with default CUTEAFD_FITQ_A8_DECODE activates --fitq-a8-decode
    #    on paired glmf, qwen4moe, nemochonk_nano, and nemochonk_flash packages (excluding fq5 pairs).
    exl3_src = tmp_path / "exl3_default"
    exl3_src.mkdir()
    (exl3_src / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(fitq_a8_exl3_default NONE)
{block}
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_EXPERT_FAMILIES "qwen4moe:exl3-k4q4k6-fitq;glmf:exl3-k4q4k6-fitq;glmf:exl3-k4q3k5-fitq;nemochonk_nano:exl3-kq3k2p5q2k3p5-fitq;nemochonk_flash:exl3-kq3k2p5q2k3p5-fitq")
set(CUDAToolkit_INCLUDE_DIRS "{ROOT / 'native'}")
set(Python3_EXECUTABLE python3)
add_library(CUDA::cudart SHARED IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION /unused/libcudart.so)
add_library(CUDA::cuda_driver SHARED IMPORTED)
set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION /unused/libcuda.so)
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / 'native'}")
include("{EXL3_CMAKE}")
""")
    exl3_build = exl3_src / "build"
    subprocess.run(["cmake", "-S", str(exl3_src), "-B", str(exl3_build), "-G", "Ninja"], check=True, timeout=60)
    stamps = {p.name: p.read_text() for p in exl3_build.glob("exl3_*_config.stamp")}
    assert {name for name, text in stamps.items() if "|fitq-a8-decode" in text} == {
        "exl3_qwen4moe_k4q4k6_fitq_config.stamp",
        "exl3_glmf_k4q4k6_fitq_config.stamp",
        "exl3_nemochonk_nano_kq3k2p5q2k3p5_fitq_config.stamp",
        "exl3_nemochonk_flash_kq3k2p5q2k3p5_fitq_config.stamp",
    }


def test_release_scope_check_inventory_verifies_published_fitq_a8_decode_programs(tmp_path: Path):
    """Published coordinator inventory check must fail closed when default FITQ 2.0 INT8 decode programs are missing."""
    release = _load_module("fitq_a8_defaults_release_scope", RELEASE_SCOPE)

    # 1. Dense PROGRAMS.json check for glmf, nemochonk, glimmer, hy4f.
    for family, prefix, has_stacks in (
        ("glm5_flash", "glmf", True),
        ("nemochonk", "nemochonk", True),
        ("muse_glimmer", "glimmer", False),
        ("hy4_flash", "hy4f", True),
    ):
        root = tmp_path / family
        (root / "share").mkdir(parents=True)
        entry = dict(
            name=f"{family}-check", family=family, programs=["dense_trellis_k6"],
            experts=[], spark_experts=[], spark_layouts={}, spark_count=0, spark_tp=1,
            dual=False, audio=False, context_split=False,
        )
        # Missing INT8 decode programs fails closed.
        bad_manifest = {
            "programs": [{"family": "dense_trellis_k6", "name": f"dense_trellis_k6_trellis_{prefix}_x_fitq_q4k6"}],
            "families": {"dense_trellis_k6": {
                "fitq_abi": 1,
                "row_policies": [{"shape": f"{prefix}_x", "codebook": "fitq_q4k6"}],
                "a8_decode_stacks": [],
            }},
        }
        (root / "share/PROGRAMS.json").write_text(json.dumps(bad_manifest))
        with pytest.raises(ValueError, match=f"missing {prefix} FITQ dense"):
            release.check_inventory(root, "coordinator", [entry], symbols=set())

        # Present INT8 decode programs (and stacks where applicable) pass.
        in_name = f"trellis_input_k4096_fitq_q4k6_a8_decode"
        core_name = f"trellis_{prefix}_x_fitq_q4k6_a8_decode"
        stack_core = f"trellis_{prefix}_stack_fitq_q4k6_a8_decode"
        stack_out = f"trellis_output_{prefix}_stack"
        good_progs = [
            {"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{in_name}"},
            {"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{core_name}"},
        ]
        stacks = []
        if has_stacks:
            good_progs.extend([
                {"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{stack_core}"},
                {"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{stack_out}"},
            ])
            stacks.append({"input_program": in_name, "core_program": stack_core, "output_program": stack_out,
                           "input_features": 4096, "output_widths": [512, 512], "codebook": "fitq_q4k6"})
        good_manifest = {
            "programs": good_progs,
            "families": {"dense_trellis_k6": {
                "fitq_abi": 1,
                "row_policies": [{
                    "shape": f"{prefix}_x", "codebook": "fitq_q4k6", "input_features": 4096, "output_features": 512,
                    "a8_decode_input": in_name, "a8_decode_program": core_name,
                }],
                "a8_decode_stacks": stacks,
            }},
        }
        if family == "hy4_flash":  # Its kv_b matrices are decoded while loading and have no INT8 programs.
            good_manifest["families"]["dense_trellis_k6"]["row_policies"].append(
                {"shape": "hy4f_kv_b_dsa", "codebook": "fitq_q4k6"})
        (root / "share/PROGRAMS.json").write_text(json.dumps(good_manifest))
        release.check_inventory(root, "coordinator", [entry], symbols=set())

        # A complete stack is not enough: each of its matrices needs a row policy of its size and code with INT8 programs.
        # The policy may carry the name of another family that has the same shape.
        policies = good_manifest["families"]["dense_trellis_k6"]["row_policies"]
        for edit, passes in (({"shape": "other_x"}, has_stacks), ({"shape": "other_x", "output_features": 1024}, False),
                             ({"shape": "other_x", "codebook": "fitq_t4"}, False), ({"shape": "other_x", "a8_decode_program": None}, False),
                             (None, False)):
            good_manifest["families"]["dense_trellis_k6"]["row_policies"] = ([{**policies[0], **edit}] if edit else []) + policies[1:]
            (root / "share/PROGRAMS.json").write_text(json.dumps(good_manifest))
            if passes:
                release.check_inventory(root, "coordinator", [entry], symbols=set())
                continue
            with pytest.raises(ValueError, match=f"missing {prefix} FITQ dense row_policies"):
                release.check_inventory(root, "coordinator", [entry], symbols=set())

    # 2. Routed coordinator FITQ EXL3 package check: paired glmf, nemochonk_nano and nemochonk_flash, and glmf's slots.
    fitq_aot = _load_module("fitq_a8_defaults_slot_menus", ROOT / "python/tools/lib/_fitq_aot.py")
    menus = fitq_aot.fitq_slot_classes("glmf")
    glmf_slots = [("glmf", list(menu)) for name, menu in menus.items() if fitq_aot.fitq_slot_a8_decode("glmf", name)]
    assert len(glmf_slots) == 3
    for geometry, bits in (("glmf", [4, 1046]), ("nemochonk_nano", [10325, 10235]), ("nemochonk_flash", [10325, 10235]),
                           *glmf_slots):
        missing_meta = {
            "geometry": geometry, "codebook": "fitq", "fitq_abi": 1,
            "files": {"rtx-tp1/m1/libcuteafd_exl3.so": {}},
            "variants": [{"directory": "rtx-tp1/m1", "bits": bits, "activations": "a16", "fitq_abi": 1}],
        }
        with pytest.raises(ValueError, match="missing INT8 decode variants"):
            release.check_default_fitq_routed_a8_decode(f"exl3-{geometry}-fitq", missing_meta, ["rtx-tp1"])

        complete_meta = {
            "geometry": geometry, "codebook": "fitq", "fitq_abi": 1,
            "files": {f"rtx-tp1/m{c}-a8-decode/libcuteafd_exl3.so": {} for c in (1, 16, 64)},
            "variants": [
                {"directory": f"rtx-tp1/m{c}-a8-decode", "bits": bits, "schedule": "a8-decode",
                 "activations": "a8", "fitq_abi": 1}
                for c in (1, 16, 64)
            ],
        }
        release.check_default_fitq_routed_a8_decode(f"exl3-{geometry}-fitq", complete_meta, ["rtx-tp1"])

    # fq5 pairs, slot class X and NemoChonk's slot packages do not require routed INT8 decode variants.
    slot_x_meta = {
        "geometry": "glmf", "codebook": "fitq", "fitq_abi": 1, "files": {},
        "variants": [{"directory": "rtx-tp1/m1", "bits": list(menus["X"]), "activations": "a16", "fitq_abi": 1}],
    }
    release.check_default_fitq_routed_a8_decode("exl3-glmf-slotX-fitq", slot_x_meta, ["rtx-tp1"])
    fq5_meta = {
        "geometry": "glmf", "codebook": "fitq", "fitq_abi": 1, "files": {},
        "variants": [{"directory": "rtx-tp1/m1", "bits": [4, 1035], "activations": "a16", "fitq_abi": 1}],
    }
    release.check_default_fitq_routed_a8_decode("exl3-glmf-k4q3k5-fitq", fq5_meta, ["rtx-tp1"])
    slot_meta = {
        "geometry": "nemochonk_nano", "codebook": "fitq", "fitq_abi": 1, "files": {},
        "variants": [{"directory": "rtx-tp1/m1", "bits": [20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325],
                      "activations": "a16", "fitq_abi": 1}],
    }
    release.check_default_fitq_routed_a8_decode("exl3-nemochonk_nano-slotL-fitq", slot_meta, ["rtx-tp1"])
