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
from unittest.mock import MagicMock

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
    """Fail if any FITQ 2.0 family with dense or routed INT8 decode programs is omitted from defaults."""
    dense = _load_dense_exporter(monkeypatch)
    fitq_aot = _load_module("fitq_a8_defaults_registry", ROOT / "python/tools/lib/_fitq_aot.py")

    assert dense.FITQ_A8_DECODE_FAMILIES == dense.FITQ_A8_DECODE_DEFAULT_FAMILIES
    assert set(dense.A8_DECODE_STACKS) <= set(dense.FITQ_A8_DECODE_FAMILIES)
    assert set(dense.FITQ_A8_DECODE_LIVE_CONSUMERS) <= set(dense.FITQ_A8_DECODE_FAMILIES)
    assert set(dense.FITQ_DENSE_FAMILIES) <= set(dense.FITQ_A8_DECODE_FAMILIES)
    # glmf and nemochonk do not consume dense INT8 *_live twins on dev (#1148/#40391/#40394).
    assert dense.FITQ_A8_DECODE_LIVE_CONSUMERS == ("glimmer", "glm54", "ling33")

    # 2. native/CMakeLists.txt: default CUTEAFD_FITQ_A8_DECODE must include every dense family and
    #    every routed FITQ INT8 decode geometry that the option gates, with no supported family left opt-in.
    cmake_default, cmake_allowed = _cmake_fitq_a8_decode_tokens()
    assert set(cmake_default) == set(cmake_allowed), (
        f"families with FITQ INT8 decode support missing from CUTEAFD_FITQ_A8_DECODE default: "
        f"{sorted(set(cmake_allowed) - set(cmake_default))}"
    )
    assert set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES) <= set(cmake_default), (
        f"dense FITQ INT8 decode families missing from CUTEAFD_FITQ_A8_DECODE default: "
        f"{sorted(set(dense.FITQ_A8_DECODE_DEFAULT_FAMILIES) - set(cmake_default))}"
    )
    # GLM-5.4, V4.1 and Ling-3.3 slot packages always hold INT8 decode (native/cmake/shared/exl3.cmake).
    gated = set(fitq_aot.FITQ_SLOT_A8_DECODE_GEOMETRIES["spark"]) - {"glm", "v41", *fitq_aot.LING33_EXPERTS}
    assert gated <= set(cmake_default), (
        f"routed FITQ INT8 decode geometries missing from CUTEAFD_FITQ_A8_DECODE default: "
        f"{sorted(gated - set(cmake_default))}"
    )

    # 3. The release check runs without a checkout, so it repeats the exporter's lists.
    release = _load_module("fitq_a8_defaults_release_lists", RELEASE_SCOPE)
    assert release.FITQ_ROUTED_A8_DECODE_CAPACITIES == fitq_aot.FITQ_A8_DECODE_CAPACITIES


def test_ling33_cmake_defaults_and_explicit_overrides(tmp_path):
    lists = CMAKE_LISTS.read_text()
    fitq, = re.findall(r'^set\(CUTEAFD_FITQ_A8_DECODE .*?^endforeach\(\)\n', lists, re.S | re.M)
    live, = re.findall(r'^set\(CUTEAFD_LIVE_ROW_FAMILIES .*?^  ".*?"\)\n', lists, re.S | re.M)
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(ling33_overrides NONE)
{fitq}
{live}
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{DSV4_CMAKE}")
""")

    def configure(name, *options, conflict=False):
        build = tmp_path / name
        result = subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build), *options],
                                capture_output=True, text=True, timeout=60)
        if conflict:
            assert result.returncode != 0
            assert "requires ling33 in CUTEAFD_LIVE_ROW_FAMILIES" in " ".join(result.stderr.split())
            return
        assert result.returncode == 0, result.stderr
        return (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")

    switch = "-DCUTEAFD_ENABLE_LING33_AOT=ON"
    other = "-DCUTEAFD_ENABLE_GLM54_AOT=ON"
    assert "ling33" not in ",".join(configure("disabled", other))
    default = configure("default", switch)
    for key in ("--live-rows", "--dense-trellis-families", "--fitq-a8-decode-families"):
        assert default[default.index(key) + 1] == "ling33"
    for value in ("", "off", "none", "FALSE", "0", "glm54"):
        configure("conflict_" + value, switch, other, "-DCUTEAFD_LIVE_ROW_FAMILIES=" + value, conflict=True)
    exact = configure("exact", switch, "-DCUTEAFD_FITQ_A8_DECODE=")
    assert "--fitq-a8-decode" not in exact and "--fitq-a8-decode-families" not in exact
    assert exact[exact.index("--live-rows") + 1] == "ling33"
    for selected in ("glm54", "ling33"):
        args = configure(selected, switch, other, "-DCUTEAFD_FITQ_A8_DECODE=" + selected,
                         "-DCUTEAFD_LIVE_ROW_FAMILIES=glm54,ling33")
        assert args[args.index("--fitq-a8-decode-families") + 1] == selected
        assert args[args.index("--live-rows") + 1] == "glm54,ling33"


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
printf 'reordered=[%s]\\n' "$(eval_line coordinator "v41_fitq,glimmer,glm54,ling33,hy4f,glmf;qwen4moe;nemochonk_flash,nemochonk_nano;nemochonk")"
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
def test_cmake_default_enables_dense_and_routed_a8_decode_and_respects_narrowing(tmp_path: Path):
    """Real CMake configure with native/CMakeLists.txt default block enables every dense family
    and routed FITQ slot packages, while explicit narrowing never leaks other families."""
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
set(CUTEAFD_ENABLE_GLM54_AOT ON)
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
    assert set(fams_default) == {"qwen4moe", "glimmer", "glmf", "nemochonk", "hy4f", "glm54"}

    # The slot package selects V4.1 FITQ independently of the other dense families.
    registry = _load_module("v41_a8_defaults", ROOT / "python/tools/lib/_fitq_aot.py")
    for cls in ("M", "X"):
        tag = registry.FITQ_SLOT_TAGS[registry.FITQ_SLOT_CLASSES[cls]]
        build = dense_src / f"v41_{cls}"
        subprocess.run(["cmake", "-S", str(dense_src), "-B", str(build), "-G", "Ninja",
                        f"-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k{tag}-fitq"], check=True, timeout=60)
        args = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
        assert set(args[args.index("--fitq-a8-decode-families") + 1].split(",")) == {*fams_default, "v41_fitq"}
        assert "--fitq-dense-codes" not in args

        # Narrowing to qwen4moe alone must pass --fitq-a8-decode-families qwen4moe explicitly (no leak to glmf/glimmer/nemochonk).
        build_narrow = dense_src / f"narrow_{cls}"
        subprocess.run([
            "cmake", "-S", str(dense_src), "-B", str(build_narrow), "-G", "Ninja",
            "-DCUTEAFD_FITQ_A8_DECODE=qwen4moe", f"-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k{tag}-fitq",
        ], check=True, timeout=60)
        argv_narrow = (build_narrow / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
        assert "v41_fitq" in argv_narrow[argv_narrow.index("--dense-trellis-families") + 1].split(",")
        assert "--fitq-a8-decode" in argv_narrow
        assert argv_narrow[argv_narrow.index("--fitq-a8-decode-families") + 1] == "qwen4moe"

    mul1 = dense_src / "v41_mul1"
    subprocess.run(["cmake", "-S", str(dense_src), "-B", str(mul1), "-G", "Ninja",
                    "-DCUTEAFD_EXPERT_FAMILIES=v41:exl3-k2p53-mul1"], check=True, timeout=60)
    assert "v41_fitq" not in (mul1 / "dsv4_programs.stamp").read_text()

    # 2. Routed EXL3 coordinator build with default CUTEAFD_FITQ_A8_DECODE activates --fitq-a8-decode
    #    on the glmf, qwen4moe and NemoChonk slot packages.
    fitq_aot = _load_module("fitq_a8_defaults_cmake_tags", ROOT / "python/tools/lib/_fitq_aot.py")
    tag = fitq_aot.FITQ_SLOT_TAGS[fitq_aot.FITQ_SLOT_CLASSES["X"]]
    exl3_src = tmp_path / "exl3_default"
    exl3_src.mkdir()
    (exl3_src / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(fitq_a8_exl3_default NONE)
{block}
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_EXPERT_FAMILIES "qwen4moe:exl3-k{tag}-fitq;glmf:exl3-k{tag}-fitq;nemochonk_nano:exl3-k{tag}-fitq;nemochonk_flash:exl3-k{tag}-fitq")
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
    assert len(stamps) == 4
    assert {name for name, text in stamps.items() if "|fitq-a8-decode" in text} == set(stamps)


@pytest.mark.parametrize("arch,counts", [(120, ""), (121, ""), (121, "4"), (121, "6"), (121, "9")])
def test_ling33_expert_cmake_and_release_union(tmp_path, arch, counts):
    registry = _load_module("ling33_fitq", ROOT / "python/tools/lib/_fitq_aot.py")
    release = _load_module("ling33_release", RELEASE_SCOPE)
    tag = registry.FITQ_SLOT_TAGS[registry.FITQ_SLOT_CLASSES["X"]]
    entries = [f"{g}:exl3-k{tag}-fitq" for g in registry.LING33_EXPERTS]
    contracts = release.fitq_slot_packages(ROOT, entries)
    assert set(contracts) == set(entries)
    for contract in contracts.values():
        assert release.fitq_worlds(None, contract["geometry"]) == list(range(1, 9))
        for programs in contract["programs"].values():
            assert {name for name in programs if name.endswith("-a8-decode")} == {
                "m1-a8-decode", "m16-a8-decode", "m64-a8-decode"}
            assert "m128" in programs and "m2752-a8" in programs
            assert not any(name.endswith("-c6") for name in programs)
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(ling33_expert_union NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_EXPERT_FAMILIES "{';'.join(entries)}")
set(CUTEAFD_GENERIC_SPARK_COUNTS "{counts}")
set(CUDAToolkit_INCLUDE_DIRS "{ROOT / 'native'}")
set(Python3_EXECUTABLE "{sys.executable}")
add_library(CUDA::cudart SHARED IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION /unused/libcudart.so)
add_library(CUDA::cuda_driver SHARED IMPORTED)
set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION /unused/libcuda.so)
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / 'native'}")
include("{EXL3_CMAKE}")
""")
    build = tmp_path / "build"
    result = subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build), "-G", "Ninja"],
                            text=True, capture_output=True, timeout=60)
    if counts == "9":
        assert result.returncode and "1..8 Sparks" in result.stderr
        return
    assert result.returncode == 0, result.stderr
    commands = (build / "build.ninja").read_text().splitlines()
    for geometry in registry.LING33_EXPERTS:
        command = next(c for c in commands if f"--geometry {geometry} " in c)
        assert "--fitq-a8-decode" in command and "--compact-companions" not in command
        if arch == 120:
            assert "--require-layout rtx-tp1,rtx-tp2" in command
        else:
            all_profiles = [f"tp{w}-width{registry.fitq_spark_split(w, 1280)[2]}" for w in range(1, 9)]
            profiles = [f"tp{counts}-width{registry.fitq_spark_split(int(counts), 1280)[2]}"] if counts else all_profiles
            assert re.findall(r"--profile (\S+)", command) == profiles
            check_world = int(counts) if counts else 6
            assert ",".join(f"tp{check_world}-rank{r}" for r in range(check_world)) in command


def test_release_scope_wants_the_routed_int8_decode_of_every_slot_class():
    """The coordinator package and the Spark package of every geometry with slot packages, NemoChonk's ungated experts
    and fq5 and fq5p5 included."""
    release = _load_module("fitq_a8_defaults_release_scope", RELEASE_SCOPE)
    fitq_aot = _load_module("fitq_a8_defaults_slot_menus", ROOT / "python/tools/lib/_fitq_aot.py")
    geometries = fitq_aot.FITQ_SLOT_A8_DECODE_GEOMETRIES
    assert set(geometries["coordinator"]) == set(geometries["spark"]) == set(fitq_aot.FITQ_SLOT_GEOMETRIES)
    slots = {f"{geometry}:exl3-k{fitq_aot.FITQ_SLOT_TAGS[menu]}-fitq": name for geometry in geometries["spark"]
             for name, menu in fitq_aot.FITQ_SLOT_CLASSES.items()}
    assert len(slots) == 2 * len(fitq_aot.FITQ_SLOT_GEOMETRIES)
    decode = {f"m{rows}-a8-decode" for rows in release.FITQ_ROUTED_A8_DECODE_CAPACITIES}
    contracts = release.fitq_slot_packages(ROOT, slots)
    assert set(contracts) == set(slots)
    for contract in contracts.values():
        for role, target in (("coordinator", "coordinator"), ("expert", "spark")):
            assert decode & set(contract["programs"][role]) == (decode if contract["geometry"] in geometries[target] else set())
    with pytest.raises(ValueError, match="glmf:exl3-k45-fitq is not a FITQ 2.0 slot package of glmf"):
        release.fitq_slot_packages(ROOT, ["glmf:exl3-k45-fitq"])


def _dense_live(dense, families, header, monkeypatch, live):
    """The live twins of the exporter and the output steps added by the live namespaces."""
    with monkeypatch.context() as patch:
        patch.setattr(dense, "_probed", lambda name: True)
        dense.add_fitq_a8_decode(
            work := [], {"row_policies": [dict(row) for row in header["row_policies"]]},
            families, live_families=live)
    shapes = {(k, n) for f in live for _, k, n, side in dense.FAMILY_SHAPES[f] if dense.output_dtype(k, n, side) == "bf16"}
    return {item[1] for item in work if item[1].endswith("_live")} | {
        row["output_program"] + "_live" for row in header["row_policies"]
        if (row["input_features"], row["output_features"]) in shapes and row["output_program"].endswith("_bf16")}


def _release_codes(dense, families):
    """The codes that a release of these families has besides fq6 and plain8."""
    release = _load_module("fitq_dense_codes_release_scope", RELEASE_SCOPE)
    return tuple(code for code in release.FITQ_DENSE_CODES
                 if any(code in dense.fitq_extra_codes(family) for family in families))


def _build_of(dense, families, monkeypatch, codes=None):
    """The dense part of the PROGRAMS.json that the exporter's work list gives for these families, with `codes` or
    those of a release; nothing is compiled."""
    codes = _release_codes(dense, families) if codes is None else codes
    for name in ("trellis_linear", "trellis_transform", "qwen4moe_split"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + name, MagicMock())
    header = {"architectures": list(families), "row_policies": dense.row_policies(families), "fitq_abi": 1}
    work = []
    if codes:
        dense.add_fitq_extra_codes(work, header, families, codes)
    dense.add_fitq_a8_decode(work, header, families)
    names = {item[1] for item in work} | {row[key] for row in header["row_policies"] for key in ("native_input", "output_program")}
    if live := tuple(f for f in ("glm54", "ling33") if f in families):
        names |= _dense_live(dense, families, header, monkeypatch, live)
    programs = [{"family": "dense_trellis_k6", "name": "dense_trellis_k6_" + name} for name in sorted(names)]
    if "hy4f" in families:
        programs.extend({"family": "fitq2", "name": "fitq2_fq6_rot64_decode_k3072_n576_a8" + suffix}
                        for suffix in ("", "_live"))
    return header, programs


def test_ling33_tp_and_whole_mla_dense_ladder(monkeypatch):
    dense = _load_module("ling33_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    for name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + name, MagicMock())
    families = ("ling33",)
    header = {"row_policies": dense.row_policies(families)}
    work = []
    dense.add_fitq_extra_codes(work, header, families, dense.FITQ_EXTRA_CODES)
    dense.add_fitq_a8_decode(work, header, families, a8_families=families, live_families=families)
    rows = header["row_policies"]
    assert len(rows) == 240
    for code in {row["codebook"] for row in rows}:
        projections = {(row["input_features"], row["output_features"], row["sharded_side"]): row
                       for row in rows if row["codebook"] == code}
        assert len(projections) == 15
        head = projections.pop((4096, 157184, 1))
        assert head["output_program"].endswith("_f32") and "a8_decode_program" not in head
        assert all("a8_decode_program" in row for row in projections.values())
        assert {(4096, 8192, 1), (4096, 4096, 1), (4096, 4096, 2), (1536, 12288, 1), (4096, 1536, 1)} <= projections.keys()
        assert {tuple(stack["output_widths"]) for stack in header["a8_decode_stacks"] if stack["codebook"] == code} == {
            (8192,) * 2, (4096,) * 2, (10240,) * 2, (5120,) * 2, (1280,) * 2, (640,) * 2}
    assert all(params["max_rows"] == 64 for _, _, op, params, _ in work if "a8_decode" in op)
    names = {suffix for _, suffix, *_ in work}
    assert len(names) == len(work)
    for row in rows:
        if "a8_decode_program" in row:
            assert {row["a8_decode_program"] + "_live", row["a8_decode_input"] + "_live"} <= names
    for stack in header["a8_decode_stacks"]:
        assert {stack[key] + "_live" for key in ("input_program", "core_program", "output_program")} <= names


@pytest.mark.parametrize("families", [("glmf", "ling33"), ("ling33", "glmf")])
def test_shared_kda_pair_has_one_record_and_the_owners_live_twins(monkeypatch, families):
    dense = _load_module("shared_kda_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    for name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + name, MagicMock())
    header = {"row_policies": dense.row_policies(families)}
    work = []
    dense.add_fitq_extra_codes(work, header, families, ("fq2p5",))
    dense.add_fitq_a8_decode(work, header, families, live_families=("ling33",))
    programs = {name: params for _, name, _, params, _ in work}
    assert len(programs) == len(work)
    stacks = header["a8_decode_stacks"]
    # The engine rejects duplicate keys, including duplicates under different names.
    assert len({(s["input_features"], tuple(s["output_widths"]), s["bits"], s["codebook"]) for s in stacks}) == len(stacks)
    for width in (8192, 4096):
        pairs = [s for s in stacks if s["output_widths"] == [width, width]]
        assert {s["codebook"] for s in pairs} == {"fitq_q4k6", "fitq_plain8", "fitq_q3k2p5"}
        for pair in pairs:
            assert pair["core_program"].startswith(f"trellis_{families[0]}_kda_qk_stack")
            assert programs[pair["core_program"]]["counter_owner"] is False
            assert programs[pair["input_program"]]["output_features"] == pair["input_owner"]
            for key in ("input_program", "core_program", "output_program"):
                name = pair[key]
                assert programs[name + "_live"] == {**programs[name], "live_rows": True}


def test_release_check_wants_the_int8_decode_programs_of_every_family_of_the_build(tmp_path, monkeypatch):
    """NemoChonk Nano shares two matrix sizes with Hy4-flash's draft, which supports fq6 alone: a build of both once
    lacked four of its programs and four of its stacks (#1238)."""
    release = _load_module("fitq_a8_decode_release_scope", RELEASE_SCOPE)
    before = dict(sys.modules)
    needs = release.fitq_dense_int8_decode(ROOT)
    assert sys.modules.get("_pinned_sparkinfer") is before.get("_pinned_sparkinfer")
    dense = _load_module("fitq_a8_release_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    families = ("glm54", "glmf", "hy4f", "qwen4moe", "nemochonk", "glimmer", "ling33", "v41_fitq")
    assert set(needs) == set(families) == set(dense.FITQ_A8_DECODE_FAMILIES)
    listed = dense.fitq_a8_decode_needs()
    assert {name: {**need, "codes": needs[name]["codes"]} for name, need in listed.items()} == needs, \
        "the pinned SparkInfer has every code of the table"
    assert {name: (len(need["matrices"]), len(need["stacks"])) for name, need in needs.items()} == {
        "glmf": (36, 12), "hy4f": (38, 8), "qwen4moe": (14, 4), "nemochonk": (90, 8), "glimmer": (20, 4), "glm54": (28, 8), "ling33": (28, 12), "v41_fitq": (24, 0)}
    for bits, book in ((6, "fitq_q4k6"), (8, "fitq_plain8")):
        assert [2048, 2048, 1, bits, book] in needs["qwen4moe"]["matrices"]
    entry = dict(name="decode", family="fitq_dense_int8_decode", programs=[], experts=[], spark_experts=[], spark_count=0,
                 context_split=False, audio=False, fitq_dense_int8_decode=needs)
    (tmp_path / "share").mkdir()

    def check(header, programs):
        (tmp_path / "share/PROGRAMS.json").write_text(json.dumps(
            {"programs": programs, "families": {"dense_trellis_k6": header}}))
        release.check_inventory(tmp_path, "coordinator", [entry], symbols=set())

    for built in (families, families[::-1], *((family,) for family in families)):
        check(*_build_of(dense, built, monkeypatch))
    check({"architectures": ["kimik3"], "row_policies": []}, [])

    # Exactly the build of #1238: the merged table decides which programs there are.
    merged = {(dense._key(item), book) for item in dense.shapes_for(families) if dense._runs_a8(item[0])
              for book in dense._codebooks(item[0], dense._bits(item)) if dense._is_fitq_codebook(book)}
    with monkeypatch.context() as patch:
        patch.setattr(dense, "_a8_decode_keys", lambda *_: merged)
        broken = _build_of(dense, families, monkeypatch, codes=())
    with pytest.raises(ValueError) as error:
        release.check_fitq_dense_int8_decode({name: {**need, "codes": []} for name, need in needs.items()}, *broken)
    text = str(error.value)
    # DFly2.1 supplies the shared fq6 shapes. Merging before enumerating
    # codebooks still loses NemoChonk's two plain8 gates and stacks.
    assert "nemochonk (4): " in text and " | " not in text, text
    assert "fitq_q4k6" not in text
    for n in (4608, 9216):
        assert f"3072 x {n} side 1 8 bits fitq_plain8" in text
    assert text.count("stack 3072 x 3072+9216+4608+1536") == text.count("stack 3072 x 1536+4608+2304+768") == 1

    # One program less: the family that needs it is named, also when the entry has another family's name.
    header, programs = _build_of(dense, families, monkeypatch)
    row = next(row for row in header["row_policies"] if row["shape"].startswith("hy4f_") and
               [row["input_features"], row["output_features"], 1, 6, "fitq_q4k6"] in needs["nemochonk"]["matrices"]
               and "a8_decode_program" in row and row["codebook"] == "fitq_q4k6")
    for key in ("a8_decode_input", "a8_decode_program", "output_program"):
        with pytest.raises(ValueError, match=r"lacks dense INT8 decode programs that its families need: .*nemochonk"):
            check(header, [p for p in programs if p["name"] != "dense_trellis_k6_" + row[key]])
    for edit in ({"sharded_side": 2}, {"bits": 8}):
        rows = [{**other, **edit} if other is row else other for other in header["row_policies"]]
        with pytest.raises(ValueError, match="nemochonk"):
            check({**header, "row_policies": rows}, programs)


def _engine_program_constants():
    """The fixed names of dense programs in the engine; a constant that ends in PREFIX is the start of a name."""
    found = set()
    for path in (ROOT / "rust/crates").rglob("*.rs"):
        if path.name == "tests.rs":
            continue
        found.update(name for constant, name in re.findall(
            r'const ([A-Z0-9_]+): &str\s*=\s*"dense_trellis_k6_(\w+)"', path.read_text()) if not constant.endswith("PREFIX"))
    return found


_A8_DECODE_FAMILIES = ("glm54", "glmf", "hy4f", "qwen4moe", "nemochonk", "glimmer", "ling33", "v41_fitq")


def _without_program(programs: list[dict], index_by_name: dict[str, int], name: str) -> list[dict]:
    """Return a copy of `programs` omitting the unique entry `name` in O(1) lookup + slice copy."""
    idx = index_by_name.get(name)
    if idx is None:
        return programs
    return programs[:idx] + programs[idx + 1:]


def _unique_name_index(programs: list[dict]) -> dict[str, int]:
    idx: dict[str, int] = {}
    for i, entry in enumerate(programs):
        name = entry["name"]
        assert name not in idx, f"duplicate program entry {name!r}"
        idx[name] = i
    return idx


@pytest.mark.parametrize(
    "built",
    [_A8_DECODE_FAMILIES, *((family,) for family in _A8_DECODE_FAMILIES)],
    ids=["all", *_A8_DECODE_FAMILIES],
)
def test_no_int8_decode_program_that_the_engine_needs_can_go_missing(monkeypatch, built):
    """All families: each program that the engine takes from a PROGRAMS.json for INT8 decode, removed one at a time."""
    release = _load_module("fitq_a8_decode_release_removal", RELEASE_SCOPE)
    dense = _load_module("fitq_a8_removal_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    needs, families = release.fitq_dense_int8_decode(ROOT), _A8_DECODE_FAMILIES
    alone = {name: family for family, name in release.FITQ_DENSE_A8_DECODE_INVENTORY.items()}
    companions = {name for names in dense.A8_DECODE_STACK_COMPANIONS.values() for name in names}
    if built == families:
        assert set(alone) == set(families) == set(needs)
        # The engine finds the programs of a matrix and of a stack in the header, and the companions by fixed names.
        assert _engine_program_constants() == companions == {name for need in needs.values() for name in need["companions"]}

    header, programs = _build_of(dense, built, monkeypatch)
    rows = [row for row in header["row_policies"] if "a8_decode_program" in row]
    wanted = {row[key] for row in rows for key in ("a8_decode_input", "a8_decode_program", "output_program")}
    wanted |= {stack[key] for stack in header["a8_decode_stacks"] for key in ("input_program", "core_program", "output_program")}
    if "qwen4moe" in built:
        wanted |= companions
    # Nothing that the exporter makes for INT8 decode is unknown to this list.
    dense.add_fitq_a8_decode(work := [], {"row_policies": dense.row_policies(built)}, built)
    assert {item[1] for item in work} <= wanted
    checks = [lambda progs: release.check_fitq_dense_int8_decode(needs, header, progs)]
    if len(built) == 1:  # The check of a release of this family alone (#1241).
        only, = built
        checks.append(lambda progs: release.check_default_fitq_dense_a8_decode(
            alone[only], {only: needs[only]}, header, progs))
        if only == "glimmer":
            exact = [p for p in programs if not p["name"].endswith("_live")]
            release.check_default_fitq_dense_a8_decode(alone[only], needs, header, exact)
            for stack in header["a8_decode_stacks"]:
                with monkeypatch.context() as change:
                    change.delitem(stack, "planar")
                    with pytest.raises(ValueError, match="missing Glimmer planar attention output"):
                        release.check_default_fitq_dense_a8_decode(alone[only], needs, header, exact)
    idx_by_name = _unique_name_index(programs)
    for check in checks:
        check(programs)
        for name in sorted(wanted):
            with pytest.raises(ValueError, match="lacks dense INT8 decode programs that its families need"):
                check(_without_program(programs, idx_by_name, "dense_trellis_k6_" + name))

    if built != families:
        return

    # Without the program that reads the stacked gate and up rows, the engine refuses Qwen4 alone.
    with pytest.raises(ValueError, match=r"need: qwen4moe \(1\): qwen4moe_shared_act_joined$"):
        release.check_fitq_dense_int8_decode(
            needs, header, [p for p in programs if not p["name"].endswith("qwen4moe_shared_act_joined")])
    # Bucketed decode graphs run live twins of the same programs: Muse-Glimmer's if the build has any, GLM-5.4's always.
    assert dense.FITQ_A8_DECODE_LIVE_CONSUMERS == ("glimmer", "glm54", "ling33")
    monkeypatch.setattr(dense, "_probed", lambda name: True)
    header, programs = _build_of(dense, families, monkeypatch)
    dense.add_fitq_a8_decode(work := [], {"row_policies": [dict(row) for row in header["row_policies"]]},
                             families, live_families=("glimmer",))
    live = ["dense_trellis_k6_" + item[1] for item in work if item[1].endswith("_live")]
    # Each code adds ten matrices, five input widths and two stack input/core pairs. Outputs are shared.
    assert len(live) == 19 * (2 + len(needs["glimmer"]["codes"])) + 2
    expected = {row[key] for row in header["row_policies"] if row["shape"].startswith("glimmer_")
                for key in ("a8_decode_input", "a8_decode_program")}
    expected.update(stack[key] for stack in header["a8_decode_stacks"] if stack.get("planar")
                    for key in ("input_program", "core_program", "output_program"))
    assert set(live) == {"dense_trellis_k6_" + name + "_live" for name in expected}
    existing = {p["name"] for p in programs}
    programs += [{"family": "dense_trellis_k6", "name": name} for name in live if name not in existing]
    idx_with_live = _unique_name_index(programs)
    release.check_default_fitq_dense_a8_decode(alone["glimmer"], needs, header, programs)
    for name in live:
        with pytest.raises(ValueError, match="missing glimmer FITQ dense INT8 decode live twin"):
            release.check_default_fitq_dense_a8_decode(
                alone["glimmer"], needs, header, _without_program(programs, idx_with_live, name))


@pytest.mark.parametrize("built", [("glm54",), ("glm54", "glmf", "hy4f", "qwen4moe", "nemochonk", "glimmer"),
                                   ("glm", "glm54", "glmf", "hy4f", "qwen4moe", "nemochonk", "glimmer")], ids=["alone", "all", "shared"])
def test_glm54_needs_the_live_twin_of_every_step_under_any_name(monkeypatch, built):
    """Its engine opens the live input, core and output step of every matrix and stack. GLM-5.4 shares matrices with GLM 5.x,
    so in a build of both they have that family's name (#4531)."""
    release = _load_module("fitq_a8_decode_release_live", RELEASE_SCOPE)
    dense = _load_module("fitq_a8_live_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    needs = release.fitq_dense_int8_decode(ROOT)
    header, programs = _build_of(dense, built, monkeypatch)
    live = [p["name"] for p in programs if p["family"] == "dense_trellis_k6" and p["name"].endswith("_live")]
    outputs = [name for name in live if re.search(r"trellis_output_n\d+_bf16_live$", name)]
    # 56 of the exporter for fq6 and plain8, 26 for each other code, and the output step of each of the eight widths.
    codes = len(release.FITQ_DENSE_CODES)
    assert (len(live), len(outputs)) == (64 + 26 * codes, 8)
    assert any(name.startswith("dense_trellis_k6_trellis_glm_") for name in live) == ("glm" in built)
    checks = (lambda progs: release.check_fitq_dense_int8_decode(needs, header, progs),
              lambda progs: release.check_default_fitq_dense_a8_decode("glm54", {"glm54": needs["glm54"]}, header, progs))
    idx_by_name = _unique_name_index(programs)
    live_set = set(live)
    for check in checks:
        check(programs)
        for name in live:
            with pytest.raises(ValueError, match=r"families need: glm54 \(\d+\): live twin of "):
                check(_without_program(programs, idx_by_name, name))
        with pytest.raises(ValueError, match=rf"families need: glm54 \({36 + 18 * codes}\): live twin of "):
            check([p for p in programs if p["name"] not in live_set])


FITQ_CONFIGS = sorted(path.stem for path in (ROOT / "examples/configs").glob("*fitq*.config"))


def test_every_fitq_config_says_so_in_its_name():
    named = {path.stem for path in (ROOT / "examples/configs").glob("*.config") if "fitq" in path.read_text().lower()}
    assert named == set(FITQ_CONFIGS) and {name.split("-")[0] for name in named} >= {"hy4.1", "muse", "qwen4"}


@pytest.mark.parametrize("config", ["all", "nemochonk-nano-mxfp4-min", *FITQ_CONFIGS])
def test_a_release_entry_wants_the_int8_decode_programs_of_its_family(tmp_path, monkeypatch, config, ling33_programs):
    """From the release entry to the image check, for every FITQ config named by itself: the entry brings its own
    family's part of the list, and no other (#1241). `all`: every FITQ dense INT8 decode family in DEFAULT_MATRIX (v10),
    excluding non-FITQ entries such as Ling-3.3 FP8 and DeepSeek V4.1 MXFP4 / Mia MUL1."""
    release = _load_module("fitq_a8_decode_release_alone", RELEASE_SCOPE)
    dense = _load_module("fitq_a8_alone_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    matrix = ROOT / release.DEFAULT_MATRIX
    if config != "all":
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
        matrix = tmp_path / "matrix.json"
        matrix.write_text(json.dumps({"entries": [{"name": config, "config": f"examples/configs/{config}.config"}]}))
    all_reqs = release.requirements(ROOT, matrix, config)
    entries = [entry for entry in all_reqs
               if entry["family"] in release.FITQ_DENSE_A8_DECODE_INVENTORY
               and "dense_trellis_k6" in entry["programs"]
               and (entry["family"] != "deepseek_v41" or any(item.endswith("-fitq") for item in entry["experts"]))]
    found = {entry["family"] for entry in entries}
    assert found == set(release.FITQ_DENSE_A8_DECODE_INVENTORY) if config == "all" else len(entries) == 1
    if config == "all":
        non_fitq = [entry for entry in all_reqs if entry not in entries
                    and entry["family"] in release.FITQ_DENSE_A8_DECODE_INVENTORY]
        assert non_fitq and all("fitq_dense_int8_decode" not in entry for entry in non_fitq)
    monkeypatch.setattr(release, "check_qwen4_moe_kit", lambda *_: None)
    needs = release.fitq_dense_int8_decode(ROOT)
    (tmp_path / "share/V41_EXPERT_WORKSPACES").mkdir(parents=True)
    for stub in ("V41_EXPERT_AOT.json", "V41_FP8_AOT.json", "V41_EXPERT_WORKSPACES/mxfp4_rtx_backbone.json"):
        (tmp_path / "share" / stub).write_text('{"variants":[1]}')

    def check(entry, header, programs):
        if entry["family"] == "ling33":
            programs = [*programs, *ling33_programs]
        (tmp_path / "share/PROGRAMS.json").write_text(json.dumps(
            {"programs": programs, "families": {"dense_trellis_k6": header}}))
        release.check_inventory(tmp_path, "coordinator", [entry], symbols=set())

    for entry in entries:
        name = release.FITQ_DENSE_A8_DECODE_INVENTORY[entry["family"]]
        assert "dense_trellis_k6" in entry["programs"], entry["name"]
        assert entry["fitq_dense_int8_decode"] == {name: needs[name]}
        header, programs = _build_of(dense, (name,), monkeypatch)
        missing = "qwen4moe_shared_act_joined" if name == "qwen4moe" else next(
            row["a8_decode_program"] for row in header["row_policies"] if "a8_decode_program" in row)
        orig_experts = entry["experts"]
        # The entry's other packages and programs have their own tests.
        entry = dict(name=entry["name"], family=entry["family"], programs=["dense_trellis_k6"], experts=[],
                     spark_experts=[], spark_count=0, context_split=False, audio=False, dual=False, nvfp4=False,
                     qwen4_moe_kit={}, fitq_dense_int8_decode=entry["fitq_dense_int8_decode"])
        check(entry, header, programs)
        with pytest.raises(ValueError, match=rf"need: {name} \(\d+\)"):
            check(entry, header, [p for p in programs if p["name"] != "dense_trellis_k6_" + missing])
        # A build that forgot the family altogether, or an entry without the list, doesn't pass either.
        with pytest.raises(ValueError, match=rf"need: {name} "):
            check(entry, {"architectures": [], "fitq_abi": 1, "row_policies": []}, programs)
        with pytest.raises(ValueError, match="FITQ ABI mismatch"):
            check(entry, {**header, "fitq_abi": 0}, programs)
        without_decode = {key: value for key, value in entry.items() if key != "fitq_dense_int8_decode"}
        if entry["family"] == "deepseek_v41":
            without_decode["experts"] = orig_experts
        with pytest.raises(ValueError, match="'fitq_dense_int8_decode'$"):
            check(without_decode, header, programs)


def test_hy4f_draft_and_body_require_int8(monkeypatch):
    release = _load_module("hy4f_draft_release", RELEASE_SCOPE)
    dense = _load_module("hy4f_draft_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    monkeypatch.setattr(dense._sparkinfer_capabilities_module(), "supports_fitq2_fq6_rot64_a8_decode", lambda source: True)
    needs = release.fitq_dense_int8_decode(ROOT)
    header, programs = _build_of(dense, ("hy4f",), monkeypatch)
    check = release.check_default_fitq_dense_a8_decode
    check("hy4_flash", needs, header, programs)
    rows = header["row_policies"]
    draft = next(row for row in rows if row["shape"] == "hy4f_draft_gate_up" and row["codebook"] == "fitq_q4k6")
    for name in needs["hy4f"]["draft_h64"]:
        with pytest.raises(ValueError, match=name):
            check("hy4_flash", needs, header, [p for p in programs if p["name"] != name])
    assert len(needs["hy4f"]["draft_matrices"]) == 6
    assert all(draft.get(key) for key in ("a8_program", "a8_decode_program", "a8_decode_input"))
    for missing in ("a8_decode_program", "a8_decode_input"):
        with pytest.raises(ValueError, match="its families need: hy4f"):
            check("hy4_flash", needs, header,
                  [p for p in programs if p["name"] != "dense_trellis_k6_" + draft[missing]])
    with pytest.raises(ValueError, match="its families need: hy4f"):
        check("hy4_flash", needs, {**header, "row_policies": [r for r in rows if r is not draft]}, programs)
    body = next(row for row in rows if row["shape"] == "hy4f_q_a" and row["codebook"] == "fitq_q4k6")
    without_int8 = {key: value for key, value in body.items() if not key.startswith("a8_")}
    with pytest.raises(ValueError, match="its families need: hy4f|missing hy4f FITQ dense INT8 decode programs"):
        check("hy4_flash", needs, {**header, "row_policies": [without_int8 if r is body else r for r in rows]}, programs)


@pytest.mark.parametrize("name", ["glmf", "hy4f", "glm54", "ling33", "qwen4moe", "nemochonk", "glimmer"])
@pytest.mark.parametrize("codes", [("fq1p5",), ("fq0p5", "fq1p5", "fq1p75"), ("fq4", "fq4p5", "fq5", "fq5p5")],
                         ids=["fq1p5", "sub2", "fq4_5p5"])
def test_a_build_with_codes_on_request_has_them_for_every_matrix_and_stack(monkeypatch, name, codes):
    """Removes each INT8 decode program, each matrix and each stack of the build, one at a time (#1241)."""
    release = _load_module("fitq_a8_decode_release_codes", RELEASE_SCOPE)
    dense = _load_module("fitq_a8_codes_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    assert name in dense.FITQ_EXTRA_FAMILIES
    family = next(family for family, short in release.FITQ_DENSE_A8_DECODE_INVENTORY.items() if short == name)
    needs = {name: {**release.fitq_dense_int8_decode(ROOT)[name], "codes": []}}  # None of them is one a release has to have.
    header, programs = _build_of(dense, (name,), monkeypatch, codes)
    rows, stacks = header["row_policies"], header["a8_decode_stacks"]
    int8 = [row for row in rows if "a8_decode_program" in row]
    books = {dense.FITQ_EXTRA_CODES[code] for code in codes}
    fq6 = sum(matrix[3] == 6 for matrix in needs[name]["matrices"])
    assert sum((row["codebook"], row.get("bits", 6)) in books for row in int8) == fq6 * len(codes)
    assert sum((stack["codebook"], stack["bits"]) in books for stack in stacks) == len(
        dense.A8_DECODE_STACKS.get(name, ())) * len(codes)

    def check(header, programs):
        release.check_default_fitq_dense_a8_decode(family, needs, header, programs)

    def refused(header, programs):
        with pytest.raises(ValueError, match=f"its families need: {name} |missing {name} FITQ dense INT8 decode programs"):
            check(header, programs)

    check(header, programs)
    for program in {row[key] for row in int8 for key in ("a8_decode_input", "a8_decode_program")} | {
            stack[key] for stack in stacks for key in ("input_program", "core_program", "output_program")}:
        refused(header, [p for p in programs if p["name"] != "dense_trellis_k6_" + program])
    for row in int8:
        refused({**header, "row_policies": [other for other in rows if other is not row]}, programs)
        # The matrix is there, but without its INT8 programs.
        bare = {key: value for key, value in row.items() if not key.startswith("a8_decode_")}
        refused({**header, "row_policies": [bare if other is row else other for other in rows]}, programs)
        # Under another family's name, it counts: families share equal matrices.
        check({**header, "row_policies": [{**row, "shape": "other_x"} if other is row else other for other in rows]}, programs)
    for stack in stacks:
        refused({**header, "a8_decode_stacks": [other for other in stacks if other is not stack]}, programs)
    # A stack that the list doesn't know: each of its matrices still has to run alone.
    for stack in stacks[:1]:
        other = {**stack, "output_widths": [*stack["output_widths"][:-1], 192]}
        refused({**header, "a8_decode_stacks": [*stacks, other]}, programs)
        # And all its programs have to be there, like those of a matrix of a size that the list doesn't know.
        other = {**stack, "output_widths": stack["output_widths"][:1]}
        check({**header, "a8_decode_stacks": [*stacks, other]}, programs)
        for key in ("input_program", "core_program", "output_program"):
            value = f"trellis_{name}_not_there"
            refused({**header, "a8_decode_stacks": [*stacks, {**other, key: value}]}, programs)
    row = next(row for row in int8 if row["shape"].startswith(name + "_"))
    other = {**row, "output_features": 128}
    check({**header, "row_policies": [*rows, other]}, programs)
    for key in ("a8_decode_input", "a8_decode_program"):
        refused({**header, "row_policies": [*rows, {**other, key: "not_there"}]}, programs)


def test_a_release_has_the_dense_codes_of_every_fitq_checkpoint(monkeypatch):
    """One list for the release, the placement export and the image check, with the codes of all width maps (#1449)."""
    release = _load_module("fitq_dense_codes_release", RELEASE_SCOPE)
    dense = _load_module("fitq_dense_codes_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    codes = release.FITQ_DENSE_CODES
    maps = json.loads((ROOT / "scripts/tests/fixtures/fitq2-core-codes.json").read_text())
    stored = {code for name, entry in maps.items() if name != "note"
              for kind, found in entry["codes"].items() if kind != "experts" for code in found}
    assert stored - {"fq6", "plain8"} <= set(codes) <= set(dense.FITQ_EXTRA_CODES)
    program, = [job for job in json.loads((ROOT / "scripts/build/placement-jobs.json").read_text())["all"] if job[0] == "programs"]
    assert program[2][program[2].index("--fitq-dense-codes") + 1] == ",".join(codes)

    key, switches = "CUTEAFD_RELEASE_FITQ_DENSE_CODES", release.FITQ_DENSE_CODE_SWITCHES
    assert {switch.removeprefix("MUSE_").removesuffix("_AOT").replace("_", "").lower() for switch in switches} == (
        set(dense.FITQ_EXTRA_FAMILIES) - {"v41_fitq"})
    # V4.1 selects its own codes via the routed package, without a release switch.
    assert set(dense.fitq_extra_codes("v41_fitq")) == {"fq2p5", "fq3", "fq4", "fq5", "fq5p5"}
    matrix = ROOT / release.DEFAULT_MATRIX
    derived = lambda scope, **environ: release.derive(ROOT, matrix, scope, {"HF_HUB_OFFLINE": "1", **environ})[0]
    assert derived("all")[key] == ";".join(codes)
    # A build without one of the families takes no codes, and an explicit scope only its own.
    other = next(entry["name"] for entry in json.loads(matrix.read_text())["entries"] if entry.get("family") == "glm5")
    assert derived(other)[key] == ""
    for switch in switches:
        name = f"CUTEAFD_RELEASE_{switch}"
        selected = derived(other, **{name: "ON"})[key]
        assert selected == ";".join(codes)
        assert derived(other, **{name: "ON", "CUTEAFD_RELEASE_QWEN4_MOE_AOT": "ON"})[key] == selected
        assert derived("explicit", **{name: "ON"})[key] == ""
        assert derived("explicit", **{name: "ON", key: "fq5"})[key] == "fq5"


@pytest.mark.parametrize("name", ["glmf", "hy4f", "glm54", "ling33", "qwen4moe", "nemochonk", "glimmer", "v41_fitq"])
def test_an_image_without_a_dense_code_of_the_release_is_refused(monkeypatch, name):
    release = _load_module("fitq_dense_codes_image", RELEASE_SCOPE)
    dense = _load_module("fitq_dense_codes_image_dense", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py")
    family = next(family for family, short in release.FITQ_DENSE_A8_DECODE_INVENTORY.items() if short == name)
    needs = {name: release.fitq_dense_int8_decode(ROOT)[name]}
    checks = (lambda *build: release.check_default_fitq_dense_a8_decode(family, needs, *build),
              lambda *build: release.check_fitq_dense_int8_decode(needs, *build))
    codes = dense.fitq_extra_codes(name)
    for check in checks:
        check(*_build_of(dense, (name,), monkeypatch))
        for gone in codes:
            build = _build_of(dense, (name,), monkeypatch, tuple(code for code in codes if code != gone))
            with pytest.raises(ValueError, match=rf"{name} has no core program in {dense.FITQ_EXTRA_CODES[gone][0]}$"):
                check(*build)
    # The 16-bit and the INT8 prefill program of each matrix.
    header, programs = _build_of(dense, (name,), monkeypatch)
    probe_code = "fq1p5" if "fq1p5" in codes else codes[0]
    probe_book = dense.FITQ_EXTRA_CODES[probe_code][0]
    for row in header["row_policies"]:
        if row["codebook"] == probe_book and "a8_program" in row:
            for key in ("native_program", "a8_program"):
                with pytest.raises(ValueError, match=rf"lacks programs of {row['shape']} in {probe_book}: .*{row[key]}"):
                    checks[0](header, [p for p in programs if p["name"] != "dense_trellis_k6_" + row[key]])


def test_release_exports_the_glm54_examples_with_their_expert_layouts():
    release = _load_module("release_glm54_examples", RELEASE_SCOPE)
    matrix = ROOT / release.DEFAULT_MATRIX
    registry = release.scopes_module(ROOT)._load_fitq_aot_registry()
    layouts = {
        "examples/configs/glm54-fitq2-2bpw-min.config": ("M", False, 2),
        "examples/configs/glm54-fitq2-2bpw-max.config": ("M", True, 4),
        "examples/configs/glm54-fitq2-3.25bpw-1rtx-4spark.config": ("X", False, 4),
        "examples/configs/glm54-fitq2-3.25bpw-max.config": ("X", True, 4),
    }
    payload = json.loads(matrix.read_text())
    exports = {entry["name"]: entry["config"]
               for entry in (*payload["entries"], *payload["export_only_entries"])
               if entry["family"] == "glm54"}
    assert set(exports.values()) == set(layouts)
    packages = set()
    entries = release.requirements(ROOT, matrix, "glm54")
    assert len(entries) == len(layouts)
    for entry in entries:
        slot, dual, sparks = layouts[exports[entry["name"]]]
        menu = registry.FITQ_SLOT_CLASSES[slot]
        package = f"glm:exl3-k{registry.FITQ_SLOT_TAGS[menu]}-fitq"
        packages.add(package)
        assert entry["experts"] == entry["spark_experts"] == [package]
        assert entry["fitq_slot_packages"][package]["bits"] == list(menu)
        assert entry["spark_layouts"] == {package: [f"tp{sparks}-rank{rank}" for rank in range(sparks)]}
        assert entry["dual"] == entry["context_split"] == dual
        assert entry["programs"] == ["dense_trellis_k6", "glm54"] + (["glm54_tp2"] if dual else [])
        assert len(entry["fitq_dense_int8_decode"]["glm54"]["codes"]) == 14

    for scope in ("glm54", "all"):
        env, _ = release.derive(ROOT, matrix, scope, {})
        assert env["CUTEAFD_RELEASE_GLM54_AOT"] == env["CUTEAFD_RELEASE_CONTEXT_SPLIT_AOT"] == "ON"
        assert env["CUTEAFD_RELEASE_FITQ_DENSE_CODES"] == ";".join(release.FITQ_DENSE_CODES)
        experts = release.tokens(env["CUTEAFD_RELEASE_EXPERT_FAMILIES"])
        assert {p for p in experts if p.startswith("glm:") and p.endswith("-fitq")} == packages
        counts = release.tokens(env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"])
        expected = {
            f"glm:fitq={world}" for world in range(1, 9)
        } if scope == "all" else {"glm:fitq=2", "glm:fitq=4"}
        assert {count for count in counts if count.startswith("glm:fitq=")} == expected


@pytest.fixture(scope="module")
def shipping_requirements():
    release = _load_module("fitq_a8_decode_release_requirements", RELEASE_SCOPE)
    return release, release.requirements(ROOT, ROOT / release.DEFAULT_MATRIX, "all")


def test_release_requirements_carry_the_int8_decode_programs_of_every_family(tmp_path, shipping_requirements):
    release, entries = shipping_requirements
    record, = [entry for entry in entries if entry["family"] == "fitq_dense_int8_decode"]
    assert record["fitq_dense_int8_decode"] == release.fitq_dense_int8_decode(ROOT)
    assert json.loads(json.dumps(record)) == record
    # A narrower scope wants its own entries only.
    names = [entry["name"] for entry in json.loads((ROOT / release.DEFAULT_MATRIX).read_text())["entries"]][:1]
    assert [entry["name"] for entry in release.requirements(ROOT, ROOT / release.DEFAULT_MATRIX, names[0])] == names
    # A Spark image has no dense programs, and an older revision no table.
    release.check_inventory(tmp_path, "expert", [record], symbols=set())
    assert release.fitq_dense_int8_decode(tmp_path) is None


@pytest.mark.parametrize("caller,host", [("build.sh", "seed"), ("push-containers.sh", "publisher")])
@pytest.mark.parametrize("failure", ["none", "coordinator", "expert", "truncated"])
def test_image_checks_stream_large_release_requirements(tmp_path, shipping_requirements, caller, host, failure):
    _, entries = shipping_requirements
    expanded = entries * (1 + (128 * 1024) // len(json.dumps(entries, separators=(",", ":"))))
    expanded[-1] = dict(expanded[-1], name="quotes ' \" `exit 9` $(exit 7) \\ \n\u2603")
    payload = json.dumps(expanded, separators=(",", ":"))
    assert len(payload) > 128 * 1024

    # Exercise both real CLI invocations. Replace Docker access at the point
    # where check_image receives the parsed inventory.
    checker = tmp_path / "scripts/build/release-scope.py"
    checker.parent.mkdir(parents=True)
    signature = "def check_image(image, role, wanted, parent):"
    source = RELEASE_SCOPE.read_text()
    assert signature in source
    checker.write_text(source.replace(signature,
        """def check_image(image, role, wanted, parent):
    (Path(os.environ["RECORDS"]) / image).write_text(json.dumps([role, wanted]))
    if role == os.environ["FAIL_ROLE"]:
        raise SystemExit(37)
    return"""))
    script = r"""
set -euo pipefail
source "$1/scripts/lib/release-common.sh"
repo_root=$PWD
COORDINATOR_DOCKER_INFERENCE=local SPARK_EXPERT_DOCKER_INFERENCE=remote
seed_host=seed spark_host=publisher
export FAIL_ROLE=$2 RECORDS=$PWD
expected_host=$3
release_scope_requirements="$(cat)"
ssh() {
  while [[ $1 == -o || $1 == -F ]]; do shift 2; done
  [[ $1 == "$expected_host" ]] || return 42
  shift
  # OpenSSH joins its arguments into one command for the remote shell.
  cd "$repo_root/empty"
  if [[ $FAIL_ROLE == truncated ]]; then
    head -c -2 | bash -c "$*"
  else
    bash -c "$*"
  fi
}
"""
    (tmp_path / "empty").mkdir()
    text = (ROOT / caller).read_text()
    if caller == "build.sh":
        spark_call, = re.findall(r"^release_check_image_inventory_spark .+$", text, re.M)
        coord_call, = re.findall(r"^release_check_image_inventory_coordinator$", text, re.M)
        invocation = f"{spark_call}\n{coord_call}"
    else:
        invocation, = re.findall(r"^release_check_image_inventories .+$", text, re.M)
    result = subprocess.run(["bash", "-c", script + invocation + "\nexit 0", caller, str(ROOT), failure, host],
                            input=payload, cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == {"none": 0, "truncated": 2}.get(failure, 37), result.stderr
    if failure == "truncated":
        assert "Release scope:" in result.stderr
    if caller == "build.sh":
        # build.sh verifies the Spark image while $seed_host is held, then coordinator later.
        if failure == "truncated":
            assert not (tmp_path / "remote").exists()
            assert not (tmp_path / "local").exists()
        elif failure == "expert":
            assert json.loads((tmp_path / "remote").read_text()) == ["expert", expanded]
            assert not (tmp_path / "local").exists()
        else:
            assert json.loads((tmp_path / "remote").read_text()) == ["expert", expanded]
            assert json.loads((tmp_path / "local").read_text()) == ["coordinator", expanded]
    else:
        assert json.loads((tmp_path / "local").read_text()) == ["coordinator", expanded]
        if failure in ("coordinator", "truncated"):
            assert not (tmp_path / "remote").exists()
        else:
            assert json.loads((tmp_path / "remote").read_text()) == ["expert", expanded]
