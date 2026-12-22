"""CPU-only build of the GLM Flash FITQ Spark EXL3 package at the pinned SparkInfer (#679).

At pin 2b084e9d (#647) the SM121 FITQ WS A16 FC2 finalizes the exact top-k sum, so
those exports have no top-k sum program: the packager must ship their core alone,
and every object it does ship must carry a CUDA image of the package target. The
SM120 loopback build of the same layout keeps its separate sum everywhere.

Runs inside `scripts/build/cuteafd-dev.sh cpu -- env PYTHONDONTWRITEBYTECODE=1 pytest
python/tests/test_glmf_fitq_spark_package_build.py` (no GPU, no lock). Skips on the
host gate-venv, which has no torch/cutlass. `CUTEAFD_GLMF_FITQ_PACKAGE_CAPACITIES`
overrides the SM121 capacity list (default: the packager's full default list).
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python/tools/aot"
CUDA = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
PROFILE = "tp2-width1024"


def _toolchain() -> bool:
    return (importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("cutlass") is not None
            and shutil.which("c++") is not None
            and (CUDA / "include/cuda_runtime.h").is_file()
            and (CUDA / "lib64/stubs/libcuda.so").is_file())


pytestmark = pytest.mark.skipif(
    not _toolchain(), reason="requires the dev-container CPU AOT toolchain (torch, cutlass, c++, CUDA headers)")


def _packager():
    sys.path[:0] = [str(AOT), str(ROOT / "python/tools/lib")]
    spec = importlib.util.spec_from_file_location("package_exl3_aot_679", AOT / "package_exl3_aot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _build(tmp: Path, capacities: str, *extra: str) -> tuple[Path, Path]:
    runtime_dir = subprocess.run([sys.executable, "-m", "cutlass.cute.export.aot_config", "--libdir"],
                                 check=True, capture_output=True, text=True).stdout.strip()
    build, package = tmp / "build", tmp / "exl3-glmf-k4q4k6-fitq"
    command = [sys.executable, "-B", str(AOT / "package_exl3_aot.py"), "build",
               "--role", "spark", "--geometry", "glmf", "--bits", "4", "1046", "--codebook", "fitq",
               "--profile", PROFILE, "--capacities", capacities, *extra,
               "--build-dir", str(build), "--output", str(package),
               "--cxx", shutil.which("c++"), "--cuda-include", str(CUDA / "include"),
               "--cuda-libdir", str(CUDA / "lib64"), "--cuda-driver", str(CUDA / "lib64/stubs/libcuda.so"),
               "--runtime", str(Path(runtime_dir) / "libcute_dsl_runtime.so")]
    env = {**minimal_env(), "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
    assert result.returncode == 0, f"stdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-8000:]}"
    return build, package


def _exports(build: Path) -> dict[str, dict]:
    return {str(path.parent.relative_to(build)): json.loads(path.read_text())
            for path in build.rglob("v41_exl3.json") if path.parent.name != "routes"}


def _dynamic_symbols(library: Path) -> set[str]:
    listing = subprocess.run(["nm", "-D", "--defined-only", str(library)],
                             check=True, capture_output=True, text=True).stdout
    return {line.split()[-1] for line in listing.splitlines() if line.strip()}


def test_sm121_package_builds_and_fused_a16_cores_ship_without_a_sum(tmp_path):
    tool = _packager()
    capacities = os.environ.get("CUTEAFD_GLMF_FITQ_PACKAGE_CAPACITIES", "1,16,80,128,256,1024,2048,2752,4096")
    build, package = _build(tmp_path, capacities)
    manifest = tool.verify(package)
    assert manifest["compute"] == [12, 1] and manifest["codebook"] == "fitq"
    exports = _exports(build)
    fused = {name for name, meta in exports.items() if meta.get("fitq_ws_a16_fused_sum")}
    # #647 fuses the sum on SM121 FITQ WS A16 wherever its FC2 fits (m256 and wider).
    assert fused, "no SM121 FITQ WS A16 export finalizes its top-k sum in FC2 at this pin"
    for name, meta in exports.items():
        raw = build / name
        labels = [entry["label"] for entry in meta["objects"]]
        if name in fused:
            assert labels == ["v41_exl3_core"]
            assert meta.get("activations", "a16") == "a16" and meta["warp_specialized"] and meta["capacity"] > 128
            assert not (raw / "v41_exl3_sum.o").exists()
            assert {"down_svh_ptr", "output_ptr"} <= set(meta["objects"][0]["pointer_slots"])
            assert meta["fitq_ws_a16_fused_sum"]["workspace_words"] * 4 <= meta["buffers"]["workspace"]["bytes"]
        else:
            assert labels == ["v41_exl3_core", "v41_exl3_sum"], name
        # No exported object lacks a CUDA image of the package target.
        for label in labels:
            tool.verify_object_target(raw / f"{label}.o", (12, 1))
        symbols = _dynamic_symbols(raw / "libcuteafd_exl3.so")
        assert "cuteafd_exl3_core" in symbols
        assert ("cuteafd_exl3_sum" in symbols) == (name not in fused), name
    for variant in manifest["variants"]:
        tool.verify_object_target(package / variant["directory"] / "libcuteafd_exl3.so", (12, 1))


def test_sm120_loopback_keeps_the_separate_top_k_sum(tmp_path):
    tool = _packager()
    build, package = _build(tmp_path, "256,1024", "--loopback")
    manifest = tool.verify(package)
    assert manifest["compute"] == [12, 0]
    exports = _exports(build)
    assert exports
    for name, meta in exports.items():
        assert "fitq_ws_a16_fused_sum" not in meta, name
        assert [entry["label"] for entry in meta["objects"]] == ["v41_exl3_core", "v41_exl3_sum"], name
        for label in ("v41_exl3_core", "v41_exl3_sum"):
            tool.verify_object_target(build / name / f"{label}.o", (12, 0))
