"""Regression tests for Bug #1122: SparkInfer lockfile mtime refresh in WIP builds."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
from hermetic_env import minimal_env  # noqa: E402

BUILD_WIP = ROOT / "scripts/build/build-wip-artifacts.sh"

REV_A = "a" * 40
REV_B = "b" * 40
TREE_A = "1" * 64
TREE_B = "2" * 64


def _extract_build_wip_snippets() -> tuple[str, str, str]:
    text = BUILD_WIP.read_text(encoding="utf-8")

    fp_match = re.search(
        r"(wip_tree_fingerprint\(\) \{.*?^wip_current_fingerprint=[^\n]+)",
        text,
        re.S | re.M,
    )
    assert fp_match is not None, "could not extract fingerprint block from build-wip-artifacts.sh"

    hit_match = re.search(
        r"if \(\(native_hit\)\); then.*?(^\s*printf [^\n]+ >\"\$wip_fingerprint_marker\")\nelse\n",
        text,
        re.S | re.M,
    )
    assert hit_match is not None, "could not extract native-hit marker preservation line"

    clear_match = re.search(
        r"\nelse\n(?:#[^\n]*\n)*(printf [^\n]+ >\"\$wip_fingerprint_marker\")\n(?:#[^\n]*\n)*cmake \\\n",
        text,
        re.S,
    )
    assert clear_match is not None, "could not extract pre-cmake marker invalidation line"

    return fp_match.group(1), hit_match.group(1).strip(), clear_match.group(1).strip()


def _set_old_mtime(path: Path, age_seconds: float = 3600.0) -> float:
    ts = time.time() - age_seconds
    os.utime(path, (ts, ts))
    return ts


def _write_pin(
    source_dir: Path,
    *,
    rev: str,
    tree: str,
    b12x_files: dict[str, str],
    old_age: float | None = None,
) -> tuple[Path, Path]:
    lock_path = source_dir / "third_party/sparkinfer.lock.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/tpurtell/sparkinfer-glmrt.git",
                "revision": rev,
                "source_tree_sha256": tree,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    b12x = source_dir / "third_party/sparkinfer/b12x"
    if b12x.exists():
        shutil.rmtree(b12x)
    b12x.mkdir(parents=True, exist_ok=True)
    written = [lock_path]
    for rel, content in b12x_files.items():
        dst = b12x / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        written.append(dst)
    if old_age is not None:
        for path in written:
            _set_old_mtime(path, old_age)
    return lock_path, b12x / "kernel.py"


def _run_fingerprint_and_cmake(
    source_dir: Path,
    build_dir: Path,
    *,
    simulate_native_hit: bool = False,
    simulate_cmake_failure: bool = False,
) -> subprocess.CompletedProcess[str]:
    fp_block, hit_line, clear_line = _extract_build_wip_snippets()
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
    script = f"""
set -euo pipefail
source_dir={json.dumps(str(source_dir))}
build_dir={json.dumps(str(build_dir))}
phase=native
transformers_source_digest={json.dumps("0" * 64)}
CUTEAFD_WIP_CARGO_FEATURES=""
{fp_block}
if [[ {1 if simulate_native_hit else 0} == 1 ]]; then
  {hit_line}
  exit 0
fi
{clear_line}
cmake -S "$source_dir/native" -B "$build_dir/native" -G {json.dumps(generator)} \
  -DCUTEAFD_SPARKINFER_SOURCE_DIR="$source_dir/third_party/sparkinfer" \
  -DCUTEAFD_SPARKINFER_LOCK_FILE="$source_dir/third_party/sparkinfer.lock.json" \
  -DPython3_EXECUTABLE={json.dumps(sys.executable)}
cmake --build "$build_dir/native"
if [[ {1 if simulate_cmake_failure else 0} == 1 ]]; then
  exit 42
fi
printf '%s' "$wip_current_fingerprint" >"$wip_fingerprint_marker"
"""
    return subprocess.run(
        ["bash", "-c", script],
        env=minimal_env(),
        capture_output=True,
        text=True,
    )


def _setup_cmake_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    src = tmp_path / "src"
    build = tmp_path / "build"
    (src / "rust").mkdir(parents=True)
    (src / "rust/lib.rs").write_text("pub fn x() {}\n", encoding="utf-8")
    (src / "third_party/transformers/src").mkdir(parents=True)
    (src / "third_party/transformers/src/t.py").write_text("T = 1\n", encoding="utf-8")
    (src / "python/tools/aot").mkdir(parents=True)
    (src / "python/tools/lib").mkdir(parents=True)
    (src / "python/tools/lib/h.py").write_text("H = 1\n", encoding="utf-8")
    (src / "native").mkdir(parents=True)

    exporter = src / "python/tools/aot/fake_export.py"
    exporter.write_text(
        """
import json, sys
from pathlib import Path

lock_path = Path(sys.argv[1])
si_dir = Path(sys.argv[2])
out_path = Path(sys.argv[3])
count_path = Path(sys.argv[4])

lock = json.loads(lock_path.read_text(encoding="utf-8"))
files = {}
for p in sorted((si_dir / "b12x").rglob("*")):
    if p.is_file() and "__pycache__" not in p.parts:
        files[p.relative_to(si_dir / "b12x").as_posix()] = p.read_text(encoding="utf-8")
count = int(count_path.read_text()) + 1 if count_path.is_file() else 1
count_path.write_text(str(count), encoding="utf-8")
out_path.write_text(json.dumps({
    "schema": 1,
    "sparkinfer_revision": lock["revision"],
    "source_tree_sha256": lock["source_tree_sha256"],
    "files": files,
    "export_count": count,
}, indent=2) + "\\n", encoding="utf-8")
""",
        encoding="utf-8",
    )

    # Mirror native/CMakeLists.txt: CMAKE_CONFIGURE_DEPENDS and
    # CUTEAFD_SPARKINFER_PROVENANCE_INPUTS both include CUTEAFD_SPARKINFER_LOCK_FILE.
    (src / "native/CMakeLists.txt").write_text(
        """
cmake_minimum_required(VERSION 3.20)
project(sparkinfer_mtime_test NONE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CUTEAFD_SPARKINFER_LOCK_FILE}"
)
set(CUTEAFD_SPARKINFER_PROVENANCE_INPUTS
  "${CUTEAFD_SPARKINFER_LOCK_FILE}"
)
file(GLOB_RECURSE CUTEAFD_SPARKINFER_EXPORT_INPUTS
  LIST_DIRECTORIES false
  CONFIGURE_DEPENDS
  "${CUTEAFD_SPARKINFER_SOURCE_DIR}/b12x/*.py"
)
set(OUT_JSON "${CMAKE_CURRENT_BINARY_DIR}/PROGRAMS.json")
set(COUNT_FILE "${CMAKE_CURRENT_BINARY_DIR}/export_count.txt")
add_custom_command(
  OUTPUT "${OUT_JSON}"
  COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/fake_export.py"
    "${CUTEAFD_SPARKINFER_LOCK_FILE}" "${CUTEAFD_SPARKINFER_SOURCE_DIR}" "${OUT_JSON}" "${COUNT_FILE}"
  DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/../python/tools/aot/fake_export.py"
    ${CUTEAFD_SPARKINFER_PROVENANCE_INPUTS}
    ${CUTEAFD_SPARKINFER_EXPORT_INPUTS}
  VERBATIM
)
add_custom_target(export_programs ALL DEPENDS "${OUT_JSON}")
""",
        encoding="utf-8",
    )
    build.mkdir(parents=True)
    return src, build, build / "native/PROGRAMS.json"


@pytest.mark.skipif(shutil.which("cmake") is None, reason="cmake not installed")
def test_sparkinfer_lockfile_mtime_refresh_with_cmake(tmp_path):
    src, build, out_json = _setup_cmake_fixture(tmp_path)
    marker = build / ".source-content-fingerprint"

    # 1. Build Pin B (newer build outputs), then switch to Pin A with OLDER file mtimes:
    #    third_party/sparkinfer.lock.json is touched (without walking b12x/) and CMake re-exports Pin A.
    _write_pin(src, rev=REV_B, tree=TREE_B, b12x_files={"kernel.py": "VAL = 'B'\n"})
    res = _run_fingerprint_and_cmake(src, build)
    assert res.returncode == 0, res.stderr
    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert exported["sparkinfer_revision"] == REV_B
    assert exported["export_count"] == 1
    out_ts = _set_old_mtime(out_json, age_seconds=10.0)

    lock_path, kernel_path = _write_pin(
        src,
        rev=REV_A,
        tree=TREE_A,
        b12x_files={"kernel.py": "VAL = 'A'\n"},
        old_age=3600.0,
    )
    old_lock_ts = lock_path.stat().st_mtime
    old_kernel_ts = kernel_path.stat().st_mtime

    res = _run_fingerprint_and_cmake(src, build)
    assert res.returncode == 0, res.stderr
    assert lock_path.stat().st_mtime > out_ts
    assert lock_path.stat().st_mtime > old_lock_ts + 100.0
    assert abs(kernel_path.stat().st_mtime - old_kernel_ts) < 1.0, "should touch only lockfile, not b12x/"
    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert exported["sparkinfer_revision"] == REV_A
    assert exported["files"]["kernel.py"] == "VAL = 'A'\n"
    assert exported["export_count"] == 2

    # 2. Unchanged lockfile on repeat build does NOT touch third_party/sparkinfer.lock.json or re-export.
    old_lock_ts = _set_old_mtime(lock_path, age_seconds=3600.0)
    res = _run_fingerprint_and_cmake(src, build)
    assert res.returncode == 0, res.stderr
    assert abs(lock_path.stat().st_mtime - old_lock_ts) < 1.0
    assert json.loads(out_json.read_text(encoding="utf-8"))["export_count"] == 2

    # 3. Legacy 3-field .source-content-fingerprint (pre-#1122 build dir) triggers refresh cleanly once.
    fields = marker.read_text(encoding="utf-8").split()
    assert len(fields) == 4
    marker.write_text(" ".join(fields[:3]), encoding="utf-8")
    out_ts = _set_old_mtime(out_json, age_seconds=10.0)
    res = _run_fingerprint_and_cmake(src, build)
    assert res.returncode == 0, res.stderr
    assert lock_path.stat().st_mtime > out_ts
    assert json.loads(out_json.read_text(encoding="utf-8"))["export_count"] == 3
    assert len(marker.read_text(encoding="utf-8").split()) == 4

    # 4. Build Pin A -> interrupted/failed build of Pin B (leaving newer Pin B outputs) ->
    #    switch back to Pin A with older mtimes: cleared marker forces lockfile touch and fresh Pin A export.
    _set_old_mtime(out_json, age_seconds=10.0)
    _write_pin(src, rev=REV_B, tree=TREE_B, b12x_files={"kernel.py": "VAL = 'B_BROKEN'\n"}, old_age=3600.0)
    res_fail = _run_fingerprint_and_cmake(src, build, simulate_cmake_failure=True)
    assert res_fail.returncode == 42
    assert json.loads(out_json.read_text(encoding="utf-8"))["sparkinfer_revision"] == REV_B
    assert json.loads(out_json.read_text(encoding="utf-8"))["export_count"] == 4

    out_ts = _set_old_mtime(out_json, age_seconds=10.0)
    lock_path, _ = _write_pin(src, rev=REV_A, tree=TREE_A, b12x_files={"kernel.py": "VAL = 'A'\n"}, old_age=3600.0)
    res_recover = _run_fingerprint_and_cmake(src, build)
    assert res_recover.returncode == 0, res_recover.stderr
    assert lock_path.stat().st_mtime > out_ts
    exported = json.loads(out_json.read_text(encoding="utf-8"))
    assert exported["sparkinfer_revision"] == REV_A
    assert exported["files"]["kernel.py"] == "VAL = 'A'\n"
    assert exported["export_count"] == 5

    # 5. Native-cache HIT preserves the build tree's 4th (SparkInfer lockfile) fingerprint field.
    before_fields = marker.read_text(encoding="utf-8").split()
    assert len(before_fields) == 4
    _write_pin(src, rev=REV_B, tree=TREE_B, b12x_files={"kernel.py": "VAL = 'B_HIT'\n"}, old_age=3600.0)
    res_hit = _run_fingerprint_and_cmake(src, build, simulate_native_hit=True)
    assert res_hit.returncode == 0, res_hit.stderr
    after_fields = marker.read_text(encoding="utf-8").split()
    assert len(after_fields) == 4
    assert after_fields[1:] == before_fields[1:]
