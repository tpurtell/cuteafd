"""CLI unit tests for scripts/lib/wip_aot_scopes.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/lib/wip_aot_scopes.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_accepts_nemochonk_and_fails_closed_on_missing_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "missing-PROGRAMS.json"
    result = _run_cli("--family", "nemochonk", "--check-programs", str(missing))
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal coordinator slot for nemochonk:" in result.stderr
    assert "CUTEAFD_WIP_NEMOCHONK_AOT=ON" in result.stderr


def test_cli_accepts_nemochonk_spark_role_and_fails_closed_on_empty_manifest(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "PROGRAMS.json"
    empty_manifest.write_text(json.dumps({"programs": []}))
    result = _run_cli(
        "--family",
        "nemochonk",
        "--role",
        "spark",
        "--check-programs",
        str(empty_manifest),
    )
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal Spark expert slot for nemochonk:" in result.stderr


def test_cli_accepts_nemochonk_with_nonempty_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"programs": [{"name": "nemochonk_stub"}]}))
    result = _run_cli("--family", "nemochonk", "--check-programs", str(manifest))
    assert result.returncode == 0, result.stderr


def test_nemochonk_flash_wip_requires_expert_package_in_both_roles():
    for role in ("coordinator", "expert"):
        result = subprocess.run([
            "bash", "-euc", """
            source scripts/build/wip-native-store.sh
            role=$1
            host_isas=(baseline)
            v41_coordinator_aot=OFF
            expert_families=nemochonk_flash:mxfp4
            wip_native_required_items
            """, "wip-required", role,
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        assert "file fp8/fp8-nemochonk_flash/manifest.json" in result.stdout.splitlines()


def test_nemochonk_flash_wip_exports_both_coordinator_topologies(tmp_path: Path):
    shared = ROOT / "native/cmake/shared"
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(nemochonk_wip NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_EXPERT_FAMILIES nemochonk_flash:mxfp4)
set(CUTEAFD_LIVE_ROW_FAMILIES nemochonk)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'expert_families.cmake'}")
include("{shared / 'dsv4_programs.cmake'}")
""")
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build)], check=True, timeout=60)
    argv = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert argv[argv.index("--geometry") + 1].split(",") == [
        "nemochonk_flash", "nemochonk_flash2", "dense_trellis_k6", "expert_reply",
    ]
    assert argv[argv.index("--live-rows") + 1] == "nemochonk"


def test_nemochonk_flash_configs_resolve_without_local_checkpoint(tmp_path: Path, monkeypatch):
    # Placement export reads example configs directly, without the gate matrix's family tag.
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "namespace"))
    for size in ("min", "max"):
        config = ROOT / f"examples/configs/nemochonk-flash-mxfp4-{size}.config"
        result = _run_cli("--config", str(config))
        assert result.returncode == 0, result.stderr
        scopes = dict(line.split("=", 1) for line in result.stdout.splitlines())
        assert scopes["CUTEAFD_WIP_PROGRAM_FAMILY"] == "nemochonk"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
        assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
        assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "nemochonk_flash=2"
