"""PR 0 (#1719) regression tests for GB10 concurrency fixes:
1. scripts/build/host-isa.sh: cuteafd_build_parallelism clamps explicit caller jobs to [1, cores].
2. scripts/build/build-cache-plan.py: omits CUTEAFD_EXPORT_HOST_WORKERS by default so
   _export_jobs.host_worker_cap() governs dynamically, while forwarding explicit overrides.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HOST_ISA = ROOT / "scripts/build/host-isa.sh"
CACHE_PLAN = ROOT / "scripts/build/build-cache-plan.py"


def _run_host_isa(body: str, *, arch: str = "aarch64", env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    script = (
        "set -euo pipefail\n"
        f'uname() {{ printf "%s\\n" {arch}; }}\n'
        f'source {str(HOST_ISA)!r}\n'
        "cuteafd_performance_cores() { echo 10; }\n"
        f"{body}\n"
    )
    return subprocess.run(
        ["bash", "-c", script],
        env={**minimal_env(), **(env or {})},
        capture_output=True,
        text=True,
        timeout=15,
    )


@pytest.mark.parametrize(
    "cmake_in,cargo_in,expected",
    [
        (None, None, "10 10"),
        ("", "", "10 10"),
        ("1", "2", "1 2"),
        ("1", None, "1 10"),
        (None, "4", "10 4"),
        ("10", "10", "10 10"),
        ("16", "999", "10 10"),
        ("0", "0", "1 1"),
        ("08", "03", "8 3"),
    ],
)
def test_host_isa_build_parallelism_clamps_explicit_values_and_defaults_to_cores(cmake_in, cargo_in, expected):
    env: dict[str, str] = {}
    unset_parts = []
    if cmake_in is None:
        unset_parts.append("CMAKE_BUILD_PARALLEL_LEVEL")
    else:
        env["CMAKE_BUILD_PARALLEL_LEVEL"] = cmake_in
    if cargo_in is None:
        unset_parts.append("CARGO_BUILD_JOBS")
    else:
        env["CARGO_BUILD_JOBS"] = cargo_in
    unset_cmd = f"unset {' '.join(unset_parts)}; " if unset_parts else ""
    res = _run_host_isa(
        f'{unset_cmd}cuteafd_build_parallelism; echo "$CMAKE_BUILD_PARALLEL_LEVEL $CARGO_BUILD_JOBS"',
        arch="aarch64",
        env=env,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == expected


def test_host_isa_build_parallelism_leaves_x86_64_unchanged():
    res = _run_host_isa(
        'cuteafd_build_parallelism; echo "$CMAKE_BUILD_PARALLEL_LEVEL $CARGO_BUILD_JOBS"',
        arch="x86_64",
        env={"CMAKE_BUILD_PARALLEL_LEVEL": "32", "CARGO_BUILD_JOBS": "24"},
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "32 24"


def _load_cache_plan():
    spec = importlib.util.spec_from_file_location("pr0_cache_plan", CACHE_PLAN)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_cache_plan_omits_export_host_workers_by_default_and_forwards_explicit_override(
    tmp_path, monkeypatch, capsys
):
    plan = _load_cache_plan()
    monkeypatch.setattr(plan, "nvme_cache", lambda path: None)
    monkeypatch.setattr(plan.filesystem, "check_path", lambda path: None)
    monkeypatch.setenv("CUTEAFD_CACHE_ROOT", str(tmp_path / "cache"))
    monkeypatch.setenv("CUTEAFD_BUILD_CACHES", "off")

    def render_env() -> dict[str, str]:
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "build-cache-plan.py",
                "--build-root", str(tmp_path / "build"),
                "--container-home", "/wip/home",
                "--toolchain", "deadbeef",
                "--arch", "aarch64",
            ],
        )
        assert plan.main() == 0
        args = capsys.readouterr().out.splitlines()
        return dict(args[i + 1].split("=", 1) for i, tok in enumerate(args) if tok == "-e")

    # 1. Unset -> omitted so _export_jobs.host_worker_cap() computes dynamically from RAM & cores.
    monkeypatch.delenv("CUTEAFD_EXPORT_HOST_WORKERS", raising=False)
    env_unset = render_env()
    assert env_unset["CUTEAFD_EXPORT_HOST_SLOT_DIR"] == "/export-slots"
    assert "CUTEAFD_EXPORT_HOST_WORKERS" not in env_unset

    # 2. Empty/whitespace -> also omitted.
    monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", "   ")
    env_empty = render_env()
    assert "CUTEAFD_EXPORT_HOST_WORKERS" not in env_empty

    # 3. Explicit positive caller override -> forwarded cleanly.
    monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", "6")
    env_explicit = render_env()
    assert env_explicit["CUTEAFD_EXPORT_HOST_WORKERS"] == "6"

    # 4. Invalid explicit values -> fail closed with ValueError.
    for bad in ("0", "-2", "abc"):
        monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", bad)
        with pytest.raises(ValueError, match="CUTEAFD_EXPORT_HOST_WORKERS"):
            render_env()
