"""Coordinator release-export memory cap and derived job budget tests.

CPU-only: no Docker daemon, SSH host, GPU, or hardware lock is contacted.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

REPO = Path(__file__).resolve().parents[2]
LIB_SH = REPO / "scripts" / "build" / "release-export-memory.sh"
LIB_PY = REPO / "scripts" / "build" / "release-export-memory.py"
BUILD = REPO / "build.sh"
RELEASE_ARTIFACTS = REPO / "scripts" / "build" / "build-release-artifacts.sh"
DOCS_OPTIONS = REPO / "docs" / "options.md"


def _load_py_module():
    spec = importlib.util.spec_from_file_location("release_export_memory", LIB_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_py_module()


def run_sh(body: str, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    script = f"set -euo pipefail\nsource {LIB_SH}\n{body}"
    env = {
        k: v
        for k, v in minimal_env().items()
        if k not in ("CUTEAFD_EXPORT_MEMORY", "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS", "CUTEAFD_EXPORT_JOBS")
    }
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env)


def _write_fake_config(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
                "MODEL_REVISION=dba1be0a40aa45a94ad051997016db3960a90277",
                "COORDINATOR_DOCKER_DEV=cuteafd-coordinator-dev",
                "COORDINATOR_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-coordinator:v0.0.0-test",
                "SPARK_EXPERT_DOCKER_DEV=cuteafd-spark-expert-dev",
                "SPARK_EXPERT_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-spark-expert:v0.0.0-test",
                "SPARK_0_HOST=ostrich",
                "SPARK_1_HOST=dodo",
                "SPARK_2_HOST=emu",
                "SPARK_3_HOST=kiwi",
                "SPARK_0_LANE_A=10.55.0.1",
                "SPARK_1_LANE_A=10.55.0.2",
                "SPARK_2_LANE_A=10.55.0.3",
                "SPARK_3_LANE_A=10.55.0.4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_dry_run_stubs(bin_dir: Path, marker: Path) -> None:
    """Stub external tools that build.sh checks with `command -v` but must not invoke."""
    for tool in ("docker", "ssh", "rsync", "peerswarm"):
        stub = bin_dir / tool
        stub.write_text(
            f"#!/bin/sh\necho \"{tool} $*\" >> \"{marker}\"\nexit 99\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)


@pytest.mark.parametrize(
    ("raw", "expected_bytes"),
    [
        ("10.5g", 10752 * 1024 * 1024),
        ("10.5G", 10752 * 1024 * 1024),
        ("10752m", 10752 * 1024 * 1024),
        ("10752M", 10752 * 1024 * 1024),
        ("11010048k", 10752 * 1024 * 1024),
        ("11010048K", 10752 * 1024 * 1024),
        ("11274289152", 10752 * 1024 * 1024),
        ("11274289152b", 10752 * 1024 * 1024),
        ("11274289152B", 10752 * 1024 * 1024),
        ("16g", 16 * 1024**3),
        ("16G", 16 * 1024**3),
        ("16384m", 16 * 1024**3),
        ("16.25g", 16640 * 1024**2),
        # Large values well above 2 GiB (2^31 - 1) and 4 TiB must not overflow like awk %d.
        ("64g", 64 * 1024**3),
        ("4096g", 4096 * 1024**3),
        ("1t", 1024**4),
        ("2T", 2 * 1024**4),
    ],
)
def test_valid_sizes_parse_and_canonicalize_to_exact_bytes(raw: str, expected_bytes: int):
    assert MOD.parse_memory_cap(raw) == expected_bytes
    res_bytes = run_sh(f"release_export_memory_bytes {raw}")
    assert res_bytes.returncode == 0, res_bytes.stderr
    assert res_bytes.stdout.strip() == str(expected_bytes)
    res_flags = run_sh(f"release_export_memory_flags {raw}")
    assert res_flags.returncode == 0, res_flags.stderr
    assert res_flags.stdout.splitlines() == [
        "--memory",
        str(expected_bytes),
        "--memory-swap",
        str(expected_bytes),
    ]


def test_memory_flags_and_validate_are_noop_when_unset():
    assert run_sh('release_export_memory_validate ""').returncode == 0
    res = run_sh('release_export_memory_flags ""')
    assert res.returncode == 0, res.stderr
    assert res.stdout == ""


@pytest.mark.parametrize(
    "bad",
    [
        "8x",
        "0g",
        "0",
        "0.0g",
        "016g",
        "g",
        "-16g",
        "+16g",
        "16gb",
        "16GiB",
        "16.g",
        ".5g",
        "10.5",
        "10.5b",
        "10.5B",
        "16g ",
        " 16g",
        "16g\n",
        "1e10",
        "1.2.3g",
        "10.1234567890123g",
        "16g;echo hi",
    ],
)
def test_malformed_sizes_are_refused(bad: str):
    with pytest.raises(ValueError):
        MOD.parse_memory_cap(bad)
    result = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{LIB_SH}"; release_export_memory_validate "$1"', "_", bad],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 2, (bad, result.stdout, result.stderr)
    assert "CUTEAFD_EXPORT_MEMORY" in result.stderr


@pytest.mark.parametrize(
    "huge",
    [
        str(1 << 63),
        "10000000000g",
        "9000000000t",
        "99999999999999999999999999g",
    ],
)
def test_overflow_sizes_are_refused_without_wrapping(huge: str):
    with pytest.raises(ValueError, match="exceeds maximum supported byte size"):
        MOD.parse_memory_cap(huge)
    res = run_sh(f"release_export_memory_validate {huge}")
    assert res.returncode == 2, huge
    assert "exceeds maximum supported byte size" in res.stderr


@pytest.mark.parametrize(
    "small",
    ["8g", "10g", "10G", "10240m", "10751m", "10.49g", "11010047k", str(10752 * 1024 * 1024 - 1)],
)
def test_size_below_minimum_floor_is_refused(small: str):
    res = run_sh(f"release_export_memory_validate {small}")
    assert res.returncode == 2, small
    assert "CUTEAFD_EXPORT_MEMORY must be at least 10.5g" in res.stderr, small
    assert "the largest crate needs ~9.9 GiB plus 0.4 GiB base" in res.stderr, small


@pytest.mark.parametrize(
    ("size", "expected_cargo", "expected_cmake", "expected_export"),
    [
        ("10.5g", 1, 1, 1),
        ("11g", 1, 1, 1),
        ("12g", 1, 1, 1),
        ("14g", 2, 2, 2),
        ("16g", 3, 2, 2),
        ("16G", 3, 2, 2),
        ("16384m", 3, 2, 2),
        ("24g", 7, 2, 2),
        ("32g", 11, 3, 3),
        ("64g", 27, 4, 4),
    ],
)
def test_derived_per_phase_jobs_and_bounded_native_product(
    size: str, expected_cargo: int, expected_cmake: int, expected_export: int
):
    plan = MOD.plan_budget(size, cpus=64, memory_ceiling_bytes=128 * 1024**3)
    assert plan.derived_cargo_jobs == expected_cargo
    assert plan.derived_cmake_jobs == expected_cmake
    assert plan.derived_export_jobs == expected_export
    assert plan.effective_cargo_jobs == expected_cargo
    assert plan.effective_cmake_jobs == expected_cmake
    assert plan.effective_export_jobs == expected_export
    native_slots = max(1, (plan.budget_mib - MOD.BASE_MIB) // MOD.EXPORT_WORKER_MIB)
    assert plan.derived_cmake_jobs * plan.derived_export_jobs <= native_slots


def test_derived_budgets_are_monotonically_non_decreasing():
    prev = (0, 0, 0)
    for gib in ("10.5g", "11g", "12g", "14g", "16g", "20g", "24g", "32g", "48g", "64g", "128g"):
        plan = MOD.plan_budget(gib, cpus=128, memory_ceiling_bytes=256 * 1024**3)
        cur = (plan.derived_cargo_jobs, plan.derived_cmake_jobs, plan.derived_export_jobs)
        assert all(c >= p for c, p in zip(cur, prev)), (gib, prev, cur)
        prev = cur


def test_explicit_native_and_export_limits_take_min_never_widen():
    # Tighter explicit limits are preserved.
    tight = MOD.plan_budget(
        "32g",
        explicit_native_jobs="1",
        explicit_export_jobs="1",
        cpus=64,
        memory_ceiling_bytes=128 * 1024**3,
    )
    assert tight.derived_cargo_jobs == 11
    assert tight.derived_cmake_jobs == 3
    assert tight.derived_export_jobs == 3
    assert tight.effective_cmake_jobs == 1
    assert tight.effective_export_jobs == 1

    # Looser explicit limits are clamped down to derived cap.
    loose = MOD.plan_budget(
        "16g",
        explicit_native_jobs="8",
        explicit_export_jobs="16",
        cpus=64,
        memory_ceiling_bytes=128 * 1024**3,
    )
    assert loose.effective_cmake_jobs == 2
    assert loose.effective_export_jobs == 2

    # Invalid explicit export jobs fail closed when capped.
    for bad in ("0", "-1", "abc"):
        with pytest.raises(ValueError, match="CUTEAFD_EXPORT_JOBS must be a positive integer"):
            MOD.plan_budget("16g", explicit_export_jobs=bad, cpus=64, memory_ceiling_bytes=128 * 1024**3)


def test_cpu_affinity_and_cgroup_fixtures_bound_job_plan(tmp_path: Path):
    # cgroup v2 cpu.max = 2 CPUs + memory.max = 14 GiB.
    cg_root = tmp_path / "cg2"
    leaf = cg_root / "slice.scope"
    leaf.mkdir(parents=True)
    (leaf / "cpu.max").write_text("200000 100000\n", encoding="utf-8")
    (leaf / "memory.max").write_text(f"{14 * 1024**3}\n", encoding="utf-8")
    membership = tmp_path / "cgroup2"
    membership.write_text("0::/slice.scope\n", encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemTotal:       {64 * 1024 * 1024} kB\n", encoding="utf-8")

    assert MOD.detect_available_cpus(affinity_count=64, membership=membership, cgroup_root=cg_root) == 2
    assert MOD.detect_memory_ceiling_bytes(meminfo=meminfo, membership=membership, cgroup_root=cg_root) == 14 * 1024**3

    # 32g requested inside a 14g / 2-CPU cgroup clamps budget to 14g and CPUs to 2.
    plan = MOD.plan_budget("32g", meminfo=meminfo, membership=membership, cgroup_root=cg_root)
    assert plan.cap_bytes == 32 * 1024**3
    assert plan.budget_mib == 14 * 1024
    assert plan.available_cpus <= 2
    assert plan.effective_cargo_jobs <= 2
    assert plan.effective_cmake_jobs <= 2
    assert plan.effective_export_jobs <= 2

    # Fractional cgroup CPU quota (<1 CPU) clamps to 1, never 0.
    (leaf / "cpu.max").write_text("50000 100000\n", encoding="utf-8")
    assert MOD.detect_available_cpus(affinity_count=64, membership=membership, cgroup_root=cg_root) == 1

    # Malformed cgroup files fall back conservatively (1 CPU, MIN_CAP_BYTES floor).
    (leaf / "cpu.max").write_text("corrupt\n", encoding="utf-8")
    (leaf / "memory.max").write_text("not-a-number\n", encoding="utf-8")
    assert MOD.detect_available_cpus(affinity_count=64, membership=membership, cgroup_root=cg_root) == 1
    assert MOD.detect_memory_ceiling_bytes(meminfo=meminfo, membership=membership, cgroup_root=cg_root) == MOD.MIN_CAP_BYTES
    bad_plan = MOD.plan_budget("32g", meminfo=meminfo, membership=membership, cgroup_root=cg_root)
    assert (bad_plan.effective_cargo_jobs, bad_plan.effective_cmake_jobs, bad_plan.effective_export_jobs) == (1, 1, 1)

    # cgroup v1 cpu + memory limits.
    cg1_root = tmp_path / "cg1"
    (cg1_root / "cpu/job").mkdir(parents=True)
    (cg1_root / "cpu/job/cpu.cfs_quota_us").write_text("300000\n", encoding="utf-8")
    (cg1_root / "cpu/job/cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    (cg1_root / "memory/job").mkdir(parents=True)
    (cg1_root / "memory/job/memory.limit_in_bytes").write_text(f"{12 * 1024**3}\n", encoding="utf-8")
    membership1 = tmp_path / "cgroup1"
    membership1.write_text("2:cpu,cpuacct:/job\n4:memory:/job\n", encoding="utf-8")
    assert MOD.detect_available_cpus(affinity_count=64, membership=membership1, cgroup_root=cg1_root) == 3
    assert MOD.detect_memory_ceiling_bytes(meminfo=meminfo, membership=membership1, cgroup_root=cg1_root) == 12 * 1024**3

    # Very small cgroup memory ceiling (< 10.5 GiB) still clamps jobs cleanly to 1 (never <= 0).
    (cg1_root / "memory/job/memory.limit_in_bytes").write_text(f"{6 * 1024**3}\n", encoding="utf-8")
    tiny_plan = MOD.plan_budget("16g", meminfo=meminfo, membership=membership1, cgroup_root=cg1_root)
    assert (tiny_plan.effective_cargo_jobs, tiny_plan.effective_cmake_jobs, tiny_plan.effective_export_jobs) == (1, 1, 1)


def _render_coordinator_argv(
    build_text: str,
    *,
    export_memory: str | None = None,
    native_build_jobs: str = "",
    export_jobs: str = "",
) -> list[str]:
    """Execute build.sh's real budget resolution and coordinator docker run argv."""
    lines = build_text.splitlines()
    budget_start = next(i for i, line in enumerate(lines) if line.strip() == "# release-build-budget:start")
    budget_end = next(i for i, line in enumerate(lines) if line.strip() == "# release-build-budget:end")
    budget_block = "\n".join(lines[budget_start : budget_end + 1])

    docker_start = next(
        i for i, line in enumerate(lines) if 'timeout --foreground "$export_timeout" docker run --rm --name "$coordinator_export_container"' in line
    )
    docker_end = next(i for i in range(docker_start, len(lines)) if "coordinator_export_status=$?" in lines[i])
    docker_block = "\n".join(lines[docker_start : docker_end + 1])

    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp) / "docker"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
        stub.chmod(0o755)
        script = f"""set -euo pipefail
release_die() {{ echo "$*" >&2; exit 2; }}
native_build_jobs="${{CUTEAFD_RELEASE_NATIVE_BUILD_JOBS:-}}"
export_timeout=7200
coordinator_export_container=fixture-coordinator
release_build_user_args=(--user 1000:1000)
compiler_cache_args=(--mount type=bind,src=/cache,dst=/cache)
export_cache_args=(--mount type=bind,src=/export-cache,dst=/export-cache)
release_build_root_args=()
release_source_dir=/src
artifact_dir=/out
COORDINATOR_DOCKER_DEV=fixture-dev:tag
bf16_families=
audio_aot=ON
coordinator_experts=
source "{LIB_SH}"
{budget_block}
coordinator_export_status=0
{docker_block}
"""
        env = {
            k: v
            for k, v in minimal_env().items()
            if k not in ("CUTEAFD_EXPORT_MEMORY", "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS", "CUTEAFD_EXPORT_JOBS")
        }
        env["PATH"] = f"{tmp}:" + os.environ["PATH"]
        if export_memory is not None:
            env["CUTEAFD_EXPORT_MEMORY"] = export_memory
        if native_build_jobs:
            env["CUTEAFD_RELEASE_NATIVE_BUILD_JOBS"] = native_build_jobs
        if export_jobs:
            env["CUTEAFD_EXPORT_JOBS"] = export_jobs
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env)
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()


def _render_uncapped_baseline_argv(build_text: str, *, native_build_jobs: str = "") -> list[str]:
    """Render the exact pre-feature argv (no cap arrays, raw native_build_env_args)."""
    lines = build_text.splitlines()
    docker_start = next(
        i for i, line in enumerate(lines) if 'timeout --foreground "$export_timeout" docker run --rm --name "$coordinator_export_container"' in line
    )
    docker_end = next(i for i in range(docker_start, len(lines)) if "coordinator_export_status=$?" in lines[i])
    stripped = []
    for line in lines[docker_start : docker_end + 1]:
        if "release_export_memory_args[@]" in line or "release_export_jobs_env_args[@]" in line:
            continue
        stripped.append(line.replace("coordinator_native_build_env_args", "native_build_env_args"))
    docker_block = "\n".join(stripped)

    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp) / "docker"
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
        stub.chmod(0o755)
        script = f"""set -euo pipefail
native_build_jobs="${{CUTEAFD_RELEASE_NATIVE_BUILD_JOBS:-}}"
native_build_env_args=()
[[ -z "$native_build_jobs" ]] || native_build_env_args=(-e "CMAKE_BUILD_PARALLEL_LEVEL=$native_build_jobs")
export_timeout=7200
coordinator_export_container=fixture-coordinator
release_build_user_args=(--user 1000:1000)
compiler_cache_args=(--mount type=bind,src=/cache,dst=/cache)
export_cache_args=(--mount type=bind,src=/export-cache,dst=/export-cache)
release_build_root_args=()
release_source_dir=/src
artifact_dir=/out
COORDINATOR_DOCKER_DEV=fixture-dev:tag
bf16_families=
audio_aot=ON
coordinator_experts=
coordinator_export_status=0
{docker_block}
"""
        env = {
            k: v
            for k, v in minimal_env().items()
            if k not in ("CUTEAFD_EXPORT_MEMORY", "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS", "CUTEAFD_EXPORT_JOBS")
        }
        env["PATH"] = f"{tmp}:" + os.environ["PATH"]
        if native_build_jobs:
            env["CUTEAFD_RELEASE_NATIVE_BUILD_JOBS"] = native_build_jobs
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env)
        assert result.returncode == 0, result.stderr
        return result.stdout.splitlines()


@pytest.mark.parametrize("export_memory", [None, ""])
@pytest.mark.parametrize("native_jobs", ["", "1", "4"])
def test_unset_cap_keeps_coordinator_argv_byte_identical(export_memory: str | None, native_jobs: str):
    text = BUILD.read_text(encoding="utf-8")
    baseline = _render_uncapped_baseline_argv(text, native_build_jobs=native_jobs)
    actual = _render_coordinator_argv(text, export_memory=export_memory, native_build_jobs=native_jobs)
    assert actual == baseline
    assert "--memory" not in actual
    assert "--memory-swap" not in actual
    assert not any(tok.startswith("CARGO_BUILD_JOBS=") for tok in actual)
    assert not any(tok.startswith("CUTEAFD_EXPORT_JOBS=") for tok in actual)
    assert not any(tok.startswith("CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=") for tok in actual)


def test_capped_coordinator_argv_deduplicates_cmake_and_respects_explicit_limits():
    text = BUILD.read_text(encoding="utf-8")
    expected_plan = MOD.plan_budget("16G")
    unset = _render_coordinator_argv(text)
    capped = _render_coordinator_argv(text, export_memory="16G")

    cap_bytes = str(16 * 1024**3)
    for flag in ("--memory", "--memory-swap"):
        idx = capped.index(flag)
        assert capped[idx + 1] == cap_bytes

    cmake_entries = [tok for tok in capped if tok.startswith("CMAKE_BUILD_PARALLEL_LEVEL=")]
    assert cmake_entries == [f"CMAKE_BUILD_PARALLEL_LEVEL={expected_plan.effective_cmake_jobs}"]
    assert f"CARGO_BUILD_JOBS={expected_plan.effective_cargo_jobs}" in capped
    assert f"CUTEAFD_EXPORT_JOBS={expected_plan.effective_export_jobs}" in capped
    assert "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1" in capped

    # Stripping the exact expected cap/job pairs restores the uncapped argv verbatim.
    rest = list(capped)
    for pair in (
        ["--memory", cap_bytes],
        ["--memory-swap", cap_bytes],
        ["-e", f"CMAKE_BUILD_PARALLEL_LEVEL={expected_plan.effective_cmake_jobs}"],
        ["-e", f"CARGO_BUILD_JOBS={expected_plan.effective_cargo_jobs}"],
        ["-e", f"CUTEAFD_EXPORT_JOBS={expected_plan.effective_export_jobs}"],
        ["-e", "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1"],
    ):
        idx = next(j for j in range(len(rest) - 1) if rest[j : j + 2] == pair)
        del rest[idx : idx + 2]
    assert rest == unset

    # Explicit tighter limits (CUTEAFD_RELEASE_NATIVE_BUILD_JOBS=1, CUTEAFD_EXPORT_JOBS=1)
    # must emit ONE CMAKE_BUILD_PARALLEL_LEVEL=1 and ONE CUTEAFD_EXPORT_JOBS=1 (never widened).
    tight = _render_coordinator_argv(
        text, export_memory="16g", native_build_jobs="1", export_jobs="1"
    )
    assert [t for t in tight if t.startswith("CMAKE_BUILD_PARALLEL_LEVEL=")] == ["CMAKE_BUILD_PARALLEL_LEVEL=1"]
    assert [t for t in tight if t.startswith("CUTEAFD_EXPORT_JOBS=")] == ["CUTEAFD_EXPORT_JOBS=1"]

    # Explicit looser limits are capped down to the derived limits with a single key each.
    loose = _render_coordinator_argv(
        text, export_memory="16g", native_build_jobs="64", export_jobs="64"
    )
    assert [t for t in loose if t.startswith("CMAKE_BUILD_PARALLEL_LEVEL=")] == [
        f"CMAKE_BUILD_PARALLEL_LEVEL={expected_plan.derived_cmake_jobs}"
    ]
    assert [t for t in loose if t.startswith("CUTEAFD_EXPORT_JOBS=")] == [
        f"CUTEAFD_EXPORT_JOBS={expected_plan.derived_export_jobs}"
    ]


def test_spark_leg_is_completely_untouched_by_export_memory():
    text = BUILD.read_text(encoding="utf-8")
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if "build_spark_release_leg()" in line)
    end = next(i for i in range(start, len(lines)) if "spark_export_status=$?" in lines[i])
    spark_block = "\n".join(lines[start : end + 1])
    assert "--memory" not in spark_block
    assert "release_export_memory" not in spark_block
    assert "release_export_jobs" not in spark_block
    assert "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA" not in spark_block
    assert "CUTEAFD_EXPORT_JOBS" not in spark_block
    assert "${native_build_jobs:-__legacy__}" in spark_block
    assert "${native_build_env_args[@]+\"${native_build_env_args[@]}\"}" in spark_block


def test_build_sh_dry_run_validates_early_and_reports_plan(tmp_path: Path):
    config = tmp_path / "cuteafd.config"
    _write_fake_config(config)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "external_calls.log"
    _write_dry_run_stubs(bin_dir, marker)

    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    base_env = {
        k: v
        for k, v in minimal_env().items()
        if k not in ("CUTEAFD_EXPORT_MEMORY", "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS", "CUTEAFD_EXPORT_JOBS",
                     "HF_HOME", "CUTEAFD_NAMESPACE_ROOT")
    }
    base_env["PATH"] = f"{bin_dir}:{os.environ['PATH']}"
    base_env["HF_HOME"] = str(empty_hf)
    base_env["CUTEAFD_NAMESPACE_ROOT"] = str(empty_ns)
    base_env["HF_HUB_OFFLINE"] = "1"

    # 1. Invalid / sub-floor / overflow caps fail BEFORE dry-run passes and touch no external tool.
    # Exercise default full scope on the first bad cap and narrow scope on the rest (same early validation path).
    for idx, bad in enumerate(("8g", "10g", "0g", "8x", "10000000000g")):
        scope_args = [] if idx == 0 else ["--scope", "lfm3-1.7b-nvfp4-min"]
        res = subprocess.run(
            ["bash", str(BUILD), "--config", str(config), *scope_args, "--dry-run"],
            capture_output=True,
            text=True,
            timeout=60,
            env={**base_env, "CUTEAFD_EXPORT_MEMORY": bad},
        )
        assert res.returncode == 2, (bad, res.stdout, res.stderr)
        assert "CUTEAFD_EXPORT_MEMORY" in res.stderr, (bad, res.stderr)
        assert "Build dry-run passed" not in res.stdout
        assert not marker.exists(), f"external command invoked before validation: {marker.read_text()}"

    # 1b. Invalid CUTEAFD_EXPORT_JOBS fails closed before dry-run when capped.
    bad_exp = subprocess.run(
        ["bash", str(BUILD), "--config", str(config), "--scope", "lfm3-1.7b-nvfp4-min", "--dry-run"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**base_env, "CUTEAFD_EXPORT_MEMORY": "16g", "CUTEAFD_EXPORT_JOBS": "0"},
    )
    assert bad_exp.returncode == 2, (bad_exp.stdout, bad_exp.stderr)
    assert "CUTEAFD_EXPORT_JOBS must be a positive integer" in bad_exp.stderr
    assert "Build dry-run passed" not in bad_exp.stdout
    assert not marker.exists()

    # 2. Unset cap passes dry-run with no cap banner (and does not inspect CUTEAFD_EXPORT_JOBS).
    unset = subprocess.run(
        ["bash", str(BUILD), "--config", str(config), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=60,
        env=base_env,
    )
    assert unset.returncode == 0, unset.stderr
    assert "Build dry-run passed" in unset.stdout
    assert "coordinator export memory cap:" not in unset.stdout
    assert not marker.exists()

    # 3. Valid cap reports canonical bytes and per-phase job plan in dry-run.
    capped = subprocess.run(
        ["bash", str(BUILD), "--config", str(config), "--dry-run"],
        capture_output=True,
        text=True,
        timeout=60,
        env={
            **base_env,
            "CUTEAFD_EXPORT_MEMORY": "16G",
            "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS": "1",
            "CUTEAFD_EXPORT_JOBS": "1",
        },
    )
    assert capped.returncode == 0, capped.stderr
    assert "Build dry-run passed" in capped.stdout
    assert f"coordinator export memory cap: {16 * 1024**3} bytes" in capped.stdout
    assert "host ISAs serialized" in capped.stdout
    assert "cmake=1, export_jobs=1" in capped.stdout
    assert not marker.exists()

    # 4. --help still succeeds even if CUTEAFD_EXPORT_MEMORY is invalid.
    help_res = subprocess.run(
        ["bash", str(BUILD), "--help"],
        capture_output=True,
        text=True,
        timeout=60,
        env={**base_env, "CUTEAFD_EXPORT_MEMORY": "bogus"},
    )
    assert help_res.returncode == 0, help_res.stderr
    assert "CUTEAFD_EXPORT_MEMORY" in help_res.stdout
    assert not marker.exists()


@pytest.mark.parametrize("serialize", [None, "0", "1"])
def test_dual_isa_cargo_loop_serializes_only_when_capped(tmp_path: Path, serialize: str | None):
    """Run the real build-release-artifacts.sh host-ISA Cargo loop against a fake cargo."""
    text = RELEASE_ARTIFACTS.read_text(encoding="utf-8")
    start = text.index("host_isa_jobs=()")
    end = text.index("\n# Release images serve the native V4.1 path.", start)
    loop_block = text[start:end]

    shims = tmp_path / "shims"
    shims.mkdir()
    events = tmp_path / "events.log"
    active_dir = tmp_path / "active"
    active_dir.mkdir()
    max_active_file = tmp_path / "max_active"
    max_active_file.write_text("0\n", encoding="utf-8")

    # Fake cargo records start/end, exact target dir, RUSTFLAGS, and CARGO_BUILD_JOBS,
    # and measures peak simultaneous invocations with flock-protected counter updates.
    fake_cargo = shims / "cargo"
    fake_cargo.write_text(
        f"""#!/usr/bin/env python3
import fcntl, os, sys, time
from pathlib import Path

lock_path = Path("{tmp_path}/cargo.lock")
active_dir = Path("{active_dir}")
max_file = Path("{max_active_file}")
events = Path("{events}")
my_file = active_dir / str(os.getpid())

with lock_path.open("a+") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    my_file.write_text(os.environ.get("CARGO_TARGET_DIR", ""))
    cur = len(list(active_dir.iterdir()))
    prev = int(max_file.read_text().strip())
    if cur > prev:
        max_file.write_text(f"{{cur}}\\n")
    with events.open("a") as ev:
        ev.write(f"START|{{os.environ.get('CARGO_TARGET_DIR','')}}|{{os.environ.get('RUSTFLAGS','')}}|{{os.environ.get('CARGO_BUILD_JOBS','')}}\\n")

time.sleep(0.25)

with lock_path.open("a+") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    my_file.unlink(missing_ok=True)
    with events.open("a") as ev:
        ev.write(f"END|{{os.environ.get('CARGO_TARGET_DIR','')}}\\n")
""",
        encoding="utf-8",
    )
    fake_cargo.chmod(0o755)

    script = f"""set -euo pipefail
uname() {{ printf 'x86_64\\n'; }}
source "{REPO / 'scripts/build/host-isa.sh'}"
host_isa_text="$(cuteafd_host_isa_list release "")"
mapfile -t host_isas <<<"$host_isa_text"
cargo_target_dir="{tmp_path}/target"
build_root="{tmp_path}/build"
cargo_feature_args=()
{loop_block}
"""
    env = {k: v for k, v in minimal_env().items() if k != "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA"}
    env["PATH"] = f"{shims}:{os.environ['PATH']}"
    env["CARGO_BUILD_JOBS"] = "3"
    if serialize is not None:
        env["CUTEAFD_RELEASE_SERIALIZE_HOST_ISA"] = serialize

    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60, env=env)
    assert result.returncode == 0, result.stderr

    lines = events.read_text(encoding="utf-8").splitlines()
    starts = [line.split("|") for line in lines if line.startswith("START|")]
    assert len(starts) == 2
    target_dirs = {s[1] for s in starts}
    assert target_dirs == {f"{tmp_path}/target-x86-64-v2", f"{tmp_path}/target-x86-64-v4"}
    assert {s[2] for s in starts} == {"-C target-cpu=x86-64-v2", "-C target-cpu=x86-64-v4"}
    assert all(s[3] == "3" for s in starts)

    max_active = int(max_active_file.read_text(encoding="utf-8").strip())
    if serialize == "1":
        assert max_active == 1, f"expected strictly serialized ISAs under cap, got {max_active}: {lines}"
        assert lines[0].startswith(f"START|{tmp_path}/target-x86-64-v2|")
        assert lines[1] == f"END|{tmp_path}/target-x86-64-v2"
        assert lines[2].startswith(f"START|{tmp_path}/target-x86-64-v4|")
        assert lines[3] == f"END|{tmp_path}/target-x86-64-v4"
    else:
        assert max_active == 2, f"expected parallel ISAs when uncapped, got {max_active}: {lines}"


def test_release_artifacts_rejects_invalid_serialize_flag_and_scopes_slot_dir():
    text = RELEASE_ARTIFACTS.read_text(encoding="utf-8")
    # Invalid CUTEAFD_RELEASE_SERIALIZE_HOST_ISA fails closed.
    check_line = next(line for line in text.splitlines() if "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA must be 0 or 1" in line)
    res = subprocess.run(
        ["bash", "-c", check_line],
        capture_output=True,
        text=True,
        env={**minimal_env(), "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA": "2"},
    )
    assert res.returncode == 2
    assert "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA must be 0 or 1" in res.stderr

    # Per-build CUTEAFD_EXPORT_SLOT_DIR is configured ONLY when CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1.
    start = text.index('if [[ "${CUTEAFD_RELEASE_SERIALIZE_HOST_ISA:-0}" == 1 ]]; then\n  # Under a capped')
    end = text.index("\nfi", start) + 3
    slot_block = text[start:end]

    uncapped = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; build_root=/tmp/fake-root; unset CUTEAFD_EXPORT_SLOT_DIR CUTEAFD_RELEASE_SERIALIZE_HOST_ISA; {slot_block}; printf "<%s>" "${{CUTEAFD_EXPORT_SLOT_DIR:-}}"'],
        capture_output=True,
        text=True,
    )
    assert uncapped.returncode == 0, uncapped.stderr
    assert uncapped.stdout == "<>"

    with tempfile.TemporaryDirectory() as tmp:
        capped = subprocess.run(
            ["bash", "-c", f'set -euo pipefail; build_root="{tmp}"; unset CUTEAFD_EXPORT_SLOT_DIR; export CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1; {slot_block}; printf "<%s>" "${{CUTEAFD_EXPORT_SLOT_DIR:-}}"'],
            capture_output=True,
            text=True,
        )
        assert capped.returncode == 0, capped.stderr
        assert capped.stdout == f"<{tmp}/cache/export-slots>"
        assert (Path(tmp) / "cache/export-slots").is_dir()


def test_local_export_slots_bound_aggregate_multi_package_workers_and_keep_host_slots(tmp_path: Path):
    """Exercise unmodified python/tools/lib/_export_jobs.py across multiple concurrent packages."""
    local_slots = tmp_path / "build-export-slots"
    host_slots = tmp_path / "host-export-slots"
    active_dir = tmp_path / "active"
    active_dir.mkdir()
    max_file = tmp_path / "max_active"
    max_file.write_text("0\n", encoding="utf-8")
    lock_path = tmp_path / "stats.lock"

    worker_code = f"""
import fcntl, os, sys, time
from pathlib import Path
sys.path.insert(0, "{REPO / 'python/tools/lib'}")
import _export_jobs

assert _export_jobs.export_jobs() == 2
assert _export_jobs.host_worker_cap() == 64

lock_path = Path("{lock_path}")
active_dir = Path("{active_dir}")
max_file = Path("{max_file}")
my_file = active_dir / str(os.getpid())

with _export_jobs.export_slot():
    with lock_path.open("a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        my_file.write_text("1")
        cur = len(list(active_dir.iterdir()))
        if cur > int(max_file.read_text().strip()):
            max_file.write_text(f"{{cur}}\\n")
    time.sleep(0.2)
    with lock_path.open("a+") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        my_file.unlink(missing_ok=True)
"""
    env = {
        **minimal_env(),
        "CUTEAFD_EXPORT_JOBS": "2",
        "CUTEAFD_EXPORT_SLOT_DIR": str(local_slots),
        "CUTEAFD_EXPORT_HOST_SLOT_DIR": str(host_slots),
        "CUTEAFD_EXPORT_HOST_WORKERS": "64",
    }
    # Simulate 6 concurrent workers launched by multiple Ninja package builds.
    procs = [subprocess.Popen([sys.executable, "-c", worker_code], env=env) for _ in range(6)]
    for proc in procs:
        assert proc.wait(timeout=30) == 0
    # Aggregate active concurrency across all concurrent packages never exceeds CUTEAFD_EXPORT_JOBS=2,
    # even though host_worker_cap() == 64!
    assert int(max_file.read_text(encoding="utf-8").strip()) <= 2
    assert (local_slots / "0.lock").exists()
    assert (host_slots / "0.lock").exists()

    # Verify host-wide slot admission is still enforced: holding the only host slot blocks a worker.
    host_only = tmp_path / "host-single"
    host_only.mkdir()
    import fcntl

    with (host_only / "0.lock").open("a") as held:
        fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        probe_env = {
            **minimal_env(),
            "CUTEAFD_EXPORT_JOBS": "2",
            "CUTEAFD_EXPORT_SLOT_DIR": str(tmp_path / "local-free"),
            "CUTEAFD_EXPORT_HOST_SLOT_DIR": str(host_only),
            "CUTEAFD_EXPORT_HOST_WORKERS": "1",
        }
        acquired = tmp_path / "acquired"
        proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                f'import sys; from pathlib import Path; sys.path.insert(0, "{REPO / "python/tools/lib"}"); '
                f'import _export_jobs\nwith _export_jobs.export_slot(): Path("{acquired}").write_text("ok")',
            ],
            env=probe_env,
        )
        time.sleep(0.35)
        assert not acquired.exists(), "worker bypassed host-wide export slot!"
        fcntl.flock(held, fcntl.LOCK_UN)
    assert proc.wait(timeout=30) == 0
    assert acquired.read_text(encoding="utf-8") == "ok"


def test_docs_and_zero_placement_sources_overlap():
    doc = DOCS_OPTIONS.read_text(encoding="utf-8")
    assert "`CUTEAFD_EXPORT_MEMORY`" in doc
    assert "not a host RAM" in doc and "OOM guarantee" in doc
    assert "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS" in doc
    assert "CUTEAFD_EXPORT_JOBS" in doc

    placement = json.loads((REPO / "scripts/build/placement-sources.json").read_text(encoding="utf-8"))
    tracked = set(placement["compiled"]["all"]) | set(placement["compiled"]["v4"]) | set(
        placement["selection"]["all"]["files"]
    ) | set(placement["selection"]["v4"]["files"])
    for rel in (
        "build.sh",
        "scripts/build/release-export-memory.py",
        "scripts/build/release-export-memory.sh",
        "scripts/build/build-release-artifacts.sh",
        "docs/options.md",
        "scripts/tests/test_release_export_memory.py",
    ):
        assert rel not in tracked, f"{rel} unexpectedly overlaps placement-sources.json"
