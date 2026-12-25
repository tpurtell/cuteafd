"""Coordinator ./wip.sh memory cap, MemAvailable worker budget, and export-mem lock tests.

CPU-only and fully isolated: no live Docker daemon, SSH host, GPU, or live
PeerSwarm DB is contacted.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tomllib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

REPO = Path(__file__).resolve().parents[2]
HELPER_PY = REPO / "scripts" / "lib" / "wip_export_memory.py"
WIP_SH = REPO / "wip.sh"
PEERSWARM_TOML = REPO / "peerswarm.toml"
DOCS_OPTIONS = REPO / "docs" / "options.md"
GIB = 1024**3
MIB = 1024**2


def _load_helper():
    spec = importlib.util.spec_from_file_location("wip_export_memory", HELPER_PY)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_ps_resource():
    spec = importlib.util.spec_from_file_location(
        "peerswarm_resource", REPO / "scripts" / "hw" / "peerswarm_resource.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = _load_helper()


def _write_host_mem_fixtures(
    tmp_path: Path,
    *,
    total_gib: float = 183.0,
    avail_gib: float = 120.0,
    cgroup_limit_bytes: int | None = None,
    cgroup_current_bytes: int = 0,
    cgroup_inactive_file_bytes: int = 0,
) -> tuple[Path, Path, Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        f"MemTotal:       {int(round(total_gib * 1024 * 1024))} kB\n"
        f"MemFree:        {int(round(avail_gib * 1024 * 1024))} kB\n"
        f"MemAvailable:   {int(round(avail_gib * 1024 * 1024))} kB\n",
        encoding="utf-8",
    )
    cg_root = tmp_path / "cgroup"
    cg_leaf = cg_root / "wip-test"
    cg_leaf.mkdir(parents=True, exist_ok=True)
    membership = tmp_path / "proc_cgroup"
    membership.write_text("0::/wip-test\n", encoding="utf-8")
    if cgroup_limit_bytes is None:
        (cg_leaf / "memory.max").write_text("max\n", encoding="utf-8")
    else:
        (cg_leaf / "memory.max").write_text(f"{cgroup_limit_bytes}\n", encoding="utf-8")
        (cg_leaf / "memory.current").write_text(f"{cgroup_current_bytes}\n", encoding="utf-8")
        (cg_leaf / "memory.stat").write_text(
            f"inactive_file {cgroup_inactive_file_bytes}\n", encoding="utf-8"
        )
    return meminfo, membership, cg_root


def _write_fake_wip_config(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "FAMILY=deepseek_v41",
                "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017",
                "MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170",
                "COORDINATOR_DOCKER_DEV=cuteafd-coordinator-dev",
                "COORDINATOR_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-coordinator:v0.0.0-test",
                "SPARK_EXPERT_DOCKER_DEV=cuteafd-spark-expert-dev",
                "SPARK_EXPERT_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-spark-expert:v0.0.0-test",
                "SPARK_COUNT=0",
                "RTX_GPUS=1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def _write_dry_run_stubs(bin_dir: Path, marker: Path) -> None:
    """Stub external tools that wip.sh checks with `command -v` but must never invoke in --dry-run.

    Also wraps `python3` so tests can inject deterministic `/proc/meminfo` and
    cgroup fixtures strictly into `wip_export_memory.py` without adding any
    production env-var bypass.
    """
    for tool in ("docker", "ssh", "rsync", "nvidia-smi", "peerswarm"):
        stub = bin_dir / tool
        stub.write_text(
            f"#!/bin/sh\necho \"{tool} $*\" >> \"{marker}\"\nexit 99\n",
            encoding="utf-8",
        )
        stub.chmod(0o755)

    py_stub = bin_dir / "python3"
    py_stub.write_text(
        f"""#!/usr/bin/env bash
if [[ -n "${{TEST_WIP_MEMINFO:-}}" && "${{1:-}}" == *"/scripts/lib/wip_export_memory.py" && ( "${{2:-}}" == "plan" || "${{2:-}}" == "exec-with-budget" ) ]]; then
  script="$1"; subcmd="$2"; shift 2
  exec "{sys.executable}" "$script" "$subcmd" \\
    --meminfo "$TEST_WIP_MEMINFO" \\
    --cgroup-membership "$TEST_WIP_CGROUP_MEMBERSHIP" \\
    --cgroup-root "$TEST_WIP_CGROUP_ROOT" \\
    "$@"
fi
exec "{sys.executable}" "$@"
""",
        encoding="utf-8",
    )
    py_stub.chmod(0o755)


def _isolated_peerswarm_workspace(tmp_path: Path, state_name: str, *, include_export_mem: bool = True) -> tuple[Path, Path]:
    ws_root = tmp_path / f"ws-{state_name}"
    ws_root.mkdir(parents=True, exist_ok=True)
    raw = PEERSWARM_TOML.read_text(encoding="utf-8")
    lines = [
        line for line in raw.splitlines()
        if not line.lstrip().startswith("coordinator_host")
    ]
    text = "\n".join(lines) + "\n"
    if not include_export_mem:
        text = text.replace('"build", "export-mem", "cpu-gate"', '"build", "cpu-gate"')
        text = text.split("[resources.definitions.export-mem]", 1)[0] + "[resources.definitions.cpu-gate]" + text.split("[resources.definitions.cpu-gate]", 1)[1]
    (ws_root / "peerswarm.toml").write_text(text, encoding="utf-8")
    state_dir = tmp_path / f"state-{state_name}"
    return ws_root, state_dir


# ---------------------------------------------------------------------------
# 1. Mocked MemAvailable default & explicit CUTEAFD_EXPORT_JOBS clamping/refusal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("avail_gib", "expected_default", "expected_max_safe"),
    [
        (65, 1, 1),
        (95, 2, 2),
        (120, 2, 2),
        (150, 2, 3),
        (183, 2, 3),  # default 96 GiB container cap bounds max_safe to 3; default stays capped at 2
    ],
)
def test_default_export_jobs_across_mocked_mem_available(
    tmp_path: Path, avail_gib: int, expected_default: int, expected_max_safe: int
):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=float(avail_gib)
    )
    plan = MOD.plan_wip_memory(
        meminfo=meminfo,
        membership=membership,
        cgroup_root=cg_root,
    )
    assert plan.container_limit_bytes == 96 * GIB
    assert plan.container_limit_source == "default"
    assert plan.effective_export_jobs == expected_default
    assert plan.max_safe_workers == expected_max_safe
    assert not plan.export_jobs_clamped


def test_low_mem_available_25gib_fails_closed_for_default_and_explicit(tmp_path: Path):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=25.0
    )
    for explicit in (None, "", "1", "2", "4"):
        with pytest.raises(ValueError, match="insufficient host memory.*36 GiB minimum floor"):
            MOD.plan_wip_memory(
                explicit_export_jobs=explicit,
                meminfo=meminfo,
                membership=membership,
                cgroup_root=cg_root,
            )
        res = subprocess.run(
            [
                sys.executable,
                str(HELPER_PY),
                "plan",
                "--export-jobs",
                explicit or "",
                "--meminfo",
                str(meminfo),
                "--cgroup-membership",
                str(membership),
                "--cgroup-root",
                str(cg_root),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 2
        assert "36 GiB minimum floor" in res.stderr


@pytest.mark.parametrize(
    ("avail_gib", "requested", "memory_limit", "expected_effective", "expected_clamped"),
    [
        # 65 GiB free -> avail allows 1
        (65, "1", "", 1, False),
        (65, "2", "", 1, True),
        (65, "4", "", 1, True),
        # 95 GiB free -> avail allows 2
        (95, "1", "", 1, False),
        (95, "2", "", 2, False),
        (95, "4", "", 2, True),
        # 120 GiB free -> avail allows 2 (explicit 4 clamped to 2 instead of OOM-killing raptor)
        (120, "4", "", 2, True),
        # 150 GiB free -> avail allows 3, default 96 GiB container allows 3
        (150, "2", "", 2, False),
        (150, "3", "", 3, False),
        (150, "4", "", 3, True),
        # 183 GiB free -> avail allows 5, default 96 GiB container allows 3; explicit 128g allows 4
        (183, "3", "", 3, False),
        (183, "4", "", 3, True),
        (183, "4", "128g", 4, False),
        (183, "6", "128g", 4, True),
        # Tighter explicit container cap (64g) allows at most 2 workers even with 183 GiB free
        (183, "4", "64g", 2, True),
    ],
)
def test_explicit_export_jobs_clamping_across_mocked_mem_available(
    tmp_path: Path,
    avail_gib: int,
    requested: str,
    memory_limit: str,
    expected_effective: int,
    expected_clamped: bool,
):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=float(avail_gib)
    )
    plan = MOD.plan_wip_memory(
        explicit_memory_limit=memory_limit,
        explicit_export_jobs=requested,
        meminfo=meminfo,
        membership=membership,
        cgroup_root=cg_root,
    )
    assert plan.effective_export_jobs == expected_effective
    assert plan.export_jobs_clamped is expected_clamped
    if expected_clamped:
        assert plan.clamp_reason


def test_cgroup_allocatable_limit_is_honored_via_allocatable_memory(tmp_path: Path):
    # Host MemAvailable is 150 GiB, but cgroup v2 limits working set to 65 GiB remaining.
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path,
        total_gib=183.0,
        avail_gib=150.0,
        cgroup_limit_bytes=80 * GIB,
        cgroup_current_bytes=20 * GIB,
        cgroup_inactive_file_bytes=5 * GIB,  # working set = 15 GiB -> 65 GiB remaining
    )
    plan = MOD.plan_wip_memory(
        explicit_export_jobs="4",
        meminfo=meminfo,
        membership=membership,
        cgroup_root=cg_root,
    )
    assert plan.host_allocatable_bytes == 65 * GIB
    assert plan.effective_export_jobs == 1
    assert plan.export_jobs_clamped is True


def test_expert_only_skips_export_admission_even_at_25gib(tmp_path: Path):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=25.0
    )
    plan = MOD.plan_wip_memory(
        require_export_admission=False,
        meminfo=meminfo,
        membership=membership,
        cgroup_root=cg_root,
    )
    assert plan.container_limit_bytes == 96 * GIB
    assert plan.effective_export_jobs is None
    assert plan.max_safe_workers is None
    assert "36 GiB minimum floor" in plan.admission_blocked_reason


@pytest.mark.parametrize(
    ("memory_limit", "existing_container_bytes", "expected_limit_bytes"),
    [
        ("10.5g", None, 10752 * MIB),
        ("32g", None, 32 * GIB),
        ("33.9g", None, int(339 * GIB // 10)),
        ("", 32 * GIB, 96 * GIB),  # default 96g cap, but reused container has 32g limit
        ("", 34 * GIB - 1, 96 * GIB),  # 1 byte below 34 GiB minimum
    ],
)
def test_small_container_cap_fails_closed_under_admission_and_resolves_without_admission(
    tmp_path: Path,
    memory_limit: str,
    existing_container_bytes: int | None,
    expected_limit_bytes: int,
):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=120.0
    )
    # 1. require_export_admission=True MUST fail closed (no max(1, ...) floor).
    with pytest.raises(ValueError, match="too small for even 1 AOT export worker.*34 GiB minimum"):
        MOD.plan_wip_memory(
            explicit_memory_limit=memory_limit,
            existing_container_memory_bytes=existing_container_bytes,
            require_export_admission=True,
            meminfo=meminfo,
            membership=membership,
            cgroup_root=cg_root,
        )

    cli_base = [
        sys.executable,
        str(HELPER_PY),
        "plan",
        f"--memory-limit={memory_limit}",
        f"--container-memory-bytes={'' if existing_container_bytes is None else existing_container_bytes}",
        "--meminfo",
        str(meminfo),
        "--cgroup-membership",
        str(membership),
        "--cgroup-root",
        str(cg_root),
    ]
    res_strict = subprocess.run(cli_base, capture_output=True, text=True, timeout=30)
    assert res_strict.returncode == 2
    assert "too small for even 1 AOT export worker" in res_strict.stderr
    assert "34 GiB minimum" in res_strict.stderr

    # 2. require_export_admission=False (--no-export-admission) resolves cap cleanly and keeps max(1, ...) floor.
    plan_relaxed = MOD.plan_wip_memory(
        explicit_memory_limit=memory_limit,
        existing_container_memory_bytes=existing_container_bytes,
        require_export_admission=False,
        meminfo=meminfo,
        membership=membership,
        cgroup_root=cg_root,
    )
    assert plan_relaxed.container_limit_bytes == expected_limit_bytes
    assert plan_relaxed.container_worker_cap == 1
    assert plan_relaxed.effective_export_jobs is None
    assert plan_relaxed.max_safe_workers is None
    assert "too small for even 1 AOT export worker" in plan_relaxed.admission_blocked_reason

    res_relaxed = subprocess.run(
        [*cli_base, "--no-export-admission"], capture_output=True, text=True, timeout=30
    )
    assert res_relaxed.returncode == 0, res_relaxed.stderr
    fields = res_relaxed.stdout.rstrip("\n").split("|")
    assert len(fields) == 10
    assert int(fields[0]) == expected_limit_bytes
    assert fields[5] == ""
    assert fields[6] == ""
    assert "34 GiB minimum" in fields[9]


def test_exact_34gib_container_cap_admits_one_worker(tmp_path: Path):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=36.0
    )
    plan = MOD.plan_wip_memory(
        explicit_memory_limit="34g",
        require_export_admission=True,
        meminfo=meminfo,
        membership=membership,
        cgroup_root=cg_root,
    )
    assert plan.effective_container_bytes == 34 * GIB
    assert plan.container_worker_cap == 1
    assert plan.avail_worker_cap == 1
    assert plan.max_safe_workers == 1
    assert plan.effective_export_jobs == 1
    assert plan.admission_blocked_reason == ""


# ---------------------------------------------------------------------------
# 2. Container --memory / --memory-swap defaults, parsing, and container lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("total_gib", "expected_bytes"),
    [
        (183.8, 96 * GIB),  # raptor: floor(183.8 * 0.55) = 101 GiB -> capped at 96 GiB (leaves 87.8 GiB)
        (183.0, 96 * GIB),
        (256.0, 96 * GIB),
        (160.0, 88 * GIB),
        (128.0, 70 * GIB),
        (96.0, 52 * GIB),
        (64.0, 35 * GIB),
        (32.0, 17 * GIB),
        (16.0, 10752 * MIB),  # floor at 10.5 GiB when host_total >= 10.5 GiB
    ],
)
def test_default_container_limit_leaves_host_headroom(total_gib: float, expected_bytes: int):
    total_bytes = int(round(total_gib * GIB))
    cap = MOD.default_container_limit_bytes(total_bytes)
    assert cap == expected_bytes
    if total_gib >= 183.0:
        assert total_bytes - cap >= 85 * GIB


@pytest.mark.parametrize(
    ("raw", "expected_bytes"),
    [
        ("10.5g", 10752 * MIB),
        ("64g", 64 * GIB),
        ("96G", 96 * GIB),
        ("65536m", 64 * GIB),
        (str(80 * GIB), 80 * GIB),
    ],
)
def test_valid_explicit_memory_limits(raw: str, expected_bytes: int):
    assert MOD.parse_memory_limit(raw) == expected_bytes


@pytest.mark.parametrize(
    "bad",
    ["0g", "-64g", "8g", "10.4g", "064g", "64gb", "64GiB", "10.5b", "abc", str(1 << 63)],
)
def test_malformed_or_subminimum_memory_limit_fails_closed(bad: str):
    with pytest.raises(ValueError, match="CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT"):
        MOD.parse_memory_limit(bad)


@pytest.mark.parametrize("bad", ["0", "-2", "1.5", "abc", "04"])
def test_invalid_export_jobs_fails_closed(bad: str, tmp_path: Path):
    meminfo, membership, cg_root = _write_host_mem_fixtures(
        tmp_path, total_gib=183.0, avail_gib=120.0
    )
    with pytest.raises(ValueError, match="CUTEAFD_EXPORT_JOBS must be a positive integer"):
        MOD.plan_wip_memory(
            explicit_export_jobs=bad,
            meminfo=meminfo,
            membership=membership,
            cgroup_root=cg_root,
        )


def test_ensure_local_container_passes_memory_flags_on_create_and_keeps_reuse(tmp_path: Path):
    """Exercise the real ensure_local_container() function from wip.sh with stubbed docker."""
    func = subprocess.run(
        ["awk", "/^ensure_local_container\\(\\) \\{/,/^}/", str(WIP_SH)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    # Case A: fresh creation emits --memory and --memory-swap with exact canonical bytes.
    stub_create = tmp_path / "stub-create"
    stub_create.mkdir()
    run_log = stub_create / "docker-run.argv"
    (stub_create / "docker").write_text(
        r'''#!/usr/bin/env bash
case "$1" in
  image) echo sha-img ;;
  container) exit 1 ;;
  run) printf '%s\n' "$@" >"$RUN_LOG"; echo cid-new ;;
  exec) exit 0 ;;
esac
''',
        encoding="utf-8",
    )
    (stub_create / "docker").chmod(0o755)
    wip_root = tmp_path / "wip-create"
    wip_root.mkdir()
    hf_home = tmp_path / "hf"
    hf_home.mkdir()
    script_create = (
        f'set -euo pipefail\nrepo_root="{REPO}"\n'
        "release_die() { echo \"$*\" >&2; exit 1; }\n"
        "cuteafd_cdi_gpu_args() { CUTEAFD_CDI_ARGS=(--device nvidia.com/gpu=GPU-TEST); }\n"
        "cuteafd_build_cache_docker_args() { printf '%s\\n' -e CUTEAFD_EXPORT_HOST_SLOT_DIR=/export-slots; }\n"
        "wip_coordinator_memory_args=(--memory 68719476736 --memory-swap 68719476736)\n"
        f"{func}\nensure_local_container\n"
    )
    env_create = {
        **minimal_env(),
        "PATH": f"{stub_create}:{os.environ['PATH']}",
        "RUN_LOG": str(run_log),
        "COORDINATOR_DOCKER_DEV": "img",
        "coordinator_container": "wip-mem-create",
        "wip_mount_root": str(wip_root),
        "wip_toolchain_hash": "tc123",
        "hf_home": str(hf_home),
        "RELEASE_COORDINATOR_GPU_UUID": "GPU-TEST",
    }
    res_create = subprocess.run(["bash", "-c", script_create], env=env_create, capture_output=True, text=True)
    assert res_create.returncode == 0, res_create.stderr
    argv = run_log.read_text(encoding="utf-8").splitlines()
    mem_idx = argv.index("--memory")
    assert argv[mem_idx : mem_idx + 4] == ["--memory", "68719476736", "--memory-swap", "68719476736"]

    # Case B: existing uncapped container (HostConfig.Memory == 0) is reused cleanly without recreation.
    stub_reuse = tmp_path / "stub-reuse"
    stub_reuse.mkdir()
    calls_log = stub_reuse / "calls.log"
    (stub_reuse / "docker").write_text(
        r'''#!/usr/bin/env bash
case "$1" in
  image) echo sha-img ;;
  container) exit 0 ;;
  exec) exit 0 ;;
  rm|run) echo "$1" >>"$CALLS_LOG"; exit 99 ;;
  inspect)
    case "$*" in
      *HostConfig.Memory*) echo 0 ;;
      *Config.User*) echo "$(id -u):$(id -g)" ;;
      *build-caches*) echo "on:tc123" ;;
      *.Image*) echo sha-img ;;
      *'"bind"'*) printf '%s\n' "$STUB_MOUNT" ;;
      *Mounts*) echo "$STUB_MOUNT" ;;
      *State.Running*) echo true ;;
    esac ;;
esac
''',
        encoding="utf-8",
    )
    (stub_reuse / "docker").chmod(0o755)
    script_reuse = (
        f'set -euo pipefail\nrepo_root="{REPO}"\nsource "{REPO}/scripts/lib/peerswarm.sh"\n'
        "release_die() { echo \"$*\" >&2; exit 1; }\n"
        "wip_container_gpu_ok() { return 0; }\n"
        f"{func}\nensure_local_container\n"
    )
    env_reuse = {
        **minimal_env(),
        "PATH": f"{stub_reuse}:{os.environ['PATH']}",
        "CALLS_LOG": str(calls_log),
        "STUB_MOUNT": str(wip_root),
        "CUTEAFD_CACHE_ROOT": str(tmp_path / "caches"),
        "COORDINATOR_DOCKER_DEV": "img",
        "coordinator_container": "wip-mem-reuse",
        "wip_mount_root": str(wip_root),
        "wip_toolchain_hash": "tc123",
    }
    res_reuse = subprocess.run(["bash", "-c", script_reuse], env=env_reuse, capture_output=True, text=True)
    assert res_reuse.returncode == 0, res_reuse.stderr
    assert not calls_log.exists(), "existing container must not be removed or recreated on reuse"
    assert "--refresh-containers" in res_reuse.stderr


def test_exec_with_budget_patches_export_jobs_and_refuses_under_25gib_or_small_container(tmp_path: Path):
    # 95 GiB free -> explicit 4 clamped to 2 and patched into -e CUTEAFD_EXPORT_JOBS=2
    mem95, cg_m95, cg_r95 = _write_host_mem_fixtures(tmp_path / "m95", total_gib=183.0, avail_gib=95.0)
    res_ok = subprocess.run(
        [
            sys.executable,
            str(HELPER_PY),
            "exec-with-budget",
            "--export-jobs",
            "4",
            "--meminfo",
            str(mem95),
            "--cgroup-membership",
            str(cg_m95),
            "--cgroup-root",
            str(cg_r95),
            "--",
            sys.executable,
            "-c",
            "import sys; print('|'.join(sys.argv[1:]))",
            "docker",
            "exec",
            "-e",
            "CUTEAFD_EXPORT_JOBS=4",
            "wip-box",
            "native",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert res_ok.stdout.strip() == "docker|exec|-e|CUTEAFD_EXPORT_JOBS=2|wip-box|native"
    assert "clamping CUTEAFD_EXPORT_JOBS=4 -> 2" in res_ok.stderr

    # 25 GiB free -> refuses before exec with exit 2
    mem25, cg_m25, cg_r25 = _write_host_mem_fixtures(tmp_path / "m25", total_gib=183.0, avail_gib=25.0)
    marker = tmp_path / "should-not-run"
    res_fail = subprocess.run(
        [
            sys.executable,
            str(HELPER_PY),
            "exec-with-budget",
            "--meminfo",
            str(mem25),
            "--cgroup-membership",
            str(cg_m25),
            "--cgroup-root",
            str(cg_r25),
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')",
            "-e",
            "CUTEAFD_EXPORT_JOBS=1",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_fail.returncode == 2
    assert "36 GiB minimum floor" in res_fail.stderr
    assert not marker.exists()

    # Container cap < 34 GiB (explicit 10.5g / 32g, or reused 32g container) -> refuses before exec with exit 2
    for extra_args in (
        ["--memory-limit=10.5g"],
        ["--memory-limit=32g"],
        [f"--container-memory-bytes={32 * GIB}"],
    ):
        res_small = subprocess.run(
            [
                sys.executable,
                str(HELPER_PY),
                "exec-with-budget",
                *extra_args,
                "--meminfo",
                str(mem95),
                "--cgroup-membership",
                str(cg_m95),
                "--cgroup-root",
                str(cg_r95),
                "--",
                sys.executable,
                "-c",
                f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')",
                "-e",
                "CUTEAFD_EXPORT_JOBS=1",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res_small.returncode == 2, (extra_args, res_small.stderr)
        assert "too small for even 1 AOT export worker" in res_small.stderr
        assert "34 GiB minimum" in res_small.stderr
        assert not marker.exists()

    # --no-export-admission MUST be refused on exec-with-budget
    res_bypass = subprocess.run(
        [
            sys.executable,
            str(HELPER_PY),
            "exec-with-budget",
            "--no-export-admission",
            "--export-jobs=2",
            "--meminfo",
            str(mem95),
            "--cgroup-membership",
            str(cg_m95),
            "--cgroup-root",
            str(cg_r95),
            "--",
            sys.executable,
            "-c",
            f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')",
            "-e",
            "CUTEAFD_EXPORT_JOBS=2",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_bypass.returncode == 2
    assert "exec-with-budget requires export admission" in res_bypass.stderr
    assert not marker.exists()


# ---------------------------------------------------------------------------
# 3. End-to-end ./wip.sh --dry-run checks (resolved --memory, jobs, and locks)
# ---------------------------------------------------------------------------


def test_wip_dry_run_prints_resolved_memory_flags_jobs_and_locks(tmp_path: Path):
    cfg = tmp_path / "dry.config"
    _write_fake_wip_config(cfg)
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    marker = tmp_path / "external-tools.log"
    _write_dry_run_stubs(stub_bin, marker)

    ws_with_lock, _ = _isolated_peerswarm_workspace(tmp_path, "dry-with-lock", include_export_mem=True)
    ws_without_lock, _ = _isolated_peerswarm_workspace(tmp_path, "dry-without-lock", include_export_mem=False)
    cache_root = tmp_path / "caches"
    cache_root.mkdir()
    mem120, cgm120, cgr120 = _write_host_mem_fixtures(tmp_path / "m120", total_gib=183.8, avail_gib=120.0)
    mem25, cgm25, cgr25 = _write_host_mem_fixtures(tmp_path / "m25", total_gib=183.8, avail_gib=25.0)

    base_env = {
        k: v
        for k, v in minimal_env().items()
        if k not in ("CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT", "CUTEAFD_EXPORT_JOBS", "CUTEAFD_WIP_BUILD_SLOT", "PEERSWARM_ROOT")
    }
    base_env["PATH"] = f"{stub_bin}:{base_env['PATH']}"
    base_env["CUTEAFD_CACHE_ROOT"] = str(cache_root)
    base_env["PEERSWARM_ROOT"] = str(ws_with_lock)
    base_env["TEST_WIP_MEMINFO"] = str(mem120)
    base_env["TEST_WIP_CGROUP_MEMBERSHIP"] = str(cgm120)
    base_env["TEST_WIP_CGROUP_ROOT"] = str(cgr120)

    # 1. Explicit 64g cap + explicit CUTEAFD_EXPORT_JOBS=4 (advisory preview clamped to 2 at 120 GiB free) + build,export-mem
    res = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env={
            **base_env,
            "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT": "64g",
            "CUTEAFD_EXPORT_JOBS": "4",
            "CUTEAFD_WIP_BUILD_SLOT": "on",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    assert "--memory 68719476736 --memory-swap 68719476736" in res.stdout
    assert "coordinator memory limit: 64 GiB" in res.stdout
    assert (
        "coordinator export jobs (advisory preview; enforced at native export lease grant): "
        "2 (max safe 2, host allocatable 120 GiB; clamped from 4:"
    ) in res.stdout
    assert "coordinator native export locks: build,export-mem" in res.stdout
    assert "clamping CUTEAFD_EXPORT_JOBS=" not in res.stderr
    assert not marker.exists(), f"--dry-run must not invoke external tools: {marker.read_text()}"

    # 2. With peerswarm.toml lacking export-mem, falls back cleanly to `build`
    res_fallback = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env={
            **base_env,
            "PEERSWARM_ROOT": str(ws_without_lock),
            "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT": "64g",
            "CUTEAFD_WIP_BUILD_SLOT": "on",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_fallback.returncode == 0, res_fallback.stderr
    assert "coordinator native export locks: build\n" in res_fallback.stdout

    # 3. With CUTEAFD_WIP_BUILD_SLOT=off, reports no lock
    res_nolock = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env={
            **base_env,
            "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT": "64g",
            "CUTEAFD_WIP_BUILD_SLOT": "off",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_nolock.returncode == 0, res_nolock.stderr
    assert "coordinator native export locks: <none (CUTEAFD_WIP_BUILD_SLOT=off)>" in res_nolock.stdout

    # 4. Default (unset CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT) on 183.8 GiB raptor -> 96 GiB (103079215104 bytes)
    res_default = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_default.returncode == 0, res_default.stderr
    assert f"--memory {96 * GIB} --memory-swap {96 * GIB}" in res_default.stdout
    assert (
        "coordinator export jobs (advisory preview; enforced at native export lease grant): "
        "2 (max safe 2, host allocatable 120 GiB)"
    ) in res_default.stdout

    # 5. Low MemAvailable (25 GiB) MUST succeed in --dry-run (startup uses --no-export-admission so
    # queued/reused/--dry-run builds never abort pre-lock), while reporting the advisory block note.
    low_env = {
        **base_env,
        "TEST_WIP_MEMINFO": str(mem25),
        "TEST_WIP_CGROUP_MEMBERSHIP": str(cgm25),
        "TEST_WIP_CGROUP_ROOT": str(cgr25),
    }
    res_low = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env={**low_env, "CUTEAFD_WIP_BUILD_SLOT": "on"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_low.returncode == 0, res_low.stderr
    assert f"--memory {96 * GIB} --memory-swap {96 * GIB}" in res_low.stdout
    assert "blocked at current budget (host allocatable 25 GiB; native export miss would fail closed:" in res_low.stdout
    assert "36 GiB minimum floor" in res_low.stdout
    assert "coordinator native export locks: build,export-mem" in res_low.stdout
    assert not marker.exists()

    # 5b. Small valid container cap (10.5g for Rust-only/cache-hit) also succeeds in --dry-run
    # and clearly warns that a native export miss would fail closed below 34 GiB.
    res_small_cap = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env={**base_env, "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT": "10.5g"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_small_cap.returncode == 0, res_small_cap.stderr
    assert f"--memory {10752 * MIB} --memory-swap {10752 * MIB}" in res_small_cap.stdout
    assert "blocked at current budget (host allocatable 120 GiB; native export miss would fail closed:" in res_small_cap.stdout
    assert "34 GiB minimum" in res_small_cap.stdout
    assert not marker.exists()

    # 6. Expert-only --dry-run succeeds even at 25 GiB raptor MemAvailable
    cfg_spark = tmp_path / "dry-spark.config"
    cfg_spark.write_text(
        cfg.read_text(encoding="utf-8").replace("SPARK_COUNT=0", "SPARK_COUNT=1\nSPARK_0_HOST=ostrich\nSPARK_0_LANE_A=10.55.0.1"),
        encoding="utf-8",
    )
    res_expert = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "expert", "--config", str(cfg_spark), "--dry-run"],
        cwd=REPO,
        env=low_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_expert.returncode == 0, res_expert.stderr
    assert f"--memory {96 * GIB} --memory-swap {96 * GIB}" in res_expert.stdout
    assert "coordinator export jobs" not in res_expert.stdout

    # 7. Invalid (including leading-dash) CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT and CUTEAFD_EXPORT_JOBS fail closed before --dry-run
    for bad_lim in ("8g", "-64g"):
        res_bad = subprocess.run(
            ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
            cwd=REPO,
            env={**base_env, "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT": bad_lim},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_bad.returncode == 2, (bad_lim, res_bad.stderr)
        assert "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT" in res_bad.stderr
    res_bad_jobs = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "mem-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=REPO,
        env={**base_env, "CUTEAFD_EXPORT_JOBS": "-2"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_bad_jobs.returncode == 2
    assert "CUTEAFD_EXPORT_JOBS must be a positive integer" in res_bad_jobs.stderr
    assert not marker.exists()


def test_wip_dry_run_resolves_peerswarm_item_id_from_worktree(tmp_path: Path):
    """Item #617 Part B: real ./wip.sh --dry-run resolves PEERSWARM_ITEM_ID from worktrees.item_id
    when run inside a peerswarm worktree with PEERSWARM_ITEM_ID unset, preserves an explicit
    PEERSWARM_ITEM_ID, and stays a clean no-op when unmapped/NULL/outside a worktree."""
    cfg = tmp_path / "dry-item.config"
    _write_fake_wip_config(cfg)
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    marker = tmp_path / "external-tools.log"
    _write_dry_run_stubs(stub_bin, marker)

    ws_root = tmp_path / "ws-item617"
    state_dir = ws_root / "peerswarm.state"
    db_path = state_dir / "work" / "peerswarm.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    cache_root = state_dir / "caches"
    cache_root.mkdir(parents=True, exist_ok=True)
    (ws_root / "peerswarm.toml").write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding="utf-8",
    )

    def _stage_checkout(dest: Path) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("scripts", "python", "rust", "docker", "third_party", "peerswarm.toml"):
            src = REPO / name
            if src.exists():
                (dest / name).symlink_to(src)
        wip_copy = dest / "wip.sh"
        wip_copy.write_bytes(WIP_SH.read_bytes())
        wip_copy.chmod(0o755)
        return wip_copy

    wt_617 = state_dir / "peers" / "agy" / "tasks" / "cachegc-617"
    wt_null = state_dir / "peers" / "agy" / "tasks" / "null-item"
    outside_wt = tmp_path / "outside-repo"
    wip_617 = _stage_checkout(wt_617)
    wip_null = _stage_checkout(wt_null)
    wip_outside = _stage_checkout(outside_wt)

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE worktrees ("
        "path TEXT PRIMARY KEY, peer_id TEXT NOT NULL, task_slug TEXT NOT NULL, "
        "branch TEXT NOT NULL, item_id INTEGER, created_at TEXT NOT NULL)"
    )
    conn.executemany(
        "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id, created_at) "
        "VALUES (?, 'agy', ?, 'work/agy/test', ?, '2026-12-11T00:00:00Z')",
        [
            (os.path.realpath(wt_617), "cachegc-617", 617),
            (os.path.realpath(wt_null), "null-item", None),
        ],
    )
    conn.commit()
    conn.close()

    mem120, cgm120, cgr120 = _write_host_mem_fixtures(tmp_path / "m120-item", total_gib=183.8, avail_gib=120.0)
    base_env = {
        k: v
        for k, v in minimal_env().items()
        if k not in (
            "PEERSWARM_ITEM_ID",
            "PEERSWARM_ITEM",
            "PEERSWARM_ROOT",
            "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT",
            "CUTEAFD_EXPORT_JOBS",
            "CUTEAFD_WIP_BUILD_SLOT",
        )
    }
    base_env["PATH"] = f"{stub_bin}:{base_env['PATH']}"
    base_env["CUTEAFD_CACHE_ROOT"] = str(cache_root)
    base_env["TEST_WIP_MEMINFO"] = str(mem120)
    base_env["TEST_WIP_CGROUP_MEMBERSHIP"] = str(cgm120)
    base_env["TEST_WIP_CGROUP_ROOT"] = str(cgr120)

    # 1. Inside worktree with PEERSWARM_ITEM_ID unset (and PEERSWARM_ROOT unset) -> resolves 617!
    res_auto = subprocess.run(
        ["bash", str(wip_617), "--slot", "item617-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=wt_617,
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_auto.returncode == 0, res_auto.stderr
    assert "  PeerSwarm item: 617\n" in res_auto.stdout, res_auto.stdout
    assert not marker.exists(), f"--dry-run must not invoke external tools: {marker.read_text()}"

    # 2. Explicit PEERSWARM_ITEM_ID already set -> preserved!
    res_explicit = subprocess.run(
        ["bash", str(wip_617), "--slot", "item617-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=wt_617,
        env={**base_env, "PEERSWARM_ITEM_ID": "999"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_explicit.returncode == 0, res_explicit.stderr
    assert "  PeerSwarm item: 999\n" in res_explicit.stdout, res_explicit.stdout

    # 3. Worktree with NULL item_id -> clean no-op (<unset>)!
    res_null = subprocess.run(
        ["bash", str(wip_null), "--slot", "item617-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=wt_null,
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_null.returncode == 0, res_null.stderr
    assert "  PeerSwarm item: <unset>\n" in res_null.stdout, res_null.stdout

    # 4. Outside peerswarm worktree -> clean no-op (<unset>)!
    res_outside = subprocess.run(
        ["bash", str(wip_outside), "--slot", "item617-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
        cwd=outside_wt,
        env=base_env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_outside.returncode == 0, res_outside.stderr
    assert "  PeerSwarm item: <unset>\n" in res_outside.stdout, res_outside.stdout

    # 5. Nested workspace inside `<outer>/peerswarm.state/caches/builds/...` (cpu-gate layout)
    #    with outer decoy DB and leaked outer PEERSWARM_ROOT / PEERSWARM_STATE_DIR -> resolves inner 617!
    outer_root = tmp_path / "outer-repo"
    outer_state = outer_root / "peerswarm.state"
    outer_db = outer_state / "work" / "peerswarm.db"
    outer_db.parent.mkdir(parents=True, exist_ok=True)
    (outer_root / "peerswarm.toml").write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding="utf-8",
    )
    nested_ws = outer_state / "caches" / "builds" / "wave68-land" / "head" / "tmp" / "ws-nested"
    nested_state = nested_ws / "peerswarm.state"
    nested_db = nested_state / "work" / "peerswarm.db"
    nested_db.parent.mkdir(parents=True, exist_ok=True)
    (nested_ws / "peerswarm.toml").write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding="utf-8",
    )
    nested_wt = nested_state / "peers" / "agy" / "tasks" / "cachegc-617"
    wip_nested = _stage_checkout(nested_wt)

    for db_file, item_val in ((outer_db, 888), (nested_db, 617)):
        c = sqlite3.connect(str(db_file))
        c.execute(
            "CREATE TABLE worktrees ("
            "path TEXT PRIMARY KEY, peer_id TEXT NOT NULL, task_slug TEXT NOT NULL, "
            "branch TEXT NOT NULL, item_id INTEGER, created_at TEXT NOT NULL)"
        )
        c.execute(
            "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id, created_at) "
            "VALUES (?, 'agy', 'cachegc-617', 'work/agy/cachegc-617', ?, '2026-12-11T00:00:00Z')",
            (os.path.realpath(nested_wt), item_val),
        )
        c.commit()
        c.close()

    for leaked_env in (
        {},
        {"PEERSWARM_ROOT": str(outer_root)},
        {"PEERSWARM_STATE_DIR": str(outer_state)},
        {"PEERSWARM_ROOT": str(outer_root), "PEERSWARM_STATE_DIR": str(outer_state)},
    ):
        res_nested = subprocess.run(
            ["bash", str(wip_nested), "--slot", "item617-dry", "--role", "coordinator", "--config", str(cfg), "--dry-run"],
            cwd=nested_wt,
            env={**base_env, **leaked_env},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert res_nested.returncode == 0, (leaked_env, res_nested.stderr)
        assert "  PeerSwarm item: 617\n" in res_nested.stdout, (leaked_env, res_nested.stdout)
    assert not marker.exists()


def _lease_exec_helpers(wip_text: str) -> str:
    """wip.sh's lease wrapper, which build_coordinator() calls for its CPU export lease."""
    return wip_text[wip_text.index("wip_clock_pause() {") : wip_text.index("wip_build_resource_acquire() {")]


def test_build_coordinator_native_acquires_single_non_nested_export_mem_lock(tmp_path: Path):
    """Verify build_coordinator() native phase acquires build,export-mem in one call and handles exit 77."""
    wip_text = WIP_SH.read_text(encoding="utf-8")
    budget_block = wip_text.split("# wip-coordinator-memory-budget:start", 1)[1].split(
        "# wip-coordinator-memory-budget:end", 1
    )[0]
    build_coord_func = subprocess.run(
        ["awk", "/^build_coordinator\\(\\) \\{/,/^}/", str(WIP_SH)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    stub_bin = tmp_path / "stub"
    stub_bin.mkdir()
    ps_log = tmp_path / "ps.argv"
    docker_log = tmp_path / "docker.argv"
    mem95, cgm95, cgr95 = _write_host_mem_fixtures(tmp_path / "m95", total_gib=183.0, avail_gib=95.0)
    ws_with_lock, _ = _isolated_peerswarm_workspace(tmp_path, "bc-lock", include_export_mem=True)

    # Stub peerswarm: record argv, then exec the command after `--` (or exit 77 if STUB_NESTED=1).
    (stub_bin / "peerswarm").write_text(
        r'''#!/usr/bin/env bash
printf '%s\n' "$@" >"$PS_LOG"
if [[ "${STUB_NESTED:-0}" == 1 ]]; then
  exit 77
fi
while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done
shift
exec "$@"
''',
        encoding="utf-8",
    )
    (stub_bin / "peerswarm").chmod(0o755)
    (stub_bin / "docker").write_text(
        r'''#!/usr/bin/env bash
case "$1" in
  image) echo sha256:0000 ;;
  inspect) echo 103079215104 ;;
  exec) printf '%s\n' "$@" >>"$DOCKER_LOG"; exit 0 ;;
esac
''',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)
    # Reuse python3 fixture wrapper so exec-with-budget sees mocked 95 GiB MemAvailable.
    py_stub = stub_bin / "python3"
    py_stub.write_text(
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == *"/scripts/lib/wip_export_memory.py" && ( "${{2:-}}" == "plan" || "${{2:-}}" == "exec-with-budget" ) ]]; then
  script="$1"; subcmd="$2"; shift 2
  exec "{sys.executable}" "$script" "$subcmd" \\
    --meminfo "{mem95}" --cgroup-membership "{cgm95}" --cgroup-root "{cgr95}" "$@"
fi
if [[ "${{1:-}}" == *"/scripts/build/build-process.py" ]]; then
  while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done
  shift
  exec "$@"
fi
exec "{sys.executable}" "$@"
""",
        encoding="utf-8",
    )
    py_stub.chmod(0o755)

    harness = (
        f'set -euo pipefail\nrepo_root="{REPO}"\n'
        f'source "{REPO}/scripts/lib/peerswarm.sh"\n'
        "release_die() { echo \"$*\" >&2; exit 2; }\n"
        "native_store_sync() { :; }\n"
        "native_store_has() { return 1; }\n"
        "wip_exec() { shift 2; docker exec -i \"$@\"; }\n"
        "role=coordinator; slot=s1; state_dir=/tmp/none; coordinator_container=wip-box\n"
        "COORDINATOR_DOCKER_DEV=img; bf16_families=; audio_aot=OFF; wip_program_family=deepseek_v41\n"
        "wip_coordinator_expert_families=\n"
        f"{budget_block}\n{_lease_exec_helpers(wip_text)}\n{build_coord_func}\n"
        "build_coordinator native /tmp/src\n"
    )
    env = {
        **minimal_env(),
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "PEERSWARM_BIN": str(stub_bin / "peerswarm"),
        "PEERSWARM_ROOT": str(ws_with_lock),
        "CUTEAFD_WIP_BUILD_SLOT": "on",
        "CUTEAFD_EXPORT_JOBS": "4",
        "PS_LOG": str(ps_log),
        "DOCKER_LOG": str(docker_log),
    }
    env.pop("CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT", None)

    res = subprocess.run(["bash", "-c", harness], env=env, capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr
    ps_argv = ps_log.read_text(encoding="utf-8").splitlines()
    locks_idx = ps_argv.index("--locks")
    assert ps_argv[locks_idx + 1] == "build,export-mem"
    docker_argv = docker_log.read_text(encoding="utf-8").splitlines()
    assert "CUTEAFD_EXPORT_JOBS=2" in docker_argv
    assert "CUTEAFD_EXPORT_JOBS=4" not in docker_argv

    # Exit 77 from peerswarm reports clear non-nesting error
    res77 = subprocess.run(
        ["bash", "-c", harness],
        env={**env, "STUB_NESTED": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res77.returncode == 2
    assert "refused nested locks (build,export-mem)" in res77.stderr


def test_startup_succeeds_at_25gib_while_at_grant_fails_closed_and_cache_hit_proceeds(tmp_path: Path):
    """Prove startup resolution succeeds at 25 GiB, cache hit bypasses export admission,
    and native export miss queues on build,export-mem then fails closed at grant on < 36 GiB or < 34 GiB cap."""
    wip_text = WIP_SH.read_text(encoding="utf-8")
    budget_block = wip_text.split("# wip-coordinator-memory-budget:start", 1)[1].split(
        "# wip-coordinator-memory-budget:end", 1
    )[0]
    build_coord_func = subprocess.run(
        ["awk", "/^build_coordinator\\(\\) \\{/,/^}/", str(WIP_SH)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout

    stub_bin = tmp_path / "stub"
    stub_bin.mkdir()
    mem25, cgm25, cgr25 = _write_host_mem_fixtures(tmp_path / "m25", total_gib=183.0, avail_gib=25.0)
    mem120, cgm120, cgr120 = _write_host_mem_fixtures(tmp_path / "m120", total_gib=183.0, avail_gib=120.0)
    ws_with_lock, _ = _isolated_peerswarm_workspace(tmp_path, "startup-vs-grant", include_export_mem=True)

    (stub_bin / "peerswarm").write_text(
        r'''#!/usr/bin/env bash
printf '%s\n' "$@" >"$PS_LOG"
while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done
shift
exec "$@"
''',
        encoding="utf-8",
    )
    (stub_bin / "peerswarm").chmod(0o755)
    (stub_bin / "docker").write_text(
        r'''#!/usr/bin/env bash
case "$1" in
  image) echo sha256:0000 ;;
  inspect) echo "${STUB_CONTAINER_MEM:-103079215104}" ;;
  exec) printf '%s\n' "$@" >>"$DOCKER_LOG"; exit 0 ;;
esac
''',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)
    (stub_bin / "python3").write_text(
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == *"/scripts/lib/wip_export_memory.py" && ( "${{2:-}}" == "plan" || "${{2:-}}" == "exec-with-budget" ) ]]; then
  script="$1"; subcmd="$2"; shift 2
  exec "{sys.executable}" "$script" "$subcmd" \\
    --meminfo "$TEST_MEMINFO" --cgroup-membership "$TEST_CGM" --cgroup-root "$TEST_CGR" "$@"
fi
if [[ "${{1:-}}" == *"/scripts/build/build-process.py" ]]; then
  while [[ $# -gt 0 && "$1" != "--" ]]; do shift; done
  shift
  exec "$@"
fi
exec "{sys.executable}" "$@"
""",
        encoding="utf-8",
    )
    (stub_bin / "python3").chmod(0o755)

    def _run_case(name: str, *, cache_hit: bool, mem_tuple: tuple[Path, Path, Path], container_mem: int, memory_limit: str = ""):
        ps_log = tmp_path / f"ps-{name}.argv"
        docker_log = tmp_path / f"docker-{name}.argv"
        harness = (
            f'set -euo pipefail\nrepo_root="{REPO}"\n'
            f'source "{REPO}/scripts/lib/peerswarm.sh"\n'
            "release_die() { echo \"$*\" >&2; exit 2; }\n"
            "native_store_sync() { :; }\n"
            f"native_store_has() {{ return {'0' if cache_hit else '1'}; }}\n"
            "wip_exec() { shift 2; docker exec -i \"$@\"; }\n"
            "role=coordinator; slot=s1; state_dir=/tmp/none; coordinator_container=wip-box\n"
            "COORDINATOR_DOCKER_DEV=img; bf16_families=; audio_aot=OFF; wip_program_family=deepseek_v41\n"
            "wip_coordinator_expert_families=\n"
            f"{budget_block}\n{_lease_exec_helpers(wip_text)}\n{build_coord_func}\n"
            "wip_resolve_coordinator_memory_budget\n"
            "echo \"STARTUP_OK:${wip_coordinator_memory_args[*]}\"\n"
            "build_coordinator native /tmp/src\n"
        )
        env = {
            **minimal_env(),
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
            "PEERSWARM_BIN": str(stub_bin / "peerswarm"),
            "PEERSWARM_ROOT": str(ws_with_lock),
            "CUTEAFD_WIP_BUILD_SLOT": "on",
            "PS_LOG": str(ps_log),
            "DOCKER_LOG": str(docker_log),
            "TEST_MEMINFO": str(mem_tuple[0]),
            "TEST_CGM": str(mem_tuple[1]),
            "TEST_CGR": str(mem_tuple[2]),
            "STUB_CONTAINER_MEM": str(container_mem),
        }
        env.pop("CUTEAFD_EXPORT_JOBS", None)
        if memory_limit:
            env["CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT"] = memory_limit
        else:
            env.pop("CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT", None)
        res = subprocess.run(["bash", "-c", harness], env=env, capture_output=True, text=True, timeout=60)
        return res, ps_log, docker_log

    # Case 1: Native cache hit at 25 GiB MemAvailable + 10.5g cap -> startup AND restore succeed cleanly!
    res_hit, ps_hit, docker_hit = _run_case(
        "hit-low-mem", cache_hit=True, mem_tuple=(mem25, cgm25, cgr25), container_mem=10752 * MIB, memory_limit="10.5g"
    )
    assert res_hit.returncode == 0, res_hit.stderr
    assert f"STARTUP_OK:--memory {10752 * MIB} --memory-swap {10752 * MIB}" in res_hit.stdout
    assert not ps_hit.exists(), "cache hit should not acquire build,export-mem"
    assert "CUTEAFD_WIP_NATIVE_REQUIRE_HIT=1" in docker_hit.read_text(encoding="utf-8")

    # Case 2: Native miss at 25 GiB -> startup succeeds, reaches peerswarm build,export-mem lock, then fails closed at grant!
    res_miss_low, ps_miss_low, docker_miss_low = _run_case(
        "miss-low-mem", cache_hit=False, mem_tuple=(mem25, cgm25, cgr25), container_mem=96 * GIB
    )
    assert res_miss_low.returncode == 2
    assert f"STARTUP_OK:--memory {96 * GIB} --memory-swap {96 * GIB}" in res_miss_low.stdout
    assert "build,export-mem" in ps_miss_low.read_text(encoding="utf-8").splitlines()
    assert "36 GiB minimum floor" in res_miss_low.stderr
    assert not docker_miss_low.exists(), "exec-with-budget must abort before docker exec"

    # Case 3: Native miss with reused 32 GiB container at 120 GiB free -> startup succeeds, fails closed at grant!
    res_miss_small, ps_miss_small, docker_miss_small = _run_case(
        "miss-small-container", cache_hit=False, mem_tuple=(mem120, cgm120, cgr120), container_mem=32 * GIB
    )
    assert res_miss_small.returncode == 2
    assert "STARTUP_OK:" in res_miss_small.stdout
    assert "build,export-mem" in ps_miss_small.read_text(encoding="utf-8").splitlines()
    assert "too small for even 1 AOT export worker" in res_miss_small.stderr
    assert "34 GiB minimum" in res_miss_small.stderr
    assert not docker_miss_small.exists(), "exec-with-budget must abort before docker exec"


# ---------------------------------------------------------------------------
# 4. peerswarm.toml export-mem validation & real binary non-nesting check
# ---------------------------------------------------------------------------


def test_peerswarm_toml_export_mem_definition_and_order_match_client():
    cfg = tomllib.loads(PEERSWARM_TOML.read_text(encoding="utf-8"))
    resources = cfg["resources"]
    order = resources["order"]
    defs = resources["definitions"]

    assert "export-mem" in order
    assert "export-mem" in defs
    assert order.index("build") < order.index("export-mem") < order.index("cpu-gate")
    export_def = defs["export-mem"]
    assert export_def["capacity"] == 1
    assert "ssh_host" not in export_def
    assert not export_def.get("pressure_check", False)

    ps = _load_ps_resource()
    assert set(order).issubset(set(ps.ORDER))
    assert [name for name in ps.ORDER if name in order] == order
    assert MOD.peerswarm_has_resource(REPO, "export-mem") is True
    assert MOD.peerswarm_has_resource(REPO, "nonexistent-lock") is False


def test_peerswarm_binary_export_mem_canonical_serialization_and_non_nesting(tmp_path: Path):
    ps = _load_ps_resource()
    ps_bin = ps.peerswarm_bin()
    ws_root, state_dir = _isolated_peerswarm_workspace(tmp_path, "export-mem-bin", include_export_mem=True)
    env = {
        **minimal_env(),
        "PEERSWARM_ROOT": str(ws_root),
        "PEERSWARM_STATE_DIR": str(state_dir),
    }
    env.pop("PEERSWARM_HOST_ROLE", None)
    env.pop("PEERSWARM_LOCKS_HELD", None)
    env.pop("CUTEAFD_HW_LOCKS_HELD", None)

    # 1. Single atomic --locks export-mem,build canonicalizes to build,export-mem
    res_canon = subprocess.run(
        [
            ps_bin,
            "--root",
            str(ws_root),
            "resource",
            "exec",
            "--locks",
            "export-mem,build",
            "--wait",
            "5",
            "--owner",
            "pytest-canon",
            "--",
            "bash",
            "-c",
            'printf "%s|%s" "$PEERSWARM_LOCKS_HELD" "$CUTEAFD_HW_LOCKS_HELD"',
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_canon.returncode == 0, res_canon.stderr
    assert res_canon.stdout == "build,export-mem|build,export-mem"

    # 2. Nested export-mem inside an outer build-only lease MUST be refused with exit 77
    res_nested = subprocess.run(
        [
            ps_bin,
            "--root",
            str(ws_root),
            "resource",
            "exec",
            "--locks",
            "build",
            "--wait",
            "5",
            "--owner",
            "pytest-outer-build",
            "--",
            ps_bin,
            "--root",
            str(ws_root),
            "resource",
            "exec",
            "--locks",
            "build,export-mem",
            "--wait",
            "1",
            "--owner",
            "pytest-inner-export",
            "--",
            "true",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_nested.returncode == ps.NESTED_EXIT
    assert "export-mem" in res_nested.stderr

    # 3. Capacity 1 serializes two concurrent contenders on export-mem (second times out with 75)
    ready_file = tmp_path / "export-mem-held.json"
    holder = subprocess.Popen(
        [
            ps_bin,
            "--root",
            str(ws_root),
            "resource",
            "hold",
            "--locks",
            "export-mem",
            "--wait",
            "5",
            "--owner",
            "pytest-holder",
            "--ready-file",
            str(ready_file),
        ],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        import time

        deadline = time.monotonic() + 10.0
        while not ready_file.is_file() and time.monotonic() < deadline:
            assert holder.poll() is None, holder.stderr.read() if holder.stderr else ""
            time.sleep(0.05)
        assert ready_file.is_file(), "holder did not grant export-mem"
        contender = subprocess.run(
            [
                ps_bin,
                "--root",
                str(ws_root),
                "resource",
                "exec",
                "--locks",
                "build,export-mem",
                "--wait",
                "1",
                "--owner",
                "pytest-contender",
                "--",
                "true",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert contender.returncode == 75
    finally:
        holder.terminate()
        holder.wait(timeout=10)


# ---------------------------------------------------------------------------
# 5. Documentation and zero overlap with scripts/build/placement-sources.json
# ---------------------------------------------------------------------------


def test_docs_and_zero_placement_sources_overlap():
    doc = DOCS_OPTIONS.read_text(encoding="utf-8")
    assert "`CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT`" in doc
    assert "`export-mem`" in doc
    assert "allocatable_memory.host_allocatable_memory()" in doc
    assert "advisory `CUTEAFD_EXPORT_JOBS` preview" in doc
    assert "`34 GiB` effective container memory limit" in doc

    placement = json.loads((REPO / "scripts" / "build" / "placement-sources.json").read_text(encoding="utf-8"))
    tracked = (
        set(placement["compiled"]["all"])
        | set(placement["compiled"]["v4"])
        | set(placement["selection"]["all"]["files"])
        | set(placement["selection"]["v4"]["files"])
    )
    nkf_spec = importlib.util.spec_from_file_location(
        "native_key_files", REPO / "scripts" / "build" / "native-key-files.py"
    )
    assert nkf_spec is not None and nkf_spec.loader is not None
    nkf_mod = importlib.util.module_from_spec(nkf_spec)
    nkf_spec.loader.exec_module(nkf_mod)
    native_keyed = set(nkf_mod.keyed_files(REPO))

    for rel in (
        "wip.sh",
        "peerswarm.toml",
        "AGENTS.md",
        "docs/options.md",
        "scripts/hw/peerswarm_resource.py",
        "scripts/lib/wip_export_memory.py",
        "scripts/tests/test_peerswarm_integration.py",
        "scripts/tests/test_wip_memory_budget.py",
    ):
        assert rel not in tracked, f"{rel} unexpectedly overlaps placement-sources.json"
        assert rel not in native_keyed, f"{rel} unexpectedly overlaps native-key-files.py"
