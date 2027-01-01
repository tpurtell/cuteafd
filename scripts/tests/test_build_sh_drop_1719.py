"""Contract tests for #1719 PR 1a Part 2 (build.sh staged release & peerswarm.toml)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import tomllib

import pytest

REPO = Path(__file__).resolve().parents[2]
BUILD_SH = REPO / "build.sh"
BUILD_SUPERVISION_SH = REPO / "scripts" / "lib" / "build-supervision.sh"
RELEASE_COMMON_SH = REPO / "scripts" / "lib" / "release-common.sh"
SPARK_MEM_PY = REPO / "scripts" / "build" / "spark-export-memory.py"
SPARK_TEL_PY = REPO / "scripts" / "build" / "spark-export-telemetry.py"
PS_RESOURCE_PY = REPO / "scripts" / "hw" / "peerswarm_resource.py"
PEERSWARM_BIN = Path("/home/tj/.local/bin/peerswarm")

GIB = 1024**3


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _meminfo(avail_gib: float, total_gib: float = 121.6) -> str:
    avail_kb = int(avail_gib * 1024 * 1024)
    total_kb = int(total_gib * 1024 * 1024)
    return (
        f"MemTotal:       {total_kb} kB\n"
        f"MemFree:        {avail_kb // 2} kB\n"
        f"MemAvailable:   {avail_kb} kB\n"
        "Buffers:          131072 kB\n"
        f"Cached:         {avail_kb // 2} kB\n"
        "Shmem:             65536 kB\n"
        "SwapTotal:             0 kB\n"
        "SwapFree:              0 kB\n"
    )


def _extract_fn(text: str, name: str) -> str:
    marker = f"{name}() {{"
    start = text.index(marker)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise AssertionError(f"unterminated function {name}")


def _write_dry_run_stubs(bin_dir: Path, marker: Path) -> None:
    for tool in ("docker", "ssh", "rsync", "rdmasync", "git", "peerswarm"):
        p = bin_dir / tool
        p.write_text(f'#!/bin/sh\necho "{tool} $*" >>"{marker}"\nexit 99\n', encoding="utf-8")
        p.chmod(0o755)


def _write_fake_config(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
                "MODEL_REVISION=dba1be0a40aa45a94ad051997016db3960a90277",
                "COORDINATOR_DOCKER_INFERENCE=local/cuteafd-coordinator:v11-test",
                "SPARK_EXPERT_DOCKER_INFERENCE=local/cuteafd-spark-expert:v11-test",
                "COORDINATOR_DOCKER_DEV=local/cuteafd-dev:v11-test",
                "SPARK_EXPERT_DOCKER_DEV=local/cuteafd-spark-dev:v11-test",
                "SPARK_0_HOST=ostrich",
                "SPARK_1_HOST=dodo",
                "SPARK_2_HOST=emu",
                "SPARK_3_HOST=kiwi",
                "SPARK_0_LANE_A=10.55.0.1",
                "SPARK_1_LANE_A=10.55.0.2",
                "SPARK_2_LANE_A=10.55.0.3",
                "SPARK_3_LANE_A=10.55.0.4",
                "",
            ]
        ),
        encoding="utf-8",
    )


def test_peerswarm_toml_release_build_definition_and_live_parse(tmp_path: Path):
    cfg = tomllib.loads((REPO / "peerswarm.toml").read_text(encoding="utf-8"))
    res = cfg["resources"]
    assert res["order"].index("release-build") == res["order"].index("build") - 1
    assert res["definitions"]["release-build"]["capacity"] == 1

    ps = _load_module("ps_resource_1719", PS_RESOURCE_PY)
    assert ps.ORDER.index("release-build") == ps.ORDER.index("build") - 1

    if not PEERSWARM_BIN.is_file():
        pytest.skip("live peerswarm binary not installed")

    tmp_root = tmp_path / "ws"
    tmp_state = tmp_path / "state"
    tmp_root.mkdir()
    tmp_state.mkdir()
    shutil.copy2(REPO / "peerswarm.toml", tmp_root / "peerswarm.toml")
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "PEERSWARM_STATE_DIR": str(tmp_state),
    }
    proc = subprocess.run(
        [str(PEERSWARM_BIN), "--root", str(tmp_root), "--json", "resource", "status"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    data = json.loads(proc.stdout)
    by_name = {entry["name"]: entry for entry in data["resources"]}
    assert "release-build" in by_name
    assert by_name["release-build"]["capacity"] == 1
    assert by_name["release-build"]["held_slots"] == 0


def test_spark_export_memory_fail_closed_and_dynamic_cap():
    mod = _load_module("spark_export_memory", SPARK_MEM_PY)

    # Below 32 GiB must fail closed in ALL modes and report host memory state.
    low_mem = _meminfo(31.5)
    for spec in ("auto", "", "20g", "off"):
        with pytest.raises(ValueError, match="32.00GiB fail-closed floor") as exc:
            mod.resolve_against_meminfo(spec, low_mem)
        msg = str(exc.value)
        assert "MemTotal=" in msg and "MemAvailable=31.50GiB" in msg and "SwapTotal=" in msg

    # Exactly 32 GiB -> auto gives 24 GiB (MemAvailable - 8 GiB, no floor needed).
    assert mod.resolve_against_meminfo("auto", _meminfo(32.0)) == str(24 * GIB)
    # Typical idle GB10 (~114.4 GiB avail) -> ~106.4 GiB.
    cap_114 = int(mod.resolve_against_meminfo("auto", _meminfo(114.4)))
    assert abs(cap_114 - int((114.4 - 8.0) * GIB)) < 2 * 1024 * 1024
    # Explicit tighter size honored; looser size clamped to MemAvailable.
    assert mod.resolve_against_meminfo("64g", _meminfo(114.4)) == str(64 * GIB)
    clamped = int(mod.resolve_against_meminfo("200g", _meminfo(114.4)))
    assert clamped == int(114.4 * 1024 * 1024) * 1024
    # off emits no limit when >= 32 GiB.
    assert mod.resolve_against_meminfo("off", _meminfo(64.0)) == "off"

    # Malformed / fractional-byte / sub-6m / overflow refused.
    for bad in ("0g", "5m", "10.5b", "bogus", "10000000000g", "-16g"):
        with pytest.raises(ValueError):
            mod.parse_spec(bad)


def test_build_sh_dry_run_and_early_spark_mem_validation(tmp_path: Path):
    cfg = tmp_path / "cuteafd.config"
    _write_fake_config(cfg)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "calls.log"
    _write_dry_run_stubs(bin_dir, marker)

    base_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
    }

    bad = subprocess.run(
        ["bash", str(BUILD_SH), "--config", str(cfg), "--dry-run"],
        env={**base_env, "CUTEAFD_SPARK_EXPORT_MEMORY": "5m"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad.returncode == 2
    assert "CUTEAFD_SPARK_EXPORT_MEMORY" in bad.stderr
    assert "Build dry-run passed" not in bad.stdout
    assert not marker.exists()

    ok = subprocess.run(
        ["bash", str(BUILD_SH), "--config", str(cfg), "--dry-run"],
        env={**base_env, "CUTEAFD_SPARK_EXPORT_MEMORY": "auto"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert ok.returncode == 0, ok.stderr
    assert "seed host: sparks:1 (assigned at grant)" in ok.stdout
    assert "release-build,export-mem,build,sparks:1" in ok.stdout
    assert "no --exclusive, no legacy fallback" in ok.stdout
    assert "Spark export memory cap: auto (MemAvailable - 8 GiB" in ok.stdout
    assert not marker.exists()


def test_build_sh_zero_ssh_on_pre_grant_failure_and_weak_grant(tmp_path: Path):
    cfg = tmp_path / "cuteafd.config"
    _write_fake_config(cfg)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    _write_dry_run_stubs(bin_dir, calls)

    # Override peerswarm to exit 75 immediately without writing granted.json.
    ps_stub = bin_dir / "peerswarm"
    ps_stub.write_text(
        f'#!/bin/sh\necho "peerswarm $*" >>"{calls}"\nexit 75\n',
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

    # Keep git stub returning fake HEAD/empty status so we get straight to hold.
    (bin_dir / "git").write_text(
        '#!/bin/sh\ncase "$*" in *rev-parse*) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;; *) exit 0 ;; esac\n',
        encoding="utf-8",
    )
    (bin_dir / "git").chmod(0o755)

    res = subprocess.run(
        ["bash", str(BUILD_SH), "--config", str(cfg)],
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
            "PEERSWARM_BIN": str(ps_stub),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode != 0
    log_text = calls.read_text(encoding="utf-8")
    assert "resource hold --locks release-build,export-mem,build,sparks:1" in log_text
    assert "--exclusive" not in log_text
    assert "ssh " not in log_text

    # Test release_parse_grant_json rejects incomplete grants (missing companion, partial slots, missing export-mem).
    build_text = BUILD_SH.read_text(encoding="utf-8")
    parse_fn = _extract_fn(build_text, "release_parse_grant_json")
    for label, grant in (
        (
            "missing export-mem",
            {
                "ticket_seq": 42,
                "borrowed": False,
                "env": {"PEERSWARM_SPARK_HOSTS": "moa"},
                "granted_locks": ["release-build", "build", "moa"],
            },
        ),
        (
            "missing kakapo-gpu",
            {
                "ticket_seq": 42,
                "borrowed": False,
                "env": {"PEERSWARM_SPARK_HOSTS": "kakapo"},
                "granted_locks": ["release-build", "export-mem", "build", "kakapo"],
            },
        ),
        (
            "partial kakapo 1/3",
            {
                "ticket_seq": 42,
                "borrowed": False,
                "env": {"PEERSWARM_SPARK_HOSTS": "kakapo"},
                "granted_locks": ["release-build", "export-mem", "build", "kakapo", "kakapo-gpu"],
                "slots": {"kakapo": [0], "kakapo-gpu": [0]},
            },
        ),
    ):
        gf = tmp_path / "grant.json"
        gf.write_text(json.dumps(grant), encoding="utf-8")
        p = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f'{parse_fn}\nrelease_parse_grant_json "$1" "$2"', "_", str(gf), str(REPO / "peerswarm.toml")],
            capture_output=True,
            text=True,
        )
        assert p.returncode != 0, f"{label} should have been rejected: {p.stdout}"

    # Valid dual-use grant succeeds.
    good_gf = tmp_path / "good_grant.json"
    good_gf.write_text(
        json.dumps(
            {
                "ticket_seq": 77,
                "borrowed": False,
                "env": {"PEERSWARM_SPARK_HOSTS": "kakapo"},
                "granted_locks": ["release-build", "export-mem", "build", "kakapo", "kakapo-gpu"],
                "slots": {"kakapo": [0, 1, 2], "kakapo-gpu": [0]},
            }
        ),
        encoding="utf-8",
    )
    ok = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'{parse_fn}\nrelease_parse_grant_json "$1" "$2"', "_", str(good_gf), str(REPO / "peerswarm.toml")],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ok.stdout.strip() == "77\t0\tkakapo"


def test_release_drop_locks_option_z_and_borrowed_skip(tmp_path: Path):
    build_text = BUILD_SH.read_text(encoding="utf-8")
    drop_fn = _extract_fn(build_text, "release_drop_locks")
    log_file = tmp_path / "drop_calls.log"
    mode_file = tmp_path / "mode"
    ps_stub = tmp_path / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env bash
echo "$*" >>"{log_file}"
mode="$(cat "{mode_file}")"
if [[ "$mode" == optz ]]; then
  echo "refusing partial release of [export-mem] from ticket #101: dropping [export-mem] while retaining [build] would invalidate active #876 handoff credit on 'build'" >&2
  exit 1
fi
echo '{{"ok": true}}'
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    (lock_dir / "granted.json").write_text('{"ticket_seq": 101}\n', encoding="utf-8")

    script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_peerswarm_bin="{ps_stub}"
release_build_lock_dir="{lock_dir}"
release_build_granted=1
release_build_ticket_seq=101
release_build_borrowed=0
export_mem_lease_active=1
export_mem_drop_deferred=0
build_lease_active=1
seed_lease_active=1
seed_host=kakapo
{drop_fn}

# 1. Option Z refusal on export-mem keeps export_mem_lease_active=1.
echo optz >"{mode_file}"
rc=0
release_drop_locks --container coord-1 -- export-mem || rc=$?
[[ "$rc" == 1 ]]
[[ "$export_mem_lease_active" == 1 ]]

# 2. Drop kakapo succeeds and flips seed_lease_active=0.
echo ok >"{mode_file}"
release_drop_locks --container spark-1 -- kakapo
[[ "$seed_lease_active" == 0 ]]

# 3. Combined build,export-mem drop succeeds and flips both to 0.
release_drop_locks --container coord-1 -- build export-mem
[[ "$build_lease_active" == 0 && "$export_mem_lease_active" == 0 ]]

# 4. Borrowed worker ticket skips resource drop without invoking peerswarm.
export_mem_lease_active=1
release_build_borrowed=1
brc=0
release_drop_locks -- export-mem || brc=$?
[[ "$brc" == 2 && "$export_mem_lease_active" == 1 ]]
"""
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert "Option Z handoff-credit refusal; build continues" in res.stderr
    assert "skipping partial release of [export-mem] on borrowed worker ticket #101" in res.stderr
    calls = log_file.read_text(encoding="utf-8").splitlines()
    assert len(calls) == 3
    for line in calls:
        assert "--ready-file" in line
        assert "--surrender" not in line
    assert "--container coord-1" in calls[0] and "--locks export-mem" in calls[0]
    assert "--container spark-1" in calls[1] and "--locks kakapo" in calls[1]
    assert "--locks build,export-mem" in calls[2]


def test_reassignment_safety_after_seed_drop_and_coord_failure(tmp_path: Path):
    build_text = BUILD_SH.read_text(encoding="utf-8")
    verify_fn = _extract_fn(build_text, "release_verify_seed_lease_held")
    cancel_fn = _extract_fn(build_text, "release_cancel_remote_build")
    drop_fn = _extract_fn(build_text, "release_drop_locks")
    cleanup_fn = _extract_fn(build_text, "release_pending_cleanup")
    noop_fns = (
        _extract_fn(build_text, "release_record_touched_host")
        + "\n"
        + _extract_fn(build_text, "release_load_staged_archive_marker")
        + "\n"
        + _extract_fn(build_text, "release_cleanup_staged_archive")
        + "\n"
        + _extract_fn(build_text, "release_spark_lock_tokens")
        + "\n"
        + _extract_fn(build_text, "release_spark_full_lock_csv")
    )

    ssh_log = tmp_path / "ssh.log"
    status_file = tmp_path / "status.json"
    status_file.write_text(
        json.dumps(
            {
                "resources": [
                    {"name": "kakapo", "capacity": 3, "holders": [{"seq": 200, "slots": [0, 1, 2]}]},
                    {"name": "kakapo-gpu", "capacity": 1, "holders": [{"seq": 200, "slots": [0]}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "ssh").write_text(f'#!/bin/sh\necho "ssh $*" >>"{ssh_log}"\n', encoding="utf-8")
    (bin_dir / "ssh").chmod(0o755)
    (bin_dir / "docker").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    ps_stub = bin_dir / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env bash
case "$*" in
  *"resource status"*) cat "{status_file}" ;;
  *"resource drop"*)
    # Simulate immediate reassignment of kakapo to unrelated ticket #9999 after drop.
    cat >"{status_file}" <<'JSON'
{{"resources":[{{"name":"kakapo","capacity":3,"holders":[{{"seq":9999,"slots":[0,1,2]}}]}},{{"name":"kakapo-gpu","capacity":1,"holders":[{{"seq":9999,"slots":[0]}}]}}]}}
JSON
    echo '{{"ok":true}}'
    ;;
  *) echo "unexpected peerswarm $*" >&2; exit 2 ;;
esac
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    (lock_dir / "granted.json").write_text('{"ticket_seq": 200}\n', encoding="utf-8")
    log_dir = tmp_path / "legs"
    log_dir.mkdir()

    script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_peerswarm_bin="{ps_stub}"
release_build_lock_dir="{lock_dir}"
release_build_lock_pid=""
release_build_granted=1
release_build_ticket_seq=200
release_build_borrowed=0
export_mem_lease_active=1
export_mem_drop_deferred=0
build_lease_active=1
seed_lease_active=1
seed_host=kakapo
seed_lock_tokens_csv=kakapo,kakapo-gpu
touched_dist_hosts=()
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{log_dir}"
release_ssh_opts=(-o BatchMode=yes)
export_container=exp-test
remote_dir=/remote
COORDINATOR_DOCKER_INFERENCE=coord:pending
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending
{noop_fns}
{verify_fn}
{cancel_fn}
{drop_fn}
{cleanup_fn}

trap release_pending_cleanup EXIT
cancel_coord() {{ :; }}
leg_spark() {{ sleep 0.2; }}
leg_coord() {{ sleep 0.8; exit 9; }}
on_complete() {{
  if [[ "$1" == spark && "$2" == 0 ]]; then
    release_drop_locks --container "$export_container-expert" -- "$seed_host"
  fi
}}
BUILD_SUPERVISE_ON_COMPLETE=on_complete \
build_supervise "test" "{log_dir}" 0 coord leg_coord cancel_coord coord.log spark leg_spark release_cancel_remote_build spark.log
"""
    res = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode != 0
    assert not ssh_log.exists(), f"unexpected SSH to reassigned Spark: {ssh_log.read_text()}"

    # Direct call to release_cancel_remote_build must also refuse when seed is reassigned.
    direct_script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_peerswarm_bin="{ps_stub}"
release_build_granted=1
release_build_ticket_seq=200
release_build_borrowed=0
seed_lease_active=1
seed_host=kakapo
seed_lock_tokens_csv=kakapo,kakapo-gpu
release_ssh_opts=(-o BatchMode=yes)
export_container=exp-test
remote_dir=/remote
{verify_fn}
{cancel_fn}
release_cancel_remote_build
"""
    direct = subprocess.run(
        ["bash", "-c", direct_script],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
    )
    assert direct.returncode != 0
    assert "no longer owns full lease" in direct.stderr
    assert not ssh_log.exists()


def test_cleanup_ordering_holds_lease_and_deletes_staged_archive(tmp_path: Path):
    build_text = BUILD_SH.read_text(encoding="utf-8")
    fns = "\n".join(
        _extract_fn(build_text, name)
        for name in (
            "release_spark_lock_tokens",
            "release_spark_full_lock_csv",
            "release_record_touched_host",
            "release_load_staged_archive_marker",
            "release_cleanup_staged_archive",
            "release_verify_seed_lease_held",
            "release_cancel_remote_build",
            "release_drop_locks",
            "release_pending_cleanup",
        )
    )
    events = tmp_path / "events.log"
    archive = tmp_path / "release-stage" / "v11-123.tar.zst"
    partial = tmp_path / "release-stage" / ".v11-123.tar.zst.partial-123"
    archive.parent.mkdir()
    archive.write_bytes(b"tarzst")
    partial.write_bytes(b"partial")
    log_dir = tmp_path / "legs"
    log_dir.mkdir()
    (log_dir / "spark-staged-archive.path").write_text(
        f"local\t{archive}\t{partial}\n",
        encoding="utf-8",
    )
    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    (lock_dir / "granted.json").write_text('{"ticket_seq": 300}\n', encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "docker").write_text(
        f'#!/bin/sh\necho "docker $* lock_alive=$(kill -0 $LOCK_PID 2>/dev/null && echo 1 || echo 0)" >>"{events}"\n',
        encoding="utf-8",
    )
    (bin_dir / "docker").chmod(0o755)
    (bin_dir / "ssh").write_text(
        f'#!/bin/sh\necho "ssh $* lock_alive=$(kill -0 $LOCK_PID 2>/dev/null && echo 1 || echo 0)" >>"{events}"\n',
        encoding="utf-8",
    )
    (bin_dir / "ssh").chmod(0o755)
    ps_stub = bin_dir / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env bash
case "$*" in
  *"resource status"*)
    echo '{{"resources":[{{"name":"kakapo","capacity":3,"holders":[{{"seq":300,"slots":[0,1,2]}}]}},{{"name":"kakapo-gpu","capacity":1,"holders":[{{"seq":300,"slots":[0]}}]}}]}}'
    ;;
  *"resource drop"*)
    echo "drop $* lock_alive=$(kill -0 $LOCK_PID 2>/dev/null && echo 1 || echo 0)" >>"{events}"
    echo '{{"ok":true}}'
    ;;
  *"resource exec"*)
    echo "exec $* lock_alive=$(kill -0 $LOCK_PID 2>/dev/null && echo 1 || echo 0)" >>"{events}"
    ;;
esac
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

    script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
sleep 30 &
release_build_lock_pid=$!
export LOCK_PID=$release_build_lock_pid
release_peerswarm_bin="{ps_stub}"
release_build_lock_dir="{lock_dir}"
release_build_granted=1
release_build_ticket_seq=300
release_build_borrowed=0
export_mem_lease_active=1
export_mem_drop_deferred=0
build_lease_active=1
seed_lease_active=1
seed_host=kakapo
seed_lock_tokens_csv=kakapo,kakapo-gpu
touched_dist_hosts=(dodo kakapo)
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{log_dir}"
release_ssh_opts=(-o BatchMode=yes)
export_container=exp-300
remote_dir=/remote
COORDINATOR_DOCKER_INFERENCE=coord:pending-300
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-300
{fns}
trap release_pending_cleanup EXIT
exit 7
"""
    res = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 7
    assert not archive.exists()
    assert not partial.exists()
    assert not lock_dir.exists()
    ev_lines = events.read_text(encoding="utf-8").splitlines()
    assert ev_lines, "expected cleanup events"
    assert all("lock_alive=1" in line for line in ev_lines), ev_lines
    assert any("ssh " in line and "kakapo" in line for line in ev_lines), ev_lines
    assert any("exec " in line and "--locks dodo --exclusive --wait 60 --max-run 60" in line for line in ev_lines), ev_lines
    # kakapo was cleaned while still held under seed_lease_active, so no redundant exec for kakapo.
    assert not any("exec " in line and "--locks kakapo" in line for line in ev_lines), ev_lines


def test_per_host_distribution_two_pass_greedy_and_companion_locks(tmp_path: Path):
    build_text = BUILD_SH.read_text(encoding="utf-8")
    fns = "\n".join(
        _extract_fn(build_text, name)
        for name in (
            "release_spark_lock_tokens",
            "release_spark_full_lock_csv",
            "release_record_touched_host",
            "release_remove_touched_host",
            "release_load_staged_archive_marker",
            "release_run_per_host_exclusive",
        )
    )
    calls = tmp_path / "exec.log"
    busy_once = tmp_path / "dodo_busy_once"
    busy_once.write_text("1", encoding="utf-8")
    ps_stub = tmp_path / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env bash
echo "$*" >>"{calls}"
if [[ "$*" == *"--locks dodo "* && "$*" == *"--wait 0 "* && -f "{busy_once}" ]]; then
  rm -f "{busy_once}"
  exit 75
fi
exit 0
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

    script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_peerswarm_bin="{ps_stub}"
release_build_lock_timeout=600
release_host_op_script=/bin/true
repo_root="{REPO}"
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending
complete_spark_image=spark:complete
engine_commit=aaa
release_version=v11
sparkinfer_commit=bbb
source_manifest_sha256=""
spark_tp_roles="tp1,tp2"
release_staged_mode=sparknest
release_staged_archive=/mnt/sparknest/build-cache/release-stage/v11-1.tar.zst
release_staged_partial=""
release_leg_log_dir="{tmp_path}"
touched_dist_hosts=()
{fns}
release_run_per_host_exclusive load 600 release-build-dist ostrich dodo kakapo moa
echo "TOUCHED=${{touched_dist_hosts[*]}}"
release_run_per_host_exclusive promote 60 release-build-promote ostrich dodo kakapo moa
echo "AFTER_PROMOTE=${{touched_dist_hosts[*]-}}"
"""
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)
    assert "TOUCHED=ostrich kakapo moa dodo" in res.stdout
    assert "AFTER_PROMOTE=" in res.stdout
    lines = calls.read_text(encoding="utf-8").splitlines()
    # Load pass 1: 4 probes (--wait 0); Load pass 2: ONLY dodo (--wait 600).
    load_lines = [line for line in lines if "release-build-dist" in line]
    assert len(load_lines) == 5, load_lines
    assert "--locks ostrich --exclusive --wait 0 --max-run 600" in load_lines[0]
    assert "--locks dodo --exclusive --wait 0 --max-run 600" in load_lines[1]
    assert "--locks kakapo,kakapo-gpu --exclusive --wait 0 --max-run 600" in load_lines[2]
    assert "--locks moa --exclusive --wait 0 --max-run 600" in load_lines[3]
    assert "--locks dodo --exclusive --wait 600 --max-run 600" in load_lines[4]


def test_per_host_distribution_aborts_on_non_75_failure(tmp_path: Path):
    build_text = BUILD_SH.read_text(encoding="utf-8")
    fns = "\n".join(
        _extract_fn(build_text, name)
        for name in (
            "release_spark_lock_tokens",
            "release_spark_full_lock_csv",
            "release_record_touched_host",
            "release_remove_touched_host",
            "release_load_staged_archive_marker",
            "release_run_per_host_exclusive",
        )
    )
    ps_stub = tmp_path / "peerswarm"
    ps_stub.write_text("#!/usr/bin/env bash\nexit 17\n", encoding="utf-8")
    ps_stub.chmod(0o755)
    script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_peerswarm_bin="{ps_stub}"
release_build_lock_timeout=600
release_host_op_script=/bin/true
repo_root="{REPO}"
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending
complete_spark_image=spark:complete
engine_commit=aaa
release_version=v11
sparkinfer_commit=bbb
source_manifest_sha256=""
spark_tp_roles="tp1"
release_staged_mode=local
release_staged_archive=/tmp/a.tar.zst
release_staged_partial=""
release_leg_log_dir="{tmp_path}"
touched_dist_hosts=()
{fns}
release_run_per_host_exclusive load 600 release-build-dist ostrich dodo
"""
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert res.returncode == 2
    assert "load failed on ostrich (exit 17)" in res.stderr


def test_spark_host_op_load_fallback_cleanup_and_promote(tmp_path: Path):
    build_text = BUILD_SH.read_text(encoding="utf-8")
    write_fn = _extract_fn(build_text, "release_write_host_op_script")
    log_dir = tmp_path / "legs"
    log_dir.mkdir()
    ssh_log = tmp_path / "ssh.log"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "zstd").write_text("#!/bin/sh\necho ZSTD_DATA\n", encoding="utf-8")
    (bin_dir / "zstd").chmod(0o755)
    (bin_dir / "ssh").write_text(
        f"""#!/usr/bin/env bash
echo "$*" >>"{ssh_log}"
case "$*" in
  *"findmnt -no FSTYPE"*) exit 42 ;;
  *"docker image inspect"*"org.opencontainers.image.revision"*) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;;
  *"docker image inspect"*"org.opencontainers.image.version"*) echo v11 ;;
  *"docker image inspect"*"io.cuteafd.sparkinfer.revision"*) echo bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb ;;
  *"docker image inspect"*"spark_tp_roles"*) echo 'tp2;tp3' ;;
  *"docker image load"*) cat >/dev/null; [[ "${{FAIL_LOAD:-0}}" == 1 ]] && exit 9 || exit 0 ;;
  *) exit 0 ;;
esac
""",
        encoding="utf-8",
    )
    (bin_dir / "ssh").chmod(0o755)
    archive = tmp_path / "stage.tar.zst"
    archive.write_bytes(b"fake")

    gen = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", f'release_leg_log_dir="{log_dir}"\n{write_fn}\nrelease_write_host_op_script\necho "$release_host_op_script"'],
        capture_output=True,
        text=True,
        check=True,
    )
    op_script = gen.stdout.strip()
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "HOME": str(tmp_path)}

    # 1. sparknest load returns 42 -> streams from coordinator -> labels pass -> promote tags before rm.
    res = subprocess.run(
        [
            "bash", op_script, "load", "dodo", str(REPO),
            "spark:pending-1", "spark:v11", "a" * 40, "v11", "b" * 40, "", "tp2;tp3",
            "sparknest", str(archive),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    prom = subprocess.run(
        [
            "bash", op_script, "promote", "dodo", str(REPO),
            "spark:pending-1", "spark:v11", "a" * 40, "v11", "b" * 40, "", "tp2;tp3",
            "sparknest", str(archive),
        ],
        env=env,
        capture_output=True,
        text=True,
    )
    assert prom.returncode == 0, prom.stderr
    lines = ssh_log.read_text(encoding="utf-8").splitlines()
    assert any("docker tag 'spark:pending-1' 'spark:v11'" in line and "docker image rm 'spark:pending-1'" in line for line in lines)

    # 2. Failed load removes pending tag inside the host op before exiting non-zero.
    ssh_log.unlink()
    fail = subprocess.run(
        [
            "bash", op_script, "load", "dodo", str(REPO),
            "spark:pending-1", "spark:v11", "a" * 40, "v11", "b" * 40, "", "tp2;tp3",
            "local", str(archive),
        ],
        env={**env, "FAIL_LOAD": "1"},
        capture_output=True,
        text=True,
    )
    assert fail.returncode != 0
    fail_lines = ssh_log.read_text(encoding="utf-8").splitlines()
    assert any("docker image rm spark:pending-1" in line for line in fail_lines), fail_lines


def test_spark_export_telemetry_summary(tmp_path: Path):
    stats = tmp_path / "EXPORT_CACHE_STATS.spark.jsonl"
    stats.write_text(
        "\n".join(
            [
                json.dumps({"layer": "invocation", "event": "hit", "seconds": 0.4}),
                json.dumps({"layer": "invocation", "event": "miss", "seconds": 12.5, "first_diff": "image_id"}),
                json.dumps({"layer": "invocation", "event": "miss", "seconds": 7.5, "first_diff": "image_id"}),
                json.dumps({"layer": "invocation", "event": "bypassed", "seconds": 1.0}),
                json.dumps({"event": "programs", "hits": 5, "misses": 3, "uncacheable": 1, "unidentified": 2, "top_diff": "arch"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "telemetry.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SPARK_TEL_PY),
            "summarize",
            "--stats",
            str(stats),
            "--seed-host",
            "kakapo",
            "--release-hosts",
            "ostrich,dodo,emu,kiwi",
            "--release-version",
            "v11-test",
            "--engine-commit",
            "a" * 40,
            "--sparkinfer-commit",
            "b" * 40,
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["seed_host"] == "kakapo"
    assert payload["floated"] is True
    assert payload["invocation"] == {
        "hit": 1,
        "miss": 2,
        "bypassed": 1,
        "hit_seconds": 0.4,
        "miss_seconds": 20.0,
        "bypassed_seconds": 1.0,
    }
    assert payload["program"] == {"hit": 5, "miss": 3, "uncacheable": 1, "unidentified": 2}
    assert payload["cross_spark_warm_attribution"] == "unavailable_without_l2_cas"
    assert "seed=kakapo floated=true" in proc.stdout
    assert "miss_seconds=20.0s" in proc.stdout


def test_build_sh_enables_spark_kache_l2_and_decouples_seed():
    text = BUILD_SH.read_text(encoding="utf-8")
    assert "prepare aarch64 --spark-wip" in text
    assert "dry aarch64 --spark-wip" in text
    assert 'dist_targets=()' in text
    assert 'if [[ "$host" == "$seed_host" ]]; then' in text
    assert "RELEASE_BUILD_HOSTS[@]:1" not in text
    assert "release-build,export-mem,build,sparks:1" in text
