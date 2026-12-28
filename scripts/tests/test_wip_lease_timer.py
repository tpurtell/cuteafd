"""Build timers cover run time only; wip.sh lease waits neither trip them nor use peerswarm's default wait."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
WIP = (ROOT / "wip.sh").read_text()
SUPERVISOR = ROOT / "scripts/build/build-process.py"
SPEC = importlib.util.spec_from_file_location("wip_cards", ROOT / "scripts/bench/wip-cards.py")
cards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cards)

# Queued for 3 s (twice the timer), then 0.5 s of work.
QUEUED_THEN_WORK = 'touch "$CUTEAFD_BUILD_PAUSE_FILE"; sleep 3; rm -f "$CUTEAFD_BUILD_PAUSE_FILE"; sleep 0.5'


def test_supervisor_timer_stands_still_while_pause_file_exists(tmp_path):
    pause = tmp_path / "paused"
    command = ["bash", "-c", f'touch {pause}; sleep 3; rm -f {pause}; sleep 0.5']
    assert subprocess.run([sys.executable, str(SUPERVISOR), "--timeout", "1.5", "--pause-file", str(pause), "--", *command]).returncode == 0
    # Control: the same wait without the pause file trips the timer (exit 124).
    assert subprocess.run([sys.executable, str(SUPERVISOR), "--timeout", "1.5", "--", *command]).returncode == 124


def test_supervisor_timer_still_bounds_run_time(tmp_path):
    pause = tmp_path / "paused"
    assert subprocess.run([sys.executable, str(SUPERVISOR), "--timeout", "1", "--pause-file", str(pause), "--", "sleep", "30"]).returncode == 124


def test_run_build_long_lease_wait_does_not_trip_timer():
    assert cards.run_build(["bash", "-c", QUEUED_THEN_WORK], timeout=1.5) == 0
    assert cards.run_build(["bash", "-c", "sleep 30"], timeout=1) == 124


def test_run_build_pauses_through_nested_lease_wrappers_until_clock_resume():
    """build lease around legacy gpu1 lease around the build: both waits (3 s each) precede the grant."""
    resume = str(cards.CLOCK_RESUME)
    wrapper = 'sleep 1.5; exec "$@"'  # stands in for a queued lease: waits, then runs its command
    inner = ["bash", "-c", "[[ ! -e $CUTEAFD_BUILD_PAUSE_FILE ]] && sleep 0.5", "_"]
    nested = ["bash", "-c", wrapper, "_", "bash", "-c", wrapper, "_", resume, *inner]
    assert cards.run_build(nested, timeout=2) == 0
    # Control: a command not led by a wrapper is not paused and still times out.
    assert cards.run_build(["bash", "-c", "sleep 30"], timeout=1) == 124


def test_wip_cards_builds_use_named_run_timeout_without_extra_lease_budget():
    source = (ROOT / "scripts/bench/wip-cards.py").read_text()
    assert "timeout=14400" not in source and "BUILD_RUN_TIMEOUT_S +" not in source
    assert "timeout=BUILD_RUN_TIMEOUT_S" in source
    assert "build_cmd = [str(CLOCK_RESUME), 'nice'" in source


FAKE_PEERSWARM = r'''#!/usr/bin/env bash
# Queue, then grant: the command after "--" runs only once the lease is held.
[[ -e "$CUTEAFD_BUILD_PAUSE_FILE" ]] || { echo "timer not paused while queued" >&2; exit 90; }
printf '%s\n' "$*" >>"$CALLS"
while [[ "$1" != -- ]]; do shift; done
shift
"$@"
'''


def test_lease_exec_pauses_while_queued_and_resumes_at_grant(tmp_path):
    fake = tmp_path / "bin/peerswarm"
    fake.parent.mkdir()
    fake.write_text(FAKE_PEERSWARM)
    fake.chmod(0o755)
    pause = tmp_path / "paused"
    helpers = WIP[WIP.index("wip_clock_pause() {"):WIP.index("wip_build_resource_acquire() {")]
    script = f'''set -euo pipefail
repo_root={ROOT}
peerswarm_bin() {{ echo {fake}; }}
peerswarm_repo_root() {{ echo {ROOT}; }}
{helpers}
wip_lease_exec --locks build --wait 5 -- "$repo_root/scripts/build/clock-resume" bash -c '[[ ! -e "$CUTEAFD_BUILD_PAUSE_FILE" ]] && echo granted'
[[ ! -e "$CUTEAFD_BUILD_PAUSE_FILE" ]]
'''
    env = {**minimal_env(), "CUTEAFD_BUILD_PAUSE_FILE": str(pause), "CALLS": str(tmp_path / "calls")}
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "granted"
    assert f"--root {ROOT} resource exec --locks build --wait 5" in (tmp_path / "calls").read_text()


def _logical_lines():
    return re.sub(r"\\\n\s*", " ", WIP).splitlines()


def test_every_wip_lease_request_has_an_explicit_wait():
    lines = _logical_lines()
    direct = [line for line in lines if "resource exec" in line and not line.lstrip().startswith("#")]
    assert len(direct) == 1 and direct[0].lstrip().startswith('"$(peerswarm_bin)"')  # only wip_lease_exec itself
    for index, line in enumerate(lines):
        if re.match(r"\s*(local -a args=\(|wip_lease_exec )", line) and "--locks" in line:
            statement = line + (lines[index + 1] if "--wait" not in line else "")
            assert "--wait" in statement, line
            if line.lstrip().startswith("wip_lease_exec"):
                assert "clock-resume" in line, line
    assert sum("wip_lease_exec" in line and "--locks" in line for line in lines) >= 3


def test_export_leases_use_the_export_wait_knob():
    lines = _logical_lines()
    for owner in ("wip-rust", "wip-native"):
        line = next(line for line in lines if f'--owner "{owner}"' in line)
        assert '--wait "${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}"' in line, owner


def test_every_wip_lease_request_passes_max_run():
    """#1555: every WIP resource hold and resource exec call in wip.sh passes --max-run
    so WIP builds qualify for bounded backfill into idle Spark/build gaps."""
    lines = _logical_lines()

    # 1. Confirm host leases live in wip.sh, not inside-container build-wip-artifacts.sh.
    inner_script = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    assert "resource hold" not in inner_script and "resource exec" not in inner_script

    # 2. The single `resource hold` site (wip_build_resource_acquire) must pass --max-run and --stop-grace.
    hold_indices = [i for i, line in enumerate(lines) if "resource hold" in line and not line.lstrip().startswith("#")]
    assert len(hold_indices) == 1, hold_indices
    hold_block = "\n".join(lines[hold_indices[0] : hold_indices[0] + 6])
    assert '--max-run "$wip_seed_max_run_s"' in hold_block, hold_block
    assert "--stop-grace 80" in hold_block, hold_block

    # 3. Every `wip_lease_exec` / `local -a args=(... --locks ...)` request must pass --max-run.
    exec_count = 0
    for index, line in enumerate(lines):
        if re.match(r"\s*(local -a args=\(|wip_lease_exec )", line) and "--locks" in line:
            statement = " ".join(lines[index : index + 3])
            assert "--max-run" in statement, statement
            exec_count += 1
    assert exec_count >= 5, f"expected >= 5 wip_lease_exec lock requests, found {exec_count}"

    for owner in ("wip-rust", "wip-native"):
        line = next(line for line in lines if f'--owner "{owner}"' in line)
        assert '--max-run "$wip_build_max_run_s"' in line, owner


def test_build_max_run_default_override_and_invalid_refusal(tmp_path):
    """Build/seed max-run defaults cover inner 7200s timeouts (7500s exec, 9000s seed hold),
    honor CUTEAFD_WIP_BUILD_MAX_RUN_S / CUTEAFD_WIP_SEED_MAX_RUN_S overrides, and fail closed on invalid values."""
    helpers = WIP[WIP.index("wip_clock_pause() {"):WIP.index("wip_build_resource_acquire() {")]
    base = (
        "set -euo pipefail\n"
        'release_die() { echo "$*" >&2; exit 2; }\n'
        f"{helpers}\n"
        'wip_validate_build_max_run\n'
        'printf "%s %s\\n" "$wip_build_max_run_s" "$wip_seed_max_run_s"\n'
    )
    # Default (unset and empty) -> 7500 (single-step exec) and 9000 (whole-lifecycle seed hold)
    for override in (None, ""):
        env = minimal_env()
        env.pop("CUTEAFD_WIP_BUILD_MAX_RUN_S", None)
        env.pop("CUTEAFD_WIP_SEED_MAX_RUN_S", None)
        if override is not None:
            env["CUTEAFD_WIP_BUILD_MAX_RUN_S"] = override
            env["CUTEAFD_WIP_SEED_MAX_RUN_S"] = override
        res = subprocess.run(["bash", "-c", base], env=env, capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert res.stdout.strip() == "7500 9000"

    # Single knob CUTEAFD_WIP_BUILD_MAX_RUN_S overrides both when CUTEAFD_WIP_SEED_MAX_RUN_S is unset
    res = subprocess.run(
        ["bash", "-c", base],
        env={**minimal_env(), "CUTEAFD_WIP_BUILD_MAX_RUN_S": "3600"},
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "3600 3600"

    # Seed-specific override leaves single-step coordinator default intact (or pairs cleanly with explicit build override)
    res_seed = subprocess.run(
        ["bash", "-c", base],
        env={**minimal_env(), "CUTEAFD_WIP_SEED_MAX_RUN_S": "10800"},
        capture_output=True,
        text=True,
    )
    assert res_seed.returncode == 0, res_seed.stderr
    assert res_seed.stdout.strip() == "7500 10800"

    # Invalid values -> fail closed (exit 2) for both env vars
    for var in ("CUTEAFD_WIP_BUILD_MAX_RUN_S", "CUTEAFD_WIP_SEED_MAX_RUN_S"):
        for bad in ("0", "-1", "-5400", "90m", "5400s", "5400.5", "05400", "abc", " 5400"):
            res = subprocess.run(
                ["bash", "-c", base],
                env={**minimal_env(), var: bad},
                capture_output=True,
                text=True,
            )
            assert res.returncode == 2, (var, bad, res.returncode, res.stdout, res.stderr)
            assert f"{var} must be positive integer seconds" in res.stderr, (var, bad, res.stderr)

    # Startup validation in wip.sh itself also refuses invalid values before any Docker/SSH work.
    for var in ("CUTEAFD_WIP_BUILD_MAX_RUN_S", "CUTEAFD_WIP_SEED_MAX_RUN_S"):
        res_cli = subprocess.run(
            ["bash", str(ROOT / "wip.sh"), "--wip-supervised", "--dry-run"],
            env={**minimal_env(), var: "90m"},
            capture_output=True,
            text=True,
        )
        assert res_cli.returncode == 2, (var, res_cli.returncode, res_cli.stdout, res_cli.stderr)
        assert f"{var} must be positive integer seconds" in res_cli.stderr


def test_coordinator_build_phases_pass_max_run_and_report_124_without_retry(tmp_path):
    """build_coordinator passes --max-run to wip-rust and wip-native, does not retry exit 124 on rust,
    and reports a clear --max-run overrun error on both phases."""
    helpers = WIP[WIP.index("wip_clock_pause() {"):WIP.index("wip_build_resource_acquire() {")]
    build_coord = subprocess.run(
        ["awk", "/^build_coordinator\\(\\) \\{/,/^}/", str(ROOT / "wip.sh")],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    ps_log = tmp_path / "ps.calls"
    (stub_bin / "peerswarm").write_text(
        r'''#!/usr/bin/env bash
printf '%s\n' "$*" >>"$PS_LOG"
exit "${STUB_PS_EXIT:-0}"
''',
        encoding="utf-8",
    )
    (stub_bin / "peerswarm").chmod(0o755)
    (stub_bin / "docker").write_text(
        r'''#!/usr/bin/env bash
case "$1" in
  image) echo sha256:0000 ;;
  inspect) echo 103079215104 ;;
  exec) exit 0 ;;
esac
''',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)

    def _run_phase(phase: str, *, max_run: str | None = None, ps_exit: int = 0):
        ps_log.unlink(missing_ok=True)
        harness = (
            f'set -euo pipefail\nrepo_root="{ROOT}"\n'
            f'peerswarm_bin() {{ echo "{stub_bin / "peerswarm"}"; }}\n'
            f'peerswarm_repo_root() {{ echo "{ROOT}"; }}\n'
            'release_die() { echo "$*" >&2; exit 2; }\n'
            "sync_local_source() { :; }\n"
            "native_store_sync() { :; }\n"
            "native_store_has() { return 1; }\n"
            "wip_coordinator_native_locks() { echo build,export-mem; }\n"
            "wip_exec() { :; }\n"
            "role=coordinator; slot=s1; state_dir=/tmp/none; coordinator_container=wip-box\n"
            "COORDINATOR_DOCKER_DEV=img; bf16_families=; audio_aot=OFF; wip_program_family=deepseek_v41\n"
            "wip_coordinator_expert_families=\n"
            f"{helpers}\n{build_coord}\n"
            f"build_coordinator {phase} /tmp/src\n"
        )
        env = {
            **minimal_env(),
            "PATH": f"{stub_bin}:{os.environ['PATH']}",
            "CUTEAFD_WIP_BUILD_SLOT": "on",
            "PS_LOG": str(ps_log),
            "STUB_PS_EXIT": str(ps_exit),
        }
        env.pop("CUTEAFD_WIP_BUILD_MAX_RUN_S", None)
        if max_run is not None:
            env["CUTEAFD_WIP_BUILD_MAX_RUN_S"] = max_run
        res = subprocess.run(["bash", "-c", harness], env=env, capture_output=True, text=True, timeout=30)
        calls = ps_log.read_text(encoding="utf-8").splitlines() if ps_log.exists() else []
        return res, calls

    # Rust phase default + override + exit 124 without retry (mentions both --max-run and inner 7200s timeout)
    res_ok, calls_ok = _run_phase("rust")
    assert res_ok.returncode == 0, res_ok.stderr
    assert len(calls_ok) == 1 and "--max-run 7500" in calls_ok[0] and "--owner wip-rust" in calls_ok[0]

    res_124, calls_124 = _run_phase("rust", max_run="1800", ps_exit=124)
    assert res_124.returncode == 2
    assert len(calls_124) == 1, f"rust phase must not retry after --max-run exit 124: {calls_124}"
    assert "--max-run 1800" in calls_124[0]
    assert "1800s --max-run lease bound" in res_124.stderr
    assert "inner 7200s build-process.py timeout" in res_124.stderr
    assert "CUTEAFD_WIP_BUILD_MAX_RUN_S" in res_124.stderr

    # Native phase default + override + exit 124 (mentions both --max-run and inner 7200s timeout)
    res_nat_ok, calls_nat_ok = _run_phase("native")
    assert res_nat_ok.returncode == 0, res_nat_ok.stderr
    assert len(calls_nat_ok) == 1 and "--max-run 7500" in calls_nat_ok[0] and "--owner wip-native" in calls_nat_ok[0]

    res_nat_124, calls_nat_124 = _run_phase("native", max_run="2400", ps_exit=124)
    assert res_nat_124.returncode == 2
    assert len(calls_nat_124) == 1 and "--max-run 2400" in calls_nat_124[0]
    assert "timed out on build,export-mem" in res_nat_124.stderr
    assert "2400s --max-run lease bound" in res_nat_124.stderr
    assert "inner 7200s build-process.py timeout" in res_nat_124.stderr
    assert "CUTEAFD_WIP_BUILD_MAX_RUN_S" in res_nat_124.stderr
