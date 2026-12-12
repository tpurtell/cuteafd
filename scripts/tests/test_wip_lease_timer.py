"""Build timers cover run time only; wip.sh lease waits neither trip them nor use peerswarm's default wait."""
import importlib.util
import os
from pathlib import Path
import re
import subprocess
import sys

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
    env = {**os.environ, "CUTEAFD_BUILD_PAUSE_FILE": str(pause), "CALLS": str(tmp_path / "calls")}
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
