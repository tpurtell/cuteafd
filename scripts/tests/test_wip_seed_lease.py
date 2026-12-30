"""Offline regressions for LAN seed ownership across WIP preparation and reads."""
import json
import os
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
WIP = (ROOT / "wip.sh").read_text()
HELPERS = WIP[WIP.index("# The seed Spark's lock:"):WIP.index("\n\ndocker info")]
READ = WIP[WIP.index("wip_read_seed_artifact() {"):WIP.index("# Fetch the verified SM121")]
REMOVE = WIP[WIP.index("remove_wip_containers() {"):WIP.index("# Refuse root-owned trees before removing containers")]
DISTRIBUTE = WIP[WIP.index("wip_distribute_locks() {"):WIP.index("wip_build_selected_roles() {")]


@pytest.fixture
def fixture(tmp_path):
    # External fake holder publishes an atomic ready file only after the grant
    # marker; its teardown records release and never contacts any real host.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    active = tmp_path / "active"
    holder = bin_dir / "peerswarm"
    holder.write_text(r'''#!/usr/bin/env python3
import json, os, pathlib, signal, sys, time
args=sys.argv[1:]
log=pathlib.Path(os.environ["CALLS"])
active=pathlib.Path(os.environ["ACTIVE"])
def record(s):
    with log.open("a") as f: f.write(s+"\n")
assert "resource" in args and "--probe-ssh" not in args and "pick" not in args
if "hold" in args:
    argv_log = os.environ.get("ARGV_LOG", "")
    if argv_log:
        with pathlib.Path(argv_log).open("a") as f:
            f.write(json.dumps(args) + "\n")
    lock=args[args.index("--locks")+1] if "--locks" in args else os.environ.get("WINNER","cassowary")
    record("request "+lock)
    if lock in os.environ.get("DENIED","").split(","): sys.exit(75)
    time.sleep(.04)
    counted=lock=="sparks:1"
    if counted and "--exclusive" in args: sys.exit("exclusive counted pool request")
    if counted: lock=os.environ.get("WINNER","kiwi")
    host=lock
    grant={"ticket_seq":42,"resources":[lock],"host":host}
    if counted:
        res_list = [host, f"{host}-gpu"] if (os.environ.get("COMPANION_GPU") == "1" and host in ("kakapo", "cassowary")) else [host]
        grant.update(resources=res_list,granted_locks=res_list,pool_grants={"sparks":[host]})
        slots_mode = os.environ.get("SLOTS_MODE", "")
        if host in ("kakapo", "cassowary"):
            if slots_mode == "partial":
                grant["slots"] = {host: [0], f"{host}-gpu": [0]}
            elif slots_mode == "full":
                grant["slots"] = {host: [0, 1, 2], f"{host}-gpu": [0]}
            elif slots_mode == "non_dict":
                grant["slots"] = [0, 1, 2]
            elif slots_mode == "missing_gpu":
                grant["slots"] = {host: [0, 1, 2]}
            elif slots_mode == "missing_seed":
                grant["slots"] = {f"{host}-gpu": [0]}
            elif slots_mode == "bad_gpu":
                grant["slots"] = {host: [0, 1, 2], f"{host}-gpu": [99]}
            elif slots_mode == "dup_gpu":
                grant["slots"] = {host: [0, 1, 2], f"{host}-gpu": [0, 0]}
            elif slots_mode == "bool_gpu":
                grant["slots"] = {host: [0, 1, 2], f"{host}-gpu": [True]}
            elif slots_mode == "bad_seed":
                grant["slots"] = {host: [0, 1, 9], f"{host}-gpu": [0]}
            elif slots_mode == "bool_seed":
                grant["slots"] = {host: [0, 1, True], f"{host}-gpu": [0]}
        if os.environ.get("BAD_GRANT")=="pool": grant["pool_grants"]["sparks"]=["dodo"]
    if os.environ.get("BAD_GRANT")=="1": grant["host"]="foreign"
    ready=pathlib.Path(args[args.index("--ready-file")+1])
    active.write_text(lock)
    record("grant "+lock)
    temp=ready.with_suffix(".tmp")
    temp.write_text(json.dumps(grant))
    temp.replace(ready)
    def stop(*_):
        active.unlink(missing_ok=True)
        ev = os.environ.get("EVENTS_FILE", "")
        if ev:
            with pathlib.Path(ev).open("a") as f: f.write("RELEASED\n")
        record("release "+lock)
        sys.exit(124 if overran_flag[0] else 0)
    overran_flag = [False]
    signal.signal(signal.SIGTERM,stop)
    expire_grace_after = os.environ.get("EXPIRE_GRACE_AFTER", "")
    if expire_grace_after:
        ev = os.environ.get("EVENTS_FILE", "")
        if ev:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                p = pathlib.Path(ev)
                if p.exists() and "STARTED" in p.read_text():
                    break
                time.sleep(0.02)
        time.sleep(float(expire_grace_after))
        overran_flag[0] = True
        max_run_arg = args[args.index("--max-run")+1] if "--max-run" in args else "1"
        grace_arg = args[args.index("--stop-grace")+1] if "--stop-grace" in args else "80"
        sys.stderr.write(
            f"peerswarm resource: --max-run {max_run_arg}s exceeded for ticket #42; "
            f"holding lease up to {grace_arg}s stop grace while caller tears down\n"
        )
        sys.stderr.flush()
        while True: time.sleep(.05)
    expire_after = os.environ.get("EXPIRE_AFTER", "")
    if expire_after:
        time.sleep(float(expire_after))
        active.unlink(missing_ok=True)
        record("expire "+lock)
        sys.exit(124)
    while True: time.sleep(.05)
elif "exec" in args:
    lock=args[args.index("--locks")+1]
    record("request-exec "+lock)
    if os.environ.get("DENY_EXEC")=="1" or lock in os.environ.get("DENIED","").split(","): sys.exit(75)
    active.write_text(lock)
    record("grant-exec "+lock)
    import subprocess
    try: sys.exit(subprocess.run(args[args.index("--")+1:]).returncode)
    finally:
        active.unlink(missing_ok=True)
        record("release-exec "+lock)
else: sys.exit(91)
''')
    holder.chmod(0o700)
    ssh = bin_dir / "ssh"
    ssh.write_text(r'''#!/bin/bash
set -eu
while [[ "$1" == -* ]]; do
  case "$1" in -o) shift 2;; *) shift;; esac
done
host="$1"; shift
printf 'ssh %s %s\n' "$host" "$*" >>"$CALLS"
if [[ -n "${EVENTS_FILE:-}" && "$*" == "docker image rm "* ]]; then
  printf 'CLEANUP_SSH %s %s\n' "$host" "$*" >>"$EVENTS_FILE"
fi
if [[ "$host" == kakapo || "$host" == cassowary ]]; then
  [[ -e "$ACTIVE" ]] && [[ ",$(cat "$ACTIVE")," == *",$host,"* ]] || {
    echo "UNLEASED $host" >>"$CALLS"; exit 92;
  }
fi
if [[ "$*" == *'.State.Running'* ]]; then
  echo false
elif [[ "$*" == *'io.cuteafd.wip-cpu-seed'* ]]; then
  echo 1:0
elif [[ -n "${TEST_FP:-}" && "$*" == *FINGERPRINT* ]]; then
  echo "$TEST_FP"
elif [[ "$*" == *'test -d'* || "$*" == *'FINGERPRINT'* ]]; then
  [[ "$host" == "${SOURCE_HOST:-none}" ]]
elif [[ "$*" == *'cat '* ]]; then
  printf '{"fixture":true}\n'
fi
''')
    ssh.chmod(0o700)
    env = {"PATH": f"{bin_dir}:/usr/bin:/bin", "CALLS": str(calls), "ACTIVE": str(active), "REPO_ROOT": str(ROOT),
           "TMPDIR": str(tmp_path), "STATE": str(tmp_path / "state"), "HOME": str(tmp_path)}
    return env, calls, tmp_path


PRELUDE = r'''
set -euo pipefail
release_die() { echo "$*" >&2; exit 2; }
release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }
release_validate_host_value() { [[ "$2" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || release_die "bad host"; }
peerswarm_bin() { command -v peerswarm; }
peerswarm_repo_root() { echo /fixture; }
sleep() { command sleep .02; }
release_lan_seed_hosts=(kakapo cassowary)
wip_hosts=(ostrich rhea)
seed_host="${REQUESTED:-kakapo}"
seed_explicit="${EXPLICIT:-0}"
wip_spark_leg="${SPARK_LEG:-1}"
role="${ROLE:-both}"
from_slot="${FROM_SLOT:-}"
slot=target
spark_container=cuteafd-spark-expert-wip-fixture
state_dir="$STATE"
repo_root="$REPO_ROOT"
WIP_INSTANCE=fixture
wip_set_up=0
mkdir -p "$state_dir"
'''


def run(fixture, body, **overrides):
    env, calls, _ = fixture
    result = subprocess.run(["bash", "-c", PRELUDE + HELPERS + "\n" + READ + "\n" + DISTRIBUTE + "\n" + body],
                            env={**env, **overrides}, capture_output=True, text=True, timeout=15)
    trace = calls.read_text().splitlines() if calls.exists() else []
    assert not any("UNLEASED" in line for line in trace), trace
    return result, trace


def test_pool_winner_is_only_remote_seed_after_grant(fixture):
    # Original preferred seed is busy; the authoritative pool grant chooses
    # cassowary. Image/transport/container phases see only this winner.
    result, trace = run(fixture, r'''
wip_prepare_seed_access
wip_require_lan_seed_lease "$seed_host"
[[ "$seed_host" == cassowary ]]
[[ "${wip_container_hosts[*]}" == "cassowary ostrich rhea" ]]
[[ "${wip_target_hosts[*]}" == "ostrich rhea" ]]
ssh "$seed_host" docker image inspect
ssh "$seed_host" docker run
wip_build_resource_release
''', WINNER="cassowary")
    assert result.returncode == 0, result.stderr
    assert trace == ["request cassowary", "grant cassowary", "ssh cassowary docker image inspect",
                     "ssh cassowary docker run", "release cassowary"]


@pytest.mark.parametrize("remote, removed", [("1", ["cassowary", "ostrich", "rhea"]), ("0", [])])
def test_container_removal_does_not_wait_for_the_lease_holder(fixture, remote, removed):
    # The holder of the seed's lease is a background child that ends with the script. The removals (one of them fails)
    # must all be over when the function returns, the lease must not. A watchdog ends a run that waits for the holder.
    result, trace = run(fixture, REMOVE + r'''
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_prepare_seed_access
(/bin/sleep 5; kill -TERM $$) >/dev/null 2>&1 & watchdog=$!
docker() { :; }
ssh() { /bin/sleep .3; printf 'removed %s\n' "$3" >>"$CALLS"; [[ "$3" != ostrich ]]; }
coordinator_container=fixture recreate_local=1 recreate_remote="$REMOTE"
remove_wip_containers
printf 'returned, lease %s\n' "$(cat "$ACTIVE")" >>"$CALLS"
kill "$watchdog"
''', WINNER="cassowary", REMOTE=remote)
    assert result.returncode == 0, (result.stderr, trace)
    assert sorted(trace[2:-2]) == [f"removed {host}" for host in removed]
    assert trace[-2:] == ["returned, lease cassowary", "release cassowary"]


@pytest.mark.parametrize("overrides", [{"DENIED": "cassowary"}, {"BAD_GRANT": "1"}])
def test_denied_or_malformed_grant_never_contacts_seed(fixture, overrides):
    result, trace = run(fixture, "wip_prepare_seed_access\nssh \"$seed_host\" docker run", **overrides)
    assert result.returncode != 0
    assert not any(line.startswith("ssh ") for line in trace)
    assert not Path(fixture[0]["ACTIVE"]).exists()


def test_recorded_clone_queues_exact_source_and_legacy_probe_skips_busy(fixture):
    root = Path(fixture[0]["STATE"]) / "slots/source"
    root.mkdir(parents=True)
    (root / "seed-host").write_text("cassowary\n")
    result, trace = run(fixture, r'''
wip_prepare_seed_access
[[ "$seed_host" == cassowary && "$seed_explicit" == 1 ]]
wip_build_resource_release
''', ROLE="coordinator", FROM_SLOT="source", SOURCE_HOST="cassowary")
    assert result.returncode == 0, result.stderr
    assert trace[:2] == ["request cassowary", "grant cassowary"]
    assert trace[2].startswith("ssh cassowary ")
    assert trace[3] == "release cassowary"


@pytest.mark.parametrize("other_source", ["kakapo", "ostrich"])
def test_denied_recorded_clone_never_probes_other_host(fixture, other_source):
    root = Path(fixture[0]["STATE"]) / "slots/source"
    root.mkdir(parents=True)
    (root / "seed-host").write_text("cassowary\n")
    result, trace = run(fixture, "wip_prepare_seed_access",
                        ROLE="coordinator", FROM_SLOT="source", SOURCE_HOST=other_source, DENIED="cassowary")
    assert result.returncode != 0
    assert "required source WIP seed lease unavailable" in result.stderr
    assert trace == ["request cassowary"]


def test_explicit_clone_conflict_with_record_fails_before_any_contact(fixture):
    root = Path(fixture[0]["STATE"]) / "slots/source"
    root.mkdir(parents=True)
    (root / "seed-host").write_text("cassowary\n")
    result, trace = run(fixture, "wip_prepare_seed_access",
                        ROLE="coordinator", FROM_SLOT="source", REQUESTED="kakapo", EXPLICIT="1")
    assert result.returncode != 0
    assert "conflicts with --from-slot" in result.stderr
    assert not trace


def test_recorded_source_missing_after_grant_never_uses_replica(fixture):
    root = Path(fixture[0]["STATE"]) / "slots/source"
    root.mkdir(parents=True)
    (root / "seed-host").write_text("cassowary\n")
    result, trace = run(fixture, "wip_prepare_seed_access",
                        ROLE="coordinator", FROM_SLOT="source", SOURCE_HOST="ostrich")
    assert result.returncode != 0
    assert trace[:2] == ["request cassowary", "grant cassowary"]
    assert trace[2].startswith("ssh cassowary ")
    assert trace[3:] == ["release cassowary"]


def test_denied_explicit_clone_without_record_never_probes_other_host(fixture):
    result, trace = run(fixture, "wip_prepare_seed_access",
                        ROLE="coordinator", FROM_SLOT="source", SOURCE_HOST="ostrich", REQUESTED="cassowary",
                        EXPLICIT="1", DENIED="cassowary")
    assert result.returncode != 0
    assert "required source WIP seed lease unavailable" in result.stderr
    assert trace == ["request cassowary"]


@pytest.mark.parametrize("record", ["", "cassowary extra", "../cassowary", "-bad"])
@pytest.mark.parametrize("clone", [True, False])
def test_invalid_record_rejected_before_any_lease_or_remote_contact(fixture, record, clone):
    slot = "source" if clone else "target"
    root = Path(fixture[0]["STATE"]) / "slots" / slot
    root.mkdir(parents=True)
    (root / "seed-host").write_text(record + "\n")
    args = {"FROM_SLOT": "source", "ROLE": "coordinator"} if clone else {"ROLE": "coordinator", "SPARK_LEG": "0"}
    result, trace = run(fixture, "wip_prepare_seed_access", **args)
    assert result.returncode != 0
    assert not trace


def test_legacy_clone_probes_only_granted_candidates(fixture):
    result, trace = run(fixture, r'''
wip_prepare_seed_access
[[ "$seed_host" == cassowary ]]
wip_build_resource_release
''', ROLE="coordinator", FROM_SLOT="source", SOURCE_HOST="cassowary", DENIED="kakapo")
    assert result.returncode == 0, result.stderr
    assert trace[0] == "request kakapo"
    assert trace[1:3] == ["request cassowary", "grant cassowary"]
    assert trace[3].startswith("ssh cassowary ")
    assert trace[4] == "release cassowary"


def test_coordinator_only_fresh_slot_does_not_probe_busy_seed(fixture):
    result, trace = run(fixture, r'''
wip_prepare_seed_access
[[ "$wip_spark_leg" == 0 ]]
''', ROLE="coordinator", SPARK_LEG="0", DENIED="kakapo")
    assert result.returncode == 0, result.stderr
    assert trace == ["request kakapo"]


def test_late_seed_artifact_read_is_granted_and_bytes_are_clean(fixture):
    result, trace = run(fixture, r'''
wip_read_seed_artifact slots/target/spark-expert/PROGRAMS.json "$state_dir/receipt"
cat "$state_dir/receipt"
''', REQUESTED="cassowary")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"fixture": True}
    assert trace[:2] == ["request-exec cassowary", "grant-exec cassowary"]
    assert trace[2].startswith("ssh cassowary ")
    assert trace[3] == "release-exec cassowary"


def test_serving_seed_keeps_fabric_host_and_no_lan_lease(fixture):
    result, trace = run(fixture, r'''
wip_prepare_seed_access
[[ -z "${wip_build_resource_pid:-}" ]]
wip_build_resource_acquire
[[ "$seed_host" == ostrich ]]
wip_build_resource_release
''', REQUESTED="ostrich", EXPLICIT="1")
    assert result.returncode == 0, result.stderr
    assert trace == ["request sparks", "grant sparks", "release sparks"]


def test_first_seed_host_access_precedes_all_remote_preparation():
    assert "resource pick" not in WIP and "--probe-ssh" not in WIP
    top = WIP[WIP.index("trap wip_build_resource_release EXIT\ntrap 'exit 143'"): ]
    assert top.index("\nwip_prepare_seed_access\n") < top.index("release_configure_ssh_transport") < top.index("build_supervise 'WIP dev image'")
    assert WIP.index("\nwip_prepare_seed_access\n") < WIP.index("\nwip_pin_dev_images\n") < WIP.index("\nensure_local_container\n")
    flow = WIP[WIP.index("wip_build_selected_roles() {"):WIP.index("\nwip_build_selected_roles\n")]
    assert "if ((early_seed == 0)); then" in flow
    assert flow.index("wip_build_resource_release") < flow.index("wip_distribute_sealed_expert")
    distribution = WIP[WIP.index("wip_distribute_leased_seed() ("):WIP.index("wip_distribute_sealed_expert() (")]
    assert "ssh " not in distribution and "wip_lease_exec " in distribution
    assert all(signal in distribution for signal in ("TERM", "INT", "HUP"))
    child = WIP[WIP.index("wip_distribute_seed_child() ("):WIP.index("wip_distribute_leased_seed() (")]
    assert "timeout --kill-after=2 30 ssh -o BatchMode=yes -o ConnectTimeout=10" in child


def test_cpu_seed_container_uses_no_cdi_and_refuses_unverified_legacy():
    # Execute the exact GPU argument branch with a mock CDI helper.
    block = WIP[WIP.index("gpu_args=()\nif [[ \"$cpu_only\""):WIP.index("\nargs=(\n  run -d", WIP.index("gpu_args=()\nif [[ \"$cpu_only\""))]
    for cpu in ("0", "1"):
        result = subprocess.run(["bash", "-euc", r'''cuteafd_cdi_gpu_args() {
  CUTEAFD_CDI_ARGS=(--device nvidia.com/gpu=all)
}
cpu_only="$1"
''' + block + '\nprintf "%s\\n" "${gpu_args[@]}"', "fixture", cpu], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        if cpu == "1":
            assert "nvidia.com/gpu" not in result.stdout and "NVIDIA_VISIBLE_DEVICES=void" in result.stdout
            assert "io.cuteafd.wip-cpu-seed=1" in result.stdout
        else:
            assert "nvidia.com/gpu=all" in result.stdout
    check = WIP[WIP.index("if docker container inspect \"$container\" >/dev/null 2>&1; then", WIP.index("cpu_only=\"${15:?")):]
    assert check.index("io.cuteafd.wip-cpu-seed") < check.index('|| docker start "$container"')
    assert "--seed $(hostname -s) --role expert --refresh-containers" in check


@pytest.mark.parametrize("denied,failing", [(True, False), (False, True), (False, False)])
def test_lan_distribution_enters_combined_grant_and_stops_on_error(fixture, denied, failing):
    result, trace = run(fixture, r'''
wip_target_hosts=(ostrich rhea)
wip_check_expert_readiness() { ssh "$seed_host" check; }
distribute_expert_slot() {
  ssh "$seed_host" transfer
  [[ "${FAIL_TRANSFER:-0}" != 1 ]]
}
wip_distribute_sealed_expert
''', REQUESTED="cassowary", DENY_EXEC="1" if denied else "0",
                        FAIL_TRANSFER="1" if failing else "0")
    assert (result.returncode == 0) == (not denied and not failing), result.stderr
    assert trace[0] == "request-exec cassowary,rhea,sparks"
    assert not list(fixture[2].glob("cuteafd-wip-distribute.*"))
    if denied:
        assert len(trace) == 1
    else:
        assert trace[1] == "grant-exec cassowary,rhea,sparks"
        assert any("docker start" in line for line in trace)
        assert trace[-2].startswith("ssh cassowary docker stop")
        assert trace[-1] == "release-exec cassowary,rhea,sparks"


def test_early_lease_released_before_coordinator_cpu_slot(fixture):
    flow = WIP[WIP.index("wip_build_selected_roles() {"):WIP.index("\nwip_build_selected_roles\n")]
    result, trace = run(fixture, flow + r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() { wip_require_lan_seed_lease "$seed_host"; ssh "$seed_host" expert; }
wip_retain_counterpart() { :; }
build_coordinator() {
  [[ ! -e "$ACTIVE" ]]
  printf 'coordinator %s\n' "$1" >>"$CALLS"
}
wip_distribute_sealed_expert() {
  [[ ! -e "$ACTIVE" ]]
  echo distribution >>"$CALLS"
}
wip_build_selected_roles
''')
    assert result.returncode == 0, result.stderr
    assert trace.index("release cassowary") < trace.index("coordinator rust") < trace.index("distribution") < trace.index("coordinator native")


def test_seed_hold_passes_max_run_default_override_and_refuses_invalid(fixture):
    """#1555: wip_build_resource_acquire passes --max-run (default 9000s, independently
    configurable via CUTEAFD_WIP_SEED_MAX_RUN_S and unaffected by CUTEAFD_WIP_BUILD_MAX_RUN_S)
    and --stop-grace 80, and fails closed on invalid values."""
    argv_log = fixture[2] / "hold-argv.jsonl"

    # 1. Pool mode default -> --max-run 9000 --stop-grace 80
    result, _ = run(fixture, "wip_prepare_seed_access\nwip_build_resource_release",
                    WINNER="cassowary", ARGV_LOG=str(argv_log))
    assert result.returncode == 0, result.stderr
    entries = [json.loads(line) for line in argv_log.read_text().splitlines()]
    assert len(entries) == 1
    args = entries[0]
    assert args[args.index("--max-run") + 1] == "9000"
    assert args[args.index("--stop-grace") + 1] == "80"
    assert "--pool" in args

    # 2. Setting CUTEAFD_WIP_BUILD_MAX_RUN_S alone MUST NOT silently shrink the whole-lifecycle seed hold!
    argv_log.unlink()
    result, _ = run(fixture, "wip_build_resource_acquire\nwip_build_resource_release",
                    REQUESTED="ostrich", EXPLICIT="1",
                    CUTEAFD_WIP_BUILD_MAX_RUN_S="3600", ARGV_LOG=str(argv_log))
    assert result.returncode == 0, result.stderr
    args = json.loads(argv_log.read_text().splitlines()[0])
    assert args[args.index("--locks") + 1] == "sparks"
    assert args[args.index("--max-run") + 1] == "9000"
    assert args[args.index("--stop-grace") + 1] == "80"

    # 2b. Explicit CUTEAFD_WIP_SEED_MAX_RUN_S overrides the seed hold cleanly
    argv_log.unlink()
    result, _ = run(fixture, "wip_build_resource_acquire\nwip_build_resource_release",
                    REQUESTED="ostrich", EXPLICIT="1",
                    CUTEAFD_WIP_BUILD_MAX_RUN_S="3600", CUTEAFD_WIP_SEED_MAX_RUN_S="10800",
                    ARGV_LOG=str(argv_log))
    assert result.returncode == 0, result.stderr
    args = json.loads(argv_log.read_text().splitlines()[0])
    assert args[args.index("--max-run") + 1] == "10800"

    # 3. Invalid CUTEAFD_WIP_BUILD_MAX_RUN_S or CUTEAFD_WIP_SEED_MAX_RUN_S fails closed even through speculative probe!
    for var in ("CUTEAFD_WIP_BUILD_MAX_RUN_S", "CUTEAFD_WIP_SEED_MAX_RUN_S"):
        for bad in ("0", "-10", "90m", "abc", "05400"):
            argv_log.unlink(missing_ok=True)
            fixture[1].unlink(missing_ok=True)
            result, trace = run(fixture, "wip_prepare_seed_access",
                                ROLE="coordinator", SPARK_LEG="0",
                                **{var: bad, "ARGV_LOG": str(argv_log)})
            assert result.returncode == 2, (var, bad, result.returncode, result.stderr)
            assert f"{var} must be positive integer seconds" in result.stderr
            assert not trace and not argv_log.exists()


@pytest.mark.parametrize("py_flags", ["", "-W ignore -X utf8"])
def test_seed_hold_max_run_expiry_drains_pipe_channel_inside_subshell_before_release(fixture, py_flags):
    """Review #5324 I2+I3 + #5326 R2: on --max-run expiry inside a live-style stop-grace window,
    (1) PYHOLD recognizes build-process.py even with value-taking Python flags (-W ignore, -X utf8)
        and signals build-process.py --pipe without killing its --channel child directly or
        prematurely killing intermediate bash subshells like build_expert() (...), so the remote
        --channel finishes draining strictly BEFORE wip_build_resource_release releases the holder;
    (2) slow remote docker image rm cleanup is deferred until AFTER the holder is released
        (and skips expired LAN seeds), preventing --stop-grace SQLite fencing."""
    events_file = fixture[2] / "events.log"
    marker = fixture[2] / "after-subshell"
    worker = fixture[2] / "remote-worker.sh"
    worker.write_text(
        '#!/usr/bin/env bash\n'
        'on_term() {\n'
        '  trap "" TERM\n'
        '  echo GOT_TERM >>"$EVENTS_FILE"\n'
        '  /bin/sleep 0.4\n'
        '  echo DRAINED >>"$EVENTS_FILE"\n'
        '  exit 0\n'
        '}\n'
        'trap on_term TERM\n'
        'echo STARTED >>"$EVENTS_FILE"\n'
        '/bin/sleep 30 &\n'
        'wait "$!"\n',
        encoding="utf-8",
    )
    worker.chmod(0o700)
    bp = ROOT / "scripts/build/build-process.py"
    py_prefix = f"python3 {py_flags}".strip()
    result, trace = run(fixture, f'''
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_build_resource_acquire
wip_transport_image=fake-transport-tag
wip_transport_hosts=(cassowary ostrich)
build_expert_sim() (
  {py_prefix} "{bp}" --pipe --grace 15 -- \\
    python3 "{bp}" --channel -- "{worker}"
)
build_expert_sim
touch "{marker}"
''', WINNER="cassowary", CUTEAFD_WIP_SEED_MAX_RUN_S="42",
        EXPIRE_GRACE_AFTER="0.05", EVENTS_FILE=str(events_file))
    assert result.returncode == 124, (result.returncode, result.stdout, result.stderr, trace)
    assert not marker.exists(), "follow-on command executed after --max-run expiry"
    assert "CUTEAFD_WIP_SEED_MAX_RUN_S" in result.stderr
    events = events_file.read_text(encoding="utf-8").splitlines()
    assert events == [
        "STARTED",
        "GOT_TERM",
        "DRAINED",
        "RELEASED",
        "CLEANUP_SSH ostrich docker image rm fake-transport-tag",
    ], (events, result.stderr, trace)
    assert not list(fixture[2].glob("wip-build-resource.*")), "lease temp dir was not cleaned up"


@pytest.mark.parametrize("overrides,expected_host", [
    ({"WINNER": "cassowary"}, "cassowary"),
    ({"REQUESTED": "ostrich", "EXPLICIT": "1"}, "ostrich"),
])
def test_seed_hold_max_run_expiry_stops_active_build_and_exits_124(fixture, overrides, expected_host):
    """When peerswarm resource hold exits 124 on --max-run expiry, wip.sh terminates the active
    foreground build command immediately, runs no follow-on work, cleans up, and exits 124."""
    marker = fixture[2] / "after-expiry"
    result, trace = run(fixture, f'''
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_build_resource_acquire
/bin/sleep 30
touch "{marker}"
''', CUTEAFD_WIP_SEED_MAX_RUN_S="42", EXPIRE_AFTER="0.15", **overrides)
    assert result.returncode == 124, (result.returncode, result.stdout, result.stderr, trace)
    assert not marker.exists(), "follow-on command executed after lease --max-run expiry"
    assert f"WIP Spark build lease on {expected_host} overran its 42s --max-run bound" in result.stderr
    assert "CUTEAFD_WIP_SEED_MAX_RUN_S" in result.stderr
    assert not Path(fixture[0]["ACTIVE"]).exists()
    assert not list(fixture[2].glob("wip-build-resource.*")), "lease temp dir was not cleaned up"


def test_seed_hold_real_peerswarm_backfills_ahead_of_hol_blocked_multilock(tmp_path):
    """End-to-end with real peerswarm SQLite scheduler (isolated tmp_path workspace, zero SSH/Docker):
    1. wip_build_resource_acquire backfills onto idle `moa` ahead of a multi-resource `gpu0,moa`
       ticket that is HOL-blocked behind a 600s `gpu0` holder, while refusing to backfill when its
       --max-run exceeds the blocker's remaining budget.
    2. Real `peerswarm resource hold --max-run 1` expiry cleanly terminates an active foreground
       command and exits 124 with an actionable error message."""
    import importlib.util
    import time

    ps_spec = importlib.util.spec_from_file_location(
        "peerswarm_resource", ROOT / "scripts/hw/peerswarm_resource.py"
    )
    assert ps_spec is not None and ps_spec.loader is not None
    ps_mod = importlib.util.module_from_spec(ps_spec)
    ps_spec.loader.exec_module(ps_mod)
    try:
        ps_bin = Path(ps_mod.peerswarm_bin())
    except (FileNotFoundError, RuntimeError):
        pytest.skip("peerswarm binary not available")
    if not (ps_bin.is_file() and os.access(ps_bin, os.X_OK)):
        pytest.skip("peerswarm binary not executable")

    # Isolated peerswarm workspace with ssh_host stripped so stop_container_best_effort never touches SSH.
    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    raw_toml = (ROOT / "peerswarm.toml").read_text(encoding="utf-8")
    safe_toml = "\n".join(
        line for line in raw_toml.splitlines()
        if not line.lstrip().startswith(("coordinator_host", "ssh_host"))
    ) + "\n"
    (ws_root / "peerswarm.toml").write_text(safe_toml, encoding="utf-8")
    ps_state = tmp_path / "ps-state"
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    # Docker stub confirming stopped containers so stop_and_confirm_container never touches real Docker.
    (stub_bin / "docker").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "${1:-}" == inspect ]]; then echo "false"; fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)

    base_env = {
        "PATH": f"{stub_bin}:/usr/bin:/bin",
        "PEERSWARM_BIN": str(ps_bin),
        "PEERSWARM_ROOT": str(ws_root),
        "PEERSWARM_STATE_DIR": str(ps_state),
        "TMPDIR": str(tmp_path),
        "STATE": str(tmp_path / "wip-state"),
        "REPO_ROOT": str(ROOT),
        "HOME": str(tmp_path),
    }
    if "allocatable = true" in safe_toml:
        en = subprocess.run(
            [str(ps_bin), "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
            env=base_env, capture_output=True, text=True, check=False,
        )
        if en.returncode != 0:
            detail = (en.stderr or en.stdout or "").lower()
            if not (en.returncode == 2 and "pool-mode" in detail and "unrecognized subcommand" in detail):
                raise AssertionError(f"pool-mode enable failed (rc={en.returncode}): {en.stderr or en.stdout}")

    gpu_ready = tmp_path / "gpu0.ready"
    hol_ready = tmp_path / "hol.ready"
    gpu_holder = subprocess.Popen(
        [str(ps_bin), "--root", str(ws_root), "resource", "hold",
         "--locks", "gpu0", "--max-run", "600", "--stop-grace", "10",
         "--wait", "10", "--owner", "blocker-gpu0", "--ready-file", str(gpu_ready)],
        env=base_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    hol_waiter = None
    try:
        deadline = time.monotonic() + 10
        while not gpu_ready.exists() and time.monotonic() < deadline:
            assert gpu_holder.poll() is None, gpu_holder.stderr.read()
            time.sleep(0.05)
        assert gpu_ready.exists(), "gpu0 blocker failed to acquire"

        # Enqueue older multi-resource ticket wanting gpu0 + moa (HOL-blocked on gpu0, moa is idle).
        hol_waiter = subprocess.Popen(
            [str(ps_bin), "--root", str(ws_root), "resource", "hold",
             "--locks", "gpu0,moa", "--max-run", "300", "--stop-grace", "10",
             "--wait", "60", "--owner", "hol-gpu0-moa", "--ready-file", str(hol_ready)],
            env=base_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        # Wait until HOL waiter is visibly queued in `peerswarm resource status --json`.
        hol_seq = None
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            st = subprocess.run(
                [str(ps_bin), "--root", str(ws_root), "--json", "resource", "status"],
                env=base_env, capture_output=True, text=True, check=True,
            )
            data = json.loads(st.stdout)
            moa_entry = next(r for r in data["resources"] if r["name"] == "moa")
            if moa_entry["queued"]:
                hol_seq = moa_entry["queued"][0]["seq"]
                break
            time.sleep(0.05)
        assert hol_seq is not None, "HOL waiter never appeared in moa queue"

        real_prelude = (
            PRELUDE
            .replace('peerswarm_bin() { command -v peerswarm; }', f'peerswarm_bin() {{ echo "{ps_bin}"; }}')
            .replace('peerswarm_repo_root() { echo /fixture; }', f'peerswarm_repo_root() {{ echo "{ws_root}"; }}')
            + '\nspark_container=""\n'
        )

        # 1a. Bounded WIP Spark build (--max-run 120s <= 600s blocker) BACKFILLS onto idle moa immediately!
        bf_res = subprocess.run(
            ["bash", "-c", real_prelude + HELPERS + r'''
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_build_resource_acquire 10
cat "$wip_build_resource_dir/granted"
wip_build_resource_release explicit
'''],
            env={**base_env, "REQUESTED": "moa", "EXPLICIT": "1", "CUTEAFD_WIP_SEED_MAX_RUN_S": "120"},
            capture_output=True, text=True, timeout=15,
        )
        assert bf_res.returncode == 0, (bf_res.stdout, bf_res.stderr)
        grant_json = bf_res.stdout[bf_res.stdout.index("{"):]
        grant = json.loads(grant_json)
        assert grant["resources"] == ["moa"]
        assert grant["backfilled_ahead_of"] == hol_seq, grant
        assert not hol_ready.exists(), "HOL waiter should still be blocked on gpu0"

        # 1b. Control: --max-run 900s (> 600s blocker) MUST NOT backfill (strict no-delay guarantee).
        nobf_res = subprocess.run(
            ["bash", "-c", real_prelude + HELPERS + "\nwip_build_resource_acquire 1\n"],
            env={**base_env, "REQUESTED": "moa", "EXPLICIT": "1", "CUTEAFD_WIP_SEED_MAX_RUN_S": "900"},
            capture_output=True, text=True, timeout=15,
        )
        assert nobf_res.returncode != 0, "900s hold must not backfill ahead of 600s blocker"

        # 2. Real peerswarm --max-run 1 expiry stops active build, exits 124 promptly, AND
        #    releases the moa ticket cleanly without fencing!
        t0 = time.monotonic()
        exp_res = subprocess.run(
            ["bash", "-c", real_prelude + HELPERS + r'''
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_build_resource_acquire 10
/bin/sleep 30
'''],
            env={**base_env, "REQUESTED": "moa", "EXPLICIT": "1", "CUTEAFD_WIP_SEED_MAX_RUN_S": "1"},
            capture_output=True, text=True, timeout=15,
        )
        elapsed = time.monotonic() - t0
        assert exp_res.returncode == 124, (exp_res.returncode, exp_res.stdout, exp_res.stderr)
        assert elapsed < 10, f"expected prompt termination on 1s --max-run, took {elapsed:.2f}s"
        assert "WIP Spark build lease on moa overran its 1s --max-run bound" in exp_res.stderr
        # Confirm moa was released cleanly (NOT fenced in SQLite!) after --max-run expiry!
        st_after = subprocess.run(
            [str(ps_bin), "--root", str(ws_root), "--json", "resource", "status"],
            env=base_env, capture_output=True, text=True, check=True,
        )
        moa_after = next(r for r in json.loads(st_after.stdout)["resources"] if r["name"] == "moa")
        assert moa_after["held_slots"] == 0 and not moa_after["holders"], moa_after
    finally:
        for proc in (hol_waiter, gpu_holder):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)


def test_seed_hold_real_peerswarm_drains_pipe_channel_before_lease_release(tmp_path):
    """Review #5329 Blocker: with the REAL `peerswarm resource hold --max-run 6` binary and a
    REAL `build-process.py --pipe` / `--channel` pair inside a bash subshell, PYHOLD's internal
    drain reserve triggers soft-drain at t=3s (strictly BEFORE peerswarm's hard 6s deadline),
    the remote `--channel` finishes its 0.5s drain WHILE `peerswarm resource status` confirms
    `moa` is STILL held in SQLite, and then `wip_build_resource_release` releases `moa` cleanly
    with exit 124 and zero fencing."""
    import importlib.util
    import time

    ps_spec = importlib.util.spec_from_file_location(
        "peerswarm_resource", ROOT / "scripts/hw/peerswarm_resource.py"
    )
    assert ps_spec is not None and ps_spec.loader is not None
    ps_mod = importlib.util.module_from_spec(ps_spec)
    ps_spec.loader.exec_module(ps_mod)
    try:
        ps_bin = Path(ps_mod.peerswarm_bin())
    except (FileNotFoundError, RuntimeError):
        pytest.skip("peerswarm binary not available")
    if not (ps_bin.is_file() and os.access(ps_bin, os.X_OK)):
        pytest.skip("peerswarm binary not executable")

    ws_root = tmp_path / "ws"
    ws_root.mkdir()
    raw_toml = (ROOT / "peerswarm.toml").read_text(encoding="utf-8")
    safe_toml = "\n".join(
        line for line in raw_toml.splitlines()
        if not line.lstrip().startswith(("coordinator_host", "ssh_host"))
    ) + "\n"
    (ws_root / "peerswarm.toml").write_text(safe_toml, encoding="utf-8")
    ps_state = tmp_path / "ps-state"
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir()
    (stub_bin / "docker").write_text(
        '#!/usr/bin/env bash\n'
        'if [[ "${1:-}" == inspect ]]; then echo "false"; fi\n'
        'exit 0\n',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)

    events_file = tmp_path / "events.log"
    marker = tmp_path / "after-subshell"
    worker = tmp_path / "remote-worker.sh"
    worker.write_text(
        '#!/usr/bin/env bash\n'
        'check_moa_held() {\n'
        '  local label="$1"\n'
        '  "$PEERSWARM_BIN" --root "$PEERSWARM_ROOT" --json resource status | python3 -c \'\n'
        'import json, sys\n'
        'moa = next(r for r in json.load(sys.stdin)["resources"] if r["name"] == "moa")\n'
        'print("HELD" if moa["held_slots"] == 1 and len(moa["holders"]) == 1 else f"UNHELD:{moa}")\n'
        '\' | { read -r state; printf "%s:%s\\n" "$label" "$state" >>"$EVENTS_FILE"; }\n'
        '}\n'
        'on_term() {\n'
        '  trap "" TERM\n'
        '  check_moa_held DRAIN_START\n'
        '  /bin/sleep 0.5\n'
        '  check_moa_held DRAIN_END\n'
        '  echo DRAINED >>"$EVENTS_FILE"\n'
        '  exit 0\n'
        '}\n'
        'trap on_term TERM\n'
        'echo STARTED >>"$EVENTS_FILE"\n'
        '/bin/sleep 30 &\n'
        'wait "$!"\n',
        encoding="utf-8",
    )
    worker.chmod(0o700)

    base_env = {
        "PATH": f"{stub_bin}:/usr/bin:/bin",
        "PEERSWARM_BIN": str(ps_bin),
        "PEERSWARM_ROOT": str(ws_root),
        "PEERSWARM_STATE_DIR": str(ps_state),
        "TMPDIR": str(tmp_path),
        "STATE": str(tmp_path / "wip-state"),
        "REPO_ROOT": str(ROOT),
        "HOME": str(tmp_path),
        "EVENTS_FILE": str(events_file),
        "REQUESTED": "moa",
        "EXPLICIT": "1",
        "CUTEAFD_WIP_SEED_MAX_RUN_S": "6",
    }
    if "allocatable = true" in safe_toml:
        en = subprocess.run(
            [str(ps_bin), "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
            env=base_env, capture_output=True, text=True, check=False,
        )
        if en.returncode != 0:
            detail = (en.stderr or en.stdout or "").lower()
            if not (en.returncode == 2 and "pool-mode" in detail and "unrecognized subcommand" in detail):
                raise AssertionError(f"pool-mode enable failed (rc={en.returncode}): {en.stderr or en.stdout}")
    real_prelude = (
        PRELUDE
        .replace('peerswarm_bin() { command -v peerswarm; }', f'peerswarm_bin() {{ echo "{ps_bin}"; }}')
        .replace('peerswarm_repo_root() { echo /fixture; }', f'peerswarm_repo_root() {{ echo "{ws_root}"; }}')
        + '\nspark_container=""\n'
    )
    bp = ROOT / "scripts/build/build-process.py"
    t0 = time.monotonic()
    res = subprocess.run(
        ["bash", "-c", real_prelude + HELPERS + f'''
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_build_resource_acquire 10
build_expert_sim() (
  python3 "{bp}" --pipe --grace 15 -- \\
    python3 "{bp}" --channel -- "{worker}"
)
build_expert_sim
touch "{marker}"
'''],
        env=base_env, capture_output=True, text=True, timeout=20,
    )
    elapsed = time.monotonic() - t0
    assert res.returncode == 124, (res.returncode, res.stdout, res.stderr)
    assert not marker.exists(), "follow-on step ran after soft-drain expiry"
    assert elapsed < 5.5, f"expected soft-drain + release strictly before hard 6s max-run, took {elapsed:.2f}s"
    events = events_file.read_text(encoding="utf-8").splitlines()
    assert events == [
        "STARTED",
        "DRAIN_START:HELD",
        "DRAIN_END:HELD",
        "DRAINED",
    ], (events, res.stderr)
    st_after = subprocess.run(
        [str(ps_bin), "--root", str(ws_root), "--json", "resource", "status"],
        env=base_env, capture_output=True, text=True, check=True,
    )
    moa_after = next(r for r in json.loads(st_after.stdout)["resources"] if r["name"] == "moa")
    assert moa_after["held_slots"] == 0 and not moa_after["holders"], moa_after


@pytest.mark.parametrize("sealed", [False, True])
def test_seed_hold_expiry_skips_remote_clone_rollback_on_released_lan_seed(fixture, sealed):
    """Review #5329 Important: on --max-run expiry, remote clone rollback MUST NOT SSH/delete
    on a released seed (e.g. LAN seed `kiwi`), deferring remote cleanup to leased GC while
    preserving local coordinator rollback and generation/seal guards."""
    state_dir = Path(fixture[0]["STATE"])
    local_slot = state_dir / "slots/target/coordinator"
    local_slot.mkdir(parents=True)
    (local_slot / "FINGERPRINT").write_text("abc\n", encoding="utf-8")
    owner_dir = state_dir / "slot-owners"
    owner_dir.mkdir(parents=True)
    (owner_dir / "target").write_text("gen-expire\n", encoding="utf-8")
    (owner_dir / "target.meta.json").write_text('{"slot":"target"}\n', encoding="utf-8")

    result, trace = run(fixture, f'''
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary || "$1" == kiwi ]]; }}
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
wip_build_resource_acquire
wip_generation=gen-expire
wip_clone_created_slot=1
wip_build_sealed={1 if sealed else 0}
wip_clone_created_remote_hosts+=(kiwi)
wip_clone_created_remote_roots+=(/fake/wip)
/bin/sleep 30
''', REQUESTED="kiwi", EXPLICIT="1", CUTEAFD_WIP_SEED_MAX_RUN_S="42", EXPIRE_AFTER="0.15")
    assert result.returncode == 124, (result.returncode, result.stdout, result.stderr, trace)
    assert not any(line.startswith("ssh kiwi ") for line in trace), f"unleased SSH to released seed kiwi: {trace}"
    if sealed:
        assert local_slot.is_dir(), "sealed local slot must not be rolled back on expiry"
        assert (owner_dir / "target").is_file()
    else:
        assert not (state_dir / "slots/target").exists(), "unsealed local clone slot must be rolled back on expiry"
        assert not (owner_dir / "target").exists()
        assert not (owner_dir / "target.meta.json").exists()
        assert "skipped remote rollback of kiwi:/fake/wip/slots/target (lease expired/released; deferring remote clone cleanup to leased GC)" in result.stderr


@pytest.mark.parametrize("winner,containers,targets", [
    ("kiwi", "kiwi ostrich rhea", "ostrich rhea"),
    ("rhea", "ostrich rhea", "ostrich"),
])
def test_counted_fabric_seed_frozen_before_setup_and_reacquired_exactly(fixture, winner, containers, targets):
    result, trace = run(fixture, r'''
trap wip_build_resource_release EXIT
WIP_SEED_ADDR=old
wip_prepare_seed_access
[[ "$seed_host" == "$WINNER" && "$wip_image_host" == "$WINNER" && -z "${WIP_SEED_ADDR:-}" ]]
[[ "${wip_container_hosts[*]}" == "$CONTAINERS" && "${wip_target_hosts[*]}" == "$TARGETS" ]]
ssh "$seed_host" build
wip_seed_fingerprint="$TEST_FP"
wip_write_slot_records
[[ "$(<"$state_dir/slots/$slot/seed-host")" == "$WINNER" ]]
wip_build_resource_release explicit
wip_check_expert_readiness() { ssh "$seed_host" check; }
distribute_expert_slot() { ssh "$seed_host" transfer; }
wip_distribute_sealed_expert
wip_read_seed_artifact slots/target/receipt "$state_dir/receipt"
''', REQUESTED="ostrich", WINNER=winner, CONTAINERS=containers, TARGETS=targets, TEST_FP="a"*64)
    assert result.returncode == 0, (result.stderr, trace)
    locks = ",".join(sorted(containers.split()))
    assert trace[:6] == ["request sparks:1", f"grant {winner}", f"ssh {winner} build",
                         f"release {winner}", f"request-exec {locks}", f"grant-exec {locks}"]
    assert f"ssh {winner} transfer" in trace
    assert trace[-5:-2] == [f"release-exec {locks}", f"request-exec {winner}", f"grant-exec {winner}"]
    assert trace[-1] == f"release-exec {winner}"


@pytest.mark.parametrize("overrides", [{"DENIED": "sparks:1"}, {"BAD_GRANT": "pool"},
                                       {"BAD_GRANT": "1"}, {"WINNER": "maxq"},
                                       {"WINNER": "kakapo"}, {"WINNER": "cassowary"},
                                       {"WINNER": "kakapo", "COMPANION_GPU": "1", "SLOTS_MODE": "partial"}])
def test_invalid_counted_grant_cannot_start_setup(fixture, overrides):
    result, trace = run(fixture, 'wip_prepare_seed_access\nssh "$seed_host" setup',
                        REQUESTED="moa", **overrides)
    assert result.returncode != 0
    assert trace[0] == "request sparks:1"
    assert not any(line.startswith("ssh ") for line in trace)
    assert not Path(fixture[0]["ACTIVE"]).exists()


@pytest.mark.parametrize("winner", ["kakapo", "cassowary"])
@pytest.mark.parametrize("slots_mode", [
    "",           # missing `slots` field entirely
    "partial",    # 1/3 build slot
    "non_dict",   # `slots` is a list instead of dict
    "missing_gpu",
    "missing_seed",
    "bad_gpu",    # companion `[99]`
    "dup_gpu",    # companion `[0, 0]`
    "bool_gpu",   # companion `[True]`
    "bad_seed",   # seed `[0, 1, 9]`
    "bool_seed",  # seed `[0, 1, True]`
])
def test_counted_fabric_seed_grant_rejects_missing_or_malformed_slots(fixture, winner, slots_mode):
    """#1681 R3 Finding 2: seed grants (`kakapo`/`cassowary`) must fail closed when `slots` is
    absent, not a dict, or lacks exact `0..cap-1` integer slots for both `host` and `host-gpu`."""
    result, trace = run(
        fixture,
        'wip_prepare_seed_access\nssh "$seed_host" setup',
        REQUESTED="moa",
        WINNER=winner,
        COMPANION_GPU="1",
        SLOTS_MODE=slots_mode,
    )
    assert result.returncode != 0, (winner, slots_mode, result.stdout, result.stderr)
    assert trace[0] == "request sparks:1"
    assert not any(line.startswith("ssh ") for line in trace), trace
    assert not Path(fixture[0]["ACTIVE"]).exists()


@pytest.mark.parametrize("winner", ["kakapo", "cassowary"])
def test_counted_fabric_grant_accepts_seed_with_companion_gpu_and_full_slots(fixture, winner):
    """#1681 R2 Finding 2 / R3 Finding 2: sparks:1 granting kakapo/cassowary requires
    [host, host-gpu] AND exact full slot lists (`[0,1,2]` and `[0]`), while host-only grants
    for dedicated Sparks (ostrich..moa) continue to succeed without `slots`."""
    result, trace = run(fixture, f'''
trap wip_build_resource_release EXIT
wip_prepare_seed_access
[[ "$seed_host" == {winner} && "$wip_counted_seed" == {winner} ]]
ssh "$seed_host" setup
wip_build_resource_release explicit
''', REQUESTED="ostrich", WINNER=winner, COMPANION_GPU="1", SLOTS_MODE="full")
    assert result.returncode == 0, (result.stderr, trace)
    assert trace[:4] == ["request sparks:1", f"grant {winner}", f"ssh {winner} setup", f"release {winner}"]


def test_counted_distribution_rejects_replaced_slot_and_stops_seed(fixture):
    result, trace = run(fixture, r'''
trap wip_build_resource_release EXIT
wip_prepare_seed_access
wip_seed_fingerprint="$(printf 'a%.0s' {1..64})"
wip_build_resource_release explicit
wip_check_expert_readiness() { :; }
distribute_expert_slot() { ssh "$seed_host" transfer; }
wip_distribute_sealed_expert
''', REQUESTED="rhea", WINNER="emu", TEST_FP="b"*64)
    assert result.returncode != 0
    assert "sealed Spark slot changed" in result.stderr
    assert "ssh emu transfer" not in trace
    assert "docker stop" in trace[-2]
    assert trace[-1] == "release-exec emu,ostrich,rhea"


@pytest.mark.parametrize("claims,allowed", [
    ("raptor,ostrich,rhea", False),
    ("", False),
    ("raptor,ostrich,rhea,kiwi", True),
])
def test_card_grant_requires_confirmed_claim_before_setup(fixture, claims, allowed):
    result, trace = run(fixture, r'''
trap wip_build_resource_release EXIT
wip_prepare_seed_access
ssh "$seed_host" setup
''', REQUESTED="rhea", WINNER="kiwi", CUTEAFD_WIP_CARD_CLAIMED_HOSTS=claims)
    assert (result.returncode == 0) == allowed, result.stderr
    assert trace == ["request sparks:1", "grant kiwi", *(["ssh kiwi setup"] if allowed else []), "release kiwi"]
    if not allowed:
        assert "kiwi: card build has no confirmed WIP root claim" in result.stderr


def test_counted_seed_fingerprint_read_failure_is_explicit_before_recording(fixture):
    flow = WIP[WIP.index("wip_build_selected_roles() {"):WIP.index("\nwip_build_selected_roles\n")]
    result, trace = run(fixture, flow + r'''
trap wip_build_resource_release EXIT
wip_prepare_seed_access
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() { :; }
wip_retain_counterpart() { :; }
wip_stage_expert_to_nest() { :; }
wip_nest_rm_path() { :; }
wip_build_selected_roles
''', REQUESTED="rhea", WINNER="kiwi", ROLE="expert")
    assert result.returncode != 0
    assert "kiwi: cannot read sealed Spark slot fingerprint" in result.stderr
    assert trace[-1] == "release kiwi"
    assert not (fixture[2] / "state/slots/target/seed-host").exists()


@pytest.mark.parametrize("instance", ["", "fixture"])
def test_counted_hold_argv_omits_exclusive_even_for_default_container(fixture, instance):
    log = fixture[2] / "argv.jsonl"
    result, _ = run(fixture, r'''
WIP_INSTANCE="$INSTANCE"
trap wip_build_resource_release EXIT
wip_prepare_seed_access
''', REQUESTED="rhea", INSTANCE=instance, ARGV_LOG=str(log))
    assert result.returncode == 0, result.stderr
    args = json.loads(log.read_text())
    assert args == [
        "--root", "/fixture", "resource", "hold", "--owner", args[5],
        "--ready-file", args[7], "--wait", "14400", "--max-run", "9000",
        "--stop-grace", "80", "--container", "cuteafd-spark-expert-wip-fixture",
        "--locks", "sparks:1",
    ]
    assert args[5].startswith("wip-") and Path(args[7]).name == "granted"


def test_seed_hold_real_peerswarm_counted_fabric(tmp_path):
    """Exercise the installed parser and actual SQLite grant, without hardware."""
    import shutil

    binary = os.environ.get("PEERSWARM_BIN") or shutil.which("peerswarm")
    if not binary:
        pytest.skip("peerswarm binary not available")
    root = tmp_path / "ws"
    root.mkdir()
    header = (ROOT / "peerswarm.toml").read_text().split("[resources]", 1)[0]
    header = "\n".join(line for line in header.splitlines() if not line.startswith("coordinator_host"))
    (root / "peerswarm.toml").write_text(header + """
[resources]
order = ["emu", "kiwi"]
[resources.definitions.emu]
capacity = 1
[resources.definitions.kiwi]
capacity = 1
[resources.pools.sparks]
allocatable = true
members = ["emu", "kiwi"]
exclusive_members = true
export_env = "PEERSWARM_SPARK_HOSTS"
""")
    env = {"PATH": "/usr/bin:/bin", "PEERSWARM_BIN": binary, "PEERSWARM_ROOT": str(root),
           "PEERSWARM_STATE_DIR": str(tmp_path / "scheduler"), "HOME": str(tmp_path),
           "TMPDIR": str(tmp_path), "STATE": str(tmp_path / "state"), "REPO_ROOT": str(ROOT),
           "REQUESTED": "rhea", "CUTEAFD_WIP_EXPORT_WAIT_S": "5"}
    enabled = subprocess.run([binary, "--root", str(root), "resource", "pool-mode", "enable", "--by", "test"],
                             env=env, cwd=root, capture_output=True, text=True, timeout=10)
    if enabled.returncode != 0 and "unrecognized subcommand" in (enabled.stderr or ""):
        pytest.skip("installed peerswarm binary predates pool-mode")
    assert enabled.returncode == 0, enabled.stderr
    body = PRELUDE + HELPERS + r'''
peerswarm_bin() { echo "$PEERSWARM_BIN"; }
peerswarm_repo_root() { echo "$PEERSWARM_ROOT"; }
spark_container=""
trap wip_build_resource_release EXIT
wip_prepare_seed_access
echo "$seed_host" >"$STATE/winner"
cat "$wip_build_resource_dir/granted" >"$STATE/grant"
wip_build_resource_release explicit
'''
    result = subprocess.run(["bash", "-c", body], env=env, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, (result.stdout, result.stderr)
    winner = (tmp_path / "state/winner").read_text().strip()
    grant = json.loads((tmp_path / "state/grant").read_text())
    assert winner in {"emu", "kiwi"}
    assert grant["resources"] == grant["granted_locks"] == grant["pool_grants"]["sparks"] == [winner]


@pytest.mark.parametrize("source", ["source", ""])
@pytest.mark.parametrize("denied", [False, True])
def test_recorded_fabric_seed_held_through_clone_and_retry(fixture, source, denied):
    root = fixture[2] / "state/slots" / (source or "target")
    root.mkdir(parents=True)
    (root / "seed-host").write_text("emu\n")
    flow = WIP[WIP.index("wip_build_selected_roles() {"):WIP.index("\nwip_build_selected_roles\n")]
    result, trace = run(fixture, flow + r'''
trap wip_build_resource_release EXIT
wip_prepare_seed_access
[[ "$seed_host" == emu && "$wip_counted_seed" == emu && "$wip_spark_leg" == 1 ]]
wip_reused_coordinator=1
wip_reused_expert=0
wip_retain_counterpart() { ssh "$seed_host" retain; }
wip_stage_expert_to_nest() { :; }
wip_check_expert_readiness() { ssh "$seed_host" check; }
distribute_expert_slot() { ssh "$seed_host" transfer; }
wip_build_selected_roles
[[ "$wip_seed_fingerprint" == "$TEST_FP" ]]
''', ROLE="coordinator", FROM_SLOT=source, SPARK_LEG="1" if source else "0",
                    SOURCE_HOST="emu", DENIED="emu" if denied else "", TEST_FP="a"*64)
    if denied:
        assert result.returncode != 0 and trace == ["request emu"], (result.stderr, trace)
        return
    assert result.returncode == 0, (result.stderr, trace)
    assert trace[:2] == ["request emu", "grant emu"]
    assert trace[2].startswith("ssh emu ") and "inspect" in trace[2]
    release = trace.index("release emu")
    assert trace.index("ssh emu retain") < release
    assert trace[release + 1:release + 3] == ["request-exec emu,ostrich,rhea", "grant-exec emu,ostrich,rhea"]
    assert trace.index("ssh emu transfer") > release
    assert trace[-1] == "release-exec emu,ostrich,rhea"
