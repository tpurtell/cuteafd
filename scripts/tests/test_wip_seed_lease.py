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
DISTRIBUTE = WIP[WIP.index("wip_distribute_locks() {"):WIP.index("# Read the sealed worker's PROGRAMS.json")]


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
    lock=args[args.index("--locks")+1] if "--locks" in args else os.environ.get("WINNER","cassowary")
    record("request "+lock)
    if lock in os.environ.get("DENIED","").split(","): sys.exit(75)
    time.sleep(.04)
    host=lock
    grant={"ticket_seq":42,"resources":[lock],"host":host}
    if os.environ.get("BAD_GRANT")=="1": grant["host"]="foreign"
    ready=pathlib.Path(args[args.index("--ready-file")+1])
    active.write_text(lock)
    record("grant "+lock)
    temp=ready.with_suffix(".tmp")
    temp.write_text(json.dumps(grant))
    temp.replace(ready)
    def stop(*_):
        active.unlink(missing_ok=True)
        record("release "+lock)
        sys.exit(0)
    signal.signal(signal.SIGTERM,stop)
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
if [[ "$host" == kakapo || "$host" == cassowary ]]; then
  [[ -e "$ACTIVE" ]] && [[ ",$(cat "$ACTIVE")," == *",$host,"* ]] || {
    echo "UNLEASED $host" >>"$CALLS"; exit 92;
  }
fi
if [[ "$*" == *'.State.Running'* ]]; then
  echo false
elif [[ "$*" == *'io.cuteafd.wip-cpu-seed'* ]]; then
  echo 1:0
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
    distribution = WIP[WIP.index("wip_distribute_lan_seed() ("):WIP.index("wip_distribute_sealed_expert() (")]
    assert "ssh " not in distribution and "wip_lease_exec " in distribution
    assert all(signal in distribution for signal in ("TERM", "INT", "HUP"))
    child = WIP[WIP.index("wip_distribute_lan_child() ("):WIP.index("wip_distribute_lan_seed() (")]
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
