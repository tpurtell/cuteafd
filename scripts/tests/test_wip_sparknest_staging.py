"""Offline regressions for SparkNest staging before build-lock release and seed-free distribution (#1137)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
WIP = (ROOT / "wip.sh").read_text(encoding="utf-8")
HELPERS = WIP[WIP.index("# The seed Spark's lock:"):WIP.index("\n\ndocker info")]
READ = WIP[WIP.index("wip_read_seed_artifact() {"):WIP.index("# Fetch the verified SM121")]
CLONE_NEST = WIP[WIP.index("# Re-seal $from_slot's verified SparkNest archive"):WIP.index("\nif [[ -n \"$from_slot\" ]]; then")]
DISTRIBUTE = WIP[WIP.index("wip_distribute_locks() {"):WIP.index("# Read the sealed worker's PROGRAMS.json")]
BUILD_FLOW = WIP[WIP.index("wip_build_selected_roles() {"):WIP.index("\nwip_build_selected_roles\n")]


def _make_sealed_slot_dir(
    slot_dir: Path,
    *,
    slot: str,
    instance: str = "fixture",
    extra_files: dict[str, str] | None = None,
) -> tuple[str, dict]:
    """Create a real sealed spark-expert slot directory on disk."""
    slot_dir.mkdir(parents=True, exist_ok=True)
    ws = slot_dir / "workspace"
    wip_art = ws / ".cuteafd-wip"
    wip_art.mkdir(parents=True, exist_ok=True)
    (ws / "cuteafd.config").write_text("MODEL_ID=fixture/model\n", encoding="utf-8")
    (wip_art / "PROGRAMS.json").write_text(json.dumps({"programs": ["spark_fixture"]}) + "\n", encoding="utf-8")
    qwen_dir = wip_art / "qwen4moe/roles/spark"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    (qwen_dir / "role-receipt.json").write_text(json.dumps({"role": "spark", "slot": slot}) + "\n", encoding="utf-8")
    for rel, body in (extra_files or {}).items():
        target = slot_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    meta = {
        "schema": 1,
        "wip_instance": instance,
        "slot": slot,
        "role": "spark-expert",
        "base_image": "fixture-dev:1",
        "base_image_id": "sha256:" + "1" * 64,
        "source_manifest_sha256": "2" * 64,
        "artifact_manifest_sha256": "3" * 64,
    }
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fp = hashlib.sha256(meta_bytes).hexdigest()
    (slot_dir / "META.json").write_bytes(meta_bytes)
    (slot_dir / "FINGERPRINT").write_text(fp + "\n", encoding="utf-8")
    return fp, meta


def _pack_nest_archive(
    slot_dir: Path,
    nest_mount: Path,
    *,
    instance: str,
    slot: str,
    fp: str,
    sealed: bool = True,
    hosts: list[str] | None = None,
) -> tuple[Path, str, int]:
    """Pack a sealed slot directory into a mock SparkNest archive + sidecar state."""
    out_dir = nest_mount / "build-cache/wip" / instance / slot
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{fp}.tar.zst"
    tar_path = out_dir / f".{fp}.tar"
    with tarfile.open(tar_path, "w") as tf:
        for child in sorted(slot_dir.iterdir()):
            tf.add(child, arcname=f"./{child.name}")
    subprocess.run(["zstd", "-q", "-f", "-o", str(archive), str(tar_path)], check=True)
    tar_path.unlink()
    data = archive.read_bytes()
    sha256 = hashlib.sha256(data).hexdigest()
    state_file = nest_mount / ".nest-state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    state[str(archive)] = {
        "sealed": sealed,
        "writing": 0,
        "hosts": list(hosts if hosts is not None else ["kakapo", "rhea", "moa"]),
    }
    state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return archive, sha256, len(data)


@pytest.fixture
def nest_fixture(tmp_path):
    """Hermetic offline harness simulating peerswarm leases, multi-host SSH/Docker, and SparkNest."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls"
    active = tmp_path / "active"
    deny_file = tmp_path / "deny-locks"
    nest_mount = tmp_path / "sparknest"
    nest_mount.mkdir()
    hosts_root = tmp_path / "hosts"
    for h in ("kakapo", "cassowary", "rhea", "moa", "ostrich"):
        (hosts_root / h / "wip/slots").mkdir(parents=True, exist_ok=True)
        (hosts_root / h / "wip/incoming").mkdir(parents=True, exist_ok=True)
        (hosts_root / h / "wip/slot-owners").mkdir(parents=True, exist_ok=True)

    # Mock peerswarm resource holder/executor with dynamic deny-file support so
    # tests can simulate an exclusive holder grabbing kakapo mid-build!
    ps = bin_dir / "peerswarm"
    ps.write_text(r'''#!/usr/bin/env python3
import json, os, pathlib, signal, subprocess, sys, time

args = sys.argv[1:]
log = pathlib.Path(os.environ["CALLS"])
active = pathlib.Path(os.environ["ACTIVE"])
deny_file = pathlib.Path(os.environ["DENY_FILE"])

def record(line: str) -> None:
    with log.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")

def denied_set() -> set[str]:
    items = set(x for x in os.environ.get("DENIED", "").split(",") if x)
    if deny_file.is_file():
        for line in deny_file.read_text(encoding="utf-8").splitlines():
            for tok in line.split(","):
                tok = tok.strip()
                if tok:
                    items.add(tok)
    return items

assert "resource" in args and "--probe-ssh" not in args and "pick" not in args
if "hold" in args:
    if "--locks" in args:
        lock = args[args.index("--locks") + 1]
    else:
        pool_winner = os.environ.get("WINNER", "")
        if pool_winner:
            lock = pool_winner
        else:
            denied = denied_set()
            prefer = args[args.index("--prefer") + 1] if "--prefer" in args else "kakapo"
            fallback = args[args.index("--fallback") + 1].split(",") if "--fallback" in args else ["rhea", "moa"]
            order = [prefer] + [m for m in ("kakapo", "cassowary") if m != prefer] + fallback
            lock = next((m for m in order if m not in denied), order[0])
    record(f"request {lock}")
    if lock in denied_set():
        sys.exit(75)
    time.sleep(0.02)
    grant = {"ticket_seq": 77, "resources": [lock], "host": lock}
    ready = pathlib.Path(args[args.index("--ready-file") + 1])
    active.write_text(lock, encoding="utf-8")
    record(f"grant {lock}")
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(json.dumps(grant), encoding="utf-8")
    tmp.replace(ready)

    def stop(*_):
        active.unlink(missing_ok=True)
        record(f"release {lock}")
        # Optional post-release exclusive takeover simulation!
        takeover = os.environ.get("DENY_AFTER_RELEASE", "").strip()
        if takeover:
            deny_file.write_text(takeover + "\n", encoding="utf-8")
            record(f"exclusive-takeover {takeover}")
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    while True:
        time.sleep(0.02)
elif "exec" in args:
    lock = args[args.index("--locks") + 1]
    record(f"request-exec {lock}")
    denied = denied_set()
    if any(tok in denied for tok in lock.split(",")):
        sys.exit(75)
    active.write_text(lock, encoding="utf-8")
    record(f"grant-exec {lock}")
    try:
        rc = subprocess.run(args[args.index("--") + 1:]).returncode
        sys.exit(rc)
    finally:
        active.unlink(missing_ok=True)
        record(f"release-exec {lock}")
else:
    sys.exit(91)
''', encoding="utf-8")
    ps.chmod(0o700)

    # Mock mountpoint: returns 0 for NEST_MOUNT unless NEST_UNMOUNTED=1
    mp = bin_dir / "mountpoint"
    mp.write_text(r'''#!/usr/bin/env bash
set -eu
target="${@: -1}"
[[ "${NEST_UNMOUNTED:-0}" != 1 ]] || exit 1
[[ "$target" == "${NEST_MOUNT}" ]]
''', encoding="utf-8")
    mp.chmod(0o700)

    # Mock nest CLI backed by a JSON state file inside NEST_MOUNT
    nest = bin_dir / "nest"
    nest.write_text(r'''#!/usr/bin/env python3
import json, os, pathlib, socket, sys

log = pathlib.Path(os.environ["CALLS"])
nest_mount = pathlib.Path(os.environ["NEST_MOUNT"])
state_file = nest_mount / ".nest-state.json"
cluster_hosts = [h for h in os.environ.get("NEST_CLUSTER_HOSTS", f"{socket.gethostname().split('.')[0]},kakapo,cassowary,rhea,moa,ostrich").split(",") if h]

def record(line: str) -> None:
    with log.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")

def load_state() -> dict:
    return json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}

def save_state(state: dict) -> None:
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_file)

args = sys.argv[1:]
cmd = args[0] if args else ""
host_tag = os.environ.get("MOCK_HOST", "local")
record(f"nest[{host_tag}] " + " ".join(args))

if cmd == "where":
    path = args[-1]
    p = pathlib.Path(path)
    state = load_state()
    entry = state.get(path, {"sealed": False, "writing": 0, "hosts": [host_tag if host_tag != "local" else cluster_hosts[0]]})
    if os.environ.get("FAIL_NEST_SETTLE") == "1":
        print(json.dumps({"writing": 1, "hosts": []}))
        sys.exit(0)
    ready_set = set(entry.get("hosts", []))
    size = p.stat().st_size if p.is_file() else 0
    print(json.dumps({
        "writing": entry.get("writing", 0),
        "bytes": size,
        "hosts": [{"host": h, "ready": h in ready_set} for h in cluster_hosts],
    }))
elif cmd == "seal":
    path = args[-1]
    if os.environ.get("FAIL_NEST_SEAL") == "1":
        print("mock nest seal failure", file=sys.stderr)
        sys.exit(1)
    state = load_state()
    entry = state.get(path, {"sealed": False, "writing": 0, "hosts": [host_tag if host_tag != "local" else cluster_hosts[0]]})
    entry["sealed"] = True
    entry["writing"] = 0
    state[path] = entry
    save_state(state)
elif cmd == "ls":
    path = args[-1]
    p = pathlib.Path(path)
    if not p.is_file():
        sys.exit(1)
    state = load_state()
    entry = state.get(path, {"sealed": False, "writing": 0, "hosts": []})
    print(json.dumps({
        "path": path,
        "entries": [{
            "name": p.name,
            "kind": "regular",
            "size": p.stat().st_size,
            "sealed": bool(entry.get("sealed", False)),
            "writing_on": None if entry.get("writing", 0) == 0 else "writer",
            "hosts": list(entry.get("hosts", [])),
        }],
    }))
elif cmd == "replicate":
    if os.environ.get("FAIL_NEST_REPLICATE") == "1":
        print("mock nest replicate failure", file=sys.stderr)
        sys.exit(1)
    hosts_csv = args[args.index("--hosts") + 1]
    path = args[-1]
    state = load_state()
    entry = state.get(path, {"sealed": True, "writing": 0, "hosts": []})
    for h in hosts_csv.split(","):
        if h and h not in entry["hosts"]:
            entry["hosts"].append(h)
    state[path] = entry
    save_state(state)
elif cmd == "rm":
    for target in args[1:]:
        if target.startswith("-"):
            continue
        p = pathlib.Path(target)
        if p.is_file() or p.is_symlink():
            p.unlink()
        state = load_state()
        state.pop(target, None)
        save_state(state)
else:
    sys.exit(92)
''', encoding="utf-8")
    nest.chmod(0o700)

    # Mock docker: maps /wip inside the Spark container to $HOSTS_ROOT/$MOCK_HOST/wip!
    docker = bin_dir / "docker"
    docker.write_text(r'''#!/usr/bin/env bash
set -euo pipefail
host="${MOCK_HOST:-local}"
wip_root="$HOSTS_ROOT/$host/wip"
sub="${1:-}"
shift || true
case "$sub" in
  inspect)
    if [[ "$*" == *'.Mounts'* ]]; then
      printf '%s\n' "$wip_root"
    elif [[ "$*" == *'.State.Running'* ]]; then
      printf 'false\n'
    elif [[ "$*" == *'io.cuteafd.wip-cpu-seed'* ]]; then
      printf '1:0\n'
    else
      printf '\n'
    fi
    ;;
  start|stop)
    exit 0
    ;;
  exec)
    while [[ "${1:-}" == -* ]]; do
      case "$1" in -e|-w|-u) shift 2 ;; *) shift ;; esac
    done
    shift # container name
    # Rewrite /wip/ paths in arguments to this mock host's wip_root
    if [[ "${1:-}" == tar && "${FAIL_STAGE_TAR:-0}" == 1 ]]; then
      echo "mock tar staging failure" >&2
      exit 1
    fi
    rewritten=()
    for arg in "$@"; do
      rewritten+=("${arg//\/wip/$wip_root}")
    done
    exec "${rewritten[@]}"
    ;;
  *)
    exit 0
    ;;
esac
''', encoding="utf-8")
    docker.chmod(0o700)

    # Mock ssh: enforces LAN seed lease check AND runs remote commands with MOCK_HOST=<host>!
    ssh = bin_dir / "ssh"
    ssh.write_text(r'''#!/usr/bin/env bash
set -euo pipefail
while [[ "${1:-}" == -* ]]; do
  case "$1" in -o) shift 2 ;; *) shift ;; esac
done
host="$1"; shift
printf 'ssh %s %s\n' "$host" "$*" >>"$CALLS"
if [[ "$host" == kakapo || "$host" == cassowary ]]; then
  if [[ ! -e "$ACTIVE" ]] || [[ ",$(cat "$ACTIVE")," != *",$host,"* ]]; then
    echo "UNLEASED $host" >>"$CALLS"
    exit 92
  fi
fi
export MOCK_HOST="$host"
if [[ "$#" -eq 1 ]]; then
  exec bash -c "$1"
else
  exec bash -c "$*"
fi
''', encoding="utf-8")
    ssh.chmod(0o700)

    env = {
        "PATH": f"{bin_dir}:/usr/local/bin:/usr/bin:/bin",
        "CALLS": str(calls),
        "ACTIVE": str(active),
        "DENY_FILE": str(deny_file),
        "NEST_MOUNT": str(nest_mount),
        "HOSTS_ROOT": str(hosts_root),
        "REPO_ROOT": str(ROOT),
        "TMPDIR": str(tmp_path),
        "STATE": str(tmp_path / "state"),
        "HOME": str(tmp_path),
    }
    return env, calls, nest_mount, hosts_root, tmp_path


PRELUDE = r'''
set -euo pipefail
release_die() { echo "$*" >&2; exit 2; }
release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }
release_validate_host_value() { [[ "$2" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || release_die "bad host"; }
peerswarm_bin() { command -v peerswarm; }
peerswarm_repo_root() { echo /fixture; }
sleep() { command sleep .02; }
release_lan_seed_hosts=(kakapo cassowary)
IFS=, read -ra wip_hosts <<<"${WIP_HOSTS:-rhea,moa}"
seed_host="${REQUESTED:-kakapo}"
seed_explicit="${EXPLICIT:-0}"
wip_spark_leg="${SPARK_LEG:-1}"
role="${ROLE:-both}"
from_slot="${FROM_SLOT:-}"
slot="${SLOT:-target}"
spark_container=cuteafd-spark-expert-wip-fixture
state_dir="$STATE"
repo_root="$REPO_ROOT"
WIP_INSTANCE="${WIP_INSTANCE:-fixture}"
wip_generation="${WIP_GEN:-gen-fixture-1}"
wip_seed_transfer="${CUTEAFD_WIP_SEED_TRANSFER:-auto}"
mkdir -p "$state_dir/slots" "$state_dir/incoming" "$state_dir/slot-owners"
wip_slot_writer() {
  local host="$1"; shift
  if [[ -n "$host" ]]; then
    ssh -o BatchMode=yes "$host" "$(printf '%q ' python3 - "$@")" <"$repo_root/scripts/build/wip-slot-reuse.py"
  else
    python3 "$repo_root/scripts/build/wip-slot-reuse.py" "$@"
  fi
}
wip_spark_mount() {
  local root
  root="$(ssh -o BatchMode=yes "$1" "docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container'")"
  [[ -n "$root" ]] || release_die "$1: cannot resolve WIP mount"
  printf '%s\n' "$root"
}
wip_publish_expert() {
  local host="$1" root="$2" incoming="$3" status=0
  wip_slot_writer "$host" publish --root "$root" --slot "$slot" --generation "$wip_generation" \
    --role spark-expert --incoming "$incoming" || status=$?
  ssh -o BatchMode=yes "$host" "rm -rf '$incoming'"
  return "$status"
}
'''


def _run(nest_fixture, body: str, **overrides):
    env, calls, nest_mount, _, _ = nest_fixture
    override_mount = f'\nwip_nest_mountpoint() {{ printf "%s\\n" "{nest_mount}"; }}\n'
    script = (
        PRELUDE
        + HELPERS
        + override_mount
        + "\n"
        + CLONE_NEST
        + "\n"
        + READ
        + "\n"
        + DISTRIBUTE
        + "\n"
        + BUILD_FLOW
        + "\n"
        + body
    )
    result = subprocess.run(
        ["bash", "-c", script],
        env={**env, **overrides},
        capture_output=True,
        text=True,
        timeout=30,
    )
    trace = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
    assert not any("UNLEASED" in line for line in trace), f"unleased LAN seed access: {trace}"
    return result, trace


def test_wip_sh_syntax_and_stage_before_release_ordering():
    res = subprocess.run(["bash", "-n", str(ROOT / "wip.sh")], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    assert (
        BUILD_FLOW.index("build_expert")
        < BUILD_FLOW.index("wip_stage_expert_to_nest")
        < BUILD_FLOW.index("wip_build_resource_release")
        < BUILD_FLOW.index("wip_distribute_sealed_expert")
        < BUILD_FLOW.index("build_coordinator native")
    )


@pytest.mark.parametrize(
    "seed_host,wip_hosts,wip_target_hosts,nest_staged,from_nest,expected",
    [
        ("kakapo", "rhea,moa", "rhea,moa", 1, 0, "moa,rhea"),
        ("cassowary", "ostrich,rhea", "ostrich,rhea", 1, 0, "rhea,sparks"),
        ("rhea", "rhea,moa", "moa", 1, 0, "moa"),
        ("rhea", "rhea", "", 1, 0, ""),
        ("rhea", "rhea,moa", "moa", 1, 1, "moa,rhea"),
        ("kakapo", "rhea,moa", "rhea,moa", 0, 0, "kakapo,moa,rhea"),
        ("cassowary", "ostrich,rhea", "ostrich,rhea", 0, 0, "cassowary,rhea,sparks"),
    ],
)
def test_wip_distribute_locks_excludes_build_host_when_staged(
    nest_fixture, seed_host, wip_hosts, wip_target_hosts, nest_staged, from_nest, expected
):
    body = f'''
seed_host={seed_host!r}
IFS=, read -ra wip_hosts <<<{wip_hosts!r}
if [[ -n {wip_target_hosts!r} ]]; then
  IFS=, read -ra wip_target_hosts <<<{wip_target_hosts!r}
else
  wip_target_hosts=()
fi
wip_nest_staged={nest_staged}
wip_from_slot_nest_source={from_nest}
wip_distribute_locks
'''
    res, _ = _run(nest_fixture, body)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == expected


def test_new_spark_build_stages_before_release_and_distributes_even_when_kakapo_taken_exclusively(nest_fixture):
    env, _, nest_mount, hosts_root, _ = nest_fixture
    fp, _ = _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target")
    # Claim target slot ownership on serving Sparks so wip_publish_expert succeeds.
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")

    body = r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() {
  wip_require_lan_seed_lease "$seed_host"
  printf 'build-expert %s\n' "$seed_host" >>"$CALLS"
}
wip_retain_counterpart() { :; }
build_coordinator() {
  [[ ! -e "$ACTIVE" ]]
  printf 'coordinator %s\n' "$1" >>"$CALLS"
  if [[ "$1" == native ]]; then
    wip_read_seed_artifact "slots/$slot/spark-expert/workspace/.cuteafd-wip/PROGRAMS.json" "$state_dir/programs.json"
    wip_read_seed_artifact "slots/$slot/spark-expert/workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json" "$state_dir/receipt.json"
  fi
}
wip_build_selected_roles
wip_write_slot_nest_record "$state_dir/slots/$slot/spark-nest.json"
'''
    res, trace = _run(
        nest_fixture,
        body,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        DENY_AFTER_RELEASE="kakapo",
    )
    assert res.returncode == 0, res.stderr

    # 1. Staging (nest seal + local replication) MUST happen BEFORE releasing kakapo!
    idx_grant = trace.index("grant kakapo")
    idx_build = trace.index("build-expert kakapo")
    idx_seal = next(i for i, line in enumerate(trace) if "nest[kakapo] seal " in line)
    idx_release = trace.index("release kakapo")
    idx_takeover = trace.index("exclusive-takeover kakapo")
    idx_dist_req = trace.index("request-exec moa,rhea")
    idx_coord_native = trace.index("coordinator native")
    assert idx_grant < idx_build < idx_seal < idx_release < idx_takeover < idx_dist_req < idx_coord_native, trace

    # 2. Distribution MUST NOT lock or SSH kakapo after release!
    after_release = trace[idx_release + 1:]
    assert not any("kakapo" in line and not line.startswith("exclusive-takeover ") for line in after_release), after_release
    assert "grant-exec moa,rhea" in after_release and "release-exec moa,rhea" in after_release

    # 3. Both serving Sparks received exact sealed slot & fingerprint, and spark-nest.json is valid.
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp
    rec = json.loads((Path(env["STATE"]) / "slots/target/spark-nest.json").read_text())
    assert rec["schema"] == 1 and rec["slot"] == "target" and rec["fingerprint"] == fp
    assert rec["seed_host"] == "kakapo" and Path(rec["archive"]).is_file()
    assert hashlib.sha256(Path(rec["archive"]).read_bytes()).hexdigest() == rec["archive_sha256"]

    # 4. Late artifact reads during coordinator native succeeded from local SparkNest archive (no kakapo lease!).
    assert json.loads((Path(env["STATE"]) / "programs.json").read_text()) == {"programs": ["spark_fixture"]}
    assert json.loads((Path(env["STATE"]) / "receipt.json").read_text()) == {"role": "spark", "slot": "target"}


@pytest.mark.parametrize("with_record", [True, False])
def test_from_slot_coordinator_with_sparknest_never_locks_busy_lan_seed(nest_fixture, with_record):
    env, _, nest_mount, hosts_root, tmp_path = nest_fixture
    base_dir = tmp_path / "base-src"
    fp, _ = _make_sealed_slot_dir(base_dir, slot="base-slot")
    archive, sha256, size = _pack_nest_archive(base_dir, nest_mount, instance="fixture", slot="base-slot", fp=fp)

    state_base = Path(env["STATE"]) / "slots/base-slot"
    state_base.mkdir(parents=True, exist_ok=True)
    (state_base / "seed-host").write_text("kakapo\n", encoding="utf-8")
    if with_record:
        (state_base / "spark-nest.json").write_text(json.dumps({
            "schema": 1,
            "instance": "fixture",
            "slot": "base-slot",
            "fingerprint": fp,
            "archive": str(archive),
            "archive_sha256": sha256,
            "archive_bytes": size,
            "seed_host": "kakapo",
        }) + "\n", encoding="utf-8")

    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/cand-slot").write_text("gen-fixture-1\n", encoding="utf-8")

    body = r'''
wip_prepare_seed_access
[[ "$wip_from_slot_nest_source" == 1 ]]
[[ "${wip_container_hosts[*]}" == "rhea moa" ]]
wip_clone_expert_via_nest
[[ "$wip_nest_staged" == 1 ]]
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
wip_retain_counterpart() {
  if (( ${wip_from_slot_nest_source:-0} == 1 && ${wip_nest_staged:-0} == 1 )); then return 0; fi
  release_die "unexpected seed counterpart check"
}
build_coordinator() { printf 'coordinator %s\n' "$1" >>"$CALLS"; }
wip_build_selected_roles
'''
    res, trace = _run(
        nest_fixture,
        body,
        ROLE="coordinator",
        FROM_SLOT="base-slot",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res.returncode == 0, res.stderr
    assert not any("kakapo" in line or "cassowary" in line for line in trace), trace
    assert "request-exec moa,rhea" in trace and "grant-exec moa,rhea" in trace
    for h in ("rhea", "moa"):
        meta = json.loads((hosts_root / h / "wip/slots/cand-slot/spark-expert/META.json").read_text())
        assert meta["slot"] == "cand-slot" and meta["cloned_from"] == "base-slot"
        expected_fp = hashlib.sha256(
            (hosts_root / h / "wip/slots/cand-slot/spark-expert/META.json").read_bytes()
        ).hexdigest()
        assert (hosts_root / h / "wip/slots/cand-slot/spark-expert/FINGERPRINT").read_text().strip() == expected_fp


def test_from_slot_both_with_sparknest_hydrates_onto_free_fallback_build_host(nest_fixture):
    env, _, nest_mount, hosts_root, tmp_path = nest_fixture
    base_dir = tmp_path / "base-src"
    fp, _ = _make_sealed_slot_dir(base_dir, slot="base-slot")
    archive, sha256, size = _pack_nest_archive(base_dir, nest_mount, instance="fixture", slot="base-slot", fp=fp)

    state_base = Path(env["STATE"]) / "slots/base-slot"
    state_base.mkdir(parents=True, exist_ok=True)
    (state_base / "seed-host").write_text("kakapo\n", encoding="utf-8")
    (state_base / "spark-nest.json").write_text(json.dumps({
        "schema": 1, "instance": "fixture", "slot": "base-slot",
        "fingerprint": fp, "archive": str(archive), "archive_sha256": sha256,
        "archive_bytes": size, "seed_host": "kakapo",
    }) + "\n", encoding="utf-8")
    (hosts_root / "rhea/wip/slot-owners/cand-slot").write_text("gen-fixture-1\n", encoding="utf-8")

    body = r'''
wip_prepare_seed_access
[[ "$wip_from_slot_nest_hydrate" == 1 ]]
[[ "$seed_host" == rhea ]]
wip_hydrate_expert_clone_from_nest "$seed_host"
wip_build_resource_release explicit
'''
    res, trace = _run(
        nest_fixture,
        body,
        ROLE="both",
        FROM_SLOT="base-slot",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res.returncode == 0, res.stderr
    lease_events = [line for line in trace if line.startswith(("request ", "grant ", "release "))]
    assert lease_events == ["request rhea", "grant rhea", "release rhea"], trace
    assert not any("kakapo" in line or "cassowary" in line for line in trace), trace
    meta = json.loads((hosts_root / "rhea/wip/slots/cand-slot/spark-expert/META.json").read_text())
    assert meta["slot"] == "cand-slot" and meta["cloned_from"] == "base-slot"


def test_legacy_from_slot_without_sparknest_copy_preserves_safe_fallback(nest_fixture):
    env, _, nest_mount, hosts_root, _ = nest_fixture
    state_base = Path(env["STATE"]) / "slots/legacy-slot"
    state_base.mkdir(parents=True, exist_ok=True)
    (state_base / "seed-host").write_text("cassowary\n", encoding="utf-8")

    # 1. No SparkNest archive and cassowary denied -> fails closed without touching serving replicas.
    res_denied, trace_denied = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
        DENIED="cassowary",
    )
    assert res_denied.returncode != 0
    assert "required source WIP seed lease unavailable" in res_denied.stderr
    assert trace_denied == ["request cassowary"]

    # 2. spark-nest.json pointing to an ABSENT archive falls back cleanly with notice (never silently reads missing path).
    absent_archive = nest_mount / "build-cache/wip/fixture/legacy-slot" / ("a" * 64 + ".tar.zst")
    (state_base / "spark-nest.json").write_text(json.dumps({
        "schema": 1, "instance": "fixture", "slot": "legacy-slot",
        "fingerprint": "a" * 64, "archive": str(absent_archive), "seed_host": "cassowary",
    }) + "\n", encoding="utf-8")
    (nest_fixture[1]).unlink(missing_ok=True)
    res_absent, trace_absent = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
        DENIED="cassowary",
    )
    assert res_absent.returncode != 0
    assert "staged SparkNest archive absent" in res_absent.stderr
    assert "required source WIP seed lease unavailable" in res_absent.stderr
    assert trace_absent == ["request cassowary"]

    # 3. spark-nest.json pointing to a CORRUPT / digest-mismatched archive FAILS CLOSED immediately!
    fp, _ = _make_sealed_slot_dir(hosts_root / "cassowary/wip/slots/legacy-slot/spark-expert", slot="legacy-slot")
    archive, _, size = _pack_nest_archive(
        hosts_root / "cassowary/wip/slots/legacy-slot/spark-expert",
        nest_mount, instance="fixture", slot="legacy-slot", fp=fp,
    )
    (state_base / "spark-nest.json").write_text(json.dumps({
        "schema": 1, "instance": "fixture", "slot": "legacy-slot",
        "fingerprint": fp, "archive": str(archive),
        "archive_sha256": "0" * 64, "archive_bytes": size, "seed_host": "cassowary",
    }) + "\n", encoding="utf-8")
    (nest_fixture[1]).unlink(missing_ok=True)
    res_corrupt, trace_corrupt = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
    )
    assert res_corrupt.returncode != 0
    assert "SparkNest archive integrity check failed" in res_corrupt.stderr
    assert not any(line.startswith("request ") for line in trace_corrupt)

    # 4. Malformed spark-nest.json FAILS CLOSED immediately before any lease request!
    (state_base / "spark-nest.json").write_text("{not valid json\n", encoding="utf-8")
    (nest_fixture[1]).unlink(missing_ok=True)
    res_malformed, trace_malformed = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
    )
    assert res_malformed.returncode != 0
    assert "invalid SparkNest metadata" in res_malformed.stderr
    assert not any(line.startswith("request ") for line in trace_malformed)

    # 5. Legacy directory with TWO .tar.zst archives (ambiguous, no spark-nest.json) refuses to guess and falls back cleanly.
    (state_base / "spark-nest.json").unlink()
    second_archive = archive.with_name("b" * 64 + ".tar.zst")
    second_archive.write_bytes(archive.read_bytes())
    (nest_fixture[1]).unlink(missing_ok=True)
    res_ambig, trace_ambig = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
        DENIED="cassowary",
    )
    assert res_ambig.returncode != 0
    assert "required source WIP seed lease unavailable" in res_ambig.stderr
    assert trace_ambig == ["request cassowary"]


@pytest.mark.parametrize("fail_env", [{"FAIL_STAGE_TAR": "1"}, {"FAIL_NEST_SEAL": "1"}])
def test_staging_failure_fails_closed_cleans_partial_and_releases_build_lease(nest_fixture, fail_env):
    env, _, nest_mount, hosts_root, _ = nest_fixture
    _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target")

    body = r'''
wip_prepare_seed_access
wip_stage_expert_to_nest
'''
    res, trace = _run(
        nest_fixture,
        body,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        **fail_env,
    )
    assert res.returncode != 0
    # Build lease MUST be released cleanly on failure via EXIT trap!
    assert "grant kakapo" in trace and "release kakapo" in trace
    assert not Path(env["ACTIVE"]).exists()
    # No partial or unsealed archive may remain visible on SparkNest!
    slot_nest_dir = nest_mount / "build-cache/wip/fixture/target"
    leftovers = list(slot_nest_dir.iterdir()) if slot_nest_dir.exists() else []
    assert leftovers == [], f"leftover files after failed staging: {leftovers}"
    assert not (Path(env["STATE"]) / "slots/target/spark-nest.json").exists()


def test_failed_nest_clone_rollback_removes_created_sparknest_archive(nest_fixture):
    env, _, nest_mount, _, tmp_path = nest_fixture
    base_dir = tmp_path / "base-src"
    fp, _ = _make_sealed_slot_dir(base_dir, slot="base-slot")
    archive, sha256, size = _pack_nest_archive(base_dir, nest_mount, instance="fixture", slot="base-slot", fp=fp)

    state_dir = Path(env["STATE"])
    (state_dir / "slots/base-slot").mkdir(parents=True, exist_ok=True)
    (state_dir / "slots/base-slot/seed-host").write_text("kakapo\n", encoding="utf-8")
    (state_dir / "slots/base-slot/spark-nest.json").write_text(json.dumps({
        "schema": 1, "instance": "fixture", "slot": "base-slot",
        "fingerprint": fp, "archive": str(archive), "archive_sha256": sha256,
        "archive_bytes": size, "seed_host": "kakapo",
    }) + "\n", encoding="utf-8")

    body = r'''
trap wip_build_resource_release EXIT
wip_slot_writer '' claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"
wip_prepare_seed_access
wip_clone_created_slot=1
mkdir -p "$state_dir/slots/$slot"
wip_clone_expert_via_nest
test -f "$wip_nest_archive"
# Simulate coordinator compile failure before wip_build_sealed=1!
exit 1
'''
    res, _ = _run(
        nest_fixture,
        body,
        ROLE="coordinator",
        FROM_SLOT="base-slot",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res.returncode == 1
    assert not (state_dir / "slots/cand-slot").exists()
    cand_nest_dir = nest_mount / "build-cache/wip/fixture/cand-slot"
    assert not list(cand_nest_dir.glob("*.tar.zst")) if cand_nest_dir.exists() else True
    # Base slot's SparkNest archive MUST remain intact!
    assert archive.is_file()


def test_coordinator_retry_in_place_uses_sparknest_without_busy_lan_seed(nest_fixture):
    env, _, nest_mount, hosts_root, tmp_path = nest_fixture
    src_dir = tmp_path / "existing-src"
    fp, _ = _make_sealed_slot_dir(src_dir, slot="existing-slot")
    archive, sha256, size = _pack_nest_archive(src_dir, nest_mount, instance="fixture", slot="existing-slot", fp=fp)

    state_slot = Path(env["STATE"]) / "slots/existing-slot"
    state_slot.mkdir(parents=True, exist_ok=True)
    (state_slot / "seed-host").write_text("kakapo\n", encoding="utf-8")
    (state_slot / "spark-nest.json").write_text(json.dumps({
        "schema": 1, "instance": "fixture", "slot": "existing-slot",
        "fingerprint": fp, "archive": str(archive), "archive_sha256": sha256,
        "archive_bytes": size, "seed_host": "kakapo",
    }) + "\n", encoding="utf-8")
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/existing-slot").write_text("gen-fixture-1\n", encoding="utf-8")

    body = r'''
wip_prepare_seed_access
[[ "$wip_spark_leg" == 1 && "$wip_nest_staged" == 1 && "$wip_from_slot_nest_source" == 1 ]]
wip_distribute_sealed_expert
'''
    res, trace = _run(
        nest_fixture,
        body,
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="existing-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res.returncode == 0, res.stderr
    assert not any("kakapo" in line or "cassowary" in line for line in trace), trace
    assert "request-exec moa,rhea" in trace
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/existing-slot/spark-expert/FINGERPRINT").read_text().strip() == fp


def test_stream_mode_skips_sparknest_and_keeps_lan_distribution_lock(nest_fixture):
    _, _, _, hosts_root, _ = nest_fixture
    _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target")

    body = r'''
wip_prepare_seed_access
wip_stage_expert_to_nest
[[ "$wip_nest_staged" == 0 ]]
locks="$(wip_distribute_locks)"
[[ "$locks" == "kakapo,moa,rhea" ]]
wip_build_resource_release explicit
'''
    res, trace = _run(
        nest_fixture,
        body,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        CUTEAFD_WIP_SEED_TRANSFER="stream",
    )
    assert res.returncode == 0, res.stderr
    assert not any(line.startswith("nest[") for line in trace), trace


def test_auto_seed_falls_back_to_free_rhea_stages_before_release_and_locks_only_moa(nest_fixture):
    _, _, _, hosts_root, _ = nest_fixture
    fp, _ = _make_sealed_slot_dir(hosts_root / "rhea/wip/slots/target/spark-expert", slot="target")
    (hosts_root / "moa/wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")

    body = r'''
wip_prepare_seed_access
[[ "$seed_host" == rhea ]]
[[ "${wip_target_hosts[*]}" == "moa" ]]
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() { printf 'build-expert %s\n' "$seed_host" >>"$CALLS"; }
wip_retain_counterpart() { :; }
build_coordinator() { printf 'coordinator %s\n' "$1" >>"$CALLS"; }
wip_build_selected_roles
'''
    res, trace = _run(
        nest_fixture,
        body,
        REQUESTED="kakapo",
        EXPLICIT="0",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
        DENY_AFTER_RELEASE="rhea",
    )
    assert res.returncode == 0, res.stderr
    assert trace.index("grant rhea") < trace.index("build-expert rhea")
    assert trace.index("release rhea") < trace.index("request-exec moa")
    assert not any("kakapo" in line or "cassowary" in line for line in trace), trace
    assert (hosts_root / "moa/wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp
