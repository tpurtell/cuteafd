"""Offline regressions for LAN-seed SparkNest staging, record lifecycle, and slot cleanup (#1137)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
from pathlib import Path
import subprocess
import tarfile

import pytest

ROOT = Path(__file__).resolve().parents[2]
WIP = (ROOT / "wip.sh").read_text(encoding="utf-8")
HELPERS = WIP[WIP.index("# The seed Spark's lock:"):WIP.index("\n\ndocker info")]
RECREATE = WIP[WIP.index("\nif ((recreate)); then\n  check_remote_wip_root_ownership recreate"):WIP.index("\nif ((refresh_containers)); then")]
CLONE_NEST = WIP[WIP.index("# Re-seal $from_slot's SparkNest archive"):WIP.index('\nif [[ -n "$from_slot" ]]; then')]
REUSE_BLOCK = WIP[WIP.index("# Reuse needs each role's slot"):WIP.index("\nsync_local_source() {")]
READ = WIP[WIP.index("wip_read_seed_artifact() {"):WIP.index("# Fetch the verified SM121")]
DISTRIBUTE = WIP[WIP.index("wip_check_expert_readiness() {"):WIP.index("wip_build_selected_roles() {")]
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
        "artifact_manifest_sha256": hashlib.sha256(
            json.dumps(extra_files or {}, sort_keys=True).encode("utf-8")
        ).hexdigest(),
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
) -> tuple[Path, int]:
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
    size = archive.stat().st_size
    state_file = nest_mount / ".nest-state.json"
    state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    state[str(archive)] = {
        "sealed": sealed,
        "settled": True,
        "writing": 0,
        "where_polls": 2,
        "hosts": list(hosts if hosts is not None else ["kakapo", "rhea", "moa"]),
    }
    state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return archive, size


def _write_slot_meta_files(
    state_dir: Path,
    *,
    slot: str,
    seed_host: str,
    archive: Path | None = None,
    fp: str | None = None,
    size: int | None = None,
    instance: str = "fixture",
) -> None:
    slot_dir = state_dir / "slots" / slot
    slot_dir.mkdir(parents=True, exist_ok=True)
    (slot_dir / "seed-host").write_text(seed_host + "\n", encoding="utf-8")
    if archive is not None and fp is not None:
        rec = {
            "instance": instance,
            "slot": slot,
            "fingerprint": fp,
            "archive": str(archive),
            "seed_host": seed_host,
        }
        if size is not None:
            rec["archive_bytes"] = size
        (slot_dir / "spark-nest.json").write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@pytest.fixture
def nest_fixture(tmp_path):
    """Hermetic offline harness simulating peerswarm leases, multi-host SSH/Docker, and SparkNest."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    # Keep the mock host isolated even when zstd lives outside the system PATH.
    zstd = shutil.which("zstd")
    assert zstd, "SparkNest staging tests require zstd"
    (bin_dir / "zstd").symlink_to(Path(zstd).absolute())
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

    # Mock peerswarm resource holder/executor with dynamic post-release takeover.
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
    time.sleep(0.01)
    counted = lock == "sparks:1"
    if counted:
        lock = os.environ.get("WINNER", "ostrich")
    grant = {"ticket_seq": 77, "resources": [lock], "host": lock}
    if counted:
        grant.update(granted_locks=[lock], pool_grants={"sparks": [lock]})
    ready = pathlib.Path(args[args.index("--ready-file") + 1])
    active.write_text(lock, encoding="utf-8")
    record(f"grant {lock}")
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(json.dumps(grant), encoding="utf-8")
    tmp.replace(ready)

    def stop(*_):
        active.unlink(missing_ok=True)
        # Snapshot whether slot records already existed strictly BEFORE lease release!
        state_slot = pathlib.Path(os.environ["STATE"]) / "slots" / os.environ.get("SLOT", "target")
        has_nest = (state_slot / "spark-nest.json").is_file()
        has_seed = (state_slot / "seed-host").is_file()
        record(f"pre-release-records {lock} nest={int(has_nest)} seed={int(has_seed)}")
        record(f"release {lock}")
        takeover = os.environ.get("DENY_AFTER_RELEASE", "").strip()
        if takeover:
            deny_file.write_text(takeover + "\n", encoding="utf-8")
            record(f"exclusive-takeover {takeover}")
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    while True:
        time.sleep(0.01)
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

    # Fast mock sleep for remote bash -s subshells (e.g. nest_settle poll).
    slp = bin_dir / "sleep"
    slp.write_text("#!/usr/bin/env bash\nexec /bin/sleep 0.005\n", encoding="utf-8")
    slp.chmod(0o700)

    # Mock mountpoint: returns 0 for NEST_MOUNT unless NEST_UNMOUNTED=1
    mp = bin_dir / "mountpoint"
    mp.write_text(r'''#!/usr/bin/env bash
set -eu
target="${@: -1}"
[[ "${NEST_UNMOUNTED:-0}" != 1 ]] || exit 1
[[ "$target" == "${NEST_MOUNT}" ]]
''', encoding="utf-8")
    mp.chmod(0o700)

    # Strict mock nest CLI:
    # - `where` requires the file to exist on disk and transitions writing 1 -> 0
    #   across two polls before marking the file committed (`settled=True`).
    # - `seal` REFUSES missing/empty files, active `.partial-*` siblings, corrupt
    #   zstd streams, or uncommitted files (catches "seal before copy complete" and
    #   "no wait for SparkNest commit" mutations!).
    nest = bin_dir / "nest"
    nest.write_text(r'''#!/usr/bin/env python3
import json, os, pathlib, shutil, socket, subprocess, sys

log = pathlib.Path(os.environ["CALLS"])
nest_mount = pathlib.Path(os.environ["NEST_MOUNT"])
state_file = nest_mount / ".nest-state.json"
local_name = socket.gethostname().split(".")[0]
cluster_hosts = [h for h in os.environ.get(
    "NEST_CLUSTER_HOSTS", f"{local_name},kakapo,cassowary,rhea,moa,ostrich"
).split(",") if h]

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
    if os.environ.get("FAIL_NEST_SETTLE") == "1":
        print("mock nest where failure", file=sys.stderr)
        sys.exit(1)
    if not p.is_file():
        print(json.dumps({"writing": 1, "hosts": []}))
        sys.exit(0)
    state = load_state()
    entry = state.get(path)
    if entry is None:
        entry = {
            "sealed": False,
            "settled": False,
            "writing": 1,
            "where_polls": 0,
            "hosts": [host_tag if host_tag != "local" else local_name],
        }
    polls = int(entry.get("where_polls", 0)) + 1
    entry["where_polls"] = polls
    if polls >= 2 or entry.get("settled"):
        entry["writing"] = 0
        entry["settled"] = True
    else:
        entry["writing"] = 1
    state[path] = entry
    save_state(state)
    ready_set = set(entry.get("hosts", []))
    print(json.dumps({
        "writing": entry["writing"],
        "bytes": p.stat().st_size,
        "hosts": [{"host": h, "ready": h in ready_set} for h in cluster_hosts],
    }))
elif cmd == "seal":
    path = args[-1]
    p = pathlib.Path(path)
    if os.environ.get("FAIL_NEST_SEAL") == "1":
        print("mock nest seal failure", file=sys.stderr)
        sys.exit(1)
    if not p.is_file() or p.stat().st_size <= 0:
        print(f"mock nest seal: refusing missing or empty file {path}", file=sys.stderr)
        sys.exit(1)
    partials = list(p.parent.glob(".*.partial-*"))
    if partials:
        print(f"mock nest seal: refusing while partial copy remains: {partials}", file=sys.stderr)
        sys.exit(1)
    zchk = subprocess.run(["zstd", "-t", "-q", str(p)], capture_output=True)
    if zchk.returncode != 0:
        print(f"mock nest seal: refusing incomplete/corrupt zstd archive {path}", file=sys.stderr)
        sys.exit(1)
    state = load_state()
    entry = state.get(path)
    if not entry or not entry.get("settled") or entry.get("writing", 1) != 0:
        print(f"mock nest seal: refusing uncommitted archive (no nest_settle commit wait) {path}", file=sys.stderr)
        sys.exit(1)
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
    entry = state.get(path, {"sealed": False, "writing": 1, "hosts": []})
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
    p = pathlib.Path(path)
    state = load_state()
    entry = state.get(path)
    if not p.is_file() or not entry or not entry.get("sealed"):
        print(f"mock nest replicate: refusing missing or unsealed file {path}", file=sys.stderr)
        sys.exit(1)
    for h in hosts_csv.split(","):
        if h and h not in entry["hosts"]:
            entry["hosts"].append(h)
    state[path] = entry
    save_state(state)
elif cmd == "rm":
    if os.environ.get("FAIL_NEST_RM") == "1":
        print("mock nest rm failure", file=sys.stderr)
        sys.exit(1)
    recursive = "-r" in args[1:] or "--recursive" in args[1:]
    state = load_state()
    for target in args[1:]:
        if target.startswith("-"):
            continue
        p = pathlib.Path(target)
        if p.is_dir() and not p.is_symlink():
            if not recursive:
                sys.exit(1)
            shutil.rmtree(p)
            prefix = str(p).rstrip("/") + "/"
            for k in [k for k in state if k == str(p) or k.startswith(prefix)]:
                state.pop(k, None)
        elif p.is_file() or p.is_symlink():
            p.unlink()
            state.pop(target, None)
    save_state(state)
else:
    sys.exit(92)
''', encoding="utf-8")
    nest.chmod(0o700)

    # Mock docker: maps /wip inside the Spark container to $HOSTS_ROOT/$MOCK_HOST/wip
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
    if [[ "${1:-}" == tar && "${FAIL_STAGE_TAR:-0}" == 1 ]]; then
      echo "mock tar staging failure" >&2
      exit 1
    fi
    rewritten=()
    for arg in "$@"; do
      rewritten+=("${arg//\/wip/$wip_root}")
    done
    if [[ "${rewritten[0]:-}" == bash && "${rewritten[1]:-}" == -s ]]; then
      sed "s|/wip|$wip_root|g" | exec "${rewritten[@]}"
    fi
    exec "${rewritten[@]}"
    ;;
  *)
    exit 0
    ;;
esac
''', encoding="utf-8")
    docker.chmod(0o700)

    # Mock ssh: enforces LAN seed lease check and executes remote commands with MOCK_HOST=<host>.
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
sleep() { command sleep 0.002; }
release_lan_seed_hosts=(kakapo cassowary)
wip_hosts=()
if [[ -n "${WIP_HOSTS-rhea,moa}" ]]; then
  IFS=, read -ra wip_hosts <<<"${WIP_HOSTS-rhea,moa}"
fi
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
wip_seed_rdma=1
release_is_lan_seed "$seed_host" && wip_seed_rdma=0 || true
wip_seed_serves=0
wip_target_hosts=()
for _h in "${wip_hosts[@]}"; do
  if [[ "$_h" == "$seed_host" ]]; then wip_seed_serves=1; else wip_target_hosts+=("$_h"); fi
done
wip_container_hosts=("${wip_hosts[@]}")
((wip_seed_serves)) || wip_container_hosts=("$seed_host" "${wip_hosts[@]}")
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


def test_wip_sh_syntax_and_lifecycle_ordering():
    res = subprocess.run(["bash", "-n", str(ROOT / "wip.sh")], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    assert (
        BUILD_FLOW.index('rm -f "$state_dir/slots/$slot/spark-nest.json"')
        < BUILD_FLOW.index("\n    build_expert\n")
        < BUILD_FLOW.index("wip_stage_expert_to_nest")
        < BUILD_FLOW.index("wip_write_slot_records")
        < BUILD_FLOW.index("wip_build_resource_release")
        < BUILD_FLOW.index("wip_distribute_sealed_expert")
        < BUILD_FLOW.index("build_coordinator native")
    )


@pytest.mark.parametrize(
    "seed_host,wip_hosts,wip_target_hosts,nest_staged,from_nest,expected",
    [
        ("kakapo", "rhea,moa", "rhea,moa", 1, 0, "moa,rhea"),
        ("cassowary", "ostrich,rhea", "ostrich,rhea", 1, 0, "rhea,sparks"),
        ("rhea", "rhea,moa", "moa", 0, 0, "moa"),
        ("rhea", "rhea", "", 0, 0, ""),
        ("rhea", "rhea,moa", "moa", 1, 1, "moa,rhea"),
        ("kakapo", "rhea,moa", "rhea,moa", 0, 0, "kakapo,kakapo-gpu,moa,rhea"),
        ("cassowary", "ostrich,rhea", "ostrich,rhea", 0, 0, "cassowary,cassowary-gpu,rhea,sparks"),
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


def test_lan_build_settles_seals_records_before_release_and_serves_downstream_without_kakapo(nest_fixture):
    """Proves full LAN-seed lifecycle + guards against all 3 Finding 5 mutations:
    (1) seal before copy complete, (2) no wait for SparkNest commit, (3) record never written.
    """
    env, calls, nest_mount, hosts_root, _ = nest_fixture
    fp, _ = _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target")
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

    # 1. Exact ordering: grant < build < settle(where>=2) < seal < local replicate < records on disk < release < takeover < distribute < coordinator native.
    idx_grant = trace.index("grant kakapo")
    idx_build = trace.index("build-expert kakapo")
    where_idxs = [i for i, line in enumerate(trace) if "nest[kakapo] where --json " in line]
    assert len(where_idxs) >= 2, f"nest_settle did not poll until writing==0: {trace}"
    idx_seal = next(i for i, line in enumerate(trace) if "nest[kakapo] seal " in line)
    idx_rep_local = next(i for i, line in enumerate(trace) if "nest[local] replicate --hosts " in line)
    idx_pre_rec = trace.index("pre-release-records kakapo nest=1 seed=1")
    idx_release = trace.index("release kakapo")
    idx_takeover = trace.index("exclusive-takeover kakapo")
    idx_dist_rhea = trace.index("request-exec rhea")
    idx_rel_rhea = trace.index("release-exec rhea")
    idx_dist_moa = trace.index("request-exec moa")
    idx_rel_moa = trace.index("release-exec moa")
    idx_coord_native = trace.index("coordinator native")
    assert "request-exec moa,rhea" not in trace
    assert (
        idx_grant
        < idx_build
        < where_idxs[0]
        < where_idxs[-1]
        < idx_seal
        < idx_rep_local
        < idx_pre_rec
        < idx_release
        < idx_takeover
        < idx_dist_rhea
        < idx_rel_rhea
        < idx_dist_moa
        < idx_rel_moa
        < idx_coord_native
    ), trace

    # 2. Zero kakapo traffic after release, and zero per-target nest replicate calls to rhea/moa!
    after_release = trace[idx_release + 1:]
    assert not any("kakapo" in line and not line.startswith("exclusive-takeover ") for line in after_release), after_release
    assert not any("replicate --hosts " in line for line in after_release), after_release

    # 3. Records written by wip_build_selected_roles itself (NOT manually by test!) and targets received exact slot.
    state_dir = Path(env["STATE"])
    assert (state_dir / "slots/target/seed-host").read_text().strip() == "kakapo"
    rec = json.loads((state_dir / "slots/target/spark-nest.json").read_text())
    assert rec["slot"] == "target" and rec["fingerprint"] == fp and rec["seed_host"] == "kakapo"
    assert Path(rec["archive"]).is_file()
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp
    assert json.loads((state_dir / "programs.json").read_text()) == {"programs": ["spark_fixture"]}
    assert json.loads((state_dir / "receipt.json").read_text()) == {"role": "spark", "slot": "target"}

    # 4. Downstream --from-slot --role coordinator consumes that written spark-nest.json while kakapo+cassowary are denied!
    calls.unlink(missing_ok=True)
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/cand-slot").write_text("gen-fixture-1\n", encoding="utf-8")
    clone_body = r'''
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
    res_clone, trace_clone = _run(
        nest_fixture,
        clone_body,
        ROLE="coordinator",
        FROM_SLOT="target",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res_clone.returncode == 0, res_clone.stderr
    assert not any("kakapo" in line or "cassowary" in line for line in trace_clone), trace_clone
    assert "request-exec moa,rhea" not in trace_clone
    assert "request-exec rhea" in trace_clone and "request-exec moa" in trace_clone
    cand_rec = json.loads((state_dir / "slots/cand-slot/spark-nest.json").read_text())
    assert cand_rec["slot"] == "cand-slot" and Path(cand_rec["archive"]).is_file()
    for h in ("rhea", "moa"):
        meta = json.loads((hosts_root / h / "wip/slots/cand-slot/spark-expert/META.json").read_text())
        assert meta["slot"] == "cand-slot" and meta["cloned_from"] == "target"


def test_finding1a_rebuild_abort_after_staging_retry_coordinator_uses_new_archive_without_kakapo(nest_fixture):
    """Finding 1(a): rebuild slot that already has spark-nest.json, abort after staging,
    then retry with --role coordinator while kakapo is busy -> must use NEW archive and NEVER lock kakapo.
    """
    env, calls, nest_mount, hosts_root, tmp_path = nest_fixture
    state_dir = Path(env["STATE"])

    old_src = tmp_path / "old-src"
    fp_old, _ = _make_sealed_slot_dir(old_src, slot="target", extra_files={"version.txt": "v1"})
    old_archive, old_size = _pack_nest_archive(old_src, nest_mount, instance="fixture", slot="target", fp=fp_old)
    _write_slot_meta_files(state_dir, slot="target", seed_host="kakapo", archive=old_archive, fp=fp_old, size=old_size)

    # New build produces fp_new on kakapo, then aborts right after staging + release!
    fp_new, _ = _make_sealed_slot_dir(
        hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target", extra_files={"version.txt": "v2"}
    )
    assert fp_new != fp_old

    abort_body = r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() { wip_require_lan_seed_lease "$seed_host"; printf 'build-expert %s\n' "$seed_host" >>"$CALLS"; }
wip_retain_counterpart() { :; }
wip_distribute_sealed_expert() {
  printf 'abort-after-staging\n' >>"$CALLS"
  exit 1
}
build_coordinator() { :; }
wip_build_selected_roles
'''
    res_abort, trace_abort = _run(
        nest_fixture,
        abort_body,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        DENY_AFTER_RELEASE="kakapo",
    )
    assert res_abort.returncode == 1
    assert "pre-release-records kakapo nest=1 seed=1" in trace_abort
    assert not old_archive.exists(), "old archive should be pruned after new archive seals"
    rec_after_abort = json.loads((state_dir / "slots/target/spark-nest.json").read_text())
    assert rec_after_abort["fingerprint"] == fp_new and Path(rec_after_abort["archive"]).is_file()

    # Now retry with --role coordinator while kakapo & cassowary are DENIED!
    calls.unlink(missing_ok=True)
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")
    retry_body = r'''
wip_prepare_seed_access
[[ "$wip_spark_leg" == 1 && "$wip_nest_staged" == 1 && "$wip_from_slot_nest_source" == 1 ]]
wip_distribute_sealed_expert
'''
    res_retry, trace_retry = _run(
        nest_fixture,
        retry_body,
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="target",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res_retry.returncode == 0, res_retry.stderr
    assert "falling back to seed host" not in res_retry.stderr
    assert not any("kakapo" in line or "cassowary" in line for line in trace_retry), trace_retry
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp_new
        assert (hosts_root / h / "wip/slots/target/spark-expert/version.txt").read_text() == "v2"


def test_finding1b_rebuild_seal_failure_deletes_old_record_so_retry_never_ships_old_half(nest_fixture):
    """Finding 1(b): rebuild slot with existing spark-nest.json, fail nest seal ->
    old spark-nest.json was deleted before build_expert, so --role coordinator retry
    NEVER exits 0 shipping the old Spark half.
    """
    env, calls, nest_mount, hosts_root, tmp_path = nest_fixture
    state_dir = Path(env["STATE"])

    old_src = tmp_path / "old-src"
    fp_old, _ = _make_sealed_slot_dir(old_src, slot="target", extra_files={"version.txt": "v1"})
    old_archive, old_size = _pack_nest_archive(old_src, nest_mount, instance="fixture", slot="target", fp=fp_old)
    _write_slot_meta_files(state_dir, slot="target", seed_host="kakapo", archive=old_archive, fp=fp_old, size=old_size)

    fp_new, _ = _make_sealed_slot_dir(
        hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target", extra_files={"version.txt": "v2"}
    )
    assert fp_new != fp_old

    fail_seal_body = r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() {
  # Old spark-nest.json MUST already be gone before build_expert starts!
  [[ ! -e "$state_dir/slots/$slot/spark-nest.json" ]]
  wip_require_lan_seed_lease "$seed_host"
  printf 'build-expert %s\n' "$seed_host" >>"$CALLS"
}
wip_retain_counterpart() { :; }
build_coordinator() { :; }
wip_build_selected_roles
'''
    res_fail, trace_fail = _run(
        nest_fixture,
        fail_seal_body,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        FAIL_NEST_SEAL="1",
    )
    assert res_fail.returncode != 0
    assert "grant kakapo" in trace_fail and "release kakapo" in trace_fail
    assert not (state_dir / "slots/target/spark-nest.json").exists()
    assert not (nest_mount / "build-cache/wip/fixture/target" / f"{fp_new}.tar.zst").exists()

    # Retry with --role coordinator while kakapo is busy: MUST NOT adopt old_archive or exit 0!
    calls.unlink(missing_ok=True)
    res_retry_busy, trace_retry_busy = _run(
        nest_fixture,
        "wip_prepare_seed_access\nwip_distribute_sealed_expert",
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="target",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo",
    )
    assert res_retry_busy.returncode != 0
    assert "recorded Spark source seed lease unavailable" in res_retry_busy.stderr
    assert trace_retry_busy == ["request kakapo"]

    # Retry once kakapo is free (and seal succeeds): acquires kakapo, stages fp_new, distributes fp_new (NEVER fp_old)!
    calls.unlink(missing_ok=True)
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")
    retry_free_body = r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
wip_retain_counterpart() { :; }
build_coordinator() { :; }
wip_build_selected_roles
'''
    res_retry_ok, _ = _run(
        nest_fixture,
        retry_free_body,
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="target",
        WIP_HOSTS="rhea,moa",
    )
    assert res_retry_ok.returncode == 0, res_retry_ok.stderr
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp_new
        assert (hosts_root / h / "wip/slots/target/spark-expert/version.txt").read_text() == "v2"


def test_finding2_stray_orphan_sparknest_archive_is_never_adopted(nest_fixture):
    """Finding 2: a stray sealed archive on SparkNest without spark-nest.json MUST NOT
    be adopted by a fresh --role coordinator build or --from-slot clone.
    """
    env, calls, nest_mount, _, tmp_path = nest_fixture
    orphan_src = tmp_path / "orphan-src"
    fp_orphan, _ = _make_sealed_slot_dir(orphan_src, slot="fresh-slot")
    _pack_nest_archive(orphan_src, nest_mount, instance="fixture", slot="fresh-slot", fp=fp_orphan)

    # 1. Fresh --role coordinator build: must keep wip_spark_leg=0 and never adopt orphan archive!
    res_fresh, trace_fresh = _run(
        nest_fixture,
        'wip_prepare_seed_access\n[[ "$wip_spark_leg" == 0 && "$wip_nest_staged" == 0 ]]',
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="fresh-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo",
    )
    assert res_fresh.returncode == 0, res_fresh.stderr
    assert not any(line.startswith("nest[") for line in trace_fresh), trace_fresh

    # 2. --from-slot without spark-nest.json (only seed-host=cassowary): must NOT adopt orphan archive!
    _write_slot_meta_files(Path(env["STATE"]), slot="fresh-slot", seed_host="cassowary")
    calls.unlink(missing_ok=True)
    res_clone, trace_clone = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="fresh-slot",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="cassowary",
    )
    assert res_clone.returncode != 0
    assert "required source WIP seed lease unavailable" in res_clone.stderr
    assert trace_clone == ["request cassowary"]


def test_finding3_fabric_seed_zero_targets_and_stream_mode_skip_sparknest_staging(nest_fixture):
    """RFC #1719 PR 0 + Finding 3:
    1. Fabric seeds (rhea/moa) now stage to SparkNest when /mnt/sparknest is mounted
       so per-host distribution unlocks the seed immediately; when SparkNest is
       unmounted (NEST_UNMOUNTED=1) or CUTEAFD_WIP_SEED_TRANSFER=stream, they fall back
       to streaming and delete any stale SparkNest archive folder.
    2. Zero-target builds and stream mode skip SparkNest staging.
    """
    env, calls, nest_mount, hosts_root, tmp_path = nest_fixture
    state_dir = Path(env["STATE"])

    # Pre-seed a stale SparkNest archive + record from an earlier kakapo build of the same slot.
    stale_src = tmp_path / "stale-src"
    fp_stale, _ = _make_sealed_slot_dir(stale_src, slot="target", extra_files={"version.txt": "old"})
    stale_archive, stale_size = _pack_nest_archive(stale_src, nest_mount, instance="fixture", slot="target", fp=fp_stale)
    _write_slot_meta_files(state_dir, slot="target", seed_host="kakapo", archive=stale_archive, fp=fp_stale, size=stale_size)

    # 1a. Auto-seed falls back to fabric seed rhea with SparkNest mounted -> stages fp_rhea
    #     to SparkNest before release, prunes stale archive, and distributes per-host to moa
    #     without re-locking rhea!
    fp_rhea, _ = _make_sealed_slot_dir(hosts_root / "rhea/wip/slots/target/spark-expert", slot="target", extra_files={"version.txt": "rhea"})
    (hosts_root / "moa/wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")
    body_rhea_nest = r'''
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
[[ "$wip_nest_staged" == 1 ]]
'''
    res_rhea_nest, trace_rhea_nest = _run(
        nest_fixture,
        body_rhea_nest,
        REQUESTED="kakapo",
        EXPLICIT="0",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
        DENY_AFTER_RELEASE="rhea",
    )
    assert res_rhea_nest.returncode == 0, res_rhea_nest.stderr
    assert any("nest[rhea] seal " in line for line in trace_rhea_nest), trace_rhea_nest
    assert "request-exec moa" in trace_rhea_nest
    assert not any("rhea" in line and "request-exec" in line for line in trace_rhea_nest), trace_rhea_nest
    assert (state_dir / "slots/target/seed-host").read_text().strip() == "rhea"
    rec_rhea = json.loads((state_dir / "slots/target/spark-nest.json").read_text())
    assert rec_rhea["fingerprint"] == fp_rhea and rec_rhea["seed_host"] == "rhea"
    assert not stale_archive.exists()
    assert (hosts_root / "moa/wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp_rhea

    # 1b. Rebuilding on fabric seed rhea in stream mode -> skips SparkNest staging,
    #     streams to moa, and deletes the stale SparkNest archive folder!
    calls.unlink(missing_ok=True)
    (tmp_path / "deny-locks").unlink(missing_ok=True)
    body_rhea_stream = r'''
wip_prepare_seed_access
[[ "$seed_host" == rhea ]]
[[ "${wip_target_hosts[*]}" == "moa" ]]
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() { printf 'build-expert %s\n' "$seed_host" >>"$CALLS"; }
wip_retain_counterpart() { :; }
distribute_expert_slot() { printf 'stream-distribute %s -> %s\n' "$seed_host" "$*" >>"$CALLS"; }
build_coordinator() { printf 'coordinator %s\n' "$1" >>"$CALLS"; }
wip_build_selected_roles
[[ "$wip_nest_staged" == 0 ]]
'''
    res_rhea, trace_rhea = _run(
        nest_fixture,
        body_rhea_stream,
        REQUESTED="kakapo",
        EXPLICIT="0",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
        CUTEAFD_WIP_SEED_TRANSFER="stream",
    )
    assert res_rhea.returncode == 0, res_rhea.stderr
    assert "stream-distribute rhea -> moa" in trace_rhea
    assert not any(" seal " in line or " replicate " in line for line in trace_rhea), trace_rhea
    assert (state_dir / "slots/target/seed-host").read_text().strip() == "rhea"
    assert not (state_dir / "slots/target/spark-nest.json").exists()
    assert not (nest_mount / "build-cache/wip/fixture/target").exists()

    # 2. LAN seed (kakapo) with zero distribution targets -> skips SparkNest staging!
    calls.unlink(missing_ok=True)
    _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/zero-target/spark-expert", slot="zero-target")
    res_zero, trace_zero = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
wip_stage_expert_to_nest
[[ "$wip_nest_staged" == 0 ]]
wip_build_resource_release explicit
''',
        REQUESTED="kakapo",
        EXPLICIT="1",
        SLOT="zero-target",
        WIP_HOSTS="",
    )
    assert res_zero.returncode == 0, res_zero.stderr
    assert not any(line.startswith("nest[") for line in trace_zero), trace_zero

    # 3. LAN seed with CUTEAFD_WIP_SEED_TRANSFER=stream -> skips SparkNest staging and keeps kakapo + kakapo-gpu!
    calls.unlink(missing_ok=True)
    _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/stream-slot/spark-expert", slot="stream-slot")
    res_stream, trace_stream = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
wip_stage_expert_to_nest
[[ "$wip_nest_staged" == 0 ]]
[[ "$(wip_distribute_locks)" == "kakapo,kakapo-gpu,moa,rhea" ]]
wip_build_resource_release explicit
''',
        REQUESTED="kakapo",
        EXPLICIT="1",
        SLOT="stream-slot",
        WIP_HOSTS="rhea,moa",
        CUTEAFD_WIP_SEED_TRANSFER="stream",
    )
    assert res_stream.returncode == 0, res_stream.stderr
    assert not any(line.startswith("nest[") for line in trace_stream), trace_stream


def test_finding3_slot_cleanup_deletes_sparknest_archive_folder(nest_fixture, monkeypatch):
    """Finding 3: all slot cleanup paths in this PR (wip.sh rollback + wip_nest_rm_path
    and wip-cards.py per-slot cleanup) remove the slot's SparkNest archive folder, and
    wip-cards.py propagates nest rm failures instead of silently exiting 0.
    """
    env, _, nest_mount, _, tmp_path = nest_fixture
    state_dir = Path(env["STATE"])

    # 1. wip.sh failed --from-slot rollback deletes cand-slot's SparkNest folder while keeping base-slot!
    base_dir = tmp_path / "base-src"
    fp, _ = _make_sealed_slot_dir(base_dir, slot="base-slot")
    base_archive, base_size = _pack_nest_archive(base_dir, nest_mount, instance="fixture", slot="base-slot", fp=fp)
    _write_slot_meta_files(state_dir, slot="base-slot", seed_host="kakapo", archive=base_archive, fp=fp, size=base_size)

    res_rb, _ = _run(
        nest_fixture,
        r'''
trap wip_build_resource_release EXIT
wip_slot_writer '' claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"
wip_prepare_seed_access
wip_clone_created_slot=1
mkdir -p "$state_dir/slots/$slot"
wip_clone_expert_via_nest
test -d "$(wip_nest_slot_dir "$slot")"
exit 1
''',
        ROLE="coordinator",
        FROM_SLOT="base-slot",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res_rb.returncode == 1
    assert not (state_dir / "slots/cand-slot").exists()
    assert not (nest_mount / "build-cache/wip/fixture/cand-slot").exists()
    assert base_archive.is_file()

    # 2. wip.sh wip_nest_rm_path deletes last slot folder and prunes emptied instance folder!
    res_rm, _ = _run(
        nest_fixture,
        'wip_nest_rm_path "$(wip_nest_slot_dir base-slot)"',
        SLOT="base-slot",
    )
    assert res_rm.returncode == 0, res_rm.stderr
    assert not (nest_mount / "build-cache/wip/fixture/base-slot").exists()
    assert not (nest_mount / "build-cache/wip/fixture").exists()

    # 3. wip-cards.py cleanup deletes only the cleaned slot's archive folder (keeping sibling slot)
    #    and prunes the instance folder when the last slot is cleaned!
    spec_cards = importlib.util.spec_from_file_location("wip_cards_mod", ROOT / "scripts/bench/wip-cards.py")
    assert spec_cards and spec_cards.loader
    cards = importlib.util.module_from_spec(spec_cards)
    spec_cards.loader.exec_module(cards)

    nest_wip = nest_mount / "build-cache/wip"
    slot_a = nest_wip / "inst-mc" / "slot-a"
    slot_b = nest_wip / "inst-mc" / "slot-b"
    slot_a.mkdir(parents=True, exist_ok=True)
    slot_b.mkdir(parents=True, exist_ok=True)
    (slot_a / "a.tar.zst").write_bytes(b"aaa")
    (slot_b / "b.tar.zst").write_bytes(b"bbb")

    cards_env = dict(env)

    def fake_cards_run(cmd, *args, **kwargs):
        if cmd[0] == "bash" and len(cmd) > 3 and cmd[3] == "nest-area":
            return subprocess.run(cmd, env=cards_env, capture_output=True, text=True, check=True)
        return subprocess.CompletedProcess(cmd, 0, "verified absent", "")

    monkeypatch.setattr(cards, "run", fake_cards_run)
    monkeypatch.setattr(cards, "cleanup_script", lambda *a, **k: "pass")
    monkeypatch.setattr(cards, "NEST_BUILD_AREA", nest_wip)

    cards.cleanup({"a": {"instance": "inst-mc", "slot": "slot-a", "staged_hosts": [], "seed_claims": []}}, "t1", False)
    assert not slot_a.exists()
    assert slot_b.is_dir() and (slot_b / "b.tar.zst").is_file()

    # 3b. NIT 5: when nest rm fails, wip-cards.py MUST NOT silently return 0!
    cards_env["FAIL_NEST_RM"] = "1"
    with pytest.raises(subprocess.CalledProcessError):
        cards.cleanup({"b": {"instance": "inst-mc", "slot": "slot-b", "staged_hosts": [], "seed_claims": []}}, "t2", False)
    assert slot_b.is_dir() and (slot_b / "b.tar.zst").is_file()

    cards_env.pop("FAIL_NEST_RM")
    cards.cleanup({"b": {"instance": "inst-mc", "slot": "slot-b", "staged_hosts": [], "seed_claims": []}}, "t2", False)
    assert not slot_b.exists()
    assert not (nest_wip / "inst-mc").exists()


def test_from_slot_both_with_sparknest_picks_free_pool_seed_without_hydrating_old_half(nest_fixture):
    env, _, nest_mount, _, tmp_path = nest_fixture
    base_dir = tmp_path / "base-src"
    fp, _ = _make_sealed_slot_dir(base_dir, slot="base-slot")
    archive, size = _pack_nest_archive(base_dir, nest_mount, instance="fixture", slot="base-slot", fp=fp)
    _write_slot_meta_files(Path(env["STATE"]), slot="base-slot", seed_host="kakapo", archive=archive, fp=fp, size=size)

    res, trace = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
[[ "$seed_host" == rhea ]]
wip_build_resource_release explicit
''',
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


def test_absent_unsealed_and_malformed_record_handling(nest_fixture):
    env, calls, nest_mount, hosts_root, _ = nest_fixture
    state_dir = Path(env["STATE"])

    # 1. Absent archive falls back cleanly to recorded seed-host with notice.
    absent = nest_mount / "build-cache/wip/fixture/legacy-slot" / ("a" * 64 + ".tar.zst")
    _write_slot_meta_files(state_dir, slot="legacy-slot", seed_host="cassowary", archive=absent, fp="a" * 64)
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

    # 2. Unsealed archive fails closed before any lease request!
    fp, _ = _make_sealed_slot_dir(hosts_root / "cassowary/wip/slots/legacy-slot/spark-expert", slot="legacy-slot")
    archive, size = _pack_nest_archive(
        hosts_root / "cassowary/wip/slots/legacy-slot/spark-expert",
        nest_mount, instance="fixture", slot="legacy-slot", fp=fp, sealed=False,
    )
    _write_slot_meta_files(state_dir, slot="legacy-slot", seed_host="cassowary", archive=archive, fp=fp, size=size)
    calls.unlink(missing_ok=True)
    res_unsealed, trace_unsealed = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
    )
    assert res_unsealed.returncode != 0
    assert "not sealed" in res_unsealed.stderr
    assert not any(line.startswith("request ") for line in trace_unsealed)

    # 3. Malformed spark-nest.json fails closed before any lease request!
    (state_dir / "slots/legacy-slot/spark-nest.json").write_text("{not valid json\n", encoding="utf-8")
    calls.unlink(missing_ok=True)
    res_bad, trace_bad = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-slot",
        SLOT="cand-slot",
    )
    assert res_bad.returncode != 0
    assert "invalid SparkNest metadata" in res_bad.stderr
    assert not any(line.startswith("request ") for line in trace_bad)


@pytest.mark.parametrize("fail_env", [{"FAIL_STAGE_TAR": "1"}, {"FAIL_NEST_SEAL": "1"}, {"FAIL_NEST_SETTLE": "1"}])
def test_staging_failure_cleans_partial_and_releases_build_lease(nest_fixture, fail_env):
    env, _, nest_mount, hosts_root, _ = nest_fixture
    _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target")

    res, trace = _run(
        nest_fixture,
        "wip_prepare_seed_access\nwip_stage_expert_to_nest",
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        **fail_env,
    )
    assert res.returncode != 0
    assert "grant kakapo" in trace and "release kakapo" in trace
    assert not Path(env["ACTIVE"]).exists()
    slot_nest_dir = nest_mount / "build-cache/wip/fixture/target"
    leftovers = list(slot_nest_dir.iterdir()) if slot_nest_dir.exists() else []
    assert leftovers == [], f"leftover files after failed staging: {leftovers}"
    assert not (Path(env["STATE"]) / "slots/target/spark-nest.json").exists()


@pytest.mark.parametrize("role_name", ["both", "expert"])
def test_r3_reused_expert_failed_seal_deletes_old_record_so_retry_never_ships_old_half(nest_fixture, role_name):
    """Review #4198 [IMPORTANT] 3: with wip_reused_expert=1 (wip_build_expert=0),
    spark-nest.json MUST be deleted before expert reuse publishes and before staging,
    so if nest seal fails, a subsequent --role coordinator retry NEVER exits 0
    distributing the old Spark half.
    """
    env, calls, nest_mount, hosts_root, tmp_path = nest_fixture
    state_dir = Path(env["STATE"])

    old_src = tmp_path / "old-src"
    fp_old, _ = _make_sealed_slot_dir(old_src, slot="target", extra_files={"version.txt": "v1"})
    old_archive, old_size = _pack_nest_archive(old_src, nest_mount, instance="fixture", slot="target", fp=fp_old)
    _write_slot_meta_files(state_dir, slot="target", seed_host="kakapo", archive=old_archive, fp=fp_old, size=old_size)

    # New reused expert slot published on kakapo has fp_new (v2).
    fp_new, _ = _make_sealed_slot_dir(
        hosts_root / "kakapo/wip/slots/target/spark-expert", slot="target", extra_files={"version.txt": "v2"}
    )
    assert fp_new != fp_old

    # 1. Verify top-level REUSE_BLOCK deletes spark-nest.json strictly BEFORE wip_reuse_role spark-expert runs!
    reuse_body = (
        r'''
wip_prepare_seed_access
wip_build_key="deadbeef"
wip_reuse_mode=on
wip_coordinator_key="coord-key"
wip_expert_key="expert-key"
wip_reuse_role() {
  if [[ "$1" == spark-expert ]]; then
    [[ ! -e "$state_dir/slots/$slot/spark-nest.json" ]]
    printf 'reuse-expert-checked-no-record\n' >>"$CALLS"
    return 0
  fi
  return 1
}
'''
        + REUSE_BLOCK
        + r'''
[[ "$wip_reused_expert" == 1 ]]
wip_build_resource_release explicit
'''
    )
    res_reuse, trace_reuse = _run(
        nest_fixture,
        reuse_body,
        ROLE=role_name,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
    )
    assert res_reuse.returncode == 0, res_reuse.stderr
    assert "reuse-expert-checked-no-record" in trace_reuse
    assert not (state_dir / "slots/target/spark-nest.json").exists()

    # 2. Re-create old spark-nest.json and run wip_build_selected_roles directly with
    #    wip_reused_expert=1 + FAIL_NEST_SEAL=1 -> old record MUST be deleted even though
    #    wip_build_expert=0!
    calls.unlink(missing_ok=True)
    _write_slot_meta_files(state_dir, slot="target", seed_host="kakapo", archive=old_archive, fp=fp_old, size=old_size)
    fail_seal_body = r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=1
build_expert() { release_die "build_expert must not run when wip_reused_expert=1"; }
wip_retain_counterpart() { :; }
build_coordinator() { :; }
wip_build_selected_roles
'''
    res_fail, trace_fail = _run(
        nest_fixture,
        fail_seal_body,
        ROLE=role_name,
        REQUESTED="kakapo",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        FAIL_NEST_SEAL="1",
    )
    assert res_fail.returncode != 0
    assert "grant kakapo" in trace_fail and "release kakapo" in trace_fail
    assert not (state_dir / "slots/target/spark-nest.json").exists()
    assert not (nest_mount / "build-cache/wip/fixture/target" / f"{fp_new}.tar.zst").exists()

    # 3. Coordinator retry while kakapo is busy MUST fail closed (NEVER exit 0 shipping fp_old)!
    calls.unlink(missing_ok=True)
    res_retry_busy, trace_retry_busy = _run(
        nest_fixture,
        "wip_prepare_seed_access\nwip_distribute_sealed_expert",
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="target",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo",
    )
    assert res_retry_busy.returncode != 0
    assert "recorded Spark source seed lease unavailable" in res_retry_busy.stderr
    assert trace_retry_busy == ["request kakapo"]

    # 4. Once kakapo is free (and seal succeeds), retry stages and ships fp_new (v2), NEVER fp_old!
    calls.unlink(missing_ok=True)
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")
    res_retry_ok, _ = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
wip_retain_counterpart() { :; }
build_coordinator() { :; }
wip_build_selected_roles
''',
        ROLE="coordinator",
        SPARK_LEG="0",
        SLOT="target",
        WIP_HOSTS="rhea,moa",
    )
    assert res_retry_ok.returncode == 0, res_retry_ok.stderr
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp_new
        assert (hosts_root / h / "wip/slots/target/spark-expert/version.txt").read_text() == "v2"


@pytest.mark.parametrize("role_name", ["both", "expert"])
def test_r3_from_slot_both_or_expert_on_legacy_slot_skips_old_build_host(nest_fixture, role_name):
    """Review #4198 [IMPORTANT] 4: --from-slot OLD --role both|expert on a legacy slot OLD
    with seed-host=kakapo and NO spark-nest.json MUST NOT touch or lock kakapo (falls back
    to any free pool seed, and allows a different explicit --seed).
    """
    env, calls, _, _, _ = nest_fixture
    state_dir = Path(env["STATE"])
    _write_slot_meta_files(state_dir, slot="legacy-old", seed_host="kakapo")
    assert not (state_dir / "slots/legacy-old/spark-nest.json").exists()

    # 1. Both LAN seeds busy -> falls back to free fabric pool seed rhea without ever touching kakapo!
    res_pool, trace_pool = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
[[ "$seed_host" == rhea ]]
wip_build_resource_release explicit
''',
        ROLE=role_name,
        FROM_SLOT="legacy-old",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo,cassowary",
    )
    assert res_pool.returncode == 0, res_pool.stderr
    lease_events = [line for line in trace_pool if line.startswith(("request ", "grant ", "release "))]
    assert lease_events == ["request rhea", "grant rhea", "release rhea"], trace_pool
    assert not any("kakapo" in line or "cassowary" in line for line in trace_pool), trace_pool

    # 2. Only kakapo busy -> picks free LAN seed cassowary without ever touching kakapo!
    calls.unlink(missing_ok=True)
    res_lan, trace_lan = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
[[ "$seed_host" == cassowary ]]
wip_build_resource_release explicit
''',
        ROLE=role_name,
        FROM_SLOT="legacy-old",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo",
    )
    assert res_lan.returncode == 0, res_lan.stderr
    lease_events_lan = [line for line in trace_lan if line.startswith(("request ", "grant ", "release "))]
    assert lease_events_lan == ["request cassowary", "grant cassowary", "release cassowary"], trace_lan
    assert not any("kakapo" in line for line in trace_lan), trace_lan

    # 3. Explicit --seed cassowary does NOT conflict with legacy-old's seed-host=kakapo!
    calls.unlink(missing_ok=True)
    res_explicit, trace_explicit = _run(
        nest_fixture,
        r'''
wip_prepare_seed_access
[[ "$seed_host" == cassowary && "$seed_explicit" == 1 ]]
wip_build_resource_release explicit
''',
        ROLE=role_name,
        FROM_SLOT="legacy-old",
        SLOT="cand-slot",
        REQUESTED="cassowary",
        EXPLICIT="1",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo",
    )
    assert res_explicit.returncode == 0, res_explicit.stderr
    lease_events_explicit = [line for line in trace_explicit if line.startswith(("request ", "grant ", "release "))]
    assert lease_events_explicit == ["request cassowary", "grant cassowary", "release cassowary"], trace_explicit
    assert not any("kakapo" in line for line in trace_explicit), trace_explicit

    # 4. Contrast: --role coordinator on that SAME legacy slot STILL requires kakapo!
    calls.unlink(missing_ok=True)
    res_coord, trace_coord = _run(
        nest_fixture,
        "wip_prepare_seed_access",
        ROLE="coordinator",
        FROM_SLOT="legacy-old",
        SLOT="cand-slot",
        WIP_HOSTS="rhea,moa",
        DENIED="kakapo",
    )
    assert res_coord.returncode != 0
    assert "required source WIP seed lease unavailable" in res_coord.stderr
    assert trace_coord == ["request kakapo"]


@pytest.mark.parametrize("role_name", ["both", "expert"])
@pytest.mark.parametrize("fail_at", ["after_stage", "replicate"])
def test_r3_failed_from_slot_both_or_expert_rollback_cleans_new_sparknest_archive(nest_fixture, role_name, fail_at):
    """Review #4198 [NIT] 5: failed --from-slot with --role both|expert cleans up any newly
    staged SparkNest archive for the failed slot (whether failure occurs during replicate or
    later before sealing), without touching the source slot's archive.
    """
    env, _, nest_mount, hosts_root, tmp_path = nest_fixture
    state_dir = Path(env["STATE"])

    base_src = tmp_path / "base-src"
    fp_base, _ = _make_sealed_slot_dir(base_src, slot="base-slot")
    base_archive, base_size = _pack_nest_archive(base_src, nest_mount, instance="fixture", slot="base-slot", fp=fp_base)
    _write_slot_meta_files(state_dir, slot="base-slot", seed_host="kakapo", archive=base_archive, fp=fp_base, size=base_size)

    # New expert build produces cand-slot on kakapo.
    fp_cand, _ = _make_sealed_slot_dir(hosts_root / "kakapo/wip/slots/cand-slot/spark-expert", slot="cand-slot")
    assert fp_cand != fp_base

    overrides = {
        "ROLE": role_name,
        "FROM_SLOT": "base-slot",
        "SLOT": "cand-slot",
        "REQUESTED": "kakapo",
        "EXPLICIT": "1",
        "WIP_HOSTS": "rhea,moa",
    }
    if fail_at == "replicate":
        overrides["FAIL_NEST_REPLICATE"] = "1"

    body = r'''
trap wip_build_resource_release EXIT
wip_slot_writer '' claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"
wip_prepare_seed_access
wip_clone_created_slot=1
mkdir -p "$state_dir/slots/$slot"
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() { wip_require_lan_seed_lease "$seed_host"; }
wip_retain_counterpart() { :; }
wip_distribute_sealed_expert() {
  test -d "$(wip_nest_slot_dir "$slot")"
  exit 1
}
build_coordinator() { :; }
wip_build_selected_roles
'''
    res, _ = _run(nest_fixture, body, **overrides)
    assert res.returncode != 0
    assert not (state_dir / "slots/cand-slot").exists()
    assert not (nest_mount / "build-cache/wip/fixture/cand-slot").exists()
    assert base_archive.is_file()


def test_r3_mutation_a_distribute_from_nest_rejects_unsealed_archive(nest_fixture):
    """Mutation gap (a): disabling wip_nest_is_sealed check in distribute_expert_slot_from_nest
    MUST fail loudly — an unsealed archive must never be extracted to serving Sparks.
    """
    _, _, nest_mount, hosts_root, tmp_path = nest_fixture
    src_dir = tmp_path / "unsealed-src"
    fp, _ = _make_sealed_slot_dir(src_dir, slot="target")
    archive, _ = _pack_nest_archive(src_dir, nest_mount, instance="fixture", slot="target", fp=fp, sealed=False)
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")

    body = f'''
wip_nest_staged=1
wip_nest_archive={str(archive)!r}
wip_nest_fingerprint={fp!r}
distribute_expert_slot_from_nest
'''
    res, _ = _run(nest_fixture, body, WIP_HOSTS="rhea,moa")
    assert res.returncode != 0
    assert "missing or unsealed" in res.stderr
    for h in ("rhea", "moa"):
        assert not (hosts_root / h / "wip/slots/target/spark-expert").exists()


def test_r3_mutation_b_distribute_from_nest_rejects_mismatched_target_fingerprint(nest_fixture):
    """Mutation gap (b): disabling the final FINGERPRINT check on serving Sparks in
    distribute_expert_slot_from_nest MUST fail loudly when an archive's extracted
    FINGERPRINT does not match the expected fingerprint.
    """
    _, _, nest_mount, hosts_root, tmp_path = nest_fixture
    src_dir = tmp_path / "bad-fp-src"
    fp_actual, _ = _make_sealed_slot_dir(src_dir, slot="target", extra_files={"version.txt": "wrong"})
    archive, _ = _pack_nest_archive(src_dir, nest_mount, instance="fixture", slot="target", fp=fp_actual, sealed=True)
    fp_expected = hashlib.sha256(b"different-expected-fingerprint").hexdigest()
    assert fp_expected != fp_actual
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")

    body = f'''
wip_nest_staged=1
wip_nest_archive={str(archive)!r}
wip_nest_fingerprint={fp_expected!r}
distribute_expert_slot_from_nest
'''
    res, _ = _run(nest_fixture, body, WIP_HOSTS="rhea,moa")
    assert res.returncode != 0
    assert "received a mismatched WIP slot fingerprint" in res.stderr


@pytest.mark.parametrize(
    "rel_target",
    [
        "build-cache/wip",
        "build-cache/wip/",
        "build-cache/wip//",
        "build-cache/wip/.",
        "build-cache/wip/..",
        "build-cache/wip/fixture/",
        "build-cache/wip/fixture/.",
        "build-cache/wip/fixture/..",
        "build-cache/wip/fixture//keep-slot",
        "build-cache/wip/fixture/keep-slot/",
        "build-cache/wip/fixture/keep-slot/extra",
        "build-cache/wip/.hidden",
        "build-cache/wip/fixture/.hidden",
        "build-cache/outside",
    ],
)
def test_r3_mutation_c_wip_nest_rm_path_rejects_unsafe_paths(nest_fixture, rel_target):
    """Mutation gap (c) + NIT 5: disabling or weakening path validation in wip_nest_rm_path
    (including wip// and wip/.) MUST fail loudly and NEVER delete files or whole areas.
    """
    _, _, nest_mount, _, _ = nest_fixture
    keep_file = nest_mount / "build-cache/wip/fixture/keep-slot/keep.tar.zst"
    keep_file.parent.mkdir(parents=True, exist_ok=True)
    keep_file.write_bytes(b"keep-me")
    other_file = nest_mount / "build-cache/wip/other-inst/other-slot/other.tar.zst"
    other_file.parent.mkdir(parents=True, exist_ok=True)
    other_file.write_bytes(b"other-inst")
    outside_file = nest_mount / "build-cache/outside/secret.txt"
    outside_file.parent.mkdir(parents=True, exist_ok=True)
    outside_file.write_text("do-not-delete\n", encoding="utf-8")

    target = str(nest_mount / rel_target)
    if rel_target.endswith("//"):
        target = str(nest_mount / "build-cache/wip") + "//"
    elif rel_target.endswith("/"):
        target = str(nest_mount / rel_target.rstrip("/")) + "/"
    elif rel_target.endswith("/."):
        target = str(nest_mount / rel_target[:-2]) + "/."
    elif rel_target.endswith("/.."):
        target = str(nest_mount / rel_target[:-3]) + "/.."
    elif "//" in rel_target:
        target = f"{nest_mount}/{rel_target}"

    res, trace = _run(nest_fixture, f'wip_nest_rm_path {target!r}')
    assert res.returncode != 0, f"expected refusal for {target!r}"
    assert "refusing unsafe SparkNest removal path" in res.stderr
    assert not any("nest[" in line and " rm " in line for line in trace), trace
    assert keep_file.is_file()
    assert other_file.is_file()
    assert outside_file.is_file()


@pytest.mark.parametrize(
    "recreate_local,recreate_remote,expect_deleted",
    [
        (1, 1, True),   # --role both --recreate
        (0, 1, True),   # --role expert --recreate
        (1, 0, False),  # --role coordinator --recreate (Spark leg untouched)
    ],
)
def test_r3_mutation_d_recreate_deletes_instance_sparknest_area(
    nest_fixture, recreate_local, recreate_remote, expect_deleted
):
    """Mutation gap (d): removing SparkNest deletion from the --recreate block in wip.sh
    MUST fail loudly; --recreate clears only this instance's SparkNest area when
    recreate_remote=1 and preserves sibling instances (and preserves everything when
    recreate_remote=0).
    """
    _, _, nest_mount, _, _ = nest_fixture
    inst_file_1 = nest_mount / "build-cache/wip/fixture/slot-1/a.tar.zst"
    inst_file_2 = nest_mount / "build-cache/wip/fixture/slot-2/b.tar.zst"
    sibling_file = nest_mount / "build-cache/wip/other-inst/slot-1/c.tar.zst"
    for p in (inst_file_1, inst_file_2, sibling_file):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"archive")

    body = (
        f'''
recreate=1
recreate_local={recreate_local}
recreate_remote={recreate_remote}
declare -A wip_remote_roots=([rhea]="/r/wip" [moa]="/m/wip" [kakapo]="/k/wip")
check_remote_wip_root_ownership() {{ :; }}
remove_wip_containers() {{ :; }}
wip_remote_root() {{ :; }}
'''
        + RECREATE
    )
    res, _ = _run(nest_fixture, body, WIP_HOSTS="rhea,moa")
    assert res.returncode == 0, res.stderr
    assert sibling_file.is_file(), "sibling WIP_INSTANCE SparkNest archive must never be deleted"
    if expect_deleted:
        assert not (nest_mount / "build-cache/wip/fixture").exists()
    else:
        assert inst_file_1.is_file() and inst_file_2.is_file()


def test_pr0_roce_counted_seed_stages_to_sparknest_before_release_and_distributes_per_host(nest_fixture):
    """RFC #1719 PR 0 (sec 2.3): an automatic counted RoCE seed (sparks:1 -> ostrich) stages the
    sealed slot archive to SparkNest BEFORE wip_build_resource_release explicit, so per-host
    distribution locks ONLY each target Spark (rhea, then moa) without re-locking ostrich."""
    env, calls, nest_mount, hosts_root, _ = nest_fixture
    fp, _ = _make_sealed_slot_dir(hosts_root / "ostrich/wip/slots/target/spark-expert", slot="target")
    for h in ("rhea", "moa"):
        (hosts_root / h / "wip/slot-owners/target").write_text("gen-fixture-1\n", encoding="utf-8")

    body = r'''
wip_seed_from_option=0
wip_prepare_seed_access
[[ "$seed_host" == ostrich && "$wip_counted_seed" == ostrich ]]
staging_dir="$state_dir"
wip_reused_coordinator=0
wip_reused_expert=0
build_expert() {
  wip_require_lan_seed_lease "$seed_host"
  printf 'build-expert %s\n' "$seed_host" >>"$CALLS"
}
wip_retain_counterpart() { :; }
build_coordinator() { printf 'coordinator %s\n' "$1" >>"$CALLS"; }
wip_build_selected_roles
[[ "$wip_nest_staged" == 1 ]]
'''
    res, trace = _run(
        nest_fixture,
        body,
        REQUESTED="rhea",
        EXPLICIT="0",
        WINNER="ostrich",
        WIP_HOSTS="ostrich,rhea,moa",
        DENIED="",
    )
    assert res.returncode == 0, (res.stdout, res.stderr, trace)
    idx_grant = trace.index("grant ostrich")
    idx_seal = next(i for i, line in enumerate(trace) if "nest[ostrich] seal " in line)
    idx_release = trace.index("release ostrich")
    idx_dist_rhea = trace.index("request-exec rhea")
    idx_dist_moa = trace.index("request-exec moa")
    assert idx_grant < idx_seal < idx_release < idx_dist_rhea < idx_dist_moa, trace
    assert not any("ostrich" in line and "request-exec" in line for line in trace), trace
    assert "request-exec moa,rhea" not in trace
    for h in ("rhea", "moa"):
        assert (hosts_root / h / "wip/slots/target/spark-expert/FINGERPRINT").read_text().strip() == fp

