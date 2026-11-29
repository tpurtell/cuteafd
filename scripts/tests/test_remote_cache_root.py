"""Every remote host path derives from one canonical root (Council #36 Phase A).

On a Spark, LAN build seed or maxq the root is that host's own
~/Developer/cuteafd/peerswarm.state/caches (release_remote_cache_root, and
cuteafd_paths.REMOTE_CACHE_ROOT in Python), expanded from that host's $HOME, never
this host's and never ~/.cache/cuteafd. The pre-PeerSwarm ~/.cache/cuteafd/builds
tree is read only so WIP cleanup can retire what was made there before the move.

CPU-only: `ssh` is an emulator that runs the joined remote command with `bash -c`
under a separate remote HOME (as the remote login shell would parse and expand it),
`scp` copies into that home, and docker is a logging stub. No host is contacted.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "scripts/lib/release-common.sh"
sys.path.insert(0, str(ROOT / "scripts/lib"))
import cuteafd_paths  # noqa: E402

REMOTE = cuteafd_paths.REMOTE_CACHE_ROOT
LEGACY = cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT
# The raptor cache root a WIP_ROOT is given under, deliberately not the Spark's home.
RAPTOR_CACHES = "/raptor-home/Developer/cuteafd/peerswarm.state/caches"

SSH = r'''#!/usr/bin/env bash
# ssh [-o OPT]... [-T|-n] HOST COMMAND...: the remote login shell parses the joined
# command under the remote host's HOME.
printf '%s\n' "$*" >> "$SSH_LOG"
while [[ "$1" == -o || "$1" == -F ]]; do shift 2; done
while [[ "$1" == -T || "$1" == -n ]]; do shift; done
[[ "$1" != unreachable ]] || exit 255
shift
export HOME="$REMOTE_HOME"
exec bash -c "$*"
'''
SCP = r'''#!/usr/bin/env bash
# scp -q SRC... HOST:DEST: copy into the emulated host's filesystem.
args=("$@"); dest="${args[-1]#*:}"; unset 'args[-1]'
for src in "${args[@]}"; do [[ "$src" == -* ]] || cp "$src" "$dest"; done
'''
DOCKER = r'''#!/usr/bin/env python3
import json, os, sys
with open(os.environ["DOCKER_LOG"], "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
state = os.environ.get("DOCKER_STATE", "")
mount = os.environ.get("DOCKER_WIP_MOUNT", "")
removed = state and os.path.exists(state)
if sys.argv[1:2] == ["rm"]:
    if state:
        open(state, "w").close()
    sys.exit(0)
if sys.argv[1:3] == ["container", "inspect"]:
    sys.exit(1)
if sys.argv[1:2] == ["inspect"]:
    if mount and not removed and any("/wip" in a for a in sys.argv):
        print(mount)
        sys.exit(0)
    sys.exit(1)
if sys.argv[1:3] == ["image", "inspect"]:
    print("image-id")
'''
FINDMNT = '#!/bin/sh\nprintf \'%s\\n\' \'{"filesystems":[{"source":"/dev/nvme0n1p2","fstype":"ext4","options":"rw"}]}\'\n'
LSBLK = '#!/bin/sh\nprintf "%s\\n" nvme0n1p2\n'


@pytest.fixture
def remote(tmp_path):
    """An emulated remote host whose HOME differs from this one's."""
    binary = tmp_path / "bin"
    binary.mkdir()
    for name, text in (("ssh", SSH), ("scp", SCP), ("docker", DOCKER), ("findmnt", FINDMNT), ("lsblk", LSBLK)):
        (binary / name).write_text(text)
        (binary / name).chmod(0o755)
    local_home, remote_home = tmp_path / "local-home", tmp_path / "spark-home"
    local_home.mkdir()
    remote_home.mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CUTEAFD_", "CARGO_", "KACHE_", "SCCACHE_", "WIP_", "PEERSWARM_"))}
    env.update(PATH=f"{binary}{os.pathsep}{env['PATH']}", HOME=str(local_home), REMOTE_HOME=str(remote_home),
               SSH_LOG=str(tmp_path / "ssh.log"), DOCKER_LOG=str(tmp_path / "docker.log"), CUTEAFD_CDI_CHECK="off")
    return dict(env=env, bin=binary, home=local_home, remote_home=remote_home, canonical=remote_home / REMOTE,
                legacy=remote_home / LEGACY, tmp=tmp_path)


def bash(script, env, *args, stdin=None):
    return subprocess.run(["bash", "-c", script, "test", *args], env=env, input=stdin,
                          capture_output=True, text=True, timeout=60)


def docker_runs(remote):
    log = Path(remote["env"]["DOCKER_LOG"])
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def wip_text():
    return (ROOT / "wip.sh").read_text()


def between(text, start, end):
    return text[text.index(start):text.index(end, text.index(start))]


# --------------------------------------------------------------------------- the helper itself

def test_shell_and_python_name_one_canonical_root(remote):
    result = bash(f'source "{COMMON}"; release_remote_cache_rel; release_remote_cache_root', remote["env"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [REMOTE, f"$HOME/{REMOTE}"]
    assert REMOTE == f"{cuteafd_paths.REMOTE_CHECKOUT}/peerswarm.state/caches"


def test_remote_cache_path_resolves_from_the_remote_home(remote):
    result = bash(f'source "{COMMON}"; release_remote_cache_path rhea; release_remote_cache_path rhea builds/wip-own',
                  remote["env"])
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [str(remote["canonical"]), str(remote["canonical"] / "builds/wip-own")]
    assert str(remote["home"]) not in result.stdout


@pytest.mark.parametrize("host,remote_home,message", [
    ("unreachable", None, "unreachable: cannot resolve the remote cache root"),
    ("rhea", "", "rhea: unexpected remote cache path"),  # an unset remote HOME
])
def test_remote_cache_path_fails_closed(remote, host, remote_home, message):
    env = dict(remote["env"])
    if remote_home is not None:
        env["REMOTE_HOME"] = remote_home
    result = bash(f'source "{COMMON}"; release_remote_cache_path {host} builds/x; echo unreachable-line', env)
    assert result.returncode == 2 and message in result.stderr
    assert "unreachable-line" not in result.stdout


# --------------------------------------------------------------------------- wip.sh: Spark containers

def wip_remote_root_setup(wip_root):
    """WIP_ROOT given on raptor, and wip.sh's translation of it for the Spark legs."""
    text = wip_text()
    line = text[text.index("((wip_spark_leg == 0)) || wip_remote_wip_root="):]
    line = line[:line.index("\n")]
    root = f"WIP_ROOT={shlex.quote(wip_root)}" if wip_root else "unset WIP_ROOT"
    return f"export CUTEAFD_CACHE_ROOT={RAPTOR_CACHES}\n{root}\nwip_spark_leg=1\nwip_remote_wip_root=__default__\n{line}\n"


def ensure_remote(remote, wip_root=None, remote_root=None):
    """ensure_remote_container for rhea; REMOTE_ROOT overrides the translated root text."""
    fn = "ensure_remote_container() {" + wip_text().split("ensure_remote_container() {", 1)[1].split("\nREMOTE\n}\n", 1)[0] + "\nREMOTE\n}\n"
    setup = f'''set -euo pipefail
repo_root="{ROOT}"
source "$repo_root/scripts/lib/release-common.sh"
source "$repo_root/scripts/build/compiler-cache.sh"
spark_container=cuteafd-spark-expert-wip-own
declare -A wip_spark_image_ids=([rhea]=image)
wip_toolchain_hash=abcd
WIP_INSTANCE=own
''' + wip_remote_root_setup(wip_root)
    if remote_root:
        setup += f"wip_remote_wip_root={shlex.quote(remote_root)}\n"
    return bash(setup + fn + "ensure_remote_container rhea\n", remote["env"])


def test_spark_container_root_caches_and_helper_resolve_on_the_sparks_home(remote):
    result = ensure_remote(remote)
    assert result.returncode == 0, result.stdout + result.stderr
    canonical = remote["canonical"]
    assert (canonical / "kache-helper-own/scripts/build/build-caches.sh").is_file()
    run = next(argv for argv in docker_runs(remote) if argv[0] == "run")
    volumes = [run[i + 1] for i, a in enumerate(run) if a == "-v"]
    assert f"{canonical}/builds/wip-own:/wip" in volumes
    sources = [dict(p.split("=", 1) for p in run[i + 1].split(",") if "=" in p)["src"]
               for i, a in enumerate(run) if a == "--mount"]
    assert sources and all(Path(s).is_relative_to(canonical) for s in sources), sources
    assert f"WIP_ROOT={canonical}/builds/wip-own" in run
    # Nothing under either home's ~/.cache, and nothing on this host at all.
    assert not (remote["remote_home"] / ".cache").exists()
    assert not any(remote["home"].iterdir())


def test_spark_container_takes_a_raptor_wip_root_under_its_own_home(remote):
    # wip-cards passes raptor's absolute WIP_ROOT; the Spark builds the same
    # builds-relative root under its own cache root, whatever its HOME.
    result = ensure_remote(remote, f"{RAPTOR_CACHES}/builds/configured/wip")
    assert result.returncode == 0, result.stdout + result.stderr
    run = next(argv for argv in docker_runs(remote) if argv[0] == "run")
    root = remote["canonical"] / "builds/configured/wip"
    assert f"{root}:/wip" in [run[i + 1] for i, a in enumerate(run) if a == "-v"]
    assert f"WIP_ROOT={root}" in run and not any("/raptor-home/" in a for a in run)


def test_wip_root_with_no_spark_counterpart_is_refused_before_any_host(remote):
    result = bash(f'set -euo pipefail\nsource "{COMMON}"\n' + wip_remote_root_setup("/elsewhere/wip") + "echo reached\n",
                  remote["env"])
    assert result.returncode == 2 and "names no WIP root on a Spark or seed" in result.stderr
    assert "reached" not in result.stdout and not Path(remote["env"]["SSH_LOG"]).exists()


@pytest.mark.parametrize("rel", [f"{LEGACY}/builds/wip-own", "elsewhere/wip-own", f"{REMOTE}/builds"])
def test_spark_container_refuses_a_new_root_outside_the_canonical_builds(remote, rel):
    result = ensure_remote(remote, remote_root=f"$HOME/{rel}")
    assert result.returncode != 0
    assert "outside" in result.stderr and "/builds/" in result.stderr
    assert not any(argv[0] == "run" for argv in docker_runs(remote))


# --------------------------------------------------------------------------- wip.sh: --recreate / --refresh-containers

def root_script():
    text = wip_text()
    return text.split("wip_remote_root_script=\"$(cat <<'ROOT'\n", 1)[1].split("\nROOT\n)\"", 1)[0]


def remote_root(remote, action, root, *parts, env=None, cache_root=None):
    """wip_remote_root as wip.sh sends it: through ssh, cache root unexpanded."""
    script = f'''set -euo pipefail
source "{COMMON}"
WIP_INSTANCE=own
spark_container=cuteafd-spark-expert-wip-own
wip_remote_root_script="$(cat <<'ROOT'
{root_script()}
ROOT
)"
''' + between(wip_text(), "wip_remote_root() {", "\ncheck_remote_wip_root_ownership() {") + "\n"
    if cache_root is not None:
        script += f"release_remote_cache_root() {{ printf '%s\\n' {shlex.quote(cache_root)}; }}\n"
    script += 'wip_remote_root "$@"\n'
    return bash(script, env or remote["env"], action, "rhea", root, *parts)


def populate(root):
    for part in ("build", "output", "slots", "incoming", "run", "cache", "source-staging"):
        (root / part).mkdir(parents=True, exist_ok=True)


def test_recreate_default_root_is_the_canonical_root_the_container_uses(remote):
    canonical, legacy = remote["canonical"] / "builds/wip-own", remote["legacy"] / "builds/wip-own"
    populate(canonical)
    populate(legacy)
    checked = remote_root(remote, "check-recreate", "__default__")
    assert checked.returncode == 0, checked.stderr
    assert checked.stdout.strip() == str(canonical)
    cleared = remote_root(remote, "clear", checked.stdout.strip(), "build", "slots")
    assert cleared.returncode == 0, cleared.stderr
    assert not (canonical / "build").exists() and not (canonical / "slots").exists()
    assert (canonical / "output").exists() and (canonical / "source-staging").exists()
    assert all((legacy / part).exists() for part in ("build", "slots"))


def recreate_section(remote, env, mode, wip_root=None):
    """wip.sh's --recreate/--refresh-containers block for role expert on one Spark."""
    text = wip_text()
    section = "recreate_local=1 recreate_remote=1" + text.split("recreate_local=1 recreate_remote=1", 1)[1].split(
        "preflight_existing_container_images() {", 1)[0]
    local_state = remote["tmp"] / "local-state"
    populate(local_state)
    script = f'''set -euo pipefail
source "{COMMON}"
WIP_INSTANCE=own
{wip_remote_root_setup(wip_root)}
role=expert recreate={int(mode == "recreate")} refresh_containers={int(mode == "refresh")}
state_dir="{local_state}"
coordinator_container="$(release_wip_container coordinator)"
spark_container="$(release_wip_container spark-expert)"
wip_container_hosts=(rhea)
{section}
'''
    return bash(script, env), local_state


def test_recreate_retires_a_container_that_still_mounts_the_legacy_root(remote):
    # A container made before the move: --recreate checks the root its /wip mount
    # names (cleanup only), then clears that root after the container is gone.
    canonical, legacy = remote["canonical"] / "builds/wip-own", remote["legacy"] / "builds/wip-own"
    populate(canonical)
    populate(legacy)
    env = dict(remote["env"], DOCKER_WIP_MOUNT=str(legacy), DOCKER_STATE=str(remote["tmp"] / "removed"))
    result, local_state = recreate_section(remote, env, "recreate")
    assert result.returncode == 0, result.stderr
    assert "pre-PeerSwarm WIP root, accepted for cleanup only" in result.stderr
    assert not any((legacy / part).exists() for part in ("build", "output", "slots", "incoming", "run", "cache"))
    assert all((canonical / part).exists() for part in ("build", "output", "slots", "incoming", "run", "cache"))
    assert (local_state / "build").exists()  # role expert keeps raptor's state


def test_refresh_of_a_legacy_mounted_container_is_refused_before_it_is_removed(remote):
    # --refresh-containers preserves the payload, which a new canonical container
    # would not mount: refuse before any container goes.
    legacy = remote["legacy"] / "builds/wip-own"
    populate(legacy)
    env = dict(remote["env"], DOCKER_WIP_MOUNT=str(legacy), DOCKER_STATE=str(remote["tmp"] / "removed"))
    result, _ = recreate_section(remote, env, "refresh")
    assert result.returncode == 2, result.stderr
    assert "only retired by --recreate of the container that mounts it" in result.stderr
    assert not (remote["tmp"] / "removed").exists()  # no container was removed
    assert all((legacy / part).exists() for part in ("build", "output", "slots", "incoming", "run", "cache"))


@pytest.mark.parametrize("action", ["check-recreate", "check-refresh"])
def test_an_explicit_legacy_root_is_refused(remote, action):
    legacy = remote["legacy"] / "builds/wip-own"
    populate(legacy)
    result = remote_root(remote, action, str(legacy))
    assert result.returncode == 2 and "only retired by --recreate of the container that mounts it" in result.stderr


def test_recreate_with_a_raptor_wip_root_clears_the_sparks_own_root(remote):
    rel = "configured/wip"
    canonical = remote["canonical"] / "builds" / rel
    populate(canonical)
    env = dict(remote["env"], DOCKER_STATE=str(remote["tmp"] / "removed"))
    result, _ = recreate_section(remote, env, "recreate", f"{RAPTOR_CACHES}/builds/{rel}")
    assert result.returncode == 0, result.stderr
    assert not (canonical / "build").exists() and (canonical / "source-staging").exists()


@pytest.mark.parametrize("case", ["outside-mount", "outside-explicit", "symlink-escape", "builds-itself",
                                  "no-cache-root", "relative-cache-root"])
def test_recreate_refuses_any_root_outside_the_canonical_builds(remote, case):
    victim = remote["tmp"] / "victim"
    populate(victim)
    env, root, cache_root = remote["env"], "__default__", None
    if case == "outside-mount":
        env = dict(env, DOCKER_WIP_MOUNT=str(victim))
    elif case == "outside-explicit":
        root = str(victim)
    elif case == "symlink-escape":
        (remote["canonical"] / "builds").mkdir(parents=True)
        (remote["canonical"] / "builds/wip-own").symlink_to(victim)
    elif case == "builds-itself":
        root = str(remote["canonical"] / "builds")
        populate(remote["canonical"] / "builds")
    elif case == "no-cache-root":
        cache_root = ""
    else:
        cache_root = REMOTE
    for action in ("check-recreate", "check-refresh", "clear"):
        result = remote_root(remote, action, root, "build", env=env, cache_root=cache_root)
        assert result.returncode == 2, (action, result.stdout, result.stderr)
        assert "refusing WIP root" in result.stderr or "unresolved cache root" in result.stderr
    assert (victim / "build").exists()
    assert case != "builds-itself" or (remote["canonical"] / "builds/build").exists()


def test_recreate_clear_names_only_build_parts(remote):
    canonical = remote["canonical"] / "builds/wip-own"
    populate(canonical)
    result = remote_root(remote, "clear", str(canonical), "source-staging")
    assert result.returncode == 2 and "refusing to clear WIP part source-staging" in result.stderr
    assert (canonical / "source-staging").exists()


# --------------------------------------------------------------------------- wip.sh: source staging, native store

def test_seed_source_staging_defaults_inside_the_seeds_canonical_wip_root(remote):
    fn = "sync_seed_source() {" + wip_text().split("sync_seed_source() {", 1)[1].split("\n}\n", 1)[0] + "\n}\n"
    (remote["bin"] / "rsync").write_text('#!/usr/bin/env bash\nprintf "%s\\n" "${@: -1}" >> "$RSYNC_LOG"\n')
    (remote["bin"] / "rsync").chmod(0o755)
    env = dict(remote["env"], RSYNC_LOG=str(remote["tmp"] / "rsync.log"))
    script = f'''set -euo pipefail
source "{COMMON}"
seed_host=rhea spark_container=cuteafd-spark-expert-wip-own staging_dir=/frozen wip_seed_rdma=0 wip_seed_addr=10.0.0.1
release_bulk_ssh_opts=() release_rsh=ssh WIP_INSTANCE=own
unset WIP_ROOT
{fn}
sync_seed_source
'''
    result = bash(script, env)
    assert result.returncode == 0, result.stderr
    staging = remote["canonical"] / "builds/wip-own/source-staging"
    assert staging.is_dir()
    assert Path(env["RSYNC_LOG"]).read_text().splitlines() == [f"rhea:{staging}/"]
    assert not (remote["remote_home"] / ".cuteafd-wip-source-staging-own").exists()


def test_remote_native_store_lands_in_the_hosts_canonical_root(remote):
    text = wip_text()
    helpers = between(text, "native_store_sync() {", "\n# A cluster tier for Spark native entries")
    root = remote["canonical"] / "builds/wip-own"
    key = "ab" * 32
    (root / "output/expert").mkdir(parents=True)
    (root / "output/expert/.native-cache-key").write_text(f"expert-121 {key}\n")
    entry = root / "cache/native-store/expert-121" / key
    entry.mkdir(parents=True)
    (entry / "COMPLETE").write_text("")
    script = f'source "{COMMON}"\n{helpers}\nnative_store_sync rhea "{root}" aarch64 expert publish\n'
    result = bash(script, remote["env"])
    assert result.returncode == 0, result.stderr
    assert (remote["canonical"] / "native-store/aarch64/expert-121" / key / "COMPLETE").is_file()
    assert not (remote["remote_home"] / ".cache").exists()
    # The cluster tier imports into and publishes from the same host store.
    nest = between(text, "native_store_nest() {", "\n# native_store_has HOST ROOT OUTPUT")
    assert 'global_root="$cache_root/native-store/$arch/$scope"' in nest
    assert '"${CUTEAFD_WIP_NEST_NATIVE_KEEP:-8}" "$(release_remote_cache_root)" <<<"$script"' in nest


def test_native_store_refuses_a_missing_cache_root(remote):
    script = between(wip_text(), "native_store_sync() {", "\n# A cluster tier for Spark native entries")
    body = script.split("local script='\n", 1)[1].split("\n'\n", 1)[0]
    result = subprocess.run(["bash", "-c", body, "native-store", "/r", "aarch64", "expert", "publish"],
                            env=remote["env"], capture_output=True, text=True)
    assert result.returncode != 0 and "missing cache root" in result.stderr


# --------------------------------------------------------------------------- wip.sh: dev-image fallback staging

def test_seed_dev_image_staging_and_process_records_use_the_seeds_canonical_root(remote):
    text = wip_text()
    stage = text.split("    remote_source=\"$(release_ssh \"$seed_host\" ", 1)[1].split(")\"\n", 1)[0]
    result = bash(f'source "{COMMON}"; seed_host=rhea; release_ssh "$seed_host" {stage}', remote["env"])
    assert result.returncode == 0, result.stderr
    staged = Path(result.stdout.strip())
    assert staged.parent == remote["canonical"] / "builds/wip-dev-image" and staged.is_dir()
    remote_phase = text.split("set -euo pipefail\nsource_dir=\"$1\"\n", 1)[1].split("\nREMOTE\n", 1)[0]
    assert 'process_dir="$(dirname "$source_dir")/processes"' in remote_phase
    assert 'process_dir="${2:?cache root}/builds/wip-dev-image/processes"' in text
    assert not (remote["remote_home"] / ".cache").exists()


# --------------------------------------------------------------------------- run-family.sh: Spark launch

def family_text():
    return (ROOT / "scripts/launch/run-family.sh").read_text()


# WIP_ROOT cases: unset, and one under raptor's builds tree (as wip-cards passes it).
LAUNCH_ROOTS = [(None, "wip-own"), (f"{RAPTOR_CACHES}/builds/configured/wip", "configured/wip")]


def launch_setup(wip_root):
    """The launcher's WIP setup as run-family runs it before any Spark probe."""
    text = family_text()
    start = text.index('  wip_remote_wip_root="$(release_remote_wip_root)" || exit 2\n')
    end = text.index("\n", text.index('  wip_remote_root_default=', start))
    root = f"WIP_ROOT={shlex.quote(wip_root)}" if wip_root else "unset WIP_ROOT"
    return f'set -euo pipefail\nsource "{COMMON}"\nexport CUTEAFD_CACHE_ROOT={RAPTOR_CACHES}\nWIP_INSTANCE=own\n{root}\n' + text[start:end] + "\n"


def heredoc_head(text, call_start, marker, header_end):
    """The ssh call's argument words, and its heredoc up to the line holding header_end."""
    at = text.index(call_start)
    line_end = text.index("\n", at)
    args = text[at:line_end].split("bash -s -- ", 1)[1].split(f" <<'{marker}'", 1)[0]
    end = text.index("\n", text.index(header_end, line_end))
    return args, text[line_end + 1:end]


@pytest.mark.parametrize("wip_root,rel", LAUNCH_ROOTS)
@pytest.mark.parametrize("call_start,marker,header_end,variables", [
    ('  spark_manifest="$(release_ssh -o ConnectTimeout=10 "$host" bash -s --', "REMOTE",
     '[[ "$wip_root_arg" != __default__ ]] || wip_root_arg=', 'SPARK_EXPERT_DOCKER_INFERENCE=img engine_commit=e '
     'sparkinfer_commit=s snapshot_rel=snap host=rhea wip_slot=gate wip_spark_container=c WIP_LAYOUT_SLOT=gate '
     'namespace_root=/mnt/sparknest hf_home=/hf'),
    ('    ssh "$host" bash -s -- "$wip_slot" "$spark_image"', "STAGE",
     '[[ "$wip_root_arg" != __default__ ]] || wip_root_arg=', 'wip_slot=gate spark_image=img pinned_sparkinfer=s '
     'wip_spark_container=c WIP_LAYOUT_SLOT=gate'),
])
def test_launcher_wip_root_is_the_sparks_own_root(remote, call_start, marker, header_end, variables, wip_root, rel):
    # Unset, the Spark's canonical default; given under raptor's builds tree, the same
    # relative root under the Spark's own cache root, never raptor's absolute path.
    args, head = heredoc_head(family_text(), call_start, marker, header_end)
    script = launch_setup(wip_root) + f'{variables}\nargs=({args})\nssh rhea bash -s -- "${{args[@]}}" <<<"$1"\n'
    result = bash(script, remote["env"], head + "\nprintf 'ROOT=%s\\n' \"$wip_root_arg\"\n")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1] == f"ROOT={remote['canonical']}/builds/{rel}"


def test_launcher_refuses_a_wip_root_with_no_spark_counterpart(remote):
    result = bash(launch_setup("/elsewhere/wip") + "echo reached\n", remote["env"])
    assert result.returncode == 2 and "names no WIP root on a Spark or seed" in result.stderr
    assert "reached" not in result.stdout


def stub_python(remote, action):
    """python3 reading its program from stdin runs ACTION; anything else (the docker
    stub) runs the real interpreter."""
    (remote["bin"] / "python3").write_text(f'#!/usr/bin/env bash\n[[ "$1" == - ]] || exec {sys.executable} "$@"\n{action}\n')
    (remote["bin"] / "python3").chmod(0o755)


def probe_env(remote, mount):
    """A stopped Spark container whose /wip mount is MOUNT (None: no container)."""
    return dict(remote["env"], DOCKER_WIP_MOUNT=str(mount) if mount else "")


def probe_cases(remote):
    legacy = remote["legacy"] / "builds/wip-own"
    return [(None, None, remote["canonical"] / "builds/wip-own"),
            (f"{RAPTOR_CACHES}/builds/configured/wip", None, remote["canonical"] / "builds/configured/wip"),
            # A slot sealed before the move: its stopped container still names it.
            (None, legacy, legacy)]


@pytest.mark.parametrize("case", range(3))
def test_launcher_tp_role_probe_reads_the_sparks_slots(remote, case):
    wip_root, mount, root = probe_cases(remote)[case]
    text = family_text()
    command = text.split('advertised_roles="$(release_ssh -o ConnectTimeout=10 "$host" \\\n        "', 1)[1].split("\" <<'PY'", 1)[0]
    stub_python(remote, 'printf "WIP_SLOTS=%s\\n" "$WIP_SLOTS"')
    script = launch_setup(wip_root) + ('wip_spark_container=c wip_slot=gate spark_tp_roles_required=tp6\n'
                                       f'cmd="{command}"\nssh rhea "$cmd" </dev/null\n')
    result = bash(script, probe_env(remote, mount))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"WIP_SLOTS={root}/slots"


@pytest.mark.parametrize("case", range(3))
def test_launcher_package_probe_reads_the_sparks_slot(remote, case):
    wip_root, mount, root = probe_cases(remote)[case]
    text = family_text()
    printf = text[text.index("      printf -v package_command 'root=$(docker"):]
    printf = printf[:printf.index('"$wip_remote_root_default" "$wip_slot"') + len('"$wip_remote_root_default" "$wip_slot"')]
    stub_python(remote, 'printf "%s\\n" "$4"')
    script = launch_setup(wip_root) + ("wip_spark_container=c wip_slot=gate identity='kimi rhea image i'\n"
                                       "package_requirements='{\"fp8/x\": [\"tp4\"]}'\n" + printf +
                                       '\nssh rhea "$package_command" </dev/null\n')
    result = bash(script, probe_env(remote, mount))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{root}/slots/gate/spark-expert/workspace/.cuteafd-wip"


@pytest.mark.parametrize("case", range(3))
def test_launcher_media_probe_reads_the_sparks_slot(remote, case):
    wip_root, mount, root = probe_cases(remote)[case]
    text = family_text()
    printf = text[text.index("    printf -v media_command 'root=$(docker"):]
    printf = printf[:printf.index('"$slot_path" "$media_args"') + len('"$slot_path" "$media_args"')]
    stub_python(remote, 'printf "%s\\n" "$2"')
    script = launch_setup(wip_root) + ('wip_spark_container=c wip_slot=gate\n'
                                       'slot_path="slots/$wip_slot/spark-expert/workspace/.cuteafd-wip/libcuteafd_native.so"\n'
                                       "printf -v media_args '%q ' WIP vision\n" + printf + '\nssh rhea "$media_command" </dev/null\n')
    result = bash(script, probe_env(remote, mount))
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"{root}/slots/gate/spark-expert/workspace/.cuteafd-wip/libcuteafd_native.so"


# --------------------------------------------------------------------------- golden-run, wip-cards

def test_golden_run_remote_programs_name_the_sparks_canonical_builds():
    spec = importlib.util.spec_from_file_location("golden_run_paths", ROOT / "scripts/bench/golden-run.py")
    golden = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(golden)
    for name in ("SEED_LAYERS", "REMOTE_CHECK", "SM121_CHECK"):
        program = getattr(golden, name)
        assert ".cache/cuteafd" not in program and "REMOTE_BUILDS" not in program, name
        assert f"home/{REMOTE + '/builds'!r}" in program, name
        compile(program, name, "exec")


# --------------------------------------------------------------------------- build.sh, build-dev-images.sh, land-pr

def test_release_staging_default_is_the_seeds_canonical_root(remote):
    text = (ROOT / "build.sh").read_text()
    block = between(text, 'if [[ -z "$remote_dir" ]]; then', "\nfi\n") + "\nfi\n"
    result = bash(f'set -euo pipefail\nsource "{COMMON}"\nseed_host=rhea release_version=v9.9.9 remote_dir=\n{block}'
                  'printf "%s" "$remote_dir"', remote["env"])
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{remote['canonical']}/builds/release-source-v9.9.9"
    result = bash(f'set -euo pipefail\nsource "{COMMON}"\nseed_host=unreachable release_version=v9 remote_dir=\n{block}'
                  'echo reached', remote["env"])
    assert result.returncode == 2 and "reached" not in result.stdout


def test_dev_image_seed_staging_default_is_the_seeds_canonical_root(remote):
    text = (ROOT / "scripts/build/build-dev-images.sh").read_text()
    line = next(l for l in text.splitlines() if l.lstrip().startswith('remote_dir="${CUTEAFD_DEV_IMAGE_REMOTE_DIR:-'))
    result = bash(f'set -euo pipefail\nsource "{COMMON}"\nseed_host=rhea hash=abc\n{line}\nprintf "%s" "$remote_dir"', remote["env"])
    assert result.returncode == 0, result.stderr
    assert result.stdout == f"{remote['canonical']}/builds/devimg-abc"
    for heredoc in ("REMOTE", "CANCEL"):
        call = text.split(f"<<'{heredoc}'\n", 1)[0].rsplit("\n", 1)[-1]
        assert call.rstrip().endswith('"$(release_remote_cache_root)"'), call
    assert text.count('/builds/devimg-processes"') == 2 and ".cache/cuteafd" not in text


def land_pr(remote, monkeypatch):
    from importlib.machinery import SourceFileLoader
    spec = importlib.util.spec_from_loader("land_pr_paths", SourceFileLoader("land_pr_paths", str(ROOT / "scripts/dev/land-pr")))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "land_pr_paths", module)  # dataclasses resolve their module
    spec.loader.exec_module(module)
    for key, value in remote["env"].items():
        monkeypatch.setenv(key, value)
    return module


def test_land_pr_resolves_each_hosts_store_from_its_own_home_and_fails_closed(remote, monkeypatch):
    module = land_pr(remote, monkeypatch)
    # Before the Phase E cutover a host without peerswarm.toml keeps its legacy store.
    assert module.remote_builds_for("maxq") == remote["legacy"] / "builds"
    (remote["remote_home"] / cuteafd_paths.REMOTE_CHECKOUT).mkdir(parents=True)
    (remote["remote_home"] / cuteafd_paths.REMOTE_CHECKOUT / "peerswarm.toml").write_text("")
    assert module.remote_builds_for("maxq") == remote["canonical"] / "builds"
    with pytest.raises(module.Refused, match="unreachable: cannot resolve its builds store"):
        module.remote_builds_for("unreachable")
    assert module.remote_builds_for("unreachable", "/explicit") == Path("/explicit")


# --------------------------------------------------------------------------- no stray remote defaults

REMOTE_PRODUCERS = ["wip.sh", "scripts/launch/run-family.sh", "scripts/build/build-dev-images.sh",
                    "scripts/bench/golden-run.py", "scripts/bench/wip-cards.py", "build.sh"]


@pytest.mark.parametrize("path", REMOTE_PRODUCERS)
def test_no_remote_default_resolves_to_the_legacy_builds_tree(path):
    """`.cache/cuteafd/builds` survives only in comments and the explicit
    cleanup-only legacy reads (removed in Phase F)."""
    allowed = {
        "wip.sh": ['"$(realpath -m -- "$HOME/.cache/cuteafd/builds")"/?*)'],
        # raptor-local reads, not remote defaults (Phase F).
        "scripts/bench/golden-run.py": ["for base in (cuteafd_paths.builds_root(REPO), Path.home() / '.cache/cuteafd/builds'):"],
        "scripts/bench/wip-cards.py": ["state = (args.state or Path.home() / '.cache/cuteafd/builds' / args.task)"],
    }.get(path, [])
    for number, line in enumerate((ROOT / path).read_text().splitlines(), 1):
        code = line.split("#", 1)[0] if not path.endswith(".py") else line
        if ".cache/cuteafd/builds" not in code or line.lstrip().startswith("#"):
            continue
        if path.endswith(".py") and re.match(r"\s*(\"\"\"|#|.*The third value)", line):
            continue
        assert any(a in line for a in allowed), f"{path}:{number}: {line.strip()}"
