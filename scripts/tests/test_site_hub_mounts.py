"""Exercise the hub mounts in a remote shell; no Docker or cluster required."""
import json
from pathlib import Path
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMON = ROOT / "scripts/lib/release-common.sh"


def snapshot(hub, model):
    repo = hub / f"models--{model.replace('/', '--')}"
    (repo / "blobs").mkdir(parents=True)
    snap = repo / "snapshots/rev"
    snap.mkdir(parents=True)
    (repo / "blobs/config").write_text(json.dumps({"model_type": "glm5_next"}))
    (snap / "config.json").symlink_to("../../blobs/config")
    return snap


def run_mounts(hf, namespace, relative, *, site=1):
    return subprocess.run(["bash", "-euo", "pipefail", "-c", '''
source "$1"
release_hub_mounts "$2" "$3" "$4" "$5"
printf '%s\\n' "$RELEASE_HUB_SNAPSHOT" "${RELEASE_HUB_MOUNTS[@]}"
''', "test", str(COMMON), str(namespace), str(site), str(hf), relative],
        text=True, capture_output=True, timeout=120)


@pytest.mark.parametrize("symlink_hub", [False, True])
def test_site_hub_mounts_cover_blob_links_companions_and_hf_home(tmp_path, symlink_hub):
    hub = tmp_path / "real-hub"
    main = snapshot(hub, "org/main")
    draft = snapshot(hub, "org/draft")
    template = snapshot(hub, "org/template")
    hf = tmp_path / "hf"
    hf.mkdir()
    if symlink_hub:
        (hf / "hub").symlink_to(hub)
    else:
        hub.rename(hf / "hub")
        hub = hf / "hub"
        main, draft, template = [hub / p.relative_to(tmp_path / "real-hub") for p in (main, draft, template)]
    result = run_mounts(hf, tmp_path / "absent", "hub/models--org--main/snapshots/rev")
    assert result.returncode == 0, result.stderr
    values = result.stdout.splitlines()
    assert values[0] == str(main)
    mounts = [v.split(":") for v in values[2::2]]
    # Emulate bind lookup, then resolve links on the source. Every file must be
    # accessible through both the resolved snapshot and HF_HOME cache paths.
    for path in [main / "config.json", draft / "config.json", template / "config.json",
                 hf / "hub/models--org--template/snapshots/rev/config.json"]:
        mapped = [Path(src) / path.relative_to(dst) for src, dst, mode in mounts
                  if path.is_relative_to(dst)]
        assert mapped and any(p.read_text() for p in mapped)


def test_remote_resolves_its_own_hub_and_refuses_missing_snapshot_before_docker(tmp_path):
    hf = tmp_path / "remote-hf"
    hf.mkdir()
    (hf / "hub").symlink_to(tmp_path / "remote-storage")
    main = snapshot(tmp_path / "remote-storage", "org/main")
    relative = "hub/models--org--main/snapshots/rev"
    result = run_mounts(hf, tmp_path / "absent", relative)
    assert result.returncode == 0 and result.stdout.splitlines()[0] == str(main)
    main.rename(main.with_name("moved"))
    result = run_mounts(hf, tmp_path / "absent", relative)
    assert result.returncode == 2
    assert "missing snapshot" in result.stderr
    assert not main.exists()


def test_remote_refuses_dangling_snapshot_files(tmp_path):
    hf = tmp_path / "hf"
    main = snapshot(hf / "hub", "org/main")
    (main / "config.json").resolve().unlink()
    result = run_mounts(hf, tmp_path / "absent", "hub/models--org--main/snapshots/rev")
    assert result.returncode == 2
    assert "dangling links" in result.stderr


@pytest.mark.parametrize("tool", ["readlink", "find"])
def test_a_mount_that_stops_answering_fails_within_the_bound(tmp_path, tool):
    """#692: resolving the snapshot and checking its links run under the SparkNest check's
    deadline, so a FUSE mount that stops answering (here readlink or the link walk never
    returns) names the mount instead of hanging the launch."""
    import os
    import shutil
    import time
    hf = tmp_path / "hf"
    snapshot(hf / "hub", "org/main")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / tool).write_text("#!/usr/bin/env bash\n"
                              '[[ "$*" != *"/snapshots/rev"* ]] || exec sleep 600\n'
                              f'exec {shutil.which(tool)} "$@"\n')
    (tools / tool).chmod(0o755)
    started = time.monotonic()
    result = subprocess.run(["bash", "-euo", "pipefail", "-c", 'source "$1"; release_hub_mounts "$2" 1 "$3" "$4"',
                             "test", str(COMMON), str(tmp_path / "absent"), str(hf),
                             "hub/models--org--main/snapshots/rev"],
                            text=True, capture_output=True, timeout=120,
                            env={"PATH": f"{tools}:{os.environ['PATH']}", "CUTEAFD_NEST_CHECK_SECONDS": "1"})
    assert time.monotonic() - started < 30
    assert result.returncode == 2, result.stderr
    assert "checkpoint unavailable: checking" in result.stderr and "did not answer in time" in result.stderr


def test_namespace_hub_is_checked_inside_the_probe(tmp_path):
    hf = tmp_path / "hf"
    snapshot(hf / "hub", "org/main")
    result = run_mounts(hf, tmp_path / "absent", "hub/models--org--main/snapshots/rev", site=0)
    assert result.returncode == 2 and "missing namespace hub" in result.stderr
    (tmp_path / "absent/hf-home").mkdir(parents=True)
    result = run_mounts(hf, tmp_path / "absent", "hub/models--org--main/snapshots/rev", site=0)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[1:] == ["-v", f"{tmp_path / 'absent'}:{tmp_path / 'absent'}:ro"]


def test_bounded_resolution_names_the_mount(tmp_path):
    """#692: release_resolve_bounded (the generic launcher's hub) resolves under the same deadline."""
    import os
    import shutil
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "readlink").write_text("#!/usr/bin/env bash\n"
                                    '[[ "$*" != *"/stuck"* ]] || exec sleep 600\n'
                                    f'exec {shutil.which("readlink")} "$@"\n')
    (tools / "readlink").chmod(0o755)
    run = lambda path: subprocess.run(["bash", "-euo", "pipefail", "-c",
                                       'source "$1"; resolved="$(release_resolve_bounded "$2")" || exit 2; echo "$resolved"',
                                       "test", str(COMMON), path], text=True, capture_output=True, timeout=120,
                                      env={"PATH": f"{tools}:{os.environ['PATH']}", "CUTEAFD_NEST_CHECK_SECONDS": "1"})
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    assert run(str(tmp_path / "link")).stdout.strip() == str((tmp_path / "real").resolve())
    stuck = run(str(tmp_path / "stuck"))
    assert stuck.returncode == 2 and "did not answer in time (SparkNest mount)" in stuck.stderr


def test_a_failed_link_walk_fails_closed(tmp_path):
    """#692: a link walk that fails (I/O or permission error, no output) is not a clean snapshot."""
    import os
    import shutil
    hf = tmp_path / "hf"
    snapshot(hf / "hub", "org/main")
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "find").write_text("#!/usr/bin/env bash\n"
                                '[[ "$*" != *"/snapshots/rev"* ]] || exit 1\n'
                                f'exec {shutil.which("find")} "$@"\n')
    (tools / "find").chmod(0o755)
    result = subprocess.run(["bash", "-euo", "pipefail", "-c", 'source "$1"; release_hub_mounts "$2" 1 "$3" "$4"',
                             "test", str(COMMON), str(tmp_path / "absent"), str(hf),
                             "hub/models--org--main/snapshots/rev"],
                            text=True, capture_output=True, timeout=120, env={"PATH": f"{tools}:{os.environ['PATH']}"})
    assert result.returncode == 2 and "the walk failed" in result.stderr, result.stderr


@pytest.mark.parametrize("helper", [True, False])
def test_revision_discovery_is_bounded(tmp_path, helper):
    """#692: with MODEL_REVISION empty, reading the cache's refs/main (through the Python helper or
    the shell fallback) runs under the SparkNest deadline."""
    import os
    import shutil
    lib = tmp_path / "lib"
    lib.mkdir()
    for name in ("release-common.sh", "cdi-gpus.sh", *(("wip_aot_scopes.py",) if helper else ())):
        shutil.copy(COMMON.parent / name, lib / name)
    hf = tmp_path / "hf"
    snapshot(hf / "hub", "org/main")
    (hf / "hub/models--org--main/refs").mkdir()
    (hf / "hub/models--org--main/refs/main").write_text("rev")
    tools = tmp_path / "tools"
    tools.mkdir()
    for tool in ("python3", "cat"):
        (tools / tool).write_text("#!/usr/bin/env bash\n"
                                  '[[ "$*" != *"--resolve-revision"* && "$*" != *"refs/main"* ]] || exec sleep 600\n'
                                  f'exec {shutil.which(tool)} "$@"\n')
        (tools / tool).chmod(0o755)
    run = lambda seconds: subprocess.run(
        ["bash", "-euo", "pipefail", "-c", 'source "$1"; release_resolve_model_revision org/main "" "$2"',
         "test", str(lib / "release-common.sh"), str(hf)], text=True, capture_output=True, timeout=120,
        env={"PATH": f"{tools}:{os.environ['PATH']}", "CUTEAFD_NEST_CHECK_SECONDS": seconds, "HF_HUB_OFFLINE": "1"})
    stuck = run("1")
    assert stuck.returncode != 0 and "did not answer in time (SparkNest mount)" in stuck.stderr, stuck.stderr
