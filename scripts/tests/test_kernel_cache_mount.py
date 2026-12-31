"""Serving launch contract, without Docker, SSH or hardware."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1]
TARGET = "/var/cache/cuteafd/kernels"


def launch(home, *, worker=False, **env):
    command = r'''
set -euo pipefail
source "$1"
if [[ "$2" == worker ]]; then
    # Like V4.1, evaluate the exported functions in a new Bash on the worker.
    export -f release_die release_serving_docker_args release_require_owned_state release_require_writable_state
    exec bash -euc 'release_serving_docker_args; printf "%s\0" "${RELEASE_SERVING_ARGS[@]}"'
fi
release_serving_docker_args
printf "%s\0" "${RELEASE_SERVING_ARGS[@]}"
'''
    return subprocess.run(
        ["bash", "-c", command, "launch", SCRIPTS / "lib/release-common.sh", "worker" if worker else "local"],
        env={**minimal_env(), "HOME": str(home), "XDG_CACHE_HOME": "", "CUTEAFD_KERNEL_CACHE_DIR": "", **env},
        capture_output=True, text=True,
    )


@pytest.mark.parametrize("worker", [False, True])
@pytest.mark.parametrize("source", ["home", "xdg", "explicit"])
def test_cache_survives_container_recreation(tmp_path, worker, source):
    env = {}
    cache = tmp_path / ".cache/cuteafd/kernels"
    if source != "home":
        env["XDG_CACHE_HOME"] = str(tmp_path / "xdg")
        cache = tmp_path / "xdg/cuteafd/kernels"
    if source == "explicit":
        cache = tmp_path / "private cache"
        env["CUTEAFD_KERNEL_CACHE_DIR"] = f"{cache}/"
    marker = cache / "receipt"
    for attempt in range(2):
        result = launch(tmp_path, worker=worker, **env)
        assert result.returncode == 0, result.stderr
        args = result.stdout.split("\0")
        assert args[args.index("--user") + 1] == f"{os.getuid()}:{os.getgid()}"
        assert f"type=bind,src={cache},dst={TARGET}" in args
        assert f"CUTEAFD_KERNEL_CACHE_DIR={TARGET}" in args
        assert cache.stat().st_uid == os.getuid() and cache.stat().st_mode & 0o077 == 0
        if not attempt:
            marker.write_text("warm")
            marker.chmod(0o444)
        assert marker.read_text() == "warm"


def test_fail_before_mounting_unusable_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    override = {"CUTEAFD_KERNEL_CACHE_DIR": str(cache)}
    shim = tmp_path / "stat"
    shim.write_text(f"#!/bin/sh\necho {0 if os.getuid() else 1234}\n")
    shim.chmod(0o755)
    result = launch(tmp_path, worker=True, PATH=f"{tmp_path}:{os.environ['PATH']}", **override)
    assert result.returncode == 2 and "chown" in result.stderr and not result.stdout
    if os.getuid():
        cache.chmod(0o500)
        try:
            result = launch(tmp_path, **override)
            assert result.returncode == 2 and "chmod" in result.stderr and not result.stdout
        finally:
            cache.chmod(0o700)
    link = tmp_path / "link"
    link.symlink_to(cache)
    for path in (f"{link}/", "relative", f"{cache},readonly", "/"):
        assert launch(tmp_path, CUTEAFD_KERNEL_CACHE_DIR=path).returncode == 2


def test_both_worker_launchers_ship_guards_and_quote_override():
    script = (SCRIPTS / "launch/run-family.sh").read_text()
    workers = [line for line in script.splitlines() if "declare -f release_die release_hub_mounts release_serving_docker_args" in line]
    assert len(workers) == 2
    for line in workers:
        assert "release_require_owned_state release_require_writable_state" in line.split(");", 1)[0]
        assert 'CUTEAFD_KERNEL_CACHE_DIR=$(printf %q "${CUTEAFD_KERNEL_CACHE_DIR:-}")' in line
