"""Serving launch contract, without Docker, SSH or hardware."""
import os
import shlex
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
    export -f release_die release_serving_docker_args release_kernel_cache release_require_owned_state release_require_writable_state
    exec bash -euc 'release_serving_docker_args; printf "%s\0" "${RELEASE_SERVING_ARGS[@]}"'
fi
release_serving_docker_args
printf "%s\0" "${RELEASE_SERVING_ARGS[@]}"
'''
    settings = {**minimal_env(), "HOME": str(home), "XDG_CACHE_HOME": "", "CUTEAFD_KERNEL_CACHE_DIR": "", **env}
    if home is None:
        settings.pop("HOME")
    return subprocess.run(
        ["bash", "-c", command, "launch", SCRIPTS / "lib/release-common.sh", "worker" if worker else "local"],
        env=settings,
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
    cache = tmp_path / "cache with spaces"
    cache.mkdir()
    override = {"CUTEAFD_KERNEL_CACHE_DIR": str(cache)}
    shim = tmp_path / "stat"
    shim.write_text(f"#!/bin/sh\necho {0 if os.getuid() else 1234}\n")
    shim.chmod(0o755)
    result = launch(tmp_path, worker=True, PATH=f"{tmp_path}:{os.environ['PATH']}", **override)
    assert result.returncode == 2 and "chown" in result.stderr and not result.stdout
    assert shlex.split(result.stderr.split("fix with: ")[1])[-1] == str(cache)
    if os.getuid():
        cache.chmod(0o500)
        try:
            result = launch(tmp_path, **override)
            assert result.returncode == 2 and "chmod" in result.stderr and not result.stdout
        finally:
            cache.chmod(0o700)
    link = tmp_path / "link"
    link.symlink_to(cache)
    for path in (f"{link}/", "relative", f"{cache},readonly", "/", "/.", "/tmp/..", f"{cache}\r"):
        assert launch(tmp_path, CUTEAFD_KERNEL_CACHE_DIR=path).returncode == 2


@pytest.mark.parametrize("home", [None, "", "relative"])
def test_missing_cache_base(tmp_path, home):
    result = launch(home, XDG_CACHE_HOME="relative")
    assert result.returncode == 2 and "HOME, XDG_CACHE_HOME or CUTEAFD_KERNEL_CACHE_DIR" in result.stderr
    assert launch(home, XDG_CACHE_HOME=str(tmp_path)).returncode == 0
    assert launch(tmp_path, XDG_CACHE_HOME="relative").returncode == 0
    assert (tmp_path / ".cache/cuteafd/kernels").is_dir()


@pytest.mark.parametrize("removed", [True, False])
def test_disappearing_pin_or_foreign_descendant(tmp_path, removed):
    cache = tmp_path / "cache"
    cache.mkdir()
    pin = cache / "pin"
    pin.touch()
    # Interpose only the Python state check, simulating either a concurrent
    # unlink between exists() and lstat(), or a root-owned read-only pin.
    shim = tmp_path / "python3"
    shim.write_text(f"""#!{sys.executable}
import os, sys
original_access, original_lstat = os.access, os.lstat
def access(path, mode):
    if str(path) == {str(pin)!r}:
        if {removed}:
            os.unlink(path)
        return False
    return original_access(path, mode)
def lstat(path):
    st = original_lstat(path)
    if str(path) == {str(pin)!r}:
        return os.stat_result((*st[:4], 0 if os.getuid() else 1234, *st[5:]))
    return st
os.access, os.lstat = access, lstat
exec(sys.stdin.read())
""")
    shim.chmod(0o755)
    result = launch(tmp_path, CUTEAFD_KERNEL_CACHE_DIR=str(cache), PATH=f"{tmp_path}:{os.environ['PATH']}")
    if removed:
        assert result.returncode == 0 and not pin.exists(), result.stderr
    else:
        assert result.returncode == 2 and "chown" in result.stderr and str(pin) in result.stderr
