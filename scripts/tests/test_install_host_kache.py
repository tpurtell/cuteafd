"""The pinned host kache installer: pins, sha256 checks and idempotence, offline."""
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/build/install-host-kache.sh"


def pins(text):
    return dict(re.findall(r"(x86_64|aarch64)\) printf '%s %s\\n' ([0-9a-f]{64})", text))


def test_pins_match_the_dev_image_release():
    """The host binary comes from the same kache release the dev images install."""
    host = SCRIPT.read_text()
    image = (ROOT / "scripts/build/install-dev-cache-tools.sh").read_text()
    assert pins(host) == dict(re.findall(r"(x86_64|aarch64)\)\n\s+triple=\S+\n\s+kache_sha=([0-9a-f]{64})", image))
    assert len(pins(host)) == 2
    assert "KACHE_VERSION=1.0.0" in host and '"$KACHE_VERSION" == 1.0.0' in image


def fake_release(tmp_path):
    binary = b'#!/bin/sh\n[ "$1" = --version ] && echo "kache 1.0.0"\n'
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        info = tarfile.TarInfo("kache")
        info.size, info.mode = len(binary), 0o755
        archive.addfile(info, io.BytesIO(binary))
    tarball = tmp_path / "kache.tar.gz"
    tarball.write_bytes(buffer.getvalue())
    return tarball, hashlib.sha256(tarball.read_bytes()).hexdigest(), hashlib.sha256(binary).hexdigest()


def run(script, tmp_path, *args):
    env = {**minimal_env(), "CUTEAFD_CACHE_ROOT": str(tmp_path / "caches")}
    return subprocess.run(["bash", str(script), *args], env=env, text=True, capture_output=True)


def test_install_verifies_both_hashes_and_is_idempotent(tmp_path):
    tarball, tar_sha, bin_sha = fake_release(tmp_path)
    arch = os.uname().machine
    # A copy pinned to the fake release; the real script's pins are checked above.
    script = tmp_path / "scripts/build/install-host-kache.sh"
    script.parent.mkdir(parents=True)
    (tmp_path / "scripts/lib").mkdir()
    (tmp_path / "scripts/lib/peerswarm.sh").write_bytes((ROOT / "scripts/lib/peerswarm.sh").read_bytes())
    text = SCRIPT.read_text()
    real_tar, real_bin = re.search(rf"{arch}\) printf '%s %s\\n' ([0-9a-f]{{64}}) \\\n\s+([0-9a-f]{{64}})", text).groups()
    script.write_text(text.replace(real_tar, tar_sha).replace(real_bin, bin_sha))
    target = tmp_path / "caches/tools" / arch / "kache"
    first = run(script, tmp_path, "--tarball", str(tarball))
    assert first.returncode == 0, first.stderr
    assert f"installed kache 1.0.0 at {target}" in first.stdout
    assert hashlib.sha256(target.read_bytes()).hexdigest() == bin_sha and os.access(target, os.X_OK)
    inode = target.stat().st_ino
    second = run(script, tmp_path, "--tarball", str(tarball))
    assert second.returncode == 0 and "already installed" in second.stdout
    assert target.stat().st_ino == inode
    # Anything else at the target is replaced by the pinned binary.
    target.unlink()
    target.write_text("not kache")
    third = run(script, tmp_path, "--tarball", str(tarball))
    assert third.returncode == 0 and "replacing" in third.stderr
    assert hashlib.sha256(target.read_bytes()).hexdigest() == bin_sha
    assert not list(target.parent.glob(".kache-install.*"))


def test_unpinned_tarball_is_refused_and_installs_nothing(tmp_path):
    tarball, _, _ = fake_release(tmp_path)
    result = run(SCRIPT, tmp_path, "--tarball", str(tarball))
    assert result.returncode == 1
    assert "does not match its pin" in result.stderr
    target_dir = tmp_path / "caches/tools" / os.uname().machine
    assert not (target_dir / "kache").exists() and not list(target_dir.glob(".kache-install.*"))


def test_spark_immutable_is_local_only_and_never_replaces(tmp_path):
    # Pin a copy of the planner to a real executable. The installer must
    # stage it without executing it, even on a different host architecture.
    import shutil

    source = Path(shutil.which("false")).resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    script = tmp_path / "scripts/build" / SCRIPT.name
    script.parent.mkdir(parents=True)
    (tmp_path / "scripts/lib").symlink_to(ROOT / "scripts/lib")
    for name in (SCRIPT.name, "assert-build-filesystem.py", "kache-max-size.py"):
        shutil.copy(SCRIPT.with_name(name), script.parent)
    planner = SCRIPT.with_name("build-cache-plan.py")
    (script.parent / planner.name).write_text(re.sub(
        r'IMMUTABLE_SHA = "[0-9a-f]{64}"', f'IMMUTABLE_SHA = "{digest}"', planner.read_text()
    ))
    tools = tmp_path / "caches/tools/aarch64"
    tools.mkdir(parents=True)
    stock = tools / "kache"
    stock.write_bytes(b"stock")
    target = tools / digest / "kache"

    def stage(*args):
        return run(script, tmp_path, "--spark-immutable", *args)

    assert stage(source, "host").returncode != 0
    assert "does not match its pin" in stage(stock).stderr
    assert not target.exists()
    target.symlink_to(source)
    assert stage(source).returncode != 0 and target.is_symlink()
    target.unlink()
    target.write_bytes(b"conflict")
    assert stage(source).returncode != 0 and target.read_bytes() == b"conflict"
    target.unlink()
    result = stage(source)
    assert result.returncode == 0, result.stderr
    assert target.read_bytes() == source.read_bytes() and target.stat().st_mode & 0o777 == 0o555
    inode = target.stat().st_ino
    assert "already installed" in stage(source).stdout
    assert target.stat().st_ino == inode and stock.read_bytes() == b"stock"
    assert list(target.parent.iterdir()) == [target]
