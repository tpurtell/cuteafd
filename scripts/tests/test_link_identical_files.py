import errno
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/lib/link_identical_files.py'
spec = importlib.util.spec_from_file_location('link_identical_files', SCRIPT)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def write(path, data, mode=0o644):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    path.chmod(mode)
    return path


def snapshot(root):
    return {p.relative_to(root): (p.read_bytes(), p.stat().st_mode) for p in root.rglob('*') if p.is_file()}


def test_identical_files_share_one_inode_and_every_path_keeps_bytes_and_mode(tmp_path):
    ranks = [write(tmp_path / f'tp4-rank{rank}/m80/lib.so', b'shared', 0o755) for rank in range(4)]
    wider = write(tmp_path / 'tp3-rank0/m80/lib.so', b'wider!', 0o755)  # same size, other bytes
    private = write(tmp_path / 'tp3-rank1/m80/lib.so', b'shared', 0o644)  # same bytes, other mode
    canonical_inode = ranks[0].stat().st_ino
    before = snapshot(tmp_path)
    assert tool.link_tree(tmp_path) == {'files': 6, 'bytes': 36, 'stored_files': 3, 'stored_bytes': 18}
    assert snapshot(tmp_path) == before
    # Deterministic sorted order keeps the earliest path's inode as canonical survivor.
    assert {path.stat().st_ino for path in ranks} == {canonical_inode}
    assert len({path.stat().st_ino for path in (ranks[0], wider, private)}) == 3
    # A linked tree stays as it is: a resumed build links again at no cost.
    inodes = {p: p.stat().st_ino for p in tmp_path.rglob('*')}
    assert tool.link_tree(tmp_path) == {'files': 6, 'bytes': 36, 'stored_files': 3, 'stored_bytes': 18}
    assert {p: p.stat().st_ino for p in tmp_path.rglob('*')} == inodes
    # Post-link verification succeeds read-only.
    assert tool.check_tree(tmp_path) == {'files': 6, 'bytes': 36, 'stored_files': 3, 'stored_bytes': 18}


def test_symlinks_are_refused_before_they_can_hide_a_file(tmp_path):
    write(tmp_path / 'lib.so', b'x')
    (tmp_path / 'other.so').symlink_to('lib.so')
    with pytest.raises(ValueError, match='not a regular file'):
        tool.link_tree(tmp_path)
    assert (tmp_path / 'other.so').is_symlink()


def test_directory_and_root_symlinks_are_refused_without_traversal(tmp_path):
    outside = tmp_path / 'outside'
    write(outside / 'a.so', b'dup')
    write(outside / 'b.so', b'dup')
    outside_inodes = (outside / 'a.so').stat().st_ino, (outside / 'b.so').stat().st_ino

    tree = tmp_path / 'tree'
    tree.mkdir()
    (tree / 'escape').symlink_to(outside)
    with pytest.raises(ValueError, match='not a regular file'):
        tool.link_tree(tree)
    # Outside files were never touched or linked.
    assert ((outside / 'a.so').stat().st_ino, (outside / 'b.so').stat().st_ino) == outside_inodes

    dangling = tmp_path / 'dangling'
    dangling.mkdir()
    (dangling / 'broken.so').symlink_to('missing.so')
    with pytest.raises(ValueError, match='not a regular file'):
        tool.link_tree(dangling)

    link_root = tmp_path / 'root-link'
    link_root.symlink_to(outside)
    with pytest.raises(ValueError, match='refusing symlink root'):
        tool.link_tree(link_root)
    assert ((outside / 'a.so').stat().st_ino, (outside / 'b.so').stat().st_ino) == outside_inodes


def test_atomic_replace_failure_leaves_target_intact_and_cleans_temp_link(tmp_path, monkeypatch):
    first = write(tmp_path / 'a/lib.so', b'payload-bytes', 0o755)
    second = write(tmp_path / 'b/lib.so', b'payload-bytes', 0o755)
    second_ino = second.stat().st_ino
    seen_calls = []
    real_link = os.link

    def recording_link(src, dst, *, follow_symlinks=True):
        seen_calls.append((src, dst, follow_symlinks))
        return real_link(src, dst, follow_symlinks=follow_symlinks)

    def failing_replace(src, dst):
        assert Path(src).exists()
        raise OSError(errno.EIO, 'simulated crash during replace')

    monkeypatch.setattr(tool.os, 'link', recording_link)
    monkeypatch.setattr(tool.os, 'replace', failing_replace)

    with pytest.raises(OSError, match='simulated crash'):
        tool.link_tree(tmp_path)

    assert len(seen_calls) == 1
    assert seen_calls[0][2] is False  # os.link uses follow_symlinks=False
    # Target never disappeared, retains its original bytes/inode, and no stray .link-* temp file remains.
    assert second.read_bytes() == b'payload-bytes'
    assert second.stat().st_ino == second_ino
    assert first.read_bytes() == b'payload-bytes'
    assert sorted(p.name for p in second.parent.iterdir()) == ['lib.so']


def test_readonly_files_and_already_linked_readonly_dir_work_cleanly(tmp_path):
    a = write(tmp_path / 'rank0/lib.so', b'readonly-payload', 0o555)
    b = write(tmp_path / 'rank1/lib.so', b'readonly-payload', 0o555)
    c = write(tmp_path / 'rank0/manifest.json', b'{"ok":1}', 0o444)
    d = write(tmp_path / 'rank1/manifest.json', b'{"ok":1}', 0o444)
    result = tool.link_tree(tmp_path)
    assert result == {'files': 4, 'bytes': 48, 'stored_files': 2, 'stored_bytes': 24}
    assert a.stat().st_ino == b.stat().st_ino
    assert c.stat().st_ino == d.stat().st_ino
    assert (a.stat().st_mode & 0o777) == 0o555
    assert (c.stat().st_mode & 0o777) == 0o444

    # An already-linked read-only directory requires zero writes for both link_tree and check_tree.
    rank1_dir = tmp_path / 'rank1'
    rank1_dir.chmod(0o555)
    try:
        assert tool.link_tree(tmp_path) == result
        assert tool.check_tree(tmp_path) == result
    finally:
        rank1_dir.chmod(0o755)

    # An unlinked duplicate inside a read-only directory fails cleanly without losing files.
    ro_tree = tmp_path / 'ro-unlinked'
    write(ro_tree / 'a/lib.so', b'dup-ro', 0o444)
    ro_target = write(ro_tree / 'b/lib.so', b'dup-ro', 0o444)
    ro_target.parent.chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            tool.link_tree(ro_tree)
        assert ro_target.read_bytes() == b'dup-ro'
        assert sorted(p.name for p in ro_target.parent.iterdir()) == ['lib.so']
    finally:
        ro_target.parent.chmod(0o755)


def test_cross_device_and_emlink_errors_keep_files_intact(tmp_path, monkeypatch):
    real_link = os.link
    for err_code in (errno.EXDEV, errno.EMLINK):
        case = tmp_path / f'case-{err_code}'
        first = write(case / 'a/lib.so', b'same', 0o755)
        second = write(case / 'b/lib.so', b'same', 0o755)
        third = write(case / 'c/lib.so', b'same', 0o755)

        def fail_from_first(src, dst, *, follow_symlinks=True, _first=first, _code=err_code):
            if Path(src) == _first:
                raise OSError(_code, 'simulated link limit or cross-device')
            return real_link(src, dst, follow_symlinks=follow_symlinks)

        monkeypatch.setattr(tool.os, 'link', fail_from_first)
        result = tool.link_tree(case)
        # `second` could not link to `first`, so it became a second bucket; `third` linked to `second`.
        assert result == {'files': 3, 'bytes': 12, 'stored_files': 2, 'stored_bytes': 8}
        assert first.stat().st_ino != second.stat().st_ino
        assert second.stat().st_ino == third.stat().st_ino
        assert all(p.read_bytes() == b'same' for p in (first, second, third))

    monkeypatch.setattr(tool.os, 'link', real_link)

    # Equal st_ino on distinct st_dev values must never collide or link across devices.
    dev_tree = tmp_path / 'distinct-dev'
    p1 = write(dev_tree / 'a.so', b'same-bytes', 0o755)
    p2 = write(dev_tree / 'b.so', b'same-bytes', 0o755)
    real_iter = tool._iter_regular_files

    def fake_iter(root):
        items = real_iter(root)
        patched = []
        for idx, (path, info) in enumerate(items):
            values = list(info)
            values[2] = 100 + idx  # distinct st_dev
            values[1] = 42         # identical st_ino on different devices
            patched.append((path, os.stat_result(values)))
        return patched

    monkeypatch.setattr(tool, '_iter_regular_files', fake_iter)
    assert tool.link_tree(dev_tree) == {'files': 2, 'bytes': 20, 'stored_files': 2, 'stored_bytes': 20}
    assert tool.check_tree(dev_tree) == {'files': 2, 'bytes': 20, 'stored_files': 2, 'stored_bytes': 20}
    assert p1.stat().st_ino != p2.stat().st_ino

    # Passing a regular file as ROOT fails closed.
    monkeypatch.setattr(tool, '_iter_regular_files', real_iter)
    with pytest.raises(ValueError, match='not a directory'):
        tool.link_tree(p1)


def test_check_cli_and_staging_survival_with_cp_a_and_tar(tmp_path):
    src = tmp_path / 'src'
    for rank in range(4):
        write(src / f'tp4-rank{rank}/m80/libcuteafd_exl3.so', b'kernel-bytes-v1', 0o755)
    # Before linking, --check fails closed with exit status 1 and does not modify inodes.
    before_inodes = {p: p.stat().st_ino for p in src.rglob('*.so')}
    fail = subprocess.run([sys.executable, str(SCRIPT), '--check', str(src)], capture_output=True, text=True)
    assert fail.returncode == 1
    assert 'unlinked duplicate' in fail.stderr
    assert {p: p.stat().st_ino for p in src.rglob('*.so')} == before_inodes

    # Link, then verify missing roots are skipped and --check passes.
    missing = tmp_path / 'does-not-exist'
    ok_link = subprocess.run([sys.executable, str(SCRIPT), str(src), str(missing)], capture_output=True, text=True)
    assert ok_link.returncode == 0
    ok_check = subprocess.run([sys.executable, str(SCRIPT), '--check', str(src), str(missing)], capture_output=True, text=True)
    assert ok_check.returncode == 0
    assert 'checked ' in ok_check.stdout

    # Links survive `cp -a` (finalize-wip-slot.sh) and `tar` pipe (wip.sh Spark distribution).
    cp_dst = tmp_path / 'slot-cp'
    subprocess.run(['cp', '-a', str(src), str(cp_dst)], check=True)
    assert tool.check_tree(cp_dst) == {'files': 4, 'bytes': 60, 'stored_files': 1, 'stored_bytes': 15}

    tar_dst = tmp_path / 'slot-tar'
    tar_dst.mkdir()
    tar_out = subprocess.run(['tar', '-C', str(src), '-cf', '-', '.'], check=True, capture_output=True)
    subprocess.run(['tar', '-C', str(tar_dst), '-xf', '-'], input=tar_out.stdout, check=True)
    assert tool.check_tree(tar_dst) == {'files': 4, 'bytes': 60, 'stored_files': 1, 'stored_bytes': 15}

    # A naive copytree breaks hard links and --check immediately catches the regression.
    broken = tmp_path / 'broken-copy'
    shutil.copytree(src, broken)
    with pytest.raises(ValueError, match='unlinked duplicate'):
        tool.check_tree(broken)


def test_release_image_and_wip_slot_are_linked_and_verified():
    build = (ROOT / 'build.sh').read_text()
    image = build[build.index('if [[ "$phase" == image ]]; then'):]
    link_call = 'python3 scripts/lib/link_identical_files.py .cuteafd-release-image/exl3 .cuteafd-release-image/fp8'
    assert 0 < image.index(link_call) < image.index('docker build')
    sync_call = 'release_sync --delete -H \\\n  "$seed_host:$remote_dir/dist/spark-expert/"'
    check_call = 'python3 "$repo_root/scripts/lib/link_identical_files.py" --check \\\n  "$repo_root/dist/spark-expert/exl3" "$repo_root/dist/spark-expert/fp8"'
    assert build.index('docker cp "$container:/opt/cuteafd/lib/fp8"') < build.index(sync_call) < build.index(check_call)

    wip = (ROOT / 'wip.sh').read_text()
    expert = wip[wip.index('build_expert() ('):]
    wip_link = 'link_identical_files.py /wip/output/expert/exl3 /wip/output/expert/fp8'
    wip_check = 'link_identical_files.py --check \\\n      "/wip/slots/$slot/spark-expert/workspace/.cuteafd-wip/exl3"'
    assert expert.index('"$build_command native"') < expert.index(wip_link) < expert.index('finalize-wip-slot.sh') < expert.index(wip_check)

    # Links survive one COPY, not two: each package root is one COPY of the image.
    docker = (ROOT / 'docker/Dockerfile.release').read_text()
    for root in ('exl3', 'fp8'):
        assert f'COPY .cuteafd-release-image/{root} /opt/cuteafd/lib/{root}\n' in docker


def test_zero_overlap_with_placement_sources_and_native_key():
    changed = {
        'build.sh',
        'wip.sh',
        'scripts/lib/link_identical_files.py',
        'scripts/tests/test_link_identical_files.py',
    }
    placement = json.loads((ROOT / 'scripts/build/placement-sources.json').read_text())
    tracked_placement = set()
    for section in placement.values():
        if isinstance(section, dict):
            for items in section.values():
                if isinstance(items, list):
                    tracked_placement.update(items)
        elif isinstance(section, list):
            tracked_placement.update(section)
    assert changed.isdisjoint(tracked_placement)

    native_spec = importlib.util.spec_from_file_location('native_key_files', ROOT / 'scripts/build/native-key-files.py')
    native_mod = importlib.util.module_from_spec(native_spec)
    native_spec.loader.exec_module(native_mod)
    keyed = set(native_mod.keyed_files(ROOT))
    assert changed.isdisjoint(keyed)
