import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('link_identical_files', ROOT / 'scripts/lib/link_identical_files.py')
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
    before = snapshot(tmp_path)
    assert tool.link_tree(tmp_path) == {'files': 6, 'bytes': 36, 'stored_files': 3, 'stored_bytes': 18}
    assert snapshot(tmp_path) == before
    assert len({path.stat().st_ino for path in ranks}) == 1
    assert len({path.stat().st_ino for path in (ranks[0], wider, private)}) == 3
    # A linked tree stays as it is: a resumed build links again at no cost.
    inodes = {p: p.stat().st_ino for p in tmp_path.rglob('*')}
    tool.link_tree(tmp_path)
    assert {p: p.stat().st_ino for p in tmp_path.rglob('*')} == inodes


def test_symlinks_are_refused_before_they_can_hide_a_file(tmp_path):
    write(tmp_path / 'lib.so', b'x')
    (tmp_path / 'other.so').symlink_to('lib.so')
    with pytest.raises(ValueError, match='not a regular file'):
        tool.link_tree(tmp_path)


def test_release_image_and_wip_slot_are_linked_after_the_build_and_before_the_copy():
    build = (ROOT / 'build.sh').read_text()
    image = build[build.index('if [[ "$phase" == image ]]; then'):]
    call = 'python3 scripts/lib/link_identical_files.py .cuteafd-release-image/exl3 .cuteafd-release-image/fp8'
    assert 0 < image.index(call) < image.index('docker build')
    wip = (ROOT / 'wip.sh').read_text()
    expert = wip[wip.index('build_expert() ('):]
    call = 'link_identical_files.py /wip/output/expert/exl3 /wip/output/expert/fp8'
    assert expert.index('"$build_command native"') < expert.index(call) < expert.index('finalize-wip-slot.sh')
    # Links survive one COPY, not two: each package root is one COPY of the image.
    docker = (ROOT / 'docker/Dockerfile.release').read_text()
    for root in ('exl3', 'fp8'):
        assert f'COPY .cuteafd-release-image/{root} /opt/cuteafd/lib/{root}\n' in docker
