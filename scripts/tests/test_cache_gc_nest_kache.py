import os
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.lib.cache_gc_nest_kache import plan


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    monkeypatch.setattr(os.path, 'ismount', lambda path: path == tmp_path)
    root = tmp_path / 'build-cache/kache/artifacts/aarch64/v3'

    def add(key, stamp, kind='packs'):
        suffix = '.tar.zst' if kind == 'packs' else '.json'
        path = root / kind / 'crate' / (key * 64 + suffix)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b'data')
        if stamp:
            os.utime(path, (stamp, stamp))
        return path

    return add


def test_size_plan(tmp_path, inventory):
    orphan = inventory('b', 2)
    pack = inventory('a', 1)
    manifest = inventory('a', 1, 'manifests')
    inventory('c', 1)
    inventory('c', None, 'manifests')
    assert not plan(20, tmp_path)['candidates']
    result = plan(12, tmp_path)
    assert result['projected_bytes'] == 12
    assert [item['objects'] for item in result['candidates']] == [
        [str(path.relative_to(path.parents[2])) for path in (manifest, pack)]]
    result = plan(1, tmp_path)
    assert result['protected_excess_bytes'] == 7
    assert result['candidates'][1]['objects'] == [str(orphan.relative_to(orphan.parents[2]))]
    assert pack.exists() and manifest.exists() and orphan.exists()


def test_refuse_link(tmp_path, inventory):
    pack = inventory('a', 1)
    pack.unlink()
    pack.symlink_to(__file__)
    with pytest.raises(ValueError, match='indirect'):
        plan(1, tmp_path)


def test_no_apply():
    script = Path(__file__).resolve().parents[1] / 'dev/cache-gc'
    result = subprocess.run([sys.executable, script, '--plan-nest-kache-gib', '1', '--apply'],
                            capture_output=True, text=True)
    assert result.returncode == 2 and 'no other flags' in result.stderr


def test_reviewed_pair_only(tmp_path, inventory):
    from scripts.lib import cache_gc_host_agent as agent
    from scripts.lib.cache_gc_nest_kache import _apply

    pack = inventory('a', 1)
    manifest = inventory('a', 1, 'manifests')
    keep = inventory('b', 2)
    audit = tmp_path / 'audit'
    review = plan(4, tmp_path)
    review['candidates'][0]['objects'][0] = '../other'
    with pytest.raises(ValueError, match='inventory changed'):
        _apply(review, audit, agent, tmp_path)
    assert pack.exists() and manifest.exists() and not audit.exists()
    _apply(plan(4, tmp_path), audit, agent, tmp_path)
    assert not pack.exists() and not manifest.exists() and keep.exists()
    assert len(audit.read_text().splitlines()) == 2


def test_expired_and_changed_review(tmp_path, inventory):
    from scripts.lib import cache_gc_host_agent as agent
    from scripts.lib.cache_gc_nest_kache import _apply, apply_reviewed

    pack = inventory('a', 1)
    review = plan(1, tmp_path)
    audit = tmp_path / 'audit'
    with pytest.raises(ValueError, match='expired'):
        apply_reviewed(dict(review, created=1), audit, agent)
    pack.write_bytes(b'republished')
    with pytest.raises(ValueError, match='inventory changed'):
        _apply(review, audit, agent, tmp_path)
    assert pack.exists() and not audit.exists()
