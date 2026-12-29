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


def test_age_boundary_is_frozen(tmp_path, inventory, monkeypatch):
    from scripts.lib import cache_gc_host_agent as agent
    from scripts.lib import cache_gc_nest_kache as gc

    now = 200000
    monkeypatch.setattr(gc.time, 'time', lambda: now)
    old = inventory('a', now - 86401)
    protected = inventory('b', now - 86400)
    review = plan(1, tmp_path)
    now += 60
    assert len(plan(1, tmp_path)['candidates']) == 2
    gc._apply(review, tmp_path / 'audit', agent, tmp_path)
    assert not old.exists() and protected.exists()


def test_expiry_during_audit(tmp_path, inventory, monkeypatch):
    from scripts.lib import cache_gc_host_agent as agent
    from scripts.lib import cache_gc_nest_kache as gc

    pack = inventory('a', 1)
    review = plan(1, tmp_path)

    def slow_audit(path, rows):
        monkeypatch.setattr(gc.time, 'time', lambda: review['created'] + 3601)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', slow_audit)
    with pytest.raises(ValueError, match='expired'):
        gc._apply(review, tmp_path / 'audit', agent, tmp_path)
    assert pack.exists()


def test_future_and_malformed_mountinfo(tmp_path, inventory, monkeypatch):
    from scripts.lib.cache_gc_nest_kache import apply_reviewed

    pack = inventory('a', 1)
    review = plan(1, tmp_path)
    monkeypatch.setattr(Path, 'read_text', lambda path: 'bad line')
    with pytest.raises(ValueError, match='future'):
        apply_reviewed(dict(review, created=review['created'] + 600), None, None)
    with pytest.raises(ValueError, match='unexpected mountinfo format'):
        apply_reviewed(review, None, None)
    assert pack.exists()


def test_stray_file_identified(tmp_path, inventory):
    stray = inventory('a', 1).parents[1] / 'stray'
    stray.touch()
    with pytest.raises(ValueError, match='non-directory: .*stray'):
        plan(1, tmp_path)


def test_abandoned_staging_review_and_apply(tmp_path, inventory):
    from scripts.lib import cache_gc_host_agent as agent
    from scripts.lib.cache_gc_nest_kache import _apply

    # Death before even the first v3 directory exists.
    stage = tmp_path / 'build-cache/kache/.kache-tmp'
    stage.mkdir(parents=True)
    old = stage / '.tmpj8K4tW'
    old.write_bytes(b'partial')
    os.utime(old, (1, 1))
    live = stage / '.tmp123abc'
    live.touch()
    review = plan(100, tmp_path)
    assert [e['objects'] for e in review['candidates']] == [['.kache-tmp/.tmpj8K4tW']]
    old.write_bytes(b'changed')
    with pytest.raises(ValueError, match='inventory changed'):
        _apply(review, tmp_path / 'audit', agent, tmp_path)
    os.utime(old, (1, 1))
    _apply(plan(100, tmp_path), tmp_path / 'audit', agent, tmp_path)
    assert live.exists() and not old.exists()
    old.symlink_to(live)
    with pytest.raises(ValueError, match='indirect staging file'):
        plan(100, tmp_path)
    old.unlink()
    (stage / '.tmp-unrelated').touch()
    with pytest.raises(ValueError, match='unrecognized staging file'):
        plan(100, tmp_path)
