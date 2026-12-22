"""Offline SparkNest cleanup tests. No live mounts, hosts or nest CLI."""
import fcntl
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

from scripts.lib import cache_gc_host_agent as gc


@pytest.fixture
def world(tmp_path, monkeypatch):
    checkout = tmp_path / 'main'
    root = checkout / 'peerswarm.state/caches'
    builds = root / 'builds'
    builds.mkdir(parents=True)
    script = checkout / 'scripts/lib/cache_gc_host_agent.py'
    script.parent.mkdir(parents=True)
    script.touch()
    nest = tmp_path / 'mnt/build-cache/wip'
    target = nest / 'task/old'
    target.mkdir(parents=True)
    (target / 'fp.tar.zst').touch()
    calls = []

    def run(cmd, *, check, capture_output, timeout):
        assert cmd[:3] == ['nest', 'rm', '-r'] and len(cmd) == 4
        assert check and capture_output and timeout == 60
        path = Path(cmd[3])
        assert len(path.relative_to(nest).parts) == 2
        calls.append(path)
        (path / 'fp.tar.zst').unlink()
        path.rmdir()

    monkeypatch.setattr(gc, '_WIP_CHECKOUT', checkout)
    monkeypatch.setattr(gc, '__file__', str(script))
    monkeypatch.setattr(gc, '_NEST_WIP', nest)
    monkeypatch.setattr(gc.platform, 'node', lambda: 'raptor')
    monkeypatch.setattr(gc.os.path, 'ismount', lambda path: path == tmp_path / 'mnt')
    monkeypatch.setattr(gc.subprocess, 'run', run)
    return SimpleNamespace(root=root, builds=builds, target=target, calls=calls, nest=nest,
                           deleted=builds / 'wip-task', lock=builds / '.cuteafd-coordinator-wip-task.lock')


def test_instance_only_removes_orphan_slots(world):
    w = world
    live = w.nest / 'task/live'
    live.mkdir()
    (live / 'fp.tar.zst').touch()
    record = w.builds / 'custom/nested/slots/another/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(archive=str(live / 'fp.tar.zst'), fingerprint='fp')))
    assert not gc._cleanup_sparknest_wip_area(w.root, w.deleted, [])
    assert w.calls == [w.target]
    assert live.is_dir()


@pytest.mark.parametrize('instance', ['task', '_default'])
def test_slot_only_and_empty_parent(world, instance):
    w = world
    parent = w.nest / instance
    w.target.parent.rename(parent)
    sibling = parent / 'new'
    sibling.mkdir()
    slots = w.builds / ('wip' if instance == '_default' else 'wip-task') / 'slots'
    slots.mkdir(parents=True)
    assert not gc._cleanup_sparknest_wip_area(w.root, slots / 'old', [])
    assert sibling.is_dir() and w.calls == [parent / 'old']
    (sibling / 'fp.tar.zst').touch()
    assert not gc._cleanup_sparknest_wip_area(w.root, slots / 'new', [])
    assert not parent.exists() and w.nest.exists()


@pytest.mark.parametrize('guard', ['agent', 'host', 'mount', 'checkout', 'CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES'])
def test_authority(world, monkeypatch, guard):
    root = world.root
    if guard == 'agent':
        monkeypatch.delattr(gc, '__file__')
    elif guard == 'host':
        monkeypatch.setattr(gc.platform, 'node', lambda: 'kakapo')
    elif guard == 'mount':
        monkeypatch.setattr(gc.os.path, 'ismount', lambda _: False)
    elif guard == 'checkout':
        script = world.root / 'other/scripts/lib/cache_gc_host_agent.py'
        script.parent.mkdir(parents=True)
        script.touch()
        monkeypatch.setattr(gc, '__file__', str(script))
    else:
        root = world.root / 'other'
        (root / 'builds').mkdir(parents=True)
        monkeypatch.setenv(guard, str(root))
    gc._cleanup_sparknest_wip_area(root, root / 'builds/wip-task', [])
    assert not world.calls and not world.lock.exists()


@pytest.mark.parametrize('data', ['{', '[]', '{}', '{"archive":"relative","fingerprint":"fp"}',
                                  '{"archive":1,"fingerprint":"fp"}'])
def test_bad_record(world, data):
    record = world.builds / 'wip/slots/live/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(data)
    assert gc._cleanup_sparknest_wip_area(world.root, world.deleted, [])
    assert not world.calls


@pytest.mark.parametrize('link', ['wip', 'wip/slots', 'wip/slots/live', 'wip/slots/live/spark-nest.json',
                                  'task', 'task/old', 'task/old/fp.tar.zst'])
def test_indirect_paths(world, link):
    w = world
    path = (w.builds if link.startswith('wip') else w.nest) / link
    path.parent.mkdir(parents=True, exist_ok=True)
    other = w.root / 'other'
    if path.exists():
        path.rename(other)
    path.symlink_to(other)
    gc._cleanup_sparknest_wip_area(w.root, w.deleted, [])
    assert not w.calls


def test_recreated_and_locked(world):
    w = world
    with w.lock.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert gc._cleanup_sparknest_wip_area(w.root, w.deleted, [])
        w.deleted.mkdir()
        assert gc._cleanup_sparknest_wip_area(w.root, w.deleted, [lock.fileno()])
        assert not w.calls
        w.deleted.rmdir()
        assert not gc._cleanup_sparknest_wip_area(w.root, w.deleted, [lock.fileno()])
        assert w.calls == [w.target]


def test_timeout_no_recursive_fallback(world, monkeypatch):
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 60)

    monkeypatch.setattr(gc.subprocess, 'run', timeout)
    assert 'timed out' in gc._cleanup_sparknest_wip_area(world.root, world.deleted, [])
    assert world.target.is_dir()
