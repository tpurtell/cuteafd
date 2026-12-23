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
    (builds / '.cuteafd-coordinator-wip-task.lock').touch()
    (builds / '.cuteafd-coordinator-wip.lock').touch()
    return SimpleNamespace(root=root, builds=builds, target=target, calls=calls, nest=nest,
                           deleted=builds / 'wip-task', lock=builds / '.cuteafd-coordinator-wip-task.lock')


def plan(w, deleted=None):
    local = deleted or w.deleted
    warnings = []
    slot = local / 'slots/old' if local.parent == w.builds else local
    created = []
    while not slot.exists():
        created.append(slot)
        slot = slot.parent
    for path in reversed(created):
        path.mkdir()
    items, _ = gc._nest_wip_plan(w.root, {local: (1, 2)}, warnings)
    for path in created:
        path.rmdir()
    return items, warnings


def cleanup(w, deleted=None, reviewed=None, audit=None):
    local = deleted or w.deleted
    if reviewed is None:
        reviewed, warnings = plan(w, local)
    else:
        warnings = []
    slots = {local / 'slots/old'} if local.parent == w.builds else {local}
    gc._apply_nest_wip(w.root, {local: (1, 2)}, slots, reviewed, warnings, audit or (lambda row: None))
    return ' '.join(warnings)


def test_instance_only_removes_orphan_slots(world):
    w = world
    live = w.nest / 'task/live'
    live.mkdir()
    (live / 'fp.tar.zst').touch()
    record = w.builds / 'wip-other/slots/another/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(archive=str(live / 'fp.tar.zst'), fingerprint='fp')))
    assert not cleanup(w)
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
    assert not cleanup(w, slots / 'old')
    assert sibling.is_dir() and w.calls == [parent / 'old']
    (sibling / 'fp.tar.zst').touch()
    assert not cleanup(w, slots / 'new')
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
    (root / 'builds/wip-task/slots/old').mkdir(parents=True)
    (root / 'builds/.cuteafd-coordinator-wip-task.lock').touch()
    assert not gc._nest_wip_plan(root, {root / 'builds/wip-task': (1, 2)}, [])[0]
    assert not world.calls


@pytest.mark.parametrize('data', ['{', '[]', '{}', '{"archive":"relative","fingerprint":"fp"}',
                                  '{"archive":1,"fingerprint":"fp"}'])
def test_bad_record(world, data):
    record = world.builds / 'wip/slots/live/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(data)
    assert cleanup(world)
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
    cleanup(w)
    assert not w.calls


def test_recreated_and_locked(world):
    w = world
    with w.lock.open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert cleanup(w)
    w.deleted.mkdir()
    assert cleanup(w)
    assert not w.calls
    w.deleted.rmdir()
    assert not cleanup(w)
    assert w.calls == [w.target]


def test_timeout_no_recursive_fallback(world, monkeypatch):
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, 60)

    monkeypatch.setattr(gc.subprocess, 'run', timeout)
    assert 'timed out' in cleanup(world)
    assert world.target.is_dir()


def test_scan_only_wip_once_and_fail_closed(world, monkeypatch):
    w = world
    ignored = w.builds / 'other/pytest/wip-test/slots/bad/spark-nest.json'
    ignored.parent.mkdir(parents=True)
    ignored.write_text('{')
    record = w.builds / 'wip-other/slots/live/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(archive=str(ignored), fingerprint='x')))
    (w.target.parent / 'more').mkdir()
    original = Path.iterdir
    scans = []

    def count(path):
        if path == record.parent.parent:
            scans.append(path)
        return original(path)

    monkeypatch.setattr(Path, 'iterdir', count)
    items, warnings = plan(w)
    assert [item['target'] for item in items] == [str(w.target)]
    assert len(scans) == 1 and not warnings

    def denied(path):
        if path == record.parent.parent:
            raise PermissionError('unreadable slots')
        return original(path)

    monkeypatch.setattr(Path, 'iterdir', denied)
    assert 'unreadable slots' in cleanup(w, reviewed=items)
    assert not w.calls


@pytest.mark.parametrize('change', ['lock', 'parent', 'new_record', 'slot', 'local', 'partial'])
def test_recheck_after_intent(world, change):
    w = world
    other = w.builds / 'wip-other/slots/another'
    other.mkdir(parents=True)
    events = []

    def audit(row):
        events.append(row)
        if row['event'] != 'gc.delete_intent':
            return
        if change == 'lock':
            w.lock.rename(w.root / 'held')
            w.lock.touch()
        elif change == 'parent':
            old = w.nest / 'moved'
            w.target.parent.rename(old)
            w.target.parent.mkdir()
            (old / 'old').rename(w.target)
        elif change == 'new_record':
            (other / 'spark-nest.json').write_text(json.dumps(
                dict(archive=str(w.target / 'fp.tar.zst'), fingerprint='fp')))
        elif change == 'local':
            w.deleted.mkdir()
        elif change == 'partial':
            (w.target / '.fp.partial-123').touch()
        else:
            (w.target / 'fp.tar.zst').write_text('changed')

    reason = cleanup(w, audit=audit)
    if change in ('parent', 'lock'):
        assert 'archive parent, mount or lock changed' in reason
    assert reason and not w.calls and events[-1]['result'] == 'error'


def test_only_reviewed_contents_and_targets(world):
    w = world
    reviewed, _ = plan(w)
    (w.target.parent / 'unplanned').mkdir()
    (w.target / 'new.tar.zst').touch()
    assert "reviewed archive changed" in cleanup(w, reviewed=reviewed)
    assert not w.calls
    (w.target / '.fp.partial-1').touch()
    assert 'partial' in cleanup(w, reviewed=reviewed)
    assert not w.calls


def test_audit_failure_before_removal(world):
    def fail(row):
        raise OSError('audit full')

    with pytest.raises(OSError, match='audit full'):
        cleanup(world, audit=fail)
    assert not world.calls


def test_rmdir_never_removes_new_child(world):
    def audit(row):
        if row['kind'] == 'sparknest_empty_parent' and row['event'] == 'gc.delete_intent':
            (world.target.parent / 'new').mkdir()

    assert cleanup(world, audit=audit)
    assert world.calls == [world.target] and (world.target.parent / 'new').is_dir()


def test_custom_direct_root_protects_reviewed_slot(world):
    w = world
    reviewed, _ = plan(w)
    assert len(reviewed) == 1
    record = w.builds / 'mycustom/slots/old/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(archive=str(w.target / 'fp.tar.zst'), fingerprint='fp')))
    assert plan(w) == ([], [])
    assert 'no longer eligible' in cleanup(w, reviewed=reviewed)
    assert not w.calls


@pytest.mark.parametrize('add_slots', [False, True])
def test_new_custom_root_during_intent(world, add_slots):
    w = world

    def audit(row):
        if row['kind'] == 'sparknest_wip' and row['event'] == 'gc.delete_intent':
            custom = w.builds / 'unrelated'
            custom.mkdir()
            if add_slots:
                record = custom / 'slots/other/spark-nest.json'
                record.parent.mkdir(parents=True)
                record.write_text(json.dumps(dict(archive=str(w.target / 'fp.tar.zst'), fingerprint='fp')))

    reason = cleanup(w, audit=audit)
    if add_slots:
        assert 'reference state changed' in reason and not w.calls
    else:
        assert not reason and w.calls == [w.target]


@pytest.mark.parametrize('busy', [False, True])
def test_missing_or_busy_lock_visible_in_plan(world, busy):
    w = world
    reviewed, _ = plan(w)
    with w.lock.open('r+b') as lock:
        if busy:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            w.lock.unlink()
        items, warnings = plan(w)
        assert not items and 'unavailable writer lock' in warnings[0]
        assert 'writer lock' in cleanup(w, reviewed=reviewed)
        assert not w.calls


def test_unreadable_custom_slots_stat_is_not_absent(world, monkeypatch):
    w = world
    slots = w.builds / 'custom/slots'
    slots.mkdir(parents=True)
    original = Path.lstat

    def deny(path):
        if path == slots:
            raise PermissionError('no slot metadata')
        return original(path)

    monkeypatch.setattr(Path, 'lstat', deny)
    items, warnings = plan(w)
    assert not items and 'no slot metadata' in warnings[0]


@pytest.mark.parametrize('bad', ['task/old', 'task/old/sub/file.tar.zst', 'task/old/invalid', '../file'])
def test_malformed_in_area_path_fails_closed(world, bad):
    w = world
    record = w.builds / 'wip-live/slots/x/spark-nest.json'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(dict(archive=str(w.nest / bad), fingerprint='fp')))
    items, warnings = plan(w)
    assert not items and 'invalid archive path' in warnings[0]


def test_slot_disappeared_before_root_removal(world):
    w = world
    reviewed, _ = plan(w)
    assert reviewed
    warnings = []
    assert not gc._apply_nest_wip(w.root, {w.deleted: (1, 2)}, set(), reviewed, warnings, None)
    assert not w.calls and warnings


def test_missing_root_descriptor_ignores_cwd_slots(world, monkeypatch):
    monkeypatch.chdir(world.root)
    Path('slots/old').mkdir(parents=True)
    assert gc._nest_deleted_slots(world.deleted, 'wip_root', None) == set()


@pytest.mark.parametrize('busy', [False, True])
def test_unmatched_archive_does_not_warn_about_lock(world, busy):
    w = world
    (w.deleted / 'slots/other').mkdir(parents=True)
    with w.lock.open('r+b') as lock:
        if busy:
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            w.lock.unlink()
        warnings = []
        items, _ = gc._nest_wip_plan(w.root, {w.deleted: (1, 2)}, warnings)
        assert not items and not warnings
        (w.deleted / 'slots/old').mkdir()
        assert plan(w, w.deleted / 'slots/other') == ([], [])


def test_unreadable_lockless_parent_keeps_other_candidates(world, monkeypatch):
    w = world
    other = w.builds / 'wip-other'
    unreadable = w.nest / 'other'
    unreadable.mkdir()
    for local in (w.deleted, other):
        (local / 'slots/old').mkdir(parents=True)
    original = Path.iterdir

    def scan(path):
        if path == unreadable:
            raise PermissionError(path)
        return original(path)

    monkeypatch.setattr(Path, 'iterdir', scan)
    warnings = []
    items, _ = gc._nest_wip_plan(w.root, {w.deleted: (1, 2), other: (3, 4)}, warnings)
    assert [item['target'] for item in items] == [str(w.target)]
    assert len(warnings) == 1 and f'{unreadable}: unavailable writer lock' in warnings[0]
