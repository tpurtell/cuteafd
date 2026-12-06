"""scripts/dev/cache-gc: idle selection and the mount/process/lock safety rules."""
import datetime as dt
import fcntl
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/dev/cache-gc'
LOADER = importlib.machinery.SourceFileLoader('cache_gc', str(SCRIPT))
SPEC = importlib.util.spec_from_loader('cache_gc', LOADER)
gc = importlib.util.module_from_spec(SPEC)
sys.modules['cache_gc'] = gc  # dataclasses resolve annotations through sys.modules
LOADER.exec_module(gc)

NOW = time.time()
OLD = NOW - 30 * 86400


def make(path, age=OLD, size=16):
    """A file at path (parents created), with every created entry back-dated to age."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b'x' * size)
    return touch(path, age)


def touch(path, age):
    os.utime(path, (age, age), follow_symlinks=False)
    return path


def backdate(root, age=OLD):
    for directory, dirs, files in os.walk(root):
        for name in dirs + files:
            touch(Path(directory) / name, age)
    touch(root, age)


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / 'cuteafd'
    make(root / 'builds/idle/target/debug/big.rlib')
    make(root / 'builds/fresh/target/debug/big.rlib')
    make(root / 'builds/fresh/STATUS.md', age=NOW)  # one fresh file keeps the whole task
    make(root / 'builds/active/STATUS.md', age=NOW)
    make(root / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob')
    make(root / 'builds/active/head/target-cpu-gate/debug/deps/a.rlib')
    make(root / 'builds/active/base/tmp/old')
    make(root / 'builds/compiler-cache/kache/x86_64/blob')
    make(root / 'builds/codex-runs/brief.md')
    make(root / 'wip-run/slot/serve-default/bin/cuteafd')
    make(root / 'wip-run/inst/slot/serve-x/lib/libcuteafd_native.so')
    make(root / 'wip-run/slot2.tmp/raw/cuteafd')
    make(root / 'wip-run/live/serve-default/bin/cuteafd', age=NOW)
    for store in ('bench/bench.sqlite', 'fidelity/rows/a.json', 'console/secret', 'instances/default/usage/usage.sqlite',
                  'jit/abc/x86_64/triton/k', 'kache/x86_64/b', 'sccache/x86_64/c', 'cargo-home/x86_64/registry/r',
                  'hwq/q', 'tools/x86_64/kache', 'wip-slots/s.json', 'run-config/a.config'):
        make(root / store)
    make(root / 'gpu1.lock', size=0)
    backdate(root / 'builds/idle')
    for path in (root / 'builds/active/head', root / 'builds/active/base', root / 'builds/active/head/tmp',
                 root / 'builds/active/head/target-cpu-gate'):
        backdate(path)
    for path in (root / 'wip-run/slot', root / 'wip-run/inst', root / 'wip-run/slot2.tmp'):
        backdate(path)
    return root


def chosen(root, env=None, days=gc.DEFAULT_DAYS):
    selected, kept = gc.plan(root, days, NOW, env or gc.Environment())
    return {str(c.path.relative_to(root)) for c in selected}, {str(c.path.relative_to(root)): c.reason for c in kept}


def test_selects_only_idle_scratch_and_never_shared_stores(cache):
    selected, kept = chosen(cache)
    assert selected == {'builds/idle', 'builds/active/head/tmp', 'builds/active/head/target-cpu-gate',
                        'builds/active/base/tmp', 'wip-run/slot/serve-default', 'wip-run/inst/slot/serve-x',
                        'wip-run/slot2.tmp'}
    assert kept == {}
    # Fresh anywhere inside keeps the entry; shared stores are never even candidates.
    assert not any(p.startswith(('builds/fresh', 'builds/compiler-cache', 'builds/codex-runs', 'wip-run/live'))
                   for p in selected)
    roots = {str(c.path.relative_to(cache)).split('/')[0] for c in gc.candidates(cache)}
    assert roots == {'builds', 'wip-run'}


def test_days_threshold(cache):
    selected, _ = chosen(cache, days=60)
    assert selected == set()


def test_directory_mtime_counts_too(cache):
    touch(cache / 'builds/idle/target/debug', NOW)  # a file was just deleted there: still active
    selected, _ = chosen(cache)
    assert 'builds/idle' not in selected


@pytest.mark.parametrize('mount, protected', [
    ('builds/idle', 'builds/idle'),                       # is the mount source
    ('builds/idle/target', 'builds/idle'),                # contains the mount source
    ('builds', 'builds/idle'),                            # inside the mount source
    ('builds/active/head/tmp/pytest', 'builds/active/head/tmp'),
])
def test_container_mount_sources_are_never_deleted(cache, mount, protected):
    env = gc.Environment(mounts=[gc.real(cache / mount)])
    selected, kept = chosen(cache, env)
    assert protected not in selected
    assert 'mounted by a Docker container' in kept[protected]


def test_unrelated_mount_does_not_protect(cache):
    env = gc.Environment(mounts=[gc.real(cache / 'builds/idle-not')], busy=[gc.real(cache / 'builds/idler')])
    selected, _ = chosen(cache, env)
    assert 'builds/idle' in selected  # path-component match, not string prefix


def test_process_cwd_or_open_file_protects(cache):
    env = gc.Environment(busy=[gc.real(cache / 'builds/idle/target/debug')])
    selected, kept = chosen(cache, env)
    assert 'builds/idle' not in selected and 'in use by a process' in kept['builds/idle']


def test_held_lock_inside_protects(cache):
    inode = (cache / 'builds/idle/target/debug/big.rlib').stat().st_ino
    selected, kept = chosen(cache, gc.Environment(held_inodes={inode}))
    assert 'builds/idle' not in selected and 'locked file' in kept['builds/idle']


def test_live_process_scan_sees_cwd_and_open_files(cache):
    target = cache / 'builds/idle/target/debug'
    held = cache / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob'
    process = subprocess.Popen([sys.executable, '-c', f'f = open({str(held)!r}); import time; time.sleep(30)'],
                               cwd=target)
    try:
        deadline = time.time() + 10
        while time.time() < deadline:
            busy, _ = gc.process_paths(cache)
            if gc.real(held) in busy:
                break
            time.sleep(0.05)
        assert gc.real(target) in busy and gc.real(held) in busy
    finally:
        process.kill()
        process.wait()


def test_held_flock_is_found_in_proc_locks(cache):
    path = cache / 'builds/idle/target/debug/big.rlib'
    with open(path) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        assert path.stat().st_ino in gc.held_lock_inodes()


def test_unreadable_or_foreign_directories_are_kept(cache):
    locked = cache / 'builds/idle/target'
    locked.chmod(0o000)
    try:
        selected, kept = chosen(cache)
    finally:
        locked.chmod(0o755)
    if os.getuid() == 0:
        pytest.skip('root reads everything')
    assert 'builds/idle' not in selected and 'unreadable' in kept['builds/idle']


def test_remove_handles_read_only_directories(tmp_path):
    tree = tmp_path / 'tree'
    make(tree / 'a/b/c')
    (tree / 'a/b').chmod(0o500)
    (tree / 'a').chmod(0o500)
    gc.remove(tree)
    assert not tree.exists()


def run_script(cache, *args, path=None):
    env = {**os.environ, 'PATH': path if path is not None else os.environ['PATH']}
    return subprocess.run([sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune', '--no-placement-prune', *args],
                          capture_output=True, text=True, env=env, timeout=120)


def fake_docker(tmp_path, mounts, fail=False):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir(parents=True, exist_ok=True)
    docker = bin_dir / 'docker'
    lines = '\n'.join(str(m) for m in mounts)
    docker.write_text('#!/bin/sh\n' + ('exit 1\n' if fail else '') +
                      f'case "$1" in ps) echo abc ;; inspect) printf "%s\\n" "{lines}" ;; esac\n')
    docker.chmod(0o755)
    return f'{bin_dir}:{os.environ["PATH"]}'


def test_dry_run_deletes_nothing_and_logs_nothing(cache, tmp_path):
    result = run_script(cache, '--dry-run', path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert 'would delete build' in result.stdout and str(cache / 'builds/idle') in result.stdout
    assert (cache / 'builds/idle').exists() and not (cache / 'cache-gc.log').exists()


def test_run_deletes_idle_keeps_mounted_and_logs_one_line(cache, tmp_path):
    result = run_script(cache, path=fake_docker(tmp_path, [cache / 'wip-run/slot/serve-default']))
    assert result.returncode == 0, result.stderr
    assert not (cache / 'builds/idle').exists()
    assert not (cache / 'builds/active/head/tmp').exists()
    assert (cache / 'builds/active/STATUS.md').exists() and (cache / 'builds/fresh').exists()
    assert (cache / 'wip-run/slot/serve-default/bin/cuteafd').exists()  # mounted by a container
    assert not (cache / 'wip-run/inst').exists()  # emptied, then pruned
    for store in ('bench', 'fidelity', 'console', 'instances', 'jit', 'kache', 'sccache', 'cargo-home', 'hwq',
                  'tools', 'wip-slots', 'run-config', 'gpu1.lock', 'builds/compiler-cache', 'builds/codex-runs'):
        assert (cache / store).exists(), store
    log = (cache / 'cache-gc.log').read_text().splitlines()
    assert len(log) == 1 and 'deleted 6/6' in log[0] and 'freed' in log[0] and '(df)' in log[0]
    assert 'kept 1' in log[0]


def test_docker_failure_aborts_without_deleting(cache, tmp_path):
    result = run_script(cache, path=fake_docker(tmp_path, [], fail=True))
    assert result.returncode == 2
    assert 'deleting nothing' in result.stderr
    assert (cache / 'builds/idle').exists()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/0' in log_lines[0]


def write_pins(cache, pins, schema=1):
    payload = {'schema': schema, 'pins': pins}
    (cache / gc.PINS_FILE).write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def utc_today():
    return dt.datetime.now(dt.timezone.utc).date()


def test_active_evidence_pins_protect_builds_wip_run_and_nested_candidates(cache, tmp_path):
    today = utc_today()
    expires_today = today.isoformat()
    expires_future = (today + dt.timedelta(days=14)).isoformat()
    end_today = f'{(today + dt.timedelta(days=gc.PIN_GRACE_DAYS + 1)).isoformat()}T00:00:00Z'
    end_future = f'{(today + dt.timedelta(days=14 + gc.PIN_GRACE_DAYS + 1)).isoformat()}T00:00:00Z'
    # Empty pinned directory under wip-run must also survive prune_empty.
    empty_pinned = cache / 'wip-run/pinned-empty/slot'
    empty_pinned.mkdir(parents=True)
    backdate(cache / 'wip-run/pinned-empty')
    write_pins(cache, [
        {'path': 'builds/idle/target', 'owner': 'agy', 'expires': expires_today, 'reason': 'Item #94 exact-day pin'},
        {'path': 'builds/active', 'owner': 'claude', 'expires': expires_future, 'reason': 'Keep active cpu-gate scratch'},
        {'path': 'wip-run/slot/serve-default', 'owner': 'codex', 'expires': expires_future, 'reason': 'Staged wip evidence'},
        {'path': 'wip-run/pinned-empty/slot', 'owner': 'agy', 'expires': expires_future, 'reason': 'Empty pinned slot'},
    ])
    result = run_script(cache, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert (cache / 'builds/idle/target/debug/big.rlib').exists()
    assert (cache / 'builds/active/head/tmp/pytest/popen-gw0/test_x0/blob').exists()
    assert (cache / 'builds/active/head/target-cpu-gate/debug/deps/a.rlib').exists()
    assert (cache / 'builds/active/base/tmp/old').exists()
    assert (cache / 'wip-run/slot/serve-default/bin/cuteafd').exists()
    assert empty_pinned.exists()
    # Unpinned idle wip-run entries are still deleted normally.
    assert not (cache / 'wip-run/inst').exists()
    assert not (cache / 'wip-run/slot2.tmp').exists()
    assert f'pinned by agy until {expires_today} (active, protected until {end_today}): Item #94 exact-day pin' in result.stdout
    assert f'pinned by claude until {expires_future} (active, protected until {end_future}): Keep active cpu-gate scratch' in result.stdout
    assert f'pinned by codex until {expires_future} (active, protected until {end_future}): Staged wip evidence' in result.stdout
    # Visibility: manifest path, resolved path, owner, expiry, and UTC protection end are logged.
    assert f'evidence pin manifest: {cache / gc.PINS_FILE} (found;' in result.stderr
    assert f'resolved={gc.real(cache / "builds/idle/target")}' in result.stderr
    assert f'protection_ends_utc={end_today}' in result.stderr
    assert (cache / gc.PINS_FILE).exists()


def test_expired_evidence_pin_past_grace_does_not_protect_and_is_logged(cache, tmp_path):
    expired_date = (utc_today() - dt.timedelta(days=gc.PIN_GRACE_DAYS + 1)).isoformat()
    ended_utc = f'{utc_today().isoformat()}T00:00:00Z'
    env_path = fake_docker(tmp_path, [])
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': expired_date, 'reason': 'Old completed item'},
    ])
    dry = run_script(cache, '--dry-run', path=env_path)
    assert dry.returncode == 0, dry.stderr
    assert 'expired evidence pin (not protecting): builds/idle' in dry.stderr
    assert f'expired={expired_date}' in dry.stderr
    assert f'protection_ended_utc={ended_utc}' in dry.stderr
    assert 'would delete build' in dry.stdout and str(cache / 'builds/idle') in dry.stdout
    assert (cache / 'builds/idle').exists()

    live = run_script(cache, path=env_path)
    assert live.returncode == 0, live.stderr
    assert 'expired evidence pin (not protecting): builds/idle' in live.stderr
    assert not (cache / 'builds/idle').exists()


def test_unrelated_pin_name_prefix_does_not_protect(cache):
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/idle-other', 'owner': 'agy', 'expires': future, 'reason': 'Different dir'},
    ])
    active, expired = gc.load_pins(cache)
    assert len(active) == 1 and not expired
    selected, kept = chosen(cache, gc.Environment(pins=active))
    assert 'builds/idle' in selected and 'builds/idle' not in kept


_VALID_FUTURE = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=10)).isoformat()
_TOO_FAR_FUTURE = (dt.datetime.now(dt.timezone.utc).date() + dt.timedelta(days=gc.PIN_MAX_TTL_DAYS + 1)).isoformat()


@pytest.mark.parametrize('raw_content', [
    '',
    '{not valid json',
    '\ufeff' + json.dumps({'schema': 1, 'pins': []}),
    '[]',
    json.dumps({'schema': 2, 'pins': []}),
    json.dumps({'schema': True, 'pins': []}),
    json.dumps({'schema': 1, 'pins': [], 'extra': 1}),
    json.dumps({'schema': 1, 'pins': 'not-a-list'}),
    # Duplicate keys at top level and inside a pin entry (I5).
    '{"schema": 1, "pins": [{"path": "builds/idle", "owner": "agy", "expires": "' + _VALID_FUTURE + '", "reason": "kept"}], "pins": []}',
    '{"schema": 1, "pins": [{"path": "builds/idle", "path": "builds/other", "owner": "agy", "expires": "' + _VALID_FUTURE + '", "reason": "dup"}]}',
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': _VALID_FUTURE}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expiry': _VALID_FUTURE, 'reason': 'typo'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': '', 'expires': _VALID_FUTURE, 'reason': 'empty owner'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'bad\nline'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-2-5', 'reason': 'bad date fmt'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-02-30', 'reason': 'bad cal date'}]}),
    # Max TTL > 90 days rejected fail-closed (NIT 2).
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': _TOO_FAR_FUTURE, 'reason': 'too far'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': '/abs/builds/idle', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'abs path'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/../kache', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'traversal'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'global disable'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'wip-run', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'global disable'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'kache/x86_64', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'wrong root'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/*', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'wildcard'}]}),
    json.dumps({'schema': 1, 'pins': [{'path': 'builds/idle?', 'owner': 'agy', 'expires': _VALID_FUTURE, 'reason': 'wildcard'}]}),
    # Lone UTF-16 surrogates, deep nesting (RecursionError), and huge integer (ValueError) exit 2 cleanly (NIT 6).
    '{"schema": 1, "pins": [{"path": "builds/idle\\ud800", "owner": "agy", "expires": "' + _VALID_FUTURE + '", "reason": "surrogate"}]}',
    '{"schema": 1, "pins": [{"path": "builds/idle", "owner": "agy\\ud800", "expires": "' + _VALID_FUTURE + '", "reason": "surrogate"}]}',
    '{"schema": 1, "pins": [{"path": "builds/idle", "owner": "agy", "expires": "' + _VALID_FUTURE + '", "reason": "bad\\ud800"}]}',
    '[' * 2000 + ']' * 2000,
    '{"schema": ' + '9' * 5000 + ', "pins": []}',
])
def test_malformed_or_invalid_pin_manifest_fails_closed_without_deleting(cache, tmp_path, raw_content):
    (cache / gc.PINS_FILE).write_text(raw_content, encoding='utf-8')
    env_path = fake_docker(tmp_path, [])
    # Dry-run fails closed with exit 2 and does NOT write cache-gc.log.
    dry = run_script(cache, '--dry-run', path=env_path)
    assert dry.returncode == 2
    assert 'invalid evidence pin manifest' in dry.stderr
    assert 'Traceback' not in dry.stderr
    assert not (cache / 'cache-gc.log').exists()

    # Live run fails closed with exit 2, deletes nothing, and writes ABORTED summary to cache-gc.log (I3).
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'invalid evidence pin manifest' in result.stderr
    assert 'deleting nothing' in result.stderr
    assert 'Traceback' not in result.stderr
    assert (cache / 'builds/idle').exists()
    assert (cache / 'wip-run/slot2.tmp').exists()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/0' in log_lines[0]


@pytest.mark.parametrize('kind', ['dir', 'fifo', 'broken_symlink', 'invalid_utf8', 'oversized', 'unreadable'])
def test_unusual_manifest_filesystem_errors_exit_2_and_log_aborted(cache, tmp_path, kind):
    pins_path = cache / gc.PINS_FILE
    if kind == 'dir':
        pins_path.mkdir()
    elif kind == 'fifo':
        os.mkfifo(pins_path)
    elif kind == 'broken_symlink':
        pins_path.symlink_to(cache / 'does-not-exist.json')
    elif kind == 'invalid_utf8':
        pins_path.write_bytes(b'\xff\xfe\x00invalid')
    elif kind == 'oversized':
        pins_path.write_bytes(b' ' * (gc.PIN_MAX_FILE_BYTES + 16))
    elif kind == 'unreadable':
        if os.getuid() == 0:
            pytest.skip('root reads chmod 000 files')
        pins_path.write_text('{"schema": 1, "pins": []}', encoding='utf-8')
        pins_path.chmod(0o000)
    try:
        result = run_script(cache, path=fake_docker(tmp_path, []))
    finally:
        if kind == 'unreadable' and pins_path.exists():
            pins_path.chmod(0o644)
    assert result.returncode == 2
    assert 'invalid evidence pin manifest' in result.stderr
    assert 'Traceback' not in result.stderr
    assert (cache / 'builds/idle').exists()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1 and 'ABORTED exit=2' in log_lines[0]


def test_escaping_symlink_pin_and_manifest_symlink_fail_closed(cache, tmp_path):
    env_path = fake_docker(tmp_path, [])
    outside = tmp_path / 'outside'
    outside.mkdir()
    escape = cache / 'builds/escape'
    escape.symlink_to(outside)
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [{'path': 'builds/escape', 'owner': 'agy', 'expires': future, 'reason': 'symlink escape'}])
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'escapes builds/ via symlink' in result.stderr
    assert (cache / 'builds/idle').exists()

    # Symlink pointing back to builds/ itself must also fail closed (cannot disable GC globally).
    escape.unlink()
    escape.symlink_to(cache / 'builds')
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'escapes builds/ via symlink' in result.stderr
    assert (cache / 'builds/idle').exists()

    # Manifest file itself as a symlink escaping cache root must fail closed.
    escape.unlink()
    outside_pins = outside / 'pins.json'
    outside_pins.write_text(json.dumps({'schema': 1, 'pins': []}), encoding='utf-8')
    (cache / gc.PINS_FILE).unlink()
    (cache / gc.PINS_FILE).symlink_to(outside_pins)
    result = run_script(cache, path=env_path)
    assert result.returncode == 2
    assert 'symlink escapes cache root' in result.stderr
    assert (cache / 'builds/idle').exists()


def test_symlink_pin_protects_written_path_and_target_across_two_consecutive_runs(cache, tmp_path):
    # I1: pin points through a symlink inside builds/ and wip-run/ to an older target.
    make(cache / 'builds/target_b/data/weights.bin')
    (cache / 'builds/holder_a').mkdir(parents=True)
    (cache / 'builds/holder_a/link').symlink_to('../target_b/data')
    backdate(cache / 'builds/target_b')
    backdate(cache / 'builds/holder_a')

    make(cache / 'wip-run/wip_target/serve-linked/bin/cuteafd')
    (cache / 'wip-run/wip_holder/serve-alias/bin').mkdir(parents=True)
    (cache / 'wip-run/wip_holder/serve-alias/link').symlink_to('../../wip_target/serve-linked')
    backdate(cache / 'wip-run/wip_target')
    backdate(cache / 'wip-run/wip_holder')

    future = (utc_today() + dt.timedelta(days=14)).isoformat()
    write_pins(cache, [
        {'path': 'builds/holder_a/link', 'owner': 'agy', 'expires': future, 'reason': 'Symlinked build evidence'},
        {'path': 'wip-run/wip_holder/serve-alias/link', 'owner': 'claude', 'expires': future, 'reason': 'Symlinked wip evidence'},
    ])
    env_path = fake_docker(tmp_path, [])

    # Run 1: deletes unrelated builds/idle, keeps both symlink holders AND both targets.
    run1 = run_script(cache, path=env_path)
    assert run1.returncode == 0, run1.stderr
    assert not (cache / 'builds/idle').exists()
    assert (cache / 'builds/holder_a/link').is_symlink()
    assert (cache / 'builds/target_b/data/weights.bin').is_file()
    assert (cache / 'wip-run/wip_holder/serve-alias/link').is_symlink()
    assert (cache / 'wip-run/wip_target/serve-linked/bin/cuteafd').is_file()

    # Run 2: symlink chain is still intact, so both holders AND both targets remain protected.
    run2 = run_script(cache, path=env_path)
    assert run2.returncode == 0, run2.stderr
    assert (cache / 'builds/holder_a/link').is_symlink()
    assert (cache / 'builds/target_b/data/weights.bin').is_file()
    assert (cache / 'wip-run/wip_holder/serve-alias/link').is_symlink()
    assert (cache / 'wip-run/wip_target/serve-linked/bin/cuteafd').is_file()


def test_single_file_pin_does_not_protect_sibling_cpu_gate_scratch(cache):
    # NIT 3: pinning builds/active/STATUS.md protects builds/active as a task, NOT sibling builds/active/head/tmp.
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/active/STATUS.md', 'owner': 'agy', 'expires': future, 'reason': 'Single file pin'},
    ])
    active, _ = gc.load_pins(cache)
    selected, _ = chosen(cache, gc.Environment(pins=active))
    assert 'builds/active' not in selected
    assert 'builds/active/head/tmp' in selected


def test_visibility_logging_and_readonly_check_pins_command(cache, tmp_path):
    # 1. Missing manifest: --check-pins is strictly read-only (exit 0, no lock, no log, no Docker).
    fail_docker_path = fake_docker(tmp_path, [], fail=True)
    ok_docker_path = fake_docker(tmp_path / 'ok', [])
    check_missing = subprocess.run(
        [sys.executable, str(SCRIPT), '--check-pins', '--root', str(cache)],
        capture_output=True, text=True, env={**os.environ, 'PATH': fail_docker_path}, timeout=60,
    )
    assert check_missing.returncode == 0, check_missing.stderr
    assert f'evidence pin manifest: {cache / gc.PINS_FILE} (not found; no pins active)' in check_missing.stdout
    assert (cache / 'builds/idle').exists()
    assert not (cache / 'cache-gc.log').exists()
    assert not (cache / 'cache-gc.lock').exists()

    # 2. Valid manifest with active, expiring_soon, grace, expired, and missing target.
    today = utc_today()
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': (today + dt.timedelta(days=20)).isoformat(), 'reason': 'Active pin'},
        {'path': 'builds/active', 'owner': 'claude', 'expires': (today + dt.timedelta(days=3)).isoformat(), 'reason': 'Soon pin'},
        {'path': 'wip-run/slot/serve-default', 'owner': 'codex', 'expires': (today - dt.timedelta(days=2)).isoformat(), 'reason': 'Grace pin'},
        {'path': 'builds/does-not-exist', 'owner': 'agy', 'expires': (today + dt.timedelta(days=12)).isoformat(), 'reason': 'Missing target'},
        {'path': 'wip-run/slot2.tmp', 'owner': 'agy', 'expires': (today - dt.timedelta(days=10)).isoformat(), 'reason': 'Expired pin'},
    ])
    # --check-pins does not call Docker (passes with failing docker!), never deletes, creates no lock/log.
    check_ok = subprocess.run(
        [sys.executable, str(SCRIPT), '--check-pins', '--root', str(cache)],
        capture_output=True, text=True, env={**os.environ, 'PATH': fail_docker_path}, timeout=60,
    )
    assert check_ok.returncode == 0, check_ok.stderr
    assert 'active=2, expiring_soon=1, grace=1, expired=1, missing_targets=1' in check_ok.stdout
    assert 'evidence pin [active]: builds/idle' in check_ok.stdout
    assert 'WARNING: evidence pin [expiring_soon, 3d until expiry]: builds/active' in check_ok.stdout
    assert 'WARNING: evidence pin [grace, day 2/7]: wip-run/slot/serve-default' in check_ok.stdout
    assert 'expired evidence pin (not protecting): wip-run/slot2.tmp' in check_ok.stdout
    assert 'WARNING: evidence pin target does not exist on disk: builds/does-not-exist' in check_ok.stdout
    assert (cache / 'builds/idle').exists() and (cache / 'wip-run/slot2.tmp').exists()
    assert not (cache / 'cache-gc.log').exists()
    assert not (cache / 'cache-gc.lock').exists()

    # 3. Malformed manifest: --check-pins exits 2 without deleting or creating log/lock.
    saved_valid = (cache / gc.PINS_FILE).read_text(encoding='utf-8')
    (cache / gc.PINS_FILE).write_text('{bad', encoding='utf-8')
    check_bad = subprocess.run(
        [sys.executable, str(SCRIPT), '--check-pins', '--root', str(cache)],
        capture_output=True, text=True, env={**os.environ, 'PATH': fail_docker_path}, timeout=60,
    )
    assert check_bad.returncode == 2
    assert 'invalid evidence pin manifest' in check_bad.stderr
    assert (cache / 'builds/idle').exists()
    assert not (cache / 'cache-gc.log').exists()
    assert not (cache / 'cache-gc.lock').exists()

    # 4. --dry-run logs manifest + missing target warning on valid manifest, and explicit missing manifest status when absent.
    (cache / gc.PINS_FILE).write_text(saved_valid, encoding='utf-8')
    dry_valid = run_script(cache, '--dry-run', path=ok_docker_path)
    assert dry_valid.returncode == 0, dry_valid.stderr
    assert 'WARNING: evidence pin target does not exist on disk: builds/does-not-exist' in dry_valid.stderr

    (cache / gc.PINS_FILE).unlink()
    dry_missing = run_script(cache, '--dry-run', path=ok_docker_path)
    assert dry_missing.returncode == 0, dry_missing.stderr
    assert f'evidence pin manifest: {cache / gc.PINS_FILE} (not found; no pins active)' in dry_missing.stderr


def test_utc_expiry_warning_grace_boundaries_and_max_ttl(cache, monkeypatch):
    # Fixed expires=2026-12-10 -> warning starts 2026-12-04 00:00:00Z,
    # grace runs 2026-12-11..2026-12-17 23:59:59Z, protection ends at 2026-12-18T00:00:00Z.
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Boundary test'},
    ])
    # Max TTL: 91 days ahead rejected; 90 days ahead accepted.
    with pytest.raises(gc.PinError, match='exceeds maximum TTL of 90 days'):
        gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 9, 10, 23, 59, 59, tzinfo=dt.timezone.utc))
    m_90 = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 9, 11, 0, 0, 0, tzinfo=dt.timezone.utc))
    assert m_90.pins[0].status == 'active' and m_90.pins[0].protecting

    # (a) Just before and just after start of 7-day pre-expiry warning window.
    m_before_warn = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 3, 23, 59, 59, tzinfo=dt.timezone.utc))
    assert m_before_warn.pins[0].status == 'active' and m_before_warn.pins[0].protecting
    lines_before = []
    gc.report_pins(m_before_warn, emit=lines_before.append)
    assert not any('WARNING:' in line for line in lines_before)

    m_warn_start = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 4, 0, 0, 0, tzinfo=dt.timezone.utc))
    assert m_warn_start.pins[0].status == 'expiring_soon' and m_warn_start.pins[0].protecting
    lines_warn = []
    gc.report_pins(m_warn_start, emit=lines_warn.append)
    assert any('WARNING: evidence pin [expiring_soon, 6d until expiry]' in line for line in lines_warn)

    # (b) Last second of expires date vs midnight UTC start of 7-day grace window.
    m_exp_last = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 10, 23, 59, 59, tzinfo=dt.timezone.utc))
    assert m_exp_last.pins[0].status == 'expiring_soon' and m_exp_last.pins[0].protecting

    m_grace_start = gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 11, 0, 0, 0, tzinfo=dt.timezone.utc))
    assert m_grace_start.pins[0].status == 'grace' and m_grace_start.pins[0].protecting
    assert m_grace_start.pins[0].protection_ends_utc == '2026-12-18T00:00:00Z'
    assert m_grace_start.pins[0].protected_through_utc == '2026-12-17T23:59:59Z'

    # (c) Last second of 7th grace day (23:59:59Z still protected) vs next second (00:00:00Z unprotected).
    t_grace_last = dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc)
    t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)
    backdate(cache / 'builds/idle', age=t_grace_last.timestamp() - 30 * 86400)

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()

    assert gc.collect(cache, args, now_utc=t_grace_last) == 0
    assert (cache / 'builds/idle').exists()  # still protected at 2026-12-17T23:59:59Z

    assert gc.collect(cache, args, now_utc=t_expired) == 0
    assert not (cache / 'builds/idle').exists()  # unprotected at 2026-12-18T00:00:00Z


def test_utc_expiry_ignores_asia_shanghai_local_date_rollover(cache):
    # I4: under TZ=Asia/Shanghai (UTC+8), 2026-12-17T20:17:00Z is 2026-12-18 04:17:00+08:00 local time.
    # Local date has already crossed past grace end (12-18), but UTC is still 12-17 -> MUST remain protected!
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'UTC+8 timezone test'},
    ])
    probe = f"""
import datetime as dt, importlib.machinery, importlib.util, sys
from pathlib import Path

loader = importlib.machinery.SourceFileLoader('cache_gc_tz', {str(SCRIPT)!r})
spec = importlib.util.spec_from_loader('cache_gc_tz', loader)
mod = importlib.util.module_from_spec(spec)
sys.modules['cache_gc_tz'] = mod
loader.exec_module(mod)

root = Path({str(cache)!r})
# 2026-12-10T20:17:00Z == 2026-12-11T04:17:00+08:00 local (still expiry day in UTC!)
t_exp_local_rollover = dt.datetime(2026, 12, 10, 20, 17, 0, tzinfo=dt.timezone.utc)
assert dt.datetime.fromtimestamp(t_exp_local_rollover.timestamp()).date() == dt.date(2026, 12, 11)
m1 = mod.load_pin_manifest(root, now_utc=t_exp_local_rollover)
assert m1.pins[0].status == 'expiring_soon' and m1.pins[0].protecting

# 2026-12-17T20:17:00Z == 2026-12-18T04:17:00+08:00 local (local past grace, UTC still grace day 7!)
t_grace_local_rollover = dt.datetime(2026, 12, 17, 20, 17, 0, tzinfo=dt.timezone.utc)
assert dt.datetime.fromtimestamp(t_grace_local_rollover.timestamp()).date() == dt.date(2026, 12, 18)
m2 = mod.load_pin_manifest(root, now_utc=t_grace_local_rollover)
assert m2.pins[0].status == 'grace' and m2.pins[0].protecting

# 2026-12-18T00:00:00Z == 2026-12-18T08:00:00+08:00 local (UTC protection ended!)
t_utc_end = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)
m3 = mod.load_pin_manifest(root, now_utc=t_utc_end)
assert m3.pins[0].status == 'expired' and not m3.pins[0].protecting
print('TZ_OK')
"""
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True, text=True, env={**os.environ, 'TZ': 'Asia/Shanghai'}, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert 'TZ_OK' in result.stdout


def test_mid_run_manifest_reread_honors_new_pin_and_aborts_on_corruption(tmp_path, monkeypatch):
    # N1 & N9: manifest is reread immediately before each deletion (without waiting 60s).
    # Case 1: a new pin is added after the 1st deletion -> 2nd candidate is kept!
    root1 = tmp_path / 'midrun_pin'
    make(root1 / 'builds/aaa/blob', size=4096)
    make(root1 / 'builds/bbb/blob', size=4096)
    backdate(root1 / 'builds/aaa')
    backdate(root1 / 'builds/bbb')
    future = (utc_today() + dt.timedelta(days=10)).isoformat()

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    real_remove = gc.remove

    def add_pin_after_first(path):
        real_remove(path)
        if path.name == 'aaa':
            write_pins(root1, [{'path': 'builds/bbb', 'owner': 'agy', 'expires': future, 'reason': 'Added mid-run'}])

    monkeypatch.setattr(gc, 'remove', add_pin_after_first)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root1, args) == 0
    assert not (root1 / 'builds/aaa').exists()
    assert (root1 / 'builds/bbb/blob').is_file()

    # Case 2: manifest becomes malformed after the 1st deletion -> stops with exit 2 and logs ABORTED!
    root2 = tmp_path / 'midrun_corrupt'
    make(root2 / 'builds/aaa/blob', size=4096)
    make(root2 / 'builds/bbb/blob', size=4096)
    backdate(root2 / 'builds/aaa')
    backdate(root2 / 'builds/bbb')

    def corrupt_after_first(path):
        real_remove(path)
        if path.name == 'aaa':
            (root2 / gc.PINS_FILE).write_text('{corrupt mid-run', encoding='utf-8')

    monkeypatch.setattr(gc, 'remove', corrupt_after_first)
    assert gc.collect(root2, args) == 2
    assert not (root2 / 'builds/aaa').exists()
    assert (root2 / 'builds/bbb/blob').is_file()
    log_lines = (root2 / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=1/2' in log_lines[0]
    assert 'deleted_allocated=' in log_lines[0]


def test_no_manifest_docker_failure_skips_placement_cleanup_and_bad_manifest_stops_placement_cleanup(cache, tmp_path):
    # NIT 5 & NIT 8: run cache-gc WITH placement cleanup enabled (no --no-placement-prune).
    sentinel = tmp_path / 'gh_invoked'
    bin_dir = tmp_path / 'bin_sentinel'
    bin_dir.mkdir()
    (bin_dir / 'gh').write_text(f'#!/bin/sh\ntouch {str(sentinel)!r}\necho \'{{"data":{{"repository":{{"pullRequests":{{"pageInfo":{{"hasNextPage":false}},"nodes":[]}}}}}}}}\'\n')
    (bin_dir / 'gh').chmod(0o755)
    (bin_dir / 'docker').write_text('#!/bin/sh\nexit 1\n')
    (bin_dir / 'docker').chmod(0o755)
    env_fail_docker = {**os.environ, 'PATH': f'{bin_dir}:{os.environ["PATH"]}'}

    # NIT 5: with NO manifest and Docker failing at startup, placement cleanup is skipped.
    res_docker = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune'],
        capture_output=True, text=True, env=env_fail_docker, timeout=120,
    )
    assert res_docker.returncode == 2
    assert not sentinel.exists()
    assert (cache / 'builds/idle').exists()

    # NIT 8: with working Docker, placement cleanup ON, and a BAD manifest, placement cleanup is skipped.
    (bin_dir / 'docker').write_text('#!/bin/sh\ncase "$1" in ps) ;; esac\n')
    (bin_dir / 'docker').chmod(0o755)
    (cache / gc.PINS_FILE).write_text('{bad manifest', encoding='utf-8')
    res_bad = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cache), '--no-docker-prune'],
        capture_output=True, text=True, env=env_fail_docker, timeout=120,
    )
    assert res_bad.returncode == 2
    assert 'invalid evidence pin manifest' in res_bad.stderr
    assert not sentinel.exists()
    assert (cache / 'builds/idle').exists()


def test_expired_pin_skips_symlink_resolution_while_grace_enforces_it(cache, tmp_path, monkeypatch, capsys):
    # Review #292 I1: repointed/broken escaping symlinks on an old pin MUST still fail closed
    # during the 7-day grace window, and MUST NOT halt GC once fully expired past grace.
    outside = tmp_path / 'outside'
    outside.mkdir()
    (cache / 'builds/repointed').symlink_to(outside)
    (cache / 'builds/broken_escape').symlink_to(outside / 'missing_target')
    (cache / 'builds/top_loop').symlink_to(cache / 'builds')
    write_pins(cache, [
        {'path': 'builds/repointed', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Repointed old link'},
        {'path': 'builds/broken_escape', 'owner': 'claude', 'expires': '2026-12-10', 'reason': 'Broken old link'},
        {'path': 'builds/top_loop', 'owner': 'codex', 'expires': '2026-12-10', 'reason': 'Loop to builds/'},
    ])
    t_grace_last = dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc)
    t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)
    backdate(cache / 'builds/idle', age=t_grace_last.timestamp() - 30 * 86400)

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()

    # Inside grace window (last second): escaping symlink MUST fail closed with exit 2.
    assert gc.collect(cache, args, now_utc=t_grace_last) == 2
    assert (cache / 'builds/idle').exists()
    captured = capsys.readouterr()
    assert 'escapes builds/ via symlink' in captured.err
    assert 'ABORTED exit=2' in (cache / 'cache-gc.log').read_text(encoding='utf-8')

    # Past grace window (next second): expired pins skip symlink resolution, ask operator to remove them,
    # and normal cleanup proceeds.
    assert gc.check_pins(cache, now_utc=t_expired) == 0
    check_out = capsys.readouterr().out
    assert 'please remove expired entry from evidence-pins.json' in check_out

    assert gc.collect(cache, args, now_utc=t_expired) == 0
    run_err = capsys.readouterr().err
    assert 'please remove expired entry from evidence-pins.json' in run_err
    assert not (cache / 'builds/idle').exists()

    # Syntax errors on expired pins MUST still fail closed even past grace.
    write_pins(cache, [
        {'path': 'builds/../escape', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Bad expired syntax'},
    ])
    with pytest.raises(gc.PinError, match='traversal segments'):
        gc.load_pin_manifest(cache, now_utc=t_expired)


def test_expired_vs_grace_escaping_symlink_under_asia_shanghai_both_scripts(cache, tmp_path):
    # Review #292 I1 under TZ=Asia/Shanghai (UTC+8) for BOTH cache-gc and prune-placement-inputs.
    outside = tmp_path / 'outside'
    outside.mkdir()
    store = cache / 'builds/placement-inputs'
    store.mkdir(parents=True)
    pub = store / ('a' * 40)
    pub.mkdir()
    (pub / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': 'a' * 40, 'files': {}}))
    (store / 'repointed').symlink_to(outside)
    (store / 'broken_escape').symlink_to(outside / 'missing')
    write_pins(cache, [
        {'path': 'builds/placement-inputs/repointed', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Repointed link'},
        {'path': 'builds/placement-inputs/broken_escape', 'owner': 'claude', 'expires': '2026-12-10', 'reason': 'Broken link'},
    ])
    prune_script = ROOT / 'scripts/dev/prune-placement-inputs'
    probe = f"""
import datetime as dt, importlib.machinery, importlib.util, os, sys
from pathlib import Path

def load(name, path):
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    loader.exec_module(mod)
    return mod

gc_mod = load('cache_gc_r3_tz', {str(SCRIPT)!r})
prune_mod = load('prune_r3_tz', {str(prune_script)!r})
root = Path({str(cache)!r})

# 2026-12-17T20:17:00Z == 2026-12-18 04:17+08 local -> STILL grace day 7 in UTC!
t_grace = dt.datetime(2026, 12, 17, 20, 17, 0, tzinfo=dt.timezone.utc)
assert dt.datetime.fromtimestamp(t_grace.timestamp()).date() == dt.date(2026, 12, 18)

# 2026-12-18T00:00:00Z == 2026-12-18 08:00+08 local -> EXPIRED in UTC!
t_expired = dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc)

# Fake Docker/PRs/proc for both modules.
gc_mod.docker_mounts = lambda: []
gc_mod.process_paths = lambda r, ignore_own_cmdline=False: ([], 0)
gc_mod.held_lock_inodes = lambda: set()
prune_mod.open_pr_commits = lambda repository=prune_mod.REPOSITORY: {{}}
prune_mod.GC.docker_mounts = lambda: []
prune_mod.GC.process_paths = lambda r, ignore_own_cmdline=False: ([], 0)
prune_mod.GC.held_lock_inodes = lambda: set()

gc_args = type('Args', (), {{'days': 7.0, 'dry_run': False, 'no_docker_prune': True}})()
prune_args = type('Args', (), {{'delete': True, 'keep_newest': 0, 'verbose': True}})()

# Grace window under UTC+8: BOTH cache-gc and prune-placement-inputs MUST fail closed exit 2.
assert gc_mod.collect(root, gc_args, now_utc=t_grace) == 2
assert prune_mod.run(root, prune_args, now_utc=t_grace) == 2
assert (root / 'builds/idle').exists()
assert (root / 'builds/placement-inputs' / ('a' * 40)).is_dir()

# Past grace window under UTC+8: BOTH succeed (exit 0) and clean up unpinned idle/unreferenced dirs.
for dirpath, dirs, files in os.walk(root / 'builds/idle'):
    for name in dirs + files:
        os.utime(Path(dirpath) / name, (t_expired.timestamp() - 30 * 86400,) * 2, follow_symlinks=False)
os.utime(root / 'builds/idle', (t_expired.timestamp() - 30 * 86400,) * 2, follow_symlinks=False)

assert gc_mod.collect(root, gc_args, now_utc=t_expired) == 0
assert not (root / 'builds/idle').exists()
assert prune_mod.run(root, prune_args, now_utc=t_expired) == 0
assert not (root / 'builds/placement-inputs' / ('a' * 40)).exists()
print('BOTH_SCRIPTS_TZ_OK')
"""
    result = subprocess.run(
        [sys.executable, '-c', probe],
        capture_output=True, text=True, env={**os.environ, 'TZ': 'Asia/Shanghai'}, timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert 'BOTH_SCRIPTS_TZ_OK' in result.stdout


def test_manifest_in_root_symlink_and_toctou_fifo_swap_never_hangs(cache, tmp_path, monkeypatch):
    # Review #292 NIT 2: single shared non-blocking manifest reader supports allowed in-root symlinks,
    # rejects escaping symlinks, and never hangs if the manifest is swapped with a FIFO or symlink before open.
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    in_root_dir = cache / 'pin-store'
    in_root_dir.mkdir()
    real_manifest = in_root_dir / 'current.json'
    real_manifest.write_text(json.dumps({
        'schema': 1,
        'pins': [{'path': 'builds/idle', 'owner': 'agy', 'expires': future, 'reason': 'In-root symlink manifest'}],
    }), encoding='utf-8')
    pins_path = cache / gc.PINS_FILE
    pins_path.symlink_to('pin-store/current.json')

    # (a) Allowed in-root symlink works in cache-gc, --check-pins, and direct load_pin_manifest.
    env_path = fake_docker(tmp_path, [])
    check = subprocess.run(
        [sys.executable, str(SCRIPT), '--check-pins', '--root', str(cache)],
        capture_output=True, text=True, env={**os.environ, 'PATH': env_path}, timeout=30,
    )
    assert check.returncode == 0, check.stderr
    assert 'evidence pin [active]: builds/idle' in check.stdout
    run = run_script(cache, path=env_path)
    assert run.returncode == 0, run.stderr
    assert (cache / 'builds/idle').exists()

    # (b) Escaping symlink still fails closed with exit 2.
    outside = tmp_path / 'outside_manifest.json'
    outside.write_text(json.dumps({'schema': 1, 'pins': []}), encoding='utf-8')
    pins_path.unlink()
    pins_path.symlink_to(outside)
    escaped = run_script(cache, path=env_path)
    assert escaped.returncode == 2
    assert 'symlink escapes cache root' in escaped.stderr

    # (c) TOCTOU swap to a FIFO right before os.open() fails closed immediately (no hang!).
    pins_path.unlink()
    pins_path.write_text(json.dumps({'schema': 1, 'pins': []}), encoding='utf-8')
    real_open = os.open
    swapped = {'done': False}

    def swap_to_fifo_on_open(path, flags, *args, **kwargs):
        if not swapped['done'] and Path(path) == gc.real(pins_path):
            swapped['done'] = True
            pins_path.unlink()
            os.mkfifo(pins_path)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', swap_to_fifo_on_open)
    gc.real.cache_clear()
    with pytest.raises(gc.PinError, match='must be a regular file'):
        gc.load_pin_manifest(cache)
    assert swapped['done']

    # (d) TOCTOU swap to an escaping symlink right before os.open() is rejected by O_NOFOLLOW (ELOOP).
    pins_path.unlink()
    pins_path.write_text(json.dumps({'schema': 1, 'pins': []}), encoding='utf-8')
    swapped_link = {'done': False}

    def swap_to_symlink_on_open(path, flags, *args, **kwargs):
        if not swapped_link['done'] and Path(path) == gc.real(pins_path):
            swapped_link['done'] = True
            pins_path.unlink()
            pins_path.symlink_to(outside)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', swap_to_symlink_on_open)
    gc.real.cache_clear()
    with pytest.raises(gc.PinError, match='cannot open evidence-pins.json'):
        gc.load_pin_manifest(cache)
    assert swapped_link['done']


def test_mid_run_abort_preserves_error_count_and_prints_kept_entries(tmp_path, monkeypatch, capsys):
    # Review #292 NIT 1 & NIT 3: shared abort_run logs errors=N and prints already-collected kept lines.
    root = tmp_path / 'midrun_abort_errors'
    make(root / 'builds/aaa_pinned/blob', size=4096)
    make(root / 'builds/bbb_fail/blob', size=4096)
    make(root / 'builds/ccc_later/blob', size=4096)
    for name in ('aaa_pinned', 'bbb_fail', 'ccc_later'):
        backdate(root / 'builds' / name)
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(root, [
        {'path': 'builds/aaa_pinned', 'owner': 'agy', 'expires': future, 'reason': 'Pinned before abort'},
    ])

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    def fail_then_corrupt(path):
        if path.name == 'bbb_fail':
            (root / gc.PINS_FILE).write_text('{corrupt after oserror', encoding='utf-8')
            raise OSError('simulated delete failure')
        raise AssertionError(f'unexpected delete of {path}')

    monkeypatch.setattr(gc, 'remove', fail_then_corrupt)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root, args) == 2
    out = capsys.readouterr().out
    assert 'kept     build' in out and 'Pinned before abort' in out
    assert 'ABORTED exit=2' in out and 'errors=1' in out
    log_lines = (root / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and 'deleted=0/2' in log_lines[0] and 'errors=1' in log_lines[0]
    assert (root / 'builds/ccc_later/blob').is_file()


@pytest.mark.parametrize('bad_date', [
    '2026-12-05\n',
    '٢٠٢٦-١٢-٠٥',
])
def test_pin_date_regex_rejects_trailing_newline_and_unicode_digits_with_format_error(cache, bad_date):
    # Review #292 NIT 4: fullmatch ASCII date regex rejects trailing newline & non-ASCII digits
    # with the exact "must be YYYY-MM-DD" format error message.
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': bad_date, 'reason': 'Strict date regex'},
    ])
    with pytest.raises(gc.PinError, match='must be YYYY-MM-DD'):
        gc.load_pin_manifest(cache, now_utc=dt.datetime(2026, 12, 1, 0, 0, 0, tzinfo=dt.timezone.utc))


def test_permission_error_and_eio_across_all_pin_commands_and_mid_run_reread(cache, tmp_path, monkeypatch, capsys):
    # Review #310 I1 + #2724: PermissionError (0o000 dir) and EIO on pin target stat fail closed
    # with exit 2 naming the pin across cache-gc, --check-pins, and mid-run reread (never treated as missing).
    import errno
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': future, 'reason': 'EIO target stat'},
    ])
    orig_stat = os.stat
    target_real = gc.real(cache / 'builds/idle')

    def fail_eio(path, *args, **kwargs):
        if Path(path) == target_real:
            raise OSError(errno.EIO, 'Input/output error', str(path))
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', fail_eio)
    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.check_pins(cache) == 2
    assert "pins[0].path cannot stat 'builds/idle'" in capsys.readouterr().err
    assert gc.collect(cache, args) == 2
    monkeypatch.setattr(os, 'stat', orig_stat)
    assert (cache / 'builds/idle').exists()
    log_lines = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1
    assert 'ABORTED exit=2' in log_lines[0] and "pins[0].path cannot stat 'builds/idle'" in log_lines[0]

    # (b) Mid-run reread OSError (EIO) after deleting 1st candidate keeps 2nd and logs deleted & kept counts.
    root_mid = tmp_path / 'midrun_eio'
    make(root_mid / 'builds/aaa_kept/blob', size=4096)
    make(root_mid / 'builds/bbb_first/blob', size=4096)
    make(root_mid / 'builds/ccc_second/blob', size=4096)
    for name in ('aaa_kept', 'bbb_first', 'ccc_second'):
        backdate(root_mid / 'builds' / name)
    write_pins(root_mid, [
        {'path': 'builds/aaa_kept', 'owner': 'agy', 'expires': future, 'reason': 'Kept before mid-run EIO'},
    ])
    kept_real = gc.real(root_mid / 'builds/aaa_kept')
    reread_state = {'trigger_eio': False}
    real_remove = gc.remove

    def trigger_eio_after_first(path):
        real_remove(path)
        if path.name == 'bbb_first':
            reread_state['trigger_eio'] = True

    def fail_midrun_eio(path, *args, **kwargs):
        if reread_state['trigger_eio'] and Path(path) == kept_real:
            raise OSError(errno.EIO, 'Simulated mid-run EIO', str(path))
        return orig_stat(path, *args, **kwargs)

    monkeypatch.setattr(gc, 'remove', trigger_eio_after_first)
    monkeypatch.setattr(os, 'stat', fail_midrun_eio)
    assert gc.collect(root_mid, args) == 2
    monkeypatch.setattr(os, 'stat', orig_stat)
    monkeypatch.setattr(gc, 'remove', real_remove)
    mid_out = capsys.readouterr().out
    assert 'kept     build' in mid_out and 'Kept before mid-run EIO' in mid_out
    assert not (root_mid / 'builds/bbb_first').exists()
    assert (root_mid / 'builds/ccc_second/blob').is_file()
    mid_log = (root_mid / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(mid_log) == 1
    assert 'ABORTED exit=2' in mid_log[0] and 'deleted=1/2' in mid_log[0] and 'kept=1' in mid_log[0] and 'errors=0' in mid_log[0]

    # (c) Real 0o000 unsearchable parent directory via real cache-gc and --check-pins subprocesses (when non-root).
    if os.geteuid() != 0:
        locked = cache / 'builds/locked_dir'
        (locked / 'secret').mkdir(parents=True)
        holder = cache / 'builds/holder_locked'
        holder.mkdir(parents=True)
        (holder / 'link').symlink_to('../locked_dir/secret')
        write_pins(cache, [
            {'path': 'builds/holder_locked/link', 'owner': 'agy', 'expires': future, 'reason': '000 dir target'},
        ])
        (cache / 'cache-gc.log').unlink()
        env_path = fake_docker(tmp_path, [])
        locked.chmod(0o000)
        try:
            chk = subprocess.run(
                [sys.executable, str(SCRIPT), '--check-pins', '--root', str(cache)],
                capture_output=True, text=True, env={**os.environ, 'PATH': env_path}, timeout=30,
            )
            res = run_script(cache, path=env_path)
        finally:
            locked.chmod(0o755)
        assert chk.returncode == 2
        assert "pins[0].path cannot stat 'builds/holder_locked/link'" in chk.stderr
        assert 'Traceback' not in chk.stderr
        assert res.returncode == 2
        assert "pins[0].path cannot stat 'builds/holder_locked/link'" in res.stderr
        assert 'Traceback' not in res.stderr
        assert (cache / 'builds/idle').exists()
        sub_log = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
        assert len(sub_log) == 1 and 'ABORTED exit=2' in sub_log[0]


def test_explicit_today_and_utc_midnight_single_clock_boundaries(cache):
    # Review #310 NIT 1 + #2724: explicit today= and single UTC clock keep manifest.now_utc.date(),
    # status, days_left, and grace day counters consistent across every midnight UTC transition.
    write_pins(cache, [
        {'path': 'builds/idle', 'owner': 'agy', 'expires': '2026-12-10', 'reason': 'Single clock test'},
    ])
    # Explicit today= path (now_utc omitted AND mismatched now_utc overridden cleanly).
    for explicit_day, expected_status, expected_snippet in [
        (dt.date(2026, 12, 9), 'expiring_soon', 'expiring_soon, 1d until expiry'),
        (dt.date(2026, 12, 10), 'expiring_soon', 'expiring_soon, 0d until expiry'),
        (dt.date(2026, 12, 11), 'grace', 'grace, day 1/7'),
        (dt.date(2026, 12, 17), 'grace', 'grace, day 7/7'),
        (dt.date(2026, 12, 18), 'expired', 'expired evidence pin (not protecting)'),
    ]:
        manifest = gc.load_pin_manifest(cache, today=explicit_day)
        assert manifest.now_utc.date() == explicit_day
        assert manifest.pins[0].status == expected_status
        lines = []
        gc.report_pins(manifest, emit=lines.append)
        assert any(expected_snippet in line for line in lines), (explicit_day, lines)

    # Just before and after midnight UTC transitions via single now_utc clock.
    for instant, expected_status, expected_snippet in [
        (dt.datetime(2026, 12, 9, 23, 59, 59, tzinfo=dt.timezone.utc), 'expiring_soon', 'expiring_soon, 1d until expiry'),
        (dt.datetime(2026, 12, 10, 0, 0, 0, tzinfo=dt.timezone.utc), 'expiring_soon', 'expiring_soon, 0d until expiry'),
        (dt.datetime(2026, 12, 10, 23, 59, 59, tzinfo=dt.timezone.utc), 'expiring_soon', 'expiring_soon, 0d until expiry'),
        (dt.datetime(2026, 12, 11, 0, 0, 0, tzinfo=dt.timezone.utc), 'grace', 'grace, day 1/7'),
        (dt.datetime(2026, 12, 17, 23, 59, 59, tzinfo=dt.timezone.utc), 'grace', 'grace, day 7/7'),
        (dt.datetime(2026, 12, 18, 0, 0, 0, tzinfo=dt.timezone.utc), 'expired', 'expired evidence pin (not protecting)'),
    ]:
        manifest = gc.load_pin_manifest(cache, now_utc=instant)
        assert manifest.now_utc.date() == instant.date()
        assert manifest.pins[0].status == expected_status
        lines = []
        gc.report_pins(manifest, emit=lines.append)
        assert any(expected_snippet in line for line in lines), (instant, lines)


def test_cpu_gate_cleanup_blocks_symlink_traversal_and_cleans_normal_scratch(tmp_path):
    # Item #101: refuse symlink traversal on builds/X, builds/X/head, builds/X/base,
    # and cpu-gate scratch entries while continuing to clean normal non-symlink scratch.
    root = tmp_path / 'cache'
    outside = tmp_path / 'outside'

    # 1. builds/X as a symlink pointing outside (both old and fresh link mtimes).
    outside_build_old = outside / 'build_x_old'
    for rel in ('head/tmp/a', 'head/target-cpu-gate/b', 'head/target-cpu-gate-release/c',
                'base/tmp/d', 'base/target-cpu-gate/e', 'keep.txt'):
        make(outside_build_old / rel)
    backdate(outside_build_old)

    outside_build_fresh = outside / 'build_x_fresh'
    for rel in ('head/tmp/a', 'base/target-cpu-gate/b'):
        make(outside_build_fresh / rel)
    backdate(outside_build_fresh)

    (root / 'builds').mkdir(parents=True)
    link_old = root / 'builds/link_task_old'
    link_old.symlink_to(outside_build_old)
    touch(link_old, OLD)
    link_fresh = root / 'builds/link_task_fresh'
    link_fresh.symlink_to(outside_build_fresh)

    # 2. builds/X/head as a symlink pointing outside.
    outside_head = outside / 'head_target'
    for rel in ('tmp/a', 'target-cpu-gate/b', 'target-cpu-gate-release/c'):
        make(outside_head / rel)
    backdate(outside_head)
    make(root / 'builds/head_link_task/STATUS.md', age=NOW)
    head_link = root / 'builds/head_link_task/head'
    head_link.symlink_to(outside_head)
    touch(head_link, OLD)

    # 3. builds/X/base as a symlink pointing outside.
    outside_base = outside / 'base_target'
    for rel in ('tmp/a', 'target-cpu-gate/b', 'target-cpu-gate-release/c'):
        make(outside_base / rel)
    backdate(outside_base)
    make(root / 'builds/base_link_task/STATUS.md', age=NOW)
    base_link = root / 'builds/base_link_task/base'
    base_link.symlink_to(outside_base)
    touch(base_link, OLD)

    # 4. Symlinks nested inside head/base (target-cpu-gate*, tmp) + one normal sibling tmp dir.
    outside_scratch_1 = outside / 'scratch_target_1'
    outside_scratch_2 = outside / 'scratch_target_2'
    outside_scratch_3 = outside / 'scratch_target_3'
    make(outside_scratch_1 / 'keep1')
    make(outside_scratch_2 / 'keep2')
    make(outside_scratch_3 / 'keep3')
    for ext in (outside_scratch_1, outside_scratch_2, outside_scratch_3):
        backdate(ext)

    make(root / 'builds/scratch_link_task/STATUS.md', age=NOW)
    (root / 'builds/scratch_link_task/head').mkdir(parents=True)
    (root / 'builds/scratch_link_task/base').mkdir(parents=True)
    s1 = root / 'builds/scratch_link_task/head/target-cpu-gate'
    s2 = root / 'builds/scratch_link_task/head/target-cpu-gate-release'
    s3 = root / 'builds/scratch_link_task/base/tmp'
    s1.symlink_to(outside_scratch_1)
    s2.symlink_to(outside_scratch_2)
    s3.symlink_to(outside_scratch_3)
    for link in (s1, s2, s3):
        touch(link, OLD)
    # Normal non-symlink cpu-gate scratch beside those symlinks MUST still be cleaned up.
    make(root / 'builds/scratch_link_task/head/tmp/real_old')
    backdate(root / 'builds/scratch_link_task/head/tmp')

    # 5. Normal real cpu-gate scratch dirs (one containing a nested symlink pointing outside).
    outside_nested = outside / 'nested_inside_real_scratch'
    make(outside_nested / 'precious')
    backdate(outside_nested)
    make(root / 'builds/normal_task/STATUS.md', age=NOW)
    make(root / 'builds/normal_task/head/target-cpu-gate/debug/a.rlib')
    (root / 'builds/normal_task/head/target-cpu-gate/nested_link').symlink_to(outside_nested)
    make(root / 'builds/normal_task/base/target-cpu-gate-release/release/b.rlib')
    backdate(root / 'builds/normal_task/head')
    backdate(root / 'builds/normal_task/base')

    # 6. Idle real build dir containing symlinks at head and base/target-cpu-gate pointing outside:
    # the idle build dir is removed, while both external symlink targets remain untouched.
    outside_idle_head = outside / 'idle_head_target'
    outside_idle_scratch = outside / 'idle_scratch_target'
    make(outside_idle_head / 'tmp/precious')
    make(outside_idle_scratch / 'precious')
    backdate(outside_idle_head)
    backdate(outside_idle_scratch)
    (root / 'builds/idle_with_links/base').mkdir(parents=True)
    (root / 'builds/idle_with_links/head').symlink_to(outside_idle_head)
    (root / 'builds/idle_with_links/base/target-cpu-gate').symlink_to(outside_idle_scratch)
    backdate(root / 'builds/idle_with_links')

    # Plan must select ONLY the normal non-symlink scratch dirs and the idle real build dir.
    selected, kept = chosen(root)
    assert selected == {
        'builds/scratch_link_task/head/tmp',
        'builds/normal_task/head/target-cpu-gate',
        'builds/normal_task/base/target-cpu-gate-release',
        'builds/idle_with_links',
    }
    assert kept == {}

    # Run the real cache-gc script end to end.
    result = run_script(root, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert 'skipping symlink' in result.stderr

    # Every outside directory and file MUST be untouched.
    for expected_file in (
        outside_build_old / 'head/tmp/a',
        outside_build_old / 'head/target-cpu-gate/b',
        outside_build_old / 'head/target-cpu-gate-release/c',
        outside_build_old / 'base/tmp/d',
        outside_build_old / 'base/target-cpu-gate/e',
        outside_build_old / 'keep.txt',
        outside_build_fresh / 'head/tmp/a',
        outside_build_fresh / 'base/target-cpu-gate/b',
        outside_head / 'tmp/a',
        outside_head / 'target-cpu-gate/b',
        outside_head / 'target-cpu-gate-release/c',
        outside_base / 'tmp/a',
        outside_base / 'target-cpu-gate/b',
        outside_base / 'target-cpu-gate-release/c',
        outside_scratch_1 / 'keep1',
        outside_scratch_2 / 'keep2',
        outside_scratch_3 / 'keep3',
        outside_nested / 'precious',
        outside_idle_head / 'tmp/precious',
        outside_idle_scratch / 'precious',
    ):
        assert expected_file.is_file(), f'outside file was touched: {expected_file}'

    # Symlinks themselves are skipped safely (never followed or deleted).
    for link in (link_old, link_fresh, head_link, base_link, s1, s2, s3):
        assert link.is_symlink(), f'symlink was unexpectedly removed: {link}'

    # Normal non-symlink cpu-gate scratch dirs and idle real build dir were cleaned up.
    assert not (root / 'builds/scratch_link_task/head/tmp').exists()
    assert not (root / 'builds/normal_task/head/target-cpu-gate').exists()
    assert not (root / 'builds/normal_task/base/target-cpu-gate-release').exists()
    assert not (root / 'builds/idle_with_links').exists()
    assert (root / 'builds/scratch_link_task/STATUS.md').is_file()
    assert (root / 'builds/normal_task/STATUS.md').is_file()


def test_top_level_symlink_builds_and_wip_run_never_traversed_or_pruned(tmp_path):
    root = tmp_path / 'cache'
    root.mkdir()
    outside_builds = tmp_path / 'outside_builds'
    outside_wip = tmp_path / 'outside_wip'

    make(outside_builds / 'idle/blob')
    make(outside_builds / 'active/STATUS.md', age=NOW)
    make(outside_builds / 'active/head/tmp/blob')
    backdate(outside_builds / 'idle')
    backdate(outside_builds / 'active/head')

    make(outside_wip / 'slot/serve-x/bin/cuteafd')
    (outside_wip / 'empty_parent/empty_child').mkdir(parents=True)
    backdate(outside_wip)

    (root / 'builds').symlink_to(outside_builds)
    (root / 'wip-run').symlink_to(outside_wip)

    assert gc.candidates(root) == []
    assert gc.prune_empty(root / 'wip-run', NOW) == 0

    result = run_script(root, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert 'skipping symlink directory' in result.stderr
    assert (outside_builds / 'idle/blob').is_file()
    assert (outside_builds / 'active/head/tmp/blob').is_file()
    assert (outside_wip / 'slot/serve-x/bin/cuteafd').is_file()
    assert (outside_wip / 'empty_parent/empty_child').is_dir()
    assert (root / 'builds').is_symlink() and (root / 'wip-run').is_symlink()


def test_wip_run_symlink_entry_and_symlink_layout_child_never_traversed(tmp_path):
    root = tmp_path / 'cache'
    outside_slot = tmp_path / 'outside_wip_slot'
    outside_bin = tmp_path / 'outside_bin'

    make(outside_slot / 'serve-ext/bin/cuteafd')
    (outside_slot / 'empty_dir').mkdir(parents=True)
    backdate(outside_slot)
    make(outside_bin / 'binary')
    backdate(outside_bin)

    (root / 'wip-run').mkdir(parents=True)
    linked_slot = root / 'wip-run/linked_slot'
    linked_slot.symlink_to(outside_slot)
    touch(linked_slot, OLD)

    # A directory whose bin/ child is a symlink outside must not be treated as a WIP layout.
    fake_layout = root / 'wip-run/fake_layout'
    fake_layout.mkdir()
    (fake_layout / 'bin').symlink_to(outside_bin)
    backdate(fake_layout)

    # Real idle WIP layout still gets cleaned up and its emptied parent pruned.
    make(root / 'wip-run/real_slot/serve-old/bin/cuteafd')
    backdate(root / 'wip-run/real_slot')

    result = run_script(root, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert (outside_slot / 'serve-ext/bin/cuteafd').is_file()
    assert (outside_slot / 'empty_dir').is_dir()
    assert (outside_bin / 'binary').is_file()
    assert linked_slot.is_symlink()
    assert (fake_layout / 'bin').is_symlink()
    assert not (root / 'wip-run/real_slot').exists()


def test_mid_run_toctou_symlink_swap_and_remove_containment_refuse_escape(tmp_path, monkeypatch, capsys):
    # Defense-in-depth: even if builds/X/head or a scratch dir is swapped to a symlink
    # AFTER plan() chose it and BEFORE collect() removes it, containment blocks removal.
    import shutil

    root = tmp_path / 'cache'
    outside = tmp_path / 'outside_toctou'
    make(outside / 'tmp/precious')
    make(outside / 'target-cpu-gate/precious')
    backdate(outside)

    make(root / 'builds/aaa_first/blob')
    backdate(root / 'builds/aaa_first')
    make(root / 'builds/bbb_task/STATUS.md', age=NOW)
    make(root / 'builds/bbb_task/head/tmp/old')
    make(root / 'builds/bbb_task/base/target-cpu-gate/old')
    backdate(root / 'builds/bbb_task/head')
    backdate(root / 'builds/bbb_task/base')

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_remove = gc.remove
    removed_paths = []

    def swap_after_first(path):
        removed_paths.append(path)
        real_remove(path)
        if path.name == 'aaa_first':
            shutil.rmtree(root / 'builds/bbb_task/head')
            (root / 'builds/bbb_task/head').symlink_to(outside)
            shutil.rmtree(root / 'builds/bbb_task/base/target-cpu-gate')
            (root / 'builds/bbb_task/base/target-cpu-gate').symlink_to(outside / 'target-cpu-gate')

    monkeypatch.setattr(gc, 'remove', swap_after_first)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root, args) == 0
    out = capsys.readouterr().out
    assert removed_paths == [root / 'builds/aaa_first']
    assert 'refusing symlink traversal' in out
    assert 'refusing symlink target' in out
    assert (outside / 'tmp/precious').is_file()
    assert (outside / 'target-cpu-gate/precious').is_file()

    # Direct remove(..., root=root) also enforces containment and refuses symlink/outside targets.
    monkeypatch.setattr(gc, 'remove', real_remove)
    make(root / 'builds/compiler-cache/keep')
    for forbidden in (
        root / 'builds/bbb_task/head/tmp',
        root / 'builds/bbb_task/base/target-cpu-gate',
        outside / 'tmp',
        root / 'builds',
        root / 'builds/compiler-cache',
    ):
        with pytest.raises(PermissionError):
            gc.remove(forbidden, root=root)
    assert (outside / 'tmp/precious').is_file()
    assert (outside / 'target-cpu-gate/precious').is_file()
    assert (root / 'builds/compiler-cache/keep').is_file()


def test_post_validation_toctou_swap_inside_remove_blocked_by_dir_fd(tmp_path, monkeypatch, capsys):
    # Review #494 I1: symlink replacement AFTER _containment_error() validation passes
    # (on ancestor head, on target-cpu-gate itself, and on a nested subdir during removal)
    # is rejected atomically by O_NOFOLLOW + dir_fd without touching external targets or leaking fds.
    import shutil

    root = tmp_path / 'cache'
    outside = tmp_path / 'outside_post_val'
    make(outside / 'tmp/precious')
    make(outside / 'target-cpu-gate/precious')
    make(outside / 'sub/precious')
    backdate(outside)

    make(root / 'builds/task_head_swap/STATUS.md', age=NOW)
    make(root / 'builds/task_head_swap/head/tmp/old')
    backdate(root / 'builds/task_head_swap/head')

    make(root / 'builds/task_target_swap/STATUS.md', age=NOW)
    make(root / 'builds/task_target_swap/base/target-cpu-gate/old')
    backdate(root / 'builds/task_target_swap/base')

    make(root / 'builds/task_subdir_swap/STATUS.md', age=NOW)
    make(root / 'builds/task_subdir_swap/head/target-cpu-gate-release/sub/old')
    backdate(root / 'builds/task_subdir_swap/head')

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_open = os.open
    swapped = {'head': False, 'target': False, 'sub': False}

    def swap_on_dir_fd_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and (flags & os.O_NOFOLLOW):
            if path == 'head' and not swapped['head']:
                parent_path = Path(os.readlink(f'/proc/self/fd/{dir_fd}'))
                if parent_path == gc.real(root / 'builds/task_head_swap'):
                    swapped['head'] = True
                    shutil.rmtree(root / 'builds/task_head_swap/head')
                    (root / 'builds/task_head_swap/head').symlink_to(outside)
            elif path == 'target-cpu-gate' and not swapped['target']:
                parent_path = Path(os.readlink(f'/proc/self/fd/{dir_fd}'))
                if parent_path == gc.real(root / 'builds/task_target_swap/base'):
                    swapped['target'] = True
                    shutil.rmtree(root / 'builds/task_target_swap/base/target-cpu-gate')
                    (root / 'builds/task_target_swap/base/target-cpu-gate').symlink_to(outside / 'target-cpu-gate')
            elif path == 'sub' and not swapped['sub']:
                parent_path = Path(os.readlink(f'/proc/self/fd/{dir_fd}'))
                if parent_path == gc.real(root / 'builds/task_subdir_swap/head/target-cpu-gate-release'):
                    swapped['sub'] = True
                    shutil.rmtree(root / 'builds/task_subdir_swap/head/target-cpu-gate-release/sub')
                    (root / 'builds/task_subdir_swap/head/target-cpu-gate-release/sub').symlink_to(outside / 'sub')
        return real_open(path, flags, *args, **kwargs)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(os, 'open', swap_on_dir_fd_open)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(os, 'open', real_open)
    fds_after = len(os.listdir('/proc/self/fd'))

    err = capsys.readouterr().err
    assert swapped == {'head': True, 'target': True, 'sub': True}
    assert rc == 1
    assert 'refusing symlink' in err
    assert (outside / 'tmp/precious').is_file()
    assert (outside / 'target-cpu-gate/precious').is_file()
    assert (outside / 'sub/precious').is_file()
    assert fds_after == fds_before


def test_prune_empty_toctou_symlink_swap_on_wip_run_and_child_blocked_by_dir_fd(tmp_path, monkeypatch):
    # Review #494 I2: replacing wip-run or a child dir with a symlink right before opening
    # is rejected atomically by O_NOFOLLOW + dir_fd; outside empty dirs stay untouched.
    import shutil

    # (a) wip-run itself replaced by symlink right before O_NOFOLLOW open in both collect() and prune_empty().
    root_a = tmp_path / 'cache_a'
    outside_wip = tmp_path / 'outside_wip_empty'
    (outside_wip / 'old_parent/old_child').mkdir(parents=True)
    backdate(outside_wip)
    (root_a / 'wip-run').mkdir(parents=True)
    backdate(root_a / 'wip-run')

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_open = os.open
    swapped_top = {'done': False}

    def swap_wip_run_on_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and (flags & os.O_NOFOLLOW) and path == 'wip-run' and not swapped_top['done']:
            swapped_top['done'] = True
            shutil.rmtree(root_a / 'wip-run')
            (root_a / 'wip-run').symlink_to(outside_wip)
        return real_open(path, flags, *args, **kwargs)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(os, 'open', swap_wip_run_on_open)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    assert gc.collect(root_a, args) == 0
    monkeypatch.setattr(os, 'open', real_open)
    assert swapped_top['done']
    assert (outside_wip / 'old_parent/old_child').is_dir()
    assert (root_a / 'wip-run').is_symlink()

    # Direct prune_empty() with root= also refuses the symlinked wip-run without adopting its target.
    assert gc.prune_empty(root_a / 'wip-run', NOW, root=root_a) == 0
    assert (outside_wip / 'old_parent/old_child').is_dir()

    # (b) Child directory under wip-run swapped to symlink between lstat() and O_NOFOLLOW open().
    root_b = tmp_path / 'cache_b'
    outside_child = tmp_path / 'outside_child_empty'
    (outside_child / 'empty_nested').mkdir(parents=True)
    backdate(outside_child)
    (root_b / 'wip-run/slot_swap/nested').mkdir(parents=True)
    (root_b / 'wip-run/slot_real/empty_real').mkdir(parents=True)
    backdate(root_b / 'wip-run')

    swapped_child = {'done': False}

    def swap_child_on_open(path, flags, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and (flags & os.O_NOFOLLOW) and path == 'slot_swap' and not swapped_child['done']:
            swapped_child['done'] = True
            shutil.rmtree(root_b / 'wip-run/slot_swap')
            (root_b / 'wip-run/slot_swap').symlink_to(outside_child)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, 'open', swap_child_on_open)
    removed = gc.prune_empty(root_b / 'wip-run', NOW, root=root_b)
    monkeypatch.setattr(os, 'open', real_open)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert swapped_child['done']
    assert removed == 2  # empty_real and slot_real
    assert not (root_b / 'wip-run/slot_real').exists()
    assert (root_b / 'wip-run/slot_swap').is_symlink()
    assert (outside_child / 'empty_nested').is_dir()
    assert fds_after == fds_before


def test_prune_empty_refuses_refreshed_dir_and_replaced_inode_and_binds_emptied_to_inode(tmp_path, monkeypatch):
    # Review #502 I1: prune_empty rechecks post-recursion mtime and named entry inode identity
    # while child_fd is open, and binds emptied allowance to exact parent (st_dev, st_ino).
    root = tmp_path / 'cache'
    (root / 'wip-run/refreshed_slot').mkdir(parents=True)
    (root / 'wip-run/replaced_slot').mkdir(parents=True)
    (root / 'wip-run/emptied_replaced_slot').mkdir(parents=True)
    backdate(root / 'wip-run')

    orig_emptied_stat = (root / 'wip-run/emptied_replaced_slot').lstat()
    orig_emptied_inode = (orig_emptied_stat.st_dev, orig_emptied_stat.st_ino)
    # Replace emptied_replaced_slot with a fresh empty directory at the same name (new inode).
    (root / 'wip-run/emptied_replaced_slot').rename(tmp_path / 'old_emptied_slot')
    (root / 'wip-run/emptied_replaced_slot').mkdir()

    real_listdir = os.listdir
    hooks = {'refreshed': False, 'replaced': False}

    def hook_listdir(fd_or_path):
        result = real_listdir(fd_or_path)
        if isinstance(fd_or_path, int):
            target = Path(os.readlink(f'/proc/self/fd/{fd_or_path}'))
            if target == gc.real(root / 'wip-run/refreshed_slot') and not hooks['refreshed']:
                hooks['refreshed'] = True
                touch(root / 'wip-run/refreshed_slot', NOW)
            elif target == gc.real(root / 'wip-run/replaced_slot') and not hooks['replaced']:
                hooks['replaced'] = True
                (root / 'wip-run/replaced_slot').rename(tmp_path / 'old_replaced_slot')
                (root / 'wip-run/replaced_slot').mkdir()
        return result

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(os, 'listdir', hook_listdir)
    removed = gc.prune_empty(root / 'wip-run', NOW - 7 * 86400, root=root, emptied_inodes={orig_emptied_inode})
    monkeypatch.setattr(os, 'listdir', real_listdir)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert hooks == {'refreshed': True, 'replaced': True}
    assert removed == 0
    assert (root / 'wip-run/refreshed_slot').is_dir()
    assert (root / 'wip-run/replaced_slot').is_dir()
    assert (root / 'wip-run/emptied_replaced_slot').is_dir()
    assert fds_after == fds_before


def test_search_only_0300_ancestor_and_owned_unreadable_dir_removal(tmp_path, monkeypatch):
    # Review #502 I2: non-enumerated ancestors open with O_PATH (search-only, works on 0300),
    # and owned unreadable directories (0000/0300) are repaired descriptor-bound via O_PATH + /proc/self/fd.
    if os.geteuid() == 0:
        pytest.skip('root bypasses 0300/0000 mode checks')

    root = tmp_path / 'cache'
    make(root / 'builds/task_0300/STATUS.md', age=NOW)
    make(root / 'builds/task_0300/head/tmp/old_blob')
    backdate(root / 'builds/task_0300/head')

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    head_dir = root / 'builds/task_0300/head'
    head_dir.chmod(0o300)
    fds_before = len(os.listdir('/proc/self/fd'))
    try:
        args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
        assert gc.collect(root, args) == 0
        assert not (head_dir / 'tmp').exists()
        assert (root / 'builds/task_0300/STATUS.md').is_file()
    finally:
        head_dir.chmod(0o755)

    # Owned 0000 target containing a 0300 subdir is repaired and removed descriptor-bound.
    unreadable = root / 'builds/owned_0000'
    make(unreadable / 'sub_0300/leaf')
    (unreadable / 'sub_0300').chmod(0o300)
    unreadable.chmod(0o000)
    try:
        gc.remove(unreadable, root=root)
        assert not unreadable.exists()
    finally:
        if unreadable.exists():
            unreadable.chmod(0o755)
            if (unreadable / 'sub_0300').exists():
                (unreadable / 'sub_0300').chmod(0o755)
    assert len(os.listdir('/proc/self/fd')) == fds_before


def test_collect_candidate_replaced_with_new_real_dir_refuses_final_rmdir(tmp_path, monkeypatch, capsys):
    # Review #502 I3: collect() opens target_fd before scan_fd/protection and refuses final rmdir()
    # when the directory name is replaced by a different real directory (new inode) before removal completes.
    root = tmp_path / 'cache'
    make(root / 'builds/task_swap_real/STATUS.md', age=NOW)
    make(root / 'builds/task_swap_real/head/tmp/old_blob')
    backdate(root / 'builds/task_swap_real/head')

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_clear = gc._clear_dir_fd
    swapped = {'done': False}

    def clear_then_replace(dir_fd, me):
        real_clear(dir_fd, me)
        if not swapped['done']:
            swapped['done'] = True
            (root / 'builds/task_swap_real/head/tmp').rename(tmp_path / 'detached_old_tmp')
            make(root / 'builds/task_swap_real/head/tmp/fresh_launcher_file', age=NOW)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_clear_dir_fd', clear_then_replace)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(gc, '_clear_dir_fd', real_clear)
    fds_after = len(os.listdir('/proc/self/fd'))

    err = capsys.readouterr().err
    assert swapped['done']
    assert rc == 1
    assert 'entry replaced during removal' in err
    assert (root / 'builds/task_swap_real/head/tmp/fresh_launcher_file').is_file()
    assert fds_after == fds_before


def test_collect_root_replaced_mid_run_aborts_fail_closed(tmp_path, monkeypatch, capsys):
    # Review #502 I4: if root is renamed/replaced during collection, collect() fails closed with
    # exit 2 instead of reading a replacement manifest and deleting pinned evidence from the original root.
    root = tmp_path / 'cache'
    replacement = tmp_path / 'replacement_cache'
    replacement.mkdir()

    make(root / 'builds/aaa_first/blob')
    make(root / 'builds/bbb_pinned/blob')
    backdate(root / 'builds/aaa_first')
    backdate(root / 'builds/bbb_pinned')
    future = (utc_today() + dt.timedelta(days=10)).isoformat()
    write_pins(root, [
        {'path': 'builds/bbb_pinned', 'owner': 'agy', 'expires': future, 'reason': 'Pinned in original root'},
    ])
    # Also make a second unpinned candidate so the loop reaches a reread after aaa_first.
    make(root / 'builds/ccc_after_swap/blob')
    backdate(root / 'builds/ccc_after_swap')

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    real_remove_opened = gc._remove_opened_entry
    moved_root = tmp_path / 'moved_original_cache'
    swapped = {'done': False}

    def swap_root_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first' and not swapped['done']:
            swapped['done'] = True
            root.rename(moved_root)
            replacement.rename(root)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', swap_root_after_first)
    args = type('Args', (), {'days': 7.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
    fds_after = len(os.listdir('/proc/self/fd'))

    err = capsys.readouterr().err
    assert swapped['done']
    assert rc == 2
    assert 'cache root was replaced or moved during run' in err
    assert not (moved_root / 'builds/aaa_first').exists()
    assert (moved_root / 'builds/bbb_pinned/blob').is_file()
    assert (moved_root / 'builds/ccc_after_swap/blob').is_file()
    assert fds_after == fds_before


def test_default_days_is_one_day_24h(tmp_path):
    """cache-gc defaults to 1.0 day (24h retention): deletes >24h idle dirs and keeps <24h dirs."""
    assert gc.DEFAULT_DAYS == 1.0
    help_run = subprocess.run([sys.executable, str(SCRIPT), '--help'], capture_output=True, text=True, timeout=30)
    assert help_run.returncode == 0
    assert 'default 1' in help_run.stdout

    root = tmp_path / 'cache'
    old_36h = NOW - 1.5 * 86400
    fresh_12h = NOW - 0.5 * 86400
    make(root / 'builds/idle-36h/target/a.rlib', age=old_36h)
    backdate(root / 'builds/idle-36h', age=old_36h)
    make(root / 'builds/recent-12h/target/b.rlib', age=fresh_12h)
    backdate(root / 'builds/recent-12h', age=fresh_12h)

    result = run_script(root, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert not (root / 'builds/idle-36h').exists()
    assert (root / 'builds/recent-12h/target/b.rlib').is_file()
    log_lines = (root / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(log_lines) == 1 and 'days=1 ' in log_lines[0] and 'deleted 1/1' in log_lines[0]


def test_cpu_gate_scratch_globs_mode_and_overflow_targets_and_skips_symlinks(tmp_path):
    """cache-gc globs target-cpu-gate-* (kache, plain, release, overflow) plus tmp & legacy target-cpu-gate."""
    root = tmp_path / 'cache'
    outside = tmp_path / 'outside'
    make(outside / 'precious')
    backdate(outside)

    old_36h = NOW - 1.5 * 86400
    fresh_12h = NOW - 0.5 * 86400
    make(root / 'builds/active/STATUS.md', age=NOW)
    make(root / 'builds/active/head/logs/pytest.log', age=old_36h)
    backdate(root / 'builds/active/head/logs', age=old_36h)
    make(root / 'builds/active/head/.target-cpu-gate-kache.lock', age=old_36h, size=0)

    expected_pruned = (
        'builds/active/head/tmp',
        'builds/active/head/target-cpu-gate',
        'builds/active/head/target-cpu-gate-kache',
        'builds/active/head/target-cpu-gate-plain',
        'builds/active/head/target-cpu-gate-kache-deadbeef1234',
        'builds/active/head/target-cpu-gate-release-kache',
        'builds/active/base/target-cpu-gate-plain',
        'builds/active/base/target-cpu-gate-release-plain-cafebabe5678',
    )
    for rel in expected_pruned:
        make(root / rel / 'debug/a.rlib', age=old_36h)
        backdate(root / rel, age=old_36h)

    # Fresh (<24h) target-cpu-gate-kache variant and non-matching dir name must stay.
    make(root / 'builds/active/base/target-cpu-gate-kache/debug/fresh.rlib', age=fresh_12h)
    backdate(root / 'builds/active/base/target-cpu-gate-kache', age=fresh_12h)
    make(root / 'builds/active/head/target-cpu-gate2/debug/other.rlib', age=old_36h)
    backdate(root / 'builds/active/head/target-cpu-gate2', age=old_36h)

    # Symlink matching target-cpu-gate-* must be skipped without touching outside target.
    sym = root / 'builds/active/head/target-cpu-gate-kache-sym'
    sym.symlink_to(outside)
    touch(sym, old_36h)

    selected, kept = chosen(root)
    assert selected == set(expected_pruned)
    assert kept == {}

    result = run_script(root, path=fake_docker(tmp_path, []))
    assert result.returncode == 0, result.stderr
    assert 'skipping symlink directory' in result.stderr
    for rel in expected_pruned:
        assert not (root / rel).exists(), f'expected pruned: {rel}'
    assert (root / 'builds/active/STATUS.md').is_file()
    assert (root / 'builds/active/head/logs/pytest.log').is_file()
    assert (root / 'builds/active/head/.target-cpu-gate-kache.lock').is_file()
    assert (root / 'builds/active/base/target-cpu-gate-kache/debug/fresh.rlib').is_file()
    assert (root / 'builds/active/head/target-cpu-gate2/debug/other.rlib').is_file()
    assert sym.is_symlink() and (outside / 'precious').is_file()


def _spawn_flock_holder(lock_specs, ready_path):
    """Spawn a subprocess holding flocks specified as [(path, 'EX'|'SH'), ...] until killed."""
    payload = [(str(p), mode) for p, mode in lock_specs]
    proc = subprocess.Popen(
        [sys.executable, '-c',
         'import fcntl, json, os, pathlib, sys, time\n'
         'fds = []\n'
         'for path, mode in json.loads(sys.argv[1]):\n'
         '    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)\n'
         '    op = (fcntl.LOCK_EX if mode == "EX" else fcntl.LOCK_SH) | fcntl.LOCK_NB\n'
         '    fcntl.flock(fd, op)\n'
         '    fds.append(fd)\n'
         'pathlib.Path(sys.argv[2]).write_text("ready")\n'
         'time.sleep(60)\n',
         json.dumps(payload), str(ready_path)],
    )
    deadline = time.monotonic() + 10
    while not ready_path.exists():
        assert time.monotonic() < deadline and proc.poll() is None
        time.sleep(0.02)
    return proc


def test_nested_cpu_gate_target_flock_protects_dry_run_and_live_and_holds_through_deletion(tmp_path, monkeypatch):
    """cache-gc coordinates with cpu-gate sibling .<target>.lock across dry-run, live check, and full rmtree."""
    root = tmp_path / 'cache'
    old_36h = NOW - 1.5 * 86400
    make(root / 'builds/active/STATUS.md', age=NOW)

    locked_primary = root / 'builds/active/head/target-cpu-gate-kache'
    unlocked_primary = root / 'builds/active/head/target-cpu-gate-plain'
    locked_overflow = root / 'builds/active/head/target-cpu-gate-kache-live11112222'
    locked_legacy = root / 'builds/active/head/target-cpu-gate'
    for d in (locked_primary, unlocked_primary, locked_overflow, locked_legacy):
        make(d / 'debug/a.rlib', age=old_36h)
        backdate(d, age=old_36h)

    head = root / 'builds/active/head'
    locks = [
        (head / '.target-cpu-gate-kache.lock', 'EX'),
        (head / '.target-cpu-gate-kache-live11112222.lock', 'EX'),
        (head / '.target-cpu-gate.lock', 'EX'),
    ]
    unlocked_lock = head / '.target-cpu-gate-plain.lock'
    make(unlocked_lock, age=old_36h, size=0)
    for lp, _ in locks:
        make(lp, age=old_36h, size=0)

    holder = _spawn_flock_holder(locks, tmp_path / 'locks-ready')
    try:
        # 1. Even with empty held_inodes (stale /proc/locks snapshot), plan() skips all 3 locked targets.
        selected, kept = chosen(root, gc.Environment(held_inodes=set()))
        assert selected == {'builds/active/head/target-cpu-gate-plain'}
        for rel in ('builds/active/head/target-cpu-gate-kache',
                    'builds/active/head/target-cpu-gate-kache-live11112222',
                    'builds/active/head/target-cpu-gate'):
            assert rel in kept and 'locked by active cpu-gate' in kept[rel]

        # 2. Subprocess --dry-run reports locked targets as kept (never would delete) and leaves everything intact.
        env_path = fake_docker(tmp_path, [])
        dry = run_script(root, '--dry-run', path=env_path)
        assert dry.returncode == 0, dry.stderr
        would_delete_lines = [line for line in dry.stdout.splitlines() if line.startswith('would delete ')]
        assert len(would_delete_lines) == 1 and would_delete_lines[0].endswith(f' {unlocked_primary}')
        for locked_dir in (locked_primary, locked_overflow, locked_legacy):
            assert not any(line.endswith(f' {locked_dir}') for line in would_delete_lines)
            assert any(f'{locked_dir}: locked by active cpu-gate' in line
                       for line in dry.stdout.splitlines())

        # 3. Live cache-gc deletes ONLY unlocked_primary, preserves all 3 locked dirs and keeps sibling .lock file.
        live = run_script(root, path=env_path)
        assert live.returncode == 0, live.stderr
        assert not unlocked_primary.exists()
        assert unlocked_lock.is_file()  # primary sibling lock file is never unlinked on nested delete
        assert (locked_primary / 'debug/a.rlib').is_file()
        assert (locked_overflow / 'debug/a.rlib').is_file()
        assert (locked_legacy / 'debug/a.rlib').is_file()
    finally:
        holder.kill()
        holder.wait(timeout=5)

    # 4. Once unlocked, cache-gc MUST hold LOCK_EX on sibling .<target>.lock across the entire deletion,
    #    leave the 0-byte .lock file in place, release the lock afterward, and leak zero fds.
    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    observed_locked_during_delete = {}
    real_remove_opened = gc._remove_opened_entry

    def check_lock_held_during_remove(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        lock_file = head / f'.{name}.lock'
        probe_fd = os.open(lock_file, os.O_RDONLY | os.O_CLOEXEC)
        try:
            try:
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                observed_locked_during_delete[name] = False
            except BlockingIOError:
                observed_locked_during_delete[name] = True
        finally:
            os.close(probe_fd)
        return real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', check_lock_held_during_remove)
    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert rc == 0
    assert observed_locked_during_delete == {
        'target-cpu-gate-kache': True,
        'target-cpu-gate-kache-live11112222': True,
        'target-cpu-gate': True,
    }
    assert not locked_primary.exists()
    assert not locked_overflow.exists()
    assert not locked_legacy.exists()
    for lp, _ in locks:
        assert lp.is_file()  # sibling .lock files are preserved on nested delete to avoid flock unlink-races
        fd = os.open(lp, os.O_RDONLY | os.O_CLOEXEC)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # lock released cleanly
        finally:
            os.close(fd)
    assert fds_after == fds_before


def test_cache_gc_rechecks_flock_and_mtime_after_locking_on_race(tmp_path, monkeypatch, capsys):
    """If a target is locked or refreshed+released between plan() and collect() deletion, collect() keeps it."""
    old_36h = NOW - 1.5 * 86400

    # Case A: target becomes locked AFTER plan() chose it -> collect() gets BlockingIOError and keeps it.
    root_a = tmp_path / 'race_locked'
    make(root_a / 'builds/aaa_first/blob', age=old_36h)
    backdate(root_a / 'builds/aaa_first', age=old_36h)
    make(root_a / 'builds/bbb_active/STATUS.md', age=NOW)
    target_a = root_a / 'builds/bbb_active/head/target-cpu-gate-kache'
    lock_a = root_a / 'builds/bbb_active/head/.target-cpu-gate-kache.lock'
    make(target_a / 'debug/a.rlib', age=old_36h)
    backdate(target_a, age=old_36h)
    make(lock_a, age=old_36h, size=0)

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    held_fd = {'fd': None}
    real_remove_opened = gc._remove_opened_entry

    def lock_target_a_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            fd = os.open(lock_a, os.O_RDWR | os.O_CLOEXEC)
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            held_fd['fd'] = fd

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', lock_target_a_after_first)
    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    try:
        assert gc.collect(root_a, args) == 0
    finally:
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
        if held_fd['fd'] is not None:
            os.close(held_fd['fd'])
    assert len(os.listdir('/proc/self/fd')) == fds_before
    assert not (root_a / 'builds/aaa_first').exists()
    assert (target_a / 'debug/a.rlib').is_file()
    assert 'locked by active cpu-gate (.target-cpu-gate-kache.lock)' in capsys.readouterr().out

    # Case B: retry locked, refreshed mtime, and released lock AFTER plan() -> post-lock scan_fd sees 'used again'.
    root_b = tmp_path / 'race_refreshed'
    make(root_b / 'builds/aaa_first/blob', age=old_36h)
    backdate(root_b / 'builds/aaa_first', age=old_36h)
    make(root_b / 'builds/bbb_active/STATUS.md', age=NOW)
    target_b = root_b / 'builds/bbb_active/head/target-cpu-gate-kache'
    lock_b = root_b / 'builds/bbb_active/head/.target-cpu-gate-kache.lock'
    make(target_b / 'debug/b.rlib', age=old_36h)
    backdate(target_b, age=old_36h)
    make(lock_b, age=old_36h, size=0)

    def refresh_and_unlock_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            fd = os.open(lock_b, os.O_RDWR | os.O_CLOEXEC)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                touch(target_b, time.time())
            finally:
                os.close(fd)

    fds_before_b = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', refresh_and_unlock_after_first)
    try:
        assert gc.collect(root_b, args) == 0
    finally:
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
    assert len(os.listdir('/proc/self/fd')) == fds_before_b
    assert not (root_b / 'builds/aaa_first').exists()
    assert (target_b / 'debug/b.rlib').is_file()
    assert 'used again' in capsys.readouterr().out


def test_parent_task_dir_and_tmp_respect_nested_cpu_gate_flocks(tmp_path, monkeypatch):
    """Whole parent builds/<task> and nested head/tmp both respect cpu-gate target, .tmp.lock, and .run-*.lock flocks."""
    root = tmp_path / 'cache'
    old_36h = NOW - 1.5 * 86400

    # Task 1: whole task is >24h old, with locked head/.target-cpu-gate-kache.lock.
    task_target_locked = root / 'builds/old-target-locked'
    make(task_target_locked / 'STATUS.md', age=old_36h)
    make(task_target_locked / 'head/target-cpu-gate-kache/debug/a.rlib', age=old_36h)
    make(task_target_locked / 'head/.target-cpu-gate-kache.lock', age=old_36h, size=0)
    backdate(task_target_locked, age=old_36h)

    # Task 2: whole task is >24h old, with shared LOCK_SH on head/.tmp.lock (as held by live cpu-gate).
    task_tmp_sh = root / 'builds/old-tmp-sh'
    make(task_tmp_sh / 'head/tmp/run-live/data', age=old_36h)
    make(task_tmp_sh / 'head/.tmp.lock', age=old_36h, size=0)
    backdate(task_tmp_sh, age=old_36h)

    # Task 3: active task with >24h old head/tmp holding an active head/tmp/.run-live.lock.
    task_run_locked = root / 'builds/active-run-locked'
    make(task_run_locked / 'STATUS.md', age=NOW)
    make(task_run_locked / 'head/tmp/run-live/data', age=old_36h)
    make(task_run_locked / 'head/tmp/.run-live.lock', age=old_36h, size=0)
    backdate(task_run_locked / 'head', age=old_36h)

    # Task 4: whole task is >24h old with primary target and NO pre-existing .lock file -> must still delete cleanly!
    task_no_lock = root / 'builds/old-no-lock'
    make(task_no_lock / 'head/target-cpu-gate-kache/debug/z.rlib', age=old_36h)
    backdate(task_no_lock, age=old_36h)

    locks = [
        (task_target_locked / 'head/.target-cpu-gate-kache.lock', 'EX'),
        (task_tmp_sh / 'head/.tmp.lock', 'SH'),
        (task_run_locked / 'head/tmp/.run-live.lock', 'EX'),
    ]
    holder = _spawn_flock_holder(locks, tmp_path / 'parent-locks-ready')
    try:
        # Even with empty held_inodes, plan() keeps all 3 locked trees and selects only old-no-lock.
        selected, kept = chosen(root, gc.Environment(held_inodes=set()))
        assert selected == {'builds/old-no-lock'}
        assert 'locked by active cpu-gate' in kept['builds/old-target-locked']
        assert 'locked by active cpu-gate' in kept['builds/old-target-locked/head/target-cpu-gate-kache']
        assert 'locked by active cpu-gate' in kept['builds/old-tmp-sh']
        assert 'locked by active cpu-gate' in kept['builds/old-tmp-sh/head/tmp']
        assert 'locked by active cpu-gate' in kept['builds/active-run-locked/head/tmp']

        env_path = fake_docker(tmp_path, [])
        live = run_script(root, path=env_path)
        assert live.returncode == 0, live.stderr
        assert not task_no_lock.exists(), 'idle task without pre-existing .lock must still be deleted'
        assert (task_target_locked / 'head/target-cpu-gate-kache/debug/a.rlib').is_file()
        assert (task_tmp_sh / 'head/tmp/run-live/data').is_file()
        assert (task_run_locked / 'head/tmp/run-live/data').is_file()
    finally:
        holder.kill()
        holder.wait(timeout=5)

    # Once unlocked, whole parent task deletion holds the nested target flock across rmtree and leaks zero fds.
    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    observed_parent_lock = {}
    real_remove_opened = gc._remove_opened_entry

    def verify_parent_locks_held(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        if name == 'old-target-locked':
            fd = os.open(task_target_locked / 'head/.target-cpu-gate-kache.lock', os.O_RDONLY | os.O_CLOEXEC)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    observed_parent_lock[name] = False
                except BlockingIOError:
                    observed_parent_lock[name] = True
            finally:
                os.close(fd)
        return real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', verify_parent_locks_held)
    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    rc = gc.collect(root, args)
    monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert rc == 0
    assert observed_parent_lock == {'old-target-locked': True}
    assert not task_target_locked.exists()
    assert not task_tmp_sh.exists()
    assert not (task_run_locked / 'head/tmp').exists()
    assert (task_run_locked / 'STATUS.md').is_file()
    assert fds_after == fds_before


def test_task_level_cpu_gate_lock_protects_parent_build_and_reaps_expired_kept_entries(tmp_path, monkeypatch, capsys):
    """Task-level .cpu-gate.lock (LOCK_SH) protects parent builds/<task> across dry-run and live GC while
    allowing nested unlocked target GC; expired (>24h) unlocked --keep entries are still reclaimed cleanly."""
    root = tmp_path / 'cache'
    old_36h = NOW - 1.5 * 86400
    fresh_12h = NOW - 0.5 * 86400

    # 1. Task with ALL files >36h old, holding LOCK_SH on .cpu-gate.lock and LOCK_EX on kache target,
    #    with stale unlocked plain target (proves parent stays protected while nested unlocked target can still reap).
    task_locked = root / 'builds/task-sh-locked'
    make(task_locked / 'STATUS.md', age=old_36h)
    make(task_locked / 'head/target-cpu-gate-kache/debug/a.rlib', age=old_36h)
    make(task_locked / 'head/target-cpu-gate-plain/debug/b.rlib', age=old_36h)
    make(task_locked / 'head/.target-cpu-gate-kache.lock', age=old_36h, size=0)
    make(task_locked / 'head/.target-cpu-gate-plain.lock', age=old_36h, size=0)
    make(task_locked / '.cpu-gate.lock', age=old_36h, size=0)
    backdate(task_locked, age=old_36h)

    # 2. Active task containing expired (>36h) and fresh (<12h) unlocked --keep entries.
    active_kept = root / 'builds/active-kept'
    make(active_kept / 'STATUS.md', age=NOW)
    expired_kept_run = active_kept / 'head/tmp/run-oldkeep1111'
    make(expired_kept_run / 'debug.txt', age=old_36h)
    make(expired_kept_run / '.cpu-gate-kept', age=old_36h, size=0)
    make(active_kept / 'head/tmp/.run-oldkeep1111.lock', age=old_36h, size=0)
    make(active_kept / 'head/.tmp.lock', age=old_36h, size=0)
    backdate(active_kept / 'head/tmp', age=old_36h)

    expired_kept_overflow = active_kept / 'head/target-cpu-gate-kache-oldkeep2222'
    make(expired_kept_overflow / 'debug/o.rlib', age=old_36h)
    make(expired_kept_overflow / '.cpu-gate-kept', age=old_36h, size=0)
    make(active_kept / 'head/.target-cpu-gate-kache-oldkeep2222.lock', age=old_36h, size=0)
    backdate(expired_kept_overflow, age=old_36h)

    fresh_kept_overflow = active_kept / 'head/target-cpu-gate-plain-freshkeep33'
    make(fresh_kept_overflow / 'debug/f.rlib', age=fresh_12h)
    make(fresh_kept_overflow / '.cpu-gate-kept', age=fresh_12h, size=0)
    make(active_kept / 'head/.target-cpu-gate-plain-freshkeep33.lock', age=fresh_12h, size=0)
    backdate(fresh_kept_overflow, age=fresh_12h)

    # 3. Whole expired (>36h) task containing unlocked .cpu-gate.lock and --keep entries.
    idle_kept = root / 'builds/idle-kept'
    make(idle_kept / '.cpu-gate.lock', age=old_36h, size=0)
    make(idle_kept / 'head/tmp/run-wholekeep44/data', age=old_36h)
    make(idle_kept / 'head/tmp/run-wholekeep44/.cpu-gate-kept', age=old_36h, size=0)
    make(idle_kept / 'head/tmp/.run-wholekeep44.lock', age=old_36h, size=0)
    make(idle_kept / 'head/target-cpu-gate-kache-wholekeep55/debug/x.rlib', age=old_36h)
    make(idle_kept / 'head/target-cpu-gate-kache-wholekeep55/.cpu-gate-kept', age=old_36h, size=0)
    make(idle_kept / 'head/.target-cpu-gate-kache-wholekeep55.lock', age=old_36h, size=0)
    backdate(idle_kept, age=old_36h)

    holder = _spawn_flock_holder([
        (task_locked / '.cpu-gate.lock', 'SH'),
        (task_locked / 'head/.target-cpu-gate-kache.lock', 'EX'),
    ], tmp_path / 'task-lock-ready')
    try:
        # Even with stale/empty /proc/locks, plan() skips task-sh-locked and locked kache target,
        # while selecting stale unlocked plain target and expired unlocked --keep entries.
        selected, kept = chosen(root, gc.Environment(held_inodes=set()))
        assert selected == {
            'builds/task-sh-locked/head/target-cpu-gate-plain',
            'builds/active-kept/head/tmp',
            'builds/active-kept/head/target-cpu-gate-kache-oldkeep2222',
            'builds/idle-kept',
        }
        assert 'locked by active cpu-gate (.cpu-gate.lock)' in kept['builds/task-sh-locked']
        assert 'locked by active cpu-gate (.target-cpu-gate-kache.lock)' in kept[
            'builds/task-sh-locked/head/target-cpu-gate-kache'
        ]

        # Also verify collect(--dry-run) keeps task_locked via _probe_cpu_gate_locks even when /proc scans are empty.
        with monkeypatch.context() as mp:
            mp.setattr(gc, 'docker_mounts', lambda: [])
            mp.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
            mp.setattr(gc, 'held_lock_inodes', lambda: set())
            dry_args = type('Args', (), {'days': 1.0, 'dry_run': True, 'no_docker_prune': True})()
            assert gc.collect(root, dry_args) == 0
            dry_out = capsys.readouterr().out
            assert f'kept     build    {task_locked}: locked by active cpu-gate (.cpu-gate.lock)' in dry_out
            assert not any(line.startswith('would delete ') and line.endswith(f' {task_locked}')
                           for line in dry_out.splitlines())

        env_path = fake_docker(tmp_path, [])
        dry = run_script(root, '--dry-run', path=env_path)
        assert dry.returncode == 0, dry.stderr
        assert f'kept     build    {task_locked}:' in dry.stdout
        assert not any(line.startswith('would delete ') and line.endswith(f' {task_locked}')
                       for line in dry.stdout.splitlines())

        live = run_script(root, path=env_path)
        assert live.returncode == 0, live.stderr
        # Parent task and locked kache target survived; stale unlocked plain target and expired kept entries were reaped!
        assert (task_locked / 'STATUS.md').is_file()
        assert (task_locked / 'head/target-cpu-gate-kache/debug/a.rlib').is_file()
        assert not (task_locked / 'head/target-cpu-gate-plain').exists()
        assert not (active_kept / 'head/tmp').exists()
        assert not expired_kept_overflow.exists()
        assert (fresh_kept_overflow / 'debug/f.rlib').is_file()
        assert (fresh_kept_overflow / '.cpu-gate-kept').is_file()
        assert not idle_kept.exists()
    finally:
        holder.kill()
        holder.wait(timeout=5)

    # Backdate task_locked again (the earlier nested delete of target-cpu-gate-plain refreshed head/'s mtime).
    backdate(task_locked, age=old_36h)

    # Once .cpu-gate.lock is released, whole-task delete holds LOCK_EX on .cpu-gate.lock through deletion
    # AND keeps .cpu-gate.lock linked until all other children (STATUS.md, head/) are gone.
    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    observed = {}
    real_remove_opened = gc._remove_opened_entry
    real_unlink = os.unlink

    def inspect_during_remove(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        if name == 'task-sh-locked':
            probe_fd = os.open(task_locked / '.cpu-gate.lock', os.O_RDONLY | os.O_CLOEXEC)
            try:
                try:
                    fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    observed['task_lock_held'] = False
                except BlockingIOError:
                    observed['task_lock_held'] = True
            finally:
                os.close(probe_fd)
        return real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)

    def inspect_unlink_order(path, *args, **kwargs):
        dir_fd = kwargs.get('dir_fd')
        if dir_fd is not None and path == gc.CPU_GATE_TASK_LOCK:
            if Path(os.readlink(f'/proc/self/fd/{dir_fd}')) == gc.real(task_locked):
                observed['remaining_when_task_lock_unlinked'] = sorted(os.listdir(dir_fd))
        return real_unlink(path, *args, **kwargs)

    fds_before = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', inspect_during_remove)
    monkeypatch.setattr(os, 'unlink', inspect_unlink_order)
    args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
    try:
        rc = gc.collect(root, args)
    finally:
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
        monkeypatch.setattr(os, 'unlink', real_unlink)
    fds_after = len(os.listdir('/proc/self/fd'))

    assert rc == 0
    assert observed == {
        'task_lock_held': True,
        'remaining_when_task_lock_unlinked': [gc.CPU_GATE_TASK_LOCK],
    }
    assert not task_locked.exists()
    assert fds_after == fds_before

    # Mid-run race: task becomes LOCK_SH locked AFTER plan() and BEFORE collect() opens it -> skipped cleanly.
    race_root = tmp_path / 'midrun_task_lock'
    make(race_root / 'builds/aaa_first/blob', age=old_36h)
    backdate(race_root / 'builds/aaa_first', age=old_36h)
    race_task = race_root / 'builds/bbb_raced'
    make(race_task / 'head/target-cpu-gate-kache/debug/z.rlib', age=old_36h)
    make(race_task / '.cpu-gate.lock', age=old_36h, size=0)
    backdate(race_task, age=old_36h)

    held_fd = {'fd': None}

    def lock_task_after_first(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
        if name == 'aaa_first':
            fd = os.open(race_task / '.cpu-gate.lock', os.O_RDONLY | os.O_CLOEXEC)
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            held_fd['fd'] = fd

    fds_before_race = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_remove_opened_entry', lock_task_after_first)
    try:
        assert gc.collect(race_root, args) == 0
    finally:
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
        if held_fd['fd'] is not None:
            os.close(held_fd['fd'])
    assert len(os.listdir('/proc/self/fd')) == fds_before_race
    assert not (race_root / 'builds/aaa_first').exists()
    assert (race_task / 'head/target-cpu-gate-kache/debug/z.rlib').is_file()
    assert 'locked by active cpu-gate (.cpu-gate.lock)' in capsys.readouterr().out

    # Final-rmdir race: concurrent cpu-gate recreates .cpu-gate.lock in the microsecond after unlink and before rmdir.
    reused_root = tmp_path / 'reused_rmdir_race'
    reused_task = reused_root / 'builds/reused'
    make(reused_task / 'head/old.rlib', age=old_36h)
    make(reused_task / '.cpu-gate.lock', age=old_36h, size=0)
    backdate(reused_task, age=old_36h)

    real_clear = gc._clear_dir_fd
    injected = {'done': False}

    def recreate_lock_after_clear(dir_fd, me):
        real_clear(dir_fd, me)
        if not injected['done'] and Path(os.readlink(f'/proc/self/fd/{dir_fd}')) == gc.real(reused_task):
            injected['done'] = True
            new_fd = os.open(gc.CPU_GATE_TASK_LOCK, os.O_CREAT | os.O_WRONLY | os.O_CLOEXEC, 0o600, dir_fd=dir_fd)
            os.close(new_fd)

    fds_before_reused = len(os.listdir('/proc/self/fd'))
    monkeypatch.setattr(gc, '_clear_dir_fd', recreate_lock_after_clear)
    try:
        assert gc.collect(reused_root, args) == 0
    finally:
        monkeypatch.setattr(gc, '_clear_dir_fd', real_clear)
    assert len(os.listdir('/proc/self/fd')) == fds_before_reused
    assert injected['done']
    assert (reused_task / '.cpu-gate.lock').is_file()
    assert not (reused_task / 'head').exists()
    assert 'reused by active cpu-gate during deletion' in capsys.readouterr().out


def test_concurrent_cache_gc_delete_blocks_cpu_gate_until_task_dir_recreated(tmp_path, monkeypatch):
    """End-to-end concurrency: while cache-gc holds LOCK_EX on <task>/.cpu-gate.lock to delete an expired
    task dir, a real concurrent cpu-gate process blocks on LOCK_SH, detects the unlinked inode after
    deletion finishes, recreates <task>, and passes with zero errors."""
    import shutil
    import threading

    repo = tmp_path / 'repo'
    cache_root = tmp_path / 'caches'
    builds = cache_root / 'builds'
    for rel in ('scripts/dev/cpu-gate', 'scripts/dev/gate-requirements.txt', 'scripts/lib/cuteafd_paths.py',
                'scripts/lib/gate_privacy.py', 'scripts/hw/peerswarm_resource.py', 'scripts/build/compiler-cache.sh'):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, repo / rel)
    for stub in ('assert-build-filesystem.py', 'verify-sparkinfer-source.py'):
        p = repo / 'scripts/build' / stub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('')
    (repo / 'peerswarm.toml').write_text('')
    (repo / 'pytest.ini').write_text('[pytest]\n')

    task_dir = builds / 'race-task'
    old_36h = NOW - 1.5 * 86400
    stale_artifact = task_dir / 'head/target-cpu-gate-kache/debug/stale.rlib'
    make(stale_artifact, age=old_36h)
    make(task_dir / '.cpu-gate.lock', age=old_36h, size=0)
    backdate(task_dir, age=old_36h)

    coord = tmp_path / 'coord'
    coord.mkdir()
    probe = f'''
import pathlib
def test_ran_after_gc_delete():
    # Must NEVER execute until cache-gc finished deleting the stale task directory!
    assert not pathlib.Path({str(stale_artifact)!r}).exists()
    pathlib.Path({str(coord / "probe-ran")!r}).write_text("ok")
'''
    (repo / 'scripts/tests').mkdir(parents=True)
    (repo / 'scripts/tests/test_probe.py').write_text(probe)
    for d in ('home', 'state', 'cargo-home'):
        (tmp_path / d).mkdir()
    (cache_root / 'gate-venv').symlink_to(sys.prefix)
    fake_ps = tmp_path / 'peerswarm-fake'
    fake_ps.write_text('#!/bin/sh\n[ "$1" = --version ] && echo peerswarm fake && exit 0\nexit 1\n')
    fake_ps.chmod(0o755)
    git_env = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
               'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}
    for cmd in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'probe']):
        subprocess.run(['git', '-C', str(repo), *cmd], check=True, capture_output=True, env=git_env)

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    gc_locked = threading.Event()
    allow_delete = threading.Event()
    gc_result = {}
    real_remove_opened = gc._remove_opened_entry

    def pause_while_holding_task_lock(parent_fd, name, target_fd, target_stat, *, allow_symlink=False):
        if name == 'race-task':
            gc_locked.set()
            assert allow_delete.wait(timeout=30), 'timed out waiting for cpu-gate to block on task lock'
        return real_remove_opened(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)

    monkeypatch.setattr(gc, '_remove_opened_entry', pause_while_holding_task_lock)
    gc_args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()

    def run_gc():
        try:
            gc_result['rc'] = gc.collect(cache_root, gc_args)
        except BaseException as exc:
            gc_result['error'] = exc

    gc_thread = threading.Thread(target=run_gc)
    gc_thread.start()
    proc = None
    try:
        assert gc_locked.wait(timeout=10), 'cache-gc never acquired task lock on race-task'

        env = {
            'PATH': os.pathsep.join((os.environ['PATH'], '/usr/bin', '/bin', '/usr/sbin', '/sbin')),
            'HOME': str(tmp_path / 'home'),
            'CUTEAFD_CACHE_ROOT': str(cache_root),
            'CUTEAFD_BUILD_ROOT': str(builds),
            'CARGO_HOME': str(tmp_path / 'cargo-home'),
            'CUTEAFD_BUILD_CACHES': 'off',
            'PEERSWARM_BIN': str(fake_ps),
            'PEERSWARM_STATE_DIR': str(tmp_path / 'state'),
        }
        proc = subprocess.Popen(
            [sys.executable, str(repo / 'scripts/dev/cpu-gate'), '--task', 'race-task',
             '--jobs', '1', '--scripts', 'scripts/tests/test_probe.py'],
            env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

        # Deterministically observe cpu-gate holding an open fd on the old .cpu-gate.lock (blocked in flock LOCK_SH).
        expected_lock = str(gc.real(task_dir / '.cpu-gate.lock'))
        deadline = time.monotonic() + 30
        blocked_on_lock = False
        while time.monotonic() < deadline:
            assert proc.poll() is None, f'cpu-gate exited prematurely: {proc.communicate()}'
            try:
                for fd_entry in os.scandir(f'/proc/{proc.pid}/fd'):
                    try:
                        if os.readlink(fd_entry.path) == expected_lock:
                            blocked_on_lock = True
                            break
                    except OSError:
                        pass
            except OSError:
                pass
            if blocked_on_lock:
                break
            time.sleep(0.02)
        assert blocked_on_lock, 'cpu-gate did not open and wait on race-task/.cpu-gate.lock'
        assert not (coord / 'probe-ran').exists(), 'cpu-gate proceeded while cache-gc held LOCK_EX'

        # Release cache-gc to delete race-task completely and drop LOCK_EX.
        allow_delete.set()
        gc_thread.join(timeout=30)
        assert not gc_thread.is_alive()
        assert 'error' not in gc_result and gc_result.get('rc') == 0

        out, err = proc.communicate(timeout=60)
        assert proc.returncode == 0, f'cpu-gate failed after task-dir recreation:\n{out}\n{err}'
        assert (coord / 'probe-ran').read_text() == 'ok'
        assert not stale_artifact.exists()
        assert json.loads((task_dir / 'cpu-gate.json').read_text())['verdict'] == 'pass'
        assert (task_dir / '.cpu-gate.lock').is_file()
    finally:
        allow_delete.set()
        monkeypatch.setattr(gc, '_remove_opened_entry', real_remove_opened)
        gc_thread.join(timeout=10)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)


def test_flock_rdwr_open_ro_fallback_and_fail_closed_on_ebadf_eopnotsupp(tmp_path, monkeypatch, capsys):
    """cache-gc opens lock files O_RDWR (for Linux NFS LOCK_EX), falls back to O_RDONLY on EACCES/EROFS,
    preserves EISDIR non-regular detection, and fails closed with a protection reason on EBADF/EOPNOTSUPP/ENOSYS."""
    import errno as _errno

    assert (gc._LOCK_OPEN_FLAGS & os.O_RDWR) == os.O_RDWR
    assert (gc._LOCK_OPEN_FLAGS & os.O_NOFOLLOW) == os.O_NOFOLLOW

    old_36h = NOW - 1.5 * 86400

    # 1. Directory planted at a lock path returns 'non-regular lock file' under O_RDWR (EISDIR) in both probe and acquire.
    dir_root = tmp_path / 'dir_lock'
    make(dir_root / 'builds/active/STATUS.md', age=NOW)
    dir_target = dir_root / 'builds/active/head/target-cpu-gate-kache'
    make(dir_target / 'debug/a.rlib', age=old_36h)
    backdate(dir_target, age=old_36h)
    bad_lock_dir = dir_root / 'builds/active/head/.target-cpu-gate-kache.lock'
    bad_lock_dir.mkdir()
    backdate(bad_lock_dir, age=old_36h)

    selected_dir, kept_dir = chosen(dir_root, gc.Environment(held_inodes=set()))
    assert selected_dir == set()
    assert 'non-regular lock file' in kept_dir['builds/active/head/target-cpu-gate-kache']
    head_fd = os.open(dir_root / 'builds/active/head', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        fd, created, reason = gc._acquire_flock_at(head_fd, '.target-cpu-gate-kache.lock', create_if_missing=True)
        assert fd is None and created is None and 'non-regular lock file' in reason
    finally:
        os.close(head_fd)

    # 2. Simulated EBADF / EOPNOTSUPP / ENOSYS on fcntl.flock fails closed in plan(), --dry-run, and live collect().
    root = tmp_path / 'nfs_errs'
    task_whole = root / 'builds/whole-idle'
    make(task_whole / 'head/target-cpu-gate-kache/debug/a.rlib', age=old_36h)
    make(task_whole / '.cpu-gate.lock', age=old_36h, size=0)
    make(task_whole / 'head/.target-cpu-gate-kache.lock', age=old_36h, size=0)
    backdate(task_whole, age=old_36h)

    task_nested = root / 'builds/active-nested'
    make(task_nested / 'STATUS.md', age=NOW)
    nested_target = task_nested / 'head/target-cpu-gate-kache'
    make(nested_target / 'debug/b.rlib', age=old_36h)
    make(task_nested / 'head/.target-cpu-gate-kache.lock', age=old_36h, size=0)
    backdate(nested_target, age=old_36h)
    nested_tmp = task_nested / 'head/tmp'
    make(nested_tmp / 'run-old/data', age=old_36h)
    make(task_nested / 'head/.tmp.lock', age=old_36h, size=0)
    backdate(nested_tmp, age=old_36h)

    monkeypatch.setattr(gc, 'docker_mounts', lambda: [])
    monkeypatch.setattr(gc, 'process_paths', lambda r, ignore_own_cmdline=False: ([], 0))
    monkeypatch.setattr(gc, 'held_lock_inodes', lambda: set())

    for err_no in (_errno.EBADF, _errno.EOPNOTSUPP, _errno.ENOSYS):
        def fail_flock(fd, op, _err=err_no):
            raise OSError(_err, os.strerror(_err))

        # 2a. plan() and collect(--dry-run) fail closed via _probe_flock_at without crashing or leaking fds.
        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(fcntl, 'flock', fail_flock)
            selected, kept = chosen(root, gc.Environment(held_inodes=set()))
            assert selected == set()
            for rel in (
                'builds/whole-idle',
                'builds/active-nested/head/target-cpu-gate-kache',
                'builds/active-nested/head/tmp',
            ):
                assert rel in kept and 'cannot probe lock file' in kept[rel]

            dry_args = type('Args', (), {'days': 1.0, 'dry_run': True, 'no_docker_prune': True})()
            assert gc.collect(root, dry_args) == 0
        assert len(os.listdir('/proc/self/fd')) == fds_before
        dry_out = capsys.readouterr().out
        assert not any(line.startswith('would delete ') for line in dry_out.splitlines())
        assert 'would delete 0 ' in dry_out
        assert 'cannot probe lock file' in dry_out

        # 2b. Live collect() when plan() already chose candidates fails closed via _acquire_flock_at:
        #     zero deletions, zero crashes, zero fd leaks.
        fds_before = len(os.listdir('/proc/self/fd'))
        real_flock = fcntl.flock
        in_live_phase = {'active': False}
        real_open_cand = gc._open_candidate_fd

        def wrap_open_cand(*a, **k):
            in_live_phase['active'] = True
            try:
                return real_open_cand(*a, **k)
            finally:
                in_live_phase['active'] = False

        def fail_live_flock(fd, op, _err=err_no):
            if in_live_phase['active']:
                raise OSError(_err, os.strerror(_err))
            return real_flock(fd, op)

        with monkeypatch.context() as mp:
            mp.setattr(gc, '_open_candidate_fd', wrap_open_cand)
            mp.setattr(fcntl, 'flock', fail_live_flock)
            live_args = type('Args', (), {'days': 1.0, 'dry_run': False, 'no_docker_prune': True})()
            assert gc.collect(root, live_args) == 0
        assert len(os.listdir('/proc/self/fd')) == fds_before
        live_out = capsys.readouterr().out
        assert 'deleted 0/' in live_out
        assert 'cannot lock file' in live_out
        assert (task_whole / 'head/target-cpu-gate-kache/debug/a.rlib').is_file()
        assert (nested_target / 'debug/b.rlib').is_file()
        assert (nested_tmp / 'run-old/data').is_file()

    # 3. EACCES / EROFS fallback from O_RDWR to O_RDONLY:
    #    - on NFS where O_RDONLY + LOCK_EX raises EBADF -> fails closed cleanly in both probe and acquire;
    #    - on local FS where O_RDONLY + LOCK_EX works -> probes unlocked cleanly and still detects live locks.
    real_open = os.open
    real_flock = fcntl.flock
    for open_err in (_errno.EACCES, _errno.EROFS):
        ro_fds = set()

        accmode = os.O_RDONLY | os.O_WRONLY | os.O_RDWR

        def ro_fallback_open(path, flags, *args, **kwargs):
            if isinstance(path, str) and path.endswith('.lock') and (flags & accmode) == os.O_RDWR and not (flags & os.O_CREAT):
                raise OSError(open_err, os.strerror(open_err))
            fd = real_open(path, flags, *args, **kwargs)
            if isinstance(path, str) and path.endswith('.lock') and (flags & accmode) == os.O_RDONLY:
                ro_fds.add(fd)
            return fd

        def nfs_ebadf_on_ro(fd, op):
            if fd in ro_fds and (op & fcntl.LOCK_EX):
                raise OSError(_errno.EBADF, os.strerror(_errno.EBADF))
            return real_flock(fd, op)

        # 3a. NFS-like RO fallback -> EBADF -> fail closed in both _probe_flock_at and _acquire_flock_at.
        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(os, 'open', ro_fallback_open)
            mp.setattr(fcntl, 'flock', nfs_ebadf_on_ro)
            selected, kept = chosen(root, gc.Environment(held_inodes=set()))
            assert selected == set()
            assert 'cannot probe lock file' in kept['builds/whole-idle']
            assert 'cannot probe lock file' in kept['builds/active-nested/head/target-cpu-gate-kache']

            head_fd = real_open(task_nested / 'head', os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                fd, created, reason = gc._acquire_flock_at(head_fd, '.target-cpu-gate-kache.lock', create_if_missing=True)
                assert fd is None and created is None and 'cannot lock file' in reason
            finally:
                os.close(head_fd)
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert ro_fds  # proved O_RDONLY fallback actually executed

        # 3b. Local-FS RO fallback -> O_RDONLY succeeds and flock(LOCK_EX) works for unlocked files.
        ro_fds.clear()
        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(os, 'open', ro_fallback_open)
            selected, kept = chosen(root, gc.Environment(held_inodes=set()))
            assert selected == {
                'builds/whole-idle',
                'builds/active-nested/head/target-cpu-gate-kache',
                'builds/active-nested/head/tmp',
            }
            assert kept == {}
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert ro_fds
