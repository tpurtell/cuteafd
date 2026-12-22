"""Lean safety tests for scripts/dev/prune-placement-inputs."""
import hashlib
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
SCRIPT = ROOT / 'scripts/dev/prune-placement-inputs'
LOADER = importlib.machinery.SourceFileLoader('prune_placement_inputs', str(SCRIPT))
SPEC = importlib.util.spec_from_loader('prune_placement_inputs', LOADER)
prune = importlib.util.module_from_spec(SPEC)
sys.modules['prune_placement_inputs'] = prune
LOADER.exec_module(prune)

NOW = time.time()


def sha(index):
    return f'{index:040x}'


def publish(store, name, commit, age_days):
    path = store / name
    (path / 'share').mkdir(parents=True)
    (path / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': commit, 'files': {}}, indent=2))
    (path / 'share/PROGRAMS.json').write_text('{}')
    stamp = NOW - age_days * 86400
    for item in (path / 'share/PROGRAMS.json', path / 'share', path / 'INPUTS.json', path):
        os.utime(item, (stamp, stamp), follow_symlinks=False)
    return path


@pytest.fixture
def cache(tmp_path):
    root = tmp_path / 'cuteafd'
    store = root / 'builds/placement-inputs'
    v4 = root / 'builds/v4-placement-inputs'
    for index in range(1, 9):  # 1 newest .. 8 oldest
        publish(store, sha(index), sha(index), age_days=index)
    publish(v4, sha(101), sha(101), age_days=1)
    publish(v4, sha(102), sha(102), age_days=2)
    (store / 'current').symlink_to(sha(6))
    (v4 / 'current').symlink_to(sha(102))
    (store / 'by-key').mkdir()
    (store / 'by-key/abc').symlink_to(f'../{sha(7)}')
    (store / 'staging-x/programs').mkdir(parents=True)
    (store / 'export.log').write_text('log')
    outside = tmp_path / 'outside'
    publish(outside, sha(200), sha(200), age_days=30)
    (store / sha(200)).symlink_to(outside / sha(200))
    (store / sha(8) / 'share/escape').symlink_to(outside / sha(200))
    slot = root / 'builds/wip-x/slots/c/coordinator'
    (slot / 'workspace').mkdir(parents=True)
    (slot / 'META.json').write_text('{}')
    (slot / 'workspace/BUILD_IDENTITY.json').write_text(json.dumps({'commit': sha(5), 'dirty': False}))
    return root


def references(cache, heads=None, mounts=(), busy=()):
    return prune.References(
        heads=heads or {},
        slots=prune.sealed_slot_commits(cache / 'builds'),
        gc=prune.GC.Environment(
            mounts=[Path(os.path.realpath(m)) for m in mounts],
            busy=[Path(os.path.realpath(b)) for b in busy],
        ),
    )


def names(publications):
    return {p.path.name for p in publications}


def run(cache, monkeypatch, *args, heads=None, mounts=None):
    # Exercise legacy pruning separately, without exposing an override on the CLI.
    monkeypatch.setattr(prune.GC, 'PLACEMENT_MIGRATION_FREEZE', False)
    monkeypatch.setattr(prune, 'open_pr_commits', lambda repository=prune.REPOSITORY: heads)
    monkeypatch.setattr(prune.GC, 'docker_mounts', lambda: mounts)
    monkeypatch.setattr(prune.GC, 'process_paths', lambda root, ignore_own_cmdline=False: ([], 0))
    return prune.main(['--root', str(cache), '--keep-newest', '2', *args])


def test_keeps_links_open_prs_sealed_slots_mounts_processes_and_newest(cache):
    store = cache / 'builds/placement-inputs'
    chosen, kept = prune.plan(
        cache,
        2,
        references(cache, heads={sha(4): 2900}, mounts=[store / sha(3) / 'share'], busy=[store / sha(8) / 'share/PROGRAMS.json']),
    )
    reasons = {p.path.name: p.reason for p in kept}
    assert names(chosen) == set()
    assert reasons[sha(1)] == reasons[sha(2)] == 'among the 2 newest'
    assert 'mounted by a Docker container' in reasons[sha(3)]
    assert reasons[sha(4)] == 'commit on open PR #2900'
    assert reasons[sha(5)] == 'source of sealed WIP slot wip-x/slots/c/coordinator'
    assert reasons[sha(6)] == 'target of current'
    assert reasons[sha(7)] == 'target of by-key/abc'
    assert 'in use by a process' in reasons[sha(8)]
    assert sha(102) in reasons and reasons[sha(101)] == 'among the 2 newest'
    assert sha(200) not in names(chosen) | names(kept)


def test_dry_run_and_delete_remove_only_unreferenced_preserving_protected_and_outside(cache, monkeypatch, capsys, tmp_path):
    store = cache / 'builds/placement-inputs'
    assert run(cache, monkeypatch, heads={}, mounts=[]) == 0
    out = capsys.readouterr().out
    assert sum(line.startswith('would delete ') for line in out.splitlines()) == 3 and 'would delete 3' in out
    assert all((store / sha(i)).is_dir() for i in range(1, 9))
    assert not (cache / 'cache-gc.log').exists()

    assert run(cache, monkeypatch, '--delete', heads={sha(4): 1}, mounts=[]) == 0
    assert not (store / sha(3)).exists() and not (store / sha(8)).exists()
    for index in (1, 2, 4, 5, 6, 7):
        assert (store / sha(index) / 'INPUTS.json').is_file()
    assert (store / 'current').is_symlink() and os.readlink(store / 'current') == sha(6)
    assert (store / 'by-key/abc').is_symlink()
    assert (store / sha(200)).is_symlink() and (tmp_path / 'outside' / sha(200) / 'INPUTS.json').is_file()
    assert (store / 'staging-x/programs').is_dir() and (store / 'export.log').is_file()
    assert (cache / 'builds/v4-placement-inputs' / sha(102)).is_dir()
    log = (cache / 'cache-gc.log').read_text().splitlines()
    assert len(log) == 1 and 'deleted 2/2' in log[0]


@pytest.mark.parametrize('heads,mounts', [(None, []), ({}, None)])
def test_unlistable_prs_or_containers_fail_closed_and_delete_nothing(cache, monkeypatch, heads, mounts):
    assert run(cache, monkeypatch, '--delete', heads=heads, mounts=mounts) == 2
    assert all((cache / 'builds/placement-inputs' / sha(i)).is_dir() for i in range(1, 9))


def test_truncated_pr_history_and_corrupt_pins_fail_closed(cache, monkeypatch):
    # Truncated open-PR commit history or gh failure returns None (fail closed, never under-protects).
    page = {
        'pageInfo': {'hasNextPage': False, 'endCursor': None},
        'nodes': [{'number': 2878, 'headRefOid': sha(4),
                   'commits': {'totalCount': 400, 'nodes': [{'commit': {'oid': sha(4)}}]},
                   'timelineItems': {'nodes': []}}],
    }
    monkeypatch.setattr(
        prune.subprocess,
        'run',
        lambda command, **kwargs: subprocess.CompletedProcess(
            command, 0, json.dumps({'data': {'repository': {'pullRequests': page}}}), ''
        ),
    )
    assert prune.open_pr_commits() is None
    monkeypatch.setattr(
        prune.subprocess,
        'run',
        lambda command, **kwargs: subprocess.CompletedProcess(command, 1, '', 'offline'),
    )
    assert prune.open_pr_commits() is None

    # Corrupt evidence pin manifest at start-of-run fails closed with exit 2 and deletes nothing.
    store = cache / 'builds/placement-inputs'
    pins = cache / prune.GC.PINS_FILE
    pins.write_text('{not valid json', encoding='utf-8')
    assert run(cache, monkeypatch, '--delete', heads={}, mounts=[]) == 2
    assert all((store / sha(i)).is_dir() for i in (3, 4, 8))
    assert 'ABORTED exit=2' in (cache / 'cache-gc.log').read_text(encoding='utf-8')

    # Mid-run manifest corruption halts after the first delete and leaves remaining publications intact.
    pins.unlink()
    (cache / 'cache-gc.log').unlink()
    real_remove = prune.remove
    removed = []

    def corrupt_after_first(publication, store_dir):
        real_remove(publication, store_dir)
        removed.append(publication.path.name)
        if len(removed) == 1:
            pins.write_text('{corrupt mid-run', encoding='utf-8')

    monkeypatch.setattr(prune, 'remove', corrupt_after_first)
    assert run(cache, monkeypatch, '--delete', heads={}, mounts=[]) == 2
    assert len(removed) == 1
    assert len([s for s in (sha(3), sha(4), sha(8)) if (store / s).is_dir()]) == 2
    mid_log = (cache / 'cache-gc.log').read_text(encoding='utf-8').splitlines()
    assert len(mid_log) == 1 and 'ABORTED exit=2' in mid_log[0] and 'deleted=1/3' in mid_log[0]


def test_migration_freezes_legacy_before_first_group_or_set(cache, monkeypatch, capsys):
    monkeypatch.setattr(prune, 'gather', lambda *_a, **_kw: pytest.fail('pruning during freeze'))
    before = set((cache / 'builds').rglob('*'))
    assert prune.main(['--root', str(cache), '--keep-newest', '0', '--delete']) == 0
    assert 'migration freeze' in capsys.readouterr().err
    assert before == set((cache / 'builds').rglob('*'))


@pytest.mark.parametrize('retain_v4', [False, True])
def test_parity_archive_audit_and_retirement(cache, monkeypatch, capsys, retain_v4):
    spec = json.loads(prune.GC.parity_manifest_text())
    store = cache / 'builds/placement-inputs'
    v4 = cache / 'builds/v4-placement-inputs'
    pairs = [(store / sha(3), v4 / sha(101)), (store / sha(8), v4 / sha(101 if retain_v4 else 102))]
    for row, pair in zip(spec['batches'], pairs):
        for key, path in zip(('all', 'v4'), pair):
            row[key] = hashlib.sha256((path / 'INPUTS.json').read_bytes()).hexdigest()
    monkeypatch.setattr(prune.GC, 'parity_manifest_text', lambda: json.dumps(spec))

    assert prune.main(['--root', str(cache), '--verbose']) == 0
    assert capsys.readouterr().out.count('parity archive B') == 4
    assert not (cache / 'prune-placement-inputs.lock').exists()
    assert run(cache, monkeypatch, '--delete', '--keep-newest', '0', heads={}, mounts=[]) == 0
    assert all(path.is_dir() for pair in pairs for path in pair)
    assert not (store / sha(4)).exists()


@pytest.mark.parametrize('bad', ['missing', 'duplicate', 'schema', 'batch', 'digest', 'pmul', 'duplicate_all'])
def test_invalid_parity_refuses_retirement(cache, monkeypatch, tmp_path, bad):
    spec = json.loads(prune.GC.parity_manifest_text())
    path = tmp_path / 'archives.json'
    monkeypatch.setattr(prune.GC, 'PARITY_MANIFEST', str(path))
    if bad == 'schema':
        spec['schema'] = True
    if bad == 'batch':
        spec['batches'].pop()
    if bad == 'duplicate_all':
        spec['batches'][1]['all'] = spec['batches'][0]['all']
    if bad == 'digest':
        spec['batches'][1]['all'] = 'f' * 63
    if bad == 'pmul':
        del spec['pmul']['worker_union']
    if bad != 'missing':
        path.write_text(('{"schema":1,' if bad == 'duplicate' else '{') + json.dumps(spec)[1:])
    assert run(cache, monkeypatch, '--delete', heads={}, mounts=[]) == 2
    assert all((cache / 'builds/placement-inputs' / sha(i)).exists() for i in range(1, 9))
    assert 'archives.json' in (cache / 'cache-gc.log').read_text()


def test_parity_rechecked_immediately_before_removal(cache, monkeypatch):
    spec = json.loads(prune.GC.parity_manifest_text())
    store = cache / 'builds/placement-inputs'
    monkeypatch.setattr(prune.GC, 'parity_manifest_text', lambda: json.dumps(spec))
    original = prune.plan

    def change_manifest(*args):
        chosen, kept = original(*args)
        assert sha(4) in names(chosen)
        spec['batches'][0]['all'] = hashlib.sha256((store / sha(4) / 'INPUTS.json').read_bytes()).hexdigest()
        return chosen, kept

    monkeypatch.setattr(prune, 'plan', change_manifest)
    assert run(cache, monkeypatch, '--delete', heads={}, mounts=[]) == 0
    assert (store / sha(4)).is_dir()
    assert not (store / sha(3)).exists()
