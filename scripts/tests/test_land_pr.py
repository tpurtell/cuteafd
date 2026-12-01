"""scripts/dev/land-pr: verify, merge, then promote current on every host, fail-closed."""
import fcntl
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOADER = importlib.machinery.SourceFileLoader('land_pr', str(ROOT / 'scripts/dev/land-pr'))
SPEC = importlib.util.spec_from_loader('land_pr', LOADER)
land = importlib.util.module_from_spec(SPEC)
sys.modules['land_pr'] = land
LOADER.exec_module(land)

FINGERPRINT = {'sparkinfer_revision': 'f' * 40, 'source_tree_sha256': 'e' * 64,
               'engine_sources_sha256': {'python/tools/aot/a.py': '1' * 64}}


def git(cwd, *args):
    return subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True, text=True,
                          env={**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
                               'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}).stdout.strip()


def commit(work, name):
    (work / name).write_text(name)
    git(work, 'add', name)
    git(work, 'commit', '-qm', name)
    return git(work, 'rev-parse', 'HEAD')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def publish(store, name, engine_commit, fingerprint=FINGERPRINT, changes=None):
    path = store / name
    (path / 'share').mkdir(parents=True)
    (path / 'share/PROGRAMS.json').write_text('{"programs": []}')
    if changes is not None:
        (path / 'CHANGES.json').write_text(json.dumps(changes))
    files = {'share/PROGRAMS.json': sha256(path / 'share/PROGRAMS.json')}
    (path / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': engine_commit, **fingerprint,
                                                  'files': files}, indent=2))
    return sha256(path / 'INPUTS.json')


class FakeRemote(land.LocalTransport):
    """A second host: its own store directory, reached without ssh."""


@pytest.fixture
def world(tmp_path, monkeypatch):
    origin = tmp_path / 'origin.git'
    subprocess.run(['git', 'init', '-q', '--bare', '-b', 'dev', str(origin)], check=True)
    work = tmp_path / 'work'
    subprocess.run(['git', 'clone', '-q', str(origin), str(work)], check=True, capture_output=True)
    git(work, 'checkout', '-q', '-b', 'dev')
    base = commit(work, 'base')
    git(work, 'push', '-q', 'origin', 'dev')
    git(work, 'checkout', '-q', '-b', 'feature')
    head = commit(work, 'feature')
    git(work, 'push', '-q', 'origin', f'{head}:refs/pull/7/head')
    clone = tmp_path / 'coordinator'
    subprocess.run(['git', 'clone', '-q', str(origin), str(clone)], check=True, capture_output=True)
    monkeypatch.setattr(land, 'REPO', clone)
    local, remote = tmp_path / 'raptor/builds', tmp_path / 'maxq/builds'
    for builds in (local, remote):
        for store in land.STORES.values():
            (builds / store).mkdir(parents=True)
    old = publish(local / 'placement-inputs', 'a' * 40, base, fingerprint={**FINGERPRINT, 'source_tree_sha256': 'd' * 64})
    publish(remote / 'placement-inputs', 'a' * 40, base, fingerprint={**FINGERPRINT, 'source_tree_sha256': 'd' * 64})
    v4 = publish(local / 'v4-placement-inputs', 'b' * 40, base)
    publish(remote / 'v4-placement-inputs', 'b' * 40, base)
    for builds in (local, remote):
        (builds / 'placement-inputs/current').symlink_to('a' * 40)
        (builds / 'v4-placement-inputs/current').symlink_to('b' * 40)
    candidate = publish(local / 'placement-inputs', head, head)
    merged = []

    def merge_pr(number, sha):
        merged.append((number, sha))
        git(work, 'checkout', '-q', 'dev')
        git(work, 'merge', '-q', '--no-ff', '-m', f'Merge #{number}', sha)
        git(work, 'push', '-q', 'origin', 'dev')

    pr = {'state': 'OPEN', 'isDraft': False, 'baseRefName': 'dev', 'headRefOid': head}
    hosts = [land.Host('raptor', local, land.LocalTransport()), land.Host('maxq', remote, FakeRemote())]
    return SimpleNamespace(base=base, head=head, local=local, remote=remote, candidate=candidate, old=old, v4=v4,
                           work=work, clone=clone, origin=origin, merged=merged, merge_pr=merge_pr, pr=pr, hosts=hosts)


def args(world, **overrides):
    values = dict(pr=7, match_head_commit=world.head, publication=world.head, inputs_sha256=world.candidate,
                  v4_publication=None, v4_inputs_sha256=None, dry_run=False)
    return SimpleNamespace(**{**values, **overrides})


def run(world, fingerprints=None, hosts=None, **overrides):
    expected = fingerprints or {'all': FINGERPRINT, 'v4': FINGERPRINT}
    return land.run(args(world, **overrides), hosts or world.hosts, fingerprints=lambda head: expected,
                    view=lambda number: world.pr, merge_pr=world.merge_pr)


def link(builds, store='placement-inputs'):
    return os.readlink(builds / store / 'current')


def test_lands_copies_to_the_remote_and_flips_both_hosts(world, capsys):
    assert run(world) == 0
    assert world.merged == [(7, world.head)]
    out = capsys.readouterr()
    dev = git(world.origin, 'rev-parse', 'dev')
    assert f'dev {dev}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head and link(builds, 'v4-placement-inputs') == 'b' * 40
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate
    assert not list(world.remote.glob('placement-inputs/.*tmp*'))
    assert f'maxq:{world.remote}/placement-inputs/current -> {world.head}' in out.out


def test_unchanged_inputs_keep_current_and_still_require_both_hosts_to_agree(world):
    assert run(world, fingerprints={'all': {**FINGERPRINT, 'source_tree_sha256': 'd' * 64}, 'v4': FINGERPRINT},
               publication=None, inputs_sha256=None) == 0
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_changed_inputs_without_a_named_publication_refuse_before_merging(world, capsys):
    assert run(world, publication=None, inputs_sha256=None) == 2
    assert 'changes placement-inputs inputs' in capsys.readouterr().err
    assert world.merged == [] and link(world.local) == 'a' * 40


@pytest.mark.parametrize('mutation,message', [
    ('head', 'head is'), ('draft', 'draft'), ('base', 'targets'), ('stale', 'does not contain origin/dev'),
    ('sha', 'INPUTS.json sha256'), ('commit', 'was published from'), ('pin', 'changes placement-inputs inputs'),
    ('leaks', 'leaks'), ('modified', 'listed file differs'), ('remote-differs', 'differs'), ('current', 'not a real publication directory'),
])
def test_every_failed_check_refuses_before_merging(world, capsys, mutation, message):
    overrides, fingerprints = {}, None
    if mutation == 'head':
        world.pr['headRefOid'] = '0' * 40
    elif mutation == 'draft':
        world.pr['isDraft'] = True
    elif mutation == 'base':
        world.pr['baseRefName'] = 'main'
    elif mutation == 'stale':
        git(world.work, 'checkout', '-q', 'dev')
        commit(world.work, 'concurrent')
        git(world.work, 'push', '-q', 'origin', 'dev')
    elif mutation == 'sha':
        overrides['inputs_sha256'] = '0' * 64
    elif mutation == 'commit':
        other = git(world.work, 'rev-parse', 'dev')
        overrides.update(publication='c' * 40, inputs_sha256=publish(world.local / 'placement-inputs', 'c' * 40, other))
    elif mutation == 'pin':
        fingerprints = {'all': {**FINGERPRINT, 'sparkinfer_revision': '9' * 40}, 'v4': FINGERPRINT}
    elif mutation == 'leaks':
        name = 'd' * 40
        overrides.update(publication=name, inputs_sha256=publish(
            world.local / 'placement-inputs', name, world.head, changes={'leaks': ['x'], 'sm170_mismatches': []}))
    elif mutation == 'modified':
        (world.local / 'placement-inputs' / world.head / 'share/PROGRAMS.json').write_text('changed')
    elif mutation == 'remote-differs':
        publish(world.remote / 'placement-inputs', world.head, world.head)
        (world.remote / 'placement-inputs' / world.head / 'INPUTS.json').write_text('{}')
    elif mutation == 'current':
        overrides['publication'] = 'current'
    assert run(world, fingerprints, **overrides) == 2
    assert message in capsys.readouterr().err
    assert world.merged == []
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_dry_run_checks_and_changes_nothing(world, capsys):
    assert run(world, dry_run=True) == 0
    assert 'would copy' in capsys.readouterr().err
    assert world.merged == [] and not (world.remote / 'placement-inputs' / world.head).exists()
    assert link(world.local) == 'a' * 40


def test_failed_remote_copy_leaves_no_partial_publication_and_does_not_merge(world, capsys):
    class Broken(FakeRemote):
        def copy(self, source, destination):
            super().copy(source, destination)
            (Path(destination) / 'share/PROGRAMS.json').write_text('truncated')

    hosts = [world.hosts[0], land.Host('maxq', world.remote, Broken())]
    assert run(world, hosts=hosts) == 2
    assert 'failed verification' in capsys.readouterr().err
    assert world.merged == [] and not list((world.remote / 'placement-inputs').glob(f'*{world.head}*'))


def test_concurrent_merge_is_detected_and_current_is_not_flipped(world, capsys):
    def racing_merge(number, sha):
        git(world.work, 'checkout', '-q', 'dev')
        commit(world.work, 'raced')
        git(world.work, 'merge', '-q', '--no-ff', '-m', 'merge', sha)
        git(world.work, 'push', '-q', 'origin', 'dev')

    world.merge_pr = racing_merge
    assert run(world) == 2
    assert 'another merge landed concurrently' in capsys.readouterr().err
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_hosts_that_disagree_after_flipping_are_not_success(world, capsys):
    class Lagging(FakeRemote):
        def run(self, argv, stdin):
            if argv[2] == 'flip':
                return subprocess.CompletedProcess(argv, 0, json.dumps({'ok': True}), '')
            return super().run(argv, stdin)

    hosts = [world.hosts[0], land.Host('maxq', world.remote, Lagging())]
    assert run(world, hosts=hosts) == 3
    assert 'hosts disagree' in capsys.readouterr().err
    assert link(world.local) == world.head and link(world.remote) == 'a' * 40


def test_ssh_transport_runs_ops_remotely_and_rsyncs_into_a_temporary(world, tmp_path, monkeypatch, capsys):
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    calls = tmp_path / 'calls'
    # ssh -o BatchMode=yes HOST 'COMMAND': run COMMAND here; rsync SRC/ HOST:DST/: strip the host.
    (bin_dir / 'ssh').write_text(f'#!/bin/sh\necho "ssh $3" >> {calls}\nshift 3\nexec sh -c "$1"\n')
    (bin_dir / 'rsync').write_text(f'#!/bin/sh\necho "rsync $*" >> {calls}\n'
                                   'eval last=\\${$#}\nset -- $(echo "$@" | sed "s/ maxq:/ /")\n'
                                   f'exec {subprocess.check_output(["which", "rsync"], text=True).strip()} "$@"\n')
    for tool in ('ssh', 'rsync'):
        (bin_dir / tool).chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    hosts = [world.hosts[0], land.Host('maxq', world.remote, land.SshTransport('maxq'))]
    assert run(world, hosts=hosts) == 0, capsys.readouterr().err
    assert link(world.remote) == world.head
    assert sha256(world.remote / 'placement-inputs/current/INPUTS.json') == world.candidate
    log = calls.read_text()
    assert 'ssh maxq' in log and f'maxq:{world.remote}/placement-inputs/.{world.head}.tmp-' in log


def test_exporters_refuse_to_write_a_current_link_or_its_target(tmp_path):
    publisher = land  # noqa: F841  (keep the module import order stable)
    spec = importlib.util.spec_from_file_location('guard_publisher', ROOT / 'scripts/build/export-placement-inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    store = tmp_path / 'placement-inputs'
    (store / ('a' * 40)).mkdir(parents=True)
    (store / 'current').symlink_to('a' * 40)
    for path in (store / 'current', store / 'current/share', store / ('a' * 40), store / ('a' * 40) / 'x'):
        with pytest.raises(ValueError, match='land-pr'):
            module.refuse_current(path)
    module.refuse_current(store / ('b' * 40), store / f'staging-{"b" * 40}')
    for script, argv in (('export-placement-inputs.py', ['--output', str(store / 'current'), '--staging', str(tmp_path / 's')]),
                         ('compare-sm-exports.py', ['--v4-placement-inputs', str(store / 'current'),
                                                    '--output-dir', str(tmp_path / 's')])):
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/build' / script), *argv],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode != 0 and 'land-pr' in result.stderr, (script, result.stderr[-400:])
        assert os.readlink(store / 'current') == 'a' * 40


def make_fake_gh(tmp_path, monkeypatch, body):
    bin_dir = tmp_path / 'fake-gh-bin'
    bin_dir.mkdir(exist_ok=True)
    log_file = tmp_path / 'gh-calls.log'
    script = bin_dir / 'gh'
    script.write_text(f'#!/bin/sh\necho "$*" >> "{log_file}"\n{body}\n')
    script.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    return log_file


def reply(world, **changes):
    """GitHub's made-up reply to the create request. A change is keyed by its dotted path."""
    value = {'number': 999, 'state': 'open', 'draft': False, 'created_at': '2026-12-01T03:00:00Z',
             'html_url': 'https://github.com/tpurtell/cuteafd/pull/999', 'title': 'PRIVATE-REPLY-TEXT',
             'base': {'ref': 'dev', 'repo': {'full_name': 'tpurtell/cuteafd'}},
             'head': {'ref': 'work/agy/demo', 'sha': world.head, 'repo': {'full_name': 'tpurtell/cuteafd'}}}
    for path, new in changes.items():
        *parents, last = path.split('.')
        target = value
        for key in parents:
            target = target[key]
        if new is MISSING:
            del target[last]
        else:
            target[last] = new
    return value


MISSING = object()


def fake_create(tmp_path, monkeypatch, body, status='201 Created', exit_code=0, listed='[]', sleep=0):
    """Fake gh: `pr list` prints `listed`; the create request is saved and gets this reply."""
    raw = body if isinstance(body, str) else json.dumps(body)
    (tmp_path / 'reply').write_text((f'HTTP/2.0 {status}\r\nX-Test: a\r\n\r\n' if status else '') + raw, newline='')
    (tmp_path / 'listed').write_text(listed)
    (tmp_path / 'sent').mkdir(exist_ok=True)
    monkeypatch.setattr(land.tempfile, 'tempdir', str(tmp_path))
    return make_fake_gh(tmp_path, monkeypatch, f'''
if [ "$1 $2" = "pr list" ]; then cat "{tmp_path}/listed"; exit 0; fi
if [ "$1" = "api" ]; then
    cat > "{tmp_path}/sent/$$.json"
    [ {sleep} = 0 ] || exec sleep {sleep}
    cat "{tmp_path}/reply"
    echo "PRIVATE-ERROR-TEXT" >&2
    exit {exit_code}
fi
exit 1
''')


def sent(tmp_path):
    return [json.loads(path.read_bytes()) for path in sorted((tmp_path / 'sent').iterdir())]


def record_paths(out):
    lines = [line for line in out.splitlines() if line.startswith('landing-record-file: ')]
    return [Path(line.split(': ', 1)[1]) for line in lines]


def landed(world, rc):
    """Everything a landing does, whatever happened to the PR or its record."""
    assert rc == 0 and git(world.origin, 'rev-parse', 'dev') == world.head
    assert link(world.local) == link(world.remote) == world.head


def branch_args(world, branch='work/agy/demo', **overrides):
    values = dict(
        pr=None, branch=branch, sha=world.head, match_head_commit=None,
        pr_title=None, pr_body=None, no_pr=False, resume_promotion=False,
        publication=world.head, inputs_sha256=world.candidate,
        v4_publication=None, v4_inputs_sha256=None, dry_run=False,
    )
    return SimpleNamespace(**{**values, **overrides})


def run_branch(world, branch='work/agy/demo', fingerprints=None, hosts=None, create_pr=None, push_dev=None,
               **overrides):
    expected = fingerprints or {'all': FINGERPRINT, 'v4': FINGERPRINT}
    kwargs = {'fingerprints': lambda head: expected}
    if create_pr is not None:
        kwargs['create_pr'] = create_pr
    if push_dev is not None:
        kwargs['push_dev'] = push_dev
    notes = []
    try:
        return land.run(branch_args(world, branch=branch, **overrides), hosts or world.hosts, notes=notes, **kwargs)
    finally:
        land.print_notes(notes)  # as main() does


def seed_local_branch(world, branch='work/agy/demo', commit_sha=None):
    target = commit_sha or world.head
    git(world.clone, 'fetch', '-q', 'origin', f'+refs/pull/7/head:refs/heads/{branch}')
    if target != world.head:
        git(world.clone, 'branch', '-f', branch, target)


def test_branch_mode_happy_path_creates_best_effort_pr_pushes_dev_and_flips_both_hosts(
        world, tmp_path, monkeypatch, capfd):
    seed_local_branch(world, 'work/agy/demo')
    gh_log = fake_create(tmp_path, monkeypatch, reply(world))
    rc = run_branch(world, branch='work/agy/demo', pr_title='Demo landing', pr_body='Automated test body')
    out = capfd.readouterr()
    assert rc == 0, out.err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert git(world.origin, 'rev-parse', 'refs/heads/work/agy/demo') == world.head
    assert f'landed branch work/agy/demo (https://github.com/tpurtell/cuteafd/pull/999): dev {world.head}' in out.out
    assert f'maxq:{world.remote}/placement-inputs/current -> {world.head}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head and link(builds, 'v4-placement-inputs') == 'b' * 40
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate
    calls = gh_log.read_text()
    assert 'pr list --repo tpurtell/cuteafd --head work/agy/demo --base dev --state open' in calls
    assert calls.count('api --include --method POST repos/tpurtell/cuteafd/pulls --input -\n') == 1
    assert 'Demo landing' not in calls and 'Automated test body' not in calls
    assert sent(tmp_path) == [{'title': 'Demo landing', 'body': 'Automated test body', 'head': 'work/agy/demo',
                               'base': 'dev', 'draft': False, 'maintainer_can_modify': True}]


def test_branch_mode_remote_only_branch_reuses_open_pr_and_cleans_temp_ref(world, tmp_path, monkeypatch, capfd):
    git(world.work, 'push', '-q', 'origin', f'{world.head}:refs/heads/work/codex/remote-only')
    gh_log = make_fake_gh(tmp_path, monkeypatch, '''
if [ "$1" = "pr" ] && [ "$2" = "list" ]; then
    echo '[{"number": 42, "url": "https://github.com/tpurtell/cuteafd/pull/42"}]'
    exit 0
fi
echo "unexpected gh call: $*" >&2
exit 1
''')
    rc = run_branch(world, branch='work/codex/remote-only', sha=None)
    out = capfd.readouterr()
    assert rc == 0, out.err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert 'https://github.com/tpurtell/cuteafd/pull/42' in out.out
    assert 'POST' not in gh_log.read_text()
    assert 'landing-record-file' not in out.out  # a reused PR gets no record
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
    temp_refs = git(world.clone, 'for-each-ref', 'refs/land-pr-branch/')
    assert temp_refs == ''


@pytest.mark.parametrize('failure_mode', [
    'gh-fails', 'gh-bad-json', 'gh-missing',
    'gh-json-object', 'gh-json-null', 'gh-json-scalar-list', 'gh-json-empty-dict',
])
def test_branch_mode_gh_offline_still_pushes_dev_and_flips_both_hosts(
        world, tmp_path, monkeypatch, capsys, failure_mode):
    seed_local_branch(world, 'work/agy/offline')
    if failure_mode == 'gh-fails':
        make_fake_gh(tmp_path, monkeypatch, 'echo "could not resolve host: api.github.com" >&2; exit 1')
    elif failure_mode == 'gh-bad-json':
        make_fake_gh(tmp_path, monkeypatch, 'echo "not-json"; exit 0')
    elif failure_mode == 'gh-json-object':
        make_fake_gh(tmp_path, monkeypatch, 'echo "{}"; exit 0')
    elif failure_mode == 'gh-json-null':
        make_fake_gh(tmp_path, monkeypatch, 'echo "null"; exit 0')
    elif failure_mode == 'gh-json-scalar-list':
        make_fake_gh(tmp_path, monkeypatch, 'echo "[123]"; exit 0')
    elif failure_mode == 'gh-json-empty-dict':
        make_fake_gh(tmp_path, monkeypatch, 'echo "[{}]"; exit 0')
    elif failure_mode == 'gh-missing':
        real_which = land.shutil.which
        monkeypatch.setattr(land.shutil, 'which', lambda cmd: None if cmd == 'gh' else real_which(cmd))

    rc = run_branch(world, branch='work/agy/offline')
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert 'warning: best-effort GitHub PR skipped' in out.err
    assert 'continuing with direct local push' in out.err
    assert f'landed branch work/agy/offline: dev {world.head}' in out.out
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate


def test_branch_mode_no_pr_skips_gh_entirely_and_lands(world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/nopr')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    rc = run_branch(world, branch='work/agy/nopr', no_pr=True)
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert not gh_log.exists()
    assert 'skipping best-effort GitHub PR (--no-pr)' in out.err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    for builds in (world.local, world.remote):
        assert link(builds) == world.head


@pytest.mark.parametrize('mutation,message', [
    ('sha-mismatch', 'head is'),
    ('stale', 'does not contain origin/dev'),
    ('no-commits', 'has no commits ahead of origin/dev'),
    ('missing-pub', 'not a real publication directory'),
    ('corrupt-inputs', 'missing or invalid'),
    ('modified-file', 'listed file differs'),
    ('remote-differs', 'differs'),
    ('origin-prefix', 'without the origin/ prefix'),
    ('dev-branch', 'non-dev branch name'),
])
def test_branch_mode_refuses_invalid_states_before_pr_push_or_flip(
        world, tmp_path, monkeypatch, capsys, mutation, message):
    seed_local_branch(world, 'work/agy/bad')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    overrides = {}
    branch = 'work/agy/bad'
    if mutation == 'sha-mismatch':
        overrides['sha'] = '0' * 40
    elif mutation == 'stale':
        git(world.work, 'checkout', '-q', 'dev')
        commit(world.work, 'concurrent-dev')
        git(world.work, 'push', '-q', 'origin', 'dev')
    elif mutation == 'no-commits':
        seed_local_branch(world, 'work/agy/bad', commit_sha=world.base)
        overrides['sha'] = world.base
    elif mutation == 'missing-pub':
        overrides['publication'] = 'does-not-exist'
    elif mutation == 'corrupt-inputs':
        (world.local / 'placement-inputs' / world.head / 'INPUTS.json').write_text('{broken')
    elif mutation == 'modified-file':
        (world.local / 'placement-inputs' / world.head / 'share/PROGRAMS.json').write_text('tampered')
    elif mutation == 'remote-differs':
        publish(world.remote / 'placement-inputs', world.head, world.head)
        (world.remote / 'placement-inputs' / world.head / 'INPUTS.json').write_text('{}')
    elif mutation == 'origin-prefix':
        branch = 'origin/work/agy/bad'
    elif mutation == 'dev-branch':
        branch = 'dev'

    dev_before = git(world.origin, 'rev-parse', 'dev')
    rc = run_branch(world, branch=branch, **overrides)
    err = capsys.readouterr().err
    assert rc == 2
    assert message in err
    assert not gh_log.exists()
    assert git(world.origin, 'rev-parse', 'dev') == dev_before
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_branch_mode_concurrent_push_race_refuses_before_flipping_current(world, capsys):
    seed_local_branch(world, 'work/agy/race')
    raced_sha = []

    def racing_pr(plan_, title=None, body=None):
        git(world.work, 'checkout', '-q', 'dev')
        raced_sha.append(commit(world.work, 'raced-on-dev'))
        git(world.work, 'push', '-q', 'origin', 'dev')
        return None

    rc = run_branch(world, branch='work/agy/race', create_pr=racing_pr)
    err = capsys.readouterr().err
    assert rc == 2
    assert 'concurrently' in err and 'current was NOT flipped' in err
    assert git(world.origin, 'rev-parse', 'dev') == raced_sha[0]
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_branch_mode_post_push_readback_failure_exits_1_and_resume_promotion_finishes(
        world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/post-push')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    real_git = land.git
    fetch_calls = {'count': 0}

    def fail_second_fetch(*git_args):
        if git_args and git_args[0] == 'fetch':
            fetch_calls['count'] += 1
            if fetch_calls['count'] == 2:
                raise land.Refused('simulated transient post-push fetch drop')
        return real_git(*git_args)

    monkeypatch.setattr(land, 'git', fail_second_fetch)
    rc = run_branch(world, branch='work/agy/post-push', no_pr=True)
    err = capsys.readouterr().err
    assert rc == 1
    assert 'POST-PUSH ERROR' in err
    assert 'REFUSED before merging' not in err
    assert '--resume-promotion' in err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert link(world.local) == link(world.remote) == 'a' * 40

    # Restore git and safely resume staging + atomic promotion without pushing or calling gh.
    monkeypatch.setattr(land, 'git', real_git)
    rc_resume = run_branch(world, branch='work/agy/post-push', resume_promotion=True)
    out = capsys.readouterr()
    assert rc_resume == 0, out.err
    assert not gh_log.exists()
    assert f'resumed promotion for branch work/agy/post-push: dev {world.head}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate


def test_branch_mode_transport_drop_nonzero_push_exits_1_with_full_resume_hint_and_recovers(
        world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/transport-drop')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    real_run = land.subprocess.run

    def drop_after_push(cmd, *pos, **kw):
        res = real_run(cmd, *pos, **kw)
        if isinstance(cmd, list) and 'push' in cmd and any(':refs/heads/dev' in str(a) for a in cmd):
            return subprocess.CompletedProcess(cmd, 128, '', 'fatal: the remote end hung up unexpectedly\n')
        return res

    monkeypatch.setattr(land.subprocess, 'run', drop_after_push)
    rc = run_branch(world, branch='work/agy/transport-drop', no_pr=True,
                    host=['maxq', 'spare'], remote_builds='/custom/builds')
    err = capsys.readouterr().err
    assert rc == 1
    assert 'POST-PUSH ERROR' in err
    assert 'REFUSED before merging' not in err
    assert 'uncertain remote state' in err
    assert f'--publication {world.head} --inputs-sha256 {world.candidate}' in err
    assert '--host maxq --host spare' in err
    assert '--remote-builds /custom/builds' in err
    assert '--resume-promotion' in err
    assert git(world.origin, 'rev-parse', 'dev') == world.head
    assert link(world.local) == link(world.remote) == 'a' * 40

    monkeypatch.setattr(land.subprocess, 'run', real_run)
    rc_resume = run_branch(world, branch='work/agy/transport-drop', resume_promotion=True)
    out = capsys.readouterr()
    assert rc_resume == 0, out.err
    assert not gh_log.exists()
    assert f'resumed promotion for branch work/agy/transport-drop: dev {world.head}' in out.out
    for builds in (world.local, world.remote):
        assert link(builds) == world.head
        assert sha256(builds / 'placement-inputs/current/INPUTS.json') == world.candidate


def test_branch_mode_resume_promotion_refuses_when_dev_is_not_yet_at_head(world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/not-pushed')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    rc = run_branch(world, branch='work/agy/not-pushed', resume_promotion=True)
    err = capsys.readouterr().err
    assert rc == 2
    assert '--resume-promotion requires origin/dev' in err
    assert not gh_log.exists()
    assert git(world.origin, 'rev-parse', 'dev') == world.base
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_branch_mode_dry_run_mutates_nothing(world, tmp_path, monkeypatch, capsys):
    seed_local_branch(world, 'work/agy/dry')
    gh_log = make_fake_gh(tmp_path, monkeypatch, 'echo "should not be called" >&2; exit 99')
    rc = run_branch(world, branch='work/agy/dry', dry_run=True)
    out = capsys.readouterr()
    assert rc == 0, out.err
    assert f'dry run: branch work/agy/dry at {world.head} is ready to land onto dev' in out.out
    assert 'remote refs and placement links unchanged' in out.out
    assert 'would copy' in out.err
    assert 'best-effort GitHub PR' in out.err
    assert 'would flip' in out.err
    assert not gh_log.exists()
    assert git(world.origin, 'rev-parse', 'dev') == world.base
    assert git(world.origin, 'ls-remote', '--heads', '.', 'refs/heads/work/agy/dry') == ''
    assert not (world.remote / 'placement-inputs' / world.head).exists()
    assert link(world.local) == link(world.remote) == 'a' * 40


def test_parse_args_validates_pr_and_branch_modes():
    sha = 'a' * 40
    digest = 'b' * 64
    parsed = land.parse_args(['7', '--match-head-commit', sha])
    assert parsed.pr == 7 and parsed.branch is None and parsed.match_head_commit == sha

    parsed = land.parse_args(['--branch', 'work/agy/demo', '--sha', sha, '--no-pr', '--resume-promotion',
                              '--publication', sha, '--inputs-sha256', digest])
    assert (parsed.pr is None and parsed.branch == 'work/agy/demo' and parsed.sha == sha
            and parsed.no_pr and parsed.resume_promotion)

    parsed = land.parse_args(['--branch', 'work/agy/demo'])
    assert parsed.pr is None and parsed.branch == 'work/agy/demo' and parsed.sha is None and not parsed.resume_promotion

    for bad_argv in (
        [],
        ['7'],
        ['7', '--branch', 'work/agy/demo', '--match-head-commit', sha],
        ['7', '--match-head-commit', sha, '--no-pr'],
        ['7', '--match-head-commit', sha, '--resume-promotion'],
        ['7', '--match-head-commit', sha, '--sha', sha],
        ['--branch', 'work/agy/demo', '--sha', ''],
        ['--branch', 'work/agy/demo', '--sha', 'not-a-sha'],
        ['--branch', 'work/agy/demo', '--sha', sha, '--match-head-commit', 'c' * 40],
    ):
        with pytest.raises(SystemExit):
            land.parse_args(bad_argv)


@pytest.mark.parametrize('body', [
    'Line one\nLine two\n', 'Line one \r\nLine two\r\n\r\n', '  spaces  ', 'caf\u00e9 "quotes" $(x) `y` \\', '', None,
])
def test_record_matches_exactly_what_was_sent(world, tmp_path, monkeypatch, capfd, body):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world))
    landed(world, run_branch(world, pr_title=' Example landing ', pr_body=body))
    out = capfd.readouterr()
    [request] = sent(tmp_path)
    [path] = record_paths(out.out)
    assert path.parent == tmp_path and path.stat().st_mode & 0o777 == 0o600
    assert request['title'] == ' Example landing '
    if body is None:
        assert request['body'].endswith('\n') and world.head in request['body']
    else:
        assert request['body'] == body
    expected = {'v': 1, 'repo': 'tpurtell/cuteafd', 'pr': 999, 'head_sha': world.head,
                'created_at': '2026-12-01T03:00:00Z',
                'title_sha256': hashlib.sha256(request['title'].encode()).hexdigest(),
                'body_sha256': hashlib.sha256(request['body'].encode()).hexdigest()}
    # The exact bytes PeerSwarm's strict parser accepts (it also has this order in its own test).
    assert path.read_text() == json.dumps(expected, separators=(',', ':'))
    assert path.stat().st_size <= 1024
    assert out.out.index('landed branch') < out.out.index('landing-record-file: ')
    assert 'PRIVATE' not in out.out + out.err


def test_record_example_matches_peerswarm(world):
    plan = land.Plan(None, '0123456789abcdef0123456789abcdef01234567', 'b' * 40, branch='work/agy/demo')
    made = land.landing_record(plan, reply(world, **{'head.sha': plan.head}), 'Example landing', 'Line one\nLine two\n')
    assert made['title_sha256'] == '9e16c7a3f7e01f34c151d25a81668569b7418d785118c2d174e1437a3421812d'
    assert made['body_sha256'] == 'ac98c501f944c7948e6d3b004c195429c1c560027d9f96284ec2d6028d72381b'


@pytest.mark.parametrize('path,value', [
    ('number', MISSING), ('number', '999'), ('number', True), ('number', 0), ('number', 998),
    ('html_url', MISSING), ('html_url', 'https://github.com/tpurtell/other/pull/999'),
    ('html_url', 'https://github.com/tpurtell/cuteafd/pull/999/files'),
    ('state', MISSING), ('state', 'closed'), ('draft', MISSING), ('draft', True),
    ('base.ref', MISSING), ('base.ref', 'main'),
    ('base.repo.full_name', MISSING), ('base.repo.full_name', 'tpurtell/other'), ('base.repo', None),
    ('head.ref', MISSING), ('head.ref', 'work/agy/other'),
    ('head.sha', MISSING), ('head.sha', 'c' * 40),
    ('head.repo.full_name', 'someone/cuteafd'), ('head.repo', None),
    ('created_at', MISSING), ('created_at', None), ('created_at', 'soon'),
    ('created_at', '2026-12-01T03:00:00.000Z'), ('created_at', '2026-12-1T03:00:00Z'),
])
def test_bad_reply_field_gets_no_record_but_the_same_landing(world, tmp_path, monkeypatch, capfd, path, value):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world, **{path: value}))
    landed(world, run_branch(world, pr_title='t', pr_body='b'))
    out = capfd.readouterr()
    assert record_paths(out.out) == [], f'BAD REPLY MADE A RECORD: {path}={value!r}'
    assert 'no landing record' in out.err and len(sent(tmp_path)) == 1
    url = reply(world, **{path: value}).get('html_url', '(created)')
    assert f'landed branch work/agy/demo ({url}): dev {world.head}' in out.out
    assert 'PRIVATE' not in out.out + out.err


@pytest.mark.parametrize('body', ['', 'not json', '[]', 'null', '{}', '\udcff'.encode('utf-8', 'surrogatepass').decode('latin-1')])
def test_created_pr_with_an_unreadable_reply_lands_without_a_record(world, tmp_path, monkeypatch, capfd, body):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, body)
    landed(world, run_branch(world))
    out = capfd.readouterr()
    assert record_paths(out.out) == [] and 'no landing record' in out.err
    assert f'landed branch work/agy/demo ((created)): dev {world.head}' in out.out
    assert len(sent(tmp_path)) == 1


@pytest.mark.parametrize('status,exit_code,message', [
    ('422 Unprocessable Entity', 1, 'GitHub refused it'),
    ('403 Forbidden', 1, 'GitHub refused it'),
    ('408 Request Timeout', 1, 'a PR may exist; not retrying'),
    ('500 Internal Server Error', 1, 'a PR may exist; not retrying'),
    ('502 Bad Gateway', 1, 'a PR may exist; not retrying'),
    ('201 Created', 1, 'a PR may exist; not retrying'),
    ('200 OK', 0, 'a PR may exist; not retrying'),
    ('202 Accepted', 0, 'a PR may exist; not retrying'),
    ('', 0, 'a PR may exist; not retrying'),
    ('', 1, 'a PR may exist; not retrying'),
])
def test_unclear_or_refused_create_is_sent_once_and_lands(
        world, tmp_path, monkeypatch, capfd, status, exit_code, message):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world), status=status, exit_code=exit_code)
    landed(world, run_branch(world))
    out = capfd.readouterr()
    assert len(sent(tmp_path)) == 1, 'THE CREATE REQUEST WAS SENT MORE THAN ONCE'
    assert record_paths(out.out) == [], 'BAD REPLY MADE A RECORD'
    assert message in out.err and 'continuing with direct local push' in out.err
    assert f'landed branch work/agy/demo: dev {world.head}' in out.out
    assert 'PRIVATE' not in out.out + out.err


@pytest.mark.parametrize('exit_code', [0, 1])
@pytest.mark.parametrize('prefix', [
    '', 'not a status line\n', '\n\n', 'X-Test: a\r\n\r\n', 'HTTP/2.0 abc\r\n\r\n', 'HTTP/2.0 2011 Created\r\n\r\n',
    'X-First: 1\r\nHTTP/2.0 201 Created\r\n\r\n', 'HTTP/2.0 201 Created\n',
])
def test_reply_without_a_clear_status_or_body_never_makes_a_record(
        world, tmp_path, monkeypatch, capfd, prefix, exit_code):
    """Most prefixes leave a valid reply after a blank line. The rest can't make a record at all."""
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, prefix + json.dumps(reply(world)), status='', exit_code=exit_code)
    landed(world, run_branch(world))
    out = capfd.readouterr()
    assert record_paths(out.out) == [], 'BAD REPLY MADE A RECORD'
    assert len(sent(tmp_path)) == 1, 'THE CREATE REQUEST WAS SENT MORE THAN ONCE'
    assert not list(tmp_path.glob('land-pr-record-*')) and 'PRIVATE' not in out.out + out.err


def test_create_timeout_is_sent_once_and_lands(world, tmp_path, monkeypatch, capfd):
    assert land.CREATE_TIMEOUT == 30
    monkeypatch.setattr(land, 'CREATE_TIMEOUT', 2)
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world), sleep=20)
    landed(world, run_branch(world, pr_title='PRIVATE-TITLE', pr_body='PRIVATE-BODY'))
    out = capfd.readouterr()
    assert len(sent(tmp_path)) == 1, 'THE CREATE REQUEST WAS SENT MORE THAN ONCE'
    assert record_paths(out.out) == [] and 'TimeoutExpired' in out.err and 'not retrying' in out.err
    assert 'PRIVATE' not in out.out + out.err


def test_next_run_after_an_unclear_create_makes_no_second_pr(world, tmp_path, monkeypatch, capfd):
    """The first run may have made a PR, then stopped before dev moved. The next run reuses it."""
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world), status='502 Bad Gateway', exit_code=1)

    def refused(plan_):
        raise land.Refused('made-up push refusal')

    stopped = run_branch(world, push_dev=refused)
    assert stopped == 2 and len(sent(tmp_path)) == 1
    (tmp_path / 'listed').write_text('[{"number": 999, "url": "https://github.com/tpurtell/cuteafd/pull/999"}]')
    landed(world, run_branch(world))
    out = capfd.readouterr()
    assert len(sent(tmp_path)) == 1, 'THE CREATE REQUEST WAS SENT MORE THAN ONCE'
    assert 'reusing existing open PR' in out.err and record_paths(out.out) == []
    # Once dev has the commit, another run stops before any PR step, and a resume skips that step.
    assert run_branch(world) == 2
    assert run_branch(world, resume_promotion=True) == 0
    assert len(sent(tmp_path)) == 1, 'THE CREATE REQUEST WAS SENT MORE THAN ONCE'
    assert record_paths(capfd.readouterr().out) == []


@pytest.mark.parametrize('failure', ['mkstemp', 'write'])
def test_record_that_cannot_be_saved_never_changes_the_landing(world, tmp_path, monkeypatch, capfd, failure):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world))

    def broken(*args, **kwargs):
        raise OSError('made-up failure')

    if failure == 'mkstemp':
        monkeypatch.setattr(land.tempfile, 'mkstemp', broken)
    else:
        monkeypatch.setattr(land.json, 'dump', broken)
    landed(world, run_branch(world))
    out = capfd.readouterr()
    assert record_paths(out.out) == [] and 'no landing record (OSError)' in out.err
    assert not list(tmp_path.glob('land-pr-record-*'))
    assert f'landed branch work/agy/demo (https://github.com/tpurtell/cuteafd/pull/999): dev {world.head}' in out.out


def test_promotion_failure_keeps_the_record_and_todays_exit_code(world, tmp_path, monkeypatch, capfd):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world))

    def failed(hosts, targets):
        raise land.Refused('made-up promotion failure')

    monkeypatch.setattr(land, 'promote', failed)
    assert run_branch(world) == 3
    out = capfd.readouterr()
    assert len(record_paths(out.out)) == 1 and 'promotion FAILED' in out.err


def test_unconfirmed_push_gets_no_record(world, tmp_path, monkeypatch, capfd):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world))

    def unclear(plan_):
        raise land.PostPushError('made-up unclear push')

    rc = run_branch(world, push_dev=unclear)
    assert rc == 1
    assert record_paths(capfd.readouterr().out) == [], 'RECORD BEFORE DEV WAS CONFIRMED'
    assert not list(tmp_path.glob('land-pr-record-*'))


# The real main(), with its real lock, in its own process. `broken` breaks a stream at a chosen point.
LANDING_CHILD = '''
import importlib.machinery, importlib.util, json, os, sys
from pathlib import Path
from types import SimpleNamespace
c = json.loads(sys.argv[1])
loader = importlib.machinery.SourceFileLoader('land_pr', c['script'])
land = importlib.util.module_from_spec(importlib.util.spec_from_loader('land_pr', loader))
sys.modules['land_pr'] = land
loader.exec_module(land)
land.REPO, land.BUILDS, land.tempfile.tempdir = Path(c['clone']), Path(c['tmp']) / 'lock/builds', c['record_dir']
real_run, real_push, real_log, real_promote = land.run, land.push_branch_to_dev, land.log, land.promote
real_print_notes = land.print_notes
land.NOTES_TIMEOUT = c['notes_timeout'] or land.NOTES_TIMEOUT

def break_stream():
    reader, writer = os.pipe()
    os.close(reader)
    os.dup2(writer, 2 if c['broken'].startswith('stderr') else 1)
    os.close(writer)

def push(plan):
    dev = real_push(plan)
    if c['broken'] in ('stdout', 'stderr'):
        break_stream()
    return dev

def log(message):
    real_log(message)
    if c['broken'] == 'stderr-after-create' and message.startswith('opened best-effort PR'):
        break_stream()

def promote(hosts, targets):
    (Path(c['tmp']) / 'promotion-ran').touch()
    if c['promote_fails']:
        raise land.Refused('made-up promotion failure')
    return real_promote(hosts, targets)

def unwritable(*args, **kwargs):
    raise OSError('made-up failure')

real_write, line_started = os.write, []

def cut_write(fd, data):
    if fd != 1:
        return real_write(fd, data)
    if line_started:
        raise BlockingIOError  # looks ready, but takes nothing more
    line_started.append(True)
    return real_write(fd, data[:30])

if c['cut']:
    os.write = cut_write  # Python's own stdout doesn't use this

def print_notes(notes):
    if c.get('note_fd') is not None:
        os.dup2(c['note_fd'], 2)  # only the record lines use the test's pipe, not land-pr's own log
    real_print_notes(notes)

def run(args, hosts, **kwargs):
    code = real_run(args, hosts, push_dev=push,
                    fingerprints=lambda head: {'all': c['fingerprint'], 'v4': c['fingerprint']}, **kwargs)
    if c['signal'] is not None:
        os.write(c['signal'], b'x')  # the landing is over
    return code

land.run, land.log, land.promote, land.print_notes = run, log, promote, print_notes
land.parse_args = lambda argv: SimpleNamespace(**c['args'])
land.hosts_for = lambda args: [land.Host(name, Path(c[name]), land.LocalTransport()) for name in ('raptor', 'maxq')]
if c['record'] == 'off':
    land.write_landing_record = lambda plan: None
elif c['record'] == 'unwritable':
    land.tempfile.mkstemp = unwritable
sys.exit(land.main())
'''


def landing_child(world, tmp_path, **changes):
    config = dict(script=str(ROOT / 'scripts/dev/land-pr'), clone=str(world.clone), tmp=str(tmp_path),
                  record_dir=str(tmp_path), raptor=str(world.local), maxq=str(world.remote),
                  args=vars(branch_args(world)), fingerprint=FINGERPRINT, record='on', broken='none',
                  promote_fails=False, signal=None, notes_timeout=None,
                  cut=False)
    return [sys.executable, '-c', LANDING_CHILD, json.dumps({**config, **changes})]


@pytest.mark.parametrize('record,broken,promote_fails,code', [
    # "off" is the result without any record output. 120 is what Python already does for a closed stdout.
    ('off', 'stdout', True, 3), ('on', 'stdout', True, 3), ('unwritable', 'stdout', True, 3),
    ('off', 'stdout', False, 120), ('on', 'stdout', False, 120),
    ('off', 'stderr', False, 0), ('on', 'stderr', False, 0), ('unwritable', 'stderr', False, 0),
    ('bad-reply', 'stderr-after-create', False, 0),
])
def test_broken_output_never_changes_the_exit_code_or_stops_the_landing(
        world, tmp_path, monkeypatch, record, broken, promote_fails, code):
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world, **({'head.sha': 'c' * 40} if record == 'bad-reply' else {})))
    got = subprocess.run(landing_child(world, tmp_path, record=record, broken=broken, promote_fails=promote_fails),
                         stdin=subprocess.DEVNULL, capture_output=True, timeout=60).returncode
    assert git(world.origin, 'rev-parse', 'dev') == world.head, 'THE RECORD OUTPUT STOPPED THE LANDING'
    assert got == code, 'THE RECORD OUTPUT CHANGED THE EXIT CODE'
    if not promote_fails:
        assert link(world.local) == link(world.remote) == world.head


def long_dir(tmp_path):
    """A folder whose record line is longer than a 4096-byte pipe."""
    path = str(tmp_path)
    while len(path) < 4060:
        path += '/' + 'd' * min(200, 4060 - len(path) - 1 or 1)
    os.makedirs(path)
    return path


def record_path(output):
    """The rule for whoever reads the line: the whole line, with its newline, or nothing."""
    match = re.search(rb'(?m)^landing-record-file: (/[^\n]*/land-pr-record-[^/\n]+\.json)\n', output)
    return match and Path(os.fsdecode(match[1]))


@pytest.mark.parametrize('promote_fails', [False, True])
@pytest.mark.parametrize('pipe,stream', [
    ('full', 'path'), ('partly-full', 'path'), ('shared', 'path'), ('long-path', 'path'),
    ('full', 'warning'), ('partly-full', 'warning'), ('shared', 'warning'),
])
def test_blocked_record_output_can_only_delay_the_exit(
        world, tmp_path, monkeypatch, pipe, stream, promote_fails):
    """This test owns the pipe. While the record line is blocked, the landing is over and unlocked."""
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world))
    changes = dict(promote_fails=promote_fails, record='on' if stream == 'path' else 'unwritable',
                   notes_timeout=60)  # so that it stays blocked for the whole check
    reader, writer = os.pipe()
    signal_reader, signal_writer = os.pipe()
    size = fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)
    filler = child = None
    try:
        if pipe == 'long-path':
            # The line is longer than the whole empty pipe, so the write blocks part of the way through.
            changes['record_dir'] = long_dir(tmp_path)
        elif pipe == 'shared':
            filler = subprocess.Popen(['cat', '/dev/zero'], stdout=writer, stderr=subprocess.DEVNULL)
        else:
            os.write(writer, b'x' * (size if pipe == 'full' else size - 10))  # 10 bytes are too few for a line
        # land-pr's own log also uses stderr, so for a warning the child swaps in the pipe at the end.
        streams = {'stdout': writer if stream == 'path' else subprocess.DEVNULL, 'stderr': subprocess.DEVNULL}
        if stream == 'warning':
            changes['note_fd'] = writer
        argv = landing_child(world, tmp_path, signal=signal_writer, **changes)
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, pass_fds=(signal_writer, writer), **streams)
        os.close(signal_writer)
        signal_writer = None
        finished = select.select([signal_reader], [], [], 20)[0] and os.read(signal_reader, 1) == b'x'
        assert finished, 'THE RECORD OUTPUT STOPPED THE LANDING'
        assert (tmp_path / 'promotion-ran').exists() and git(world.origin, 'rev-parse', 'dev') == world.head
        expected = 'a' * 40 if promote_fails else world.head
        assert link(world.local) == link(world.remote) == expected
        with pytest.raises(subprocess.TimeoutExpired):  # it really is blocked
            child.wait(timeout=1)
        with open(tmp_path / 'lock/land-pr.lock', 'a') as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = False
            except BlockingIOError:
                locked = True
        assert not locked, 'THE RECORD OUTPUT HELD THE LANDING LOCK'
        # Once the pipe is read, the whole line arrives and the exit code is the normal one.
        if filler is not None:
            filler.kill()
            filler.wait()
        os.close(writer)
        writer = None
        output = b''
        while chunk := os.read(reader, 65536):
            output += chunk
        assert child.wait(timeout=20) == (3 if promote_fails else 0), 'THE RECORD OUTPUT CHANGED THE EXIT CODE'
        if stream == 'path':
            # The filler can leave its bytes on the same line.
            path = record_path(output[output.index(b'landing-record-file: '):])
            assert json.loads(path.read_bytes())['pr'] == 999
            assert pipe != 'long-path' or len(os.fsencode(path)) + len('landing-record-file: \n') > size
        else:
            assert b'land-pr: warning: no landing record (OSError)' in output
    finally:
        for process in (child, filler):
            if process is not None and process.poll() is None:
                process.kill()
                process.wait()
        for fd in (reader, writer, signal_reader, signal_writer):
            if fd is not None:
                os.close(fd)


class PipeStream:
    def __init__(self, fd):
        self.fd = fd

    def fileno(self):
        return self.fd


def test_short_writes_still_print_every_whole_line(monkeypatch):
    reader, writer = os.pipe()
    real_write = os.write
    monkeypatch.setattr(land.os, 'write', lambda fd, data: real_write(fd, data[:7]))
    lines = ['landing-record-file: /tmp/land-pr-record-x.json', 'land-pr: warning: a second line']
    land.print_notes([(PipeStream(writer), line) for line in lines])
    os.close(writer)
    output = os.read(reader, 65536)
    os.close(reader)
    assert output == ''.join(line + '\n' for line in lines).encode(), 'THE RECORD LINE WAS CUT SHORT'


def test_failed_flush_skips_the_record_lines_even_if_the_output_is_ready_again(monkeypatch):
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    size = fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)
    os.write(writer, b'x' * size)
    normal = open(writer, 'w', encoding='ascii')
    normal.write('landed branch x\n')
    failed = []

    class Stdout:
        def flush(self):
            try:
                normal.flush()
            except BlockingIOError as error:  # a real failure, which leaves the text in the buffer
                failed.append(error)
                assert os.read(reader, size) == b'x' * size  # now the output is ready again
                raise

    with monkeypatch.context() as patch:
        patch.setattr(land.sys, 'stdout', Stdout())
        land.print_notes([(PipeStream(writer), 'landing-record-file: /tmp/land-pr-record-x.json')])
    normal.close()  # as Python does when it exits
    output = os.read(reader, 65536)
    os.close(reader)
    assert len(failed) == 1
    assert output == b'landed branch x\n', 'A RECORD LINE WAS PRINTED AFTER A FAILED FLUSH'


def test_waiting_for_output_stops_in_time_without_using_the_cpu(monkeypatch):
    assert land.NOTES_TIMEOUT == 5
    monkeypatch.setattr(land, 'NOTES_TIMEOUT', 1)
    reader, writer = os.pipe()
    size = fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 4096)
    os.write(writer, b'x' * size)
    started, cpu = time.monotonic(), time.process_time()
    land.print_notes([(PipeStream(writer), 'first'), (PipeStream(writer), 'second')])
    waited, used = time.monotonic() - started, time.process_time() - cpu
    assert os.get_blocking(writer), 'THE OUTPUT FLAGS CHANGED'
    os.close(writer)
    assert os.read(reader, 65536) == b'x' * size and os.read(reader, 1) == b''
    os.close(reader)
    assert 0.9 < waited < 4  # one total for both lines
    assert used < 0.3, 'THE RECORD OUTPUT USED THE CPU WHILE WAITING'


@pytest.mark.parametrize('pipe,promote_fails', [('full', True), ('unfinished', True), ('cut', True), ('cut', False)])
def test_output_that_is_never_ready_ends_after_five_seconds(world, tmp_path, monkeypatch, pipe, promote_fails):
    """Nothing reads this pipe. land-pr must stop waiting, with today's exit code and no usable path."""
    # A successful landing's normal output already blocks on a full pipe today, so that case isn't here.
    seed_local_branch(world)
    fake_create(tmp_path, monkeypatch, reply(world))
    reader, writer = os.pipe()
    changes = dict(cut=pipe == 'cut')
    size = fcntl.fcntl(writer, fcntl.F_SETPIPE_SZ, 65536 if pipe == 'cut' else 4096)
    if pipe == 'full':
        os.write(writer, b'x' * size)
    elif pipe == 'unfinished':  # a nonblocking pipe takes only the first part of a long line
        os.set_blocking(writer, False)
        changes['record_dir'] = long_dir(tmp_path)
    blocking = os.get_blocking(writer)
    started = time.monotonic()
    got = None
    try:
        got = subprocess.run(landing_child(world, tmp_path, promote_fails=promote_fails, **changes),
                             stdin=subprocess.DEVNULL, stdout=writer, stderr=subprocess.DEVNULL, timeout=25).returncode
    except subprocess.TimeoutExpired:
        pass
    waited = time.monotonic() - started
    assert got is not None, 'THE RECORD OUTPUT PASSED ITS TIME LIMIT'
    assert got == (3 if promote_fails else 0), 'THE RECORD OUTPUT CHANGED THE EXIT CODE'
    assert 5 <= waited and os.get_blocking(writer) == blocking
    os.close(writer)
    output = b''
    while chunk := os.read(reader, 65536):
        output += chunk
    os.close(reader)
    assert git(world.origin, 'rev-parse', 'dev') == world.head and (tmp_path / 'promotion-ran').exists()
    if pipe != 'full':
        assert b'landing-record-file: /' in output and (promote_fails or b'landed branch' in output)
        assert not output.endswith(b'\n') and output.rindex(b'landing-record-file: ') > output.rfind(b'\n'), \
            'OTHER OUTPUT FOLLOWED AN UNFINISHED RECORD LINE'
    assert record_path(output) is None, 'AN UNFINISHED PATH COULD BE USED'
