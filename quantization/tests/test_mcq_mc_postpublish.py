"""Post-publish transfer never copies or downloads checkpoint payloads."""
import errno
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import mc_postpublish as post


def dump(path, value):
    path.write_text(json.dumps(value))
    return path


@pytest.fixture
def staged_inputs(tmp_path):
    package = tmp_path / 'package'
    package.mkdir()
    raw = b'checkpoint bytes'
    (package / 'weight.safetensors').write_bytes(raw)
    attrs = tmp_path / 'server-attributes'
    attrs.write_bytes(b'*.safetensors filter=lfs diff=lfs merge=lfs -text\n')
    rows = {'weight.safetensors': dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())}
    rows['.gitattributes'] = dict(bytes=attrs.stat().st_size, sha256=post.sha256_file(attrs))
    packet = dump(tmp_path / 'packet.json', dict(repo_id='owner/model', new_files=rows, copy_files={}, copies={}))
    audit = dump(tmp_path / 'audit.json', dict(repo_id='owner/model', commit='a' * 40,
        status='anonymous-exact-tree-sizes-and-payload-identities-verified', packet_sha256=post.sha256_file(packet),
        files={n: dict(r, storage='lfs' if n.endswith('.safetensors') else 'git') for n, r in rows.items()}))
    return dict(package=package, destination=tmp_path / 'stage', packet_path=packet, audit_path=audit,
                attributes=attrs, receipt_path=tmp_path / 'stage-receipt.json')


def test_stage_is_hardlinks_and_standard_cache_layout(staged_inputs):
    result = post.stage(**staged_inputs)
    repo = Path(result['repo'])
    path = repo / 'snapshots' / ('a' * 40) / 'weight.safetensors'
    assert path.is_symlink()
    assert path.stat().st_ino == (staged_inputs['package'] / path.name).stat().st_ino
    assert (repo / 'refs/main').read_text() == 'a' * 40
    assert result['copied_bytes'] == result['fetched_bytes'] == 0
    assert not (repo / 'snapshots' / ('a' * 40) / 'stage-receipt.json').exists()


def test_identical_files_share_canonical_inode_and_pass_import(staged_inputs, monkeypatch):
    source = staged_inputs['package'] / 'weight.safetensors'
    duplicate = staged_inputs['package'] / 'duplicate.safetensors'
    duplicate.write_bytes(source.read_bytes())
    assert duplicate.stat().st_ino != source.stat().st_ino
    packet = post.load(staged_inputs['packet_path'])
    packet['new_files'][duplicate.name] = packet['new_files'][source.name]
    dump(staged_inputs['packet_path'], packet)
    audit = post.load(staged_inputs['audit_path'])
    audit['files'][duplicate.name] = audit['files'][source.name]
    audit['packet_sha256'] = post.sha256_file(staged_inputs['packet_path'])
    dump(staged_inputs['audit_path'], audit)
    result = post.stage(**staged_inputs)
    a, b = (result['files'][n] for n in (source.name, duplicate.name))
    assert a['inode'] == b['inode'] == duplicate.stat().st_ino
    assert a['source'] == b['source'] == str(duplicate)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        raw = dict(job=123) if len(calls) == 1 else dict(
            job=dict(finished=True, cancelled=False, error=None),
            **{'import': dict(copied_bytes=0, errors=[], cancelled=False)})
        return SimpleNamespace(stdout=json.dumps(raw))
    monkeypatch.setattr(post.subprocess, 'run', run)
    imported = post.import_staged(staged_inputs['receipt_path'], staged_inputs['receipt_path'].parent / 'import.json')
    assert imported['status'] == 'offline-no-copy-imported'


def test_missing_or_changed_payload_fails_before_creating_stage(staged_inputs):
    (staged_inputs['package'] / 'weight.safetensors').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='differs'):
        post.stage(**staged_inputs)
    assert not staged_inputs['destination'].exists()


def test_hardlink_failure_never_falls_back_to_copy(staged_inputs, monkeypatch):
    def fail(*args):
        raise OSError(18, 'cross-device link')
    monkeypatch.setattr(os, 'link', fail)
    with pytest.raises(OSError):
        post.stage(**staged_inputs)
    assert not staged_inputs['receipt_path'].exists()


def test_invalid_published_path_rejected(staged_inputs):
    packet = post.load(staged_inputs['packet_path'])
    packet['new_files']['../escape'] = packet['new_files']['weight.safetensors']
    dump(staged_inputs['packet_path'], packet)
    audit = post.load(staged_inputs['audit_path'])
    audit['packet_sha256'] = post.sha256_file(staged_inputs['packet_path'])
    audit['files']['../escape'] = audit['files']['weight.safetensors']
    dump(staged_inputs['audit_path'], audit)
    with pytest.raises(ValueError, match='invalid published'):
        post.stage(**staged_inputs)


@pytest.mark.parametrize('copied,errors', [(0, []), (1, []), (0, ['failed'])])
def test_import_hardcodes_offline_no_copy_and_checks_zero_bytes(staged_inputs, monkeypatch, copied, errors):
    post.stage(**staged_inputs)
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        result = dict(job=123) if len(calls) == 1 else dict(
            job=dict(finished=True, cancelled=False, error=None),
            **{'import': dict(copied_bytes=copied, errors=errors, cancelled=False)})
        return SimpleNamespace(stdout=json.dumps(result))
    monkeypatch.setattr(post.subprocess, 'run', run)
    receipt = staged_inputs['receipt_path'].parent / 'import-receipt.json'
    if copied or errors:
        with pytest.raises(ValueError, match='did not complete'):
            post.import_staged(staged_inputs['receipt_path'], receipt)
    else:
        result = post.import_staged(staged_inputs['receipt_path'], receipt, nest='/installed/bin/nest')
        assert calls[0][0] == calls[1][0] == '/installed/bin/nest'
        assert result['status'] == 'offline-no-copy-imported'
        assert result['fetched_bytes'] == result['copied_bytes'] == 0
    assert '--offline' in calls[0] and '--no-copy' in calls[0]
    assert '--copy' not in calls[0] and '--spread' not in calls[0]


@pytest.mark.parametrize('receipt', [
    dict(status='verification-running'),
    dict(status='verification-running', loader='not run'),
    dict(status='imported-hashes-verified', loader='failed'),         # a loader that ran must have passed
    dict(status='imported-hashes-verified'),                          # hashes only, without the loader state
    dict(status='imported-hashes-and-readiness-verified', loader='not run'),
], ids=['running', 'running-no-loader', 'loader-failed', 'no-loader-state', 'readiness-without-loader'])
def test_cleanup_never_accepts_unverified_receipt(tmp_path, receipt):
    receipt = dump(tmp_path / 'verify.json', receipt)
    with pytest.raises(ValueError, match='verified imported'):
        post.cleanup(receipt, [tmp_path], tmp_path / 'clean.json', [], tmp_path / 'dependencies.json')


def test_cleanup_rejects_shared_stores_and_protected_roots(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    builds = tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds'
    builds.mkdir(parents=True)
    receipt = dump(tmp_path / 'verify.json', dict(status='imported-hashes-and-readiness-verified', snapshot='/mnt/sparknest/model'))
    for root, protected in [(builds, []), (tmp_path / '.cache/cuteafd/instances', []), (builds / 'active', [builds / 'active/input'])]:
        with pytest.raises(ValueError, match='unsafe or protected'):
            post.cleanup(receipt, [root], tmp_path / 'clean.json', protected, tmp_path / 'dependencies.json')


def test_cleanup_separates_retained_payload_and_last_links(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    root = tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds/owned'
    root.mkdir(parents=True)
    (root / 'retained.safetensors').write_bytes(b'payload')
    os.link(root / 'retained.safetensors', tmp_path / 'sparknest-owned')
    (root / 'intermediate.bin').write_bytes(b'temporary')
    os.link(root / 'intermediate.bin', root / 'second-link.bin')
    (root / 'proof.json').write_text('{}')
    receipt = dump(tmp_path / 'verify.json', dict(status='imported-hashes-and-readiness-verified', snapshot='/mnt/sparknest/model'))
    script = tmp_path / 'remaining-script.py'
    script.write_text('unrelated source')
    dependencies = tmp_path / 'dependencies.json'
    post.dependency_check([root], {post.socket.gethostname(): [str(script)]}, dependencies)
    result = post.cleanup(receipt, [root], tmp_path / 'clean.json', [], dependencies)
    assert result['logical_unlinked_bytes'] == 7 + 9 + 9 + 2
    assert result['retained_hardlink_payload_bytes'] == 7
    assert result['removed_last_link_intermediate_bytes'] == 11
    assert result['observed_free_delta_bytes'] == result['free_after'] - result['free_before']
    assert (tmp_path / 'sparknest-owned').read_bytes() == b'payload'
    assert (Path(result['retained']) / '0/proof.json').read_text() == '{}'
    assert not root.exists()


def test_dependency_check_rejects_referenced_roots(tmp_path):
    script = tmp_path / 'assembly.py'
    root = tmp_path / 'to-remove'
    script.write_text('source = ' + str(root / 'export'))
    receipt = tmp_path / 'dependencies.json'
    with pytest.raises(ValueError, match='references cleanup root'):
        post.dependency_check([root], {post.socket.gethostname(): [str(script)]}, receipt)
    assert not receipt.exists()
    with pytest.raises(ValueError, match='nonempty'):
        post.dependency_check([root], {}, receipt)


def test_dependency_symlink_inside_build_root_cannot_survive(tmp_path):
    root = tmp_path / 'build'
    root.mkdir()
    script = tmp_path / 'build-next.py'
    script.write_text('independent producer')
    alias = root / 'assembly.py'
    alias.symlink_to(script)
    with pytest.raises(ValueError, match='dependency input inside cleanup root'):
        post.dependency_check([root], {post.socket.gethostname(): [str(alias)]})
    post.dependency_check([root], {post.socket.gethostname(): [str(script)]})


def test_build_root_symlink_ancestor_rejected_at_dependency_check_and_cleanup(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    builds = tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds'
    builds.mkdir(parents=True)
    (builds / 'alias').symlink_to(tmp_path, target_is_directory=True)
    root = builds / 'alias/owned'
    root.mkdir()
    script = tmp_path / 'owned/remaining.py'
    script.write_text('local input')
    proof = tmp_path / 'dependencies.json'
    receipt = dump(tmp_path / 'verify.json', dict(status='imported-hashes-and-readiness-verified', snapshot='/mnt/sparknest/model'))
    with pytest.raises(ValueError, match='unsafe or protected'):
        post.cleanup(receipt, [root], tmp_path / 'clean.json', [], proof, dry_run=True)
    with pytest.raises(ValueError, match='dependency input inside cleanup root'):
        post.dependency_check([root], {post.socket.gethostname(): [str(script)]}, proof)
    assert script.exists() and not proof.exists()


@pytest.mark.parametrize('via', ['relative', 'absolute', 'parent'])
def test_build_preflight_rechecks_intermediate_dependency_links(tmp_path, monkeypatch, via):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    builds = tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds'
    root = builds / 'owned'
    root.mkdir(parents=True)
    script = builds / 'remaining.py'
    script.write_text('unchanged producer')
    alias = builds / 'alias'
    (builds / 'owned-next').mkdir()
    alias.symlink_to('owned-next/../remaining.py')
    proof = tmp_path / 'dependencies.json'
    post.dependency_check([root], {post.socket.gethostname(): [str(alias)]}, proof)
    post.check_dependency_receipt([root], proof)
    alias.unlink()
    if via == 'parent':
        alias.symlink_to('owned/../remaining.py')
    else:
        (root / 'out').symlink_to('../remaining.py')
        alias.symlink_to(root / 'out' if via == 'absolute' else 'owned/out')
    assert alias.resolve(strict=True) == script
    receipt = dump(tmp_path / 'verify.json', dict(status='imported-hashes-and-readiness-verified', snapshot='/mnt/sparknest/model'))
    with pytest.raises(ValueError, match='dependency input inside cleanup root'):
        post.cleanup(receipt, [root], tmp_path / 'clean.json', [], proof, dry_run=True)
    assert alias.exists() and not (tmp_path / 'clean.json').exists()


@pytest.mark.parametrize('change', ['status', 'roots', 'stale', 'input'])
def test_cleanup_requires_matching_unchanged_dependency_proof(tmp_path, monkeypatch, change):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    root = tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds/owned'
    root.mkdir(parents=True)
    script = tmp_path / 'assembly.py'
    script.write_text('independent producer')
    receipt = dump(tmp_path / 'verify.json', dict(status='imported-hashes-and-readiness-verified', snapshot='/mnt/sparknest/model'))
    dependencies = tmp_path / 'dependencies.json'
    proof = post.dependency_check([root], {post.socket.gethostname(): [str(script)]}, dependencies)
    if change == 'status':
        proof['status'] = 'unchecked'
    elif change == 'roots':
        proof['roots'] = []
    elif change == 'stale':
        proof['checked_at'] -= 3601
    else:
        script.write_text('modified producer')
    dump(dependencies, proof)
    with pytest.raises(ValueError, match='dependency'):
        post.cleanup(receipt, [root], tmp_path / 'clean.json', [], dependencies)
    assert root.exists() and not (tmp_path / 'clean-retained').exists()


def test_inherited_alias_is_same_inode_without_payload_copy(staged_inputs, tmp_path):
    packet = post.load(staged_inputs['packet_path'])
    row = packet['new_files'].pop('weight.safetensors')
    packet['copy_files']['weight.safetensors'] = row
    packet['copies']['weight.safetensors'] = 'parent.safetensors'
    dump(staged_inputs['packet_path'], packet)
    audit = post.load(staged_inputs['audit_path'])
    audit['packet_sha256'] = post.sha256_file(staged_inputs['packet_path'])
    dump(staged_inputs['audit_path'], audit)
    hub = tmp_path / 'hub'
    source = hub / 'parent/snapshots/revision/parent.safetensors'
    source.parent.mkdir(parents=True)
    source.write_bytes((staged_inputs['package'] / 'weight.safetensors').read_bytes())
    inherited = {'weight.safetensors': dict(source=str(source), oid=row['sha256'], **row)}
    staged = post.stage(**staged_inputs, inherited=inherited)
    assert not (Path(staged['repo']) / 'snapshots' / ('a' * 40) / 'weight.safetensors').exists()
    receipt = tmp_path / 'alias.json'
    result = post.alias_inherited(staged_inputs['receipt_path'], hub, receipt, limit=1)
    target = hub / 'models--owner--model/snapshots' / ('a' * 40) / 'weight.safetensors'
    assert target.is_symlink() and target.stat().st_ino == source.stat().st_ino
    assert source.stat().st_nlink == 2
    assert result['copied_bytes'] == result['fetched_bytes'] == 0
    post.alias_inherited(staged_inputs['receipt_path'], hub, receipt)
    assert source.stat().st_nlink == 2


@pytest.mark.parametrize('budget', [None, 94.97021484375])
@pytest.mark.parametrize('hints', [[], ['missing native export']])
def test_verify_uses_qualified_budget_and_rejects_hints(staged_inputs, monkeypatch, budget, hints):
    staged = post.stage(**staged_inputs)
    root = staged_inputs['receipt_path'].parent
    imported = dump(root / 'import.json', dict(status='offline-no-copy-imported',
        stage_sha256=post.sha256_file(staged_inputs['receipt_path'])))
    fixture = Path(__file__).resolve().parents[2] / 'scripts/tests/fixtures/mc-v1/cuteafd-mc.json'
    manifest = post.load(fixture)
    manifest['variants'] = [v for v in manifest['variants'] if v['name'] != 'k6-compact']
    data = json.dumps(manifest).encode()
    (Path(staged['repo']) / 'snapshots' / ('a' * 40) / 'cuteafd-mc.json').write_bytes(data)
    staged['files']['cuteafd-mc.json'] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    dump(staged_inputs['receipt_path'], staged)
    dump(imported, dict(status='offline-no-copy-imported',
        stage_sha256=post.sha256_file(staged_inputs['receipt_path'])))
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps(dict(
            fits=True, config_error=None, missing_shards=[], numerics_deviations=[], hints=hints)))
    monkeypatch.setattr(post.subprocess, 'run', run)
    args = (staged_inputs['receipt_path'], imported, Path(staged['repo']).parent,
        Path('/planner'), Path('/PROGRAMS.json'), Path('/v4'), root / 'verify.json')
    if hints:
        with pytest.raises(ValueError, match='not ready'):
            post.verify(*args, coordinator_weight_budget_gib=budget)
    else:
        assert post.verify(*args, coordinator_weight_budget_gib=budget)['verified_files'] == 3
        assert [cmd[cmd.index('--core-view') + 1] for cmd in calls] == ['original', 'k8-compact']
    for command in calls:
        assert '--require-ready' in command
        if budget is None:
            assert '--coordinator-weight-budget-gib' not in command
        else:
            assert command[command.index('--coordinator-weight-budget-gib') + 1] == str(budget)


def test_job_inventory_refuses_a_truncated_list(monkeypatch):
    monkeypatch.setattr(post.subprocess, 'run',
                        lambda *args, **kwargs: SimpleNamespace(stdout=json.dumps([{}] * 100)))
    with pytest.raises(ValueError, match='complete active job inventory'):
        post.current_jobs()


def _hash_only_chain(staged_inputs):
    """stage + import receipts for a verify without the loader."""
    staged = post.stage(**staged_inputs)
    root = staged_inputs['receipt_path'].parent
    imported = dump(root / 'import.json', dict(status='offline-no-copy-imported',
        stage_sha256=post.sha256_file(staged_inputs['receipt_path'])))
    return staged, imported, root


def test_verify_without_a_planner_proves_hashes_and_records_the_loader_state(staged_inputs, monkeypatch):
    staged, imported, root = _hash_only_chain(staged_inputs)
    monkeypatch.setattr(post.subprocess, 'run', lambda *a, **k: pytest.fail('no planner may be run'))
    receipt = post.verify(staged_inputs['receipt_path'], imported, Path(staged['repo']).parent,
                          receipt_path=root / 'verify.json')
    assert receipt['status'] == 'imported-hashes-verified' and receipt['loader'] == 'not run'
    assert receipt['verified_files'] == len(staged['files']) and receipt['plans'] == {}
    assert receipt['copied_bytes'] == 0 and receipt['fetched_bytes'] == 0
    assert post.load(root / 'verify.json') == receipt and post.verified_loader(receipt) == 'not run'


@pytest.mark.parametrize('damage', ['bytes', 'extra', 'missing', 'stale-import'])
def test_verify_without_a_planner_stays_strict_on_identity_and_hashes(staged_inputs, damage):
    staged, imported, root = _hash_only_chain(staged_inputs)
    snapshot = Path(staged['repo']) / 'snapshots' / staged['commit']
    target = snapshot / 'weight.safetensors'
    if damage == 'bytes':
        content = target.read_bytes()
        blob = target.resolve()
        target.unlink()
        target.write_bytes(bytes(len(content)))            # same size, different bytes
        assert blob.exists()
    elif damage == 'extra':
        (snapshot / 'extra.json').write_text('{}')
    elif damage == 'missing':
        target.unlink()
    else:
        dump(imported, dict(status='offline-no-copy-imported', stage_sha256='0' * 64))
    with pytest.raises(ValueError, match='imported snapshot|no-copy import required'):
        post.verify(staged_inputs['receipt_path'], imported, Path(staged['repo']).parent,
                    receipt_path=root / 'verify.json')
    assert not (root / 'verify.json').exists()


def test_verify_with_a_planner_that_fails_is_refused(staged_inputs, monkeypatch):
    staged, imported, root = _hash_only_chain(staged_inputs)
    monkeypatch.setattr(post.subprocess, 'run',
                        lambda *a, **k: SimpleNamespace(returncode=1, stderr='not servable by this build', stdout=''))
    with pytest.raises(ValueError, match='readiness failed'):
        post.verify(staged_inputs['receipt_path'], imported, Path(staged['repo']).parent,
                    Path('/planner'), Path('/PROGRAMS.json'), Path('/v4'), root / 'verify.json')
    assert post.load(root / 'verify.json')['status'] == 'verification-running'     # never a cleanup authorization
    with pytest.raises(ValueError, match='needs --programs and --v4'):
        post.verify(staged_inputs['receipt_path'], imported, Path(staged['repo']).parent,
                    Path('/planner'), receipt_path=root / 'verify2.json')


def test_stage_pins_the_commit_with_a_keep_ref(staged_inputs):
    repo = Path(post.stage(**staged_inputs)['repo'])
    assert post.keep_ref('a' * 40) == 'keep/cuteafd-aaaaaaaa'
    assert (repo / 'refs/keep/cuteafd-aaaaaaaa').read_text() == 'a' * 40


def test_an_interrupted_stage_is_completed_without_removing_anything(staged_inputs, monkeypatch):
    real = Path.symlink_to

    def crash(self, target):
        raise OSError('killed while linking')

    monkeypatch.setattr(Path, 'symlink_to', crash)
    with pytest.raises(OSError, match='killed'):
        post.stage(**staged_inputs)
    assert not staged_inputs['receipt_path'].exists()
    monkeypatch.setattr(Path, 'symlink_to', real)
    # A ref's temporary file, as a kill while it was written leaves it, is written over.
    partial = next(staged_inputs['destination'].iterdir()) / 'refs/.main.partial'
    partial.parent.mkdir(parents=True)
    partial.write_text('a' * 7)
    repo = Path(post.stage(**staged_inputs)['repo'])
    path = repo / 'snapshots' / ('a' * 40) / 'weight.safetensors'
    assert path.stat().st_ino == (staged_inputs['package'] / path.name).stat().st_ino
    assert (repo / 'refs/main').read_text() == 'a' * 40 and not partial.exists()
    post.stage(**staged_inputs)                                      # a finished stage is accepted as it is


@pytest.mark.parametrize('foreign', ['file', 'other-blob', 'wrong-link', 'wrong-ref'])
def test_a_stage_directory_holding_anything_else_is_refused(staged_inputs, foreign):
    repo = Path(post.stage(**staged_inputs)['repo'])
    if foreign == 'file':
        (repo / 'blobs/stray').write_bytes(b'x')
    elif foreign == 'other-blob':
        blob = next((repo / 'blobs').iterdir())
        content = blob.read_bytes()
        blob.unlink()
        blob.write_bytes(content)                                    # same bytes, another inode: a copy
    elif foreign == 'wrong-link':
        link = repo / 'snapshots' / ('a' * 40) / 'weight.safetensors'
        link.unlink()
        link.symlink_to('../../blobs/elsewhere')
    else:
        (repo / 'refs/main').write_text('b' * 40)
    with pytest.raises(ValueError, match='holds something else'):
        post.stage(**staged_inputs)


def test_an_interrupted_import_waits_on_its_job_and_never_starts_another(staged_inputs, monkeypatch):
    post.stage(**staged_inputs)
    calls = []
    finished = dict(job=dict(finished=True, cancelled=False, error=None),
                    **{'import': dict(copied_bytes=0, errors=[], cancelled=False)})

    def crash_in_wait(command, **kwargs):
        calls.append(command)
        if command[1] == 'jobs':
            raise post.subprocess.TimeoutExpired(command, 7200)
        return SimpleNamespace(stdout=json.dumps(dict(job=123)))

    receipt = staged_inputs['receipt_path'].parent / 'import-receipt.json'
    monkeypatch.setattr(post.subprocess, 'run', crash_in_wait)
    with pytest.raises(post.subprocess.TimeoutExpired):
        post.import_staged(staged_inputs['receipt_path'], receipt)
    assert post.load(receipt)['status'] == 'import-started' and post.load(receipt)['job'] == 123

    def wait(command, **kwargs):
        calls.append(command)
        assert command[1:3] == ['jobs', '123'], 'a second import was started'
        return SimpleNamespace(stdout=json.dumps(finished))

    monkeypatch.setattr(post.subprocess, 'run', wait)
    assert post.import_staged(staged_inputs['receipt_path'], receipt)['status'] == 'offline-no-copy-imported'
    monkeypatch.setattr(post.subprocess, 'run', lambda *a, **k: pytest.fail('a finished import runs nothing'))
    assert post.import_staged(staged_inputs['receipt_path'], receipt)['status'] == 'offline-no-copy-imported'
    assert [c[1] for c in calls] == ['hf', 'jobs', 'jobs']


def test_a_failed_import_is_not_retried(staged_inputs, monkeypatch):
    post.stage(**staged_inputs)
    receipt = staged_inputs['receipt_path'].parent / 'import-receipt.json'
    dump(receipt, dict(status='import-failed', job=5, stage_sha256=post.sha256_file(staged_inputs['receipt_path'])))
    monkeypatch.setattr(post.subprocess, 'run', lambda *a, **k: pytest.fail('nothing may run'))
    with pytest.raises(ValueError, match='did not complete cleanly'):
        post.import_staged(staged_inputs['receipt_path'], receipt)


def test_a_fixed_partial_is_replaced_not_written_through(tmp_path):
    # A hard link left at the fixed temporary name must not carry the write into the file it shares.
    other = tmp_path / 'other'
    other.write_text('keep')
    path = tmp_path / 'refs' / 'main'
    path.parent.mkdir()
    os.link(other, post.partial_name(path))
    post.atomic_bytes(path, b'a' * 40, fixed=True)
    assert path.read_bytes() == b'a' * 40 and other.read_text() == 'keep'
    assert not os.path.lexists(post.partial_name(path))
