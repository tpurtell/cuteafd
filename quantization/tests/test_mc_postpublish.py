"""Post-publish transfer never copies or downloads checkpoint payloads."""
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mc_postpublish as post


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
    (Path(staged['repo']) / 'snapshots' / ('a' * 40) / 'cuteafd-mc.json').write_text('{}')
    # The extra fixture marker is itself part of this test's verified inventory.
    staged['files']['cuteafd-mc.json'] = dict(bytes=2, sha256=hashlib.sha256(b'{}').hexdigest())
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
        assert len(calls) == 3
    for command in calls:
        assert '--require-ready' in command
        if budget is None:
            assert '--coordinator-weight-budget-gib' not in command
        else:
            assert command[command.index('--coordinator-weight-budget-gib') + 1] == str(budget)


@pytest.fixture
def scratch_package(tmp_path, staged_inputs, monkeypatch):
    """Create a tiny real stage/import/verify chain, not a fabricated success marker."""
    import shutil

    monkeypatch.setattr(Path, 'home', lambda: tmp_path)
    monkeypatch.setattr(post, 'SPARKNEST_HUB', tmp_path / 'sparknest/hub')
    monkeypatch.setattr(post, 'current_jobs', lambda: [])
    run = tmp_path / 'Developer/cuteafd/peerswarm.state/work/scratch/mcq-run/full'
    run.mkdir(parents=True)
    root = run / 'output'
    staged_inputs['package'].rename(root)
    staged_inputs['package'] = root
    packet = post.load(staged_inputs['packet_path'])
    packet.update(schema='cuteafd-mcq-postpublish-packet-v1', revision='a' * 40, receipt_sha256='b' * 64)
    dump(staged_inputs['packet_path'], packet)
    audit = post.load(staged_inputs['audit_path'])
    attrs = staged_inputs['attributes'].read_bytes()
    audit['files']['.gitattributes']['git_blob'] = hashlib.sha1(f'blob {len(attrs)}\0'.encode() + attrs).hexdigest()
    audit.update(schema='cuteafd-mcq-postpublish-audit-v1', token=False, receipt_sha256='b' * 64,
                 packet_sha256=post.sha256_file(staged_inputs['packet_path']))
    dump(staged_inputs['audit_path'], audit)
    staged = post.stage(**staged_inputs)
    repo = post.SPARKNEST_HUB / Path(staged['repo']).name
    repo.parent.mkdir(parents=True)
    shutil.copytree(staged['repo'], repo, symlinks=True, copy_function=os.link)
    snapshot = repo / 'snapshots' / staged['commit']
    stage_receipt = staged_inputs['receipt_path']
    imported = tmp_path / 'import.json'
    verification = tmp_path / 'verify.json'
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            result = dict(job=123)
        elif len(calls) == 2:
            result = dict(job=dict(finished=True, cancelled=False, error=None),
                          **{'import': dict(copied_bytes=0, errors=[], cancelled=False)})
        else:
            result = dict(fits=True, config_error=None, missing_shards=[], numerics_deviations=[], hints=[])
        return SimpleNamespace(returncode=0, stderr='', stdout=json.dumps(result))

    with monkeypatch.context() as mp:
        mp.setattr(post.subprocess, 'run', fake_run)
        post.import_staged(stage_receipt, imported)
        post.verify(stage_receipt, imported, post.SPARKNEST_HUB, '/planner', '/PROGRAMS.json', '/v4', verification)
    script = tmp_path / 'remaining-script.py'
    script.write_text('independent producer')
    dependencies = tmp_path / 'dependencies.json'
    post.dependency_check([root], {post.socket.gethostname(): [str(script)]}, dependencies)
    inputs = dict(verify_receipt=verification, roots=[root], receipt_path=tmp_path / 'cleanup.json',
                  protected=[tmp_path / 'protected'], dependency_receipt=dependencies, stage_receipt=stage_receipt,
                  import_receipt=imported, packet=staged_inputs['packet_path'], audit=staged_inputs['audit_path'])
    return SimpleNamespace(inputs=inputs, root=root, run=run, snapshot=snapshot,
                           source=root / 'weight.safetensors', target=snapshot / 'weight.safetensors',
                           script=script, stage_destination=staged_inputs['destination'])


def test_scratch_exact_mcq_package_dry_run_then_apply(scratch_package, tmp_path):
    p = scratch_package
    assert p.target.stat().st_ino == p.source.stat().st_ino
    nlink = p.source.stat().st_nlink
    dry = post.cleanup(**p.inputs, dry_run=True)
    assert dry['status'] == 'cleanup-preflight-verified' and p.source.exists()
    assert dry['verified_package_files'] == 1 and dry['removed_last_link_intermediate_bytes'] == 0
    assert post.load(p.inputs['receipt_path']) == dry
    # Apply requires revalidation and a separate receipt, not the dry receipt.
    inputs = dict(p.inputs, receipt_path=tmp_path / 'applied.json')
    result = post.cleanup(**inputs, apply=True)
    assert result['status'] == 'owned-intermediates-removed' and not p.root.exists()
    assert p.target.read_bytes() == b'checkpoint bytes' and p.target.stat().st_nlink == nlink - 1
    assert p.run.exists() and p.stage_destination.exists()
    assert result['removed_last_link_intermediate_bytes'] == 0


@pytest.mark.parametrize('case', ['parent', 'mixed', 'wrong-root', 'no-mode', 'no-stage', 'symlink-root', 'extra',
                                  'missing', 'extra-dir', 'symlink-file', 'symlink-dir', 'snapshot-copy', 'changed-bytes', 'stage-mismatch',
                                  'packet-mismatch', 'import-mismatch', 'snapshot-outside', 'protected', 'active-job',
                                  'stale-dependency', 'changed-dependency'])
def test_scratch_cleanup_refuses_unproved_scope_or_payload(scratch_package, case, monkeypatch):
    p, inputs = scratch_package, dict(scratch_package.inputs, dry_run=True)
    if case == 'parent':
        inputs['roots'] = [p.run]
    elif case == 'mixed':
        inputs['roots'].append(p.stage_destination)
    elif case == 'wrong-root':
        other = p.run / 'other-output'
        other.mkdir()
        inputs['roots'] = [other]
    elif case == 'no-mode':
        del inputs['dry_run']
    elif case == 'no-stage':
        del inputs['stage_receipt']
    elif case == 'symlink-root':
        link = p.run / 'alias'
        link.symlink_to(p.root, target_is_directory=True)
        inputs['roots'] = [link]
    elif case == 'extra':
        (p.root / 'unpublished.tmp').write_bytes(b'keep me')
    elif case == 'missing':
        p.source.unlink()
    elif case == 'extra-dir':
        (p.root / 'unknown').mkdir()
    elif case == 'symlink-dir':
        (p.root / 'unknown').symlink_to(p.snapshot, target_is_directory=True)
    elif case == 'symlink-file':
        p.source.unlink()
        p.source.symlink_to(p.target)
    elif case == 'snapshot-copy':
        # Equal bytes and additional local links are not proof of *this* inode
        # remaining in the published snapshot.
        blob = p.target.resolve()
        raw = blob.read_bytes()
        blob.unlink()
        blob.write_bytes(raw)
    elif case == 'changed-bytes':
        # Same length and same inode is still not enough.
        p.source.write_bytes(b'x' * len(b'checkpoint bytes'))
    elif case in ('stage-mismatch', 'packet-mismatch', 'import-mismatch'):
        path = inputs[{'stage-mismatch': 'stage_receipt', 'packet-mismatch': 'packet', 'import-mismatch': 'import_receipt'}[case]]
        path.write_text(path.read_text() + '\n')
    elif case == 'snapshot-outside':
        verification = post.load(inputs['verify_receipt'])
        verification['snapshot'] = str(p.stage_destination)
        dump(inputs['verify_receipt'], verification)
    elif case == 'protected':
        inputs['protected'] = [p.source]
    elif case == 'active-job':
        monkeypatch.setattr(post, 'current_jobs', lambda: [dict(id=99, status='running', unit_name='other.service',
                                                               command=f'consume {p.run}')])
    elif case == 'stale-dependency':
        dep = post.load(inputs['dependency_receipt'])
        dep['checked_at'] -= 3601
        dump(inputs['dependency_receipt'], dep)
    elif case == 'changed-dependency':
        p.script.write_text('changed')
    with pytest.raises(ValueError):
        post.cleanup(**inputs)
    assert p.root.exists() and not inputs['receipt_path'].exists()


def test_scratch_cleanup_refuses_open_published_inode(scratch_package):
    p = scratch_package
    with p.target.open('rb'):
        with pytest.raises(ValueError, match='still holds package inode'):
            post.cleanup(**p.inputs, dry_run=True)
    assert p.source.exists() and not p.inputs['receipt_path'].exists()


def test_scratch_apply_rechecks_after_receipt(scratch_package, monkeypatch):
    p = scratch_package
    checks = 0

    def jobs():
        nonlocal checks
        checks += 1
        return [] if checks == 1 else [dict(id=99, status='running', unit_name='other.service', workdir=str(p.run))]

    monkeypatch.setattr(post, 'current_jobs', jobs)
    with pytest.raises(ValueError, match='active job'):
        post.cleanup(**p.inputs, apply=True)
    assert p.source.exists() and post.load(p.inputs['receipt_path'])['status'] == 'cleanup-started'


def test_scratch_cleanup_refuses_parent_symlink(scratch_package):
    p = scratch_package
    alias = p.run.parent / 'alias'
    alias.symlink_to(p.run, target_is_directory=True)
    with pytest.raises(ValueError, match='unsafe'):
        post.cleanup(**dict(p.inputs, roots=[alias / 'output']), dry_run=True)
    assert p.root.exists() and not p.inputs['receipt_path'].exists()


def test_scratch_cleanup_refuses_symlink_proof(scratch_package):
    p = scratch_package
    alias = p.run / 'stage-alias.json'
    alias.symlink_to(p.inputs['stage_receipt'])
    with pytest.raises(ValueError, match='canonical file'):
        post.cleanup(**dict(p.inputs, stage_receipt=alias), dry_run=True)
    assert p.root.exists() and not p.inputs['receipt_path'].exists()


def test_scratch_cleanup_checks_exact_job_identity(scratch_package, monkeypatch):
    p = scratch_package
    monkeypatch.setenv('PEERSWARM_JOB_ID', '42')
    monkeypatch.setenv('PEERSWARM_JOB_UNIT', 'own.service')
    job = dict(id=42, status='running', unit_name='own.service', command=str(p.root))
    monkeypatch.setattr(post, 'current_jobs', lambda: [job])
    post.check_jobs(p.root, p.run.parent.parent)
    job['unit_name'] = 'other.service'
    with pytest.raises(ValueError, match='active job'):
        post.check_jobs(p.root, p.run.parent.parent)


def test_scratch_cleanup_refuses_truncated_job_inventory(monkeypatch):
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


def test_scratch_cleanup_accepts_a_hash_verified_package_and_records_the_loader(scratch_package, tmp_path, monkeypatch):
    p = scratch_package
    assert post.load(p.inputs['verify_receipt'])['loader'] == 'passed'
    # the same chain verified without the loader
    monkeypatch.setattr(post.subprocess, 'run', lambda *a, **k: pytest.fail('no planner may be run'))
    hashes = tmp_path / 'verify-hashes.json'
    receipt = post.verify(p.inputs['stage_receipt'], p.inputs['import_receipt'], post.SPARKNEST_HUB,
                          receipt_path=hashes)
    assert receipt['status'] == 'imported-hashes-verified'
    inputs = dict(p.inputs, verify_receipt=hashes)
    dry = post.cleanup(**inputs, dry_run=True)
    assert dry['status'] == 'cleanup-preflight-verified' and dry['loader'] == 'not run' and p.source.exists()
    result = post.cleanup(**dict(inputs, receipt_path=tmp_path / 'applied.json'), apply=True)
    assert result['status'] == 'owned-intermediates-removed' and result['loader'] == 'not run'
    assert not p.root.exists() and p.target.read_bytes() == b'checkpoint bytes'


def test_scratch_cleanup_refuses_a_hash_receipt_with_a_failed_loader(scratch_package, tmp_path):
    p = scratch_package
    receipt = post.load(p.inputs['verify_receipt'])
    receipt.update(status='imported-hashes-verified', loader='failed')
    forged = dump(tmp_path / 'verify-failed.json', receipt)
    with pytest.raises(ValueError, match='verified imported snapshot required'):
        post.cleanup(**dict(p.inputs, verify_receipt=forged), dry_run=True)
    assert p.source.exists()
