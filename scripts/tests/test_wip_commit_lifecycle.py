"""Tests for Item #829 (R2): immutable per-commit WIP source, root, and slot lifecycle.

Verifies the full immutable-per-commit contract across `wip_slot_lifecycle.py`,
`scripts/build/wip-slot-reuse.py`, `scripts/bench/wip-cards.py`, `wip.sh`, and
`cache_gc_multihost` / `cache_gc_host_agent`:
- End-to-end binary integrity: queued/chained jobs targeting commit A's slot ALWAYS
  receive binary A; commit B fails closed without `--auto-name` and derives immutable
  `<name>-<sha8>` with `--auto-name` without mutating commit A's slot.
- `--from-slot` clones ONLY into a fresh slot that does not exist yet (even in
  `wip-slot-reuse.py clone`); a failed compile never destroys an existing good slot.
- `.cuteafd-source-revision == build_revision` is enforced post-build AND in preflight
  on both coordinator (`raptor`) and every Spark host.
- State folder revision isolation refuses to overwrite an existing run's `plan.json`,
  `build-*.json`, `job.json`, or `matrix.json`; `--dry-run` makes zero mutations to
  `<state_dir>`.
- `wip.sh --dry-run` matches live `wip.sh` 100%, and plain `wip.sh --slot X` without
  `--from-slot` enforces the exact same ownership and commit immutability rules.
- Foreign owners, different items, and unattributed legacy roots/slots always fail
  closed even with `--auto-name`.
- Superseded-slot provenance preserves original mtime, 24h grace, and active-item
  protection in `cache_gc_multihost` / `cache_gc_host_agent`.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/lib'))

import wip_slot_lifecycle as lc  # noqa: E402
import cache_gc_host_agent as ha  # noqa: E402
import cache_gc_multihost as mh  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

_CARDS_SPEC = importlib.util.spec_from_file_location('wip_cards', ROOT / 'scripts/bench/wip-cards.py')
cards = importlib.util.module_from_spec(_CARDS_SPEC)
_CARDS_SPEC.loader.exec_module(cards)

_REUSE_SPEC = importlib.util.spec_from_file_location('wip_slot_reuse', ROOT / 'scripts/build/wip-slot-reuse.py')
slot_reuse = importlib.util.module_from_spec(_REUSE_SPEC)
_REUSE_SPEC.loader.exec_module(slot_reuse)

SHA_A = '7310feac992c1111111111111111111111111111'
SHA_B = '166a2f86a212e25517cc61cdef1278b3e6a1f5c9'
SHA_C = '89631682273f9ff7a3f75ea3d152967236ce47fe'


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _init_git_repo(path: Path, *, message: str = 'init') -> str:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    subprocess.run(['git', '-C', str(path), 'config', 'user.email', 'test@example.com'], check=True)
    subprocess.run(['git', '-C', str(path), 'config', 'user.name', 'Test'], check=True)
    (path / 'f.txt').write_text(message + '\n', encoding='utf-8')
    (path / 'run.sh').write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(path), 'add', 'f.txt', 'run.sh'], check=True)
    subprocess.run(['git', '-C', str(path), 'commit', '-q', '-m', message], check=True)
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def _commit_in_repo(path: Path, content: str) -> str:
    (path / 'f.txt').write_text(content + '\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(path), 'commit', '-q', '-am', content], check=True)
    return subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()


def _seal_real_slot(
    root: Path,
    *,
    instance: str,
    slot: str,
    role: str,
    revision: str,
    binary_marker: str,
    generation: str = 'gen-1',
    build_key: str | None = None,
) -> Path:
    """Seal a real verifiable WIP role directory using the real `wip-slot-reuse.py` claim + publish."""
    incoming = root / 'incoming' / f'{slot}.{role}.{generation}'
    ws = incoming / 'workspace'
    art = ws / '.cuteafd-wip'
    art.mkdir(parents=True, exist_ok=True)

    rev_bytes = (revision + '\n').encode('utf-8')
    (ws / '.cuteafd-source-revision').write_bytes(rev_bytes)
    bin_bytes = (binary_marker + '\n').encode('utf-8')
    (art / 'cuteafd').write_bytes(bin_bytes)
    (art / 'libcuteafd_native.so').write_bytes(b'NATIVE:' + bin_bytes)

    art_sums = (
        f'{_sha256_bytes(bin_bytes)}  cuteafd\n'
        f'{_sha256_bytes(b"NATIVE:" + bin_bytes)}  libcuteafd_native.so\n'
    ).encode('utf-8')
    (art / 'ARTIFACT_SHA256SUMS').write_bytes(art_sums)

    src_sums = f'{_sha256_bytes(rev_bytes)}  ./.cuteafd-source-revision\n'.encode('utf-8')
    (incoming / 'SOURCE_SHA256SUMS').write_bytes(src_sums)

    meta = {
        'slot': slot,
        'role': role,
        'wip_instance': instance,
        'wip_root': str(root),
        'source_manifest_sha256': _sha256_bytes(src_sums),
        'artifact_manifest_sha256': _sha256_bytes(art_sums),
    }
    if build_key:
        meta['build_key'] = build_key
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + '\n').encode('utf-8')
    (incoming / 'META.json').write_bytes(meta_bytes)
    (incoming / 'FINGERPRINT').write_text(_sha256_bytes(meta_bytes) + '\n', encoding='utf-8')

    slot_reuse.claim(root, slot, generation)
    slot_reuse.publish(root, slot, role, generation, incoming)
    return root / 'slots' / slot / role


def _write_wip_root(
    builds_dir: Path,
    cache_root: Path,
    *,
    task: str,
    instance: str,
    slot: str,
    revision: str,
    owner: str | None = None,
    item_id: int | None = None,
    requested_instance: str | None = None,
    requested_slot: str | None = None,
    binary_marker: str | None = None,
    sealed: bool = True,
    write_wip_slot_reg: bool = True,
    write_owner_marker: bool = True,
    write_meta_marker: bool = True,
) -> Path:
    root = builds_dir / f'wip-{instance}'
    root.mkdir(parents=True, exist_ok=True)
    if sealed:
        _seal_real_slot(
            root,
            instance=instance,
            slot=slot,
            role='coordinator',
            revision=revision,
            binary_marker=binary_marker or f'BIN:{revision[:12]}',
        )
    if write_owner_marker:
        (root / '.wip-card-owner.json').write_text(json.dumps({'task': task, 'instance': instance}), encoding='utf-8')
    if write_meta_marker:
        meta: dict = {
            'schema': 1,
            'task': task,
            'instance': instance,
            'slot': slot,
            'revision': revision,
        }
        if owner:
            meta['owner'] = owner
        if item_id is not None:
            meta['item_id'] = item_id
        if requested_instance:
            meta['requested_instance'] = requested_instance
        if requested_slot:
            meta['requested_slot'] = requested_slot
        (root / '.wip-card-meta.json').write_text(json.dumps(meta, sort_keys=True), encoding='utf-8')
    if write_wip_slot_reg:
        payload: dict = {'slot': slot, 'wip_instance': instance, 'revision': revision, 'task': task}
        if owner:
            payload['owner'] = owner
        if item_id is not None:
            payload['item_id'] = item_id
        if requested_instance:
            payload['requested_instance'] = requested_instance
        if requested_slot:
            payload['requested_slot'] = requested_slot
        inst_dir = cache_root / 'wip-slots' / instance
        inst_dir.mkdir(parents=True, exist_ok=True)
        (inst_dir / f'{slot}.json').write_text(json.dumps(payload), encoding='utf-8')
        (cache_root / 'wip-slots' / f'{slot}.json').write_text(json.dumps(payload), encoding='utf-8')
    return root


def _patch_build_arms_env(monkeypatch, tmp_path: Path) -> Path:
    builds_dir = tmp_path / 'builds'
    monkeypatch.setattr(cards.cuteafd_paths, 'builds_root', lambda repo=None: builds_dir)
    monkeypatch.setattr(cards.cuteafd_paths, 'cache_root', lambda repo=None: tmp_path)
    monkeypatch.setattr(
        cards.cuteafd_paths, 'builds_anchor',
        lambda p, *a, **kw: (builds_dir, Path(p).relative_to(builds_dir)),
    )
    for name, value in (
        ('build_scopes', {}),
        ('build_lock_mode', 'cpu-export'),
        ('build_slot_capable', True),
        ('seed_option_capable', True),
        ('auto_name_capable', True),
        ('lan_seeds_known', ('kakapo', 'cassowary')),
        ('toolchain_hash', 'abc12345'),
    ):
        monkeypatch.setattr(cards, name, lambda *a, value=value, **kw: value)
    return builds_dir


def _coord_card() -> dict:
    return {
        'name': 'ergo-min',
        'config': 'unused',
        'sparks': [],
        'resolved_values': {'SPARK_COUNT': '0', 'COORDINATOR_GPUS': '1', 'MODEL_ID': 'x/y'},
    }


def _snapshot_tree(root: Path) -> dict[str, tuple[bytes, int]]:
    if not root.exists():
        return {}
    snap: dict[str, tuple[bytes, int]] = {}
    for p in sorted(root.rglob('*')):
        rel = p.relative_to(root).as_posix()
        if p.is_file():
            snap[rel] = (p.read_bytes(), p.stat().st_mtime_ns)
        elif p.is_dir():
            snap[rel + '/'] = (b'<dir>', p.stat().st_mtime_ns)
    return snap


# ---------------------------------------------------------------------------
# 1. Binary-integrity end-to-end regression test (Review #3004 Blockers 1 & 2)
# ---------------------------------------------------------------------------


def test_end_to_end_binary_integrity_for_queued_jobs_and_auto_name(monkeypatch, tmp_path):
    """End-to-end regression using real `build_arms`, `resolve_launchers`, `slot_check`, and
    `wip-slot-reuse.py`: commit A seals slot S with binary A; a queued serve job waits for S.
    Commit B under the same task fails closed without `--auto-name` (leaving binary A intact)
    and with `--auto-name` builds immutable `S-<sha8B>` with binary B while slot S STILL
    delivers binary A to the queued job."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    repo = tmp_path / 'repo'
    rev_a = _init_git_repo(repo, message='commit-a')
    rev_b = _commit_in_repo(repo, 'commit-b')
    sha8_b = lc.commit_tag(rev_b)
    task = 'fitq-q2-k2'

    def _fake_run_build_with_real_sealing(cmd, *, env=None, cwd=None, timeout=None):
        if any('wip-source-checkout.sh' in str(c) for c in cmd):
            rev_arg = cmd[-2]
            dest = Path(cmd[-1])
            subprocess.run(['git', '-C', str(repo), 'clone', '-q', str(repo), str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '-q', '--detach', rev_arg], check=True)
            return 0
        if any(str(c).endswith('wip.sh') for c in cmd):
            target_root = Path(env['WIP_ROOT'])
            target_inst = env['WIP_INSTANCE']
            target_slot = cmd[cmd.index('--slot') + 1]
            checked_out_rev = subprocess.check_output(['git', '-C', str(cwd), 'rev-parse', 'HEAD'], text=True).strip()
            marker = 'BINARY_MARKER_COMMIT_A' if checked_out_rev == rev_a else 'BINARY_MARKER_COMMIT_B'
            _seal_real_slot(
                target_root,
                instance=target_inst,
                slot=target_slot,
                role='coordinator',
                revision=checked_out_rev,
                binary_marker=marker,
                generation=f'gen-{checked_out_rev[:8]}',
            )
            lc.record_slot_owner(
                target_root,
                instance=target_inst,
                slot=target_slot,
                requested_slot=env.get('CUTEAFD_WIP_REQUESTED_SLOT'),
                revision=checked_out_rev,
                owner=env.get('PEERSWARM_PEER'),
                item_id=env.get('PEERSWARM_ITEM_ID'),
                task=env.get('CUTEAFD_WIP_TASK'),
            )
            reg_dir = tmp_path / 'wip-slots' / target_inst
            reg_dir.mkdir(parents=True, exist_ok=True)
            reg = {
                'slot': target_slot,
                'wip_instance': target_inst,
                'owner': env.get('PEERSWARM_PEER'),
                'item_id': int(env['PEERSWARM_ITEM_ID']),
                'task': env.get('CUTEAFD_WIP_TASK'),
                'revision': checked_out_rev,
                'requested_instance': env.get('CUTEAFD_WIP_REQUESTED_INSTANCE'),
                'requested_slot': env.get('CUTEAFD_WIP_REQUESTED_SLOT'),
            }
            (reg_dir / f'{target_slot}.json').write_text(json.dumps(reg), encoding='utf-8')
            return 0
        return 0

    monkeypatch.setattr(cards, 'run_build', _fake_run_build_with_real_sealing)

    # Step 1: Build commit A -> slot S = cq751q2:claude-q751q2.
    state_a = tmp_path / 'state-a'
    state_a.mkdir()
    arms_a = {'q2': {'instance': 'cq751q2', 'slot': 'claude-q751q2'}}
    cards.build_arms({'q2': rev_a}, arms_a, [_coord_card()], state_a, task, False, 'auto', owner='claude', item_id=751)
    cards.resolve_launchers(arms_a, [], {'q2': rev_a}, repo, state_a, task, dry=False)

    slot_a_root = builds_dir / 'wip-cq751q2'
    slot_a_bin = slot_a_root / 'slots/claude-q751q2/coordinator/workspace/.cuteafd-wip/cuteafd'
    assert slot_a_bin.read_text().strip() == 'BINARY_MARKER_COMMIT_A'
    meta_a_before = json.loads(cards.slot_check(arms_a['q2'], 'raptor'))
    assert meta_a_before['sealed_source_revision'] == rev_a
    build_rec_a = json.loads((state_a / 'build-q2.json').read_text())
    assert build_rec_a['slot'] == 'claude-q751q2'
    assert build_rec_a['instance'] == 'cq751q2'
    assert build_rec_a['source_dir'] == str(builds_dir / task / f'source-q2-{rev_a[:12]}')
    assert build_rec_a['auto_named'] is False
    assert build_rec_a['sealed'] is True

    # A queued serve job waits for S (cq751q2:claude-q751q2) with launcher A.
    queued_arm_a = dict(arms_a['q2'])

    # Step 2: Commit B under the same task WITHOUT `--auto-name` MUST FAIL CLOSED!
    state_b_refused = tmp_path / 'state-b-refused'
    state_b_refused.mkdir()
    arms_b_refused = {'q2': {'instance': 'cq751q2', 'slot': 'claude-q751q2'}}
    with pytest.raises(lc.SlotCollisionError) as exc_info:
        cards.build_arms(
            {'q2': rev_b}, arms_b_refused, [_coord_card()], state_b_refused, task, False, 'auto',
            owner='claude', item_id=751, auto_name=False,
        )
    msg = str(exc_info.value)
    assert rev_a[:12] in msg and rev_b[:12] in msg
    assert f'cq751q2-{sha8_b}:claude-q751q2-{sha8_b}' in msg
    assert '--auto-name' in msg
    # Slot S STILL holds binary A untouched!
    assert slot_a_bin.read_text().strip() == 'BINARY_MARKER_COMMIT_A'
    assert json.loads(cards.slot_check(queued_arm_a, 'raptor'))['seal_sha256'] == meta_a_before['seal_sha256']

    # Step 3: Commit B under the same task WITH `--auto-name` (fresh state dir) builds immutable S-<sha8B>.
    state_b = tmp_path / 'state-b'
    state_b.mkdir()
    arms_b = {'q2': {'instance': 'cq751q2', 'slot': 'claude-q751q2'}}
    cards.build_arms(
        {'q2': rev_b}, arms_b, [_coord_card()], state_b, task, False, 'auto',
        owner='claude', item_id=751, auto_name=True,
    )
    cards.resolve_launchers(arms_b, [], {'q2': rev_b}, repo, state_b, task, dry=False)

    expected_inst_b = f'cq751q2-{sha8_b}'
    expected_slot_b = f'claude-q751q2-{sha8_b}'
    expected_src_b = builds_dir / task / f'source-q2-{rev_b[:12]}'
    assert arms_b['q2']['instance'] == expected_inst_b
    assert arms_b['q2']['slot'] == expected_slot_b
    assert arms_b['q2']['repo'] == str(expected_src_b)
    assert arms_b['q2']['repo_commit'] == rev_b
    assert not (builds_dir / task / 'source-q2').exists(), 'must never create a mutable source-<arm> symlink'

    build_rec_b = json.loads((state_b / 'build-q2.json').read_text())
    assert build_rec_b['slot'] == expected_slot_b
    assert build_rec_b['instance'] == expected_inst_b
    assert build_rec_b['source_dir'] == str(expected_src_b)
    assert build_rec_b['revision'] == rev_b
    assert build_rec_b['requested_slot'] == 'claude-q751q2'
    assert build_rec_b['requested_instance'] == 'cq751q2'
    assert build_rec_b['auto_named'] is True
    assert build_rec_b['sealed'] is True

    # Binary B lives in immutable S-<sha8B>...
    slot_b_bin = builds_dir / f'wip-{expected_inst_b}' / f'slots/{expected_slot_b}/coordinator/workspace/.cuteafd-wip/cuteafd'
    assert slot_b_bin.read_text().strip() == 'BINARY_MARKER_COMMIT_B'
    meta_b = json.loads(cards.slot_check(arms_b['q2'], 'raptor'))
    assert meta_b['sealed_source_revision'] == rev_b

    # ...AND the later queued job for commit A STILL gets exact binary A & unchanged seal!
    assert slot_a_bin.read_text().strip() == 'BINARY_MARKER_COMMIT_A'
    meta_a_after = json.loads(cards.slot_check(queued_arm_a, 'raptor'))
    assert meta_a_after['seal_sha256'] == meta_a_before['seal_sha256']
    assert meta_a_after['sealed_source_revision'] == rev_a

    # Step 4: Re-running exact same commit A reuses slot S idempotently (no `--auto-name` needed).
    state_a_retry = tmp_path / 'state-a-retry'
    state_a_retry.mkdir()
    arms_a_retry = {'q2': {'instance': 'cq751q2', 'slot': 'claude-q751q2'}}
    cards.build_arms(
        {'q2': rev_a}, arms_a_retry, [_coord_card()], state_a_retry, task, False, 'auto',
        owner='claude', item_id=751, auto_name=False,
    )
    assert arms_a_retry['q2']['instance'] == 'cq751q2'
    assert arms_a_retry['q2']['slot'] == 'claude-q751q2'
    assert arms_a_retry['q2']['build_resolution']['action'] == 'reuse-same-commit'


# ---------------------------------------------------------------------------
# 2. Failed --from-slot clone never touches an existing slot (Blocker 3)
# ---------------------------------------------------------------------------


def test_from_slot_clone_forbids_existing_slot_and_protects_good_binary(tmp_path):
    """Blocker 3: cloning MUST only target a non-existent destination slot. Both
    `wip-slot-reuse.py clone` and `resolve_slot_target` refuse existing targets; with
    `--auto-name` a fresh `<slot>-<sha8>` is cloned so a failed compile leaves the
    existing slot's good binary untouched."""
    cache_root = tmp_path / 'caches'
    state_dir = cache_root / 'builds' / 'wip-claude804'
    _seal_real_slot(
        state_dir, instance='claude804', slot='claude804', role='coordinator',
        revision=SHA_A, binary_marker='BINARY_BASE_804', generation='g-base',
    )
    _seal_real_slot(
        state_dir, instance='claude804', slot='claude-ingress820', role='coordinator',
        revision=SHA_A, binary_marker='BINARY_GOOD_A', generation='g-good',
    )
    lc.record_slot_owner(
        state_dir, instance='claude804', slot='claude-ingress820',
        requested_slot='claude-ingress820', from_slot='claude804',
        revision=SHA_A, owner='claude', item_id=820,
    )
    good_bin = state_dir / 'slots/claude-ingress820/coordinator/workspace/.cuteafd-wip/cuteafd'
    good_fp_before = (state_dir / 'slots/claude-ingress820/coordinator/FINGERPRINT').read_text()

    # 1. Storage layer (`wip-slot-reuse.py clone`) refuses cloning over an existing destination!
    slot_reuse.claim(state_dir, 'claude-ingress820', 'g-overwrite-attempt')
    clone_args = type('Args', (), {
        'root': str(state_dir),
        'slot': 'claude-ingress820',
        'role': 'coordinator',
        'generation': 'g-overwrite-attempt',
        'source': str(state_dir / 'slots/claude804/coordinator'),
    })()
    with pytest.raises(ValueError, match='destination slot already exists'):
        slot_reuse.copy_slot(clone_args, clone=True)
    assert good_bin.read_text().strip() == 'BINARY_GOOD_A'
    assert (state_dir / 'slots/claude-ingress820/coordinator/FINGERPRINT').read_text() == good_fp_before

    # 2. Without --auto-name: fails closed naming claude-ingress820-<sha8B>.
    with pytest.raises(lc.SlotCollisionError) as exc_no_auto:
        lc.resolve_slot_target(
            state_dir, cache_root, instance='claude804', slot='claude-ingress820',
            from_slot='claude804', revision=SHA_B, owner='claude', item_id=820, auto_name=False,
        )
    assert 'claude-ingress820-166a2f86' in str(exc_no_auto.value)
    assert '--auto-name' in str(exc_no_auto.value)

    # 3. With --auto-name: derives fresh claude-ingress820-166a2f86 and clones ONLY there.
    res_auto = lc.resolve_slot_target(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820',
        from_slot='claude804', revision=SHA_B, owner='claude', item_id=820, auto_name=True,
    )
    assert res_auto['slot'] == 'claude-ingress820-166a2f86'
    assert res_auto['action'] == 'commit-derived-clone'
    assert res_auto['auto_named'] is True and res_auto['redirected'] is True

    slot_reuse.claim(state_dir, 'claude-ingress820-166a2f86', 'g-clone-b')
    clone_b_args = type('Args', (), {
        'root': str(state_dir),
        'slot': 'claude-ingress820-166a2f86',
        'role': 'coordinator',
        'generation': 'g-clone-b',
        'source': str(state_dir / 'slots/claude804/coordinator'),
    })()
    assert slot_reuse.copy_slot(clone_b_args, clone=True) == 0
    # Even if compilation into claude-ingress820-166a2f86 now fails, claude-ingress820 is untouched!
    assert good_bin.read_text().strip() == 'BINARY_GOOD_A'
    assert (state_dir / 'slots/claude-ingress820/coordinator/FINGERPRINT').read_text() == good_fp_before

    # 4. Re-running --from-slot for the same SHA_B now fails closed because claude-ingress820-166a2f86 exists!
    with pytest.raises(lc.SlotCollisionError, match='derived clone destination already exists'):
        lc.resolve_slot_target(
            state_dir, cache_root, instance='claude804', slot='claude-ingress820',
            from_slot='claude804', revision=SHA_B, owner='claude', item_id=820, auto_name=True,
        )

    # 5. Foreign owner or legacy unattributed destination fails closed even with --auto-name!
    with pytest.raises(lc.ForeignOwnerError):
        lc.resolve_slot_target(
            state_dir, cache_root, instance='claude804', slot='claude-ingress820',
            from_slot='claude804', revision=SHA_B, owner='codex', item_id=820, auto_name=True,
        )


# ---------------------------------------------------------------------------
# 3. .cuteafd-source-revision == build_revision on coordinator & Spark (Important 4)
# ---------------------------------------------------------------------------


def test_source_revision_checked_post_build_and_in_preflight_on_coordinator_and_spark(monkeypatch, tmp_path):
    """Important 4: post-build verification AND preflight_job both fail closed when
    `.cuteafd-source-revision != build_revision` on raptor OR on any Spark host, or when
    `.cuteafd-source-revision` was modified outside SOURCE_SHA256SUMS."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)

    # 1. Real slot_check verifies sealed `.cuteafd-source-revision` and detects tampering.
    root = builds_dir / 'wip-revchk'
    _seal_real_slot(
        root, instance='revchk', slot='s1', role='coordinator',
        revision=SHA_A, binary_marker='BIN_A',
    )
    arm_local = {'instance': 'revchk', 'slot': 's1', 'root': str(root), 'build_revision': SHA_A}
    meta_ok = json.loads(cards.slot_check(arm_local, 'raptor'))
    assert meta_ok['sealed_source_revision'] == SHA_A
    assert not meta_ok.get('sealed_source_revision_unsealed')

    # Tamper `.cuteafd-source-revision` without updating SOURCE_SHA256SUMS -> flagged unsealed!
    (root / 'slots/s1/coordinator/workspace/.cuteafd-source-revision').write_text(SHA_B + '\n', encoding='utf-8')
    meta_tampered = json.loads(cards.slot_check(arm_local, 'raptor'))
    assert meta_tampered.get('sealed_source_revision_unsealed') is True
    with pytest.raises(ValueError, match='does not match expected'):
        cards.verify_built_slot_revision(arm_local, SHA_B, ('raptor',))

    # Restore clean seal of SHA_A, then check post-build build_arms expecting SHA_B fails closed!
    _seal_real_slot(
        root, instance='revchk', slot='s1', role='coordinator',
        revision=SHA_A, binary_marker='BIN_A', generation='g2',
    )
    # Remove root so build_arms treats it as fresh, then fake_run_build seals wrong commit SHA_A!
    wrong_root = builds_dir / 'wip-wrongrev'
    monkeypatch.setattr(cards, 'claim_root', lambda *a, **kw: None)

    def _fake_build_seals_wrong_commit(cmd, *, env=None, cwd=None, timeout=None):
        if env and any(str(c).endswith('wip.sh') for c in cmd):
            _seal_real_slot(
                Path(env['WIP_ROOT']), instance=env['WIP_INSTANCE'],
                slot=cmd[cmd.index('--slot') + 1], role='coordinator',
                revision=SHA_A, binary_marker='WRONG_A',
            )
        return 0

    monkeypatch.setattr(cards, 'run_build', _fake_build_seals_wrong_commit)
    state_wrong = tmp_path / 'state-wrong'
    state_wrong.mkdir()
    arms_wrong = {'card': {'instance': 'wrongrev', 'slot': 's-wrong'}}
    with pytest.raises(ValueError, match=r'raptor: built slot wrongrev:s-wrong sealed source revision'):
        cards.build_arms({'card': SHA_B}, arms_wrong, [_coord_card()], state_wrong, 't-wrong', False, 'auto')
    assert json.loads((state_wrong / 'build-card.json').read_text())['sealed'] is False

    # 2. Multi-host (raptor + Spark ostrich): coordinator matches SHA_B, Spark has SHA_A -> fails!
    def _fake_slot_check_spark_mismatch(arm, host):
        rev = SHA_B if host == 'raptor' else SHA_A
        return json.dumps({
            'slot': arm['slot'],
            'seal_sha256': 'a' * 64,
            'artifact_manifest_sha256': 'b' * 64,
            'sealed_source_revision': rev,
            'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
        })

    monkeypatch.setattr(cards, 'slot_check', _fake_slot_check_spark_mismatch)
    spark_arm = {'instance': 'sp1', 'slot': 's-sp1', 'root': str(wrong_root), 'build_revision': SHA_B}
    with pytest.raises(ValueError, match=r'ostrich: built slot sp1:s-sp1 sealed source revision'):
        cards.verify_built_slot_revision(spark_arm, SHA_B, ('raptor', 'ostrich'))

    # 3. preflight_job enforces build_revision on BOTH raptor and every active Spark!
    monkeypatch.setattr(cards, 'container_targets', lambda job: None)
    monkeypatch.setattr(cards, 'preflight_deployment', lambda job, arm: {
        'spark_roles': [{'rank': 0, 'experts': False, 'audio_encoder': False}],
        'artifact_requirements': {},
    })
    monkeypatch.setattr(cards, 'resolve_container_keys', lambda entry: {'sparks': ['ostrich']})
    fake_job = {
        'card': 'c1',
        'arm': 'card',
        'probes': [],
        'needs': {'coordinator': [], 'spark': [], 'audio': False},
        'entry': {'set': {}, 'family': 'ergo', 'sparks': ['ostrich'], 'run_args': ['--wip', 's-sp1']},
    }
    with pytest.raises(ValueError, match=r'ostrich: slot sp1:s-sp1 sealed source revision .* does not match build_revision'):
        cards.preflight_job(fake_job, spark_arm)

    # Coordinator mismatch in preflight_job fails too!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': SHA_A if host == 'raptor' else SHA_B,
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    with pytest.raises(ValueError, match=r'raptor: slot sp1:s-sp1 sealed source revision .* does not match build_revision'):
        cards.preflight_job(fake_job, spark_arm)

    # Both hosts matching SHA_B passes preflight_job!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': SHA_B,
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    artifacts = cards.preflight_job(fake_job, spark_arm)
    assert set(artifacts) == {'raptor', 'ostrich'}


# ---------------------------------------------------------------------------
# 4. State folder revision isolation & zero-mutation --dry-run (Important 5)
# ---------------------------------------------------------------------------


def test_state_folder_refuses_second_revision_and_dry_run_never_mutates_state(monkeypatch, tmp_path):
    """Important 5: a state folder holding plan.json, build-*.json, job.json, or matrix.json
    for commit A (even with no exit file yet!) refuses commit B before modifying a single byte;
    and `--dry-run` leaves `<state_dir>` 100% untouched (verified by directory snapshot)."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    _write_wip_root(
        builds_dir, tmp_path, task='t1', instance='cg819', slot='claude-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    arms_cli = {'card': {'instance': 'cg819', 'slot': 'claude-819'}}

    # Case 4a: plan.json has commit A (no exit file — run A is queued/in-flight).
    st_plan = tmp_path / 'st-plan'
    st_plan.mkdir()
    (st_plan / 'plan.json').write_text(json.dumps({
        'task': 't1',
        'arms': {'card': {'instance': 'cg819', 'slot': 'claude-819', 'build_revision': SHA_A}},
        'jobs': [{'arm': 'card', 'launcher': {'commit': SHA_A}}],
    }), encoding='utf-8')
    snap_before = _snapshot_tree(st_plan)
    with pytest.raises(ValueError, match=r'already holds plan\.json for arm card at revision ' + SHA_A[:12]):
        cards.build_arms(
            {'card': SHA_B}, {'card': {'instance': 'cg819', 'slot': 'claude-819'}},
            [_coord_card()], st_plan, 't1', False, 'auto', owner='claude', item_id=819, auto_name=True,
        )
    assert _snapshot_tree(st_plan) == snap_before

    # Case 4b: --build-only refuses to wipe a serving plan.json with jobs.
    with pytest.raises(ValueError, match='refusing --build-only in the same state folder'):
        cards.check_state_folder_conflicts(st_plan, {'card': SHA_A}, arms_cli, build_only=True, builds_dir=builds_dir)
    assert _snapshot_tree(st_plan) == snap_before

    # Case 4c: build-card.json alone has commit A.
    st_build = tmp_path / 'st-build'
    st_build.mkdir()
    (st_build / 'build-card.json').write_text(json.dumps({'revision': SHA_A, 'slot': 'claude-819'}), encoding='utf-8')
    snap_b = _snapshot_tree(st_build)
    with pytest.raises(ValueError, match=r'already holds build-card\.json at revision ' + SHA_A[:12]):
        cards.check_state_folder_conflicts(st_build, {'card': SHA_B}, arms_cli, builds_dir=builds_dir)
    assert _snapshot_tree(st_build) == snap_b

    # Case 4d: */job.json alone has commit A.
    st_job = tmp_path / 'st-job'
    (st_job / 'ergo-min-card-r1').mkdir(parents=True)
    (st_job / 'ergo-min-card-r1/job.json').write_text(json.dumps({
        'arm': 'card', 'launcher': {'repo': '/tmp/src', 'commit': SHA_A},
    }), encoding='utf-8')
    snap_j = _snapshot_tree(st_job)
    with pytest.raises(ValueError, match=r'already holds ergo-min-card-r1/job\.json'):
        cards.check_state_folder_conflicts(st_job, {'card': SHA_B}, arms_cli, builds_dir=builds_dir)
    assert _snapshot_tree(st_job) == snap_j

    # Case 4e: */matrix.json alone targets cg819:claude-819 (which is sealed at SHA_A).
    st_mat = tmp_path / 'st-matrix'
    (st_mat / 'ergo-min-card-r1').mkdir(parents=True)
    (st_mat / 'ergo-min-card-r1/matrix.json').write_text(json.dumps({
        'build': 'wip-cards',
        'entries': [{'name': 'ergo-min-card-r1', 'set': {'WIP_INSTANCE': 'cg819', 'WIP_ROOT': str(builds_dir / 'wip-cg819')},
                     'run_args': ['--wip', 'claude-819']}],
    }), encoding='utf-8')
    snap_m = _snapshot_tree(st_mat)
    with pytest.raises(ValueError, match=r'already holds ergo-min-card-r1/matrix\.json'):
        cards.check_state_folder_conflicts(st_mat, {'card': SHA_B}, arms_cli, builds_dir=builds_dir)
    assert _snapshot_tree(st_mat) == snap_m

    # Case 4f: Full `cards.main()` --dry-run NEVER creates a missing state dir AND NEVER mutates
    # an existing state dir (verified by full tree snapshot before/after!).
    kit_dir = tmp_path / 'kit'
    kit_dir.mkdir()
    cfg = kit_dir / 'tiny.config'
    cfg.write_text('FAMILY=ergo\nMODEL_ID=x/y\nSPARK_COUNT=0\nRTX_GPUS=1\nCOORDINATOR_GPUS=1\n', encoding='utf-8')
    (kit_dir / 'matrix-tiny.json').write_text(json.dumps({
        'entries': [{'name': 'tiny-card', 'family': 'ergo', 'config': str(cfg), 'sparks': [], 'set': {}}],
    }), encoding='utf-8')
    monkeypatch.setattr(cards, 'resolve_builds', lambda items: {'card': SHA_A})
    monkeypatch.setattr(cards, 'check_launcher_submodules', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'dry_run_deployments', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'requested_panels', lambda *a, **kw: {'baseline'})
    monkeypatch.setattr(cards, 'slot_needs', lambda *a, **kw: {'coordinator': [], 'spark': [], 'audio': False})
    monkeypatch.setattr(cards, 'resolve_binary', lambda *a, **kw: '/bin/true')
    monkeypatch.setattr(cards, 'current_card_reports', lambda *a, **kw: [])
    monkeypatch.setattr(cards, 'install_stop_handlers', lambda: None)

    monkeypatch.setenv('PEERSWARM_PEER', 'claude')
    monkeypatch.setenv('PEERSWARM_ITEM_ID', '819')
    missing_state = tmp_path / 'dry-never-created'
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
        '--task', 't1', '--state', str(missing_state),
        '--arm', 'card=cg819:claude-819', '--build', f'card={SHA_A}', '--dry-run',
    ])
    assert cards.main() == 0
    assert not missing_state.exists(), '--dry-run must never create --state'

    # Existing state dir for same commit A (running run A): --dry-run must NOT touch a single file!
    existing_state = tmp_path / 'dry-existing-a'
    existing_state.mkdir()
    (existing_state / 'plan.json').write_text(json.dumps({
        'task': 't1', 'arms': {'card': {'instance': 'cg819', 'slot': 'claude-819', 'build_revision': SHA_A}},
        'jobs': [],
    }), encoding='utf-8')
    (existing_state / 'sentinel.txt').write_text('keep-me\n', encoding='utf-8')
    snap_dry_before = _snapshot_tree(existing_state)
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
        '--task', 't1', '--state', str(existing_state),
        '--arm', 'card=cg819:claude-819', '--build', f'card={SHA_A}', '--dry-run',
    ])
    assert cards.main() == 0
    assert _snapshot_tree(existing_state) == snap_dry_before


# ---------------------------------------------------------------------------
# 5. wip.sh --dry-run parity, --auto-name, --result-json & plain --slot (Blocker 2, Imp 6, Nit 13)
# ---------------------------------------------------------------------------


def test_wip_sh_dry_run_matches_live_and_enforces_plain_and_clone_immutability(tmp_path):
    """Real `./wip.sh`:
    - Plain `--slot X` (without `--from-slot`, Nit 13) enforces identical owner & commit rules.
    - `--from-slot` & plain `--slot` fail closed without `--auto-name`, printing `<slot>-<sha8>`.
    - With `--auto-name` + `--result-json`, resolves `<slot>-<sha8>`, writes JSON, leaves
      `state_dir` untouched during `--dry-run`, and matches live `resolve_slot_target` 100%.
    - Foreign owner and legacy unattributed slots fail closed even with `--auto-name`.
    """
    cache_root = tmp_path / 'caches'
    state_dir = cache_root / 'builds' / 'wip-claude804'
    head_rev = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(
        ['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'], text=True,
    ).strip()
    expected_rev = head_rev + (' dirty' if dirty else '')
    expected_tag = lc.commit_tag(expected_rev)
    other_rev = SHA_A if expected_rev != SHA_A else SHA_B

    # Seed existing sealed slot at `other_rev` owned by (claude, #820).
    _seal_real_slot(
        state_dir, instance='claude804', slot='claude-ingress820', role='coordinator',
        revision=other_rev, binary_marker='BIN_OTHER',
    )
    lc.record_slot_owner(
        state_dir, instance='claude804', slot='claude-ingress820',
        requested_slot='claude-ingress820', revision=other_rev, owner='claude', item_id=820,
    )
    # Seed existing sealed slot at `expected_rev` (same commit!) owned by (claude, #820).
    _seal_real_slot(
        state_dir, instance='claude804', slot='claude-same', role='coordinator',
        revision=expected_rev, binary_marker='BIN_SAME',
    )
    lc.record_slot_owner(
        state_dir, instance='claude804', slot='claude-same',
        requested_slot='claude-same', revision=expected_rev, owner='claude', item_id=820,
    )
    # Seed legacy unattributed slot (no owner metadata at all!).
    _seal_real_slot(
        state_dir, instance='claude804', slot='legacy-unowned', role='coordinator',
        revision=other_rev, binary_marker='BIN_LEGACY',
    )

    cfg = tmp_path / 'build.config'
    cfg.write_text(
        'FAMILY=ergo\nMODEL_ID=wrldsuksgo2mars/Ergo-EXL3-K4-MC\n'
        'COORDINATOR_GPUS=1\nRTX_GPUS=1\nSPARK_COUNT=0\n',
        encoding='utf-8',
    )
    stub_bin = tmp_path / 'stub-bin'
    stub_bin.mkdir()
    marker = tmp_path / 'invoked.log'
    for tool in ('docker', 'ssh', 'rsync', 'nvidia-smi', 'peerswarm'):
        p = stub_bin / tool
        p.write_text(f'#!/bin/sh\necho "{tool} $*" >> "{marker}"\nexit 99\n', encoding='utf-8')
        p.chmod(0o755)

    base_env = {
        **minimal_env(),
        'PATH': f'{stub_bin}:{os.environ["PATH"]}',
        'CUTEAFD_CACHE_ROOT': str(cache_root),
        'WIP_INSTANCE': 'claude804',
        'WIP_ROOT': str(state_dir),
        'CUTEAFD_WIP_ERGO_AOT': 'ON',
        'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES': '',
        'CUTEAFD_WIP_EXPERT_FAMILIES': '',
        'CUTEAFD_WIP_GENERIC_SPARK_COUNTS': '',
        'CUTEAFD_WIP_SPARK_TP_ROLES': '',
    }
    snap_state = _snapshot_tree(state_dir)

    # 1. Plain --slot X (NO --from-slot) at different commit WITHOUT --auto-name -> FAILS CLOSED!
    res_plain_refuse = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820',
         '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_plain_refuse.returncode != 0
    assert f'claude-ingress820-{expected_tag}' in res_plain_refuse.stderr
    assert '--auto-name' in res_plain_refuse.stderr

    # 2. Plain --slot X WITH --auto-name + --result-json -> derives <slot>-<sha8>, matches live 100%!
    result_file = tmp_path / 'out' / 'slot-result.json'
    res_plain_auto = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820', '--auto-name',
         '--result-json', str(result_file), '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_plain_auto.returncode == 0, res_plain_auto.stderr
    expected_derived = f'claude-ingress820-{expected_tag}'
    assert f'WIP_RESOLVED_SLOT={expected_derived}' in res_plain_auto.stdout
    live_plain = lc.resolve_slot_target(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820',
        revision=expected_rev, owner='claude', item_id=820, auto_name=True,
    )
    assert live_plain['slot'] == expected_derived
    rec = json.loads(result_file.read_text())
    assert rec['slot'] == expected_derived
    assert rec['requested_slot'] == 'claude-ingress820'
    assert rec['auto_named'] is True and rec['redirected'] is True
    assert rec['dry_run'] is True and rec['sealed'] is False

    # 3. Plain --slot at SAME commit -> idempotent reuse without --auto-name!
    res_same = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-same',
         '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_same.returncode == 0, res_same.stderr
    assert 'WIP_RESOLVED_SLOT=claude-same ' in res_same.stdout
    assert 'action=reuse-same-commit' in res_same.stdout

    # 4. --from-slot against existing destination: refuses without --auto-name, derives with --auto-name!
    res_clone_refuse = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820', '--from-slot', 'claude804',
         '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_clone_refuse.returncode != 0
    assert expected_derived in res_clone_refuse.stderr

    res_clone_auto = subprocess.run(
        ['bash', str(ROOT / 'wip.sh'), '--slot', 'claude-ingress820', '--from-slot', 'claude804',
         '--auto-name', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**base_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert res_clone_auto.returncode == 0, res_clone_auto.stderr
    assert f'WIP_RESOLVED_SLOT={expected_derived}' in res_clone_auto.stdout
    assert 'action=commit-derived-clone' in res_clone_auto.stdout
    live_clone = lc.resolve_slot_target(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820',
        from_slot='claude804', revision=expected_rev, owner='claude', item_id=820, auto_name=True,
    )
    assert live_clone['slot'] == expected_derived and live_clone['action'] == 'commit-derived-clone'

    # 5. Foreign owner & legacy unattributed slot fail closed EVEN WITH --auto-name!
    for slot_name, env_override in (
        ('claude-ingress820', {'PEERSWARM_PEER': 'codex', 'PEERSWARM_ITEM_ID': '820'}),
        ('legacy-unowned', {'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'}),
    ):
        res_bad = subprocess.run(
            ['bash', str(ROOT / 'wip.sh'), '--slot', slot_name, '--auto-name',
             '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
            env={**base_env, **env_override},
            capture_output=True, text=True, timeout=30,
        )
        assert res_bad.returncode != 0, f'expected fail-closed for {slot_name}'
        assert 'destination slot already exists' in res_bad.stderr

    # Zero external tools invoked and zero bytes mutated in state_dir!
    assert not marker.exists(), f'--dry-run invoked external tool: {marker.read_text()}'
    assert _snapshot_tree(state_dir) == snap_state


# ---------------------------------------------------------------------------
# 6. Foreign owners, legacy roots without meta, & remote Spark collision (Nit 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('case,req_owner,req_item,root_owner,root_item,write_meta', [
    ('different-owner', 'codex', 819, 'claude', 819, True),
    ('different-item', 'claude', 820, 'claude', 819, True),
    ('legacy-unattributed-root', 'claude', 819, None, None, False),
    ('caller-missing-owner', None, 819, 'claude', 819, True),
    ('caller-missing-item', 'claude', None, 'claude', 819, True),
])
def test_foreign_and_legacy_unattributed_roots_always_fail_closed_even_with_auto_name(
    tmp_path, case, req_owner, req_item, root_owner, root_item, write_meta,
):
    """Nit 8: foreign owners, different items, and legacy roots without `.wip-card-meta.json` /
    owner metadata ALWAYS fail closed even when `--auto-name` is passed."""
    builds_dir = tmp_path / 'builds'
    _write_wip_root(
        builds_dir, tmp_path, task='prior-task', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner=root_owner, item_id=root_item,
        write_meta_marker=write_meta, write_wip_slot_reg=write_meta,
    )
    with pytest.raises(lc.ForeignOwnerError, match='owned by task prior-task'):
        lc.resolve_build_target(
            builds_dir, tmp_path, 'new-task', 'cg819', 'claude-ergo-req-819', SHA_B,
            owner=req_owner, item_id=req_item, auto_name=True,
        )


def test_remote_spark_same_owner_requires_auto_name_and_foreign_always_fails(monkeypatch, tmp_path):
    """Remote Spark root owned by a prior task of same (owner, item_id) fails closed without
    `--auto-name` (printing `<name>-<sha8>`), redirects cleanly with `--auto-name` (cleaning up
    fresh raptor claims), and fails closed on foreign remote owners even with `--auto-name`."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    spark_card = {
        'name': 'ergo-spark',
        'config': 'unused',
        'sparks': ['ostrich'],
        'resolved_values': {'SPARK_COUNT': '1', 'COORDINATOR_GPUS': '1', 'MODEL_ID': 'x/y'},
    }
    monkeypatch.setattr(cards, 'seed_lanes', lambda host, dry: ('10.55.0.1', '10.55.1.1'))
    monkeypatch.setattr(cards, 'verify_built_slot_revision', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'run_build', lambda *a, **kw: 0)

    def _make_ssh_run(remote_stderr: str, fail_on_inst: str, cleaned: list[str]):
        def _fake_run(cmd, *a, **kw):
            if cmd[0] == 'ssh':
                body = cmd[4]
                if f'wip-{fail_on_inst}' in body and f'wip-{fail_on_inst}-' not in body and 'verified absent' not in body:
                    raise subprocess.CalledProcessError(1, cmd, stderr=remote_stderr)
                return subprocess.CompletedProcess(cmd, 0, '', '')
            if len(cmd) >= 3 and cmd[0] == 'python3' and 'verified absent' in cmd[2]:
                cleaned.append('raptor')
                import shutil
                shutil.rmtree(builds_dir / f'wip-{fail_on_inst}', ignore_errors=True)
                return subprocess.CompletedProcess(cmd, 0, 'verified absent', '')
            return subprocess.run(cmd, check=True, capture_output=True, text=True)
        return _fake_run

    # 1. Remote same (owner, item_id) WITHOUT --auto-name -> fails closed with suggested name!
    cleaned_no_auto: list[str] = []
    monkeypatch.setattr(
        cards, 'run',
        _make_ssh_run('AssertionError: foreign WIP owner task=old-t owner=claude item_id=819\n', 'cg819', cleaned_no_auto),
    )
    st1 = tmp_path / 'st-remote-1'
    st1.mkdir()
    with pytest.raises(lc.SlotCollisionError) as exc_remote:
        cards.build_arms(
            {'card': SHA_B}, {'card': {'instance': 'cg819', 'slot': 'claude-819'}},
            [spark_card], st1, 'new-t', False, 'kakapo', owner='claude', item_id=819, auto_name=False,
        )
    assert 'cg819-166a2f86:claude-819-166a2f86' in str(exc_remote.value)
    assert '--auto-name' in str(exc_remote.value)
    assert cleaned_no_auto == ['raptor']

    # 2. Remote same (owner, item_id) WITH --auto-name -> redirects cleanly to cg819-166a2f86!
    cleaned_auto: list[str] = []
    monkeypatch.setattr(
        cards, 'run',
        _make_ssh_run('AssertionError: foreign WIP owner task=old-t owner=claude item_id=819\n', 'cg819', cleaned_auto),
    )
    st2 = tmp_path / 'st-remote-2'
    st2.mkdir()
    arms2 = {'card': {'instance': 'cg819', 'slot': 'claude-819'}}
    cards.build_arms(
        {'card': SHA_B}, arms2, [spark_card], st2, 'new-t', False, 'kakapo',
        owner='claude', item_id=819, auto_name=True,
    )
    assert arms2['card']['instance'] == 'cg819-166a2f86'
    assert arms2['card']['slot'] == 'claude-819-166a2f86'
    assert arms2['card']['build_resolution']['auto_named'] is True
    assert cleaned_auto == ['raptor']

    # 3. Remote foreign owner -> fails closed EVEN WITH --auto-name!
    monkeypatch.setattr(
        cards, 'run',
        _make_ssh_run('AssertionError: foreign WIP owner task=other-t owner=codex item_id=999\n', 'cg819f', []),
    )
    st3 = tmp_path / 'st-remote-3'
    st3.mkdir()
    with pytest.raises(ValueError, match='owned by task other-t'):
        cards.build_arms(
            {'card': SHA_B}, {'card': {'instance': 'cg819f', 'slot': 'claude-819f'}},
            [spark_card], st3, 'new-t', False, 'kakapo', owner='claude', item_id=819, auto_name=True,
        )


# ---------------------------------------------------------------------------
# 7. Superseded-slot provenance preserves GC safety (Nit 9)
# ---------------------------------------------------------------------------


def test_superseded_slot_keeps_24h_and_active_item_gc_protection_until_idle_and_aged(tmp_path):
    """Nit 9: marking a superseded slot annotates `superseded_by` on `wip-slots` JSON while
    preserving original mtime, 24h grace, and active-item protection in `cache_gc_multihost`
    so queued/chained jobs (including dynamic-name scripts like `cq751$t`) never lose their
    slot; once no active jobs exist for the item and >24h elapses, GC reclaims it cleanly."""
    cache_root = tmp_path / 'caches'
    builds_dir = cache_root / 'builds'
    old_root = _write_wip_root(
        builds_dir, cache_root,
        task='t1', instance='cg819', slot='claude-ergo-req-819',
        revision=SHA_A, owner='claude', item_id=819,
    )
    sibling_root = _write_wip_root(
        builds_dir, cache_root,
        task='t1-base', instance='cg819base', slot='claude-ergo-req-819-base',
        revision=SHA_A, owner='claude', item_id=819,
    )
    new_root = _write_wip_root(
        builds_dir, cache_root,
        task='t2', instance='cg819-166a2f86', slot='claude-ergo-req-819-166a2f86',
        revision=SHA_B, owner='claude', item_id=819,
        requested_instance='cg819', requested_slot='claude-ergo-req-819',
    )
    old_reg_path = cache_root / 'wip-slots/cg819/claude-ergo-req-819.json'
    old_root_owner = old_root / '.wip-card-owner.json'

    now_ts = new_root.stat().st_mtime + 100.0
    # Age old_root AND old_reg_path to 4 hours ago (< 24h grace, > 2h cutoff).
    four_hours_ago = now_ts - 4 * 3600.0
    for p in [*old_root.rglob('*'), old_root, old_reg_path, cache_root / 'wip-slots/claude-ergo-req-819.json']:
        os.utime(p, (four_hours_ago, four_hours_ago))
    reg_mtime_ns_before = old_reg_path.stat().st_mtime_ns
    root_mtime_ns_before = old_root_owner.stat().st_mtime_ns

    marked = lc.mark_superseded_slots(
        builds_dir, cache_root,
        active_instance='cg819-166a2f86', active_slot='claude-ergo-req-819-166a2f86',
        requested_instance='cg819', requested_slot='claude-ergo-req-819',
        owner='claude', item_id=819, active_revision=SHA_B,
    )
    assert marked == [{
        'instance': 'cg819',
        'slot': 'claude-ergo-req-819',
        'root': str(old_root),
        'task': 't1',
        'status': 'marked-superseded-gc-protected',
    }]

    # Registration is KEPT, carries `superseded_by`, and preserves original mtime (never bumped!).
    assert old_reg_path.is_file()
    reg_data = json.loads(old_reg_path.read_text())
    assert reg_data['superseded_by'] == {
        'wip_instance': 'cg819-166a2f86',
        'slot': 'claude-ergo-req-819-166a2f86',
        'revision': SHA_B,
    }
    assert old_reg_path.stat().st_mtime_ns == reg_mtime_ns_before
    assert old_root_owner.stat().st_mtime_ns == root_mtime_ns_before
    # Sibling arm untouched!
    assert 'superseded_by' not in json.loads((cache_root / 'wip-slots/cg819base/claude-ergo-req-819-base.json').read_text())
    assert sibling_root.is_dir()

    def _scan(*, scan_now: float, active_items: set[int]):
        smap, recent, active, slot_items = mh._load_wip_slots_state(
            cache_root, cutoff=scan_now - 2 * 3600.0, active_refs=[], coordinator_pins=[],
            now_ts=scan_now, active_item_ids=active_items,
        )
        reclaimable, kept, _, _ = ha._plan_host_filesystem(
            cache_root,
            now=scan_now,
            cutoff=scan_now - 2 * 3600.0,
            keep_newest_placements=0,
            no_placement_prune=True,
            open_pr_commits=None,
            pins=[],
            surviving_mounts=[],
            reclaimable_wip_mounts={},
            busy_paths={},
            held_inodes=set(),
            recent_wip_instances=recent,
            active_wip_instances=active,
            wip_slots_map=smap,
            active_refs=[],
            active_sparkinfer_revs=set(),
            wip_slot_item_ids=slot_items,
            active_item_ids=active_items,
        )
        return {c.rel for c in reclaimable}, {c.rel: list(c.reasons) for c in kept}

    # 1. Within 24h, even with NO active jobs and a 2h cutoff: PROTECTED by 24h recent grace!
    rec_4h, kept_4h = _scan(scan_now=now_ts, active_items=set())
    assert 'builds/wip-cg819' not in rec_4h
    assert any('recent_wip_slot:cg819' in r for r in kept_4h['builds/wip-cg819'])

    # 2. Past 24h (30h later) while item #819 STILL has an active/queued job: STILL PROTECTED!
    later_30h = four_hours_ago + 30 * 3600.0
    rec_active, kept_active = _scan(scan_now=later_30h, active_items={819})
    assert 'builds/wip-cg819' not in rec_active
    assert any('active_wip_slot:cg819' in r for r in kept_active['builds/wip-cg819'])

    # 3. Past 24h AND item #819 has NO active jobs: RECLAIMABLE, while newer commit B stays protected!
    rec_idle, kept_idle = _scan(scan_now=now_ts + 22 * 3600.0, active_items=set())
    assert 'builds/wip-cg819' in rec_idle
    assert 'builds/wip-cg819-166a2f86' in kept_idle


# ---------------------------------------------------------------------------
# 8. Deterministic naming, release_record_wip_slot, owner_marker_script, cleanup
# ---------------------------------------------------------------------------


def test_commit_scoped_naming_is_idempotent_bounded_and_collision_free():
    inst = lc.commit_scoped_instance('cg819', SHA_B)
    assert inst == 'cg819-166a2f86'
    assert lc.commit_scoped_instance(inst, SHA_B) == inst
    assert lc.commit_scoped_instance('cg819', SHA_C) == 'cg819-89631682'

    slot = lc.commit_scoped_slot('claude-ergo-req-819', SHA_B)
    assert slot == 'claude-ergo-req-819-166a2f86'
    assert lc.commit_scoped_slot(slot, SHA_B) == slot

    long_a = 'a' * 37 + 'one1'
    long_b = 'a' * 37 + 'two2'
    der_a = lc.commit_scoped_instance(long_a, SHA_B)
    der_b = lc.commit_scoped_instance(long_b, SHA_B)
    assert len(der_a) <= 41 and len(der_b) <= 41 and der_a != der_b

    long_slot_a = 's' * 60 + 'one1'
    long_slot_b = 's' * 60 + 'two2'
    ds_a = lc.commit_scoped_slot(long_slot_a, SHA_B)
    ds_b = lc.commit_scoped_slot(long_slot_b, SHA_B)
    assert len(ds_a) <= 64 and len(ds_b) <= 64 and ds_a != ds_b

    assert lc.commit_tag(SHA_B) != lc.commit_tag(SHA_B + ' dirty')
    assert lc.source_checkout_name('card', SHA_B) == 'source-card-166a2f86a212'


def test_owner_marker_script_enforces_owner_hints_and_sealed_revision_immutability(monkeypatch, tmp_path):
    """owner_marker_script writes `.wip-card-owner.json` + `.wip-card-meta.json`, emits parseable
    hints on foreign-task mismatch, and refuses to overwrite a same-task sealed slot at another commit."""
    builds_dir = tmp_path / 'builds'
    builds_dir.mkdir()
    root = builds_dir / 'wip-cg819'
    monkeypatch.setattr(
        cards.cuteafd_paths, 'builds_anchor',
        lambda p, *a, **kw: (builds_dir, Path(p).relative_to(builds_dir)),
    )
    script_t1 = cards.owner_marker_script(
        root, 'task-1', 'cg819', 'claude-819', SHA_A, local=True,
        owner='claude', item_id=819, requested_instance='cg819', requested_slot='claude-819',
    )
    subprocess.run([sys.executable, '-c', script_t1], check=True, capture_output=True, text=True)
    assert json.loads((root / '.wip-card-owner.json').read_text()) == {'task': 'task-1', 'instance': 'cg819'}
    meta = json.loads((root / '.wip-card-meta.json').read_text())
    assert meta['owner'] == 'claude' and meta['item_id'] == 819 and meta['revision'] == SHA_A

    # Seal commit A into root; now even SAME task-1 trying to claim for SHA_B MUST fail closed!
    _seal_real_slot(root, instance='cg819', slot='claude-819', role='coordinator', revision=SHA_A, binary_marker='BIN_A')
    script_t1_b = cards.owner_marker_script(
        root, 'task-1', 'cg819', 'claude-819', SHA_B, local=True, owner='claude', item_id=819,
    )
    res_rev = subprocess.run([sys.executable, '-c', script_t1_b], capture_output=True, text=True)
    assert res_rev.returncode != 0
    assert cards._parse_sealed_revision_mismatch_hint(res_rev.stderr) == (SHA_A, SHA_B, 'claude', 819)

    # Foreign task fails with parseable foreign owner hint.
    script_t2 = cards.owner_marker_script(
        root, 'task-2', 'cg819', 'claude-819', SHA_B, local=True, owner='claude', item_id=819,
    )
    res_for = subprocess.run([sys.executable, '-c', script_t2], capture_output=True, text=True)
    assert res_for.returncode != 0
    assert cards._parse_foreign_owner_hint(res_for.stderr) == ('task-1', 'claude', 819)


def test_cleanup_plan_matches_both_requested_and_derived_arm(monkeypatch, tmp_path):
    """`--cleanup` succeeds with either the original requested arm or the derived `<name>-<sha8>` arm."""
    state = tmp_path / 'state-cleanup'
    state.mkdir()
    plan = {
        'task': 't2',
        'arms': {
            'card': {
                'instance': 'cg819-166a2f86',
                'slot': 'claude-ergo-req-819-166a2f86',
                'requested_instance': 'cg819',
                'requested_slot': 'claude-ergo-req-819',
                'root': str(tmp_path / 'builds/wip-cg819-166a2f86'),
            },
        },
        'jobs': [],
    }
    (state / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    cleaned: list[dict] = []
    monkeypatch.setattr(cards, 'cleanup', lambda arms, task, dry, seed=None: cleaned.append(dict(arms)))
    monkeypatch.setattr(
        sys, 'argv',
        ['wip-cards.py', '--task', 't2', '--state', str(state), '--arm', 'card=cg819:claude-ergo-req-819', '--cleanup', '--dry-run'],
    )
    assert cards.main() == 0
    assert cleaned[-1]['card']['instance'] == 'cg819-166a2f86'


def test_release_record_wip_slot_and_enrich_slot_registration(tmp_path):
    """release_record_wip_slot writes optional lifecycle fields cleanly and enrich backfills minimal records."""
    cache_root = tmp_path / 'caches'
    wt = tmp_path / 'wt'
    _init_git_repo(wt, message='wt-init')
    common = ROOT / 'scripts/lib/release-common.sh'

    env = {
        **minimal_env(),
        'CUTEAFD_CACHE_ROOT': str(cache_root),
        'WIP_INSTANCE': 'cg819-166a2f86',
        'PEERSWARM_PEER': 'claude',
        'PEERSWARM_ITEM_ID': '819',
        'CUTEAFD_WIP_TASK': 'claude-ergo-req-819-build2',
        'CUTEAFD_WIP_REVISION': SHA_B,
        'CUTEAFD_WIP_CLONED_FROM': 'claude804',
        'CUTEAFD_WIP_REQUESTED_INSTANCE': 'cg819',
        'CUTEAFD_WIP_REQUESTED_SLOT': 'claude-ergo-req-819',
    }
    subprocess.run(
        ['bash', '-c', 'set -euo pipefail; source "$1"; repo_root="$2"; release_record_wip_slot "$3"',
         'test', str(common), str(wt), 'claude-ergo-req-819-166a2f86'],
        check=True, env=env, capture_output=True, text=True,
    )
    rec = json.loads((cache_root / 'wip-slots/cg819-166a2f86/claude-ergo-req-819-166a2f86.json').read_text())
    assert rec['owner'] == 'claude' and rec['item_id'] == 819 and rec['revision'] == SHA_B
    assert rec['requested_instance'] == 'cg819' and rec['requested_slot'] == 'claude-ergo-req-819'

    # Minimal legacy record -> enrich backfills without losing workdir/branch.
    min_dir = cache_root / 'wip-slots/plain'
    min_dir.mkdir(parents=True)
    (min_dir / 'slot-plain.json').write_text(json.dumps({
        'slot': 'slot-plain', 'wip_instance': 'plain', 'workdir': '/tmp/src', 'branch': 'work/a/b',
    }), encoding='utf-8')
    lc.enrich_slot_registration(
        cache_root, instance='plain', slot='slot-plain', owner='claude', item_id=819,
        task='t-plain', revision=SHA_B, requested_instance='plain', requested_slot='slot-plain',
    )
    enriched = json.loads((min_dir / 'slot-plain.json').read_text())
    assert enriched['workdir'] == '/tmp/src' and enriched['branch'] == 'work/a/b'
    assert enriched['owner'] == 'claude' and enriched['item_id'] == 819 and enriched['revision'] == SHA_B


# ---------------------------------------------------------------------------
# 9. Review #3032 R3 regressions (I1–I5 + nits)
# ---------------------------------------------------------------------------


def test_failed_from_slot_clone_rolls_back_local_and_spark_slots_and_allows_retry(tmp_path):
    """Important 1 (R3+R4) + Nit 2: when `--from-slot` creates a brand-new clone destination
    and compilation fails before sealing — including on a real LAN seed (`kakapo`) AFTER
    `wip_build_resource_release explicit` has released the seed lease — `wip.sh`'s EXIT
    handler removes the newly created local and Spark clone slots (and owner metadata) so the
    base binary is never left validly sealed under commit B's name, existing slots stay
    untouched, and retrying commit B succeeds. Also verifies: (a) slot-owners generation
    mismatch skips deletion safely on both local and Spark hosts, and (b) ssh failure prints
    a visible stderr warning naming the host and leftover Spark folder."""
    cache_root = tmp_path / 'caches'
    state_dir = cache_root / 'builds' / 'wip-claude804'
    spark_root = tmp_path / 'spark-kakapo' / 'builds' / 'wip-claude804'
    # Base slot (commit A) and existing good slot (commit A) on coordinator & LAN seed kakapo.
    _seal_real_slot(
        state_dir, instance='claude804', slot='claude804', role='coordinator',
        revision=SHA_A, binary_marker='BIN_BASE_804', generation='g-base',
    )
    _seal_real_slot(
        state_dir, instance='claude804', slot='claude-ingress820', role='coordinator',
        revision=SHA_A, binary_marker='BIN_GOOD_A', generation='g-good',
    )
    lc.record_slot_owner(
        state_dir, instance='claude804', slot='claude-ingress820',
        requested_slot='claude-ingress820', from_slot='claude804',
        revision=SHA_A, owner='claude', item_id=820,
    )
    _seal_real_slot(
        spark_root, instance='claude804', slot='claude804', role='spark-expert',
        revision=SHA_A, binary_marker='BIN_SPARK_BASE', generation='g-sp-base',
    )

    # Resolve commit B with --auto-name -> fresh claude-ingress820-166a2f86.
    res = lc.resolve_slot_target(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820',
        from_slot='claude804', revision=SHA_B, owner='claude', item_id=820, auto_name=True,
    )
    new_slot = res['slot']
    assert new_slot == 'claude-ingress820-166a2f86'

    # Execute the real rollback/exit helpers sliced directly from wip.sh with real
    # wip-slot-reuse.py cloning and a stubbed ssh operating on `spark_root`.
    wip_text = (ROOT / 'wip.sh').read_text(encoding='utf-8')
    helpers = wip_text[wip_text.index('wip_clone_created_slot=0'):wip_text.index('# wip-cards bounds a build')]
    stub_bin = tmp_path / 'stub-bin'
    stub_bin.mkdir()
    ssh_stub = stub_bin / 'ssh'
    ssh_stub.write_text(
        '#!/usr/bin/env bash\n'
        'set -euo pipefail\n'
        'while [[ "$1" == -* ]]; do\n'
        '  case "$1" in -o) shift 2 ;; *) shift ;; esac\n'
        'done\n'
        'host="$1"; shift\n'
        'exec bash -c "$*"\n',
        encoding='utf-8',
    )
    ssh_stub.chmod(0o755)

    # Case 1: Real LAN seed `kakapo` where `wip_build_resource_release explicit` runs and
    # releases the seed lease BEFORE coordinator compile fails -> BOTH local AND kakapo rolled back!
    harness = (
        'set -euo pipefail\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        + helpers
        + f'\nstate_dir={str(state_dir)!r}\n'
        + f'spark_root={str(spark_root)!r}\n'
        + f'slot={new_slot!r}\n'
        + 'from_slot=claude804\n'
        + 'wip_generation=gen-fail-b\n'
        + 'wip_granted_seed=kakapo\n'
        + 'sleep 60 &\n'
        + 'wip_build_resource_pid=$!\n'
        + 'trap wip_build_resource_release EXIT\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"\n'
        + f'python3 {str(ROOT / "scripts/lib/wip_slot_lifecycle.py")!r} record-slot-owner --state-dir "$state_dir" --instance claude804 --slot "$slot" --requested-slot claude-ingress820 --from-slot "$from_slot" --revision {SHA_B!r} --owner claude --item-id 820\n'
        + 'wip_clone_created_slot=1\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} clone --root "$state_dir" --slot "$slot" --role coordinator --generation "$wip_generation" --source "$state_dir/slots/$from_slot/coordinator"\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$spark_root" --slot "$slot" --generation "$wip_generation"\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} clone --root "$spark_root" --slot "$slot" --role spark-expert --generation "$wip_generation" --source "$spark_root/slots/$from_slot/spark-expert"\n'
        + 'wip_clone_created_remote_hosts+=(kakapo)\n'
        + 'wip_clone_created_remote_roots+=("$spark_root")\n'
        + 'test -s "$state_dir/slots/$slot/coordinator/FINGERPRINT"\n'
        + 'test -s "$spark_root/slots/$slot/spark-expert/FINGERPRINT"\n'
        + '# Release the kakapo LAN seed lease mid-build (as wip.sh:2606 does before coordinator compile).\n'
        + 'wip_build_resource_release explicit\n'
        + 'test -z "${wip_granted_seed:-}" && test -z "${wip_build_resource_pid:-}"\n'
        + 'test -s "$state_dir/slots/$slot/coordinator/FINGERPRINT"\n'
        + 'test -s "$spark_root/slots/$slot/spark-expert/FINGERPRINT"\n'
        + '# Simulate coordinator compile failure BEFORE wip_build_sealed=1!\n'
        + 'exit 1\n'
    )
    proc = subprocess.run(
        ['bash', '-c', harness],
        env={**minimal_env(), 'PATH': f'{stub_bin}:{os.environ["PATH"]}'},
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 1
    assert f'rolled back failed --from-slot clone destination {state_dir}/slots/{new_slot}' in proc.stderr
    assert f'rolled back failed --from-slot clone destination kakapo:{spark_root}/slots/{new_slot}' in proc.stderr

    # On disk after failed clone compile:
    assert not (state_dir / 'slots' / new_slot).exists(), 'failed clone slot must not remain on coordinator'
    assert not (state_dir / 'slot-owners' / f'{new_slot}.meta.json').exists()
    assert not (state_dir / 'slot-owners' / new_slot).exists()
    assert not (spark_root / 'slots' / new_slot).exists(), 'failed clone slot must not remain on LAN seed kakapo'
    assert not (spark_root / 'slot-owners' / new_slot).exists()
    # Pre-existing base and commit-A slots are untouched!
    assert (state_dir / 'slots/claude-ingress820/coordinator/workspace/.cuteafd-wip/cuteafd').read_text().strip() == 'BIN_GOOD_A'
    assert (state_dir / 'slots/claude804/coordinator/workspace/.cuteafd-wip/cuteafd').read_text().strip() == 'BIN_BASE_804'
    assert (spark_root / 'slots/claude804/spark-expert/workspace/.cuteafd-wip/cuteafd').read_text().strip() == 'BIN_SPARK_BASE'

    # Retrying commit B immediately succeeds cleanly!
    retry = lc.resolve_slot_target(
        state_dir, cache_root, instance='claude804', slot='claude-ingress820',
        from_slot='claude804', revision=SHA_B, owner='claude', item_id=820, auto_name=True,
    )
    assert retry['slot'] == new_slot and retry['action'] == 'commit-derived-clone'

    # Case 2 (Nit 2): Generation mismatch in slot-owners/<slot> MUST refuse deletion on BOTH
    # local and Spark hosts and log clear skip lines!
    harness_gen_mismatch = (
        'set -euo pipefail\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        + helpers
        + f'\nstate_dir={str(state_dir)!r}\n'
        + f'spark_root={str(spark_root)!r}\n'
        + f'slot={new_slot!r}\n'
        + 'from_slot=claude804\n'
        + 'wip_generation=gen-old-build\n'
        + 'trap wip_build_resource_release EXIT\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"\n'
        + 'wip_clone_created_slot=1\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} clone --root "$state_dir" --slot "$slot" --role coordinator --generation "$wip_generation" --source "$state_dir/slots/$from_slot/coordinator"\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$spark_root" --slot "$slot" --generation "$wip_generation"\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} clone --root "$spark_root" --slot "$slot" --role spark-expert --generation "$wip_generation" --source "$spark_root/slots/$from_slot/spark-expert"\n'
        + 'wip_clone_created_remote_hosts+=(kakapo)\n'
        + 'wip_clone_created_remote_roots+=("$spark_root")\n'
        + '# Another build took ownership of slot-owners/<slot> on both hosts.\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$state_dir" --slot "$slot" --generation gen-newer-owner\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$spark_root" --slot "$slot" --generation gen-newer-owner\n'
        + 'exit 1\n'
    )
    proc_gen = subprocess.run(
        ['bash', '-c', harness_gen_mismatch],
        env={**minimal_env(), 'PATH': f'{stub_bin}:{os.environ["PATH"]}'},
        capture_output=True, text=True, timeout=30,
    )
    assert proc_gen.returncode == 1
    assert 'skipped local rollback' in proc_gen.stderr and 'gen-newer-owner' in proc_gen.stderr
    assert 'skipped remote rollback' in proc_gen.stderr and f'kakapo:{spark_root}/slots/{new_slot}' in proc_gen.stderr
    assert (state_dir / 'slots' / new_slot / 'coordinator/FINGERPRINT').is_file()
    assert (spark_root / 'slots' / new_slot / 'spark-expert/FINGERPRINT').is_file()

    # Clean up the gen-newer-owner test artifacts before Case 3.
    import shutil
    shutil.rmtree(state_dir / 'slots' / new_slot)
    shutil.rmtree(spark_root / 'slots' / new_slot)

    # Case 3: When ssh fails during Spark rollback, print a visible stderr warning naming the
    # host and leftover Spark folder instead of silently swallowing the failure!
    fail_bin = tmp_path / 'fail-ssh-bin'
    fail_bin.mkdir()
    fail_ssh = fail_bin / 'ssh'
    fail_ssh.write_text(
        '#!/usr/bin/env bash\n'
        'echo "ssh: connect to host kakapo port 22: Connection timed out" >&2\n'
        'exit 255\n',
        encoding='utf-8',
    )
    fail_ssh.chmod(0o755)
    harness_ssh_fail = (
        'set -euo pipefail\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        + helpers
        + f'\nstate_dir={str(state_dir)!r}\n'
        + f'spark_root={str(spark_root)!r}\n'
        + f'slot={new_slot!r}\n'
        + 'from_slot=claude804\n'
        + 'wip_generation=gen-ssh-fail\n'
        + 'trap wip_build_resource_release EXIT\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"\n'
        + 'wip_clone_created_slot=1\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} clone --root "$state_dir" --slot "$slot" --role coordinator --generation "$wip_generation" --source "$state_dir/slots/$from_slot/coordinator"\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$spark_root" --slot "$slot" --generation "$wip_generation"\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} clone --root "$spark_root" --slot "$slot" --role spark-expert --generation "$wip_generation" --source "$spark_root/slots/$from_slot/spark-expert"\n'
        + 'wip_clone_created_remote_hosts+=(kakapo)\n'
        + 'wip_clone_created_remote_roots+=("$spark_root")\n'
        + 'exit 1\n'
    )
    proc_ssh = subprocess.run(
        ['bash', '-c', harness_ssh_fail],
        env={**minimal_env(), 'PATH': f'{fail_bin}:{os.environ["PATH"]}'},
        capture_output=True, text=True, timeout=30,
    )
    assert proc_ssh.returncode == 1
    assert not (state_dir / 'slots' / new_slot).exists(), 'local rollback still runs when ssh fails'
    assert (spark_root / 'slots' / new_slot / 'spark-expert/FINGERPRINT').is_file()
    assert 'WARNING: remote rollback' in proc_ssh.stderr
    assert f'kakapo:{spark_root}/slots/{new_slot}' in proc_ssh.stderr
    assert 'ssh exit 255' in proc_ssh.stderr

    # Case 4: When wip_build_sealed=1 (or exit 0), rollback must NOT delete the sealed slot.
    harness_ok = (
        'set -euo pipefail\n'
        'release_is_lan_seed() { return 1; }\n'
        + helpers
        + f'\nstate_dir={str(state_dir)!r}\n'
        + f'slot={new_slot!r}\n'
        + 'wip_generation=gen-sealed\n'
        + 'trap wip_build_resource_release EXIT\n'
        + f'python3 {str(ROOT / "scripts/build/wip-slot-reuse.py")!r} claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"\n'
        + 'mkdir -p "$state_dir/slots/$slot/coordinator"\n'
        + 'wip_clone_created_slot=1\n'
        + 'wip_build_sealed=1\n'
        + 'exit 1\n'
    )
    proc_ok = subprocess.run(['bash', '-c', harness_ok], capture_output=True, text=True, timeout=30)
    assert proc_ok.returncode == 1
    assert (state_dir / 'slots' / new_slot / 'coordinator').is_dir()


def test_arm_wip_with_arm_repo_verifies_sealed_revision_in_preflight(monkeypatch, tmp_path, capsys):
    """Important 2 (R4): `--arm-wip` + `--arm-repo` verifies `.cuteafd-source-revision` strictly
    on coordinator (`raptor`) and on non-cloned Spark roles, accepts a cloned Spark role whose
    `META.json` carries `cloned_from` (as in `--role coordinator --from-slot`) with an
    informative log note, refuses coordinator mismatch (even with `cloned_from`), and records
    `sealed_source_revision` on every host in `artifacts` with or without
    `--allow-arm-repo-mismatch`."""
    repo_a = tmp_path / 'repo-a'
    rev_a = _init_git_repo(repo_a, message='rev-a')
    repo_b = tmp_path / 'repo-b'
    rev_b = _init_git_repo(repo_b, message='rev-b')

    # 0. Real wip-slot-reuse.py clone + real slot_check exposes both cloned_from and sealed_source_revision!
    clone_root = tmp_path / 'clone-root'
    _seal_real_slot(
        clone_root, instance='claude804', slot='claude804', role='coordinator',
        revision=rev_a, binary_marker='BIN_BASE', generation='g-base',
    )
    slot_reuse.claim(clone_root, 'claude-clone', 'g-clone')
    clone_args = type('Args', (), {
        'root': str(clone_root), 'slot': 'claude-clone', 'role': 'coordinator',
        'generation': 'g-clone', 'source': str(clone_root / 'slots/claude804/coordinator'),
    })()
    assert slot_reuse.copy_slot(clone_args, clone=True) == 0
    real_clone_meta = json.loads(cards.slot_check(
        {'instance': 'claude804', 'slot': 'claude-clone', 'root': str(clone_root)}, 'raptor',
    ))
    assert real_clone_meta['cloned_from'] == 'claude804'
    assert real_clone_meta['sealed_source_revision'] == rev_a

    monkeypatch.setattr(cards, 'container_targets', lambda job: None)
    monkeypatch.setattr(cards, 'preflight_deployment', lambda job, arm: {
        'spark_roles': [{'rank': 0, 'experts': False, 'audio_encoder': False}],
        'artifact_requirements': {},
    })
    monkeypatch.setattr(cards, 'resolve_container_keys', lambda entry: {'sparks': ['ostrich']})

    fake_job = {
        'card': 'c1', 'arm': 'cand', 'probes': [],
        'needs': {'coordinator': [], 'spark': [], 'audio': False},
        'entry': {'set': {}, 'family': 'ergo', 'sparks': ['ostrich'], 'run_args': ['--wip', 'claude-ingress820']},
    }

    # 1. Resolve --arm-wip arm with --arm-repo pointing at rev_b while both roles are sealed at rev_a -> FAILS CLOSED!
    arms_bad = {'cand': {'instance': 'cand', 'slot': 'claude-ingress820', 'wip_instance': 'claude804'}}
    cards.resolve_launchers(arms_bad, [f'cand={repo_b}'], {}, repo_a, tmp_path, 't1', dry=False)
    assert arms_bad['cand']['explicit_arm_repo'] is True
    assert arms_bad['cand']['repo_commit'] == rev_b
    assert arms_bad['cand']['arm_repo_revision'] == rev_b

    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_a,
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    with pytest.raises(ValueError) as exc_bad:
        cards.preflight_job(fake_job, arms_bad['cand'])
    msg = str(exc_bad.value)
    assert 'raptor: slot claude804:claude-ingress820 sealed source revision' in msg
    assert 'ostrich: slot claude804:claude-ingress820 sealed source revision' in msg
    assert '--allow-arm-repo-mismatch' in msg

    # 2a. Coordinator matches rev_b, Spark ostrich holds rev_a WITHOUT cloned_from -> STILL REFUSED!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_b if host == 'raptor' else rev_a,
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    with pytest.raises(ValueError, match=r'ostrich: slot claude804:claude-ingress820 sealed source revision'):
        cards.preflight_job(fake_job, arms_bad['cand'])

    # 2b. Coordinator matches rev_b, Spark ostrich holds rev_a WITH cloned_from -> ACCEPTED with note
    # AND BOTH rev_b (raptor) and rev_a (ostrich) recorded in sealed_source_revision!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_b if host == 'raptor' else rev_a,
        **({'cloned_from': 'claude804'} if host != 'raptor' else {}),
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    capsys.readouterr()
    artifacts_cloned = cards.preflight_job(fake_job, arms_bad['cand'])
    out_cloned = capsys.readouterr().out
    assert 'ostrich: slot claude804:claude-ingress820' in out_cloned
    assert 'cloned_from=claude804' in out_cloned
    assert rev_a in out_cloned and rev_b in out_cloned
    assert artifacts_cloned['raptor']['sealed_source_revision'] == rev_b
    assert artifacts_cloned['ostrich']['sealed_source_revision'] == rev_a

    # 2c. Coordinator mismatches rev_a != rev_b EVEN IF coordinator carries cloned_from -> STILL REFUSED!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_a,
        'cloned_from': 'claude804',
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    with pytest.raises(ValueError, match=r'raptor: slot claude804:claude-ingress820 sealed source revision'):
        cards.preflight_job(fake_job, arms_bad['cand'])

    # 2d. Spark with cloned_from but TAMPERED (unsealed) .cuteafd-source-revision -> STILL REFUSED!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_b if host == 'raptor' else None,
        **({'cloned_from': 'claude804', 'sealed_source_revision_unsealed': True} if host != 'raptor' else {}),
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    with pytest.raises(ValueError, match=r'ostrich: slot claude804:claude-ingress820 sealed source revision'):
        cards.preflight_job(fake_job, arms_bad['cand'])

    # 3. With explicit --allow-arm-repo-mismatch -> SUCCEEDS AND records both sealed commits!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_a,
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    arms_override = {'cand': {'instance': 'cand', 'slot': 'claude-ingress820', 'wip_instance': 'claude804'}}
    cards.resolve_launchers(
        arms_override, [f'cand={repo_b}'], {}, repo_a, tmp_path, 't1', dry=False,
        allow_arm_repo_mismatch=True,
    )
    assert arms_override['cand']['allow_arm_repo_mismatch'] is True
    artifacts_override = cards.preflight_job(fake_job, arms_override['cand'])
    assert set(artifacts_override) == {'raptor', 'ostrich'}
    assert artifacts_override['raptor']['sealed_source_revision'] == rev_a
    assert artifacts_override['ostrich']['sealed_source_revision'] == rev_a

    # 4. Matching revision (both raptor and ostrich sealed at rev_b) -> SUCCEEDS without override!
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': rev_b,
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    artifacts_ok = cards.preflight_job(fake_job, arms_bad['cand'])
    assert set(artifacts_ok) == {'raptor', 'ostrich'}
    assert artifacts_ok['raptor']['sealed_source_revision'] == rev_b
    assert artifacts_ok['ostrich']['sealed_source_revision'] == rev_b

    # 5. Dirty --arm-repo matches dirty sealed slot and mismatches clean slot.
    (repo_b / 'f.txt').write_text('dirty-edit\n', encoding='utf-8')
    arms_dirty = {'cand': {'instance': 'cand', 'slot': 'claude-ingress820', 'wip_instance': 'claude804'}}
    cards.resolve_launchers(arms_dirty, [f'cand={repo_b}'], {}, repo_a, tmp_path, 't1', dry=False)
    assert arms_dirty['cand']['arm_repo_revision'] == f'{rev_b} dirty'
    with pytest.raises(ValueError, match='--allow-arm-repo-mismatch'):
        cards.preflight_job(fake_job, arms_dirty['cand'])
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps({
        'slot': arm['slot'], 'seal_sha256': 'a' * 64, 'artifact_manifest_sha256': 'b' * 64,
        'sealed_source_revision': f'{rev_b} dirty',
        'contents': {'packages': [], 'spark_variants': [], 'audio': None, 'pcm_audio': None, 'tp_roles': None},
    }))
    artifacts_dirty = cards.preflight_job(fake_job, arms_dirty['cand'])
    assert artifacts_dirty['raptor']['sealed_source_revision'] == f'{rev_b} dirty'
    assert artifacts_dirty['ostrich']['sealed_source_revision'] == f'{rev_b} dirty'


def test_two_arm_wip_runs_in_one_state_folder_refuse_live_lock_and_slot_overwrite(monkeypatch, tmp_path):
    """Important 2: a live run holds an exclusive flock on `<state>/.wip-cards.lock` (never
    during `--dry-run`) blocking concurrent `--arm-wip` runs immediately with holder info; and
    sequential `--arm-wip` runs targeting a state dir with existing `plan.json` / `job.json` /
    `matrix.json` for a DIFFERENT slot fail closed without touching files (while `--resume`
    with matching slots and build-only `plan.json` replacement work cleanly)."""
    kit_dir = tmp_path / 'kit'
    kit_dir.mkdir()
    cfg = kit_dir / 'tiny.config'
    cfg.write_text('FAMILY=ergo\nMODEL_ID=x/y\nSPARK_COUNT=0\nRTX_GPUS=1\nCOORDINATOR_GPUS=1\n', encoding='utf-8')
    (kit_dir / 'matrix-tiny.json').write_text(json.dumps({
        'entries': [{'name': 'tiny-card', 'family': 'ergo', 'config': str(cfg), 'sparks': [], 'set': {}}],
    }), encoding='utf-8')
    fake_repo = tmp_path / 'fake-repo'
    _init_git_repo(fake_repo, message='r1')

    monkeypatch.setattr(cards, 'check_launcher_submodules', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'resolve_launchers', lambda arms, *a, **kw: [
        arm.update({'repo': str(fake_repo), 'repo_commit': SHA_A}) for arm in arms.values()
    ])
    monkeypatch.setattr(cards, 'dry_run_deployments', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'requested_panels', lambda *a, **kw: {'baseline'})
    monkeypatch.setattr(cards, 'slot_needs', lambda *a, **kw: {'coordinator': [], 'spark': [], 'audio': False})
    monkeypatch.setattr(cards, 'resolve_binary', lambda *a, **kw: '/bin/true')
    monkeypatch.setattr(cards, 'current_card_reports', lambda *a, **kw: [])
    monkeypatch.setattr(cards, 'install_stop_handlers', lambda: None)

    # Part A: Real cross-process exclusive flock contention on <state>/.wip-cards.lock.
    live_state = tmp_path / 'runs-live'
    live_state.mkdir()
    ready_file = tmp_path / 'lock-held.ready'
    holder_code = (
        'import fcntl, json, os, pathlib, sys, time\n'
        'lp = pathlib.Path(sys.argv[1])\n'
        'rf = pathlib.Path(sys.argv[2])\n'
        'fd = os.open(lp, os.O_RDWR | os.O_CREAT, 0o644)\n'
        'fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        'payload = json.dumps({"pid": os.getpid(), "task": "run-1", "arms": {"cand": {"wip_instance": "claude804", "slot": "slotA"}}, "command": "wip-cards.py --arm-wip cand=claude804"})\n'
        'os.ftruncate(fd, 0); os.lseek(fd, 0, os.SEEK_SET); os.write(fd, payload.encode()); os.fsync(fd)\n'
        'rf.write_text(str(os.getpid()))\n'
        'time.sleep(30)\n'
    )
    holder = subprocess.Popen([sys.executable, '-c', holder_code, str(live_state / '.wip-cards.lock'), str(ready_file)])
    try:
        for _ in range(100):
            if ready_file.is_file() and ready_file.read_text().strip():
                break
            import time
            time.sleep(0.05)
        assert ready_file.is_file()
        holder_pid = ready_file.read_text().strip()

        # Live --arm-wip run targeting the locked state folder MUST fail closed immediately!
        monkeypatch.setattr(sys, 'argv', [
            'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
            '--task', 'run-2', '--state', str(live_state),
            '--arm', 'cand=c1:slotB', '--arm-wip', 'cand=claude804',
        ])
        with pytest.raises(ValueError) as exc_lock:
            cards.main()
        lock_msg = str(exc_lock.value)
        assert 'already locked by another live wip-cards run' in lock_msg
        assert f'pid={holder_pid}' in lock_msg
        assert 'slotA' in lock_msg

        # --dry-run NEVER acquires or touches the lock, so it still succeeds cleanly!
        monkeypatch.setattr(sys, 'argv', [
            'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
            '--task', 'run-2', '--state', str(live_state),
            '--arm', 'cand=c1:slotB', '--arm-wip', 'cand=claude804', '--dry-run',
        ])
        assert cards.main() == 0
    finally:
        holder.terminate()
        holder.wait(timeout=10)

    # After holder exits, lock is released cleanly!
    with cards.state_folder_lock(live_state, task='after', arms={'cand': {'instance': 'c1', 'slot': 'slotB'}}):
        info = json.loads((live_state / '.wip-cards.lock').read_text())
        assert info['pid'] == os.getpid() and info['task'] == 'after'

    # Part B: Sequential --arm-wip overwrite refusal (no exit file, no --build).
    arms_a = {'cand': {'instance': 'c1', 'wip_instance': 'claude804', 'slot': 'slotA'}}
    arms_b = {'cand': {'instance': 'c1', 'wip_instance': 'claude804', 'slot': 'slotB'}}

    # B1: plan.json with serving jobs for slotA refuses slotB, allows --resume slotA!
    st_plan = tmp_path / 'seq-plan'
    st_plan.mkdir()
    (st_plan / 'plan.json').write_text(json.dumps({
        'task': 'run-1',
        'arms': arms_a,
        'jobs': [{'card': 'tiny-card', 'arm': 'cand', 'repeat': 1}],
    }), encoding='utf-8')
    snap_p = _snapshot_tree(st_plan)
    with pytest.raises(ValueError, match=r'already holds plan\.json jobs for arm cand on claude804:slotA, not claude804:slotB'):
        cards.check_state_folder_conflicts(st_plan, {}, arms_b, resume=False)
    assert _snapshot_tree(st_plan) == snap_p
    cards.check_state_folder_conflicts(st_plan, {}, arms_a, resume=True)

    # B2: */matrix.json alone for slotA refuses slotB, allows --resume slotA!
    st_mat = tmp_path / 'seq-matrix'
    (st_mat / 'tiny-card-cand-r1').mkdir(parents=True)
    (st_mat / 'tiny-card-cand-r1/matrix.json').write_text(json.dumps({
        'build': 'wip-cards',
        'entries': [{'name': 'tiny-card-cand-r1', 'set': {'WIP_INSTANCE': 'claude804'}, 'run_args': ['--wip', 'slotA']}],
    }), encoding='utf-8')
    snap_m = _snapshot_tree(st_mat)
    with pytest.raises(ValueError, match=r'already holds tiny-card-cand-r1/matrix\.json targeting claude804:slotA'):
        cards.check_state_folder_conflicts(st_mat, {}, arms_b, resume=False)
    assert _snapshot_tree(st_mat) == snap_m
    cards.check_state_folder_conflicts(st_mat, {}, arms_a, resume=True)

    # B3: */job.json alone for slotA refuses slotB, allows --resume slotA!
    st_job = tmp_path / 'seq-job'
    (st_job / 'tiny-card-cand-r1').mkdir(parents=True)
    (st_job / 'tiny-card-cand-r1/job.json').write_text(json.dumps({
        'arm': 'cand',
        'entry': {'set': {'WIP_INSTANCE': 'claude804'}, 'run_args': ['--wip', 'slotA']},
    }), encoding='utf-8')
    snap_j = _snapshot_tree(st_job)
    with pytest.raises(ValueError, match=r'already holds tiny-card-cand-r1/job\.json for arm cand targeting claude804:slotA'):
        cards.check_state_folder_conflicts(st_job, {}, arms_b, resume=False)
    assert _snapshot_tree(st_job) == snap_j
    cards.check_state_folder_conflicts(st_job, {}, arms_a, resume=True)

    # B4: build-only plan.json (jobs: []) CAN be replaced cleanly!
    st_bo = tmp_path / 'seq-build-only'
    st_bo.mkdir()
    (st_bo / 'plan.json').write_text(json.dumps({'task': 'b1', 'arms': arms_a, 'jobs': []}), encoding='utf-8')
    cards.check_state_folder_conflicts(st_bo, {}, arms_b, resume=False)


def test_wip_sh_hand_run_without_peer_or_item_legacy_same_item_and_recreate(tmp_path):
    """Important 3 + dirty-tree notice: manual `./wip.sh` runs without PEERSWARM_PEER or
    PEERSWARM_ITEM_ID reuse the same commit, derive `<slot>-<sha8>` with `--auto-name`, and
    succeed with `--recreate` — while foreign-owned slots still fail closed! Legacy slots
    with matching `item_id` and no `owner` also work; dirty trees print the edit-loop notice."""
    # Stage a standalone git repo outside peerswarm.state so wip_resolve_peerswarm_item_id
    # leaves PEERSWARM_ITEM_ID genuinely unset (matching manual `./wip.sh` outside a task worktree).
    wt = tmp_path / 'manual-repo'
    rev_head = _init_git_repo(wt, message='manual-head')
    for name in ('scripts', 'python', 'rust', 'docker', 'third_party'):
        src = ROOT / name
        if src.exists():
            (wt / name).symlink_to(src)
    wip_copy = wt / 'wip.sh'
    wip_copy.write_bytes((ROOT / 'wip.sh').read_bytes())
    wip_copy.chmod(0o755)
    subprocess.run(['git', '-C', str(wt), 'add', 'wip.sh'], check=True)
    subprocess.run(['git', '-C', str(wt), 'commit', '-q', '-m', 'add wip.sh'], check=True)
    rev_head = subprocess.check_output(['git', '-C', str(wt), 'rev-parse', 'HEAD'], text=True).strip()
    tag_head = lc.commit_tag(rev_head)
    other_rev = SHA_A if rev_head != SHA_A else SHA_B

    cache_root = tmp_path / 'caches'
    state_dir = cache_root / 'builds' / 'wip'

    # 1. Manual unowned slot at SAME commit (`current`).
    _seal_real_slot(state_dir, instance='', slot='current', role='coordinator', revision=rev_head, binary_marker='BIN_CUR')
    # 2. Manual unowned slot at OTHER commit (`manual-old`).
    _seal_real_slot(state_dir, instance='', slot='manual-old', role='coordinator', revision=other_rev, binary_marker='BIN_OLD')
    # 3. Swarm foreign-owned slot (`swarm-claude`, owner=claude, item_id=820).
    _seal_real_slot(state_dir, instance='', slot='swarm-claude', role='coordinator', revision=other_rev, binary_marker='BIN_SWARM')
    lc.record_slot_owner(
        state_dir, instance='', slot='swarm-claude', requested_slot='swarm-claude',
        revision=other_rev, owner='claude', item_id=820,
    )
    # 4. Pre-#829 legacy slot with item_id=820 and NO owner (`legacy-item820`).
    _seal_real_slot(state_dir, instance='', slot='legacy-item820', role='coordinator', revision=other_rev, binary_marker='BIN_LEG')
    (cache_root / 'wip-slots').mkdir(parents=True, exist_ok=True)
    (cache_root / 'wip-slots' / 'legacy-item820.json').write_text(
        json.dumps({'slot': 'legacy-item820', 'wip_instance': '', 'item_id': 820}), encoding='utf-8',
    )

    cfg = tmp_path / 'build.config'
    cfg.write_text(
        'FAMILY=ergo\nMODEL_ID=wrldsuksgo2mars/Ergo-EXL3-K4-MC\n'
        'COORDINATOR_GPUS=1\nRTX_GPUS=1\nSPARK_COUNT=0\n',
        encoding='utf-8',
    )
    stub_bin = tmp_path / 'stub-bin'
    stub_bin.mkdir()
    for tool in ('docker', 'ssh', 'rsync', 'nvidia-smi', 'peerswarm'):
        p = stub_bin / tool
        p.write_text('#!/bin/sh\nexit 99\n', encoding='utf-8')
        p.chmod(0o755)

    clean_env = {
        k: v for k, v in minimal_env().items()
        if k not in ('PEERSWARM_PEER', 'PEERSWARM_ITEM_ID', 'PEERSWARM_ITEM', 'CUTEAFD_WIP_TASK', 'WIP_INSTANCE', 'WIP_ROOT')
    }
    clean_env.update({
        'PATH': f'{stub_bin}:{os.environ["PATH"]}',
        'CUTEAFD_CACHE_ROOT': str(cache_root),
        'WIP_ROOT': str(state_dir),
        'CUTEAFD_WIP_ERGO_AOT': 'ON',
        'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES': '',
        'CUTEAFD_WIP_EXPERT_FAMILIES': '',
        'CUTEAFD_WIP_GENERIC_SPARK_COUNTS': '',
        'CUTEAFD_WIP_SPARK_TP_ROLES': '',
    })

    # A. Hand-run same commit -> SUCCEEDS (reuse-same-commit)!
    r_same = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'current', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env=clean_env, capture_output=True, text=True, timeout=30,
    )
    assert r_same.returncode == 0, r_same.stderr
    assert 'WIP_RESOLVED_SLOT=current ' in r_same.stdout and 'action=reuse-same-commit' in r_same.stdout

    # B. Hand-run different commit WITHOUT --auto-name -> refuses with <slot>-<sha8>; WITH --auto-name -> SUCCEEDS!
    r_diff_no = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'manual-old', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env=clean_env, capture_output=True, text=True, timeout=30,
    )
    assert r_diff_no.returncode != 0 and f'manual-old-{tag_head}' in r_diff_no.stderr

    r_diff_auto = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'manual-old', '--auto-name', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env=clean_env, capture_output=True, text=True, timeout=30,
    )
    assert r_diff_auto.returncode == 0, r_diff_auto.stderr
    assert f'WIP_RESOLVED_SLOT=manual-old-{tag_head}' in r_diff_auto.stdout

    # C. Hand-run with --recreate on unowned slot -> SUCCEEDS!
    r_rec = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'manual-old', '--recreate', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env=clean_env, capture_output=True, text=True, timeout=30,
    )
    assert r_rec.returncode == 0, r_rec.stderr
    assert 'WIP_RESOLVED_SLOT=manual-old ' in r_rec.stdout and 'action=recreate' in r_rec.stdout

    # D. Hand-run against a FOREIGN swarm-owned slot STILL FAILS CLOSED (even with --auto-name or --recreate)!
    for flag in ('--auto-name', '--recreate'):
        r_for = subprocess.run(
            ['bash', str(wip_copy), '--slot', 'swarm-claude', flag, '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
            env=clean_env, capture_output=True, text=True, timeout=30,
        )
        assert r_for.returncode != 0, f'expected foreign refusal with {flag}'
        assert 'owner=claude' in r_for.stderr

    # E. Legacy slot with matching item_id=820 and no owner: claude/#820 SUCCEEDS with --auto-name; codex/#821 FAILS!
    r_leg_ok = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'legacy-item820', '--auto-name', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**clean_env, 'PEERSWARM_PEER': 'claude', 'PEERSWARM_ITEM_ID': '820'},
        capture_output=True, text=True, timeout=30,
    )
    assert r_leg_ok.returncode == 0, r_leg_ok.stderr
    assert f'WIP_RESOLVED_SLOT=legacy-item820-{tag_head}' in r_leg_ok.stdout

    r_leg_bad = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'legacy-item820', '--auto-name', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**clean_env, 'PEERSWARM_PEER': 'codex', 'PEERSWARM_ITEM_ID': '821'},
        capture_output=True, text=True, timeout=30,
    )
    assert r_leg_bad.returncode != 0

    # F. Peer-only (PEERSWARM_PEER=claude, no PEERSWARM_ITEM_ID) against peer-only slot -> SUCCEEDS!
    _seal_real_slot(state_dir, instance='', slot='peer-only', role='coordinator', revision=rev_head, binary_marker='BIN_P')
    lc.record_slot_owner(state_dir, instance='', slot='peer-only', revision=rev_head, owner='claude')
    r_peer_only = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'peer-only', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env={**clean_env, 'PEERSWARM_PEER': 'claude'},
        capture_output=True, text=True, timeout=30,
    )
    assert r_peer_only.returncode == 0, r_peer_only.stderr

    # G. Dirty working tree prints the edit-loop mutability notice!
    (wt / 'f.txt').write_text('dirty-change\n', encoding='utf-8')
    r_dirty = subprocess.run(
        ['bash', str(wip_copy), '--slot', 'fresh-dirty', '--role', 'coordinator', '--config', str(cfg), '--dry-run'],
        env=clean_env, capture_output=True, text=True, timeout=30,
    )
    assert r_dirty.returncode == 0, r_dirty.stderr
    assert '# note: dirty working tree — slot fresh-dirty is mutable across edit loops' in r_dirty.stdout


def test_resume_with_auto_name_and_default_commit_scoped_state_dir(monkeypatch, tmp_path):
    """Important 4: when `--auto-name` is set and `--state` is omitted, default state dir is
    `builds/<task>/<sha8>` so commit B never collides with commit A; and `--resume` forwards
    `resume=True` into `build_arms` so resuming an `--auto-name` run completes cleanly."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    repo = tmp_path / 'repo'
    rev_a = _init_git_repo(repo, message='commit-a')
    rev_b = _commit_in_repo(repo, 'commit-b')
    sha8_a = lc.commit_tag(rev_a)
    sha8_b = lc.commit_tag(rev_b)
    task = 'auto-resume-task'

    # Verify default_state_dir single-rev exact `builds/<task>/<sha8>` and multi-rev determinism.
    assert cards.default_state_dir(task, {'c': rev_a}, auto_name=False, builds_dir=builds_dir) == builds_dir / task
    assert cards.default_state_dir(task, {'c': rev_a}, auto_name=True, builds_dir=builds_dir) == builds_dir / task / sha8_a
    multi1 = cards.default_state_dir(task, {'a': rev_a, 'b': rev_b}, auto_name=True, builds_dir=builds_dir)
    multi2 = cards.default_state_dir(task, {'b': rev_b, 'a': rev_a}, auto_name=True, builds_dir=builds_dir)
    assert multi1 == multi2 and multi1.parent == builds_dir / task and len(multi1.name) == 8

    kit_dir = tmp_path / 'kit'
    kit_dir.mkdir()
    cfg = kit_dir / 'tiny.config'
    cfg.write_text('FAMILY=ergo\nMODEL_ID=x/y\nSPARK_COUNT=0\nRTX_GPUS=1\nCOORDINATOR_GPUS=1\n', encoding='utf-8')
    (kit_dir / 'matrix-tiny.json').write_text(json.dumps({
        'entries': [{'name': 'tiny-card', 'family': 'ergo', 'config': str(cfg), 'sparks': [], 'set': {}}],
    }), encoding='utf-8')

    def _fake_build(cmd, *, env=None, cwd=None, timeout=None):
        if any('wip-source-checkout.sh' in str(c) for c in cmd):
            rev_arg = cmd[-2]
            dest = Path(cmd[-1])
            subprocess.run(['git', '-C', str(repo), 'clone', '-q', str(repo), str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '-q', '--detach', rev_arg], check=True)
            return 0
        if env and any(str(c).endswith('wip.sh') for c in cmd):
            target_root = Path(env['WIP_ROOT'])
            target_inst = env['WIP_INSTANCE']
            target_slot = cmd[cmd.index('--slot') + 1]
            checked_rev = subprocess.check_output(['git', '-C', str(cwd), 'rev-parse', 'HEAD'], text=True).strip()
            _seal_real_slot(
                target_root, instance=target_inst, slot=target_slot, role='coordinator',
                revision=checked_rev, binary_marker=f'BIN_{checked_rev[:8]}', generation=f'g-{checked_rev[:8]}',
            )
            lc.record_slot_owner(
                target_root, instance=target_inst, slot=target_slot,
                requested_slot=env.get('CUTEAFD_WIP_REQUESTED_SLOT'), revision=checked_rev,
                owner=env.get('PEERSWARM_PEER'), item_id=env.get('PEERSWARM_ITEM_ID'),
                task=env.get('CUTEAFD_WIP_TASK'),
            )
        return 0

    monkeypatch.setattr(cards, 'run_build', _fake_build)
    monkeypatch.setattr(cards, 'resolve_builds', lambda items: {
        item.split('=', 1)[0]: item.split('=', 1)[1] for item in items
    })
    monkeypatch.setattr(cards, 'check_launcher_submodules', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'requested_panels', lambda *a, **kw: {'baseline'})
    monkeypatch.setattr(cards, 'binary_supports', lambda *a, **kw: None)
    monkeypatch.setattr(cards, 'slot_needs', lambda *a, **kw: {'coordinator': [], 'spark': [], 'audio': False})
    monkeypatch.setattr(cards, 'resolve_binary', lambda *a, **kw: '/bin/true')
    monkeypatch.setattr(cards, 'current_card_reports', lambda *a, **kw: [])
    monkeypatch.setattr(cards, 'install_stop_handlers', lambda: None)
    monkeypatch.setattr(cards, 'preflight_job', lambda job, arm: {'raptor': {'slot': arm['slot'], 'seal_sha256': 's-' + arm['slot']}})
    monkeypatch.setattr(cards, 'assert_absent', lambda job: None)

    @cards.contextlib.contextmanager
    def _fake_turn(*a, **kw):
        yield

    monkeypatch.setattr(cards, 'serving_turn', _fake_turn)
    smoke_mode = {'fail': False}

    def _fake_detached(cmd, log, exit_file, env):
        Path(log).write_text('ok\n', encoding='utf-8')
        code = 1 if smoke_mode['fail'] else 0
        Path(exit_file).write_text(f'{code}\n', encoding='utf-8')
        return type('P', (), {'code': code})()

    monkeypatch.setattr(cards, 'detached', _fake_detached)
    monkeypatch.setattr(cards, 'wait_detached', lambda p: p.code)
    monkeypatch.setattr(cards, 'summarize_job', lambda job, code: {
        'card': job['card'], 'arm': job['arm'], 'repeat': job['repeat'], 'simulated': False,
        'status': 'pass' if code == 0 else 'failed', 'exit_code': code,
        'precheck': {'speculator': 'none'},
    })
    monkeypatch.setenv('PEERSWARM_PEER', 'claude')
    monkeypatch.setenv('PEERSWARM_ITEM_ID', '829')

    # Run 1: Commit A with --auto-name and NO --state -> uses builds/<task>/<sha8A>.
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
        '--task', task, '--arm', 'c=i1:s1', '--build', f'c={rev_a}', '--auto-name',
    ])
    assert cards.main() == 0
    state_a = builds_dir / task / sha8_a
    assert (state_a / 'plan.json').is_file()
    assert json.loads((state_a / 'plan.json').read_text())['arms']['c']['instance'] == 'i1'

    # Run 2: Commit B with SAME --task, --auto-name, NO --state, and simulated serving failure!
    smoke_mode['fail'] = True
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
        '--task', task, '--arm', 'c=i1:s1', '--build', f'c={rev_b}', '--auto-name',
    ])
    assert cards.main() == 1
    state_b = builds_dir / task / sha8_b
    assert state_b != state_a and (state_b / 'plan.json').is_file()
    plan_b = json.loads((state_b / 'plan.json').read_text())
    assert plan_b['arms']['c']['instance'] == f'i1-{sha8_b}'
    assert plan_b['arms']['c']['slot'] == f's1-{sha8_b}'

    # Run 3: --resume on commit B with SAME CLI args -> MUST pass conflict checks in main AND build_arms!
    smoke_mode['fail'] = False
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards.py', '--kit', str(kit_dir), '--cards', 'tiny-card', '--matrix',
        '--task', task, '--arm', 'c=i1:s1', '--build', f'c={rev_b}', '--auto-name', '--resume',
    ])
    assert cards.main() == 0
    plan_b_resumed = json.loads((state_b / 'plan.json').read_text())
    assert plan_b_resumed['arms']['c']['instance'] == f'i1-{sha8_b}'
    assert plan_b_resumed['arms']['c']['build_resolution']['action'] == 'commit-derived-reuse'
    assert (state_b / 'tiny-card-c-r1/attempt-1/exit').is_file()


def test_clean_commit_build_key_mismatch_unsealed_reuse_from_slot_same_commit_and_submodule_check(monkeypatch, tmp_path):
    """Important 5 + Nits (same-commit --from-slot message, unsealed failed root reuse,
    and interrupted submodule checkout detection on `reuse-commit`)."""
    cache_root = tmp_path / 'caches'
    builds_dir = cache_root / 'builds'
    state_dir = builds_dir / 'wip-bk1'

    # 1. Clean commit build_key mismatch refuses without --auto-name and derives distinct slot with --auto-name!
    key_1 = '1' * 64
    key_2 = '2' * 64
    base_k1 = 'a' * 64
    base_k2 = 'b' * 64
    _seal_real_slot(
        state_dir, instance='bk1', slot='s1', role='coordinator',
        revision=SHA_A, binary_marker='BIN_K1', build_key=key_1,
    )
    lc.record_slot_owner(
        state_dir, instance='bk1', slot='s1', revision=SHA_A,
        owner='claude', item_id=829, base_build_key=base_k1,
    )

    # Same clean commit + same build_key -> reuse-same-commit.
    ok_same = lc.resolve_slot_target(
        state_dir, cache_root, instance='bk1', slot='s1', revision=SHA_A,
        owner='claude', item_id=829, build_key=key_1, base_build_key=base_k1,
    )
    assert ok_same['action'] == 'reuse-same-commit' and ok_same['slot'] == 's1'

    # Same clean commit + different META build_key -> FAILS CLOSED without --auto-name!
    with pytest.raises(lc.SlotCollisionError, match='with different build_key'):
        lc.resolve_slot_target(
            state_dir, cache_root, instance='bk1', slot='s1', revision=SHA_A,
            owner='claude', item_id=829, build_key=key_2, auto_name=False,
        )

    # Same clean commit + different base_build_key (e.g. Cargo features/families) -> FAILS CLOSED without --auto-name,
    # derives distinct slot WITH --auto-name!
    with pytest.raises(lc.SlotCollisionError, match='with different build options key'):
        lc.resolve_slot_target(
            state_dir, cache_root, instance='bk1', slot='s1', revision=SHA_A,
            owner='claude', item_id=829, base_build_key=base_k2, auto_name=False,
        )
    derived_bk = lc.resolve_slot_target(
        state_dir, cache_root, instance='bk1', slot='s1', revision=SHA_A,
        owner='claude', item_id=829, base_build_key=base_k2, auto_name=True,
    )
    assert derived_bk['action'] == 'commit-derived-fresh' and derived_bk['slot'] != 's1'

    # Dirty commit remains mutable across edit loops even with different build_key!
    _seal_real_slot(
        state_dir, instance='bk1', slot='s-dirty', role='coordinator',
        revision=f'{SHA_A} dirty', binary_marker='BIN_D', build_key=key_1,
    )
    lc.record_slot_owner(
        state_dir, instance='bk1', slot='s-dirty', revision=f'{SHA_A} dirty',
        owner='claude', item_id=829, base_build_key=base_k1,
    )
    dirty_ok = lc.resolve_slot_target(
        state_dir, cache_root, instance='bk1', slot='s-dirty', revision=f'{SHA_A} dirty',
        owner='claude', item_id=829, build_key=key_2, base_build_key=base_k2,
    )
    assert dirty_ok['action'] == 'reuse-same-commit'

    # 2. Nit: re-running --from-slot against a slot that ALREADY holds this exact commit
    # explicitly says it already holds this commit and suggests dropping --from-slot!
    with pytest.raises(lc.SlotCollisionError) as exc_same_clone:
        lc.resolve_slot_target(
            state_dir, cache_root, instance='bk1', slot='s1', from_slot='base',
            revision=SHA_A, owner='claude', item_id=829, auto_name=True,
        )
    assert 'already holds this commit' in str(exc_same_clone.value)
    assert 'Drop --from-slot' in str(exc_same_clone.value)

    # 3. Nit 7: unsealed WIP root from a failed compile at commit A can be reused directly by commit B!
    _write_wip_root(
        builds_dir, cache_root, task='t-unsealed', instance='unsealed1', slot='su1',
        revision=SHA_A, owner='claude', item_id=829, sealed=False,
    )
    res_unsealed = lc.resolve_build_target(
        builds_dir, cache_root, 't-unsealed', 'unsealed1', 'su1', SHA_B,
        owner='claude', item_id=829, auto_name=False,
    )
    assert res_unsealed['action'] == 'reuse-unsealed' and res_unsealed['instance'] == 'unsealed1'

    # Same for an unsealed wip.sh slot (directory created, claim written for SHA_A, no META.json).
    (state_dir / 'slots' / 'unsealed-slot').mkdir(parents=True, exist_ok=True)
    lc.record_slot_owner(
        state_dir, instance='bk1', slot='unsealed-slot', revision=SHA_A, owner='claude', item_id=829,
    )
    slot_unsealed = lc.resolve_slot_target(
        state_dir, cache_root, instance='bk1', slot='unsealed-slot', revision=SHA_B,
        owner='claude', item_id=829, auto_name=False,
    )
    assert slot_unsealed['action'] == 'reuse-unsealed' and slot_unsealed['slot'] == 'unsealed-slot'

    # 4. Interrupted source checkout: `reuse-commit` runs `submodule_problems` and fails closed!
    monkeypatch.setattr(cards.cuteafd_paths, 'builds_root', lambda repo=None: builds_dir)
    src_task = 't-sub'
    src_dir = builds_dir / src_task / lc.source_checkout_name('cand', SHA_A)
    actual_rev = _init_git_repo(src_dir, message='sub-test')
    real_src = builds_dir / src_task / lc.source_checkout_name('cand', actual_rev)
    src_dir.rename(real_src)
    monkeypatch.setattr(cards, 'submodule_problems', lambda path: ['third_party/sparkinfer is not initialized'])
    with pytest.raises(ValueError, match='incomplete checkout.*third_party/sparkinfer is not initialized'):
        cards.resolve_build_source(src_task, 'cand', actual_rev)
    monkeypatch.setattr(cards, 'submodule_problems', lambda path: [])
    resolved_src, mode = cards.resolve_build_source(src_task, 'cand', actual_rev)
    assert resolved_src == real_src and mode == 'reuse-commit'


def test_wip_cards_auto_name_forwards_flag_and_reads_back_build_key_derived_slot(monkeypatch, tmp_path):
    """Review #3038 Nit 1: when `wip-cards --auto-name` builds the SAME clean commit with
    different build options/build_key, `build_arms` forwards `--auto-name` + `--result-json`
    to `wip.sh` and reads back the derived slot so `arm['slot']`, `build-<arm>.json`,
    `plan.json`, and `verify_built_slot_revision` all track the new slot without a broken
    'Pass --auto-name' refusal or mutating the earlier slot."""
    builds_dir = _patch_build_arms_env(monkeypatch, tmp_path)
    repo = tmp_path / 'repo'
    rev_a = _init_git_repo(repo, message='clean-a')
    task = 'same-commit-diff-opts'

    # Pre-existing sealed slot i1:s1 at rev_a with options key K1 / build_key BK1.
    root = _write_wip_root(
        builds_dir, tmp_path, task=task, instance='i1', slot='s1',
        revision=rev_a, owner='claude', item_id=829, binary_marker='BIN_OPT1',
    )
    _seal_real_slot(
        root, instance='i1', slot='s1', role='coordinator',
        revision=rev_a, binary_marker='BIN_OPT1', generation='g-opt1', build_key='1' * 64,
    )
    lc.record_slot_owner(
        root, instance='i1', slot='s1', requested_slot='s1', revision=rev_a,
        owner='claude', item_id=829, task=task, base_build_key='a' * 64,
    )

    seen_cmds: list[list[str]] = []

    def _fake_run_build(cmd, *, env=None, cwd=None, timeout=None):
        if any('wip-source-checkout.sh' in str(c) for c in cmd):
            dest = Path(cmd[-1])
            subprocess.run(['git', '-C', str(repo), 'clone', '-q', str(repo), str(dest)], check=True)
            subprocess.run(['git', '-C', str(dest), 'checkout', '-q', '--detach', cmd[-2]], check=True)
            return 0
        if env and any(str(c).endswith('wip.sh') for c in cmd):
            seen_cmds.append(list(cmd))
            target_root = Path(env['WIP_ROOT'])
            target_inst = env['WIP_INSTANCE']
            req_slot = cmd[cmd.index('--slot') + 1]
            has_auto = '--auto-name' in cmd
            res_json = Path(cmd[cmd.index('--result-json') + 1]) if '--result-json' in cmd else None
            # Run the exact real resolve_slot_target with different build options key K2!
            resolved = lc.resolve_slot_target(
                target_root, tmp_path, instance=target_inst, slot=req_slot, revision=rev_a,
                owner=env.get('PEERSWARM_PEER'),
                item_id=int(env['PEERSWARM_ITEM_ID']) if env.get('PEERSWARM_ITEM_ID') else None,
                task=env.get('CUTEAFD_WIP_TASK'),
                auto_name=has_auto, build_key='2' * 64, base_build_key='b' * 64, role='coordinator',
            )
            final_slot = resolved['slot']
            _seal_real_slot(
                target_root, instance=target_inst, slot=final_slot, role='coordinator',
                revision=rev_a, binary_marker='BIN_OPT2', generation='g-opt2', build_key='2' * 64,
            )
            lc.record_slot_owner(
                target_root, instance=target_inst, slot=final_slot,
                requested_slot=env.get('CUTEAFD_WIP_REQUESTED_SLOT'), revision=rev_a,
                owner=env.get('PEERSWARM_PEER'), item_id=env.get('PEERSWARM_ITEM_ID'),
                task=env.get('CUTEAFD_WIP_TASK'), base_build_key='b' * 64,
            )
            if res_json is not None:
                lc.write_slot_result(
                    res_json, slot=final_slot, requested_slot=req_slot, instance=target_inst,
                    state_dir=target_root, revision=rev_a, action=resolved['action'],
                    auto_named=bool(resolved['auto_named']), redirected=bool(resolved['redirected']),
                    role='coordinator', owner=env.get('PEERSWARM_PEER'),
                    item_id=env.get('PEERSWARM_ITEM_ID'), task=env.get('CUTEAFD_WIP_TASK'),
                    dry_run=False, sealed=True,
                )
        return 0

    monkeypatch.setattr(cards, 'run_build', _fake_run_build)

    # 1. With --auto-name: wip-cards forwards --auto-name & --result-json and reads back derived slot!
    state_auto = tmp_path / 'st-auto'
    state_auto.mkdir()
    arms_auto = {'c': {'instance': 'i1', 'slot': 's1'}}
    cards.build_arms(
        {'c': rev_a}, arms_auto, [_coord_card()], state_auto, task, False, 'auto',
        owner='claude', item_id=829, auto_name=True,
    )
    assert len(seen_cmds) == 1
    assert '--auto-name' in seen_cmds[0]
    assert '--result-json' in seen_cmds[0]

    derived_slot = arms_auto['c']['slot']
    assert derived_slot != 's1' and derived_slot.startswith('s1-')
    assert arms_auto['c']['build_resolution']['auto_named'] is True
    assert arms_auto['c']['build_resolution']['redirected'] is True
    build_rec = json.loads((state_auto / 'build-c.json').read_text(encoding='utf-8'))
    assert build_rec['slot'] == derived_slot and build_rec['sealed'] is True and build_rec['auto_named'] is True
    plan_rec = json.loads((state_auto / 'plan.json').read_text(encoding='utf-8'))
    assert plan_rec['arms']['c']['slot'] == derived_slot
    # Original s1 untouched with BIN_OPT1; derived slot holds BIN_OPT2!
    assert (root / 'slots/s1/coordinator/workspace/.cuteafd-wip/cuteafd').read_text().strip() == 'BIN_OPT1'
    assert (root / f'slots/{derived_slot}/coordinator/workspace/.cuteafd-wip/cuteafd').read_text().strip() == 'BIN_OPT2'

    # 2. Without --auto-name: wip-cards does NOT forward --auto-name, and clean build_key mismatch refuses!
    state_no = tmp_path / 'st-no-auto'
    state_no.mkdir()
    with pytest.raises(lc.SlotCollisionError, match='with different build_key'):
        cards.build_arms(
            {'c': rev_a}, {'c': {'instance': 'i1', 'slot': 's1'}}, [_coord_card()],
            state_no, task, False, 'auto', owner='claude', item_id=829, auto_name=False,
        )
    assert len(seen_cmds) == 2
    assert '--auto-name' not in seen_cmds[1] and '--result-json' not in seen_cmds[1]

    # 3. auto_name_capable inspects source/wip.sh cleanly (True for current, False for legacy).
    monkeypatch.undo()
    modern_src = tmp_path / 'modern-src'
    modern_src.mkdir()
    (modern_src / 'wip.sh').write_text('#!/bin/sh\n# --auto-name --result-json\n', encoding='utf-8')
    legacy_src = tmp_path / 'legacy-src'
    legacy_src.mkdir()
    (legacy_src / 'wip.sh').write_text('#!/bin/sh\n# old wip.sh\n', encoding='utf-8')
    assert cards.auto_name_capable('deadbeef', source=modern_src) is True
    assert cards.auto_name_capable('deadbeef', source=legacy_src) is False
