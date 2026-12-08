"""Lean safety tests for scripts/dev/prune-worktrees and worktree_safety."""
import importlib.machinery
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts' / 'dev' / 'prune-worktrees'
sys.path.insert(0, str(ROOT / 'scripts' / 'lib'))
import worktree_safety  # noqa: E402


def git(path, *args):
    return subprocess.run(
        ['git', '-c', 'protocol.file.allow=always', '-C', str(path), *args],
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            'GIT_AUTHOR_NAME': 'Test',
            'GIT_AUTHOR_EMAIL': 'test@example.invalid',
            'GIT_COMMITTER_NAME': 'Test',
            'GIT_COMMITTER_EMAIL': 'test@example.invalid',
        },
    ).stdout.strip()


def _age_tree(root):
    old = time.time() - 7200
    for dirpath, _, filenames in os.walk(root, followlinks=False):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            if not fpath.is_symlink():
                os.utime(fpath, (old, old))


@pytest.fixture
def trees(tmp_path):
    root = tmp_path / 'main'
    root.mkdir()
    git(root, 'init', '-b', 'dev')
    (root / 'source').write_text('base\n')
    git(root, 'add', 'source')
    git(root, 'commit', '-m', 'Base')
    remote = tmp_path / 'origin.git'
    subprocess.run(['git', 'init', '--bare', str(remote)], check=True, capture_output=True)
    git(root, 'remote', 'add', 'origin', str(remote))
    git(root, 'push', 'origin', 'dev')
    paths = {}
    for name in ('merged', 'unmerged', 'dirty', 'live', 'pid', 'deleted', 'target', 'locked', 'never-pushed'):
        path = tmp_path / name
        git(root, 'worktree', 'add', '-b', 'work/' + name, str(path))
        paths[name] = path
        if name in ('unmerged', 'deleted', 'never-pushed'):
            (path / 'source').write_text(name)
            git(path, 'add', 'source')
            git(path, 'commit', '-m', name)
        if name != 'never-pushed':
            git(root, 'push', '-u', 'origin', 'work/' + name)
    git(root, 'push', 'origin', '--delete', 'work/deleted')
    (paths['dirty'] / 'unknown').write_text('preserve me')
    (paths['target'] / 'target-debug').mkdir()
    (paths['target'] / 'target-debug/artifact').write_text('output')
    git(root, 'worktree', 'lock', str(paths['locked']))
    detached = tmp_path / 'detached'
    git(root, 'worktree', 'add', '--detach', str(detached))
    paths['detached'] = detached
    for path in paths.values():
        _age_tree(path)
    recent = tmp_path / 'recent'
    git(root, 'worktree', 'add', '-b', 'work/recent', str(recent))
    paths['recent'] = recent
    home = tmp_path / 'home'
    pid_dir = home / 'Developer/cuteafd/peerswarm.state/caches/builds/pid'
    pid_dir.mkdir(parents=True)
    (pid_dir / 'worker.pid').write_text(str(os.getpid()))
    orphan = home / 'Developer/cuteafd-orphan'
    orphan.mkdir(parents=True)
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'], cwd=paths['live'])
    try:
        yield root, paths, home, orphan
    finally:
        proc.terminate()
        proc.wait(timeout=60)


def test_dry_run_and_apply_keep_protected_candidates_and_orphans(trees):
    root, paths, home, orphan = trees
    env = {**os.environ, 'HOME': str(home)}

    dry = subprocess.run([sys.executable, str(SCRIPT)], cwd=root, env=env, capture_output=True, text=True)
    assert dry.returncode == 0, dry.stderr
    removing, keeping = dry.stdout.split('keep (review)')
    for name in ('merged', 'deleted', 'target', 'detached'):
        assert str(paths[name]) in removing
    for name in ('dirty', 'live', 'pid', 'unmerged', 'locked', 'never-pushed', 'recent'):
        assert str(paths[name]) in keeping
        assert str(paths[name]) not in removing
    assert str(orphan) in keeping
    assert all(path.exists() for path in paths.values())

    applied = subprocess.run([sys.executable, str(SCRIPT), '--apply'], cwd=root, env=env, capture_output=True, text=True)
    assert applied.returncode == 0, applied.stderr
    for name in ('merged', 'deleted', 'target', 'detached'):
        assert not paths[name].exists()
    for name in ('dirty', 'live', 'pid', 'unmerged', 'locked', 'never-pushed', 'recent'):
        assert paths[name].exists()
    assert root.exists() and orphan.exists()


def test_recheck_candidate_refuses_branch_identity_and_eligibility_changes(tmp_path):
    loader = importlib.machinery.SourceFileLoader('prune_worktrees_mod', str(SCRIPT))
    spec = importlib.util.spec_from_loader('prune_worktrees_mod', loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)

    remote = tmp_path / 'origin.git'
    subprocess.run(['git', 'init', '--bare', '-b', 'dev', str(remote)], check=True, capture_output=True)
    main_repo = tmp_path / 'main'
    main_repo.mkdir()
    git(main_repo, 'init', '-b', 'dev')
    (main_repo / 'root.txt').write_text('base\n')
    git(main_repo, 'add', 'root.txt')
    git(main_repo, 'commit', '-m', 'base')
    git(main_repo, 'remote', 'add', 'origin', str(remote))
    git(main_repo, 'push', 'origin', 'dev')

    wt = tmp_path / 'wt-recheck'
    git(main_repo, 'worktree', 'add', '-b', 'work/recheck-race', str(wt))
    git(main_repo, 'push', '-u', 'origin', 'work/recheck-race')
    _age_tree(wt)
    main_git_dir = Path(git(main_repo, 'rev-parse', '--absolute-git-dir')).resolve(strict=True)
    head = git(wt, 'rev-parse', 'HEAD')
    resolved, dir_id, wt_git_dir = mod.capture_identity(wt, main_repo.resolve(strict=True), main_git_dir)
    snapshot = mod.CandidateSnapshot(
        raw_path=wt,
        resolved_path=resolved,
        dir_identity=dir_id,
        git_dir=wt_git_dir,
        branch='work/recheck-race',
        head=head,
        task='recheck-race',
        eligible_via='merged',
    )
    assert mod.recheck_candidate(main_repo, snapshot) is None

    # 1. Branch switch at the exact same SHA fails closed.
    git(wt, 'checkout', '-b', 'work/switched-same-sha')
    reason = mod.recheck_candidate(main_repo, snapshot)
    assert reason is not None and 'branch changed during scan' in reason
    git(wt, 'checkout', 'work/recheck-race')

    # 2. Directory identity mismatch fails closed.
    bad_id = mod.CandidateSnapshot(**{**snapshot.__dict__, 'dir_identity': (dir_id[0], dir_id[1] + 1)})
    reason = mod.recheck_candidate(main_repo, bad_id)
    assert reason is not None and 'directory identity changed' in reason

    # 3. Deleted-upstream eligibility revoked (branch re-pushed on origin) fails closed.
    wt_del = tmp_path / 'wt-deleted'
    git(main_repo, 'worktree', 'add', '-b', 'work/recheck-deleted', str(wt_del))
    (wt_del / 'root.txt').write_text('unmerged change\n')
    git(wt_del, 'add', 'root.txt')
    git(wt_del, 'commit', '-m', 'unmerged')
    git(main_repo, 'push', '-u', 'origin', 'work/recheck-deleted')
    git(main_repo, 'push', 'origin', '--delete', 'work/recheck-deleted')
    _age_tree(wt_del)
    del_head = git(wt_del, 'rev-parse', 'HEAD')
    del_res, del_id, del_git_dir = mod.capture_identity(wt_del, main_repo.resolve(strict=True), main_git_dir)
    del_snap = mod.CandidateSnapshot(
        raw_path=wt_del,
        resolved_path=del_res,
        dir_identity=del_id,
        git_dir=del_git_dir,
        branch='work/recheck-deleted',
        head=del_head,
        task='recheck-deleted',
        eligible_via='deleted-upstream',
    )
    assert mod.recheck_candidate(main_repo, del_snap) is None
    git(main_repo, 'push', 'origin', 'work/recheck-deleted')
    reason = mod.recheck_candidate(main_repo, del_snap)
    assert reason is not None and 'no longer eligible' in reason


def test_worktree_safety_fails_closed_on_mountinfo_env_and_confinement(tmp_path, monkeypatch):
    sub_remote = tmp_path / 'sub-origin.git'
    main_remote = tmp_path / 'main-origin.git'
    for bare in (sub_remote, main_remote):
        subprocess.run(['git', 'init', '--bare', '-b', 'main', str(bare)], check=True, capture_output=True)

    sub_seed = tmp_path / 'sub-seed'
    sub_seed.mkdir()
    git(sub_seed, 'init', '-b', 'main')
    (sub_seed / 'sub.txt').write_text('sub-base\n')
    git(sub_seed, 'add', 'sub.txt')
    git(sub_seed, 'commit', '-m', 'sub base')
    git(sub_seed, 'remote', 'add', 'origin', str(sub_remote))
    git(sub_seed, 'push', 'origin', 'main')

    main_repo = tmp_path / 'main'
    main_repo.mkdir()
    git(main_repo, 'init', '-b', 'dev')
    (main_repo / 'root.txt').write_text('root-base\n')
    git(main_repo, 'submodule', 'add', str(sub_remote), 'sub')
    git(main_repo, 'add', 'root.txt', '.gitmodules', 'sub')
    git(main_repo, 'commit', '-m', 'root base')
    git(main_repo, 'remote', 'add', 'origin', str(main_remote))
    git(main_repo, 'push', 'origin', 'dev')

    wt = tmp_path / 'wt-sub'
    git(main_repo, 'worktree', 'add', '-b', 'work/sub-safety', str(wt))
    git(wt, 'submodule', 'update', '--init')
    sub = wt / 'sub'

    # 1. Mountinfo active mount, malformed row, and missing table all fail closed.
    mountinfo = tmp_path / 'mountinfo'
    mountinfo.write_text(f'22 1 0:20 / / rw - ext4 /dev/sda1 rw\n99 22 0:45 / {wt}/sub rw - tmpfs tmpfs rw\n')
    assert 'active mount' in worktree_safety.active_mounts_under(wt, mountinfo_path=mountinfo)[0]
    malformed = tmp_path / 'mountinfo-bad'
    malformed.write_text('22 1 0:20 / / rw - ext4 /dev/sda1 rw\ncorrupt-row-without-separator\n')
    assert 'malformed mountinfo row 2' in worktree_safety.active_mounts_under(wt, mountinfo_path=malformed)[0]
    assert 'cannot read mount table' in worktree_safety.active_mounts_under(wt, mountinfo_path=tmp_path / 'missing')[0]

    # 2. Ambient Git repository/object-store env override fails closed.
    monkeypatch.setenv('GIT_DIR', str(tmp_path / 'ambient-override'))
    env_hazards = worktree_safety.worktree_hazards(wt, main_root=main_repo, allow_top_level_target_dirs=True)
    assert env_hazards and 'GIT_DIR' in env_hazards[0]
    monkeypatch.delenv('GIT_DIR', raising=False)

    # 3. Submodule gitdir escaping confinement and .git symlink both fail closed.
    sub_head = git(sub, 'rev-parse', 'HEAD')
    rogue = tmp_path / 'rogue-clone'
    subprocess.run(
        ['git', '-c', 'protocol.file.allow=always', 'clone', '-q', str(sub_remote), str(rogue)],
        check=True, capture_output=True,
    )
    git(rogue, 'checkout', '-q', '--detach', sub_head)
    (sub / '.git').write_text(f'gitdir: {rogue / ".git"}\n')
    esc_hazards = worktree_safety.worktree_hazards(wt, main_root=main_repo, allow_top_level_target_dirs=True)
    assert esc_hazards and 'escapes confinement' in esc_hazards[0]

    (sub / '.git').unlink()
    (sub / '.git').symlink_to(rogue / '.git')
    sym_hazards = worktree_safety.worktree_hazards(wt, main_root=main_repo, allow_top_level_target_dirs=True)
    assert sym_hazards and '.git is a symlink' in sym_hazards[0]
