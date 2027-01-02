"""Comprehensive fail-closed tests for explicit owner-approved --class logit-dumps (#1777 Part A PR 2)."""
from __future__ import annotations

import datetime as dt
import errno
import fcntl
import gc
import json
import os
from pathlib import Path
import shlex
import sqlite3
import subprocess
import sys
import types

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_LIB = str(_REPO_ROOT / 'scripts/lib')
if _SCRIPTS_LIB not in sys.path:
    sys.path.insert(0, _SCRIPTS_LIB)

import cache_gc_host_agent as agent  # noqa: E402
import cache_gc_multihost as mh  # noqa: E402
from hermetic_env import minimal_env  # noqa: E402

_CLI_PATH = _REPO_ROOT / 'scripts/dev/cache-gc'
_OPEN_CONNS: list[sqlite3.Connection] = []
_REAL_SCAN_PROCESSES_DETAILED = agent._scan_processes_detailed
_REAL_PROC_CHECK_TARGET = agent._proc_check_target
_REAL_SCAN_LIVE_DRIVER_REFS = agent.scan_live_driver_refs
_REAL_KACHE_DAEMON_PIDS = agent._kache_daemon_pids
_REAL_ACTIVE_LOCAL_WIP_SH_PIDS = agent._active_local_wip_sh_pids
_REAL_COLLECT_COORDINATOR_LIVE_PIDS = mh._collect_coordinator_live_pids
_ACTIVE_FAKE_PROC: Path | None = None


def _expose_proc_pid(pid: int) -> Path:
    """Expose a single live test-child PID inside the current hermetic fake /proc dir."""
    assert _ACTIVE_FAKE_PROC is not None, 'hermetic fake_proc fixture not active'
    link = _ACTIVE_FAKE_PROC / str(int(pid))
    if not link.exists() and not link.is_symlink():
        link.symlink_to(Path('/proc') / str(int(pid)))
    return link


@pytest.fixture(autouse=True)
def _hermetic_proc_root(tmp_path):
    """Isolate every unit test from live host /proc (immune to in-test monkeypatch.undo())."""
    global _ACTIVE_FAKE_PROC
    fake_proc = tmp_path / '_hermetic_proc'
    fake_proc.mkdir(exist_ok=True)
    prev_fake_proc = _ACTIVE_FAKE_PROC
    _ACTIVE_FAKE_PROC = fake_proc

    def _hermetic_scan_procs(
        root, *, ignore_self_pid=True, ignore_own_cmdline=False, proc_root=None, extra_roots=(), fd_only=False,
        target_inodes=None,
    ):
        return _REAL_SCAN_PROCESSES_DETAILED(
            root,
            ignore_self_pid=ignore_self_pid,
            ignore_own_cmdline=ignore_own_cmdline,
            proc_root=fake_proc if proc_root is None else proc_root,
            extra_roots=extra_roots,
            fd_only=fd_only,
            target_inodes=target_inodes,
        )

    def _hermetic_proc_check(target, *, cache_root, tokens=(), ignore_pids=None, proc_root=None):
        return _REAL_PROC_CHECK_TARGET(
            target,
            cache_root=cache_root,
            tokens=tokens,
            ignore_pids=ignore_pids,
            proc_root=fake_proc if proc_root is None else proc_root,
        )

    def _hermetic_live_drivers(*, proc_root=None, ignore_pids=None):
        return _REAL_SCAN_LIVE_DRIVER_REFS(
            proc_root=fake_proc if proc_root is None else proc_root,
            ignore_pids=ignore_pids,
        )

    def _hermetic_kache_pids(proc_root=None):
        return _REAL_KACHE_DAEMON_PIDS(proc_root=fake_proc if proc_root is None else proc_root)

    def _hermetic_local_wip_sh(proc_root=None):
        return _REAL_ACTIVE_LOCAL_WIP_SH_PIDS(proc_root=fake_proc if proc_root is None else proc_root)

    def _hermetic_live_pids(proc_root=None):
        return _REAL_COLLECT_COORDINATOR_LIVE_PIDS(fake_proc if proc_root is None else proc_root)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(agent, '_scan_processes_detailed', _hermetic_scan_procs)
        mp.setattr(agent, '_proc_check_target', _hermetic_proc_check)
        mp.setattr(agent, 'scan_live_driver_refs', _hermetic_live_drivers)
        mp.setattr(agent, '_kache_daemon_pids', _hermetic_kache_pids)
        mp.setattr(agent, '_active_local_wip_sh_pids', _hermetic_local_wip_sh)
        mp.setattr(mh, '_collect_coordinator_live_pids', _hermetic_live_pids)
        try:
            yield fake_proc
        finally:
            _ACTIVE_FAKE_PROC = prev_fake_proc


@pytest.fixture(autouse=True)
def _close_sqlite_conns_after_test():
    yield
    while _OPEN_CONNS:
        try:
            _OPEN_CONNS.pop().close()
        except sqlite3.Error:
            pass


def _create_full_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    _OPEN_CONNS.append(conn)
    conn.executescript("""
        CREATE TABLE items (
            id INTEGER PRIMARY KEY,
            title TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'done',
            branch TEXT,
            worktree_path TEXT
        );
        CREATE TABLE item_comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id INTEGER NOT NULL,
            author TEXT NOT NULL DEFAULT 'agy',
            body TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT NOT NULL DEFAULT '',
            item_id INTEGER,
            description TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL DEFAULT 'job',
            unit_name TEXT NOT NULL UNIQUE,
            host TEXT NOT NULL DEFAULT 'local',
            peer_id TEXT,
            item_id INTEGER,
            workdir TEXT NOT NULL DEFAULT '',
            locks_json TEXT NOT NULL DEFAULT '[]',
            command TEXT NOT NULL DEFAULT '',
            log_path TEXT NOT NULL DEFAULT '',
            exit_file TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'succeeded',
            started_at TEXT NOT NULL DEFAULT '2026-12-20T00:00:00Z'
        );
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL DEFAULT '',
            artifact_path TEXT,
            kind TEXT NOT NULL DEFAULT 'info',
            item_id INTEGER,
            acked_at TEXT
        );
        CREATE TABLE operator_asks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL DEFAULT 'answered',
            subject TEXT NOT NULL DEFAULT '',
            body TEXT NOT NULL DEFAULT '',
            artifact_path TEXT,
            item_id INTEGER,
            answer TEXT
        );
        CREATE TABLE reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL DEFAULT 'approved',
            artifact_path TEXT,
            branch TEXT,
            item_id INTEGER,
            summary TEXT NOT NULL DEFAULT '',
            report_path TEXT
        );
        CREATE TABLE resource_tickets (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            resources_json TEXT NOT NULL DEFAULT '[]',
            exclusive INTEGER NOT NULL DEFAULT 0,
            is_gate INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL DEFAULT 'released',
            pid INTEGER NOT NULL DEFAULT 1,
            pid_start_ticks INTEGER NOT NULL DEFAULT 1,
            owner TEXT NOT NULL DEFAULT '',
            command TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '2026-12-20T00:00:00Z',
            job_id INTEGER,
            fenced_job_id INTEGER,
            task TEXT,
            branch TEXT
        );
        CREATE TABLE merges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            branch TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'merged'
        );
        CREATE TABLE subagents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL DEFAULT 'done',
            worktree_path TEXT
        );
        INSERT OR IGNORE INTO items (id, title, body, status)
        VALUES (1777, 'cache-gc logit-dumps cleanup', 'default approval item for tests', 'open');
    """)
    conn.commit()
    return conn


def _make_fake_docker(bin_dir: Path, *, inspect_json: str = '[]', ps_lines: str = '') -> str:
    bin_dir.mkdir(parents=True, exist_ok=True)
    docker = bin_dir / 'docker'
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args[:1] == ['ps']:\n"
        f"    out = {ps_lines!r}\n"
        "    if out:\n"
        "        print(out)\n"
        "    sys.exit(0)\n"
        "if args[:1] == ['images'] or args[:2] == ['image', 'ls']:\n"
        "    sys.exit(0)\n"
        "if args[:2] == ['system', 'df']:\n"
        "    sys.exit(0)\n"
        f"print({inspect_json!r})\n",
        encoding='utf-8',
    )
    docker.chmod(0o755)
    return str(docker)


def _make_env(tmp_path: Path) -> dict:
    repo = tmp_path / 'repo'
    state = repo / 'peerswarm.state'
    caches = state / 'caches'
    work_data = state / 'work' / 'data'
    (repo / 'docs').mkdir(parents=True, exist_ok=True)
    (caches / 'builds').mkdir(parents=True, exist_ok=True)
    work_data.mkdir(parents=True, exist_ok=True)
    cfg = repo / 'peerswarm.toml'
    cfg.write_text(
        '[project]\n'
        'coordinator_host = "raptor"\n'
        'state_dir = "peerswarm.state"\n'
        '\n'
        '[[remote_hosts]]\n'
        'host = "maxq"\n'
        'role = "build"\n'
        '\n'
        '[resources.build]\n'
        'hosts = ["raptor"]\n'
        'capacity = 2\n'
        '\n'
        '[resources.maxq-build]\n'
        'hosts = ["maxq"]\n'
        'capacity = 2\n',
        encoding='utf-8',
    )
    db_path = state / 'work' / 'peerswarm.db'
    conn = _create_full_db(db_path)
    docker_bin = _make_fake_docker(tmp_path / 'bin')
    now_dt = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=120)
    return {
        'repo': repo,
        'state': state,
        'caches': caches,
        'work_data': work_data,
        'config': cfg,
        'db': db_path,
        'conn': conn,
        'docker_bin': docker_bin,
        'now_dt': now_dt,
    }


def _cli_env(env: dict) -> dict[str, str]:
    """Hermetic subprocess environment with env['docker_bin'] ahead of conftest's session docker stub."""
    docker_dir = str(Path(env['docker_bin']).parent)
    base_path = os.environ.get('PATH', '')
    return minimal_env(PATH=f'{docker_dir}{os.pathsep}{base_path}' if base_path else docker_dir)


def _fake_lease_mgr(spec, lock_name, *, mode, actor, max_run_secs, exclusive=False):
    from contextlib import nullcontext
    return nullcontext(mh.LeaseGrant(acquired=True, lock=lock_name or 'build', ticket_seq=999, exclusive=exclusive))


def _write_old_file(path: Path, data: bytes = b'LOGITS' * 1024, *, age_hours_before_wall: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if age_hours_before_wall:
        ts = dt.datetime.now(dt.timezone.utc).timestamp() - age_hours_before_wall * 3600.0
        os.utime(path, (ts, ts))
    return path


def _write_rows_json(dir_path: Path, names: list[str]) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    rj = dir_path / 'rows.json'
    rj.write_text(json.dumps({
        'schema': 'cuteafd.fidelity.rows/1',
        'windows': [{'id': f'w{i}', 'path': n} for i, n in enumerate(names)],
    }), encoding='utf-8')
    return rj


def _run_gc(env: dict, **kwargs) -> tuple[int, dict]:
    cls = kwargs.get('cleanup_class', 'logit-dumps')
    defaults = {
        'cache_root': env['caches'],
        'config_path': env['config'],
        'hosts_spec': 'raptor',
        'peerswarm_db': env['db'],
        'now_utc': env['now_dt'],
        'cleanup_class': cls,
        'actor': 'agy',
        'json_output': False,
        'local_runner': agent.run_host_agent,
        'lease_manager': _fake_lease_mgr,
        'driver_refs_loader': lambda: [],
        'systemd_refs_loader': lambda: [],
        'live_pids_loader': lambda: ([], []),
        'docker_bin': env['docker_bin'],
        'pr_commits_loader': lambda: {},
    }
    if cls == 'logit-dumps':
        defaults['approved_by'] = 'agy'
        defaults['approval_item'] = '1777'
    defaults.update(kwargs)
    return mh.run_multihost_gc(**defaults)


def _open_fds_under(root: Path) -> list[str]:
    gc.collect()
    pref = str(root.resolve())
    hits: list[str] = []
    for name in os.listdir('/proc/self/fd'):
        try:
            tgt = os.readlink(f'/proc/self/fd/{name}')
        except OSError:
            continue
        if tgt == pref or tgt.startswith(pref + '/'):
            hits.append(f'{name}->{tgt}')
    return hits


# ------------------------- 1. Opt-in Isolation, CLI, Provenance, TTL Floor & Overlap -------------------------


def test_opt_in_isolation_other_classes_never_touch_logit_dumps(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/ling1391-fp8/scoring-42176'
    logit = _write_old_file(env['work_data'] / run_rel / 'logits.bin', age_hours_before_wall=48.0)
    idle_blob = _write_old_file(env['caches'] / 'builds/idle-check/blob', b'IDLE', age_hours_before_wall=48.0)
    old_ts = idle_blob.stat().st_mtime
    os.utime(idle_blob.parent, (old_ts, old_ts))

    for cls in ('scraps', 'build-caches', 'docker', 'all'):
        ec, rep = _run_gc(env, cleanup_class=cls, approved_runs=None, older_than_hours=24.0)
        assert ec == 0, f'class={cls} failed: {rep}'
        targets = [c.get('target') for h in rep['hosts'] for c in h.get('candidates', ())]
        assert str(logit) not in targets, f'class={cls} unexpectedly touched logit dump'

    proc = subprocess.run(
        [sys.executable, str(_CLI_PATH), '--days', '1', '--dry-run', '--no-docker-prune',
         '--no-placement-prune', '--root', str(env['caches'])],
        capture_output=True, text=True, env=_cli_env(env), timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert 'builds/idle-check' in proc.stdout
    assert str(logit) not in proc.stdout
    assert logit.exists()


def test_approved_runs_validation_provenance_ttl_floor_and_cli_requirements(tmp_path):
    env = _make_env(tmp_path)
    # Missing approved runs or provenance fails closed.
    with pytest.raises(mh.ConfigError, match='--approved-run'):
        _run_gc(env, approved_runs=None)
    with pytest.raises(mh.ConfigError, match='--approved-run'):
        _run_gc(env, approved_runs=[])
    with pytest.raises(mh.ConfigError, match='--approved-by'):
        _run_gc(env, approved_runs=['2026/12/29/run-a'], approved_by=None)
    with pytest.raises(mh.ConfigError, match='--approved-by'):
        _run_gc(env, approved_runs=['2026/12/29/run-a'], approved_by='   ')
    with pytest.raises(mh.ConfigError, match='--approval-item'):
        _run_gc(env, approved_runs=['2026/12/29/run-a'], approval_item=None)
    with pytest.raises(mh.ConfigError, match='--approval-item'):
        _run_gc(env, approved_runs=['2026/12/29/run-a'], approval_item='  ')

    # Approved runs & provenance rejected for non-logit-dumps classes.
    with pytest.raises(mh.ConfigError, match='require --class logit-dumps'):
        _run_gc(env, cleanup_class='scraps', approved_runs=['2026/12/29/run-a'])
    with pytest.raises(mh.ConfigError, match='require --class logit-dumps'):
        _run_gc(env, cleanup_class='scraps', approved_by='agy')

    # Minimum TTL floor (>= 24h) enforced in multihost, CLI, and host agent (Nit #9).
    with pytest.raises(mh.ConfigError, match='>= 24h'):
        _run_gc(env, approved_runs=['2026/12/29/run-a'], older_than_hours=0.001)
    with pytest.raises(mh.ConfigError, match='>= 24h'):
        _run_gc(env, approved_runs=['2026/12/29/run-a'], older_than_hours=23.9)
    cli_ttl = subprocess.run(
        [sys.executable, str(_CLI_PATH), '--hosts', 'raptor', '--plan', '--class', 'logit-dumps',
         '--approved-run', '2026/12/29/run-a', '--approved-by', 'agy', '--approval-item', '1777',
         '--older-than-hours', '0.001',
         '--root', str(env['caches']), '--peerswarm-config', str(env['config']), '--peerswarm-db', str(env['db'])],
        capture_output=True, text=True, env=_cli_env(env), timeout=30,
    )
    assert cli_ttl.returncode != 0
    assert '24h' in cli_ttl.stderr

    # Invalid/traversal/absolute/broad/control-char paths rejected.
    bad_paths = [
        '', '   ', '/abs/path', '../escape', '2026/12/29/../escape',
        '2026', '2026/12', '2026/12/29', '2026-12-21', 'work/data', 'work/data/2026/12/29/a',
        'gc-archive/foo', 'scratch/foo', '.hidden/run', '2026/12/29/.hidden', '~/run',
        '2026/12/29/a\\b', '1234', '2026/12/29/a\n2026/12/29/b', '\ufeff2026/12/29/a',
        '2026/12/29/a\u2028b',
    ]
    for bad in bad_paths:
        with pytest.raises(ValueError, match='approved run|invalid'):
            agent.normalize_approved_logit_runs([bad])

    # Symlink escaping work/data AND symlink pointing to ANOTHER run INSIDE work/data BOTH refused (Fault #11!).
    outside = tmp_path / 'outside'
    _write_old_file(outside / 'logits.bin')
    real_run = _write_old_file(env['work_data'] / '2026/12/29/real-run/logits.bin')
    day_dir = env['work_data'] / '2026/12/29'
    os.symlink(outside, day_dir / 'escaped-link')
    os.symlink(real_run.parent, day_dir / 'in-work-data-link')
    for bad_link in ('2026/12/29/escaped-link', '2026/12/29/in-work-data-link'):
        ec, rep = _run_gc(env, approved_runs=[bad_link])
        assert ec == 2
        assert 'symlink_or_not_dir' in (rep['hosts'][0].get('error') or '')

    # CLI without --approved-run or provenance exits nonzero.
    for extra in (
        [],
        ['--approved-run', '2026/12/29/real-run'],
        ['--approved-run', '2026/12/29/real-run', '--approved-by', 'agy'],
    ):
        cli_err = subprocess.run(
            [sys.executable, str(_CLI_PATH), '--hosts', 'raptor', '--plan', '--class', 'logit-dumps',
             *extra, '--root', str(env['caches']), '--peerswarm-config', str(env['config']), '--peerswarm-db', str(env['db'])],
            capture_output=True, text=True, env=_cli_env(env), timeout=30,
        )
        assert cli_err.returncode != 0

    # --approved-runs-file parses lines, strips UTF-8 BOM, and ignores # comments + blanks.
    runs_file = tmp_path / 'approved.txt'
    runs_file.write_text('\ufeff# comment line\n\n2026/12/29/run-a/\n  # indented\n2026/12/29/run-b\n', encoding='utf-8')
    assert agent.normalize_approved_logit_runs(agent.load_approved_runs_file(runs_file)) == [
        '2026/12/29/run-a', '2026/12/29/run-b',
    ]

    # Only approved run is scanned; unapproved sibling run is completely ignored.
    run_a = _write_old_file(env['work_data'] / '2026/12/29/run-a/logits.bin')
    run_b = _write_old_file(env['work_data'] / '2026/12/29/run-b/logits.bin')
    ec, rep = _run_gc(env, approved_runs=['2026/12/29/run-a'])
    assert ec == 0
    assert [c['target'] for c in rep['hosts'][0]['candidates']] == [str(run_a)]
    assert str(run_b) not in [c['target'] for c in rep['hosts'][0]['candidates']]


def test_approval_provenance_bound_in_plan_sha256_and_audit_log_and_ttl_match(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/prov-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan.json'

    ec_p, rep_p = _run_gc(
        env, approved_runs=[run_rel], approved_by='tj', approval_item='#1777',
        older_than_hours=48.0, plan_out=plan_file,
    )
    assert ec_p == 0
    assert rep_p['approved_by'] == 'tj'
    assert rep_p['approval_item'] == '#1777'

    # Mismatching approved_by, approval_item, or older_than_hours on apply fails closed!
    with pytest.raises(mh.ConfigError, match='approved_by mismatch'):
        _run_gc(env, approved_runs=[run_rel], approved_by='agy', approval_item='#1777', older_than_hours=48.0, apply=True, plan_in=plan_file)
    with pytest.raises(mh.ConfigError, match='approval_item mismatch'):
        _run_gc(env, approved_runs=[run_rel], approved_by='tj', approval_item='#1778', older_than_hours=48.0, apply=True, plan_in=plan_file)
    with pytest.raises(mh.ConfigError, match='older_than_hours mismatch'):
        _run_gc(env, approved_runs=[run_rel], approved_by='tj', approval_item='#1777', older_than_hours=72.0, apply=True, plan_in=plan_file)

    # Tampering approved_by in plan JSON fails plan_sha256 check!
    tampered = tmp_path / 'tampered_prov.json'
    doc = json.loads(plan_file.read_text(encoding='utf-8'))
    doc['approved_by'] = 'evil'
    tampered.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(mh.ConfigError, match='plan_sha256'):
        _run_gc(env, approved_runs=[run_rel], approved_by='evil', approval_item='#1777', older_than_hours=48.0, apply=True, plan_in=tampered)

    # Valid apply persists approved_by + approval_item in EVERY delete_intent & delete_result audit row!
    ec_a, rep_a = _run_gc(
        env, approved_runs=[run_rel], approved_by='tj', approval_item='#1777',
        older_than_hours=48.0, apply=True, plan_in=plan_file,
    )
    assert ec_a == 0 and not f.exists()
    audit_rows = [json.loads(ln) for ln in (env['caches'] / agent.AUDIT_LOG_FILE).read_text(encoding='utf-8').splitlines()]
    intent_rows = [r for r in audit_rows if r.get('event') == 'gc.delete_intent']
    result_rows = [r for r in audit_rows if r.get('event') == 'gc.delete_result']
    assert len(intent_rows) == 1 and len(result_rows) == 1
    for row in (*intent_rows, *result_rows):
        assert row['approved_by'] == 'tj'
        assert row['approval_item'] == '#1777'
        assert row['plan_sha256'] == rep_p['plan_sha256']


# ------------------------- 2. Protected Names & Allowed Subdir Under publish -------------------------


@pytest.mark.parametrize('subpath', [
    'f32/logits.bin', 'fp32/logits.bin', 'gold/logits.bin', 'n-gold/logits.bin',
    'goldens/logits.bin', 'goldenwindows/logits.bin', 'references/logits.bin',
    'groundtruths/logits.bin', 'official/logits.bin', 'upstream/logits.bin',
    'teacher/logits.bin', 'expected/logits.bin', 'original/logits.bin',
    'keep/logits.bin', 'sealed/logits.bin', 'baseline/logits.bin',
    'canonical/logits.bin', 'ref/logits.bin', 'hy41f-ref-2/logits.bin',
    'f32_logits.bin', 'gold_logits.bin',
])
def test_protected_names_blocked_inside_approved_run(tmp_path, subpath):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/candidate-run'
    f = _write_old_file(env['work_data'] / run_rel / subpath)
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0
    h = rep['hosts'][0]
    assert h['candidates'] == []
    kept = [k for k in h['kept'] if k['target'] == str(f)]
    assert kept and any(r.startswith('protected:') for r in kept[0]['reasons'])


def test_ancestor_publish_allowed_when_explicitly_approved_while_f32_and_golden_blocked(tmp_path):
    env = _make_env(tmp_path)
    pub_full = '2026/12/24/glm54-1211/publish/v2/full'
    _write_rows_json(env['work_data'] / pub_full, ['legacy.bin', 'a00.bin'])
    f_leg = _write_old_file(env['work_data'] / pub_full / 'legacy.bin')
    f_a00 = _write_old_file(env['work_data'] / pub_full / 'a00.bin')
    f_prefill = _write_old_file(env['work_data'] / '2026/12/29/my-run/rows-prefill/logits.bin')
    f32_sub = '2026/12/20/hy41f-f32-2026-12-20/full'
    f_f32 = _write_old_file(env['work_data'] / f32_sub / 'logits.bin')
    gold_sub = '2026/12/24/glm54-1211/publish/v2/golden/windows'
    f_gold = _write_old_file(env['work_data'] / gold_sub / 'logits.bin')

    ec, rep = _run_gc(env, approved_runs=[pub_full, '2026/12/29/my-run', f32_sub, gold_sub])
    assert ec == 0
    h = rep['hosts'][0]
    assert {c['target'] for c in h['candidates']} == {str(f_leg), str(f_a00), str(f_prefill)}
    kept_map = {k['target']: k['reasons'] for k in h['kept']}
    assert any('f32' in r for r in kept_map[str(f_f32)])
    assert any('gold' in r for r in kept_map[str(f_gold)])


# ------------------------- 3. Strict Raw Logit Allow-List -------------------------


def test_non_logit_files_tokens_hessian_receipts_unlisted_rows_never_matched(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/scoring-run'
    run_dir = env['work_data'] / run_rel
    _write_rows_json(run_dir / 'rows', ['a00.bin', 'tokens.bin'])
    ok_row = _write_old_file(run_dir / 'rows/a00.bin')
    ok_npy = _write_old_file(run_dir / 'eval_logits.npy')
    ok_pt = _write_old_file(run_dir / 'step-logits.pt')
    ok_dump = _write_old_file(run_dir / 'dump/layer00.bin')
    never_files = [
        _write_old_file(run_dir / 'rows/tokens.bin'),
        _write_old_file(run_dir / 'rows/unlisted.bin'),
        _write_old_file(run_dir / 'hessian.bin'),
        _write_old_file(run_dir / 'tokens.bin'),
        _write_old_file(run_dir / 'weights.bin'),
        _write_old_file(run_dir / 'arbitrary.npy'),
        _write_old_file(run_dir / 'ties_h0.pt'),
        _write_old_file(run_dir / 'meta.json', b'{}'),
        _write_old_file(run_dir / 'run.log', b'ok'),
        _write_old_file(run_dir / 'README.md', b'notes'),
        _write_old_file(run_dir / 'notes.txt', b'notes'),
        _write_old_file(run_dir / 'plot.png', b'png'),
        _write_old_file(run_dir / 'scores.csv', b'a,b'),
        _write_old_file(run_dir / 'run.sh', b'#!/bin/sh\n'),
        _write_old_file(run_dir / 'run.py', b'print(1)\n'),
    ]

    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0
    h = rep['hosts'][0]
    cands = {c['target'] for c in h['candidates']}
    assert cands == {str(ok_row), str(ok_npy), str(ok_pt), str(ok_dump)}
    for nf in never_files:
        assert str(nf) not in cands
    assert h['non_dump_file_counts'][run_rel] >= len(never_files)


# ------------------------- 4. Hard Guards vs Plan Hints & Self-Lock Elimination (#1 & #4) -------------------------


def test_text_mentions_notes_and_notable_folders_are_plan_hints_never_self_locks(tmp_path, monkeypatch, capsys):
    env = _make_env(tmp_path)
    conn = env['conn']
    run_rel = '2026/12/24/glm54-1211/publish/v2/full'
    run_dir = env['work_data'] / run_rel
    _write_rows_json(run_dir, ['a00.bin'])
    f_ok = _write_old_file(run_dir / 'a00.bin')
    f_hf = _write_old_file(run_dir / 'hf/logits.bin')
    f_pt = _write_old_file(run_dir / 'pytorch/logits.bin')
    f_tf = _write_old_file(run_dir / 'transformers/logits.bin')
    f_bf16 = _write_old_file(run_dir / 'bf16/logits.bin')
    f_gt = _write_old_file(run_dir / 'gt/logits.bin')

    # Run notes WITHOUT magic words AND WITH "KEEP" must appear in plan_hints without locking the run!
    _write_old_file(env['work_data'] / '2026/12/24/glm54-1211/comment-published.txt', b'KEEP on cassowary\n')
    _write_old_file(run_dir / 'README.md', b'Only copy of the HF reference, please keep.\n')

    # Approval item #1777: ordinary mentions stay suppressed, while warning mentions (KEEP/only copy/...)
    # MUST be surfaced FIRST in full so approval-item warnings are never hidden!
    conn.execute("INSERT OR REPLACE INTO items (id, title, body, status) VALUES (1777, 'GC', 'Approve delete glm54-1211/publish/v2/full (live DB/KEEP/job)', 'open')")
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1777, 'TJ approved glm54-1211/publish/v2/full')")
    conn.execute("INSERT INTO reviews (status, item_id, summary) VALUES ('pending', 1777, 'Reviewing glm54-1211/publish/v2/full')")
    conn.execute("INSERT INTO messages (subject, body, item_id, acked_at) VALUES ('Review #6305', 'glm54-1211/publish/v2/full KEEP', 1777, NULL)")

    # Other DB records (comment, mail, ask) WITHOUT magic words appear cleanly in plan_hints and do NOT lock!
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1211, 'glm', 'done', 'done')")
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1211, 'Please keep 2026/12/24/glm54-1211/publish/v2/full, it is the only copy')")
    conn.execute("INSERT INTO messages (subject, body, acked_at) VALUES ('k', 'TJ: Keep 2026/12/24/glm54-1211 forever', '2026-12-26T00:00:00Z')")
    conn.execute("INSERT INTO operator_asks (status, subject, body, answer) VALUES ('answered', 'Keep glm54-1211?', 'check', 'yes, keep')")
    # Starting the cleanup as a PeerSwarm job (own PEERSWARM_JOB_ID) must NEVER self-block!
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (77, 'own-gc', 'unit-77', 'local', ?, ?, 'running')",
        (str(env['repo']), f'scripts/dev/cache-gc --class logit-dumps --approved-run {run_rel}'),
    )
    conn.commit()
    monkeypatch.setenv('PEERSWARM_JOB_ID', '77')

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel], approved_by='agy', approval_item='1777')
    out = capsys.readouterr().out
    assert ec == 0
    h = rep['hosts'][0]
    assert {c['target'] for c in h['candidates']} == {str(f_ok), str(f_hf), str(f_pt), str(f_tf), str(f_bf16), str(f_gt)}
    assert h['kept'] == []

    hints = '\n'.join(h['plan_hints'][run_rel])
    assert 'Only copy of the HF reference, please keep' in hints
    assert 'comment-published.txt' in hints
    assert 'Please keep 2026/12/24/glm54-1211/publish/v2/full, it is the only copy' in hints
    assert 'Keep 2026/12/24/glm54-1211 forever' in hints
    assert 'yes, keep' in hints
    for tok in ('bf16', 'gt', 'hf', 'pytorch', 'transformers'):
        assert tok in hints
    # Ordinary non-warning comments/reviews on approval item #1777 stay suppressed,
    # while KEEP warnings on #1777 ARE surfaced FIRST as WARNING: hints!
    assert 'comment on #1777' not in hints and 'review #1' not in hints
    assert any(h.startswith('WARNING:') and '#1777' in h and '[approval_item]' in h for h in h['plan_hints'][run_rel])
    # Human output includes approval header, per-folder summary, untouched-files note, and hints (Nit #10).
    assert 'Approval: approved_by=agy | approval_item=1777' in out
    assert 'other files in approved runs' in out
    assert 'per-folder summary:' in out
    assert 'plan hints for approver' in out


def test_hard_guards_keep_marker_pin_deep_symlink_active_lease_container_and_driver_block(tmp_path):
    env = _make_env(tmp_path)
    conn = env['conn']
    runs = {
        'marker_root': '2026/12/29/k-marker-root/sub',
        'marker_desc': '2026/12/29/k-marker-desc',
        'symlink_deep': '2026/12/24/glm54-1231/full',
        'evidence_pin': '2026/12/29/k-pinned-run',
        'active_lease': '2026/12/29/k-lease-run',
        'driver_ref': '2026/12/29/k-driver-run',
        'container_mnt': '2026/12/29/k-container-run',
        'clean_ok': '2026/12/29/k-clean-ok',
    }
    files = {k: _write_old_file(env['work_data'] / rel / 'logits.bin') for k, rel in runs.items()}

    # 1. Hard KEEP marker in run-root ancestor and .keep in descendant.
    _write_old_file(env['work_data'] / '2026/12/29/k-marker-root/KEEP', b'keep')
    _write_old_file(env['work_data'] / '2026/12/29/k-marker-desc/nested/.keep', b'')
    # 2. Symlink deeper than 7 levels (depth 8! Nit #8).
    deep = env['work_data'] / '2027/01/01/a/b/c/d/e'
    deep.mkdir(parents=True, exist_ok=True)
    os.symlink(env['work_data'] / runs['symlink_deep'], deep / 'golden')
    # 3. Evidence pin.
    (env['caches'] / 'builds' / 'dummy-slot').mkdir(parents=True, exist_ok=True)
    exp = (env['now_dt'].date() + dt.timedelta(days=10)).isoformat()
    (env['caches'] / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [{'path': 'builds/dummy-slot', 'owner': 'claude', 'expires': exp, 'reason': 'Protects k-pinned-run'}],
    }), encoding='utf-8')
    # 4. Active resource lease.
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, state, task, command) "
        "VALUES ('[\"build\"]', 'held', 'scoring k-lease-run', 'echo k-lease-run')"
    )
    conn.commit()
    # 5. Live Docker container specifically mounting k-container-run (Fault #32) PLUS a live broad mount of work/
    #    (which must NOT falsely block k-clean-ok!).
    c_inspect = json.dumps([
        {
            'Id': '111111111111', 'Name': '/live-targeted',
            'State': {'Status': 'running', 'Running': True},
            'Config': {'Cmd': ['sleep', '60'], 'WorkingDir': '/mnt'},
            'Mounts': [{'Source': str(env['work_data'] / runs['container_mnt']), 'Destination': '/mnt'}],
        },
        {
            'Id': '222222222222', 'Name': '/live-broad-dev',
            'State': {'Status': 'running', 'Running': True},
            'Config': {'Cmd': ['sleep', '60'], 'WorkingDir': '/workspace'},
            'Mounts': [{'Source': str(env['state'] / 'work'), 'Destination': str(env['state'] / 'work')}],
        },
    ])
    docker_bin = _make_fake_docker(tmp_path / 'bin_mnt', inspect_json=c_inspect, ps_lines='111111111111\n222222222222')
    # 6. Live driver ref (Fault #33).
    driver_refs = [{'label': 'live_driver:pid=4321', 'paths': [str(files['driver_ref'])], 'tokens': [], 'text': ''}]

    ec, rep = _run_gc(
        env, approved_runs=list(runs.values()), docker_bin=docker_bin,
        driver_refs_loader=lambda: driver_refs,
    )
    assert ec == 0
    h = rep['hosts'][0]
    assert [c['meta']['approved_run'] for c in h['candidates']] == [runs['clean_ok']]
    kept_by_run = {k['meta']['approved_run']: k['reasons'] for k in h['kept']}
    assert any(r.startswith('keep_marker_file:') for r in kept_by_run[runs['marker_root']])
    assert any(r.startswith('keep_marker_file:') for r in kept_by_run[runs['marker_desc']])
    assert any(r.startswith('symlink_reference_in_work_data:2027/01/01/a/b/c/d/e/golden') for r in kept_by_run[runs['symlink_deep']])
    assert any(r.startswith('evidence_pin:claude') for r in kept_by_run[runs['evidence_pin']])
    assert any(r.startswith('active_job_script_ref:active_resource_lease:') for r in kept_by_run[runs['active_lease']])
    assert any(r.startswith('live_driver:pid=4321') or 'live_driver' in r for r in kept_by_run[runs['driver_ref']])
    assert any(r == 'mounted_by_container:live-targeted' for r in kept_by_run[runs['container_mnt']])


# ------------------------- 5. Wrapped & Unread Running-Job Scripts (#3) -------------------------


@pytest.mark.parametrize('case,setup_kind', [
    ('exact_path', 'sh'),
    ('loop_var', 'sh'),
    ('brace_expansion', 'sh'),
    ('glob_bracket', 'sh'),
    ('python_fstring', 'py'),
    ('find_day', 'sh'),
    ('data_list_json', 'sh'),
    ('symlink_path', 'sh'),
    ('bash_c_wrapper', 'wrapped'),
    ('bash_lc_cd_wrapper', 'wrapped'),
    ('taskset_wrapper', 'wrapped'),
    ('docker_v_wrapper', 'wrapped'),
    ('source_dirname_var', 'wrapped'),
    ('python_local_import', 'wrapped'),
    ('four_hop_chain', 'wrapped'),
])
def test_running_job_scripts_protect_dynamic_wrapped_and_imported_forms(tmp_path, case, setup_kind):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/run-1225'
    f_target = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    other_day_run = '2026/12/28/other-day-run'
    _write_old_file(env['work_data'] / other_day_run / 'logits.bin')

    jd = env['repo'] / 'scripts'
    jd.mkdir(parents=True, exist_ok=True)
    wd = env['work_data']
    list_file = jd / 'targets.json'
    list_file.write_text(json.dumps({'paths': [f'{wd}/{run_rel}/logits.bin']}), encoding='utf-8')
    link_path = jd / 'alias_link'
    os.symlink(wd / run_rel, link_path)

    in_sh = jd / 'in.sh'
    in_sh.write_text(f'cat {wd}/{run_rel}/logits.bin\n', encoding='utf-8')

    if case == 'exact_path':
        cmd = f'bash {in_sh}'
    elif case == 'loop_var':
        s = jd / 'loop.sh'; s.write_text(f'for n in 1225 1226; do cat {wd}/2026/12/29/run-$n/logits.bin; done\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'brace_expansion':
        s = jd / 'brace.sh'; s.write_text(f'cat {wd}/2026/12/29/run-{{1225,1226}}/logits.bin\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'glob_bracket':
        s = jd / 'glob.sh'; s.write_text(f'cat {wd}/2026/12/29/run-12[2]5/logits.bin\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'python_fstring':
        s = jd / 'fstr.py'; s.write_text(f'idx = 1225\np = f"{wd}/2026/12/29/run-{{idx}}/logits.bin"\n', encoding='utf-8'); cmd = f'python3 {s}'
    elif case == 'find_day':
        s = jd / 'fday.sh'; s.write_text(f'find {wd}/2026/12/29 -name "*.bin"\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'data_list_json':
        s = jd / 'dlist.sh'; s.write_text(f'python3 -c "import json; json.load(open(\'{list_file}\'))"\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'symlink_path':
        s = jd / 'slink.sh'; s.write_text(f'cat {link_path}/logits.bin\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'bash_c_wrapper':
        cmd = f'bash -c "bash {in_sh}"'
    elif case == 'bash_lc_cd_wrapper':
        cmd = f'bash -lc "cd {jd} && ./in.sh"'
    elif case == 'taskset_wrapper':
        cmd = f'taskset -c 0-7 bash {in_sh}'
    elif case == 'docker_v_wrapper':
        cmd = f'docker run -v {jd}:/s img bash /s/in.sh'
    elif case == 'source_dirname_var':
        s = jd / 'src_var.sh'; s.write_text('H=$(dirname $0)\nsource $H/in.sh\n', encoding='utf-8'); cmd = f'bash {s}'
    elif case == 'python_local_import':
        (jd / 'helper.py').write_text(f'P = "{wd}/{run_rel}/logits.bin"\n', encoding='utf-8')
        s = jd / 'pi.py'; s.write_text('import helper\nprint(helper.P)\n', encoding='utf-8')
        cmd = f'python3 {s}'
    elif case == 'four_hop_chain':
        (jd / 'h1.sh').write_text(f'bash {jd}/h2.sh\n', encoding='utf-8')
        (jd / 'h2.sh').write_text(f'bash {jd}/h3.sh\n', encoding='utf-8')
        (jd / 'h3.sh').write_text(f'bash {jd}/h4.sh\n', encoding='utf-8')
        (jd / 'h4.sh').write_text(f'cat {wd}/{run_rel}/logits.bin\n', encoding='utf-8')
        cmd = f'bash {jd}/h1.sh'
    else:
        raise AssertionError(case)

    env['conn'].execute(
        "INSERT INTO jobs (name, unit_name, host, workdir, command, status) VALUES (?, ?, 'local', ?, ?, 'running')",
        (f'job-{case}', f'unit-{case}', str(jd), cmd),
    )
    env['conn'].commit()

    ec, rep = _run_gc(env, approved_runs=[run_rel, other_day_run])
    assert ec == 0
    h = rep['hosts'][0]
    cands = [c['meta']['approved_run'] for c in h['candidates']]
    assert run_rel not in cands, f'case={case} failed to protect {run_rel}'
    assert other_day_run in cands, f'case={case} over-blocked unrelated day run'

    # Also verify bash -c wrapped running job blocks real --apply end-to-end!
    if case == 'bash_c_wrapper':
        env['conn'].execute('DELETE FROM jobs')
        env['conn'].commit()
        plan_file = tmp_path / 'bashc_plan.json'
        assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0
        env['conn'].execute(
            "INSERT INTO jobs (name, unit_name, host, workdir, command, status) VALUES ('late-c', 'u-late-c', 'local', ?, ?, 'running')",
            (str(jd), cmd),
        )
        env['conn'].commit()
        ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
        assert ec_a == 0 and f_target.exists() and rep_a['hosts'][0]['removed'] == []


def test_unread_running_job_scripts_warn_and_hard_block_when_unreadable_or_in_run(tmp_path):
    env = _make_env(tmp_path)
    run_a = '2026/12/29/run-a'
    run_b = '2026/12/29/run-b'
    _write_old_file(env['work_data'] / run_a / 'logits.bin')
    _write_old_file(env['work_data'] / run_b / 'logits.bin')

    # 1. Unrelated missing script & remote host script emit clear plan warnings naming the job WITHOUT locking runs.
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (501, 'missing-unrelated', 'u501', 'local', ?, ?, 'running')",
        (str(tmp_path), f'bash {tmp_path}/does_not_exist.sh'),
    )
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (502, 'remote-job', 'u502', 'maxq', '.', 'bash /remote/eval.sh', 'running')",
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_a, run_b])
    assert ec == 0
    h = rep['hosts'][0]
    assert {c['meta']['approved_run'] for c in h['candidates']} == {run_a, run_b}
    wtext = '\n'.join(h['warnings'])
    assert 'unread_running_job_script:active_job:#501(missing-unrelated)' in wtext
    assert 'unread_running_job_script:active_job:#502(remote-job)' in wtext

    # 2. Missing/unread script lying INSIDE run_a hard-blocks run_a (while run_b stays eligible)!
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (503, 'inside-missing', 'u503', 'local', ?, ?, 'running')",
        (str(env['work_data'] / run_a), f'bash {env["work_data"] / run_a / "missing.sh"}'),
    )
    env['conn'].commit()
    ec2, rep2 = _run_gc(env, approved_runs=[run_a, run_b])
    assert ec2 == 0
    h2 = rep2['hosts'][0]
    assert [c['meta']['approved_run'] for c in h2['candidates']] == [run_b]
    assert any('active_job_script_unreadable' in r for r in h2['kept'][0]['reasons'])

    # 3. Unreadable (chmod 000) local script AND >1 MiB truncated local script hard-block fail-closed!
    secret = tmp_path / 'secret.sh'
    secret.write_text('#!/bin/sh\necho hi\n', encoding='utf-8')
    secret.chmod(0o000)
    try:
        env['conn'].execute('DELETE FROM jobs')
        env['conn'].execute(
            "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
            "VALUES (504, 'secret', 'u504', 'local', ?, ?, 'running')",
            (str(tmp_path), f'bash {secret}'),
        )
        env['conn'].commit()
        ec3, rep3 = _run_gc(env, approved_runs=[run_a])
        assert ec3 == 0 and rep3['hosts'][0]['candidates'] == []
        assert any('active_job_script_unreadable' in r for r in rep3['hosts'][0]['kept'][0]['reasons'])
    finally:
        secret.chmod(0o644)

    big = tmp_path / 'big.sh'
    big.write_text('#' * (1 << 20) + '\necho end\n', encoding='utf-8')
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (505, 'big', 'u505', 'local', ?, ?, 'running')",
        (str(tmp_path), f'bash {big}'),
    )
    env['conn'].commit()
    ec4, rep4 = _run_gc(env, approved_runs=[run_a])
    assert ec4 == 0 and rep4['hosts'][0]['candidates'] == []
    assert any('truncated' in r for r in rep4['hosts'][0]['kept'][0]['reasons'])


# ------------------------- 6. Age Guards (mtime, ctime, run_dir_age) -------------------------


def test_age_guards_enforce_mtime_ctime_and_run_dir_age_independently(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/rsync-copy-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin', age_hours_before_wall=200.0)
    now_10h = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=10)
    ec, rep = _run_gc(env, approved_runs=[run_rel], now_utc=now_10h)
    assert ec == 0 and rep['hosts'][0]['candidates'] == []
    assert 'within_logit_dump_ttl_ctime' in rep['hosts'][0]['kept'][0]['reasons']
    assert 'within_logit_dump_ttl_mtime' not in rep['hosts'][0]['kept'][0]['reasons']

    # Direct unit test isolating file ctime, file mtime (Fault #15), and run_dir newest_ts (Fault #17)!
    st_real = os.lstat(f)
    old_ts = now_10h.timestamp() - 200.0 * 3600.0
    cutoff_72h = now_10h.timestamp() - 72.0 * 3600.0
    ctx = agent._build_logit_dump_context(
        work_data_dir=env['work_data'], root_dev=os.stat(env['work_data']).st_dev,
        db_path=env['db'], approved_runs=[run_rel], repo_root=env['repo'],
        coordinator_host='raptor', cache_root=env['caches'], now_dt=now_10h,
        coordinator_pins=[], docker_bin=env['docker_bin'], require_docker=True, extra_active_refs=[],
    )
    ctx.run_local[run_rel]['newest_ts'] = old_ts
    assert agent.logit_dump_reasons_to_keep(f, st_real, approved_rel=run_rel, ctx=ctx, cutoff=cutoff_72h, me_uid=os.getuid()) == ['within_logit_dump_ttl_ctime']

    # Isolated file mtime > cutoff with old ctime and old run_dir newest_ts (kills Fault #15!).
    fake_st_mtime = types.SimpleNamespace(
        st_mode=st_real.st_mode, st_dev=st_real.st_dev, st_ino=st_real.st_ino, st_uid=st_real.st_uid,
        st_size=st_real.st_size, st_blocks=st_real.st_blocks, st_nlink=st_real.st_nlink,
        st_mtime=now_10h.timestamp() - 10.0, st_ctime=old_ts,
        st_mtime_ns=int((now_10h.timestamp() - 10.0) * 1e9), st_ctime_ns=int(old_ts * 1e9),
    )
    assert agent.logit_dump_reasons_to_keep(f, fake_st_mtime, approved_rel=run_rel, ctx=ctx, cutoff=cutoff_72h, me_uid=os.getuid()) == ['within_logit_dump_ttl_mtime']

    # Isolated run_dir newest_ts > cutoff with old file mtime and old file ctime (kills Fault #17!).
    fake_st_old = types.SimpleNamespace(
        st_mode=st_real.st_mode, st_dev=st_real.st_dev, st_ino=st_real.st_ino, st_uid=st_real.st_uid,
        st_size=st_real.st_size, st_blocks=st_real.st_blocks, st_nlink=st_real.st_nlink,
        st_mtime=old_ts, st_ctime=old_ts, st_mtime_ns=int(old_ts * 1e9), st_ctime_ns=int(old_ts * 1e9),
    )
    ctx.run_local[run_rel]['newest_ts'] = now_10h.timestamp() - 10.0
    assert agent.logit_dump_reasons_to_keep(f, fake_st_old, approved_rel=run_rel, ctx=ctx, cutoff=cutoff_72h, me_uid=os.getuid()) == ['run_dir_within_logit_dump_ttl']

    # Isolated cross-filesystem st_dev != root_dev (kills Fault #35!) and outside_approved_run (kills Fault #10!).
    ctx.run_local[run_rel]['newest_ts'] = old_ts
    fake_st_xdev = types.SimpleNamespace(**{**fake_st_old.__dict__, 'st_dev': st_real.st_dev + 1})
    assert 'crosses_filesystem_mount' in agent.logit_dump_reasons_to_keep(f, fake_st_xdev, approved_rel=run_rel, ctx=ctx, cutoff=cutoff_72h, me_uid=os.getuid())
    other_file = _write_old_file(env['work_data'] / '2026/12/29/other-run/logits.bin')
    assert 'outside_approved_run' in agent.logit_dump_reasons_to_keep(other_file, fake_st_old, approved_rel=run_rel, ctx=ctx, cutoff=cutoff_72h, me_uid=os.getuid())
    tok_file = _write_old_file(env['work_data'] / run_rel / 'tokens.bin')
    assert 'not_raw_logit_dump_file' in agent.logit_dump_reasons_to_keep(tok_file, fake_st_old, approved_rel=run_rel, ctx=ctx, cutoff=cutoff_72h, me_uid=os.getuid())


# ------------------------- 7. Forged-Plan Containment & Planted-Fault Guards (#5) -------------------------


def test_apply_rejects_forged_plan_outside_approved_runs_siblings_nondump_and_missing_fp(tmp_path):
    """Explicitly fails if apply's containment, dump-type, or fingerprint checks are removed (Faults #8, #9, #10, #12, #42)."""
    env = _make_env(tmp_path)
    run_a = '2026/12/29/run-a'
    ok_file = _write_old_file(env['work_data'] / run_a / 'logits.bin')
    sibling_prefix = _write_old_file(env['work_data'] / '2026/12/29/run-a-sibling/logits.bin')
    other_run = _write_old_file(env['work_data'] / '2026/12/29/run-b/logits.bin')
    tok_file = _write_old_file(env['work_data'] / run_a / 'tokens.bin')
    no_fp_file = _write_old_file(env['work_data'] / run_a / 'second_logits.bin')

    plan_file = tmp_path / 'forged_plan.json'
    assert _run_gc(env, approved_runs=[run_a], plan_out=plan_file)[0] == 0

    doc = json.loads(plan_file.read_text(encoding='utf-8'))
    cands = doc['hosts'][0]['candidates']
    base = next(c for c in cands if c['target'] == str(ok_file))
    # Strip size/mtime_ns fingerprint on second_logits.bin (tests Fault #42!).
    for c in cands:
        if c['target'] == str(no_fp_file):
            c['meta'].pop('size', None)
            c['meta'].pop('mtime_ns', None)
    # Forge valid-hash entries for sibling-prefix run (Fault #8), unrelated run (Fault #9), and tokens.bin (Fault #12).
    for extra in (sibling_prefix, other_run, tok_file):
        st = os.lstat(extra)
        forged = json.loads(json.dumps(base))
        forged.update(target=str(extra), rel=f'work/data/{extra.relative_to(env["work_data"]).as_posix()}', inode={'dev': st.st_dev, 'ino': st.st_ino})
        forged['meta'].update(size=st.st_size, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns, alloc_bytes=st.st_blocks * 512, nlink=st.st_nlink)
        cands.append(forged)
    doc['plan_sha256'] = mh._plan_content_sha256(doc)
    plan_file.write_text(json.dumps(doc), encoding='utf-8')

    ec_a, rep_a = _run_gc(env, approved_runs=[run_a], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert not ok_file.exists()
    assert sibling_prefix.exists(), 'prefix-sibling run file MUST NEVER be deleted!'
    assert other_run.exists(), 'unrelated run file MUST NEVER be deleted!'
    assert tok_file.exists(), 'non-logit tokens.bin MUST NEVER be deleted!'
    assert no_fp_file.exists(), 'candidate missing plan fingerprint MUST NEVER be deleted!'
    kept_map = {k['target']: k['reasons'] for k in rep_a['hosts'][0]['kept']}
    assert 'rechecked:outside_approved_runs' in kept_map[str(sibling_prefix)]
    assert 'rechecked:outside_approved_runs' in kept_map[str(other_run)]
    assert 'rechecked:not_raw_logit_dump_file' in kept_map[str(tok_file)]
    assert 'rechecked:missing_plan_fingerprint' in kept_map[str(no_fp_file)]


# ------------------------- 8. Mid-Apply Refresh, Post-Audit Races & Error Aborts (#5 & Nit #6) -------------------------


@pytest.mark.parametrize('race', ['write_keep', 'start_job', 'rewrite_file'])
def test_mid_apply_race_recheck_skips_deletion(tmp_path, race):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/glm54-1701'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    if race == 'write_keep':
        (env['work_data'] / run_rel / 'KEEP').write_text('hold\n', encoding='utf-8')
    elif race == 'start_job':
        env['conn'].execute(
            "INSERT INTO jobs (name, unit_name, host, workdir, command, status) "
            "VALUES ('late', 'unit-late', 'local', ?, 'echo glm54-1701', 'running')", (str(tmp_path),),
        )
        env['conn'].commit()
    elif race == 'rewrite_file':
        f.write_bytes(b'NEWDATA' * 2048)

    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0 and f.exists() and rep_a['hosts'][0]['removed'] == [] and rep_a['hosts'][0]['kept']


def test_mid_apply_periodic_refresh_and_failed_refresh_abort(tmp_path, monkeypatch):
    # 1. Periodic refresh catches KEEP between files.
    env = _make_env(tmp_path / 'keep_between')
    run_rel = '2026/12/29/multi-file-run'
    _write_rows_json(env['work_data'] / run_rel / 'rows', ['a00.bin', 'a01.bin'])
    f0 = _write_old_file(env['work_data'] / run_rel / 'rows/a00.bin')
    f1 = _write_old_file(env['work_data'] / run_rel / 'rows/a01.bin')
    plan_file = tmp_path / 'plan1.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    monkeypatch.setattr(agent, 'LOGIT_DUMP_APPLY_REFRESH_SECS', 0.0)
    real_unlink = os.unlink

    def _drop_keep(path, *, dir_fd=None):
        real_unlink(path, dir_fd=dir_fd)
        if str(path) == 'a00.bin':
            (env['work_data'] / run_rel / 'KEEP').write_text('stop!\n', encoding='utf-8')

    monkeypatch.setattr(os, 'unlink', _drop_keep)
    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0 and not f0.exists() and f1.exists()
    assert any('keep_marker_file' in r for k in rep_a['hosts'][0]['kept'] for r in k['reasons'])

    # 2. Failed periodic refresh (table vanished after 1st file) aborts fail-closed (kills Fault #38!).
    monkeypatch.undo()
    env2 = _make_env(tmp_path / 'db_vanish')
    _write_rows_json(env2['work_data'] / run_rel / 'rows', ['a00.bin', 'a01.bin'])
    g0 = _write_old_file(env2['work_data'] / run_rel / 'rows/a00.bin')
    g1 = _write_old_file(env2['work_data'] / run_rel / 'rows/a01.bin')
    plan2 = tmp_path / 'plan2.json'
    assert _run_gc(env2, approved_runs=[run_rel], plan_out=plan2)[0] == 0

    monkeypatch.setattr(agent, 'LOGIT_DUMP_APPLY_REFRESH_SECS', 0.0)

    def _drop_table(path, *, dir_fd=None):
        real_unlink(path, dir_fd=dir_fd)
        if str(path) == 'a00.bin':
            env2['conn'].execute('DROP TABLE reviews')
            env2['conn'].commit()

    monkeypatch.setattr(os, 'unlink', _drop_table)
    ec_b, rep_b = _run_gc(env2, approved_runs=[run_rel], apply=True, plan_in=plan2)
    assert ec_b == 2 and not g0.exists() and g1.exists()
    assert 'mid_apply_refresh_failed' in (rep_b['hosts'][0].get('error') or '')


@pytest.mark.parametrize('post_race', ['inode_swap', 'post_flock', 'post_keep', 'post_proc_open'])
def test_post_audit_pre_unlink_reverify_catches_last_millisecond_races(tmp_path, monkeypatch, post_race):
    """Kills Faults #43 (last inode check), #45 (flock result), and Nit #6 (pre-unlink KEEP & open FD)."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/post-race-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin', b'A' * 8192)
    plan_file = tmp_path / 'plan.json'
    ec_p, rep_p = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0 and len(rep_p['hosts'][0]['candidates']) == 1

    real_audit = agent.append_jsonl_fsync
    held_fh = None
    holder_proc = None

    def _inject_after_intent(audit_path, rows, **kw):
        nonlocal held_fh, holder_proc
        real_audit(audit_path, rows, **kw)
        if not any(r.get('event') == 'gc.delete_intent' for r in rows):
            return
        if post_race == 'inode_swap':
            orig_st = os.lstat(f)
            repl = f.parent / 'replacement.tmp'
            repl.write_bytes(b'B' * 8192)
            os.utime(repl, ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            os.replace(repl, f)
        elif post_race == 'post_flock':
            held_fh = open(f, 'rb')
            fcntl.flock(held_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        elif post_race == 'post_keep':
            (env['work_data'] / run_rel / 'KEEP').write_text('hold!\n', encoding='utf-8')
        elif post_race == 'post_proc_open':
            holder_proc = subprocess.Popen(
                [sys.executable, '-c', 'import sys, time; fh = open(sys.argv[1], "rb"); print("ready", flush=True); time.sleep(30)', str(f)],
                stdout=subprocess.PIPE, text=True,
            )
            assert holder_proc.stdout is not None and holder_proc.stdout.readline().strip() == 'ready'
            _expose_proc_pid(holder_proc.pid)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', _inject_after_intent)
    try:
        ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    finally:
        if held_fh is not None:
            fcntl.flock(held_fh.fileno(), fcntl.LOCK_UN)
            held_fh.close()
        if holder_proc is not None:
            holder_proc.terminate()
            holder_proc.wait(timeout=5)

    assert ec_a == 0 and f.exists() and rep_a['hosts'][0]['removed'] == []
    reasons = [r for k in rep_a['hosts'][0]['kept'] for r in k['reasons']]
    expected_prefix = {
        'inode_swap': 'rechecked:post_audit_inode_changed',
        'post_flock': 'rechecked:post_audit_holds_locked_file',
        'post_keep': 'rechecked:post_audit_keep_marker_file:',
        'post_proc_open': 'rechecked:post_audit_in_use_by_process:',
    }[post_race]
    assert any(r.startswith(expected_prefix) for r in reasons), f'got reasons={reasons}'


def test_flock_held_in_plan_and_non_contention_flock_errors_fail_closed_with_zero_fd_leak(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/flock-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    # 1. Held flock during PLAN is detected via /proc/locks (kills Fault #31!).
    with open(f, 'rb') as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            ec_p, rep_p = _run_gc(env, approved_runs=[run_rel])
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)
    assert ec_p == 0 and rep_p['hosts'][0]['candidates'] == []
    assert 'holds_locked_file' in rep_p['hosts'][0]['kept'][0]['reasons']

    # 2. Direct _reverify_logit_dump_before_unlink: ENOLCK, ENOSYS, EOPNOTSUPP, errno-less OSError all fail closed + 0 FD leak.
    pfd = os.open(f.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        st = os.lstat(f.name, dir_fd=pfd)
        alloc_b = st.st_blocks * 512 if st.st_blocks > 0 else st.st_size
        for err_obj in (
            OSError(errno.ENOLCK, 'no locks'),
            OSError(errno.ENOSYS, 'not implemented'),
            OSError(errno.EOPNOTSUPP, 'unsupported'),
            OSError('no errno'),
        ):
            def _boom(_fd, _op, _err=err_obj):
                raise _err

            monkeypatch.setattr(fcntl, 'flock', _boom)
            before = _open_fds_under(f.parent)
            with agent._reverify_logit_dump_before_unlink(
                pfd, f.name, expected_st=st, expected_dev=st.st_dev,
                expected_uid=os.getuid(), expected_alloc_bytes=alloc_b,
            ) as (skip, _vfd):
                assert skip is not None and skip.startswith('rechecked:post_audit_lock_check_error:')
            assert _open_fds_under(f.parent) == before
    finally:
        os.close(pfd)


def test_flock_order_spans_unlinkat_and_nofollow_refuses_symlink_swap(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/order-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    events: list[str] = []
    real_flock, real_fstat, real_unlink = fcntl.flock, os.fstat, os.unlink

    def _rec_flock(fd, op):
        if op == (fcntl.LOCK_EX | fcntl.LOCK_NB):
            events.append('lock')
        elif op == fcntl.LOCK_UN:
            events.append('unlock')
        return real_flock(fd, op)

    def _rec_fstat(fd):
        if events and events[-1] == 'lock':
            events.append('fstat')
        return real_fstat(fd)

    def _rec_unlink(name, *, dir_fd=None):
        events.append('unlink')
        return real_unlink(name, dir_fd=dir_fd)

    monkeypatch.setattr(fcntl, 'flock', _rec_flock)
    monkeypatch.setattr(os, 'fstat', _rec_fstat)
    monkeypatch.setattr(os, 'unlink', _rec_unlink)
    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0 and not f.exists() and len(rep_a['hosts'][0]['removed']) == 1
    assert _open_fds_under(env['work_data']) == []  # Zero FD leak (deterministic, non-flaky!)
    li = events.index('lock')
    assert events.index('fstat', li) < events.index('unlink', li) < events.index('unlock', li)

    # Symlink swap right after intent audit is refused by O_NOFOLLOW; target outside untouched!
    monkeypatch.undo()
    run_rel2 = '2026/12/29/symlink-swap-run'
    f2 = _write_old_file(env['work_data'] / run_rel2 / 'logits.bin')
    victim = _write_old_file(tmp_path / 'precious_victim.bin', b'PRECIOUS')
    plan2 = tmp_path / 'plan2.json'
    assert _run_gc(env, approved_runs=[run_rel2], plan_out=plan2)[0] == 0

    real_audit = agent.append_jsonl_fsync

    def _swap_on_intent(audit_path, rows, **kw):
        real_audit(audit_path, rows, **kw)
        if any(r.get('event') == 'gc.delete_intent' for r in rows) and not f2.is_symlink():
            f2.unlink()
            os.symlink(victim, f2)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', _swap_on_intent)
    ec2, rep2 = _run_gc(env, approved_runs=[run_rel2], apply=True, plan_in=plan2)
    assert ec2 == 0 and victim.exists() and victim.read_bytes() == b'PRECIOUS' and f2.is_symlink()
    assert rep2['hosts'][0]['removed'] == []
    assert any('post_audit_nofollow_refused' in r for k in rep2['hosts'][0]['kept'] for r in k['reasons'])


# ------------------------- 9. Hardlinks (#7), Overlapping Runs (#10), Owner, Unreadable, Procs, Audit, Remote -------------------------


def test_hardlinks_in_run_and_external_report_exact_freed_bytes(tmp_path):
    """Nit #7: in-run hardlink pair both unlink (0 + alloc_b = alloc_b); external hardlink reports 0 bytes."""
    env = _make_env(tmp_path)
    run_in = '2026/12/29/hl-inrun'
    f0 = _write_old_file(env['work_data'] / run_in / 'full/logits.bin', b'X' * (1 << 20))
    f1 = env['work_data'] / run_in / 'v2/logits.bin'
    f1.parent.mkdir(parents=True, exist_ok=True)
    os.link(f0, f1)
    st0 = os.lstat(f0)
    alloc_b = st0.st_blocks * 512 if st0.st_blocks > 0 else st0.st_size

    run_ext = '2026/12/29/hl-ext'
    e0 = _write_old_file(env['work_data'] / run_ext / 'logits.bin', b'Y' * (1 << 20))
    e_outside = env['work_data'] / '2026/12/29/unapproved-other/logits.bin'
    e_outside.parent.mkdir(parents=True, exist_ok=True)
    os.link(e0, e_outside)

    plan_file = tmp_path / 'hl_plan.json'
    ec_p, rep_p = _run_gc(env, hosts_spec='raptor,maxq', approved_runs=[run_in, run_ext], plan_out=plan_file)
    assert ec_p == 0
    raptor_h = next(h for h in rep_p['hosts'] if h['host'] == 'raptor')
    maxq_h = next(h for h in rep_p['hosts'] if h['host'] == 'maxq')
    assert maxq_h['status'] == 'skipped' and maxq_h['skip_reason'] == 'logit_dumps_local_coordinator_only'
    assert maxq_h['ssh_invoked'] is False and 'not scanned' in maxq_h['detail']
    # Only the in-run pair actually frees space on disk (counted once); external hardlink reports 0 bytes!
    assert raptor_h['totals']['reclaimable_bytes'] == alloc_b
    assert any('external hardlink' in h for h in raptor_h['plan_hints'][run_ext])

    ec_a, rep_a = _run_gc(env, hosts_spec='raptor,maxq', approved_runs=[run_in, run_ext], apply=True, plan_in=plan_file)
    assert ec_a == 0
    rh_a = next(h for h in rep_a['hosts'] if h['host'] == 'raptor')
    assert not f0.exists() and not f1.exists(), 'both in-run hardlinks must unlink cleanly!'
    assert not e0.exists() and e_outside.exists()
    assert rh_a['totals']['reclaimed_bytes_allocated'] == alloc_b
    bytes_by_tgt = {r['target']: r['bytes'] for r in rh_a['removed']}
    assert bytes_by_tgt[str(e0)] == 0
    assert sorted([bytes_by_tgt[str(f0)], bytes_by_tgt[str(f1)]]) == [0, alloc_b]


def test_overlapping_approved_runs_deduplicate_without_double_listing_or_vanished_error(tmp_path):
    """Nit #10: naming parent + child + publish/full never lists or deletes any file twice."""
    env = _make_env(tmp_path)
    p1 = _write_old_file(env['work_data'] / '2026/12/20/r/publish/full/logits.bin')
    p2 = _write_old_file(env['work_data'] / '2026/12/20/r/x/logits.bin')
    plan_file = tmp_path / 'overlap.json'
    runs = ['2026/12/20/r', '2026/12/20/r/publish/full', '2026/12/20/r/x']

    ec_p, rep_p = _run_gc(env, approved_runs=runs, plan_out=plan_file)
    assert ec_p == 0
    h = rep_p['hosts'][0]
    assert sorted(c['target'] for c in h['candidates']) == sorted([str(p1), str(p2)])
    assert h['kept'] == []

    ec_a, rep_a = _run_gc(env, approved_runs=runs, apply=True, plan_in=plan_file)
    assert ec_a == 0 and not p1.exists() and not p2.exists()
    assert len(rep_a['hosts'][0]['removed']) == 2 and rep_a['hosts'][0]['kept'] == []


def test_owner_partial_unreadable_dir_unreadable_procs_and_intent_result_audit_failures(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/guard-run'
    f0 = _write_old_file(env['work_data'] / run_rel / 'a_logits.bin', b'X' * 8192)
    f1 = _write_old_file(env['work_data'] / run_rel / 'b_logits.bin', b'Y' * 8192)
    st0 = os.lstat(f0)

    # 1. Owner mismatch keeps files.
    monkeypatch.setattr(os, 'getuid', lambda: st0.st_uid + 1)
    ec_u, rep_u = _run_gc(env, approved_runs=[run_rel])
    assert ec_u == 0 and rep_u['hosts'][0]['candidates'] == []
    assert any(r.startswith('different_owner_uid:') for r in rep_u['hosts'][0]['kept'][0]['reasons'])
    monkeypatch.undo()

    # 2. Partial unreadable subdir alongside readable logit file fails closed inside logit_dump_reasons_to_keep (kills Fault #18!).
    unr_sub = env['work_data'] / run_rel / 'secret_sub'
    unr_sub.mkdir()
    unr_sub.chmod(0o000)
    try:
        ec_ur, rep_ur = _run_gc(env, approved_runs=[run_rel])
        assert ec_ur == 0 and rep_ur['hosts'][0]['candidates'] == []
        assert any('unreadable_run_dir' in r for r in rep_ur['hosts'][0]['kept'][0]['reasons'])
    finally:
        unr_sub.chmod(0o755)
        unr_sub.rmdir()

    # 3. Unreadable user processes fail closed in plan, apply, AND direct _build_logit_dump_context (kills Fault #39!).
    plan_file = tmp_path / 'plan_guard.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0
    monkeypatch.setattr(agent, '_scan_processes_detailed', lambda *a, **kw: ({}, 1, [{'pid': 9999, 'comm': 'mystery'}]))
    ec_up, rep_up = _run_gc(env, approved_runs=[run_rel])
    assert ec_up == 0 and rep_up['hosts'][0]['candidates'] == []
    assert any('unreadable_user_procs:' in r for r in rep_up['hosts'][0]['kept'][0]['reasons'])
    with pytest.raises(agent.LivenessError, match='unreadable_user_processes_fail_closed'):
        agent._build_logit_dump_context(
            work_data_dir=env['work_data'], root_dev=os.stat(env['work_data']).st_dev,
            db_path=env['db'], approved_runs=[run_rel], repo_root=env['repo'],
            coordinator_host='raptor', cache_root=env['caches'], now_dt=env['now_dt'],
            coordinator_pins=[], docker_bin=env['docker_bin'], require_docker=True,
            extra_active_refs=[], fail_closed_unreadable_procs=True,
        )
    ec_ua, rep_ua = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_ua == 2 and f0.exists() and f1.exists()
    assert 'unreadable_user_processes_fail_closed' in (rep_ua['hosts'][0].get('error') or '')
    monkeypatch.undo()

    # 4. Plan hash tampering, approved_runs mismatch, and plan age expiry (> 60m).
    tampered = tmp_path / 'tampered.json'
    doc = json.loads(plan_file.read_text(encoding='utf-8'))
    doc['actor'] = 'evil'
    tampered.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(mh.ConfigError, match='plan_sha256'):
        _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=tampered)
    with pytest.raises(mh.ConfigError, match='approved_runs mismatch'):
        _run_gc(env, approved_runs=['2026/12/29/other-run'], apply=True, plan_in=plan_file)
    with pytest.raises(mh.ConfigError, match='stale'):
        _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file, now_utc=env['now_dt'] + dt.timedelta(minutes=61))

    # 5. Intent audit failure aborts BEFORE unlink (file preserved).
    def _fail_intent(_path, _rows, **_kw):
        raise OSError(errno.ENOSPC, 'disk full')

    monkeypatch.setattr(agent, 'append_jsonl_fsync', _fail_intent)
    ec_af, _ = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_af == 2 and f0.exists() and f1.exists()
    monkeypatch.undo()

    # 6. Result audit failure on file 1 aborts IMMEDIATELY before file 2 (kills Fault #47!).
    real_audit = agent.append_jsonl_fsync

    def _fail_on_result(path, rows, **kw):
        if any(r.get('event') == 'gc.delete_result' for r in rows):
            raise OSError(errno.ENOSPC, 'result log failed')
        return real_audit(path, rows, **kw)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', _fail_on_result)
    ec_rf, rep_rf = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_rf == 2 and not f0.exists() and f1.exists()
    assert 'failed writing durable logit_dump result audit' in (rep_rf['hosts'][0].get('error') or '')


# ------------------------- 10. SQLite Isolation, Completeness & Process FD -------------------------


@pytest.mark.parametrize('missing_table', [
    'items', 'item_comments', 'artifacts', 'jobs', 'messages',
    'operator_asks', 'reviews', 'resource_tickets',
])
def test_missing_sqlite_table_fails_closed_for_logit_dumps(tmp_path, missing_table):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/db-check-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    env['conn'].execute(f'DROP TABLE {missing_table}')
    env['conn'].commit()
    with pytest.raises(mh.LivenessError):
        _run_gc(env, approved_runs=[run_rel])


def test_schema_drift_in_logit_only_tables_does_not_break_scraps(tmp_path):
    env = _make_env(tmp_path)
    for tbl in ('messages', 'operator_asks', 'item_comments', 'artifacts'):
        env['conn'].execute(f'DROP TABLE {tbl}')
    env['conn'].commit()

    ec, rep = _run_gc(env, cleanup_class='scraps', approved_runs=None, older_than_hours=24.0)
    assert ec == 0, f'scraps broke on logit-only table drop: {rep}'

    _write_old_file(env['work_data'] / '2026/12/29/drift-run/logits.bin')
    with pytest.raises(mh.LivenessError, match='missing required table'):
        _run_gc(env, cleanup_class='logit-dumps', approved_runs=['2026/12/29/drift-run'])

    env2 = _make_env(tmp_path / 'colcheck')
    _write_old_file(env2['work_data'] / '2026/12/29/col-run/logits.bin')
    env2['conn'].execute('DROP TABLE messages')
    env2['conn'].execute('CREATE TABLE messages (id INTEGER PRIMARY KEY, subject TEXT)')
    env2['conn'].commit()
    with pytest.raises(mh.LivenessError, match='missing required column'):
        _run_gc(env2, cleanup_class='logit-dumps', approved_runs=['2026/12/29/col-run'])
    assert _run_gc(env2, cleanup_class='scraps', approved_runs=None, older_than_hours=24.0)[0] == 0

    env2['conn'].close()
    env2['db'].write_bytes(b'NOT A VALID SQLITE FILE')
    with pytest.raises(mh.LivenessError):
        _run_gc(env2, cleanup_class='logit-dumps', approved_runs=['2026/12/29/col-run'])


def test_works_when_fixture_lies_below_a_work_data_directory(tmp_path):
    nested = tmp_path / 'outer' / 'work' / 'data' / '2027' / '01' / '02' / 'review-tmp'
    env = _make_env(nested)
    run_rel = '2026/12/29/nested-ok'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = nested / 'plan.json'
    ec_p, rep_p = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0 and [c['target'] for c in rep_p['hosts'][0]['candidates']] == [str(f)]
    ec_a, _ = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0 and not f.exists()


def test_open_process_fd_protects_logit_dump_and_exercises_proc_busy_dict(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/proc-busy-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    holder = subprocess.Popen(
        [sys.executable, '-c', 'import sys, time; fh = open(sys.argv[1], "rb"); print("ready", flush=True); time.sleep(30)', str(f)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == 'ready'
        _expose_proc_pid(holder.pid)
        ec, rep = _run_gc(env, approved_runs=[run_rel])
        assert ec == 0 and rep['hosts'][0]['candidates'] == []
        assert any(r.startswith('in_use_by_process:pid=') for r in rep['hosts'][0]['kept'][0]['reasons'])
    finally:
        holder.terminate()
        holder.wait(timeout=5)


# ------------------------- 11. Review #6315 R3 Regression Tests (1B / 2I / 5N) -------------------------


def test_priority_warning_hints_printed_first_in_full_uncapped_including_approval_item(tmp_path, capsys):
    """[BLOCKER] Warning hints (README/NOTES/json/log/DB/approval_item) printed FIRST, in FULL, with ZERO 15-line or 140-char cap."""
    env = _make_env(tmp_path)
    conn = env['conn']
    run_rel = '2026/12/24/glm54-1211/publish/v2/full'
    run_dir = env['work_data'] / run_rel
    _write_rows_json(run_dir, ['a00.bin'])
    _write_old_file(run_dir / 'a00.bin')

    # 22 ordinary notes (exceeds 15-line non-warning cap).
    for i in range(22):
        _write_old_file(run_dir / f'ordinary_{i:02d}.txt', f'Routine benchmark note number {i} without warnings.\n'.encode())

    # Long >350-char README warning in paragraph 3 + NOTES + meta.json + run.log warnings!
    long_readme_warn = (
        'CRITICAL NOTICE FOR OPERATORS: This directory holds the ONLY COPY of the HF reference logits '
        'captured on the original upstream BF16 weights before the checkpoint mirror was retired from '
        'local NVMe storage, and every downstream fidelity gate compares directly against these exact '
        'tensors across all 72 windows — Do not delete under any circumstances without re-capturing!'
    )
    assert len(long_readme_warn) > 300
    _write_old_file(
        run_dir / 'README.md',
        ('Paragraph 1: routine setup details.\n\n'
         'Paragraph 2: hardware clock configuration.\n\n'
         + long_readme_warn + '\n').encode(),
    )
    _write_old_file(run_dir / 'NOTES', b'These weights are the last copy from cluster A; still needed for parity.\n')
    _write_old_file(run_dir / 'meta.json', json.dumps({'note': "Don't delete — only copy of baseline"}, ensure_ascii=False).encode())
    _write_old_file(run_dir / 'run.log', b'line1 ok\nline2 WARNING: please keep this artifact for audit\n')

    # Long >350-char KEEP mail + 16 extra warning messages (so total WARNING hints > 15!).
    long_mail_warn = (
        'Follow-up after verifying glm54-1211/publish/v2/full on raptor and cassowary across every '
        'window: the regenerated export diverged on tail layers 40-53 because of the tokenizer change, '
        'so please KEEP these logits, they are the only copy we have for regression bisection and '
        'we cannot reconstruct them without re-running the 14-hour upstream HF teacher capture!'
    )
    assert len(long_mail_warn) > 300
    conn.execute("INSERT INTO messages (subject, body, acked_at) VALUES ('glm54-1211', ?, NULL)", (long_mail_warn,))
    for idx in range(16):
        conn.execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-26T00:00:00Z')",
            (f'warn-{idx}', f'Reminder #{idx}: KEEP glm54-1211/publish/v2/full (do not delete, batch {idx})'),
        )

    # Open item "still evaluating" (must appear even with 22 ordinary notes!).
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1555, 'still evaluating glm54-1211', 'checking glm54-1211/publish/v2/full scores', 'open')")

    # Approval item #1211 with BOTH a >350-char warning comment AND an ordinary non-warning comment!
    long_approval_warn = (
        'KEEP glm54-1211/hf: only HF reference we have for the entire GLM-5.4 release family; '
        'even if someone cites item #1211 as the approval ticket for cleaning sibling staging files, '
        'this specific warning sentence is longer than 300 characters and must never be dropped or '
        'truncated by the approval_item filter or the 140-char snippet trimmer in plan output!'
    )
    assert len(long_approval_warn) > 300
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1211, 'GLM-5.4 tracking', 'done', 'done')")
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1211, ?)", (long_approval_warn,))
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1211, 'Routine approval note mentioning glm54-1211/publish/v2/full')")
    conn.commit()

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel], approved_by='tj', approval_item='1211')
    out = capsys.readouterr().out
    assert ec == 0
    hlist = rep['hosts'][0]['plan_hints'][run_rel]
    warn_hints = [x for x in hlist if x.startswith('WARNING:')]
    other_hints = [x for x in hlist if not x.startswith('WARNING:')]

    # All WARNING hints come strictly BEFORE all non-warning hints, and total WARNING hints > 15!
    assert len(warn_hints) >= 20
    assert hlist[:len(warn_hints)] == warn_hints
    assert hlist[len(warn_hints):] == other_hints

    # Every >300-char warning + NOTES/meta.json/run.log + all 16 extra warnings appear IN FULL in BOTH JSON and human output!
    joined_json = '\n'.join(warn_hints)
    for expected in (
        long_readme_warn,
        long_mail_warn,
        long_approval_warn,
        'last copy from cluster A; still needed for parity',
        "Don't delete — only copy of baseline",
        'please keep this artifact for audit',
    ):
        assert expected in joined_json, f'missing full warning in JSON: {expected[:60]}'
        assert expected in out, f'missing full warning in human output: {expected[:60]}'
    for idx in range(16):
        needle = f'do not delete, batch {idx}'
        assert needle in out, f'warning #{idx} was wrongly capped in human output!'

    # Open item "still evaluating" is shown even with 22 ordinary notes, while non-warning notes beyond 15 are capped!
    assert 'still evaluating glm54-1211' in out
    assert 'more non-warning hints (see JSON plan)' in out
    assert 'Routine approval note mentioning' not in out


def test_restored_former_guards_docs_open_item_and_item_id_refs_as_plan_hints(tmp_path, capsys):
    """[IMPORTANT #1] docs/ paths, associated open items, #<id>/item <id> refs, and open-item folder files all appear as plan hints."""
    env = _make_env(tmp_path)
    conn = env['conn']
    run_rel = '2026/12/24/glm54-1211/publish/v2/full'
    run_dir = env['work_data'] / run_rel
    _write_rows_json(run_dir, ['a00.bin'])
    f = _write_old_file(run_dir / 'a00.bin')
    # Also test manifest item_id discovery from JSON.
    _write_old_file(run_dir / 'manifest.json', json.dumps({'item_id': 1444, 'desc': 'fidelity export'}).encode())

    # 1. Path named in <repo_root>/docs/
    (env['repo'] / 'docs' / 'fidelity-guide.md').write_text(
        f'# Fidelity\nSee `work/data/{run_rel}` for published windows.\n', encoding='utf-8',
    )
    # 2. Approved run associated with open items (#1211 via owning artifact, #1444 via manifest.json).
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1211, 'GLM-5.4 rollout', 'tracking rollout', 'in_progress')")
    conn.execute("INSERT INTO artifacts (item_id, rel_path, title, description) VALUES (1211, ?, 'published full', 'logit dump')", (f'data/{run_rel}',))
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1444, 'Fidelity follow-up', 'verifying windows', 'open')")
    # 3. Open items / comments / mail / asks referencing #<item_id> or "item <item_id>".
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1601, 'Compare logits', 'needs the logits of #1211 for diff', 'open')")
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1601, 'Cross-checking item 1211 baseline numbers')")
    conn.execute("INSERT INTO messages (subject, body, acked_at) VALUES ('diff', 'Waiting on logits of #1211 before closing', NULL)")
    conn.execute("INSERT INTO operator_asks (status, subject, body) VALUES ('open', 'Hold?', 'Still comparing against item #1444?')")
    # 4. File inside an open item's work/data folder referencing the approved run.
    open_dir_rel = '2026/12/30/open-compare-1601'
    _write_old_file(env['work_data'] / open_dir_rel / 'inputs.json', json.dumps({'source': f'work/data/{run_rel}'}).encode())
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1601, ?)", (f'Outputs in work/data/{open_dir_rel}',))
    conn.commit()

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    out = capsys.readouterr().out
    assert ec == 0
    h = rep['hosts'][0]
    # Hints only (must NOT self-lock!).
    assert [c['target'] for c in h['candidates']] == [str(f)]
    hints = '\n'.join(h['plan_hints'][run_rel])
    assert 'doc docs/fidelity-guide.md:' in hints
    assert 'associated open item #1211 (in_progress):' in hints
    assert 'associated open item #1444 (open):' in hints
    assert 'db item #1601 (open) (refs #1211): "Compare logits needs the logits of #1211 for diff"' in hints
    assert 'db comment on #1601 (open) (refs #1211): "Cross-checking item 1211 baseline numbers"' in hints
    assert 'db message (unacked) (refs #1211): "diff Waiting on logits of #1211 before closing"' in hints
    assert 'db operator_ask (open) (refs #1444):' in hints
    assert f'open-item file {open_dir_rel}/inputs.json:' in hints
    assert 'doc docs/fidelity-guide.md:' in out
    assert 'associated open item #1211' in out
    assert 'needs the logits of #1211' in out


@pytest.mark.parametrize('case,cmd_builder', [
    ('env_var_run', lambda wd, jd: f'W={wd} RUN=foo bash -c \'cat "$W/$RUN/logits.bin"\''),
    ('python_rglob', lambda wd, jd: f'python3 -c \'from pathlib import Path; list(Path("{wd}").rglob("*.bin"))\''),
    ('find_work_data_slash', lambda wd, jd: f'R={wd.parent.parent}; find $R/work/data/ -name "*.bin"'),
    ('dynamic_root_trunc', lambda wd, jd: f'cat {wd}/$DAY/$RUN/logits.bin'),
    ('cd_work_data_glob', lambda wd, jd: f'cd {wd} && ls */*/logits.bin'),
])
def test_broad_work_data_running_job_refs_warn_without_locking_whole_host(tmp_path, capsys, case, cmd_builder):
    """[IMPORTANT #2] Broad work/data running-job refs warn naming the job without silently dropping OR locking the whole host."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/clean-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    jd = env['repo'] / 'scripts'
    jd.mkdir(parents=True, exist_ok=True)
    cmd = cmd_builder(env['work_data'], jd)

    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (601, ?, 'u601', 'local', ?, ?, 'running')",
        (f'broad-{case}', str(jd), cmd),
    )
    env['conn'].commit()

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    out = capsys.readouterr().out
    assert ec == 0
    h = rep['hosts'][0]
    # Does NOT falsely lock the whole host!
    assert [c['target'] for c in h['candidates']] == [str(f)]
    # Emits a clear warning naming the job in both JSON and human plan output!
    wtext = '\n'.join(h['warnings'])
    assert f'broad_work_data_ref:active_job:#601(broad-{case})' in wtext
    assert f'WARNING: broad_work_data_ref:active_job:#601(broad-{case})' in out


def test_concrete_unrelated_job_does_not_emit_broad_warning_and_extless_importlib_handled(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/clean-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    jd = env['repo'] / 'scripts'
    jd.mkdir(parents=True, exist_ok=True)

    # 1. Job touching a concrete unrelated subpath must NOT emit a broad warning!
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (610, 'concrete-other', 'u610', 'local', ?, ?, 'running')",
        (str(jd), f'cat {env["work_data"]}/2026/12/28/other-run/logits.bin'),
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0 and rep['hosts'][0]['warnings'] == []
    assert [c['target'] for c in rep['hosts'][0]['candidates']] == [str(f)]

    # 2. Extensionless script inside allowed roots IS read (protects run if named), and importlib emits warning!
    extless = jd / 'run_eval_noext'
    extless.write_text(f'#!/bin/sh\ncat {env["work_data"]}/{run_rel}/logits.bin\n', encoding='utf-8')
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (611, 'extless-job', 'u611', 'local', ?, ?, 'running')",
        (str(jd), f'bash {extless}'),
    )
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (612, 'dyn-imp', 'u612', 'local', ?, ?, 'running')",
        (str(jd), 'python3 -c "import importlib; importlib.import_module(\'foo\')"'),
    )
    env['conn'].commit()
    ec2, rep2 = _run_gc(env, approved_runs=[run_rel])
    assert ec2 == 0 and rep2['hosts'][0]['candidates'] == []
    assert any('active_job:#611(extless-job)' in r for r in rep2['hosts'][0]['kept'][0]['reasons'])
    assert any('active_job:#612(dyn-imp)' in w and 'importlib' in w for w in rep2['hosts'][0]['warnings'])


def test_approval_item_validated_against_peerswarm_db_items_table(tmp_path):
    """[NIT #1] Reject non-ID approval items ('banana') AND non-existent item IDs ('#999999'); accept real items ('1777'/'#1777')."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/item-check-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    for bad_syntax in ('banana', 'item-1777', '0', '#0', '-1777', '1777a'):
        with pytest.raises(ValueError, match='positive PeerSwarm item ID'):
            agent.normalize_approval_provenance('agy', bad_syntax)
        with pytest.raises(mh.ConfigError, match='positive PeerSwarm item ID'):
            _run_gc(env, approved_runs=[run_rel], approval_item=bad_syntax)

    for missing_id in ('#999999', '999999'):
        with pytest.raises(mh.ConfigError, match='does not exist in PeerSwarm DB items table'):
            _run_gc(env, approved_runs=[run_rel], approval_item=missing_id)
        cli_res = subprocess.run(
            [sys.executable, str(_CLI_PATH), '--hosts', 'raptor', '--plan', '--class', 'logit-dumps',
             '--approved-run', run_rel, '--approved-by', 'agy', '--approval-item', missing_id,
             '--root', str(env['caches']), '--peerswarm-config', str(env['config']), '--peerswarm-db', str(env['db'])],
            capture_output=True, text=True, env=_cli_env(env), timeout=30,
        )
        assert cli_res.returncode == 2
        assert 'does not exist in PeerSwarm DB items table' in (cli_res.stderr + cli_res.stdout)

    # CLI also rejects 'banana'.
    cli_banana = subprocess.run(
        [sys.executable, str(_CLI_PATH), '--hosts', 'raptor', '--plan', '--class', 'logit-dumps',
         '--approved-run', run_rel, '--approved-by', 'agy', '--approval-item', 'banana',
         '--root', str(env['caches']), '--peerswarm-config', str(env['config']), '--peerswarm-db', str(env['db'])],
        capture_output=True, text=True, env=_cli_env(env), timeout=30,
    )
    assert cli_banana.returncode != 0
    assert 'positive PeerSwarm item ID' in cli_banana.stderr

    # Valid existing item succeeds with or without '#'.
    for ok_id in ('1777', '#1777'):
        ec, rep = _run_gc(env, approved_runs=[run_rel], approval_item=ok_id)
        assert ec == 0 and rep['approval_item'] == ok_id


def test_apply_surfaces_newly_arrived_keep_warnings_and_unread_job_warnings(tmp_path, capsys):
    """[NIT #2] Newly arrived KEEP/only-copy mail and unread running-job script during --apply are printed and audited."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/late-warn-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan_late_warn.json'

    ec_p, rep_p = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0 and rep_p['hosts'][0]['warnings'] == []

    # After plan, BEFORE apply: a KEEP/only-copy mail arrives AND a job with an unread script starts!
    late_mail = f'URGENT: please KEEP {run_rel}, it is the ONLY COPY and do not delete!'
    env['conn'].execute("INSERT INTO messages (subject, body, acked_at) VALUES ('late keep', ?, NULL)", (late_mail,))
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (701, 'late-unread', 'u701', 'local', ?, ?, 'running')",
        (str(tmp_path), f'bash {tmp_path}/vanished_late.sh'),
    )
    env['conn'].commit()

    capsys.readouterr()
    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    out_a = capsys.readouterr().out
    assert ec_a == 0
    apply_warns = '\n'.join(rep_a['hosts'][0]['warnings'])
    assert late_mail in apply_warns
    assert 'unread_running_job_script:active_job:#701(late-unread)' in apply_warns
    assert late_mail in out_a
    assert 'unread_running_job_script:active_job:#701(late-unread)' in out_a

    # Also persisted in durable fsynced audit log!
    audit_rows = [json.loads(ln) for ln in (env['caches'] / agent.AUDIT_LOG_FILE).read_text(encoding='utf-8').splitlines()]
    warn_rows = [r for r in audit_rows if r.get('event') == 'gc.apply_warning']
    assert any(late_mail in str(r.get('warning') or '') for r in warn_rows)
    assert any('active_job:#701(late-unread)' in str(r.get('warning') or '') for r in warn_rows)


def test_below_default_ttl_prints_notice_beside_totals_summary(tmp_path, capsys):
    """[NIT #3] When --older-than-hours < 72, print '(below the default of 72 h)' right beside totals lines."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/ttl-display-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    capsys.readouterr()
    ec_24, _ = _run_gc(env, approved_runs=[run_rel], older_than_hours=24.0)
    out_24 = capsys.readouterr().out
    assert ec_24 == 0
    recl_lines = [ln for ln in out_24.splitlines() if ln.strip().startswith('reclaimable:')]
    tot_lines = [ln for ln in out_24.splitlines() if ln.startswith('hosts_ok=')]
    assert recl_lines and '(below the default of 72 h)' in recl_lines[0]
    assert tot_lines and '(below the default of 72 h)' in tot_lines[0]

    capsys.readouterr()
    ec_72, _ = _run_gc(env, approved_runs=[run_rel], older_than_hours=72.0)
    out_72 = capsys.readouterr().out
    assert ec_72 == 0
    assert '(below the default of 72 h)' not in out_72


def test_internal_run_symlink_allowed_while_external_symlink_hard_blocks(tmp_path):
    """[NIT #4] Internal symlink (latest -> a inside approved run) does not block; external symlinks hard-block."""
    env = _make_env(tmp_path)
    run_internal = '2026/12/29/run-internal'
    f_int = _write_old_file(env['work_data'] / run_internal / 'a/logits.bin')
    internal_link = env['work_data'] / run_internal / 'latest'
    os.symlink('a', internal_link)

    run_ext = '2026/12/29/run-external'
    f_ext = _write_old_file(env['work_data'] / run_ext / 'a/logits.bin')
    ext_dir = env['work_data'] / '2026/12/29/other-dir'
    ext_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(env['work_data'] / run_ext / 'a', ext_dir / 'outside_link')

    run_sub = '2026/12/29/run-parent/sub'
    f_sub = _write_old_file(env['work_data'] / run_sub / 'logits.bin')
    # Symlink in parent outside approved subdir MUST still hard-block!
    os.symlink('sub', env['work_data'] / '2026/12/29/run-parent/parent_link')

    plan_file = tmp_path / 'sym_plan.json'
    ec_p, rep_p = _run_gc(env, approved_runs=[run_internal, run_ext, run_sub], plan_out=plan_file)
    assert ec_p == 0
    h = rep_p['hosts'][0]
    assert [c['target'] for c in h['candidates']] == [str(f_int)]
    kept_map = {k['target']: k['reasons'] for k in h['kept']}
    assert any('symlink_reference_in_work_data:2026/12/29/other-dir/outside_link' in r for r in kept_map[str(f_ext)])
    assert any('symlink_reference_in_work_data:2026/12/29/run-parent/parent_link' in r for r in kept_map[str(f_sub)])

    # Apply deletes run-internal/a/logits.bin cleanly while leaving the internal symlink itself untouched!
    ec_a, rep_a = _run_gc(env, approved_runs=[run_internal, run_ext, run_sub], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert not f_int.exists() and internal_link.is_symlink()
    assert f_ext.exists() and f_sub.exists()


def test_refresh_clock_measures_from_refresh_start_not_end(tmp_path, monkeypatch):
    """[NIT #5] 15s mid-apply refresh clock MUST measure from refresh START (refresh_started), not refresh END."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/refresh-clock-run'
    _write_rows_json(env['work_data'] / run_rel / 'rows', ['a00.bin', 'a01.bin'])
    f0 = _write_old_file(env['work_data'] / run_rel / 'rows/a00.bin')
    f1 = _write_old_file(env['work_data'] / run_rel / 'rows/a01.bin')
    plan_file = tmp_path / 'clock_plan.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    fake_now = [100.0]
    monkeypatch.setattr(agent.time, 'monotonic', lambda: fake_now[0])

    # 1. Direct check: a 10s refresh records refreshed_mono == 100.0 (start), NOT 110.0 (end)!
    real_load = agent.load_logit_dump_evidence

    def _slow_load(*args, **kwargs):
        res = real_load(*args, **kwargs)
        fake_now[0] += 10.0
        return res

    monkeypatch.setattr(agent, 'load_logit_dump_evidence', _slow_load)
    ctx_direct = agent._build_logit_dump_context(
        work_data_dir=env['work_data'], root_dev=os.stat(env['work_data']).st_dev,
        db_path=env['db'], approved_runs=[run_rel], repo_root=env['repo'],
        coordinator_host='raptor', cache_root=env['caches'], now_dt=env['now_dt'],
        coordinator_pins=[], docker_bin=env['docker_bin'], require_docker=True, extra_active_refs=[],
    )
    assert ctx_direct.refreshed_mono == 100.0
    assert fake_now[0] == 110.0

    # 2. End-to-end apply with real 15.0s threshold:
    #    refresh #1 starts at t=200.0, takes 10.0s -> ends at t=210.0.
    #    file 1 unlink takes 6.0s -> t=216.0 AND drops KEEP marker.
    #    Start-based clock: 216.0 - 200.0 = 16.0s >= 15.0s -> triggers refresh #2 -> catches KEEP -> f1 preserved!
    #    End-based clock would compute 216.0 - 210.0 = 6.0s < 15.0s -> WOULD MISS refresh #2!
    fake_now[0] = 200.0
    refresh_calls: list[float] = []
    real_build = agent._build_logit_dump_context

    def _counted_build(*args, **kwargs):
        ctx = real_build(*args, **kwargs)
        refresh_calls.append(ctx.refreshed_mono)
        return ctx

    real_unlink = os.unlink

    def _slow_unlink_and_keep(path, *, dir_fd=None):
        real_unlink(path, dir_fd=dir_fd)
        fake_now[0] += 6.0
        if str(path) == 'a00.bin':
            (env['work_data'] / run_rel / 'KEEP').write_text('hold!\n', encoding='utf-8')

    monkeypatch.setattr(agent, '_build_logit_dump_context', _counted_build)
    monkeypatch.setattr(os, 'unlink', _slow_unlink_and_keep)

    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert len(refresh_calls) == 2, f'expected 2 refreshes (start-based 15s clock), got {refresh_calls}'
    assert refresh_calls[0] == 200.0 and refresh_calls[1] == 216.0
    assert not f0.exists() and f1.exists()
    assert any('keep_marker_file' in r for k in rep_a['hosts'][0]['kept'] for r in k['reasons'])


# ------------------------- 12. Review #6327 R4 Regression Tests (3I / 5N + /proc race) -------------------------


def _make_fake_proc_entry(
    proc_root: Path, pid: int, *, comm: str, cmdline: bytes, state: str = 'S', unreadable: bool = False,
) -> Path:
    my_uid = os.getuid()
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / 'comm').write_text(f'{comm}\n', encoding='utf-8')
    (pdir / 'cmdline').write_bytes(cmdline)
    (pdir / 'stat').write_text(f'{pid} ({comm}) {state} 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100\n', encoding='utf-8')
    (pdir / 'cgroup').write_text('0::/user.slice/user-1000.slice/session-1.scope\n', encoding='utf-8')
    (pdir / 'status').write_text(
        f'Name:\t{comm}\nState:\t{state}\nPPid:\t1\nUid:\t{my_uid}\t{my_uid}\t{my_uid}\t{my_uid}\nCapPrm:\t0000000000000000\n',
        encoding='utf-8',
    )
    (pdir / 'maps').write_bytes(b'')
    (pdir / 'environ').write_bytes(b'')
    (pdir / 'fd').mkdir(exist_ok=True)
    for link_name in ('cwd', 'root', 'exe'):
        lp = pdir / link_name
        if not lp.exists() and not lp.is_symlink():
            lp.symlink_to(Path('/tmp'))
    if unreadable:
        os.chmod(pdir / 'environ', 0o000)
        os.chmod(pdir / 'fd', 0o000)
    return pdir


def test_fake_proc_unreadable_user_proc_fails_closed_and_exiting_proc_does_not_false_positive(tmp_path, monkeypatch):
    """[CPU-GATE /proc race + Nit #7] Genuine EACCES unreadable user proc fails closed in plan/apply/post-audit;
    transient do_exit() settling to Z/ENOENT or ESRCH mid-scan never false-positives as unreadable_user_procs."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/proc-guard-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'proc_plan.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    assert _ACTIVE_FAKE_PROC is not None
    pdir = _make_fake_proc_entry(
        _ACTIVE_FAKE_PROC, 2879261, comm='cuteafd_loader_', cmdline=b'cuteafd_loader_\x00--test\x00', unreadable=True,
    )
    monkeypatch.setattr(agent.time, 'sleep', lambda _s: None)
    try:
        # 1. Persistent EACCES fails closed in plan AND apply.
        ec_p, rep_p = _run_gc(env, approved_runs=[run_rel])
        assert ec_p == 0 and rep_p['hosts'][0]['candidates'] == []
        assert any('unreadable_user_procs:2879261:cuteafd_loader_' in r for r in rep_p['hosts'][0]['kept'][0]['reasons'])

        ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
        assert ec_a == 2 and f.exists()
        assert 'unreadable_user_processes_fail_closed' in (rep_a['hosts'][0].get('error') or '')

        # 2. Post-audit pre-unlink check ALSO catches a newly appearing persistent EACCES user proc!
        os.chmod(pdir / 'fd', 0o700)
        os.chmod(pdir / 'environ', 0o600)
        real_audit = agent.append_jsonl_fsync

        def _make_unreadable_after_intent(path, rows, **kw):
            real_audit(path, rows, **kw)
            if any(r.get('event') == 'gc.delete_intent' for r in rows):
                os.chmod(pdir / 'environ', 0o000)
                os.chmod(pdir / 'fd', 0o000)

        monkeypatch.setattr(agent, 'append_jsonl_fsync', _make_unreadable_after_intent)
        ec_post, rep_post = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
        assert ec_post == 0 and f.exists() and rep_post['hosts'][0]['removed'] == []
        assert any(
            'rechecked:post_audit_unreadable_user_procs:2879261:cuteafd_loader_' in r
            for k in rep_post['hosts'][0]['kept'] for r in k['reasons']
        )

        # 3. Slow do_exit() settling on the 2nd settle probe (Z state) clears cleanly without false-blocking!
        monkeypatch.setattr(agent, 'append_jsonl_fsync', real_audit)
        sleep_calls = 0

        def _finish_do_exit_on_second_probe(_secs: float) -> None:
            nonlocal sleep_calls
            sleep_calls += 1
            if sleep_calls >= 2:
                (pdir / 'stat').write_text('2879261 (cuteafd_loader_) Z 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100\n', encoding='utf-8')

        monkeypatch.setattr(agent.time, 'sleep', _finish_do_exit_on_second_probe)
        _, _, unknown_settled = _REAL_SCAN_PROCESSES_DETAILED(env['caches'], proc_root=_ACTIVE_FAKE_PROC, fd_only=True)
        assert unknown_settled == [] and sleep_calls == 2

        # 4. Mid-scan ESRCH (ProcessLookupError) on /proc/<pid>/fd is treated as exited, never unreadable_user_procs!
        (pdir / 'stat').write_text('2879261 (cuteafd_loader_) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100\n', encoding='utf-8')
        real_scandir = os.scandir

        def _esrch_on_fd(path):
            if str(path) == str(pdir / 'fd'):
                raise ProcessLookupError(errno.ESRCH, 'No such process')
            return real_scandir(path)

        monkeypatch.setattr(os, 'scandir', _esrch_on_fd)
        _, _, unknown_esrch = _REAL_SCAN_PROCESSES_DETAILED(env['caches'], proc_root=_ACTIVE_FAKE_PROC, fd_only=True)
        assert unknown_esrch == []
    finally:
        for child, mode in ((pdir / 'environ', 0o600), (pdir / 'fd', 0o700)):
            try:
                os.chmod(child, mode)
            except OSError:
                pass


def test_internal_golden_reference_symlink_protects_target_while_latest_allows_delete(tmp_path):
    """[Review #6327 Finding #1] Internal symlinks whose own path matches golden/reference (r/golden -> full,
    r/ref -> full, r/baseline_link -> full/logits.bin) keep protecting their targets; r/latest -> full allows delete."""
    env = _make_env(tmp_path)
    run_gold = '2026/12/29/run-a'
    f_gold_tgt = _write_old_file(env['work_data'] / run_gold / 'full/logits.bin')
    f_gold_sib = _write_old_file(env['work_data'] / run_gold / 'other/logits.bin')
    os.symlink('full', env['work_data'] / run_gold / 'golden')

    run_ref = '2026/12/29/run-b'
    f_ref_tgt = _write_old_file(env['work_data'] / run_ref / 'full/logits.bin')
    os.symlink('full', env['work_data'] / run_ref / 'ref')

    run_base = '2026/12/29/run-c'
    f_base_tgt = _write_old_file(env['work_data'] / run_base / 'full/logits.bin')
    os.symlink('full/logits.bin', env['work_data'] / run_base / 'baseline_link')

    run_latest = '2026/12/29/run-d'
    f_latest_tgt = _write_old_file(env['work_data'] / run_latest / 'full/logits.bin')
    os.symlink('full', env['work_data'] / run_latest / 'latest')

    plan_file = tmp_path / 'sym_gold_plan.json'
    ec_p, rep_p = _run_gc(env, approved_runs=[run_gold, run_ref, run_base, run_latest], plan_out=plan_file)
    assert ec_p == 0
    h = rep_p['hosts'][0]
    assert {c['target'] for c in h['candidates']} == {str(f_gold_sib), str(f_latest_tgt)}
    kept_map = {k['target']: k['reasons'] for k in h['kept']}
    assert any(f'symlink_reference_in_work_data:{run_gold}/golden' in r for r in kept_map[str(f_gold_tgt)])
    assert any(f'symlink_reference_in_work_data:{run_ref}/ref' in r for r in kept_map[str(f_ref_tgt)])
    assert any(f'symlink_reference_in_work_data:{run_base}/baseline_link' in r for r in kept_map[str(f_base_tgt)])

    ec_a, _ = _run_gc(env, approved_runs=[run_gold, run_ref, run_base, run_latest], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert f_gold_tgt.exists() and f_ref_tgt.exists() and f_base_tgt.exists()
    assert not f_gold_sib.exists() and not f_latest_tgt.exists()


def test_warning_recognition_variants_boilerplate_suppression_and_dedup_count(tmp_path, capsys):
    """[Review #6327 Finding #2] Expanded warning variants all match in full; review Guidance: boilerplate
    and everyday 'keep' sentences do not spam warnings; identical warning texts collapse with (xN)."""
    env = _make_env(tmp_path)
    conn = env['conn']
    run_rel = '2026/12/29/warn-variants-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    warning_variants = [
        'Do NOT remove warn-variants-run before signoff',
        'warn-variants-run must not be deleted until v11 ships',
        'We must not remove warn-variants-run yet',
        'Operators should not delete warn-variants-run',
        'warn-variants-run should not be removed during cleanup',
        'Please never delete warn-variants-run from raptor',
        'never remove warn-variants-run',
        'warn-variants-run must never be deleted',
        'warn-variants-run is the sole copy on disk',
        'warn-variants-run holds the single copy we captured',
        'warn-variants-run is the only existing copy of these logits',
        'warn-variants-run is the only remaining good copy',
        'warn-variants-run has the last surviving F32 copy',
        'We still need these tensors in warn-variants-run',
        'warn-variants-run is still needed for parity verification',
        'warn-variants-run needs to stay on raptor',
        'The files in warn-variants-run need to stay until audit closes',
        'warn-variants-run must stay intact',
        'Tagged warn-variants-run as keep_until_v11',
        'Do not prune warn-variants-run',
        "Don't touch warn-variants-run",
        'warn-variants-run cannot be deleted before export',
        'warn-variants-run is irreplaceable for bisection',
        'Please hold onto warn-variants-run for now',
        'KEEP warn-variants-run on raptor',
    ]
    for idx, body in enumerate(warning_variants):
        conn.execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-30T00:00:00Z')",
            (f'var-{idx}', body),
        )

    # Identical warning repeated 3x in DB messages + 1x in run note -> single line with (x4)!
    dup_body = 'Do NOT remove warn-variants-run — repeated operator reminder'
    for idx in range(3):
        conn.execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-30T00:00:00Z')",
            (f'dup-{idx}', dup_body),
        )
    _write_old_file(env['work_data'] / run_rel / 'README.md', f'{dup_body}\n'.encode())

    # Boilerplate PeerSwarm review-request Guidance: paragraph (must be skipped!)
    guidance_para = (
        'Guidance: Prioritize ahead of new feature work. Delegate the core diff audit to a fresh '
        'read-only subagent (choose fast/standard/premium at your discretion; standard suggested) '
        'to keep coordinator context clean; inspect code directly as needed.'
    )
    conn.execute(
        "INSERT INTO messages (subject, body, acked_at) VALUES ('review req', ?, '2026-12-30T00:00:00Z')",
        (f'Review request for warn-variants-run.\n\n{guidance_para}',),
    )
    # Mixed message: Guidance: paragraph + real warning paragraph -> ONLY the real warning survives!
    mixed_real = 'Also note: warn-variants-run must not be removed during this wave.'
    conn.execute(
        "INSERT INTO messages (subject, body, acked_at) VALUES ('mixed req', ?, '2026-12-30T00:00:00Z')",
        (f'{guidance_para}\n\n{mixed_real}',),
    )

    # Everyday 'keep' boilerplate sentences + server log + keep_alive/keep_newest_placements -> ZERO warnings!
    everyday_non_warnings = [
        'warn-variants-run: other families keep their check and stay pinned.',
        'warn-variants-run INFO prefill_share: running requests keep their share between rounds decode_share=0.2',
        'warn-variants-run **Options:** Upload it | Keep it private',
        'warn-variants-run Keep 127 GiB cap unchanged and wait for resume.',
        'warn-variants-run keep serving refused pending qualification.',
        'warn-variants-run http keep_alive=30 keep-alive=true keep_newest_placements=10',
        'warn-variants-run INFO load_timing: weight push step="last copies" bytes=0',
    ]
    for idx, body in enumerate(everyday_non_warnings):
        conn.execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-30T00:00:00Z')",
            (f'plain-{idx}', body),
        )
    conn.commit()

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    out = capsys.readouterr().out
    assert ec == 0
    warn_hints = [x for x in rep['hosts'][0]['plan_hints'][run_rel] if x.startswith('WARNING:')]
    joined_w = '\n'.join(warn_hints)

    for variant in warning_variants:
        assert variant in joined_w, f'missed warning variant in JSON: {variant!r}'
        assert variant in out, f'missed warning variant in human output: {variant!r}'
    assert mixed_real in joined_w

    # Dedup count: dup_body appears ONCE with (x4), while unique warnings have NO (x1)!
    dup_lines = [w for w in warn_hints if dup_body in w]
    assert len(dup_lines) == 1 and dup_lines[0].endswith('(x4)'), f'unexpected dup_lines={dup_lines}'
    assert f'"{dup_body}" (x4)' in out
    assert '(x1)' not in joined_w

    # Boilerplate Guidance: paragraph and everyday 'keep' sentences produced ZERO warnings!
    assert 'keep coordinator context clean' not in joined_w
    for plain in everyday_non_warnings:
        assert plain not in joined_w, f'false-positive warning on everyday sentence: {plain!r}'


@pytest.mark.parametrize('case', [
    'direct_rel_dir',
    'direct_dot_slash',
    'nice_wrapper',
    'multi_wrapper',
    'cd_then_dot_slash',
    'bash_c_nice_direct',
    'direct_python_shebang_import',
])
def test_direct_extensionless_shebang_scripts_and_wrappers_protect_run(tmp_path, case):
    """[Review #6327 Finding #3] Direct extensionless #! commands (D/runme, ./runme, nice -n 19 D/runme,
    env/timeout/nohup/setsid/stdbuf/exec wrappers, cd + ./runme, python #! imports) protect the run."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/shebang-target-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    other_rel = '2026/12/29/unrelated-clean-run'
    _write_old_file(env['work_data'] / other_rel / 'logits.bin')

    d_dir = env['repo'] / 'tools_d'
    d_dir.mkdir(parents=True, exist_ok=True)
    runme = d_dir / 'runme'
    runme.write_text(f'#!/bin/sh\ncat "{env["work_data"]}/{run_rel}/logits.bin"\n', encoding='utf-8')
    runme.chmod(0o755)

    if case == 'direct_rel_dir':
        jwd, cmd = str(env['repo']), 'tools_d/runme --flag'
    elif case == 'direct_dot_slash':
        jwd, cmd = str(d_dir), './runme'
    elif case == 'nice_wrapper':
        jwd, cmd = str(env['repo']), 'nice -n 19 tools_d/runme'
    elif case == 'multi_wrapper':
        jwd, cmd = str(env['repo']), 'FOO=1 env -u BAR timeout 60 nohup setsid stdbuf -oL exec tools_d/runme'
    elif case == 'cd_then_dot_slash':
        jwd, cmd = str(env['repo']), 'cd tools_d && ./runme'
    elif case == 'bash_c_nice_direct':
        jwd, cmd = str(env['repo']), 'bash -c "nice -n 19 tools_d/runme"'
    elif case == 'direct_python_shebang_import':
        (d_dir / 'helper_mod.py').write_text(f'TARGET = "{env["work_data"]}/{run_rel}/logits.bin"\n', encoding='utf-8')
        py_runme = d_dir / 'pyrunme'
        py_runme.write_text('#!/usr/bin/env python3\nimport helper_mod\nprint(helper_mod.TARGET)\n', encoding='utf-8')
        py_runme.chmod(0o755)
        jwd, cmd = str(d_dir), './pyrunme'
    else:
        raise AssertionError(case)

    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (801, ?, 'u801', 'local', ?, ?, 'running')",
        (f'shebang-{case}', jwd, cmd),
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_rel, other_rel])
    assert ec == 0
    h = rep['hosts'][0]
    cands = [c['meta']['approved_run'] for c in h['candidates']]
    assert run_rel not in cands, f'case={case} failed to block {run_rel}!'
    assert other_rel in cands, f'case={case} over-blocked {other_rel}!'


def test_direct_elf_binary_does_not_falsely_block_while_external_shebang_warns(tmp_path):
    """[Review #6327 Finding #3 safety] Huge (>1 MiB) compiled ELF binary invoked directly is NOT misread
    as a truncated script, while an external #! script outside allowed roots emits an unread warning."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/elf-safe-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    fake_bin = env['repo'] / 'target_bin'
    fake_bin.write_bytes(b'\x7fELF' + b'\x00' * (1_200_000))
    fake_bin.chmod(0o755)
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (810, 'elf-job', 'u810', 'local', ?, './target_bin --serve', 'running')",
        (str(env['repo']),),
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0
    assert [c['target'] for c in rep['hosts'][0]['candidates']] == [str(f)]
    assert rep['hosts'][0]['warnings'] == []

    ext_dir = tmp_path / 'outside_scripts'
    ext_dir.mkdir()
    ext_runme = ext_dir / 'runme'
    ext_runme.write_text('#!/bin/sh\necho hi\n', encoding='utf-8')
    ext_runme.chmod(0o755)
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (811, 'ext-shebang', 'u811', 'local', ?, ?, 'running')",
        (str(env['repo']), f'nice -n 19 {ext_runme}'),
    )
    env['conn'].commit()
    ec2, rep2 = _run_gc(env, approved_runs=[run_rel])
    assert ec2 == 0 and [c['target'] for c in rep2['hosts'][0]['candidates']] == [str(f)]
    assert any('active_job:#811(ext-shebang)' in w and 'extensionless_script' in w for w in rep2['hosts'][0]['warnings'])


def test_open_item_bare_date_prefilter_unread_notes_summary_and_mixed_case_prefilter(tmp_path, capsys):
    """[Review #6327 Nits #4, #5, #6]:
    - Nit #4: open-item text 'evidence in 2027/01/03/live2' (no work/data or /20) still scans that open folder.
    - Nit #5: >512 KiB truncated note + .yaml/.csv/.rst/.jsonl/.toml/.out/RESULT files emit 'N notes not read or cut'.
    - Nit #6: mixed-case DB mentions (MIXED-CASE-RUN, 2026/12/29/Mixed-Case-Run) fail if prefilter drops .lower()."""
    env = _make_env(tmp_path)
    conn = env['conn']
    run_rel = '2026/12/29/mixed-case-run'
    run_dir = env['work_data'] / run_rel
    _write_old_file(run_dir / 'logits.bin')

    # Nit #4: open item mentions ONLY bare '2027/01/03/live2' (NO 'work/data' and NO leading '/20').
    live_dir = env['work_data'] / '2027/01/03/live2'
    _write_old_file(live_dir / 'summary.json', json.dumps({'ref': f'work/data/{run_rel}'}).encode())
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1901, 'Live check', 'evidence in 2027/01/03/live2', 'open')")

    # Nit #5: 1 note > 512 KiB (cut) + 7 unread note-like files (.yaml, .csv, .rst, .jsonl, .toml, .out, RESULT) = 8 total.
    _write_old_file(run_dir / 'huge_note.txt', b'A' * (600 * 1024))
    for fn in ('config.yaml', 'scores.csv', 'guide.rst', 'trace.jsonl', 'meta.toml', 'job.out', 'RESULT'):
        _write_old_file(run_dir / fn, b'metadata\n')

    # Nit #6: mixed-case & uppercase DB mentions ONLY (zero lowercase 'mixed-case-run' anywhere in blob!).
    conn.execute(
        "INSERT INTO messages (subject, body, acked_at) VALUES ('CAPS', 'Do NOT remove MIXED-CASE-RUN before verification', NULL)",
    )
    conn.execute(
        "INSERT INTO items (id, title, body, status) VALUES (1902, 'Audit', 'Reviewing 2026/12/29/Mixed-Case-Run outputs', 'open')",
    )
    conn.commit()

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    out = capsys.readouterr().out
    assert ec == 0
    hints = rep['hosts'][0]['plan_hints'][run_rel]
    joined = '\n'.join(hints)

    # Nit #4 verified
    assert 'open-item file 2027/01/03/live2/summary.json:' in joined
    # Nit #5 / R5 Nit #8 verified (1 truncated + 7 unread note-like = 8, naming first 3 sorted files)
    assert '8 notes not read or cut (e.g. RESULT, config.yaml, guide.rst)' in hints
    assert '8 notes not read or cut (e.g. RESULT, config.yaml, guide.rst)' in out
    # Nit #6 verified (both warning and ordinary open-item hint matched via .lower() prefilter)
    assert any(h.startswith('WARNING:') and 'Do NOT remove MIXED-CASE-RUN before verification' in h for h in hints)
    assert any('db item #1902 (open):' in h and '2026/12/29/Mixed-Case-Run' in h for h in hints)


# ------------------------- 13. Review #6355 R5 Regression Tests (1B / 4I / 4N) -------------------------


@pytest.mark.parametrize('case', [
    'bwrap_bash',
    'bwrap_direct',
    'flock_bash',
    'flock_direct',
    'xargs_bash',
    'systemd_run_bash',
    'numactl_bash',
    'time_v_bash',
    'docker_run_bash',
    'env_S_bash',
    'setsid_w_bash',
    'background_amp_bash',
    'background_amp_direct',
    'subshell_direct',
    'bash_c_cd_and_dot_slash',
    'bash_euo_pipefail_c_cd_and_dot_slash',
    'nested_script_calls_extless',
    'venv_shebang_script',
])
def test_r5_launchers_shlex_nested_and_venv_extless_scripts_protect_run(tmp_path, case):
    """[Review #6355 Findings #1 & #4] All-words interpreter search + first-word/arg #! + shlex punctuation_chars
    + nested extensionless scripts + .venv #! scripts protect the referenced run without over-blocking."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/25/run-1225'
    _write_old_file(env['work_data'] / run_rel / 'full/logits.bin')
    other_rel = '2026/12/25/other-clean-run'
    _write_old_file(env['work_data'] / other_rel / 'full/logits.bin')

    d_dir = env['repo'] / 'D'
    d_dir.mkdir(parents=True, exist_ok=True)
    check = d_dir / 'check'
    check.write_text(
        f'#!/bin/bash\nsleep 1\ncat "{env["work_data"]}/{run_rel}/full/logits.bin"\n',
        encoding='utf-8',
    )
    check.chmod(0o755)
    runme = d_dir / 'runme'
    runme.write_text(
        f'#!/bin/sh\ncat "{env["work_data"]}/{run_rel}/full/logits.bin"\n',
        encoding='utf-8',
    )
    runme.chmod(0o755)

    jwd = str(env['repo'])
    if case == 'bwrap_bash':
        cmd = 'nice -n 19 ionice -c 3 taskset -c 24-27 bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp bash D/check'
    elif case == 'bwrap_direct':
        cmd = 'nice -n 19 ionice -c 3 taskset -c 24-27 bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp D/check'
    elif case == 'flock_bash':
        cmd = 'flock /tmp/x.lock bash D/check'
    elif case == 'flock_direct':
        cmd = 'flock /tmp/x.lock D/runme'
    elif case == 'xargs_bash':
        cmd = 'xargs -I{} bash D/check {}'
    elif case == 'systemd_run_bash':
        cmd = 'systemd-run --user --wait bash D/check'
    elif case == 'numactl_bash':
        cmd = 'numactl --cpunodebind=0 bash D/check'
    elif case == 'time_v_bash':
        cmd = 'time -v bash D/check'
    elif case == 'docker_run_bash':
        cmd = 'docker run --rm ubuntu:24.04 bash D/check'
    elif case == 'env_S_bash':
        cmd = 'env -S "bash D/check"'
    elif case == 'setsid_w_bash':
        cmd = 'setsid -w bash D/check'
    elif case == 'background_amp_bash':
        cmd = 'sleep 1 & bash D/check'
    elif case == 'background_amp_direct':
        jwd, cmd = str(d_dir), 'sleep 1 & ./runme'
    elif case == 'subshell_direct':
        jwd, cmd = str(d_dir), '(./runme)'
    elif case == 'bash_c_cd_and_dot_slash':
        cmd = 'bash -c "cd D && ./runme"'
    elif case == 'bash_euo_pipefail_c_cd_and_dot_slash':
        cmd = 'bash -euo pipefail -c "cd D && ./runme"'
    elif case == 'nested_script_calls_extless':
        outer = d_dir / 'outer.sh'
        outer.write_text('#!/bin/bash\n./runme\n', encoding='utf-8')
        outer.chmod(0o755)
        cmd = 'bash D/outer.sh'
    elif case == 'venv_shebang_script':
        venv_bin = env['repo'] / '.venv' / 'bin'
        venv_bin.mkdir(parents=True, exist_ok=True)
        vscript = venv_bin / 'eval-runner'
        vscript.write_text(f'#!/bin/sh\ncat "{env["work_data"]}/{run_rel}/full/logits.bin"\n', encoding='utf-8')
        vscript.chmod(0o755)
        cmd = '.venv/bin/eval-runner --run'
    else:
        raise AssertionError(case)

    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) VALUES (901, ?, 'u901', 'local', ?, ?, 'running')",
        (f'r5-{case}', jwd, cmd),
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_rel, other_rel])
    assert ec == 0
    h = rep['hosts'][0]
    cands = [c['meta']['approved_run'] for c in h['candidates']]
    assert run_rel not in cands, f'case={case} failed to protect {run_rel}!'
    assert other_rel in cands, f'case={case} over-blocked {other_rel}!'
    kept_reasons = [r for k in h['kept'] if k['meta']['approved_run'] == run_rel for r in k['reasons']]
    assert any(r.startswith(('active_job_script_ref:', 'active_job_script_prefix:')) for r in kept_reasons), kept_reasons


def test_r5_dynamic_cd_truncated_and_unreadable_shebang_emit_warnings_and_malformed_quotes_safe(tmp_path):
    """[Review #6355 Finding #4] cd $DIR && ./runme, truncated #! script, and unreadable #! script emit warnings
    (never silent), and malformed quotes fall back safely without crashing."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable script permissions require non-root euid')
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/warn-shebang-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    # 1. Dynamic cd $DIR && ./runme -> emits unread_running_job_script warning!
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (910, 'dyn-cd', 'u910', 'local', ?, 'cd $DIR && ./runme', 'running')",
        (str(env['repo']),),
    )
    # 2. Malformed quotes with bash D/missing -> does not crash and still warns!
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (911, 'bad-quote', 'u911', 'local', ?, 'bash -c \"unclosed && bash D/missing_script', 'running')",
        (str(env['repo']),),
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0 and [c['target'] for c in rep['hosts'][0]['candidates']] == [str(f)]
    wtext = '\n'.join(rep['hosts'][0]['warnings'])
    assert 'active_job:#910(dyn-cd)' in wtext and './runme' in wtext
    assert 'active_job:#911(bad-quote)' in wtext and 'D/missing_script' in wtext

    # 3. Truncated (>1 MiB) direct #! script inside allowed roots -> warns AND hard-blocks fail-closed!
    big_shebang = env['repo'] / 'big_runme'
    big_shebang.write_text('#!/bin/sh\n' + ('#x\n' * 400_000), encoding='utf-8')
    big_shebang.chmod(0o755)
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (912, 'big-shebang', 'u912', 'local', ?, './big_runme', 'running')",
        (str(env['repo']),),
    )
    env['conn'].commit()
    ec2, rep2 = _run_gc(env, approved_runs=[run_rel])
    assert ec2 == 0 and rep2['hosts'][0]['candidates'] == []
    assert any('active_job:#912(big-shebang)' in w and 'truncated' in w for w in rep2['hosts'][0]['warnings'])
    assert any('truncated' in r for r in rep2['hosts'][0]['kept'][0]['reasons'])

    # 4. Unreadable (chmod 000) direct #! script -> warns AND hard-blocks fail-closed!
    locked_shebang = env['repo'] / 'locked_runme'
    locked_shebang.write_text('#!/bin/sh\necho secret\n', encoding='utf-8')
    locked_shebang.chmod(0o000)
    try:
        env['conn'].execute('DELETE FROM jobs')
        env['conn'].execute(
            "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
            "VALUES (913, 'locked-shebang', 'u913', 'local', ?, './locked_runme', 'running')",
            (str(env['repo']),),
        )
        env['conn'].commit()
        ec3, rep3 = _run_gc(env, approved_runs=[run_rel])
        assert ec3 == 0 and rep3['hosts'][0]['candidates'] == []
        assert any('active_job:#913(locked-shebang)' in w and 'unreadable' in w for w in rep3['hosts'][0]['warnings'])
        assert any('active_job_script_unreadable' in r for r in rep3['hosts'][0]['kept'][0]['reasons'])
    finally:
        locked_shebang.chmod(0o755)


@pytest.mark.parametrize('flip_on_pause', [1, 2])
def test_r5_proc_becoming_readable_during_settle_pause_rereads_fd_and_maps(tmp_path, monkeypatch, flip_on_pause):
    """[Review #6355 Findings #2 & #9] A process whose /proc/<pid>/fd transitions from EACCES to readable
    during settle pause #1 or #2 MUST have its fd and maps re-read — protecting any open target file!
    If maps remains EACCES after fd opens, it MUST still fail closed as unknown."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/settle-reread-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / f'settle_plan_{flip_on_pause}.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    assert _ACTIVE_FAKE_PROC is not None
    pdir = _make_fake_proc_entry(
        _ACTIVE_FAKE_PROC, 410010 + flip_on_pause, comm='reader_proc', cmdline=b'reader_proc\x00', unreadable=False,
    )
    os.symlink(f, pdir / 'fd' / '3')

    try:
        # 1. Process starts unreadable, becomes readable on pause `flip_on_pause` -> MUST detect open file & protect!
        os.chmod(pdir / 'fd', 0o000)
        os.chmod(pdir / 'environ', 0o000)
        in_classify = [False]
        real_classify = agent._classify_unreadable_proc

        def _wrapped_classify(*args, **kwargs):
            in_classify[0] = True
            try:
                return real_classify(*args, **kwargs)
            finally:
                in_classify[0] = False

        real_sleep = agent.time.sleep
        sleep_calls = 0

        def _become_readable(secs: float) -> None:
            nonlocal sleep_calls
            if not in_classify[0]:
                real_sleep(secs)
                return
            sleep_calls += 1
            if sleep_calls == flip_on_pause:
                os.chmod(pdir / 'fd', 0o700)
                os.chmod(pdir / 'environ', 0o600)

        monkeypatch.setattr(agent, '_classify_unreadable_proc', _wrapped_classify)
        monkeypatch.setattr(agent.time, 'sleep', _become_readable)
        ec_p, rep_p = _run_gc(env, approved_runs=[run_rel])
        assert ec_p == 0 and rep_p['hosts'][0]['candidates'] == []
        assert sleep_calls == flip_on_pause
        assert any(f'in_use_by_process:pid={410010 + flip_on_pause}' in r for r in rep_p['hosts'][0]['kept'][0]['reasons'])

        # Same on apply: MUST NOT delete logits.bin while open!
        os.chmod(pdir / 'fd', 0o000)
        os.chmod(pdir / 'environ', 0o000)
        sleep_calls = 0
        ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
        assert ec_a == 0 and f.exists() and rep_a['hosts'][0]['removed'] == []
        assert sleep_calls == flip_on_pause
        assert any(
            f'rechecked:in_use_by_process:pid={410010 + flip_on_pause}' in r
            for k in rep_a['hosts'][0]['kept'] for r in k['reasons']
        )

        # 2. If fd becomes readable (without target) while maps stays EACCES -> MUST fail closed as unknown!
        os.chmod(pdir / 'fd', 0o700)
        os.unlink(pdir / 'fd' / '3')
        os.chmod(pdir / 'fd', 0o000)
        os.chmod(pdir / 'maps', 0o000)
        os.chmod(pdir / 'environ', 0o000)
        sleep_calls = 0
        ec_u, rep_u = _run_gc(env, approved_runs=[run_rel])
        assert ec_u == 0 and rep_u['hosts'][0]['candidates'] == []
        assert any(f'unreadable_user_procs:{410010 + flip_on_pause}:reader_proc' in r for r in rep_u['hosts'][0]['kept'][0]['reasons'])
    finally:
        for child, mode in ((pdir / 'fd', 0o700), (pdir / 'maps', 0o600), (pdir / 'environ', 0o600)):
            try:
                os.chmod(child, mode)
            except OSError:
                pass


def test_r5_bind_mount_dev_ino_matching_in_fd_maps_and_map_files(tmp_path):
    """[Review #6355 Finding #3a] Files opened/mapped under another mount-namespace path (e.g. bwrap --ro-bind
    work/data /mnt) are detected via (st_dev, st_ino) in /proc/<pid>/fd/*, maps, and map_files/*."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/bwrap-ino-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    f_st = os.lstat(f)
    plan_file = tmp_path / 'bwrap_ino_plan.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    # Create a hardlink outside work_data so stat() yields identical (st_dev, st_ino) with a non-work_data path!
    mnt_alias = tmp_path / 'fake_mnt_ns' / 'logits.bin'
    mnt_alias.parent.mkdir(parents=True, exist_ok=True)
    os.link(f, mnt_alias)
    assert _ACTIVE_FAKE_PROC is not None

    # 1. /proc/<pid>/fd/3 pointing to mnt_alias (path outside work/data, same dev/ino) -> protects in plan & pre-unlink!
    pdir = _make_fake_proc_entry(_ACTIVE_FAKE_PROC, 420001, comm='bwrap_child', cmdline=b'python3\x00')
    os.symlink(mnt_alias, pdir / 'fd' / '3')
    ec1, rep1 = _run_gc(env, approved_runs=[run_rel])
    assert ec1 == 0 and rep1['hosts'][0]['candidates'] == []
    assert any('in_use_by_process:pid=420001' in r for r in rep1['hosts'][0]['kept'][0]['reasons'])
    # Also verify pre-unlink check catches it directly!
    pre_hit = agent._check_keep_and_proc_pre_unlink(
        f, env['work_data'] / run_rel, env['work_data'], env['caches'],
        expected_dev_ino=(f_st.st_dev, f_st.st_ino),
    )
    assert pre_hit == 'in_use_by_process:pid=420001'

    # 2. fd closed, only /proc/<pid>/maps has (dev, ino) at /mnt/logits.bin -> STILL protects!
    os.unlink(pdir / 'fd' / '3')
    dev_hex = f'{os.major(f_st.st_dev):02x}:{os.minor(f_st.st_dev):02x}'
    (pdir / 'maps').write_text(
        f'7f0000000000-7f0000001000 r--s 00000000 {dev_hex} {f_st.st_ino}                  /mnt/logits.bin\n',
        encoding='utf-8',
    )
    ec2, rep2 = _run_gc(env, approved_runs=[run_rel])
    assert ec2 == 0 and rep2['hosts'][0]['candidates'] == []
    assert any('in_use_by_process:pid=420001' in r for r in rep2['hosts'][0]['kept'][0]['reasons'])

    # 3. fd and maps empty, only /proc/<pid>/map_files/* matches (st_dev, st_ino) -> STILL protects!
    (pdir / 'maps').write_bytes(b'')
    mf_dir = pdir / 'map_files'
    mf_dir.mkdir(exist_ok=True)
    os.symlink(mnt_alias, mf_dir / '7f0000000000-7f0000001000')
    ec3, rep3 = _run_gc(env, approved_runs=[run_rel])
    assert ec3 == 0 and rep3['hosts'][0]['candidates'] == []
    assert any('in_use_by_process:pid=420001' in r for r in rep3['hosts'][0]['kept'][0]['reasons'])


def test_r5_zombie_main_thread_with_live_sibling_thread_protects_open_file(tmp_path, monkeypatch):
    """[Review #6355 Finding #3b] When the main thread exits (State: Z, cwd ENOENT, fd EACCES) while a sibling
    thread in /proc/<pid>/task/<tid> is still alive holding logits.bin open, it MUST protect the file (or fail
    closed if the sibling thread is unreadable), while a true all-Z zombie clears cleanly."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/zombie-leader-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    assert _ACTIVE_FAKE_PROC is not None
    monkeypatch.setattr(agent.time, 'sleep', lambda _s: None)

    pid = 430001
    pdir = _make_fake_proc_entry(_ACTIVE_FAKE_PROC, pid, comm='mt_reader', cmdline=b'mt_reader\x00', state='Z')
    # Reproduce exact Linux kernel state when main thread calls pthread_exit():
    # /proc/<pid>/{cwd,root,exe} vanish (ENOENT) and /proc/<pid>/{fd,environ} return EACCES.
    for lnk in ('cwd', 'root', 'exe'):
        (pdir / lnk).unlink()
    os.chmod(pdir / 'fd', 0o000)
    os.chmod(pdir / 'environ', 0o000)

    # Create /proc/<pid>/task/<pid> (Z) and live sibling /proc/<pid>/task/<tid> (S) holding f open!
    task_leader = _make_fake_proc_entry(pdir / 'task', pid, comm='mt_reader', cmdline=b'mt_reader\x00', state='Z')
    task_worker = _make_fake_proc_entry(pdir / 'task', pid + 1, comm='mt_reader', cmdline=b'mt_reader\x00', state='S')
    os.symlink(f, task_worker / 'fd' / '3')

    try:
        # 1. Live sibling thread with open fd -> protects in full plan scan AND pre-unlink fd_only scan!
        ec1, rep1 = _run_gc(env, approved_runs=[run_rel])
        assert ec1 == 0 and rep1['hosts'][0]['candidates'] == []
        assert any(f'in_use_by_process:pid={pid}' in r for r in rep1['hosts'][0]['kept'][0]['reasons'])
        pre_hit = agent._check_keep_and_proc_pre_unlink(f, env['work_data'] / run_rel, env['work_data'], env['caches'])
        assert pre_hit == f'in_use_by_process:pid={pid}'

        # 2. Live sibling thread whose fd is ALSO EACCES -> MUST NOT count State: Z as gone; fails closed!
        os.chmod(task_worker / 'fd', 0o000)
        os.chmod(task_worker / 'environ', 0o000)
        ec2, rep2 = _run_gc(env, approved_runs=[run_rel])
        assert ec2 == 0 and rep2['hosts'][0]['candidates'] == []
        assert any(f'unreadable_user_procs:{pid}:mt_reader' in r for r in rep2['hosts'][0]['kept'][0]['reasons'])

        # 3. Once ALL threads in task/* are State: Z (true zombie) -> clears cleanly!
        my_uid = os.getuid()
        (task_worker / 'status').write_text(
            f'Name:\tmt_reader\nState:\tZ (zombie)\nPPid:\t1\nUid:\t{my_uid}\t{my_uid}\t{my_uid}\t{my_uid}\nCapPrm:\t0000000000000000\n',
            encoding='utf-8',
        )
        (task_worker / 'stat').write_text(
            f'{pid + 1} (mt_reader) Z 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100\n', encoding='utf-8',
        )
        ec3, rep3 = _run_gc(env, approved_runs=[run_rel])
        assert ec3 == 0 and [c['target'] for c in rep3['hosts'][0]['candidates']] == [str(f)]
        assert task_leader.exists()
    finally:
        for child, mode in (
            (pdir / 'fd', 0o700), (pdir / 'environ', 0o600),
            (task_worker / 'fd', 0o700), (task_worker / 'environ', 0o600),
        ):
            try:
                os.chmod(child, mode)
            except OSError:
                pass


def test_r5_warning_keep_window_new_verbs_and_exact_guidance_sentence_strip(tmp_path, capsys):
    """[Review #6355 Findings #5 & #6]
    - Finding #5: keep + up to 4 words + artifact nouns/run name, '<run>: keep.', discard, drop, overwrite, preserved.
    - Finding #6: stripping ONLY the fixed PeerSwarm Guidance: sentence preserves warnings in the same paragraph."""
    env = _make_env(tmp_path)
    conn = env['conn']
    run_rel = '2026/12/29/glm54-1211'
    plain_rel = '2026/12/29/plain-alpha-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    _write_old_file(env['work_data'] / plain_rel / 'logits.bin')

    must_warn = [
        'Keep the GLM logits from glm54-1211 for final parity check across all layers and windows ' + ('x' * 90),
        'Keep the 16-bit rows of glm54-1211 until next release verification finishes cleanly ' + ('y' * 90),
        'Keep both golden folders under glm54-1211 before any cleanup pass runs',
        'Please note: keep all logits for glm54-1211',
        'glm54-1211: keep.',
        'Do not discard glm54-1211 before audit signoff',
        'We must not drop glm54-1211 during storage cleanup',
        'Do not overwrite glm54-1211 outputs on disk',
        'glm54-1211 outputs must be preserved for regression tracking',
    ]
    for idx, body in enumerate(must_warn):
        conn.execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-30T00:00:00Z')",
            (f'r5-w-{idx}', body),
        )

    # Also test matched run name WITHOUT digits within 4 words of 'keep' and '<run>: keep'!
    plain_warns = [
        'Keep the special archived plain-alpha-run on disk',
        'plain-alpha-run: keep.',
    ]
    for idx, body in enumerate(plain_warns):
        conn.execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-30T00:00:00Z')",
            (f'r5-p-{idx}', body),
        )

    # Finding #6: warning on the NEXT LINE of the SAME paragraph as the fixed Guidance: sentence!
    guidance_sentence = (
        'Guidance: Prioritize ahead of new feature work. Delegate the core diff audit to a fresh '
        'read-only subagent (choose fast/standard/premium at your discretion; standard suggested) '
        'to keep coordinator context clean; inspect code directly as needed when synthesizing findings.'
    )
    same_para_warn = 'Do NOT delete glm54-1211 — operator pinned it for parity.'
    conn.execute(
        "INSERT INTO messages (subject, body, acked_at) VALUES ('same-para', ?, '2026-12-30T00:00:00Z')",
        (f'{guidance_sentence}\n{same_para_warn}',),
    )
    # Pure boilerplate Guidance: paragraph still yields ZERO warnings.
    conn.execute(
        "INSERT INTO messages (subject, body, acked_at) VALUES ('pure-guidance', ?, '2026-12-30T00:00:00Z')",
        (f'Review request for glm54-1211.\n\n{guidance_sentence}',),
    )
    conn.commit()

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel, plain_rel])
    out = capsys.readouterr().out
    assert ec == 0

    w_glm = [h for h in rep['hosts'][0]['plan_hints'][run_rel] if h.startswith('WARNING:')]
    joined_glm = '\n'.join(w_glm)
    for body in must_warn:
        assert body in joined_glm, f'missed Finding #5 warning in full: {body!r}'
        assert body in out
    assert same_para_warn in joined_glm, f'Guidance: strip dropped same-paragraph warning! hints={w_glm}'
    assert 'keep coordinator context clean' not in joined_glm

    w_plain = [h for h in rep['hosts'][0]['plan_hints'][plain_rel] if h.startswith('WARNING:')]
    joined_plain = '\n'.join(w_plain)
    for body in plain_warns:
        assert body in joined_plain, f'missed non-digit run-name keep warning: {body!r}'


def test_r5_notable_internal_symlinks_reported_as_hints(tmp_path, capsys):
    """[Review #6355 Finding #7] Internal symlinks named hf, gt, best, final, or pinned do not block
    deletion and are surfaced as informational plan hints (while latest stays quiet)."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/symlink-hints-run'
    run_dir = env['work_data'] / run_rel
    f = _write_old_file(run_dir / 'full/logits.bin')
    os.symlink('full', run_dir / 'hf')
    os.symlink('full', run_dir / 'gt')
    os.symlink('full/logits.bin', run_dir / 'best')
    os.symlink('full', run_dir / 'final')
    (run_dir / 'sub').mkdir(parents=True, exist_ok=True)
    os.symlink('../full/logits.bin', run_dir / 'sub/pinned')
    os.symlink('full', run_dir / 'latest')

    capsys.readouterr()
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    out = capsys.readouterr().out
    assert ec == 0
    assert [c['target'] for c in rep['hosts'][0]['candidates']] == [str(f)]
    hints = rep['hosts'][0]['plan_hints'][run_rel]
    expected_hint = (
        'notable symlink(s) in run: '
        'best -> full/logits.bin, final -> full, gt -> full, hf -> full, sub/pinned -> ../full/logits.bin'
    )
    assert expected_hint in hints, f'got hints={hints}'
    assert expected_hint in out
    assert 'latest ->' not in '\n'.join(hints)


def test_r5_real_host_proc_smoke_scan_detects_open_direct_and_alias_inodes(tmp_path):
    """[Review #6355 Finding #9] Lightweight read-only smoke test over real host /proc proving
    _scan_processes_detailed detects a live child process's open file both by path AND by (st_dev, st_ino)
    across an alternate path outside work_data (without failing on unrelated host PIDs)."""
    if not Path('/proc').is_dir():
        pytest.skip('/proc not available on this platform')
    wd = tmp_path / 'work_data'
    f_direct = _write_old_file(wd / '2026/12/29/real-proc-run/direct_logits.bin')
    f_alias_tgt = _write_old_file(wd / '2026/12/29/real-proc-run/alias_logits.bin')
    outside_alias = tmp_path / 'other_mount_alias' / 'mounted_logits.bin'
    outside_alias.parent.mkdir(parents=True, exist_ok=True)
    os.link(f_alias_tgt, outside_alias)

    st_direct = os.lstat(f_direct)
    st_alias = os.lstat(f_alias_tgt)
    t_inodes = {
        (st_direct.st_dev, st_direct.st_ino): [f_direct],
        (st_alias.st_dev, st_alias.st_ino): [f_alias_tgt],
    }

    child = subprocess.Popen(
        [
            sys.executable, '-c',
            'import sys, time; '
            'f1 = open(sys.argv[1], "rb"); '
            'f2 = open(sys.argv[2], "rb"); '
            'print("READY", flush=True); '
            'time.sleep(30)',
            str(f_direct), str(outside_alias),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == 'READY'
        found, _partial, unknown = _REAL_SCAN_PROCESSES_DETAILED(
            wd, ignore_self_pid=True, proc_root=Path('/proc'), fd_only=True, target_inodes=t_inodes,
        )
        assert f_direct in found and child.pid in found[f_direct], f'missed direct open file in real /proc: {found}'
        assert f_alias_tgt in found and child.pid in found[f_alias_tgt], f'missed alias dev/ino open file in real /proc: {found}'
        assert child.pid not in {u['pid'] for u in unknown}
    finally:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)

    found_after, _, _ = _REAL_SCAN_PROCESSES_DETAILED(
        wd, ignore_self_pid=True, proc_root=Path('/proc'), fd_only=True, target_inodes=t_inodes,
    )
    assert f_direct not in found_after and f_alias_tgt not in found_after

    # Bonus: if bwrap is available and permitted, verify a real bwrap --ro-bind child mmap+close(fd)!
    bwrap_bin = agent.shutil.which('bwrap')
    if bwrap_bin:
        probe = subprocess.run(
            [bwrap_bin, '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc', '--', 'true'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        if probe.returncode == 0:
            bw = subprocess.Popen(
                [
                    bwrap_bin, '--ro-bind', '/', '/', '--dev', '/dev', '--proc', '/proc',
                    '--ro-bind', str(f_direct.parent), '/mnt',
                    '--', sys.executable, '-c',
                    'import mmap, time; f=open("/mnt/direct_logits.bin","rb"); '
                    'm=mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); f.close(); '
                    'print("READY", flush=True); time.sleep(30)',
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            try:
                assert bw.stdout is not None and bw.stdout.readline().strip() == 'READY'
                found_bw, _, _ = _REAL_SCAN_PROCESSES_DETAILED(
                    wd, ignore_self_pid=True, proc_root=Path('/proc'), fd_only=True, target_inodes=t_inodes,
                )
                assert f_direct in found_bw and found_bw[f_direct], f'missed real bwrap mmap in /proc: {found_bw}'
            finally:
                bw.terminate()
                try:
                    bw.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    bw.kill()
                    bw.wait(timeout=5)


# ------------------------- 14. Review #6371 R6 Regression Tests (2I + Nits #4/#5) -------------------------


@pytest.mark.parametrize('case', [
    'cd_blank_line',
    'cd_semi_newline',
    'cd_and_newline',
    'two_comments_apostrophe',
    'inline_comments_apostrophe',
    'two_heredocs_apostrophe',
    'bash_c_multiline_cd_heredoc',
])
def test_r6_multiline_cd_coalesced_ops_comments_and_heredocs_protect_run(tmp_path, case):
    """[Review #6371 Finding #1] Coalesced separators (\\n\\n, ;\\n, &&\\n), comment apostrophes,
    and heredoc apostrophes must never hide subsequent commands such as `bash D/check`."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/25/r6-multiline-run'
    _write_old_file(env['work_data'] / run_rel / 'full/logits.bin')
    other_rel = '2026/12/25/r6-other-clean-run'
    _write_old_file(env['work_data'] / other_rel / 'full/logits.bin')

    payload = f'cat "{env["work_data"]}/{run_rel}/full/logits.bin"\n'
    for base in (env['repo'], env['repo'] / 'sub'):
        d_dir = base / 'D'
        d_dir.mkdir(parents=True, exist_ok=True)
        # Intentionally omit '#!' so ONLY the interpreter splitter catches `bash D/check`.
        (d_dir / 'check').write_text(payload, encoding='utf-8')

    if case == 'cd_blank_line':
        cmd = 'cd sub\n\nbash D/check'
    elif case == 'cd_semi_newline':
        cmd = 'cd sub;\nbash D/check'
    elif case == 'cd_and_newline':
        cmd = 'cd sub &&\nbash D/check'
    elif case == 'two_comments_apostrophe':
        cmd = "# don't stop\nbash D/check\n# it's done"
    elif case == 'inline_comments_apostrophe':
        cmd = "echo start # don't stop\nbash D/check\necho end # it's done"
    elif case == 'two_heredocs_apostrophe':
        cmd = "cat <<EOF\ndon't\nEOF\nbash D/check\ncat <<EOF\nit's\nEOF"
    elif case == 'bash_c_multiline_cd_heredoc':
        cmd = 'bash -c "cd sub\n\ncat <<EOF\ndon\'t\nEOF\nbash D/check\ncat <<EOF\nit\'s\nEOF"'
    else:
        raise AssertionError(case)

    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (950, ?, 'u950', 'local', ?, ?, 'running')",
        (f'r6-{case}', str(env['repo']), cmd),
    )
    env['conn'].commit()
    ec, rep = _run_gc(env, approved_runs=[run_rel, other_rel])
    assert ec == 0
    h = rep['hosts'][0]
    cands = [c['meta']['approved_run'] for c in h['candidates']]
    assert run_rel not in cands, f'case={case} failed to protect {run_rel}!'
    assert other_rel in cands, f'case={case} over-blocked {other_rel}!'
    kept_reasons = [r for k in h['kept'] if k['meta']['approved_run'] == run_rel for r in k['reasons']]
    assert any(r.startswith(('active_job_script_ref:', 'active_job_script_prefix:')) for r in kept_reasons), kept_reasons


def test_r6_scan_limits_emit_explicit_scan_limit_reached_warning(tmp_path):
    """[Review #6371 Finding #2] Hitting any of the 3 extensionless scan limits (>32 scripts,
    >2 nested script call hops, nested `bash -c` > depth limit) MUST emit an explicit
    'scan limit reached' warning via unread_running_job_script instead of stopping silently."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/25/r6-limits-run'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    d_dir = env['repo'] / 'D'
    d_dir.mkdir(parents=True, exist_ok=True)
    (d_dir / 'data_blob').write_text('not a script\n', encoding='utf-8')
    target_cmd = f'cat "{env["work_data"]}/{run_rel}/logits.bin"\n'

    # 1. >32 extensionless scripts: exact 32 (+ non-shebang file arg) stays quiet; 35 emits scan limit reached!
    for i in range(1, 36):
        (d_dir / f's{i}').write_text(target_cmd if i == 35 else f'echo {i}\n', encoding='utf-8')
    cmd_32 = '; '.join(f'bash D/s{i}' for i in range(1, 33)) + '; cat D/data_blob'
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (951, 'eq32', 'u951', 'local', ?, ?, 'running')",
        (str(env['repo']), cmd_32),
    )
    env['conn'].commit()
    ec_32, rep_32 = _run_gc(env, approved_runs=[run_rel])
    assert ec_32 == 0 and not any('scan limit reached' in w for w in rep_32['hosts'][0]['warnings'])

    cmd_35 = '; '.join(f'bash D/s{i}' for i in range(1, 36))
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (952, 'gt32', 'u952', 'local', ?, ?, 'running')",
        (str(env['repo']), cmd_35),
    )
    env['conn'].commit()
    ec_35, rep_35 = _run_gc(env, approved_runs=[run_rel])
    assert ec_35 == 0
    assert any(
        'unread_running_job_script:active_job:#952(gt32)' in w and 'scan limit reached' in w and 'D/s33' in w
        for w in rep_35['hosts'][0]['warnings']
    ), rep_35['hosts'][0]['warnings']

    # 2. >2 nested script call hops: 2 hops (c1->c2->c3) protects with no limit warning; 3 hops (c1->c2->c3->c4) warns!
    (d_dir / 'c1').write_text('#!/bin/bash\nbash D/c2\n', encoding='utf-8')
    (d_dir / 'c2').write_text('#!/bin/bash\nbash D/c3\n', encoding='utf-8')
    (d_dir / 'c3').write_text('#!/bin/bash\n' + target_cmd, encoding='utf-8')
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (953, 'eq2hops', 'u953', 'local', ?, 'bash D/c1', 'running')",
        (str(env['repo']),),
    )
    env['conn'].commit()
    ec_h2, rep_h2 = _run_gc(env, approved_runs=[run_rel])
    assert ec_h2 == 0 and rep_h2['hosts'][0]['candidates'] == []
    assert not any('scan limit reached' in w for w in rep_h2['hosts'][0]['warnings'])

    (d_dir / 'c3').write_text('#!/bin/bash\nbash D/c4\n', encoding='utf-8')
    (d_dir / 'c4').write_text('#!/bin/bash\n' + target_cmd, encoding='utf-8')
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (954, 'gt2hops', 'u954', 'local', ?, 'bash D/c1', 'running')",
        (str(env['repo']),),
    )
    env['conn'].commit()
    ec_h3, rep_h3 = _run_gc(env, approved_runs=[run_rel])
    assert ec_h3 == 0
    assert any(
        'unread_running_job_script:active_job:#954(gt2hops)' in w and 'scan limit reached' in w and 'D/c4' in w
        for w in rep_h3['hosts'][0]['warnings']
    ), rep_h3['hosts'][0]['warnings']

    # 3. Nested `bash -c`: 3 levels scans cleanly; 4 levels and 5 levels emit scan limit reached!
    (d_dir / 'deep').write_text(target_cmd, encoding='utf-8')

    def _nest_bash_c(levels: int) -> str:
        c = 'bash D/deep'
        for _ in range(levels):
            c = f'bash -c {shlex.quote(c)}'
        return c

    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (955, 'nest3', 'u955', 'local', ?, ?, 'running')",
        (str(env['repo']), _nest_bash_c(3)),
    )
    env['conn'].commit()
    ec_n3, rep_n3 = _run_gc(env, approved_runs=[run_rel])
    assert ec_n3 == 0 and rep_n3['hosts'][0]['candidates'] == []
    assert not any('scan limit reached' in w for w in rep_n3['hosts'][0]['warnings'])

    for jid, levels in ((956, 4), (957, 5)):
        env['conn'].execute('DELETE FROM jobs')
        env['conn'].execute(
            "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
            "VALUES (?, ?, ?, 'local', ?, ?, 'running')",
            (jid, f'nest{levels}', f'u{jid}', str(env['repo']), _nest_bash_c(levels)),
        )
        env['conn'].commit()
        ec_n, rep_n = _run_gc(env, approved_runs=[run_rel])
        assert ec_n == 0
        assert any(
            f'unread_running_job_script:active_job:#{jid}(nest{levels})' in w and 'scan limit reached' in w
            for w in rep_n['hosts'][0]['warnings']
        ), rep_n['hosts'][0]['warnings']


def test_r6_heredoc_colon_image_and_mutation_coverage_nits(tmp_path):
    """[Review #6371 Nits #4 & #5]
    - Nit #4: `<<` heredoc operator and colon image names (`ghcr.io/...:v10.0.0`) never false-warn as unread scripts.
    - Nit #5a: `bwrap ... bash D/check` with NO `#!` in `check` still protects (proves all-words interpreter scan).
    - Nit #5b: btrfs `major==0` maps device mismatch (`00:32` vs `0:53`) matches even when `map_files` is unreadable.
    - Nit #5c: 'Keep the 16-bit evaluation rows' (3-word & 4-word gaps) matches as a priority WARNING."""
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/glm54-1211'
    f = _write_old_file(env['work_data'] / run_rel / 'full/logits.bin')
    d_dir = env['repo'] / 'D'
    d_dir.mkdir(parents=True, exist_ok=True)
    # Nit #5a: NO '#!' header in noshebang!
    (d_dir / 'noshebang').write_text(f'cat "{env["work_data"]}/{run_rel}/full/logits.bin"\n', encoding='utf-8')

    # Nit #4: `bash <<EOF` and `docker run -w . ghcr.io/org/img:v10.0.0` produce ZERO unread-script warnings!
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (960, 'heredoc-img', 'u960', 'local', ?, ?, 'running')",
        (str(env['repo']), "bash <<'EOF'\necho ok\nEOF\ndocker run --rm -w . ghcr.io/org/img:v10.0.0 true"),
    )
    # Nit #5c: 3-word and 4-word gaps between 'Keep' and 'rows'
    gap3 = 'Keep the 16-bit evaluation rows of glm54-1211 until parity checks complete.'
    gap4 = 'Keep all the 16-bit evaluation rows of glm54-1211 on raptor.'
    for idx, body in enumerate((gap3, gap4)):
        env['conn'].execute(
            "INSERT INTO messages (subject, body, acked_at) VALUES (?, ?, '2026-12-30T00:00:00Z')",
            (f'r6-gap-{idx}', body),
        )
    env['conn'].commit()
    ec1, rep1 = _run_gc(env, approved_runs=[run_rel])
    assert ec1 == 0 and [c['target'] for c in rep1['hosts'][0]['candidates']] == [str(f)]
    assert not any(w.startswith('unread_running_job_script:') for w in rep1['hosts'][0]['warnings']), rep1['hosts'][0]['warnings']
    joined_w = '\n'.join(h for h in rep1['hosts'][0]['plan_hints'][run_rel] if h.startswith('WARNING:'))
    assert gap3 in joined_w and gap4 in joined_w

    # Nit #5a: `bwrap ... bash D/noshebang` (no '#!') protects run_rel with zero warnings!
    env['conn'].execute('DELETE FROM jobs')
    env['conn'].execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, status) "
        "VALUES (961, 'bwrap-noshebang', 'u961', 'local', ?, ?, 'running')",
        (str(env['repo']), 'bwrap --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp bash D/noshebang'),
    )
    env['conn'].commit()
    ec2, rep2 = _run_gc(env, approved_runs=[run_rel])
    assert ec2 == 0 and rep2['hosts'][0]['candidates'] == []
    assert any(r.startswith(('active_job_script_ref:', 'active_job_script_prefix:')) for r in rep2['hosts'][0]['kept'][0]['reasons'])

    # Nit #5b: btrfs major==0 maps device mismatch (stat 0:53 vs maps 00:32 == 0:50) with map_files unreadable!
    assert _ACTIVE_FAKE_PROC is not None
    f_st = os.lstat(f)
    pdir = _make_fake_proc_entry(_ACTIVE_FAKE_PROC, 440001, comm='btrfs_mmap', cmdline=b'python3\x00')
    (pdir / 'maps').write_text(
        f'7f0000000000-7f0000001000 r--s 00000000 00:32 {f_st.st_ino}                  /mnt/logits.bin\n',
        encoding='utf-8',
    )
    mf_dir = pdir / 'map_files'
    mf_dir.mkdir(exist_ok=True)
    os.chmod(mf_dir, 0o000)
    try:
        found_btrfs, _, _ = _REAL_SCAN_PROCESSES_DETAILED(
            env['work_data'], proc_root=_ACTIVE_FAKE_PROC, fd_only=True,
            target_inodes={(os.makedev(0, 53), f_st.st_ino): [f]},
        )
        assert f in found_btrfs and 440001 in found_btrfs[f], f'missed btrfs major==0 maps match: {found_btrfs}'
        # Non-zero major mismatch (8:1 vs 08:02) must NOT match!
        (pdir / 'maps').write_text(
            f'7f0000000000-7f0000001000 r--s 00000000 08:02 {f_st.st_ino}                  /mnt/logits.bin\n',
            encoding='utf-8',
        )
        found_other_dev, _, _ = _REAL_SCAN_PROCESSES_DETAILED(
            env['work_data'], proc_root=_ACTIVE_FAKE_PROC, fd_only=True,
            target_inodes={(os.makedev(8, 1), f_st.st_ino): [f]},
        )
        assert f not in found_other_dev, f'non-zero major mismatch falsely matched: {found_other_dev}'
    finally:
        os.chmod(mf_dir, 0o700)
