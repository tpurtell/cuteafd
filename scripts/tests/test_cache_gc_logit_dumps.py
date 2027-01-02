"""Comprehensive fail-closed tests for explicit owner-approved --class logit-dumps (#1777 Part A PR 2)."""
from __future__ import annotations

import datetime as dt
import errno
import fcntl
import gc
import json
import os
from pathlib import Path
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

_CLI_PATH = _REPO_ROOT / 'scripts/dev/cache-gc'
_OPEN_CONNS: list[sqlite3.Connection] = []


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
    logit = _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    for cls in ('scraps', 'build-caches', 'docker', 'all'):
        ec, rep = _run_gc(env, cleanup_class=cls, approved_runs=None, older_than_hours=24.0)
        assert ec == 0, f'class={cls} failed: {rep}'
        targets = [c.get('target') for h in rep['hosts'] for c in h.get('candidates', ())]
        assert str(logit) not in targets, f'class={cls} unexpectedly touched logit dump'

    proc = subprocess.run(
        [sys.executable, str(_CLI_PATH), '--days', '1', '--dry-run', '--no-docker-prune',
         '--no-placement-prune', '--root', str(env['caches'])],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0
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
        capture_output=True, text=True, timeout=30,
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
            capture_output=True, text=True, timeout=30,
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

    # Approval item #1777 mentions the run + "KEEP" -> ignored completely!
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1777, 'GC', 'Approve delete glm54-1211/publish/v2/full (live DB/KEEP/job)', 'open')")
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
    # Approval item #1777 itself was suppressed from hints!
    assert 'item #1777' not in hints and 'comment on #1777' not in hints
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
        ec, rep = _run_gc(env, approved_runs=[run_rel])
        assert ec == 0 and rep['hosts'][0]['candidates'] == []
        assert any(r.startswith('in_use_by_process:pid=') for r in rep['hosts'][0]['kept'][0]['reasons'])
    finally:
        holder.terminate()
        holder.wait(timeout=5)
