"""Comprehensive fail-closed tests for explicit owner-approved --class logit-dumps (#1777 Part A PR 2)."""
from __future__ import annotations

import datetime as dt
import errno
import fcntl
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPTS_LIB = str(_REPO_ROOT / 'scripts/lib')
if _SCRIPTS_LIB not in sys.path:
    sys.path.insert(0, _SCRIPTS_LIB)

import cache_gc_host_agent as agent  # noqa: E402
import cache_gc_multihost as mh  # noqa: E402

_CLI_PATH = _REPO_ROOT / 'scripts/dev/cache-gc'


def _create_full_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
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


def _make_fake_docker(bin_dir: Path) -> str:
    bin_dir.mkdir(parents=True, exist_ok=True)
    docker = bin_dir / 'docker'
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if args[:1] == ['ps']:\n"
        "    sys.exit(0)\n"
        "if args[:1] == ['images'] or args[:2] == ['image', 'ls']:\n"
        "    sys.exit(0)\n"
        "if args[:2] == ['system', 'df']:\n"
        "    sys.exit(0)\n"
        "print('[]')\n",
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
    # Use a future reference "now" (+120h) so files created now satisfy both mtime and ctime >= 72h.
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
    defaults = {
        'cache_root': env['caches'],
        'config_path': env['config'],
        'hosts_spec': 'raptor',
        'peerswarm_db': env['db'],
        'now_utc': env['now_dt'],
        'cleanup_class': 'logit-dumps',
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
    defaults.update(kwargs)
    return mh.run_multihost_gc(**defaults)


# ------------------------- 1. Opt-in Isolation & CLI / Approved-Run Validation -------------------------


def test_opt_in_isolation_other_classes_never_touch_logit_dumps(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/ling1391-fp8/scoring-42176'
    logit = _write_old_file(env['work_data'] / run_rel / 'logits.bin')

    for cls in ('scraps', 'build-caches', 'docker', 'all'):
        ec, rep = _run_gc(env, cleanup_class=cls, approved_runs=None, older_than_hours=24.0)
        assert ec == 0, f'class={cls} failed: {rep}'
        targets = [c.get('target') for h in rep['hosts'] for c in h.get('candidates', ())]
        assert str(logit) not in targets, f'class={cls} unexpectedly touched logit dump'

    # Legacy single-host cron mode (--days 1) never touches work/data logit dumps either.
    proc = subprocess.run(
        [sys.executable, str(_CLI_PATH), '--days', '1', '--dry-run', '--no-docker-prune',
         '--no-placement-prune', '--root', str(env['caches'])],
        capture_output=True, text=True, timeout=30,
    )
    assert proc.returncode == 0
    assert logit.exists()


def test_approved_runs_validation_and_cli_requirements(tmp_path):
    env = _make_env(tmp_path)
    # Missing approved runs fails cleanly.
    with pytest.raises(mh.ConfigError, match='--approved-run'):
        _run_gc(env, approved_runs=None)
    with pytest.raises(mh.ConfigError, match='--approved-run'):
        _run_gc(env, approved_runs=[])

    # Approved runs rejected for non-logit-dumps classes.
    with pytest.raises(mh.ConfigError, match='require --class logit-dumps'):
        _run_gc(env, cleanup_class='scraps', approved_runs=['2026/12/29/run-a'])

    # Invalid/traversal/absolute/broad paths rejected.
    bad_paths = [
        '', '   ', '/abs/path', '../escape', '2026/12/29/../escape',
        '2026', '2026/12', '2026/12/29', '2026-12-21', 'work/data', 'work/data/2026/12/29/a',
        'gc-archive/foo', 'scratch/foo', '.hidden/run', '2026/12/29/.hidden', '~/run',
        '2026/12/29/a\\b', '1234',
    ]
    for bad in bad_paths:
        with pytest.raises(ValueError, match='approved run|invalid'):
            agent.normalize_approved_logit_runs([bad])

    # Symlink escaping work/data rejected on disk.
    outside = tmp_path / 'outside'
    _write_old_file(outside / 'logits.bin')
    day_dir = env['work_data'] / '2026/12/29'
    day_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(outside, day_dir / 'escaped-link')
    ec, rep = _run_gc(env, approved_runs=['2026/12/29/escaped-link'])
    assert ec == 2
    assert 'symlink_or_not_dir' in (rep['hosts'][0].get('error') or '')

    # CLI without --approved-run exits nonzero with usage message.
    cli_err = subprocess.run(
        [sys.executable, str(_CLI_PATH), '--hosts', 'raptor', '--plan', '--class', 'logit-dumps',
         '--root', str(env['caches']), '--peerswarm-config', str(env['config']), '--peerswarm-db', str(env['db'])],
        capture_output=True, text=True, timeout=30,
    )
    assert cli_err.returncode != 0
    assert '--approved-run' in cli_err.stderr

    # --approved-runs-file parses lines and ignores # comments + blanks.
    runs_file = tmp_path / 'approved.txt'
    runs_file.write_text('# comment line\n\n2026/12/29/run-a/\n  # indented\n2026/12/29/run-b\n', encoding='utf-8')
    assert agent.normalize_approved_logit_runs(agent.load_approved_runs_file(runs_file)) == [
        '2026/12/29/run-a', '2026/12/29/run-b',
    ]

    # Only approved run is scanned; unapproved sibling run is completely ignored.
    run_a = _write_old_file(env['work_data'] / '2026/12/29/run-a/logits.bin')
    run_b = _write_old_file(env['work_data'] / '2026/12/29/run-b/logits.bin')
    ec, rep = _run_gc(env, approved_runs=['2026/12/29/run-a'])
    assert ec == 0
    cands = [c['target'] for c in rep['hosts'][0]['candidates']]
    assert cands == [str(run_a)]
    assert str(run_b) not in cands


# ------------------------- 2. Protected Names & Allowed Subdir Under publish (Blocker #2) -------------------------


@pytest.mark.parametrize('subpath', [
    'f32/logits.bin',
    'fp32/logits.bin',
    'gold/logits.bin',
    'n-gold/logits.bin',
    'goldens/logits.bin',
    'goldenwindows/logits.bin',
    'references/logits.bin',
    'groundtruths/logits.bin',
    'official/logits.bin',
    'upstream/logits.bin',
    'teacher/logits.bin',
    'expected/logits.bin',
    'original/logits.bin',
    'keep/logits.bin',
    'sealed/logits.bin',
    'baseline/logits.bin',
    'canonical/logits.bin',
    'ref/logits.bin',
    'hy41f-ref-2/logits.bin',
    'f32_logits.bin',
    'gold_logits.bin',
])
def test_protected_names_blocked_inside_approved_run(tmp_path, subpath):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/candidate-run'
    f = _write_old_file(env['work_data'] / run_rel / subpath)
    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0
    h = rep['hosts'][0]
    assert h['candidates'] == [], f'{subpath} should NEVER be reclaimable'
    kept = [k for k in h['kept'] if k['target'] == str(f)]
    assert kept and any(r.startswith('protected:') for r in kept[0]['reasons'])


def test_ancestor_publish_allowed_when_explicitly_approved_while_f32_and_golden_blocked(tmp_path):
    env = _make_env(tmp_path)
    # Explicitly approving .../publish/v2/full works; rows-prefill also not falsely matched by `ref`.
    pub_full = '2026/12/24/glm54-1211/publish/v2/full'
    _write_rows_json(env['work_data'] / pub_full, ['legacy.bin', 'a00.bin'])
    f_leg = _write_old_file(env['work_data'] / pub_full / 'legacy.bin')
    f_a00 = _write_old_file(env['work_data'] / pub_full / 'a00.bin')
    f_prefill = _write_old_file(env['work_data'] / '2026/12/29/my-run/rows-prefill/logits.bin')
    # Ancestor containing f32 or golden stays blocked even if deeper subdir is explicitly approved.
    f32_sub = '2026/12/20/hy41f-f32-2026-12-20/full'
    f_f32 = _write_old_file(env['work_data'] / f32_sub / 'logits.bin')
    gold_sub = '2026/12/24/glm54-1211/publish/v2/golden/windows'
    f_gold = _write_old_file(env['work_data'] / gold_sub / 'logits.bin')

    ec, rep = _run_gc(env, approved_runs=[pub_full, '2026/12/29/my-run', f32_sub, gold_sub])
    assert ec == 0
    h = rep['hosts'][0]
    cands = {c['target'] for c in h['candidates']}
    assert cands == {str(f_leg), str(f_a00), str(f_prefill)}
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
        _write_old_file(run_dir / 'cfg.yaml', b'k: v'),
        _write_old_file(run_dir / 'cfg.toml', b'k = 1'),
        _write_old_file(run_dir / 'run.sh', b'#!/bin/sh\n'),
        _write_old_file(run_dir / 'run.py', b'print(1)\n'),
    ]

    ec, rep = _run_gc(env, approved_runs=[run_rel])
    assert ec == 0
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    assert cands == {str(ok_row), str(ok_npy), str(ok_pt), str(ok_dump)}
    for nf in never_files:
        assert str(nf) not in cands


# ------------------------- 4. Open Items, #id / "item id", Reviews, Asks, Mail, Leases (Important #3 & #7) -------------------------


def test_open_item_path_name_underscore_and_item_id_references_protect(tmp_path):
    env = _make_env(tmp_path)
    conn = env['conn']
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1211, 'glm', 'closed run', 'done')")
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1212, 'glm2', 'closed run', 'done')")
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1213, 'hy', 'closed run', 'done')")
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1214, 'manifest', 'closed', 'done')")
    # Open items referencing #1211, "item 1212", underscore variant hy41f_run_1213, and manifest item #1214.
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1500, 'follow', 'Needs the logits of #1211', 'open')")
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1501, 'follow2', 'Compare against item 1212 please', 'in_progress')")
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1502, 'follow3', 'Checking hy41f_run_1213 output', 'open')")
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1503, 'follow4', 'Still validating #1214', 'open')")
    conn.commit()

    r1 = '2026/12/24/glm54-1211/full'
    r2 = '2026/12/24/glm54-1212/full'
    r3 = '2026/12/24/hy41f-run-1213/full'
    r4 = '2026/12/24/custom-named-run/full'
    for r in (r1, r2, r3, r4):
        _write_old_file(env['work_data'] / r / 'logits.bin')
    _write_old_file(env['work_data'] / r4 / 'meta.json', b'{"item_id": 1214}')

    ec, rep = _run_gc(env, approved_runs=[r1, r2, r3, r4])
    assert ec == 0
    h = rep['hosts'][0]
    assert h['candidates'] == []
    assert len(h['kept']) == 4
    reasons_all = {k['meta']['approved_run']: k['reasons'] for k in h['kept']}
    assert any('#1211' in r for r in reasons_all[r1])
    assert any('#1212' in r for r in reasons_all[r2])
    assert any('active_open_item:#1502' in r for r in reasons_all[r3])
    assert any('#1214' in r for r in reasons_all[r4])


def test_open_reviews_asks_unacked_mail_active_leases_protect(tmp_path):
    env = _make_env(tmp_path)
    conn = env['conn']
    r_rev = '2026/12/29/run-rev'
    r_ask = '2026/12/29/run-ask'
    r_msg = '2026/12/29/run-msg'
    r_lease = '2026/12/29/run-lease'
    r_ok = '2026/12/29/run-clean'
    for r in (r_rev, r_ask, r_msg, r_lease, r_ok):
        _write_old_file(env['work_data'] / r / 'logits.bin')

    conn.execute("INSERT INTO reviews (status, summary) VALUES ('pending', 'Auditing run-rev logits')")
    conn.execute("INSERT INTO operator_asks (status, subject, body) VALUES ('open', 'Check', 'Keep run-ask?')")
    conn.execute("INSERT INTO messages (subject, body, acked_at) VALUES ('FYI', 'Using run-msg', NULL)")
    # Acknowledged mail without KEEP does NOT block run-clean.
    conn.execute("INSERT INTO messages (subject, body, acked_at) VALUES ('Done', 'Finished run-clean', '2026-12-30T00:00:00Z')")
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, state, task, command) "
        "VALUES ('[\"build\"]', 'held', 'scoring run-lease', 'echo run-lease')"
    )
    conn.commit()

    ec, rep = _run_gc(env, approved_runs=[r_rev, r_ask, r_msg, r_lease, r_ok])
    assert ec == 0
    h = rep['hosts'][0]
    assert [c['meta']['approved_run'] for c in h['candidates']] == [r_ok]
    kept_by_run = {k['meta']['approved_run']: k['reasons'] for k in h['kept']}
    assert any(r.startswith('active_review:') for r in kept_by_run[r_rev])
    assert any(r.startswith('active_operator_ask') for r in kept_by_run[r_ask])
    assert any(r.startswith('unacked_message') for r in kept_by_run[r_msg])
    assert any(r.startswith('active_resource_lease:') for r in kept_by_run[r_lease])


# ------------------------- 5. Evidence Elsewhere, KEEP Markers/Notes, Symlinks, Docs, Pins (Important #6 & #7) -------------------------


def test_keep_markers_notes_symlinks_manifests_docs_and_any_state_keep_protect(tmp_path):
    env = _make_env(tmp_path)
    conn = env['conn']
    runs = {
        'marker_root': '2026/12/29/k-marker-root/sub',
        'marker_desc': '2026/12/29/k-marker-desc',
        'note_readme': '2026/12/29/k-note-readme',
        'note_keep_word': '2026/12/29/k-note-keep/sub',
        'symlink_ref': '2026/12/24/glm54-1225/full',
        'open_manifest': '2026/12/24/glm54-1226/full',
        'docs_ref': '2026/12/29/k-docs-ref',
        'closed_comment_keep': '2026/12/29/k-closed-comment',
        'acked_mail_keep': '2026/12/29/k-acked-mail',
        'answered_ask_keep': '2026/12/29/k-answered-ask',
        'evidence_pin': '2026/12/29/k-pinned-run',
    }
    for rel in runs.values():
        _write_old_file(env['work_data'] / rel / 'logits.bin')

    # 1. KEEP marker in run-root ancestor and .keep in descendant.
    _write_old_file(env['work_data'] / '2026/12/29/k-marker-root/KEEP', b'keep')
    _write_old_file(env['work_data'] / '2026/12/29/k-marker-desc/nested/.keep', b'')
    # 2. README with "LAST COPY, do not delete" and ancestor .txt with KEEP.
    _write_old_file(env['work_data'] / '2026/12/29/k-note-readme/README', b'LAST COPY, do not delete!\n')
    _write_old_file(env['work_data'] / '2026/12/29/k-note-keep/comment-published.txt', b'KEEP on disk until verified\n')
    # 3. Symlink in work/data pointing into target's parent dir.
    open_dir = env['work_data'] / '2026/12/29/open-run'
    open_dir.mkdir(parents=True, exist_ok=True)
    os.symlink(env['work_data'] / runs['symlink_ref'], open_dir / 'golden')
    # 4. Manifest in an open item's run folder naming glm54-1226/full.
    conn.execute(
        "INSERT INTO items (id, title, body, status) VALUES (1600, 'open', 'using work/data/2026/12/29/open-run', 'open')"
    )
    _write_old_file(open_dir / 'manifest.json', json.dumps({'src': runs['open_manifest']}).encode())
    # 5. Path mentioned in docs/.
    (env['repo'] / 'docs' / 'notes.md').write_text(f'See {runs["docs_ref"]} for numbers.\n', encoding='utf-8')
    # 6. KEEP in closed item comment, acked mail, and answered ask.
    conn.execute("INSERT INTO items (id, title, body, status) VALUES (1300, 'closed', 'done', 'done')")
    conn.execute("INSERT INTO item_comments (item_id, body) VALUES (1300, 'KEEP k-closed-comment until v11')")
    conn.execute(
        "INSERT INTO messages (subject, body, acked_at) "
        "VALUES ('Chat', 'Please do not delete k-acked-mail', '2026-12-30T00:00:00Z')"
    )
    conn.execute(
        "INSERT INTO operator_asks (status, subject, body, answer) "
        "VALUES ('answered', 'Delete k-answered-ask?', 'Check', 'No, last copy - KEEP')"
    )
    conn.commit()
    # 7. Active evidence-pins.json mentioning k-pinned-run.
    (env['caches'] / 'builds' / 'dummy-slot').mkdir(parents=True, exist_ok=True)
    exp = (env['now_dt'].date() + dt.timedelta(days=10)).isoformat()
    (env['caches'] / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [{
            'path': 'builds/dummy-slot',
            'owner': 'claude',
            'expires': exp,
            'reason': 'Protects k-pinned-run logits during audit',
        }],
    }), encoding='utf-8')

    ec, rep = _run_gc(env, approved_runs=list(runs.values()))
    assert ec == 0
    h = rep['hosts'][0]
    assert h['candidates'] == [], f'unexpected candidates: {h["candidates"]}'
    kept_by_run = {k['meta']['approved_run']: k['reasons'] for k in h['kept']}
    assert any(r.startswith('keep_marker_file:') for r in kept_by_run[runs['marker_root']])
    assert any(r.startswith('keep_marker_file:') for r in kept_by_run[runs['marker_desc']])
    assert any(r.startswith('keep_note_in_run_dir:') for r in kept_by_run[runs['note_readme']])
    assert any(r.startswith('keep_note_in_run_dir:') for r in kept_by_run[runs['note_keep_word']])
    assert any(r.startswith('symlink_reference_in_work_data:') for r in kept_by_run[runs['symlink_ref']])
    assert any(r.startswith('open_item_manifest_ref:') for r in kept_by_run[runs['open_manifest']])
    assert any(r.startswith('referenced_in_docs:') for r in kept_by_run[runs['docs_ref']])
    assert any(r.startswith('keep_directive_in_comment:') for r in kept_by_run[runs['closed_comment_keep']])
    assert any(r.startswith('keep_directive_in_message:') for r in kept_by_run[runs['acked_mail_keep']])
    assert any(r.startswith('keep_directive_in_operator_ask:') for r in kept_by_run[runs['answered_ask_keep']])
    assert any(r.startswith('evidence_pin:claude') for r in kept_by_run[runs['evidence_pin']])


# ------------------------- 6. Running Job Scripts (Important #4) -------------------------


@pytest.mark.parametrize('case,script_body', [
    ('exact_path', 'cat {wd}/2026/12/29/run-1225/logits.bin\n'),
    ('loop_var', 'for n in 1225 1226; do cat {wd}/2026/12/29/run-$n/logits.bin; done\n'),
    ('brace_expansion', 'cat {wd}/2026/12/29/run-{{1225,1226}}/logits.bin\n'),
    ('glob_bracket', 'cat {wd}/2026/12/29/run-12[2]5/logits.bin\n'),
    ('python_fstring', 'idx = 1225\np = f"{{root}}/2026/12/29/run-{{idx}}/logits.bin"\n'),
    ('find_day', 'find {wd}/2026/12/29 -name "*.bin"\n'),
    ('data_list_json', 'python3 -c "import json; json.load(open(\'{list_file}\'))"\n'),
    ('symlink_path', 'cat {link_path}/logits.bin\n'),
])
def test_running_job_scripts_protect_dynamic_and_indirect_forms(tmp_path, case, script_body):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/run-1225'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    other_day_run = '2026/12/28/other-day-run'
    _write_old_file(env['work_data'] / other_day_run / 'logits.bin')

    list_file = tmp_path / 'targets.json'
    list_file.write_text(json.dumps({'paths': [f'{env["work_data"]}/{run_rel}/logits.bin']}), encoding='utf-8')
    link_path = tmp_path / 'alias_link'
    os.symlink(env['work_data'] / run_rel, link_path)

    ext = '.py' if case == 'python_fstring' else '.sh'
    script = tmp_path / f'job_{case}{ext}'
    script.write_text(
        script_body.format(wd=env['work_data'], list_file=list_file, link_path=link_path),
        encoding='utf-8',
    )
    runner = 'python3' if ext == '.py' else 'bash'
    env['conn'].execute(
        "INSERT INTO jobs (name, unit_name, host, workdir, command, status) "
        "VALUES (?, ?, 'local', ?, ?, 'running')",
        (f'job-{case}', f'unit-{case}', str(tmp_path), f'{runner} {script}'),
    )
    env['conn'].commit()

    ec, rep = _run_gc(env, approved_runs=[run_rel, other_day_run])
    assert ec == 0
    h = rep['hosts'][0]
    cands = [c['meta']['approved_run'] for c in h['candidates']]
    assert run_rel not in cands, f'case={case} failed to protect {run_rel}'
    # Unrelated day run stays eligible (not globally over-blocked!).
    assert other_day_run in cands


def test_unreadable_running_job_script_fails_closed_for_host(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/run-1225'
    _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    script = tmp_path / 'secret.sh'
    script.write_text('#!/bin/sh\necho hi\n', encoding='utf-8')
    script.chmod(0o000)
    try:
        env['conn'].execute(
            "INSERT INTO jobs (name, unit_name, host, workdir, command, status) "
            "VALUES ('secret', 'unit-secret', 'local', ?, ?, 'running')",
            (str(tmp_path), f'bash {script}'),
        )
        env['conn'].commit()
        ec, rep = _run_gc(env, approved_runs=[run_rel])
        assert ec == 0
        h = rep['hosts'][0]
        assert h['candidates'] == []
        assert any('active_job_script_unreadable' in r for r in h['kept'][0]['reasons'])
    finally:
        script.chmod(0o644)


# ------------------------- 7. Age Guards: mtime AND ctime (Important #7) -------------------------


def test_age_guard_enforces_both_mtime_and_ctime_independently(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/rsync-copy-run'
    # File created at wall-clock NOW, but mtime backdated 200h (simulates `rsync -a` copy!).
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin', age_hours_before_wall=200.0)
    # Reference clock only 10h after wall-clock NOW -> mtime is 210h old (PASS), ctime is 10h old (KEEP!).
    now_10h = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=10)
    ec, rep = _run_gc(env, approved_runs=[run_rel], now_utc=now_10h)
    assert ec == 0
    h = rep['hosts'][0]
    assert h['candidates'] == []
    reasons = h['kept'][0]['reasons']
    assert 'within_logit_dump_ttl_ctime' in reasons
    assert 'within_logit_dump_ttl_mtime' not in reasons

    # Direct unit test on logit_dump_reasons_to_keep isolating file ctime even when run_dir newest_ts is old.
    st_real = os.lstat(f)
    old_ts = now_10h.timestamp() - 200.0 * 3600.0
    ctx = agent._build_logit_dump_context(
        work_data_dir=env['work_data'], root_dev=os.stat(env['work_data']).st_dev,
        db_path=env['db'], approved_runs=[run_rel], repo_root=env['repo'],
        coordinator_host='raptor', cache_root=env['caches'], now_dt=now_10h,
        coordinator_pins=[], docker_bin=env['docker_bin'], require_docker=True, extra_active_refs=[],
    )
    ctx.run_local[run_rel]['newest_ts'] = old_ts
    direct_reasons = agent.logit_dump_reasons_to_keep(
        f, st_real, approved_rel=run_rel, ctx=ctx,
        cutoff=now_10h.timestamp() - 72.0 * 3600.0, me_uid=os.getuid(),
    )
    assert direct_reasons == ['within_logit_dump_ttl_ctime']

    # Default TTL is 72h: 50h old is kept, 80h old is eligible.
    now_50h = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=50)
    ec50, rep50 = _run_gc(env, approved_runs=[run_rel], now_utc=now_50h)
    assert ec50 == 0 and rep50['hosts'][0]['candidates'] == []
    now_80h = dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=80)
    ec80, rep80 = _run_gc(env, approved_runs=[run_rel], now_utc=now_80h)
    assert ec80 == 0 and len(rep80['hosts'][0]['candidates']) == 1


# ------------------------- 8. Mid-Apply Live Refresh & TOCTOU Races (Important #5) -------------------------


@pytest.mark.parametrize('race', ['reopen_item', 'write_keep', 'start_job', 'rewrite_file'])
def test_mid_apply_race_recheck_skips_deletion(tmp_path, race):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/glm54-1701'
    env['conn'].execute("INSERT INTO items (id, title, body, status) VALUES (1701, 'glm', 'glm54-1701', 'done')")
    env['conn'].commit()
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan.json'

    ec_p, rep_p = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0 and len(rep_p['hosts'][0]['candidates']) == 1

    # Inject race strictly AFTER plan and BEFORE apply!
    if race == 'reopen_item':
        env['conn'].execute("UPDATE items SET status = 'in_progress' WHERE id = 1701")
        env['conn'].commit()
    elif race == 'write_keep':
        (env['work_data'] / run_rel / 'KEEP').write_text('hold\n', encoding='utf-8')
    elif race == 'start_job':
        env['conn'].execute(
            "INSERT INTO jobs (name, unit_name, host, workdir, command, status) "
            "VALUES ('late', 'unit-late', 'local', ?, 'echo glm54-1701', 'running')",
            (str(tmp_path),),
        )
        env['conn'].commit()
    elif race == 'rewrite_file':
        f.write_bytes(b'NEWDATA' * 2048)

    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert f.exists(), f'race={race}: file must NOT be deleted!'
    assert rep_a['hosts'][0]['removed'] == []
    assert rep_a['hosts'][0]['kept']


def test_mid_apply_periodic_refresh_catches_keep_between_files(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/multi-file-run'
    _write_rows_json(env['work_data'] / run_rel / 'rows', ['a00.bin', 'a01.bin'])
    f0 = _write_old_file(env['work_data'] / run_rel / 'rows/a00.bin')
    f1 = _write_old_file(env['work_data'] / run_rel / 'rows/a01.bin')
    plan_file = tmp_path / 'plan.json'
    ec_p, rep_p = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0 and len(rep_p['hosts'][0]['candidates']) == 2

    # Force refresh on every file and drop a KEEP marker immediately after unlinking f0!
    monkeypatch.setattr(agent, 'LOGIT_DUMP_APPLY_REFRESH_SECS', 0.0)
    real_unlink = os.unlink

    def _hook_unlink(path, *, dir_fd=None):
        real_unlink(path, dir_fd=dir_fd)
        if str(path) == 'a00.bin':
            (env['work_data'] / run_rel / 'KEEP').write_text('stop!\n', encoding='utf-8')

    monkeypatch.setattr(os, 'unlink', _hook_unlink)
    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert not f0.exists()
    assert f1.exists(), 'f1 must be protected by mid-apply refresh after KEEP written!'
    assert any('keep_marker_file' in r for k in rep_a['hosts'][0]['kept'] for r in k['reasons'])


# ------------------------- 9. O_NOFOLLOW, flock, Owner, Unreadable Dir, Audit, Plan Binding, Hardlinks, Remote -------------------------


def test_flock_held_and_non_contention_flock_errors_fail_closed_with_zero_fd_leak(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/flock-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan.json'
    ec_p, _ = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0

    # 1. Real held exclusive flock (EWOULDBLOCK) skips cleanly (file retained).
    with open(f, 'rb') as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
        finally:
            fcntl.flock(held.fileno(), fcntl.LOCK_UN)
    assert ec_a == 0
    assert f.exists()
    assert rep_a['hosts'][0]['removed'] == []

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
            fds_before = set(os.listdir('/proc/self/fd'))

            def _boom(_fd, _op, _err=err_obj):
                raise _err

            monkeypatch.setattr(fcntl, 'flock', _boom)
            with agent._reverify_logit_dump_before_unlink(
                pfd, f.name, expected_st=st, expected_dev=st.st_dev,
                expected_uid=os.getuid(), expected_alloc_bytes=alloc_b,
            ) as skip:
                assert skip is not None and skip.startswith('rechecked:post_audit_lock_check_error:')
            assert set(os.listdir('/proc/self/fd')) == fds_before
    finally:
        os.close(pfd)


def test_flock_order_spans_unlinkat_and_nofollow_refuses_symlink_swap(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/order-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    plan_file = tmp_path / 'plan.json'
    ec_p, _ = _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)
    assert ec_p == 0

    events: list[str] = []
    real_flock = fcntl.flock
    real_fstat = os.fstat
    real_unlink = os.unlink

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
    fds_before = set(os.listdir('/proc/self/fd'))
    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0
    assert not f.exists()
    assert len(rep_a['hosts'][0]['removed']) == 1
    assert set(os.listdir('/proc/self/fd')) == fds_before
    # Lock -> fstat -> unlink -> unlock ordering verified!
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
    assert ec2 == 0
    assert victim.exists() and victim.read_bytes() == b'PRECIOUS'
    assert f2.is_symlink()
    assert rep2['hosts'][0]['removed'] == []
    assert any('post_audit_nofollow_refused' in r for k in rep2['hosts'][0]['kept'] for r in k['reasons'])


def test_owner_mismatch_unreadable_dir_plan_hash_expiry_audit_fail_hardlinks_remote(tmp_path, monkeypatch):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/hardlink-run'
    _write_rows_json(env['work_data'] / run_rel / 'rows', ['a00.bin', 'a01.bin'])
    f0 = _write_old_file(env['work_data'] / run_rel / 'rows/a00.bin', b'X' * 8192)
    f1 = env['work_data'] / run_rel / 'rows/a01.bin'
    os.link(f0, f1)

    # 1. Hardlink deduplication + remote host explicitly skipped ("not scanned").
    ec, rep = _run_gc(env, hosts_spec='raptor,maxq', approved_runs=[run_rel])
    assert ec == 0
    raptor_h = next(h for h in rep['hosts'] if h['host'] == 'raptor')
    maxq_h = next(h for h in rep['hosts'] if h['host'] == 'maxq')
    assert maxq_h['status'] == 'skipped'
    assert maxq_h['skip_reason'] == 'logit_dumps_local_coordinator_only'
    assert maxq_h['ssh_invoked'] is False
    assert 'not scanned' in maxq_h['detail']
    st0 = os.lstat(f0)
    expected_alloc = st0.st_blocks * 512 if st0.st_blocks > 0 else st0.st_size
    assert raptor_h['totals']['reclaimable_bytes'] == expected_alloc  # counted ONCE!

    # 2. Owner check (uid mismatch keeps file in plan).
    monkeypatch.setattr(os, 'getuid', lambda: st0.st_uid + 1)
    ec_u, rep_u = _run_gc(env, approved_runs=[run_rel])
    assert ec_u == 0
    assert rep_u['hosts'][0]['candidates'] == []
    assert any(r.startswith('different_owner_uid:') for r in rep_u['hosts'][0]['kept'][0]['reasons'])
    monkeypatch.undo()

    # 3. Unreadable approved run folder fails closed (kept, zero candidates).
    unr = '2026/12/29/unreadable-run'
    _write_old_file(env['work_data'] / unr / 'logits.bin')
    (env['work_data'] / unr).chmod(0o000)
    try:
        ec_ur, rep_ur = _run_gc(env, approved_runs=[unr])
        assert ec_ur == 0
        assert rep_ur['hosts'][0]['candidates'] == []
        assert any('unreadable_run_dir' in r for r in rep_ur['hosts'][0]['kept'][0]['reasons'])
    finally:
        (env['work_data'] / unr).chmod(0o755)

    # 4. Plan hash tampering, approved_runs mismatch, and plan age expiry (> 60m) all fail closed.
    plan_file = tmp_path / 'plan_bind.json'
    assert _run_gc(env, approved_runs=[run_rel], plan_out=plan_file)[0] == 0

    tampered = tmp_path / 'tampered.json'
    doc = json.loads(plan_file.read_text(encoding='utf-8'))
    doc['actor'] = 'evil'
    tampered.write_text(json.dumps(doc), encoding='utf-8')
    with pytest.raises(mh.ConfigError, match='plan_sha256'):
        _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=tampered)

    with pytest.raises(mh.ConfigError, match='approved_runs mismatch'):
        _run_gc(env, approved_runs=['2026/12/29/other-run'], apply=True, plan_in=plan_file)

    with pytest.raises(mh.ConfigError, match='stale'):
        _run_gc(
            env, approved_runs=[run_rel], apply=True, plan_in=plan_file,
            now_utc=env['now_dt'] + dt.timedelta(minutes=61),
        )

    # 5. Audit write failure aborts fail-closed BEFORE unlink; files preserved on disk!
    def _fail_audit(_path, _rows, **_kw):
        raise OSError(errno.ENOSPC, 'disk full')

    monkeypatch.setattr(agent, 'append_jsonl_fsync', _fail_audit)
    ec_af, rep_af = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_af == 2
    assert f0.exists() and f1.exists()


# ------------------------- 10. SQLite Isolation & Completeness (Nits #9 & #10) -------------------------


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

    # Normal scraps cleanup continues working cleanly even if logit-only tables are missing!
    ec, rep = _run_gc(env, cleanup_class='scraps', approved_runs=None, older_than_hours=24.0)
    assert ec == 0, f'scraps broke on logit-only table drop: {rep}'
    # While logit-dumps fails closed immediately!
    _write_old_file(env['work_data'] / '2026/12/29/drift-run/logits.bin')
    with pytest.raises(mh.LivenessError, match='missing required table'):
        _run_gc(env, cleanup_class='logit-dumps', approved_runs=['2026/12/29/drift-run'])

    # Missing required column (messages.body) and corrupt DB both fail closed for logit-dumps.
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
    ec_a, rep_a = _run_gc(env, approved_runs=[run_rel], apply=True, plan_in=plan_file)
    assert ec_a == 0 and not f.exists()


def test_open_process_fd_protects_logit_dump_and_exercises_proc_busy_dict(tmp_path):
    env = _make_env(tmp_path)
    run_rel = '2026/12/29/proc-busy-run'
    f = _write_old_file(env['work_data'] / run_rel / 'logits.bin')
    # Hold the file open in a child process so /proc scan returns a real non-empty dict[Path, set[int]].
    holder = subprocess.Popen(
        [sys.executable, '-c', 'import sys, time; fh = open(sys.argv[1], "rb"); print("ready", flush=True); time.sleep(30)', str(f)],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == 'ready'
        ec, rep = _run_gc(env, approved_runs=[run_rel])
        assert ec == 0
        h = rep['hosts'][0]
        assert h['candidates'] == []
        assert any(r.startswith('in_use_by_process:pid=') for r in h['kept'][0]['reasons'])
    finally:
        holder.terminate()
        holder.wait(timeout=5)
