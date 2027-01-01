"""Dedicated unit, integration, and delete-guard regression tests for Item #1777 Part A PR 2:
hardened opt-in `--class logit-dumps` TTL pruner.

Covers every Review #6238 finding (#1-#8) and all five+ Phase 5 delete guards:
1. Hard-never-delete protection for golden/reference/ref/source/publish/baseline/oracle/truth/canonical
   paths (in both `--plan` and `--apply` recheck), while NOT false-matching `rows-prefill`.
2. Strict >= 1 attributable closed PeerSwarm item ID (`done`/`closed`/`cancelled`): zero-item
   orphans, unresolved IDs, open/in_progress/review/blocked items, and reopened items fail closed.
3. Open-item text/path/token reference protection WITHOUT requiring `"data/"`: bare `YYYY/MM/DD/<run>`
   paths in body, run name in title, compound item slug (`nano996`) in comments, open-item artifacts,
   open `operator_asks`, and unacked `messages`.
4. Active-job script protection (`.sh` absolute path, `$R/work/data/...`, `cd` + relative path,
   `.py` script) AND incomplete script-scan (`wip_liveness_block_reasons`) fail-closed blocking.
5. Fail-closed `sqlite3.Error`, missing/unreadable DB, missing PM tables, and `item_policy=None`.
6. Age check = `max(file.mtime, file.ctime, containing run_dir newest mtime/ctime)` with >= 72h floor
   (blocks freshly `rsync -a` copied files with old mtime + fresh ctime, and young sibling receipts).
7. Strict raw-logit allowlist + denylist excluding `tokens.bin`, `hessian.bin`, `tokenizer*.bin`,
   `weights.*`, unlisted `rows/*.bin`, `*.safetensors`, `*.gguf`, and all receipts.
8. Hardlink deduplication (`(st_dev, st_ino)` + external-link accounting), plan-vs-disk byte
   reconciliation, `plan_sha256` tamper rejection, remote-host `logit_dumps_local_coordinator_only`
   clarity, and ALL Phase 5 delete guards (per-file TTL recheck, `/proc` recheck, Docker mount recheck,
   approved-plan intersection, `O_DIRECTORY | O_NOFOLLOW` symlink walk guard, unreadable user procs,
   failed intent audit write, and size/mtime/ctime/inode TOCTOU mutations).
"""
from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/dev/cache-gc'
sys.path.insert(0, str(ROOT / 'scripts/lib'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cache_gc_host_agent as agent  # noqa: E402
import cache_gc_multihost as mh  # noqa: E402
from test_cache_gc_multihost import (  # noqa: E402
    _make_fake_docker,
    _make_file,
    cluster,  # noqa: F401  (pytest fixture)
)


def _future_now(hours_ahead: float = 120.0) -> dt.datetime:
    """UTC timestamp strictly ahead of current wall-clock ctime so newly created fixture files
    genuinely satisfy `max(st_mtime, st_ctime) < now - 72h` without faking kernel ctime."""
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0) + dt.timedelta(hours=hours_ahead)


def _seed_logit_pm_tables(db_path: Path) -> None:
    """Ensure full PeerSwarm PM tables (`jobs.item_id`, `items.body`, `items.title`, `item_comments`,
    `artifacts`, `operator_asks`, `messages`, and `reviews.item_id/summary/report_path`)."""
    conn = sqlite3.connect(str(db_path))
    jcols = {r[1] for r in conn.execute('PRAGMA table_info(jobs)').fetchall()}
    if 'item_id' not in jcols:
        conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    icols = {r[1] for r in conn.execute('PRAGMA table_info(items)').fetchall()}
    if 'body' not in icols:
        conn.execute("ALTER TABLE items ADD COLUMN body TEXT NOT NULL DEFAULT ''")
    if 'title' not in icols:
        conn.execute("ALTER TABLE items ADD COLUMN title TEXT NOT NULL DEFAULT ''")
    rcols = {r[1] for r in conn.execute('PRAGMA table_info(reviews)').fetchall()}
    if 'item_id' not in rcols:
        conn.execute('ALTER TABLE reviews ADD COLUMN item_id INTEGER')
    if 'summary' not in rcols:
        conn.execute("ALTER TABLE reviews ADD COLUMN summary TEXT NOT NULL DEFAULT ''")
    if 'report_path' not in rcols:
        conn.execute('ALTER TABLE reviews ADD COLUMN report_path TEXT')
    conn.execute(
        'CREATE TABLE IF NOT EXISTS item_comments ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, '
        'item_id INTEGER NOT NULL, '
        'author TEXT NOT NULL DEFAULT "", '
        'body TEXT NOT NULL DEFAULT "")'
    )
    conn.execute(
        'CREATE TABLE IF NOT EXISTS artifacts ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, '
        'rel_path TEXT NOT NULL, '
        'item_id INTEGER, '
        'description TEXT NOT NULL DEFAULT "", '
        'title TEXT NOT NULL DEFAULT "")'
    )
    conn.execute(
        'CREATE TABLE IF NOT EXISTS operator_asks ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, '
        'status TEXT NOT NULL DEFAULT "open", '
        'subject TEXT NOT NULL DEFAULT "", '
        'body TEXT NOT NULL DEFAULT "", '
        'artifact_path TEXT)'
    )
    conn.execute(
        'CREATE TABLE IF NOT EXISTS messages ('
        'id INTEGER PRIMARY KEY AUTOINCREMENT, '
        'kind TEXT NOT NULL DEFAULT "request", '
        'item_id INTEGER, '
        'subject TEXT NOT NULL DEFAULT "", '
        'body TEXT NOT NULL DEFAULT "", '
        'artifact_path TEXT, '
        'acked_at TEXT)'
    )
    conn.commit()
    conn.close()


def _make_empty_docker(cluster, tag: str) -> Path:
    return _make_fake_docker(
        cluster['tmp'] / f'dk_ld_{tag}_bin',
        cluster['tmp'] / f'dk_ld_{tag}.json',
        [],
    )


def _local_runner(raptor_cache: Path, dk_bin: Path):
    def _run(payload: dict) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(raptor_cache),
            'docker_bin': str(dk_bin),
        })
    return _run


def _write_rows_json(dir_path: Path, filenames: list[str], *, mtime: float) -> Path:
    p = _make_file(
        dir_path / 'rows.json',
        age=mtime,
        content=json.dumps({
            'schema': 'cuteafd.fidelity.rows/1',
            'kind': 'log_softmax',
            'windows': [{'id': Path(fn).stem, 'path': fn} for fn in filenames],
        }).encode('utf-8'),
    )
    return p


def test_golden_reference_source_publish_permanently_protected(cluster):
    """Review #6238 #1: golden, reference, ref, source, publish, baseline, oracle, truth, canonical
    paths are ALWAYS protected even when >72h old and attributed to a closed item, while
    `rows-prefill` is NOT falsely matched as `ref`. Phase 5 apply recheck also refuses forged plans."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    for iid in (1211, 1279, 1391):
        conn.execute(
            "INSERT INTO items (id, title, status, branch, worktree_path, body) "
            "VALUES (?, 'closed item', 'done', '', '', '')",
            (iid,),
        )
    conn.commit()
    conn.close()

    # Exact patterns Claude flagged in Review #6238 + all protected tokens.
    protected_files = [
        _make_file(work_data / '2026/12/24/glm54-1211/publish/v2/golden/windows/a00/logits.bin', age=old_ts, content=b'G' * 8192),
        _make_file(work_data / '2026/12/24/glm54-1211/publish/v2/full/a00.bin', age=old_ts, content=b'P' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-package1279/source/full/a00.bin', age=old_ts, content=b'S' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/reference/rows/a00.bin', age=old_ts, content=b'R' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/ref/rows-decode/a00.bin', age=old_ts, content=b'R' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/baseline/logits.bin', age=old_ts, content=b'B' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/oracle/logits.bin', age=old_ts, content=b'O' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/truth/logits.bin', age=old_ts, content=b'T' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/canonical/logits.bin', age=old_ts, content=b'C' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/scores/golden_logits.bin', age=old_ts, content=b'G' * 8192),
        _make_file(work_data / '2026/12/25/hy41f-1279/golden2/logits.bin', age=old_ts, content=b'G' * 8192),
    ]
    _write_rows_json(work_data / '2026/12/24/glm54-1211/publish/v2/full', ['a00.bin'], mtime=old_ts)
    _write_rows_json(work_data / '2026/12/25/hy41f-package1279/source/full', ['a00.bin'], mtime=old_ts)
    _write_rows_json(work_data / '2026/12/25/hy41f-1279/reference/rows', ['a00.bin'], mtime=old_ts)
    _write_rows_json(work_data / '2026/12/25/hy41f-1279/ref/rows-decode', ['a00.bin'], mtime=old_ts)

    # Non-protected `rows-prefill` under closed item #1391 MUST be eligible (not falsely matched as `ref`).
    eligible_prefill = _make_file(
        work_data / '2026/12/25/ling1391-fp8/rows-prefill/a00.bin', age=old_ts, content=b'E' * 8192,
    )
    _write_rows_json(work_data / '2026/12/25/ling1391-fp8/rows-prefill', ['a00.bin'], mtime=old_ts)

    dk = _make_empty_docker(cluster, 'golden')
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert cands == {str(agent.real(eligible_prefill))}
    for pf in protected_files:
        rp = str(agent.real(pf))
        assert rp not in cands, f'protected path leaked into candidates: {pf}'
        assert rp in kept, f'protected path missing from kept: {pf}'
        assert any(r.startswith('protected:golden_or_reference_path:') for r in kept[rp]), (pf, kept[rp])

    # Even if a forged Phase 5 candidate bypasses plan, Phase 5 recheck STILL refuses golden paths!
    gold_sample = protected_files[0]
    gold_real = str(agent.real(gold_sample))
    gold_st = os.lstat(gold_sample)
    orig_plan_fn = agent._plan_work_data_logit_dumps
    try:
        agent._plan_work_data_logit_dumps = lambda *a, **kw: (
            [{
                'kind': 'work_data_logit_dump',
                'cleanup_class': 'logit-dumps',
                'target': gold_real,
                'rel': 'state/work/data/2026/12/24/glm54-1211/publish/v2/golden/windows/a00/logits.bin',
                'bytes': gold_st.st_blocks * 512,
                'inode': {'dev': gold_st.st_dev, 'ino': gold_st.st_ino},
                'meta': {'size': gold_st.st_size, 'mtime_ns': gold_st.st_mtime_ns, 'ctime_ns': gold_st.st_ctime_ns, 'alloc_bytes': gold_st.st_blocks * 512},
            }],
            [],
            [],
        )
        res_forged = agent.run_host_agent({
            'host': 'raptor', 'role': 'coordinator', 'is_remote': False, 'mode': 'apply',
            'cleanup_class': 'logit-dumps', 'cache_root': str(raptor_cache),
            'docker_bin': str(dk), 'now_utc': now_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'approved_paths': [gold_real],
            'approved_inodes': {gold_real: [gold_st.st_dev, gold_st.st_ino]},
        })
    finally:
        agent._plan_work_data_logit_dumps = orig_plan_fn
    assert gold_sample.is_file(), 'Phase 5 apply recheck must refuse forged golden path'
    kept_forged = {k['target']: k['reasons'] for k in res_forged['kept']}
    assert any(r.startswith('rechecked:protected:golden_or_reference_path:') for r in kept_forged[gold_real])


def test_strict_closed_item_attribution_orphan_and_reopen_protection(cluster):
    """Review #6238 #2: require >= 1 attributable item ID resolved in SQLite `items`, ALL closed.
    Orphans (0 item IDs), unresolved IDs, open/in_progress/review/blocked items, job-linked open
    items, and items reopened between `--plan` and `--apply` are strictly protected."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    for iid, st in (
        (1201, 'done'),
        (1202, 'closed'),
        (1203, 'cancelled'),
        (1204, 'done'),
        (1301, 'open'),
        (1302, 'in_progress'),
        (1303, 'review'),
        (1304, 'blocked'),
        (1305, 'mystery_status'),
    ):
        conn.execute(
            "INSERT INTO items (id, title, status, branch, worktree_path, body) "
            "VALUES (?, 'item', ?, '', '', '')",
            (iid, st),
        )
    # Finished job #42176 linked to closed item #1201; finished job #42177 linked to OPEN item #1301.
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status, item_id) "
        "VALUES (42176, 'score-closed', 'u-42176.service', 'local', 'agy', '.', '[]', 'true', 'succeeded', 1201)"
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status, item_id) "
        "VALUES (42177, 'score-open', 'u-42177.service', 'local', 'agy', '.', '[]', 'true', 'succeeded', 1301)"
    )
    conn.commit()
    conn.close()

    # Protected cases
    orphan = _make_file(work_data / '2026/12/25/hy41f-engine-test/dump/logits.bin', age=old_ts, content=b'X' * 4096)
    unresolved = _make_file(work_data / '2026/12/20/unknown-9999/dump/logits.bin', age=old_ts, content=b'X' * 4096)
    mixed_unresolved = _make_file(work_data / '2026/12/20/run1201-and-9999/dump/logits.bin', age=old_ts, content=b'X' * 4096)
    mixed_open = _make_file(work_data / '2026/12/20/run1201-open1301/dump/logits.bin', age=old_ts, content=b'X' * 4096)
    open_runs = [
        _make_file(work_data / f'2026/12/20/run-{iid}/dump/logits.bin', age=old_ts, content=b'X' * 4096)
        for iid in (1301, 1302, 1303, 1304, 1305)
    ]
    job_open_linked = _make_file(
        work_data / '2026/12/20/run-1201/scoring-42177/dump/logits.bin', age=old_ts, content=b'X' * 4096,
    )

    # Eligible closed cases (done, closed, cancelled, job-linked closed, plus one we'll reopen before apply)
    closed_done = _make_file(work_data / '2026/12/20/run-1201/scoring-42176/dump/logits.bin', age=old_ts, content=b'C' * 4096)
    closed_closed = _make_file(work_data / '2026/12/20/run-1202/dump/logits.bin', age=old_ts, content=b'C' * 4096)
    closed_cancelled = _make_file(work_data / '2026/12/20/run-1203/dump/logits.bin', age=old_ts, content=b'C' * 4096)
    reopened_dump = _make_file(work_data / '2026/12/20/run-1204/dump/logits.bin', age=old_ts, content=b'C' * 4096)

    dk = _make_empty_docker(cluster, 'attr')
    plan_file = cluster['tmp'] / 'attr_plan.json'
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert cands == {
        str(agent.real(closed_done)),
        str(agent.real(closed_closed)),
        str(agent.real(closed_cancelled)),
        str(agent.real(reopened_dump)),
    }
    assert 'unattributed_no_item_id' in kept[str(agent.real(orphan))]
    assert 'unresolved_item_id:#9999' in kept[str(agent.real(unresolved))]
    assert 'unresolved_item_id:#9999' in kept[str(agent.real(mixed_unresolved))]
    assert 'active_open_item:#1301' in kept[str(agent.real(mixed_open))]
    assert 'active_open_item:#1301' in kept[str(agent.real(job_open_linked))]
    for p_open, iid in zip(open_runs, (1301, 1302, 1303, 1304, 1305)):
        assert f'active_open_item:#{iid}' in kept[str(agent.real(p_open))]

    # Reopen item #1204 between --plan and --apply -> MUST survive apply!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("UPDATE items SET status = 'open' WHERE id = 1204")
    conn.commit()
    conn.close()

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
        local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert not closed_done.exists() and not closed_closed.exists() and not closed_cancelled.exists()
    assert reopened_dump.is_file(), 'dump for reopened item must survive apply'
    assert orphan.is_file() and unresolved.is_file() and mixed_open.is_file() and job_open_linked.is_file()


def test_open_item_text_references_without_data_prefix(cluster):
    """Review #6238 #4: protect runs mentioned in open item title, body (without `data/`),
    comments (including compound item slug like `nano996`), artifacts, open asks, and unacked mail,
    while NOT letting generic `data/2026/12` blanket-pin unrelated closed runs."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    for iid in (996, 1211, 1212, 1213, 1214, 1215, 1216):
        conn.execute(
            "INSERT INTO items (id, title, status, branch, worktree_path, body) "
            "VALUES (?, 'closed', 'done', '', '', '')",
            (iid,),
        )
    # Open item with bare dated path (NO "data/") in body + run name in title + generic data/2026/12.
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1777, 'Audit closed-title-1212 dumps', 'open', '', '', "
        "'KEEP 2026/12/20/closed-body-1211 and check data/2026/12 overall')"
    )
    # Open item #997 mentioning `nano996` in comment (exact Review #6238 case).
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (997, 'NemoChonk follow-up', 'blocked', '', '', '')"
    )
    conn.execute(
        "INSERT INTO item_comments (item_id, author, body) "
        "VALUES (997, 'codex', 'nano996 slots have zero reply producers')"
    )
    # Open item artifact pointing to closed run #1213.
    conn.execute(
        "INSERT INTO artifacts (rel_path, item_id, description) "
        "VALUES ('data/2026/12/20/closed-art-1213/dump/logits.bin', 1777, 'artifact ref')"
    )
    # Open operator ask mentioning closed run #1214.
    conn.execute(
        "INSERT INTO operator_asks (status, subject, body) "
        "VALUES ('open', 'Keep closed-ask-1214', 'Hold until sign-off')"
    )
    # Unacked non-chat message mentioning closed run #1215.
    conn.execute(
        "INSERT INTO messages (kind, item_id, subject, body, acked_at) "
        "VALUES ('request', NULL, 'Inspect', 'Check 2026/12/20/closed-mail-1215 before cleanup', NULL)"
    )
    conn.commit()
    conn.close()

    p_body = _make_file(work_data / '2026/12/20/closed-body-1211/dump/logits.bin', age=old_ts, content=b'B' * 4096)
    p_title = _make_file(work_data / '2026/12/20/closed-title-1212/dump/logits.bin', age=old_ts, content=b'T' * 4096)
    p_nano_shared = _make_file(work_data / '2026/12/20/nano996-shared/dump/p0_gen_logits.bin', age=old_ts, content=b'N' * 4096)
    p_nano_replay = _make_file(work_data / '2026/12/19/nano996-replay/dump/p0_gen_logits.bin', age=old_ts, content=b'N' * 4096)
    p_art = _make_file(work_data / '2026/12/20/closed-art-1213/dump/logits.bin', age=old_ts, content=b'A' * 4096)
    p_ask = _make_file(work_data / '2026/12/20/closed-ask-1214/dump/logits.bin', age=old_ts, content=b'K' * 4096)
    p_mail = _make_file(work_data / '2026/12/20/closed-mail-1215/dump/logits.bin', age=old_ts, content=b'M' * 4096)
    p_unreferenced = _make_file(work_data / '2026/12/20/closed-spare-1216/dump/logits.bin', age=old_ts, content=b'U' * 4096)

    dk = _make_empty_docker(cluster, 'openrefs')
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert cands == {str(agent.real(p_unreferenced))}
    for protected in (p_body, p_title, p_nano_shared, p_nano_replay, p_art, p_ask, p_mail):
        rp = str(agent.real(protected))
        assert rp not in cands, protected
        assert any(
            r.startswith(('active_open_item_data_ref:', 'active_open_item_ref_token:'))
            for r in kept[rp]
        ), (protected, kept[rp])


def test_active_job_script_protection_and_incomplete_scan_blocks_logit_dumps(cluster, tmp_path):
    """Review #6238 #3: dumps named in a running job's `.sh` (absolute path, `$R/work/data/...`
    defined & external, `cd` + relative path) and `.py` scripts are protected, AND an incomplete
    script scan (`wip_liveness_block_reasons`) fails closed across the entire logit-dumps class."""
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    work_data = state_dir / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    for iid in (1221, 1222, 1223, 1224, 1225, 1226, 1227):
        conn.execute(
            "INSERT INTO items (id, title, status, branch, worktree_path, body) "
            "VALUES (?, 'closed', 'done', '', '', '')",
            (iid,),
        )
    conn.commit()
    conn.close()

    p_abs = _make_file(work_data / '2026/12/20/script-abs-1221/dump/logits.bin', age=old_ts, content=b'1' * 4096)
    p_var_def = _make_file(work_data / '2026/12/20/script-vardef-1222/dump/logits.bin', age=old_ts, content=b'2' * 4096)
    p_var_ext = _make_file(work_data / '2026/12/20/script-varext-1223/dump/logits.bin', age=old_ts, content=b'3' * 4096)
    p_cd_rel = _make_file(work_data / '2026/12/20/script-cdrel-1224/dump/logits.bin', age=old_ts, content=b'4' * 4096)
    p_py_abs = _make_file(work_data / '2026/12/20/script-pyabs-1225/dump/logits.bin', age=old_ts, content=b'5' * 4096)
    p_py_parts = _make_file(work_data / '2026/12/20/script-pyparts-1226/dump/logits.bin', age=old_ts, content=b'6' * 4096)
    p_unrelated = _make_file(work_data / '2026/12/20/script-free-1227/dump/logits.bin', age=old_ts, content=b'7' * 4096)

    job_dir = work_data / '2027/01/01/active-runner'
    job_dir.mkdir(parents=True, exist_ok=True)
    sh_abs = job_dir / 'run_abs.sh'
    sh_abs.write_text(f'#!/usr/bin/env bash\ncat {p_abs} > /dev/null\n', encoding='utf-8')
    sh_var = job_dir / 'run_var.sh'
    sh_var.write_text(
        f'#!/usr/bin/env bash\n'
        f'R={state_dir}\n'
        f'cat "$R/work/data/2026/12/20/script-vardef-1222/dump/logits.bin" > /dev/null\n'
        f'cat "$EXT_ROOT/work/data/2026/12/20/script-varext-1223/dump/logits.bin" > /dev/null\n',
        encoding='utf-8',
    )
    sh_cd = job_dir / 'run_cd.sh'
    sh_cd.write_text(
        f'#!/usr/bin/env bash\n'
        f'cd {work_data / "2026/12/20"}\n'
        f'cat script-cdrel-1224/dump/logits.bin > /dev/null\n',
        encoding='utf-8',
    )
    py_script = job_dir / 'analyze.py'
    py_script.write_text(
        f'from pathlib import Path\n'
        f'A = "{p_py_abs}"\n'
        f'B = Path("/tmp/x") / "2026" / "12" / "20" / "script-pyparts-1226" / "dump" / "logits.bin"\n',
        encoding='utf-8',
    )

    conn = sqlite3.connect(str(cluster['db']))
    for jid, cmd in (
        (45101, f'bash {sh_abs}'),
        (45102, f'bash {sh_var}'),
        (45103, f'bash {sh_cd}'),
        (45104, f'python3 {py_script}'),
    ):
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
            "VALUES (?, ?, ?, 'local', 'agy', ?, '[\"gpu0\"]', ?, 'running')",
            (jid, f'job-{jid}', f'u-{jid}.service', str(job_dir), cmd),
        )
    conn.commit()
    conn.close()

    dk = _make_empty_docker(cluster, 'scripts')
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    assert rep['liveness']['script_scan_failures'] == []
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert cands == {str(agent.real(p_unrelated))}
    for protected, jid in (
        (p_abs, 45101),
        (p_var_def, 45102),
        (p_var_ext, 45102),
        (p_cd_rel, 45103),
        (p_py_abs, 45104),
        (p_py_parts, 45104),
    ):
        rp = str(agent.real(protected))
        assert rp not in cands, (protected, jid)
        assert any(f'referenced_by_active_job:#{jid}' in r for r in kept[rp]), (protected, kept[rp])

    # Now add a job pointing to an outside-root script -> incomplete scan MUST block ALL logit dumps!
    outside_sh = tmp_path / 'outside_opaque.sh'
    outside_sh.write_text('#!/usr/bin/env bash\necho opaque\n', encoding='utf-8')
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (45199, 'opaque-job', 'u-45199.service', 'local', 'agy', ?, '[\"gpu0\"]', ?, 'running')",
        (str(job_dir), f'bash {outside_sh}'),
    )
    conn.commit()
    conn.close()

    ec_blk, rep_blk = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_blk == 0, rep_blk
    assert rep_blk['hosts'][0]['candidates'] == []
    kept_blk = {k['target']: k['reasons'] for k in rep_blk['hosts'][0]['kept']}
    assert any('wip_liveness_incomplete:#45199' in r for r in kept_blk[str(agent.real(p_unrelated))])


def test_sqlite_error_missing_db_and_missing_tables_fail_closed(cluster, monkeypatch):
    """Review #6238 #5: any sqlite3.Error (e.g. broken item_comments/artifacts), missing DB,
    unreadable DB, missing PM table, or missing `item_policy` fails closed with zero deletions."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0
    dump = _make_file(work_data / '2026/12/20/run-1231/dump/logits.bin', age=old_ts, content=b'D' * 4096)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1231, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    dk = _make_empty_docker(cluster, 'sqlerr')
    runner = _local_runner(raptor_cache, dk)

    # 1. Missing DB and unreadable (chmod 000) DB -> LivenessError.
    with pytest.raises(mh.LivenessError):
        mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', allow_busy=True, apply=False,
            peerswarm_db=cluster['tmp'] / 'does_not_exist.db',
            now_utc=now_dt, local_runner=runner,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
    unreadable_db = cluster['tmp'] / 'unreadable.db'
    unreadable_db.write_bytes(cluster['db'].read_bytes())
    os.chmod(unreadable_db, 0o000)
    try:
        with pytest.raises(mh.LivenessError):
            mh.run_multihost_gc(
                cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='logit-dumps', allow_busy=True, apply=False,
                peerswarm_db=unreadable_db, now_utc=now_dt, local_runner=runner,
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            )
    finally:
        os.chmod(unreadable_db, 0o600)

    # 2. Missing `item_comments` table -> LivenessError for --class logit-dumps.
    bad_db = cluster['tmp'] / 'missing_comments.db'
    bad_db.write_bytes(cluster['db'].read_bytes())
    c = sqlite3.connect(str(bad_db))
    c.execute('DROP TABLE item_comments')
    c.commit()
    c.close()
    with pytest.raises(mh.LivenessError, match='item_comments'):
        mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', allow_busy=True, apply=False,
            peerswarm_db=bad_db, now_utc=now_dt, local_runner=runner,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )

    # 3. sqlite3.Error raised while querying `item_comments` (exact Review #6238 #5 repro) -> LivenessError!
    #    Drop `item_comments` and replace with a corrupted-column table, plus test real sqlite3.Error via proxy.
    bad_cols_db = cluster['tmp'] / 'bad_comments_cols.db'
    bad_cols_db.write_bytes(cluster['db'].read_bytes())
    c2 = sqlite3.connect(str(bad_cols_db))
    c2.execute('DROP TABLE item_comments')
    c2.execute('CREATE TABLE item_comments (id INTEGER PRIMARY KEY)')
    c2.commit()
    c2.close()
    with pytest.raises(mh.LivenessError, match='item_comments'):
        mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', allow_busy=True, apply=False,
            peerswarm_db=bad_cols_db, now_utc=now_dt, local_runner=runner,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )

    # Also simulate runtime sqlite3.OperationalError on item_comments AND artifacts SELECT!
    real_connect = mh.sqlite3.connect
    for fail_table in ('item_comments', 'artifacts'):
        class _FailConn:
            def __init__(self, inner):
                self._inner = inner

            def execute(self, sql, *args, **kwargs):
                if f'FROM {fail_table}' in sql:
                    raise sqlite3.OperationalError(f'simulated disk I/O error on {fail_table}')
                return self._inner.execute(sql, *args, **kwargs)

            def close(self):
                return self._inner.close()

        monkeypatch.setattr(mh.sqlite3, 'connect', lambda *a, _rc=real_connect, **kw: _FailConn(_rc(*a, **kw)))
        with pytest.raises(mh.LivenessError, match=fail_table):
            mh.run_multihost_gc(
                cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='logit-dumps', allow_busy=True, apply=False,
                now_utc=now_dt, local_runner=runner,
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            )
    monkeypatch.setattr(mh.sqlite3, 'connect', real_connect)

    # 4. Direct host agent call with item_policy=None -> fail closed (0 reclaimable).
    rec, kept, _warns = agent._plan_work_data_logit_dumps(
        raptor_cache, now=now_dt.timestamp(), older_hours=72.0,
        pins=[], surviving_mounts=[], busy_paths={}, item_policy=None,
    )
    assert rec == []
    assert any(k['target'] == str(agent.real(dump)) and 'protected: item_policy_unavailable' in k['reasons'] for k in kept)


def test_newest_mtime_ctime_and_run_dir_age_ttl(cluster):
    """Review #6238 #6: age uses max(file.mtime, file.ctime, containing run_dir newest mtime/ctime)
    with >= 72h floor. Protects freshly rsync-a copied files (old mtime, fresh ctime) and old dumps
    whose run directory has a young sibling receipt or unreadable subdir."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    real_now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    future_now = real_now + dt.timedelta(hours=120)

    conn = sqlite3.connect(str(cluster['db']))
    for iid in (1241, 1242, 1243, 1244):
        conn.execute(
            "INSERT INTO items (id, title, status, branch, worktree_path, body) "
            "VALUES (?, 'closed', 'done', '', '', '')",
            (iid,),
        )
    conn.commit()
    conn.close()

    # 1. rsync -a copy today: mtime backdated 96h before real_now, but real kernel ctime == real_now!
    rsync_copy = _make_file(
        work_data / '2026/12/20/rsync-1241/dump/logits.bin',
        age=real_now.timestamp() - 96.0 * 3600.0,
        content=b'R' * 4096,
    )
    dk = _make_empty_docker(cluster, 'age')
    ec_r, rep_r = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=real_now, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_r == 0, rep_r
    assert rep_r['hosts'][0]['candidates'] == []
    kept_r = {k['target']: k['reasons'] for k in rep_r['hosts'][0]['kept']}
    assert any('within_logit_dump_ttl_window' in r for r in kept_r[str(agent.real(rsync_copy))])

    # 2. Against future_now (real ctime is 120h ago):
    #    - Run #1242: old dump (120h) + young sibling receipt touched to future_now - 10h -> PROTECTED!
    #    - Run #1243: 48h-old dump with --older-than-hours 24 -> STILL PROTECTED by 72h floor!
    #    - Run #1244: old dump (120h) with old sibling receipt -> ELIGIBLE!
    old_ts = future_now.timestamp() - 120.0 * 3600.0
    young_ts = future_now.timestamp() - 10.0 * 3600.0
    mid_48h_ts = future_now.timestamp() - 48.0 * 3600.0

    p_young_sibling = _make_file(work_data / '2026/12/20/sib-1242/dump/logits.bin', age=old_ts, content=b'S' * 4096)
    _make_file(work_data / '2026/12/20/sib-1242/summary.json', age=young_ts, content=b'{"recent":true}')
    p_48h = _make_file(work_data / '2026/12/20/mid-1243/dump/logits.bin', age=mid_48h_ts, content=b'M' * 4096)
    p_old_ok = _make_file(work_data / '2026/12/20/old-1244/dump/logits.bin', age=old_ts, content=b'O' * 4096)
    _make_file(work_data / '2026/12/20/old-1244/summary.json', age=old_ts, content=b'{"old":true}')

    ec_f, rep_f = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=future_now, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_f == 0, rep_f
    cands_f = {c['target'] for c in rep_f['hosts'][0]['candidates']}
    kept_f = {k['target']: k['reasons'] for k in rep_f['hosts'][0]['kept']}
    assert cands_f == {str(agent.real(rsync_copy)), str(agent.real(p_old_ok))}
    assert any('within_logit_dump_ttl_window' in r for r in kept_f[str(agent.real(p_young_sibling))])
    assert any('within_logit_dump_ttl_window' in r for r in kept_f[str(agent.real(p_48h))])


def test_strict_filename_allowlist_excludes_tokens_hessian_weights_and_receipts(cluster):
    """Review #6238 #7: NEVER match `dump/tokens.bin`, `rows/tokens.bin`, `dumps/state/hessian.bin`,
    `rows/tokenizer-example.bin`, `weights.bin`, unlisted `rows/*.bin`, `*.safetensors`, `*.gguf`,
    or receipts. ONLY match verified logit/rows/activation allowlist files."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1251, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    run = work_data / '2026/12/20/allowlist-1251'
    # Excluded files that MUST NOT even be classified as logit dumps:
    never_match = [
        _make_file(run / 'dump/tokens.bin', age=old_ts, content=b'T' * 4096),
        _make_file(run / 'rows/tokens.bin', age=old_ts, content=b'T' * 4096),
        _make_file(run / 'dumps/state/hessian.bin', age=old_ts, content=b'H' * 4096),
        _make_file(run / 'rows/tokenizer-example.bin', age=old_ts, content=b'K' * 4096),
        _make_file(run / 'rows/unlisted_extra.bin', age=old_ts, content=b'U' * 4096),
        _make_file(run / 'dump/weights.bin', age=old_ts, content=b'W' * 4096),
        _make_file(run / 'dumps/random_blob.bin', age=old_ts, content=b'R' * 4096),
        _make_file(run / 'scores/model.safetensors', age=old_ts, content=b'M' * 4096),
        _make_file(run / 'scores/model.gguf', age=old_ts, content=b'M' * 4096),
        _make_file(run / 'scores/meta.json', age=old_ts, content=b'{}'),
        _make_file(run / 'scores/notes.md', age=old_ts, content=b'# notes'),
        _make_file(run / 'scores/plot.png', age=old_ts, content=b'\x89PNG'),
        _make_file(run / 'scores/summary.csv', age=old_ts, content=b'a,b\n1,2\n'),
        _make_file(run / 'scores/run.log', age=old_ts, content=b'ok\n'),
    ]
    # Valid logit dumps that MUST match:
    must_match = [
        _make_file(run / 'scores/logits.bin', age=old_ts, content=b'L' * 4096),
        _make_file(run / 'scores/p0_short_gen_logits.bin', age=old_ts, content=b'L' * 4096),
        _make_file(run / 'scores/eval.logits.bin', age=old_ts, content=b'L' * 4096),
        _make_file(run / 'rows/a00.bin', age=old_ts, content=b'L' * 4096),
        _make_file(run / 'full/legacy.bin', age=old_ts, content=b'L' * 4096),
        _make_file(run / 'dump/layer-000.bin', age=old_ts, content=b'L' * 4096),
        _make_file(run / 'dumps/a01.bin', age=old_ts, content=b'L' * 4096),
    ]
    # rows.json lists ONLY `a00.bin` (and tries to sneak `tokens.bin`, which denylist rejects).
    _write_rows_json(run / 'rows', ['a00.bin', 'tokens.bin'], mtime=old_ts)
    _write_rows_json(run / 'full', ['legacy.bin'], mtime=old_ts)

    dk = _make_empty_docker(cluster, 'allow')
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    kept = {k['target'] for k in rep['hosts'][0]['kept']}
    assert cands == {str(agent.real(p)) for p in must_match}
    for nm in never_match:
        rp = str(agent.real(nm))
        assert rp not in cands and rp not in kept, f'excluded file matched: {nm}'


def test_hardlink_dedup_reconciliation_and_remote_host_clarity(cluster):
    """Review #6238 #8:
    - Hardlinked pairs both in plan count their unique allocated bytes ONCE (not 2x), and both
      pairs in the same run_dir apply cleanly with exact plan-vs-disk byte reconciliation.
    - A hardlink whose sibling lives in a protected `golden/` dir reports 0 reclaimable bytes
      and leaves the golden link intact.
    - Remote hosts under `--class logit-dumps` explicitly report `logit_dumps_local_coordinator_only`
      (zero SSH) rather than silently succeeding with empty output."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1261, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    run = work_data / '2026/12/20/hl-1261'
    # Pair 1 & Pair 2: both links inside reclaimable dirs (testing multi-pair hardlinks in one run_dir).
    p1_a = _make_file(run / 'copy1/p1_logits.bin', age=old_ts, content=b'A' * 65536)
    (run / 'copy2').mkdir(parents=True, exist_ok=True)
    p1_b = run / 'copy2/p1_logits.bin'
    os.link(p1_a, p1_b)

    p2_a = _make_file(run / 'copy1/p2_logits.bin', age=old_ts, content=b'B' * 65536)
    p2_b = run / 'copy2/p2_logits.bin'
    os.link(p2_a, p2_b)

    # Shared hardlink: one link in protected `golden/`, one link in non-golden `scores/`.
    p_gold = _make_file(run / 'golden/shared_logits.bin', age=old_ts, content=b'G' * 65536)
    (run / 'scores').mkdir(parents=True, exist_ok=True)
    p_shared = run / 'scores/shared_logits.bin'
    os.link(p_gold, p_shared)

    st1 = os.lstat(p1_a)
    st2 = os.lstat(p2_a)
    expected_unique = (st1.st_blocks * 512) + (st2.st_blocks * 512)

    ssh_calls = []

    def fail_if_ssh(host, payload, timeout):
        ssh_calls.append(host)
        raise AssertionError(f'SSH should not be invoked for remote host {host} under --class logit-dumps')

    dk = _make_empty_docker(cluster, 'hl')
    plan_file = cluster['tmp'] / 'hl_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        remote_runner=fail_if_ssh,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    assert ssh_calls == []
    by_h = {h['host']: h for h in rep_p['hosts']}
    assert by_h['kakapo']['status'] == 'skipped'
    assert by_h['kakapo']['skip_reason'] == 'logit_dumps_local_coordinator_only'
    assert 'local coordinator' in by_h['kakapo']['detail']
    assert 'Scope: local coordinator' in mh.format_human_report(rep_p)

    # Hardlink dedup: 5 candidate paths (p1_a, p1_b, p2_a, p2_b, p_shared), unique bytes = p1 + p2 ONLY!
    assert by_h['raptor']['totals']['reclaimable_paths'] == 5
    assert by_h['raptor']['totals']['reclaimable_bytes'] == expected_unique
    cands_by_t = {c['target']: c for c in by_h['raptor']['candidates']}
    assert cands_by_t[str(agent.real(p_shared))]['bytes'] == 0
    assert cands_by_t[str(agent.real(p_shared))]['meta']['external_hardlinks_remaining'] == 1

    # Direct host agent call with is_remote=True also warns clearly instead of silent no-op.
    rem_res = agent.run_host_agent({
        'host': 'kakapo', 'role': 'spark', 'is_remote': True, 'mode': 'plan',
        'cleanup_class': 'logit-dumps', 'cache_root': str(cluster['remote_caches']['kakapo']),
        'docker_bin': str(dk), 'now_utc': now_dt.strftime('%Y-%m-%dT%H:%M:%SZ'),
    })
    assert any('logit_dumps_local_coordinator_only' in w for w in rem_res['warnings'])

    # Apply reviewed plan -> both pairs deleted cleanly, golden link survives, exact unique bytes reconciled!
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
        local_runner=_local_runner(raptor_cache, dk), remote_runner=fail_if_ssh,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    by_ha = {h['host']: h for h in rep_a['hosts']}
    assert by_ha['raptor']['errors'] == []
    assert by_ha['raptor']['totals']['removed_paths'] == 5
    assert by_ha['raptor']['totals']['reclaimed_bytes_allocated'] == expected_unique
    recon = by_ha['raptor']['logit_dump_byte_reconciliation']
    assert recon['planned_unique_bytes'] == expected_unique
    assert recon['reclaimed_unique_bytes'] == expected_unique
    assert recon['skipped_recheck_count'] == 0
    assert p_gold.is_file(), 'protected golden hardlink peer must survive'
    for gone in (p1_a, p1_b, p2_a, p2_b, p_shared):
        assert not gone.exists()


def test_apply_delete_guards_toctou_nofollow_plan_sha_audit_and_positive_e2e(cluster, monkeypatch, tmp_path):
    """Comprehensive Phase 5 delete-guard & TOCTOU test suite (all 5+ delete guards from Review #6238):
    - Strictly opt-in (`scraps` and `all` never touch logit dumps; CLI `--apply` requires `--plan-in`).
    - `plan_sha256` tamper rejection.
    - TOCTOU: size changed with restored old mtime, same-size in-place rewrite (ctime change),
      inode swap, and unapproved new file added after `--plan`.
    - Live Phase 5 delete guards right before unlink:
      (1) TTL recheck right before unlink (file touched mid-apply),
      (2) `/proc` process recheck right before unlink,
      (3) Docker mount recheck right before unlink,
      (4) `O_DIRECTORY | O_NOFOLLOW` symlink directory walk refusal,
      (5) unreadable user process mid-phase abort,
      (6) failed `gc.delete_intent` audit write abort BEFORE `os.unlink`,
      (7) clean positive deletion with emptied `dumps/` rmdir, `dump/` with receipt kept, and
          fsynced `gc.delete_intent` + `gc.delete_result` rows recording `plan_sha256`."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1271, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    # CLI requires --plan-in on --apply with --class logit-dumps.
    cli_res = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--hosts', 'local', '--class', 'logit-dumps', '--apply',
            '--root', str(raptor_cache),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert cli_res.returncode == 2 and '--plan-in' in (cli_res.stderr + cli_res.stdout)

    run = work_data / '2026/12/20/guards-1271'
    run_sib_ttl = work_data / '2026/12/20/guards-sibttl-1271'
    p_ok_dump = _make_file(run / 'dump/layer-000.bin', age=old_ts, content=b'A' * 8192)
    p_dump_rcpt = _make_file(run / 'dump/info.json', age=old_ts, content=b'{"keep":true}')
    p_ok_dumps = _make_file(run / 'dumps/a00.bin', age=old_ts, content=b'B' * 8192)
    p_size_toctou = _make_file(run / 'scores/size_logits.bin', age=old_ts, content=b'S' * 4096)
    p_ctime_toctou = _make_file(run / 'scores/ctime_logits.bin', age=old_ts, content=b'C' * 4096)
    p_inode_toctou = _make_file(run / 'scores/inode_logits.bin', age=old_ts, content=b'I' * 4096)
    p_nofollow = _make_file(run / 'symdir/logits.bin', age=old_ts, content=b'N' * 4096)
    p_ttl_mid = _make_file(run / 'mid_ttl/logits.bin', age=old_ts, content=b'T' * 4096)
    p_sib_ttl_mid = _make_file(run_sib_ttl / 'mid_sib_ttl/logits.bin', age=old_ts, content=b'R' * 4096)
    p_sib_rcpt = _make_file(run_sib_ttl / 'receipt.json', age=old_ts, content=b'{"ok":true}')
    p_proc_mid = _make_file(run / 'mid_proc/logits.bin', age=old_ts, content=b'P' * 4096)
    p_mnt_mid = _make_file(run / 'mid_mnt/logits.bin', age=old_ts, content=b'M' * 4096)

    dk = _make_empty_docker(cluster, 'guards')
    runner = _local_runner(raptor_cache, dk)

    # Strictly opt-in: --class scraps MUST NOT touch any logit dump.
    ec_s, rep_s = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_s == 0
    assert not any(c.get('kind') == 'work_data_logit_dump' for c in rep_s['hosts'][0]['candidates'])

    # Generate reviewed plan.
    plan_file = cluster['tmp'] / 'guards_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    assert isinstance(rep_p.get('plan_sha256'), str) and len(rep_p['plan_sha256']) == 64

    # 0. Tampered plan_sha256 MUST fail closed with ConfigError!
    tampered = cluster['tmp'] / 'guards_plan_tampered.json'
    tdoc = json.loads(plan_file.read_text(encoding='utf-8'))
    tdoc['actor'] = 'evil'
    tampered.write_text(json.dumps(tdoc), encoding='utf-8')
    with pytest.raises(mh.ConfigError, match='plan_sha256'):
        mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
            actor='agy', plan_in=tampered, now_utc=now_dt + dt.timedelta(minutes=1),
            local_runner=runner,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )

    # 1. Between plan & apply mutations:
    #    - Add brand-new eligible file NOT in approved plan -> `not_in_approved_plan`!
    p_unapproved = _make_file(run / 'scores/unapproved_logits.bin', age=old_ts, content=b'U' * 4096)
    #    - Size TOCTOU (Review #6238 #8): rewrite in place with DIFFERENT size & RESTORED exact old mtime!
    orig_size_st = os.lstat(p_size_toctou)
    with open(p_size_toctou, 'r+b') as fh:
        fh.write(b'Z' * 12288)
        fh.truncate(12288)
    os.utime(p_size_toctou, ns=(orig_size_st.st_atime_ns, orig_size_st.st_mtime_ns))
    #    - Same-size in-place rewrite with RESTORED exact old mtime (ctime changes!)
    orig_ctime_st = os.lstat(p_ctime_toctou)
    with open(p_ctime_toctou, 'r+b') as fh:
        fh.write(b'Q' * 4096)
    os.utime(p_ctime_toctou, ns=(orig_ctime_st.st_atime_ns, orig_ctime_st.st_mtime_ns))
    #    - Inode swap with same size & same old mtime!
    orig_ino_st = os.lstat(p_inode_toctou)
    p_inode_toctou.unlink()
    p_inode_toctou.write_bytes(b'I' * 4096)
    os.utime(p_inode_toctou, ns=(orig_ino_st.st_atime_ns, orig_ino_st.st_mtime_ns))
    #    - O_DIRECTORY | O_NOFOLLOW symlink directory swap (mid-phase right before opening symdir!)
    outside_target_dir = tmp_path / 'outside_victim'
    outside_target_dir.mkdir(parents=True, exist_ok=True)
    outside_victim = _make_file(outside_target_dir / 'logits.bin', age=old_ts, content=b'V' * 4096)

    # Inject live Phase 5 mid-apply delete-guard hooks (AFTER Phase 5 pre-plan has already accepted them!):
    real_open_rel = agent._open_rel_dir_fd
    real_proc_check = agent._proc_check_target
    real_docker_snap = agent._live_docker_protection_snapshot
    symdir_swapped = {'done': False}
    ttl_mutated = {'done': False}
    sib_ttl_mutated = {'done': False}
    p_nofollow_real = str(agent.real(p_nofollow))
    p_ttl_real = str(agent.real(p_ttl_mid))
    p_sib_ttl_real = str(agent.real(p_sib_ttl_mid))
    p_proc_real = str(agent.real(p_proc_mid))
    p_mnt_real = str(agent.real(p_mnt_mid))

    def hook_open_rel(base_fd, parts, **kw):
        # Swap `symdir` to symlink right before descriptor-bound O_NOFOLLOW walk!
        if not symdir_swapped['done'] and tuple(parts)[-1:] == ('symdir',):
            symdir_swapped['done'] = True
            p_nofollow.unlink()
            p_nofollow.parent.rmdir()
            os.symlink(outside_target_dir, p_nofollow.parent)
        # Touch `mid_ttl/logits.bin` mtime to future_now - 1h right before per-file recheck!
        if not ttl_mutated['done'] and tuple(parts)[-1:] == ('mid_ttl',):
            ttl_mutated['done'] = True
            recent_ns = int((now_dt.timestamp() - 3600.0) * 1e9)
            os.utime(p_ttl_mid, ns=(recent_ns, recent_ns))
        # Touch ONLY the sibling receipt in `guards-sibttl-1271` right before unlink so the dump's
        # own size/inode/mtime/ctime are 100% unchanged and ONLY Phase 5's TTL recheck catches it!
        if not sib_ttl_mutated['done'] and tuple(parts)[-1:] == ('mid_sib_ttl',):
            sib_ttl_mutated['done'] = True
            recent_ns = int((now_dt.timestamp() - 3600.0) * 1e9)
            os.utime(p_sib_rcpt, ns=(recent_ns, recent_ns))
        return real_open_rel(base_fd, parts, **kw)

    def hook_proc_check(target_path, **kw):
        if str(target_path) == p_proc_real:
            return 'in_use_by_process:pids=99999', []
        return real_proc_check(target_path, **kw)

    snap_calls = {'n': 0}

    def hook_docker_snap(rr, **kw):
        snap_calls['n'] += 1
        mounts, crefs, merr, wips = real_docker_snap(rr, **kw)
        # First call is Phase 5 initial snapshot (no mount); later per-file rechecks inject live mount for mid_mnt!
        if snap_calls['n'] >= 2 and mounts is not None:
            mounts = list(mounts) + [(Path(p_mnt_real).parent, 'live-container-mid-apply', False)]
        return mounts, crefs, merr, wips

    monkeypatch.setattr(agent, '_open_rel_dir_fd', hook_open_rel)
    monkeypatch.setattr(agent, '_proc_check_target', hook_proc_check)
    monkeypatch.setattr(agent, '_live_docker_protection_snapshot', hook_docker_snap)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
        local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    h_a = rep_a['hosts'][0]
    assert h_a['errors'] == []

    # Clean eligible dumps deleted; emptied `dumps/` rmdir'd; `dump/` with receipt survives!
    assert not p_ok_dump.exists()
    assert not p_ok_dumps.exists()
    assert not (run / 'dumps').exists()
    assert (run / 'dump').is_dir() and p_dump_rcpt.is_file()

    # EVERY guarded/mutated/unapproved target AND symlink victim MUST survive!
    for survivor in (
        p_unapproved, p_size_toctou, p_ctime_toctou, p_inode_toctou,
        outside_victim, p_ttl_mid, p_sib_ttl_mid, p_proc_mid, p_mnt_mid,
    ):
        assert survivor.is_file(), f'guarded file should have survived: {survivor}'

    kept_a = {k['target']: k['reasons'] for k in h_a['kept']}
    assert 'not_in_approved_plan' in kept_a[str(agent.real(p_unapproved))]
    assert 'rechecked:size_changed_since_plan' in kept_a[str(agent.real(p_size_toctou))]
    assert 'rechecked:ctime_changed_since_plan' in kept_a[str(agent.real(p_ctime_toctou))]
    assert 'rechecked:inode_changed_since_plan' in kept_a[str(agent.real(p_inode_toctou))]
    assert any(r.startswith('rechecked:nofollow_refused:') for r in kept_a[p_nofollow_real])
    assert any(
        r in ('rechecked:mtime_changed_since_plan', 'rechecked:within_logit_dump_ttl_window')
        for r in kept_a[p_ttl_real]
    )
    assert 'rechecked:within_logit_dump_ttl_window' in kept_a[p_sib_ttl_real]
    assert any('rechecked:in_use_by_process:pids=99999' in r for r in kept_a[p_proc_real])
    assert any('rechecked:mounted_by_container:live-container-mid-apply' in r for r in kept_a[p_mnt_real])

    # Fsynced audit log records intent + result with plan_sha256 for the 2 removed files!
    audit_rows = [json.loads(ln) for ln in (raptor_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    intents = [r for r in audit_rows if r.get('event') == 'gc.delete_intent' and r.get('kind') == 'work_data_logit_dump']
    results = [r for r in audit_rows if r.get('event') == 'gc.delete_result' and r.get('kind') == 'work_data_logit_dump']
    assert len(intents) == 2 and len(results) == 2
    assert all(r.get('plan_sha256') == rep_a['plan_in_sha256'] for r in intents + results)

    # Restore hooks and test delete-guard #5 (unreadable proc mid-phase) and #6 (failed intent audit)
    # in a clean separate run directory (since `guards-1271` now has a freshly touched `mid_ttl` file)!
    monkeypatch.setattr(agent, '_open_rel_dir_fd', real_open_rel)
    monkeypatch.setattr(agent, '_live_docker_protection_snapshot', real_docker_snap)

    run_abort = work_data / '2026/12/20/guards-abort-1271'
    p_abort_proc = _make_file(run_abort / 'abort_proc/logits.bin', age=old_ts, content=b'X' * 4096)
    p_abort_audit = _make_file(run_abort / 'abort_audit/logits.bin', age=old_ts, content=b'Y' * 4096)
    plan_abort = cluster['tmp'] / 'abort_plan.json'
    ec_p2, _ = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_abort, now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p2 == 0

    # Delete-guard #5: unreadable same-UID user process mid-phase -> abort exit 2, 0 deletions!
    monkeypatch.setattr(
        agent, '_proc_check_target',
        lambda *a, **kw: ('', [{'pid': 4242, 'comm': 'mystery_reader'}]),
    )
    ec_u, rep_u = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_abort, now_utc=now_dt + dt.timedelta(minutes=2),
        local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_u == 2
    assert 'unreadable_user_processes_mid_logit_dump_phase' in rep_u['hosts'][0]['error']
    assert p_abort_proc.is_file() and p_abort_audit.is_file()

    # Delete-guard #6: failed intent audit write (disk full / EIO) -> abort exit 2 BEFORE os.unlink!
    monkeypatch.setattr(agent, '_proc_check_target', real_proc_check)
    real_append = agent.append_jsonl_fsync

    def fail_intent_audit(path, rows):
        if any(r.get('event') == 'gc.delete_intent' and r.get('kind') == 'work_data_logit_dump' for r in rows):
            raise OSError(28, 'No space left on device')
        return real_append(path, rows)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', fail_intent_audit)
    ec_aud, rep_aud = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_abort, now_utc=now_dt + dt.timedelta(minutes=3),
        local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_aud == 2
    assert 'failed writing durable logit_dump delete intent audit' in rep_aud['hosts'][0]['error']
    assert p_abort_proc.is_file() and p_abort_audit.is_file()


def test_candidate_cap_stops_outer_traversal_with_nested_subdirs(cluster, monkeypatch):
    """Review #6269 #1: hitting `_LOGIT_DUMP_SCAN_MAX_CANDIDATES` must immediately exit the
    outer directory walk without queuing sibling `subdirs` or emitting duplicate warnings."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    run = work_data / '2026/12/20/cap-run-1281'
    # Subdirs sort alphabetically BEFORE `c*_logits.bin` so `subdirs` is populated before the cap hits.
    sub_a = _make_file(run / 'a_nested/logits.bin', age=old_ts, content=b'A' * 4096)
    sub_b = _make_file(run / 'b_nested/deep/logits.bin', age=old_ts, content=b'B' * 4096)
    c1 = _make_file(run / 'c1_logits.bin', age=old_ts, content=b'1' * 4096)
    c2 = _make_file(run / 'c2_logits.bin', age=old_ts, content=b'2' * 4096)
    c3 = _make_file(run / 'c3_logits.bin', age=old_ts, content=b'3' * 4096)
    c4 = _make_file(run / 'c4_logits.bin', age=old_ts, content=b'4' * 4096)

    monkeypatch.setattr(agent, '_LOGIT_DUMP_SCAN_MAX_CANDIDATES', 2)
    reclaimable, kept, warnings = agent._plan_work_data_logit_dumps(
        raptor_cache,
        now=now_dt.timestamp(),
        older_hours=72.0,
        pins=[],
        surviving_mounts=[],
        busy_paths={},
        item_policy={
            'items_table_present': True,
            'logit_dump_missing_tables': [],
            'logit_dump_missing_columns': [],
            'open_item_ids': [],
            'closed_item_ids': [1281],
            'finished_job_item_by_id': {},
            'open_item_data_refs': [],
            'open_item_ref_tokens': [],
        },
    )
    all_targets = {c['target'] for c in reclaimable + kept}
    assert len(all_targets) == 2
    assert all_targets == {str(agent.real(c1)), str(agent.real(c2))}
    assert str(agent.real(c3)) not in all_targets
    assert str(agent.real(c4)) not in all_targets
    assert str(agent.real(sub_a)) not in all_targets
    assert str(agent.real(sub_b)) not in all_targets
    assert warnings.count('work_data_logit_dump_candidate_cap_reached') == 1


def test_reviewed_baseline_reconciles_vanished_and_newly_protected_targets(cluster):
    """Review #6269 #2: apply must carry the reviewed `planned_unique_bytes` baseline and
    reconcile EVERY approved target, including targets that disappeared OR became newly
    protected before the fresh apply scan (preserving `planned_unique_bytes`, incrementing
    `skipped_recheck_count`, and recording explicit skip reasons)."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    for iid in (1282, 1283, 1284, 1285):
        conn.execute(
            "INSERT INTO items (id, title, status, branch, worktree_path, body) "
            "VALUES (?, 'closed', 'done', '', '', '')",
            (iid,),
        )
    conn.commit()
    conn.close()

    p_delete = _make_file(work_data / '2026/12/20/rec-del-1282/dump/logits.bin', age=old_ts, content=b'D' * 16384)
    p_vanish = _make_file(work_data / '2026/12/20/rec-van-1283/dump/logits.bin', age=old_ts, content=b'V' * 32768)
    p_reopen = _make_file(work_data / '2026/12/20/rec-reo-1284/dump/logits.bin', age=old_ts, content=b'R' * 49152)
    p_touched = _make_file(work_data / '2026/12/20/rec-tch-1285/dump/logits.bin', age=old_ts, content=b'T' * 65536)

    dk = _make_empty_docker(cluster, 'recon')
    runner = _local_runner(raptor_cache, dk)
    plan_file = cluster['tmp'] / 'recon_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    reviewed_total_bytes = rep_p['hosts'][0]['totals']['reclaimable_bytes']
    del_alloc = os.lstat(p_delete).st_blocks * 512
    assert reviewed_total_bytes > del_alloc

    # Between --plan and --apply:
    # (a) p_vanish disappears completely before the fresh apply scan.
    p_vanish.unlink()
    # (b1) p_reopen's item #1284 is reopened so it becomes newly protected in the fresh apply scan.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("UPDATE items SET status = 'open' WHERE id = 1284")
    conn.commit()
    conn.close()
    # (b2) p_touched gets a fresh mtime inside the 72h TTL window so it becomes newly protected.
    recent_ts = now_dt.timestamp() - 3600.0
    os.utime(p_touched, (recent_ts, recent_ts))

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
        local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    h_a = rep_a['hosts'][0]
    assert h_a['errors'] == []
    assert not p_delete.exists()
    assert not p_vanish.exists()
    assert p_reopen.is_file()
    assert p_touched.is_file()

    recon = h_a['logit_dump_byte_reconciliation']
    assert recon['planned_unique_bytes'] == reviewed_total_bytes
    assert recon['reclaimed_unique_bytes'] == del_alloc
    assert recon['skipped_recheck_count'] == 3

    kept_by_t = {k['target']: k['reasons'] for k in h_a['kept']}
    assert 'rechecked:vanished_before_apply' in kept_by_t[str(agent.real(p_vanish))]
    assert 'active_open_item:#1284' in kept_by_t[str(agent.real(p_reopen))]
    assert 'rechecked:newly_protected_since_plan' in kept_by_t[str(agent.real(p_reopen))]
    assert any('within_logit_dump_ttl_window' in r for r in kept_by_t[str(agent.real(p_touched))])
    assert 'rechecked:newly_protected_since_plan' in kept_by_t[str(agent.real(p_touched))]


def test_post_audit_pre_unlink_toctou_blocks_concurrent_replacement(cluster, monkeypatch):
    """Review #6269 #3: simulate a concurrent producer replacing/modifying/locking a target
    AFTER pre-audit lstat, run_dir scan, Docker, /proc checks, and `gc.delete_intent` audit
    write — immediately before `os.unlink`. Replaced files MUST survive, `skipped_recheck_count`
    must increment, and durable `gc.delete_result` must record `result='skipped_recheck'`."""
    import fcntl

    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1286, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    run = work_data / '2026/12/20/post-audit-1286'
    p_swap_ino = _make_file(run / 'swap_ino/logits.bin', age=old_ts, content=b'A' * 8192)
    p_mod_size = _make_file(run / 'mod_size/logits.bin', age=old_ts, content=b'B' * 8192)
    p_locked = _make_file(run / 'locked/logits.bin', age=old_ts, content=b'C' * 8192)
    p_control = _make_file(run / 'control/logits.bin', age=old_ts, content=b'D' * 8192)

    dk = _make_empty_docker(cluster, 'postaudit')
    runner = _local_runner(raptor_cache, dk)
    plan_file = cluster['tmp'] / 'postaudit_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    reviewed_bytes = rep_p['hosts'][0]['totals']['reclaimable_bytes']
    control_alloc = os.lstat(p_control).st_blocks * 512

    p_swap_real = str(agent.real(p_swap_ino))
    p_mod_real = str(agent.real(p_mod_size))
    p_lock_real = str(agent.real(p_locked))
    orig_swap_st = os.lstat(p_swap_ino)
    held_lock_fh = []
    real_append = agent.append_jsonl_fsync

    def race_during_intent_audit(path, rows):
        # Write intent first (normal durable audit), then simulate producer racing right after audit!
        res = real_append(path, rows)
        for row in rows:
            if row.get('event') != 'gc.delete_intent' or row.get('kind') != 'work_data_logit_dump':
                continue
            tgt = row.get('target')
            if tgt == p_swap_real:
                # Atomic rename-over with NEW inode, SAME size, and backdated mtime!
                tmp_new = p_swap_ino.parent / '.producer_tmp_logits.bin'
                tmp_new.write_bytes(b'N' * 8192)
                os.utime(tmp_new, ns=(orig_swap_st.st_atime_ns, orig_swap_st.st_mtime_ns))
                os.replace(tmp_new, p_swap_ino)
            elif tgt == p_mod_real:
                # In-place append/resize after pre-audit check.
                with open(p_mod_size, 'ab') as fh:
                    fh.write(b'NEW_DATA' * 1024)
            elif tgt == p_lock_real:
                # Concurrent producer acquires flock right before unlink.
                lf = open(p_locked, 'rb')
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                held_lock_fh.append(lf)
        return res

    monkeypatch.setattr(agent, 'append_jsonl_fsync', race_during_intent_audit)
    try:
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
            actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
            local_runner=runner,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
    finally:
        for lf in held_lock_fh:
            lf.close()

    assert ec_a == 0, rep_a
    h_a = rep_a['hosts'][0]
    assert h_a['errors'] == []
    assert not p_control.exists()
    assert p_swap_ino.is_file() and p_swap_ino.read_bytes() == b'N' * 8192
    assert p_mod_size.is_file() and p_mod_size.stat().st_size == 16384
    assert p_locked.is_file()

    recon = h_a['logit_dump_byte_reconciliation']
    assert recon['planned_unique_bytes'] == reviewed_bytes
    assert recon['reclaimed_unique_bytes'] == control_alloc
    assert recon['skipped_recheck_count'] == 3

    kept_by_t = {k['target']: k['reasons'] for k in h_a['kept']}
    assert 'rechecked:post_audit_inode_changed' in kept_by_t[p_swap_real]
    assert 'rechecked:post_audit_size_changed' in kept_by_t[p_mod_real]
    assert 'rechecked:post_audit_holds_locked_file' in kept_by_t[p_lock_real]

    audit_rows = [json.loads(ln) for ln in (raptor_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    results_by_t = {
        r['target']: r
        for r in audit_rows
        if r.get('event') == 'gc.delete_result' and r.get('kind') == 'work_data_logit_dump'
    }
    assert results_by_t[p_swap_real]['result'] == 'skipped_recheck'
    assert results_by_t[p_mod_real]['result'] == 'skipped_recheck'
    assert results_by_t[p_lock_real]['result'] == 'skipped_recheck'
    assert results_by_t[str(agent.real(p_control))]['result'] == 'removed'


def test_sqlite_completeness_gate_requires_all_reference_tables_and_columns(cluster):
    """Review #6269 #4: logit-dump cleanup MUST fail closed when `operator_asks`, `messages`,
    or `reviews` is missing, OR when reference-bearing columns (such as `items.title`,
    `items.body`, `jobs.item_id`, `reviews.summary`, `operator_asks.body`, `messages.body`)
    are missing from the SQLite schema."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0
    dump = _make_file(work_data / '2026/12/20/schema-1287/dump/logits.bin', age=old_ts, content=b'S' * 4096)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1287, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    dk = _make_empty_docker(cluster, 'schema')
    runner = _local_runner(raptor_cache, dk)

    # 1. Dropping any reference-bearing table MUST fail closed with LivenessError.
    for missing_tbl in ('operator_asks', 'messages', 'reviews', 'artifacts', 'item_comments'):
        test_db = cluster['tmp'] / f'missing_{missing_tbl}.db'
        test_db.write_bytes(cluster['db'].read_bytes())
        c = sqlite3.connect(str(test_db))
        c.execute(f'DROP TABLE {missing_tbl}')
        c.commit()
        c.close()
        with pytest.raises(mh.LivenessError, match=missing_tbl):
            mh.run_multihost_gc(
                cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='logit-dumps', allow_busy=True, apply=False,
                peerswarm_db=test_db, now_utc=now_dt, local_runner=runner,
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            )

    # 2. Missing reference-bearing columns (`items.title`, `items.body`, `reviews.summary`,
    #    `operator_asks.body`, `messages.body`, `jobs.item_id`) MUST fail closed with LivenessError.
    column_recreates = [
        (
            'items.title',
            'items',
            'CREATE TABLE items (id INTEGER PRIMARY KEY, status TEXT NOT NULL, branch TEXT, worktree_path TEXT, body TEXT NOT NULL DEFAULT "")',
            'INSERT INTO items (id, status, branch, worktree_path, body) VALUES (1287, "done", "", "", "")',
        ),
        (
            'items.body',
            'items',
            'CREATE TABLE items (id INTEGER PRIMARY KEY, title TEXT NOT NULL, status TEXT NOT NULL, branch TEXT, worktree_path TEXT)',
            'INSERT INTO items (id, title, status, branch, worktree_path) VALUES (1287, "closed", "done", "", "")',
        ),
        (
            'reviews.summary',
            'reviews',
            'CREATE TABLE reviews (id INTEGER PRIMARY KEY, status TEXT NOT NULL, artifact_path TEXT, branch TEXT, item_id INTEGER, report_path TEXT)',
            None,
        ),
        (
            'operator_asks.body',
            'operator_asks',
            'CREATE TABLE operator_asks (id INTEGER PRIMARY KEY, status TEXT NOT NULL, subject TEXT NOT NULL, artifact_path TEXT)',
            None,
        ),
        (
            'messages.body',
            'messages',
            'CREATE TABLE messages (id INTEGER PRIMARY KEY, kind TEXT, item_id INTEGER, subject TEXT NOT NULL, artifact_path TEXT, acked_at TEXT)',
            None,
        ),
        (
            'jobs.item_id',
            'jobs',
            'CREATE TABLE jobs (id INTEGER PRIMARY KEY, name TEXT NOT NULL, unit_name TEXT NOT NULL, host TEXT NOT NULL, peer_id TEXT, workdir TEXT NOT NULL, locks_json TEXT NOT NULL, command TEXT NOT NULL, status TEXT NOT NULL)',
            None,
        ),
    ]
    for col_tag, tbl, create_sql, insert_sql in column_recreates:
        test_db = cluster['tmp'] / f'missing_col_{col_tag.replace(".", "_")}.db'
        test_db.write_bytes(cluster['db'].read_bytes())
        c = sqlite3.connect(str(test_db))
        c.execute(f'DROP TABLE {tbl}')
        c.execute(create_sql)
        if insert_sql:
            c.execute(insert_sql)
        c.commit()
        c.close()
        with pytest.raises(mh.LivenessError, match=col_tag.replace('.', r'\.')):
            mh.run_multihost_gc(
                cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='logit-dumps', allow_busy=True, apply=False,
                peerswarm_db=test_db, now_utc=now_dt, local_runner=runner,
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            )

    # 3. Direct host-agent defense-in-depth: non-empty `logit_dump_missing_columns` fails closed.
    rec, kept, _ = agent._plan_work_data_logit_dumps(
        raptor_cache,
        now=now_dt.timestamp(),
        older_hours=72.0,
        pins=[],
        surviving_mounts=[],
        busy_paths={},
        item_policy={
            'items_table_present': True,
            'logit_dump_missing_tables': [],
            'logit_dump_missing_columns': ['items.body'],
            'open_item_ids': [],
            'closed_item_ids': [1287],
        },
    )
    assert rec == []
    assert any(k['target'] == str(agent.real(dump)) and 'protected: item_policy_unavailable' in k['reasons'] for k in kept)


def test_finished_job_without_linked_item_stays_unresolved_even_with_closed_item(cluster):
    """Review #6269 #5: a finished job with `item_id IS NULL` must keep its original ID
    as unresolved (fail-closed) rather than dropping it, so a path containing BOTH that
    unlinked job ID and a second closed item ID stays strictly protected."""
    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1288, 'closed', 'done', '', '', '')"
    )
    # Finished job #42178 with item_id = NULL (no linked item!).
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status, item_id) "
        "VALUES (42178, 'unlinked-score', 'u-42178.service', 'local', 'agy', '.', '[]', 'true', 'succeeded', NULL)"
    )
    conn.commit()
    conn.close()

    # Path with BOTH closed item #1288 AND unlinked finished job #42178 -> MUST stay protected!
    mixed_unlinked = _make_file(
        work_data / '2026/12/20/run-1288/scoring-42178/dump/logits.bin',
        age=old_ts,
        content=b'U' * 4096,
    )
    # Path with ONLY unlinked finished job #42178 -> MUST stay protected!
    only_unlinked = _make_file(
        work_data / '2026/12/20/scoring-42178/dump/logits.bin',
        age=old_ts,
        content=b'O' * 4096,
    )
    # Control path with ONLY closed item #1288 -> eligible!
    clean_closed = _make_file(
        work_data / '2026/12/20/run-1288/dump/logits.bin',
        age=old_ts,
        content=b'C' * 4096,
    )

    dk = _make_empty_docker(cluster, 'unlinkedjob')
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        now_utc=now_dt, local_runner=_local_runner(raptor_cache, dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert cands == {str(agent.real(clean_closed))}
    assert str(agent.real(mixed_unlinked)) not in cands
    assert str(agent.real(only_unlinked)) not in cands
    assert 'unresolved_item_id:#42178' in kept[str(agent.real(mixed_unlinked))]
    assert 'unresolved_item_id:#42178' in kept[str(agent.real(only_unlinked))]


def test_post_audit_reverify_holds_flock_across_unlink_and_releases_cleanly(cluster, monkeypatch):
    """R3 hardening (mail #59251): prove deterministically that `_reverify_logit_dump_before_unlink`
    1. Acquires non-blocking exclusive `flock` BEFORE final `fstat`/`lstat` cross-checks (so a
       cooperating writer holding the lock and mutating size triggers `post_audit_holds_locked_file`),
    2. Retains `vfd` and the exclusive `flock` across `os.unlink(child_name, dir_fd=parent_fd)`
       (a fresh `os.open` probe inside `os.unlink` fails `LOCK_EX | LOCK_NB` with `BlockingIOError`),
    3. Releases the `flock` and closes `vfd` cleanly afterwards (both on normal exit and when
       `os.unlink` fails, and immediately before yielding on verification/lock failure),
    4. Preserves `skipped_recheck` audit (`gc.delete_result`), `skipped_recheck_count`, and
       `kept` reasons when verification or locking fails."""
    import fcntl

    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1289, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    run = work_data / '2026/12/20/flock-hold-1289'
    p_delete = _make_file(run / 'ok/logits.bin', age=old_ts, content=b'A' * 8192)
    p_verify_fail = _make_file(run / 'vfail/logits.bin', age=old_ts, content=b'B' * 8192)
    p_lock_and_resize = _make_file(run / 'lfail/logits.bin', age=old_ts, content=b'C' * 8192)

    dk = _make_empty_docker(cluster, 'flockhold')
    runner = _local_runner(raptor_cache, dk)
    plan_file = cluster['tmp'] / 'flockhold_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    reviewed_bytes = rep_p['hosts'][0]['totals']['reclaimable_bytes']
    delete_orig_st = os.lstat(p_delete)
    delete_alloc = delete_orig_st.st_blocks * 512

    p_verify_real = str(agent.real(p_verify_fail))
    p_lock_real = str(agent.real(p_lock_and_resize))
    p_delete_real = str(agent.real(p_delete))

    held_lock_fh = []
    real_append = agent.append_jsonl_fsync

    def race_after_intent(path, rows):
        res = real_append(path, rows)
        for row in rows:
            if row.get('event') != 'gc.delete_intent' or row.get('kind') != 'work_data_logit_dump':
                continue
            tgt = row.get('target')
            if tgt == p_verify_real:
                # Mutate size without holding lock -> flock succeeds, fstat/lstat fails & unlocks immediately.
                with open(p_verify_fail, 'ab') as fh:
                    fh.write(b'MUTATED' * 512)
            elif tgt == p_lock_real:
                # Hold exclusive flock AND mutate size -> proves flock runs BEFORE fstat/lstat!
                lf = open(p_lock_and_resize, 'r+b')
                fcntl.flock(lf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                lf.seek(0, os.SEEK_END)
                lf.write(b'LOCKED_MUTATION' * 256)
                lf.flush()
                held_lock_fh.append(lf)
        return res

    real_unlink = os.unlink
    unlink_probes: list[dict] = []
    kept_probe_fds: list[int] = []

    def spy_unlink(path, *, dir_fd=None):
        if dir_fd is not None and path == p_delete.name:
            probe_fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=dir_fd)
            kept_probe_fds.append(probe_fd)
            probe_st = os.fstat(probe_fd)
            assert (probe_st.st_dev, probe_st.st_ino) == (delete_orig_st.st_dev, delete_orig_st.st_ino)
            # At the exact moment os.unlink executes, vfd's exclusive flock MUST STILL BE HELD!
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            real_unlink(path, dir_fd=dir_fd)
            # Still held right after real_unlink returns (before context manager __exit__ runs)!
            with pytest.raises(BlockingIOError):
                fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            unlink_probes.append({'path': path, 'ino': probe_st.st_ino, 'probe_fd': probe_fd})
            return
        return real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', race_after_intent)
    monkeypatch.setattr(os, 'unlink', spy_unlink)
    try:
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
            actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
            local_runner=runner,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
    finally:
        monkeypatch.setattr(os, 'unlink', real_unlink)
        for lf in held_lock_fh:
            lf.close()

    try:
        assert ec_a == 0, rep_a
        assert len(unlink_probes) == 1
        # After apply exits `_reverify_logit_dump_before_unlink`, flock on the unlinked inode MUST be released!
        probe_fd = unlink_probes[0]['probe_fd']
        fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(probe_fd, fcntl.LOCK_UN)
    finally:
        for fd in kept_probe_fds:
            os.close(fd)

    h_a = rep_a['hosts'][0]
    assert h_a['errors'] == []
    assert not p_delete.exists()
    assert p_verify_fail.is_file()
    assert p_lock_and_resize.is_file()

    # Verify p_verify_fail is NOT left locked after verification failure.
    with open(p_verify_fail, 'rb') as vf:
        fcntl.flock(vf.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(vf.fileno(), fcntl.LOCK_UN)

    recon = h_a['logit_dump_byte_reconciliation']
    assert recon['planned_unique_bytes'] == reviewed_bytes
    assert recon['reclaimed_unique_bytes'] == delete_alloc
    assert recon['skipped_recheck_count'] == 2

    kept_by_t = {k['target']: k['reasons'] for k in h_a['kept']}
    assert 'rechecked:post_audit_size_changed' in kept_by_t[p_verify_real]
    # Lock acquisition ran BEFORE fstat/lstat, so the locked+resized target reports lock failure.
    assert 'rechecked:post_audit_holds_locked_file' in kept_by_t[p_lock_real]

    audit_rows = [json.loads(ln) for ln in (raptor_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    results_by_t = {
        r['target']: r
        for r in audit_rows
        if r.get('event') == 'gc.delete_result' and r.get('kind') == 'work_data_logit_dump'
    }
    assert results_by_t[p_delete_real]['result'] == 'removed'
    assert results_by_t[p_verify_real]['result'] == 'skipped_recheck'
    assert results_by_t[p_verify_real]['reason'] == 'rechecked:post_audit_size_changed'
    assert results_by_t[p_lock_real]['result'] == 'skipped_recheck'
    assert results_by_t[p_lock_real]['reason'] == 'rechecked:post_audit_holds_locked_file'

    # Direct FD-lifecycle & error-path verification on `_reverify_logit_dump_before_unlink`:
    # prove zero leaked FDs and immediate lock release on (a) normal exit, (b) caller OSError,
    # and (c) verification failure before yielding.
    direct_dir = run / 'direct_fd_check'
    direct_file = _make_file(direct_dir / 'logits.bin', age=old_ts, content=b'Z' * 4096)
    direct_st = os.lstat(direct_file)
    direct_alloc = direct_st.st_blocks * 512 if direct_st.st_blocks > 0 else direct_st.st_size
    parent_fd = os.open(direct_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        base_fd_count = len(os.listdir('/proc/self/fd'))

        # (a) Verification passes: vfd stays open (+1 FD) and locked inside `with`, closed & unlocked after.
        with agent._reverify_logit_dump_before_unlink(
            parent_fd,
            direct_file.name,
            expected_st=direct_st,
            expected_dev=direct_st.st_dev,
            expected_uid=direct_st.st_uid,
            expected_alloc_bytes=direct_alloc,
        ) as skip_ok:
            assert skip_ok is None
            assert len(os.listdir('/proc/self/fd')) == base_fd_count + 1
            with open(direct_file, 'rb') as probe_f:
                with pytest.raises(BlockingIOError):
                    fcntl.flock(probe_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert len(os.listdir('/proc/self/fd')) == base_fd_count
        with open(direct_file, 'rb') as probe_f:
            fcntl.flock(probe_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe_f.fileno(), fcntl.LOCK_UN)

        # (b) Caller raises OSError inside `with` (simulated unlink failure): vfd still closed & unlocked!
        with pytest.raises(OSError, match='simulated unlink failure'):
            with agent._reverify_logit_dump_before_unlink(
                parent_fd,
                direct_file.name,
                expected_st=direct_st,
                expected_dev=direct_st.st_dev,
                expected_uid=direct_st.st_uid,
                expected_alloc_bytes=direct_alloc,
            ) as skip_err:
                assert skip_err is None
                assert len(os.listdir('/proc/self/fd')) == base_fd_count + 1
                raise OSError(13, 'simulated unlink failure')
        assert len(os.listdir('/proc/self/fd')) == base_fd_count
        with open(direct_file, 'rb') as probe_f:
            fcntl.flock(probe_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(probe_f.fileno(), fcntl.LOCK_UN)

        # (c) Verification fails (wrong expected_alloc_bytes): lock released & vfd closed BEFORE yielding!
        with agent._reverify_logit_dump_before_unlink(
            parent_fd,
            direct_file.name,
            expected_st=direct_st,
            expected_dev=direct_st.st_dev,
            expected_uid=direct_st.st_uid,
            expected_alloc_bytes=direct_alloc + 512,
        ) as skip_fail:
            assert skip_fail == 'rechecked:post_audit_alloc_bytes_changed'
            assert len(os.listdir('/proc/self/fd')) == base_fd_count
            with open(direct_file, 'rb') as probe_f:
                fcntl.flock(probe_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(probe_f.fileno(), fcntl.LOCK_UN)
        assert len(os.listdir('/proc/self/fd')) == base_fd_count
    finally:
        os.close(parent_fd)


def test_post_audit_reverify_fails_closed_on_unsupported_flock_errors(cluster, monkeypatch):
    """Fail-closed lock requirement (mail #59255): when `fcntl.flock` fails with
    `ENOLCK`, `EOPNOTSUPP`, `ENOSYS`, or any other non-`EAGAIN`/`EWOULDBLOCK` `OSError`,
    `_reverify_logit_dump_before_unlink` MUST refuse deletion without the required lock:
    - Target files are retained untouched on disk (`os.unlink` never called for them),
    - `vfd` is closed immediately before yielding with zero FD leaks,
    - `gc.delete_result` records `result='skipped_recheck'` with the lock failure reason,
    - `skipped_recheck_count` increments and `kept` explicitly records the lock failure."""
    import errno
    import fcntl

    raptor_cache = cluster['raptor_cache']
    work_data = raptor_cache.parent / 'work/data'
    _seed_logit_pm_tables(cluster['db'])
    now_dt = _future_now(120.0)
    old_ts = now_dt.timestamp() - 96.0 * 3600.0

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1290, 'closed', 'done', '', '', '')"
    )
    conn.commit()
    conn.close()

    run = work_data / '2026/12/20/flock-err-1290'
    p_enolck = _make_file(run / 'enolck/logits.bin', age=old_ts, content=b'N' * 8192)
    p_eopnotsupp = _make_file(run / 'eopnotsupp/logits.bin', age=old_ts, content=b'O' * 8192)
    p_enosys = _make_file(run / 'enosys/logits.bin', age=old_ts, content=b'S' * 8192)
    p_control = _make_file(run / 'control/logits.bin', age=old_ts, content=b'C' * 8192)

    dk = _make_empty_docker(cluster, 'flockerr')
    runner = _local_runner(raptor_cache, dk)
    plan_file = cluster['tmp'] / 'flockerr_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=False,
        plan_out=plan_file, now_utc=now_dt, local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    reviewed_bytes = rep_p['hosts'][0]['totals']['reclaimable_bytes']
    control_alloc = os.lstat(p_control).st_blocks * 512

    err_by_inode: dict[tuple[int, int], tuple[int, str]] = {}
    for target_path, err_no, err_msg in (
        (p_enolck, errno.ENOLCK, 'No locks available'),
        (p_eopnotsupp, errno.EOPNOTSUPP, 'Operation not supported'),
        (p_enosys, errno.ENOSYS, 'Function not implemented'),
    ):
        st = os.lstat(target_path)
        err_by_inode[(st.st_dev, st.st_ino)] = (err_no, err_msg)

    real_flock = fcntl.flock
    injected_calls: list[int] = []

    def fail_unsupported_flock(fd, op):
        raw_fd = fd if isinstance(fd, int) else fd.fileno()
        try:
            st = os.fstat(raw_fd)
        except OSError:
            st = None
        if st is not None and (st.st_dev, st.st_ino) in err_by_inode:
            err_no, err_msg = err_by_inode[(st.st_dev, st.st_ino)]
            injected_calls.append(err_no)
            raise OSError(err_no, err_msg)
        return real_flock(fd, op)

    monkeypatch.setattr(agent.fcntl, 'flock', fail_unsupported_flock)
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=72.0, allow_busy=True, apply=True,
        actor='agy', plan_in=plan_file, now_utc=now_dt + dt.timedelta(minutes=1),
        local_runner=runner,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert sorted(injected_calls) == sorted([errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOSYS])

    h_a = rep_a['hosts'][0]
    assert h_a['errors'] == []
    assert not p_control.exists()
    assert p_enolck.is_file() and p_enolck.read_bytes() == b'N' * 8192
    assert p_eopnotsupp.is_file() and p_eopnotsupp.read_bytes() == b'O' * 8192
    assert p_enosys.is_file() and p_enosys.read_bytes() == b'S' * 8192

    recon = h_a['logit_dump_byte_reconciliation']
    assert recon['planned_unique_bytes'] == reviewed_bytes
    assert recon['reclaimed_unique_bytes'] == control_alloc
    assert recon['skipped_recheck_count'] == 3

    p_enolck_real = str(agent.real(p_enolck))
    p_eopnotsupp_real = str(agent.real(p_eopnotsupp))
    p_enosys_real = str(agent.real(p_enosys))
    p_control_real = str(agent.real(p_control))

    expected_reasons = {
        p_enolck_real: f'rechecked:post_audit_lock_check_error:{errno.ENOLCK}',
        p_eopnotsupp_real: f'rechecked:post_audit_lock_check_error:{errno.EOPNOTSUPP}',
        p_enosys_real: f'rechecked:post_audit_lock_check_error:{errno.ENOSYS}',
    }

    kept_by_t = {k['target']: k['reasons'] for k in h_a['kept']}
    for tgt, expected_reason in expected_reasons.items():
        assert expected_reason in kept_by_t[tgt], (tgt, kept_by_t[tgt])

    audit_rows = [json.loads(ln) for ln in (raptor_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    results_by_t = {
        r['target']: r
        for r in audit_rows
        if r.get('event') == 'gc.delete_result' and r.get('kind') == 'work_data_logit_dump'
    }
    assert results_by_t[p_control_real]['result'] == 'removed'
    for tgt, expected_reason in expected_reasons.items():
        assert results_by_t[tgt]['result'] == 'skipped_recheck'
        assert results_by_t[tgt]['bytes'] == 0
        assert results_by_t[tgt]['reason'] == expected_reason

    # Direct FD-leak verification on `_reverify_logit_dump_before_unlink` for ENOLCK,
    # EOPNOTSUPP, ENOSYS, and an errno-less OSError: `vfd` MUST be closed before yielding.
    direct_dir = run / 'direct_flock_err_fd'
    direct_file = _make_file(direct_dir / 'logits.bin', age=old_ts, content=b'F' * 4096)
    direct_st = os.lstat(direct_file)
    direct_alloc = direct_st.st_blocks * 512 if direct_st.st_blocks > 0 else direct_st.st_size
    parent_fd = os.open(direct_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        base_fd_count = len(os.listdir('/proc/self/fd'))
        for exc, expected_skip in (
            (OSError(errno.ENOLCK, 'No locks available'), f'rechecked:post_audit_lock_check_error:{errno.ENOLCK}'),
            (OSError(errno.EOPNOTSUPP, 'Operation not supported'), f'rechecked:post_audit_lock_check_error:{errno.EOPNOTSUPP}'),
            (OSError(errno.ENOSYS, 'Function not implemented'), f'rechecked:post_audit_lock_check_error:{errno.ENOSYS}'),
            (OSError('unsupported lock backend'), 'rechecked:post_audit_lock_check_error:OSError'),
        ):
            def _raise_exc(fd, op, _exc=exc):
                raise _exc

            monkeypatch.setattr(agent.fcntl, 'flock', _raise_exc)
            with agent._reverify_logit_dump_before_unlink(
                parent_fd,
                direct_file.name,
                expected_st=direct_st,
                expected_dev=direct_st.st_dev,
                expected_uid=direct_st.st_uid,
                expected_alloc_bytes=direct_alloc,
            ) as skip_reason:
                assert skip_reason == expected_skip
                assert len(os.listdir('/proc/self/fd')) == base_fd_count
            assert len(os.listdir('/proc/self/fd')) == base_fd_count
    finally:
        monkeypatch.setattr(agent.fcntl, 'flock', real_flock)
        os.close(parent_fd)
