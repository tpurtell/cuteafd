"""Dedicated unit tests for Item #1777 GC deficiencies #5 and #6.

Covers:
1. Deficiency #5 — Host-scoped `active_script_scan_incomplete` (blocks affected host(s)
   fail-closed for Docker images, Docker build-cache, and WIP containers/roots while
   allowing unrelated hosts to GC; unknown/empty host, unknown lock, lockless coordinator,
   multi-host cues, and unknown failure reasons still fail closed globally) AND clean
   resolution of workdir-relative `./wip.sh`, relative `workdir='.'`, `$(realpath ...)`,
   `${VAR:?msg}`, and known-selector `case` blocks.
2. Deficiency #6 — Strictly opt-in `--class logit-dumps` TTL pruner (>=72h floor) under
   `peerswarm.state/work/data/`: prunes verified raw binary logit dumps (`logits.bin`,
   `*_logits.bin`, `*.logits.bin`, `rows.json`-verified `full/*.bin` & `rows/*.bin`,
   `dump/*.bin`, `dumps/*.bin`) while preserving all `.json`/`.log`/`.md`/`.png`/`.jpg`/
   `.csv`/`.txt`/`tokens.bin`/`.safetensors` receipts, skipping young dumps (<72h), open
   items, open-item data refs (without blanket date-prefix pinning), active jobs, live
   processes, Docker mounts, evidence pins, symlinks, TOCTOU inode/mtime races, and
   verifying dry-run never deletes and `--apply` requires `--plan-in`.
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
    FIXED_NOW,
    _backdate_tree,
    _container_obj,
    _make_fake_docker,
    _make_file,
    cluster,  # noqa: F401  (pytest fixture)
)


def _seed_extended_pm_tables(db_path: Path) -> None:
    conn = sqlite3.connect(str(db_path))
    icols = {r[1] for r in conn.execute('PRAGMA table_info(items)').fetchall()}
    if 'body' not in icols:
        conn.execute("ALTER TABLE items ADD COLUMN body TEXT NOT NULL DEFAULT ''")
    jcols = {r[1] for r in conn.execute('PRAGMA table_info(jobs)').fetchall()}
    if 'item_id' not in jcols:
        conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS item_comments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_id INTEGER NOT NULL,
            author TEXT NOT NULL DEFAULT 'agy',
            body TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS artifacts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            rel_path TEXT NOT NULL,
            item_id INTEGER
        );
    """)
    conn.commit()
    conn.close()


# -------------------- Deficiency #5: Scoped Script Scan & Workdir Resolution --------------------


def test_deficiency5_scoped_script_scan_blocks_affected_host_only_including_docker_gc(cluster, monkeypatch):
    """A coordinator job with `/tmp/f.py` holding `["gpu1"]` or `["gpu:2"]` blocks Docker
    image/build-cache AND WIP container/root removal on `raptor` fail-closed while allowing
    unrelated hosts (`maxq`, `kakapo`) to reclaim stale Docker images and WIP state."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    maxq_cache = cluster['remote_caches']['maxq']
    age_72h_ts = FIXED_NOW.timestamp() - 72.0 * 3600.0
    old_72h_iso = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')

    monkeypatch.setattr(agent, '_active_docker_build_pids', lambda *a, **kw: [])

    fake_dks: dict[str, Path] = {}
    host_roots: dict[str, Path] = {}
    for hname, hcache, role_tok, cid_char, img_byte in (
        ('raptor', raptor_cache, 'coordinator', 'a', '11'),
        ('kakapo', kakapo_cache, 'spark-expert', 'b', '22'),
        ('maxq', maxq_cache, 'coordinator', 'c', '33'),
    ):
        wr = hcache / f'builds/wip-old-{hname}'
        _make_file(wr / 'slots/s1/META.json', age=age_72h_ts)
        _backdate_tree(wr, age=age_72h_ts)
        host_roots[hname] = wr
        ctr = _container_obj(
            cid_char * 64, f'cuteafd-{role_tok}-wip-old-{hname}',
            running=False, created=old_72h_iso, started=old_72h_iso, finished=old_72h_iso,
            wip_mount=wr, wip_instance=f'old-{hname}',
        )
        stale_img = {
            'Id': 'sha256:' + img_byte * 32,
            'RepoTags': [f'cuteafd-ergo-stale-{hname}:v1'],
            'RepoDigests': [],
            'Created': old_72h_iso,
            'Parent': '',
            'Size': 80_000_000,
        }
        bc_recs = [
            {
                'ID': f'bc-{hname}', 'InUse': 'false', 'Shared': 'false', 'Size': '1.0GB',
                'CreatedAt': '2026-12-06 00:00:00 +0000 UTC',
                'LastUsedAt': '2026-12-06 01:00:00 +0000 UTC',
            },
        ]
        fake_dks[hname] = _make_fake_docker(
            cluster['tmp'] / f'dk_d5_{hname}_bin',
            cluster['tmp'] / f'dk_d5_{hname}.json',
            [ctr],
            images=[stale_img],
            build_cache_records=bc_recs,
            builder_prune_reclaimed='1.0GB',
        )

    def run_local(payload: dict) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(raptor_cache),
            'docker_bin': str(fake_dks['raptor']),
        })

    def run_remote(host: str, payload: dict, _timeout: int) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(cluster['remote_caches'][host]),
            'docker_bin': str(fake_dks[host]),
        })

    # Active raptor job with `/tmp/f.py` (`outside_allowed_roots`) holding pool lock `["gpu:2"]`.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (17771, 'raptor-tmp-script', 'u-17771.service', 'local', 'agy', ?, '[\"gpu:2\"]', "
        "'python3 /tmp/f.py', 'running')",
        (str(cluster['repo']),),
    )
    conn.commit()
    conn.close()

    # 1. --class docker: raptor is blocked fail-closed; kakapo & maxq remain reclaimable!
    ec_dk, rep_dk = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_dk == 0, rep_dk
    assert len(rep_dk['liveness']['script_scan_failures']) == 1
    assert rep_dk['liveness']['script_scan_failures'][0]['scope_hosts'] == ['raptor']
    by_h_dk = {h['host']: h for h in rep_dk['hosts']}
    assert by_h_dk['raptor']['candidates'] == []
    kept_rap_dk = {k['kind']: k['reasons'] for k in by_h_dk['raptor']['kept']}
    assert any('wip_liveness_incomplete:#17771' in r for r in kept_rap_dk['docker_image'])
    assert any('wip_liveness_incomplete:#17771' in r for r in kept_rap_dk['docker_build_cache'])
    for free_host in ('kakapo', 'maxq'):
        cand_kinds = {c['kind'] for c in by_h_dk[free_host]['candidates']}
        assert {'docker_image', 'docker_build_cache'} == cand_kinds, (free_host, by_h_dk[free_host])

    # 2. --class scraps: raptor WIP container & root stay blocked; kakapo & maxq reclaimable!
    ec_sc, rep_sc = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_sc == 0, rep_sc
    by_h_sc = {h['host']: h for h in rep_sc['hosts']}
    assert by_h_sc['raptor']['candidates'] == []
    for free_host, role_tok in (('kakapo', 'spark-expert'), ('maxq', 'coordinator')):
        cands = {c['target'] for c in by_h_sc[free_host]['candidates']}
        assert f'cuteafd-{role_tok}-wip-old-{free_host}' in cands, by_h_sc[free_host]
        assert str(agent.real(host_roots[free_host])) in cands, by_h_sc[free_host]

    # 3. Unknown/empty job host (`host=''`) AND unrecognized host (`host='mystery-box'`) MUST fail
    #    closed globally (`scope_hosts is None`) across ALL hosts!
    for bad_host in ('', 'mystery-box'):
        conn = sqlite3.connect(str(cluster['db']))
        conn.execute('UPDATE jobs SET host = ? WHERE id = 17771', (bad_host,))
        conn.commit()
        conn.close()
        ec_unk, rep_unk = mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
            cleanup_class='docker', older_than_hours=48.0, allow_busy=True, apply=False,
            now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_unk == 0, (bad_host, rep_unk)
        assert rep_unk['liveness']['wip_slot_removal_blocked'] is True
        assert all(sf['scope_hosts'] is None for sf in rep_unk['liveness']['script_scan_failures']), (
            bad_host, rep_unk['liveness']['script_scan_failures']
        )
        for h_rep in rep_unk['hosts']:
            assert h_rep['candidates'] == [], (bad_host, h_rep)


def test_deficiency5_pool_locks_and_unknown_failures_scoping(cluster):
    inv = mh.load_cluster_inventory(cluster['config'])
    sample_fail = [{'script': '/tmp/f.py', 'reason': 'outside_allowed_roots'}]

    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu:1'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='local',
    ) == ['raptor']
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['maxq-build'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='raptor',
    ) == ['maxq', 'raptor']
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['lan_seeds:1'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='raptor',
    ) == ['cassowary', 'kakapo', 'raptor']
    sparks_scope = mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['sparks:2'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='raptor',
    )
    assert sparks_scope is not None
    assert 'maxq' not in sparks_scope
    assert {'raptor', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'}.issubset(set(sparks_scope))

    # Unknown host (`raw_host=''`), unknown lock, empty locks, multi-host cue, and unknown reason -> None!
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu1'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='',
    ) is None
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['mystery-lock'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='raptor',
    ) is None
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=[], command='python3 /tmp/f.py', workdir='/tmp',
        failures=sample_fail, raw_host='raptor',
    ) is None
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu1'], command='python3 /tmp/f.py --sparks ostrich', workdir='/tmp',
        failures=sample_fail, raw_host='raptor',
    ) is None
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu1'], command='python3 /tmp/f.py', workdir='/tmp',
        failures=[{'script': '/tmp/f.py', 'reason': 'brand_new_unknown_error'}], raw_host='raptor',
    ) is None


def test_deficiency5_relative_wip_sh_realpath_and_case_resolve_cleanly(tmp_path):
    """Valid workdir-relative `./wip.sh`, relative `workdir='.'`, `$(realpath "$kit/...")`,
    `${1:?msg}`, and known-selector `case` blocks resolve cleanly with 0 scan failures,
    while truly unresolvable `cd "$UNKNOWN"` still records `unresolved_relative`."""
    repo = tmp_path / 'repo'
    state = repo / 'peerswarm.state'
    wt = state / 'peers/codex/tasks/wt-1777'
    kit = state / 'work/data/2027/01/01/kit-1777'
    (repo / 'scripts/lib').mkdir(parents=True)
    (repo / 'scripts/lib/release-common.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (repo / 'wip.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=root-wip-tok\n', encoding='utf-8')
    wt.mkdir(parents=True)
    (wt / 'wip.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=wt-wip-tok\n', encoding='utf-8')
    kit.mkdir(parents=True)

    # 1. Direct relative `./wip.sh` against explicit workdir and against relative `workdir='.'`.
    roots = (Path(os.path.realpath(repo)), Path(os.path.realpath(state)))
    t1, _p1, f1 = agent._extract_wip_tokens_and_paths_from_job(
        './wip.sh --role coordinator', str(wt), roots,
    )
    assert f1 == [], f1
    assert 'wt-wip-tok' in t1

    t2, _p2, f2 = agent._extract_wip_tokens_and_paths_from_job(
        './wip.sh --role coordinator', '.', roots,
    )
    assert f2 == [], f2
    assert 'root-wip-tok' in t2

    # 2. Wrapper using `kit=$(dirname "$(realpath "$0")")`, `state=$(realpath "$kit/../../../../../..")`,
    #    and `case "${1:?arm}" in candidate) worktree=wt-1777 ;; baseline) worktree=deleted-wt ;; esac`
    #    followed by `cd "$state/peers/codex/tasks/$worktree"` and `./wip.sh` -> resolves cleanly!
    build_sh = kit / 'build.sh'
    build_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'state=$(realpath "$kit/../../../../../..")\n'
        'case "${1:?build arm}" in\n'
        '  candidate)\n'
        '    worktree=wt-1777\n'
        '    ;;\n'
        '  baseline)\n'
        '    worktree=nonexistent-baseline-wt\n'
        '    ;;\n'
        '  *) exit 2 ;;\n'
        'esac\n'
        'cd "$state/peers/codex/tasks/$worktree"\n'
        'nice -n 19 ./wip.sh --role coordinator\n',
        encoding='utf-8',
    )
    t3, _p3, f3 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {build_sh} candidate', str(wt), roots,
    )
    assert f3 == [], f3
    assert 'wt-wip-tok' in t3

    # 2b. Relative `$(realpath scripts/qualify/q.py)` inside a data-dir wrapper resolves
    #     against the job's active cwd (`wt`), NOT `script_dir` (`kit`)!
    (wt / 'scripts/qualify').mkdir(parents=True, exist_ok=True)
    (wt / 'scripts/qualify/q.py').write_text('WIP_INSTANCE = "qual-wip-tok"\n', encoding='utf-8')
    qual_sh = kit / 'qual_run.sh'
    qual_sh.write_text(
        '#!/usr/bin/env bash\n'
        'Q=$(realpath scripts/qualify/q.py)\n'
        'python3 "$Q"\n',
        encoding='utf-8',
    )
    t3b, _p3b, f3b = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {qual_sh}', str(wt), roots,
    )
    assert f3b == [], f3b
    assert 'qual-wip-tok' in t3b

    # 3. Truly unresolvable `cd "$MISSING_VAR"` before `./wip.sh` MUST still fail closed!
    bad_sh = kit / 'bad_cd.sh'
    bad_sh.write_text(
        '#!/usr/bin/env bash\n'
        'cd "$UNSET_TARGET_DIR"\n'
        './wip.sh --role coordinator\n',
        encoding='utf-8',
    )
    t4, _p4, f4 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {bad_sh}', str(wt), roots,
    )
    assert 'wt-wip-tok' not in t4
    assert any(sf['reason'] == 'unresolved_relative' and sf['script'] == './wip.sh' for sf in f4), f4


# -------------------- Deficiency #6: Opt-in Raw Binary Logit-Dump TTL Pruner --------------------


def test_deficiency6_logit_dump_ttl_pruner_preserves_receipts_guards_and_dry_run(cluster, monkeypatch):
    """End-to-end plan/apply test for `--class logit-dumps` (>=72h TTL):
    - Strictly opt-in (default `--class scraps` leaves logit dumps untouched; `--apply` requires `--plan-in`).
    - Dry-run (`--plan`) reports candidates and kept reasons and deletes NOTHING.
    - Prunes old (>72h) verified raw binary logit dumps (`logits.bin`, `*_logits.bin`, `*.logits.bin`,
      `rows.json`-verified `full/*.bin`, `rows/*.bin`, `dump/*.bin`, `dumps/*.bin`).
    - Strictly preserves ALL receipts (`.json`, `.jsonl`, `.log`, `.md`, `.png`, `.jpg`, `.csv`, `.txt`,
      `rows.json`, `meta.json`, `tokens.bin`, `.safetensors`, `.py`, non-dump `.bin`, protected top dirs).
    - Skips young (<72h), open-item ID, open-item body/comment/artifact data refs (without bare
      `2026/12` blanket pinning), active job refs, active `/proc` processes, Docker mounts, pins,
      symlinks, and mid-run inode/mtime TOCTOU mutations."""
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    work_data = state_dir / 'work/data'
    age_96h = FIXED_NOW.timestamp() - 96.0 * 3600.0
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    _seed_extended_pm_tables(cluster['db'])
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1211, 'closed fidelity', 'done', '', '', '')"
    )
    conn.execute(
        "INSERT INTO items (id, title, status, branch, worktree_path, body) "
        "VALUES (1777, 'open fidelity', 'in_progress', '', '', "
        "'Inspect data/2026/12 and data/2026/12/20/open-ref-run/dump for details')"
    )
    conn.execute(
        "INSERT INTO item_comments (item_id, author, body) "
        "VALUES (1777, 'agy', 'See work/data/2026/12/20/open-comment-run')"
    )
    conn.execute(
        "INSERT INTO artifacts (rel_path, item_id) "
        "VALUES ('work/data/2026/12/20/open-artifact-run/golden/windows/a00/logits.bin', 1777)"
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status, item_id) "
        "VALUES (45001, 'active-fid', 'u-45001.service', 'local', 'agy', ?, '[\"gpu0\"]', 'echo hi', 'running', 1212)",
        (str(work_data / '2026/12/20/active-job-run'),),
    )
    conn.commit()
    conn.close()

    # --- Reclaimable old (>72h) verified logit dumps + sibling receipts ---
    closed_run = work_data / '2026/12/20/glm54-1211'
    old_win_logits = _make_file(closed_run / 'golden/windows/a00/logits.bin', age=age_96h, content=b'L' * 8192)
    keep_win_tokens = _make_file(closed_run / 'golden/windows/a00/tokens.bin', age=age_96h, content=b'T' * 512)
    keep_win_meta = _make_file(closed_run / 'golden/windows/a00/meta.json', age=age_96h, content=b'{"id":"a00"}')

    old_named_logits1 = _make_file(closed_run / 'scores/p0_gen_logits.bin', age=age_96h, content=b'L' * 4096)
    old_named_logits2 = _make_file(closed_run / 'scores/eval.logits.bin', age=age_96h, content=b'L' * 4096)
    keep_scores_csv = _make_file(closed_run / 'scores/summary.csv', age=age_96h, content=b'a,b\n1,2\n')
    keep_scores_png = _make_file(closed_run / 'scores/plot.png', age=age_96h, content=b'\x89PNG\r\n')
    keep_scores_jpg = _make_file(closed_run / 'scores/frame.jpg', age=age_96h, content=b'\xff\xd8\xff')
    keep_scores_md = _make_file(closed_run / 'scores/notes.md', age=age_96h, content=b'# ok\n')
    keep_scores_txt = _make_file(closed_run / 'scores/verdict.txt', age=age_96h, content=b'PASS\n')
    keep_scores_log = _make_file(closed_run / 'scores/run.log', age=age_96h, content=b'done\n')

    # Verified `cuteafd.fidelity.rows/1` schema under `full/`
    old_full_a00 = _make_file(closed_run / 'full/a00.bin', age=age_96h, content=b'R' * 4096)
    old_full_legacy = _make_file(closed_run / 'full/legacy.bin', age=age_96h, content=b'R' * 4096)
    keep_full_rows_json = _make_file(
        closed_run / 'full/rows.json',
        age=age_96h,
        content=json.dumps({
            'schema': 'cuteafd.fidelity.rows/1',
            'kind': 'log_softmax',
            'windows': [{'id': 'a00', 'path': 'a00.bin'}, {'id': 'legacy', 'path': 'legacy.bin'}],
        }).encode(),
    )

    # `rows/*.bin` + sibling receipt
    old_rows_bin = _make_file(closed_run / 'rows/b01.bin', age=age_96h, content=b'R' * 4096)
    keep_rows_receipt = _make_file(closed_run / 'rows/receipt.json', age=age_96h, content=b'{"ok":true}')

    # `dump/*.bin` with sibling receipt (dir stays because receipt remains) and `dumps/*.bin` alone (dir rmdir'd)
    old_dump_with_rcpt = _make_file(closed_run / 'dump/layer0.bin', age=age_96h, content=b'D' * 4096)
    keep_dump_rcpt = _make_file(closed_run / 'dump/info.json', age=age_96h, content=b'{}')
    old_dumps_alone = _make_file(closed_run / 'dumps/raw0.bin', age=age_96h, content=b'D' * 4096)

    # Non-logit files that MUST NEVER be candidates at all
    keep_nonlogit_bin = _make_file(closed_run / 'misc/custom.bin', age=age_96h, content=b'M' * 4096)
    keep_weights = _make_file(closed_run / 'dump/model.safetensors', age=age_96h, content=b'W' * 4096)
    keep_gc_archive = _make_file(work_data / 'gc-archive/old/logits.bin', age=age_96h, content=b'A' * 4096)
    sym_target = _make_file(closed_run / 'misc/real_target.bin', age=age_96h, content=b'S' * 4096)
    sym_logits = closed_run / 'dump/symlink_logits.bin'
    os.symlink(sym_target, sym_logits)

    # --- Protected / skipped logit dumps ---
    young_logits = _make_file(work_data / '2026/12/20/young-run/dump/logits.bin', age=age_48h, content=b'Y' * 4096)
    open_id_logits = _make_file(work_data / '2026/12/20/run-1777-open/rows/a00.bin', age=age_96h, content=b'O' * 4096)
    open_body_logits = _make_file(work_data / '2026/12/20/open-ref-run/dump/a00.bin', age=age_96h, content=b'O' * 4096)
    open_comment_logits = _make_file(work_data / '2026/12/20/open-comment-run/rows/a00.bin', age=age_96h, content=b'O' * 4096)
    open_art_logits = _make_file(work_data / '2026/12/20/open-artifact-run/golden/windows/a00/logits.bin', age=age_96h, content=b'O' * 4096)
    active_job_logits = _make_file(work_data / '2026/12/20/active-job-run/dump/logits.bin', age=age_96h, content=b'J' * 4096)
    active_item_logits = _make_file(work_data / '2026/12/20/run-1212-active-job-item/dump/logits.bin', age=age_96h, content=b'J' * 4096)
    busy_proc_logits = _make_file(work_data / '2026/12/20/busy-proc-run/dump/logits.bin', age=age_96h, content=b'P' * 4096)
    pinned_logits = _make_file(work_data / '2026/12/20/pinned-run/dump/logits.bin', age=age_96h, content=b'E' * 4096)

    # TOCTOU test targets: eligible at --plan, mutated before --apply!
    toctou_inode = _make_file(closed_run / 'dump/toctou_inode.bin', age=age_96h, content=b'I' * 4096)
    toctou_young = _make_file(closed_run / 'dump/toctou_young.bin', age=age_96h, content=b'U' * 4096)

    # Pin `pinned-run` via valid evidence-pins.json entry referencing its work/data run path.
    (raptor_cache / 'builds/pinned-run').mkdir(parents=True, exist_ok=True)
    (raptor_cache / 'evidence-pins.json').write_text(
        json.dumps({
            'schema': 1,
            'pins': [{
                'path': 'builds/pinned-run',
                'owner': 'agy',
                'expires': '2026-12-20',
                'reason': 'hold 2026/12/20/pinned-run logit dump',
            }],
        }),
        encoding='utf-8',
    )

    # Simulate live `/proc` process holding `busy_proc_logits`.
    real_busy_path = agent.real(busy_proc_logits)
    monkeypatch.setattr(
        agent,
        '_scan_processes_detailed',
        lambda *_a, **_kw: ({real_busy_path: {99999}}, [], []),
    )
    monkeypatch.setattr(
        agent,
        '_proc_check_target',
        lambda target, **_kw: (
            ('in_use_by_process:pids=99999', [])
            if agent.real(target) == real_busy_path
            else ('', [])
        ),
    )

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_d6', cluster['tmp'] / 'dk_d6.json', [])
    run_local = lambda payload: agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    # 1. Default `--class scraps` MUST NOT touch or plan any logit dumps!
    ec_sc, rep_sc = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_sc == 0, rep_sc
    assert not any(c['kind'] == 'work_data_logit_dump' for c in rep_sc['hosts'][0]['candidates'])

    # 2. `--apply --class logit-dumps` without `--plan-in` MUST fail closed with ConfigError!
    with pytest.raises(mh.ConfigError, match='--plan-in'):
        mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='logit-dumps', older_than_hours=24.0, allow_busy=True,
            apply=True, actor='agy', now_utc=FIXED_NOW, local_runner=run_local,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )

    # 3. Dry-run (`--plan --class logit-dumps` with older_than_hours=24 -> enforces >=72h floor!)
    plan_file = cluster['tmp'] / 'logit_dumps_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=24.0, allow_busy=True,
        apply=False, plan_out=plan_file, now_utc=FIXED_NOW, local_runner=run_local,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    ph = rep_p['hosts'][0]
    expected_recl = {
        str(agent.real(p)) for p in (
            old_win_logits, old_named_logits1, old_named_logits2,
            old_full_a00, old_full_legacy, old_rows_bin,
            old_dump_with_rcpt, old_dumps_alone, toctou_inode, toctou_young,
        )
    }
    planned_targets = {c['target'] for c in ph['candidates']}
    assert planned_targets == expected_recl, (planned_targets ^ expected_recl)
    assert all(c['kind'] == 'work_data_logit_dump' and c['cleanup_class'] == 'logit-dumps' for c in ph['candidates'])
    # Dry-run NEVER deletes!
    for p in (old_win_logits, old_full_a00, old_dumps_alone):
        assert p.is_file()

    kept_by_tgt = {k['target']: k for k in ph['kept']}
    assert any('within_logit_dump_ttl_window' in r for r in kept_by_tgt[str(agent.real(young_logits))]['reasons'])
    assert 'active_open_item:#1777' in kept_by_tgt[str(agent.real(open_id_logits))]['reasons']
    assert any('active_open_item_data_ref:' in r for r in kept_by_tgt[str(agent.real(open_body_logits))]['reasons'])
    assert any('active_open_item_data_ref:' in r for r in kept_by_tgt[str(agent.real(open_comment_logits))]['reasons'])
    assert any('active_open_item_data_ref:' in r for r in kept_by_tgt[str(agent.real(open_art_logits))]['reasons'])
    assert any('referenced_by_active_job:#45001' in r for r in kept_by_tgt[str(agent.real(active_job_logits))]['reasons'])
    assert 'active_item:#1212' in kept_by_tgt[str(agent.real(active_item_logits))]['reasons']
    assert any('in_use_by_process' in r for r in kept_by_tgt[str(agent.real(busy_proc_logits))]['reasons'])
    assert any('evidence_pin:agy' in r for r in kept_by_tgt[str(agent.real(pinned_logits))]['reasons'])
    # Receipts, non-dump bins, protected dirs, and symlinks are NOT even candidates!
    for never_seen in (keep_nonlogit_bin, keep_weights, keep_gc_archive, sym_target):
        assert str(agent.real(never_seen)) not in planned_targets
        assert str(agent.real(never_seen)) not in kept_by_tgt

    # 4. Mutate TOCTOU files between --plan and --apply:
    #    - Replace `toctou_inode` with a new file (new inode, same old mtime)
    #    - Refresh `toctou_young` mtime to 1h ago (<72h)
    toctou_inode.unlink()
    _make_file(toctou_inode, age=age_96h, content=b'NEW_INODE' * 512)
    os.utime(toctou_young, (FIXED_NOW.timestamp() - 3600, FIXED_NOW.timestamp() - 3600))

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='logit-dumps', older_than_hours=24.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1), local_runner=run_local,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []

    # Verified old dumps pruned; emptied `dumps/` removed; `dump/` with receipt survives!
    for deleted in (
        old_win_logits, old_named_logits1, old_named_logits2,
        old_full_a00, old_full_legacy, old_rows_bin, old_dump_with_rcpt, old_dumps_alone,
    ):
        assert not deleted.exists(), f'expected pruned: {deleted}'
    assert not (closed_run / 'dumps').exists(), 'emptied dumps/ dir with no receipts should be rmdir-ed'
    assert (closed_run / 'dump').is_dir(), 'dump/ containing sibling receipt must stay'

    # EVERY receipt, non-logit file, protected dump, symlink, and TOCTOU target MUST survive!
    for survivor in (
        keep_win_tokens, keep_win_meta, keep_scores_csv, keep_scores_png, keep_scores_jpg,
        keep_scores_md, keep_scores_txt, keep_scores_log, keep_full_rows_json,
        keep_rows_receipt, keep_dump_rcpt, keep_nonlogit_bin, keep_weights,
        keep_gc_archive, sym_target, young_logits, open_id_logits, open_body_logits,
        open_comment_logits, open_art_logits, active_job_logits, active_item_logits, busy_proc_logits,
        pinned_logits, toctou_inode, toctou_young,
    ):
        assert survivor.is_file(), f'expected survivor: {survivor}'
    assert sym_logits.is_symlink()

    kept_a = {k['target']: k['reasons'] for k in rep_a['hosts'][0]['kept']}
    assert 'rechecked:inode_changed_since_plan' in kept_a[str(agent.real(toctou_inode))]
    assert any('within_logit_dump_ttl_window' in r for r in kept_a[str(agent.real(toctou_young))])

    # Fsynced delete_intent + delete_result audit rows written for every pruned logit dump!
    audit_rows = [json.loads(line) for line in (raptor_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    ld_intents = [r for r in audit_rows if r.get('event') == 'gc.delete_intent' and r.get('kind') == 'work_data_logit_dump']
    ld_results = [r for r in audit_rows if r.get('event') == 'gc.delete_result' and r.get('kind') == 'work_data_logit_dump']
    assert len(ld_intents) == 8 and len(ld_results) == 8
    assert all(r['result'] == 'removed' for r in ld_results)


def test_deficiency6_cli_accepts_logit_dumps_class_and_requires_plan_in_on_apply(cluster):
    res = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--hosts', 'local',
            '--class', 'logit-dumps',
            '--apply',
            '--root', str(cluster['raptor_cache']),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
        ],
        capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 2
    assert '--plan-in' in (res.stderr + res.stdout)
