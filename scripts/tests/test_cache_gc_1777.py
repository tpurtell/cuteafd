"""Dedicated unit tests for Item #1777 Part A (Deficiency #5): host-scoped
`active_script_scan_incomplete` and sound shell resolution.

Covers:
1. Scoped host blocking for completely-read scripts (`missing_scoped_py` only,
   `top_level_failure=False`, zero multi-host or variable-targeted SSH cues) under
   single-host and pool locks (`gpu:N`, `sparks:N`, `lan_seeds:N`, `maxq-build`):
   blocks affected host(s) fail-closed for Docker images, Docker build-cache, and
   WIP containers/roots while allowing unrelated hosts to GC; blank or unrecognized
   `jobs.host` (`''`, `'mystery-box'`), empty/unknown locks, unknown failure reasons,
   multi-host cues, and variable-targeted `ssh`/`scp`/`rsync` (`ssh "$TARGET" ...`)
   stay globally fail-closed (`scope_hosts is None`).
2. Review #6238 Finding #9: an unreadable or uninspected script (`/tmp/.../outside.sh`
   that does `ssh kakapo ... wip.sh`, chmod-000 unreadable script, FIFO, missing,
   truncated, unresolved relative) MUST NEVER be scoped by an advisory lock like
   `["gpu1"]` or `["gpu:1"]` — it stays globally fail-closed (`scope_hosts is None`)
   across ALL hosts, protecting `kakapo`'s WIP folder and Docker state.
3. Sound shell path resolution: workdir-relative `./wip.sh`, relative `workdir='.'`
   (without permitting `../` escape outside allowed roots), `$(realpath ...)` /
   `$(readlink -f ...)`, and `${VAR:?msg}` / `${1:?msg}` (including spaces in msg).
4. Review #6238 Finding #10: `case` blocks NEVER guess an active arm — ALL `case`
   arms are scanned conservatively, including behind `if/else`, `elif`,
   `[ ] && X=`, `${MODE:-a}`, `for` loops, single-line `case`, `do case`, subshells
   inside `case`, and `case` inside subshells, protecting WIP references in every arm.
"""
from __future__ import annotations

import datetime as dt
import os
from pathlib import Path
import sqlite3
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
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


def _setup_three_host_docker_and_wip(cluster, monkeypatch, *, tag: str):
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
        wr = hcache / f'builds/wip-{tag}-{hname}'
        _make_file(wr / 'slots/s1/META.json', age=age_72h_ts)
        _backdate_tree(wr, age=age_72h_ts)
        host_roots[hname] = wr
        ctr = _container_obj(
            cid_char * 64, f'cuteafd-{role_tok}-wip-{tag}-{hname}',
            running=False, created=old_72h_iso, started=old_72h_iso, finished=old_72h_iso,
            wip_mount=wr, wip_instance=f'{tag}-{hname}',
        )
        stale_img = {
            'Id': 'sha256:' + img_byte * 32,
            'RepoTags': [f'cuteafd-ergo-stale-{tag}-{hname}:v1'],
            'RepoDigests': [],
            'Created': old_72h_iso,
            'Parent': '',
            'Size': 80_000_000,
        }
        bc_recs = [
            {
                'ID': f'bc-{tag}-{hname}', 'InUse': 'false', 'Shared': 'false', 'Size': '1.0GB',
                'CreatedAt': '2026-12-06 00:00:00 +0000 UTC',
                'LastUsedAt': '2026-12-06 01:00:00 +0000 UTC',
            },
        ]
        fake_dks[hname] = _make_fake_docker(
            cluster['tmp'] / f'dk_{tag}_{hname}_bin',
            cluster['tmp'] / f'dk_{tag}_{hname}.json',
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

    return host_roots, run_local, run_remote


def test_deficiency5_scoped_complete_script_blocks_affected_host_only_including_docker_gc(cluster, monkeypatch):
    """A completely-read coordinator script whose only failure is `missing_scoped_py` holding
    pool lock `["gpu:2"]` blocks Docker image/build-cache AND WIP container/root removal on
    `raptor` fail-closed while allowing unrelated hosts (`maxq`, `kakapo`) to reclaim stale
    Docker images and WIP state; blank or unrecognized `jobs.host` stays globally fail-closed."""
    raptor_cache = cluster['raptor_cache']
    host_roots, run_local, run_remote = _setup_three_host_docker_and_wip(
        cluster, monkeypatch, tag='scoped',
    )

    work_dir = raptor_cache.parent / 'work/data/2027/01/01/d5-scoped-complete'
    work_dir.mkdir(parents=True, exist_ok=True)
    wrapper_sh = work_dir / 'card_local.sh'
    wrapper_sh.write_text('#!/usr/bin/env bash\npython3 "$3"\n', encoding='utf-8')

    # Completely-read wrapper with missing bare `.py` arg -> `missing_scoped_py`, holding pool lock `["gpu:2"]`.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (17771, 'raptor-scoped-py', 'u-17771.service', 'local', 'agy', ?, '[\"gpu:2\"]', ?, 'running')",
        (str(work_dir), f'bash {wrapper_sh} 0 3000 missing_helper.py'),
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
    sf0 = rep_dk['liveness']['script_scan_failures'][0]
    assert sf0['reason'] == 'missing_scoped_py', sf0
    assert sf0['scope_hosts'] == ['raptor'], sf0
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
        assert f'cuteafd-{role_tok}-wip-scoped-{free_host}' in cands, by_h_sc[free_host]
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


def test_deficiency5_unreadable_or_outside_script_stays_globally_fail_closed_under_single_host_lock(
    cluster, monkeypatch, tmp_path,
):
    """Review #6238 Finding #9 regression:
    A job holding ONLY `["gpu1"]` or `["gpu:1"]` whose script could NOT be read completely
    (e.g. `/tmp/.../outside.sh` doing `ssh kakapo ... wip.sh`, chmod-000 unreadable script,
    missing script, FIFO, truncated, or unresolved relative) MUST NEVER be scoped by its
    advisory lock — it stays globally fail-closed (`scope_hosts is None`) across ALL hosts,
    protecting `kakapo`'s WIP folder and Docker images/build-cache!"""
    raptor_cache = cluster['raptor_cache']
    host_roots, run_local, run_remote = _setup_three_host_docker_and_wip(
        cluster, monkeypatch, tag='unread',
    )

    outside_dir = tmp_path / 'outside-root'
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_sh = outside_dir / 'outside.sh'
    outside_sh.write_text(
        '#!/usr/bin/env bash\n'
        'ssh kakapo "cd ~/Developer/cuteafd && WIP_INSTANCE=unread-kakapo ./wip.sh"\n',
        encoding='utf-8',
    )

    work_dir = raptor_cache.parent / 'work/data/2027/01/01/d5-unreadable'
    work_dir.mkdir(parents=True, exist_ok=True)
    unreadable_sh = work_dir / 'unreadable.sh'
    unreadable_sh.write_text('#!/usr/bin/env bash\nssh kakapo true\n', encoding='utf-8')
    os.chmod(unreadable_sh, 0o000)

    try:
        for job_id, lock_json, cmd, expected_reason in (
            (17781, '["gpu1"]', f'bash {outside_sh}', 'outside_allowed_roots'),
            (17782, '["gpu:1"]', f'bash {outside_sh}', 'outside_allowed_roots'),
            (17783, '["gpu1"]', f'bash {unreadable_sh}', 'unreadable'),
            (17784, '["gpu:1"]', f'bash {work_dir / "missing.sh"}', 'missing'),
        ):
            conn = sqlite3.connect(str(cluster['db']))
            conn.execute('DELETE FROM jobs')
            conn.execute(
                "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
                "VALUES (?, 'raptor-unread', ?, 'local', 'agy', ?, ?, ?, 'running')",
                (job_id, f'u-{job_id}.service', str(cluster['repo']), lock_json, cmd),
            )
            conn.commit()
            conn.close()

            for cleanup_class, older_h in (('scraps', 24.0), ('docker', 48.0)):
                ec, rep = mh.run_multihost_gc(
                    cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
                    cleanup_class=cleanup_class, older_than_hours=older_h, allow_busy=True, apply=False,
                    now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
                    pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
                )
                assert ec == 0, (job_id, cleanup_class, rep)
                assert rep['liveness']['wip_slot_removal_blocked'] is True, (job_id, cleanup_class, rep)
                sfs = rep['liveness']['script_scan_failures']
                assert sfs and any(sf['reason'] == expected_reason for sf in sfs), (job_id, sfs)
                assert all(sf['scope_hosts'] is None for sf in sfs), (job_id, sfs)
                by_h = {h['host']: h for h in rep['hosts']}
                for hname in ('raptor', 'kakapo', 'maxq'):
                    assert by_h[hname]['candidates'] == [], (job_id, cleanup_class, hname, by_h[hname])
                if cleanup_class == 'scraps':
                    kept_k = {k['target']: k['reasons'] for k in by_h['kakapo']['kept']}
                    assert any(
                        f'wip_liveness_incomplete:#{job_id}' in r
                        for r in kept_k[str(agent.real(host_roots['kakapo']))]
                    ), kept_k
    finally:
        os.chmod(unreadable_sh, 0o600)

    # Every uninspected failure reason, top_level_failure=True, mixed missing_scoped_py+uninspected,
    # empty reason, and unknown future reason MUST return None even with explicit single-host lock.
    inv = mh.load_cluster_inventory(cluster['config'])
    for reason in sorted(mh._UNINSPECTED_EXEC_SCAN_REASONS | {'', 'brand_new_unknown_error'}):
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=['gpu:1'], command='bash /tmp/outside.sh', workdir='/tmp',
            failures=[{'script': '/tmp/outside.sh', 'reason': reason}], raw_host='local',
        ) is None, reason
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu:1'], command='bash card.sh x.py', workdir='/tmp',
        scan_meta={'top_level_failure': True, 'scanned_texts': ['bash card.sh x.py']},
        failures=[{'script': 'x.py', 'reason': 'missing_scoped_py'}], raw_host='local',
    ) is None
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu:1'], command='bash card.sh x.py', workdir='/tmp',
        scan_meta={'top_level_failure': False, 'scanned_texts': ['bash card.sh x.py']},
        failures=[
            {'script': 'x.py', 'reason': 'missing_scoped_py'},
            {'script': '/tmp/outside.sh', 'reason': 'outside_allowed_roots'},
        ],
        raw_host='local',
    ) is None


def test_deficiency5_ssh_variable_host_and_pool_locks_scoping(cluster, monkeypatch):
    """Pool locks (`gpu:N`, `sparks:N`, `lan_seeds:N`, `maxq-build`) scope completely-read
    scripts cleanly, while variable-targeted `ssh`/`scp`/`rsync` (planted-fault regression!),
    multi-host cues, empty/unknown/zero locks, and unknown hosts stay globally fail-closed."""
    inv = mh.load_cluster_inventory(cluster['config'])
    scoped_py_fail = [{'script': 'missing_helper.py', 'reason': 'missing_scoped_py'}]
    clean_meta = {'top_level_failure': False, 'scanned_texts': ['#!/usr/bin/env bash\npython3 "$1"\n']}

    # 1. Valid pool & host locks with completely-read script (`missing_scoped_py`).
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu:1'], command='bash card.sh missing_helper.py', workdir='/tmp',
        scan_meta=clean_meta, failures=scoped_py_fail, raw_host='local',
    ) == ['raptor']
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['maxq-build'], command='bash card.sh missing_helper.py', workdir='/tmp',
        scan_meta=clean_meta, failures=scoped_py_fail, raw_host='raptor',
    ) == ['maxq', 'raptor']
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['lan_seeds:1'], command='bash card.sh missing_helper.py', workdir='/tmp',
        scan_meta=clean_meta, failures=scoped_py_fail, raw_host='raptor',
    ) == ['cassowary', 'kakapo', 'raptor']
    sparks_scope = mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['sparks:2'], command='bash card.sh missing_helper.py', workdir='/tmp',
        scan_meta=clean_meta, failures=scoped_py_fail, raw_host='raptor',
    )
    assert sparks_scope is not None
    assert 'maxq' not in sparks_scope
    assert {'raptor', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'}.issubset(set(sparks_scope))

    # Literal remote host in ssh (no variable) expands scope to include that host, not others.
    literal_ssh_meta = {'top_level_failure': False, 'scanned_texts': ['ssh kakapo echo ok\npython3 "$1"\n']}
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu1'], command='bash card.sh missing_helper.py', workdir='/tmp',
        scan_meta=literal_ssh_meta, failures=scoped_py_fail, raw_host='raptor',
    ) == ['kakapo', 'raptor']

    # 2. Planted-fault regression: ssh/scp/rsync to a variable host MUST fail closed globally (`None`)!
    for ssh_cmd in (
        'ssh "$TARGET" echo ok',
        'ssh -o BatchMode=yes "${HOST}" true',
        'ssh \\\n  "$TARGET" true',
        'ssh `cat host.txt` true',
        'scp "$TARGET:/tmp/a" .',
        'rsync -a . "$TARGET:/tmp/b"',
    ):
        ssh_body = f'{ssh_cmd}\npython3 "$3"\n'
        var_ssh_meta = {'top_level_failure': False, 'scanned_texts': [ssh_body]}
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=['gpu1'], command='bash card.sh 0 3000 missing_helper.py', workdir='/tmp',
            scan_meta=var_ssh_meta, failures=scoped_py_fail, raw_host='raptor',
        ) is None, ssh_cmd
        # Also when present directly in `command` with scoped failure.
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=['gpu1'], command=ssh_cmd, workdir='/tmp',
            failures=scoped_py_fail, raw_host='raptor',
        ) is None, ssh_cmd

    # 3. Unknown/blank host, zero/malformed/unknown/empty locks, multi-host cues -> None!
    for bad_kwargs in (
        dict(jlocks=['gpu1'], command='bash card.sh x.py', raw_host=''),
        dict(jlocks=['gpu1'], command='bash card.sh x.py', raw_host='mystery-box'),
        dict(jlocks=['mystery-lock'], command='bash card.sh x.py', raw_host='raptor'),
        dict(jlocks=['gpu:0'], command='bash card.sh x.py', raw_host='raptor'),
        dict(jlocks=['sparks:0'], command='bash card.sh x.py', raw_host='raptor'),
        dict(jlocks=['lan_seeds:0'], command='bash card.sh x.py', raw_host='raptor'),
        dict(jlocks=[], command='bash card.sh x.py', raw_host='raptor'),
        dict(jlocks=['gpu1'], command='bash card.sh --sparks ostrich x.py', raw_host='raptor'),
    ):
        assert mh._infer_coordinator_job_scope_hosts(
            inv, workdir='/tmp', scan_meta=clean_meta, failures=scoped_py_fail, **bad_kwargs,
        ) is None, bad_kwargs

    # 4. End-to-end DB test: completely-read wrapper holding `["gpu1"]` that does `ssh "$TARGET" ...`
    #    with `missing_scoped_py` MUST stay globally fail-closed and protect kakapo!
    raptor_cache = cluster['raptor_cache']
    _host_roots, run_local, run_remote = _setup_three_host_docker_and_wip(
        cluster, monkeypatch, tag='varssh',
    )
    work_dir = raptor_cache.parent / 'work/data/2027/01/01/d5-varssh'
    work_dir.mkdir(parents=True, exist_ok=True)
    varssh_sh = work_dir / 'varssh.sh'
    varssh_sh.write_text(
        '#!/usr/bin/env bash\n'
        'TARGET=kakapo\n'
        'ssh "$TARGET" "echo hi"\n'
        'python3 "$3"\n',
        encoding='utf-8',
    )
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (17789, 'raptor-varssh', 'u-17789.service', 'local', 'agy', ?, '[\"gpu1\"]', ?, 'running')",
        (str(work_dir), f'bash {varssh_sh} 0 3000 missing_helper.py'),
    )
    conn.commit()
    conn.close()
    ec_vs, rep_vs = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_vs == 0, rep_vs
    assert rep_vs['liveness']['wip_slot_removal_blocked'] is True
    assert all(sf['scope_hosts'] is None for sf in rep_vs['liveness']['script_scan_failures'])
    for h_rep in rep_vs['hosts']:
        assert h_rep['candidates'] == [], h_rep


def test_deficiency5_relative_wip_sh_realpath_and_param_error_resolve_cleanly(tmp_path):
    """Valid workdir-relative `./wip.sh`, relative `workdir='.'`, `$(realpath ...)`,
    `$(readlink -f ...)`, and `${VAR:?msg}` (including spaces in error text) resolve cleanly
    with 0 scan failures, while relative `../` workdir escape and unresolvable `cd "$UNKNOWN"`
    still fail closed."""
    repo = tmp_path / 'repo'
    state = repo / 'peerswarm.state'
    wt = state / 'peers/codex/tasks/wt-1777'
    kit = state / 'work/data/2027/01/01/kit-1777'
    outside = tmp_path / 'outside'
    outside.mkdir(parents=True)
    (outside / 'wip.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=outside-tok\n', encoding='utf-8')
    (repo / 'scripts/lib').mkdir(parents=True)
    (repo / 'scripts/lib/release-common.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (repo / 'wip.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=root-wip-tok\n', encoding='utf-8')
    wt.mkdir(parents=True)
    (wt / 'wip.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=wt-wip-tok\n', encoding='utf-8')
    kit.mkdir(parents=True)

    roots = (Path(os.path.realpath(repo)), Path(os.path.realpath(state)))

    # 1. Direct relative `./wip.sh` against explicit workdir and against relative `workdir='.'`.
    t1, _p1, f1 = agent._extract_wip_tokens_and_paths_from_job('./wip.sh --role coordinator', str(wt), roots)
    assert f1 == [], f1
    assert 'wt-wip-tok' in t1

    t2, _p2, f2 = agent._extract_wip_tokens_and_paths_from_job('./wip.sh --role coordinator', '.', roots)
    assert f2 == [], f2
    assert 'root-wip-tok' in t2

    # 1b. Relative `workdir='../outside'` MUST NOT escape base allowed roots!
    t_esc, _p_esc, f_esc = agent._extract_wip_tokens_and_paths_from_job(
        './wip.sh --role coordinator', '../outside', roots,
    )
    assert 'outside-tok' not in t_esc
    assert f_esc, 'expected relative workdir escape to fail closed'

    # 2. `$(dirname "$(realpath "$0")")`, `$(realpath "$kit/../../../../../..")`,
    #    `$(readlink -f "$state/peers/codex/tasks/$worktree")`, and `${1:?baseline or candidate}` (with spaces).
    build_sh = kit / 'build.sh'
    build_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'state=$(realpath "$kit/../../../../../..")\n'
        'arm=${1:?baseline or candidate}\n'
        'target=$(readlink -f "$state/peers/codex/tasks/$arm")\n'
        'cd "$target"\n'
        'nice -n 19 ./wip.sh --role coordinator\n',
        encoding='utf-8',
    )
    t3, _p3, f3 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {build_sh} wt-1777', str(wt), roots,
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
    t3b, _p3b, f3b = agent._extract_wip_tokens_and_paths_from_job(f'bash {qual_sh}', str(wt), roots)
    assert f3b == [], f3b
    assert 'qual-wip-tok' in t3b

    # 3. Truly unresolvable `cd "$MISSING_VAR"` before `./wip.sh` or relative `$(realpath ...)` MUST fail closed!
    bad_sh = kit / 'bad_cd.sh'
    bad_sh.write_text(
        '#!/usr/bin/env bash\n'
        'cd "$UNSET_TARGET_DIR"\n'
        'Q=$(realpath scripts/qualify/q.py)\n'
        './wip.sh --role coordinator\n',
        encoding='utf-8',
    )
    t4, _p4, f4 = agent._extract_wip_tokens_and_paths_from_job(f'bash {bad_sh}', str(wt), roots)
    assert 'wt-wip-tok' not in t4
    assert 'qual-wip-tok' not in t4
    assert any(sf['reason'] == 'unresolved_relative' and sf['script'] == './wip.sh' for sf in f4), f4


def test_deficiency5_case_scans_all_arms_conservatively_behind_if_else(cluster, monkeypatch):
    """Review #6238 Finding #10 regression:
    `case` MUST scan ALL arms conservatively (never guessing an arm from last assignment!).
    Reproduces Claude's end-to-end `if/else` + `case` scenario where last static assignment
    was `MODE=b` while runtime runs `MODE=a`: arm `a)`'s script and WIP root MUST stay
    protected on `raptor`, alongside `elif`, `[ ] && X=`, `${MODE:-a}`, single-line `case`,
    `do case`, subshell inside `case`, and `case` inside subshell."""
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    kit = state_dir / 'work/data/2027/01/01/d5-case-all-arms'
    kit.mkdir(parents=True, exist_ok=True)
    roots = (Path(os.path.realpath(cluster['repo'])), Path(os.path.realpath(state_dir)))

    (kit / 'arm_a.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-arm-a-alive\n', encoding='utf-8')
    (kit / 'arm_b.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-arm-b-alive\n', encoding='utf-8')
    (kit / 'arm_c.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-arm-c-alive\n', encoding='utf-8')
    (kit / 'arm_d.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-arm-d-alive\n', encoding='utf-8')
    (kit / 'arm_e.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-arm-e-alive\n', encoding='utf-8')

    # 1. Multi-line `if/else` setting MODE=b after MODE=a -> `case "$MODE"` MUST scan BOTH a) and b)!
    if_else_sh = kit / 'if_else_case.sh'
    if_else_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'MODE=a\n'
        'if [ -f /definitely/nonexistent/flag ]; then\n'
        '  MODE=b\n'
        'fi\n'
        'case "$MODE" in\n'
        '  a)\n'
        '    bash "$kit/arm_a.sh"\n'
        '    ;;\n'
        '  b)\n'
        '    bash "$kit/arm_b.sh"\n'
        '    ;;\n'
        'esac\n',
        encoding='utf-8',
    )
    toks1, _p1, fails1 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {if_else_sh}', str(kit), roots,
    )
    assert fails1 == [], fails1
    assert 'case-arm-a-alive' in toks1, toks1
    assert 'case-arm-b-alive' in toks1, toks1

    # 2. Single-line `case`, `do case ... esac`, `[ ] && MODE=`, subshell in case, case in subshell
    #    (verifying subshell cwd restores cleanly after `(case ... esac)`!).
    sub_e = kit / 'sub_e'
    sub_e.mkdir(parents=True, exist_ok=True)
    (sub_e / 'inner_e.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-arm-e-alive\n', encoding='utf-8')
    (kit / 'after_sub.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=case-after-sub-alive\n', encoding='utf-8')
    tricky_sh = kit / 'tricky_case.sh'
    tricky_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'MODE=c; [ -f /nonexistent ] && MODE=b\n'
        'case "${MODE:-c}" in c) (cd "$kit" && bash ./arm_c.sh) ;; b) bash "$kit/arm_b.sh" ;; esac\n'
        'for x in d e; do case "$x" in d) bash "$kit/arm_d.sh" ;; esac; done\n'
        '(case "$MODE" in a) bash "$kit/arm_a.sh" ;; e) cd "$kit/sub_e" && ./inner_e.sh ;; esac); ./after_sub.sh\n',
        encoding='utf-8',
    )
    toks2, _p2, fails2 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {tricky_sh}', str(kit), roots,
    )
    assert fails2 == [], fails2
    for expected in (
        'case-arm-a-alive', 'case-arm-b-alive', 'case-arm-c-alive',
        'case-arm-d-alive', 'case-arm-e-alive', 'case-after-sub-alive',
    ):
        assert expected in toks2, (expected, toks2)

    # 3. End-to-end multihost GC check: running job on raptor executing `if_else_case.sh` MUST
    #    protect `builds/wip-case-arm-a-alive` and its container (the arm NOT matching last static assignment)!
    age_72h_ts = FIXED_NOW.timestamp() - 72.0 * 3600.0
    old_72h_iso = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    monkeypatch.setattr(agent, '_active_docker_build_pids', lambda *a, **kw: [])

    wr_a = raptor_cache / 'builds/wip-case-arm-a-alive'
    wr_dead = raptor_cache / 'builds/wip-case-dead-other'
    for wr in (wr_a, wr_dead):
        _make_file(wr / 'slots/s1/META.json', age=age_72h_ts)
        _backdate_tree(wr, age=age_72h_ts)
    ctr_a = _container_obj(
        'd' * 64, 'cuteafd-coordinator-wip-case-arm-a-alive',
        running=False, created=old_72h_iso, started=old_72h_iso, finished=old_72h_iso,
        wip_mount=wr_a, wip_instance='case-arm-a-alive',
    )
    ctr_dead = _container_obj(
        'e' * 64, 'cuteafd-coordinator-wip-case-dead-other',
        running=False, created=old_72h_iso, started=old_72h_iso, finished=old_72h_iso,
        wip_mount=wr_dead, wip_instance='case-dead-other',
    )
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_case_all_bin',
        cluster['tmp'] / 'dk_case_all.json',
        [ctr_a, ctr_dead],
    )

    def run_local(payload: dict) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(raptor_cache),
            'docker_bin': str(fake_dk),
        })

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (17790, 'case-all-arms-job', 'u-17790.service', 'local', 'agy', ?, '[\"gpu1\"]', ?, 'running')",
        (str(kit), f'bash {if_else_sh}'),
    )
    conn.commit()
    conn.close()

    ec_ca, rep_ca = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_ca == 0, rep_ca
    assert rep_ca['liveness']['script_scan_failures'] == []
    rap_rep = rep_ca['hosts'][0]
    cand_targets = {c['target'] for c in rap_rep['candidates']}
    kept_targets = {k['target'] for k in rap_rep['kept']}
    assert 'cuteafd-coordinator-wip-case-arm-a-alive' not in cand_targets
    assert str(agent.real(wr_a)) not in cand_targets
    assert 'cuteafd-coordinator-wip-case-arm-a-alive' in kept_targets
    assert str(agent.real(wr_a)) in kept_targets
    assert 'cuteafd-coordinator-wip-case-dead-other' in cand_targets
    assert str(agent.real(wr_dead)) in cand_targets
