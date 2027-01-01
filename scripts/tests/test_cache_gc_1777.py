"""Dedicated unit tests for Item #1777 Part A (Deficiency #5): host-scoped
`active_script_scan_incomplete` and sound shell resolution.

Covers:
1. Review #6245 Finding #2: `missing_scoped_py` is unread Python code and MUST NEVER be
   narrowed on an advisory resource lock (`gpu0`, `gpu:1`, `gpu:2`, `sparks:N`,
   `lan_seeds:N`, `maxq-build`) — protects `kakapo` and `maxq` fail-closed across ALL
   hosts for missing `.py` alone, `subprocess.run(['ssh', h])`, and
   `peerswarm job run --host "$H"`; non-script remote-host job metadata (`jobs.host`)
   still scopes host-local failures cleanly; blank/unrecognized `jobs.host` and unknown
   hosts on leases (`mh:2524`) stay globally fail-closed (`scope_hosts is None`).
2. Review #6238 Finding #9: an unreadable or uninspected script (`/tmp/.../outside.sh`
   that does `ssh kakapo ... wip.sh`, chmod-000 unreadable script, FIFO, missing,
   truncated, unresolved relative) MUST NEVER be scoped by an advisory lock like
   `["gpu1"]` or `["gpu:1"]` — it stays globally fail-closed (`scope_hosts is None`)
   across ALL hosts, protecting `kakapo`'s WIP folder and Docker state.
3. Sound shell path resolution: workdir-relative `./wip.sh`, relative `workdir='.'`
   (without permitting `../` escape outside allowed roots), `$(realpath ...)` /
   `$(readlink -f ...)`, `${VAR:?msg}` / `${1:?msg}` (including spaces in msg), and
   `$(realpath "$UNRESOLVED_VAR/foo")` failing closed with an unresolved variable.
4. Review #6238 Finding #10: `case` blocks NEVER guess an active arm — ALL `case`
   arms are scanned conservatively, including behind `if/else`, `elif`,
   `[ ] && X=`, `${MODE:-a}`, `for` loops, single-line `case`, `do case`, subshells
   inside `case`, and `case` inside subshells, protecting WIP references in every arm.
5. Review #6245 Finding #1: variables assigned different values across branches
   (`case`, `if/elif/else`, single-branch `if`, `[ ] && VAR=...`, `for` loops, and
   `T=$(realpath ./a.sh)` vs `T=$(realpath ./b.sh)`) NEVER silently pick only the last
   branch — they become unknown/ambiguous after the branch and fail closed, protecting
   the running job's WIP folder end-to-end.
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


def test_deficiency5_missing_scoped_py_stays_globally_fail_closed_and_remote_host_scopes(cluster, monkeypatch):
    """Review #6245 Finding #2 regression:
    - `missing_scoped_py` is unread Python code and MUST NEVER be narrowed by an advisory lock
      (`gpu:1`, `gpu:2`, `gpu0`): missing `.py` alone, `subprocess.run(['ssh', h])`, and
      `peerswarm job run --host "$H"` all stay `scope_hosts=None`, protecting `kakapo` and `maxq`
      for BOTH Docker images/build-cache AND WIP containers/roots!
    - Genuine remote-host job metadata (`jobs.host='kakapo'`) still scopes its host-local scan
      failure to `['kakapo']`, protecting `kakapo` while allowing unrelated hosts to GC.
    - Blank (`''`) and unrecognized (`'mystery-box'`) `jobs.host` stay globally fail-closed."""
    raptor_cache = cluster['raptor_cache']
    host_roots, run_local, run_remote = _setup_three_host_docker_and_wip(
        cluster, monkeypatch, tag='scopedpy',
    )

    work_dir = raptor_cache.parent / 'work/data/2027/01/01/d5-scoped-py'
    work_dir.mkdir(parents=True, exist_ok=True)
    plain_sh = work_dir / 'plain.sh'
    plain_sh.write_text('#!/usr/bin/env bash\npython3 "$3"\n', encoding='utf-8')
    py_list_ssh_sh = work_dir / 'py_list_ssh.sh'
    py_list_ssh_sh.write_text(
        '#!/usr/bin/env bash\n'
        'python3 -c "import subprocess; h = \'ka\' + \'kapo\'; subprocess.run([\'ssh\', h, \'true\'])"\n'
        'python3 "$3"\n',
        encoding='utf-8',
    )
    job_run_host_sh = work_dir / 'job_run_host.sh'
    job_run_host_sh.write_text(
        '#!/usr/bin/env bash\n'
        'H=ka; H="${H}kapo"\n'
        'peerswarm job run --host "$H" -- true\n'
        'python3 "$3"\n',
        encoding='utf-8',
    )

    # 1. ALL THREE Review #6245 #2 cases (missing .py alone, ssh in a list, job run --host) under
    #    `gpu:1` AND `gpu0` MUST keep `scope_hosts is None` and protect kakapo & maxq!
    for job_id, lock_json, wrapper_sh in (
        (17771, '["gpu:1"]', plain_sh),
        (17772, '["gpu0"]', plain_sh),
        (17773, '["gpu:1"]', py_list_ssh_sh),
        (17774, '["gpu:1"]', job_run_host_sh),
    ):
        conn = sqlite3.connect(str(cluster['db']))
        conn.execute('DELETE FROM jobs')
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
            "VALUES (?, 'raptor-scoped-py', ?, 'local', 'agy', ?, ?, ?, 'running')",
            (job_id, f'u-{job_id}.service', str(work_dir), lock_json, f'bash {wrapper_sh} 0 3000 missing_helper.py'),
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
            assert rep['liveness']['wip_slot_removal_blocked'] is True
            sfs = rep['liveness']['script_scan_failures']
            assert len(sfs) == 1 and sfs[0]['reason'] == 'missing_scoped_py', (job_id, sfs)
            assert sfs[0]['scope_hosts'] is None, (job_id, sfs)
            by_h = {h['host']: h for h in rep['hosts']}
            for hname in ('raptor', 'kakapo', 'maxq'):
                assert by_h[hname]['candidates'] == [], (job_id, cleanup_class, hname, by_h[hname])
            if cleanup_class == 'scraps':
                kept_k = {k['target']: k['reasons'] for k in by_h['kakapo']['kept']}
                assert any(
                    f'wip_liveness_incomplete:#{job_id}(missing_scoped_py:' in r
                    for r in kept_k[str(agent.real(host_roots['kakapo']))]
                ), kept_k
            else:
                kept_k_dk = {k['kind']: k['reasons'] for k in by_h['kakapo']['kept']}
                assert any(f'wip_liveness_incomplete:#{job_id}' in r for r in kept_k_dk['docker_image'])
                assert any(f'wip_liveness_incomplete:#{job_id}' in r for r in kept_k_dk['docker_build_cache'])

    # 2. Blank (`''`) and unrecognized (`'mystery-box'`) job host MUST stay globally fail-closed
    #    (`scope_hosts is None`) across ALL hosts (even after removing redundant mh:1651/2182 checks).
    for bad_host in ('', 'mystery-box'):
        conn = sqlite3.connect(str(cluster['db']))
        conn.execute('UPDATE jobs SET host = ? WHERE id = 17774', (bad_host,))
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

    # 3. Genuine non-script metadata scoping: a remote-host job on `kakapo` with an unreadable
    #    remote script blocks `kakapo` fail-closed (Docker + WIP) while allowing `raptor` and `maxq` to GC.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (17775, 'kakapo-worker', 'u-17775.service', 'kakapo', 'agy', '.', '[\"kakapo\"]', "
        "'bash /nonexistent/remote_worker.sh', 'running')",
    )
    conn.commit()
    conn.close()
    for cleanup_class, older_h in (('docker', 48.0), ('scraps', 24.0)):
        ec_rm, rep_rm = mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
            cleanup_class=cleanup_class, older_than_hours=older_h, allow_busy=True, apply=False,
            now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_rm == 0, (cleanup_class, rep_rm)
        by_h_rm = {h['host']: h for h in rep_rm['hosts']}
        assert by_h_rm['kakapo']['candidates'] == [], (cleanup_class, by_h_rm['kakapo'])
        for free_host in ('raptor', 'maxq'):
            assert by_h_rm[free_host]['candidates'], (cleanup_class, free_host, by_h_rm[free_host])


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

    # Every uninspected failure reason (including `missing_scoped_py`), top_level_failure=True,
    # empty reason, and unknown future reason MUST return None even with explicit single-host lock.
    inv = mh.load_cluster_inventory(cluster['config'])
    assert 'missing_scoped_py' in mh._UNINSPECTED_EXEC_SCAN_REASONS
    for reason in sorted(mh._UNINSPECTED_EXEC_SCAN_REASONS | {'', 'brand_new_unknown_error'}):
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=['gpu:1'], command='bash /tmp/outside.sh', workdir='/tmp',
            failures=[{'script': '/tmp/outside.sh', 'reason': reason}], raw_host='local',
        ) is None, reason
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu:1'], command='bash card.sh x.py', workdir='/tmp',
        scan_meta={'top_level_failure': True, 'scanned_texts': ['bash card.sh x.py']},
        failures=[], raw_host='local',
    ) is None


def test_deficiency5_ssh_variable_host_pool_locks_and_unknown_host_on_lease(cluster, monkeypatch):
    """Pool locks (`gpu:N`, `sparks:N`, `lan_seeds:N`, `maxq-build`) scope cleanly when no
    executable content was left uninspected (`failures=[]`), while `missing_scoped_py`,
    variable-targeted `ssh`/`scp`/`rsync`, multi-host cues, empty/unknown/zero locks, unknown
    hosts, and unknown hosts on active leases (`mh:2524`) stay globally fail-closed."""
    inv = mh.load_cluster_inventory(cluster['config'])
    scoped_py_fail = [{'script': 'missing_helper.py', 'reason': 'missing_scoped_py'}]
    clean_meta = {'top_level_failure': False, 'scanned_texts': ['#!/usr/bin/env bash\necho ok\n']}

    # 1. `missing_scoped_py` MUST NEVER narrow on ANY lock (gpu0, gpu:1, maxq-build, lan_seeds:1, sparks:2).
    for locks in (['gpu0'], ['gpu:1'], ['gpu:2'], ['maxq-build'], ['lan_seeds:1'], ['sparks:2']):
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=locks, command='bash card.sh missing_helper.py', workdir='/tmp',
            scan_meta=clean_meta, failures=scoped_py_fail, raw_host='local',
        ) is None, locks

    # 2. Valid pool & host locks when no executable content was left uninspected (`failures=[]`).
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu:1'], command='bash card.sh', workdir='/tmp',
        scan_meta=clean_meta, failures=[], raw_host='local',
    ) == ['raptor']
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['maxq-build'], command='bash card.sh', workdir='/tmp',
        scan_meta=clean_meta, failures=[], raw_host='raptor',
    ) == ['maxq', 'raptor']
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['lan_seeds:1'], command='bash card.sh', workdir='/tmp',
        scan_meta=clean_meta, failures=[], raw_host='raptor',
    ) == ['cassowary', 'kakapo', 'raptor']
    sparks_scope = mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['sparks:2'], command='bash card.sh', workdir='/tmp',
        scan_meta=clean_meta, failures=[], raw_host='raptor',
    )
    assert sparks_scope is not None
    assert 'maxq' not in sparks_scope
    assert {'raptor', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'}.issubset(set(sparks_scope))

    # Literal remote host in ssh (no variable) expands scope to include that host, not others.
    literal_ssh_meta = {'top_level_failure': False, 'scanned_texts': ['ssh kakapo echo ok\n']}
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu1'], command='bash card.sh', workdir='/tmp',
        scan_meta=literal_ssh_meta, failures=[], raw_host='raptor',
    ) == ['kakapo', 'raptor']

    # 3. Variable-targeted ssh/scp/rsync MUST fail closed globally (`None`)!
    for ssh_cmd in (
        'ssh "$TARGET" echo ok',
        'ssh -o BatchMode=yes "${HOST}" true',
        'ssh \\\n  "$TARGET" true',
        'ssh `cat host.txt` true',
        'scp "$TARGET:/tmp/a" .',
        'rsync -a . "$TARGET:/tmp/b"',
    ):
        var_ssh_meta = {'top_level_failure': False, 'scanned_texts': [f'{ssh_cmd}\n']}
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=['gpu1'], command='bash card.sh', workdir='/tmp',
            scan_meta=var_ssh_meta, failures=[], raw_host='raptor',
        ) is None, ssh_cmd
        assert mh._infer_coordinator_job_scope_hosts(
            inv, jlocks=['gpu1'], command=ssh_cmd, workdir='/tmp',
            failures=[], raw_host='raptor',
        ) is None, ssh_cmd

    # 4. Unknown/blank host (verifying mh:1651 single check catches both '' and 'mystery-box'),
    #    zero/malformed/unknown/empty locks, multi-host cues -> None!
    for bad_kwargs in (
        dict(jlocks=['gpu1'], command='bash card.sh', raw_host=''),
        dict(jlocks=['gpu1'], command='bash card.sh', raw_host='   '),
        dict(jlocks=['gpu1'], command='bash card.sh', raw_host='mystery-box'),
        dict(jlocks=['mystery-lock'], command='bash card.sh', raw_host='raptor'),
        dict(jlocks=['gpu:0'], command='bash card.sh', raw_host='raptor'),
        dict(jlocks=['sparks:0'], command='bash card.sh', raw_host='raptor'),
        dict(jlocks=['lan_seeds:0'], command='bash card.sh', raw_host='raptor'),
        dict(jlocks=[], command='bash card.sh', raw_host='raptor'),
        dict(jlocks=['gpu1'], command='bash card.sh --sparks ostrich', raw_host='raptor'),
    ):
        assert mh._infer_coordinator_job_scope_hosts(
            inv, workdir='/tmp', scan_meta=clean_meta, failures=[], **bad_kwargs,
        ) is None, bad_kwargs

    # 5. Review #6245 NIT #4: unknown host on a lease (`mh:2524`) MUST stay globally fail-closed
    #    (`scope_hosts is None`) and MUST NOT enqueue a remote script job for the unknown host!
    raptor_cache = cluster['raptor_cache']
    _host_roots, run_local, run_remote = _setup_three_host_docker_and_wip(
        cluster, monkeypatch, tag='leaseunk',
    )
    # 5a. Standalone lease with `peerswarm job _remote-exec --host mystery-box -- bash /missing.sh`.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute('DELETE FROM resource_tickets')
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, command) "
        "VALUES (5501, '[\"gpu1\"]', 0, 'held', 'agy', "
        "'peerswarm job _remote-exec --host mystery-box -- bash /nonexistent/lease_job.sh')",
    )
    conn.commit()
    conn.close()

    liv_a = mh.load_peerswarm_liveness(cluster['db'], inv)
    assert 'mystery-box' not in liv_a.remote_script_jobs_by_host
    assert liv_a.script_scan_failures, liv_a
    assert all(sf['scope_hosts'] is None for sf in liv_a.script_scan_failures), liv_a.script_scan_failures
    ec_la, rep_la = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_la == 0, rep_la
    assert rep_la['liveness']['wip_slot_removal_blocked'] is True
    for h_rep in rep_la['hosts']:
        assert h_rep['candidates'] == [], h_rep

    # 5b. Lease linked to an active job whose `jobs.host` is `'mystery-box'`.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute('DELETE FROM resource_tickets')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (17788, 'unk-host-linked', 'u-17788.service', 'mystery-box', 'agy', '.', '[\"gpu1\"]', "
        "'bash /nonexistent/linked_job.sh', 'running')",
    )
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, command, job_id) "
        "VALUES (5502, '[\"gpu1\"]', 0, 'held', 'agy', 'bash /nonexistent/linked_ticket.sh', 17788)",
    )
    conn.commit()
    conn.close()

    liv_b = mh.load_peerswarm_liveness(cluster['db'], inv)
    assert 'mystery-box' not in liv_b.remote_script_jobs_by_host
    assert liv_b.script_scan_failures, liv_b
    assert all(sf['scope_hosts'] is None for sf in liv_b.script_scan_failures), liv_b.script_scan_failures
    ec_lb, rep_lb = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,maxq',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, local_runner=run_local, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_lb == 0, rep_lb
    for h_rep in rep_lb['hosts']:
        assert h_rep['candidates'] == [], h_rep


def test_deficiency5_relative_wip_sh_realpath_and_param_error_resolve_cleanly(tmp_path):
    """Valid workdir-relative `./wip.sh`, relative `workdir='.'`, `$(realpath ...)`,
    `$(readlink -f ...)`, and `${VAR:?msg}` (including spaces in error text) resolve cleanly
    with 0 scan failures, while relative `../` workdir escape, unresolvable `cd "$UNKNOWN"`,
    and `$(realpath "$UNRESOLVED_VAR/foo")` (Review #6245 NIT #4) fail closed."""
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
    (wt / 'foo.sh').write_text('#!/usr/bin/env bash\necho decoy\n', encoding='utf-8')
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

    # 4. Review #6245 NIT #4: `$(realpath "$UNRESOLVED_VAR/foo")` (and `readlink -f`) with an
    #    unresolved variable MUST fail closed — both in `cd` and in `bash "$T"` / `bash "$(realpath ...)"`,
    #    even when a decoy `foo.sh` exists in `wt`!
    for name, body in (
        ('rp_var_cd.sh', 'D=$(realpath "$UNRESOLVED_VAR/foo")\ncd "$D"\n./wip.sh\n'),
        ('rp_inline_cd.sh', 'cd "$(realpath "$UNRESOLVED_VAR/foo")"\n./wip.sh\n'),
        ('rl_var_cd.sh', 'D=$(readlink -f "$UNRESOLVED_VAR/foo")\ncd "$D"\n./wip.sh\n'),
        ('rp_var_script.sh', 'T=$(realpath "$UNRESOLVED_VAR/foo.sh")\nbash "$T"\n'),
        ('rp_inline_script.sh', 'bash "$(realpath "$UNRESOLVED_VAR/foo.sh")"\n'),
    ):
        rp_sh = kit / name
        rp_sh.write_text('#!/usr/bin/env bash\n' + body, encoding='utf-8')
        t_rp, _p_rp, f_rp = agent._extract_wip_tokens_and_paths_from_job(f'bash {rp_sh}', str(wt), roots)
        assert 'wt-wip-tok' not in t_rp, (name, t_rp)
        assert any(sf['reason'] == 'unresolved_relative' for sf in f_rp), (name, f_rp)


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


def test_deficiency5_branched_variable_assignment_fails_closed_never_picks_last_arm(cluster, monkeypatch):
    """Review #6245 Finding #1 regression:
    Variables assigned different values across branches MUST become unknown/ambiguous after the
    branch (NEVER silently letting the last branch win and reporting 'clean'!).

    Reproduces BOTH exact Review #6245 Finding #1 scenarios end-to-end in fake roots:
    1. `state=$(realpath ...); case $1 in candidate) worktree=wa;; baseline) worktree=wb;; esac;
       cd "$state/$worktree"; ./wip.sh` (run with `candidate`, while `wa/wip.sh` holds the live
       WIP ref and `wb/wip.sh` is a decoy).
    2. `if ...; then T=$(realpath ./a.sh); else T=$(realpath ./b.sh); fi; bash "$T"` (where
       `a.sh` holds the live WIP ref and `b.sh` is a decoy).
    Plus `if/elif/else`, single-branch `if`, `[ ] && VAR=...`, `[ ] && { VAR=...; }`, `for`
    loops, branched `cd`, `python3 "$T"`, and straight-line control cases."""
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    kit = state_dir / 'work/data/2027/01/01/d5-branch-vars'
    wa = state_dir / 'wa'
    wb = state_dir / 'wb'
    for d in (kit, wa, wb):
        d.mkdir(parents=True, exist_ok=True)
    roots = (Path(os.path.realpath(cluster['repo'])), Path(os.path.realpath(state_dir)))

    # `wa/wip.sh` holds the real running candidate WIP ref; `wb/wip.sh` is an unrelated decoy!
    (wa / 'wip.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=branch-cand-alive\n', encoding='utf-8')
    (wb / 'wip.sh').write_text('#!/usr/bin/env bash\necho decoy-baseline\n', encoding='utf-8')
    (kit / 'wip.sh').write_text('#!/usr/bin/env bash\necho decoy-kit\n', encoding='utf-8')

    # `a.sh` / `a.py` hold real WIP refs; `b.sh` / `b.py` and `c.sh` are decoys/controls.
    (kit / 'a.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=branch-if-a-alive\n', encoding='utf-8')
    (kit / 'b.sh').write_text('#!/usr/bin/env bash\necho decoy-b\n', encoding='utf-8')
    (kit / 'c.sh').write_text('#!/usr/bin/env bash\nexport WIP_INSTANCE=branch-straight-c\n', encoding='utf-8')
    (kit / 'a.py').write_text('WIP_INSTANCE = "branch-py-a-alive"\n', encoding='utf-8')
    (kit / 'b.py').write_text('print("decoy-b")\n', encoding='utf-8')

    # 1. Claude's exact `case` + `worktree` reproduction (multi-line, with `*) exit 2`, and single-line).
    case_wt_sh = kit / 'case_worktree.sh'
    case_wt_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'state=$(realpath "$kit/../../../../../..")\n'
        'case "${1:?arm}" in\n'
        '  candidate)\n'
        '    worktree=wa\n'
        '    ;;\n'
        '  baseline)\n'
        '    worktree=wb\n'
        '    ;;\n'
        '  *) exit 2 ;;\n'
        'esac\n'
        'cd "$state/$worktree"\n'
        './wip.sh --role coordinator\n',
        encoding='utf-8',
    )
    t_cw, _p_cw, f_cw = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {case_wt_sh} candidate', str(kit), roots,
    )
    assert any(sf['reason'] == 'unresolved_relative' and sf['script'] == './wip.sh' for sf in f_cw), f_cw

    case_oneline_sh = kit / 'case_worktree_1line.sh'
    case_oneline_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'state=$(realpath "$kit/../../../../../..")\n'
        'case "$1" in candidate) worktree=wa;; baseline) worktree=wb;; esac\n'
        'cd "$state/$worktree"\n'
        './wip.sh\n',
        encoding='utf-8',
    )
    _t_c1, _p_c1, f_c1 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {case_oneline_sh} candidate', str(kit), roots,
    )
    assert any(sf['reason'] == 'unresolved_relative' and sf['script'] == './wip.sh' for sf in f_c1), f_c1

    # 2. Claude's exact `if/else` setting `T=$(realpath ./a.sh)` vs `T=$(realpath ./b.sh)` reproduction.
    if_rp_sh = kit / 'if_realpath.sh'
    if_rp_sh.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = "a" ]; then\n'
        '  T=$(realpath ./a.sh)\n'
        'else\n'
        '  T=$(realpath ./b.sh)\n'
        'fi\n'
        'bash "$T"\n',
        encoding='utf-8',
    )
    _t_ir, _p_ir, f_ir = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {if_rp_sh} a', str(kit), roots,
    )
    assert any(sf['reason'] == 'unresolved_relative' and sf['script'] == '$T' for sf in f_ir), f_ir

    # 3. Additional branch patterns MUST all fail closed (never silently trust last branch!).
    for name, body in (
        (
            'if_worktree.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'if [ "$1" = "candidate" ]; then worktree=wa; else worktree=wb; fi\n'
            'cd "$state/$worktree"\n./wip.sh\n',
        ),
        (
            'if_no_else_overwrite.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'worktree=wa\nif [ -f /nonexistent ]; then worktree=wb; fi\n'
            'cd "$state/$worktree"\n./wip.sh\n',
        ),
        (
            'and_cond_overwrite.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'worktree=wa\n[ -f /nonexistent ] && worktree=wb\n'
            'cd "$state/$worktree"\n./wip.sh\n',
        ),
        (
            'and_brace_overwrite.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'worktree=wa\n[ -f /nonexistent ] && { worktree=wb; foo=1; }\n'
            'cd "$state/$worktree"\n./wip.sh\n',
        ),
        (
            'if_cd_branches.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'if [ "$1" = "candidate" ]; then cd "$state/wa"; else cd "$state/wb"; fi\n'
            './wip.sh\n',
        ),
        (
            'if_dir_var_script.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'if [ "$1" = "candidate" ]; then D="$state/wa"; else D="$state/wb"; fi\n'
            'bash "$D/wip.sh"\n',
        ),
        (
            'if_realpath_py.sh',
            'if [ "$1" = "a" ]; then T=$(realpath ./a.py); else T=$(realpath ./b.py); fi\n'
            'python3 "$T"\n',
        ),
        (
            'if_realpath_direct_exec.sh',
            'if [ "$1" = "a" ]; then T=$(realpath ./a.sh); else T=$(realpath ./b.sh); fi\n'
            '"$T" --flag\n',
        ),
        (
            'for_overwrite.sh',
            'kit=$(dirname "$(realpath "$0")")\nstate=$(realpath "$kit/../../../../../..")\n'
            'worktree=wa\nfor _x in 1 2; do worktree=wb; done\n'
            'cd "$state/$worktree"\n./wip.sh\n',
        ),
        (
            'case_realpath_script.sh',
            'case "$1" in a) T=$(realpath ./a.sh);; b) T=$(realpath ./b.sh);; esac\n'
            'bash "$T"\n',
        ),
    ):
        sh = kit / name
        sh.write_text('#!/usr/bin/env bash\n' + body, encoding='utf-8')
        _t, _p, f_case = agent._extract_wip_tokens_and_paths_from_job(f'bash {sh} candidate', str(kit), roots)
        assert any(sf['reason'] == 'unresolved_relative' for sf in f_case), (name, f_case)

    # 4. Control: straight-line top-level assignments AND unconditional reassignment AFTER a
    #    branch still resolve cleanly with 0 failures!
    straight_sh = kit / 'straight.sh'
    straight_sh.write_text(
        '#!/usr/bin/env bash\n'
        'kit=$(dirname "$(realpath "$0")")\n'
        'state=$(realpath "$kit/../../../../../..")\n'
        'worktree=wa\n'
        'cd "$state/$worktree"\n'
        './wip.sh\n'
        'if [ "$1" = "a" ]; then T=$(realpath "$kit/a.sh"); else T=$(realpath "$kit/b.sh"); fi\n'
        'T=$(realpath "$kit/c.sh")\n'
        'bash "$T"\n',
        encoding='utf-8',
    )
    t_ok, _p_ok, f_ok = agent._extract_wip_tokens_and_paths_from_job(f'bash {straight_sh} a', str(kit), roots)
    assert f_ok == [], f_ok
    assert 'branch-cand-alive' in t_ok
    assert 'branch-straight-c' in t_ok

    # 5. End-to-end multihost GC check for BOTH Claude's exact scripts (`case_worktree.sh` and
    #    `if_realpath.sh`): running job on raptor MUST protect the running job's own WIP root &
    #    container (neither becomes reclaimable)!
    age_72h_ts = FIXED_NOW.timestamp() - 72.0 * 3600.0
    old_72h_iso = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    monkeypatch.setattr(agent, '_active_docker_build_pids', lambda *a, **kw: [])

    for idx, (job_id, script_path, arg, wip_inst) in enumerate((
        (17791, case_wt_sh, 'candidate', 'branch-cand-alive'),
        (17792, if_rp_sh, 'a', 'branch-if-a-alive'),
    )):
        wr = raptor_cache / f'builds/wip-{wip_inst}'
        _make_file(wr / 'slots/s1/META.json', age=age_72h_ts)
        _backdate_tree(wr, age=age_72h_ts)
        ctr = _container_obj(
            f'{idx + 1}' * 64, f'cuteafd-coordinator-wip-{wip_inst}',
            running=False, created=old_72h_iso, started=old_72h_iso, finished=old_72h_iso,
            wip_mount=wr, wip_instance=wip_inst,
        )
        fake_dk = _make_fake_docker(
            cluster['tmp'] / f'dk_branch_{job_id}_bin',
            cluster['tmp'] / f'dk_branch_{job_id}.json',
            [ctr],
        )

        def run_local(payload: dict, dk=fake_dk) -> dict:
            return agent.run_host_agent({
                **payload,
                'cache_root': str(raptor_cache),
                'docker_bin': str(dk),
            })

        conn = sqlite3.connect(str(cluster['db']))
        conn.execute('DELETE FROM jobs')
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
            "VALUES (?, 'branch-var-job', ?, 'local', 'agy', ?, '[\"gpu:1\"]', ?, 'running')",
            (job_id, f'u-{job_id}.service', str(kit), f'bash {script_path} {arg}'),
        )
        conn.commit()
        conn.close()

        ec_br, rep_br = mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', older_than_hours=24.0, allow_busy=True, apply=False,
            now_utc=FIXED_NOW, local_runner=run_local,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_br == 0, (job_id, rep_br)
        assert rep_br['liveness']['wip_slot_removal_blocked'] is True, (job_id, rep_br)
        assert rep_br['liveness']['script_scan_failures'], (job_id, rep_br)
        rap_rep = rep_br['hosts'][0]
        assert rap_rep['candidates'] == [], (job_id, rap_rep)
        kept_targets = {k['target']: k['reasons'] for k in rap_rep['kept']}
        assert f'cuteafd-coordinator-wip-{wip_inst}' in kept_targets, kept_targets
        assert str(agent.real(wr)) in kept_targets, kept_targets
        assert any(f'wip_liveness_incomplete:#{job_id}' in r for r in kept_targets[str(agent.real(wr))]), kept_targets
