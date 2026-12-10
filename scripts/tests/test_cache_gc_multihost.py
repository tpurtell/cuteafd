"""Multi-host fail-closed cache-gc tests (Item #584).

All destructive --apply checks run strictly inside isolated tmp_path directories
with mocked SSH/Docker/SQLite state — never against live hosts.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/dev/cache-gc'
sys.path.insert(0, str(ROOT / 'scripts/lib'))

import cache_gc_host_agent as agent
import cache_gc_multihost as mh

FIXED_NOW = dt.datetime(2026, 12, 10, 12, 0, 0, tzinfo=dt.timezone.utc)
NOW_TS = FIXED_NOW.timestamp()
OLD_TS = NOW_TS - 48 * 3600  # 48h old (> 24h default grace)
FRESH_TS = NOW_TS - 1800     # 30m old (< 24h default grace)

SAMPLE_PEERSWARM_TOML = textwrap.dedent("""\
    [project]
    name = "cuteafd"
    state_dir = "peerswarm.state"
    coordinator_host = "raptor"

    [resources.definitions.sparks]
    capacity = 1

    [resources.definitions.gpu0]
    capacity = 1

    [resources.definitions.kakapo]
    capacity = 3
    ssh_host = "kakapo"

    [resources.definitions.cassowary]
    capacity = 3
    ssh_host = "cassowary"

    [resources.definitions.maxq]
    capacity = 1
    ssh_host = "maxq"

    [resources.definitions.maxq-build]
    capacity = 3
    ssh_host = "maxq"

    [resources.definitions.rhea]
    capacity = 1
    ssh_host = "rhea"

    [resources.definitions.moa]
    capacity = 1
    ssh_host = "moa"

    [resources.pools.lan_seeds]
    members = ["kakapo", "cassowary"]
    fallback = ["rhea", "moa"]

    [[remote_hosts]]
    host = "maxq"
    role = "quant-and-cpu-gate"
    watch_paths = ["~/Developer/cuteafd/peerswarm.state"]

    [[remote_hosts]]
    host = "kakapo"
    role = "lan-build-seed"
    watch_paths = ["~/Developer/cuteafd/peerswarm.state"]

    [[remote_hosts]]
    host = "cassowary"
    role = "lan-build-seed"
    watch_paths = ["~/Developer/cuteafd/peerswarm.state"]

    [[remote_hosts]]
    host = "ostrich"
    role = "spark-rank-0"

    [[remote_hosts]]
    host = "dodo"
    role = "spark-rank-1"

    [[remote_hosts]]
    host = "emu"
    role = "spark-rank-2"

    [[remote_hosts]]
    host = "kiwi"
    role = "spark-rank-3"

    [[remote_hosts]]
    host = "rhea"
    role = "spark-rank-4"

    [[remote_hosts]]
    host = "moa"
    role = "spark-rank-5"
""")


def _make_file(path: Path, age: float = OLD_TS, content: bytes = b'x' * 4096) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    os.utime(path, (age, age), follow_symlinks=False)
    return path


def _backdate_tree(root: Path, age: float = OLD_TS) -> Path:
    for dirpath, dirs, files in os.walk(root, topdown=False):
        for name in files + dirs:
            p = Path(dirpath) / name
            try:
                os.utime(p, (age, age), follow_symlinks=False)
            except OSError:
                pass
    os.utime(root, (age, age), follow_symlinks=False)
    return root


def _init_peerswarm_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript("""
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            unit_name TEXT NOT NULL UNIQUE,
            host TEXT NOT NULL DEFAULT 'local',
            peer_id TEXT,
            workdir TEXT NOT NULL DEFAULT '',
            locks_json TEXT NOT NULL DEFAULT '[]',
            command TEXT NOT NULL DEFAULT '',
            log_path TEXT NOT NULL DEFAULT '',
            exit_file TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'running',
            started_at TEXT NOT NULL DEFAULT '2026-12-10T00:00:00Z'
        );
        CREATE TABLE resource_tickets (
            seq INTEGER PRIMARY KEY AUTOINCREMENT,
            resources_json TEXT NOT NULL,
            exclusive INTEGER NOT NULL DEFAULT 0,
            is_gate INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL,
            pid INTEGER NOT NULL DEFAULT 1,
            pid_start_ticks INTEGER NOT NULL DEFAULT 1,
            owner TEXT NOT NULL DEFAULT '',
            command TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL DEFAULT '2026-12-10T00:00:00Z',
            job_id INTEGER,
            fenced_job_id INTEGER,
            task TEXT,
            branch TEXT
        );
        CREATE TABLE items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'open',
            branch TEXT,
            worktree_path TEXT
        );
    """)
    conn.commit()
    return conn


def _make_fake_docker(
    bin_dir: Path,
    state_file: Path,
    containers: list[dict],
    *,
    top_map: dict[str, tuple[int, str]] | None = None,
    fail_ps: bool = False,
) -> Path:
    """Create a stateful fake `docker` executable supporting ps, inspect, top, stop, rm."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({
        'containers': containers,
        'top_map': top_map or {},
        'fail_ps': fail_ps,
        'stopped': [],
        'removed': [],
    }, indent=2), encoding='utf-8')
    script = bin_dir / 'docker'
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        from pathlib import Path

        state_path = Path({str(state_file)!r})
        state = json.loads(state_path.read_text(encoding='utf-8'))
        args = sys.argv[1:]
        if not args:
            sys.exit(2)
        cmd = args[0]
        if cmd == 'ps':
            if state.get('fail_ps'):
                sys.stderr.write('Cannot connect to Docker daemon\\n')
                sys.exit(1)
            for c in state['containers']:
                print(c['Id'])
            sys.exit(0)
        if cmd == 'inspect':
            wanted = set(args[1:])
            out = [c for c in state['containers'] if c['Id'] in wanted or c['Name'].lstrip('/') in wanted]
            print(json.dumps(out))
            sys.exit(0)
        if cmd == 'top':
            cid = args[1]
            rc, txt = state.get('top_map', {{}}).get(cid, [0, 'PID PPID COMMAND COMMAND\\n101 100 sleep sleep infinity\\n'])
            if rc != 0:
                sys.stderr.write(txt)
                sys.exit(rc)
            sys.stdout.write(txt)
            sys.exit(0)
        if cmd == 'stop':
            cid = args[-1]
            state['stopped'].append(cid)
            for c in state['containers']:
                if c['Id'] == cid:
                    c['State']['Running'] = False
                    c['State']['Status'] = 'exited'
            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            sys.exit(0)
        if cmd == 'rm':
            cid = args[-1]
            state['removed'].append(cid)
            state['containers'] = [c for c in state['containers'] if c['Id'] != cid]
            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            sys.exit(0)
        sys.stderr.write(f'unsupported fake docker cmd: {{args}}\\n')
        sys.exit(2)
    """), encoding='utf-8')
    script.chmod(0o755)
    return script


def _make_fake_nvidia_smi(bin_dir: Path, pids: list[int]) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / 'nvidia-smi'
    lines = ''.join(f'echo {int(p)}\n' for p in pids)
    script.write_text(f'#!/bin/sh\n{lines}', encoding='utf-8')
    script.chmod(0o755)
    return script


def _container_obj(
    cid: str,
    name: str,
    *,
    running: bool,
    created: str = '2026-12-08T00:00:00Z',
    started: str = '2026-12-08T00:00:00Z',
    finished: str = '2026-12-08T01:00:00Z',
    cmd: list[str] | None = None,
    wip_mount: Path | None = None,
    extra_mounts: list[tuple[Path, str]] | None = None,
    wip_instance: str | None = None,
) -> dict:
    mounts = []
    if wip_mount is not None:
        mounts.append({'Type': 'bind', 'Source': str(wip_mount), 'Destination': '/wip'})
    for src, dst in (extra_mounts or []):
        mounts.append({'Type': 'bind', 'Source': str(src), 'Destination': dst})
    env = [f'WIP_INSTANCE={wip_instance}'] if wip_instance is not None else []
    return {
        'Id': cid,
        'Name': '/' + name.lstrip('/'),
        'Created': created,
        'State': {
            'Status': 'running' if running else 'exited',
            'Running': running,
            'Paused': False,
            'Restarting': False,
            'StartedAt': started,
            'FinishedAt': '0001-01-01T00:00:00Z' if running else finished,
        },
        'Config': {
            'Entrypoint': ['/usr/local/bin/cuteafd-entrypoint'],
            'Cmd': cmd if cmd is not None else ['sleep', 'infinity'],
            'Env': env,
        },
        'Mounts': mounts,
    }


@pytest.fixture
def cluster(tmp_path):
    """Build an isolated multi-host cluster fixture (raptor + maxq + kakapo + cassowary + ostrich)."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    cfg = repo / 'peerswarm.toml'
    cfg.write_text(SAMPLE_PEERSWARM_TOML, encoding='utf-8')
    state_dir = repo / 'peerswarm.state'
    raptor_cache = state_dir / 'caches'
    raptor_cache.mkdir(parents=True)
    db_path = state_dir / 'work' / 'peerswarm.db'
    conn = _init_peerswarm_db(db_path)
    conn.close()

    remote_caches = {}
    for host in ('maxq', 'kakapo', 'cassowary', 'ostrich'):
        rc = tmp_path / f'remote_{host}' / 'caches'
        rc.mkdir(parents=True)
        remote_caches[host] = rc

    return {
        'repo': repo,
        'config': cfg,
        'db': db_path,
        'raptor_cache': raptor_cache,
        'remote_caches': remote_caches,
        'tmp': tmp_path,
    }


def test_host_inventory_and_group_expansion(cluster):
    inv = mh.load_cluster_inventory(cluster['config'])
    assert inv.coordinator_host == 'raptor'
    assert [h.name for h in mh.resolve_hosts(inv, 'all')] == [
        'raptor', 'maxq', 'kakapo', 'cassowary', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa',
    ]
    assert [h.name for h in mh.resolve_hosts(inv, 'build-hosts')] == ['raptor', 'maxq', 'kakapo', 'cassowary']
    assert [h.name for h in mh.resolve_hosts(inv, 'build-seeds')] == ['kakapo', 'cassowary']
    assert [h.name for h in mh.resolve_hosts(inv, 'sparks')] == ['ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa']
    assert [h.name for h in mh.resolve_hosts(inv, 'local')] == ['raptor']
    assert [h.name for h in mh.resolve_hosts(inv, 'raptor,build-seeds,kakapo')] == ['raptor', 'kakapo', 'cassowary']

    with pytest.raises(mh.ConfigError, match='unknown host'):
        mh.resolve_hosts(inv, 'nonexistent-host')
    with pytest.raises(mh.ConfigError, match='invalid host name'):
        mh.resolve_hosts(inv, '-oProxyCommand=evil')


def test_exclusive_lease_skips_host_with_zero_ssh_in_plan_and_apply(cluster):
    # Hold an --exclusive ticket on kakapo (#580 / #584) AND on sparks pool.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"kakapo\"]', 1, 'held', 'agy', 'ling-encode', 'ssh kakapo encode')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"sparks\"]', 1, 'held', 'claude', 'card-bench', 'wip-cards')"
    )
    conn.commit()
    conn.close()

    # Plant reclaimable dirs on cassowary and kakapo; kakapo MUST NEVER be contacted.
    _make_file(cluster['remote_caches']['kakapo'] / 'builds/wip-stale/slot')
    _backdate_tree(cluster['remote_caches']['kakapo'] / 'builds/wip-stale')
    _make_file(cluster['remote_caches']['cassowary'] / 'builds/wip-oldcass/slot')
    _backdate_tree(cluster['remote_caches']['cassowary'] / 'builds/wip-oldcass')

    ssh_calls: list[tuple[str, str]] = []
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_empty', cluster['tmp'] / 'dk_empty.json', [])

    def fake_remote(host: str, payload: dict, timeout: int) -> dict:
        ssh_calls.append((host, payload['mode']))
        p = dict(payload)
        p['cache_root'] = str(cluster['remote_caches'][host])
        p['docker_bin'] = str(fake_dk)
        return agent.run_host_agent(p)

    # Plan across raptor,kakapo,cassowary,ostrich
    ec, report = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='raptor,kakapo,cassowary,ostrich',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=fake_remote,
        pr_commits_loader=lambda: {},
        docker_bin=str(fake_dk),
    )
    assert ec == 0
    assert all(h not in ('kakapo', 'ostrich') for h, _ in ssh_calls), f'SSH hit exclusive host: {ssh_calls}'
    by_host = {h['host']: h for h in report['hosts']}
    assert by_host['kakapo']['status'] == 'skipped'
    assert by_host['kakapo']['skip_reason'] == 'exclusive_lease_held'
    assert by_host['ostrich']['status'] == 'skipped'
    assert by_host['ostrich']['skip_reason'] == 'exclusive_lease_held'
    assert by_host['cassowary']['status'] == 'ok'
    assert by_host['cassowary']['totals']['reclaimable_paths'] == 1
    # Read-only plan must not delete anything on cassowary or kakapo!
    assert (cluster['remote_caches']['cassowary'] / 'builds/wip-oldcass').exists()
    assert (cluster['remote_caches']['kakapo'] / 'builds/wip-stale').exists()

    # Now run --apply: cassowary gets cleaned, kakapo STILL gets 0 SSH calls and stays untouched!
    ssh_calls.clear()
    ec2, report2 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo,cassowary',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=fake_remote,
        pr_commits_loader=lambda: {},
        docker_bin=str(fake_dk),
    )
    assert ec2 == 0
    assert all(h != 'kakapo' for h, _ in ssh_calls)
    assert not (cluster['remote_caches']['cassowary'] / 'builds/wip-oldcass').exists()
    assert (cluster['remote_caches']['kakapo'] / 'builds/wip-stale').exists()


def test_exclusive_lease_appearing_between_plan_and_apply_aborts_apply_ssh(cluster):
    _make_file(cluster['remote_caches']['kakapo'] / 'builds/wip-old/a')
    _backdate_tree(cluster['remote_caches']['kakapo'] / 'builds/wip-old')
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_race', cluster['tmp'] / 'dk_race.json', [])
    calls: list[str] = []

    def race_remote(host: str, payload: dict, timeout: int) -> dict:
        calls.append(payload['mode'])
        if payload['mode'] == 'plan':
            # Simulate an exclusive lease being granted right as plan finishes!
            conn = sqlite3.connect(str(cluster['db']))
            conn.execute(
                "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, command) "
                "VALUES ('[\"kakapo\"]', 1, 'held', 'claude', 'overnight encode')"
            )
            conn.commit()
            conn.close()
        p = dict(payload)
        p['cache_root'] = str(cluster['remote_caches'][host])
        p['docker_bin'] = str(fake_dk)
        return agent.run_host_agent(p)

    ec, report = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=race_remote,
        pr_commits_loader=lambda: {},
        docker_bin=str(fake_dk),
    )
    assert ec == 0
    assert calls == ['plan']  # ZERO apply SSH call!
    assert report['hosts'][0]['status'] == 'skipped'
    assert report['hosts'][0]['skip_reason'] == 'exclusive_lease_held'
    assert (cluster['remote_caches']['kakapo'] / 'builds/wip-old').exists()


def test_wip_containers_docker_top_gpu_serving_and_two_phase_apply(cluster):
    kakapo_cache = cluster['remote_caches']['kakapo']

    # Set up WIP roots on kakapo.
    roots = {}
    for name in ('old-exited', 'idle-up', 'busy-top', 'gpu-busy', 'fresh-mount', 'top-fail', 'recent-up', 'job-ref', 'slot-ref'):
        d = kakapo_cache / 'builds' / f'wip-{name}'
        _make_file(d / 'slots/s1/META.json', age=FRESH_TS if name == 'fresh-mount' else OLD_TS)
        _backdate_tree(d, age=FRESH_TS if name == 'fresh-mount' else OLD_TS)
        roots[name] = d
    # Orphaned kache-helper-<instance> + protected bare kache & kache-helper.
    _make_file(kakapo_cache / 'kache-helper-old-exited/scripts/build/x.sh')
    _backdate_tree(kakapo_cache / 'kache-helper-old-exited')
    _make_file(kakapo_cache / 'kache/aarch64/blob')
    _backdate_tree(kakapo_cache / 'kache')
    _make_file(kakapo_cache / 'kache-helper/scripts/build/keep.sh')
    _backdate_tree(kakapo_cache / 'kache-helper')

    # Serving container mount must never be touched.
    serving_mount = kakapo_cache / 'wip-run/live-serve/bin'
    _make_file(serving_mount / 'cuteafd')
    _backdate_tree(kakapo_cache / 'wip-run/live-serve')

    # Active PeerSwarm job referencing wip-job-ref & recent wip-slot for slot-ref.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES ('build-job-ref', 'u1.service', 'kakapo', 'claude', '/tmp', '[\"kakapo\"]', 'WIP_INSTANCE=job-ref ./wip.sh', 'running')"
    )
    conn.commit()
    conn.close()
    slot_file = cluster['raptor_cache'] / 'wip-slots/slot-ref/my-slot.json'
    _make_file(slot_file, age=FRESH_TS, content=json.dumps({'slot': 'my-slot', 'wip_instance': 'slot-ref'}).encode())

    c_exited = _container_obj('a' * 64, 'cuteafd-spark-expert-wip-old-exited', running=False, wip_mount=roots['old-exited'], wip_instance='old-exited')
    c_idle_up = _container_obj('b' * 64, 'cuteafd-spark-expert-wip-idle-up', running=True, wip_mount=roots['idle-up'], wip_instance='idle-up')
    c_busy_top = _container_obj('c' * 64, 'cuteafd-spark-expert-wip-busy-top', running=True, wip_mount=roots['busy-top'], wip_instance='busy-top')
    c_gpu_busy = _container_obj('d' * 64, 'cuteafd-spark-expert-wip-gpu-busy', running=True, wip_mount=roots['gpu-busy'], wip_instance='gpu-busy')
    c_fresh_mnt = _container_obj('e' * 64, 'cuteafd-spark-expert-wip-fresh-mount', running=True, wip_mount=roots['fresh-mount'], wip_instance='fresh-mount')
    c_top_fail = _container_obj('f' * 64, 'cuteafd-spark-expert-wip-top-fail', running=True, wip_mount=roots['top-fail'], wip_instance='top-fail')
    c_recent = _container_obj('1' * 64, 'cuteafd-spark-expert-wip-recent-up', running=True,
                              created='2026-12-10T11:00:00Z', started='2026-12-10T11:00:00Z',
                              wip_mount=roots['recent-up'], wip_instance='recent-up')
    c_job_ref = _container_obj('2' * 64, 'cuteafd-spark-expert-wip-job-ref', running=False, wip_mount=roots['job-ref'], wip_instance='job-ref')
    c_slot_ref = _container_obj('3' * 64, 'cuteafd-spark-expert-wip-slot-ref', running=False, wip_mount=roots['slot-ref'], wip_instance='slot-ref')
    c_serving = _container_obj('9' * 64, 'cuteafd-spark-expert-default-0', running=True,
                               cmd=['/opt/cuteafd/bin/cuteafd'], extra_mounts=[(serving_mount, '/opt/cuteafd/bin')])

    top_map = {
        'b' * 64: [0, 'PID PPID COMMAND COMMAND\n10 1 docker-init /sbin/docker-init -- sleep infinity\n11 10 sleep sleep infinity\n'],
        'c' * 64: [0, 'PID PPID COMMAND COMMAND\n20 1 sleep sleep infinity\n21 20 cargo cargo build --release\n'],
        'd' * 64: [0, 'PID PPID COMMAND COMMAND\n777 1 sleep sleep infinity\n'],
        'e' * 64: [0, 'PID PPID COMMAND COMMAND\n30 1 sleep sleep infinity\n'],
        'f' * 64: [1, 'Error: daemon timeout\n'],
        '1' * 64: [0, 'PID PPID COMMAND COMMAND\n40 1 sleep sleep infinity\n'],
    }
    dk_state = cluster['tmp'] / 'kakapo_dk.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'kakapo_bin', dk_state,
        [c_exited, c_idle_up, c_busy_top, c_gpu_busy, c_fresh_mnt, c_top_fail, c_recent, c_job_ref, c_slot_ref, c_serving],
        top_map=top_map,
    )
    fake_nvsmi = _make_fake_nvidia_smi(cluster['tmp'] / 'kakapo_bin', [777])

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        p = dict(payload)
        p['cache_root'] = str(kakapo_cache)
        p['docker_bin'] = str(fake_dk)
        p['nvidia_smi_bin'] = str(fake_nvsmi)
        return agent.run_host_agent(p)

    # 1. Read-only --plan
    ec, plan_rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=run_kakapo,
        pr_commits_loader=lambda: {},
    )
    assert ec == 0
    kh = plan_rep['hosts'][0]
    assert [s['name'] for s in kh['protected_serving_containers']] == ['cuteafd-spark-expert-default-0']
    cand_c = {c['target']: c['reason'] for c in kh['candidates'] if c['kind'] == 'wip_container'}
    assert cand_c == {
        'cuteafd-spark-expert-wip-old-exited': 'exited_wip_container_idle',
        'cuteafd-spark-expert-wip-idle-up': 'verified_idle_sleep_wip_container',
    }
    cand_paths = {c['rel'] for c in kh['candidates'] if c['kind'] != 'wip_container'}
    assert cand_paths == {'builds/wip-old-exited', 'builds/wip-idle-up', 'kache-helper-old-exited'}

    kept_by_target = {k['target']: k['reasons'] for k in kh['kept']}
    assert any('active_container_processes' in r for r in kept_by_target['cuteafd-spark-expert-wip-busy-top'])
    assert any('active_gpu_process' in r for r in kept_by_target['cuteafd-spark-expert-wip-gpu-busy'])
    assert any('wip_mount_recently_modified' in r for r in kept_by_target['cuteafd-spark-expert-wip-fresh-mount'])
    assert any('docker_top_failed' in r for r in kept_by_target['cuteafd-spark-expert-wip-top-fail'])
    assert any('within_grace_window' in r for r in kept_by_target['cuteafd-spark-expert-wip-recent-up'])
    assert any('referenced_by_active_job' in r for r in kept_by_target['cuteafd-spark-expert-wip-job-ref'])
    assert any('recent_wip_slot' in r for r in kept_by_target['cuteafd-spark-expert-wip-slot-ref'])

    # Plan did ZERO mutations!
    st_after_plan = json.loads(dk_state.read_text())
    assert st_after_plan['removed'] == [] and st_after_plan['stopped'] == []
    assert roots['old-exited'].exists() and roots['idle-up'].exists()

    # 2. Explicit --apply: Phase 1 removes containers, Phase 2 removes now-unmounted WIP roots & helper.
    ec2, apply_rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=run_kakapo,
        pr_commits_loader=lambda: {},
    )
    assert ec2 == 0
    st_after = json.loads(dk_state.read_text())
    assert st_after['stopped'] == ['b' * 64]
    assert set(st_after['removed']) == {'a' * 64, 'b' * 64}
    assert not roots['old-exited'].exists()
    assert not roots['idle-up'].exists()
    assert not (kakapo_cache / 'kache-helper-old-exited').exists()
    # Every protected container, WIP root, serving mount, kache, and kache-helper survived!
    for survivor in ('busy-top', 'gpu-busy', 'fresh-mount', 'top-fail', 'recent-up', 'job-ref', 'slot-ref'):
        assert roots[survivor].exists(), survivor
    assert serving_mount.exists()
    assert (kakapo_cache / 'kache/aarch64/blob').exists()
    assert (kakapo_cache / 'kache-helper/scripts/build/keep.sh').exists()
    # Audit log recorded removals!
    audit_lines = (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').read_text().splitlines()
    audit_events = [json.loads(line) for line in audit_lines]
    removed_targets = {e['target'] for e in audit_events if e['event'] == 'gc.remove'}
    assert 'cuteafd-spark-expert-wip-old-exited' in removed_targets
    assert 'cuteafd-spark-expert-wip-idle-up' in removed_targets
    assert str(roots['old-exited']) in removed_targets
    assert all(e['actor'] == 'agy' for e in audit_events)


def test_placement_current_staging_pmul_no_blanket_exclusion_and_hard_protections(cluster):
    raptor_cache = cluster['raptor_cache']
    maxq_cache = cluster['remote_caches']['maxq']
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_p', cluster['tmp'] / 'dk_p.json', [])

    # Create PMUL content manifest to test sha256-based protection of pmul399-*!
    pmul_manifest_bytes = b'{"role":"sm121","version":1}\n'
    pmul_sha = hashlib.sha256(pmul_manifest_bytes).hexdigest()

    # Set up raptor placement-inputs & v4-placement-inputs with current -> batch11.
    for store, cur_name, old_pub_name, open_pr_name, staging_old, staging_fresh in [
        ('placement-inputs', 'cand-batch11', 'cand-batch1-old', 'cand-open-pr', 'staging-cand-old', 'staging-cand-batch12'),
        ('v4-placement-inputs', 'cand-v4-batch11', 'cand-v4-old', 'cand-v4-pr', 'staging-v4-old', 'staging-v4-fresh'),
    ]:
        sdir = raptor_cache / 'builds' / store
        cur_dir = sdir / cur_name
        _make_file(
            cur_dir / 'INPUTS.json',
            content=json.dumps({
                'schema': 1,
                'engine_commit': '1' * 40,
                'sparkinfer_revision': '5be0bd96a0a8e529963081672d952e79125c8520',
                'pmul_aot_inputs': {'sm121': pmul_sha},
            }).encode(),
        )
        _backdate_tree(cur_dir)
        (sdir / 'current').symlink_to(cur_name)

        old_dir = sdir / old_pub_name
        _make_file(old_dir / 'INPUTS.json', content=json.dumps({'schema': 1, 'engine_commit': '2' * 40}).encode())
        _backdate_tree(old_dir, age=OLD_TS - 86400)

        pr_dir = sdir / open_pr_name
        _make_file(pr_dir / 'INPUTS.json', content=json.dumps({'schema': 1, 'engine_commit': '3' * 40}).encode())
        _backdate_tree(pr_dir, age=OLD_TS - 86400)

        st_old = sdir / staging_old
        _make_file(st_old / 'partial.o')
        _backdate_tree(st_old)

        st_fresh = sdir / staging_fresh
        _make_file(st_fresh / 'active.o', age=FRESH_TS)
        _backdate_tree(st_fresh, age=FRESH_TS)

    # On maxq, current points to a DIFFERENT candidate (cand-maxq-cur)!
    maxq_pi = maxq_cache / 'builds/placement-inputs'
    _make_file(maxq_pi / 'cand-maxq-cur/INPUTS.json', content=json.dumps({'schema': 1, 'engine_commit': '4' * 40}).encode())
    _backdate_tree(maxq_pi / 'cand-maxq-cur')
    (maxq_pi / 'current').symlink_to('cand-maxq-cur')
    _make_file(maxq_pi / 'staging-cand-maxq-abandoned/a.o')
    _backdate_tree(maxq_pi / 'staging-cand-maxq-abandoned')
    _make_file(maxq_cache / 'targets/old-cargo-target/debug/a.rlib')
    _backdate_tree(maxq_cache / 'targets/old-cargo-target')
    _make_file(maxq_cache / 'tmp/old-tmp-dir/x')
    _backdate_tree(maxq_cache / 'tmp/old-tmp-dir')

    # pmul399-* cases on raptor (NO blanket pmul399-* exclusion!):
    # 1) pinned (unexpired) -> KEPT
    _make_file(raptor_cache / 'builds/pmul399-pinned01/roles/sm120/x')
    _backdate_tree(raptor_cache / 'builds/pmul399-pinned01')
    # 2) matches current sparkinfer_revision short-SHA 5be0bd96 -> KEPT
    _make_file(raptor_cache / 'builds/pmul399-5be0bd96/roles/sm120/x')
    _backdate_tree(raptor_cache / 'builds/pmul399-5be0bd96')
    # 3) matches current pmul_aot_inputs.sm121 sha256 -> KEPT
    _make_file(raptor_cache / 'builds/pmul399-content1/roles/sm121/manifest.json', content=pmul_manifest_bytes)
    _backdate_tree(raptor_cache / 'builds/pmul399-content1')
    # 4) fresh inside grace window -> KEPT
    _make_file(raptor_cache / 'builds/pmul399-fresh123/roles/sm120/x', age=FRESH_TS)
    _backdate_tree(raptor_cache / 'builds/pmul399-fresh123', age=FRESH_TS)
    # 5) expired pin past 7d grace, unreferenced -> RECLAIMABLE!
    _make_file(raptor_cache / 'builds/pmul399-expired9/roles/sm120/x')
    _backdate_tree(raptor_cache / 'builds/pmul399-expired9')

    # Hard-protected rollout-backups, kache, shared stores, and remote-propagated evidence pin!
    _make_file(raptor_cache.parent / 'rollout-backups/backup1/data')
    _make_file(raptor_cache / 'rollout-backups/backup2/data')
    _make_file(raptor_cache / 'builds/rollout-backups/backup3/data')
    _backdate_tree(raptor_cache / 'builds/rollout-backups')
    _make_file(raptor_cache / 'kache/x86_64/entry')
    _backdate_tree(raptor_cache / 'kache')
    _make_file(raptor_cache / 'builds/dev-targets/old-hash/debug/a.rlib')
    _backdate_tree(raptor_cache / 'builds/dev-targets/old-hash')
    _make_file(raptor_cache / 'builds/dev-targets/pinned-hash/debug/b.rlib')
    _backdate_tree(raptor_cache / 'builds/dev-targets/pinned-hash')
    _make_file(maxq_cache / 'builds/wip-remote-pinned/slot')
    _backdate_tree(maxq_cache / 'builds/wip-remote-pinned')

    # Coordinator evidence-pins.json: active pins + expired pin (past 7d grace on 2026-12-10).
    (raptor_cache / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [
            {'path': 'builds/pmul399-pinned01', 'owner': 'agy', 'expires': '2026-12-17', 'reason': 'Active Batch #10 PMUL'},
            {'path': 'builds/pmul399-expired9', 'owner': 'agy', 'expires': '2026-12-01', 'reason': 'Expired PMUL past grace'},
            {'path': 'builds/dev-targets/pinned-hash', 'owner': 'claude', 'expires': '2026-12-15', 'reason': 'Pinned dev target'},
            {'path': 'builds/wip-remote-pinned', 'owner': 'codex', 'expires': '2026-12-15', 'reason': 'Pinned remote wip'},
        ],
    }, indent=2), encoding='utf-8')

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        p = dict(payload)
        p['cache_root'] = str(maxq_cache)
        p['docker_bin'] = str(fake_dk)
        return agent.run_host_agent(p)

    # First check open-PR fail-closed: when pr_commits_loader returns None, valid publications stay kept!
    ec_nopr, rep_nopr = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor,maxq',
        keep_newest_placements=0,
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: None,
        docker_bin=str(fake_dk),
    )
    assert ec_nopr == 0
    raptor_nopr_rels = {c['rel'] for c in rep_nopr['hosts'][0]['candidates']}
    assert 'builds/placement-inputs/cand-batch1-old' not in raptor_nopr_rels
    assert 'builds/placement-inputs/staging-cand-old' in raptor_nopr_rels  # staging does not need gh!

    # Now apply with open PR commit '3'*40 and keep_newest=0.
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor,maxq',
        keep_newest_placements=0,
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {'3' * 40: 999},
        docker_bin=str(fake_dk),
    )
    assert ec == 0

    # Protected on raptor: current targets, open PR pub, pinned/active/content/fresh pmul399-*, rollout-backups, kache, pinned dev-target!
    assert (raptor_cache / 'builds/placement-inputs/cand-batch11/INPUTS.json').exists()
    assert (raptor_cache / 'builds/v4-placement-inputs/cand-v4-batch11/INPUTS.json').exists()
    assert (raptor_cache / 'builds/placement-inputs/cand-open-pr/INPUTS.json').exists()
    assert (raptor_cache / 'builds/placement-inputs/staging-cand-batch12').exists()
    assert (raptor_cache / 'builds/v4-placement-inputs/staging-v4-fresh').exists()
    assert (raptor_cache / 'builds/pmul399-pinned01').exists()
    assert (raptor_cache / 'builds/pmul399-5be0bd96').exists()
    assert (raptor_cache / 'builds/pmul399-content1').exists()
    assert (raptor_cache / 'builds/pmul399-fresh123').exists()
    assert (raptor_cache / 'builds/dev-targets/pinned-hash').exists()
    assert (raptor_cache.parent / 'rollout-backups/backup1/data').exists()
    assert (raptor_cache / 'rollout-backups/backup2/data').exists()
    assert (raptor_cache / 'builds/rollout-backups/backup3/data').exists()
    assert (raptor_cache / 'kache/x86_64/entry').exists()

    # Reclaimed on raptor: expired pmul399-*, abandoned staging-cand-old, unpromoted old pubs, unpinned dev-target!
    assert not (raptor_cache / 'builds/pmul399-expired9').exists()
    assert not (raptor_cache / 'builds/placement-inputs/staging-cand-old').exists()
    assert not (raptor_cache / 'builds/v4-placement-inputs/staging-v4-old').exists()
    assert not (raptor_cache / 'builds/placement-inputs/cand-batch1-old').exists()
    assert not (raptor_cache / 'builds/v4-placement-inputs/cand-v4-old').exists()
    assert not (raptor_cache / 'builds/dev-targets/old-hash').exists()

    # Protected on maxq: maxq's OWN current target + coordinator-propagated pin!
    assert (maxq_cache / 'builds/placement-inputs/cand-maxq-cur/INPUTS.json').exists()
    assert (maxq_cache / 'builds/wip-remote-pinned').exists()
    # Reclaimed on maxq: abandoned staging, stale target, stale tmp!
    assert not (maxq_cache / 'builds/placement-inputs/staging-cand-maxq-abandoned').exists()
    assert not (maxq_cache / 'targets/old-cargo-target').exists()
    assert not (maxq_cache / 'tmp/old-tmp-dir').exists()


def test_unreachable_host_and_bad_db_and_bad_manifest_fail_closed(cluster):
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_u', cluster['tmp'] / 'dk_u.json', [])

    # 1. Fake SSH returning exit 255 -> host marked unreachable, exit code 1, never assumed idle.
    fake_ssh_down = cluster['tmp'] / 'ssh_down'
    fake_ssh_down.write_text('#!/bin/sh\necho "ssh: connect to host kakapo: No route to host" >&2\nexit 255\n', encoding='utf-8')
    fake_ssh_down.chmod(0o755)

    res = mh.run_remote_host_agent('kakapo', {'host': 'kakapo', 'role': 'lan-build-seed', 'mode': 'plan'}, ssh_bin=str(fake_ssh_down))
    assert res['status'] == 'unreachable'
    assert res['exit_code'] == 1
    assert 'unreachable' in res['error']

    ec, rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='raptor,kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: mh.run_remote_host_agent(h, p, timeout_secs=t, ssh_bin=str(fake_ssh_down)),
        pr_commits_loader=lambda: {},
        docker_bin=str(fake_dk),
    )
    assert ec == 1
    assert rep['totals']['hosts_ok'] == 1
    assert rep['totals']['hosts_unreachable'] == 1

    # 2. Missing PeerSwarm DB fails closed BEFORE any SSH call!
    ssh_called = {'n': 0}
    with pytest.raises(mh.LivenessError, match='not found'):
        mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            peerswarm_db=cluster['tmp'] / 'missing.db',
            remote_runner=lambda h, p, t: (ssh_called.__setitem__('n', ssh_called['n'] + 1) or {}),
            pr_commits_loader=lambda: {},
        )
    assert ssh_called['n'] == 0

    # 3. Malformed coordinator evidence-pins.json fails closed BEFORE any SSH call!
    (cluster['raptor_cache'] / 'evidence-pins.json').write_text('{corrupt', encoding='utf-8')
    with pytest.raises(agent.PinError):
        mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            remote_runner=lambda h, p, t: (ssh_called.__setitem__('n', ssh_called['n'] + 1) or {}),
            pr_commits_loader=lambda: {},
        )
    assert ssh_called['n'] == 0
    (cluster['raptor_cache'] / 'evidence-pins.json').unlink()

    # 4. Malformed REMOTE evidence-pins.json fails closed on that host (exit 2) with 0 deletions!
    kakapo_cache = cluster['remote_caches']['kakapo']
    _make_file(kakapo_cache / 'builds/old-dir/a')
    _backdate_tree(kakapo_cache / 'builds/old-dir')
    (kakapo_cache / 'evidence-pins.json').write_text('{corrupt remote', encoding='utf-8')
    ec_bad, rep_bad = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {},
    )
    assert ec_bad == 2
    assert rep_bad['hosts'][0]['status'] == 'error'
    assert (kakapo_cache / 'builds/old-dir/a').exists()


def test_ssh_wire_protocol_and_cli_plan_json_default(cluster):
    """Test real _REMOTE_BOOTSTRAP execution over a mock ssh executable + CLI subprocess."""
    remote_home = cluster['tmp'] / 'ssh_home'
    remote_cache = remote_home / agent.REMOTE_CACHE_REL
    _make_file(remote_cache / 'builds/wip-wiretest/slot')
    _backdate_tree(remote_cache / 'builds/wip-wiretest')

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wire', cluster['tmp'] / 'dk_wire.json', [])
    ssh_log = cluster['tmp'] / 'ssh_argv.json'
    fake_ssh = cluster['tmp'] / 'fake_ssh'
    fake_ssh.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, subprocess, sys
        from pathlib import Path
        argv = sys.argv[1:]
        Path({str(ssh_log)!r}).write_text(json.dumps(argv))
        # Mirror OpenSSH exact behavior: join remote args with spaces and execute via /bin/sh -c!
        sep = argv.index('--')
        remote_shell_cmd = ' '.join(argv[sep + 2:])
        env = dict(os.environ)
        env['HOME'] = {str(remote_home)!r}
        env['PATH'] = {str(fake_dk.parent)!r} + ':' + env.get('PATH', '')
        res = subprocess.run(['/bin/sh', '-c', remote_shell_cmd], env=env)
        sys.exit(res.returncode)
    """), encoding='utf-8')
    fake_ssh.chmod(0o755)

    out = mh.run_remote_host_agent(
        'cassowary',
        {
            'host': 'cassowary',
            'role': 'lan-build-seed',
            'mode': 'plan',
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': 24.0,
            'no_placement_prune': True,
            'docker_bin': str(fake_dk),
        },
        ssh_bin=str(fake_ssh),
    )
    assert out['status'] == 'ok', out
    assert [c['rel'] for c in out['candidates']] == ['builds/wip-wiretest']
    argv = json.loads(ssh_log.read_text())
    assert '-T' in argv and 'BatchMode=yes' in argv and '--' in argv and 'cassowary' in argv

    # CLI test: running `scripts/dev/cache-gc --hosts local --json --plan-out <file>` defaults to read-only plan!
    _make_file(cluster['raptor_cache'] / 'builds/cli-old/blob')
    _backdate_tree(cluster['raptor_cache'] / 'builds/cli-old')
    plan_file = cluster['tmp'] / 'plan.json'
    env = {**os.environ, 'PATH': f'{fake_dk.parent}:{os.environ["PATH"]}'}
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(cluster['raptor_cache']),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'local',
            '--no-placement-prune',
            '--json',
            '--plan-out', str(plan_file),
        ],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed['mode'] == 'plan'
    assert plan_file.is_file()
    assert json.loads(plan_file.read_text())['mode'] == 'plan'
    assert (cluster['raptor_cache'] / 'builds/cli-old/blob').exists()  # read-only default!
    assert not (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').exists()


def test_cli_validation_grace_hours_and_apply_audit(cluster):
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cli', cluster['tmp'] / 'dk_cli.json', [])
    env = {**os.environ, 'PATH': f'{fake_dk.parent}:{os.environ["PATH"]}'}

    def run_cli(*extra):
        return subprocess.run(
            [
                sys.executable, str(SCRIPT),
                '--root', str(cluster['raptor_cache']),
                '--peerswarm-config', str(cluster['config']),
                '--peerswarm-db', str(cluster['db']),
                '--no-placement-prune',
                *extra,
            ],
            capture_output=True, text=True, env=env, timeout=60,
        )

    assert run_cli('--hosts', 'local', '--plan', '--apply').returncode != 0
    assert run_cli('--hosts', 'local', '--dry-run', '--apply').returncode != 0
    assert run_cli('--hosts', 'local', '--all-build-hosts').returncode != 0
    assert run_cli('--hosts', 'local', '--older-than-hours', '12', '--older-than-days', '1').returncode != 0

    # Create an 18h-old dir and a 6h-old dir relative to real wall clock for CLI test.
    now_real = dt.datetime.now(dt.timezone.utc).timestamp()
    d_18h = cluster['raptor_cache'] / 'builds/age-18h'
    d_6h = cluster['raptor_cache'] / 'builds/age-6h'
    _make_file(d_18h / 'a', age=now_real - 18 * 3600)
    _backdate_tree(d_18h, age=now_real - 18 * 3600)
    _make_file(d_6h / 'b', age=now_real - 6 * 3600)
    _backdate_tree(d_6h, age=now_real - 6 * 3600)

    # Default 24h plan selects neither; 12h plan selects only age-18h.
    p24 = run_cli('--hosts', 'local', '--json')
    assert p24.returncode == 0, p24.stderr
    assert json.loads(p24.stdout)['hosts'][0]['candidates'] == []

    p12 = run_cli('--hosts', 'local', '--older-than-hours', '12', '--json')
    assert p12.returncode == 0, p12.stderr
    assert [c['rel'] for c in json.loads(p12.stdout)['hosts'][0]['candidates']] == ['builds/age-18h']
    assert d_18h.exists()  # still read-only!

    # Explicit --apply --actor claude removes only age-18h and writes audit + cache-gc.log.
    a12 = run_cli('--hosts', 'local', '--older-than-hours', '12', '--apply', '--actor', 'claude', '--json')
    assert a12.returncode == 0, a12.stderr
    assert not d_18h.exists()
    assert d_6h.exists()
    audit_rows = [json.loads(l) for l in (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert any(r['event'] == 'gc.remove' and r['actor'] == 'claude' and r['target'] == str(d_18h) for r in audit_rows)
    assert 'multihost-apply actor=claude' in (cluster['raptor_cache'] / 'cache-gc.log').read_text()


def test_symlink_escape_refused_docker_failure_aborts_and_slot_lease_mapping(cluster):
    raptor_cache = cluster['raptor_cache']
    outside = cluster['tmp'] / 'outside_secret'
    _make_file(outside / 'important.txt')
    (raptor_cache / 'builds').mkdir(parents=True, exist_ok=True)
    (raptor_cache / 'targets').mkdir(parents=True, exist_ok=True)
    (raptor_cache / 'builds/escape-link').symlink_to(outside)
    (raptor_cache / 'targets/escape-link').symlink_to(outside)

    # Old wip-slot mapped to a non-exclusive held lease naming the slot -> protects the instance!
    _make_file(
        raptor_cache / 'wip-slots/inst-alpha/slot-live.json',
        age=OLD_TS,
        content=json.dumps({'slot': 'slot-live', 'wip_instance': 'inst-alpha'}).encode(),
    )
    _make_file(raptor_cache / 'builds/wip-inst-alpha/slot')
    _backdate_tree(raptor_cache / 'builds/wip-inst-alpha')

    # Unreferenced wip-run layout should be removed and its empty parent dirs pruned.
    _make_file(raptor_cache / 'wip-run/old-inst/slot/serve-x/bin/cuteafd')
    _backdate_tree(raptor_cache / 'wip-run/old-inst')

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, command) "
        "VALUES ('[\"gpu0\"]', 0, 'held', 'codex', './run.sh --wip slot-live')"
    )
    conn.commit()
    conn.close()

    # 1. Failing Docker aborts host fail-closed exit 2 without touching anything.
    bad_dk = _make_fake_docker(cluster['tmp'] / 'dk_fail', cluster['tmp'] / 'dk_fail.json', [], fail_ps=True)
    ec_fail, rep_fail = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        docker_bin=str(bad_dk),
    )
    assert ec_fail == 2
    assert rep_fail['hosts'][0]['status'] == 'error'
    assert 'docker_unavailable' in rep_fail['hosts'][0]['error']
    assert (raptor_cache / 'wip-run/old-inst/slot/serve-x/bin/cuteafd').exists()

    # 2. Working Docker removes unreferenced wip-run, prunes empty parents, keeps lease-mapped wip-inst-alpha & outside!
    ok_dk = _make_fake_docker(cluster['tmp'] / 'dk_ok', cluster['tmp'] / 'dk_ok.json', [])
    ec_ok, _rep_ok = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        docker_bin=str(ok_dk),
    )
    assert ec_ok == 0
    assert (outside / 'important.txt').exists()
    assert (raptor_cache / 'builds/escape-link').is_symlink()
    assert (raptor_cache / 'builds/wip-inst-alpha/slot').exists()
    assert not (raptor_cache / 'wip-run/old-inst').exists()


def test_spark_docker_init_entrypoint_sleep_and_own_env_pid_vs_external_pid(cluster, monkeypatch):
    """Spark containers run `/sbin/docker-init -- /usr/local/bin/cuteafd-entrypoint sleep infinity`
    and carry `WIP_ROOT=...` in their own /proc/<pid>/environ; own idle PIDs must not falsely
    block cleanup, while any external host PID referencing /wip MUST still protect it."""
    kakapo_cache = cluster['remote_caches']['kakapo']
    wip_idle = kakapo_cache / 'builds/wip-spark-init-idle'
    wip_ext = kakapo_cache / 'builds/wip-spark-init-ext'
    _make_file(wip_idle / 'slots/s1/META.json')
    _backdate_tree(wip_idle)
    _make_file(wip_ext / 'slots/s1/META.json')
    _backdate_tree(wip_ext)

    c_idle = _container_obj('7' * 64, 'cuteafd-spark-expert-wip-spark-init-idle', running=True, wip_mount=wip_idle, wip_instance='spark-init-idle')
    c_ext = _container_obj('8' * 64, 'cuteafd-spark-expert-wip-spark-init-ext', running=True, wip_mount=wip_ext, wip_instance='spark-init-ext')
    top_map = {
        '7' * 64: [0, 'PID PPID COMMAND COMMAND\n2120031 2120008 docker-init /sbin/docker-init -- /usr/local/bin/cuteafd-entrypoint sleep infinity\n2120099 2120031 sleep sleep infinity\n'],
        '8' * 64: [0, 'PID PPID COMMAND COMMAND\n3120031 3120008 docker-init /sbin/docker-init -- /usr/local/bin/cuteafd-entrypoint sleep infinity\n3120099 3120031 sleep sleep infinity\n'],
    }
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_init', cluster['tmp'] / 'dk_init.json', [c_idle, c_ext], top_map=top_map)

    # Simulate /proc showing own idle PIDs for BOTH containers, PLUS an external host PID 999999 for wip_ext!
    monkeypatch.setattr(
        agent,
        '_process_paths',
        lambda root, ignore_self_pid=True: (
            {
                agent._real(wip_idle): {2120031, 2120099},
                agent._real(wip_ext): {3120031, 3120099, 999999},
            },
            0,
        ),
    )

    out = agent.run_host_agent({
        'host': 'kakapo',
        'role': 'lan-build-seed',
        'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(kakapo_cache),
        'docker_bin': str(fake_dk),
    })
    assert out['status'] == 'ok'
    cand_targets = {c['target'] for c in out['candidates']}
    assert 'cuteafd-spark-expert-wip-spark-init-idle' in cand_targets
    assert str(agent._real(wip_idle)) in cand_targets
    assert 'cuteafd-spark-expert-wip-spark-init-ext' not in cand_targets
    assert str(agent._real(wip_ext)) not in cand_targets
    kept_map = {k['target']: k['reasons'] for k in out['kept']}
    assert any('wip_mount_in_use_by_process' in r for r in kept_map['cuteafd-spark-expert-wip-spark-init-ext'])


