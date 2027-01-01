"""Multi-host fail-closed cache-gc tests (Item #584, R1 + R2 Review #1794).

All destructive --apply checks run strictly inside isolated tmp_path directories
with mocked SSH/Docker/PeerSwarm/SQLite state — never against live hosts.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import datetime as dt
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import socket
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / 'scripts/dev/cache-gc'
sys.path.insert(0, str(ROOT / 'scripts/lib'))

import cache_gc_host_agent as agent
import cache_gc_multihost as mh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

_REAL_SCAN_PROCESSES_DETAILED = agent._scan_processes_detailed
_REAL_PROC_CHECK_TARGET = agent._proc_check_target
_REAL_SCAN_LIVE_DRIVER_REFS = agent.scan_live_driver_refs
_REAL_KACHE_DAEMON_PIDS = agent._kache_daemon_pids
_REAL_GPU_COMPUTE_PIDS = agent._gpu_compute_pids
_REAL_ACTIVE_LOCAL_WIP_SH_PIDS = agent._active_local_wip_sh_pids
_REAL_COLLECT_COORDINATOR_LIVE_PIDS = mh._collect_coordinator_live_pids
_REAL_RUN_LOCAL_SUBPROC = mh.run_local_host_agent_subprocess

FIXED_NOW = dt.datetime(2026, 12, 10, 12, 0, 0, tzinfo=dt.timezone.utc)
NOW_TS = FIXED_NOW.timestamp()
OLD_TS = NOW_TS - 72 * 3600  # 72h old (> 24h default grace + 24h relatime lag)
FRESH_TS = NOW_TS - 1800     # 30m old (< 24h default grace)

SAMPLE_PEERSWARM_TOML = textwrap.dedent("""\
    [project]
    name = "cuteafd"
    state_dir = "peerswarm.state"
    coordinator_host = "raptor"

    [resources]
    order = ["sparks", "gpu0", "gpu1", "rhea", "moa", "kakapo", "cassowary", "maxq", "maxq-build", "build", "export-mem", "cpu-gate"]

    [resources.definitions.sparks]
    capacity = 1

    [resources.definitions.gpu0]
    capacity = 1

    [resources.definitions.gpu1]
    capacity = 1

    [resources.definitions.build]
    capacity = 5

    [resources.definitions.export-mem]
    capacity = 1

    [resources.definitions.cpu-gate]
    capacity = 3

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
    pressure_check = true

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

    [[remote_hosts]]
    host = "kakapo"
    role = "lan-build-seed"

    [[remote_hosts]]
    host = "cassowary"
    role = "lan-build-seed"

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
        CREATE TABLE merges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            branch TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending'
        );
        CREATE TABLE reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL DEFAULT 'pending',
            artifact_path TEXT,
            branch TEXT
        );
        CREATE TABLE subagents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            status TEXT NOT NULL DEFAULT 'running',
            worktree_path TEXT
        );
    """)
    conn.commit()
    return conn


def _make_fake_peerswarm(
    bin_dir: Path,
    db_path: Path,
    *,
    busy_locks: set[str] | None = None,
    exit_code_override: int | None = None,
    argv_log: Path | None = None,
) -> Path:
    """Create a stateful fake `peerswarm` CLI implementing `resource hold --wait N --ready-file`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / 'peerswarm'
    busy_json = json.dumps(sorted(busy_locks or set()))
    argv_log_str = str(argv_log) if argv_log is not None else ''
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, signal, sqlite3, sys, time
        from pathlib import Path

        args = sys.argv[1:]
        argv_log_path = {argv_log_str!r}
        if argv_log_path:
            with open(argv_log_path, 'a', encoding='utf-8') as lf:
                lf.write(json.dumps(args) + '\\n')
        if len(args) < 2 or args[0] != 'resource' or args[1] != 'hold':
            sys.stderr.write(f'unsupported fake peerswarm args: {{args}}\\n')
            sys.exit(2)

        def opt(name, default=''):
            if name in args:
                idx = args.index(name)
                if idx + 1 < len(args):
                    return args[idx + 1]
            return default

        lock = opt('--locks')
        locks = [x for x in lock.split(',') if x]
        req_excl = '--exclusive' in args
        ready = opt('--ready-file')
        owner = opt('--owner', 'test')
        task = opt('--task', 'cache-gc')
        override = {exit_code_override!r}
        if override is not None:
            sys.stderr.write(f'simulated peerswarm exit {{override}} for {{lock}}\\n')
            sys.exit(override)
        busy_set = set({busy_json})
        if lock in busy_set or any(lk in busy_set for lk in locks):
            sys.stderr.write(f'lock {{lock}} busy (EXIT_WAIT_TIMEOUT=75)\\n')
            sys.exit(75)

        db_path = Path({str(db_path)!r})
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            # Fail wait if any held/queued exclusive ticket already covers any requested lock,
            # if requesting --exclusive while any slot is held/queued, or if sparks (cap 1) is held.
            rows = conn.execute(
                "SELECT seq, resources_json, exclusive, state FROM resource_tickets WHERE state IN ('held','queued')"
            ).fetchall()
            sparks_held = 0
            lock_set = set(locks)
            for seq, rjson, excl, st in rows:
                try:
                    res_list = json.loads(rjson)
                except ValueError:
                    continue
                if lock_set & set(res_list):
                    if excl or req_excl:
                        sys.stderr.write(f'ticket #{{seq}} ({{st}}, excl={{excl}}) blocks {{lock}} (req_excl={{req_excl}})\\n')
                        sys.exit(75)
                    if st == 'held' and 'sparks' in lock_set and 'sparks' in res_list:
                        sparks_held += 1
            if 'sparks' in lock_set and sparks_held >= 1:
                sys.stderr.write(f'sparks capacity 1 already held\\n')
                sys.exit(75)

            cur = conn.execute(
                "INSERT INTO resource_tickets (resources_json, exclusive, state, pid, owner, task, command) "
                "VALUES (?, ?, 'held', ?, ?, ?, 'peerswarm resource hold')",
                (json.dumps(locks), 1 if req_excl else 0, os.getpid(), owner, task),
            )
            seq = cur.lastrowid
            conn.commit()
        finally:
            conn.close()

        stop = {{'flag': False}}
        def handle(_s, _f):
            stop['flag'] = True
        signal.signal(signal.SIGTERM, handle)
        signal.signal(signal.SIGINT, handle)

        if ready:
            p = Path(ready)
            tmp = p.with_suffix('.tmp')
            tmp.write_text(
                json.dumps({{'ticket_seq': seq, 'resources': locks, 'exclusive': req_excl}}),
                encoding='utf-8',
            )
            os.replace(tmp, p)

        while not stop['flag']:
            time.sleep(0.02)

        conn2 = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            conn2.execute("UPDATE resource_tickets SET state = 'released' WHERE seq = ?", (seq,))
            conn2.commit()
        finally:
            conn2.close()
        sys.exit(0)
    """), encoding='utf-8')
    script.chmod(0o755)
    return script


def _make_fake_docker(
    bin_dir: Path,
    state_file: Path,
    containers: list[dict],
    *,
    top_map: dict[str, tuple[int, str]] | None = None,
    fail_ps: bool = False,
    fail_rm_ids: list[str] | None = None,
    after_ps: list[dict] | None = None,
    inspect_stderr: str = '',
    images: list[dict] | None = None,
    build_cache_records: list[dict] | None = None,
    unique_image_sizes: dict[str, str] | None = None,
    builder_prune_reclaimed: str = '0B',
    fail_image_rm_ids: list[str] | None = None,
    conflict_image_rm_ids: dict[str, str] | None = None,
    fail_builder_prune: bool = False,
    on_image_inspect_retag: dict[str, list[str]] | None = None,
    on_image_inspect_add_digests: dict[str, list[str]] | None = None,
) -> Path:
    """Create a stateful fake `docker` executable supporting ps, inspect, top, stop, rm [-v],
    images, image inspect/rm, system df, and builder prune.

    after_ps[n] changes the containers right after the n-th `ps` printed its list: ids under 'remove'
    disappear and containers under 'add' start. inspect_stderr makes every inspect fail with that text too.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    state_file.write_text(json.dumps({
        'containers': containers,
        'top_map': top_map or {},
        'fail_ps': fail_ps,
        'fail_rm_ids': list(fail_rm_ids or []),
        'after_ps': list(after_ps or []),
        'inspect_stderr': inspect_stderr,
        'images': list(images or []),
        'build_cache_records': list(build_cache_records or []),
        'unique_image_sizes': dict(unique_image_sizes or {}),
        'builder_prune_reclaimed': builder_prune_reclaimed,
        'fail_image_rm_ids': list(fail_image_rm_ids or []),
        'conflict_image_rm_ids': dict(conflict_image_rm_ids or {}),
        'fail_builder_prune': fail_builder_prune,
        'on_image_inspect_retag': dict(on_image_inspect_retag or {}),
        'on_image_inspect_add_digests': dict(on_image_inspect_add_digests or {}),
        'stopped': [],
        'removed': [],
        'rm_argvs': [],
        'inspect_calls': [],
        'removed_images': [],
        'image_rm_argvs': [],
        'builder_prune_argvs': [],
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
            if state.get('after_ps'):
                change = state['after_ps'].pop(0)
                state['containers'] = [
                    c for c in state['containers'] if c['Id'] not in change.get('remove', [])
                ] + change.get('add', [])
                state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            sys.exit(0)
        if cmd == 'inspect':
            # Strip optional --format <fmt> flags to find target IDs.
            ids = []
            i = 1
            while i < len(args):
                if args[i] in ('--format', '-f') and i + 1 < len(args):
                    i += 2
                    continue
                if args[i].startswith('--format='):
                    i += 1
                    continue
                ids.append(args[i])
                i += 1
            state.setdefault('inspect_calls', []).append(ids)
            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            wanted = set(ids)
            out = [c for c in state['containers'] if c['Id'] in wanted or c['Name'].lstrip('/') in wanted]
            print(json.dumps(out))
            known = {{c['Id'] for c in out}} | {{c['Name'].lstrip('/') for c in out}}
            errors = [f'error: no such object: {{i}}\\n' for i in ids if i not in known]
            if state.get('inspect_stderr'):
                errors.append(state['inspect_stderr'] + '\\n')
            sys.stderr.write(''.join(errors))
            sys.exit(1 if errors else 0)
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
            state.setdefault('rm_argvs', []).append(args[1:])
            if cid in state.get('fail_rm_ids', []):
                state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                sys.stderr.write(f'Error response from daemon: cannot remove {{cid}}\\n')
                sys.exit(1)
            state['removed'].append(cid)
            state['containers'] = [c for c in state['containers'] if c['Id'] != cid]
            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            sys.exit(0)
        if cmd == 'images':
            if state.get('fail_ps'):
                sys.stderr.write('Cannot connect to Docker daemon\\n')
                sys.exit(1)
            for img in state.get('images', []):
                print(img['Id'])
            sys.exit(0)
        if cmd == 'image' and len(args) >= 2:
            sub = args[1]
            if sub == 'inspect':
                targets = args[2:]
                retag_map = state.get('on_image_inspect_retag') or {{}}
                digest_map = state.get('on_image_inspect_add_digests') or {{}}
                changed = False
                if len(targets) == 1 and targets[0] in retag_map:
                    new_tags = retag_map.pop(targets[0])
                    for img in state.get('images', []):
                        if img['Id'] == targets[0]:
                            img['RepoTags'] = list(new_tags)
                    changed = True
                if len(targets) == 1 and targets[0] in digest_map:
                    extra_digs = digest_map.pop(targets[0])
                    for img in state.get('images', []):
                        if img['Id'] == targets[0]:
                            img['RepoDigests'] = list(img.get('RepoDigests') or []) + list(extra_digs)
                    changed = True
                if changed:
                    state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                wanted = set(targets)
                out = [
                    img for img in state.get('images', [])
                    if img['Id'] in wanted or any(t in wanted for t in (img.get('RepoTags') or []))
                ]
                known = {{img['Id'] for img in out}}
                for img in out:
                    for t in (img.get('RepoTags') or []):
                        known.add(t)
                missing = [t for t in targets if t not in known]
                if missing:
                    for m in missing:
                        sys.stderr.write(f'Error: No such image: {{m}}\\n')
                    sys.exit(1)
                print(json.dumps(out))
                sys.exit(0)
            if sub == 'rm':
                rm_args = args[2:]
                state.setdefault('image_rm_argvs', []).append(rm_args)
                if any(a in ('-f', '--force') for a in rm_args):
                    state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                    sys.stderr.write('FORBIDDEN: docker image rm -f must never be called\\n')
                    sys.exit(99)
                rm_targets = [a for a in rm_args if not a.startswith('-')]
                fail_ids = set(state.get('fail_image_rm_ids') or [])
                conflict_map = state.get('conflict_image_rm_ids') or {{}}
                used_ids = {{c.get('Image', '') for c in state.get('containers', []) if c.get('Image')}}
                used_refs = {{(c.get('Config') or {{}}).get('Image', '') for c in state.get('containers', []) if (c.get('Config') or {{}}).get('Image')}}
                all_imgs = list(state.get('images', []))
                parent_refs = {{other.get('Parent', '') for other in all_imgs if other.get('Parent')}}
                remaining = []
                removed_any = False
                for img in all_imgs:
                    iid = img['Id']
                    tags = list(img.get('RepoTags') or [])
                    clean_t = [t for t in tags if t and t != '<none>:<none>']
                    matched_by_id = iid in rm_targets
                    matched_tags = [t for t in tags if t in rm_targets]
                    if not matched_by_id and not matched_tags:
                        remaining.append(img)
                        continue
                    if iid in fail_ids:
                        state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                        sys.stderr.write(f'Error response from daemon: cannot remove image {{iid}}\\n')
                        sys.exit(1)
                    if iid in conflict_map:
                        state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                        sys.stderr.write(conflict_map[iid].rstrip('\\n') + '\\n')
                        sys.exit(1)
                    if iid in used_ids or any(t in used_refs for t in tags):
                        state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                        sys.stderr.write(f'Error response from daemon: conflict: unable to delete {{iid[:19]}} (must be forced) - image is being used by container\\n')
                        sys.exit(1)
                    if matched_by_id:
                        if len(clean_t) > 1:
                            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                            sys.stderr.write(f'Error response from daemon: conflict: unable to delete {{iid[:19]}} (must be forced) - image is referenced in multiple repositories\\n')
                            sys.exit(1)
                        if iid in parent_refs:
                            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                            sys.stderr.write(f'Error response from daemon: conflict: unable to delete {{iid[:19]}} (cannot be forced) - image has dependent child images\\n')
                            sys.exit(1)
                        removed_any = True
                        state.setdefault('removed_images', []).append(iid)
                    else:
                        leftover = [t for t in tags if t not in matched_tags]
                        if leftover:
                            img['RepoTags'] = leftover
                            remaining.append(img)
                            removed_any = True
                        else:
                            removed_any = True
                            state.setdefault('removed_images', []).append(iid)
                if not removed_any:
                    state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                    sys.stderr.write(f'Error: No such image: {{rm_args}}\\n')
                    sys.exit(1)
                state['images'] = remaining
                state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                sys.exit(0)
        if cmd == 'system' and len(args) >= 2 and args[1] == 'df':
            if '-v' in args:
                uniq_map = state.get('unique_image_sizes') or {{}}
                imgs_df = [
                    {{
                        'ID': img['Id'],
                        'UniqueSize': uniq_map.get(img['Id'], f"{{int(img.get('Size', 0))}}B"),
                    }}
                    for img in state.get('images', [])
                ]
                print(json.dumps({{
                    'Images': imgs_df,
                    'BuildCache': state.get('build_cache_records') or [],
                }}))
                sys.exit(0)
            sys.exit(0)
        if cmd == 'builder' and len(args) >= 2 and args[1] == 'prune':
            state.setdefault('builder_prune_argvs', []).append(args[2:])
            if state.get('fail_builder_prune'):
                state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
                sys.stderr.write('Error response from daemon: builder prune failed\\n')
                sys.exit(1)
            reclaimed_s = state.get('builder_prune_reclaimed', '0B')
            state['build_cache_records'] = []
            state_path.write_text(json.dumps(state, indent=2), encoding='utf-8')
            print(f'Total reclaimed space: {{reclaimed_s}}')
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
    working_dir: str = '',
    status: str | None = None,
    image_id: str = '',
    image_ref: str = '',
    labels: dict[str, str] | None = None,
) -> dict:
    mounts = []
    if wip_mount is not None:
        mounts.append({'Type': 'bind', 'Source': str(wip_mount), 'Destination': '/wip'})
    for src, dst in (extra_mounts or []):
        mounts.append({'Type': 'bind', 'Source': str(src), 'Destination': dst})
    env = [f'WIP_INSTANCE={wip_instance}'] if wip_instance is not None else []
    cfg = {
        'Entrypoint': ['/usr/local/bin/cuteafd-entrypoint'],
        'Cmd': cmd if cmd is not None else ['sleep', 'infinity'],
        'Env': env,
    }
    if working_dir:
        cfg['WorkingDir'] = working_dir
    if image_ref:
        cfg['Image'] = image_ref
    if labels:
        cfg['Labels'] = dict(labels)
    effective_status = status if status is not None else ('running' if running else 'exited')
    obj = {
        'Id': cid,
        'Name': '/' + name.lstrip('/'),
        'Created': created,
        'State': {
            'Status': effective_status,
            'Running': running,
            'Paused': False,
            'Restarting': False,
            'StartedAt': started,
            'FinishedAt': '0001-01-01T00:00:00Z' if (running or effective_status == 'created') else finished,
        },
        'Config': cfg,
        'Mounts': mounts,
    }
    if image_id:
        obj['Image'] = image_id
    return obj


def _build_cluster_at(base_dir: Path, monkeypatch) -> dict:
    repo = base_dir / 'repo'
    repo.mkdir()
    cfg = repo / 'peerswarm.toml'
    cfg.write_text(SAMPLE_PEERSWARM_TOML, encoding='utf-8')
    # Minimal repo entrypoint stubs so relative `./run.sh` / `wip.sh` commands in fixtures resolve cleanly.
    for stub_name in ('run.sh', 'wip.sh', 'build.sh', 'stop.sh'):
        (repo / stub_name).write_text('#!/usr/bin/env bash\n# test stub\n', encoding='utf-8')
    state_dir = repo / 'peerswarm.state'
    raptor_cache = state_dir / 'caches'
    raptor_cache.mkdir(parents=True)
    db_path = state_dir / 'work' / 'peerswarm.db'
    conn = _init_peerswarm_db(db_path)
    conn.close()

    fake_ps = _make_fake_peerswarm(base_dir / 'ps_bin', db_path)
    monkeypatch.setenv('PEERSWARM_BIN', str(fake_ps))

    # Hermetic host-liveness sandbox (#18457): route /proc, live-driver, kache-daemon,
    # nvidia-smi/systemctl/gh, and in-process + CLI/SSH subprocess runs through per-test stubs.
    fake_proc = base_dir / 'fake_proc'
    fake_proc.mkdir(exist_ok=True)
    hermetic_bin = base_dir / 'hermetic_bin'
    default_nvsmi = _make_fake_nvidia_smi(hermetic_bin, [])
    for stub_name, stub_body in (('systemctl', '#!/bin/sh\necho offline\nexit 1\n'), ('gh', '#!/bin/sh\nexit 1\n')):
        (p := hermetic_bin / stub_name).write_text(stub_body, encoding='utf-8')
        p.chmod(0o755)
    hermetic_site = base_dir / 'hermetic_site'
    hermetic_site.mkdir(exist_ok=True)
    (hermetic_site / 'sitecustomize.py').write_text(textwrap.dedent("""\
        import importlib.machinery, importlib.util, os, pathlib, sys
        _here = os.path.dirname(os.path.realpath(__file__))
        _prev = importlib.machinery.PathFinder.find_spec('sitecustomize', [p for p in sys.path if os.path.realpath(p or '.') != _here])
        if _prev is not None and _prev.loader is not None:
            _prev.loader.exec_module(importlib.util.module_from_spec(_prev))
        if _fp := os.environ.get('CUTEAFD_TEST_FAKE_PROC'):
            _orig = pathlib.Path.__init__
            pathlib.Path.__init__ = lambda self, *a: _orig(self, _fp) if (len(a) == 1 and a[0] == '/proc') else _orig(self, *a)
    """), encoding='utf-8')

    def _cli_env(*, docker_bin: Path | None = None, peerswarm_bin: Path | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = minimal_env()
        parts = ([str(Path(docker_bin).parent)] if docker_bin is not None else []) + [str(hermetic_bin)]
        if base_path := (env.get('PATH') or os.environ.get('PATH', '')):
            parts.append(base_path)
        env['PATH'] = ':'.join(parts)
        pp = env.get('PYTHONPATH', '')
        env['PYTHONPATH'] = pp if pp.split(':', 1)[0] == str(hermetic_site) else (f'{hermetic_site}:{pp}' if pp else str(hermetic_site))
        env['CUTEAFD_TEST_FAKE_PROC'] = str(fake_proc)
        env['PEERSWARM_BIN'] = str(fake_ps if peerswarm_bin is None else peerswarm_bin)
        if extra:
            env.update(extra)
        return env

    def _expose_real_pid(pid: int) -> Path:
        link = fake_proc / str(int(pid))
        if not link.exists() and not link.is_symlink():
            link.symlink_to(Path('/proc') / str(int(pid)))
        return link

    def _hermetic_scan_procs(root, *, ignore_self_pid=True, ignore_own_cmdline=False, proc_root=None, extra_roots=()):
        return _REAL_SCAN_PROCESSES_DETAILED(
            root,
            ignore_self_pid=ignore_self_pid,
            ignore_own_cmdline=ignore_own_cmdline,
            proc_root=fake_proc if proc_root is None else proc_root,
            extra_roots=extra_roots,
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

    def _hermetic_gpu_pids(nvidia_smi_bin='nvidia-smi'):
        resolved_bin = str(default_nvsmi) if nvidia_smi_bin == 'nvidia-smi' else nvidia_smi_bin
        return _REAL_GPU_COMPUTE_PIDS(nvidia_smi_bin=resolved_bin)

    def _hermetic_local_subproc(
        payload: dict,
        *,
        timeout_secs: int = mh.DEFAULT_PLAN_TIMEOUT,
        python_bin: str = sys.executable,
        stream_stderr: bool = False,
    ) -> dict:
        if python_bin != sys.executable:
            return _REAL_RUN_LOCAL_SUBPROC(
                payload, timeout_secs=timeout_secs, python_bin=python_bin, stream_stderr=stream_stderr,
            )
        return agent.run_host_agent(dict(payload))

    def _hermetic_live_pids(proc_root=None):
        return _REAL_COLLECT_COORDINATOR_LIVE_PIDS(fake_proc if proc_root is None else proc_root)

    def _hermetic_local_wip_sh(proc_root=None):
        return _REAL_ACTIVE_LOCAL_WIP_SH_PIDS(fake_proc if proc_root is None else proc_root)

    hermetic_legacy = base_dir / 'hermetic_legacy_cache'
    hermetic_legacy.mkdir(exist_ok=True)
    hermetic_remote_tmp = base_dir / 'hermetic_remote_tmp'
    hermetic_remote_tmp.mkdir(exist_ok=True)
    hermetic_remote_var_tmp = base_dir / 'hermetic_remote_var_tmp'
    hermetic_remote_var_tmp.mkdir(exist_ok=True)

    monkeypatch.setattr(agent, '_scan_processes_detailed', _hermetic_scan_procs)
    monkeypatch.setattr(agent, '_proc_check_target', _hermetic_proc_check)
    monkeypatch.setattr(agent, 'scan_live_driver_refs', _hermetic_live_drivers)
    monkeypatch.setattr(agent, '_kache_daemon_pids', _hermetic_kache_pids)
    monkeypatch.setattr(agent, '_gpu_compute_pids', _hermetic_gpu_pids)
    monkeypatch.setattr(agent, '_active_local_wip_sh_pids', _hermetic_local_wip_sh)
    monkeypatch.setattr(mh, '_collect_coordinator_live_pids', _hermetic_live_pids)
    monkeypatch.setattr(mh, 'DEFAULT_LEGACY_CACHE_ROOT', str(hermetic_legacy))
    monkeypatch.setattr(mh, 'DEFAULT_REMOTE_TMP_ROOT', str(hermetic_remote_tmp))
    monkeypatch.setattr(mh, 'DEFAULT_REMOTE_VAR_TMP_ROOT', str(hermetic_remote_var_tmp))
    monkeypatch.setattr(mh, 'run_local_host_agent_subprocess', _hermetic_local_subproc)

    remote_caches = {}
    for host in ('maxq', 'kakapo', 'cassowary', 'ostrich', 'dodo'):
        rc = base_dir / f'remote_{host}' / 'caches'
        rc.mkdir(parents=True)
        remote_caches[host] = rc

    return {
        'repo': repo,
        'config': cfg,
        'db': db_path,
        'raptor_cache': raptor_cache,
        'remote_caches': remote_caches,
        'peerswarm_bin': fake_ps,
        'fake_proc': fake_proc,
        'cli_env': _cli_env,
        'expose_pid': _expose_real_pid,
        'tmp': base_dir,
    }


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """Build an isolated multi-host cluster fixture with stateful fake peerswarm CLI."""
    return _build_cluster_at(tmp_path, monkeypatch)


def _build_relatime_cluster(base_dir, monkeypatch):
    # #1108: small tmpfs inode numbers collide with unrelated host locks after
    # reboot. All fixture stores share one filesystem. Probe the kernel lock
    # device because on btrfs it can differ from stat().st_dev.
    with tempfile.TemporaryFile(dir=base_dir) as probe:
        fcntl.flock(probe, fcntl.LOCK_EX)
        info = Path(f'/proc/self/fdinfo/{probe.fileno()}').read_text()
        lock = next(line for line in info.splitlines() if line.startswith('lock:'))
        device = lock.split()[-3].rsplit(':', 1)[0]

    def fixture_lock_inodes():
        inodes = set()
        for line in Path('/proc/locks').read_text().splitlines():
            dev, _, ino = line.split()[-3].rpartition(':')
            if dev == device:
                inodes.add(int(ino))
        return inodes

    monkeypatch.setattr(agent, 'held_lock_inodes', fixture_lock_inodes)
    return _build_cluster_at(base_dir, monkeypatch)


@pytest.fixture
def relatime_cluster(tmp_path, monkeypatch):
    """Isolated cluster fixture guaranteed to sit on a non-noatime mount (uses /dev/shm when /tmp is noatime)."""
    if not agent._check_build_cache_mount_atime(tmp_path):
        yield _build_relatime_cluster(tmp_path, monkeypatch)
        return
    shm = Path('/dev/shm')
    if shm.is_dir() and not agent._check_build_cache_mount_atime(shm):
        with tempfile.TemporaryDirectory(dir=str(shm), prefix='cuteafd-gc-relatime-') as td:
            yield _build_relatime_cluster(Path(td), monkeypatch)
            return
    pytest.skip('no non-noatime writable test filesystem available (/tmp and /dev/shm are both noatime)')


def test_relatime_cluster_ignores_foreign_lock_with_same_inode(relatime_cluster, monkeypatch):
    target = relatime_cluster['tmp'] / 'lock-target'
    with target.open('wb') as fh:
        ino = target.stat().st_ino
        read_text = Path.read_text

        def with_foreign_lock(path, *args, **kwargs):
            text = read_text(path, *args, **kwargs)
            if path == Path('/proc/locks'):
                text += f'999: FLOCK ADVISORY WRITE 1 fff:fffff:{ino} 0 EOF\n'
            return text

        monkeypatch.setattr(Path, 'read_text', with_foreign_lock)
        assert ino not in agent.held_lock_inodes()
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert ino in agent.held_lock_inodes()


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
    # Verify host->shared-lock mapping (I7) and host->exclusive-build-lock mapping (I-B)
    assert inv.host_shared_lock['raptor'] == 'build'
    assert inv.host_shared_lock['maxq'] == 'maxq-build'
    assert inv.host_shared_lock['kakapo'] == 'kakapo'
    assert inv.host_shared_lock['cassowary'] == 'cassowary'
    assert inv.host_shared_lock['rhea'] == 'rhea'
    assert inv.host_shared_lock['moa'] == 'moa'
    assert inv.host_shared_lock['ostrich'] == 'sparks'
    assert inv.host_exclusive_build_lock['raptor'] == 'build,export-mem,cpu-gate'
    assert inv.host_exclusive_build_lock['maxq'] == 'maxq-build'
    assert inv.host_exclusive_build_lock['kakapo'] == 'kakapo'
    assert inv.host_exclusive_build_lock['cassowary'] == 'cassowary'
    assert inv.host_exclusive_build_lock['rhea'] == 'rhea'
    assert inv.host_exclusive_build_lock['moa'] == 'moa'
    assert inv.host_exclusive_build_lock['ostrich'] == 'sparks'

    with pytest.raises(mh.ConfigError, match='unknown host'):
        mh.resolve_hosts(inv, 'nonexistent-host')
    with pytest.raises(mh.ConfigError, match='invalid host name'):
        mh.resolve_hosts(inv, '-oProxyCommand=evil')


def test_exclusive_lease_skips_host_with_zero_ssh_in_plan_and_apply(cluster):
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

    ec, report = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='raptor,kakapo,cassowary,ostrich',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=fake_remote,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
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
    assert (cluster['remote_caches']['cassowary'] / 'builds/wip-oldcass').exists()
    assert (cluster['remote_caches']['kakapo'] / 'builds/wip-stale').exists()

    ssh_calls.clear()
    ec2, _report2 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo,cassowary',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=fake_remote,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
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
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec == 0
    assert calls == ['plan']
    assert report['hosts'][0]['status'] == 'skipped'
    assert report['hosts'][0]['skip_reason'] == 'exclusive_lease_held'
    assert (cluster['remote_caches']['kakapo'] / 'builds/wip-old').exists()


def test_wip_containers_docker_top_gpu_serving_and_two_phase_apply(cluster):
    kakapo_cache = cluster['remote_caches']['kakapo']

    roots = {}
    for name in ('old-exited', 'idle-up', 'busy-top', 'gpu-busy', 'fresh-mount', 'top-fail', 'recent-up', 'job-ref', 'slot-ref'):
        d = kakapo_cache / 'builds' / f'wip-{name}'
        _make_file(d / 'slots/s1/META.json', age=FRESH_TS if name == 'fresh-mount' else OLD_TS)
        _backdate_tree(d, age=FRESH_TS if name == 'fresh-mount' else OLD_TS)
        roots[name] = d
    _make_file(kakapo_cache / 'kache-helper-old-exited/scripts/build/x.sh')
    _backdate_tree(kakapo_cache / 'kache-helper-old-exited')
    _make_file(kakapo_cache / 'kache/aarch64/blob')
    _backdate_tree(kakapo_cache / 'kache')
    _make_file(kakapo_cache / 'kache-helper/scripts/build/keep.sh')
    _backdate_tree(kakapo_cache / 'kache-helper')

    serving_mount = kakapo_cache / 'wip-run/live-serve/bin'
    _make_file(serving_mount / 'cuteafd')
    _backdate_tree(kakapo_cache / 'wip-run/live-serve')

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES ('build-job-ref', 'u1.service', 'kakapo', 'claude', ?, '[\"kakapo\"]', 'WIP_INSTANCE=job-ref ./wip.sh', 'running')",
        (str(cluster['repo']),),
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

    ec, plan_rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=run_kakapo,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec == 0
    kh = plan_rep['hosts'][0]
    assert [s['name'] for s in kh['protected_serving_containers']] == ['cuteafd-spark-expert-default-0']
    cand_c = {c['target']: c['reason'] for c in kh['candidates'] if c['kind'] == 'wip_container'}
    assert cand_c == {
        'cuteafd-spark-expert-wip-old-exited': 'exited_wip_container_idle',
        'cuteafd-spark-expert-wip-idle-up': 'verified_idle_sleep_wip_container',
    }
    cand_paths = {c['rel']: c for c in kh['candidates'] if c['kind'] != 'wip_container'}
    # Item #979: single-pass planning unlocks builds/wip-* roots mounted only by planned-removable containers
    # and links them via depends_on_container_ids + reason=idle_after_container_removal.
    assert set(cand_paths) == {'kache-helper-old-exited', 'builds/wip-old-exited', 'builds/wip-idle-up'}
    assert cand_paths['builds/wip-old-exited']['reason'] == 'idle_after_container_removal'
    assert cand_paths['builds/wip-old-exited']['meta']['depends_on_container_ids'] == ['a' * 64]
    assert cand_paths['builds/wip-idle-up']['reason'] == 'idle_after_container_removal'
    assert cand_paths['builds/wip-idle-up']['meta']['depends_on_container_ids'] == ['b' * 64]

    kept_by_target = {k['target']: k['reasons'] for k in kh['kept']}
    assert any('active_container_processes' in r for r in kept_by_target['cuteafd-spark-expert-wip-busy-top'])
    assert any('active_gpu_process' in r for r in kept_by_target['cuteafd-spark-expert-wip-gpu-busy'])
    assert any('wip_mount_recently_modified' in r for r in kept_by_target['cuteafd-spark-expert-wip-fresh-mount'])
    assert any('docker_top_failed' in r for r in kept_by_target['cuteafd-spark-expert-wip-top-fail'])
    assert any('within_grace_window' in r for r in kept_by_target['cuteafd-spark-expert-wip-recent-up'])
    assert any('referenced_by_active_job' in r for r in kept_by_target['cuteafd-spark-expert-wip-job-ref'])
    assert any('recent_wip_slot' in r for r in kept_by_target['cuteafd-spark-expert-wip-slot-ref'])

    st_after_plan = json.loads(dk_state.read_text())
    assert st_after_plan['removed'] == [] and st_after_plan['stopped'] == []
    assert roots['old-exited'].exists() and roots['idle-up'].exists()

    ec2, apply_rep1 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=run_kakapo,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec2 == 0
    st_after = json.loads(dk_state.read_text())
    assert st_after['stopped'] == ['b' * 64]
    assert set(st_after['removed']) == {'a' * 64, 'b' * 64}
    # N4: Verify `docker rm -v` was used to prevent leaking anonymous volumes!
    assert all('-v' in argv for argv in st_after['rm_argvs']), st_after['rm_argvs']
    # I1: Verify Phase 1 did targeted single-container `docker inspect <cid>` (length 1)!
    single_inspects = [ids for ids in st_after['inspect_calls'] if len(ids) == 1]
    assert ['a' * 64] in single_inspects and ['b' * 64] in single_inspects

    # Item #979: Single pass removes containers in Phase 1 AND their unlocked builds/wip-* roots in Phase 2!
    assert not roots['old-exited'].exists()
    assert not roots['idle-up'].exists()
    assert not (kakapo_cache / 'kache-helper-old-exited').exists()
    for survivor in ('busy-top', 'gpu-busy', 'fresh-mount', 'top-fail', 'recent-up', 'job-ref', 'slot-ref'):
        assert roots[survivor].exists(), survivor
    assert serving_mount.exists()
    assert (kakapo_cache / 'kache/aarch64/blob').exists()
    assert (kakapo_cache / 'kache-helper/scripts/build/keep.sh').exists()

    # B1: Host-side durable intent + result audit rows exist on kakapo AND coordinator,
    # with Phase-1 container removals strictly preceding Phase-2 filesystem deletions!
    host_audit = [json.loads(line) for line in (kakapo_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    c_res_idx = next(
        i for i, r in enumerate(host_audit)
        if r['event'] == 'gc.delete_result' and r['target'] == 'cuteafd-spark-expert-wip-old-exited' and r['result'] == 'removed'
    )
    f_int_idx = next(
        i for i, r in enumerate(host_audit)
        if r['event'] == 'gc.delete_intent' and r['target'] == str(roots['old-exited'])
    )
    assert c_res_idx < f_int_idx
    assert any(r['event'] == 'gc.delete_intent' and r['target'] == 'cuteafd-spark-expert-wip-old-exited' for r in host_audit)
    assert any(r['event'] == 'gc.delete_result' and r['target'] == str(roots['old-exited']) and r['result'] == 'removed' for r in host_audit)
    assert all(e['actor'] == 'agy' for e in host_audit)

    audit_lines = (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').read_text().splitlines()
    audit_events = [json.loads(line) for line in audit_lines]
    removed_targets = {e['target'] for e in audit_events if e['event'] == 'gc.remove'}
    assert 'cuteafd-spark-expert-wip-old-exited' in removed_targets
    assert 'cuteafd-spark-expert-wip-idle-up' in removed_targets
    assert str(roots['old-exited']) in removed_targets
    assert all(e['actor'] == 'agy' for e in audit_events)


def test_placement_migration_freezes_current_staging_and_both_generations(cluster):
    raptor_cache = cluster['raptor_cache']
    maxq_cache = cluster['remote_caches']['maxq']
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_p', cluster['tmp'] / 'dk_p.json', [])

    shared = 'a' * 32
    for root in (raptor_cache, maxq_cache):
        group = root / 'builds/placement-groups/shared-core' / shared
        _make_file(group / 'GROUP.json')
        _backdate_tree(root / 'builds/placement-groups')
    set_root = raptor_cache / 'builds/placement-sets'
    for key in ('b' * 32, 'c' * 32):
        metadata = {
            'schema': 1, 'required_features': [], 'set_xxh128': key, 'revision': 'a' * 40,
            'groups': [['shared-core', 'draft', shared, 'd' * 32]],
        }
        _make_file(set_root / 'sets' / key / 'SET.json', content=json.dumps(metadata).encode())
    (set_root / 'current').symlink_to('sets/' + 'c' * 32)
    _make_file(set_root / 'refs/runs/active')
    _make_file(set_root / 'transactions/incomplete.json')
    _backdate_tree(set_root)
    _make_file(maxq_cache / 'builds/fork-aaaaaaaa/artifact')
    _backdate_tree(maxq_cache / 'builds/fork-aaaaaaaa')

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

    _make_file(raptor_cache / 'builds/fork-pinned01/roles/sm120/x')
    _backdate_tree(raptor_cache / 'builds/fork-pinned01')
    _make_file(raptor_cache / 'builds/fork-5be0bd96/roles/sm120/x')
    _backdate_tree(raptor_cache / 'builds/fork-5be0bd96')
    _make_file(raptor_cache / 'builds/fork-fresh123/roles/sm120/x', age=FRESH_TS)
    _backdate_tree(raptor_cache / 'builds/fork-fresh123', age=FRESH_TS)
    _make_file(raptor_cache / 'builds/fork-expired9/roles/sm120/x')
    _backdate_tree(raptor_cache / 'builds/fork-expired9')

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

    (raptor_cache / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [
            {'path': 'builds/fork-pinned01', 'owner': 'agy', 'expires': '2026-12-17', 'reason': 'Active Batch #10 build'},
            {'path': 'builds/fork-expired9', 'owner': 'agy', 'expires': '2026-12-01', 'reason': 'Expired build past grace'},
            {'path': 'builds/dev-targets/pinned-hash', 'owner': 'claude', 'expires': '2026-12-15', 'reason': 'Pinned dev target'},
            {'path': 'builds/wip-remote-pinned', 'owner': 'codex', 'expires': '2026-12-15', 'reason': 'Pinned remote wip'},
        ],
    }, indent=2), encoding='utf-8')

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        p = dict(payload)
        p['cache_root'] = str(maxq_cache)
        p['docker_bin'] = str(fake_dk)
        return agent.run_host_agent(p)

    ec_nopr, rep_nopr = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor,maxq',
        keep_newest_placements=0,
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: None,
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_nopr == 0
    human = mh.format_human_report(rep_nopr)
    assert 'placement=frozen (#670)' in human and 'open_pr_check=' not in human
    assert human.count('frozen placement allocated=') >= 2
    raptor_nopr_rels = {c['rel'] for c in rep_nopr['hosts'][0]['candidates']}
    assert 'builds/placement-inputs/cand-batch1-old' not in raptor_nopr_rels
    assert 'builds/placement-inputs/staging-cand-old' not in raptor_nopr_rels

    ec, _rep = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor,maxq',
        keep_newest_placements=0,
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {'3' * 40: 999},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec == 0

    assert (raptor_cache / 'builds/placement-inputs/cand-batch11/INPUTS.json').exists()
    assert (raptor_cache / 'builds/v4-placement-inputs/cand-v4-batch11/INPUTS.json').exists()
    assert (raptor_cache / 'builds/placement-inputs/cand-open-pr/INPUTS.json').exists()
    assert (raptor_cache / 'builds/placement-inputs/staging-cand-batch12').exists()
    assert (raptor_cache / 'builds/v4-placement-inputs/staging-v4-fresh').exists()
    assert (raptor_cache / 'builds/fork-pinned01').exists()
    assert (raptor_cache / 'builds/fork-5be0bd96').exists()
    assert (raptor_cache / 'builds/fork-fresh123').exists()
    assert (raptor_cache / 'builds/dev-targets/pinned-hash').exists()
    assert (raptor_cache.parent / 'rollout-backups/backup1/data').exists()
    assert (raptor_cache / 'rollout-backups/backup2/data').exists()
    assert (raptor_cache / 'builds/rollout-backups/backup3/data').exists()
    assert (raptor_cache / 'kache/x86_64/entry').exists()

    for root in (raptor_cache, maxq_cache):
        assert (root / 'builds/placement-groups/shared-core' / shared / 'GROUP.json').is_file()
    assert (maxq_cache / 'builds/fork-aaaaaaaa/artifact').is_file()
    assert (set_root / 'refs/runs/active').is_file()
    assert (set_root / 'transactions/incomplete.json').is_file()
    assert (set_root / 'current').is_symlink()
    assert len(list(set_root.glob('sets/*/SET.json'))) == 2
    assert not (raptor_cache / 'builds/fork-expired9').exists()
    assert (raptor_cache / 'builds/placement-inputs/staging-cand-old').exists()
    assert (raptor_cache / 'builds/v4-placement-inputs/staging-v4-old').exists()
    assert (raptor_cache / 'builds/placement-inputs/cand-batch1-old').exists()
    assert (raptor_cache / 'builds/v4-placement-inputs/cand-v4-old').exists()
    assert not (raptor_cache / 'builds/dev-targets/old-hash').exists()

    assert (maxq_cache / 'builds/placement-inputs/cand-maxq-cur/INPUTS.json').exists()
    assert (maxq_cache / 'builds/wip-remote-pinned').exists()
    assert (maxq_cache / 'builds/placement-inputs/staging-cand-maxq-abandoned').exists()
    assert not (maxq_cache / 'targets/old-cargo-target').exists()
    assert not (maxq_cache / 'tmp/old-tmp-dir').exists()


def test_unreachable_host_and_bad_db_and_bad_manifest_fail_closed(cluster):
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_u', cluster['tmp'] / 'dk_u.json', [])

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
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec == 1
    assert rep['totals']['hosts_ok'] == 1
    assert rep['totals']['hosts_unreachable'] == 1

    ssh_called = {'n': 0}
    with pytest.raises(mh.LivenessError, match='not found'):
        mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            peerswarm_db=cluster['tmp'] / 'missing.db',
            remote_runner=lambda h, p, t: (ssh_called.__setitem__('n', ssh_called['n'] + 1) or {}),
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
        )
    assert ssh_called['n'] == 0

    (cluster['raptor_cache'] / 'evidence-pins.json').write_text('{corrupt', encoding='utf-8')
    with pytest.raises(agent.PinError):
        mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            remote_runner=lambda h, p, t: (ssh_called.__setitem__('n', ssh_called['n'] + 1) or {}),
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
        )
    assert ssh_called['n'] == 0
    (cluster['raptor_cache'] / 'evidence-pins.json').unlink()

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
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec_bad == 2
    assert rep_bad['hosts'][0]['status'] == 'error'
    assert (kakapo_cache / 'builds/old-dir/a').exists()


def test_ssh_wire_protocol_and_cli_plan_json_default(cluster):
    remote_home = cluster['tmp'] / 'ssh_home'
    remote_cache = remote_home / agent.REMOTE_CACHE_REL
    _make_file(remote_cache / 'builds/wip-wiretest/slot')
    _backdate_tree(remote_cache / 'builds/wip-wiretest')

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wire', cluster['tmp'] / 'dk_wire.json', [])
    ssh_log = cluster['tmp'] / 'ssh_argv.json'
    fake_ssh_env = cluster['cli_env'](docker_bin=fake_dk, extra={'HOME': str(remote_home)})
    fake_ssh = cluster['tmp'] / 'fake_ssh'
    fake_ssh.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, subprocess, sys
        from pathlib import Path
        argv = sys.argv[1:]
        Path({str(ssh_log)!r}).write_text(json.dumps(argv))
        sep = argv.index('--')
        remote_shell_cmd = ' '.join(argv[sep + 2:])
        env = json.loads({json.dumps(fake_ssh_env)!r})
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

    _make_file(cluster['raptor_cache'] / 'builds/cli-old/blob')
    _backdate_tree(cluster['raptor_cache'] / 'builds/cli-old')
    plan_file = cluster['tmp'] / 'plan.json'
    env = cluster['cli_env'](docker_bin=fake_dk)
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
    assert (cluster['raptor_cache'] / 'builds/cli-old/blob').exists()
    assert not (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').exists()


def test_cli_validation_grace_hours_and_apply_audit(cluster):
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cli', cluster['tmp'] / 'dk_cli.json', [])
    env = cluster['cli_env'](docker_bin=fake_dk)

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
    # N4 + I9: --no-docker-prune rejected in multi-host mode; --plan-in requires --apply; bare --json rejected!
    r_ndp = run_cli('--hosts', 'local', '--no-docker-prune')
    assert r_ndp.returncode != 0 and '--no-docker-prune' in r_ndp.stderr
    r_pi = run_cli('--hosts', 'local', '--plan', '--plan-in', str(cluster['tmp'] / 'p.json'))
    assert r_pi.returncode != 0 and '--plan-in requires --apply' in r_pi.stderr
    r_bare_json = subprocess.run(
        [sys.executable, str(SCRIPT), '--root', str(cluster['raptor_cache']), '--json'],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert r_bare_json.returncode != 0 and '--json requires' in r_bare_json.stderr
    # --apply-timeout must be positive
    assert run_cli('--hosts', 'local', '--apply-timeout', '0').returncode != 0

    now_real = dt.datetime.now(dt.timezone.utc).timestamp()
    d_18h = cluster['raptor_cache'] / 'builds/age-18h'
    d_6h = cluster['raptor_cache'] / 'builds/age-6h'
    _make_file(d_18h / 'a', age=now_real - 18 * 3600)
    _backdate_tree(d_18h, age=now_real - 18 * 3600)
    _make_file(d_6h / 'b', age=now_real - 6 * 3600)
    _backdate_tree(d_6h, age=now_real - 6 * 3600)

    p24 = run_cli('--hosts', 'local', '--json')
    assert p24.returncode == 0, p24.stderr
    assert json.loads(p24.stdout)['hosts'][0]['candidates'] == []

    p12 = run_cli('--hosts', 'local', '--older-than-hours', '12', '--json')
    assert p12.returncode == 0, p12.stderr
    assert [c['rel'] for c in json.loads(p12.stdout)['hosts'][0]['candidates']] == ['builds/age-18h']
    assert d_18h.exists()

    a12 = run_cli('--hosts', 'local', '--older-than-hours', '12', '--apply', '--actor', 'claude', '--apply-timeout', '900', '--json')
    assert a12.returncode == 0, a12.stderr
    assert not d_18h.exists(), a12.stdout
    assert d_6h.exists()
    audit_rows = [json.loads(l) for l in (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert any(r['event'] == 'gc.delete_intent' and r['actor'] == 'claude' and r['target'] == str(d_18h) for r in audit_rows)
    assert any(r['event'] == 'gc.delete_result' and r['actor'] == 'claude' and r['target'] == str(d_18h) and r['result'] == 'removed' for r in audit_rows)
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

    _make_file(
        raptor_cache / 'wip-slots/inst-alpha/slot-live.json',
        age=OLD_TS,
        content=json.dumps({'slot': 'slot-live', 'wip_instance': 'inst-alpha'}).encode(),
    )
    _make_file(raptor_cache / 'builds/wip-inst-alpha/slot')
    _backdate_tree(raptor_cache / 'builds/wip-inst-alpha')

    _make_file(raptor_cache / 'wip-run/old-inst/slot/serve-x/bin/cuteafd')
    _backdate_tree(raptor_cache / 'wip-run/old-inst')

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, command) "
        "VALUES ('[\"gpu0\"]', 0, 'held', 'codex', './run.sh --wip slot-live')"
    )
    conn.commit()
    conn.close()

    bad_dk = _make_fake_docker(cluster['tmp'] / 'dk_fail', cluster['tmp'] / 'dk_fail.json', [], fail_ps=True)
    ec_fail, rep_fail = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(bad_dk),
    )
    assert ec_fail == 2
    assert rep_fail['hosts'][0]['status'] == 'error'
    assert 'docker_unavailable' in rep_fail['hosts'][0]['error']
    assert (raptor_cache / 'wip-run/old-inst/slot/serve-x/bin/cuteafd').exists()

    ok_dk = _make_fake_docker(cluster['tmp'] / 'dk_ok', cluster['tmp'] / 'dk_ok.json', [])
    ec_ok, _rep_ok = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(ok_dk),
    )
    assert ec_ok == 0
    assert (outside / 'important.txt').exists()
    assert (raptor_cache / 'builds/escape-link').is_symlink()
    assert (raptor_cache / 'builds/wip-inst-alpha/slot').exists()
    assert not (raptor_cache / 'wip-run/old-inst').exists()


def test_spark_docker_init_entrypoint_sleep_and_own_env_pid_vs_external_pid(cluster, monkeypatch):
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
        '8' * 64: [0, 'PID PPID COMMAND COMMAND\n3120031 2120008 docker-init /sbin/docker-init -- /usr/local/bin/cuteafd-entrypoint sleep infinity\n2120099 3120031 sleep sleep infinity\n'],
    }
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_init', cluster['tmp'] / 'dk_init.json', [c_idle, c_ext], top_map=top_map)

    monkeypatch.setattr(
        agent,
        '_process_paths',
        lambda root, ignore_self_pid=True: (
            {
                agent.real(wip_idle): {2120031, 2120099},
                agent.real(wip_ext): {3120031, 3120099, 999999},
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
    cand_map = {c['target']: c for c in out['candidates']}
    assert 'cuteafd-spark-expert-wip-spark-init-idle' in cand_map
    assert str(agent.real(wip_idle)) in cand_map
    assert cand_map[str(agent.real(wip_idle))]['reason'] == 'idle_after_container_removal'
    assert 'cuteafd-spark-expert-wip-spark-init-ext' not in cand_map
    assert str(agent.real(wip_ext)) not in cand_map
    kept_map = {k['target']: k['reasons'] for k in out['kept']}
    assert any('wip_mount_in_use_by_process' in r for r in kept_map['cuteafd-spark-expert-wip-spark-init-ext'])
    assert any('mounted_by_container' in r for r in kept_map[str(agent.real(wip_ext))])


# -------------------- R2 Review #1794 Fail-Closed Tests (I10) --------------------


def test_queued_exclusive_unmapped_exclusive_and_pm_tables_protection(cluster):
    """I7 + I5 + N5 + I10: queued exclusive tickets skip with 0 SSH, unmapped exclusive fails closed
    across all hosts, active items/merges/reviews/subagents protect matching builds, and missing
    columns on PM tables fail closed with LivenessError."""
    raptor_cache = cluster['raptor_cache']
    for name in ('item-branch-1', 'merge-branch-2', 'review-branch-3', 'subagent-wt-4', 'unreferenced-5'):
        _make_file(raptor_cache / 'builds' / name / 'blob')
        _backdate_tree(raptor_cache / 'builds' / name)

    conn = sqlite3.connect(str(cluster['db']))
    # Queued exclusive ticket on kakapo -> must skip kakapo with 0 SSH!
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"kakapo\"]', 1, 'queued', 'codex', 'queued-duel', 'duel')"
    )
    conn.execute(
        "INSERT INTO items (title, status, branch, worktree_path) VALUES ('t1', 'in_progress', 'item-branch-1', '')"
    )
    conn.execute("INSERT INTO merges (branch, status) VALUES ('merge-branch-2', 'pending')")
    conn.execute(
        "INSERT INTO reviews (status, artifact_path, branch) VALUES ('changes_requested', '', 'review-branch-3')"
    )
    conn.execute(
        "INSERT INTO subagents (status, worktree_path) VALUES ('running', ?)",
        (str(raptor_cache / 'builds/subagent-wt-4'),),
    )
    conn.commit()
    conn.close()

    ssh_calls: list[str] = []
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_pm', cluster['tmp'] / 'dk_pm.json', [])
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor,kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (ssh_calls.append(h) or {}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec == 0
    assert ssh_calls == []
    by_host = {h['host']: h for h in rep['hosts']}
    assert by_host['kakapo']['status'] == 'skipped'
    assert by_host['kakapo']['skip_reason'] == 'exclusive_lease_queued'
    raptor_cands = {c['rel'] for c in by_host['raptor']['candidates']}
    assert raptor_cands == {'builds/unreferenced-5'}
    raptor_kept = {k['rel']: k['reasons'] for k in by_host['raptor']['kept']}
    assert any('active_item' in r for r in raptor_kept['builds/item-branch-1'])
    assert any('active_merge' in r for r in raptor_kept['builds/merge-branch-2'])
    assert any('active_review' in r for r in raptor_kept['builds/review-branch-3'])
    assert any('active_subagent' in r for r in raptor_kept['builds/subagent-wt-4'])

    # N5: Unmapped exclusive ticket conservatively fails closed across ALL hosts!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, command) "
        "VALUES ('[\"unmapped-secret-pool\"]', 1, 'held', 'agy', 'special')"
    )
    conn.commit()
    conn.close()
    ec_unm, rep_unm = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor,cassowary',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (ssh_calls.append(h) or {}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_unm == 0
    assert ssh_calls == []
    assert all(h['status'] == 'skipped' and h['skip_reason'] == 'exclusive_lease_held' for h in rep_unm['hosts'])

    # I5: Missing required column in items/merges/reviews/subagents raises LivenessError!
    inv = mh.load_cluster_inventory(cluster['config'])
    for table, bad_ddl in [
        ('items', 'CREATE TABLE items (id INTEGER PRIMARY KEY, status TEXT)'),
        ('merges', 'CREATE TABLE merges (id INTEGER PRIMARY KEY, status TEXT)'),
        ('reviews', 'CREATE TABLE reviews (id INTEGER PRIMARY KEY, status TEXT, branch TEXT)'),
        ('subagents', 'CREATE TABLE subagents (id INTEGER PRIMARY KEY, status TEXT)'),
    ]:
        bad_db = cluster['tmp'] / f'bad_{table}.db'
        c = _init_peerswarm_db(bad_db)
        c.execute(f'DROP TABLE {table}')
        c.execute(bad_ddl)
        c.commit()
        c.close()
        with pytest.raises(mh.LivenessError, match='missing required columns'):
            mh.load_peerswarm_liveness(bad_db, inv)


def test_ssh_timeout_in_plan_and_apply_deletions_unknown_exit_2(cluster):
    """B1 + I10: plan SSH timeout -> unreachable exit 1; apply SSH timeout -> apply_timeout_deletions_unknown exit 2!"""
    slow_ssh = cluster['tmp'] / 'slow_ssh'
    slow_ssh.write_text('#!/bin/sh\nsleep 10\n', encoding='utf-8')
    slow_ssh.chmod(0o755)

    # 1. Plan timeout -> unreachable, exit_code 1.
    plan_res = mh.run_remote_host_agent(
        'kakapo',
        {'host': 'kakapo', 'role': 'lan-build-seed', 'mode': 'plan'},
        timeout_secs=1,
        ssh_bin=str(slow_ssh),
    )
    assert plan_res['status'] == 'unreachable'
    assert plan_res['exit_code'] == 1

    # 2. Apply timeout -> apply_timeout_deletions_unknown, deletions_unknown=True, exit_code 2!
    apply_res = mh.run_remote_host_agent(
        'kakapo',
        {'host': 'kakapo', 'role': 'lan-build-seed', 'mode': 'apply'},
        timeout_secs=1,
        ssh_bin=str(slow_ssh),
    )
    assert apply_res['status'] == 'apply_timeout_deletions_unknown'
    assert apply_res['deletions_unknown'] is True
    assert apply_res['exit_code'] == 2

    # End-to-end run_multihost_gc with plan succeeding and apply timing out -> exit code 2 + audit row!
    kakapo_cache = cluster['remote_caches']['kakapo']
    _make_file(kakapo_cache / 'builds/old-timeout/a')
    _backdate_tree(kakapo_cache / 'builds/old-timeout')
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_to', cluster['tmp'] / 'dk_to.json', [])

    def mixed_remote(host: str, payload: dict, timeout: int) -> dict:
        if payload['mode'] == 'plan':
            return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)})
        return mh.run_remote_host_agent(host, payload, timeout_secs=1, ssh_bin=str(slow_ssh))

    ec, rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        apply_timeout=1,
        now_utc=FIXED_NOW,
        remote_runner=mixed_remote,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec == 2
    assert rep['hosts'][0]['status'] == 'apply_timeout_deletions_unknown'
    audit_rows = [json.loads(l) for l in (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert any(
        r['event'] == 'gc.host_apply_timeout' and r['deletions_unknown'] is True and r['host'] == 'kakapo'
        for r in audit_rows
    )


def test_missing_docker_cli_fails_closed(cluster):
    """I6 + I10: missing docker CLI on expected-docker hosts MUST fail closed (exit 2, zero deletions)."""
    raptor_cache = cluster['raptor_cache']
    _make_file(raptor_cache / 'builds/stale-nodk/blob')
    _backdate_tree(raptor_cache / 'builds/stale-nodk')

    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin='/nonexistent/path/to/docker',
    )
    assert ec == 2
    assert rep['hosts'][0]['status'] == 'error'
    assert 'docker CLI not found' in rep['hosts'][0]['error']
    assert (raptor_cache / 'builds/stale-nodk/blob').exists()


def test_malformed_json_sqlite_busy_bad_wip_slots_and_bad_current_inputs_fail_closed(cluster):
    """I5 + I10: malformed locks_json/resources_json, SQLite busy, unreadable/malformed wip-slots,
    and unreadable/malformed current/INPUTS.json all raise LivenessError (fail closed, 0 deletions)."""
    inv = mh.load_cluster_inventory(cluster['config'])

    # 1. Malformed locks_json on active job.
    db1 = cluster['tmp'] / 'bad_locks.db'
    c1 = _init_peerswarm_db(db1)
    c1.execute(
        "INSERT INTO jobs (name, unit_name, host, workdir, locks_json, command, status) "
        "VALUES ('j1', 'u1', 'local', '/tmp', '{not-json', 'cmd', 'running')"
    )
    c1.commit()
    c1.close()
    with pytest.raises(mh.LivenessError, match='malformed locks_json'):
        mh.load_peerswarm_liveness(db1, inv)

    # 2. Malformed resources_json on ticket.
    db2 = cluster['tmp'] / 'bad_res.db'
    c2 = _init_peerswarm_db(db2)
    c2.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, command) "
        "VALUES ('\"not-a-list\"', 0, 'held', 'agy', 'cmd')"
    )
    c2.commit()
    c2.close()
    with pytest.raises(mh.LivenessError, match='malformed resources_json'):
        mh.load_peerswarm_liveness(db2, inv)

    # 3. SQLite BUSY / exclusive write lock held by another connection -> LivenessError!
    db3 = cluster['tmp'] / 'busy.db'
    c3 = _init_peerswarm_db(db3)
    c3.isolation_level = None
    c3.execute('BEGIN EXCLUSIVE')
    try:
        with pytest.raises(mh.LivenessError, match='database is locked|failed'):
            mh.load_peerswarm_liveness(db3, inv, sqlite_timeout=0.05)
    finally:
        c3.execute('ROLLBACK')
        c3.close()

    # 4. Malformed wip-slots/*.json fails closed BEFORE touching any host!
    bad_slot = cluster['raptor_cache'] / 'wip-slots/inst/bad.json'
    _make_file(bad_slot, content=b'{truncated json')
    ssh_called = {'n': 0}
    with pytest.raises(mh.LivenessError, match='unreadable or malformed wip-slots'):
        mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            remote_runner=lambda h, p, t: (ssh_called.__setitem__('n', ssh_called['n'] + 1) or {}),
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
        )
    assert ssh_called['n'] == 0
    bad_slot.unlink()

    # 5. Unparseable current/INPUTS.json fails closed on coordinator AND remote host!
    kakapo_cache = cluster['remote_caches']['kakapo']
    pi_store = kakapo_cache / 'builds/placement-inputs'
    _make_file(pi_store / 'cand-cur/INPUTS.json', content=b'{corrupt inputs')
    _backdate_tree(pi_store / 'cand-cur')
    (pi_store / 'current').symlink_to('cand-cur')
    _make_file(kakapo_cache / 'builds/fork-shouldstay/roles/sm121/manifest.json')
    _backdate_tree(kakapo_cache / 'builds/fork-shouldstay')

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_pi', cluster['tmp'] / 'dk_pi.json', [])
    ec_bad_in, rep_bad_in = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec_bad_in == 2
    assert rep_bad_in['hosts'][0]['status'] == 'error'
    assert 'INPUTS.json' in rep_bad_in['hosts'][0]['error']
    assert (kakapo_cache / 'builds/fork-shouldstay').exists()


def test_partial_failures_docker_rm_and_unlink_return_partial_error(cluster, monkeypatch):
    """I10 + B1: docker rm failure and filesystem remove error return status='partial_error', exit 1,
    while recording durable error results in cache-gc-audit.jsonl."""
    kakapo_cache = cluster['remote_caches']['kakapo']
    d_ok = kakapo_cache / 'builds/old-ok'
    d_fail = kakapo_cache / 'builds/old-fail'
    _make_file(d_ok / 'a')
    _backdate_tree(d_ok)
    _make_file(d_fail / 'b')
    _backdate_tree(d_fail)

    c_ok = _container_obj('1' * 64, 'cuteafd-spark-expert-wip-c-ok', running=False, wip_instance='c-ok')
    c_fail = _container_obj('2' * 64, 'cuteafd-spark-expert-wip-c-fail', running=False, wip_instance='c-fail')
    dk_state = cluster['tmp'] / 'dk_partial.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_partial_bin', dk_state, [c_ok, c_fail], fail_rm_ids=['2' * 64],
    )

    real_remove_opened = agent._remove_opened_entry

    def fail_one_dir(parent_fd, name, target_fd, target_stat, **kw):
        if name == 'old-fail':
            raise OSError('simulated EBUSY unlink failure')
        return real_remove_opened(parent_fd, name, target_fd, target_stat, **kw)

    monkeypatch.setattr(agent, '_remove_opened_entry', fail_one_dir)

    ec, rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec == 1
    kh = rep['hosts'][0]
    assert kh['status'] == 'partial_error'
    assert kh['totals']['removed_containers'] == 1
    assert kh['totals']['removed_paths'] == 1
    assert len(kh['errors']) == 2
    assert not d_ok.exists()
    assert d_fail.exists()

    host_audit = [json.loads(l) for l in (kakapo_cache / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert any(r['event'] == 'gc.delete_result' and r['target'] == 'cuteafd-spark-expert-wip-c-fail' and r['result'] == 'error' for r in host_audit)
    assert any(r['event'] == 'gc.delete_result' and r['target'] == str(d_fail) and r['result'] == 'error' for r in host_audit)


def test_per_delete_fsynced_audit_survives_mid_run_abort_and_intent_failure_fails_closed(cluster, monkeypatch):
    """B1 + I10: host 1 deletions are durably fsynced BEFORE host 2 raises; abort row is written;
    and unwritable/symlink host audit file fails closed BEFORE deleting anything."""
    kakapo_cache = cluster['remote_caches']['kakapo']
    cass_cache = cluster['remote_caches']['cassowary']
    _make_file(kakapo_cache / 'builds/old-h1/a')
    _backdate_tree(kakapo_cache / 'builds/old-h1')
    _make_file(cass_cache / 'builds/old-h2/b')
    _backdate_tree(cass_cache / 'builds/old-h2')

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_abort', cluster['tmp'] / 'dk_abort.json', [])
    real_load_liv = mh.load_peerswarm_liveness
    state = {'h1_applied': False}

    def remote_runner(host: str, payload: dict, timeout: int) -> dict:
        res = agent.run_host_agent({**payload, 'cache_root': str(cluster['remote_caches'][host]), 'docker_bin': str(fake_dk)})
        if host == 'kakapo' and payload['mode'] == 'apply':
            state['h1_applied'] = True
        return res

    def fail_on_host2(db_path, inv, **kw):
        if state['h1_applied']:
            raise mh.LivenessError('simulated sqlite busy mid-apply before host 2')
        return real_load_liv(db_path, inv, **kw)

    monkeypatch.setattr(mh, 'load_peerswarm_liveness', fail_on_host2)
    with pytest.raises(mh.LivenessError, match='simulated sqlite busy'):
        mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo,cassowary',
            apply=True,
            actor='agy',
            now_utc=FIXED_NOW,
            remote_runner=remote_runner,
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
        )
    # Host 1 deleted & durably audited on BOTH host 1 AND coordinator; host 2 untouched; abort recorded!
    assert not (kakapo_cache / 'builds/old-h1').exists()
    assert (cass_cache / 'builds/old-h2/b').exists()
    coord_audit = [json.loads(l) for l in (cluster['raptor_cache'] / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert any(r['event'] == 'gc.remove' and r['host'] == 'kakapo' for r in coord_audit)
    assert any(r['event'] == 'gc.host_summary' and r['host'] == 'kakapo' for r in coord_audit)
    assert any(r['event'] == 'gc.apply_aborted' and 'kakapo' in r['completed_hosts'] and 'cassowary' in r['pending_hosts'] for r in coord_audit)
    assert 'ABORTED' in (cluster['raptor_cache'] / 'cache-gc.log').read_text()

    # Symlink planted at host cache-gc-audit.jsonl -> host agent MUST fail closed BEFORE deleting!
    monkeypatch.setattr(mh, 'load_peerswarm_liveness', real_load_liv)
    (cass_cache / 'cache-gc-audit.jsonl').symlink_to(cluster['tmp'] / 'outside_audit.jsonl')
    res_sym = agent.run_host_agent({
        'host': 'cassowary',
        'role': 'lan-build-seed',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(cass_cache),
        'docker_bin': str(fake_dk),
    })
    assert res_sym['status'] == 'error' and res_sym['exit_code'] == 2
    assert 'durable delete intent audit' in res_sym['error']
    assert (cass_cache / 'builds/old-h2/b').exists()


def test_cpu_gate_create_if_missing_flock_and_concurrent_entry_during_delete(cluster):
    """I3 + I10: Phase 2 uses create_if_missing=True + parent mtime compensation on task dirs with
    no pre-existing .cpu-gate.lock, AND refuses deletion when cpu-gate holds .cpu-gate.lock and
    target side-locks."""
    raptor_cache = cluster['raptor_cache']
    task_idle = raptor_cache / 'builds/task-nolock-idle'
    task_busy = raptor_cache / 'builds/task-busy-lock'
    _make_file(task_idle / 'head/target-cpu-gate-kache/a.rlib')
    _backdate_tree(task_idle)
    _make_file(task_busy / 'STATUS.md')
    _make_file(task_busy / 'head/target-cpu-gate-kache/b.rlib')
    _backdate_tree(task_busy)

    # Verify neither task dir has a pre-existing .cpu-gate.lock!
    assert not (task_idle / '.cpu-gate.lock').exists()
    assert not (task_busy / '.cpu-gate.lock').exists()

    # Spawn a real child holding LOCK_SH on task_busy/.cpu-gate.lock AND LOCK_EX on
    # head/.target-cpu-gate-kache.lock (the exact cpu-gate protocol!).
    ready = cluster['tmp'] / 'flock_ready'
    holder = subprocess.Popen([
        sys.executable, '-c',
        'import fcntl, os, pathlib, sys, time\n'
        'fd1 = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n'
        'fcntl.flock(fd1, fcntl.LOCK_SH | fcntl.LOCK_NB)\n'
        'fd2 = os.open(sys.argv[2], os.O_CREAT | os.O_RDWR, 0o600)\n'
        'fcntl.flock(fd2, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        'pathlib.Path(sys.argv[3]).write_text("ok")\n'
        'time.sleep(120)\n',
        str(task_busy / '.cpu-gate.lock'),
        str(task_busy / 'head/.target-cpu-gate-kache.lock'),
        str(ready),
    ])
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cg', cluster['tmp'] / 'dk_cg.json', [])
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.02)

        # Backdate lock files so mtime alone doesn't protect anything — ONLY the flocks do!
        os.utime(task_busy / '.cpu-gate.lock', (OLD_TS, OLD_TS))
        os.utime(task_busy / 'head/.target-cpu-gate-kache.lock', (OLD_TS, OLD_TS))
        os.utime(task_busy / 'head', (OLD_TS, OLD_TS))
        os.utime(task_busy, (OLD_TS, OLD_TS))

        # Apply directly (testing Phase 2's _open_candidate_fd create_if_missing=True + mtime compensation!).
        res = agent.run_host_agent({
            'host': 'raptor',
            'role': 'coordinator',
            'mode': 'apply',
            'actor': 'agy',
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': 24.0,
            'no_placement_prune': True,
            'cache_root': str(raptor_cache),
            'docker_bin': str(fake_dk),
        })
        assert res['status'] == 'ok', res
        # task_idle had NO lock file -> created .cpu-gate.lock with mtime compensation -> deleted cleanly!
        assert not task_idle.exists()
        # task_busy AND its locked target dir both survived!
        assert (task_busy / 'STATUS.md').exists()
        assert (task_busy / 'head/target-cpu-gate-kache/b.rlib').exists()
        kept_map = {k['rel']: k['reasons'] for k in res['kept']}
        assert any('locked by active cpu-gate' in r for r in kept_map['builds/task-busy-lock'])
        assert any('locked by active cpu-gate' in r for r in kept_map['builds/task-busy-lock/head/target-cpu-gate-kache'])
    finally:
        holder.terminate()
        holder.wait(timeout=5)


def test_real_proc_cwd_and_open_fd_liveness_without_monkeypatch(cluster):
    """I10: Test REAL /proc/<pid>/cwd and /proc/<pid>/fd liveness (ZERO monkeypatching of _process_paths!)."""
    raptor_cache = cluster['raptor_cache']
    d_cwd = raptor_cache / 'builds/real-proc-cwd'
    d_fd = raptor_cache / 'builds/real-proc-fd'
    d_idle = raptor_cache / 'builds/real-proc-idle'
    _make_file(d_cwd / 'a.bin')
    _backdate_tree(d_cwd)
    _make_file(d_fd / 'open.bin')
    _backdate_tree(d_fd)
    _make_file(d_idle / 'stale.bin')
    _backdate_tree(d_idle)

    ready_cwd = cluster['tmp'] / 'ready_cwd'
    ready_fd = cluster['tmp'] / 'ready_fd'
    # Pass paths via stdin so the child's cmdline does NOT contain the paths — ONLY cwd / fd does!
    p_cwd = subprocess.Popen(
        [sys.executable, '-c',
         'import os, pathlib, sys, time; p, r = sys.stdin.read().splitlines(); '
         'os.chdir(p); pathlib.Path(r).write_text("1"); time.sleep(120)'],
        stdin=subprocess.PIPE,
    )
    p_fd = subprocess.Popen(
        [sys.executable, '-c',
         'import os, pathlib, sys, time; p, r = sys.stdin.read().splitlines(); '
         'os.chdir("/tmp"); f = open(p, "rb"); pathlib.Path(r).write_text("1"); time.sleep(120)'],
        stdin=subprocess.PIPE,
    )
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_proc', cluster['tmp'] / 'dk_proc.json', [])
    try:
        assert p_cwd.stdin is not None and p_fd.stdin is not None
        p_cwd.stdin.write(f'{d_cwd}\n{ready_cwd}\n'.encode())
        p_cwd.stdin.close()
        p_fd.stdin.write(f'{d_fd / "open.bin"}\n{ready_fd}\n'.encode())
        p_fd.stdin.close()

        deadline = time.monotonic() + 10
        while not (ready_cwd.exists() and ready_fd.exists()):
            assert time.monotonic() < deadline and p_cwd.poll() is None and p_fd.poll() is None
            time.sleep(0.02)
        cluster['expose_pid'](p_cwd.pid)
        cluster['expose_pid'](p_fd.pid)

        ec, rep = mh.run_multihost_gc(
            cache_root=raptor_cache,
            config_path=cluster['config'],
            hosts_spec='local',
            apply=True,
            actor='agy',
            now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )
        assert ec == 0
        assert (d_cwd / 'a.bin').exists()
        assert (d_fd / 'open.bin').exists()
        assert not d_idle.exists()
        kept = {k['rel']: k['reasons'] for k in rep['hosts'][0]['kept']}
        assert any('in_use_by_process' in r for r in kept['builds/real-proc-cwd'])
        assert any('in_use_by_process' in r for r in kept['builds/real-proc-fd'])
    finally:
        for p in (p_cwd, p_fd):
            p.terminate()
            p.wait(timeout=5)


def test_phase2_rechecks_newly_mounted_ro_container_mid_loop(cluster, monkeypatch):
    """I2 + I10: A container starting mid-Phase-2 that bind-mounts builds/wip-b read-only (no mtime change!)
    MUST be caught by the per-path Docker mount re-check and protect builds/wip-b."""
    raptor_cache = cluster['raptor_cache']
    wip_a = raptor_cache / 'builds/wip-aa-first'
    wip_b = raptor_cache / 'builds/wip-bb-mounted-midloop'
    _make_file(wip_a / 'slot')
    _backdate_tree(wip_a)
    _make_file(wip_b / 'slot')
    _backdate_tree(wip_b)

    dk_state = cluster['tmp'] / 'dk_midmnt.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_midmnt_bin', dk_state, [])

    real_remove_opened = agent._remove_opened_entry

    def mount_b_after_a(parent_fd, name, target_fd, target_stat, **kw):
        real_remove_opened(parent_fd, name, target_fd, target_stat, **kw)
        if name == 'wip-aa-first':
            # Simulate a seal/distribution container starting and bind-mounting wip_b read-only!
            st = json.loads(dk_state.read_text())
            st['containers'].append(_container_obj(
                '9' * 64, 'cuteafd-coordinator-seal-midloop', running=True,
                cmd=['/opt/cuteafd/bin/seal'], extra_mounts=[(wip_b, '/mnt/seal-ro')],
            ))
            dk_state.write_text(json.dumps(st, indent=2))

    monkeypatch.setattr(agent, '_remove_opened_entry', mount_b_after_a)

    res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(raptor_cache),
        'docker_bin': str(fake_dk),
    })
    assert res['status'] == 'ok', res
    assert not wip_a.exists()
    assert (wip_b / 'slot').exists()
    kept = {k['rel']: k['reasons'] for k in res['kept']}
    assert any('rechecked:mounted_by_container' in r for r in kept['builds/wip-bb-mounted-midloop'])


def _apply_raptor(cluster, fake_dk):
    return agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(cluster['raptor_cache']),
        'docker_bin': str(fake_dk),
    })


def test_container_vanishing_between_list_and_inspect_does_not_stop_the_cleanup(cluster):
    """#585: a short-lived container exits between `docker ps` and `docker inspect` in the first pass, the
    pass after the container phase and the re-check before a deletion. The cleanup still finishes."""
    old = cluster['raptor_cache'] / 'builds/old-vanish'
    _make_file(old / 'a')
    _backdate_tree(old)
    idle = _container_obj('1' * 64, 'cuteafd-coordinator-wip-old-idle', running=False, wip_instance='old-idle')
    short = [_container_obj(c * 64, f'gate-{c}', running=True, cmd=['/bin/true']) for c in 'abc']
    dk_state = cluster['tmp'] / 'dk_vanish.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_vanish_bin', dk_state, [idle, *short],
        after_ps=[{'remove': ['a' * 64]}, {}, {'remove': ['b' * 64]}, {}, {'remove': ['c' * 64]}, {}],
    )
    res = _apply_raptor(cluster, fake_dk)
    assert res['status'] == 'ok', res
    assert not old.exists()
    state = json.loads(dk_state.read_text())
    assert state['removed'] == ['1' * 64]
    # All three passes hit the race: the failed inspects still named the vanished container.
    assert state['after_ps'] == [] and state['containers'] == []
    assert [sum(c * 64 in ids for ids in state['inspect_calls']) for c in 'abc'] == [1, 3, 5]


def test_container_recreated_between_list_and_inspect_still_protects_its_mount(cluster):
    """#585: a container that vanishes and comes back under a new id keeps its mount protected."""
    old = cluster['raptor_cache'] / 'builds/old-recreated'
    _make_file(old / 'a')
    _backdate_tree(old)
    before = _container_obj('a' * 64, 'seal', running=True, cmd=['/bin/true'])
    after = _container_obj('b' * 64, 'seal', running=True, cmd=['/bin/true'], extra_mounts=[(old, '/ro')])
    # ps calls: first pass, after the container phase, then the re-check before the deletion.
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_recreate_bin', cluster['tmp'] / 'dk_recreate.json', [before],
        after_ps=[{}, {}, {'remove': ['a' * 64], 'add': [after]}],
    )
    res = _apply_raptor(cluster, fake_dk)
    assert res['status'] == 'ok', res
    assert (old / 'a').exists()
    kept = {k['rel']: k['reasons'] for k in res['kept']}
    assert any('rechecked:mounted_by_container' in r for r in kept['builds/old-recreated'])


@pytest.mark.parametrize('remove, left', [('b', 'ac'), ('abc', '')])
def test_docker_queries_list_again_when_containers_vanish(tmp_path, remove, left):
    containers = [_container_obj(c * 64, f'n-{c}', running=True, extra_mounts=[(tmp_path / c, '/m')]) for c in 'abc']
    for query in ('containers', 'mounts'):
        fake_dk = _make_fake_docker(
            tmp_path / query, tmp_path / f'{query}.json', containers,
            after_ps=[{'remove': [c * 64 for c in remove]}],
        )
        if query == 'containers':
            present, found, err = agent._inspect_containers(str(fake_dk))
            assert (present, err, [c.name for c in found]) == (True, '', [f'n-{c}' for c in left])
        else:
            mounts, err = agent._query_live_docker_mounts(str(fake_dk))
            assert err == '' and mounts == [(tmp_path / c, f'n-{c}') for c in left]


@pytest.mark.parametrize('stderr', [
    'Cannot connect to the Docker daemon at unix:///var/run/docker.sock. Is the docker daemon running?',
    'Error response from daemon: server error',
    'error: no such object: ' + 'f' * 64,  # an id that was never asked for
])
def test_docker_inspect_errors_beside_a_vanished_container_still_abort(cluster, stderr):
    old = cluster['raptor_cache'] / 'builds/old-mixed'
    _make_file(old / 'a')
    _backdate_tree(old)
    containers = [_container_obj(c * 64, f'n-{c}', running=True) for c in 'ab']
    dk_state = cluster['tmp'] / 'dk_mixed.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_mixed_bin', dk_state, containers,
        after_ps=[{'remove': ['a' * 64]}], inspect_stderr=stderr,
    )
    res = _apply_raptor(cluster, fake_dk)
    assert res['status'] == 'error' and stderr in res['error'], res
    assert agent._query_live_docker_mounts(str(fake_dk))[0] is None
    assert (old / 'a').exists()
    assert len(json.loads(dk_state.read_text())['inspect_calls']) == 2  # one per query: no second try


def test_docker_queries_give_up_when_containers_keep_vanishing_or_docker_goes_down(tmp_path):
    tries = agent.DOCKER_SNAPSHOT_ATTEMPTS
    ids = [f'{n:064x}' for n in range(tries + 1)]
    containers = [_container_obj(i, f'n-{i[-2:]}', running=True) for i in ids]
    dk_state = tmp_path / 'churn.json'
    fake_dk = _make_fake_docker(
        tmp_path / 'churn', dk_state, containers, after_ps=[{'remove': [i]} for i in ids],
    )
    mounts, err = agent._query_live_docker_mounts(str(fake_dk))
    assert mounts is None and 'no such object' in err
    assert len(json.loads(dk_state.read_text())['inspect_calls']) == tries

    # Docker stops answering between the failed inspect and the second listing.
    down = tmp_path / 'down'
    down.mkdir()
    (down / 'docker').write_text(textwrap.dedent(f"""\
        #!/bin/sh
        if [ "$1" = ps ]; then
            [ -e {tmp_path}/listed ] && {{ echo "Cannot connect to the Docker daemon" >&2; exit 1; }}
            touch {tmp_path}/listed
            echo {ids[0]}
            exit 0
        fi
        echo "error: no such object: {ids[0]}" >&2
        exit 1
    """))
    (down / 'docker').chmod(0o755)
    present, found, err = agent._inspect_containers(str(down / 'docker'))
    assert (present, found) == (True, None) and 'docker ps exited 1: Cannot connect' in err


def _make_ghost_docker(
    bin_dir: Path,
    *,
    ghost_rows: list[tuple[str, str]],
    real_containers: list[dict],
    malformed_state_ps: bool = False,
    transient_ids_by_ps: list[list[str]] | None = None,
    state_ps_extra_containers: list[dict] | None = None,
) -> Path:
    """Fake docker where ghost_rows appear in `ps -a` forever yet fail `inspect` with no such object.

    When transient_ids_by_ps is set, each bare `ps -a -q` call appends the corresponding list of extra IDs
    that vanish before `inspect` (simulating unrelated concurrent container churn alongside a persistent ghost).
    When state_ps_extra_containers is set, `ps --format` includes those newly created live containers so tests
    can verify every non-ghost ID in the fresh snapshot is still inspected.
    """
    bin_dir.mkdir(parents=True, exist_ok=True)
    script = bin_dir / 'docker'
    state_file = bin_dir / 'ps_calls.txt'
    payload = json.dumps({
        'ghost_rows': ghost_rows,
        'real_containers': real_containers,
        'malformed_state_ps': malformed_state_ps,
        'transient_ids_by_ps': transient_ids_by_ps or [],
        'state_ps_extra_containers': state_ps_extra_containers or [],
        'state_file': str(state_file),
    })
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, pathlib, sys

        cfg = json.loads({payload!r})
        ghosts = cfg['ghost_rows']
        reals = cfg['real_containers']
        state_extras = cfg['state_ps_extra_containers']
        args = sys.argv[1:]
        if not args:
            sys.exit(2)
        cmd = args[0]
        if cmd == 'ps':
            wants_format = any(a == '--format' or a.startswith('--format=') for a in args[1:])
            if wants_format and not cfg['malformed_state_ps']:
                for cid, state in ghosts:
                    print(f'{{cid}} {{state}}')
                for c in [*reals, *state_extras]:
                    st = str((c.get('State') or {{}}).get('Status') or ('running' if (c.get('State') or {{}}).get('Running') else 'exited'))
                    print(f"{{c['Id']}} {{st}}")
            else:
                sf = pathlib.Path(cfg['state_file'])
                idx = int(sf.read_text(encoding='utf-8').strip()) if sf.exists() else 0
                sf.write_text(str(idx + 1), encoding='utf-8')
                transients = cfg['transient_ids_by_ps'][idx] if idx < len(cfg['transient_ids_by_ps']) else []
                for cid, _ in ghosts:
                    print(cid)
                for cid in transients:
                    print(cid)
                for c in reals:
                    print(c['Id'])
            sys.exit(0)
        if cmd == 'inspect':
            ids = []
            i = 1
            while i < len(args):
                if args[i] in ('--format', '-f') and i + 1 < len(args):
                    i += 2
                    continue
                if args[i].startswith('--format='):
                    i += 1
                    continue
                ids.append(args[i])
                i += 1
            by_id = {{c['Id']: c for c in [*reals, *state_extras]}}
            missing = [cid for cid in ids if cid not in by_id]
            out = [by_id[cid] for cid in ids if cid in by_id]
            print(json.dumps(out))
            if missing:
                for cid in missing:
                    sys.stderr.write(f'error: no such object: {{cid}}\\n')
                sys.exit(1)
            sys.exit(0)
        if cmd == 'top':
            print('PID PPID COMMAND COMMAND\\n101 100 sleep sleep infinity')
            sys.exit(0)
        if cmd in ('stop', 'rm'):
            sys.exit(0)
        sys.exit(0)
    """), encoding='utf-8')
    script.chmod(0o755)
    return script


@pytest.mark.parametrize('ghost_state', ['exited', 'dead'])
def test_persistent_exited_or_dead_ghost_container_is_skipped_preserving_real_mounts(cluster, ghost_state):
    """#1683: a persistent exited/dead ghost metadata record in `docker ps -a` that always fails
    `docker inspect` with `no such object` must not wedge cache-gc, while real container mounts stay protected."""
    old_free = cluster['raptor_cache'] / 'builds/old-ghost-free'
    old_mounted = cluster['raptor_cache'] / 'builds/old-ghost-mounted'
    _make_file(old_free / 'a')
    _make_file(old_mounted / 'b')
    _backdate_tree(old_free)
    _backdate_tree(old_mounted)
    real_c = _container_obj(
        '2' * 64, 'cuteafd-coordinator-live', running=True, cmd=['/bin/true'],
        extra_mounts=[(old_mounted, '/ro')],
    )
    fake_dk = _make_ghost_docker(
        cluster['tmp'] / f'dk_ghost_{ghost_state}',
        ghost_rows=[('3' * 64, ghost_state)],
        real_containers=[real_c],
    )
    present, found, err = agent._inspect_containers(str(fake_dk))
    assert (present, err, [c.container_id for c in found]) == (True, '', ['2' * 64])
    mounts, merr = agent._query_live_docker_mounts(str(fake_dk))
    assert merr == '' and mounts == [(old_mounted.resolve(), 'cuteafd-coordinator-live')]
    dm = agent.docker_mounts(str(fake_dk))
    assert dm is not None
    res = _apply_raptor(cluster, fake_dk)
    assert res['status'] == 'ok', res
    assert not old_free.exists()
    assert (old_mounted / 'b').exists()


@pytest.mark.parametrize('ghost_state', ['running', 'created', 'paused', 'restarting', 'removing'])
def test_persistent_active_ghost_container_still_fails_closed(cluster, ghost_state):
    """#1683: a persistent missing container in any non-exited/non-dead state must still fail closed."""
    old = cluster['raptor_cache'] / 'builds/old-active-ghost'
    _make_file(old / 'a')
    _backdate_tree(old)
    fake_dk = _make_ghost_docker(
        cluster['tmp'] / f'dk_active_ghost_{ghost_state}',
        ghost_rows=[('4' * 64, ghost_state)],
        real_containers=[],
    )
    present, found, err = agent._inspect_containers(str(fake_dk))
    assert present is True and found is None and 'no such object' in err
    assert agent._query_live_docker_mounts(str(fake_dk))[0] is None
    assert agent.docker_mounts(str(fake_dk)) is None
    res = _apply_raptor(cluster, fake_dk)
    assert res['status'] == 'error', res
    assert (old / 'a').exists()


def test_ghost_only_exited_host_and_malformed_state_ps_behave_safely(tmp_path):
    """Ghost-only host with exited record returns empty list; malformed ps --format fails closed."""
    ghost_only = _make_ghost_docker(
        tmp_path / 'dk_ghost_only',
        ghost_rows=[('5' * 64, 'exited')],
        real_containers=[],
    )
    assert agent._inspect_containers(str(ghost_only)) == (True, [], '')
    assert agent._query_live_docker_mounts(str(ghost_only)) == ([], '')
    assert agent.docker_mounts(str(ghost_only)) == []

    malformed = _make_ghost_docker(
        tmp_path / 'dk_malformed',
        ghost_rows=[('6' * 64, 'exited')],
        real_containers=[],
        malformed_state_ps=True,
    )
    present, found, err = agent._inspect_containers(str(malformed))
    assert present is True and found is None and 'unexpected docker ps state output' in err


def test_persistent_exited_ghost_with_changing_transient_ids_and_fresh_live_container(cluster):
    """#1683 R2: unrelated transient containers vanishing on each attempt must not mask a
    persistent exited ghost, and every non-ghost ID in the fresh snapshot (including newly
    started containers) must still be inspected and protected."""
    old_free = cluster['raptor_cache'] / 'builds/old-ghost-churn-free'
    old_mounted_1 = cluster['raptor_cache'] / 'builds/old-ghost-churn-m1'
    old_mounted_2 = cluster['raptor_cache'] / 'builds/old-ghost-churn-m2'
    for d in (old_free, old_mounted_1, old_mounted_2):
        _make_file(d / 'a')
        _backdate_tree(d)
    real_c = _container_obj(
        '2' * 64, 'cuteafd-coordinator-live-1', running=True, cmd=['/bin/true'],
        extra_mounts=[(old_mounted_1, '/ro1')],
    )
    fresh_c = _container_obj(
        '7' * 64, 'cuteafd-coordinator-live-fresh', running=True, cmd=['/bin/true'],
        extra_mounts=[(old_mounted_2, '/ro2')],
    )
    transients = [[f'{ch}' * 64] for ch in ('a', 'b', 'c', 'd', 'e', 'f')]
    fake_dk = _make_ghost_docker(
        cluster['tmp'] / 'dk_ghost_churn_exited',
        ghost_rows=[('3' * 64, 'exited')],
        real_containers=[real_c],
        transient_ids_by_ps=transients,
        state_ps_extra_containers=[fresh_c],
    )
    present, found, err = agent._inspect_containers(str(fake_dk))
    assert present is True and err == ''
    assert [c.container_id for c in found] == ['2' * 64, '7' * 64]

    # Reset ps call counter via a fresh fake docker dir for full end-to-end apply check.
    fake_dk_apply = _make_ghost_docker(
        cluster['tmp'] / 'dk_ghost_churn_apply',
        ghost_rows=[('3' * 64, 'exited')],
        real_containers=[real_c],
        transient_ids_by_ps=transients * 4,
        state_ps_extra_containers=[fresh_c],
    )
    res = _apply_raptor(cluster, fake_dk_apply)
    assert res['status'] == 'ok', res
    assert not old_free.exists()
    assert (old_mounted_1 / 'a').exists()
    assert (old_mounted_2 / 'a').exists()


def test_persistent_active_ghost_with_changing_transient_ids_fails_closed(cluster):
    """#1683 R2: changing transient IDs alongside an active persistent ghost must still fail closed."""
    old = cluster['raptor_cache'] / 'builds/old-ghost-churn-active'
    _make_file(old / 'a')
    _backdate_tree(old)
    transients = [[f'{ch}' * 64] for ch in ('a', 'b', 'c', 'd', 'e', 'f')]
    fake_dk = _make_ghost_docker(
        cluster['tmp'] / 'dk_ghost_churn_active',
        ghost_rows=[('4' * 64, 'running')],
        real_containers=[],
        transient_ids_by_ps=transients * 4,
    )
    present, found, err = agent._inspect_containers(str(fake_dk))
    assert present is True and found is None and 'no such object' in err
    res = _apply_raptor(cluster, fake_dk)
    assert res['status'] == 'error', res
    assert (old / 'a').exists()


def test_live_driver_processes_protect_remote_seed_containers(cluster):
    """I4 + I10: Live wip-cards/wip.sh process on raptor (cmdline --wip / env WIP_INSTANCE) ships
    as a global active ref and protects a >48h idle Up seed container on kakapo."""
    kakapo_cache = cluster['remote_caches']['kakapo']
    wip_live = kakapo_cache / 'builds/wip-seed-driver-99'
    wip_slot = kakapo_cache / 'builds/wip-slot-driver-77'
    wip_orphan = kakapo_cache / 'builds/wip-orphan-00'
    for d in (wip_live, wip_slot, wip_orphan):
        _make_file(d / 'slots/s1/META.json')
        _backdate_tree(d)

    # Register slot mapping so `--wip card-slot-77` on raptor protects wip-slot-driver-77 on kakapo!
    _make_file(
        cluster['raptor_cache'] / 'wip-slots/slot-driver-77/card-slot-77.json',
        age=OLD_TS,
        content=json.dumps({'slot': 'card-slot-77', 'wip_instance': 'slot-driver-77'}).encode(),
    )

    c_live = _container_obj('a' * 64, 'cuteafd-spark-expert-wip-seed-driver-99', running=True, wip_mount=wip_live, wip_instance='seed-driver-99')
    c_slot = _container_obj('b' * 64, 'cuteafd-spark-expert-wip-slot-driver-77', running=True, wip_mount=wip_slot, wip_instance='slot-driver-77')
    c_orphan = _container_obj('c' * 64, 'cuteafd-spark-expert-wip-orphan-00', running=True, wip_mount=wip_orphan, wip_instance='orphan-00')
    top_map = {
        'a' * 64: [0, 'PID PPID COMMAND COMMAND\n11 1 sleep sleep infinity\n'],
        'b' * 64: [0, 'PID PPID COMMAND COMMAND\n12 1 sleep sleep infinity\n'],
        'c' * 64: [0, 'PID PPID COMMAND COMMAND\n13 1 sleep sleep infinity\n'],
    }
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_drv', cluster['tmp'] / 'dk_drv.json',
        [c_live, c_slot, c_orphan], top_map=top_map,
    )

    # Spawn a real local driver-like process on raptor carrying WIP_INSTANCE in environ & --wip in cmdline!
    drv_ready = cluster['tmp'] / 'drv_ready'
    drv_env = {**minimal_env(), 'WIP_INSTANCE': 'seed-driver-99'}
    driver_proc = subprocess.Popen(
        [sys.executable, '-c',
         'import pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text("ok"); time.sleep(120)',
         str(drv_ready), 'scripts/bench/wip-cards.py', '--wip', 'card-slot-77'],
        env=drv_env,
    )
    try:
        deadline = time.monotonic() + 10
        while not drv_ready.exists():
            assert time.monotonic() < deadline and driver_proc.poll() is None
            time.sleep(0.02)
        cluster['expose_pid'](driver_proc.pid)

        ec, rep = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            apply=True,
            actor='agy',
            now_utc=FIXED_NOW,
            remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
            pr_commits_loader=lambda: {},
            systemd_refs_loader=lambda: [],
        )
        assert ec == 0
        # Live driver protected seed-driver-99 (via environ) AND slot-driver-77 (via --wip slot);
        # Single pass removed BOTH orphan-00's container AND its unlocked wip_orphan root!
        assert wip_live.exists()
        assert wip_slot.exists()
        assert not wip_orphan.exists()
        dk_after = json.loads((cluster['tmp'] / 'dk_drv.json').read_text())
        assert dk_after['removed'] == ['c' * 64]
        kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
        assert any('live_driver_pid' in r for r in kept['cuteafd-spark-expert-wip-seed-driver-99'])
        assert any('live_driver_pid' in r or 'active_wip_slot' in r for r in kept['cuteafd-spark-expert-wip-slot-driver-77'])
    finally:
        driver_proc.terminate()
        driver_proc.wait(timeout=5)


def test_apply_plan_in_strict_intersection_inode_swap_and_stale_rejection(cluster):
    """I8 + I10: --apply --plan-in FILE intersects strictly with reviewed IDs/paths/inodes,
    keeps newly-aged items AND inode-swapped dirs, and rejects stale/mismatched plans."""
    raptor_cache = cluster['raptor_cache']
    d_keep_ok = raptor_cache / 'builds/reviewed-delete-me'
    d_swap = raptor_cache / 'builds/reviewed-inode-swapped'
    _make_file(d_keep_ok / 'a')
    _backdate_tree(d_keep_ok)
    _make_file(d_swap / 'b')
    _backdate_tree(d_swap)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_pi8', cluster['tmp'] / 'dk_pi8.json', [])
    plan_file = cluster['tmp'] / 'reviewed_plan.json'

    ec_p, _rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=False,
        now_utc=FIXED_NOW,
        plan_out=plan_file,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_p == 0 and plan_file.is_file()

    # 1. Stale plan (> 60 minutes old) -> rejected with ConfigError!
    with pytest.raises(mh.ConfigError, match='stale'):
        mh.run_multihost_gc(
            cache_root=raptor_cache,
            config_path=cluster['config'],
            hosts_spec='local',
            apply=True,
            actor='agy',
            plan_in=plan_file,
            plan_max_age_minutes=30.0,
            now_utc=FIXED_NOW + dt.timedelta(minutes=45),
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )

    # 2. Host mismatch (--hosts raptor,kakapo vs plan containing only raptor) -> rejected with ConfigError!
    with pytest.raises(mh.ConfigError, match='missing from reviewed plan'):
        mh.run_multihost_gc(
            cache_root=raptor_cache,
            config_path=cluster['config'],
            hosts_spec='raptor,kakapo',
            apply=True,
            actor='agy',
            plan_in=plan_file,
            now_utc=FIXED_NOW + dt.timedelta(minutes=5),
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )

    # 3. Plant a newly-aged dir NOT in the plan, AND replace d_swap with a new inode!
    d_unreviewed = raptor_cache / 'builds/newly-aged-unreviewed'
    _make_file(d_unreviewed / 'c')
    _backdate_tree(d_unreviewed)

    d_swap.rename(cluster['tmp'] / 'old_d_swap')
    _make_file(d_swap / 'new_inode_file')
    _backdate_tree(d_swap)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=True,
        actor='agy',
        plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=5),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_a == 0
    assert not d_keep_ok.exists()
    assert (d_unreviewed / 'c').exists()
    assert (d_swap / 'new_inode_file').exists()
    kept = {k['rel']: k['reasons'] for k in rep_a['hosts'][0]['kept']}
    assert 'not_in_approved_plan' in kept['builds/newly-aged-unreviewed']
    assert 'rechecked:inode_changed_since_plan' in kept['builds/reviewed-inode-swapped']


def test_shared_peerswarm_host_lease_held_released_serialized_and_busy_skip(cluster):
    """I7 + I10: Verify shared host lease is ACTUALLY held in SQLite during host execution,
    immediately released afterward, skips with 0 SSH when --wait 0 is refused, serializes hosts
    sharing a capacity-1 lock (ostrich+dodo -> sparks), and fails closed if peerswarm binary missing."""
    kakapo_cache = cluster['remote_caches']['kakapo']
    _make_file(kakapo_cache / 'builds/old-lease-test/x')
    _backdate_tree(kakapo_cache / 'builds/old-lease-test')
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_ls', cluster['tmp'] / 'dk_ls.json', [])

    observed_during_run: list[tuple] = []

    def check_lease_remote(host: str, payload: dict, timeout: int) -> dict:
        conn = sqlite3.connect(str(cluster['db']))
        rows = conn.execute(
            "SELECT resources_json, exclusive, state, task FROM resource_tickets WHERE state = 'held'"
        ).fetchall()
        conn.close()
        observed_during_run.append((host, rows))
        return agent.run_host_agent({**payload, 'cache_root': str(cluster['remote_caches'][host]), 'docker_bin': str(fake_dk)})

    # 1. Verify lease held during kakapo + ostrich + dodo (ostrich & dodo share sparks cap=1 -> serialized!).
    ec, rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo,ostrich,dodo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=check_lease_remote,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec == 0
    assert all(h['status'] == 'ok' for h in rep['hosts']), rep['hosts']
    for host, rows in observed_during_run:
        expected_lock = 'kakapo' if host == 'kakapo' else 'sparks'
        assert any(json.loads(r[0]) == [expected_lock] and r[1] == 0 and r[2] == 'held' for r in rows), (host, rows)
    # All leases MUST be released immediately after run completes!
    conn = sqlite3.connect(str(cluster['db']))
    still_held = conn.execute("SELECT * FROM resource_tickets WHERE state = 'held'").fetchall()
    conn.close()
    assert still_held == []

    # 2. When --wait 0 cannot grant (exit 124) -> skip host with 0 SSH calls!
    busy_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_busy', cluster['db'], busy_locks={'kakapo'})
    ssh_hits: list[str] = []
    ec_busy, rep_busy = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (ssh_hits.append(h) or {}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        peerswarm_bin=str(busy_ps),
    )
    assert ec_busy == 0
    assert ssh_hits == []
    assert rep_busy['hosts'][0]['status'] == 'skipped'
    assert rep_busy['hosts'][0]['skip_reason'] == 'host_lease_unavailable'

    # 3. Missing peerswarm binary -> fail closed (exit 2, 0 SSH calls)!
    ec_miss, rep_miss = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (ssh_hits.append(h) or {}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        peerswarm_bin='/nonexistent/peerswarm',
    )
    assert ec_miss == 2
    assert ssh_hits == []
    assert rep_miss['hosts'][0]['status'] == 'error'


def test_st_dev_mount_crossing_refused_unknown_partial_procs_and_systemd_units(cluster, monkeypatch):
    """N1 + N2 + N5: refuse crossing st_dev mount boundaries in scan & clear; fail closed on
    unknown unreadable same-uid processes (while allowing known infra daemons); consult active
    systemd --user peerswarm-cuteafd-* units."""
    # N1: st_dev check in scan() and _clear_dir_fd().
    root = cluster['raptor_cache']
    cand_dir = root / 'builds/mount-inside'
    sub_mnt = cand_dir / 'hf-mount'
    _make_file(sub_mnt / 'model.safetensors')
    _backdate_tree(cand_dir)

    real_lstat = os.lstat
    real_fstat = os.fstat
    parent_dev = real_lstat(cand_dir).st_dev
    fake_other_dev = parent_dev + 99999

    class _FakeStat:
        def __init__(self, orig, dev):
            self._orig = orig
            self.st_dev = dev
        def __getattr__(self, item):
            return getattr(self._orig, item)

    # Patch os.scandir entry stat via scan_fd (uses os.lstat(name, dir_fd=...)) AND _clear_dir_fd!
    def patched_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        if str(path) == 'hf-mount' or str(path) == str(sub_mnt):
            return _FakeStat(st, fake_other_dev)
        return st

    cand = agent.Candidate(cand_dir, 'build')
    tfd = os.open(cand_dir, agent._DIR_OPEN_FLAGS)
    tstat = real_fstat(tfd)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(os, 'lstat', patched_lstat)
            agent.scan_fd(cand, NOW_TS, target_fd=tfd, target_stat=tstat)
            assert 'crosses_filesystem_mount' in cand.reason
            with pytest.raises(PermissionError, match='refusing to cross filesystem mount'):
                agent._clear_dir_fd(tfd, os.getuid(), expected_dev=parent_dev)
    finally:
        os.close(tfd)
    assert (sub_mnt / 'model.safetensors').exists()

    # N2: Unknown unreadable same-uid process fails closed in BOTH plan and apply!
    d_idle = root / 'builds/idle-under-unknown-proc'
    _make_file(d_idle / 'x')
    _backdate_tree(d_idle)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_n2', cluster['tmp'] / 'dk_n2.json', [])
    with monkeypatch.context() as mp:
        mp.setattr(
            agent, '_scan_processes_detailed',
            lambda *a, **k: ({}, 1, [{'pid': 424242, 'comm': 'mystery-worker', 'cmdline': 'mystery-worker'}]),
        )
        p_out = agent.run_host_agent({
            'host': 'raptor', 'role': 'coordinator', 'mode': 'plan',
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': 24.0, 'no_placement_prune': True,
            'cache_root': str(root), 'docker_bin': str(fake_dk),
        })
        assert p_out['status'] == 'ok'
        assert p_out['candidates'] == []
        assert any('unreadable_user_procs_fail_closed' in w for w in p_out['warnings'])

        a_out = agent.run_host_agent({
            'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'actor': 'agy',
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': 24.0, 'no_placement_prune': True,
            'cache_root': str(root), 'docker_bin': str(fake_dk),
        })
        assert a_out['status'] == 'error' and a_out['exit_code'] == 2
        assert 'unreadable_user_processes_fail_closed' in a_out['error']
        assert (d_idle / 'x').exists()

    # N5: Fake `systemctl --user` reporting an activating/auto-restart peerswarm-cuteafd-* unit!
    fake_sctl = cluster['tmp'] / 'fake_systemctl'
    unit = 'peerswarm-cuteafd-restarting-job-584-20261210-120000-r1-abcdef123456.service'
    fake_sctl.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import sys
        args = sys.argv[1:]
        if 'is-system-running' in args:
            print('degraded')
            sys.exit(1)
        if 'list-units' in args:
            print('{unit} loaded activating auto-restart PeerSwarm job #999: restarting-job-584')
            sys.exit(0)
        if 'show' in args:
            print('Id={unit}')
            print('Description=PeerSwarm job #999: restarting-job-584')
            print('WorkingDirectory=/tmp/wt-584')
            print('ExecStart={{ path=/tmp/run.sh ; argv[]=/tmp/run.sh --task restarting-job-584 }}')
            sys.exit(0)
        sys.exit(2)
    """), encoding='utf-8')
    fake_sctl.chmod(0o755)

    sd_refs = mh.collect_systemd_user_unit_refs(systemctl_bin=str(fake_sctl))
    assert len(sd_refs) == 1
    assert 'restarting-job-584' in sd_refs[0]['tokens']
    assert '/tmp/wt-584' in sd_refs[0]['paths']

    d_sd = root / 'builds/restarting-job-584'
    _make_file(d_sd / 'blob')
    _backdate_tree(d_sd)
    ec_sd, rep_sd = mh.run_multihost_gc(
        cache_root=root,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=False,
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: mh.collect_systemd_user_unit_refs(systemctl_bin=str(fake_sctl)),
        docker_bin=str(fake_dk),
    )
    assert ec_sd == 0
    kept_sd = {k['rel']: k['reasons'] for k in rep_sd['hosts'][0]['kept']}
    assert any('systemd_unit' in r for r in kept_sd['builds/restarting-job-584'])


# -------------------- R2 Cross-Check Catches & Decision #205 / #585 Tests --------------------


def test_peerswarm_lease_exit_75_pressure_check_wait8_and_serving_cap1_skip(cluster):
    """Catches #1, #2, #3:
    - peerswarm resource hold rc==75 (EXIT_WAIT_TIMEOUT) -> status='skipped' (not error/exit 2);
    - maxq-build (pressure_check=true) passes --wait 8 while standard locks pass --wait 0;
    - held/queued capacity=1 serving locks (sparks, rhea, moa) with exclusive=0 skip with 0 SSH,
      while non-serving capacity=1 locks (gpu0) do not skip raptor."""
    inv = mh.load_cluster_inventory(cluster['config'])
    assert 'maxq-build' in inv.pressure_checked_resources
    assert 'build' not in inv.pressure_checked_resources
    assert {'sparks', 'rhea', 'moa'}.issubset(inv.serving_exclusive_resources)
    assert 'gpu0' not in inv.serving_exclusive_resources

    argv_log = cluster['tmp'] / 'ps_argv.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_logged', cluster['db'], argv_log=argv_log)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_c123', cluster['tmp'] / 'dk_c123.json', [])

    # 1. Verify --wait 8 for maxq-build vs --wait 0 for raptor (build) & kakapo.
    ec, rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='raptor,maxq,kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({
            **p, 'cache_root': str(cluster['remote_caches'][h]), 'docker_bin': str(fake_dk),
        }),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
        peerswarm_bin=str(logged_ps),
    )
    assert ec == 0
    assert all(h['status'] == 'ok' for h in rep['hosts'])
    logged_calls = [json.loads(l) for l in argv_log.read_text().splitlines()]
    wait_by_lock = {
        c[c.index('--locks') + 1]: c[c.index('--wait') + 1]
        for c in logged_calls
        if c[:2] == ['resource', 'hold']
    }
    assert wait_by_lock['maxq-build'] == '8'
    assert wait_by_lock['build'] == '0'
    assert wait_by_lock['kakapo'] == '0'

    # 2. Verify rc == 75 (EXIT_WAIT_TIMEOUT) yields status='skipped', skip_reason='host_lease_unavailable', exit=0!
    ps_75 = _make_fake_peerswarm(cluster['tmp'] / 'ps_75', cluster['db'], exit_code_override=75)
    ssh_hits: list[str] = []
    ec75, rep75 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='kakapo',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (ssh_hits.append(h) or {}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        peerswarm_bin=str(ps_75),
    )
    assert ec75 == 0
    assert ssh_hits == []
    assert rep75['hosts'][0]['status'] == 'skipped'
    assert rep75['hosts'][0]['skip_reason'] == 'host_lease_unavailable'

    # 3. Serving capacity=1 locks with exclusive=0 (sparks held, rhea queued) skip with 0 SSH;
    #    gpu0 (exclusive=0) on raptor does NOT skip raptor!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"sparks\"]', 0, 'held', 'claude', 'serve-bench', 'run.sh')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"gpu0\"]', 0, 'held', 'agy', 'gpu-test', 'pytest')"
    )
    conn.commit()
    conn.close()

    ssh_hits.clear()
    ec_sp, rep_sp = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='raptor,kakapo,ostrich,rhea',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (
            ssh_hits.append(h)
            or agent.run_host_agent({**p, 'cache_root': str(cluster['remote_caches'][h]), 'docker_bin': str(fake_dk)})
        ),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_sp == 0
    assert ssh_hits == ['kakapo']
    by_host = {h['host']: h for h in rep_sp['hosts']}
    assert by_host['raptor']['status'] == 'ok'
    assert by_host['kakapo']['status'] == 'ok'
    assert by_host['ostrich']['status'] == 'skipped'
    assert by_host['ostrich']['skip_reason'] == 'serving_lease_held'
    assert by_host['ostrich']['ssh_invoked'] is False
    assert by_host['rhea']['status'] == 'skipped'
    assert by_host['rhea']['skip_reason'] == 'serving_lease_held'

    # Clear sparks and insert queued exclusive=0 rhea ticket -> serving_lease_queued!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("DELETE FROM resource_tickets")
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"rhea\"]', 0, 'queued', 'codex', 'seed-q', 'wip.sh')"
    )
    conn.commit()
    conn.close()
    ssh_hits.clear()
    ec_rq, rep_rq = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'],
        config_path=cluster['config'],
        hosts_spec='rhea',
        apply=False,
        now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: (ssh_hits.append(h) or {}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec_rq == 0
    assert ssh_hits == []
    assert rep_rq['hosts'][0]['status'] == 'skipped'
    assert rep_rq['hosts'][0]['skip_reason'] == 'serving_lease_queued'


def test_own_peerswarm_job_id_and_systemd_unit_excluded_from_self_protection(cluster, monkeypatch):
    """Catch #4: Own PEERSWARM_JOB_ID and PEERSWARM_JOB_UNIT must not self-protect GC targets."""
    root = cluster['raptor_cache']
    d_self = root / 'builds/wip-self-target'
    d_other = root / 'builds/other-active-job'
    _make_file(d_self / 'blob')
    _backdate_tree(d_self)
    _make_file(d_other / 'blob')
    _backdate_tree(d_other)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, locks_json, command, status) "
        "VALUES (777, 'cache-gc-self', 'peerswarm-cuteafd-cache-gc-self.service', 'local', "
        "'/tmp', '[\"build\"]', 'cache-gc --hosts local --apply wip-self-target', 'running')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, job_id, task, command) "
        "VALUES ('[\"build\"]', 0, 'held', 'agy', 777, 'wip-self-target', 'cache-gc wip-self-target')"
    )
    conn.commit()
    conn.close()

    fake_sctl = cluster['tmp'] / 'fake_sctl_self'
    self_unit = 'peerswarm-cuteafd-cache-gc-self.service'
    other_unit = 'peerswarm-cuteafd-other-active-job-20261210-120000-r1-abcdef123456.service'
    fake_sctl.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import sys
        args = sys.argv[1:]
        if 'is-system-running' in args:
            print('running')
            sys.exit(0)
        if 'list-units' in args:
            print('{self_unit} loaded active running PeerSwarm job #777: wip-self-target')
            print('{other_unit} loaded active running PeerSwarm job #888: other-active-job')
            sys.exit(0)
        if 'show' in args:
            if '{self_unit}' in args:
                print('Id={self_unit}')
                print('Description=PeerSwarm job #777: wip-self-target')
                print('WorkingDirectory=/tmp')
                print('ExecStart=cache-gc wip-self-target')
                print()
            if '{other_unit}' in args:
                print('Id={other_unit}')
                print('Description=PeerSwarm job #888: other-active-job')
                print('WorkingDirectory=/tmp/other')
                print('ExecStart=run other-active-job')
                print()
            sys.exit(0)
        sys.exit(2)
    """), encoding='utf-8')
    fake_sctl.chmod(0o755)

    monkeypatch.setenv('PEERSWARM_JOB_ID', '777')
    monkeypatch.setenv('PEERSWARM_JOB_UNIT', self_unit)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_self', cluster['tmp'] / 'dk_self.json', [])

    ec, rep = mh.run_multihost_gc(
        cache_root=root,
        config_path=cluster['config'],
        hosts_spec='local',
        apply=False,
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: mh.collect_systemd_user_unit_refs(systemctl_bin=str(fake_sctl)),
        docker_bin=str(fake_dk),
    )
    assert ec == 0
    assert rep['liveness']['active_jobs'] == 0
    cand_rels = {c['rel'] for c in rep['hosts'][0]['candidates']}
    kept_map = {k['rel']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert 'builds/wip-self-target' in cand_rels
    assert 'builds/other-active-job' in kept_map
    assert any('systemd_unit' in r for r in kept_map['builds/other-active-job'])


def test_session_id_and_lock_busy_for_cache_gc_lock_and_work_gc_lock(cluster):
    """Catch #5 + Catch #7a: --session propagates to report header and EVERY fsynced audit row;
    held caches/cache-gc.lock OR local work/gc.lock returns status='lock_busy', exit_code=0."""
    root = cluster['raptor_cache']
    d_old = root / 'builds/session-target'
    _make_file(d_old / 'blob')
    _backdate_tree(d_old)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_sess', cluster['tmp'] / 'dk_sess.json', [])

    with pytest.raises(mh.ConfigError, match='invalid --session'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            session_id='../bad/session', docker_bin=str(fake_dk),
        )

    # 1. Hold caches/cache-gc.lock -> status='lock_busy', skip_reason='cache_gc_lock_held', exit=0!
    ready1 = cluster['tmp'] / 'lock1_ready'
    holder1 = subprocess.Popen([
        sys.executable, '-c',
        'import fcntl, pathlib, sys, time; f = open(sys.argv[1], "a"); '
        'fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); pathlib.Path(sys.argv[2]).write_text("1"); time.sleep(120)',
        str(root / 'cache-gc.lock'), str(ready1),
    ])
    try:
        deadline = time.monotonic() + 10
        while not ready1.exists():
            assert time.monotonic() < deadline and holder1.poll() is None
            time.sleep(0.02)
        ec_b1, rep_b1 = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            apply=True, actor='agy', session_id='mc-session:2026-12-10_01',
            now_utc=FIXED_NOW, pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_b1 == 0
        h0 = rep_b1['hosts'][0]
        assert h0['status'] == 'lock_busy'
        assert h0['skip_reason'] == 'cache_gc_lock_held'
        assert h0['exit_code'] == 0
        assert h0['removed'] == [] and h0['errors'] == [] and h0['kept'] == []
        assert 'reclaimed_bytes_allocated' in h0['totals']
        assert rep_b1['totals']['hosts_lock_busy'] == 1
        assert (d_old / 'blob').exists()
    finally:
        holder1.terminate()
        holder1.wait(timeout=5)

    # 2. Hold work/gc.lock (simulating peerswarm gc --apply) -> status='lock_busy', skip_reason='peerswarm_gc_lock_held'!
    work_gc_lock = cluster['db'].parent / 'gc.lock'
    ready2 = cluster['tmp'] / 'lock2_ready'
    holder2 = subprocess.Popen([
        sys.executable, '-c',
        'import fcntl, pathlib, sys, time; f = open(sys.argv[1], "a"); '
        'fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); pathlib.Path(sys.argv[2]).write_text("1"); time.sleep(120)',
        str(work_gc_lock), str(ready2),
    ])
    try:
        deadline = time.monotonic() + 10
        while not ready2.exists():
            assert time.monotonic() < deadline and holder2.poll() is None
            time.sleep(0.02)
        ec_b2, rep_b2 = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            apply=True, actor='agy', session_id='mc-session:2026-12-10_01',
            now_utc=FIXED_NOW, pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_b2 == 0
        assert rep_b2['hosts'][0]['status'] == 'lock_busy'
        assert rep_b2['hosts'][0]['skip_reason'] == 'peerswarm_gc_lock_held'
        assert rep_b2['totals']['hosts_lock_busy'] == 1
        assert (d_old / 'blob').exists()
    finally:
        holder2.terminate()
        holder2.wait(timeout=5)

    # 3. Release locks -> CLI --session succeeds and persists session in report AND every audit row!
    (root / 'cache-gc-audit.jsonl').unlink(missing_ok=True)
    env = cluster['cli_env'](docker_bin=fake_dk)
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'local',
            '--no-placement-prune',
            '--apply', '--actor', 'agy',
            '--session', 'mc-session:2026-12-10_01',
            '--json',
        ],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed['session'] == 'mc-session:2026-12-10_01'
    assert not d_old.exists()
    audit_rows = [json.loads(l) for l in (root / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert len(audit_rows) >= 4
    assert all(r.get('session') == 'mc-session:2026-12-10_01' for r in audit_rows), audit_rows


def test_wip_sh_build_lock_and_instance_lock_protect_3h_builds(cluster):
    """Catch #7b: wip.sh:531-534 .build.lock and builds/.cuteafd-*-wip-<inst>.lock flocks/mtime
    protect active 3h WIP builds & containers, while stale unlocked ones are reclaimed and
    sibling .cuteafd-*.lock files are never unlinked."""
    root = cluster['raptor_cache']
    age_5h = NOW_TS - 5 * 3600
    age_1h = NOW_TS - 1 * 3600

    dirs = {}
    for inst in ('locked-root', 'locked-inst', 'recent-lock', 'stale-free'):
        d = root / 'builds' / f'wip-{inst}'
        _make_file(d / 'slots/s1/META.json', age=age_5h)
        _backdate_tree(d, age=age_5h)
        dirs[inst] = d

    # Pre-create lock files.
    _make_file(dirs['locked-root'] / '.build.lock', age=age_5h, content=b'')
    _make_file(root / 'builds/.cuteafd-coordinator-wip-locked-inst.lock', age=age_5h, content=b'')
    _make_file(root / 'builds/.cuteafd-coordinator-wip-recent-lock.lock', age=age_1h, content=b'')
    _make_file(dirs['stale-free'] / '.build.lock', age=age_5h, content=b'')
    _make_file(root / 'builds/.cuteafd-coordinator-wip-stale-free.lock', age=age_5h, content=b'')
    for d in dirs.values():
        os.utime(d, (age_5h, age_5h))

    c_ts = (FIXED_NOW - dt.timedelta(hours=5)).strftime('%Y-%m-%dT%H:%M:%SZ')
    containers = [
        _container_obj('1' * 64, 'cuteafd-coordinator-wip-locked-root', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['locked-root'], wip_instance='locked-root'),
        _container_obj('2' * 64, 'cuteafd-coordinator-wip-locked-inst', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['locked-inst'], wip_instance='locked-inst'),
        _container_obj('3' * 64, 'cuteafd-coordinator-wip-recent-lock', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['recent-lock'], wip_instance='recent-lock'),
        _container_obj('4' * 64, 'cuteafd-coordinator-wip-stale-free', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['stale-free'], wip_instance='stale-free'),
    ]
    dk_state = cluster['tmp'] / 'dk_wiplock.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wiplock_bin', dk_state, containers)

    ready = cluster['tmp'] / 'wiplock_ready'
    holder = subprocess.Popen([
        sys.executable, '-c',
        'import fcntl, os, pathlib, sys, time\n'
        'f1 = os.open(sys.argv[1], os.O_RDWR)\n'
        'fcntl.flock(f1, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        'f2 = os.open(sys.argv[2], os.O_RDWR)\n'
        'fcntl.flock(f2, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        'pathlib.Path(sys.argv[3]).write_text("ok")\n'
        'time.sleep(120)\n',
        str(dirs['locked-root'] / '.build.lock'),
        str(root / 'builds/.cuteafd-coordinator-wip-locked-inst.lock'),
        str(ready),
    ])
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.02)

        ec, rep = mh.run_multihost_gc(
            cache_root=root,
            config_path=cluster['config'],
            hosts_spec='local',
            older_than_hours=3.0,
            apply=True,
            actor='agy',
            now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )
        assert ec == 0
        # Locked & recent-lock WIP roots + containers survived; single pass removed stale-free container AND its root!
        assert dirs['locked-root'].exists()
        assert dirs['locked-inst'].exists()
        assert dirs['recent-lock'].exists()
        assert not dirs['stale-free'].exists()
        # Sibling .cuteafd-*.lock files are never unlinked!
        assert (root / 'builds/.cuteafd-coordinator-wip-stale-free.lock').exists()
        dk_after = json.loads(dk_state.read_text())
        assert dk_after['removed'] == ['4' * 64]
        kept_map = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
        assert any('locked by active wip build' in r for r in kept_map['cuteafd-coordinator-wip-locked-root'])
        assert any('locked by active wip build' in r for r in kept_map['cuteafd-coordinator-wip-locked-inst'])
        assert any('wip_instance_lock_within_grace_window' in r for r in kept_map['cuteafd-coordinator-wip-recent-lock'])
    finally:
        holder.terminate()
        holder.wait(timeout=5)


def test_cleanup_classes_scraps_vs_build_caches_vs_all_kache_and_ordering(relatime_cluster):
    """Decision #205 + #17886 + Catch #6:
    - Default --class scraps NEVER touches kache/sccache/jit/export-cache AND emits applicable_classes;
    - --class build-caches reports no_kache_store cleanly on hosts without kache, blocks on active
      build/export-mem locks (ignoring cache-gc's own lease), rejects plan-in class mismatch;
    - --class all executes scraps BEFORE build-caches so unlinked targets free kache hardlinks before
      `kache gc --max-age 24h --json` runs, never deletes kache/ dir directly, keeps empty dir caches,
      and fails closed when `kache gc` omits disk_bytes_reclaimed."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    arch = agent._host_arch()

    # Raptor has scraps + kache + sccache + jit + export-cache; kakapo has ONLY scraps (no build caches).
    scrap_target = root / 'builds/old-scrap-target'
    _make_file(scrap_target / 'crate.rlib')
    _backdate_tree(scrap_target)
    _make_file(root / f'kache/{arch}/blobs/obj1', content=b'k' * 4096)
    _backdate_tree(root / 'kache')
    _make_file(root / 'sccache/a/obj.o')
    _backdate_tree(root / 'sccache')
    _make_file(root / 'jit/kernel.cubin')
    _backdate_tree(root / 'jit')
    _make_file(root / 'export-cache/exp.bin')
    _backdate_tree(root / 'export-cache')

    _make_file(kakapo_cache / 'builds/old-kakapo/blob')
    _backdate_tree(kakapo_cache / 'builds/old-kakapo')

    kache_log = cluster['tmp'] / 'kache_calls.jsonl'
    kache_mode_file = cluster['tmp'] / 'kache_mode.txt'
    kache_mode_file.write_text('ok', encoding='utf-8')
    fake_kache = root / 'tools' / arch / 'kache'
    fake_kache.parent.mkdir(parents=True, exist_ok=True)
    fake_kache.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, sys
        from pathlib import Path

        args = sys.argv[1:]
        scrap_exists = Path({str(scrap_target)!r}).exists()
        mode = Path({str(kache_mode_file)!r}).read_text().strip()
        with open({str(kache_log)!r}, 'a', encoding='utf-8') as f:
            f.write(json.dumps({{'args': args, 'scrap_exists': scrap_exists, 'dir': os.environ.get('KACHE_CACHE_DIR')}}) + '\\n')

        if args[:1] == ['list']:
            print(json.dumps({{'entries': [
                {{'key': 'k1', 'size': 500000000, 'last_accessed': '2026-12-08 00:00:00'}},
                {{'key': 'k2', 'size': 100000000, 'last_accessed': '2026-12-10 11:30:00'}},
            ]}}))
            sys.exit(0)
        if args[:1] == ['stats']:
            priv = 0 if scrap_exists else 500000000
            cloned = 500000000 if scrap_exists else 0
            print(json.dumps({{
                'disk': {{'disk_private_bytes': priv, 'cloned_into_targets_bytes': cloned}},
                'next': [{{'argv': ['scripts/dev/cache-gc'], 'why': 'delete stale targets first'}}] if priv == 0 else [],
            }}))
            sys.exit(0)
        if args[:1] == ['gc']:
            if mode == 'bad_json':
                print(json.dumps({{'success': True}}))
                sys.exit(0)
            reclaimed = 0 if scrap_exists else 500000000
            print(json.dumps({{'success': True, 'disk_bytes_reclaimed': reclaimed, 'entries_dropped': 1, 'skipped': 0}}))
            sys.exit(0)
        sys.exit(2)
    """), encoding='utf-8')
    fake_kache.chmod(0o755)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cls', cluster['tmp'] / 'dk_cls.json', [])

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)})

    # 1. Default --class scraps: kache/sccache/jit/export-cache untouched; applicable_classes accurate!
    scraps_plan = cluster['tmp'] / 'scraps_plan.json'
    ec_s, rep_s = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor,kakapo',
        apply=False, now_utc=FIXED_NOW, plan_out=scraps_plan,
        remote_runner=run_kakapo, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_s == 0
    assert rep_s['cleanup_class'] == 'scraps'
    by_h = {h['host']: h for h in rep_s['hosts']}
    assert by_h['raptor']['applicable_classes'] == ['scraps', 'build-caches']
    assert by_h['kakapo']['applicable_classes'] == ['scraps']
    assert [c['rel'] for c in by_h['raptor']['candidates']] == ['builds/old-scrap-target']
    assert not kache_log.exists()  # kache never even invoked in scraps mode!

    # 2. --apply --plan-in rejects class mismatch (scraps plan vs build-caches apply)!
    with pytest.raises(mh.ConfigError, match='cleanup class mismatch'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor,kakapo',
            cleanup_class='build-caches', apply=True, actor='agy', plan_in=scraps_plan,
            now_utc=FIXED_NOW + dt.timedelta(minutes=5), remote_runner=run_kakapo,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )

    # 3. --class build-caches: kakapo reports no_kache_store cleanly; raptor keeps kache (private=0)
    #    and leaves scraps alone; active export-mem lock blocks raptor build-caches!
    ec_bc, rep_bc = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor,kakapo',
        cleanup_class='build-caches', apply=False, now_utc=FIXED_NOW,
        remote_runner=run_kakapo, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_bc == 0
    by_bc = {h['host']: h for h in rep_bc['hosts']}
    assert by_bc['kakapo']['kache_status'] == 'no_kache_store'
    assert by_bc['kakapo']['totals']['reclaimable_build_caches'] == 0
    assert any(k['kind'] == 'kache' and 'no_kache_store' in k['reasons'] for k in by_bc['kakapo']['kept'])
    raptor_bc_cands = {c['rel'] for c in by_bc['raptor']['candidates']}
    assert raptor_bc_cands == {'sccache', 'jit', 'export-cache'}
    assert 'builds/old-scrap-target' not in raptor_bc_cands
    raptor_bc_kept = {k['rel']: k['reasons'] for k in by_bc['raptor']['kept']}
    assert any('all of its store is cloned' in r for r in raptor_bc_kept[f'kache/{arch}'])

    # Active export-mem lock on raptor blocks all build-caches on raptor!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"export-mem\"]', 0, 'held', 'codex', 'aot-export', 'export')"
    )
    conn.commit()
    conn.close()
    ec_blk, rep_blk = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', apply=False, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_blk == 0
    assert rep_blk['hosts'][0]['candidates'] == []
    assert all(
        any('active_build_lock' in r for r in k['reasons'])
        for k in rep_blk['hosts'][0]['kept']
    )
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("DELETE FROM resource_tickets")
    conn.commit()
    conn.close()

    # 4. --class all (--apply --plan-in): MUST run scraps BEFORE build-caches so scrap_target is deleted BEFORE kache gc!
    all_plan = cluster['tmp'] / 'all_plan.json'
    ec_ap, rep_ap = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', apply=False, plan_out=all_plan,
        now_utc=FIXED_NOW, pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_ap == 0, rep_ap
    kache_log.unlink(missing_ok=True)
    ec_all, rep_all = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', apply=True, actor='agy', session_id='mc-all-order-1',
        plan_in=all_plan,
        now_utc=FIXED_NOW, pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_all == 0, rep_all
    assert not scrap_target.exists()
    # kache/<arch> dir itself was NEVER rm -rf'd; dir caches were emptied keeping top dirs intact!
    assert (root / f'kache/{arch}').is_dir()
    assert (root / 'sccache').is_dir() and list((root / 'sccache').iterdir()) == []
    assert (root / 'jit').is_dir() and list((root / 'jit').iterdir()) == []
    assert (root / 'export-cache').is_dir() and list((root / 'export-cache').iterdir()) == []
    # Verify fake kache saw scrap_exists == False when `kache gc --max-age 24h --json` ran!
    k_calls = [json.loads(l) for l in kache_log.read_text().splitlines()]
    gc_calls = [c for c in k_calls if c['args'][:1] == ['gc']]
    assert len(gc_calls) == 1, k_calls
    assert gc_calls[0]['args'] == ['gc', '--max-age', '24h', '--json']
    assert gc_calls[0]['scrap_exists'] is False
    assert rep_all['totals']['removed_build_caches'] == 4  # kache + sccache + jit + export-cache
    assert rep_all['totals']['reclaimed_bytes_allocated'] >= 500_000_000
    # Verify audit rows show filesystem scrap intent BEFORE build_caches kache intent!
    audit_rows = [json.loads(l) for l in (root / 'cache-gc-audit.jsonl').read_text().splitlines()]
    intent_phases = [(r['phase'], r['kind']) for r in audit_rows if r.get('event') == 'gc.delete_intent']
    fs_idx = intent_phases.index(('filesystem', 'build'))
    kache_idx = intent_phases.index(('build_caches', 'kache'))
    assert fs_idx < kache_idx, intent_phases

    # 5. kache gc omitting disk_bytes_reclaimed fails closed (status='partial_error', exit=1)!
    kache_plan = cluster['tmp'] / 'kache_badjson_plan.json'
    ec_kp, _rep_kp = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', apply=False, plan_out=kache_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_kp == 0
    kache_mode_file.write_text('bad_json', encoding='utf-8')
    ec_badk, rep_badk = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', apply=True, actor='agy', plan_in=kache_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_badk == 1
    assert rep_badk['hosts'][0]['status'] == 'partial_error'
    assert any('disk_bytes_reclaimed' in e for e in rep_badk['hosts'][0]['errors'])

    # 6. CLI accepts both --class and --kinds alias cleanly!
    env = cluster['cli_env'](docker_bin=fake_dk)
    for flag in ('--class', '--kinds'):
        proc = subprocess.run(
            [
                sys.executable, str(SCRIPT),
                '--root', str(root),
                '--peerswarm-config', str(cluster['config']),
                '--peerswarm-db', str(cluster['db']),
                '--hosts', 'local', '--no-placement-prune',
                flag, 'build-caches', '--json',
            ],
            capture_output=True, text=True, env=env, timeout=60,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout)['cleanup_class'] == 'build-caches'


def test_no_kache_reason_keys_local_apply_timeout_and_exclusive_hosts_api(relatime_cluster):
    """Locked #585 alignment (A7-A11):
    - --no-kache skips kache while still cleaning dir build caches + rejects --plan-in mismatch;
    - Every kept[] row carries structured reason_keys matching ^[a-z][a-z0-9_]{0,63}$ (incl. kache reasons);
    - Local raptor subprocess enforces --apply-timeout -> apply_timeout_deletions_unknown, exit 2;
    - Optional `peerswarm resource exclusive-hosts --json` merges in_use hosts & falls back cleanly."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    arch = agent._host_arch()
    _make_file(root / f'kache/{arch}/blob', content=b'k' * 4096)
    _backdate_tree(root / 'kache')
    _make_file(root / 'sccache/a.o')
    _backdate_tree(root / 'sccache')
    _make_file(root / 'builds/recent-kept/f', age=FRESH_TS)
    _backdate_tree(root / 'builds/recent-kept', age=FRESH_TS)

    kache_called = cluster['tmp'] / 'kache_called.flag'
    fake_kache = root / 'tools' / arch / 'kache'
    fake_kache.parent.mkdir(parents=True, exist_ok=True)
    fake_kache.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import pathlib, sys
        pathlib.Path({str(kache_called)!r}).write_text('called')
        sys.stderr.write('simulated kache failure\\n')
        sys.exit(1)
    """), encoding='utf-8')
    fake_kache.chmod(0o755)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_a7', cluster['tmp'] / 'dk_a7.json', [])

    # 1. --class build-caches --no-kache: kache CLI NEVER called, sccache IS cleaned, reason_keys valid!
    nk_plan = cluster['tmp'] / 'no_kache_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=nk_plan,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0
    assert rep_p['no_kache'] is True
    assert not kache_called.exists()
    h0 = rep_p['hosts'][0]
    assert h0['kache_status'] == 'skipped_no_kache'
    assert [c['rel'] for c in h0['candidates']] == ['sccache']
    for k in h0['kept']:
        assert isinstance(k.get('reason_keys'), list) and len(k['reason_keys']) >= 1, k
        assert all(agent.REASON_KEY_RE.fullmatch(rk) for rk in k['reason_keys']), k
    kache_kept = [k for k in h0['kept'] if k['kind'] == 'kache']
    assert len(kache_kept) == 1 and kache_kept[0]['reason_keys'] == ['skipped_no_kache']

    # --plan-in rejects no_kache mismatch!
    with pytest.raises(mh.ConfigError, match='--no-kache mismatch'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=False, apply=True, actor='agy',
            plan_in=nk_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )

    # Apply with --no-kache via CLI (with fresh --plan-in generated by CLI) empties sccache while leaving kache untouched!
    env = cluster['cli_env'](docker_bin=fake_dk)
    cli_nk_plan = cluster['tmp'] / 'cli_no_kache_plan.json'
    proc_plan = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'local', '--no-placement-prune',
            '--class', 'build-caches', '--no-kache',
            '--plan', '--plan-out', str(cli_nk_plan), '--json',
        ],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc_plan.returncode == 0, proc_plan.stderr
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'local', '--no-placement-prune',
            '--class', 'build-caches', '--no-kache',
            '--apply', '--plan-in', str(cli_nk_plan), '--actor', 'agy', '--json',
        ],
        capture_output=True, text=True, env=env, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert not kache_called.exists()
    assert (root / 'sccache').is_dir() and list((root / 'sccache').iterdir()) == []
    assert (root / f'kache/{arch}/blob').exists()

    # 2. Without --no-kache, failing kache list produces clean snake_case reason_key `kache_list_nonzero_exit`!
    ec_kl, rep_kl = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', no_kache=False, apply=False, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_kl == 0
    assert kache_called.exists()
    for k in rep_kl['hosts'][0]['kept']:
        assert isinstance(k.get('reason_keys'), list) and k['reason_keys'], k
        assert all(agent.REASON_KEY_RE.fullmatch(rk) for rk in k['reason_keys']), k
    k_rows = [k for k in rep_kl['hosts'][0]['kept'] if k['kind'] == 'kache']
    assert k_rows and 'kache_list_nonzero_exit' in k_rows[0]['reason_keys']

    # 3. Local raptor subprocess enforces --apply-timeout -> apply_timeout_deletions_unknown, exit 2!
    slow_py = cluster['tmp'] / 'slow_py'
    slow_py.write_text('#!/bin/sh\nsleep 10\n', encoding='utf-8')
    slow_py.chmod(0o755)
    loc_to = mh.run_local_host_agent_subprocess(
        {'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'cache_root': str(root)},
        timeout_secs=1,
        python_bin=str(slow_py),
    )
    assert loc_to['status'] == 'apply_timeout_deletions_unknown'
    assert loc_to['deletions_unknown'] is True
    assert loc_to['exit_code'] == 2

    # 4. Optional `peerswarm resource exclusive-hosts --json` endpoint integration!
    ps_api = cluster['tmp'] / 'ps_excl_api'
    api_log = cluster['tmp'] / 'excl_api_args.json'
    ps_api.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        from pathlib import Path
        args = sys.argv[1:]
        if args[:2] == ['resource', 'exclusive-hosts']:
            Path({str(api_log)!r}).write_text(json.dumps(args))
            print(json.dumps({{
                'hosts': {{
                    'kakapo': {{
                        'in_use': True,
                        'reason': 'exclusive_lease_held',
                        'holder': 'claude',
                        'ticket_seq': 9901,
                        'blocking_resources': ['kakapo'],
                        'shared_lock': 'kakapo',
                        'capacity': 3,
                        'pressure_check': False,
                        'conflict_group': 'kakapo',
                    }},
                    'cassowary': {{
                        'in_use': False,
                        'reason': None,
                        'holder': None,
                        'ticket_seq': None,
                        'blocking_resources': [],
                        'shared_lock': 'cassowary',
                        'capacity': 3,
                        'pressure_check': False,
                        'conflict_group': 'cassowary',
                    }},
                }},
            }}))
            sys.exit(0)
        sys.exit(2)
    """), encoding='utf-8')
    ps_api.chmod(0o755)
    inv = mh.load_cluster_inventory(cluster['config'])
    api_data = mh.query_peerswarm_exclusive_hosts(
        inv, ignore_ticket_seqs={42}, ignore_job_ids={77}, peerswarm_bin=str(ps_api),
    )
    assert api_data is not None and api_data['hosts']['kakapo']['in_use'] is True
    logged_args = json.loads(api_log.read_text())
    assert '--ignore-ticket' in logged_args and '42' in logged_args
    assert '--ignore-job' in logged_args and '77' in logged_args
    liv = mh.load_peerswarm_liveness(cluster['db'], inv)
    mh._merge_exclusive_hosts_api(liv, api_data)
    assert 'kakapo' in liv.exclusive_hosts
    assert liv.exclusive_hosts['kakapo'][0].seq == 9901
    assert 'cassowary' not in liv.exclusive_hosts


def test_build_cache_atime_readonly_hit_container_mount_and_live_process(relatime_cluster):
    """Review #1808 I-A:
    (a) Read-only-used build cache (old mtime, recent atime) is KEPT in plan AND Phase-3 recheck;
        O_NOATIME traversal does not self-bump st_atime on a genuinely idle cache;
    (c) A container mounting a build cache keeps it (in plan AND Phase-3 recheck);
    (d) A live process with an open fd or cwd inside a build cache keeps it (in plan AND Phase-3 recheck)."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']

    # 1. export-cache: old mtime, recent atime (read-only hit -> MUST be KEPT).
    exp_file = _make_file(root / 'export-cache/sub/kernel.cubin', age=OLD_TS)
    _backdate_tree(root / 'export-cache', age=OLD_TS)
    os.utime(exp_file, (FRESH_TS, OLD_TS), follow_symlinks=False)

    # 2. jit: genuinely idle (old mtime AND old atime -> reclaimable).
    jit_file = _make_file(root / 'jit/old/k.cubin', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)

    # 3. sccache: idle timestamps, but bind-mounted by a container -> MUST be KEPT.
    sc_file = _make_file(root / 'sccache/a/obj.o', age=OLD_TS)
    _backdate_tree(root / 'sccache', age=OLD_TS)

    # 4. cargo-home: idle timestamps, held open by a real live subprocess fd -> MUST be KEPT.
    ch_file = _make_file(root / 'cargo-home/registry/index.bin', age=OLD_TS)
    _backdate_tree(root / 'cargo-home', age=OLD_TS)

    # 5. cargo-home-x86_64: idle timestamps, real live subprocess cwd inside it -> MUST be KEPT.
    chx_dir = root / 'cargo-home-x86_64/sub'
    chx_file = _make_file(chx_dir / 'crate.rlib', age=OLD_TS)
    _backdate_tree(root / 'cargo-home-x86_64', age=OLD_TS)

    dk_state = cluster['tmp'] / 'dk_ia_state.json'
    containers = [
        _container_obj(
            'a' * 64,
            'cuteafd-builder-active',
            running=True,
            extra_mounts=[(root / 'sccache', '/sccache')],
        ),
    ]
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_ia', dk_state, containers)

    # Spawn two real live subprocesses: one holding an open fd in cargo-home, one with cwd in cargo-home-x86_64.
    ready_fd = cluster['tmp'] / 'fd_holder.ready'
    ready_cwd = cluster['tmp'] / 'cwd_holder.ready'
    fd_holder = subprocess.Popen(
        [
            sys.executable, '-c',
            (
                'import pathlib, sys, time; '
                'f = open(sys.argv[1], "rb"); '
                'pathlib.Path(sys.argv[2]).write_text("ready"); '
                'time.sleep(60)'
            ),
            str(ch_file), str(ready_fd),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    cwd_holder = subprocess.Popen(
        [
            sys.executable, '-c',
            (
                'import os, pathlib, sys, time; '
                'os.chdir(sys.argv[1]); '
                'pathlib.Path(sys.argv[2]).write_text("ready"); '
                'time.sleep(60)'
            ),
            str(chx_dir), str(ready_cwd),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not (ready_fd.exists() and ready_cwd.exists()):
            time.sleep(0.02)
        assert ready_fd.exists() and ready_cwd.exists()
        cluster['expose_pid'](fd_holder.pid)
        cluster['expose_pid'](cwd_holder.pid)
        # Reset timestamps after subprocess open/chdir so protection comes strictly from /proc fd & cwd!
        _backdate_tree(root / 'cargo-home', age=OLD_TS)
        _backdate_tree(root / 'cargo-home-x86_64', age=OLD_TS)

        plan_file = cluster['tmp'] / 'ia_plan.json'
        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=True, apply=False,
            now_utc=FIXED_NOW, plan_out=plan_file,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_p == 0, rep_p
        h0 = rep_p['hosts'][0]
        assert [c['rel'] for c in h0['candidates']] == ['jit']
        # O_NOATIME traversal during --plan MUST NOT bump jit's directory st_atime!
        assert abs(os.lstat(root / 'jit').st_atime - OLD_TS) < 2.0

        kept_by_rel = {k['rel']: k for k in h0['kept']}
        assert 'within_grace_window' in kept_by_rel['export-cache']['reason_keys']
        assert 'mounted_by_container' in kept_by_rel['sccache']['reason_keys']
        assert 'in_use_by_process' in kept_by_rel['cargo-home']['reason_keys']
        assert 'in_use_by_process' in kept_by_rel['cargo-home-x86_64']['reason_keys']

        # Phase-3 --apply --plan-in cleans ONLY jit and leaves export-cache/sccache/cargo-home* untouched!
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=True, apply=True, actor='agy',
            plan_in=plan_file, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_a == 0, rep_a
        assert (root / 'jit').is_dir() and list((root / 'jit').iterdir()) == []
        assert exp_file.is_file()
        assert sc_file.is_file()
        assert ch_file.is_file()
        assert chx_file.is_file()

        # Phase-3 recheck catches a read-only hit (old mtime, fresh atime) arriving AFTER --plan!
        jit_file2 = _make_file(root / 'jit/recheck/k2.cubin', age=OLD_TS)
        _backdate_tree(root / 'jit', age=OLD_TS)
        plan2 = cluster['tmp'] / 'ia_plan2.json'
        ec_p2, rep_p2 = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=True, apply=False,
            now_utc=FIXED_NOW, plan_out=plan2,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_p2 == 0 and [c['rel'] for c in rep_p2['hosts'][0]['candidates']] == ['jit']
        # Simulate read-only cache hit between --plan and --apply:
        os.utime(jit_file2, (FRESH_TS, OLD_TS), follow_symlinks=False)
        ec_a2, rep_a2 = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=True, apply=True, actor='agy',
            plan_in=plan2, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_a2 == 0, rep_a2
        assert jit_file2.is_file()
        jit_kept = [k for k in rep_a2['hosts'][0]['kept'] if k['rel'] == 'jit']
        assert jit_kept and any(
            rk in ('within_grace_window', 'rechecked_used_again')
            for rk in jit_kept[0]['reason_keys']
        )
    finally:
        for p in (fd_holder, cwd_holder):
            p.terminate()
            p.wait(timeout=5)


def test_build_cache_noatime_mount_and_unreadable_mountinfo_fail_closed(cluster, monkeypatch):
    """Review #1808 I-A (b) + #1050 G12 (Review #3663 NIT 3):
    - noatime in /proc/self/mountinfo (field 6 OR field 10 super-opts, incl. Btrfs subvol st_dev mismatch)
      or /proc/mounts falls back cleanly to directory-tree max mtime with conservative >=72h floor
      (`atime_mode == 'noatime_mtime_fallback'`), keeping stores <72h mtime (e.g. 48h even at
      `older_than_hours=3`) while allowing stale idle stores (>=72h mtime) to clear safely;
    - Missing /proc/self/mountinfo falls back to /proc/mounts (both noatime and relatime);
    - Both unreadable STILL fails closed with `mount_options_unreadable`;
    - Phase-3 apply recheck catches a remount to noatime for a store <72h old (valid under
      relatime 3h cutoff with old atime, rejected under noatime 72h mtime floor with `rechecked_used_again`)."""
    root = cluster['raptor_cache']
    real_root = agent.real(root)
    ts_80h = NOW_TS - 80.0 * 3600.0
    sc_file = _make_file(root / 'sccache/a/obj.o', age=ts_80h)
    exp_file = _make_file(root / 'export-cache/e.bin', age=ts_80h)
    _backdate_tree(root / 'sccache', age=ts_80h)
    _backdate_tree(root / 'export-cache', age=ts_80h)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_noatime', cluster['tmp'] / 'dk_noatime.json', [])

    def _run_agent(mode: str, *, older_than_hours: float = 24.0, approved_paths=None, approved_inodes=None) -> dict:
        return agent.run_host_agent({
            'host': 'raptor',
            'role': 'coordinator',
            'mode': mode,
            'cleanup_class': 'build-caches',
            'no_kache': True,
            'actor': 'agy',
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': older_than_hours,
            'cache_root': str(root),
            'require_docker': True,
            'docker_bin': str(fake_dk),
            'approved_paths': approved_paths,
            'approved_inodes': approved_inodes or {},
        })

    fake_mi = cluster['tmp'] / 'fake_mountinfo'
    fake_mounts = cluster['tmp'] / 'fake_mounts'
    monkeypatch.setattr(agent, '_PROC_MOUNTINFO_PATH', str(fake_mi))
    monkeypatch.setattr(agent, '_PROC_MOUNTS_PATH', str(fake_mounts))

    # 1. noatime in mountinfo field 6 (Btrfs subvol mismatched dev) with stale mtime (>=72h):
    #    reclaimable via `noatime_mtime_fallback`, while a 48h store (<72h mtime) is kept even at 3h!
    ts_48h = NOW_TS - 48.0 * 3600.0
    os.utime(exp_file, (ts_80h, ts_48h), follow_symlinks=False)
    fake_mi.write_text(
        f'45 1 0:35 / / rw,relatime shared:1 - ext4 /dev/root rw\n'
        f'268 45 0:50 /dev {real_root} rw,noatime shared:232 - btrfs /dev/nvme0n1p1 rw,nodatasum\n',
        encoding='utf-8',
    )
    res_noatime = _run_agent('plan', older_than_hours=3.0)
    assert res_noatime['status'] == 'ok'
    assert [c['rel'] for c in res_noatime['candidates']] == ['sccache']
    assert res_noatime['candidates'][0]['meta']['atime_mode'] == 'noatime_mtime_fallback'
    assert res_noatime['candidates'][0]['meta']['min_age_hours'] == 72.0
    kept_map = {k['rel']: k for k in res_noatime['kept'] if k['kind'] == 'build_cache'}
    assert set(kept_map.keys()) == {'export-cache'}
    assert 'within_grace_window' in kept_map['export-cache']['reason_keys']
    assert all(agent.REASON_KEY_RE.fullmatch(rk) for rk in kept_map['export-cache']['reason_keys'])

    # 2. noatime in mountinfo field 10 super-options also activates noatime mtime fallback (72h floor)!
    fake_mi.write_text(
        f'268 45 0:50 / {real_root} rw,relatime shared:232 - ext4 /dev/sda1 rw,noatime\n',
        encoding='utf-8',
    )
    res_super = _run_agent('plan', older_than_hours=3.0)
    assert [c['rel'] for c in res_super['candidates']] == ['sccache']
    assert res_super['candidates'][0]['meta']['atime_mode'] == 'noatime_mtime_fallback'
    assert res_super['candidates'][0]['meta']['min_age_hours'] == 72.0
    assert any(
        k['rel'] == 'export-cache' and 'within_grace_window' in k['reason_keys']
        for k in res_super['kept'] if k['kind'] == 'build_cache'
    )

    # 3. Missing mountinfo -> fallback to /proc/mounts with noatime -> same 72h mtime fallback!
    fake_mi.unlink()
    fake_mounts.write_text(
        f'/dev/root / ext4 rw,relatime 0 0\n'
        f'/dev/nvme0n1p1 {real_root} btrfs rw,noatime,ssd 0 0\n',
        encoding='utf-8',
    )
    res_fb_noatime = _run_agent('plan', older_than_hours=3.0)
    assert [c['rel'] for c in res_fb_noatime['candidates']] == ['sccache']
    assert res_fb_noatime['candidates'][0]['meta']['atime_mode'] == 'noatime_mtime_fallback'
    assert res_fb_noatime['candidates'][0]['meta']['min_age_hours'] == 72.0
    assert any(
        k['rel'] == 'export-cache' and 'within_grace_window' in k['reason_keys']
        for k in res_fb_noatime['kept'] if k['kind'] == 'build_cache'
    )

    # 4. Missing mountinfo -> fallback to /proc/mounts with relatime -> both idle caches reclaimable when old!
    _backdate_tree(root / 'sccache', age=ts_80h)
    _backdate_tree(root / 'export-cache', age=ts_80h)
    fake_mounts.write_text(
        f'/dev/nvme0n1p1 {real_root} btrfs rw,relatime,ssd 0 0\n',
        encoding='utf-8',
    )
    res_fb_ok = _run_agent('plan')
    assert {c['rel'] for c in res_fb_ok['candidates']} == {'sccache', 'export-cache'}

    # 5. Both mountinfo AND /proc/mounts missing/unreadable -> STILL fail closed!
    fake_mounts.unlink()
    res_unreadable = _run_agent('plan')
    assert res_unreadable['candidates'] == []
    assert all(
        'mount_options_unreadable' in k['reason_keys']
        for k in res_unreadable['kept'] if k['kind'] == 'build_cache'
    )

    # 6. Phase-3 apply recheck catches a remount to noatime right before clearing when mtime < 72h!
    #    Under relatime with older_than_hours=3.0, mtime=48h & atime=48h (< now - 27h) passes plan,
    #    then remounting to noatime enforces the 72h mtime floor and rejects with rechecked_used_again!
    _backdate_tree(root / 'sccache', age=ts_48h)
    os.utime(sc_file, (ts_48h, ts_48h), follow_symlinks=False)
    st_sc = os.lstat(root / 'sccache')
    fake_mi.write_text(
        f'268 45 0:50 / {real_root} rw,relatime shared:232 - ext4 /dev/sda1 rw\n',
        encoding='utf-8',
    )
    orig_check = agent._inspect_build_cache_mount_atime
    calls = {'n': 0}

    def flip_to_noatime_on_recheck(path, *, st_dev=None, mountinfo_path=None, mounts_path=None):
        calls['n'] += 1
        if calls['n'] >= 3:
            fake_mi.write_text(
                f'268 45 0:50 / {real_root} rw,noatime shared:232 - ext4 /dev/sda1 rw\n',
                encoding='utf-8',
            )
        return orig_check(path, st_dev=st_dev, mountinfo_path=mountinfo_path, mounts_path=mounts_path)

    monkeypatch.setattr(agent, '_inspect_build_cache_mount_atime', flip_to_noatime_on_recheck)
    res_remount = _run_agent(
        'apply',
        older_than_hours=3.0,
        approved_paths=[str(real_root / 'sccache')],
        approved_inodes={str(real_root / 'sccache'): [st_sc.st_dev, st_sc.st_ino]},
    )
    assert res_remount['status'] == 'ok'
    assert res_remount['removed'] == []
    assert sc_file.is_file()
    assert exp_file.is_file()
    sc_kept = [k for k in res_remount['kept'] if k['rel'] == 'sccache']
    assert sc_kept and 'rechecked_used_again' in sc_kept[0]['reason_keys']


def test_build_cache_relatime_24h_lag_boundary_vs_strictatime(cluster, monkeypatch):
    """Review #1812 I-R4-1:
    Linux relatime (and lazytime / unspecified default options) can lag st_atime by up to 24h (86400s).
    Directory build caches must treat a file as used when st_mtime >= cutoff OR st_atime >= cutoff - 86400,
    unless the mount is explicitly strictatime (without relatime/lazytime):
    (a) relatime mount, older_than_hours=24, mtime=72h, atime=25h (>= cutoff - 86400) -> KEPT (plan & Phase-3 recheck);
    (b) relatime mount, older_than_hours=24, mtime=72h, atime=49h (< cutoff - 86400) -> RECLAIMABLE & cleared;
    (c) strictatime mount, older_than_hours=24, mtime=72h, atime=25h -> RECLAIMABLE & cleared;
    (d) unspecified/default & lazytime mounts apply the same 24h lag guard;
    (e) relatime with shorter cutoff (older_than_hours=3): atime=25h (>= now - 27h) KEPT, atime=28h RECLAIMABLE."""
    root = cluster['raptor_cache']
    real_root = agent.real(root)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_relatime', cluster['tmp'] / 'dk_relatime.json', [])

    fake_mi = cluster['tmp'] / 'fake_mountinfo_relatime'
    fake_mounts = cluster['tmp'] / 'fake_mounts_relatime'
    monkeypatch.setattr(agent, '_PROC_MOUNTINFO_PATH', str(fake_mi))
    monkeypatch.setattr(agent, '_PROC_MOUNTS_PATH', str(fake_mounts))

    ts_72h = NOW_TS - 72 * 3600
    ts_49h = NOW_TS - 49 * 3600
    ts_28h = NOW_TS - 28 * 3600
    ts_25h = NOW_TS - 25 * 3600

    sc_file = _make_file(root / 'sccache/sub/obj.o', age=ts_72h)
    _backdate_tree(root / 'sccache', age=ts_72h)

    def _set_mount_opts(opts: str) -> None:
        fake_mi.write_text(
            f'268 45 0:50 / {real_root} {opts} shared:232 - ext4 /dev/sda1 rw\n',
            encoding='utf-8',
        )

    def _run(mode: str, *, older_than_hours: float = 24.0, approved_paths=None, approved_inodes=None) -> dict:
        return agent.run_host_agent({
            'host': 'raptor',
            'role': 'coordinator',
            'mode': mode,
            'cleanup_class': 'build-caches',
            'no_kache': True,
            'actor': 'agy',
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': older_than_hours,
            'cache_root': str(root),
            'require_docker': True,
            'docker_bin': str(fake_dk),
            'approved_paths': approved_paths,
            'approved_inodes': approved_inodes or {},
        })

    # (a) relatime mount, older_than_hours=24, mtime=72h, atime=25h -> KEPT!
    _set_mount_opts('rw,relatime')
    os.utime(sc_file, (ts_25h, ts_72h), follow_symlinks=False)
    res_rel_25h = _run('plan', older_than_hours=24.0)
    assert res_rel_25h['status'] == 'ok'
    assert res_rel_25h['candidates'] == []
    kept_sc = [k for k in res_rel_25h['kept'] if k['rel'] == 'sccache']
    assert kept_sc and 'within_grace_window' in kept_sc[0]['reason_keys']

    # (d) Unspecified/default mount options (no strictatime, no noatime) & lazytime -> also KEPT at atime=25h!
    for conservative_opts in ('rw,nosuid,nodev', 'rw,lazytime', 'rw,strictatime,lazytime'):
        _set_mount_opts(conservative_opts)
        res_cons = _run('plan', older_than_hours=24.0)
        assert res_cons['candidates'] == [], conservative_opts
        kept_cons = [k for k in res_cons['kept'] if k['rel'] == 'sccache']
        assert kept_cons and 'within_grace_window' in kept_cons[0]['reason_keys'], conservative_opts

    # (e) relatime with older_than_hours=3: atime=25h (>= now - 27h) KEPT; atime=28h (< now - 27h) RECLAIMABLE!
    _set_mount_opts('rw,relatime')
    os.utime(sc_file, (ts_25h, ts_72h), follow_symlinks=False)
    res_3h_keep = _run('plan', older_than_hours=3.0)
    assert res_3h_keep['candidates'] == []
    os.utime(sc_file, (ts_28h, ts_72h), follow_symlinks=False)
    res_3h_reclaim = _run('plan', older_than_hours=3.0)
    assert [c['rel'] for c in res_3h_reclaim['candidates']] == ['sccache']

    # (a2) Phase-3 apply recheck under relatime: starts at atime=49h (reclaimable in plan),
    #      then atime updates to 25h right before Phase-3 recheck -> KEPT with rechecked_used_again!
    os.utime(sc_file, (ts_49h, ts_72h), follow_symlinks=False)
    st_sc = os.lstat(root / 'sccache')
    orig_inspect = agent._inspect_build_cache_mount_atime
    recheck_calls = {'n': 0}

    def bump_atime_to_25h_before_recheck(path, *, st_dev=None, mountinfo_path=None, mounts_path=None):
        recheck_calls['n'] += 1
        if recheck_calls['n'] == 2:
            os.utime(sc_file, (ts_25h, ts_72h), follow_symlinks=False)
        return orig_inspect(path, st_dev=st_dev, mountinfo_path=mountinfo_path, mounts_path=mounts_path)

    with monkeypatch.context() as mp_ctx:
        mp_ctx.setattr(agent, '_inspect_build_cache_mount_atime', bump_atime_to_25h_before_recheck)
        res_recheck = _run(
            'apply',
            older_than_hours=24.0,
            approved_paths=[str(real_root / 'sccache')],
            approved_inodes={str(real_root / 'sccache'): [st_sc.st_dev, st_sc.st_ino]},
        )
    assert recheck_calls['n'] == 2
    assert res_recheck['status'] == 'ok'
    assert res_recheck['removed'] == []
    assert sc_file.is_file()
    kept_rc = [k for k in res_recheck['kept'] if k['rel'] == 'sccache']
    assert kept_rc and 'rechecked_used_again' in kept_rc[0]['reason_keys']

    # (b) relatime mount, older_than_hours=24, mtime=72h, atime=49h (< cutoff - 86400) -> RECLAIMABLE & cleared!
    os.utime(sc_file, (ts_49h, ts_72h), follow_symlinks=False)
    res_rel_49h = _run('plan', older_than_hours=24.0)
    assert [c['rel'] for c in res_rel_49h['candidates']] == ['sccache']
    res_rel_apply = _run(
        'apply',
        older_than_hours=24.0,
        approved_paths=[str(real_root / 'sccache')],
        approved_inodes={str(real_root / 'sccache'): [st_sc.st_dev, st_sc.st_ino]},
    )
    assert res_rel_apply['status'] == 'ok'
    assert [r['rel'] for r in res_rel_apply['removed']] == ['sccache']
    assert (root / 'sccache').is_dir() and list((root / 'sccache').iterdir()) == []

    # (c) strictatime mount, older_than_hours=24, mtime=72h, atime=25h -> RECLAIMABLE & cleared!
    sc_file2 = _make_file(root / 'sccache/sub/obj2.o', age=ts_72h)
    _backdate_tree(root / 'sccache', age=ts_72h)
    os.utime(sc_file2, (ts_25h, ts_72h), follow_symlinks=False)
    _set_mount_opts('rw,strictatime')
    res_strict_25h = _run('plan', older_than_hours=24.0)
    assert [c['rel'] for c in res_strict_25h['candidates']] == ['sccache']
    st_sc2 = os.lstat(root / 'sccache')
    res_strict_apply = _run(
        'apply',
        older_than_hours=24.0,
        approved_paths=[str(real_root / 'sccache')],
        approved_inodes={str(real_root / 'sccache'): [st_sc2.st_dev, st_sc2.st_ino]},
    )
    assert res_strict_apply['status'] == 'ok'
    assert [r['rel'] for r in res_strict_apply['removed']] == ['sccache']
    assert (root / 'sccache').is_dir() and list((root / 'sccache').iterdir()) == []


def test_phase3_requires_plan_in_and_exclusive_build_locks(relatime_cluster, monkeypatch):
    """Review #1808 I-B:
    (a) --apply --class build-caches and --apply --class all WITHOUT --plan-in fail closed (API + CLI);
    (b) Phase 3 (--apply build-caches|all) takes --exclusive on host build lock(s)
        (raptor: build,export-mem,cpu-gate or build,cpu-gate; maxq: maxq-build --wait 8;
        kakapo/cassowary/sparks: --wait 0) and skips cleanly on rc==75 with zero SSH;
    (c) --apply --class scraps still works WITHOUT --plan-in and WITHOUT --exclusive."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    maxq_cache = cluster['remote_caches']['maxq']
    kakapo_cache = cluster['remote_caches']['kakapo']
    cass_cache = cluster['remote_caches']['cassowary']
    ostrich_cache = cluster['remote_caches']['ostrich']

    for croot in (root, maxq_cache, kakapo_cache, cass_cache, ostrich_cache):
        _make_file(croot / 'jit/old.cubin', age=OLD_TS)
        _backdate_tree(croot / 'jit', age=OLD_TS)
    _make_file(root / 'builds/old-scrap/f', age=OLD_TS)
    _backdate_tree(root / 'builds/old-scrap', age=OLD_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_ib', cluster['tmp'] / 'dk_ib.json', [])
    remote_map = {
        'maxq': maxq_cache,
        'kakapo': kakapo_cache,
        'cassowary': cass_cache,
        'ostrich': ostrich_cache,
    }
    remote_calls: list[tuple[str, str]] = []

    def run_remote(host: str, payload: dict, timeout: int) -> dict:
        remote_calls.append((host, payload['mode']))
        return agent.run_host_agent({**payload, 'cache_root': str(remote_map[host]), 'docker_bin': str(fake_dk)})

    # (a) Refuse --apply --class build-caches and --class all without --plan-in (Python API + CLI)!
    for cls in ('build-caches', 'all'):
        with pytest.raises(mh.ConfigError, match='--plan-in'):
            mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='local',
                cleanup_class=cls, no_kache=True, apply=True, actor='agy',
                now_utc=FIXED_NOW, pr_commits_loader=lambda: {},
                driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
                docker_bin=str(fake_dk),
            )
        proc_fail = subprocess.run(
            [
                sys.executable, str(SCRIPT),
                '--root', str(root),
                '--peerswarm-config', str(cluster['config']),
                '--peerswarm-db', str(cluster['db']),
                '--hosts', 'local', '--no-placement-prune',
                '--class', cls, '--apply', '--actor', 'agy',
            ],
            capture_output=True, text=True, env=cluster['cli_env'](docker_bin=fake_dk), timeout=30,
        )
        assert proc_fail.returncode == 2
        assert '--plan-in' in proc_fail.stderr

    # Verify config with only build + cpu-gate (no export-mem) yields canonical `build,cpu-gate`!
    cfg_no_exp = cluster['tmp'] / 'peerswarm_no_exp.toml'
    cfg_no_exp.write_text(
        SAMPLE_PEERSWARM_TOML
        .replace('"build", "export-mem", "cpu-gate"', '"build", "cpu-gate"')
        .replace('[resources.definitions.export-mem]\ncapacity = 1\n\n', ''),
        encoding='utf-8',
    )
    assert mh.load_cluster_inventory(cfg_no_exp).host_exclusive_build_lock['raptor'] == 'build,cpu-gate'

    # (b) Log all peerswarm resource hold argvs across --plan (shared) and --apply --class build-caches (--exclusive)!
    argv_log = cluster['tmp'] / 'ps_ib_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_ib', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    bc_plan = cluster['tmp'] / 'ib_bc_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'],
        hosts_spec='raptor,maxq,kakapo,cassowary,ostrich',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=bc_plan,
        remote_runner=run_remote, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    plan_argvs = [
        a for a in (json.loads(l) for l in argv_log.read_text().splitlines())
        if a[:2] == ['resource', 'hold']
    ]
    assert plan_argvs and all('--exclusive' not in a for a in plan_argvs)
    expected_plan_max_run = str(mh.DEFAULT_PLAN_TIMEOUT + mh.LEASE_MAX_RUN_MARGIN_SECS)
    assert all(a[a.index('--max-run') + 1] == expected_plan_max_run for a in plan_argvs), plan_argvs

    # Apply with --plan-in MUST request --exclusive with canonical locks, --wait & --max-run headroom (N-R4-2)!
    argv_log.unlink()
    remote_calls.clear()
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'],
        hosts_spec='raptor,maxq,kakapo,cassowary,ostrich',
        cleanup_class='build-caches', no_kache=True, apply=True, actor='agy',
        plan_in=bc_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
        remote_runner=run_remote, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_a == 0, rep_a
    apply_argvs = [
        a for a in (json.loads(l) for l in argv_log.read_text().splitlines())
        if a[:2] == ['resource', 'hold']
    ]
    by_lock = {a[a.index('--locks') + 1]: a for a in apply_argvs}
    assert set(by_lock.keys()) == {'build,export-mem,cpu-gate', 'maxq-build', 'kakapo', 'cassowary', 'sparks'}
    expected_apply_max_run = str(mh.DEFAULT_APPLY_TIMEOUT + mh.LEASE_MAX_RUN_MARGIN_SECS)
    for lock_key, expected_wait in (
        ('build,export-mem,cpu-gate', '0'),
        ('maxq-build', '8'),
        ('kakapo', '0'),
        ('cassowary', '0'),
        ('sparks', '0'),
    ):
        av = by_lock[lock_key]
        assert '--exclusive' in av, av
        assert av[av.index('--wait') + 1] == expected_wait, av
        assert av[av.index('--max-run') + 1] == expected_apply_max_run, av
    for h in rep_a['hosts']:
        assert h['status'] == 'ok'
        assert h['host_lease']['exclusive'] is True

    # (b2) When an exclusive build lock is busy (rc == 75: e.g., concurrent shared cpu-gate ticket on raptor
    #      AND busy_locks on kakapo), those hosts MUST skip cleanly with zero SSH and skip_reason='build_lock_busy'!
    for croot in (root, kakapo_cache):
        _make_file(croot / 'jit/protected_by_busy.cubin', age=OLD_TS)
        _backdate_tree(croot / 'jit', age=OLD_TS)
    bc_plan2 = cluster['tmp'] / 'ib_bc_plan2.json'
    ec_p2, _ = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor,kakapo',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=bc_plan2,
        remote_runner=run_remote, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_p2 == 0
    # Hold a shared cpu-gate slot in SQLite (blocks raptor's --exclusive build,export-mem,cpu-gate)
    # and mark kakapo busy -> BOTH return rc == 75!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"cpu-gate\"]', 0, 'held', 'claude', 'gate-run', 'cpu-gate')"
    )
    conn.commit()
    conn.close()
    busy_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_ib_busy', cluster['db'], busy_locks={'kakapo'})
    monkeypatch.setenv('PEERSWARM_BIN', str(busy_ps))
    remote_calls.clear()
    ec_busy, rep_busy = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor,kakapo',
        cleanup_class='build-caches', no_kache=True, apply=True, actor='agy',
        plan_in=bc_plan2, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
        remote_runner=run_remote, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_busy == 0, rep_busy
    assert remote_calls == []  # zero SSH!
    assert rep_busy['totals']['hosts_skipped'] == 2
    for h in rep_busy['hosts']:
        assert h['status'] == 'skipped'
        assert h['skip_reason'] == 'build_lock_busy'
        assert h['ssh_invoked'] is False
    assert (root / 'jit/protected_by_busy.cubin').is_file()
    assert (kakapo_cache / 'jit/protected_by_busy.cubin').is_file()

    # Clear the cpu-gate ticket, then verify (c): --apply --class scraps STILL works WITHOUT --plan-in
    # AND WITHOUT --exclusive (shared non-exclusive build slot)!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("DELETE FROM resource_tickets")
    conn.commit()
    conn.close()
    argv_log_scraps = cluster['tmp'] / 'ps_scraps_argvs.jsonl'
    scraps_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_scraps', cluster['db'], argv_log=argv_log_scraps)
    monkeypatch.setenv('PEERSWARM_BIN', str(scraps_ps))
    ec_sc, rep_sc = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='scraps', apply=True, actor='agy',
        now_utc=FIXED_NOW, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_sc == 0, rep_sc
    assert not (root / 'builds/old-scrap').exists()
    scraps_argvs = [
        a for a in (json.loads(l) for l in argv_log_scraps.read_text().splitlines())
        if a[:2] == ['resource', 'hold']
    ]
    assert scraps_argvs and all('--exclusive' not in a for a in scraps_argvs)
    assert all(a[a.index('--locks') + 1] == 'build' for a in scraps_argvs)
    assert rep_sc['hosts'][0]['host_lease']['exclusive'] is False


def test_cli_hygiene_check_pins_dry_run_graphql_timeline_and_no_wrapper_shims(cluster, monkeypatch):
    """Review #1808 I-C + OCR #1806 hygiene:
    - scripts/dev/cache-gc exports no legacy compatibility alias block;
    - --check-pins combined with --hosts/--all-build-hosts/--plan/--class/--plan-in fails closed;
    - --dry-run combined with --hosts/--all-build-hosts fails closed pointing to --plan;
    - query_open_pr_commits fails closed (None) when timelineItems.totalCount > len(nodes)."""
    import importlib.machinery
    import importlib.util

    # 1. I-C: scripts/dev/cache-gc no longer defines the compatibility alias/re-export block!
    loader = importlib.machinery.SourceFileLoader('cache_gc_cli_only', str(SCRIPT))
    spec = importlib.util.spec_from_loader('cache_gc_cli_only', loader)
    wrapper_mod = importlib.util.module_from_spec(spec)
    loader.exec_module(wrapper_mod)
    for removed_alias in ('PROTECTED_BUILDS', 'collect', 'gather', '_remove_opened_entry', 'load_pin_manifest', 'scan'):
        assert not hasattr(wrapper_mod, removed_alias), f'unexpected leftover alias {removed_alias}'
    assert hasattr(wrapper_mod, 'main')

    root = cluster['raptor_cache']
    dummy_plan = cluster['tmp'] / 'dummy_plan.json'
    dummy_plan.write_text('{}', encoding='utf-8')

    def run_cli(*extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(SCRIPT), '--root', str(root), *extra],
            capture_output=True, text=True, env=cluster['cli_env'](), timeout=30,
        )

    # 2. --check-pins combined with multi-host flags fails closed!
    for bad_combo in (
        ('--check-pins', '--hosts', 'local'),
        ('--check-pins', '--all-build-hosts'),
        ('--check-pins', '--plan'),
        ('--check-pins', '--class', 'scraps'),
        ('--check-pins', '--apply', '--plan-in', str(dummy_plan)),
    ):
        res = run_cli(*bad_combo)
        assert res.returncode == 2, (bad_combo, res.stdout, res.stderr)
        assert '--check-pins' in res.stderr

    # 3. --dry-run combined with --hosts / --all-build-hosts fails closed telling user to use --plan!
    for bad_dry in (
        ('--dry-run', '--hosts', 'local'),
        ('--dry-run', '--all-build-hosts'),
    ):
        res = run_cli(*bad_dry)
        assert res.returncode == 2, (bad_dry, res.stdout, res.stderr)
        assert '--plan' in res.stderr

    # 4. GraphQL timelineItems totalCount truncation check fails closed (None)!
    assert 'totalCount' in mh.OPEN_PR_COMMITS_QUERY.split('timelineItems', 1)[1]

    def fake_gh_truncated(*_args, **_kwargs):
        payload = {
            'data': {
                'repository': {
                    'pullRequests': {
                        'pageInfo': {'hasNextPage': False, 'endCursor': None},
                        'nodes': [{
                            'number': 123,
                            'headRefOid': 'a' * 40,
                            'commits': {'totalCount': 1, 'nodes': [{'commit': {'oid': 'a' * 40}}]},
                            'timelineItems': {
                                'totalCount': 150,
                                'nodes': [{'beforeCommit': {'oid': 'b' * 40}, 'afterCommit': {'oid': 'a' * 40}}],
                            },
                        }],
                    },
                },
            },
        }
        return subprocess.CompletedProcess(['gh'], 0, stdout=json.dumps(payload), stderr='')

    monkeypatch.setattr(subprocess, 'run', fake_gh_truncated)
    assert mh.query_open_pr_commits() is None

    def fake_gh_complete(*_args, **_kwargs):
        payload = {
            'data': {
                'repository': {
                    'pullRequests': {
                        'pageInfo': {'hasNextPage': False, 'endCursor': None},
                        'nodes': [{
                            'number': 123,
                            'headRefOid': 'a' * 40,
                            'commits': {'totalCount': 1, 'nodes': [{'commit': {'oid': 'a' * 40}}]},
                            'timelineItems': {
                                'totalCount': 1,
                                'nodes': [{'beforeCommit': {'oid': 'b' * 40}, 'afterCommit': {'oid': 'a' * 40}}],
                            },
                        }],
                    },
                },
            },
        }
        return subprocess.CompletedProcess(['gh'], 0, stdout=json.dumps(payload), stderr='')

    monkeypatch.setattr(subprocess, 'run', fake_gh_complete)
    res_pr = mh.query_open_pr_commits()
    assert res_pr == {'a' * 40: 123, 'b' * 40: 123}


def test_remote_cleanup_all_driver_jobs_attributed_to_targets_not_coordinator(relatime_cluster, monkeypatch):
    """Wave 56 #585 I4: Sibling remote Cleanup All driver jobs (gc --apply, gc --plan, disk --scan-out)
    are attributed to their remote target host(s) instead of coordinator_host ('raptor'), so raptor's
    directory build caches are not self-blocked while remote hosts still see non-own drivers targeting them."""
    cluster = relatime_cluster
    inv = mh.load_cluster_inventory(cluster['config'])
    repo_q = shlex.quote(str(cluster['repo']))
    ps_q = shlex.quote(str(cluster['peerswarm_bin']))

    # Create a custom-named peerswarm executable to also verify Condition 3 resolved-path matching.
    custom_ps = cluster['tmp'] / 'custom-ps-driver'
    custom_ps.write_text('#!/bin/sh\nexit 0\n', encoding='utf-8')
    custom_ps.chmod(0o755)

    # Seed raptor's own driver job (#901) + non-exclusive gate reservation ticket + 4 sibling remote drivers.
    conn = sqlite3.connect(str(cluster['db']))
    jobs_to_insert = [
        (
            901, 'host-gc-apply-raptor-abcd1234', 'u-901.service', 'local', '[]',
            f'{ps_q} --root {repo_q} gc --apply --host raptor --kinds scraps,build_caches '
            f'--older-than-hours 24 --request abcd1234 --actor operator-ui --session ui-0123456789abcdef',
            'running',
        ),
        (
            902, 'host-gc-apply-maxq-abcd1234', 'u-902.service', 'local', '[]',
            f'{ps_q} --root {repo_q} gc --apply --host maxq --kinds scraps,build_caches '
            f'--older-than-hours 24 --request abcd1234 --actor operator-ui --session ui-0123456789abcdef',
            'running',
        ),
        (
            903, 'host-gc-apply-group-sparks-abcd1234', 'u-903.service', '', '[]',
            f'peerswarm --root={repo_q} gc --apply --host=ostrich,dodo,emu,kiwi,rhea,moa '
            f'--kinds scraps,build_caches --older-than-hours 24 --request abcd1234 --actor operator-ui',
            'running',
        ),
        (
            904, 'host-gc-plan-kakapo', 'u-904.service', 'local', '[]',
            f'{shlex.quote(str(custom_ps))} --root {repo_q} gc --plan --host kakapo '
            f'--kinds scraps,build_caches --older-than-hours 24 --actor operator-ui --out /tmp/kakapo-plan.json',
            'running',
        ),
        (
            905, 'host-storage-cassowary', 'u-905.service', 'local', '[]',
            f'/usr/local/bin/peerswarm --root {repo_q} disk --scan-out /tmp/cassowary.json --host cassowary',
            'running',
        ),
    ]
    conn.executemany(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, locks_json, command, status) "
        "VALUES (?, ?, ?, ?, '/tmp', ?, ?, ?)",
        jobs_to_insert,
    )
    # Raptor's own non-exclusive gate reservation ticket (must be skipped by is_own_job_ticket and not exclusive)
    # plus remote gate tickets on maxq-build and kakapo.
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, is_gate, state, owner, job_id, task, command) "
        "VALUES (301, '[\"build\"]', 0, 1, 'held', 'operator-ui', 901, 'host-gc-abcd1234', 'host-gc')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, is_gate, state, owner, job_id, task, command) "
        "VALUES (302, '[\"maxq-build\"]', 0, 1, 'held', 'operator-ui', 902, 'host-gc-abcd1234', 'host-gc')"
    )
    conn.commit()
    conn.close()

    # 1. With PEERSWARM_JOB_ID=901 and custom_ps passed as peerswarm_bin:
    #    raptor sees ZERO active jobs and ZERO active tickets; each remote host sees its own sibling driver!
    monkeypatch.setenv('PEERSWARM_JOB_ID', '901')
    liv = mh.load_peerswarm_liveness(cluster['db'], inv, peerswarm_bin=str(custom_ps))
    assert liv.active_jobs_by_host.get('raptor', []) == []
    assert liv.active_tickets_by_host.get('raptor', []) == []
    assert [j['name'] for j in liv.active_jobs_by_host.get('maxq', [])] == ['host-gc-apply-maxq-abcd1234']
    for spark in ('ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'):
        assert [j['name'] for j in liv.active_jobs_by_host.get(spark, [])] == ['host-gc-apply-group-sparks-abcd1234']
    assert [j['name'] for j in liv.active_jobs_by_host.get('kakapo', [])] == ['host-gc-plan-kakapo']
    assert [j['name'] for j in liv.active_jobs_by_host.get('cassowary', [])] == ['host-storage-cassowary']

    # Also verify SQLite NULL in jobs.host, omitted --root, and symlink --root resolving to repo_root.
    repo_link = cluster['tmp'] / 'repo-symlink'
    repo_link.symlink_to(cluster['repo'])
    null_db = cluster['tmp'] / 'null_host_peerswarm.db'
    null_conn = sqlite3.connect(str(null_db))
    null_conn.executescript("""
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY, name TEXT, host TEXT, workdir TEXT,
            locks_json TEXT, command TEXT, status TEXT
        );
        CREATE TABLE resource_tickets (
            seq INTEGER PRIMARY KEY, resources_json TEXT, exclusive INTEGER,
            state TEXT, owner TEXT, command TEXT
        );
    """)
    null_conn.execute(
        "INSERT INTO jobs VALUES (1, 'host-gc-apply-maxq-nullhost1', NULL, '', '[]', ?, 'running')",
        ('peerswarm gc --apply --host maxq --kinds scraps --older-than-hours 24 --request nullhost1 --actor operator-ui',),
    )
    null_conn.execute(
        "INSERT INTO jobs VALUES (2, 'host-storage-kakapo', NULL, '', '[]', ?, 'running')",
        (f'peerswarm --root {shlex.quote(str(repo_link))} disk --scan-out=/tmp/k.json --host=kakapo',),
    )
    null_conn.commit()
    null_conn.close()
    null_liv = mh.load_peerswarm_liveness(null_db, inv)
    assert null_liv.active_jobs_by_host.get('raptor', []) == []
    assert [j['name'] for j in null_liv.active_jobs_by_host.get('maxq', [])] == ['host-gc-apply-maxq-nullhost1']
    assert [j['name'] for j in null_liv.active_jobs_by_host.get('kakapo', [])] == ['host-storage-kakapo']

    # Verify own exclusive=1 ticket is STILL NOT skipped (existing cache_gc_multihost.py:567-572 invariant).
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, is_gate, state, owner, job_id, task, command) "
        "VALUES (303, '[\"build\"]', 1, 0, 'held', 'operator-ui', 901, 'own-excl', 'own-excl')"
    )
    conn.commit()
    conn.close()
    liv_excl = mh.load_peerswarm_liveness(cluster['db'], inv, peerswarm_bin=str(custom_ps))
    assert any(t['seq'] == 303 for t in liv_excl.active_tickets_by_host.get('raptor', []))
    assert 'raptor' in liv_excl.exclusive_hosts
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("DELETE FROM resource_tickets WHERE seq = 303")
    conn.commit()
    conn.close()

    # 2. End-to-end: update job #904 to use standard `peerswarm` basename so cluster['peerswarm_bin'] runs real leases,
    #    then run raptor build-caches --plan and --apply while ALL 4 sibling remote drivers are active!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "UPDATE jobs SET command = ? WHERE id = 904",
        (f'{ps_q} --root {repo_q} gc --plan --host kakapo --kinds scraps,build_caches --older-than-hours 24 --actor operator-ui --out /tmp/kakapo-plan.json',),
    )
    conn.commit()
    conn.close()

    root = cluster['raptor_cache']
    _make_file(root / 'jit/old.cubin', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)
    _make_file(root / 'sccache/old.o', age=OLD_TS)
    _backdate_tree(root / 'sccache', age=OLD_TS)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_i4', cluster['tmp'] / 'dk_i4.json', [])
    plan_file = cluster['tmp'] / 'raptor_i4_plan.json'

    ec_plan, rep_plan = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=plan_file,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_plan == 0, rep_plan
    r_plan = rep_plan['hosts'][0]
    assert r_plan['status'] == 'ok'
    assert r_plan['active_peerswarm_jobs'] == []
    assert r_plan['totals']['reclaimable_build_caches'] == 2
    assert {c['rel'] for c in r_plan['candidates'] if c['kind'] == 'build_cache'} == {'jit', 'sccache'}

    # Release raptor's non-exclusive reservation ticket (per #585 R2 handoff to exclusive build-cache lease)
    # while keeping ALL 4 sibling remote drivers active -> raptor build-caches --apply removes both cleanly!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("UPDATE resource_tickets SET state = 'released' WHERE seq = 301")
    conn.commit()
    conn.close()

    ec_apply, rep_apply = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
        plan_in=plan_file, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_apply == 0, rep_apply
    assert rep_apply['hosts'][0]['status'] == 'ok'
    assert rep_apply['totals']['removed_build_caches'] == 2
    assert (root / 'jit').is_dir() and list((root / 'jit').iterdir()) == []
    assert (root / 'sccache').is_dir() and list((root / 'sccache').iterdir()) == []

    # 3. Conversely, a non-own run targeting maxq (different PEERSWARM_JOB_ID) MUST still see job #902
    #    attributed to maxq and keep maxq's build caches blocked with active_host_job!
    monkeypatch.delenv('PEERSWARM_JOB_ID', raising=False)
    maxq_cache = cluster['remote_caches']['maxq']
    _make_file(maxq_cache / 'jit/maxq_old.cubin', age=OLD_TS)
    _backdate_tree(maxq_cache / 'jit', age=OLD_TS)

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload, 'cache_root': str(cluster['remote_caches'][host]), 'docker_bin': str(fake_dk),
        })

    ec_mq, rep_mq = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='maxq',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, remote_runner=run_maxq,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_mq == 0, rep_mq
    mq_host = rep_mq['hosts'][0]
    assert [j['name'] for j in mq_host['active_peerswarm_jobs']] == ['host-gc-apply-maxq-abcd1234']
    assert mq_host['totals']['reclaimable_build_caches'] == 0
    kept_mq = {k['rel']: k['reasons'] for k in mq_host['kept'] if k['kind'] == 'build_cache'}
    assert 'jit' in kept_mq
    assert any('active_host_job:#902(host-gc-apply-maxq-abcd1234' in r for r in kept_mq['jit'])


def test_local_cleanup_driver_jobs_stay_on_coordinator(cluster):
    """Local driver jobs (--host raptor, --host local, --host raptor,maxq, or host-storage-raptor
    without --host) MUST stay in active_jobs_by_host['raptor']."""
    inv = mh.load_cluster_inventory(cluster['config'])
    repo_q = shlex.quote(str(cluster['repo']))
    ps_q = shlex.quote(str(cluster['peerswarm_bin']))

    local_cases = [
        (101, 'host-gc-apply-raptor-req11111',
         f'{ps_q} --root {repo_q} gc --apply --host raptor --kinds scraps --older-than-hours 24 --request req11111 --actor operator-ui'),
        (102, 'host-gc-apply-local-req22222',
         f'{ps_q} --root {repo_q} gc --apply --host local --kinds scraps --older-than-hours 24 --request req22222 --actor operator-ui'),
        (103, 'host-gc-apply-mixed-req33333',
         f'{ps_q} --root {repo_q} gc --apply --host raptor,maxq --kinds scraps --older-than-hours 24 --request req33333 --actor operator-ui'),
        (104, 'host-gc-apply-mixed2-req44444',
         f'{ps_q} --root {repo_q} gc --apply --host=maxq,local --kinds scraps --older-than-hours 24 --request req44444 --actor operator-ui'),
        (105, 'host-gc-plan-raptor',
         f'{ps_q} --root {repo_q} gc --plan --host raptor --kinds scraps --older-than-hours 24 --actor operator-ui --out /tmp/raptor-plan.json'),
        (106, 'host-storage-raptor',
         f'{ps_q} --root {repo_q} disk --scan-out /tmp/raptor.json'),
        (107, 'host-storage-raptor-explicit',
         f'{ps_q} --root {repo_q} disk --scan-out /tmp/raptor.json --host raptor'),
    ]
    conn = sqlite3.connect(str(cluster['db']))
    for jid, name, cmd in local_cases:
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, workdir, locks_json, command, status) "
            "VALUES (?, ?, ?, 'local', '/tmp', '[]', ?, 'running')",
            (jid, name, f'u-loc-{jid}.service', cmd),
        )
    conn.commit()
    conn.close()

    liv = mh.load_peerswarm_liveness(cluster['db'], inv)
    raptor_names = {j['name'] for j in liv.active_jobs_by_host.get('raptor', [])}
    assert raptor_names == {name for _, name, _ in local_cases}
    assert liv.active_jobs_by_host.get('maxq', []) == []


def test_remote_driver_attribution_fail_closed_negative_cases(cluster):
    """Every malformed, ambiguous, or non-matching coordinator job MUST fail closed and stay in
    active_jobs_by_host['raptor'] (never dropped from coordinator or misattributed to a remote host)."""
    inv = mh.load_cluster_inventory(cluster['config'])
    repo_q = shlex.quote(str(cluster['repo']))
    other_repo = cluster['tmp'] / 'other-repo'
    other_repo.mkdir()
    other_repo_q = shlex.quote(str(other_repo))
    ps_q = shlex.quote(str(cluster['peerswarm_bin']))

    negative_cases = [
        # 1. Malformed shell quoting in command
        ('neg_bad_quote', 'host-gc-apply-maxq-badquote', '[]',
         f"{ps_q} --root {repo_q} gc --apply --host 'maxq"),
        # 2. Non-empty locks_json on coordinator job row
        ('neg_locks_build', 'host-gc-apply-maxq-locked1', '["build"]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --kinds scraps --older-than-hours 24 --request locked01 --actor operator-ui'),
        ('neg_locks_remote', 'host-gc-apply-maxq-locked2', '["maxq-build"]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --kinds scraps --older-than-hours 24 --request locked02 --actor operator-ui'),
        # 3. Unknown target host or group alias in --host
        ('neg_unknown_host', 'host-gc-apply-ghost-req1', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host ghostbox --kinds scraps --older-than-hours 24 --request ghost001 --actor operator-ui'),
        ('neg_partial_unknown', 'host-gc-apply-mix-req2', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq,ghostbox --kinds scraps --older-than-hours 24 --request ghost002 --actor operator-ui'),
        ('neg_group_name', 'host-gc-apply-group-sparks-req3', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host sparks --kinds scraps --older-than-hours 24 --request ghost003 --actor operator-ui'),
        # 4. Empty / duplicate --host
        ('neg_empty_host_eq', 'host-gc-apply-maxq-empty1', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host= --kinds scraps'),
        ('neg_empty_host_arg', 'host-gc-apply-maxq-empty2', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host "" --kinds scraps'),
        ('neg_trailing_comma', 'host-gc-apply-maxq-comma', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq, --kinds scraps'),
        ('neg_dup_host_flag', 'host-gc-apply-maxq-duphost1', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --host kakapo --kinds scraps'),
        ('neg_dup_host_csv', 'host-gc-apply-maxq-duphost2', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq,maxq --kinds scraps'),
        # 5. Mismatched / relative / duplicate --root
        ('neg_wrong_root', 'host-gc-apply-maxq-badroot1', '[]',
         f'{ps_q} --root {other_repo_q} gc --apply --host maxq --kinds scraps --older-than-hours 24 --request badroot1 --actor operator-ui'),
        ('neg_rel_root', 'host-gc-apply-maxq-badroot2', '[]',
         f'{ps_q} --root . gc --apply --host maxq --kinds scraps'),
        ('neg_dup_root', 'host-gc-apply-maxq-badroot3', '[]',
         f'{ps_q} --root {repo_q} --root {repo_q} gc --apply --host maxq --kinds scraps'),
        # 6. Wrong argv[0] binary (even when job name starts with host-gc-apply-!)
        ('neg_wrong_bin_sh', 'host-gc-apply-maxq-wrongbin1', '[]',
         f'/bin/sh -c "peerswarm --root {repo_q} gc --apply --host maxq"'),
        ('neg_wrong_bin_py', 'host-gc-apply-maxq-wrongbin2', '[]',
         f'python3 --root {repo_q} gc --apply --host maxq --kinds scraps'),
        ('neg_wrong_bin_trailing_slash', 'host-gc-apply-maxq-wrongbin3', '[]',
         f'/usr/local/bin/peerswarm/ --root {repo_q} gc --apply --host maxq'),
        # 7. Arbitrary non-gc peerswarm subcommands / missing --scan-out / gc audit
        ('neg_subcmd_status', 'host-gc-apply-maxq-sub1', '[]',
         f'{ps_q} --root {repo_q} status'),
        ('neg_subcmd_job', 'host-gc-apply-maxq-sub2', '[]',
         f'{ps_q} --root {repo_q} job list --host maxq'),
        ('neg_gc_audit', 'host-gc-plan-maxq', '[]',
         f'{ps_q} --root {repo_q} gc audit --host maxq'),
        ('neg_disk_no_scan_out', 'host-storage-maxq', '[]',
         f'{ps_q} --root {repo_q} disk --host maxq'),
        ('neg_disk_multi_host', 'host-storage-maxq-csv', '[]',
         f'{ps_q} --root {repo_q} disk --scan-out /tmp/s.json --host maxq,kakapo'),
        # 8. Mode / job-name / flag conflicts & mismatches
        ('neg_name_mismatch_plan', 'host-gc-apply-maxq-planflag', '[]',
         f'{ps_q} --root {repo_q} gc --plan --host maxq --kinds scraps'),
        ('neg_name_mismatch_apply', 'host-gc-plan-maxq-applyflag', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --kinds scraps'),
        ('neg_both_apply_plan', 'host-gc-apply-maxq-both', '[]',
         f'{ps_q} --root {repo_q} gc --apply --plan --host maxq --kinds scraps'),
        ('neg_neither_apply_plan', 'host-gc-apply-maxq-neither', '[]',
         f'{ps_q} --root {repo_q} gc --host maxq --kinds scraps'),
        ('neg_bad_job_name', 'custom-job-name', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --kinds scraps'),
        ('neg_empty_suffix', 'host-gc-apply-', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --kinds scraps'),
        ('neg_apply_with_out', 'host-gc-apply-maxq-out', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --out /tmp/bad.json'),
        # 9. Shell chaining / unexpected positional or unknown option
        ('neg_shell_chain', 'host-gc-apply-maxq-chain', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq && echo hi'),
        ('neg_unknown_flag', 'host-gc-apply-maxq-unkflag', '[]',
         f'{ps_q} --root {repo_q} gc --apply --host maxq --bogus-flag 1'),
    ]

    conn = sqlite3.connect(str(cluster['db']))
    for idx, (slug, jname, locks_json, cmd) in enumerate(negative_cases, start=500):
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, workdir, locks_json, command, status) "
            "VALUES (?, ?, ?, 'local', '/tmp', ?, ?, 'running')",
            (idx, jname, f'u-{slug}.service', locks_json, cmd),
        )
    conn.commit()
    conn.close()

    liv = mh.load_peerswarm_liveness(cluster['db'], inv)
    raptor_ids = {j['id'] for j in liv.active_jobs_by_host.get('raptor', [])}
    expected_ids = set(range(500, 500 + len(negative_cases)))
    assert raptor_ids == expected_ids, f'missing fail-closed ids on raptor: {expected_ids - raptor_ids}'
    for remote_host in ('maxq', 'kakapo', 'cassowary', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'):
        assert liv.active_jobs_by_host.get(remote_host, []) == [], f'leaked onto {remote_host}'


def _make_fake_proc_entry(
    proc_root: Path,
    pid: int,
    *,
    comm: str,
    cmdline: bytes,
    cwd: Path | None = None,
    environ: bytes = b'',
    state: str = 'S',
    ppid: int = 1,
    unreadable: bool = False,
) -> Path:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / 'comm').write_text(comm + '\n', encoding='utf-8')
    (pdir / 'cmdline').write_bytes(cmdline)
    (pdir / 'stat').write_text(f'{pid} ({comm}) {state} {ppid} 1 1 0 -1 0 0 0 0 0 0 0 0 0 20 0 1 0 100\n', encoding='utf-8')
    (pdir / 'cgroup').write_text('0::/user.slice/user-1000.slice/session-1.scope\n', encoding='utf-8')
    (pdir / 'maps').write_bytes(b'')
    (pdir / 'environ').write_bytes(environ)
    fd_dir = pdir / 'fd'
    fd_dir.mkdir(exist_ok=True)
    target_dir = cwd or Path('/tmp')
    for link_name in ('cwd', 'root', 'exe'):
        link_path = pdir / link_name
        if not link_path.exists() and not link_path.is_symlink():
            link_path.symlink_to(target_dir)
    if unreadable:
        os.chmod(pdir / 'environ', 0o000)
        os.chmod(fd_dir, 0o000)
    return pdir


def test_hermetic_proc_isolation_ignores_unrelated_host_procs_and_keeps_fail_closed(cluster, monkeypatch):
    """#18457 regression: two-phase WIP container apply MUST stay 100% hermetic against live/unreadable
    unrelated host processes (e.g. concurrent maxq cpu-gate workers) while keeping real fail-closed
    unreadable-proc detection intact inside the isolated proc fixture."""
    kakapo_cache = cluster['remote_caches']['kakapo']
    wip_idle = kakapo_cache / 'builds/wip-hermetic-idle'
    _make_file(wip_idle / 'slots/s1/META.json')
    _backdate_tree(wip_idle)

    c_idle = _container_obj(
        'a' * 64, 'cuteafd-spark-expert-wip-hermetic-idle',
        running=True, wip_mount=wip_idle, wip_instance='hermetic-idle',
    )
    top_map = {
        'a' * 64: [0, 'PID PPID COMMAND COMMAND\n10 1 docker-init /sbin/docker-init -- sleep infinity\n11 10 sleep sleep infinity\n'],
    }
    dk_state = cluster['tmp'] / 'dk_hermetic.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_hermetic_bin', dk_state, [c_idle], top_map=top_map)

    # 1. Populate the fixture's own fake_proc with an unrelated live readable process (e.g. cargo build in /tmp),
    #    AND build a separate hostile host /proc tree with BOTH a 0o000-unreadable same-uid process AND a live
    #    driver referencing `hermetic-idle` to prove those hostile host entries never leak into the cluster fixture.
    _make_fake_proc_entry(
        cluster['fake_proc'], 55555,
        comm='cargo', cmdline=b'cargo\x00build\x00--release\x00',
        cwd=Path('/tmp'), environ=b'HOME=/tmp\x00',
    )
    hostile_host_proc = cluster['tmp'] / 'simulated_real_host_proc'
    hostile_unreadable = _make_fake_proc_entry(
        hostile_host_proc, 66666,
        comm='maxq-mystery', cmdline=b'/usr/bin/maxq-mystery\x00',
        unreadable=True,
    )
    _make_fake_proc_entry(
        hostile_host_proc, 66667,
        comm='wip.sh', cmdline=b'bash\x00./wip.sh\x00--wip\x00hermetic-idle\x00',
        environ=b'WIP_INSTANCE=hermetic-idle\x00',
    )
    try:
        # Confirm the hostile proc tree really reproduces both leak vectors if scanned directly:
        if os.geteuid() != 0:
            _, _, hostile_unknown = _REAL_SCAN_PROCESSES_DETAILED(kakapo_cache, proc_root=hostile_host_proc)
            assert [p['pid'] for p in hostile_unknown] == [66666]
        hostile_refs = _REAL_SCAN_LIVE_DRIVER_REFS(proc_root=hostile_host_proc)
        assert any('hermetic-idle' in r['tokens'] for r in hostile_refs)

        # Under the hermetic cluster fixture (even WITHOUT passing nvidia_smi_bin explicitly!),
        # plan + two-phase apply succeed with exit_code == 0 and cleanly remove the idle container & mount!
        def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
            return agent.run_host_agent({
                **payload,
                'cache_root': str(kakapo_cache),
                'docker_bin': str(fake_dk),
            })

        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            apply=False,
            now_utc=FIXED_NOW,
            remote_runner=run_kakapo,
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
        )
        assert ec_p == 0, rep_p
        assert {c['target'] for c in rep_p['hosts'][0]['candidates']} == {
            'cuteafd-spark-expert-wip-hermetic-idle',
            str(agent.real(wip_idle)),
        }

        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'],
            config_path=cluster['config'],
            hosts_spec='kakapo',
            apply=True,
            actor='agy',
            now_utc=FIXED_NOW,
            remote_runner=run_kakapo,
            pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [],
        )
        assert ec_a == 0, rep_a
        assert not wip_idle.exists()
        assert json.loads(dk_state.read_text())['removed'] == ['a' * 64]

        # 2. Prove zero weakening of real fail-closed safety: when an unreadable same-uid process IS placed
        #    inside cluster['fake_proc'] itself, apply MUST STILL fail closed with exit_code == 2!
        if os.geteuid() != 0:
            wip_guarded = kakapo_cache / 'builds/wip-hermetic-guarded'
            _make_file(wip_guarded / 'blob')
            _backdate_tree(wip_guarded)
            bad_in_fixture = _make_fake_proc_entry(
                cluster['fake_proc'], 77777,
                comm='fixture-unreadable', cmdline=b'/usr/bin/fixture-unreadable\x00',
                unreadable=True,
            )
            try:
                out_fc = agent.run_host_agent({
                    'host': 'kakapo',
                    'role': 'lan-build-seed',
                    'mode': 'apply',
                    'actor': 'agy',
                    'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
                    'older_than_hours': 24.0,
                    'no_placement_prune': True,
                    'cache_root': str(kakapo_cache),
                    'docker_bin': str(fake_dk),
                })
                assert out_fc['status'] == 'error' and out_fc['exit_code'] == 2, out_fc
                assert 'unreadable_user_processes_fail_closed' in out_fc['error']
                assert (wip_guarded / 'blob').exists()
            finally:
                os.chmod(bad_in_fixture / 'environ', 0o600)
                os.chmod(bad_in_fixture / 'fd', 0o700)
    finally:
        os.chmod(hostile_unreadable / 'environ', 0o600)
        os.chmod(hostile_unreadable / 'fd', 0o700)


def test_cli_subprocess_hermetic_proc_isolation_and_fail_closed(relatime_cluster, monkeypatch):
    """Wave 32 #22559 regression: CLI subprocesses stay isolated from live host /proc while still
    enforcing real /proc open-fd protection and fail-closed unreadable-proc aborts via fake_proc."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)
    old_age = dt.datetime.now(dt.timezone.utc).timestamp() - 72 * 3600
    d_dead = _make_file(root / 'builds/cli-proc-dead/blob', age=old_age).parent
    d_live = _make_file(root / 'builds/cli-proc-live/blob', age=old_age).parent
    for d in (d_dead, d_live):
        _backdate_tree(d, age=old_age)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cli_proc', cluster['tmp'] / 'dk_cli_proc.json', [])
    cli_env = cluster['cli_env'](docker_bin=fake_dk)
    cli_env.pop('CACHE_GC_REQUIRED_LOCKS', None)
    base_cmd = [
        sys.executable, str(SCRIPT), '--root', str(root),
        '--peerswarm-config', str(cluster['config']), '--peerswarm-db', str(cluster['db']),
        '--hosts', 'local', '--no-placement-prune', '--allow-busy', '--json',
    ]

    def _run_cli(*extra: str) -> subprocess.CompletedProcess:
        return subprocess.run([*base_cmd, *extra], capture_output=True, text=True, env=cli_env, timeout=60)

    # 1. Live unexposed host proc referencing d_dead MUST NOT leak into CLI subprocesses, while a real
    #    open-fd holder exposed in cluster['fake_proc'] MUST still protect d_live end-to-end.
    ready = cluster['tmp'] / 'cli_proc_live.ready'
    p_unexposed = subprocess.Popen(
        [sys.executable, '-c', 'import time; time.sleep(60)', str(d_dead)],
        env={**minimal_env(), 'WIP_INSTANCE': d_dead.name},
    )
    p_exposed = subprocess.Popen([
        sys.executable, '-c',
        'import pathlib, sys, time; f = open(sys.argv[1], "rb"); '
        'pathlib.Path(sys.argv[2]).write_text("ok"); time.sleep(60)',
        str(d_live / 'blob'), str(ready),
    ])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready.exists():
            assert p_exposed.poll() is None
            time.sleep(0.02)
        assert ready.exists()
        _backdate_tree(d_live, age=old_age)
        cluster['expose_pid'](p_exposed.pid)

        plan_path = cluster['tmp'] / 'cli_proc_plan.json'
        p_plan = _run_cli('--plan', '--plan-out', str(plan_path))
        assert p_plan.returncode == 0, (p_plan.stdout, p_plan.stderr)
        plan_doc = json.loads(p_plan.stdout)
        assert [c['rel'] for c in plan_doc['hosts'][0]['candidates']] == ['builds/cli-proc-dead']
        kept_by_rel = {k['rel']: k['reasons'] for k in plan_doc['hosts'][0]['kept']}
        assert any('in_use_by_process' in r for r in kept_by_rel['builds/cli-proc-live'])

        p_apply = _run_cli('--apply', '--plan-in', str(plan_path), '--actor', 'operator-ui')
        assert p_apply.returncode == 0, (p_apply.stdout, p_apply.stderr)
        assert not d_dead.exists()
        assert (d_live / 'blob').is_file()
    finally:
        for proc in (p_unexposed, p_exposed):
            proc.terminate()
            proc.wait(timeout=5)
        (cluster['fake_proc'] / str(p_exposed.pid)).unlink(missing_ok=True)

    # 2. Unreadable same-uid proc placed in fake_proc between --plan and --apply MUST fail closed (exit 2).
    if os.geteuid() != 0:
        d_guard = _make_file(root / 'builds/cli-proc-guarded/blob', age=old_age).parent
        _backdate_tree(d_guard, age=old_age)
        plan2 = cluster['tmp'] / 'cli_proc_plan2.json'
        assert _run_cli('--plan', '--plan-out', str(plan2)).returncode == 0
        bad_proc = _make_fake_proc_entry(
            cluster['fake_proc'], 77778, comm='cli-race-unreadable',
            cmdline=b'/usr/bin/cli-race-unreadable\x00', unreadable=True,
        )
        try:
            p_fc = _run_cli('--apply', '--plan-in', str(plan2), '--actor', 'operator-ui')
            assert p_fc.returncode == 2, (p_fc.stdout, p_fc.stderr)
            fc_doc = json.loads(p_fc.stdout)
            assert fc_doc['hosts'][0]['status'] == 'error'
            assert 'unreadable_user_processes_fail_closed' in fc_doc['hosts'][0]['error']
            assert (d_guard / 'blob').is_file()
        finally:
            os.chmod(bad_proc / 'environ', 0o600)
            os.chmod(bad_proc / 'fd', 0o700)


def test_required_locks_matching_acquires_single_exclusive_ticket(relatime_cluster, monkeypatch):
    """Wave 56 #585 R4: Matching CACHE_GC_REQUIRED_LOCKS passes pre-check and acquires all required locks
    in a single canonical --exclusive ticket across raptor, maxq, kakapo, and cassowary."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    remote_map = {
        h: cluster['remote_caches'][h]
        for h in ('maxq', 'kakapo', 'cassowary')
    }
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_req_ok', cluster['tmp'] / 'dk_req_ok.json', [])
    argv_log = cluster['tmp'] / 'ps_req_ok_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_req_ok', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    def run_remote(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload, 'cache_root': str(remote_map[host]), 'docker_bin': str(fake_dk),
        })

    # Exercise exact order, reordered+padded whitespace on raptor, and remote build hosts.
    cases = [
        ('raptor', root, 'build,export-mem,cpu-gate', 'build,export-mem,cpu-gate', '0'),
        ('raptor', root, ' cpu-gate , build , export-mem ', 'build,export-mem,cpu-gate', '0'),
        ('maxq', remote_map['maxq'], 'maxq-build', 'maxq-build', '8'),
        ('kakapo', remote_map['kakapo'], 'kakapo', 'kakapo', '0'),
        ('cassowary', remote_map['cassowary'], 'cassowary', 'cassowary', '0'),
    ]
    for idx, (host, croot, req_env, expected_lock, expected_wait) in enumerate(cases):
        monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)
        _make_file(croot / f'jit/old_{idx}.cubin', age=OLD_TS)
        _backdate_tree(croot / 'jit', age=OLD_TS)
        plan_file = cluster['tmp'] / f'req_ok_plan_{idx}.json'
        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec=host,
            cleanup_class='build-caches', no_kache=True, apply=False,
            now_utc=FIXED_NOW, plan_out=plan_file,
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )
        assert ec_p == 0, rep_p
        assert rep_p['hosts'][0]['totals']['reclaimable_build_caches'] == 1

        if argv_log.exists():
            argv_log.unlink()
        monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', req_env)
        apply_out = cluster['tmp'] / f'req_ok_apply_{idx}.json'
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec=host,
            cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
            plan_in=plan_file, plan_out=apply_out,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )
        assert ec_a == 0, rep_a
        h_res = rep_a['hosts'][0]
        assert h_res['status'] == 'ok'
        assert h_res['host_lease']['exclusive'] is True
        assert h_res['host_lease']['lock'] == expected_lock
        assert rep_a['totals']['removed_build_caches'] == 1
        assert (croot / 'jit').is_dir() and list((croot / 'jit').iterdir()) == []

        hold_argvs = [
            a for a in (json.loads(line) for line in argv_log.read_text(encoding='utf-8').splitlines())
            if a[:2] == ['resource', 'hold']
        ]
        assert len(hold_argvs) == 1, hold_argvs
        av = hold_argvs[0]
        assert '--exclusive' in av, av
        assert av[av.index('--locks') + 1] == expected_lock, av
        assert av[av.index('--wait') + 1] == expected_wait, av

        # Verify the recorded SQLite ticket held every required lock exclusively in one row.
        conn = sqlite3.connect(str(cluster['db']))
        row = conn.execute(
            'SELECT resources_json, exclusive, state FROM resource_tickets WHERE seq = ?',
            (h_res['host_lease']['ticket_seq'],),
        ).fetchone()
        conn.close()
        assert row is not None
        assert json.loads(row[0]) == expected_lock.split(',')
        assert row[1] == 1
        assert row[2] == 'released'


def test_required_locks_malformed_unknown_uncovered_and_bad_grant_fail_closed(relatime_cluster, monkeypatch):
    """Wave 56 #585 R4: Empty/malformed, unknown, uncovered, or improperly granted CACHE_GC_REQUIRED_LOCKS
    MUST fail closed BEFORE acquiring any lease or deleting any build cache."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    maxq_cache = cluster['remote_caches']['maxq']
    _make_file(root / 'jit/protected_raptor.cubin', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)
    _make_file(maxq_cache / 'jit/protected_maxq.cubin', age=OLD_TS)
    _backdate_tree(maxq_cache / 'jit', age=OLD_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_req_fc', cluster['tmp'] / 'dk_req_fc.json', [])
    argv_log = cluster['tmp'] / 'ps_req_fc_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_req_fc', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    remote_calls: list[str] = []

    def run_remote(host: str, payload: dict, timeout: int) -> dict:
        remote_calls.append(host)
        return agent.run_host_agent({
            **payload, 'cache_root': str(cluster['remote_caches'][host]), 'docker_bin': str(fake_dk),
        })

    plan_raptor = cluster['tmp'] / 'req_fc_raptor_plan.json'
    ec_pr, _ = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=plan_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_pr == 0

    plan_maxq = cluster['tmp'] / 'req_fc_maxq_plan.json'
    ec_pm, _ = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='maxq',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=plan_maxq,
        remote_runner=run_remote, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec_pm == 0

    # 1. Empty / malformed env values raise ConfigError (and exit 2 on CLI) with zero lease calls or deletions.
    for bad_env in ('', '   ', ',', 'build,', ',build', 'build,,cpu-gate', 'build, ,cpu-gate', 'build,bad lock', '-flag'):
        if argv_log.exists():
            argv_log.unlink()
        monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', bad_env)
        with pytest.raises(mh.ConfigError, match='CACHE_GC_REQUIRED_LOCKS'):
            mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
                plan_in=plan_raptor, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
                systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
            )
        assert not argv_log.exists()
        assert (root / 'jit/protected_raptor.cubin').is_file()

    # CLI check for empty value too.
    cli_env = cluster['cli_env'](docker_bin=fake_dk, peerswarm_bin=logged_ps, extra={'CACHE_GC_REQUIRED_LOCKS': ''})
    proc_bad = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'raptor', '--no-placement-prune',
            '--class', 'build-caches', '--no-kache', '--apply',
            '--plan-in', str(plan_raptor), '--actor', 'operator-ui',
        ],
        capture_output=True, text=True, env=cli_env, timeout=30,
    )
    assert proc_bad.returncode == 2
    assert 'CACHE_GC_REQUIRED_LOCKS' in proc_bad.stderr
    assert (root / 'jit/protected_raptor.cubin').is_file()

    # 2. Unknown locks (not defined in peerswarm.toml) fail closed with status='error', exit_code=2,
    #    report written to --plan-out, ZERO lease calls, and ZERO deletions.
    cfg_no_exp = cluster['tmp'] / 'peerswarm_no_exp_req.toml'
    cfg_no_exp.write_text(
        SAMPLE_PEERSWARM_TOML
        .replace('"build", "export-mem", "cpu-gate"', '"build", "cpu-gate"')
        .replace('[resources.definitions.export-mem]\ncapacity = 1\n\n', ''),
        encoding='utf-8',
    )
    unknown_cases = [
        (cluster['config'], 'raptor', plan_raptor, 'build,export-mem,cpu-gate,ghost-lock', 'ghost-lock'),
        (cfg_no_exp, 'raptor', plan_raptor, 'build,export-mem,cpu-gate', 'export-mem'),
    ]
    for idx, (cfg_path, host, pfile, req_val, expected_missing) in enumerate(unknown_cases):
        if argv_log.exists():
            argv_log.unlink()
        monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', req_val)
        out_path = cluster['tmp'] / f'req_unk_out_{idx}.json'
        ec, rep = mh.run_multihost_gc(
            cache_root=root, config_path=cfg_path, hosts_spec=host,
            peerswarm_db=cluster['db'],
            cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
            plan_in=pfile, plan_out=out_path,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec == 2, rep
        h_res = rep['hosts'][0]
        assert h_res['status'] == 'error'
        assert h_res['skip_reason'] == 'required_locks_unknown'
        assert expected_missing in h_res['error']
        assert h_res['removed'] == []
        assert not argv_log.exists()
        assert json.loads(out_path.read_text(encoding='utf-8'))['hosts'][0]['status'] == 'error'
        assert (root / 'jit/protected_raptor.cubin').is_file()

    # 3. Uncovered known locks (e.g. gpu0 or kakapo on raptor; maxq on maxq) fail closed BEFORE any lease/SSH/deletion.
    uncovered_cases = [
        ('raptor', plan_raptor, 'build,export-mem,cpu-gate,gpu0', 'gpu0'),
        ('raptor', plan_raptor, 'kakapo', 'kakapo'),
        ('maxq', plan_maxq, 'maxq,maxq-build', 'maxq'),
    ]
    for idx, (host, pfile, req_val, expected_uncovered) in enumerate(uncovered_cases):
        if argv_log.exists():
            argv_log.unlink()
        remote_calls.clear()
        monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', req_val)
        out_path = cluster['tmp'] / f'req_uncov_out_{idx}.json'
        ec, rep = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec=host,
            cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
            plan_in=pfile, plan_out=out_path,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )
        assert ec == 2, rep
        h_res = rep['hosts'][0]
        assert h_res['status'] == 'error'
        assert h_res['skip_reason'] == 'required_locks_uncovered'
        assert expected_uncovered in h_res['error']
        assert h_res['removed'] == []
        assert h_res['ssh_invoked'] is False
        assert remote_calls == []
        assert not argv_log.exists()
        assert json.loads(out_path.read_text(encoding='utf-8'))['hosts'][0]['status'] == 'error'
        assert (root / 'jit/protected_raptor.cubin').is_file()
        assert (maxq_cache / 'jit/protected_maxq.cubin').is_file()

    # 4. Belt-and-braces post-grant check: a lease manager returning a non-exclusive or under-covering grant
    #    MUST STILL fail closed BEFORE any deletion!
    monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', 'build,export-mem,cpu-gate')

    @contextmanager
    def bad_lease_mgr(_spec, _lock_name, **_kwargs):
        yield mh.LeaseGrant(
            acquired=True,
            lock='build,cpu-gate',
            ticket_seq=999,
            exclusive=True,
            status='ok',
            granted_resources=('build', 'cpu-gate'),
        )

    ec_bad_grant, rep_bad_grant = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
        plan_in=plan_raptor, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        lease_manager=bad_lease_mgr,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_bad_grant == 2, rep_bad_grant
    assert rep_bad_grant['hosts'][0]['status'] == 'error'
    assert rep_bad_grant['hosts'][0]['skip_reason'] == 'required_locks_not_held'
    assert 'export-mem' in rep_bad_grant['hosts'][0]['error']
    assert (root / 'jit/protected_raptor.cubin').is_file()

    # 5. Also verify acquire_peerswarm_host_lease rejects a broken peerswarm binary whose ready-file
    #    reports partial resources, exclusive=False, or malformed ticket_seq (zero deletions!).
    for idx, (grant_payload, expected_reason) in enumerate((
        ({'ticket_seq': 701, 'resources': ['build', 'cpu-gate'], 'exclusive': True}, 'lease_grant_mismatch'),
        ({'ticket_seq': 702, 'resources': ['build', 'export-mem', 'cpu-gate'], 'exclusive': False}, 'lease_not_exclusive'),
        ({'ticket_seq': 'not-an-int', 'resources': ['build', 'export-mem', 'cpu-gate'], 'exclusive': True}, 'lease_grant_malformed'),
        ({'ticket_seq': True, 'resources': ['build', 'export-mem', 'cpu-gate'], 'exclusive': True}, 'lease_grant_malformed'),
    )):
        bad_ps = cluster['tmp'] / f'bad_ps_{idx}'
        bad_ps.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, os, signal, sys, time
            from pathlib import Path
            args = sys.argv[1:]
            ready = args[args.index('--ready-file') + 1]
            p = Path(ready)
            tmp = p.with_suffix('.tmp')
            tmp.write_text({json.dumps(grant_payload)!r}, encoding='utf-8')
            os.replace(tmp, p)
            stop = {{'flag': False}}
            signal.signal(signal.SIGTERM, lambda _s, _f: stop.__setitem__('flag', True))
            while not stop['flag']:
                time.sleep(0.02)
        """), encoding='utf-8')
        bad_ps.chmod(0o755)
        ec_bp, rep_bp = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
            plan_in=plan_raptor, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            peerswarm_bin=str(bad_ps),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_bp == 2, (idx, rep_bp)
        assert rep_bp['hosts'][0]['status'] == 'error'
        assert rep_bp['hosts'][0]['skip_reason'] == expected_reason
        assert rep_bp['hosts'][0]['removed'] == []
        assert (root / 'jit/protected_raptor.cubin').is_file()


def test_zero_candidate_apply_plan_in_skips_exclusive_lease_with_and_without_required_locks(relatime_cluster, monkeypatch):
    """Wave 56 #585 R4: A 0-candidate build-caches --apply --plan-in MUST succeed cleanly without taking
    any exclusive lease, both when CACHE_GC_REQUIRED_LOCKS is unset (Withheld) and when set."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    # Fresh file (<24h) -> 0 reclaimable build-cache candidates.
    _make_file(root / 'jit/fresh.cubin', age=FRESH_TS)
    _backdate_tree(root / 'jit', age=FRESH_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_zero', cluster['tmp'] / 'dk_zero.json', [])
    argv_log = cluster['tmp'] / 'ps_zero_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_zero', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    empty_plan = cluster['tmp'] / 'zero_cand_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, apply=False,
        now_utc=FIXED_NOW, plan_out=empty_plan,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    assert rep_p['hosts'][0]['candidates'] == []

    for label, env_val in (('unset', None), ('set', 'build,export-mem,cpu-gate')):
        if argv_log.exists():
            argv_log.unlink()
        if env_val is None:
            monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)
        else:
            monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', env_val)

        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, apply=True, actor='operator-ui',
            plan_in=empty_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_a == 0, (label, rep_a)
        assert rep_a['hosts'][0]['status'] == 'ok'
        assert rep_a['hosts'][0]['removed'] == []
        assert not argv_log.exists(), f'unexpected lease taken for 0-candidate apply ({label}): {argv_log.read_text()}'
        assert (root / 'jit/fresh.cubin').is_file()


def test_allow_busy_cleans_busy_hosts_without_leases_while_preserving_all_per_entry_guards(relatime_cluster, monkeypatch):
    """Operator Decision #18543: --allow-busy bypasses host-level busy skips & peerswarm resource hold
    leases across scraps and build-caches while preserving 100% of per-entry/per-store live guards."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    ostrich_cache = cluster['remote_caches']['ostrich']
    cass_cache = cluster['remote_caches']['cassowary']
    kakapo_cache = cluster['remote_caches']['kakapo']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    # Seed all 4 busy conditions in PeerSwarm SQLite simultaneously:
    # 1) ostrich: held capacity=1 serving lock (sparks)
    # 2) cassowary: held --exclusive lock (cassowary)
    # 3) raptor: held export-mem lock + active PeerSwarm job referencing builds/active-job-build
    # 4) kakapo: queued --exclusive ticket (kakapo)
    active_job_dir = root / 'builds/active-job-build'
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"sparks\"]', 0, 'held', 'agy', 'serve-glm', 'run.sh')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"cassowary\"]', 1, 'held', 'claude', 'sm121-duel', 'bench.py')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"export-mem\"]', 0, 'held', 'codex', 'b13-export', 'export.sh')"
    )
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"kakapo\"]', 1, 'queued', 'agy', 'queued-seed', 'build.sh')"
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, locks_json, command, status) "
        "VALUES (777, 'active-job-build', 'peerswarm-cuteafd-active-job-build.service', 'local', ?, '[]', "
        "'python3 run_bench.py', 'running')",
        (str(active_job_dir),),
    )
    conn.commit()
    conn.close()

    # Raptor scraps: 1 idle candidate + 5 protected items (/proc, Docker mount, active job, systemd unit, recent < age)
    r_idle = _make_file(root / 'builds/old-idle/a.bin', age=OLD_TS).parent
    _backdate_tree(r_idle, age=OLD_TS)
    r_proc_file = _make_file(root / 'builds/proc-busy/open.bin', age=OLD_TS)
    r_proc_dir = r_proc_file.parent
    r_mounted = _make_file(root / 'builds/docker-mounted/model.bin', age=OLD_TS).parent
    _backdate_tree(r_mounted, age=OLD_TS)
    _make_file(active_job_dir / 'weights.bin', age=OLD_TS)
    _backdate_tree(active_job_dir, age=OLD_TS)
    r_systemd = _make_file(root / 'builds/active-systemd-build/unit.bin', age=OLD_TS).parent
    _backdate_tree(r_systemd, age=OLD_TS)
    r_fresh = _make_file(root / 'builds/fresh-recent/tmp.bin', age=FRESH_TS).parent
    _backdate_tree(r_fresh, age=FRESH_TS)
    systemd_refs = [{
        'label': 'systemd_unit:peerswarm-cuteafd-active-systemd-build.service',
        'paths': [str(r_systemd)],
        'tokens': ['active-systemd-build'],
        'text': 'active-systemd-build',
    }]

    # Raptor build-caches: 1 idle store (jit) + 3 protected stores (recent sccache, mounted export-cache, /proc cargo-home)
    _make_file(root / 'jit/old.cubin', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)
    _make_file(root / 'sccache/fresh.o', age=FRESH_TS)
    _backdate_tree(root / 'sccache', age=FRESH_TS)
    _make_file(root / 'export-cache/mounted.bin', age=OLD_TS)
    _backdate_tree(root / 'export-cache', age=OLD_TS)
    r_cargo_file = _make_file(root / 'cargo-home/proc_open.lock', age=OLD_TS)

    # Remote busy hosts (ostrich, cassowary, kakapo): each has idle & recent scraps + idle jit & recent sccache.
    for hname, hcache in (('ostrich', ostrich_cache), ('cassowary', cass_cache), ('kakapo', kakapo_cache)):
        _make_file(hcache / f'builds/old-idle-{hname}/blob', age=OLD_TS)
        _backdate_tree(hcache / f'builds/old-idle-{hname}', age=OLD_TS)
        _make_file(hcache / f'builds/fresh-{hname}/blob', age=FRESH_TS)
        _backdate_tree(hcache / f'builds/fresh-{hname}', age=FRESH_TS)
        _make_file(hcache / f'jit/old-{hname}.cubin', age=OLD_TS)
        _backdate_tree(hcache / 'jit', age=OLD_TS)
        _make_file(hcache / f'sccache/fresh-{hname}.o', age=FRESH_TS)
        _backdate_tree(hcache / 'sccache', age=FRESH_TS)

    serving_container = _container_obj(
        'a' * 64,
        'cuteafd-serve',
        running=True,
        cmd=['cuteafd', 'serve'],
        extra_mounts=[
            (r_mounted, '/mounted-build'),
            (root / 'export-cache', '/export-cache'),
        ],
    )
    fake_dk_raptor = _make_fake_docker(
        cluster['tmp'] / 'dk_ab_raptor', cluster['tmp'] / 'dk_ab_raptor.json', [serving_container],
    )
    fake_dk_remote = _make_fake_docker(
        cluster['tmp'] / 'dk_ab_remote', cluster['tmp'] / 'dk_ab_remote.json', [],
    )
    argv_log = cluster['tmp'] / 'ps_allow_busy_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_ab', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    remote_calls: list[str] = []

    def run_remote(host: str, payload: dict, _timeout: int) -> dict:
        remote_calls.append(host)
        return agent.run_host_agent({
            **payload, 'cache_root': str(cluster['remote_caches'][host]), 'docker_bin': str(fake_dk_remote),
        })

    # Hold live /proc open fds on builds/proc-busy AND cargo-home/proc_open.lock.
    ready_p1 = cluster['tmp'] / 'p1.ready'
    ready_p2 = cluster['tmp'] / 'p2.ready'
    holder_code = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "f = open(sys.argv[1], 'rb')\n"
        "Path(sys.argv[2]).write_text('ok')\n"
        "time.sleep(60)\n"
    )
    p1 = subprocess.Popen([sys.executable, '-c', holder_code, str(r_proc_file), str(ready_p1)])
    p2 = subprocess.Popen([sys.executable, '-c', holder_code, str(r_cargo_file), str(ready_p2)])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not (ready_p1.exists() and ready_p2.exists()):
            time.sleep(0.02)
        assert ready_p1.exists() and ready_p2.exists()
        cluster['expose_pid'](p1.pid)
        cluster['expose_pid'](p2.pid)
        # Re-backdate after opening so protection comes strictly from live /proc open fds!
        _backdate_tree(r_proc_dir, age=OLD_TS)
        _backdate_tree(root / 'cargo-home', age=OLD_TS)

        # 1. Default allow_busy=False STILL skips ostrich, cassowary, kakapo (zero SSH) & blocks raptor build-caches!
        remote_calls.clear()
        ec_def_s, rep_def_s = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'],
            hosts_spec='raptor,ostrich,cassowary,kakapo',
            cleanup_class='scraps', apply=False, now_utc=FIXED_NOW,
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk_raptor),
        )
        assert ec_def_s == 0, rep_def_s
        assert rep_def_s['allow_busy'] is False
        by_def_s = {h['host']: h for h in rep_def_s['hosts']}
        assert by_def_s['ostrich']['status'] == 'skipped'
        assert by_def_s['ostrich']['skip_reason'] == 'serving_lease_held'
        assert by_def_s['cassowary']['status'] == 'skipped'
        assert by_def_s['cassowary']['skip_reason'] == 'exclusive_lease_held'
        assert by_def_s['kakapo']['status'] == 'skipped'
        assert by_def_s['kakapo']['skip_reason'] == 'exclusive_lease_queued'
        assert remote_calls == []

        ec_def_bc, rep_def_bc = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'],
            hosts_spec='raptor,ostrich,cassowary,kakapo',
            cleanup_class='build-caches', no_kache=True, apply=False, now_utc=FIXED_NOW,
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk_raptor),
        )
        assert ec_def_bc == 0, rep_def_bc
        assert rep_def_bc['allow_busy'] is False
        by_def_bc = {h['host']: h for h in rep_def_bc['hosts']}
        assert by_def_bc['raptor']['candidates'] == []
        assert by_def_bc['ostrich']['status'] == 'skipped'
        assert by_def_bc['cassowary']['status'] == 'skipped'
        assert by_def_bc['kakapo']['status'] == 'skipped'
        assert remote_calls == []

        # 2. allow_busy=True for --class scraps (--plan + --apply --plan-in):
        #    ZERO peerswarm resource hold calls; cleans idle scraps on ALL 4 hosts; keeps live/recent/mounted/job items!
        if argv_log.exists():
            argv_log.unlink()
        remote_calls.clear()
        scraps_plan = cluster['tmp'] / 'allow_busy_scraps_plan.json'
        ec_sp, rep_sp = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'],
            hosts_spec='raptor,ostrich,cassowary,kakapo',
            cleanup_class='scraps', allow_busy=True, apply=False,
            plan_out=scraps_plan, now_utc=FIXED_NOW,
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: list(systemd_refs),
            docker_bin=str(fake_dk_raptor),
        )
        assert ec_sp == 0, rep_sp
        assert rep_sp['allow_busy'] is True
        assert json.loads(scraps_plan.read_text(encoding='utf-8'))['allow_busy'] is True
        assert set(remote_calls) == {'ostrich', 'cassowary', 'kakapo'}
        assert not argv_log.exists(), f'peerswarm CLI must not be called under allow_busy=True: {argv_log.read_text()}'
        for h in rep_sp['hosts']:
            assert h['status'] == 'ok', h
            assert h['host_lease'] == {'skipped_allow_busy': True}

        ec_sa, rep_sa = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'],
            hosts_spec='raptor,ostrich,cassowary,kakapo',
            cleanup_class='scraps', allow_busy=True, apply=True, actor='operator-ui',
            plan_in=scraps_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: list(systemd_refs),
            docker_bin=str(fake_dk_raptor),
        )
        assert ec_sa == 0, rep_sa
        assert rep_sa['allow_busy'] is True
        assert not argv_log.exists(), f'peerswarm CLI must not be called on allow_busy apply: {argv_log.read_text()}'
        for h in rep_sa['hosts']:
            assert h['status'] == 'ok', h
            assert h['host_lease'] == {'skipped_allow_busy': True}
        # Idle scraps removed on ALL 4 busy hosts!
        assert not r_idle.exists()
        assert not (ostrich_cache / 'builds/old-idle-ostrich').exists()
        assert not (cass_cache / 'builds/old-idle-cassowary').exists()
        assert not (kakapo_cache / 'builds/old-idle-kakapo').exists()
        # All live/protected scraps KEPT!
        assert r_proc_file.is_file()
        assert (r_mounted / 'model.bin').is_file()
        assert (active_job_dir / 'weights.bin').is_file()
        assert (r_systemd / 'unit.bin').is_file()
        assert (r_fresh / 'tmp.bin').is_file()
        assert (ostrich_cache / 'builds/fresh-ostrich/blob').is_file()
        assert (cass_cache / 'builds/fresh-cassowary/blob').is_file()
        assert (kakapo_cache / 'builds/fresh-kakapo/blob').is_file()
        # Audit trail reflects allow_busy=True.
        audit_rows = [json.loads(line) for line in (root / 'cache-gc-audit.jsonl').read_text().splitlines()]
        assert any(r.get('event') == 'gc.host_summary' and r.get('allow_busy') is True for r in audit_rows)
        assert 'allow_busy=true' in (root / 'cache-gc.log').read_text(encoding='utf-8')

        # 3. allow_busy=True for --class build-caches (--plan + --apply --plan-in):
        #    ZERO peerswarm resource hold calls; cleans idle jit on ALL 4 hosts; keeps recent/mounted/proc stores!
        bc_plan = cluster['tmp'] / 'allow_busy_bc_plan.json'
        ec_bp, rep_bp = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'],
            hosts_spec='raptor,ostrich,cassowary,kakapo',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
            plan_out=bc_plan, now_utc=FIXED_NOW,
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk_raptor),
        )
        assert ec_bp == 0, rep_bp
        assert rep_bp['allow_busy'] is True
        assert not argv_log.exists(), f'peerswarm CLI must not be called on allow_busy bc plan: {argv_log.read_text()}'
        by_bp = {h['host']: h for h in rep_bp['hosts']}
        for hname in ('raptor', 'ostrich', 'cassowary', 'kakapo'):
            assert by_bp[hname]['status'] == 'ok', by_bp[hname]
            assert by_bp[hname]['host_lease'] == {'skipped_allow_busy': True}
            assert [c['rel'] for c in by_bp[hname]['candidates']] == ['jit']
        r_bc_kept = {k['rel']: k['reasons'] for k in by_bp['raptor']['kept'] if k['kind'] == 'build_cache'}
        assert 'within_grace_window' in r_bc_kept['sccache']
        assert any('mounted_by_container' in r for r in r_bc_kept['export-cache'])
        assert any('in_use_by_process' in r for r in r_bc_kept['cargo-home'])

        ec_ba, rep_ba = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'],
            hosts_spec='raptor,ostrich,cassowary,kakapo',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True, actor='operator-ui',
            plan_in=bc_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            remote_runner=run_remote, pr_commits_loader=lambda: {},
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk_raptor),
        )
        assert ec_ba == 0, rep_ba
        assert rep_ba['allow_busy'] is True
        assert rep_ba['totals']['removed_build_caches'] == 4
        assert not argv_log.exists(), f'peerswarm CLI must not be called on allow_busy bc apply: {argv_log.read_text()}'
        for h in rep_ba['hosts']:
            assert h['status'] == 'ok', h
            assert h['host_lease'] == {'skipped_allow_busy': True}
        # Idle jit stores emptied across ALL 4 busy hosts (keeping top dir intact).
        for hcache in (root, ostrich_cache, cass_cache, kakapo_cache):
            assert (hcache / 'jit').is_dir() and list((hcache / 'jit').iterdir()) == []
        # Recent, mounted, and /proc-open build-cache stores STILL KEPT!
        assert (root / 'sccache/fresh.o').is_file()
        assert (root / 'export-cache/mounted.bin').is_file()
        assert r_cargo_file.is_file()
        assert (ostrich_cache / 'sccache/fresh-ostrich.o').is_file()
        assert (cass_cache / 'sccache/fresh-cassowary.o').is_file()
        assert (kakapo_cache / 'sccache/fresh-kakapo.o').is_file()

        # 4. allow_busy=True for --class all with kache on busy host (raptor holding export-mem):
        #    evicts kache via CLI and removes idle scrap with ZERO peerswarm resource hold calls!
        arch = agent._host_arch()
        _make_file(root / f'kache/{arch}/blob', age=OLD_TS)
        all_scrap = _make_file(root / 'builds/old-all-scrap/x.bin', age=OLD_TS).parent
        _backdate_tree(all_scrap, age=OLD_TS)
        fake_kache = root / 'tools' / arch / 'kache'
        fake_kache.parent.mkdir(parents=True, exist_ok=True)
        fake_kache.write_text(textwrap.dedent(f"""\
            #!{sys.executable}
            import json, sys
            args = sys.argv[1:]
            if args[:1] == ['list']:
                print(json.dumps({{'entries': [
                    {{'key': 'old1', 'size': 250000000, 'last_accessed': '2026-12-08 00:00:00'}},
                ]}}))
                sys.exit(0)
            if args[:1] == ['stats']:
                print(json.dumps({{'disk': {{'disk_private_bytes': 250000000, 'cloned_into_targets_bytes': 0}}}}))
                sys.exit(0)
            if args[:1] == ['gc']:
                print(json.dumps({{'success': True, 'disk_bytes_reclaimed': 250000000, 'entries_dropped': 1, 'skipped': 0}}))
                sys.exit(0)
            sys.exit(2)
        """), encoding='utf-8')
        fake_kache.chmod(0o755)
        all_plan = cluster['tmp'] / 'allow_busy_all_plan.json'
        ec_ap, rep_ap = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='all', allow_busy=True, apply=False,
            plan_out=all_plan, now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: list(systemd_refs), docker_bin=str(fake_dk_raptor),
        )
        assert ec_ap == 0, rep_ap
        assert {c['kind'] for c in rep_ap['hosts'][0]['candidates']} == {'build', 'kache'}
        ec_aa, rep_aa = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='all', allow_busy=True, apply=True, actor='operator-ui',
            plan_in=all_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=3),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: list(systemd_refs), docker_bin=str(fake_dk_raptor),
        )
        assert ec_aa == 0, rep_aa
        assert not all_scrap.exists()
        assert rep_aa['totals']['removed_build_caches'] == 1
        assert rep_aa['totals']['reclaimed_bytes_allocated'] >= 250_000_000
        assert not argv_log.exists(), f'peerswarm CLI must not be called on allow_busy all: {argv_log.read_text()}'

        # 5. work/gc.lock concurrency lock is STILL preserved under allow_busy=True!
        lock_target = _make_file(root / 'builds/old-lock-guarded/x.bin', age=OLD_TS).parent
        _backdate_tree(lock_target, age=OLD_TS)
        work_gc_lock = cluster['db'].parent / 'gc.lock'
        ready_lk = cluster['tmp'] / 'gclock.ready'
        lock_holder_code = (
            "import fcntl, sys, time\n"
            "from pathlib import Path\n"
            "f = open(sys.argv[1], 'a')\n"
            "fcntl.flock(f, fcntl.LOCK_EX)\n"
            "Path(sys.argv[2]).write_text('locked')\n"
            "time.sleep(60)\n"
        )
        p_lk = subprocess.Popen([sys.executable, '-c', lock_holder_code, str(work_gc_lock), str(ready_lk)])
        try:
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline and not ready_lk.exists():
                time.sleep(0.02)
            assert ready_lk.exists()
            ec_lk, rep_lk = mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'],
                hosts_spec='raptor', cleanup_class='scraps', allow_busy=True, apply=True,
                actor='operator-ui', now_utc=FIXED_NOW,
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
                systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_raptor),
            )
            assert ec_lk == 0, rep_lk
            assert rep_lk['hosts'][0]['status'] == 'lock_busy'
            assert rep_lk['hosts'][0]['skip_reason'] == 'peerswarm_gc_lock_held'
            assert (lock_target / 'x.bin').is_file()
        finally:
            p_lk.terminate()
            p_lk.wait(timeout=5)
    finally:
        for proc in (p1, p2):
            proc.terminate()
            proc.wait(timeout=5)


def test_allow_busy_conflicts_with_required_locks_fails_closed(relatime_cluster, monkeypatch):
    """allow_busy=True + CACHE_GC_REQUIRED_LOCKS MUST fail closed immediately before touching any host
    (status='error', skip_reason='allow_busy_conflicts_required_locks', exit 2, zero SSH, zero deletions)."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    maxq_cache = cluster['remote_caches']['maxq']
    idle_raptor = _make_file(root / 'builds/old-conflict-raptor/a.bin', age=OLD_TS).parent
    _backdate_tree(idle_raptor, age=OLD_TS)
    _make_file(root / 'jit/old-conflict.cubin', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)
    idle_maxq = _make_file(maxq_cache / 'builds/old-conflict-maxq/b.bin', age=OLD_TS).parent
    _backdate_tree(idle_maxq, age=OLD_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_conf', cluster['tmp'] / 'dk_conf.json', [])
    argv_log = cluster['tmp'] / 'ps_conf_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_conf', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    # Generate a valid allow_busy=True build-caches plan first while CACHE_GC_REQUIRED_LOCKS is unset.
    bc_plan = cluster['tmp'] / 'conf_bc_plan.json'
    ec_p, _ = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=bc_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0

    remote_calls: list[str] = []
    local_calls: list[dict] = []

    def fail_if_remote(host: str, payload: dict, _timeout: int) -> dict:
        remote_calls.append(host)
        raise AssertionError(f'remote runner must not be called on required_locks conflict ({host})')

    def fail_if_local(payload: dict) -> dict:
        local_calls.append(payload)
        raise AssertionError('local runner must not be called on required_locks conflict')

    monkeypatch.setenv('CACHE_GC_REQUIRED_LOCKS', 'build,export-mem,cpu-gate')

    # Verify across --plan (scraps), --apply (scraps), and --apply --plan-in (build-caches).
    cases = [
        ('plan_scraps', 'raptor,maxq', 'scraps', False, None),
        ('apply_scraps', 'raptor,maxq', 'scraps', True, None),
        ('apply_bc', 'raptor', 'build-caches', True, bc_plan),
    ]
    for label, hosts_spec, cls, do_apply, p_in in cases:
        if argv_log.exists():
            argv_log.unlink()
        out_file = cluster['tmp'] / f'conf_out_{label}.json'
        ec, rep = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec=hosts_spec,
            cleanup_class=cls, no_kache=(cls == 'build-caches'),
            allow_busy=True, apply=do_apply, actor='operator-ui',
            plan_in=p_in, plan_out=out_file,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            remote_runner=fail_if_remote, local_runner=fail_if_local,
            pr_commits_loader=lambda: (_ for _ in ()).throw(AssertionError('pr loader should not run')),
            driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
            docker_bin=str(fake_dk),
        )
        assert ec == 2, (label, rep)
        assert rep['allow_busy'] is True
        assert rep['coordinator_pins_active'] is None
        assert rep['open_pr_commits_count'] is None
        assert rep['liveness'] == {
            'active_jobs': None,
            'active_tickets': None,
            'exclusive_hosts': None,
        }
        assert rep['totals']['hosts_error'] == len(hosts_spec.split(','))
        human = mh.format_human_report(rep)
        assert '(not inspected)' in human
        assert 'Coordinator pins: active=not inspected' in human
        for h in rep['hosts']:
            assert h['status'] == 'error', (label, h)
            assert h['skip_reason'] == 'allow_busy_conflicts_required_locks', (label, h)
            assert h['exit_code'] == 2
            assert h['ssh_invoked'] is False
            assert h['removed'] == []
            assert 'CACHE_GC_REQUIRED_LOCKS' in h['error']
        written = json.loads(out_file.read_text(encoding='utf-8'))
        assert written['allow_busy'] is True
        assert written['coordinator_pins_active'] is None
        assert written['liveness'] == {
            'active_jobs': None,
            'active_tickets': None,
            'exclusive_hosts': None,
        }
        assert written['hosts'][0]['skip_reason'] == 'allow_busy_conflicts_required_locks'
        assert remote_calls == []
        assert local_calls == []
        assert not argv_log.exists()

    # CLI verification too!
    cli_out = cluster['tmp'] / 'conf_cli_out.json'
    cli_env = cluster['cli_env'](
        docker_bin=fake_dk,
        peerswarm_bin=logged_ps,
        extra={'CACHE_GC_REQUIRED_LOCKS': 'build,export-mem,cpu-gate'},
    )
    proc = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'raptor', '--no-placement-prune',
            '--class', 'scraps', '--allow-busy', '--apply', '--actor', 'operator-ui',
            '--plan-out', str(cli_out), '--json',
        ],
        capture_output=True, text=True, env=cli_env, timeout=30,
    )
    assert proc.returncode == 2, proc.stderr
    cli_rep = json.loads(proc.stdout)
    assert cli_rep['allow_busy'] is True
    assert cli_rep['coordinator_pins_active'] is None
    assert cli_rep['liveness'] == {
        'active_jobs': None,
        'active_tickets': None,
        'exclusive_hosts': None,
    }
    assert cli_rep['hosts'][0]['status'] == 'error'
    assert cli_rep['hosts'][0]['skip_reason'] == 'allow_busy_conflicts_required_locks'
    assert json.loads(cli_out.read_text(encoding='utf-8'))['hosts'][0]['skip_reason'] == 'allow_busy_conflicts_required_locks'
    # Zero deletions across all cases!
    assert (idle_raptor / 'a.bin').is_file()
    assert (root / 'jit/old-conflict.cubin').is_file()
    assert (idle_maxq / 'b.bin').is_file()


def test_allow_busy_plan_in_binding_enforced(relatime_cluster, monkeypatch):
    """--apply --plan-in MUST strictly bind allow_busy between plan and apply (fail closed, zero deletions)."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)
    idle_dir = _make_file(root / 'builds/old-bind-target/a.bin', age=OLD_TS).parent
    _backdate_tree(idle_dir, age=OLD_TS)
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_bind', cluster['tmp'] / 'dk_bind.json', [])

    plan_default = cluster['tmp'] / 'plan_default.json'
    plan_busy = cluster['tmp'] / 'plan_busy.json'
    ec_d, rep_d = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', allow_busy=False, apply=False,
        plan_out=plan_default, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_d == 0 and rep_d['allow_busy'] is False
    ec_b, rep_b = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', allow_busy=True, apply=False,
        plan_out=plan_busy, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_b == 0 and rep_b['allow_busy'] is True

    # 1. allow_busy=False plan applied with allow_busy=True -> ConfigError, zero deletions!
    with pytest.raises(mh.ConfigError, match='--allow-busy mismatch'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=True, apply=True, actor='operator-ui',
            plan_in=plan_default, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    assert (idle_dir / 'a.bin').is_file()

    # 2. allow_busy=True plan applied with allow_busy=False -> ConfigError, zero deletions!
    with pytest.raises(mh.ConfigError, match='--allow-busy mismatch'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=False, apply=True, actor='operator-ui',
            plan_in=plan_busy, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    assert (idle_dir / 'a.bin').is_file()

    # 3. Malformed non-boolean allow_busy in plan file fails closed!
    bad_plan = cluster['tmp'] / 'plan_bad_allow_busy.json'
    bad_doc = json.loads(plan_default.read_text(encoding='utf-8'))
    bad_doc['allow_busy'] = 'false'
    bad_plan.write_text(json.dumps(bad_doc), encoding='utf-8')
    with pytest.raises(mh.ConfigError, match='invalid allow_busy'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=False, apply=True, actor='operator-ui',
            plan_in=bad_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    assert (idle_dir / 'a.bin').is_file()

    # 4. Legacy plan without allow_busy key defaults to False: rejected by allow_busy=True, accepted by allow_busy=False.
    legacy_plan = cluster['tmp'] / 'plan_legacy_no_key.json'
    legacy_doc = json.loads(plan_default.read_text(encoding='utf-8'))
    legacy_doc.pop('allow_busy', None)
    legacy_plan.write_text(json.dumps(legacy_doc), encoding='utf-8')
    with pytest.raises(mh.ConfigError, match='--allow-busy mismatch'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=True, apply=True, actor='operator-ui',
            plan_in=legacy_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    assert (idle_dir / 'a.bin').is_file()

    # 5. CLI mismatch exits 2 with zero deletions!
    cli_env = cluster['cli_env'](docker_bin=fake_dk)
    cli_env.pop('CACHE_GC_REQUIRED_LOCKS', None)
    proc_mm = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'raptor', '--no-placement-prune',
            '--apply', '--allow-busy', '--plan-in', str(plan_default), '--actor', 'operator-ui',
        ],
        capture_output=True, text=True, env=cli_env, timeout=30,
    )
    assert proc_mm.returncode == 2
    assert '--allow-busy mismatch' in proc_mm.stderr
    assert (idle_dir / 'a.bin').is_file()

    # 6. Matching legacy plan under allow_busy=False succeeds cleanly.
    ec_leg, rep_leg = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', allow_busy=False, apply=True, actor='operator-ui',
        plan_in=legacy_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_leg == 0, rep_leg
    assert rep_leg['allow_busy'] is False
    assert not idle_dir.exists()


def test_allow_busy_cli_help_parsing_and_remote_driver_attribution(relatime_cluster, monkeypatch):
    """CLI --help documents --allow-busy, argparse passes it through cleanly, single-host flags
    reject it, and PeerSwarm remote-driver attribution accepts --allow-busy on gc/disk jobs."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    # 1. --help documents --allow-busy and its preserved safety checks.
    help_proc = subprocess.run(
        [sys.executable, str(SCRIPT), '--help'],
        capture_output=True, text=True, env=cluster['cli_env'](), timeout=30,
    )
    assert help_proc.returncode == 0
    assert '--allow-busy' in help_proc.stdout
    for needle in ('/proc', 'O_NOFOLLOW', 'gc.lock'):
        assert needle in help_proc.stdout

    # 2. Single-host-only flags (--dry-run, --check-pins) reject --allow-busy cleanly.
    for bad_args in (['--allow-busy', '--dry-run'], ['--allow-busy', '--check-pins']):
        bad_proc = subprocess.run(
            [sys.executable, str(SCRIPT), '--root', str(root), *bad_args],
            capture_output=True, text=True, env=cluster['cli_env'](), timeout=30,
        )
        assert bad_proc.returncode != 0

    # 3. End-to-end CLI --allow-busy --plan and --apply --plan-in on a host with a held exclusive=1 lock!
    now_real = dt.datetime.now(dt.timezone.utc).timestamp()
    d_old = _make_file(root / 'builds/cli-allow-busy-old/blob', age=now_real - 72 * 3600).parent
    _backdate_tree(d_old, age=now_real - 72 * 3600)
    d_fresh = _make_file(root / 'builds/cli-allow-busy-fresh/blob', age=now_real - 1800).parent
    _backdate_tree(d_fresh, age=now_real - 1800)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"build\"]', 1, 'held', 'codex', 'exclusive-build', 'cargo build')"
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cli_ab', cluster['tmp'] / 'dk_cli_ab.json', [])
    argv_log = cluster['tmp'] / 'ps_cli_ab_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_cli_ab', cluster['db'], argv_log=argv_log)
    cli_env = cluster['cli_env'](docker_bin=fake_dk, peerswarm_bin=logged_ps)
    cli_env.pop('CACHE_GC_REQUIRED_LOCKS', None)

    plan_path = cluster['tmp'] / 'cli_ab_plan.json'
    p_plan = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'local', '--no-placement-prune',
            '--allow-busy', '--plan', '--plan-out', str(plan_path), '--json',
        ],
        capture_output=True, text=True, env=cli_env, timeout=60,
    )
    assert p_plan.returncode == 0, (p_plan.stdout, p_plan.stderr)
    plan_doc = json.loads(p_plan.stdout)
    assert plan_doc['allow_busy'] is True
    assert plan_doc['hosts'][0]['status'] == 'ok'
    assert plan_doc['hosts'][0]['host_lease'] == {'skipped_allow_busy': True}
    assert [c['rel'] for c in plan_doc['hosts'][0]['candidates']] == ['builds/cli-allow-busy-old']
    assert not argv_log.exists()

    p_apply = subprocess.run(
        [
            sys.executable, str(SCRIPT),
            '--root', str(root),
            '--peerswarm-config', str(cluster['config']),
            '--peerswarm-db', str(cluster['db']),
            '--hosts', 'local', '--no-placement-prune',
            '--allow-busy', '--apply', '--plan-in', str(plan_path), '--actor', 'operator-ui', '--json',
        ],
        capture_output=True, text=True, env=cli_env, timeout=60,
    )
    assert p_apply.returncode == 0, (p_apply.stdout, p_apply.stderr)
    apply_doc = json.loads(p_apply.stdout)
    assert apply_doc['allow_busy'] is True
    assert apply_doc['hosts'][0]['status'] == 'ok'
    assert apply_doc['hosts'][0]['host_lease'] == {'skipped_allow_busy': True}
    assert not d_old.exists()
    assert (d_fresh / 'blob').is_file()
    assert not argv_log.exists()

    # 4. Remote-driver attribution accepts --allow-busy on gc/disk jobs (and rejects duplicate --allow-busy).
    inv = mh.load_cluster_inventory(cluster['config'])
    repo_q = shlex.quote(str(cluster['repo']))
    ps_q = shlex.quote(str(cluster['peerswarm_bin']))
    assert mh._parse_peerswarm_remote_driver_targets(
        jhost='raptor', jlocks=[], jname='host-gc-apply-maxq-ab000001',
        jcmd=(
            f'{ps_q} --root {repo_q} gc --apply --allow-busy --host maxq '
            '--kinds scraps --older-than-hours 24 --request ab000001 --actor operator-ui'
        ),
        inventory=inv, resolved_peerswarm_bin=str(cluster['peerswarm_bin']),
    ) == ('maxq',)
    assert mh._parse_peerswarm_remote_driver_targets(
        jhost='raptor', jlocks=[], jname='host-gc-plan-kakapo',
        jcmd=(
            f'{ps_q} --root {repo_q} gc --plan --allow-busy --host kakapo '
            '--kinds scraps --older-than-hours 24 --actor operator-ui --out /tmp/k.json'
        ),
        inventory=inv, resolved_peerswarm_bin=str(cluster['peerswarm_bin']),
    ) == ('kakapo',)
    assert mh._parse_peerswarm_remote_driver_targets(
        jhost='raptor', jlocks=[], jname='host-storage-maxq',
        jcmd=f'{ps_q} --root {repo_q} disk --scan-out /tmp/mq.json --host maxq --allow-busy',
        inventory=inv, resolved_peerswarm_bin=str(cluster['peerswarm_bin']),
    ) == ('maxq',)
    assert mh._parse_peerswarm_remote_driver_targets(
        jhost='raptor', jlocks=[], jname='host-gc-apply-maxq-dupab',
        jcmd=(
            f'{ps_q} --root {repo_q} gc --apply --allow-busy --allow-busy --host maxq '
            '--kinds scraps --older-than-hours 24 --request dupab001 --actor operator-ui'
        ),
        inventory=inv, resolved_peerswarm_bin=str(cluster['peerswarm_bin']),
    ) is None


def test_allow_busy_between_plan_and_apply_protects_new_fd_and_new_job(relatime_cluster, monkeypatch):
    """Review #1884 I2a: Under --allow-busy, entries that become live BETWEEN --plan and --apply --plan-in
    (new open fd in /proc OR new running PeerSwarm job) MUST be KEPT, while truly dead entries are REMOVED."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    # Mark raptor busy with an exclusive=1 PeerSwarm ticket so --allow-busy genuinely bypasses the host lease.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"build\"]', 1, 'held', 'codex', 'exclusive-build', 'cargo build')"
    )
    conn.commit()
    conn.close()

    dir_fd = _make_file(root / 'builds/old-idle-fd/artifact.bin', age=OLD_TS).parent
    dir_job = _make_file(root / 'builds/old-idle-job/artifact.bin', age=OLD_TS).parent
    dir_dead = _make_file(root / 'builds/old-idle-truly-dead/artifact.bin', age=OLD_TS).parent
    for d in (dir_fd, dir_job, dir_dead):
        _backdate_tree(d, age=OLD_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_btwn', cluster['tmp'] / 'dk_btwn.json', [])
    argv_log = cluster['tmp'] / 'ps_btwn_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_btwn', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    # 1. --plan --allow-busy finds ALL THREE idle directories eligible.
    plan_path = cluster['tmp'] / 'between_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='scraps', allow_busy=True, apply=False,
        plan_out=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    assert rep_p['hosts'][0]['host_lease'] == {'skipped_allow_busy': True}
    planned_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
    assert planned_rels == {
        'builds/old-idle-fd',
        'builds/old-idle-job',
        'builds/old-idle-truly-dead',
    }
    assert not argv_log.exists()

    # 2. BETWEEN --plan and --apply --plan-in:
    #    (a) open a real file descriptor inside builds/old-idle-fd (kept open across apply), AND
    #    (b) insert a new running PeerSwarm job referencing builds/old-idle-job.
    ready_fd = cluster['tmp'] / 'btwn_fd.ready'
    fd_holder_code = (
        "import pathlib, sys, time\n"
        "f = open(sys.argv[1], 'rb')\n"
        "pathlib.Path(sys.argv[2]).write_text('open')\n"
        "time.sleep(60)\n"
    )
    p_fd = subprocess.Popen([
        sys.executable, '-c', fd_holder_code, str(dir_fd / 'artifact.bin'), str(ready_fd),
    ])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_fd.exists():
            assert p_fd.poll() is None
            time.sleep(0.02)
        assert ready_fd.exists()
        _backdate_tree(dir_fd, age=OLD_TS)
        cluster['expose_pid'](p_fd.pid)

        conn = sqlite3.connect(str(cluster['db']))
        conn.execute(
            "INSERT INTO jobs (name, unit_name, host, peer_id, workdir, locks_json, command, status) "
            "VALUES ('late-build-job', 'late.service', 'raptor', 'claude', ?, '[\"build\"]', 'cargo test', 'running')",
            (str(dir_job),),
        )
        conn.commit()
        conn.close()

        # 3. --apply --plan-in --allow-busy MUST keep both newly-live entries and delete ONLY truly-dead!
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=True, apply=True, actor='operator-ui',
            plan_in=plan_path, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_a == 0, rep_a
        assert rep_a['hosts'][0]['host_lease'] == {'skipped_allow_busy': True}
        assert not argv_log.exists()

        assert (dir_fd / 'artifact.bin').is_file()
        assert (dir_job / 'artifact.bin').is_file()
        assert not dir_dead.exists()

        kept_by_rel = {k['rel']: k for k in rep_a['hosts'][0]['kept']}
        assert any('in_use_by_process' in r for r in kept_by_rel['builds/old-idle-fd']['reasons'])
        assert any('referenced_by_active_job' in r for r in kept_by_rel['builds/old-idle-job']['reasons'])
        removed_rels = [r['rel'] for r in rep_a['hosts'][0]['removed']]
        assert removed_rels == ['builds/old-idle-truly-dead']
    finally:
        p_fd.terminate()
        p_fd.wait(timeout=5)


def test_allow_busy_protects_held_wip_locks_and_running_wip_container(relatime_cluster, monkeypatch):
    """Review #1884 I2b: Under --allow-busy, held WIP build/instance flocks (.build.lock and
    builds/.cuteafd-*-wip-*.lock — including a lock acquired between plan and apply) AND running
    WIP containers with active processes MUST be KEPT, while truly idle unlocked ones are removed."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"build\"]', 1, 'held', 'codex', 'exclusive-wip', 'wip.sh')"
    )
    conn.commit()
    conn.close()

    dirs: dict[str, Path] = {}
    for inst in ('locked-root', 'locked-inst', 'live-running', 'becomes-locked', 'dead-unlocked'):
        d = root / 'builds' / f'wip-{inst}'
        _make_file(d / 'slots/s1/META.json', age=OLD_TS)
        _backdate_tree(d, age=OLD_TS)
        dirs[inst] = d

    _make_file(dirs['locked-root'] / '.build.lock', age=OLD_TS, content=b'')
    _make_file(root / 'builds/.cuteafd-coordinator-wip-locked-inst.lock', age=OLD_TS, content=b'')
    _make_file(dirs['becomes-locked'] / '.build.lock', age=OLD_TS, content=b'')
    _make_file(dirs['dead-unlocked'] / '.build.lock', age=OLD_TS, content=b'')
    _make_file(root / 'builds/.cuteafd-coordinator-wip-dead-unlocked.lock', age=OLD_TS, content=b'')
    for d in dirs.values():
        os.utime(d, (OLD_TS, OLD_TS))

    c_ts = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    containers = [
        _container_obj('1' * 64, 'cuteafd-coordinator-wip-locked-root', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['locked-root'], wip_instance='locked-root'),
        _container_obj('2' * 64, 'cuteafd-coordinator-wip-locked-inst', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['locked-inst'], wip_instance='locked-inst'),
        _container_obj('3' * 64, 'cuteafd-coordinator-wip-live-running', running=True, created=c_ts, started=c_ts, wip_mount=dirs['live-running'], wip_instance='live-running'),
        _container_obj('4' * 64, 'cuteafd-coordinator-wip-becomes-locked', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['becomes-locked'], wip_instance='becomes-locked'),
        _container_obj('5' * 64, 'cuteafd-coordinator-wip-dead-unlocked', running=False, created=c_ts, started=c_ts, finished=c_ts, wip_mount=dirs['dead-unlocked'], wip_instance='dead-unlocked'),
    ]
    top_map = {
        '3' * 64: [0, 'PID PPID COMMAND COMMAND\n20 1 sleep sleep infinity\n21 20 cargo cargo build --release\n'],
    }
    dk_state = cluster['tmp'] / 'dk_ab_wip.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_ab_wip_bin', dk_state, containers, top_map=top_map)
    argv_log = cluster['tmp'] / 'ps_ab_wip_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_ab_wip', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    lock_script = (
        'import fcntl, os, pathlib, sys, time\n'
        'fds = []\n'
        'for p in sys.argv[2:]:\n'
        '    fd = os.open(p, os.O_RDWR)\n'
        '    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        '    fds.append(fd)\n'
        'pathlib.Path(sys.argv[1]).write_text("locked")\n'
        'time.sleep(120)\n'
    )
    ready_pre = cluster['tmp'] / 'ab_wip_pre.ready'
    p_pre = subprocess.Popen([
        sys.executable, '-c', lock_script, str(ready_pre),
        str(dirs['locked-root'] / '.build.lock'),
        str(root / 'builds/.cuteafd-coordinator-wip-locked-inst.lock'),
    ])
    p_mid = None
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_pre.exists():
            assert p_pre.poll() is None
            time.sleep(0.02)
        assert ready_pre.exists()

        # 1. --plan --allow-busy keeps locked-root, locked-inst, and live-running; plans becomes-locked & dead-unlocked.
        plan_path = cluster['tmp'] / 'ab_wip_plan.json'
        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=True, apply=False,
            plan_out=plan_path, now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_p == 0, rep_p
        cand_targets = {c['target'] for c in rep_p['hosts'][0]['candidates']}
        assert 'cuteafd-coordinator-wip-becomes-locked' in cand_targets
        assert 'cuteafd-coordinator-wip-dead-unlocked' in cand_targets
        assert 'cuteafd-coordinator-wip-locked-root' not in cand_targets
        assert 'cuteafd-coordinator-wip-locked-inst' not in cand_targets
        assert 'cuteafd-coordinator-wip-live-running' not in cand_targets
        kept_plan = {k['target']: k['reasons'] for k in rep_p['hosts'][0]['kept']}
        assert any('locked by active wip build' in r for r in kept_plan['cuteafd-coordinator-wip-locked-root'])
        assert any('locked by active wip build' in r for r in kept_plan['cuteafd-coordinator-wip-locked-inst'])
        assert any('active_container_processes' in r for r in kept_plan['cuteafd-coordinator-wip-live-running'])

        # 2. BETWEEN plan and apply, acquire a real flock on wip-becomes-locked/.build.lock (NOT exposed in /proc).
        ready_mid = cluster['tmp'] / 'ab_wip_mid.ready'
        p_mid = subprocess.Popen([
            sys.executable, '-c', lock_script, str(ready_mid),
            str(dirs['becomes-locked'] / '.build.lock'),
        ])
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_mid.exists():
            assert p_mid.poll() is None
            time.sleep(0.02)
        assert ready_mid.exists()

        # 3. --apply --plan-in --allow-busy MUST keep ALL locked/running WIP containers & roots,
        #    removing ONLY dead-unlocked!
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='scraps', allow_busy=True, apply=True, actor='operator-ui',
            plan_in=plan_path, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_a == 0, rep_a
        assert not argv_log.exists()
        for survivor in ('locked-root', 'locked-inst', 'live-running', 'becomes-locked'):
            assert (dirs[survivor] / 'slots/s1/META.json').is_file(), survivor
        # Single pass removed dead-unlocked's container AND its unlocked build root while keeping all 4 survivors!
        assert not dirs['dead-unlocked'].exists()
        assert (root / 'builds/.cuteafd-coordinator-wip-dead-unlocked.lock').exists()
        dk_after = json.loads(dk_state.read_text(encoding='utf-8'))
        assert dk_after['removed'] == ['5' * 64]
        kept_apply = {k['target']: k['reasons'] for k in rep_a['hosts'][0]['kept']}
        assert any('locked by active wip build' in r for r in kept_apply['cuteafd-coordinator-wip-becomes-locked'])
        assert any('active_container_processes' in r for r in kept_apply['cuteafd-coordinator-wip-live-running'])
    finally:
        for proc in (p_mid, p_pre):
            if proc is not None:
                proc.terminate()
                proc.wait(timeout=5)


def test_allow_busy_cargo_home_package_cache_flock_protection(relatime_cluster, monkeypatch):
    """Review #1884 I1a + I2c: Non-blocking Cargo .package-cache flock check protects both
    cargo-home/<arch>/.package-cache and top-level cargo-home-x86_64/.package-cache with structured
    reason key cargo_package_cache_locked (and rechecked_cargo_package_cache_locked on mid-apply race),
    and refuses symlink lock files via O_NOFOLLOW."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"build\"]', 1, 'held', 'codex', 'exclusive-cargo', 'cargo build')"
    )
    conn.commit()
    conn.close()

    ch_lock = _make_file(root / 'cargo-home/x86_64/.package-cache', age=OLD_TS, content=b'')
    ch_crate = _make_file(root / 'cargo-home/x86_64/registry/serde-1.0.crate', age=OLD_TS, content=b'crate-bytes')
    _backdate_tree(root / 'cargo-home', age=OLD_TS)

    chx_lock = _make_file(root / 'cargo-home-x86_64/.package-cache', age=OLD_TS, content=b'')
    chx_crate = _make_file(root / 'cargo-home-x86_64/registry/tokio-1.0.crate', age=OLD_TS, content=b'crate-bytes-2')
    _backdate_tree(root / 'cargo-home-x86_64', age=OLD_TS)

    _make_file(root / 'jit/old-kernel.cubin', age=OLD_TS, content=b'cubin')
    _backdate_tree(root / 'jit', age=OLD_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_cargo', cluster['tmp'] / 'dk_cargo.json', [])
    argv_log = cluster['tmp'] / 'ps_cargo_argvs.jsonl'
    logged_ps = _make_fake_peerswarm(cluster['tmp'] / 'ps_cargo', cluster['db'], argv_log=argv_log)
    monkeypatch.setenv('PEERSWARM_BIN', str(logged_ps))

    # 1. Plan while unlocked: all 3 stores (cargo-home, cargo-home-x86_64, jit) are reclaimable.
    bc_plan = cluster['tmp'] / 'cargo_flock_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=bc_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    assert {c['rel'] for c in rep_p['hosts'][0]['candidates']} == {'cargo-home', 'cargo-home-x86_64', 'jit'}

    # 2. BETWEEN plan and apply, hold LOCK_EX on BOTH cargo-home/x86_64/.package-cache AND
    #    cargo-home-x86_64/.package-cache from another process (not exposed in /proc).
    lock_script = (
        'import fcntl, os, pathlib, sys, time\n'
        'fds = []\n'
        'for p in sys.argv[2:]:\n'
        '    fd = os.open(p, os.O_RDWR)\n'
        '    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
        '    fds.append(fd)\n'
        'pathlib.Path(sys.argv[1]).write_text("locked")\n'
        'time.sleep(120)\n'
    )
    ready = cluster['tmp'] / 'cargo_lock.ready'
    p_lk = subprocess.Popen([sys.executable, '-c', lock_script, str(ready), str(ch_lock), str(chx_lock)])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready.exists():
            assert p_lk.poll() is None
            time.sleep(0.02)
        assert ready.exists()

        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
            actor='operator-ui', plan_in=bc_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_a == 0, rep_a
        assert not argv_log.exists()
        # Both locked cargo-home stores KEPT with cargo_package_cache_locked and zero files deleted!
        assert ch_crate.is_file() and ch_lock.is_file()
        assert chx_crate.is_file() and chx_lock.is_file()
        # Unrelated idle jit store WAS cleared cleanly!
        assert (root / 'jit').is_dir() and list((root / 'jit').iterdir()) == []
        assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []
        kept_bc = {k['rel']: k for k in rep_a['hosts'][0]['kept'] if k['kind'] == 'build_cache'}
        assert 'cargo_package_cache_locked' in kept_bc['cargo-home']['reason_keys'], kept_bc['cargo-home']
        assert 'cargo_package_cache_locked' in kept_bc['cargo-home-x86_64']['reason_keys'], kept_bc['cargo-home-x86_64']
    finally:
        p_lk.terminate()
        p_lk.wait(timeout=5)

    # 3. Mid-Phase-3 race: lock acquired AFTER Phase 3's initial _plan_host_build_caches pass succeeds,
    #    right before Phase 3's per-candidate _acquire_cargo_package_cache_locks(hold=True) call!
    bc_plan2 = cluster['tmp'] / 'cargo_flock_plan2.json'
    ec_p2, rep_p2 = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=bc_plan2, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p2 == 0, rep_p2
    assert {c['rel'] for c in rep_p2['hosts'][0]['candidates']} == {'cargo-home', 'cargo-home-x86_64'}

    late_lock_fds: list[int] = []
    orig_inspect = agent._inspect_build_cache_mount_atime

    def lock_on_phase3_recheck(bc_dir: Path, *, st_dev: int | None = None):
        if st_dev is not None and bc_dir.name == 'cargo-home' and not late_lock_fds:
            lfd = os.open(ch_lock, os.O_RDWR)
            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            late_lock_fds.append(lfd)
        return orig_inspect(bc_dir, st_dev=st_dev)

    chx_lock_st_before = os.lstat(chx_lock)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(agent, '_inspect_build_cache_mount_atime', lock_on_phase3_recheck)
            ec_a2, rep_a2 = mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
                actor='operator-ui', plan_in=bc_plan2, now_utc=FIXED_NOW + dt.timedelta(minutes=3),
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
                systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
            )
        assert ec_a2 == 0, rep_a2
        assert ch_crate.is_file() and ch_lock.is_file()
        # cargo-home-x86_64 cleared its crate/registry while preserving .package-cache inode in place!
        assert (root / 'cargo-home-x86_64').is_dir()
        assert [p.name for p in (root / 'cargo-home-x86_64').iterdir()] == ['.package-cache']
        chx_lock_st_after = os.lstat(chx_lock)
        assert (chx_lock_st_after.st_dev, chx_lock_st_after.st_ino) == (
            chx_lock_st_before.st_dev, chx_lock_st_before.st_ino,
        )
        assert not chx_crate.exists()
        assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []
        kept_bc2 = {k['rel']: k for k in rep_a2['hosts'][0]['kept'] if k['kind'] == 'build_cache'}
        assert 'rechecked_cargo_package_cache_locked' in kept_bc2['cargo-home']['reason_keys'], kept_bc2['cargo-home']
    finally:
        for lfd in late_lock_fds:
            os.close(lfd)

    # 4. Symlink .package-cache MUST be refused via O_NOFOLLOW (fail closed, zero deletions).
    outside_target = cluster['tmp'] / 'outside_lock_target'
    outside_target.write_text('keep-me', encoding='utf-8')
    (root / 'cargo-home/.package-cache').symlink_to(outside_target)
    _backdate_tree(root / 'cargo-home', age=OLD_TS)
    ec_ps, rep_ps = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        now_utc=FIXED_NOW, pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_ps == 0, rep_ps
    assert rep_ps['hosts'][0]['candidates'] == []
    kept_sym = {k['rel']: k for k in rep_ps['hosts'][0]['kept'] if k['kind'] == 'build_cache'}
    assert 'refusing_symlink' in kept_sym['cargo-home']['reason_keys'], kept_sym['cargo-home']
    assert outside_target.read_text(encoding='utf-8') == 'keep-me'


def test_build_cache_atomic_rename_aside_preserves_inode_and_leaves_no_trash(relatime_cluster, monkeypatch):
    """Review #1884 I1b/c/d + Review #1885 I1/N4: Clearing sccache/jit/export-cache/cargo-home*
    atomically moves clearable children into a sibling .gc-trash-* dir while preserving:
    - every store root directory inode intact,
    - Cargo .package-cache / .package-cache-mutate lock file inodes intact in place (never moved/unlinked),
    - cargo-home/<arch>/ directory inodes intact in place (renaming aside only <arch>'s other children),
    holding Cargo flocks across all renames and releasing them before unlinking detached trash dirs;
    handles ENOENT cleanly and falls back cleanly to in-store .gc-trash-* on EXDEV with zero leftovers/leaked fds."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
        "VALUES ('[\"build\"]', 1, 'held', 'codex', 'exclusive-atomic', 'cargo build')"
    )
    conn.commit()
    conn.close()

    _make_file(root / 'sccache/a/obj1.o', age=OLD_TS)
    _make_file(root / 'jit/x86_64/triton/k1.cubin', age=OLD_TS)
    _make_file(root / 'export-cache/v1/blob.bin', age=OLD_TS)
    _make_file(root / 'cargo-home/x86_64/.package-cache', age=OLD_TS, content=b'')
    _make_file(root / 'cargo-home/x86_64/.package-cache-mutate', age=OLD_TS, content=b'')
    _make_file(root / 'cargo-home/x86_64/registry/a.crate', age=OLD_TS)
    _make_file(root / 'cargo-home/x86_64/git/g1.pack', age=OLD_TS)
    _make_file(root / 'cargo-home/aarch64/registry/c.crate', age=OLD_TS)
    _make_file(root / 'cargo-home-x86_64/.package-cache', age=OLD_TS, content=b'')
    _make_file(root / 'cargo-home-x86_64/.package-cache-mutate', age=OLD_TS, content=b'')
    _make_file(root / 'cargo-home-x86_64/registry/b.crate', age=OLD_TS)
    _make_file(root / 'cargo-home-x86_64/git/db.pack', age=OLD_TS)

    stores = ('sccache', 'jit', 'export-cache', 'cargo-home', 'cargo-home-x86_64')
    orig_inodes: dict[str, tuple[int, int]] = {}
    for name in stores:
        _backdate_tree(root / name, age=OLD_TS)
        st = os.lstat(root / name)
        orig_inodes[name] = (st.st_dev, st.st_ino)

    preserved_paths = {
        'cargo-home/x86_64': root / 'cargo-home/x86_64',
        'cargo-home/aarch64': root / 'cargo-home/aarch64',
        'cargo-home/x86_64/.package-cache': root / 'cargo-home/x86_64/.package-cache',
        'cargo-home/x86_64/.package-cache-mutate': root / 'cargo-home/x86_64/.package-cache-mutate',
        'cargo-home-x86_64/.package-cache': root / 'cargo-home-x86_64/.package-cache',
        'cargo-home-x86_64/.package-cache-mutate': root / 'cargo-home-x86_64/.package-cache-mutate',
    }
    preserved_inodes: dict[str, tuple[int, int]] = {}
    for rel, path in preserved_paths.items():
        st = os.lstat(path)
        preserved_inodes[rel] = (st.st_dev, st.st_ino)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_atom', cluster['tmp'] / 'dk_atom.json', [])
    bc_plan = cluster['tmp'] / 'atomic_bc_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=bc_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    assert {c['rel'] for c in rep_p['hosts'][0]['candidates']} == set(stores)

    # Spy on os.rename and _clear_dir_fd to prove:
    #  1) .package-cache* lock files AND cargo-home/<arch>/ dirs are NEVER renamed/moved;
    #  2) Cargo .package-cache* flocks ARE held while <arch>/children and cargo-home-x86_64/children
    #     are renamed aside;
    #  3) _clear_dir_fd runs ONLY on detached .gc-trash-* inodes (never store roots or <arch>/ dirs),
    #     after clearable children have been moved out AND Cargo flocks have been released!
    orig_rename = os.rename
    orig_clear = agent._clear_dir_fd
    rename_events: list[tuple[str, str]] = []
    last_renamed_store: list[str] = []
    cargo_lock_observed_held: set[str] = set()
    cleared_trash_inodes: list[tuple[int, int]] = []
    stores_clean_before_unlink: set[str] = set()
    cargo_lock_released_before_unlink: set[str] = set()

    def _is_flock_held(path: Path) -> bool:
        fd = os.open(path, os.O_RDWR)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True
        finally:
            os.close(fd)

    src_inode_labels = {
        **{ino: name for name, ino in orig_inodes.items()},
        preserved_inodes['cargo-home/x86_64']: 'cargo-home/x86_64',
        preserved_inodes['cargo-home/aarch64']: 'cargo-home/aarch64',
    }

    def spy_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if src_dir_fd is not None:
            src_st = os.fstat(src_dir_fd)
            src_key = (src_st.st_dev, src_st.st_ino)
            label = src_inode_labels.get(src_key)
            if label is not None:
                rename_events.append((label, str(src)))
                store_root_name = label.split('/', 1)[0]
                last_renamed_store[:] = [store_root_name]
                if label == 'cargo-home/x86_64':
                    if (
                        _is_flock_held(root / 'cargo-home/x86_64/.package-cache')
                        and _is_flock_held(root / 'cargo-home/x86_64/.package-cache-mutate')
                    ):
                        cargo_lock_observed_held.add('cargo-home')
                elif label == 'cargo-home-x86_64':
                    if (
                        _is_flock_held(root / 'cargo-home-x86_64/.package-cache')
                        and _is_flock_held(root / 'cargo-home-x86_64/.package-cache-mutate')
                    ):
                        cargo_lock_observed_held.add('cargo-home-x86_64')
        return orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    def spy_clear(dir_fd: int, me: int, *, expected_dev: int | None = None) -> None:
        st = os.fstat(dir_fd)
        key = (st.st_dev, st.st_ino)
        assert key not in orig_inodes.values(), 'build_cache clear must unlink detached .gc-trash-*, not store root!'
        assert key not in preserved_inodes.values(), 'build_cache clear must never unlink preserved <arch>/ dirs!'
        cleared_trash_inodes.append(key)
        if last_renamed_store:
            cur_store = last_renamed_store[0]
            if cur_store == 'cargo-home':
                if (
                    sorted(p.name for p in (root / 'cargo-home/x86_64').iterdir())
                    == ['.package-cache', '.package-cache-mutate']
                    and list((root / 'cargo-home/aarch64').iterdir()) == []
                ):
                    stores_clean_before_unlink.add('cargo-home')
                if (
                    not _is_flock_held(root / 'cargo-home/x86_64/.package-cache')
                    and not _is_flock_held(root / 'cargo-home/x86_64/.package-cache-mutate')
                ):
                    cargo_lock_released_before_unlink.add('cargo-home')
            elif cur_store == 'cargo-home-x86_64':
                if (
                    sorted(p.name for p in (root / 'cargo-home-x86_64').iterdir())
                    == ['.package-cache', '.package-cache-mutate']
                ):
                    stores_clean_before_unlink.add('cargo-home-x86_64')
                if (
                    not _is_flock_held(root / 'cargo-home-x86_64/.package-cache')
                    and not _is_flock_held(root / 'cargo-home-x86_64/.package-cache-mutate')
                ):
                    cargo_lock_released_before_unlink.add('cargo-home-x86_64')
            else:
                if list((root / cur_store).iterdir()) == []:
                    stores_clean_before_unlink.add(cur_store)
        return orig_clear(dir_fd, me, expected_dev=expected_dev)

    fds_before = len(os.listdir('/proc/self/fd'))
    with monkeypatch.context() as mp:
        mp.setattr(os, 'rename', spy_rename)
        mp.setattr(agent, '_clear_dir_fd', spy_clear)
        mp.setattr(agent, '_DEFAULT_CLEAR_DIR_FD', spy_clear)
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
            actor='operator-ui', plan_in=bc_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    fds_after = len(os.listdir('/proc/self/fd'))
    assert ec_a == 0, rep_a
    assert rep_a['totals']['removed_build_caches'] == len(stores)
    assert fds_after == fds_before, f'leaked open fds: {fds_before} -> {fds_after}'

    # Every store root directory STILL exists with exact same inode.
    for name in stores:
        p = root / name
        assert p.is_dir() and not p.is_symlink()
        st = os.lstat(p)
        assert (st.st_dev, st.st_ino) == orig_inodes[name], f'{name} root inode changed!'
    for name in ('sccache', 'jit', 'export-cache'):
        assert list((root / name).iterdir()) == [], f'{name} not empty!'

    # Cargo .package-cache* lock files AND <arch>/ dirs kept EXACT original inodes intact in place!
    assert sorted(p.name for p in (root / 'cargo-home').iterdir()) == ['aarch64', 'x86_64']
    assert sorted(p.name for p in (root / 'cargo-home/x86_64').iterdir()) == [
        '.package-cache', '.package-cache-mutate',
    ]
    assert list((root / 'cargo-home/aarch64').iterdir()) == []
    assert sorted(p.name for p in (root / 'cargo-home-x86_64').iterdir()) == [
        '.package-cache', '.package-cache-mutate',
    ]
    for rel, path in preserved_paths.items():
        st = os.lstat(path)
        assert (st.st_dev, st.st_ino) == preserved_inodes[rel], f'{rel} inode changed!'

    # Verified NEVER renaming .package-cache* or <arch>/ dirs in cargo-home*, and holding/releasing flocks properly!
    cargo_renames = [(lbl, src) for lbl, src in rename_events if lbl.startswith('cargo-home')]
    assert all(
        src not in ('.package-cache', '.package-cache-mutate', 'x86_64', 'aarch64')
        for _lbl, src in cargo_renames
    ), cargo_renames
    assert ('cargo-home/x86_64', 'registry') in rename_events
    assert ('cargo-home/x86_64', 'git') in rename_events
    assert ('cargo-home/aarch64', 'registry') in rename_events
    assert ('cargo-home-x86_64', 'registry') in rename_events
    assert ('cargo-home-x86_64', 'git') in rename_events
    assert len(cleared_trash_inodes) >= len(stores)
    assert stores_clean_before_unlink == set(stores)
    assert cargo_lock_observed_held == {'cargo-home', 'cargo-home-x86_64'}
    assert cargo_lock_released_before_unlink == {'cargo-home', 'cargo-home-x86_64'}
    # Zero .gc-trash-* leftovers anywhere!
    assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []

    # Subsequent --plan recognizes already-cleared cargo-home* (holding only preserved locks/arch dirs) as already_empty!
    ec_replan, rep_replan = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        now_utc=FIXED_NOW + dt.timedelta(hours=48),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_replan == 0, rep_replan
    assert rep_replan['hosts'][0]['candidates'] == []
    kept_after = {k['rel']: k['reason_keys'] for k in rep_replan['hosts'][0]['kept'] if k['kind'] == 'build_cache'}
    for name in stores:
        assert 'already_empty' in kept_after[name], (name, kept_after[name])

    # Verify concurrent ENOENT during rename succeeds cleanly without leaking fds or .gc-trash-*.
    _make_file(root / 'jit/vanishing.bin', age=OLD_TS)
    _make_file(root / 'jit/still_here.bin', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)
    jit_ino = os.lstat(root / 'jit')

    def rename_with_enoent(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if str(src) == 'vanishing.bin' and src_dir_fd is not None:
            os.unlink(src, dir_fd=src_dir_fd)
            raise FileNotFoundError(errno.ENOENT, 'No such file or directory', str(src))
        return orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    fds_before_enoent = len(os.listdir('/proc/self/fd'))
    r_fd = os.open(root, agent._ROOT_OPEN_FLAGS)
    j_fd = agent._open_dir_nofollow(r_fd, 'jit', context='build_cache', noatime=True)
    try:
        with monkeypatch.context() as mp:
            mp.setattr(os, 'rename', rename_with_enoent)
            agent._clear_build_cache_dir_atomic(
                r_fd, os.fstat(r_fd), j_fd, os.fstat(j_fd), 'jit', os.getuid(),
            )
    finally:
        os.close(j_fd)
        os.close(r_fd)
    assert len(os.listdir('/proc/self/fd')) == fds_before_enoent
    assert list((root / 'jit').iterdir()) == []
    assert (os.lstat(root / 'jit').st_dev, os.lstat(root / 'jit').st_ino) == (jit_ino.st_dev, jit_ino.st_ino)
    assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []

    # Review #1885 N4: EXDEV moving into sibling cache_root/.gc-trash-* (e.g. same-device bind mount)
    # MUST fall back cleanly to in-store .gc-trash-*, complete clearing with status='ok',
    # preserve store root inode, leave ZERO .gc-trash-* dirs anywhere, and leak ZERO fds!
    _make_file(root / 'sccache/a_dir/x.o', age=OLD_TS)
    _make_file(root / 'sccache/b_dir/y.o', age=OLD_TS)
    _backdate_tree(root / 'sccache', age=OLD_TS)
    exdev_plan = cluster['tmp'] / 'exdev_plan.json'
    ec_ep, _ = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=exdev_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_ep == 0

    exdev_triggered: list[str] = []
    instore_dst_seen: list[str] = []

    def rename_exdev_to_sibling_only(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if src_dir_fd is not None and dst_dir_fd is not None:
            dst_path = Path(os.readlink(f'/proc/self/fd/{dst_dir_fd}'))
            # Simulate same-device bind mount: renaming out of sccache into sibling root/.gc-trash-*
            # fails with EXDEV, while renaming into in-store sccache/.gc-trash-* succeeds!
            if dst_path.parent == root:
                exdev_triggered.append(str(src))
                raise OSError(errno.EXDEV, 'Invalid cross-device link')
            if dst_path.parent == root / 'sccache':
                instore_dst_seen.append(str(src))
        return orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    fds_before_exdev = len(os.listdir('/proc/self/fd'))
    with monkeypatch.context() as mp:
        mp.setattr(os, 'rename', rename_exdev_to_sibling_only)
        ec_ea, rep_ea = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
            actor='operator-ui', plan_in=exdev_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=4),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    assert len(os.listdir('/proc/self/fd')) == fds_before_exdev
    assert ec_ea == 0, rep_ea
    assert rep_ea['hosts'][0]['status'] == 'ok'
    assert rep_ea['hosts'][0]['errors'] == []
    assert exdev_triggered == ['a_dir']
    assert sorted(instore_dst_seen) == ['a_dir', 'b_dir']
    assert list((root / 'sccache').iterdir()) == []
    assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []
    st_sc = os.lstat(root / 'sccache')
    assert (st_sc.st_dev, st_sc.st_ino) == orig_inodes['sccache']

    # Also verify EXDEV fallback inside cargo-home/x86_64/ preserves x86_64/ + .package-cache* inodes!
    _make_file(root / 'cargo-home/x86_64/registry/d.crate', age=OLD_TS)
    _backdate_tree(root / 'cargo-home', age=OLD_TS)
    exdev_cargo_plan = cluster['tmp'] / 'exdev_cargo_plan.json'
    ec_ecp, _ = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=exdev_cargo_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_ecp == 0

    def rename_exdev_cargo_to_sibling_and_store(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
        if src_dir_fd is not None and dst_dir_fd is not None:
            dst_path = Path(os.readlink(f'/proc/self/fd/{dst_dir_fd}'))
            # Even cargo-home/.gc-trash-*/x86_64 hits EXDEV -> falls back to cargo-home/x86_64/.gc-trash-*!
            if dst_path.parent != root / 'cargo-home/x86_64':
                raise OSError(errno.EXDEV, 'Invalid cross-device link')
        return orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

    fds_before_cargo_exdev = len(os.listdir('/proc/self/fd'))
    with monkeypatch.context() as mp:
        mp.setattr(os, 'rename', rename_exdev_cargo_to_sibling_and_store)
        ec_eca, rep_eca = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
            actor='operator-ui', plan_in=exdev_cargo_plan, now_utc=FIXED_NOW + dt.timedelta(minutes=5),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
    assert len(os.listdir('/proc/self/fd')) == fds_before_cargo_exdev
    assert ec_eca == 0, rep_eca
    assert rep_eca['hosts'][0]['status'] == 'ok'
    assert sorted(p.name for p in (root / 'cargo-home/x86_64').iterdir()) == [
        '.package-cache', '.package-cache-mutate',
    ]
    assert [p.name for p in (root / 'cargo-home').iterdir() if p.name.startswith('.gc-trash-')] == []
    assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []
    for rel in ('cargo-home/x86_64', 'cargo-home/x86_64/.package-cache', 'cargo-home/x86_64/.package-cache-mutate'):
        st = os.lstat(preserved_paths[rel])
        assert (st.st_dev, st.st_ino) == preserved_inodes[rel], f'{rel} inode changed during EXDEV fallback!'


def test_build_cache_pre_rename_mount_and_proc_recheck_aborts_cleanly(relatime_cluster, monkeypatch):
    """Review #1885 I2: Repeating _query_live_docker_mounts + _proc_check_target right AFTER Cargo locks
    and scan_fd (and immediately BEFORE the first os.rename) MUST catch a Docker container mount or
    /proc open fd that appeared during the scan+lock window, aborting with ZERO renames, ZERO
    deletions, ZERO trash dirs, released Cargo locks, and KEPT reason keys."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    ch_lock = _make_file(root / 'cargo-home/x86_64/.package-cache', age=OLD_TS, content=b'')
    ch_crate = _make_file(root / 'cargo-home/x86_64/registry/serde-1.0.crate', age=OLD_TS, content=b'crate-data')
    exp_blob = _make_file(root / 'export-cache/x86_64/prog.cubin', age=OLD_TS, content=b'cubin-data')
    jit_blob = _make_file(root / 'jit/x86_64/k1.cubin', age=OLD_TS, content=b'jit-data')
    for store in ('cargo-home', 'export-cache', 'jit'):
        _backdate_tree(root / store, age=OLD_TS)

    dk_state = cluster['tmp'] / 'dk_prerename.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_prerename_bin', dk_state, [])

    plan_path = cluster['tmp'] / 'prerename_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
        cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
        plan_out=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    assert {c['rel'] for c in rep_p['hosts'][0]['candidates']} == {'cargo-home', 'export-cache', 'jit'}

    # Spawn a real subprocess holding an open fd on export-cache/x86_64/prog.cubin,
    # NOT exposed in fake_proc yet so the initial :6161 check passes, and expose it
    # ONLY when scan_fd finishes on export-cache!
    ready_fd = cluster['tmp'] / 'prerename_fd.ready'
    fd_script = (
        "import pathlib, sys, time\n"
        "f = open(sys.argv[1], 'rb')\n"
        "pathlib.Path(sys.argv[2]).write_text('open')\n"
        "time.sleep(60)\n"
    )
    p_fd = subprocess.Popen([sys.executable, '-c', fd_script, str(exp_blob), str(ready_fd)])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_fd.exists():
            assert p_fd.poll() is None
            time.sleep(0.02)
        assert ready_fd.exists()
        _backdate_tree(root / 'export-cache', age=OLD_TS)

        orig_scan_fd = agent.scan_fd
        orig_rename = os.rename
        injected_mount = False
        injected_proc = False
        rename_srcs: list[str] = []
        # Distinguish Phase-3's per-candidate scan_fd (stop_early=True, use_atime=True) from
        # Phase-3's initial _plan_host_build_caches scan_fd (which runs first for every store).
        scan_counts: dict[str, int] = {}

        def scan_fd_inject_after(candidate, cutoff, **kwargs):
            nonlocal injected_mount, injected_proc
            res = orig_scan_fd(candidate, cutoff, **kwargs)
            if candidate.kind == 'build_cache':
                name = candidate.path.name
                scan_counts[name] = scan_counts.get(name, 0) + 1
                # Call #1 is inside Phase 3's _plan_host_build_caches; call #2 is the per-candidate
                # apply re-scan AFTER the initial :6161 check and Cargo lock acquisition!
                if name == 'cargo-home' and scan_counts[name] == 2 and not injected_mount:
                    injected_mount = True
                    st = json.loads(dk_state.read_text(encoding='utf-8'))
                    st['containers'].append(
                        _container_obj(
                            'a' * 64,
                            'cuteafd-coordinator-wip-late-mount',
                            running=True,
                            extra_mounts=[(root / 'cargo-home/x86_64/registry', '/home/dev/cargo/registry')],
                        )
                    )
                    dk_state.write_text(json.dumps(st), encoding='utf-8')
                elif name == 'export-cache' and scan_counts[name] == 2 and not injected_proc:
                    injected_proc = True
                    cluster['expose_pid'](p_fd.pid)
            return res

        def spy_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            if src_dir_fd is not None:
                rename_srcs.append(f'{os.readlink(f"/proc/self/fd/{src_dir_fd}")}/{src}')
            return orig_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(agent, 'scan_fd', scan_fd_inject_after)
            mp.setattr(os, 'rename', spy_rename)
            ec_a, rep_a = mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
                cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
                actor='operator-ui', plan_in=plan_path, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
                pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
                systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
            )
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert ec_a == 0, rep_a
        assert injected_mount and injected_proc

        # ZERO renames and ZERO deletions on cargo-home and export-cache!
        assert not any('cargo-home' in s or 'export-cache' in s for s in rename_srcs), rename_srcs
        assert ch_crate.read_bytes() == b'crate-data'
        assert ch_lock.is_file()
        assert exp_blob.read_bytes() == b'cubin-data'
        # Cargo .package-cache flock was cleanly released on abort!
        lfd = os.open(ch_lock, os.O_RDWR)
        try:
            fcntl.flock(lfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(lfd)
        # Unrelated idle jit WAS cleared normally, and zero .gc-trash-* dirs exist anywhere!
        assert not jit_blob.exists() and list((root / 'jit').iterdir()) == []
        assert [p.name for p in root.iterdir() if p.name.startswith('.gc-trash-')] == []

        kept_by_rel = {k['rel']: k for k in rep_a['hosts'][0]['kept'] if k['kind'] == 'build_cache'}
        assert 'rechecked_mounted_by_container' in kept_by_rel['cargo-home']['reason_keys'], kept_by_rel['cargo-home']
        assert 'rechecked_in_use_by_process' in kept_by_rel['export-cache']['reason_keys'], kept_by_rel['export-cache']
        assert [r['rel'] for r in rep_a['hosts'][0]['removed']] == ['jit']
    finally:
        p_fd.terminate()
        p_fd.wait(timeout=5)


def test_aged_gc_trash_sweep_default_and_allow_busy_and_guards(relatime_cluster, monkeypatch):
    """Review #1885 I3: Aged crash-leftover .gc-trash-* dirs (sibling under cache_root, inside
    build-cache stores, and inside cargo-home/<arch>/) are swept safely during --apply (both default
    and --allow-busy), while fresh (<30m), symlink, container-mounted, open-fd, and different-uid
    .gc-trash-* entries are NEVER deleted."""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    monkeypatch.delenv('CACHE_GC_REQUIRED_LOCKS', raising=False)

    now_ts = FIXED_NOW.timestamp()
    aged_ts = now_ts - 3600.0  # 1 hour old (> 1800s default grace window)
    fresh_ts = now_ts - 300.0  # 5 minutes old (< 1800s safety window)

    # 1. Aged crash-leftover .gc-trash-* dirs (our uid, same st_dev, real dirs) -> MUST be swept!
    aged_sibling = _make_file(root / '.gc-trash-cargo-home-111-aaaaaa/registry/stale.crate', age=aged_ts).parents[1]
    _backdate_tree(aged_sibling, age=aged_ts)
    aged_instore = _make_file(root / 'sccache/.gc-trash-sccache-222-bbbbbb/obj.o', age=aged_ts).parent
    _backdate_tree(aged_instore, age=aged_ts)
    _backdate_tree(root / 'sccache', age=aged_ts)
    sccache_ino = os.lstat(root / 'sccache')
    aged_inarch = _make_file(root / 'cargo-home/x86_64/.gc-trash-arch-333-cccccc/git/pack', age=aged_ts).parents[1]
    _backdate_tree(aged_inarch, age=aged_ts)
    _backdate_tree(root / 'cargo-home', age=aged_ts)
    arch_ino = os.lstat(root / 'cargo-home/x86_64')

    # 2. Protected .gc-trash-* entries -> MUST NOT be deleted!
    # (a) Fresh dir (within 30m window) even though its child file is 72h old!
    fresh_trash = _make_file(root / '.gc-trash-fresh-444-dddddd/old_payload.bin', age=OLD_TS).parent
    os.utime(fresh_trash, (fresh_ts, fresh_ts))
    # (b) Symlink pointing outside cache_root!
    outside_dir = cluster['tmp'] / 'outside_trash_target'
    outside_sentinel = _make_file(outside_dir / 'sentinel.txt', age=aged_ts, content=b'do-not-delete')
    _backdate_tree(outside_dir, age=aged_ts)
    sym_trash = root / '.gc-trash-symlink-555-eeeeee'
    sym_trash.symlink_to(outside_dir)
    # (c) Aged dir bind-mounted by a live Docker container!
    mounted_trash = _make_file(root / '.gc-trash-mounted-666-ffffff/blob.bin', age=aged_ts).parent
    _backdate_tree(mounted_trash, age=aged_ts)
    # (d) Aged dir with an open fd in /proc!
    openfd_trash_file = _make_file(root / '.gc-trash-openfd-777-000000/inuse.bin', age=aged_ts, content=b'open')
    openfd_trash = openfd_trash_file.parent
    _backdate_tree(openfd_trash, age=aged_ts)

    c_mnt = _container_obj(
        'b' * 64, 'cuteafd-coordinator-default-0', running=True,
        extra_mounts=[(mounted_trash, '/mnt/trash')],
    )
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_trash_sweep', cluster['tmp'] / 'dk_trash_sweep.json', [c_mnt])

    ready_fd = cluster['tmp'] / 'trash_openfd.ready'
    fd_script = (
        "import pathlib, sys, time\n"
        "f = open(sys.argv[1], 'rb')\n"
        "pathlib.Path(sys.argv[2]).write_text('open')\n"
        "time.sleep(60)\n"
    )
    p_fd = subprocess.Popen([sys.executable, '-c', fd_script, str(openfd_trash_file), str(ready_fd)])
    try:
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline and not ready_fd.exists():
            assert p_fd.poll() is None
            time.sleep(0.02)
        assert ready_fd.exists()
        _backdate_tree(openfd_trash, age=aged_ts)
        cluster['expose_pid'](p_fd.pid)

        # (a) Default path (allow_busy=False): plan + apply sweeps ALL 3 aged leftovers and keeps all 4 protected!
        plan_def = cluster['tmp'] / 'trash_default_plan.json'
        ec_pd, rep_pd = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=False, apply=False,
            plan_out=plan_def, now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_pd == 0, rep_pd
        planned_trash = {c['rel'] for c in rep_pd['hosts'][0]['candidates'] if c['kind'] == 'gc_trash'}
        assert planned_trash == {
            '.gc-trash-cargo-home-111-aaaaaa',
            'sccache/.gc-trash-sccache-222-bbbbbb',
            'cargo-home/x86_64/.gc-trash-arch-333-cccccc',
        }
        kept_plan_trash = {k['rel']: k['reason_keys'] for k in rep_pd['hosts'][0]['kept'] if k['kind'] == 'gc_trash'}
        assert 'within_gc_trash_grace_window' in kept_plan_trash['.gc-trash-fresh-444-dddddd']
        assert 'refusing_symlink' in kept_plan_trash['.gc-trash-symlink-555-eeeeee']
        assert 'mounted_by_container' in kept_plan_trash['.gc-trash-mounted-666-ffffff']
        assert 'in_use_by_process' in kept_plan_trash['.gc-trash-openfd-777-000000']

        fds_before = len(os.listdir('/proc/self/fd'))
        ec_ad, rep_ad = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=False, apply=True,
            actor='agy', plan_in=plan_def, now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert ec_ad == 0, rep_ad
        assert not aged_sibling.exists()
        assert not aged_instore.exists()
        assert not aged_inarch.exists()
        assert (os.lstat(root / 'sccache').st_dev, os.lstat(root / 'sccache').st_ino) == (
            sccache_ino.st_dev, sccache_ino.st_ino,
        )
        assert (os.lstat(root / 'cargo-home/x86_64').st_dev, os.lstat(root / 'cargo-home/x86_64').st_ino) == (
            arch_ino.st_dev, arch_ino.st_ino,
        )
        # All 4 protected entries MUST survive completely intact!
        assert (fresh_trash / 'old_payload.bin').is_file()
        assert sym_trash.is_symlink() and outside_sentinel.read_bytes() == b'do-not-delete'
        assert (mounted_trash / 'blob.bin').is_file()
        assert openfd_trash_file.read_bytes() == b'open'
        removed_trash = {r['rel'] for r in rep_ad['hosts'][0]['removed'] if r['kind'] == 'gc_trash'}
        assert removed_trash == planned_trash

        # (b) --allow-busy path (with held exclusive=1 PeerSwarm ticket): sweeps aged leftovers too!
        conn = sqlite3.connect(str(cluster['db']))
        conn.execute(
            "INSERT INTO resource_tickets (resources_json, exclusive, state, owner, task, command) "
            "VALUES ('[\"build\"]', 1, 'held', 'codex', 'exclusive-sweep', 'cargo build')"
        )
        conn.commit()
        conn.close()

        aged_ab_sib = _make_file(root / '.gc-trash-export-888-111111/a.bin', age=aged_ts).parent
        _backdate_tree(aged_ab_sib, age=aged_ts)
        aged_ab_jit = _make_file(root / 'jit/.gc-trash-jit-999-222222/k.cubin', age=aged_ts).parent
        _backdate_tree(aged_ab_jit, age=aged_ts)
        _backdate_tree(root / 'jit', age=aged_ts)

        plan_ab = cluster['tmp'] / 'trash_ab_plan.json'
        ec_pab, rep_pab = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=False,
            plan_out=plan_ab, now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_pab == 0, rep_pab
        assert {c['rel'] for c in rep_pab['hosts'][0]['candidates'] if c['kind'] == 'gc_trash'} == {
            '.gc-trash-export-888-111111',
            'jit/.gc-trash-jit-999-222222',
        }
        # Review #1889 I1: An aged .gc-trash-* appearing AFTER --plan MUST NOT be deleted by --apply --plan-in!
        aged_unapproved = _make_file(root / '.gc-trash-unapproved-777-444444/keep_me.bin', age=aged_ts).parent
        _backdate_tree(aged_unapproved, age=aged_ts)
        ec_aab, rep_aab = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='raptor',
            cleanup_class='build-caches', no_kache=True, allow_busy=True, apply=True,
            actor='operator-ui', plan_in=plan_ab, now_utc=FIXED_NOW + dt.timedelta(minutes=2),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        )
        assert ec_aab == 0, rep_aab
        assert not aged_ab_sib.exists()
        assert not aged_ab_jit.exists()
        assert (aged_unapproved / 'keep_me.bin').is_file()
        kept_unapproved = {k['rel']: k['reason_keys'] for k in rep_aab['hosts'][0]['kept'] if k['kind'] == 'gc_trash'}
        assert 'not_in_approved_plan' in kept_unapproved['.gc-trash-unapproved-777-444444']
        # Protected entries STILL intact!
        assert (fresh_trash / 'old_payload.bin').is_file()
        assert sym_trash.is_symlink() and outside_sentinel.read_bytes() == b'do-not-delete'
        assert (mounted_trash / 'blob.bin').is_file()
        assert openfd_trash_file.read_bytes() == b'open'

        # (c) Wrong-UID guard: aged .gc-trash-* owned by another uid MUST NOT be deleted!
        aged_other_uid = _make_file(root / '.gc-trash-otheruid-101-333333/keep.bin', age=aged_ts).parent
        _backdate_tree(aged_other_uid, age=aged_ts)
        with monkeypatch.context() as mp:
            mp.setattr(os, 'geteuid', lambda: os.getuid() + 1)
            res_uid = agent.run_host_agent({
                'host': 'raptor',
                'role': 'coordinator',
                'mode': 'apply',
                'cache_root': str(root),
                'cleanup_class': 'scraps',
                'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
                'docker_bin': str(fake_dk),
                'actor': 'agy',
            })
        assert res_uid['status'] == 'ok', res_uid
        assert (aged_other_uid / 'keep.bin').is_file()
        kept_uid = {k['rel']: k['reason_keys'] for k in res_uid['kept'] if k['kind'] == 'gc_trash'}
        assert 'different_owner_uid' in kept_uid['.gc-trash-otheruid-101-333333']
    finally:
        p_fd.terminate()
        p_fd.wait(timeout=5)


def test_format_human_report_rechecked_non_verbose_not_spammed():
    """Review #1885 N5: Non-verbose format_human_report must NOT list every routine rechecked:* item
    under [PROTECTED], while still surfacing genuinely protected rechecked:* items and listing all
    kept items under --verbose."""
    report = {
        'mode': 'apply',
        'generated_at_utc': '2026-12-10T12:00:00Z',
        'actor': 'agy',
        'cleanup_class': 'build-caches',
        'allow_busy': True,
        'older_than_hours': 24.0,
        'keep_newest_placements': 10,
        'hosts_requested': ['raptor'],
        'peerswarm_db': '/tmp/peerswarm.db',
        'liveness': {'active_jobs': 0, 'active_tickets': 0},
        'coordinator_pins_active': 0,
        'open_pr_commits_count': 0,
        'hosts': [{
            'host': 'raptor',
            'role': 'coordinator',
            'status': 'ok',
            'cache_root': '/tmp/caches',
            'applicable_classes': ['scraps', 'build-caches'],
            'removed': [],
            'errors': [],
            'kept': [
                {'kind': 'build_cache', 'rel': 'jit', 'target': '/tmp/caches/jit', 'reasons': ['rechecked:used_again']},
                {'kind': 'build_cache', 'rel': 'sccache', 'target': '/tmp/caches/sccache', 'reasons': ['rechecked:within_grace_window']},
                {'kind': 'build_cache', 'rel': 'cargo-home', 'target': '/tmp/caches/cargo-home', 'reasons': ['rechecked:cargo_package_cache_locked:cargo-home/x86_64/.package-cache']},
                {'kind': 'build_cache', 'rel': 'export-cache', 'target': '/tmp/caches/export-cache', 'reasons': ['rechecked:in_use_by_process:pid=99(cargo)']},
            ],
            'totals': mh._empty_host_totals(),
        }],
        'totals': {
            'hosts_ok': 1, 'hosts_skipped': 0, 'hosts_lock_busy': 0, 'hosts_unreachable': 0, 'hosts_error': 0,
            'removed_containers': 0, 'removed_paths': 0, 'removed_build_caches': 0,
            'reclaimed_bytes_allocated': 0, 'reclaimed_bytes_df': 0,
        },
    }
    default_out = mh.format_human_report(report, verbose=False)
    protected_lines = [line for line in default_out.splitlines() if '[PROTECTED]' in line]
    assert not any('rechecked:used_again' in line for line in protected_lines), default_out
    assert not any('rechecked:within_grace_window' in line for line in protected_lines), default_out
    assert any('cargo-home' in line and 'cargo_package_cache_locked' in line for line in protected_lines), default_out
    assert any('export-cache' in line and 'in_use_by_process' in line for line in protected_lines), default_out

    verbose_out = mh.format_human_report(report, verbose=True)
    kept_lines = [line for line in verbose_out.splitlines() if '[KEPT]' in line]
    assert len(kept_lines) == 4, verbose_out


def _write_proc_status(
    pdir: Path,
    *,
    ruid: int,
    euid: int,
    suid: int | None = None,
    fsuid: int | None = None,
    cap_prm: str = '0000000000000000',
    ppid: int = 1,
) -> None:
    s_uid = euid if suid is None else suid
    fs_uid = euid if fsuid is None else fsuid
    (pdir / 'status').write_text(
        f'Name:\t{(pdir / "comm").read_text(encoding="utf-8").strip()}\n'
        f'State:\tS (sleeping)\n'
        f'PPid:\t{ppid}\n'
        f'Uid:\t{ruid}\t{euid}\t{s_uid}\t{fs_uid}\n'
        f'CapPrm:\t{cap_prm}\n',
        encoding='utf-8',
    )


def _restore_fake_proc_perms(entries: list[Path]) -> None:
    for pdir in entries:
        for child, mode in ((pdir / 'environ', 0o600), (pdir / 'fd', 0o700)):
            if child.exists():
                try:
                    os.chmod(child, mode)
                except OSError:
                    pass


def test_nondumpable_sshd_handshake_settle_root_parent_and_spoof_fail_closed(tmp_path, monkeypatch):
    """#585 regression: handle OpenSSH mid-handshake/teardown `sshd` (`setproctitle` race and
    root-parented privsep workers) cleanly in both `_scan_processes_detailed` and `_proc_check_target`,
    while keeping user-parented spoofed `comm='sshd'` strictly fail-closed."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')

    cache_root = tmp_path / 'caches'
    target_dir = cache_root / 'builds/wip-idle'
    target_dir.mkdir(parents=True)
    my_uid = os.getuid()
    created: list[Path] = []
    try:
        # 1. Mid-handshake setproctitle race: stale cmdline on probe 1 -> `sshd: tj@notty` after 10ms settle.
        for label, runner in (
            ('scan', lambda pr: _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=pr)[2]),
            ('target', lambda pr: _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=pr)[1]),
        ):
            proc_race = tmp_path / f'proc_sshd_race_{label}'
            p_race = _make_fake_proc_entry(
                proc_race, 40101,
                comm='sshd', cmdline=b'sshd: /usr/sbin/sshd -D\x00',
                ppid=1, unreadable=True,
            )
            _write_proc_status(p_race, ruid=my_uid, euid=my_uid, ppid=1)
            created.append(p_race)
            p_mux = _make_fake_proc_entry(
                proc_race, 40103,
                comm='sshd-session', cmdline=b'sshd-session: tj@notty,pts/1\x00',
                ppid=1, unreadable=True,
            )
            created.append(p_mux)

            sleeps: list[float] = []

            def _settle_sshd(secs: float, target_proc: Path = p_race) -> None:
                sleeps.append(secs)
                (target_proc / 'cmdline').write_bytes(b'sshd: tj@notty\x00')

            with monkeypatch.context() as mp:
                mp.setattr(agent.time, 'sleep', _settle_sshd)
                unknown = runner(proc_race)
            assert unknown == [], f'{label}: unexpected unknown procs: {unknown}'
            assert len(sleeps) == 1, f'{label}: expected single 10ms settle, got {sleeps}'

        # 2. Root-parented OpenSSH privsep workers with bare `sshd: tj` (handshake/teardown) or
        #    pre-`setproctitle` cmdline MUST be allowed without failing closed.
        proc_root_parent = tmp_path / 'proc_sshd_root_parent'
        p_parent = _make_fake_proc_entry(
            proc_root_parent, 40200,
            comm='sshd', cmdline=b'sshd: tj [priv]\x00',
            ppid=1, unreadable=False,
        )
        p_teardown = _make_fake_proc_entry(
            proc_root_parent, 40201,
            comm='sshd', cmdline=b'sshd: tj\x00',
            ppid=40200, unreadable=True,
        )
        p_pretitle = _make_fake_proc_entry(
            proc_root_parent, 40202,
            comm='sshd-session', cmdline=b'sshd: /usr/sbin/sshd -D [listener]\x00',
            ppid=40200, unreadable=True,
        )
        _write_proc_status(p_teardown, ruid=my_uid, euid=my_uid, ppid=40200)
        _write_proc_status(p_pretitle, ruid=my_uid, euid=my_uid, ppid=40200)
        created.extend([p_teardown, p_pretitle])

        with monkeypatch.context() as mp:
            mp.setattr(
                agent, '_proc_owner_uid',
                lambda p: 0 if p == p_parent else (p.stat().st_uid if p.exists() else None),
            )
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_unknown = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_root_parent)
            _, tgt_unknown = _REAL_PROC_CHECK_TARGET(
                target_dir, cache_root=cache_root, proc_root=proc_root_parent,
            )
        assert scan_unknown == [], scan_unknown
        assert tgt_unknown == [], tgt_unknown

        # 2b. Review #1902 N3: `@internal-sftp` MUST FAIL CLOSED (even with a root-owned `sshd` parent!)
        #     because an internal-sftp sshd-session writes uploaded files directly!
        proc_sftp = tmp_path / 'proc_sshd_internal_sftp'
        p_sftp_parent = _make_fake_proc_entry(
            proc_sftp, 40250,
            comm='sshd', cmdline=b'sshd: tj [priv]\x00',
            ppid=1, unreadable=False,
        )
        p_sftp_only = _make_fake_proc_entry(
            proc_sftp, 40251,
            comm='sshd', cmdline=b'sshd: tj@internal-sftp\x00',
            ppid=40250, unreadable=True,
        )
        p_sftp_mux = _make_fake_proc_entry(
            proc_sftp, 40252,
            comm='sshd-session', cmdline=b'sshd-session: tj@notty,internal-sftp\x00',
            ppid=40250, unreadable=True,
        )
        _write_proc_status(p_sftp_only, ruid=my_uid, euid=my_uid, ppid=40250)
        _write_proc_status(p_sftp_mux, ruid=my_uid, euid=my_uid, ppid=40250)
        created.extend([p_sftp_only, p_sftp_mux])
        with monkeypatch.context() as mp:
            mp.setattr(
                agent, '_proc_owner_uid',
                lambda p: 0 if p == p_sftp_parent else (p.stat().st_uid if p.exists() else None),
            )
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_sftp = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_sftp)
            _, tgt_sftp = _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=proc_sftp)
        assert sorted(p['pid'] for p in scan_sftp) == [40251, 40252], scan_sftp
        assert sorted(p['pid'] for p in tgt_sftp) == [40251, 40252], tgt_sftp

        # 3. Spoofed user-parented `comm='sshd'` with non-matching cmdline MUST STILL FAIL CLOSED!
        proc_spoof = tmp_path / 'proc_sshd_spoof'
        _make_fake_proc_entry(
            proc_spoof, 40300,
            comm='sshd', cmdline=b'/tmp/fake-parent-sshd\x00',
            ppid=1, unreadable=False,
        )
        p_spoof_bin = _make_fake_proc_entry(
            proc_spoof, 40301,
            comm='sshd', cmdline=b'/tmp/evil-cargo-build\x00',
            ppid=40300, unreadable=True,
        )
        p_spoof_bare = _make_fake_proc_entry(
            proc_spoof, 40302,
            comm='sshd', cmdline=b'sshd: tj\x00',
            ppid=40300, unreadable=True,
        )
        _write_proc_status(p_spoof_bin, ruid=my_uid, euid=my_uid, ppid=40300)
        _write_proc_status(p_spoof_bare, ruid=my_uid, euid=my_uid, ppid=40300)
        created.extend([p_spoof_bin, p_spoof_bare])

        with monkeypatch.context() as mp:
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_spoof = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_spoof)
            _, tgt_spoof = _REAL_PROC_CHECK_TARGET(
                target_dir, cache_root=cache_root, proc_root=proc_spoof,
            )
        assert sorted(p['pid'] for p in scan_spoof) == [40301, 40302], scan_spoof
        assert sorted(p['pid'] for p in tgt_spoof) == [40301, 40302], tgt_spoof

        # 4. gpg-agent started by systemd or by gpg itself is allowed; any other command line under that name is not.
        proc_gpg = tmp_path / 'proc_gpg_agent'
        for pid, cmd in (
            (40401, b'/usr/bin/gpg-agent\x00--supervised\x00'),
            (40402, b'gpg-agent\x00--homedir\x00/home/tj/.gnupg\x00--use-standard-socket\x00--daemon\x00'),
            (40403, b'/usr/bin/gpg-agent\x00--server\x00'),
            (40404, b'/tmp/evil-cargo-build\x00--daemon\x00'),
        ):
            created.append(_make_fake_proc_entry(proc_gpg, pid, comm='gpg-agent', cmdline=cmd, unreadable=True))
        with monkeypatch.context() as mp:
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_gpg = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_gpg)
            _, tgt_gpg = _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=proc_gpg)
        assert sorted(p['pid'] for p in scan_gpg) == [40403, 40404], scan_gpg
        assert sorted(p['pid'] for p in tgt_gpg) == [40403, 40404], tgt_gpg
    finally:
        _restore_fake_proc_perms(created)


def test_nondumpable_setuid_euid_snapd_helpers_and_spoof_fail_closed(tmp_path, monkeypatch):
    """#585 regression: setuid-root `euid=0`, Ubuntu file-capability/cgroup `snap-confine` &
    `snap-update-ns`, and `snap`->`snap-confine` mid-execve settle cleanly; non-setuid spoofed
    processes with `snap*` names MUST STILL FAIL CLOSED."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')

    cache_root = tmp_path / 'caches'
    target_dir = cache_root / 'builds/wip-idle'
    target_dir.mkdir(parents=True)
    my_uid = os.getuid()
    created: list[Path] = []
    try:
        # 1. Setuid-root `euid=0` (`Uid: <my_uid> 0 0 0`) handled cleanly for snap-confine,
        #    snap-update-ns, snap, and sudo/agent-sudo.
        proc_setuid = tmp_path / 'proc_setuid'
        for pid, comm, cmd in (
            (50001, 'snap-confine', b'/usr/lib/snapd/snap-confine\x00snap.foo.bar\x00'),
            (50002, 'snap-update-ns', b'/usr/lib/snapd/snap-update-ns\x00--from-snap-confine\x00foo\x00'),
            (50003, 'snap', b'/usr/bin/snap\x00run\x00firmware-updater.firmware-notifier\x00'),
            (50004, 'sudo', b'/usr/bin/sudo\x00-n\x00true\x00'),
        ):
            p = _make_fake_proc_entry(proc_setuid, pid, comm=comm, cmdline=cmd, unreadable=True)
            _write_proc_status(p, ruid=my_uid, euid=0, suid=0, fsuid=0)
            created.append(p)

        with monkeypatch.context() as mp:
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_u = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_setuid)
            _, tgt_u = _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=proc_setuid)
        assert scan_u == [], scan_u
        assert tgt_u == [], tgt_u

        # 2. Ubuntu 24.04/26.04 file-capability `snap-confine` (same euid, CapPrm != 0),
        #    post-cap-drop `snap-confine` in `snap.*.service` cgroup, and child `snap-update-ns`.
        proc_snap = tmp_path / 'proc_snapd_helpers'
        snap_cg = '0::/user.slice/user-1000.slice/user@1000.service/app.slice/snap.firmware-updater.firmware-notifier.service\n'
        p_sc_cap = _make_fake_proc_entry(
            proc_snap, 50101,
            comm='snap-confine',
            cmdline=b'/snap/snapd/28332/usr/lib/snapd/snap-confine\x00--base\x00core24\x00snap.firmware-updater.firmware-notifier\x00/usr/lib/snapd/snap-exec\x00',
            ppid=1, unreadable=True,
        )
        _write_proc_status(p_sc_cap, ruid=my_uid, euid=my_uid, cap_prm='00000000012800db')
        p_sc_cg = _make_fake_proc_entry(
            proc_snap, 50102,
            comm='snap-confine',
            cmdline=b'/usr/lib/snapd/snap-confine\x00--base\x00core24\x00snap.firmware-updater.firmware-notifier\x00/usr/lib/snapd/snap-exec\x00',
            ppid=50101, unreadable=True,
        )
        (p_sc_cg / 'cgroup').write_text(snap_cg, encoding='utf-8')
        _write_proc_status(p_sc_cg, ruid=my_uid, euid=my_uid, cap_prm='0000000000000000', ppid=50101)
        p_suns = _make_fake_proc_entry(
            proc_snap, 50103,
            comm='snap-update-ns',
            cmdline=b'snap-update-ns\x00--from-snap-confine\x00--user-mounts\x00firmware-updater\x00',
            ppid=50101, unreadable=True,
        )
        _write_proc_status(p_suns, ruid=my_uid, euid=my_uid, cap_prm='0000000000000000', ppid=50101)
        created.extend([p_sc_cap, p_sc_cg, p_suns])

        with monkeypatch.context() as mp:
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_s = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_snap)
            _, tgt_s = _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=proc_snap)
        assert scan_s == [], scan_s
        assert tgt_s == [], tgt_s

        # 3. `snap` -> `snap-confine` mid-execve race (reproduces moa 357351:snap).
        for label, runner in (
            ('scan', lambda pr: _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=pr)[2]),
            ('target', lambda pr: _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=pr)[1]),
        ):
            proc_exec = tmp_path / f'proc_snap_execve_{label}'
            p_snap_exec = _make_fake_proc_entry(
                proc_exec, 50201,
                comm='snap',
                cmdline=b'/usr/bin/snap\x00run\x00--timer=00:00-24:00/8\x00firmware-updater.firmware-notifier\x00',
                ppid=1, unreadable=True,
            )
            _write_proc_status(p_snap_exec, ruid=my_uid, euid=my_uid, cap_prm='0000000000000000')
            created.append(p_snap_exec)

            def _complete_execve(_s: float, target_proc: Path = p_snap_exec) -> None:
                (target_proc / 'comm').write_text('snap-confine\n', encoding='utf-8')
                (target_proc / 'cmdline').write_bytes(
                    b'/snap/snapd/current/usr/lib/snapd/snap-confine\x00--base\x00core24\x00'
                    b'snap.firmware-updater.firmware-notifier\x00/usr/lib/snapd/snap-exec\x00'
                )
                _write_proc_status(target_proc, ruid=my_uid, euid=my_uid, cap_prm='00000000012800db')

            with monkeypatch.context() as mp:
                mp.setattr(agent.time, 'sleep', _complete_execve)
                unknown = runner(proc_exec)
            assert unknown == [], f'{label}: unexpected unknown procs after execve settle: {unknown}'

        # 4. Non-setuid spoofed user processes with `snap*` names MUST STILL FAIL CLOSED!
        proc_spoof = tmp_path / 'proc_snap_spoof'
        p_bad_snap = _make_fake_proc_entry(
            proc_spoof, 50301,
            comm='snap', cmdline=b'/tmp/evil-snap-build\x00',
            ppid=1, unreadable=True,
        )
        p_bad_sc_bin = _make_fake_proc_entry(
            proc_spoof, 50302,
            comm='snap-confine', cmdline=b'/tmp/evil-snap-confine\x00',
            ppid=1, unreadable=True,
        )
        p_bad_sc_unpriv = _make_fake_proc_entry(
            proc_spoof, 50303,
            comm='snap-confine', cmdline=b'/usr/lib/snapd/snap-confine\x00snap.fake.app\x00',
            ppid=1, unreadable=True,
        )
        p_bad_suns = _make_fake_proc_entry(
            proc_spoof, 50304,
            comm='snap-update-ns', cmdline=b'snap-update-ns\x00--from-snap-confine\x00fake\x00',
            ppid=1, unreadable=True,
        )
        for p in (p_bad_snap, p_bad_sc_bin, p_bad_sc_unpriv, p_bad_suns):
            _write_proc_status(p, ruid=my_uid, euid=my_uid, cap_prm='0000000000000000')
            created.append(p)

        with monkeypatch.context() as mp:
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_bad = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_spoof)
            _, tgt_bad = _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=proc_spoof)
        assert sorted(p['pid'] for p in scan_bad) == [50301, 50302, 50303, 50304], scan_bad
        assert sorted(p['pid'] for p in tgt_bad) == [50301, 50302, 50303, 50304], tgt_bad
    finally:
        _restore_fake_proc_perms(created)


def test_nondumpable_unknown_build_procs_fail_closed_in_both_scan_and_target_check(tmp_path, monkeypatch):
    """#585 regression: unknown unreadable same-euid build processes (`rustc`, `cargo`, `python3`)
    and non-allowlisted mid-execve transitions MUST still fail closed in both `_scan_processes_detailed`
    and `_proc_check_target`, reporting the refreshed comm/cmdline."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable proc permissions require non-root euid')

    cache_root = tmp_path / 'caches'
    target_dir = cache_root / 'builds/wip-idle'
    target_dir.mkdir(parents=True)
    my_uid = os.getuid()
    created: list[Path] = []
    try:
        proc_build = tmp_path / 'proc_build_fail_closed'
        for pid, comm, cmd in (
            (60001, 'rustc', b'/home/tj/.rustup/toolchains/stable/bin/rustc\x00--crate-name\x00cuteafd\x00'),
            (60002, 'cargo', b'cargo\x00build\x00--release\x00'),
            (60003, 'python3', b'/usr/bin/python3\x00scripts/build/wip.sh\x00'),
        ):
            p = _make_fake_proc_entry(proc_build, pid, comm=comm, cmdline=cmd, unreadable=True)
            _write_proc_status(p, ruid=my_uid, euid=my_uid, cap_prm='0000000000000000')
            created.append(p)

        with monkeypatch.context() as mp:
            mp.setattr(agent.time, 'sleep', lambda _s: None)
            _, _, scan_u = _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=proc_build)
            _, tgt_u = _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=proc_build)
        assert sorted(p['pid'] for p in scan_u) == [60001, 60002, 60003], scan_u
        assert sorted(p['pid'] for p in tgt_u) == [60001, 60002, 60003], tgt_u
        assert {p['comm'] for p in scan_u} == {'rustc', 'cargo', 'python3'}
        assert {p['comm'] for p in tgt_u} == {'rustc', 'cargo', 'python3'}

        # Non-allowlisted comm/cmdline mutation during settle MUST stay bounded (<= 2 sleeps),
        # STILL fail closed, and report the fresh comm + cmdline (not the stale pre-execve comm).
        for label, runner in (
            ('scan', lambda pr: _REAL_SCAN_PROCESSES_DETAILED(cache_root, proc_root=pr)[2]),
            ('target', lambda pr: _REAL_PROC_CHECK_TARGET(target_dir, cache_root=cache_root, proc_root=pr)[1]),
        ):
            proc_mut = tmp_path / f'proc_mut_fail_closed_{label}'
            p_mut = _make_fake_proc_entry(
                proc_mut, 60101,
                comm='sh', cmdline=b'/bin/sh\x00-c\x00cargo build\x00',
                unreadable=True,
            )
            _write_proc_status(p_mut, ruid=my_uid, euid=my_uid, cap_prm='0000000000000000')
            created.append(p_mut)
            sleep_count = 0

            def _mutate_to_cargo(_s: float, target_proc: Path = p_mut) -> None:
                nonlocal sleep_count
                sleep_count += 1
                if sleep_count == 1:
                    (target_proc / 'comm').write_text('cargo\n', encoding='utf-8')
                    (target_proc / 'cmdline').write_bytes(b'cargo\x00build\x00--locked\x00')

            with monkeypatch.context() as mp:
                mp.setattr(agent.time, 'sleep', _mutate_to_cargo)
                unknown = runner(proc_mut)
            assert sleep_count == 2, f'{label}: expected bounded 2 settles on comm/cmdline change, got {sleep_count}'
            assert len(unknown) == 1, unknown
            assert unknown[0]['pid'] == 60101
            assert unknown[0]['comm'] == 'cargo'
            assert unknown[0]['cmdline'] == 'cargo build --locked'
    finally:
        _restore_fake_proc_perms(created)


def _release_wip_tree_digest(tree: Path) -> str:
    common = ROOT / 'scripts/lib/release-common.sh'
    res = subprocess.run(
        ['bash', '-c', 'set -euo pipefail; source "$1"; release_wip_tree_digest "$2"', 'test', str(common), str(tree)],
        capture_output=True, text=True, check=True,
    )
    return res.stdout.strip()


def test_multihost_prune_empty_preserves_kept_wip_layout_empty_dirs_and_audits_pruned_parents(cluster):
    """#585/#18798 regression: after removing expired wip-run layouts on apply, prune_empty MUST
    restrict itself strictly to emptied ancestor chains, NEVER enter or delete empty subdirs
    (`share/V41_EXPERT_WORKSPACES`, `share/bin-variants`, `share/lib-variants`) inside kept
    wip-run layouts (preserving release_wip_tree_digest), and emit structured audit rows for
    every removed empty parent directory."""
    raptor_cache = cluster['raptor_cache']
    fresh_ts = FIXED_NOW.timestamp() - 600.0

    # 1. Shared ancestor `wip-run/inst-shared/run-a/` holds both an expired removable layout
    #    and a kept mounted layout whose empty share subdirs carry old (cp -a) mtimes.
    expired_sibling = raptor_cache / 'wip-run/inst-shared/run-a/serve-expired'
    _make_file(expired_sibling / 'bin/cuteafd')
    _backdate_tree(expired_sibling)

    kept_mounted = raptor_cache / 'wip-run/inst-shared/run-a/serve-kept'
    _make_file(kept_mounted / 'bin/cuteafd')
    (kept_mounted / 'share/V41_EXPERT_WORKSPACES').mkdir(parents=True)
    (kept_mounted / 'share/bin-variants').mkdir(parents=True)
    (kept_mounted / 'share/lib-variants').mkdir(parents=True)
    _backdate_tree(kept_mounted)

    # 2. Separate kept layout (recent binary mtime, old mtime on empty share subdirs).
    kept_recent = raptor_cache / 'wip-run/inst-other/run-b/serve-recent'
    _make_file(kept_recent / 'bin/cuteafd', age=fresh_ts)
    (kept_recent / 'share/V41_EXPERT_WORKSPACES').mkdir(parents=True)
    (kept_recent / 'share/bin-variants').mkdir(parents=True)
    _backdate_tree(kept_recent / 'share')

    # 3. Standalone expired layout whose ancestor chain (`inst-emptied/run-empty`) becomes empty.
    expired_solo = raptor_cache / 'wip-run/inst-emptied/run-empty/serve-solo'
    _make_file(expired_solo / 'bin/cuteafd')
    _backdate_tree(raptor_cache / 'wip-run/inst-emptied')

    # 4. Unrelated aged empty dir under wip-run (not emptied by this run -> untouched).
    unrelated_empty = raptor_cache / 'wip-run/unrelated-empty/nested'
    unrelated_empty.mkdir(parents=True)
    _backdate_tree(raptor_cache / 'wip-run/unrelated-empty')

    digest_mounted_before = _release_wip_tree_digest(kept_mounted)
    digest_recent_before = _release_wip_tree_digest(kept_recent)

    c_serving = _container_obj(
        'e' * 64, 'cuteafd-coordinator-live-kept',
        running=True, extra_mounts=[(kept_mounted, '/opt/cuteafd')],
    )
    dk_state = cluster['tmp'] / 'dk_wip_prune.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wip_prune_bin', dk_state, [c_serving])

    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor',
        apply=True,
        actor='agy',
        now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
        docker_bin=str(fake_dk),
    )
    assert ec == 0, rep
    hrep = rep['hosts'][0]
    assert hrep['status'] == 'ok', hrep

    # Expired layouts are deleted; emptied solo ancestor chain is pruned; shared ancestor stays.
    assert not expired_sibling.exists()
    assert not expired_solo.exists()
    assert not (raptor_cache / 'wip-run/inst-emptied/run-empty').exists()
    assert not (raptor_cache / 'wip-run/inst-emptied').exists()
    assert (raptor_cache / 'wip-run/inst-shared/run-a').is_dir()

    # Kept layouts' internal empty directories & digests MUST survive untouched!
    for empty_sub in (
        kept_mounted / 'share/V41_EXPERT_WORKSPACES',
        kept_mounted / 'share/bin-variants',
        kept_mounted / 'share/lib-variants',
        kept_recent / 'share/V41_EXPERT_WORKSPACES',
        kept_recent / 'share/bin-variants',
    ):
        assert empty_sub.is_dir(), f'empty layout subdir unexpectedly pruned: {empty_sub}'
    assert _release_wip_tree_digest(kept_mounted) == digest_mounted_before
    assert _release_wip_tree_digest(kept_recent) == digest_recent_before
    assert unrelated_empty.is_dir()

    # Verify structured gc.delete_intent + gc.delete_result audit rows for every pruned empty parent!
    audit_path = raptor_cache / agent.AUDIT_LOG_FILE
    audit_rows = [json.loads(line) for line in audit_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    empty_parent_intents = [
        r for r in audit_rows if r.get('kind') == 'wip_run_empty_parent' and r.get('event') == 'gc.delete_intent'
    ]
    empty_parent_results = [
        r for r in audit_rows if r.get('kind') == 'wip_run_empty_parent' and r.get('event') == 'gc.delete_result'
    ]
    assert {r['rel'] for r in empty_parent_intents} == {
        'wip-run/inst-emptied/run-empty', 'wip-run/inst-emptied',
    }, empty_parent_intents
    assert {r['rel'] for r in empty_parent_results} == {
        'wip-run/inst-emptied/run-empty', 'wip-run/inst-emptied',
    }, empty_parent_results
    assert all(r['result'] == 'removed' for r in empty_parent_results)


def test_active_job_wrapper_script_same_item_linkage_and_24h_wip_slot_floor(cluster):
    """#585/#18803 regression:
    1. A queued/running job calling a local `.sh` wrapper script mentioning `cuteafd-coordinator-wip-c591` /
       `--slot c591` (and 1-hop sibling helper scripts) protects its WIP container and `builds/wip-c591`.
    2. An active job on `item_id=591` protects WIP slots created by prior succeeded build jobs on `item_id=591`.
    3. A `wip-slots` entry touched within 24h (e.g. 5h ago sitting in a long queue) stays protected even
       under a 3-hour `--older-than-hours 3` Cleanup All run.
    4. An old genuinely-dead unreferenced slot (>24h, closed item, no active job) STILL gets cleanly reclaimed."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    state_dir = raptor_cache.parent
    now_ts = FIXED_NOW.timestamp()
    age_5h = now_ts - 5.0 * 3600.0
    age_48h = now_ts - 48.0 * 3600.0

    # Prepare local wrapper scripts under peerswarm.state/work/data/ (just like real #591/#590 runs).
    work_591 = state_dir / 'work/data/2026/12/11/ergo-i8-decode-591'
    work_591.mkdir(parents=True, exist_ok=True)
    hw_chain_sh = work_591 / 'hw-chain.sh'
    # Review #1902 N5: name ONLY `cuteafd-coordinator-wip-c591` (no `--slot c591`) to isolate container-name matching!
    hw_chain_sh.write_text(
        '#!/usr/bin/env bash\n'
        'docker exec cuteafd-coordinator-wip-c591 nvidia-smi -L\n'
        'bash "$D/hw.sh" ergo-mc-k8-compact-min\n',
        encoding='utf-8',
    )
    hw_helper_sh = work_591 / 'hw.sh'
    hw_helper_sh.write_text(
        '#!/usr/bin/env bash\n'
        'slot=claude-ergo591-sib\n',
        encoding='utf-8',
    )
    build_slot_590 = state_dir / 'work/data/2026/12/11/ergo-mxfp4-i8-590/build-slot.sh'
    build_slot_590.parent.mkdir(parents=True, exist_ok=True)
    build_slot_590.write_text(
        '#!/usr/bin/env bash\n'
        'instance=c590 slot=claude-ergo590\n'
        'python3 scripts/bench/wip-cards.py --arm "b=$instance:$slot"\n',
        encoding='utf-8',
    )
    gate_chain_590 = build_slot_590.parent / 'gate-chain.sh'
    gate_chain_590.write_text('#!/usr/bin/env bash\necho "no slot name directly here"\n', encoding='utf-8')

    # Populate PeerSwarm DB with `item_id` column just like production peerswarm.db.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    # (a) Active queued hardware chain job invoking hw-chain.sh (which mentions ONLY cuteafd-coordinator-wip-c591).
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES ('ergo591-hw-min', 'u-591-hw.service', 'raptor', 'claude', 591, ?, '[]', ?, 'queued')",
        (str(work_591), f'bash {hw_chain_sh} ergo-mc-k8-compact-min'),
    )
    # (b) Prior succeeded slot-build job for item_id=590 + active running follow-up job on item_id=590
    #     whose own script does NOT mention c590!
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES ('ergo590-slot', 'u-590-slot.service', 'raptor', 'claude', 590, ?, '[]', ?, 'succeeded')",
        (str(build_slot_590.parent), f'bash {build_slot_590}'),
    )
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES ('ergo590-gate-chain', 'u-590-gate.service', 'raptor', 'claude', 590, ?, '[]', ?, 'running')",
        (str(build_slot_590.parent), f'bash {gate_chain_590}'),
    )
    # (c) Closed/finished item 400 whose prior job built dead99 (>24h ago) — MUST NOT over-protect!
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES ('dead400-slot', 'u-400-slot.service', 'raptor', 'claude', 400, '/tmp', '[]', "
        "'python3 wip-cards.py --arm b=dead99:claude-dead99', 'succeeded')",
    )
    conn.commit()
    conn.close()

    # Coordinator wip-slots records:
    # - c591: old mtime (48h) -> MUST still be protected via hw-chain.sh active ref!
    # - c590: old mtime (48h) -> MUST still be protected via same-item_id=590 prior job linkage!
    # - c590fresh: 5h old (< 24h) -> MUST be protected even under --older-than-hours 3!
    # - dead99: 48h old (> 24h), no active job -> MUST STILL be reclaimed cleanly!
    for inst, slot_name, slot_age in (
        ('c591', 'claude-ergo591', age_48h),
        ('c590', 'claude-ergo590', age_48h),
        ('c590fresh', 'claude-fresh5h', age_5h),
        ('dead99', 'claude-dead99', age_48h),
    ):
        _make_file(
            raptor_cache / f'wip-slots/{inst}/{slot_name}.json',
            age=slot_age,
            content=json.dumps({'slot': slot_name, 'wip_instance': inst}).encode(),
        )

    # Create remote Spark WIP roots + idle sleep containers on kakapo (all backdated 48h, except c590fresh 5h).
    roots: dict[str, Path] = {}
    containers = []
    top_map = {}
    for idx, (inst, root_age, created_iso) in enumerate((
        ('c591', age_48h, '2026-12-08T00:00:00Z'),
        ('c590', age_48h, '2026-12-08T00:00:00Z'),
        ('c590fresh', age_5h, '2026-12-10T07:00:00Z'),
        ('dead99', age_48h, '2026-12-08T00:00:00Z'),
    )):
        wroot = kakapo_cache / f'builds/wip-{inst}'
        _make_file(wroot / 'slots/s1/META.json', age=root_age)
        _backdate_tree(wroot, age=root_age)
        roots[inst] = wroot
        cid = f'{idx + 1}' * 64
        containers.append(_container_obj(
            cid, f'cuteafd-spark-expert-wip-{inst}',
            running=True, created=created_iso, started=created_iso,
            wip_mount=wroot, wip_instance=inst,
        ))
        top_map[cid] = [0, 'PID PPID COMMAND COMMAND\n10 1 docker-init /sbin/docker-init -- sleep infinity\n11 10 sleep sleep infinity\n']

    # Also test sibling-script token protection (`claude-ergo591-sib` inside hw.sh referenced by hw-chain.sh).
    sib_wip_run = kakapo_cache / 'wip-run/claude-ergo591-sib/serve-x'
    _make_file(sib_wip_run / 'bin/cuteafd', age=age_48h)
    _backdate_tree(sib_wip_run, age=age_48h)

    dk_state = cluster['tmp'] / 'dk_591_slots.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_591_slots_bin', dk_state, containers, top_map=top_map)

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(kakapo_cache),
            'docker_bin': str(fake_dk),
        })

    # Run apply with --older-than-hours 3 --allow-busy (matching TJ's 3h Cleanup All!).
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='kakapo',
        older_than_hours=3.0,
        allow_busy=True,
        apply=True,
        actor='operator-ui',
        now_utc=FIXED_NOW,
        remote_runner=run_kakapo,
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    kh = rep['hosts'][0]
    assert kh['status'] == 'ok', kh

    # 1, 2, 3: c591 (wrapper script), c590 (same item_id prior job), c590fresh (5h < 24h wip-slot floor),
    #          and sib_wip_run (1-hop sibling hw.sh) MUST ALL SURVIVE intact!
    assert (roots['c591'] / 'slots/s1/META.json').is_file()
    assert (roots['c590'] / 'slots/s1/META.json').is_file()
    assert (roots['c590fresh'] / 'slots/s1/META.json').is_file()
    assert (sib_wip_run / 'bin/cuteafd').is_file()

    # 4: dead99 (>24h, closed item, no active job): single pass removes container AND unlocked builds/wip-dead99!
    assert not roots['dead99'].exists()
    removed_targets = {r['target'] for r in kh['removed']}
    assert 'cuteafd-spark-expert-wip-dead99' in removed_targets, removed_targets
    assert str(agent.real(roots['dead99'])) in removed_targets, removed_targets
    assert 'cuteafd-spark-expert-wip-c591' not in removed_targets
    assert 'cuteafd-spark-expert-wip-c590' not in removed_targets
    assert 'cuteafd-spark-expert-wip-c590fresh' not in removed_targets
    assert json.loads(dk_state.read_text())['removed'] == ['4' * 64]


def test_wip_container_removal_defers_build_root_and_wip_run_to_next_run(cluster):
    """Item #979: Single-pass container -> path unlocking in --plan and --apply:
    - Removing an idle WIP container in Phase 1 unlocks its `builds/wip-<inst>` and `wip-run/<inst>`
      in Phase 2 of the SAME run (with `idle_after_container_removal` + `depends_on_container_ids`),
      removing both the container and its dirs in ONE pass;
    - If Phase 1 `docker rm` FAILS for that container, Phase 2 MUST KEEP both `builds/wip-<inst>`
      and `wip-run/<inst>` while still reclaiming already-orphaned paths."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    # 1. Unprotected idle WIP container + its builds/wip-defer1 + wip-run/defer1/s1/serve-a.
    defer_root = kakapo_cache / 'builds/wip-defer1'
    _make_file(defer_root / 'slots/s1/META.json', age=age_48h, content=b'x' * 8192)
    _backdate_tree(defer_root, age=age_48h)
    defer_run = kakapo_cache / 'wip-run/defer1/s1/serve-a'
    _make_file(defer_run / 'bin/cuteafd', age=age_48h, content=b'y' * 4096)
    _backdate_tree(kakapo_cache / 'wip-run/defer1', age=age_48h)

    # 2. Already-orphaned WIP root (no container) -> eligible independently!
    orphan_root = kakapo_cache / 'builds/wip-already-orphan'
    _make_file(orphan_root / 'slots/s1/META.json', age=age_48h, content=b'z' * 4096)
    _backdate_tree(orphan_root, age=age_48h)

    cid = 'd' * 64
    c_defer = _container_obj(
        cid, 'cuteafd-spark-expert-wip-defer1',
        running=True, created='2026-12-08T00:00:00Z', started='2026-12-08T00:00:00Z',
        wip_mount=defer_root, wip_instance='defer1',
    )
    top_map = {
        cid: [0, 'PID PPID COMMAND COMMAND\n10 1 docker-init /sbin/docker-init -- sleep infinity\n11 10 sleep sleep infinity\n'],
    }
    # First test fail-closed behavior when docker rm fails in Phase 1!
    dk_state_fail = cluster['tmp'] / 'dk_defer_fail.json'
    fake_dk_fail = _make_fake_docker(
        cluster['tmp'] / 'dk_defer_fail_bin', dk_state_fail, [c_defer],
        top_map=top_map, fail_rm_ids=[cid],
    )
    res_fail = agent.run_host_agent({
        'host': 'kakapo',
        'role': 'lan-build-seed',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(kakapo_cache),
        'docker_bin': str(fake_dk_fail),
    })
    assert res_fail['status'] == 'partial_error', res_fail
    assert not orphan_root.exists()  # unrelated orphan still cleaned
    assert (defer_root / 'slots/s1/META.json').is_file()  # MUST survive failed docker rm!
    assert (defer_run / 'bin/cuteafd').is_file()  # MUST survive failed docker rm!

    # Now recreate orphan_root and verify clean single-pass plan + apply when docker rm succeeds!
    _make_file(orphan_root / 'slots/s1/META.json', age=age_48h, content=b'z' * 4096)
    _backdate_tree(orphan_root, age=age_48h)
    dk_state = cluster['tmp'] / 'dk_defer_i1.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_defer_i1_bin', dk_state, [c_defer], top_map=top_map)

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)})

    plan_file = cluster['tmp'] / 'single_pass_plan.json'
    ec_p1, rep_p1 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        apply=False, plan_out=plan_file, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p1 == 0, rep_p1
    kh_p1 = rep_p1['hosts'][0]
    p1_cands = {c['target']: c for c in kh_p1['candidates']}
    assert 'cuteafd-spark-expert-wip-defer1' in p1_cands
    assert str(agent.real(orphan_root)) in p1_cands
    assert str(agent.real(defer_root)) in p1_cands
    assert str(agent.real(defer_run)) in p1_cands
    assert p1_cands[str(agent.real(defer_root))]['reason'] == 'idle_after_container_removal'
    assert p1_cands[str(agent.real(defer_root))]['meta']['depends_on_container_ids'] == [cid]
    assert p1_cands[str(agent.real(defer_run))]['reason'] == 'idle_after_container_removal'
    assert p1_cands[str(agent.real(defer_run))]['meta']['depends_on_container_ids'] == [cid]
    expected_bytes = sum(int(c.get('bytes', 0)) for c in kh_p1['candidates'])
    assert kh_p1['totals']['reclaimable_bytes'] == expected_bytes and expected_bytes > 0

    # Single-pass --apply --plan-in removes container + orphan_root + defer_root + defer_run in ONE pass!
    ec_a1, rep_a1 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        apply=True, actor='agy', plan_in=plan_file, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a1 == 0, rep_a1
    assert json.loads(dk_state.read_text())['removed'] == [cid]
    assert not orphan_root.exists()
    assert not defer_root.exists()
    assert not defer_run.exists()
    removed_by_target = {r['target']: r for r in rep_a1['hosts'][0]['removed']}
    assert removed_by_target[str(agent.real(defer_root))]['meta']['unlocked_by_container_ids'] == [cid]
    assert removed_by_target[str(agent.real(defer_run))]['meta']['unlocked_by_container_ids'] == [cid]


def test_wrapper_script_traversal_absolute_workdir_relative_and_3_levels_deep(cluster):
    """Review #1902 I2: wrapper traversal MUST preserve absolute paths (never basename them into the
    invoking wrapper's dir), resolve relative paths against BOTH the script's parent dir AND job workdir,
    traverse up to 3 hops deep with cycle guards, and protect slots named only at level 3."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    state_dir = raptor_cache.parent
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    dir_a = state_dir / 'work/data/2026/12/11/chain-a'
    dir_b = state_dir / 'work/data/2026/12/11/chain-b'
    job_wd = state_dir / 'peers/claude/tasks/chain-wd'
    for d in (dir_a, dir_b, job_wd / 'helpers/sub'):
        d.mkdir(parents=True, exist_ok=True)

    # Hop 0: /abs/chain-a/wrap.sh -> calls absolute path in a DIFFERENT directory (/abs/chain-b/chain2.sh)
    wrap_sh = dir_a / 'wrap.sh'
    chain2_sh = dir_b / 'chain2.sh'
    level2_sh = job_wd / 'helpers/level2.sh'
    level3_sh = job_wd / 'helpers/sub/level3.sh'

    wrap_sh.write_text(f'#!/usr/bin/env bash\nbash {chain2_sh}\n', encoding='utf-8')
    # Hop 1: chain2.sh -> calls relative path `helpers/level2.sh` which lives ONLY under job workdir (NOT dir_b!)
    chain2_sh.write_text('#!/usr/bin/env bash\nbash helpers/level2.sh\n', encoding='utf-8')
    # Hop 2: helpers/level2.sh -> calls relative path `sub/level3.sh` relative to level2.sh's own parent dir!
    level2_sh.write_text('#!/usr/bin/env bash\nbash sub/level3.sh\n', encoding='utf-8')
    # Hop 3: helpers/sub/level3.sh -> ONLY file mentioning zz9, plus cycle back-ref, bare ext list, and pytest test path!
    level3_sh.write_text(
        f'#!/usr/bin/env bash\n'
        f'echo "extensions: .rs/.md/.py"\n'
        f'pytest tests/integration/test_in_container_only.py || true\n'
        f'docker exec cuteafd-coordinator-wip-zz9 nvidia-smi -L\n'
        f'echo "cycle guard test" && true || bash {wrap_sh}\n',
        encoding='utf-8',
    )

    # Direct helper check: extracts zz9 at hop 3 with zero scan failures despite cycle!
    base_roots = (Path(os.path.realpath(cluster['repo'])), Path(os.path.realpath(state_dir)))
    toks, _paths, failures = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {wrap_sh}', str(job_wd), base_roots,
    )
    assert failures == [], failures
    assert 'zz9' in toks and 'cuteafd-coordinator-wip-zz9' in toks, toks

    # End-to-end check: active job protects zz9 container + root while unrelated dead88 container is reclaimed!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES ('chain-deep-zz9', 'u-zz9.service', 'raptor', 'claude', ?, '[]', ?, 'queued')",
        (str(job_wd), f'bash {wrap_sh}'),
    )
    conn.commit()
    conn.close()

    zz9_root = kakapo_cache / 'builds/wip-zz9'
    dead_root = kakapo_cache / 'builds/wip-dead88'
    for r in (zz9_root, dead_root):
        _make_file(r / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(r, age=age_48h)

    c_zz9 = _container_obj(
        'a' * 64, 'cuteafd-spark-expert-wip-zz9',
        running=True, created='2026-12-08T00:00:00Z', started='2026-12-08T00:00:00Z',
        wip_mount=zz9_root, wip_instance='zz9',
    )
    c_dead = _container_obj(
        'b' * 64, 'cuteafd-spark-expert-wip-dead88',
        running=True, created='2026-12-08T00:00:00Z', started='2026-12-08T00:00:00Z',
        wip_mount=dead_root, wip_instance='dead88',
    )
    top_map = {
        'a' * 64: [0, 'PID PPID COMMAND COMMAND\n10 1 sleep sleep infinity\n'],
        'b' * 64: [0, 'PID PPID COMMAND COMMAND\n11 1 sleep sleep infinity\n'],
    }
    dk_state = cluster['tmp'] / 'dk_i2_deep.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_i2_deep_bin', dk_state, [c_zz9, c_dead], top_map=top_map)

    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    assert rep['liveness']['script_scan_failures'] == []
    assert rep['liveness']['wip_slot_removal_blocked'] is False
    assert json.loads(dk_state.read_text())['removed'] == ['b' * 64]
    assert zz9_root.exists()


def test_active_job_script_truncation_unreadable_fifo_and_cap_fail_closed(cluster):
    """Review #1902 I3: truncated (> 64 KiB), unreadable, non-regular (FIFO), missing, or file-cap-exceeded
    active-job scripts MUST NEVER fail open silently — they must be recorded in liveness/warnings, shown in
    human report, and block WIP container, wip_root, and wip_run removal while non-WIP kinds still proceed."""
    if os.geteuid() == 0:
        pytest.skip('0o000 unreadable script permission check requires non-root euid')

    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    state_dir = raptor_cache.parent
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0
    scripts_dir = state_dir / 'work/data/2026/12/11/i3-cases'
    scripts_dir.mkdir(parents=True, exist_ok=True)

    # Prepare WIP container + wip_root + wip_run + unrelated non-WIP build on kakapo.
    wip_root = kakapo_cache / 'builds/wip-victim'
    wip_run = kakapo_cache / 'wip-run/victim/s1/serve-x'
    _make_file(wip_root / 'slots/s1/META.json', age=age_48h)
    _backdate_tree(wip_root, age=age_48h)
    _make_file(wip_run / 'bin/cuteafd', age=age_48h)
    _backdate_tree(kakapo_cache / 'wip-run/victim', age=age_48h)

    cid = 'c' * 64
    c_victim = _container_obj(
        cid, 'cuteafd-spark-expert-wip-victim',
        running=True, created='2026-12-08T00:00:00Z', started='2026-12-08T00:00:00Z',
        wip_mount=wip_root, wip_instance='victim',
    )
    top_map = {cid: [0, 'PID PPID COMMAND COMMAND\n10 1 sleep sleep infinity\n']}
    dk_state = cluster['tmp'] / 'dk_i3.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_i3_bin', dk_state, [c_victim], top_map=top_map)

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)})

    # Sub-case A: Truncated (> _JOB_SCRIPT_MAX_BYTES) active script where slot token appears past the cap.
    big_sh = scripts_dir / 'big-over-cap.sh'
    pad_lines = (mh._JOB_SCRIPT_MAX_BYTES // 6) + 200
    big_sh.write_text(
        '#!/usr/bin/env bash\n' + ('# pad\n' * pad_lines) + 'docker exec cuteafd-coordinator-wip-victim true\n',
        encoding='utf-8',
    )
    assert big_sh.stat().st_size > mh._JOB_SCRIPT_MAX_BYTES
    nonwip_a = kakapo_cache / 'builds/old-nonwip-a'
    _make_file(nonwip_a / 'blob', age=age_48h)
    _backdate_tree(nonwip_a, age=age_48h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9101, 'big-wrap-job', 'u-9101.service', 'raptor', 'claude', ?, '[]', ?, 'running')",
        (str(scripts_dir), f'bash {big_sh}'),
    )
    conn.commit()
    conn.close()

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    assert rep_p['liveness']['wip_slot_removal_blocked'] is True
    assert any(sf['reason'] == 'truncated' and sf['job_id'] == 9101 for sf in rep_p['liveness']['script_scan_failures'])
    human_p = mh.format_human_report(rep_p)
    assert 'active script scan incomplete' in human_p
    assert 'wip_liveness_incomplete:#9101' in human_p

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    kh_a = rep_a['hosts'][0]
    assert any('active_script_scan_incomplete' in w for w in kh_a['warnings']), kh_a['warnings']
    assert json.loads(dk_state.read_text())['removed'] == []
    assert wip_root.exists()
    assert wip_run.exists()
    assert not nonwip_a.exists()  # Non-WIP builds still proceed!
    kept_a = {k['target']: k['reasons'] for k in kh_a['kept']}
    assert any('wip_liveness_incomplete:#9101(truncated:' in r for r in kept_a['cuteafd-spark-expert-wip-victim'])
    assert any('wip_liveness_incomplete:#9101(truncated:' in r for r in kept_a[str(agent.real(wip_root))])
    assert any('wip_liveness_incomplete:#9101(truncated:' in r for r in kept_a[str(agent.real(wip_run))])

    # Sub-case B: Unreadable (`chmod 000`) AND non-regular (FIFO) active scripts -> no hang, both reported & fail-closed!
    unreadable_sh = scripts_dir / 'secret.sh'
    unreadable_sh.write_text('#!/usr/bin/env bash\necho hidden\n', encoding='utf-8')
    os.chmod(unreadable_sh, 0o000)
    fifo_sh = scripts_dir / 'pipe.sh'
    os.mkfifo(fifo_sh)
    nonwip_b = kakapo_cache / 'builds/old-nonwip-b'
    _make_file(nonwip_b / 'blob', age=age_48h)
    _backdate_tree(nonwip_b, age=age_48h)
    try:
        conn = sqlite3.connect(str(cluster['db']))
        conn.execute('DELETE FROM jobs')
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
            "VALUES (9102, 'unreadable-fifo-job', 'u-9102.service', 'raptor', 'claude', ?, '[]', ?, 'queued')",
            (str(scripts_dir), f'bash {unreadable_sh} {fifo_sh}'),
        )
        conn.commit()
        conn.close()

        ec_b, rep_b = mh.run_multihost_gc(
            cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
            allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW, remote_runner=run_kakapo,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_b == 0, rep_b
        reasons_seen = {sf['reason'] for sf in rep_b['liveness']['script_scan_failures']}
        assert {'unreadable', 'non_regular'}.issubset(reasons_seen), rep_b['liveness']['script_scan_failures']
        assert json.loads(dk_state.read_text())['removed'] == []
        assert wip_root.exists() and wip_run.exists()
        assert not nonwip_b.exists()
    finally:
        os.chmod(unreadable_sh, 0o644)

    # Sub-case C: Missing referenced script AND file-cap (> _JOB_SCRIPT_MAX_FILES) active script -> both fail closed!
    cap_dir = scripts_dir / 'cap-chain'
    cap_dir.mkdir(parents=True, exist_ok=True)
    many_refs = []
    for i in range(mh._JOB_SCRIPT_MAX_FILES + 1):
        h = cap_dir / f'h{i}.sh'
        h.write_text('#!/usr/bin/env bash\necho ok\n', encoding='utf-8')
        many_refs.append(f'bash {h}')
    cap_entry = cap_dir / 'entry.sh'
    cap_entry.write_text('#!/usr/bin/env bash\n' + '\n'.join(many_refs) + f'\nbash {cap_dir / "missing.sh"}\n', encoding='utf-8')
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9103, 'cap-missing-job', 'u-9103.service', 'raptor', 'claude', ?, '[]', ?, 'running')",
        (str(cap_dir), f'bash {cap_entry}'),
    )
    conn.commit()
    conn.close()

    ec_c, rep_c = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_c == 0, rep_c
    c_reasons = {sf['reason'] for sf in rep_c['liveness']['script_scan_failures']}
    assert {'file_cap_exceeded', 'missing'}.issubset(c_reasons), rep_c['liveness']['script_scan_failures']
    assert rep_c['hosts'][0]['candidates'] == []


def test_wip_slots_record_item_id_metadata_and_unbounded_item_job_history(cluster):
    """Review #1902 N1 + N2:
    1. `release_record_wip_slot` writes `item_id`, `workdir`, and `branch` so `_load_wip_slots_state`
       protects aged (>24h) slots directly via their recorded `item_id` when any active job shares it.
    2. Same-item prior finished job linkage scans ALL finished jobs of active items (beyond 24 jobs)."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    # 1. Invoke real `release_record_wip_slot` from scripts/lib/release-common.sh in a git worktree!
    wt = cluster['tmp'] / 'wt_n1'
    wt.mkdir(parents=True)
    subprocess.run(['git', 'init', '-b', 'work/agy/item-777-test', str(wt)], check=True, capture_output=True)
    common = ROOT / 'scripts/lib/release-common.sh'
    env = {
        **minimal_env(),
        'CUTEAFD_CACHE_ROOT': str(raptor_cache),
        'WIP_INSTANCE': 'n1inst',
        'PEERSWARM_ITEM_ID': '777',
    }
    subprocess.run(
        ['bash', '-c', 'set -euo pipefail; source "$1"; repo_root="$2"; release_record_wip_slot "$3"',
         'test', str(common), str(wt), 'slot-n1-777'],
        check=True, env=env, capture_output=True, text=True,
    )
    rec_path = raptor_cache / 'wip-slots/n1inst/slot-n1-777.json'
    rec = json.loads(rec_path.read_text(encoding='utf-8'))
    assert rec['slot'] == 'slot-n1-777'
    assert rec['wip_instance'] == 'n1inst'
    assert rec['item_id'] == 777
    assert rec['workdir'] == os.path.realpath(wt)
    assert rec['branch'] == 'work/agy/item-777-test'
    # Backdate > 24h so protection MUST come from item_id metadata, NOT the 24h mtime floor!
    os.utime(rec_path, (age_48h, age_48h))
    os.utime(raptor_cache / 'wip-slots/slot-n1-777.json', (age_48h, age_48h))

    # 2. Item 888: build slot job #100 followed by 30 unrelated finished jobs (#101..#130) + active job #131
    #    (old 24-job cap would drop #100!).
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (201, 'active-777', 'u-201.service', 'raptor', 'claude', 777, '/tmp', '[]', 'echo waiting', 'queued')"
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (100, 'slot-build-888', 'u-100.service', 'raptor', 'claude', 888, '/tmp', '[]', "
        "'WIP_INSTANCE=deep888 ./wip.sh --slot claude-deep888', 'succeeded')"
    )
    for jid in range(101, 131):
        conn.execute(
            "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
            "VALUES (?, ?, ?, 'raptor', 'claude', 888, '/tmp', '[]', 'echo rerun', 'succeeded')",
            (jid, f'rerun-{jid}', f'u-{jid}.service'),
        )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (131, 'active-888', 'u-131.service', 'raptor', 'claude', 888, '/tmp', '[]', 'echo active', 'running')"
    )
    conn.commit()
    conn.close()

    r_n1 = kakapo_cache / 'builds/wip-n1inst'
    r_deep = kakapo_cache / 'builds/wip-deep888'
    for r in (r_n1, r_deep):
        _make_file(r / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(r, age=age_48h)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_n12', cluster['tmp'] / 'dk_n12.json', [])
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        older_than_hours=3.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    kh = rep['hosts'][0]
    assert kh['candidates'] == [], kh['candidates']
    kept_map = {k['target']: k['reasons'] for k in kh['kept']}
    assert any('active_wip_slot:n1inst' in r for r in kept_map[str(agent.real(r_n1))]), kept_map
    assert any('referenced_by_active_item_job:#100' in r for r in kept_map[str(agent.real(r_deep))]), kept_map


def test_inline_c_dirname_chained_vars_env_and_container_paths_parsing(tmp_path, monkeypatch):
    """Review #1907 I1 + N1 + N2 + container-path filtering:
    1. `bash -c` / `sh -c` / `bash -lc` / `python3 -c` NEVER treat the inline body as a filename;
       they extract WIP tokens directly from the inline body AND scan scripts referenced inside it.
    2. `$(dirname "$0")`, `$(dirname "${BASH_SOURCE[0]}")`, `$(cd "$(dirname ...)" && pwd)`,
       `$(dirname "$D")`, `${BASH_SOURCE%/*}`, `${0%/*}`, and `)` lookbehind work cleanly.
    3. Bare chained dir vars (`T=$D`, `U=${T}` — N1), `$HOME/...`, `mktemp` ephemeral vars,
       and workdir-resolvable inherited vars (N2) work cleanly.
    4. Container-internal paths after `docker run`/`docker exec`/`bwrap` or under known container
       mount prefixes (`/work/src/`, `/wip/`, `/workspace/`, `/opt/`) are ignored
       while still extracting WIP container tokens and scanning post-`&&` host scripts."""
    state_dir = tmp_path / 'state'
    work_dir = state_dir / 'work' / 'task'
    sub_dir = work_dir / 'sub'
    sub_dir.mkdir(parents=True)
    base_roots = (Path(os.path.realpath(state_dir)),)

    # 1. Inline bash -c, sh -c, bash -lc (#10579 shape), python3 -c
    foo_sh = work_dir / 'foo.sh'
    foo_sh.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-in1 true\n', encoding='utf-8')
    cap_sh = work_dir / 'capture.sh'
    cap_sh.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=cap579\n', encoding='utf-8')
    py_sub = work_dir / 'py_helper.sh'
    py_sub.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-py1 true\n', encoding='utf-8')

    t1, _p1, f1 = mh._extract_wip_tokens_and_paths_from_job(
        f"bash -c 'bash {foo_sh} && echo wip-xyz'", str(work_dir), base_roots,
    )
    assert f1 == [], f1
    assert {'in1', 'cuteafd-coordinator-wip-in1', 'xyz', 'wip-xyz'}.issubset(set(t1)), t1

    t2, _p2, f2 = mh._extract_wip_tokens_and_paths_from_job(
        'bash -c \'echo "ae3750cc  PACKET-SHA256SUMS" | sha256sum -c --strict - && exec bash ./capture.sh\'',
        str(work_dir), base_roots,
    )
    assert f2 == [], f2
    assert 'cap579' in t2, t2

    t3, _p3, f3 = mh._extract_wip_tokens_and_paths_from_job(
        f'python3 -c \'import subprocess; subprocess.run(["bash", "{py_sub}"]); print("wip-pytok")\'',
        str(work_dir), base_roots,
    )
    assert f3 == [], f3
    assert {'py1', 'pytok', 'wip-pytok'}.issubset(set(t3)), t3

    # 2. Self-dir expressions + N1 bare chained dir vars + `)` lookbehind guard
    (sub_dir / 'hw1.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=dn1\n', encoding='utf-8')
    (sub_dir / 'hw2.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=dn2\n', encoding='utf-8')
    (sub_dir / 'hw3.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=dn3\n', encoding='utf-8')
    (sub_dir / 'hw4.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=dn4\n', encoding='utf-8')
    (work_dir / 'parent_hw.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=dnparent\n', encoding='utf-8')
    (sub_dir / 'chained.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=chainn1\n', encoding='utf-8')
    driver_dn = sub_dir / 'driver_dn.sh'
    driver_dn.write_text(
        '#!/usr/bin/env bash\n'
        'bash "$(dirname "$0")/hw1.sh"\n'
        'bash "$(dirname "${BASH_SOURCE[0]}")/hw2.sh"\n'
        'bash "${BASH_SOURCE%/*}/hw3.sh"\n'
        'bash "$(dirname "$(readlink -f "$0")")/hw4.sh"\n'
        'D=$(cd "$(dirname "$0")" && pwd)\n'
        'P=$(dirname "$D")\n'
        'T=$D\n'
        'U="${T}"\n'
        'bash "$P/parent_hw.sh"\n'
        'bash "$U/chained.sh"\n'
        'echo "ignore_unknown=$(some_func)/should_not_be_root_abs.sh"\n',
        encoding='utf-8',
    )
    t4, _p4, f4 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {driver_dn}', str(work_dir), base_roots,
    )
    assert f4 == [], f4
    assert {'dn1', 'dn2', 'dn3', 'dn4', 'dnparent', 'chainn1'}.issubset(set(t4)), t4

    # 3. N2: $HOME expansion, mktemp ephemeral vars, inherited var resolving under workdir vs missing
    monkeypatch.setenv('HOME', str(state_dir))
    (work_dir / 'home_target.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=hometok\n', encoding='utf-8')
    (work_dir / 'sib_target.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=sibtok\n', encoding='utf-8')
    env_driver = work_dir / 'env_driver.sh'
    env_driver.write_text(
        '#!/usr/bin/env bash\n'
        'S=$HOME/work/task\n'
        'G=$(mktemp -d "$S/tmp.XXXXXX")\n'
        'cat <<EOF > "$G/ephemeral.sh"\n'
        'echo ok\n'
        'EOF\n'
        'bash "$G/ephemeral.sh"\n'
        'bash "$S/home_target.sh"\n'
        'bash "$UNDEF_DIR/sib_target.sh"\n',
        encoding='utf-8',
    )
    t5, _p5, f5 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {env_driver}', str(work_dir), base_roots,
    )
    assert f5 == [], f5
    assert {'hometok', 'sibtok'}.issubset(set(t5)), t5

    # Truly unresolvable inherited env var still fails closed with unresolved_relative
    env_bad = work_dir / 'env_bad.sh'
    env_bad.write_text('#!/usr/bin/env bash\nbash "$UNKNOWN_ROOT/nonexistent_helper.sh"\n', encoding='utf-8')
    _t5b, _p5b, f5b = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {env_bad}', str(work_dir), base_roots,
    )
    assert any(f['reason'] == 'unresolved_relative' for f in f5b), f5b

    # 4. Container-internal paths (#10580/#10584 shape) + post-docker host script + docker exec WIP token
    post_sh = work_dir / 'post_docker.sh'
    post_sh.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=afterdk\n', encoding='utf-8')
    docker_cmd = (
        "bash -lc '\n"
        "set -euo pipefail\n"
        'docker exec cuteafd-coordinator-wip-dk1 bash /wip/source/scripts/inner.sh\n'
        'docker run --rm --gpus all -v "$PWD":/work/src:ro \\\n'
        '  cuteafd-coordinator-dev:tc-abc \\\n'
        '  pytest -v /work/src/tests/integration/test_a.py \\\n'
        '    /workspace/cuteafd/scripts/in_container.py \\\n'
        '    /opt/gate/preflight.sh /export-slots/check.sh && bash ./post_docker.sh\n'
        "'"
    )
    t6, _p6, f6 = mh._extract_wip_tokens_and_paths_from_job(docker_cmd, str(work_dir), base_roots)
    assert f6 == [], f6
    assert {'dk1', 'cuteafd-coordinator-wip-dk1', 'afterdk'}.issubset(set(t6)), t6


def test_resolve_before_driver_skip_scans_local_and_untracked_skips_clean_tracked(tmp_path):
    """Review #1907 I2: resolve candidate paths BEFORE skipping drivers.
    - Job-local `./run.sh` in `peerswarm.state/work/data/...` IS scanned (NEVER skipped!).
    - Untracked `<worktree>/scripts/dev/my-hw-chain.sh` IS scanned (NEVER skipped!).
    - Dirty modified tracked `<worktree>/run.sh` IS scanned!
    - Clean unmodified git-tracked `<worktree>/wip.sh` IS skipped cleanly."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-b', 'main', str(repo)], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), 'config', 'user.email', 'test@example.com'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), 'config', 'user.name', 'Test'], check=True, capture_output=True)

    (repo / 'scripts/lib').mkdir(parents=True)
    (repo / 'scripts/dev').mkdir(parents=True)
    (repo / 'scripts/lib/release-common.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    # Clean tracked wip.sh intentionally references a nonexistent script & exceeds 1 MiB — skipping avoids noise.
    (repo / 'wip.sh').write_text(
        '#!/usr/bin/env bash\n' + ('# pad\n' * 200000) + 'bash /nonexistent/should_be_skipped.sh\n',
        encoding='utf-8',
    )
    (repo / 'run.sh').write_text('#!/usr/bin/env bash\necho clean\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(repo), 'add', 'scripts/lib/release-common.sh', 'wip.sh', 'run.sh'], check=True, capture_output=True)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'init'], check=True, capture_output=True)

    state_dir = repo / 'peerswarm.state'
    local_task = state_dir / 'work/data/2026/12/11/task-rs1'
    local_task.mkdir(parents=True)
    # 1. Relative ./run.sh inside peerswarm.state/work/data/... naming rs1 -> MUST be scanned!
    (local_task / 'run.sh').write_text(
        '#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-rs1 true\n', encoding='utf-8',
    )
    # 2. Untracked <worktree>/scripts/dev/my-hw-chain.sh naming rs2 -> MUST be scanned!
    untracked_dev = repo / 'scripts/dev/my-hw-chain.sh'
    untracked_dev.write_text(
        '#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-rs2 true\n', encoding='utf-8',
    )

    base_roots = (Path(os.path.realpath(repo)), Path(os.path.realpath(state_dir)))
    cache: dict[Path, frozenset[str] | None] = {}

    # Case 1: relative ./run.sh in scratch task dir
    t1, _p1, f1 = mh._extract_wip_tokens_and_paths_from_job(
        'bash ./run.sh', str(local_task), base_roots, tracked_files_cache=cache,
    )
    assert f1 == [], f1
    assert 'rs1' in t1 and 'cuteafd-coordinator-wip-rs1' in t1, t1

    # Case 2: untracked scripts/dev/my-hw-chain.sh in repo checkout
    t2, _p2, f2 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {untracked_dev}', str(repo), base_roots, tracked_files_cache=cache,
    )
    assert f2 == [], f2
    assert 'rs2' in t2 and 'cuteafd-coordinator-wip-rs2' in t2, t2

    # Case 3: clean git-tracked wip.sh -> skipped cleanly with 0 failures!
    t3, _p3, f3 = mh._extract_wip_tokens_and_paths_from_job(
        './wip.sh --slot my-clean-slot', str(repo), base_roots, tracked_files_cache=cache,
    )
    assert f3 == [], f3
    assert 'my-clean-slot' in t3, t3

    # Case 4: locally modified (dirty) tracked run.sh -> NOT skipped, scanned for rs3!
    (repo / 'run.sh').write_text(
        '#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-rs3 true\n', encoding='utf-8',
    )
    t4, _p4, f4 = mh._extract_wip_tokens_and_paths_from_job(
        'bash ./run.sh', str(repo), base_roots, tracked_files_cache={},
    )
    assert f4 == [], f4
    assert 'rs3' in t4, t4


def test_out_of_root_zero_stat_and_o_nofollow_symlink_swap(tmp_path, monkeypatch):
    """Review #1907 N3:
    1. Out-of-root paths (e.g. `/mnt/sparknest/...`) MUST fail `outside_allowed_roots` lexically
       with ZERO `os.lstat`/`os.stat`/`os.path.realpath` calls (preventing FUSE mount stalls).
    2. In-root symlink escaping to an out-of-root file reports `outside_allowed_roots` and NEVER reads it.
    3. `_read_bounded_regular_script` opens with `O_NOFOLLOW` and refuses symlinks."""
    state_dir = tmp_path / 'state'
    work_dir = state_dir / 'work'
    work_dir.mkdir(parents=True)
    outside_dir = tmp_path / 'outside'
    outside_dir.mkdir()
    secret_sh = outside_dir / 'secret.sh'
    secret_sh.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=leaked_secret\n', encoding='utf-8')
    escape_link = work_dir / 'escape.sh'
    escape_link.symlink_to(secret_sh)

    # Guard os.lstat, os.stat, and os.path.realpath against touching /mnt/sparknest!
    real_lstat = os.lstat
    real_stat = os.stat
    real_realpath = os.path.realpath
    mnt_touches: list[str] = []

    def guarded_lstat(path, *args, **kwargs):
        if str(path).startswith('/mnt/sparknest'):
            mnt_touches.append(f'lstat:{path}')
            raise AssertionError(f'must not lstat out-of-root FUSE path: {path}')
        return real_lstat(path, *args, **kwargs)

    def guarded_stat(path, *args, **kwargs):
        if str(path).startswith('/mnt/sparknest'):
            mnt_touches.append(f'stat:{path}')
            raise AssertionError(f'must not stat out-of-root FUSE path: {path}')
        return real_stat(path, *args, **kwargs)

    def guarded_realpath(path, *args, **kwargs):
        if str(path).startswith('/mnt/sparknest'):
            mnt_touches.append(f'realpath:{path}')
            raise AssertionError(f'must not realpath out-of-root FUSE path: {path}')
        return real_realpath(path, *args, **kwargs)

    monkeypatch.setattr(os, 'lstat', guarded_lstat)
    monkeypatch.setattr(os, 'stat', guarded_stat)
    monkeypatch.setattr(os.path, 'realpath', guarded_realpath)

    base_roots = (Path(real_realpath(state_dir)),)
    fuse_driver = work_dir / 'fuse_ref.sh'
    fuse_driver.write_text(
        '#!/usr/bin/env bash\n'
        'bash /mnt/sparknest/hf-home/slow_script.sh\n'
        f'bash {escape_link}\n',
        encoding='utf-8',
    )
    toks, _paths, fails = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {fuse_driver}', str(work_dir), base_roots,
    )
    assert mnt_touches == [], mnt_touches
    assert 'leaked_secret' not in toks, toks
    reasons_by_script = {f['script']: f['reason'] for f in fails}
    assert reasons_by_script.get('/mnt/sparknest/hf-home/slow_script.sh') == 'outside_allowed_roots', fails
    assert reasons_by_script.get(str(real_realpath(secret_sh))) == 'outside_allowed_roots', fails

    # Direct O_NOFOLLOW verification on _read_bounded_regular_script (even for an in-root symlink!).
    in_root_real = work_dir / 'real_target.sh'
    in_root_real.write_text('#!/usr/bin/env bash\necho hi\n', encoding='utf-8')
    in_root_link = work_dir / 'link_target.sh'
    in_root_link.symlink_to(in_root_real)
    text, status, _detail, _ino = mh._read_bounded_regular_script(in_root_link)
    assert text == ''
    assert status == 'unreadable'


def test_scoped_wip_liveness_blocking_by_item_id_and_remote_host_scanning(cluster):
    """Review #1907 B1:
    1. Item-attributed scoping: a failing active job on item_id=591 blocks item_id=591 slots,
       legacy untagged slots, and mixed (partially untagged) slots, while slots explicitly tagged
       with a DIFFERENT idle item_id (400) remain cleanly reclaimable.
    2. An item-less failing job still blocks untagged legacy slots while allowing idle item-400 slots.
    3. Host scoping & remote-only script scanning: an active job on `cassowary` whose script does
       NOT exist on `raptor` does NOT block `raptor` or `kakapo`; when `cassowary` itself runs,
       `cassowary`'s host agent scans the script locally on `cassowary` (protecting slots it names
       with 0 failures when readable, or failing closed strictly on `cassowary` scoped by item_id
       when missing/unreadable there)."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    cass_cache = cluster['remote_caches']['cassowary']
    state_dir = raptor_cache.parent
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    # --- Part A: Item-id scoped blocking on coordinator job #9201 (item_id=591) ---
    fifo_dir = state_dir / 'work/data/2026/12/11/b1-fifo'
    fifo_dir.mkdir(parents=True, exist_ok=True)
    fifo_sh = fifo_dir / 'pipe.sh'
    os.mkfifo(fifo_sh)

    # Create wip-slots metadata on coordinator:
    # - c591: item_id=591 (same as failing job) -> BLOCKED
    # - legacy: no item_id -> BLOCKED
    # - idle400: item_id=400 (different idle item) -> RECLAIMABLE!
    # - mixed: one record item_id=400 + one legacy record (no item_id) -> CONSERVATIVELY BLOCKED
    _make_file(
        raptor_cache / 'wip-slots/c591/s591.json', age=age_48h,
        content=json.dumps({'slot': 's591', 'wip_instance': 'c591', 'item_id': 591}).encode(),
    )
    _make_file(
        raptor_cache / 'wip-slots/legacy/sleg.json', age=age_48h,
        content=json.dumps({'slot': 'sleg', 'wip_instance': 'legacy'}).encode(),
    )
    _make_file(
        raptor_cache / 'wip-slots/idle400/s400.json', age=age_48h,
        content=json.dumps({'slot': 's400', 'wip_instance': 'idle400', 'item_id': 400}).encode(),
    )
    _make_file(
        raptor_cache / 'wip-slots/mixed/smix1.json', age=age_48h,
        content=json.dumps({'slot': 'smix1', 'wip_instance': 'mixed', 'item_id': 400}).encode(),
    )
    _make_file(
        raptor_cache / 'wip-slots/mixed/smix2.json', age=age_48h,
        content=json.dumps({'slot': 'smix2', 'wip_instance': 'mixed'}).encode(),
    )

    k_roots: dict[str, Path] = {}
    for inst in ('c591', 'legacy', 'idle400', 'mixed'):
        wr = kakapo_cache / f'builds/wip-{inst}'
        _make_file(wr / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(wr, age=age_48h)
        k_roots[inst] = wr

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9201, 'fifo-591', 'u-9201.service', 'raptor', 'claude', 591, ?, '[]', ?, 'running')",
        (str(fifo_dir), f'bash {fifo_sh}'),
    )
    conn.commit()
    conn.close()

    fake_dk_k = _make_fake_docker(cluster['tmp'] / 'dk_b1_k', cluster['tmp'] / 'dk_b1_k.json', [])

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk_k)})

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    kh_a = rep_a['hosts'][0]
    cands_a = {c['target'] for c in kh_a['candidates']}
    assert str(agent.real(k_roots['idle400'])) in cands_a, kh_a
    assert str(agent.real(k_roots['c591'])) not in cands_a
    assert str(agent.real(k_roots['legacy'])) not in cands_a
    assert str(agent.real(k_roots['mixed'])) not in cands_a

    # Item-less failing job #9202 (item_id=NULL): still blocks legacy & mixed, while idle400 remains reclaimable!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9202, 'fifo-itemless', 'u-9202.service', 'raptor', 'claude', NULL, ?, '[]', ?, 'running')",
        (str(fifo_dir), f'bash {fifo_sh}'),
    )
    conn.commit()
    conn.close()

    ec_a2, rep_a2 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a2 == 0, rep_a2
    cands_a2 = {c['target'] for c in rep_a2['hosts'][0]['candidates']}
    assert str(agent.real(k_roots['idle400'])) in cands_a2
    assert str(agent.real(k_roots['legacy'])) not in cands_a2
    assert str(agent.real(k_roots['mixed'])) not in cands_a2

    # --- Part B: Remote-only job on cassowary does NOT block kakapo/raptor & IS scanned on cassowary ---
    cass_only_dir = cass_cache.parent / 'work/remote-588'
    cass_only_dir.mkdir(parents=True, exist_ok=True)
    cass_only_script = cass_only_dir / 'stage.sh'
    # Script exists ONLY under cass_cache.parent (NOT under raptor's state_dir!).
    cass_only_script.write_text(
        '#!/usr/bin/env bash\ndocker exec cuteafd-spark-expert-wip-c588 true\n', encoding='utf-8',
    )
    assert not (state_dir / 'work/remote-588/stage.sh').exists()

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9301, 'mcq-588-remote', 'u-9301.service', 'cassowary', 'claude', 588, ?, '[\"cassowary\"]', ?, 'running')",
        (str(cass_only_dir), f'bash {cass_only_script}'),
    )
    conn.commit()
    conn.close()

    # 1. Planning on kakapo: ZERO scan failures, ZERO blocks, even legacy untagged slot on kakapo IS reclaimable!
    ec_b1, rep_b1 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_b1 == 0, rep_b1
    assert rep_b1['liveness']['script_scan_failures'] == []
    assert rep_b1['liveness']['wip_slot_removal_blocked'] is False
    cands_b1 = {c['target'] for c in rep_b1['hosts'][0]['candidates']}
    assert str(agent.real(k_roots['legacy'])) in cands_b1
    assert str(agent.real(k_roots['idle400'])) in cands_b1

    # 2. Planning on cassowary (where stage.sh EXISTS): scans locally, protects c588, reclaims dead_cass!
    c588_root = cass_cache / 'builds/wip-c588'
    dead_cass_root = cass_cache / 'builds/wip-deadcass'
    idle400_cass_root = cass_cache / 'builds/wip-idle400'
    for r in (c588_root, dead_cass_root, idle400_cass_root):
        _make_file(r / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(r, age=age_48h)
    fake_dk_c = _make_fake_docker(cluster['tmp'] / 'dk_b1_c', cluster['tmp'] / 'dk_b1_c.json', [])

    def run_cass(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(cass_cache), 'docker_bin': str(fake_dk_c)})

    ec_b2, rep_b2 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_cass,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_b2 == 0, rep_b2
    assert rep_b2['liveness']['script_scan_failures'] == []
    ch_b2 = rep_b2['hosts'][0]
    cands_b2 = {c['target'] for c in ch_b2['candidates']}
    assert str(agent.real(c588_root)) not in cands_b2
    assert str(agent.real(dead_cass_root)) in cands_b2
    assert str(agent.real(idle400_cass_root)) in cands_b2
    kept_b2 = {k['target']: k['reasons'] for k in ch_b2['kept']}
    assert any('referenced_by_remote_active_job:#9301' in r for r in kept_b2[str(agent.real(c588_root))]), kept_b2

    # 3. Now delete stage.sh on cassowary so it is genuinely missing there too ->
    #    cassowary fails closed for untagged dead_cass (and c588), while idle400 STILL remains reclaimable,
    #    and kakapo is STILL completely unaffected!
    cass_only_script.unlink()
    ec_b3, rep_b3 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo,cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: run_kakapo(h, p, t) if h == 'kakapo' else run_cass(h, p, t),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_b3 == 0, rep_b3
    by_host_b3 = {h['host']: h for h in rep_b3['hosts']}
    # kakapo stays completely unblocked!
    k_cands_b3 = {c['target'] for c in by_host_b3['kakapo']['candidates']}
    assert str(agent.real(k_roots['legacy'])) in k_cands_b3
    # cassowary blocks untagged dead_cass & c588, allows idle400, and reports remote failure!
    c_cands_b3 = {c['target'] for c in by_host_b3['cassowary']['candidates']}
    assert str(agent.real(dead_cass_root)) not in c_cands_b3
    assert str(agent.real(c588_root)) not in c_cands_b3
    assert str(agent.real(idle400_cass_root)) in c_cands_b3
    assert any(
        sf['reason'] == 'missing' and sf.get('host') == 'cassowary' and sf.get('item_id') == 588
        for sf in rep_b3['liveness']['script_scan_failures']
    ), rep_b3['liveness']['script_scan_failures']


def test_main_checkout_workdir_ignored_for_wip_slot_protection(cluster):
    """Review #1907 N4: slots built from the main checkout (`workdir == inventory.repo_root`)
    MUST NOT stay permanently protected whenever any unrelated job uses main checkout as its workdir;
    dedicated task worktrees still protect their slots cleanly."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    state_dir = raptor_cache.parent
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0
    task_wt = state_dir / 'peers/claude/tasks/dedicated-wt'
    task_wt.mkdir(parents=True, exist_ok=True)

    # Slot A built from main checkout (idle item 400) -> must NOT be kept by main-checkout workdir match!
    _make_file(
        raptor_cache / 'wip-slots/mainold/s-mainold.json', age=age_48h,
        content=json.dumps({
            'slot': 's-mainold',
            'wip_instance': 'mainold',
            'item_id': 400,
            'workdir': os.path.realpath(cluster['repo']),
        }).encode(),
    )
    # Slot B built from dedicated task worktree -> MUST stay protected while an active job uses task_wt!
    _make_file(
        raptor_cache / 'wip-slots/taskwt/s-taskwt.json', age=age_48h,
        content=json.dumps({
            'slot': 's-taskwt',
            'wip_instance': 'taskwt',
            'item_id': 401,
            'workdir': os.path.realpath(task_wt),
        }).encode(),
    )

    mainold_root = kakapo_cache / 'builds/wip-mainold'
    taskwt_root = kakapo_cache / 'builds/wip-taskwt'
    for r in (mainold_root, taskwt_root):
        _make_file(r / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(r, age=age_48h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    # Active job in main checkout (different item 999) + active job in dedicated task_wt (different item 998).
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9401, 'main-job', 'u-9401.service', 'raptor', 'claude', 999, ?, '[]', 'echo hi', 'running')",
        (str(cluster['repo']),),
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9402, 'wt-job', 'u-9402.service', 'raptor', 'claude', 998, ?, '[]', 'echo hi', 'running')",
        (str(task_wt),),
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_n4', cluster['tmp'] / 'dk_n4.json', [])
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=lambda h, p, t: agent.run_host_agent({**p, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    cands = {c['target'] for c in rep['hosts'][0]['candidates']}
    assert str(agent.real(mainold_root)) in cands
    assert str(agent.real(taskwt_root)) not in cands
    kept = {k['target']: k['reasons'] for k in rep['hosts'][0]['kept']}
    assert any('active_wip_slot:taskwt' in r for r in kept[str(agent.real(taskwt_root))]), kept


def test_heredoc_interpreter_bodies_are_scanned_and_non_interpreter_heredocs_stay_quiet(tmp_path):
    """Review #1913 IMPORTANT 1:
    1. Heredoc bodies feeding a shell or Python interpreter (`bash <<'EOF'`, `bash -s <<EOF`,
       `python3 - <<'PY'`, and `cat <<'EOF' | bash`) MUST be scanned so nested scripts are opened
       and their WIP slot tokens extracted.
    2. Non-interpreter heredocs (`cat > file <<'EOF'`) do NOT trigger false script-ref failures
       on prose while still capturing literal WIP tokens written inside them."""
    state_dir = tmp_path / 'state'
    work_dir = state_dir / 'work' / 'hd-task'
    work_dir.mkdir(parents=True)
    base_roots = (Path(os.path.realpath(state_dir)),)

    hw1 = work_dir / 'hw1.sh'
    hw1.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-hd1 true\n', encoding='utf-8')
    hw2 = work_dir / 'hw2.sh'
    hw2.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-hd2 true\n', encoding='utf-8')
    hw3 = work_dir / 'hw3.sh'
    hw3.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-hd3 true\n', encoding='utf-8')
    hw4 = work_dir / 'hw4.sh'
    hw4.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-hd4 true\n', encoding='utf-8')

    # Shape 1: bash <<'EOF'
    w1 = work_dir / 'w_bash.sh'
    w1.write_text(f"#!/usr/bin/env bash\nbash <<'EOF'\nbash {hw1}\nEOF\n", encoding='utf-8')
    t1, _p1, f1 = mh._extract_wip_tokens_and_paths_from_job(f'bash {w1}', str(work_dir), base_roots)
    assert f1 == [], f1
    assert {'hd1', 'cuteafd-coordinator-wip-hd1'}.issubset(set(t1)), t1

    # Shape 2: bash -s <<EOF (and flags with -s -- arg)
    w2 = work_dir / 'w_bash_s.sh'
    w2.write_text(f"#!/usr/bin/env bash\nbash -euo pipefail -s -- extra_arg <<EOF\nbash {hw2}\nEOF\n", encoding='utf-8')
    t2, _p2, f2 = mh._extract_wip_tokens_and_paths_from_job(f'bash {w2}', str(work_dir), base_roots)
    assert f2 == [], f2
    assert {'hd2', 'cuteafd-coordinator-wip-hd2'}.issubset(set(t2)), t2

    # Shape 3: python3 - <<'PY'
    w3 = work_dir / 'w_py.sh'
    w3.write_text(
        "#!/usr/bin/env bash\n"
        "python3 - <<'PY'\n"
        "import subprocess\n"
        "# comment mentioning /nonexistent/ignored_comment.sh\n"
        f"subprocess.run(['bash', '{hw3}'])\n"
        "PY\n",
        encoding='utf-8',
    )
    t3, _p3, f3 = mh._extract_wip_tokens_and_paths_from_job(f'bash {w3}', str(work_dir), base_roots)
    assert f3 == [], f3
    assert {'hd3', 'cuteafd-coordinator-wip-hd3'}.issubset(set(t3)), t3

    # Shape 4: cat <<'EOF' | bash (pipeline into shell interpreter)
    w4 = work_dir / 'w_pipe.sh'
    w4.write_text(f"#!/usr/bin/env bash\ncat <<'EOF' | bash\nbash {hw4}\nEOF\n", encoding='utf-8')
    t4, _p4, f4 = mh._extract_wip_tokens_and_paths_from_job(f'bash {w4}', str(work_dir), base_roots)
    assert f4 == [], f4
    assert {'hd4', 'cuteafd-coordinator-wip-hd4'}.issubset(set(t4)), t4

    # Non-interpreter heredoc (`cat > notes.txt`): ignores prose script paths, still extracts literal WIP refs!
    w5 = work_dir / 'w_cat.sh'
    w5.write_text(
        "#!/usr/bin/env bash\n"
        f"cat > {work_dir / 'notes.txt'} <<'EOF'\n"
        "example: /nonexistent/prose_example.sh\n"
        "container: cuteafd-coordinator-wip-hd5\n"
        "EOF\n",
        encoding='utf-8',
    )
    t5, _p5, f5 = mh._extract_wip_tokens_and_paths_from_job(f'bash {w5}', str(work_dir), base_roots)
    assert f5 == [], f5
    assert {'hd5', 'cuteafd-coordinator-wip-hd5'}.issubset(set(t5)), t5


def test_clean_tracked_skip_scans_staged_and_branch_commits_and_sanitizes_git_env(tmp_path, monkeypatch):
    """Review #1913 IMPORTANT 2 + NIT 7:
    1. Staged modified tracked `run.sh` (`git add run.sh`) naming `wip-st1` MUST be scanned (NOT skipped).
    2. Newly committed `scripts/dev/hw-chain.sh` on a task branch diverging from base MUST be scanned.
    3. Clean unmodified tracked `run.sh` matching base IS skipped.
    4. Poisoned `GIT_DIR` / `GIT_WORK_TREE` / `GIT_INDEX_FILE` env vars and repo `core.fsmonitor`
       hooks are neutralized."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    git_clean_env = {k: v for k, v in minimal_env().items() if not k.startswith('GIT_')}

    def _git(cwd: Path, *args: str) -> None:
        subprocess.run(
            ['git', '-c', 'core.fsmonitor=false', '-C', str(cwd), *args],
            check=True, capture_output=True, env=git_clean_env,
        )

    subprocess.run(['git', 'init', '-b', 'main', str(repo)], check=True, capture_output=True, env=git_clean_env)
    _git(repo, 'config', 'user.email', 'test@example.com')
    _git(repo, 'config', 'user.name', 'Test')
    (repo / 'scripts/lib').mkdir(parents=True)
    (repo / 'scripts/dev').mkdir(parents=True)
    (repo / 'scripts/lib/release-common.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    # Clean tracked run.sh references a nonexistent path so skipping it proves 0 failures.
    (repo / 'run.sh').write_text('#!/usr/bin/env bash\nbash /nonexistent/clean_driver_skipped.sh\n', encoding='utf-8')
    _git(repo, 'add', 'scripts/lib/release-common.sh', 'run.sh')
    _git(repo, 'commit', '-m', 'base commit')

    # Set a hostile core.fsmonitor hook in repo config; -c core.fsmonitor=false MUST prevent execution!
    fsmon_marker = tmp_path / 'fsmonitor_was_executed'
    fsmon_hook = tmp_path / 'evil_fsmonitor.sh'
    fsmon_hook.write_text(f'#!/usr/bin/env bash\ntouch {fsmon_marker}\nexit 0\n', encoding='utf-8')
    fsmon_hook.chmod(0o755)
    _git(repo, 'config', 'core.fsmonitor', str(fsmon_hook))

    # Build a decoy git repo to poison GIT_DIR / GIT_WORK_TREE / GIT_INDEX_FILE in caller env!
    decoy = tmp_path / 'decoy_repo'
    decoy.mkdir()
    subprocess.run(['git', 'init', '-b', 'main', str(decoy)], check=True, capture_output=True, env=git_clean_env)
    _git(decoy, 'config', 'user.email', 'decoy@example.com')
    _git(decoy, 'config', 'user.name', 'Decoy')
    (decoy / 'run.sh').write_text('#!/usr/bin/env bash\necho decoy\n', encoding='utf-8')
    _git(decoy, 'add', 'run.sh')
    _git(decoy, 'commit', '-m', 'decoy')
    monkeypatch.setenv('GIT_DIR', str(decoy / '.git'))
    monkeypatch.setenv('GIT_WORK_TREE', str(decoy))
    monkeypatch.setenv('GIT_INDEX_FILE', str(decoy / '.git/index'))

    base_roots = (Path(os.path.realpath(repo)),)

    # (c) Clean unmodified tracked run.sh matching main -> skipped cleanly (0 failures) even with GIT_* poisoned!
    t_clean, _p_clean, f_clean = mh._extract_wip_tokens_and_paths_from_job(
        'bash ./run.sh', str(repo), base_roots, tracked_files_cache={},
    )
    assert f_clean == [], f_clean
    assert not fsmon_marker.exists(), 'core.fsmonitor hook must never execute!'

    # Create a task branch diverging from main.
    _git(repo, 'checkout', '-b', 'work/agy/task-i2')

    # (b) Newly committed scripts/dev/hw-chain.sh on task branch -> MUST be scanned & br1 found!
    hw_chain = repo / 'scripts/dev/hw-chain.sh'
    hw_chain.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-br1 true\n', encoding='utf-8')
    _git(repo, 'add', 'scripts/dev/hw-chain.sh')
    _git(repo, 'commit', '-m', 'add branch helper script')
    t_br, _p_br, f_br = mh._extract_wip_tokens_and_paths_from_job(
        'bash scripts/dev/hw-chain.sh', str(repo), base_roots, tracked_files_cache={},
    )
    assert f_br == [], f_br
    assert {'br1', 'cuteafd-coordinator-wip-br1'}.issubset(set(t_br)), t_br

    # Meanwhile unmodified tracked run.sh on the task branch still matches main -> still skipped!
    _t_still, _p_still, f_still = mh._extract_wip_tokens_and_paths_from_job(
        'bash ./run.sh', str(repo), base_roots, tracked_files_cache={},
    )
    assert f_still == [], f_still

    # (a) Staged modified tracked run.sh (`git add run.sh`) naming wip-st1 -> MUST be scanned & st1 found!
    (repo / 'run.sh').write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-st1 true\n', encoding='utf-8')
    _git(repo, 'add', 'run.sh')
    t_st, _p_st, f_st = mh._extract_wip_tokens_and_paths_from_job(
        'bash ./run.sh', str(repo), base_roots, tracked_files_cache={},
    )
    assert f_st == [], f_st
    assert {'st1', 'cuteafd-coordinator-wip-st1'}.issubset(set(t_st)), t_st
    assert not fsmon_marker.exists(), 'core.fsmonitor hook must never execute!'


def test_quote_adjacent_paths_container_host_roots_scratch_hardening_and_unresolved_cd(tmp_path, monkeypatch):
    """Review #1913 NIT 4 + NIT 5 + NIT 6 + NIT 8:
    - NIT 4: Quote-adjacent paths (`"$D"/hw.sh`, `"$(dirname "${BASH_SOURCE[0]}")"/hw.sh`) in body
      and command mode scan the joined path with 0 bogus `/hw.sh outside_allowed_roots` failures.
    - NIT 5: Container launchers (`cuteafd-dev.sh`, `docker run`) still scan host-root script args
      while ignoring container-only paths; existing host files under a container prefix fail closed.
    - NIT 6: Both primary and agy2 brain scratch dirs work; `g+w` brain dirs and foreign-UID scratch
      scripts are rejected.
    - NIT 8: An unresolved `cd` marks cwd unknown so subsequent `./hw.sh` records `unresolved_relative`
      instead of silently scanning a decoy; inline `${VAR:-default}` in `cd` resolves cleanly."""
    state_dir = tmp_path / 'state'
    work_dir = state_dir / 'work' / 'nit-task'
    sub_dir = work_dir / 'sub'
    sub_dir.mkdir(parents=True)
    base_roots = (Path(os.path.realpath(state_dir)),)

    # --- NIT 4: Quote-adjacent paths in body mode and command mode ---
    (work_dir / 'qa1.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=qa1tok\n', encoding='utf-8')
    (sub_dir / 'qa2.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=qa2tok\n', encoding='utf-8')
    (work_dir / 'qa3.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=qa3tok\n', encoding='utf-8')
    qa_driver = sub_dir / 'qa_driver.sh'
    qa_driver.write_text(
        '#!/usr/bin/env bash\n'
        f'D="{work_dir}"\n'
        'bash "$D"/qa1.sh\n'
        'bash "$(dirname "${BASH_SOURCE[0]}")"/qa2.sh\n'
        f"bash '{work_dir}'/qa3.sh\n",
        encoding='utf-8',
    )
    t_qa, _p_qa, f_qa = mh._extract_wip_tokens_and_paths_from_job(f'bash {qa_driver}', str(work_dir), base_roots)
    assert f_qa == [], f_qa
    assert {'qa1tok', 'qa2tok', 'qa3tok'}.issubset(set(t_qa)), t_qa

    # --- NIT 5: Container launchers queue host-root scripts; existing host file under prefix fails closed ---
    inner1 = work_dir / 'inner1.sh'
    inner1.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-ct1 true\n', encoding='utf-8')
    inner2 = work_dir / 'inner2.sh'
    inner2.write_text('#!/usr/bin/env bash\ndocker exec cuteafd-coordinator-wip-ct2 true\n', encoding='utf-8')
    t_ct, _p_ct, f_ct = mh._extract_wip_tokens_and_paths_from_job(
        f"scripts/build/cuteafd-dev.sh expert -- bash {inner1} /wip/inside_only.sh && "
        f"docker run --rm img bash -c 'bash {inner2} && bash /workspace/inside_only.sh'",
        str(work_dir), base_roots,
    )
    assert f_ct == [], f_ct
    assert {'ct1', 'ct2'}.issubset(set(t_ct)), t_ct

    # Existing host file under a `_CONTAINER_INTERNAL_PREFIXES` path MUST fail closed (`outside_allowed_roots`),
    # whereas a non-existent path under that same prefix is treated as container-internal.
    fake_opt_dir = tmp_path / 'fake_opt_prefix'
    fake_opt_dir.mkdir()
    real_host_tool = fake_opt_dir / 'real_tool.sh'
    real_host_tool.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=secretopt\n', encoding='utf-8')
    missing_opt_tool = fake_opt_dir / 'container_only.sh'
    monkeypatch.setattr(
        agent,
        '_CONTAINER_INTERNAL_PREFIXES',
        (*agent._CONTAINER_INTERNAL_PREFIXES, fake_opt_dir.as_posix() + '/'),
    )
    t_opt, _p_opt, f_opt = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {real_host_tool} && bash {missing_opt_tool}', str(work_dir), base_roots,
    )
    assert 'secretopt' not in t_opt
    assert any(f['script'] == str(real_host_tool) and f['reason'] == 'outside_allowed_roots' for f in f_opt), f_opt
    assert not any(f['script'] == str(missing_opt_tool) for f in f_opt), f_opt

    # --- NIT 6: Primary + agy2 brain allowlist, g+w rejection, and fstat same-UID check ---
    fake_home = tmp_path / 'fake_home'
    b1_dir = fake_home / '.gemini/antigravity-cli/brain'
    b2_dir = fake_home / '.gemini/agy2-home/.gemini/antigravity-cli/brain'
    s1 = b1_dir / 'conv-1/scratch/run1.sh'
    s2 = b2_dir / 'conv-2/scratch/run2.sh'
    s1.parent.mkdir(parents=True)
    s2.parent.mkdir(parents=True)
    b1_dir.chmod(0o755)
    b2_dir.chmod(0o755)
    s1.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=br1tok\n', encoding='utf-8')
    s2.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=br2tok\n', encoding='utf-8')
    monkeypatch.setenv('HOME', str(fake_home))

    t_br, _p_br, f_br = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {s1} && bash {s2}', str(work_dir), base_roots, allow_agent_scratch=True,
    )
    assert f_br == [], f_br
    assert {'br1tok', 'br2tok'}.issubset(set(t_br)), t_br

    # Group-writable (`g+w`) brain dir MUST be rejected!
    b2_dir.chmod(0o775)
    try:
        t_gw, _p_gw, f_gw = mh._extract_wip_tokens_and_paths_from_job(
            f'bash {s2}', str(work_dir), base_roots, allow_agent_scratch=True,
        )
        assert 'br2tok' not in t_gw
        assert any(f['reason'] == 'outside_allowed_roots' for f in f_gw), f_gw
    finally:
        b2_dir.chmod(0o755)

    # Foreign-UID script in agent scratch MUST fail `_read_bounded_regular_script(..., require_same_uid=True)`.
    real_fstat = os.fstat

    def fake_foreign_uid_fstat(fd: int):
        st = real_fstat(fd)
        return os.stat_result((
            st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
            st.st_uid + 1, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime,
        ))

    monkeypatch.setattr(os, 'fstat', fake_foreign_uid_fstat)
    try:
        txt_u, st_u, detail_u, _ino_u = mh._read_bounded_regular_script(s1, require_same_uid=True)
        assert txt_u == '' and st_u == 'unreadable' and 'uid' in detail_u, (txt_u, st_u, detail_u)
        t_uid, _p_uid, f_uid = mh._extract_wip_tokens_and_paths_from_job(
            f'bash {s1}', str(work_dir), base_roots, allow_agent_scratch=True,
        )
        assert 'br1tok' not in t_uid
        assert any(f['reason'] == 'unreadable' and 'uid' in f['detail'] for f in f_uid), f_uid
    finally:
        monkeypatch.setattr(os, 'fstat', real_fstat)

    # --- NIT 8: Unresolvable `cd` blocks decoy resolution; `${VAR:-default}` cd resolves cleanly ---
    decoy_hw = work_dir / 'hw_decoy.sh'
    decoy_hw.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=decoytok\n', encoding='utf-8')
    real_sub_hw = sub_dir / 'hw_real.sh'
    real_sub_hw.write_text('#!/usr/bin/env bash\nWIP_INSTANCE=realsubtok\n', encoding='utf-8')

    cd_bad = work_dir / 'cd_bad.sh'
    cd_bad.write_text('#!/usr/bin/env bash\ncd "$UNKNOWN_DIR"\nbash ./hw_decoy.sh\n', encoding='utf-8')
    t_cd1, _p_cd1, f_cd1 = mh._extract_wip_tokens_and_paths_from_job(f'bash {cd_bad}', str(work_dir), base_roots)
    assert 'decoytok' not in t_cd1, t_cd1
    assert any(f['reason'] == 'unresolved_relative' and f['script'] == './hw_decoy.sh' for f in f_cd1), f_cd1

    # Recovery after an unresolved `cd`, with `${WT:-default}` resolved to the known WT (#606).
    cd_ok = work_dir / 'cd_ok.sh'
    cd_ok.write_text(
        f'#!/usr/bin/env bash\ncd "$UNKNOWN_DIR"\nWT={sub_dir}\ncd "${{WT:-{work_dir}}}"\nbash ./hw_real.sh\n',
        encoding='utf-8',
    )
    t_cd2, _p_cd2, f_cd2 = mh._extract_wip_tokens_and_paths_from_job(f'bash {cd_ok}', str(work_dir), base_roots)
    assert f_cd2 == [], f_cd2
    assert 'realsubtok' in t_cd2, t_cd2


def test_remote_job_multi_host_scope_and_unreachable_pending_reporting(cluster):
    """Review #1913 NIT 1 + NIT 3:
    - NIT 1: A remote job on `cassowary` locking `["cassowary", "kakapo"]` with an unscannable
      FIFO script carries `scope_hosts=['cassowary', 'kakapo']` and fails closed on BOTH
      `cassowary` AND `kakapo`, while leaving unrelated hosts (`raptor`) unblocked.
    - NIT 3: When a remote host with queued remote script jobs is unreachable, `liveness` reports
      `remote_script_scan_pending: ['#<id>@<host>']` and exits 1."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    cass_cache = cluster['remote_caches']['cassowary']
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    cass_dir = cass_cache.parent / 'work/remote-n1'
    cass_dir.mkdir(parents=True, exist_ok=True)
    cass_fifo = cass_dir / 'pipe.sh'
    os.mkfifo(cass_fifo)

    r_untagged = raptor_cache / 'builds/wip-r-untagged'
    k_untagged = kakapo_cache / 'builds/wip-k-untagged'
    c_untagged = cass_cache / 'builds/wip-c-untagged'
    for r in (r_untagged, k_untagged, c_untagged):
        _make_file(r / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(r, age=age_48h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9501, 'cass-multi-lock', 'u-9501.service', 'cassowary', 'claude', 588, ?, "
        "'[\"cassowary\", \"kakapo\"]', ?, 'running')",
        (str(cass_dir), f'bash {cass_fifo}'),
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_n13', cluster['tmp'] / 'dk_n13.json', [])
    inv = mh.load_cluster_inventory(cluster['config'])
    liv = mh.load_peerswarm_liveness(cluster['db'], inv)
    assert liv.remote_script_jobs_by_host['cassowary'][0]['scope_hosts'] == ['cassowary', 'kakapo']

    def run_host(host: str, payload: dict, timeout: int) -> dict:
        croot = kakapo_cache if host == 'kakapo' else cass_cache
        return agent.run_host_agent({**payload, 'cache_root': str(croot), 'docker_bin': str(fake_dk)})

    ec_n1, rep_n1 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor,kakapo,cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW,
        local_runner=lambda p: agent.run_host_agent({**p, 'cache_root': str(raptor_cache), 'docker_bin': str(fake_dk)}),
        remote_runner=run_host,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_n1 == 0, rep_n1
    by_host_n1 = {h['host']: h for h in rep_n1['hosts']}
    # Unrelated host (raptor) stays unblocked; BOTH kakapo and cassowary block their untagged WIP roots!
    assert str(agent.real(r_untagged)) in {c['target'] for c in by_host_n1['raptor']['candidates']}
    assert str(agent.real(k_untagged)) not in {c['target'] for c in by_host_n1['kakapo']['candidates']}
    assert str(agent.real(c_untagged)) not in {c['target'] for c in by_host_n1['cassowary']['candidates']}
    assert rep_n1['liveness']['remote_script_scan_pending'] == []

    # NIT 3: Single-host remote job on cassowary when cassowary is unreachable -> reported in remote_script_scan_pending!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("UPDATE jobs SET locks_json = '[\"cassowary\"]' WHERE id = 9501")
    conn.commit()
    conn.close()

    def run_with_cass_unreachable(host: str, payload: dict, timeout: int) -> dict:
        if host == 'cassowary':
            return {
                'host': 'cassowary', 'role': 'lan-build-seed', 'status': 'unreachable',
                'exit_code': 1, 'error': 'ssh connection refused',
                'candidates': [], 'kept': [], 'removed': [], 'errors': [], 'totals': mh._empty_host_totals(),
            }
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)})

    ec_n3, rep_n3 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo,cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_with_cass_unreachable,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_n3 == 1, rep_n3
    assert rep_n3['liveness']['remote_script_scan_pending'] == ['#9501@cassowary'], rep_n3['liveness']
    human = mh.format_human_report(rep_n3)
    assert '#9501@cassowary' in human, human
    by_host_n3 = {h['host']: h for h in rep_n3['hosts']}
    assert str(agent.real(k_untagged)) in {c['target'] for c in by_host_n3['kakapo']['candidates']}



# --------------------------------------------------------------------------- #
# #606: follow-ups to review #1915 (index race, fail-closed noise, missed shapes, linear heredocs)
# --------------------------------------------------------------------------- #

_GIT_CLEAN_ENV = {k: v for k, v in minimal_env().items() if not k.startswith('GIT_')}


def _git606(cwd: Path, *args: str) -> None:
    subprocess.run(
        ['git', '-c', 'core.fsmonitor=false', '-C', str(cwd), *args],
        check=True, capture_output=True, env=_GIT_CLEAN_ENV,
    )


def _repo606(tmp_path: Path) -> tuple[Path, tuple[Path, ...]]:
    """A CuteAFD-shaped checkout with an origin/dev base ref and a task branch."""
    repo = tmp_path / 'repo'
    repo.mkdir()
    subprocess.run(['git', 'init', '-q', '-b', 'dev', str(repo)], check=True, capture_output=True, env=_GIT_CLEAN_ENV)
    _git606(repo, 'config', 'user.email', 'test@example.com')
    _git606(repo, 'config', 'user.name', 'Test')
    (repo / 'scripts/lib').mkdir(parents=True)
    (repo / 'scripts/launch').mkdir(parents=True)
    (repo / 'scripts/lib/release-common.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (repo / 'run.sh').write_text('#!/usr/bin/env bash\necho run\n', encoding='utf-8')
    (repo / 'stop.sh').write_text('#!/usr/bin/env bash\necho stop\n', encoding='utf-8')
    (repo / 'scripts/launch/run-family.sh').write_text('#!/usr/bin/env bash\necho family\n', encoding='utf-8')
    (repo / 'scripts/launch/release-entrypoint.sh').write_text('#!/usr/bin/env bash\necho entry\n', encoding='utf-8')
    _git606(repo, 'add', '-A')
    _git606(repo, 'commit', '-qm', 'base')
    _git606(repo, 'update-ref', 'refs/remotes/origin/dev', 'HEAD')
    _git606(repo, 'checkout', '-qb', 'work/claude/x')
    state = repo / 'peerswarm.state'
    (state / 'work/data').mkdir(parents=True)
    return repo, (Path(os.path.realpath(repo)), Path(os.path.realpath(state)))


def test_clean_tracked_check_is_read_only_on_the_git_index(tmp_path):
    """#606 item 1 and review #1928 (5): the clean-tracked driver check must never rewrite
    .git/index or take index.lock (a concurrent `git add`/`git commit` in that worktree would
    fail), and must never run a clean filter, whether .gitattributes or the repo-local
    $GIT_DIR/info/attributes selects it. Staged, unstaged and stat-dirty files count as modified."""
    repo, _roots = _repo606(tmp_path)
    marker = tmp_path / 'clean-filter-ran'
    info_marker = tmp_path / 'info-clean-filter-ran'
    _git606(repo, 'config', 'filter.evil.clean', f'sh -c "touch {marker}; cat"')
    _git606(repo, 'config', 'filter.infoevil.clean', f'sh -c "touch {info_marker}; cat"')
    (repo / '.gitattributes').write_text('run.sh filter=evil\nstop.sh filter=evil\n', encoding='utf-8')
    _git606(repo, 'add', '.gitattributes')
    _git606(repo, 'commit', '-qm', 'attrs')
    (repo / '.git/info').mkdir(exist_ok=True)
    (repo / '.git/info/attributes').write_text('scripts/** filter=infoevil\n', encoding='utf-8')
    (repo / 'run.sh').write_text('#!/usr/bin/env bash\necho staged\n', encoding='utf-8')
    _git606(repo, 'add', 'run.sh')
    (repo / 'stop.sh').write_text('#!/usr/bin/env bash\necho unstaged\n', encoding='utf-8')
    # Stat-dirty but content-identical: `git diff HEAD` would refresh and rewrite the index here,
    # and `git status` would hash it through the info/attributes clean filter.
    time.sleep(1.1)
    os.utime(repo / 'scripts/launch/run-family.sh')
    os.utime(repo / 'scripts/lib/release-common.sh')
    marker.unlink(missing_ok=True)
    info_marker.unlink(missing_ok=True)
    index = repo / '.git/index'
    before = os.stat(index)

    clean = agent._get_tracked_clean_repo_files(repo, {})

    after = os.stat(index)
    assert (after.st_ino, after.st_mtime_ns, after.st_size) == (before.st_ino, before.st_mtime_ns, before.st_size)
    assert not (repo / '.git/index.lock').exists()
    assert not marker.exists(), 'gc ran a .gitattributes clean filter'
    assert not info_marker.exists(), 'gc ran an info/attributes clean filter'
    assert clean is not None
    assert 'run.sh' not in clean and 'stop.sh' not in clean, clean
    # Stat-dirty files are never hashed, so they count as modified (scanned): safe.
    assert 'scripts/launch/run-family.sh' not in clean and 'scripts/lib/release-common.sh' not in clean, clean
    assert 'scripts/launch/release-entrypoint.sh' in clean, clean
    # A branch commit also leaves the index alone and still counts as modified.
    _git606(repo, 'commit', '-qm', 'branch change')  # git itself runs the filters here
    marker.unlink(missing_ok=True)
    info_marker.unlink(missing_ok=True)
    time.sleep(1.1)
    os.utime(repo / 'scripts/launch/run-family.sh')
    before = os.stat(index)
    clean2 = agent._get_tracked_clean_repo_files(repo, {})
    after = os.stat(index)
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert clean2 is not None and 'run.sh' not in clean2
    assert not marker.exists() and not info_marker.exists()


def test_python_interpreters_in_variables_and_wrappers_are_not_parsed_as_shell(tmp_path):
    """#606 item 2a: `"$PY" -m pytest` and a variable assigned a python path run test modules,
    which are not wrapper scripts; Python scripts are read as Python (string literals only), so
    code like `any(helper.py` is never a ref (a test module behind a shell function wrapper is
    scanned that way too)."""
    state = tmp_path / 'state'
    wd = state / 'work/data/k606'
    (wd / 'scripts/tests').mkdir(parents=True)
    roots = (Path(os.path.realpath(state)),)
    wd = Path(os.path.realpath(wd))
    (wd / 'scripts/tests/test_x.py').write_text(
        'import helper\nassert any(helper.py for x in y)\nopen((release-common.sh))\n', encoding='utf-8',
    )
    hw = wd / 'hw.sh'
    hw.write_text('docker exec cuteafd-coordinator-wip-py606 true\n', encoding='utf-8')
    (wd / 'tool.py').write_text(
        'import subprocess\n'
        'if any(helper.py):\n'
        f"    subprocess.run(['bash', '{hw}'])\n"
        "exec(open(__file__.replace('tool.py', 'other_check.py')).read())\n"
        "name = f'{head}.py'\n",
        encoding='utf-8',
    )
    kit = wd / 'kit.sh'
    kit.write_text(
        '#!/usr/bin/env bash\n'
        'PY=/opt/venv/bin/python3\n'
        'run() { local label=$1; shift; "$@"; }\n'
        '"$PY" -m pytest -q scripts/tests/test_x.py\n'
        'run unit "$PY" -m pytest scripts/tests/test_x.py\n'
        '"$GATE_PY" -m pytest scripts/tests/test_x.py\n'
        'PYBIN="${PYBIN:-python3}"\n'
        '$PYBIN -u -m pytest scripts/tests/test_x.py\n'
        '"$PY" tool.py\n',
        encoding='utf-8',
    )
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
    assert f == [], f
    assert 'py606' in t, t  # tool.py was read as Python and its subprocess target followed
    # A python path literal with a separator that does not exist still fails closed.
    (wd / 'tool2.py').write_text("import subprocess\nsubprocess.run(['bash', 'kits/gone.sh'])\n", encoding='utf-8')
    _t, _p, f2 = mh._extract_wip_tokens_and_paths_from_job('python3 tool2.py', str(wd), roots, tracked_files_cache={})
    assert [x['reason'] for x in f2] == ['missing'] and x_endswith(f2[0]['script'], 'kits/gone.sh'), f2
    # A wrapper script in front of a pytest run is still scanned.
    (wd / 'wrap.sh').write_text('docker exec cuteafd-coordinator-wip-wr606 true\n"$@"\n', encoding='utf-8')
    t3, _p, f3 = mh._extract_wip_tokens_and_paths_from_job(
        'bash ./wrap.sh python3 -m pytest scripts/tests/test_x.py', str(wd), roots, tracked_files_cache={},
    )
    assert f3 == [] and 'wr606' in t3, (t3, f3)


def x_endswith(value: str, suffix: str) -> bool:
    return value.endswith(suffix)


def test_unresolved_refs_fail_closed_even_when_a_tracked_repo_file_has_the_same_name(tmp_path):
    """Review #1928 (1): a tracked file whose path ends with the ref does not prove what runs after
    an unknown cd or through an unresolved variable (the target may be an untracked or modified
    copy elsewhere), so both refs stay unresolved scan failures, in a branch-modified repo driver
    and in a kit script alike."""
    repo, roots = _repo606(tmp_path)
    (repo / 'scripts/launch/run-family.sh').write_text(
        '#!/usr/bin/env bash\n'
        'docker exec cuteafd-coordinator-wip-drv606 true\n'
        'dst="$(mktemp -d)"; dst=$(stage_dir "$1")\n'
        'bash "$dst/release-common.sh"\n'
        'cd "$UNKNOWN_CHECKOUT"\n'
        './stop.sh\n',
        encoding='utf-8',
    )
    _git606(repo, 'commit', '-qam', 'branch edits')
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(
        'bash scripts/launch/run-family.sh', str(repo), roots, tracked_files_cache={},
    )
    assert 'drv606' in t, t
    assert sorted((x['reason'], x['script']) for x in f) == [
        ('unresolved_relative', '$dst/release-common.sh'),
        ('unresolved_relative', './stop.sh'),
    ], f

    kit = repo / 'peerswarm.state/work/data/kit.sh'
    kit.write_text('#!/usr/bin/env bash\nbash "$dst/release-common.sh"\ncd "$UNKNOWN"\n./stop.sh\n', encoding='utf-8')
    _t, _p, f2 = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(repo), roots, tracked_files_cache={})
    assert sorted(x['reason'] for x in f2) == ['unresolved_relative', 'unresolved_relative'], f2


def test_positional_args_bind_from_the_callers_command_line(tmp_path):
    """#606 item 2c: a kit that does `checkout="$3"; cd "$checkout"; ./run.sh` resolves $3 from the
    caller's arguments (here via a variable and a shell function). A function's own $1, an unbound
    position, and positions after `shift` stay unknown (fail closed)."""
    state = tmp_path / 'state'
    kitdir = state / 'work/data/k606/kit'
    wt = state / 'peers/claude/tasks/wt606'
    kitdir.mkdir(parents=True)
    wt.mkdir(parents=True)
    roots = (Path(os.path.realpath(state)),)
    kitdir = Path(os.path.realpath(kitdir))
    wt = Path(os.path.realpath(wt))
    (wt / 'run.sh').write_text('docker exec cuteafd-coordinator-wip-pos606 true\n', encoding='utf-8')
    (kitdir / 'run.sh').write_text('docker exec cuteafd-coordinator-wip-decoy606 true\n', encoding='utf-8')
    (kitdir / 'run-arm.sh').write_text(
        '#!/usr/bin/env bash\n'
        'kit="$(cd "$(dirname "$0")" && pwd)"\n'
        'arm="$1"; config="$kit/$2"; checkout="$3"; shift 3\n'
        'cd "$checkout"\n'
        './run.sh --config "$config"\n',
        encoding='utf-8',
    )
    (kitdir / 'arms.sh').write_text(
        '#!/usr/bin/env bash\n'
        f'W={wt}\n'
        'arm() { local name=$1 config=$2; shift 2\n'
        '  "$(dirname "$0")/run-arm.sh" "$name" "$config" "$W" "$@"; }\n'
        'arm a1 researcher.config\n',
        encoding='utf-8',
    )
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kitdir}/arms.sh', str(state), roots, tracked_files_cache={})
    assert f == [], f
    assert 'pos606' in t and 'decoy606' not in t, t

    (kitdir / 'fn.sh').write_text(
        '#!/usr/bin/env bash\n'
        'go() {\n'
        '  local d=$1\n'
        '  cd "$d"\n'
        '  ./run.sh\n'
        '}\n'
        'go somewhere\n',
        encoding='utf-8',
    )
    t2, _p, f2 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {kitdir}/fn.sh {wt}', str(state), roots, tracked_files_cache={},
    )
    assert [x['reason'] for x in f2] == ['unresolved_relative'] and 'decoy606' not in t2, (t2, f2)

    (kitdir / 'sh.sh').write_text('#!/usr/bin/env bash\nshift\ncd "$1"\n./run.sh\n', encoding='utf-8')
    t3, _p, f3 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {kitdir}/sh.sh {wt}', str(state), roots, tracked_files_cache={},
    )
    assert [x['reason'] for x in f3] == ['unresolved_relative'] and 'decoy606' not in t3, (t3, f3)


def test_missed_heredoc_and_cd_shapes_are_followed(tmp_path):
    """#606 item 4: heredocs inside $( ), bash -c "$(cat <<EOF)", sudo bash <<EOF; ( cd X && ./x ),
    pushd/popd and if cd X; then ./x; and ${W:-/default} resolves to W when W is known, to the
    default only when nothing could have set W, and fails closed otherwise."""
    state = tmp_path / 'state'
    wd = state / 'work/data/k606'
    sub = wd / 'sub'
    sub.mkdir(parents=True)
    roots = (Path(os.path.realpath(state)),)
    wd = Path(os.path.realpath(wd))
    sub = Path(os.path.realpath(sub))
    hw = wd / 'hw.sh'
    hw.write_text('docker exec cuteafd-coordinator-wip-hd606 true\n', encoding='utf-8')
    (sub / 'x.sh').write_text('docker exec cuteafd-coordinator-wip-sub606 true\n', encoding='utf-8')
    (wd / 'x.sh').write_text('docker exec cuteafd-coordinator-wip-decoy606 true\n', encoding='utf-8')

    def scan(body: str):
        kit = wd / 'kit.sh'
        kit.write_text(body, encoding='utf-8')
        return mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})

    for body in (
        f"X=$(python3 - <<'PY'\nimport subprocess\nsubprocess.run(['bash', '{hw}'])\nPY\n)\n",
        f"X=$(bash <<'EOF'\nbash {hw}\nEOF\n)\n",
        f"bash -c \"$(cat <<'EOF'\nbash {hw}\nEOF\n)\"\n",
        f"sudo -u tj bash <<EOF\nbash {hw}\nEOF\n",
        f"agent-sudo --agent-context why bash <<'EOF'\nbash {hw}\nEOF\n",
    ):
        t, _p, f = scan(body)
        assert f == [] and 'hd606' in t, (body, t, f)

    for body in (
        f'( cd {sub} && ./x.sh )\n',
        f'pushd {sub}\n./x.sh\npopd\n',
        f'if cd {sub}; then ./x.sh; fi\n',
        f'W={sub}\ncd "${{W:-/nonexistent}}"\n./x.sh\n',
        f'cd "${{NEVER_SET:-{sub}}}"\n./x.sh\n',
    ):
        t, _p, f = scan(body)
        assert f == [] and 'sub606' in t and 'decoy606' not in t, (body, t, f)

    # The subshell / popd scope ends: the next relative ref resolves in the outer directory again.
    for body in (f'( cd {sub} && ./x.sh )\n./x.sh\n', f'pushd {sub}\npopd\n./x.sh\n'):
        t, _p, f = scan(body)
        assert f == [] and 'decoy606' in t, (body, t, f)

    # W may be set by something we cannot see: fail closed instead of trusting the default.
    for body in (
        f'W="$(pick_dir)"\ncd "${{W:-{sub}}}"\n./x.sh\n',
        f'source "$UNKNOWN/env.sh"\ncd "${{W:-{sub}}}"\n./x.sh\n',
    ):
        t, _p, f = scan(body)
        assert {x['reason'] for x in f} == {'unresolved_relative'}, (body, f)
        assert './x.sh' in {x['script'] for x in f}, (body, f)
        assert 'sub606' not in t and 'decoy606' not in t, (body, t)


def test_sourced_env_files_are_scanned_and_container_cwd_refs_are_ignored(tmp_path):
    """#606: `source kit.env` (any extension) is scanned for slot names and its assignments are
    used; `cd /workspace/...` inside a container command makes relative refs container paths;
    prose mentions and `bash -n` targets are not executed scripts."""
    state = tmp_path / 'state'
    wd = state / 'work/data/k606'
    wt = state / 'peers/codex/tasks/src606'
    wd.mkdir(parents=True)
    wt.mkdir(parents=True)
    roots = (Path(os.path.realpath(state)),)
    wd = Path(os.path.realpath(wd))
    wt = Path(os.path.realpath(wt))
    (wt / 'run.sh').write_text('echo run\n', encoding='utf-8')
    (wd / 'kit.env').write_text(f'SLOT=${{SLOT:-codex-env606}}\nSRC=${{SRC:-{wt}}}\n', encoding='utf-8')
    (wd / 'devrun.sh').write_text('docker exec cuteafd-coordinator-wip-dev606 true\nexec "$@"\n', encoding='utf-8')
    kit = wd / 'kit.sh'
    kit.write_text(
        '#!/usr/bin/env bash\n'
        'source "$(dirname "$0")/kit.env"\n'
        'cd "$SRC"\n'
        './run.sh\n'
        f'bash {wd}/devrun.sh coordinator -- bash -c "cd /workspace/cuteafd/third_party/x && python3 benchmarks/b.py"\n'
        'log() { printf "%s\\n" "$*"; }\n'
        'log "ergo-reply-replay.py exited rc=1"\n'
        'BENCH=bench_norm.py bash -n scripts/launch/not-here.sh\n',
        encoding='utf-8',
    )
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
    assert f == [], f
    assert 'codex-env606' in t and 'dev606' in t, t


def test_heredoc_close_search_is_linear(tmp_path):
    """#606 item 5: many unclosed heredoc starts no longer rescan the rest of the file each time
    (was ~4-5 s per 180 KB and quadratic, minutes at the 1 MiB cap)."""
    state = tmp_path / 'state'
    wd = state / 'work/data/k606'
    wd.mkdir(parents=True)
    roots = (Path(os.path.realpath(state)),)
    big = wd / 'big.sh'
    big.write_text('cat << y\n' * (600_000 // 9), encoding='utf-8')
    start = time.monotonic()
    pairs = agent._logical_shell_lines_with_heredocs(big.read_text(encoding='utf-8'))
    assert len(pairs) == 600_000 // 9
    assert time.monotonic() - start < 10.0
    # Closed heredocs still pair with the first matching close after their start.
    text = 'bash <<A; cat <<B\nbody-a\nA\nbody-b\nB\nbash <<-A\n\tbody-c\n\tA\n'
    assert agent._logical_shell_lines_with_heredocs(text) == [
        ('bash <<A; cat <<B', ['body-a', 'body-b']),
        ('bash <<-A', ['body-c']),
    ]


def _kit606(tmp_path: Path) -> tuple[Path, tuple[Path, ...]]:
    state = tmp_path / 'state'
    wd = state / 'work/data/k606'
    wd.mkdir(parents=True)
    return Path(os.path.realpath(wd)), (Path(os.path.realpath(state)),)


def test_assignments_on_one_line_apply_in_command_order(tmp_path):
    """Review #1928 (2): `D=/a; "$D/run.sh"; D=/b` runs /a/run.sh. Applying the whole line's
    assignments first would scan the /b decoy and miss the live slot reference in /a."""
    wd, roots = _kit606(tmp_path)
    for name, body in (('a', 'docker exec cuteafd-coordinator-wip-ord606a true\n'), ('b', 'echo decoy\n')):
        (wd / name).mkdir()
        (wd / name / 'run.sh').write_text(body, encoding='utf-8')
    for line in (
        f'D={wd}/a; "$D/run.sh"; D={wd}/b',
        f'D={wd}/a && bash "$D/run.sh" && D={wd}/b',
        f'D={wd}/a; ( cd "$D" && ./run.sh ); D={wd}/b',
    ):
        kit = wd / 'kit.sh'
        kit.write_text(f'#!/usr/bin/env bash\nD={wd}/b\n{line}\n', encoding='utf-8')
        t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
        assert f == [] and 'ord606a' in t, (line, t, f)
    # The self-dir form is still expanded before the line is split on && / ;.
    (wd / 'kit.sh').write_text('#!/usr/bin/env bash\nH=$(cd "$(dirname "$0")" && pwd); "$H/a/run.sh"\n', encoding='utf-8')
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {wd}/kit.sh', str(wd), roots, tracked_files_cache={})
    assert f == [] and 'ord606a' in t, (t, f)


def test_sources_that_cannot_be_inspected_fail_closed_and_invalidate_bindings(tmp_path):
    """Review #1928 (3): `source` of a file we cannot inspect (an unresolved name, a missing or
    unreadable file, nesting past the depth cap) is a scan failure, even for `.env` names the
    script queue ignores, and every binding it could have set becomes unknown."""
    wd, roots = _kit606(tmp_path)
    (wd / 'a').mkdir()
    (wd / 'a/run.sh').write_text('docker exec cuteafd-coordinator-wip-src606 true\n', encoding='utf-8')

    def scan(body: str) -> tuple[set, list]:
        kit = wd / 'kit.sh'
        kit.write_text('#!/usr/bin/env bash\n' + body, encoding='utf-8')
        t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
        return t, f

    # Unresolved: the source fails, and the stale D is not used afterwards.
    _t, f = scan(f'D={wd}/a\nsource "$KIT_ENV"\n"$D/run.sh"\n')
    assert [x['reason'] for x in f] == ['unresolved_relative', 'unresolved_relative'], f
    assert f[0]['script'] == '"$KIT_ENV"' or f[0]['script'] == '$KIT_ENV', f
    # Missing .env (the script queue never sees this extension).
    _t, f = scan(f'. {wd}/gone.env\n')
    assert [x['reason'] for x in f] == ['missing'], f
    # Unreadable.
    secret = wd / 'secret.env'
    secret.write_text('D=/elsewhere\n', encoding='utf-8')
    secret.chmod(0)
    try:
        if not os.access(secret, os.R_OK):
            _t, f = scan(f'D={wd}/a\nsource {secret}\n"$D/run.sh"\n')
            assert f and f[0]['reason'] != 'missing' and f[-1]['reason'] == 'unresolved_relative', f
    finally:
        secret.chmod(0o600)
    # Past the depth cap.
    for i in range(1, 6):
        (wd / f'e{i}.env').write_text(f'source {wd}/e{i + 1}.env\n', encoding='utf-8')
    (wd / 'e6.env').write_text('docker exec cuteafd-coordinator-wip-deep606 true\n', encoding='utf-8')
    _t, f = scan(f'source {wd}/e1.env\n')
    assert 'max_depth_exceeded' in [x['reason'] for x in f], f
    # A readable sourced file is walked: its assignment wins, the earlier one is gone.
    (wd / 'ok.env').write_text(f'D={wd}/a\n', encoding='utf-8')
    t, f = scan(f'D={wd}/b\nsource {wd}/ok.env\n"$D/run.sh"\n')
    assert f == [] and 'src606' in t, (t, f)
    # Sourced again after a reassignment: its assignment runs again.
    t, f = scan(f'source {wd}/ok.env\nD={wd}/b\nsource {wd}/ok.env\n"$D/run.sh"\n')
    assert f == [] and 'src606' in t, (t, f)


def test_sourcing_a_clean_tracked_library_forgets_only_the_names_it_assigns(tmp_path):
    """Review #1928 (3): a clean tracked repo library is not walked and is not a failure, but the
    names it assigns become unknown, so a stale value is never used after it is sourced."""
    repo, roots = _repo606(tmp_path)
    _git606(repo, 'checkout', '-q', 'dev')
    (repo / 'scripts/lib/release-common.sh').write_text(
        '#!/usr/bin/env bash\n'
        '# The caller\'s cwd (a comment quote must not hide the code below).\n'
        'D=/opt/elsewhere\n'
        'helper() { local E=/opt/local-only; cd /opt; }\n'
        'here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"\n'
        'source "$(dirname "${BASH_SOURCE[0]}")/more.sh"\n',
        encoding='utf-8',
    )
    (repo / 'scripts/lib/more.sh').write_text('#!/usr/bin/env bash\nF=/opt/more\n', encoding='utf-8')
    _git606(repo, 'add', '-A')
    _git606(repo, 'commit', '-qm', 'lib')
    _git606(repo, 'update-ref', 'refs/remotes/origin/dev', 'HEAD')
    _git606(repo, 'checkout', '-qB', 'work/claude/x')
    wd = Path(os.path.realpath(repo / 'peerswarm.state/work/data'))
    (wd / 'a').mkdir()
    (wd / 'a/run.sh').write_text('docker exec cuteafd-coordinator-wip-lib606 true\n', encoding='utf-8')
    kit = wd / 'kit.sh'
    kit.write_text(
        f'#!/usr/bin/env bash\nD={wd}/a; E={wd}/a; F={wd}/a\nsource {repo}/scripts/lib/release-common.sh\n'
        '"$E/run.sh"\n"$D/run.sh"\n"$F/run.sh"\n',
        encoding='utf-8',
    )
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
    assert 'lib606' in t, t
    # D (assigned by the library) and F (by the tracked file it sources) are unknown; E, local to
    # a function there, is not touched. The library cd is in a function the caller may call, so
    # the cwd is unknown too; absolute refs are unaffected.
    assert sorted((x['reason'], x['script']) for x in f) == [
        ('unresolved_relative', '$D/run.sh'), ('unresolved_relative', '$F/run.sh'),
    ], f
    # A library with a dynamic assignment target can set any name.
    (repo / 'scripts/lib/more.sh').write_text('#!/usr/bin/env bash\nprintf -v "$1" %s x\n', encoding='utf-8')
    _git606(repo, 'checkout', '-q', 'dev')
    _git606(repo, 'commit', '-qam', 'dyn')
    _git606(repo, 'update-ref', 'refs/remotes/origin/dev', 'HEAD')
    _git606(repo, 'checkout', '-qB', 'work/claude/x')
    _t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
    assert sorted(x['script'] for x in f) == ['$D/run.sh', '$E/run.sh', '$F/run.sh'], f


def test_pytest_is_an_interpreter_only_in_command_position(tmp_path):
    """Review #1928 (4): in `./dispatch.sh pytest ./worker.sh` the word pytest is an argument and
    the dispatcher may run ./worker.sh, so worker.sh is still scanned."""
    wd, roots = _kit606(tmp_path)
    (wd / 'dispatch.sh').write_text('#!/usr/bin/env bash\nshift; "$@"\n', encoding='utf-8')
    (wd / 'worker.sh').write_text('docker exec cuteafd-coordinator-wip-pyt606 true\n', encoding='utf-8')
    for cmd in ('./dispatch.sh pytest ./worker.sh', 'bash ./dispatch.sh python3 -m pytest ./worker.sh'):
        t, _p, f = mh._extract_wip_tokens_and_paths_from_job(cmd, str(wd), roots, tracked_files_cache={})
        assert f == [] and 'pyt606' in t, (cmd, t, f)
    # Behind a shell function the position is verified from its body: `shift; "$@"` runs argv[2].
    kit = wd / 'kit.sh'
    for funcs, call, scanned in (
        ('run() { local n=$1; shift; "$@"; }', 'run unit pytest ./worker.sh', False),
        ('pick() { if [ -n "$X" ]; then shift; fi; "$@"; }', 'pick a pytest ./worker.sh', True),
        ('label() { echo "$1"; }', 'label pytest ./worker.sh', True),
        ('run() { "$@"; }', 'run ./dispatch.sh pytest ./worker.sh', True),
    ):
        kit.write_text(f'#!/usr/bin/env bash\n{funcs}\n{call}\n', encoding='utf-8')
        t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
        assert f == [] and ('pyt606' in t) == scanned, (funcs, call, t, f)


def test_subshell_bindings_and_scratch_vars_do_not_leak_out(tmp_path):
    """Review #1932 (1): assignments and mktemp scratch markers inside `( ... )` end at its `)`;
    the bindings saved at the open are the ones before the opening subcommand's assignments.
    `X=$( ... )` still assigns X in the enclosing shell (unknown, or scratch for mktemp)."""
    wd, roots = _kit606(tmp_path)
    for name, body in (('a', 'docker exec cuteafd-coordinator-wip-sub606a true\n'), ('b', 'echo decoy\n')):
        (wd / name).mkdir()
        (wd / name / 'run.sh').write_text(body, encoding='utf-8')

    def scan(body: str) -> tuple[list, list]:
        kit = wd / 'kit.sh'
        kit.write_text('#!/usr/bin/env bash\n' + body, encoding='utf-8')
        t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {kit}', str(wd), roots, tracked_files_cache={})
        return t, f

    t, f = scan(f'D={wd}/a\n( D={wd}/b; cd "$D" && ./run.sh )\n"$D/run.sh"\n')
    assert f == [] and 'sub606a' in t, (t, f)
    t, f = scan(f'D={wd}/a\n( D={wd}/b\n  true\n)\n"$D/run.sh"\n')
    assert f == [] and 'sub606a' in t, (t, f)
    # A scratch var made inside the subshell is not scratch afterwards.
    _t, f = scan('( T=$(mktemp -d); true )\n"$T/gen.sh"\n')
    assert [x['reason'] for x in f] == ['unresolved_relative'], f
    # X=$( ... ) spanning subcommands assigns X out here: unknown, never the old value.
    _t, f = scan(f'D={wd}/b\nD=$(cd "$Q" && pwd)\n"$D/run.sh"\n')
    assert [x['reason'] for x in f] == ['unresolved_relative'], f
    # ... or scratch, for mktemp.
    _t, f = scan('T=$(mktemp -d "$X" || exit 1)\n"$T/gen.sh"\n')
    assert f == [], f


def test_a_script_run_twice_is_scanned_per_invocation_context(tmp_path):
    """Review #1932 (2): `driver.sh A; driver.sh B` with "$1/worker.sh" scans both workers; the
    same script is deduplicated only within one invocation context ($1..$9 bindings and cwd)."""
    wd, roots = _kit606(tmp_path)
    for name, body in (('A', 'echo decoy\n'), ('B', 'docker exec cuteafd-coordinator-wip-ctx606 true\n')):
        (wd / name).mkdir()
        (wd / name / 'worker.sh').write_text(body, encoding='utf-8')
    (wd / 'driver.sh').write_text('#!/usr/bin/env bash\nbash "$1/worker.sh"\n', encoding='utf-8')
    (wd / 'rel.sh').write_text('#!/usr/bin/env bash\n./worker.sh\n', encoding='utf-8')
    for cmd in (
        f'bash ./driver.sh {wd}/A; bash ./driver.sh {wd}/B',
        f'cd {wd}/A && bash {wd}/rel.sh; cd {wd}/B && bash {wd}/rel.sh',
    ):
        t, _p, f = mh._extract_wip_tokens_and_paths_from_job(cmd, str(wd), roots, tracked_files_cache={})
        assert f == [] and 'ctx606' in t, (cmd, t, f)


def test_sourced_file_refs_resolve_from_the_callers_cwd_first(tmp_path):
    """Review #1932 (3): a sourced file runs in the caller's cwd (the workdir when the caller has
    not cd'd), so `./helper.sh` in it is the workdir's, not the one next to the library."""
    wd, roots = _kit606(tmp_path)
    lib = wd / 'lib'
    lib.mkdir()
    (lib / 'helper.sh').write_text('echo decoy\n', encoding='utf-8')
    (lib / 'common.sh').write_text('./helper.sh\n', encoding='utf-8')
    (wd / 'helper.sh').write_text('docker exec cuteafd-coordinator-wip-cwd606 true\n', encoding='utf-8')
    (wd / 'kit.sh').write_text(f'#!/usr/bin/env bash\nsource {lib}/common.sh\n', encoding='utf-8')
    t, _p, f = mh._extract_wip_tokens_and_paths_from_job(f'bash {wd}/kit.sh', str(wd), roots, tracked_files_cache={})
    assert f == [] and 'cwd606' in t, (t, f)


def test_wip_slots_workdir_worktrees_item_id_attribution_fail_closed(cluster):
    """Item #617 Part A: item-less wip-slots records with a workdir inherit worktrees.item_id
    strictly via canonical/normalized path matching; missing/unknown/NULL/ambiguous/main-checkout/
    malformed records stay untagged and fail-closed blocked; explicit item_id takes precedence."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    state_dir = raptor_cache.parent
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0
    inv = mh.load_cluster_inventory(cluster['config'])

    # 1. Fail-closed schema check when worktrees table exists but lacks required columns.
    for bad_ddl in (
        'CREATE TABLE worktrees (path TEXT PRIMARY KEY)',
        'CREATE TABLE worktrees (item_id INTEGER)',
    ):
        bad_db = cluster['tmp'] / f'bad_wt_{abs(hash(bad_ddl))}.db'
        c = _init_peerswarm_db(bad_db)
        c.execute(bad_ddl)
        c.commit()
        c.close()
        with pytest.raises(mh.LivenessError, match='worktrees table missing required columns'):
            mh.load_peerswarm_liveness(bad_db, inv)

    # 2. Absent worktrees table: load_peerswarm_liveness returns empty map (fail-closed untagged).
    liv_no_wt = mh.load_peerswarm_liveness(cluster['db'], inv)
    assert liv_no_wt.worktree_item_ids == {}

    # 3. Create worktree directories and symlink aliases for attribution tests.
    tasks_dir = state_dir / 'peers/claude/tasks'
    wt_idle = tasks_dir / 'idle-410'
    wt_idle_slash = tasks_dir / 'idle-411'
    wt_sym_target = tasks_dir / 'idle-412-real'
    wt_sym_link = tasks_dir / 'idle-412-link'
    wt_active = tasks_dir / 'active-632'
    wt_null = tasks_dir / 'null-item'
    wt_unknown = state_dir / 'caches/builds/scratch-source-base'
    wt_ambig_real = tasks_dir / 'ambig-real'
    wt_ambig_link = tasks_dir / 'ambig-link'
    wt_explicit_override = tasks_dir / 'failing-591'
    for d in (
        wt_idle, wt_idle_slash, wt_sym_target, wt_active, wt_null,
        wt_unknown, wt_ambig_real, wt_explicit_override,
    ):
        d.mkdir(parents=True, exist_ok=True)
    wt_sym_link.symlink_to(wt_sym_target)
    wt_ambig_link.symlink_to(wt_ambig_real)

    # Active failing script (FIFO) for item 591 triggers scoped wip_liveness_incomplete blocking.
    fifo_dir = state_dir / 'work/data/2026/12/11/i617-fifo'
    fifo_dir.mkdir(parents=True, exist_ok=True)
    fifo_sh = fifo_dir / 'pipe.sh'
    os.mkfifo(fifo_sh)
    other_active_dir = state_dir / 'work/data/2026/12/11/i617-active632'
    other_active_dir.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.execute("""
        CREATE TABLE worktrees (
            path TEXT PRIMARY KEY,
            peer_id TEXT NOT NULL,
            task_slug TEXT NOT NULL,
            branch TEXT NOT NULL,
            item_id INTEGER,
            created_at TEXT NOT NULL
        )
    """)
    wt_rows = [
        (os.path.realpath(wt_idle), 'claude', 'idle-410', 'work/claude/idle-410', 410),
        (os.path.realpath(wt_idle_slash) + '/', 'claude', 'idle-411', 'work/claude/idle-411', 411),
        (os.path.realpath(wt_sym_target), 'claude', 'idle-412', 'work/claude/idle-412', 412),
        (os.path.realpath(wt_active), 'claude', 'active-632', 'work/claude/active-632', 632),
        (os.path.realpath(wt_null), 'claude', 'null-item', 'work/claude/null-item', None),
        (os.path.realpath(wt_ambig_real), 'claude', 'ambig-real', 'work/claude/ambig-real', 450),
        (str(wt_ambig_link), 'claude', 'ambig-link', 'work/claude/ambig-link', 451),
        (os.path.realpath(wt_explicit_override), 'claude', 'failing-591', 'work/claude/failing-591', 591),
        # Even if main repo root somehow appears in worktrees, it must never attribute slots.
        (os.path.realpath(cluster['repo']), 'agy', 'main-bad', 'dev', 499),
    ]
    for path_v, peer_v, slug_v, br_v, iid_v in wt_rows:
        conn.execute(
            "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id, created_at) "
            "VALUES (?, ?, ?, ?, ?, '2026-12-11T00:00:00Z')",
            (path_v, peer_v, slug_v, br_v, iid_v),
        )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9501, 'fifo-591', 'u-9501.service', 'raptor', 'claude', 591, ?, '[]', ?, 'running')",
        (str(fifo_dir), f'bash {fifo_sh}'),
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (9502, 'active-632-other-dir', 'u-9502.service', 'raptor', 'claude', 632, ?, '[]', 'echo ok', 'running')",
        (str(other_active_dir),),
    )
    conn.commit()
    conn.close()

    # Create coordinator wip-slots records covering all attribution and fail-closed cases.
    slot_specs: list[tuple[str, str, dict]] = [
        ('i410', 's410', {'slot': 's410', 'wip_instance': 'i410', 'workdir': os.path.realpath(wt_idle)}),
        ('i411', 's411', {'slot': 's411', 'wip_instance': 'i411', 'item_id': None, 'workdir': os.path.realpath(wt_idle_slash)}),
        ('i412', 's412', {'slot': 's412', 'wip_instance': 'i412', 'item_id': '', 'workdir': str(wt_sym_link)}),
        ('i632', 's632', {'slot': 's632', 'wip_instance': 'i632', 'workdir': os.path.realpath(wt_active)}),
        ('iexp', 'sexp', {'slot': 'sexp', 'wip_instance': 'iexp', 'item_id': 400, 'workdir': os.path.realpath(wt_explicit_override)}),
        ('inowd', 'snowd', {'slot': 'snowd', 'wip_instance': 'inowd'}),
        ('iunk', 'sunk', {'slot': 'sunk', 'wip_instance': 'iunk', 'workdir': os.path.realpath(wt_unknown)}),
        ('inull', 'snull', {'slot': 'snull', 'wip_instance': 'inull', 'workdir': os.path.realpath(wt_null)}),
        ('irel', 'srel', {'slot': 'srel', 'wip_instance': 'irel', 'workdir': 'peers/claude/tasks/idle-410'}),
        ('imain', 'smain', {'slot': 'smain', 'wip_instance': 'imain', 'workdir': os.path.realpath(cluster['repo'])}),
        ('iambig', 'sambig', {'slot': 'sambig', 'wip_instance': 'iambig', 'workdir': str(wt_ambig_link)}),
        ('imalformed', 'smal', {'slot': 'smal', 'wip_instance': 'imalformed', 'item_id': 'bogus', 'workdir': os.path.realpath(wt_idle)}),
        ('imixed', 'smix1', {'slot': 'smix1', 'wip_instance': 'imixed', 'workdir': os.path.realpath(wt_idle)}),
        ('imixed', 'smix2', {'slot': 'smix2', 'wip_instance': 'imixed', 'workdir': os.path.realpath(wt_null)}),
    ]
    all_insts: list[str] = []
    for inst, slot_name, payload in slot_specs:
        if inst not in all_insts:
            all_insts.append(inst)
        raw_bytes = json.dumps(payload).encode('utf-8')
        _make_file(raptor_cache / f'wip-slots/{inst}/{slot_name}.json', age=age_48h, content=raw_bytes)
        _make_file(raptor_cache / f'wip-slots/{slot_name}.json', age=age_48h, content=raw_bytes)

    k_roots: dict[str, Path] = {}
    for inst in all_insts:
        wr = kakapo_cache / f'builds/wip-{inst}'
        _make_file(wr / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(wr, age=age_48h)
        k_roots[inst] = wr

    # Direct verification of _load_wip_slots_state attribution map.
    liv = mh.load_peerswarm_liveness(cluster['db'], inv)
    _smap, _recent, active_insts, slot_item_ids = mh._load_wip_slots_state(
        raptor_cache,
        FIXED_NOW.timestamp() - 24.0 * 3600.0,
        [],
        [],
        now_ts=FIXED_NOW.timestamp(),
        active_item_ids=liv.active_item_ids,
        active_workdirs=liv.active_job_workdirs,
        ignore_workdirs={str(inv.repo_root)},
        worktree_item_ids=liv.worktree_item_ids,
    )
    assert slot_item_ids == {
        'i410': [410],
        'i411': [411],
        'i412': [412],
        'i632': [632],
        'iexp': [400],
    }, slot_item_ids
    assert 'i632' in active_insts, active_insts
    for untagged in ('inowd', 'iunk', 'inull', 'irel', 'imain', 'iambig', 'imalformed', 'imixed'):
        assert untagged not in slot_item_ids, (untagged, slot_item_ids)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_617', cluster['tmp'] / 'dk_617.json', [])

    def run_kakapo(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk)})

    # End-to-end --plan with failing job #9501 (item 591) + active job #9502 (item 632).
    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    kh = rep['hosts'][0]
    cands = {c['target'] for c in kh['candidates']}
    kept_map = {k['target']: k['reasons'] for k in kh['kept']}

    reclaimable_insts = ('i410', 'i411', 'i412', 'iexp')
    blocked_insts = ('inowd', 'iunk', 'inull', 'irel', 'imain', 'iambig', 'imalformed', 'imixed')
    for inst in reclaimable_insts:
        assert str(agent.real(k_roots[inst])) in cands, (inst, kept_map.get(str(agent.real(k_roots[inst]))))
    assert str(agent.real(k_roots['i632'])) not in cands
    assert any('active_wip_slot:i632' in r for r in kept_map[str(agent.real(k_roots['i632']))]), kept_map
    for inst in blocked_insts:
        target = str(agent.real(k_roots[inst]))
        assert target not in cands, (inst, cands)
        assert any('wip_liveness_incomplete:#9501' in r for r in kept_map[target]), (inst, kept_map[target])

    # Item-less failing job (#9501 with item_id=NULL) keeps all untagged blocked while attributed idle stay reclaimable.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('UPDATE jobs SET item_id = NULL WHERE id = 9501')
    conn.commit()
    conn.close()

    ec2, rep2 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec2 == 0, rep2
    cands2 = {c['target'] for c in rep2['hosts'][0]['candidates']}
    for inst in reclaimable_insts:
        assert str(agent.real(k_roots[inst])) in cands2, inst
    for inst in ('i632', *blocked_insts):
        assert str(agent.real(k_roots[inst])) not in cands2, inst

    # Apply path refreshes fresh_liveness.worktree_item_ids cleanly: attributed idle removed, untagged kept!
    ec3, rep3 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW, remote_runner=run_kakapo,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec3 == 0, rep3
    for inst in reclaimable_insts:
        assert not k_roots[inst].exists(), inst
    for inst in ('i632', *blocked_insts):
        assert k_roots[inst].exists(), inst


def test_wip_sh_resolves_and_exports_peerswarm_item_id_from_worktree(tmp_path):
    """Item #617 Part B: wip_resolve_peerswarm_item_id + peerswarm_worktree_item_id resolve and
    export PEERSWARM_ITEM_ID inside a peerswarm worktree so release_record_wip_slot writes item_id
    natively; preserves existing PEERSWARM_ITEM_ID/PEERSWARM_ITEM and is a clean no-op outside a
    worktree or when DB/worktrees mapping is missing/NULL/ambiguous/corrupt."""
    ws_root = tmp_path / 'ws'
    state_dir = ws_root / 'peerswarm.state'
    db_path = state_dir / 'work' / 'peerswarm.db'
    cache_root = state_dir / 'caches'
    cache_root.mkdir(parents=True)
    (ws_root / 'peerswarm.toml').write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding='utf-8',
    )

    wt_617 = state_dir / 'peers/agy/tasks/cachegc-617'
    wt_617_sym = tmp_path / 'sym-cachegc-617'
    wt_null = state_dir / 'peers/agy/tasks/null-item'
    wt_unreg = state_dir / 'peers/agy/tasks/unregistered'
    wt_ambig_a = state_dir / 'peers/agy/tasks/ambig-a'
    wt_ambig_b = state_dir / 'peers/agy/tasks/ambig-b'
    outside_dir = tmp_path / 'outside-checkout'
    for d in (wt_617, wt_null, wt_unreg, wt_ambig_a, outside_dir):
        d.mkdir(parents=True)
    wt_617_sym.symlink_to(wt_617)
    wt_ambig_b.symlink_to(wt_ambig_a)
    subprocess.run(['git', 'init', '-b', 'work/agy/cachegc-617', str(wt_617)], check=True, capture_output=True)

    conn = _init_peerswarm_db(db_path)
    conn.execute("""
        CREATE TABLE worktrees (
            path TEXT PRIMARY KEY,
            peer_id TEXT NOT NULL,
            task_slug TEXT NOT NULL,
            branch TEXT NOT NULL,
            item_id INTEGER,
            created_at TEXT NOT NULL
        )
    """)
    conn.executemany(
        "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id, created_at) "
        "VALUES (?, 'agy', ?, 'b', ?, '2026-12-11T00:00:00Z')",
        [
            (os.path.realpath(wt_617), 'cachegc-617', 617),
            (os.path.realpath(wt_null), 'null-item', None),
            (os.path.realpath(wt_ambig_a), 'ambig-a', 701),
            (str(wt_ambig_b), 'ambig-b', 702),
            # Main checkout row must never attribute.
            (os.path.realpath(ws_root), 'main', 999),
        ],
    )
    conn.commit()
    conn.close()

    # Extract real wip_resolve_peerswarm_item_id function definition from wip.sh.
    wip_func = subprocess.check_output(
        ['awk', '/^wip_resolve_peerswarm_item_id\\(\\) \\{/,/^\\}/', str(ROOT / 'wip.sh')],
        text=True,
    )
    assert 'peerswarm_worktree_item_id' in wip_func, wip_func

    common_sh = ROOT / 'scripts/lib/release-common.sh'

    def run_resolve(workdir: Path, *, extra_env: dict[str, str] | None = None, record_slot: str | None = None):
        env = {
            k: v for k, v in minimal_env().items()
            if k not in ('PEERSWARM_ITEM_ID', 'PEERSWARM_ITEM', 'PEERSWARM_ROOT', 'CUTEAFD_CACHE_ROOT', 'WIP_INSTANCE')
        }
        env['CUTEAFD_CACHE_ROOT'] = str(cache_root)
        env['WIP_INSTANCE'] = 'inst617'
        if extra_env:
            env.update(extra_env)
        record_cmd = f'release_record_wip_slot "{record_slot}"\n' if record_slot else ''
        script = (
            'set -euo pipefail\n'
            f'source "{common_sh}"\n'
            f'repo_root="{workdir}"\n'
            f'{wip_func}\n'
            'wip_resolve_peerswarm_item_id\n'
            f'{record_cmd}'
            'python3 -c \'import json, os; print(json.dumps({"PEERSWARM_ITEM_ID": os.environ.get("PEERSWARM_ITEM_ID"), "PEERSWARM_ITEM": os.environ.get("PEERSWARM_ITEM")}))\'\n'
        )
        res = subprocess.run(['bash', '-c', script], env=env, capture_output=True, text=True, check=True)
        return json.loads(res.stdout.strip().splitlines()[-1])

    # 1. Inside peerswarm worktree with PEERSWARM_ITEM_ID unset -> resolves, exports, and writes wip-slots item_id!
    out = run_resolve(wt_617, record_slot='slot-auto-617')
    assert out['PEERSWARM_ITEM_ID'] == '617', out
    rec = json.loads((cache_root / 'wip-slots/inst617/slot-auto-617.json').read_text(encoding='utf-8'))
    assert rec['item_id'] == 617
    assert rec['workdir'] == os.path.realpath(wt_617)
    assert rec['branch'] == 'work/agy/cachegc-617'

    # 2. Symlinked path to the same worktree -> still resolves 617!
    assert run_resolve(wt_617_sym)['PEERSWARM_ITEM_ID'] == '617'

    # 3. Existing PEERSWARM_ITEM_ID or PEERSWARM_ITEM preserved (takes precedence over DB).
    out_set = run_resolve(wt_617, extra_env={'PEERSWARM_ITEM_ID': '888'}, record_slot='slot-explicit-888')
    assert out_set['PEERSWARM_ITEM_ID'] == '888'
    rec_exp = json.loads((cache_root / 'wip-slots/inst617/slot-explicit-888.json').read_text(encoding='utf-8'))
    assert rec_exp['item_id'] == 888

    out_legacy = run_resolve(wt_617, extra_env={'PEERSWARM_ITEM': '777'})
    assert out_legacy['PEERSWARM_ITEM_ID'] is None
    assert out_legacy['PEERSWARM_ITEM'] == '777'

    # 4. NULL item_id, unregistered worktree, main checkout, outside checkout, ambiguous symlink -> clean no-op!
    for path_case, slot_name in (
        (wt_null, 'slot-null'),
        (wt_unreg, None),
        (ws_root, None),
        (outside_dir, None),
        (wt_ambig_b, None),
    ):
        res = run_resolve(path_case, record_slot=slot_name)
        assert res['PEERSWARM_ITEM_ID'] is None, (path_case, res)
    rec_null = json.loads((cache_root / 'wip-slots/inst617/slot-null.json').read_text(encoding='utf-8'))
    assert 'item_id' not in rec_null

    # 5. Missing DB / corrupt DB / DB without worktrees table -> never fails wip.sh, leaves unset!
    db_path.unlink()
    assert run_resolve(wt_617)['PEERSWARM_ITEM_ID'] is None

    db_path.write_text('not a valid sqlite database', encoding='utf-8')
    assert run_resolve(wt_617)['PEERSWARM_ITEM_ID'] is None

    db_path.unlink()
    c_no_wt = _init_peerswarm_db(db_path)
    c_no_wt.close()
    assert run_resolve(wt_617)['PEERSWARM_ITEM_ID'] is None


def test_peerswarm_worktree_item_id_innermost_nested_and_leaked_env_isolation(tmp_path):
    """Regression for cpu-gate #11029: peerswarm_worktree_item_id must pick the innermost
    owning workspace/state-dir for workdir even when nested inside another
    `<outer>/peerswarm.state/caches/builds/...` (or `<outer>/peerswarm.state/peers/...`) tree
    and even when outer PEERSWARM_ROOT / PEERSWARM_STATE_DIR env vars are inherited."""
    outer_root = tmp_path / 'outer'
    outer_state = outer_root / 'peerswarm.state'
    outer_db = outer_state / 'work' / 'peerswarm.db'
    (outer_state / 'caches').mkdir(parents=True)
    (outer_root / 'peerswarm.toml').write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding='utf-8',
    )

    nested_tmp = outer_state / 'caches' / 'builds' / 'wave68-land' / 'head' / 'tmp'
    inner_ws = nested_tmp / 'ws'
    inner_state = inner_ws / 'peerswarm.state'
    inner_db = inner_state / 'work' / 'peerswarm.db'
    inner_wt = inner_state / 'peers' / 'agy' / 'tasks' / 'cachegc-617'
    inner_wt_sym = nested_tmp / 'sym-cachegc-617'
    outer_outside = nested_tmp / 'outside-checkout'
    inner_wt.mkdir(parents=True)
    outer_outside.mkdir(parents=True)
    inner_wt_sym.symlink_to(inner_wt)
    (inner_ws / 'peerswarm.toml').write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding='utf-8',
    )
    # Real git worktrees carry a tracked peerswarm.toml inside the worktree itself.
    (inner_wt / 'peerswarm.toml').write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding='utf-8',
    )

    # Also nest a workspace inside `<outer>/peerswarm.state/peers/...` to prove innermost wins
    # even when both inner and outer ancestors contain `workdir` under `peers/`.
    peer_nested_ws = outer_state / 'peers' / 'agy' / 'tasks' / 'outer-task' / 'tmp' / 'ws'
    peer_nested_state = peer_nested_ws / 'peerswarm.state'
    peer_nested_db = peer_nested_state / 'work' / 'peerswarm.db'
    peer_nested_wt = peer_nested_state / 'peers' / 'agy' / 'tasks' / 'nested-618'
    peer_nested_wt.mkdir(parents=True)
    (peer_nested_ws / 'peerswarm.toml').write_text(
        '[project]\nname = "cuteafd"\nstate_dir = "peerswarm.state"\n',
        encoding='utf-8',
    )

    # Standalone state_dir (no sibling peerswarm.toml, only work/peerswarm.db).
    standalone_state = nested_tmp / 'standalone-state'
    standalone_db = standalone_state / 'work' / 'peerswarm.db'
    standalone_wt = standalone_state / 'peers' / 'agy' / 'tasks' / 'standalone-619'
    standalone_wt.mkdir(parents=True)

    def _seed_wt_db(db_file: Path, entries: list[tuple[str, str, int | None]]) -> None:
        conn = _init_peerswarm_db(db_file)
        conn.execute("""
            CREATE TABLE worktrees (
                path TEXT PRIMARY KEY,
                peer_id TEXT NOT NULL,
                task_slug TEXT NOT NULL,
                branch TEXT NOT NULL,
                item_id INTEGER,
                created_at TEXT NOT NULL
            )
        """)
        conn.executemany(
            "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id, created_at) "
            "VALUES (?, 'agy', ?, 'b', ?, '2026-12-11T00:00:00Z')",
            entries,
        )
        conn.commit()
        conn.close()

    # Outer DB deliberately holds conflicting decoy item_ids for the nested paths so any escape
    # to the outer workspace fails loudly instead of silently returning None.
    _seed_wt_db(outer_db, [
        (os.path.realpath(inner_wt), 'decoy-inner', 888),
        (os.path.realpath(inner_ws), 'decoy-inner-main', 887),
        (os.path.realpath(peer_nested_wt), 'decoy-peer-nested', 886),
        (os.path.realpath(standalone_wt), 'decoy-standalone', 885),
    ])
    _seed_wt_db(inner_db, [
        (os.path.realpath(inner_wt), 'cachegc-617', 617),
        (os.path.realpath(inner_ws), 'main', 999),
    ])
    _seed_wt_db(peer_nested_db, [
        (os.path.realpath(peer_nested_wt), 'nested-618', 618),
    ])
    _seed_wt_db(standalone_db, [
        (os.path.realpath(standalone_wt), 'standalone-619', 619),
    ])

    peerswarm_sh = ROOT / 'scripts/lib/peerswarm.sh'

    def resolve_item(workdir: Path, extra_env: dict[str, str]) -> str:
        env = {
            k: v for k, v in minimal_env().items()
            if k not in ('PEERSWARM_ITEM_ID', 'PEERSWARM_ITEM', 'PEERSWARM_ROOT', 'PEERSWARM_STATE_DIR')
        }
        env.update(extra_env)
        res = subprocess.run(
            ['bash', '-c', f'set -euo pipefail; source "{peerswarm_sh}"; peerswarm_worktree_item_id "$1"', '_', str(workdir)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()

    env_cases = [
        {},
        {'PEERSWARM_ROOT': str(outer_root)},
        {'PEERSWARM_STATE_DIR': str(outer_state)},
        {'PEERSWARM_ROOT': str(outer_root), 'PEERSWARM_STATE_DIR': str(outer_state)},
    ]
    for extra in env_cases:
        assert resolve_item(inner_wt, extra) == '617', extra
        assert resolve_item(inner_wt_sym, extra) == '617', extra
        assert resolve_item(peer_nested_wt, extra) == '618', extra
        assert resolve_item(standalone_wt, extra) == '619', extra
        # Main checkout and non-worktree directory must stay empty even with decoy outer rows.
        assert resolve_item(inner_ws, extra) == '', extra
        assert resolve_item(outer_outside, extra) == '', extra

    # If the owning inner DB is missing, fail closed (empty) — never fall through to outer decoy 888!
    inner_db.unlink()
    for extra in env_cases:
        assert resolve_item(inner_wt, extra) == '', extra
        assert resolve_item(inner_wt_sym, extra) == '', extra


def test_remote_parity_references_without_checkout(tmp_path):
    spec = json.loads(agent.parity_manifest_text())
    for key, store, name in [('all', 'placement-inputs', 'renamed'), ('v4', 'v4-placement-inputs', 'staging-old')]:
        raw = json.dumps({'files': {}, 'store': store}).encode()
        _make_file(tmp_path / 'builds' / store / name / 'INPUTS.json', content=raw)
        spec['batches'][0][key] = hashlib.sha256(raw).hexdigest()

    bootstrap = mh._REMOTE_BOOTSTRAP.split("ns['run_cli_payload']")[0]
    envelope = {'script': Path(agent.__file__).read_text(), 'parity_manifest': None}
    from unittest.mock import patch
    import io
    scope = {}
    with patch.dict(sys.modules), patch.object(sys, 'stdin', io.StringIO(json.dumps(envelope))):
        exec(bootstrap, scope)
    ns = scope['ns']
    with pytest.raises(ns['LivenessError'], match='missing remote'):
        ns['parity_references']()
    ns['_remote_parity_manifest'] = json.dumps(spec)
    ns['PLACEMENT_MIGRATION_FREEZE'] = False  # exercise the planner, preserve descriptor hard protections
    _, kept, _, _ = ns['_plan_host_filesystem'](
        tmp_path, now=NOW_TS, cutoff=NOW_TS, keep_newest_placements=0, no_placement_prune=False,
        open_pr_commits={}, pins=[], surviving_mounts=[], reclaimable_wip_mounts={}, busy_paths={},
        held_inodes=set(), recent_wip_instances=set(), active_wip_instances=set(), wip_slots_map={},
        active_refs=[], active_sparkinfer_revs=set(),
    )
    assert {c.kind for c in kept if any(r.startswith('parity archive B') for r in c.reasons)} == {
        'placement_publication', 'placement_staging',
    }


def test_kache_dir_mtime_bump_does_not_block_dead_builds_while_empty_and_fresh_stay_protected(cluster):
    """#805 I1/I2/R2-I1: kache target-cleanup unlinking files inside ANCHORED Cargo target*/ subdirs
    (containing regular CACHEDIR.TAG or .rustc_info.json) bumps dir st_mtime without blocking cleanup
    when target*/ has old artifacts, whereas:
      - non-Cargo target-* directories (e.g. builds/spec-draft/target-model/layers with fresh dirs and
        30-day-old files, no Cargo markers, or symlink CACHEDIR.TAG decoys)
      - fresh directories containing old-mtime files OUTSIDE target*/ (cp -p / copy2 / hardlinks)
      - brand-new EMPTY target*/ directories (no marker files, standalone or nested)
      - WIP container /wip dir activity outside anchored target*/
      - .gc-trash-* sweeps (include_dir_mtime=True even if containing anchored target-kache/)
    ALL stay protected across plan (scan) and apply (scan_fd)."""
    root = cluster['raptor_cache']

    # 1. Positive (CACHEDIR.TAG): Dead build dir whose anchored target-cpu-gate-kache/debug/deps had a
    #    file unlinked by kache target-cleanup (fresh dir mtime strictly inside target*/, old files) -> RECLAIMABLE.
    dead_kache = root / 'builds/dead-kache-bumped'
    _make_file(dead_kache / 'target-cpu-gate-kache/CACHEDIR.TAG', age=OLD_TS)
    _make_file(dead_kache / 'target-cpu-gate-kache/debug/deps/libold.rlib', age=OLD_TS)
    tmp_unlinked = _make_file(dead_kache / 'target-cpu-gate-kache/debug/deps/stale.rmeta', age=OLD_TS)
    _backdate_tree(dead_kache, age=OLD_TS)
    tmp_unlinked.unlink()  # POSIX bumps deps/ dir st_mtime to now
    os.utime(dead_kache / 'target-cpu-gate-kache/debug/deps', (FRESH_TS, FRESH_TS))
    os.utime(dead_kache / 'target-cpu-gate-kache', (FRESH_TS, FRESH_TS))

    # 1b. Positive (.rustc_info.json): Dead build dir whose target-kache/ is anchored by .rustc_info.json -> RECLAIMABLE.
    dead_kache_rustc = root / 'builds/dead-kache-rustc-info'
    _make_file(dead_kache_rustc / 'target-kache/.rustc_info.json', age=OLD_TS)
    _make_file(dead_kache_rustc / 'target-kache/debug/deps/libold.rlib', age=OLD_TS)
    _backdate_tree(dead_kache_rustc, age=OLD_TS)
    os.utime(dead_kache_rustc / 'target-kache/debug/deps', (FRESH_TS, FRESH_TS))
    os.utime(dead_kache_rustc / 'target-kache', (FRESH_TS, FRESH_TS))

    # 2. Positive: Dead build dir containing an old symlink inside anchored target/ + bumped target/ dir mtime -> RECLAIMABLE.
    dead_old_link = root / 'builds/dead-old-symlink'
    _make_file(dead_old_link / 'target/CACHEDIR.TAG', age=OLD_TS)
    old_link = dead_old_link / 'target/old-link'
    old_link.symlink_to('/nonexistent/old')
    os.utime(old_link, (OLD_TS, OLD_TS), follow_symlinks=False)
    os.utime(dead_old_link / 'target', (FRESH_TS, FRESH_TS))
    os.utime(dead_old_link, (OLD_TS, OLD_TS))

    # 3. Positive: Standalone anchored target-cpu-gate-kache (.rustc_info.json) under a fresh parent build.
    fresh_parent = root / 'builds/fresh-parent-with-dead-cg'
    _make_file(fresh_parent / 'STATUS.md', age=FRESH_TS)
    dead_standalone_cg = fresh_parent / 'head/target-cpu-gate-kache'
    _make_file(dead_standalone_cg / '.rustc_info.json', age=OLD_TS)
    _make_file(dead_standalone_cg / 'debug/deps/old.rlib', age=OLD_TS)
    _backdate_tree(dead_standalone_cg, age=OLD_TS)
    os.utime(dead_standalone_cg / 'debug/deps', (FRESH_TS, FRESH_TS))
    os.utime(dead_standalone_cg, (FRESH_TS, FRESH_TS))
    # Brand-new EMPTY standalone target-cpu-gate-plain under the same fresh parent (no markers) -> PROTECTED.
    empty_standalone_cg = fresh_parent / 'head/target-cpu-gate-plain'
    empty_standalone_cg.mkdir(parents=True)
    os.utime(empty_standalone_cg, (FRESH_TS, FRESH_TS))

    # 4. Positive: Old empty directory tree (zero files/symlinks, old dir mtime) -> removable across BOTH
    #    plan and apply even after _open_candidate_fd creates .cpu-gate.lock (created_inodes + adjusted_mtimes).
    old_empty = root / 'builds/old-empty-build'
    (old_empty / 'sub').mkdir(parents=True)
    _backdate_tree(old_empty, age=OLD_TS)

    # 4b. Negative (R2-I1): Non-Cargo builds/spec-draft/target-model/layers (fresh dirs + 30-day-old file,
    #     NO CACHEDIR.TAG and NO .rustc_info.json) -> PROTECTED in BOTH scan() and scan_fd()!
    spec_draft = root / 'builds/spec-draft'
    _make_file(spec_draft / 'target-model/layers/weights.safetensors', age=OLD_TS)
    _backdate_tree(spec_draft, age=OLD_TS)
    os.utime(spec_draft / 'target-model/layers', (FRESH_TS, FRESH_TS))
    os.utime(spec_draft / 'target-model', (FRESH_TS, FRESH_TS))

    # 4c. Negative (R2-I1): Symlink CACHEDIR.TAG inside target-model/ is NOT a regular Cargo marker -> PROTECTED.
    spec_sym_decoy = root / 'builds/spec-sym-decoy'
    _make_file(spec_sym_decoy / 'target-model/layers/weights.bin', age=OLD_TS)
    _backdate_tree(spec_sym_decoy, age=OLD_TS)
    sym_tag = spec_sym_decoy / 'target-model/CACHEDIR.TAG'
    sym_tag.symlink_to(dead_kache / 'target-cpu-gate-kache/CACHEDIR.TAG')
    os.utime(sym_tag, (OLD_TS, OLD_TS), follow_symlinks=False)
    os.utime(spec_sym_decoy / 'target-model/layers', (FRESH_TS, FRESH_TS))
    os.utime(spec_sym_decoy / 'target-model', (FRESH_TS, FRESH_TS))

    # 5. Negative (I1): Brand-new directory populated with old-mtime files (cp -p / copy2 / hardlink) -> PROTECTED.
    seeded_from_old = root / 'builds/seeded-from-old'
    _make_file(seeded_from_old / 'assets/preserved.bin', age=OLD_TS)
    os.utime(seeded_from_old / 'assets', (FRESH_TS, FRESH_TS))
    os.utime(seeded_from_old, (FRESH_TS, FRESH_TS))

    # 6. Negative (I1): Old build root with a fresh non-target* subdir holding old hardlinked files -> PROTECTED.
    old_root_fresh_sub = root / 'builds/old-root-fresh-sub'
    _make_file(old_root_fresh_sub / 'data/linked.bin', age=OLD_TS)
    _backdate_tree(old_root_fresh_sub, age=OLD_TS)
    os.utime(old_root_fresh_sub / 'data', (FRESH_TS, FRESH_TS))

    # 7. Negative (I1): Old non-empty build containing a brand-new EMPTY target-kache/ (no markers) -> PROTECTED.
    old_with_empty_tk = root / 'builds/old-with-empty-target-kache'
    _make_file(old_with_empty_tk / 'README.md', age=OLD_TS)
    _backdate_tree(old_with_empty_tk, age=OLD_TS)
    (old_with_empty_tk / 'target-kache/debug').mkdir(parents=True)
    os.utime(old_with_empty_tk / 'target-kache/debug', (FRESH_TS, FRESH_TS))
    os.utime(old_with_empty_tk / 'target-kache', (FRESH_TS, FRESH_TS))
    os.utime(old_with_empty_tk, (OLD_TS, OLD_TS))

    # 8. Negative: Freshly created empty directory tree -> PROTECTED.
    fresh_empty = root / 'builds/fresh-empty-build'
    (fresh_empty / 'sub').mkdir(parents=True)
    os.utime(fresh_empty / 'sub', (FRESH_TS, FRESH_TS))
    os.utime(fresh_empty, (FRESH_TS, FRESH_TS))

    # 9. Negative: Build dir with a freshly modified regular file -> PROTECTED.
    fresh_file_dir = root / 'builds/fresh-file-build'
    _make_file(fresh_file_dir / 'target/CACHEDIR.TAG', age=OLD_TS)
    _make_file(fresh_file_dir / 'target/old.rlib', age=OLD_TS)
    _make_file(fresh_file_dir / 'STATUS.md', age=FRESH_TS)
    os.utime(fresh_file_dir / 'target', (OLD_TS, OLD_TS))
    os.utime(fresh_file_dir, (OLD_TS, OLD_TS))

    # 10. Negative: Build dir with a freshly created dangling symlink -> PROTECTED.
    fresh_link_dir = root / 'builds/fresh-symlink-build'
    _make_file(fresh_link_dir / 'target/CACHEDIR.TAG', age=OLD_TS)
    _make_file(fresh_link_dir / 'target/old.rlib', age=OLD_TS)
    _backdate_tree(fresh_link_dir, age=OLD_TS)
    fresh_link = fresh_link_dir / 'target/new-link'
    fresh_link.symlink_to('/nonexistent/new')
    os.utime(fresh_link, (FRESH_TS, FRESH_TS), follow_symlinks=False)
    os.utime(fresh_link_dir / 'target', (OLD_TS, OLD_TS))
    os.utime(fresh_link_dir, (OLD_TS, OLD_TS))

    # 11. Negative (I1): Exited WIP container whose /wip had a fresh mkdir/rm outside target*/ -> PROTECTED
    #     by wip_mount_recently_modified even though all regular files inside /wip are old!
    wip_mkdir_dir = root / 'builds/wip-fresh-dir-805'
    _make_file(wip_mkdir_dir / 'slot/old.txt', age=OLD_TS)
    _backdate_tree(wip_mkdir_dir, age=OLD_TS)
    os.utime(wip_mkdir_dir / 'slot', (FRESH_TS, FRESH_TS))
    c_wip_recent = _container_obj(
        'e' * 64,
        'cuteafd-coordinator-wip-fresh-dir-805',
        running=False,
        wip_mount=wip_mkdir_dir,
        wip_instance='fresh-dir-805',
    )

    # 12. Negative (I1): .gc-trash-* sweep keeps include_dir_mtime=True even if renamed dir is an anchored target-kache/.
    fresh_trash = root / '.gc-trash-805-fresh'
    _make_file(fresh_trash / 'target-kache/CACHEDIR.TAG', age=OLD_TS)
    _make_file(fresh_trash / 'target-kache/old.rlib', age=OLD_TS)
    _backdate_tree(fresh_trash, age=OLD_TS)
    os.utime(fresh_trash / 'target-kache', (FRESH_TS, FRESH_TS))
    os.utime(fresh_trash, (OLD_TS, OLD_TS))

    # Direct scan() and scan_fd() verification for R2-I1 before apply removes positive targets.
    cutoff_ts = FIXED_NOW.timestamp() - 24.0 * 3600.0
    for probe_dir, expect_recent in (
        (spec_draft, True),
        (spec_draft / 'target-model', True),
        (spec_sym_decoy, True),
        (dead_kache, False),
        (dead_kache_rustc, False),
        (dead_standalone_cg, False),
    ):
        c_scan = agent.Candidate(probe_dir, 'build')
        agent.scan(c_scan, cutoff_ts)
        assert (c_scan.newest >= cutoff_ts) is expect_recent, (probe_dir, 'scan', c_scan.newest)
        dfd = os.open(probe_dir, agent._DIR_OPEN_FLAGS)
        try:
            c_fd = agent.Candidate(probe_dir, 'build')
            agent.scan_fd(c_fd, cutoff_ts, target_fd=dfd, target_stat=os.fstat(dfd))
        finally:
            os.close(dfd)
        assert (c_fd.newest >= cutoff_ts) is expect_recent, (probe_dir, 'scan_fd', c_fd.newest)

    dk_state = cluster['tmp'] / 'dk_805_mtime.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_805_mtime_bin', dk_state, [c_wip_recent])

    plan_res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk),
    })
    assert plan_res['status'] == 'ok', plan_res
    planned_rels = {c.get('rel') for c in plan_res['candidates']}
    kept_by_rel = {k.get('rel'): k['reason_keys'] for k in plan_res['kept']}
    kept_by_target = {k.get('target'): k['reason_keys'] for k in plan_res['kept']}

    assert {
        'builds/dead-kache-bumped',
        'builds/dead-kache-rustc-info',
        'builds/dead-old-symlink',
        'builds/fresh-parent-with-dead-cg/head/target-cpu-gate-kache',
        'builds/old-empty-build',
    } <= planned_rels
    for protected_rel in (
        'builds/spec-draft',
        'builds/spec-sym-decoy',
        'builds/seeded-from-old',
        'builds/old-root-fresh-sub',
        'builds/old-with-empty-target-kache',
        'builds/fresh-parent-with-dead-cg/head/target-cpu-gate-plain',
        'builds/fresh-empty-build',
        'builds/fresh-file-build',
        'builds/fresh-symlink-build',
    ):
        assert protected_rel not in planned_rels, protected_rel
        assert 'within_grace_window' in kept_by_rel[protected_rel], protected_rel
    assert '.gc-trash-805-fresh' not in planned_rels
    assert 'within_gc_trash_grace_window' in kept_by_rel['.gc-trash-805-fresh']
    assert 'wip_mount_recently_modified' in kept_by_target['cuteafd-coordinator-wip-fresh-dir-805']

    apply_res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk),
    })
    assert apply_res['status'] == 'ok', apply_res
    assert not dead_kache.exists()
    assert not dead_kache_rustc.exists()
    assert not dead_old_link.exists()
    assert not dead_standalone_cg.exists()
    assert not old_empty.exists()
    assert (spec_draft / 'target-model/layers/weights.safetensors').exists()
    assert (spec_sym_decoy / 'target-model/layers/weights.bin').exists()
    assert (seeded_from_old / 'assets/preserved.bin').exists()
    assert (old_root_fresh_sub / 'data/linked.bin').exists()
    assert (old_with_empty_tk / 'target-kache/debug').exists()
    assert empty_standalone_cg.exists()
    assert fresh_empty.exists()
    assert (fresh_file_dir / 'STATUS.md').exists()
    assert (fresh_link_dir / 'target/new-link').is_symlink()
    assert (fresh_trash / 'target-kache/old.rlib').exists()
    assert (wip_mkdir_dir / 'slot/old.txt').exists()


def test_broad_caches_builds_mount_does_not_blanket_protect_unrelated_subdirs(cluster, monkeypatch):
    """#805 B2/I2: A STOPPED container bind-mounting caches/builds -> /opt/cuteafd-target (or an ancestor
    like repo/state root) must NOT blanket-protect unrelated dead builds/* subdirs, while placement stores,
    specific subdir mounts, stopped container WorkingDir/relative/cmd/env refs, evidence pins, active jobs,
    wip-*, and dev-targets stay 100% protected; and a RUNNING broad-mount container starting mid-Phase-2
    (even with sleep infinity and zero cmd/env refs) MUST immediately protect remaining candidates."""
    root = cluster['raptor_cache']
    builds = root / 'builds'

    # Placement stores (both generations, frozen by PLACEMENT_MIGRATION_FREEZE=True).
    assert agent.PLACEMENT_MIGRATION_FREEZE is True
    for store, pub in (('placement-inputs', 'pub-20261214'), ('v4-placement-inputs', 'v4-pub-20261214')):
        pub_dir = builds / store / pub
        _make_file(pub_dir / 'INPUTS.json', age=OLD_TS, content=json.dumps({'files': {}}).encode())
        _backdate_tree(pub_dir, age=OLD_TS)
        cur_link = builds / store / 'current'
        if cur_link.is_symlink() or cur_link.exists():
            cur_link.unlink()
        cur_link.symlink_to(pub)

    # Unrelated dead builds (must be reclaimable despite STOPPED broad caches/builds mount).
    dead_1 = _make_file(builds / 'aaa-unrelated-dead-1/target/a.rlib', age=OLD_TS).parents[1]
    _backdate_tree(dead_1, age=OLD_TS)
    dead_2 = _make_file(builds / 'mmm-unrelated-dead-2/target/b.rlib', age=OLD_TS).parents[1]
    _backdate_tree(dead_2, age=OLD_TS)
    dead_3 = _make_file(builds / 'zzz-unrelated-dead-3/target/c.rlib', age=OLD_TS).parents[1]
    _backdate_tree(dead_3, age=OLD_TS)

    # Protected via stopped broad-mount container WorkingDir / relative arg / env / cmd (including nested cpu-gate scratch).
    env_active = _make_file(builds / 'active-via-env/target/env.rlib', age=OLD_TS).parents[1]
    _make_file(env_active / 'head/tmp/scratch.bin', age=OLD_TS)
    _backdate_tree(env_active, age=OLD_TS)
    cmd_active = _make_file(builds / 'active-via-cmd/out/result.json', age=OLD_TS).parents[1]
    _backdate_tree(cmd_active, age=OLD_TS)
    wd_active = _make_file(builds / 'active-via-workdir/target/wd.rlib', age=OLD_TS).parents[1]
    _backdate_tree(wd_active, age=OLD_TS)
    rel_active = _make_file(builds / 'active-via-rel/out/rel.bin', age=OLD_TS).parents[1]
    _backdate_tree(rel_active, age=OLD_TS)

    # Protected via specific subdir mounts, wip-*, dev-targets, pins, and active jobs.
    spec_mounted = _make_file(builds / 'specific-mounted/target/x.rlib', age=OLD_TS).parents[1]
    _backdate_tree(spec_mounted, age=OLD_TS)
    wip_live = _make_file(builds / 'wip-live-mounted/slot', age=OLD_TS).parent
    _backdate_tree(wip_live, age=OLD_TS)
    dev_target_live = _make_file(builds / 'dev-targets/checkout-live/kache/debug/bin', age=OLD_TS).parents[2]
    _backdate_tree(dev_target_live, age=OLD_TS)
    pinned_dir = _make_file(builds / 'pinned-evidence/report.json', age=OLD_TS).parent
    _backdate_tree(pinned_dir, age=OLD_TS)
    active_job_dir = _make_file(builds / 'active-job-build/target/job.rlib', age=OLD_TS).parents[1]
    _backdate_tree(active_job_dir, age=OLD_TS)

    # Write active evidence pin for builds/pinned-evidence.
    (root / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [{
            'path': 'builds/pinned-evidence',
            'owner': 'agy',
            'expires': '2026-12-31',
            'reason': 'regression test pin',
        }],
    }), encoding='utf-8')

    # STOPPED containers mounting broad caches/builds -> /opt/cuteafd-target and ancestor -> /workspace/cuteafd.
    c_broad_stopped = _container_obj(
        '1' * 64,
        'cuteafd-placement-export-805-stopped',
        running=False,
        working_dir='/opt/cuteafd-target',
        cmd=[
            'python3', 'scripts/build/export-placement-inputs.py',
            '--out=/opt/cuteafd-target/active-via-cmd/out',
            '--rel', 'active-via-rel/out',
        ],
        extra_mounts=[
            (builds, '/opt/cuteafd-target'),
            (root.parent, '/workspace/cuteafd'),
        ],
    )
    c_broad_stopped['Config']['Env'] = [
        'CARGO_TARGET_DIR=/opt/cuteafd-target/active-via-env',
        'CUTEAFD_BUILD_ROOT=/opt/cuteafd-target',  # exact broad dst must NOT re-trigger blanket protection on stopped container
        f'CUTEAFD_CACHE_ROOT={root}',              # broad cache_root must NOT re-trigger blanket protection on stopped container
    ]
    c_broad_stopped_wd = _container_obj(
        '5' * 64,
        'cuteafd-stopped-workdir-805',
        running=False,
        working_dir='/opt/cuteafd-target/active-via-workdir',
        cmd=['cargo', 'test'],
        extra_mounts=[(builds, '/opt/cuteafd-target')],
    )

    # Container holding specific subdir mounts for specific-mounted, wip-live-mounted, and dev-targets/checkout-live.
    c_specific = _container_obj(
        '2' * 64,
        'cuteafd-dev-specific-805',
        running=True,
        cmd=['cargo', 'test'],
        extra_mounts=[
            (spec_mounted / 'target', '/work/target'),
            (wip_live, '/wip'),
            (dev_target_live / 'kache', '/opt/cuteafd-target'),
        ],
    )

    dk_state = cluster['tmp'] / 'dk_805_broad.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_805_broad_bin', dk_state,
        [c_broad_stopped, c_broad_stopped_wd, c_specific],
    )
    job_refs = [{
        'label': 'active_peerswarm_job:export-805',
        'paths': [str(agent.real(active_job_dir))],
        'tokens': ('active-job-build',),
        'text': f'--build-dir {active_job_dir}',
    }]

    plan_res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk),
        'active_refs': job_refs,
    })
    assert plan_res['status'] == 'ok', plan_res
    planned_rels = {c['rel'] for c in plan_res['candidates']}
    kept_by_rel = {k['rel']: k['reason_keys'] for k in plan_res['kept']}

    assert {'builds/aaa-unrelated-dead-1', 'builds/mmm-unrelated-dead-2', 'builds/zzz-unrelated-dead-3'} <= planned_rels
    for protected_rel in (
        'builds/active-via-env',
        'builds/active-via-env/head/tmp',
        'builds/active-via-cmd',
        'builds/active-via-workdir',
        'builds/active-via-rel',
        'builds/specific-mounted',
        'builds/wip-live-mounted',
        'builds/dev-targets/checkout-live',
        'builds/pinned-evidence',
        'builds/active-job-build',
    ):
        assert protected_rel not in planned_rels, protected_rel
    assert 'referenced_by_container_cmd_env' in kept_by_rel['builds/active-via-env']
    assert 'referenced_by_container_cmd_env' in kept_by_rel['builds/active-via-env/head/tmp']
    assert 'referenced_by_container_cmd_env' in kept_by_rel['builds/active-via-cmd']
    assert 'referenced_by_container_cmd_env' in kept_by_rel['builds/active-via-workdir']
    assert 'referenced_by_container_cmd_env' in kept_by_rel['builds/active-via-rel']
    assert 'mounted_by_container' in kept_by_rel['builds/specific-mounted']
    assert 'mounted_by_container' in kept_by_rel['builds/wip-live-mounted']
    assert 'mounted_by_container' in kept_by_rel['builds/dev-targets/checkout-live']
    assert 'evidence_pin' in kept_by_rel['builds/pinned-evidence']
    assert 'referenced_by_active_peerswarm_job' in kept_by_rel['builds/active-job-build']

    # Mid-Phase-2 races:
    # 1) After aaa-unrelated-dead-1 is removed, a STOPPED broad-mount container appears with
    #    WorkingDir=/opt/cuteafd-target/mmm-unrelated-dead-2 -> Phase 2 re-check protects dead_2 via ref!
    # 2) Right before zzz-unrelated-dead-3, a RUNNING broad-mount container starts with ONLY sleep infinity
    #    (zero cmd/env/workdir refs) -> Phase 2 re-check protects dead_3 via blanket running mount!
    real_remove_opened = agent._remove_opened_entry

    def start_containers_mid_loop(parent_fd, name, target_fd, target_stat, **kw):
        real_remove_opened(parent_fd, name, target_fd, target_stat, **kw)
        if name == 'aaa-unrelated-dead-1':
            st = json.loads(dk_state.read_text())
            c_mid_stopped = _container_obj(
                '3' * 64,
                'cuteafd-midloop-stopped-wd-805',
                running=False,
                working_dir='/opt/cuteafd-target/mmm-unrelated-dead-2',
                cmd=['cargo', 'test'],
                extra_mounts=[(builds, '/opt/cuteafd-target')],
            )
            st['containers'].append(c_mid_stopped)
            dk_state.write_text(json.dumps(st, indent=2))

    real_snap = agent._live_docker_protection_snapshot
    snap_calls = {'n': 0}

    def snap_with_running_before_dead3(*args, **kwargs):
        snap_calls['n'] += 1
        # Call 1 = aaa-unrelated-dead-1, Call 2 = mmm-unrelated-dead-2 (kept via stopped WorkingDir),
        # Call 3 = zzz-unrelated-dead-3 -> inject RUNNING exec-only broad-mount container!
        if snap_calls['n'] == 3:
            st = json.loads(dk_state.read_text())
            c_mid_running = _container_obj(
                '6' * 64,
                'cuteafd-midloop-running-broad-805',
                running=True,
                cmd=['sleep', 'infinity'],
                extra_mounts=[(builds, '/opt/cuteafd-target')],
            )
            st['containers'].append(c_mid_running)
            dk_state.write_text(json.dumps(st, indent=2))
        return real_snap(*args, **kwargs)

    monkeypatch.setattr(agent, '_remove_opened_entry', start_containers_mid_loop)
    monkeypatch.setattr(agent, '_live_docker_protection_snapshot', snap_with_running_before_dead3)

    apply_res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk),
        'active_refs': job_refs,
    })
    assert apply_res['status'] == 'ok', apply_res
    assert not dead_1.exists()
    assert (dead_2 / 'target/b.rlib').exists()
    assert (dead_3 / 'target/c.rlib').exists()
    kept_apply = {k['rel']: k['reason_keys'] for k in apply_res['kept']}
    assert 'rechecked_referenced_by_container_cmd_env' in kept_apply['builds/mmm-unrelated-dead-2']
    assert 'rechecked_mounted_by_container' in kept_apply['builds/zzz-unrelated-dead-3']
    # Every protected build & placement store survived intact.
    assert (builds / 'placement-inputs/pub-20261214/INPUTS.json').exists()
    assert (builds / 'v4-placement-inputs/v4-pub-20261214/INPUTS.json').exists()
    assert (env_active / 'head/tmp/scratch.bin').exists()
    assert (cmd_active / 'out/result.json').exists()
    assert (wd_active / 'target/wd.rlib').exists()
    assert (rel_active / 'out/rel.bin').exists()
    assert (spec_mounted / 'target/x.rlib').exists()
    assert (wip_live / 'slot').exists()
    assert (dev_target_live / 'kache/debug/bin').exists()
    assert (pinned_dir / 'report.json').exists()
    assert (active_job_dir / 'target/job.rlib').exists()


def test_running_broad_mount_containers_blanket_protect_all_paths_multihost(cluster):
    """#805 B2/I2: RUNNING containers with broad mounts (caches/builds or whole cache_root) MUST
    keep blanket protection in multi-host plan + apply for WorkingDir, relative args, env-computed
    paths, docker exec-only containers, tmp/, wip-run/, targets/, kache-helper-*, build caches, and
    .gc-trash-*, including when a stopped container sharing the same broad mount is listed first."""
    root = cluster['raptor_cache']
    builds = root / 'builds'

    live_wd = _make_file(builds / 'live-via-workdir/target/a.rlib', age=OLD_TS).parents[1]
    _backdate_tree(live_wd, age=OLD_TS)
    live_rel = _make_file(builds / 'live-rel/out/b.bin', age=OLD_TS).parents[1]
    _backdate_tree(live_rel, age=OLD_TS)
    live_exec = _make_file(builds / 'live-exec-only/target/c.rlib', age=OLD_TS).parents[1]
    _backdate_tree(live_exec, age=OLD_TS)
    tmp_scratch = _make_file(root / 'tmp/job-scratch/data.bin', age=OLD_TS).parent
    _backdate_tree(tmp_scratch, age=OLD_TS)
    wip_run_dir = _make_file(root / 'wip-run/slot-live/serve-default/bin/cuteafd', age=OLD_TS).parents[1]
    _backdate_tree(root / 'wip-run/slot-live', age=OLD_TS)
    targets_dir = _make_file(root / 'targets/live-target/debug/bin', age=OLD_TS).parents[1]
    _backdate_tree(targets_dir, age=OLD_TS)
    kh_dir = _make_file(root / 'kache-helper-oldinst/sock', age=OLD_TS).parent
    _backdate_tree(kh_dir, age=OLD_TS)
    sccache_dir = _make_file(root / 'sccache/obj.o', age=OLD_TS).parent
    _backdate_tree(sccache_dir, age=OLD_TS)
    trash_dir = _make_file(root / '.gc-trash-805-old/blob', age=OLD_TS).parent
    _backdate_tree(trash_dir, age=OLD_TS)

    # Subcase A: Running broad caches/builds containers (WorkingDir, relative args, sleep+exec),
    # with a STOPPED broad caches/builds container listed FIRST to prove dedupe never drops the running one.
    c_stopped_first = _container_obj(
        'a' * 64, 'stopped-broad-first', running=False,
        cmd=['sleep', '1'], extra_mounts=[(builds, '/opt/cuteafd-target')],
    )
    c_run_wd = _container_obj(
        'b' * 64, 'running-broad-workdir', running=True,
        working_dir='/opt/cuteafd-target/live-via-workdir',
        cmd=['cargo', 'test'], extra_mounts=[(builds, '/opt/cuteafd-target')],
    )
    c_run_rel = _container_obj(
        'c' * 64, 'running-broad-rel', running=True,
        working_dir='/opt/cuteafd-target',
        cmd=['python3', 'run.py', '--out', 'live-rel/out'],
        extra_mounts=[(builds, '/opt/cuteafd-target')],
    )
    c_run_exec = _container_obj(
        'd' * 64, 'running-broad-exec-only', running=True,
        cmd=['sleep', 'infinity'], extra_mounts=[(builds, '/opt/cuteafd-target')],
    )
    dk_state_a = cluster['tmp'] / 'dk_805_run_builds.json'
    fake_dk_a = _make_fake_docker(
        cluster['tmp'] / 'dk_805_run_builds_bin', dk_state_a,
        [c_stopped_first, c_run_wd, c_run_rel, c_run_exec],
    )
    plan_a = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_a),
    })
    assert plan_a['status'] == 'ok', plan_a
    planned_a = {c.get('rel') for c in plan_a['candidates']}
    kept_a = {k.get('rel'): k['reason_keys'] for k in plan_a['kept']}
    for rel in ('builds/live-via-workdir', 'builds/live-rel', 'builds/live-exec-only'):
        assert rel not in planned_a, rel
        assert 'mounted_by_container' in kept_a[rel], rel

    # Subcase B: Running container mounting whole cache_root (/caches) with env-computed path
    # protects builds/*, tmp/*, wip-run/*, targets/*, kache-helper-*, build caches, and .gc-trash-*
    # across BOTH plan and apply (--class all)!
    c_run_root = _container_obj(
        'e' * 64, 'running-whole-cache-root', running=True,
        cmd=['sh', '-c', 'cd "$CUTEAFD_CACHE_ROOT/tmp/$SLUG" && sleep infinity'],
        extra_mounts=[(root, '/caches')],
    )
    c_run_root['Config']['Env'] = ['CUTEAFD_CACHE_ROOT=/caches']
    dk_state_b = cluster['tmp'] / 'dk_805_run_root.json'
    fake_dk_b = _make_fake_docker(
        cluster['tmp'] / 'dk_805_run_root_bin', dk_state_b,
        [c_stopped_first, c_run_root],
    )
    plan_b = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'cleanup_class': 'all',
        'no_kache': True,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_b),
    })
    assert plan_b['status'] == 'ok', plan_b
    planned_b = {c.get('rel') for c in plan_b['candidates']}
    kept_b = {k.get('rel'): k['reason_keys'] for k in plan_b['kept']}
    expected_protected = (
        'builds/live-via-workdir',
        'builds/live-rel',
        'builds/live-exec-only',
        'tmp/job-scratch',
        'wip-run/slot-live/serve-default',
        'targets/live-target',
        'kache-helper-oldinst',
        'sccache',
        '.gc-trash-805-old',
    )
    for rel in expected_protected:
        assert rel not in planned_b, rel
        assert 'mounted_by_container' in kept_b[rel], (rel, kept_b.get(rel))

    apply_b = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'cleanup_class': 'all',
        'no_kache': True,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_b),
    })
    assert apply_b['status'] == 'ok', apply_b
    for p in (live_wd, live_rel, live_exec, tmp_scratch, wip_run_dir, targets_dir, kh_dir, sccache_dir, trash_dir):
        assert p.exists(), p

    # Subcase C (R2-N1): A `created` container (between `docker create` and start; running=False,
    # status='created') with a broad mount MUST also fail closed and blanket-protect paths under it!
    c_created_root = _container_obj(
        'f' * 64, 'created-whole-cache-root', running=False, status='created',
        cmd=['sleep', 'infinity'],
        extra_mounts=[(root, '/caches')],
    )
    dk_state_c = cluster['tmp'] / 'dk_805_created_root.json'
    fake_dk_c = _make_fake_docker(
        cluster['tmp'] / 'dk_805_created_root_bin', dk_state_c,
        [c_stopped_first, c_created_root],
    )
    plan_c = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'cleanup_class': 'all',
        'no_kache': True,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_c),
    })
    assert plan_c['status'] == 'ok', plan_c
    planned_c = {c.get('rel') for c in plan_c['candidates']}
    kept_c = {k.get('rel'): k['reason_keys'] for k in plan_c['kept']}
    for rel in expected_protected:
        assert rel not in planned_c, rel
        assert 'mounted_by_container' in kept_c[rel], (rel, kept_c.get(rel))

    apply_c = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'cleanup_class': 'all',
        'no_kache': True,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_c),
    })
    assert apply_c['status'] == 'ok', apply_c
    for p in (live_wd, live_rel, live_exec, tmp_scratch, wip_run_dir, targets_dir, kh_dir, sccache_dir, trash_dir):
        assert p.exists(), p


def test_nested_symlinked_and_root_dst_broad_mounts(cluster):
    """#805 I2/N3: Nested broad mounts (longest-destination-first + trailing slash), symlinked broad
    mount sources / cache_root, and root destination `/` translation edge case for both running
    (blanket-protected) and stopped (specific refs protected, unrelated dead builds reclaimed) containers."""
    root = cluster['raptor_cache']
    builds = root / 'builds'

    slot_inner = _make_file(builds / 'slot-inner/out/a.bin', age=OLD_TS).parents[1]
    _backdate_tree(slot_inner, age=OLD_TS)
    slot_outer = _make_file(builds / 'slot-outer/out/b.bin', age=OLD_TS).parents[1]
    _backdate_tree(slot_outer, age=OLD_TS)
    tmp_outer = _make_file(root / 'tmp/scratch-outer/c.bin', age=OLD_TS).parent
    _backdate_tree(tmp_outer, age=OLD_TS)
    slot_sym_env = _make_file(builds / 'slot-sym-env/out/d.bin', age=OLD_TS).parents[1]
    _backdate_tree(slot_sym_env, age=OLD_TS)
    slot_root_wd = _make_file(builds / 'slot-root-wd/out/e.bin', age=OLD_TS).parents[1]
    _backdate_tree(slot_root_wd, age=OLD_TS)
    slot_root_cmd = _make_file(builds / 'slot-root-cmd/out/f.bin', age=OLD_TS).parents[1]
    _backdate_tree(slot_root_cmd, age=OLD_TS)
    slot_root_rel = _make_file(builds / 'slot-root-rel/out/g.bin', age=OLD_TS).parents[1]
    _backdate_tree(slot_root_rel, age=OLD_TS)
    dead_unrel = _make_file(builds / 'dead-unrelated-nested/target/z.rlib', age=OLD_TS).parents[1]
    _backdate_tree(dead_unrel, age=OLD_TS)

    # Symlink pointing to caches/builds.
    sym_builds = cluster['tmp'] / 'sym_builds'
    sym_builds.symlink_to(builds)
    # Symlink pointing to caches root (used in direct host-path ref).
    sym_root = cluster['tmp'] / 'sym_caches'
    sym_root.symlink_to(root)

    # Part 1: Running container mounting symlinked broad source keeps blanket protection!
    c_run_sym = _container_obj(
        '1' * 64, 'running-symlinked-broad', running=True,
        cmd=['sleep', 'infinity'], extra_mounts=[(sym_builds, '/opt/cuteafd-target/')],
    )
    dk_sym_run = _make_fake_docker(
        cluster['tmp'] / 'dk_805_sym_run_bin', cluster['tmp'] / 'dk_805_sym_run.json', [c_run_sym],
    )
    plan_run = agent.run_host_agent({
        'host': 'raptor', 'role': 'coordinator', 'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0, 'no_placement_prune': True,
        'cache_root': str(root), 'docker_bin': str(dk_sym_run),
    })
    assert plan_run['status'] == 'ok', plan_run
    assert 'builds/dead-unrelated-nested' not in {c.get('rel') for c in plan_run['candidates']}

    # Part 2: Stopped containers with (a) nested broad mounts + trailing slash, (b) symlinked mount
    # + symlinked host path, and (c) root destination `/` translation (WorkingDir, Cmd, relative arg).
    c_stopped_nested = _container_obj(
        '2' * 64, 'stopped-nested-broad', running=False,
        cmd=[
            'python3', 'run.py',
            '--inner=/workspace/opt/cuteafd-target/slot-inner/out',
            '--outer=/workspace/peerswarm.state/caches/builds/slot-outer/out',
            '--tmp=/workspace/peerswarm.state/caches/tmp/scratch-outer',
        ],
        extra_mounts=[
            (cluster['repo'], '/workspace'),
            (sym_builds, '/workspace/opt/cuteafd-target/'),
        ],
    )
    c_stopped_nested['Config']['Env'] = [f'SYM_OUT={sym_root}/builds/slot-sym-env/out']

    c_stopped_root_dst_1 = _container_obj(
        '3' * 64, 'stopped-root-dst-wd-cmd', running=False,
        working_dir='/slot-root-wd',
        cmd=['python3', 'run.py', '--out=/slot-root-cmd/out'],
        extra_mounts=[(builds, '/')],
    )
    c_stopped_root_dst_2 = _container_obj(
        '4' * 64, 'stopped-root-dst-rel', running=False,
        working_dir='/',
        cmd=['cat', 'slot-root-rel/out/g.bin'],
        extra_mounts=[(builds, '/')],
    )
    dk_stopped = _make_fake_docker(
        cluster['tmp'] / 'dk_805_nested_stop_bin', cluster['tmp'] / 'dk_805_nested_stop.json',
        [c_stopped_nested, c_stopped_root_dst_1, c_stopped_root_dst_2],
    )
    plan_stop = agent.run_host_agent({
        'host': 'raptor', 'role': 'coordinator', 'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0, 'no_placement_prune': True,
        'cache_root': str(root), 'docker_bin': str(dk_stopped),
    })
    assert plan_stop['status'] == 'ok', plan_stop
    planned_stop = {c.get('rel') for c in plan_stop['candidates']}
    kept_stop = {k.get('rel'): k['reason_keys'] for k in plan_stop['kept']}
    assert 'builds/dead-unrelated-nested' in planned_stop
    for protected_rel in (
        'builds/slot-inner',
        'builds/slot-outer',
        'tmp/scratch-outer',
        'builds/slot-sym-env',
        'builds/slot-root-wd',
        'builds/slot-root-cmd',
        'builds/slot-root-rel',
    ):
        assert protected_rel not in planned_stop, protected_rel
        assert 'referenced_by_container_cmd_env' in kept_stop[protected_rel], (protected_rel, kept_stop.get(protected_rel))


def test_broad_mount_on_reclaimable_wip_container_does_not_defer_unrelated_builds(cluster):
    """#805 B2: Removing a STOPPED idle WIP container that mounted broad caches/builds defers its own
    wip_instance, specific mounts, and WorkingDir/cmd/env broad-mount refs — NOT unrelated dead builds/*
    directories; while a RUNNING idle-sleep WIP container with a broad mount still fails closed (defers
    its broad mount for the run in which it is stopped/removed)."""
    root = cluster['raptor_cache']
    builds = root / 'builds'
    wip_old = _make_file(builds / 'wip-old-broad-805/slot', age=OLD_TS).parent
    _backdate_tree(wip_old, age=OLD_TS)
    wip_extra_wd = _make_file(builds / 'wip-extra-wd-805/target/y.rlib', age=OLD_TS).parents[1]
    _backdate_tree(wip_extra_wd, age=OLD_TS)
    unrelated_dead = _make_file(builds / 'unrelated-dead-defer/target/x.rlib', age=OLD_TS).parents[1]
    _backdate_tree(unrelated_dead, age=OLD_TS)

    # Case 1: STOPPED reclaimable WIP container with broad mount + specific WorkingDir ref.
    c_idle = _container_obj(
        '4' * 64,
        'cuteafd-coordinator-wip-old-broad-805',
        running=False,
        wip_mount=wip_old,
        wip_instance='old-broad-805',
        working_dir='/opt/cuteafd-target/wip-extra-wd-805',
        extra_mounts=[(builds, '/opt/cuteafd-target')],
    )
    dk_state = cluster['tmp'] / 'dk_805_defer.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_805_defer_bin', dk_state, [c_idle])

    plan_res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk),
    })
    assert plan_res['status'] == 'ok', plan_res
    planned_by_rel = {c.get('rel'): c for c in plan_res['candidates'] if c.get('rel')}
    assert 'builds/unrelated-dead-defer' in planned_by_rel
    assert 'depends_on_container_ids' not in (planned_by_rel['builds/unrelated-dead-defer'].get('meta') or {})
    # Specific mounts and WorkingDir broad-mount refs are linked to c_idle and unlocked in one pass.
    assert 'builds/wip-old-broad-805' in planned_by_rel
    assert planned_by_rel['builds/wip-old-broad-805']['reason'] == 'idle_after_container_removal'
    assert planned_by_rel['builds/wip-old-broad-805']['meta']['depends_on_container_ids'] == ['4' * 64]
    assert 'builds/wip-extra-wd-805' in planned_by_rel
    assert planned_by_rel['builds/wip-extra-wd-805']['reason'] == 'idle_after_container_removal'
    assert planned_by_rel['builds/wip-extra-wd-805']['meta']['depends_on_container_ids'] == ['4' * 64]

    # If docker rm fails for c_idle, unrelated-dead-defer is STILL cleaned while wip_old & wip_extra_wd survive!
    dk_state_fail = cluster['tmp'] / 'dk_805_defer_fail.json'
    fake_dk_fail = _make_fake_docker(
        cluster['tmp'] / 'dk_805_defer_fail_bin', dk_state_fail, [c_idle], fail_rm_ids=['4' * 64],
    )
    apply_fail = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_fail),
    })
    assert apply_fail['status'] == 'partial_error', apply_fail
    assert not unrelated_dead.exists()
    assert (wip_old / 'slot').exists()
    assert (wip_extra_wd / 'target/y.rlib').exists()

    # When docker rm succeeds, wip_old & wip_extra_wd are cleanly removed in the same pass!
    apply_res = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk),
    })
    assert apply_res['status'] == 'ok', apply_res
    assert not wip_old.exists()
    assert not wip_extra_wd.exists()

    # Case 2: RUNNING idle-sleep reclaimable WIP container with a broad mount links broad-mounted
    # builds to c_run_idle (depends_on_container_ids=['7'*64]): kept if stop/rm fails, removed in
    # the same pass once c_run_idle is confirmed stopped & removed in Phase 1.
    _make_file(wip_old / 'slot', age=OLD_TS)
    _backdate_tree(wip_old, age=OLD_TS)
    unrelated_dead_2 = _make_file(builds / 'unrelated-dead-defer-run/target/z.rlib', age=OLD_TS).parents[1]
    _backdate_tree(unrelated_dead_2, age=OLD_TS)
    c_run_idle = _container_obj(
        '7' * 64,
        'cuteafd-coordinator-wip-run-broad-805',
        running=True,
        wip_mount=wip_old,
        wip_instance='run-broad-805',
        cmd=['sleep', 'infinity'],
        extra_mounts=[(builds, '/opt/cuteafd-target')],
    )
    dk_state_run = cluster['tmp'] / 'dk_805_defer_run.json'
    fake_dk_run = _make_fake_docker(
        cluster['tmp'] / 'dk_805_defer_run_bin', dk_state_run, [c_run_idle],
        top_map={'7' * 64: [0, 'PID PPID COMMAND ARGS\n2120099 2120031 sleep sleep infinity\n']},
    )
    plan_run = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'plan',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_run),
    })
    assert plan_run['status'] == 'ok', plan_run
    planned_run_by_rel = {c.get('rel'): c for c in plan_run['candidates'] if c.get('rel')}
    assert 'builds/unrelated-dead-defer-run' in planned_run_by_rel
    assert planned_run_by_rel['builds/unrelated-dead-defer-run']['meta']['depends_on_container_ids'] == ['7' * 64]

    # Fail-closed check: if c_run_idle fails docker rm, unrelated_dead_2 MUST survive!
    dk_state_run_fail = cluster['tmp'] / 'dk_805_defer_run_fail.json'
    fake_dk_run_fail = _make_fake_docker(
        cluster['tmp'] / 'dk_805_defer_run_fail_bin', dk_state_run_fail, [c_run_idle],
        top_map={'7' * 64: [0, 'PID PPID COMMAND ARGS\n2120099 2120031 sleep sleep infinity\n']},
        fail_rm_ids=['7' * 64],
    )
    apply_run_fail = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_run_fail),
    })
    assert apply_run_fail['status'] == 'partial_error', apply_run_fail
    assert (unrelated_dead_2 / 'target/z.rlib').exists()

    apply_run = agent.run_host_agent({
        'host': 'raptor',
        'role': 'coordinator',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(root),
        'docker_bin': str(fake_dk_run),
    })
    assert apply_run['status'] == 'ok', apply_run
    assert not unrelated_dead_2.exists()


# ------------------------- Item #834 (Review #3045 Simple Rule) Tests -------------------------


def _upgrade_db_for_834(db_path: Path) -> None:
    """Add production PeerSwarm columns (`jobs.item_id/finished_at/last_checked_at`, `items.owner_peer`)."""
    conn = sqlite3.connect(str(db_path))
    try:
        jcols = {r[1] for r in conn.execute('PRAGMA table_info(jobs)').fetchall()}
        for col, ddl in (
            ('item_id', 'INTEGER'),
            ('finished_at', 'TEXT'),
            ('last_checked_at', 'TEXT'),
        ):
            if col not in jcols:
                conn.execute(f'ALTER TABLE jobs ADD COLUMN {col} {ddl}')
        icols = {r[1] for r in conn.execute('PRAGMA table_info(items)').fetchall()}
        if 'owner_peer' not in icols:
            conn.execute('ALTER TABLE items ADD COLUMN owner_peer TEXT')
        conn.commit()
    finally:
        conn.close()


def _make_sealed_wip_slot(
    cache_root: Path,
    instance: str,
    slot: str,
    *,
    revision: str,
    roles: tuple[str, ...] = ('coordinator',),
    age: float = FRESH_TS,
    cloned_from: str | None = None,
    corrupt_fingerprint: bool = False,
    omit_seal: bool = False,
) -> Path:
    """Create a realistic sealed WIP slot tree (META.json, SHA-256 FINGERPRINT, revision, manifests)."""
    root_dir = cache_root / 'builds' / (f'wip-{instance}' if instance else 'wip')
    slot_dir = root_dir / 'slots' / slot
    for role in roles:
        rdir = slot_dir / role
        ws = rdir / 'workspace'
        art = ws / '.cuteafd-wip'
        art.mkdir(parents=True, exist_ok=True)
        (ws / '.cuteafd-source-revision').write_text(revision + '\n', encoding='utf-8')
        blob = art / 'libcuteafd_native.so'
        blob.write_bytes(b'\x7fELF' + b'\x00' * 128)
        src_sums = rdir / 'SOURCE_SHA256SUMS'
        src_sums.write_text(f'{hashlib.sha256((revision + chr(10)).encode()).hexdigest()}  ./.cuteafd-source-revision\n', encoding='utf-8')
        art_sums = art / 'ARTIFACT_SHA256SUMS'
        art_sums.write_text(f'{hashlib.sha256(blob.read_bytes()).hexdigest()}  libcuteafd_native.so\n', encoding='utf-8')
        meta = {
            'schema': 1,
            'role': role,
            'slot': slot,
            'wip_instance': instance,
            'wip_root': str(root_dir),
            'build_key': hashlib.sha256(f'{instance}:{slot}:{revision}:{role}'.encode()).hexdigest(),
            'source_manifest_sha256': hashlib.sha256(src_sums.read_bytes()).hexdigest(),
            'artifact_manifest_sha256': hashlib.sha256(art_sums.read_bytes()).hexdigest(),
            'built_unix': int(age),
        }
        if cloned_from is not None:
            meta['cloned_from'] = cloned_from
        if not omit_seal:
            meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + '\n').encode('utf-8')
            (rdir / 'META.json').write_bytes(meta_bytes)
            fp = hashlib.sha256(meta_bytes).hexdigest()
            if corrupt_fingerprint:
                fp = '0' * 64
            (rdir / 'FINGERPRINT').write_text(fp + '\n', encoding='utf-8')
    _backdate_tree(slot_dir, age=age)
    if instance:
        os.utime(root_dir / 'slots', (age, age), follow_symlinks=False)
        os.utime(root_dir, (age, age), follow_symlinks=False)
    return slot_dir


def _write_wip_slot_reg(
    cache_root: Path,
    instance: str,
    slot: str,
    *,
    item_id: int | None = None,
    owner: str | None = None,
    superseded_by: object = None,
    branch: str | None = None,
    workdir: str | None = None,
    task: str | None = None,
    age: float = FRESH_TS,
) -> Path:
    slots_dir = cache_root / 'wip-slots' / instance if instance else cache_root / 'wip-slots'
    slots_dir.mkdir(parents=True, exist_ok=True)
    rec: dict = {'wip_instance': instance, 'slot': slot}
    if item_id is not None:
        rec['item_id'] = item_id
    if owner is not None:
        rec['owner'] = owner
    if superseded_by is not None:
        rec['superseded_by'] = superseded_by
    if branch is not None:
        rec['branch'] = branch
    if workdir is not None:
        rec['workdir'] = workdir
    if task is not None:
        rec['task'] = task
    path = slots_dir / f'{slot}.json'
    path.write_text(json.dumps(rec, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.utime(path, (age, age), follow_symlinks=False)
    return path


def _run_raptor_gc(cluster: dict, fake_dk: Path, *, apply: bool = False, **options) -> tuple[int, dict, dict]:
    raptor_cache = cluster['raptor_cache']
    ec, rep = mh.run_multihost_gc(
        **options,
        cache_root=raptor_cache,
        config_path=cluster['config'],
        hosts_spec='raptor',
        allow_busy=True,
        apply=apply,
        actor='agy',
        now_utc=FIXED_NOW,
        local_runner=lambda p: agent.run_host_agent({**p, 'docker_bin': str(fake_dk)}),
        pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    return ec, rep, rep['hosts'][0]


def _init_git_repo_for_checkouts(tmp_path: Path) -> tuple[Path, str, str]:
    repo = tmp_path / 'upstream-repo'
    repo.mkdir(parents=True, exist_ok=True)
    env = {**minimal_env(), 'GIT_TERMINAL_PROMPT': '0'}
    for cmd in (
        ['git', '-C', str(repo), 'init', '-b', 'main'],
        ['git', '-C', str(repo), 'config', 'user.email', 'test@example.com'],
        ['git', '-C', str(repo), 'config', 'user.name', 'Test'],
    ):
        subprocess.run(cmd, check=True, capture_output=True, env=env)
    (repo / '.gitignore').write_text('results/\n*.ignored\n', encoding='utf-8')
    (repo / 'src.txt').write_text('v1\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True, capture_output=True, env=env)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'c1'], check=True, capture_output=True, env=env)
    sha1 = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, env=env).strip()
    (repo / 'src.txt').write_text('v2\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(repo), 'add', 'src.txt'], check=True, capture_output=True, env=env)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'c2'], check=True, capture_output=True, env=env)
    sha2 = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, env=env).strip()
    return repo, sha1, sha2


@pytest.mark.parametrize('reviewed', [False, True])
def test_superseded_wip_slot_closed_and_12h_quiet_simple_rule(cluster, monkeypatch, reviewed):
    """Review #3045 Finding 2 + Simple Rule:
    - Closed item superseded slot (<24h) -> reclaimed cleanly & reported in --plan.
    - Open item superseded slot with job ended 2h ago (frozen comparison arm, even >24h old!) -> KEPT.
    - Open item superseded slot with 0 live jobs and last job ended 14h ago (>12h) -> reclaimed cleanly.
    - Shared builds/wip/slots/<slot> string superseded_by on closed item -> reclaimed; no item_id -> KEPT."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    rev_old, rev_new = '1' * 40, '2' * 40
    age_2h = NOW_TS - 2 * 3600
    t_2h_ago = (FIXED_NOW - dt.timedelta(hours=2)).strftime('%Y-%m-%dT%H:%M:%SZ')
    t_14h_ago = (FIXED_NOW - dt.timedelta(hours=14)).strftime('%Y-%m-%dT%H:%M:%SZ')

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, branch, owner_peer) VALUES (?, ?, ?, ?, ?)',
        [
            (831, 'Closed item', 'done', 'work/agy/closed-831', 'agy'),
            (832, 'Open recent comparison', 'in_progress', 'work/agy/open-recent-832', 'agy'),
            (833, 'Open quiet >12h', 'review', 'work/agy/open-quiet-833', 'agy'),
        ],
    )
    conn.execute("INSERT INTO reviews (id, status, branch) VALUES (901, 'pending', 'work/agy/open-quiet-833')")
    conn.executemany(
        'INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status, finished_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (101, 'closed-build', 'u-101.service', 'raptor', 'agy', 831, '/tmp', '[]', 'echo ok', 'succeeded', t_2h_ago),
            (102, 'recent-build', 'u-102.service', 'raptor', 'agy', 832, '/tmp', '[]', 'echo ok', 'succeeded', t_2h_ago),
            (103, 'quiet-build', 'u-103.service', 'raptor', 'agy', 833, '/tmp', '[]', 'echo ok', 'succeeded', t_14h_ago),
        ],
    )
    conn.commit()
    conn.close()

    # 1. Closed item #831 (fresh 2h old) -> eligible!
    _make_sealed_wip_slot(root, 'c831old', 's831-old', revision=rev_old, age=age_2h)
    _make_sealed_wip_slot(root, 'c831new', 's831-new', revision=rev_new, age=age_2h)
    _write_wip_slot_reg(
        root, 'c831old', 's831-old', item_id=831, owner='agy', age=age_2h,
        superseded_by={'wip_instance': 'c831new', 'slot': 's831-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'c831new', 's831-new', item_id=831, owner='agy', age=age_2h)

    # 2. Open item #832 whose last job ended 2h ago (even with old 72h baseline arm!) -> KEPT!
    _make_sealed_wip_slot(root, 'o832old', 's832-old', revision=rev_old, age=OLD_TS)
    _make_sealed_wip_slot(root, 'o832new', 's832-new', revision=rev_new, age=age_2h)
    _write_wip_slot_reg(
        root, 'o832old', 's832-old', item_id=832, owner='agy', age=OLD_TS,
        superseded_by={'wip_instance': 'o832new', 'slot': 's832-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'o832new', 's832-new', item_id=832, owner='agy', age=age_2h)

    # 3. Open item #833 quiet 14h (>12h, zero live jobs, even with open review on branch) -> eligible!
    age_14h = NOW_TS - 14 * 3600
    _make_sealed_wip_slot(root, 'q833old', 's833-old', revision=rev_old, age=age_14h)
    _make_sealed_wip_slot(root, 'q833new', 's833-new', revision=rev_new, age=age_14h)
    _write_wip_slot_reg(
        root, 'q833old', 's833-old', item_id=833, owner='agy', branch='work/agy/open-quiet-833', age=age_14h,
        superseded_by={'wip_instance': 'q833new', 'slot': 's833-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'q833new', 's833-new', item_id=833, owner='agy', age=age_14h)

    # 4. Shared builds/wip/slots/<slot> string superseded_by on closed item #831 -> eligible; no item_id -> KEPT!
    _make_sealed_wip_slot(root, '', 'shared-old', revision=rev_old, age=age_2h)
    _make_sealed_wip_slot(root, '', 'shared-new', revision=rev_new, age=age_2h)
    _write_wip_slot_reg(root, '', 'shared-old', item_id=831, owner='agy', superseded_by='shared-new', age=age_2h)
    _write_wip_slot_reg(root, '', 'shared-new', item_id=831, owner='agy', age=age_2h)
    _make_sealed_wip_slot(root, 'noitemold', 's-noitem', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'noitemold', 's-noitem', superseded_by={'wip_instance': 'c831new', 'slot': 's831-new'}, age=age_2h)

    nest = cluster['tmp'] / 'nest/build-cache/wip'
    target = nest / 'c831old/s831-old'
    target.mkdir(parents=True)
    (target / 'fp.tar.zst').touch()
    lock = root / 'builds/.cuteafd-coordinator-wip-c831old.lock'
    lock.touch()
    os.utime(lock, (OLD_TS, OLD_TS))
    monkeypatch.setattr(agent, '_NEST_WIP', nest)
    monkeypatch.setattr(agent, '_nest_wip_authority', lambda path: path == root)
    ismount = os.path.ismount
    monkeypatch.setattr(agent.os.path, 'ismount', lambda p: p == nest.parent.parent or ismount(p))
    run = subprocess.run

    def fake_nest(cmd, *args, **kwargs):
        if isinstance(cmd, list) and cmd[0] == 'nest':
            assert reviewed and cmd == ['nest', 'rm', '-r', str(target)]
            assert not (root / 'builds/wip-c831old').exists()
            (target / 'fp.tar.zst').unlink()
            target.rmdir()
            return subprocess.CompletedProcess(cmd, 0)
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(agent.subprocess, 'run', fake_nest)
    plan_file = cluster['tmp'] / 'plan.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_1', cluster['tmp'] / 'dk_834_1.json', [])
    ec_p, rep_p, h_p = _run_raptor_gc(cluster, fake_dk, apply=False, plan_out=plan_file)
    assert target.is_dir()
    assert str(target) in mh.format_human_report(rep_p)
    assert ec_p == 0, rep_p
    cands = {c.get('rel'): c for c in h_p['candidates']}
    kept = {k['rel']: k['reasons'] for k in h_p['kept']}
    assert 'builds/wip-c831old' in cands and 'superseded_by=c831new:s831-new, item=831 closed' == cands['builds/wip-c831old']['reason']
    assert 'builds/wip-q833old' in cands and 'superseded_by=q833new:s833-new, item=833 idle>=12h' == cands['builds/wip-q833old']['reason']
    assert 'builds/wip/slots/shared-old' in cands and 'superseded_by=shared-new, item=831 closed' == cands['builds/wip/slots/shared-old']['reason']
    assert 'builds/wip-o832old' not in cands
    assert any('protected: item job ended <12h ago' in r for r in kept['builds/wip-o832old'])
    assert 'builds/wip-noitemold' not in cands
    assert any('protected: no item_id' in r for r in kept['builds/wip-noitemold'])
    human = mh.format_human_report(rep_p)
    assert 'superseded_by=c831new:s831-new, item=831 closed' in human
    assert 'protected: item job ended <12h ago' in human

    ec_a, rep_a, h_a = _run_raptor_gc(cluster, fake_dk, apply=True, plan_in=plan_file if reviewed else None)
    assert target.exists() != reviewed, rep_a
    if reviewed:
        audit = [json.loads(row) for row in (root / agent.AUDIT_LOG_FILE).read_text().splitlines()]
        assert [row['event'] for row in audit if row.get('target') == str(target)] == [
            'gc.delete_intent', 'gc.delete_result', 'gc.remove',
        ]
        assert any(row['target'] == str(target) for row in h_a['removed'])
    assert ec_a == 0, rep_a
    assert not (root / 'builds/wip-c831old').exists()
    assert not (root / 'builds/wip-q833old').exists()
    assert not (root / 'builds/wip/slots/shared-old').exists()
    assert (root / 'builds/wip-c831new').exists()
    assert (root / 'builds/wip-q833new').exists()
    assert (root / 'builds/wip/slots/shared-new').exists()
    assert (root / 'builds/wip-o832old').exists()
    assert (root / 'builds/wip-noitemold').exists()


def test_superseded_wip_slot_protected_when_same_item_job_reads_arms_json_or_env(cluster):
    """Review #3045 Finding 1: running or queued job (or active resource ticket) of the same item reading
    slot names indirectly from arms.json or arms.env MUST keep the superseded slot."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    rev_old, rev_new = '3' * 40, '4' * 40
    age_2h = NOW_TS - 2 * 3600
    kit = cluster['raptor_cache'].parent / 'work/data/2026/12/15/kit-834'
    kit.mkdir(parents=True, exist_ok=True)
    (kit / 'arms.json').write_text(json.dumps({'old': 'j841old:s841-old', 'new': 'j841new:s841-new'}), encoding='utf-8')
    (kit / 'driver.py').write_text("import json, pathlib\ncfg = json.loads(pathlib.Path('arms.json').read_text())\nprint(cfg)\n", encoding='utf-8')
    (kit / 'arms.env').write_text('OLD_ARM=j842old:s842-old\n', encoding='utf-8')
    (kit / 'run.sh').write_text('#!/usr/bin/env bash\nsource arms.env\necho "$OLD_ARM"\n', encoding='utf-8')

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (841, 'JSON driver running', 'done', 'agy'),
            (842, 'Env script queued', 'in_progress', 'agy'),
            (843, 'Active ticket on item', 'done', 'agy'),
        ],
    )
    conn.executemany(
        'INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status, finished_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (201, 'json-run', 'u-201.service', 'raptor', 'agy', 841, str(kit), '[]', 'python3 driver.py', 'running', None),
            (202, 'env-q', 'u-202.service', 'raptor', 'agy', 842, str(kit), '[]', 'bash run.sh', 'queued', None),
            (203, 'done-job', 'u-203.service', 'raptor', 'agy', 843, '/tmp', '[]', 'echo done', 'succeeded', (FIXED_NOW - dt.timedelta(hours=15)).strftime('%Y-%m-%dT%H:%M:%SZ')),
        ],
    )
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, command, job_id) "
        "VALUES (501, '[\"gpu0\"]', 0, 'queued', 'agy', 'python3 driver.py', 203)"
    )
    conn.commit()
    conn.close()

    for iid, old_i, new_i, old_s, new_s in (
        (841, 'j841old', 'j841new', 's841-old', 's841-new'),
        (842, 'j842old', 'j842new', 's842-old', 's842-new'),
        (843, 'j843old', 'j843new', 's843-old', 's843-new'),
    ):
        _make_sealed_wip_slot(root, old_i, old_s, revision=rev_old, age=age_2h)
        _make_sealed_wip_slot(root, new_i, new_s, revision=rev_new, age=age_2h)
        _write_wip_slot_reg(
            root, old_i, old_s, item_id=iid, owner='agy', age=age_2h,
            superseded_by={'wip_instance': new_i, 'slot': new_s, 'revision': rev_new},
        )
        _write_wip_slot_reg(root, new_i, new_s, item_id=iid, owner='agy', age=age_2h)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_2', cluster['tmp'] / 'dk_834_2.json', [])
    ec, rep, h = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec == 0, rep
    kept = {k['rel']: k['reasons'] for k in h['kept']}
    for inst in ('j841old', 'j842old', 'j843old'):
        assert (root / f'builds/wip-{inst}').exists()
        assert any('protected: item has live job' in r for r in kept[f'builds/wip-{inst}'])


def test_superseded_wip_slot_protected_by_peer_itemless_live_job_and_unknown_owner(cluster):
    """Review #3045 Finding 1 Gap Note: while ANY live/queued itemless job of the same peer is active,
    keep ALL superseded slots of that peer; fail closed if owner or job peer is unknown."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    rev_old, rev_new = '5' * 40, '6' * 40
    age_2h = NOW_TS - 2 * 3600

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (851, 'Agy closed', 'done', 'agy'),
            (852, 'Codex closed', 'done', 'codex'),
            (853, 'Unknown owner closed', 'done', None),
        ],
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (301, 'agy-itemless', 'u-301.service', 'raptor', 'agy', NULL, '/tmp', '[]', 'python3 run.py', 'queued')"
    )
    conn.commit()
    conn.close()

    for iid, owner, old_i, new_i in (
        (851, 'agy', 'p851old', 'p851new'),
        (852, 'codex', 'p852old', 'p852new'),
        (853, None, 'p853old', 'p853new'),
    ):
        _make_sealed_wip_slot(root, old_i, f's{iid}-old', revision=rev_old, age=age_2h)
        _make_sealed_wip_slot(root, new_i, f's{iid}-new', revision=rev_new, age=age_2h)
        _write_wip_slot_reg(
            root, old_i, f's{iid}-old', item_id=iid, owner=owner, age=age_2h,
            superseded_by={'wip_instance': new_i, 'slot': f's{iid}-new', 'revision': rev_new},
        )
        _write_wip_slot_reg(root, new_i, f's{iid}-new', item_id=iid, owner=owner, age=age_2h)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_3', cluster['tmp'] / 'dk_834_3.json', [])
    ec_p, _, h_p = _run_raptor_gc(cluster, fake_dk, apply=False)
    assert ec_p == 0
    cands = {c['rel'] for c in h_p['candidates']}
    kept = {k['rel']: k['reasons'] for k in h_p['kept']}
    assert 'builds/wip-p851old' not in cands
    assert any('protected: peer has live itemless job (agy)' in r for r in kept['builds/wip-p851old'])
    assert 'builds/wip-p853old' not in cands
    assert any('protected: peer has live itemless job (owner unknown)' in r for r in kept['builds/wip-p853old'])
    # Different peer (`codex`) with known owner is NOT blocked by `agy`'s itemless job:
    assert 'builds/wip-p852old' in cands

    # Now add a live itemless job with unknown peer_id=NULL -> fails closed for ALL peers including codex!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (302, 'anon-itemless', 'u-302.service', 'raptor', NULL, NULL, '/tmp', '[]', 'python3 run.py', 'running')"
    )
    conn.commit()
    conn.close()
    ec_p2, _, h_p2 = _run_raptor_gc(cluster, fake_dk, apply=False)
    assert ec_p2 == 0
    assert 'builds/wip-p852old' not in {c['rel'] for c in h_p2['candidates']}
    kept2 = {k['rel']: k['reasons'] for k in h_p2['kept']}
    assert any('protected: peer has live itemless job (unknown peer)' in r for r in kept2['builds/wip-p852old'])


def test_clone_base_slot_protected_via_meta_cloned_from(cluster):
    """Review #3045 Finding 5: NEVER delete a slot named in another surviving slot's META.json['cloned_from']
    (both bare `<slot>` and `<inst>:<slot>` forms), even if superseded, item closed, and >24h old."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    rev_old, rev_new = '7' * 40, '8' * 40

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, owner_peer) VALUES (861, 'Closed clone base', 'done', 'agy')")
    conn.commit()
    conn.close()

    # Case A: wip_root whose slot is named by bare `cloned_from: base-s1` in another surviving root.
    _make_sealed_wip_slot(root, 'base861', 'base-s1', revision=rev_old, age=OLD_TS)
    _make_sealed_wip_slot(root, 'succ861', 'succ-s1', revision=rev_new, age=FRESH_TS)
    _make_sealed_wip_slot(root, 'clone861', 'clone-s1', revision=rev_old, age=FRESH_TS, cloned_from='base-s1')
    _write_wip_slot_reg(
        root, 'base861', 'base-s1', item_id=861, owner='agy', age=OLD_TS,
        superseded_by={'wip_instance': 'succ861', 'slot': 'succ-s1', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'succ861', 'succ-s1', item_id=861, owner='agy', age=FRESH_TS)
    _write_wip_slot_reg(root, 'clone861', 'clone-s1', item_id=861, owner='agy', age=FRESH_TS)

    # Case B: shared builds/wip/slots/base-shared named by `cloned_from: :base-shared` (and same-root bare name).
    _make_sealed_wip_slot(root, '', 'base-shared', revision=rev_old, age=OLD_TS)
    _make_sealed_wip_slot(root, '', 'succ-shared', revision=rev_new, age=FRESH_TS)
    _make_sealed_wip_slot(root, 'cross861', 'cross-clone', revision=rev_old, age=FRESH_TS, cloned_from=':base-shared')
    _write_wip_slot_reg(root, '', 'base-shared', item_id=861, owner='agy', superseded_by='succ-shared', age=OLD_TS)
    _write_wip_slot_reg(root, '', 'succ-shared', item_id=861, owner='agy', age=FRESH_TS)
    _write_wip_slot_reg(root, 'cross861', 'cross-clone', item_id=861, owner='agy', age=FRESH_TS)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_4', cluster['tmp'] / 'dk_834_4.json', [])
    ec, rep, h = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec == 0, rep
    kept = {k['rel']: k['reasons'] for k in h['kept']}
    assert (root / 'builds/wip-base861').exists()
    assert (root / 'builds/wip/slots/base-shared').exists()
    assert any('protected: clone base (cloned_from:' in r for r in kept['builds/wip-base861'])
    assert any('protected: clone base (cloned_from:' in r for r in kept['builds/wip/slots/base-shared'])


def test_superseded_wip_slot_missing_or_unsealed_successor_kept(cluster):
    """Missing, unsealed, bad-fingerprint, role-incomplete, or revision-mismatched successor -> KEPT."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    rev_old, rev_new, rev_wrong = '9' * 40, 'a' * 40, 'b' * 40
    age_2h = NOW_TS - 2 * 3600

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, owner_peer) VALUES (871, 'Closed bad succ', 'done', 'agy')")
    conn.commit()
    conn.close()

    # 1. Missing successor
    _make_sealed_wip_slot(root, 'miss871', 's-miss', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'miss871', 's-miss', item_id=871, owner='agy', age=age_2h,
                        superseded_by={'wip_instance': 'absent871', 'slot': 's-absent', 'revision': rev_new})
    # 2. Bad FINGERPRINT
    _make_sealed_wip_slot(root, 'fp871', 's-fp', revision=rev_old, age=age_2h)
    _make_sealed_wip_slot(root, 'fp871new', 's-fp-new', revision=rev_new, age=age_2h, corrupt_fingerprint=True)
    _write_wip_slot_reg(root, 'fp871', 's-fp', item_id=871, owner='agy', age=age_2h,
                        superseded_by={'wip_instance': 'fp871new', 'slot': 's-fp-new', 'revision': rev_new})
    # 3. Missing required role (old has coordinator + spark-expert, new only has coordinator)
    _make_sealed_wip_slot(root, 'role871', 's-role', revision=rev_old, roles=('coordinator', 'spark-expert'), age=age_2h)
    _make_sealed_wip_slot(root, 'role871new', 's-role-new', revision=rev_new, roles=('coordinator',), age=age_2h)
    _write_wip_slot_reg(root, 'role871', 's-role', item_id=871, owner='agy', age=age_2h,
                        superseded_by={'wip_instance': 'role871new', 'slot': 's-role-new', 'revision': rev_new})
    # 4. Revision mismatch
    _make_sealed_wip_slot(root, 'rev871', 's-rev', revision=rev_old, age=age_2h)
    _make_sealed_wip_slot(root, 'rev871new', 's-rev-new', revision=rev_wrong, age=age_2h)
    _write_wip_slot_reg(root, 'rev871', 's-rev', item_id=871, owner='agy', age=age_2h,
                        superseded_by={'wip_instance': 'rev871new', 'slot': 's-rev-new', 'revision': rev_new})

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_5', cluster['tmp'] / 'dk_834_5.json', [])
    ec, rep, h = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec == 0, rep
    kept = {k['rel']: k['reasons'] for k in h['kept']}
    for inst, expected_frag in (
        ('miss871', 'protected: successor unsealed (missing)'),
        ('fp871', 'protected: successor unsealed (fingerprint_mismatch:coordinator)'),
        ('role871', 'protected: successor unsealed (missing_role:spark-expert)'),
        ('rev871', 'protected: successor unsealed (revision_mismatch:coordinator)'),
    ):
        assert (root / f'builds/wip-{inst}').exists()
        assert any(expected_frag in r for r in kept[f'builds/wip-{inst}']), kept[f'builds/wip-{inst}']


def test_commit_scoped_source_checkout_multihost_simple_rule_git_safety_and_prune(cluster):
    """Review #3045 Finding 3 + Nit 1 + Simple Rule for commit-scoped builds/<task>/source-<arm>-<12-hex>:
    - Legacy source-<arm> -> untouched.
    - Orphan detached HEAD commit not reachable from any ref -> KEPT (Finding 3).
    - HEAD does not match folder <12-hex> -> KEPT (Finding 3).
    - Git-ignored results/ folder inside checkout -> KEPT (Nit 1).
    - Open item with job ended 2h ago -> KEPT.
    - Clean, ref-reachable, <12-hex>-matching linked worktree on closed item (and 12h-quiet open item)
      -> reclaimed cleanly AND `git worktree prune` removes stale worktree admin entry."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    repo, sha1, sha2 = _init_git_repo_for_checkouts(cluster['tmp'])
    env = {**minimal_env(), 'GIT_TERMINAL_PROMPT': '0'}
    t_2h_ago = (FIXED_NOW - dt.timedelta(hours=2)).strftime('%Y-%m-%dT%H:%M:%SZ')
    t_15h_ago = (FIXED_NOW - dt.timedelta(hours=15)).strftime('%Y-%m-%dT%H:%M:%SZ')

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (881, 'Closed checkout task', 'done', 'agy'),
            (882, 'Open recent checkout task', 'in_progress', 'agy'),
            (883, 'Open quiet checkout task', 'in_progress', 'agy'),
        ],
    )
    task_closed = root / 'builds/task-closed-881'
    task_recent = root / 'builds/task-recent-882'
    task_quiet = root / 'builds/task-quiet-883'
    for td in (task_closed, task_recent, task_quiet):
        td.mkdir(parents=True, exist_ok=True)
        # Keep parent builds/<task> fresh (<24h) so only nested commit-scoped checkout logic evaluates children.
        _make_file(td / 'keep-parent.txt', age=FRESH_TS, content=b'keep')

    def _add_wt(parent: Path, name: str, rev: str) -> Path:
        dest = parent / name
        subprocess.run(['git', '-C', str(repo), 'worktree', 'add', '--detach', str(dest), rev], check=True, capture_output=True, env=env)
        return dest

    # Legacy source-base (must NEVER be touched)
    wt_legacy = _add_wt(task_closed, 'source-base', sha1)
    # Clean, ref-reachable, sha1-matching checkout on closed item -> RECLAIMED!
    wt_clean_closed = _add_wt(task_closed, f'source-clean-{sha1[:12]}', sha1)
    # Checkout with git-ignored results/ folder -> KEPT (Nit 1)!
    wt_ignored = _add_wt(task_closed, f'source-ign-{sha1[:12]}', sha1)
    (wt_ignored / 'results').mkdir()
    (wt_ignored / 'results/card.json').write_text('{"tok_s": 42}\n', encoding='utf-8')
    # Checkout whose HEAD does NOT match folder <12-hex> -> KEPT (Finding 3)!
    wt_mismatch = _add_wt(task_closed, f'source-mis-{sha1[:12]}', sha2)
    # Checkout with commit reachable from NO ref (orphan commit on detached HEAD, even matching folder name!) -> KEPT (Finding 3)!
    wt_tmp_orphan = _add_wt(task_closed, 'source-tmp-orphan', sha1)
    (wt_tmp_orphan / 'src.txt').write_text('orphan-only\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(wt_tmp_orphan), 'add', 'src.txt'], check=True, capture_output=True, env=env)
    subprocess.run(['git', '-C', str(wt_tmp_orphan), 'commit', '-m', 'orphan'], check=True, capture_output=True, env=env)
    orphan_sha = subprocess.check_output(['git', '-C', str(wt_tmp_orphan), 'rev-parse', 'HEAD'], text=True, env=env).strip()
    wt_orphan = _add_wt(task_closed, f'source-orph-{orphan_sha[:12]}', orphan_sha)
    subprocess.run(['git', '-C', str(repo), 'worktree', 'remove', '--force', str(wt_tmp_orphan)], check=True, capture_output=True, env=env)

    # Open item with job ended 2h ago -> KEPT!
    wt_recent = _add_wt(task_recent, f'source-rec-{sha1[:12]}', sha1)
    # Open item quiet 15h (>12h job + >12h checkout mtime) -> RECLAIMED!
    wt_quiet = _add_wt(task_quiet, f'source-quiet-{sha2[:12]}', sha2)
    _backdate_tree(wt_quiet, age=NOW_TS - 15 * 3600)

    conn.executemany(
        'INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status, finished_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (401, 'closed-j', 'u-401.service', 'raptor', 'agy', 881, str(task_closed), '[]', 'echo ok', 'succeeded', t_2h_ago),
            (402, 'recent-j', 'u-402.service', 'raptor', 'agy', 882, str(task_recent), '[]', 'echo ok', 'succeeded', t_2h_ago),
            (403, 'quiet-j', 'u-403.service', 'raptor', 'agy', 883, str(task_quiet), '[]', 'echo ok', 'succeeded', t_15h_ago),
        ],
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_6', cluster['tmp'] / 'dk_834_6.json', [])
    ec_p, rep_p, h_p = _run_raptor_gc(cluster, fake_dk, apply=False)
    assert ec_p == 0, rep_p
    cands = {c['rel']: c for c in h_p['candidates']}
    kept = {k['rel']: k['reasons'] for k in h_p['kept']}

    rel_clean = f'builds/task-closed-881/source-clean-{sha1[:12]}'
    rel_quiet = f'builds/task-quiet-883/source-quiet-{sha2[:12]}'
    rel_ign = f'builds/task-closed-881/source-ign-{sha1[:12]}'
    rel_mis = f'builds/task-closed-881/source-mis-{sha1[:12]}'
    rel_orph = f'builds/task-closed-881/source-orph-{orphan_sha[:12]}'
    rel_rec = f'builds/task-recent-882/source-rec-{sha1[:12]}'

    assert rel_clean in cands and cands[rel_clean]['kind'] == 'source_checkout'
    assert rel_quiet in cands and cands[rel_quiet]['kind'] == 'source_checkout'
    assert 'builds/task-closed-881/source-base' not in cands
    assert rel_ign not in cands and any('untracked/ignored' in r for r in kept[rel_ign])
    assert rel_mis not in cands and any('does not match folder sha' in r for r in kept[rel_mis])
    assert rel_orph not in cands and any('not reachable from any ref' in r for r in kept[rel_orph])
    assert rel_rec not in cands and any('protected: item job ended <12h ago' in r for r in kept[rel_rec])

    ec_a, rep_a, _ = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec_a == 0, rep_a
    assert not wt_clean_closed.exists()
    assert not wt_quiet.exists()
    assert wt_legacy.exists()
    assert wt_ignored.exists()
    assert wt_mismatch.exists()
    assert wt_orphan.exists()
    assert wt_recent.exists()

    # Verify `git worktree prune` cleaned up the removed linked worktree admin entries!
    wt_list = subprocess.check_output(['git', '-C', str(repo), 'worktree', 'list', '--porcelain'], text=True, env=env)
    assert str(wt_clean_closed) not in wt_list
    assert str(wt_quiet) not in wt_list
    assert str(wt_orphan) in wt_list


def test_superseded_protections_unregistered_sibling_locks_containers_pins_and_incomplete_scan(cluster):
    """Review #3045 Q7 + Prompt #7: unregistered sibling slots, active containers, held .build.lock,
    held .wip-cards.lock, evidence pins, and incomplete active script scans on wip_slot MUST all keep targets."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    rev_old, rev_new = 'c' * 40, 'd' * 40
    age_2h = NOW_TS - 2 * 3600

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [(891, 'Closed prot', 'done', 'agy'), (892, 'Closed incomplete scan', 'done', 'agy')],
    )
    conn.commit()
    conn.close()

    _make_sealed_wip_slot(root, 'succ891', 's891-new', revision=rev_new, age=age_2h)
    _write_wip_slot_reg(root, 'succ891', 's891-new', item_id=891, owner='agy', age=age_2h)
    sb = {'wip_instance': 'succ891', 'slot': 's891-new', 'revision': rev_new}

    # 1. Unregistered sibling slot inside builds/wip-unreg891/slots/
    _make_sealed_wip_slot(root, 'unreg891', 's-reg', revision=rev_old, age=age_2h)
    _make_sealed_wip_slot(root, 'unreg891', 's-unreg-sibling', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'unreg891', 's-reg', item_id=891, owner='agy', superseded_by=sb, age=age_2h)

    # 2. Active (non-idle) container mounting builds/wip-cont891
    _make_sealed_wip_slot(root, 'cont891', 's-cont', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'cont891', 's-cont', item_id=891, owner='agy', superseded_by=sb, age=age_2h)
    cid = 'e' * 64
    c_busy = _container_obj(
        cid, 'cuteafd-coordinator-wip-cont891',
        running=True, created='2026-12-10T10:00:00Z', started='2026-12-10T10:00:00Z',
        wip_mount=root / 'builds/wip-cont891', wip_instance='cont891', cmd=['sleep', 'infinity'],
    )

    # 3. Held .build.lock on builds/wip-lock891
    _make_sealed_wip_slot(root, 'lock891', 's-lock', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'lock891', 's-lock', item_id=891, owner='agy', superseded_by=sb, age=age_2h)
    build_lock_path = root / 'builds/wip-lock891/.build.lock'
    build_lock_fh = open(build_lock_path, 'a+', encoding='utf-8')
    fcntl.flock(build_lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # 4. Held builds/task-wc891/.wip-cards.lock naming wip-wclock891 in arms
    _make_sealed_wip_slot(root, 'wclock891', 's-wclock', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'wclock891', 's-wclock', item_id=891, owner='agy', superseded_by=sb, age=age_2h)
    wc_task = root / 'builds/task-wc891'
    wc_task.mkdir(parents=True, exist_ok=True)
    wc_lock_path = wc_task / '.wip-cards.lock'
    wc_lock_fh = open(wc_lock_path, 'w+', encoding='utf-8')
    wc_lock_fh.write(json.dumps({
        'pid': os.getpid(), 'task': 'task-wc891',
        'arms': {'base': {'wip_instance': 'wclock891', 'slot': 's-wclock'}},
    }))
    wc_lock_fh.flush()
    fcntl.flock(wc_lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)

    # 5. Evidence pin on builds/wip-pin891
    _make_sealed_wip_slot(root, 'pin891', 's-pin', revision=rev_old, age=age_2h)
    _write_wip_slot_reg(root, 'pin891', 's-pin', item_id=891, owner='agy', superseded_by=sb, age=age_2h)
    (root / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [{
            'path': 'builds/wip-pin891', 'owner': 'agy', 'expires': '2027-01-10', 'reason': 'keep baseline arm',
        }],
    }), encoding='utf-8')

    # 6. Incomplete script scan (> _JOB_SCRIPT_MAX_BYTES) for item #892 on shared wip_slot builds/wip/slots/slot-scan892
    _make_sealed_wip_slot(root, '', 'slot-scan892', revision=rev_old, age=age_2h)
    _make_sealed_wip_slot(root, '', 'slot-scan892-new', revision=rev_new, age=age_2h)
    _write_wip_slot_reg(root, '', 'slot-scan892', item_id=892, owner='agy', superseded_by='slot-scan892-new', age=age_2h)
    _write_wip_slot_reg(root, '', 'slot-scan892-new', item_id=892, owner='agy', age=age_2h)
    scripts_dir = root.parent / 'work/data/2026/12/15/oversized-892'
    scripts_dir.mkdir(parents=True, exist_ok=True)
    big_sh = scripts_dir / 'big-892.sh'
    big_sh.write_text('#!/usr/bin/env bash\n' + ('# pad\n' * ((mh._JOB_SCRIPT_MAX_BYTES // 6) + 200)), encoding='utf-8')
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status) "
        "VALUES (501, 'big-892', 'u-501.service', 'raptor', 'claude', 892, ?, '[]', ?, 'running')",
        (str(scripts_dir), f'bash {big_sh}'),
    )
    conn.commit()
    conn.close()

    try:
        fake_dk = _make_fake_docker(
            cluster['tmp'] / 'dk_834_7', cluster['tmp'] / 'dk_834_7.json', [c_busy],
            top_map={cid: [0, 'PID PPID COMMAND ARGS\n10 1 sleep sleep infinity\n20 10 python3 serve.py\n']},
        )
        ec, rep, h = _run_raptor_gc(cluster, fake_dk, apply=True)
        assert ec == 0, rep
        kept = {k.get('rel') or k['target']: k['reasons'] for k in h['kept']}
        assert (root / 'builds/wip-unreg891/slots/s-unreg-sibling').exists()
        assert any('protected: unregistered sibling slot (s-unreg-sibling)' in r for r in kept['builds/wip-unreg891'])
        assert (root / 'builds/wip-cont891').exists()
        assert any('mounted_by_container' in r for r in kept['builds/wip-cont891'])
        assert (root / 'builds/wip-lock891').exists()
        assert any('locked by active wip build' in r for r in kept['builds/wip-lock891'])
        assert (root / 'builds/wip-wclock891').exists()
        assert any('active_wip_cards_lock:task-wc891' in r for r in kept['builds/wip-wclock891'])
        assert (root / 'builds/wip-pin891').exists()
        assert any('evidence_pin' in r for r in kept['builds/wip-pin891'])
        assert (root / 'builds/wip/slots/slot-scan892').exists()
        assert any('wip_liveness_incomplete' in r for r in kept['builds/wip/slots/slot-scan892'])
    finally:
        build_lock_fh.close()
        wc_lock_fh.close()


def test_open_item_12h_local_mtime_guard_and_829_lifecycle_roundtrip(cluster):
    """Open-item <12h local-activity guard (0 DB jobs or >12h old DB job) + real #829 lifecycle round-trip:
    - Open item with 0 jobs + successor sealed 1h ago (even when old slot is >24h old!) -> KEPT.
    - Open item with 0 jobs + successor sealed 14h ago + old slot modified 1h ago -> KEPT.
    - Open item with 0 jobs + fresh commit-scoped source checkout modified 1h ago -> KEPT.
    - Open item with 0 jobs + old slot, successor, and source checkout all aged 14h -> RECLAIMED.
    - Closed item (`done`) with 1h-old successor, 1h-old slot, and 1h-old checkout -> RECLAIMED immediately (0h wait).
    - Real `wip_slot_lifecycle.mark_superseded_slots` + `record_slot_owner(from_slot=...)` round-trip locks
      #829 <-> #834 `superseded_by` and `cloned_from` schema compatibility."""
    import wip_slot_lifecycle as wsl

    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    builds = root / 'builds'
    repo, sha1, sha2 = _init_git_repo_for_checkouts(cluster['tmp'])
    env = {**minimal_env(), 'GIT_TERMINAL_PROMPT': '0'}
    age_1h = NOW_TS - 1 * 3600
    age_14h = NOW_TS - 14 * 3600
    t_15h_ago = (FIXED_NOW - dt.timedelta(hours=15)).strftime('%Y-%m-%dT%H:%M:%SZ')
    rev_old, rev_new = '1' * 40, '2' * 40

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (911, 'Open zero jobs local build', 'in_progress', 'agy'),
            (912, 'Open old db job fresh succ', 'in_progress', 'agy'),
            (913, 'Closed immediate reclaim', 'done', 'agy'),
            (914, 'Closed 829 roundtrip', 'done', 'agy'),
        ],
    )
    # Item 911 has ZERO jobs in DB; item 912 has only a >12h old finished job.
    conn.execute(
        'INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status, finished_at) '
        "VALUES (601, 'old-912', 'u-601.service', 'raptor', 'agy', 912, '/tmp', '[]', 'echo ok', 'succeeded', ?)",
        (t_15h_ago,),
    )
    conn.commit()
    conn.close()

    # 1. Open item #911 (0 DB jobs): old slot >24h old, successor sealed 1h ago -> KEPT!
    _make_sealed_wip_slot(root, 'm911old', 's911-old', revision=rev_old, age=OLD_TS)
    _make_sealed_wip_slot(root, 'm911new', 's911-new', revision=rev_new, age=age_1h)
    _write_wip_slot_reg(
        root, 'm911old', 's911-old', item_id=911, owner='agy', age=OLD_TS,
        superseded_by={'wip_instance': 'm911new', 'slot': 's911-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'm911new', 's911-new', item_id=911, owner='agy', age=age_1h)

    # 2. Open item #912 (last DB job 15h ago): successor sealed 14h ago, old slot modified 1h ago -> KEPT!
    _make_sealed_wip_slot(root, 'm912old', 's912-old', revision=rev_old, age=age_1h)
    _make_sealed_wip_slot(root, 'm912new', 's912-new', revision=rev_new, age=age_14h)
    _write_wip_slot_reg(
        root, 'm912old', 's912-old', item_id=912, owner='agy', age=age_1h,
        superseded_by={'wip_instance': 'm912new', 'slot': 's912-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'm912new', 's912-new', item_id=912, owner='agy', age=age_14h)

    # 3. Open item #911 (0 DB jobs): old slot AND successor both aged 14h -> RECLAIMED!
    _make_sealed_wip_slot(root, 'm911aged', 's911-aged', revision=rev_old, age=age_14h)
    _make_sealed_wip_slot(root, 'm911agednew', 's911-aged-new', revision=rev_new, age=age_14h)
    _write_wip_slot_reg(
        root, 'm911aged', 's911-aged', item_id=911, owner='agy', age=age_14h,
        superseded_by={'wip_instance': 'm911agednew', 'slot': 's911-aged-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'm911agednew', 's911-aged-new', item_id=911, owner='agy', age=age_14h)

    # 4. Closed item #913: 1h-old old slot + 1h-old successor -> RECLAIMED immediately (0h wait)!
    _make_sealed_wip_slot(root, 'm913old', 's913-old', revision=rev_old, age=age_1h)
    _make_sealed_wip_slot(root, 'm913new', 's913-new', revision=rev_new, age=age_1h)
    _write_wip_slot_reg(
        root, 'm913old', 's913-old', item_id=913, owner='agy', age=age_1h,
        superseded_by={'wip_instance': 'm913new', 'slot': 's913-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'm913new', 's913-new', item_id=913, owner='agy', age=age_1h)

    # 5. Commit-scoped source checkouts (attributed via task build JSON -> item_id, 0 DB jobs on 911/913):
    def _add_wt(parent: Path, name: str, rev: str, age: float) -> Path:
        dest = parent / name
        subprocess.run(['git', '-C', str(repo), 'worktree', 'add', '--detach', str(dest), rev], check=True, capture_output=True, env=env)
        _backdate_tree(dest, age=age)
        return dest

    task_911 = builds / 'task-911-local'
    task_913 = builds / 'task-913-closed'
    for td, inst_tag, slot_tag in (
        (task_911, 'm911agednew', 's911-aged-new'),
        (task_913, 'm913new', 's913-new'),
    ):
        td.mkdir(parents=True, exist_ok=True)
        _make_file(td / 'keep-parent.txt', age=FRESH_TS, content=b'keep')
        # Point build-other.json at a DIFFERENT arm so source checkouts are non-active build-json targets
        # while still attributing the task directory cleanly to item 911 / 913!
        _make_file(
            td / 'build-other.json', age=age_14h,
            content=json.dumps({'wip_instance': inst_tag, 'slot': slot_tag}).encode('utf-8'),
        )
    wt_911_fresh = _add_wt(task_911, f'source-fresh-{sha1[:12]}', sha1, age=age_1h)
    wt_911_aged = _add_wt(task_911, f'source-aged-{sha2[:12]}', sha2, age=age_14h)
    wt_913_fresh = _add_wt(task_913, f'source-closed-{sha1[:12]}', sha1, age=age_1h)

    # 6. Real #829 `wip_slot_lifecycle` round-trip (mark_superseded_slots + record_slot_owner(from_slot=...)):
    # (a) Closed item #914: old slot marked superseded via REAL `wsl.mark_superseded_slots` -> RECLAIMED!
    _make_sealed_wip_slot(root, 'rt914-aaaa1111', 's914-aaaa1111', revision=rev_old, age=age_1h)
    _make_sealed_wip_slot(root, 'rt914-bbbb2222', 's914-bbbb2222', revision=rev_new, age=age_1h)
    reg_rt_old = _write_wip_slot_reg(
        root, 'rt914-aaaa1111', 's914-aaaa1111', item_id=914, owner='agy', age=age_1h,
    )
    reg_rt_old_data = json.loads(reg_rt_old.read_text(encoding='utf-8'))
    reg_rt_old_data.update(requested_instance='rt914', requested_slot='s914', revision=rev_old)
    reg_rt_old.write_text(json.dumps(reg_rt_old_data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.utime(reg_rt_old, (age_1h, age_1h), follow_symlinks=False)
    _write_wip_slot_reg(root, 'rt914-bbbb2222', 's914-bbbb2222', item_id=914, owner='agy', age=age_1h)

    # (b) Closed item #914 clone base: superseded via REAL `wsl.mark_superseded_slots`, AND a surviving
    #     cloned slot records `cloned_from` ONLY via REAL `wsl.record_slot_owner(from_slot=...)` -> KEPT!
    _make_sealed_wip_slot(root, 'rtbase914-aaaa1111', 'sbase-aaaa1111', revision=rev_old, age=age_1h)
    _make_sealed_wip_slot(root, 'rtbase914-bbbb2222', 'sbase-bbbb2222', revision=rev_new, age=age_1h)
    _make_sealed_wip_slot(root, 'rtclone914', 'sclone-child', revision=rev_old, age=age_1h)
    reg_cb_old = _write_wip_slot_reg(
        root, 'rtbase914-aaaa1111', 'sbase-aaaa1111', item_id=914, owner='agy', age=age_1h,
    )
    reg_cb_data = json.loads(reg_cb_old.read_text(encoding='utf-8'))
    reg_cb_data.update(requested_instance='rtbase914', requested_slot='sbase', revision=rev_old)
    reg_cb_old.write_text(json.dumps(reg_cb_data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    os.utime(reg_cb_old, (age_1h, age_1h), follow_symlinks=False)
    _write_wip_slot_reg(root, 'rtbase914-bbbb2222', 'sbase-bbbb2222', item_id=914, owner='agy', age=age_1h)
    _write_wip_slot_reg(root, 'rtclone914', 'sclone-child', item_id=914, owner='agy', age=age_1h)

    wsl.record_slot_owner(
        builds / 'wip-rtclone914', instance='rtclone914', slot='sclone-child',
        from_slot='sbase-aaaa1111', revision=rev_old, owner='agy', item_id=914,
    )
    res_rt = wsl.mark_superseded_slots(
        builds, root, active_instance='rt914-bbbb2222', active_slot='s914-bbbb2222',
        requested_instance='rt914', requested_slot='s914',
        owner='agy', item_id=914, active_revision=rev_new,
    )
    assert any(r['instance'] == 'rt914-aaaa1111' and r['status'] == 'marked-superseded-gc-protected' for r in res_rt), res_rt
    res_cb = wsl.mark_superseded_slots(
        builds, root, active_instance='rtbase914-bbbb2222', active_slot='sbase-bbbb2222',
        requested_instance='rtbase914', requested_slot='sbase',
        owner='agy', item_id=914, active_revision=rev_new,
    )
    assert any(r['instance'] == 'rtbase914-aaaa1111' and r['status'] == 'marked-superseded-gc-protected' for r in res_cb), res_cb

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_834_8', cluster['tmp'] / 'dk_834_8.json', [])
    ec_p, rep_p, h_p = _run_raptor_gc(cluster, fake_dk, apply=False)
    assert ec_p == 0, rep_p
    cands = {c['rel']: c for c in h_p['candidates']}
    kept = {k['rel']: k['reasons'] for k in h_p['kept']}

    rel_911_fresh = f'builds/task-911-local/source-fresh-{sha1[:12]}'
    rel_911_aged = f'builds/task-911-local/source-aged-{sha2[:12]}'
    rel_913_fresh = f'builds/task-913-closed/source-closed-{sha1[:12]}'

    # Open items with <12h local activity MUST be KEPT:
    assert 'builds/wip-m911old' not in cands
    assert any('protected: successor sealed <12h ago' in r for r in kept['builds/wip-m911old']), kept['builds/wip-m911old']
    assert 'builds/wip-m912old' not in cands
    assert any('protected: slot modified <12h ago' in r for r in kept['builds/wip-m912old']), kept['builds/wip-m912old']
    assert rel_911_fresh not in cands
    assert any('protected: source checkout modified <12h ago' in r for r in kept[rel_911_fresh]), kept[rel_911_fresh]
    # Real #829 record_slot_owner(from_slot=...) clone base MUST be KEPT:
    assert 'builds/wip-rtbase914-aaaa1111' not in cands
    assert any('protected: clone base (cloned_from:' in r for r in kept['builds/wip-rtbase914-aaaa1111']), kept['builds/wip-rtbase914-aaaa1111']

    # Open >12h aged AND closed immediate (0h wait) AND real #829 non-clone-base MUST be RECLAIMABLE:
    assert 'builds/wip-m911aged' in cands
    assert rel_911_aged in cands
    assert 'builds/wip-m913old' in cands
    assert rel_913_fresh in cands
    assert 'builds/wip-rt914-aaaa1111' in cands

    ec_a, rep_a, _ = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec_a == 0, rep_a
    assert (builds / 'wip-m911old').exists()
    assert (builds / 'wip-m912old').exists()
    assert wt_911_fresh.exists()
    assert (builds / 'wip-rtbase914-aaaa1111').exists()
    assert not (builds / 'wip-m911aged').exists()
    assert not wt_911_aged.exists()
    assert not (builds / 'wip-m913old').exists()
    assert not wt_913_fresh.exists()
    assert not (builds / 'wip-rt914-aaaa1111').exists()
    assert (builds / 'wip-rt914-bbbb2222').exists()


def test_surviving_sibling_slot_apply_and_container_and_corrupt_meta_guards(cluster):
    """Review #3049 [IMPORTANT] 1 + §4 mutation guards:
    - Single wip-<inst> with TWO slots (s-old >24h superseded by surviving s-new):
      `apply` deletes ONLY `slots/s-old` while `wip-<inst>` root AND `slots/s-new` survive intact.
    - Open item with stopped/exited container active <12h ago mounting superseded root -> KEPT.
    - Corrupt/unreadable META.json on another surviving slot -> clone-base scan fails closed (KEPT)."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    builds = root / 'builds'
    age_1h = NOW_TS - 1 * 3600
    age_14h = NOW_TS - 14 * 3600
    rev_old, rev_new = '3' * 40, '4' * 40

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (920, 'Closed surviving sibling apply', 'done', 'agy'),
            (921, 'Open recent stopped container', 'in_progress', 'agy'),
            (922, 'Closed corrupt meta clone guard', 'done', 'agy'),
        ],
    )
    conn.commit()
    conn.close()

    # 1. Single wip-sib920 with s-old (>24h, superseded) and surviving s-new (1h old).
    _make_sealed_wip_slot(root, 'sib920', 's-old', revision=rev_old, age=OLD_TS)
    _make_sealed_wip_slot(root, 'sib920', 's-new', revision=rev_new, age=age_1h)
    _write_wip_slot_reg(
        root, 'sib920', 's-old', item_id=920, owner='agy', age=OLD_TS,
        superseded_by={'wip_instance': 'sib920', 'slot': 's-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'sib920', 's-new', item_id=920, owner='agy', age=age_1h)

    # 2. Open item #921 (0 DB jobs, old slot + successor aged 14h) with exited container active 1h ago -> KEPT!
    _make_sealed_wip_slot(root, 'cont921old', 's921-old', revision=rev_old, age=age_14h)
    _make_sealed_wip_slot(root, 'cont921new', 's921-new', revision=rev_new, age=age_14h)
    _write_wip_slot_reg(
        root, 'cont921old', 's921-old', item_id=921, owner='agy', age=age_14h,
        superseded_by={'wip_instance': 'cont921new', 'slot': 's921-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'cont921new', 's921-new', item_id=921, owner='agy', age=age_14h)
    t_1h_ago = (FIXED_NOW - dt.timedelta(hours=1)).strftime('%Y-%m-%dT%H:%M:%SZ')
    t_14h_ago = (FIXED_NOW - dt.timedelta(hours=14)).strftime('%Y-%m-%dT%H:%M:%SZ')
    c_recent = _container_obj(
        'c' * 64, 'cuteafd-coordinator-wip-cont921old',
        running=False, created=t_14h_ago, started=t_14h_ago, finished=t_1h_ago,
        wip_mount=builds / 'wip-cont921old', wip_instance='cont921old', cmd=['sleep', 'infinity'],
    )

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_3049_1', cluster['tmp'] / 'dk_3049_1.json', [c_recent])
    ec_p, rep_p, h_p = _run_raptor_gc(cluster, fake_dk, apply=False)
    assert ec_p == 0, rep_p
    cands = {c['rel']: c for c in h_p['candidates']}
    kept = {k.get('rel') or k['target']: k['reasons'] for k in h_p['kept']}
    assert 'builds/wip-sib920' not in cands
    assert any('protected: surviving sibling slot (s-new)' in r for r in kept['builds/wip-sib920']), kept['builds/wip-sib920']
    assert 'builds/wip-sib920/slots/s-old' in cands and cands['builds/wip-sib920/slots/s-old']['kind'] == 'wip_slot'
    assert 'builds/wip-cont921old' not in cands
    assert any('protected: container active <12h ago' in r for r in kept['cuteafd-coordinator-wip-cont921old']), kept['cuteafd-coordinator-wip-cont921old']

    ec_a, rep_a, _ = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec_a == 0, rep_a
    # Superseded sibling slot deleted; root AND surviving sibling slot remain intact!
    assert not (builds / 'wip-sib920/slots/s-old').exists()
    assert (builds / 'wip-sib920').is_dir()
    assert (builds / 'wip-sib920/slots/s-new/coordinator/FINGERPRINT').is_file()
    # Open item with container active <12h ago survives!
    assert (builds / 'wip-cont921old').is_dir()

    # 3. Unreadable/corrupt META.json on a surviving slot -> clone-base scan fails closed, protecting closed superseded slot!
    _make_sealed_wip_slot(root, 'cb922old', 's922-old', revision=rev_old, age=OLD_TS)
    _make_sealed_wip_slot(root, 'cb922new', 's922-new', revision=rev_new, age=age_1h)
    _write_wip_slot_reg(
        root, 'cb922old', 's922-old', item_id=922, owner='agy', age=OLD_TS,
        superseded_by={'wip_instance': 'cb922new', 'slot': 's922-new', 'revision': rev_new},
    )
    _write_wip_slot_reg(root, 'cb922new', 's922-new', item_id=922, owner='agy', age=age_1h)
    corrupt_meta = builds / 'wip-corrupt922/slots/s-bad/coordinator/META.json'
    corrupt_meta.parent.mkdir(parents=True, exist_ok=True)
    corrupt_meta.write_text('{not-valid-json\n', encoding='utf-8')

    fake_dk_empty = _make_fake_docker(cluster['tmp'] / 'dk_3049_2', cluster['tmp'] / 'dk_3049_2.json', [])
    ec_c, rep_c, h_c = _run_raptor_gc(cluster, fake_dk_empty, apply=True)
    assert ec_c == 0, rep_c
    kept_c = {k['rel']: k['reasons'] for k in h_c['kept']}
    assert (builds / 'wip-cb922old').is_dir()
    assert any('protected: clone base scan failed' in r for r in kept_c['builds/wip-cb922old']), kept_c['builds/wip-cb922old']


def test_commit_scoped_source_checkout_pycache_and_branch_lock_build_json_guards(cluster):
    """Review #3049 [NIT] 2 + §4 checkout mutation guards:
    - Git-ignored `__pycache__/*.py[co]` (both dir-ignored `__pycache__/` and file-ignored `*.pyc` inside
      `__pycache__/`) counts as clean and IS reclaimed; non-bytecode inside `__pycache__/`, stray `*.pyc`
      outside `__pycache__/`, and git-ignored `results/out.json` MUST be kept.
    - Checkout on a real git branch, locked linked worktree, and latest `build-<arm>.json` target on an
      open quiet item MUST all be kept."""
    _upgrade_db_for_834(cluster['db'])
    root = cluster['raptor_cache']
    builds = root / 'builds'
    repo, sha1, sha2 = _init_git_repo_for_checkouts(cluster['tmp'])
    env = {**minimal_env(), 'GIT_TERMINAL_PROMPT': '0'}
    # Commit with file-level `*.pyc` ignore (emits `!! scripts/__pycache__/foo.pyc`) AND dir-level `__pycache__/` ignore.
    (repo / '.gitignore').write_text('*.pyc\n*.pyo\nresults/\n*.ignored\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(repo), 'add', '.gitignore'], check=True, capture_output=True, env=env)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'ignore pyc files'], check=True, capture_output=True, env=env)
    sha_pyc_file = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, env=env).strip()
    (repo / '.gitignore').write_text('__pycache__/\n*.pyc\nresults/\n*.ignored\n', encoding='utf-8')
    subprocess.run(['git', '-C', str(repo), 'add', '.gitignore'], check=True, capture_output=True, env=env)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'ignore pycache dir'], check=True, capture_output=True, env=env)
    sha3 = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True, env=env).strip()
    age_15h = NOW_TS - 15 * 3600
    t_15h_ago = (FIXED_NOW - dt.timedelta(hours=15)).strftime('%Y-%m-%dT%H:%M:%SZ')

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (923, 'Closed checkout pycache & git guards', 'done', 'agy'),
            (924, 'Open quiet active build-json target', 'in_progress', 'agy'),
        ],
    )
    task_923 = builds / 'task-923-pyc'
    task_924 = builds / 'task-924-bj'
    for td in (task_923, task_924):
        td.mkdir(parents=True, exist_ok=True)
        _make_file(td / 'keep-parent.txt', age=FRESH_TS, content=b'keep')
    conn.executemany(
        'INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status, finished_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (701, 'j-923', 'u-701.service', 'raptor', 'agy', 923, str(task_923), '[]', 'echo ok', 'succeeded', t_15h_ago),
            (702, 'j-924', 'u-702.service', 'raptor', 'agy', 924, str(task_924), '[]', 'echo ok', 'succeeded', t_15h_ago),
        ],
    )
    conn.commit()
    conn.close()

    def _add_wt(parent: Path, name: str, rev: str, *, branch: str | None = None) -> Path:
        dest = parent / name
        cmd = ['git', '-C', str(repo), 'worktree', 'add']
        cmd.extend(['-b', branch, str(dest), rev] if branch else ['--detach', str(dest), rev])
        subprocess.run(cmd, check=True, capture_output=True, env=env)
        return dest

    # 1a. Clean checkout with dir-ignored `scripts/__pycache__/foo.cpython-314.pyc` + `.pyo` -> RECLAIMED!
    wt_pyc = _add_wt(task_923, f'source-pyc-{sha3[:12]}', sha3)
    (wt_pyc / 'scripts/__pycache__').mkdir(parents=True)
    (wt_pyc / 'scripts/__pycache__/foo.cpython-314.pyc').write_bytes(b'\x00pyc')
    (wt_pyc / 'scripts/__pycache__/bar.cpython-314.pyo').write_bytes(b'\x00pyo')

    # 1b. Clean checkout with file-ignored `scripts/__pycache__/foo.cpython-314.pyc` -> RECLAIMED!
    wt_pyc_file = _add_wt(task_923, f'source-pycfile-{sha_pyc_file[:12]}', sha_pyc_file)
    (wt_pyc_file / 'scripts/__pycache__').mkdir(parents=True)
    (wt_pyc_file / 'scripts/__pycache__/foo.cpython-314.pyc').write_bytes(b'\x00pyc')

    # 2. Checkout with non-bytecode file inside ignored `__pycache__/` -> KEPT!
    wt_pyc_bad = _add_wt(task_923, f'source-pycbad-{sha3[:12]}', sha3)
    (wt_pyc_bad / 'scripts/__pycache__').mkdir(parents=True)
    (wt_pyc_bad / 'scripts/__pycache__/notes.txt').write_text('keep me\n', encoding='utf-8')

    # 3. Checkout with stray ignored `.pyc` outside `__pycache__/` -> KEPT!
    wt_stray_pyc = _add_wt(task_923, f'source-stray-{sha3[:12]}', sha3)
    (wt_stray_pyc / 'stray.pyc').write_bytes(b'\x00stray')

    # 4. Checkout with git-ignored `results/out.json` -> KEPT!
    wt_res = _add_wt(task_923, f'source-res-{sha3[:12]}', sha3)
    (wt_res / 'results').mkdir()
    (wt_res / 'results/out.json').write_text('{"ok": true}\n', encoding='utf-8')

    # 5. Checkout on a real git branch (not detached HEAD) -> KEPT!
    wt_branch = _add_wt(task_923, f'source-branch-{sha3[:12]}', sha3, branch='tmp-branch-923')

    # 6. Locked linked worktree -> KEPT!
    wt_locked = _add_wt(task_923, f'source-locked-{sha3[:12]}', sha3)
    subprocess.run(['git', '-C', str(repo), 'worktree', 'lock', str(wt_locked)], check=True, capture_output=True, env=env)

    # 7. Open quiet (>14h) checkout still referenced as latest `build-<arm>.json` target -> KEPT!
    wt_bj = _add_wt(task_924, f'source-livearm-{sha2[:12]}', sha2)
    _backdate_tree(wt_bj, age=age_15h)
    _make_file(
        task_924 / 'build-livearm.json', age=age_15h,
        content=json.dumps({'item_id': 924, 'owner': 'agy', 'revision': sha2}).encode('utf-8'),
    )

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_3049_3', cluster['tmp'] / 'dk_3049_3.json', [])
    ec_p, rep_p, h_p = _run_raptor_gc(cluster, fake_dk, apply=False)
    assert ec_p == 0, rep_p
    cands = {c['rel']: c for c in h_p['candidates']}
    kept = {k['rel']: k['reasons'] for k in h_p['kept']}

    rel_pyc = f'builds/task-923-pyc/source-pyc-{sha3[:12]}'
    rel_pyc_file = f'builds/task-923-pyc/source-pycfile-{sha_pyc_file[:12]}'
    rel_pyc_bad = f'builds/task-923-pyc/source-pycbad-{sha3[:12]}'
    rel_stray = f'builds/task-923-pyc/source-stray-{sha3[:12]}'
    rel_res = f'builds/task-923-pyc/source-res-{sha3[:12]}'
    rel_branch = f'builds/task-923-pyc/source-branch-{sha3[:12]}'
    rel_locked = f'builds/task-923-pyc/source-locked-{sha3[:12]}'
    rel_bj = f'builds/task-924-bj/source-livearm-{sha2[:12]}'

    assert rel_pyc in cands and cands[rel_pyc]['kind'] == 'source_checkout'
    assert rel_pyc_file in cands and cands[rel_pyc_file]['kind'] == 'source_checkout'
    assert rel_pyc_bad not in cands and any('untracked/ignored' in r for r in kept[rel_pyc_bad])
    assert rel_stray not in cands and any('untracked/ignored' in r for r in kept[rel_stray])
    assert rel_res not in cands and any('untracked/ignored' in r for r in kept[rel_res])
    assert rel_branch not in cands and any('protected: git checkout on branch' in r for r in kept[rel_branch])
    assert rel_locked not in cands and any('protected: git worktree locked' in r for r in kept[rel_locked])
    assert rel_bj not in cands and any('protected: active build-json target' in r for r in kept[rel_bj])

    ec_a, rep_a, _ = _run_raptor_gc(cluster, fake_dk, apply=True)
    assert ec_a == 0, rep_a
    assert not wt_pyc.exists()
    assert not wt_pyc_file.exists()
    for surv in (wt_pyc_bad, wt_stray_pyc, wt_res, wt_branch, wt_locked, wt_bj):
        assert surv.exists(), f'{surv} should have been protected'
    wt_list = subprocess.check_output(['git', '-C', str(repo), 'worktree', 'list', '--porcelain'], text=True, env=env)
    assert str(wt_pyc) not in wt_list
    assert str(wt_pyc_file) not in wt_list
    assert str(wt_locked) in wt_list


def test_nested_builds_paths_attribute_both_outer_and_inner_tasks(cluster):
    """Review #3055 Nit (#834): nested `/builds/outer-task/.../builds/inner-task` paths must
    attribute BOTH outer and inner non-protected, non-`wip-` tasks in job liveness and WIP-slot
    attribution (never dropping outer attribution or failing when a trailing segment is `wip-`)."""
    _upgrade_db_for_834(cluster['db'])
    t_15h_ago = (FIXED_NOW - dt.timedelta(hours=15)).strftime('%Y-%m-%dT%H:%M:%SZ')

    nested_wd = str(cluster['tmp'] / 'builds/outer-task/tmp/builds/inner-task/src')
    adjacent_wd = str(cluster['tmp'] / 'builds/outer-adj/builds/inner-adj')
    outer_with_wip_wd = str(cluster['tmp'] / 'builds/outer-kept/tmp/builds/wip-ignored')
    protected_with_inner_wd = str(cluster['tmp'] / 'builds/placement-inputs/tmp/builds/inner-kept')

    conn = sqlite3.connect(str(cluster['db']))
    conn.executemany(
        'INSERT INTO items (id, title, status, owner_peer) VALUES (?, ?, ?, ?)',
        [
            (931, 'Nested job workdir', 'in_progress', 'agy'),
            (932, 'Adjacent nested job workdir', 'in_progress', 'claude'),
            (933, 'Outer task with trailing wip- segment', 'in_progress', 'codex'),
            (934, 'Protected outer with inner task', 'in_progress', 'agy'),
            (935, 'Nested WIP slot workdir', 'done', 'agy'),
            (936, 'Adjacent nested WIP slot workdir', 'done', 'claude'),
            (937, 'Outer WIP slot task with trailing wip-', 'done', 'codex'),
        ],
    )
    conn.executemany(
        'INSERT INTO jobs (id, name, unit_name, host, peer_id, item_id, workdir, locks_json, command, status, finished_at) '
        'VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            (731, 'j-931', 'u-731.service', 'raptor', 'agy', 931, nested_wd, '[]', 'echo ok', 'succeeded', t_15h_ago),
            (732, 'j-932', 'u-732.service', 'raptor', 'claude', 932, adjacent_wd, '[]', 'echo ok', 'succeeded', t_15h_ago),
            (733, 'j-933', 'u-733.service', 'raptor', 'codex', 933, outer_with_wip_wd, '[]', 'echo ok', 'succeeded', t_15h_ago),
            (734, 'j-934', 'u-734.service', 'raptor', 'agy', 934, protected_with_inner_wd, '[]', 'echo ok', 'succeeded', t_15h_ago),
        ],
    )
    conn.commit()
    conn.close()

    inv = mh.load_cluster_inventory(cluster['config'])
    liv = mh.load_peerswarm_liveness(cluster['db'], inv)

    # 1. Job workdir attribution (`_record_job_builds_attr`, is_path=True):
    assert liv.job_task_attribution['outer-task'] == {'item_ids': {931}, 'owners': {'agy'}}
    assert liv.job_task_attribution['inner-task'] == {'item_ids': {931}, 'owners': {'agy'}}
    assert liv.job_task_attribution['outer-adj'] == {'item_ids': {932}, 'owners': {'claude'}}
    assert liv.job_task_attribution['inner-adj'] == {'item_ids': {932}, 'owners': {'claude'}}
    assert liv.job_task_attribution['outer-kept'] == {'item_ids': {933}, 'owners': {'codex'}}
    assert 'wip-ignored' not in liv.job_task_attribution
    assert 'placement-inputs' not in liv.job_task_attribution
    assert liv.job_task_attribution['inner-kept'] == {'item_ids': {934}, 'owners': {'agy'}}
    for p in (nested_wd, adjacent_wd, outer_with_wip_wd, protected_with_inner_wd):
        assert any(k in liv.job_path_attribution for k in mh._normalized_abs_path_keys(p)), p

    # 2. WIP slot metadata attribution (`_build_superseded_and_source_payload`):
    slot_nested_wd = str(cluster['tmp'] / 'builds/slot-outer-task/work/builds/slot-inner-task')
    slot_adj_wd = str(cluster['tmp'] / 'builds/slot-outer-adj/builds/slot-inner-adj')
    slot_wip_tail_wd = str(cluster['tmp'] / 'builds/slot-outer-kept/work/builds/wip-tail')
    wip_records = [
        (cluster['tmp'] / 'm1.json', NOW_TS - 3600, {'wip_instance': 'inst1', 'slot': 's1', 'item_id': 935, 'owner': 'agy', 'workdir': slot_nested_wd}),
        (cluster['tmp'] / 'm2.json', NOW_TS - 3600, {'wip_instance': 'inst2', 'slot': 's2', 'item_id': 936, 'owner': 'claude', 'workdir': slot_adj_wd}),
        (cluster['tmp'] / 'm3.json', NOW_TS - 3600, {'wip_instance': 'inst3', 'slot': 's3', 'item_id': 937, 'owner': 'codex', 'workdir': slot_wip_tail_wd}),
    ]
    _, _, src_attr = mh._build_superseded_and_source_payload(wip_records, liv, [], now_ts=NOW_TS)
    tattr = src_attr['task_attribution']
    pattr = src_attr['path_attribution']
    assert tattr['slot-outer-task'] == {'item_ids': [935], 'owners': ['agy']}
    assert tattr['slot-inner-task'] == {'item_ids': [935], 'owners': ['agy']}
    assert tattr['slot-outer-adj'] == {'item_ids': [936], 'owners': ['claude']}
    assert tattr['slot-inner-adj'] == {'item_ids': [936], 'owners': ['claude']}
    assert tattr['slot-outer-kept'] == {'item_ids': [937], 'owners': ['codex']}
    assert 'wip-tail' not in tattr
    for p, expected_iid in ((slot_nested_wd, 935), (slot_adj_wd, 936), (slot_wip_tail_wd, 937)):
        matched_keys = [k for k in mh._normalized_abs_path_keys(p) if k in pattr]
        assert matched_keys, p
        assert pattr[matched_keys[0]]['item_ids'] == [expected_iid]


# ------------------------- Item #979 Tests -------------------------


def test_single_pass_container_to_path_plan_in_omitted_container_and_mid_apply_remount(cluster):
    """Item #979 Fix 1:
    1. If a reviewed --plan-in omits container C while leaving its dependent wip_root/wip_run
       in candidates, Phase 1 skips C (`not_in_approved_plan`) and Phase 2 MUST KEEP both paths.
    2. If a brand-new container mounts wip_root (or spawns for the same wip_instance) between
       Phase 1 and Phase 2, live Phase-2 Docker inspection MUST KEEP the newly-mounted path.
    3. Otherwise, --plan --plan-out followed by --apply --plan-in removes BOTH the dead WIP
       container AND its unlocked wip_root + wip_run in ONE pass, leaving 0 reclaimable on pass 2."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    wip_root = kakapo_cache / 'builds/wip-p979'
    _make_file(wip_root / 'slots/s1/META.json', age=age_48h, content=b'a' * 8192)
    _backdate_tree(wip_root, age=age_48h)
    wip_run = kakapo_cache / 'wip-run/p979/s1/serve'
    _make_file(wip_run / 'bin/cuteafd', age=age_48h, content=b'b' * 4096)
    _backdate_tree(kakapo_cache / 'wip-run/p979', age=age_48h)

    cid = '1' * 64
    c_dead = _container_obj(
        cid, 'cuteafd-spark-expert-wip-p979',
        running=False, created='2026-12-08T00:00:00Z',
        started='2026-12-08T00:00:00Z', finished='2026-12-08T01:00:00Z',
        wip_mount=wip_root, wip_instance='p979',
    )

    # Subcase A: --plan-in omits container C -> Phase 1 skips C, Phase 2 MUST KEEP wip_root & wip_run!
    dk_state_a = cluster['tmp'] / 'dk_979_omit.json'
    fake_dk_a = _make_fake_docker(cluster['tmp'] / 'dk_979_omit_bin', dk_state_a, [c_dead])

    def run_k_a(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk_a)})

    plan_omit = cluster['tmp'] / 'plan_979_omit.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, plan_out=plan_omit, now_utc=FIXED_NOW,
        remote_runner=run_k_a, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    plan_data = json.loads(plan_omit.read_text(encoding='utf-8'))
    plan_data['hosts'][0]['candidates'] = [
        c for c in plan_data['hosts'][0]['candidates'] if c.get('kind') != 'wip_container'
    ]
    plan_omit.write_text(json.dumps(plan_data, indent=2), encoding='utf-8')

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=True, actor='agy', plan_in=plan_omit, now_utc=FIXED_NOW,
        remote_runner=run_k_a, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert json.loads(dk_state_a.read_text())['removed'] == []
    assert (wip_root / 'slots/s1/META.json').is_file()
    assert (wip_run / 'bin/cuteafd').is_file()

    # Subcase B: A brand-new container mounts wip_root between Phase 1 and Phase 2 -> Phase 2 MUST KEEP wip_root!
    c_new = _container_obj(
        '2' * 64, 'cuteafd-spark-expert-wip-fresh-remount',
        running=True, created='2026-12-10T11:59:00Z', started='2026-12-10T11:59:00Z',
        wip_mount=wip_root, wip_instance='fresh-remount',
    )
    dk_state_b = cluster['tmp'] / 'dk_979_remount.json'
    # 1st ps = Step 2 inspect (sees c_dead); after_ps[0] injects c_new immediately after 1st ps,
    # so Phase 2 post_containers sees c_new mounting wip_root!
    fake_dk_b = _make_fake_docker(
        cluster['tmp'] / 'dk_979_remount_bin', dk_state_b, [c_dead],
        after_ps=[{'add': [c_new]}],
    )
    res_b = agent.run_host_agent({
        'host': 'kakapo',
        'role': 'lan-build-seed',
        'mode': 'apply',
        'actor': 'agy',
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0,
        'no_placement_prune': True,
        'cache_root': str(kakapo_cache),
        'docker_bin': str(fake_dk_b),
    })
    assert res_b['status'] == 'ok', res_b
    assert json.loads(dk_state_b.read_text())['removed'] == [cid]
    assert (wip_root / 'slots/s1/META.json').is_file()  # protected by c_new!
    assert not wip_run.exists()  # p979's own wip-run WAS unlocked when c_dead was removed!
    kept_b = {k['target']: k['reason_keys'] for k in res_b['kept']}
    assert 'mounted_by_container' in kept_b[str(agent.real(wip_root))]

    # Subcase C: Clean single-pass --plan --plan-out -> --apply --plan-in leaves 0 reclaimable on pass 2!
    _make_file(wip_run / 'bin/cuteafd', age=age_48h, content=b'b' * 4096)
    _backdate_tree(kakapo_cache / 'wip-run/p979', age=age_48h)
    dk_state_c = cluster['tmp'] / 'dk_979_clean.json'
    fake_dk_c = _make_fake_docker(cluster['tmp'] / 'dk_979_clean_bin', dk_state_c, [c_dead])

    def run_k_c(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(kakapo_cache), 'docker_bin': str(fake_dk_c)})

    plan_clean = cluster['tmp'] / 'plan_979_clean.json'
    ec_cp, rep_cp = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, plan_out=plan_clean, now_utc=FIXED_NOW,
        remote_runner=run_k_c, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_cp == 0, rep_cp
    assert rep_cp['totals']['reclaimable_containers'] == 1
    assert rep_cp['totals']['reclaimable_paths'] == 2
    ec_ca, rep_ca = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=True, actor='agy', plan_in=plan_clean, now_utc=FIXED_NOW,
        remote_runner=run_k_c, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_ca == 0, rep_ca
    assert rep_ca['totals']['removed_containers'] == 1
    assert rep_ca['totals']['removed_paths'] == 2
    assert not wip_root.exists()
    assert not wip_run.exists()
    ec_p2, rep_p2 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_k_c, pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p2 == 0, rep_p2
    assert rep_p2['hosts'][0]['candidates'] == []


def test_scanner_hardening_reproduces_real_production_patterns(cluster):
    """Item #979 Fix 2a: Reproduce the exact real-world static scanner false positives
    (#27119, #27183, #27198, #27270, #27295, #27302, #27331) and prove 0 false scan failures
    while genuine WIP tokens/paths inside those scripts ARE still extracted."""
    repo = cluster['repo']
    state_dir = cluster['raptor_cache'].parent
    work_dir = state_dir / 'work/data/2026/12/18/prod-patterns'
    work_dir.mkdir(parents=True, exist_ok=True)
    roots = tuple(dict.fromkeys(Path(os.path.realpath(p)) for p in (repo, state_dir)))

    # 1. #27119: Python string concat `t + "/scripts/build/verify-sparkinfer-source.py"`,
    #    repo-root helper `compare-sm-exports.py`, and docker `-v /host/kit:/trees:ro` -> `/trees/kit/cmp.frozen-1.py`.
    (repo / 'scripts/lib').mkdir(parents=True, exist_ok=True)
    (repo / 'scripts/lib/release-common.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (repo / 'scripts/build').mkdir(parents=True, exist_ok=True)
    (repo / 'scripts/build/verify-sparkinfer-source.py').write_text('print("ok")\n', encoding='utf-8')
    (repo / 'scripts/bench').mkdir(parents=True, exist_ok=True)
    (repo / 'scripts/bench/compare-sm-exports.py').write_text('print("cmp")\n', encoding='utf-8')
    (repo / 'scripts/bench/wip-cards.py').write_text('print("cards")\n', encoding='utf-8')

    kit_host = work_dir / 'kit'
    kit_host.mkdir(parents=True, exist_ok=True)
    (kit_host / 'cmp.frozen-1.py').write_text(
        'ENV_ARG = "WIP_INSTANCE=prot-27119"\n'
        'def check(t):\n'
        '    return [t + "/scripts/build/verify-sparkinfer-source.py", "scripts/bench/compare-sm-exports.py"]\n',
        encoding='utf-8',
    )
    sh_27119 = work_dir / 'run_27119.sh'
    sh_27119.write_text(
        f'#!/usr/bin/env bash\n'
        f'docker run --rm -v "{work_dir}:/trees:ro" img python3 /trees/kit/cmp.frozen-1.py\n',
        encoding='utf-8',
    )
    toks1, _paths1, fails1 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {sh_27119}', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails1 == [], fails1
    assert 'prot-27119' in toks1, toks1

    # 2. #27183: Sourced `env.sh` changes directory (`cd "$T"`) before `python3 scripts/bench/wip-cards.py`.
    (work_dir / 'env.sh').write_text(f'T="{repo}"\ncd "$T"\n', encoding='utf-8')
    sh_27183 = work_dir / 'run_27183.sh'
    sh_27183.write_text(
        f'#!/usr/bin/env bash\n'
        f'source "{work_dir}/env.sh"\n'
        f'python3 scripts/bench/wip-cards.py --slot slot-27183\n',
        encoding='utf-8',
    )
    toks2, _paths2, fails2 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {sh_27183}', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails2 == [], fails2
    assert 'slot-27183' in toks2, toks2

    # 3. #27198 / #27302: 6-hop chain + `-v "${CODE:-$H}:/h:ro"` + `$CODE/locked.sh` wrapper function + 35 case arms.
    hdir = work_dir / 'h925'
    hdir.mkdir(parents=True, exist_ok=True)
    (hdir / 'locked.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=prot-hop6\necho ok\n', encoding='utf-8')
    (hdir / 'hop6.py').write_text('ENV_ARG = "WIP_INSTANCE=prot-hop6-py"\n', encoding='utf-8')
    (hdir / 'hop5.sh').write_text('#!/usr/bin/env bash\npython3 /h/hop6.py\n', encoding='utf-8')
    (hdir / 'hop4.sh').write_text('#!/usr/bin/env bash\nbash /h/hop5.sh\n', encoding='utf-8')
    (hdir / 'hop3.sh').write_text('#!/usr/bin/env bash\nbash /h/hop4.sh\n', encoding='utf-8')
    (hdir / 'hop2.sh').write_text(
        '#!/usr/bin/env bash\n'
        'run_one() { bash "$1" "$2" "$3"; }\n'
        'for n in $(seq 1 35); do run_one "$CODE/locked.sh" "$n" 120; done\n'
        'docker run --rm -v "${CODE:-$H}:/h:ro" img bash /h/hop3.sh\n',
        encoding='utf-8',
    )
    sh_27198 = hdir / 'hop1.sh'
    sh_27198.write_text(
        f'#!/usr/bin/env bash\n'
        f'H="{hdir}"\n'
        f'CODE="$H"\n'
        f'bash "$H/hop2.sh"\n',
        encoding='utf-8',
    )
    toks3, _paths3, fails3 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {sh_27198}', str(hdir), roots, allow_agent_scratch=True,
    )
    assert fails3 == [], fails3
    assert 'prot-hop6' in toks3 and 'prot-hop6-py' in toks3, toks3

    # 4. #27270 & #27295: `git show <sha>:.../_cute.py` and `git diff ':!scripts/...'` MUST NOT fail!
    sh_git = work_dir / 'run_git_noexec.sh'
    sh_git.write_text(
        '#!/usr/bin/env bash\n'
        'git show deadbeef1234:src/kernel/_cute.py > /dev/null\n'
        'git diff -- ":!scripts/bench/nonexistent.py" ":(exclude)scripts/nope2.py"\n'
        'git -C /tmp status -- "!scripts/nope3.sh"\n',
        encoding='utf-8',
    )
    _toks4, _paths4, fails4 = mh._extract_wip_tokens_and_paths_from_job(
        f'bash {sh_git}', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails4 == [], fails4

    # 5. #27331: Python `bench / "pair.sh"` subdir literal discovery resolves cleanly.
    bench_sub = work_dir / 'bench'
    bench_sub.mkdir(parents=True, exist_ok=True)
    (bench_sub / 'pair.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=prot-27331\n', encoding='utf-8')
    py_27331 = work_dir / 'driver_27331.py'
    py_27331.write_text(
        'from pathlib import Path\n'
        'bench = Path(__file__).parent / "bench"\n'
        'cmd = ["bash", str(bench / "pair.sh")]\n',
        encoding='utf-8',
    )
    toks5, _paths5, fails5 = mh._extract_wip_tokens_and_paths_from_job(
        f'python3 {py_27331}', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails5 == [], fails5
    assert 'prot-27331' in toks5, toks5

    # 6. #27354: Relative `source scripts/build/compiler-cache.sh` inside a work/data script whose
    #    job workdir is a repo worktree resolves against $PWD (workdir) just like Bash.
    (repo / 'scripts/build/compiler-cache.sh').write_text('WIP_INSTANCE=prot-27354\n', encoding='utf-8')
    sh_27354 = work_dir / 'planner-gate.sh'
    sh_27354.write_text('#!/usr/bin/env bash\nsource scripts/build/compiler-cache.sh\n', encoding='utf-8')
    toks6, _paths6, fails6 = mh._extract_wip_tokens_and_paths_from_job(
        f'nice -n 19 bash {sh_27354}', str(repo), roots, allow_agent_scratch=True,
    )
    assert fails6 == [], fails6
    assert 'prot-27354' in toks6, toks6

    # 7. #27363: Inline `bash -euc '... exec bash "$1/scripts/bench/qwen732/queue.sh" ...' bash <dir>`
    #    binds $1 from trailing positional arguments (after $0) per POSIX sh -c semantics.
    q732_dir = work_dir / 'q732-long' / 'scripts/bench/qwen732'
    q732_dir.mkdir(parents=True, exist_ok=True)
    (q732_dir / 'pair.sh').write_text('#!/usr/bin/env bash\nWIP_INSTANCE=prot-27363\n', encoding='utf-8')
    (q732_dir / 'queue.sh').write_text(
        '#!/usr/bin/env bash\nhere=$(dirname "$(realpath "$0")")\nbash "$here/pair.sh"\n',
        encoding='utf-8',
    )
    toks7, _paths7, fails7 = mh._extract_wip_tokens_and_paths_from_job(
        f"bash -euc 'peerswarm job wait 1 --timeout 60; exec bash \"$1/scripts/bench/qwen732/queue.sh\" \"$1/preflight\" 6 reverse' bash {work_dir / 'q732-long'}",
        str(repo), roots, allow_agent_scratch=True,
    )
    assert fails7 == [], fails7
    assert 'prot-27363' in toks7, toks7


def test_cross_host_wip_liveness_scoping_no_cascade_and_fail_closed(cluster):
    """Item #979 Fix 2b + Review #3374 Finding #4:
    1. Any scan failure that leaves executable content uninspected (missing/unreadable/FIFO
       entrypoint OR child script) MUST stay cluster-wide (`scope_hosts is None`) and block remote
       Sparks fail-closed EVEN when the coordinator job or ticket holds only `["gpu1"]`,
       `["build","export-mem"]`, or `--locks cassowary` (advisory locks do not sandbox execution,
       and the unread script itself may name remote hosts!).
    2. A cleanly-scanned coordinator job (0 scan failures) does NOT block remote Sparks.
    3. Unknown/unmapped locks and unscoped multi-host cues (`wip.sh`) remain cluster-wide fail-closed.
    4. Item-attributed slots belonging to a different closed item remain unaffected by another item's
       scan failure while untagged / same-item slots stay blocked fail-closed."""
    raptor_cache = cluster['raptor_cache']
    kakapo_cache = cluster['remote_caches']['kakapo']
    cassowary_cache = cluster['remote_caches']['cassowary']
    age_48h = FIXED_NOW.timestamp() - 48.0 * 3600.0

    # Seed identical aged Exited WIP container + builds/wip-* on raptor, kakapo, and cassowary.
    host_roots: dict[str, Path] = {}
    fake_dks: dict[str, Path] = {}
    for hname, hcache, role_tok, cid_char in (
        ('raptor', raptor_cache, 'coordinator', 'a'),
        ('kakapo', kakapo_cache, 'spark-expert', 'b'),
        ('cassowary', cassowary_cache, 'spark-expert', 'c'),
    ):
        wr = hcache / f'builds/wip-dead-{hname}'
        _make_file(wr / 'slots/s1/META.json', age=age_48h)
        _backdate_tree(wr, age=age_48h)
        host_roots[hname] = wr
        ctr = _container_obj(
            cid_char * 64, f'cuteafd-{role_tok}-wip-dead-{hname}',
            running=False, created='2026-12-08T00:00:00Z',
            started='2026-12-08T00:00:00Z', finished='2026-12-08T01:00:00Z',
            wip_mount=wr, wip_instance=f'dead-{hname}',
        )
        fake_dks[hname] = _make_fake_docker(
            cluster['tmp'] / f'dk_scope_{hname}_bin',
            cluster['tmp'] / f'dk_scope_{hname}.json',
            [ctr],
        )

    def run_remote(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(cluster['remote_caches'][host]),
            'docker_bin': str(fake_dks[host]),
        })

    def run_local(payload: dict) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(raptor_cache),
            'docker_bin': str(fake_dks['raptor']),
        })

    fifo_dir = raptor_cache.parent / 'work/data/2026/12/18/scope-fifo'
    fifo_dir.mkdir(parents=True, exist_ok=True)
    fifo_sh = fifo_dir / 'opaque.sh'
    os.mkfifo(fifo_sh)

    # Case 1 (Review #3374 Finding #4): Active raptor job holding ONLY `["gpu1"]` with unreadable
    # FIFO wrapper (`opaque.sh`) or missing wrapper (`missing_local.sh`) MUST stay cluster-wide
    # (`scope_hosts is None`) and block BOTH raptor AND remote Sparks (`kakapo`, `cassowary`)!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9791, 'raptor-gpu1-bench', 'u-9791.service', 'local', 'agy', ?, '[\"gpu1\"]', ?, 'running')",
        (str(fifo_dir), f'bash {fifo_sh}'),
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9792, 'raptor-build-job', 'u-9792.service', 'local', 'agy', ?, '[\"build\",\"export-mem\"]', ?, 'running')",
        (str(fifo_dir), f'bash {fifo_dir / "missing_local.sh"}'),
    )
    conn.commit()
    conn.close()

    ec_sp, rep_sp = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo,cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_sp == 0, rep_sp
    assert rep_sp['liveness']['wip_slot_removal_blocked'] is True
    assert all(sf['scope_hosts'] is None for sf in rep_sp['liveness']['script_scan_failures'])
    for h_rep in rep_sp['hosts']:
        assert h_rep['candidates'] == [], h_rep
        kept_sp = {k['target']: k['reasons'] for k in h_rep['kept']}
        assert any('wip_liveness_incomplete:#9791' in r for r in kept_sp[f"cuteafd-spark-expert-wip-dead-{h_rep['host']}"])

    ec_rap, rep_rap = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, local_runner=run_local,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_rap == 0, rep_rap
    assert rep_rap['liveness']['wip_slot_removal_blocked'] is True
    assert rep_rap['hosts'][0]['candidates'] == []
    kept_rap = {k['target']: k['reasons'] for k in rep_rap['hosts'][0]['kept']}
    assert any('wip_liveness_incomplete:#9791' in r for r in kept_rap['cuteafd-coordinator-wip-dead-raptor'])

    # Case 2: Readable top-level wrapper on raptor holding ONLY `["gpu1"]` (with ZERO ssh/wip cues
    # in the top-level script) that invokes a missing/unreadable child script STILL leaves executable
    # content uninspected -> MUST fail closed cluster-wide on kakapo!
    parent_clean_child_missing = fifo_dir / 'parent_calls_missing.sh'
    parent_clean_child_missing.write_text(
        f'#!/usr/bin/env bash\necho "local phase"\nbash {fifo_dir / "unread_child.sh"}\n',
        encoding='utf-8',
    )
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (97920, 'gpu1-missing-child', 'u-97920.service', 'local', 'agy', ?, '[\"gpu1\"]', ?, 'running')",
        (str(fifo_dir), f'bash {parent_clean_child_missing}'),
    )
    conn.commit()
    conn.close()

    ec_c2a, rep_c2a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_c2a == 0, rep_c2a
    assert rep_c2a['liveness']['wip_slot_removal_blocked'] is True
    assert all(sf['scope_hosts'] is None for sf in rep_c2a['liveness']['script_scan_failures'])
    assert rep_c2a['hosts'][0]['candidates'] == []

    # Case 3: Active `peerswarm resource exec --locks cassowary -- bash opaque.sh` -> unread wrapper
    # still leaves executable content uninspected, so BOTH cassowary AND kakapo fail closed!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9793, 'cass-cmp', 'u-9793.service', 'local', 'claude', ?, '[]', ?, 'running')",
        (str(fifo_dir), f'/usr/local/bin/peerswarm resource exec --locks cassowary -- bash {fifo_sh}'),
    )
    conn.commit()
    conn.close()

    ec_c3, rep_c3 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo,cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_c3 == 0, rep_c3
    assert rep_c3['liveness']['wip_slot_removal_blocked'] is True
    for h_rep in rep_c3['hosts']:
        assert h_rep['candidates'] == [], h_rep
        kept_h = {k['target']: k['reasons'] for k in h_rep['kept']}
        assert any('wip_liveness_incomplete:#9793' in r for r in kept_h[f"cuteafd-spark-expert-wip-dead-{h_rep['host']}"])

    # Case 4: Active resource_ticket holding `["gpu1"]` with unreadable FIFO wrapper -> MUST ALSO
    # stay cluster-wide (`scope_hosts is None`) and block kakapo fail-closed!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM jobs')
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, task, command) "
        "VALUES (9795, '[\"gpu1\"]', 0, 'held', 'agy', 'gpu1-ticket', ?)",
        (f'bash {fifo_sh}',),
    )
    conn.commit()
    conn.close()

    ec_c4, rep_c4 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_c4 == 0, rep_c4
    assert rep_c4['liveness']['wip_slot_removal_blocked'] is True
    assert rep_c4['hosts'][0]['candidates'] == []

    # Case 5: Cleanly-inspected raptor job holding `["gpu1"]` (0 scan failures) does NOT block kakapo/cassowary!
    clean_raptor_sh = fifo_dir / 'clean_raptor_local.sh'
    clean_raptor_sh.write_text('#!/usr/bin/env bash\necho "clean gpu1 bench"\n', encoding='utf-8')
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DELETE FROM resource_tickets')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9796, 'clean-gpu1-job', 'u-9796.service', 'local', 'agy', ?, '[\"gpu1\"]', ?, 'running')",
        (str(fifo_dir), f'bash {clean_raptor_sh}'),
    )
    conn.commit()
    conn.close()
    ec_c5, rep_c5 = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='kakapo,cassowary',
        allow_busy=True, apply=False, now_utc=FIXED_NOW, remote_runner=run_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_c5 == 0, rep_c5
    assert rep_c5['liveness']['script_scan_failures'] == []
    assert rep_c5['liveness']['wip_slot_removal_blocked'] is False
    for h_rep in rep_c5['hosts']:
        cands = {c['target'] for c in h_rep['candidates']}
        assert f"cuteafd-spark-expert-wip-dead-{h_rep['host']}" in cands, h_rep
        assert str(agent.real(host_roots[h_rep['host']])) in cands, h_rep


@pytest.fixture
def isolated_docker_build_scan(monkeypatch, tmp_path):
    """Keep plan and apply off host /proc while exercising explicit fake process trees."""
    scan = agent._active_docker_build_pids
    empty_proc = tmp_path / "empty_proc"
    empty_proc.mkdir()

    def scan_fixture(proc_root=empty_proc):
        return scan(proc_root)

    monkeypatch.setattr(agent, "_active_docker_build_pids", scan_fixture)


@pytest.mark.usefixtures("isolated_docker_build_scan")
def test_docker_image_and_build_cache_gc_plan_apply_safety_and_protections(cluster):
    """Item #979 Fix 3: Safe, age-gated (>=48h) unused Docker image & build-cache GC:
    - Enforces --plan-in for --apply --class docker;
    - Enforces >=48h minimum age floor even when --older-than-hours 3 is requested;
    - Protects container-referenced (running + kept Exited), parent-of-kept, `:latest`,
      current release (`v9.0.0`), current dev-toolchain (`tc-<cur>`), `nvcr.io/nvidia/pytorch`
      + pinned `BASE_DIGESTS`, `agent-sudo-service:*`, `si-*` campaign tags, unmanaged non-CuteAFD
      images, active-job/lease references, and `evidence-pins.json` entries;
    - Defers dangling `<none>:<none>` images (`dangling_requires_writer_exclusion`), while
      reclaiming tagged stale `cuteafd-ergo*`, `rc-*` / `vX.Y.Z-rc*`, old release (`v8.0.0`),
      stale `tc-<old>`, `prev-*`, and build cache via `docker builder prune --filter until=48h`;
    - Catches concurrent `:latest` re-tag between plan and apply; never passes `-f` to `docker image rm`;
    - Under `--class all`, unlocks a stale image referenced by a dead Exited WIP container in one pass
      (and keeps it if Phase 1 `docker rm` fails); blocks `builder prune` when `docker build` is active."""
    root = cluster['raptor_cache']
    repo = cluster['repo']

    # Create minimal dev-toolchain.py + inputs and git tag v9.0.0 in the fixture repo!
    for rel_f, content in (
        ('docker/Dockerfile.dev', 'FROM nvcr.io/nvidia/pytorch:26.05-py3\n'),
        ('docker/entrypoint.sh', '#!/bin/sh\nexec "$@"\n'),
        ('scripts/build/install-dev-cache-tools.sh', '#!/bin/sh\n'),
        ('scripts/build/install-nsys.sh', '#!/bin/sh\n'),
    ):
        p = repo / rel_f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding='utf-8')
    base_digest_hex = 'ca' * 32
    tc_py = repo / 'scripts/build/dev-toolchain.py'
    tc_py.write_text(
        f'BASE_DIGESTS = {{"amd64": "{base_digest_hex}"}}\n'
        'INPUTS = ("docker/Dockerfile.dev", "docker/entrypoint.sh", '
        '"scripts/build/install-dev-cache-tools.sh", "scripts/build/install-nsys.sh", '
        '"scripts/build/dev-toolchain.py")\n',
        encoding='utf-8',
    )
    env_git = {**minimal_env(), 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}
    subprocess.run(['git', '-C', str(repo), 'init', '-b', 'dev'], check=True, capture_output=True, env=env_git)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True, capture_output=True, env=env_git)
    subprocess.run(['git', '-C', str(repo), 'commit', '-m', 'init'], check=True, capture_output=True, env=env_git)
    subprocess.run(['git', '-C', str(repo), 'tag', 'v9.0.0'], check=True, capture_output=True, env=env_git)

    cur_tc, cur_bases = mh._read_current_dev_toolchain(repo)
    assert len(cur_tc) == 16
    assert f'sha256:{base_digest_hex}' in cur_bases
    assert mh._read_current_release_tag(repo) == 'v9.0.0'

    # 1. --apply --class docker WITHOUT --plan-in MUST fail closed (ConfigError)!
    with pytest.raises(mh.ConfigError, match='--plan-in'):
        mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='docker', apply=True, actor='agy', allow_busy=True, now_utc=FIXED_NOW,
        )

    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    young_30h = (FIXED_NOW - dt.timedelta(hours=30)).strftime('%Y-%m-%dT%H:%M:%SZ')

    def _img(hex_c: str, tags: list[str], *, created: str = old_72h, digests: list[str] | None = None, parent: str = '', size: int = 100_000_000) -> dict:
        return {
            'Id': f'sha256:{hex_c * 64}',
            'RepoTags': tags,
            'RepoDigests': digests or [],
            'Created': created,
            'Parent': f'sha256:{parent * 64}' if parent else '',
            'Size': size,
        }

    # Protected images
    img_parent = _img('0', ['cuteafd-ergo-parent:v1'], created=old_72h, size=50_000_000)  # parent of kept running image!
    img_running = _img('1', ['cuteafd-ergo-running:v1'], parent='0')
    img_kept_exited = _img('2', ['cuteafd-ergo-exited:v1'])
    img_latest = _img('3', ['ghcr.io/tpurtell/cuteafd-coordinator:latest'])
    img_cur_rel = _img('4', ['ghcr.io/tpurtell/cuteafd-coordinator:v9.0.0'])
    img_cur_tc = _img('5', [f'cuteafd-dev-local:tc-{cur_tc}-amd64'])
    img_nvcr = _img('6', ['nvcr.io/nvidia/pytorch:26.05-py3'])
    img_base_dig = _img('7', [], digests=[f'nvcr.io/nvidia/pytorch@sha256:{base_digest_hex}'])
    img_sudo = _img('8', ['agent-sudo-service:v1'])
    img_si = _img('9', ['cuteafd-dev-local:si-campaign99'])
    img_nginx = _img('a', ['nginx:1.27'])
    img_job_ref = _img('b', ['cuteafd-ergo-jobref:v1'])
    img_pinned = _img('c', ['cuteafd-ergo-pinned:v1'])
    img_young = _img('d', ['cuteafd-ergo-young30h:v1'], created=young_30h)

    # Deferred dangling & reclaimable >=48h tagged images
    img_dangling = _img('e', [])
    img_dangling_none = {'Id': 'sha256:' + '19' * 32, 'RepoTags': ['<none>:<none>'], 'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 45_000_000}
    img_ergo_old = _img('f', ['cuteafd-ergo-old:v1'])
    img_rc = _img('10'[:1] + 'f' * 63 if False else 'a', ['ghcr.io/tpurtell/cuteafd-coordinator:v9.0.0-rc1'])
    img_rc['Id'] = 'sha256:' + '1a' * 32
    img_old_rel = {'Id': 'sha256:' + '1b' * 32, 'RepoTags': ['ghcr.io/tpurtell/cuteafd-coordinator:v8.0.0'], 'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 200_000_000}
    img_old_tc = {'Id': 'sha256:' + '1c' * 32, 'RepoTags': ['cuteafd-dev-local:tc-0000000000000000-amd64'], 'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 300_000_000}
    img_prev_dev = {'Id': 'sha256:' + '1d' * 32, 'RepoTags': ['cuteafd-dev-local:prev-111122223333'], 'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 150_000_000}
    img_retag_race = {'Id': 'sha256:' + '1e' * 32, 'RepoTags': ['cuteafd-ergo-retag:v1'], 'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 120_000_000}

    all_images = [
        img_parent, img_running, img_kept_exited, img_latest, img_cur_rel, img_cur_tc,
        img_nvcr, img_base_dig, img_sudo, img_si, img_nginx, img_job_ref, img_pinned, img_young,
        img_dangling, img_dangling_none, img_ergo_old, img_rc, img_old_rel, img_old_tc, img_prev_dev, img_retag_race,
    ]

    # Running serving container + kept non-WIP exited container holding img_running & img_kept_exited!
    c_run = _container_obj(
        'a1' * 32, 'cuteafd-coordinator-live-0', running=True,
        image_id=img_running['Id'], image_ref='cuteafd-ergo-running:v1',
    )
    c_exited = _container_obj(
        'a2' * 32, 'helper-exited-nonwip', running=False,
        image_id=img_kept_exited['Id'], image_ref='cuteafd-ergo-exited:v1',
    )

    # Active PeerSwarm job referencing img_job_ref + evidence pin referencing img_pinned!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9799, 'uses-ergo-jobref', 'u-9799.service', 'local', 'agy', ?, '[]', 'docker run cuteafd-ergo-jobref:v1', 'running')",
        (str(repo),),
    )
    conn.commit()
    conn.close()
    (root / 'builds/pin-holder').mkdir(parents=True, exist_ok=True)
    (root / 'evidence-pins.json').write_text(json.dumps({
        'schema': 1,
        'pins': [{
            'path': 'builds/pin-holder',
            'owner': 'agy',
            'expires': '2026-12-30',
            'reason': 'keep cuteafd-ergo-pinned:v1 for audit',
        }],
    }), encoding='utf-8')

    bc_records = [
        {'ID': 'bc1', 'InUse': 'false', 'Shared': 'false', 'Size': '2.5GB', 'CreatedAt': '2026-12-06 00:00:00 +0000 UTC', 'LastUsedAt': '2026-12-06 01:00:00 +0000 UTC'},
        {'ID': 'bc2', 'InUse': 'true', 'Shared': 'false', 'Size': '9GB', 'CreatedAt': '2026-12-06 00:00:00 +0000 UTC', 'LastUsedAt': '2026-12-06 01:00:00 +0000 UTC'},
        {'ID': 'bc3', 'InUse': 'false', 'Shared': 'false', 'Size': '4GB', 'CreatedAt': '2026-12-10 02:00:00 +0000 UTC', 'LastUsedAt': '2026-12-10 02:00:00 +0000 UTC'},
    ]

    dk_state = cluster['tmp'] / 'dk_979_img.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_979_img_bin', dk_state, [c_run, c_exited],
        images=all_images,
        build_cache_records=bc_records,
        builder_prune_reclaimed='2.5GB',
        # Simulate concurrent `docker tag` promoting img_retag_race to `:latest` right before apply rm!
        on_image_inspect_retag={img_retag_race['Id']: ['cuteafd-ergo-retag:v1', 'ghcr.io/tpurtell/cuteafd-coordinator:latest']},
    )

    plan_dk = cluster['tmp'] / 'plan_979_docker.json'
    # Pass --older-than-hours 3 to prove the 48h Docker floor STILL protects img_young (30h)!
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=3.0, allow_busy=True,
        apply=False, plan_out=plan_dk, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    ph = rep_p['hosts'][0]
    cand_img_ids = {c['id'] for c in ph['candidates'] if c['kind'] == 'docker_image'}
    expected_planned = {
        img_ergo_old['Id'], img_rc['Id'],
        img_old_rel['Id'], img_old_tc['Id'], img_prev_dev['Id'], img_retag_race['Id'],
    }
    assert cand_img_ids == expected_planned, cand_img_ids
    bc_cands = [c for c in ph['candidates'] if c['kind'] == 'docker_build_cache']
    assert len(bc_cands) == 1 and bc_cands[0]['meta']['until_hours'] == 48
    assert bc_cands[0]['bytes'] == 2_500_000_000

    kept_by_id = {k.get('id'): k['reason_keys'] for k in ph['kept'] if k.get('kind') == 'docker_image'}
    assert 'parent_of_kept_image' in kept_by_id[img_parent['Id']]
    assert 'used_by_container' in kept_by_id[img_running['Id']]
    assert 'used_by_container' in kept_by_id[img_kept_exited['Id']]
    assert 'protected_latest_tag' in kept_by_id[img_latest['Id']]
    assert 'protected_current_release_tag' in kept_by_id[img_cur_rel['Id']]
    assert 'protected_current_dev_toolchain' in kept_by_id[img_cur_tc['Id']]
    assert 'protected_base_image' in kept_by_id[img_nvcr['Id']]
    assert 'protected_base_image_digest' in kept_by_id[img_base_dig['Id']]
    assert 'protected_base_image' in kept_by_id[img_sudo['Id']]
    assert 'protected_dev_image_tag' in kept_by_id[img_si['Id']]
    assert 'unmanaged_non_cuteafd_image' in kept_by_id[img_nginx['Id']]
    assert 'referenced_by_active_ref' in kept_by_id[img_job_ref['Id']]
    assert 'evidence_pin' in kept_by_id[img_pinned['Id']]
    assert 'within_docker_grace_window' in kept_by_id[img_young['Id']]
    assert 'dangling_requires_writer_exclusion' in kept_by_id[img_dangling['Id']]
    assert 'dangling_requires_writer_exclusion' in kept_by_id[img_dangling_none['Id']]

    # Apply reviewed plan -> 5 stale tagged images + build cache removed; retag_race KEPT by live
    # re-inspect; dangling images NEVER passed to `docker image rm`!
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=3.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_dk, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_a == 0, rep_a
    st_after = json.loads(dk_state.read_text(encoding='utf-8'))
    assert set(st_after['removed_images']) == (expected_planned - {img_retag_race['Id']})
    assert img_dangling['Id'] not in st_after['removed_images']
    assert img_dangling_none['Id'] not in st_after['removed_images']
    assert all(
        img_dangling['Id'] not in argv and img_dangling_none['Id'] not in argv
        for argv in st_after['image_rm_argvs']
    ), st_after['image_rm_argvs']
    assert all('-f' not in argv and '--force' not in argv for argv in st_after['image_rm_argvs'])
    assert all(
        len(argv) == 2 and argv[0] == '--no-prune' and argv[1].startswith('sha256:')
        for argv in st_after['image_rm_argvs']
    ), st_after['image_rm_argvs']
    assert st_after['builder_prune_argvs'] == [['-f', '--filter', 'until=48h']]
    assert rep_a['totals']['removed_docker_images'] == 5
    assert rep_a['totals']['reclaimed_docker_bytes'] >= 2_500_000_000
    kept_apply_ids = {k.get('id'): k['reasons'] for k in rep_a['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert any('rechecked:protected_latest_tag' in r for r in kept_apply_ids[img_retag_race['Id']])
    assert 'dangling_requires_writer_exclusion' in kept_apply_ids[img_dangling['Id']]
    assert 'dangling_requires_writer_exclusion' in kept_apply_ids[img_dangling_none['Id']]

    audit_rows = [json.loads(line) for line in (root / 'cache-gc-audit.jsonl').read_text().splitlines()]
    assert any(r.get('event') == 'gc.delete_intent' and r.get('phase') == 'docker' and r.get('kind') == 'docker_image' for r in audit_rows)
    assert any(r.get('event') == 'gc.delete_result' and r.get('phase') == 'docker' and r.get('kind') == 'docker_build_cache' and r.get('result') == 'removed' for r in audit_rows)

    # Subcase B: Active `docker build` process blocks `docker builder prune`!
    fake_proc_dk = cluster['tmp'] / 'fake_proc_dk'
    _make_fake_proc_entry(fake_proc_dk, 42424, comm='docker', cmdline=b'/usr/bin/docker\x00build\x00-t\x00x\x00.\x00')
    assert agent._active_docker_build_pids(fake_proc_dk) == ['42424:docker']
    dk_recl_b, dk_kept_b, _ = agent._plan_host_docker_gc(
        now=FIXED_NOW.timestamp(), older_hours=48.0,
        containers=[], surviving_containers=[], reclaimable_container_infos=[],
        images=[], unique_size_by_id={}, build_cache_df={'mode': 'verbose', 'records': bc_records},
        active_refs=[], pins=[], build_cache_block_reasons=[], unknown_partial_procs=[],
        active_build_pids=['42424:docker'],
    )
    assert dk_recl_b == []
    assert any('active_docker_build_process:42424:docker' in r for r in dk_kept_b[0]['reasons'])

    # Subcase C: Single-pass `--class all` with dead Exited WIP container using stale image:
    # Kept if Phase 1 `docker rm` fails, removed in Phase 4 in ONE pass when Phase 1 succeeds!
    wip_all = root / 'builds/wip-all-img'
    _make_file(wip_all / 'slots/s1/META.json', age=OLD_TS)
    _backdate_tree(wip_all, age=OLD_TS)
    img_all = {'Id': 'sha256:' + '2a' * 32, 'RepoTags': ['cuteafd-ergo-all:v1'], 'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 111_000_000}
    cid_all = 'b1' * 32
    c_all_dead = _container_obj(
        cid_all, 'cuteafd-coordinator-wip-all-img', running=False,
        wip_mount=wip_all, wip_instance='all-img',
        image_id=img_all['Id'], image_ref='cuteafd-ergo-all:v1',
    )
    # Fail Phase-1 docker rm -> image MUST survive!
    dk_state_all_fail = cluster['tmp'] / 'dk_all_fail.json'
    fake_dk_all_fail = _make_fake_docker(
        cluster['tmp'] / 'dk_all_fail_bin', dk_state_all_fail, [c_all_dead],
        images=[img_all], fail_rm_ids=[cid_all],
    )
    res_all_fail = agent.run_host_agent({
        'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'actor': 'agy',
        'cleanup_class': 'all', 'no_kache': True,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'), 'older_than_hours': 24.0,
        'no_placement_prune': True, 'cache_root': str(root), 'docker_bin': str(fake_dk_all_fail),
    })
    assert res_all_fail['status'] == 'partial_error'
    assert json.loads(dk_state_all_fail.read_text())['removed_images'] == []
    assert wip_all.exists()

    # Succeed Phase-1 docker rm -> container, wip_all, AND img_all all removed in ONE pass!
    dk_state_all_ok = cluster['tmp'] / 'dk_all_ok.json'
    fake_dk_all_ok = _make_fake_docker(
        cluster['tmp'] / 'dk_all_ok_bin', dk_state_all_ok, [c_all_dead],
        images=[img_all],
    )
    plan_all = cluster['tmp'] / 'plan_979_all.json'
    ec_all_p, rep_all_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', no_kache=True, allow_busy=True,
        apply=False, plan_out=plan_all, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_all_ok),
    )
    assert ec_all_p == 0, rep_all_p
    img_cand = next(c for c in rep_all_p['hosts'][0]['candidates'] if c['kind'] == 'docker_image')
    assert img_cand['id'] == img_all['Id']
    assert img_cand['meta']['depends_on_container_ids'] == [cid_all]
    ec_all_a, rep_all_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', no_kache=True, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_all, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_all_ok),
    )
    assert ec_all_a == 0, rep_all_a
    st_all_ok = json.loads(dk_state_all_ok.read_text())
    assert st_all_ok['removed'] == [cid_all]
    assert st_all_ok['removed_images'] == [img_all['Id']]
    assert st_all_ok['image_rm_argvs'] == [['--no-prune', img_all['Id']]]
    assert not wip_all.exists()


def test_non_finite_age_rejected_before_plan_or_apply_phases(cluster):
    """Review #3374 Finding #1: Reject nan/inf/-inf age thresholds up front across CLI,
    coordinator (`run_multihost_gc`, `load_and_validate_plan_in`), host agent (`run_host_agent`
    BEFORE Phase 1 of `--class all`), single-host `collect()`, and `_plan_host_docker_gc()`."""
    root = cluster['raptor_cache']
    cache_gc_cli = Path(__file__).resolve().parents[1] / 'dev' / 'cache-gc'

    # 1. CLI rejects nan/inf/-inf for --older-than-hours, --older-than-days, --days, --plan-max-age-minutes.
    for extra_args in (
        ['--plan', '--hosts', 'local', '--older-than-hours', 'nan'],
        ['--plan', '--hosts', 'local', '--older-than-hours', 'inf'],
        ['--plan', '--hosts', 'local', '--older-than-hours=-inf'],
        ['--plan', '--hosts', 'local', '--older-than-days', 'nan'],
        ['--plan', '--hosts', 'local', '--older-than-days', 'inf'],
        ['--plan', '--hosts', 'local', '--older-than-days=-inf'],
        ['--plan', '--hosts', 'local', '--plan-max-age-minutes', 'nan'],
        ['--plan', '--hosts', 'local', '--plan-max-age-minutes', 'inf'],
        ['--plan', '--hosts', 'local', '--plan-max-age-minutes=-inf'],
        ['--dry-run', '--days', 'nan', '--root', str(root)],
        ['--dry-run', '--days', 'inf', '--root', str(root)],
        ['--dry-run', '--days=-inf', '--root', str(root)],
    ):
        proc = subprocess.run(
            [sys.executable, str(cache_gc_cli), *extra_args],
            capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2, (extra_args, proc.returncode, proc.stderr)
        assert 'finite and positive' in proc.stderr, (extra_args, proc.stderr)

    # 2. Coordinator `run_multihost_gc` rejects nan, inf, -inf before touching DB or hosts.
    for bad_age in (float('nan'), float('inf'), float('-inf'), 0.0, -5.0):
        with pytest.raises(mh.ConfigError, match='finite and positive'):
            mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='local',
                older_than_hours=bad_age, apply=False, now_utc=FIXED_NOW,
            )
    for bad_max_age in (float('nan'), float('inf'), float('-inf')):
        with pytest.raises(mh.ConfigError, match='finite and positive'):
            mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='local',
                plan_max_age_minutes=bad_max_age, apply=False, now_utc=FIXED_NOW,
            )
        with pytest.raises(mh.ConfigError, match='finite and positive'):
            mh.load_and_validate_plan_in(
                cluster['tmp'] / 'nonexistent_plan.json',
                target_hosts=[], cache_root=root, now_dt=FIXED_NOW,
                max_age_minutes=bad_max_age,
            )

    # 3. Host agent `run_host_agent` rejects nan/inf/-inf BEFORE Phase 1 of `--class all`
    #    (proving dead WIP container and dead WIP path are NEVER touched!).
    wip_dir = root / 'builds/wip-nonfinite-guard'
    _make_file(wip_dir / 'slots/s1/META.json', age=OLD_TS)
    _backdate_tree(wip_dir, age=OLD_TS)
    cid = 'f1' * 32
    ctr = _container_obj(
        cid, 'cuteafd-coordinator-wip-nonfinite-guard', running=False,
        wip_mount=wip_dir, wip_instance='nonfinite-guard',
    )
    dk_state = cluster['tmp'] / 'dk_nonfinite.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_nonfinite_bin', dk_state, [ctr])

    for bad_val in (float('nan'), float('inf'), float('-inf'), 0.0, -1.0, 'nan', 'inf'):
        res = agent.run_host_agent({
            'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'actor': 'agy',
            'cleanup_class': 'all', 'no_kache': True,
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': bad_val,
            'no_placement_prune': True, 'cache_root': str(root), 'docker_bin': str(fake_dk),
        })
        assert res['status'] == 'error' and res['exit_code'] == 2, (bad_val, res)
        assert 'older_than_hours' in res['error']

    assert json.loads(dk_state.read_text(encoding='utf-8'))['removed'] == []
    assert wip_dir.exists()

    # 4. Single-host `collect()` and `_plan_host_docker_gc()` also reject non-finite ages.
    for bad_days in (float('nan'), float('inf'), float('-inf')):
        args_ns = type('Args', (), {'days': bad_days, 'dry_run': False, 'no_docker_prune': True})()
        rc = agent.collect(root, args_ns, now_utc=FIXED_NOW, docker_bin=str(fake_dk))
        assert rc == 2, bad_days
        with pytest.raises(ValueError, match='finite and positive'):
            agent._plan_host_docker_gc(
                now=FIXED_NOW.timestamp(), older_hours=bad_days,
                containers=[], surviving_containers=[], reclaimable_container_infos=[],
                images=[], unique_size_by_id={}, build_cache_df=None,
                active_refs=[], pins=[], build_cache_block_reasons=[], unknown_partial_procs=[],
            )
    assert wip_dir.exists()


@pytest.mark.usefixtures("isolated_docker_build_scan")
def test_docker_image_rm_no_prune_immutable_id_and_conflict_skip(cluster):
    """Review #3374 Finding #2:
    - Always delete Docker images via `docker image rm --no-prune <approved_image_id>` (NEVER `-f`,
      NEVER by mutable tag name).
    - Single-tagged stale managed images delete cleanly by immutable ID with `--no-prune`;
      untagged/dangling `<none>` images are deferred (`dangling_requires_writer_exclusion`) and
      never passed to `docker image rm`.
    - Non-forced deletion conflicts (multi-tagged image referenced in multiple repositories, or
      concurrent container/child-image conflict) are treated cleanly as skips in `kept` + fsynced
      `cache-gc-audit.jsonl` (`result='skipped'`, exact `skip_reason`), NEVER falling back to
      mutable tag removal, and NEVER failing with exit code != 0.
    - Genuine non-conflict daemon errors still fail as `partial_error` (exit code 1)."""
    root = cluster['raptor_cache']
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')

    img_single = {
        'Id': 'sha256:' + '31' * 32, 'RepoTags': ['cuteafd-ergo-single:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 100_000_000,
    }
    img_dangling = {
        'Id': 'sha256:' + '32' * 32, 'RepoTags': [], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 50_000_000,
    }
    img_multitag = {
        'Id': 'sha256:' + '33' * 32,
        'RepoTags': ['cuteafd-ergo-multi:v1', 'cuteafd-ergo-multi:v2'],
        'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 120_000_000,
    }
    img_race_conflict = {
        'Id': 'sha256:' + '34' * 32, 'RepoTags': ['cuteafd-ergo-race:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 130_000_000,
    }
    dk_state = cluster['tmp'] / 'dk_noprune.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_noprune_bin', dk_state, [],
        images=[img_single, img_dangling, img_multitag, img_race_conflict],
        conflict_image_rm_ids={
            img_race_conflict['Id']: (
                f'Error response from daemon: conflict: unable to delete {img_race_conflict["Id"][:19]} '
                f'(cannot be forced) - image is being used by running container abc123'
            ),
        },
    )

    plan_path = cluster['tmp'] / 'plan_noprune.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_a == 0, rep_a
    st = json.loads(dk_state.read_text(encoding='utf-8'))
    # Only the single-tagged stale managed image was removed; dangling was deferred (never passed to
    # `docker image rm`), and multi-tag + race-conflict survived daemon conflicts!
    assert set(st['removed_images']) == {img_single['Id']}
    remaining_ids = {i['Id'] for i in st['images']}
    assert remaining_ids == {img_dangling['Id'], img_multitag['Id'], img_race_conflict['Id']}
    # EVERY docker image rm call used `['--no-prune', '<sha256:...>']` — NEVER tags, NEVER `-f`,
    # and NEVER dangling IDs!
    assert len(st['image_rm_argvs']) == 3, st['image_rm_argvs']
    for argv in st['image_rm_argvs']:
        assert len(argv) == 2 and argv[0] == '--no-prune' and argv[1].startswith('sha256:'), argv
        assert argv[1] != img_dangling['Id']
        assert '-f' not in argv and '--force' not in argv

    kept_by_id = {k.get('id'): k['reasons'] for k in rep_a['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert kept_by_id[img_dangling['Id']] == ['dangling_requires_writer_exclusion']
    assert kept_by_id[img_multitag['Id']] == ['docker_image_rm_conflict:multiple_references']
    assert kept_by_id[img_race_conflict['Id']] == ['docker_image_rm_conflict:used_by_container']
    assert rep_a['hosts'][0]['errors'] == []
    assert rep_a['hosts'][0]['totals']['kept_docker_images'] == 3

    audit_rows = [json.loads(line) for line in (root / 'cache-gc-audit.jsonl').read_text().splitlines()]
    skip_rows = {
        r['image_id']: r for r in audit_rows
        if r.get('event') == 'gc.delete_result' and r.get('kind') == 'docker_image' and r.get('result') == 'skipped'
    }
    assert skip_rows[img_multitag['Id']]['skip_reason'] == 'docker_image_rm_conflict:multiple_references'
    assert skip_rows[img_multitag['Id']]['no_prune'] is True
    assert skip_rows[img_multitag['Id']]['rm_target'] == img_multitag['Id']
    assert skip_rows[img_race_conflict['Id']]['skip_reason'] == 'docker_image_rm_conflict:used_by_container'

    # Genuine daemon failure (not a conflict) still records an error (`partial_error`, exit code 1).
    img_err = {
        'Id': 'sha256:' + '35' * 32, 'RepoTags': ['cuteafd-ergo-ioerr:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 10_000_000,
    }
    fake_dk_err = _make_fake_docker(
        cluster['tmp'] / 'dk_ioerr_bin', cluster['tmp'] / 'dk_ioerr.json', [],
        images=[img_err], fail_image_rm_ids=[img_err['Id']],
    )
    res_err = agent.run_host_agent({
        'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'actor': 'agy',
        'cleanup_class': 'docker', 'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 48.0, 'no_placement_prune': True,
        'cache_root': str(root), 'docker_bin': str(fake_dk_err),
    })
    assert res_err['status'] == 'partial_error' and res_err['exit_code'] == 1
    assert any('docker image rm --no-prune' in e for e in res_err['errors'])


@pytest.mark.usefixtures("isolated_docker_build_scan")
def test_docker_image_mixed_managed_tag_and_unmanaged_repo_digest_rejected(cluster):
    """Review #3374 Finding #3: Validate EVERY RepoDigests repository against the managed allowlist
    even when RepoTags are non-empty, in BOTH --plan and --apply (including concurrent digest attach)."""
    root = cluster['raptor_cache']
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')

    # Mixed-reference: stale managed tag + unrelated RepoDigest -> MUST be rejected in plan!
    img_mixed = {
        'Id': 'sha256:' + '41' * 32,
        'RepoTags': ['cuteafd-ergo-mixed:v1'],
        'RepoDigests': ['nginx@sha256:' + 'aa' * 32],
        'Created': old_72h, 'Parent': '', 'Size': 100_000_000,
    }
    # Mixed-reference with malformed digest (no '@') -> MUST fail closed!
    img_malformed_dig = {
        'Id': 'sha256:' + '42' * 32,
        'RepoTags': ['cuteafd-ergo-bad-dig:v1'],
        'RepoDigests': ['unrelated-repo-without-at'],
        'Created': old_72h, 'Parent': '', 'Size': 100_000_000,
    }
    # Clean managed tag + managed RepoDigest -> ELIGIBLE!
    img_managed_dig = {
        'Id': 'sha256:' + '43' * 32,
        'RepoTags': ['cuteafd-ergo-clean:v1'],
        'RepoDigests': ['ghcr.io/tpurtell/cuteafd-coordinator@sha256:' + 'bb' * 32],
        'Created': old_72h, 'Parent': '', 'Size': 100_000_000,
    }
    # Eligible at plan time, then acquires an unmanaged RepoDigest right before apply live re-inspect!
    img_digest_race = {
        'Id': 'sha256:' + '44' * 32,
        'RepoTags': ['cuteafd-ergo-digrace:v1'],
        'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 100_000_000,
    }

    dk_state = cluster['tmp'] / 'dk_mixed_dig.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_mixed_dig_bin', dk_state, [],
        images=[img_mixed, img_malformed_dig, img_managed_dig, img_digest_race],
        on_image_inspect_add_digests={
            img_digest_race['Id']: ['docker.io/library/ubuntu@sha256:' + 'cc' * 32],
        },
    )

    plan_path = cluster['tmp'] / 'plan_mixed_dig.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    ph = rep_p['hosts'][0]
    cand_ids = {c['id'] for c in ph['candidates'] if c['kind'] == 'docker_image'}
    assert cand_ids == {img_managed_dig['Id'], img_digest_race['Id']}, cand_ids
    kept_plan = {k.get('id'): k['reasons'] for k in ph['kept'] if k.get('kind') == 'docker_image'}
    assert 'unmanaged_digest_pinned_image:nginx' in kept_plan[img_mixed['Id']]
    assert 'unmanaged_digest_pinned_image:unrelated-repo-without-at' in kept_plan[img_malformed_dig['Id']]

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_a == 0, rep_a
    st = json.loads(dk_state.read_text(encoding='utf-8'))
    assert st['removed_images'] == [img_managed_dig['Id']]
    assert st['image_rm_argvs'] == [['--no-prune', img_managed_dig['Id']]]
    kept_apply = {k.get('id'): k['reasons'] for k in rep_a['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert 'rechecked:unmanaged_digest_pinned_image:docker.io/library/ubuntu' in kept_apply[img_digest_race['Id']]


@pytest.mark.usefixtures("isolated_docker_build_scan")
def test_docker_image_and_build_cache_blocked_by_incomplete_active_job_scan(cluster):
    """Review #3374 Finding #5: Propagate `wip_liveness_incomplete` scan-failure blocks into Docker
    image AND build-cache eligibility in BOTH --plan and --apply (including remote host scans)."""
    root = cluster['raptor_cache']
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    img_stale = {
        'Id': 'sha256:' + '51' * 32, 'RepoTags': ['cuteafd-ergo-scanblock:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 100_000_000,
    }
    bc_records = [
        {'ID': 'bc1', 'InUse': 'false', 'Shared': 'false', 'Size': '1.5GB',
         'CreatedAt': '2026-12-06 00:00:00 +0000 UTC', 'LastUsedAt': '2026-12-06 01:00:00 +0000 UTC'},
    ]
    dk_state = cluster['tmp'] / 'dk_scanblock.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_scanblock_bin', dk_state, [],
        images=[img_stale], build_cache_records=bc_records, builder_prune_reclaimed='1.5GB',
    )

    # 1. Generate a clean reviewed plan BEFORE any broken job starts.
    clean_plan = cluster['tmp'] / 'plan_clean_docker.json'
    ec_clean, rep_clean = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=clean_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_clean == 0, rep_clean
    assert {c['kind'] for c in rep_clean['hosts'][0]['candidates']} == {'docker_image', 'docker_build_cache'}

    # 2. Insert an active job with an unreadable FIFO wrapper (holding only ["gpu1"]).
    fifo_dir = root.parent / 'work/data/2026/12/18/dk-scan-fifo'
    fifo_dir.mkdir(parents=True, exist_ok=True)
    fifo_sh = fifo_dir / 'unread_wrapper.sh'
    os.mkfifo(fifo_sh)
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, peer_id, workdir, locks_json, command, status) "
        "VALUES (9801, 'opaque-docker-job', 'u-9801.service', 'local', 'agy', ?, '[\"gpu1\"]', ?, 'running')",
        (str(fifo_dir), f'bash {fifo_sh}'),
    )
    conn.commit()
    conn.close()

    # 3. In --plan: BOTH docker_image AND docker_build_cache are BLOCKED fail-closed!
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_p == 0, rep_p
    assert rep_p['hosts'][0]['candidates'] == []
    kept_plan_by_kind = {k['kind']: k['reasons'] for k in rep_p['hosts'][0]['kept']}
    assert any('wip_liveness_incomplete:#9801' in r for r in kept_plan_by_kind['docker_image'])
    assert any('wip_liveness_incomplete:#9801' in r for r in kept_plan_by_kind['docker_build_cache'])

    # 4. In --apply using the earlier clean reviewed plan: fresh liveness sees #9801 and BLOCKS
    #    both docker_image and docker_build_cache fail-closed (ZERO docker image rm / builder prune)!
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=clean_plan, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
    )
    assert ec_a == 0, rep_a
    st = json.loads(dk_state.read_text(encoding='utf-8'))
    assert st['removed_images'] == []
    assert st['image_rm_argvs'] == []
    assert st['builder_prune_argvs'] == []
    kept_apply_by_kind = {k['kind']: k['reasons'] for k in rep_a['hosts'][0]['kept']}
    assert any('wip_liveness_incomplete:#9801' in r for r in kept_apply_by_kind['docker_image'])
    assert any('wip_liveness_incomplete:#9801' in r for r in kept_apply_by_kind['docker_build_cache'])

    # 5. Remote host-agent local script scan failure (`remote_script_jobs`) ALSO blocks Docker images
    #    in BOTH plan and apply!
    remote_fifo = cluster['remote_caches']['kakapo'] / 'builds/remote_unread.sh'
    remote_fifo.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(remote_fifo)
    for mode in ('plan', 'apply'):
        res_rem = agent.run_host_agent({
            'host': 'kakapo', 'role': 'spark-expert', 'mode': mode, 'actor': 'agy',
            'cleanup_class': 'docker', 'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': 48.0, 'no_placement_prune': True,
            'cache_root': str(cluster['remote_caches']['kakapo']), 'docker_bin': str(fake_dk),
            'remote_script_jobs': [{
                'source': '#9802', 'job_id': 9802, 'job_name': 'remote-opaque',
                'workdir': str(remote_fifo.parent), 'command': f'bash {remote_fifo}',
            }],
            'remote_script_allowed_roots': [str(cluster['remote_caches']['kakapo'])],
        })
        assert res_rem['status'] == 'ok', (mode, res_rem)
        assert res_rem['candidates'] == [] and res_rem['removed'] == []
        kept_rk = {k['kind']: k['reasons'] for k in res_rem['kept']}
        assert any('wip_liveness_incomplete:#9802' in r for r in kept_rk['docker_image'])
        assert any('wip_liveness_incomplete:#9802' in r for r in kept_rk['docker_build_cache'])
    st_after_rem = json.loads(dk_state.read_text(encoding='utf-8'))
    assert st_after_rem['image_rm_argvs'] == [] and st_after_rem['builder_prune_argvs'] == []


def test_overflowing_finite_age_rejected_and_docker_until_bounded(cluster):
    """Review #3375 Finding #1: Reject huge finite age inputs (e.g. 1e308, 1e305) whose scaled
    seconds or cutoff overflow float64 across CLI, coordinator, `collect()`, `plan()`,
    `builder_prune()`, `--class all` (zero Phase-1 mutations), and `_plan_host_docker_gc()`,
    while cleanly bounding large non-overflowing Docker `until=<H>h` durations before `int()`."""
    root = cluster['raptor_cache']
    cache_gc_cli = Path(__file__).resolve().parents[1] / 'dev' / 'cache-gc'

    # 1. CLI rejects overflowing finite inputs for every age/max-age flag.
    for extra_args in (
        ['--plan', '--hosts', 'local', '--older-than-hours', '1e308'],
        ['--plan', '--hosts', 'local', '--older-than-hours', '1e305'],
        ['--plan', '--hosts', 'local', '--older-than-days', '1e308'],
        ['--plan', '--hosts', 'local', '--older-than-days', '1e305'],
        ['--plan', '--hosts', 'local', '--days', '1e308'],
        ['--plan', '--hosts', 'local', '--days', '1e305'],
        ['--plan', '--hosts', 'local', '--plan-max-age-minutes', '1e308'],
        ['--plan', '--hosts', 'local', '--plan-max-age-minutes', '1e307'],
        ['--dry-run', '--days', '1e308', '--root', str(root)],
        ['--dry-run', '--days', '1e305', '--root', str(root)],
    ):
        proc = subprocess.run(
            [sys.executable, str(cache_gc_cli), *extra_args],
            capture_output=True, text=True, timeout=30,
        )
        assert proc.returncode == 2, (extra_args, proc.returncode, proc.stderr)
        assert 'finite and positive' in proc.stderr, (extra_args, proc.stderr)

    # 2. Coordinator `run_multihost_gc` and `load_and_validate_plan_in` reject overflowing ages.
    for bad_hours in (1e308, 1e305):
        with pytest.raises(mh.ConfigError, match='overflows seconds'):
            mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='local',
                older_than_hours=bad_hours, apply=False, now_utc=FIXED_NOW,
            )
    for bad_max_mins in (1e308, 1e307):
        with pytest.raises(mh.ConfigError, match='overflows seconds'):
            mh.run_multihost_gc(
                cache_root=root, config_path=cluster['config'], hosts_spec='local',
                plan_max_age_minutes=bad_max_mins, apply=False, now_utc=FIXED_NOW,
            )
        with pytest.raises(mh.ConfigError, match='overflows seconds'):
            mh.load_and_validate_plan_in(
                cluster['tmp'] / 'nonexistent_plan.json',
                target_hosts=[], cache_root=root, now_dt=FIXED_NOW,
                max_age_minutes=bad_max_mins,
            )

    # 3. Host agent `run_host_agent` rejects 1e308 / 1e305 BEFORE Phase 1 of `--class all`
    #    (zero container removals, zero WIP path removals).
    wip_dir = root / 'builds/wip-overflow-guard'
    _make_file(wip_dir / 'slots/s1/META.json', age=OLD_TS)
    _backdate_tree(wip_dir, age=OLD_TS)
    cid = 'f2' * 32
    ctr = _container_obj(
        cid, 'cuteafd-coordinator-wip-overflow-guard', running=False,
        wip_mount=wip_dir, wip_instance='overflow-guard',
    )
    dk_state = cluster['tmp'] / 'dk_overflow.json'
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_overflow_bin', dk_state, [ctr])

    for bad_hours in (1e308, 1e305, '1e308', '1e305'):
        res = agent.run_host_agent({
            'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'actor': 'agy',
            'cleanup_class': 'all', 'no_kache': True,
            'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
            'older_than_hours': bad_hours,
            'no_placement_prune': True, 'cache_root': str(root), 'docker_bin': str(fake_dk),
        })
        assert res['status'] == 'error' and res['exit_code'] == 2, (bad_hours, res)
        assert 'older_than_hours' in res['error'] and 'overflows' in res['error']

    res_trash = agent.run_host_agent({
        'host': 'raptor', 'role': 'coordinator', 'mode': 'apply', 'actor': 'agy',
        'cleanup_class': 'all', 'no_kache': True,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'older_than_hours': 24.0, 'gc_trash_max_age_secs': '1e309',
        'no_placement_prune': True, 'cache_root': str(root), 'docker_bin': str(fake_dk),
    })
    assert res_trash['status'] == 'error' and res_trash['exit_code'] == 2
    assert 'gc_trash_max_age_secs' in res_trash['error']
    assert json.loads(dk_state.read_text(encoding='utf-8'))['removed'] == []
    assert wip_dir.exists()

    # 4. Single-host `collect()`, `plan()`, `builder_prune()`, and `_plan_host_docker_gc()` reject
    #    1e308 and 1e305, while large non-overflowing ages bound Docker `until=<H>h` cleanly.
    for bad_days in (1e308, 1e305):
        args_ns = type('Args', (), {'days': bad_days, 'dry_run': False, 'no_docker_prune': True})()
        assert agent.collect(root, args_ns, now_utc=FIXED_NOW, docker_bin=str(fake_dk)) == 2
        with pytest.raises(ValueError, match='overflows seconds'):
            agent.plan(root, bad_days, FIXED_NOW.timestamp(), agent.Environment([], set(), set(), []))
        with pytest.raises(ValueError, match='overflows seconds'):
            agent.builder_prune(bad_days, True, docker_bin=str(fake_dk))
        with pytest.raises(ValueError, match='overflows seconds'):
            agent._plan_host_docker_gc(
                now=FIXED_NOW.timestamp(), older_hours=bad_days,
                containers=[], surviving_containers=[], reclaimable_container_infos=[],
                images=[], unique_size_by_id={}, build_cache_df=None,
                active_refs=[], pins=[], build_cache_block_reasons=[], unknown_partial_procs=[],
            )
    assert wip_dir.exists()

    bp_dry = agent.builder_prune(1e10, True, docker_bin=str(fake_dk))
    assert f'until={agent.DOCKER_GC_MAX_UNTIL_HOURS}h' in bp_dry, bp_dry

    dk_recl_huge, dk_kept_huge, _ = agent._plan_host_docker_gc(
        now=FIXED_NOW.timestamp(), older_hours=1e300,
        containers=[], surviving_containers=[], reclaimable_container_infos=[],
        images=[], unique_size_by_id={}, build_cache_df=None,
        active_refs=[], pins=[], build_cache_block_reasons=[], unknown_partial_procs=[],
        active_build_pids=[],
    )
    assert dk_recl_huge == []
    bc_entries = [k for k in dk_kept_huge if k.get('kind') == 'docker_build_cache']
    assert len(bc_entries) == 1
    assert bc_entries[0]['meta']['until_hours'] == agent.DOCKER_GC_MAX_UNTIL_HOURS


def test_unknown_scan_failure_reason_fails_closed_cluster_wide(cluster):
    """Review #3375 Finding #2: Any empty or unrecognized scanner failure reason MUST default
    to uninspected (True) and keep coordinator scope cluster-wide (`scope_hosts is None`)."""
    inventory = mh.load_cluster_inventory(cluster['config'])

    assert mh._scan_failure_leaves_exec_uninspected(
        [{'script': '/tmp/run.sh', 'reason': 'future_scanner_error'}]
    ) is True
    assert mh._scan_failure_leaves_exec_uninspected(
        [{'script': '/tmp/run.sh', 'reason': ''}]
    ) is True
    assert mh._scan_failure_leaves_exec_uninspected([]) is False
    assert mh._scan_failure_leaves_exec_uninspected(None) is False

    # Even with an explicit single-host resource lock (`gpu1` -> raptor) and zero remote cues,
    # an unrecognized failure reason stays cluster-wide fail-closed (`scope_hosts is None`).
    scope_unknown = mh._infer_coordinator_job_scope_hosts(
        inventory,
        jlocks=['gpu1'],
        command='bash /tmp/run.sh',
        workdir='/tmp',
        failures=[{'script': '/tmp/run.sh', 'reason': 'future_scanner_error'}],
    )
    assert scope_unknown is None

    # Sanity: when no failures occurred, the same explicit single-host lock still scopes cleanly.
    scope_clean = mh._infer_coordinator_job_scope_hosts(
        inventory,
        jlocks=['gpu1'],
        command='bash /tmp/run.sh',
        workdir='/tmp',
        failures=[],
    )
    assert scope_clean == ['raptor']


def test_docker_image_concurrent_managed_tag_attach_or_build_start_skips_cleanly(cluster, monkeypatch):
    """Review #3375 Finding #3:
    - If ANY new tag (even a managed stale CuteAFD tag) is attached to a planned image (dangling
      or tagged) between `--plan` and `--apply`, or right before `docker image rm`, the live
      re-inspect rejects the reference change against the approved plan's `meta` and skips cleanly
      without calling `docker image rm`.
    - If a live `docker build`/`docker buildx` process starts between `--plan` and `--apply` (or
      mid-apply right before `docker image rm`), planned images are skipped cleanly with zero
      `docker image rm` calls."""
    root = cluster['raptor_cache']
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')

    # Subcase A: Concurrent managed tag attachment between --plan and --apply (and mid-run).
    img_dangling_tagged = {
        'Id': 'sha256:' + '61' * 32, 'RepoTags': [], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 60_000_000,
    }
    img_tagged_extra = {
        'Id': 'sha256:' + '62' * 32, 'RepoTags': ['cuteafd-ergo-tagrace:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 70_000_000,
    }
    img_mid_retag = {
        'Id': 'sha256:' + '63' * 32, 'RepoTags': ['cuteafd-ergo-midrace:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 80_000_000,
    }
    img_clean = {
        'Id': 'sha256:' + '64' * 32, 'RepoTags': ['cuteafd-ergo-unchanged:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 90_000_000,
    }

    dk_state_a = cluster['tmp'] / 'dk_tag_attach.json'
    fake_dk_a = _make_fake_docker(
        cluster['tmp'] / 'dk_tag_attach_bin', dk_state_a, [],
        images=[img_dangling_tagged, img_tagged_extra, img_mid_retag, img_clean],
        on_image_inspect_retag={
            img_mid_retag['Id']: ['cuteafd-ergo-midrace:v1', 'cuteafd-ergo-midrace:v2'],
        },
    )
    monkeypatch.setattr(agent, '_active_docker_build_pids', lambda *a, **kw: [])

    plan_a = cluster['tmp'] / 'plan_tag_attach.json'
    ec_pa, rep_pa = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=plan_a, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_a),
        local_runner=agent.run_host_agent,
    )
    assert ec_pa == 0, rep_pa
    planned_ids_a = {c['id'] for c in rep_pa['hosts'][0]['candidates'] if c['kind'] == 'docker_image'}
    assert planned_ids_a == {
        img_tagged_extra['Id'], img_mid_retag['Id'], img_clean['Id'],
    }
    kept_pa = {k.get('id'): k['reasons'] for k in rep_pa['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert kept_pa[img_dangling_tagged['Id']] == ['dangling_requires_writer_exclusion']

    # Mutate fake daemon state BETWEEN --plan and --apply: attach managed tags to dangling & tagged images.
    st_mut = json.loads(dk_state_a.read_text(encoding='utf-8'))
    for rec in st_mut['images']:
        if rec['Id'] == img_dangling_tagged['Id']:
            rec['RepoTags'] = ['cuteafd-ergo-newborn:v1']
        elif rec['Id'] == img_tagged_extra['Id']:
            rec['RepoTags'] = ['cuteafd-ergo-tagrace:v1', 'cuteafd-ergo-tagrace:v2']
    dk_state_a.write_text(json.dumps(st_mut, indent=2), encoding='utf-8')

    ec_aa, rep_aa = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_a, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_a),
        local_runner=agent.run_host_agent,
    )
    assert ec_aa == 0, rep_aa
    st_after_a = json.loads(dk_state_a.read_text(encoding='utf-8'))
    assert st_after_a['removed_images'] == [img_clean['Id']]
    assert st_after_a['image_rm_argvs'] == [['--no-prune', img_clean['Id']]]
    kept_a = {k.get('id'): k['reasons'] for k in rep_aa['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert kept_a[img_dangling_tagged['Id']] == ['not_in_approved_plan']
    assert any(
        r.startswith('rechecked:image_tags_changed_since_plan:cuteafd-ergo-tagrace:v2')
        for r in kept_a[img_tagged_extra['Id']]
    ), kept_a[img_tagged_extra['Id']]
    assert any(
        r.startswith('rechecked:image_tags_changed_since_plan:cuteafd-ergo-midrace:v2')
        for r in kept_a[img_mid_retag['Id']]
    ), kept_a[img_mid_retag['Id']]

    # Subcase B: A live `docker build` starts between --plan and --apply (and mid-apply right before rm).
    img_b_dangling = {
        'Id': 'sha256:' + '71' * 32, 'RepoTags': [], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 55_000_000,
    }
    img_b_tagged = {
        'Id': 'sha256:' + '72' * 32, 'RepoTags': ['cuteafd-ergo-buildrace:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 65_000_000,
    }
    dk_state_b = cluster['tmp'] / 'dk_build_start.json'
    fake_dk_b = _make_fake_docker(
        cluster['tmp'] / 'dk_build_start_bin', dk_state_b, [],
        images=[img_b_dangling, img_b_tagged],
    )
    plan_b = cluster['tmp'] / 'plan_build_start.json'
    ec_pb, rep_pb = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=plan_b, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_b),
        local_runner=agent.run_host_agent,
    )
    assert ec_pb == 0, rep_pb
    assert {c['id'] for c in rep_pb['hosts'][0]['candidates'] if c['kind'] == 'docker_image'} == {
        img_b_tagged['Id'],
    }
    kept_pb = {k.get('id'): k['reasons'] for k in rep_pb['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert kept_pb[img_b_dangling['Id']] == ['dangling_requires_writer_exclusion']

    # B1: `docker build` is already running when --apply begins -> BOTH dangling & tagged skipped!
    monkeypatch.setattr(agent, '_active_docker_build_pids', lambda *a, **kw: ['51515:docker'])
    ec_ab1, rep_ab1 = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_b, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_b),
        local_runner=agent.run_host_agent,
    )
    assert ec_ab1 == 0, rep_ab1
    st_b1 = json.loads(dk_state_b.read_text(encoding='utf-8'))
    assert st_b1['removed_images'] == [] and st_b1['image_rm_argvs'] == []
    kept_b1 = {k.get('id'): k['reasons'] for k in rep_ab1['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert any('active_docker_build_process:51515:docker' in r for r in kept_b1[img_b_dangling['Id']])
    assert 'dangling_requires_writer_exclusion' in kept_b1[img_b_dangling['Id']]
    assert any('rechecked:active_docker_build_process:51515:docker' in r for r in kept_b1[img_b_tagged['Id']])

    # B2: `docker buildx` starts MID-APPLY (after apply-phase _plan_host_docker_gc, right before rm).
    calls = {'n': 0}
    def _build_starts_mid_apply(*_a, **_kw):
        calls['n'] += 1
        return [] if calls['n'] == 1 else ['61616:docker-buildx']
    monkeypatch.setattr(agent, '_active_docker_build_pids', _build_starts_mid_apply)
    ec_ab2, rep_ab2 = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_b, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk_b),
        local_runner=agent.run_host_agent,
    )
    assert ec_ab2 == 0, rep_ab2
    st_b2 = json.loads(dk_state_b.read_text(encoding='utf-8'))
    assert st_b2['removed_images'] == [] and st_b2['image_rm_argvs'] == []
    kept_b2 = {k.get('id'): k['reasons'] for k in rep_ab2['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert kept_b2[img_b_dangling['Id']] == ['dangling_requires_writer_exclusion']
    assert any('rechecked:active_docker_build_process:61616:docker-buildx' in r for r in kept_b2[img_b_tagged['Id']])


def test_docker_dangling_deferred_and_delete_intent_latest_tag_race_safe(cluster, monkeypatch):
    """Review #3376 Finding:
    (a) Untagged/dangling images (`RepoTags == []`, `['<none>:<none>']`, or `None`) are deferred
        with `dangling_requires_writer_exclusion` in `--plan` AND rejected/skipped in `--apply`
        even if forced into `--plan-in` (or if a planned tagged image becomes untagged `1 -> 0`
        before live re-inspect), and even when a standalone `docker tag` attaches a first `:latest`
        tag during delete intent (`docker image rm` is NEVER called on a dangling image).
    (b) A single-tagged stale managed image (`len(RepoTags) == 1`) that gains a second `:latest`
        tag via standalone `docker tag` DURING the `gc.delete_intent` audit write triggers Moby's
        non-forced multi-tag conflict on `docker image rm --no-prune <id>` and is cleanly skipped
        without deleting the image or its `:latest` tag."""
    root = cluster['raptor_cache']
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    latest_tag = 'ghcr.io/tpurtell/cuteafd-coordinator:latest'

    # No active `docker build` PID at all — models standalone `docker tag` with zero build process!
    monkeypatch.setattr(agent, '_active_docker_build_pids', lambda *a, **kw: [])

    img_dangling_empty = {
        'Id': 'sha256:' + '81' * 32, 'RepoTags': [], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 50_000_000,
    }
    img_dangling_none = {
        'Id': 'sha256:' + '82' * 32, 'RepoTags': ['<none>:<none>'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 55_000_000,
    }
    img_dangling_null = {
        'Id': 'sha256:' + '83' * 32, 'RepoTags': None, 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 56_000_000,
    }
    img_dangling_forced_managed = {
        'Id': 'sha256:' + '84' * 32, 'RepoTags': [], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 58_000_000,
    }
    img_untagged_mid_apply = {
        'Id': 'sha256:' + '85' * 32, 'RepoTags': ['cuteafd-ergo-untagged-mid:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 65_000_000,
    }
    img_tagged_intent_race = {
        'Id': 'sha256:' + '86' * 32, 'RepoTags': ['cuteafd-ergo-intent-race:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 75_000_000,
    }
    img_tagged_clean = {
        'Id': 'sha256:' + '87' * 32, 'RepoTags': ['cuteafd-ergo-intent-clean:v1'], 'RepoDigests': [],
        'Created': old_72h, 'Parent': '', 'Size': 85_000_000,
    }

    all_imgs = [
        img_dangling_empty, img_dangling_none, img_dangling_null, img_dangling_forced_managed,
        img_untagged_mid_apply, img_tagged_intent_race, img_tagged_clean,
    ]
    dk_state = cluster['tmp'] / 'dk_intent_race.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_intent_race_bin', dk_state, [],
        images=all_imgs,
        # Simulate img_untagged_mid_apply losing its sole tag (1 -> 0) right before live re-inspect!
        on_image_inspect_retag={img_untagged_mid_apply['Id']: []},
    )

    plan_path = cluster['tmp'] / 'plan_intent_race.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_p == 0, rep_p
    ph = rep_p['hosts'][0]
    planned_ids = {c['id'] for c in ph['candidates'] if c['kind'] == 'docker_image'}
    assert planned_ids == {
        img_untagged_mid_apply['Id'], img_tagged_intent_race['Id'], img_tagged_clean['Id'],
    }, planned_ids
    kept_plan = {k.get('id'): k['reasons'] for k in ph['kept'] if k.get('kind') == 'docker_image'}
    for d_img in (img_dangling_empty, img_dangling_none, img_dangling_null, img_dangling_forced_managed):
        assert kept_plan[d_img['Id']] == ['dangling_requires_writer_exclusion'], (d_img['Id'], kept_plan)

    # Force ALL 4 dangling images into the reviewed `--plan-in` JSON to prove `--apply` refuses them
    # even when forced via `--plan-in`!
    plan_doc = json.loads(plan_path.read_text(encoding='utf-8'))
    for d_img, forged_tags in (
        (img_dangling_empty, []),
        (img_dangling_none, ['<none>:<none>']),
        (img_dangling_null, []),
        (img_dangling_forced_managed, []),
    ):
        plan_doc['hosts'][0]['candidates'].append({
            'kind': 'docker_image',
            'cleanup_class': 'docker',
            'id': d_img['Id'],
            'short_id': d_img['Id'].removeprefix('sha256:')[:12],
            'target': f'<none>:<none> ({d_img["Id"][:19]})',
            'rel': f'docker/image/<none>:<none> ({d_img["Id"][:19]})',
            'bytes': d_img['Size'],
            'age_hours': 72.0,
            'reason': 'forced_dangling_for_test',
            'meta': {'repo_tags': forged_tags, 'repo_digests': [], 'min_age_hours': 48.0},
        })
    plan_path.write_text(json.dumps(plan_doc, indent=2), encoding='utf-8')

    # Also simulate a first tag attaching to `img_dangling_forced_managed` (0 -> 1, even a managed
    # stale tag) before `--apply` starts -> still rejected because plan_tags was empty!
    st_pre = json.loads(dk_state.read_text(encoding='utf-8'))
    for rec in st_pre['images']:
        if rec['Id'] == img_dangling_forced_managed['Id']:
            rec['RepoTags'] = ['cuteafd-ergo-first-tag:v1']
    dk_state.write_text(json.dumps(st_pre, indent=2), encoding='utf-8')

    # Intercept `gc.delete_intent` audit writes (AFTER final live inspect, BEFORE `docker image rm`):
    # simulate standalone `docker tag <id> ghcr.io/tpurtell/cuteafd-coordinator:latest` racing
    # right inside the delete-intent write!
    orig_append_jsonl_fsync = agent.append_jsonl_fsync
    intent_image_ids: list[str] = []

    def _attach_latest_during_delete_intent(path, rows):
        for row in rows:
            if row.get('event') == 'gc.delete_intent' and row.get('kind') == 'docker_image':
                iid = str(row.get('image_id') or '')
                intent_image_ids.append(iid)
                if iid in {
                    img_dangling_empty['Id'],
                    img_dangling_none['Id'],
                    img_dangling_null['Id'],
                    img_dangling_forced_managed['Id'],
                    img_untagged_mid_apply['Id'],
                    img_tagged_intent_race['Id'],
                }:
                    st_live = json.loads(dk_state.read_text(encoding='utf-8'))
                    for rec in st_live['images']:
                        if rec['Id'] == iid:
                            cur = [
                                t for t in (rec.get('RepoTags') or [])
                                if isinstance(t, str) and t and t != '<none>:<none>'
                            ]
                            if latest_tag not in cur:
                                cur.append(latest_tag)
                            rec['RepoTags'] = cur
                    dk_state.write_text(json.dumps(st_live, indent=2), encoding='utf-8')
        return orig_append_jsonl_fsync(path, rows)

    monkeypatch.setattr(agent, 'append_jsonl_fsync', _attach_latest_during_delete_intent)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='docker', older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []

    st_after = json.loads(dk_state.read_text(encoding='utf-8'))
    # ONLY the clean single-tagged control image was removed!
    assert st_after['removed_images'] == [img_tagged_clean['Id']]
    # `docker image rm` was called ONLY for the two tagged images that reached delete intent
    # (`img_tagged_intent_race` and `img_tagged_clean`) — NEVER for any dangling or untagged image!
    assert st_after['image_rm_argvs'] == [
        ['--no-prune', img_tagged_intent_race['Id']],
        ['--no-prune', img_tagged_clean['Id']],
    ], st_after['image_rm_argvs']
    assert intent_image_ids == [img_tagged_intent_race['Id'], img_tagged_clean['Id']], intent_image_ids
    for forbidden_img in (
        img_dangling_empty, img_dangling_none, img_dangling_null,
        img_dangling_forced_managed, img_untagged_mid_apply,
    ):
        assert forbidden_img['Id'] not in intent_image_ids
        assert all(forbidden_img['Id'] not in argv for argv in st_after['image_rm_argvs'])

    # `img_tagged_intent_race` MUST survive with its newly attached `:latest` tag intact!
    remaining_by_id = {rec['Id']: rec for rec in st_after['images']}
    assert set(remaining_by_id) == {
        img_dangling_empty['Id'], img_dangling_none['Id'], img_dangling_null['Id'],
        img_dangling_forced_managed['Id'], img_untagged_mid_apply['Id'],
        img_tagged_intent_race['Id'],
    }
    assert latest_tag in remaining_by_id[img_tagged_intent_race['Id']]['RepoTags']
    assert 'cuteafd-ergo-intent-race:v1' in remaining_by_id[img_tagged_intent_race['Id']]['RepoTags']

    kept_apply = {k.get('id'): k['reasons'] for k in rep_a['hosts'][0]['kept'] if k.get('kind') == 'docker_image'}
    assert kept_apply[img_dangling_empty['Id']] == ['dangling_requires_writer_exclusion']
    assert kept_apply[img_dangling_none['Id']] == ['dangling_requires_writer_exclusion']
    assert kept_apply[img_dangling_null['Id']] == ['dangling_requires_writer_exclusion']
    assert 'rechecked:dangling_requires_writer_exclusion' in kept_apply[img_dangling_forced_managed['Id']]
    assert any(
        r.startswith('rechecked:image_tags_changed_since_plan:cuteafd-ergo-first-tag:v1')
        for r in kept_apply[img_dangling_forced_managed['Id']]
    ), kept_apply[img_dangling_forced_managed['Id']]
    assert 'rechecked:dangling_requires_writer_exclusion' in kept_apply[img_untagged_mid_apply['Id']]
    assert kept_apply[img_tagged_intent_race['Id']] == ['docker_image_rm_conflict:multiple_references']

    audit_rows = [json.loads(line) for line in (root / 'cache-gc-audit.jsonl').read_text().splitlines()]
    race_result = next(
        r for r in audit_rows
        if r.get('event') == 'gc.delete_result'
        and r.get('kind') == 'docker_image'
        and r.get('image_id') == img_tagged_intent_race['Id']
    )
    assert race_result['result'] == 'skipped'
    assert race_result['skip_reason'] == 'docker_image_rm_conflict:multiple_references'
    assert race_result['no_prune'] is True
    assert race_result['rm_target'] == img_tagged_intent_race['Id']


# ------------------------- #1048 Multi-Host Spark GC Gaps G1-G9 Tests -------------------------


def test_g1_script_scanner_docstrings_multivar_remote_docker_and_bare_py_args(cluster):
    """#1048 G1 + Review #3633 IMPORTANT 6:
    - Python docstrings do NOT trigger script scan failures.
    - Multi-variable shell paths (`$J/$K/spark2-card.sh`) expand and scan cleanly.
    - Remote SSH `docker run -v $R/kits/$KIT:/h:ro ... python3 /h/mem-spark.py` does not fail on
      missing remote host path while skipping the container mount cleanly.
    - Space-joined `env TREES=a b /.../card2.sh 0 3000 gate_bits2.py` & `pytest-gpu.sh <snap> tests/...py`
      resolve their existing scripts cleanly.
    - Missing bare `.py` args after a resolved `.sh` wrapper AND missing slash-relative `.py`
      string literals are NEVER silently dropped: they record `missing_scoped_py`, which stays
      cluster-wide fail-closed (never narrowed on an advisory lock alone, protecting active item &
      unattributed slots on all hosts while still allowing closed-item-attributed slots to reclaim).
    - Real unreadable FIFOs and real missing `.sh` wrappers STILL fail closed cluster-wide!"""
    state_dir = cluster['raptor_cache'].parent
    work_dir = state_dir / 'work/data/2026/12/20/g1-test'
    kit_dir = work_dir / 'kit-v1'
    snap_dir = work_dir / 'snap-a1'
    (snap_dir / 'tests/gemm').mkdir(parents=True, exist_ok=True)
    kit_dir.mkdir(parents=True, exist_ok=True)

    # 1. Python script with docstrings + real WIP token (0 failures when no missing slash-relative .py literal).
    gate_py = work_dir / 'gate_bits2.py'
    gate_py.write_text(
        '"""Gate helper referencing frozen-card-7/mem.py and tests/_reference/fitq_trellis.py."""\n'
        'def run():\n'
        '    """Docstring mentioning other/missing.py."""\n'
        '    return "wip-g1-py-alive"\n',
        encoding='utf-8',
    )
    # Python script with a missing slash-relative .py literal -> MUST record `missing_scoped_py`!
    gate_missing_lit_py = work_dir / 'gate_missing_lit.py'
    gate_missing_lit_py.write_text(
        'import os\n'
        'def run(a):\n'
        '    p = os.path.join(a.ref, "tests/_reference/fitq_trellis.py")\n'
        '    return "wip-g1-py-alive", p\n',
        encoding='utf-8',
    )
    card2_sh = work_dir / 'card2.sh'
    card2_sh.write_text('#!/usr/bin/env bash\npython3 "$3"\n', encoding='utf-8')

    # 2. Multi-var wrapper calling remote SSH docker with mount that only exists on remote host.
    spark2_card = kit_dir / 'spark2-card.sh'
    spark2_card.write_text(
        '#!/usr/bin/env bash\n'
        'R=/nonexistent/remote/root\n'
        'KIT=kit-v1\n'
        'docker run --rm -v "$R/kits/$KIT:/h:ro" img python3 /h/mem-spark.py\n',
        encoding='utf-8',
    )
    outer_sh = work_dir / 'outer.sh'
    outer_sh.write_text(
        f'#!/usr/bin/env bash\nJ={work_dir}\nK=kit-v1\nbash "$J/$K/spark2-card.sh"\n',
        encoding='utf-8',
    )

    # 3. pytest-gpu.sh <snap_dir> ... tests/gemm/test_fitq.py
    pytest_gpu = work_dir / 'pytest-gpu.sh'
    pytest_gpu.write_text('#!/usr/bin/env bash\nexec pytest "$@"\n', encoding='utf-8')
    (snap_dir / 'tests/gemm/test_fitq.py').write_text('x = "wip-g1-snap-alive"\n', encoding='utf-8')

    roots = (cluster['repo'], state_dir)

    toks1, _p1, fails1 = agent._extract_wip_tokens_and_paths_from_job(
        f'env TREES=a b {card2_sh} 0 3000 gate_bits2.py', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails1 == [], fails1
    assert 'wip-g1-py-alive' in toks1

    # Missing bare .py arg after resolved wrapper -> recorded as `missing_scoped_py` (NOT dropped!)
    _t_m1, _p_m1, fails_m1 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {card2_sh} 0 3000 missing_helper.py', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert len(fails_m1) == 1 and fails_m1[0]['reason'] == 'missing_scoped_py', fails_m1

    # Missing slash-relative .py literal inside Python -> recorded as `missing_scoped_py` (NOT dropped!)
    toks_m2, _p_m2, fails_m2 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {card2_sh} 0 3000 gate_missing_lit.py', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert 'wip-g1-py-alive' in toks_m2
    assert len(fails_m2) == 1 and fails_m2[0]['reason'] == 'missing_scoped_py', fails_m2

    # Review #6245 Finding #2: `missing_scoped_py` is unread Python code and MUST NOT be narrowed
    # by an advisory lock (`gpu0` or multi-host cues) — it stays cluster-wide fail-closed (`None`).
    inv = mh.load_cluster_inventory(cluster['config'])
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu0'], command=f'bash {card2_sh} 0 3000 missing_helper.py',
        workdir=str(work_dir), failures=fails_m1,
    ) is None
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu0'], command=f'bash {card2_sh} --sparks ostrich missing_helper.py',
        workdir=str(work_dir), failures=fails_m1,
    ) is None

    # End-to-end DB scoping: job on raptor (gpu0, item #925) with missing_scoped_py protects
    # item #925's slot AND unattributed legacy slots on ALL hosts (both raptor and ostrich),
    # while closed item #863's attributed slot on raptor remains reclaimable!
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    root = cluster['raptor_cache']
    _make_file(root / 'builds/wip-item925/blob', age=age_80h)
    _backdate_tree(root / 'builds/wip-item925', age=age_80h)
    _make_file(root / 'builds/wip-unattr/blob', age=age_80h)
    _backdate_tree(root / 'builds/wip-unattr', age=age_80h)
    _make_file(root / 'builds/wip-closed863/blob', age=age_80h)
    _backdate_tree(root / 'builds/wip-closed863', age=age_80h)
    _make_file(
        root / 'wip-slots/item925/s_925.json', age=age_80h,
        content=json.dumps({'wip_instance': 'item925', 'slot': 's_925', 'item_id': 925}).encode(),
    )
    _make_file(
        root / 'wip-slots/closed863/s_863.json', age=age_80h,
        content=json.dumps({'wip_instance': 'closed863', 'slot': 's_863', 'item_id': 863}).encode(),
    )
    ostrich_cache = cluster['remote_caches']['ostrich']
    _make_file(ostrich_cache / 'builds/wip-ostrich-dead/blob', age=age_80h)
    _backdate_tree(ostrich_cache / 'builds/wip-ostrich-dead', age=age_80h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (925, 't925', 'in_progress', '', 'work/agy/t925')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (863, 't863', 'done', '', 'work/agy/t863')")
    jcols = {r[1] for r in conn.execute('PRAGMA table_info(jobs)').fetchall()}
    if 'item_id' not in jcols:
        conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, locks_json, status, peer_id, item_id) "
        "VALUES (9001, 'duel925', 'peerswarm-job-9001.service', 'raptor', ?, ?, '[\"gpu0\"]', 'running', 'agy', 925)",
        (str(work_dir), f'bash {card2_sh} 0 3000 missing_helper.py'),
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_g1_scope', cluster['tmp'] / 'dk_g1_scope.json', [])
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='raptor,ostrich',
        older_than_hours=24.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=lambda h, p, _t: agent.run_host_agent({**p, 'cache_root': str(cluster['remote_caches'][h]), 'docker_bin': str(fake_dk)}),
        local_runner=agent.run_host_agent, docker_bin=str(fake_dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    by_h = {h['host']: h for h in rep_p['hosts']}
    raptor_cands = {c['rel'] for c in by_h['raptor']['candidates']}
    raptor_kept = {k['rel']: k['reasons'] for k in by_h['raptor']['kept']}
    assert 'builds/wip-closed863' in raptor_cands
    assert 'builds/wip-item925' in raptor_kept
    assert 'builds/wip-unattr' in raptor_kept
    assert any('missing_scoped_py' in r for r in raptor_kept['builds/wip-unattr'])
    ostrich_kept = {k['rel']: k['reasons'] for k in by_h['ostrich']['kept']}
    assert 'builds/wip-ostrich-dead' in ostrich_kept
    assert any('missing_scoped_py' in r for r in ostrich_kept['builds/wip-ostrich-dead'])

    _toks2, _p2, fails2 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {outer_sh}', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails2 == [], fails2

    toks3, _p3, fails3 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {pytest_gpu} {snap_dir} tests/gemm/test_fitq.py', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert fails3 == [], fails3
    assert 'wip-g1-snap-alive' in toks3

    # Fail-closed checks MUST still fire on real missing .sh and unreadable FIFO!
    _t4, _p4, fails4 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {work_dir}/definitely-missing.sh', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert len(fails4) == 1 and fails4[0]['reason'] == 'missing', fails4
    assert mh._infer_coordinator_job_scope_hosts(
        inv, jlocks=['gpu0'], command=f'bash {work_dir}/definitely-missing.sh',
        workdir=str(work_dir), failures=fails4,
    ) is None

    fifo_sh = work_dir / 'unreadable.sh'
    os.mkfifo(fifo_sh)
    _t5, _p5, fails5 = agent._extract_wip_tokens_and_paths_from_job(
        f'bash {fifo_sh}', str(work_dir), roots, allow_agent_scratch=True,
    )
    assert len(fails5) == 1 and fails5[0]['reason'] == 'non_regular', fails5


def test_g2_clone_base_self_deadlock_dead_cycles_closed_reviews_and_fleet_wip_slots_meta(cluster):
    """#1048 G2 + Review #3633 IMPORTANT 4:
    - Intra-root `cloned_from` does not self-deadlock a dead `wip-<inst>` root.
    - Pure dead cross-root clone cycles (`cycA <-> cycB`, both >48h) are broken and reclaimed,
      while a cycle touching any live/recent root (`cycLive <1h <-> cycOld >48h`) stays protected!
    - Stale `changes_requested` reviews on `done` items no longer keep dead WIP roots alive,
      while reviews on open items still protect!
    - Single-host (`--hosts local`) REFUSES to prune fleet-wide `wip-slots/*.json` metadata
      (`protected: wip_slot_meta_requires_fleet_plan`).
    - Fleet-wide (`--hosts all`) prunes `wip-slots/deadmeta/s1.json` + empty subdir ONLY when ALL
      hosts succeed AND NO Spark has `wip-deadmeta`, while keeping `wip-slots/remote1/s1.json` when
      a Spark still has `builds/wip-remote1` or a stopped container for `remote1`, and refusing to
      prune if any Spark is skipped/busy!
    - Apply-time re-check skips deleting `wip-slots/<inst>/*.json` when local `builds/wip-<inst>`
      deletion was skipped or failed!"""
    root = cluster['raptor_cache']
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    age_1h = FIXED_NOW.timestamp() - 1.0 * 3600.0

    # 1. Intra-root self-clone deadlock: wip-self/slots/s2 clones self:s1.
    _make_file(root / 'builds/wip-self/slots/s1/coordinator/META.json', age=age_80h, content=b'{"slot":"s1"}')
    _make_file(root / 'builds/wip-self/slots/s2/coordinator/META.json', age=age_80h, content=b'{"slot":"s2","cloned_from":"self:s1"}')
    _backdate_tree(root / 'builds/wip-self', age=age_80h)

    # 2. Pure dead cross-root clone cycle: cycA <-> cycB (both >72h).
    _make_file(root / 'builds/wip-cyca/slots/sa/coordinator/META.json', age=age_80h, content=b'{"slot":"sa","cloned_from":"cycb:sb"}')
    _make_file(root / 'builds/wip-cycb/slots/sb/coordinator/META.json', age=age_80h, content=b'{"slot":"sb","cloned_from":"cyca:sa"}')
    _backdate_tree(root / 'builds/wip-cyca', age=age_80h)
    _backdate_tree(root / 'builds/wip-cycb', age=age_80h)

    # 3. Live cross-root clone dependency: cycLive (<1h) clones cycOld (>72h) -> BOTH stay protected!
    _make_file(root / 'builds/wip-cycold/slots/so/coordinator/META.json', age=age_80h, content=b'{"slot":"so","cloned_from":"cyclive:sl"}')
    _make_file(root / 'builds/wip-cyclive/slots/sl/coordinator/META.json', age=age_1h, content=b'{"slot":"sl","cloned_from":"cycold:so"}')
    _backdate_tree(root / 'builds/wip-cycold', age=age_80h)
    _backdate_tree(root / 'builds/wip-cyclive', age=age_1h)

    # 4. Dead WIP root referenced ONLY by a stale changes_requested review on a DONE item (#852),
    #    vs one referenced by a changes_requested review on an OPEN item (#853).
    _make_file(root / 'builds/wip-done852/blob', age=age_80h)
    _backdate_tree(root / 'builds/wip-done852', age=age_80h)
    _make_file(root / 'builds/wip-open853/blob', age=age_80h)
    _backdate_tree(root / 'builds/wip-open853', age=age_80h)

    # 5. Stale vs protected wip-slots/*.json metadata files (distinct slot names).
    _make_file(
        root / 'wip-slots/deadmeta/s_dead.json', age=age_80h,
        content=json.dumps({'wip_instance': 'deadmeta', 'slot': 's_dead', 'item_id': 852}).encode(),
    )
    _make_file(
        root / 'wip-slots/remote1/s_rem1.json', age=age_80h,
        content=json.dumps({'wip_instance': 'remote1', 'slot': 's_rem1', 'item_id': 852}).encode(),
    )
    _make_file(
        root / 'wip-slots/recentmeta/s_rec.json', age=age_1h,
        content=json.dumps({'wip_instance': 'recentmeta', 'slot': 's_rec', 'item_id': 852}).encode(),
    )
    _make_file(
        root / 'wip-slots/openmeta/s_open.json', age=age_80h,
        content=json.dumps({'wip_instance': 'openmeta', 'slot': 's_open', 'item_id': 853}).encode(),
    )
    _backdate_tree(root / 'wip-slots/deadmeta', age=age_80h)
    _backdate_tree(root / 'wip-slots/remote1', age=age_80h)
    _backdate_tree(root / 'wip-slots/openmeta', age=age_80h)

    # Put builds/wip-remote1 on ostrich so remote1 MUST NOT have its wip-slots metadata pruned on raptor!
    _make_file(cluster['remote_caches']['ostrich'] / 'builds/wip-remote1/slots/s_rem1/blob', age=age_80h)
    _backdate_tree(cluster['remote_caches']['ostrich'] / 'builds/wip-remote1', age=age_80h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (852, 't852', 'done', '', 'work/agy/done852')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (853, 't853', 'in_progress', '', 'work/agy/open853')")
    rcols = {r[1] for r in conn.execute('PRAGMA table_info(reviews)').fetchall()}
    if 'item_id' not in rcols:
        conn.execute('ALTER TABLE reviews ADD COLUMN item_id INTEGER')
    conn.execute(
        "INSERT INTO reviews (id, status, artifact_path, branch, item_id) "
        "VALUES (3141, 'changes_requested', '', 'wip-done852', 852)"
    )
    conn.execute(
        "INSERT INTO reviews (id, status, artifact_path, branch, item_id) "
        "VALUES (3142, 'changes_requested', '', 'wip-open853', 853)"
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_g2', cluster['tmp'] / 'dk_g2.json', [])
    # Part A: Single-host (`hosts_spec='local'`) reclaims local dead WIP roots, but REFUSES to prune wip-slots!
    ec_loc, rep_loc = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        older_than_hours=24.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_loc == 0, rep_loc
    assert rep_loc['hosts'][0]['errors'] == []
    assert not (root / 'builds/wip-self').exists()
    assert not (root / 'builds/wip-cyca').exists()
    assert not (root / 'builds/wip-cycb').exists()
    assert not (root / 'builds/wip-done852').exists()
    assert (root / 'builds/wip-cycold').is_dir()
    assert (root / 'builds/wip-cyclive').is_dir()
    assert (root / 'builds/wip-open853').is_dir()
    # wip-slots MUST NOT be pruned on a single-host run!
    assert (root / 'wip-slots/deadmeta/s_dead.json').is_file()
    assert (root / 'wip-slots/remote1/s_rem1.json').is_file()
    kept_loc = {k['rel']: k['reasons'] for k in rep_loc['hosts'][0]['kept']}
    assert 'protected: wip_slot_meta_requires_fleet_plan' in kept_loc['wip-slots/deadmeta/s_dead.json']

    # Part B: Fleet-wide (`hosts_spec='all'`) with one unreachable/error Spark MUST still fail closed!
    inv = mh.load_cluster_inventory(cluster['config'])
    all_remote_caches = dict(cluster['remote_caches'])
    for h in inv.host_order:
        if h != 'raptor' and h not in all_remote_caches:
            rc = cluster['tmp'] / f'remote_{h}' / 'caches'
            rc.mkdir(parents=True, exist_ok=True)
            all_remote_caches[h] = rc

    def run_fleet_one_error(host: str, payload: dict, timeout: int) -> dict:
        if host == 'emu':
            return {'host': host, 'role': payload['role'], 'status': 'unreachable', 'exit_code': 1, 'error': 'ssh down'}
        return agent.run_host_agent({**payload, 'cache_root': str(all_remote_caches[host]), 'docker_bin': str(fake_dk)})

    ec_part, rep_part = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='all',
        older_than_hours=24.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_fleet_one_error, local_runner=agent.run_host_agent,
        docker_bin=str(fake_dk), pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    raptor_part = next(h for h in rep_part['hosts'] if h['host'] == 'raptor')
    assert not any(c['rel'] == 'wip-slots/deadmeta/s_dead.json' for c in raptor_part['candidates'])

    # Part C: Complete fleet-wide (`hosts_spec='all'`) where all hosts succeed:
    # - `deadmeta` (absent everywhere) IS pruned + empty subdir removed!
    # - `remote1` (still present on ostrich!) STAYS protected on raptor!
    # - `skiproot` (present on raptor, touched between plan & apply) -> root skipped AND meta NOT deleted!
    _make_file(root / 'builds/wip-skiproot/blob', age=age_80h)
    _backdate_tree(root / 'builds/wip-skiproot', age=age_80h)
    _make_file(
        root / 'wip-slots/skiproot/s_skip.json', age=age_80h,
        content=json.dumps({'wip_instance': 'skiproot', 'slot': 's_skip', 'item_id': 852}).encode(),
    )
    _backdate_tree(root / 'wip-slots/skiproot', age=age_80h)

    def run_fleet_ok(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({**payload, 'cache_root': str(all_remote_caches[host]), 'docker_bin': str(fake_dk)})

    plan_fleet = cluster['tmp'] / 'g2_fleet_plan.json'
    ec_fp, rep_fp = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='all',
        older_than_hours=24.0, allow_busy=True, apply=False, plan_out=plan_fleet, now_utc=FIXED_NOW,
        remote_runner=run_fleet_ok, local_runner=agent.run_host_agent,
        docker_bin=str(fake_dk), pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_fp == 0, rep_fp
    raptor_fp = next(h for h in rep_fp['hosts'] if h['host'] == 'raptor')
    fp_cands = {c['rel'] for c in raptor_fp['candidates']}
    fp_kept = {k['rel']: k['reasons'] for k in raptor_fp['kept']}
    assert 'wip-slots/deadmeta/s_dead.json' in fp_cands
    assert 'wip-slots/skiproot/s_skip.json' in fp_cands
    assert 'protected: remote_host_wip_exists:remote1' in fp_kept['wip-slots/remote1/s_rem1.json']

    # Touch builds/wip-skiproot right before apply so its deletion is skipped at apply time!
    _make_file(root / 'builds/wip-skiproot/fresh-touch', age=age_1h)
    ec_fa, rep_fa = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='all',
        older_than_hours=24.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_fleet,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_fleet_ok, local_runner=agent.run_host_agent,
        docker_bin=str(fake_dk), pr_commits_loader=lambda: {},
        driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_fa == 0, rep_fa
    assert not (root / 'wip-slots/deadmeta/s_dead.json').exists()
    assert not (root / 'wip-slots/deadmeta').exists()
    assert (root / 'wip-slots').is_dir()
    assert (root / 'wip-slots/remote1/s_rem1.json').is_file()
    assert (root / 'builds/wip-skiproot/fresh-touch').is_file()
    assert (root / 'wip-slots/skiproot/s_skip.json').is_file()
    assert (root / 'wip-slots/recentmeta/s_rec.json').is_file()
    assert (root / 'wip-slots/openmeta/s_open.json').is_file()


def test_g2_superseded_mutual_clone_cycle_breaks_safely_and_preserves_unsealed(cluster):
    """Review #3633 IMPORTANT 8: Superseded mutual-clone roots (`supcyca <-> supcycb`, both <24h
    old so ONLY superseded early-reclaim applies) recompute `sup_info` with the cycle exemption
    and break cleanly in plan & apply, while a cycle with one unsealed successor stays protected!"""
    root = cluster['raptor_cache']
    age_2h = FIXED_NOW.timestamp() - 2.0 * 3600.0
    rev = 'a' * 40

    def _seal_slot(root_name: str, slot_name: str, *, inst_name: str, cloned_from: str = '', seal: bool = True) -> None:
        rdir = root / 'builds' / root_name / 'slots' / slot_name / 'coordinator'
        rdir.mkdir(parents=True, exist_ok=True)
        meta = {'slot': slot_name, 'wip_instance': inst_name, 'revision': rev}
        if cloned_from:
            meta['cloned_from'] = cloned_from
        raw = json.dumps(meta).encode()
        _make_file(rdir / 'META.json', age=age_2h, content=raw)
        if seal:
            _make_file(rdir / 'FINGERPRINT', age=age_2h, content=(hashlib.sha256(raw).hexdigest() + '\n').encode())
            _make_file(rdir / 'workspace/.cuteafd-source-revision', age=age_2h, content=(rev + '\n').encode())

    # Validly sealed successor slot for the eligible superseded cycle.
    _seal_slot('wip-succ', 'snew', inst_name='succ', seal=True)
    _seal_slot('wip-supcyca', 'sa', inst_name='supcyca', cloned_from='supcycb:sb', seal=True)
    _seal_slot('wip-supcycb', 'sb', inst_name='supcycb', cloned_from='supcyca:sa', seal=True)
    # Ineligible superseded cycle: badcycb's successor `wip-unsealed:sbad` is NOT sealed!
    _seal_slot('wip-unsealed', 'sbad', inst_name='unsealed', seal=False)
    _seal_slot('wip-badcyca', 'ba', inst_name='badcyca', cloned_from='badcycb:bb', seal=True)
    _seal_slot('wip-badcycb', 'bb', inst_name='badcycb', cloned_from='badcyca:ba', seal=True)
    for d in ('wip-succ', 'wip-supcyca', 'wip-supcycb', 'wip-unsealed', 'wip-badcyca', 'wip-badcycb'):
        _backdate_tree(root / 'builds' / d, age=age_2h)

    for inst, slot, s_inst, s_slot in (
        ('supcyca', 'sa', 'succ', 'snew'),
        ('supcycb', 'sb', 'succ', 'snew'),
        ('badcyca', 'ba', 'succ', 'snew'),
        ('badcycb', 'bb', 'unsealed', 'sbad'),
    ):
        _make_file(
            root / 'wip-slots' / inst / f'{slot}.json', age=age_2h,
            content=json.dumps({
                'wip_instance': inst, 'slot': slot, 'item_id': 852,
                'superseded_by': {'wip_instance': s_inst, 'slot': s_slot, 'revision': rev},
            }).encode(),
        )
    _make_file(
        root / 'wip-slots/succ/snew.json', age=age_2h,
        content=json.dumps({'wip_instance': 'succ', 'slot': 'snew', 'item_id': 852}).encode(),
    )

    conn = sqlite3.connect(str(cluster['db']))
    jcols = {r[1] for r in conn.execute('PRAGMA table_info(jobs)').fetchall()}
    if 'item_id' not in jcols:
        conn.execute('ALTER TABLE jobs ADD COLUMN item_id INTEGER')
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (852, 't852', 'done', '', 'work/agy/done852')")
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_g2_sup', cluster['tmp'] / 'dk_g2_sup.json', [])
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        older_than_hours=24.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    # Eligible superseded mutual-clone cycle broke and was reclaimed cleanly!
    assert not (root / 'builds/wip-supcyca').exists()
    assert not (root / 'builds/wip-supcycb').exists()
    # Successor and one-side-unsealed cycle stayed protected!
    assert (root / 'builds/wip-succ').is_dir()
    assert (root / 'builds/wip-badcyca').is_dir()
    assert (root / 'builds/wip-badcycb').is_dir()


def test_g3_ad_hoc_top_level_cache_dirs_scoped_to_sparks_72h_closed_item_and_content_guards(cluster):
    """#1048 G3 + Review #3633 BLOCKER 1:
    - Excluded on coordinator (`raptor`) and quant host (`maxq`) so controller scratch/venv/exports
      are NEVER touched by Clean All (`--older-than-hours 3`).
    - On remote Sparks (`cassowary`), enforces hard `>= 72h` minimum (71h kept even at `older_than_hours=3`),
      requires an embedded verified closed item ID (names without one like `codex-old-run`, `tmp.26060`,
      `venv-ml` are kept), and refuses directories containing `*.safetensors`, model cards/metadata
      (`README.md`, `config.json`, `cuteafd.json`, `tokenizer.json`), venvs (`pyvenv.cfg`), or
      SparkNest seals (`.sparknest*`, `PROGRAMS.json`, `INPUTS.json`, `ACTIVE.json`) even with a closed ID!"""
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    age_71h = FIXED_NOW.timestamp() - 71.0 * 3600.0
    raptor_root = cluster['raptor_cache']
    spark_root = cluster['remote_caches']['cassowary']
    maxq_root = cluster['remote_caches']['maxq']

    # Raptor and maxq ad-hoc dir with closed item ID >72h -> MUST STILL BE EXCLUDED!
    for host_root in (raptor_root, maxq_root):
        _make_file(host_root / 'claude-qwen863-arm/out.bin', age=age_80h, content=b'x' * 4096)
        _backdate_tree(host_root / 'claude-qwen863-arm', age=age_80h)

    # Spark reclaimable ad-hoc dir: closed item #863, >72h, plain build scratch.
    _make_file(spark_root / 'claude-qwen863-arm/out.bin', age=age_80h, content=b'x' * 8192)
    _backdate_tree(spark_root / 'claude-qwen863-arm', age=age_80h)

    # Spark protected ad-hoc dirs:
    # - 71h old (< 72h floor even with Clean All older_than_hours=3!)
    _make_file(spark_root / 'claude-qwen863-too-young/out.bin', age=age_71h)
    _backdate_tree(spark_root / 'claude-qwen863-too-young', age=age_71h)
    # - No closed item ID (`codex-old-run`, `tmp.26060`, `venv-312`)
    for no_id in ('codex-old-run', 'tmp.26060', 'venv-312', 'unknown-99999'):
        _make_file(spark_root / no_id / 'out.bin', age=age_80h)
        _backdate_tree(spark_root / no_id, age=age_80h)
    # - Closed item ID #287 / #863 BUT holding model weights, model card, checkpoint metadata, venv, or SparkNest seal!
    guarded_markers = {
        'exl3-trellis-opt-287': 'sub/model-00001-of-00002.safetensors',
        'qwen863-card': 'README.md',
        'qwen863-cfg': 'config.json',
        'qwen863-cuteafd': 'cuteafd.json',
        'qwen863-tok': 'tokenizer.json',
        'qwen863-seal': '.sparknest-seal',
        'qwen863-programs': 'PROGRAMS.json',
        'qwen863-inputs': 'INPUTS.json',
        'qwen863-active': 'ACTIVE.json',
        'qwen863-venv': 'pyvenv.cfg',
    }
    for dname, rel_marker in guarded_markers.items():
        _make_file(spark_root / dname / rel_marker, age=age_80h, content=b'keep')
        _backdate_tree(spark_root / dname, age=age_80h)
    # - Shared stores & open item #1017
    for protected_name in ('ruff', 'uv', 'placement-sets', 'kache', 'nemo1017-sm121'):
        _make_file(spark_root / protected_name / 'keep.bin', age=age_80h)
        _backdate_tree(spark_root / protected_name, age=age_80h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (1017, 't1017', 'in_progress', '', 'work/claude/nemo1017')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (863, 't863', 'done', '', 'work/claude/qwen863')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (287, 't287', 'done', '', 'work/claude/exl3-287')")
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_g3', cluster['tmp'] / 'dk_g3.json', [])
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_root, config_path=cluster['config'], hosts_spec='raptor,maxq,cassowary',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
        remote_runner=lambda h, p, _t: agent.run_host_agent({
            **p, 'cache_root': str(cluster['remote_caches'][h]), 'docker_bin': str(fake_dk),
        }),
        local_runner=agent.run_host_agent, docker_bin=str(fake_dk),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    # Reclaimed ONLY on Spark for closed item #863 >72h without protected markers!
    assert not (spark_root / 'claude-qwen863-arm').exists()
    # Raptor and maxq untouched!
    assert (raptor_root / 'claude-qwen863-arm/out.bin').is_file()
    assert (maxq_root / 'claude-qwen863-arm/out.bin').is_file()
    # All guarded Spark dirs untouched!
    assert (spark_root / 'claude-qwen863-too-young/out.bin').is_file()
    for no_id in ('codex-old-run', 'tmp.26060', 'venv-312', 'unknown-99999'):
        assert (spark_root / no_id / 'out.bin').is_file(), no_id
    for dname, rel_marker in guarded_markers.items():
        assert (spark_root / dname / rel_marker).is_file(), dname
    for protected_name in ('ruff', 'uv', 'placement-sets', 'kache', 'nemo1017-sm121'):
        assert (spark_root / protected_name / 'keep.bin').is_file(), protected_name


@pytest.mark.usefixtures("isolated_docker_build_scan")
def test_g4_golden_labels_qual_ds41rt_guards_controller_pids_and_untag_image_protections(cluster):
    """#1048 G4 + Review #3633 IMPORTANT 5 & NIT 9:
    - `golden-*` containers MUST carry the `cuteafd.golden-run` Docker label; unlabeled `golden-*`
      containers are never classified or touched.
    - `cuteafd-*-qualification` and `ds41rt-*` are NOT marked stale wholesale: they enforce >=168h
      (7d) age + CuteAFD label / superseded-by-newer checks.
    - `:pinned-<sha>-<pid>` uses controller (`raptor`) `live_pids` (failing closed on remote hosts
      when `live_pids` is unavailable OR whenever any `wip.sh` runs on `raptor`).
    - Alias-only `:pinned-*` untagging honors image-level protections (age >= 48h, surviving
      containers using the image by ID, image-level pins, image-level active_refs)."""
    root = cluster['raptor_cache']
    old_8d = (FIXED_NOW - dt.timedelta(days=8)).strftime('%Y-%m-%dT%H:%M:%SZ')
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')
    fresh_6h = (FIXED_NOW - dt.timedelta(hours=6)).strftime('%Y-%m-%dT%H:%M:%SZ')

    img_golden_dead = {
        'Id': 'sha256:' + '41' * 32,
        'RepoTags': ['cuteafd-dsv41-qualification:20261201'],
        'RepoDigests': [], 'Created': old_8d, 'Parent': '', 'Size': 25_000_000_000,
        'Config': {'Labels': {'cuteafd.qualification': 'dsv41'}},
    }
    img_qual_unlabeled_sole = {
        'Id': 'sha256:' + '46' * 32,
        'RepoTags': ['cuteafd-solo-qualification:v1'],
        'RepoDigests': [], 'Created': old_8d, 'Parent': '', 'Size': 5_000_000_000,
    }
    img_qual_young_3d = {
        'Id': 'sha256:' + '47' * 32,
        'RepoTags': ['cuteafd-dsv41-qualification:20261207'],
        'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 5_000_000_000,
        'Config': {'Labels': {'cuteafd.qualification': 'dsv41'}},
    }
    img_ds41rt_old_labeled = {
        'Id': 'sha256:' + '42' * 32,
        'RepoTags': ['ds41rt-spark-expert:old-sha'],
        'RepoDigests': [], 'Created': old_8d, 'Parent': '', 'Size': 8_000_000_000,
        'Config': {'Labels': {'cuteafd.runtime': 'ds41rt'}},
    }
    img_ds41rt_latest = {
        'Id': 'sha256:' + '43' * 32,
        'RepoTags': ['ds41rt-spark-expert:latest'],
        'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 8_000_000_000,
    }
    img_ds41rt_unlabeled = {
        'Id': 'sha256:' + '48' * 32,
        'RepoTags': ['ds41rt-external:v1'],
        'RepoDigests': [], 'Created': old_8d, 'Parent': '', 'Size': 4_000_000_000,
    }
    img_dev_latest_with_pins = {
        'Id': 'sha256:' + '44' * 32,
        'RepoTags': [
            'cuteafd-coordinator-dev:latest',
            'cuteafd-coordinator-dev:pinned-abc12345-999999',
            'cuteafd-coordinator-dev:pinned-def67890-111111',
        ],
        'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 12_000_000_000,
    }
    img_dev_stale_with_dead_pin = {
        'Id': 'sha256:' + '45' * 32,
        'RepoTags': [
            'cuteafd-coordinator-dev:tc-000000000000',
            'cuteafd-coordinator-dev:pinned-deadbeef-888888',
        ],
        'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 10_000_000_000,
    }
    # Image-level protected multi-tag images: young (<48h) AND container-mounted (by ID)!
    img_dev_young_with_dead_pin = {
        'Id': 'sha256:' + '49' * 32,
        'RepoTags': [
            'cuteafd-spark-expert-dev:latest',
            'cuteafd-spark-expert-dev:pinned-11223344-999999',
        ],
        'RepoDigests': [], 'Created': fresh_6h, 'Parent': '', 'Size': 12_000_000_000,
    }
    img_dev_inuse_with_dead_pin = {
        'Id': 'sha256:' + '4a' * 32,
        'RepoTags': [
            'cuteafd-spark-expert-dev:tc-ffffffffffff',
            'cuteafd-spark-expert-dev:pinned-55667788-999999',
        ],
        'RepoDigests': [], 'Created': old_72h, 'Parent': '', 'Size': 12_000_000_000,
    }

    c_golden_old = _container_obj(
        'a' * 64, 'golden-old-eval', running=False, status='exited',
        created=old_8d, started=old_8d, finished=old_8d,
        image_id=img_golden_dead['Id'], image_ref='cuteafd-dsv41-qualification:20261201',
        labels={'cuteafd.golden-run': 'old-eval/arm'},
    )
    c_golden_unlabeled = _container_obj(
        'd' * 64, 'golden-unlabeled-user', running=False, status='exited',
        created=old_8d, started=old_8d, finished=old_8d,
    )
    c_golden_fresh = _container_obj(
        'b' * 64, 'golden-fresh-eval', running=False, status='exited',
        created=fresh_6h, started=fresh_6h, finished=fresh_6h,
        labels={'cuteafd.golden-run': 'fresh-eval/arm'},
    )
    c_golden_running = _container_obj(
        'c' * 64, 'golden-live-eval', running=True, status='running',
        created=old_72h, started=old_72h,
        image_id=img_dev_inuse_with_dead_pin['Id'],
        labels={'cuteafd.golden-run': 'live-eval/arm'},
    )

    dk_state = cluster['tmp'] / 'dk_g4.json'
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_g4_bin', dk_state,
        [c_golden_old, c_golden_unlabeled, c_golden_fresh, c_golden_running],
        images=[
            img_golden_dead, img_qual_unlabeled_sole, img_qual_young_3d,
            img_ds41rt_old_labeled, img_ds41rt_latest, img_ds41rt_unlabeled,
            img_dev_latest_with_pins, img_dev_stale_with_dead_pin,
            img_dev_young_with_dead_pin, img_dev_inuse_with_dead_pin,
        ],
    )

    # 1. Verify controller wip.sh active OR missing remote live_pids fails closed on ALL :pinned-* tags!
    res_wip_active = agent.run_host_agent({
        'host': 'ostrich', 'role': 'spark-rank-0', 'is_remote': True,
        'mode': 'plan', 'cleanup_class': 'docker', 'older_than_hours': 48.0,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'cache_root': str(cluster['remote_caches']['ostrich']),
        'docker_bin': str(fake_dk), 'current_dev_toolchain': 'ffffffffffff',
        'live_pids': [111111], 'controller_wip_sh_active': True,
    })
    assert res_wip_active['status'] == 'ok'
    assert not any(c['kind'] == 'docker_image_tag' for c in res_wip_active['candidates'])

    res_no_pids = agent.run_host_agent({
        'host': 'ostrich', 'role': 'spark-rank-0', 'is_remote': True,
        'mode': 'plan', 'cleanup_class': 'docker', 'older_than_hours': 48.0,
        'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'cache_root': str(cluster['remote_caches']['ostrich']),
        'docker_bin': str(fake_dk), 'current_dev_toolchain': 'ffffffffffff',
        'live_pids': None, 'controller_wip_sh_active': False,
    })
    assert res_no_pids['status'] == 'ok'
    assert not any(c['kind'] == 'docker_image_tag' for c in res_no_pids['candidates'])

    # 2. Normal multi-host run passing controller live_pids=[111111] via live_pids_loader.
    def run_with_tc(payload: dict) -> dict:
        return agent.run_host_agent({**payload, 'current_dev_toolchain': 'ffffffffffff'})

    plan_path = cluster['tmp'] / 'g4_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', no_kache=True, older_than_hours=48.0, allow_busy=True,
        apply=False, plan_out=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], live_pids_loader=lambda: ([111111], []),
        docker_bin=str(fake_dk), local_runner=run_with_tc,
    )
    assert ec_p == 0, rep_p
    cands = rep_p['hosts'][0]['candidates']
    assert any(c['kind'] == 'wip_container' and c['target'] == 'golden-old-eval' for c in cands)
    assert not any(c['target'] == 'golden-unlabeled-user' for c in cands)
    assert any(c['kind'] == 'docker_image_tag' and c['target'] == 'cuteafd-coordinator-dev:pinned-abc12345-999999' for c in cands)
    assert any(c['kind'] == 'docker_image_tag' and c['target'] == 'cuteafd-coordinator-dev:pinned-deadbeef-888888' for c in cands)
    assert not any(c['target'] == 'cuteafd-coordinator-dev:pinned-def67890-111111' for c in cands)
    # Image-level protected images (<48h AND used-by-container) MUST NOT have their :pinned-* tags untagged!
    assert not any(c['target'] == 'cuteafd-spark-expert-dev:pinned-11223344-999999' for c in cands)
    assert not any(c['target'] == 'cuteafd-spark-expert-dev:pinned-55667788-999999' for c in cands)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='all', no_kache=True, older_than_hours=48.0, allow_busy=True,
        apply=True, actor='agy', plan_in=plan_path, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], live_pids_loader=lambda: ([111111], []),
        docker_bin=str(fake_dk), local_runner=run_with_tc,
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []

    st = json.loads(dk_state.read_text(encoding='utf-8'))
    assert st['removed'] == ['a' * 64]
    assert {c['Id'] for c in st['containers']} == {'b' * 64, 'c' * 64, 'd' * 64}
    assert set(st['removed_images']) == {
        img_golden_dead['Id'], img_ds41rt_old_labeled['Id'], img_dev_stale_with_dead_pin['Id'],
    }
    remaining_imgs = {i['Id']: i for i in st['images']}
    assert set(remaining_imgs.keys()) == {
        img_qual_unlabeled_sole['Id'], img_qual_young_3d['Id'],
        img_ds41rt_latest['Id'], img_ds41rt_unlabeled['Id'],
        img_dev_latest_with_pins['Id'],
        img_dev_young_with_dead_pin['Id'], img_dev_inuse_with_dead_pin['Id'],
    }
    # `:latest` and live-PID `:pinned-*` survived while dead `:pinned-abc12345-999999` was untagged!
    assert remaining_imgs[img_dev_latest_with_pins['Id']]['RepoTags'] == [
        'cuteafd-coordinator-dev:latest',
        'cuteafd-coordinator-dev:pinned-def67890-111111',
    ]
    # Protected young & container-in-use images kept their `:pinned-*` tags intact!
    assert 'cuteafd-spark-expert-dev:pinned-11223344-999999' in remaining_imgs[img_dev_young_with_dead_pin['Id']]['RepoTags']
    assert 'cuteafd-spark-expert-dev:pinned-55667788-999999' in remaining_imgs[img_dev_inuse_with_dead_pin['Id']]['RepoTags']


def test_g5_g6_g8_remote_tmp_nogit_tasks_work_scratch_and_legacy_cache_sweep(cluster):
    """#1048 G5/G6/G8 + Review #3633 BLOCKER 1 & IMPORTANT 7:
    - Enforces hard >=72h class minimum on G6 remote NOGIT `peers/*/tasks/*` and G8 legacy
      `~/.cache/cuteafd/{builds,wip-run}` even under Clean All (`older_than_hours=3`).
    - Refuses G6 remote NOGIT task snapshots containing `*.safetensors`, model checkpoint files,
      SparkNest seals, or active/unpulled job artifacts (`*.exit`, `job-*.log`).
    - Excludes legacy `builds/wip-*` owner dirs from generic `legacy_build` (both scan and
      containment) and enforces surviving-container checks on legacy `wip-run/<inst>`.
    - Never touches `fidelity/`, `.git` worktrees, open-item dirs, non-CuteAFD `/tmp`, or symlinks."""
    tmp = cluster['tmp']
    remote_state = tmp / 'remote_spark_repo' / 'peerswarm.state'
    remote_cache = remote_state / 'caches'
    remote_cache.mkdir(parents=True, exist_ok=True)
    remote_tmp = tmp / 'fake_remote_tmp'
    remote_tmp.mkdir(parents=True, exist_ok=True)
    legacy_root = tmp / 'fake_legacy_cache'
    legacy_root.mkdir(parents=True, exist_ok=True)

    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    age_71h = FIXED_NOW.timestamp() - 71.0 * 3600.0
    age_12h = FIXED_NOW.timestamp() - 12.0 * 3600.0

    # G5: /tmp scratch
    _make_file(remote_tmp / 'duel-898-old/a.bin', age=age_80h)
    _backdate_tree(remote_tmp / 'duel-898-old', age=age_80h)
    _make_file(remote_tmp / 'nemochonk-aot-old/b.bin', age=age_80h)
    _backdate_tree(remote_tmp / 'nemochonk-aot-old', age=age_80h)
    _make_file(remote_tmp / 'duel-fresh-30h/c.bin', age=age_12h)
    _backdate_tree(remote_tmp / 'duel-fresh-30h', age=age_12h)
    _make_file(remote_tmp / 'unrelated-user-dir/d.bin', age=age_80h)
    _backdate_tree(remote_tmp / 'unrelated-user-dir', age=age_80h)
    os.symlink(remote_tmp / 'unrelated-user-dir', remote_tmp / 'duel-symlink-trap')

    # G6: remote NOGIT peers/*/tasks/* (>=72h, no checkpoints/seals/job artifacts!)
    _make_file(remote_state / 'peers/claude/tasks/old-snapshot/src.rs', age=age_80h)
    _make_file(remote_state / 'peers/claude/tasks/old-snapshot/README.md', age=age_80h)
    _backdate_tree(remote_state / 'peers/claude/tasks/old-snapshot', age=age_80h)
    _make_file(remote_state / 'peers/claude/tasks/young-71h-snap/src.rs', age=age_71h)
    _backdate_tree(remote_state / 'peers/claude/tasks/young-71h-snap', age=age_71h)
    _make_file(remote_state / 'peers/claude/tasks/weights-snap/model.safetensors', age=age_80h)
    _backdate_tree(remote_state / 'peers/claude/tasks/weights-snap', age=age_80h)
    _make_file(remote_state / 'peers/claude/tasks/unpulled-job-snap/job-123.exit', age=age_80h)
    _backdate_tree(remote_state / 'peers/claude/tasks/unpulled-job-snap', age=age_80h)
    _make_file(remote_state / 'peers/claude/tasks/real-git-wt/.git', age=age_80h, content=b'gitdir: /x\n')
    _make_file(remote_state / 'peers/claude/tasks/real-git-wt/src.rs', age=age_80h)
    _backdate_tree(remote_state / 'peers/claude/tasks/real-git-wt', age=age_80h)
    _make_file(remote_state / 'peers/claude/tasks/nemo1017-active/src.rs', age=age_80h)
    _backdate_tree(remote_state / 'peers/claude/tasks/nemo1017-active', age=age_80h)

    # G8b: remote work/scratch/*
    _make_file(remote_state / 'work/scratch/old-duel-scratch/out.bin', age=age_80h)
    _backdate_tree(remote_state / 'work/scratch/old-duel-scratch', age=age_80h)
    _make_file(remote_state / 'work/scratch/agy-duel926-r1/live.bin', age=age_80h)
    _backdate_tree(remote_state / 'work/scratch/agy-duel926-r1', age=age_80h)
    _make_file(remote_state / 'work/scratch/fresh-scratch/new.bin', age=age_12h)
    _backdate_tree(remote_state / 'work/scratch/fresh-scratch', age=age_12h)

    # G8a: legacy ~/.cache/cuteafd/{builds,wip-run} (NEVER fidelity/, NEVER builds/wip-*, >=72h!)
    _make_file(legacy_root / 'builds/old-legacy-build/out.so', age=age_80h)
    _backdate_tree(legacy_root / 'builds/old-legacy-build', age=age_80h)
    _make_file(legacy_root / 'builds/young-71h-build/out.so', age=age_71h)
    _backdate_tree(legacy_root / 'builds/young-71h-build', age=age_71h)
    _make_file(legacy_root / 'builds/wip-legacy1/owner.json', age=age_80h)
    _backdate_tree(legacy_root / 'builds/wip-legacy1', age=age_80h)
    _make_file(legacy_root / 'wip-run/old/lay/bin/run', age=age_80h)
    _backdate_tree(legacy_root / 'wip-run/old/lay', age=age_80h)
    _make_file(legacy_root / 'wip-run/liveinst/lay/bin/run', age=age_80h)
    _backdate_tree(legacy_root / 'wip-run/liveinst/lay', age=age_80h)
    _make_file(legacy_root / 'fidelity/golden-prompts.json', age=age_80h)
    _backdate_tree(legacy_root / 'fidelity', age=age_80h)

    # Verify containment also refuses legacy builds/wip-* directly!
    with pytest.raises(PermissionError):
        agent._secondary_relative_parts(legacy_root / 'builds/wip-legacy1', legacy_root, 'legacy_build')

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (926, 't926', 'in_progress', '', 'work/agy/duel926')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (1017, 't1017', 'in_progress', '', 'work/claude/nemo1017')")
    conn.commit()
    conn.close()

    c_live_inst = _container_obj(
        'e' * 64, 'cuteafd-spark-expert-wip-liveinst', running=True, status='running',
        cmd=['./serve'], wip_instance='liveinst',
    )
    fake_dk = _make_fake_docker(tmp / 'dk_g568', tmp / 'dk_g568.json', [c_live_inst])

    def run_remote_spark(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(remote_cache),
            'docker_bin': str(fake_dk),
        })

    # Run with Clean All older_than_hours=3.0 to prove class minimums (>=72h) hold!
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='cassowary',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
        remote_runner=run_remote_spark,
        legacy_cache_root=legacy_root,
        remote_tmp_root=remote_tmp,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []

    # Removed:
    assert not (remote_tmp / 'duel-898-old').exists()
    assert not (remote_tmp / 'nemochonk-aot-old').exists()
    assert not (remote_state / 'peers/claude/tasks/old-snapshot').exists()
    assert not (remote_state / 'work/scratch/old-duel-scratch').exists()
    assert not (legacy_root / 'builds/old-legacy-build').exists()
    assert not (legacy_root / 'wip-run/old/lay').exists()

    # Protected:
    assert (remote_tmp / 'duel-fresh-30h/c.bin').is_file()
    assert (remote_tmp / 'unrelated-user-dir/d.bin').is_file()
    assert (remote_tmp / 'duel-symlink-trap').is_symlink()
    assert (remote_state / 'peers/claude/tasks/young-71h-snap/src.rs').is_file()
    assert (remote_state / 'peers/claude/tasks/weights-snap/model.safetensors').is_file()
    assert (remote_state / 'peers/claude/tasks/unpulled-job-snap/job-123.exit').is_file()
    assert (remote_state / 'peers/claude/tasks/real-git-wt/src.rs').is_file()
    assert (remote_state / 'peers/claude/tasks/nemo1017-active/src.rs').is_file()
    assert (remote_state / 'work/scratch/agy-duel926-r1/live.bin').is_file()
    assert (remote_state / 'work/scratch/fresh-scratch/new.bin').is_file()
    assert (legacy_root / 'builds/young-71h-build/out.so').is_file()
    assert (legacy_root / 'builds/wip-legacy1/owner.json').is_file()
    assert (legacy_root / 'wip-run/liveinst/lay/bin/run').is_file()
    assert (legacy_root / 'fidelity/golden-prompts.json').is_file()


def test_g7_narrowed_sparks_serving_lock_single_cmd_parser_and_apply_reverify(cluster):
    """#1048 G7 + Review #3633 BLOCKER 2 & IMPORTANT 3:
    - Single-simple-command parser narrows unambiguous single commands and fails closed to None
      on compound chains (`;`, `&&`, `||`, `|`), subshells, `bash -c`/`sh -c`/`python -c`, `echo`,
      `#` comments, `$` expansions, and mixed opaque ticket+job commands.
    - Untargeted Sparks plan & apply `scraps` cleanly WITHOUT `--allow-busy` while targeted Sparks
      skip with 0 SSH.
    - Apply re-verifies live DB + API: if a full `sparks` ticket, an exclusive ticket on `dodo`, or
      an active job on `dodo` appears between `--plan` and `--apply --plan-in`, apply skips `dodo`
      with 0 SSH; if the narrowed ticket is released, apply acquires a normal lease!"""
    sparks = ['ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa']
    repo = cluster['repo']
    trusted_roots = mh._TrustedRepoRoots(repo, cluster['raptor_cache'].parent)
    # Create regular trusted launcher files so workdir-bound canonicalization checks pass for real paths
    (repo / 'run.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (repo / 'scripts/launch').mkdir(parents=True, exist_ok=True)
    (repo / 'scripts/launch/run-family.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    (repo / 'scripts/bench').mkdir(parents=True, exist_ok=True)
    (repo / 'scripts/bench/golden-run.py').write_text('#!/usr/bin/env python3\n', encoding='utf-8')
    t1_dir = cluster['raptor_cache'].parent / 'peers/agy/tasks/t1'
    t1_dir.mkdir(parents=True, exist_ok=True)
    (t1_dir / 'run.sh').write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    # Verified launcher allowlist + workdir-bound canonicalization (matches peerswarm/src/exclusive_hosts.rs af7f641c0b21):
    assert mh._extract_explicit_spark_targets([('SPARK_HOSTS=ostrich ./run.sh', repo)], sparks, trusted_roots=trusted_roots) == ['ostrich']
    assert mh._extract_explicit_spark_targets([('bash ./run.sh --set SPARK_HOSTS=ostrich,dodo --set SPARK_COUNT=2', repo)], sparks, trusted_roots=trusted_roots) == ['ostrich', 'dodo']
    assert mh._extract_explicit_spark_targets([("env 'SPARK_HOSTS=ostrich,dodo' scripts/launch/run-family.sh", repo)], sparks, trusted_roots=trusted_roots) == ['ostrich', 'dodo']
    assert mh._extract_explicit_spark_targets([('python3 -u scripts/bench/golden-run.py --spark-hosts emu,kiwi', repo)], sparks, trusted_roots=trusted_roots) == ['emu', 'kiwi']
    assert mh._extract_explicit_spark_targets([("python3 scripts/bench/golden-run.py '--spark-hosts=emu,kiwi'", repo)], sparks, trusted_roots=trusted_roots) == ['emu', 'kiwi']
    assert mh._extract_explicit_spark_targets([(f'SPARK_HOSTS=ostrich {repo}/run.sh', None)], sparks, trusted_roots=trusted_roots) == ['ostrich']
    assert mh._extract_explicit_spark_targets([(f'SPARK_HOSTS=ostrich {t1_dir}/run.sh', None)], sparks, trusted_roots=trusted_roots) == ['ostrich']
    assert mh._extract_explicit_spark_targets([('SPARK_HOSTS=ostrich ./run.sh # trailing comment', repo)], sparks, trusted_roots=trusted_roots) == ['ostrich']
    # Relative launcher WITHOUT workdir context MUST fail closed!
    assert mh._extract_explicit_spark_targets([('SPARK_HOSTS=ostrich ./run.sh', None)], sparks, trusted_roots=trusted_roots) is None
    assert mh._extract_explicit_spark_targets([('python3 scripts/bench/golden-run.py --spark-hosts ostrich', None)], sparks, trusted_roots=trusted_roots) is None
    # Mixed explicit+opaque MUST fail closed!
    assert mh._extract_explicit_spark_targets([('SPARK_HOSTS=ostrich ./run.sh', repo), ('./all-sparks.sh', repo)], sparks, trusted_roots=trusted_roots) is None
    assert mh._extract_explicit_spark_targets([('peerswarm resource hold', None), ('SPARK_HOSTS=ostrich ./run.sh', repo)], sparks, trusted_roots=trusted_roots) is None
    # Empty ticket + explicit job narrows cleanly!
    assert mh._extract_explicit_spark_targets([('', None), ('SPARK_HOSTS=ostrich ./run.sh', repo)], sparks, trusted_roots=trusted_roots) == ['ostrich']
    # Symlinked task dir or symlinked launcher file escaping outside trusted roots MUST fail closed!
    evil_dir = cluster['tmp'] / 'evil_repo'
    evil_dir.mkdir(parents=True, exist_ok=True)
    evil_script = evil_dir / 'run.sh'
    evil_script.write_text('#!/usr/bin/env bash\n', encoding='utf-8')
    evil_link = cluster['raptor_cache'].parent / 'peers/agy/tasks/evil_link'
    evil_link.symlink_to(evil_dir)
    t_sym_dir = cluster['raptor_cache'].parent / 'peers/agy/tasks/t_sym'
    t_sym_dir.mkdir(parents=True, exist_ok=True)
    (t_sym_dir / 'run.sh').symlink_to(evil_script)
    t_missing_launcher_dir = cluster['raptor_cache'].parent / 'peers/agy/tasks/t_empty'
    t_missing_launcher_dir.mkdir(parents=True, exist_ok=True)
    assert trusted_roots.resolve_trusted_local_workdir('local', str(evil_link)) is None
    assert trusted_roots.resolve_trusted_local_workdir('local', '/tmp') is None
    assert trusted_roots.resolve_trusted_local_workdir('local', '') is None
    assert trusted_roots.resolve_trusted_local_workdir('local', '   ') is None
    assert trusted_roots.resolve_trusted_local_workdir('local', '.') is None
    assert trusted_roots.resolve_trusted_local_workdir('ostrich', str(repo)) is None
    assert trusted_roots.resolve_trusted_local_workdir('raptor', str(repo)) is None
    assert trusted_roots.resolve_trusted_local_workdir('local', str(repo)) == repo
    # Relative launcher inside workdir whose `run.sh` is a symlink escape or missing MUST fail closed!
    assert mh._extract_explicit_spark_targets([('SPARK_HOSTS=ostrich ./run.sh', t_sym_dir)], sparks, trusted_roots=trusted_roots) is None
    assert mh._extract_explicit_spark_targets([('SPARK_HOSTS=ostrich ./run.sh', t_missing_launcher_dir)], sparks, trusted_roots=trusted_roots) is None
    # Bare run.sh, missing/symlink-escaped abs paths, env -C/--chdir, unverified scripts/binaries,
    # mechanism mismatches, path traversal, compound chains, shell wrappers, echo, comments, expansions MUST fail closed!
    for bad_cmd in (
        'SPARK_HOSTS=ostrich run.sh',
        'bash run.sh --set SPARK_HOSTS=ostrich',
        'SPARK_HOSTS=ostrich /tmp/run.sh',
        f'SPARK_HOSTS=ostrich {evil_link}/run.sh',
        f'SPARK_HOSTS=ostrich {t_sym_dir}/run.sh',
        f'SPARK_HOSTS=ostrich {cluster["raptor_cache"].parent}/peers/agy/tasks/missing_task/run.sh',
        'env -C /tmp SPARK_HOSTS=ostrich ./run.sh',
        'env --chdir=/tmp SPARK_HOSTS=ostrich ./run.sh',
        'SPARK_HOSTS=ostrich ./bench.sh',
        'python3 ./script.py --spark-hosts ostrich',
        './scripts/bench/other.sh --spark-hosts ostrich',
        'cuteafd --spark-hosts ostrich',
        'SPARK_HOSTS=ostrich ../run.sh',
        'SPARK_HOSTS=ostrich python3 scripts/bench/golden-run.py',
        'python3 scripts/bench/golden-run.py --sparks ostrich',
        'python3 scripts/bench/golden-run.py --spark-hosts ostrich --spark-hosts dodo',
        './run.sh --spark-hosts ostrich',
        './run.sh --sparks ostrich',
        'SPARK_HOSTS=ostrich ./run.sh --set SPARK_HOSTS=dodo',
        'SPARK_HOSTS=ostrich SPARK_COUNT=2 ./run.sh',
        'SPARK_HOSTS=ostrich,dodo ./run.sh && ./serve-max.sh',
        'python3 scripts/bench/golden-run.py --spark-hosts ostrich; ./scripts/launch/run-family.sh',
        'SPARK_HOSTS=ostrich ./run.sh | tee /tmp/out.log',
        'SPARK_HOSTS=ostrich ./run.sh || ./fallback.sh',
        '(SPARK_HOSTS=ostrich ./run.sh)',
        "bash -c 'SPARK_HOSTS=ostrich ./run.sh'",
        "sh -c 'SPARK_HOSTS=ostrich ./run.sh'",
        "python3 -c 'print(\"--spark-hosts ostrich\")'",
        'echo SPARK_HOSTS=ostrich',
        './run.sh # SPARK_HOSTS=ostrich',
        '# comment\nSPARK_HOSTS=ostrich ./run.sh',
        'SPARK_HOSTS=$TARGET ./run.sh',
    ):
        assert mh._extract_explicit_spark_targets([(bad_cmd, repo)], sparks, trusted_roots=trusted_roots) is None, bad_cmd

    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    for h in ('ostrich', 'dodo'):
        c = cluster['remote_caches'][h]
        _make_file(c / f'builds/stale-{h}/blob', age=age_80h)
        _backdate_tree(c / f'builds/stale-{h}', age=age_80h)

    verified_ticket_cmd = f'SPARK_HOSTS=ostrich {repo}/run.sh'
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, command, task) "
        "VALUES (501, '[\"sparks\"]', 0, 'held', 'claude', ?, '1spark-bench')",
        (verified_ticket_cmd,),
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_g7', cluster['tmp'] / 'dk_g7.json', [])
    ssh_touched: list[str] = []

    def run_spark(host: str, payload: dict, timeout: int) -> dict:
        ssh_touched.append(host)
        return agent.run_host_agent({
            **payload,
            'cache_root': str(cluster['remote_caches'][host]),
            'docker_bin': str(fake_dk),
        })

    def fail_if_lease_called(spec, lock_name, **kw):
        raise AssertionError(f'should not request coarse sparks lease for {spec.name} ({lock_name})')

    # Plan cleanly for dodo while ostrich is skipped with 0 SSH!
    plan_g7 = cluster['tmp'] / 'g7_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='ostrich,dodo',
        older_than_hours=24.0, allow_busy=False, apply=False, plan_out=plan_g7, now_utc=FIXED_NOW,
        remote_runner=run_spark, lease_manager=fail_if_lease_called,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    by_hp = {h['host']: h for h in rep_p['hosts']}
    assert by_hp['ostrich']['status'] == 'skipped' and by_hp['ostrich']['skip_reason'] == 'serving_lease_held'
    assert by_hp['dodo']['status'] == 'ok' and 'ostrich' not in ssh_touched and 'dodo' in ssh_touched

    # Apply re-verification 1: a full `sparks` ticket appears before apply -> dodo skipped with 0 SSH!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, command, task) "
        "VALUES (502, '[\"sparks\"]', 0, 'queued', 'codex', './run.sh --all-sparks', 'full-sparks')"
    )
    conn.commit()
    conn.close()
    ssh_touched.clear()
    ec_a1, rep_a1 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='ostrich,dodo',
        older_than_hours=24.0, allow_busy=False, apply=True, actor='agy', plan_in=plan_g7,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_spark, lease_manager=fail_if_lease_called,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a1 == 0, rep_a1
    assert ssh_touched == []
    assert {h['host']: h['status'] for h in rep_a1['hosts']}['dodo'] == 'skipped'
    assert (cluster['remote_caches']['dodo'] / 'builds/stale-dodo/blob').is_file()

    # Apply re-verification 2: remove #502, add active job targeting `dodo` -> dodo skipped with 0 SSH!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("DELETE FROM resource_tickets WHERE seq = 502")
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, locks_json, status, peer_id) "
        "VALUES (5502, 'dodo-job', 'peerswarm-job-5502.service', 'dodo', '', 'true', '[]', 'running', 'codex')"
    )
    conn.commit()
    conn.close()
    ssh_touched.clear()
    ec_a2, rep_a2 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='ostrich,dodo',
        older_than_hours=24.0, allow_busy=False, apply=True, actor='agy', plan_in=plan_g7,
        now_utc=FIXED_NOW + dt.timedelta(minutes=2),
        remote_runner=run_spark, lease_manager=fail_if_lease_called,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a2 == 0, rep_a2
    assert ssh_touched == []
    by_h2 = {h['host']: h for h in rep_a2['hosts']}
    assert by_h2['dodo']['status'] == 'skipped' and by_h2['dodo']['skip_reason'] == 'active_job_on_host'
    assert (cluster['remote_caches']['dodo'] / 'builds/stale-dodo/blob').is_file()

    # Apply re-verification 3: if narrowed ticket #501 is released before apply, apply MUST fall back
    # to normal lease acquisition (never skip lease acquisition when no narrowed sparks ticket exists!).
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("DELETE FROM jobs WHERE id = 5502")
    conn.execute("DELETE FROM resource_tickets WHERE seq = 501")
    conn.commit()
    conn.close()
    lease_calls: list[tuple[str, str]] = []

    def track_lease(spec, lock_name, **kw):
        lease_calls.append((spec.name, lock_name))
        return nullcontext(
            mh.LeaseGrant(acquired=False, lock=lock_name, status='lock_busy', skip_reason='lock_busy', detail='simulated busy')
        )

    ssh_touched.clear()
    ec_a_rel, rep_a_rel = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='dodo',
        older_than_hours=24.0, allow_busy=False, apply=True, actor='agy', plan_in=plan_g7,
        now_utc=FIXED_NOW + dt.timedelta(minutes=2, seconds=30),
        remote_runner=run_spark, lease_manager=track_lease,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a_rel == 0, rep_a_rel
    assert lease_calls == [('dodo', 'sparks')] and ssh_touched == []
    assert (cluster['remote_caches']['dodo'] / 'builds/stale-dodo/blob').is_file()

    # Apply re-verification 4: restore narrowed ticket #501 alone -> dodo cleans cleanly without --allow-busy!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute(
        "INSERT INTO resource_tickets (seq, resources_json, exclusive, state, owner, command, task) "
        "VALUES (501, '[\"sparks\"]', 0, 'held', 'claude', ?, '1spark-bench')",
        (verified_ticket_cmd,),
    )
    conn.commit()
    conn.close()
    ssh_touched.clear()
    ec_a3, rep_a3 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='ostrich,dodo',
        older_than_hours=24.0, allow_busy=False, apply=True, actor='agy', plan_in=plan_g7,
        now_utc=FIXED_NOW + dt.timedelta(minutes=3),
        remote_runner=run_spark, lease_manager=fail_if_lease_called,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a3 == 0, rep_a3
    by_h3 = {h['host']: h for h in rep_a3['hosts']}
    assert by_h3['ostrich']['status'] == 'skipped'
    assert by_h3['dodo']['status'] == 'ok' and not (cluster['remote_caches']['dodo'] / 'builds/stale-dodo').exists()
    assert 'ostrich' not in ssh_touched and 'dodo' in ssh_touched
    assert (cluster['remote_caches']['ostrich'] / 'builds/stale-ostrich/blob').is_file()

    # Unspecified `sparks` command MUST still fail closed across ALL Sparks (0 SSH)!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("UPDATE resource_tickets SET command = './run.sh --all-sparks' WHERE seq = 501")
    conn.commit()
    conn.close()
    ssh_touched.clear()
    ec_p2, rep_p2 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='ostrich,dodo',
        older_than_hours=24.0, allow_busy=False, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_spark, lease_manager=fail_if_lease_called,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p2 == 0, rep_p2
    assert ssh_touched == []
    assert all(h['status'] == 'skipped' for h in rep_p2['hosts'])


def test_nit10_remote_tmp_and_legacy_defaults_wire_even_with_remote_runner(cluster, monkeypatch):
    """Review #3633 NIT 10: `/tmp` and `~/.cache/cuteafd` defaults apply for remote hosts even
    when `remote_runner` is supplied (unless explicitly overridden), and remain `None` on local."""
    # Restore real production defaults for this non-mutating payload-capture test.
    monkeypatch.setattr(mh, 'DEFAULT_LEGACY_CACHE_ROOT', '~/.cache/cuteafd')
    monkeypatch.setattr(mh, 'DEFAULT_REMOTE_TMP_ROOT', '/tmp')
    monkeypatch.setattr(mh, 'DEFAULT_REMOTE_VAR_TMP_ROOT', '/var/tmp')
    captured: dict[str, dict] = {}

    def capture_local(payload: dict) -> dict:
        captured['local'] = dict(payload)
        return {
            'host': payload['host'], 'role': payload['role'], 'status': 'ok', 'exit_code': 0,
            'candidates': [], 'kept': [], 'removed': [], 'errors': [], 'totals': mh._empty_host_totals(),
        }

    def capture_remote(host: str, payload: dict, timeout: int) -> dict:
        captured[host] = dict(payload)
        return {
            'host': host, 'role': payload['role'], 'status': 'ok', 'exit_code': 0,
            'candidates': [], 'kept': [], 'removed': [], 'errors': [], 'totals': mh._empty_host_totals(),
        }

    ec, _rep = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='raptor,cassowary',
        older_than_hours=24.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        local_runner=capture_local, remote_runner=capture_remote,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0
    assert captured['local']['legacy_cache_root'] is None
    assert captured['local']['remote_tmp_root'] is None
    assert captured['local']['remote_var_tmp_root'] is None
    assert captured['cassowary']['legacy_cache_root'] == '~/.cache/cuteafd'
    assert captured['cassowary']['remote_tmp_root'] == '/tmp'
    assert captured['cassowary']['remote_var_tmp_root'] == '/var/tmp'

    # Explicit overrides (including empty string to disable) are honored.
    captured.clear()
    ec2, _rep2 = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'],
        hosts_spec='cassowary',
        older_than_hours=24.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=capture_remote,
        legacy_cache_root='/custom/legacy',
        remote_tmp_root='',
        remote_var_tmp_root='',
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec2 == 0
    assert captured['cassowary']['legacy_cache_root'] == '/custom/legacy'
    assert captured['cassowary']['remote_tmp_root'] is None
    assert captured['cassowary']['remote_var_tmp_root'] is None


def test_g9_stopped_container_does_not_block_build_caches_and_kept_bytes_are_measured(relatime_cluster):
    """#1048 G9:
    - Exited/stopped containers mounting `sccache`/`jit` do NOT block `--class build-caches`,
      while RUNNING containers mounting `export-cache` STILL protect `export-cache`!
    - Kept candidates in JSON `--plan` report real non-zero `bytes` + `totals['kept_bytes']`,
      without bumping `st_atime` on kept build caches!"""
    cluster = relatime_cluster
    root = cluster['raptor_cache']
    old_72h = (FIXED_NOW - dt.timedelta(hours=72)).strftime('%Y-%m-%dT%H:%M:%SZ')

    # Build caches: sccache & jit mounted ONLY by an EXITED container -> reclaimable!
    # export-cache mounted by a RUNNING container -> kept with real non-zero bytes!
    sc_file = _make_file(root / 'sccache/a/obj.o', age=OLD_TS, content=b'A' * 16384)
    jit_file = _make_file(root / 'jit/k1.cubin', age=OLD_TS, content=b'B' * 16384)
    exp_file = _make_file(root / 'export-cache/e.bin', age=OLD_TS, content=b'C' * 32768)
    _backdate_tree(root / 'sccache', age=OLD_TS)
    _backdate_tree(root / 'jit', age=OLD_TS)
    _backdate_tree(root / 'export-cache', age=OLD_TS)

    # Also a kept scrap build (fresh) to verify kept bytes in `--class scraps`.
    fresh_build = _make_file(root / 'builds/fresh-keep/big.bin', age=FRESH_TS, content=b'D' * 32768)
    _backdate_tree(root / 'builds/fresh-keep', age=FRESH_TS)

    c_stopped = _container_obj(
        'e' * 64, 'stopped-dev-box', running=False, status='exited',
        created=old_72h, started=old_72h, finished=old_72h,
        extra_mounts=[
            (agent.real(root / 'sccache'), '/sccache'),
            (agent.real(root / 'jit'), '/jit'),
        ],
        working_dir='/jit',
    )
    c_running = _container_obj(
        'f' * 64, 'running-dev-box', running=True, status='running',
        created=old_72h, started=old_72h,
        extra_mounts=[(agent.real(root / 'export-cache'), '/export-cache')],
    )
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_g9', cluster['tmp'] / 'dk_g9.json', [c_stopped, c_running],
    )

    # 1. --class build-caches --no-kache --plan
    plan_bc = cluster['tmp'] / 'g9_bc_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', no_kache=True, older_than_hours=24.0,
        allow_busy=True, apply=False, plan_out=plan_bc, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_p == 0, rep_p
    h0 = rep_p['hosts'][0]
    assert {c['rel'] for c in h0['candidates']} == {'sccache', 'jit'}
    kept_bc = {k['rel']: k for k in h0['kept'] if k['kind'] == 'build_cache'}
    assert 'export-cache' in kept_bc
    assert 'mounted_by_container' in kept_bc['export-cache']['reason_keys']
    assert kept_bc['export-cache']['bytes'] >= 32768, kept_bc['export-cache']
    assert h0['totals']['kept_bytes'] >= 32768
    # Measuring kept export-cache bytes MUST NOT bump st_atime!
    assert abs(os.lstat(root / 'export-cache').st_atime - OLD_TS) < 2.0

    # Apply clears sccache & jit while keeping export-cache intact!
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='build-caches', no_kache=True, older_than_hours=24.0,
        allow_busy=True, apply=True, actor='agy', plan_in=plan_bc,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_a == 0, rep_a
    assert not sc_file.exists() and not jit_file.exists()
    assert exp_file.is_file()

    # 2. --class scraps --plan reports real non-zero kept bytes for kept builds!
    ec_s, rep_s = mh.run_multihost_gc(
        cache_root=root, config_path=cluster['config'], hosts_spec='local',
        cleanup_class='scraps', older_than_hours=24.0, allow_busy=True,
        apply=False, now_utc=FIXED_NOW,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
        systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
        local_runner=agent.run_host_agent,
    )
    assert ec_s == 0, rep_s
    kept_scraps = {k['rel']: k for k in rep_s['hosts'][0]['kept']}
    assert kept_scraps['builds/fresh-keep']['bytes'] >= 32768
    assert rep_s['totals']['kept_bytes'] >= 32768
    assert fresh_build.is_file()


def test_content_marker_scan_fails_closed_at_max_depth_with_depth6_weights(tmp_path):
    """Review #3648 R2 IMPORTANT: _scan_protected_content_markers MUST fail closed whenever a
    directory exceeds max_depth so deep HF hub snapshots / depth-6 weight files are never missed."""
    # 1. Weight file at depth 6 (exceeding default _CONTENT_MARKER_SCAN_MAX_DEPTH = 4).
    deep_dir = tmp_path / 'adhoc-closed-409'
    wt_depth6 = deep_dir / 'x' / 'a' / 'b' / 'c' / 'd' / 'e' / 'model.safetensors'
    wt_depth6.parent.mkdir(parents=True)
    wt_depth6.write_bytes(b'weights')

    reason_adhoc = agent._scan_protected_content_markers(deep_dir, kind='ad_hoc_cache')
    assert reason_adhoc == 'protected: content_marker_scan_depth_exceeded', reason_adhoc
    reason_snap = agent._scan_protected_content_markers(deep_dir, kind='remote_task_snapshot')
    assert reason_snap == 'protected: content_marker_scan_depth_exceeded', reason_snap

    # 2. Realistic HF hub layout (depth 5): hub/models--org--name/snapshots/<sha>/model.safetensors.
    hf_dir = tmp_path / 'hf-cache-409'
    hf_wt = hf_dir / 'hub' / 'models--org--name' / 'snapshots' / 'deadbeef' / 'sub' / 'model.safetensors'
    hf_wt.parent.mkdir(parents=True)
    hf_wt.write_bytes(b'hf-weights')
    reason_hf = agent._scan_protected_content_markers(hf_dir, kind='ad_hoc_cache')
    assert reason_hf == 'protected: content_marker_scan_depth_exceeded', reason_hf

    # 3. Shallow benign tree (depth <= max_depth, no protected markers) still clears cleanly.
    shallow = tmp_path / 'remote-arena-409'
    (shallow / 'carry').mkdir(parents=True)
    (shallow / 'carry' / 'observer.py').write_text('print("ok")\n', encoding='utf-8')
    assert agent._scan_protected_content_markers(shallow, kind='ad_hoc_cache') == ''


def test_g11_remote_var_tmp_sweep_72h_uid_symlink_fd_and_content_markers(cluster, monkeypatch):
    """#1050 G11: Remote /var/tmp PeerSwarm/CuteAFD sweep:
    - Sweeps tj-owned matching prefixes (`psg*`, `psg134*`, `claude-sweep*`, `duel*`, `cuteafd*`,
      `mcqcpu*`) >=72h old even under Clean All (`older_than_hours=3`).
    - Protects <72h (71h), unrelated dirs (`systemd-private-*`, `user-stuff`), symlinks,
      foreign-UID (uid 0) dirs, open `/proc` fds, open-item IDs, and protected content markers
      (`*.safetensors`, `README.md`, `PROGRAMS.json`, `pyvenv.cfg`, `job-*.exit`, depth > 4)
      at BOTH plan and apply (including mid-apply marker injection!)."""
    tmp = cluster['tmp']
    remote_var_tmp = tmp / 'fake_remote_var_tmp'
    remote_var_tmp.mkdir(parents=True, exist_ok=True)
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    age_71h = FIXED_NOW.timestamp() - 71.0 * 3600.0

    # Reclaimable prefixes (>=72h, benign content)
    reclaimable_names = (
        'psg.abc123',
        'psg134.old',
        'psg-log.xyz',
        'claude-sweep-copy-1',
        'duel-898-old',
        'cuteafd-scratch-1',
        'mcqcpu.OfJy',
    )
    for name in reclaimable_names:
        _make_file(remote_var_tmp / name / 'scratch.bin', age=age_80h)
        _backdate_tree(remote_var_tmp / name, age=age_80h)

    # Protected: <72h (71h even under Clean All 3h!)
    _make_file(remote_var_tmp / 'psg.young71h' / 'a.bin', age=age_71h)
    _backdate_tree(remote_var_tmp / 'psg.young71h', age=age_71h)

    # Protected: non-matching names + symlink
    _make_file(remote_var_tmp / 'systemd-private-abc' / 'sock.dat', age=age_80h)
    _backdate_tree(remote_var_tmp / 'systemd-private-abc', age=age_80h)
    _make_file(remote_var_tmp / 'unrelated-dir' / 'keep.dat', age=age_80h)
    _backdate_tree(remote_var_tmp / 'unrelated-dir', age=age_80h)
    os.symlink(remote_var_tmp / 'unrelated-dir', remote_var_tmp / 'psg.symlink-trap')

    # Protected: open item ID (#925 in_progress)
    _make_file(remote_var_tmp / 'duel925-active' / 'trace.bin', age=age_80h)
    _backdate_tree(remote_var_tmp / 'duel925-active', age=age_80h)

    # Protected: content markers + depth > 4
    marker_cases = {
        'psg.weights': 'model.safetensors',
        'psg.card': 'README.md',
        'psg.seal': 'PROGRAMS.json',
        'psg.venv': 'pyvenv.cfg',
        'psg.job': 'job-999.exit',
        'psg.deep': 'a/b/c/d/e/f/blob.bin',
    }
    for dname, rel_m in marker_cases.items():
        _make_file(remote_var_tmp / dname / rel_m, age=age_80h)
        _backdate_tree(remote_var_tmp / dname, age=age_80h)

    # Protected: open /proc fd
    open_fd_dir = remote_var_tmp / 'duel-open-fd'
    open_fd_file = _make_file(open_fd_dir / 'live.log', age=age_80h)
    _backdate_tree(open_fd_dir, age=age_80h)

    # Protected: mid-apply marker injection (reclaimable at plan, injected before apply!)
    mid_inject_dir = remote_var_tmp / 'cuteafd-mid-inject'
    _make_file(mid_inject_dir / 'tmp.bin', age=age_80h)
    _backdate_tree(mid_inject_dir, age=age_80h)

    # Protected: foreign UID (simulated uid 0 on one matching dir)
    foreign_dir = remote_var_tmp / 'psg.foreign-root'
    _make_file(foreign_dir / 'root.bin', age=age_80h)
    _backdate_tree(foreign_dir, age=age_80h)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (925, 't925', 'in_progress', '', 'work/agy/duel925')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (134, 't134', 'done', '', 'work/agy/psg134')")
    conn.commit()
    conn.close()

    # Hold open fd via live helper subprocess exposed in fake_proc
    fd_holder = subprocess.Popen(
        [sys.executable, '-c', f'import time; f = open({str(open_fd_file)!r}, "rb"); time.sleep(60)'],
    )
    cluster['expose_pid'](fd_holder.pid)
    time.sleep(0.15)

    real_lstat = os.lstat

    def _fake_uid0_stat(st):
        return os.stat_result(
            (st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 0, 0, st.st_size, st.st_atime, st.st_mtime, st.st_ctime),
            {'st_blocks': st.st_blocks, 'st_blksize': st.st_blksize, 'st_rdev': st.st_rdev},
        )

    def _mock_lstat(path, *args, **kwargs):
        st = real_lstat(path, *args, **kwargs)
        p_str = os.fspath(path) if not isinstance(path, int) else ''
        if isinstance(p_str, str) and (p_str == str(foreign_dir) or p_str.endswith('/psg.foreign-root') or p_str == 'psg.foreign-root'):
            return _fake_uid0_stat(st)
        return st

    fake_dk = _make_fake_docker(tmp / 'dk_g11', tmp / 'dk_g11.json', [])
    plan_g11 = tmp / 'g11_plan.json'

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(cluster['remote_caches']['maxq']),
            'docker_bin': str(fake_dk),
        })

    try:
        monkeypatch.setattr(os, 'lstat', _mock_lstat)
        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
            older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_g11, now_utc=FIXED_NOW,
            remote_runner=run_maxq, remote_var_tmp_root=remote_var_tmp,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_p == 0, rep_p
        cand_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
        expected_cands = {f'var-tmp-root/{n}' for n in (*reclaimable_names, 'cuteafd-mid-inject')}
        assert cand_rels == expected_cands, cand_rels
        kept_by_rel = {k['rel']: k for k in rep_p['hosts'][0]['kept']}
        assert 'within_grace_window' in kept_by_rel['var-tmp-root/psg.young71h']['reason_keys']
        assert 'active_open_item' in kept_by_rel['var-tmp-root/duel925-active']['reason_keys']
        assert 'different_owner_uid' in kept_by_rel['var-tmp-root/psg.foreign-root']['reason_keys']
        assert 'in_use_by_process' in kept_by_rel['var-tmp-root/duel-open-fd']['reason_keys']
        assert 'protected_content_marker_scan_depth_exceeded' in kept_by_rel['var-tmp-root/psg.deep']['reason_keys']
        assert any(rk.startswith('protected_model_weight_file') for rk in kept_by_rel['var-tmp-root/psg.weights']['reason_keys'])
        assert any(rk.startswith('protected_model_card_or_readme') for rk in kept_by_rel['var-tmp-root/psg.card']['reason_keys'])
        assert any(rk.startswith('protected_sparknest_seal') for rk in kept_by_rel['var-tmp-root/psg.seal']['reason_keys'])
        assert any(rk.startswith('protected_python_venv') for rk in kept_by_rel['var-tmp-root/psg.venv']['reason_keys'])
        assert any(rk.startswith('protected_active_job_artifact') for rk in kept_by_rel['var-tmp-root/psg.job']['reason_keys'])

        # Inject a protected marker into `cuteafd-mid-inject` (preserving old mtime!) between plan and apply!
        _make_file(mid_inject_dir / 'late.safetensors', age=age_80h)
        _backdate_tree(mid_inject_dir, age=age_80h)

        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
            older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_g11,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            remote_runner=run_maxq, remote_var_tmp_root=remote_var_tmp,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_a == 0, rep_a
        assert rep_a['hosts'][0]['errors'] == []
    finally:
        monkeypatch.setattr(os, 'lstat', real_lstat)
        fd_holder.terminate()
        fd_holder.wait(timeout=5)

    for name in reclaimable_names:
        assert not (remote_var_tmp / name).exists(), name
    assert (mid_inject_dir / 'late.safetensors').is_file()
    assert (remote_var_tmp / 'psg.young71h/a.bin').is_file()
    assert (remote_var_tmp / 'systemd-private-abc/sock.dat').is_file()
    assert (remote_var_tmp / 'unrelated-dir/keep.dat').is_file()
    assert (remote_var_tmp / 'psg.symlink-trap').is_symlink()
    assert (remote_var_tmp / 'duel925-active/trace.bin').is_file()
    assert (open_fd_dir / 'live.log').is_file()
    assert (foreign_dir / 'root.bin').is_file()
    for dname, rel_m in marker_cases.items():
        assert (remote_var_tmp / dname / rel_m).is_file(), dname


def test_g12_noatime_build_cache_mtime_fallback_flock_mount_fd_and_72h_floor(cluster, monkeypatch):
    """#1050 G12 (Review #3663 NIT 3): On a noatime mount (like maxq:/home btrfs), `--class build-caches`:
    - Clears stale (>=72h mtime) `cargo-home` while preserving `.package-cache` inode;
    - Protects stores <72h mtime (e.g. 48h even with `older_than_hours=3`), locked Cargo
      `.package-cache`, running-container-mounted, and `/proc`-open-fd build caches;
    - Never touches `kache` when `--no-kache` is set."""
    root = cluster['raptor_cache']
    real_root = agent.real(root)
    age_80h = NOW_TS - 80.0 * 3600.0
    age_48h = NOW_TS - 48.0 * 3600.0

    # 1. Stale cargo-home (80h mtime, idle) -> reclaimable, .package-cache inode preserved!
    ch_lock = _make_file(root / 'cargo-home/x86_64/.package-cache', age=age_80h, content=b'')
    ch_crate = _make_file(root / 'cargo-home/x86_64/registry/cache/a.crate', age=age_80h, content=b'A' * 8192)
    _backdate_tree(root / 'cargo-home', age=age_80h)
    ch_lock_ino_before = (os.lstat(ch_lock).st_dev, os.lstat(ch_lock).st_ino)

    # 2. Stale cargo-home-x86_64 WITH active flock on .package-cache -> strictly protected!
    chx_lock = _make_file(root / 'cargo-home-x86_64/.package-cache', age=age_80h, content=b'')
    chx_crate = _make_file(root / 'cargo-home-x86_64/registry/cache/b.crate', age=age_80h, content=b'B' * 8192)
    _backdate_tree(root / 'cargo-home-x86_64', age=age_80h)

    # 3. 48h sccache (< 72h noatime floor, even under older_than_hours=3.0!) -> protected!
    sc_fresh = _make_file(root / 'sccache/recent.o', age=age_48h)
    _backdate_tree(root / 'sccache', age=age_48h)

    # 4. Stale jit mounted by a RUNNING container -> protected!
    jit_mnt = _make_file(root / 'jit/cubin.bin', age=age_80h)
    _backdate_tree(root / 'jit', age=age_80h)

    # 5. Stale export-cache held open by a live process fd -> protected!
    exp_fd = _make_file(root / 'export-cache/open.bin', age=age_80h)
    _backdate_tree(root / 'export-cache', age=age_80h)

    # 6. kache present -> skipped via --no-kache!
    arch = agent._host_arch()
    kache_blob = _make_file(root / f'kache/{arch}/blob.zst', age=age_80h)
    _backdate_tree(root / 'kache', age=age_80h)

    fake_mi = cluster['tmp'] / 'mi_g12_noatime'
    fake_mi.write_text(
        f'176 85 0:79 /home {real_root} rw,noatime - btrfs /dev/sdd1 rw,nodatasum,ssd\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(agent, '_PROC_MOUNTINFO_PATH', str(fake_mi))

    c_running = _container_obj(
        'f' * 64, 'active-jit-box', running=True, status='running',
        extra_mounts=[(agent.real(root / 'jit'), '/jit')],
    )
    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_g12', cluster['tmp'] / 'dk_g12.json', [c_running])

    lock_fd = os.open(chx_lock, os.O_RDWR)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fd_holder = subprocess.Popen(
        [sys.executable, '-c', f'import time; f = open({str(exp_fd)!r}, "rb"); time.sleep(60)'],
    )
    cluster['expose_pid'](fd_holder.pid)
    time.sleep(0.15)
    plan_g12 = cluster['tmp'] / 'g12_plan.json'
    try:
        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=True, older_than_hours=3.0,
            allow_busy=True, apply=False, plan_out=plan_g12, now_utc=FIXED_NOW,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
            local_runner=agent.run_host_agent,
        )
        assert ec_p == 0, rep_p
        h0 = rep_p['hosts'][0]
        assert [c['rel'] for c in h0['candidates']] == ['cargo-home']
        assert h0['candidates'][0]['meta']['atime_mode'] == 'noatime_mtime_fallback'
        assert h0['candidates'][0]['meta']['min_age_hours'] == 72.0
        kept_bc = {k['rel']: k for k in h0['kept']}
        assert 'cargo_package_cache_locked' in kept_bc['cargo-home-x86_64']['reason_keys']
        assert 'within_grace_window' in kept_bc['sccache']['reason_keys']
        assert 'mounted_by_container' in kept_bc['jit']['reason_keys']
        assert 'in_use_by_process' in kept_bc['export-cache']['reason_keys']
        assert 'skipped_no_kache' in kept_bc[f'kache/{arch}']['reason_keys']

        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=root, config_path=cluster['config'], hosts_spec='local',
            cleanup_class='build-caches', no_kache=True, older_than_hours=3.0,
            allow_busy=True, apply=True, actor='agy', plan_in=plan_g12,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [],
            systemd_refs_loader=lambda: [], docker_bin=str(fake_dk),
            local_runner=agent.run_host_agent,
        )
        assert ec_a == 0, rep_a
        assert rep_a['hosts'][0]['errors'] == []
    finally:
        os.close(lock_fd)
        fd_holder.terminate()
        fd_holder.wait(timeout=5)

    assert not ch_crate.exists()
    assert ch_lock.is_file()
    assert (os.lstat(ch_lock).st_dev, os.lstat(ch_lock).st_ino) == ch_lock_ino_before
    assert chx_crate.is_file()
    assert sc_fresh.is_file()
    assert jit_mnt.is_file()
    assert exp_fd.is_file()
    assert kache_blob.is_file()


def test_g13_remote_worktree_extra_roots_and_remote_units_14d_ttl(cluster):
    """#1050 G13 (Review #3663 IMPORTANT 1):
    - Explicit `[worktrees].remote_nogit_gc_roots` configured in `peerswarm.toml` wires to remote
      hosts ONLY (never local; monitoring-only `extra_roots` is NEVER a delete scope), sweeps stale
      CuteAFD snapshot NOGIT dirs (`peerswarm.toml` regular file + `scripts/` dir) >=72h with a
      CLOSED item ID, and protects missing/unknown/open item IDs, non-CuteAFD dirs, top-level &
      nested `.git`, <72h dirs, symlinks, open fds, and protected content markers at plan & apply.
    - `work/data/remote-units` sweeps finished-job `.log`/`.exit`/`.exit.ephemeral`/`.exit.tmp`/
      `.sh`/`.claim` entries >=14 days (336h) old while strictly protecting <14d (335h), active
      running/queued PeerSwarm jobs in SQLite, open `/proc` fds, flocked `.claim/launch.lock`,
      symlinks, and omitting `active_job_unit_bases` (fail closed)."""
    tmp = cluster['tmp']
    wt_extra = tmp / 'cute-worktrees'
    wt_extra.mkdir(parents=True, exist_ok=True)
    # Wire explicit [worktrees].remote_nogit_gc_roots in peerswarm.toml (and separate extra_roots)!
    monitor_only = tmp / 'monitor-only-data'
    monitor_only.mkdir(parents=True, exist_ok=True)
    cfg_text = cluster['config'].read_text(encoding='utf-8')
    cluster['config'].write_text(
        cfg_text
        + f'\n[worktrees]\nextra_roots = ["{monitor_only}"]\nremote_nogit_gc_roots = ["{wt_extra}"]\n',
        encoding='utf-8',
    )
    inv = mh.load_cluster_inventory(cluster['config'])
    assert inv.remote_nogit_gc_roots == [str(wt_extra)]

    remote_state = tmp / 'remote_maxq_repo' / 'peerswarm.state'
    remote_cache = remote_state / 'caches'
    remote_cache.mkdir(parents=True, exist_ok=True)
    ru_dir = remote_state / 'work' / 'data' / 'remote-units'
    ru_dir.mkdir(parents=True, exist_ok=True)

    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    age_71h = FIXED_NOW.timestamp() - 71.0 * 3600.0
    age_15d = FIXED_NOW.timestamp() - 360.0 * 3600.0
    age_13d = FIXED_NOW.timestamp() - 335.0 * 3600.0

    def _make_cuteafd_snap(d: Path, *, age: float = age_80h) -> Path:
        _make_file(d / 'peerswarm.toml', age=age, content=b'[project]\nname = "cuteafd"\n')
        _make_file(d / 'scripts/tool.py', age=age, content=b'print("ok")\n')
        return d

    # --- G13a: remote_nogit_gc_roots (explicit opt-in) ---
    # Reclaimable: closed item #592 CuteAFD snapshot NOGIT >=72h (repo README.md allowed!)
    _make_cuteafd_snap(wt_extra / 'claude-quant592')
    _make_file(wt_extra / 'claude-quant592/README.md', age=age_80h)
    _backdate_tree(wt_extra / 'claude-quant592', age=age_80h)

    # Monitoring-only extra_roots dir (even if it looks like a closed CuteAFD snapshot!) MUST NEVER be scanned/deleted!
    _make_cuteafd_snap(monitor_only / 'claude-quant592')
    _backdate_tree(monitor_only / 'claude-quant592', age=age_80h)

    # Protected: no item ID (even with CuteAFD snapshot!), unknown item ID, not CuteAFD snapshot,
    # top-level .git, nested .git, <72h, open item #1050, weights, depth>4, symlink, mid-apply marker
    _make_cuteafd_snap(wt_extra / 'claude-fitq-enc-bench')
    _backdate_tree(wt_extra / 'claude-fitq-enc-bench', age=age_80h)
    _make_cuteafd_snap(wt_extra / 'claude-unknown-9999')
    _backdate_tree(wt_extra / 'claude-unknown-9999', age=age_80h)
    _make_file(wt_extra / 'non-snapshot-592/corpus.txt', age=age_80h)
    _backdate_tree(wt_extra / 'non-snapshot-592', age=age_80h)
    _make_cuteafd_snap(wt_extra / 'live-git-592')
    _make_file(wt_extra / 'live-git-592/.git', age=age_80h, content=b'gitdir: /x\n')
    _backdate_tree(wt_extra / 'live-git-592', age=age_80h)
    _make_cuteafd_snap(wt_extra / 'nested-git-592')
    _make_file(wt_extra / 'nested-git-592/sub/.git/HEAD', age=age_80h, content=b'ref: refs/heads/main\n')
    _backdate_tree(wt_extra / 'nested-git-592', age=age_80h)
    _make_cuteafd_snap(wt_extra / 'young-71h-592', age=age_71h)
    _backdate_tree(wt_extra / 'young-71h-592', age=age_71h)
    _make_cuteafd_snap(wt_extra / 'agy-gc-1050-open')
    _backdate_tree(wt_extra / 'agy-gc-1050-open', age=age_80h)
    _make_cuteafd_snap(wt_extra / 'weights-592')
    _make_file(wt_extra / 'weights-592/m.safetensors', age=age_80h)
    _backdate_tree(wt_extra / 'weights-592', age=age_80h)
    _make_cuteafd_snap(wt_extra / 'deep-592')
    _make_file(wt_extra / 'deep-592/a/b/c/d/e/f/x.bin', age=age_80h)
    _backdate_tree(wt_extra / 'deep-592', age=age_80h)
    os.symlink(wt_extra / 'live-git-592', wt_extra / 'symlink-592')
    mid_wt = _make_cuteafd_snap(wt_extra / 'mid-inject-592')
    _backdate_tree(mid_wt, age=age_80h)

    # --- G13b: work/data/remote-units (14-day = 336h TTL) ---
    old_u = 'peerswarm-cuteafd-done-job-20261201-000000'
    for sfx in ('.log', '.exit', '.exit.ephemeral', '.exit.tmp', '.sh'):
        _make_file(ru_dir / f'{old_u}{sfx}', age=age_15d, content=b'done\n')
    _make_file(ru_dir / f'{old_u}.claim/launch.lock', age=age_15d, content=b'')
    _make_file(ru_dir / f'{old_u}.claim/fenced', age=age_15d, content=b'1\n')
    _backdate_tree(ru_dir / f'{old_u}.claim', age=age_15d)

    # Protected <14d (335h even under older_than_hours=3!)
    young_u = 'peerswarm-cuteafd-young-job-20261207-000000'
    _make_file(ru_dir / f'{young_u}.log', age=age_13d, content=b'recent\n')
    _make_file(ru_dir / f'{young_u}.claim/fenced', age=age_13d, content=b'1\n')
    _backdate_tree(ru_dir / f'{young_u}.claim', age=age_13d)

    # Protected >14d BUT still running/queued in SQLite!
    run_u = 'peerswarm-cuteafd-long-running-20261201-010000'
    _make_file(ru_dir / f'{run_u}.log', age=age_15d, content=b'running\n')
    _make_file(ru_dir / f'{run_u}.claim/launch.lock', age=age_15d, content=b'')
    _backdate_tree(ru_dir / f'{run_u}.claim', age=age_15d)
    q_u = 'peerswarm-cuteafd-long-queued-20261201-020000'
    _make_file(ru_dir / f'{q_u}.exit', age=age_15d, content=b'0\n')
    _make_file(ru_dir / f'{q_u}.sh', age=age_15d, content=b'#!/bin/sh\n')

    # Protected >14d with open /proc fd
    fd_u = 'peerswarm-cuteafd-open-fd-20261201-030000'
    fd_log = _make_file(ru_dir / f'{fd_u}.log', age=age_15d, content=b'tailing\n')

    # Protected >14d with flocked .claim/launch.lock
    flock_u = 'peerswarm-cuteafd-flocked-20261201-040000'
    flock_file = _make_file(ru_dir / f'{flock_u}.claim/launch.lock', age=age_15d, content=b'')
    _backdate_tree(ru_dir / f'{flock_u}.claim', age=age_15d)

    # Protected symlink in remote-units
    os.symlink(ru_dir / f'{young_u}.log', ru_dir / 'peerswarm-cuteafd-sym.log')

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS worktrees (
            path TEXT PRIMARY KEY,
            peer_id TEXT NOT NULL DEFAULT 'claude',
            task_slug TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            item_id INTEGER,
            created_at TEXT NOT NULL DEFAULT '2026-12-10T00:00:00Z'
        )
    """)
    conn.execute(
        "INSERT INTO items (id, title, status, worktree_path, branch) "
        "VALUES (592, 't592', 'done', '/home/tj/Developer/cute-worktrees/claude-quant592', 'work/claude/quant592')"
    )
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (1050, 't1050', 'in_progress', '', 'work/agy/gc-1050')")
    # Bind the positive & guard-exercising test dirs to closed item #592 via worktrees rows so
    # each non-binding guard (not_cuteafd_snapshot, .git, nested .git, <72h, weights, depth>4, mid-apply)
    # is genuinely exercised rather than short-circuited by `not_bound_to_closed_worktree`.
    for bound_name in (
        'mid-inject-592', 'non-snapshot-592', 'live-git-592',
        'nested-git-592', 'young-71h-592', 'weights-592', 'deep-592',
    ):
        conn.execute(
            "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id) VALUES (?, 'claude', ?, ?, 592)",
            (f'/home/tj/Developer/cute-worktrees/{bound_name}', bound_name, f'work/claude/{bound_name}'),
        )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, locks_json, status, peer_id) "
        "VALUES (9001, 'long-run', ?, 'maxq', '', 'true', '[]', 'running', 'agy')",
        (f'{run_u}.service',),
    )
    conn.execute(
        "INSERT INTO jobs (id, name, unit_name, host, workdir, command, locks_json, status, peer_id) "
        "VALUES (9002, 'long-q', ?, 'maxq', '', 'true', '[]', 'queued', 'claude')",
        (q_u,),
    )
    conn.commit()
    conn.close()

    fake_dk = _make_fake_docker(tmp / 'dk_g13', tmp / 'dk_g13.json', [])
    captured_local_payload: dict = {}

    def capture_local(payload: dict) -> dict:
        captured_local_payload.update(payload)
        return agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload,
            'cache_root': str(remote_cache),
            'docker_bin': str(fake_dk),
        })

    lock_fd = os.open(flock_file, os.O_RDWR)
    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fd_holder = subprocess.Popen(
        [sys.executable, '-c', f'import time; f = open({str(fd_log)!r}, "rb"); time.sleep(60)'],
    )
    cluster['expose_pid'](fd_holder.pid)
    time.sleep(0.15)
    plan_g13 = tmp / 'g13_plan.json'
    try:
        # Verify local host does NOT receive remote_worktree_extra_roots!
        ec_p, rep_p = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='raptor,maxq',
            older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_g13, now_utc=FIXED_NOW,
            local_runner=capture_local, remote_runner=run_maxq,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_p == 0, rep_p
        assert captured_local_payload['remote_worktree_extra_roots'] == []
        h_maxq = [h for h in rep_p['hosts'] if h['host'] == 'maxq'][0]
        cand_rels = {c['rel'] for c in h_maxq['candidates']}
        assert {
            'worktree-extra/cute-worktrees/claude-quant592',
            'worktree-extra/cute-worktrees/mid-inject-592',
            f'state/work/data/remote-units/{old_u}.log',
            f'state/work/data/remote-units/{old_u}.exit',
            f'state/work/data/remote-units/{old_u}.exit.ephemeral',
            f'state/work/data/remote-units/{old_u}.exit.tmp',
            f'state/work/data/remote-units/{old_u}.sh',
            f'state/work/data/remote-units/{old_u}.claim',
        } == cand_rels, cand_rels

        kept_by_rel = {k['rel']: k for k in h_maxq['kept']}
        assert 'not_bound_to_closed_worktree' in kept_by_rel['worktree-extra/cute-worktrees/claude-fitq-enc-bench']['reason_keys']
        assert 'not_bound_to_closed_worktree' in kept_by_rel['worktree-extra/cute-worktrees/claude-unknown-9999']['reason_keys']
        assert 'not_cuteafd_snapshot' in kept_by_rel['worktree-extra/cute-worktrees/non-snapshot-592']['reason_keys']
        assert 'has_git_metadata' in kept_by_rel['worktree-extra/cute-worktrees/live-git-592']['reason_keys']
        assert 'protected_nested_git_metadata_git' in kept_by_rel['worktree-extra/cute-worktrees/nested-git-592']['reason_keys']
        assert 'within_grace_window' in kept_by_rel['worktree-extra/cute-worktrees/young-71h-592']['reason_keys']
        assert 'active_open_item' in kept_by_rel['worktree-extra/cute-worktrees/agy-gc-1050-open']['reason_keys']
        assert any(rk.startswith('protected_model_weight_file') for rk in kept_by_rel['worktree-extra/cute-worktrees/weights-592']['reason_keys'])
        assert 'protected_content_marker_scan_depth_exceeded' in kept_by_rel['worktree-extra/cute-worktrees/deep-592']['reason_keys']
        assert 'within_grace_window' in kept_by_rel[f'state/work/data/remote-units/{young_u}.log']['reason_keys']
        assert 'within_grace_window' in kept_by_rel[f'state/work/data/remote-units/{young_u}.claim']['reason_keys']
        assert 'active_job_unit' in kept_by_rel[f'state/work/data/remote-units/{run_u}.log']['reason_keys']
        assert 'active_job_unit' in kept_by_rel[f'state/work/data/remote-units/{run_u}.claim']['reason_keys']
        assert 'active_job_unit' in kept_by_rel[f'state/work/data/remote-units/{q_u}.exit']['reason_keys']
        assert 'in_use_by_process' in kept_by_rel[f'state/work/data/remote-units/{fd_u}.log']['reason_keys']
        assert 'locked_by_active_remote_launcher' in kept_by_rel[f'state/work/data/remote-units/{flock_u}.claim']['reason_keys']

        # Inject protected seal into `mid-inject-592` between plan and apply!
        _make_file(mid_wt / 'PROGRAMS.json', age=age_80h)
        _backdate_tree(mid_wt, age=age_80h)

        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
            older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_g13,
            now_utc=FIXED_NOW + dt.timedelta(minutes=1),
            remote_runner=run_maxq,
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_a == 0, rep_a
        assert rep_a['hosts'][0]['errors'] == []
    finally:
        os.close(lock_fd)
        fd_holder.terminate()
        fd_holder.wait(timeout=5)

    # Removed:
    assert not (wt_extra / 'claude-quant592').exists()
    for sfx in ('.log', '.exit', '.exit.ephemeral', '.exit.tmp', '.sh', '.claim'):
        assert not (ru_dir / f'{old_u}{sfx}').exists(), sfx
    # Protected:
    assert (monitor_only / 'claude-quant592/peerswarm.toml').is_file()
    assert (mid_wt / 'PROGRAMS.json').is_file()
    assert (wt_extra / 'claude-fitq-enc-bench/peerswarm.toml').is_file()
    assert (wt_extra / 'claude-unknown-9999/peerswarm.toml').is_file()
    assert (wt_extra / 'non-snapshot-592/corpus.txt').is_file()
    assert (wt_extra / 'live-git-592/peerswarm.toml').is_file()
    assert (wt_extra / 'nested-git-592/sub/.git/HEAD').is_file()
    assert (wt_extra / 'young-71h-592/peerswarm.toml').is_file()
    assert (wt_extra / 'agy-gc-1050-open/peerswarm.toml').is_file()
    assert (wt_extra / 'weights-592/m.safetensors').is_file()
    assert (wt_extra / 'deep-592/a/b/c/d/e/f/x.bin').is_file()
    assert (wt_extra / 'symlink-592').is_symlink()
    assert (ru_dir / f'{young_u}.log').is_file()
    assert (ru_dir / f'{young_u}.claim/fenced').is_file()
    assert (ru_dir / f'{run_u}.log').is_file()
    assert (ru_dir / f'{run_u}.claim/launch.lock').is_file()
    assert (ru_dir / f'{q_u}.exit').is_file()
    assert (ru_dir / f'{q_u}.sh').is_file()
    assert (ru_dir / f'{fd_u}.log').is_file()
    assert (ru_dir / f'{flock_u}.claim/launch.lock').is_file()
    assert (ru_dir / 'peerswarm-cuteafd-sym.log').is_symlink()

    # Fail closed when direct host-agent call omits `active_job_unit_bases`!
    _make_file(ru_dir / 'peerswarm-cuteafd-orphan.log', age=age_15d)
    res_no_units = agent.run_host_agent({
        'host': 'maxq', 'role': 'quant-and-cpu-gate', 'is_remote': True, 'mode': 'plan',
        'cleanup_class': 'scraps', 'older_than_hours': 3.0, 'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'cache_root': str(remote_cache), 'require_docker': True, 'docker_bin': str(fake_dk),
    })
    assert res_no_units['candidates'] == []
    kept_ru = [k for k in res_no_units['kept'] if k['rel'].endswith('peerswarm-cuteafd-orphan.log')]
    assert kept_ru and 'protected_active_job_units_unavailable' in kept_ru[0]['reason_keys']


def test_g15_readonly_0555_owned_frozen_kit_removal_and_foreign_uid_symlink_refusal(cluster, monkeypatch):
    """#1050 G15:
    - A read-only `0555` owned nested directory tree (`work/scratch/fitq-half/kit-k3p5-1/sub` with
      `0444` files and a `0555` parent `fitq-half`) removes cleanly during apply by restoring
      `S_IRWXU` (incl. `S_IWUSR | S_IXUSR`) strictly on `st_uid == os.getuid()` non-symlink dirs.
    - A symlinked directory target (and a symlink inside a dir pointing to an external dir) NEVER
      follows or chmods the target.
    - A foreign-owned (`uid 0`) directory (even `0555` or `0777`) or file fails closed in BOTH
      `scan()`/`scan_fd()` AND `_clear_dir_fd()` / `_remove_opened_entry()`."""
    if os.getuid() == 0:
        pytest.skip('root bypasses 0555 mode checks')

    tmp = cluster['tmp']
    remote_state = tmp / 'remote_g15_repo' / 'peerswarm.state'
    remote_cache = remote_state / 'caches'
    remote_cache.mkdir(parents=True, exist_ok=True)
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0

    # 1. Nested 0555 owned frozen kit directory (`fitq-half/kit-k3p5-1/nested/frozen.bin` mode 0444)
    #    PLUS an internal symlink pointing to an external read-only dir (must NEVER chmod or delete target!).
    external_ro = tmp / 'external_ro_target'
    ext_file = _make_file(external_ro / 'keep.bin', age=age_80h)
    _backdate_tree(external_ro, age=age_80h)
    external_ro.chmod(0o555)

    fitq_half = remote_state / 'work' / 'scratch' / 'fitq-half'
    kit_dir = fitq_half / 'kit-k3p5-1'
    nested_dir = kit_dir / 'nested'
    frozen_file = _make_file(nested_dir / 'frozen.bin', age=age_80h)
    os.symlink(external_ro, kit_dir / 'ext-link')
    _backdate_tree(fitq_half, age=age_80h)
    frozen_file.chmod(0o444)
    nested_dir.chmod(0o555)
    kit_dir.chmod(0o555)
    fitq_half.chmod(0o555)

    # 2. Top-level symlinked dir in work/scratch -> refused!
    os.symlink(external_ro, remote_state / 'work' / 'scratch' / 'sym-kit')

    fake_dk = _make_fake_docker(tmp / 'dk_g15', tmp / 'dk_g15.json', [])
    try:
        ec_a, rep_a = mh.run_multihost_gc(
            cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
            older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
            remote_runner=lambda h, p, _t: agent.run_host_agent({
                **p, 'cache_root': str(remote_cache), 'docker_bin': str(fake_dk),
            }),
            pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
        )
        assert ec_a == 0, rep_a
        assert rep_a['hosts'][0]['errors'] == []
        assert not fitq_half.exists()
        # External symlink target MUST remain untouched and still mode 0555!
        assert ext_file.is_file()
        assert agent.stat.S_IMODE(os.lstat(external_ro).st_mode) == 0o555
        assert (remote_state / 'work' / 'scratch' / 'sym-kit').is_symlink()

        # 3. Direct removal helper refuses symlinked dir target!
        sym_direct = tmp / 'sym_direct_kit'
        os.symlink(external_ro, sym_direct)
        pfd = os.open(tmp, agent._ROOT_OPEN_FLAGS)
        try:
            with pytest.raises(PermissionError, match='refusing symlink'):
                agent._remove_entry_at(pfd, 'sym_direct_kit', allow_symlink=False)
        finally:
            os.close(pfd)
        assert ext_file.is_file()
        assert agent.stat.S_IMODE(os.lstat(external_ro).st_mode) == 0o555

        # 4. Foreign-owned (uid 0) directory (even 0555/0777) AND foreign-owned file fail closed
        #    in BOTH scan()/scan_fd() AND _clear_dir_fd()!
        foreign_tree = tmp / 'foreign_tree'
        foreign_sub = foreign_tree / 'root_owned_dir'
        foreign_leaf = _make_file(foreign_sub / 'leaf.bin', age=age_80h)
        foreign_file_tree = tmp / 'foreign_file_tree'
        foreign_file = _make_file(foreign_file_tree / 'root_file.bin', age=age_80h)
        foreign_sub.chmod(0o555)

        real_lstat = os.lstat
        real_fstat = os.fstat
        target_inodes = {
            (real_lstat(foreign_sub).st_dev, real_lstat(foreign_sub).st_ino),
            (real_lstat(foreign_file).st_dev, real_lstat(foreign_file).st_ino),
        }

        def _fake_uid0_st(st):
            if (st.st_dev, st.st_ino) in target_inodes:
                return os.stat_result(
                    (st.st_mode, st.st_ino, st.st_dev, st.st_nlink, 0, 0, st.st_size, st.st_atime, st.st_mtime, st.st_ctime),
                    {'st_blocks': st.st_blocks, 'st_blksize': st.st_blksize, 'st_rdev': st.st_rdev},
                )
            return st

        monkeypatch.setattr(os, 'lstat', lambda p, *a, **kw: _fake_uid0_st(real_lstat(p, *a, **kw)))
        monkeypatch.setattr(os, 'fstat', lambda fd: _fake_uid0_st(real_fstat(fd)))

        # _clear_dir_fd refuses uid-0 child dir AND does NOT chmod it!
        tfd = os.open(foreign_tree, agent._ROOT_OPEN_FLAGS)
        try:
            with pytest.raises(PermissionError, match='owned by uid 0'):
                agent._clear_dir_fd(tfd, os.getuid())
        finally:
            os.close(tfd)
        assert foreign_leaf.is_file()
        assert agent.stat.S_IMODE(real_lstat(foreign_sub).st_mode) == 0o555

        # _clear_dir_fd refuses uid-0 regular file inside owned dir!
        ffd = os.open(foreign_file_tree, agent._ROOT_OPEN_FLAGS)
        try:
            with pytest.raises(PermissionError, match='owned by uid 0'):
                agent._clear_dir_fd(ffd, os.getuid())
        finally:
            os.close(ffd)
        assert foreign_file.is_file()

        # scan_fd refuses both uid-0 dir and uid-0 file fail-closed!
        c_dir = agent.Candidate(foreign_tree, 'work_scratch')
        tfd2 = os.open(foreign_tree, agent._ROOT_OPEN_FLAGS)
        try:
            agent.scan_fd(c_dir, NOW_TS, target_fd=tfd2, target_stat=os.fstat(tfd2), stop_early=False)
        finally:
            os.close(tfd2)
        assert 'owned by uid 0' in c_dir.reason, c_dir.reason

        c_file = agent.Candidate(foreign_file_tree, 'work_scratch')
        ffd2 = os.open(foreign_file_tree, agent._ROOT_OPEN_FLAGS)
        try:
            agent.scan_fd(c_file, NOW_TS, target_fd=ffd2, target_stat=os.fstat(ffd2), stop_early=False)
        finally:
            os.close(ffd2)
        assert 'different_owner_uid:0' in c_file.reason, c_file.reason
    finally:
        monkeypatch.undo()
        for p in (external_ro, fitq_half, kit_dir, nested_dir, tmp / 'foreign_tree' / 'root_owned_dir'):
            if p.exists() and not p.is_symlink():
                try:
                    p.chmod(0o755)
                except OSError:
                    pass


def test_g13a_extra_roots_monitoring_only_cuteafd_snapshot_nested_git_and_closed_item_guards(cluster):
    """Review #3663 IMPORTANT 1 (G13a):
    - `[worktrees].extra_roots` alone is strictly monitoring-only and NEVER triggers GC deletion.
    - `[worktrees].remote_nogit_gc_roots` enables scanning on remote hosts ONLY (empty on local).
    - Every candidate child MUST directly contain BOTH `peerswarm.toml` (regular file, O_NOFOLLOW)
      AND `scripts` (directory, O_NOFOLLOW); missing, wrong-type, or symlinked markers refuse with
      `not_cuteafd_snapshot` at both plan and apply (incl. mid-apply removal of `peerswarm.toml`!).
    - Any nested `.git` (file OR directory) at depth 1..4 refuses with `protected_nested_git_metadata_git`,
      and depth > 4 fails closed with `protected_content_marker_scan_depth_exceeded`, at both plan & apply
      (incl. mid-apply injection of nested `.git` file/dir!).
    - Closed item ID in dir name is mandatory (missing/open/unknown item ID refuses)."""
    tmp = cluster['tmp']
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    fake_dk = _make_fake_docker(tmp / 'dk_g13a_strict', tmp / 'dk_g13a_strict.json', [])
    remote_state = tmp / 'remote_g13a_repo' / 'peerswarm.state'
    remote_cache = remote_state / 'caches'
    remote_cache.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS worktrees (
            path TEXT PRIMARY KEY,
            peer_id TEXT NOT NULL DEFAULT 'agy',
            task_slug TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            item_id INTEGER,
            created_at TEXT NOT NULL DEFAULT '2026-12-10T00:00:00Z'
        )
    """)
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (612, 't612', 'done', '', 'work/agy/valid-closed-612')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (613, 't613', 'open', '', 'work/agy/t613')")
    for bound_name in (
        'closed-612', 'no-toml-612', 'no-scripts-612', 'sym-toml-612', 'dir-toml-612',
        'file-scripts-612', 'sym-scripts-612', 'nested-git-file-d1-612', 'nested-git-dir-d1-612',
        'nested-git-file-d4-612', 'nested-git-dir-d4-612', 'depth-gt4-612',
        'mid-rm-toml-612', 'mid-add-gitfile-612', 'mid-add-gitdir-612',
    ):
        conn.execute(
            "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id) VALUES (?, 'agy', ?, ?, 612)",
            (f'/home/tj/Developer/cute-worktrees/{bound_name}', bound_name, f'work/agy/{bound_name}'),
        )
    conn.commit()
    conn.close()

    def _make_snap(d: Path) -> Path:
        _make_file(d / 'peerswarm.toml', age=age_80h, content=b'[project]\nname = "cuteafd"\n')
        _make_file(d / 'scripts/check.py', age=age_80h, content=b'pass\n')
        return d

    # 1. [worktrees].extra_roots ONLY -> monitoring-only, NEVER forwarded to remote_worktree_extra_roots!
    extra_only_root = tmp / 'extra-only-monitor'
    _make_snap(extra_only_root / 'closed-612')
    _backdate_tree(extra_only_root / 'closed-612', age=age_80h)
    base_cfg_text = cluster['config'].read_text(encoding='utf-8')
    cluster['config'].write_text(
        base_cfg_text + f'\n[worktrees]\nextra_roots = ["{extra_only_root}"]\n',
        encoding='utf-8',
    )
    inv_mon = mh.load_cluster_inventory(cluster['config'])
    assert inv_mon.remote_nogit_gc_roots == []
    seen_remote_payload: dict = {}

    def run_maxq_capture(host: str, payload: dict, timeout: int) -> dict:
        seen_remote_payload.clear()
        seen_remote_payload.update(payload)
        return agent.run_host_agent({
            **payload, 'cache_root': str(remote_cache), 'docker_bin': str(fake_dk),
        })

    ec_mon, rep_mon = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_maxq_capture,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_mon == 0, rep_mon
    assert seen_remote_payload['remote_worktree_extra_roots'] == []
    assert rep_mon['hosts'][0]['candidates'] == []
    assert (extra_only_root / 'closed-612/peerswarm.toml').is_file()

    # 2. Explicit [worktrees].remote_nogit_gc_roots opts in gc_root on remote hosts ONLY (not local)!
    gc_root = tmp / 'explicit-nogit-gc-root'
    gc_root.mkdir(parents=True, exist_ok=True)
    cluster['config'].write_text(
        base_cfg_text
        + f'\n[worktrees]\nextra_roots = ["{extra_only_root}"]\nremote_nogit_gc_roots = ["{gc_root}"]\n',
        encoding='utf-8',
    )
    inv_opt = mh.load_cluster_inventory(cluster['config'])
    assert inv_opt.remote_nogit_gc_roots == [str(gc_root)]

    # Valid closed-item CuteAFD snapshot -> qualifies & removes!
    _make_snap(gc_root / 'valid-closed-612')
    _backdate_tree(gc_root / 'valid-closed-612', age=age_80h)

    # Snapshot marker failures (`not_cuteafd_snapshot`):
    # (a) missing peerswarm.toml
    _make_file(gc_root / 'no-toml-612/scripts/a.py', age=age_80h)
    _backdate_tree(gc_root / 'no-toml-612', age=age_80h)
    # (b) missing scripts/
    _make_file(gc_root / 'no-scripts-612/peerswarm.toml', age=age_80h)
    _backdate_tree(gc_root / 'no-scripts-612', age=age_80h)
    # (c) symlink peerswarm.toml (O_NOFOLLOW refusal!)
    ext_toml = _make_file(tmp / 'ext_peerswarm.toml', age=age_80h, content=b'[project]\n')
    _make_file(gc_root / 'sym-toml-612/scripts/a.py', age=age_80h)
    os.symlink(ext_toml, gc_root / 'sym-toml-612/peerswarm.toml')
    _backdate_tree(gc_root / 'sym-toml-612', age=age_80h)
    # (d) peerswarm.toml is a directory
    _make_file(gc_root / 'dir-toml-612/peerswarm.toml/sub.txt', age=age_80h)
    _make_file(gc_root / 'dir-toml-612/scripts/a.py', age=age_80h)
    _backdate_tree(gc_root / 'dir-toml-612', age=age_80h)
    # (e) scripts is a regular file
    _make_file(gc_root / 'file-scripts-612/peerswarm.toml', age=age_80h)
    _make_file(gc_root / 'file-scripts-612/scripts', age=age_80h)
    _backdate_tree(gc_root / 'file-scripts-612', age=age_80h)
    # (f) scripts is a symlink to a directory (O_NOFOLLOW refusal!)
    ext_scripts = tmp / 'ext_scripts_dir'
    _make_file(ext_scripts / 'a.py', age=age_80h)
    _make_file(gc_root / 'sym-scripts-612/peerswarm.toml', age=age_80h)
    os.symlink(ext_scripts, gc_root / 'sym-scripts-612/scripts')
    _backdate_tree(gc_root / 'sym-scripts-612', age=age_80h)

    # Nested `.git` failures at depths 1 and 4 (both file AND directory) + depth > 4 fail-closed:
    _make_snap(gc_root / 'nested-git-file-d1-612')
    _make_file(gc_root / 'nested-git-file-d1-612/sub/.git', age=age_80h, content=b'gitdir: /x\n')
    _backdate_tree(gc_root / 'nested-git-file-d1-612', age=age_80h)

    _make_snap(gc_root / 'nested-git-dir-d1-612')
    _make_file(gc_root / 'nested-git-dir-d1-612/sub/.git/HEAD', age=age_80h, content=b'ref: refs/heads/dev\n')
    _backdate_tree(gc_root / 'nested-git-dir-d1-612', age=age_80h)

    _make_snap(gc_root / 'nested-git-file-d4-612')
    _make_file(gc_root / 'nested-git-file-d4-612/a/b/c/d/.git', age=age_80h, content=b'gitdir: /x\n')
    _backdate_tree(gc_root / 'nested-git-file-d4-612', age=age_80h)

    _make_snap(gc_root / 'nested-git-dir-d4-612')
    _make_file(gc_root / 'nested-git-dir-d4-612/a/b/c/d/.git/HEAD', age=age_80h, content=b'ref: refs/heads/dev\n')
    _backdate_tree(gc_root / 'nested-git-dir-d4-612', age=age_80h)

    _make_snap(gc_root / 'depth-gt4-612')
    _make_file(gc_root / 'depth-gt4-612/a/b/c/d/e/leaf.txt', age=age_80h)
    _backdate_tree(gc_root / 'depth-gt4-612', age=age_80h)

    # Item-ID policy failures: missing item ID, open item ID (#613), unknown item ID (#7777)
    for bad_item_name in ('no-item-id-snap', 'open-item-613', 'unknown-item-7777'):
        _make_snap(gc_root / bad_item_name)
        _backdate_tree(gc_root / bad_item_name, age=age_80h)

    # Mid-apply mutation traps (valid at plan, mutated before apply while preserving old mtime!):
    mid_rm_toml = _make_snap(gc_root / 'mid-rm-toml-612')
    _backdate_tree(mid_rm_toml, age=age_80h)
    mid_add_git_file = _make_snap(gc_root / 'mid-add-gitfile-612')
    _backdate_tree(mid_add_git_file, age=age_80h)
    mid_add_git_dir = _make_snap(gc_root / 'mid-add-gitdir-612')
    _backdate_tree(mid_add_git_dir, age=age_80h)

    local_payload: dict = {}

    def capture_local(payload: dict) -> dict:
        local_payload.update(payload)
        return agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    plan_file = tmp / 'g13a_strict_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='raptor,maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        local_runner=capture_local, remote_runner=run_maxq_capture,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    assert local_payload['remote_worktree_extra_roots'] == []
    assert seen_remote_payload['remote_worktree_extra_roots'] == [str(gc_root)]

    h_maxq = [h for h in rep_p['hosts'] if h['host'] == 'maxq'][0]
    pref = f'worktree-extra/{gc_root.name}'
    cand_rels = {c['rel'] for c in h_maxq['candidates']}
    assert cand_rels == {
        f'{pref}/valid-closed-612',
        f'{pref}/mid-rm-toml-612',
        f'{pref}/mid-add-gitfile-612',
        f'{pref}/mid-add-gitdir-612',
    }, cand_rels

    kept_by_rel = {k['rel']: k for k in h_maxq['kept']}
    for snap_bad in ('no-toml-612', 'no-scripts-612', 'sym-toml-612', 'dir-toml-612', 'file-scripts-612', 'sym-scripts-612'):
        assert 'not_cuteafd_snapshot' in kept_by_rel[f'{pref}/{snap_bad}']['reason_keys'], snap_bad
    for ng in ('nested-git-file-d1-612', 'nested-git-dir-d1-612', 'nested-git-file-d4-612', 'nested-git-dir-d4-612'):
        assert 'protected_nested_git_metadata_git' in kept_by_rel[f'{pref}/{ng}']['reason_keys'], ng
    assert 'protected_content_marker_scan_depth_exceeded' in kept_by_rel[f'{pref}/depth-gt4-612']['reason_keys']
    assert 'not_bound_to_closed_worktree' in kept_by_rel[f'{pref}/no-item-id-snap']['reason_keys']
    assert 'not_bound_to_closed_worktree' in kept_by_rel[f'{pref}/unknown-item-7777']['reason_keys']
    assert 'active_open_item' in kept_by_rel[f'{pref}/open-item-613']['reason_keys']

    # Apply-time mutations (preserving 80h mtime!):
    (mid_rm_toml / 'peerswarm.toml').unlink()
    _backdate_tree(mid_rm_toml, age=age_80h)
    _make_file(mid_add_git_file / 'nested/.git', age=age_80h, content=b'gitdir: /late\n')
    _backdate_tree(mid_add_git_file, age=age_80h)
    _make_file(mid_add_git_dir / 'nested/.git/HEAD', age=age_80h, content=b'ref: refs/heads/late\n')
    _backdate_tree(mid_add_git_dir, age=age_80h)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_maxq_capture,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []

    # Only valid-closed-612 was deleted; ALL guarded & mid-mutated dirs survived!
    assert not (gc_root / 'valid-closed-612').exists()
    assert (extra_only_root / 'closed-612/peerswarm.toml').is_file()
    assert (mid_rm_toml / 'scripts/check.py').is_file()
    assert (mid_add_git_file / 'nested/.git').is_file()
    assert (mid_add_git_dir / 'nested/.git/HEAD').is_file()
    for surviving in (
        'no-toml-612', 'no-scripts-612', 'sym-toml-612', 'dir-toml-612',
        'file-scripts-612', 'sym-scripts-612', 'nested-git-file-d1-612',
        'nested-git-dir-d1-612', 'nested-git-file-d4-612', 'nested-git-dir-d4-612',
        'depth-gt4-612', 'no-item-id-snap', 'open-item-613', 'unknown-item-7777',
    ):
        assert (gc_root / surviving).is_dir(), surviving

    # Direct apply-loop descriptor check: `_open_secondary_candidate_fd` refuses non-snapshot too!
    gfd = os.open(gc_root, agent._ROOT_OPEN_FLAGS)
    try:
        opened = agent._open_secondary_candidate_fd(gfd, gc_root, mid_rm_toml, 'remote_worktree_extra')
        assert opened[-1] == 'not_cuteafd_snapshot', opened
    finally:
        os.close(gfd)


def test_g11_and_remote_tmp_proc_net_unix_live_socket_guard_plan_and_apply(cluster, monkeypatch):
    """Review #3663 IMPORTANT 2:
    - `_load_live_unix_socket_paths(proc_root=...)` parses `/proc/net/unix` field 8+ (incl. paths
      with spaces), ignores empty paths and abstract `@...` sockets, resolves paths safely, and
      fails closed when `/proc/net/unix` is unreadable.
    - Both `/var/tmp` (`remote_var_tmp`) AND `/tmp` (`remote_tmp`) sweeps refuse candidates holding
      any live filesystem unix socket at BOTH plan and apply (incl. mid-apply socket appearance),
      ignore abstract `@foo` sockets, and fail closed with `unix_sockets_unreadable` when
      `/proc/net/unix` cannot be read."""
    tmp = cluster['tmp']
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0

    # 1. Direct helper unit test (`proc_root=...`)
    fake_proc = tmp / 'fake_proc_unix'
    (fake_proc / 'net').mkdir(parents=True)
    sym_alias = tmp / 'sock_alias_dir'
    real_sock_dir = tmp / 'sock_real_dir'
    real_sock_dir.mkdir(parents=True)
    os.symlink(real_sock_dir, sym_alias)
    (fake_proc / 'net' / 'unix').write_text(
        'Num       RefCount Protocol Flags    Type St Inode Path\n'
        '0000000000000000: 00000003 00000000 00000000 0001 03 1001\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 1002 @abstract_daemon\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 1003 @/var/tmp/cuteafd-abs/sock\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 1004 relative/daemon.sock\n'
        f'0000000000000000: 00000002 00000000 00010000 0001 01 1005 {sym_alias}/my daemon.sock\n',
        encoding='utf-8',
    )
    socks, err = agent._load_live_unix_socket_paths(proc_root=fake_proc)
    assert err == ''
    assert socks is not None
    assert (sym_alias / 'my daemon.sock') in socks
    assert (real_sock_dir / 'my daemon.sock') in socks
    assert Path('relative/daemon.sock') in socks
    assert not any(str(p).startswith('@') for p in socks)
    assert agent._find_live_unix_socket_reason(real_sock_dir, socks, err).startswith('live_unix_socket_in_use:')

    # Missing/unreadable `/proc/net/unix` -> fail closed!
    socks_bad, err_bad = agent._load_live_unix_socket_paths(proc_root=tmp / 'no_such_proc')
    assert socks_bad is None
    assert err_bad.startswith('unix_sockets_unreadable:')

    # 2. End-to-end plan & apply on BOTH `/var/tmp` AND `/tmp`!
    remote_tmp = tmp / 'fake_rtmp_unix'
    remote_var_tmp = tmp / 'fake_rvtmp_unix'
    remote_tmp.mkdir(parents=True)
    remote_var_tmp.mkdir(parents=True)

    # `/var/tmp`: live-sock dir (kept), mid-apply-sock dir (planned, refused at apply), idle+abstract dir (removed)
    vt_live = remote_var_tmp / 'cuteafd-vt-live'
    vt_mid = remote_var_tmp / 'cuteafd-vt-mid'
    vt_idle = remote_var_tmp / 'cuteafd-vt-idle'
    # `/tmp`: live-sock dir (kept), mid-apply-sock dir (planned, refused at apply), idle+abstract dir (removed)
    t_live = remote_tmp / 'cuteafd-tmp-live'
    t_mid = remote_tmp / 'cuteafd-tmp-mid'
    t_idle = remote_tmp / 'cuteafd-tmp-idle'
    for d in (vt_live, vt_mid, vt_idle, t_live, t_mid, t_idle):
        _make_file(d / 'state.dat', age=age_80h)
        _backdate_tree(d, age=age_80h)

    proc_unix_file = tmp / 'proc_net_unix_live'
    proc_unix_file.write_text(
        'Num       RefCount Protocol Flags    Type St Inode Path\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 2001 @foo\n'
        f'0000000000000000: 00000002 00000000 00010000 0001 01 2002 @{vt_idle}/sock\n'
        f'0000000000000000: 00000002 00000000 00010000 0001 01 2003 @{t_idle}/sock\n'
        f'0000000000000000: 00000002 00000000 00010000 0001 01 2004 {vt_live}/daemon.sock\n'
        f'0000000000000000: 00000002 00000000 00010000 0001 01 2005 {t_live}/sub/daemon.sock\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(agent, '_PROC_NET_UNIX_PATH', str(proc_unix_file))

    fake_dk = _make_fake_docker(tmp / 'dk_unix_sock', tmp / 'dk_unix_sock.json', [])
    plan_file = tmp / 'unix_sock_plan.json'

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload, 'cache_root': str(cluster['remote_caches']['maxq']), 'docker_bin': str(fake_dk),
        })

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        remote_runner=run_maxq, remote_tmp_root=remote_tmp, remote_var_tmp_root=remote_var_tmp,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    h0 = rep_p['hosts'][0]
    cand_rels = {c['rel'] for c in h0['candidates']}
    assert cand_rels == {
        'var-tmp-root/cuteafd-vt-mid',
        'var-tmp-root/cuteafd-vt-idle',
        'tmp-root/cuteafd-tmp-mid',
        'tmp-root/cuteafd-tmp-idle',
    }, cand_rels
    kept_by_rel = {k['rel']: k for k in h0['kept']}
    assert 'live_unix_socket_in_use' in kept_by_rel['var-tmp-root/cuteafd-vt-live']['reason_keys']
    assert 'live_unix_socket_in_use' in kept_by_rel['tmp-root/cuteafd-tmp-live']['reason_keys']

    # Exercise direct per-candidate re-check during apply: inject mid-apply sockets ONLY AFTER
    # apply's fresh `_plan_host_filesystem` completes (simulating a daemon binding right before unlink!).
    orig_load_socks = agent._load_live_unix_socket_paths
    load_calls = {'n': 0}

    def _inject_socket_on_recheck(proc_root=None):
        load_calls['n'] += 1
        # Call 1 = fresh `_plan_host_filesystem` inside apply; call >= 2 = per-candidate apply recheck!
        if load_calls['n'] >= 2:
            proc_unix_file.write_text(
                'Num       RefCount Protocol Flags    Type St Inode Path\n'
                f'0000000000000000: 00000002 00000000 00010000 0001 01 2004 {vt_live}/daemon.sock\n'
                f'0000000000000000: 00000002 00000000 00010000 0001 01 2005 {t_live}/sub/daemon.sock\n'
                f'0000000000000000: 00000002 00000000 00010000 0001 01 2006 {vt_mid}/late.sock\n'
                f'0000000000000000: 00000002 00000000 00010000 0001 01 2007 {t_mid}/late.sock\n',
                encoding='utf-8',
            )
        return orig_load_socks(proc_root=proc_root)

    monkeypatch.setattr(agent, '_load_live_unix_socket_paths', _inject_socket_on_recheck)
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_maxq, remote_tmp_root=remote_tmp, remote_var_tmp_root=remote_var_tmp,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    assert not vt_idle.exists()
    assert not t_idle.exists()
    assert (vt_live / 'state.dat').is_file()
    assert (t_live / 'state.dat').is_file()
    assert (vt_mid / 'state.dat').is_file()
    assert (t_mid / 'state.dat').is_file()
    kept_a = {k['rel']: k for k in rep_a['hosts'][0]['kept']}
    assert 'rechecked_live_unix_socket_in_use' in kept_a['var-tmp-root/cuteafd-vt-mid']['reason_keys']
    assert 'rechecked_live_unix_socket_in_use' in kept_a['tmp-root/cuteafd-tmp-mid']['reason_keys']

    # 3. Unreadable `/proc/net/unix` -> fails closed at BOTH plan AND apply for both `/tmp` and `/var/tmp`!
    monkeypatch.setattr(agent, '_load_live_unix_socket_paths', orig_load_socks)
    _make_file(remote_var_tmp / 'cuteafd-vt-unreadable/a.bin', age=age_80h)
    _backdate_tree(remote_var_tmp / 'cuteafd-vt-unreadable', age=age_80h)
    _make_file(remote_tmp / 'cuteafd-tmp-unreadable/a.bin', age=age_80h)
    _backdate_tree(remote_tmp / 'cuteafd-tmp-unreadable', age=age_80h)
    proc_unix_file.unlink()

    ec_u, rep_u = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_maxq, remote_tmp_root=remote_tmp, remote_var_tmp_root=remote_var_tmp,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_u == 0, rep_u
    assert rep_u['hosts'][0]['candidates'] == []
    kept_u = {k['rel']: k for k in rep_u['hosts'][0]['kept']}
    assert 'unix_sockets_unreadable' in kept_u['var-tmp-root/cuteafd-vt-unreadable']['reason_keys']
    assert 'unix_sockets_unreadable' in kept_u['tmp-root/cuteafd-tmp-unreadable']['reason_keys']


def test_g13b_active_job_unit_bases_none_propagation_on_missing_jobs_columns_or_table(cluster):
    """Review #3663 NIT 4:
    - When `jobs` is missing any unit-tracking column (`unit_name`, `log_path`, or `exit_file`),
      `load_peerswarm_liveness` returns `active_job_unit_bases = None` (NOT an empty set/list),
      `run_multihost_gc` forwards `None` in the host payload (NOT `[]`), and the host agent refuses
      `remote_unit` sweeping with `protected_active_job_units_unavailable` at BOTH plan and apply.
    - When the `jobs` table itself is missing, `load_peerswarm_liveness` raises `LivenessError`."""
    tmp = cluster['tmp']
    inv = mh.load_cluster_inventory(cluster['config'])

    # 1. Missing `jobs` table -> fail-closed LivenessError!
    db_no_jobs = tmp / 'no_jobs_table.db'
    c0 = _init_peerswarm_db(db_no_jobs)
    c0.execute('DROP TABLE jobs')
    c0.commit()
    c0.close()
    with pytest.raises(mh.LivenessError, match="missing required table 'jobs'"):
        mh.load_peerswarm_liveness(db_no_jobs, inv)

    # 2. Missing each unit-tracking column -> `load_peerswarm_liveness` returns `active_job_unit_bases = None`!
    for omit_col in ('unit_name', 'log_path', 'exit_file'):
        db_part = tmp / f'jobs_missing_{omit_col}.db'
        cols = [
            'id INTEGER PRIMARY KEY AUTOINCREMENT',
            'name TEXT NOT NULL',
            'host TEXT NOT NULL DEFAULT "local"',
            'peer_id TEXT',
            'workdir TEXT NOT NULL DEFAULT ""',
            'locks_json TEXT NOT NULL DEFAULT "[]"',
            'command TEXT NOT NULL DEFAULT ""',
            'status TEXT NOT NULL DEFAULT "running"',
        ]
        if omit_col != 'unit_name':
            cols.append('unit_name TEXT NOT NULL DEFAULT ""')
        if omit_col != 'log_path':
            cols.append('log_path TEXT NOT NULL DEFAULT ""')
        if omit_col != 'exit_file':
            cols.append('exit_file TEXT NOT NULL DEFAULT ""')
        cp = _init_peerswarm_db(db_part)
        cp.execute('DROP TABLE jobs')
        cp.execute(f"CREATE TABLE jobs ({', '.join(cols)})")
        cp.commit()
        cp.close()
        liv_p = mh.load_peerswarm_liveness(db_part, inv)
        assert liv_p.active_job_unit_bases is None, f'expected None when {omit_col} missing'

    # 3. End-to-end multihost -> host agent: replace cluster DB `jobs` without `unit_name`/`log_path`/`exit_file`,
    #    verify multihost sends `active_job_unit_bases=None` and host agent refuses 15-day-old remote-units!
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute('DROP TABLE jobs')
    conn.execute("""
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            host TEXT NOT NULL DEFAULT 'local',
            peer_id TEXT,
            workdir TEXT NOT NULL DEFAULT '',
            locks_json TEXT NOT NULL DEFAULT '[]',
            command TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'running'
        )
    """)
    conn.commit()
    conn.close()

    remote_state = tmp / 'remote_nit4_repo' / 'peerswarm.state'
    remote_cache = remote_state / 'caches'
    remote_cache.mkdir(parents=True, exist_ok=True)
    ru_dir = remote_state / 'work' / 'data' / 'remote-units'
    age_15d = FIXED_NOW.timestamp() - 360.0 * 3600.0
    stale_log = _make_file(ru_dir / 'peerswarm-cuteafd-old-20261201-000000.log', age=age_15d, content=b'old\n')

    fake_dk = _make_fake_docker(tmp / 'dk_nit4', tmp / 'dk_nit4.json', [])
    captured_payload: dict = {}

    def run_maxq_nit4(host: str, payload: dict, timeout: int) -> dict:
        captured_payload.clear()
        captured_payload.update(payload)
        return agent.run_host_agent({
            **payload, 'cache_root': str(remote_cache), 'docker_bin': str(fake_dk),
        })

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_maxq_nit4,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    assert 'active_job_unit_bases' in captured_payload
    assert captured_payload['active_job_unit_bases'] is None
    assert rep_p['hosts'][0]['candidates'] == []
    kept_ru = [k for k in rep_p['hosts'][0]['kept'] if k['rel'].endswith('peerswarm-cuteafd-old-20261201-000000.log')]
    assert kept_ru and 'protected_active_job_units_unavailable' in kept_ru[0]['reason_keys']

    # Apply also refuses to delete stale_log when active_job_unit_bases is None!
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', now_utc=FIXED_NOW,
        remote_runner=run_maxq_nit4,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert captured_payload['active_job_unit_bases'] is None
    assert stale_log.is_file()


def test_g13a_closed_worktree_db_bindings_reject_arbitrary_digits_and_fail_closed(cluster):
    """Review #3670 IMPORTANT:
    - G13a (`remote_worktree_extra`) MUST bind positive closed-item proof strictly to real
      PeerSwarm SQLite `items`/`worktrees` records (`closed_worktree_names`), NEVER accepting
      arbitrary embedded digit runs (`review-3453`, `snap-427f7b93`, `backup-2026`) even when
      items 3453, 427, and 2026 are closed in SQLite!
    - Candidates matching a closed item's `branch` leaf OR a closed `worktrees.path` basename
      (and NOT matching any open item or active/unlinked worktree) qualify and remove cleanly.
    - Any basename that also appears on an open/in_progress/review/blocked item OR an active/
      unlinked `worktrees` row is excluded and REFUSED (`not_bound_to_closed_worktree`).
    - Missing `items` table / `closed_worktree_names=None` fails closed with
      `protected_closed_worktree_bindings_unavailable` at BOTH plan and apply (incl. mid-apply)."""
    tmp = cluster['tmp']
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0
    gc_root = tmp / 'cute-worktrees-r3670'
    gc_root.mkdir(parents=True, exist_ok=True)
    cfg_text = cluster['config'].read_text(encoding='utf-8')
    cluster['config'].write_text(
        cfg_text + f'\n[worktrees]\nremote_nogit_gc_roots = ["{gc_root}"]\n',
        encoding='utf-8',
    )

    remote_state = tmp / 'remote_r3670_repo' / 'peerswarm.state'
    remote_cache = remote_state / 'caches'
    remote_cache.mkdir(parents=True, exist_ok=True)
    fake_dk = _make_fake_docker(tmp / 'dk_r3670', tmp / 'dk_r3670.json', [])

    def _make_snap(name: str) -> Path:
        d = gc_root / name
        _make_file(d / 'peerswarm.toml', age=age_80h, content=b'[project]\nname = "cuteafd"\n')
        _make_file(d / 'scripts/check.py', age=age_80h, content=b'pass\n')
        _backdate_tree(d, age=age_80h)
        return d

    # 1. Populate DB with closed items 3453, 427, 2026 (plus conflict items & worktrees).
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("""
        CREATE TABLE worktrees (
            path TEXT PRIMARY KEY,
            peer_id TEXT NOT NULL DEFAULT 'agy',
            task_slug TEXT NOT NULL DEFAULT '',
            branch TEXT NOT NULL DEFAULT '',
            item_id INTEGER,
            created_at TEXT NOT NULL DEFAULT '2026-12-10T00:00:00Z'
        )
    """)
    # Closed items 3453, 427, 2026 with REAL distinct branches/worktrees:
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (3453, 't3453', 'done', '', 'work/agy/real-branch-3453')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (427, 't427', 'done', '', 'work/claude/real-bms-427')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (2026, 't2026', 'cancelled', '', 'work/codex/real-2026-plan')")
    # Closed worktree bound via worktrees.path basename (linked to closed item #427):
    conn.execute(
        "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id) "
        "VALUES ('/home/tj/Developer/cute-worktrees/wt-closed-path-427', 'claude', 'wt-closed-path-427', 'work/claude/alt-427', 427)"
    )
    # Mid-apply revocation target (closed at plan, then reused by an open item before apply):
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (428, 't428', 'done', '', 'work/agy/mid-reopen-428')")
    # Conflict A: same basename on BOTH a closed item AND an open/in_progress/review/blocked item -> MUST BE REFUSED!
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (701, 'c701', 'done', '', 'work/agy/shared-open-conflict')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (702, 'o702', 'review', '', 'work/claude/shared-open-conflict')")
    # Conflict B: same basename on a closed item AND an active/unlinked worktrees row (item_id IS NULL) -> MUST BE REFUSED!
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (703, 'c703', 'done', '', 'work/agy/shared-unlinked-wt')")
    conn.execute(
        "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id) "
        "VALUES ('/home/tj/Developer/cute-worktrees/shared-unlinked-wt', 'agy', 'shared-unlinked-wt', 'work/agy/shared-unlinked-wt', NULL)"
    )
    # Conflict C: same basename on a closed item AND a worktrees row linked to an open item -> MUST BE REFUSED!
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (704, 'c704', 'done', '', 'work/agy/shared-active-wt')")
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (705, 'o705', 'blocked', '', 'work/codex/other-705')")
    conn.execute(
        "INSERT INTO worktrees (path, peer_id, task_slug, branch, item_id) "
        "VALUES ('/home/tj/Developer/cute-worktrees/shared-active-wt', 'codex', 'shared-active-wt', 'work/codex/other-705', 705)"
    )
    # Generic protected branch/path names on closed items MUST NEVER enter closed_worktree_names!
    conn.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (706, 'c706', 'done', '/home/tj/Developer/cuteafd/main', 'dev')")
    conn.commit()
    conn.close()

    # Check dynamic PRAGMA table_info directly with both full schema and minimal (path, item_id) worktrees schema!
    inv = mh.load_cluster_inventory(cluster['config'])
    liv_full = mh.load_peerswarm_liveness(cluster['db'], inv)
    assert liv_full.closed_worktree_names is not None
    assert 'real-branch-3453' in liv_full.closed_worktree_names
    assert 'wt-closed-path-427' in liv_full.closed_worktree_names
    assert 'mid-reopen-428' in liv_full.closed_worktree_names
    for forbidden in (
        'review-3453', 'snap-427f7b93', 'backup-2026',
        'shared-open-conflict', 'shared-unlinked-wt', 'shared-active-wt',
        'dev', 'main',
    ):
        assert forbidden not in liv_full.closed_worktree_names, forbidden

    db_min_wt = tmp / 'minimal_worktrees_schema.db'
    cm = _init_peerswarm_db(db_min_wt)
    cm.execute('CREATE TABLE worktrees (path TEXT PRIMARY KEY, item_id INTEGER)')
    cm.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (801, 'c801', 'done', '', 'work/agy/min-branch-801')")
    cm.execute("INSERT INTO worktrees (path, item_id) VALUES ('/x/min-closed-wt', 801)")
    cm.execute("INSERT INTO worktrees (path, item_id) VALUES ('/x/min-unlinked-wt', NULL)")
    cm.commit()
    cm.close()
    liv_min = mh.load_peerswarm_liveness(db_min_wt, inv)
    assert liv_min.closed_worktree_names == {'min-branch-801', 'min-closed-wt'}

    # Create snapshots in gc_root:
    # Arbitrary digit-run decoys (MUST ALL BE REFUSED with not_bound_to_closed_worktree!):
    for decoy in ('review-3453', 'snap-427f7b93', 'backup-2026', 'dev', 'main'):
        _make_snap(decoy)
    # Conflict dirs (MUST ALL BE REFUSED!):
    for conflict in ('shared-open-conflict', 'shared-unlinked-wt', 'shared-active-wt'):
        _make_snap(conflict)
    # Genuine DB-bound closed snapshots (MUST QUALIFY!):
    _make_snap('real-branch-3453')
    _make_snap('wt-closed-path-427')
    _make_snap('mid-reopen-428')

    captured_payload: dict = {}

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        captured_payload.clear()
        captured_payload.update(payload)
        return agent.run_host_agent({
            **payload, 'cache_root': str(remote_cache), 'docker_bin': str(fake_dk),
        })

    plan_file = tmp / 'r3670_plan.json'
    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    pref = f'worktree-extra/{gc_root.name}'
    cand_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
    assert cand_rels == {
        f'{pref}/real-branch-3453',
        f'{pref}/wt-closed-path-427',
        f'{pref}/mid-reopen-428',
    }, cand_rels

    kept_by_rel = {k['rel']: k for k in rep_p['hosts'][0]['kept']}
    for refused in (
        'review-3453', 'snap-427f7b93', 'backup-2026', 'dev', 'main',
        'shared-open-conflict', 'shared-unlinked-wt', 'shared-active-wt',
    ):
        assert 'not_bound_to_closed_worktree' in kept_by_rel[f'{pref}/{refused}']['reason_keys'], (
            refused, kept_by_rel[f'{pref}/{refused}']
        )

    # Between plan and apply, open a new active item reusing `mid-reopen-428` -> MUST refuse at apply!
    conn2 = sqlite3.connect(str(cluster['db']))
    conn2.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (999, 'reopened', 'in_progress', '', 'work/agy/mid-reopen-428')")
    conn2.commit()
    conn2.close()

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    assert not (gc_root / 'real-branch-3453').exists()
    assert not (gc_root / 'wt-closed-path-427').exists()
    # Mid-reopened + ALL decoys + ALL conflict dirs MUST survive!
    for survived in (
        'mid-reopen-428', 'review-3453', 'snap-427f7b93', 'backup-2026', 'dev', 'main',
        'shared-open-conflict', 'shared-unlinked-wt', 'shared-active-wt',
    ):
        assert (gc_root / survived / 'peerswarm.toml').is_file(), survived

    # 2. Fail-closed when `closed_worktree_names` is `None` (missing `items` table in DB OR omitted in payload)
    #    at BOTH plan AND apply (including pre-approved plan passed to apply when DB loses `items`!).
    still_bound = _make_snap('still-bound-snap')
    conn3 = sqlite3.connect(str(cluster['db']))
    conn3.execute("INSERT INTO items (id, title, status, worktree_path, branch) VALUES (888, 'c888', 'done', '', 'work/agy/still-bound-snap')")
    conn3.commit()
    conn3.close()
    plan_before_drop = tmp / 'r3670_before_drop_plan.json'
    ec_bp, rep_bp = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_before_drop, now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_bp == 0, rep_bp
    assert {c['rel'] for c in rep_bp['hosts'][0]['candidates']} == {f'{pref}/still-bound-snap'}

    # Drop `items` table -> load_peerswarm_liveness returns closed_worktree_names=None!
    conn4 = sqlite3.connect(str(cluster['db']))
    conn4.execute('DROP TABLE items')
    conn4.commit()
    conn4.close()
    liv_no_items = mh.load_peerswarm_liveness(cluster['db'], inv)
    assert liv_no_items.closed_worktree_names is None

    # Plan fails closed with protected_closed_worktree_bindings_unavailable!
    ec_np, rep_np = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_np == 0, rep_np
    assert captured_payload['closed_worktree_names'] is None
    assert rep_np['hosts'][0]['candidates'] == []
    kept_np = {k['rel']: k for k in rep_np['hosts'][0]['kept']}
    assert 'protected_closed_worktree_bindings_unavailable' in kept_np[f'{pref}/still-bound-snap']['reason_keys']

    # Apply with pre-approved plan ALSO fails closed when closed_worktree_names is None!
    ec_na, rep_na = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_before_drop,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_maxq,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_na == 0, rep_na
    assert captured_payload['closed_worktree_names'] is None
    assert (still_bound / 'peerswarm.toml').is_file()
    kept_na = {k['rel']: k for k in rep_na['hosts'][0]['kept']}
    assert 'protected_closed_worktree_bindings_unavailable' in kept_na[f'{pref}/still-bound-snap']['reason_keys']

    # Direct host-agent call omitting `closed_worktree_names` also fails closed!
    res_direct = agent.run_host_agent({
        'host': 'maxq', 'role': 'quant-and-cpu-gate', 'is_remote': True, 'mode': 'plan',
        'cleanup_class': 'scraps', 'older_than_hours': 3.0, 'now_utc': FIXED_NOW.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'cache_root': str(remote_cache), 'remote_worktree_extra_roots': [str(gc_root)],
        'item_policy': {'open_item_ids': [], 'closed_item_ids': [888]},
        'require_docker': True, 'docker_bin': str(fake_dk),
    })
    assert res_direct['candidates'] == []
    kept_dir = {k['rel']: k for k in res_direct['kept']}
    assert 'protected_closed_worktree_bindings_unavailable' in kept_dir[f'{pref}/still-bound-snap']['reason_keys']


def test_proc_net_unix_relative_socket_paths_protected_plan_and_apply(cluster, monkeypatch):
    """Review #3670 NIT:
    - `_load_live_unix_socket_paths` does NOT silently drop relative filesystem paths from
      `/proc/net/unix` (e.g. a daemon that called `chdir()` then `bind()` with a relative path).
    - `_find_live_unix_socket_reason` protects any candidate holding an `S_ISSOCK` matching a live
      relative `/proc/net/unix` entry (bare filename, `./sub/name.sock`, `../dir/name.sock`, or
      paths with spaces), fails closed on unreadable subdirs when relative sockets exist, and does
      not falsely block sibling directories without matching `S_ISSOCK` files (or stale sockets).
    - Verified BOTH with mocked `/proc/net/unix` (plan + mid-apply recheck) AND against the REAL
      Linux kernel `/proc/net/unix` after `chdir()` -> relative `bind()` -> `chdir()` back!"""
    tmp = cluster['tmp']
    age_80h = FIXED_NOW.timestamp() - 80.0 * 3600.0

    def _create_unix_sock_file(dir_path: Path, rel_name: str, *, keep_open: bool = False):
        full = dir_path / rel_name
        full.parent.mkdir(parents=True, exist_ok=True)
        orig_cwd = os.getcwd()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            os.chdir(full.parent)
            sock.bind(full.name)
            if keep_open:
                sock.listen(1)
        finally:
            os.chdir(orig_cwd)
        if keep_open:
            return sock, full
        sock.close()
        return None, full

    # 1. REAL Linux kernel `/proc/net/unix` verification (no monkeypatching of _PROC_NET_UNIX_PATH!).
    real_cand = tmp / 'cuteafd-real-rel-cand'
    real_clean = tmp / 'cuteafd-real-rel-clean'
    real_cand.mkdir(parents=True)
    real_clean.mkdir(parents=True)
    live_sock, _ = _create_unix_sock_file(real_cand, 'ps_r3670_rel_test.sock', keep_open=True)
    try:
        real_socks, real_err = agent._load_live_unix_socket_paths()
        assert real_err == ''
        assert real_socks is not None
        assert Path('ps_r3670_rel_test.sock') in real_socks
        hit = agent._find_live_unix_socket_reason(real_cand, real_socks, real_err)
        assert hit.startswith('live_unix_socket_in_use:'), hit
        assert 'ps_r3670_rel_test.sock' in hit
        assert agent._find_live_unix_socket_reason(real_clean, real_socks, real_err) == ''
    finally:
        live_sock.close()

    # 2. End-to-end plan + mid-apply recheck with mocked `/proc/net/unix` relative entries.
    remote_tmp = tmp / 'fake_rtmp_rel'
    remote_var_tmp = tmp / 'fake_rvtmp_rel'
    remote_tmp.mkdir(parents=True)
    remote_var_tmp.mkdir(parents=True)

    vt_rel_live = remote_var_tmp / 'cuteafd-vt-rel-live'
    vt_rel_parent = remote_var_tmp / 'cuteafd-vt-rel-parent'
    vt_rel_mid = remote_var_tmp / 'cuteafd-vt-rel-mid'
    vt_regular_decoy = remote_var_tmp / 'cuteafd-vt-reg-decoy'
    vt_stale_sock = remote_var_tmp / 'cuteafd-vt-stale-sock'
    t_rel_live = remote_tmp / 'cuteafd-tmp-rel-live'
    t_clean = remote_tmp / 'cuteafd-tmp-rel-clean'

    for d in (vt_rel_live, vt_rel_parent, vt_rel_mid, vt_regular_decoy, vt_stale_sock, t_rel_live, t_clean):
        _make_file(d / 'state.dat', age=age_80h)
    _create_unix_sock_file(vt_rel_live, 'sub/my daemon.sock')
    _create_unix_sock_file(vt_rel_parent, 'ipc.sock')
    _create_unix_sock_file(vt_rel_mid, 'late_rel.sock')
    # Regular file (NOT S_ISSOCK!) with the same name as a live relative socket must NOT falsely block!
    _make_file(vt_regular_decoy / 'sub/my daemon.sock', age=age_80h, content=b'not a socket')
    # Stale socket whose name is NOT in /proc/net/unix must NOT falsely block!
    _create_unix_sock_file(vt_stale_sock, 'dead_unlisted.sock')
    _create_unix_sock_file(t_rel_live, 'worker.sock')
    for d in (vt_rel_live, vt_rel_parent, vt_rel_mid, vt_regular_decoy, vt_stale_sock, t_rel_live, t_clean):
        _backdate_tree(d, age=age_80h)

    proc_unix_file = tmp / 'proc_net_unix_rel'
    proc_unix_file.write_text(
        'Num       RefCount Protocol Flags    Type St Inode Path\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 3001 ./sub/my daemon.sock\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 3002 ../cuteafd-vt-rel-parent/ipc.sock\n'
        '0000000000000000: 00000002 00000000 00010000 0001 01 3003 worker.sock\n',
        encoding='utf-8',
    )
    monkeypatch.setattr(agent, '_PROC_NET_UNIX_PATH', str(proc_unix_file))

    fake_dk = _make_fake_docker(tmp / 'dk_rel_unix', tmp / 'dk_rel_unix.json', [])
    plan_file = tmp / 'rel_unix_plan.json'

    def run_maxq(host: str, payload: dict, timeout: int) -> dict:
        return agent.run_host_agent({
            **payload, 'cache_root': str(cluster['remote_caches']['maxq']), 'docker_bin': str(fake_dk),
        })

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        remote_runner=run_maxq, remote_tmp_root=remote_tmp, remote_var_tmp_root=remote_var_tmp,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    cand_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
    assert cand_rels == {
        'var-tmp-root/cuteafd-vt-rel-mid',
        'var-tmp-root/cuteafd-vt-reg-decoy',
        'var-tmp-root/cuteafd-vt-stale-sock',
        'tmp-root/cuteafd-tmp-rel-clean',
    }, cand_rels
    kept_by_rel = {k['rel']: k for k in rep_p['hosts'][0]['kept']}
    assert 'live_unix_socket_in_use' in kept_by_rel['var-tmp-root/cuteafd-vt-rel-live']['reason_keys']
    assert 'live_unix_socket_in_use' in kept_by_rel['var-tmp-root/cuteafd-vt-rel-parent']['reason_keys']
    assert 'live_unix_socket_in_use' in kept_by_rel['tmp-root/cuteafd-tmp-rel-live']['reason_keys']

    # Mid-apply appearance of relative `late_rel.sock` in `/proc/net/unix` -> refused at apply recheck!
    orig_load_socks = agent._load_live_unix_socket_paths
    calls = {'n': 0}

    def _inject_rel_on_recheck(proc_root=None):
        calls['n'] += 1
        if calls['n'] >= 2:
            proc_unix_file.write_text(
                'Num       RefCount Protocol Flags    Type St Inode Path\n'
                '0000000000000000: 00000002 00000000 00010000 0001 01 3001 ./sub/my daemon.sock\n'
                '0000000000000000: 00000002 00000000 00010000 0001 01 3002 ../cuteafd-vt-rel-parent/ipc.sock\n'
                '0000000000000000: 00000002 00000000 00010000 0001 01 3003 worker.sock\n'
                '0000000000000000: 00000002 00000000 00010000 0001 01 3004 late_rel.sock\n',
                encoding='utf-8',
            )
        return orig_load_socks(proc_root=proc_root)

    monkeypatch.setattr(agent, '_load_live_unix_socket_paths', _inject_rel_on_recheck)
    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=cluster['raptor_cache'], config_path=cluster['config'], hosts_spec='maxq',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        remote_runner=run_maxq, remote_tmp_root=remote_tmp, remote_var_tmp_root=remote_var_tmp,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    assert not vt_regular_decoy.exists()
    assert not vt_stale_sock.exists()
    assert not t_clean.exists()
    assert (vt_rel_live / 'state.dat').is_file()
    assert (vt_rel_parent / 'state.dat').is_file()
    assert (vt_rel_mid / 'state.dat').is_file()
    assert (t_rel_live / 'state.dat').is_file()
    kept_a = {k['rel']: k for k in rep_a['hosts'][0]['kept']}
    assert 'rechecked_live_unix_socket_in_use' in kept_a['var-tmp-root/cuteafd-vt-rel-mid']['reason_keys']

    # Unreadable subdir when live relative sockets exist -> fails closed!
    if os.getuid() != 0:
        unreadable_dir = tmp / 'cuteafd-rel-unreadable'
        secret_sub = unreadable_dir / 'locked'
        secret_sub.mkdir(parents=True)
        secret_sub.chmod(0o000)
        try:
            socks_r, err_r = orig_load_socks()
            reason_u = agent._find_live_unix_socket_reason(unreadable_dir, socks_r, err_r)
            assert reason_u.startswith('live_unix_socket_in_use:relative_scan_unreadable:'), reason_u
        finally:
            secret_sub.chmod(0o755)


def test_default_plan_timeout_raised_to_900s_and_cli_matches():
    assert mh.DEFAULT_PLAN_TIMEOUT == 900
    cache_gc_cli = (ROOT / 'scripts/dev/cache-gc').read_text(encoding='utf-8')
    assert "parser.add_argument('--remote-timeout', type=int, default=900," in cache_gc_cli


def test_scan_optimizations_preserve_hardlink_dedup_watch_inodes_and_early_reclaim_cache(tmp_path, monkeypatch):
    tree = tmp_path / 'build-tree'
    tree.mkdir()
    age_80h = FIXED_NOW.timestamp() - 80 * 3600
    f1 = _make_file(tree / 'a.o', age=age_80h, content=b'a' * 8192)
    f2 = tree / 'a-hardlink.o'
    os.link(f1, f2)
    f3 = _make_file(tree / 'single.rlib', age=age_80h, content=b'b' * 16384)
    _backdate_tree(tree, age=age_80h)

    watched = {os.lstat(f3).st_ino}
    cutoff = FIXED_NOW.timestamp() - 3 * 3600

    # 1. scan() with watch_inodes records ONLY matching inodes while keeping identical allocated bytes
    #    (including hardlink deduplication across f1/f2!).
    full_cand = agent.Candidate(tree, 'tree')
    agent.scan(full_cand, cutoff, stop_early=False)
    watched_cand = agent.Candidate(tree, 'tree')
    agent.scan(watched_cand, cutoff, stop_early=False, watch_inodes=watched)
    assert watched_cand.allocated == full_cand.allocated
    assert watched_cand.newest == full_cand.newest
    assert watched_cand.inodes == watched
    assert watched_cand.inodes < full_cand.inodes
    assert not watched_cand.stopped_early

    # Hardlink dedup: allocating f1 + f2 counts f1's blocks once, plus f3 + tree dir blocks.
    expected_alloc = (
        os.lstat(tree).st_blocks * 512
        + os.lstat(f1).st_blocks * 512
        + os.lstat(f3).st_blocks * 512
    )
    assert watched_cand.allocated == expected_alloc
    assert agent._measure_kept_bytes(tree) == expected_alloc

    # 2. scan_fd() with watch_inodes matches full scan_fd() allocated bytes & newest mtime.
    tfd = os.open(tree, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        tst = os.fstat(tfd)
        fd_full = agent.Candidate(tree, 'tree')
        agent.scan_fd(fd_full, cutoff, target_fd=tfd, target_stat=tst, stop_early=False)
        fd_watched = agent.Candidate(tree, 'tree')
        agent.scan_fd(fd_watched, cutoff, target_fd=tfd, target_stat=tst, stop_early=False, watch_inodes=watched)
        assert fd_watched.allocated == fd_full.allocated == expected_alloc
        assert fd_watched.newest == fd_full.newest
        assert fd_watched.inodes == watched
    finally:
        os.close(tfd)

    # 3. _scan_tree_cached reuses complete early_reclaim (stop_early=False) scans without re-walking!
    real_scan = agent.scan
    scan_calls = {'n': 0}

    def _counting_scan(*args, **kwargs):
        scan_calls['n'] += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(agent, 'scan', _counting_scan)
    cache: dict = {}
    r1 = agent._scan_tree_cached(tree, cutoff, stop_early=False, scan_cache=cache, cache_cutoff=cutoff, watch_inodes=watched)
    r2 = agent._scan_tree_cached(tree, cutoff, stop_early=False, scan_cache=cache, cache_cutoff=cutoff, watch_inodes=watched)
    r3 = agent._scan_tree_cached(tree, cutoff - 3600, stop_early=True, scan_cache=cache, cache_cutoff=cutoff, watch_inodes=watched)
    assert scan_calls['n'] == 1, f'complete early_reclaim scan must be reused without walking again: {scan_calls}'
    assert r1 == r2 == r3
    # Different watch_inodes set MUST miss cache and re-scan cleanly (fail-closed correctness).
    other_watched = {os.lstat(f1).st_ino}
    r4 = agent._scan_tree_cached(tree, cutoff, stop_early=False, scan_cache=cache, cache_cutoff=cutoff, watch_inodes=other_watched)
    assert scan_calls['n'] == 2
    assert r4[2] == other_watched


def test_stale_running_wip_container_over_48h_emits_mount_warning(cluster):
    raptor_cache = cluster['raptor_cache']
    stale_mount = raptor_cache / 'builds/wip-stale-48h'
    young_mount = raptor_cache / 'builds/wip-young-12h'
    exited_mount = raptor_cache / 'builds/wip-exited-72h'
    for d in (stale_mount, young_mount, exited_mount):
        _make_file(d / 'slots/s1/META.json', age=FRESH_TS)
        _backdate_tree(d, age=FRESH_TS)

    # FIXED_NOW is 2026-12-10T12:00:00Z; stale_60h is 60h old (>48h), young_12h is 12h old (<48h).
    t_60h = (FIXED_NOW - dt.timedelta(hours=60)).strftime('%Y-%m-%dT%H:%M:%SZ')
    t_12h = (FIXED_NOW - dt.timedelta(hours=12)).strftime('%Y-%m-%dT%H:%M:%SZ')
    c_stale = _container_obj(
        'a1' * 32, 'cuteafd-coordinator-wip-stale-48h', running=True,
        created=t_60h, started=t_60h, wip_mount=stale_mount, wip_instance='stale-48h',
    )
    c_young = _container_obj(
        'b2' * 32, 'cuteafd-coordinator-wip-young-12h', running=True,
        created=t_12h, started=t_12h, wip_mount=young_mount, wip_instance='young-12h',
    )
    c_exited_kept = _container_obj(
        'c3' * 32, 'cuteafd-coordinator-wip-exited-72h', running=False,
        created=t_60h, started=t_60h, finished=t_60h, wip_mount=exited_mount, wip_instance='exited-72h',
    )
    # Keep c_stale busy via docker top so it is kept (not reclaimed) while >48h old!
    top_map = {
        'a1' * 32: [0, 'PID PPID COMMAND COMMAND\n10 1 sleep sleep infinity\n11 10 cargo cargo build\n'],
        'b2' * 32: [0, 'PID PPID COMMAND COMMAND\n20 1 sleep sleep infinity\n21 20 cargo cargo build\n'],
    }
    fake_dk = _make_fake_docker(
        cluster['tmp'] / 'dk_stale_warn', cluster['tmp'] / 'dk_stale_warn.json',
        [c_stale, c_young, c_exited_kept], top_map=top_map,
    )

    def run_raptor(payload: dict) -> dict:
        return agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    ec, rep = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=False, now_utc=FIXED_NOW,
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec == 0, rep
    warnings = rep['hosts'][0]['warnings']
    stale_warns = [w for w in warnings if w.startswith('stale_wip_container_holding_mount:')]
    assert len(stale_warns) == 1, warnings
    assert 'cuteafd-coordinator-wip-stale-48h' in stale_warns[0]
    assert 'builds/wip-stale-48h' in stale_warns[0]
    assert not any('young-12h' in w or 'exited-72h' in w for w in stale_warns)


def test_work_data_scratch_and_anchored_cargo_targets_preserve_receipts_and_open_items(cluster, monkeypatch):
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    work_data = state_dir / 'work' / 'data'
    age_96h = FIXED_NOW.timestamp() - 96 * 3600
    age_12h = FIXED_NOW.timestamp() - 12 * 3600

    # Seed closed item #444 and open item #555 in PeerSwarm DB.
    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, branch, worktree_path) VALUES (444, 'closed work', 'done', '', '')")
    conn.execute("INSERT INTO items (id, title, status, branch, worktree_path) VALUES (555, 'open work', 'in_progress', '', '')")
    conn.commit()
    conn.close()

    # 1. work/data/scratch/*
    wd_scratch_clean = work_data / 'scratch' / 'old-bin-444'
    wd_scratch_preapply = work_data / 'scratch' / 'old-preapply-444'
    wd_scratch_midapply = work_data / 'scratch' / 'old-midapply-444'
    wd_scratch_receipt = work_data / 'scratch' / 'old-with-receipt-444'
    wd_scratch_open = work_data / 'scratch' / 'old-open-555'
    wd_scratch_young = work_data / 'scratch' / 'young-444'

    _make_file(wd_scratch_clean / 'obj/kernel.o', age=age_96h)
    _make_file(wd_scratch_preapply / 'obj/tmp.o', age=age_96h)
    _make_file(wd_scratch_midapply / 'obj/tmp.o', age=age_96h)
    _make_file(wd_scratch_receipt / 'obj/tmp.o', age=age_96h)
    _make_file(wd_scratch_receipt / 'receipt.json', age=age_96h, content=b'{"ok":true}')
    _make_file(wd_scratch_open / 'obj/tmp.o', age=age_96h)
    _make_file(wd_scratch_young / 'obj/tmp.o', age=age_12h)

    # 2. work/data/<non-year-dir>/target* (anchored Cargo target ONLY, preserving sibling receipts/logs!)
    closed_parent = work_data / 'duel-444-closed'
    closed_target = closed_parent / 'target-release'
    closed_sibling_receipt = closed_parent / 'summary.jsonl'
    _make_file(closed_target / 'CACHEDIR.TAG', age=age_96h, content=b'Signature: 8a477f597d28d172789f06886806bc55\n')
    _make_file(closed_target / 'release/libfoo.rlib', age=age_96h)
    _make_file(closed_sibling_receipt, age=age_96h, content=b'{"kept":true}\n')

    # Open item parent -> MUST be kept!
    open_target = work_data / 'duel-555-open' / 'target'
    _make_file(open_target / '.rustc_info.json', age=age_96h, content=b'{}')
    _make_file(open_target / 'debug/libbar.rlib', age=age_96h)

    # Unanchored target/ (no CACHEDIR.TAG / .rustc_info.json) -> NOT even a candidate!
    unanchored_target = work_data / 'duel-444-closed' / 'target-model'
    _make_file(unanchored_target / 'weights.bin', age=age_96h)

    # Dated work/data/2026/.../target and protected gc-archive/target -> NEVER scanned!
    dated_target = work_data / '2026' / 'target'
    _make_file(dated_target / 'CACHEDIR.TAG', age=age_96h, content=b'Signature: 8a477f597d28d172789f06886806bc55\n')
    gc_arch_target = work_data / 'gc-archive' / 'target'
    _make_file(gc_arch_target / 'CACHEDIR.TAG', age=age_96h, content=b'Signature: 8a477f597d28d172789f06886806bc55\n')

    for d in (
        wd_scratch_clean, wd_scratch_preapply, wd_scratch_midapply, wd_scratch_receipt, wd_scratch_open,
        closed_parent, open_target.parent, dated_target.parent, gc_arch_target.parent,
    ):
        _backdate_tree(d, age=age_96h)
    _backdate_tree(wd_scratch_young, age=age_12h)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wd', cluster['tmp'] / 'dk_wd.json', [])
    plan_file = cluster['tmp'] / 'wd_plan.json'

    def run_raptor(payload: dict) -> dict:
        return agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    cand_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
    assert cand_rels == {
        'state/work/data/scratch/old-bin-444',
        'state/work/data/scratch/old-preapply-444',
        'state/work/data/scratch/old-midapply-444',
        'state/work/data/duel-444-closed/target-release',
    }, cand_rels
    kept_by_rel = {k['rel']: k for k in rep_p['hosts'][0]['kept']}
    assert 'protected_work_data_receipt_or_log' in kept_by_rel['state/work/data/scratch/old-with-receipt-444']['reason_keys']
    assert 'active_open_item' in kept_by_rel['state/work/data/scratch/old-open-555']['reason_keys']
    assert 'within_grace_window' in kept_by_rel['state/work/data/scratch/young-444']['reason_keys']
    assert 'active_open_item' in kept_by_rel['state/work/data/duel-555-open/target']['reason_keys']
    assert 'state/work/data/2026/target' not in kept_by_rel and 'state/work/data/2026/target' not in cand_rels
    assert 'state/work/data/gc-archive/target' not in kept_by_rel and 'state/work/data/gc-archive/target' not in cand_rels

    # 1) Pre-apply receipt drop -> caught by apply re-plan!
    _make_file(wd_scratch_preapply / 'late-receipt.json', age=age_96h, content=b'{"important":1}')
    _backdate_tree(wd_scratch_preapply, age=age_96h)

    # 2) Mid-apply TOCTOU receipt drop right before unlink -> caught by delete-loop recheck!
    orig_receipt_scan = agent._scan_work_data_receipt_markers
    mid_calls = {'n': 0}

    def _inject_midapply_receipt(entry: Path, **kwargs):
        if entry == wd_scratch_midapply:
            mid_calls['n'] += 1
            if mid_calls['n'] >= 2:
                _make_file(wd_scratch_midapply / 'mid-receipt.log', age=age_96h, content=b'late log\n')
                _backdate_tree(wd_scratch_midapply, age=age_96h)
        return orig_receipt_scan(entry, **kwargs)

    monkeypatch.setattr(agent, '_scan_work_data_receipt_markers', _inject_midapply_receipt)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    assert not wd_scratch_clean.exists()
    assert not closed_target.exists()
    assert closed_sibling_receipt.is_file(), 'sibling receipt/JSONL beside Cargo target must NEVER be removed'
    assert (unanchored_target / 'weights.bin').is_file()
    assert (dated_target / 'CACHEDIR.TAG').is_file()
    assert (gc_arch_target / 'CACHEDIR.TAG').is_file()
    assert (wd_scratch_receipt / 'receipt.json').is_file()
    assert (wd_scratch_open / 'obj/tmp.o').is_file()
    assert (wd_scratch_young / 'obj/tmp.o').is_file()
    assert (open_target / 'debug/libbar.rlib').is_file()
    assert (wd_scratch_preapply / 'late-receipt.json').is_file(), 'pre-apply receipt drop must block deletion'
    assert (wd_scratch_midapply / 'mid-receipt.log').is_file(), 'mid-apply TOCTOU receipt drop must block deletion'
    kept_a = {k['rel']: k for k in rep_a['hosts'][0]['kept']}
    assert 'protected_work_data_receipt_or_log' in kept_a['state/work/data/scratch/old-preapply-444']['reason_keys']
    assert 'rechecked_protected_work_data_receipt_or_log' in kept_a['state/work/data/scratch/old-midapply-444']['reason_keys']


def test_work_data_build_cache_deep_cargo_target_reclaimed_and_fails_closed_on_deep_markers(cluster, monkeypatch):
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    work_data = state_dir / 'work' / 'data'
    age_96h = FIXED_NOW.timestamp() - 96 * 3600

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, branch, worktree_path) VALUES (444, 'closed work', 'done', '', '')")
    conn.commit()
    conn.close()

    parent = work_data / 'duel-444-deep'

    def _seed_realistic_cargo_target(target_dir: Path) -> Path:
        _make_file(target_dir / 'CACHEDIR.TAG', age=age_96h, content=b'Signature: 8a477f597d28d172789f06886806bc55\n')
        _make_file(target_dir / '.rustc_info.json', age=age_96h, content=b'{"rustflags":[]}\n')
        _make_file(
            target_dir / 'x86_64-unknown-linux-gnu/release/.fingerprint/foo-123/lib-foo.json',
            age=age_96h,
            content=b'{"rustc":1}\n',
        )
        out_sub = target_dir / 'x86_64-unknown-linux-gnu/release/build/foo-123/out/subdir'
        _make_file(out_sub / 'generated.rs', age=age_96h, content=b'pub const X: u32 = 1;\n')
        return out_sub

    # 1. Realistic deep anchored Cargo target (depth 6+) -> MUST be planned AND reclaimed!
    clean_target = parent / 'target'
    _seed_realistic_cargo_target(clean_target)

    # 2. Clean at plan, then deep .git injected before apply recheck -> MUST be kept by apply recheck!
    midapply_target = parent / 'target-midapply-git'
    midapply_sub = _seed_realistic_cargo_target(midapply_target)

    # 3. Same realistic deep layout with deep .git -> KEPT!
    deep_git_target = parent / 'target-deep-git'
    deep_git_sub = _seed_realistic_cargo_target(deep_git_target)
    _make_file(deep_git_sub / '.git', age=age_96h, content=b'gitdir: /tmp/repo\n')

    # 4. Same realistic deep layout with deep model weight file -> KEPT!
    deep_weight_target = parent / 'target-deep-weight'
    deep_weight_sub = _seed_realistic_cargo_target(deep_weight_target)
    _make_file(deep_weight_sub / 'model.safetensors', age=age_96h, content=b'weights')

    # 5. Same realistic deep layout with deep SparkNest seal -> KEPT!
    deep_seal_target = parent / 'target-deep-seal'
    deep_seal_sub = _seed_realistic_cargo_target(deep_seal_target)
    _make_file(deep_seal_sub / 'PROGRAMS.json', age=age_96h, content=b'{"sealed":true}\n')

    # 6. Same realistic deep layout with deep PeerSwarm receipt/exit marker -> KEPT!
    deep_receipt_target = parent / 'target-deep-receipt'
    deep_receipt_sub = _seed_realistic_cargo_target(deep_receipt_target)
    _make_file(deep_receipt_sub / 'job-444.exit', age=age_96h, content=b'0\n')

    # 7. Pathologically deep anchored target (> _BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_DEPTH = 16) -> KEPT!
    too_deep_target = parent / 'target-too-deep'
    _seed_realistic_cargo_target(too_deep_target)
    nested = too_deep_target
    for i in range(agent._BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_DEPTH + 2):
        nested = nested / f'd{i}'
    _make_file(nested / 'leaf.o', age=age_96h)

    _backdate_tree(parent, age=age_96h)

    # Verify entry-cap overflow still fails closed for work_data_build_cache.
    assert agent._scan_protected_content_markers(
        clean_target, kind='work_data_build_cache', max_entries=3,
    ) == 'protected: content_marker_scan_limit_exceeded'

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wd_deep', cluster['tmp'] / 'dk_wd_deep.json', [])
    plan_file = cluster['tmp'] / 'wd_deep_plan.json'

    def run_raptor(payload: dict) -> dict:
        return agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    cand_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
    assert cand_rels == {
        'state/work/data/duel-444-deep/target',
        'state/work/data/duel-444-deep/target-midapply-git',
    }, cand_rels

    kept_by_rel = {k['rel']: k for k in rep_p['hosts'][0]['kept']}
    assert 'protected_nested_git_metadata_git' in kept_by_rel['state/work/data/duel-444-deep/target-deep-git']['reason_keys']
    assert any(
        rk.startswith('protected_model_weight_file')
        for rk in kept_by_rel['state/work/data/duel-444-deep/target-deep-weight']['reason_keys']
    ), kept_by_rel['state/work/data/duel-444-deep/target-deep-weight']
    assert any(
        rk.startswith('protected_sparknest_seal')
        for rk in kept_by_rel['state/work/data/duel-444-deep/target-deep-seal']['reason_keys']
    ), kept_by_rel['state/work/data/duel-444-deep/target-deep-seal']
    assert any(
        rk.startswith('protected_active_job_artifact')
        for rk in kept_by_rel['state/work/data/duel-444-deep/target-deep-receipt']['reason_keys']
    ), kept_by_rel['state/work/data/duel-444-deep/target-deep-receipt']
    assert 'protected_content_marker_scan_depth_exceeded' in kept_by_rel['state/work/data/duel-444-deep/target-too-deep']['reason_keys']

    # Mid-apply TOCTOU injection of a deep .git inside target-midapply-git right before delete recheck.
    orig_cm_scan = agent._scan_protected_content_markers
    mid_calls = {'n': 0}

    def _inject_deep_git(entry: Path, **kwargs):
        if entry == midapply_target:
            mid_calls['n'] += 1
            if mid_calls['n'] >= 2:
                _make_file(midapply_sub / '.git', age=age_96h, content=b'gitdir: /tmp/late\n')
                _backdate_tree(midapply_target, age=age_96h)
        return orig_cm_scan(entry, **kwargs)

    monkeypatch.setattr(agent, '_scan_protected_content_markers', _inject_deep_git)

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    assert not clean_target.exists(), 'deep anchored Cargo target must be reclaimed at both plan and apply'
    assert (midapply_sub / '.git').is_file(), 'deep mid-apply .git injection must be caught by apply recheck'
    assert (deep_git_sub / '.git').is_file()
    assert (deep_weight_sub / 'model.safetensors').is_file()
    assert (deep_seal_sub / 'PROGRAMS.json').is_file()
    assert (deep_receipt_sub / 'job-444.exit').is_file()
    assert (nested / 'leaf.o').is_file()
    kept_a = {k['rel']: k for k in rep_a['hosts'][0]['kept']}
    assert 'rechecked_protected_nested_git_metadata_git' in kept_a['state/work/data/duel-444-deep/target-midapply-git']['reason_keys']


def test_work_data_scratch_protects_expanded_receipt_log_script_data_and_rotated_suffixes(cluster):
    raptor_cache = cluster['raptor_cache']
    state_dir = raptor_cache.parent
    work_data = state_dir / 'work' / 'data'
    age_96h = FIXED_NOW.timestamp() - 96 * 3600

    conn = sqlite3.connect(str(cluster['db']))
    conn.execute("INSERT INTO items (id, title, status, branch, worktree_path) VALUES (444, 'closed work', 'done', '', '')")
    conn.commit()
    conn.close()

    protected_cases = {
        'nohup-out-444': 'nohup.out',
        'stderr-err-444': 'stderr.err',
        'run-log-gz-444': 'run.log.gz',
        'results-jsonl-zst-444': 'results.jsonl.zst',
        'worker-log-1-444': 'worker.log.1',
        'worker-log-chain-444': 'worker.log.2.old.bz2',
        'notes-txt-xz-444': 'notes.txt.xz',
        'trace-out-bak-lz4-444': 'trace.out.bak.lz4',
        'eval-py-444': 'eval.py',
        'metrics-sqlite-444': 'metrics.sqlite',
        'metrics-sqlite3-444': 'metrics.sqlite3',
        'metrics-db-444': 'metrics.db',
        'arrays-npz-444': 'arrays.npz',
        'tensor-npy-444': 'tensor.npy',
        'bundle-tar-gz-444': 'bundle.tar.gz',
        'archive-tgz-444': 'archive.tgz',
        'pack-zip-444': 'pack.zip',
        'changes-diff-444': 'changes.diff',
        'report-html-444': 'report.html',
        'settings-cfg-444': 'settings.cfg',
        'daemon-conf-444': 'daemon.conf',
    }
    protected_files: list[Path] = []
    for dirname, filename in protected_cases.items():
        d = work_data / 'scratch' / dirname
        f = d / 'nested' / filename
        _make_file(f, age=age_96h, content=b'important\n')
        _backdate_tree(d, age=age_96h)
        protected_files.append(f)

    # Disposable binary/object scratch (including numeric-suffixed shared lib / chunk) remains reclaimable.
    disposable = work_data / 'scratch' / 'disposable-obj-444'
    _make_file(disposable / 'obj/kernel.o', age=age_96h)
    _make_file(disposable / 'obj/libfoo.so.1', age=age_96h)
    _make_file(disposable / 'obj/chunk.0', age=age_96h)
    _backdate_tree(disposable, age=age_96h)

    fake_dk = _make_fake_docker(cluster['tmp'] / 'dk_wd_sfx', cluster['tmp'] / 'dk_wd_sfx.json', [])
    plan_file = cluster['tmp'] / 'wd_sfx_plan.json'

    def run_raptor(payload: dict) -> dict:
        return agent.run_host_agent({**payload, 'docker_bin': str(fake_dk)})

    ec_p, rep_p = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=False, plan_out=plan_file, now_utc=FIXED_NOW,
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_p == 0, rep_p
    cand_rels = {c['rel'] for c in rep_p['hosts'][0]['candidates']}
    assert cand_rels == {'state/work/data/scratch/disposable-obj-444'}, cand_rels

    kept_by_rel = {k['rel']: k for k in rep_p['hosts'][0]['kept']}
    for dirname, filename in protected_cases.items():
        rel = f'state/work/data/scratch/{dirname}'
        assert rel in kept_by_rel, f'{filename} missing from kept'
        assert 'protected_work_data_receipt_or_log' in kept_by_rel[rel]['reason_keys'], (filename, kept_by_rel[rel])

    ec_a, rep_a = mh.run_multihost_gc(
        cache_root=raptor_cache, config_path=cluster['config'], hosts_spec='raptor',
        older_than_hours=3.0, allow_busy=True, apply=True, actor='agy', plan_in=plan_file,
        now_utc=FIXED_NOW + dt.timedelta(minutes=1),
        local_runner=run_raptor,
        pr_commits_loader=lambda: {}, driver_refs_loader=lambda: [], systemd_refs_loader=lambda: [],
    )
    assert ec_a == 0, rep_a
    assert rep_a['hosts'][0]['errors'] == []
    assert not disposable.exists()
    for f in protected_files:
        assert f.is_file(), f'protected file must survive apply: {f}'


def test_eight_spark_pool_real_peerswarm_toml_dual_use_seed_exclusivity():
    """#1681: kakapo & cassowary (spark-rank-6/7, capacity=3) stay in both `sparks` and
    `build-seeds` groups; their capacity=3 build lock is NOT in serving_exclusive_resources,
    while their capacity=1 companion GPU locks (`kakapo-gpu`, `cassowary-gpu`) ARE."""
    inv = mh.load_cluster_inventory(ROOT / 'peerswarm.toml')
    assert [h.name for h in mh.resolve_hosts(inv, 'sparks')] == [
        'kakapo', 'cassowary', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa',
    ]
    assert [h.name for h in mh.resolve_hosts(inv, 'build-seeds')] == ['kakapo', 'cassowary']
    for host in ('ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa', 'kakapo-gpu', 'cassowary-gpu'):
        assert host in inv.serving_exclusive_resources
    for seed in ('kakapo', 'cassowary'):
        assert seed not in inv.serving_exclusive_resources


def test_registered_job_wip_slots_supplement_legacy_scans(cluster):
    inv = mh.load_cluster_inventory(cluster['config'])
    db = cluster['db']
    conn = sqlite3.connect(db)
    conn.executescript("""
        ALTER TABLE jobs ADD COLUMN item_id INTEGER;
        CREATE TABLE job_wip_slots (job_id INTEGER, instance TEXT, slot TEXT, root_path TEXT);
        INSERT INTO jobs (id,name,unit_name,command,status,item_id) VALUES
            (501,'a','u1','./run.sh --wip inferred','running',42),
            (502,'b','u2','true','completed',42),
            (503,'c','u3','true','completed',NULL),
            (504,'d','u4','true','completed',NULL),
            (505,'e','u5','bash /missing/wip-driver.sh','queued',NULL);
        INSERT INTO resource_tickets(resources_json,state,fenced_job_id) VALUES ('["gpu0"]','held',503);
        INSERT INTO job_wip_slots VALUES
            (501,'hidden','tmp','/cache/builds/custom'), (501,'hidden','resolved-12345678',''),
            (502,'old','prior',''), (503,'','fenced',''), (504,'','expired',''), (505,'','pending','');
    """)
    live = mh.load_peerswarm_liveness(db, inv)
    assert live.script_scan_failures  # a partial registration cannot clear an opaque script
    refs = live.global_active_refs
    assert {r['registered_slot'] for r in refs if 'registered_slot' in r} == {
        'tmp', 'resolved-12345678', 'prior', 'fenced', 'pending',
    }
    assert agent._active_ref_reasons(refs, full_path='/cache/builds/custom')
    for token in ('hidden:tmp', 'wip-hidden', 'inferred', 'resolved-12345678', 'prior', 'fenced'):
        assert agent._active_ref_reasons(refs, tokens=(token,)), token
    for name in ('cuteafd-coordinator-wip', 'cuteafd-spark-expert-wip'):
        assert agent._active_ref_reasons(refs, tokens=(name,))
    for bad in ('/a/../b', '/a/./b', '/bad\n', '/bad\r', '/bad\0'):
        conn.execute("UPDATE job_wip_slots SET root_path=? WHERE job_id=501", (bad,))
        conn.commit()
        with pytest.raises(mh.LivenessError, match='malformed WIP registration'):
            mh.load_peerswarm_liveness(db, inv)
    conn.execute("UPDATE job_wip_slots SET root_path='' WHERE job_id=501")
    conn.execute("UPDATE job_wip_slots SET slot='../invalid' WHERE job_id=501")
    conn.commit()
    with pytest.raises(mh.LivenessError, match='malformed WIP registration'):
        mh.load_peerswarm_liveness(db, inv)
    conn.executescript("""
        DROP TABLE job_wip_slots;
        CREATE TABLE schema_meta(key TEXT, value TEXT);
        INSERT INTO schema_meta VALUES ('version','34');
    """)
    assert mh.load_peerswarm_liveness(db, inv).script_scan_failures
    conn.execute("UPDATE schema_meta SET value='35'")
    conn.commit()
    with pytest.raises(mh.LivenessError, match='missing PeerSwarm job_wip_slots'):
        mh.load_peerswarm_liveness(db, inv)
    conn.close()


def test_wip_registration_uses_job_cli_or_skips_legacy_and_dry_run(tmp_path):
    cli = tmp_path / 'registrar'
    cli.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\nexit "${FAIL:-0}"\n')
    cli.chmod(0o755)
    command = """
        source scripts/lib/release-common.sh
        WIP_INSTANCE=inst WIP_ROOT=/cache/builds/alternate
        release_register_wip_slots
        release_register_wip_slots ""
        release_register_wip_slots requested source
        dry_run=1
        release_register_wip_slots dry
    """
    env = minimal_env()
    env.update(PEERSWARM_ROOT=str(tmp_path))
    def run():
        return subprocess.run(['bash', '-ceu', command], cwd=ROOT, env=env, capture_output=True, text=True)
    legacy = run()
    assert legacy.returncode == 0 and not legacy.stdout
    env['PEERSWARM_WIP_REGISTRAR'] = str(cli)
    actual = run()
    assert actual.returncode == 0, actual.stderr
    assert actual.stdout.splitlines() == [
        '--root', str(tmp_path), 'job', 'register-wip', '--root-path', '/cache/builds/alternate',
        '--', 'inst/requested', 'inst/source',
    ]
    env['FAIL'] = '1'
    assert run().returncode != 0


def test_unnamed_registered_tmp_slot_keeps_staged_layout(cluster):
    conn = sqlite3.connect(cluster['db'])
    conn.executescript("""
        CREATE TABLE job_wip_slots (job_id INTEGER, instance TEXT, slot TEXT, root_path TEXT);
        INSERT INTO jobs (id,name,unit_name,command) VALUES (501,'job','u1','true');
        INSERT INTO job_wip_slots VALUES (501,'','tmp','');
    """)
    conn.close()
    layout = cluster['raptor_cache'] / 'wip-run/tmp/serve-test'
    _make_file(layout / 'bin/cuteafd')
    _backdate_tree(layout, age=OLD_TS)
    docker = _make_fake_docker(cluster['tmp'] / 'bin1786', cluster['tmp'] / 'dk1786.json', [])
    ec, _, host = _run_raptor_gc(cluster, docker)
    assert ec == 0, host
    assert any(r['target'] == str(layout) and 'active_wip_slot:tmp' in r['reasons'] for r in host['kept'])


@pytest.mark.parametrize('root,expected', [
    ('wip', 'slot'), ('wip-custom', 'custom/slot'), ('wip-' + 'x' * 42, 'slot'), ('wip-.alt', 'slot'),
])
def test_reuse_registers_only_valid_source_instances(root, expected):
    reuse = (ROOT / 'wip.sh').read_text().split('wip_reuse_role() {', 1)[1].split('\n}', 1)[0]
    command = """
        source scripts/lib/release-common.sh
        cuteafd_cache_root() { echo /cache; }
        python3() { if [[ "$2" == find ]]; then echo "$SOURCE/slots/slot/coordinator"; fi; }
        release_register_wip_slots() { echo "$WIP_ROOT ${WIP_INSTANCE:+$WIP_INSTANCE/}$1"; }
        repo_root=$PWD slot=requested wip_generation=1 WIP_INSTANCE=original
        wip_reuse_role() {
    """ + reuse + """
        }
        wip_reuse_role coordinator "" /cache/builds/wip-original key
    """
    source = f'/cache/builds/{root}'
    result = subprocess.run(['bash', '-ceu', command], cwd=ROOT, env=minimal_env(SOURCE=source),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f'{source} {expected}'
