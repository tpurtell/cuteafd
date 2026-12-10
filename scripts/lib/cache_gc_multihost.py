"""Multi-host fail-closed orchestration for scripts/dev/cache-gc (Item #584).

Coordinates read-only ``--plan`` (default) and explicit ``--apply`` cleanup across
every CuteAFD build host (``raptor``, ``maxq``, LAN build seeds ``kakapo`` /
``cassowary``, and serving Sparks ``ostrich`` .. ``moa``) with:

- PeerSwarm SQLite read-only liveness cross-checks (``jobs``, ``resource_tickets``,
  and active items/merges/reviews/subagents);
- Zero-SSH fail-closed skip of any host holding an ``--exclusive`` lease (#580);
- Coordinator + per-host ``evidence-pins.json`` enforcement (malformed fails closed);
- Per-host ``placement-inputs/current`` and ``v4-placement-inputs/current`` symlink
  resolution, plus active SparkInfer / ``pmul_aot_inputs`` protection;
- Structured JSON + human-readable summaries and JSONL audit rows on ``--apply``.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import datetime as dt
import getpass
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys
import tomllib

import cache_gc_host_agent as host_agent

HOST_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
ACTOR_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
REPOSITORY = 'tpurtell/cuteafd'
DEFAULT_OLDER_THAN_HOURS = 24.0
DEFAULT_KEEP_NEWEST_PLACEMENTS = 10
DEFAULT_SSH_CONNECT_TIMEOUT = 8
DEFAULT_PLAN_TIMEOUT = 420
DEFAULT_APPLY_TIMEOUT = 600

_REMOTE_BOOTSTRAP = (
    "import json,sys;"
    "d=json.load(sys.stdin);"
    "ns={'__name__':'__remote_agent__'};"
    "exec(compile(d['script'],'cache_gc_host_agent.py','exec'),ns);"
    "ns['run_cli_payload'](d['payload'])"
)

OPEN_PR_COMMITS_QUERY = """
query($owner: String!, $name: String!, $after: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(states: OPEN, first: 50, after: $after) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number headRefOid
        commits(last: 250) { totalCount nodes { commit { oid } } }
        timelineItems(itemTypes: [HEAD_REF_FORCE_PUSHED_EVENT], last: 100) {
          nodes { ... on HeadRefForcePushedEvent { beforeCommit { oid } afterCommit { oid } } }
        }
      }
    }
  }
}
"""


class ConfigError(ValueError):
    """Raised when peerswarm.toml or host selection cannot be validated."""


class LivenessError(RuntimeError):
    """Raised when PeerSwarm SQLite liveness state cannot be safely read (fail closed)."""


@dataclass(frozen=True)
class HostSpec:
    name: str
    role: str
    is_local: bool
    watch_paths: tuple[str, ...] = ()


@dataclass
class ClusterInventory:
    repo_root: Path
    state_dir: Path
    coordinator_host: str
    hosts: dict[str, HostSpec]
    host_order: list[str]
    lan_seeds: list[str]
    sparks: list[str]
    resource_hosts: dict[str, list[str]]


@dataclass(frozen=True)
class ExclusiveLease:
    seq: int
    resources: tuple[str, ...]
    owner: str
    task: str
    command: str


@dataclass
class PeerswarmLiveness:
    db_path: Path
    exclusive_hosts: dict[str, list[ExclusiveLease]] = field(default_factory=dict)
    active_refs_by_host: dict[str, list[dict]] = field(default_factory=dict)
    global_active_refs: list[dict] = field(default_factory=list)
    active_jobs_by_host: dict[str, list[dict]] = field(default_factory=dict)
    active_tickets_count: int = 0
    active_jobs_count: int = 0


def _validate_hostname(name: str) -> str:
    cleaned = name.strip()
    if not cleaned or not HOST_RE.fullmatch(cleaned):
        raise ConfigError(f'invalid host name: {name!r}')
    return cleaned


def validate_actor(raw: str | None) -> tuple[str, str]:
    """Return (actor, source) where source is 'explicit', 'env', or 'user'."""
    if raw is not None:
        cleaned = raw.strip()
        if not ACTOR_RE.fullmatch(cleaned):
            raise ConfigError(f'invalid --actor {raw!r}: must match [A-Za-z0-9][A-Za-z0-9._-]{{0,63}}')
        return cleaned, 'explicit'
    env_peer = (os.environ.get('PEERSWARM_PEER') or '').strip()
    if env_peer and ACTOR_RE.fullmatch(env_peer):
        return env_peer, 'env'
    try:
        user = getpass.getuser().strip()
    except OSError:
        user = ''
    if user and ACTOR_RE.fullmatch(user):
        return user, 'user'
    return 'unknown', 'fallback'


def load_cluster_inventory(config_path: Path) -> ClusterInventory:
    """Load cluster hosts, groups, and resource->host mapping from peerswarm.toml."""
    if not config_path.is_file():
        raise ConfigError(f'peerswarm config not found: {config_path}')
    try:
        data = tomllib.loads(config_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f'cannot read/parse {config_path}: {error}') from error

    project = data.get('project') or {}
    coordinator_host = _validate_hostname(str(project.get('coordinator_host', 'raptor')))
    state_rel = str(project.get('state_dir', 'peerswarm.state'))
    repo_root = config_path.resolve().parent
    state_dir = (repo_root / state_rel).resolve()

    hosts: dict[str, HostSpec] = {}
    host_order: list[str] = []
    hosts[coordinator_host] = HostSpec(name=coordinator_host, role='coordinator', is_local=True)
    host_order.append(coordinator_host)

    sparks: list[str] = []
    lan_seeds_from_roles: list[str] = []
    for entry in (data.get('remote_hosts') or []):
        if not isinstance(entry, dict) or 'host' not in entry:
            continue
        hname = _validate_hostname(str(entry['host']))
        role = str(entry.get('role', 'remote'))
        watch = tuple(str(p) for p in (entry.get('watch_paths') or []))
        if hname not in hosts:
            hosts[hname] = HostSpec(
                name=hname,
                role=role,
                is_local=(hname == coordinator_host),
                watch_paths=watch,
            )
            host_order.append(hname)
        if role.startswith('spark-rank-') and hname not in sparks:
            sparks.append(hname)
        if role == 'lan-build-seed' and hname not in lan_seeds_from_roles:
            lan_seeds_from_roles.append(hname)

    resources_cfg = data.get('resources') or {}
    pools_cfg = resources_cfg.get('pools') or {}
    lan_pool = pools_cfg.get('lan_seeds') or {}
    lan_seeds: list[str] = []
    for member in (lan_pool.get('members') or []):
        m = _validate_hostname(str(member))
        if m in hosts and m not in lan_seeds:
            lan_seeds.append(m)
    for m in lan_seeds_from_roles:
        if m not in lan_seeds:
            lan_seeds.append(m)

    resource_hosts: dict[str, list[str]] = {}
    defs = resources_cfg.get('definitions') or {}
    for res_name, cfg in defs.items():
        if not isinstance(cfg, dict):
            continue
        ssh_host = cfg.get('ssh_host')
        if ssh_host:
            resource_hosts[str(res_name)] = [_validate_hostname(str(ssh_host))]
        elif str(res_name) == 'sparks':
            resource_hosts['sparks'] = list(sparks)
        else:
            resource_hosts[str(res_name)] = [coordinator_host]
    for hname in host_order:
        resource_hosts.setdefault(hname, [hname])

    return ClusterInventory(
        repo_root=repo_root,
        state_dir=state_dir,
        coordinator_host=coordinator_host,
        hosts=hosts,
        host_order=host_order,
        lan_seeds=lan_seeds,
        sparks=sparks,
        resource_hosts=resource_hosts,
    )


def resolve_hosts(inventory: ClusterInventory, spec: str) -> list[HostSpec]:
    """Expand --hosts spec (csv, all, local, build-seeds, sparks, build-hosts) into ordered HostSpecs."""
    tokens = [tok.strip() for tok in spec.split(',')]
    if not tokens or any(not tok for tok in tokens):
        raise ConfigError(f'invalid --hosts specification: {spec!r}')
    selected: list[HostSpec] = []
    seen: set[str] = set()

    def add(hname: str):
        if hname not in seen:
            seen.add(hname)
            selected.append(inventory.hosts[hname])

    for tok in tokens:
        low = tok.lower()
        if low == 'all':
            for h in inventory.host_order:
                add(h)
        elif low == 'local':
            add(inventory.coordinator_host)
        elif low in ('build-seeds', 'seeds'):
            for h in inventory.lan_seeds:
                add(h)
        elif low == 'sparks':
            for h in inventory.sparks:
                add(h)
        elif low == 'build-hosts':
            spark_set = set(inventory.sparks)
            for h in inventory.host_order:
                if h not in spark_set:
                    add(h)
        else:
            hname = _validate_hostname(tok)
            if hname not in inventory.hosts:
                known = ', '.join(inventory.host_order)
                raise ConfigError(
                    f'unknown host {hname!r} in --hosts (known hosts: {known}; '
                    f'groups: all, local, build-hosts, build-seeds, sparks)'
                )
            add(hname)
    return selected


# ------------------------- PeerSwarm SQLite Liveness -------------------------


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f'PRAGMA table_info({table})').fetchall()
    return {str(r[1]) for r in rows}


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {str(r[0]) for r in rows}


def load_peerswarm_liveness(db_path: Path, inventory: ClusterInventory) -> PeerswarmLiveness:
    """Open PeerSwarm SQLite strictly read-only and extract active jobs, leases, and exclusive hosts."""
    if not db_path.is_file():
        raise LivenessError(f'PeerSwarm database not found: {db_path}')
    uri = f'file:{db_path.resolve()}?mode=ro'
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    except sqlite3.Error as error:
        raise LivenessError(f'cannot open PeerSwarm database read-only ({db_path}): {error}') from error

    liveness = PeerswarmLiveness(db_path=db_path.resolve())
    try:
        tables = _existing_tables(conn)
        for required in ('jobs', 'resource_tickets'):
            if required not in tables:
                raise LivenessError(f'PeerSwarm database missing required table {required!r}: {db_path}')

        job_cols = _table_columns(conn, 'jobs')
        ticket_cols = _table_columns(conn, 'resource_tickets')

        def normalize_host(raw: str | None) -> str:
            h = (raw or '').strip()
            if not h or h == 'local':
                return inventory.coordinator_host
            return h

        def map_resources_to_hosts(res_list: list[str]) -> list[str]:
            mapped: list[str] = []
            for res in res_list:
                targets = inventory.resource_hosts.get(res)
                if targets:
                    for h in targets:
                        if h not in mapped:
                            mapped.append(h)
                elif res in inventory.hosts and res not in mapped:
                    mapped.append(res)
            return mapped

        def add_ref(hosts: list[str], ref: dict):
            if not hosts:
                liveness.global_active_refs.append(ref)
                return
            for h in hosts:
                liveness.active_refs_by_host.setdefault(h, []).append(ref)

        # 1. Active jobs (running / staging / dispatching) + job lookup map for fenced tickets.
        job_select = ['id', 'name', 'host', 'workdir', 'locks_json', 'command', 'status']
        if 'peer_id' in job_cols:
            job_select.append('peer_id')
        all_jobs_by_id: dict[int, dict] = {}
        try:
            rows = conn.execute(f'SELECT {", ".join(job_select)} FROM jobs').fetchall()
        except sqlite3.Error as error:
            raise LivenessError(f'failed querying jobs table: {error}') from error
        for row in rows:
            jid = int(row[0])
            jname = str(row[1] or '')
            jhost = normalize_host(row[2])
            jworkdir = str(row[3] or '')
            jlocks_raw = str(row[4] or '[]')
            jcmd = str(row[5] or '')
            jstatus = str(row[6] or '')
            jpeer = str(row[7] or '') if len(row) > 7 else ''
            all_jobs_by_id[jid] = {
                'id': jid, 'name': jname, 'host': jhost, 'workdir': jworkdir,
                'command': jcmd, 'status': jstatus, 'peer_id': jpeer,
            }
            if jstatus not in ('running', 'staging', 'dispatching'):
                continue
            liveness.active_jobs_count += 1
            try:
                jlocks = json.loads(jlocks_raw) if jlocks_raw else []
                if not isinstance(jlocks, list):
                    raise ValueError('locks_json is not a list')
            except ValueError as error:
                raise LivenessError(f'malformed locks_json on active job #{jid}: {error}') from error
            hosts = [jhost]
            for h in map_resources_to_hosts([str(x) for x in jlocks]):
                if h not in hosts:
                    hosts.append(h)
            liveness.active_jobs_by_host.setdefault(jhost, []).append({
                'id': jid, 'name': jname, 'status': jstatus, 'peer_id': jpeer, 'workdir': jworkdir,
            })
            ref = {
                'label': f'active_job:#{jid}({jname})',
                'paths': [jworkdir] if jworkdir else [],
                'tokens': [t for t in (jname,) if t],
                'text': jcmd,
            }
            add_ref(hosts, ref)
            # Also propagate active job command/name tokens cluster-wide so a local wip.sh
            # job referencing a remote WIP instance protects that instance on Seeds/Sparks too!
            liveness.global_active_refs.append(ref)

        # 2. Active resource tickets (held / queued).
        t_cols = ['seq', 'resources_json', 'exclusive', 'state', 'owner', 'command']
        opt_t_cols = ['task', 'branch', 'job_id', 'fenced_job_id']
        present_opt = [c for c in opt_t_cols if c in ticket_cols]
        query_cols = t_cols + present_opt
        try:
            t_rows = conn.execute(
                f"SELECT {', '.join(query_cols)} FROM resource_tickets WHERE state IN ('held', 'queued')"
            ).fetchall()
        except sqlite3.Error as error:
            raise LivenessError(f'failed querying resource_tickets table: {error}') from error

        for row in t_rows:
            rec = dict(zip(query_cols, row))
            seq = int(rec['seq'])
            raw_res = str(rec['resources_json'] or '[]')
            try:
                res_list = json.loads(raw_res)
                if not isinstance(res_list, list) or not all(isinstance(x, str) for x in res_list):
                    raise ValueError('resources_json must be a JSON array of strings')
            except ValueError as error:
                raise LivenessError(f'malformed resources_json on ticket #{seq}: {error}') from error
            exclusive = bool(rec['exclusive'])
            state = str(rec['state'] or '')
            owner = str(rec['owner'] or '')
            command = str(rec['command'] or '')
            task = str(rec.get('task') or '')
            branch = str(rec.get('branch') or '')
            liveness.active_tickets_count += 1
            hosts = map_resources_to_hosts(res_list)

            # Fail-closed #580/#584 protection: ANY held --exclusive ticket skips its host(s) with 0 SSH!
            if state == 'held' and exclusive:
                lease = ExclusiveLease(
                    seq=seq,
                    resources=tuple(res_list),
                    owner=owner,
                    task=task,
                    command=command[:160],
                )
                for h in hosts:
                    liveness.exclusive_hosts.setdefault(h, []).append(lease)

            paths: list[str] = []
            tokens: list[str] = [t for t in (task, branch) if t]
            extra_text = [command]
            for jkey in ('job_id', 'fenced_job_id'):
                jid_val = rec.get(jkey)
                if jid_val is not None and int(jid_val) in all_jobs_by_id:
                    linked = all_jobs_by_id[int(jid_val)]
                    if linked['workdir']:
                        paths.append(linked['workdir'])
                    if linked['name']:
                        tokens.append(linked['name'])
                    if linked['command']:
                        extra_text.append(linked['command'])
            ref = {
                'label': f'active_lease:#{seq}({state},res={",".join(res_list)})',
                'paths': paths,
                'tokens': tokens,
                'text': ' '.join(t for t in extra_text if t),
            }
            add_ref(hosts, ref)
            liveness.global_active_refs.append(ref)

        # 3. Optional PeerSwarm PM tables (items, merges, reviews, subagents) for extra protection.
        if 'items' in tables:
            icols = _table_columns(conn, 'items')
            if {'id', 'status'}.issubset(icols):
                wp_expr = 'worktree_path' if 'worktree_path' in icols else 'NULL'
                br_expr = 'branch' if 'branch' in icols else 'NULL'
                for iid, wp, br in conn.execute(
                    f"SELECT id, {wp_expr}, {br_expr} FROM items WHERE status NOT IN ('done', 'cancelled')"
                ).fetchall():
                    paths = [str(wp)] if wp else []
                    tokens = [str(br)] if br else []
                    if paths or tokens:
                        liveness.global_active_refs.append({
                            'label': f'active_item:#{iid}', 'paths': paths, 'tokens': tokens, 'text': '',
                        })
        if 'merges' in tables:
            mcols = _table_columns(conn, 'merges')
            if {'id', 'status', 'branch'}.issubset(mcols):
                for mid, br in conn.execute(
                    "SELECT id, branch FROM merges WHERE status IN ('pending', 'testing', 'approved')"
                ).fetchall():
                    if br:
                        liveness.global_active_refs.append({
                            'label': f'active_merge:#{mid}', 'paths': [], 'tokens': [str(br)], 'text': '',
                        })
        if 'reviews' in tables:
            rcols = _table_columns(conn, 'reviews')
            if {'id', 'status'}.issubset(rcols):
                ap_expr = 'artifact_path' if 'artifact_path' in rcols else 'NULL'
                br_expr = 'branch' if 'branch' in rcols else 'NULL'
                for rid, ap, br in conn.execute(
                    f"SELECT id, {ap_expr}, {br_expr} FROM reviews WHERE status IN ('pending', 'in_progress', 'changes_requested')"
                ).fetchall():
                    paths = [str(ap)] if ap else []
                    tokens = [str(br)] if br else []
                    if paths or tokens:
                        liveness.global_active_refs.append({
                            'label': f'active_review:#{rid}', 'paths': paths, 'tokens': tokens, 'text': '',
                        })
        if 'subagents' in tables:
            scols = _table_columns(conn, 'subagents')
            if {'id', 'status', 'worktree_path'}.issubset(scols):
                for sid, wp in conn.execute(
                    "SELECT id, worktree_path FROM subagents WHERE status = 'running'"
                ).fetchall():
                    if wp:
                        liveness.global_active_refs.append({
                            'label': f'active_subagent:#{sid}', 'paths': [str(wp)], 'tokens': [], 'text': '',
                        })
    finally:
        conn.close()

    return liveness


# ------------------------- Coordinator Shared Context -------------------------


def _read_repo_sparkinfer_revision(repo_root: Path) -> str | None:
    try:
        res = subprocess.run(
            ['git', '-C', str(repo_root), 'ls-tree', 'HEAD', 'third_party/sparkinfer'],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        return None
    parts = res.stdout.strip().split()
    if len(parts) >= 3 and len(parts[2]) == 40 and all(c in '0123456789abcdef' for c in parts[2].lower()):
        return parts[2].lower()
    return None


def _load_wip_slots_state(
    cache_root: Path,
    cutoff: float,
    active_refs: list[dict],
    coordinator_pins: list[dict],
) -> tuple[dict[str, list[str]], set[str], set[str]]:
    """Inspect ROOT/wip-slots to map wip_instance -> slot names and find recent/active instances."""
    slots_map: dict[str, list[str]] = {}
    recent_instances: set[str] = set()
    active_instances: set[str] = set()
    slots_dir = cache_root / 'wip-slots'
    if not slots_dir.is_dir() or slots_dir.is_symlink():
        return slots_map, recent_instances, active_instances

    json_files: list[Path] = []
    try:
        for entry in sorted(slots_dir.iterdir()):
            if entry.is_symlink():
                continue
            if entry.is_file() and entry.suffix == '.json':
                json_files.append(entry)
            elif entry.is_dir():
                try:
                    for sub in sorted(entry.iterdir()):
                        if not sub.is_symlink() and sub.is_file() and sub.suffix == '.json':
                            json_files.append(sub)
                except OSError:
                    continue
    except OSError:
        return slots_map, recent_instances, active_instances

    for path in json_files:
        try:
            st = path.lstat()
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        inst = str(data.get('wip_instance') or '').strip()
        slot = str(data.get('slot') or '').strip()
        if not inst:
            continue
        if slot:
            slots_map.setdefault(inst, [])
            if slot not in slots_map[inst]:
                slots_map[inst].append(slot)
        if st.st_mtime >= cutoff:
            recent_instances.add(inst)

    # Mark any instance whose name or registered slot is referenced by active PeerSwarm refs or pins.
    pin_rels = {str(p.get('rel', '')) for p in coordinator_pins}
    for inst, s_list in slots_map.items():
        if any(
            rel in (f'builds/wip-{inst}', f'wip-run/{inst}') or rel.startswith(f'builds/wip-{inst}/') or rel.startswith(f'wip-run/{inst}/')
            for rel in pin_rels
        ):
            active_instances.add(inst)
            continue
        toks = tuple(t for t in (inst, f'wip-{inst}', *s_list) if t)
        if host_agent._active_ref_reasons(active_refs, tokens=toks):
            active_instances.add(inst)

    return slots_map, recent_instances, active_instances


def query_open_pr_commits(repository: str = REPOSITORY) -> dict[str, int] | None:
    """Query GitHub for all commits on open PRs (None on failure -> fail closed on placement publications)."""
    owner, name = repository.split('/', 1)
    commits: dict[str, int] = {}
    after: str | None = None
    while True:
        cmd = [
            'gh', 'api', 'graphql',
            '-F', f'owner={owner}',
            '-F', f'name={name}',
            '-f', f'query={OPEN_PR_COMMITS_QUERY}',
            *(['-F', f'after={after}'] if after else []),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            page = json.loads(res.stdout)['data']['repository']['pullRequests'] if res.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError):
            page = None
        if page is None:
            return None
        for pr in page['nodes']:
            number = int(pr['number'])
            history = pr['commits']
            if history['totalCount'] > len(history['nodes']):
                return None  # truncated history -> fail closed
            oids = [pr['headRefOid'], *(item['commit']['oid'] for item in history['nodes'])]
            for event in pr['timelineItems']['nodes']:
                for side in ('beforeCommit', 'afterCommit'):
                    if event.get(side):
                        oids.append(event[side]['oid'])
            for oid in oids:
                commits.setdefault(oid, number)
        if not page['pageInfo']['hasNextPage']:
            return commits
        after = page['pageInfo']['endCursor']


def _collect_coordinator_placement_metadata(cache_root: Path) -> tuple[set[str], dict[str, str]]:
    revs: set[str] = set()
    shas: dict[str, str] = {}
    builds_dir = cache_root / 'builds'
    if not builds_dir.is_dir():
        return revs, shas
    for store_name in host_agent.PLACEMENT_STORES:
        store_dir = builds_dir / store_name
        cur = store_dir / 'current'
        if cur.is_symlink():
            resolved = Path(os.path.realpath(cur))
            if resolved.is_dir() and resolved.parent == Path(os.path.realpath(store_dir)):
                s_revs, s_shas = host_agent._read_current_inputs_metadata(Path(os.path.realpath(store_dir)), resolved)
                revs.update(s_revs)
                for k, v in s_shas.items():
                    shas.setdefault(k, v)
    return revs, shas


# ------------------------- Remote SSH Execution -------------------------


def run_remote_host_agent(
    host: str,
    payload: dict,
    *,
    timeout_secs: int = DEFAULT_PLAN_TIMEOUT,
    connect_timeout_secs: int = DEFAULT_SSH_CONNECT_TIMEOUT,
    ssh_bin: str = 'ssh',
) -> dict:
    """Execute cache_gc_host_agent.py on remote host over BatchMode SSH with JSON stdin/stdout."""
    _validate_hostname(host)
    script_text = Path(host_agent.__file__).read_text(encoding='utf-8')
    envelope = json.dumps({'script': script_text, 'payload': payload})
    remote_cmd = shlex.join(['python3', '-c', _REMOTE_BOOTSTRAP])
    cmd = [
        ssh_bin,
        '-T',
        '-o', 'BatchMode=yes',
        '-o', f'ConnectTimeout={int(connect_timeout_secs)}',
        '-o', 'ServerAliveInterval=15',
        '-o', 'ServerAliveCountMax=3',
        '--',
        host,
        remote_cmd,
    ]
    try:
        res = subprocess.run(
            cmd,
            input=envelope,
            capture_output=True,
            text=True,
            timeout=timeout_secs,
        )
    except subprocess.TimeoutExpired:
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'unreachable',
            'exit_code': 1,
            'error': f'ssh timed out after {timeout_secs}s (fail closed; host not assumed idle)',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [f'ssh timeout ({timeout_secs}s)'],
            'totals': _empty_host_totals(),
        }
    except OSError as error:
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'unreachable',
            'exit_code': 1,
            'error': f'ssh spawn failed: {error}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [str(error)],
            'totals': _empty_host_totals(),
        }

    if res.returncode == 255:
        detail = res.stderr.strip() or f'ssh exited 255'
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'unreachable',
            'exit_code': 1,
            'error': f'host unreachable via ssh: {detail}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [detail],
            'totals': _empty_host_totals(),
        }

    if res.returncode != 0:
        detail = res.stderr.strip() or res.stdout.strip() or f'remote exited {res.returncode}'
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'error',
            'exit_code': 2,
            'error': f'remote agent failed (exit {res.returncode}): {detail}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [detail],
            'totals': _empty_host_totals(),
        }

    try:
        parsed = json.loads(res.stdout)
    except ValueError as error:
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'error',
            'exit_code': 2,
            'error': f'remote agent returned invalid JSON: {error}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [str(error)],
            'totals': _empty_host_totals(),
        }
    if not isinstance(parsed, dict):
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'error',
            'exit_code': 2,
            'error': 'remote agent JSON is not an object',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': ['invalid JSON root'],
            'totals': _empty_host_totals(),
        }
    return parsed


def _empty_host_totals() -> dict:
    return {
        'reclaimable_containers': 0,
        'reclaimable_paths': 0,
        'reclaimable_bytes': 0,
        'kept_containers': 0,
        'kept_paths': 0,
        'removed_containers': 0,
        'removed_paths': 0,
        'reclaimed_bytes_allocated': 0,
        'reclaimed_bytes_df': 0,
    }


def _skipped_exclusive_host_report(spec: HostSpec, leases: list[ExclusiveLease]) -> dict:
    lease_summaries = [
        f'ticket #{l.seq} (owner={l.owner or "?"}, resources={",".join(l.resources)}'
        + (f', task={l.task}' if l.task else '') + ')'
        for l in leases
    ]
    return {
        'host': spec.name,
        'role': spec.role,
        'status': 'skipped',
        'skip_reason': 'exclusive_lease_held',
        'exit_code': 0,
        'ssh_invoked': False,
        'exclusive_leases': [
            {'seq': l.seq, 'resources': list(l.resources), 'owner': l.owner, 'task': l.task, 'command': l.command}
            for l in leases
        ],
        'error': None,
        'detail': 'skipped without SSH/touch: ' + '; '.join(lease_summaries),
        'candidates': [],
        'kept': [],
        'removed': [],
        'errors': [],
        'totals': _empty_host_totals(),
    }


# ------------------------- Audit Logging & Formatting -------------------------


def _write_atomic(path: Path, data: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    tmp.write_text(data, encoding='utf-8')
    os.replace(tmp, path)


def _append_audit_rows(cache_root: Path, report: dict):
    """Append structured JSONL audit rows to ROOT/cache-gc-audit.jsonl and summary to ROOT/cache-gc.log."""
    if not cache_root.is_dir():
        return
    ts = report['generated_at_utc']
    actor = report['actor']
    audit_file = cache_root / 'cache-gc-audit.jsonl'
    rows: list[dict] = []
    for h in report['hosts']:
        for item in h.get('removed', ()):
            rows.append({
                'timestamp_utc': ts,
                'event': 'gc.remove',
                'actor': actor,
                'actor_source': report.get('actor_source', ''),
                'host': h['host'],
                'kind': item.get('kind', ''),
                'target': item.get('target', ''),
                'bytes': int(item.get('bytes', 0)),
                'reason': item.get('reason', ''),
                'result': item.get('result', 'removed'),
            })
        rows.append({
            'timestamp_utc': ts,
            'event': 'gc.host_summary',
            'actor': actor,
            'actor_source': report.get('actor_source', ''),
            'host': h['host'],
            'status': h.get('status', ''),
            'skip_reason': h.get('skip_reason'),
            'totals': h.get('totals', {}),
            'errors': h.get('errors', []),
        })
    try:
        with open(audit_file, 'a', encoding='utf-8') as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True) + '\n')
    except OSError as error:
        print(f'cache-gc: could not append audit log {audit_file}: {error}', file=sys.stderr, flush=True)

    totals = report['totals']
    summary = (
        f"{ts} multihost-apply actor={actor} hosts={','.join(report['hosts_requested'])} "
        f"removed_containers={totals['removed_containers']} removed_paths={totals['removed_paths']} "
        f"reclaimed_alloc={_gib(totals['reclaimed_bytes_allocated'])} reclaimed_df={_gib(totals['reclaimed_bytes_df'])} "
        f"ok={totals['hosts_ok']} skipped={totals['hosts_skipped']} "
        f"unreachable={totals['hosts_unreachable']} errors={totals['hosts_error']}"
    )
    try:
        with open(cache_root / 'cache-gc.log', 'a', encoding='utf-8') as stream:
            stream.write(summary + '\n')
    except OSError as error:
        print(f'cache-gc: could not append {cache_root / "cache-gc.log"}: {error}', file=sys.stderr, flush=True)


def _gib(value: int | float) -> str:
    return f'{value / (1 << 30):.2f} GiB'


def format_human_report(report: dict, *, verbose: bool = False) -> str:
    """Format a crisp human-readable per-host report for --plan or --apply."""
    lines: list[str] = []
    mode_label = 'PLAN (read-only; pass --apply to remove)' if report['mode'] == 'plan' else 'APPLY'
    lines.append(f"=== CuteAFD Multi-Host cache-gc [{mode_label}] ===")
    lines.append(
        f"UTC: {report['generated_at_utc']} | actor={report['actor']} | "
        f"older_than={report['older_than_hours']:g}h | keep_newest_placements={report['keep_newest_placements']}"
    )
    lines.append(
        f"Hosts ({len(report['hosts_requested'])}): {', '.join(report['hosts_requested'])} | "
        f"PeerSwarm DB: {report['peerswarm_db']} "
        f"(active_jobs={report['liveness']['active_jobs']}, active_tickets={report['liveness']['active_tickets']})"
    )
    lines.append(
        f"Coordinator pins: active={report['coordinator_pins_active']} | "
        f"open_pr_check={'ok (' + str(report['open_pr_commits_count']) + ' commits)' if report['open_pr_commits_count'] is not None else 'UNAVAILABLE (placement publications fail-closed kept)'}"
    )

    for h in report['hosts']:
        t = h.get('totals') or _empty_host_totals()
        lines.append('')
        header = f"--- Host: {h['host']} ({h.get('role', '')}) [status={h.get('status', '?')}] ---"
        lines.append(header)
        if h.get('status') == 'skipped':
            lines.append(f"  SKIPPED ({h.get('skip_reason')}): {h.get('detail') or h.get('error') or ''}")
            continue
        if h.get('status') in ('unreachable', 'error'):
            lines.append(f"  ERROR: {h.get('error')}")
            continue
        if h.get('cache_root'):
            lines.append(f"  cache_root: {h['cache_root']}")
        active_jobs = h.get('active_peerswarm_jobs') or []
        if active_jobs:
            jstr = ', '.join(f"#{j['id']}({j['name']},{j['status']})" for j in active_jobs[:6])
            lines.append(f"  active PeerSwarm jobs ({len(active_jobs)}): {jstr}")
        for store, info in sorted((h.get('placement_current_targets') or {}).items()):
            if info.get('valid'):
                lines.append(f"  protected current: {store}/current -> {info.get('target_name')} ({info.get('resolved')})")
            else:
                lines.append(f"  WARNING invalid current symlink: {store} -> {info.get('resolved')} (store fail-closed)")
        serving = h.get('protected_serving_containers') or []
        if serving:
            names = ', '.join(f"{s['name']}({s['status']})" for s in serving[:8])
            more = f' (+{len(serving) - 8} more)' if len(serving) > 8 else ''
            lines.append(f"  protected serving containers ({len(serving)}): {names}{more}")
        for w in (h.get('warnings') or []):
            lines.append(f"  WARNING: {w}")

        if report['mode'] == 'plan':
            lines.append(
                f"  reclaimable: containers={t['reclaimable_containers']} paths={t['reclaimable_paths']} "
                f"allocated={_gib(t['reclaimable_bytes'])} | kept: containers={t['kept_containers']} paths={t['kept_paths']}"
            )
            for item in h.get('candidates', ()):
                if item['kind'] == 'wip_container':
                    lines.append(
                        f"    [PLAN REMOVE] wip_container  state={item.get('state')} age={item.get('age_hours', 0):.1f}h  "
                        f"{item['target']} ({item.get('short_id')})  reason={item.get('reason')}"
                    )
                else:
                    lines.append(
                        f"    [PLAN REMOVE] {item['kind']:21} {_gib(item.get('bytes', 0)):>10}  "
                        f"age={item.get('age_hours', 0):.1f}h  {item.get('rel') or item['target']}  reason={item.get('reason')}"
                    )
        else:
            lines.append(
                f"  removed: containers={t['removed_containers']} paths={t['removed_paths']} "
                f"allocated={_gib(t['reclaimed_bytes_allocated'])} df={_gib(t['reclaimed_bytes_df'])} | "
                f"kept: {len(h.get('kept', ()))}, errors: {len(h.get('errors', ()))}"
            )
            for item in h.get('removed', ()):
                lines.append(
                    f"    [REMOVED] {item['kind']:21} {_gib(item.get('bytes', 0)):>10}  "
                    f"{item.get('rel') or item['target']}"
                )
            for err in h.get('errors', ()):
                lines.append(f"    [ERROR] {err}")

        kept_items = h.get('kept') or []
        if kept_items:
            if verbose:
                for k in kept_items:
                    lines.append(
                        f"    [KEPT] {k['kind']:21} {k.get('rel') or k['target']}: {'; '.join(k.get('reasons', ()))}"
                    )
            else:
                # Always show notable protected items (pins, current, active refs, non-idle containers, locks)
                # and summarize purely grace-window items.
                reason_counts: dict[str, int] = {}
                notable: list[dict] = []
                for k in kept_items:
                    rs = k.get('reasons') or []
                    for r in rs:
                        key = r.split(':', 1)[0].split(' ', 1)[0]
                        reason_counts[key] = reason_counts.get(key, 0) + 1
                    if any(
                        r.startswith((
                            'evidence_pin', 'current_symlink_target', 'active_container_processes',
                            'active_gpu_process', 'referenced_by_', 'active_sparkinfer_revision',
                            'referenced_by_current_placement_pmul', 'locked_', 'in_use_by_process',
                            'hard_protected', 'invalid_current_symlink',
                        ))
                        for r in rs
                    ):
                        notable.append(k)
                summary_str = ', '.join(f'{k}={v}' for k, v in sorted(reason_counts.items()))
                lines.append(f"  kept breakdown ({len(kept_items)} items): {summary_str}")
                for k in notable[:25]:
                    lines.append(
                        f"    [PROTECTED] {k['kind']:21} {k.get('rel') or k['target']}: {'; '.join(k.get('reasons', ()))}"
                    )
                if len(notable) > 25:
                    lines.append(f"    ... and {len(notable) - 25} more protected items (pass --verbose for full list)")

    gt = report['totals']
    lines.append('')
    lines.append('=== Cluster Totals ===')
    if report['mode'] == 'plan':
        lines.append(
            f"hosts_ok={gt['hosts_ok']} hosts_skipped={gt['hosts_skipped']} "
            f"hosts_unreachable={gt['hosts_unreachable']} hosts_error={gt['hosts_error']} | "
            f"reclaimable_containers={gt['reclaimable_containers']} reclaimable_paths={gt['reclaimable_paths']} "
            f"reclaimable_allocated={_gib(gt['reclaimable_bytes'])}"
        )
    else:
        lines.append(
            f"hosts_ok={gt['hosts_ok']} hosts_skipped={gt['hosts_skipped']} "
            f"hosts_unreachable={gt['hosts_unreachable']} hosts_error={gt['hosts_error']} | "
            f"removed_containers={gt['removed_containers']} removed_paths={gt['removed_paths']} "
            f"reclaimed_allocated={_gib(gt['reclaimed_bytes_allocated'])} reclaimed_df={_gib(gt['reclaimed_bytes_df'])}"
        )
    return '\n'.join(lines) + '\n'


# ------------------------- Main Multi-Host Orchestrator -------------------------


def run_multihost_gc(
    *,
    cache_root: Path,
    config_path: Path,
    hosts_spec: str,
    older_than_hours: float = DEFAULT_OLDER_THAN_HOURS,
    keep_newest_placements: int = DEFAULT_KEEP_NEWEST_PLACEMENTS,
    apply: bool = False,
    actor: str | None = None,
    no_placement_prune: bool = False,
    peerswarm_db: Path | None = None,
    now_utc: dt.datetime | None = None,
    plan_out: Path | None = None,
    json_output: bool = False,
    verbose: bool = False,
    ssh_connect_timeout: int = DEFAULT_SSH_CONNECT_TIMEOUT,
    plan_timeout: int = DEFAULT_PLAN_TIMEOUT,
    apply_timeout: int = DEFAULT_APPLY_TIMEOUT,
    remote_runner=None,
    local_runner=None,
    pr_commits_loader=None,
    docker_bin: str = 'docker',
    nvidia_smi_bin: str = 'nvidia-smi',
    remote_cache_roots: dict[str, str] | None = None,
) -> tuple[int, dict]:
    """Run read-only --plan (default) or explicit --apply across selected CuteAFD build hosts."""
    if older_than_hours <= 0:
        raise ConfigError('--older-than-hours must be positive')
    if keep_newest_placements < 0:
        raise ConfigError('--keep-newest must be non-negative')

    actor_name, actor_source = validate_actor(actor)
    now_dt = (now_utc or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    now_iso = now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    cutoff = now_dt.timestamp() - older_than_hours * 3600.0

    inventory = load_cluster_inventory(config_path)
    target_hosts = resolve_hosts(inventory, hosts_spec)
    db_path = peerswarm_db if peerswarm_db is not None else (inventory.state_dir / 'work' / 'peerswarm.db')

    # Fail closed on unreadable/corrupt PeerSwarm SQLite BEFORE touching any host!
    liveness = load_peerswarm_liveness(db_path, inventory)

    # Validate coordinator evidence-pins.json BEFORE touching any host!
    host_agent._real.cache_clear()
    coordinator_pin_entries = host_agent.load_host_pins(cache_root, now_dt, [])
    coordinator_pins_payload = [
        {
            'rel': p.rel,
            'owner': p.owner,
            'expires': p.expires,
            'status': p.status,
            'protection_ends_utc': p.protection_ends_utc,
            'reason': p.reason,
        }
        for p in coordinator_pin_entries
    ]

    all_active_refs = list(liveness.global_active_refs)
    for h_refs in liveness.active_refs_by_host.values():
        all_active_refs.extend(h_refs)
    wip_slots_map, recent_wip_instances, active_wip_instances = _load_wip_slots_state(
        cache_root, cutoff, all_active_refs, coordinator_pins_payload,
    )

    active_sparkinfer_revs, current_pmul_shas = _collect_coordinator_placement_metadata(cache_root)
    repo_si_rev = _read_repo_sparkinfer_revision(inventory.repo_root)
    if repo_si_rev:
        active_sparkinfer_revs.add(repo_si_rev)

    if no_placement_prune:
        open_pr_commits: dict[str, int] | None = {}
    else:
        loader = pr_commits_loader or query_open_pr_commits
        open_pr_commits = loader()

    exec_local = local_runner or host_agent.run_host_agent
    exec_remote = remote_runner or (
        lambda h, p, timeout: run_remote_host_agent(
            h, p, timeout_secs=timeout, connect_timeout_secs=ssh_connect_timeout,
        )
    )
    remote_roots = remote_cache_roots or {}

    def build_host_payload(spec: HostSpec, mode: str, cur_liveness: PeerswarmLiveness,
                           *, approved_cids=None, approved_paths=None) -> dict:
        refs = list(cur_liveness.global_active_refs) + list(cur_liveness.active_refs_by_host.get(spec.name, ()))
        host_cache_root = str(cache_root) if spec.is_local else remote_roots.get(spec.name)
        return {
            'host': spec.name,
            'role': spec.role,
            'mode': mode,
            'now_utc': now_iso,
            'older_than_hours': older_than_hours,
            'keep_newest_placements': keep_newest_placements,
            'no_placement_prune': no_placement_prune,
            'cache_root': host_cache_root,
            'coordinator_pins': coordinator_pins_payload,
            'recent_wip_instances': sorted(recent_wip_instances),
            'active_wip_instances': sorted(active_wip_instances),
            'wip_slots_map': wip_slots_map,
            'active_refs': refs,
            'active_sparkinfer_revs': sorted(active_sparkinfer_revs),
            'current_pmul_shas': current_pmul_shas,
            'open_pr_commits': open_pr_commits,
            'approved_container_ids': approved_cids,
            'approved_paths': approved_paths,
            'docker_bin': docker_bin,
            'nvidia_smi_bin': nvidia_smi_bin,
        }

    # Phase 1: Plan across all non-exclusive hosts (concurrently across independent hosts, preserving order).
    planned_by_idx: dict[int, dict] = {}
    to_plan: list[tuple[int, HostSpec, dict]] = []
    for idx, spec in enumerate(target_hosts):
        # Strict #580/#584 fail-closed guard: DO NOT even SSH or inspect an exclusively leased host!
        excl = liveness.exclusive_hosts.get(spec.name)
        if excl:
            planned_by_idx[idx] = _skipped_exclusive_host_report(spec, excl)
            continue
        to_plan.append((idx, spec, build_host_payload(spec, 'plan', liveness)))

    def _run_plan_one(item: tuple[int, HostSpec, dict]) -> tuple[int, dict]:
        idx, spec, payload = item
        if spec.is_local:
            res = exec_local(payload)
        else:
            res = exec_remote(spec.name, payload, plan_timeout)
        res['active_peerswarm_jobs'] = liveness.active_jobs_by_host.get(spec.name, [])
        return idx, res

    if len(to_plan) <= 1:
        for item in to_plan:
            idx, res = _run_plan_one(item)
            planned_by_idx[idx] = res
    else:
        with ThreadPoolExecutor(max_workers=min(len(to_plan), 6)) as pool:
            for idx, res in pool.map(_run_plan_one, to_plan):
                planned_by_idx[idx] = res

    host_results: list[dict] = []
    for idx, spec in enumerate(target_hosts):
        plan_res = planned_by_idx[idx]
        if not apply or plan_res.get('status') != 'ok':
            host_results.append(plan_res)
            continue

        # In --apply mode: only remove what --plan selected, and RE-CHECK PeerSwarm SQLite
        # (including exclusive leases!) immediately before applying to this host!
        plan_cands = plan_res.get('candidates') or []
        if not plan_cands:
            host_results.append({
                **plan_res,
                'removed': [],
            })
            continue

        fresh_liveness = load_peerswarm_liveness(db_path, inventory)
        fresh_excl = fresh_liveness.exclusive_hosts.get(spec.name)
        if fresh_excl:
            host_results.append(_skipped_exclusive_host_report(spec, fresh_excl))
            continue

        approved_cids = [c['id'] for c in plan_cands if c.get('kind') == 'wip_container' and c.get('id')]
        approved_paths = [c['target'] for c in plan_cands if c.get('kind') != 'wip_container' and c.get('target')]
        apply_payload = build_host_payload(
            spec, 'apply', fresh_liveness,
            approved_cids=approved_cids,
            approved_paths=approved_paths,
        )
        if spec.is_local:
            apply_res = exec_local(apply_payload)
        else:
            apply_res = exec_remote(spec.name, apply_payload, apply_timeout)
        apply_res['active_peerswarm_jobs'] = fresh_liveness.active_jobs_by_host.get(spec.name, [])
        host_results.append(apply_res)

    # Aggregate cluster totals & fail-closed exit code.
    totals = {
        'hosts_ok': 0,
        'hosts_skipped': 0,
        'hosts_unreachable': 0,
        'hosts_error': 0,
        'reclaimable_containers': 0,
        'reclaimable_paths': 0,
        'reclaimable_bytes': 0,
        'removed_containers': 0,
        'removed_paths': 0,
        'reclaimed_bytes_allocated': 0,
        'reclaimed_bytes_df': 0,
    }
    worst_exit = 0
    for h in host_results:
        st = h.get('status', 'error')
        ec = int(h.get('exit_code', 0))
        if st == 'ok':
            totals['hosts_ok'] += 1
        elif st == 'skipped':
            totals['hosts_skipped'] += 1
        elif st == 'unreachable':
            totals['hosts_unreachable'] += 1
            worst_exit = max(worst_exit, 1)
        elif st == 'partial_error':
            totals['hosts_error'] += 1
            worst_exit = max(worst_exit, 1)
        else:
            totals['hosts_error'] += 1
            worst_exit = max(worst_exit, 2 if ec >= 2 else 1)
        if ec >= 2:
            worst_exit = max(worst_exit, 2)
        elif ec == 1:
            worst_exit = max(worst_exit, 1)

        ht = h.get('totals') or {}
        totals['reclaimable_containers'] += int(ht.get('reclaimable_containers', 0))
        totals['reclaimable_paths'] += int(ht.get('reclaimable_paths', 0))
        totals['reclaimable_bytes'] += int(ht.get('reclaimable_bytes', 0))
        totals['removed_containers'] += int(ht.get('removed_containers', 0))
        totals['removed_paths'] += int(ht.get('removed_paths', 0))
        totals['reclaimed_bytes_allocated'] += int(ht.get('reclaimed_bytes_allocated', 0))
        totals['reclaimed_bytes_df'] += int(ht.get('reclaimed_bytes_df', 0))

    report = {
        'schema': 1,
        'mode': 'apply' if apply else 'plan',
        'generated_at_utc': now_iso,
        'actor': actor_name,
        'actor_source': actor_source,
        'older_than_hours': older_than_hours,
        'keep_newest_placements': keep_newest_placements,
        'hosts_requested': [s.name for s in target_hosts],
        'peerswarm_db': str(db_path.resolve()),
        'coordinator_pins_active': len(coordinator_pins_payload),
        'open_pr_commits_count': None if open_pr_commits is None else len(open_pr_commits),
        'liveness': {
            'active_jobs': liveness.active_jobs_count,
            'active_tickets': liveness.active_tickets_count,
            'exclusive_hosts': sorted(liveness.exclusive_hosts.keys()),
        },
        'totals': totals,
        'hosts': host_results,
    }

    if plan_out is not None:
        _write_atomic(plan_out, json.dumps(report, indent=2) + '\n')

    if apply:
        _append_audit_rows(cache_root, report)

    if json_output:
        print(json.dumps(report, indent=2))
    else:
        sys.stdout.write(format_human_report(report, verbose=verbose))

    return worst_exit, report
