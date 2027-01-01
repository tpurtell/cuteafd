#!/usr/bin/env python3
"""Python client for PeerSwarm's SQLite fair resource & lock scheduler.

Replaces the legacy flock/hwq implementation in scripts/hw/hwlock.py,
scripts/build/build-slot.sh, and scripts/build/build-resource.py. All locking,
FIFO queuing, bounded backfill, nesting refusal, and dead-PID reaping are
delegated to the Rust `peerswarm resource` binary.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
import tomllib
from collections.abc import Iterable, Mapping
from pathlib import Path

LEGACY_SPARK_HOSTS = ('ostrich', 'dodo', 'emu', 'kiwi')
SINGLE_SLOT_SPARK_HOSTS = (*LEGACY_SPARK_HOSTS, 'rhea', 'moa')
LAN_SEEDS = ('kakapo', 'cassowary')
FABRIC_SPARK_HOSTS = (*SINGLE_SLOT_SPARK_HOSTS, *LAN_SEEDS)
DEDICATED_SPARK_HOSTS = ('rhea', 'moa', *LAN_SEEDS)
ALL_SPARK_HOSTS = FABRIC_SPARK_HOSTS
SEED_GPUS = tuple(f'{seed}-gpu' for seed in LAN_SEEDS)  # one slot each; the seed locks count builds
DEFAULT_RESOURCE_CAPACITIES = {seed: 3 for seed in LAN_SEEDS}
GPU_LOCKS = ('gpu0', 'gpu1')
POOL_LIMITS = {'sparks': 8, 'gpu': 2}
POOL_ORDER = ('sparks', 'gpu')
ORDER = (
    'sparks',
    *GPU_LOCKS,
    *LEGACY_SPARK_HOSTS,
    'rhea',
    'moa',
    *LAN_SEEDS,
    *SEED_GPUS,
    'maxq',
    'maxq-build',
    'release-build',
    'build',
    'export-mem',
    'cpu-gate',
)
_POOL_SPEC_RE = re.compile(r'^([a-z][a-z0-9_-]*):([0-9]+)$')
_GPU_LOCK_RE = re.compile(r'^gpu([0-9]+)$')
PROPAGATED_ENV_KEYS = (
    'CUTEAFD_HW_LOCKS_HELD',
    'PEERSWARM_LOCKS_HELD',
    'PEERSWARM_RESOURCE_TICKET',
    'PEERSWARM_SPARK_HOSTS',
    'PEERSWARM_GPU_DEVICES',
    'PEERSWARM_GPU_LOCKS',
)
STOP_GRACE_S = 80.0
HARD_STOP_S = STOP_GRACE_S + 5.0
NESTED_EXIT = 77
OVERRAN = [False]
# Optional explicit state-dir override (used by test fixtures isolating locks).
LOCK_DIR: Path | None = None


class PreflightFailed(RuntimeError):
    """Raised when a pre-enqueue or at-grant preflight check fails."""


class Cancelled(BaseException):
    """Raised when a waiter or holder is cancelled by signal."""


def repo_root() -> Path:
    env_root = os.environ.get('PEERSWARM_ROOT')
    if env_root and (Path(env_root) / 'peerswarm.toml').is_file():
        return Path(env_root).resolve()
    cur = Path(__file__).resolve().parents[2]
    while True:
        if (cur / 'peerswarm.toml').is_file():
            return cur
        if cur.parent == cur:
            return Path(__file__).resolve().parents[2]
        cur = cur.parent


def peerswarm_bin() -> str:
    env_bin = os.environ.get('PEERSWARM_BIN')
    if env_bin and os.access(env_bin, os.X_OK):
        return env_bin
    candidate = repo_root() / 'peerswarm' / 'target' / 'release' / 'peerswarm'
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    found = shutil.which('peerswarm')
    if found:
        return found
    raise FileNotFoundError(
        f'peerswarm binary not found; build with: cargo build --release --manifest-path {repo_root() / "peerswarm/Cargo.toml"}'
    )


def _base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault('PEERSWARM_ROOT', str(repo_root()))
    # Honor explicit test isolation via LOCK_DIR or CUTEAFD_LOCK_DIR.
    if LOCK_DIR is not None:
        env['PEERSWARM_STATE_DIR'] = str(LOCK_DIR)
    elif 'PEERSWARM_STATE_DIR' not in env and os.environ.get('CUTEAFD_LOCK_DIR'):
        env['PEERSWARM_STATE_DIR'] = os.environ['CUTEAFD_LOCK_DIR']
    if extra:
        env.update(extra)
    return env


def defined_resources(root: Path | None = None) -> frozenset[str]:
    """Return resource names declared in `[resources.definitions]` (or `[resources].order`) of `peerswarm.toml`.

    Returns `frozenset()` only when `peerswarm.toml` does not exist or lacks both
    `[resources.definitions]` and `[resources].order`. Raises `ValueError` fail-closed
    on unreadable or malformed `peerswarm.toml`.
    """
    cfg_path = (root or repo_root()) / 'peerswarm.toml'
    if not cfg_path.exists() and not cfg_path.is_symlink():
        return frozenset()
    try:
        data = tomllib.loads(cfg_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f'invalid peerswarm.toml at {cfg_path}: {error}') from error
    if not isinstance(data, Mapping):
        raise ValueError(f'invalid peerswarm.toml at {cfg_path}: root must be a table')
    resources = data.get('resources')
    if resources is None:
        return frozenset()
    if not isinstance(resources, Mapping):
        raise ValueError(f'invalid [resources] table in {cfg_path}')
    defs = resources.get('definitions')
    if defs is not None and not isinstance(defs, Mapping):
        raise ValueError(f'invalid [resources.definitions] table in {cfg_path}')
    order = resources.get('order')
    if order is not None and (
        not isinstance(order, list) or not all(isinstance(name, str) and name.strip() for name in order)
    ):
        raise ValueError(f'invalid [resources].order in {cfg_path}: {order!r}')
    if isinstance(defs, Mapping):
        return frozenset(str(k).strip() for k in defs if str(k).strip())
    if isinstance(order, list):
        return frozenset(name.strip() for name in order)
    return frozenset()


def pool_members(pool_name: str, root: Path | None = None) -> tuple[str, ...]:
    """Return configured member names for `[resources.pools.<pool_name>]` from `peerswarm.toml`.

    Returns `()` only when `peerswarm.toml` does not exist or `[resources.pools.<pool_name>]`
    is unconfigured. Raises `ValueError` fail-closed on unreadable or malformed `peerswarm.toml`.
    """
    cfg_path = (root or repo_root()) / 'peerswarm.toml'
    if not cfg_path.is_file():
        return ()
    try:
        data = tomllib.loads(cfg_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise ValueError(f'invalid peerswarm.toml at {cfg_path}: {error}') from error
    resources = data.get('resources') if isinstance(data, Mapping) else None
    pools = resources.get('pools') if isinstance(resources, Mapping) else None
    entry = pools.get(pool_name) if isinstance(pools, Mapping) else None
    if entry is None:
        return ()
    if not isinstance(entry, Mapping):
        raise ValueError(f'invalid [resources.pools.{pool_name}] table in {cfg_path}')
    raw = entry.get('members')
    if raw is None:
        return ()
    if not isinstance(raw, list) or not all(isinstance(m, str) and m.strip() for m in raw):
        raise ValueError(f'invalid [resources.pools.{pool_name}].members in {cfg_path}: {raw!r}')
    return tuple(m.strip() for m in raw)


def parse_pool_spec(token: str) -> tuple[str, int] | None:
    """Parse a `<pool>:<N>` request token, failing closed on invalid pool/count."""
    if ':' not in token:
        return None
    match = _POOL_SPEC_RE.fullmatch(token)
    if match is None:
        raise ValueError(f'invalid pool lock spec: {token!r}')
    pool, raw_count = match.group(1), match.group(2)
    if pool not in POOL_LIMITS:
        raise ValueError(f'unknown resource pool in lock spec: {token!r}')
    if raw_count.startswith('0'):
        raise ValueError(f'invalid pool count in lock spec {token!r}: must be 1..{POOL_LIMITS[pool]}')
    count = int(raw_count)
    if not 1 <= count <= POOL_LIMITS[pool]:
        raise ValueError(f'pool count out of range in {token!r}: must be 1..{POOL_LIMITS[pool]}')
    return pool, count


def canonical(names) -> list[str]:
    cleaned = [str(n).strip().removesuffix('.lock') for n in names if str(n).strip()]
    concrete: set[str] = set()
    pools: dict[str, str] = {}
    unknown: list[str] = []
    for item in cleaned:
        if item in ORDER:
            concrete.add(item)
        elif ':' in item:
            pool, _ = parse_pool_spec(item)  # raises ValueError on invalid pool/count
            if pool in pools:
                raise ValueError(f'duplicate pool lock spec for {pool!r}: {pools[pool]!r} and {item!r}')
            pools[pool] = item
        else:
            unknown.append(item)
    if unknown:
        raise ValueError(f'unknown hardware locks: {sorted(set(unknown))}')
    result = [n for n in ORDER if n in concrete]
    for pool in POOL_ORDER:
        if pool in pools:
            result.append(pools[pool])
    return result


def held_locks(env: Mapping[str, str] | None = None) -> list[str]:
    """Return concrete locks currently held by enclosing PeerSwarm/hwlock env."""
    source = os.environ if env is None else env
    tokens: list[str] = []
    for key in ('PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD'):
        raw = (source.get(key) or '').strip()
        if not raw:
            continue
        for part in raw.split(','):
            clean = part.strip().removesuffix('.lock')
            if clean and clean not in tokens:
                tokens.append(clean)
    if not tokens:
        return []
    if all(t in ORDER for t in tokens):
        return [n for n in ORDER if n in tokens]
    return tokens


def resource_capacity(name: str, root: Path | None = None) -> int:
    """Return configured slot capacity for `name` from `peerswarm.toml`, failing closed for LAN_SEEDS."""
    cfg_path = (root or repo_root()) / 'peerswarm.toml'
    if cfg_path.is_file():
        try:
            data = tomllib.loads(cfg_path.read_text(encoding='utf-8'))
            resources = data.get('resources') if isinstance(data, Mapping) else None
            defs = resources.get('definitions') if isinstance(resources, Mapping) else None
            entry = defs.get(name) if isinstance(defs, Mapping) else None
            if isinstance(entry, Mapping):
                cap = entry.get('capacity')
                if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1:
                    return cap
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            pass
    return DEFAULT_RESOURCE_CAPACITIES.get(name, 1)


def _proc_ppid(pid: int) -> int | None:
    try:
        raw = Path(f'/proc/{int(pid)}/stat').read_bytes()
        return int(raw.rsplit(b')', 1)[-1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def _ancestor_pids() -> set[int]:
    ancestors: set[int] = set()
    pid: int | None = os.getpid()
    while pid is not None and pid > 1 and pid not in ancestors:
        ancestors.add(pid)
        pid = _proc_ppid(pid)
    return ancestors


def _lineage_allows_holder(holder: Mapping[str, object]) -> bool:
    """Verify a SQLite lease holder PID belongs to this process's enclosing exec or hold lineage."""
    holder_pid = holder.get('pid')
    if isinstance(holder_pid, bool) or not isinstance(holder_pid, int) or holder_pid <= 1:
        return False
    ancestors = _ancestor_pids()
    if holder_pid in ancestors:
        return True
    if holder.get('command') == 'peerswarm resource hold':
        holder_ppid = _proc_ppid(holder_pid)
        if holder_ppid == os.getpid():
            return True
        if holder_ppid is not None and holder_ppid in ancestors:
            grandparent = _proc_ppid(holder_ppid)
            if grandparent is not None and grandparent > 1:
                return True
    return False


def _status_resources(
    env: Mapping[str, str] | None = None,
    *,
    runner=None,
) -> dict[str, dict[str, object]] | None:
    """Query `peerswarm --json resource status` and return a map of resource name -> row, or None."""
    source = os.environ if env is None else env
    sub_env = _base_env()
    for key in ('PEERSWARM_BIN', 'PEERSWARM_ROOT', 'PEERSWARM_STATE_DIR', 'CUTEAFD_LOCK_DIR', 'PATH'):
        val = source.get(key)
        if val:
            sub_env[key] = val
    if 'PEERSWARM_STATE_DIR' not in source and source.get('CUTEAFD_LOCK_DIR'):
        sub_env['PEERSWARM_STATE_DIR'] = source['CUTEAFD_LOCK_DIR']
    root_val = sub_env.get('PEERSWARM_ROOT')
    root_path = Path(root_val).resolve() if root_val and (Path(root_val) / 'peerswarm.toml').is_file() else repo_root()
    ps_bin = env.get('PEERSWARM_BIN') if env is not None else None
    if not (ps_bin and os.access(ps_bin, os.X_OK)):
        try:
            ps_bin = peerswarm_bin()
        except FileNotFoundError:
            return None
    argv = [ps_bin, '--root', str(root_path), '--json', 'resource', 'status']
    try:
        if runner is not None:
            res = runner(argv, env=sub_env, timeout=30)
        else:
            res = subprocess.run(
                argv,
                env=sub_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=True,
            )
        payload = json.loads(res.stdout)
        rows = payload.get('resources')
        if not isinstance(rows, list):
            return None
        return {str(row['name']): row for row in rows if isinstance(row, Mapping) and 'name' in row}
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _is_full_slot_list(slots: object, cap: int) -> bool:
    """True iff `slots` is a list of strict ints (no bools) covering `0..cap-1` exactly."""
    return (
        isinstance(cap, int)
        and not isinstance(cap, bool)
        and cap >= 1
        and isinstance(slots, list)
        and all(isinstance(x, int) and not isinstance(x, bool) for x in slots)
        and sorted(slots) == list(range(cap))
    )


def _holder_exclusively_owns_resource(
    row: Mapping[str, object],
    ticket: str,
    *,
    check_lineage: bool = True,
    require_exclusive_flag: bool = False,
) -> bool:
    """True iff `ticket` is the sole holder owning every slot `0..capacity-1` of `row`."""
    cap = row.get('capacity')
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        return False
    holders = row.get('holders')
    if not isinstance(holders, list) or len(holders) != 1:
        return False
    holder = holders[0]
    if not isinstance(holder, Mapping):
        return False
    if str(holder.get('seq')) != ticket:
        return False
    if require_exclusive_flag and holder.get('exclusive') is not True:
        return False
    if check_lineage and not _lineage_allows_holder(holder):
        return False
    return _is_full_slot_list(holder.get('slots'), cap)


def verified_exclusive_seeds(
    env: Mapping[str, str] | None = None,
    *,
    runner=None,
    require_exclusive_flag: bool = False,
) -> set[str]:
    """Return dual-use LAN seeds (`kakapo`/`cassowary`) verified as all-slot exclusive serving leases.

    Holding `kakapo` + `kakapo-gpu` by name alone can still be a 1/3 build slot + GPU
    (leaving 2 build slots open to concurrent builds). Verify against `peerswarm resource status`
    that our enclosing ticket holds ALL slots (`0..capacity-1`) of both `seed` and `seed-gpu`
    exclusively (which holds for both `--exclusive --locks seed,seed-gpu` and `sparks:N`).
    When `require_exclusive_flag=True`, also requires `holder["exclusive"] is True` (used by
    timed SM121 LAN seed runs requiring an explicit `--exclusive` ticket).
    Fails closed (`set()`) whenever no live exclusive ticket can be verified.
    """
    source = os.environ if env is None else env
    held_set = set(held_locks(source))
    candidates = [s for s in LAN_SEEDS if s in held_set and f'{s}-gpu' in held_set]
    if not candidates:
        return set()
    ticket = (source.get('PEERSWARM_RESOURCE_TICKET') or '').strip()
    if not re.fullmatch(r'[1-9][0-9]*', ticket):
        return set()
    resources = _status_resources(env, runner=runner)
    if not resources:
        return set()
    verified: set[str] = set()
    for seed in candidates:
        seed_row = resources.get(seed)
        gpu_row = resources.get(f'{seed}-gpu')
        if (
            seed_row is not None
            and gpu_row is not None
            and _holder_exclusively_owns_resource(
                seed_row, ticket, require_exclusive_flag=require_exclusive_flag
            )
            and _holder_exclusively_owns_resource(
                gpu_row, ticket, require_exclusive_flag=require_exclusive_flag
            )
        ):
            verified.add(seed)
    return verified


def require_exclusive_enclosing_locks(
    locks: Iterable[str],
    *,
    env: Mapping[str, str] | None = None,
    spark_hosts: Iterable[str] = (),
    runner=None,
    require_exclusive_flag: bool = False,
) -> None:
    """Verify the enclosing PeerSwarm ticket exclusively holds all slots of every lock in `locks`.

    For any dual-use seed (`kakapo`/`cassowary`) in `locks` or `spark_hosts`, requires all slots
    of both `seed` (`0..capacity-1`) and its companion `seed-gpu`. Accepts both explicit
    `--exclusive` leases and `sparks:N` counted pool leases (which allocate all 3/3 slots + `-gpu`),
    while rejecting 1/3 build-slot + GPU leases fail-closed. When `require_exclusive_flag=True`,
    additionally requires `holder["exclusive"] is True` on every checked resource.
    """
    source = os.environ if env is None else env
    lock_list: list[str] = []
    for raw in locks:
        clean = str(raw).strip().removesuffix('.lock')
        if clean and clean not in lock_list:
            lock_list.append(clean)
    for host in spark_hosts:
        h = str(host).strip()
        if h in LAN_SEEDS:
            if h not in lock_list:
                lock_list.append(h)
            if f'{h}-gpu' not in lock_list:
                lock_list.append(f'{h}-gpu')
    for tok in list(lock_list):
        if tok in LAN_SEEDS and f'{tok}-gpu' not in lock_list:
            lock_list.append(f'{tok}-gpu')

    hint = f'exclusive run needs a verified enclosing --exclusive (or sparks:N) lease for {",".join(lock_list)}'
    ticket = (source.get('PEERSWARM_RESOURCE_TICKET') or '').strip()
    if not re.fullmatch(r'[1-9][0-9]*', ticket):
        raise ValueError(hint)
    resources = _status_resources(env, runner=runner)
    if resources is None:
        raise ValueError(f'{hint} (failed to query peerswarm resource status)')

    check_locks: list[str] = []
    for lock in lock_list:
        if lock == 'sparks' and 'sparks' not in resources:
            targets = [h for h in spark_hosts if h in LEGACY_SPARK_HOSTS] or list(LEGACY_SPARK_HOSTS)
            for t in targets:
                if t not in check_locks:
                    check_locks.append(t)
        elif lock not in check_locks:
            check_locks.append(lock)

    for lock in check_locks:
        row = resources.get(lock)
        if row is None or not _holder_exclusively_owns_resource(
            row, ticket, require_exclusive_flag=require_exclusive_flag
        ):
            raise ValueError(f'{hint} (ticket {ticket} does not exclusively hold all slots of {lock} for this process)')


def _grant_exclusive_seeds(
    grant_data: Mapping[str, object],
    concrete_locks: set[str],
    *,
    root: Path | None = None,
) -> set[str]:
    """Return dual-use LAN seeds proven all-slot exclusive in a `--ready-file` grant payload."""
    slots = grant_data.get('slots')
    has_slots_field = slots is not None
    is_excl = grant_data.get('exclusive') is True
    verified: set[str] = set()
    for seed in LAN_SEEDS:
        if seed not in concrete_locks or f'{seed}-gpu' not in concrete_locks:
            continue
        if has_slots_field:
            if isinstance(slots, Mapping):
                s_cap = resource_capacity(seed, root=root)
                g_cap = resource_capacity(f'{seed}-gpu', root=root)
                if (
                    _is_full_slot_list(slots.get(seed), s_cap)
                    and _is_full_slot_list(slots.get(f'{seed}-gpu'), g_cap)
                ):
                    verified.add(seed)
        elif is_excl:
            verified.add(seed)
    return verified


def leased_spark_hosts(env: Mapping[str, str] | None = None, *, runner=None) -> list[str] | None:
    """Resolve leased serving Spark hostnames under managed PeerSwarm execution, else None.

    Dual-use LAN seeds (`kakapo`/`cassowary`) are included ONLY when all-slot exclusivity
    (all build slots + `-gpu` companion) is authoritatively verified via `verified_exclusive_seeds`.
    """
    source = os.environ if env is None else env
    managed = any(
        (key in source and (key in ('PEERSWARM_SPARK_HOSTS', 'PEERSWARM_GPU_DEVICES', 'PEERSWARM_GPU_LOCKS') or bool((source.get(key) or '').strip())))
        for key in ('PEERSWARM_RESOURCE_TICKET', 'PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD',
                    'PEERSWARM_SPARK_HOSTS', 'PEERSWARM_GPU_DEVICES', 'PEERSWARM_GPU_LOCKS')
    )
    if not managed:
        return None
    if 'PEERSWARM_SPARK_HOSTS' in source:
        raw = source['PEERSWARM_SPARK_HOSTS'].strip()
        parsed = [h.strip() for h in raw.split(',') if h.strip()] if raw else []
        if any(h in LAN_SEEDS for h in parsed):
            excl = verified_exclusive_seeds(env, runner=runner)
            return [h for h in parsed if h not in LAN_SEEDS or h in excl]
        return parsed
    hosts: list[str] = []
    held = held_locks(source)
    excl_seeds: set[str] | None = None
    for tok in held:
        if tok == 'sparks':
            for h in LEGACY_SPARK_HOSTS:
                if h not in hosts:
                    hosts.append(h)
        elif tok in SINGLE_SLOT_SPARK_HOSTS and tok not in hosts:
            hosts.append(tok)
        elif tok in LAN_SEEDS:
            if excl_seeds is None:
                excl_seeds = verified_exclusive_seeds(env, runner=runner)
            if tok in excl_seeds and tok not in hosts:
                hosts.append(tok)
    return hosts


def leased_gpu_devices(env: Mapping[str, str] | None = None) -> list[int] | None:
    """Resolve leased GPU device indices under managed PeerSwarm execution, else None."""
    source = os.environ if env is None else env
    managed = any(
        (key in source and (key in ('PEERSWARM_SPARK_HOSTS', 'PEERSWARM_GPU_DEVICES', 'PEERSWARM_GPU_LOCKS') or bool((source.get(key) or '').strip())))
        for key in ('PEERSWARM_RESOURCE_TICKET', 'PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD',
                    'PEERSWARM_SPARK_HOSTS', 'PEERSWARM_GPU_DEVICES', 'PEERSWARM_GPU_LOCKS')
    )
    if not managed:
        return None
    if 'PEERSWARM_GPU_DEVICES' in source:
        raw = source['PEERSWARM_GPU_DEVICES'].strip()
        return [int(g.strip()) for g in raw.split(',') if g.strip()] if raw else []
    if 'PEERSWARM_GPU_LOCKS' in source:
        raw = source['PEERSWARM_GPU_LOCKS'].strip()
        out: list[int] = []
        for tok in (t.strip() for t in raw.split(',') if t.strip()):
            m = _GPU_LOCK_RE.fullmatch(tok)
            if m is None:
                raise ValueError(f'invalid PEERSWARM_GPU_LOCKS token: {tok!r}')
            idx = int(m.group(1))
            if idx not in out:
                out.append(idx)
        return out
    out = []
    for tok in held_locks(source):
        m = _GPU_LOCK_RE.fullmatch(tok)
        if m is not None:
            idx = int(m.group(1))
            if idx not in out:
                out.append(idx)
    return out


def locks_cover_layout(
    held: Iterable[str],
    *,
    gpus: Iterable[int] = (),
    spark_hosts: Iterable[str] = (),
    spark_count: int | None = None,
    gpu_count: int | None = None,
    extra_locks: Iterable[str] = (),
    exclusive_seeds: Iterable[str] | None = None,
) -> list[str]:
    """Return missing lock/host names not covered by `held`.

    Accepts concrete Spark locks (`ostrich..cassowary`) matching the requested
    Spark hosts as well as legacy `sparks` covering `ostrich,dodo,emu,kiwi`, and
    supports additive counted pool requirements (`spark_count`, `gpu_count`, and
    `sparks:N` / `gpu:N` tokens in `extra_locks`), which require distinct held
    members beyond all explicitly pinned hosts/GPUs.
    Dual-use LAN seeds (`kakapo`/`cassowary`) satisfy serving Spark requirements
    (`spark_hosts` or `spark_count`) ONLY when both `seed` and `seed-gpu` are
    held AND `seed` is in `exclusive_seeds` (authoritatively verified all-slot
    ownership via `sparks:N` or `--exclusive`). Never infers full 4-Spark
    ownership from a partial concrete grant or seed exclusivity from lock names.
    """
    if spark_count is not None:
        if isinstance(spark_count, bool) or not isinstance(spark_count, int) or not 1 <= spark_count <= POOL_LIMITS['sparks']:
            raise ValueError(f'spark_count out of range: {spark_count!r} (must be 1..{POOL_LIMITS["sparks"]})')
    if gpu_count is not None:
        if isinstance(gpu_count, bool) or not isinstance(gpu_count, int) or not 1 <= gpu_count <= POOL_LIMITS['gpu']:
            raise ValueError(f'gpu_count out of range: {gpu_count!r} (must be 1..{POOL_LIMITS["gpu"]})')

    held_set = {str(h).strip().removesuffix('.lock') for h in held if str(h).strip()}
    verified_seeds = {
        str(s).strip().removesuffix('.lock')
        for s in (exclusive_seeds or ())
        if str(s).strip().removesuffix('.lock') in LAN_SEEDS
    }
    held_sparks = (
        (set(LEGACY_SPARK_HOSTS) if 'sparks' in held_set else set())
        | (held_set & set(SINGLE_SLOT_SPARK_HOSTS))
        | {s for s in LAN_SEEDS if s in held_set and f'{s}-gpu' in held_set and s in verified_seeds}
    )
    held_gpus = {tok for tok in held_set if _GPU_LOCK_RE.fullmatch(tok)}
    missing: list[str] = []

    def _add(name: str) -> None:
        if name not in missing:
            missing.append(name)

    explicit_fabric_sparks: set[str] = set()
    for host in spark_hosts:
        h = str(host).strip()
        if not h:
            continue
        if h in FABRIC_SPARK_HOSTS:
            explicit_fabric_sparks.add(h)
        if h in LAN_SEEDS:
            if h not in held_set:
                _add(h)
            if f'{h}-gpu' not in held_set:
                _add(f'{h}-gpu')
            if h in held_set and f'{h}-gpu' in held_set and h not in verified_seeds:
                _add(f'{h}(exclusive)')
            continue
        if h in held_set:
            continue
        # Legacy `sparks` covers the 4-Spark legacy pool and generic non-dedicated
        # Spark hostnames, never dedicated hosts (rhea, moa, kakapo, cassowary).
        if h not in DEDICATED_SPARK_HOSTS and 'sparks' in held_set:
            continue
        _add(h)

    explicit_gpu_locks: set[str] = set()
    for gpu in gpus:
        lock = f'gpu{int(gpu)}'
        explicit_gpu_locks.add(lock)
        if lock not in held_set:
            _add(lock)

    counted_totals: dict[str, int] = {'sparks': 0, 'gpu': 0}
    if spark_count is not None:
        counted_totals['sparks'] += spark_count
    if gpu_count is not None:
        counted_totals['gpu'] += gpu_count

    for lock in extra_locks:
        clean = str(lock).strip().removesuffix('.lock')
        if not clean:
            continue
        spec = parse_pool_spec(clean)
        if spec is not None:
            pool_name, needed = spec
            counted_totals[pool_name] += needed
            continue
        if clean == 'sparks':
            explicit_fabric_sparks.update(LEGACY_SPARK_HOSTS)
        elif clean in FABRIC_SPARK_HOSTS:
            explicit_fabric_sparks.add(clean)
        elif _GPU_LOCK_RE.fullmatch(clean):
            explicit_gpu_locks.add(clean)
        if clean in held_set:
            continue
        if clean == 'sparks' and set(LEGACY_SPARK_HOSTS) <= held_set:
            continue
        if clean in LEGACY_SPARK_HOSTS and 'sparks' in held_set:
            continue
        _add(clean)

    total_sparks = counted_totals['sparks']
    if total_sparks > 0 and len(held_sparks - explicit_fabric_sparks) < total_sparks:
        _add(f'sparks:{total_sparks}')
    total_gpus = counted_totals['gpu']
    if total_gpus > 0 and len(held_gpus - explicit_gpu_locks) < total_gpus:
        _add(f'gpu:{total_gpus}')

    return missing


def require_held_locks(
    required: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    *,
    gpus: Iterable[int] = (),
    spark_hosts: Iterable[str] = (),
    spark_count: int | None = None,
    gpu_count: int | None = None,
) -> dict[str, object]:
    """Verify the enclosing PeerSwarm lease covers all concrete and counted requirements.

    Raises `ValueError` naming every missing lock/pool requirement when uncovered,
    otherwise returns concrete `held`, `spark_hosts`, and `gpu_devices`.
    """
    held = held_locks(env)
    excl_seeds = verified_exclusive_seeds(env)
    missing = locks_cover_layout(
        held,
        gpus=gpus,
        spark_hosts=spark_hosts,
        spark_count=spark_count,
        gpu_count=gpu_count,
        extra_locks=required,
        exclusive_seeds=excl_seeds,
    )
    if missing:
        held_desc = ','.join(held) if held else 'none'
        raise ValueError(
            f'enclosing PeerSwarm lease does not cover required locks '
            f'(missing: {",".join(missing)}; held: {held_desc})'
        )
    return {
        'held': held,
        'spark_hosts': leased_spark_hosts(env) or [],
        'gpu_devices': leased_gpu_devices(env) or [],
    }


def _grant_concrete_locks(grant_data: Mapping[str, object]) -> list[str]:
    if not isinstance(grant_data, Mapping):
        raise ValueError(f'ready-file payload must be a JSON object, got {type(grant_data).__name__}')
    raw_granted = None
    for field in ('granted_locks', 'resources', 'locks'):
        candidate = grant_data.get(field)
        if candidate is not None:
            raw_granted = candidate
            break
    if not isinstance(raw_granted, list) or not all(isinstance(x, str) and x.strip() for x in raw_granted):
        raise ValueError(f'ready-file missing valid granted locks list: {raw_granted!r}')
    granted_locks = [x.strip().removesuffix('.lock') for x in raw_granted]
    if any(':' in tok for tok in granted_locks):
        raise ValueError(f'ready-file granted locks must be concrete, got: {granted_locks!r}')
    return granted_locks


def granted_spark_hosts(
    grant_data: Mapping[str, object],
    *,
    expected_count: int | None = None,
) -> list[str]:
    """Extract concrete granted Spark hostnames strictly from a `--ready-file` grant payload."""
    if expected_count is not None and (isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0):
        raise ValueError(f'invalid expected Spark count: {expected_count!r}')
    concrete = set(_grant_concrete_locks(grant_data))
    env_map = grant_data.get('env') if isinstance(grant_data.get('env'), Mapping) else {}
    pool_grants = grant_data.get('pool_grants') if isinstance(grant_data.get('pool_grants'), Mapping) else {}
    raw_spark_env = env_map.get('PEERSWARM_SPARK_HOSTS')
    raw_claimed: list[str] = []
    if isinstance(raw_spark_env, str):
        raw_tokens = [h.strip() for h in raw_spark_env.split(',') if h.strip()]
        if len(set(raw_tokens)) != len(raw_tokens):
            raise ValueError(f'duplicate Spark hosts in grant payload: {raw_tokens!r}')
        raw_claimed = raw_tokens
    else:
        raw_pool = _extract_pool_members(pool_grants.get('sparks'))
        if len(set(raw_pool)) != len(raw_pool):
            raise ValueError(f'duplicate Spark hosts in grant pool_grants: {raw_pool!r}')
        raw_claimed = raw_pool
    for claimed in raw_claimed:
        if ':' in claimed:
            raise ValueError(f'non-concrete Spark host in grant payload: {claimed!r}')
        if claimed not in concrete and not (claimed in LEGACY_SPARK_HOSTS and 'sparks' in concrete):
            raise ValueError(f'granted Spark host {claimed!r} is not backed by granted locks {sorted(concrete)!r}')
    propagated = extract_grant_env(grant_data, base_env={})
    raw = propagated.get('PEERSWARM_SPARK_HOSTS', '').strip()
    hosts = [h.strip() for h in raw.split(',') if h.strip()] if raw else []
    if len(set(hosts)) != len(hosts):
        raise ValueError(f'duplicate Spark hosts in grant payload: {hosts!r}')
    for host in hosts:
        if ':' in host:
            raise ValueError(f'non-concrete Spark host in grant payload: {host!r}')
        if host not in concrete and not (host in LEGACY_SPARK_HOSTS and 'sparks' in concrete):
            raise ValueError(f'granted Spark host {host!r} is not backed by granted locks {sorted(concrete)!r}')
    if expected_count is not None and len(hosts) != expected_count:
        raise ValueError(f'expected {expected_count} granted Spark host(s), got {len(hosts)} ({hosts!r})')
    return hosts


def granted_gpu_devices(
    grant_data: Mapping[str, object],
    *,
    expected_count: int | None = None,
) -> list[int]:
    """Extract concrete granted GPU device indices strictly from a `--ready-file` grant payload."""
    if expected_count is not None and (isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 0):
        raise ValueError(f'invalid expected GPU count: {expected_count!r}')
    concrete = set(_grant_concrete_locks(grant_data))
    env_map = grant_data.get('env') if isinstance(grant_data.get('env'), Mapping) else {}
    raw_gpu_env = env_map.get('PEERSWARM_GPU_DEVICES')
    if isinstance(raw_gpu_env, str):
        raw_tokens = [t.strip() for t in raw_gpu_env.split(',') if t.strip()]
        if any(not t.isdigit() for t in raw_tokens):
            raise ValueError(f'invalid granted GPU device index in {raw_tokens!r}')
        if len(set(raw_tokens)) != len(raw_tokens):
            raise ValueError(f'duplicate granted GPU device index in {raw_tokens!r}')
    propagated = extract_grant_env(grant_data, base_env={})
    raw = propagated.get('PEERSWARM_GPU_DEVICES', '').strip()
    devices: list[int] = []
    if raw:
        for tok in raw.split(','):
            tok = tok.strip()
            if not tok:
                continue
            if not tok.isdigit():
                raise ValueError(f'invalid granted GPU device index: {tok!r}')
            dev = int(tok)
            if dev in devices:
                raise ValueError(f'duplicate granted GPU device index: {dev}')
            if f'gpu{dev}' not in concrete:
                raise ValueError(f'granted GPU device {dev} is not backed by granted locks {sorted(concrete)!r}')
            devices.append(dev)
    if expected_count is not None and len(devices) != expected_count:
        raise ValueError(f'expected {expected_count} granted GPU device(s), got {len(devices)} ({devices!r})')
    return devices


def _extract_pool_members(pool_entry: object) -> list[str]:
    if isinstance(pool_entry, list):
        return [str(x).strip() for x in pool_entry if str(x).strip()]
    if isinstance(pool_entry, Mapping):
        for key in ('members', 'locks', 'hosts', 'resources'):
            val = pool_entry.get(key)
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
    return []


def extract_grant_env(
    grant_data: Mapping[str, object],
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build propagated PeerSwarm lease env vars strictly from `--ready-file` JSON.

    Supports both v30 (`granted_locks` / `pool_grants` / `locks_held` / `env`)
    and pre-v30 (`resources` / `locks`) ready-file formats without ever
    reconstructing granted members from request arguments.
    """
    if not isinstance(grant_data, Mapping):
        raise ValueError(f'ready-file payload must be a JSON object, got {type(grant_data).__name__}')
    source = os.environ if base_env is None else base_env

    raw_granted = None
    for field in ('granted_locks', 'resources', 'locks'):
        candidate = grant_data.get(field)
        if candidate is not None:
            raw_granted = candidate
            break
    if not isinstance(raw_granted, list) or not all(isinstance(x, str) and x.strip() for x in raw_granted):
        raise ValueError(f'ready-file missing valid granted locks list: {raw_granted!r}')
    granted_locks = [x.strip().removesuffix('.lock') for x in raw_granted]
    if any(':' in tok for tok in granted_locks):
        raise ValueError(f'ready-file granted locks must be concrete, got: {granted_locks!r}')

    env_map = grant_data.get('env') if isinstance(grant_data.get('env'), Mapping) else {}
    pool_grants = grant_data.get('pool_grants') if isinstance(grant_data.get('pool_grants'), Mapping) else {}

    # 0. PEERSWARM_RESOURCE_TICKET
    ticket_val: str | None = None
    for key in ('ticket_seq', 'ticket', 'seq'):
        cand = grant_data.get(key)
        if cand is not None:
            raw_t = str(cand).strip()
            if raw_t.isdigit() and int(raw_t) > 0:
                ticket_val = str(int(raw_t))
                break
    if ticket_val is None:
        raw_env_t = str(env_map.get('PEERSWARM_RESOURCE_TICKET') or source.get('PEERSWARM_RESOURCE_TICKET') or '').strip()
        if raw_env_t.isdigit() and int(raw_env_t) > 0:
            ticket_val = raw_env_t

    # 1. PEERSWARM_LOCKS_HELD / CUTEAFD_HW_LOCKS_HELD
    raw_locks_held = grant_data.get('locks_held')
    if isinstance(raw_locks_held, list) and all(isinstance(x, str) and x.strip() for x in raw_locks_held):
        new_locks = [x.strip().removesuffix('.lock') for x in raw_locks_held]
    elif isinstance(env_map.get('PEERSWARM_LOCKS_HELD'), str) and env_map['PEERSWARM_LOCKS_HELD'].strip():
        new_locks = [t.strip().removesuffix('.lock') for t in env_map['PEERSWARM_LOCKS_HELD'].split(',') if t.strip()]
    else:
        new_locks = list(granted_locks)

    parent_locks = held_locks(source)
    merged_lock_list = list(dict.fromkeys([*parent_locks, *new_locks]))
    merged_locks = ','.join(canonical(merged_lock_list)) if all(t in ORDER for t in merged_lock_list) else ','.join(merged_lock_list)

    # 2. PEERSWARM_SPARK_HOSTS
    # Dual-use LAN seeds (kakapo/cassowary) are only promoted to serving Spark hosts when
    # the grant proves all-slot exclusivity (`slots` covers all capacity slots + `-gpu`
    # companion, or `exclusive: true` + `-gpu` companion). Real `peerswarm` still populates
    # `pool_grants.sparks` and `env.PEERSWARM_SPARK_HOSTS` for 1-slot build holds because
    # kakapo/cassowary are pool members, so filter all sources through `grant_excl_seeds`.
    grant_excl_seeds = _grant_exclusive_seeds(grant_data, set(granted_locks))
    spark_hosts: list[str] = []
    for h in (leased_spark_hosts(source) or ()):
        if h and h not in spark_hosts:
            spark_hosts.append(h)

    if isinstance(env_map.get('PEERSWARM_SPARK_HOSTS'), str):
        for h in env_map['PEERSWARM_SPARK_HOSTS'].split(','):
            h = h.strip()
            if not h or h in spark_hosts:
                continue
            if h in LAN_SEEDS and h not in grant_excl_seeds:
                continue
            spark_hosts.append(h)
    else:
        for h in _extract_pool_members(pool_grants.get('sparks')):
            if h in spark_hosts:
                continue
            if h in LAN_SEEDS and h not in grant_excl_seeds:
                continue
            spark_hosts.append(h)
        combined_locks = [*granted_locks, *new_locks]
        for tok in combined_locks:
            if tok == 'sparks':
                for h in LEGACY_SPARK_HOSTS:
                    if h not in spark_hosts:
                        spark_hosts.append(h)
            elif tok in SINGLE_SLOT_SPARK_HOSTS and tok not in spark_hosts:
                spark_hosts.append(tok)
            elif tok in LAN_SEEDS and tok in grant_excl_seeds and tok not in spark_hosts:
                spark_hosts.append(tok)

    # 3. PEERSWARM_GPU_LOCKS & PEERSWARM_GPU_DEVICES
    gpu_locks: list[str] = []
    gpu_devices: list[str] = []

    def _add_gpu(token: str) -> None:
        t = token.strip()
        if not t:
            return
        m = _GPU_LOCK_RE.fullmatch(t)
        if m is not None:
            lock_name, dev_id = t, m.group(1)
        elif t.isdigit():
            lock_name, dev_id = f'gpu{t}', t
        else:
            return
        if lock_name not in gpu_locks:
            gpu_locks.append(lock_name)
        if dev_id not in gpu_devices:
            gpu_devices.append(dev_id)

    for g in (leased_gpu_devices(source) or ()):
        _add_gpu(str(g))

    if isinstance(env_map.get('PEERSWARM_GPU_LOCKS'), str) or isinstance(env_map.get('PEERSWARM_GPU_DEVICES'), str):
        for tok in str(env_map.get('PEERSWARM_GPU_LOCKS') or '').split(','):
            _add_gpu(tok)
        for tok in str(env_map.get('PEERSWARM_GPU_DEVICES') or '').split(','):
            _add_gpu(tok)
    else:
        gpu_pool = pool_grants.get('gpu')
        for tok in _extract_pool_members(gpu_pool):
            _add_gpu(tok)
        if isinstance(gpu_pool, Mapping) and isinstance(gpu_pool.get('devices'), list):
            for tok in gpu_pool['devices']:
                _add_gpu(str(tok))
        for tok in [*granted_locks, *new_locks]:
            if _GPU_LOCK_RE.fullmatch(tok):
                _add_gpu(tok)

    result = {
        'CUTEAFD_HW_LOCKS_HELD': merged_locks,
        'PEERSWARM_LOCKS_HELD': merged_locks,
        'PEERSWARM_SPARK_HOSTS': ','.join(spark_hosts),
        'PEERSWARM_GPU_DEVICES': ','.join(gpu_devices),
        'PEERSWARM_GPU_LOCKS': ','.join(gpu_locks),
    }
    if ticket_val is not None:
        result['PEERSWARM_RESOURCE_TICKET'] = ticket_val
    return result


def _launch_identity_dir(env: Mapping[str, str] | None = None) -> Path:
    source = os.environ if env is None else env
    explicit = (source.get('CUTEAFD_LAUNCH_IDENTITY_DIR') or '').strip()
    if explicit:
        return Path(explicit)
    import importlib.util
    paths_file = Path(__file__).resolve().parents[1] / 'lib' / 'cuteafd_paths.py'
    spec = importlib.util.spec_from_file_location('_peerswarm_cuteafd_paths', paths_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.cache_root(env=dict(source)) / 'launch-identities'


def managed_lease_identity(env: Mapping[str, str] | None = None) -> dict[str, object] | None:
    """Compute the deterministic managed launch identity (matching release-common.sh).

    Returns None for unmanaged shells. When a persisted launch-identity JSON
    exists for this lease, its `addr`, `probe_url`, `instance`, and
    `expert_port` take precedence.
    """
    source = os.environ if env is None else env
    sparks = leased_spark_hosts(source)
    if sparks is None:
        return None
    gpus = leased_gpu_devices(source) or []
    ticket_raw = (source.get('PEERSWARM_RESOURCE_TICKET') or '').strip()
    if ticket_raw:
        if not re.fullmatch(r'[1-9][0-9]*', ticket_raw):
            raise ValueError(f'invalid PEERSWARM_RESOURCE_TICKET: {ticket_raw!r}')
        ticket = int(ticket_raw)
        lease_key = f't{ticket}'
        instance = f'ps-t{ticket}'
        slot = ticket % 200
    else:
        ticket = None
        sorted_gpus = sorted(set(gpus))
        sorted_sparks = sorted(set(sparks))
        spec = f"g={','.join(map(str, sorted_gpus))};s={','.join(sorted_sparks)}"
        h8 = hashlib.sha256(spec.encode('utf-8')).hexdigest()[:8]
        h_int = int(h8, 16)
        lease_key = f'l-{h8}'
        instance = f'ps-{h8}'
        if sorted_gpus == [0]:
            slot = h_int % 64
        elif sorted_gpus == [1]:
            slot = 64 + (h_int % 64)
        elif len(sorted_gpus) >= 2:
            slot = 128 + (h_int % 32)
        else:
            slot = 160 + (h_int % 40)

    api_port = 18000 + slot
    expert_port = 20000 + slot * 200
    result: dict[str, object] = {
        'lease_key': lease_key,
        'ticket_seq': ticket,
        'instance': instance,
        'addr': f'0.0.0.0:{api_port}',
        'probe_url': f'http://127.0.0.1:{api_port}',
        'api_port': api_port,
        'expert_port': expert_port,
        'spark_hosts': list(sparks),
        'coordinator_gpus': list(gpus),
        'persisted': False,
    }
    ident_path = _launch_identity_dir(source) / f'{lease_key}.json'
    if ident_path.is_file():
        try:
            saved = json.loads(ident_path.read_text(encoding='utf-8'))
            if isinstance(saved, dict) and saved.get('lease_key') == lease_key:
                for k in ('instance', 'addr', 'probe_url', 'expert_port'):
                    if saved.get(k):
                        result[k] = saved[k]
                if isinstance(result.get('addr'), str) and ':' in str(result['addr']):
                    p_str = str(result['addr']).rsplit(':', 1)[-1]
                    if p_str.isdigit():
                        result['api_port'] = int(p_str)
                result['persisted'] = True
        except (OSError, ValueError):
            pass
    return result


def resolve_managed_base_url(
    explicit_url: str | None = None,
    *,
    default: str = 'http://127.0.0.1:8000',
    env: Mapping[str, str] | None = None,
) -> str:
    """Honor an explicit base URL, else managed persisted/derived ADDR, else default."""
    if explicit_url is not None and str(explicit_url).strip():
        return str(explicit_url).strip()
    ident = managed_lease_identity(env)
    if ident is not None:
        return str(ident['probe_url'])
    return default


def check_preflight(command: str, timeout: float = 300.0) -> None:
    if not command:
        return
    try:
        result = subprocess.run(
            ['bash', '-lc', command],
            timeout=max(1.0, float(timeout)),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PreflightFailed(f'preflight timed out after {timeout:.0f}s') from exc
    if result.returncode != 0:
        raise PreflightFailed(f'preflight failed (exit {result.returncode}): {command}')


def exec_argv(
    locks,
    command: list[str],
    *,
    wait: float = 7200.0,
    max_run: float | None = None,
    stop_grace: float = STOP_GRACE_S,
    exclusive: bool = False,
    gate: bool = False,
    preflight: str = '',
    preflight_at_grant: bool = False,
    preflight_timeout: float = 300.0,
    owner: str | None = None,
    nice: int | None = None,
) -> list[str]:
    ordered = canonical(locks)
    argv = [
        peerswarm_bin(),
        '--root', str(repo_root()),
        'resource', 'exec',
        '--locks', ','.join(ordered),
        '--wait', str(max(1, int(wait))),
        '--stop-grace', str(max(1, int(stop_grace))),
    ]
    if exclusive:
        argv.append('--exclusive')
    if gate:
        argv.append('--gate')
    if max_run is not None:
        argv.extend(['--max-run', str(max(1, int(max_run)))])
    if preflight:
        argv.extend(['--preflight', preflight, '--preflight-timeout', str(max(1, int(preflight_timeout)))])
        if preflight_at_grant:
            argv.append('--preflight-at-grant')
    if owner:
        argv.extend(['--owner', owner])
    if nice is not None:
        argv.extend(['--nice', str(nice)])
    argv.append('--')
    argv.extend(command)
    return argv


def is_free(locks) -> bool:
    """Return True iff every named resource (or pool count) is currently free in PeerSwarm."""
    ordered = canonical(locks)
    res = subprocess.run(
        [peerswarm_bin(), '--root', str(repo_root()), '--json', 'resource', 'status'],
        env=_base_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(res.stdout)
    by_name = {entry['name']: entry for entry in data.get('resources', [])}

    def _entry_is_free(entry: Mapping[str, object]) -> bool:
        return (
            entry.get('held_slots', 0) == 0
            and not entry.get('drained', False)
            and entry.get('status') not in ('draining', 'drained')
        )

    pinned_concrete: set[str] = set()
    pool_specs: list[tuple[str, int]] = []
    for name in ordered:
        spec = parse_pool_spec(name)
        if spec is None:
            pinned_concrete.add(name)
            if name in by_name:
                if not _entry_is_free(by_name[name]):
                    return False
            elif name in LEGACY_SPARK_HOSTS and 'sparks' in by_name:
                if not _entry_is_free(by_name['sparks']):
                    return False
            else:
                return False
        else:
            pool_specs.append(spec)

    pools_data = data.get('pools') if isinstance(data.get('pools'), Mapping) else {}
    for pool, needed in pool_specs:
        pool_members = _extract_pool_members(pools_data.get(pool))
        members = tuple(pool_members) if pool_members else (GPU_LOCKS if pool == 'gpu' else FABRIC_SPARK_HOSTS)
        excluded = set(pinned_concrete)
        if 'sparks' in pinned_concrete:
            excluded.update(LEGACY_SPARK_HOSTS)
        free_members = sum(
            1 for m in members
            if m not in excluded and m in by_name and _entry_is_free(by_name[m])
        )
        if free_members < needed:
            return False
    return True


def pick(pool: str, *, prefer: str | None = None, fallback: list[str] | None = None, probe_ssh: bool = False) -> str:
    argv = [peerswarm_bin(), '--root', str(repo_root()), 'resource', 'pick', '--pool', pool]
    if prefer:
        argv.extend(['--prefer', prefer])
    if fallback:
        argv.extend(['--fallback', ','.join(fallback)])
    if probe_ssh:
        argv.append('--probe-ssh')
    res = subprocess.run(argv, env=_base_env(), capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _stop_proc(proc: subprocess.Popen, timeout: float = 15.0) -> None:
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    finally:
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass


@contextlib.contextmanager
def hold(
    locks,
    wait: float = 7200.0,
    owner: str = 'python',
    *,
    preflight: str = '',
    preflight_timeout: float = 300.0,
    preflight_at_grant_only: bool = False,
    max_run: float | None = None,
    cancelled=None,
    exclusive: bool = False,
    gate: bool = False,
):
    """Hold PeerSwarm SQLite resource leases for the duration of a Python `with` block."""
    OVERRAN[0] = False
    ordered = canonical(locks)
    if preflight and not preflight_at_grant_only:
        check_preflight(preflight, preflight_timeout)
    if cancelled is not None and cancelled():
        raise Cancelled('cancelled while waiting for resource lease')

    with tempfile.TemporaryDirectory(prefix='peerswarm-hold-') as td:
        ready = Path(td) / 'granted.json'
        err_path = Path(td) / 'hold.stderr'
        argv = [
            peerswarm_bin(),
            '--root', str(repo_root()),
            'resource', 'hold',
            '--locks', ','.join(ordered),
            '--wait', str(max(1, int(wait))),
            '--owner', str(owner),
            '--ready-file', str(ready),
        ]
        if exclusive:
            argv.append('--exclusive')
        if gate:
            argv.append('--gate')
        if max_run is not None:
            argv.extend(['--max-run', str(max(1, int(max_run)))])

        # Spawn under a mutex on a worker thread (signals only interrupt the main thread
        # in Python): `finally:` acquires the same lock to either cancel spawn before Popen
        # runs or reap the already-spawned child; DEVNULL stdin/stdout and a private
        # stderr file hold zero caller pipe FDs open while preserving error diagnostics.
        spawn_lock = threading.Lock()
        cancel_spawn = False
        spawned: list[subprocess.Popen | None] = [None]
        spawn_error: list[BaseException | None] = [None]
        spawn_done = threading.Event()
        env = _base_env()

        def _spawn() -> None:
            try:
                with spawn_lock:
                    if cancel_spawn:
                        return
                    with err_path.open('wb') as err_file:
                        spawned[0] = subprocess.Popen(
                            argv,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL,
                            stderr=err_file,
                        )
            except BaseException as exc:
                spawn_error[0] = exc
            finally:
                spawn_done.set()

        spawner = threading.Thread(target=_spawn, daemon=True)
        watchdog: threading.Timer | None = None
        grant_data: dict | None = None
        try:
            spawner.start()
            spawn_done.wait()
            if spawn_error[0] is not None:
                raise spawn_error[0]
            proc = spawned[0]
            assert proc is not None
            while not ready.is_file():
                if cancelled is not None and cancelled():
                    _stop_proc(proc, timeout=10.0)
                    raise Cancelled('cancelled while waiting for resource lease')
                ret = proc.poll()
                if ret is not None:
                    if ret == 75:
                        raise TimeoutError(f'timed out after {wait:.0f}s waiting for {",".join(ordered)}')
                    if ret == NESTED_EXIT:
                        raise ValueError(f'nested lock acquisition refused for {",".join(ordered)}')
                    try:
                        detail = err_path.read_text(encoding='utf-8', errors='replace').strip()[-300:]
                    except OSError:
                        detail = ''
                    suffix = f': {detail}' if detail else ''
                    raise RuntimeError(f'peerswarm resource hold failed (exit {ret}){suffix}')
                time.sleep(0.1)

            grant_data = json.loads(ready.read_text())
            propagated = extract_grant_env(grant_data, os.environ)
            prev_env = {key: os.environ.get(key) for key in PROPAGATED_ENV_KEYS}
            os.environ.update(propagated)
            try:
                if preflight:
                    check_preflight(preflight, preflight_timeout)

                if max_run is not None:
                    def _on_overrun():
                        OVERRAN[0] = True
                        os.kill(os.getpid(), signal.SIGTERM)

                    watchdog = threading.Timer(float(max_run), _on_overrun)
                    watchdog.daemon = True
                    watchdog.start()

                yield grant_data
            finally:
                for key, prev_val in prev_env.items():
                    if prev_val is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = prev_val
        finally:
            with spawn_lock:
                cancel_spawn = True
                proc_to_stop = spawned[0]
            if watchdog is not None:
                watchdog.cancel()
            if proc_to_stop is not None:
                _stop_proc(proc_to_stop, timeout=15.0)


if __name__ == '__main__':
    import sys
    if len(sys.argv) >= 2 and sys.argv[1] == 'resolve-base-url':
        explicit = sys.argv[2] if len(sys.argv) >= 3 else None
        print(resolve_managed_base_url(explicit))
        raise SystemExit(0)
    raise SystemExit('usage: peerswarm_resource.py resolve-base-url [EXPLICIT_URL]')
