#!/usr/bin/env python3
"""Self-contained per-host GC probe/apply agent for scripts/dev/cache-gc.

Runs either directly in-process on the coordinator host (raptor) or remotely over
``ssh -T -o BatchMode=yes ... -- <host> python3 -c ...`` using only the Python
standard library so remote hosts need no synchronized CuteAFD checkout.

Fail-closed guarantees:
- Read-only in ``mode == "plan"``: zero Docker mutations, zero filesystem writes.
- Never removes live serving containers (non-WIP ``cuteafd-coordinator-*`` /
  ``cuteafd-spark-expert-*``) or any WIP container with non-idle ``docker top``
  processes or active GPU compute PIDs.
- Never removes ``placement-inputs/current`` or ``v4-placement-inputs/current``
  symlink targets (resolved via ``realpath`` on this host), ``by-key/*`` targets,
  ``rollout-backups/``, ``kache/``, shared stores, or active ``evidence-pins.json``
  entries (both coordinator pins and host-local pins).
- ``pmul399-*`` is NOT blanket-excluded: it is protected through standard active
  ``evidence-pins.json`` entries, active PeerSwarm jobs/leases, current/in-flight
  SparkInfer revision or ``pmul_aot_inputs`` sha256 references, and the grace
  window, so expired unreferenced packets can be reclaimed cleanly.
- In ``mode == "apply"``, removes verified-idle WIP containers first, then
  re-queries Docker mounts and re-validates pins, flocks, mtime, and inodes
  via ``O_DIRECTORY | O_NOFOLLOW`` descriptors before every filesystem removal.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import datetime as dt
import errno
import fcntl
import functools
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import time

REMOTE_CACHE_REL = 'Developer/cuteafd/peerswarm.state/caches'

WIP_CONTAINER_RE = re.compile(
    r'^cuteafd-(coordinator|spark-expert)-wip(?:-([A-Za-z0-9][A-Za-z0-9._-]*))?$'
)
SERVING_CONTAINER_RE = re.compile(r'^cuteafd-(coordinator|spark-expert)-')
WIP_HELPER_RE = re.compile(r'^kache-helper-[A-Za-z0-9][A-Za-z0-9._-]*$')
SLEEP_INF_RE = re.compile(r'^(?:/(?:usr/)?bin/)?sleep\s+(?:infinity|inf)$')
INIT_SHIM_COMMS = frozenset({'docker-init', 'tini', 'dumb-init'})

SHARED_CACHE_STORES = frozenset({
    'kache',
    'kache-helper',
    'sccache',
    'jit',
    'cargo-home',
    'cargo-home-x86_64',
    'builds',
    'worktrees',
    'tools',
    'wip-run',
    'wip-slots',
    'git-mirrors',
    'gate-venv',
    'export-cache',
    'export-workers',
    'native-store',
    'ocr-runs',
    'run-config',
    'targets',
    'cargo-targets',
    'cargo-target',
    'tests',
    'tmp',
    'hwq',
    'bench',
    'fidelity',
    'fidelity-publications',
    'console',
    'instances',
    'placement-inputs',
    'v4-placement-inputs',
    'rollout-backups',
})

PROTECTED_BUILD_STORES = frozenset({
    'compiler-cache',
    'codex-runs',
    'placement-inputs',
    'v4-placement-inputs',
    'wip',
    'wip-dev-image',
    'dev-cache-fallback',
    'long-context-bank',
    'release-inventory',
    'dev-targets',
    'cache',
    'rollout-backups',
})

HARD_PROTECTED_NAMES = frozenset({'rollout-backups', 'kache'})
PLACEMENT_STORES = ('placement-inputs', 'v4-placement-inputs')
PLACEMENT_LINK_DIRS = ('', 'by-key')
TARGET_CONTAINERS = ('targets', 'cargo-targets', 'cargo-target')
LAYOUT_CHILDREN = ('bin', 'lib', 'share')

CPU_GATE_TASK_LOCK = '.cpu-gate.lock'
CPU_GATE_SCRATCH = ('tmp', 'target-cpu-gate', 'target-cpu-gate-*')
CPU_GATE_PRIMARY_TARGETS = frozenset((
    'target-cpu-gate-kache',
    'target-cpu-gate-plain',
    'target-cpu-gate-release-kache',
    'target-cpu-gate-release-plain',
))
CPU_GATE_SCRATCH_KNOWN = (
    'tmp',
    'target-cpu-gate',
    'target-cpu-gate-release',
    'target-cpu-gate-kache',
    'target-cpu-gate-plain',
    'target-cpu-gate-release-kache',
    'target-cpu-gate-release-plain',
)

PINS_FILE = 'evidence-pins.json'
PIN_TOP_DIRS = frozenset({'builds', 'wip-run'})
PIN_REQUIRED_KEYS = frozenset({'path', 'owner', 'expires', 'reason'})
PIN_DATE_RE = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', re.ASCII)
PIN_GLOB_CHARS = frozenset('*?[]')
PIN_MAX_FILE_BYTES = 1024 * 1024
PIN_MAX_TTL_DAYS = 90
PIN_WARN_DAYS = 7
PIN_GRACE_DAYS = 7

RECORDED_JSON_MAX_BYTES = 64 << 20
RECORDED_JSON_MAX_DEPTH = 4

_O_PATH = getattr(os, 'O_PATH', 0)
_O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
_ROOT_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC
_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
_PATH_DIR_OPEN_FLAGS = (_O_PATH or os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
_LOCK_OPEN_FLAGS = os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC
_LOCK_OPEN_RDONLY_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC
_LOCK_CREATE_FLAGS = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC


class PinError(ValueError):
    """Raised when evidence-pins.json exists but cannot be safely validated."""


class _ReusedDuringDelete(Exception):
    """Raised when a concurrent cpu-gate re-entered a task dir right before final rmdir."""


@dataclass(frozen=True)
class PinEntry:
    rel: str
    protected_paths: tuple[Path, ...]
    owner: str
    expires: str
    status: str
    protection_ends_utc: str
    reason: str
    source: str  # 'host' or 'coordinator'


@dataclass
class ContainerInfo:
    container_id: str
    name: str
    status: str
    running: bool
    paused: bool
    restarting: bool
    created_ts: float
    started_ts: float
    finished_ts: float
    cmd: list[str]
    entrypoint: list[str]
    env: dict[str, str]
    mounts: list[tuple[Path, str]]  # (resolved_source, destination)
    wip_mount: Path | None
    is_wip: bool
    wip_role: str = ''
    wip_instance: str = ''
    is_serving: bool = False


@dataclass
class FsCandidate:
    path: Path
    rel: str
    kind: str
    newest: float = 0.0
    allocated: int = 0
    inodes: set[int] = field(default_factory=set)
    reasons: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)


@functools.lru_cache(maxsize=65536)
def _real(path: Path | str) -> Path:
    return Path(os.path.realpath(path))


def _inside(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _related(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _same_inode(a: os.stat_result, b: os.stat_result) -> bool:
    return a.st_dev == b.st_dev and a.st_ino == b.st_ino


def _lstat_mode(path: Path) -> int | None:
    try:
        return os.lstat(path).st_mode
    except OSError:
        return None


def _is_real_dir(path: Path) -> bool:
    mode = _lstat_mode(path)
    return mode is not None and stat.S_ISDIR(mode)


def _parse_utc(raw: str | None) -> dt.datetime:
    if not raw:
        return dt.datetime.now(dt.timezone.utc)
    normalized = raw.strip()
    if normalized.endswith('Z'):
        normalized = normalized[:-1] + '+00:00'
    parsed = dt.datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _parse_docker_ts(raw: str | None) -> float:
    if not raw or not isinstance(raw, str):
        return 0.0
    text = raw.strip()
    if not text or text.startswith('0001-01-01'):
        return 0.0
    # Python < 3.11 or strict isoformat rejects >6 fractional digits.
    text = re.sub(r'\.(\d{6})\d+', r'.\1', text)
    if text.endswith('Z'):
        text = text[:-1] + '+00:00'
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    if parsed.year <= 1970:
        return 0.0
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.timestamp()


def _mentions_token(text: str, token: str) -> bool:
    """True when text contains token as a path or identifier boundary match."""
    if not text or not token:
        return False
    boundary = set('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.-')
    start = 0
    tlen = len(token)
    while True:
        idx = text.find(token, start)
        if idx < 0:
            return False
        before_ok = (idx == 0) or (text[idx - 1] not in boundary)
        after_idx = idx + tlen
        after_ok = (after_idx >= len(text)) or (text[after_idx] not in boundary)
        if before_ok and after_ok:
            return True
        start = idx + 1


def _mentions_path(text: str, path_str: str) -> bool:
    """True when text names path_str itself or a child beneath it (not a prefix sibling)."""
    if not text or not path_str:
        return False
    start = 0
    plen = len(path_str)
    while True:
        idx = text.find(path_str, start)
        if idx < 0:
            return False
        before_ok = (idx == 0) or (text[idx - 1] in ' \t\r\n"\'=,:;()[]{}')
        after_idx = idx + plen
        after_ch = text[after_idx] if after_idx < len(text) else ''
        after_ok = (not after_ch) or (after_ch in '/ \t\r\n"\'=,:;()[]{}')
        if before_ok and after_ok:
            return True
        start = idx + 1


def _has_hard_protected_component(rel_parts: tuple[str, ...]) -> bool:
    if any(part in HARD_PROTECTED_NAMES for part in rel_parts):
        return True
    if not rel_parts:
        return True
    if rel_parts[0] == 'kache' or rel_parts[0] == 'kache-helper':
        return True
    if rel_parts[0] == 'builds' and len(rel_parts) == 2 and rel_parts[1] in PROTECTED_BUILD_STORES:
        return True
    if len(rel_parts) == 1 and rel_parts[0] in SHARED_CACHE_STORES:
        return True
    return False


# ------------------------- Evidence Pin Loading -------------------------


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PinError(f'duplicate JSON key {key!r} in {PINS_FILE}')
        result[key] = value
    return result


def _validate_pin_text(value, field_name: str, index: int) -> str:
    if not isinstance(value, str):
        raise PinError(f'pins[{index}].{field_name} must be a string')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError as error:
        raise PinError(f'pins[{index}].{field_name} contains invalid UTF-8 surrogate characters') from error
    cleaned = value.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise PinError(f'pins[{index}].{field_name} must be a non-empty single-line string')
    return cleaned


def _validate_pin_path_syntax(raw_path, index: int) -> tuple[PurePosixPath, str]:
    if not isinstance(raw_path, str):
        raise PinError(f'pins[{index}].path must be a string')
    try:
        raw_path.encode('utf-8')
    except UnicodeEncodeError as error:
        raise PinError(f'pins[{index}].path contains invalid UTF-8 surrogate characters') from error
    if not raw_path or raw_path != raw_path.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise PinError(f'pins[{index}].path must be a clean relative path')
    if raw_path.startswith('/') or '\\' in raw_path:
        raise PinError(f'pins[{index}].path must be a relative POSIX path under builds/ or wip-run/: {raw_path!r}')
    if any(ch in PIN_GLOB_CHARS for ch in raw_path):
        raise PinError(f'pins[{index}].path must not contain wildcard characters: {raw_path!r}')
    raw_parts = raw_path.split('/')
    if any(part in ('', '.', '..') for part in raw_parts):
        raise PinError(f'pins[{index}].path contains empty or traversal segments: {raw_path!r}')
    posix = PurePosixPath(*raw_parts)
    if len(posix.parts) < 2 or posix.parts[0] not in PIN_TOP_DIRS:
        raise PinError(f'pins[{index}].path must target an entry inside builds/ or wip-run/: {raw_path!r}')
    return posix, '/'.join(posix.parts)


def _resolve_pin_paths(root: Path, posix: PurePosixPath, raw_path: str, index: int) -> tuple[Path, ...]:
    top = posix.parts[0]
    try:
        real_root = _real(root)
        real_top = _real(real_root / top)
    except OSError as error:
        raise PinError(f'pins[{index}].path cannot resolve cache root: {error}') from error
    if not _inside(real_top, real_root) or real_top == real_root:
        raise PinError(f'pins[{index}].path base directory {top}/ escapes cache root')
    written = real_top.joinpath(*posix.parts[1:])
    protected: list[Path] = [written]
    cur = real_top
    for offset, part in enumerate(posix.parts[1:], start=1):
        cur = cur / part
        try:
            resolved_cur = _real(cur)
        except OSError as error:
            raise PinError(f'pins[{index}].path cannot resolve {raw_path!r}: {error}') from error
        if not _inside(resolved_cur, real_top) or resolved_cur == real_top:
            raise PinError(f'pins[{index}].path escapes {top}/ via symlink: {raw_path!r}')
        try:
            is_link = cur.is_symlink()
        except OSError as error:
            raise PinError(f'pins[{index}].path cannot stat {raw_path!r}: {error}') from error
        if is_link:
            tail = posix.parts[offset + 1:]
            via_target = resolved_cur.joinpath(*tail) if tail else resolved_cur
            if via_target not in protected:
                protected.append(via_target)
    try:
        resolved = _real(cur)
    except OSError as error:
        raise PinError(f'pins[{index}].path cannot resolve {raw_path!r}: {error}') from error
    if not _inside(resolved, real_top) or resolved == real_top:
        raise PinError(f'pins[{index}].path resolves outside {top}/: {raw_path!r}')
    if resolved not in protected:
        protected.append(resolved)
    return tuple(protected)


def _read_host_pin_bytes(root: Path) -> bytes | None:
    pins_path = root / PINS_FILE
    try:
        os.lstat(pins_path)
    except FileNotFoundError:
        return None
    except OSError as error:
        raise PinError(f'cannot stat {PINS_FILE}: {error}') from error
    try:
        real_root = _real(root)
        resolved_manifest = _real(pins_path)
    except OSError as error:
        raise PinError(f'cannot resolve {PINS_FILE}: {error}') from error
    if not _inside(resolved_manifest, real_root) or resolved_manifest == real_root:
        raise PinError(f'{PINS_FILE} symlink escapes cache root')
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC
    try:
        fd = os.open(resolved_manifest, flags)
    except OSError as error:
        raise PinError(f'cannot open {PINS_FILE}: {error}') from error
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise PinError(f'{PINS_FILE} must be a regular file')
        if info.st_size > PIN_MAX_FILE_BYTES:
            raise PinError(f'{PINS_FILE} exceeds maximum size of {PIN_MAX_FILE_BYTES} bytes')
        with os.fdopen(fd, 'rb', closefd=False) as stream:
            raw_bytes = stream.read(PIN_MAX_FILE_BYTES + 1)
    except PinError:
        raise
    except OSError as error:
        raise PinError(f'cannot read {PINS_FILE}: {error}') from error
    finally:
        os.close(fd)
    if len(raw_bytes) > PIN_MAX_FILE_BYTES:
        raise PinError(f'{PINS_FILE} exceeds maximum size of {PIN_MAX_FILE_BYTES} bytes')
    return raw_bytes


def load_host_pins(root: Path, now_dt: dt.datetime, coordinator_pins: list[dict]) -> list[PinEntry]:
    """Load and merge host-local evidence-pins.json with coordinator active pins."""
    today_utc = now_dt.date()
    merged: list[PinEntry] = []

    if root.is_dir():
        raw_bytes = _read_host_pin_bytes(root)
        if raw_bytes is not None:
            try:
                data = json.loads(raw_bytes.decode('utf-8'), object_pairs_hook=_reject_duplicate_json_keys)
            except PinError:
                raise
            except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as error:
                raise PinError(f'cannot parse {PINS_FILE}: {error}') from error
            if not isinstance(data, dict):
                raise PinError(f'{PINS_FILE} root must be a JSON object')
            if set(data.keys()) != {'schema', 'pins'}:
                raise PinError(f'{PINS_FILE} must contain exactly keys "schema" and "pins"')
            if type(data['schema']) is not int or data['schema'] != 1:
                raise PinError(f'{PINS_FILE} unsupported schema: {data["schema"]!r}')
            entries = data['pins']
            if not isinstance(entries, list):
                raise PinError(f'{PINS_FILE} "pins" must be a JSON array')
            max_expires = today_utc + dt.timedelta(days=PIN_MAX_TTL_DAYS)
            for index, entry in enumerate(entries):
                if not isinstance(entry, dict) or set(entry.keys()) != PIN_REQUIRED_KEYS:
                    raise PinError(f'pins[{index}] keys mismatch')
                raw_expires = entry['expires']
                if not isinstance(raw_expires, str) or not PIN_DATE_RE.fullmatch(raw_expires):
                    raise PinError(f'pins[{index}].expires must be YYYY-MM-DD: {raw_expires!r}')
                try:
                    expires = dt.date.fromisoformat(raw_expires)
                except ValueError as error:
                    raise PinError(f'pins[{index}].expires invalid date: {raw_expires!r}') from error
                if expires > max_expires:
                    raise PinError(f'pins[{index}].expires exceeds max TTL {PIN_MAX_TTL_DAYS}d: {raw_expires!r}')
                grace_last = expires + dt.timedelta(days=PIN_GRACE_DAYS)
                end_day = grace_last + dt.timedelta(days=1)
                protection_ends_utc = f'{end_day.isoformat()}T00:00:00Z'
                days_until = (expires - today_utc).days
                if days_until > PIN_WARN_DAYS - 1:
                    status = 'active'
                elif days_until >= 0:
                    status = 'expiring_soon'
                elif today_utc <= grace_last:
                    status = 'grace'
                else:
                    status = 'expired'
                owner = _validate_pin_text(entry['owner'], 'owner', index)
                reason = _validate_pin_text(entry['reason'], 'reason', index)
                posix, rel = _validate_pin_path_syntax(entry['path'], index)
                if status == 'expired':
                    continue
                protected = _resolve_pin_paths(root, posix, entry['path'], index)
                merged.append(PinEntry(
                    rel=rel,
                    protected_paths=protected,
                    owner=owner,
                    expires=raw_expires,
                    status=status,
                    protection_ends_utc=protection_ends_utc,
                    reason=reason,
                    source='host',
                ))

    # Propagate active coordinator pins to this host's cache root.
    seen_rels = {p.rel for p in merged}
    for idx, cp in enumerate(coordinator_pins):
        rel = cp.get('rel', '')
        if not rel or rel in seen_rels:
            continue
        posix, norm_rel = _validate_pin_path_syntax(rel, idx)
        if root.is_dir():
            protected = _resolve_pin_paths(root, posix, rel, idx)
        else:
            protected = (root.joinpath(*posix.parts),)
        merged.append(PinEntry(
            rel=norm_rel,
            protected_paths=protected,
            owner=str(cp.get('owner', 'coordinator')),
            expires=str(cp.get('expires', '')),
            status=str(cp.get('status', 'active')),
            protection_ends_utc=str(cp.get('protection_ends_utc', '')),
            reason=str(cp.get('reason', '')),
            source='coordinator',
        ))
        seen_rels.add(norm_rel)

    return merged


def _pin_reason_for_path(path: Path, pins: list[PinEntry]) -> str:
    lexical = _real(path.parent) / path.name if path.parent.exists() else path
    target = _real(path) if path.exists() else path
    for pin in pins:
        if any(_related(target, prot) or _related(lexical, prot) for prot in pin.protected_paths):
            state = 'grace' if pin.status == 'grace' else 'active'
            return (
                f'evidence_pin ({pin.source}): pinned by {pin.owner} until {pin.expires} '
                f'({state}, protected until {pin.protection_ends_utc}): {pin.reason}'
            )
    return ''


def _pin_reason_for_rel(rel: str, pins: list[PinEntry]) -> str:
    norm = rel.strip('/')
    for pin in pins:
        if pin.rel == norm or pin.rel.startswith(norm + '/') or norm.startswith(pin.rel + '/'):
            state = 'grace' if pin.status == 'grace' else 'active'
            return (
                f'evidence_pin ({pin.source}): pinned by {pin.owner} until {pin.expires} '
                f'({state}, protected until {pin.protection_ends_utc}): {pin.reason}'
            )
    return ''


# ------------------------- Process, Lock, GPU, Docker Probes -------------------------


def _path_tokens(text: str):
    for token in text.replace('\0', ' ').split():
        for piece in token.replace('=', ':').split(':'):
            if piece.startswith('/'):
                yield piece


def _process_paths(root: Path, *, ignore_self_pid: bool = True) -> tuple[dict[Path, set[int]], int]:
    """Map resolved paths under root -> set of PIDs referencing each path, plus partial count."""
    if not root.exists():
        return {}, 0
    real_root = _real(root)
    found: dict[Path, set[int]] = {}
    partial = 0
    my_pid = os.getpid()

    def keep(text: str, pid: int):
        text = text.removesuffix(' (deleted)')
        if text.startswith('/'):
            p = Path(os.path.normpath(text))
            if _inside(p, real_root) or _inside(_real(p), real_root):
                found.setdefault(_real(p), set()).add(pid)

    proc_dir = Path('/proc')
    if not proc_dir.is_dir():
        return {}, 0
    for proc in proc_dir.iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if ignore_self_pid and pid == my_pid:
            continue
        try:
            for token in _path_tokens((proc / 'cmdline').read_bytes().decode(errors='replace')):
                keep(token, pid)
        except OSError:
            continue
        readable = True
        for link in ('cwd', 'root', 'exe'):
            try:
                keep(os.readlink(proc / link), pid)
            except OSError:
                readable = False
        try:
            with os.scandir(proc / 'fd') as fds:
                for fd_entry in fds:
                    try:
                        keep(os.readlink(fd_entry.path), pid)
                    except OSError:
                        pass
        except OSError:
            readable = False
        for name, parser in (
            ('maps', lambda t: (l.split(None, 5)[5] for l in t.splitlines() if len(l.split(None, 5)) == 6)),
            ('environ', _path_tokens),
        ):
            try:
                for token in parser((proc / name).read_bytes().decode(errors='replace')):
                    keep(token, pid)
            except OSError:
                readable = False
        if not readable:
            try:
                if proc.stat().st_uid == os.getuid():
                    partial += 1
            except OSError:
                pass
    return found, partial


def _find_busy_path(target: Path, busy_map: dict[Path, set[int]], *, ignore_pids: set[int] | None = None) -> Path | None:
    """Return first busy path inside target referenced by any PID not in ignore_pids."""
    ignored = ignore_pids or set()
    for bpath, pids in busy_map.items():
        if _inside(bpath, target) and (pids - ignored):
            return bpath
    return None


def _held_lock_inodes() -> set[int]:
    inodes: set[int] = set()
    try:
        text = Path('/proc/locks').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return inodes
    for line in text.splitlines():
        for value in line.split():
            if value.count(':') == 2:
                try:
                    inodes.add(int(value.rsplit(':', 1)[1]))
                except ValueError:
                    pass
                break
    return inodes


def _gpu_compute_pids(nvidia_smi_bin: str = 'nvidia-smi') -> set[int]:
    if not shutil.which(nvidia_smi_bin):
        return set()
    try:
        res = subprocess.run(
            [nvidia_smi_bin, '--query-compute-apps=pid', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if res.returncode != 0:
        return set()
    pids: set[int] = set()
    for line in res.stdout.splitlines():
        token = line.strip().split(',', 1)[0].strip()
        if token.isdigit():
            pids.add(int(token))
    return pids


def _inspect_containers(docker_bin: str = 'docker') -> tuple[bool, list[ContainerInfo] | None, str]:
    """Return (docker_present, containers_or_None, error_msg). Fails closed if docker errors."""
    if not shutil.which(docker_bin):
        return False, [], ''
    try:
        listed = subprocess.run(
            [docker_bin, 'ps', '-a', '-q', '--no-trunc'],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return True, None, f'docker ps failed: {error}'
    if listed.returncode != 0:
        return True, None, f'docker ps exited {listed.returncode}: {listed.stderr.strip()}'
    ids = listed.stdout.split()
    if not ids:
        return True, [], ''
    try:
        inspected = subprocess.run(
            [docker_bin, 'inspect', *ids],
            capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return True, None, f'docker inspect failed: {error}'
    if inspected.returncode != 0:
        return True, None, f'docker inspect exited {inspected.returncode}: {inspected.stderr.strip()}'
    try:
        raw_list = json.loads(inspected.stdout)
    except ValueError as error:
        return True, None, f'docker inspect returned invalid JSON: {error}'
    if not isinstance(raw_list, list):
        return True, None, 'docker inspect did not return a JSON array'

    containers: list[ContainerInfo] = []
    for item in raw_list:
        if not isinstance(item, dict):
            return True, None, 'docker inspect item is not a JSON object'
        cid = str(item.get('Id', '')).strip()
        name = str(item.get('Name', '')).lstrip('/')
        state = item.get('State') or {}
        config = item.get('Config') or {}
        running = bool(state.get('Running', False))
        paused = bool(state.get('Paused', False))
        restarting = bool(state.get('Restarting', False))
        status_str = str(state.get('Status', 'running' if running else 'exited'))
        created_ts = _parse_docker_ts(item.get('Created'))
        started_ts = _parse_docker_ts(state.get('StartedAt'))
        finished_ts = _parse_docker_ts(state.get('FinishedAt'))
        raw_cmd = config.get('Cmd')
        cmd = [str(x) for x in raw_cmd] if isinstance(raw_cmd, list) else []
        raw_ep = config.get('Entrypoint')
        entrypoint = [str(x) for x in raw_ep] if isinstance(raw_ep, list) else []
        env_map: dict[str, str] = {}
        for entry in (config.get('Env') or []):
            if isinstance(entry, str) and '=' in entry:
                k, v = entry.split('=', 1)
                env_map[k] = v
        mounts: list[tuple[Path, str]] = []
        wip_mount: Path | None = None
        for m in (item.get('Mounts') or []):
            if not isinstance(m, dict):
                continue
            src = str(m.get('Source', ''))
            dst = str(m.get('Destination', ''))
            if src.startswith('/'):
                real_src = _real(src)
                mounts.append((real_src, dst))
                if dst == '/wip':
                    wip_mount = real_src

        wip_match = WIP_CONTAINER_RE.match(name)
        is_wip = wip_match is not None
        wip_role = wip_match.group(1) if wip_match else ''
        wip_instance = ''
        if wip_match:
            wip_instance = wip_match.group(2) or env_map.get('WIP_INSTANCE', '')
        is_serving = (not is_wip) and (SERVING_CONTAINER_RE.match(name) is not None)
        containers.append(ContainerInfo(
            container_id=cid,
            name=name,
            status=status_str,
            running=running,
            paused=paused,
            restarting=restarting,
            created_ts=created_ts,
            started_ts=started_ts,
            finished_ts=finished_ts,
            cmd=cmd,
            entrypoint=entrypoint,
            env=env_map,
            mounts=mounts,
            wip_mount=wip_mount,
            is_wip=is_wip,
            wip_role=wip_role,
            wip_instance=wip_instance,
            is_serving=is_serving,
        ))
    return True, containers, ''


def _is_idle_top_process(comm: str, args: str) -> bool:
    """True only for sleep infinity/inf or init shims hosting cuteafd-entrypoint/sleep infinity/inf."""
    c = comm.strip()
    a = args.strip()
    if c == 'sleep' and SLEEP_INF_RE.fullmatch(a):
        return True
    if c in INIT_SHIM_COMMS:
        # Allow bare init shim, or init shim invoking (optional cuteafd-entrypoint) sleep infinity/inf.
        if re.fullmatch(
            r'(?:/[^\s]*/)?(?:docker-init|tini|dumb-init)'
            r'(?:\s+--\s+(?:/usr/local/bin/cuteafd-entrypoint\s+)?(?:/(?:usr/)?bin/)?sleep\s+(?:infinity|inf))?',
            a,
        ):
            return True
    return False


def _check_docker_top(container_id: str, gpu_pids: set[int], docker_bin: str = 'docker') -> tuple[bool, str, set[int]]:
    """Verify running container has ONLY idle sleep-infinity/init processes and 0 GPU compute PIDs.

    Returns (is_idle, reason_if_not_idle, observed_pids). Fails closed on any error or empty output.
    """
    try:
        res = subprocess.run(
            [docker_bin, 'top', container_id, '-eo', 'pid,ppid,comm,args'],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return False, f'docker_top_failed: {error}', set()
    if res.returncode != 0:
        return False, f'docker_top_failed (exit {res.returncode}): {res.stderr.strip()}', set()
    lines = [line for line in res.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        return False, 'docker_top_empty', set()
    active_procs: list[str] = []
    gpu_hits: list[int] = []
    seen_pids: set[int] = set()
    for row in lines[1:]:
        parts = row.split(None, 3)
        if len(parts) < 3:
            return False, f'docker_top_unparseable_row: {row!r}', seen_pids
        pid_str, _ppid, comm = parts[0], parts[1], parts[2]
        args = parts[3] if len(parts) == 4 else comm
        if pid_str.isdigit():
            pid_int = int(pid_str)
            seen_pids.add(pid_int)
            if pid_int in gpu_pids:
                gpu_hits.append(pid_int)
        if not _is_idle_top_process(comm, args):
            active_procs.append(f'{pid_str}:{comm}({args[:60]})')
    if gpu_hits:
        return False, f'active_gpu_process: pids={gpu_hits}', seen_pids
    if active_procs:
        return False, f'active_container_processes: {", ".join(active_procs[:5])}', seen_pids
    return True, '', seen_pids


# ------------------------- Active Refs & Tree Scanning -------------------------


def _active_ref_reasons(
    active_refs: list[dict],
    *,
    full_path: str = '',
    rel_path: str = '',
    tokens: tuple[str, ...] = (),
) -> list[str]:
    reasons: list[str] = []
    for ref in active_refs:
        label = ref.get('label', 'active_peerswarm_ref')
        hit = False
        if full_path:
            for ref_path in ref.get('paths', ()):
                if not ref_path:
                    continue
                p_cand = Path(full_path)
                p_ref = Path(ref_path)
                if p_ref == p_cand or p_ref.is_relative_to(p_cand):
                    hit = True
                    break
        text = ref.get('text', '')
        ref_tokens = ref.get('tokens', ())
        if not hit and full_path and _mentions_path(text, full_path):
            hit = True
        if not hit and rel_path and _mentions_path(text, rel_path):
            hit = True
        if not hit:
            for tok in tokens:
                if not tok:
                    continue
                if tok in ref_tokens or _mentions_token(text, tok):
                    hit = True
                    break
        if hit:
            reason = f'referenced_by_{label}'
            if reason not in reasons:
                reasons.append(reason)
    return reasons


def _scan_tree(path: Path, cutoff: float, *, stop_early: bool = True) -> tuple[float, int, set[int], str]:
    """Return (newest_mtime, allocated_bytes, inodes, error_reason) without following symlinks."""
    me = os.getuid()
    newest = 0.0
    allocated = 0
    inodes: set[int] = set()
    seen: set[tuple[int, int]] = set()
    root_str = str(path)
    try:
        root_info = os.lstat(root_str)
    except FileNotFoundError:
        return newest, allocated, inodes, ''
    except OSError as error:
        return newest, allocated, inodes, f'unreadable: {root_str} ({error})'
    newest = root_info.st_mtime
    inodes.add(root_info.st_ino)
    seen.add((root_info.st_dev, root_info.st_ino))
    allocated += root_info.st_blocks * 512
    if stop_early and newest >= cutoff:
        return newest, allocated, inodes, ''
    if not stat.S_ISDIR(root_info.st_mode):
        return newest, allocated, inodes, ''
    if root_info.st_uid != me and not os.access(root_str, os.W_OK | os.X_OK):
        return newest, allocated, inodes, f'foreign_unwritable: uid={root_info.st_uid} {root_str}'

    stack = [root_str]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        return newest, allocated, inodes, f'unreadable: {entry.path} ({error})'
                    mtime = info.st_mtime
                    if mtime > newest:
                        newest = mtime
                    ino = info.st_ino
                    inodes.add(ino)
                    key = (info.st_dev, ino)
                    if key not in seen:
                        seen.add(key)
                        allocated += info.st_blocks * 512
                    if stop_early and newest >= cutoff:
                        return newest, allocated, inodes, ''
                    if stat.S_ISDIR(info.st_mode):
                        if info.st_uid != me and not os.access(entry.path, os.W_OK | os.X_OK):
                            return newest, allocated, inodes, f'foreign_unwritable: uid={info.st_uid} {entry.path}'
                        stack.append(entry.path)
        except FileNotFoundError:
            continue
        except OSError as error:
            return newest, allocated, inodes, f'unreadable: {error.filename or cur}'
    return newest, allocated, inodes, ''


def _is_cpu_gate_scratch(name: str) -> bool:
    return any(
        name.startswith(pattern[:-1]) if pattern.endswith('*') else name == pattern
        for pattern in CPU_GATE_SCRATCH
    )


def _is_cpu_gate_target(name: str) -> bool:
    return name == 'target-cpu-gate' or name.startswith('target-cpu-gate-')


def _is_cpu_gate_side_lock(name: str) -> bool:
    if name == '.tmp.lock':
        return True
    if not name.startswith('.') or not name.endswith('.lock'):
        return False
    return _is_cpu_gate_target(name[1:-len('.lock')])


def _is_run_scratch_lock(name: str) -> bool:
    return name.startswith('.run-') and name.endswith('.lock')


def _open_existing_lock_at(parent_fd: int, lock_name: str) -> int:
    try:
        return os.open(lock_name, _LOCK_OPEN_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EROFS):
            return os.open(lock_name, _LOCK_OPEN_RDONLY_FLAGS, dir_fd=parent_fd)
        raise


def _probe_flock_at(parent_fd: int, lock_name: str, held_inodes: set[int], *, label: str = '') -> str:
    shown = label or lock_name
    try:
        fd = _open_existing_lock_at(parent_fd, lock_name)
    except FileNotFoundError:
        return ''
    except OSError as error:
        if error.errno == errno.ELOOP:
            return f'refusing symlink lock file: {shown}'
        if error.errno == errno.EISDIR:
            return f'non-regular lock file: {shown}'
        return f'unreadable lock file: {shown} ({error})'
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            return f'non-regular lock file: {shown}'
        if info.st_ino in held_inodes:
            return f'locked_by_cpu_gate ({shown})'
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return f'locked_by_cpu_gate ({shown})'
        except OSError as error:
            return f'cannot probe lock file: {shown} ({error})'
        return ''
    finally:
        os.close(fd)


def _probe_tmp_run_locks_at(tmp_fd: int, held_inodes: set[int], *, prefix: str = 'tmp/') -> str:
    try:
        names = sorted(os.listdir(tmp_fd))
    except OSError:
        return ''
    for name in names:
        if not _is_run_scratch_lock(name):
            continue
        reason = _probe_flock_at(tmp_fd, name, held_inodes, label=f'{prefix}{name}')
        if reason:
            return reason
    return ''


def _probe_cpu_gate_locks(path: Path, kind: str, held_inodes: set[int]) -> str:
    if kind == 'cpu_gate':
        child_name = path.name
        try:
            parent_fd = os.open(path.parent, _PATH_DIR_OPEN_FLAGS)
        except OSError:
            return ''
        try:
            if _is_cpu_gate_target(child_name):
                return _probe_flock_at(parent_fd, f'.{child_name}.lock', held_inodes)
            if child_name == 'tmp':
                reason = _probe_flock_at(parent_fd, '.tmp.lock', held_inodes)
                if reason:
                    return reason
                try:
                    tmp_fd = os.open('tmp', _DIR_OPEN_FLAGS, dir_fd=parent_fd)
                except OSError:
                    return ''
                try:
                    return _probe_tmp_run_locks_at(tmp_fd, held_inodes)
                finally:
                    os.close(tmp_fd)
        finally:
            os.close(parent_fd)
        return ''
    if kind == 'build':
        try:
            task_fd = os.open(path, _DIR_OPEN_FLAGS)
        except OSError:
            return ''
        try:
            reason = _probe_flock_at(task_fd, CPU_GATE_TASK_LOCK, held_inodes)
            if reason:
                return reason
            for side in ('head', 'base'):
                try:
                    side_fd = os.open(side, _DIR_OPEN_FLAGS, dir_fd=task_fd)
                except OSError:
                    continue
                try:
                    try:
                        names = sorted(os.listdir(side_fd))
                    except OSError:
                        names = []
                    for name in names:
                        if not _is_cpu_gate_side_lock(name):
                            continue
                        reason = _probe_flock_at(side_fd, name, held_inodes, label=f'{side}/{name}')
                        if reason:
                            return reason
                    try:
                        tmp_fd = os.open('tmp', _DIR_OPEN_FLAGS, dir_fd=side_fd)
                    except OSError:
                        tmp_fd = None
                    if tmp_fd is not None:
                        try:
                            reason = _probe_tmp_run_locks_at(tmp_fd, held_inodes, prefix=f'{side}/tmp/')
                            if reason:
                                return reason
                        finally:
                            os.close(tmp_fd)
                finally:
                    os.close(side_fd)
        finally:
            os.close(task_fd)
    return ''


# ------------------------- Containment & Descriptor-Bound Removal -------------------------


def _containment_error(path: Path, root: Path) -> str:
    try:
        real_root = _real(root)
    except OSError as error:
        return f'cannot resolve cache root: {error}'
    rel = None
    for base in (root, real_root):
        try:
            rel = path.relative_to(base)
            break
        except ValueError:
            continue
    if rel is None:
        return f'path escapes cache root: {path}'
    parts = rel.parts
    if not parts or any(part in ('', '.', '..') for part in parts):
        return f'invalid candidate path under cache root: {path}'
    if _has_hard_protected_component(parts):
        return f'hard_protected: {rel.as_posix()}'
    cur = real_root
    for idx, part in enumerate(parts):
        cur = cur / part
        try:
            info = os.lstat(cur)
        except FileNotFoundError:
            return f'path disappeared: {cur}'
        except OSError as error:
            return f'cannot lstat {cur}: {error}'
        is_leaf = idx == len(parts) - 1
        if stat.S_ISLNK(info.st_mode):
            return f'refusing symlink {"target" if is_leaf else "traversal"} at {cur}'
        if not is_leaf and not stat.S_ISDIR(info.st_mode):
            return f'non-directory ancestor {cur}'
    expected = real_root.joinpath(*parts)
    try:
        resolved = _real(path)
    except OSError as error:
        return f'cannot resolve {path}: {error}'
    if resolved != expected or not _inside(resolved, real_root) or resolved == real_root:
        return f'path resolves outside cache root: {path} -> {resolved}'
    return ''


def _open_dir_nofollow(parent_fd: int, name: str, *, context: str, flags: int = _DIR_OPEN_FLAGS) -> int:
    try:
        return os.open(name, flags, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            is_link = error.errno == errno.ELOOP
            if not is_link:
                try:
                    is_link = stat.S_ISLNK(os.lstat(name, dir_fd=parent_fd).st_mode)
                except OSError:
                    is_link = False
            if is_link:
                raise PermissionError(f'refusing symlink {context} at {name!r}') from error
        raise


def _open_dir_for_remove(parent_fd: int, name: str, me: int, *, context: str) -> int:
    try:
        return _open_dir_nofollow(parent_fd, name, context=context)
    except PermissionError as open_err:
        if open_err.errno != errno.EACCES or not _O_PATH:
            raise
        path_fd = _open_dir_nofollow(parent_fd, name, context=context, flags=_PATH_DIR_OPEN_FLAGS)
        try:
            info = os.fstat(path_fd)
            if info.st_uid != me:
                raise open_err
            os.chmod(f'/proc/self/fd/{path_fd}', stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
            rd_fd = os.open(f'/proc/self/fd/{path_fd}', _ROOT_OPEN_FLAGS)
            try:
                if not _same_inode(os.fstat(rd_fd), info):
                    raise PermissionError(f'directory identity changed during permission repair: {name!r}')
            except BaseException:
                os.close(rd_fd)
                raise
            return rd_fd
        finally:
            os.close(path_fd)


def _open_rel_dir_fd(base_fd: int, parts: tuple[str, ...], *, enum_leaf: bool = False) -> int:
    cur_fd = os.dup(base_fd)
    try:
        last = len(parts) - 1
        for idx, part in enumerate(parts):
            if part in ('', '.', '..') or '/' in part:
                raise PermissionError(f'invalid path component: {part!r}')
            flags = _DIR_OPEN_FLAGS if (enum_leaf and idx == last) else _PATH_DIR_OPEN_FLAGS
            next_fd = _open_dir_nofollow(cur_fd, part, context='traversal', flags=flags)
            os.close(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _clear_dir_fd(dir_fd: int, me: int):
    info = os.fstat(dir_fd)
    if info.st_uid == me and (stat.S_IMODE(info.st_mode) & stat.S_IRWXU) != stat.S_IRWXU:
        os.fchmod(dir_fd, stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
    names = os.listdir(dir_fd)
    if CPU_GATE_TASK_LOCK in names:
        names = [n for n in names if n != CPU_GATE_TASK_LOCK] + [CPU_GATE_TASK_LOCK]
    for name in names:
        child_info = os.lstat(name, dir_fd=dir_fd)
        if stat.S_ISDIR(child_info.st_mode):
            child_fd = _open_dir_for_remove(dir_fd, name, me, context='traversal')
            try:
                child_stat = os.fstat(child_fd)
                _clear_dir_fd(child_fd, me)
                cur_child = os.lstat(name, dir_fd=dir_fd)
                if not stat.S_ISDIR(cur_child.st_mode) or not _same_inode(cur_child, child_stat):
                    raise PermissionError(f'directory replaced during removal: {name!r}')
                os.rmdir(name, dir_fd=dir_fd)
            finally:
                os.close(child_fd)
        else:
            os.unlink(name, dir_fd=dir_fd)


def _remove_under_root_fd(root_fd: int, root: Path, path: Path):
    """Remove candidate strictly via O_NOFOLLOW descriptors anchored at root_fd."""
    err = _containment_error(path, root)
    if err:
        raise PermissionError(err)
    real_root = _real(root)
    rel = path.relative_to(real_root) if path.is_relative_to(real_root) else path.relative_to(root)
    parts = rel.parts
    parent_fd = _open_rel_dir_fd(root_fd, parts[:-1], enum_leaf=False)
    try:
        name = parts[-1]
        info = os.lstat(name, dir_fd=parent_fd)
        if stat.S_ISLNK(info.st_mode):
            raise PermissionError(f'refusing symlink target: {name!r}')
        if not stat.S_ISDIR(info.st_mode):
            cur = os.lstat(name, dir_fd=parent_fd)
            if not _same_inode(cur, info):
                raise PermissionError(f'entry replaced before unlink: {name!r}')
            os.unlink(name, dir_fd=parent_fd)
            return
        target_fd = _open_dir_for_remove(parent_fd, name, os.getuid(), context='target')
        try:
            target_stat = os.fstat(target_fd)
            _clear_dir_fd(target_fd, os.getuid())
            cur = os.lstat(name, dir_fd=parent_fd)
            if not stat.S_ISDIR(cur.st_mode) or not _same_inode(cur, target_stat):
                raise PermissionError(f'entry replaced during removal: {name!r}')
            try:
                os.rmdir(name, dir_fd=parent_fd)
            except OSError as error:
                if error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                    try:
                        os.lstat(CPU_GATE_TASK_LOCK, dir_fd=target_fd)
                    except OSError:
                        pass
                    else:
                        raise _ReusedDuringDelete('reused by active cpu-gate during deletion') from error
                raise
        finally:
            os.close(target_fd)
    finally:
        os.close(parent_fd)


def _prune_empty_wip_run(
    root_fd: int,
    root: Path,
    cutoff: float,
    pins: list[PinEntry],
    emptied_parents: set[Path] | None = None,
) -> int:
    real_root = _real(root)
    wip_run = real_root / 'wip-run'
    emptied = emptied_parents or set()
    if not _is_real_dir(wip_run):
        return 0
    try:
        base_fd = _open_rel_dir_fd(root_fd, ('wip-run',), enum_leaf=True)
    except OSError:
        return 0

    def walk(dir_fd: int, cur_path: Path) -> int:
        removed = 0
        try:
            names = sorted(os.listdir(dir_fd))
        except OSError:
            return 0
        for name in names:
            try:
                info = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                continue
            child_path = cur_path / name
            try:
                child_fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=dir_fd)
            except OSError:
                continue
            try:
                removed_below = walk(child_fd, child_path)
                removed += removed_below
                if _pin_reason_for_path(child_path, pins):
                    continue
                if os.listdir(child_fd):
                    continue
                cur_stat = os.fstat(child_fd)
                if cur_stat.st_mtime >= cutoff and child_path not in emptied and removed_below == 0:
                    continue
                cur_entry = os.lstat(name, dir_fd=dir_fd)
                if not stat.S_ISDIR(cur_entry.st_mode) or not _same_inode(cur_entry, cur_stat):
                    continue
                os.rmdir(name, dir_fd=dir_fd)
                removed += 1
            except OSError:
                continue
            finally:
                os.close(child_fd)
        return removed

    try:
        return walk(base_fd, wip_run)
    finally:
        os.close(base_fd)


# ------------------------- Placement & PMUL Inspection -------------------------


def _read_engine_commit(pub_dir: Path) -> str | None:
    try:
        with open(pub_dir / 'INPUTS.json', 'rb') as stream:
            head = stream.read(4096).decode(errors='replace')
    except OSError:
        return None
    marker = '"engine_commit": "'
    start = head.find(marker)
    if start < 0:
        return None
    value = head[start + len(marker):start + len(marker) + 40]
    return value if len(value) == 40 and all(c in '0123456789abcdef' for c in value) else None


def _read_current_inputs_metadata(store_dir: Path, current_target: Path) -> tuple[set[str], dict[str, str]]:
    """Extract sparkinfer_revision and pmul_aot_inputs sha256s from current/INPUTS.json."""
    revs: set[str] = set()
    shas: dict[str, str] = {}
    inputs_file = current_target / 'INPUTS.json'
    try:
        raw = inputs_file.read_bytes()
        data = json.loads(raw.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError):
        return revs, shas
    if not isinstance(data, dict):
        return revs, shas
    rev = data.get('sparkinfer_revision')
    if isinstance(rev, str) and len(rev) >= 8 and all(c in '0123456789abcdefABCDEF' for c in rev):
        revs.add(rev.lower())
    pmul = data.get('pmul_aot_inputs')
    if isinstance(pmul, dict):
        label = f'{store_dir.name}/{current_target.name} (current)'
        for key, sha in pmul.items():
            if isinstance(sha, str) and len(sha) == 64 and all(c in '0123456789abcdefABCDEF' for c in sha):
                shas.setdefault(sha.lower(), f'{label} pmul_aot_inputs.{key}')
    return revs, shas


def _sealed_slot_commits(builds_dir: Path) -> dict[str, str]:
    commits: dict[str, str] = {}
    if not _is_real_dir(builds_dir):
        return commits
    for meta in sorted(builds_dir.glob('*/slots/*/*/META.json')):
        identity = meta.parent / 'workspace/BUILD_IDENTITY.json'
        try:
            commit = json.loads(identity.read_text(encoding='utf-8')).get('commit')
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(commit, str) and len(commit) == 40:
            commits.setdefault(commit, str(meta.parent.relative_to(builds_dir)))
    return commits


_HEX_TOKEN_RE = re.compile(r'(?<![0-9a-f])[0-9a-f]{8,40}(?![0-9a-f])')


PMUL_MANIFEST_NAMES = frozenset({'manifest.json', 'PROGRAMS.json'})


def _match_pmul_or_sparkinfer(
    entry: Path,
    active_sparkinfer_revs: set[str],
    current_pmul_shas: dict[str, str],
) -> str:
    """Protect build dirs matching current/in-flight SparkInfer revision or current pmul_aot_inputs sha256."""
    name_lower = entry.name.lower()
    # Match any 8..40-char hex token in the directory name that is a prefix of an active SparkInfer rev.
    for tok in _HEX_TOKEN_RE.findall(name_lower):
        for rev in active_sparkinfer_revs:
            if rev.startswith(tok):
                return f'active_sparkinfer_revision ({tok})'
    if not current_pmul_shas or not _is_real_dir(entry):
        return ''
    # Check targeted PMUL/program manifest paths (fast O(1) stat + hash; avoids hashing huge Cargo/CMake JSON).
    targeted = (
        entry / 'roles/sm120/manifest.json',
        entry / 'roles/sm121/manifest.json',
        entry / 'PROGRAMS.json',
        entry / 'worker/PROGRAMS.json',
        entry / 'share/PROGRAMS.json',
    )
    checked: set[Path] = set()
    for candidate_file in targeted:
        try:
            st = os.lstat(candidate_file)
            if not stat.S_ISREG(st.st_mode) or st.st_size > RECORDED_JSON_MAX_BYTES:
                continue
            checked.add(candidate_file)
            digest = hashlib.sha256(candidate_file.read_bytes()).hexdigest()
            if digest in current_pmul_shas:
                return f'referenced_by_current_placement_pmul ({current_pmul_shas[digest]}: {candidate_file.relative_to(entry)})'
        except OSError:
            continue
    # Shallow scan only for manifest.json / PROGRAMS.json under roles/ or top levels (skipping huge target/build dirs).
    stack: list[tuple[Path, int]] = [(entry, 0)]
    while stack:
        cur, depth = stack.pop()
        try:
            with os.scandir(cur) as it:
                for de in it:
                    try:
                        if de.is_symlink():
                            continue
                        if de.is_dir(follow_symlinks=False):
                            if de.name in ('target', 'build', 'node_modules', '.git', 'deps', 'incremental') or de.name.startswith('target-'):
                                continue
                            if depth + 1 < RECORDED_JSON_MAX_DEPTH:
                                stack.append((Path(de.path), depth + 1))
                        elif de.is_file(follow_symlinks=False) and de.name in PMUL_MANIFEST_NAMES:
                            p = Path(de.path)
                            if p in checked:
                                continue
                            st = de.stat(follow_symlinks=False)
                            if st.st_size <= RECORDED_JSON_MAX_BYTES:
                                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                                if digest in current_pmul_shas:
                                    return f'referenced_by_current_placement_pmul ({current_pmul_shas[digest]}: {p.relative_to(entry)})'
                    except OSError:
                        continue
        except OSError:
            continue
    return ''


def _wip_run_layouts(directory: Path, depth: int = 0):
    if not _is_real_dir(directory):
        return
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return
    for entry in entries:
        mode = _lstat_mode(entry)
        if mode is None or stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            continue
        if entry.name.endswith('.tmp') or any(_is_real_dir(entry / child) for child in LAYOUT_CHILDREN):
            yield entry
        elif depth < 3:
            yield from _wip_run_layouts(entry, depth + 1)


def _free_bytes(path: Path) -> int:
    try:
        info = os.statvfs(path)
        return int(info.f_bavail * info.f_frsize)
    except OSError:
        return 0


def _wip_instance_from_build_name(name: str) -> str:
    if name.startswith('wip-'):
        return name[len('wip-'):]
    if name.startswith('kache-helper-'):
        return name[len('kache-helper-'):]
    return ''


def _acquire_flock_at(parent_fd: int, lock_name: str, *, label: str = '') -> tuple[int | None, str]:
    """Acquire non-blocking LOCK_EX on an existing lock file in parent_fd; fail closed on lock errors."""
    shown = label or lock_name
    try:
        fd = _open_existing_lock_at(parent_fd, lock_name)
    except FileNotFoundError:
        return None, ''
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None, f'refusing symlink lock file: {shown}'
        if error.errno == errno.EISDIR:
            return None, f'non-regular lock file: {shown}'
        return None, f'cannot open lock file: {shown} ({error})'
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            os.close(fd)
            return None, f'non-regular lock file: {shown}'
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None, f'locked_by_cpu_gate ({shown})'
        except OSError as error:
            os.close(fd)
            return None, f'cannot lock file: {shown} ({error})'
        return fd, ''
    except BaseException:
        os.close(fd)
        raise


def _acquire_cpu_gate_locks(path: Path, kind: str) -> tuple[list[int], str]:
    """Hold LOCK_EX on existing cpu-gate lock files for path across re-scan and deletion."""
    fds: list[int] = []

    def fail(reason: str) -> tuple[list[int], str]:
        for fd in fds:
            os.close(fd)
        return [], reason

    if kind == 'cpu_gate':
        child_name = path.name
        try:
            parent_fd = os.open(path.parent, _PATH_DIR_OPEN_FLAGS)
        except OSError:
            return [], ''
        try:
            if _is_cpu_gate_target(child_name):
                fd, reason = _acquire_flock_at(parent_fd, f'.{child_name}.lock')
                if reason:
                    return fail(reason)
                if fd is not None:
                    fds.append(fd)
            elif child_name == 'tmp':
                fd, reason = _acquire_flock_at(parent_fd, '.tmp.lock')
                if reason:
                    return fail(reason)
                if fd is not None:
                    fds.append(fd)
                try:
                    tmp_fd = os.open('tmp', _DIR_OPEN_FLAGS, dir_fd=parent_fd)
                except OSError:
                    tmp_fd = None
                if tmp_fd is not None:
                    try:
                        for name in sorted(os.listdir(tmp_fd)):
                            if not _is_run_scratch_lock(name):
                                continue
                            rfd, reason = _acquire_flock_at(tmp_fd, name, label=f'tmp/{name}')
                            if reason:
                                return fail(reason)
                            if rfd is not None:
                                fds.append(rfd)
                    except OSError:
                        pass
                    finally:
                        os.close(tmp_fd)
        finally:
            os.close(parent_fd)
        return fds, ''

    if kind == 'build':
        try:
            task_fd = os.open(path, _DIR_OPEN_FLAGS)
        except OSError:
            return [], ''
        try:
            fd, reason = _acquire_flock_at(task_fd, CPU_GATE_TASK_LOCK)
            if reason:
                return fail(reason)
            if fd is not None:
                fds.append(fd)
            for side in ('head', 'base'):
                try:
                    side_fd = os.open(side, _DIR_OPEN_FLAGS, dir_fd=task_fd)
                except OSError:
                    continue
                try:
                    try:
                        names = sorted(os.listdir(side_fd))
                    except OSError:
                        names = []
                    for name in names:
                        if not _is_cpu_gate_side_lock(name):
                            continue
                        sfd, reason = _acquire_flock_at(side_fd, name, label=f'{side}/{name}')
                        if reason:
                            return fail(reason)
                        if sfd is not None:
                            fds.append(sfd)
                    try:
                        tmp_fd = os.open('tmp', _DIR_OPEN_FLAGS, dir_fd=side_fd)
                    except OSError:
                        tmp_fd = None
                    if tmp_fd is not None:
                        try:
                            for name in sorted(os.listdir(tmp_fd)):
                                if not _is_run_scratch_lock(name):
                                    continue
                                rfd, reason = _acquire_flock_at(tmp_fd, name, label=f'{side}/tmp/{name}')
                                if reason:
                                    return fail(reason)
                                if rfd is not None:
                                    fds.append(rfd)
                        except OSError:
                            pass
                        finally:
                            os.close(tmp_fd)
                finally:
                    os.close(side_fd)
        finally:
            os.close(task_fd)
    return fds, ''


def _placement_symlink_recheck(entry: Path) -> str:
    """Re-verify entry is not a current/by-key symlink target in its placement store."""
    store_dir = entry.parent
    real_store = _real(store_dir)
    current_link = store_dir / 'current'
    if current_link.is_symlink():
        resolved = _real(current_link)
        if resolved.parent != real_store or not resolved.is_dir():
            return 'invalid_current_symlink_fail_closed'
        if resolved.name == entry.name:
            return 'current_symlink_target'
    elif current_link.exists():
        return 'invalid_current_symlink_fail_closed'
    for sub in PLACEMENT_LINK_DIRS:
        ldir = store_dir / sub if sub else store_dir
        if sub and (ldir.is_symlink() or not ldir.is_dir()):
            continue
        try:
            for le in ldir.iterdir():
                if le.is_symlink() and _real(le) == _real(entry):
                    return f'symlink_target:{le.relative_to(store_dir)}'
        except OSError:
            continue
    return ''


def _evaluate_wip_container(
    c: ContainerInfo,
    *,
    cutoff: float,
    gpu_pids: set[int],
    busy_paths: dict[Path, set[int]],
    held_inodes: set[int],
    pins: list[PinEntry],
    recent_wip_instances: set[str],
    active_wip_instances: set[str],
    wip_slots_map: dict[str, list[str]],
    active_refs: list[dict],
    cache_root: Path,
    docker_bin: str,
    scan_cache: dict[Path, tuple[float, int, set[int], str]] | None = None,
) -> tuple[list[str], set[int]]:
    """Return (protection_reasons, verified_idle_pids) for a WIP container (empty reasons => reclaimable)."""
    reasons: list[str] = []
    idle_pids: set[int] = set()

    if c.paused or c.restarting:
        reasons.append(f'container_state:{c.status}')

    if c.running:
        cmd_str = ' '.join(c.cmd).strip() if c.cmd else ' '.join(c.entrypoint).strip()
        if not SLEEP_INF_RE.fullmatch(cmd_str):
            reasons.append(f'non_sleep_cmd:{cmd_str or "<empty>"}')
        is_idle, top_reason, top_pids = _check_docker_top(c.container_id, gpu_pids, docker_bin=docker_bin)
        if not is_idle:
            reasons.append(top_reason)
        else:
            idle_pids = top_pids

    activity_ts = max(c.created_ts, c.started_ts, c.finished_ts)
    if activity_ts <= 0:
        reasons.append('unparseable_container_timestamp')
    elif activity_ts >= cutoff:
        reasons.append('within_grace_window')

    # Inspect /wip bind mount if present on disk (ignoring ONLY this container's own verified-idle PIDs,
    # whose /proc/<pid>/environ holds WIP_ROOT=...; any external host PID still protects it!).
    if c.wip_mount is not None and c.wip_mount.exists():
        bpath = _find_busy_path(c.wip_mount, busy_paths, ignore_pids=idle_pids)
        if bpath is not None:
            reasons.append(f'wip_mount_in_use_by_process:{bpath}')
        if not reasons:
            if scan_cache is not None and c.wip_mount in scan_cache:
                newest, _alloc, inodes, scan_err = scan_cache[c.wip_mount]
            else:
                newest, alloc, inodes, scan_err = _scan_tree(c.wip_mount, cutoff, stop_early=True)
                if scan_cache is not None:
                    scan_cache[c.wip_mount] = (newest, alloc, inodes, scan_err)
            if scan_err:
                reasons.append(f'wip_mount_scan_failed:{scan_err}')
            elif newest >= cutoff:
                reasons.append('wip_mount_recently_modified')
            if inodes & held_inodes:
                reasons.append('wip_mount_holds_locked_file')

    # Check evidence pins against container mounts and WIP instance relative paths.
    for m_src, _dst in c.mounts:
        if cache_root.exists() and _inside(m_src, _real(cache_root)):
            pin_r = _pin_reason_for_path(m_src, pins)
            if pin_r:
                reasons.append(pin_r)
                break
    if c.wip_instance:
        for rel in (f'builds/wip-{c.wip_instance}', f'wip-run/{c.wip_instance}'):
            pin_r = _pin_reason_for_rel(rel, pins)
            if pin_r and pin_r not in reasons:
                reasons.append(pin_r)

    if c.wip_instance and c.wip_instance in recent_wip_instances:
        reasons.append(f'recent_wip_slot:{c.wip_instance}')
    if c.wip_instance and c.wip_instance in active_wip_instances:
        reasons.append(f'active_wip_slot:{c.wip_instance}')

    slot_tokens = tuple(wip_slots_map.get(c.wip_instance, ())) if c.wip_instance else ()
    check_tokens = tuple(t for t in (c.name, c.wip_instance, f'wip-{c.wip_instance}' if c.wip_instance else '', *slot_tokens) if t)
    reasons.extend(_active_ref_reasons(
        active_refs,
        full_path=str(c.wip_mount) if c.wip_mount else '',
        rel_path=f'builds/wip-{c.wip_instance}' if c.wip_instance else '',
        tokens=check_tokens,
    ))
    return reasons, idle_pids


def _mount_protection_reason(
    target: Path,
    surviving_mounts: list[tuple[Path, str]],
    *,
    store_only_parent: Path | None = None,
) -> str:
    """Return protection reason if target is mounted by any surviving Docker container."""
    for src, cname in surviving_mounts:
        if store_only_parent is not None:
            if src == store_only_parent or _inside(src, target):
                return f'mounted_by_container:{cname} ({src})'
        else:
            if _related(target, src):
                return f'mounted_by_container:{cname} ({src})'
    return ''


def _plan_host_filesystem(
    cache_root: Path,
    *,
    now: float,
    cutoff: float,
    keep_newest_placements: int,
    no_placement_prune: bool,
    open_pr_commits: dict[str, int] | None,
    pins: list[PinEntry],
    surviving_mounts: list[tuple[Path, str]],
    reclaimable_wip_mounts: dict[Path, list[str]],
    busy_paths: dict[Path, set[int]],
    ignore_busy_pids: set[int] | None = None,
    held_inodes: set[int],
    recent_wip_instances: set[str],
    active_wip_instances: set[str],
    wip_slots_map: dict[str, list[str]],
    active_refs: list[dict],
    active_sparkinfer_revs: set[str],
    current_pmul_shas: dict[str, str],
    scan_cache: dict[Path, tuple[float, int, set[int], str]] | None = None,
) -> tuple[list[FsCandidate], list[FsCandidate], dict[str, dict], list[str]]:
    """Scan cache_root and classify every filesystem candidate into (reclaimable, kept, placement_current, warnings)."""
    reclaimable: list[FsCandidate] = []
    kept: list[FsCandidate] = []
    placement_current: dict[str, dict] = {}
    warnings: list[str] = []

    if not cache_root.exists():
        warnings.append(f'cache_root_missing:{cache_root}')
        return reclaimable, kept, placement_current, warnings
    if cache_root.is_symlink() or not cache_root.is_dir():
        warnings.append(f'cache_root_invalid:{cache_root}')
        return reclaimable, kept, placement_current, warnings

    real_root = _real(cache_root)
    builds_dir = real_root / 'builds'
    host_sparkinfer_revs = set(active_sparkinfer_revs)
    host_pmul_shas = dict(current_pmul_shas)
    sealed_commits = _sealed_slot_commits(builds_dir) if _is_real_dir(builds_dir) else {}

    # 1. Placement stores (placement-inputs and v4-placement-inputs) — inspect first so current/INPUTS.json
    #    contributes its sparkinfer_revision and pmul_aot_inputs sha256s to builds/* protection too!
    if _is_real_dir(builds_dir):
        for store_name in PLACEMENT_STORES:
            store_dir = builds_dir / store_name
            if not store_dir.exists() and not store_dir.is_symlink():
                continue
            if store_dir.is_symlink() or not store_dir.is_dir():
                warnings.append(f'skipping_non_dir_placement_store:{store_dir}')
                continue
            real_store = _real(store_dir)
            current_link = store_dir / 'current'
            current_target_name: str | None = None
            store_invalid_current = False
            if current_link.is_symlink():
                resolved_cur = _real(current_link)
                if resolved_cur.parent != real_store or not resolved_cur.is_dir():
                    store_invalid_current = True
                    warnings.append(f'invalid_current_symlink:{store_name}->{resolved_cur}')
                    placement_current[store_name] = {
                        'symlink': str(current_link),
                        'resolved': str(resolved_cur),
                        'valid': False,
                    }
                else:
                    current_target_name = resolved_cur.name
                    placement_current[store_name] = {
                        'symlink': str(current_link),
                        'target_name': current_target_name,
                        'resolved': str(resolved_cur),
                        'valid': True,
                    }
                    revs, shas = _read_current_inputs_metadata(real_store, resolved_cur)
                    host_sparkinfer_revs.update(revs)
                    for k, v in shas.items():
                        host_pmul_shas.setdefault(k, v)
            elif current_link.exists():
                store_invalid_current = True
                warnings.append(f'non_symlink_current:{current_link}')
                placement_current[store_name] = {'symlink': str(current_link), 'valid': False}

            # Collect all store and by-key symlink targets inside real_store.
            link_targets: dict[str, str] = {}
            for sub in PLACEMENT_LINK_DIRS:
                ldir = store_dir / sub if sub else store_dir
                if sub and (ldir.is_symlink() or not ldir.is_dir()):
                    continue
                try:
                    lentries = list(ldir.iterdir())
                except OSError:
                    continue
                for le in lentries:
                    if not le.is_symlink():
                        continue
                    tgt = _real(le)
                    if tgt.parent == real_store:
                        link_targets.setdefault(tgt.name, str(le.relative_to(store_dir)))

            # Enumerate store children.
            try:
                store_entries = sorted(store_dir.iterdir())
            except OSError as error:
                warnings.append(f'unreadable_placement_store:{store_dir} ({error})')
                continue

            valid_pubs: list[tuple[Path, float, str | None]] = []
            staging_entries: list[Path] = []
            for entry in store_entries:
                if entry.name in ('current', 'by-key', 'container-home', 'rollout-backups'):
                    continue
                mode = _lstat_mode(entry)
                if mode is None or stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
                    continue
                inputs_path = entry / 'INPUTS.json'
                inputs_mode = _lstat_mode(inputs_path)
                is_pub = inputs_mode is not None and stat.S_ISREG(inputs_mode)
                if entry.name.startswith('staging-'):
                    staging_entries.append(entry)
                elif is_pub:
                    st_dir = os.lstat(entry)
                    st_in = os.lstat(inputs_path)
                    valid_pubs.append((entry, max(st_dir.st_mtime, st_in.st_mtime), _read_engine_commit(entry)))
                elif entry.name.startswith('cand-'):
                    # Abandoned/partial candidate dir without INPUTS.json.
                    staging_entries.append(entry)

            # Evaluate staging / partial placement dirs.
            for entry in staging_entries:
                rel = entry.relative_to(real_root).as_posix()
                cand = FsCandidate(path=entry, rel=rel, kind='placement_staging', meta={'store': store_name})
                if store_invalid_current:
                    cand.reasons.append('invalid_current_symlink_fail_closed')
                if entry.name == current_target_name:
                    cand.reasons.append('current_symlink_target')
                elif entry.name in link_targets:
                    cand.reasons.append(f'symlink_target:{link_targets[entry.name]}')
                cont_err = _containment_error(entry, real_root)
                if cont_err:
                    cand.reasons.append(cont_err)
                pin_r = _pin_reason_for_path(entry, pins)
                if pin_r:
                    cand.reasons.append(pin_r)
                mnt_r = _mount_protection_reason(entry, surviving_mounts, store_only_parent=real_store)
                if mnt_r:
                    cand.reasons.append(mnt_r)
                bpath = _find_busy_path(entry, busy_paths, ignore_pids=ignore_busy_pids)
                if bpath is not None:
                    cand.reasons.append(f'in_use_by_process:{bpath}')
                cand.reasons.extend(_active_ref_reasons(
                    active_refs, full_path=str(entry), rel_path=rel, tokens=(entry.name,),
                ))
                if not cand.reasons:
                    newest, alloc, inodes, scan_err = _scan_tree(entry, cutoff, stop_early=True)
                    cand.newest, cand.allocated, cand.inodes = newest, alloc, inodes
                    if scan_err:
                        cand.reasons.append(scan_err)
                    elif newest >= cutoff:
                        cand.reasons.append('within_grace_window')
                    if inodes & held_inodes:
                        cand.reasons.append('holds_locked_file')
                else:
                    try:
                        cand.newest = os.lstat(entry).st_mtime
                    except OSError:
                        pass
                (kept if cand.reasons else reclaimable).append(cand)

            # Evaluate valid placement publications (newest first).
            valid_pubs.sort(key=lambda item: item[1], reverse=True)
            for idx, (entry, pub_mtime, commit) in enumerate(valid_pubs):
                rel = entry.relative_to(real_root).as_posix()
                cand = FsCandidate(
                    path=entry, rel=rel, kind='placement_publication',
                    meta={'store': store_name, 'engine_commit': commit},
                )
                if no_placement_prune:
                    cand.reasons.append('placement_prune_disabled')
                if store_invalid_current:
                    cand.reasons.append('invalid_current_symlink_fail_closed')
                if entry.name == current_target_name:
                    cand.reasons.append('current_symlink_target')
                elif entry.name in link_targets:
                    cand.reasons.append(f'symlink_target:{link_targets[entry.name]}')
                pin_r = _pin_reason_for_path(entry, pins)
                if pin_r:
                    cand.reasons.append(pin_r)
                if idx < keep_newest_placements:
                    cand.reasons.append(f'among_keep_newest_{keep_newest_placements}')
                if open_pr_commits is None:
                    cand.reasons.append('open_pr_check_unavailable')
                elif commit and commit in open_pr_commits:
                    cand.reasons.append(f'open_pr_commit:#{open_pr_commits[commit]}')
                if commit and commit in sealed_commits:
                    cand.reasons.append(f'sealed_wip_slot:{sealed_commits[commit]}')
                cont_err = _containment_error(entry, real_root)
                if cont_err:
                    cand.reasons.append(cont_err)
                # Only walk the publication tree when not already protected by cheap metadata checks.
                if not cand.reasons:
                    newest, alloc, inodes, scan_err = _scan_tree(entry, cutoff, stop_early=True)
                    cand.newest, cand.allocated, cand.inodes = max(newest, pub_mtime), alloc, inodes
                    if scan_err:
                        cand.reasons.append(scan_err)
                    elif cand.newest >= cutoff:
                        cand.reasons.append('within_grace_window')
                else:
                    cand.newest = pub_mtime
                mnt_r = _mount_protection_reason(entry, surviving_mounts, store_only_parent=real_store)
                if mnt_r:
                    cand.reasons.append(mnt_r)
                bpath = _find_busy_path(entry, busy_paths, ignore_pids=ignore_busy_pids)
                if bpath is not None:
                    cand.reasons.append(f'in_use_by_process:{bpath}')
                if cand.inodes & held_inodes:
                    cand.reasons.append('holds_locked_file')
                cand.reasons.extend(_active_ref_reasons(
                    active_refs,
                    full_path=str(entry),
                    rel_path=rel,
                    tokens=tuple(t for t in (entry.name, commit or '') if t),
                ))
                (kept if cand.reasons else reclaimable).append(cand)

    # 2. Helper to evaluate a generic candidate under cache_root.
    def eval_fs_candidate(
        entry: Path,
        kind: str,
        *,
        wip_instance: str = '',
        check_pmul: bool = False,
    ) -> FsCandidate:
        rel = entry.relative_to(real_root).as_posix()
        meta: dict = {}
        if wip_instance:
            meta['wip_instance'] = wip_instance
        cand = FsCandidate(path=entry, rel=rel, kind=kind, meta=meta)
        cont_err = _containment_error(entry, real_root)
        if cont_err:
            cand.reasons.append(cont_err)
            return cand
        # Cheap metadata / mount / process / pin / active-ref checks first to avoid walking huge protected trees!
        pin_r = _pin_reason_for_path(entry, pins)
        if pin_r:
            cand.reasons.append(pin_r)
        if wip_instance:
            if wip_instance in recent_wip_instances:
                cand.reasons.append(f'recent_wip_slot:{wip_instance}')
            if wip_instance in active_wip_instances:
                cand.reasons.append(f'active_wip_slot:{wip_instance}')
            if entry in reclaimable_wip_mounts:
                cand.meta['mounted_by_reclaimable_wip_containers'] = list(reclaimable_wip_mounts[entry])
        mnt_r = _mount_protection_reason(entry, surviving_mounts)
        if mnt_r:
            cand.reasons.append(mnt_r)
        bpath = _find_busy_path(entry, busy_paths, ignore_pids=ignore_busy_pids)
        if bpath is not None:
            cand.reasons.append(f'in_use_by_process:{bpath}')
        if kind in ('build', 'cpu_gate'):
            flock_r = _probe_cpu_gate_locks(entry, kind, held_inodes)
            if flock_r:
                cand.reasons.append(flock_r)
        slot_tokens = tuple(wip_slots_map.get(wip_instance, ())) if wip_instance else ()
        if kind == 'cpu_gate':
            # Avoid matching generic leaf names like 'tmp' against unrelated job commands; match path/rel or task slug.
            task_slug = entry.parent.parent.name if entry.parent.parent != builds_dir else ''
            toks = tuple(t for t in (task_slug,) if t and t != 'tmp')
        else:
            toks = tuple(t for t in (entry.name, wip_instance, *slot_tokens) if t and t != 'tmp')
        cand.reasons.extend(_active_ref_reasons(
            active_refs, full_path=str(entry), rel_path=rel, tokens=toks,
        ))
        if check_pmul and not cand.reasons:
            pmul_r = _match_pmul_or_sparkinfer(entry, host_sparkinfer_revs, host_pmul_shas)
            if pmul_r:
                cand.reasons.append(pmul_r)
        if cand.reasons:
            try:
                cand.newest = os.lstat(entry).st_mtime
            except OSError:
                pass
            return cand
        # Full tree walk (with early stop on first fresh file!) only for otherwise-unprotected candidates.
        if scan_cache is not None and entry in scan_cache:
            newest, alloc, inodes, scan_err = scan_cache[entry]
        else:
            newest, alloc, inodes, scan_err = _scan_tree(entry, cutoff, stop_early=True)
            if scan_cache is not None:
                scan_cache[entry] = (newest, alloc, inodes, scan_err)
        cand.newest, cand.allocated, cand.inodes = newest, alloc, inodes
        if scan_err:
            cand.reasons.append(scan_err)
        elif newest >= cutoff:
            cand.reasons.append('within_grace_window')
        if inodes & held_inodes:
            cand.reasons.append('holds_locked_file')
        return cand

    # 3. Scan builds/* (wip-*, dev-targets/*, general builds/* + nested cpu-gate scratch).
    if _is_real_dir(builds_dir):
        try:
            build_entries = sorted(builds_dir.iterdir())
        except OSError as error:
            warnings.append(f'unreadable_builds_dir:{builds_dir} ({error})')
            build_entries = []
        for entry in build_entries:
            mode = _lstat_mode(entry)
            if mode is None or stat.S_ISLNK(mode):
                continue
            if entry.name == 'dev-targets' and stat.S_ISDIR(mode):
                try:
                    dt_entries = sorted(entry.iterdir())
                except OSError:
                    continue
                for dt_child in dt_entries:
                    cmode = _lstat_mode(dt_child)
                    if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
                        continue
                    cand = eval_fs_candidate(dt_child, 'cargo_target')
                    (kept if cand.reasons else reclaimable).append(cand)
                continue
            if entry.name in PROTECTED_BUILD_STORES:
                continue
            if entry.name.startswith('wip-'):
                inst = _wip_instance_from_build_name(entry.name)
                cand = eval_fs_candidate(entry, 'wip_root', wip_instance=inst)
                (kept if cand.reasons else reclaimable).append(cand)
                continue
            cand = eval_fs_candidate(entry, 'build', check_pmul=True)
            if not cand.reasons:
                reclaimable.append(cand)
                continue
            kept.append(cand)
            # If the whole task dir is kept, check nested cpu-gate scratch inside head/ and base/.
            if stat.S_ISDIR(mode):
                for side in ('head', 'base'):
                    side_dir = entry / side
                    smode = _lstat_mode(side_dir)
                    if smode is None or stat.S_ISLNK(smode) or not stat.S_ISDIR(smode):
                        continue
                    try:
                        side_entries = [p for p in sorted(side_dir.iterdir()) if _is_cpu_gate_scratch(p.name)]
                    except OSError:
                        side_entries = [side_dir / n for n in CPU_GATE_SCRATCH_KNOWN]
                    for scratch in side_entries:
                        sc_mode = _lstat_mode(scratch)
                        if sc_mode is None or stat.S_ISLNK(sc_mode) or not stat.S_ISDIR(sc_mode):
                            continue
                        sc_cand = eval_fs_candidate(scratch, 'cpu_gate')
                        (kept if sc_cand.reasons else reclaimable).append(sc_cand)

    # 4. Scan wip-run/** staged layouts.
    wip_run = real_root / 'wip-run'
    if _is_real_dir(wip_run):
        for layout in _wip_run_layouts(wip_run):
            rel_parts = layout.relative_to(wip_run).parts
            inst = rel_parts[0] if len(rel_parts) >= 2 else ''
            cand = eval_fs_candidate(layout, 'wip_run', wip_instance=inst)
            (kept if cand.reasons else reclaimable).append(cand)

    # 5. Scan targets/*, cargo-targets/*, cargo-target/*.
    for tdir_name in TARGET_CONTAINERS:
        tdir = real_root / tdir_name
        if not _is_real_dir(tdir):
            continue
        try:
            t_entries = sorted(tdir.iterdir())
        except OSError:
            continue
        for child in t_entries:
            cmode = _lstat_mode(child)
            if cmode is None or stat.S_ISLNK(cmode):
                continue
            cand = eval_fs_candidate(child, 'cargo_target')
            (kept if cand.reasons else reclaimable).append(cand)

    # 6. Scan tmp/* leftovers under cache_root.
    tmp_dir = real_root / 'tmp'
    if _is_real_dir(tmp_dir):
        try:
            tmp_entries = sorted(tmp_dir.iterdir())
        except OSError:
            tmp_entries = []
        for child in tmp_entries:
            cmode = _lstat_mode(child)
            if cmode is None or stat.S_ISLNK(cmode):
                continue
            cand = eval_fs_candidate(child, 'tmp')
            (kept if cand.reasons else reclaimable).append(cand)

    # 7. Scan orphaned per-instance kache-helper-<instance> dirs (NEVER bare kache or kache-helper).
    try:
        top_entries = sorted(real_root.iterdir())
    except OSError:
        top_entries = []
    for child in top_entries:
        if not WIP_HELPER_RE.fullmatch(child.name):
            continue
        cmode = _lstat_mode(child)
        if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
            continue
        inst = _wip_instance_from_build_name(child.name)
        cand = eval_fs_candidate(child, 'wip_helper', wip_instance=inst)
        (kept if cand.reasons else reclaimable).append(cand)

    return reclaimable, kept, placement_current, warnings


# ------------------------- Top-Level Host Agent Entrypoint -------------------------


def run_host_agent(payload: dict) -> dict:
    """Execute read-only plan or fail-closed apply on the current host."""
    _real.cache_clear()
    host = str(payload.get('host', 'local'))
    role = str(payload.get('role', 'unknown'))
    mode = str(payload.get('mode', 'plan'))
    if mode not in ('plan', 'apply'):
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'invalid mode: {mode!r}',
        }

    now_dt = _parse_utc(payload.get('now_utc'))
    now = now_dt.timestamp()
    older_hours = float(payload.get('older_than_hours', 24.0))
    cutoff = now - older_hours * 3600.0
    keep_newest = int(payload.get('keep_newest_placements', 10))
    no_placement_prune = bool(payload.get('no_placement_prune', False))
    docker_bin = str(payload.get('docker_bin', 'docker'))
    nvidia_smi_bin = str(payload.get('nvidia_smi_bin', 'nvidia-smi'))

    raw_cache_root = payload.get('cache_root')
    if raw_cache_root:
        cache_root = Path(raw_cache_root).expanduser()
    else:
        cache_root = Path.home() / REMOTE_CACHE_REL

    coordinator_pins = list(payload.get('coordinator_pins') or [])
    recent_wip_instances = set(payload.get('recent_wip_instances') or [])
    active_wip_instances = set(payload.get('active_wip_instances') or [])
    wip_slots_map = dict(payload.get('wip_slots_map') or {})
    active_refs = list(payload.get('active_refs') or [])
    active_sparkinfer_revs = {str(r).lower() for r in (payload.get('active_sparkinfer_revs') or []) if r}
    current_pmul_shas = {str(k).lower(): str(v) for k, v in (payload.get('current_pmul_shas') or {}).items()}
    open_pr_commits = payload.get('open_pr_commits')  # dict[str, int] or None
    approved_container_ids = payload.get('approved_container_ids')  # list[str] or None
    approved_paths = payload.get('approved_paths')  # list[str] or None

    # 1. Load & strictly validate host evidence-pins.json + coordinator pins.
    try:
        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
    except (PinError, OSError) as error:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'cache_root': str(cache_root),
            'error': f'invalid evidence pin manifest: {error}',
        }

    # 2. Inspect Docker containers (fail closed if docker CLI exists and fails).
    docker_present, containers, docker_err = _inspect_containers(docker_bin=docker_bin)
    if containers is None:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'cache_root': str(cache_root),
            'error': f'docker_unavailable: {docker_err}',
        }

    # 3. Scan /proc, /proc/locks, and GPU compute PIDs.
    busy_paths, partial_procs = _process_paths(cache_root)
    held_inodes = _held_lock_inodes()
    has_running_wip = any(c.is_wip and c.running for c in containers)
    gpu_pids = _gpu_compute_pids(nvidia_smi_bin=nvidia_smi_bin) if has_running_wip else set()

    # 4. Classify Docker containers.
    protected_serving: list[dict] = []
    surviving_mounts: list[tuple[Path, str]] = []
    reclaimable_wip_mounts: dict[Path, list[str]] = {}
    reclaimable_containers: list[dict] = []
    reclaimable_idle_pids: set[int] = set()
    kept_containers: list[dict] = []
    scan_cache: dict[Path, tuple[float, int, set[int], str]] = {}

    for c in containers:
        if not c.is_wip:
            for src, _dst in c.mounts:
                surviving_mounts.append((src, c.name))
            if c.is_serving:
                protected_serving.append({
                    'id': c.container_id[:12],
                    'name': c.name,
                    'status': c.status,
                    'running': c.running,
                    'reason': 'live_serving_container',
                })
            continue

        c_reasons, c_idle_pids = _evaluate_wip_container(
            c,
            cutoff=cutoff,
            gpu_pids=gpu_pids,
            busy_paths=busy_paths,
            held_inodes=held_inodes,
            pins=pins,
            recent_wip_instances=recent_wip_instances,
            active_wip_instances=active_wip_instances,
            wip_slots_map=wip_slots_map,
            active_refs=active_refs,
            cache_root=cache_root,
            docker_bin=docker_bin,
            scan_cache=scan_cache if mode == 'plan' else None,
        )
        activity_ts = max(c.created_ts, c.started_ts, c.finished_ts)
        age_hours = round(max(0.0, (now - activity_ts) / 3600.0), 2) if activity_ts > 0 else 0.0
        entry = {
            'kind': 'wip_container',
            'id': c.container_id,
            'short_id': c.container_id[:12],
            'target': c.name,
            'state': c.status,
            'running': c.running,
            'wip_role': c.wip_role,
            'wip_instance': c.wip_instance,
            'wip_mount': str(c.wip_mount) if c.wip_mount else None,
            'age_hours': age_hours,
            'bytes': 0,
        }
        if c_reasons:
            entry['reasons'] = c_reasons
            kept_containers.append(entry)
            for src, _dst in c.mounts:
                surviving_mounts.append((src, c.name))
        else:
            entry['reason'] = 'verified_idle_sleep_wip_container' if c.running else 'exited_wip_container_idle'
            reclaimable_containers.append(entry)
            reclaimable_idle_pids.update(c_idle_pids)
            if c.wip_mount is not None:
                reclaimable_wip_mounts.setdefault(c.wip_mount, []).append(c.name)

    # -------------------- PLAN MODE (STRICTLY READ-ONLY) --------------------
    if mode == 'plan':
        fs_reclaimable, fs_kept, placement_current, warnings = _plan_host_filesystem(
            cache_root,
            now=now,
            cutoff=cutoff,
            keep_newest_placements=keep_newest,
            no_placement_prune=no_placement_prune,
            open_pr_commits=open_pr_commits,
            pins=pins,
            surviving_mounts=surviving_mounts,
            reclaimable_wip_mounts=reclaimable_wip_mounts,
            busy_paths=busy_paths,
            ignore_busy_pids=reclaimable_idle_pids,
            held_inodes=held_inodes,
            recent_wip_instances=recent_wip_instances,
            active_wip_instances=active_wip_instances,
            wip_slots_map=wip_slots_map,
            active_refs=active_refs,
            active_sparkinfer_revs=active_sparkinfer_revs,
            current_pmul_shas=current_pmul_shas,
            scan_cache=scan_cache,
        )
        candidates_out = list(reclaimable_containers)
        for c in fs_reclaimable:
            candidates_out.append({
                'kind': c.kind,
                'target': str(c.path),
                'rel': c.rel,
                'bytes': c.allocated,
                'age_hours': round(max(0.0, (now - c.newest) / 3600.0), 2) if c.newest > 0 else 0.0,
                'reason': 'idle_unreferenced',
                'meta': c.meta,
            })
        kept_out = list(kept_containers)
        for c in fs_kept:
            kept_out.append({
                'kind': c.kind,
                'target': str(c.path),
                'rel': c.rel,
                'bytes': c.allocated,
                'age_hours': round(max(0.0, (now - c.newest) / 3600.0), 2) if c.newest > 0 else 0.0,
                'reasons': c.reasons,
                'meta': c.meta,
            })
        reclaimable_bytes = sum(c.allocated for c in fs_reclaimable)
        return {
            'host': host,
            'role': role,
            'status': 'ok',
            'exit_code': 0,
            'cache_root': str(cache_root),
            'docker_present': docker_present,
            'partial_procs': partial_procs,
            'placement_current_targets': placement_current,
            'protected_serving_containers': protected_serving,
            'warnings': warnings,
            'candidates': candidates_out,
            'kept': kept_out,
            'removed': [],
            'errors': [],
            'totals': {
                'reclaimable_containers': len(reclaimable_containers),
                'reclaimable_paths': len(fs_reclaimable),
                'reclaimable_bytes': reclaimable_bytes,
                'kept_containers': len(kept_containers),
                'kept_paths': len(fs_kept),
                'removed_containers': 0,
                'removed_paths': 0,
                'reclaimed_bytes_allocated': 0,
                'reclaimed_bytes_df': 0,
            },
        }

    # -------------------- APPLY MODE (TWO-PHASE FAIL-CLOSED) --------------------
    lock_file = None
    if cache_root.is_dir():
        try:
            lock_file = open(cache_root / 'cache-gc.lock', 'a', encoding='utf-8')
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if lock_file is not None:
                lock_file.close()
            return {
                'host': host,
                'role': role,
                'status': 'skipped',
                'skip_reason': 'cache_gc_lock_held',
                'exit_code': 0,
                'cache_root': str(cache_root),
                'error': 'another cache-gc is running on this host',
            }
        except OSError as error:
            if lock_file is not None:
                lock_file.close()
            return {
                'host': host,
                'role': role,
                'status': 'error',
                'exit_code': 2,
                'cache_root': str(cache_root),
                'error': f'cannot lock cache-gc.lock: {error}',
            }

    removed: list[dict] = []
    errors: list[str] = []
    kept_out: list[dict] = list(kept_containers)
    removed_containers = 0
    removed_paths = 0
    reclaimed_alloc = 0
    free_before = _free_bytes(cache_root) if cache_root.is_dir() else 0

    try:
        # Phase 1: Remove verified-idle WIP containers (re-checking right before stop/rm).
        approved_cids = set(approved_container_ids) if approved_container_ids is not None else None
        for entry in reclaimable_containers:
            cid = entry['id']
            if approved_cids is not None and cid not in approved_cids:
                kept_out.append({**entry, 'reasons': ['not_in_approved_plan']})
                continue
            # Re-verify pins and container state immediately before removal.
            try:
                _real.cache_clear()
                pins = load_host_pins(cache_root, now_dt, coordinator_pins)
            except (PinError, OSError) as error:
                return {
                    'host': host, 'role': role, 'status': 'error', 'exit_code': 2,
                    'cache_root': str(cache_root),
                    'error': f'invalid evidence pin manifest mid-run: {error}',
                    'removed': removed, 'kept': kept_out, 'errors': errors,
                }
            _, fresh_list, derr = _inspect_containers(docker_bin=docker_bin)
            if fresh_list is None:
                return {
                    'host': host, 'role': role, 'status': 'error', 'exit_code': 2,
                    'cache_root': str(cache_root),
                    'error': f'docker_unavailable_mid_run: {derr}',
                    'removed': removed, 'kept': kept_out, 'errors': errors,
                }
            fresh_match = next((x for x in fresh_list if x.container_id == cid), None)
            if fresh_match is None:
                continue  # already gone
            fresh_busy, _ = _process_paths(cache_root)
            fresh_locks = _held_lock_inodes()
            fresh_gpu = _gpu_compute_pids(nvidia_smi_bin=nvidia_smi_bin) if fresh_match.running else set()
            recheck, _recheck_pids = _evaluate_wip_container(
                fresh_match,
                cutoff=cutoff,
                gpu_pids=fresh_gpu,
                busy_paths=fresh_busy,
                held_inodes=fresh_locks,
                pins=pins,
                recent_wip_instances=recent_wip_instances,
                active_wip_instances=active_wip_instances,
                wip_slots_map=wip_slots_map,
                active_refs=active_refs,
                cache_root=cache_root,
                docker_bin=docker_bin,
            )
            if recheck:
                kept_out.append({**entry, 'reasons': [f'rechecked:{r}' for r in recheck]})
                continue
            try:
                if fresh_match.running:
                    stop_res = subprocess.run(
                        [docker_bin, 'stop', '-t', '5', cid],
                        capture_output=True, text=True, timeout=30,
                    )
                    if stop_res.returncode != 0:
                        errors.append(f'docker stop {entry["target"]} ({cid[:12]}) failed: {stop_res.stderr.strip()}')
                        continue
                rm_res = subprocess.run(
                    [docker_bin, 'rm', cid],
                    capture_output=True, text=True, timeout=30,
                )
                if rm_res.returncode != 0:
                    errors.append(f'docker rm {entry["target"]} ({cid[:12]}) failed: {rm_res.stderr.strip()}')
                    continue
                removed_containers += 1
                removed.append({**entry, 'result': 'removed'})
            except (OSError, subprocess.SubprocessError) as error:
                errors.append(f'docker remove {entry["target"]} failed: {error}')

        # Phase 2: Re-query live Docker mounts after Phase 1 before touching ANY directory!
        _real.cache_clear()
        _, post_containers, post_derr = _inspect_containers(docker_bin=docker_bin)
        if post_containers is None:
            return {
                'host': host, 'role': role, 'status': 'error', 'exit_code': 2,
                'cache_root': str(cache_root),
                'error': f'docker_unavailable_post_container_phase: {post_derr}',
                'removed': removed, 'kept': kept_out, 'errors': errors,
            }
        live_mounts: list[tuple[Path, str]] = [
            (src, c.name) for c in post_containers for src, _dst in c.mounts
        ]
        busy_paths, partial_procs = _process_paths(cache_root)
        held_inodes = _held_lock_inodes()
        try:
            pins = load_host_pins(cache_root, now_dt, coordinator_pins)
        except (PinError, OSError) as error:
            return {
                'host': host, 'role': role, 'status': 'error', 'exit_code': 2,
                'cache_root': str(cache_root),
                'error': f'invalid evidence pin manifest before fs phase: {error}',
                'removed': removed, 'kept': kept_out, 'errors': errors,
            }

        fs_reclaimable, fs_kept, placement_current, warnings = _plan_host_filesystem(
            cache_root,
            now=now,
            cutoff=cutoff,
            keep_newest_placements=keep_newest,
            no_placement_prune=no_placement_prune,
            open_pr_commits=open_pr_commits,
            pins=pins,
            surviving_mounts=live_mounts,
            reclaimable_wip_mounts={},
            busy_paths=busy_paths,
            held_inodes=held_inodes,
            recent_wip_instances=recent_wip_instances,
            active_wip_instances=active_wip_instances,
            wip_slots_map=wip_slots_map,
            active_refs=active_refs,
            active_sparkinfer_revs=active_sparkinfer_revs,
            current_pmul_shas=current_pmul_shas,
            scan_cache=scan_cache,
        )
        for c in fs_kept:
            kept_out.append({
                'kind': c.kind, 'target': str(c.path), 'rel': c.rel,
                'bytes': c.allocated, 'reasons': c.reasons, 'meta': c.meta,
            })

        approved_path_set = set(approved_paths) if approved_paths is not None else None
        emptied_wip_parents: set[Path] = set()
        if cache_root.is_dir() and fs_reclaimable:
            real_root = _real(cache_root)
            wip_run_root = real_root / 'wip-run'
            root_fd = os.open(real_root, _ROOT_OPEN_FLAGS)
            root_stat = os.fstat(root_fd)
            try:
                for cand in fs_reclaimable:
                    if approved_path_set is not None and str(cand.path) not in approved_path_set:
                        kept_out.append({
                            'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                            'bytes': cand.allocated, 'reasons': ['not_in_approved_plan'], 'meta': cand.meta,
                        })
                        continue
                    # Fail closed if cache_root moved or evidence-pins.json changed/corrupted mid-run.
                    _real.cache_clear()
                    try:
                        if not _same_inode(os.stat(cache_root), root_stat):
                            raise PinError(f'cache root moved during run: {cache_root}')
                        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
                    except (PinError, OSError) as error:
                        return {
                            'host': host, 'role': role, 'status': 'error', 'exit_code': 2,
                            'cache_root': str(cache_root),
                            'error': f'invalid evidence pin manifest mid-run: {error}',
                            'removed': removed, 'kept': kept_out, 'errors': errors,
                        }
                    pin_r = _pin_reason_for_path(cand.path, pins)
                    if pin_r:
                        kept_out.append({
                            'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                            'bytes': cand.allocated, 'reasons': [f'rechecked:{pin_r}'], 'meta': cand.meta,
                        })
                        continue
                    if cand.kind in ('placement_staging', 'placement_publication'):
                        sym_r = _placement_symlink_recheck(cand.path)
                        if sym_r:
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{sym_r}'], 'meta': cand.meta,
                            })
                            continue
                    lock_fds: list[int] = []
                    if cand.kind in ('build', 'cpu_gate'):
                        lock_fds, lock_err = _acquire_cpu_gate_locks(cand.path, cand.kind)
                        if lock_err:
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{lock_err}'], 'meta': cand.meta,
                            })
                            continue
                    try:
                        own_lock_inodes = {os.fstat(fd).st_ino for fd in lock_fds}
                        re_newest, _, re_inodes, re_err = _scan_tree(cand.path, cutoff, stop_early=True)
                        if re_err:
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{re_err}'], 'meta': cand.meta,
                            })
                            continue
                        if re_newest >= cutoff:
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:used_again'], 'meta': cand.meta,
                            })
                            continue
                        if (re_inodes & _held_lock_inodes()) - own_lock_inodes:
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:holds_locked_file'], 'meta': cand.meta,
                            })
                            continue
                        _remove_under_root_fd(root_fd, real_root, cand.path)
                        removed_paths += 1
                        reclaimed_alloc += cand.allocated
                        if cand.kind == 'wip_run':
                            parent = cand.path.parent
                            while parent != wip_run_root and parent.is_relative_to(wip_run_root):
                                emptied_wip_parents.add(parent)
                                parent = parent.parent
                        removed.append({
                            'kind': cand.kind,
                            'target': str(cand.path),
                            'rel': cand.rel,
                            'bytes': cand.allocated,
                            'reason': 'idle_unreferenced',
                            'meta': cand.meta,
                            'result': 'removed',
                        })
                    except _ReusedDuringDelete as reused:
                        kept_out.append({
                            'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                            'bytes': cand.allocated, 'reasons': [str(reused)], 'meta': cand.meta,
                        })
                    except OSError as error:
                        errors.append(f'{cand.path}: {error}')
                    finally:
                        for fd in lock_fds:
                            os.close(fd)
                _prune_empty_wip_run(root_fd, real_root, cutoff, pins, emptied_parents=emptied_wip_parents)
            finally:
                os.close(root_fd)

        free_after = _free_bytes(cache_root) if cache_root.is_dir() else 0
        freed_df = max(0, free_after - free_before)
        return {
            'host': host,
            'role': role,
            'status': 'ok' if not errors else 'partial_error',
            'exit_code': 1 if errors else 0,
            'cache_root': str(cache_root),
            'docker_present': docker_present,
            'partial_procs': partial_procs,
            'placement_current_targets': placement_current,
            'protected_serving_containers': protected_serving,
            'warnings': warnings,
            'candidates': [],
            'kept': kept_out,
            'removed': removed,
            'errors': errors,
            'totals': {
                'reclaimable_containers': len(reclaimable_containers),
                'reclaimable_paths': len(fs_reclaimable),
                'reclaimable_bytes': sum(c.allocated for c in fs_reclaimable),
                'kept_containers': len(kept_containers),
                'kept_paths': len(fs_kept),
                'removed_containers': removed_containers,
                'removed_paths': removed_paths,
                'reclaimed_bytes_allocated': reclaimed_alloc,
                'reclaimed_bytes_df': freed_df,
            },
        }
    finally:
        if lock_file is not None:
            lock_file.close()


def run_cli_payload(payload: dict) -> None:
    result = run_host_agent(payload)
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()


if __name__ == '__main__':
    raw = sys.stdin.read()
    run_cli_payload(json.loads(raw))
