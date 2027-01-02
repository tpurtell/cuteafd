#!/usr/bin/env python3
"""Self-contained per-host GC engine and single source of truth for scripts/dev/cache-gc.

Runs either directly in-process (both single-host ``scripts/dev/cache-gc`` and
multi-host coordinator host ``raptor``) or remotely over
``ssh -T -o BatchMode=yes ... -- <host> python3 -c ...`` using only the Python
standard library so remote hosts need no synchronized CuteAFD checkout.

Single-source-of-truth guarantees:
- Pin loading/validation (``load_pin_manifest`` / ``load_host_pins``), containment,
  ``O_DIRECTORY | O_NOFOLLOW`` descriptor-bound scanning & removal (with ``st_dev``
  mount-boundary enforcement), ``cpu-gate`` ``flock`` acquisition
  (``create_if_missing=True`` + parent mtime compensation), empty ``wip-run``
  pruning, ``/proc`` liveness + live driver process extraction, ``/proc/locks``,
  and Docker inspection all live here and are shared verbatim by single-host and
  multi-host modes.

Fail-closed guarantees:
- Read-only in ``mode == "plan"``: zero Docker mutations, zero filesystem writes.
- Expected-docker hosts fail closed when the ``docker`` CLI is absent or errors.
- Never removes live serving containers (non-WIP ``cuteafd-coordinator-*`` /
  ``cuteafd-spark-expert-*``) or any WIP container with non-idle ``docker top``
  processes, active GPU compute PIDs, or active host/coordinator driver processes
  (``wip-cards.py``, ``build-process.py``, ``wip.sh``, ``run.sh``).
- Never removes ``placement-inputs/current`` or ``v4-placement-inputs/current``
  symlink targets (resolved via ``realpath`` on this host), ``by-key/*`` targets,
  ``rollout-backups/``, ``kache/``, shared stores, or active ``evidence-pins.json``
  entries (both coordinator pins and host-local pins). Unreadable/malformed
  ``current/INPUTS.json`` fails closed (``LivenessError``).
- During placement migration both store generations are read-only.
  Only a code change can lift the freeze.
  Also retain differently named builds matching a sealed set revision.
- In ``mode == "apply"``:
  - Appends and ``os.fsync()``s a ``gc.delete_intent`` JSONL row to
    ``<cache_root>/cache-gc-audit.jsonl`` BEFORE every container stop/rm and
    every path deletion (failing closed if intent durability fails), and
    immediately appends + ``os.fsync()``s a ``gc.delete_result`` row after.
  - Phase 1 uses one full inspect + ``/proc`` pass per batch and cheap targeted
    per-container re-verification (``docker inspect <64hex>`` + ``docker top`` +
    targeted ``/proc`` check) before ``docker stop`` / ``docker rm -v``.
  - Phase 2 re-queries live Docker mounts, performs a candidate-scoped ``/proc``
    check, re-validates pins, placement symlinks, ``cpu-gate`` flocks
    (``create_if_missing=True`` + parent mtime compensation), mtime, ``st_dev``,
    and reviewed-plan inodes right before every descriptor-bound removal.
"""
from __future__ import annotations

import ast
import bisect
import contextlib
from dataclasses import dataclass, field
import datetime as dt
import errno
import fcntl
import functools
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import posixpath
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import sys
import time
import tokenize

DEFAULT_DAYS = 1.0
REMOTE_CACHE_REL = 'Developer/cuteafd/peerswarm.state/caches'
AUDIT_LOG_FILE = 'cache-gc-audit.jsonl'
# Times to list and inspect all containers when one vanishes between the two commands.
DOCKER_SNAPSHOT_ATTEMPTS = 5
_NO_SUCH_OBJECT_RE = re.compile(r'(?:error: )?no such (?:object|container): (\S+)', re.IGNORECASE)
_GHOST_TOLERABLE_DOCKER_STATES = frozenset({'exited', 'dead'})

WIP_CONTAINER_RE = re.compile(
    r'^cuteafd-(coordinator|spark-expert)-wip(?:-([A-Za-z0-9][A-Za-z0-9._-]*))?$'
)
WIP_CONTAINER_SEARCH_RE = re.compile(
    r'(?<![A-Za-z0-9._-])(cuteafd-(?:coordinator|spark-expert)-wip(?:-([A-Za-z0-9][A-Za-z0-9._-]*))?)(?![A-Za-z0-9._-])'
)
SERVING_CONTAINER_RE = re.compile(r'^cuteafd-(coordinator|spark-expert)-')
GOLDEN_CONTAINER_RE = re.compile(r'^golden-([A-Za-z0-9][A-Za-z0-9._-]*)$')
GOLDEN_RUN_LABEL = 'cuteafd.golden-run'
GOLDEN_CONTAINER_MIN_AGE_HOURS = 48.0
WIP_HELPER_RE = re.compile(r'^kache-helper-[A-Za-z0-9][A-Za-z0-9._-]*$')
SLEEP_INF_RE = re.compile(r'^(?:/(?:usr/)?bin/)?sleep\s+(?:infinity|inf)$')
INIT_SHIM_COMMS = frozenset({'docker-init', 'tini', 'dumb-init'})
HEX64_RE = re.compile(r'^[0-9a-fA-F]{64}$')

# #670: lift only after rollback closes and a two-host collector owns retirement.
# Never trust a CLI flag, reviewed plan or remote payload to opt out of the freeze.
PLACEMENT_MIGRATION_FREEZE = True
PLACEMENT_STORES = ('placement-inputs', 'v4-placement-inputs')
PLACEMENT_ROOTS = frozenset((*PLACEMENT_STORES, 'placement-groups', 'placement-sets', 'qwen4moe-placement-inputs'))
PROTECTED_BUILDS = frozenset({'compiler-cache', 'codex-runs', *PLACEMENT_ROOTS})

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
    'ruff',
    'uv',
    *PLACEMENT_ROOTS,
    'rollout-backups',
})

PROTECTED_BUILD_STORES = frozenset({
    'compiler-cache',
    'codex-runs',
    *PLACEMENT_ROOTS,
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
PLACEMENT_LINK_DIRS = ('', 'by-key')
TARGET_CONTAINERS = ('targets', 'cargo-targets', 'cargo-target')
MULTIHOST_ALLOWED_TOP_DIRS = frozenset({'builds', 'wip-run', 'targets', 'cargo-targets', 'cargo-target', 'tmp'})
CLEANUP_CLASSES = ('scraps', 'build-caches', 'docker', 'logit-dumps', 'all')
LOGIT_DUMP_DEFAULT_MIN_AGE_HOURS = 72.0
LOGIT_DUMP_MIN_OLDER_THAN_HOURS = 24.0
DOCKER_GC_MIN_AGE_HOURS = 48.0
QUAL_IMAGE_MIN_AGE_HOURS = 168.0
DOCKER_GC_MAX_UNTIL_HOURS = 2_000_000  # ~228y: pre-1970 epoch & safely below Go time.Duration int64 max (~2,562,047h)
AD_HOC_CACHE_MIN_AGE_HOURS = 72.0
REMOTE_TASK_SNAPSHOT_MIN_AGE_HOURS = 72.0
LEGACY_BUILD_MIN_AGE_HOURS = 72.0
REMOTE_TMP_MIN_AGE_HOURS = 48.0
REMOTE_VAR_TMP_MIN_AGE_HOURS = 72.0
REMOTE_WORKTREE_EXTRA_MIN_AGE_HOURS = 72.0
REMOTE_UNIT_MIN_AGE_HOURS = 336.0  # 14 days
BUILD_CACHE_NOATIME_MIN_AGE_HOURS = 72.0
WORK_SCRATCH_MIN_AGE_HOURS = 24.0
WORK_DATA_SCRATCH_MIN_AGE_HOURS = 72.0
STALE_WIP_CONTAINER_WARN_HOURS = 48.0
WIP_SLOT_META_MIN_AGE_HOURS = 48.0
WORK_DATA_PROTECTED_TOP_DIRS = frozenset({
    'gc-archive',
    'host-gc',
    'host-storage',
    'remote-units',
    'operator-uploads',
    'scratch',
})
_WORK_DATA_YEAR_OR_DATE_RE = re.compile(r'^(?:19|20)[0-9]{2}(?:-[0-9]{2}-[0-9]{2})?$')
_WORK_DATA_RECEIPT_SUFFIXES = (
    '.out', '.err', '.log', '.txt', '.md',
    '.json', '.jsonl', '.csv', '.tsv',
    '.py', '.sh',
    '.sqlite', '.sqlite3', '.db',
    '.sqlite-wal', '.sqlite-shm', '.sqlite3-wal', '.sqlite3-shm', '.db-wal', '.db-shm',
    '.npz', '.npy', '.parquet',
    '.tar', '.tgz', '.tbz2', '.txz', '.tzst', '.zip',
    '.toml', '.yaml', '.yml', '.cfg', '.conf',
    '.patch', '.diff', '.bundle',
    '.html', '.svg', '.png', '.jpg', '.jpeg', '.pdf',
    '.exit', '.exit.ephemeral', '.exit.tmp', '.id',
)
_WORK_DATA_ROTATION_WRAPPER_SUFFIXES = (
    '.gz', '.zst', '.zstd', '.xz', '.bz2', '.lz4', '.old', '.bak',
)
_WORK_DATA_NUMERIC_ROTATION_RE = re.compile(r'\.[0-9]+$')
REMOTE_TMP_ALLOWED_RE = re.compile(
    r'^(?:duel(?:[-_0-9][A-Za-z0-9._-]*)?'
    r'|fitq[A-Za-z0-9._-]+'
    r'|cuteafd-[A-Za-z0-9._-]+'
    r'|nemochonk-[A-Za-z0-9._-]+'
    r'|sparkinfer-[A-Za-z0-9._-]+)$'
)
REMOTE_VAR_TMP_ALLOWED_RE = re.compile(
    r'^(?:psg(?:[-_.0-9][A-Za-z0-9._-]*)?'
    r'|claude-sweep[A-Za-z0-9._-]*'
    r'|duel(?:[-_.0-9][A-Za-z0-9._-]*)?'
    r'|cuteafd(?:[-_.0-9][A-Za-z0-9._-]*)?'
    r'|mcqcpu(?:[-_.0-9][A-Za-z0-9._-]*)?)$'
)
REMOTE_UNIT_FILE_SUFFIXES = ('.exit.ephemeral', '.exit.tmp', '.exit', '.log', '.sh')
REMOTE_UNIT_DIR_SUFFIXES = ('.claim',)
SECONDARY_ROOT_KINDS = frozenset({
    'legacy_build',
    'work_scratch',
    'work_data_scratch',
    'work_data_build_cache',
    'remote_task_snapshot',
    'remote_tmp',
    'remote_var_tmp',
    'remote_worktree_extra',
    'remote_unit',
})
_NON_ITEM_DIGIT_PREFIXES = ('sm', 'cu', 'gb', 'fp', 'bf', 'int', 'sha', 'py', 'v', 'rht', 'cuda', 'rocm', 'port', 'pid')
_EMBEDDED_ITEM_DIGIT_RE = re.compile(r'([a-z]*)([1-9][0-9]{2,4})(?=$|[^0-9])')
_WEIGHT_FILE_SUFFIXES = ('.safetensors', '.safetensors.index.json', '.gguf')
_MODEL_CHECKPOINT_NAMES = frozenset({
    'config.json',
    'cuteafd.json',
    'tokenizer.json',
    'tokenizer_config.json',
    'generation_config.json',
    'quantize_config.json',
    'model.safetensors.index.json',
})
_MODEL_CARD_NAMES = frozenset({'README.md', 'readme.md'})
_SPARKNEST_SEAL_NAMES = frozenset({
    'PROGRAMS.json',
    'INPUTS.json',
    'ACTIVE.json',
})
_TASK_JOB_ARTIFACT_SUFFIXES = ('.exit', '.exit.ephemeral')
_CONTENT_MARKER_SCAN_MAX_DEPTH = 4
_CONTENT_MARKER_SCAN_MAX_ENTRIES = 200_000
_BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_DEPTH = 16
_BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_ENTRIES = 500_000
KEPT_MEASURE_BUDGET_SECS = 20.0
KEPT_MEASURE_MAX_ENTRIES = 200_000
BUILD_CACHE_DIR_NAMES = ('sccache', 'jit', 'cargo-home', 'cargo-home-x86_64', 'export-cache')
CARGO_PACKAGE_CACHE_LOCKS = ('.package-cache', '.package-cache-mutate')
CARGO_HOME_ARCH_DIRS = frozenset({'x86_64', 'aarch64', 'arm64'})
CARGO_HOME_CONTENT_DIRS = frozenset({'registry', 'git'})
GC_TRASH_PREFIX = '.gc-trash-'
GC_TRASH_SWEEP_AGE_SECS = 1800.0
LAYOUT_CHILDREN = ('bin', 'lib', 'share')

CPU_GATE_TASK_LOCK = '.cpu-gate.lock'
WIP_BUILD_LOCK = '.build.lock'
WIP_CARDS_LOCK = '.wip-cards.lock'
SUPERSEDED_ITEM_QUIET_SECS = 12.0 * 3600.0
COMMIT_SCOPED_SOURCE_RE = re.compile(r'^source-([A-Za-z0-9][A-Za-z0-9_.-]*)-([0-9a-f]{12})$')
_WIP_SLOT_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
_WIP_INST_NAME_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
_SHA40_LOWER_RE = re.compile(r'^[0-9a-f]{40}$')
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
_HEX_TOKEN_RE = re.compile(r'(?<![0-9a-f])[0-9a-f]{8,40}(?![0-9a-f])')

_O_PATH = getattr(os, 'O_PATH', 0)
_O_CLOEXEC = getattr(os, 'O_CLOEXEC', 0)
_O_NOATIME = getattr(os, 'O_NOATIME', 0)
_ROOT_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | _O_CLOEXEC
_DIR_OPEN_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
_PATH_DIR_OPEN_FLAGS = (_O_PATH or os.O_RDONLY) | os.O_DIRECTORY | os.O_NOFOLLOW | _O_CLOEXEC
_PATH_FILE_OPEN_FLAGS = (_O_PATH or os.O_RDONLY) | os.O_NOFOLLOW | os.O_NONBLOCK | _O_CLOEXEC
_LOCK_OPEN_FLAGS = os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC
_LOCK_OPEN_RDONLY_FLAGS = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC
_LOCK_CREATE_FLAGS = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NONBLOCK | os.O_NOFOLLOW | _O_CLOEXEC
_PROC_MOUNTINFO_PATH = '/proc/self/mountinfo'
_PROC_MOUNTS_PATH = '/proc/mounts'
_PROC_NET_UNIX_PATH = '/proc/net/unix'
_MOUNT_OCTAL_RE = re.compile(r'\\([0-7]{3})')
RELATIME_ATIME_LAG_SECS = 86400.0

_DRIVER_FLAGS = frozenset({'--wip', '--slot', '--wip-instance', '--instance', '--container', '--task'})
_DRIVER_ENV_STRICT = frozenset({
    'WIP_INSTANCE', 'WIP_SLOT', 'WIP_ROOT',
    'CUTEAFD_WIP_INSTANCE', 'CUTEAFD_WIP_SLOT', 'CUTEAFD_WIP_ROOT',
})
_DRIVER_HINTS = (
    'wip-cards', 'build-process', 'wip.sh', 'run.sh', 'golden-run',
    'cuteafd', 'peerswarm', 'docker', 'release-common',
)
_WIP_PATH_SEGMENT_RE = re.compile(
    r'/(?:builds/wip-([A-Za-z0-9][A-Za-z0-9._-]*)|wip-run/([A-Za-z0-9][A-Za-z0-9._-]*)|kache-helper-([A-Za-z0-9][A-Za-z0-9._-]*))(?:/|$)'
)
_SSHD_SESSION_RE = re.compile(
    rb'sshd(?:-session)?:\s+[^@\s]+(?:'
    rb'@(?:notty|pts/[0-9]+)(?:,(?:notty|pts/[0-9]+))*'
    rb'|\s+\[(?:priv|net|accepted)\])'
)
_SNAP_CONFINE_BIN_RE = re.compile(
    rb'^(?:/snap/(?:snapd|core)/(?:current|[0-9]+))?/usr/(?:lib|libexec)/snapd/snap-confine$'
)
_SNAP_UPDATE_NS_BIN_RE = re.compile(
    rb'^(?:(?:/snap/(?:snapd|core)/(?:current|[0-9]+))?/usr/(?:lib|libexec)/snapd/)?snap-update-ns$'
)
_SNAP_CGROUP_RE = re.compile(
    r'/snap\.[A-Za-z0-9][A-Za-z0-9._-]*\.(?:service|scope)(?:\s|$)'
)
_DOCKER_CGROUP_RE = re.compile(r'/(?:docker-[0-9a-f]{64}\.scope|docker/[0-9a-f]{64})')
REASON_KEY_RE = re.compile(r'^[a-z][a-z0-9_]{0,63}$')
_NON_KEY_CHAR_RE = re.compile(r'[^a-z0-9_]+')


def _reason_to_key(reason: str) -> str:
    """Normalize any human-readable kept reason string to snake_case ASCII matching ^[a-z][a-z0-9_]{0,63}$."""
    raw = str(reason or '').strip()
    if not raw:
        return 'unknown_reason'
    low = raw.lower()
    if low.startswith('rechecked:'):
        inner = _reason_to_key(raw[len('rechecked:'):])
        key = f'rechecked_{inner}'[:64].rstrip('_')
        return key if REASON_KEY_RE.fullmatch(key) else 'rechecked_protected'
    if low.startswith('locked by active cpu-gate'):
        return 'locked_by_active_cpu_gate'
    if low.startswith('locked by active wip build'):
        return 'locked_by_active_wip_build'
    if low.startswith('locked by active wip-cards'):
        return 'locked_by_active_wip_cards'
    if low.startswith('protected:'):
        body = raw[len('protected:'):].split('(', 1)[0].strip().lower()
        slug = _NON_KEY_CHAR_RE.sub('_', body).strip('_')
        key = f'protected_{slug}'[:64].rstrip('_') if slug else 'protected'
        return key if REASON_KEY_RE.fullmatch(key) else 'protected'
    if low.startswith('reused by active '):
        return 'reused_during_delete'
    if low.startswith('directory owned by uid '):
        return 'directory_not_writable'
    if low.startswith('refusing symlink'):
        return 'refusing_symlink'
    if low.startswith('cannot open lock file') or low.startswith('cannot create lock file') or low.startswith('cannot probe lock file') or low.startswith('cannot lock file'):
        return 'lock_file_error'
    if low.startswith('unreadable lock file'):
        return 'unreadable_lock_file'
    if low.startswith('non-regular lock file'):
        return 'non_regular_lock_file'
    if low.startswith('path escapes') or low.startswith('path resolves outside') or low.startswith('path is outside'):
        return 'path_containment_refused'
    # Take the structured token before ':' or '(' (or whitespace if a plain identifier).
    head = raw.split(':', 1)[0].split('(', 1)[0].strip().lower()
    key = _NON_KEY_CHAR_RE.sub('_', head).strip('_')
    if not key:
        key = 'unknown_reason'
    if not key[0].isalpha():
        key = f'r_{key}'
    key = key[:64].rstrip('_')
    return key if REASON_KEY_RE.fullmatch(key) else 'unknown_reason'


def _reason_keys(reasons: list[str] | tuple[str, ...]) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for r in reasons:
        k = _reason_to_key(r)
        if k not in seen:
            seen.add(k)
            keys.append(k)
    return keys


def _attach_reason_keys(kept_items: list[dict]) -> list[dict]:
    out: list[dict] = []
    for item in kept_items:
        if isinstance(item, dict):
            reasons = list(item.get('reasons') or [])
            out.append({**item, 'reason_keys': _reason_keys(reasons)})
        else:
            out.append(item)
    return out


class PinError(ValueError):
    """Raised when ROOT/evidence-pins.json exists but cannot be safely validated."""


class LivenessError(RuntimeError):
    """Raised when liveness/placement metadata cannot be safely read (fail closed)."""


class _ReusedDuringDelete(Exception):
    """Raised when a concurrent cpu-gate re-entered a task dir right before final rmdir."""


@dataclass(frozen=True)
class EvidencePin:
    written_path: Path
    path: Path
    protected_paths: tuple
    rel: str
    owner: str
    expires: dt.date
    reason: str
    status: str  # 'active' | 'expiring_soon' | 'grace' | 'expired'
    protection_ends_utc: str
    protected_through_utc: str
    exists: bool

    @property
    def protecting(self) -> bool:
        return self.status in ('active', 'expiring_soon', 'grace')


@dataclass(frozen=True)
class PinManifest:
    path: Path
    found: bool
    pins: tuple
    now_utc: dt.datetime

    @property
    def active(self) -> list:
        """All pins currently protecting evidence (active, expiring_soon, and grace)."""
        return [pin for pin in self.pins if pin.protecting]

    @property
    def expired(self) -> list:
        """Pins whose protection (including grace window) has ended."""
        return [pin for pin in self.pins if not pin.protecting]

    @property
    def missing_targets(self) -> list:
        """Protecting pins whose target path does not currently exist on disk."""
        return [pin for pin in self.pins if pin.protecting and not pin.exists]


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
class Candidate:
    path: Path
    kind: str
    newest: float = 0.0
    allocated: int = 0
    inodes: set = field(default_factory=set)
    reason: str = ''
    newest_mtime: float = 0.0
    newest_atime: float = 0.0
    stopped_early: bool = False


@dataclass
class Environment:
    """What protects a path: mount sources, process-referenced paths, held lock inodes, active pins."""
    mounts: list = field(default_factory=list)
    busy: list = field(default_factory=list)
    held_inodes: set = field(default_factory=set)
    pins: list = field(default_factory=list)
    stopped_mounts: list = field(default_factory=list)
    container_refs: list = field(default_factory=list)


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
    is_golden: bool = False
    golden_slug: str = ''
    working_dir: str = ''
    image_id: str = ''
    image_ref: str = ''
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class FsCandidate:
    path: Path
    rel: str
    kind: str
    newest: float = 0.0
    allocated: int = 0
    inodes: set[int] = field(default_factory=set)
    inode_id: tuple[int, int] | None = None
    reasons: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    reason: str = 'idle_unreferenced'
    root_path: Path | None = None


# ------------------------- Core Time, Path, Logging & Audit Helpers -------------------------


def log(message: str) -> None:
    print(f'cache-gc: {message}', file=sys.stderr, flush=True)


def utc_now(now_utc=None) -> dt.datetime:
    if now_utc is None:
        return dt.datetime.now(dt.timezone.utc)
    if now_utc.tzinfo is None:
        raise ValueError('now_utc must be timezone-aware')
    return now_utc.astimezone(dt.timezone.utc)


def utc_stamp(now_utc=None) -> str:
    return utc_now(now_utc).strftime('%Y-%m-%dT%H:%M:%SZ')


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


@functools.lru_cache(maxsize=65536)
def real(path) -> Path:
    return Path(os.path.realpath(path))


_real = real


def related(a: Path, b: Path) -> bool:
    """True when a and b are the same path or one contains the other."""
    return inside(a, b) or inside(b, a)


_related = related


def inside(path: Path, root: Path) -> bool:
    if isinstance(path, Path) and isinstance(root, Path):
        ps = os.fspath(path)
        rs = os.fspath(root)
        if ps == rs:
            return True
        if ps and rs and not ps.startswith('//') and not rs.startswith('//'):
            if rs == '/':
                return ps[0] == '/'
            if rs == '.':
                return ps[0] != '/'
            n = len(rs)
            return len(ps) > n and ps[n] == '/' and ps.startswith(rs)
    return path == root or path.is_relative_to(root)


_inside = inside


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


def free_bytes(path: Path) -> int:
    info = os.statvfs(path)
    return int(info.f_bavail * info.f_frsize)


def _free_bytes_safe(path: Path) -> int:
    try:
        return free_bytes(path)
    except OSError:
        return 0


def gib(value: int | float) -> str:
    return f'{value / (1 << 30):.1f} GiB'


def _fsync_dir(dir_path: Path) -> None:
    """Fsync a directory descriptor (best-effort only if filesystem rejects dir fsync)."""
    fd = os.open(dir_path, _ROOT_OPEN_FLAGS)
    try:
        os.fsync(fd)
    except OSError as error:
        if error.errno not in (errno.EINVAL, errno.EROFS, errno.EBADF):
            raise
    finally:
        os.close(fd)


def append_jsonl_fsync(audit_path: Path, rows: list[dict], *, fsync_parent_on_create: bool = True) -> None:
    """Append JSONL row(s) with O_APPEND | O_CREAT | O_NOFOLLOW and fsync before returning."""
    if not rows:
        return
    existed = True
    try:
        st_pre = os.lstat(audit_path)
        if stat.S_ISLNK(st_pre.st_mode) or not stat.S_ISREG(st_pre.st_mode):
            raise OSError(errno.EINVAL, f'audit log is not a regular file: {audit_path}')
    except FileNotFoundError:
        existed = False
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW | _O_CLOEXEC
    fd = os.open(audit_path, flags, 0o644)
    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode):
            raise OSError(errno.EINVAL, f'audit log fd is not a regular file: {audit_path}')
        payload = ''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows).encode('utf-8')
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, f'short write to {audit_path}')
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    if not existed and fsync_parent_on_create:
        _fsync_dir(audit_path.parent)


def append_gc_log(root: Path, line: str, *, do_fsync: bool = False) -> None:
    """Append one summary or ABORTED line to ROOT/cache-gc.log."""
    log_path = root / 'cache-gc.log'
    try:
        with open(log_path, 'a', encoding='utf-8') as stream:
            stream.write(line + '\n')
            stream.flush()
            if do_fsync:
                os.fsync(stream.fileno())
    except OSError as error:
        log(f'could not append to {log_path}: {error}')


def format_aborted_summary(reason: str, *, exit_code: int = 2, deleted: int = 0, total: int = 0,
                           deleted_allocated: int = 0, freed: int = 0, kept: int = 0, errors: int = 0,
                           now_utc=None, prefix: str = '') -> str:
    label = f'{prefix} ' if prefix else ''
    return (f'{utc_stamp(now_utc)} {label}ABORTED exit={exit_code} '
            f'deleted={deleted}/{total} deleted_allocated={deleted_allocated} B ({gib(deleted_allocated)}) '
            f'freed={gib(freed)} (df) kept={kept} errors={errors} reason={reason}')


def abort_run(root: Path, reason: str, *, log_fn=log, log_suffix: str = 'deleting nothing',
              dry_run: bool = False, before: int | None = None, deleted: int = 0, total: int = 0,
              deleted_allocated: int = 0, kept: int = 0, errors: int = 0, kept_lines=(), now_utc=None,
              prefix: str = '', exit_code: int = 2) -> int:
    """Shared early-abort handler across cache-gc and prune-placement-inputs."""
    log_fn(f'{reason}; {log_suffix}')
    for line in kept_lines:
        print(line)
    if not dry_run:
        freed = (free_bytes(root) - before) if before is not None else 0
        aborted = format_aborted_summary(
            reason, exit_code=exit_code, deleted=deleted, total=total,
            deleted_allocated=deleted_allocated, freed=freed, kept=kept, errors=errors,
            now_utc=now_utc, prefix=prefix,
        )
        print(aborted)
        append_gc_log(root, aborted, do_fsync=True)
    return exit_code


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
    if rel_parts[0] in ('kache', 'kache-helper'):
        return True
    if rel_parts[0] == 'builds' and len(rel_parts) == 2 and rel_parts[1] in PROTECTED_BUILD_STORES:
        return True
    if len(rel_parts) == 1 and rel_parts[0] in SHARED_CACHE_STORES:
        return True
    return False


# ------------------------- Single Shared Evidence Pin Loader -------------------------


def pin_matches(path: Path, pin: EvidencePin) -> bool:
    """True when candidate path (lexical or resolved) matches any protected path of pin."""
    lexical = real(path.parent) / path.name
    target = real(path)
    return any(related(target, protected) or related(lexical, protected)
               for protected in pin.protected_paths)


def pin_protection_reason(path: Path, pins) -> str:
    """Human-readable pin protection reason for path, or '' when unprotected."""
    for pin in pins:
        if pin_matches(path, pin):
            state = 'grace' if pin.status == 'grace' else 'active'
            return (f'pinned by {pin.owner} until {pin.expires.isoformat()} '
                    f'({state}, protected until {pin.protection_ends_utc}): {pin.reason}')
    return ''


def _reject_duplicate_json_keys(pairs, source=PINS_FILE):
    result = {}
    for key, value in pairs:
        if key in result:
            raise PinError(f'duplicate JSON key {key!r} in {source}')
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


def _resolve_pin_path(root: Path, posix: PurePosixPath, raw_path: str, index: int):
    top = posix.parts[0]
    try:
        real_root = real(root)
        real_top = real(real_root / top)
    except OSError as error:
        raise PinError(f'pins[{index}].path cannot resolve cache root: {error}') from error
    if not inside(real_top, real_root) or real_top == real_root:
        raise PinError(f'pins[{index}].path base directory {top}/ escapes cache root')
    written = real_top.joinpath(*posix.parts[1:])
    protected = [written]
    cur = real_top
    for offset, part in enumerate(posix.parts[1:], start=1):
        cur = cur / part
        try:
            resolved_cur = real(cur)
        except OSError as error:
            raise PinError(f'pins[{index}].path cannot resolve {raw_path!r}: {error}') from error
        if not inside(resolved_cur, real_top) or resolved_cur == real_top:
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
        resolved = real(cur)
    except OSError as error:
        raise PinError(f'pins[{index}].path cannot resolve {raw_path!r}: {error}') from error
    if not inside(resolved, real_top) or resolved == real_top:
        raise PinError(f'pins[{index}].path resolves outside {top}/: {raw_path!r}')
    if resolved not in protected:
        protected.append(resolved)
    try:
        os.stat(written)
        exists = True
    except (FileNotFoundError, NotADirectoryError):
        exists = False
    except OSError as error:
        raise PinError(f'pins[{index}].path cannot stat {raw_path!r}: {error}') from error
    return written, resolved, tuple(protected), exists


def _read_pin_manifest_bytes(root: Path):
    """Single shared non-blocking manifest reader used by cache-gc, --check-pins, multi-host, and prune-placement-inputs."""
    pins_path = root / PINS_FILE
    try:
        os.lstat(pins_path)
    except FileNotFoundError:
        return pins_path, None
    except OSError as error:
        raise PinError(f'cannot stat {PINS_FILE}: {error}') from error
    try:
        real_root = real(root)
        resolved_manifest = real(pins_path)
    except OSError as error:
        raise PinError(f'cannot resolve {PINS_FILE}: {error}') from error
    if not inside(resolved_manifest, real_root) or resolved_manifest == real_root:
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
    return pins_path, raw_bytes


def load_pin_manifest(root, *, now_utc=None, today=None) -> PinManifest:
    """Load and strictly validate ROOT/evidence-pins.json; return PinManifest."""
    root = Path(root)
    if today is not None:
        today_utc = today
        now_dt = (utc_now(now_utc) if now_utc is not None
                  else dt.datetime(today.year, today.month, today.day, tzinfo=dt.timezone.utc))
        if now_dt.date() != today_utc:
            now_dt = dt.datetime(today.year, today.month, today.day, tzinfo=dt.timezone.utc)
    else:
        now_dt = utc_now(now_utc)
        today_utc = now_dt.date()
    pins_path, raw_bytes = _read_pin_manifest_bytes(root)
    if raw_bytes is None:
        return PinManifest(path=pins_path, found=False, pins=(), now_utc=now_dt)
    try:
        text = raw_bytes.decode('utf-8')
        data = json.loads(text, object_pairs_hook=_reject_duplicate_json_keys)
    except PinError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as error:
        raise PinError(f'cannot read/parse {PINS_FILE}: {error}') from error
    if not isinstance(data, dict):
        raise PinError(f'{PINS_FILE} root must be a JSON object')
    unknown_top = set(data.keys()) - {'schema', 'pins'}
    if unknown_top or 'schema' not in data or 'pins' not in data:
        raise PinError(f'{PINS_FILE} must contain exactly keys "schema" and "pins"')
    if type(data['schema']) is not int or data['schema'] != 1:
        raise PinError(f'{PINS_FILE} unsupported schema: {data["schema"]!r} (expected 1)')
    entries = data['pins']
    if not isinstance(entries, list):
        raise PinError(f'{PINS_FILE} "pins" must be a JSON array')
    max_expires = today_utc + dt.timedelta(days=PIN_MAX_TTL_DAYS)
    try:
        real_root = real(root)
    except OSError as error:
        raise PinError(f'cannot resolve cache root: {error}') from error
    pins = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise PinError(f'pins[{index}] must be a JSON object')
        keys = set(entry.keys())
        if keys != PIN_REQUIRED_KEYS:
            missing = sorted(PIN_REQUIRED_KEYS - keys)
            extra = sorted(keys - PIN_REQUIRED_KEYS)
            raise PinError(f'pins[{index}] keys mismatch (missing={missing}, extra={extra})')
        raw_expires = entry['expires']
        if not isinstance(raw_expires, str):
            raise PinError(f'pins[{index}].expires must be YYYY-MM-DD: {raw_expires!r}')
        try:
            raw_expires.encode('utf-8')
        except UnicodeEncodeError as error:
            raise PinError(f'pins[{index}].expires contains invalid UTF-8 surrogate characters') from error
        if not PIN_DATE_RE.fullmatch(raw_expires):
            raise PinError(f'pins[{index}].expires must be YYYY-MM-DD: {raw_expires!r}')
        try:
            expires = dt.date.fromisoformat(raw_expires)
        except ValueError as error:
            raise PinError(f'pins[{index}].expires is not a valid calendar date: {raw_expires!r}') from error
        if expires > max_expires:
            raise PinError(
                f'pins[{index}].expires exceeds maximum TTL of {PIN_MAX_TTL_DAYS} days '
                f'from UTC today ({today_utc.isoformat()}): {raw_expires!r} '
                f'(max {max_expires.isoformat()}; renew with a new entry and reason when needed)'
            )
        grace_last_day = expires + dt.timedelta(days=PIN_GRACE_DAYS)
        protection_end_day = grace_last_day + dt.timedelta(days=1)
        protection_ends_utc = f'{protection_end_day.isoformat()}T00:00:00Z'
        protected_through_utc = f'{grace_last_day.isoformat()}T23:59:59Z'
        days_until_expiry = (expires - today_utc).days
        if days_until_expiry > PIN_WARN_DAYS - 1:
            status = 'active'
        elif days_until_expiry >= 0:
            status = 'expiring_soon'
        elif today_utc <= grace_last_day:
            status = 'grace'
        else:
            status = 'expired'
        owner = _validate_pin_text(entry['owner'], 'owner', index)
        reason = _validate_pin_text(entry['reason'], 'reason', index)
        posix, rel = _validate_pin_path_syntax(entry['path'], index)
        if status == 'expired':
            written = real_root.joinpath(*posix.parts)
            resolved = written
            protected_paths = ()
            exists = False
        else:
            written, resolved, protected_paths, exists = _resolve_pin_path(root, posix, entry['path'], index)
        pins.append(EvidencePin(
            written_path=written,
            path=resolved,
            protected_paths=protected_paths,
            rel=rel,
            owner=owner,
            expires=expires,
            reason=reason,
            status=status,
            protection_ends_utc=protection_ends_utc,
            protected_through_utc=protected_through_utc,
            exists=exists,
        ))
    return PinManifest(path=pins_path, found=True, pins=tuple(pins), now_utc=now_dt)


def load_pins(root, today=None, *, now_utc=None):
    """Compatibility wrapper returning (protecting_pins, expired_pins)."""
    manifest = load_pin_manifest(root, now_utc=now_utc, today=today)
    return manifest.active, manifest.expired


def report_pins(manifest: PinManifest, emit=log):
    """Log manifest status, every pin's resolved target & UTC end time, and warnings."""
    if not manifest.found:
        emit(f'evidence pin manifest: {manifest.path} (not found; no pins active)')
        return
    today_utc = manifest.now_utc.date()
    n_active = sum(1 for p in manifest.pins if p.status == 'active')
    n_warn = sum(1 for p in manifest.pins if p.status == 'expiring_soon')
    n_grace = sum(1 for p in manifest.pins if p.status == 'grace')
    n_expired = len(manifest.expired)
    n_missing = len(manifest.missing_targets)
    emit(f'evidence pin manifest: {manifest.path} (found; utc_now={utc_stamp(manifest.now_utc)}, '
         f'active={n_active}, expiring_soon={n_warn}, grace={n_grace}, expired={n_expired}, '
         f'missing_targets={n_missing})')
    for pin in manifest.pins:
        exists_text = 'exists' if pin.exists else 'MISSING'
        if pin.status == 'active':
            emit(f'evidence pin [active]: {pin.rel} (resolved={pin.path}, owner={pin.owner}, '
                 f'expires={pin.expires.isoformat()}, protection_ends_utc={pin.protection_ends_utc}, '
                 f'through={pin.protected_through_utc}, target={exists_text}: {pin.reason})')
        elif pin.status == 'expiring_soon':
            days_left = (pin.expires - today_utc).days
            emit(f'WARNING: evidence pin [expiring_soon, {days_left}d until expiry]: {pin.rel} '
                 f'(resolved={pin.path}, owner={pin.owner}, expires={pin.expires.isoformat()}, '
                 f'protection_ends_utc={pin.protection_ends_utc}, through={pin.protected_through_utc}, '
                 f'target={exists_text}: {pin.reason})')
        elif pin.status == 'grace':
            grace_day = (today_utc - pin.expires).days
            emit(f'WARNING: evidence pin [grace, day {grace_day}/{PIN_GRACE_DAYS}]: {pin.rel} '
                 f'(resolved={pin.path}, owner={pin.owner}, expires={pin.expires.isoformat()}, '
                 f'protection_ends_utc={pin.protection_ends_utc}, through={pin.protected_through_utc}, '
                 f'target={exists_text}: {pin.reason})')
        else:
            emit(f'expired evidence pin (not protecting): {pin.rel} (owner={pin.owner}, '
                 f'expired={pin.expires.isoformat()}, protection_ended_utc={pin.protection_ends_utc}; '
                 f'please remove expired entry from {PINS_FILE}: {pin.reason})')
        if pin.protecting and not pin.exists:
            emit(f'WARNING: evidence pin target does not exist on disk: {pin.rel} '
                 f'(resolved={pin.path}, owner={pin.owner}, expires={pin.expires.isoformat()}, '
                 f'protection_ends_utc={pin.protection_ends_utc})')


def check_pins(root: Path, *, now_utc=None) -> int:
    """Validate ROOT/evidence-pins.json read-only and print every pin's status."""
    root = Path(root)
    if not root.is_dir():
        print(f'evidence pin manifest: {root / PINS_FILE} (cache root does not exist; no pins active)')
        return 0
    real.cache_clear()
    try:
        manifest = load_pin_manifest(root, now_utc=now_utc)
    except (PinError, OSError) as error:
        log(f'invalid evidence pin manifest ({root / PINS_FILE}): {error}')
        return 2
    report_pins(manifest, emit=print)
    return 0


def load_host_pins(root: Path, now_dt: dt.datetime, coordinator_pins: list[dict]) -> list[PinEntry]:
    """Load host-local evidence-pins.json via load_pin_manifest() and merge coordinator active pins."""
    merged: list[PinEntry] = []
    if root.is_dir():
        manifest = load_pin_manifest(root, now_utc=now_dt)
        for pin in manifest.active:
            merged.append(PinEntry(
                rel=pin.rel,
                protected_paths=tuple(pin.protected_paths),
                owner=pin.owner,
                expires=pin.expires.isoformat(),
                status=pin.status,
                protection_ends_utc=pin.protection_ends_utc,
                reason=pin.reason,
                source='host',
            ))

    seen_rels = {p.rel for p in merged}
    for idx, cp in enumerate(coordinator_pins):
        rel = cp.get('rel', '')
        if not rel or rel in seen_rels:
            continue
        posix, norm_rel = _validate_pin_path_syntax(rel, idx)
        if root.is_dir():
            _w, _r, protected, _e = _resolve_pin_path(root, posix, rel, idx)
        else:
            protected = (root.joinpath(*posix.parts),)
        merged.append(PinEntry(
            rel=norm_rel,
            protected_paths=tuple(protected),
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
    lexical = real(path.parent) / path.name if path.parent.exists() else path
    target = real(path) if path.exists() else path
    for pin in pins:
        if any(related(target, prot) or related(lexical, prot) for prot in pin.protected_paths):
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


# ------------------------- Process, Driver, Lock, GPU & Docker Probes -------------------------


def path_tokens(text: str):
    """Absolute paths in NUL/whitespace-separated text, including VAR=/a:/b lists and --opt=/a."""
    for token in text.replace('\0', ' ').split():
        for piece in token.replace('=', ':').split(':'):
            if piece.startswith('/'):
                yield piece


def _read_proc_state_and_ppid(proc: Path) -> tuple[str, int | None]:
    try:
        raw = (proc / 'stat').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return '', None
    rparen = raw.rfind(')')
    if rparen < 0:
        return '', None
    rest = raw[rparen + 2:].split()
    state = rest[0] if rest else ''
    ppid = int(rest[1]) if len(rest) >= 2 and rest[1].isdigit() else None
    return state, ppid


def _proc_owner_uid(proc: Path) -> int | None:
    try:
        return proc.stat().st_uid
    except OSError:
        return None


def _read_proc_status_uids_and_caps(
    proc: Path,
) -> tuple[tuple[int, int, int, int] | None, int | None]:
    """Read (Uid=(ruid, euid, suid, fsuid), CapPrm) from /proc/<pid>/status."""
    try:
        text = (proc / 'status').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None, None
    uids: tuple[int, int, int, int] | None = None
    cap_prm: int | None = None
    for line in text.splitlines():
        if line.startswith('Uid:'):
            parts = line.split()[1:]
            if len(parts) >= 4 and all(p.isdigit() for p in parts[:4]):
                uids = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))
        elif line.startswith('CapPrm:'):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    cap_prm = int(parts[1], 16)
                except ValueError:
                    pass
        if uids is not None and cap_prm is not None:
            break
    return uids, cap_prm


def _is_non_same_euid_proc(proc: Path, my_uid: int) -> bool:
    """True when /proc/<pid> owner or status effective UID differs from my_uid (e.g. setuid-root)."""
    owner_uid = _proc_owner_uid(proc)
    if owner_uid is not None and owner_uid != my_uid:
        return True
    uids, _cap_prm = _read_proc_status_uids_and_caps(proc)
    if uids is not None and uids[1] != my_uid:
        return True
    return False


def _has_elevated_status_creds(proc: Path) -> bool:
    """True when /proc/<pid>/status shows root euid/suid or non-zero permitted capabilities."""
    uids, cap_prm = _read_proc_status_uids_and_caps(proc)
    if uids is not None and (uids[1] == 0 or uids[2] == 0):
        return True
    if cap_prm is not None and cap_prm != 0:
        return True
    return False


def _read_parent_comm(
    ppid: int,
    proc_root: Path,
    comm_cache: dict[int, str],
) -> str:
    pcomm = comm_cache.get(ppid)
    if pcomm is None:
        try:
            pcomm = (proc_root / str(ppid) / 'comm').read_text(encoding='utf-8', errors='replace').strip()
        except OSError:
            pcomm = ''
        if pcomm:
            comm_cache[ppid] = pcomm
    return pcomm


_SSH_AGENT_BINS = frozenset({b'ssh-agent', b'/usr/bin/ssh-agent', b'/bin/ssh-agent', b'/usr/local/bin/ssh-agent'})
_TMUX_BINS = frozenset({b'tmux', b'/usr/bin/tmux', b'/bin/tmux', b'/usr/local/bin/tmux'})
_TMUX_SUBCMDS = {
    **dict.fromkeys((b'new', b'new-session'), (b'AdDEPX', b'ceFfnstxy')),
    **dict.fromkeys((b'attach', b'attach-session', b'a', b'at'), (b'dErx', b'cft')),
}


def _consume_short_opts(
    argv: list[bytes], start: int, flag_opts: bytes, value_opts: bytes, *, allow_sep: bool = True,
) -> tuple[int, bytes, bool] | None:
    """Advance past POSIX short-option clusters starting at argv[start]."""
    idx, seen = start, bytearray()
    while idx < len(argv):
        arg = argv[idx]
        if allow_sep and arg == b'--':
            return idx + 1, bytes(seen), True
        if not arg.startswith(b'-') or arg == b'-':
            break
        for pos in range(1, len(arg)):
            ch = arg[pos:pos + 1]
            if ch in flag_opts:
                seen.extend(ch)
            elif ch in value_opts:
                seen.extend(ch)
                if pos + 1 == len(arg):
                    idx += 1
                    if idx >= len(argv):
                        return None
                break
            else:
                return None
        idx += 1
    return idx, bytes(seen), False


def _is_known_ssh_agent_argv(nonempty: list[bytes]) -> bool:
    """Allowlist genuine ssh-agent daemons and ssh-agent wrappers around tmux sessions."""
    if not nonempty or nonempty[0] not in _SSH_AGENT_BINS:
        return False
    if (parsed := _consume_short_opts(nonempty, 1, b'cDdTsU', b'aEOPt')) is None:
        return False
    idx, seen, saw_sep = parsed
    if idx == len(nonempty):
        return not saw_sep
    if any(ch in seen for ch in b'cDds') or nonempty[idx] not in _TMUX_BINS:
        return False
    if (tmux_client := _consume_short_opts(nonempty, idx + 1, b'2CDhlNuVv', b'fLST')) is None:
        return False
    tidx, _, tmux_sep = tmux_client
    if tidx == len(nonempty):
        return not tmux_sep
    sub_spec = _TMUX_SUBCMDS.get(nonempty[tidx])
    sub = _consume_short_opts(nonempty, tidx + 1, *sub_spec, allow_sep=False) if sub_spec else None
    return sub is not None and sub[0] == len(nonempty)


def _known_non_dumpable_infra_proc(
    proc: Path,
    comm: str,
    argv: list[bytes],
    proc_root: Path,
    comm_cache: dict[int, str],
) -> bool:
    """Allowlist ONLY known non-dumpable user infrastructure daemons that never touch build caches."""
    nonempty = [a for a in argv if a]
    if comm == 'ssh-agent' and _is_known_ssh_agent_argv(nonempty):
        return True
    if comm == 'gpg-agent' and nonempty and nonempty[0] in (b'/usr/bin/gpg-agent', b'gpg-agent'):
        if b'--supervised' in nonempty or b'--daemon' in nonempty:
            return True
    if nonempty:
        if nonempty[:2] in ([b'/usr/lib/systemd/systemd', b'--user'], [b'/lib/systemd/systemd', b'--user']):
            return True
        if nonempty[0] == b'(sd-pam)':
            return True
        if comm in ('sshd-session', 'sshd') and _SSHD_SESSION_RE.fullmatch(nonempty[0].strip()) is not None:
            return True
        if comm == 'dbus-daemon' and b'--session' in nonempty:
            return True
        if comm in ('ping', 'ping6') and nonempty[0] in (
            b'ping', b'/usr/bin/ping', b'/bin/ping', b'ping6', b'/usr/bin/ping6', b'/bin/ping6',
        ):
            return True
        if comm == 'sparknestd' and any(b'sparknest' in a for a in nonempty):
            return True
        if any(b'libexec/sparknest/sparknest-hf-fetch' in a for a in nonempty):
            return True
        if (b'/Cellar/hf/' in nonempty[0]
                and any(b'multiprocessing.resource_tracker' in a for a in nonempty)):
            return True
    # Children of sparknestd (e.g. sparknest-hf-fetch & multiprocessing resource_tracker) share its cgroup
    # and inherit non-dumpable bit even after reparenting.
    # Processes inside Docker container cgroups (docker-<64hex>.scope) often run non-dumpable after
    # `docker exec` privilege drop; their host visibility is strictly bounded by container bind mounts
    # and active processes which are already fail-closed governed by `docker inspect` + `docker top`.
    cg_text = ''
    try:
        cg_text = (proc / 'cgroup').read_text(encoding='utf-8', errors='replace')
        if 'sparknestd' in cg_text or _DOCKER_CGROUP_RE.search(cg_text) is not None:
            return True
    except OSError:
        pass
    in_snap_cgroup = _SNAP_CGROUP_RE.search(cg_text) is not None
    _st, direct_ppid = _read_proc_state_and_ppid(proc)

    # OpenSSH privilege-separated user worker (`sshd` / `sshd-session`): before channel open and during
    # disconnect teardown (`session_proctitle` -> `sshd: <user>`), cmdline lacks any `@<channel>` suffix.
    # Kernel-verify a genuine privsep worker by checking that its direct parent is root-owned `sshd`/`sshd-session`,
    # while explicitly refusing active non-tty/pts channels such as `@internal-sftp` (which can write files).
    if comm in ('sshd-session', 'sshd') and direct_ppid and direct_ppid > 1:
        title0 = nonempty[0].strip() if nonempty else b''
        if b'internal-sftp' not in title0 and b'@' not in title0:
            parent_proc = proc_root / str(direct_ppid)
            if _proc_owner_uid(parent_proc) == 0:
                if _read_parent_comm(direct_ppid, proc_root, comm_cache) in ('sshd', 'sshd-session'):
                    return True

    # Ubuntu snapd confinement helpers (`snap-confine`, `snap-update-ns`) run non-dumpable via file
    # capabilities (`cap_sys_admin`/`cap_setuid` on Ubuntu 24.04+) or setuid while setting up the mount
    # namespace; once exec'd into the snap application itself, the app is dumpable/readable and inspected normally.
    if comm == 'snap-confine' and nonempty and _SNAP_CONFINE_BIN_RE.fullmatch(nonempty[0]) is not None:
        if _has_elevated_status_creds(proc):
            return True
        if in_snap_cgroup and any(a.startswith(b'snap.') for a in nonempty[1:]):
            return True
    if (comm == 'snap-update-ns' and nonempty
            and _SNAP_UPDATE_NS_BIN_RE.fullmatch(nonempty[0]) is not None
            and (b'--from-snap-confine' in nonempty[1:] or b'--user-mounts' in nonempty[1:])):
        if _has_elevated_status_creds(proc) or in_snap_cgroup:
            return True
        if direct_ppid and direct_ppid > 1:
            parent_proc = proc_root / str(direct_ppid)
            if _read_parent_comm(direct_ppid, proc_root, comm_cache) == 'snap-confine':
                if _proc_owner_uid(parent_proc) == 0 or _has_elevated_status_creds(parent_proc):
                    return True
                try:
                    p_argv = [a for a in (parent_proc / 'cmdline').read_bytes().split(b'\0') if a]
                except OSError:
                    p_argv = []
                if p_argv and _SNAP_CONFINE_BIN_RE.fullmatch(p_argv[0]) is not None:
                    try:
                        p_cg = (parent_proc / 'cgroup').read_text(encoding='utf-8', errors='replace')
                    except OSError:
                        p_cg = ''
                    if _SNAP_CGROUP_RE.search(p_cg) is not None:
                        return True

    ppid = direct_ppid
    for _ in range(6):
        if not ppid or ppid <= 1:
            break
        pcomm = _read_parent_comm(ppid, proc_root, comm_cache)
        if pcomm == 'sparknestd':
            return True
        _st, ppid = _read_proc_state_and_ppid(proc_root / str(ppid))
    return False


def _classify_unreadable_proc(
    proc: Path,
    pid: int,
    comm: str,
    raw_cmd: bytes,
    proc_root: Path,
    comm_cache: dict[int, str],
    *,
    my_uid: int | None = None,
) -> tuple[bool, dict | None]:
    """Classify an unreadable /proc/<pid> as (is_partial, unknown_entry_or_none).

    Filters transient do_exit()/execve()/setproctitle() EACCES races and non-same-euid
    (e.g. setuid-root) processes while failing closed on any genuine unknown same-euid process.
    """
    uid = os.getuid() if my_uid is None else my_uid
    pstate, _ = _read_proc_state_and_ppid(proc)
    if pstate in ('', 'Z', 'X', 'x'):
        return False, None
    if _is_non_same_euid_proc(proc, uid):
        return False, None
    cur_comm = comm
    cur_raw_cmd = raw_cmd
    argv_b = cur_raw_cmd.split(b'\0') if cur_raw_cmd else []
    if _known_non_dumpable_infra_proc(proc, cur_comm, argv_b, proc_root, comm_cache):
        return True, None
    # Linux do_exit() tears down mm/files before setting EXIT_ZOMBIE, causing transient EACCES on
    # short-lived build/test processes (kache/rustc/cc1/sh/nextest); similarly `sshd` setproctitle()
    # and `snap` -> `snap-confine` execve() can race with our initial comm/cmdline read.
    # Re-probe across two bounded settles (10ms + 20ms) so slow do_exit() under CPU load clears while
    # genuine persistent unreadable same-euid processes remain strictly fail-closed.
    for delay in (0.01, 0.02):
        time.sleep(delay)
        pstate2, _ = _read_proc_state_and_ppid(proc)
        if pstate2 in ('', 'Z', 'X', 'x'):
            return False, None
        if _is_non_same_euid_proc(proc, uid):
            return False, None
        try:
            fresh_comm = (proc / 'comm').read_text(encoding='utf-8', errors='replace').strip()
        except (FileNotFoundError, ProcessLookupError):
            return False, None
        except OSError:
            fresh_comm = cur_comm
        try:
            fresh_raw_cmd = (proc / 'cmdline').read_bytes()
        except (FileNotFoundError, ProcessLookupError):
            return False, None
        except OSError:
            fresh_raw_cmd = cur_raw_cmd
        cur_comm = fresh_comm
        cur_raw_cmd = fresh_raw_cmd
        fresh_argv = cur_raw_cmd.split(b'\0') if cur_raw_cmd else []
        if _known_non_dumpable_infra_proc(proc, cur_comm, fresh_argv, proc_root, comm_cache):
            return True, None
        try:
            os.readlink(proc / 'cwd')
            (proc / 'environ').read_bytes()
            return False, None
        except (FileNotFoundError, ProcessLookupError):
            return False, None
        except PermissionError:
            pass
        except OSError:
            return False, None
    argv_f = cur_raw_cmd.split(b'\0') if cur_raw_cmd else []
    preview = ' '.join(a.decode('utf-8', errors='replace') for a in argv_f if a)[:120]
    return True, {'pid': pid, 'comm': cur_comm, 'cmdline': preview}


def _confirm_unknown_unreadable_proc(
    proc: Path,
    comm: str,
    raw_cmd: bytes,
    proc_root: Path,
    comm_cache: dict[int, str],
    *,
    my_uid: int | None = None,
) -> tuple[bool, bool]:
    """Return (is_partial, is_unknown_unreadable) while filtering transient do_exit()/execve() EACCES races."""
    pid = int(proc.name) if proc.name.isdigit() else 0
    is_partial, unknown_entry = _classify_unreadable_proc(
        proc, pid, comm, raw_cmd, proc_root, comm_cache, my_uid=my_uid,
    )
    return is_partial, (unknown_entry is not None)


def _scan_processes_detailed(
    root: Path,
    *,
    ignore_self_pid: bool = True,
    ignore_own_cmdline: bool = False,
    proc_root: Path = Path('/proc'),
    extra_roots: tuple[Path, ...] = (),
    fd_only: bool = False,
) -> tuple[dict[Path, set[int]], int, list[dict]]:
    """Scan /proc for paths under root (and any extra_roots) -> {resolved_path: {pids}}, total_partial, unknown_partial_list."""
    if not proc_root.is_dir():
        return {}, 0, []
    all_roots: list[Path] = []
    for raw_r in (root, *extra_roots):
        if raw_r is not None and raw_r.exists():
            rr = real(raw_r)
            if rr not in all_roots:
                all_roots.append(rr)
    if not all_roots:
        return {}, 0, []
    root_specs = [(rr, str(rr), '/' if str(rr) == '/' else (str(rr) + '/'), os.fsencode(str(rr))) for rr in all_roots]
    found: dict[Path, set[int]] = {}
    partial_total = 0
    unknown_partial: list[dict] = []
    my_pid = os.getpid()
    my_uid = os.getuid()
    comm_cache: dict[int, str] = {}

    def keep_kernel_path(text: str, pid: int):
        # /proc/<pid>/{cwd,root,exe,fd/*,maps} are kernel-resolved paths in that process's
        # mount namespace: they match host real paths for host processes, whereas containerized
        # processes show container-namespace paths (protected separately via running-container mounts).
        cleaned = text.removesuffix(' (deleted)')
        for _rr, r_str, r_pref, _r_bytes in root_specs:
            if cleaned == r_str or cleaned.startswith(r_pref):
                found.setdefault(Path(os.path.normpath(cleaned)), set()).add(pid)
                break

    def keep_text_path(text: str, pid: int):
        cleaned = text.removesuffix(' (deleted)')
        if cleaned.startswith('/'):
            p = Path(os.path.normpath(cleaned))
            rp: Path | None = None
            for rr, _r_str, _r_pref, _r_bytes in root_specs:
                if inside(p, rr):
                    found.setdefault(real(p), set()).add(pid)
                    return
                if rp is None:
                    rp = real(p)
                if inside(rp, rr):
                    found.setdefault(rp, set()).add(pid)
                    return

    for proc in proc_root.iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if ignore_self_pid and pid == my_pid:
            continue
        raw_cmdline = b''
        if not fd_only and not (ignore_own_cmdline and pid == my_pid):
            try:
                raw_cmdline = (proc / 'cmdline').read_bytes()
                for token in path_tokens(raw_cmdline.decode(errors='replace')):
                    keep_text_path(token, pid)
            except OSError:
                continue  # exited
        try:
            proc_uid = proc.stat().st_uid
        except OSError:
            continue
        if proc_uid != my_uid:
            # Other users' cwd/fd/maps/environ are unreadable without root; cmdline was already scanned.
            continue
        perm_denied = False
        vanished = False
        if not fd_only:
            for link in ('cwd', 'root', 'exe'):
                try:
                    keep_kernel_path(os.readlink(proc / link), pid)
                except (FileNotFoundError, ProcessLookupError):
                    vanished = True
                    break
                except PermissionError:
                    perm_denied = True
                except OSError:
                    pass
        if vanished:
            continue
        try:
            with os.scandir(proc / 'fd') as fds:
                for fd_entry in fds:
                    try:
                        keep_kernel_path(os.readlink(fd_entry.path), pid)
                    except OSError:
                        pass
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            perm_denied = True
        except OSError:
            pass
        try:
            raw_maps = (proc / 'maps').read_bytes()
            if any(r_str == '/' or r_bytes in raw_maps for _rr, r_str, _rp, r_bytes in root_specs):
                for line in raw_maps.decode(errors='replace').splitlines():
                    parts = line.split(None, 5)
                    if len(parts) == 6:
                        keep_kernel_path(parts[5], pid)
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            perm_denied = True
        except OSError:
            pass
        if not fd_only:
            try:
                raw_env = (proc / 'environ').read_bytes()
                for token in path_tokens(raw_env.decode(errors='replace')):
                    keep_text_path(token, pid)
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                perm_denied = True
            except OSError:
                pass
        if perm_denied:
            if not raw_cmdline:
                try:
                    raw_cmdline = (proc / 'cmdline').read_bytes()
                except (FileNotFoundError, ProcessLookupError):
                    continue
                except OSError:
                    pass
            try:
                comm = (proc / 'comm').read_text(encoding='utf-8', errors='replace').strip()
            except (FileNotFoundError, ProcessLookupError):
                continue
            except OSError:
                comm = ''
            is_partial, unknown_entry = _classify_unreadable_proc(
                proc, pid, comm, raw_cmdline, proc_root, comm_cache, my_uid=my_uid,
            )
            if is_partial:
                partial_total += 1
            if unknown_entry is not None:
                unknown_partial.append(unknown_entry)
    return found, partial_total, unknown_partial


def process_paths(root: Path, *, ignore_own_cmdline: bool = False) -> tuple[list[Path], int]:
    """Single-host compatibility API: return (sorted_busy_paths, partial_own_proc_count)."""
    found, partial, _unknown = _scan_processes_detailed(
        Path(root), ignore_self_pid=False, ignore_own_cmdline=ignore_own_cmdline,
    )
    return sorted(found.keys()), partial


def _process_paths(root: Path, *, ignore_self_pid: bool = True) -> tuple[dict[Path, set[int]], int]:
    """Host-agent helper returning ({resolved_path: {pids}}, total_partial_count)."""
    found, partial, _unknown = _scan_processes_detailed(root, ignore_self_pid=ignore_self_pid)
    return found, partial


_DEFAULT_PROCESS_PATHS = _process_paths


def _is_idle_top_process(comm: str, args: str) -> bool:
    """True only for sleep infinity/inf or init shims hosting cuteafd-entrypoint/sleep infinity/inf."""
    c = comm.strip()
    a = args.strip()
    if c == 'sleep' and SLEEP_INF_RE.fullmatch(a):
        return True
    if c in INIT_SHIM_COMMS:
        if re.fullmatch(
            r'(?:/[^\s]*/)?(?:docker-init|tini|dumb-init)'
            r'(?:\s+--\s+(?:/usr/local/bin/cuteafd-entrypoint\s+)?(?:/(?:usr/)?bin/)?sleep\s+(?:infinity|inf))?',
            a,
        ):
            return True
    return False


def _extract_driver_refs_from_argv_env(
    pid: int,
    comm: str,
    argv: list[str],
    env_items: list[str],
) -> dict | None:
    """Extract live WIP instance/slot/container tokens & paths from a non-idle process."""
    if not argv and not env_items:
        return None
    joined = ' '.join(a for a in argv if a).strip()
    if _is_idle_top_process(comm, joined):
        return None
    # Skip our own cache-gc invocations so a concurrent read-only --plan never self-protects.
    if any(
        a.endswith('/cache-gc') or a == 'cache-gc' or 'cache_gc_host_agent.py' in a or 'cache_gc_multihost.py' in a
        for a in argv[:6]
    ):
        return None

    low_cmd = joined.lower()
    is_cuteafd_driver = any(h in low_cmd for h in _DRIVER_HINTS)

    tokens: set[str] = set()
    paths: set[str] = set()

    def add_tok(val: str) -> None:
        cleaned = val.strip().strip('"\'')
        if cleaned and cleaned not in ('tmp', 'default', 'all', 'local', 'none', 'null'):
            tokens.add(cleaned)

    def scan_text_for_wip(text: str) -> None:
        for m in WIP_CONTAINER_SEARCH_RE.finditer(text):
            add_tok(m.group(1))
            if m.group(2):
                add_tok(m.group(2))
                add_tok(f'wip-{m.group(2)}')
        for m in _WIP_PATH_SEGMENT_RE.finditer(text):
            inst = m.group(1) or m.group(2) or m.group(3)
            if inst:
                add_tok(inst)
                add_tok(f'wip-{inst}')

    scan_text_for_wip(joined)

    # Parse argv flags (--wip, --slot, --wip-instance, --instance, --container, --task) and KEY=VAL args.
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in _DRIVER_FLAGS and i + 1 < len(argv):
            val = argv[i + 1].strip()
            if val and not val.startswith('-'):
                if is_cuteafd_driver or arg in ('--wip', '--slot', '--wip-instance'):
                    add_tok(val)
            i += 2
            continue
        if '=' in arg:
            k, v = arg.split('=', 1)
            if k in _DRIVER_FLAGS:
                if is_cuteafd_driver or k in ('--wip', '--slot', '--wip-instance'):
                    add_tok(v)
            elif k in _DRIVER_ENV_STRICT:
                if k.endswith('_ROOT') and v.startswith('/'):
                    paths.add(v)
                    scan_text_for_wip(v)
                else:
                    add_tok(v)
            elif k == 'INSTANCE' and is_cuteafd_driver:
                add_tok(v)
        i += 1

    # Inspect environ for strict WIP_* vars (always) and INSTANCE= (on CuteAFD drivers).
    has_strict_wip_env = False
    instance_val = ''
    for item in env_items:
        if '=' not in item:
            continue
        k, v = item.split('=', 1)
        if not v:
            continue
        if k in _DRIVER_ENV_STRICT:
            has_strict_wip_env = True
            if k.endswith('_ROOT') and v.startswith('/'):
                paths.add(v)
                scan_text_for_wip(v)
            else:
                add_tok(v)
                if k in ('WIP_INSTANCE', 'CUTEAFD_WIP_INSTANCE'):
                    add_tok(f'wip-{v}')
        elif k == 'INSTANCE':
            instance_val = v
        elif 'cuteafd-' in v and '-wip' in v:
            scan_text_for_wip(v)

    if instance_val and (is_cuteafd_driver or has_strict_wip_env):
        add_tok(instance_val)

    if not tokens and not paths:
        return None
    return {
        'pid': pid,
        'label': f'live_driver_pid:{pid}({comm or "proc"})',
        'paths': sorted(paths),
        'tokens': sorted(tokens),
        'text': joined[:512] if is_cuteafd_driver else '',
    }


def scan_live_driver_refs(
    *,
    proc_root: Path = Path('/proc'),
    ignore_pids: set[int] | None = None,
) -> list[dict]:
    """Scan /proc cmdline+environ for live wip-cards/build-process/wip.sh/run.sh WIP references (I4)."""
    if not proc_root.is_dir():
        return []
    ignored = set(ignore_pids or ())
    ignored.add(os.getpid())
    refs: list[dict] = []
    for proc in proc_root.iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid in ignored:
            continue
        try:
            raw_cmd = (proc / 'cmdline').read_bytes()
        except OSError:
            continue
        argv = [part.decode('utf-8', errors='replace') for part in raw_cmd.split(b'\0') if part]
        try:
            comm = (proc / 'comm').read_text(encoding='utf-8', errors='replace').strip()
        except OSError:
            comm = argv[0].rsplit('/', 1)[-1] if argv else ''
        env_items: list[str] = []
        try:
            raw_env = (proc / 'environ').read_bytes()
            if (b'WIP_' in raw_env or b'INSTANCE=' in raw_env or b'cuteafd-' in raw_env):
                env_items = [e.decode('utf-8', errors='replace') for e in raw_env.split(b'\0') if e]
        except OSError:
            pass
        ref = _extract_driver_refs_from_argv_env(pid, comm, argv, env_items)
        if ref is not None:
            refs.append(ref)
    return refs


def _proc_check_target(
    target: Path | None,
    *,
    cache_root: Path,
    tokens: tuple[str, ...] = (),
    ignore_pids: set[int] | None = None,
    proc_root: Path = Path('/proc'),
) -> tuple[str, list[dict]]:
    """Fast candidate-scoped /proc check (cwd, root, exe, fd, maps, cmdline, environ + driver refs).

    Returns (busy_reason_or_empty, unknown_unreadable_same_uid_procs).
    """
    if not proc_root.is_dir():
        return '', []
    real_target = real(target) if target is not None else None
    real_root = real(cache_root) if cache_root.exists() else cache_root
    target_str = str(real_target) if real_target is not None else ''
    raw_target_str = str(target) if target is not None else ''
    root_str = str(real_root)
    target_bytes = os.fsencode(target_str) if target_str else b''
    raw_target_bytes = os.fsencode(raw_target_str) if (raw_target_str and raw_target_str != target_str) else b''
    clean_tokens = tuple(t for t in tokens if t)
    token_bytes = tuple(t.encode('utf-8', errors='ignore') for t in clean_tokens if t)

    ignored = set(ignore_pids or ())
    ignored.add(os.getpid())
    my_uid = os.getuid()
    comm_cache: dict[int, str] = {}
    unknown_partial: list[dict] = []

    def path_hits_target(text: str) -> Path | None:
        if real_target is None:
            return None
        cleaned = text.removesuffix(' (deleted)')
        if not cleaned.startswith('/'):
            return None
        # Fast prefix pre-filter before os.path.realpath() syscall.
        if (cleaned == target_str or cleaned.startswith(target_str + '/')
                or (raw_target_str and (cleaned == raw_target_str or cleaned.startswith(raw_target_str + '/')))
                or cleaned == root_str or cleaned.startswith(root_str + '/')):
            p = Path(os.path.normpath(cleaned))
            if inside(p, real_target) or inside(real(p), real_target):
                return real(p)
        return None

    for proc in proc_root.iterdir():
        if not proc.name.isdigit():
            continue
        pid = int(proc.name)
        if pid in ignored:
            continue
        try:
            raw_cmd = (proc / 'cmdline').read_bytes()
        except OSError:
            continue
        try:
            comm = (proc / 'comm').read_text(encoding='utf-8', errors='replace').strip()
        except OSError:
            comm = ''

        # Fast cmdline check (path + live driver tokens) across ALL users.
        if (target_bytes and target_bytes in raw_cmd) or (raw_target_bytes and raw_target_bytes in raw_cmd):
            cmd_text = raw_cmd.decode('utf-8', errors='replace')
            for tok in path_tokens(cmd_text):
                hit = path_hits_target(tok)
                if hit is not None:
                    return f'in_use_by_process:pid={pid}({comm}) cmdline:{hit}', unknown_partial
        if token_bytes and any(tb in raw_cmd for tb in token_bytes):
            argv = [part.decode('utf-8', errors='replace') for part in raw_cmd.split(b'\0') if part]
            ref = _extract_driver_refs_from_argv_env(pid, comm, argv, [])
            if ref is not None:
                if _active_ref_reasons([ref], full_path=target_str, tokens=clean_tokens):
                    return f'live_driver_process:pid={pid}({comm})', unknown_partial

        try:
            if proc.stat().st_uid != my_uid:
                continue
        except OSError:
            continue

        perm_denied = False
        vanished = False
        if real_target is not None:
            for link in ('cwd', 'root', 'exe'):
                try:
                    hit = path_hits_target(os.readlink(proc / link))
                    if hit is not None:
                        return f'in_use_by_process:pid={pid}({comm}) {link}:{hit}', unknown_partial
                except (FileNotFoundError, ProcessLookupError):
                    vanished = True
                    break
                except PermissionError:
                    perm_denied = True
                except OSError:
                    pass
            if vanished:
                continue
            try:
                with os.scandir(proc / 'fd') as fds:
                    for fd_entry in fds:
                        try:
                            hit = path_hits_target(os.readlink(fd_entry.path))
                            if hit is not None:
                                return f'in_use_by_process:pid={pid}({comm}) fd:{hit}', unknown_partial
                        except OSError:
                            pass
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                perm_denied = True
            except OSError:
                pass
            try:
                raw_maps = (proc / 'maps').read_bytes()
                if (target_bytes and target_bytes in raw_maps) or (raw_target_bytes and raw_target_bytes in raw_maps):
                    for line in raw_maps.decode('utf-8', errors='replace').splitlines():
                        parts = line.split(None, 5)
                        if len(parts) == 6:
                            hit = path_hits_target(parts[5])
                            if hit is not None:
                                return f'in_use_by_process:pid={pid}({comm}) maps:{hit}', unknown_partial
            except (FileNotFoundError, ProcessLookupError):
                continue
            except PermissionError:
                perm_denied = True
            except OSError:
                pass

        # Environ check (path + live driver WIP env vars).
        try:
            raw_env = (proc / 'environ').read_bytes()
            if (target_bytes and target_bytes in raw_env) or (raw_target_bytes and raw_target_bytes in raw_env):
                for tok in path_tokens(raw_env.decode('utf-8', errors='replace')):
                    hit = path_hits_target(tok)
                    if hit is not None:
                        return f'in_use_by_process:pid={pid}({comm}) environ:{hit}', unknown_partial
            if token_bytes and any(tb in raw_env for tb in token_bytes):
                argv = [part.decode('utf-8', errors='replace') for part in raw_cmd.split(b'\0') if part]
                env_items = [e.decode('utf-8', errors='replace') for e in raw_env.split(b'\0') if e]
                ref = _extract_driver_refs_from_argv_env(pid, comm, argv, env_items)
                if ref is not None:
                    if _active_ref_reasons([ref], full_path=target_str, tokens=clean_tokens):
                        return f'live_driver_process:pid={pid}({comm})', unknown_partial
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            perm_denied = True
        except OSError:
            pass

        if perm_denied:
            _is_partial, unknown_entry = _classify_unreadable_proc(
                proc, pid, comm, raw_cmd, proc_root, comm_cache, my_uid=my_uid,
            )
            if unknown_entry is not None:
                unknown_partial.append(unknown_entry)

    return '', unknown_partial


def _find_busy_path(target: Path, busy_map: dict[Path, set[int]], *, ignore_pids: set[int] | None = None) -> Path | None:
    ignored = ignore_pids or set()
    for bpath, pids in busy_map.items():
        if inside(bpath, target) and (pids - ignored):
            return bpath
    return None


def _load_live_unix_socket_paths(
    proc_root: str | Path | None = None,
) -> tuple[frozenset[Path] | None, str]:
    """Parse ``/proc/net/unix`` and return ``(live_filesystem_socket_paths, err_reason)``.

    Extracts the 8th+ path column from every socket row, ignoring empty paths and
    abstract sockets starting with ``@``. For absolute filesystem paths, records both
    normalized lexical paths and safely resolved ``realpath`` forms. For relative
    filesystem paths (e.g. a daemon that called ``bind()`` with a relative path after
    ``chdir()``), preserves the normalized relative ``Path`` so candidates containing
    a matching ``S_ISSOCK`` entry are protected.

    Fails closed (returns ``(None, 'unix_sockets_unreadable:...')``) if the file
    cannot be read.
    """
    unix_path = (
        (Path(proc_root) / 'net' / 'unix')
        if proc_root is not None
        else Path(_PROC_NET_UNIX_PATH)
    )
    try:
        text = unix_path.read_text(encoding='utf-8', errors='replace')
    except OSError as error:
        return None, f'unix_sockets_unreadable:{error}'

    paths: set[Path] = set()
    for raw_line in text.splitlines():
        line = raw_line.rstrip('\r\n')
        if not line.strip():
            continue
        parts = line.split(None, 7)
        if len(parts) < 8:
            continue
        if parts[0].lower() == 'num':
            continue
        sock_raw = parts[7]
        if not sock_raw or sock_raw.startswith('@'):
            continue
        norm_str = os.path.normpath(sock_raw)
        if not norm_str:
            continue
        if sock_raw.startswith('/'):
            if not norm_str.startswith('/'):
                continue
            paths.add(Path(norm_str))
            try:
                real_str = os.path.realpath(norm_str)
            except OSError:
                real_str = ''
            if real_str and real_str.startswith('/'):
                paths.add(Path(real_str))
        else:
            paths.add(Path(norm_str))
    return frozenset(paths), ''


def _find_live_relative_unix_socket_reason(
    entry: Path,
    real_entry: Path,
    norm_entry: Path,
    rel_socks: list[Path],
    *,
    max_depth: int = 32,
    max_entries: int = 100_000,
) -> str:
    """Protect ``entry`` if it holds any ``S_ISSOCK`` matching a live relative ``/proc/net/unix`` path."""
    rel_patterns: list[tuple[Path, tuple[str, ...]]] = [
        (rs, tuple(part for part in rs.parts if part not in ('', '.', '..')))
        for rs in rel_socks
    ]

    def _match_sock(rel_parts: tuple[str, ...]) -> Path | None:
        cand_real = real_entry.parts + rel_parts
        cand_norm = norm_entry.parts + rel_parts
        leaf_name = rel_parts[-1] if rel_parts else real_entry.name
        for raw_rs, tail in rel_patterns:
            if not tail:
                return raw_rs
            tlen = len(tail)
            if (
                (len(cand_real) >= tlen and cand_real[-tlen:] == tail)
                or (len(cand_norm) >= tlen and cand_norm[-tlen:] == tail)
                or leaf_name == tail[-1]
            ):
                return raw_rs
        return None

    try:
        top_st = os.lstat(entry)
    except FileNotFoundError:
        return ''
    except OSError as error:
        return f'live_unix_socket_in_use:relative_scan_unreadable:{error}'
    if stat.S_ISLNK(top_st.st_mode):
        return ''
    if stat.S_ISSOCK(top_st.st_mode):
        matched = _match_sock(())
        if matched is not None:
            return f'live_unix_socket_in_use:{entry} (relative:{matched})'
        return ''
    if not stat.S_ISDIR(top_st.st_mode):
        return ''

    root_dev = top_st.st_dev
    try:
        root_fd = os.open(entry, _DIR_OPEN_FLAGS)
    except FileNotFoundError:
        return ''
    except OSError as error:
        return f'live_unix_socket_in_use:relative_scan_unreadable:{error}'

    visited = 0
    stack: list[tuple[int, tuple[str, ...], int]] = [(root_fd, (), 0)]
    try:
        while stack:
            cur_fd, cur_parts, depth = stack.pop()
            try:
                try:
                    sc_entries = sorted(os.scandir(cur_fd), key=lambda d: d.name)
                except OSError as error:
                    return f'live_unix_socket_in_use:relative_scan_unreadable:{error}'
                for de in sc_entries:
                    visited += 1
                    if visited > max_entries:
                        return 'live_unix_socket_in_use:relative_scan_limit_exceeded'
                    try:
                        st_c = os.lstat(de.name, dir_fd=cur_fd)
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        return f'live_unix_socket_in_use:relative_scan_unreadable:{error}'
                    if stat.S_ISLNK(st_c.st_mode):
                        continue
                    child_parts = cur_parts + (de.name,)
                    if stat.S_ISSOCK(st_c.st_mode):
                        matched = _match_sock(child_parts)
                        if matched is not None:
                            return f'live_unix_socket_in_use:{entry.joinpath(*child_parts)} (relative:{matched})'
                    elif stat.S_ISDIR(st_c.st_mode):
                        if st_c.st_dev != root_dev:
                            return 'live_unix_socket_in_use:relative_scan_cross_device_mount'
                        if depth >= max_depth:
                            return 'live_unix_socket_in_use:relative_scan_depth_exceeded'
                        try:
                            child_fd = os.open(de.name, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                        except FileNotFoundError:
                            continue
                        except OSError as error:
                            return f'live_unix_socket_in_use:relative_scan_unreadable:{error}'
                        try:
                            cst = os.fstat(child_fd)
                        except OSError as error:
                            os.close(child_fd)
                            return f'live_unix_socket_in_use:relative_scan_unreadable:{error}'
                        if cst.st_dev != root_dev:
                            os.close(child_fd)
                            return 'live_unix_socket_in_use:relative_scan_cross_device_mount'
                        stack.append((child_fd, child_parts, depth + 1))
            finally:
                os.close(cur_fd)
    finally:
        for rem_fd, _, _ in stack:
            try:
                os.close(rem_fd)
            except OSError:
                pass
    return ''


def _find_live_unix_socket_reason(
    entry: Path,
    live_unix_sockets: frozenset[Path] | set[Path] | None,
    unix_sockets_err: str = '',
) -> str:
    """Return refusal reason if a live filesystem unix socket lies under (or equals) ``entry``."""
    if unix_sockets_err or live_unix_sockets is None:
        return unix_sockets_err or 'unix_sockets_unreadable'
    real_entry = real(entry)
    norm_entry = Path(os.path.normpath(str(entry)))
    abs_socks: list[Path] = []
    rel_socks: list[Path] = []
    for sock_path in sorted(live_unix_sockets):
        if sock_path.is_absolute():
            abs_socks.append(sock_path)
        else:
            rel_socks.append(sock_path)
    for sock_path in abs_socks:
        if inside(sock_path, real_entry) or (norm_entry != real_entry and inside(sock_path, norm_entry)):
            return f'live_unix_socket_in_use:{sock_path}'
    if rel_socks:
        return _find_live_relative_unix_socket_reason(entry, real_entry, norm_entry, rel_socks)
    return ''


def held_lock_inodes() -> set[int]:
    """Inode numbers of every file with a held flock/POSIX/OFD lock (device ignored: conservative)."""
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


_held_lock_inodes = held_lock_inodes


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


def docker_available(docker_bin: str = 'docker') -> bool:
    return shutil.which(docker_bin) is not None


def _vanished_container_ids(stderr: str, ids: list[str]) -> list[str] | None:
    """Return vanished IDs when every error line of a failed `docker inspect` is "no such object/container"
    for an id we asked for; otherwise None."""
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    if not lines:
        return None
    id_set = set(ids)
    vanished: list[str] = []
    seen: set[str] = set()
    for line in lines:
        match = _NO_SUCH_OBJECT_RE.fullmatch(line)
        if match is None:
            return None
        cid = match.group(1)
        if cid not in id_set:
            return None
        if cid not in seen:
            seen.add(cid)
            vanished.append(cid)
    return vanished


def _only_vanished_containers(stderr: str, ids: list[str]) -> bool:
    """True when every error line of a failed `docker inspect` is "no such object/container" for an id we asked for."""
    return _vanished_container_ids(stderr, ids) is not None


def _ps_ids_without_exited_ghosts(
    docker_bin: str,
    missing_ids: set[str],
    *,
    ps_timeout: int,
) -> tuple[list[str] | None, str]:
    """Verify persistent missing IDs are `exited`/`dead` ghost metadata records (#1683) and return a fresh
    listing of non-ghost container IDs from that same `docker ps` snapshot. Returns (None, err) fail-closed
    if any persistent missing ID is active/unknown or if `docker ps --format` cannot be parsed strictly."""
    try:
        listed = subprocess.run(
            [docker_bin, 'ps', '-a', '--no-trunc', '--format', '{{.ID}} {{.State}}'],
            capture_output=True, text=True, timeout=ps_timeout,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f'docker ps state check failed: {exc}'
    if listed.returncode != 0:
        return None, f'docker ps state check exited {listed.returncode}: {listed.stderr.strip()}'
    states_by_id: dict[str, set[str]] = {}
    fresh_ids: list[str] = []
    seen_ids: set[str] = set()
    for raw_line in listed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 2:
            return None, f'unexpected docker ps state output line: {line!r}'
        cid, state = parts[0], parts[1].lower()
        states_by_id.setdefault(cid, set()).add(state)
        if cid not in seen_ids:
            seen_ids.add(cid)
            fresh_ids.append(cid)
    for cid in missing_ids:
        states = states_by_id.get(cid)
        if not states or not states.issubset(_GHOST_TOLERABLE_DOCKER_STATES):
            return None, ''
    return [cid for cid in fresh_ids if cid not in missing_ids], ''


def _list_and_inspect(
    docker_bin: str,
    *inspect_args: str,
    ps_timeout: int = 30,
    inspect_timeout: int = 60,
) -> tuple[list[str], str | None, str]:
    """`docker ps -a`, then one `docker inspect` of every listed id. Returns (ids, stdout_or_None, error_msg).

    A container that exits between the two commands makes inspect fail with "no such object". It is gone, but
    the rest of that output is not used: the container may have been recreated under a new id with the same
    mounts, and the old listing does not name the new one. List and inspect again instead, up to
    DOCKER_SNAPSHOT_ATTEMPTS times. So a result always describes every container that existed at its own
    listing, the same guarantee as when nothing vanishes. Containers started later are left to the mount and
    /proc re-checks before each deletion, as before.

    If any missing ID(s) persist across consecutive `docker ps` + `docker inspect` attempts (the intersection of
    consecutive missing-ID sets: a corrupt/ghost container record still listed by `docker ps -a` while
    `docker inspect` reports "no such object", #1683), check those persistent IDs via
    `docker ps -a --no-trunc --format '{{.ID}} {{.State}}'`. Only when every persistent missing ID is strictly
    `exited` or `dead` do we skip those ghost IDs and inspect every remaining container from that fresh snapshot.
    Any active/unknown state or any other error fails closed.
    """
    error = ''
    prev_missing: set[str] | None = None
    for _ in range(DOCKER_SNAPSHOT_ATTEMPTS):
        try:
            listed = subprocess.run(
                [docker_bin, 'ps', '-a', '-q', '--no-trunc'],
                capture_output=True, text=True, timeout=ps_timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return [], None, f'docker ps failed: {exc}'
        if listed.returncode != 0:
            return [], None, f'docker ps exited {listed.returncode}: {listed.stderr.strip()}'
        ids = listed.stdout.split()
        if not ids:
            return [], '', ''
        try:
            inspected = subprocess.run(
                [docker_bin, 'inspect', *inspect_args, *ids],
                capture_output=True, text=True, timeout=inspect_timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return ids, None, f'docker inspect failed: {exc}'
        if inspected.returncode == 0:
            return ids, inspected.stdout, ''
        error = f'docker inspect exited {inspected.returncode}: {inspected.stderr.strip()}'
        missing_list = _vanished_container_ids(inspected.stderr, ids)
        if missing_list is None:
            break
        missing_set = set(missing_list)
        persistent = (missing_set & prev_missing) if prev_missing is not None else set()
        if persistent:
            live_ids, state_err = _ps_ids_without_exited_ghosts(
                docker_bin, persistent, ps_timeout=ps_timeout,
            )
            if state_err:
                error = state_err
                break
            if live_ids is not None:
                if not live_ids:
                    return [], '', ''
                try:
                    inspected_live = subprocess.run(
                        [docker_bin, 'inspect', *inspect_args, *live_ids],
                        capture_output=True, text=True, timeout=inspect_timeout,
                    )
                except (OSError, subprocess.SubprocessError) as exc:
                    return live_ids, None, f'docker inspect failed: {exc}'
                if inspected_live.returncode == 0:
                    return live_ids, inspected_live.stdout, ''
                error = f'docker inspect exited {inspected_live.returncode}: {inspected_live.stderr.strip()}'
                live_missing = _vanished_container_ids(inspected_live.stderr, live_ids)
                if live_missing is None:
                    break
                prev_missing = persistent | set(live_missing)
                continue
        prev_missing = missing_set
    return ids, None, error


def docker_mounts(docker_bin: str = 'docker'):
    """Single-host compatibility API: mount sources of every container (None on docker failure)."""
    if not docker_available(docker_bin):
        return []
    _, stdout, _ = _list_and_inspect(
        docker_bin, '--format', '{{range .Mounts}}{{.Source}}{{"\\n"}}{{end}}', ps_timeout=60,
    )
    if stdout is None:
        return None
    return sorted({real(line) for line in stdout.splitlines() if line.startswith('/')})


def _parse_container_inspect_item(item: dict) -> ContainerInfo:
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
    working_dir = str(config.get('WorkingDir') or '').strip()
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
            real_src = real(src)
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
    raw_labels = config.get('Labels')
    labels: dict[str, str] = (
        {str(k): str(v) for k, v in raw_labels.items() if isinstance(k, str)}
        if isinstance(raw_labels, dict)
        else {}
    )
    has_golden_label = bool(labels.get(GOLDEN_RUN_LABEL, '').strip())
    golden_match = None if (is_wip or is_serving or not has_golden_label) else GOLDEN_CONTAINER_RE.match(name)
    is_golden = golden_match is not None
    golden_slug = golden_match.group(1) if golden_match else ''
    image_id = str(item.get('Image') or '').strip()
    image_ref = str(config.get('Image') or '').strip()
    return ContainerInfo(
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
        is_golden=is_golden,
        golden_slug=golden_slug,
        working_dir=working_dir,
        image_id=image_id,
        image_ref=image_ref,
        labels=labels,
    )


def _inspect_containers(
    docker_bin: str = 'docker',
    *,
    require_docker: bool = True,
) -> tuple[bool, list[ContainerInfo] | None, str]:
    """Return (docker_present, containers_or_None, error_msg). Fails closed on expected-docker hosts (I6)."""
    if not docker_available(docker_bin):
        if require_docker:
            return False, None, f'docker CLI not found ({docker_bin!r}); expected-docker host failing closed'
        return False, [], ''
    ids, stdout, error_msg = _list_and_inspect(docker_bin)
    if stdout is None:
        return True, None, error_msg
    if not ids:
        return True, [], ''
    try:
        raw_list = json.loads(stdout)
    except ValueError as error:
        return True, None, f'docker inspect returned invalid JSON: {error}'
    if not isinstance(raw_list, list):
        return True, None, 'docker inspect did not return a JSON array'

    containers: list[ContainerInfo] = []
    for item in raw_list:
        if not isinstance(item, dict):
            return True, None, 'docker inspect item is not a JSON object'
        containers.append(_parse_container_inspect_item(item))
    return True, containers, ''


def _inspect_single_container(
    container_id: str,
    docker_bin: str = 'docker',
) -> tuple[ContainerInfo | None, str]:
    """Cheap targeted re-inspect of one exact container ID (I1).

    Returns (ContainerInfo, '') if found, (None, 'gone') if removed, or (None, error) on failure.
    """
    if not container_id:
        return None, 'empty_container_id'
    try:
        res = subprocess.run(
            [docker_bin, 'inspect', container_id],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as error:
        return None, f'docker inspect {container_id[:12]} failed: {error}'
    if res.returncode != 0:
        err = res.stderr.strip()
        if 'no such object' in err.lower() or 'no such container' in err.lower():
            return None, 'gone'
        return None, f'docker inspect {container_id[:12]} exited {res.returncode}: {err}'
    try:
        raw_list = json.loads(res.stdout)
    except ValueError as error:
        return None, f'docker inspect {container_id[:12]} invalid JSON: {error}'
    if not isinstance(raw_list, list):
        return None, f'docker inspect {container_id[:12]} returned non-array'
    if not raw_list:
        return None, 'gone'
    item = raw_list[0]
    if not isinstance(item, dict):
        return None, f'docker inspect {container_id[:12]} item is not an object'
    info = _parse_container_inspect_item(item)
    if info.container_id != container_id:
        return None, f'docker inspect returned mismatched id {info.container_id!r} != {container_id!r}'
    return info, ''


def _query_live_docker_mounts(
    docker_bin: str = 'docker',
    *,
    require_docker: bool = True,
) -> tuple[list[tuple[Path, str]] | None, str]:
    """Lightweight live Docker mount query for Phase 2 per-path re-check (I2)."""
    if not docker_available(docker_bin):
        if require_docker:
            return None, f'docker CLI not found ({docker_bin!r})'
        return [], ''
    _, output, error_msg = _list_and_inspect(
        docker_bin, '--format', '{{range .Mounts}}{{.Source}}{{"\\t"}}{{$.Name}}{{"\\n"}}{{end}}',
        inspect_timeout=45,
    )
    if output is None:
        return None, error_msg
    stdout = output.strip()
    if not stdout:
        return [], ''
    mounts: list[tuple[Path, str]] = []
    if stdout.startswith('['):
        # JSON fallback (e.g. stateful mock docker ignoring --format).
        try:
            raw_list = json.loads(stdout)
            if not isinstance(raw_list, list):
                return None, 'docker inspect mounts returned non-array JSON'
            for item in raw_list:
                if not isinstance(item, dict):
                    continue
                cname = str(item.get('Name', '')).lstrip('/')
                for m in (item.get('Mounts') or []):
                    if isinstance(m, dict):
                        src = str(m.get('Source', ''))
                        if src.startswith('/'):
                            mounts.append((real(src), cname))
        except ValueError as error:
            return None, f'docker inspect mounts invalid JSON: {error}'
    else:
        for line in stdout.splitlines():
            if not line.startswith('/'):
                continue
            parts = line.split('\t', 1)
            src = parts[0]
            cname = parts[1].lstrip('/') if len(parts) > 1 else 'container'
            mounts.append((real(src), cname))
    return mounts, ''


def _check_docker_top(container_id: str, gpu_pids: set[int], docker_bin: str = 'docker') -> tuple[bool, str, set[int]]:
    """Verify running container has ONLY idle sleep-infinity/init processes and 0 GPU compute PIDs."""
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


# ------------------------- Active Refs & Tree Scanning (st_dev Safe) -------------------------


def _active_ref_reasons(
    active_refs: list[dict],
    *,
    full_path: str = '',
    rel_path: str = '',
    tokens: tuple[str, ...] = (),
    ignore_pids: set[int] | None = None,
) -> list[str]:
    reasons: list[str] = []
    ignored = ignore_pids or set()
    for ref in active_refs:
        ref_pid = ref.get('pid')
        if ref_pid is not None and ref_pid in ignored:
            continue
        label = ref.get('label', 'active_peerswarm_ref')
        hit = False
        if full_path:
            p_cand = Path(full_path)
            match_ancestors = bool(ref.get('match_ancestors'))
            for ref_path in ref.get('paths', ()):
                if not ref_path:
                    continue
                p_ref = Path(ref_path)
                if related(p_ref, p_cand) if match_ancestors else inside(p_ref, p_cand):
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


# ------------------------- Active Job Wrapper Script Scanner & Scoped WIP Liveness -------------------------

_JOB_SCRIPT_EXTENSIONS = ('.sh', '.bash', '.py')
_JOB_SCRIPT_MAX_BYTES = 1048576  # 1 MiB
_JOB_SCRIPT_MAX_FILES = 64
_JOB_SCRIPT_MAX_HOPS = 6
_WIP_TOKEN_NOISE = frozenset({
    'tmp', 'default', 'all', 'local', 'none', 'null', 'auto', 'off', 'on',
    'true', 'false', 'yes', 'no', 'head', 'base', 'main', 'dev',
})
_BARE_WIP_TOKEN_EXCLUDED = frozenset({
    'run', 'slots', 'slot', 'cards', 'dev-image', 'artifacts', 'slot-reuse',
    'layout', 'build', 'builds', 'helper', 'helpers', 'aot', 'export', 'root',
    'roots', 'container', 'containers', 'instance', 'instances', 'cache', 'caches',
})
_BARE_WIP_TOKEN_EXCLUDED_EXTS = (
    '.sh', '.bash', '.py', '.json', '.log', '.txt', '.md', '.rs', '.toml', '.yaml', '.yml',
)
_WIP_BARE_PREFIX_RE = re.compile(
    r'(?<![A-Za-z0-9._/-])wip-([A-Za-z0-9][A-Za-z0-9._-]*)(?![A-Za-z0-9._-])'
)
_WIP_SCRIPT_ASSIGN_RE = re.compile(
    r'\b(?:WIP_INSTANCE|CUTEAFD_WIP_INSTANCE|WIP_SLOT|CUTEAFD_WIP_SLOT|WIP_ROOT|CUTEAFD_WIP_ROOT|WIP|SLOT|instance|slot)'
    r'\s*=\s*["\']?([A-Za-z0-9][A-Za-z0-9._/-]*)["\']?'
)
_WIP_SCRIPT_ASSIGN_DEFAULT_RE = re.compile(
    r'\b(?:WIP_INSTANCE|CUTEAFD_WIP_INSTANCE|WIP_SLOT|CUTEAFD_WIP_SLOT|WIP_ROOT|CUTEAFD_WIP_ROOT|WIP|SLOT|instance|slot)'
    r'\s*=\s*["\']?\$\{[A-Za-z_][A-Za-z0-9_]*:?[-=]["\']?([A-Za-z0-9][A-Za-z0-9._/-]*)'
)
_WIP_SCRIPT_FLAG_RE = re.compile(
    r'(?:--wip-instance|--wip|--slot|--instance|--container)\s*(?:=|\s+)\s*["\']?([A-Za-z0-9][A-Za-z0-9._-]*)["\']?'
)
_WIP_SCRIPT_ARM_RE = re.compile(
    r'--arm(?:\s+|=)["\']?[A-Za-z0-9_.-]+=([A-Za-z0-9][A-Za-z0-9._-]*):([A-Za-z0-9][A-Za-z0-9._-]*)["\']?'
)
_CONTAINER_INTERNAL_PREFIXES = (
    '/workspace/',
    '/wip/',
    '/work/',
    '/src/',
    '/opt/',
    '/export-slots/',
    '/packet/',
    '/content/',
    '/stage/',
    '/plan/',
    '/inputs/',
    '/native/',
)
_SELF_SCRIPT_REF = r'(?:\$0|\$\{0\}|\$\{BASH_SOURCE(?:\[0\])?\}|\$BASH_SOURCE)'
_SELF_DIR_CD_PWD_RE = re.compile(
    r'\$\(\s*cd\s+(?:-[LP]\s+|-\s+|--\s+)?["\']?\$\(\s*dirname\s+(?:--\s+)?["\']?'
    r'(?:\$\(\s*(?:realpath|readlink\s+-f)\s+(?:--\s+)?["\']?' + _SELF_SCRIPT_REF + r'["\']?\s*\)|' + _SELF_SCRIPT_REF + r')'
    r'["\']?\s*\)([^"\'\s)$|;&<>]*)["\']?(?:\s*>/dev/null(?:\s+2>&1)?)?\s*&&\s*pwd(?:\s+-[LP])?\s*\)'
)
_SELF_DIR_DIRNAME_RE = re.compile(
    r'\$\(\s*dirname\s+(?:--\s+)?["\']?'
    r'(?:\$\(\s*(?:realpath|readlink\s+-f)\s+(?:--\s+)?["\']?' + _SELF_SCRIPT_REF + r'["\']?\s*\)|' + _SELF_SCRIPT_REF + r')'
    r'["\']?\s*\)'
)
_SELF_DIR_PARAM_RE = re.compile(r'\$\{(?:BASH_SOURCE(?:\[0\])?|0)%\/\*+\}')
_VAR_DIRNAME_RE = re.compile(
    r'\$\(\s*dirname\s+(?:--\s+)?["\']?\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))["\']?\s*\)'
)
_VAR_PARAM_DIRNAME_RE = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)%\/\*+\}')
_VAR_REALPATH_RE = re.compile(
    r'\$\(\s*(?:realpath|readlink\s+-f)\s+(?:--\s+)?(["\']?)([^)"\'\n]+)\1\s*\)'
)
_CASE_HEADER_RE = re.compile(r'^case\s+(.+?)\s+in(?:\s|$)')
_CASE_OPEN_NO_IN_RE = re.compile(r'^case\s+\S+$')
_CASE_IN_ONLY_RE = re.compile(r'^in(?:\s|$)')
_CF_OPEN_KW_RE = re.compile(r'^(if|elif|else|then|do|for|while|until|select)(?:\s|$)')
_CF_CLOSE_KW_RE = re.compile(r'^(fi|done|esac)(?=\s|[)}<>]|$)')
_CF_LEADING_PEEK_RE = re.compile(
    r'^(?:if|elif|else|then|do|for|while|until|select|case|fi|done|esac)(?=\s|[)}<>]|$)'
)
_SHELL_VAR_NAME = r'(?:[A-Za-z_][A-Za-z0-9_]*|[1-9])'
_POSITIONAL_KEYS = tuple(str(i) for i in range(1, 10))
_POSITIONAL_LIT_KEYS = frozenset('@lit:' + k for k in _POSITIONAL_KEYS)
_GIT_NOEXEC_SUBCOMMANDS = frozenset({
    'show', 'diff', 'log', 'status', 'ls-files', 'ls-tree', 'rev-parse', 'archive',
    'cat-file', 'checkout', 'add', 'commit', 'blame', 'grep', 'diff-tree', 'merge-base',
    'format-patch', 'apply', 'restore', 'reset', 'rm', 'mv', 'stash', 'branch', 'tag',
    'fetch', 'pull', 'push', 'clone', 'describe', 'shortlog', 'rev-list', 'check-ignore',
    'worktree',
})
_GIT_REV_PATH_RE = re.compile(
    r'^(?:[0-9a-fA-F]{7,40}|(?:HEAD|FETCH_HEAD|ORIG_HEAD|MERGE_HEAD)(?:[~^][0-9]*)*):[^/\s]'
)
_DOCKER_VOL_SPEC_RE = re.compile(
    r'(?:^|\s)(?:-v|--volume)(?:\s+|=)["\']?((?:\$\{[^}]*\}|[^\s"\':])+):(/[^:\s"\']+)(?::[^\s"\']*)?["\']?'
)
_DOCKER_MOUNT_DST_RE = re.compile(
    r'(?:^|\s)--mount(?:\s+|=)["\']?([^\s"\']+)["\']?'
)
_SCRIPT_DIR_VAR_RE = re.compile(
    r'(?:^|[;\s])(?:(?:export|local|readonly)\s+)?([A-Za-z_][A-Za-z0-9_]*)=["\']?'
    r'((?:/|\$\{' + _SHELL_VAR_NAME + r'(?::-[^}"\'\s`$|;&<>()]*)?\}|\$' + _SHELL_VAR_NAME + r')'
    r'[^"\'\s$`|;&<>()]*)["\']?'
)
# Any assignment target, resolvable or not (a reassignment we cannot resolve makes the old value stale).
_SHELL_ASSIGN_TARGET_RE = re.compile(
    r'(?:^|[;\s(])(?:(?:export|local|readonly|declare(?:\s+-[A-Za-z]+)*)\s+)?([A-Za-z_][A-Za-z0-9_]*)\+?='
)
# groups: braced name, ``:-`` default, bare name, rest
_SCRIPT_VAR_PREFIX_RE = re.compile(
    r'^\$(?:\{(' + _SHELL_VAR_NAME + r')(?::-([^}]*))?\}|(' + _SHELL_VAR_NAME + r'))/(.+)$'
)
# Marker keys kept next to resolved directory variables (never valid shell names):
# '@set:X' X was assigned a value we cannot resolve; '@set:*' anything may be set (eval/source);
# '@lit:X' X holds a known non-path literal (e.g. WT=qwen552-s5).
_VAR_SET_MARK = '@set:'
_VAR_ANY_SET = '@set:*'
_VAR_LIT_MARK = '@lit:'
_VAR_AMBIG_MARK = '@ambig:'
_ASSIGN_VALUE_RE = re.compile(
    r'([A-Za-z_][A-Za-z0-9_]*)\+?=((?:"[^"]*"|\'[^\']*\'|\$\{[^}]*\}|[^\s;&|"\'])*)'
)
_LITERAL_VALUE_RE = re.compile(r'^[A-Za-z0-9_.,:@%+=-][A-Za-z0-9_./,:@%+=-]*$')
_SHELL_OTHER_SET_RE = re.compile(
    r'(?:^|[;\s&|(])(?:for\s+([A-Za-z_][A-Za-z0-9_]*)\s+in\b|printf\s+-v\s+([A-Za-z_][A-Za-z0-9_]*)'
    r'|getopts\s+\S+\s+([A-Za-z_][A-Za-z0-9_]*)|(?:read|mapfile|readarray)\b((?:\s+-[A-Za-z]+(?:\s+[^\s-]\S*)?)*'
    r'(?:\s+[A-Za-z_][A-Za-z0-9_]*)+))'
)
_SHELL_EVAL_RE = re.compile(r'(?:^|[;\s&|(])eval\s')
_SCRIPT_MKTEMP_VAR_RE = re.compile(
    r'(?:^|[;\s])(?:(?:export|local|readonly)\s+)?([A-Za-z_][A-Za-z0-9_]*)=["\']?\$\(\s*mktemp\b'
)
_INLINE_PATH_VAR_RE = re.compile(
    r'\$(?:\{(' + _SHELL_VAR_NAME + r')(?::-([^}]*)|:?\?[^}]*)?\}|(' + _SHELL_VAR_NAME + r'))'
)
_SCRIPT_REF_TOKEN_RE = re.compile(
    r'(?<![A-Za-z0-9_./$})-])'
    r'((?:\$\{[A-Za-z_][A-Za-z0-9_]*\}/|\$[A-Za-z_][A-Za-z0-9_]*/)?'
    r'(?:/|\./|\.\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9][A-Za-z0-9._-]*\.(?:sh|bash|py))'
    r'(?![A-Za-z0-9_.-])'
)
_HEREDOC_START_RE = re.compile(
    r'(?<!<)<<(?!<)(-?)\s*(?:["\']([A-Za-z_][A-Za-z0-9_-]*)["\']|\\?([A-Za-z_][A-Za-z0-9_-]*))(?![A-Za-z0-9_-])'
)
_SHELL_INTERP_RE = re.compile(r'^(?:ba|z|da|k)?sh$')
_PYTHON_INTERP_RE = re.compile(r'^python[0-9.]*$')
_PYTEST_EXE_RE = re.compile(r'^pytest(?:-[0-9.]+)?$')
_TRANSPARENT_WRAPPERS = frozenset({'exec', 'command', 'nohup', 'setsid', 'time', 'builtin'})
_SHELL_LEADING_KEYWORDS = frozenset({'!', 'if', 'while', 'until', 'then', 'do', 'else', 'elif', '{'})
_SUDO_ARG_FLAGS = frozenset({'-u', '-g', '-h', '-p', '-C', '-D', '-r', '-t', '-T', '-U', '--user', '--group',
                             '--host', '--prompt', '--close-from', '--chdir', '--role', '--type',
                             '--command-timeout', '--other-user'})
# Python interpreters held in shell variables: `"$PY" -m pytest`, `$PYTHON script.py`, `${GATE_PY}`.
_PY_VAR_NAME_RE = re.compile(r'^(?:[A-Za-z0-9]+_)*PY(?:THON)?[0-9.]*(?:_(?:BIN|EXE|CMD|INTERP))?$', re.IGNORECASE)
_SHELL_VAR_REF_TOKEN_RE = re.compile(r'^\$(?:\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|([A-Za-z_][A-Za-z0-9_]*))$')
_PY_INTERP_ASSIGN_RE = re.compile(
    r'(?:^|[;\s])(?:(?:export|local|readonly)\s+)?([A-Za-z_][A-Za-z0-9_]*)=["\']?([^"\'\s;|&]+)'
)
_PY_INTERP_MARK = '@py:'
_SHELL_FUNC_DEF_RE = re.compile(
    r'^\s*(?:function\s+[A-Za-z_][A-Za-z0-9_:.-]*\s*(?:\(\s*\))?|[A-Za-z_][A-Za-z0-9_:.-]*\s*\(\s*\))\s*(?:\{|$)'
)
_SHELL_BRACE_OPEN_RE = re.compile(r'(?:^|[\s;&|()])\{(?=\s|$)')
_SHELL_BRACE_CLOSE_RE = re.compile(r'(?:^|[\s;&|])\}(?=[\s;&|)<>]|$)')
_SHELL_SHIFT_RE = re.compile(r'(?:^|[\s;&|({])(?:shift(?:\s+\d+)?|set\s+--)(?=[\s;&|)}]|$)')
_POSITIONAL_REF_RE = re.compile(r'\$(?:\{[1-9](?::-[^}]*|:?\?[^}]*)?\}|[1-9])')
_CAT_HEREDOC_SUBST_RE = re.compile(
    r'^\s*\$\(\s*cat\s*<<(-?)\s*["\']?([A-Za-z_][A-Za-z0-9_-]*)["\']?[ \t]*\n(.*?)\n[ \t]*\2[ \t]*\n?\s*\)\s*$',
    re.DOTALL,
)
_ENV_ASSIGN_TOKEN_RE = re.compile(r'^([A-Za-z_][A-Za-z0-9_]*)=(.*)$')
_REDIR_OP_ONLY_RE = re.compile(r'^(?:\d*(?:<<<|<<-?|>>?|<>|<|>&|<&)|&>>?)$')
_REDIR_ATTACHED_RE = re.compile(r'^(?:\d*(?:<<<|<<-?|>>?|<>|<|>&|<&)|&>>?).+$')
_STDOUT_REDIR_RE = re.compile(r'^(?:1?>>?|&>>?)')
_HEREDOC_PIPE_PASSTHROUGH_EXES = frozenset({'cat', 'tee', 'sed', 'tr', 'envsubst', 'awk', 'grep'})
_UNKNOWN_CD_DIR = object()
# cwd is a container-internal path (``cd /workspace/...`` inside a container command): relative
# refs there are container paths, ignored like absolute container paths.
_CONTAINER_CD_DIR = object()
_CLEAN_GIT_BASE_REFS = (
    ('refs/remotes/origin/dev', 'origin/dev'),
    ('refs/heads/dev', 'dev'),
    ('refs/remotes/origin/main', 'origin/main'),
    ('refs/heads/main', 'main'),
)


def _extract_wip_refs_from_text(text: str) -> tuple[list[str], list[str]]:
    """Extract WIP container/instance/slot tokens and WIP root paths from command or wrapper script text."""
    if not text:
        return [], []
    tokens: list[str] = []
    seen_toks: set[str] = set()
    paths: list[str] = []
    seen_paths: set[str] = set()

    def add_tok(raw: str, *, add_wip_alias: bool = False) -> None:
        val = raw.strip().strip('"\'`,;:')
        if len(val) < 2 or val.startswith('$') or val.lower() in _WIP_TOKEN_NOISE:
            return
        if val not in seen_toks:
            seen_toks.add(val)
            tokens.append(val)
        if add_wip_alias and not val.startswith(('wip-', 'cuteafd-')):
            alias = f'wip-{val}'
            if alias not in seen_toks:
                seen_toks.add(alias)
                tokens.append(alias)

    def add_path(raw: str) -> None:
        val = raw.strip().strip('"\'`,;:')
        if val.startswith('/') and val not in seen_paths:
            seen_paths.add(val)
            paths.append(val)

    for m in WIP_CONTAINER_SEARCH_RE.finditer(text):
        add_tok(m.group(1))
        if m.group(2):
            add_tok(m.group(2), add_wip_alias=True)
    for m in _WIP_PATH_SEGMENT_RE.finditer(text):
        inst = m.group(1) or m.group(2) or m.group(3)
        if inst:
            add_tok(inst, add_wip_alias=True)
    for m in _WIP_BARE_PREFIX_RE.finditer(text):
        inst = m.group(1)
        low = inst.lower()
        if (
            low not in _BARE_WIP_TOKEN_EXCLUDED
            and not low.endswith(_BARE_WIP_TOKEN_EXCLUDED_EXTS)
            and not low.startswith(('cards-', 'slot-', 'slots-', 'run-', 'dev-image', 'artifacts'))
        ):
            add_tok(inst, add_wip_alias=True)
    for m in _WIP_SCRIPT_ARM_RE.finditer(text):
        add_tok(m.group(1), add_wip_alias=True)
        add_tok(m.group(2))
    for m in _WIP_SCRIPT_FLAG_RE.finditer(text):
        add_tok(m.group(1), add_wip_alias=True)
    for m in (*_WIP_SCRIPT_ASSIGN_RE.finditer(text), *_WIP_SCRIPT_ASSIGN_DEFAULT_RE.finditer(text)):
        val = m.group(1)
        if '/' in val:
            if val.startswith('/'):
                add_path(val)
            for pm in _WIP_PATH_SEGMENT_RE.finditer(val):
                inst = pm.group(1) or pm.group(2) or pm.group(3)
                if inst:
                    add_tok(inst, add_wip_alias=True)
        else:
            add_tok(val, add_wip_alias=True)
    return tokens, paths


def _read_bounded_regular_script(
    path: Path,
    max_bytes: int = _JOB_SCRIPT_MAX_BYTES,
    *,
    require_same_uid: bool = False,
) -> tuple[str, str, str, tuple[int, int] | None]:
    """Read at most max_bytes from a regular local script file using O_NOFOLLOW|O_NONBLOCK.

    Returns ``(text, status, detail, inode_id)`` where ``status`` is one of
    ``'ok'``, ``'truncated'``, ``'missing'``, ``'non_regular'``, or ``'unreadable'``.
    """
    flags = (
        os.O_RDONLY
        | getattr(os, 'O_NONBLOCK', 0)
        | getattr(os, 'O_NOFOLLOW', 0)
        | getattr(os, 'O_CLOEXEC', 0)
    )
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        return '', 'missing', f'script not found: {path}', None
    except OSError as error:
        return '', 'unreadable', f'cannot open script {path}: {error}', None
    try:
        st = os.fstat(fd)
        inode_id = (st.st_dev, st.st_ino)
        if not stat.S_ISREG(st.st_mode):
            return '', 'non_regular', f'non-regular script file (mode={oct(st.st_mode)}): {path}', inode_id
        if require_same_uid and st.st_uid != os.getuid():
            return '', 'unreadable', f'script owner uid {st.st_uid} != current uid {os.getuid()}: {path}', inode_id
        chunks: list[bytes] = []
        remaining = max_bytes + 1
        while remaining > 0:
            chunk = os.read(fd, min(16384, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b''.join(chunks)
        if len(raw) > max_bytes:
            return (
                raw[:max_bytes].decode('utf-8', errors='replace'),
                'truncated',
                f'script exceeds {max_bytes} byte scan limit ({st.st_size} bytes): {path}',
                inode_id,
            )
        return raw.decode('utf-8', errors='replace'), 'ok', '', inode_id
    except OSError as error:
        return '', 'unreadable', f'cannot read script {path}: {error}', None
    finally:
        os.close(fd)


def _path_within_roots(candidate: Path, allowed_roots: tuple[Path, ...]) -> bool:
    for root in allowed_roots:
        try:
            if candidate == root or candidate.is_relative_to(root):
                return True
        except ValueError:
            continue
    return False


def _agent_scratch_brain_roots() -> tuple[Path, ...]:
    """Return canonical same-UID non-symlink, non-group/world-writable agent brain roots."""
    try:
        home = Path.home()
    except OSError:
        return ()
    uid = os.getuid()
    roots: list[Path] = []
    for cand in (
        home / '.gemini' / 'antigravity-cli' / 'brain',
        home / '.gemini' / 'agy2-home' / '.gemini' / 'antigravity-cli' / 'brain',
    ):
        try:
            st = os.lstat(cand)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                continue
            if st.st_uid != uid or (st.st_mode & 0o022):
                continue
            real_c = Path(os.path.realpath(cand))
            if real_c not in roots:
                roots.append(real_c)
        except OSError:
            continue
    return tuple(roots)


def _is_agent_scratch_script(candidate: Path, brain_roots: tuple[Path, ...]) -> bool:
    """True when candidate sits under a verified agent brain root ``<brain>/<conv_id>/scratch/...``."""
    for brain_root in brain_roots:
        try:
            rel = candidate.relative_to(brain_root)
        except ValueError:
            continue
        parts = rel.parts
        if (
            len(parts) >= 3
            and parts[1] == 'scratch'
            and bool(parts[0])
            and not parts[0].startswith('.')
            and parts[0] not in ('.', '..')
        ):
            return True
    return False


def _is_allowed_script_path(
    candidate: Path,
    allowed_roots: tuple[Path, ...],
    *,
    agent_brain_roots: tuple[Path, ...] = (),
) -> bool:
    return _path_within_roots(candidate, allowed_roots) or _is_agent_scratch_script(candidate, agent_brain_roots)


def _is_container_internal_path(
    norm_path: Path,
    *,
    extra_prefixes: tuple[str, ...] = (),
) -> bool:
    """True ONLY when norm_path matches a known or declared container mount prefix and does NOT exist on the host."""
    s = norm_path.as_posix()
    prefixes = (*_CONTAINER_INTERNAL_PREFIXES, *extra_prefixes) if extra_prefixes else _CONTAINER_INTERNAL_PREFIXES
    if not any(s.startswith(prefix) for prefix in prefixes):
        return False
    try:
        return not os.path.lexists(norm_path)
    except OSError:
        return False


def _tracked_repo_root(resolved_path: Path, allowed_roots: tuple[Path, ...]) -> Path | None:
    """The CuteAFD checkout (inside allowed roots) that contains resolved_path, if any."""
    for parent in resolved_path.parents:
        if not _path_within_roots(parent, allowed_roots):
            continue
        if (parent / 'scripts' / 'lib' / 'release-common.sh').is_file():
            return parent
    return None


def _sanitized_git_env() -> dict[str, str]:
    """Strip all GIT_* env vars so caller hooks/GIT_DIR cannot poison repo queries."""
    return {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}


# One `git ls-files -s --debug -z` entry: mode, object id, stage, path, then the cached stat data.
_INDEX_DEBUG_ENTRY_RE = re.compile(
    rb'(\d{6}) ([0-9a-f]{40,64}) (\d)\t([^\0]*)\0'
    rb' +ctime: (\d+):(\d+)\n +mtime: (\d+):(\d+)\n +dev: (\d+)\tino: (\d+)\n'
    rb' +uid: (\d+)\tgid: (\d+)\n +size: (\d+)\tflags: ([0-9a-f]+)\n'
)


def _get_tracked_clean_repo_files(
    repo_root: Path,
    cache: dict[Path, frozenset[str] | None],
) -> frozenset[str] | None:
    """Return git-tracked POSIX relative paths under repo_root matching the canonical base ref
    with zero staged, unstaged, or branch-committed edits (cached per run).

    Read-only and filter-free: git only reads the index and object store (``ls-files --debug``,
    ``diff-index --cached``, a tree-to-tree ``base...HEAD`` diff). Git never reads worktree
    content, so no clean filter (from .gitattributes, ``$GIT_DIR/info/attributes`` or any
    config), fsmonitor or hook can run, and nothing refreshes or writes ``.git/index`` (``git diff
    HEAD`` did, racing a concurrent ``git add``/``git commit`` in an agent's live worktree).
    Unstaged edits are found by comparing each file's lstat with the index's cached stat data; a
    mismatch or a racily-clean entry (mtime not older than the index) counts as modified.

    Fails closed (returns ``None``, meaning scan everything) on any git error, an unparseable
    index listing, or when no canonical base ref (``origin/dev``, ``dev``, ``origin/main``,
    ``main``) exists.
    """
    if repo_root in cache:
        return cache[repo_root]
    if not os.path.lexists(repo_root / '.git'):
        cache[repo_root] = None
        return None
    git_env = _sanitized_git_env()
    git_base_cmd = ['git', '--no-optional-locks', '-c', 'core.fsmonitor=false', '-C', str(repo_root)]
    try:
        res_idx = subprocess.run(
            [*git_base_cmd, 'ls-files', '-s', '--debug', '-z'],
            capture_output=True, timeout=5, env=git_env,
        )
        res_index_path = subprocess.run(
            [*git_base_cmd, 'rev-parse', '--git-path', 'index'],
            capture_output=True, timeout=5, env=git_env,
        )
        if res_idx.returncode != 0 or res_index_path.returncode != 0:
            cache[repo_root] = None
            return None
        index_path = Path(res_index_path.stdout.decode('utf-8', errors='surrogateescape').strip())
        if not index_path.is_absolute():
            index_path = repo_root / index_path
        index_mtime_ns = os.stat(index_path).st_mtime_ns
        tracked: set[str] = set()
        pos = 0
        data = res_idx.stdout
        for m in _INDEX_DEBUG_ENTRY_RE.finditer(data):
            if m.start() != pos:
                cache[repo_root] = None
                return None
            pos = m.end()
            if m.group(3) != b'0' or m.group(1) not in (b'100644', b'100755'):
                continue
            rel = m.group(4).decode('utf-8', errors='surrogateescape')
            try:
                st = os.lstat(repo_root / rel)
            except OSError:
                continue
            if (
                not stat.S_ISREG(st.st_mode)
                or (st.st_size & 0xFFFFFFFF) != int(m.group(13))
                or st.st_mtime_ns != int(m.group(7)) * 1_000_000_000 + int(m.group(8))
                or st.st_ctime_ns != int(m.group(5)) * 1_000_000_000 + int(m.group(6))
                or (int(m.group(10)) and (st.st_ino & 0xFFFFFFFF) != int(m.group(10)))
                or st.st_mtime_ns >= index_mtime_ns
            ):
                continue
            tracked.add(rel)
        if pos != len(data):
            cache[repo_root] = None
            return None
        # Subtract staged edits (index vs HEAD; no worktree access).
        res_staged = subprocess.run(
            [
                *git_base_cmd, 'diff-index', '--cached', '--name-only', '-z', '--no-renames',
                '--ignore-submodules=all', 'HEAD',
            ],
            capture_output=True, timeout=5, env=git_env,
        )
        if res_staged.returncode != 0:
            cache[repo_root] = None
            return None
        tracked -= {p.decode('utf-8', errors='surrogateescape') for p in res_staged.stdout.split(b'\0') if p}
        # Subtract files added or modified on this branch relative to canonical integration base ref.
        res_refs = subprocess.run(
            [
                *git_base_cmd,
                'for-each-ref',
                '--format=%(refname)',
                *(full for full, _short in _CLEAN_GIT_BASE_REFS),
            ],
            capture_output=True, timeout=5, env=git_env,
        )
        if res_refs.returncode != 0:
            cache[repo_root] = None
            return None
        present_refs = {
            line.decode('utf-8', errors='surrogateescape').strip()
            for line in res_refs.stdout.splitlines()
            if line.strip()
        }
        base_ref = next((full for full, _short in _CLEAN_GIT_BASE_REFS if full in present_refs), None)
        if base_ref is None:
            cache[repo_root] = None
            return None
        res_branch = subprocess.run(
            [
                *git_base_cmd,
                'diff', '--no-ext-diff', '--no-textconv', '--no-renames', '--name-only', '-z',
                f'{base_ref}...HEAD',
            ],
            capture_output=True, timeout=5, env=git_env,
        )
        if res_branch.returncode != 0:
            cache[repo_root] = None
            return None
        if res_branch.stdout:
            tracked -= {p.decode('utf-8', errors='surrogateescape') for p in res_branch.stdout.split(b'\0') if p}
        frozen = frozenset(tracked)
        cache[repo_root] = frozen
        return frozen
    except (OSError, subprocess.SubprocessError):
        cache[repo_root] = None
        return None


def _is_tracked_repo_driver(
    resolved_path: Path,
    allowed_roots: tuple[Path, ...],
    tracked_cache: dict[Path, frozenset[str] | None],
) -> bool:
    """Return True ONLY when resolved_path is a clean git-tracked file under an allowed CuteAFD checkout.

    Always called AFTER resolution and allowed-roots verification (never before), so an arbitrary
    local `./run.sh` in scratch/work/data or an untracked/modified script under a worktree is NEVER
    silently skipped, and out-of-root paths are NEVER stat'ed (only parents inside allowed roots).
    """
    repo_root = _tracked_repo_root(resolved_path, allowed_roots)
    if repo_root is None:
        return False
    tracked = _get_tracked_clean_repo_files(repo_root, tracked_cache)
    if tracked is None:
        return False
    try:
        rel = resolved_path.relative_to(repo_root).as_posix()
    except ValueError:
        return False
    return rel in tracked


def _expand_self_dir_exprs(
    line: str,
    script_dir: Path | None,
    dir_vars: dict[str, str] | None = None,
    *,
    cur_dir: Path | None = None,
) -> str:
    """Expand $(dirname "$0"), $(dirname "${BASH_SOURCE[0]}"), $(cd "$(dirname ...)" && pwd),
    ${BASH_SOURCE%/*}, ${0%/*}, $(dirname "$VAR"), and $(realpath ...) for known directories."""
    out = line
    if script_dir is not None:
        base_str = str(script_dir)

        def _repl_cd_pwd(m: re.Match) -> str:
            suffix = m.group(1) or ''
            if suffix:
                return os.path.normpath(base_str.rstrip('/') + '/' + suffix.lstrip('/'))
            return base_str

        out = _SELF_DIR_CD_PWD_RE.sub(_repl_cd_pwd, out)
        out = _SELF_DIR_DIRNAME_RE.sub(lambda _m: base_str, out)
        out = _SELF_DIR_PARAM_RE.sub(lambda _m: base_str, out)
    if dir_vars:
        def _repl_var_dirname(m: re.Match) -> str:
            vname = m.group(1) or m.group(2)
            if vname in dir_vars:
                return str(Path(dir_vars[vname]).parent)
            return m.group(0)

        def _repl_var_param(m: re.Match) -> str:
            vname = m.group(1)
            if vname in dir_vars:
                return str(Path(dir_vars[vname]).parent)
            return m.group(0)

        out = _VAR_DIRNAME_RE.sub(_repl_var_dirname, out)
        out = _VAR_PARAM_DIRNAME_RE.sub(_repl_var_param, out)
    if (dir_vars or cur_dir is not None) and ('realpath' in out or 'readlink' in out):
        _vars = dir_vars or {}

        def _repl_var_realpath(m: re.Match) -> str:
            quote = m.group(1)
            raw_arg = m.group(2).strip()
            if not raw_arg or raw_arg.startswith('-'):
                return m.group(0)
            if not quote and any(ch.isspace() for ch in raw_arg):
                return m.group(0)
            resolved = _resolve_var_expr(raw_arg, _vars)
            if resolved is None or '$' in resolved or '`' in resolved:
                return m.group(0)
            if not resolved.startswith('/'):
                if cur_dir is None:
                    return m.group(0)
                resolved = str(cur_dir / resolved)
            normed = os.path.normpath(resolved)
            if not normed.startswith('/') or normed.startswith('/mnt/'):
                return m.group(0)
            return normed

        out = _VAR_REALPATH_RE.sub(_repl_var_realpath, out)
    return out


def _python_interp_value(raw_val: str, dir_vars: dict[str, str]) -> bool:
    """True when an assignment value names a Python interpreter (``/x/.venv/bin/python``,
    ``python3``, ``${PY:-python3}``, ``$OTHER_PY``)."""
    val = raw_val.strip().strip('"\'')
    if not val:
        return False
    tail = re.split(r'[/:=\s(-]', val.rstrip('})'))[-1]
    if _PYTHON_INTERP_RE.fullmatch(tail):
        return True
    vm = _SHELL_VAR_REF_TOKEN_RE.match(val)
    if vm is not None:
        ref = vm.group(1) or vm.group(3)
        return _is_python_var(ref, dir_vars)
    return False


def _is_python_var(name: str, dir_vars: dict[str, str]) -> bool:
    if name in dir_vars and not name.startswith(_PY_INTERP_MARK):
        return bool(_PYTHON_INTERP_RE.fullmatch(Path(dir_vars[name]).name))
    return (_PY_INTERP_MARK + name) in dir_vars or bool(_PY_VAR_NAME_RE.fullmatch(name))


def _interp_exe_name(tok: str, dir_vars: dict[str, str]) -> str:
    """Basename of an argv[0] token, resolving a ``$VAR`` / ``${VAR}`` interpreter variable."""
    vm = _SHELL_VAR_REF_TOKEN_RE.match(tok)
    if vm is not None:
        name = vm.group(1) or vm.group(3)
        if name in dir_vars:
            return Path(dir_vars[name]).name
        if _is_python_var(name, dir_vars):
            return 'python3'
        return tok
    return Path(tok).name


def _resolve_shell_var(name: str, default: str | None, dir_vars: dict[str, str], depth: int = 0) -> str | None:
    """Value of ``$name`` / ``${name:-default}``: the known value, else the default only when
    nothing we scanned may have set ``name`` (the job's environment is controlled), else None."""
    if name in dir_vars:
        return dir_vars[name]
    lit = dir_vars.get(_VAR_LIT_MARK + name)
    if lit is not None:
        return lit
    if default is None or (_VAR_SET_MARK + name) in dir_vars or _VAR_ANY_SET in dir_vars:
        return None
    if name in _POSITIONAL_KEYS:
        return None  # an unbound positional may still have been passed
    if not default or '`' in default or '$(' in default:
        return None
    if '$' not in default:
        return default
    if depth >= 2:
        return None
    return _resolve_var_expr(default, dir_vars, depth + 1)


def _resolve_var_expr(raw_val: str, dir_vars: dict[str, str], depth: int = 0) -> str | None:
    """Resolve a word made of literal text and ``$X`` / ``${X}`` / ``${X:-default}`` parts
    (``/abs/${WT:-x}``, ``$D/sub``); None when any part is unknown or it runs a command."""
    if '`' in raw_val or '$(' in raw_val:
        return None
    if '$' not in raw_val:
        return raw_val
    unresolved = False

    def _sub(m: re.Match) -> str:
        nonlocal unresolved
        val = _resolve_shell_var(m.group(1) or m.group(3), m.group(2), dir_vars, depth)
        if val is None:
            unresolved = True
            return m.group(0)
        return val

    out = _INLINE_PATH_VAR_RE.sub(_sub, raw_val)
    if unresolved or '$' in out:
        return None
    return out


def _forget_shell_var(dir_vars: dict[str, str], vname: str, *, ambiguous: bool = False) -> None:
    dir_vars.pop(vname, None)
    dir_vars.pop(_VAR_LIT_MARK + vname, None)
    dir_vars[_VAR_SET_MARK + vname] = '1'
    if ambiguous:
        dir_vars[_VAR_AMBIG_MARK + vname] = '1'
    else:
        dir_vars.pop(_VAR_AMBIG_MARK + vname, None)


def _expr_refs_ambiguous_var(raw_val: str, dir_vars: dict[str, str]) -> bool:
    if not raw_val or '$' not in raw_val or not dir_vars:
        return False
    for m in _INLINE_PATH_VAR_RE.finditer(raw_val):
        ref = m.group(1) or m.group(3)
        if ref and (_VAR_AMBIG_MARK + ref) in dir_vars:
            return True
    return False


def _set_shell_var(dir_vars: dict[str, str], vname: str, raw_val: str) -> None:
    """Record ``vname=raw_val``: an absolute path, a known literal, or unknown (forgotten)."""
    resolved = _resolve_var_expr(raw_val, dir_vars) if raw_val else None
    if resolved is not None and resolved.startswith('/'):
        dir_vars[vname] = os.path.normpath(resolved)
        dir_vars.pop(_VAR_LIT_MARK + vname, None)
        dir_vars.pop(_VAR_SET_MARK + vname, None)
        dir_vars.pop(_VAR_AMBIG_MARK + vname, None)
        return
    lit = resolved if resolved is not None else raw_val
    if lit and _LITERAL_VALUE_RE.fullmatch(lit):
        dir_vars.pop(vname, None)
        dir_vars[_VAR_LIT_MARK + vname] = lit
        dir_vars.pop(_VAR_SET_MARK + vname, None)
        dir_vars.pop(_VAR_AMBIG_MARK + vname, None)
        return
    # Propagate ambiguity when an unresolvable assignment depends on an ambiguous branch var,
    # an unexpanded $(realpath/readlink ...), or a script-path expression.
    ambig = bool(raw_val) and (
        _expr_refs_ambiguous_var(raw_val, dir_vars)
        or 'realpath' in raw_val
        or 'readlink' in raw_val
        or raw_val.endswith(_JOB_SCRIPT_EXTENSIONS)
    )
    _forget_shell_var(dir_vars, vname, ambiguous=ambig)


def _merge_cmd_vars(cur_vars: dict[str, str], extra_vars: dict[str, str]) -> dict[str, str]:
    """Overlay a command's ``VAR=...`` prefix assignments (same marker semantics)."""
    if not extra_vars:
        return cur_vars
    merged = dict(cur_vars)
    for k, v in extra_vars.items():
        if k.startswith((_VAR_SET_MARK, _VAR_LIT_MARK)):
            name = k.split(':', 1)[1]
            merged.pop(name, None)
            merged.pop(_VAR_LIT_MARK + name, None)
            merged.pop(_VAR_SET_MARK + name, None)
            merged.pop(_VAR_AMBIG_MARK + name, None)
        elif not k.startswith('@'):
            merged.pop(_VAR_LIT_MARK + k, None)
            merged.pop(_VAR_SET_MARK + k, None)
            merged.pop(_VAR_AMBIG_MARK + k, None)
        merged[k] = v
    return merged


def _cd_sentinel(cd_dir: object) -> object | None:
    return cd_dir if cd_dir is _UNKNOWN_CD_DIR or cd_dir is _CONTAINER_CD_DIR else None


def _drop_positional_vars(dir_vars: dict[str, str]) -> None:
    for k in _POSITIONAL_KEYS:
        dir_vars.pop(k, None)
        dir_vars.pop(_VAR_LIT_MARK + k, None)


def _update_script_dir_vars_from_line(
    line: str,
    dir_vars: dict[str, str],
    ephemeral_vars: set[str],
    *,
    script_dir: Path | None = None,
    cur_dir: Path | None = None,
) -> str:
    """Expand self-dir expressions on ``line`` and update ``dir_vars`` / ``ephemeral_vars`` in place.

    ``${X:-default}`` resolves to X when X is known and is unknown otherwise (X may be set at
    runtime by something we cannot see). An assignment whose value we cannot resolve forgets the
    variable instead of keeping a stale value. ``shift`` / ``set --`` forget positional parameters.

    Returns the expanded line.
    """
    expanded = _expand_self_dir_exprs(line, script_dir, dir_vars, cur_dir=cur_dir)
    shift_m = _SHELL_SHIFT_RE.search(expanded)
    if shift_m is not None:
        pos_m = _POSITIONAL_REF_RE.search(expanded)
        if pos_m is None or shift_m.start() < pos_m.start():
            _drop_positional_vars(dir_vars)
            shift_m = None
    mktemp_starts: set[int] = set()
    for m in _SCRIPT_MKTEMP_VAR_RE.finditer(expanded):
        vname = m.group(1)
        mktemp_starts.add(m.start(1))
        ephemeral_vars.add(vname)
        dir_vars.pop(vname, None)
    for am in _SHELL_ASSIGN_TARGET_RE.finditer(expanded):
        vname = am.group(1)
        if am.start(1) in mktemp_starts:
            continue
        # Any other assignment replaces a mktemp value: the var is no longer script-local scratch.
        ephemeral_vars.discard(vname)
        vm_full = _ASSIGN_VALUE_RE.match(expanded, am.start(1))
        raw_val = vm_full.group(2) if vm_full is not None else ''
        if len(raw_val) >= 2 and raw_val[0] == "'" and raw_val[-1] == "'" and "'" not in raw_val[1:-1]:
            raw_val = raw_val[1:-1]
            if '$' in raw_val or '`' in raw_val:
                _set_shell_var(dir_vars, vname, '')  # single-quoted: no expansion, not a path we follow
                continue
        else:
            raw_val = raw_val.replace('"', '')  # quote removal: D="$S"/x is $S/x
        _set_shell_var(dir_vars, vname, raw_val)
    for om in _SHELL_OTHER_SET_RE.finditer(expanded):
        names = [g for g in om.groups()[:3] if g]
        if om.group(4):
            names.extend(w for w in om.group(4).split() if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', w))
        for vname in names:
            _forget_shell_var(dir_vars, vname)
    for um in _SHELL_UNSET_RE.finditer(expanded):
        for vname in um.group(1).split():
            if not vname.startswith('-'):
                _forget_shell_var(dir_vars, vname)
    if _SHELL_EVAL_RE.search(expanded):
        _invalidate_shell_bindings(dir_vars, None)
    for pm in _PY_INTERP_ASSIGN_RE.finditer(expanded):
        if _python_interp_value(pm.group(2), dir_vars):
            dir_vars[_PY_INTERP_MARK + pm.group(1)] = '1'
        else:
            dir_vars.pop(_PY_INTERP_MARK + pm.group(1), None)
    # Re-run $(dirname "$VAR") / $(realpath ...) expansion once more if this line just defined a new var used later on the same line.
    if (dir_vars or cur_dir is not None) and (
        'dirname' in expanded or '%/*' in expanded or 'realpath' in expanded or 'readlink' in expanded
    ):
        expanded2 = _expand_self_dir_exprs(expanded, script_dir, dir_vars, cur_dir=cur_dir)
        if expanded2 != expanded:
            expanded = expanded2
            for m in _SCRIPT_DIR_VAR_RE.finditer(expanded):
                vname, raw_val = m.group(1), m.group(2)
                if raw_val.startswith('/'):
                    _set_shell_var(dir_vars, vname, raw_val)
                    ephemeral_vars.discard(vname)
    if shift_m is not None:
        _drop_positional_vars(dir_vars)
    return expanded


_SHELL_UNSET_RE = re.compile(r'(?:^|[;&|\s(])unset((?:\s+-[fvn])*(?:\s+[A-Za-z_][A-Za-z0-9_]*)+)')
# Assignments whose target we cannot read statically: `declare "$n"=..`, `printf -v "$v"`, `read "$v"`.
_SHELL_DYNAMIC_BIND_RE = re.compile(
    r'(?:^|[;&|\s(])(?:'
    r'(?:declare|typeset|export|local|readonly)(?:[ \t]+-[A-Za-z]+)*'
    r'(?:[ \t]+[A-Za-z_][A-Za-z0-9_]*(?:=(?:\([^)\n]*\)|"[^"\n]*"|\'[^\'\n]*\'|[^\s"\';&|(])*)?)*'
    r'|(?:read|mapfile|readarray)(?:[ \t]+-[A-Za-z]+)*(?:[ \t]+[A-Za-z_][A-Za-z0-9_]*)*'
    r'|unset(?:[ \t]+-[fvn])*(?:[ \t]+[A-Za-z_][A-Za-z0-9_]*)*'
    r'|printf[ \t]+-v|getopts[ \t]+\S+'
    r')[ \t]+["\']?\$\{?[A-Za-z_!@#0-9]'
)
# `local` / `declare` / `typeset` (without -g) inside a function: names that stay local to it.
_SHELL_LOCAL_DECL_RE = re.compile(
    r'(?:^|[;&|\s(])(?:local|typeset|declare(?![^;&|\n]*[ \t]-[A-Za-z]*g))((?:[ \t]+-[A-Za-z]+)*'
    r'(?:[ \t]+[A-Za-z_][A-Za-z0-9_]*(?:=(?:\([^)\n]*\)|"[^"\n]*"|\'[^\'\n]*\'|[^\s"\';&|(])*)?)+)'
)
_SHELL_POSITIONAL_RESET_RE = re.compile(r'(?:^|[;&|\s(])(?:shift|set\s+--)(?:\s|$|;)')


def _invalidate_shell_bindings(dir_vars: dict[str, str], names: frozenset[str] | None) -> None:
    """Forget bindings something we did not walk may have set: ``names``, or every binding (and
    every ``${X:-default}``) when ``names`` is None."""
    if names is None:
        dir_vars.clear()
        dir_vars[_VAR_ANY_SET] = '1'
        return
    for vname in names:
        _forget_shell_var(dir_vars, vname)


def _strip_subshell_text(text: str) -> str:
    """``text`` without the inside of ``$( )`` / ``( )`` / backticks (newlines kept): a ``cd`` there
    runs in a subshell and never moves the caller."""
    out: list[str] = []
    stack: list[bool] = []  # the double-quote state outside each open paren
    in_sq = in_dq = in_bq = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        i += 1
        if ch == '\n':
            out.append(ch)
            continue
        if escaped:
            escaped = False
        elif in_sq:
            in_sq = ch != "'"
        elif ch == '\\':
            escaped = True
        elif ch == '`':
            in_bq = not in_bq
            continue
        elif ch == '#' and not in_dq and (i == 1 or text[i - 2] in ' \t\n;&|('):
            j = text.find('\n', i)
            i = n if j < 0 else j  # a comment: its quotes and parens are prose
            continue
        elif ch == "'" and not in_dq:
            in_sq = True
        elif ch == '"':
            in_dq = not in_dq
        elif ch == '$' and i < n and text[i] == '(':
            stack.append(in_dq)
            in_dq = False
            i += 1
            continue
        elif ch == '(' and not in_dq:
            stack.append(False)
            continue
        elif ch == ')' and not in_dq and stack:
            in_dq = stack.pop()
            continue
        if not stack and not in_bq:
            out.append(ch)
    return ''.join(out)


_SHELL_SOURCE_OPERAND_RE = re.compile(
    r'(?:^|[;&|(]|\b(?:then|do|else))[ \t]*(?:source|\.)[ \t]+("[^"\n]*"|\'[^\'\n]*\'|[^\s;&|)]+)', re.M,
)


def _shell_text_binding_effects(
    text: str,
    script_dir: Path | None = None,
    follow_source=None,
) -> tuple[frozenset[str] | None, bool]:
    """(names ``text`` may assign when sourced, or None when any name may be; whether it may cd).

    Function bodies count as if called. A nested ``source`` counts through ``follow_source(path)``
    (the effects of a file we may trust, or None); one we cannot follow means any name."""
    if _SHELL_EVAL_RE.search(text) or _SHELL_DYNAMIC_BIND_RE.search(text):
        return None, True
    changes_cwd = bool(_SHELL_CD_WORD_RE.search(_strip_subshell_text(text)))
    names: set[str] = set()
    func_depth = 0
    func_locals: set[str] = set()
    for line, _bodies in _logical_shell_lines_with_heredocs(text):
        n_open = len(_SHELL_BRACE_OPEN_RE.findall(line))
        n_close = len(_SHELL_BRACE_CLOSE_RE.findall(line))
        if func_depth == 0 and _SHELL_FUNC_DEF_RE.match(line):
            func_locals = set()
            func_depth = max(n_open - n_close, 0) or (1 if n_open == 0 else 0)
            in_function = True
        elif func_depth > 0:
            func_depth = max(func_depth + n_open - n_close, 0)
            in_function = True
        else:
            in_function = False
        if in_function:
            for lm in _SHELL_LOCAL_DECL_RE.finditer(line):
                func_locals.update(
                    w.split('=', 1)[0] for w in lm.group(1).split()
                    if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', w.split('=', 1)[0])
                )
        line_names = {m.group(1) for m in _SHELL_ASSIGN_TARGET_RE.finditer(line)}
        line_names.update(m.group(1) for m in _SCRIPT_MKTEMP_VAR_RE.finditer(line))
        for om in _SHELL_OTHER_SET_RE.finditer(line):
            line_names.update(g for g in om.groups()[:3] if g)
            if om.group(4):
                line_names.update(w for w in om.group(4).split() if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', w))
        for um in _SHELL_UNSET_RE.finditer(line):
            line_names.update(w for w in um.group(1).split() if not w.startswith('-'))
        names.update(line_names - func_locals if in_function else line_names)
    if _SHELL_POSITIONAL_RESET_RE.search(text):
        names.update(_POSITIONAL_KEYS)
    source_ms = list(_SHELL_SOURCE_OPERAND_RE.finditer(text))
    if source_ms:
        expanded = _expand_self_dir_exprs(text, script_dir, {})
        values: dict[str, set[str]] = {}
        for am in _ASSIGN_VALUE_RE.finditer(expanded):
            values.setdefault(am.group(1), set()).add(am.group(2).replace('"', ''))
        for sm in _SHELL_SOURCE_OPERAND_RE.finditer(expanded):
            operand = sm.group(1).strip('"\'')
            vm = re.fullmatch(r'\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?', operand)
            targets = values.get(vm.group(1), set()) if vm is not None else {operand}
            if not targets or follow_source is None:
                return None, True
            for target in targets:
                if not target.startswith('/') or '$' in target or '`' in target:
                    return None, True
                nested = follow_source(Path(os.path.normpath(target)))
                if nested is None or nested[0] is None:
                    return None, True
                names.update(nested[0])
                changes_cwd = changes_cwd or nested[1]
    if changes_cwd:
        names.update(('PWD', 'OLDPWD'))
    return frozenset(names), changes_cwd


_LINE_REBINDS_ALL_RE = re.compile(r'(?:^|[;&|(]|\b(?:then|do|else))\s*(?:source|\.|eval|shift|set\s+--)(?:\s|$)')


def _line_stable_dir_vars(line: str, dir_vars: dict[str, str]) -> dict[str, str]:
    """The part of ``dir_vars`` that ``line`` cannot rebind: drops every name the line assigns
    (and everything when it sources, evals, shifts or resets the positional parameters)."""
    if not dir_vars or _LINE_REBINDS_ALL_RE.search(line):
        return {}
    names = {m.group(1) for m in _SHELL_ASSIGN_TARGET_RE.finditer(line)}
    for om in _SHELL_OTHER_SET_RE.finditer(line):
        names.update(g for g in om.groups()[:3] if g)
        if om.group(4):
            names.update(w for w in om.group(4).split() if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', w))
    if not names:
        return dir_vars
    return {k: v for k, v in dir_vars.items() if k not in names}


def _extract_script_dir_vars(
    text: str,
    *,
    script_dir: Path | None = None,
    base_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Extract literal, self-dir, and chained shell directory variables (e.g. D=/abs, T=$D, T=$D/sub)."""
    dir_vars: dict[str, str] = dict(base_env or {})
    ephemeral_vars: set[str] = set()
    for line in text.splitlines():
        if line.lstrip().startswith('#'):
            continue
        _update_script_dir_vars_from_line(line, dir_vars, ephemeral_vars, script_dir=script_dir)
    return dir_vars


def _find_unquoted_heredocs(line: str) -> list[tuple[str, bool]]:
    """Detect all unquoted heredoc starts ``<<DELIM`` / ``<<'DELIM'`` / ``<<-DELIM`` (ignoring ``<<<``)."""
    found: list[tuple[str, bool]] = []
    in_sq = False
    in_dq = False
    escaped = False
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if in_sq:
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == '\\':
                escaped = True
            elif ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == '\\':
            escaped = True
            i += 1
            continue
        if ch == "'":
            in_sq = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == '<' and i + 1 < n and line[i + 1] == '<':
            if (i > 0 and line[i - 1] == '<') or (i + 2 < n and line[i + 2] == '<'):
                i += 2
                continue
            m = _HEREDOC_START_RE.match(line, i)
            if m is not None:
                delim = m.group(2) or m.group(3)
                if delim:
                    found.append((delim, m.group(1) == '-'))
                i = m.end()
                continue
            i += 2
            continue
        i += 1
    return found


def _find_unquoted_heredoc(line: str) -> tuple[str, bool] | None:
    hds = _find_unquoted_heredocs(line)
    return hds[0] if hds else None


def _logical_shell_lines_with_heredocs(text: str) -> list[tuple[str, list[str]]]:
    """Split shell text into ``(logical_cmd, heredoc_bodies)`` pairs while preserving quoted
    multiline strings, joining backslash-newline continuations, skipping comments, and capturing
    closed heredoc bodies in order for interpreter inspection."""
    raw_lines = text.splitlines()
    out: list[tuple[str, list[str]]] = []
    n = len(raw_lines)
    # Heredoc close lookup: line text -> ascending line indexes, built once per text (keeps the
    # search linear when a file holds many unclosed `<<` starts).
    close_index: dict[bool, dict[str, list[int]]] = {}

    def _find_close(delim: str, strip_tabs: bool, start: int) -> int | None:
        idx_map = close_index.get(strip_tabs)
        if idx_map is None:
            idx_map = {}
            for k, rl in enumerate(raw_lines):
                idx_map.setdefault(rl.lstrip('\t') if strip_tabs else rl, []).append(k)
            close_index[strip_tabs] = idx_map
        hits = idx_map.get(delim)
        if not hits:
            return None
        pos = bisect.bisect_left(hits, start)
        return hits[pos] if pos < len(hits) else None

    i = 0
    while i < n:
        line = raw_lines[i]
        i += 1
        stripped = line.lstrip()
        if not stripped or stripped.startswith('#'):
            continue
        buf = line
        in_sq = False
        in_dq = False
        escaped = False
        scan_pos = 0
        start_i = i - 1
        while True:
            line_continued = False
            while scan_pos < len(buf):
                ch = buf[scan_pos]
                if escaped:
                    escaped = False
                    scan_pos += 1
                    continue
                if in_sq:
                    if ch == "'":
                        in_sq = False
                    scan_pos += 1
                    continue
                if in_dq:
                    if ch == '\\':
                        escaped = True
                    elif ch == '"':
                        in_dq = False
                    scan_pos += 1
                    continue
                if ch == '\\':
                    if scan_pos == len(buf) - 1:
                        buf = buf[:-1]
                        line_continued = True
                        break
                    escaped = True
                    scan_pos += 1
                    continue
                if ch == "'":
                    in_sq = True
                elif ch == '"':
                    in_dq = True
                elif ch == '#' and (scan_pos == 0 or buf[scan_pos - 1].isspace() or buf[scan_pos - 1] in ';|&('):
                    buf = buf[:scan_pos]
                    break
                scan_pos += 1
            if line_continued and i < n:
                buf += raw_lines[i]
                i += 1
                continue
            if (in_sq or in_dq) and i < n:
                buf += '\n' + raw_lines[i]
                scan_pos += 1
                i += 1
                continue
            break
        if in_sq or in_dq:
            # Unclosed quote hit EOF (e.g. truncated script) — emit start line alone and continue cleanly.
            if raw_lines[start_i].strip():
                out.append((raw_lines[start_i], []))
            i = start_i + 1
            continue
        heredoc_bodies: list[str] = []
        hds = _find_unquoted_heredocs(buf)
        if hds:
            search_from = i
            for delim, strip_tabs in hds:
                close_idx = _find_close(delim, strip_tabs, search_from)
                if close_idx is None:
                    break
                body_lines = [
                    rl.lstrip('\t') if strip_tabs else rl
                    for rl in raw_lines[search_from:close_idx]
                ]
                heredoc_bodies.append('\n'.join(body_lines))
                search_from = close_idx + 1
            i = search_from
        if buf.strip():
            out.append((buf, heredoc_bodies))
    return out


def _logical_shell_lines(text: str) -> list[str]:
    return [line for line, _ in _logical_shell_lines_with_heredocs(text)]


def _split_shell_subcommands_with_ops(line: str) -> list[tuple[str, str]]:
    """Split a single logical shell line on unquoted ``&&``, ``||``, ``;``, ``|``, and background ``&``,
    returning ``(subcommand, trailing_operator)`` pairs."""
    parts: list[tuple[str, str]] = []
    buf: list[str] = []
    in_sq = False
    in_dq = False
    escaped = False
    n = len(line)
    i = 0
    while i < n:
        ch = line[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if in_sq:
            buf.append(ch)
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if in_dq:
            buf.append(ch)
            if ch == '\\':
                escaped = True
            elif ch == '"':
                in_dq = False
            i += 1
            continue
        if ch == '\\':
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch == "'":
            in_sq = True
            buf.append(ch)
            i += 1
            continue
        if ch == '"':
            in_dq = True
            buf.append(ch)
            i += 1
            continue
        if ch == '#' and (not buf or buf[-1].isspace()):
            break
        if ch == ';':
            if i + 2 < n and line[i + 1] == ';' and line[i + 2] == '&':
                op, step = ';;&', 3
            elif i + 1 < n and line[i + 1] == ';':
                op, step = ';;', 2
            elif i + 1 < n and line[i + 1] == '&':
                op, step = ';&', 2
            else:
                op, step = ';', 1
            seg = ''.join(buf).strip()
            if seg or op != ';':
                parts.append((seg, op))
            buf = []
            i += step
            continue
        if ch == '|' and i + 1 < n and line[i + 1] == '|':
            seg = ''.join(buf).strip()
            if seg:
                parts.append((seg, '||'))
            buf = []
            i += 2
            continue
        if ch == '|':
            seg = ''.join(buf).strip()
            if seg:
                parts.append((seg, '|'))
            buf = []
            i += 1
            continue
        if ch == '&' and i + 1 < n and line[i + 1] == '&':
            seg = ''.join(buf).strip()
            if seg:
                parts.append((seg, '&&'))
            buf = []
            i += 2
            continue
        if ch == '&':
            prev_ch = line[i - 1] if i > 0 else ''
            next_ch = line[i + 1] if i + 1 < n else ''
            if prev_ch not in ('>', '<') and next_ch != '>':
                seg = ''.join(buf).strip()
                if seg:
                    parts.append((seg, '&'))
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    seg = ''.join(buf).strip()
    if seg:
        parts.append((seg, ''))
    return parts


def _split_shell_subcommands(line: str) -> list[str]:
    return [seg for seg, _op in _split_shell_subcommands_with_ops(line) if seg]


def _strip_shell_redirections(argv: list[str]) -> list[str]:
    """Remove shell redirection tokens (e.g. ``<<EOF``, ``<< EOF``, ``> file``, ``2>&1``) from argv."""
    cleaned: list[str] = []
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if _REDIR_OP_ONLY_RE.fullmatch(tok):
            i += 2
            continue
        if _REDIR_ATTACHED_RE.fullmatch(tok):
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    return cleaned


def _classify_heredoc_consumer(argv: list[str]) -> str | None:
    """Return ``'shell'`` or ``'python'`` when argv executes its stdin (heredoc) as code, else ``None``."""
    cleaned = _strip_shell_redirections(argv)
    if not cleaned or _is_container_subcommand(cleaned):
        return None
    exe = Path(cleaned[0]).name
    if exe == 'peerswarm' and '--' in cleaned[1:]:
        sep = cleaned.index('--', 1)
        return _classify_heredoc_consumer(cleaned[sep + 1:])
    if _SHELL_INTERP_RE.fullmatch(exe):
        read_stdin_flag = False
        i = 1
        n = len(cleaned)
        while i < n:
            tok = cleaned[i]
            if tok == '--':
                i += 1
                break
            if tok == '-':
                i += 1
                if i >= n:
                    read_stdin_flag = True
                break
            if tok.startswith('--'):
                i += 1
                continue
            if (tok.startswith('-') or tok.startswith('+')) and len(tok) > 1:
                flags = tok[1:]
                if 'c' in flags:
                    return None
                if 's' in flags:
                    read_stdin_flag = True
                if 'o' in flags:
                    i += 2
                    continue
                i += 1
                continue
            break
        if read_stdin_flag or i >= n:
            return 'shell'
        return None
    if _PYTHON_INTERP_RE.fullmatch(exe):
        i = 1
        n = len(cleaned)
        while i < n:
            tok = cleaned[i]
            if tok == '-':
                return 'python'
            if tok == '--':
                i += 1
                break
            if tok in ('-c', '-m'):
                return None
            if tok in ('-W', '-X', '-Q', '--check-hash-based-pycs'):
                i += 2
                continue
            if tok.startswith('--'):
                i += 1
                continue
            if tok.startswith('-') and len(tok) > 1:
                if 'c' in tok[1:] or 'm' in tok[1:]:
                    return None
                i += 1
                continue
            return None
        return 'python'
    return None


def _is_heredoc_pipe_passthrough(argv: list[str]) -> bool:
    """True for stdin pass-through commands (e.g. ``cat <<'EOF' | bash``) that do not redirect stdout to a file."""
    if not argv:
        return False
    exe = Path(argv[0]).name
    if exe not in _HEREDOC_PIPE_PASSTHROUGH_EXES:
        return False
    return not any(_STDOUT_REDIR_RE.match(tok) for tok in argv[1:])


def _set_env_prefix_var(extra_vars: dict[str, str], dir_vars: dict[str, str], name: str, raw_val: str) -> None:
    """``NAME=value cmd`` / ``env NAME=value cmd``: record NAME for cmd (abs path, literal, or unknown)."""
    scratch = dict(_merge_cmd_vars(dir_vars, extra_vars))  # never mutate the caller's vars
    _set_shell_var(scratch, name, raw_val)
    for k in (name, _VAR_LIT_MARK + name, _VAR_SET_MARK + name):
        extra_vars.pop(k, None)
        if k in scratch:
            extra_vars[k] = scratch[k]
    if _python_interp_value(raw_val, scratch):
        extra_vars[_PY_INTERP_MARK + name] = '1'


def _strip_transparent_command_wrappers(
    tokens: list[str],
    dir_vars: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Strip leading VAR=val assignments and exec/env/nice/timeout/nohup wrappers from argv tokens."""
    extra_vars: dict[str, str] = {}
    idx = 0
    n = len(tokens)
    while idx < n:
        tok = tokens[idx]
        if tok in _SHELL_LEADING_KEYWORDS:
            idx += 1
            continue
        em = _ENV_ASSIGN_TOKEN_RE.match(tok)
        if em is not None and not tok.startswith('/'):
            _set_env_prefix_var(extra_vars, dir_vars, em.group(1), em.group(2))
            idx += 1
            continue
        base = Path(tok).name
        if base in _TRANSPARENT_WRAPPERS:
            idx += 1
            continue
        if base == 'env':
            idx += 1
            while idx < n:
                t2 = tokens[idx]
                if t2 == '--':
                    idx += 1
                    break
                if t2 in ('-u', '-C', '-S', '--unset', '--chdir', '--split-string'):
                    idx += 2
                    continue
                if t2.startswith('-'):
                    idx += 1
                    continue
                em2 = _ENV_ASSIGN_TOKEN_RE.match(t2)
                if em2 is not None and not t2.startswith('/'):
                    _set_env_prefix_var(extra_vars, dir_vars, em2.group(1), em2.group(2))
                    idx += 1
                    continue
                break
            continue
        if base == 'nice':
            idx += 1
            if idx < n and tokens[idx] == '-n':
                idx += 2
            elif idx < n and tokens[idx].startswith('-') and len(tokens[idx]) > 1 and tokens[idx][1:].isdigit():
                idx += 1
            elif idx < n and tokens[idx].startswith('--adjustment='):
                idx += 1
            continue
        if base == 'timeout':
            idx += 1
            while idx < n and tokens[idx].startswith('-'):
                t2 = tokens[idx]
                if t2 in ('-k', '-s', '--kill-after', '--signal'):
                    idx += 2
                else:
                    idx += 1
            if idx < n:
                idx += 1  # skip duration argument
            continue
        if base == 'stdbuf':
            idx += 1
            while idx < n and tokens[idx].startswith('-'):
                t2 = tokens[idx]
                if t2 in ('-i', '-o', '-e'):
                    idx += 2
                else:
                    idx += 1
            continue
        if base == 'taskset':
            idx += 1
            has_cpulist = False
            while idx < n and tokens[idx].startswith('-'):
                t2 = tokens[idx]
                if t2 in ('-c', '--cpu-list'):
                    has_cpulist = True
                    idx += 2
                elif t2.startswith('--cpu-list='):
                    has_cpulist = True
                    idx += 1
                else:
                    idx += 1
            if not has_cpulist and idx < n:
                idx += 1  # positional affinity mask
            continue
        if base in ('ionice', 'choom'):
            idx += 1
            while idx < n and tokens[idx].startswith('-'):
                t2 = tokens[idx]
                if t2 in ('-c', '-n', '-p', '--class', '--classdata', '--adjust', '--pid'):
                    idx += 2
                else:
                    idx += 1
            continue
        if base == 'sudo':
            idx += 1
            while idx < n:
                t2 = tokens[idx]
                if t2 == '--':
                    idx += 1
                    break
                if t2 in _SUDO_ARG_FLAGS:
                    idx += 2
                    continue
                if t2.startswith('-'):
                    idx += 1
                    continue
                em2 = _ENV_ASSIGN_TOKEN_RE.match(t2)
                if em2 is not None and not t2.startswith('/'):
                    idx += 1
                    continue
                break
            continue
        if base == 'agent-sudo':
            idx += 1
            while idx < n and tokens[idx].startswith('-'):
                t2 = tokens[idx]
                idx += 1
                if t2 == '--':
                    break
                if t2 == '--agent-context':
                    idx += 1
            continue
        break
    return tokens[idx:], extra_vars


_ENV_VALUE_PREFIX_RE = re.compile(r'(?:^|[\s;&|])[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]\s]*\])?=["\']?$')
_SHELL_CD_WORD_RE = re.compile(r'(?:^|[;&|\s(])(?:cd|pushd|popd)(?=\s|$|;)')
_PY_QUOTED_SPAN_RE = re.compile(r'"(?:[^"\\\n]|\\.)*"|\'(?:[^\'\\\n]|\\.)*\'')
_CASE_PATTERN_PREFIX_RE = re.compile(r'^\s*\(?\s*[^\s()|;&]+(?:\s*\|\s*[^\s()|;&]+)*\s*\)')


def _python_docstring_starts(text: str, lines: list[str]) -> set[tuple[int, int]]:
    """Return ``(lineno, char_col)`` start positions of module/class/function docstrings in ``text``."""
    starts: set[tuple[int, int]] = set()
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, TypeError):
        return starts
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not node.body:
            continue
        first = node.body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            lineno = first.value.lineno
            byte_col = first.value.col_offset
            if 1 <= lineno <= len(lines):
                char_col = len(lines[lineno - 1].encode('utf-8')[:byte_col].decode('utf-8', errors='replace'))
                starts.add((lineno, char_col))
    return starts


def _python_string_literals_with_ctx(text: str) -> list[tuple[str, bool]]:
    """String-literal source spans of Python code paired with ``is_concat_suffix`` (True when
    immediately preceded by ``+``, e.g. ``t + '/scripts/build/verify.py'``).

    Skips module/class/function docstrings (prose, never executed).
    f-strings keep their ``{expr}`` text so a ``{root}/x.sh`` tail is not read as ``/x.sh``.
    Source that does not tokenize falls back to quoted spans on non-comment lines.
    """
    literals: list[tuple[str, bool]] = []
    fstart = getattr(tokenize, 'FSTRING_START', None)
    fend = getattr(tokenize, 'FSTRING_END', None)
    ignore_types = {
        tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.COMMENT,
    }
    try:
        lines = text.splitlines(keepends=True)
        docstring_starts = _python_docstring_starts(text, lines)
        offsets = [0]
        for ln in lines:
            offsets.append(offsets[-1] + len(ln))
        f_depth = 0
        f_begin = 0
        f_concat = False
        prev_op = ''
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if fstart is not None and tok.type == fstart:
                if f_depth == 0:
                    f_begin = offsets[tok.start[0] - 1] + tok.start[1]
                    f_concat = (prev_op == '+')
                f_depth += 1
            elif fend is not None and tok.type == fend:
                f_depth -= 1
                if f_depth == 0:
                    literals.append((text[f_begin:offsets[tok.end[0] - 1] + tok.end[1]], f_concat))
                    prev_op = ''
            elif tok.type == tokenize.STRING and f_depth == 0:
                if tok.start not in docstring_starts:
                    literals.append((tok.string, prev_op == '+'))
                prev_op = ''
            elif f_depth == 0 and tok.type not in ignore_types:
                prev_op = tok.string if tok.type == tokenize.OP else ''
        return literals
    except (tokenize.TokenError, SyntaxError, ValueError, IndexError):
        pass
    out: list[tuple[str, bool]] = []
    for line in text.splitlines():
        if line.lstrip().startswith('#'):
            continue
        for m in _PY_QUOTED_SPAN_RE.finditer(line):
            before = line[:m.start()].rstrip()
            out.append((m.group(0), before.endswith('+')))
    return out


def _python_string_literals(text: str) -> list[str]:
    """String-literal source spans of Python code, via the tokenizer (lexing only, never executed)."""
    return [lit for lit, _is_concat in _python_string_literals_with_ctx(text)]


def _shlex_or_split(text: str) -> list[str]:
    try:
        return shlex.split(text)
    except ValueError:
        return text.split()


def _strip_group_parens(text: str) -> str:
    """Strip subshell / brace-group delimiters around one shell subcommand."""
    t = text.strip()
    while t.startswith('(') and t.endswith(')'):
        t = t[1:-1].strip()
    while t.startswith('{') and t.endswith('}'):
        t = t[1:-1].strip()
    if t.startswith(('(', '{')):
        t = t.lstrip('({').strip()
    while t.endswith(')') and t.count(')') > t.count('('):
        t = t[:-1].strip()
    while t.endswith('}') and t.count('}') > t.count('{'):
        t = t[:-1].strip()
    return t


def _paren_scope_events(text: str) -> tuple[int, int, str | None, list[str | None]]:
    """Unmatched ``(`` / ``$(`` opens and unmatched ``)`` closes in one shell subcommand (a subshell
    or command substitution that spans subcommands or lines), the text after the innermost
    unclosed ``$(`` (the command running inside it), if any, and for each unclosed open (outermost
    first) the variable it is assigned to in the enclosing shell (``X=$(``), else None."""
    stack: list[tuple[str, int, bool]] = []
    closes = 0
    in_sq = False
    in_dq = False
    escaped = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if in_sq:
            if ch == "'":
                in_sq = False
            i += 1
            continue
        if ch == '\\':
            escaped = True
            i += 1
            continue
        if ch == "'" and not in_dq:
            in_sq = True
        elif ch == '"':
            in_dq = not in_dq
        elif ch == '$' and i + 1 < n and text[i + 1] == '(':
            stack.append(('cs', i + 2, in_dq))
            in_dq = False
            i += 2
            continue
        elif ch == '(' and not in_dq:
            stack.append(('grp', i + 1, False))
        elif ch == ')' and not in_dq:
            if stack:
                in_dq = stack.pop()[2]
            else:
                closes += 1
        i += 1
    tail = None
    if stack and stack[-1][0] == 'cs':
        tail = text[stack[-1][1]:]
    targets: list[str | None] = []
    for kind, start, _dq in stack:
        am = _SUBST_ASSIGN_TARGET_RE.search(text, 0, start - 2) if kind == 'cs' else None
        targets.append(am.group(1) if am is not None else None)
    return len(stack), closes, tail, targets


_SUBST_ASSIGN_TARGET_RE = re.compile(r'(?:^|[\s;(])([A-Za-z_][A-Za-z0-9_]*)\+?=["\']?$')


def _shell_script_arg_index(argv: list[str]) -> int | None:
    """Index of the script that receives positional parameters: argv[0] for ``./x.sh a b``, the first
    operand for ``bash [-eu] x.sh a b`` / ``source x.sh a``; None for Python or stdin shells."""
    if not argv:
        return None
    exe = Path(argv[0]).name
    if _PYTHON_INTERP_RE.fullmatch(exe) or _PYTEST_EXE_RE.fullmatch(exe):
        return None
    if not (_SHELL_INTERP_RE.fullmatch(exe) or exe in ('source', '.')):
        return 0
    i = 1
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == '--':
            i += 1
            break
        if tok in ('-o', '+o'):
            i += 2
            continue
        if tok.startswith(('-', '+')) and len(tok) > 1:
            if 's' in tok[1:] or 'c' in tok[1:]:
                return None
            i += 2 if 'o' in tok[1:] else 1
            continue
        break
    return i if i < n else None


def _python_script_arg_index(argv: list[str]) -> int | None:
    """Index of the Python script operand for ``python3 [flags] <script>``; None for -c/-m/stdin."""
    if not argv or not _PYTHON_INTERP_RE.fullmatch(Path(argv[0]).name):
        return None
    i = 1
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == '--':
            i += 1
            break
        if tok == '-':
            return None
        if tok in ('-c', '-m'):
            return None
        if tok in ('-W', '-X', '-Q', '--check-hash-based-pycs'):
            i += 2
            continue
        if tok.startswith('--'):
            i += 1
            continue
        if tok.startswith('-') and len(tok) > 1:
            if 'c' in tok[1:] or 'm' in tok[1:]:
                return None
            i += 1
            continue
        break
    return i if i < n else None


def _shell_noexec_operands(argv: list[str]) -> set[int]:
    """Indexes of script operands that a shell only parses (``bash -n x.sh``, also behind a
    wrapper or function: ``run shell bash -n x.sh``)."""
    out: set[int] = set()
    for k, tok in enumerate(argv):
        if not _SHELL_INTERP_RE.fullmatch(Path(tok).name):
            continue
        noexec = False
        i = k + 1
        while i < len(argv):
            t = argv[i]
            if t == '--':
                i += 1
                break
            if t in ('-o', '+o'):
                i += 2
                continue
            if t.startswith('-') and len(t) > 1 and not t.startswith('--'):
                if 'c' in t[1:] or 's' in t[1:]:
                    noexec = False
                    break
                noexec = noexec or 'n' in t[1:]
                i += 2 if 'o' in t[1:] else 1
                continue
            break
        if noexec and i < len(argv):
            out.add(i)
    return out


def _bind_positional_args(args: list[str], dir_vars: dict[str, str]) -> dict[str, str]:
    """Bind ``$1..$9`` for a called script from its (shlex-split) caller arguments: absolute paths
    (positions 1..9) and safe non-numeric folder/identifier literals (positions 1..2, e.g.
    ``frozen-x2``) are bound; anything else stays unknown."""
    bound: dict[str, str] = {}
    for idx, raw in enumerate(_strip_shell_redirections(args)[:9]):
        tok = raw.strip()
        if '$@' in tok or '$*' in tok or '${@' in tok or '${*' in tok:
            break  # positions after a "$@" expansion are unknown
        val = _resolve_var_expr(tok, dir_vars)
        if val is None or '$' in val:
            continue
        if val.startswith('/'):
            bound[str(idx + 1)] = os.path.normpath(val)
        elif (
            idx < 2
            and _LITERAL_VALUE_RE.fullmatch(val)
            and not val.startswith('-')
            and not val.isdigit()
            and '..' not in val.split('/')
        ):
            bound[_VAR_LIT_MARK + str(idx + 1)] = val
    return bound


def _is_git_noexec_subcommand(argv: list[str]) -> bool:
    """True when ``argv`` invokes ``git <subcmd>`` for a read/data subcommand whose pathspec/revspec
    operands (e.g. ``git show <sha>:a/_cute.py``, ``git diff -- ':!scripts/foo.sh'``) are never
    executed as host wrapper scripts."""
    if not argv or Path(argv[0]).name != 'git':
        return False
    i = 1
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok in ('-C', '--git-dir', '--work-tree', '--namespace', '--super-prefix', '--config-env'):
            i += 2
            continue
        if tok == '-c':
            if i + 1 < n and any(ext in argv[i + 1] for ext in _JOB_SCRIPT_EXTENSIONS):
                return False
            i += 2
            continue
        if tok.startswith('-c') and len(tok) > 2:
            if any(ext in tok for ext in _JOB_SCRIPT_EXTENSIONS):
                return False
            i += 1
            continue
        if tok.startswith('-'):
            i += 1
            continue
        return tok in _GIT_NOEXEC_SUBCOMMANDS
    return False


def _extract_docker_run_mount_dsts(
    text: str,
    dir_vars: dict[str, str],
    allowed_roots: tuple[Path, ...],
    *,
    agent_brain_roots: tuple[Path, ...] = (),
) -> tuple[set[str], dict[str, Path]]:
    """Extract container-only mount destination prefixes from ``docker run``/``podman run``
    invocations (e.g. ``-v "$CODE:/h:ro"`` -> ``/h/``) that do NOT exist on the host, plus
    host source mappings when resolvable inside allowed roots."""
    dsts: set[str] = set()
    host_map: dict[str, Path] = {}
    if not text or ('docker' not in text and 'podman' not in text):
        return dsts, host_map
    if not re.search(r'\b(?:docker|podman)\b(?:\s+[^\n;|&]+)?\s+run\b', text):
        return dsts, host_map

    def _record_pair(raw_src: str, raw_dst: str) -> None:
        d_norm = posixpath.normpath(raw_dst.strip())
        if not d_norm.startswith('/') or d_norm == '/' or '$' in d_norm or '`' in d_norm:
            return
        d_path = Path(d_norm)
        try:
            if os.path.lexists(d_path):
                return
        except OSError:
            return
        prefix = d_norm.rstrip('/') + '/'
        dsts.add(prefix)
        if raw_src:
            s_val = _resolve_var_expr(raw_src.strip().strip('"\''), dir_vars)
            if s_val and s_val.startswith('/') and '$' not in s_val:
                lex_s = Path(os.path.normpath(s_val))
                if _is_allowed_script_path(lex_s, allowed_roots, agent_brain_roots=agent_brain_roots):
                    try:
                        real_s = Path(os.path.realpath(lex_s))
                    except OSError:
                        real_s = None
                    if (
                        real_s is not None
                        and real_s.exists()
                        and _is_allowed_script_path(
                            real_s, allowed_roots, agent_brain_roots=agent_brain_roots,
                        )
                    ):
                        host_map[prefix] = real_s

    for m in _DOCKER_VOL_SPEC_RE.finditer(text):
        _record_pair(m.group(1), m.group(2))
    for m in _DOCKER_MOUNT_DST_RE.finditer(text):
        spec = m.group(1)
        src_val = ''
        dst_val = ''
        for part in spec.split(','):
            if '=' not in part:
                continue
            k, v = part.split('=', 1)
            kl = k.strip().lower()
            if kl in ('src', 'source'):
                src_val = v
            elif kl in ('dst', 'destination', 'target'):
                dst_val = v
        if dst_val:
            _record_pair(src_val, dst_val)
    return dsts, host_map


def _is_container_subcommand(argv: list[str]) -> bool:
    """Return True for docker/podman run|exec, bwrap, or repo scripts/build/cuteafd-dev.sh -- ..."""
    if not argv:
        return False
    exe_raw = argv[0]
    exe = Path(exe_raw).name
    if exe == 'bwrap':
        return True
    if exe in ('docker', 'podman'):
        i = 1
        while i < len(argv):
            tok = argv[i]
            if tok in ('-H', '--host', '--context', '--config', '-l', '--log-level'):
                i += 2
                continue
            if tok.startswith('-'):
                i += 1
                continue
            return tok in ('run', 'exec')
        return False
    if exe_raw.endswith('scripts/build/cuteafd-dev.sh') and '--' in argv[1:]:
        return True
    return False


_FUNC_EXEC_MARK = '@fn:'
# Total bytes of `source`d files walked per job, as a multiple of the per-file cap.
_SOURCED_WALK_MAX_FACTOR = 8
_SHELL_FUNC_NAME_RE = re.compile(r'\s*(?:function\s+)?([A-Za-z_][A-Za-z0-9_:.-]*)')
_SHELL_ALL_ARGS_WORDS = frozenset({'"$@"', '$@', '"${@}"', '${@}'})
_SHELL_FLOW_WORDS = frozenset({
    'if', 'then', 'elif', 'else', 'fi', 'case', 'esac', 'while', 'until', 'for', 'select', 'do', 'done',
    '[[', '[', 'test', 'return', 'exit', 'set', 'eval', 'source', '.',
})


def _shell_func_exec_index(text: str) -> int | None:
    """For a shell function definition ``text``: k when the body runs ``"$@"`` as a command after
    exactly k unconditional ``shift``s (so the call's argv[1 + k] is in command position), else None."""
    head = _SHELL_FUNC_DEF_RE.match(text)
    body = text[head.end():] if head is not None else text
    shifts = 0
    for line, _bodies in _logical_shell_lines_with_heredocs(body):
        for sub, op in _split_shell_subcommands_with_ops(line):
            words = sub.strip().split()
            while words and words[0] in ('{', '}'):
                words = words[1:]
            while words and words[0] in _TRANSPARENT_WRAPPERS:
                words = words[1:]
            if not words:
                continue
            if words[0] in _SHELL_ALL_ARGS_WORDS:
                return shifts
            if words[0] in _SHELL_FLOW_WORDS or op in ('&&', '||') or '$@' in sub or '${@' in sub:
                return None
            if words[0] == 'shift':
                if len(words) > 1 and not words[1].isdigit():
                    return None
                shifts += int(words[1]) if len(words) > 1 else 1
    return None


def _record_shell_function(dir_vars: dict[str, str], lines: list[str]) -> None:
    """Remember which argument a just-defined shell function runs as a command (see
    ``_shell_func_exec_index``); redefining it forgets that."""
    nm = _SHELL_FUNC_NAME_RE.match(lines[0]) if lines else None
    if nm is None:
        return
    k = _shell_func_exec_index('\n'.join(lines))
    if k is None:
        dir_vars.pop(_FUNC_EXEC_MARK + nm.group(1), None)
    else:
        dir_vars[_FUNC_EXEC_MARK + nm.group(1)] = str(k)


def _is_pytest_subcommand(argv: list[str], dir_vars: dict[str, str] | None = None) -> bool:
    """True when argv runs pytest: ``pytest ...``, ``python3 -m pytest ...`` or ``"$PY" -m pytest ...``
    (a Python interpreter variable). Only the command position counts: in ``./dispatch.sh pytest
    ./worker.sh`` the word pytest is an argument and ``./worker.sh`` may still run."""
    if not argv or any(ch.isspace() for ch in argv[0]):
        return False
    exe = _interp_exe_name(argv[0], dir_vars or {})
    if _PYTEST_EXE_RE.fullmatch(exe):
        return True
    if not _PYTHON_INTERP_RE.fullmatch(exe):
        return False
    i = 1
    while i < len(argv):
        t2 = argv[i]
        if t2 == '-m' and i + 1 < len(argv):
            return argv[i + 1] == 'pytest'
        if t2 in ('-W', '-X', '--check-hash-based-pycs'):
            i += 2
            continue
        if t2.startswith('-') and t2 != '-' and 'c' not in t2[1:]:
            i += 1
            continue
        return False
    return False


def _extract_inline_c_invocation(argv: list[str]) -> tuple[str, str, list[str]] | None:
    """If argv invokes ``sh|bash|zsh|dash|ksh|python*`` with ``-c`` / ``-lc`` / ``-ceu``, return
    ``(kind, inline_body, trailing_args)`` where ``kind`` is ``'shell'`` or ``'python'``."""
    if not argv:
        return None
    exe = Path(argv[0]).name
    if _SHELL_INTERP_RE.fullmatch(exe):
        kind = 'shell'
    elif _PYTHON_INTERP_RE.fullmatch(exe):
        kind = 'python'
    else:
        return None
    i = 1
    n = len(argv)
    while i < n:
        tok = argv[i]
        if tok == '--':
            return None
        if not tok.startswith('-') or tok == '-':
            return None
        if tok.startswith('--'):
            i += 1
            continue
        flags = tok[1:]
        if kind == 'shell' and flags in ('o', '+o'):
            i += 2
            continue
        if kind == 'python' and flags in ('m', 'W', 'X', 'Q'):
            i += 2
            continue
        if 'c' in flags:
            # Handle bash -euo pipefail -c '...' (when 'o' precedes 'c' vs combined flag like -lc/-ceu).
            arg_idx = i + 1
            if arg_idx < n and argv[arg_idx] == '--':
                arg_idx += 1
            if arg_idx >= n:
                return None
            inline_body = argv[arg_idx]
            # Positional args after $0 (e.g., bash -c 'source "$1"' _ /abs/foo.sh):
            trailing = argv[arg_idx + 2:] if (kind == 'shell' and arg_idx + 2 <= n) else argv[arg_idx + 1:]
            return kind, inline_body, trailing
        # Shell -o inside a combined flag (e.g., -euo pipefail) consumes next token as option name.
        if kind == 'shell' and 'o' in flags:
            i += 2
            continue
        i += 1
    return None


def _extract_wip_tokens_and_paths_from_job(
    command: str,
    workdir: str,
    base_allowed_roots: tuple[Path, ...],
    *,
    allow_agent_scratch: bool = False,
    tracked_files_cache: dict[Path, frozenset[str] | None] | None = None,
    max_bytes: int = _JOB_SCRIPT_MAX_BYTES,
    max_files: int = _JOB_SCRIPT_MAX_FILES,
    max_hops: int = _JOB_SCRIPT_MAX_HOPS,
    scan_meta: dict | None = None,
) -> tuple[list[str], list[str], list[dict]]:
    """Extract WIP tokens/paths from a job command AND bounded local wrapper scripts it invokes.

    Hardened guarantees:
    - Handles ``bash -c`` / ``sh -c`` / ``bash -lc`` / ``python3 -c`` inline scripts cleanly by
      scanning the inline body for WIP refs and nested script references without treating the
      inline string as a file path.
    - Expands ``$(dirname "$0")``, ``$(dirname "${BASH_SOURCE[0]}")``, ``$(cd "$(dirname ...)" && pwd)``,
      ``${BASH_SOURCE%/*}``, ``${0%/*}``, ``HOME``, ``PWD``, and chained bare/suffixed dir vars.
    - Ignores container-internal paths inside ``docker run|exec`` / ``bwrap`` / ``cuteafd-dev.sh``,
      known container mount prefixes (``/workspace/``, ``/wip/``, ``/work/``, ``/opt/``, ``/src/``, etc.),
      and container-only ``-v``/``--mount`` destinations declared in this job's ``docker run`` commands.
    - Treats read/data ``git`` subcommands (``git show <rev>:<path>``, ``git diff -- ':!path'``) as
      non-executing and resolves Python ``+`` concatenated suffixes and subdirectory literals safely.
    - Checks allowed roots lexically BEFORE calling ``realpath``/``lstat``/``is_file`` (never stat'ing
      FUSE mounts like ``/mnt/sparknest``), verifies roots again after ``realpath``, opens regular files
      with ``O_NOFOLLOW | O_NONBLOCK``, and skips ONLY resolved unmodified git-tracked repo drivers.
    """
    tokens, paths = _extract_wip_refs_from_text(command)
    seen_toks = set(tokens)
    seen_paths = set(paths)
    scan_failures: list[dict] = []
    seen_failures: set[tuple[str, str]] = set()
    if scan_meta is not None:
        scan_meta['scanned_texts'] = [command] if command else []
        scan_meta['scanned_scripts'] = []
        scan_meta['top_level_failure'] = False
    if not command:
        return tokens, paths, scan_failures

    def merge_refs(new_toks: list[str], new_paths: list[str]) -> None:
        for t in new_toks:
            if t not in seen_toks:
                seen_toks.add(t)
                tokens.append(t)
        for sp in new_paths:
            if sp not in seen_paths:
                seen_paths.add(sp)
                paths.append(sp)

    def record_failure(script_str: str, reason: str, detail: str, *, is_top_level: bool = False) -> None:
        if is_top_level and scan_meta is not None:
            scan_meta['top_level_failure'] = True
        key = (script_str, reason)
        if key not in seen_failures:
            seen_failures.add(key)
            scan_failures.append({
                'script': script_str,
                'reason': reason,
                'detail': detail,
            })

    real_roots_list: list[Path] = []
    lex_roots_list: list[Path] = []
    for r in base_allowed_roots:
        lr = Path(os.path.normpath(str(r)))
        if lr not in lex_roots_list:
            lex_roots_list.append(lr)
        try:
            rr = Path(os.path.realpath(r))
        except OSError:
            rr = lr
        if rr not in real_roots_list:
            real_roots_list.append(rr)
        if rr not in lex_roots_list:
            lex_roots_list.append(rr)

    repo_roots_init = tuple(
        r for r in real_roots_list
        if (r / 'scripts' / 'lib' / 'release-common.sh').is_file()
    )
    wd_path: Path | None = None
    raw_wd = workdir.strip() if workdir else ''
    if raw_wd:
        rel_wd = not os.path.isabs(raw_wd)
        if rel_wd:
            # Resolve relative job workdirs (e.g. `.` or `peers/agy/tasks/...`) against the
            # known repo/allowed root instead of cache-gc's arbitrary process CWD (#1777).
            anchor_root = repo_roots_init[0] if repo_roots_init else (real_roots_list[0] if real_roots_list else None)
            wd_norm = os.path.normpath(str(anchor_root / raw_wd)) if anchor_root is not None else os.path.normpath(raw_wd)
        else:
            wd_norm = os.path.normpath(raw_wd)
        # Never stat FUSE mounts (e.g. /mnt/sparknest) even if passed as a workdir,
        # and never let a relative `../...` workdir escape base allowed roots.
        if not wd_norm.startswith('/mnt/') and (
            not rel_wd or _path_within_roots(Path(wd_norm), tuple(lex_roots_list))
        ):
            try:
                wd_real = Path(os.path.realpath(wd_norm))
                if not rel_wd or _path_within_roots(wd_real, tuple(real_roots_list)):
                    wd_path = wd_real
                    if wd_real.is_dir():
                        wd_lex = Path(wd_norm)
                        if wd_lex not in lex_roots_list:
                            lex_roots_list.append(wd_lex)
                        if wd_real not in lex_roots_list:
                            lex_roots_list.append(wd_real)
                        if wd_real not in real_roots_list:
                            real_roots_list.append(wd_real)
            except OSError:
                wd_path = None

    real_allowed_tuple = tuple(real_roots_list)
    lex_allowed_tuple = tuple(lex_roots_list)
    repo_roots_tuple = tuple(
        r for r in real_allowed_tuple
        if (r / 'scripts' / 'lib' / 'release-common.sh').is_file()
    )
    agent_brain_roots = _agent_scratch_brain_roots() if allow_agent_scratch else ()
    tracked_cache = tracked_files_cache if tracked_files_cache is not None else {}
    container_mount_dsts: set[str] = set()
    container_mount_map: dict[str, Path] = {}

    def _record_container_mounts(raw_text: str, vars_map: dict[str, str]) -> None:
        dsts, hmap = _extract_docker_run_mount_dsts(
            raw_text, vars_map, lex_allowed_tuple, agent_brain_roots=agent_brain_roots,
        )
        if dsts:
            container_mount_dsts.update(dsts)
        if hmap:
            container_mount_map.update(hmap)

    base_env: dict[str, str] = {}
    home_val = (os.environ.get('HOME') or '').strip()
    if not home_val:
        try:
            home_val = str(Path.home())
        except OSError:
            home_val = ''
    if home_val.startswith('/'):
        base_env['HOME'] = os.path.normpath(home_val)
    if wd_path is not None:
        base_env['PWD'] = str(wd_path)

    # (script, hop, inherited vars, cwd it starts in, invocation context). A script is scanned once
    # per invocation context (its bound $1..$9 and starting cwd), so `run.sh "$a"` and
    # `run.sh "$b"` each follow their own "$1/worker.sh".
    candidate_scripts: list[tuple[Path, int, dict[str, str], Path | None, tuple]] = []
    seen_scripts: set[tuple[Path, tuple]] = set()
    seen_inodes: set[tuple[tuple[int, int], tuple]] = set()
    def _resolve_allowed_dir(raw_dir: str, fallback_dir: Path | None, cur_vars: dict[str, str]) -> Path | None:
        d_tok = raw_dir.strip().strip('"\'')
        if not d_tok or d_tok.startswith('-'):
            return None

        def _repl_inline(m: re.Match) -> str:
            # ${W:-/default} is W when W is known, the default only when nothing could have set W.
            val = _resolve_shell_var(m.group(1) or m.group(3), m.group(2), cur_vars)
            return val if val is not None else m.group(0)

        if '$' in d_tok:
            d_tok = _INLINE_PATH_VAR_RE.sub(_repl_inline, d_tok)
        if '$' in d_tok or '`' in d_tok:
            return None
        p = Path(d_tok)
        if p.is_absolute():
            lex_d = Path(os.path.normpath(str(p)))
        elif fallback_dir is not None:
            lex_d = Path(os.path.normpath(str(fallback_dir / p)))
        else:
            return None
        if not _is_allowed_script_path(lex_d, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
            return None
        try:
            real_d = Path(os.path.realpath(lex_d))
        except OSError:
            return None
        if not _is_allowed_script_path(real_d, real_allowed_tuple, agent_brain_roots=agent_brain_roots):
            return None
        try:
            if real_d.is_dir():
                return real_d
            if not os.path.lexists(real_d) and real_d.parent.is_dir():
                # In-root target that is gone (e.g. a removed worktree): relative scripts under it
                # report 'missing' at their real location instead of an unresolved cd.
                return real_d
        except OSError:
            return None
        return None

    def queue_script(
        raw_tok: str,
        *,
        base_dir: Path | None = None,
        cd_dir: Path | object | None = None,
        hop: int = 0,
        from_command: bool = False,
        dir_vars: dict[str, str] | None = None,
        ephemeral_vars: set[str] | None = None,
        inline_depth: int = 0,
        require_path_sep_for_py: bool = False,
        missing_ok: bool = False,
        scoped_missing: bool = False,
        quiet: bool = False,
        positional: dict[str, str] | None = None,
        extra_search_dirs: tuple[Path, ...] = (),
        allow_repo_roots: bool = False,
    ) -> bool:
        """Queue a referenced local script for scanning (returns True when the token was handled).

        ``missing_ok`` follows the ref only when it exists (best-effort refs, e.g. a bare file name
        in a Python string): it never fails as missing/unresolved, but every other failure stands.
        ``scoped_missing`` records a ``missing_scoped_py`` failure (scoped to the job's item/host,
        never silently dropped and never triggering a cluster-wide wipeout when host locks bound
        the job) when a relative ``.py`` ref cannot be found locally.
        ``quiet`` (refs found in data, e.g. a ``cat > notes <<EOF`` body) never records a failure.
        ``positional`` binds ``$1..$9`` for the queued script.
        """
        def fail(script_str: str, reason: str, detail: str, *, is_top_level: bool | None = None) -> None:
            # Best-effort refs drop only "not found here"; a ref outside the roots, an unreadable
            # file or a depth/file cap still fails closed.
            if quiet or (missing_ok and reason in ('missing', 'unresolved_relative')):
                return
            record_failure(
                script_str, reason, detail,
                is_top_level=(hop == 0 and from_command) if is_top_level is None else is_top_level,
            )

        raw_unquoted = raw_tok.strip().strip('"\'`')
        if (
            not raw_unquoted
            or raw_unquoted.startswith((':!', ':(exclude)', ':(top)', '!'))
            or _GIT_REV_PATH_RE.match(raw_unquoted)
        ):
            return False
        tok = raw_tok.strip().strip('"\'`,;:')
        if not tok:
            return False
        # [I1] Never treat a multi-word/multiline inline command token as a filename!
        if any(ch.isspace() for ch in tok):
            if from_command and inline_depth < 3:
                _process_shell_body(
                    tok,
                    base_dir=(cd_dir if isinstance(cd_dir, Path) else (base_dir or wd_path)),
                    child_hop=hop,
                    inherited_dir_vars=dir_vars or base_env,
                    is_command=True,
                    inline_depth=inline_depth + 1,
                    initial_cd_dir=_cd_sentinel(cd_dir),
                )
            return False
        if (
            tok.startswith('-')
            or tok.startswith('//')
            or '://' in tok
            or any(ch in tok for ch in '*?[]')
        ):
            return False
        if '=' in tok and not tok.startswith('/'):
            if from_command:
                tok = tok.split('=', 1)[1].strip().strip('"\'')
            else:
                em = _ENV_ASSIGN_TOKEN_RE.match(tok)
                if em is None:
                    return False
                tok = em.group(2).strip().strip('"\'')
                if not tok or any(ch.isspace() for ch in tok):
                    return False
        var_fallback = False
        if '$' in tok:
            vm = _SCRIPT_VAR_PREFIX_RE.match(tok)
            if vm is not None:
                vname = vm.group(1) or vm.group(3)
                if ephemeral_vars and vname in ephemeral_vars:
                    # Script-local mktemp directory written inline within the already-scanned script.
                    return True
            expanded_tok = _resolve_var_expr(tok, dir_vars or {})
            if expanded_tok is not None and '$' not in expanded_tok:
                tok = expanded_tok
            else:
                if tok.endswith(_JOB_SCRIPT_EXTENSIONS) and _expr_refs_ambiguous_var(tok, dir_vars or {}):
                    cleaned_raw = raw_tok.strip().strip('"\'`,;:')
                    fail(
                        cleaned_raw,
                        'unresolved_relative',
                        f'ambiguous branch variable in script path: {cleaned_raw}',
                    )
                    return True
                if vm is not None:
                    vname = vm.group(1) or vm.group(3)
                    rest = vm.group(4)
                    if '$' in rest:
                        return False
                    var_val = _resolve_shell_var(vname, vm.group(2), dir_vars or {})
                    if var_val is not None and '$' not in var_val:
                        tok = var_val.rstrip('/') + '/' + rest
                    else:
                        tok = rest
                        var_fallback = True
        if '$' in tok or not tok.endswith(_JOB_SCRIPT_EXTENSIONS):
            return False
        if require_path_sep_for_py and tok.endswith('.py') and '/' not in tok:
            return False

        p = Path(tok)
        real_p: Path | None = None
        ino_key: tuple[int, int] | None = None
        start_cwd = cd_dir if isinstance(cd_dir, Path) else None
        ctx = (tuple(sorted(positional.items())) if positional else (), start_cwd)
        if p.is_absolute():
            # [N3] Lexical allowed-roots check BEFORE any realpath/lstat/is_file!
            lex_p = Path(os.path.normpath(str(p)))
            if not _is_allowed_script_path(lex_p, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                lex_posix = lex_p.as_posix()
                translated: Path | None = None
                for dst_pref, host_src in container_mount_map.items():
                    if lex_posix.startswith(dst_pref):
                        rel_sub = lex_posix[len(dst_pref):]
                        if rel_sub and '..' not in rel_sub.split('/'):
                            translated = Path(os.path.normpath(str(host_src / rel_sub)))
                        break
                if translated is not None and _is_allowed_script_path(
                    translated, lex_allowed_tuple, agent_brain_roots=agent_brain_roots,
                ):
                    lex_p = translated
                elif _is_container_internal_path(lex_p, extra_prefixes=tuple(container_mount_dsts)):
                    return True
                else:
                    fail(str(lex_p), 'outside_allowed_roots', f'script outside allowed roots: {lex_p}')
                    return True
            try:
                real_p = Path(os.path.realpath(lex_p))
            except OSError as error:
                fail(str(lex_p), 'realpath_error', f'realpath failed for {lex_p}: {error}')
                return True
            # Re-verify canonical target against allowed roots BEFORE lstat (blocks symlink escape!).
            if not _is_allowed_script_path(real_p, real_allowed_tuple, agent_brain_roots=agent_brain_roots):
                fail(str(real_p), 'outside_allowed_roots', f'script outside allowed roots: {real_p}')
                return True
            if (real_p, ctx) in seen_scripts:
                return True
            try:
                st = os.lstat(real_p)
            except FileNotFoundError:
                if not missing_ok:
                    fail(str(real_p), 'missing', f'script not found: {real_p}')
                return True
            except OSError as error:
                fail(str(real_p), 'unreadable', f'cannot stat script {real_p}: {error}')
                return True
            # [I2] Resolve BEFORE skip: skip ONLY verified clean git-tracked repo drivers!
            if _is_tracked_repo_driver(real_p, real_allowed_tuple, tracked_cache):
                seen_scripts.add((real_p, ctx))
                return True
            ino_key = (st.st_dev, st.st_ino)
            if (ino_key, ctx) in seen_inodes:
                seen_scripts.add((real_p, ctx))
                return True
        else:
            # [N8] After an unresolved `cd`, relative script refs MUST fail closed instead of
            # silently resolving against a stale script_dir/workdir decoy.
            if cd_dir is _CONTAINER_CD_DIR:
                return True
            if cd_dir is _UNKNOWN_CD_DIR:
                if missing_ok:
                    return True
                cleaned_raw = raw_tok.strip().strip('"\'`,;:') if var_fallback else tok
                if scoped_missing:
                    fail(
                        cleaned_raw,
                        'missing_scoped_py',
                        f'cannot resolve scoped relative .py script after unresolved cd: {cleaned_raw}',
                        is_top_level=False,
                    )
                    return True
                fail(
                    cleaned_raw,
                    'unresolved_relative',
                    f'cannot resolve relative script after unresolved cd: {cleaned_raw}',
                )
                return True
            search_dirs: list[Path] = []
            for d in (
                cd_dir if isinstance(cd_dir, Path) else None,
                base_dir,
                wd_path,
                *extra_search_dirs,
                *(repo_roots_tuple if allow_repo_roots else ()),
            ):
                if d is not None and d not in search_dirs:
                    search_dirs.append(d)
            if not search_dirs:
                fail(tok, 'unresolved_relative', f'cannot resolve relative script without workdir: {tok}')
                return True
            outside_hit: Path | None = None
            stat_err: tuple[str, str] | None = None
            for anchor in search_dirs:
                lex_cand = Path(os.path.normpath(str(anchor / p)))
                if not _is_allowed_script_path(lex_cand, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                    outside_hit = lex_cand
                    continue
                try:
                    real_cand = Path(os.path.realpath(lex_cand))
                except OSError as error:
                    stat_err = ('realpath_error', f'realpath failed for {lex_cand}: {error}')
                    continue
                if not _is_allowed_script_path(real_cand, real_allowed_tuple, agent_brain_roots=agent_brain_roots):
                    outside_hit = real_cand
                    continue
                if (real_cand, ctx) in seen_scripts:
                    return True
                try:
                    st_cand = os.lstat(real_cand)
                except FileNotFoundError:
                    continue
                except OSError as error:
                    stat_err = ('unreadable', f'cannot stat script {real_cand}: {error}')
                    continue
                # [I2] Resolve BEFORE skip: skip ONLY verified clean git-tracked repo drivers!
                if _is_tracked_repo_driver(real_cand, real_allowed_tuple, tracked_cache):
                    seen_scripts.add((real_cand, ctx))
                    return True
                real_p = real_cand
                ino_key = (st_cand.st_dev, st_cand.st_ino)
                break
            if real_p is None:
                if missing_ok and stat_err is None and outside_hit is None:
                    return True
                if outside_hit is not None:
                    fail(str(outside_hit), 'outside_allowed_roots', f'script outside allowed roots: {outside_hit}')
                elif stat_err is not None:
                    fail(tok, stat_err[0], stat_err[1])
                elif scoped_missing and not var_fallback:
                    fail(
                        str(search_dirs[0] / p),
                        'missing_scoped_py',
                        f'scoped relative .py script {tok} not found under {[str(d) for d in search_dirs]}',
                        is_top_level=False,
                    )
                elif var_fallback:
                    cleaned_raw = raw_tok.strip().strip('"\'`,;:')
                    fail(
                        cleaned_raw,
                        'unresolved_relative',
                        f'variable-prefixed script {cleaned_raw} not found under {[str(d) for d in search_dirs]}',
                    )
                else:
                    fail(
                        str(search_dirs[0] / p),
                        'missing',
                        f'relative script {tok} not found under {[str(d) for d in search_dirs]}',
                    )
                return True
            if ino_key is not None and (ino_key, ctx) in seen_inodes:
                seen_scripts.add((real_p, ctx))
                return True

        if hop > max_hops:
            fail(
                str(real_p),
                'max_depth_exceeded',
                f'script exceeds max traversal depth ({max_hops} hops): {real_p}',
            )
            return True
        if len(candidate_scripts) >= max_files:
            fail(
                str(real_p),
                'file_cap_exceeded',
                f'job exceeds max script scan cap ({max_files} files): {real_p}',
            )
            return True
        seen_scripts.add((real_p, ctx))
        if ino_key is not None:
            seen_inodes.add((ino_key, ctx))
        child_inherit = dict(base_env)
        if dir_vars:
            for k, v in dir_vars.items():
                if (
                    k != 'PWD'
                    and k not in _POSITIONAL_KEYS
                    and k not in _POSITIONAL_LIT_KEYS
                    and not k.startswith(_FUNC_EXEC_MARK)
                ):
                    child_inherit[k] = v
        if positional:
            child_inherit.update(positional)
        candidate_scripts.append((real_p, hop, child_inherit, start_cwd, ctx))
        return True

    def _process_subcommand_tokens(
        argv: list[str],
        raw_subcmd: str,
        *,
        base_dir: Path | None,
        cd_dir: Path | object | None,
        child_hop: int,
        cur_vars: dict[str, str],
        ephemeral_vars: set[str],
        is_command: bool,
        inline_depth: int,
    ) -> None:
        if not argv:
            return
        stripped, extra_vars = _strip_transparent_command_wrappers(argv, cur_vars)
        cmd_vars = _merge_cmd_vars(cur_vars, extra_vars)
        if not stripped:
            return
        _record_container_mounts(raw_subcmd, cmd_vars)
        if _SHELL_VAR_REF_TOKEN_RE.match(stripped[0]):
            # `"$PY" ...` / `$SHELL_BIN ...`: classify by the interpreter the variable holds.
            interp = _interp_exe_name(stripped[0], cmd_vars)
            if _PYTHON_INTERP_RE.fullmatch(interp) or _SHELL_INTERP_RE.fullmatch(interp) or _PYTEST_EXE_RE.fullmatch(interp):
                stripped = [interp, *stripped[1:]]
        exe_base = Path(stripped[0]).name

        # Read/data git subcommands (`git show <sha>:a/_cute.py`, `git diff -- ':!scripts/foo.sh'`)
        # never execute their pathspec/revspec operands as host scripts.
        if _is_git_noexec_subcommand(stripped):
            return

        # PeerSwarm wrapper (e.g. `peerswarm resource exec --preflight ... -- bash ...`):
        # scan pre-`--` flags AND recursively process post-`--` inner command!
        if exe_base == 'peerswarm' and '--' in stripped[1:]:
            sep = stripped.index('--', 1)
            pre_args = stripped[1:sep]
            post_args = stripped[sep + 1:]
            for tok in pre_args:
                if any(ch.isspace() for ch in tok):
                    if inline_depth < 3:
                        _process_shell_body(
                            tok,
                            base_dir=(cd_dir if isinstance(cd_dir, Path) else (base_dir or wd_path)),
                            child_hop=child_hop,
                            inherited_dir_vars=cmd_vars,
                            is_command=is_command,
                            inline_depth=inline_depth + 1,
                            initial_cd_dir=_cd_sentinel(cd_dir),
                        )
                else:
                    queue_script(
                        tok,
                        base_dir=base_dir,
                        cd_dir=cd_dir,
                        hop=child_hop,
                        from_command=is_command,
                        dir_vars=cmd_vars,
                        ephemeral_vars=ephemeral_vars,
                        inline_depth=inline_depth,
                    )
            if post_args:
                _process_subcommand_tokens(
                    post_args,
                    ' '.join(post_args),
                    base_dir=base_dir,
                    cd_dir=cd_dir,
                    child_hop=child_hop,
                    cur_vars=cmd_vars,
                    ephemeral_vars=ephemeral_vars,
                    is_command=is_command,
                    inline_depth=inline_depth,
                )
            return

        # [N5] Container/sandbox launcher (`docker run|exec`, `podman run|exec`, `bwrap`, `cuteafd-dev.sh --`):
        # skip container-internal paths, but still queue host script arguments that lexically fall
        # inside allowed host roots (e.g. bind-mounted work/data scripts).
        if _is_container_subcommand(stripped):
            if stripped[0].endswith('scripts/build/cuteafd-dev.sh') and '--' in stripped[1:]:
                dev_sep = stripped.index('--', 1)
                dev_inner, _ = _strip_transparent_command_wrappers(stripped[dev_sep + 1:], cmd_vars)
                if _is_pytest_subcommand(dev_inner, cmd_vars):
                    return
            for tok_idx, tok in enumerate(stripped[1:], start=1):
                has_space = any(ch.isspace() for ch in tok)
                cands = _SCRIPT_REF_TOKEN_RE.findall(tok) if has_space else [tok]
                for raw_c in cands:
                    c_tok = raw_c.strip().strip('"\'`,;:')
                    if not c_tok or c_tok.startswith('-') or '://' in c_tok or any(ch in c_tok for ch in '*?[]'):
                        continue
                    vm = _SCRIPT_VAR_PREFIX_RE.match(c_tok)
                    if vm is not None:
                        vname = vm.group(1) or vm.group(3)
                        rest = vm.group(4)
                        if '$' in rest or (ephemeral_vars and vname in ephemeral_vars):
                            continue
                        var_val = _resolve_shell_var(vname, vm.group(2), cmd_vars)
                        if var_val is not None and var_val.startswith('/'):
                            c_tok = var_val.rstrip('/') + '/' + rest
                        else:
                            continue
                    if '$' in c_tok or not c_tok.startswith('/') or not c_tok.endswith(_JOB_SCRIPT_EXTENSIONS):
                        continue
                    lex_c = Path(os.path.normpath(c_tok))
                    if not _is_allowed_script_path(lex_c, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                        lex_c_posix = lex_c.as_posix()
                        for dst_pref, host_src in container_mount_map.items():
                            if lex_c_posix.startswith(dst_pref):
                                rel_sub = lex_c_posix[len(dst_pref):]
                                if rel_sub and '..' not in rel_sub.split('/'):
                                    lex_c = Path(os.path.normpath(str(host_src / rel_sub)))
                                break
                    if _is_allowed_script_path(lex_c, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                        queue_script(
                            str(lex_c),
                            base_dir=base_dir,
                            cd_dir=cd_dir,
                            hop=child_hop,
                            from_command=False,
                            dir_vars=cmd_vars,
                            ephemeral_vars=ephemeral_vars,
                            inline_depth=inline_depth,
                            # `cuteafd-dev.sh cpu -- bash "$d/inside.sh" "$src" "$d"`: host paths
                            # passed through bind mounts keep their meaning as $1..$9.
                            positional=None if has_space else _bind_positional_args(stripped[tok_idx + 1:], cmd_vars),
                        )
            return

        # Pytest invocations: test `.py` module paths are not host wrapper scripts. Only a verified
        # command position counts: argv[0], or the argument a shell function defined in the
        # script runs as `"$@"` (`run label "$PY" -m pytest x.py` with run() { shift; "$@"; }).
        if _is_pytest_subcommand(stripped, cmd_vars):
            return
        fn_shift = cmd_vars.get(_FUNC_EXEC_MARK + stripped[0])
        if fn_shift is not None:
            at = 1 + int(fn_shift)
            if at < len(stripped) and _is_pytest_subcommand(stripped[at:], cmd_vars):
                for tok in stripped[1:at]:
                    queue_script(
                        tok,
                        base_dir=base_dir,
                        cd_dir=cd_dir,
                        hop=child_hop,
                        from_command=is_command,
                        dir_vars=cmd_vars,
                        ephemeral_vars=ephemeral_vars,
                        inline_depth=inline_depth,
                    )
                return

        # Plain echo log messages (e.g. `echo "foo.py: PASS"`) never execute host scripts
        # (WIP tokens/paths in echo text were already extracted by _extract_wip_refs_from_text).
        if exe_base == 'echo' and '$(' not in raw_subcmd and '`' not in raw_subcmd:
            return

        # Inline `-c` / `-lc` / `-ceu` (`bash -c`, `sh -c`, `python3 -c`):
        # NEVER treat the inline body as a filename; scan the inline body directly!
        inline_info = _extract_inline_c_invocation(stripped)
        if inline_info is not None:
            inline_kind, inline_body, trailing_args = inline_info
            cat_hd = _CAT_HEREDOC_SUBST_RE.match(inline_body) if inline_kind == 'shell' else None
            if cat_hd is not None:
                # bash -c "$(cat <<'EOF' ... EOF)": the -c script is the heredoc body.
                inline_body = cat_hd.group(3)
                if cat_hd.group(1) == '-':
                    inline_body = '\n'.join(ln.lstrip('\t') for ln in inline_body.splitlines())
            i_toks, i_paths = _extract_wip_refs_from_text(inline_body)
            merge_refs(i_toks, i_paths)
            if inline_depth < 3:
                if inline_kind == 'shell':
                    inline_vars = {
                        k: v for k, v in cmd_vars.items()
                        if k not in _POSITIONAL_KEYS and k not in _POSITIONAL_LIT_KEYS
                    }
                    if trailing_args:
                        inline_vars.update(_bind_positional_args(trailing_args, cmd_vars))
                    _process_shell_body(
                        inline_body,
                        base_dir=(cd_dir if isinstance(cd_dir, Path) else (base_dir or wd_path)),
                        child_hop=child_hop,
                        inherited_dir_vars=inline_vars,
                        is_command=is_command,
                        inline_depth=inline_depth + 1,
                        initial_cd_dir=_cd_sentinel(cd_dir),
                    )
                else:
                    _process_python_text(
                        inline_body,
                        base_dir=base_dir,
                        cd_dir=cd_dir,
                        child_hop=child_hop,
                        dir_vars=cmd_vars,
                        ephemeral_vars=ephemeral_vars,
                        inline_depth=inline_depth + 1,
                    )
            for targ in trailing_args:
                queue_script(
                    targ,
                    base_dir=base_dir,
                    cd_dir=cd_dir,
                    hop=child_hop,
                    from_command=is_command,
                    dir_vars=cmd_vars,
                    ephemeral_vars=ephemeral_vars,
                    inline_depth=inline_depth,
                )
            return

        # Normal host subcommand: queue shlex argv tokens in BOTH command and body mode ([N4]),
        # then scan regex script refs while dropping quote-adjacent suffix fragments whose joined
        # argv token was already resolved/handled (e.g. `"$D"/hw.sh`, `"$(dirname ...)"/hw.sh`).
        # A wrapper that runs an inline script (`kit/devrun.sh role -- bash -c "cd /workspace && ..."`):
        # walk the inline body as shell, and the wrapper tokens as a normal command.
        for k in range(1, len(stripped)):
            k_exe = Path(stripped[k]).name
            if not (_SHELL_INTERP_RE.fullmatch(k_exe) or _PYTHON_INTERP_RE.fullmatch(k_exe)):
                continue
            if _extract_inline_c_invocation(stripped[k:]) is None:
                continue
            _process_subcommand_tokens(
                stripped[k:],
                shlex.join(stripped[k:]),
                base_dir=base_dir,
                cd_dir=cd_dir,
                child_hop=child_hop,
                cur_vars=cmd_vars,
                ephemeral_vars=ephemeral_vars,
                is_command=is_command,
                inline_depth=inline_depth,
            )
            stripped = stripped[:k]
            raw_subcmd = shlex.join(stripped)
            break
        handled_argv_tokens: list[str] = []
        script_pos = _shell_script_arg_index(stripped)
        cmd_extra_dirs: list[Path] = []
        wrapper_resolved_ok = False
        first_wrapper_idx: int | None = None
        fallback_dir_anchor = cd_dir if isinstance(cd_dir, Path) else (base_dir or wd_path)
        for sp_idx, raw_sp_tok in enumerate(stripped):
            sp_raw = raw_sp_tok.strip().strip('"\'`,;:')
            if not sp_raw or sp_raw.startswith('-') or any(ch.isspace() for ch in sp_raw):
                continue
            sp_exp = _resolve_var_expr(sp_raw, cmd_vars) if '$' in sp_raw else sp_raw
            if not sp_exp or '$' in sp_exp or not sp_exp.endswith(_JOB_SCRIPT_EXTENSIONS):
                continue
            if sp_idx != script_pos and not sp_exp.endswith(('.sh', '.bash')):
                continue
            sp_path = Path(sp_exp)
            sp_anchors = [None] if sp_path.is_absolute() else [
                d for d in (cd_dir if isinstance(cd_dir, Path) else None, base_dir, wd_path) if d is not None
            ]
            for anc in sp_anchors:
                lex_sp = Path(os.path.normpath(str(sp_path if anc is None else (anc / sp_path))))
                if not _is_allowed_script_path(lex_sp, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                    continue
                try:
                    real_sp = Path(os.path.realpath(lex_sp))
                    if (
                        _is_allowed_script_path(real_sp, real_allowed_tuple, agent_brain_roots=agent_brain_roots)
                        and stat.S_ISREG(os.lstat(real_sp).st_mode)
                    ):
                        if real_sp.parent not in cmd_extra_dirs:
                            cmd_extra_dirs.append(real_sp.parent)
                        if real_sp.suffix in ('.sh', '.bash'):
                            wrapper_resolved_ok = True
                            if first_wrapper_idx is None:
                                first_wrapper_idx = sp_idx
                        break
                except OSError:
                    continue
        for arg_tok in stripped[1:]:
            if not arg_tok or arg_tok.startswith('-') or any(ch.isspace() for ch in arg_tok):
                continue
            resolved_d = _resolve_allowed_dir(arg_tok, fallback_dir_anchor, cmd_vars)
            if resolved_d is not None and resolved_d.is_dir() and resolved_d not in cmd_extra_dirs:
                cmd_extra_dirs.append(resolved_d)
        cmd_extra_tuple = tuple(cmd_extra_dirs)
        # Refs that only appear inside multi-word arguments (`log "x.py exited rc=$rc"`) are prose
        # unless the file exists; `bash -n x.sh` only parses x.sh.
        prose_refs: set[str] = set()
        for tok in stripped:
            if any(ch.isspace() for ch in tok):
                prose_refs.update(_SCRIPT_REF_TOKEN_RE.findall(tok))
        noexec_tokens = _shell_noexec_operands(stripped)
        exec_script_pos = script_pos if script_pos is not None else _python_script_arg_index(stripped)
        for tok_idx, tok in enumerate(stripped):
            if tok_idx in noexec_tokens:
                handled_argv_tokens.append(tok)
                continue
            prose_refs.discard(tok.strip().strip('"\'`,;:'))
            tok_clean = tok.strip().strip('"\'`,;:')
            if (
                tok_idx == exec_script_pos
                and '$' in tok_clean
                and not tok_clean.startswith(('-', '$(<'))
                and not (exec_script_pos == 0 and stripped[-1] in (']', ']]'))
                and (
                    '$(realpath' in tok_clean
                    or '$(readlink' in tok_clean
                    or (
                        not any(ch.isspace() for ch in tok_clean)
                        and _resolve_var_expr(tok_clean, cmd_vars) is None
                        and _expr_refs_ambiguous_var(tok_clean, cmd_vars)
                    )
                )
            ):
                record_failure(
                    tok_clean,
                    'unresolved_relative',
                    f'ambiguous branch variable in script operand: {tok_clean}',
                    is_top_level=(child_hop == 0 and is_command),
                )
                handled_argv_tokens.append(tok_clean)
                continue
            bind_pos = (
                tok_idx == script_pos
                or (
                    tok_clean.endswith(('.sh', '.bash'))
                    and not tok_clean.startswith('-')
                    and '=' not in tok_clean
                )
            )
            is_wrapper_bare_py_arg = (
                wrapper_resolved_ok
                and first_wrapper_idx is not None
                and tok_idx > first_wrapper_idx
                and tok_clean.endswith('.py')
                and '/' not in tok_clean
            )
            if queue_script(
                tok,
                base_dir=base_dir,
                cd_dir=cd_dir,
                hop=child_hop,
                from_command=is_command,
                dir_vars=cmd_vars,
                ephemeral_vars=ephemeral_vars,
                inline_depth=inline_depth,
                scoped_missing=is_wrapper_bare_py_arg,
                extra_search_dirs=cmd_extra_tuple if tok_idx != script_pos else (),
                positional=(
                    _bind_positional_args(stripped[tok_idx + 1:], cmd_vars)
                    if bind_pos
                    else None
                ),
            ):
                clean_tok = tok.strip().strip('"\'`,;:')
                if '=' in clean_tok and not clean_tok.startswith('/'):
                    em_t = _ENV_ASSIGN_TOKEN_RE.match(clean_tok)
                    if em_t is not None:
                        clean_tok = em_t.group(2).strip().strip('"\'')
                    elif is_command:
                        clean_tok = clean_tok.split('=', 1)[1].strip().strip('"\'')
                handled_argv_tokens.append(clean_tok)
        noexec_names = {stripped[i].strip().strip('"\'`,;:') for i in noexec_tokens}
        handled_set = set(handled_argv_tokens)
        for m in _SCRIPT_REF_TOKEN_RE.finditer(raw_subcmd):
            ref_tok = m.group(1)
            # Already queued from argv, with its own invocation context ($1..$9 bindings).
            if ref_tok in noexec_names or ref_tok in handled_set:
                continue
            if (
                ref_tok.startswith('/')
                and m.start(1) > 0
                and raw_subcmd[m.start(1) - 1] in ('"', "'")
                and any(ht.endswith(ref_tok) and len(ht) > len(ref_tok) for ht in handled_argv_tokens)
            ):
                continue
            queue_script(
                ref_tok,
                base_dir=base_dir,
                cd_dir=cd_dir,
                hop=child_hop,
                from_command=False,
                dir_vars=cmd_vars,
                ephemeral_vars=ephemeral_vars,
                inline_depth=inline_depth,
                extra_search_dirs=cmd_extra_tuple,
                # `BENCH=bench_x.py` is env data; bare `.py` args to a resolved `.sh` wrapper
                # record a scoped `missing_scoped_py` block when unresolved rather than dropping.
                missing_ok=(
                    ref_tok in prose_refs
                    or ('/' not in ref_tok and _ENV_VALUE_PREFIX_RE.search(raw_subcmd, 0, m.start(1)) is not None)
                ),
                scoped_missing=(wrapper_resolved_ok and ref_tok.endswith('.py') and '/' not in ref_tok),
            )

    def _process_python_text(
        text: str,
        *,
        base_dir: Path | None,
        cd_dir: Path | object | None,
        child_hop: int,
        dir_vars: dict[str, str],
        ephemeral_vars: set[str],
        inline_depth: int,
    ) -> None:
        """Python source (a ``.py`` script, a ``python3 - <<EOF`` body or ``python3 -c``): follow
        script refs inside string literals only, never code such as ``any(helper.py``.

        - Discovers existing relative subdirectories named in string literals (e.g.
          ``bench = base / 'scripts/bench/qwen732'``) so sibling script refs like ``bench / 'pair.sh'``
          resolve and get scanned instead of failing as missing.
        - Handles ``+`` concatenated path suffixes (e.g. ``t + '/scripts/build/verify-sparkinfer-source.py'``)
          as relative suffixes rather than root-level absolute paths when absent at ``/``.
        - A ``.py`` ref without a path separator (``'kernel.py'``) is followed only when it exists;
          every other ref fails closed as usual.
        """
        lits_with_ctx = _python_string_literals_with_ctx(text)
        py_extra_dirs: list[Path] = []
        anchor_dirs = [d for d in (cd_dir if isinstance(cd_dir, Path) else None, base_dir, wd_path) if d is not None]
        for literal, _is_concat in lits_with_ctx:
            inner = literal
            while inner and inner[0] in 'rRbBuUfF':
                inner = inner[1:]
            if len(inner) >= 6 and inner[:3] in ('"""', "'''") and inner[-3:] == inner[:3]:
                inner = inner[3:-3]
            elif len(inner) >= 2 and inner[0] in ('"', "'") and inner[-1] == inner[0]:
                inner = inner[1:-1]
            inner = inner.strip()
            if (
                not inner
                or inner.startswith(('/', '-', '.'))
                or any(ch.isspace() for ch in inner)
                or not all(ch.isalnum() or ch in '/._-' for ch in inner)
                or '..' in inner.split('/')
                or inner.endswith(_JOB_SCRIPT_EXTENSIONS)
            ):
                continue
            for anchor in anchor_dirs:
                cand_lex = Path(os.path.normpath(str(anchor / inner)))
                if not _is_allowed_script_path(cand_lex, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                    continue
                try:
                    cand_real = Path(os.path.realpath(cand_lex))
                except OSError:
                    continue
                if (
                    _is_allowed_script_path(cand_real, real_allowed_tuple, agent_brain_roots=agent_brain_roots)
                    and cand_real.is_dir()
                    and cand_real not in py_extra_dirs
                ):
                    py_extra_dirs.append(cand_real)
        py_extra_tuple = tuple(py_extra_dirs)
        for literal, is_concat_suffix in lits_with_ctx:
            for ref_tok in _SCRIPT_REF_TOKEN_RE.findall(literal):
                if is_concat_suffix and ref_tok.startswith('/'):
                    lex_abs = Path(os.path.normpath(ref_tok))
                    abs_exists = False
                    try:
                        abs_exists = os.path.lexists(lex_abs)
                    except OSError:
                        abs_exists = False
                    if not abs_exists:
                        queue_script(
                            ref_tok.lstrip('/'),
                            base_dir=base_dir,
                            cd_dir=cd_dir,
                            hop=child_hop,
                            from_command=False,
                            dir_vars=dir_vars,
                            ephemeral_vars=ephemeral_vars,
                            inline_depth=inline_depth,
                            missing_ok=True,
                            extra_search_dirs=py_extra_tuple,
                            allow_repo_roots=True,
                        )
                        continue
                queue_script(
                    ref_tok,
                    base_dir=base_dir,
                    cd_dir=cd_dir,
                    hop=child_hop,
                    from_command=False,
                    dir_vars=dir_vars,
                    ephemeral_vars=ephemeral_vars,
                    inline_depth=inline_depth,
                    missing_ok=(ref_tok.endswith('.py') and '/' not in ref_tok),
                    scoped_missing=(
                        ref_tok.endswith('.py')
                        and '/' in ref_tok
                        and not ref_tok.startswith(('/', './', '../'))
                    ),
                    extra_search_dirs=py_extra_tuple,
                    allow_repo_roots=True,
                )

    def _process_shell_body(
        text: str,
        *,
        base_dir: Path | None,
        child_hop: int,
        inherited_dir_vars: dict[str, str],
        is_command: bool = False,
        inline_depth: int = 0,
        initial_cd_dir: Path | object | None = None,
        shared_vars: dict[str, str] | None = None,
    ) -> Path | object | None:
        # `source`d text runs in the caller's shell: its assignments update the caller's vars.
        cur_vars = shared_vars if shared_vars is not None else dict(inherited_dir_vars)
        ephemeral_vars: set[str] = set()
        cur_cd_dir: Path | object | None = initial_cd_dir
        # Directory states saved by `(` subshells / `$(` substitutions (restored at the matching `)`)
        # and by pushd (restored by popd).
        # A `(` subshell / `$(` substitution: (cwd state, bindings, scratch vars, the variable it is
        # assigned to in this shell) saved at the open and restored at the matching `)`.
        paren_stack: list[tuple[tuple[Path | object | None, str | None], dict[str, str], set[str], str | None]] = []
        dir_stack: list[tuple[Path | object | None, str | None]] = []
        func_depth = 0
        func_pending = False
        hidden_positional: dict[str, str] = {}
        func_lines: list[str] = []
        func_entry_state: tuple | None = None
        func_locals: set[str] = set()
        # Control-flow stack for sound branch-state joining across case/if/loops/&&/||.
        cf_stack: list[dict] = []

        def _save_state() -> tuple[Path | object | None, str | None]:
            return cur_cd_dir, cur_vars.get('PWD')

        def _restore_state(state: tuple[Path | object | None, str | None]) -> None:
            nonlocal cur_cd_dir
            cur_cd_dir = state[0]
            if state[1] is None:
                cur_vars.pop('PWD', None)
            else:
                cur_vars['PWD'] = state[1]

        def _snapshot_state() -> tuple[dict[str, str], set[str], tuple[Path | object | None, str | None], list]:
            return dict(cur_vars), set(ephemeral_vars), _save_state(), list(dir_stack)

        def _apply_snapshot(
            snap: tuple[dict[str, str], set[str], tuple[Path | object | None, str | None], list],
        ) -> None:
            cur_vars.clear()
            cur_vars.update(snap[0])
            ephemeral_vars.clear()
            ephemeral_vars.update(snap[1])
            _restore_state(snap[2])
            dir_stack[:] = snap[3]

        def _var_binding_tag(d: dict[str, str], name: str) -> tuple[str, str | None]:
            if name in d:
                return ('abs', d[name])
            lit = d.get(_VAR_LIT_MARK + name)
            if lit is not None:
                return ('lit', lit)
            if (_VAR_SET_MARK + name) in d or _VAR_ANY_SET in d:
                return ('unk', None)
            return ('unset', None)

        def _join_shell_states(
            states: list[tuple[dict[str, str], set[str], tuple[Path | object | None, str | None], list]],
        ) -> tuple[dict[str, str], set[str], tuple[Path | object | None, str | None], list]:
            if len(states) == 1:
                s0 = states[0]
                return dict(s0[0]), set(s0[1]), s0[2], list(s0[3])
            vars_list = [s[0] for s in states]
            joined_vars: dict[str, str] = {}
            if any(_VAR_ANY_SET in d for d in vars_list):
                joined_vars[_VAR_ANY_SET] = '1'
            # Preserve @fn:/@py: metadata only when every branch agrees.
            meta_keys = {
                k for d in vars_list for k in d
                if k.startswith((_FUNC_EXEC_MARK, _PY_INTERP_MARK))
            }
            for mk in meta_keys:
                v0 = vars_list[0].get(mk)
                if v0 is not None and all(d.get(mk) == v0 for d in vars_list[1:]):
                    joined_vars[mk] = v0
            var_names: set[str] = set()
            for d in vars_list:
                for k in d:
                    if not k.startswith('@'):
                        var_names.add(k)
                    elif k.startswith(_VAR_LIT_MARK):
                        var_names.add(k[len(_VAR_LIT_MARK):])
                    elif k.startswith(_VAR_SET_MARK) and k != _VAR_ANY_SET:
                        var_names.add(k[len(_VAR_SET_MARK):])
                    elif k.startswith(_VAR_AMBIG_MARK):
                        var_names.add(k[len(_VAR_AMBIG_MARK):])
            var_names.discard('PWD')
            for vn in var_names:
                tags = [_var_binding_tag(d, vn) for d in vars_list]
                first_tag = tags[0]
                if all(t == first_tag for t in tags[1:]):
                    if first_tag[0] == 'abs' and first_tag[1] is not None:
                        joined_vars[vn] = first_tag[1]
                    elif first_tag[0] == 'lit' and first_tag[1] is not None:
                        joined_vars[_VAR_LIT_MARK + vn] = first_tag[1]
                    elif first_tag[0] == 'unk':
                        _forget_shell_var(
                            joined_vars,
                            vn,
                            ambiguous=any((_VAR_AMBIG_MARK + vn) in d for d in vars_list),
                        )
                else:
                    # Branches disagree on `vn`: mark unknown AND ambiguous so downstream cd /
                    # script-path / bash "$vn" fail closed instead of silently trusting one arm.
                    _forget_shell_var(joined_vars, vn, ambiguous=True)
            joined_eph = set.intersection(*(s[1] for s in states))
            cd0 = states[0][2][0]
            if all(s[2][0] == cd0 for s in states[1:]):
                joined_cd = cd0
                if isinstance(joined_cd, Path):
                    joined_pwd: str | None = str(joined_cd)
                    joined_vars['PWD'] = joined_pwd
                else:
                    pwd0 = states[0][2][1]
                    joined_pwd = pwd0 if all(s[2][1] == pwd0 for s in states[1:]) else None
                    if joined_pwd is not None:
                        joined_vars['PWD'] = joined_pwd
            else:
                joined_cd = _UNKNOWN_CD_DIR
                joined_pwd = None
            joined_stack = list(states[0][3]) if all(s[3] == states[0][3] for s in states[1:]) else []
            return joined_vars, joined_eph, (joined_cd, joined_pwd), joined_stack

        def _pop_cond_frames_at_depth(depth: int) -> None:
            while (
                cf_stack
                and cf_stack[-1]['kind'] == 'cond'
                and cf_stack[-1]['paren_depth'] == depth
            ):
                cframe = cf_stack.pop()
                cframe['outs'].append(_snapshot_state())
                _apply_snapshot(_join_shell_states(cframe['outs']))

        def _peek_leading_cf_keyword(text_s: str) -> tuple[int, str]:
            """If ``text_s`` starts with optional ``(`` subshell opens directly before a
            control-flow keyword, return ``(n_parens, remainder)``; else ``(0, text_s)``."""
            rem = text_s
            n_par = 0
            while rem.startswith('(') and not rem.startswith('(('):
                nxt = rem[1:].lstrip()
                if not nxt:
                    break
                n_par += 1
                rem = nxt
            if n_par > 0 and _CF_LEADING_PEEK_RE.match(rem):
                return n_par, rem
            return 0, text_s

        def _set_cd_dir(new_dir: Path | object | None) -> None:
            nonlocal cur_cd_dir
            cur_cd_dir = new_dir
            if isinstance(new_dir, Path):
                cur_vars['PWD'] = str(new_dir)
            else:
                cur_vars.pop('PWD', None)

        def _apply_cd(cd_argv: list[str]) -> None:
            nonlocal cur_cd_dir
            cd_arg = ''
            seen_dd = False
            for t in cd_argv[1:]:
                if not seen_dd and t == '--':
                    seen_dd = True
                    continue
                if not seen_dd and (t == '-' or (cd_argv[0] == 'pushd' and t.startswith(('+', '-')))):
                    cur_cd_dir = _UNKNOWN_CD_DIR
                    cur_vars.pop('PWD', None)
                    return
                if not seen_dd and t.startswith('-'):
                    continue
                cd_arg = t
                break
            if not cd_arg:
                if cd_argv[0] == 'pushd':
                    # bare pushd swaps the top two stack entries: unknown.
                    cur_cd_dir = _UNKNOWN_CD_DIR
                    cur_vars.pop('PWD', None)
                    return
                cd_arg = cur_vars.get('HOME', '')
            fallback_anchor = (
                None
                if cur_cd_dir is _UNKNOWN_CD_DIR or cur_cd_dir is _CONTAINER_CD_DIR
                else (cur_cd_dir if isinstance(cur_cd_dir, Path) else (base_dir or wd_path))
            )
            new_cd = _resolve_allowed_dir(cd_arg, fallback_anchor, cur_vars) if cd_arg else None
            if new_cd is not None:
                cur_cd_dir = new_cd
                cur_vars['PWD'] = str(new_cd)
                return
            cur_vars.pop('PWD', None)
            target = _resolve_var_expr(cd_arg.strip().strip('"\''), cur_vars)
            if target is not None and target.startswith('/'):
                if _is_container_internal_path(Path(os.path.normpath(target))):
                    cur_cd_dir = _CONTAINER_CD_DIR
                    return
            elif target is not None and cur_cd_dir is _CONTAINER_CD_DIR:
                return  # relative cd inside a container path stays inside the container
            cur_cd_dir = _UNKNOWN_CD_DIR

        for logical_line, heredoc_bodies in _logical_shell_lines_with_heredocs(text):
            # Inside a function body $1.. are the function's own arguments, never the script's.
            n_open = len(_SHELL_BRACE_OPEN_RE.findall(logical_line))
            n_close = len(_SHELL_BRACE_CLOSE_RE.findall(logical_line))
            entered_func = False
            if func_depth == 0 and not func_pending and _SHELL_FUNC_DEF_RE.match(logical_line):
                func_depth = max(n_open - n_close, 0)
                func_pending = n_open == 0
                in_function = True
                entered_func = True
                func_lines = []
                func_locals = set()
            elif func_pending:
                func_depth = max(n_open - n_close, 0)
                func_pending = False
                in_function = True
            elif func_depth > 0:
                func_depth = max(func_depth + n_open - n_close, 0)
                in_function = True
            else:
                in_function = False
            if in_function:
                for k in (*_POSITIONAL_KEYS, *_POSITIONAL_LIT_KEYS):
                    if k in cur_vars:
                        hidden_positional[k] = cur_vars.pop(k)
                if entered_func:
                    func_entry_state = _snapshot_state()
                for lm in _SHELL_LOCAL_DECL_RE.finditer(logical_line):
                    func_locals.update(
                        w.split('=', 1)[0] for w in lm.group(1).split()
                        if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', w.split('=', 1)[0])
                    )
                func_lines.append(logical_line)
            # Expand self-dir forms like $(cd "$(dirname "$0")" && pwd) before splitting on &&/;.
            # Variables the line itself may rebind are left for the in-order pass below.
            pre_line = _expand_self_dir_exprs(
                logical_line, base_dir, _line_stable_dir_vars(logical_line, cur_vars),
            )
            subcmds_with_ops = _split_shell_subcommands_with_ops(pre_line)
            hd_idx = 0
            for s_idx, (subcmd, trailing_op) in enumerate(subcmds_with_ops):
                sub_stripped = subcmd.strip()
                sub_hds = _find_unquoted_heredocs(sub_stripped) if sub_stripped else []
                assigned_bodies: list[str] = []
                for _ in sub_hds:
                    if hd_idx < len(heredoc_bodies):
                        assigned_bodies.append(heredoc_bodies[hd_idx])
                        hd_idx += 1

                # Handle standalone `;;` / `;&` / `;;&` case arm terminators (empty subcommand).
                if not sub_stripped:
                    if trailing_op in (';;', ';&', ';;&'):
                        _pop_cond_frames_at_depth(len(paren_stack))
                        if (
                            cf_stack
                            and cf_stack[-1]['kind'] == 'case'
                            and cf_stack[-1]['paren_depth'] == len(paren_stack)
                        ):
                            cframe = cf_stack[-1]
                            if cframe['in_arm']:
                                arm_snap = _snapshot_state()
                                cframe['arms'].append(arm_snap)
                                cframe['in_arm'] = False
                                if trailing_op == ';;':
                                    _apply_snapshot(cframe['entry'])
                                else:
                                    _apply_snapshot(_join_shell_states([cframe['entry'], arm_snap]))
                    continue

                # Peel leading control-flow keywords (if/then/elif/else/fi, case/in/arms/esac,
                # for/while/until/select/do/done) and maintain cf_stack for sound branch joins.
                skip_subcmd = False
                while sub_stripped:
                    n_par, after_par = _peek_leading_cf_keyword(sub_stripped)
                    if n_par:
                        vars_at_open = dict(cur_vars)
                        scratch_at_open = set(ephemeral_vars)
                        for _ in range(n_par):
                            paren_stack.append((_save_state(), vars_at_open, scratch_at_open, None))
                        sub_stripped = after_par

                    # Case arm labels (only when inside a case frame awaiting an arm pattern).
                    if (
                        cf_stack
                        and cf_stack[-1]['kind'] == 'case'
                        and cf_stack[-1]['paren_depth'] == len(paren_stack)
                        and not cf_stack[-1]['in_arm']
                    ):
                        cframe = cf_stack[-1]
                        if cframe.get('awaiting_in'):
                            im = _CASE_IN_ONLY_RE.match(sub_stripped)
                            if im is not None:
                                cframe['awaiting_in'] = False
                                sub_stripped = sub_stripped[im.end():].strip()
                                continue
                        elif not _CF_CLOSE_KW_RE.match(sub_stripped):
                            pm = _CASE_PATTERN_PREFIX_RE.match(sub_stripped)
                            if pm is not None:
                                pat_raw = pm.group(0).strip().lstrip('(').rstrip(')')
                                if any(p.strip() == '*' for p in pat_raw.split('|')):
                                    cframe['has_wildcard'] = True
                                cframe['in_arm'] = True
                                sub_stripped = sub_stripped[pm.end():].strip()
                                continue
                            if trailing_op == '|':
                                # Multi-pattern case arm prefix `a|b)` split on `|` before `)`.
                                if sub_stripped.lstrip('(').strip() == '*':
                                    cframe['has_wildcard'] = True
                                skip_subcmd = True
                                break

                    # Closing keywords: fi / done / esac
                    cm_close = _CF_CLOSE_KW_RE.match(sub_stripped)
                    if cm_close is not None:
                        kw = cm_close.group(1)
                        _pop_cond_frames_at_depth(len(paren_stack))
                        if kw == 'fi' and cf_stack and cf_stack[-1]['kind'] == 'if' and cf_stack[-1]['paren_depth'] == len(paren_stack):
                            iframe = cf_stack.pop()
                            iframe['outs'].append(_snapshot_state())
                            if not iframe['has_else']:
                                iframe['outs'].append(iframe['entry'])
                            _apply_snapshot(_join_shell_states(iframe['outs']))
                        elif kw == 'esac' and cf_stack and cf_stack[-1]['kind'] == 'case' and cf_stack[-1]['paren_depth'] == len(paren_stack):
                            cframe = cf_stack.pop()
                            if cframe['in_arm']:
                                cframe['arms'].append(_snapshot_state())
                            if not cframe['has_wildcard'] or not cframe['arms']:
                                cframe['arms'].append(cframe['entry'])
                            _apply_snapshot(_join_shell_states(cframe['arms']))
                        elif kw == 'done' and cf_stack and cf_stack[-1]['kind'] == 'loop' and cf_stack[-1]['paren_depth'] == len(paren_stack):
                            lframe = cf_stack.pop()
                            _apply_snapshot(_join_shell_states([lframe['entry'], _snapshot_state()]))
                        sub_stripped = sub_stripped[cm_close.end():].strip()
                        continue

                    # Opening / mid keywords: case / if / then / elif / else / for / while / until / select / do
                    cm_case = _CASE_HEADER_RE.match(sub_stripped)
                    if cm_case is not None:
                        cf_stack.append({
                            'kind': 'case',
                            'paren_depth': len(paren_stack),
                            'entry': _snapshot_state(),
                            'arms': [],
                            'in_arm': False,
                            'has_wildcard': False,
                            'awaiting_in': False,
                        })
                        sub_stripped = sub_stripped[cm_case.end():].strip()
                        continue
                    if _CASE_OPEN_NO_IN_RE.match(sub_stripped):
                        cf_stack.append({
                            'kind': 'case',
                            'paren_depth': len(paren_stack),
                            'entry': _snapshot_state(),
                            'arms': [],
                            'in_arm': False,
                            'has_wildcard': False,
                            'awaiting_in': True,
                        })
                        sub_stripped = ''
                        break
                    cm_open = _CF_OPEN_KW_RE.match(sub_stripped)
                    if cm_open is not None:
                        kw = cm_open.group(1)
                        if kw == 'if':
                            cf_stack.append({
                                'kind': 'if',
                                'paren_depth': len(paren_stack),
                                'entry': _snapshot_state(),
                                'outs': [],
                                'phase': 'cond',
                                'has_else': False,
                            })
                            sub_stripped = sub_stripped[cm_open.end():].strip()
                            continue
                        if kw == 'then':
                            _pop_cond_frames_at_depth(len(paren_stack))
                            if cf_stack and cf_stack[-1]['kind'] == 'if' and cf_stack[-1]['paren_depth'] == len(paren_stack):
                                cf_stack[-1]['phase'] = 'body'
                            sub_stripped = sub_stripped[cm_open.end():].strip()
                            continue
                        if kw == 'elif':
                            _pop_cond_frames_at_depth(len(paren_stack))
                            if cf_stack and cf_stack[-1]['kind'] == 'if' and cf_stack[-1]['paren_depth'] == len(paren_stack):
                                cf_stack[-1]['outs'].append(_snapshot_state())
                                _apply_snapshot(cf_stack[-1]['entry'])
                                cf_stack[-1]['phase'] = 'cond'
                            sub_stripped = sub_stripped[cm_open.end():].strip()
                            continue
                        if kw == 'else':
                            _pop_cond_frames_at_depth(len(paren_stack))
                            if cf_stack and cf_stack[-1]['kind'] == 'if' and cf_stack[-1]['paren_depth'] == len(paren_stack):
                                cf_stack[-1]['outs'].append(_snapshot_state())
                                _apply_snapshot(cf_stack[-1]['entry'])
                                cf_stack[-1]['phase'] = 'else'
                                cf_stack[-1]['has_else'] = True
                            sub_stripped = sub_stripped[cm_open.end():].strip()
                            continue
                        if kw in ('for', 'while', 'until', 'select'):
                            cf_stack.append({
                                'kind': 'loop',
                                'paren_depth': len(paren_stack),
                                'entry': _snapshot_state(),
                            })
                            # Keep `for x in ...` / `while read ...` intact so header variable bindings run.
                            break
                        if kw == 'do':
                            _pop_cond_frames_at_depth(len(paren_stack))
                            sub_stripped = sub_stripped[cm_open.end():].strip()
                            continue
                    break

                if skip_subcmd:
                    continue

                # Track brace groups `{ ... }` inside an active `&&`/`||` conditional chain.
                if (
                    sub_stripped
                    and cf_stack
                    and cf_stack[-1]['kind'] == 'cond'
                    and cf_stack[-1]['paren_depth'] == len(paren_stack)
                ):
                    b_open = len(_SHELL_BRACE_OPEN_RE.findall(sub_stripped))
                    b_close = len(_SHELL_BRACE_CLOSE_RE.findall(sub_stripped))
                    cf_stack[-1]['brace_depth'] = max(cf_stack[-1]['brace_depth'] + b_open - b_close, 0)

                # A subshell opened here starts from the bindings before this subcommand's own
                # assignments, and none of its assignments or scratch vars survive its `)`.
                net_opens, net_closes, _tail, open_targets = _paren_scope_events(sub_stripped) if sub_stripped else (0, 0, None, [])
                if net_opens:
                    vars_at_open = dict(cur_vars)
                    scratch_at_open = set(ephemeral_vars)
                    for target in open_targets:
                        paren_stack.append((_save_state(), vars_at_open, scratch_at_open, target))
                if sub_stripped:
                    # Assignments take effect in command order: in `D=/a; "$D/run.sh"; D=/b` the
                    # invocation runs from /a, so later assignments must not be applied yet.
                    active_cwd = (
                        None
                        if cur_cd_dir is _UNKNOWN_CD_DIR or cur_cd_dir is _CONTAINER_CD_DIR
                        else (cur_cd_dir if isinstance(cur_cd_dir, Path) else wd_path)
                    )
                    sub_stripped = _update_script_dir_vars_from_line(
                        sub_stripped,
                        cur_vars,
                        ephemeral_vars,
                        script_dir=base_dir,
                        cur_dir=active_cwd,
                    ).strip()
                    subcmds_with_ops[s_idx] = (sub_stripped, trailing_op)
                    if sub_stripped:
                        subst_tail = _paren_scope_events(sub_stripped)[2]
                        _process_shell_subcommand(
                            sub_stripped,
                            subst_tail,
                            s_idx,
                            subcmds_with_ops,
                            assigned_bodies,
                            cur_vars=cur_vars,
                            ephemeral_vars=ephemeral_vars,
                            base_dir=base_dir,
                            child_hop=child_hop,
                            is_command=is_command,
                            inline_depth=inline_depth,
                            apply_cd=_apply_cd,
                            save_state=_save_state,
                            restore_state=_restore_state,
                            dir_stack=dir_stack,
                            get_cd_dir=lambda: cur_cd_dir,
                            set_cd_dir=_set_cd_dir,
                        )

                # Update `&&`/`||` conditional chain tracking at the current paren depth.
                cur_pdepth = len(paren_stack)
                if trailing_op in ('&&', '||'):
                    if (
                        cf_stack
                        and cf_stack[-1]['kind'] == 'cond'
                        and cf_stack[-1]['paren_depth'] == cur_pdepth
                        and cf_stack[-1]['brace_depth'] == 0
                    ):
                        cf_stack[-1]['outs'].append(_snapshot_state())
                    else:
                        cf_stack.append({
                            'kind': 'cond',
                            'paren_depth': cur_pdepth,
                            'brace_depth': 0,
                            'outs': [_snapshot_state()],
                        })
                elif (
                    cf_stack
                    and cf_stack[-1]['kind'] == 'cond'
                    and cf_stack[-1]['paren_depth'] == cur_pdepth
                    and cf_stack[-1]['brace_depth'] == 0
                ):
                    cframe = cf_stack.pop()
                    cframe['outs'].append(_snapshot_state())
                    _apply_snapshot(_join_shell_states(cframe['outs']))

                for _ in range(net_closes):
                    while cf_stack and cf_stack[-1]['paren_depth'] >= len(paren_stack):
                        cf_stack.pop()
                    if paren_stack:
                        state, vars_at_open, scratch_at_open, target = paren_stack.pop()
                        target_scratch = target is not None and target in ephemeral_vars
                        cur_vars.clear()
                        cur_vars.update(vars_at_open)
                        ephemeral_vars.clear()
                        ephemeral_vars.update(scratch_at_open)
                        _restore_state(state)
                        if target is not None:
                            # X=$( ... ) assigns X in this shell: mktemp scratch, else unknown.
                            if target_scratch:
                                ephemeral_vars.add(target)
                                cur_vars.pop(target, None)
                            else:
                                _forget_shell_var(cur_vars, target)

                # Close case arm after `;;` / `;&` / `;;&` (after subshell closes on the same subcmd).
                if trailing_op in (';;', ';&', ';;&'):
                    _pop_cond_frames_at_depth(len(paren_stack))
                    if (
                        cf_stack
                        and cf_stack[-1]['kind'] == 'case'
                        and cf_stack[-1]['paren_depth'] == len(paren_stack)
                    ):
                        cframe = cf_stack[-1]
                        if cframe['in_arm']:
                            arm_snap = _snapshot_state()
                            cframe['arms'].append(arm_snap)
                            cframe['in_arm'] = False
                            if trailing_op == ';;':
                                _apply_snapshot(cframe['entry'])
                            else:
                                _apply_snapshot(_join_shell_states([cframe['entry'], arm_snap]))

            if in_function and func_depth == 0 and not func_pending:
                if func_entry_state is not None:
                    # Restore function-local variable bindings before joining with caller state
                    # so `local X=...` inside a function does not poison outer `X`, while global
                    # reassignments inside a function (which may or may not be called) fail closed.
                    post_func_vars, post_func_eph, post_func_cd, post_func_stack = _snapshot_state()
                    entry_vars = func_entry_state[0]
                    for lname in func_locals:
                        for prefix in ('', _VAR_LIT_MARK, _VAR_SET_MARK, _VAR_AMBIG_MARK):
                            lk = prefix + lname
                            if lk in entry_vars:
                                post_func_vars[lk] = entry_vars[lk]
                            else:
                                post_func_vars.pop(lk, None)
                    _apply_snapshot(
                        _join_shell_states([func_entry_state, (post_func_vars, post_func_eph, post_func_cd, post_func_stack)])
                    )
                    func_entry_state = None
                _record_shell_function(cur_vars, func_lines)
                func_lines = []
                func_locals = set()
            if hidden_positional and func_depth == 0 and not func_pending:
                cur_vars.update(hidden_positional)
                hidden_positional = {}
        return cur_cd_dir

    # Clean tracked library -> (names it may assign or None for any, whether it may change the cwd).
    tracked_lib_effects: dict[Path, tuple[frozenset[str] | None, bool]] = {}
    sourced_bytes = [0]

    def _tracked_library_effects(path: Path, depth: int = 0) -> tuple[frozenset[str] | None, bool] | None:
        """Binding effects of a clean tracked repo library (it holds no slot refs, so it is not
        walked), or None when ``path`` is not one."""
        lex = Path(os.path.normpath(str(path)))
        if not _is_allowed_script_path(lex, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
            return None
        try:
            real = Path(os.path.realpath(lex))
        except OSError:
            return None
        if real in tracked_lib_effects:
            return tracked_lib_effects[real]
        if not _is_tracked_repo_driver(real, real_allowed_tuple, tracked_cache):
            return None
        tracked_lib_effects[real] = (None, True)  # a cycle means anything
        text, r_status, _r_detail, _r_ino = _read_bounded_regular_script(real, max_bytes=max_bytes)
        if r_status == 'ok' and depth < 3:
            tracked_lib_effects[real] = _shell_text_binding_effects(
                text, real.parent, lambda p: _tracked_library_effects(p, depth + 1),
            )
        return tracked_lib_effects[real]

    def _process_sourced_file(
        raw_path: str,
        *,
        cur_vars: dict[str, str],
        cd_dir: Path | object | None,
        base_dir: Path | None,
        child_hop: int,
        inline_depth: int,
        apply_cd,
        set_cd_dir,
    ) -> None:
        """``source FILE`` / ``. FILE``: scan FILE (any extension, e.g. ``kit.env``) for slot refs and
        walk it in the caller's shell so its assignments are known.

        A file we cannot inspect (unresolved, outside the roots, unreadable, past the depth cap) is a
        scan failure, and every binding and the cwd become unknown; a missing file is a failure too. A clean tracked repo
        library is not walked (it holds no slot refs) and is not a failure, but every name it
        assigns becomes unknown."""
        raw = raw_path.strip()

        def _cannot_inspect(script_str: str, reason: str, detail: str) -> None:
            record_failure(script_str, reason, detail)
            _invalidate_shell_bindings(cur_vars, None)
            apply_cd(['cd', '-'])

        path_val = _resolve_var_expr(raw, cur_vars)
        if not path_val or '$' in path_val or '`' in path_val:
            _cannot_inspect(raw, 'unresolved_relative', f'cannot resolve sourced file: {raw}')
            return
        if path_val.startswith('/'):
            lex = Path(os.path.normpath(path_val))
        else:
            if cd_dir is _CONTAINER_CD_DIR:
                # Runs inside a container: the file is not on this host's disk.
                _invalidate_shell_bindings(cur_vars, None)
                return
            if cd_dir is _UNKNOWN_CD_DIR:
                _cannot_inspect(
                    path_val, 'unresolved_relative', f'cannot resolve sourced file after unresolved cd: {path_val}',
                )
                return
            if isinstance(cd_dir, Path):
                anchors = [cd_dir]
            else:
                # Bash resolves relative `source` against $PWD (job workdir) before falling back to script dir.
                anchors = list(dict.fromkeys(d for d in (wd_path, base_dir) if d is not None))
            if not anchors:
                _cannot_inspect(
                    path_val, 'unresolved_relative', f'cannot resolve sourced file without anchor dir: {path_val}',
                )
                return
            lex = Path(os.path.normpath(str(anchors[0] / path_val)))
            for anc in anchors:
                cand_lex = Path(os.path.normpath(str(anc / path_val)))
                if _is_allowed_script_path(cand_lex, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
                    if cand_lex.exists():
                        lex = cand_lex
                        break
        if not _is_allowed_script_path(lex, lex_allowed_tuple, agent_brain_roots=agent_brain_roots):
            if _is_container_internal_path(lex):
                _invalidate_shell_bindings(cur_vars, None)
                return
            _cannot_inspect(str(lex), 'outside_allowed_roots', f'sourced file outside allowed roots: {lex}')
            return
        try:
            real = Path(os.path.realpath(lex))
        except OSError as error:
            _cannot_inspect(str(lex), 'realpath_error', f'realpath failed for {lex}: {error}')
            return
        if not _is_allowed_script_path(real, real_allowed_tuple, agent_brain_roots=agent_brain_roots):
            _cannot_inspect(str(real), 'outside_allowed_roots', f'sourced file outside allowed roots: {real}')
            return
        if _is_tracked_repo_driver(real, real_allowed_tuple, tracked_cache):
            effects = _tracked_library_effects(real) or (None, True)
            _invalidate_shell_bindings(cur_vars, effects[0])
            if effects[1]:
                apply_cd(['cd', '-'])
            return
        if inline_depth >= 3:
            _cannot_inspect(str(real), 'max_depth_exceeded', f'sourced file nested too deep: {real}')
            return
        text, r_status, r_detail, _r_ino = _read_bounded_regular_script(
            real,
            max_bytes=max_bytes,
            require_same_uid=bool(agent_brain_roots) and _is_agent_scratch_script(real, agent_brain_roots),
        )
        if r_status == 'missing':
            # A missing file sets nothing; if it existed when the job ran, this failure already
            # blocks the job's scope.
            record_failure(str(real), r_status, r_detail)
            return
        if r_status != 'ok':
            _cannot_inspect(str(real), r_status, r_detail)
            return
        # Walked again at every `source` (a loop, another script): its assignments run each time.
        sourced_bytes[0] += len(text)
        if sourced_bytes[0] > _SOURCED_WALK_MAX_FACTOR * max_bytes:
            _cannot_inspect(str(real), 'file_cap_exceeded', f'sourced files exceed the scan budget: {real}')
            return
        if not text:
            return
        s_toks, s_paths = _extract_wip_refs_from_text(text)
        merge_refs(s_toks, s_paths)
        if scan_meta is not None:
            scan_meta['scanned_texts'].append(text)
            scan_meta['scanned_scripts'].append((real, text))
        final_cd_dir = _process_shell_body(
            text,
            base_dir=real.parent,
            child_hop=child_hop,
            inherited_dir_vars=cur_vars,
            is_command=False,
            inline_depth=inline_depth + 1,
            # It runs in the caller's shell and cwd (the workdir when the caller has not cd'd);
            # base_dir (the file's own dir) is only for its self-relative expressions.
            initial_cd_dir=cd_dir if isinstance(cd_dir, Path) else (_cd_sentinel(cd_dir) or wd_path),
            shared_vars=cur_vars,
        )
        if _SHELL_CD_WORD_RE.search(text):
            if isinstance(final_cd_dir, Path) or final_cd_dir is _CONTAINER_CD_DIR:
                set_cd_dir(final_cd_dir)
            else:
                apply_cd(['cd', '-'])  # sourced file changed cwd to an unknown target: fail closed

    def _process_shell_subcommand(
        sub_stripped: str,
        subst_tail: str | None,
        s_idx: int,
        subcmds_with_ops: list[tuple[str, str]],
        assigned_bodies: list[str],
        *,
        cur_vars: dict[str, str],
        ephemeral_vars: set[str],
        base_dir: Path | None,
        child_hop: int,
        is_command: bool,
        inline_depth: int,
        apply_cd,
        save_state,
        restore_state,
        dir_stack: list,
        get_cd_dir,
        set_cd_dir,
    ) -> None:
        parse_target = _strip_group_parens(sub_stripped)
        if not parse_target:
            return
        sub_argv = _shlex_or_split(parse_target)
        if not sub_argv:
            return
        # `cd`/`pushd`/`popd`, also after `if`/`while`/`!` and inside `$( ... )`.
        cd_argv = _shlex_or_split(_strip_group_parens(subst_tail)) if subst_tail is not None else sub_argv
        while cd_argv and cd_argv[0] in _SHELL_LEADING_KEYWORDS:
            cd_argv = cd_argv[1:]
        if cd_argv and cd_argv[0] in ('cd', 'pushd'):
            if cd_argv[0] == 'pushd':
                dir_stack.append(save_state())
            apply_cd(cd_argv)
            if subst_tail is None:
                return
        elif cd_argv and cd_argv[0] == 'popd':
            if dir_stack:
                restore_state(dir_stack.pop())
            else:
                apply_cd(['cd', '-'])
            if subst_tail is None:
                return
        cur_cd_dir = get_cd_dir()
        if cd_argv and cd_argv[0] in ('source', '.') and len(cd_argv) > 1:
            _process_sourced_file(
                cd_argv[1],
                cur_vars=cur_vars,
                cd_dir=cur_cd_dir,
                base_dir=base_dir,
                child_hop=child_hop,
                inline_depth=inline_depth,
                apply_cd=apply_cd,
                set_cd_dir=set_cd_dir,
            )
            cur_cd_dir = get_cd_dir()
        _process_subcommand_tokens(
            sub_argv,
            parse_target,
            base_dir=base_dir,
            cd_dir=cur_cd_dir,
            child_hop=child_hop,
            cur_vars=cur_vars,
            ephemeral_vars=ephemeral_vars,
            is_command=is_command,
            inline_depth=inline_depth,
        )
        if not assigned_bodies or inline_depth >= 3:
            return
        # [I1-R17] When a closed heredoc feeds an interpreter (shell or python), scan its body.
        # Inside `X=$( ... <<EOF` the consumer is the command after the last unclosed `$(`.
        hd_argv = _shlex_or_split(_strip_group_parens(subst_tail)) if subst_tail is not None else sub_argv
        stripped_hd, extra_hd_vars = _strip_transparent_command_wrappers(hd_argv, cur_vars)
        hd_vars = _merge_cmd_vars(cur_vars, extra_hd_vars)
        if stripped_hd and _SHELL_VAR_REF_TOKEN_RE.match(stripped_hd[0]):
            stripped_hd = [_interp_exe_name(stripped_hd[0], hd_vars), *stripped_hd[1:]]
        hd_kind = _classify_heredoc_consumer(stripped_hd)
        trailing_op = subcmds_with_ops[s_idx][1]
        if hd_kind is None and trailing_op == '|' and _is_heredoc_pipe_passthrough(stripped_hd):
            p_idx = s_idx + 1
            while p_idx < len(subcmds_with_ops):
                p_sub, p_op = subcmds_with_ops[p_idx]
                p_argv = _shlex_or_split(_strip_group_parens(p_sub.strip()))
                p_stripped, p_extra = _strip_transparent_command_wrappers(p_argv, cur_vars)
                if p_stripped and _SHELL_VAR_REF_TOKEN_RE.match(p_stripped[0]):
                    p_stripped = [_interp_exe_name(p_stripped[0], _merge_cmd_vars(cur_vars, p_extra)), *p_stripped[1:]]
                p_kind = _classify_heredoc_consumer(p_stripped)
                if p_kind is not None:
                    hd_kind = p_kind
                    break
                if p_op != '|':
                    break
                p_idx += 1
        body_base = cur_cd_dir if isinstance(cur_cd_dir, Path) else (base_dir or wd_path)
        for hd_body in assigned_bodies:
            if hd_kind == 'shell':
                i_toks, i_paths = _extract_wip_refs_from_text(hd_body)
                merge_refs(i_toks, i_paths)
                _process_shell_body(
                    hd_body,
                    base_dir=body_base,
                    child_hop=child_hop,
                    inherited_dir_vars={
                        k: v for k, v in hd_vars.items()
                        if k not in _POSITIONAL_KEYS and k not in _POSITIONAL_LIT_KEYS
                    },
                    is_command=False,
                    inline_depth=inline_depth + 1,
                    initial_cd_dir=_cd_sentinel(cur_cd_dir),
                )
            elif hd_kind == 'python':
                i_toks, i_paths = _extract_wip_refs_from_text(hd_body)
                merge_refs(i_toks, i_paths)
                _process_python_text(
                    hd_body,
                    base_dir=base_dir,
                    cd_dir=cur_cd_dir,
                    child_hop=child_hop,
                    dir_vars=hd_vars,
                    ephemeral_vars=ephemeral_vars,
                    inline_depth=inline_depth + 1,
                )
            else:
                # Unclassified consumer (data, a file written for later, an unknown wrapper):
                # follow script refs that exist, never fail on prose.
                for ref_tok in _SCRIPT_REF_TOKEN_RE.findall(hd_body):
                    queue_script(
                        ref_tok,
                        base_dir=base_dir,
                        cd_dir=cur_cd_dir,
                        hop=child_hop,
                        from_command=False,
                        dir_vars=hd_vars,
                        ephemeral_vars=ephemeral_vars,
                        inline_depth=inline_depth + 1,
                        missing_ok=True,
                        quiet=True,
                    )

    _process_shell_body(
        command,
        base_dir=wd_path,
        child_hop=0,
        inherited_dir_vars=base_env,
        is_command=True,
        inline_depth=0,
    )

    idx = 0
    while idx < len(candidate_scripts):
        script_path, hop, inherited_vars, start_cwd, ctx = candidate_scripts[idx]
        idx += 1
        is_scratch_script = bool(agent_brain_roots) and _is_agent_scratch_script(script_path, agent_brain_roots)
        text, r_status, r_detail, r_ino = _read_bounded_regular_script(
            script_path,
            max_bytes=max_bytes,
            require_same_uid=is_scratch_script,
        )
        if r_ino is not None:
            seen_inodes.add((r_ino, ctx))
        if r_status != 'ok':
            record_failure(str(script_path), r_status, r_detail, is_top_level=(hop == 0))
        if not text:
            continue
        if scan_meta is not None:
            scan_meta['scanned_texts'].append(text)
            scan_meta['scanned_scripts'].append((script_path, text))
        s_toks, s_paths = _extract_wip_refs_from_text(text)
        merge_refs(s_toks, s_paths)
        if script_path.suffix == '.py':
            _process_python_text(
                text,
                base_dir=script_path.parent,
                cd_dir=start_cwd,
                child_hop=hop + 1,
                dir_vars=inherited_vars,
                ephemeral_vars=set(),
                inline_depth=0,
            )
        else:
            _process_shell_body(
                text,
                base_dir=script_path.parent,
                child_hop=hop + 1,
                inherited_dir_vars=inherited_vars,
                is_command=False,
                inline_depth=0,
                initial_cd_dir=start_cwd,
            )

        # Reconcile any earlier outside_allowed_roots failures that turn out to be declared
        # container-only mount destinations from a docker run script scanned later in the BFS.
        if idx == len(candidate_scripts) and container_mount_dsts and scan_failures:
            kept_failures: list[dict] = []
            for sf in scan_failures:
                if sf.get('reason') == 'outside_allowed_roots':
                    s_path = Path(os.path.normpath(str(sf.get('script') or '')))
                    s_posix = s_path.as_posix()
                    mapped_host: Path | None = None
                    for dst_pref, host_src in container_mount_map.items():
                        if s_posix.startswith(dst_pref):
                            rel_sub = s_posix[len(dst_pref):]
                            if rel_sub and '..' not in rel_sub.split('/'):
                                mapped_host = Path(os.path.normpath(str(host_src / rel_sub)))
                            break
                    if mapped_host is not None and _is_allowed_script_path(
                        mapped_host, lex_allowed_tuple, agent_brain_roots=agent_brain_roots,
                    ):
                        seen_failures.discard((sf['script'], sf['reason']))
                        queue_script(
                            str(mapped_host),
                            base_dir=mapped_host.parent,
                            cd_dir=None,
                            hop=min(hop + 1, max_hops),
                            from_command=False,
                            dir_vars=base_env,
                            ephemeral_vars=set(),
                            inline_depth=0,
                            missing_ok=True,
                        )
                        continue
                    if _is_container_internal_path(s_path, extra_prefixes=tuple(container_mount_dsts)):
                        seen_failures.discard((sf['script'], sf['reason']))
                        continue
                kept_failures.append(sf)
            scan_failures[:] = kept_failures

    return tokens, paths, scan_failures


def _wip_liveness_block_entries(failures: list[dict]) -> list[dict]:
    """Build deterministic scoped WIP protection entries from script scan failures."""
    entries: list[dict] = []
    seen: set[tuple[str, int | None]] = set()
    for item in failures:
        src = str(item.get('source') or 'active_job')
        reason_code = str(item.get('reason') or 'scan_failed')
        script_name = Path(str(item.get('script') or 'script')).name or 'script'
        reason_str = f'wip_liveness_incomplete:{src}({reason_code}:{script_name})'
        raw_item = item.get('item_id')
        item_id = int(raw_item) if (raw_item is not None and str(raw_item).strip().isdigit()) else None
        key = (reason_str, item_id)
        if key not in seen:
            seen.add(key)
            entries.append({
                'reason': reason_str,
                'item_id': item_id,
                'source': src,
                'host': item.get('host'),
            })
    return entries


def _wip_liveness_blocks_for_instance(
    wip_instance: str,
    block_entries: list[dict] | None,
    wip_slot_item_ids: dict[str, list[int]] | None = None,
    active_item_ids: set[int] | frozenset[int] = frozenset(),
) -> list[str]:
    """Return scoped WIP liveness block reasons applicable to ``wip_instance``.

    A failing active job F blocks slot S unless S carries explicit ``wip-slots`` ``item_id``
    attribution AND every attributed item_id differs from F's ``item_id`` AND none of S's
    attributed item_ids currently has an active job. Legacy/unattributed slots remain blocked.
    """
    if not block_entries:
        return []
    raw_items = (wip_slot_item_ids or {}).get(wip_instance) if wip_instance else None
    slot_items: set[int] | None = (
        {int(x) for x in raw_items}
        if (isinstance(raw_items, (list, tuple, set)) and len(raw_items) > 0)
        else None
    )
    reasons: list[str] = []
    seen: set[str] = set()
    for entry in block_entries:
        if isinstance(entry, str):
            reason = entry
            f_item_int = None
        elif isinstance(entry, dict):
            reason = str(entry.get('reason') or '')
            raw_f = entry.get('item_id')
            f_item_int = int(raw_f) if (raw_f is not None and str(raw_f).strip().isdigit()) else None
        else:
            continue
        if not reason or reason in seen:
            continue
        if slot_items is not None:
            if all(iid != f_item_int and iid not in active_item_ids for iid in slot_items):
                continue
        seen.add(reason)
        reasons.append(reason)
    return reasons


def _unescape_mount_path(raw: str) -> str:
    return _MOUNT_OCTAL_RE.sub(lambda m: chr(int(m.group(1), 8)), raw)


def _normalize_mount_point(raw: str) -> str:
    cleaned = _unescape_mount_path(raw)
    if cleaned != '/':
        cleaned = cleaned.rstrip('/') or '/'
    return cleaned


def _parse_mountinfo_text(text: str) -> list[tuple[tuple[int, int] | None, str, frozenset[str]]]:
    """Parse /proc/self/mountinfo into (dev_major_minor, mount_point, options) rows."""
    entries: list[tuple[tuple[int, int] | None, str, frozenset[str]]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(' ')
        if len(parts) < 10:
            continue
        try:
            dash_idx = parts.index('-', 6)
        except ValueError:
            continue
        if dash_idx + 3 >= len(parts):
            continue
        dev_pair: tuple[int, int] | None = None
        if ':' in parts[2]:
            maj_s, min_s = parts[2].split(':', 1)
            if maj_s.isdigit() and min_s.isdigit():
                dev_pair = (int(maj_s), int(min_s))
        mount_point = _normalize_mount_point(parts[4])
        mount_opts = frozenset(opt for opt in parts[5].split(',') if opt)
        super_opts = frozenset(opt for opt in parts[dash_idx + 3].split(',') if opt)
        entries.append((dev_pair, mount_point, mount_opts | super_opts))
    return entries


def _parse_proc_mounts_text(text: str) -> list[tuple[tuple[int, int] | None, str, frozenset[str]]]:
    """Parse /proc/mounts into (None, mount_point, options) rows."""
    entries: list[tuple[tuple[int, int] | None, str, frozenset[str]]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        mount_point = _normalize_mount_point(parts[1])
        opts = frozenset(opt for opt in parts[3].split(',') if opt)
        entries.append((None, mount_point, opts))
    return entries


def _resolve_mount_options(
    path: Path,
    st_dev: int | None = None,
    *,
    mountinfo_path: str | Path | None = None,
    mounts_path: str | Path | None = None,
) -> tuple[str | None, frozenset[str] | None, str]:
    """Resolve active mount point and options for path via /proc/self/mountinfo (fallback /proc/mounts).

    Matches by longest matching mount point with (major, minor) tie-breaking on identical overmounts
    so Btrfs subvolumes (whose stat() st_dev differs from mountinfo's superblock dev) still resolve accurately.
    Fails closed (returns None options) if both mount tables are unreadable or yield no match.
    """
    mi_path = Path(_PROC_MOUNTINFO_PATH if mountinfo_path is None else mountinfo_path)
    m_path = Path(_PROC_MOUNTS_PATH if mounts_path is None else mounts_path)
    entries: list[tuple[tuple[int, int] | None, str, frozenset[str]]] = []
    errors: list[str] = []

    try:
        entries = _parse_mountinfo_text(mi_path.read_text(encoding='utf-8', errors='replace'))
    except OSError as error:
        errors.append(f'{mi_path}: {error}')
    if not entries:
        try:
            entries = _parse_proc_mounts_text(m_path.read_text(encoding='utf-8', errors='replace'))
        except OSError as error:
            errors.append(f'{m_path}: {error}')
    if not entries:
        detail = '; '.join(errors) if errors else f'no mount entries parsed from {mi_path} or {m_path}'
        return None, None, detail

    rp = str(real(path))
    if rp != '/':
        rp = rp.rstrip('/') or '/'
    dev_pair = (os.major(st_dev), os.minor(st_dev)) if st_dev is not None else None

    best_len = -1
    best_matches: list[tuple[tuple[int, int] | None, str, frozenset[str]]] = []
    for entry_dev, mp, opts in entries:
        if mp == '/' or rp == mp or rp.startswith(mp + '/'):
            mp_len = len(mp)
            if mp_len > best_len:
                best_len = mp_len
                best_matches = [(entry_dev, mp, opts)]
            elif mp_len == best_len:
                best_matches.append((entry_dev, mp, opts))
    if not best_matches:
        return None, None, f'no matching mount point found for {rp}'

    chosen = best_matches[-1]
    if dev_pair is not None:
        dev_matches = [m for m in best_matches if m[0] == dev_pair]
        if dev_matches:
            chosen = dev_matches[-1]
    return chosen[1], chosen[2], ''


def _inspect_build_cache_mount_atime(
    path: Path,
    *,
    st_dev: int | None = None,
    mountinfo_path: str | Path | None = None,
    mounts_path: str | Path | None = None,
) -> tuple[str, float | None]:
    """Check mount atime semantics for a directory build cache (I-A, I-R4-1, #1050 G12).

    Returns ``(error_reason, atime_lag_secs)``:
    - Unreadable ``lstat`` or unreadable mount options -> fail-closed non-empty error reason.
    - ``noatime`` -> ``('', None)`` signaling ``mtime``-only fallback with conservative floor
      ``BUILD_CACHE_NOATIME_MIN_AGE_HOURS`` (72h) plus full ``/proc``, running-container mount,
      Cargo ``.package-cache*`` flock, and active PeerSwarm job/lease checks.
    - Explicit ``strictatime`` (without ``relatime`` or ``lazytime``) -> ``('', 0.0)``.
    - ``relatime``, ``lazytime``, or unspecified/default Linux mount options ->
      ``('', RELATIME_ATIME_LAG_SECS)`` so atime comparison guards against up to 24h relatime lag.
    """
    if st_dev is None:
        try:
            st_dev = os.lstat(path).st_dev
        except OSError as error:
            return f'unreadable: {path} ({error})', RELATIME_ATIME_LAG_SECS
    mp, opts, err = _resolve_mount_options(
        path, st_dev, mountinfo_path=mountinfo_path, mounts_path=mounts_path,
    )
    if opts is None:
        return f'mount_options_unreadable: {err}', RELATIME_ATIME_LAG_SECS
    if 'noatime' in opts:
        return '', None
    if 'strictatime' in opts and 'relatime' not in opts and 'lazytime' not in opts:
        return '', 0.0
    return '', RELATIME_ATIME_LAG_SECS


def _check_build_cache_mount_atime(
    path: Path,
    *,
    st_dev: int | None = None,
    mountinfo_path: str | Path | None = None,
    mounts_path: str | Path | None = None,
) -> str:
    """Return non-empty reason when ``path`` sits on a noatime mount or mount options are unreadable."""
    err, lag = _inspect_build_cache_mount_atime(
        path, st_dev=st_dev, mountinfo_path=mountinfo_path, mounts_path=mounts_path,
    )
    if err:
        return err
    if lag is None:
        return 'noatime_mount'
    return ''


def _is_candidate_recent(
    candidate: Candidate,
    cutoff: float,
    *,
    use_atime: bool = False,
    atime_lag_secs: float = 0.0,
) -> bool:
    """True when mtime >= cutoff, or (with use_atime) atime >= cutoff - atime_lag_secs."""
    if candidate.newest_mtime >= cutoff:
        return True
    if use_atime and candidate.newest_atime >= (cutoff - atime_lag_secs):
        return True
    return False


def _open_path_dir_nofollow(path: Path, *, noatime: bool = False) -> int:
    """Open an existing directory path without following its final symlink, optionally with O_NOATIME."""
    flags = _DIR_OPEN_FLAGS | (_O_NOATIME if (noatime and _O_NOATIME) else 0)
    try:
        return os.open(path, flags)
    except OSError as error:
        if noatime and _O_NOATIME and error.errno == errno.EPERM:
            return os.open(path, _DIR_OPEN_FLAGS)
        raise


_CARGO_TARGET_MARKERS = ('CACHEDIR.TAG', '.rustc_info.json')


def _is_cargo_target_dir_name(name: str) -> bool:
    """True for Cargo target directory names (``target`` or ``target-*``) (#805)."""
    return name == 'target' or name.startswith('target-')


def _has_cargo_target_marker_fd(dir_fd: int, *, root_dev: int | None = None) -> bool:
    """True when an opened directory fd directly contains a regular Cargo target marker file (#805)."""
    for marker in _CARGO_TARGET_MARKERS:
        try:
            st = os.lstat(marker, dir_fd=dir_fd)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and (root_dev is None or st.st_dev == root_dev):
            return True
    return False


def _is_cargo_target_dir_path(dir_path: str, name: str, *, root_dev: int | None = None) -> bool:
    """True when ``dir_path`` is a real (non-symlink) Cargo target root containing a Cargo marker (#805)."""
    if not _is_cargo_target_dir_name(name):
        return False
    try:
        dfd = _open_path_dir_nofollow(Path(dir_path))
    except OSError:
        return False
    try:
        if root_dev is not None and os.fstat(dfd).st_dev != root_dev:
            return False
        return _has_cargo_target_marker_fd(dfd, root_dev=root_dev)
    except OSError:
        return False
    finally:
        os.close(dfd)


def _is_cargo_target_child_dir_fd(
    parent_fd: int,
    name: str,
    *,
    root_dev: int | None = None,
    noatime: bool = False,
) -> bool:
    """Descriptor-bound check that ``parent_fd/name`` is a real Cargo target root with a Cargo marker (#805)."""
    if not _is_cargo_target_dir_name(name):
        return False
    try:
        child_fd = _open_dir_nofollow(parent_fd, name, context='traversal', noatime=noatime)
    except (OSError, PermissionError):
        return False
    try:
        if root_dev is not None and os.fstat(child_fd).st_dev != root_dev:
            return False
        return _has_cargo_target_marker_fd(child_fd, root_dev=root_dev)
    except OSError:
        return False
    finally:
        os.close(child_fd)


def scan(
    candidate: Candidate,
    cutoff: float,
    stop_early: bool = True,
    *,
    use_atime: bool = False,
    atime_lag_secs: float = 0.0,
    include_dir_mtime: bool = False,
    watch_inodes: set[int] | frozenset[int] | None = None,
) -> None:
    """Fill newest timestamp (mtime, or max(atime, mtime) when use_atime=True), allocated bytes and inodes;
    refuse to cross st_dev mount boundaries (N1, I-A, I-R4-1).

    When ``watch_inodes`` is provided (e.g. plan mode's fixed ``held_inodes`` snapshot), only
    matching inodes are recorded in ``candidate.inodes``, avoiding multi-million-int sets across
    multi-TiB Cargo trees while keeping ``candidate.inodes & held_inodes`` identical.

    Directory ``st_mtime`` counts everywhere outside anchored Cargo target subtrees (so freshly created
    directories populated with old-mtime files via ``cp -p`` / ``copy2`` / hardlinks — including non-Cargo
    ``target-*`` directories like ``target-model/`` — stay protected). A ``target`` or ``target-*``
    directory counts as a Cargo target root ONLY when it directly contains a regular ``CACHEDIR.TAG`` or
    ``.rustc_info.json`` marker file. Inside an anchored Cargo target subtree (when
    ``include_dir_mtime=False``), activity age tracks non-directory entries and falls back to that
    subtree's directory ``st_mtime`` ONLY when that subtree contains zero non-directory entries. This
    prevents ``kache target-cleanup`` unlinking stale files inside dead Cargo target directories from
    falsely refreshing grace timers while keeping brand-new empty and non-Cargo directories protected (#805).
    """
    me = os.getuid()
    root_str = str(candidate.path)
    try:
        root_info = os.lstat(root_str)
    except FileNotFoundError:
        return
    except OSError as error:
        candidate.reason = f'unreadable: {error.filename or root_str}'
        return
    if use_atime and stat.S_ISDIR(root_info.st_mode):
        try:
            dir_fd = _open_path_dir_nofollow(candidate.path, noatime=True)
        except FileNotFoundError:
            return
        except OSError as error:
            candidate.reason = f'unreadable: {error.filename or root_str}'
            return
        try:
            dir_stat = os.fstat(dir_fd)
            scan_fd(
                candidate, cutoff,
                target_fd=dir_fd, target_stat=dir_stat,
                stop_early=stop_early, use_atime=True,
                atime_lag_secs=atime_lag_secs,
                include_dir_mtime=include_dir_mtime,
                watch_inodes=watch_inodes,
            )
        finally:
            os.close(dir_fd)
        return
    root_dev = root_info.st_dev
    # Every visited entry stays on root_dev, directories are visited once, and st_nlink <= 1
    # entries cannot be hardlinked elsewhere; track only multi-link non-directory inodes.
    seen: set[int] = set()

    def _merge_empty_target_subtree(done_subtree: list) -> bool:
        if not done_subtree[0]:
            if done_subtree[1] > candidate.newest_mtime:
                candidate.newest_mtime = done_subtree[1]
            if use_atime and done_subtree[2] > candidate.newest_atime:
                candidate.newest_atime = done_subtree[2]
            if done_subtree[3] > candidate.newest:
                candidate.newest = done_subtree[3]
            if stop_early and _is_candidate_recent(
                candidate, cutoff, use_atime=use_atime, atime_lag_secs=atime_lag_secs,
            ):
                candidate.stopped_early = True
                return True
        return False

    def record_stat(info: os.stat_result, target_subtree: list | None) -> bool:
        is_dir = stat.S_ISDIR(info.st_mode)
        entry_ts = max(info.st_atime, info.st_mtime) if use_atime else info.st_mtime
        deferred_dir = is_dir and target_subtree is not None
        if not deferred_dir:
            if not is_dir and target_subtree is not None:
                target_subtree[0] = True
            if info.st_mtime > candidate.newest_mtime:
                candidate.newest_mtime = info.st_mtime
            if use_atime and info.st_atime > candidate.newest_atime:
                candidate.newest_atime = info.st_atime
            if entry_ts > candidate.newest:
                candidate.newest = entry_ts
        else:
            if info.st_mtime > target_subtree[1]:
                target_subtree[1] = info.st_mtime
            if use_atime and info.st_atime > target_subtree[2]:
                target_subtree[2] = info.st_atime
            if entry_ts > target_subtree[3]:
                target_subtree[3] = entry_ts
        if watch_inodes is None:
            candidate.inodes.add(info.st_ino)
        elif watch_inodes and info.st_ino in watch_inodes:
            candidate.inodes.add(info.st_ino)
        if is_dir or info.st_nlink <= 1:
            candidate.allocated += info.st_blocks * 512
        else:
            ino = info.st_ino
            if ino not in seen:
                seen.add(ino)
                candidate.allocated += info.st_blocks * 512
        if stop_early and (not deferred_dir) and _is_candidate_recent(
            candidate, cutoff, use_atime=use_atime, atime_lag_secs=atime_lag_secs,
        ):
            candidate.stopped_early = True
            return True
        return False

    root_is_dir = stat.S_ISDIR(root_info.st_mode)
    root_subtree: list | None = (
        [False, 0.0, 0.0, 0.0]
        if (
            root_is_dir
            and not include_dir_mtime
            and _is_cargo_target_dir_path(root_str, candidate.path.name, root_dev=root_dev)
        )
        else None
    )
    if root_info.st_uid != me:
        if not root_is_dir:
            candidate.reason = f'different_owner_uid:{root_info.st_uid}:{root_str}'
        elif not os.access(root_str, os.W_OK | os.X_OK):
            candidate.reason = f'directory owned by uid {root_info.st_uid} and not writable: {root_str}'
        else:
            candidate.reason = f'directory owned by uid {root_info.st_uid}: {root_str}'
        return
    if record_stat(root_info, root_subtree):
        return
    if not root_is_dir:
        return

    stack: list[tuple[str | None, list | None]] = []
    if root_subtree is not None:
        stack.append((None, root_subtree))
    stack.append((root_str, root_subtree))
    while stack:
        cur, cur_subtree = stack.pop()
        if cur is None:
            if cur_subtree is not None and _merge_empty_target_subtree(cur_subtree):
                return
            continue
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        candidate.reason = f'unreadable: {entry.path} ({error})'
                        return
                    if info.st_dev != root_dev:
                        candidate.reason = f'crosses_filesystem_mount: {entry.path} (dev {info.st_dev} != {root_dev})'
                        return
                    is_dir = stat.S_ISDIR(info.st_mode)
                    if info.st_uid != me:
                        if is_dir:
                            if not os.access(entry.path, os.W_OK | os.X_OK):
                                candidate.reason = f'directory owned by uid {info.st_uid} and not writable: {entry.path}'
                            else:
                                candidate.reason = f'directory owned by uid {info.st_uid}: {entry.path}'
                        else:
                            candidate.reason = f'different_owner_uid:{info.st_uid}:{entry.path}'
                        return
                    started_subtree = False
                    if cur_subtree is not None:
                        entry_subtree = cur_subtree
                    elif (
                        is_dir
                        and not include_dir_mtime
                        and _is_cargo_target_dir_path(entry.path, entry.name, root_dev=root_dev)
                    ):
                        entry_subtree = [False, 0.0, 0.0, 0.0]
                        started_subtree = True
                    else:
                        entry_subtree = None
                    if record_stat(info, entry_subtree):
                        return
                    if is_dir:
                        if started_subtree and entry_subtree is not None:
                            stack.append((None, entry_subtree))
                        stack.append((entry.path, entry_subtree))
        except FileNotFoundError:
            continue
        except OSError as error:
            candidate.reason = f'unreadable: {error.filename or cur}'
            return


def _scan_tree(
    path: Path,
    cutoff: float,
    *,
    stop_early: bool = True,
    use_atime: bool = False,
    atime_lag_secs: float = 0.0,
    include_dir_mtime: bool = False,
    watch_inodes: set[int] | frozenset[int] | None = None,
) -> tuple[float, int, set[int], str]:
    cand = Candidate(path, 'tree')
    scan(
        cand, cutoff, stop_early=stop_early, use_atime=use_atime,
        atime_lag_secs=atime_lag_secs, include_dir_mtime=include_dir_mtime,
        watch_inodes=watch_inodes,
    )
    return cand.newest, cand.allocated, cand.inodes, cand.reason


def _scan_tree_cached(
    path: Path,
    cutoff: float,
    *,
    stop_early: bool = True,
    scan_cache: dict | None = None,
    cache_cutoff: float | None = None,
    watch_inodes: set[int] | frozenset[int] | None = None,
) -> tuple[float, int, set[int], str]:
    """Cached wrapper around ``scan()`` that reuses complete scans across early_reclaim & cutoff checks."""
    if scan_cache is not None and path in scan_cache:
        cached = scan_cache[path]
        if len(cached) == 6:
            c_newest, c_alloc, c_inodes, c_err, c_complete, c_watched = cached
        elif len(cached) == 5:
            c_newest, c_alloc, c_inodes, c_err, c_complete = cached
            c_watched = None
        else:
            c_newest, c_alloc, c_inodes, c_err = cached
            c_complete, c_watched = False, None
        inodes_ok = (c_watched is None) or (
            watch_inodes is not None and (c_watched is watch_inodes or c_watched == watch_inodes)
        )
        if inodes_ok and (c_complete or (stop_early and (cache_cutoff is None or cutoff == cache_cutoff))):
            return c_newest, c_alloc, c_inodes, c_err
    cand = Candidate(path, 'tree')
    scan(cand, cutoff, stop_early=stop_early, watch_inodes=watch_inodes)
    complete = (not cand.stopped_early) and (not cand.reason)
    if scan_cache is not None and (complete or (stop_early and (cache_cutoff is None or cutoff == cache_cutoff))):
        scan_cache[path] = (cand.newest, cand.allocated, cand.inodes, cand.reason, complete, watch_inodes)
    return cand.newest, cand.allocated, cand.inodes, cand.reason


def scan_fd(
    candidate: Candidate,
    cutoff: float,
    *,
    target_fd: int | None,
    target_stat: os.stat_result,
    stop_early: bool = True,
    ignore_inodes=(),
    adjusted_mtimes=None,
    use_atime: bool = False,
    atime_lag_secs: float = 0.0,
    include_dir_mtime: bool = False,
    watch_inodes: set[int] | frozenset[int] | None = None,
) -> None:
    """Descriptor-bound equivalent of scan(), refusing to cross st_dev mount boundaries (N1, I-A, I-R4-1)."""
    me = os.getuid()
    root_dev = target_stat.st_dev
    seen: set[int] = set()
    ignored = set(ignore_inodes)
    adjusted = adjusted_mtimes or {}
    stopped_early = False

    def _merge_empty_target_subtree(done_subtree: list) -> bool:
        nonlocal stopped_early
        if not done_subtree[0]:
            if done_subtree[1] > candidate.newest_mtime:
                candidate.newest_mtime = done_subtree[1]
            if use_atime and done_subtree[2] > candidate.newest_atime:
                candidate.newest_atime = done_subtree[2]
            if done_subtree[3] > candidate.newest:
                candidate.newest = done_subtree[3]
            if stop_early and _is_candidate_recent(
                candidate, cutoff, use_atime=use_atime, atime_lag_secs=atime_lag_secs,
            ):
                stopped_early = True
                candidate.stopped_early = True
                return True
        return False

    def record(info: os.stat_result, target_subtree: list | None) -> bool:
        nonlocal stopped_early
        is_dir = stat.S_ISDIR(info.st_mode)
        deferred_dir = is_dir and target_subtree is not None
        if not ignored and not adjusted:
            mtime = info.st_mtime
            ts = max(info.st_atime, mtime) if use_atime else mtime
            skip_ts = False
        else:
            key = (info.st_dev, info.st_ino)
            skip_ts = key in ignored
            if not skip_ts:
                mtime = info.st_mtime
                if key in adjusted:
                    expected_ns, prior_mtime = adjusted[key]
                    if info.st_mtime_ns == expected_ns:
                        mtime = prior_mtime
                ts = max(info.st_atime, mtime) if use_atime else mtime
        if not skip_ts:
            if not deferred_dir:
                if not is_dir and target_subtree is not None:
                    target_subtree[0] = True
                if mtime > candidate.newest_mtime:
                    candidate.newest_mtime = mtime
                if use_atime and info.st_atime > candidate.newest_atime:
                    candidate.newest_atime = info.st_atime
                if ts > candidate.newest:
                    candidate.newest = ts
            else:
                if mtime > target_subtree[1]:
                    target_subtree[1] = mtime
                if use_atime and info.st_atime > target_subtree[2]:
                    target_subtree[2] = info.st_atime
                if ts > target_subtree[3]:
                    target_subtree[3] = ts
        if watch_inodes is None:
            candidate.inodes.add(info.st_ino)
        elif watch_inodes and info.st_ino in watch_inodes:
            candidate.inodes.add(info.st_ino)
        if is_dir or info.st_nlink <= 1:
            candidate.allocated += info.st_blocks * 512
        else:
            ino = info.st_ino
            if ino not in seen:
                seen.add(ino)
                candidate.allocated += info.st_blocks * 512
        if stop_early and (not deferred_dir) and _is_candidate_recent(
            candidate, cutoff, use_atime=use_atime, atime_lag_secs=atime_lag_secs,
        ):
            stopped_early = True
            candidate.stopped_early = True
            return True
        return False

    root_is_dir = stat.S_ISDIR(target_stat.st_mode)
    root_subtree: list | None = (
        [False, 0.0, 0.0, 0.0]
        if (
            root_is_dir
            and target_fd is not None
            and not include_dir_mtime
            and _is_cargo_target_dir_name(candidate.path.name)
            and _has_cargo_target_marker_fd(target_fd, root_dev=root_dev)
        )
        else None
    )
    if target_stat.st_uid != me:
        if target_fd is None:
            candidate.reason = f'different_owner_uid:{target_stat.st_uid}:{candidate.path}'
        elif not os.access('.', os.W_OK | os.X_OK, dir_fd=target_fd):
            candidate.reason = f'directory owned by uid {target_stat.st_uid} and not writable: {candidate.path}'
        else:
            candidate.reason = f'directory owned by uid {target_stat.st_uid}: {candidate.path}'
        return
    if record(target_stat, root_subtree) or target_fd is None:
        return

    def walk(cur_fd: int, cur_path: Path, cur_subtree: list | None):
        try:
            names = os.listdir(cur_fd)
        except OSError as error:
            candidate.reason = f'unreadable: {error.filename or cur_path}'
            return
        child_dirs: list[tuple[str, os.stat_result, list | None, bool]] = []
        for name in names:
            try:
                info = os.lstat(name, dir_fd=cur_fd)
            except FileNotFoundError:
                continue
            except OSError as error:
                candidate.reason = f'unreadable: {cur_path / name} ({error})'
                return
            if info.st_dev != root_dev:
                candidate.reason = f'crosses_filesystem_mount: {cur_path / name} (dev {info.st_dev} != {root_dev})'
                return
            is_dir = stat.S_ISDIR(info.st_mode)
            if info.st_uid != me:
                if is_dir:
                    if not os.access(name, os.W_OK | os.X_OK, dir_fd=cur_fd):
                        candidate.reason = f'directory owned by uid {info.st_uid} and not writable: {cur_path / name}'
                    else:
                        candidate.reason = f'directory owned by uid {info.st_uid}: {cur_path / name}'
                else:
                    candidate.reason = f'different_owner_uid:{info.st_uid}:{cur_path / name}'
                return
            if cur_subtree is not None:
                entry_subtree, started_here = cur_subtree, False
            elif (
                is_dir
                and not include_dir_mtime
                and _is_cargo_target_child_dir_fd(cur_fd, name, root_dev=root_dev, noatime=use_atime)
            ):
                entry_subtree, started_here = [False, 0.0, 0.0, 0.0], True
            else:
                entry_subtree, started_here = None, False
            if record(info, entry_subtree):
                return
            if is_dir:
                child_dirs.append((name, info, entry_subtree, started_here))
        for name, info, child_subtree, started_here in child_dirs:
            try:
                child_fd = _open_dir_nofollow(cur_fd, name, context='traversal', noatime=use_atime)
            except PermissionError as error:
                candidate.reason = str(error)
                return
            except OSError:
                candidate.reason = f'unreadable: {cur_path / name}'
                return
            try:
                child_stat = os.fstat(child_fd)
                if child_stat.st_dev != root_dev:
                    candidate.reason = f'crosses_filesystem_mount: {cur_path / name} (dev {child_stat.st_dev} != {root_dev})'
                    return
                if child_stat.st_uid != me:
                    candidate.reason = f'directory owned by uid {child_stat.st_uid}: {cur_path / name}'
                    return
                walk(child_fd, cur_path / name, child_subtree)
            finally:
                os.close(child_fd)
            if candidate.reason or stopped_early:
                return
            if started_here and child_subtree is not None:
                if _merge_empty_target_subtree(child_subtree):
                    return

    walk(target_fd, candidate.path, root_subtree)
    if not candidate.reason and not stopped_early and root_subtree is not None:
        _merge_empty_target_subtree(root_subtree)


# ------------------------- Containment, Locks & Descriptor-Bound Removal -------------------------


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


def _is_cpu_gate_kind(kind: str) -> bool:
    return kind in ('cpu-gate', 'cpu_gate')


def _extract_candidate_item_ids(name: str) -> set[int]:
    """Extract plausible PeerSwarm item numbers embedded in a cache/scratch/task directory name.

    Skips hardware/architecture/version prefixes (sm120, sm121, cu130, gb10, fp16, bf16, v41, etc.).
    """
    if not name:
        return set()
    low = name.lower()
    ids: set[int] = set()
    for m in _EMBEDDED_ITEM_DIGIT_RE.finditer(low):
        prefix = m.group(1)
        if prefix and any(prefix == p or prefix.endswith(p) for p in _NON_ITEM_DIGIT_PREFIXES):
            continue
        val = int(m.group(2))
        if 100 <= val <= 99999:
            ids.add(val)
    return ids


def _matching_open_item_reason(name: str, open_item_ids: set[int] | frozenset[int]) -> str:
    """Return a protection reason when ``name`` embeds a currently non-closed PeerSwarm item ID."""
    if not open_item_ids or not name:
        return ''
    hits = sorted(_extract_candidate_item_ids(name) & open_item_ids)
    if hits:
        return f'active_open_item:#{hits[0]}'
    return ''


def _measure_kept_bytes(
    path: Path,
    *,
    noatime: bool = False,
    max_entries: int = KEPT_MEASURE_MAX_ENTRIES,
    deadline: float | None = None,
) -> int:
    """Best-effort read-only allocated byte measurement (st_blocks * 512, hardlink-deduped, st_dev-bounded).

    Uses O_NOFOLLOW and optional O_NOATIME (never bumping st_atime on build caches), never crosses
    filesystem mount boundaries, and stops cleanly if ``deadline`` or ``max_entries`` is reached.
    """
    try:
        top_st = os.lstat(path)
    except OSError:
        return 0
    if stat.S_ISLNK(top_st.st_mode):
        return 0
    if not stat.S_ISDIR(top_st.st_mode):
        return top_st.st_blocks * 512

    root_dev = top_st.st_dev
    seen: set[int] = set()
    total = top_st.st_blocks * 512
    visited = 1
    flags = _DIR_OPEN_FLAGS | (_O_NOATIME if (noatime and _O_NOATIME) else 0)

    def _open_dir(parent_fd: int | None, name: str | Path) -> int | None:
        try:
            if parent_fd is None:
                return os.open(name, flags)
            return os.open(name, flags, dir_fd=parent_fd)
        except OSError as error:
            if noatime and _O_NOATIME and error.errno == errno.EPERM:
                try:
                    if parent_fd is None:
                        return os.open(name, _DIR_OPEN_FLAGS)
                    return os.open(name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
                except OSError:
                    return None
            return None

    root_fd = _open_dir(None, path)
    if root_fd is None:
        return total
    stack: list[int] = [root_fd]
    try:
        while stack:
            if deadline is not None and time.monotonic() >= deadline:
                break
            cur_fd = stack.pop()
            try:
                try:
                    names = os.listdir(cur_fd)
                except OSError:
                    continue
                for name in names:
                    if visited >= max_entries:
                        return total
                    if (visited & 255) == 0 and deadline is not None and time.monotonic() >= deadline:
                        return total
                    try:
                        info = os.lstat(name, dir_fd=cur_fd)
                    except OSError:
                        continue
                    visited += 1
                    if info.st_dev != root_dev or stat.S_ISLNK(info.st_mode):
                        continue
                    is_dir = stat.S_ISDIR(info.st_mode)
                    if is_dir or info.st_nlink <= 1:
                        total += info.st_blocks * 512
                    else:
                        ino = info.st_ino
                        if ino not in seen:
                            seen.add(ino)
                            total += info.st_blocks * 512
                    if is_dir:
                        child_fd = _open_dir(cur_fd, name)
                        if child_fd is not None:
                            try:
                                cst = os.fstat(child_fd)
                                if cst.st_dev == root_dev:
                                    stack.append(child_fd)
                                else:
                                    os.close(child_fd)
                            except OSError:
                                os.close(child_fd)
            finally:
                os.close(cur_fd)
    finally:
        for rem_fd in stack:
            try:
                os.close(rem_fd)
            except OSError:
                pass
    return total


def _check_cuteafd_snapshot_at(dir_fd: int) -> str:
    """Verify descriptor ``dir_fd`` directly contains CuteAFD snapshot markers (G13a).

    Requires BOTH direct ``peerswarm.toml`` (regular file, O_NOFOLLOW) AND direct
    ``scripts`` (directory, O_NOFOLLOW) on the same filesystem device. Returns ``''``
    when valid, else ``'not_cuteafd_snapshot'``.
    """
    try:
        dir_st = os.fstat(dir_fd)
    except OSError:
        return 'not_cuteafd_snapshot'
    if not stat.S_ISDIR(dir_st.st_mode):
        return 'not_cuteafd_snapshot'
    try:
        toml_fd = os.open('peerswarm.toml', _PATH_FILE_OPEN_FLAGS, dir_fd=dir_fd)
    except OSError:
        return 'not_cuteafd_snapshot'
    try:
        toml_st = os.fstat(toml_fd)
        if not stat.S_ISREG(toml_st.st_mode) or toml_st.st_dev != dir_st.st_dev:
            return 'not_cuteafd_snapshot'
    except OSError:
        return 'not_cuteafd_snapshot'
    finally:
        os.close(toml_fd)

    try:
        scripts_fd = os.open('scripts', _PATH_DIR_OPEN_FLAGS, dir_fd=dir_fd)
    except OSError:
        return 'not_cuteafd_snapshot'
    try:
        scripts_st = os.fstat(scripts_fd)
        if not stat.S_ISDIR(scripts_st.st_mode) or scripts_st.st_dev != dir_st.st_dev:
            return 'not_cuteafd_snapshot'
    except OSError:
        return 'not_cuteafd_snapshot'
    finally:
        os.close(scripts_fd)
    return ''


def _check_cuteafd_snapshot_path(entry: Path) -> str:
    """Path wrapper around ``_check_cuteafd_snapshot_at`` using O_NOFOLLOW."""
    try:
        dir_fd = os.open(entry, _PATH_DIR_OPEN_FLAGS)
    except OSError:
        return 'not_cuteafd_snapshot'
    try:
        return _check_cuteafd_snapshot_at(dir_fd)
    finally:
        os.close(dir_fd)


def _check_closed_worktree_binding(
    entry: Path,
    closed_worktree_names: set[str] | frozenset[str] | None,
) -> str:
    """Verify a G13a candidate binds explicitly to a closed PeerSwarm item/worktree DB record."""
    if closed_worktree_names is None:
        return 'protected: closed_worktree_bindings_unavailable'
    if entry.name in closed_worktree_names or str(real(entry)) in closed_worktree_names:
        return ''
    return 'not_bound_to_closed_worktree'


def _scan_protected_content_markers(
    entry: Path,
    *,
    kind: str,
    max_depth: int | None = None,
    max_entries: int | None = None,
) -> str:
    """Refuse directories holding nested .git metadata, model weights/cards, SparkNest seals, venvs, or active job artifacts.

    Uses ``O_NOFOLLOW`` descriptor-bound traversal bounded to ``entry``'s ``st_dev`` and fails
    closed on unreadable directories or entry-cap overflow so nested repos/checkpoints/seals are never missed.
    """
    is_build_cache = kind == 'work_data_build_cache'
    if max_depth is None:
        max_depth = (
            _BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_DEPTH
            if is_build_cache
            else _CONTENT_MARKER_SCAN_MAX_DEPTH
        )
    if max_entries is None:
        max_entries = (
            _BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_ENTRIES
            if is_build_cache
            else _CONTENT_MARKER_SCAN_MAX_ENTRIES
        )
    try:
        top_st = os.lstat(entry)
    except OSError as error:
        return f'protected: content_marker_stat_failed:{error}'
    if stat.S_ISLNK(top_st.st_mode):
        return 'protected: refusing_symlink'
    if not stat.S_ISDIR(top_st.st_mode):
        return ''

    root_dev = top_st.st_dev
    try:
        root_fd = os.open(entry, _DIR_OPEN_FLAGS)
    except OSError as error:
        return f'protected: content_marker_unreadable:{error}'

    is_ad_hoc = kind in ('ad_hoc_cache', 'remote_var_tmp')
    is_task_snap = kind in ('remote_task_snapshot', 'remote_worktree_extra', 'remote_var_tmp')
    visited = 0
    stack: list[tuple[int, int]] = [(root_fd, 0)]
    try:
        while stack:
            cur_fd, depth = stack.pop()
            try:
                try:
                    sc_entries = list(os.scandir(cur_fd))
                except OSError as error:
                    return f'protected: content_marker_unreadable:{error}'
                for de in sc_entries:
                    visited += 1
                    if visited > max_entries:
                        return 'protected: content_marker_scan_limit_exceeded'
                    name = de.name
                    low = name.lower()
                    # Any nested (or top-level) .git entry (file, directory, or symlink) at any scanned depth.
                    if name == '.git':
                        return 'protected: nested_git_metadata:.git'
                    # Weights / checkpoints at any scanned depth.
                    if low.endswith(_WEIGHT_FILE_SUFFIXES) or (low.startswith('pytorch_model') and low.endswith('.bin')):
                        return f'protected: model_weight_file:{name}'
                    # SparkNest seals (depth <= 3, or any scanned depth for anchored build caches).
                    if (is_build_cache or depth <= 3) and (low.startswith('.sparknest') or name in _SPARKNEST_SEAL_NAMES):
                        return f'protected: sparknest_seal:{name}'
                    # Python venvs (depth <= 2).
                    if depth <= 2 and name == 'pyvenv.cfg':
                        return 'protected: python_venv:pyvenv.cfg'
                    # HF / CuteAFD checkpoint metadata (depth <= 2).
                    if depth <= 2 and name in _MODEL_CHECKPOINT_NAMES:
                        return f'protected: model_checkpoint_metadata:{name}'
                    # Model cards / repo READMEs in ad-hoc caches/* (depth <= 2).
                    if is_ad_hoc and depth <= 2 and name in _MODEL_CARD_NAMES:
                        return f'protected: model_card_or_readme:{name}'
                    # Active / unpulled job artifacts in remote NOGIT peers/*/tasks/* (depth <= 2).
                    if is_task_snap and depth <= 2 and (
                        low.endswith(_TASK_JOB_ARTIFACT_SUFFIXES)
                        or low.startswith(('.peerswarm-active', '.peerswarm-job'))
                        or (low.startswith('job-') and low.endswith(('.log', '.sh')))
                    ):
                        return f'protected: active_job_artifact:{name}'
                    # PeerSwarm job/receipt exit markers at any scanned depth inside anchored build caches.
                    if is_build_cache and (
                        low.endswith(('.exit', '.exit.ephemeral', '.exit.tmp'))
                        or '.exit.ephemeral.tmp.' in low
                        or low.startswith(('.peerswarm-active', '.peerswarm-job'))
                    ):
                        return f'protected: active_job_artifact:{name}'
                    try:
                        is_link = de.is_symlink()
                        is_dir = (not is_link) and de.is_dir(follow_symlinks=False)
                    except OSError as error:
                        return f'protected: content_marker_unreadable:{error}'
                    if is_dir:
                        if depth >= max_depth:
                            return 'protected: content_marker_scan_depth_exceeded'
                        try:
                            child_fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                        except OSError as error:
                            return f'protected: content_marker_unreadable:{error}'
                        try:
                            cst = os.fstat(child_fd)
                        except OSError as error:
                            os.close(child_fd)
                            return f'protected: content_marker_unreadable:{error}'
                        if cst.st_dev != root_dev:
                            os.close(child_fd)
                            return 'protected: content_marker_cross_device_mount'
                        stack.append((child_fd, depth + 1))
            finally:
                os.close(cur_fd)
    finally:
        for rem_fd, _ in stack:
            try:
                os.close(rem_fd)
            except OSError:
                pass
    return ''


def _normalize_work_data_receipt_name(name: str) -> str:
    """Lowercase a filename and strip chained compression/rotation extensions."""
    cur = name.lower()
    while True:
        stripped = cur
        for ext in _WORK_DATA_ROTATION_WRAPPER_SUFFIXES:
            if stripped.endswith(ext) and len(stripped) > len(ext):
                stripped = stripped[:-len(ext)]
                break
        else:
            m = _WORK_DATA_NUMERIC_ROTATION_RE.search(stripped)
            if m is not None and m.start() > 0:
                stripped = stripped[:m.start()]
        if stripped == cur:
            return cur
        cur = stripped


def _is_work_data_receipt_name(name: str) -> bool:
    """True when ``name`` (or its decompressed/unrotated base) matches a protected receipt/log/script/data/archive suffix."""
    low = name.lower()
    if '.exit.ephemeral.tmp.' in low or low.endswith(_WORK_DATA_RECEIPT_SUFFIXES):
        return True
    return _normalize_work_data_receipt_name(low).endswith(_WORK_DATA_RECEIPT_SUFFIXES)


def _scan_work_data_receipt_markers(
    entry: Path,
    *,
    max_depth: int = _CONTENT_MARKER_SCAN_MAX_DEPTH,
    max_entries: int = _CONTENT_MARKER_SCAN_MAX_ENTRIES,
) -> str:
    """Fail-closed scan refusing any receipts, JSON/JSONL, logs, scripts, data, archives, or report files under work/data/scratch."""
    try:
        top_st = os.lstat(entry)
    except OSError as error:
        return f'protected: work_data_receipt_stat_failed ({error})'
    if stat.S_ISLNK(top_st.st_mode):
        return 'protected: refusing_symlink'
    if not stat.S_ISDIR(top_st.st_mode):
        return ''

    root_dev = top_st.st_dev
    try:
        root_fd = os.open(entry, _DIR_OPEN_FLAGS)
    except OSError as error:
        return f'protected: work_data_receipt_unreadable ({error})'

    visited = 0
    stack: list[tuple[int, int]] = [(root_fd, 0)]
    try:
        while stack:
            cur_fd, depth = stack.pop()
            try:
                try:
                    sc_entries = list(os.scandir(cur_fd))
                except OSError as error:
                    return f'protected: work_data_receipt_unreadable ({error})'
                for de in sc_entries:
                    visited += 1
                    if visited > max_entries:
                        return 'protected: work_data_receipt_scan_limit_exceeded'
                    name = de.name
                    if _is_work_data_receipt_name(name):
                        return f'protected: work_data_receipt_or_log ({name})'
                    try:
                        is_link = de.is_symlink()
                        is_dir = (not is_link) and de.is_dir(follow_symlinks=False)
                    except OSError as error:
                        return f'protected: work_data_receipt_unreadable ({error})'
                    if is_dir:
                        if depth >= max_depth:
                            return 'protected: work_data_receipt_scan_depth_exceeded'
                        try:
                            child_fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                        except OSError as error:
                            return f'protected: work_data_receipt_unreadable ({error})'
                        try:
                            cst = os.fstat(child_fd)
                        except OSError as error:
                            os.close(child_fd)
                            return f'protected: work_data_receipt_unreadable ({error})'
                        if cst.st_dev != root_dev:
                            os.close(child_fd)
                            return 'protected: work_data_receipt_cross_device_mount'
                        stack.append((child_fd, depth + 1))
            finally:
                os.close(cur_fd)
    finally:
        for rem_fd, _ in stack:
            try:
                os.close(rem_fd)
            except OSError:
                pass
    return ''


def _stale_wip_container_warnings(kept_containers: list[dict], cache_root: Path) -> list[str]:
    """Emit read-only visibility warnings for kept running WIP containers older than 48h holding mounts."""
    out: list[str] = []
    real_root = real(cache_root) if cache_root.exists() else None
    for entry in kept_containers:
        if not entry.get('running'):
            continue
        if entry.get('wip_role') == 'golden':
            continue
        age_h = float(entry.get('age_hours') or 0.0)
        if age_h < STALE_WIP_CONTAINER_WARN_HOURS:
            continue
        raw_mount = entry.get('wip_mount')
        if not raw_mount:
            continue
        mount_label = str(raw_mount)
        if real_root is not None:
            try:
                mount_label = Path(raw_mount).relative_to(real_root).as_posix()
            except ValueError:
                mount_label = Path(raw_mount).name or mount_label
        reasons = entry.get('reasons') or []
        top_reason = str(reasons[0]) if reasons else 'kept'
        out.append(
            f'stale_wip_container_holding_mount:{entry.get("target", "")} '
            f'(age={age_h:.1f}h, mount={mount_label}, kept={top_reason})'
        )
    return out


def _collect_present_wip_instances(
    cache_root: Path,
    containers: list[ContainerInfo],
    *,
    legacy_cache_root: Path | None = None,
) -> list[str]:
    """Return sorted WIP instance names currently present on this host (Docker or disk)."""
    present: set[str] = set()
    for c in containers:
        if c.is_wip and c.wip_instance:
            present.add(c.wip_instance)
    roots_to_check: list[Path] = []
    if cache_root.exists() and not cache_root.is_symlink() and cache_root.is_dir():
        roots_to_check.append(real(cache_root))
    if legacy_cache_root is not None and _is_real_dir(legacy_cache_root):
        rlr = real(legacy_cache_root)
        if rlr not in roots_to_check:
            roots_to_check.append(rlr)
    for root in roots_to_check:
        bdir = root / 'builds'
        if _is_real_dir(bdir):
            try:
                for entry in bdir.iterdir():
                    if entry.name.startswith('wip-') and not _is_wip_instance_lock_file(entry.name):
                        inst = _wip_instance_from_build_name(entry.name)
                        if inst:
                            present.add(inst)
            except OSError:
                pass
        wrdir = root / 'wip-run'
        if _is_real_dir(wrdir):
            try:
                for entry in wrdir.iterdir():
                    if not entry.name.startswith('.') and _is_real_dir(entry):
                        present.add(entry.name)
            except OSError:
                pass
        try:
            for entry in root.iterdir():
                if WIP_HELPER_RE.fullmatch(entry.name):
                    inst = _wip_instance_from_build_name(entry.name)
                    if inst:
                        present.add(inst)
        except OSError:
            pass
    return sorted(present)


def _is_ad_hoc_top_dir_name(name: str) -> bool:
    """True when ``name`` is a non-shared, non-protected ad-hoc top-level dir under caches/ (G3)."""
    if not name or name.startswith('.'):
        return False
    if name in SHARED_CACHE_STORES or name in PROTECTED_BUILD_STORES or name in HARD_PROTECTED_NAMES:
        return False
    if name.startswith(('placement-', 'kache', 'tmp.', 'venv')):
        return False
    if WIP_HELPER_RE.fullmatch(name):
        return False
    return True


def _relative_candidate_parts(path: Path, root: Path, *, allow_multihost_roots: bool = False) -> tuple[str, ...]:
    """Validate lexical candidate path under cache root and return relative parts."""
    path = Path(path)
    root = Path(root)
    real_root = Path(os.path.realpath(root))
    rel = None
    for base in (root, real_root):
        try:
            rel = path.relative_to(base)
            break
        except ValueError:
            continue
    if rel is None:
        raise PermissionError(f'path escapes cache root: {path}')
    parts = rel.parts
    if not parts or any(part in ('', '.', '..') for part in parts):
        raise PermissionError(f'invalid candidate path under cache root: {path}')
    if len(parts) >= 2 and parts[0] == 'builds' and parts[1] in PLACEMENT_ROOTS:
        raise PermissionError(f'hard_protected: {rel.as_posix()}')
    if allow_multihost_roots:
        if _has_hard_protected_component(parts):
            raise PermissionError(f'hard_protected: {rel.as_posix()}')
        top = parts[0]
        if WIP_HELPER_RE.fullmatch(top):
            if len(parts) != 1:
                raise PermissionError(f'invalid helper candidate path: {path}')
            return parts
        if top == 'wip-slots':
            if len(parts) in (2, 3) and parts[-1].endswith('.json') and not any(p.startswith('.') for p in parts):
                return parts
            raise PermissionError(f'invalid wip-slots candidate path: {path}')
        if len(parts) == 1 and _is_ad_hoc_top_dir_name(top):
            return parts
        if top not in MULTIHOST_ALLOWED_TOP_DIRS or len(parts) < 2:
            raise PermissionError(f'path is outside allowed cache directories: {path}')
        return parts
    if len(parts) < 2:
        raise PermissionError(f'invalid candidate path under cache root: {path}')
    if parts[0] not in PIN_TOP_DIRS:
        raise PermissionError(f'path is outside builds/ and wip-run/: {path}')
    if parts[0] == 'builds' and parts[1] in PROTECTED_BUILDS:
        raise PermissionError(f'protected builds entry: {path}')
    return parts


def _parse_remote_unit_entry(name: str, *, is_dir: bool) -> tuple[bool, str]:
    """Validate a ``work/data/remote-units`` entry name and return ``(ok, unit_base)`` (G13)."""
    if not name or name.startswith('.') or '/' in name:
        return False, ''
    if is_dir:
        for sfx in REMOTE_UNIT_DIR_SUFFIXES:
            if name.endswith(sfx):
                stem = name[:-len(sfx)]
                return (bool(stem), stem)
        return False, ''
    if '.exit.ephemeral.tmp.' in name:
        stem, suffix = name.rsplit('.exit.ephemeral.tmp.', 1)
        return (bool(stem and suffix), stem)
    for sfx in REMOTE_UNIT_FILE_SUFFIXES:
        if name.endswith(sfx):
            stem = name[:-len(sfx)]
            return (bool(stem), stem)
    return False, ''


def _secondary_relative_parts(path: Path, root: Path, kind: str) -> tuple[str, ...]:
    """Validate lexical candidate path under an allowed secondary root (G5/G6/G8/G11/G13)."""
    path = Path(path)
    root = Path(root)
    real_root = Path(os.path.realpath(root))
    rel = None
    for base in (root, real_root):
        try:
            rel = path.relative_to(base)
            break
        except ValueError:
            continue
    if rel is None:
        raise PermissionError(f'path escapes secondary root ({kind}): {path}')
    parts = rel.parts
    if not parts or any(part in ('', '.', '..') for part in parts):
        raise PermissionError(f'invalid secondary candidate path ({kind}): {path}')
    if _has_hard_protected_component(parts):
        raise PermissionError(f'hard_protected: {rel.as_posix()}')
    if kind == 'legacy_build':
        if parts[0] == 'builds' and len(parts) == 2:
            if (
                parts[1] in PROTECTED_BUILD_STORES
                or parts[1].startswith('wip-')
                or _is_wip_instance_lock_file(parts[1])
            ):
                raise PermissionError(f'hard_protected: {rel.as_posix()}')
            return parts
        if parts[0] == 'wip-run' and len(parts) >= 2:
            return parts
        raise PermissionError(f'path outside legacy builds/ and wip-run/: {path}')
    if kind == 'work_scratch':
        if len(parts) == 3 and parts[0] == 'work' and parts[1] == 'scratch' and not parts[2].startswith('.'):
            return parts
        raise PermissionError(f'path outside work/scratch/: {path}')
    if kind == 'work_data_scratch':
        if (
            len(parts) == 4
            and parts[0] == 'work'
            and parts[1] == 'data'
            and parts[2] == 'scratch'
            and not parts[3].startswith('.')
        ):
            return parts
        raise PermissionError(f'path outside work/data/scratch/: {path}')
    if kind == 'work_data_build_cache':
        if (
            len(parts) == 4
            and parts[0] == 'work'
            and parts[1] == 'data'
            and not parts[2].startswith('.')
            and parts[2] not in WORK_DATA_PROTECTED_TOP_DIRS
            and not _WORK_DATA_YEAR_OR_DATE_RE.fullmatch(parts[2])
            and _is_cargo_target_dir_name(parts[3])
        ):
            return parts
        raise PermissionError(f'path outside allowed work/data/<dir>/target*: {path}')
    if kind == 'remote_task_snapshot':
        if (
            len(parts) == 4
            and parts[0] == 'peers'
            and parts[2] == 'tasks'
            and not any(p.startswith('.') for p in parts)
        ):
            return parts
        raise PermissionError(f'path outside peers/*/tasks/*: {path}')
    if kind == 'remote_tmp':
        if len(parts) == 1 and REMOTE_TMP_ALLOWED_RE.fullmatch(parts[0]):
            return parts
        raise PermissionError(f'path outside allowed remote /tmp patterns: {path}')
    if kind == 'remote_var_tmp':
        if len(parts) == 1 and REMOTE_VAR_TMP_ALLOWED_RE.fullmatch(parts[0]):
            return parts
        raise PermissionError(f'path outside allowed remote /var/tmp patterns: {path}')
    if kind == 'remote_worktree_extra':
        if len(parts) == 1 and not parts[0].startswith('.'):
            return parts
        raise PermissionError(f'path outside remote worktrees extra root: {path}')
    if kind == 'remote_unit':
        if (
            len(parts) == 4
            and parts[0] == 'work'
            and parts[1] == 'data'
            and parts[2] == 'remote-units'
            and (
                _parse_remote_unit_entry(parts[3], is_dir=False)[0]
                or _parse_remote_unit_entry(parts[3], is_dir=True)[0]
            )
        ):
            return parts
        raise PermissionError(f'path outside allowed work/data/remote-units entries: {path}')
    raise PermissionError(f'unsupported secondary candidate kind: {kind!r}')


def _secondary_containment_error(path: Path, root: Path, kind: str) -> str:
    """Return '' when path is a non-symlink entry strictly inside the allowed secondary root."""
    try:
        real_root = Path(os.path.realpath(root))
    except OSError as error:
        return f'cannot resolve secondary root: {error}'
    try:
        parts = _secondary_relative_parts(path, root, kind)
    except PermissionError as error:
        return str(error)
    cur = real_root
    for index, part in enumerate(parts):
        cur = cur / part
        try:
            info = os.lstat(cur)
        except FileNotFoundError:
            return f'path disappeared: {cur}'
        except OSError as error:
            return f'cannot lstat {cur}: {error}'
        is_leaf = index == len(parts) - 1
        if stat.S_ISLNK(info.st_mode):
            return f'refusing symlink {"target" if is_leaf else "traversal"} at {cur}'
        if not is_leaf and not stat.S_ISDIR(info.st_mode):
            return f'non-directory ancestor {cur}'
    expected = real_root.joinpath(*parts)
    try:
        resolved = Path(os.path.realpath(path))
    except OSError as error:
        return f'cannot resolve {path}: {error}'
    if resolved != expected or not inside(resolved, real_root) or resolved == real_root:
        return f'path resolves outside secondary root: {path} -> {resolved}'
    return ''


def _open_secondary_candidate_fd(root_fd: int, root: Path, path: Path, kind: str):
    """Descriptor-bound open for a secondary-root candidate (O_NOFOLLOW, strict same-UID, NOGIT/lock checks)."""
    parts = _secondary_relative_parts(path, root, kind)
    parent_fd, ancestor_inodes = _open_rel_dir_fd(
        root_fd, parts[:-1], enum_leaf=False, collect_inodes=True,
    )
    if kind != 'legacy_build' or parts[0] != 'wip-run':
        ancestor_inodes = []
    child_name = parts[-1]
    target_fd = None
    lock_fds: list[int] = []
    me = os.getuid()
    try:
        info = os.lstat(child_name, dir_fd=parent_fd)
        if stat.S_ISLNK(info.st_mode):
            raise PermissionError(f'refusing symlink target: {child_name!r}')
        is_dir = stat.S_ISDIR(info.st_mode)
        if kind in ('remote_tmp', 'remote_var_tmp', 'remote_task_snapshot', 'remote_worktree_extra', 'work_data_scratch', 'work_data_build_cache') and not is_dir:
            raise PermissionError(f'refusing non-directory {kind}: {child_name!r}')
        if kind == 'remote_unit':
            if not (is_dir or stat.S_ISREG(info.st_mode)):
                raise PermissionError(f'refusing special remote_unit entry: {child_name!r}')
            if not _parse_remote_unit_entry(child_name, is_dir=is_dir)[0]:
                raise PermissionError(f'invalid remote_unit entry type for {child_name!r}')
        if info.st_uid != me:
            os.close(parent_fd)
            return None, child_name, None, None, ancestor_inodes, [], set(), {}, f'different_owner_uid:{info.st_uid}'
        if is_dir:
            target_fd = _open_dir_nofollow(parent_fd, child_name, context=kind)
            target_stat = os.fstat(target_fd)
            if target_stat.st_uid != me:
                os.close(target_fd)
                os.close(parent_fd)
                return None, child_name, None, None, ancestor_inodes, [], set(), {}, f'different_owner_uid:{target_stat.st_uid}'
            if kind in ('remote_task_snapshot', 'remote_worktree_extra'):
                try:
                    os.lstat('.git', dir_fd=target_fd)
                    os.close(target_fd)
                    os.close(parent_fd)
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, 'has_git_metadata'
                except FileNotFoundError:
                    pass
                except OSError as error:
                    os.close(target_fd)
                    os.close(parent_fd)
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, f'cannot_stat_git:{error}'
            if kind == 'remote_worktree_extra':
                snap_err = _check_cuteafd_snapshot_at(target_fd)
                if snap_err:
                    os.close(target_fd)
                    os.close(parent_fd)
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, snap_err
            if kind == 'work_data_build_cache':
                if not (_is_cargo_target_dir_name(child_name) and _has_cargo_target_marker_fd(target_fd, root_dev=target_stat.st_dev)):
                    os.close(target_fd)
                    os.close(parent_fd)
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, 'not_anchored_cargo_target'
            if kind == 'remote_unit':
                lfd, _, lreason = _acquire_flock_at(
                    target_fd, 'launch.lock', create_if_missing=False, label=f'{child_name}/launch.lock',
                )
                if lreason:
                    os.close(target_fd)
                    os.close(parent_fd)
                    norm_lr = lreason.replace('locked by active cpu-gate', 'locked_by_active_remote_launcher')
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, norm_lr
                if lfd is not None:
                    lock_fds.append(lfd)
        else:
            target_stat = info
        return parent_fd, child_name, target_fd, target_stat, ancestor_inodes, lock_fds, set(), {}, ''
    except BaseException:
        for lfd in lock_fds:
            os.close(lfd)
        if target_fd is not None:
            os.close(target_fd)
        os.close(parent_fd)
        raise


def _containment_error(path: Path, root: Path, *, allow_multihost_roots: bool = False) -> str:
    """Return '' when path is a non-symlink entry strictly inside allowed cache root subtrees."""
    try:
        real_root = Path(os.path.realpath(root))
    except OSError as error:
        return f'cannot resolve cache root: {error}'
    try:
        parts = _relative_candidate_parts(path, root, allow_multihost_roots=allow_multihost_roots)
    except PermissionError as error:
        return str(error)
    cur = real_root
    for index, part in enumerate(parts):
        cur = cur / part
        try:
            info = os.lstat(cur)
        except FileNotFoundError:
            return f'path disappeared: {cur}'
        except OSError as error:
            return f'cannot lstat {cur}: {error}'
        is_leaf = index == len(parts) - 1
        if stat.S_ISLNK(info.st_mode):
            return f'refusing symlink {"target" if is_leaf else "traversal"} at {cur}'
        if not is_leaf and not stat.S_ISDIR(info.st_mode):
            return f'non-directory ancestor {cur}'
    expected = real_root.joinpath(*parts)
    try:
        resolved = Path(os.path.realpath(path))
    except OSError as error:
        return f'cannot resolve {path}: {error}'
    if allow_multihost_roots:
        if resolved != expected or not inside(resolved, real_root) or resolved == real_root:
            return f'path resolves outside cache root: {path} -> {resolved}'
    else:
        real_top = real_root / parts[0]
        if resolved != expected or not inside(resolved, real_top) or resolved == real_top:
            return f'path resolves outside {parts[0]}/: {path} -> {resolved}'
    return ''


def _open_existing_lock_at(parent_fd: int, lock_name: str) -> int:
    """Open an existing lock file for LOCK_EX (O_RDWR for Linux NFS), falling back to O_RDONLY on EACCES/EROFS."""
    try:
        return os.open(lock_name, _LOCK_OPEN_FLAGS, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in (errno.EACCES, errno.EROFS):
            return os.open(lock_name, _LOCK_OPEN_RDONLY_FLAGS, dir_fd=parent_fd)
        raise


def _probe_flock_at(parent_fd: int, lock_name: str, held_inodes, *, label: str = '') -> str:
    """Non-creating probe: return a protection reason if lock_name in parent_fd is held or unsafe, else ''."""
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
            return f'locked by active cpu-gate ({shown})'
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return f'locked by active cpu-gate ({shown})'
        except OSError as error:
            return f'cannot probe lock file: {shown} ({error})'
        return ''
    finally:
        os.close(fd)


def _probe_tmp_run_locks_at(tmp_fd: int, held_inodes, *, prefix: str = 'tmp/') -> str:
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


def _probe_cpu_gate_locks_path(path: Path, kind: str, held_inodes) -> str:
    """Read-only probe of cpu-gate flock files protecting a nested cpu-gate scratch or whole build task."""
    if _is_cpu_gate_kind(kind):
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
            wc_reason = _probe_flock_at(
                task_fd, WIP_CARDS_LOCK, held_inodes, label=f'{path.name}/{WIP_CARDS_LOCK}',
            )
            if wc_reason:
                return wc_reason.replace('locked by active cpu-gate', 'locked by active wip-cards')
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


def _probe_cpu_gate_locks(candidate: Candidate, env: Environment) -> str:
    return _probe_cpu_gate_locks_path(candidate.path, candidate.kind, env.held_inodes)


def _is_wip_instance_lock_file(name: str) -> bool:
    return name.startswith('.cuteafd-') and name.endswith('.lock')


def _wip_instance_lock_names(builds_dir: Path, wip_instance: str) -> list[str]:
    """Return existing builds/.cuteafd-*-wip-<inst>.lock names (wip.sh:531) matching wip_instance."""
    if not _is_real_dir(builds_dir):
        return []
    suffix = f'-wip-{wip_instance}.lock' if wip_instance else '-wip.lock'
    found: list[str] = []
    try:
        names = sorted(os.listdir(builds_dir))
    except OSError:
        return []
    for name in names:
        if name.startswith('.cuteafd-') and name.endswith(suffix):
            found.append(name)
    return found


def _probe_wip_build_locks(
    builds_dir: Path | None,
    wip_root: Path | None,
    wip_instance: str,
    held_inodes: set[int],
    cutoff: float,
    *,
    slot_name: str = '',
    check_mtime: bool = True,
) -> str:
    """Read-only probe of wip.sh:531-534 flock files (.build.lock, slot-owners/*.lock, and builds/.cuteafd-*-wip-*.lock)."""
    if wip_root is not None and _is_real_dir(wip_root):
        try:
            wip_fd = os.open(wip_root, _PATH_DIR_OPEN_FLAGS)
        except OSError:
            wip_fd = None
        if wip_fd is not None:
            try:
                reason = _probe_flock_at(
                    wip_fd, WIP_BUILD_LOCK, held_inodes, label=f'{wip_root.name}/{WIP_BUILD_LOCK}',
                )
                if reason:
                    return reason.replace('locked by active cpu-gate', 'locked by active wip build')
                if check_mtime:
                    try:
                        lst = os.lstat(WIP_BUILD_LOCK, dir_fd=wip_fd)
                        if stat.S_ISREG(lst.st_mode) and lst.st_mtime >= cutoff:
                            return f'wip_build_lock_within_grace_window ({wip_root.name}/{WIP_BUILD_LOCK})'
                    except OSError:
                        pass
                try:
                    so_fd = os.open('slot-owners', _DIR_OPEN_FLAGS, dir_fd=wip_fd)
                except OSError:
                    so_fd = None
                if so_fd is not None:
                    try:
                        so_names = (
                            [f'{slot_name}.lock'] if slot_name
                            else sorted(n for n in os.listdir(so_fd) if n.endswith('.lock'))
                        )
                        for sname in so_names:
                            s_reason = _probe_flock_at(
                                so_fd, sname, held_inodes, label=f'{wip_root.name}/slot-owners/{sname}',
                            )
                            if s_reason:
                                return s_reason.replace('locked by active cpu-gate', 'locked by active wip build')
                    except OSError:
                        pass
                    finally:
                        os.close(so_fd)
            finally:
                os.close(wip_fd)

    if builds_dir is not None and _is_real_dir(builds_dir) and wip_instance:
        lock_names = _wip_instance_lock_names(builds_dir, wip_instance)
        if lock_names:
            try:
                b_fd = os.open(builds_dir, _PATH_DIR_OPEN_FLAGS)
            except OSError:
                b_fd = None
            if b_fd is not None:
                try:
                    for lname in lock_names:
                        reason = _probe_flock_at(b_fd, lname, held_inodes, label=f'builds/{lname}')
                        if reason:
                            return reason.replace('locked by active cpu-gate', 'locked by active wip build')
                        if check_mtime:
                            try:
                                lst = os.lstat(lname, dir_fd=b_fd)
                                if stat.S_ISREG(lst.st_mode) and lst.st_mtime >= cutoff:
                                    return f'wip_instance_lock_within_grace_window (builds/{lname})'
                            except OSError:
                                pass
                finally:
                    os.close(b_fd)
    return ''


def _open_dir_nofollow(
    parent_fd: int,
    name: str,
    *,
    context: str,
    flags: int = _DIR_OPEN_FLAGS,
    noatime: bool = False,
) -> int:
    open_flags = flags | (_O_NOATIME if (noatime and _O_NOATIME) else 0)
    try:
        return os.open(name, open_flags, dir_fd=parent_fd)
    except OSError as error:
        if noatime and _O_NOATIME and error.errno == errno.EPERM:
            try:
                return os.open(name, flags, dir_fd=parent_fd)
            except OSError as retry_err:
                error = retry_err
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


def _open_dir_for_remove(
    parent_fd: int,
    name: str,
    me: int,
    *,
    context: str,
    expected_dev: int | None = None,
) -> int:
    try:
        return _open_dir_nofollow(parent_fd, name, context=context)
    except PermissionError as open_err:
        if open_err.errno != errno.EACCES or not _O_PATH:
            raise
        path_fd = _open_dir_nofollow(parent_fd, name, context=context, flags=_PATH_DIR_OPEN_FLAGS)
        try:
            info = os.fstat(path_fd)
            if expected_dev is not None and info.st_dev != expected_dev:
                raise PermissionError(
                    f'refusing to cross filesystem mount during permission repair at {name!r} '
                    f'(dev {info.st_dev} != {expected_dev})'
                )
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


def _open_rel_dir_fd(base_fd: int, parts, *, enum_leaf: bool = False, collect_inodes: bool = False):
    cur_fd = os.dup(base_fd)
    inodes = []
    try:
        last = len(parts) - 1
        for index, part in enumerate(parts):
            if part in ('', '.', '..') or '/' in part:
                raise PermissionError(f'invalid path component: {part!r}')
            flags = _DIR_OPEN_FLAGS if (enum_leaf and index == last) else _PATH_DIR_OPEN_FLAGS
            next_fd = _open_dir_nofollow(cur_fd, part, context='traversal', flags=flags)
            os.close(cur_fd)
            cur_fd = next_fd
            if collect_inodes and index >= 1:
                info = os.fstat(cur_fd)
                inodes.append((info.st_dev, info.st_ino))
        return (cur_fd, inodes) if collect_inodes else cur_fd
    except BaseException:
        os.close(cur_fd)
        raise


def _clear_dir_fd(dir_fd: int, me: int, *, expected_dev: int | None = None) -> None:
    """Recursively empty dir_fd using only descriptor-relative O_NOFOLLOW ops without crossing st_dev (N1, G15).

    Restores ``S_IRWXU`` (including ``S_IWUSR | S_IXUSR``) ONLY on read-only directories owned by
    ``me`` (never following symlinks), while failing closed on any ``st_uid != me`` directory or file.
    """
    info = os.fstat(dir_fd)
    dev = info.st_dev if expected_dev is None else expected_dev
    if info.st_dev != dev:
        raise PermissionError(f'refusing to cross filesystem mount during removal (dev {info.st_dev} != {dev})')
    if info.st_uid != me:
        raise PermissionError(f'refusing to clear directory owned by uid {info.st_uid} (expected {me})')
    if (stat.S_IMODE(info.st_mode) & stat.S_IRWXU) != stat.S_IRWXU:
        os.fchmod(dir_fd, stat.S_IMODE(info.st_mode) | stat.S_IRWXU)
    names = os.listdir(dir_fd)
    deferred_locks = [n for n in (CPU_GATE_TASK_LOCK, WIP_BUILD_LOCK) if n in names]
    if deferred_locks:
        names = [name for name in names if name not in deferred_locks] + deferred_locks
    for name in names:
        child_info = os.lstat(name, dir_fd=dir_fd)
        if child_info.st_dev != dev:
            raise PermissionError(f'refusing to cross filesystem mount at {name!r} (dev {child_info.st_dev} != {dev})')
        if child_info.st_uid != me:
            raise PermissionError(
                f'refusing to remove entry owned by uid {child_info.st_uid} (expected {me}): {name!r}'
            )
        if stat.S_ISDIR(child_info.st_mode):
            child_fd = _open_dir_for_remove(dir_fd, name, me, context='traversal', expected_dev=dev)
            try:
                child_stat = os.fstat(child_fd)
                if child_stat.st_dev != dev:
                    raise PermissionError(
                        f'refusing to cross filesystem mount at {name!r} (dev {child_stat.st_dev} != {dev})'
                    )
                if child_stat.st_uid != me:
                    raise PermissionError(
                        f'refusing to remove directory owned by uid {child_stat.st_uid} (expected {me}): {name!r}'
                    )
                if not _same_inode(child_stat, child_info):
                    raise PermissionError(f'directory replaced during open: {name!r}')
                _clear_dir_fd(child_fd, me, expected_dev=dev)
                cur_child = os.lstat(name, dir_fd=dir_fd)
                if not stat.S_ISDIR(cur_child.st_mode) or not _same_inode(cur_child, child_stat):
                    raise PermissionError(f'directory replaced during removal: {name!r}')
                os.rmdir(name, dir_fd=dir_fd)
            finally:
                os.close(child_fd)
        else:
            os.unlink(name, dir_fd=dir_fd)


_DEFAULT_CLEAR_DIR_FD = _clear_dir_fd


def _is_cargo_home_store(bc_name: str) -> bool:
    return bc_name == 'cargo-home' or bc_name.startswith('cargo-home-')


def _is_preserved_cargo_arch_dir(name: str, sub_names: list[str] | tuple[str, ...]) -> bool:
    """Return True when a direct non-symlink subdir of cargo-home* is an <arch>/ dir that must stay in place."""
    if name in CARGO_HOME_ARCH_DIRS:
        return True
    if name in CARGO_HOME_CONTENT_DIRS or name == 'bin':
        return False
    sub_set = set(sub_names)
    return bool(sub_set & set(CARGO_PACKAGE_CACHE_LOCKS)) or bool(sub_set & CARGO_HOME_CONTENT_DIRS)


def _store_has_clearable_entries(bc_fd: int, bc_name: str, *, expected_dev: int) -> bool:
    """Return True if a build-cache store has any clearable entries (ignoring preserved Cargo locks/arch dirs and .gc-trash-*)."""
    names = [n for n in os.listdir(bc_fd) if not n.startswith(GC_TRASH_PREFIX)]
    if not names:
        return False
    if not _is_cargo_home_store(bc_name):
        return True
    for name in names:
        if name in CARGO_PACKAGE_CACHE_LOCKS:
            continue
        try:
            child_st = os.lstat(name, dir_fd=bc_fd)
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(child_st.st_mode):
            return True
        if child_st.st_dev != expected_dev:
            return True
        try:
            sub_fd = _open_dir_nofollow(bc_fd, name, context='cargo_home_subdir', noatime=True)
        except FileNotFoundError:
            continue
        except OSError:
            return True
        try:
            sub_stat = os.fstat(sub_fd)
            if sub_stat.st_dev != expected_dev:
                return True
            sub_names = os.listdir(sub_fd)
            if not _is_preserved_cargo_arch_dir(name, sub_names):
                return True
            for sub_child in sub_names:
                if sub_child not in CARGO_PACKAGE_CACHE_LOCKS and not sub_child.startswith(GC_TRASH_PREFIX):
                    return True
        finally:
            os.close(sub_fd)
    return False


def _acquire_cargo_package_cache_locks(
    bc_fd: int,
    bc_name: str,
    *,
    expected_dev: int | None = None,
    hold: bool = True,
) -> tuple[list[int], set[int], str]:
    """Non-blocking LOCK_EX probe/acquire on Cargo .package-cache lock files in a cargo-home* store.

    Checks both top-level ``<store>/.package-cache*`` and direct non-symlink subdirectories
    (e.g. ``<store>/x86_64/.package-cache``, ``<store>/aarch64/.package-cache``) using
    descriptor-relative O_NOFOLLOW operations without disturbing directory atime.

    Returns ``(lock_fds, locked_inodes, reason)``. When ``reason`` is non-empty, all acquired
    descriptors have already been closed and the caller must keep the store untouched.
    """
    if not _is_cargo_home_store(bc_name):
        return [], set(), ''

    try:
        bc_stat = os.fstat(bc_fd)
    except OSError as error:
        return [], set(), f'unreadable: {bc_name} ({error})'
    dev = bc_stat.st_dev if expected_dev is None else expected_dev
    if bc_stat.st_dev != dev:
        return [], set(), f'crosses_filesystem_mount:{bc_name}'

    lock_fds: list[int] = []
    locked_inodes: set[int] = set()

    def _close_all() -> None:
        while lock_fds:
            lfd = lock_fds.pop()
            try:
                os.close(lfd)
            except OSError:
                pass
        locked_inodes.clear()

    def _try_lock_file(parent_fd: int, lock_name: str, rel_label: str) -> str:
        try:
            fd = _open_existing_lock_at(parent_fd, lock_name)
        except FileNotFoundError:
            return ''
        except OSError as error:
            if error.errno == errno.ELOOP:
                return f'refusing symlink lock file: {rel_label}'
            if error.errno == errno.EISDIR:
                return f'non-regular lock file: {rel_label}'
            return f'unreadable lock file: {rel_label} ({error})'
        kept_fd = False
        try:
            info = os.fstat(fd)
            if info.st_dev != dev:
                return f'crosses_filesystem_mount:{rel_label}'
            if not stat.S_ISREG(info.st_mode):
                return f'non-regular lock file: {rel_label}'
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return f'cargo_package_cache_locked:{rel_label}'
            except OSError as error:
                if error.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    return f'cargo_package_cache_locked:{rel_label}'
                return f'cannot lock file: {rel_label} ({error})'
            if hold:
                lock_fds.append(fd)
                locked_inodes.add(info.st_ino)
                kept_fd = True
            return ''
        finally:
            if not kept_fd:
                os.close(fd)

    try:
        # 1. Top-level <store>/.package-cache*
        for lock_name in CARGO_PACKAGE_CACHE_LOCKS:
            reason = _try_lock_file(bc_fd, lock_name, f'{bc_name}/{lock_name}')
            if reason:
                _close_all()
                return [], set(), reason

        # 2. Direct non-symlink subdirectories <store>/<arch>/.package-cache*
        try:
            names = sorted(os.listdir(bc_fd))
        except OSError as error:
            _close_all()
            return [], set(), f'unreadable: {bc_name} ({error})'

        for child in names:
            if child in CARGO_PACKAGE_CACHE_LOCKS or child.startswith(GC_TRASH_PREFIX):
                continue
            try:
                child_st = os.lstat(child, dir_fd=bc_fd)
            except FileNotFoundError:
                continue
            except OSError as error:
                _close_all()
                return [], set(), f'unreadable: {bc_name}/{child} ({error})'
            if stat.S_ISLNK(child_st.st_mode) and child in CARGO_HOME_ARCH_DIRS:
                _close_all()
                return [], set(), f'refusing symlink cargo_home_subdir at {bc_name}/{child}'
            if not stat.S_ISDIR(child_st.st_mode):
                continue
            if child_st.st_dev != dev:
                _close_all()
                return [], set(), f'crosses_filesystem_mount:{bc_name}/{child}'
            try:
                sub_fd = _open_dir_nofollow(bc_fd, child, context='cargo_home_subdir', noatime=True)
            except FileNotFoundError:
                continue
            except PermissionError as error:
                _close_all()
                if str(error).startswith('refusing symlink'):
                    return [], set(), str(error)
                return [], set(), f'unreadable: {bc_name}/{child} ({error})'
            except OSError as error:
                _close_all()
                return [], set(), f'unreadable: {bc_name}/{child} ({error})'
            try:
                sub_stat = os.fstat(sub_fd)
                if sub_stat.st_dev != dev:
                    _close_all()
                    return [], set(), f'crosses_filesystem_mount:{bc_name}/{child}'
                for lock_name in CARGO_PACKAGE_CACHE_LOCKS:
                    reason = _try_lock_file(sub_fd, lock_name, f'{bc_name}/{child}/{lock_name}')
                    if reason:
                        _close_all()
                        return [], set(), reason
            finally:
                os.close(sub_fd)

        return lock_fds, locked_inodes, ''
    except BaseException:
        _close_all()
        raise


def _create_gc_trash_dir(
    parent_fd: int,
    label: str,
    *,
    me: int,
    expected_dev: int,
) -> tuple[str, int, os.stat_result]:
    """Create a private mode-0700 .gc-trash-* directory inside parent_fd using O_NOFOLLOW."""
    safe_label = re.sub(r'[^A-Za-z0-9._-]+', '_', label).strip('._-') or 'store'
    pid = os.getpid()
    for _ in range(64):
        trash_name = f'{GC_TRASH_PREFIX}{safe_label}-{pid}-{os.urandom(6).hex()}'
        try:
            os.mkdir(trash_name, 0o700, dir_fd=parent_fd)
        except FileExistsError:
            continue
        trash_fd = _open_dir_nofollow(parent_fd, trash_name, context='gc_trash')
        try:
            trash_stat = os.fstat(trash_fd)
            if trash_stat.st_dev != expected_dev:
                raise PermissionError(
                    f'refusing to cross filesystem mount creating trash dir {trash_name!r} '
                    f'(dev {trash_stat.st_dev} != {expected_dev})'
                )
            if trash_stat.st_uid != me:
                raise PermissionError(f'unexpected owner uid {trash_stat.st_uid} on trash dir {trash_name!r}')
        except BaseException:
            os.close(trash_fd)
            raise
        return trash_name, trash_fd, trash_stat
    raise OSError(errno.EEXIST, f'unable to allocate unique {GC_TRASH_PREFIX}* directory')


def _clear_build_cache_dir_atomic(
    root_fd: int,
    root_stat: os.stat_result,
    store_fd: int,
    store_stat: os.stat_result,
    store_name: str,
    me: int,
    *,
    release_locks: list[int] | None = None,
) -> None:
    """Atomically move clearable children of store_fd into a same-FS .gc-trash-* dir, then delete the trash dir.

    Preserves the store root directory inode intact so mounts/handles stay valid and any newly
    starting build immediately observes a clean store instead of a half-deleted tree.
    For ``cargo-home*`` stores:
    - Never renames/moves or unlinks ``.package-cache`` / ``.package-cache-mutate`` lock files
      (preserving their exact inodes so concurrent Cargo processes can never split locks).
    - Never moves direct non-symlink ``<arch>/`` subdirectories (e.g. ``x86_64/``, ``aarch64/``,
      or any direct subdir containing ``.package-cache*`` or ``registry``/``git``); instead opens
      each via ``O_NOFOLLOW`` and atomically renames aside only its other children while holding
      the ``.package-cache*`` flocks.
    If moving into a sibling ``cache_root/.gc-trash-*`` hits ``EXDEV`` (e.g. same-device bind
    mount), falls back cleanly to an in-store ``.gc-trash-*`` inside ``store_fd`` (and for a
    bind-mounted ``<arch>/`` subdir, an in-subdir ``.gc-trash-*``) so clearing completes cleanly.
    Held Cargo ``.package-cache`` flock fds (``release_locks``) remain held until all renames
    have completed, then are closed before detached trash directories are unlinked.
    """
    dev = store_stat.st_dev
    is_cargo = _is_cargo_home_store(store_name)
    if store_stat.st_uid == me and (stat.S_IMODE(store_stat.st_mode) & stat.S_IRWXU) != stat.S_IRWXU:
        os.fchmod(store_fd, stat.S_IMODE(store_stat.st_mode) | stat.S_IRWXU)

    def _release_held_locks() -> None:
        if not release_locks:
            return
        while release_locks:
            lfd = release_locks.pop()
            try:
                os.close(lfd)
            except OSError:
                pass

    names = sorted(os.listdir(store_fd))
    if not names:
        _release_held_locks()
        return

    # Prefer a sibling .gc-trash-* under cache_root so the store becomes clean at once.
    # If the store is its own mountpoint (different st_dev) or hits EXDEV on a same-device
    # bind mount, stage inside store_fd (and for a bind-mounted <arch>/ subdir, inside <arch>/).
    use_instore = (root_stat.st_dev != dev)
    sibling_trash: tuple[str, int, os.stat_result] | None = None
    instore_trash: tuple[str, int, os.stat_result] | None = None
    # Each entry: (parent_fd, trash_name, trash_fd, trash_stat, owns_parent_fd)
    trash_entries: list[tuple[int, str, int, os.stat_result, bool]] = []
    trash_sub_fds: dict[tuple[int, str], int] = {}

    def _ensure_active_trash() -> int:
        nonlocal sibling_trash, instore_trash
        if not use_instore:
            if sibling_trash is None:
                tname, tfd, tstat = _create_gc_trash_dir(
                    root_fd, store_name, me=me, expected_dev=dev,
                )
                sibling_trash = (tname, tfd, tstat)
                trash_entries.append((root_fd, tname, tfd, tstat, False))
            return sibling_trash[1]
        if instore_trash is None:
            tname, tfd, tstat = _create_gc_trash_dir(
                store_fd, store_name, me=me, expected_dev=dev,
            )
            instore_trash = (tname, tfd, tstat)
            trash_entries.append((store_fd, tname, tfd, tstat, False))
        return instore_trash[1]

    def _ensure_trash_subdir(base_trash_fd: int, sub_name: str) -> int:
        key = (base_trash_fd, sub_name)
        existing = trash_sub_fds.get(key)
        if existing is not None:
            return existing
        try:
            os.mkdir(sub_name, 0o700, dir_fd=base_trash_fd)
        except FileExistsError:
            pass
        sfd = _open_dir_nofollow(base_trash_fd, sub_name, context='gc_trash_subdir')
        try:
            sstat = os.fstat(sfd)
            if sstat.st_dev != dev:
                raise PermissionError(
                    f'refusing to cross filesystem mount creating trash subdir {sub_name!r} '
                    f'(dev {sstat.st_dev} != {dev})'
                )
        except BaseException:
            os.close(sfd)
            raise
        trash_sub_fds[key] = sfd
        return sfd

    def _move_entry(
        src_fd: int,
        entry_name: str,
        *,
        sub_name: str | None = None,
        sub_trash_holder: list[int | None] | None = None,
    ) -> None:
        nonlocal use_instore
        try:
            child_info = os.lstat(entry_name, dir_fd=src_fd)
        except FileNotFoundError:
            return
        if child_info.st_dev != dev:
            label = f'{sub_name}/{entry_name}' if sub_name else entry_name
            raise PermissionError(
                f'refusing to cross filesystem mount at {label!r} (dev {child_info.st_dev} != {dev})'
            )

        if sub_name is None:
            dst_fd = _ensure_active_trash()
            try:
                os.rename(entry_name, entry_name, src_dir_fd=src_fd, dst_dir_fd=dst_fd)
                return
            except FileNotFoundError:
                return
            except OSError as error:
                if error.errno != errno.EXDEV or use_instore:
                    raise
            use_instore = True
            dst_fd = _ensure_active_trash()
            try:
                os.rename(entry_name, entry_name, src_dir_fd=src_fd, dst_dir_fd=dst_fd)
            except FileNotFoundError:
                return
            return

        if sub_trash_holder is not None and sub_trash_holder[0] is not None:
            try:
                os.rename(entry_name, entry_name, src_dir_fd=src_fd, dst_dir_fd=sub_trash_holder[0])
            except FileNotFoundError:
                return
            return

        dst_fd = _ensure_trash_subdir(_ensure_active_trash(), sub_name)
        try:
            os.rename(entry_name, entry_name, src_dir_fd=src_fd, dst_dir_fd=dst_fd)
            return
        except FileNotFoundError:
            return
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            if not use_instore:
                use_instore = True
                dst_fd = _ensure_trash_subdir(_ensure_active_trash(), sub_name)
                try:
                    os.rename(entry_name, entry_name, src_dir_fd=src_fd, dst_dir_fd=dst_fd)
                    return
                except FileNotFoundError:
                    return
                except OSError as error2:
                    if error2.errno != errno.EXDEV:
                        raise
            dup_sub_fd = os.dup(src_fd)
            try:
                tname, tfd, tstat = _create_gc_trash_dir(
                    dup_sub_fd, f'{store_name}-{sub_name}', me=me, expected_dev=dev,
                )
            except BaseException:
                os.close(dup_sub_fd)
                raise
            trash_entries.append((dup_sub_fd, tname, tfd, tstat, True))
            if sub_trash_holder is not None:
                sub_trash_holder[0] = tfd
            try:
                os.rename(entry_name, entry_name, src_dir_fd=src_fd, dst_dir_fd=tfd)
            except FileNotFoundError:
                return

    rename_err: OSError | None = None
    cleanup_err: OSError | None = None
    try:
        try:
            for name in names:
                if name.startswith(GC_TRASH_PREFIX):
                    continue
                if is_cargo and name in CARGO_PACKAGE_CACHE_LOCKS:
                    # Keep top-level Cargo .package-cache* lock inodes intact in place.
                    continue
                try:
                    child_info = os.lstat(name, dir_fd=store_fd)
                except FileNotFoundError:
                    continue
                if child_info.st_dev != dev:
                    rename_err = PermissionError(
                        f'refusing to cross filesystem mount at {name!r} (dev {child_info.st_dev} != {dev})'
                    )
                    break

                if is_cargo and stat.S_ISDIR(child_info.st_mode):
                    try:
                        sub_fd = _open_dir_nofollow(store_fd, name, context='cargo_home_subdir', noatime=True)
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        rename_err = error
                        break
                    preserved_arch = False
                    try:
                        sub_stat = os.fstat(sub_fd)
                        if sub_stat.st_dev != dev:
                            rename_err = PermissionError(
                                f'refusing to cross filesystem mount at {name!r} (dev {sub_stat.st_dev} != {dev})'
                            )
                            break
                        sub_names = sorted(os.listdir(sub_fd))
                        preserved_arch = _is_preserved_cargo_arch_dir(name, sub_names)
                        if preserved_arch:
                            movable_sub = [
                                c for c in sub_names
                                if c not in CARGO_PACKAGE_CACHE_LOCKS and not c.startswith(GC_TRASH_PREFIX)
                            ]
                            if movable_sub:
                                if (
                                    sub_stat.st_uid == me
                                    and (stat.S_IMODE(sub_stat.st_mode) & stat.S_IRWXU) != stat.S_IRWXU
                                ):
                                    os.fchmod(sub_fd, stat.S_IMODE(sub_stat.st_mode) | stat.S_IRWXU)
                                sub_trash_holder: list[int | None] = [None]
                                for sub_child in movable_sub:
                                    try:
                                        _move_entry(
                                            sub_fd,
                                            sub_child,
                                            sub_name=name,
                                            sub_trash_holder=sub_trash_holder,
                                        )
                                    except OSError as error:
                                        rename_err = error
                                        break
                    finally:
                        os.close(sub_fd)
                    if rename_err is not None:
                        break
                    if preserved_arch:
                        continue

                try:
                    _move_entry(store_fd, name)
                except OSError as error:
                    rename_err = error
                    break
        finally:
            for sfd in trash_sub_fds.values():
                try:
                    os.close(sfd)
                except OSError:
                    pass
            trash_sub_fds.clear()
            # All renames are complete (or aborted); release Cargo flocks before
            # running recursive deletion on detached trash directories.
            _release_held_locks()

        # Drain and remove every created .gc-trash-* directory (innermost first), even if
        # rename_err aborted partway or a sibling trash dir went unused after EXDEV fallback.
        # Refresh directory offset snapshot first: on Linux 6.6+ tmpfs (simple_offset),
        # entries moved into an already-open empty dir_fd stay hidden from getdents64 until lseek(0).
        while trash_entries:
            t_parent_fd, t_name, t_fd, t_stat, owns_parent_fd = trash_entries.pop()
            try:
                os.lseek(t_fd, 0, os.SEEK_SET)
                if os.listdir(t_fd):
                    os.lseek(t_fd, 0, os.SEEK_SET)
                    if _clear_dir_fd is _DEFAULT_CLEAR_DIR_FD:
                        _clear_dir_fd(t_fd, me, expected_dev=dev)
                    else:
                        _clear_dir_fd(t_fd, me)
                cur_trash = os.lstat(t_name, dir_fd=t_parent_fd)
                if not stat.S_ISDIR(cur_trash.st_mode) or not _same_inode(cur_trash, t_stat):
                    raise PermissionError(f'trash directory replaced during removal: {t_name!r}')
                os.rmdir(t_name, dir_fd=t_parent_fd)
            except OSError as error:
                if cleanup_err is None:
                    cleanup_err = error
            finally:
                try:
                    os.close(t_fd)
                except OSError:
                    pass
                if owns_parent_fd:
                    try:
                        os.close(t_parent_fd)
                    except OSError:
                        pass
    finally:
        for sfd in trash_sub_fds.values():
            try:
                os.close(sfd)
            except OSError:
                pass
        trash_sub_fds.clear()
        _release_held_locks()
        while trash_entries:
            t_parent_fd, _t_name, t_fd, _t_stat, owns_parent_fd = trash_entries.pop()
            try:
                os.close(t_fd)
            except OSError:
                pass
            if owns_parent_fd:
                try:
                    os.close(t_parent_fd)
                except OSError:
                    pass

    if rename_err is not None:
        raise rename_err
    if cleanup_err is not None:
        raise cleanup_err


def _iter_gc_trash_parents(root_fd: int, real_root: Path):
    """Yield (parent_fd, parent_path, parent_stat, parent_rel) for cache_root and build-cache store dirs.

    Uses O_NOFOLLOW + O_NOATIME so inspecting for crash-leftover .gc-trash-* dirs never follows
    symlinks or disturbs directory atime. Caller must NOT close yielded fds (closed here).
    """
    yield root_fd, real_root, os.fstat(root_fd), ''
    for bc_name in BUILD_CACHE_DIR_NAMES:
        try:
            bc_fd = _open_dir_nofollow(root_fd, bc_name, context='build_cache', noatime=True)
        except OSError:
            continue
        try:
            bc_stat = os.fstat(bc_fd)
            bc_path = real_root / bc_name
            yield bc_fd, bc_path, bc_stat, bc_name
            if _is_cargo_home_store(bc_name):
                try:
                    sub_entries = sorted(os.listdir(bc_fd))
                except OSError:
                    sub_entries = []
                for sub in sub_entries:
                    if (
                        sub in CARGO_PACKAGE_CACHE_LOCKS
                        or sub.startswith(GC_TRASH_PREFIX)
                        or sub in CARGO_HOME_CONTENT_DIRS
                        or sub == 'bin'
                    ):
                        continue
                    try:
                        st_sub = os.lstat(sub, dir_fd=bc_fd)
                    except OSError:
                        continue
                    if not stat.S_ISDIR(st_sub.st_mode):
                        continue
                    try:
                        sub_fd = _open_dir_nofollow(bc_fd, sub, context='cargo_home_subdir', noatime=True)
                    except OSError:
                        continue
                    try:
                        sub_stat = os.fstat(sub_fd)
                        yield sub_fd, bc_path / sub, sub_stat, f'{bc_name}/{sub}'
                    finally:
                        os.close(sub_fd)
        finally:
            os.close(bc_fd)


def _plan_orphaned_gc_trash(
    cache_root: Path,
    *,
    now: float,
    trash_cutoff: float,
    cleanup_class: str,
    surviving_mounts: list[tuple[Path, str]],
    busy_paths: dict[Path, set[int]],
    ignore_busy_pids: set[int] | None,
    held_inodes: set[int],
    unknown_partial_procs: list[dict] | None = None,
    active_refs: list[dict] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Read-only plan for crash-leftover .gc-trash-* directories under cache_root and build-cache stores."""
    reclaimable: list[dict] = []
    kept: list[dict] = []
    if not cache_root.is_dir():
        return reclaimable, kept
    real_root = real(cache_root)
    broad_roots = _broad_mount_roots(real_root)
    filtered_mounts = _filter_mounts_for_cache_root(surviving_mounts, real_root)
    me = os.geteuid()
    partial_reason = ''
    if unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:4])
        partial_reason = f'unreadable_user_procs_fail_closed:{sample}'

    try:
        open_flags = _ROOT_OPEN_FLAGS | (_O_NOATIME if _O_NOATIME else 0)
        try:
            root_fd = os.open(real_root, open_flags)
        except OSError as error:
            if _O_NOATIME and error.errno == errno.EPERM:
                root_fd = os.open(real_root, _ROOT_OPEN_FLAGS)
            else:
                raise
    except OSError:
        return reclaimable, kept

    try:
        for parent_fd, parent_path, parent_stat, parent_rel in _iter_gc_trash_parents(root_fd, real_root):
            try:
                trash_names = sorted(n for n in os.listdir(parent_fd) if n.startswith(GC_TRASH_PREFIX))
            except OSError:
                continue
            for name in trash_names:
                trash_rel = f'{parent_rel}/{name}' if parent_rel else name
                trash_path = parent_path / name
                try:
                    lstat_info = os.lstat(name, dir_fd=parent_fd)
                except FileNotFoundError:
                    continue
                except OSError as error:
                    kept.append({
                        'kind': 'gc_trash',
                        'cleanup_class': cleanup_class,
                        'target': str(trash_path),
                        'rel': trash_rel,
                        'bytes': 0,
                        'age_hours': 0.0,
                        'reasons': [f'unreadable: {trash_rel} ({error})'],
                        'meta': {'parent_rel': parent_rel},
                    })
                    continue

                reasons: list[str] = []
                if partial_reason:
                    reasons.append(partial_reason)
                if stat.S_ISLNK(lstat_info.st_mode):
                    reasons.append(f'refusing symlink gc_trash at {trash_rel}')
                elif not stat.S_ISDIR(lstat_info.st_mode):
                    reasons.append(f'non_directory_gc_trash:{trash_rel}')
                else:
                    if lstat_info.st_dev != parent_stat.st_dev:
                        reasons.append(f'crosses_filesystem_mount:{trash_rel}')
                    if lstat_info.st_uid != me:
                        reasons.append(f'different_owner_uid:{lstat_info.st_uid}')
                mnt_r = _mount_protection_reason(trash_path, filtered_mounts, broad_roots=broad_roots)
                if mnt_r:
                    reasons.append(mnt_r)
                if active_refs:
                    reasons.extend(_active_ref_reasons(
                        active_refs, full_path=str(trash_path), ignore_pids=ignore_busy_pids,
                    ))
                bpath = _find_busy_path(trash_path, busy_paths, ignore_pids=ignore_busy_pids)
                if bpath is not None:
                    reasons.append(f'in_use_by_process:{bpath}')

                newest = lstat_info.st_mtime
                allocated = 0
                ino_dict = {'dev': lstat_info.st_dev, 'ino': lstat_info.st_ino}
                if not reasons:
                    try:
                        trash_fd = _open_dir_nofollow(parent_fd, name, context='gc_trash', noatime=True)
                    except FileNotFoundError:
                        continue
                    except OSError as error:
                        reasons.append(f'unreadable: {trash_rel} ({error})')
                    else:
                        try:
                            trash_stat = os.fstat(trash_fd)
                            ino_dict = {'dev': trash_stat.st_dev, 'ino': trash_stat.st_ino}
                            if trash_stat.st_dev != parent_stat.st_dev:
                                reasons.append(f'crosses_filesystem_mount:{trash_rel}')
                            elif trash_stat.st_uid != me:
                                reasons.append(f'different_owner_uid:{trash_stat.st_uid}')
                            elif not _same_inode(trash_stat, lstat_info):
                                reasons.append(f'entry_replaced_during_scan:{trash_rel}')
                            else:
                                cand = Candidate(trash_path, 'gc_trash')
                                scan_fd(
                                    cand, trash_cutoff,
                                    target_fd=trash_fd, target_stat=trash_stat,
                                    stop_early=True, use_atime=False,
                                    include_dir_mtime=True,
                                )
                                newest, allocated = cand.newest, cand.allocated
                                if cand.reason:
                                    reasons.append(cand.reason)
                                elif cand.newest >= trash_cutoff:
                                    reasons.append('within_gc_trash_grace_window')
                                if cand.inodes & held_inodes:
                                    reasons.append('holds_locked_file')
                        finally:
                            os.close(trash_fd)

                item = {
                    'kind': 'gc_trash',
                    'cleanup_class': cleanup_class,
                    'target': str(trash_path),
                    'rel': trash_rel,
                    'bytes': allocated,
                    'age_hours': round(max(0.0, (now - newest) / 3600.0), 2) if newest > 0 else 0.0,
                    'inode': ino_dict,
                    'meta': {'parent_rel': parent_rel},
                }
                if reasons:
                    item['reasons'] = reasons
                    kept.append(item)
                else:
                    item['reason'] = 'aged_orphaned_gc_trash'
                    reclaimable.append(item)
    finally:
        os.close(root_fd)
    return reclaimable, kept


def _remove_opened_entry(
    parent_fd: int,
    name: str,
    target_fd: int | None,
    target_stat: os.stat_result,
    *,
    allow_symlink: bool = False,
) -> None:
    """Delete an already-opened/verified entry, confirming inode and owner identity before final unlink/rmdir."""
    me = os.getuid()
    if target_fd is not None:
        if target_stat.st_uid != me:
            raise PermissionError(
                f'refusing to remove directory owned by uid {target_stat.st_uid} (expected {me}): {name!r}'
            )
        if _clear_dir_fd is _DEFAULT_CLEAR_DIR_FD:
            _clear_dir_fd(target_fd, me, expected_dev=target_stat.st_dev)
        else:
            _clear_dir_fd(target_fd, me)
        cur_entry = os.lstat(name, dir_fd=parent_fd)
        if not stat.S_ISDIR(cur_entry.st_mode) or not _same_inode(cur_entry, target_stat):
            raise PermissionError(f'entry replaced during removal: {name!r}')
        if cur_entry.st_uid != me:
            raise PermissionError(
                f'refusing to remove directory owned by uid {cur_entry.st_uid} (expected {me}): {name!r}'
            )
        try:
            os.rmdir(name, dir_fd=parent_fd)
        except OSError as error:
            if error.errno in (errno.ENOTEMPTY, errno.EEXIST):
                for lock_marker in (CPU_GATE_TASK_LOCK, WIP_BUILD_LOCK):
                    try:
                        os.lstat(lock_marker, dir_fd=target_fd)
                    except OSError:
                        continue
                    raise _ReusedDuringDelete(f'reused by active build/cpu-gate ({lock_marker}) during deletion') from error
            raise
        return
    cur_entry = os.lstat(name, dir_fd=parent_fd)
    if stat.S_ISLNK(cur_entry.st_mode) and not allow_symlink:
        raise PermissionError(f'refusing symlink target: {name!r}')
    if stat.S_ISDIR(cur_entry.st_mode) or not _same_inode(cur_entry, target_stat):
        raise PermissionError(f'entry replaced before unlink: {name!r}')
    if cur_entry.st_uid != me:
        raise PermissionError(
            f'refusing to unlink entry owned by uid {cur_entry.st_uid} (expected {me}): {name!r}'
        )
    os.unlink(name, dir_fd=parent_fd)


def _remove_entry_at(parent_fd: int, name: str, *, allow_symlink: bool) -> None:
    if name in ('', '.', '..') or '/' in name:
        raise PermissionError(f'invalid entry name: {name!r}')
    info = os.lstat(name, dir_fd=parent_fd)
    if stat.S_ISLNK(info.st_mode):
        if not allow_symlink:
            raise PermissionError(f'refusing symlink target: {name!r}')
        _remove_opened_entry(parent_fd, name, None, info, allow_symlink=True)
        return
    if not stat.S_ISDIR(info.st_mode):
        _remove_opened_entry(parent_fd, name, None, info, allow_symlink=allow_symlink)
        return
    target_fd = _open_dir_for_remove(parent_fd, name, os.getuid(), context='target')
    try:
        target_stat = os.fstat(target_fd)
        _remove_opened_entry(parent_fd, name, target_fd, target_stat, allow_symlink=allow_symlink)
    finally:
        os.close(target_fd)


def remove(path, *, root=None, root_fd=None, allow_multihost_roots: bool = False) -> None:
    """Delete path using descriptor-relative O_NOFOLLOW operations; own read-only dirs get u+rwx."""
    path = Path(path)
    if root is not None:
        parts = _relative_candidate_parts(path, root, allow_multihost_roots=allow_multihost_roots)
        owns_root_fd = root_fd is None
        if owns_root_fd:
            root_fd = os.open(Path(os.path.realpath(root)), _ROOT_OPEN_FLAGS)
        try:
            parent_fd = _open_rel_dir_fd(root_fd, parts[:-1], enum_leaf=False)
            try:
                _remove_entry_at(parent_fd, parts[-1], allow_symlink=False)
            finally:
                os.close(parent_fd)
        finally:
            if owns_root_fd:
                os.close(root_fd)
        return
    if root_fd is not None:
        raise ValueError('root_fd requires root')
    parent_fd = os.open(path.parent, _ROOT_OPEN_FLAGS)
    try:
        _remove_entry_at(parent_fd, path.name, allow_symlink=True)
    finally:
        os.close(parent_fd)


_DEFAULT_REMOVE = remove


def _verify_root_identity(root: Path, root_fd: int, root_stat: os.stat_result) -> None:
    """Fail closed if root pathname no longer refers to the pinned root_fd inode or manifest."""
    try:
        cur_root = os.stat(root)
    except OSError as error:
        raise PinError(f'cache root is no longer accessible ({root}): {error}') from error
    if not _same_inode(cur_root, root_stat):
        raise PinError(f'cache root was replaced or moved during run: {root}')
    try:
        fd_pin = os.lstat(PINS_FILE, dir_fd=root_fd)
    except FileNotFoundError:
        fd_pin = None
    except OSError as error:
        raise PinError(f'cannot lstat {PINS_FILE} in cache root: {error}') from error
    try:
        path_pin = os.lstat(root / PINS_FILE)
    except FileNotFoundError:
        path_pin = None
    except OSError as error:
        raise PinError(f'cannot lstat {root / PINS_FILE}: {error}') from error
    if (fd_pin is None) != (path_pin is None) or (fd_pin is not None and not _same_inode(fd_pin, path_pin)):
        raise PinError(f'cache root manifest identity diverged from pinned root: {root}')


def _acquire_flock_at(parent_fd: int, lock_name: str, *, create_if_missing: bool = False, label: str = ''):
    """Acquire non-blocking LOCK_EX on lock_name in parent_fd (I3: supports create_if_missing=True).

    Returns (fd, created_inode, reason).
    """
    shown = label or lock_name
    created = False
    try:
        fd = _open_existing_lock_at(parent_fd, lock_name)
    except FileNotFoundError:
        if not create_if_missing:
            return None, None, ''
        try:
            fd = os.open(lock_name, _LOCK_CREATE_FLAGS, 0o600, dir_fd=parent_fd)
            created = True
        except FileExistsError:
            try:
                fd = _open_existing_lock_at(parent_fd, lock_name)
            except OSError as error:
                if error.errno == errno.ELOOP:
                    return None, None, f'refusing symlink lock file: {shown}'
                if error.errno == errno.EISDIR:
                    return None, None, f'non-regular lock file: {shown}'
                return None, None, f'cannot open lock file: {shown} ({error})'
        except OSError as error:
            if error.errno == errno.ELOOP:
                return None, None, f'refusing symlink lock file: {shown}'
            if error.errno == errno.EISDIR:
                return None, None, f'non-regular lock file: {shown}'
            return None, None, f'cannot create lock file: {shown} ({error})'
    except OSError as error:
        if error.errno == errno.ELOOP:
            return None, None, f'refusing symlink lock file: {shown}'
        if error.errno == errno.EISDIR:
            return None, None, f'non-regular lock file: {shown}'
        return None, None, f'cannot open lock file: {shown} ({error})'
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            os.close(fd)
            return None, None, f'non-regular lock file: {shown}'
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return None, None, f'locked by active cpu-gate ({shown})'
        except OSError as error:
            os.close(fd)
            return None, None, f'cannot lock file: {shown} ({error})'
        return fd, ((info.st_dev, info.st_ino) if created else None), ''
    except BaseException:
        os.close(fd)
        raise


def _acquire_tmp_run_locks_at(tmp_fd: int, lock_fds: list, *, prefix: str = 'tmp/') -> str:
    try:
        names = sorted(os.listdir(tmp_fd))
    except OSError:
        return ''
    for name in names:
        if not _is_run_scratch_lock(name):
            continue
        fd, _, reason = _acquire_flock_at(tmp_fd, name, create_if_missing=False, label=f'{prefix}{name}')
        if reason:
            return reason
        if fd is not None:
            lock_fds.append(fd)
    return ''


def _open_candidate_fd(
    root_fd: int,
    root: Path,
    path: Path,
    *,
    kind: str = '',
    allow_multihost_roots: bool = False,
):
    """Open candidate descriptors anchored at root_fd and acquire cpu-gate flocks before scanning (I3).

    Returns (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
             lock_fds, created_inodes, adjusted_mtimes, lock_reason).
    """
    parts = _relative_candidate_parts(path, root, allow_multihost_roots=allow_multihost_roots)
    parent_fd, ancestor_inodes = _open_rel_dir_fd(
        root_fd, parts[:-1], enum_leaf=False, collect_inodes=True,
    )
    if parts[0] != 'wip-run':
        ancestor_inodes = []
    child_name = parts[-1]
    target_fd = None
    lock_fds = []
    created_inodes = set()
    adjusted_mtimes = {}

    def close_all():
        if target_fd is not None:
            os.close(target_fd)
        for fd in lock_fds:
            os.close(fd)
        os.close(parent_fd)

    try:
        info = os.lstat(child_name, dir_fd=parent_fd)
        if stat.S_ISLNK(info.st_mode):
            raise PermissionError(f'refusing symlink target: {child_name!r}')

        if _is_cpu_gate_kind(kind) and _is_cpu_gate_target(child_name):
            fd, _, lock_reason = _acquire_flock_at(
                parent_fd,
                f'.{child_name}.lock',
                create_if_missing=(child_name in CPU_GATE_PRIMARY_TARGETS),
            )
            if lock_reason:
                close_all()
                return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
            if fd is not None:
                lock_fds.append(fd)
            info = os.lstat(child_name, dir_fd=parent_fd)
            if stat.S_ISLNK(info.st_mode):
                raise PermissionError(f'refusing symlink target: {child_name!r}')
            if stat.S_ISDIR(info.st_mode):
                target_fd = _open_dir_nofollow(parent_fd, child_name, context='target')
                target_stat = os.fstat(target_fd)
            else:
                target_stat = info
            return (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
                    lock_fds, created_inodes, adjusted_mtimes, '')

        if _is_cpu_gate_kind(kind) and child_name == 'tmp':
            fd, _, lock_reason = _acquire_flock_at(parent_fd, '.tmp.lock', create_if_missing=True)
            if lock_reason:
                close_all()
                return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
            if fd is not None:
                lock_fds.append(fd)
            info = os.lstat(child_name, dir_fd=parent_fd)
            if stat.S_ISLNK(info.st_mode):
                raise PermissionError(f'refusing symlink target: {child_name!r}')
            if stat.S_ISDIR(info.st_mode):
                target_fd = _open_dir_nofollow(parent_fd, child_name, context='target')
                lock_reason = _acquire_tmp_run_locks_at(target_fd, lock_fds)
                if lock_reason:
                    close_all()
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
                target_stat = os.fstat(target_fd)
            else:
                target_stat = info
            return (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
                    lock_fds, created_inodes, adjusted_mtimes, '')

        if stat.S_ISDIR(info.st_mode):
            target_fd = _open_dir_nofollow(parent_fd, child_name, context='target')
            if kind == 'wip_root':
                # Hardening (#584 R2): acquire wip.sh:531-534 .build.lock and sibling .cuteafd-*-wip-<inst>.lock!
                pre_wip_stat = os.fstat(target_fd)
                wip_lock_fd, wip_created, lock_reason = _acquire_flock_at(
                    target_fd, WIP_BUILD_LOCK, create_if_missing=True, label=f'{child_name}/{WIP_BUILD_LOCK}',
                )
                if lock_reason:
                    close_all()
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason.replace(
                        'locked by active cpu-gate', 'locked by active wip build'
                    )
                if wip_lock_fd is not None:
                    lock_fds.append(wip_lock_fd)
                if wip_created is not None:
                    created_inodes.add(wip_created)
                    post_wip_stat = os.fstat(target_fd)
                    adjusted_mtimes[(pre_wip_stat.st_dev, pre_wip_stat.st_ino)] = (
                        post_wip_stat.st_mtime_ns, pre_wip_stat.st_mtime,
                    )
                wip_inst = _wip_instance_from_build_name(child_name)
                if wip_inst:
                    suffix = f'-wip-{wip_inst}.lock'
                    try:
                        parent_names = sorted(os.listdir(parent_fd))
                    except OSError:
                        parent_names = []
                    for pname in parent_names:
                        if not (pname.startswith('.cuteafd-') and pname.endswith(suffix)):
                            continue
                        inst_fd, _, lock_reason = _acquire_flock_at(
                            parent_fd, pname, create_if_missing=False, label=f'builds/{pname}',
                        )
                        if lock_reason:
                            close_all()
                            return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason.replace(
                                'locked by active cpu-gate', 'locked by active wip build'
                            )
                        if inst_fd is not None:
                            lock_fds.append(inst_fd)
            def _lock_noncreate(dir_fd: int, lname: str, label: str, repl: str = 'locked by active wip build') -> str:
                fd, _, lr = _acquire_flock_at(dir_fd, lname, create_if_missing=False, label=label)
                if lr:
                    return lr.replace('locked by active cpu-gate', repl)
                if fd is not None:
                    lock_fds.append(fd)
                return ''

            if kind == 'wip_slot' and len(parts) == 4 and parts[0] == 'builds' and parts[2] == 'slots':
                rname, winst = parts[1], _wip_instance_from_build_name(parts[1])
                wroot_fd = _open_rel_dir_fd(root_fd, ('builds', rname), enum_leaf=False)
                try:
                    lr = _lock_noncreate(wroot_fd, WIP_BUILD_LOCK, f'{rname}/{WIP_BUILD_LOCK}')
                    if not lr:
                        try:
                            so_fd = os.open('slot-owners', _DIR_OPEN_FLAGS, dir_fd=wroot_fd)
                        except OSError:
                            so_fd = None
                        if so_fd is not None:
                            try:
                                lr = _lock_noncreate(so_fd, f'{child_name}.lock', f'{rname}/slot-owners/{child_name}.lock')
                            finally:
                                os.close(so_fd)
                finally:
                    os.close(wroot_fd)
                if not lr and winst:
                    b_fd = _open_rel_dir_fd(root_fd, ('builds',), enum_leaf=True)
                    try:
                        for pname in sorted(os.listdir(b_fd)):
                            if pname.startswith('.cuteafd-') and pname.endswith(f'-wip-{winst}.lock'):
                                lr = _lock_noncreate(b_fd, pname, f'builds/{pname}')
                                if lr:
                                    break
                    finally:
                        os.close(b_fd)
                if lr:
                    close_all()
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, lr
            if kind == 'source_checkout':
                for lname, repl in ((WIP_CARDS_LOCK, 'locked by active wip-cards'), (CPU_GATE_TASK_LOCK, 'locked by active cpu-gate')):
                    if lr := _lock_noncreate(parent_fd, lname, f'{parts[-2]}/{lname}', repl):
                        close_all()
                        return None, child_name, None, None, ancestor_inodes, [], set(), {}, lr
            if kind == 'build':
                if lr := _lock_noncreate(target_fd, WIP_CARDS_LOCK, f'{child_name}/{WIP_CARDS_LOCK}', 'locked by active wip-cards'):
                    close_all()
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, lr
                pre_task_stat = os.fstat(target_fd)
                task_lock_fd, task_created, lock_reason = _acquire_flock_at(
                    target_fd, CPU_GATE_TASK_LOCK, create_if_missing=True,
                )
                if lock_reason:
                    close_all()
                    return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
                if task_lock_fd is not None:
                    lock_fds.append(task_lock_fd)
                if task_created is not None:
                    created_inodes.add(task_created)
                    post_task_stat = os.fstat(target_fd)
                    adjusted_mtimes[(pre_task_stat.st_dev, pre_task_stat.st_ino)] = (
                        post_task_stat.st_mtime_ns, pre_task_stat.st_mtime,
                    )
                for side in ('head', 'base'):
                    try:
                        side_fd = os.open(side, _DIR_OPEN_FLAGS, dir_fd=target_fd)
                    except OSError:
                        continue
                    try:
                        pre_side_stat = os.fstat(side_fd)
                        any_created_in_side = False
                        try:
                            entries = sorted(os.listdir(side_fd))
                        except OSError:
                            entries = []
                        locked_names = set()
                        for entry in entries:
                            if not _is_cpu_gate_side_lock(entry):
                                continue
                            fd, _, lock_reason = _acquire_flock_at(
                                side_fd, entry, create_if_missing=False, label=f'{side}/{entry}',
                            )
                            if lock_reason:
                                close_all()
                                return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
                            if fd is not None:
                                lock_fds.append(fd)
                                locked_names.add(entry)
                        for entry in entries:
                            if entry != 'tmp' and entry not in CPU_GATE_PRIMARY_TARGETS:
                                continue
                            lock_name = f'.{entry}.lock'
                            if lock_name in locked_names:
                                continue
                            try:
                                entry_info = os.lstat(entry, dir_fd=side_fd)
                            except OSError:
                                continue
                            if not stat.S_ISDIR(entry_info.st_mode):
                                continue
                            fd, created_inode, lock_reason = _acquire_flock_at(
                                side_fd, lock_name, create_if_missing=True, label=f'{side}/{lock_name}',
                            )
                            if lock_reason:
                                close_all()
                                return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
                            if fd is not None:
                                lock_fds.append(fd)
                                locked_names.add(lock_name)
                            if created_inode is not None:
                                created_inodes.add(created_inode)
                                any_created_in_side = True
                        if any_created_in_side:
                            post_side_stat = os.fstat(side_fd)
                            adjusted_mtimes[(pre_side_stat.st_dev, pre_side_stat.st_ino)] = (
                                post_side_stat.st_mtime_ns, pre_side_stat.st_mtime,
                            )
                        try:
                            tmp_fd = os.open('tmp', _DIR_OPEN_FLAGS, dir_fd=side_fd)
                        except OSError:
                            tmp_fd = None
                        if tmp_fd is not None:
                            try:
                                lock_reason = _acquire_tmp_run_locks_at(tmp_fd, lock_fds, prefix=f'{side}/tmp/')
                            finally:
                                os.close(tmp_fd)
                            if lock_reason:
                                close_all()
                                return None, child_name, None, None, ancestor_inodes, [], set(), {}, lock_reason
                    finally:
                        os.close(side_fd)
            target_stat = os.fstat(target_fd)
        else:
            target_stat = info
        return (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
                lock_fds, created_inodes, adjusted_mtimes, '')
    except BaseException:
        close_all()
        raise


def _is_atomic_wip_layout_dir_fd(child_fd: int, name: str, expected_dev: int) -> bool:
    """True when child_fd is an atomic staged WIP layout (*.tmp, has bin/lib/share/source dir, or holds files)."""
    if name.endswith('.tmp'):
        return True
    try:
        entries = os.listdir(child_fd)
    except OSError:
        return True
    for entry in entries:
        try:
            st = os.lstat(entry, dir_fd=child_fd)
        except OSError:
            return True
        if not stat.S_ISDIR(st.st_mode):
            return True
        if entry in (*LAYOUT_CHILDREN, 'source') and st.st_dev == expected_dev:
            return True
    return False


def _prune_empty_fd(
    dir_fd: int,
    logical_path: Path,
    canonical_path: Path,
    cutoff: float,
    emptied_inodes: set,
    emptied_paths: set,
    pins,
    *,
    expected_dev: int | None = None,
    protected_paths=(),
    only_emptied: bool = False,
    depth: int = 0,
    max_depth: int = 2,
    on_intent=None,
    on_result=None,
) -> int:
    if only_emptied and not emptied_inodes and not emptied_paths:
        return 0
    if depth > max_depth:
        return 0
    removed = 0
    try:
        parent_stat = os.fstat(dir_fd)
        dev = parent_stat.st_dev if expected_dev is None else expected_dev
        names = sorted(os.listdir(dir_fd))
    except OSError:
        return 0
    for name in names:
        if name.endswith('.tmp'):
            continue
        try:
            info = os.lstat(name, dir_fd=dir_fd)
        except OSError:
            continue
        if not stat.S_ISDIR(info.st_mode) or info.st_dev != dev:
            continue
        child_logical = logical_path / name
        child_canonical = canonical_path / name
        if protected_paths and any(
            inside(child_canonical, prot) or inside(child_logical, prot)
            for prot in protected_paths
        ):
            continue
        if pins and any(
            inside(child_canonical, protected) or inside(child_logical, protected)
            for pin in pins
            for protected in pin.protected_paths
        ):
            continue
        try:
            child_fd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=dir_fd)
        except OSError:
            continue
        try:
            try:
                pre_stat = os.fstat(child_fd)
            except OSError:
                continue
            if pre_stat.st_dev != dev:
                continue
            pre_inode = (pre_stat.st_dev, pre_stat.st_ino)
            if only_emptied:
                in_emptied = (
                    pre_inode in emptied_inodes
                    or (emptied_paths and (child_logical in emptied_paths or child_canonical in emptied_paths))
                )
                if not in_emptied:
                    continue
            # Never descend into or prune inside an atomic staged WIP layout (e.g. bin/lib/share/source
            # containing empty V41_EXPERT_WORKSPACES / bin-variants / lib-variants hashed by tree digest).
            if _is_atomic_wip_layout_dir_fd(child_fd, name, dev):
                continue
            removed_below = 0
            if depth < max_depth:
                removed_below = _prune_empty_fd(
                    child_fd, child_logical, child_canonical, cutoff, emptied_inodes, emptied_paths, pins,
                    expected_dev=dev,
                    protected_paths=protected_paths,
                    only_emptied=only_emptied,
                    depth=depth + 1,
                    max_depth=max_depth,
                    on_intent=on_intent,
                    on_result=on_result,
                )
            removed += removed_below
            if protected_paths and any(
                related(child_canonical, prot) or related(child_logical, prot)
                for prot in protected_paths
            ):
                continue
            if pins and any(
                related(child_canonical, protected) or related(child_logical, protected)
                for pin in pins
                for protected in pin.protected_paths
            ):
                continue
            try:
                if os.listdir(child_fd):
                    continue
                cur_stat = os.fstat(child_fd)
            except OSError:
                continue
            child_inode = (cur_stat.st_dev, cur_stat.st_ino)
            was_emptied = (
                child_inode in emptied_inodes
                or (not only_emptied and removed_below > 0 and pre_stat.st_mtime < cutoff)
                or (emptied_paths and (child_logical in emptied_paths or child_canonical in emptied_paths))
            )
            if only_emptied:
                if not was_emptied:
                    continue
            elif not (cur_stat.st_mtime < cutoff or was_emptied):
                continue
            try:
                cur_entry = os.lstat(name, dir_fd=dir_fd)
            except OSError:
                continue
            if not stat.S_ISDIR(cur_entry.st_mode) or not _same_inode(cur_entry, cur_stat):
                continue
            if on_intent is not None:
                on_intent(child_canonical, cur_stat)
            rm_status = 'removed'
            rm_err = ''
            try:
                os.rmdir(name, dir_fd=dir_fd)
                removed += 1
            except OSError as error:
                rm_err = str(error)
                rm_status = 'skipped' if error.errno in (errno.ENOTEMPTY, errno.EEXIST, errno.ENOENT) else 'error'
            if on_result is not None:
                on_result(child_canonical, cur_stat, rm_status, rm_err)
        finally:
            os.close(child_fd)
    return removed


def prune_empty(
    directory,
    cutoff: float,
    emptied=(),
    pins=(),
    *,
    root=None,
    root_fd=None,
    dir_fd=None,
    emptied_inodes=(),
    protected_paths=(),
    only_emptied: bool = False,
    on_intent=None,
    on_result=None,
) -> int:
    """Remove empty parent container directories under wip-run exclusively via O_NOFOLLOW descriptors.

    Never enters or removes atomic staged WIP layouts (`bin`/`lib`/`share`/`source`, `*.tmp`, or
    directories containing files). When `only_emptied=True`, restricts pruning strictly to ancestor
    directories recorded in `emptied_inodes` / `emptied`.
    """
    directory = Path(directory)
    inode_set = set(emptied_inodes)
    path_set = set()
    for item in emptied:
        if isinstance(item, tuple) and len(item) == 2:
            inode_set.add(item)
        else:
            path_set.add(item)
    prot_tuple = tuple(Path(p) for p in protected_paths)
    if dir_fd is not None:
        canonical_base = None
        if root is not None:
            root = Path(root)
            real_root = Path(os.path.realpath(root))
            for base in (root, real_root):
                try:
                    canonical_base = real_root.joinpath(*directory.relative_to(base).parts)
                    break
                except ValueError:
                    continue
        if canonical_base is None:
            canonical_base = Path(os.path.realpath(directory.parent)) / directory.name
        return _prune_empty_fd(
            dir_fd, directory, canonical_base, cutoff, inode_set, path_set, pins,
            protected_paths=prot_tuple, only_emptied=only_emptied,
            on_intent=on_intent, on_result=on_result,
        )
    if root is not None:
        root = Path(root)
        real_root = Path(os.path.realpath(root))
        rel = None
        for base in (root, real_root):
            try:
                rel = directory.relative_to(base)
                break
            except ValueError:
                continue
        if rel is None or not rel.parts or any(part in ('', '.', '..') for part in rel.parts):
            return 0
        canonical_base = real_root.joinpath(*rel.parts)
        owns_root_fd = root_fd is None
        if owns_root_fd:
            try:
                root_fd = os.open(real_root, _ROOT_OPEN_FLAGS)
            except OSError:
                return 0
        try:
            try:
                base_fd = _open_rel_dir_fd(root_fd, rel.parts, enum_leaf=True)
            except OSError:
                return 0
            try:
                return _prune_empty_fd(
                    base_fd, directory, canonical_base, cutoff, inode_set, path_set, pins,
                    protected_paths=prot_tuple, only_emptied=only_emptied,
                    on_intent=on_intent, on_result=on_result,
                )
            finally:
                os.close(base_fd)
        finally:
            if owns_root_fd:
                os.close(root_fd)
    if root_fd is not None:
        raise ValueError('root_fd requires root')
    if directory.name in ('', '.', '..'):
        return 0
    canonical_base = Path(os.path.realpath(directory.parent)) / directory.name
    try:
        parent_fd = os.open(directory.parent, _ROOT_OPEN_FLAGS)
    except OSError:
        return 0
    try:
        try:
            base_fd = os.open(directory.name, _DIR_OPEN_FLAGS, dir_fd=parent_fd)
        except OSError:
            return 0
        try:
            return _prune_empty_fd(
                base_fd, directory, canonical_base, cutoff, inode_set, path_set, pins,
                protected_paths=prot_tuple, only_emptied=only_emptied,
                on_intent=on_intent, on_result=on_result,
            )
        finally:
            os.close(base_fd)
    finally:
        os.close(parent_fd)


# ------------------------- Single-Host Selection & Collection (Unified I9) -------------------------


def layouts(directory: Path, depth: int = 0):
    """Staged WIP layouts and *.tmp staging directories, at most four levels down."""
    if not _is_real_dir(directory):
        return
    try:
        entries = sorted(directory.iterdir())
    except OSError:
        return
    for entry in entries:
        mode = _lstat_mode(entry)
        if mode is None:
            continue
        if stat.S_ISLNK(mode):
            log(f'skipping symlink entry: {entry}')
            continue
        if not stat.S_ISDIR(mode):
            continue
        if entry.name.endswith('.tmp') or any(_is_real_dir(entry / child) for child in LAYOUT_CHILDREN):
            yield entry
        elif depth < 3:
            yield from layouts(entry, depth + 1)


def candidates(root) -> list[Candidate]:
    root = Path(root)
    real_root = Path(os.path.realpath(root))
    builds = root / 'builds'
    found: list[Candidate] = []
    builds_mode = _lstat_mode(builds)
    if builds_mode is not None and stat.S_ISLNK(builds_mode):
        log(f'skipping symlink directory: {builds}')
    elif (builds_mode is not None and stat.S_ISDIR(builds_mode)
          and Path(os.path.realpath(builds)) == real_root / 'builds'):
        for entry in sorted(builds.iterdir()):
            if entry.name in PROTECTED_BUILDS:
                continue
            entry_mode = _lstat_mode(entry)
            if entry_mode is None:
                continue
            if stat.S_ISLNK(entry_mode):
                log(f'skipping symlink entry: {entry}')
                continue
            if _containment_error(entry, root):
                continue
            found.append(Candidate(entry, 'build'))
            if not stat.S_ISDIR(entry_mode):
                continue
            for side in ('head', 'base'):
                side_dir = entry / side
                side_mode = _lstat_mode(side_dir)
                if side_mode is None:
                    continue
                if stat.S_ISLNK(side_mode):
                    log(f'skipping symlink directory: {side_dir}')
                    continue
                if not stat.S_ISDIR(side_mode):
                    continue
                try:
                    side_entries = [p for p in sorted(side_dir.iterdir()) if _is_cpu_gate_scratch(p.name)]
                except OSError:
                    side_entries = [side_dir / name for name in CPU_GATE_SCRATCH_KNOWN]
                for path in side_entries:
                    path_mode = _lstat_mode(path)
                    if path_mode is None:
                        continue
                    if stat.S_ISLNK(path_mode):
                        log(f'skipping symlink directory: {path}')
                        continue
                    if stat.S_ISDIR(path_mode) and not _containment_error(path, root):
                        found.append(Candidate(path, 'cpu-gate'))
    wip_run = root / 'wip-run'
    wip_mode = _lstat_mode(wip_run)
    if wip_mode is not None and stat.S_ISLNK(wip_mode):
        log(f'skipping symlink directory: {wip_run}')
    elif (wip_mode is not None and stat.S_ISDIR(wip_mode)
          and Path(os.path.realpath(wip_run)) == real_root / 'wip-run'):
        for path in layouts(wip_run):
            if not _containment_error(path, root):
                found.append(Candidate(path, 'wip-run'))
    return found


def protection(
    candidate: Candidate,
    env: Environment,
    *,
    skip_cpu_gate_locks: bool = False,
    ignore_held_inodes=(),
    cache_root: Path | None = None,
) -> str:
    """Why this candidate must stay, or '' when nothing protects it."""
    pin_reason = pin_protection_reason(candidate.path, env.pins)
    if pin_reason:
        return pin_reason
    target = real(candidate.path)
    for source in env.mounts:
        if related(target, source):
            return f'mounted by a Docker container: {source}'
    broad_roots = _broad_mount_roots(cache_root) if cache_root is not None else ()
    for source in env.stopped_mounts:
        if broad_roots and _is_broad_mount(source, broad_roots):
            continue
        if related(target, source):
            return f'mounted by a Docker container: {source}'
    if env.container_refs:
        c_ref_reasons = _active_ref_reasons(env.container_refs, full_path=str(target))
        if c_ref_reasons:
            return c_ref_reasons[0]
    for path in env.busy:
        if inside(path, target):
            return f'in use by a process: {path}'
    held = (candidate.inodes & env.held_inodes) - set(ignore_held_inodes)
    if held:
        return f'holds a locked file (inode {min(held)})'
    if not skip_cpu_gate_locks:
        lock_reason = _probe_cpu_gate_locks(candidate, env)
        if lock_reason:
            return lock_reason
    return ''


def _validate_positive_age(
    raw_val: object,
    *,
    scale_to_secs: float,
    name: str,
    now: float | None = None,
) -> tuple[float, float]:
    """Validate a finite positive age value whose scaled duration (and optional cutoff) stay finite.

    Returns ``(float_val, age_seconds)``. Raises ``ValueError`` if ``raw_val`` is non-numeric,
    boolean, <= 0, non-finite, or overflows when scaled to seconds or subtracted from ``now``.
    """
    if isinstance(raw_val, bool) or raw_val is None:
        raise ValueError(f'invalid {name}: {raw_val!r} (must be finite and positive)')
    try:
        fval = float(raw_val)
    except (TypeError, ValueError) as error:
        raise ValueError(f'invalid {name}: {raw_val!r} (must be finite and positive)') from error
    if not math.isfinite(fval) or fval <= 0:
        raise ValueError(f'invalid {name}: {raw_val!r} (must be finite and positive)')
    age_seconds = fval * scale_to_secs
    if not math.isfinite(age_seconds):
        raise ValueError(f'invalid {name}: {raw_val!r} (must be finite and positive; duration overflows seconds)')
    if now is not None and not math.isfinite(now - age_seconds):
        raise ValueError(f'invalid {name}: {raw_val!r} (must be finite and positive; cutoff overflows timestamp)')
    return fval, age_seconds


def plan(root, days: float, now: float, env: Environment):
    """Decide every single-host candidate: (to delete, kept with a reason)."""
    _, age_seconds = _validate_positive_age(days, scale_to_secs=86400.0, name='--days', now=now)
    cutoff = now - age_seconds
    chosen, kept = [], []
    revisions = _sealed_set_references(Path(root) / 'builds')
    _, parity_revision = parity_references()
    revisions.add(parity_revision)
    for candidate in candidates(root):
        if any(inside(candidate.path, c.path) for c in chosen):
            continue
        containment = _containment_error(candidate.path, root)
        if containment:
            candidate.reason = containment
            kept.append(candidate)
            continue
        scan(candidate, cutoff)
        if not candidate.reason and candidate.newest >= cutoff:
            continue
        candidate.reason = candidate.reason or protection(candidate, env, cache_root=Path(root))
        if not candidate.reason and candidate.path.parent == Path(root) / 'builds':
            candidate.reason = _match_sparkinfer_revision(candidate.path, revisions)
        (kept if candidate.reason else chosen).append(candidate)
    return chosen, kept


def builder_prune(days: float, dry_run: bool, *, docker_bin: str = 'docker') -> str:
    days_val, _ = _validate_positive_age(days, scale_to_secs=86400.0, name='--days')
    if not docker_available(docker_bin):
        return 'docker absent'
    until_hours = int(min(days_val * 24.0, float(DOCKER_GC_MAX_UNTIL_HOURS)))
    command = [docker_bin, 'builder', 'prune', '--filter', f'until={until_hours}h', '-f']
    if dry_run:
        return 'would run: ' + ' '.join(command)
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode:
        return f'builder prune failed (exit {result.returncode})'
    total = [line for line in result.stdout.splitlines() if line.lower().startswith('total')]
    return 'builder ' + (total[-1].split(':', 1)[-1].strip() if total else 'nothing') + ' reclaimed'


def _gather_single_host_docker(
    root: Path,
    *,
    docker_bin: str = 'docker',
) -> tuple[list[Path] | None, list[Path], list[dict]]:
    """Single-host Docker inspection returning (protecting_mounts, stopped_mounts, container_refs).

    Running/paused/restarting/created containers retain blanket protection on all mounts (including
    broad mounts). Stopped containers relax broad mounts while keeping specific mounts and
    WorkingDir / Entrypoint / Cmd / Env path references. Legacy plain-path mock docker output fails
    closed into ``protecting_mounts`` (#805).
    """
    if not docker_available(docker_bin):
        return [], [], []
    ids, stdout, _err = _list_and_inspect(docker_bin, ps_timeout=60)
    if stdout is None:
        return None, [], []
    if not ids:
        return [], [], []
    stripped = stdout.strip()
    if not stripped:
        return [], [], []
    if stripped.startswith('['):
        try:
            raw_list = json.loads(stripped)
        except ValueError:
            return None, [], []
        if not isinstance(raw_list, list):
            return None, [], []
        containers: list[ContainerInfo] = []
        for item in raw_list:
            if not isinstance(item, dict):
                return None, [], []
            containers.append(_parse_container_inspect_item(item))
        real_root = real(root)
        broad_roots = _broad_mount_roots(real_root)
        active_set: set[Path] = set()
        stopped_set: set[Path] = set()
        for c in containers:
            is_active = _container_is_active(c)
            for src, _dst in c.mounts:
                rsrc = real(src)
                is_broad = _is_broad_mount(rsrc, broad_roots)
                if not is_broad and not inside(rsrc, real_root):
                    continue
                if is_active:
                    active_set.add(rsrc)
                elif not is_broad:
                    stopped_set.add(rsrc)
        stopped_set -= active_set
        refs = _extract_container_broad_mount_refs(containers, Path(root))
        return sorted(active_set), sorted(stopped_set), refs
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if not all(line.startswith('/') for line in lines):
        return None, [], []
    return sorted({real(line) for line in lines}), [], []


def gather(
    root,
    *,
    now_utc=None,
    today=None,
    docker_bin: str = 'docker',
    docker_inspector=None,
):
    manifest = load_pin_manifest(root, now_utc=now_utc, today=today)
    inspect_docker = _gather_single_host_docker if docker_inspector is None else docker_inspector
    mounts, stopped_mounts, container_refs = inspect_docker(
        Path(root), docker_bin=docker_bin,
    )
    if mounts is None:
        return None, 0, manifest
    busy, partial = process_paths(root)
    inodes = held_lock_inodes()
    return Environment(
        mounts=mounts,
        busy=busy,
        held_inodes=inodes,
        pins=manifest.active,
        stopped_mounts=stopped_mounts,
        container_refs=container_refs,
    ), partial, manifest


# Shared SparkNest has one authoritative GC, irrespective of HOME, local cache
# overrides or the coordinator name in an SSH payload. Remote agents execute
# from stdin without __file__. Both local GC entry points use this same file.
_WIP_CHECKOUT = Path('/home/tj/Developer/cuteafd')
_NEST_WIP = Path('/mnt/sparknest/build-cache/wip')


def _nest_wip_authority(root: Path) -> bool:
    return (
        platform.node().split('.')[0] == 'raptor'
        and globals().get('__file__') == str(_WIP_CHECKOUT / 'scripts/lib/cache_gc_host_agent.py')
        and root == _WIP_CHECKOUT / 'peerswarm.state/caches'
        and root.resolve(strict=True) == root
        and Path(__file__).resolve(strict=True) == Path(__file__)
    )


def _nest_version(info):
    return [info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size]


def _nest_slot_roots(builds: Path):
    """Include direct custom WIP_ROOTs, without walking unrelated build trees."""
    if not stat.S_ISDIR(builds.lstat().st_mode):
        raise ValueError(f'indirect builds directory: {builds}')
    roots = set()
    for state in builds.iterdir():
        mode = state.lstat().st_mode
        if not stat.S_ISDIR(mode):
            if state.name == 'wip' or state.name.startswith('wip-'):
                raise ValueError(f'invalid WIP root: {state}')
            continue
        slots = state / 'slots'
        try:
            info = slots.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f'invalid slots directory: {slots}')
        roots.add(slots)
    return roots


def _nest_wip_references(builds: Path):
    """Read WIP records once. Watch directories too, including absent records."""
    refs = {}
    watched = {}

    def watch(path, mode):
        info = path.lstat()
        if not mode(info.st_mode):
            raise ValueError(f'invalid or indirect WIP state: {path}')
        watched[path] = _nest_version(info)

    roots = _nest_slot_roots(builds)
    for slots in roots:
        watch(slots, stat.S_ISDIR)
        for slot in slots.iterdir():
            watch(slot, stat.S_ISDIR)
            record = slot / 'spark-nest.json'
            try:
                watch(record, stat.S_ISREG)
            except FileNotFoundError:
                continue
            data = json.loads(_read_regular_bytes_file(record), object_pairs_hook=_reject_duplicate_json_keys)
            archive = data.get('archive') if isinstance(data, dict) else None
            if not isinstance(archive, str) or not Path(archive).is_absolute():
                raise ValueError(f'invalid WIP record: {record}')
            path = Path(archive).resolve()
            if not path.is_relative_to(_NEST_WIP) and not Path(archive).is_relative_to(_NEST_WIP):
                continue
            if (path != Path(archive) or len(path.relative_to(_NEST_WIP).parts) != 3
                    or not re.fullmatch(r'_default|[A-Za-z0-9][A-Za-z0-9._-]{0,40}', path.parent.parent.name)
                    or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', path.parent.name)
                    or not path.name.endswith('.tar.zst')
                    or not isinstance(data.get('fingerprint'), str) or not data['fingerprint'].strip()):
                raise ValueError(f'invalid archive path or fingerprint: {record}')
            refs.setdefault(path.parent, set()).add(slot)
    return refs, roots, watched


def _nest_slot_snapshot(target):
    info = target.lstat()
    if not stat.S_ISDIR(info.st_mode) or target.resolve(strict=True) != target:
        raise ValueError(f'indirect archive slot: {target}')
    files = {}
    for path in target.iterdir():
        entry = path.lstat()
        if not stat.S_ISREG(entry.st_mode) or not path.name.endswith('.tar.zst'):
            raise ValueError(f'partial or unexpected archive entry: {path}')
        files[path.name] = _nest_version(entry)
    return {'slot': _nest_version(info), 'files': files}


def _nest_deleted_slots(local, kind, target_fd):
    """Capture matching real slots under GC's open descriptor before local removal."""
    if kind == 'wip_slot':
        return {local}
    if target_fd is None:
        return set()
    try:
        fd = os.open('slots', _DIR_OPEN_FLAGS, dir_fd=target_fd)
    except FileNotFoundError:
        return set()
    try:
        return {local / 'slots' / name for name in os.listdir(fd)
                if stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode)}
    finally:
        os.close(fd)


def _nest_matching_targets(parent, state, slot, local_slots):
    return (target for target in parent.iterdir()
            if (slot is None or target.name == slot)
            and state / 'slots' / target.name in local_slots)


def _nest_wip_plan(root, local_inodes, warnings, *, deleted_slots=None):
    """Derive slot targets only from local WIP candidates, never a global archive sweep."""
    builds = root / 'builds'
    result = []
    try:
        if (not local_inodes or not _nest_wip_authority(root)
                or not os.path.ismount(_NEST_WIP.parent.parent)):
            return [], {}
        refs, roots, watched = _nest_wip_references(builds)
        local_slots = watched if deleted_slots is None else deleted_slots
        for local, inode in local_inodes.items():
            if local.parent == builds and local.name.startswith('wip-'):
                state, slot = local, None
            elif local.parent.name == 'slots' and local.parent.parent.parent == builds:
                state, slot = local.parent.parent, local.name
            else:
                continue
            if not re.fullmatch(r'wip(?:-[A-Za-z0-9][A-Za-z0-9._-]{0,40})?', state.name):
                continue
            instance = _wip_instance_from_build_name(state.name) or '_default'
            parent = _NEST_WIP / instance
            try:
                info = parent.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(info.st_mode) or parent.resolve(strict=True) != parent:
                raise ValueError(f'indirect archive parent: {parent}')
            lock = builds / f'.cuteafd-coordinator-{state.name}.lock'
            try:
                with os.fdopen(os.open(lock, _LOCK_OPEN_FLAGS), 'r+b') as writer:
                    if not stat.S_ISREG(os.fstat(writer.fileno()).st_mode):
                        raise ValueError(f'invalid WIP lock: {lock}')
                    fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (OSError, ValueError) as error:
                try:
                    matched = any(_nest_matching_targets(parent, state, slot, local_slots))
                except OSError:
                    # This scan only suppresses warnings for known unrelated archives.
                    matched = True
                if matched:
                    warnings.append(f'SparkNest keeping {parent}: unavailable writer lock {lock}: {error}')
                continue
            for target in sorted(_nest_matching_targets(parent, state, slot, local_slots)):
                if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', target.name):
                    continue
                if any(not owner.is_relative_to(local) for owner in refs.get(target, ())):
                    continue
                try:
                    snapshot = _nest_slot_snapshot(target)
                except (OSError, ValueError) as error:
                    warnings.append(f'SparkNest keeping {target}: {error}')
                    continue
                result.append({
                    'kind': 'sparknest_wip', 'cleanup_class': 'scraps', 'target': str(target),
                    'bytes': sum(version[-1] for version in snapshot['files'].values()),
                    'reason': f'after deleting {local}, --plan-in only, rmdir empty {parent}',
                    'meta': {'local': str(local), 'local_inode': list(inode), 'state': state.name,
                             'parent_inode': [info.st_dev, info.st_ino], **snapshot},
                })
        return result, (roots, watched)
    except (OSError, ValueError, RuntimeError) as error:
        warnings.append(f'SparkNest cleanup skipped: {error}')
        return [], {}


def _apply_nest_wip(root, deleted, deleted_slots, reviewed, warnings, audit):
    """After local GC, intersect the reviewed slots with a fresh plan under the same GC lease."""
    if not reviewed:
        return []
    candidates, watch = _nest_wip_plan(root, deleted, warnings, deleted_slots=deleted_slots)
    for reviewed_item in reviewed:
        if reviewed_item not in candidates:
            target = reviewed_item.get('target', '<missing target>')
            warnings.append(f'SparkNest keeping {target}: reviewed archive changed or no longer eligible')
    if not candidates:
        return []
    roots, watched = watch
    removed = []
    for item in candidates:
        if item not in reviewed:
            continue
        target = Path(item['target'])
        meta = item['meta']
        parent = target.parent
        lock = root / 'builds' / f".cuteafd-coordinator-{meta['state']}.lock"
        try:
            writer = os.fdopen(os.open(lock, _LOCK_OPEN_FLAGS), 'r+b')
        except OSError as error:
            warnings.append(f'SparkNest keeping {target}: {error}')
            continue
        with writer:
            try:
                info = os.fstat(writer.fileno())
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError(f'invalid WIP lock: {lock}')
                fcntl.flock(writer, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (OSError, ValueError) as error:
                warnings.append(f'SparkNest keeping {target}: {error}')
                continue
            for path in (target, parent):
                if path == parent:
                    try:
                        if any(parent.iterdir()):
                            break
                    except OSError as error:
                        warnings.append(f'SparkNest parent check: {error}')
                        break
                row = item if path == target else {
                    'kind': 'sparknest_empty_parent', 'target': str(parent),
                    'reason': 'empty after reviewed slot removal', 'bytes': 0,
                }
                audit({**row, 'event': 'gc.delete_intent'})
                try:
                    # Check after durable intent too. Never trust the plan for liveness.
                    current = parent.lstat()
                    if ([current.st_dev, current.st_ino] != meta['parent_inode']
                            or parent.resolve(strict=True) != parent
                            or not _same_inode(info, lock.lstat())
                            or not os.path.ismount(_NEST_WIP.parent.parent)):
                        raise ValueError('archive parent, mount or lock changed')
                    if (_nest_slot_roots(root / 'builds') != roots
                            or any(_nest_version(p.lstat()) != v for p, v in watched.items())):
                        raise ValueError('WIP reference state changed')
                    try:
                        Path(meta['local']).lstat()
                    except FileNotFoundError:
                        pass
                    else:
                        raise ValueError('local WIP path recreated')
                    if path == target:
                        if _nest_slot_snapshot(target) != {'slot': meta['slot'], 'files': meta['files']}:
                            raise ValueError('archive contents changed')
                        subprocess.run(['nest', 'rm', '-r', str(target)], check=True, capture_output=True, timeout=60)
                    else:
                        parent.rmdir()
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
                    warnings.append(f'SparkNest cleanup skipped for {path}: {error}')
                    audit({**row, 'event': 'gc.delete_result', 'result': 'error', 'error': str(error)})
                    break
                audit({**row, 'event': 'gc.delete_result', 'result': 'removed'})
                removed.append({**row, 'result': 'removed'})
    return removed


def collect(
    root,
    args,
    *,
    now_utc=None,
    docker_bin: str = 'docker',
    docker_inspector=None,
) -> int:
    """Single-host GC execution backed by the shared safety/locking/removal engine (I9)."""
    root = Path(root)
    start_dt = utc_now(now_utc)
    now = start_dt.timestamp()
    raw_days = getattr(args, 'days', None)
    try:
        days_val, age_seconds = _validate_positive_age(
            raw_days, scale_to_secs=86400.0, name='--days', now=now,
        )
    except ValueError as error:
        return abort_run(
            root,
            str(error),
            dry_run=bool(getattr(args, 'dry_run', False)),
            now_utc=start_dt,
        )
    cutoff = now - age_seconds
    real.cache_clear()
    use_custom_remove = remove is not _DEFAULT_REMOVE
    inspect_docker = _gather_single_host_docker if docker_inspector is None else docker_inspector

    try:
        root_fd = os.open(Path(os.path.realpath(root)), _ROOT_OPEN_FLAGS)
        root_stat = os.fstat(root_fd)
    except OSError as error:
        return abort_run(root, f'cannot open cache root ({root}): {error}', dry_run=args.dry_run, now_utc=start_dt)
    try:
        try:
            _verify_root_identity(root, root_fd, root_stat)
            env, partial, manifest = gather(
                root, now_utc=start_dt, docker_bin=docker_bin, docker_inspector=inspect_docker,
            )
            _verify_root_identity(root, root_fd, root_stat)
        except (PinError, OSError) as error:
            reason = f'invalid evidence pin manifest ({root / PINS_FILE}): {error}'
            return abort_run(root, reason, dry_run=args.dry_run, now_utc=start_dt)
        if env is None:
            reason = 'docker is installed but its containers could not be listed'
            return abort_run(root, reason, dry_run=args.dry_run, now_utc=start_dt)
        if partial:
            log(f'{partial} of our processes could only be partly read; their cwd/open files are not checked')
        report_pins(manifest, emit=log)
        active_pins = env.pins
        try:
            chosen, kept = plan(root, days_val, now, env)
        except LivenessError as error:
            return abort_run(root, str(error), dry_run=args.dry_run, now_utc=start_dt)
        usage = _frozen_usage(root, lambda message: log(f'WARNING: {message}'))
        if usage:
            log(usage)
        before = free_bytes(root)
        deleted, deleted_allocated, errors, emptied_inodes = 0, 0, [], set()
        deleted_wip_paths: set[Path] = set()
        if args.dry_run:
            nest_warnings = []
            nest_plan, _ = _nest_wip_plan(root, {
                c.path: () for c in chosen if c.kind == 'build' and c.path.name.startswith('wip-')
            }, nest_warnings)
            for warning in nest_warnings:
                log(f'WARNING: {warning}')
            for item in nest_plan:
                print(f"review only sparknest_wip {item['target']} ({item['reason']})")
        for candidate in chosen:
            age = (now - candidate.newest) / 86400
            line = f'{candidate.kind:8} {gib(candidate.allocated):>10}  idle {age:5.1f} d  {candidate.path}'
            if args.dry_run:
                print('would delete ' + line)
                continue
            real.cache_clear()
            reread_dt = start_dt if now_utc is not None else utc_now()
            try:
                _verify_root_identity(root, root_fd, root_stat)
                manifest = load_pin_manifest(root, now_utc=reread_dt)
                env.pins = manifest.active
                _verify_root_identity(root, root_fd, root_stat)
                active_pins = manifest.active
            except (PinError, OSError) as error:
                reason = f'invalid evidence pin manifest ({root / PINS_FILE}): {error}'
                kept_lines = [f'kept     {c.kind:8} {c.path}: {c.reason}' for c in kept]
                return abort_run(
                    root, reason, log_suffix='aborting remaining deletions',
                    dry_run=args.dry_run, before=before, deleted=deleted, total=len(chosen),
                    deleted_allocated=deleted_allocated, kept=len(kept), errors=len(errors),
                    kept_lines=kept_lines, now_utc=reread_dt,
                )
            containment = _containment_error(candidate.path, root)
            if containment:
                kept.append(Candidate(candidate.path, candidate.kind, reason=containment))
                continue
            pin_reason = pin_protection_reason(candidate.path, active_pins)
            if not pin_reason and candidate.path.parent == root / 'builds':
                try:
                    _, revision = parity_references()
                except LivenessError as error:
                    return abort_run(root, str(error), before=before, deleted=deleted, total=len(chosen),
                                     deleted_allocated=deleted_allocated, kept=len(kept), errors=len(errors),
                                     now_utc=reread_dt)
                pin_reason = _match_sparkinfer_revision(candidate.path, {revision})
            if pin_reason:
                kept.append(Candidate(candidate.path, candidate.kind, reason=pin_reason))
                continue
            try:
                (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
                 lock_fds, created_inodes, adjusted_mtimes, lock_reason) = _open_candidate_fd(
                    root_fd, root, candidate.path, kind=candidate.kind,
                )
            except OSError as error:
                errors.append(f'{candidate.path}: {error}')
                log(f'could not delete {candidate.path}: {error}')
                continue
            if lock_reason:
                kept.append(Candidate(candidate.path, candidate.kind, reason=lock_reason))
                continue
            try:
                fresh = Candidate(candidate.path, candidate.kind)
                scan_fd(fresh, cutoff, target_fd=target_fd, target_stat=target_stat,
                        ignore_inodes=created_inodes, adjusted_mtimes=adjusted_mtimes)
                own_lock_inodes = {os.fstat(fd).st_ino for fd in lock_fds}
                reason = fresh.reason or ('used again' if fresh.newest >= cutoff else '')
                if not reason:
                    # Per-candidate live Docker + /proc + /proc/locks re-check right before deletion (#805 R2-I2).
                    fresh_mounts, fresh_stopped_mounts, fresh_container_refs = inspect_docker(
                        root, docker_bin=docker_bin,
                    )
                    if fresh_mounts is None:
                        reason = 'docker query failed'
                    else:
                        fresh_env = Environment(
                            mounts=fresh_mounts,
                            busy=env.busy,
                            held_inodes=held_lock_inodes(),
                            pins=active_pins,
                            stopped_mounts=fresh_stopped_mounts,
                            container_refs=fresh_container_refs,
                        )
                        reason = protection(
                            fresh, fresh_env, skip_cpu_gate_locks=True,
                            ignore_held_inodes=own_lock_inodes, cache_root=root,
                        )
                if not reason:
                    proc_busy, proc_unknown = _proc_check_target(
                        candidate.path, cache_root=root,
                    )
                    if proc_busy:
                        reason = f'in use by a process: {proc_busy}'
                    elif proc_unknown:
                        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in proc_unknown[:4])
                        reason = f'unreadable user processes: {sample}'
                if reason:
                    kept.append(Candidate(candidate.path, candidate.kind, reason=reason))
                    continue
                try:
                    _verify_root_identity(root, root_fd, root_stat)
                except (PinError, OSError) as error:
                    reason = f'invalid evidence pin manifest ({root / PINS_FILE}): {error}'
                    kept_lines = [f'kept     {c.kind:8} {c.path}: {c.reason}' for c in kept]
                    return abort_run(
                        root, reason, log_suffix='aborting remaining deletions',
                        dry_run=args.dry_run, before=before, deleted=deleted, total=len(chosen),
                        deleted_allocated=deleted_allocated, kept=len(kept), errors=len(errors),
                        kept_lines=kept_lines, now_utc=reread_dt,
                    )
                cur_entry = os.lstat(child_name, dir_fd=parent_fd)
                if not _same_inode(cur_entry, target_stat):
                    kept.append(Candidate(candidate.path, candidate.kind, reason='entry replaced before deletion'))
                    continue
                if use_custom_remove:
                    remove(candidate.path)
                else:
                    _remove_opened_entry(parent_fd, child_name, target_fd, target_stat, allow_symlink=False)
                deleted += 1
                deleted_allocated += candidate.allocated
                emptied_inodes.update(ancestor_inodes)
                if candidate.kind == 'wip-run':
                    deleted_wip_paths.add(candidate.path)
                print('deleted ' + line)
            except _ReusedDuringDelete as reused:
                kept.append(Candidate(candidate.path, candidate.kind, reason=str(reused)))
            except OSError as error:
                errors.append(f'{candidate.path}: {error}')
                log(f'could not delete {candidate.path}: {error}')
            finally:
                if target_fd is not None:
                    os.close(target_fd)
                for fd in lock_fds:
                    os.close(fd)
                os.close(parent_fd)
        for candidate in kept:
            print(f'kept     {candidate.kind:8} {candidate.path}: {candidate.reason}')
        if not args.dry_run:
            wip_fd = None
            try:
                wip_fd = _open_rel_dir_fd(root_fd, ('wip-run',), enum_leaf=True)
            except OSError:
                wip_fd = None
            if wip_fd is not None:
                try:
                    real.cache_clear()
                    reread_dt = start_dt if now_utc is not None else utc_now()
                    try:
                        _verify_root_identity(root, root_fd, root_stat)
                        manifest = load_pin_manifest(root, now_utc=reread_dt)
                        _verify_root_identity(root, root_fd, root_stat)
                        active_pins = manifest.active
                    except (PinError, OSError) as error:
                        reason = f'invalid evidence pin manifest ({root / PINS_FILE}): {error}'
                        return abort_run(
                            root, reason, log_suffix='aborting empty-directory cleanup',
                            dry_run=args.dry_run, before=before, deleted=deleted, total=len(chosen),
                            deleted_allocated=deleted_allocated, kept=len(kept), errors=len(errors), now_utc=reread_dt,
                        )
                    wip_run_root = root / 'wip-run'
                    protected_wip_paths = sorted(
                        {p for p in layouts(wip_run_root) if p not in deleted_wip_paths}
                        | {c.path for c in kept if c.kind == 'wip-run'}
                    )
                    prune_empty(
                        wip_run_root, cutoff, pins=active_pins,
                        root=root, root_fd=root_fd, dir_fd=wip_fd,
                        emptied_inodes=emptied_inodes,
                        protected_paths=protected_wip_paths,
                        only_emptied=True,
                        on_result=(
                            lambda p, _st, status, _err: (
                                print(f'pruned   wip-run  {p}') if status == 'removed' else None
                            )
                        ),
                    )
                finally:
                    os.close(wip_fd)
    finally:
        os.close(root_fd)
    docker = (
        'docker prune skipped'
        if args.no_docker_prune
        else builder_prune(days_val, args.dry_run, docker_bin=docker_bin)
    )
    freed = free_bytes(root) - before
    allocated = sum(c.allocated for c in chosen)
    end_dt = start_dt if now_utc is not None else utc_now()
    pins_summary = (f'pins active={len(manifest.active)} expired={len(manifest.expired)} '
                    f'missing={len(manifest.missing_targets)}')
    summary = (f'{utc_stamp(end_dt)} days={days_val:g} '
               + (f'would delete {len(chosen)} ({gib(allocated)} allocated, shared extents not freed)'
                  if args.dry_run else f'deleted {deleted}/{len(chosen)} freed {gib(freed)} (df)')
               + f' kept {len(kept)} errors {len(errors)}; {docker}; {pins_summary}')
    print(summary)
    if not args.dry_run:
        append_gc_log(root, summary, do_fsync=True)
    return 1 if errors else 0


# ------------------------- Placement Inspection -------------------------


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


PARITY_MANIFEST = 'placement-parity-archives.json'


def parity_manifest_text() -> str:
    """Remote agents receive the coordinator's file alongside their source, never from a saved plan."""
    if '__file__' not in globals():
        if not isinstance(globals().get('_remote_parity_manifest'), str):
            raise LivenessError(f'missing remote {PARITY_MANIFEST}')
        return globals()['_remote_parity_manifest']
    path = Path(__file__).resolve().parents[1] / 'build' / PARITY_MANIFEST
    try:
        with os.fdopen(os.open(path, _LOCK_OPEN_RDONLY_FLAGS), 'rb') as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise ValueError('expected regular file')
            raw = stream.read(PIN_MAX_FILE_BYTES + 1)
            if len(raw) > PIN_MAX_FILE_BYTES:
                raise ValueError('oversize manifest')
            return raw.decode()
    except (OSError, ValueError) as error:
        raise LivenessError(f'cannot read {path}: {error}') from error


def parity_references():
    """Validate the two ordered archive pairs and their build dependencies."""
    def digest(value, length=64):
        if not isinstance(value, str) or not re.fullmatch(f'[0-9a-f]{{{length}}}', value):
            raise ValueError(f'invalid {length}-digit digest')
        return value

    try:
        spec = json.loads(parity_manifest_text(), object_pairs_hook=functools.partial(
            _reject_duplicate_json_keys, source=PARITY_MANIFEST))
        if type(spec['schema']) is not int or spec['schema'] != 1 or len(spec['batches']) != 2:
            raise ValueError('expected schema 1 and two batches')
        archives = {}
        last = 0
        for row in spec['batches']:
            batch = row['batch']
            if type(batch) is not int or batch <= last:
                raise ValueError('expected increasing positive batch numbers')
            last = batch
            for store, key in zip(PLACEMENT_STORES, ('all', 'v4')):
                ref = store, digest(row[key])
                reason = f'parity archive B{batch} ({key})'
                if ref in archives:
                    # An ALL-only publication retains the previous V4 measurement.
                    if key != 'v4':
                        raise ValueError('duplicate archive digest within store')
                    reason = f'{archives[ref]}, {reason}'
                archives[ref] = reason
        return archives, digest(spec['revision'], 40)
    except (KeyError, ValueError, TypeError, RecursionError) as error:
        raise LivenessError(f'invalid {PARITY_MANIFEST}: {error}') from error


def parity_reason(entry: Path, archives, *, staging=False) -> str:
    """Use the same raw INPUTS.json SHA-256 as replay, independent of directory names."""
    path = entry / 'INPUTS.json'
    try:
        try:
            fd = os.open(path, _LOCK_OPEN_RDONLY_FLAGS)
        except FileNotFoundError:
            if staging:
                return ''  # incomplete staging directories have no INPUTS.json yet
            raise
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('expected regular file')
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
            after = path.lstat()
            if not os.path.samestat(info, after) or info.st_ctime_ns != after.st_ctime_ns:
                raise ValueError('changed during scan')
            return archives.get((entry.parent.name, digest.hexdigest()), '')
    except (OSError, ValueError) as error:
        raise LivenessError(f'cannot verify parity archive {path}: {error}') from error


def _read_current_inputs_metadata(store_dir: Path, current_target: Path) -> set[str]:
    """Extract sparkinfer_revision from current/INPUTS.json (fail closed: I5)."""
    revs: set[str] = set()
    inputs_file = current_target / 'INPUTS.json'
    try:
        st = os.lstat(inputs_file)
        if not stat.S_ISREG(st.st_mode):
            raise LivenessError(f'current placement INPUTS.json is not a regular file: {inputs_file}')
        raw = inputs_file.read_bytes()
        data = json.loads(raw.decode('utf-8'))
    except LivenessError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise LivenessError(f'unreadable or malformed current INPUTS.json ({inputs_file}): {error}') from error
    if not isinstance(data, dict):
        raise LivenessError(f'current INPUTS.json root must be a JSON object: {inputs_file}')
    rev = data.get('sparkinfer_revision')
    if isinstance(rev, str) and len(rev) >= 8 and all(c in '0123456789abcdefABCDEF' for c in rev):
        revs.add(rev.lower())
    return revs


def _frozen_usage(cache_root: Path, warn) -> str:
    """Report allocated bytes once per inode, without following links or mounts."""
    builds = cache_root / 'builds'
    seen = set()
    allocated = 0

    def failed(error):
        raise error

    try:
        if not _is_real_dir(builds):
            return ''
        device = builds.stat().st_dev
        for root in builds.iterdir():
            if root.name not in PLACEMENT_ROOTS:
                continue
            info = root.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_dev != device:
                continue
            allocated += info.st_blocks * 512
            for _, dirs, files, fd in os.fwalk(root, onerror=failed):
                for name in dirs + files:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if info.st_dev != device:
                        if name in dirs:
                            dirs.remove(name)
                        continue
                    if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                        if info.st_ino in seen:
                            continue
                        seen.add(info.st_ino)
                    allocated += info.st_blocks * 512
        usage = shutil.disk_usage(cache_root)
        free = usage.free / usage.total if usage.total else 0
    except (OSError, RecursionError) as error:
        warn(f'frozen placement usage unavailable: {error}')
        return ''
    summary = f'frozen placement allocated={gib(allocated)} free={free:.1%}'
    if allocated >= 150 << 30 or free < 0.10:
        warn(f'{summary} (>=150 GiB or <10% free); review #670 rollback window')
    return summary


def _sealed_set_references(builds: Path, warn=log) -> set[str]:
    """Keep external evidence for *every* frozen set, including unpublished sets.

    Read only identity fields. No receipt, reference or heartbeat can authorize
    deletion of a placement tree during migration.
    """
    revisions: set[str] = set()
    store = builds / 'placement-sets'
    sets = store / 'sets'

    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError('duplicate key')
        return obj

    def read_identity(entry, *, pending):
        directory_fd = os.open(entry, _ROOT_OPEN_FLAGS | os.O_NOFOLLOW)
        try:
            fd = os.open('SET.json', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
        with os.fdopen(fd, 'rb') as stream:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > RECORDED_JSON_MAX_BYTES:
                raise ValueError(f'invalid SET.json in {entry}')
            data = json.load(stream, object_pairs_hook=unique)
        if (not isinstance(data, dict) or type(data.get('schema')) is not int or data['schema'] != 1
                or data.get('required_features') != [] or not re.fullmatch('[0-9a-f]{32}', data['set_xxh128'])
                or (not pending and data['set_xxh128'] != entry.name)
                or not re.fullmatch('[0-9a-f]{40}', data['revision'])):
            raise ValueError(f'unknown set identity in {entry}')
        revisions.add(data['revision'])
        if not pending:
            pinned.discard(entry.name)

    try:
        for directory in (builds, store, sets):
            try:
                mode = directory.lstat().st_mode
            except FileNotFoundError:
                if directory == sets and list(store.iterdir()):
                    raise ValueError('missing sets directory')
                return revisions
            if not stat.S_ISDIR(mode):
                raise ValueError(f'invalid directory {directory}')
        # All sets stay frozen during migration. A broken transaction must
        # also stop cleanup of checkout roots.
        pinned: set[str] = set()
        if _lstat_mode(store / 'ACTIVE.json') is not None:
            def read_pin(path):
                return json.loads(_read_regular_bytes_file(path), object_pairs_hook=unique)
            active = read_pin(store / 'ACTIVE.json')
            if (not isinstance(active, dict) or active['schema'] != 1
                    or active['phase'] not in ('prepare', 'commit', 'ready')
                    or not stat.S_ISDIR((store / 'releases').lstat().st_mode)):
                raise ValueError('invalid placement activation')
            tokens = [active['release']]
            if active['prior'] is not None:
                tokens.append(active['prior'])
            for token in tokens:
                if not re.fullmatch('[0-9a-f]{32}', token):
                    raise ValueError('invalid activation release name')
                release = read_pin(store / 'releases' / token)
                if (not isinstance(release, dict) or release['schema'] != 1
                        or not re.fullmatch('[0-9a-f]{32}', release['set'])):
                    raise ValueError('invalid activation release')
                pinned.add(release['set'])
        # _install writes SET.json last, then renames .pending-* to its key.
        # List sealed names afresh after staging so a concurrent rename cannot
        # hide the set between enumeration and opening its marker.
        pending = [entry for entry in sets.iterdir() if entry.name.startswith('.pending-')]
        for entry in pending:
            try:
                info = entry.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f'invalid pending directory {entry}')
            try:
                read_identity(entry, pending=True)
            except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError) as error:
                # A writer can still be emitting bytes. Once decoded, staging
                # must satisfy the same identity checks as a sealed set.
                age = max(0, int(time.time() - info.st_mtime))
                warn(f'incomplete pending placement set {entry} age={age}s: {error}')
        for entry in sets.iterdir():
            if entry.name.startswith('.pending-'):
                continue
            mode = entry.lstat().st_mode
            if stat.S_ISREG(mode) and re.fullmatch(r'\.[0-9a-f]{32}\.lock', entry.name):
                continue
            if not stat.S_ISDIR(mode) or not re.fullmatch('[0-9a-f]{32}', entry.name):
                raise ValueError(f'unsealed or unexpected set {entry}')
            read_identity(entry, pending=False)
        if pinned:
            raise ValueError('missing active, pending or previous placement set')
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as error:
        raise LivenessError(f'cannot establish frozen placement references ({store}): {error}') from error
    return revisions


def _sealed_slot_commits(builds_dir: Path) -> dict[str, str]:
    commits: dict[str, str] = {}
    if not _is_real_dir(builds_dir):
        return commits
    for meta in sorted(builds_dir.glob('*/slots/*/*/META.json')):
        identity = meta.parent / 'workspace/BUILD_IDENTITY.json'
        try:
            st = os.lstat(identity)
        except FileNotFoundError:
            continue
        except OSError as error:
            raise LivenessError(f'cannot stat sealed slot identity {identity}: {error}') from error
        if not stat.S_ISREG(st.st_mode):
            continue
        try:
            data = json.loads(identity.read_text(encoding='utf-8'))
            if not isinstance(data, dict):
                raise ValueError('not a JSON object')
            commit = data.get('commit')
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise LivenessError(f'unreadable or malformed sealed slot identity {identity}: {error}') from error
        if isinstance(commit, str) and len(commit) == 40:
            commits.setdefault(commit, str(meta.parent.relative_to(builds_dir)))
    return commits


def _match_sparkinfer_revision(
    entry: Path,
    active_sparkinfer_revs: set[str],
) -> str:
    """Protect build dirs matching an active or parity SparkInfer revision."""
    name_lower = entry.name.lower()
    for tok in _HEX_TOKEN_RE.findall(name_lower):
        for rev in active_sparkinfer_revs:
            if rev.startswith(tok):
                return f'active_sparkinfer_revision ({tok})'
    return ''


def _wip_instance_from_build_name(name: str) -> str:
    if name.startswith('wip-'):
        return name[len('wip-'):]
    if name.startswith('kache-helper-'):
        return name[len('kache-helper-'):]
    return ''


def _placement_symlink_recheck(entry: Path) -> str:
    """Re-verify entry is not a current/by-key symlink target in its placement store."""
    store_dir = entry.parent
    real_store = real(store_dir)
    current_link = store_dir / 'current'
    if current_link.is_symlink():
        resolved = real(current_link)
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
                if le.is_symlink() and real(le) == real(entry):
                    return f'symlink_target:{le.relative_to(store_dir)}'
        except OSError:
            continue
    return ''


def _evaluate_simple_item_policy(
    item_id: int | None,
    owners: list[str] | tuple[str, ...] | set[str],
    policy: dict,
    now: float,
) -> tuple[bool, str, str, bool]:
    """Simple Review #3045 rule shared by superseded WIP slots and commit-scoped source checkouts."""
    if item_id is None:
        return False, '', 'protected: no item_id', False
    if not policy.get('has_job_item_id', False):
        return False, '', 'protected: jobs table missing item_id', False
    if item_id in {int(x) for x in (policy.get('active_item_ids') or ()) if str(x).strip().isdigit()}:
        return False, '', f'protected: item has live job (item={item_id})', True

    owner_set = {str(o).strip().lower() for o in (owners or ()) if isinstance(o, str) and o.strip()}
    if item_owner := str((policy.get('item_owner_by_id') or {}).get(str(item_id)) or '').strip().lower():
        owner_set.add(item_owner)
    if policy.get('itemless_live_unknown_owner'):
        return False, '', 'protected: peer has live itemless job (unknown peer)', True
    itemless_peers = {str(p).strip().lower() for p in (policy.get('itemless_live_peers') or ()) if p}
    if itemless_peers:
        if not owner_set:
            return False, '', 'protected: peer has live itemless job (owner unknown)', True
        if matched := sorted(owner_set & itemless_peers):
            return False, '', f'protected: peer has live itemless job ({",".join(matched)})', True

    if item_id in {int(x) for x in (policy.get('closed_item_ids') or ()) if str(x).strip().isdigit()}:
        return True, 'closed', '', False
    if not policy.get('has_job_finished_at', False):
        return False, '', f'protected: item job history incomplete (item={item_id})', False
    if item_id in {int(x) for x in (policy.get('item_unparseable_job_ts') or ()) if str(x).strip().isdigit()}:
        return False, '', f'protected: item job history unparseable (item={item_id})', True
    last_end_raw = (policy.get('item_last_job_end_ts') or {}).get(str(item_id))
    if last_end_raw is not None and (age := now - float(last_end_raw)) < SUPERSEDED_ITEM_QUIET_SECS:
        return False, '', f'protected: item job ended <12h ago ({max(0.0, age) / 3600.0:.1f}h, item={item_id})', True
    return True, 'idle>=12h', '', False


def _read_regular_bytes_file(path: Path, *, max_bytes: int = 1 << 20) -> bytes:
    """Read raw bytes from a non-symlink regular file with bounded size."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | _O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > max_bytes:
            raise ValueError(f'non-regular or oversized file: {path}')
        with os.fdopen(fd, 'rb') as handle:
            fd = -1
            return handle.read()
    finally:
        if fd >= 0:
            os.close(fd)


def _read_regular_json_file(path: Path, *, max_bytes: int = 1 << 20) -> dict:
    data = json.loads(_read_regular_bytes_file(path, max_bytes=max_bytes).decode('utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'JSON root must be object: {path}')
    return data


def _list_real_subdirs(directory: Path) -> tuple[list[str], str]:
    """List non-hidden real subdirectories; fail closed on symlink or unreadable dir."""
    mode = _lstat_mode(directory)
    if mode is None:
        return [], ''
    if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
        return [], 'non_dir_or_symlink'
    try:
        entries = sorted(directory.iterdir())
    except OSError as error:
        return [], str(error)
    names: list[str] = []
    for child in entries:
        if child.name.startswith('.'):
            continue
        cmode = _lstat_mode(child)
        if cmode is None:
            continue
        if stat.S_ISLNK(cmode):
            return [], f'symlink:{child.name}'
        if stat.S_ISDIR(cmode):
            names.append(child.name)
    return names, ''


def _collect_clone_base_refs(
    builds_dir: Path,
) -> tuple[dict[tuple[str, str], list[tuple[str, str]]], dict[str, list[tuple[str, str]]], list[str]]:
    """Scan all surviving WIP slots' META.json for `cloned_from` bases (Review #3045 Finding 5)."""
    by_pair: dict[tuple[str, str], list[tuple[str, str]]] = {}
    by_slot: dict[str, list[tuple[str, str]]] = {}
    errors: list[str] = []
    if not _is_real_dir(builds_dir):
        return by_pair, by_slot, errors
    try:
        roots = [r for r in sorted(builds_dir.iterdir()) if r.name == 'wip' or r.name.startswith('wip-')]
    except OSError as error:
        return by_pair, by_slot, [f'unreadable builds dir: {error}']
    for root in roots:
        rmode = _lstat_mode(root)
        if rmode is None or stat.S_ISLNK(rmode) or not stat.S_ISDIR(rmode):
            continue
        inst = '' if root.name == 'wip' else _wip_instance_from_build_name(root.name)
        slot_names, serr = _list_real_subdirs(root / 'slots')
        if serr:
            errors.append(f'{root.name}/slots: {serr}')
            continue
        for slot in slot_names:
            meta_paths: list[Path] = []
            owner_meta = root / 'slot-owners' / f'{slot}.meta.json'
            if _lstat_mode(owner_meta) is not None:
                meta_paths.append(owner_meta)
            role_names, rerr = _list_real_subdirs(root / 'slots' / slot)
            if rerr:
                errors.append(f'{root.name}/slots/{slot}: {rerr}')
                continue
            for role in role_names:
                meta_path = root / 'slots' / slot / role / 'META.json'
                if _lstat_mode(meta_path) is not None:
                    meta_paths.append(meta_path)
            for meta_path in meta_paths:
                try:
                    raw_cf = _read_regular_json_file(meta_path).get('cloned_from')
                except (OSError, UnicodeDecodeError, ValueError) as error:
                    errors.append(f'unreadable {meta_path.name} in {root.name}/slots/{slot}: {error}')
                    continue
                if not isinstance(raw_cf, str) or not raw_cf.strip():
                    continue
                cf = raw_cf.strip()
                if ':' in cf:
                    ri, rs = (p.strip() for p in cf.split(':', 1))
                    if rs and (ri, rs) != (inst, slot):
                        by_pair.setdefault((ri, rs), []).append((inst, slot))
                else:
                    by_slot.setdefault(cf, []).append((inst, slot))
    return by_pair, by_slot, errors


def _clone_base_referrers(
    inst: str,
    slot: str,
    clone_refs: tuple,
    *,
    ignore_instances: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> tuple[list[tuple[str, str]], str]:
    """Return ``(referrers, scan_error)`` for ``(inst, slot)``, excluding self and ``ignore_instances``."""
    by_pair, by_slot, errors = clone_refs
    if errors:
        return [], f'protected: clone base scan failed ({errors[0]})'
    ignored = set(ignore_instances)
    refs: list[tuple[str, str]] = []
    for raw_ref in by_pair.get((inst, slot), ()):
        if isinstance(raw_ref, tuple):
            oi, os_ = raw_ref
        else:
            s_ref = str(raw_ref)
            oi, os_ = (s_ref.split(':', 1) if ':' in s_ref else ('', s_ref))
        if (oi, os_) == (inst, slot) or (oi and oi in ignored):
            continue
        refs.append((oi, os_))
    for oi, os_ in by_slot.get(slot, ()):
        if (oi, os_) == (inst, slot) or (oi and oi in ignored):
            continue
        refs.append((oi, os_))
    return refs, ''


def _clone_base_reason(
    inst: str,
    slot: str,
    clone_refs: tuple,
    *,
    ignore_instances: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> str:
    refs, scan_err = _clone_base_referrers(inst, slot, clone_refs, ignore_instances=ignore_instances)
    if scan_err:
        return scan_err
    labels = sorted({f'{oi}:{os_}' if oi else os_ for oi, os_ in refs})
    return f'protected: clone base (cloned_from:{",".join(labels[:4])})' if labels else ''


def _root_clone_base_reason(
    builds_dir: Path,
    inst: str,
    wip_slots_map: dict[str, list[str]],
    clone_refs: tuple,
    *,
    extra_ignore_instances: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> str:
    """Protect a whole wip_root only against EXTERNAL clone dependents (G2: ignore intra-root edges)."""
    ignore_insts = {inst, *extra_ignore_instances} if inst else set(extra_ignore_instances)
    disk_slots, _ = _list_real_subdirs(builds_dir / f'wip-{inst}' / 'slots') if inst else ([], '')
    for s in sorted(set(disk_slots) | set(wip_slots_map.get(inst, ()))):
        if reason := _clone_base_reason(inst, s, clone_refs, ignore_instances=ignore_insts):
            return reason
    return ''


def _root_clone_referrer_instances(
    builds_dir: Path,
    inst: str,
    wip_slots_map: dict[str, list[str]],
    clone_refs: tuple,
) -> tuple[set[str], bool]:
    """Return ``(external_referrer_instances, has_unscoped_or_error)`` for ``wip-<inst>``."""
    _by_pair, _by_slot, errors = clone_refs
    if errors:
        return set(), True
    ignore_insts = {inst} if inst else set()
    disk_slots, _ = _list_real_subdirs(builds_dir / f'wip-{inst}' / 'slots') if inst else ([], '')
    ext_insts: set[str] = set()
    has_unscoped = False
    for s in sorted(set(disk_slots) | set(wip_slots_map.get(inst, ()))):
        refs, err = _clone_base_referrers(inst, s, clone_refs, ignore_instances=ignore_insts)
        if err:
            return set(), True
        for oi, _os in refs:
            if not oi:
                has_unscoped = True
            else:
                ext_insts.add(oi)
    return ext_insts, has_unscoped


def _verify_sealed_successor(
    builds_dir: Path, old_inst: str, old_slot: str, succ_inst: str, succ_slot: str, expected_rev: str | None,
) -> tuple[bool, str, float]:
    """Verify successor slot exists and is validly sealed on this host; returns (ok, detail, newest_mtime)."""
    if not succ_slot or not _WIP_SLOT_NAME_RE.fullmatch(succ_slot) or (succ_inst and not _WIP_INST_NAME_RE.fullmatch(succ_inst)):
        return False, 'invalid_name', 0.0
    if (succ_inst, succ_slot) == (old_inst, old_slot):
        return False, 'self_reference', 0.0
    succ_root = builds_dir / (f'wip-{succ_inst}' if succ_inst else 'wip')
    succ_slot_dir = succ_root / 'slots' / succ_slot
    for p in (succ_root, succ_root / 'slots', succ_slot_dir):
        m = _lstat_mode(p)
        if m is None or stat.S_ISLNK(m) or not stat.S_ISDIR(m):
            return False, 'missing' if m is None else 'invalid_dir', 0.0
    try:
        newest_mtime = os.lstat(succ_slot_dir).st_mtime
    except OSError:
        return False, 'stat_failed', 0.0
    old_roles, old_err = _list_real_subdirs(builds_dir / (f'wip-{old_inst}' if old_inst else 'wip') / 'slots' / old_slot)
    succ_roles, succ_err = _list_real_subdirs(succ_slot_dir)
    if old_err or succ_err:
        return False, f'unreadable:{old_err or succ_err}', 0.0
    if old_roles:
        for role in old_roles:
            if role not in succ_roles:
                return False, f'missing_role:{role}', 0.0
        roles = old_roles
    elif succ_roles:
        roles = succ_roles
    else:
        return False, 'no_sealed_roles', 0.0
    for role in succ_roles:
        rdir = succ_slot_dir / role
        try:
            newest_mtime = max(newest_mtime, os.lstat(rdir).st_mtime)
        except OSError:
            return False, f'stat_failed:{role}', 0.0
        for fname in ('META.json', 'FINGERPRINT', 'SOURCE_SHA256SUMS'):
            fp = rdir / fname
            if _lstat_mode(fp) is not None:
                try:
                    st = os.lstat(fp)
                except OSError:
                    return False, f'stat_failed:{role}/{fname}', 0.0
                if not stat.S_ISREG(st.st_mode):
                    return False, f'invalid_seal_file:{role}/{fname}', 0.0
                newest_mtime = max(newest_mtime, st.st_mtime)
    for role in roles:
        rdir = succ_slot_dir / role
        try:
            meta_bytes = _read_regular_bytes_file(rdir / 'META.json')
            fp_text = _read_regular_bytes_file(rdir / 'FINGERPRINT', max_bytes=4096).decode('utf-8').strip()
            meta = json.loads(meta_bytes.decode('utf-8'))
        except (OSError, UnicodeDecodeError, ValueError):
            return False, f'missing_or_malformed_seal:{role}', 0.0
        if not isinstance(meta, dict) or hashlib.sha256(meta_bytes).hexdigest() != fp_text:
            return False, f'fingerprint_mismatch:{role}', 0.0
        if (meta.get('slot') and str(meta['slot']).strip() != succ_slot) or (
            succ_inst and meta.get('wip_instance') and str(meta['wip_instance']).strip() != succ_inst
        ):
            return False, f'identity_mismatch:{role}', 0.0
        if expected_rev:
            rev_file = rdir / 'workspace' / '.cuteafd-source-revision'
            actual_rev = ''
            if _lstat_mode(rev_file) is not None:
                try:
                    actual_rev = _read_regular_bytes_file(rev_file, max_bytes=4096).decode('utf-8').strip()
                except (OSError, UnicodeDecodeError, ValueError):
                    return False, f'unreadable_revision:{role}', 0.0
            if (actual_rev or str(meta.get('revision') or meta.get('source_revision') or '').strip()) != expected_rev:
                return False, f'revision_mismatch:{role}', 0.0
    return True, '', newest_mtime


def _evaluate_host_superseded_state(
    builds_dir: Path, superseded_wip_slots: list[dict], wip_slots_map: dict[str, list[str]], clone_refs: tuple,
    *, now: float, extra_block_reason: str = '',
    extra_clone_ignore: set[str] | frozenset[str] = frozenset(),
) -> tuple[dict[tuple[str, str], dict], dict[str, dict]]:
    """Combine coordinator superseded-slot policy with local successor seal, clone-base, and sibling checks."""
    slot_eval: dict[tuple[str, str], dict] = {}
    by_inst: dict[str, list[dict]] = {}
    for rec in superseded_wip_slots:
        if not isinstance(rec, dict) or not str(rec.get('slot') or '').strip():
            continue
        inst, slot = str(rec.get('wip_instance') or '').strip(), str(rec['slot']).strip()
        sb = rec.get('superseded_by') if isinstance(rec.get('superseded_by'), dict) else {}
        s_inst, s_slot = str(sb.get('wip_instance') or '').strip(), str(sb.get('slot') or '').strip()
        s_rev = str(sb.get('revision') or '').strip() or None
        item_state = str(rec.get('item_state') or '')
        item_closed = item_state == 'closed'
        ev = {
            'eligible': False, 'reason': '', 'protect_reason': '', 'hard_protect': False, 'item_closed': item_closed,
            'item_id': rec.get('item_id'), 'succ_inst': s_inst, 'succ_slot': s_slot, 'succ_rev': s_rev,
        }
        if rec.get('slot_active_reason'):
            ev['slot_active_reason'] = str(rec['slot_active_reason'])
        if clone_r := _clone_base_reason(inst, slot, clone_refs):
            ignore_for_root = ({inst} if inst else set()) | set(extra_clone_ignore)
            ext_clone_r = _clone_base_reason(inst, slot, clone_refs, ignore_instances=ignore_for_root)
            ev.update(protect_reason=clone_r, hard_protect=True)
            if inst and not ext_clone_r:
                # G2: Only an intra-root sibling (or exempted dead mutual-clone cycle member) clones
                # this slot; keep individual slot protected, while computing whole-root eligibility.
                ev['clone_intra_only'] = True
                if extra_block_reason:
                    ev.update(whole_root_protect_reason=f'protected: {extra_block_reason}', whole_root_hard_protect=True)
                elif not rec.get('policy_eligible'):
                    ev.update(
                        whole_root_protect_reason=str(rec.get('protect_reason') or 'protected: policy ineligible'),
                        whole_root_hard_protect=bool(rec.get('hard_protect')),
                    )
                else:
                    ok, detail, succ_mtime = _verify_sealed_successor(builds_dir, inst, slot, s_inst, s_slot, s_rev)
                    if not ok:
                        ev['whole_root_protect_reason'] = f'protected: successor unsealed ({detail})'
                    elif not item_closed and (age := now - succ_mtime) < SUPERSEDED_ITEM_QUIET_SECS:
                        ev.update(
                            whole_root_protect_reason=(
                                f'protected: successor sealed <12h ago ({max(0.0, age) / 3600.0:.1f}h, item={rec.get("item_id")})'
                            ),
                            whole_root_hard_protect=True,
                        )
                    else:
                        s_label = f'{s_inst}:{s_slot}' if s_inst else s_slot
                        ev.update(
                            whole_root_eligible=True,
                            whole_root_reason=f'superseded_by={s_label}, item={rec.get("item_id")} {item_state or "idle>=12h"}',
                        )
        elif extra_block_reason:
            ev.update(protect_reason=f'protected: {extra_block_reason}', hard_protect=True)
        elif not rec.get('policy_eligible'):
            ev.update(protect_reason=str(rec.get('protect_reason') or 'protected: policy ineligible'), hard_protect=bool(rec.get('hard_protect')))
        else:
            ok, detail, succ_mtime = _verify_sealed_successor(builds_dir, inst, slot, s_inst, s_slot, s_rev)
            if not ok:
                ev['protect_reason'] = f'protected: successor unsealed ({detail})'
            elif not item_closed and (age := now - succ_mtime) < SUPERSEDED_ITEM_QUIET_SECS:
                ev.update(
                    protect_reason=f'protected: successor sealed <12h ago ({max(0.0, age) / 3600.0:.1f}h, item={rec.get("item_id")})',
                    hard_protect=True,
                )
            else:
                s_label = f'{s_inst}:{s_slot}' if s_inst else s_slot
                ev.update(eligible=True, reason=f'superseded_by={s_label}, item={rec.get("item_id")} {item_state or "idle>=12h"}')
        slot_eval[(inst, slot)] = ev
        if inst:
            by_inst.setdefault(inst, []).append({**rec, '_eval': ev})

    inst_eval: dict[str, dict] = {}
    for inst, recs in by_inst.items():
        sup_slots = {str(r['slot']).strip() for r in recs}
        reg_slots = set(wip_slots_map.get(inst, ())) | sup_slots
        disk_slots, disk_err = _list_real_subdirs(builds_dir / f'wip-{inst}' / 'slots')
        unreg = sorted(set(disk_slots) - reg_slots)
        surv = sorted(reg_slots - sup_slots)
        res = {'eligible': False, 'reason': '', 'protect_reason': '', 'hard_protect': False,
               'item_closed': all(r['_eval']['item_closed'] for r in recs),
               'has_unregistered': bool(unreg or disk_err), 'has_surviving_registered': bool(surv)}
        hard = []
        for r in recs:
            ev_r = r['_eval']
            if ev_r.get('clone_intra_only') and not unreg and not surv and not disk_err:
                if ev_r.get('whole_root_hard_protect') and ev_r.get('whole_root_protect_reason'):
                    hard.append(ev_r['whole_root_protect_reason'])
            elif ev_r['hard_protect'] and ev_r['protect_reason']:
                hard.append(ev_r['protect_reason'])
        if rc := _root_clone_base_reason(
            builds_dir, inst, wip_slots_map, clone_refs,
            extra_ignore_instances=extra_clone_ignore,
        ):
            hard.insert(0, rc)
        if hard:
            res.update(protect_reason=hard[0], hard_protect=True)
        elif disk_err:
            res['protect_reason'] = f'protected: unreadable wip slots dir ({disk_err})'
        elif unreg:
            res['protect_reason'] = f'protected: unregistered sibling slot ({",".join(unreg[:4])})'
        elif surv:
            res['protect_reason'] = f'protected: surviving sibling slot ({",".join(surv[:4])})'
        else:
            inelig_reasons: list[tuple[str, bool]] = []
            ok_reasons: list[str] = []
            for r in recs:
                ev_r = r['_eval']
                if ev_r.get('clone_intra_only'):
                    if ev_r.get('whole_root_eligible'):
                        ok_reasons.append(str(ev_r.get('whole_root_reason') or 'superseded'))
                    else:
                        inelig_reasons.append((
                            str(ev_r.get('whole_root_protect_reason') or ev_r['protect_reason']),
                            bool(ev_r.get('whole_root_hard_protect')),
                        ))
                elif ev_r['eligible']:
                    ok_reasons.append(str(ev_r['reason']))
                else:
                    inelig_reasons.append((str(ev_r['protect_reason']), bool(ev_r['hard_protect'])))
            if inelig_reasons:
                res.update(protect_reason=inelig_reasons[0][0], hard_protect=any(hp for _, hp in inelig_reasons))
            else:
                res.update(eligible=True, reason=ok_reasons[0] if ok_reasons else 'superseded')
        inst_eval[inst] = res
    return slot_eval, inst_eval


def _scan_active_wip_cards_locks(builds_dir: Path, held_inodes: set[int]) -> tuple[list[dict], str]:
    """Read held builds/<task>/.wip-cards.lock files into active_refs (fail closed if unreadable)."""
    refs: list[dict] = []
    scan_err = ''
    if not _is_real_dir(builds_dir):
        return refs, scan_err
    for task_dir in sorted(builds_dir.iterdir()):
        if task_dir.name in PROTECTED_BUILD_STORES or task_dir.name.startswith('wip-'):
            continue
        mode = _lstat_mode(task_dir)
        if mode is None or stat.S_ISLNK(mode) or not stat.S_ISDIR(mode) or _lstat_mode(task_dir / WIP_CARDS_LOCK) is None:
            continue
        try:
            tfd = os.open(task_dir, _PATH_DIR_OPEN_FLAGS)
        except OSError:
            continue
        try:
            if not _probe_flock_at(tfd, WIP_CARDS_LOCK, held_inodes, label=f'{task_dir.name}/{WIP_CARDS_LOCK}'):
                continue
        finally:
            os.close(tfd)
        paths, tokens, text = [str(task_dir)], [task_dir.name], ''
        try:
            meta = _read_regular_json_file(task_dir / WIP_CARDS_LOCK, max_bytes=262144)
            if isinstance(meta.get('task'), str) and meta['task'].strip():
                tokens.append(meta['task'].strip())
            text = str(meta.get('command') or '')
            for arm in (meta.get('arms') or {}).values() if isinstance(meta.get('arms'), dict) else ():
                if isinstance(arm, dict):
                    tokens.extend(str(arm[k]).strip() for k in ('wip_instance', 'instance', 'slot') if isinstance(arm.get(k), str) and arm[k].strip())
                    paths.extend(str(arm[k]).strip() for k in ('repo', 'source', 'source_dir', 'root') if isinstance(arm.get(k), str) and arm[k].strip())
        except (OSError, UnicodeDecodeError, ValueError):
            scan_err = scan_err or f'unreadable held {task_dir.name}/{WIP_CARDS_LOCK}'
        refs.append({'label': f'active_wip_cards_lock:{task_dir.name}', 'paths': list(dict.fromkeys(paths)),
                     'tokens': list(dict.fromkeys(tokens)), 'text': text, 'match_ancestors': True})
    return refs, scan_err


def _run_git(args: list[str], *, cwd: Path | None = None, timeout: int = 15) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(
            ['git', *args], cwd=str(cwd) if cwd else None, capture_output=True, text=True,
            timeout=timeout, env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'},
        )
    except (OSError, subprocess.SubprocessError):
        return None


def _is_ignored_pycache_entry(repo_dir: Path, raw_path: str) -> bool:
    """Return True iff an ignored git-status path is strictly a __pycache__/ dir or __pycache__/*.py[co]."""
    if not raw_path or raw_path.startswith('/') or '\x00' in raw_path:
        return False
    is_dir = raw_path.endswith('/')
    parts = Path(raw_path.rstrip('/')).parts
    if not parts or any(p in ('', '.', '..') for p in parts):
        return False
    cur = repo_dir
    for part in parts:
        cur = cur / part
        if cur.is_symlink():
            return False
    if is_dir:
        if parts[-1] != '__pycache__' or not cur.is_dir():
            return False
        try:
            for child in cur.iterdir():
                cst = os.lstat(child)
                if stat.S_ISLNK(cst.st_mode) or not stat.S_ISREG(cst.st_mode) or not child.name.endswith(('.pyc', '.pyo')):
                    return False
        except OSError:
            return False
        return True
    return len(parts) >= 2 and parts[-2] == '__pycache__' and parts[-1].endswith(('.pyc', '.pyo'))


def _git_status_clean_except_pycache(repo_dir: Path, *, check_submodules: bool = False) -> bool:
    args = ['status', '--porcelain', '-z', '--ignored=matching', '--untracked-files=all']
    if check_submodules:
        args.append('--ignore-submodules=none')
    st = _run_git(args, cwd=repo_dir)
    if not st or st.returncode != 0:
        return False
    for entry in st.stdout.split('\x00'):
        if not entry:
            continue
        if not entry.startswith('!! ') or not _is_ignored_pycache_entry(repo_dir, entry[3:]):
            return False
    return True


def _inspect_commit_scoped_source_checkout(checkout: Path, expected_sha12: str) -> tuple[bool, str, dict]:
    """Verify commit-scoped checkout is detached at exact sha12, ref-reachable, unlocked, and completely clean."""
    cmode, gmode = _lstat_mode(checkout), _lstat_mode(checkout / '.git')
    if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
        return False, 'protected: invalid source checkout dir', {}
    if gmode is None or stat.S_ISLNK(gmode) or not (stat.S_ISREG(gmode) or stat.S_ISDIR(gmode)):
        return False, 'protected: missing or invalid .git', {}
    top = _run_git(['rev-parse', '--show-toplevel'], cwd=checkout)
    if not top or top.returncode != 0 or Path(os.path.realpath(top.stdout.strip())) != real(checkout):
        return False, 'protected: git toplevel mismatch', {}
    sym = _run_git(['symbolic-ref', '-q', 'HEAD'], cwd=checkout)
    if not sym or sym.returncode == 0:
        return False, f'protected: git checkout on branch ({sym.stdout.strip()})' if sym else 'protected: git symbolic-ref failed', {}
    head = _run_git(['rev-parse', '--verify', 'HEAD^{commit}'], cwd=checkout)
    head_sha = head.stdout.strip().lower() if head and head.returncode == 0 else ''
    if not _SHA40_LOWER_RE.fullmatch(head_sha) or not head_sha.startswith(expected_sha12):
        return False, f'protected: git HEAD {head_sha[:12] or "unreadable"} does not match folder sha {expected_sha12}', {}
    gd = _run_git(['rev-parse', '--path-format=absolute', '--git-dir'], cwd=checkout)
    cd = _run_git(['rev-parse', '--path-format=absolute', '--git-common-dir'], cwd=checkout)
    if not gd or not cd or gd.returncode != 0 or cd.returncode != 0 or not Path(cd.stdout.strip()).is_dir():
        return False, 'protected: git dir resolution failed', {}
    git_dir, common_dir = Path(gd.stdout.strip()), Path(cd.stdout.strip())
    if (git_dir / 'locked').exists():
        return False, 'protected: git worktree locked', {}
    ref = _run_git(['--git-dir', str(common_dir), 'for-each-ref', '--contains', head_sha, '--count=1', '--format=%(refname)'])
    if not ref or ref.returncode != 0 or not ref.stdout.strip():
        return False, f'protected: git commit {head_sha[:12]} not reachable from any ref', {}
    if not _git_status_clean_except_pycache(checkout, check_submodules=True):
        return False, 'protected: git working tree dirty or has untracked/ignored files', {}
    sm = _run_git(['submodule', 'status', '--recursive'], cwd=checkout)
    if not sm or sm.returncode != 0:
        return False, 'protected: git submodule status failed', {}
    for line in sm.stdout.splitlines():
        if not line or line[0] == '-':
            continue
        parts = line[1:].split()
        if line[0] != ' ' or len(parts) < 2:
            return False, 'protected: git submodule diverged or conflicted', {}
        sub = checkout / parts[1]
        if _lstat_mode(sub) is None or sub.is_symlink() or not inside(real(sub), real(checkout)):
            return False, f'protected: invalid git submodule path ({parts[1]})', {}
        if not _git_status_clean_except_pycache(sub):
            return False, f'protected: git submodule dirty or has ignored files ({parts[1]})', {}
    return True, '', {
        'head_sha': head_sha, 'is_linked_worktree': stat.S_ISREG(gmode) and real(git_dir) != real(common_dir),
        'git_common_dir': str(common_dir),
    }


def _prune_git_worktree(common_dir: str) -> str:
    if not common_dir or not Path(common_dir).is_dir():
        return ''
    res = _run_git(['--git-dir', common_dir, 'worktree', 'prune'], timeout=30)
    return '' if (res and res.returncode == 0) else f'git worktree prune failed for {common_dir}'


def _inspect_task_build_jsons(
    task_dir: Path, checkout: Path, arm: str, sha12: str, slot_attribution: dict[str, dict],
) -> tuple[str, bool, set[int], set[str]]:
    """Inspect builds/<task>/build-*.json and plan.json for unsealed/active refs and item attribution."""
    item_ids, owners, is_active = set(), set(), False
    c_keys = {os.path.normpath(str(checkout)), str(real(checkout))}

    def _absorb(rec: dict) -> None:
        raw = rec.get('item_id')
        if raw is not None and not isinstance(raw, bool) and str(raw).strip().isdigit() and int(str(raw).strip()) > 0:
            item_ids.add(int(str(raw).strip()))
        if isinstance(rec.get('owner'), str) and rec['owner'].strip():
            owners.add(rec['owner'].strip().lower())
        inst, slot = str(rec.get('wip_instance') or rec.get('instance') or '').strip(), str(rec.get('slot') or '').strip()
        if slot and isinstance(sat := slot_attribution.get(f'{inst}:{slot}'), dict):
            if sat.get('item_id') is not None:
                item_ids.add(int(sat['item_id']))
            owners.update(str(o).strip().lower() for o in (sat.get('owners') or ()) if o)

    def _matches(rec: dict, is_arm: bool) -> bool:
        for k in ('source', 'source_dir', 'repo'):
            v = rec.get(k)
            if isinstance(v, str) and v.strip() and (
                os.path.normpath(v.strip()) in c_keys or str(real(Path(v.strip()))) in c_keys
            ):
                return True
        return is_arm and str(rec.get('revision') or '').strip().lower().startswith(sha12)

    try:
        entries = sorted(task_dir.iterdir())
    except OSError as error:
        return f'protected: unreadable task dir ({error})', False, item_ids, owners
    for p in entries:
        is_bj, is_pj = p.name.startswith('build-') and p.name.endswith('.json'), p.name == 'plan.json'
        if not (is_bj or is_pj):
            continue
        try:
            data = _read_regular_json_file(p)
        except (OSError, UnicodeDecodeError, ValueError) as error:
            return f'protected: unreadable {p.name} ({error})', False, item_ids, owners
        _absorb(data)
        if is_bj and _matches(data, p.name == f'build-{arm}.json'):
            if data.get('sealed') is not True:
                return f'protected: build-json unsealed ({p.name})', True, item_ids, owners
            is_active = True
        elif is_pj and isinstance(data.get('arms'), dict):
            for av in data['arms'].values():
                if isinstance(av, dict):
                    _absorb(av)
                    if _matches(av, False):
                        is_active = True
    return '', is_active, item_ids, owners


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
    unknown_partial_procs: list[dict] | None = None,
    wip_liveness_block_reasons: list[str] | None = None,
    wip_liveness_blocks: list[dict] | None = None,
    wip_slot_item_ids: dict[str, list[int]] | None = None,
    active_item_ids: set[int] | frozenset[int] = frozenset(),
    superseded_inst_info: dict | None = None,
    now: float,
) -> tuple[list[str], set[int]]:
    """Return (protection_reasons, verified_idle_pids) for a WIP container (empty reasons => reclaimable)."""
    reasons: list[str] = []
    idle_pids: set[int] = set()
    early_reclaim = bool(superseded_inst_info and superseded_inst_info.get('eligible'))
    early_open = early_reclaim and not bool(superseded_inst_info.get('item_closed'))
    if superseded_inst_info and superseded_inst_info.get('hard_protect') and superseded_inst_info.get('protect_reason'):
        reasons.append(str(superseded_inst_info['protect_reason']))

    effective_blocks: list[dict] = list(wip_liveness_blocks or ())
    if not effective_blocks and wip_liveness_block_reasons:
        effective_blocks = [{'reason': r, 'item_id': None} for r in wip_liveness_block_reasons]
    scoped_block_reasons = _wip_liveness_blocks_for_instance(
        c.wip_instance,
        effective_blocks,
        wip_slot_item_ids=wip_slot_item_ids,
        active_item_ids=active_item_ids,
    )
    if scoped_block_reasons:
        reasons.extend(scoped_block_reasons)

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

    if unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:4])
        reasons.append(f'unreadable_user_procs_fail_closed:{sample}')

    activity_ts = max(c.created_ts, c.started_ts, c.finished_ts)
    if activity_ts <= 0:
        reasons.append('unparseable_container_timestamp')
    elif not early_reclaim and activity_ts >= cutoff:
        reasons.append('within_grace_window')
    elif early_open and (age := now - activity_ts) < SUPERSEDED_ITEM_QUIET_SECS:
        reasons.append(f'protected: container active <12h ago ({max(0.0, age) / 3600.0:.1f}h)')

    if c.wip_mount is not None and c.wip_mount.exists():
        bpath = _find_busy_path(c.wip_mount, busy_paths, ignore_pids=idle_pids)
        if bpath is not None:
            reasons.append(f'wip_mount_in_use_by_process:{bpath}')
        if not reasons:
            newest, _alloc, inodes, scan_err = _scan_tree_cached(
                c.wip_mount,
                cutoff,
                stop_early=not early_reclaim,
                scan_cache=scan_cache,
                cache_cutoff=cutoff,
                watch_inodes=held_inodes,
            )
            if scan_err:
                reasons.append(f'wip_mount_scan_failed:{scan_err}')
            elif not early_reclaim and newest >= cutoff:
                reasons.append('wip_mount_recently_modified')
            elif early_open and (age := now - newest) < SUPERSEDED_ITEM_QUIET_SECS:
                reasons.append(f'protected: slot modified <12h ago ({max(0.0, age) / 3600.0:.1f}h)')
            if inodes & held_inodes:
                reasons.append('wip_mount_holds_locked_file')

    for m_src, _dst in c.mounts:
        if cache_root.exists() and inside(m_src, real(cache_root)):
            pin_r = _pin_reason_for_path(m_src, pins)
            if pin_r:
                reasons.append(pin_r)
                break
    if c.wip_instance:
        for rel in (f'builds/wip-{c.wip_instance}', f'wip-run/{c.wip_instance}'):
            pin_r = _pin_reason_for_rel(rel, pins)
            if pin_r and pin_r not in reasons:
                reasons.append(pin_r)

    if not early_reclaim and c.wip_instance and c.wip_instance in recent_wip_instances:
        reasons.append(f'recent_wip_slot:{c.wip_instance}')
    if c.wip_instance and c.wip_instance in active_wip_instances:
        reasons.append(f'active_wip_slot:{c.wip_instance}')

    builds_dir = (real(cache_root) / 'builds') if cache_root.exists() else None
    wip_lock_r = _probe_wip_build_locks(
        builds_dir, c.wip_mount, c.wip_instance, held_inodes, cutoff, check_mtime=not early_reclaim,
    )
    if wip_lock_r:
        reasons.append(wip_lock_r)

    slot_tokens = tuple(wip_slots_map.get(c.wip_instance, ())) if c.wip_instance else ()
    check_tokens = tuple(t for t in (c.name, c.wip_instance, f'wip-{c.wip_instance}' if c.wip_instance else '', *slot_tokens) if t)
    eff_refs = (
        [r for r in active_refs if r.get('label') != f'wip_slot:recent({c.wip_instance})']
        if (early_reclaim and c.wip_instance)
        else active_refs
    )
    reasons.extend(_active_ref_reasons(
        eff_refs,
        full_path=str(c.wip_mount) if c.wip_mount else '',
        rel_path=f'builds/wip-{c.wip_instance}' if c.wip_instance else '',
        tokens=check_tokens,
        ignore_pids=idle_pids,
    ))
    if reasons and superseded_inst_info and not early_reclaim:
        pr = str(superseded_inst_info.get('protect_reason') or '')
        if pr and pr not in reasons:
            reasons.append(pr)
    return reasons, idle_pids


def _evaluate_golden_container(
    c: ContainerInfo,
    *,
    now: float,
    older_hours: float,
    pins: list[PinEntry],
    active_refs: list[dict],
    cache_root: Path,
    unknown_partial_procs: list[dict] | None = None,
    wip_liveness_block_reasons: list[str] | None = None,
    wip_liveness_blocks: list[dict] | None = None,
    open_item_ids: set[int] | frozenset[int] = frozenset(),
) -> list[str]:
    """Evaluate a ``golden-*`` container for removal (G4: strictly EXITED >= 48h, unpinned, unreferenced)."""
    reasons: list[str] = []
    if c.running or c.paused or c.restarting or c.status.strip().lower() != 'exited':
        reasons.append(f'golden_container_not_exited:{c.status}')

    effective_blocks: list[dict] = list(wip_liveness_blocks or ())
    if not effective_blocks and wip_liveness_block_reasons:
        effective_blocks = [{'reason': r, 'item_id': None} for r in wip_liveness_block_reasons]
    if effective_blocks:
        reasons.extend(_wip_liveness_blocks_for_instance('', effective_blocks))

    if unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:4])
        reasons.append(f'unreadable_user_procs_fail_closed:{sample}')

    golden_min_hours = max(float(older_hours), GOLDEN_CONTAINER_MIN_AGE_HOURS)
    golden_cutoff = now - golden_min_hours * 3600.0
    activity_ts = max(c.created_ts, c.started_ts, c.finished_ts)
    if activity_ts <= 0:
        reasons.append('unparseable_container_timestamp')
    elif activity_ts >= golden_cutoff:
        reasons.append(f'within_golden_grace_window:min_{golden_min_hours:g}h')

    for m_src, _dst in c.mounts:
        if cache_root.exists() and inside(m_src, real(cache_root)):
            pin_r = _pin_reason_for_path(m_src, pins)
            if pin_r:
                reasons.append(pin_r)
                break
    open_r = _matching_open_item_reason(c.name, open_item_ids)
    if open_r:
        reasons.append(open_r)
    check_tokens = tuple(t for t in (c.name, c.golden_slug) if t)
    reasons.extend(_active_ref_reasons(active_refs, tokens=check_tokens))
    return list(dict.fromkeys(reasons))


_CONTAINER_ABS_PATH_RE = re.compile(r'/(?:[^\s\'"=:,;()<>|&`]+/)*[^\s\'"=:,;()<>|&`]+')
_CONTAINER_REL_TOKEN_SPLIT_RE = re.compile(r'[\s\'"`:,;()<>|&]+')


def _container_is_active(c: ContainerInfo) -> bool:
    """True for running, paused, restarting, or created containers (blanket broad-mount protection applies)."""
    status = c.status.strip().lower()
    return bool(c.running or c.paused or c.restarting or status in ('created', 'running', 'paused', 'restarting'))


def _unpack_mount_entry(entry) -> tuple[Path, str, bool]:
    """Unpack (src, cname) or (src, cname, is_active); missing running state fails closed as active."""
    if len(entry) >= 3:
        return entry[0], entry[1], bool(entry[2])
    return entry[0], entry[1], True


def _normalize_container_dst(dst: str) -> str:
    """Normalize an absolute POSIX container path ('/' stays '/', '//' and trailing '/' stripped)."""
    norm = posixpath.normpath(dst)
    if norm.startswith('//'):
        norm = '/' + norm.lstrip('/')
    return norm


def _broad_mount_roots(cache_root: Path | None) -> tuple[Path, ...]:
    """Canonical broad container parent roots whose mounts do not name a specific child entry (#805).

    For STOPPED containers only (not running, paused, restarting, or created), a mount at or
    above ``cache_root`` (e.g. repo root, ``peerswarm.state``, ``caches``) or of ``caches/builds``
    itself does not blanket-protect unrelated entries; specific mounts and WorkingDir/Entrypoint/
    Cmd/Env references stay protected. Active (running/paused/restarting/created) containers keep
    full blanket protection on all broad mounts because host ``/proc`` cannot observe
    container-namespace paths.
    """
    if cache_root is None:
        return ()
    real_root = real(cache_root)
    return (real_root, real_root / 'builds')


def _is_broad_mount(src: Path, broad_roots: tuple[Path, ...]) -> bool:
    return any(inside(root, src) for root in broad_roots)


def _filter_mounts_for_cache_root(
    surviving_mounts: list[tuple[Path, str] | tuple[Path, str, bool]],
    cache_root: Path | None,
    *,
    extra_roots: tuple[Path, ...] = (),
) -> list[tuple[Path, str, bool]]:
    """Deduplicate protecting mounts by source path, dropping broad mounts ONLY for stopped containers."""
    real_root = real(cache_root) if cache_root is not None else None
    broad_roots = _broad_mount_roots(real_root) if real_root is not None else ()
    all_scope_roots = tuple(dict.fromkeys(
        ([real_root] if real_root is not None else []) + [real(r) for r in extra_roots if r is not None]
    ))
    out: list[tuple[Path, str, bool]] = []
    seen: dict[Path, int] = {}
    for entry in surviving_mounts:
        src, cname, is_active = _unpack_mount_entry(entry)
        rsrc = real(src)
        is_broad = bool(broad_roots and _is_broad_mount(rsrc, broad_roots))
        if is_broad and not is_active:
            continue
        if not is_broad and all_scope_roots and not any(related(rsrc, sr) for sr in all_scope_roots):
            continue
        if rsrc in seen:
            prev_idx = seen[rsrc]
            # Preserve active=True if any container mounting this exact source is active!
            if is_active and not out[prev_idx][2]:
                out[prev_idx] = (rsrc, cname, True)
            continue
        seen[rsrc] = len(out)
        out.append((rsrc, cname, is_active))
    return out


def _extract_container_broad_mount_refs(
    containers: list[ContainerInfo],
    cache_root: Path,
    *,
    extra_roots: tuple[Path, ...] = (),
) -> list[dict]:
    """Extract specific non-broad cache paths from containers' WorkingDir/entrypoint/cmd/env (#805).

    Translates container-side subpaths under broad mount destinations (including ``/`` and trailing
    slashes, longest-destination-first) back to host paths under ``cache_root`` (or ``extra_roots``),
    resolves relative entrypoint/cmd arguments against ``WorkingDir`` when ``WorkingDir`` sits under
    a broad mount or scope root, and captures direct host paths while skipping broad roots themselves.
    """
    if not containers or not cache_root.exists():
        return []
    real_root = real(cache_root)
    broad_roots = _broad_mount_roots(real_root)
    scope_roots = tuple(dict.fromkeys(
        [real_root] + [real(r) for r in extra_roots if r is not None and r.exists()]
    ))
    refs: list[dict] = []
    for c in containers:
        c_active = _container_is_active(c)
        broad_mounts = sorted(
            (
                (src, _normalize_container_dst(dst))
                for src, dst in c.mounts
                if (
                    _is_broad_mount(src, broad_roots)
                    or any(inside(sr, src) for sr in scope_roots)
                )
                and dst.startswith('/')
            ),
            key=lambda item: (0 if item[1] == '/' else len(item[1])),
            reverse=True,
        )
        found_paths: set[str] = set()

        def _in_tracked_scope(p: Path) -> bool:
            if _is_broad_mount(p, broad_roots):
                return False
            return any(inside(p, sr) and p != sr for sr in scope_roots)

        def _map_container_path(raw_path: str) -> None:
            if not raw_path or not raw_path.startswith('/'):
                return
            norm = _normalize_container_dst(raw_path)
            if not norm.startswith('/'):
                return
            p = real(Path(norm))
            if _in_tracked_scope(p):
                found_paths.add(os.fspath(p))
            for src, dst in broad_mounts:
                if dst == '/':
                    sub = norm[1:]
                elif norm == dst:
                    sub = ''
                elif norm.startswith(dst + '/'):
                    sub = norm[len(dst) + 1:]
                else:
                    continue
                if sub and sub != '..' and not sub.startswith('../') and '/../' not in sub:
                    mapped = real(src / sub)
                    if _in_tracked_scope(mapped):
                        found_paths.add(os.fspath(mapped))
                break

        wd_norm = _normalize_container_dst(c.working_dir) if c.working_dir.startswith('/') else ''
        wd_in_scope = False
        if wd_norm:
            _map_container_path(wd_norm)
            wd_real = real(Path(wd_norm))
            if any(inside(wd_real, sr) for sr in scope_roots) or _is_broad_mount(wd_real, broad_roots):
                wd_in_scope = True
            else:
                for _src, dst in broad_mounts:
                    if dst == '/' or wd_norm == dst or wd_norm.startswith(dst + '/'):
                        wd_in_scope = True
                        break

        arg_texts: list[str] = []
        if c.entrypoint:
            arg_texts.extend(c.entrypoint)
        if c.cmd:
            arg_texts.extend(c.cmd)
        all_texts = list(arg_texts)
        if c.env:
            all_texts.extend(c.env.values())

        for raw_text in all_texts:
            if not raw_text or '/' not in raw_text:
                continue
            for raw_tok in _CONTAINER_ABS_PATH_RE.findall(raw_text):
                _map_container_path(raw_tok)

        if wd_in_scope and arg_texts:
            for raw_text in arg_texts:
                if not raw_text:
                    continue
                for piece in _CONTAINER_REL_TOKEN_SPLIT_RE.split(raw_text):
                    if not piece:
                        continue
                    candidates_tok = [piece]
                    if '=' in piece:
                        _, rhs = piece.split('=', 1)
                        if rhs:
                            candidates_tok.append(rhs)
                    for tok in candidates_tok:
                        if not tok or tok.startswith('/') or tok.startswith('-'):
                            continue
                        if tok in ('.', '..') or '$' in tok:
                            continue
                        _map_container_path(posixpath.join(wd_norm, tok))

        if found_paths:
            refs.append({
                'label': f'container_cmd_env:{c.name}',
                'paths': sorted(found_paths),
                'tokens': (),
                'text': '',
                'match_ancestors': True,
                'container_active': c_active,
            })
    return refs


def _live_docker_protection_snapshot(
    cache_root: Path,
    *,
    docker_bin: str = 'docker',
    require_docker: bool = True,
    return_wip_instances: bool = False,
    extra_roots: tuple[Path, ...] = (),
):
    """Single live Docker snapshot returning (filtered_protecting_mounts, container_cmd_env_refs, error)
    (or a 4-tuple adding surviving_wip_instances when ``return_wip_instances=True``)."""
    _, containers, err = _inspect_containers(
        docker_bin=docker_bin, require_docker=require_docker,
    )
    if containers is None:
        return (None, [], err, {}) if return_wip_instances else (None, [], err)
    raw_mounts = [
        (src, c.name, _container_is_active(c))
        for c in containers
        for src, _dst in c.mounts
    ]
    filtered = _filter_mounts_for_cache_root(raw_mounts, cache_root, extra_roots=extra_roots)
    refs = _extract_container_broad_mount_refs(containers, cache_root, extra_roots=extra_roots)
    if return_wip_instances:
        wip_insts: dict[str, list[str]] = {}
        for c in containers:
            if c.is_wip and c.wip_instance:
                wip_insts.setdefault(c.wip_instance, []).append(c.name)
        return filtered, refs, '', wip_insts
    return filtered, refs, ''


def _mount_protection_reason(
    target: Path,
    surviving_mounts: list[tuple[Path, str] | tuple[Path, str, bool]],
    *,
    store_only_parent: Path | None = None,
    broad_roots: tuple[Path, ...] = (),
    active_only: bool = False,
) -> str:
    for entry in surviving_mounts:
        src, cname, is_active = _unpack_mount_entry(entry)
        if active_only and not is_active:
            continue
        if not is_active and broad_roots and _is_broad_mount(src, broad_roots):
            continue
        if store_only_parent is not None:
            if src == store_only_parent or inside(src, target):
                return f'mounted_by_container:{cname} ({src})'
        else:
            if related(target, src):
                return f'mounted_by_container:{cname} ({src})'
    return ''


def _surviving_wip_instance_reason(
    kind: str,
    wip_instance: str,
    surviving_wip_instances: dict[str, list[str]] | None,
) -> str:
    """Protect a WIP build root or wip-run layout whenever a surviving WIP container owns the same instance."""
    if not wip_instance or kind not in ('wip_root', 'wip_run') or not surviving_wip_instances:
        return ''
    cnames = sorted(set(surviving_wip_instances.get(wip_instance) or ()))
    if cnames:
        return f'surviving_wip_container:{",".join(cnames)}'
    return ''


def _reclaimable_container_deps(
    target: Path,
    kind: str,
    wip_instance: str,
    reclaimable_instances: dict[str, list[tuple[str, str]]] | None,
    reclaimable_mounts: dict[Path, list[tuple[str, str, bool]]] | None,
    *,
    store_only_parent: Path | None = None,
    broad_roots: tuple[Path, ...] = (),
) -> list[tuple[str, str]]:
    """Return sorted unique ``(container_id, container_name)`` pairs whose removal unlocks ``target``."""
    deps: dict[str, str] = {}
    if wip_instance and kind in ('wip_root', 'wip_slot', 'wip_run') and reclaimable_instances:
        for cid, cname in (reclaimable_instances.get(wip_instance) or ()):
            deps.setdefault(cid, cname)
    if reclaimable_mounts:
        for src, entries in reclaimable_mounts.items():
            is_broad = bool(broad_roots and _is_broad_mount(src, broad_roots))
            eligible: list[tuple[str, str]] = []
            for cid, cname, was_active in entries:
                if is_broad and not was_active:
                    continue
                eligible.append((cid, cname))
            if not eligible:
                continue
            matched = (
                (src == store_only_parent or inside(src, target))
                if store_only_parent is not None
                else related(target, src)
            )
            if matched:
                for cid, cname in eligible:
                    deps.setdefault(cid, cname)
    return sorted(deps.items(), key=lambda item: (item[1], item[0]))


def _deferred_container_reason(
    target: Path,
    kind: str,
    wip_instance: str,
    deferred_wip_instances: dict[str, list[str]] | None,
    deferred_wip_mounts: dict[Path, list[str] | list[tuple[str, bool]]] | None,
    *,
    store_only_parent: Path | None = None,
    broad_roots: tuple[Path, ...] = (),
) -> str:
    """Defer removing a WIP build root, wip-run layout, or mounted path in the same run its container is removed."""
    cnames: set[str] = set()
    if wip_instance and kind in ('wip_root', 'wip_slot', 'wip_run') and deferred_wip_instances:
        cnames.update(deferred_wip_instances.get(wip_instance) or ())
    if deferred_wip_mounts:
        for src, entries in deferred_wip_mounts.items():
            is_broad = bool(broad_roots and _is_broad_mount(src, broad_roots))
            eligible_names: list[str] = []
            for item in entries:
                if isinstance(item, tuple):
                    cname, was_active = item[0], bool(item[1])
                else:
                    cname, was_active = str(item), True  # fail closed if running state unspecified
                if is_broad and not was_active:
                    continue
                eligible_names.append(cname)
            if not eligible_names:
                continue
            matched = (
                (src == store_only_parent or inside(src, target))
                if store_only_parent is not None
                else related(target, src)
            )
            if matched:
                cnames.update(eligible_names)
    if cnames:
        return f'container_removed_this_run_defer_root:{",".join(sorted(cnames))}'
    return ''


def _resolve_remote_worktree_extra_roots(
    raw_roots: tuple[Path, ...] | list[Path],
    *,
    real_root: Path,
    state_root: Path | None = None,
    real_tmp_root: Path | None = None,
    real_var_tmp_root: Path | None = None,
) -> list[Path]:
    """Validate and resolve explicit remote_nogit_gc_roots (G13a) without aliasing system/cache/state roots."""
    forbidden_exact: set[Path] = {Path('/'), Path('/tmp'), Path('/var/tmp')}
    try:
        forbidden_exact.add(real(Path.home()))
    except OSError:
        pass
    for extra_forbid in (real_tmp_root, real_var_tmp_root):
        if extra_forbid is not None:
            forbidden_exact.add(extra_forbid)
    resolved: list[Path] = []
    seen: set[Path] = set()
    for raw in raw_roots:
        if raw is None:
            continue
        p = Path(raw).expanduser()
        if not p.is_absolute() or '..' in p.parts:
            continue
        if not _is_real_dir(p):
            continue
        rw = real(p)
        if rw in seen or rw in forbidden_exact:
            continue
        if rw == real_root or related(rw, real_root):
            continue
        if state_root is not None and (rw == state_root or related(rw, state_root)):
            continue
        seen.add(rw)
        resolved.append(rw)
    return resolved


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
    surviving_wip_instances: dict[str, list[str]] | None = None,
    reclaimable_container_instances: dict[str, list[tuple[str, str]]] | None = None,
    reclaimable_container_mounts: dict[Path, list[tuple[str, str, bool]]] | None = None,
    deferred_wip_instances: dict[str, list[str]] | None = None,
    deferred_wip_mounts: dict[Path, list[str]] | None = None,
    busy_paths: dict[Path, set[int]],
    ignore_busy_pids: set[int] | None = None,
    held_inodes: set[int],
    recent_wip_instances: set[str],
    active_wip_instances: set[str],
    wip_slots_map: dict[str, list[str]],
    active_refs: list[dict],
    active_sparkinfer_revs: set[str],
    scan_cache: dict[Path, tuple[float, int, set[int], str]] | None = None,
    unknown_partial_procs: list[dict] | None = None,
    wip_liveness_block_reasons: list[str] | None = None,
    wip_liveness_blocks: list[dict] | None = None,
    wip_slot_item_ids: dict[str, list[int]] | None = None,
    active_item_ids: set[int] | frozenset[int] = frozenset(),
    superseded_slot_eval: dict[tuple[str, str], dict] | None = None,
    superseded_inst_eval: dict[str, dict] | None = None,
    clone_refs: tuple | None = None,
    item_policy: dict | None = None,
    source_checkout_attribution: dict | None = None,
    is_remote: bool = False,
    role: str = 'unknown',
    legacy_cache_root: Path | None = None,
    remote_tmp_root: Path | None = None,
    remote_var_tmp_root: Path | None = None,
    remote_worktree_extra_roots: tuple[Path, ...] = (),
    active_job_unit_bases: set[str] | frozenset[str] | None = None,
    closed_worktree_names: set[str] | frozenset[str] | None = None,
    older_hours: float = 24.0,
    surviving_container_instances: set[str] | frozenset[str] = frozenset(),
    superseded_wip_slots: list[dict] | None = None,
    wip_cards_lock_err: str = '',
    fleet_wip_slots_prune_allowed: bool = False,
    fleet_present_wip_instances: set[str] | frozenset[str] = frozenset(),
    measure_kept: bool = False,
    measure_deadline: float | None = None,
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

    real_root = real(cache_root)
    broad_roots = _broad_mount_roots(real_root)
    peerswarm_state_dir: Path | None = (
        real_root.parent
        if (
            real_root.name == 'caches'
            and real_root.parent.name == 'peerswarm.state'
            and _is_real_dir(real_root.parent)
        )
        else None
    )
    state_root: Path | None = peerswarm_state_dir if is_remote else None
    real_legacy_root: Path | None = None
    if legacy_cache_root is not None and _is_real_dir(legacy_cache_root):
        rlr = real(legacy_cache_root)
        if rlr != real_root and not related(rlr, real_root):
            real_legacy_root = rlr
    real_tmp_root: Path | None = None
    if is_remote and remote_tmp_root is not None and _is_real_dir(remote_tmp_root):
        rtr = real(remote_tmp_root)
        if rtr != real_root and not related(rtr, real_root):
            real_tmp_root = rtr
    real_var_tmp_root: Path | None = None
    if is_remote and remote_var_tmp_root is not None and _is_real_dir(remote_var_tmp_root):
        rvtr = real(remote_var_tmp_root)
        if rvtr != real_root and not related(rvtr, real_root) and rvtr != real_tmp_root:
            real_var_tmp_root = rvtr
    real_wt_extra_roots: list[Path] = (
        _resolve_remote_worktree_extra_roots(
            remote_worktree_extra_roots,
            real_root=real_root,
            state_root=peerswarm_state_dir,
            real_tmp_root=real_tmp_root,
            real_var_tmp_root=real_var_tmp_root,
        )
        if is_remote and remote_worktree_extra_roots
        else []
    )
    work_data_dir: Path | None = (
        (peerswarm_state_dir / 'work' / 'data')
        if (peerswarm_state_dir is not None and _is_real_dir(peerswarm_state_dir / 'work' / 'data'))
        else None
    )
    remote_units_dir: Path | None = (
        (work_data_dir / 'remote-units')
        if (work_data_dir is not None and _is_real_dir(work_data_dir / 'remote-units'))
        else None
    )
    extra_roots = tuple(dict.fromkeys(
        r for r in (
            state_root,
            real_legacy_root,
            real_tmp_root,
            real_var_tmp_root,
            *real_wt_extra_roots,
            (work_data_dir if state_root is None else None),
        )
        if r is not None
    ))
    filtered_mounts = _filter_mounts_for_cache_root(surviving_mounts, real_root, extra_roots=extra_roots)
    open_item_ids: set[int] = {
        int(x) for x in ((item_policy or {}).get('open_item_ids') or ())
        if str(x).strip().isdigit()
    }
    closed_item_ids: set[int] = {
        int(x) for x in ((item_policy or {}).get('closed_item_ids') or ())
        if str(x).strip().isdigit()
    }
    builds_dir = real_root / 'builds'
    host_sparkinfer_revs = _sealed_set_references(builds_dir, warnings.append)
    archives, parity_revision = parity_references()
    host_sparkinfer_revs.add(parity_revision)
    host_sparkinfer_revs.update(active_sparkinfer_revs)
    sealed_commits = _sealed_slot_commits(builds_dir) if _is_real_dir(builds_dir) else {}
    if clone_refs is None:
        clone_refs = _collect_clone_base_refs(builds_dir)
    slot_eval_map = superseded_slot_eval or {}
    inst_eval_map = superseded_inst_eval or {}
    src_attr = source_checkout_attribution or {}
    src_path_attr = src_attr.get('path_attribution') or {}
    src_task_attr = src_attr.get('task_attribution') or {}
    src_slot_attr = src_attr.get('slot_attribution') or {}

    partial_block_reason = ''
    if unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:4])
        partial_block_reason = f'unreadable_user_procs_fail_closed:{sample}'
        warnings.append(partial_block_reason)
    effective_blocks: list[dict] = list(wip_liveness_blocks or ())
    if not effective_blocks and wip_liveness_block_reasons:
        effective_blocks = [{'reason': r, 'item_id': None} for r in wip_liveness_block_reasons]
    if effective_blocks:
        seen_warn_reasons: set[str] = set()
        for blk in effective_blocks:
            blk_r = str(blk.get('reason') or '') if isinstance(blk, dict) else str(blk)
            if blk_r and blk_r not in seen_warn_reasons:
                seen_warn_reasons.add(blk_r)
                warnings.append(f'active_script_scan_incomplete:{blk_r}')

    def _entry_inode(entry: Path) -> tuple[int, int] | None:
        try:
            st = os.lstat(entry)
            return (st.st_dev, st.st_ino)
        except OSError:
            return None

    # 1. Placement stores (placement-inputs and v4-placement-inputs).
    if _is_real_dir(builds_dir):
        for store_name in PLACEMENT_STORES:
            store_dir = builds_dir / store_name
            if not store_dir.exists() and not store_dir.is_symlink():
                continue
            if store_dir.is_symlink() or not store_dir.is_dir():
                warnings.append(f'skipping_non_dir_placement_store:{store_dir}')
                continue
            real_store = real(store_dir)
            current_link = store_dir / 'current'
            current_target_name: str | None = None
            store_invalid_current = False
            if current_link.is_symlink():
                resolved_cur = real(current_link)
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
                    # I5: fail closed (LivenessError) if current/INPUTS.json is unreadable/malformed!
                    revs = _read_current_inputs_metadata(real_store, resolved_cur)
                    host_sparkinfer_revs.update(revs)
            elif current_link.exists():
                store_invalid_current = True
                warnings.append(f'non_symlink_current:{current_link}')
                placement_current[store_name] = {'symlink': str(current_link), 'valid': False}

            if PLACEMENT_MIGRATION_FREEZE:
                continue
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
                    tgt = real(le)
                    if tgt.parent == real_store:
                        link_targets.setdefault(tgt.name, str(le.relative_to(store_dir)))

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
                    staging_entries.append(entry)

            for entry in staging_entries:
                rel = entry.relative_to(real_root).as_posix()
                cand = FsCandidate(
                    path=entry, rel=rel, kind='placement_staging',
                    inode_id=_entry_inode(entry), meta={'store': store_name},
                )
                if partial_block_reason:
                    cand.reasons.append(partial_block_reason)
                if inputs_reason := parity_reason(entry, archives, staging=True):
                    cand.reasons.append(inputs_reason)
                if store_invalid_current:
                    cand.reasons.append('invalid_current_symlink_fail_closed')
                if entry.name == current_target_name:
                    cand.reasons.append('current_symlink_target')
                elif entry.name in link_targets:
                    cand.reasons.append(f'symlink_target:{link_targets[entry.name]}')
                cont_err = _containment_error(entry, real_root, allow_multihost_roots=True)
                if cont_err:
                    cand.reasons.append(cont_err)
                pin_r = _pin_reason_for_path(entry, pins)
                if pin_r:
                    cand.reasons.append(pin_r)
                mnt_r = _mount_protection_reason(
                    entry, filtered_mounts, store_only_parent=real_store, broad_roots=broad_roots,
                )
                if mnt_r:
                    cand.reasons.append(mnt_r)
                defer_r = _deferred_container_reason(
                    entry, 'placement_staging', '', deferred_wip_instances, deferred_wip_mounts,
                    store_only_parent=real_store, broad_roots=broad_roots,
                )
                if defer_r:
                    cand.reasons.append(defer_r)
                dep_containers = _reclaimable_container_deps(
                    entry, 'placement_staging', '',
                    reclaimable_container_instances, reclaimable_container_mounts,
                    store_only_parent=real_store, broad_roots=broad_roots,
                )
                if dep_containers:
                    cand.meta['depends_on_container_ids'] = [cid for cid, _ in dep_containers]
                    cand.meta['depends_on_containers'] = [cname for _, cname in dep_containers]
                bpath = _find_busy_path(entry, busy_paths, ignore_pids=ignore_busy_pids)
                if bpath is not None:
                    cand.reasons.append(f'in_use_by_process:{bpath}')
                cand.reasons.extend(_active_ref_reasons(
                    active_refs, full_path=str(entry), rel_path=rel, tokens=(entry.name,),
                    ignore_pids=ignore_busy_pids,
                ))
                if not cand.reasons:
                    newest, alloc, inodes, scan_err = _scan_tree(entry, cutoff, stop_early=True, watch_inodes=held_inodes)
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
                if not cand.reasons and cand.meta.get('depends_on_container_ids'):
                    cand.reason = 'idle_after_container_removal'
                (kept if cand.reasons else reclaimable).append(cand)

            valid_pubs.sort(key=lambda item: item[1], reverse=True)
            for idx, (entry, pub_mtime, commit) in enumerate(valid_pubs):
                rel = entry.relative_to(real_root).as_posix()
                cand = FsCandidate(
                    path=entry, rel=rel, kind='placement_publication',
                    inode_id=_entry_inode(entry),
                    meta={'store': store_name, 'engine_commit': commit},
                )
                if partial_block_reason:
                    cand.reasons.append(partial_block_reason)
                if no_placement_prune:
                    cand.reasons.append('placement_prune_disabled')
                if inputs_reason := parity_reason(entry, archives):
                    cand.reasons.append(inputs_reason)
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
                cont_err = _containment_error(entry, real_root, allow_multihost_roots=True)
                if cont_err:
                    cand.reasons.append(cont_err)
                if not cand.reasons:
                    newest, alloc, inodes, scan_err = _scan_tree(entry, cutoff, stop_early=True, watch_inodes=held_inodes)
                    cand.newest, cand.allocated, cand.inodes = max(newest, pub_mtime), alloc, inodes
                    if scan_err:
                        cand.reasons.append(scan_err)
                    elif cand.newest >= cutoff:
                        cand.reasons.append('within_grace_window')
                else:
                    cand.newest = pub_mtime
                mnt_r = _mount_protection_reason(
                    entry, filtered_mounts, store_only_parent=real_store, broad_roots=broad_roots,
                )
                if mnt_r:
                    cand.reasons.append(mnt_r)
                defer_r = _deferred_container_reason(
                    entry, 'placement_publication', '', deferred_wip_instances, deferred_wip_mounts,
                    store_only_parent=real_store, broad_roots=broad_roots,
                )
                if defer_r:
                    cand.reasons.append(defer_r)
                dep_containers = _reclaimable_container_deps(
                    entry, 'placement_publication', '',
                    reclaimable_container_instances, reclaimable_container_mounts,
                    store_only_parent=real_store, broad_roots=broad_roots,
                )
                if dep_containers:
                    cand.meta['depends_on_container_ids'] = [cid for cid, _ in dep_containers]
                    cand.meta['depends_on_containers'] = [cname for _, cname in dep_containers]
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
                    ignore_pids=ignore_busy_pids,
                ))
                if not cand.reasons and cand.meta.get('depends_on_container_ids'):
                    cand.reason = 'idle_after_container_removal'
                (kept if cand.reasons else reclaimable).append(cand)

    # 2. Evaluate generic filesystem candidates under cache_root.
    def eval_fs_candidate(
        entry: Path,
        kind: str,
        *,
        wip_instance: str = '',
        slot_name: str = '',
        check_sparkinfer: bool = False,
        sup_info: dict | None = None,
        extra_clone_ignore: set[str] | frozenset[str] = frozenset(),
        min_age_hours: float = 0.0,
    ) -> FsCandidate:
        rel = entry.relative_to(real_root).as_posix()
        meta: dict = {}
        if wip_instance:
            meta['wip_instance'] = wip_instance
        if slot_name:
            meta['slot'] = slot_name
        eff_min_hours = max(float(older_hours), float(min_age_hours)) if min_age_hours > 0 else float(older_hours)
        eff_cutoff = min(cutoff, now - eff_min_hours * 3600.0) if min_age_hours > 0 else cutoff
        if min_age_hours > 0:
            meta['min_age_hours'] = eff_min_hours
        early_reclaim = bool(sup_info and sup_info.get('eligible'))
        cand = FsCandidate(path=entry, rel=rel, kind=kind, inode_id=_entry_inode(entry), meta=meta)
        cont_err = _containment_error(entry, real_root, allow_multihost_roots=True)
        if cont_err:
            cand.reasons.append(cont_err)
            return cand
        if sup_info and (sup_info.get('hard_protect') or (kind == 'wip_slot' and not early_reclaim)) and sup_info.get('protect_reason'):
            cand.reasons.append(str(sup_info['protect_reason']))
        if kind == 'wip_root' and wip_instance:
            cb_r = _root_clone_base_reason(
                builds_dir, wip_instance, wip_slots_map, clone_refs,
                extra_ignore_instances=extra_clone_ignore,
            )
            if cb_r and cb_r not in cand.reasons:
                cand.reasons.append(cb_r)
        elif kind == 'wip_slot' and slot_name:
            cb_r = _clone_base_reason(wip_instance, slot_name, clone_refs)
            if cb_r and cb_r not in cand.reasons:
                cand.reasons.append(cb_r)
        if kind == 'ad_hoc_cache':
            if item_policy is None:
                cand.reasons.append('protected: ad_hoc_item_policy_unavailable')
            else:
                cand_ids = _extract_candidate_item_ids(entry.name)
                open_hits = sorted(cand_ids & open_item_ids)
                active_hits = sorted(cand_ids & active_item_ids)
                closed_hits = sorted(cand_ids & closed_item_ids)
                if open_hits:
                    cand.reasons.append(f'active_open_item:#{open_hits[0]}')
                if active_hits:
                    cand.reasons.append(f'active_item:#{active_hits[0]}')
                if not closed_hits:
                    cand.reasons.append('protected: ad_hoc_requires_closed_item_id')
                else:
                    meta['item_id'] = closed_hits[0]
            if not cand.reasons:
                cm_r = _scan_protected_content_markers(entry, kind='ad_hoc_cache')
                if cm_r:
                    cand.reasons.append(cm_r)
        if partial_block_reason:
            cand.reasons.append(partial_block_reason)
        if effective_blocks and (
            kind in ('wip_root', 'wip_slot', 'wip_run') or (kind == 'build' and entry.name == 'wip')
        ):
            if kind == 'wip_slot' and not wip_instance:
                s_iid = sup_info.get('item_id') if isinstance(sup_info, dict) else None
                slot_scope_map = {f'__slot__:{slot_name}': [int(s_iid)]} if s_iid is not None else {}
                scoped_blocks = _wip_liveness_blocks_for_instance(
                    f'__slot__:{slot_name}',
                    effective_blocks,
                    wip_slot_item_ids=slot_scope_map,
                    active_item_ids=active_item_ids,
                )
            else:
                scoped_blocks = _wip_liveness_blocks_for_instance(
                    wip_instance,
                    effective_blocks,
                    wip_slot_item_ids=wip_slot_item_ids,
                    active_item_ids=active_item_ids,
                )
            if scoped_blocks:
                cand.reasons.extend(scoped_blocks)
        pin_r = _pin_reason_for_path(entry, pins)
        if pin_r:
            cand.reasons.append(pin_r)
        if wip_instance:
            if not early_reclaim and wip_instance in recent_wip_instances:
                cand.reasons.append(f'recent_wip_slot:{wip_instance}')
            if kind != 'wip_slot' and wip_instance in active_wip_instances:
                cand.reasons.append(f'active_wip_slot:{wip_instance}')
            if entry in reclaimable_wip_mounts:
                cand.meta['mounted_by_reclaimable_wip_containers'] = list(reclaimable_wip_mounts[entry])
        if kind == 'wip_slot' and sup_info and sup_info.get('slot_active_reason'):
            cand.reasons.append(str(sup_info['slot_active_reason']))
        defer_r = _deferred_container_reason(
            entry, kind, wip_instance, deferred_wip_instances, deferred_wip_mounts,
            broad_roots=broad_roots,
        )
        if defer_r:
            cand.reasons.append(defer_r)
        surv_inst_r = _surviving_wip_instance_reason(kind, wip_instance, surviving_wip_instances)
        if surv_inst_r:
            cand.reasons.append(surv_inst_r)
        mnt_r = _mount_protection_reason(entry, filtered_mounts, broad_roots=broad_roots)
        if mnt_r:
            cand.reasons.append(mnt_r)
        dep_containers = _reclaimable_container_deps(
            entry, kind, wip_instance,
            reclaimable_container_instances, reclaimable_container_mounts,
            broad_roots=broad_roots,
        )
        if dep_containers:
            cand.meta['depends_on_container_ids'] = [cid for cid, _ in dep_containers]
            cand.meta['depends_on_containers'] = [cname for _, cname in dep_containers]
        bpath = _find_busy_path(entry, busy_paths, ignore_pids=ignore_busy_pids)
        if bpath is not None:
            cand.reasons.append(f'in_use_by_process:{bpath}')
        if kind in ('build', 'cpu_gate'):
            flock_r = _probe_cpu_gate_locks_path(entry, kind, held_inodes)
            if flock_r:
                cand.reasons.append(flock_r)
        if kind in ('wip_root', 'wip_slot', 'wip_run', 'wip_helper'):
            wip_root_for_lock = (
                entry if kind == 'wip_root' else (
                    entry.parent.parent if kind == 'wip_slot' else (
                        (builds_dir / f'wip-{wip_instance}') if wip_instance else None
                    )
                )
            )
            wip_lock_r = _probe_wip_build_locks(
                builds_dir, wip_root_for_lock, wip_instance, held_inodes, cutoff,
                slot_name=slot_name, check_mtime=not early_reclaim,
            )
            if wip_lock_r:
                cand.reasons.append(wip_lock_r)
        slot_tokens = tuple(wip_slots_map.get(wip_instance, ())) if wip_instance else ()
        if kind == 'cpu_gate':
            task_slug = entry.parent.parent.name if entry.parent.parent != builds_dir else ''
            toks = tuple(t for t in (task_slug,) if t and t != 'tmp')
        elif kind == 'wip_slot':
            toks = tuple(t for t in (slot_name, f'{wip_instance}:{slot_name}' if wip_instance else '') if t and t != 'tmp')
        else:
            toks = tuple(t for t in (entry.name, wip_instance, *slot_tokens) if t and t != 'tmp')
        if kind == 'wip_slot' and wip_instance:
            eff_refs = [
                r for r in active_refs
                if r.get('label') not in (f'wip_slot:recent({wip_instance})', f'wip_slot:active({wip_instance})')
            ]
        elif early_reclaim and wip_instance:
            eff_refs = [r for r in active_refs if r.get('label') != f'wip_slot:recent({wip_instance})']
        else:
            eff_refs = active_refs
        cand.reasons.extend(_active_ref_reasons(
            eff_refs, full_path=str(entry), rel_path=rel, tokens=toks,
            ignore_pids=ignore_busy_pids,
        ))
        if check_sparkinfer and not cand.reasons:
            si_r = _match_sparkinfer_revision(entry, host_sparkinfer_revs)
            if si_r:
                cand.reasons.append(si_r)
        if cand.reasons:
            if sup_info and not early_reclaim:
                pr = str(sup_info.get('protect_reason') or '')
                if pr and pr not in cand.reasons:
                    cand.reasons.append(pr)
            try:
                cand.newest = os.lstat(entry).st_mtime
            except OSError:
                pass
            return cand
        newest, alloc, inodes, scan_err = _scan_tree_cached(
            entry,
            eff_cutoff,
            stop_early=not early_reclaim,
            scan_cache=scan_cache,
            cache_cutoff=cutoff,
            watch_inodes=held_inodes,
        )
        cand.newest, cand.allocated, cand.inodes = newest, alloc, inodes
        if scan_err:
            cand.reasons.append(scan_err)
        elif not early_reclaim and newest >= eff_cutoff:
            cand.reasons.append('within_grace_window')
        elif early_reclaim and sup_info and not sup_info.get('item_closed') and (age := now - newest) < SUPERSEDED_ITEM_QUIET_SECS:
            cand.reasons.append(f'protected: slot modified <12h ago ({max(0.0, age) / 3600.0:.1f}h)')
        if inodes & held_inodes:
            cand.reasons.append('holds_locked_file')
        if cand.reasons:
            if sup_info and not early_reclaim:
                pr = str(sup_info.get('protect_reason') or '')
                if pr and pr not in cand.reasons:
                    cand.reasons.append(pr)
        elif early_reclaim and sup_info:
            cand.reason = str(sup_info.get('reason') or 'superseded')
            cand.meta['early_reclaim'] = True
            cand.meta['item_closed'] = bool(sup_info.get('item_closed'))
            if sup_info.get('succ_slot'):
                cand.meta['superseded_by'] = {
                    'wip_instance': sup_info.get('succ_inst', ''),
                    'slot': sup_info['succ_slot'],
                    'revision': sup_info.get('succ_rev'),
                }
            if cand.meta.get('depends_on_container_ids'):
                cand.reason = f'{cand.reason} (idle_after_container_removal)'
        elif cand.meta.get('depends_on_container_ids'):
            cand.reason = 'idle_after_container_removal'
        return cand

    def _eval_superseded_slots_in(root_dir: Path, inst_key: str) -> None:
        slots_dir = root_dir / 'slots'
        if not (_is_real_dir(slots_dir) and slot_eval_map):
            return
        for (s_inst, s_name), ev in sorted(slot_eval_map.items()):
            if s_inst != inst_key:
                continue
            slot_dir = slots_dir / s_name
            sm = _lstat_mode(slot_dir)
            if sm is not None and not stat.S_ISLNK(sm) and stat.S_ISDIR(sm):
                scand = eval_fs_candidate(slot_dir, 'wip_slot', wip_instance=inst_key, slot_name=s_name, sup_info=ev)
                (kept if scand.reasons else reclaimable).append(scand)

    def _eval_source_checkout(task_dir: Path, checkout: Path, arm: str, sha12: str) -> FsCandidate:
        rel = checkout.relative_to(real_root).as_posix()
        cand = FsCandidate(path=checkout, rel=rel, kind='source_checkout', inode_id=_entry_inode(checkout),
                           meta={'arm': arm, 'sha12': sha12, 'task': task_dir.name})
        if cont_err := _containment_error(checkout, real_root, allow_multihost_roots=True):
            cand.reasons.append(cont_err)
            return cand
        for reason in (
            partial_block_reason,
            _pin_reason_for_path(checkout, pins),
            _deferred_container_reason(checkout, 'source_checkout', '', deferred_wip_instances, deferred_wip_mounts, broad_roots=broad_roots),
            _mount_protection_reason(checkout, filtered_mounts, broad_roots=broad_roots),
            _probe_cpu_gate_locks_path(task_dir, 'build', held_inodes),
        ):
            if reason:
                cand.reasons.append(reason)
        if bpath := _find_busy_path(checkout, busy_paths, ignore_pids=ignore_busy_pids):
            cand.reasons.append(f'in_use_by_process:{bpath}')
        cand.reasons.extend(_active_ref_reasons(active_refs, full_path=str(checkout), rel_path=rel, tokens=(checkout.name, sha12), ignore_pids=ignore_busy_pids))
        live_refs = [r for r in active_refs if not str(r.get('label') or '').startswith(('active_item:', 'active_review:', 'active_merge:', 'wip_slot:recent('))]
        for tr in _active_ref_reasons(live_refs, full_path=str(task_dir), rel_path=task_dir.relative_to(real_root).as_posix(), tokens=(task_dir.name,), ignore_pids=ignore_busy_pids):
            if tr not in cand.reasons:
                cand.reasons.append(tr)
        bj_block, bj_active, bj_items, bj_owners = _inspect_task_build_jsons(task_dir, checkout, arm, sha12, src_slot_attr)
        if bj_block:
            cand.reasons.append(bj_block)
        exact_items, task_items, owners = set(), set(bj_items), set(bj_owners)
        for src_map, keys, bucket in (
            (src_path_attr, (os.path.normpath(str(checkout)), str(real(checkout))), exact_items),
            (src_task_attr, (task_dir.name, os.path.normpath(str(task_dir)), str(real(task_dir))), task_items),
        ):
            for k in keys:
                if isinstance(a := src_map.get(k), dict):
                    bucket.update(int(x) for x in (a.get('item_ids') or ()) if str(x).strip().isdigit())
                    owners.update(str(o).strip().lower() for o in (a.get('owners') or ()) if o)
        resolved = exact_items or task_items
        item_id, item_state = None, ''
        if len(resolved) != 1:
            cand.reasons.append('protected: no item_id' if not resolved else f'protected: ambiguous item_id ({",".join(str(x) for x in sorted(resolved))})')
        else:
            item_id = next(iter(resolved))
            cand.meta['item_id'] = item_id
            if effective_blocks:
                cand.reasons.extend(_wip_liveness_blocks_for_instance(
                    f'__src__:{rel}', effective_blocks, wip_slot_item_ids={f'__src__:{rel}': [item_id]}, active_item_ids=active_item_ids,
                ))
            ok_pol, item_state, pol_r, _ = _evaluate_simple_item_policy(item_id, owners, item_policy or {}, now)
            if not ok_pol:
                cand.reasons.append(pol_r)
            elif bj_active and item_state != 'closed':
                cand.reasons.append('protected: active build-json target')
        git_ok, git_r, git_info = _inspect_commit_scoped_source_checkout(checkout, sha12)
        if not git_ok:
            cand.reasons.append(git_r)
        else:
            cand.meta.update(git_info)
            if head_sha := str(git_info.get('head_sha') or ''):
                cand.reasons.extend(r for r in _active_ref_reasons(active_refs, tokens=(head_sha,), ignore_pids=ignore_busy_pids) if r not in cand.reasons)
        if cand.reasons:
            try:
                cand.newest = os.lstat(checkout).st_mtime
            except OSError:
                pass
            return cand
        newest, alloc, inodes, scan_err = _scan_tree(checkout, cutoff, stop_early=False, watch_inodes=held_inodes)
        cand.newest, cand.allocated, cand.inodes = newest, alloc, inodes
        if scan_err:
            cand.reasons.append(scan_err)
        elif item_state != 'closed' and (age := now - newest) < SUPERSEDED_ITEM_QUIET_SECS:
            cand.reasons.append(f'protected: source checkout modified <12h ago ({max(0.0, age) / 3600.0:.1f}h)')
        if inodes & held_inodes:
            cand.reasons.append('holds_locked_file')
        if not cand.reasons:
            cand.reason = f'source_checkout, item={item_id} {item_state}'
            cand.meta.update(early_reclaim=True, item_closed=(item_state == 'closed'))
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
            if entry.name == 'wip' and stat.S_ISDIR(mode):
                _eval_superseded_slots_in(entry, '')
                continue
            if entry.name in PROTECTED_BUILD_STORES:
                continue
            if _is_wip_instance_lock_file(entry.name):
                continue
            if entry.name.startswith('wip-'):
                inst = _wip_instance_from_build_name(entry.name)
                inst_info = inst_eval_map.get(inst)
                cand = eval_fs_candidate(entry, 'wip_root', wip_instance=inst, sup_info=inst_info)
                (kept if cand.reasons else reclaimable).append(cand)
                if cand.reasons and inst_info and inst_info.get('has_surviving_registered') and not inst_info.get('has_unregistered'):
                    _eval_superseded_slots_in(entry, inst)
                continue
            cand = eval_fs_candidate(entry, 'build', check_sparkinfer=True)
            if not cand.reasons:
                reclaimable.append(cand)
                continue
            kept.append(cand)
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
                if item_policy is not None:
                    try:
                        task_children = sorted(entry.iterdir())
                    except OSError:
                        task_children = []
                    for child in task_children:
                        m_src = COMMIT_SCOPED_SOURCE_RE.fullmatch(child.name)
                        if not m_src:
                            continue
                        cmode = _lstat_mode(child)
                        if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
                            continue
                        src_cand = _eval_source_checkout(entry, child, m_src.group(1), m_src.group(2))
                        (kept if src_cand.reasons else reclaimable).append(src_cand)

    # 4. Scan wip-run/** staged layouts.
    wip_run = real_root / 'wip-run'
    if _is_real_dir(wip_run):
        for layout in layouts(wip_run):
            rel_parts = layout.relative_to(wip_run).parts
            inst = rel_parts[0] if len(rel_parts) >= 2 else ''
            cand = eval_fs_candidate(layout, 'wip_run', wip_instance=inst, sup_info=inst_eval_map.get(inst))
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

    # 7. Scan orphaned per-instance kache-helper-<instance> dirs AND G3 ad-hoc top-level dirs
    # (NEVER bare kache, kache-helper, SHARED_CACHE_STORES, or placement-*).
    # G3 policy: explicitly excluded on the coordinator (`raptor`, is_remote=False) and quant
    # workstation (`maxq`, role='quant-and-cpu-gate') so Clean All never touches controller
    # scratch/venv/export directories; scoped strictly to remote Spark/non-controller hosts
    # with >=72h age floor, verified closed embedded item ID, and checkpoint/seal refusal.
    allow_ad_hoc_cache = is_remote and role not in ('coordinator', 'quant-and-cpu-gate')
    try:
        top_entries = sorted(real_root.iterdir())
    except OSError:
        top_entries = []
    for child in top_entries:
        if child.name.startswith('.'):
            continue
        cmode = _lstat_mode(child)
        if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
            continue
        if WIP_HELPER_RE.fullmatch(child.name):
            inst = _wip_instance_from_build_name(child.name)
            cand = eval_fs_candidate(child, 'wip_helper', wip_instance=inst, sup_info=inst_eval_map.get(inst))
            (kept if cand.reasons else reclaimable).append(cand)
        elif allow_ad_hoc_cache and _is_ad_hoc_top_dir_name(child.name):
            cand = eval_fs_candidate(
                child, 'ad_hoc_cache', check_sparkinfer=True, min_age_hours=AD_HOC_CACHE_MIN_AGE_HOURS,
            )
            (kept if cand.reasons else reclaimable).append(cand)

    # 8. G2: Break pure dead cross-root clone-base cycles among wip_root candidates.
    #    A dead cycle is reclaimed ONLY if EVERY member is kept solely for `protected: clone base`,
    #    has no external referrer outside the cycle (and no unscoped/errored clone scan), AND
    #    passes full re-evaluation (including age/grace window, superseded-successor verification
    #    recomputed with the cycle exemption, and flock checks) once internal cycle edges are
    #    ignored. Any live/recent/locked/unsealed member removes its entire dependency chain.
    clone_only_by_inst: dict[str, FsCandidate] = {}
    for c_kept in kept:
        c_inst = str(c_kept.meta.get('wip_instance') or '')
        if (
            c_kept.kind == 'wip_root'
            and c_inst
            and c_kept.reasons
            and any(r.startswith('protected: clone base (cloned_from:') for r in c_kept.reasons)
        ):
            sup_exempt_reasons = (
                {f'recent_wip_slot:{c_inst}', f'referenced_by_wip_slot:recent({c_inst})'}
                if c_inst in inst_eval_map
                else set()
            )
            if all(
                r.startswith('protected: clone base (cloned_from:') or r in sup_exempt_reasons
                for r in c_kept.reasons
            ):
                clone_only_by_inst[c_inst] = c_kept
    if clone_only_by_inst:
        cand_set = set(clone_only_by_inst.keys())
        ext_refs_map: dict[str, tuple[set[str], bool]] = {
            inst: _root_clone_referrer_instances(builds_dir, inst, wip_slots_map, clone_refs)
            for inst in cand_set
        }
        reclaimed_cycle_map: dict[str, FsCandidate] = {}
        while cand_set:
            # Prune to fixed point where every member's external referrers lie inside cand_set.
            changed = True
            while changed:
                changed = False
                for inst in list(cand_set):
                    ext_insts, has_unscoped = ext_refs_map[inst]
                    if has_unscoped or not ext_insts.issubset(cand_set):
                        cand_set.remove(inst)
                        changed = True
            if not cand_set:
                break
            cycle_inst_eval_map = inst_eval_map
            if superseded_wip_slots and any(inst in inst_eval_map for inst in cand_set):
                _, cycle_inst_eval_map = _evaluate_host_superseded_state(
                    builds_dir,
                    superseded_wip_slots,
                    wip_slots_map,
                    clone_refs,
                    now=now,
                    extra_block_reason=wip_cards_lock_err,
                    extra_clone_ignore=cand_set,
                )
            re_evals: dict[str, FsCandidate] = {}
            still_alive: set[str] = set()
            for inst in sorted(cand_set):
                orig = clone_only_by_inst[inst]
                re_cand = eval_fs_candidate(
                    orig.path, 'wip_root', wip_instance=inst,
                    sup_info=cycle_inst_eval_map.get(inst),
                    extra_clone_ignore=cand_set,
                )
                re_evals[inst] = re_cand
                if re_cand.reasons:
                    still_alive.add(inst)
            if still_alive:
                cand_set -= still_alive
                continue
            cycle_sorted = sorted(cand_set)
            for inst in cycle_sorted:
                re_cand = re_evals[inst]
                re_cand.meta['dead_clone_cycle'] = cycle_sorted
                reclaimed_cycle_map[inst] = re_cand
            break
        if reclaimed_cycle_map:
            reclaimed_paths = {c.path for c in reclaimed_cycle_map.values()}
            kept = [c for c in kept if c.path not in reclaimed_paths]
            for inst in sorted(reclaimed_cycle_map):
                reclaimable.append(reclaimed_cycle_map[inst])

    # 9. G2: Prune stale wip-slots/*.json metadata files for closed items past age floor.
    wip_slots_dir = real_root / 'wip-slots'
    if item_policy is not None and _is_real_dir(wip_slots_dir):
        meta_min_hours = max(float(older_hours), WIP_SLOT_META_MIN_AGE_HOURS)
        meta_cutoff = min(cutoff, now - meta_min_hours * 3600.0)
        reclaimable_wip_insts = {
            str(c.meta.get('wip_instance') or '')
            for c in reclaimable
            if c.kind == 'wip_root' and c.meta.get('wip_instance')
        }
        surv_inst_set = set(surviving_container_instances) | set((surviving_wip_instances or {}).keys())
        meta_files: list[Path] = []
        try:
            ws_entries = sorted(wip_slots_dir.iterdir())
        except OSError:
            ws_entries = []
        for entry in ws_entries:
            emode = _lstat_mode(entry)
            if emode is None or stat.S_ISLNK(emode):
                continue
            if stat.S_ISREG(emode) and entry.suffix == '.json' and not entry.name.startswith('.'):
                meta_files.append(entry)
            elif stat.S_ISDIR(emode) and not entry.name.startswith('.'):
                try:
                    sub_entries = sorted(entry.iterdir())
                except OSError:
                    continue
                for sub in sub_entries:
                    smode = _lstat_mode(sub)
                    if smode is not None and not stat.S_ISLNK(smode) and stat.S_ISREG(smode) and sub.suffix == '.json' and not sub.name.startswith('.'):
                        meta_files.append(sub)
        parsed_meta_rows: list[tuple[Path, os.stat_result, dict | None, str]] = []
        live_sup_targets: set[tuple[str, str]] = set()
        for mf in meta_files:
            try:
                st_m = os.lstat(mf)
                data_m = _read_regular_json_file(mf, max_bytes=262144)
            except (OSError, UnicodeDecodeError, ValueError) as error:
                parsed_meta_rows.append((mf, os.lstat(mf) if mf.exists() else None, None, f'unreadable_wip_slot_meta:{error}'))
                continue
            parsed_meta_rows.append((mf, st_m, data_m, ''))
            raw_iid_m = data_m.get('item_id')
            iid_m = int(str(raw_iid_m).strip()) if (raw_iid_m is not None and not isinstance(raw_iid_m, bool) and str(raw_iid_m).strip().isdigit() and int(str(raw_iid_m).strip()) > 0) else None
            is_potentially_dead = (
                iid_m is not None
                and iid_m in closed_item_ids
                and iid_m not in active_item_ids
                and st_m.st_mtime < meta_cutoff
            )
            if not is_potentially_dead:
                sb_m = data_m.get('superseded_by')
                if isinstance(sb_m, dict):
                    t_inst = str(sb_m.get('wip_instance') or data_m.get('wip_instance') or '').strip()
                    t_slot = str(sb_m.get('slot') or '').strip()
                    if t_slot:
                        live_sup_targets.add((t_inst, t_slot))
                elif isinstance(sb_m, str) and sb_m.strip():
                    sb_s = sb_m.strip()
                    if ':' in sb_s:
                        t_inst, t_slot = (p.strip() for p in sb_s.split(':', 1))
                    else:
                        t_inst, t_slot = str(data_m.get('wip_instance') or '').strip(), sb_s
                    if t_slot:
                        live_sup_targets.add((t_inst, t_slot))
        for mf, st_m, data_m, parse_err in parsed_meta_rows:
            rel_m = mf.relative_to(real_root).as_posix()
            cand_m = FsCandidate(
                path=mf, rel=rel_m, kind='wip_slot_meta',
                inode_id=(st_m.st_dev, st_m.st_ino) if st_m is not None else None,
                newest=st_m.st_mtime if st_m is not None else 0.0,
                allocated=(st_m.st_blocks * 512) if st_m is not None else 0,
                meta={'min_age_hours': meta_min_hours},
            )
            cont_err = _containment_error(mf, real_root, allow_multihost_roots=True)
            if cont_err:
                cand_m.reasons.append(cont_err)
            if parse_err or data_m is None:
                cand_m.reasons.append(parse_err or 'unreadable_wip_slot_meta')
                kept.append(cand_m)
                continue
            inst_m = str(data_m.get('wip_instance') or '').strip()
            slot_m = str(data_m.get('slot') or '').strip()
            if inst_m:
                cand_m.meta['wip_instance'] = inst_m
            if slot_m:
                cand_m.meta['slot'] = slot_m
            raw_iid = data_m.get('item_id')
            iid_val = (
                int(str(raw_iid).strip())
                if (raw_iid is not None and not isinstance(raw_iid, bool) and str(raw_iid).strip().isdigit() and int(str(raw_iid).strip()) > 0)
                else None
            )
            if iid_val is not None:
                cand_m.meta['item_id'] = iid_val
            if not fleet_wip_slots_prune_allowed:
                cand_m.reasons.append('protected: wip_slot_meta_requires_fleet_plan')
            elif inst_m and inst_m in fleet_present_wip_instances:
                cand_m.reasons.append(f'protected: remote_host_wip_exists:{inst_m}')
            if iid_val is None or iid_val not in closed_item_ids:
                cand_m.reasons.append('protected: wip_slot_meta_item_not_closed')
            elif iid_val in active_item_ids:
                cand_m.reasons.append(f'active_item:#{iid_val}')
            if partial_block_reason:
                cand_m.reasons.append(partial_block_reason)
            if effective_blocks:
                scope_key = inst_m or f'__meta__:{rel_m}'
                scope_map = wip_slot_item_ids if inst_m else ({scope_key: [iid_val]} if iid_val is not None else {})
                cand_m.reasons.extend(_wip_liveness_blocks_for_instance(
                    scope_key, effective_blocks,
                    wip_slot_item_ids=scope_map, active_item_ids=active_item_ids,
                ))
            pin_r = _pin_reason_for_path(mf, pins)
            if pin_r:
                cand_m.reasons.append(pin_r)
            if inst_m:
                if inst_m in active_wip_instances:
                    cand_m.reasons.append(f'active_wip_slot:{inst_m}')
                if inst_m in recent_wip_instances:
                    cand_m.reasons.append(f'recent_wip_slot:{inst_m}')
                if inst_m in surv_inst_set:
                    cand_m.reasons.append(f'surviving_wip_container:{inst_m}')
                if _lstat_mode(builds_dir / f'wip-{inst_m}') is not None and inst_m not in reclaimable_wip_insts:
                    cand_m.reasons.append(f'local_wip_root_exists:wip-{inst_m}')
                if _lstat_mode(real_root / 'wip-run' / inst_m) is not None and inst_m not in reclaimable_wip_insts:
                    cand_m.reasons.append(f'local_wip_run_exists:{inst_m}')
            elif slot_m and _lstat_mode(builds_dir / 'wip' / 'slots' / slot_m) is not None:
                cand_m.reasons.append(f'local_wip_slot_exists:{slot_m}')
            if slot_m and (inst_m, slot_m) in live_sup_targets:
                cand_m.reasons.append('protected: superseded_by_target_of_live_slot')
            mnt_r = _mount_protection_reason(mf, filtered_mounts, broad_roots=broad_roots)
            if mnt_r:
                cand_m.reasons.append(mnt_r)
            bpath = _find_busy_path(mf, busy_paths, ignore_pids=ignore_busy_pids)
            if bpath is not None:
                cand_m.reasons.append(f'in_use_by_process:{bpath}')
            if st_m is not None and st_m.st_ino in held_inodes:
                cand_m.reasons.append('holds_locked_file')
            if inst_m:
                m_toks = tuple(t for t in (inst_m, f'wip-{inst_m}', f'{inst_m}:{slot_m}' if slot_m else '') if t)
                meta_refs = [
                    r for r in active_refs
                    if not str(r.get('label') or '').startswith(('wip_slot:recent(', 'wip_slot:active('))
                ]
            else:
                m_toks = tuple(t for t in (slot_m,) if t)
                meta_refs = active_refs
            cand_m.reasons.extend(_active_ref_reasons(
                meta_refs, full_path=str(mf), rel_path=rel_m, tokens=m_toks,
                ignore_pids=ignore_busy_pids,
            ))
            if st_m is None or st_m.st_mtime >= meta_cutoff:
                cand_m.reasons.append('within_grace_window')
            if not cand_m.reasons:
                cand_m.reason = f'stale_wip_slot_meta:item={iid_val}_closed'
                reclaimable.append(cand_m)
            else:
                kept.append(cand_m)

    # 10. G5 / G6 / G8: Strictly guarded secondary roots (legacy ~/.cache/cuteafd, remote work/scratch,
    #     remote NOGIT peers/*/tasks/*, remote /tmp + /var/tmp scratch, remote_nogit_gc_roots,
    #     and work/data/remote-units TTL).
    live_remote_unit_refs = [
        r for r in active_refs
        if not str(r.get('label') or '').startswith(('wip_slot:', 'active_item:', 'active_review:', 'active_merge:'))
    ]
    _unix_sockets_cache: list[tuple[frozenset[Path] | None, str]] = []

    def _get_live_unix_sockets() -> tuple[frozenset[Path] | None, str]:
        if not _unix_sockets_cache:
            _unix_sockets_cache.append(_load_live_unix_socket_paths())
        return _unix_sockets_cache[0]

    def eval_secondary_candidate(
        entry: Path,
        sec_root: Path,
        kind: str,
        *,
        min_age_hours: float = 0.0,
        check_sparkinfer: bool = False,
        wip_instance: str = '',
    ) -> FsCandidate:
        if kind == 'remote_worktree_extra':
            rel_prefix = f'worktree-extra/{sec_root.name}'
        else:
            rel_prefix = {
                'legacy_build': 'legacy-cache',
                'work_scratch': 'state',
                'work_data_scratch': 'state',
                'work_data_build_cache': 'state',
                'remote_task_snapshot': 'state',
                'remote_tmp': 'tmp-root',
                'remote_var_tmp': 'var-tmp-root',
                'remote_unit': 'state',
            }[kind]
        rel_sub = entry.relative_to(sec_root).as_posix()
        rel = f'{rel_prefix}/{rel_sub}'
        eff_min_hours = max(float(older_hours), float(min_age_hours)) if min_age_hours > 0 else float(older_hours)
        sec_cutoff = min(cutoff, now - eff_min_hours * 3600.0)
        sec_meta: dict = {'secondary_root': str(sec_root), 'min_age_hours': eff_min_hours}
        if wip_instance:
            sec_meta['wip_instance'] = wip_instance
        cand = FsCandidate(
            path=entry, rel=rel, kind=kind, inode_id=_entry_inode(entry), root_path=sec_root,
            meta=sec_meta,
        )
        cont_err = _secondary_containment_error(entry, sec_root, kind)
        if cont_err:
            cand.reasons.append(cont_err)
            return cand
        try:
            st_e = os.lstat(entry)
        except OSError as error:
            cand.reasons.append(f'unreadable:{error}')
            return cand
        is_entry_dir = stat.S_ISDIR(st_e.st_mode)
        if st_e.st_uid != os.getuid():
            cand.reasons.append(f'different_owner_uid:{st_e.st_uid}')
        if kind in ('remote_task_snapshot', 'remote_worktree_extra'):
            gmode = _lstat_mode(entry / '.git')
            if gmode is not None:
                cand.reasons.append('has_git_metadata')
        if kind == 'remote_worktree_extra':
            snap_err = _check_cuteafd_snapshot_path(entry)
            if snap_err:
                cand.reasons.append(snap_err)
        if kind == 'remote_unit':
            unit_ok, unit_base = _parse_remote_unit_entry(entry.name, is_dir=is_entry_dir)
            if not unit_ok or not (is_entry_dir or stat.S_ISREG(st_e.st_mode)):
                cand.reasons.append(f'invalid_remote_unit_entry:{entry.name}')
                cand.newest = st_e.st_mtime
                return cand
            sec_meta['unit_base'] = unit_base
            if active_job_unit_bases is None:
                cand.reasons.append('protected: active_job_units_unavailable')
            elif unit_base in active_job_unit_bases or entry.name in active_job_unit_bases:
                cand.reasons.append(f'active_job_unit:{unit_base}')
        if partial_block_reason:
            cand.reasons.append(partial_block_reason)
        if wip_instance:
            if effective_blocks:
                cand.reasons.extend(_wip_liveness_blocks_for_instance(
                    wip_instance,
                    effective_blocks,
                    wip_slot_item_ids=wip_slot_item_ids,
                    active_item_ids=active_item_ids,
                ))
            if wip_instance in recent_wip_instances:
                cand.reasons.append(f'recent_wip_slot:{wip_instance}')
            if wip_instance in active_wip_instances:
                cand.reasons.append(f'active_wip_slot:{wip_instance}')
            defer_r = _deferred_container_reason(
                entry, 'wip_run', wip_instance, deferred_wip_instances, deferred_wip_mounts,
                broad_roots=broad_roots,
            )
            if defer_r:
                cand.reasons.append(defer_r)
            surv_inst_r = _surviving_wip_instance_reason('wip_run', wip_instance, surviving_wip_instances)
            if surv_inst_r:
                cand.reasons.append(surv_inst_r)
            wip_lock_r = _probe_wip_build_locks(
                builds_dir, (builds_dir / f'wip-{wip_instance}'), wip_instance, held_inodes, sec_cutoff,
                check_mtime=True,
            )
            if wip_lock_r:
                cand.reasons.append(wip_lock_r)
        pin_r = _pin_reason_for_path(entry, pins)
        if not pin_r:
            for p in pins:
                if p.rel and (p.rel == rel_sub or p.rel == entry.name or rel_sub.endswith('/' + p.rel)):
                    pin_r = f'evidence_pin:{p.owner}'
                    break
        if pin_r:
            cand.reasons.append(pin_r)
        mnt_r = _mount_protection_reason(entry, filtered_mounts, broad_roots=broad_roots)
        if mnt_r:
            cand.reasons.append(mnt_r)
        bpath = _find_busy_path(entry, busy_paths, ignore_pids=ignore_busy_pids)
        if bpath is not None:
            cand.reasons.append(f'in_use_by_process:{bpath}')
        if kind in ('remote_tmp', 'remote_var_tmp', 'remote_worktree_extra', 'work_data_scratch', 'work_data_build_cache'):
            live_unix_socks, unix_socks_err = _get_live_unix_sockets()
            unix_r = _find_live_unix_socket_reason(entry, live_unix_socks, unix_socks_err)
            if unix_r:
                cand.reasons.append(unix_r)

        if kind == 'remote_unit':
            if is_entry_dir:
                try:
                    claim_fd = os.open(entry, _PATH_DIR_OPEN_FLAGS)
                except OSError as error:
                    cand.reasons.append(f'unreadable:{error}')
                else:
                    try:
                        l_reason = _probe_flock_at(
                            claim_fd, 'launch.lock', held_inodes, label=f'{entry.name}/launch.lock',
                        )
                        if l_reason:
                            cand.reasons.append(
                                l_reason.replace('locked by active cpu-gate', 'locked_by_active_remote_launcher')
                            )
                    finally:
                        os.close(claim_fd)
            elif st_e.st_ino in held_inodes:
                cand.reasons.append('holds_locked_file')
            if st_e.st_mtime >= sec_cutoff:
                cand.reasons.append('within_grace_window')
            if cand.reasons:
                cand.newest = st_e.st_mtime
                if not is_entry_dir:
                    cand.allocated = st_e.st_blocks * 512
                return cand
            u_base = str(sec_meta.get('unit_base') or '')
            unit_tokens = tuple(dict.fromkeys(t for t in (entry.name, u_base) if t))
            cand.reasons.extend(_active_ref_reasons(
                live_remote_unit_refs, full_path=str(entry), rel_path=rel_sub, tokens=unit_tokens,
                ignore_pids=ignore_busy_pids,
            ))
            if is_entry_dir and not cand.reasons:
                cm_r = _scan_protected_content_markers(entry, kind='remote_unit')
                if cm_r:
                    cand.reasons.append(cm_r)
            if cand.reasons:
                cand.newest = st_e.st_mtime
                if not is_entry_dir:
                    cand.allocated = st_e.st_blocks * 512
                return cand
            newest, alloc, inodes, scan_err = _scan_tree(entry, sec_cutoff, stop_early=True, watch_inodes=held_inodes)
            cand.newest, cand.allocated, cand.inodes = newest, alloc, inodes
            if scan_err:
                cand.reasons.append(scan_err)
            elif newest >= sec_cutoff:
                cand.reasons.append('within_grace_window')
            if inodes & held_inodes:
                cand.reasons.append('holds_locked_file')
            if not cand.reasons:
                cand.reason = 'idle_remote_unit'
            return cand

        cand_ids = _extract_candidate_item_ids(entry.name)
        if kind == 'work_data_build_cache':
            cand_ids |= _extract_candidate_item_ids(entry.parent.name)
        open_r = _matching_open_item_reason(entry.name, open_item_ids)
        if not open_r and kind == 'work_data_build_cache':
            open_r = _matching_open_item_reason(entry.parent.name, open_item_ids)
        if open_r:
            cand.reasons.append(open_r)
        active_hits = sorted(cand_ids & active_item_ids)
        if active_hits:
            active_tag = f'active_item:#{active_hits[0]}'
            if active_tag not in cand.reasons:
                cand.reasons.append(active_tag)
        if kind == 'remote_worktree_extra':
            bind_err = _check_closed_worktree_binding(entry, closed_worktree_names)
            if bind_err:
                cand.reasons.append(bind_err)
            elif item_policy is None:
                cand.reasons.append('protected: item_policy_unavailable')
            else:
                sec_meta['closed_worktree_binding'] = entry.name
        elif kind in ('work_data_scratch', 'work_data_build_cache'):
            if item_policy is None:
                cand.reasons.append('protected: item_policy_unavailable')
            else:
                closed_hits = sorted(cand_ids & closed_item_ids)
                if closed_hits:
                    sec_meta['item_id'] = closed_hits[0]
            if kind == 'work_data_build_cache' and not _is_cargo_target_dir_path(str(entry), entry.name):
                cand.reasons.append('not_anchored_cargo_target')
        elif kind == 'remote_var_tmp' and cand_ids:
            if item_policy is None:
                cand.reasons.append('protected: item_policy_unavailable')
            else:
                closed_hits = sorted(cand_ids & closed_item_ids)
                if closed_hits:
                    sec_meta['item_id'] = closed_hits[0]
        if wip_instance:
            open_wi = _matching_open_item_reason(wip_instance, open_item_ids)
            if open_wi and open_wi not in cand.reasons:
                cand.reasons.append(open_wi)
        slot_tokens = tuple(wip_slots_map.get(wip_instance, ())) if wip_instance else ()
        parent_tok = entry.parent.name if kind == 'work_data_build_cache' else ''
        sec_tokens = tuple(dict.fromkeys(
            t for t in (entry.name, parent_tok, wip_instance, f'wip-{wip_instance}' if wip_instance else '', *slot_tokens)
            if t
        ))
        cand.reasons.extend(_active_ref_reasons(
            active_refs, full_path=str(entry), rel_path=rel_sub, tokens=sec_tokens,
            ignore_pids=ignore_busy_pids,
        ))
        if kind in ('remote_task_snapshot', 'remote_var_tmp', 'remote_worktree_extra', 'work_data_scratch', 'work_data_build_cache') and not cand.reasons:
            if kind == 'work_data_build_cache':
                cm_r = _scan_protected_content_markers(
                    entry,
                    kind=kind,
                    max_depth=_BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_DEPTH,
                    max_entries=_BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_ENTRIES,
                )
            else:
                cm_r = _scan_protected_content_markers(entry, kind=kind)
            if cm_r:
                cand.reasons.append(cm_r)
        if kind == 'work_data_scratch' and not cand.reasons:
            rc_r = _scan_work_data_receipt_markers(entry)
            if rc_r:
                cand.reasons.append(rc_r)
        if check_sparkinfer and not cand.reasons:
            si_r = _match_sparkinfer_revision(entry, host_sparkinfer_revs)
            if si_r:
                cand.reasons.append(si_r)
        if cand.reasons:
            cand.newest = st_e.st_mtime
            return cand
        newest, alloc, inodes, scan_err = _scan_tree(entry, sec_cutoff, stop_early=True, watch_inodes=held_inodes)
        cand.newest, cand.allocated, cand.inodes = newest, alloc, inodes
        if scan_err:
            cand.reasons.append(scan_err)
        elif newest >= sec_cutoff:
            cand.reasons.append('within_grace_window')
        if inodes & held_inodes:
            cand.reasons.append('holds_locked_file')
        if not cand.reasons:
            cand.reason = f'idle_{kind}'
        return cand

    # 10a. G8a: Legacy ~/.cache/cuteafd/{builds,wip-run} (NEVER fidelity/ or builds/wip-* owner dirs).
    if real_legacy_root is not None:
        leg_builds = real_legacy_root / 'builds'
        if _is_real_dir(leg_builds):
            try:
                lb_entries = sorted(leg_builds.iterdir())
            except OSError:
                lb_entries = []
            for child in lb_entries:
                if (
                    child.name.startswith('.')
                    or child.name in PROTECTED_BUILD_STORES
                    or child.name.startswith('wip-')
                    or _is_wip_instance_lock_file(child.name)
                ):
                    continue
                cmode = _lstat_mode(child)
                if cmode is None or stat.S_ISLNK(cmode):
                    continue
                cand = eval_secondary_candidate(
                    child, real_legacy_root, 'legacy_build',
                    min_age_hours=LEGACY_BUILD_MIN_AGE_HOURS, check_sparkinfer=True,
                )
                (kept if cand.reasons else reclaimable).append(cand)
        leg_wip_run = real_legacy_root / 'wip-run'
        if _is_real_dir(leg_wip_run):
            for layout in layouts(leg_wip_run):
                rel_parts = layout.relative_to(leg_wip_run).parts
                leg_inst = rel_parts[0] if len(rel_parts) >= 2 else ''
                cand = eval_secondary_candidate(
                    layout, real_legacy_root, 'legacy_build',
                    min_age_hours=LEGACY_BUILD_MIN_AGE_HOURS, wip_instance=leg_inst,
                )
                (kept if cand.reasons else reclaimable).append(cand)

    # 10b. G8b: Remote peerswarm.state/work/scratch/*.
    if state_root is not None:
        scratch_dir = state_root / 'work' / 'scratch'
        if _is_real_dir(scratch_dir):
            try:
                sc_entries = sorted(scratch_dir.iterdir())
            except OSError:
                sc_entries = []
            for child in sc_entries:
                if child.name.startswith('.'):
                    continue
                cmode = _lstat_mode(child)
                if cmode is None or stat.S_ISLNK(cmode):
                    continue
                cand = eval_secondary_candidate(
                    child, state_root, 'work_scratch',
                    min_age_hours=WORK_SCRATCH_MIN_AGE_HOURS, check_sparkinfer=True,
                )
                (kept if cand.reasons else reclaimable).append(cand)

        # 10c. G6: Remote orphaned NOGIT peers/*/tasks/* snapshot directories (>=72h, no checkpoints/artifacts).
        peers_dir = state_root / 'peers'
        if _is_real_dir(peers_dir):
            try:
                peer_entries = sorted(peers_dir.iterdir())
            except OSError:
                peer_entries = []
            for p_entry in peer_entries:
                if p_entry.name.startswith('.') or not _is_real_dir(p_entry):
                    continue
                tasks_dir = p_entry / 'tasks'
                if not _is_real_dir(tasks_dir):
                    continue
                try:
                    t_entries = sorted(tasks_dir.iterdir())
                except OSError:
                    t_entries = []
                for t_child in t_entries:
                    if t_child.name.startswith('.'):
                        continue
                    tmode = _lstat_mode(t_child)
                    if tmode is None or stat.S_ISLNK(tmode) or not stat.S_ISDIR(tmode):
                        continue
                    cand = eval_secondary_candidate(
                        t_child, state_root, 'remote_task_snapshot',
                        min_age_hours=REMOTE_TASK_SNAPSHOT_MIN_AGE_HOURS, check_sparkinfer=True,
                    )
                    (kept if cand.reasons else reclaimable).append(cand)

    # 10d. G5: Remote /tmp CuteAFD/duel scratch directories (same-UID, >=48h, zero fds/mounts).
    if real_tmp_root is not None:
        try:
            tmp_top = sorted(real_tmp_root.iterdir())
        except OSError:
            tmp_top = []
        for child in tmp_top:
            if not REMOTE_TMP_ALLOWED_RE.fullmatch(child.name):
                continue
            cmode = _lstat_mode(child)
            if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
                continue
            cand = eval_secondary_candidate(
                child, real_tmp_root, 'remote_tmp', min_age_hours=REMOTE_TMP_MIN_AGE_HOURS,
            )
            (kept if cand.reasons else reclaimable).append(cand)

    # 10e. G11: Remote /var/tmp PeerSwarm/CuteAFD scratch directories (same-UID, >=72h, content-guarded).
    if real_var_tmp_root is not None:
        try:
            var_tmp_top = sorted(real_var_tmp_root.iterdir())
        except OSError:
            var_tmp_top = []
        for child in var_tmp_top:
            if not REMOTE_VAR_TMP_ALLOWED_RE.fullmatch(child.name):
                continue
            cmode = _lstat_mode(child)
            if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
                continue
            cand = eval_secondary_candidate(
                child, real_var_tmp_root, 'remote_var_tmp',
                min_age_hours=REMOTE_VAR_TMP_MIN_AGE_HOURS, check_sparkinfer=True,
            )
            (kept if cand.reasons else reclaimable).append(cand)

    # 10f. G13a: Explicit remote_nogit_gc_roots (CuteAFD snapshot, closed DB worktree binding, NOGIT + no nested .git, same-UID, >=72h).
    for wt_extra_root in real_wt_extra_roots:
        try:
            wt_entries = sorted(wt_extra_root.iterdir())
        except OSError:
            wt_entries = []
        for child in wt_entries:
            if child.name.startswith('.'):
                continue
            cmode = _lstat_mode(child)
            if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
                continue
            cand = eval_secondary_candidate(
                child, wt_extra_root, 'remote_worktree_extra',
                min_age_hours=REMOTE_WORKTREE_EXTRA_MIN_AGE_HOURS, check_sparkinfer=True,
            )
            (kept if cand.reasons else reclaimable).append(cand)

    # 10g. G13b: work/data/remote-units TTL (>=14d / 336h, finished jobs only, zero open fds / locks).
    if remote_units_dir is not None and peerswarm_state_dir is not None:
        try:
            ru_entries = sorted(remote_units_dir.iterdir())
        except OSError:
            ru_entries = []
        for child in ru_entries:
            if child.name.startswith('.'):
                continue
            cmode = _lstat_mode(child)
            if cmode is None or stat.S_ISLNK(cmode):
                continue
            is_cdir = stat.S_ISDIR(cmode)
            if not (is_cdir or stat.S_ISREG(cmode)):
                continue
            if not _parse_remote_unit_entry(child.name, is_dir=is_cdir)[0]:
                continue
            cand = eval_secondary_candidate(
                child, peerswarm_state_dir, 'remote_unit',
                min_age_hours=REMOTE_UNIT_MIN_AGE_HOURS,
            )
            (kept if cand.reasons else reclaimable).append(cand)

    # 10h. #1491: Strictly receipt-preserving work/data scratch & anchored Cargo target caches
    #      (>=72h, same-UID, zero active jobs/open items/open fds/mounts/locks; NEVER dated YYYY/,
    #      gc-archive, host-gc, host-storage, remote-units, operator-uploads, or receipt/JSON/log dirs).
    if work_data_dir is not None and peerswarm_state_dir is not None:
        wd_scratch = work_data_dir / 'scratch'
        if _is_real_dir(wd_scratch):
            try:
                wds_entries = sorted(wd_scratch.iterdir())
            except OSError:
                wds_entries = []
            for child in wds_entries:
                if child.name.startswith('.'):
                    continue
                cmode = _lstat_mode(child)
                if cmode is None or stat.S_ISLNK(cmode) or not stat.S_ISDIR(cmode):
                    continue
                cand = eval_secondary_candidate(
                    child, peerswarm_state_dir, 'work_data_scratch',
                    min_age_hours=WORK_DATA_SCRATCH_MIN_AGE_HOURS, check_sparkinfer=True,
                )
                (kept if cand.reasons else reclaimable).append(cand)
        try:
            wd_top_entries = sorted(work_data_dir.iterdir())
        except OSError:
            wd_top_entries = []
        for top_dir in wd_top_entries:
            if (
                top_dir.name.startswith('.')
                or top_dir.name in WORK_DATA_PROTECTED_TOP_DIRS
                or _WORK_DATA_YEAR_OR_DATE_RE.fullmatch(top_dir.name)
            ):
                continue
            tmode = _lstat_mode(top_dir)
            if tmode is None or stat.S_ISLNK(tmode) or not stat.S_ISDIR(tmode):
                continue
            try:
                sub_entries = sorted(top_dir.iterdir())
            except OSError:
                continue
            for sub in sub_entries:
                if not _is_cargo_target_dir_name(sub.name):
                    continue
                smode = _lstat_mode(sub)
                if smode is None or stat.S_ISLNK(smode) or not stat.S_ISDIR(smode):
                    continue
                if not _is_cargo_target_dir_path(str(sub), sub.name):
                    continue
                cand = eval_secondary_candidate(
                    sub, peerswarm_state_dir, 'work_data_build_cache',
                    min_age_hours=WORK_DATA_SCRATCH_MIN_AGE_HOURS, check_sparkinfer=True,
                )
                (kept if cand.reasons else reclaimable).append(cand)

    # 11. G9b: Populate real allocated bytes for kept candidates in plan mode so operators see where space sits.
    if measure_kept:
        for cand in kept:
            if cand.kind == 'remote_unit' and cand.allocated > 0:
                continue
            if cand.allocated == 0 or 'within_grace_window' in cand.reasons:
                cand.allocated = _measure_kept_bytes(cand.path, deadline=measure_deadline)

    return reclaimable, kept, placement_current, warnings


# ------------------------- Top-Level Host Agent Entrypoint -------------------------


# ------------------------- Build-Caches Scope (--class build-caches | all) -------------------------


def _host_arch() -> str:
    m = platform.machine().lower()
    if m in ('amd64', 'x86_64'):
        return 'x86_64'
    if m in ('arm64', 'aarch64'):
        return 'aarch64'
    return m or 'x86_64'


def _discover_present_build_caches(cache_root: Path) -> list[str]:
    """Return sorted relative build-cache paths actually present on this host."""
    if not cache_root.exists() or cache_root.is_symlink() or not cache_root.is_dir():
        return []
    real_root = real(cache_root)
    present: list[str] = []
    arch = _host_arch()
    kache_top = real_root / 'kache'
    if _is_real_dir(kache_top):
        kache_arch = kache_top / arch
        if _is_real_dir(kache_arch):
            present.append(f'kache/{arch}')
    for name in BUILD_CACHE_DIR_NAMES:
        if _is_real_dir(real_root / name):
            present.append(name)
    return sorted(present)


def _kache_next_hints(val: dict) -> list[str]:
    hints: list[str] = []
    for item in (val.get('next') or []):
        if not isinstance(item, dict):
            continue
        argv = [str(x) for x in (item.get('argv') or []) if isinstance(x, str) and x]
        if not argv:
            continue
        why = str(item.get('why') or '').strip()
        if why:
            hints.append(f'kache suggests next: {" ".join(argv)} ({why})')
        else:
            hints.append(f'kache suggests next: {" ".join(argv)}')
    return hints


def _format_kache_max_age(older_hours: float) -> str:
    hours_val, _ = _validate_positive_age(older_hours, scale_to_secs=3600.0, name='older_than_hours')
    bounded_hours = min(hours_val, float(DOCKER_GC_MAX_UNTIL_HOURS))
    if bounded_hours >= 1.0 and abs(bounded_hours - round(bounded_hours)) < 1e-6:
        return f'{int(round(bounded_hours))}h'
    mins = max(1, int(round(bounded_hours * 60.0)))
    return f'{mins}m'


def _resolve_kache_bin(real_root: Path, arch: str, explicit_kache_bin: str | None = None) -> str | None:
    if explicit_kache_bin:
        p = Path(explicit_kache_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        return shutil.which(explicit_kache_bin)
    bundled = real_root / 'tools' / arch / 'kache'
    if bundled.is_file() and os.access(bundled, os.X_OK):
        return str(bundled)
    return shutil.which('kache')


def _kache_daemon_pids(proc_root: Path = Path('/proc')) -> set[int]:
    """Return PIDs of background `kache daemon run` processes (safe to run alongside `kache gc`)."""
    pids: set[int] = set()
    if not proc_root.is_dir():
        return pids
    for proc in proc_root.iterdir():
        if not proc.name.isdigit():
            continue
        try:
            raw = (proc / 'cmdline').read_bytes()
        except OSError:
            continue
        if b'kache' not in raw or b'daemon' not in raw:
            continue
        argv = [p.decode('utf-8', errors='replace') for p in raw.split(b'\0') if p]
        if len(argv) >= 3 and os.path.basename(argv[0]) == 'kache' and argv[1] == 'daemon' and argv[2] == 'run':
            pids.add(int(proc.name))
    return pids


def _plan_host_build_caches(
    cache_root: Path,
    *,
    now_dt: dt.datetime,
    now: float,
    cutoff: float,
    older_hours: float,
    pins: list[PinEntry],
    surviving_mounts: list[tuple[Path, str]],
    busy_paths: dict[Path, set[int]],
    ignore_busy_pids: set[int] | None,
    held_inodes: set[int],
    active_refs: list[dict],
    build_cache_block_reasons: list[str],
    unknown_partial_procs: list[dict],
    explicit_kache_bin: str | None = None,
    scraps_pending_delete: bool = False,
    no_kache: bool = False,
    measure_kept: bool = False,
    measure_deadline: float | None = None,
) -> tuple[list[dict], list[dict], list[str], str]:
    """Plan --class build-caches (kache via CLI + sccache/jit/cargo-home/export-cache)."""
    reclaimable: list[dict] = []
    kept: list[dict] = []
    warnings: list[str] = []
    if not cache_root.exists() or cache_root.is_symlink() or not cache_root.is_dir():
        return reclaimable, kept, warnings, ('skipped_no_kache' if no_kache else 'no_kache_store')

    real_root = real(cache_root)
    broad_roots = _broad_mount_roots(real_root)
    filtered_mounts = _filter_mounts_for_cache_root(surviving_mounts, real_root)
    # G9a: Exited/stopped containers do NOT hold open file handles on shared build caches
    # (sccache, jit, cargo-home, export-cache, kache); only active containers protect them.
    bc_active_refs = [
        r for r in active_refs
        if not (str(r.get('label') or '').startswith('container_cmd_env:') and r.get('container_active') is False)
    ]
    arch = _host_arch()
    partial_reason = ''
    if unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:4])
        partial_reason = f'unreadable_user_procs_fail_closed:{sample}'

    def _entry_inode_dict(p: Path) -> dict | None:
        try:
            st = os.lstat(p)
            return {'dev': st.st_dev, 'ino': st.st_ino}
        except OSError:
            return None

    # 1. kache/<arch> (strictly via host's kache binary matching peerswarm/src/gc.rs:1026-1080).
    kache_dir = real_root / 'kache' / arch
    kache_rel = f'kache/{arch}'
    kache_status = 'no_kache_store'
    if no_kache:
        kache_status = 'skipped_no_kache'
        if _is_real_dir(real_root / 'kache') and _is_real_dir(kache_dir):
            k_kept_bytes = (
                _measure_kept_bytes(kache_dir, noatime=True, deadline=measure_deadline)
                if measure_kept
                else 0
            )
            kept.append({
                'kind': 'kache',
                'cleanup_class': 'build-caches',
                'target': str(kache_dir),
                'rel': kache_rel,
                'bytes': k_kept_bytes,
                'age_hours': round(older_hours, 2),
                'reasons': ['skipped_no_kache'],
                'meta': {
                    'arch': arch,
                    'kache_bin': None,
                    'unused_entries_bytes': 0,
                    'disk_private_bytes': None,
                    'cloned_into_targets_bytes': None,
                    'notes': ['skipped because --no-kache was set'],
                },
            })
    elif not (_is_real_dir(real_root / 'kache') and _is_real_dir(kache_dir)):
        kept.append({
            'kind': 'kache',
            'cleanup_class': 'build-caches',
            'target': str(kache_dir),
            'rel': kache_rel,
            'bytes': 0,
            'age_hours': round(older_hours, 2),
            'reasons': ['no_kache_store'],
            'meta': {
                'arch': arch,
                'kache_bin': _resolve_kache_bin(real_root, arch, explicit_kache_bin),
                'unused_entries_bytes': 0,
                'disk_private_bytes': 0,
                'cloned_into_targets_bytes': 0,
                'notes': ['no kache store present on this host'],
            },
        })
    else:
        kache_status = 'present'
        k_reasons: list[str] = list(build_cache_block_reasons)
        if partial_reason:
            k_reasons.append(partial_reason)
        pin_r = _pin_reason_for_path(kache_dir, pins)
        if pin_r:
            k_reasons.append(pin_r)
        mnt_r = _mount_protection_reason(kache_dir, filtered_mounts, broad_roots=broad_roots, active_only=True)
        if mnt_r:
            k_reasons.append(mnt_r)
        kache_ignore_pids = set(ignore_busy_pids or ()) | _kache_daemon_pids()
        bpath = _find_busy_path(kache_dir, busy_paths, ignore_pids=kache_ignore_pids)
        if bpath is not None:
            k_reasons.append(f'in_use_by_process:{bpath}')
        k_reasons.extend(_active_ref_reasons(
            bc_active_refs, full_path=str(kache_dir), rel_path=kache_rel,
            ignore_pids=kache_ignore_pids,
        ))

        kache_bin = _resolve_kache_bin(real_root, arch, explicit_kache_bin)
        est_bytes = 0
        unused_bytes = 0
        private_bytes: int | None = None
        cloned_bytes: int | None = None
        post_scraps_recheck = False
        notes: list[str] = []

        if not kache_bin:
            k_reasons.append('kache_binary_missing: kache executable not found (fail closed)')
        else:
            env = {**os.environ, 'KACHE_CACHE_DIR': str(kache_dir)}

            def _run_kache_json(args: list[str]) -> tuple[dict | None, str, str]:
                try:
                    res = subprocess.run(
                        [kache_bin, *args],
                        capture_output=True, text=True, env=env, timeout=30,
                    )
                except subprocess.TimeoutExpired:
                    return None, 'timeout', 'timed out after 30s'
                except (OSError, subprocess.SubprocessError) as error:
                    return None, 'spawn_error', str(error)
                if res.returncode != 0:
                    return None, 'nonzero_exit', f'exit {res.returncode}: {res.stderr.strip()[:160]}'
                try:
                    obj = json.loads(res.stdout)
                except ValueError as error:
                    return None, 'malformed_json', str(error)
                if not isinstance(obj, dict):
                    return None, 'malformed_json', 'JSON root is not an object'
                return obj, '', ''

            listed, list_err_code, list_err_detail = _run_kache_json(['list', '--json', '--no-pager'])
            entries = listed.get('entries') if isinstance(listed, dict) else None
            if list_err_code:
                k_reasons.append(f'kache_list_{list_err_code}: {list_err_detail}')
            elif not isinstance(entries, list):
                k_reasons.append('kache_list_malformed_json: missing entries array')
            else:
                cutoff_naive = (now_dt - dt.timedelta(hours=older_hours)).replace(tzinfo=None)
                for e in entries:
                    if not isinstance(e, dict):
                        continue
                    raw_last = e.get('last_accessed')
                    if not isinstance(raw_last, str):
                        continue
                    try:
                        last_dt = dt.datetime.strptime(raw_last.strip()[:19], '%Y-%m-%d %H:%M:%S')
                    except ValueError:
                        continue
                    if last_dt < cutoff_naive:
                        sz = e.get('size')
                        if isinstance(sz, int) and sz > 0:
                            unused_bytes += sz
                if unused_bytes == 0:
                    k_reasons.append('no_kache_entries_older_than_cutoff')
                else:
                    stats, _st_code, _st_detail = _run_kache_json(['stats', '--json'])
                    disk = stats.get('disk') if isinstance(stats, dict) else None
                    raw_priv = disk.get('disk_private_bytes') if isinstance(disk, dict) else None
                    if isinstance(raw_priv, int) and raw_priv >= 0:
                        private_bytes = raw_priv
                        raw_cloned = disk.get('cloned_into_targets_bytes')
                        cloned_bytes = int(raw_cloned) if isinstance(raw_cloned, int) else 0
                        est_bytes = min(unused_bytes, private_bytes)
                        next_hints = _kache_next_hints(stats)
                        notes.append(
                            f'at most {gib(est_bytes)}: entries unused for {older_hours:g}h hold {gib(unused_bytes)}, '
                            f'kache private disk bytes={gib(private_bytes)}, cloned_into_targets={gib(cloned_bytes)}'
                        )
                        if private_bytes == 0:
                            if scraps_pending_delete and not k_reasons:
                                # Under --class all, scraps execute BEFORE build-caches so unlinking stale
                                # build targets may drop hardlinks and expose private kache bytes in Phase 3.
                                post_scraps_recheck = True
                                notes.append(
                                    'scraps run before build-caches; will re-stat kache after target removal'
                                )
                            else:
                                hint_sfx = f'; {"; ".join(next_hints)}' if next_hints else ''
                                k_reasons.append(
                                    f'kache_cloned_into_targets: all of its store is cloned into build targets{hint_sfx}'
                                )
                        notes.extend(next_hints)
                    else:
                        est_bytes = unused_bytes
                        notes.append(
                            f'`{kache_bin} stats --json` gave no private disk size; estimate is unused entries total'
                        )

        item = {
            'kind': 'kache',
            'cleanup_class': 'build-caches',
            'target': str(kache_dir),
            'rel': kache_rel,
            'bytes': est_bytes,
            'age_hours': round(older_hours, 2),
            'meta': {
                'arch': arch,
                'kache_bin': kache_bin,
                'unused_entries_bytes': unused_bytes,
                'disk_private_bytes': private_bytes,
                'cloned_into_targets_bytes': cloned_bytes,
                'post_scraps_recheck': post_scraps_recheck,
                'notes': notes,
            },
        }
        ino = _entry_inode_dict(kache_dir)
        if ino is not None:
            item['inode'] = ino
        if k_reasons:
            if measure_kept and item['bytes'] == 0:
                if isinstance(private_bytes, int) and private_bytes > 0:
                    item['bytes'] = private_bytes
                else:
                    item['bytes'] = _measure_kept_bytes(kache_dir, noatime=True, deadline=measure_deadline)
            item['reasons'] = k_reasons
            kept.append(item)
        else:
            item['reason'] = (
                'kache_unused_entries_after_scraps_unlink'
                if post_scraps_recheck
                else 'kache_unused_entries_older_than_cutoff'
            )
            reclaimable.append(item)

    # 2. Directory build caches: sccache, jit, cargo-home, cargo-home-x86_64, export-cache.
    for bc_name in BUILD_CACHE_DIR_NAMES:
        bc_dir = real_root / bc_name
        if not _is_real_dir(bc_dir):
            continue
        bc_reasons: list[str] = list(build_cache_block_reasons)
        if partial_reason:
            bc_reasons.append(partial_reason)
        pin_r = _pin_reason_for_path(bc_dir, pins)
        if pin_r:
            bc_reasons.append(pin_r)
        mnt_r = _mount_protection_reason(bc_dir, filtered_mounts, broad_roots=broad_roots, active_only=True)
        if mnt_r:
            bc_reasons.append(mnt_r)
        bpath = _find_busy_path(bc_dir, busy_paths, ignore_pids=ignore_busy_pids)
        if bpath is not None:
            bc_reasons.append(f'in_use_by_process:{bpath}')
        bc_reasons.extend(_active_ref_reasons(
            bc_active_refs, full_path=str(bc_dir), rel_path=bc_name,
            ignore_pids=ignore_busy_pids,
        ))
        atime_err, atime_lag_secs = _inspect_build_cache_mount_atime(bc_dir)
        if atime_err:
            bc_reasons.append(atime_err)
        is_noatime_fallback = (not atime_err and atime_lag_secs is None)
        bc_use_atime = not is_noatime_fallback
        bc_atime_lag = 0.0 if is_noatime_fallback else float(atime_lag_secs)
        bc_min_hours = (
            max(float(older_hours), BUILD_CACHE_NOATIME_MIN_AGE_HOURS)
            if is_noatime_fallback
            else float(older_hours)
        )
        bc_cutoff = min(cutoff, now - bc_min_hours * 3600.0) if is_noatime_fallback else cutoff

        newest = 0.0
        allocated = 0
        if not bc_reasons:
            try:
                bc_fd = _open_path_dir_nofollow(bc_dir, noatime=True)
            except OSError as error:
                bc_reasons.append(f'unreadable: {bc_dir} ({error})')
            else:
                try:
                    bc_stat = os.fstat(bc_fd)
                    try:
                        has_children = bool(os.listdir(bc_fd))
                    except OSError as error:
                        bc_reasons.append(f'unreadable: {bc_dir} ({error})')
                        has_children = False
                    if not bc_reasons and not has_children:
                        bc_reasons.append('already_empty')
                    if not bc_reasons and _is_cargo_home_store(bc_name):
                        _, _, cargo_lock_reason = _acquire_cargo_package_cache_locks(
                            bc_fd, bc_name, expected_dev=bc_stat.st_dev, hold=False,
                        )
                        if cargo_lock_reason:
                            bc_reasons.append(cargo_lock_reason)
                    if not bc_reasons:
                        try:
                            has_clearable = _store_has_clearable_entries(
                                bc_fd, bc_name, expected_dev=bc_stat.st_dev,
                            )
                        except OSError as error:
                            bc_reasons.append(f'unreadable: {bc_dir} ({error})')
                            has_clearable = False
                        if not bc_reasons and not has_clearable:
                            bc_reasons.append('already_empty')
                    if not bc_reasons:
                        cand_bc = Candidate(bc_dir, 'build_cache')
                        scan_fd(
                            cand_bc, bc_cutoff,
                            target_fd=bc_fd, target_stat=bc_stat,
                            stop_early=True, use_atime=bc_use_atime,
                            atime_lag_secs=bc_atime_lag,
                            include_dir_mtime=True,
                            watch_inodes=held_inodes,
                        )
                        newest, allocated, inodes, scan_err = (
                            cand_bc.newest, cand_bc.allocated, cand_bc.inodes, cand_bc.reason,
                        )
                        if scan_err:
                            bc_reasons.append(scan_err)
                        elif _is_candidate_recent(
                            cand_bc, bc_cutoff, use_atime=bc_use_atime, atime_lag_secs=bc_atime_lag,
                        ):
                            bc_reasons.append('within_grace_window')
                        if inodes & held_inodes:
                            bc_reasons.append('holds_locked_file')
                finally:
                    os.close(bc_fd)
        else:
            try:
                st_bc = os.lstat(bc_dir)
                newest = st_bc.st_mtime if is_noatime_fallback else max(st_bc.st_atime, st_bc.st_mtime)
            except OSError:
                pass

        bc_meta: dict = {'cache_name': bc_name}
        if is_noatime_fallback:
            bc_meta['atime_mode'] = 'noatime_mtime_fallback'
            bc_meta['min_age_hours'] = bc_min_hours
        item = {
            'kind': 'build_cache',
            'cleanup_class': 'build-caches',
            'target': str(bc_dir),
            'rel': bc_name,
            'bytes': allocated,
            'age_hours': round(max(0.0, (now - newest) / 3600.0), 2) if newest > 0 else 0.0,
            'meta': bc_meta,
        }
        ino = _entry_inode_dict(bc_dir)
        if ino is not None:
            item['inode'] = ino
        if bc_reasons:
            if measure_kept and (item['bytes'] == 0 or 'within_grace_window' in bc_reasons):
                item['bytes'] = _measure_kept_bytes(bc_dir, noatime=True, deadline=measure_deadline)
            item['reasons'] = bc_reasons
            kept.append(item)
        else:
            item['reason'] = 'idle_build_cache_unreferenced'
            reclaimable.append(item)

    return reclaimable, kept, warnings, kache_status


# ------------------------- Safe, Age-Gated Docker Image & Build-Cache GC -------------------------

_SEMVER_TAG_RE = re.compile(r'^v(\d+)\.(\d+)\.(\d+)$')
_PRERELEASE_TAG_RE = re.compile(
    r'^(?:v\d+\.\d+\.\d+-(?:rc|beta|alpha|pending)[A-Za-z0-9._-]*|rc-[A-Za-z0-9._-]+)$'
)
_DEV_TC_TAG_RE = re.compile(r'^tc-([0-9a-f]{8,64})(?:-(?:amd64|arm64))?$')
_DEV_PREV_TAG_RE = re.compile(r'^prev-[0-9a-f]{8,64}$')
_DEV_PINNED_TAG_RE = re.compile(r'^pinned-([0-9a-f]{6,64})-(\d+)$')
_CUTEAFD_RELEASE_REPOS = frozenset({
    'ghcr.io/tpurtell/cuteafd-coordinator',
    'ghcr.io/tpurtell/cuteafd-spark-expert',
    'cuteafd-coordinator',
    'cuteafd-spark-expert',
})
_CUTEAFD_DEV_REPOS = frozenset({
    'cuteafd-dev-local',
    'cuteafd-coordinator-dev',
    'cuteafd-spark-expert-dev',
    'ghcr.io/tpurtell/cuteafd-dev',
})
_CUTEAFD_ERGO_REPO_RE = re.compile(r'^(?:[^/]+/[^/]+/)?cuteafd-ergo[A-Za-z0-9._-]*$')
_CUTEAFD_QUAL_REPO_RE = re.compile(r'^(?:[^/]+/[^/]+/)?cuteafd-[A-Za-z0-9._-]+-qualification$')
_DS41RT_REPO_RE = re.compile(r'^(?:[^/]+/[^/]+/)?ds41rt-[A-Za-z0-9._-]+$')
_CUTEAFD_ANY_REPO_RE = re.compile(r'^(?:ghcr\.io/tpurtell/)?cuteafd(?:-[A-Za-z0-9._-]+)?$')
_PROTECTED_IMAGE_REPO_RE = re.compile(
    r'(?:^|/)nvcr\.io/nvidia/pytorch$|^nvcr\.io/nvidia/pytorch$|(?:^|/)agent-sudo(?:-[A-Za-z0-9._-]*)?$'
)
_DOCKER_SIZE_RE = re.compile(r'^\s*([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)\s*$')
_DOCKER_DF_TS_RE = re.compile(
    r'^(\d{4}-\d{2}-\d{2})\s+(\d{2}:\d{2}:\d{2})(?:\.\d+)?\s+([+-]\d{4})\b'
)
_DOCKER_RECLAIMED_LINE_RE = re.compile(r'Total reclaimed space:\s*([0-9]+(?:\.[0-9]+)?\s*[A-Za-z]+)', re.IGNORECASE)


def _parse_docker_size_bytes(raw) -> int:
    """Parse a Docker human size string (e.g. '13.59GB', '29.7MB', '32B', '1.2GiB') to bytes."""
    if isinstance(raw, (int, float)):
        return max(0, int(raw))
    if not isinstance(raw, str):
        return 0
    text = raw.strip().split('(', 1)[0].strip()
    if not text or text.startswith('-'):
        return 0
    m = _DOCKER_SIZE_RE.match(text)
    if m is None:
        return 0
    val = float(m.group(1))
    unit = m.group(2)
    multipliers = {
        'B': 1,
        'kB': 1000, 'KB': 1000, 'KiB': 1024,
        'MB': 1000 ** 2, 'MiB': 1024 ** 2,
        'GB': 1000 ** 3, 'GiB': 1024 ** 3,
        'TB': 1000 ** 4, 'TiB': 1024 ** 4,
        'PB': 1000 ** 5, 'PiB': 1024 ** 5,
    }
    mult = multipliers.get(unit)
    if mult is None:
        return 0
    return max(0, int(val * mult))


def _parse_docker_df_ts(raw: str | None) -> float:
    """Parse either ISO-8601 or Go ``time.Time`` strings from ``docker system df -v``."""
    if not raw or not isinstance(raw, str):
        return 0.0
    ts = _parse_docker_ts(raw)
    if ts > 0:
        return ts
    m = _DOCKER_DF_TS_RE.match(raw.strip())
    if m is None:
        return 0.0
    date_s, time_s, off_s = m.group(1), m.group(2), m.group(3)
    iso = f'{date_s}T{time_s}{off_s[:3]}:{off_s[3:]}'
    return _parse_docker_ts(iso)


def _parse_semver_tag(tag: str) -> tuple[int, int, int] | None:
    m = _SEMVER_TAG_RE.fullmatch(tag.strip())
    if m is None:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def _split_image_repo_tag(raw_tag: str) -> tuple[str, str]:
    """Split ``repo[:port/name]:tag`` into ``(repo, tag)``."""
    s = raw_tag.strip()
    if ':' not in s:
        return s, ''
    last_colon = s.rfind(':')
    last_slash = s.rfind('/')
    if last_colon > last_slash:
        return s[:last_colon], s[last_colon + 1:]
    return s, ''


def _normalize_image_id(raw: str) -> str:
    s = (raw or '').strip().lower()
    if s.startswith('sha256:'):
        return s
    if HEX64_RE.fullmatch(s):
        return f'sha256:{s}'
    return s


def _inspect_docker_images(
    docker_bin: str = 'docker',
    *,
    require_docker: bool = True,
) -> tuple[list[dict] | None, str]:
    """List top-level & dangling Docker images and inspect them in one batch (retries on vanished IDs)."""
    if not docker_available(docker_bin):
        if require_docker:
            return None, f'docker CLI not found ({docker_bin!r}); expected-docker host failing closed'
        return [], ''
    last_err = ''
    for attempt in range(DOCKER_SNAPSHOT_ATTEMPTS):
        try:
            listed = subprocess.run(
                [docker_bin, 'images', '-q', '--no-trunc'],
                capture_output=True, text=True, timeout=30,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f'docker images failed: {exc}'
        if listed.returncode != 0:
            return None, f'docker images exited {listed.returncode}: {listed.stderr.strip()}'
        ids = list(dict.fromkeys(ln.strip() for ln in listed.stdout.splitlines() if ln.strip()))
        if not ids:
            return [], ''
        try:
            insp = subprocess.run(
                [docker_bin, 'image', 'inspect', *ids],
                capture_output=True, text=True, timeout=60,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return None, f'docker image inspect failed: {exc}'
        if insp.returncode == 0:
            try:
                parsed = json.loads(insp.stdout)
            except ValueError as err:
                return None, f'docker image inspect returned invalid JSON: {err}'
            if not isinstance(parsed, list) or not all(isinstance(x, dict) for x in parsed):
                return None, 'docker image inspect did not return a JSON array of objects'
            return parsed, ''
        last_err = f'docker image inspect exited {insp.returncode}: {insp.stderr.strip()}'
        if attempt + 1 < DOCKER_SNAPSHOT_ATTEMPTS and _only_vanished_containers(insp.stderr, ids):
            continue
        return None, last_err
    return None, last_err


def _inspect_single_docker_image(
    image_id: str,
    *,
    docker_bin: str = 'docker',
) -> tuple[dict | None, str]:
    """Targeted single-image inspect; returns (img_dict, '') or (None, 'gone') or (None, error)."""
    try:
        res = subprocess.run(
            [docker_bin, 'image', 'inspect', image_id],
            capture_output=True, text=True, timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f'docker image inspect {image_id[:19]} failed: {exc}'
    if res.returncode != 0:
        err = res.stderr.strip()
        if 'no such image' in err.lower() or 'no such object' in err.lower():
            return None, 'gone'
        return None, f'docker image inspect {image_id[:19]} exited {res.returncode}: {err}'
    try:
        parsed = json.loads(res.stdout)
    except ValueError as err:
        return None, f'docker image inspect returned invalid JSON: {err}'
    if not isinstance(parsed, list) or not parsed or not isinstance(parsed[0], dict):
        return None, 'gone'
    return parsed[0], ''


def _inspect_docker_df(
    docker_bin: str = 'docker',
) -> tuple[dict[str, int], dict | None]:
    """Best-effort read-only ``docker system df`` inspection for unique image sizes & build cache."""
    unique_by_id: dict[str, int] = {}
    bc_info: dict | None = None
    if not docker_available(docker_bin):
        return unique_by_id, bc_info
    try:
        res = subprocess.run(
            [docker_bin, 'system', 'df', '-v', '--format', 'json'],
            capture_output=True, text=True, timeout=45,
        )
    except (OSError, subprocess.SubprocessError):
        res = None
    if res is not None and res.returncode == 0 and res.stdout.strip():
        try:
            data = json.loads(res.stdout)
        except ValueError:
            data = None
        if isinstance(data, dict):
            for img in (data.get('Images') or []):
                if not isinstance(img, dict):
                    continue
                iid = _normalize_image_id(str(img.get('ID') or ''))
                if not iid:
                    continue
                uniq = _parse_docker_size_bytes(img.get('UniqueSize'))
                if uniq > 0 and iid not in unique_by_id:
                    unique_by_id[iid] = uniq
            if isinstance(data.get('BuildCache'), list):
                bc_info = {'mode': 'verbose', 'records': data['BuildCache']}
                return unique_by_id, bc_info
    # Fallback summary via `docker system df --format '{{json .}}'`
    try:
        res2 = subprocess.run(
            [docker_bin, 'system', 'df', '--format', '{{json .}}'],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return unique_by_id, bc_info
    if res2.returncode == 0:
        for line in res2.stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict) and str(obj.get('Type') or '').strip().lower() == 'build cache':
                bc_info = {
                    'mode': 'summary',
                    'total_count': int(str(obj.get('TotalCount') or '0').strip() or '0'),
                    'active': int(str(obj.get('Active') or '0').strip() or '0'),
                    'size_bytes': _parse_docker_size_bytes(obj.get('Size')),
                    'reclaimable_bytes': _parse_docker_size_bytes(obj.get('Reclaimable')),
                }
                break
    return unique_by_id, bc_info


def _active_docker_build_pids(proc_root: Path = Path('/proc')) -> list[str]:
    """Detect any live host process running ``docker build`` / ``docker buildx`` / CuteAFD image builds."""
    hits: list[str] = []
    if not proc_root.is_dir():
        return hits
    my_pid = os.getpid()
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return hits
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == my_pid:
            continue
        try:
            raw = (proc_root / name / 'cmdline').read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode('utf-8', errors='replace') for p in raw.split(b'\0') if p]
        if not parts:
            continue
        joined = ' '.join(parts)
        exe0 = Path(parts[0]).name
        is_docker_build = False
        if exe0 in ('docker', 'podman', 'docker-buildx', 'buildkitd'):
            for tok in parts[1:]:
                if tok in ('build', 'buildx'):
                    is_docker_build = True
                    break
                if not tok.startswith('-'):
                    break
            if exe0 in ('docker-buildx',):
                is_docker_build = True
        elif any(h in joined for h in ('build-dev-images.sh', 'build-release-artifacts.sh', 'docker/Dockerfile')):
            is_docker_build = True
        if is_docker_build:
            hits.append(f'{pid}:{exe0}')
    return hits


def _image_matches_active_refs(
    img_id: str,
    repo_tags: list[str],
    repo_digests: list[str],
    active_refs: list[dict],
) -> list[str]:
    """Return protection reasons when an active job, lease, driver, or systemd unit names this image."""
    reasons: list[str] = []
    norm_id = _normalize_image_id(img_id)
    hex_id = norm_id[len('sha256:'):] if norm_id.startswith('sha256:') else norm_id
    needles: list[str] = []
    if norm_id:
        needles.append(norm_id)
    if len(hex_id) >= 12:
        needles.append(f'sha256:{hex_id[:12]}')
        if len(hex_id) == 64:
            needles.append(hex_id)
    for t in repo_tags:
        if t and t != '<none>:<none>':
            needles.append(t)
    for d in repo_digests:
        if d:
            needles.append(d)
    if not needles:
        return reasons
    seen_labels: set[str] = set()
    for ref in active_refs:
        if not isinstance(ref, dict):
            continue
        label = str(ref.get('label') or 'active_ref')
        if label in seen_labels:
            continue
        haystacks: list[str] = []
        txt = ref.get('text')
        if isinstance(txt, str) and txt:
            haystacks.append(txt)
        for tok in (ref.get('tokens') or ()):
            if isinstance(tok, str) and tok:
                haystacks.append(tok)
        if not haystacks:
            continue
        matched = False
        for hay in haystacks:
            for needle in needles:
                if needle in hay:
                    matched = True
                    break
            if matched:
                break
        if matched:
            seen_labels.add(label)
            reasons.append(f'referenced_by_active_ref:{label}')
    return reasons


def _has_cuteafd_image_label(labels: dict | None) -> bool:
    """Return True iff Docker image labels explicitly mark this image as CuteAFD-owned."""
    if not isinstance(labels, dict):
        return False
    for k, v in labels.items():
        if not isinstance(k, str):
            continue
        k_low = k.strip().lower()
        v_str = str(v or '').strip()
        if k_low.startswith('cuteafd.') and v_str:
            return True
        if k_low == 'org.opencontainers.image.source' and 'cuteafd' in v_str.lower():
            return True
    return False


def _active_local_wip_sh_pids(proc_root: Path = Path('/proc')) -> list[str]:
    """Detect any live local ``wip.sh`` process (used when running directly on the controller)."""
    hits: list[str] = []
    if not proc_root.is_dir():
        return hits
    my_pid = os.getpid()
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return hits
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == my_pid:
            continue
        try:
            raw = (proc_root / name / 'cmdline').read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        parts = [p.decode('utf-8', errors='replace') for p in raw.split(b'\0') if p]
        if not parts:
            continue
        if any(Path(tok).name == 'wip.sh' or tok.endswith('/wip.sh') for tok in parts[:4]):
            hits.append(f'{pid}:wip.sh')
    return hits


def _pid_alive(
    pid: int,
    live_pids: set[int] | frozenset[int] | None = None,
    *,
    fail_closed_if_none: bool = False,
) -> bool:
    """Return True if ``pid`` is currently alive (fail-closed when ``live_pids`` is unavailable on remote)."""
    if pid <= 0:
        return True
    if live_pids is not None:
        return pid in live_pids
    if fail_closed_if_none:
        return True
    if Path(f'/proc/{pid}').exists():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True


def _is_dead_pinned_dev_tag(
    full_tag: str,
    live_pids: set[int] | frozenset[int] | None = None,
    *,
    controller_wip_sh_active: bool = False,
    fail_closed_if_none: bool = False,
) -> tuple[bool, int | None]:
    """Return ``(is_dead_pinned_tag, pid)`` for CuteAFD dev ``:pinned-<sha>-<pid>`` tags.

    The ``<pid>`` in ``:pinned-<sha>-<pid>`` is the controller's (``raptor``) ``wip.sh``
    ``$BASHPID`` (``wip.sh:1231``), NOT a remote Spark PID. Fails closed (returns ``False``)
    whenever any ``wip.sh`` runs on the controller or controller ``live_pids`` is unavailable.
    """
    repo, tag = _split_image_repo_tag(full_tag)
    if repo not in _CUTEAFD_DEV_REPOS:
        return False, None
    m = _DEV_PINNED_TAG_RE.fullmatch(tag)
    if m is None:
        return False, None
    pid = int(m.group(2))
    if controller_wip_sh_active:
        return False, pid
    return (not _pid_alive(pid, live_pids, fail_closed_if_none=fail_closed_if_none)), pid


def _is_managed_cuteafd_digest_repo(repo: str) -> bool:
    """Return True only when a RepoDigests repository is in the managed CuteAFD allowlist."""
    r = repo.strip()
    if not r or _PROTECTED_IMAGE_REPO_RE.search(r):
        return False
    return bool(
        r in _CUTEAFD_RELEASE_REPOS
        or r in _CUTEAFD_DEV_REPOS
        or _CUTEAFD_ANY_REPO_RE.fullmatch(r)
        or _CUTEAFD_ERGO_REPO_RE.fullmatch(r)
        or _CUTEAFD_QUAL_REPO_RE.fullmatch(r)
        or _DS41RT_REPO_RE.fullmatch(r)
    )


def _classify_docker_image_rm_conflict(stderr_text: str) -> str | None:
    """Classify non-forced ``docker image rm --no-prune <id>`` daemon conflict errors as skip reasons."""
    low = (stderr_text or '').strip().lower()
    if not low:
        return None
    if 'multiple repositories' in low or 'multiple tags' in low:
        return 'docker_image_rm_conflict:multiple_references'
    if ('being used by' in low or 'used by' in low) and 'container' in low:
        return 'docker_image_rm_conflict:used_by_container'
    if 'dependent child image' in low or 'child image' in low:
        return 'docker_image_rm_conflict:dependent_child_image'
    if 'conflict' in low and (
        'unable to delete' in low
        or 'must be forced' in low
        or 'cannot be forced' in low
        or 'referenced' in low
    ):
        return 'docker_image_rm_conflict:daemon_conflict'
    return None


def _classify_docker_image_tags(
    img_id: str,
    repo_tags: list[str],
    repo_digests: list[str],
    *,
    current_dev_toolchain: str,
    current_base_digests: set[str],
    current_release_tag: str,
    newest_release_by_repo: dict[str, tuple[int, int, int]],
    live_pids: set[int] | frozenset[int] | None = None,
    controller_wip_sh_active: bool = False,
    fail_closed_live_pids: bool = False,
    img_labels: dict | None = None,
    created_ts: float = 0.0,
    now: float = 0.0,
    older_hours: float = DOCKER_GC_MIN_AGE_HOURS,
    newest_created_by_repo: dict[str, float] | None = None,
    open_item_ids: set[int] | frozenset[int] = frozenset(),
) -> tuple[str | None, list[str]]:
    """Classify a Docker image into ``(stale_reason_or_None, protect_reasons)``.

    Fail-closed allowlist: an image is targetable ONLY when it carries at least one clean
    ``RepoTag`` and EVERY tag AND EVERY digest repository is explicitly a managed stale
    CuteAFD artifact, with zero protected base/release/latest/current-toolchain/unmanaged
    references.

    Untagged / dangling ``<none>:<none>`` images (``len(clean_tags) == 0``) are deferred with
    ``dangling_requires_writer_exclusion``: absent Docker daemon writer exclusion or atomic
    conditional delete, a concurrent standalone ``docker tag`` attaching a sole ``:latest``
    tag after final inspect (e.g. during ``gc.delete_intent``) would be removed by non-forced
    ``docker image rm --no-prune <id>`` (Moby ``daemon/images/image_delete.go``).
    """
    protect: list[str] = []
    stale_reasons: list[str] = []
    norm_id = _normalize_image_id(img_id)
    if norm_id in current_base_digests:
        protect.append('protected_base_image_digest')

    for rd in repo_digests:
        rd_s = rd.strip()
        if not rd_s or rd_s == '<none>@<none>':
            continue
        if '@' not in rd_s:
            protect.append(f'unmanaged_digest_pinned_image:{rd_s}')
            continue
        d_repo, d_dig = rd_s.split('@', 1)
        d_repo = d_repo.strip()
        if _normalize_image_id(d_dig) in current_base_digests:
            protect.append('protected_base_image_digest')
        if _PROTECTED_IMAGE_REPO_RE.search(d_repo):
            protect.append(f'protected_base_image:{d_repo}')
        elif not _is_managed_cuteafd_digest_repo(d_repo):
            protect.append(f'unmanaged_digest_pinned_image:{d_repo}')

    clean_tags = [t for t in repo_tags if t and t != '<none>:<none>']
    if not clean_tags:
        protect.append('dangling_requires_writer_exclusion')
        return None, list(dict.fromkeys(protect))

    cur_rel_ver = _parse_semver_tag(current_release_tag) if current_release_tag else None
    has_cuteafd_label = _has_cuteafd_image_label(img_labels)
    qual_min_hours = max(float(older_hours), QUAL_IMAGE_MIN_AGE_HOURS)
    qual_age_ok = bool(created_ts > 0 and now > 0 and (now - created_ts) >= qual_min_hours * 3600.0)
    for full_tag in clean_tags:
        repo, tag = _split_image_repo_tag(full_tag)
        if tag == 'latest':
            protect.append(f'protected_latest_tag:{full_tag}')
            continue
        if _PROTECTED_IMAGE_REPO_RE.search(repo):
            protect.append(f'protected_base_image:{full_tag}')
            continue
        if repo in _CUTEAFD_RELEASE_REPOS:
            if current_release_tag and tag == current_release_tag:
                protect.append(f'protected_current_release_tag:{full_tag}')
                continue
            ver = _parse_semver_tag(tag)
            if ver is not None:
                newest_ver = newest_release_by_repo.get(repo)
                top_ver = max(v for v in (cur_rel_ver, newest_ver) if v is not None) if (cur_rel_ver or newest_ver) else None
                if top_ver is not None and ver < top_ver:
                    stale_reasons.append('stale_old_release_image')
                else:
                    protect.append(f'protected_current_release_tag:{full_tag}')
                continue
            if _PRERELEASE_TAG_RE.fullmatch(tag):
                stale_reasons.append('stale_rc_image')
                continue
            protect.append(f'unmanaged_image_tag:{full_tag}')
            continue
        if repo in _CUTEAFD_DEV_REPOS:
            tc_m = _DEV_TC_TAG_RE.fullmatch(tag)
            if tc_m is not None:
                if not current_dev_toolchain:
                    protect.append(f'current_dev_toolchain_unknown:{full_tag}')
                elif tc_m.group(1) == current_dev_toolchain:
                    protect.append(f'protected_current_dev_toolchain:{full_tag}')
                else:
                    stale_reasons.append('stale_dev_toolchain_image')
                continue
            if _DEV_PREV_TAG_RE.fullmatch(tag):
                stale_reasons.append('stale_prev_dev_image')
                continue
            pin_m = _DEV_PINNED_TAG_RE.fullmatch(tag)
            if pin_m is not None:
                pin_pid = int(pin_m.group(2))
                if controller_wip_sh_active:
                    protect.append(f'protected_active_wip_sh_on_controller:{full_tag}')
                elif fail_closed_live_pids and live_pids is None:
                    protect.append(f'protected_controller_live_pids_unavailable:{full_tag}')
                elif _pid_alive(pin_pid, live_pids, fail_closed_if_none=fail_closed_live_pids):
                    protect.append(f'protected_live_pinned_dev_tag:{full_tag}')
                else:
                    stale_reasons.append('stale_orphaned_pinned_dev_image')
                continue
            protect.append(f'protected_dev_image_tag:{full_tag}')
            continue
        if _CUTEAFD_ERGO_REPO_RE.fullmatch(repo):
            stale_reasons.append('stale_ergo_image')
            continue
        if _CUTEAFD_QUAL_REPO_RE.fullmatch(repo):
            open_r = _matching_open_item_reason(full_tag, open_item_ids)
            if open_r:
                protect.append(open_r)
                continue
            if not qual_age_ok:
                protect.append(f'within_qualification_grace_window:min_{qual_min_hours:g}h')
                continue
            newest_repo_ts = (newest_created_by_repo or {}).get(repo, 0.0)
            is_superseded_in_repo = bool(created_ts > 0 and newest_repo_ts > created_ts)
            if has_cuteafd_label or is_superseded_in_repo:
                stale_reasons.append('stale_qualification_image')
            else:
                protect.append(f'protected_unlabeled_newest_qualification_image:{full_tag}')
            continue
        if _DS41RT_REPO_RE.fullmatch(repo):
            open_r = _matching_open_item_reason(full_tag, open_item_ids)
            if open_r:
                protect.append(open_r)
                continue
            if not qual_age_ok:
                protect.append(f'within_qualification_grace_window:min_{qual_min_hours:g}h')
                continue
            newest_repo_ts = (newest_created_by_repo or {}).get(repo, 0.0)
            is_superseded_in_repo = bool(created_ts > 0 and newest_repo_ts > created_ts)
            if has_cuteafd_label and is_superseded_in_repo:
                stale_reasons.append('stale_ds41rt_image')
            else:
                protect.append(f'protected_ds41rt_image_requires_label_and_newer:{full_tag}')
            continue
        protect.append(f'unmanaged_non_cuteafd_image:{full_tag}')

    if protect:
        return None, list(dict.fromkeys(protect))
    if stale_reasons:
        return stale_reasons[0], []
    return None, ['unmanaged_non_cuteafd_image']


def _plan_host_docker_gc(
    *,
    now: float,
    older_hours: float,
    containers: list[ContainerInfo],
    surviving_containers: list[ContainerInfo],
    reclaimable_container_infos: list[ContainerInfo],
    images: list[dict],
    unique_size_by_id: dict[str, int],
    build_cache_df: dict | None,
    active_refs: list[dict],
    pins: list[PinEntry],
    build_cache_block_reasons: list[str],
    unknown_partial_procs: list[dict],
    current_dev_toolchain: str = '',
    current_base_digests: tuple[str, ...] | list[str] = (),
    current_release_tag: str = '',
    active_build_pids: list[str] | None = None,
    wip_liveness_block_reasons: list[str] | None = None,
    wip_liveness_blocks: list[dict] | None = None,
    live_pids: set[int] | frozenset[int] | None = None,
    controller_wip_sh_active: bool = False,
    fail_closed_live_pids: bool = False,
    open_item_ids: set[int] | frozenset[int] = frozenset(),
) -> tuple[list[dict], list[dict], list[str]]:
    """Plan safe, age-gated (>=48h) unused Docker image and Docker build-cache GC."""
    older_hours_f, _ = _validate_positive_age(
        older_hours, scale_to_secs=3600.0, name='older_hours', now=now,
    )
    docker_older_hours = max(older_hours_f, DOCKER_GC_MIN_AGE_HOURS)
    docker_age_secs = docker_older_hours * 3600.0
    docker_cutoff = now - docker_age_secs
    if not math.isfinite(docker_age_secs) or not math.isfinite(docker_cutoff):
        raise ValueError(
            f'invalid older_hours: {older_hours!r} (must be finite and positive; duration overflows seconds)'
        )
    reclaimable: list[dict] = []
    kept: list[dict] = []
    warnings: list[str] = []
    build_procs = active_build_pids if active_build_pids is not None else _active_docker_build_pids()

    partial_reason = ''
    if unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:4])
        partial_reason = f'unreadable_user_procs_fail_closed:{sample}'

    liveness_block_reasons: list[str] = []
    seen_liveness_reasons: set[str] = set()
    for blk in (wip_liveness_blocks or ()):
        r = blk if isinstance(blk, str) else (str(blk.get('reason') or '') if isinstance(blk, dict) else '')
        if r and r not in seen_liveness_reasons:
            seen_liveness_reasons.add(r)
            liveness_block_reasons.append(r)
    for r in (wip_liveness_block_reasons or ()):
        rs = str(r or '')
        if rs and rs not in seen_liveness_reasons:
            seen_liveness_reasons.add(rs)
            liveness_block_reasons.append(rs)

    # Build container -> image maps for surviving vs reclaimable containers.
    surv_by_img_id: dict[str, list[str]] = {}
    surv_by_ref: dict[str, list[str]] = {}
    for c in surviving_containers:
        nid = _normalize_image_id(c.image_id)
        if nid:
            surv_by_img_id.setdefault(nid, []).append(c.name)
        if c.image_ref:
            surv_by_ref.setdefault(c.image_ref, []).append(c.name)
            nref = _normalize_image_id(c.image_ref)
            if nref:
                surv_by_img_id.setdefault(nref, []).append(c.name)

    recl_by_img_id: dict[str, list[tuple[str, str]]] = {}
    recl_by_ref: dict[str, list[tuple[str, str]]] = {}
    for c in reclaimable_container_infos:
        pair = (c.container_id, c.name)
        nid = _normalize_image_id(c.image_id)
        if nid:
            recl_by_img_id.setdefault(nid, []).append(pair)
        if c.image_ref:
            recl_by_ref.setdefault(c.image_ref, []).append(pair)
            nref = _normalize_image_id(c.image_ref)
            if nref:
                recl_by_img_id.setdefault(nref, []).append(pair)

    base_digests_set = {_normalize_image_id(d) for d in current_base_digests if d}

    # Discover highest semver release tag and newest Created timestamp per repo present on this host.
    newest_release_by_repo: dict[str, tuple[int, int, int]] = {}
    newest_created_by_repo: dict[str, float] = {}
    for img in images:
        img_cts = _parse_docker_ts(img.get('Created'))
        for full_tag in (img.get('RepoTags') or ()):
            if not isinstance(full_tag, str) or full_tag == '<none>:<none>':
                continue
            repo, tag = _split_image_repo_tag(full_tag)
            if img_cts > newest_created_by_repo.get(repo, 0.0):
                newest_created_by_repo[repo] = img_cts
            if repo in _CUTEAFD_RELEASE_REPOS:
                ver = _parse_semver_tag(tag)
                if ver is not None:
                    prev = newest_release_by_repo.get(repo)
                    if prev is None or ver > prev:
                        newest_release_by_repo[repo] = ver

    # Evaluate each image first; then propagate parent-of-kept protection.
    parent_by_id: dict[str, str] = {}
    prelim_reclaimable: list[dict] = []
    kept_ids: set[str] = set()

    for img in images:
        img_id = _normalize_image_id(str(img.get('Id') or ''))
        if not img_id:
            continue
        parent_id = _normalize_image_id(str(img.get('Parent') or ''))
        if parent_id:
            parent_by_id[img_id] = parent_id
        raw_tags = [str(t) for t in (img.get('RepoTags') or ()) if isinstance(t, str)]
        clean_tags = [t for t in raw_tags if t and t != '<none>:<none>']
        raw_digests = [str(d) for d in (img.get('RepoDigests') or ()) if isinstance(d, str) and d]
        img_cfg = img.get('Config') if isinstance(img.get('Config'), dict) else {}
        img_labels = img_cfg.get('Labels') if isinstance(img_cfg.get('Labels'), dict) else {}
        created_ts = _parse_docker_ts(img.get('Created'))
        age_hours = round(max(0.0, (now - created_ts) / 3600.0), 2) if created_ts > 0 else 0.0
        est_bytes = unique_size_by_id.get(img_id)
        if est_bytes is None:
            raw_sz = img.get('Size')
            est_bytes = int(raw_sz) if isinstance(raw_sz, (int, float)) and raw_sz > 0 else 0

        display_target = clean_tags[0] if clean_tags else f'<none>:<none> ({img_id[:19]})'
        reasons: list[str] = []
        if partial_reason:
            reasons.append(partial_reason)
        if liveness_block_reasons:
            reasons.extend(liveness_block_reasons)
        if not clean_tags and build_procs:
            reasons.append(f'active_docker_build_process:{",".join(build_procs[:4])}')

        # 1. Surviving container references (running OR kept Exited!).
        using_cnames: set[str] = set(surv_by_img_id.get(img_id) or ())
        hex_part = img_id[len('sha256:'):] if img_id.startswith('sha256:') else img_id
        for cref, cnames in surv_by_ref.items():
            cref_hex = cref.lower().removeprefix('sha256:')
            if cref in clean_tags or cref in raw_digests or (hex_part and len(cref_hex) >= 12 and hex_part.startswith(cref_hex)):
                using_cnames.update(cnames)
        if using_cnames:
            reasons.append(f'used_by_container:{",".join(sorted(using_cnames))}')

        # 2. Age gate (>=48h minimum, even when --older-than-hours < 48).
        img_age_reason = ''
        if created_ts <= 0:
            img_age_reason = 'unparseable_image_timestamp'
            reasons.append(img_age_reason)
        elif created_ts >= docker_cutoff:
            img_age_reason = f'within_docker_grace_window:age_{age_hours:g}h_lt_{docker_older_hours:g}h'
            reasons.append(img_age_reason)

        # 3. Active PeerSwarm jobs/leases/drivers/systemd references.
        img_active_ref_reasons = _image_matches_active_refs(img_id, clean_tags, raw_digests, active_refs)
        reasons.extend(img_active_ref_reasons)

        # 4. Evidence pins mentioning image ID or tag.
        img_pin_reason = ''
        for pin in pins:
            hay = f'{pin.rel} {pin.reason}'
            if (hex_part and hex_part[:12] in hay) or any(t in hay for t in clean_tags):
                img_pin_reason = f'evidence_pin:{pin.owner}'
                reasons.append(img_pin_reason)
                break

        # 5. Tag/digest policy classification (fail-closed allowlist).
        stale_reason, tag_protect = _classify_docker_image_tags(
            img_id,
            clean_tags,
            raw_digests,
            current_dev_toolchain=current_dev_toolchain,
            current_base_digests=base_digests_set,
            current_release_tag=current_release_tag,
            newest_release_by_repo=newest_release_by_repo,
            live_pids=live_pids,
            controller_wip_sh_active=controller_wip_sh_active,
            fail_closed_live_pids=fail_closed_live_pids,
            img_labels=img_labels,
            created_ts=created_ts,
            now=now,
            older_hours=docker_older_hours,
            newest_created_by_repo=newest_created_by_repo,
            open_item_ids=open_item_ids,
        )
        reasons.extend(tag_protect)
        if not clean_tags and 'dangling_requires_writer_exclusion' not in reasons:
            reasons.append('dangling_requires_writer_exclusion')
        if not stale_reason and not reasons:
            reasons.append('unmanaged_non_cuteafd_image')

        # G4: Emit safe alias-only untag candidates for orphaned `:pinned-<sha>-<dead_pid>` tags
        # on multi-tag images (`len(clean_tags) >= 2`). Untagging ONLY removes the dead alias tag
        # while keeping at least one surviving tag on the image (never deleting the image itself),
        # and honors ALL image-level protections (age >= 48h, surviving container usage, image pins,
        # image active_refs, base/unmanaged digest protection, active controller wip.sh, and
        # controller live_pids availability).
        if len(clean_tags) >= 2:
            img_level_untag_blocks: list[str] = []
            if partial_reason:
                img_level_untag_blocks.append(partial_reason)
            if liveness_block_reasons:
                img_level_untag_blocks.extend(liveness_block_reasons)
            if build_procs:
                img_level_untag_blocks.append(f'active_docker_build_process:{",".join(build_procs[:4])}')
            if controller_wip_sh_active:
                img_level_untag_blocks.append('protected_active_wip_sh_on_controller')
            if fail_closed_live_pids and live_pids is None:
                img_level_untag_blocks.append('protected_controller_live_pids_unavailable')
            if img_age_reason:
                img_level_untag_blocks.append(img_age_reason)
            if using_cnames:
                img_level_untag_blocks.append(f'used_by_container:{",".join(sorted(using_cnames))}')
            img_level_untag_blocks.extend(img_active_ref_reasons)
            if img_pin_reason:
                img_level_untag_blocks.append(img_pin_reason)
            for tp in tag_protect:
                if tp.startswith(('protected_base_image', 'unmanaged_')):
                    img_level_untag_blocks.append(tp)

            dead_pinned_tags: list[tuple[str, int]] = []
            for ft in clean_tags:
                is_dead_pin, pin_pid = _is_dead_pinned_dev_tag(
                    ft,
                    live_pids,
                    controller_wip_sh_active=controller_wip_sh_active,
                    fail_closed_if_none=fail_closed_live_pids,
                )
                if is_dead_pin and pin_pid is not None:
                    dead_pinned_tags.append((ft, pin_pid))
            # Never emit untags for ALL tags on an image — leave at least 1 tag so untag stays alias-only.
            max_untags = len(clean_tags) - 1
            for ft, pin_pid in dead_pinned_tags[:max_untags]:
                tag_reasons: list[str] = list(img_level_untag_blocks)
                tag_ctrs = sorted(set(surv_by_ref.get(ft) or ()))
                if tag_ctrs:
                    tag_reasons.append(f'used_by_container:{",".join(tag_ctrs)}')
                tag_reasons.extend(_image_matches_active_refs('', [ft], [], active_refs))
                for pin in pins:
                    if ft in f'{pin.rel} {pin.reason}':
                        tag_reasons.append(f'evidence_pin:{pin.owner}')
                        break
                tag_item = {
                    'kind': 'docker_image_tag',
                    'cleanup_class': 'docker',
                    'id': img_id,
                    'short_id': img_id.removeprefix('sha256:')[:12],
                    'target': ft,
                    'rel': f'docker/tag/{ft}',
                    'bytes': 0,
                    'age_hours': age_hours,
                    'meta': {
                        'image_id': img_id,
                        'tag': ft,
                        'dead_pid': pin_pid,
                    },
                }
                if tag_reasons:
                    tag_item['reasons'] = list(dict.fromkeys(tag_reasons))
                    kept.append(tag_item)
                else:
                    tag_item['reason'] = f'orphaned_pinned_dev_tag:pid_{pin_pid}_dead'
                    reclaimable.append(tag_item)

        # Single-pass container dependency tracking (for --class all when a dead WIP container used this image).
        dep_pairs: dict[str, str] = {}
        for cid, cname in (recl_by_img_id.get(img_id) or ()):
            dep_pairs.setdefault(cid, cname)
        for cref, pairs in recl_by_ref.items():
            cref_hex = cref.lower().removeprefix('sha256:')
            if cref in clean_tags or cref in raw_digests or (hex_part and len(cref_hex) >= 12 and hex_part.startswith(cref_hex)):
                for cid, cname in pairs:
                    dep_pairs.setdefault(cid, cname)

        meta: dict = {
            'repo_tags': clean_tags,
            'repo_digests': raw_digests,
            'min_age_hours': docker_older_hours,
        }
        if dep_pairs:
            sorted_deps = sorted(dep_pairs.items(), key=lambda x: (x[1], x[0]))
            meta['depends_on_container_ids'] = [cid for cid, _ in sorted_deps]
            meta['depends_on_containers'] = [cname for _, cname in sorted_deps]

        item = {
            'kind': 'docker_image',
            'cleanup_class': 'docker',
            'id': img_id,
            'short_id': img_id.removeprefix('sha256:')[:12],
            'target': display_target,
            'rel': f'docker/image/{display_target}',
            'bytes': est_bytes,
            'age_hours': age_hours,
            'meta': meta,
        }
        if reasons:
            item['reasons'] = list(dict.fromkeys(reasons))
            kept.append(item)
            kept_ids.add(img_id)
        else:
            item['reason'] = (
                f'{stale_reason} (idle_after_container_removal)'
                if dep_pairs
                else (stale_reason or 'stale_docker_image')
            )
            prelim_reclaimable.append(item)

    # Protect ancestors (Parent chain) of every kept image.
    protected_parents: set[str] = set()
    stack = list(kept_ids)
    while stack:
        cur = stack.pop()
        par = parent_by_id.get(cur)
        if par and par not in protected_parents:
            protected_parents.add(par)
            stack.append(par)

    for item in prelim_reclaimable:
        if item['id'] in protected_parents:
            kept.append({**item, 'reasons': ['parent_of_kept_image']})
        else:
            reclaimable.append(item)

    # Evaluate Docker build cache (`docker builder prune --filter until=<H>h`).
    bc_reasons: list[str] = list(build_cache_block_reasons)
    if partial_reason:
        bc_reasons.append(partial_reason)
    if liveness_block_reasons:
        bc_reasons.extend(liveness_block_reasons)
    if build_procs:
        bc_reasons.append(f'active_docker_build_process:{",".join(build_procs[:4])}')

    est_bc_bytes = 0
    total_older_bytes = 0
    older_records = 0
    total_records = 0
    if isinstance(build_cache_df, dict):
        if build_cache_df.get('mode') == 'verbose':
            records = build_cache_df.get('records') or []
            total_records = len(records)
            for rec in records:
                if not isinstance(rec, dict):
                    continue
                if str(rec.get('InUse') or '').strip().lower() == 'true':
                    continue
                last_ts = _parse_docker_df_ts(rec.get('LastUsedAt'))
                created_ts = _parse_docker_df_ts(rec.get('CreatedAt'))
                eff_ts = max(last_ts, created_ts)
                if eff_ts <= 0 or eff_ts >= docker_cutoff:
                    continue
                sz = _parse_docker_size_bytes(rec.get('Size'))
                older_records += 1
                total_older_bytes += sz
                if str(rec.get('Shared') or '').strip().lower() != 'true':
                    est_bc_bytes += sz
            if est_bc_bytes == 0 and total_older_bytes > 0:
                est_bc_bytes = total_older_bytes
        elif build_cache_df.get('mode') == 'summary':
            total_records = int(build_cache_df.get('total_count') or 0)
            est_bc_bytes = int(build_cache_df.get('reclaimable_bytes') or 0)
            total_older_bytes = est_bc_bytes
            older_records = total_records if est_bc_bytes > 0 else 0

    bounded_docker_hours = min(docker_older_hours, float(DOCKER_GC_MAX_UNTIL_HOURS))
    until_hours = min(
        DOCKER_GC_MAX_UNTIL_HOURS,
        max(int(DOCKER_GC_MIN_AGE_HOURS), int(math.ceil(bounded_docker_hours))),
    )
    bc_item = {
        'kind': 'docker_build_cache',
        'cleanup_class': 'docker',
        'target': 'docker:build-cache',
        'rel': 'docker/build-cache',
        'bytes': est_bc_bytes,
        'age_hours': round(docker_older_hours, 2),
        'meta': {
            'until_hours': until_hours,
            'older_records': older_records,
            'total_records': total_records,
            'total_older_bytes': total_older_bytes,
        },
    }
    if est_bc_bytes <= 0 and older_records <= 0:
        bc_reasons.append('no_docker_build_cache_older_than_cutoff')
    if bc_reasons:
        bc_item['reasons'] = list(dict.fromkeys(bc_reasons))
        kept.append(bc_item)
    else:
        bc_item['reason'] = f'docker_build_cache_older_than_{until_hours}h'
        reclaimable.append(bc_item)

    return reclaimable, kept, warnings


# ------------------------- Explicit Owner-Approved Logit-Dumps (--class logit-dumps) -------------------------

LOGIT_DUMP_APPLY_REFRESH_SECS = 15.0
_LD_EXTS = ('.bin', '.npy', '.pt')
_LD_FILENAME_RE = re.compile(r'^(?:logits|.+[._-]logits)\.(?:bin|npy|pt)$', re.IGNORECASE)
_LD_DUMP_DIR_RE = re.compile(
    r'^(?:logits|.+[._-]logits|layer[-_]?[0-9]+(?:\.(?:hidden|logits|act|activations|selection|mlp|attn))?'
    r'|row[-_]?[0-9]+|window[-_]?[0-9]+|[a-z][0-9]{2,3})\.(?:bin|npy|pt)$', re.IGNORECASE,
)
_LD_DUMP_DIRS = frozenset({'dump', 'dumps'})
_LD_ALWAYS_PROTECTED_SUBSTRS = ('f32', 'fp32', 'gold', 'oracle', 'truth', 'official', 'upstream', 'keep', 'sealed')
_LD_SUBTREE_PROTECTED_SUBSTRS = ('refer', 'teacher', 'expected', 'original', 'baseline', 'canon', 'publish', 'source')
_LD_SUBTREE_PROTECTED_TOKS = frozenset({'ref', 'refs'})
_LD_HINT_PATH_TOKS = frozenset({
    'hf', 'torch', 'pytorch', 'transformers', 'bf16', 'fp64', 'gt', 'eager', 'sdpa',
    'vendor', 'master', 'final', 'release', 'hub', 'upload', 'calib', 'calibration', 'evidence', 'proof',
})
_LD_HINT_PATH_SUBSTRS = ('only-copy', 'only_copy', 'donotdelete', 'do-not-delete', 'do_not_delete')
_LD_EXCLUDED_STEM_TOKS = frozenset({
    'token', 'tokens', 'tokenizer', 'hessian', 'hessians', 'hout', 'fisher', 'weight', 'weights',
    'ckpt', 'checkpoint', 'checkpoints', 'model', 'pytorch', 'lut', 'codebook', 'quant', 'scale',
    'scales', 'vocab', 'merges', 'config', 'meta', 'metadata', 'manifest', 'index', 'state',
    'receipt', 'summary', 'schema', 'prompt', 'prompts', 'input', 'inputs', 'calib', 'calibration',
})
_LD_GENERIC_LEAVES = frozenset({
    'full', 'rows', 'dump', 'dumps', 'logits', 'windows', 'output', 'out', 'run', 'runs',
    'data', 'v1', 'v2', 'v3', 'v4', 'hw', 'eval', 'evals', 'scores',
})
_LD_SEG_SPLIT_RE, _LD_TRAIL_DIGITS_RE = re.compile(r'[^a-z0-9]+'), re.compile(r'[0-9]+$')
_LD_YEAR_RE, _LD_2D_RE = re.compile(r'^(?:19|20)[0-9]{2}$'), re.compile(r'^[0-9]{2}$')
_LD_ISO_DATE_RE = re.compile(r'^(?:19|20)[0-9]{2}-[0-9]{2}-[0-9]{2}$')
_LD_APPROVED_BY_RE = re.compile(r'^[A-Za-z0-9_.@:-]{1,64}$')
_LD_APPROVAL_ITEM_ID_RE = re.compile(r'^#?([1-9][0-9]{0,6})$')
_LD_REVIEW_GUIDANCE_RE = re.compile(
    r'^\s*Guidance:\s+.*\bkeep coordinator context clean\b',
    re.IGNORECASE | re.DOTALL,
)
_LD_PRIORITY_HINT_RE = re.compile(
    r"(?:"
    r"\b(?:(?:do|must|should|can)[\s_-]*not|don['\u2019]?t|mustn['\u2019]?t|shouldn['\u2019]?t|can['\u2019]?t|never)"
    r"[\s_-]+(?:(?:ever|yet|accidentally)[\s_-]+)?(?:be[\s_-]+)?"
    r"(?:delet(?:e|ed|ing)|remov(?:e|ed|ing)|purg(?:e|ed|ing)|wip(?:e|ed|ing)|eras(?:e|ed|ing)|prun(?:e|ed|ing)|touch(?:ed|ing)?|los(?:e|ing)|clean(?:ed|ing)?|rm|gc)\b"
    r"|\bnot[\s_-]+(?:to[\s_-]+)?be[\s_-]+(?:delet(?:e|ed)|remov(?:e|ed)|purg(?:e|ed)|wip(?:e|ed)|prun(?:e|ed)|eras(?:e|ed)|touched)\b"
    r"|\b(?:not[\s_-]+(?:safe|ready)[\s_-]+to|unsafe[\s_-]+to)[\s_-]+(?:delet(?:e|ed)|remov(?:e|ed)|purg(?:e|ed)|prun(?:e|ed)|wip(?:e|ed))\b"
    r"|\b(?:donotdelete|no[\s_-]?delete)\b"
    r"|\b(?:sole|single|only|last)(?:[\s_-]+[A-Za-z0-9-]+){0,2}[\s_-]+(?:copy|backup)\b"
    r"|\bstill[\s_-]+need(?:s|ed)?\b"
    r"|\b(?:needs?[\s_-]+to|must|has[\s_-]+to|should)[\s_-]+stay\b"
    r"|\birreplaceable\b"
    r"|\bhold[\s_-]+onto\b"
    r"|\b(?:retain|preserve)\s+(?:this|these|those|the\s+(?:logits?|dumps?|runs?|folders?|files?|cop(?:y|ies)|data|artifacts?|outputs?|taps|goldens?|refs?|references?|baselines?|captures?))\b"
    r"|\bkeep_(?!alive(?:_|\b)|newest(?:_|\b))[A-Za-z0-9_]+\b"
    r"|\b(?:please|must|should|always|do|yes,?)\s+keep\b"
    r"|\b(?:need(?:s)?|want(?:s)?)\s+to\s+keep\b"
    r"|\b(?:note|warning|status|action|verdict|decision):\s*keep\b"
    r"|\bkeep\s+(?:this|these|those|around|forever|intact|safe|until\b|for\s+(?:now|audit|ref\w*|bisect\w*|eval\w*|compar\w*|parity|repro\w*)\b|on\s+(?:disk|raptor|maxq|cassowary|kakapo|ostrich|dodo|emu|kiwi|rhea|moa|host|nvme)\b)"
    r"|\bkeep\s+it(?:\s+(?:around|forever|intact|safe|until\b|for\b|on\b)|(?=[.,;!?\s]*(?:$|[\)\]])))"
    r"|\bkeep\s+(?:the\s+)?(?:logits?|dumps?|runs?|folders?|dirs?|directories|files?|cop(?:y|ies)|data|artifacts?|outputs?|taps|weights|goldens?|refs?|references?|baselines?|captures?|tensors?|windows?|snapshots?)\b"
    r"|\bkeep\s+(?:(?:work/data/|/)?20\d\d/\d\d/\d\d\S*|\S+/\S+|[A-Za-z]+[A-Za-z0-9]*[-_][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*)\b"
    r")",
    re.IGNORECASE,
)
_LD_PRIORITY_KEEP_CAPS_RE = re.compile(r'\bKEEP\b')
_LD_WARN_LINE_RE = re.compile(r'^WARNING:\s+(.+?):\s+"(.*)"(?:\s+\(x(\d+)\))?$', re.DOTALL)
_LD_OPEN_ITEM_DIR_QUICK_RE = re.compile(r'work/data|(?:19|20)[0-9]{2}/')
_LD_UNREAD_NOTE_EXTS = ('.yaml', '.yml', '.csv', '.rst', '.jsonl', '.toml', '.out')
_LD_SYSTEM_SCRIPT_PREFIXES = ('/usr/', '/bin/', '/sbin/', '/lib/', '/lib64/', '/opt/', '/snap/')
_LD_SYSTEM_SCRIPT_SEGMENTS = frozenset({'.venv', 'venv', '.local', '.cargo', '.rustup'})
_LD_CLOSED_ITEMS = frozenset({'done', 'closed', 'cancelled'})
_LD_CLOSED_REVIEWS = frozenset({'approved', 'closed', 'cancelled', 'waived', 'superseded'})
_LD_CLOSED_ASKS = frozenset({'answered', 'closed', 'cancelled', 'dismissed'})
_LD_REQUIRED_SCHEMA: dict[str, tuple[str, ...]] = {
    'items': ('id', 'status', 'title', 'body', 'worktree_path', 'branch'),
    'item_comments': ('item_id', 'body'),
    'artifacts': ('item_id', 'rel_path', 'description', 'title'),
    'jobs': ('id', 'name', 'host', 'workdir', 'locks_json', 'command', 'status', 'item_id'),
    'messages': ('acked_at', 'subject', 'body', 'artifact_path', 'kind', 'item_id'),
    'operator_asks': ('status', 'subject', 'body', 'artifact_path', 'item_id'),
    'reviews': ('id', 'status', 'artifact_path', 'branch', 'item_id', 'summary', 'report_path'),
    'resource_tickets': ('seq', 'state', 'resources_json', 'command', 'task', 'job_id'),
}
_LD_DYNAMIC_CHARS = frozenset('${}[]*?%()')
_LD_WORK_DATA_REF_RE = re.compile(
    r'(?:^|[\s"\'`=:(,;{\[])(?:[^\s"\'`;|&)>]*?/)?work/data(?:/([^\s"\'`;|&)>]*)|(?=$|[\s"\'`;|&)>:,\]}]))'
)
_LD_FIND_WORK_DATA_BROAD_RE = re.compile(
    r'\bfind\s+[^\n;|&]*?work/data(?:/?(?:\s|$|["\'`])|/[^\s"\'`;|&)>]*[\$\{\}\[\]\*\?])'
)
_LD_RGLOB_RE = re.compile(r'\b(?:rglob|glob\.i?glob|Path\([^\n]*?\)\.glob)\s*\(')
_LD_IMPORTLIB_RE = re.compile(r'\b(?:importlib\.import_module|__import__)\s*\(')
_LD_DATE_PREFIX_RE = re.compile(r'(?<![0-9A-Za-z_])((?:19|20)[0-9]{2}/[01][0-9]/[0-3][0-9])(?:/([^\s"\'`;|&)>]*))?')
_LD_DATA_FILE_RE = re.compile(
    r'(?:^|[\s"\'`=:(,;])((?:/|\./|\.\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:json|txt|list|yaml|yml|csv|tsv|cfg))(?=$|[\s"\'`;|&),:\]])',
    re.IGNORECASE,
)
_LD_ABS_PATH_RE = re.compile(r'(?:^|[\s"\'`=:(,;])(/[A-Za-z0-9_./+-]{2,})(?=$|[\s"\'`;|&),:\]])')
_LD_SCRIPT_NAME_RE = re.compile(r'(?:^|[\s"\'`=:(,;/])([^\s"\'`;|&),:]*?\.(?:sh|py|bash))(?=$|[\s"\'`;|&),:\]])')
_LD_HARD_SCRIPT_FAIL_REASONS = frozenset({'unreadable', 'truncated', 'non_regular', 'max_depth_exceeded', 'file_cap_exceeded'})
_LD_OPEN_ITEM_SKIP_DIRS = frozenset({
    '.git', 'gc-archive', 'host-gc', 'host-storage', 'remote-units',
    'target', 'node_modules', '__pycache__', '.venv', 'venv', 'site-packages',
})
_LD_ROWS_JSON_MAX, _LD_NOTE_MAX = 16 << 20, 512 << 10
_LD_SCAN_MAX_DEPTH, _LD_SCAN_MAX_ENTRIES = 16, 200_000


def _ld_totals(**overrides) -> dict:
    return {
        k: 0 for k in (
            'reclaimable_containers', 'reclaimable_paths', 'reclaimable_build_caches',
            'reclaimable_docker_images', 'reclaimable_docker_bytes', 'reclaimable_bytes',
            'kept_containers', 'kept_paths', 'kept_docker_images', 'kept_bytes',
            'removed_containers', 'removed_paths', 'removed_build_caches', 'removed_docker_images',
            'reclaimed_docker_bytes', 'reclaimed_bytes_allocated', 'reclaimed_bytes_df',
        )
    } | overrides


def _ld_kept_entry(target: str, rel: str, reasons: list[str], *, bytes_val: int = 0, kind: str = 'work_data_logit_dump', meta: dict | None = None) -> dict:
    item = {'kind': kind, 'cleanup_class': 'logit-dumps', 'target': target, 'rel': rel, 'bytes': bytes_val, 'reasons': reasons}
    return item | ({'meta': meta} if meta else {})


def normalize_approval_provenance(approved_by, approval_item) -> tuple[str, str, int]:
    """Validate required ``--approved-by`` and ``--approval-item`` provenance for ``--class logit-dumps``."""
    if not isinstance(approved_by, str) or not approved_by.strip():
        raise ValueError('--class logit-dumps requires non-empty --approved-by <WHO>')
    if not isinstance(approval_item, str) or not approval_item.strip():
        raise ValueError('--class logit-dumps requires non-empty --approval-item <ITEM>')
    who, item = approved_by.strip(), approval_item.strip()
    if not _LD_APPROVED_BY_RE.fullmatch(who) or not any(ch.isalnum() for ch in who):
        raise ValueError(f'invalid --approved-by {approved_by!r}: use 1-64 safe chars [A-Za-z0-9_.@:-]')
    m = _LD_APPROVAL_ITEM_ID_RE.fullmatch(item)
    if m is None:
        raise ValueError(
            f'invalid --approval-item {approval_item!r}: expected a positive PeerSwarm item ID (e.g. 1777 or #1777)'
        )
    return who, item, int(m.group(1))


def normalize_approved_logit_runs(raw_runs) -> list[str]:
    """Validate and canonically normalize explicit owner-approved run paths beneath work/data/."""
    if raw_runs is None:
        raise ValueError('--class logit-dumps requires at least one --approved-run or --approved-runs-file')
    if isinstance(raw_runs, (str, bytes, Path)):
        raw_runs = [raw_runs]
    out: set[str] = set()
    for entry in raw_runs:
        if not isinstance(entry, str):
            raise ValueError(f'approved run must be a string path relative to work/data/: {entry!r}')
        text = entry.strip()
        if not text or '\\' in text or text.startswith(('~', '/')) or any(ord(c) < 32 or c in '\u2028\u2029\ufeff' for c in text):
            raise ValueError(f'approved run must be a clean relative path under work/data/: {entry!r}')
        norm = text.rstrip('/')
        if not norm or '//' in norm:
            raise ValueError(f'invalid approved run path: {entry!r}')
        parts = tuple(norm.split('/'))
        if any(p in ('', '.', '..') or p.startswith('.') for p in parts):
            raise ValueError(f'approved run path must not contain traversal or hidden segments: {entry!r}')
        if parts[0] in WORK_DATA_PROTECTED_TOP_DIRS or parts[:2] == ('work', 'data'):
            raise ValueError(f'approved run path must target a concrete run beneath work/data/: {entry!r}')
        if _LD_YEAR_RE.fullmatch(parts[0]):
            if len(parts) < 4 or not _LD_2D_RE.fullmatch(parts[1]) or not _LD_2D_RE.fullmatch(parts[2]):
                raise ValueError(f'approved run cannot be a year/month/day dir (require YYYY/MM/DD/<run>): {entry!r}')
        elif _LD_ISO_DATE_RE.fullmatch(parts[0]):
            if len(parts) < 2:
                raise ValueError(f'approved run cannot be a top-level date dir (require YYYY-MM-DD/<run>): {entry!r}')
        elif parts[0].isdigit():
            raise ValueError(f'approved run cannot be a numeric top-level dir: {entry!r}')
        out.add('/'.join(parts))
    if not out:
        raise ValueError('--class logit-dumps requires at least one --approved-run or --approved-runs-file')
    return sorted(out)


def load_approved_runs_file(path: Path) -> list[str]:
    """Read approved run relative paths from FILE (one per line, # comments and blanks ignored)."""
    try:
        st = os.stat(path)
        if not stat.S_ISREG(st.st_mode) or st.st_size > (1 << 20):
            raise ValueError(f'--approved-runs-file must be a regular file <= 1 MiB: {path}')
        raw = path.read_text(encoding='utf-8').lstrip('\ufeff')
    except OSError as error:
        raise ValueError(f'cannot read --approved-runs-file ({path}): {error}') from error
    return [ln.strip() for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith('#')]


def _ld_run_root_parts(parts: tuple[str, ...]) -> tuple[str, ...]:
    if len(parts) >= 4 and _LD_YEAR_RE.fullmatch(parts[0]) and _LD_2D_RE.fullmatch(parts[1]) and _LD_2D_RE.fullmatch(parts[2]):
        return parts[:4]
    return parts[:2] if (len(parts) >= 2 and _LD_ISO_DATE_RE.fullmatch(parts[0])) else parts[:1]


@dataclass(frozen=True)
class _ApprovedRunKeys:
    approved_rel: str
    approved_parts: tuple[str, ...]
    run_root_parts: tuple[str, ...]
    run_name: str
    path_variants: tuple[str, ...]
    name_tokens: tuple[str, ...]
    fast_needles: tuple[str, ...]


def _build_approved_run_keys(approved_rel: str, work_data_dir: Path) -> _ApprovedRunKeys:
    parts = tuple(approved_rel.split('/'))
    root_parts = _ld_run_root_parts(parts)
    root_rel, run_name = '/'.join(root_parts), root_parts[-1]
    path_variants = tuple(dict.fromkeys((
        approved_rel, root_rel, f'data/{approved_rel}', f'data/{root_rel}',
        f'work/data/{approved_rel}', f'work/data/{root_rel}',
        str(work_data_dir / approved_rel), str(work_data_dir / root_rel),
    )))
    toks: list[str] = []

    def _add(val: str) -> None:
        low = val.strip().lower()
        if len(low) >= 4 and not low.isdigit() and low not in _LD_GENERIC_LEAVES:
            for v in (low, low.replace('-', '_'), low.replace('_', '-')):
                if v not in toks:
                    toks.append(v)

    _add(run_name)
    if len(parts) > len(root_parts):
        sub_rel = '/'.join(parts[len(root_parts) - 1:]).lower()
        if sub_rel not in toks:
            toks.append(sub_rel)
        if len(parts[-1]) >= 6:
            _add(parts[-1])
    fast_needles = tuple(dict.fromkeys((run_name.lower(), *toks)))
    return _ApprovedRunKeys(approved_rel, parts, root_parts, run_name, path_variants, tuple(toks), fast_needles)


def _ld_mentions_run(text: str, keys: _ApprovedRunKeys) -> bool:
    if not text:
        return False
    low = text.lower()
    if not any(n in low for n in keys.fast_needles):
        return False
    if any(_mentions_path(text, pv) for pv in keys.path_variants):
        return True
    return any(('/' in t and _mentions_path(low, t)) or ('/' not in t and _mentions_token(low, t)) for t in keys.name_tokens)


def _ld_has_priority_warning(text: str) -> bool:
    return bool(text and (_LD_PRIORITY_HINT_RE.search(text) or _LD_PRIORITY_KEEP_CAPS_RE.search(text)))


def _ld_extract_priority_warning(text: str) -> str:
    """Return every retention/non-deletion warning paragraph/line IN FULL (skipping review Guidance: boilerplate)."""
    if not _ld_has_priority_warning(text):
        return ''
    hits: list[str] = []

    def _add_chunk(chunk: str) -> None:
        flat = ' '.join(chunk.split())
        if not flat or _LD_REVIEW_GUIDANCE_RE.match(flat) or not _ld_has_priority_warning(flat):
            return
        if len(flat) > 8192 and flat[:1] in ('{', '['):
            segs = [
                s.strip() for s in re.split(r'(?<=[.!?])\s+|,\s*(?=")', flat)
                if s.strip() and not _LD_REVIEW_GUIDANCE_RE.match(s.strip()) and _ld_has_priority_warning(s)
            ]
            for seg in (segs or [flat]):
                if seg not in hits:
                    hits.append(seg)
        elif flat not in hits:
            hits.append(flat)

    for para in re.split(r'\n\s*\n', text):
        if _LD_REVIEW_GUIDANCE_RE.match(para.strip()) or not _ld_has_priority_warning(para):
            continue
        plines = [ln for ln in para.splitlines() if ln.strip()]
        is_list_block = any(ln.lstrip().startswith(('- ', '* ', '• ')) for ln in plines)
        if len(plines) <= 4 and not is_list_block:
            _add_chunk(para)
        else:
            for ln in plines:
                if not _LD_REVIEW_GUIDANCE_RE.match(ln.strip()) and _ld_has_priority_warning(ln):
                    _add_chunk(ln)
    return ' | '.join(hits)


def _ld_dedup_warning_lines(raw_warns: Iterable[str]) -> list[str]:
    """Print identical warning text once with a '(xN)' count when N > 1 (idempotent across merges)."""
    order: list[str] = []
    entries: dict[str, list] = {}
    for raw in raw_warns:
        if not raw:
            continue
        m = _LD_WARN_LINE_RE.match(raw)
        if m is None:
            key = f'\x00raw:{raw}'
            if key not in entries:
                order.append(key)
                entries[key] = ['', 1, raw]
            else:
                entries[key][1] += 1
        else:
            pref, body, mult = m.group(1), m.group(2), int(m.group(3) or 1)
            if body not in entries:
                order.append(body)
                entries[body] = [pref, mult, None]
            else:
                entries[body][1] += mult
                if '[approval_item]' in pref and '[approval_item]' not in entries[body][0]:
                    entries[body][0] = pref
    out: list[str] = []
    for key in order:
        pref, cnt, fallback = entries[key]
        suffix = f' (x{cnt})' if cnt > 1 else ''
        out.append(f'{fallback}{suffix}' if fallback is not None else f'WARNING: {pref}: "{key}"{suffix}')
    return out


def _ld_snippet(text: str, keys: _ApprovedRunKeys | None = None, *, max_len: int = 140) -> str:
    flat = ' '.join((text or '').split())
    if len(flat) <= max_len:
        return flat
    if keys is not None:
        low = flat.lower()
        pos = next((idx for n in (*keys.path_variants[:2], *keys.name_tokens) if (idx := low.find(n.lower())) >= 0), -1)
        if pos > 30:
            start, end = max(0, pos - 30), min(len(flat), max(0, pos - 30) + max_len - 3)
            return ('...' if start > 0 else '') + flat[start:end] + ('...' if end < len(flat) else '')
    return flat[:max_len - 3] + '...'


def _ld_strip_ext(seg: str) -> str:
    return next((seg[:-len(e)] for e in _LD_EXTS if seg.endswith(e)), seg)


def _logit_dump_protected_path_reason(file_parts: tuple[str, ...], approved_parts: tuple[str, ...]) -> str:
    """Two-tier hard protection: Tier 1 across full path (incl. ancestors); Tier 2 at/below approved root."""
    last = len(file_parts) - 1
    for i, part in enumerate(file_parts):
        seg = _ld_strip_ext(part.lower()) if i == last else part.lower()
        for sub in _LD_ALWAYS_PROTECTED_SUBSTRS:
            if sub in seg:
                return f'protected:always_protected_path:{sub}'
    for i in range(max(0, len(approved_parts) - 1), len(file_parts)):
        seg = _ld_strip_ext(file_parts[i].lower()) if i == last else file_parts[i].lower()
        for sub in _LD_SUBTREE_PROTECTED_SUBSTRS:
            if sub in seg:
                return f'protected:subtree_protected_path:{sub}'
        for tok in _LD_SEG_SPLIT_RE.split(seg):
            if (base := _LD_TRAIL_DIGITS_RE.sub('', tok)) in _LD_SUBTREE_PROTECTED_TOKS:
                return f'protected:subtree_protected_token:{base}'
    return ''


def _logit_dump_hint_path_names(file_parts: tuple[str, ...], approved_parts: tuple[str, ...]) -> set[str]:
    found: set[str] = set()
    last = len(file_parts) - 1
    for i in range(max(0, len(approved_parts) - 1), len(file_parts)):
        seg = _ld_strip_ext(file_parts[i].lower()) if i == last else file_parts[i].lower()
        found.update(sub for sub in _LD_HINT_PATH_SUBSTRS if sub in seg)
        for tok in _LD_SEG_SPLIT_RE.split(seg):
            if tok in _LD_HINT_PATH_TOKS:
                found.add(tok)
            elif (base := _LD_TRAIL_DIGITS_RE.sub('', tok)) in _LD_HINT_PATH_TOKS:
                found.add(base)
    return found


def _is_ld_excluded_filename(fname: str) -> bool:
    low = fname.lower()
    return (not low.endswith(_LD_EXTS)) or any(
        _LD_TRAIL_DIGITS_RE.sub('', t) in _LD_EXCLUDED_STEM_TOKS for t in _LD_SEG_SPLIT_RE.split(_ld_strip_ext(low)) if t
    )


def _read_bounded_text(path: Path, max_bytes: int = _LD_NOTE_MAX) -> tuple[str | None, str]:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | _O_CLOEXEC)
    except FileNotFoundError:
        return None, 'missing'
    except OSError as err:
        return None, f'unreadable:{err.errno or type(err).__name__}'
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None, 'non_regular'
        chunks, rem = [], max_bytes + 1
        while rem > 0 and (c := os.read(fd, min(16384, rem))):
            chunks.append(c)
            rem -= len(c)
        data = b''.join(chunks)
        return (data[:max_bytes].decode('utf-8', errors='replace'), 'truncated' if len(data) > max_bytes else 'ok')
    except OSError as err:
        return None, f'read_error:{err.errno or type(err).__name__}'
    finally:
        os.close(fd)


def _read_fidelity_rows_schema(parent_dir: Path) -> tuple[bool, frozenset[str]]:
    raw, status = _read_bounded_text(parent_dir / 'rows.json', _LD_ROWS_JSON_MAX)
    if status != 'ok' or not raw:
        return False, frozenset()
    try:
        doc = json.loads(raw)
    except ValueError:
        return False, frozenset()
    if not isinstance(doc, dict) or doc.get('schema') != 'cuteafd.fidelity.rows/1':
        return False, frozenset()
    return True, frozenset(
        w['path'] for w in (doc.get('windows') or ())
        if isinstance(w, dict) and isinstance(w.get('path'), str) and w['path']
        and '/' not in w['path'] and '\\' not in w['path'] and not w['path'].startswith('.')
        and w['path'].lower().endswith(_LD_EXTS) and not _is_ld_excluded_filename(w['path'])
    )


def _classify_logit_dump_file(
    file_path: Path, work_data_root: Path, *, rows_cache: dict[Path, tuple[bool, frozenset[str]]],
) -> str | None:
    """Strict allowlist for raw binary logit dumps (never tokens.bin, hessian.bin, unlisted rows, receipts)."""
    fname = file_path.name
    if not fname or fname.startswith('.') or _is_ld_excluded_filename(fname):
        return None
    try:
        parts = file_path.relative_to(work_data_root).parts
    except ValueError:
        return None
    if len(parts) < 2 or parts[0] in WORK_DATA_PROTECTED_TOP_DIRS or any(not p or p.startswith('.') for p in parts):
        return None
    if _LD_FILENAME_RE.fullmatch(fname):
        return 'logit_filename'
    parent_dir = file_path.parent
    if parent_dir not in rows_cache:
        rows_cache[parent_dir] = _read_fidelity_rows_schema(parent_dir)
    is_fid_rows, listed_bins = rows_cache[parent_dir]
    if is_fid_rows and fname in listed_bins:
        return 'fidelity_rows_schema'
    if any(p.lower() in _LD_DUMP_DIRS for p in parts[len(_ld_run_root_parts(parts)):-1]) and _LD_DUMP_DIR_RE.fullmatch(fname):
        return 'dump_dir_activation_bin'
    return None


def _open_dir_chain_nofollow(base_dir: Path, rel_parts: tuple[str, ...], root_dev: int) -> tuple[int | None, str]:
    try:
        cur_fd = os.open(base_dir, _ROOT_OPEN_FLAGS)
    except OSError as err:
        return None, f'cannot_open_base_dir:{err.errno or type(err).__name__}'
    try:
        if os.fstat(cur_fd).st_dev != root_dev:
            os.close(cur_fd)
            return None, 'crosses_filesystem_mount'
        for part in rel_parts:
            try:
                nxt_fd = os.open(part, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
            except FileNotFoundError:
                os.close(cur_fd)
                return None, 'not_found'
            except OSError as err:
                os.close(cur_fd)
                return None, (
                    f'symlink_or_not_dir:{err.errno}' if err.errno in (errno.ELOOP, errno.ENOTDIR)
                    else f'unreadable_run_dir:{err.errno}' if err.errno in (errno.EACCES, errno.EPERM)
                    else f'open_dir_error:{err.errno or type(err).__name__}'
                )
            os.close(cur_fd)
            cur_fd = nxt_fd
            if os.fstat(cur_fd).st_dev != root_dev:
                os.close(cur_fd)
                return None, 'crosses_filesystem_mount'
        return cur_fd, ''
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(cur_fd)
        raise


def _extract_work_data_prefixes_and_broad(
    text: str, work_data_dir: Path, *, workdir: str = '',
) -> tuple[set[str], set[str]]:
    """Extract concrete work/data-relative prefixes plus broad work/data root reference markers (for warnings)."""
    prefixes: set[str] = set()
    broad_kinds: set[str] = set()
    if not text:
        return prefixes, broad_kinds
    real_wd = real(work_data_dir)
    if _LD_FIND_WORK_DATA_BROAD_RE.search(text):
        broad_kinds.add('find_work_data')
    has_rglob = bool(_LD_RGLOB_RE.search(text))

    def _add_tail(raw_tail: str | None) -> None:
        tail = (raw_tail or '').strip().lstrip('/')
        if not tail:
            broad_kinds.add('work_data_rglob' if has_rglob else 'work_data_root_ref')
            return
        clean: list[str] = []
        hit_dyn = False
        for seg in tail.split('/'):
            if not seg or seg == '.':
                continue
            if seg == '..':
                if clean:
                    clean.pop()
                break
            if any(ch in _LD_DYNAMIC_CHARS for ch in seg):
                hit_dyn = True
                break
            clean.append(seg)
        if clean:
            prefixes.add('/'.join(clean))
        else:
            broad_kinds.add('dynamic_work_data_root' if hit_dyn else ('work_data_rglob' if has_rglob else 'work_data_root_ref'))

    for base in dict.fromkeys((str(work_data_dir).rstrip('/'), str(real_wd).rstrip('/'))):
        start, blen = 0, len(base)
        while blen and (idx := text.find(base, start)) >= 0:
            after = idx + blen
            if after < len(text) and text[after] == '/':
                end = after + 1
                while end < len(text) and text[end] not in ' \t\r\n"\'`;|&)>':
                    end += 1
                _add_tail(text[after + 1:end])
            elif after >= len(text) or text[after] in ' \t\r\n"\'`;|&)>:,]}':
                broad_kinds.add('work_data_rglob' if has_rglob else 'work_data_root_ref')
            start = idx + 1
    for m in _LD_WORK_DATA_REF_RE.finditer(text):
        if m.start() == 0 or text[m.start() - 1] not in '%#':
            _add_tail(m.group(1))
    for m in _LD_DATE_PREFIX_RE.finditer(text):
        _add_tail(f'{m.group(1)}/{m.group(2)}' if m.group(2) else m.group(1))

    cands = [t for t in (m.group(1).rstrip('.,;:') for m in _LD_ABS_PATH_RE.finditer(text)) if not any(c in _LD_DYNAMIC_CHARS for c in t)]
    if workdir and workdir.startswith('/'):
        wd_base = Path(workdir)
        cands.extend(
            str(wd_base / rt) for m in re.finditer(r'(?:^|[\s"\'`=:(,;])(\.?/?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)', text)
            if not (rt := m.group(1)).startswith('/') and len(rt) >= 2 and not set(rt.split('/')) <= {'.', '..'}
        )
    for c in list(dict.fromkeys(cands))[:256]:
        if not c.startswith('/mnt/') and os.path.lexists(c):
            with contextlib.suppress(OSError, ValueError):
                res = real(Path(c))
                if res == real_wd:
                    broad_kinds.add('work_data_rglob' if has_rglob else 'work_data_root_ref')
                elif inside(res, real_wd):
                    prefixes.add(res.relative_to(real_wd).as_posix())
    return prefixes, broad_kinds


def _extract_work_data_prefixes(text: str, work_data_dir: Path, *, workdir: str = '') -> set[str]:
    """Extract concrete work/data-relative prefixes; stops before dynamic shell/Python syntax to protect ancestors."""
    return _extract_work_data_prefixes_and_broad(text, work_data_dir, workdir=workdir)[0]


def _scan_local_python_imports(
    py_text: str, base_dir: Path, workdir: str, allowed_roots: tuple[Path, ...], seen_py: set[Path],
) -> tuple[list[tuple[Path, str]], list[dict]]:
    """Bounded local-module import scan (max 2 hops) for running Python job scripts."""
    loaded, failures = [], []
    anchors = list(dict.fromkeys([base_dir, *([Path(os.path.normpath(workdir))] if workdir.startswith('/') else [])]))
    queue: list[tuple[str, Path, int]] = [(py_text, base_dir, 0)]
    while queue and len(seen_py) < 32:
        src_text, cur_dir, hop = queue.pop(0)
        if hop >= 2:
            continue
        mods: list[tuple[int, str]] = []
        try:
            for node in ast.walk(ast.parse(src_text)):
                if isinstance(node, ast.Import):
                    mods.extend((0, a.name) for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    lvl = node.level or 0
                    if node.module:
                        mods.append((lvl, node.module))
                    mods.extend((lvl, f'{node.module}.{a.name}' if node.module else a.name) for a in node.names if a.name != '*')
        except SyntaxError:
            mods.extend((0, m.group(1)) for m in re.finditer(r'^\s*(?:from|import)\s+([A-Za-z_][A-Za-z0-9_.]*)', src_text, re.MULTILINE))
        for lvl, mname in mods:
            rparts = [p for p in mname.split('.') if p]
            sbases = [cur_dir.parents[lvl - 1]] if (lvl > 0 and lvl - 1 < len(cur_dir.parents)) else [cur_dir, *anchors]
            for sbase in (dict.fromkeys(sbases) if rparts else ()):
                for cand in (sbase.joinpath(*rparts[:-1], f'{rparts[-1]}.py'), sbase.joinpath(*rparts, '__init__.py')):
                    lex_c = Path(os.path.normpath(str(cand)))
                    if str(lex_c).startswith('/mnt/') or not _is_allowed_script_path(lex_c, allowed_roots) or not os.path.lexists(lex_c):
                        continue
                    with contextlib.suppress(OSError):
                        real_c = Path(os.path.realpath(lex_c))
                        if _is_allowed_script_path(real_c, allowed_roots) and real_c not in seen_py:
                            seen_py.add(real_c)
                            txt, st, det, _ = _read_bounded_regular_script(real_c, _JOB_SCRIPT_MAX_BYTES)
                            if st == 'ok':
                                loaded.append((real_c, txt))
                                queue.append((txt, real_c.parent, hop + 1))
                            else:
                                failures.append({'script': str(real_c), 'reason': st, 'detail': det})
                    break
    return loaded, failures


def _probe_shebang(path: Path) -> str:
    """Return 'shebang', 'not_shebang', 'non_regular', or 'unreadable' via bounded 2-byte read."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | _O_CLOEXEC)
    except OSError as err:
        return 'non_regular' if err.errno in (errno.EISDIR, errno.ENOTDIR, errno.ELOOP, errno.ENOENT) else 'unreadable'
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return 'non_regular'
        return 'shebang' if os.read(fd, 2) == b'#!' else 'not_shebang'
    except OSError:
        return 'unreadable'
    finally:
        os.close(fd)


def _extract_extless_scripts(cmd: str, workdir: str = '', _depth: int = 0) -> list[tuple[str, str, bool]]:
    """Find extensionless script args to shell/python/source and direct #! first-word commands."""
    if not cmd or _depth > 2:
        return []
    out: list[tuple[str, str, bool]] = []
    cur_wd = workdir
    for seg in re.split(r'(?:&&|\|\||[;|\n])', cmd):
        try:
            toks = shlex.split(seg.strip())
        except ValueError:
            continue
        rest, _ = _strip_transparent_command_wrappers(toks, {})
        if not rest:
            continue
        first, base = rest[0], os.path.basename(rest[0])
        if base == 'cd' and len(rest) >= 2 and not any(c in _LD_DYNAMIC_CHARS for c in rest[1]):
            d = rest[1]
            cur_wd = os.path.normpath(d if d.startswith('/') else os.path.join(cur_wd, d)) if (d.startswith('/') or cur_wd) else cur_wd
            continue
        if base in ('bash', 'sh', 'zsh', 'python', 'python3', 'source', '.'):
            j = 1
            while j < len(rest) and rest[j] != '--' and rest[j].startswith('-'):
                t = rest[j]
                if t in ('-c', '--command') or (not t.startswith('--') and 'c' in t[1:]):
                    if j + 1 < len(rest):
                        out.extend(_extract_extless_scripts(rest[j + 1], cur_wd, _depth + 1))
                    j = len(rest)
                    break
                if t == '-m' or (not t.startswith('--') and 'm' in t[1:]):
                    j = len(rest)
                    break
                j += 1
            if j < len(rest) and rest[j] == '--':
                j += 1
            cand, is_direct = (rest[j].strip(), False) if j < len(rest) else ('', False)
        else:
            cand, is_direct = first.strip(), True
        if (
            cand and cand != '-' and not cand.startswith(('-', '/dev/'))
            and not cand.endswith(_JOB_SCRIPT_EXTENSIONS)
            and not any(c in _LD_DYNAMIC_CHARS for c in cand)
            and (not is_direct or '/' in cand)
            and (cand, cur_wd, is_direct) not in out
        ):
            out.append((cand, cur_wd, is_direct))
    return out


def _scan_running_jobs_for_work_data(
    active_jobs: list[dict], active_leases: list[dict], work_data_dir: Path,
    coordinator_host: str, repo_root: Path | None, run_keys: dict[str, _ApprovedRunKeys],
) -> tuple[list[tuple[str, str | None, str]], dict[str, list[str]], list[str], list[str]]:
    """Reuse ``_extract_wip_tokens_and_paths_from_job`` to inspect active jobs & scripts for ``work/data`` refs."""
    job_refs, run_blocks, host_errors, warnings = [], {rel: [] for rel in run_keys}, [], []
    local_hosts, real_wd = {'', 'local', coordinator_host}, real(work_data_dir)
    base_roots = tuple(dict.fromkeys(p for p in (repo_root, work_data_dir.parent.parent, work_data_dir) if p and p.exists()))
    tracked_cache: dict[Path, frozenset[str] | None] = {}

    def _add_block(rel: str, msg: str) -> None:
        if msg not in run_blocks[rel]:
            run_blocks[rel].append(msg)

    def _inspect(label: str, text: str, workdir: str, *, scan_lists: bool, broad_out: set[str]) -> None:
        if not text:
            return
        job_refs.append((label, None, text))
        prefs, bk = _extract_work_data_prefixes_and_broad(text, real_wd, workdir=workdir)
        job_refs.extend((label, pr, '') for pr in prefs)
        broad_out.update(bk)
        if not scan_lists:
            return
        for m in _LD_DATA_FILE_RE.finditer(text):
            ref = m.group(1)
            if any(c in _LD_DYNAMIC_CHARS for c in ref) or not (ref.startswith('/') or workdir.startswith('/')):
                continue
            p = Path(os.path.normpath(ref if ref.startswith('/') else os.path.join(workdir, ref)))
            if str(p).startswith('/mnt/') or _is_container_internal_path(p) or not os.path.lexists(p):
                continue
            with contextlib.suppress(OSError):
                rp = real(p)
                if stat.S_ISREG((st := os.stat(rp)).st_mode) and st.st_size <= _LD_NOTE_MAX:
                    content, rstatus = _read_bounded_text(rp, _LD_NOTE_MAX)
                    if rstatus in ('ok', 'truncated') and content:
                        job_refs.append((f'{label}:list({rp.name})', None, content))
                        lprefs, lbk = _extract_work_data_prefixes_and_broad(content, real_wd, workdir=str(rp.parent))
                        job_refs.extend((f'{label}:list({rp.name})', pr, '') for pr in lprefs)
                        broad_out.update(lbk)
                    elif rstatus.startswith('unreadable:'):
                        host_errors.append(f'active_job_data_list_unreadable:{label}:{rp}')

    def _fail_touches_run(script_s: str, detail: str, jwd: str, jcmd: str, rel: str, keys: _ApprovedRunKeys) -> bool:
        if _ld_mentions_run(f'{script_s}\n{detail}\n{jwd}\n{jcmd}', keys):
            return True
        app_dir, run_root = real_wd / rel, real_wd.joinpath(*keys.run_root_parts)
        for cs in (script_s, jwd):
            if cs and (cs.startswith('/') or jwd.startswith('/')):
                p = Path(os.path.normpath(cs if cs.startswith('/') else os.path.join(jwd, cs)))
                if inside(p, app_dir) or inside(p, run_root):
                    return True
                if not str(p).startswith('/mnt/') and os.path.lexists(p):
                    with contextlib.suppress(OSError):
                        if inside(real(p), app_dir) or inside(real(p), run_root):
                            return True
        return any(pr and (rel == pr or rel.startswith(pr + '/') or pr.startswith(rel + '/')) for pr in _extract_work_data_prefixes(script_s, real_wd, workdir=jwd))

    for j in active_jobs:
        label, jwd, jcmd, is_local = f'active_job:#{j["id"]}({j["name"]})', j['workdir'], j['command'], j['host'] in local_hosts
        broad_kinds: set[str] = set()
        if jwd.startswith('/') and not jwd.startswith('/mnt/'):
            with contextlib.suppress(OSError, ValueError):
                rwd = real(Path(jwd))
                if rwd == real_wd:
                    broad_kinds.add('work_data_root_ref')
                elif inside(rwd, real_wd):
                    job_refs.append((label, rwd.relative_to(real_wd).as_posix(), ''))
        _inspect(label, f'{j["name"]}\n{jwd}\n{jcmd}', jwd, scan_lists=is_local, broad_out=broad_kinds)
        if not is_local:
            if cscripts := [m.group(1) for m in _LD_SCRIPT_NAME_RE.finditer(jcmd)]:
                warnings.append(f'unread_running_job_script:{label}:remote_host({j["host"]}):{", ".join(cscripts[:3])}' + (f' (+{len(cscripts) - 3} more)' if len(cscripts) > 3 else ''))
                for rel, keys in run_keys.items():
                    if any(_fail_touches_run(cs, '', jwd, jcmd, rel, keys) for cs in cscripts):
                        _add_block(rel, f'active_job_script_unreadable:{label}:remote_host({j["host"]}):{cscripts[0]}')
            if broad_kinds:
                warnings.append(f'broad_work_data_ref:{label}: touches work/data broadly ({", ".join(sorted(broad_kinds))}); verify job does not use approved runs')
            continue

        smeta: dict = {}
        _, _, scan_failures = _extract_wip_tokens_and_paths_from_job(
            jcmd, jwd, base_roots, allow_agent_scratch=True, tracked_files_cache=tracked_cache, scan_meta=smeta,
        )
        job_allowed = tuple(dict.fromkeys((*base_roots, *([Path(os.path.normpath(jwd))] if jwd.startswith('/') and not jwd.startswith('/mnt/') else []))))
        seen_py, scanned_scripts = set(), list(smeta.get('scanned_scripts') or ())
        py_sources = [(sp.parent, txt) for sp, txt in scanned_scripts if sp.suffix == '.py']
        for sp, txt in scanned_scripts:
            _inspect(label, txt, str(sp.parent), scan_lists=True, broad_out=broad_kinds)
            if sp.suffix == '.py':
                seen_py.add(sp)
        for extless, seg_wd, is_direct in _extract_extless_scripts(jcmd, jwd):
            if _is_container_internal_path(Path(extless)):
                continue
            cand = Path(os.path.normpath(extless if extless.startswith('/') else os.path.join(seg_wd or jwd or str(repo_root or ''), extless)))
            if str(cand).startswith('/mnt/'):
                continue
            if is_direct:
                if not os.path.lexists(cand):
                    continue
                try:
                    rcand = Path(os.path.realpath(cand))
                except OSError:
                    continue
                rcand_s = str(rcand)
                if rcand.is_dir() or rcand_s.startswith(_LD_SYSTEM_SCRIPT_PREFIXES) or any(p in _LD_SYSTEM_SCRIPT_SEGMENTS for p in rcand.parts):
                    continue
                in_allowed = _is_allowed_script_path(cand, job_allowed) and _is_allowed_script_path(rcand, job_allowed)
                head_st = _probe_shebang(rcand)
                if head_st in ('not_shebang', 'non_regular'):
                    continue
                if head_st == 'unreadable':
                    if in_allowed:
                        scan_failures.append({'script': rcand_s, 'reason': 'unreadable', 'detail': f'cannot read direct script {rcand_s}'})
                    continue
                if in_allowed:
                    if not _is_tracked_repo_driver(rcand, base_roots, tracked_cache):
                        txt_e, st_e, det_e, _ = _read_bounded_regular_script(rcand, _JOB_SCRIPT_MAX_BYTES)
                        if st_e == 'ok':
                            _inspect(f'{label}:script({rcand.name})', txt_e, str(rcand.parent), scan_lists=True, broad_out=broad_kinds)
                            if txt_e and 'python' in txt_e.splitlines()[0].lower():
                                py_sources.append((rcand.parent, txt_e))
                        else:
                            scan_failures.append({'script': rcand_s, 'reason': st_e, 'detail': det_e})
                else:
                    scan_failures.append({'script': extless, 'reason': 'extensionless_script', 'detail': f'extensionless #! script not read: {extless}'})
            elif _is_allowed_script_path(cand, job_allowed) and os.path.lexists(cand):
                with contextlib.suppress(OSError):
                    rcand = Path(os.path.realpath(cand))
                    if _is_allowed_script_path(rcand, job_allowed) and not _is_tracked_repo_driver(rcand, base_roots, tracked_cache):
                        txt_e, st_e, det_e, _ = _read_bounded_regular_script(rcand, _JOB_SCRIPT_MAX_BYTES)
                        if st_e == 'ok':
                            _inspect(f'{label}:script({rcand.name})', txt_e, str(rcand.parent), scan_lists=True, broad_out=broad_kinds)
                            if txt_e and 'python' in txt_e.splitlines()[0].lower():
                                py_sources.append((rcand.parent, txt_e))
                        else:
                            scan_failures.append({'script': str(rcand), 'reason': st_e, 'detail': det_e})
            elif not cand.is_dir():
                scan_failures.append({'script': extless, 'reason': 'extensionless_script', 'detail': f'extensionless script not read: {extless}'})
        if 'import ' in jcmd and jwd.startswith('/') and not jwd.startswith('/mnt/') and Path(jwd).is_dir():
            py_sources.append((Path(os.path.normpath(jwd)), jcmd))
        has_dynamic_import = bool(_LD_IMPORTLIB_RE.search(jcmd))
        for bdir, src_t in py_sources:
            if _LD_IMPORTLIB_RE.search(src_t):
                has_dynamic_import = True
            imp_l, imp_f = _scan_local_python_imports(src_t, bdir, jwd, job_allowed, seen_py)
            for ip, it in imp_l:
                if _LD_IMPORTLIB_RE.search(it):
                    has_dynamic_import = True
                _inspect(f'{label}:import({ip.name})', it, str(ip.parent), scan_lists=True, broad_out=broad_kinds)
            scan_failures.extend(imp_f)
        if has_dynamic_import:
            scan_failures.append({'script': 'importlib', 'reason': 'dynamic_import', 'detail': 'dynamic Python import (importlib/__import__)'})
        if not scan_failures and not scanned_scripts:
            unscanned = [
                tok for m in _LD_SCRIPT_NAME_RE.finditer(jcmd)
                if (tok := m.group(1)) and not tok.startswith('-') and not _is_container_internal_path(Path(tok))
                and not (repo_root and not str(cand := Path(os.path.normpath(tok if tok.startswith('/') else os.path.join(jwd or str(repo_root), tok)))).startswith('/mnt/')
                         and os.path.lexists(cand) and _is_tracked_repo_driver(real(cand), base_roots, tracked_cache))
            ]
            if unscanned:
                scan_failures.append({'script': unscanned[0], 'reason': 'unscanned_command_script', 'detail': ', '.join(dict.fromkeys(unscanned))})
        if scan_failures:
            brief = []
            for sf in scan_failures:
                reason, script_s, detail = str(sf.get('reason') or 'scan_failed'), str(sf.get('script') or '?'), str(sf.get('detail') or '')
                if len(brief) < 3 and f'{reason}:{script_s}' not in brief:
                    brief.append(f'{reason}:{script_s}')
                if reason in _LD_HARD_SCRIPT_FAIL_REASONS:
                    if (msg := f'active_job_script_unreadable:{label}:{reason}:{detail or script_s}') not in host_errors:
                        host_errors.append(msg)
                else:
                    for rel, keys in run_keys.items():
                        if _fail_touches_run(script_s, detail, jwd, jcmd, rel, keys):
                            _add_block(rel, f'active_job_script_unreadable:{label}:{reason}:{script_s}')
            warnings.append(f'unread_running_job_script:{label}: {"; ".join(brief)}' + (f' (+{len(scan_failures) - len(brief)} more)' if len(scan_failures) > len(brief) else ''))
        if broad_kinds:
            warnings.append(f'broad_work_data_ref:{label}: touches work/data broadly ({", ".join(sorted(broad_kinds))}); verify job does not use approved runs')

    for ls in active_leases:
        lbroad: set[str] = set()
        llabel = f'active_resource_lease:#{ls["seq"]}'
        _inspect(llabel, f'{ls["task"]}\n{ls["resources_json"]}\n{ls["command"]}', '', scan_lists=False, broad_out=lbroad)
        if lbroad:
            warnings.append(f'broad_work_data_ref:{llabel}: touches work/data broadly ({", ".join(sorted(lbroad))}); verify lease does not use approved runs')
    return job_refs, run_blocks, host_errors, warnings


def _open_validated_ld_db(db_path: Path) -> tuple[sqlite3.Connection, dict[str, set[str]]]:
    if not db_path.is_file():
        raise LivenessError(f'PeerSwarm SQLite DB not found for --class logit-dumps: {db_path}')
    try:
        conn = sqlite3.connect(f'file:{db_path}?mode=ro', uri=True, timeout=5.0)
    except sqlite3.Error as err:
        raise LivenessError(f'cannot open PeerSwarm SQLite DB read-only ({db_path}): {err}') from err
    try:
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        if missing_t := [t for t in _LD_REQUIRED_SCHEMA if t not in tables]:
            raise LivenessError(f'PeerSwarm DB missing required table(s) for logit-dumps: {", ".join(missing_t)}')
        table_cols = {tbl: {str(r[1]) for r in conn.execute(f'PRAGMA table_info({tbl})').fetchall()} for tbl in _LD_REQUIRED_SCHEMA}
        if missing_c := [f'{tbl}.{c}' for tbl, req in _LD_REQUIRED_SCHEMA.items() for c in req if c not in table_cols[tbl]]:
            raise LivenessError(f'PeerSwarm DB missing required column(s) for logit-dumps: {", ".join(missing_c)}')
        return conn, table_cols
    except LivenessError:
        conn.close()
        raise
    except sqlite3.Error as err:
        conn.close()
        raise LivenessError(f'failed validating PeerSwarm DB schema ({db_path}): {err}') from err


def _validate_ld_approval_item_exists(conn: sqlite3.Connection, approval_item_id: int, db_path: Path) -> None:
    try:
        row = conn.execute('SELECT 1 FROM items WHERE id = ? LIMIT 1', (approval_item_id,)).fetchone()
    except sqlite3.Error as err:
        raise LivenessError(f'failed validating --approval-item #{approval_item_id} against {db_path}: {err}') from err
    if row is None:
        raise ValueError(
            f'--approval-item #{approval_item_id} does not exist in PeerSwarm DB items table ({db_path})'
        )


def validate_logit_dump_db_schema(db_path: Path, *, approval_item_id: int | None = None) -> dict[str, set[str]]:
    conn, cols = _open_validated_ld_db(db_path)
    try:
        if approval_item_id is not None:
            _validate_ld_approval_item_exists(conn, approval_item_id, db_path)
        return cols
    finally:
        conn.close()


def _scan_docs_for_logit_runs(
    repo_root: Path | None, run_keys: dict[str, _ApprovedRunKeys],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    warn_out: dict[str, list[str]] = {rel: [] for rel in run_keys}
    open_out: dict[str, list[str]] = {rel: [] for rel in run_keys}
    if repo_root is None or not _is_real_dir(repo_root / 'docs'):
        return warn_out, open_out
    real_docs = real(repo_root / 'docs')
    for cur_root, dirnames, filenames in os.walk(real_docs, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith('.'))
        for fn in sorted(filenames):
            if not fn.lower().endswith(('.md', '.txt', '.json', '.yaml', '.yml', '.toml', '.rst')):
                continue
            p = Path(cur_root) / fn
            text, st = _read_bounded_text(p, _JOB_SCRIPT_MAX_BYTES)
            if st not in ('ok', 'truncated') or not text:
                continue
            rel_doc = f'docs/{p.relative_to(real_docs).as_posix()}'
            for rel, keys in run_keys.items():
                if not _ld_mentions_run(text, keys):
                    continue
                if wtxt := _ld_extract_priority_warning(text):
                    line = f'WARNING: doc {rel_doc}: "{wtxt}"'
                    if line not in warn_out[rel]:
                        warn_out[rel].append(line)
                else:
                    line = f'doc {rel_doc}: "{_ld_snippet(text, keys)}"'
                    if line not in open_out[rel] and len(open_out[rel]) < 32:
                        open_out[rel].append(line)
    return warn_out, open_out


def _scan_open_item_files_for_logit_runs(
    real_wd: Path, run_keys: dict[str, _ApprovedRunKeys], open_item_data_dirs: set[str],
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    warn_out: dict[str, list[str]] = {rel: [] for rel in run_keys}
    open_out: dict[str, list[str]] = {rel: [] for rel in run_keys}
    approved_set = set(run_keys)

    def _check_file(fpath: Path) -> None:
        txt, st = _read_bounded_text(fpath, _LD_NOTE_MAX)
        if st not in ('ok', 'truncated') or not txt:
            return
        rel_f = fpath.relative_to(real_wd).as_posix()
        for rel, keys in run_keys.items():
            if not _ld_mentions_run(txt, keys):
                continue
            if wtxt := _ld_extract_priority_warning(txt):
                line = f'WARNING: open-item file {rel_f}: "{wtxt}"'
                if line not in warn_out[rel]:
                    warn_out[rel].append(line)
            else:
                line = f'open-item file {rel_f}: "{_ld_snippet(txt, keys)}"'
                if line not in open_out[rel] and len(open_out[rel]) < 32:
                    open_out[rel].append(line)

    def _is_bare_date_dir(rel_s: str) -> bool:
        ps = tuple(rel_s.split('/'))
        return (bool(_LD_YEAR_RE.fullmatch(ps[0])) and len(ps) < 4) or (bool(_LD_ISO_DATE_RE.fullmatch(ps[0])) and len(ps) < 2)

    for open_rel in sorted(open_item_data_dirs):
        if not open_rel or open_rel in approved_set or _is_bare_date_dir(open_rel):
            continue
        cand_open = real_wd / open_rel
        if cand_open.is_file() and not cand_open.is_symlink():
            _check_file(cand_open)
            cand_open = cand_open.parent
            if not inside(cand_open, real_wd) or cand_open == real_wd or _is_bare_date_dir(cand_open.relative_to(real_wd).as_posix()):
                continue
        if not _is_real_dir(cand_open):
            continue
        rodir = real(cand_open)
        if not inside(rodir, real_wd) or rodir == real_wd:
            continue
        ostack, ocount = [(rodir, 0)], 0
        while ostack and ocount < 4096:
            cdir, odepth = ostack.pop()
            if odepth > 4:
                continue
            try:
                with os.scandir(cdir) as it:
                    for e in it:
                        ocount += 1
                        if ocount > 4096:
                            break
                        with contextlib.suppress(OSError):
                            if e.is_symlink():
                                continue
                            if e.is_dir(follow_symlinks=False):
                                if e.name not in _LD_OPEN_ITEM_SKIP_DIRS and not e.name.startswith('.'):
                                    ep = Path(e.path)
                                    erel = ep.relative_to(real_wd).as_posix()
                                    if erel not in approved_set:
                                        ostack.append((ep, odepth + 1))
                            elif e.is_file(follow_symlinks=False):
                                low = e.name.lower()
                                if (
                                    low.endswith(('.json', '.txt', '.md', '.yaml', '.yml', '.toml', '.log'))
                                    or low in ('readme', 'notes', 'note')
                                    or low.startswith(('readme.', 'notes.', 'note.'))
                                ):
                                    _check_file(Path(e.path))
            except OSError:
                continue
    return warn_out, open_out


def load_logit_dump_evidence(
    db_path: Path, approved_runs: list[str], work_data_dir: Path, *,
    coordinator_host: str = 'raptor', repo_root: Path | None = None,
    collect_hints: bool = True, collect_priority_warnings: bool = True,
    approval_item_id: int | None = None,
    extra_assoc_ids_by_run: dict[str, set[int]] | None = None,
    ignore_job_ids: set[int] | frozenset[int] = frozenset(),
    ignore_ticket_seqs: set[int] | frozenset[int] = frozenset(),
) -> dict:
    """Read-only SQLite evidence & plan-hint loader used EXCLUSIVELY by ``--class logit-dumps``."""
    conn, table_cols = _open_validated_ld_db(db_path)
    skip_jids = set(ignore_job_ids) | ({int(e)} if (e := (os.environ.get('PEERSWARM_JOB_ID') or '').strip()).isdigit() else set())
    skip_tseqs = set(ignore_ticket_seqs)
    try:
        if approval_item_id is not None:
            _validate_ld_approval_item_exists(conn, approval_item_id, db_path)

        def _query(sql: str, label: str) -> list[tuple]:
            try:
                return conn.execute(sql).fetchall()
            except sqlite3.Error as err:
                raise LivenessError(f'failed querying {label}: {err}') from err

        def _pid(v) -> int | None:
            try:
                return int(v) if (v is not None and not isinstance(v, bool) and int(v) > 0) else None
            except (TypeError, ValueError):
                return None

        real_wd = real(work_data_dir)
        run_keys = {rel: _build_approved_run_keys(rel, real_wd) for rel in approved_runs}
        active_jobs = [
            {'id': jid, 'name': str(jn or ''), 'host': str(jh or 'local').strip(), 'workdir': str(jwd or '').strip(),
             'locks_json': str(jlk or '[]'), 'command': str(jcmd or ''), 'status': str(jst or '').strip().lower(), 'item_id': _pid(jiid)}
            for jid_r, jn, jh, jwd, jlk, jcmd, jst, jiid in _query(
                "SELECT id, name, host, workdir, locks_json, command, status, item_id FROM jobs "
                "WHERE LOWER(status) IN ('running','staging','dispatching','queued')", 'jobs',
            ) if (jid := _pid(jid_r) or 0) not in skip_jids
        ]
        active_leases = [
            {'seq': lseq, 'state': str(lst or '').strip().lower(), 'resources_json': str(lres or '[]'),
             'command': str(lcmd or ''), 'task': str(ltask or ''), 'job_id': ljid}
            for lseq_r, lst, lres, lcmd, ltask, ljid_r in _query(
                "SELECT seq, state, resources_json, command, task, job_id FROM resource_tickets "
                "WHERE LOWER(state) IN ('held','queued')", 'resource_tickets',
            ) if (lseq := _pid(lseq_r) or 0) not in skip_tseqs and ((ljid := _pid(ljid_r)) is None or ljid not in skip_jids)
        ]
        job_refs, job_run_blocks, job_host_errors, job_warnings = _scan_running_jobs_for_work_data(
            active_jobs, active_leases, real_wd, coordinator_host, repo_root, run_keys,
        )

        warn_h: dict[str, list[str]] = {r: [] for r in approved_runs}
        open_h: dict[str, list[str]] = {r: [] for r in approved_runs}
        other_h: dict[str, list[str]] = {r: [] for r in approved_runs}
        if collect_hints or collect_priority_warnings:
            item_st: dict[int, str] = {}
            item_summary: dict[int, str] = {}
            open_item_ids: set[int] = set()
            open_item_data_dirs: set[str] = set()
            assoc_ids: dict[str, set[int]] = {
                rel: set((extra_assoc_ids_by_run or {}).get(rel) or ()) for rel in approved_runs
            }
            # records: (iid, is_open, is_owner_table, prefix, blob)
            records: list[tuple[int | None, bool, bool, str, str]] = []

            for r in _query('SELECT id, status, title, body, worktree_path, branch FROM items', 'items'):
                if (iid := _pid(r[0])) is not None:
                    st_s = str(r[1] or '').strip().lower()
                    item_st[iid] = st_s
                    is_open = st_s not in _LD_CLOSED_ITEMS
                    if is_open:
                        open_item_ids.add(iid)
                    blob = '\n\n'.join(s for x in r[2:] if (s := str(x or '').strip()))
                    item_summary[iid] = ' | '.join(str(x or '').strip() for x in r[2:4] if str(x or '').strip())
                    if collect_hints and is_open and iid != approval_item_id and _LD_OPEN_ITEM_DIR_QUICK_RE.search(blob):
                        open_item_data_dirs.update(p for p in _extract_work_data_prefixes(blob, real_wd) if p)
                    records.append((iid, is_open, True, f'db item #{iid} ({st_s})', blob))
            for ciid_r, body in _query('SELECT item_id, body FROM item_comments', 'item_comments'):
                ciid = _pid(ciid_r)
                st_s = item_st.get(ciid or -1, 'unknown')
                is_open = st_s not in _LD_CLOSED_ITEMS
                blob = str(body or '')
                if collect_hints and is_open and ciid != approval_item_id and _LD_OPEN_ITEM_DIR_QUICK_RE.search(blob):
                    open_item_data_dirs.update(p for p in _extract_work_data_prefixes(blob, real_wd) if p)
                records.append((ciid, is_open, False, f'db comment on #{ciid} ({st_s})', blob))
            for aiid_r, relp, desc, title in _query('SELECT item_id, rel_path, description, title FROM artifacts', 'artifacts'):
                aiid = _pid(aiid_r)
                st_s = item_st.get(aiid or -1, 'unknown')
                is_open = st_s not in _LD_CLOSED_ITEMS
                blob = '\n\n'.join(s for x in (relp, title, desc) if (s := str(x or '').strip()))
                if collect_hints and is_open and aiid != approval_item_id and _LD_OPEN_ITEM_DIR_QUICK_RE.search(blob):
                    open_item_data_dirs.update(p for p in _extract_work_data_prefixes(blob, real_wd) if p)
                records.append((aiid, is_open, True, f'db artifact on #{aiid} ({st_s})', blob))
            for rid_r, rst, rart, rbr, riid_r, rsum, rrep in _query('SELECT id, status, artifact_path, branch, item_id, summary, report_path FROM reviews', 'reviews'):
                rid, riid, rst_s = _pid(rid_r) or 0, _pid(riid_r), str(rst or '').strip().lower()
                is_open = rst_s not in _LD_CLOSED_REVIEWS and not (riid is not None and item_st.get(riid) in _LD_CLOSED_ITEMS)
                records.append((riid, is_open, False, f'db review #{rid} ({rst_s})', '\n\n'.join(s for x in (rart, rbr, rsum, rrep) if (s := str(x or '').strip()))))
            has_ans = 'answer' in table_cols['operator_asks']
            for arow in _query('SELECT status, subject, body, artifact_path, item_id' + (', answer' if has_ans else '') + ' FROM operator_asks', 'operator_asks'):
                ast_s = str(arow[0] or '').strip().lower()
                parts = [str(x or '').strip() for x in arow[1:4]] + ([f'answer={arow[5]}'] if has_ans and arow[5] else [])
                records.append((_pid(arow[4]), ast_s not in _LD_CLOSED_ASKS, False, f'db operator_ask ({ast_s})', '\n\n'.join(p for p in parts if p)))
            for m_ack, m_subj, m_body, m_art, _mk, miid_r in _query('SELECT acked_at, subject, body, artifact_path, kind, item_id FROM messages', 'messages'):
                is_open = not (m_ack is not None and str(m_ack).strip())
                records.append((_pid(miid_r), is_open, False, f'db message ({"unacked" if is_open else "acked"})', '\n\n'.join(s for x in (m_subj, m_body, m_art) if (s := str(x or '').strip()))))

            matched_direct: set[tuple[str, int]] = set()
            all_fast_needles = tuple(dict.fromkeys(n for keys in run_keys.values() for n in keys.fast_needles))
            # Pass 1: direct run mentions (priority warnings ALWAYS included in full, incl. approval_item!).
            for rec_idx, (iid, is_open, is_owner_tbl, prefix, blob) in enumerate(records):
                if not blob:
                    continue
                low_blob = blob.lower()
                if not any(n in low_blob for n in all_fast_needles):
                    continue
                is_approval = approval_item_id is not None and iid == approval_item_id
                wtxt: str | None = None
                for rel, keys in run_keys.items():
                    if not _ld_mentions_run(blob, keys):
                        continue
                    matched_direct.add((rel, rec_idx))
                    if is_owner_tbl and iid is not None and not is_approval:
                        assoc_ids[rel].add(iid)
                    if wtxt is None:
                        wtxt = _ld_extract_priority_warning(blob)
                    if wtxt:
                        lbl = f'{prefix} [approval_item]' if is_approval else prefix
                        warn_h[rel].append(f'WARNING: {lbl}: "{wtxt}"')
                    elif collect_hints and not is_approval:
                        line = f'{prefix}: "{_ld_snippet(blob, keys)}"'
                        bkt = open_h[rel] if is_open else other_h[rel]
                        if line not in bkt and len(bkt) < 32:
                            bkt.append(line)

            # Pass 2: associated item IDs (open-item hint, #<id> / "item <id>" refs, and warnings on assoc items).
            for rel, aids in assoc_ids.items():
                if not aids:
                    continue
                if collect_hints:
                    for aid in sorted(aids):
                        if aid in open_item_ids:
                            line = f'associated open item #{aid} ({item_st[aid]}): "{_ld_snippet(item_summary.get(aid, ""))}"'
                            if line not in open_h[rel] and len(open_h[rel]) < 32:
                                open_h[rel].append(line)
                aid_strs = tuple(str(a) for a in sorted(aids))
                aid_re = re.compile(
                    r'(?<![A-Za-z0-9_])(?:#|item\s+#?)(' + '|'.join(aid_strs) + r')(?![0-9])',
                    re.IGNORECASE,
                )
                for rec_idx, (iid, is_open, _is_owner_tbl, prefix, blob) in enumerate(records):
                    on_assoc = iid is not None and iid in aids
                    if (not is_open and not on_assoc) or (rel, rec_idx) in matched_direct or not blob:
                        continue
                    ref_hit: int | None = None
                    if not on_assoc:
                        if not any(s in blob for s in aid_strs):
                            continue
                        m_id = aid_re.search(blob)
                        if m_id is None:
                            continue
                        ref_hit = int(m_id.group(1))
                    is_approval = approval_item_id is not None and iid == approval_item_id
                    wtxt = _ld_extract_priority_warning(blob)
                    if wtxt and (on_assoc or is_open):
                        lbl = f'{prefix} [approval_item]' if is_approval else prefix
                        tag = f' (refs #{ref_hit})' if (ref_hit is not None and not on_assoc) else ''
                        warn_h[rel].append(f'WARNING: {lbl}{tag}: "{wtxt}"')
                    elif collect_hints and is_open and not is_approval and ref_hit is not None:
                        line = f'{prefix} (refs #{ref_hit}): "{_ld_snippet(blob)}"'
                        if line not in open_h[rel] and len(open_h[rel]) < 32:
                            open_h[rel].append(line)

            # Pass 3 (plan hints): paths named in <repo_root>/docs/ and files in folders of open items.
            if collect_hints:
                doc_w, doc_o = _scan_docs_for_logit_runs(repo_root, run_keys)
                oi_w, oi_o = _scan_open_item_files_for_logit_runs(real_wd, run_keys, open_item_data_dirs)
                for rel in approved_runs:
                    warn_h[rel].extend((*doc_w[rel], *oi_w[rel]))
                    for oline in (*doc_o[rel], *oi_o[rel]):
                        if oline not in open_h[rel] and len(open_h[rel]) < 48:
                            open_h[rel].append(oline)

            for rel in approved_runs:
                warn_h[rel] = _ld_dedup_warning_lines(warn_h[rel])

        return {
            'run_keys': run_keys, 'reasons_by_run': job_run_blocks,
            'db_warn_hints_by_run': warn_h, 'db_open_hints_by_run': open_h, 'db_other_hints_by_run': other_h,
            'job_refs': job_refs, 'job_host_errors': job_host_errors, 'job_warnings': job_warnings,
        }
    finally:
        conn.close()


def _scan_work_data_symlinks(
    work_data_dir: Path, approved_runs: list[str] | None = None,
) -> tuple[list[tuple[str, Path]], list[str]]:
    """Scan ``work/data/`` at unlimited depth via ``find -xdev -type l`` for symlinks overlapping approved runs."""
    wd_str = str(real(work_data_dir)).rstrip('/')
    wd_pref = wd_str + '/'
    if not os.access(wd_str, os.R_OK | os.X_OK):
        return [], ['symlink_scan_incomplete:work_data_unreadable']
    app_strs = [f'{wd_pref}{r}' for r in (approved_runs or ())]
    try:
        proc = subprocess.run(['find', wd_str, '-xdev', '-type', 'l', '-print0'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    except (subprocess.TimeoutExpired, OSError) as err:
        return [], [f'symlink_scan_incomplete:{type(err).__name__}']
    if proc.returncode not in (0, 1):
        return [], [f'symlink_scan_incomplete:find_rc_{proc.returncode}']
    symlinks: list[tuple[str, Path]] = []
    for raw in proc.stdout.split(b'\0'):
        if not raw:
            continue
        lp = os.fsdecode(raw)
        with contextlib.suppress(OSError):
            if os.readlink(lp).startswith(('/mnt/', '/usr/', '/lib/', '/lib64/', '/etc/', '/proc/', '/dev/', '/sys/', '/opt/')):
                continue
            res = os.path.realpath(lp)
            if res != wd_str and res.startswith(wd_pref) and lp.startswith(wd_pref):
                if not app_strs or any(res == a or res.startswith(a + '/') or a.startswith(res + '/') for a in app_strs):
                    symlinks.append((lp[len(wd_pref):], Path(res)))
    return symlinks, []


def _scan_approved_run_local_state(
    work_data_dir: Path, root_dev: int, approved_rel: str, *,
    ignore_dir_paths: set[Path] | frozenset[Path] = frozenset(),
    ignore_ino_ctimes: dict[tuple[int, int], tuple[int, int]] | None = None,
) -> dict:
    """Scan run ancestors + approved dir via O_DIRECTORY|O_NOFOLLOW for KEEP marker files, notes (hints), and age."""
    real_wd, parts = real(work_data_dir), tuple(approved_rel.split('/'))
    markers, note_warn_hints, note_hints, manifest_iids, seen_notes, files = {}, [], [], set(), set(), []
    newest_ts, unreadable_err, open_err, unread_or_cut_notes = 0.0, '', '', 0

    def _inspect_entry(dpath: Path, name: str, st_e: os.stat_result) -> None:
        nonlocal unread_or_cut_notes
        low, rel_e = name.lower(), (dpath / name).relative_to(real_wd).as_posix()
        if low == '.keep' or low.startswith('keep'):
            markers.setdefault(dpath, []).append(f'keep_marker_file:{rel_e}')
        if stat.S_ISREG(st_e.st_mode) and not stat.S_ISLNK(st_e.st_mode) and rel_e not in seen_notes:
            is_note = (
                low.endswith(('.txt', '.md', '.log'))
                or low in ('readme', 'notes', 'note')
                or low.startswith(('readme.', 'notes.', 'note.'))
            )
            is_json = low.endswith('.json')
            if is_note or is_json:
                seen_notes.add(rel_e)
                txt, status = _read_bounded_text(dpath / name, _LD_NOTE_MAX)
                if status == 'truncated':
                    unread_or_cut_notes += 1
                if status in ('ok', 'truncated') and txt and txt.strip():
                    if is_json and '"item_id"' in txt:
                        manifest_iids.update(int(m.group(1)) for m in re.finditer(r'"item_id"\s*:\s*([1-9][0-9]{0,6})', txt))
                    if wtxt := _ld_extract_priority_warning(txt):
                        note_warn_hints.append(f'WARNING: note {rel_e}: "{wtxt}"')
                    elif not (low == 'rows.json' and '"cuteafd.fidelity.rows/1"' in txt):
                        note_hints.append(f'note {rel_e}: "{_ld_snippet(txt)}"')
                elif status.startswith(('unreadable:', 'read_error:')):
                    unread_or_cut_notes += 1
                    note_hints.append(f'note {rel_e}: (unreadable: {status})')
            elif low.endswith(_LD_UNREAD_NOTE_EXTS) or (low.startswith('result') and not low.endswith(_LD_EXTS)):
                seen_notes.add(rel_e)
                unread_or_cut_notes += 1

    def _err_res(missing: bool, oerr: str, uerr: str) -> dict:
        return {'missing': missing, 'open_err': oerr, 'unreadable_err': uerr, 'markers': markers,
                'note_warn_hints': note_warn_hints, 'note_hints': note_hints, 'manifest_iids': manifest_iids,
                'unread_or_cut_notes': unread_or_cut_notes, 'files': [], 'newest_ts': 0.0 if missing else float('inf')}

    for depth_idx in range(len(_ld_run_root_parts(parts)), len(parts)):
        anc_parts = parts[:depth_idx]
        afd, aerr = _open_dir_chain_nofollow(real_wd, anc_parts, root_dev)
        if afd is None:
            if aerr == 'not_found':
                return _err_res(True, aerr, '')
            open_err, unreadable_err = aerr, (aerr if aerr.startswith('unreadable_run_dir') else f'unreadable_run_dir:{aerr}')
            break
        try:
            anc_path = real_wd.joinpath(*anc_parts)
            for name in sorted(os.listdir(afd)):
                with contextlib.suppress(OSError):
                    if (st_e := os.lstat(name, dir_fd=afd)).st_dev == root_dev:
                        _inspect_entry(anc_path, name, st_e)
        except OSError as err:
            unreadable_err = f'unreadable_run_dir:listdir_failed:{err.errno or type(err).__name__}'
        finally:
            os.close(afd)

    app_fd, err = _open_dir_chain_nofollow(real_wd, parts, root_dev)
    if app_fd is None:
        return _err_res(err == 'not_found', open_err or err, '' if err == 'not_found' else (err if err.startswith('unreadable_run_dir') else f'unreadable_run_dir:{err}'))
    approved_path = real_wd.joinpath(*parts)
    try:
        res_app = real(approved_path)
        if not inside(res_app, real_wd) or res_app == real_wd:
            os.close(app_fd)
            return _err_res(False, 'symlink_or_not_dir:escapes', 'approved_run_escapes_work_data')
    except OSError as err:
        os.close(app_fd)
        return _err_res(False, str(err), f'unreadable_run_dir:{err}')

    stack, visited = [(app_fd, approved_path, 0)], 0
    try:
        while stack:
            cur_fd, cur_path, depth = stack.pop()
            try:
                if cur_path not in ignore_dir_paths:
                    cst = os.fstat(cur_fd)
                    newest_ts = max(newest_ts, cst.st_mtime, cst.st_ctime)
                try:
                    names = sorted(os.listdir(cur_fd))
                except OSError as err:
                    unreadable_err, newest_ts = f'unreadable_run_dir:listdir_failed:{err.errno or type(err).__name__}', float('inf')
                    continue
                for name in names:
                    if (visited := visited + 1) > _LD_SCAN_MAX_ENTRIES:
                        unreadable_err, newest_ts = 'unreadable_run_dir:entry_cap_exceeded', float('inf')
                        break
                    try:
                        st_e = os.lstat(name, dir_fd=cur_fd)
                    except FileNotFoundError:
                        continue
                    except OSError as err:
                        unreadable_err, newest_ts = f'unreadable_run_dir:lstat_failed:{err.errno or type(err).__name__}', float('inf')
                        continue
                    if st_e.st_dev != root_dev or stat.S_ISLNK(st_e.st_mode):
                        continue
                    child_path, is_dir = cur_path / name, stat.S_ISDIR(st_e.st_mode)
                    if not (is_dir and child_path in ignore_dir_paths):
                        ino_ov = (ignore_ino_ctimes or {}).get((st_e.st_dev, st_e.st_ino))
                        newest_ts = max(newest_ts, st_e.st_mtime) if (ino_ov and st_e.st_ctime_ns == ino_ov[0]) else max(newest_ts, st_e.st_mtime, st_e.st_ctime)
                    _inspect_entry(cur_path, name, st_e)
                    if is_dir and name != '.git' and not name.startswith('.'):
                        if depth >= _LD_SCAN_MAX_DEPTH:
                            unreadable_err, newest_ts = 'unreadable_run_dir:depth_cap_exceeded', float('inf')
                            continue
                        try:
                            cfd = os.open(name, _DIR_OPEN_FLAGS, dir_fd=cur_fd)
                            if os.fstat(cfd).st_dev != root_dev:
                                os.close(cfd)
                                continue
                            stack.append((cfd, child_path, depth + 1))
                        except FileNotFoundError:
                            continue
                        except OSError as err:
                            unreadable_err, newest_ts = f'unreadable_run_dir:subdir_open_failed:{err.errno or type(err).__name__}', float('inf')
                    elif stat.S_ISREG(st_e.st_mode) and not name.startswith('.'):
                        files.append((child_path, st_e))
            finally:
                os.close(cur_fd)
    finally:
        for rem_fd, _, _ in stack:
            with contextlib.suppress(OSError):
                os.close(rem_fd)
    return {
        'missing': False, 'open_err': open_err, 'unreadable_err': unreadable_err, 'markers': markers,
        'note_warn_hints': note_warn_hints, 'note_hints': note_hints, 'manifest_iids': manifest_iids,
        'unread_or_cut_notes': unread_or_cut_notes, 'files': files, 'newest_ts': newest_ts,
    }


def _check_keep_and_proc_pre_unlink(target_path: Path, stop_dir: Path, work_data_dir: Path, cache_root: Path) -> str | None:
    """Fast pre-unlink check for a newly dropped KEEP*/.keep marker or open/mapped FD in /proc."""
    cur = target_path.parent
    while True:
        try:
            for name in os.listdir(cur):
                if name.lower() == '.keep' or name.lower().startswith('keep'):
                    return f'keep_marker_file:{(cur / name).relative_to(work_data_dir).as_posix()}'
        except OSError as err:
            return f'keep_marker_check_error:{err.errno or type(err).__name__}'
        if cur in (stop_dir, work_data_dir) or cur.parent == cur:
            break
        cur = cur.parent
    if _process_paths is _DEFAULT_PROCESS_PATHS:
        busy, _, unknown = _scan_processes_detailed(target_path.parent, ignore_self_pid=True, extra_roots=(work_data_dir,), fd_only=True)
        if unknown:
            return f'unreadable_user_procs:{unknown[0]["pid"]}:{unknown[0]["comm"]}'
    else:
        busy, _ = _process_paths(cache_root, ignore_self_pid=True)
    for bp, pids in (busy.items() if isinstance(busy, dict) else ((b, set()) for b in busy)):
        if bp == target_path:
            return f'in_use_by_process:pid={min(pids)}' if pids else 'in_use_by_process'
    return None


@dataclass
class _LogitDumpContext:
    work_data_dir: Path
    root_dev: int
    evidence: dict
    symlinks: list[tuple[str, Path]]
    run_local: dict[str, dict]
    pins: list[PinEntry]
    surviving_mounts: list[tuple[Path, str, bool]]
    busy_paths: dict[Path, set[int]] | list[Path]
    held_inodes: set[int]
    active_refs: list[dict]
    host_blocks: list[str]
    rows_cache: dict[Path, tuple[bool, frozenset[str]]]
    refreshed_mono: float


def _build_logit_dump_context(
    *, work_data_dir: Path, root_dev: int, db_path: Path, approved_runs: list[str],
    repo_root: Path | None, coordinator_host: str, cache_root: Path, now_dt: dt.datetime,
    coordinator_pins: list[dict], docker_bin: str, require_docker: bool, extra_active_refs: list[dict],
    collect_hints: bool = True, collect_priority_warnings: bool = True, approval_item_id: int | None = None,
    ignore_job_ids: set[int] | frozenset[int] = frozenset(),
    ignore_ticket_seqs: set[int] | frozenset[int] = frozenset(),
    ignore_dir_paths: set[Path] | frozenset[Path] = frozenset(),
    ignore_ino_ctimes: dict[tuple[int, int], tuple[int, int]] | None = None,
    reuse_symlinks: tuple[list[tuple[str, Path]], list[str]] | None = None,
    fail_closed_unreadable_procs: bool = False,
) -> _LogitDumpContext:
    refresh_started, real_wd = time.monotonic(), real(work_data_dir)
    pins = load_host_pins(cache_root, now_dt, coordinator_pins)
    _, containers, docker_err = _inspect_containers(docker_bin=docker_bin, require_docker=require_docker)
    if containers is None:
        raise LivenessError(f'docker_unavailable: {docker_err}')
    surviving_mounts = [(src, c.name, _container_is_active(c)) for c in containers for src, _dst in c.mounts]
    if _process_paths is _DEFAULT_PROCESS_PATHS:
        busy_paths, _, unknown_procs = _scan_processes_detailed(cache_root, ignore_self_pid=True, extra_roots=(real_wd,))
    else:
        busy_paths, unknown_procs = _process_paths(cache_root, ignore_self_pid=True)[0], []
    if fail_closed_unreadable_procs and unknown_procs:
        raise LivenessError('unreadable_user_processes_fail_closed: ' + ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_procs[:6]))
    run_local = {
        rel: _scan_approved_run_local_state(real_wd, root_dev, rel, ignore_dir_paths=ignore_dir_paths, ignore_ino_ctimes=ignore_ino_ctimes)
        for rel in approved_runs
    }
    manifest_iids_by_run = {rel: set(run_local[rel].get('manifest_iids') or ()) for rel in approved_runs}
    evidence = load_logit_dump_evidence(
        db_path, approved_runs, real_wd, coordinator_host=coordinator_host, repo_root=repo_root,
        collect_hints=collect_hints, collect_priority_warnings=collect_priority_warnings,
        approval_item_id=approval_item_id, extra_assoc_ids_by_run=manifest_iids_by_run,
        ignore_job_ids=ignore_job_ids, ignore_ticket_seqs=ignore_ticket_seqs,
    )
    symlinks, sym_errs = reuse_symlinks if reuse_symlinks is not None else _scan_work_data_symlinks(real_wd, approved_runs)
    host_blocks = list(dict.fromkeys([
        *(['unreadable_user_procs:' + ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_procs[:4])] if unknown_procs else []),
        *evidence['job_host_errors'], *sym_errs,
    ]))
    combined_refs = list(extra_active_refs) + scan_live_driver_refs() + _extract_container_broad_mount_refs(containers, cache_root, extra_roots=(real_wd,))
    return _LogitDumpContext(
        work_data_dir=real_wd, root_dev=root_dev, evidence=evidence, symlinks=symlinks, run_local=run_local,
        pins=pins, surviving_mounts=surviving_mounts, busy_paths=busy_paths, held_inodes=held_lock_inodes(),
        active_refs=combined_refs, host_blocks=host_blocks, rows_cache={}, refreshed_mono=refresh_started,
    )


def logit_dump_reasons_to_keep(
    file_path: Path, st: os.stat_result, *, approved_rel: str, ctx: _LogitDumpContext,
    cutoff: float, me_uid: int, expected_fp: dict | None = None, ino_override: tuple[int, int] | None = None,
) -> list[str]:
    """Single unified hard-guard decision function called identically by BOTH plan and apply."""
    reasons, real_wd = [], ctx.work_data_dir

    def _add(r: str) -> None:
        if r and r not in reasons:
            reasons.append(r)

    for hb in ctx.host_blocks:
        _add(hb)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        _add('not_regular_file')
    if st.st_dev != ctx.root_dev:
        _add('crosses_filesystem_mount')
    if st.st_uid != me_uid:
        _add(f'different_owner_uid:{st.st_uid}')
    approved_dir = real_wd / approved_rel
    try:
        rel_to_wd = file_path.relative_to(real_wd)
        file_path.relative_to(approved_dir)
    except ValueError:
        _add('outside_approved_run')
        return reasons
    rel_posix, file_parts, approved_parts = rel_to_wd.as_posix(), rel_to_wd.parts, tuple(approved_rel.split('/'))

    if _classify_logit_dump_file(file_path, real_wd, rows_cache=ctx.rows_cache) is None:
        _add('not_raw_logit_dump_file')
    _add(_logit_dump_protected_path_reason(file_parts, approved_parts))
    if st.st_mtime > cutoff:
        _add('within_logit_dump_ttl_mtime')
    eff_ctime = (int(expected_fp['ctime_ns']) / 1e9) if (ino_override and expected_fp and 'ctime_ns' in expected_fp and st.st_ctime_ns == ino_override[0]) else st.st_ctime
    if eff_ctime > cutoff:
        _add('within_logit_dump_ttl_ctime')

    rstate = ctx.run_local.get(approved_rel) or {}
    if rstate.get('unreadable_err'):
        _add(str(rstate['unreadable_err']))
    if float(rstate.get('newest_ts') or 0.0) > cutoff:
        _add('run_dir_within_logit_dump_ttl')
    run_root_dir, cur_anc = real_wd.joinpath(*_ld_run_root_parts(approved_parts)), file_path.parent
    while True:
        for r in (rstate.get('markers') or {}).get(cur_anc, ()):
            _add(r)
        if cur_anc in (run_root_dir, real_wd) or cur_anc.parent == cur_anc:
            break
        cur_anc = cur_anc.parent
    for mdir, mlist in (rstate.get('markers') or {}).items():
        if inside(mdir, approved_dir):
            for r in mlist:
                _add(r)

    keys: _ApprovedRunKeys = ctx.evidence['run_keys'][approved_rel]
    for pin in ctx.pins:
        if any(related(file_path, pp) or related(approved_dir, pp) for pp in pin.protected_paths) or _ld_mentions_run(f'{pin.rel} {pin.reason}', keys):
            _add(f'evidence_pin:{pin.owner}')
            break
    for srel, target_p in ctx.symlinks:
        link_path = real_wd / srel
        # Internal symlinks whose link location AND target both stay strictly inside the same
        # approved run folder (e.g. latest -> a) do not block deletion of that approved run,
        # unless the symlink's own path matches the golden/reference protected-path check.
        if (
            inside(link_path, approved_dir)
            and link_path != approved_dir
            and inside(target_p, approved_dir)
            and not _logit_dump_protected_path_reason(tuple(srel.split('/')), approved_parts)
        ):
            continue
        if target_p != real_wd and (inside(file_path, target_p) or target_p == file_path):
            _add(f'symlink_reference_in_work_data:{srel}')
            break
    for r in ctx.evidence['reasons_by_run'].get(approved_rel, ()):
        _add(r)
    for jlabel, jpref, jtext in ctx.evidence['job_refs']:
        if jpref is not None:
            if jpref == '' or rel_posix == jpref or rel_posix.startswith(jpref + '/') or jpref.startswith(rel_posix + '/'):
                _add(f'active_job_script_prefix:{jlabel}:{jpref or "work/data"}')
        elif jtext and _ld_mentions_run(jtext, keys):
            _add(f'active_job_script_ref:{jlabel}')
    for bp, pids in (ctx.busy_paths.items() if isinstance(ctx.busy_paths, dict) else ((b, set()) for b in ctx.busy_paths)):
        if bp == file_path or (bp != real_wd and inside(bp, real_wd) and related(bp, file_path)):
            _add(f'in_use_by_process:pid={min(pids)}' if pids else 'in_use_by_process')
            break
    if st.st_ino in ctx.held_inodes:
        _add('holds_locked_file')
    for m_src, m_name, is_active in ctx.surviving_mounts:
        if is_active and not _is_broad_mount(m_src, (real_wd,)) and related(m_src, file_path):
            _add(f'mounted_by_container:{m_name}')
            break
    for ar in _active_ref_reasons(ctx.active_refs, full_path=str(file_path), rel_path=rel_posix, tokens=keys.name_tokens):
        _add(ar)

    if expected_fp is not None:
        alloc_b = st.st_blocks * 512 if st.st_blocks > 0 else st.st_size
        exp_ctime_ns = ino_override[0] if ino_override is not None else expected_fp.get('ctime_ns')
        exp_nlink = ino_override[1] if ino_override is not None else expected_fp.get('nlink')
        for failed, code in (
            ((st.st_dev, st.st_ino) != (int(expected_fp['dev']), int(expected_fp['ino'])), 'plan_inode_changed'),
            (st.st_size != int(expected_fp['size']), 'plan_size_changed'),
            (st.st_mtime_ns != int(expected_fp['mtime_ns']), 'plan_mtime_changed'),
            (exp_ctime_ns is not None and st.st_ctime_ns != int(exp_ctime_ns), 'plan_ctime_changed'),
            ('alloc_bytes' in expected_fp and alloc_b != int(expected_fp['alloc_bytes']), 'plan_alloc_bytes_changed'),
            (exp_nlink is not None and st.st_nlink != int(exp_nlink), 'plan_nlink_changed'),
        ):
            if failed:
                _add(code)
                break
    return reasons


@contextlib.contextmanager
def _reverify_logit_dump_before_unlink(
    parent_fd: int, child_name: str, *, expected_st: os.stat_result, expected_dev: int,
    expected_uid: int, expected_alloc_bytes: int, target_path: Path | None = None,
    stop_dir: Path | None = None, work_data_dir: Path | None = None, cache_root: Path | None = None,
):
    """Post-audit, pre-unlinkat descriptor-anchored verification holding exclusive flock across unlinkat."""
    vfd: int | None = None
    locked, skip_reason = False, None

    def _release() -> None:
        nonlocal vfd, locked
        if vfd is not None:
            fd_c, was_l, vfd, locked = vfd, locked, None, False
            try:
                if was_l:
                    with contextlib.suppress(OSError):
                        fcntl.flock(fd_c, fcntl.LOCK_UN)
            finally:
                os.close(fd_c)

    try:
        vfd = os.open(child_name, os.O_RDONLY | os.O_NOFOLLOW | _O_CLOEXEC | os.O_NONBLOCK, dir_fd=parent_fd)
        try:
            fcntl.flock(vfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            locked = True
        except BlockingIOError:
            skip_reason = 'rechecked:post_audit_holds_locked_file'
        except OSError as lock_err:
            skip_reason = (
                'rechecked:post_audit_holds_locked_file' if lock_err.errno in (errno.EAGAIN, errno.EWOULDBLOCK)
                else f'rechecked:post_audit_lock_check_error:{lock_err.errno or type(lock_err).__name__}'
            )
        if skip_reason is None:
            fd_st, post_st = os.fstat(vfd), os.lstat(child_name, dir_fd=parent_fd)
            exp_pair = (expected_st.st_dev, expected_st.st_ino)
            fd_alloc = fd_st.st_blocks * 512 if fd_st.st_blocks > 0 else fd_st.st_size
            post_alloc = post_st.st_blocks * 512 if post_st.st_blocks > 0 else post_st.st_size
            for failed, code in (
                (stat.S_ISLNK(post_st.st_mode) or not stat.S_ISREG(post_st.st_mode) or not stat.S_ISREG(fd_st.st_mode), 'not_regular_file'),
                (post_st.st_dev != expected_dev or fd_st.st_dev != expected_dev, 'crosses_filesystem_mount'),
                (post_st.st_uid != expected_uid or fd_st.st_uid != expected_uid, f'different_owner_uid:{post_st.st_uid}'),
                ((fd_st.st_dev, fd_st.st_ino) != exp_pair or (post_st.st_dev, post_st.st_ino) != exp_pair, 'inode_changed'),
                (fd_st.st_size != expected_st.st_size or post_st.st_size != expected_st.st_size, 'size_changed'),
                (fd_st.st_mtime_ns != expected_st.st_mtime_ns or post_st.st_mtime_ns != expected_st.st_mtime_ns, 'mtime_changed'),
                (fd_st.st_ctime_ns != expected_st.st_ctime_ns or post_st.st_ctime_ns != expected_st.st_ctime_ns, 'ctime_changed'),
                (fd_alloc != expected_alloc_bytes or post_alloc != expected_alloc_bytes, 'alloc_bytes_changed'),
                (fd_st.st_nlink != expected_st.st_nlink or post_st.st_nlink != expected_st.st_nlink, 'nlink_changed'),
            ):
                if failed:
                    skip_reason = f'rechecked:post_audit_{code}'
                    break
        if skip_reason is None and target_path and stop_dir and work_data_dir and cache_root:
            if (hit := _check_keep_and_proc_pre_unlink(target_path, stop_dir, work_data_dir, cache_root)) is not None:
                skip_reason = f'rechecked:post_audit_{hit}'
    except OSError as err:
        skip_reason = (
            f'rechecked:post_audit_nofollow_refused:{err.errno}' if err.errno in (errno.ELOOP, errno.ENOTDIR)
            else 'rechecked:post_audit_vanished' if err.errno == errno.ENOENT
            else f'rechecked:post_audit_open_error:{err.errno or type(err).__name__}'
        )
    except BaseException:
        _release()
        raise
    if skip_reason is not None:
        _release()
        yield skip_reason, None
        return
    try:
        yield None, vfd
    finally:
        _release()


def _resolve_work_data_dir_for_logit_dumps(cache_root: Path, payload: dict) -> Path | None:
    if isinstance(raw_wd := payload.get('work_data_dir'), str) and raw_wd.strip():
        return Path(raw_wd).expanduser() if _is_real_dir(Path(raw_wd).expanduser()) else None
    if cache_root.exists() and not cache_root.is_symlink() and cache_root.is_dir():
        rr = real(cache_root)
        if rr.name == 'caches' and rr.parent.name == 'peerswarm.state' and _is_real_dir(rr.parent / 'work' / 'data'):
            return rr.parent / 'work' / 'data'
    return None


def _plan_work_data_logit_dumps(
    *, approved_runs: list[str], ctx: _LogitDumpContext, now: float, cutoff: float, me_uid: int,
) -> tuple[list[dict], list[dict], int, int, list[str], dict[str, list[str]], dict[str, int]]:
    real_wd = ctx.work_data_dir
    for approved_rel in approved_runs:
        rstate = ctx.run_local.get(approved_rel) or {}
        if rstate.get('missing'):
            raise LivenessError(f'approved run folder not found under work/data/: {approved_rel}')
        if str(rstate.get('open_err') or '').startswith('symlink_or_not_dir:'):
            raise LivenessError(f'approved run folder refused ({rstate["open_err"]}): {approved_rel}')

    raw_cands, kept, warnings = [], [], list(ctx.evidence.get('job_warnings') or ())
    plan_hints, non_dump_counts = {r: [] for r in approved_runs}, {r: 0 for r in approved_runs}
    notable_by_run: dict[str, set[str]] = {r: set() for r in approved_runs}
    seen_files, seen_kept, kept_bytes = set(), set(), 0

    for approved_rel in sorted(approved_runs, key=lambda r: (-len(r.split('/')), r)):
        rstate, approved_parts = ctx.run_local.get(approved_rel) or {}, tuple(approved_rel.split('/'))
        if not rstate.get('files') and rstate.get('unreadable_err'):
            kept.append(_ld_kept_entry(str(real_wd / approved_rel), f'work/data/{approved_rel}', [str(rstate['unreadable_err'])], kind='work_data_logit_dump_run', meta={'approved_run': approved_rel}))
            continue
        for child_path, st in rstate.get('files') or ():
            if child_path in seen_files:
                continue
            seen_files.add(child_path)
            if (rule := _classify_logit_dump_file(child_path, real_wd, rows_cache=ctx.rows_cache)) is None:
                non_dump_counts[approved_rel] += 1
                continue
            rel_to_wd = child_path.relative_to(real_wd)
            notable_by_run[approved_rel].update(_logit_dump_hint_path_names(rel_to_wd.parts, approved_parts))
            alloc_b, ino_pair = (st.st_blocks * 512 if st.st_blocks > 0 else st.st_size), (st.st_dev, st.st_ino)
            keep_r = logit_dump_reasons_to_keep(child_path, st, approved_rel=approved_rel, ctx=ctx, cutoff=cutoff, me_uid=me_uid)
            entry = {
                'kind': 'work_data_logit_dump', 'cleanup_class': 'logit-dumps',
                'target': str(child_path), 'rel': f'work/data/{rel_to_wd.as_posix()}', 'bytes': alloc_b,
                'age_hours': round(max(0.0, (now - max(st.st_mtime, st.st_ctime)) / 3600.0), 2),
                'inode': {'dev': st.st_dev, 'ino': st.st_ino},
                'meta': {'approved_run': approved_rel, 'match_rule': rule, 'size': st.st_size, 'alloc_bytes': alloc_b,
                         'mtime_ns': st.st_mtime_ns, 'ctime_ns': st.st_ctime_ns, 'nlink': st.st_nlink},
            }
            if keep_r:
                entry['reasons'] = keep_r
                kept.append(entry)
                if ino_pair not in seen_kept:
                    seen_kept.add(ino_pair)
                    kept_bytes += alloc_b
            else:
                entry['reason'] = f'approved_logit_dump:{rule}'
                raw_cands.append((entry, ino_pair, alloc_b, st.st_nlink))

    planned_links: dict[tuple[int, int], int] = {}
    for _, ino_pair, _, _ in raw_cands:
        planned_links[ino_pair] = planned_links.get(ino_pair, 0) + 1
    candidates, seen_recl, ext_hl, recl_bytes = [], set(), {}, 0
    for entry, ino_pair, alloc_b, nlink in sorted(raw_cands, key=lambda x: x[0]['rel']):
        if nlink > 1 and planned_links.get(ino_pair, 0) < nlink:
            entry['bytes'], entry['meta']['external_hardlink'] = 0, True
            ext_hl[entry['meta']['approved_run']] = ext_hl.get(entry['meta']['approved_run'], 0) + 1
        elif ino_pair in seen_recl:
            entry['bytes'], entry['meta']['hardlink_duplicate'] = 0, True
        else:
            seen_recl.add(ino_pair)
            recl_bytes += alloc_b
        candidates.append(entry)

    for rel in approved_runs:
        rstate = ctx.run_local.get(rel) or {}
        ordered: list[str] = []

        def _add_h(h: str) -> None:
            if h and h not in ordered:
                ordered.append(h)

        # 1. High-priority WARNING hints FIRST, in full, zero cap, deduplicated with (xN) count.
        for h in _ld_dedup_warning_lines((
            *(rstate.get('note_warn_hints') or ()),
            *(ctx.evidence.get('db_warn_hints_by_run') or {}).get(rel, ()),
        )):
            _add_h(h)
        # 2. Notable path/folder names in run (hf, torch, bf16, ...) and unread/cut notes notice.
        if notable_by_run[rel]:
            _add_h(f'notable path/folder names in run: {", ".join(sorted(notable_by_run[rel]))}')
        if unread_cnt := int(rstate.get('unread_or_cut_notes') or 0):
            _add_h(f'{unread_cnt} notes not read or cut')
        # 3. Open items, #<id> references, docs/ references, and open-item folder files.
        for h in (ctx.evidence.get('db_open_hints_by_run') or {}).get(rel, ()):
            _add_h(h)
        # 4. Ordinary non-warning run notes, closed DB mentions, and external hardlinks.
        for h in (*(rstate.get('note_hints') or ()), *(ctx.evidence.get('db_other_hints_by_run') or {}).get(rel, ())):
            _add_h(h)
        if ext_hl.get(rel):
            _add_h(f'{ext_hl[rel]} candidate file(s) have external hardlink(s) outside this plan (0 bytes freed on disk)')
        plan_hints[rel] = ordered
    kept.sort(key=lambda x: x.get('rel') or x.get('target') or '')
    return candidates, kept, recl_bytes, kept_bytes, warnings, plan_hints, non_dump_counts


def _apply_work_data_logit_dumps(
    *, work_data_dir: Path, root_dev: int, db_path: Path, approved_runs: list[str],
    approved_paths: list[str], approved_file_fingerprints: dict[str, dict], plan_in_sha256: str,
    approved_by: str, approval_item: str, approval_item_id: int | None = None,
    repo_root: Path | None, coordinator_host: str,
    cache_root: Path, now_dt: dt.datetime, cutoff: float, me_uid: int, coordinator_pins: list[dict],
    docker_bin: str, require_docker: bool, extra_active_refs: list[dict], actor: str, actor_source: str,
    run_id: str, host: str, write_host_audit,
    ignore_job_ids: set[int] | frozenset[int] = frozenset(),
    ignore_ticket_seqs: set[int] | frozenset[int] = frozenset(),
) -> tuple[list[dict], list[dict], list[str], list[str], int, str]:
    real_wd, removed, kept, errors, apply_warnings, reclaimed_alloc = real(work_data_dir), [], [], [], [], 0
    seen_apply_warnings: set[str] = set()
    deleted_parent_dirs, updated_ino_state = set(), {}
    runs_desc = sorted(approved_runs, key=len, reverse=True)
    targets_by_run: dict[str, list[str]] = {rel: [] for rel in approved_runs}
    for raw_tgt in dict.fromkeys(approved_paths):
        matched = ''
        with contextlib.suppress(ValueError):
            rp = Path(raw_tgt).relative_to(real_wd).as_posix()
            matched = next((ar for ar in runs_desc if rp.startswith(ar + '/')), '')
        (targets_by_run[matched].append(raw_tgt) if matched else kept.append(_ld_kept_entry(raw_tgt, raw_tgt, ['rechecked:outside_approved_runs'])))

    initial_symlinks: tuple[list[tuple[str, Path]], list[str]] | None = None

    def _surface_live_warnings(ctx_cur: _LogitDumpContext) -> str:
        live_warns: list[str] = list(ctx_cur.evidence.get('job_warnings') or ())
        for rel in approved_runs:
            rstate = ctx_cur.run_local.get(rel) or {}
            for wh in _ld_dedup_warning_lines((
                *(rstate.get('note_warn_hints') or ()),
                *(ctx_cur.evidence.get('db_warn_hints_by_run') or {}).get(rel, ()),
            )):
                tagged = wh if rel in wh else f'[{rel}] {wh}'
                live_warns.append(tagged)
        for w in live_warns:
            if w in seen_apply_warnings:
                continue
            seen_apply_warnings.add(w)
            apply_warnings.append(w)
            try:
                write_host_audit({
                    'run_id': run_id, 'phase': 'logit_dumps', 'actor': actor, 'actor_source': actor_source,
                    'approved_by': approved_by, 'approval_item': approval_item, 'host': host,
                    'plan_sha256': plan_in_sha256, 'timestamp_utc': utc_stamp(),
                    'event': 'gc.apply_warning', 'warning': w,
                })
            except OSError as err:
                return f'failed writing durable logit_dump warning audit: {err}'
        return ''

    def _refresh_ctx() -> _LogitDumpContext:
        nonlocal initial_symlinks
        real.cache_clear()
        ctx_new = _build_logit_dump_context(
            work_data_dir=real_wd, root_dev=root_dev, db_path=db_path, approved_runs=approved_runs,
            repo_root=repo_root, coordinator_host=coordinator_host, cache_root=cache_root, now_dt=now_dt,
            coordinator_pins=coordinator_pins, docker_bin=docker_bin, require_docker=require_docker,
            extra_active_refs=extra_active_refs, collect_hints=False, collect_priority_warnings=True,
            approval_item_id=approval_item_id, ignore_job_ids=ignore_job_ids,
            ignore_ticket_seqs=ignore_ticket_seqs, ignore_dir_paths=deleted_parent_dirs,
            ignore_ino_ctimes=updated_ino_state, reuse_symlinks=initial_symlinks, fail_closed_unreadable_procs=True,
        )
        if initial_symlinks is None:
            initial_symlinks = (ctx_new.symlinks, [b for b in ctx_new.host_blocks if b.startswith('symlink_scan_incomplete:')])
        return ctx_new

    for approved_rel in approved_runs:
        if not (run_targets := targets_by_run.get(approved_rel) or []):
            continue
        try:
            ctx = _refresh_ctx()
        except (LivenessError, PinError, OSError, ValueError) as err:
            return removed, kept, errors, apply_warnings, reclaimed_alloc, f'mid_apply_refresh_failed: {err}'
        if warn_err := _surface_live_warnings(ctx):
            return removed, kept, errors, apply_warnings, reclaimed_alloc, warn_err

        run_root_dir = real_wd.joinpath(*_ld_run_root_parts(tuple(approved_rel.split('/'))))
        for idx, raw_tgt in enumerate(run_targets):
            if idx > 0 and time.monotonic() - ctx.refreshed_mono >= LOGIT_DUMP_APPLY_REFRESH_SECS:
                try:
                    ctx = _refresh_ctx()
                except (LivenessError, PinError, OSError, ValueError) as err:
                    return removed, kept, errors, apply_warnings, reclaimed_alloc, f'mid_apply_refresh_failed: {err}'
                if warn_err := _surface_live_warnings(ctx):
                    return removed, kept, errors, apply_warnings, reclaimed_alloc, warn_err
            tgt_path, fp = Path(raw_tgt), approved_file_fingerprints.get(raw_tgt)
            try:
                rel_to_wd = tgt_path.relative_to(real_wd)
            except ValueError:
                kept.append(_ld_kept_entry(raw_tgt, raw_tgt, ['rechecked:outside_work_data']))
                continue
            rel_parts, rel_str = rel_to_wd.parts, f'work/data/{rel_to_wd.as_posix()}'
            parent_fd, p_err = _open_dir_chain_nofollow(real_wd, rel_parts[:-1], root_dev)
            if parent_fd is None:
                kept.append(_ld_kept_entry(raw_tgt, rel_str, [f'rechecked:parent_dir_{p_err}']))
                continue
            try:
                child_name = rel_parts[-1]
                try:
                    cur_st = os.lstat(child_name, dir_fd=parent_fd)
                except FileNotFoundError:
                    kept.append(_ld_kept_entry(raw_tgt, rel_str, ['rechecked:vanished_before_apply']))
                    continue
                except OSError as err:
                    kept.append(_ld_kept_entry(raw_tgt, rel_str, [f'rechecked:lstat_error:{err.errno or type(err).__name__}']))
                    continue
                alloc_b = cur_st.st_blocks * 512 if cur_st.st_blocks > 0 else cur_st.st_size
                if fp is None:
                    kept.append(_ld_kept_entry(raw_tgt, rel_str, ['rechecked:missing_plan_fingerprint'], bytes_val=alloc_b))
                    continue
                ino_pair = (cur_st.st_dev, cur_st.st_ino)
                if keep_r := logit_dump_reasons_to_keep(tgt_path, cur_st, approved_rel=approved_rel, ctx=ctx, cutoff=cutoff, me_uid=me_uid, expected_fp=fp, ino_override=updated_ino_state.get(ino_pair)):
                    kept.append(_ld_kept_entry(raw_tgt, rel_str, [f'rechecked:{r}' for r in keep_r], bytes_val=alloc_b))
                    continue

                eff_b_if_removed = alloc_b if cur_st.st_nlink == 1 else 0
                base_audit = {
                    'run_id': run_id, 'phase': 'logit_dumps', 'actor': actor, 'actor_source': actor_source,
                    'approved_by': approved_by, 'approval_item': approval_item, 'host': host,
                    'kind': 'work_data_logit_dump', 'target': raw_tgt, 'rel': rel_str,
                    'approved_run': approved_rel, 'plan_sha256': plan_in_sha256,
                }
                try:
                    write_host_audit({
                        **base_audit, 'timestamp_utc': utc_stamp(), 'event': 'gc.delete_intent',
                        'inode': {'dev': cur_st.st_dev, 'ino': cur_st.st_ino}, 'size': cur_st.st_size,
                        'mtime_ns': cur_st.st_mtime_ns, 'ctime_ns': cur_st.st_ctime_ns,
                        'nlink': cur_st.st_nlink, 'bytes': eff_b_if_removed,
                    })
                except OSError as err:
                    return removed, kept, errors, apply_warnings, reclaimed_alloc, f'failed writing durable logit_dump intent audit: {err}'

                del_status, del_error = 'removed', ''
                with _reverify_logit_dump_before_unlink(
                    parent_fd, child_name, expected_st=cur_st, expected_dev=root_dev,
                    expected_uid=me_uid, expected_alloc_bytes=alloc_b, target_path=tgt_path,
                    stop_dir=run_root_dir, work_data_dir=real_wd, cache_root=cache_root,
                ) as (post_skip, vfd):
                    if post_skip is not None:
                        del_status = 'skipped_recheck'
                    else:
                        try:
                            os.unlink(child_name, dir_fd=parent_fd)
                            if cur_st.st_nlink > 1 and vfd is not None:
                                with contextlib.suppress(OSError):
                                    after_st = os.fstat(vfd)
                                    updated_ino_state[ino_pair] = (after_st.st_ctime_ns, after_st.st_nlink)
                        except OSError as err:
                            del_status, del_error = 'error', f'{raw_tgt}: {err}'

                eff_b = eff_b_if_removed if del_status == 'removed' else 0
                res_row = {**base_audit, 'timestamp_utc': utc_stamp(), 'event': 'gc.delete_result', 'bytes': eff_b, 'result': del_status}
                if post_skip is not None:
                    res_row['skip_reason'] = post_skip
                if del_error:
                    res_row['error'] = del_error
                try:
                    write_host_audit(res_row)
                except OSError as err:
                    return removed, kept, errors, apply_warnings, reclaimed_alloc, f'failed writing durable logit_dump result audit: {err}'

                if del_status == 'removed':
                    deleted_parent_dirs.add(tgt_path.parent)
                    reclaimed_alloc += eff_b
                    removed.append({'kind': 'work_data_logit_dump', 'cleanup_class': 'logit-dumps', 'target': raw_tgt, 'rel': rel_str, 'bytes': eff_b, 'approved_run': approved_rel, 'result': 'removed'})
                elif del_status == 'skipped_recheck':
                    kept.append(_ld_kept_entry(raw_tgt, rel_str, [post_skip], bytes_val=alloc_b))
                else:
                    errors.append(del_error)
            finally:
                os.close(parent_fd)

    return removed, kept, errors, apply_warnings, reclaimed_alloc, ''

def _candidate_driver_tokens(cand: FsCandidate, builds_dir: Path, wip_slots_map: dict[str, list[str]]) -> tuple[str, ...]:
    wip_inst = str(cand.meta.get('wip_instance') or '')
    slot_tokens = tuple(wip_slots_map.get(wip_inst, ())) if wip_inst else ()
    if cand.kind == 'cpu_gate':
        task_slug = cand.path.parent.parent.name if cand.path.parent.parent != builds_dir else ''
        return tuple(t for t in (task_slug,) if t and t != 'tmp')
    if cand.kind == 'wip_slot':
        slot_name = str(cand.meta.get('slot') or cand.path.name)
        return tuple(t for t in (slot_name, f'{wip_inst}:{slot_name}' if wip_inst else '') if t and t != 'tmp')
    if cand.kind == 'source_checkout':
        return tuple(t for t in (cand.path.name, str(cand.meta.get('sha12') or ''), str(cand.meta.get('head_sha') or '')) if t)
    if cand.kind == 'remote_unit':
        return tuple(dict.fromkeys(t for t in (cand.path.name, str(cand.meta.get('unit_base') or '')) if t))
    if cand.kind == 'work_data_build_cache':
        return tuple(dict.fromkeys(t for t in (cand.path.name, cand.path.parent.name) if t))
    return tuple(t for t in (cand.path.name, wip_inst, f'wip-{wip_inst}' if wip_inst else '', *slot_tokens) if t and t != 'tmp')


def run_host_agent(payload: dict) -> dict:
    """Execute read-only plan or fail-closed apply on the current host."""
    real.cache_clear()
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
    _default_older_h = (
        LOGIT_DUMP_DEFAULT_MIN_AGE_HOURS
        if str(payload.get('cleanup_class') or payload.get('class') or 'scraps') == 'logit-dumps'
        else 24.0
    )
    raw_older_hours = payload.get('older_than_hours', _default_older_h)
    try:
        older_hours, older_secs = _validate_positive_age(
            raw_older_hours, scale_to_secs=3600.0, name='older_than_hours', now=now,
        )
    except ValueError as error:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': str(error),
        }
    cutoff = now - older_secs
    raw_trash_age = payload.get('gc_trash_max_age_secs')
    if raw_trash_age is not None:
        try:
            if isinstance(raw_trash_age, bool):
                raise ValueError('gc_trash_max_age_secs must be finite')
            parsed_trash_age = float(raw_trash_age)
        except (TypeError, ValueError):
            return {
                'host': host,
                'role': role,
                'status': 'error',
                'exit_code': 2,
                'error': f'invalid gc_trash_max_age_secs: {raw_trash_age!r} (must be finite)',
            }
        if not math.isfinite(parsed_trash_age):
            return {
                'host': host,
                'role': role,
                'status': 'error',
                'exit_code': 2,
                'error': f'invalid gc_trash_max_age_secs: {raw_trash_age!r} (must be finite)',
            }
        gc_trash_max_age_secs = parsed_trash_age if parsed_trash_age > 0 else GC_TRASH_SWEEP_AGE_SECS
    else:
        gc_trash_max_age_secs = GC_TRASH_SWEEP_AGE_SECS
    trash_cutoff = now - gc_trash_max_age_secs
    if not math.isfinite(trash_cutoff):
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'invalid gc_trash_max_age_secs: {raw_trash_age!r} (cutoff overflows timestamp)',
        }
    keep_newest = int(payload.get('keep_newest_placements', 10))
    no_placement_prune = bool(payload.get('no_placement_prune', False))
    docker_bin = str(payload.get('docker_bin', 'docker'))
    nvidia_smi_bin = str(payload.get('nvidia_smi_bin', 'nvidia-smi'))
    require_docker = bool(payload.get('require_docker', True))
    actor = str(payload.get('actor') or 'unknown')
    actor_source = str(payload.get('actor_source') or '')
    run_id = str(payload.get('run_id') or f'gc-{int(now)}-{os.getpid()}')
    session_id = payload.get('session')
    if session_id is None:
        session_id = payload.get('session_id')
    if session_id is not None:
        session_id = str(session_id)
    work_gc_lock_path = payload.get('work_gc_lock_path')
    if work_gc_lock_path is not None:
        work_gc_lock_path = str(work_gc_lock_path)
    cleanup_class = str(payload.get('cleanup_class') or payload.get('class') or 'scraps')
    if cleanup_class not in CLEANUP_CLASSES:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'invalid cleanup_class: {cleanup_class!r} (expected scraps, build-caches, docker, logit-dumps, or all)',
        }
    include_scraps = cleanup_class in ('scraps', 'all')
    include_build_caches = cleanup_class in ('build-caches', 'all')
    include_docker = cleanup_class in ('docker', 'all')
    include_logit_dumps = cleanup_class == 'logit-dumps'
    no_kache = bool(payload.get('no_kache', False))
    build_cache_block_reasons = list(payload.get('build_cache_host_block_reasons') or [])
    wip_liveness_block_reasons = list(payload.get('wip_liveness_block_reasons') or [])
    raw_wip_liveness_blocks = payload.get('wip_liveness_blocks')
    if isinstance(raw_wip_liveness_blocks, list):
        wip_liveness_blocks: list[dict] = [dict(b) for b in raw_wip_liveness_blocks if isinstance(b, dict)]
    else:
        wip_liveness_blocks = [{'reason': str(r), 'item_id': None} for r in wip_liveness_block_reasons if r]
    raw_slot_item_ids = payload.get('wip_slot_item_ids') or {}
    wip_slot_item_ids: dict[str, list[int]] = {}
    if isinstance(raw_slot_item_ids, dict):
        for k, v in raw_slot_item_ids.items():
            if isinstance(v, (list, tuple)):
                ints = [int(x) for x in v if str(x).strip().isdigit()]
                if ints:
                    wip_slot_item_ids[str(k)] = ints
    active_item_ids: set[int] = {
        int(x) for x in (payload.get('active_item_ids') or []) if str(x).strip().isdigit()
    }
    remote_script_jobs = list(payload.get('remote_script_jobs') or [])
    raw_remote_allowed = list(payload.get('remote_script_allowed_roots') or [])
    explicit_kache_bin = payload.get('kache_bin')

    raw_cache_root = payload.get('cache_root')
    if raw_cache_root:
        cache_root = Path(raw_cache_root).expanduser()
    else:
        cache_root = Path.home() / REMOTE_CACHE_REL

    expected_cache_root = payload.get('expected_cache_root')
    if expected_cache_root and cache_root.exists():
        if real(cache_root) != real(Path(expected_cache_root).expanduser()):
            return {
                'host': host,
                'role': role,
                'status': 'error',
                'exit_code': 2,
                'cache_root': str(cache_root),
                'error': f'cache_root_mismatch_with_plan: {real(cache_root)} != {expected_cache_root}',
            }

    coordinator_pins = list(payload.get('coordinator_pins') or [])
    recent_wip_instances = set(payload.get('recent_wip_instances') or [])
    active_wip_instances = set(payload.get('active_wip_instances') or [])
    wip_slots_map = dict(payload.get('wip_slots_map') or {})
    superseded_wip_slots = list(payload.get('superseded_wip_slots') or [])
    raw_item_policy = payload.get('item_policy')
    item_policy: dict | None = dict(raw_item_policy) if isinstance(raw_item_policy, dict) else None
    raw_src_attr = payload.get('source_checkout_attribution')
    source_checkout_attribution: dict | None = dict(raw_src_attr) if isinstance(raw_src_attr, dict) else None
    active_refs = list(payload.get('active_refs') or [])
    active_sparkinfer_revs = {str(r).lower() for r in (payload.get('active_sparkinfer_revs') or []) if r}
    open_pr_commits = payload.get('open_pr_commits')  # dict[str, int] or None
    approved_container_ids = payload.get('approved_container_ids')  # list[str] or None
    approved_paths = payload.get('approved_paths')  # list[str] or None
    raw_approved_path_deps = payload.get('approved_path_deps') or {}
    approved_path_deps: dict[str, list[str]] = {}
    if isinstance(raw_approved_path_deps, dict):
        for k, v in raw_approved_path_deps.items():
            if isinstance(v, (list, tuple)):
                cids_dep = [str(x) for x in v if isinstance(x, str) and x]
                if cids_dep:
                    approved_path_deps[str(k)] = cids_dep
    approved_image_ids = payload.get('approved_image_ids')  # list[str] or None
    approved_docker_build_cache = payload.get('approved_docker_build_cache')  # bool or None
    raw_approved_image_deps = payload.get('approved_image_deps') or {}
    approved_image_deps: dict[str, list[str]] = {}
    if isinstance(raw_approved_image_deps, dict):
        for k, v in raw_approved_image_deps.items():
            if isinstance(v, (list, tuple)):
                cids_dep = [str(x) for x in v if isinstance(x, str) and x]
                if cids_dep:
                    approved_image_deps[_normalize_image_id(str(k))] = cids_dep
    raw_approved_image_refs = payload.get('approved_image_refs') or {}
    approved_image_refs: dict[str, tuple[frozenset[str], frozenset[str]]] = {}
    if isinstance(raw_approved_image_refs, dict):
        for k, v in raw_approved_image_refs.items():
            if isinstance(v, dict):
                p_tags = frozenset(
                    str(t) for t in (v.get('repo_tags') or ())
                    if isinstance(t, str) and t and t != '<none>:<none>'
                )
                p_digests = frozenset(
                    str(d) for d in (v.get('repo_digests') or ())
                    if isinstance(d, str) and d
                )
                approved_image_refs[_normalize_image_id(str(k))] = (p_tags, p_digests)
    current_dev_toolchain = str(payload.get('current_dev_toolchain') or '').strip()
    current_base_digests = [str(d) for d in (payload.get('current_base_digests') or []) if d]
    current_release_tag = str(payload.get('current_release_tag') or '').strip()
    is_remote = bool(payload.get('is_remote', False))
    raw_legacy_root = payload.get('legacy_cache_root')
    legacy_cache_root: Path | None = (
        Path(str(raw_legacy_root)).expanduser()
        if isinstance(raw_legacy_root, str) and raw_legacy_root.strip()
        else None
    )
    raw_tmp_root = payload.get('remote_tmp_root')
    remote_tmp_root: Path | None = (
        Path(str(raw_tmp_root)).expanduser()
        if isinstance(raw_tmp_root, str) and raw_tmp_root.strip()
        else None
    )
    raw_var_tmp_root = payload.get('remote_var_tmp_root')
    remote_var_tmp_root: Path | None = (
        Path(str(raw_var_tmp_root)).expanduser()
        if isinstance(raw_var_tmp_root, str) and raw_var_tmp_root.strip()
        else None
    )
    raw_wt_extra_roots = payload.get('remote_worktree_extra_roots') or ()
    remote_worktree_extra_roots: tuple[Path, ...] = tuple(
        Path(str(p)).expanduser()
        for p in raw_wt_extra_roots
        if isinstance(p, str) and p.strip()
    )
    raw_active_unit_bases = payload.get('active_job_unit_bases')
    active_job_unit_bases: set[str] | None = (
        {
            str(u).strip()
            for u in raw_active_unit_bases
            if isinstance(u, str) and str(u).strip()
        }
        if isinstance(raw_active_unit_bases, (list, tuple))
        else None
    )
    raw_closed_wt_names = payload.get('closed_worktree_names')
    closed_worktree_names: set[str] | None = (
        {
            str(n).strip()
            for n in raw_closed_wt_names
            if isinstance(n, str) and str(n).strip()
        }
        if isinstance(raw_closed_wt_names, (list, tuple))
        else None
    )
    raw_approved_image_tags = payload.get('approved_image_tags')
    approved_image_tags: dict[str, str] | None = None
    if isinstance(raw_approved_image_tags, dict):
        approved_image_tags = {
            str(tag): _normalize_image_id(str(iid))
            for tag, iid in raw_approved_image_tags.items()
            if isinstance(tag, str) and tag and isinstance(iid, str) and iid
        }
    elif isinstance(raw_approved_image_tags, list):
        approved_image_tags = {}
        for item in raw_approved_image_tags:
            if isinstance(item, dict) and item.get('tag') and item.get('image_id'):
                approved_image_tags[str(item['tag'])] = _normalize_image_id(str(item['image_id']))
    raw_live_pids = payload.get('live_pids')
    live_pids: set[int] | None = (
        {int(x) for x in raw_live_pids if isinstance(x, int) and not isinstance(x, bool)}
        if isinstance(raw_live_pids, list)
        else None
    )
    if 'controller_wip_sh_active' in payload:
        controller_wip_sh_active = bool(payload.get('controller_wip_sh_active'))
    else:
        controller_wip_sh_active = (not is_remote) and bool(_active_local_wip_sh_pids())
    fleet_wip_slots_prune_allowed = bool(payload.get('fleet_wip_slots_prune_allowed', False))
    fleet_present_wip_instances: set[str] = {
        str(x) for x in (payload.get('fleet_present_wip_instances') or ())
        if isinstance(x, str) and x
    }
    raw_approved_inodes = payload.get('approved_inodes') or {}
    approved_inodes: dict[str, tuple[int, int]] = {}
    for k, v in raw_approved_inodes.items():
        if isinstance(v, (list, tuple)) and len(v) == 2:
            approved_inodes[str(k)] = (int(v[0]), int(v[1]))

    agent_extra_roots_list: list[Path] = []
    if cache_root.exists() and not cache_root.is_symlink() and cache_root.is_dir():
        rr_init = real(cache_root)
        ps_state_init: Path | None = (
            real(rr_init.parent)
            if (rr_init.name == 'caches' and rr_init.parent.name == 'peerswarm.state' and _is_real_dir(rr_init.parent))
            else None
        )
        if is_remote and ps_state_init is not None:
            agent_extra_roots_list.append(ps_state_init)
        elif ps_state_init is not None:
            wd_init = ps_state_init / 'work' / 'data'
            if _is_real_dir(wd_init):
                agent_extra_roots_list.append(real(wd_init))
        if legacy_cache_root is not None and _is_real_dir(legacy_cache_root):
            rlr_init = real(legacy_cache_root)
            if rlr_init != rr_init and not related(rlr_init, rr_init):
                agent_extra_roots_list.append(rlr_init)
        rtr_init: Path | None = None
        if is_remote and remote_tmp_root is not None and _is_real_dir(remote_tmp_root):
            rtr_cand = real(remote_tmp_root)
            if rtr_cand != rr_init and not related(rtr_cand, rr_init):
                rtr_init = rtr_cand
                agent_extra_roots_list.append(rtr_init)
        rvtr_init: Path | None = None
        if is_remote and remote_var_tmp_root is not None and _is_real_dir(remote_var_tmp_root):
            rvtr_cand = real(remote_var_tmp_root)
            if rvtr_cand != rr_init and not related(rvtr_cand, rr_init) and rvtr_cand != rtr_init:
                rvtr_init = rvtr_cand
                agent_extra_roots_list.append(rvtr_init)
        if is_remote and remote_worktree_extra_roots:
            agent_extra_roots_list.extend(_resolve_remote_worktree_extra_roots(
                remote_worktree_extra_roots,
                real_root=rr_init,
                state_root=ps_state_init,
                real_tmp_root=rtr_init,
                real_var_tmp_root=rvtr_init,
            ))
    agent_extra_roots: tuple[Path, ...] = tuple(dict.fromkeys(agent_extra_roots_list))
    open_item_ids: set[int] = {
        int(x) for x in ((item_policy or {}).get('open_item_ids') or ())
        if str(x).strip().isdigit()
    }
    closed_item_ids: set[int] = {
        int(x) for x in ((item_policy or {}).get('closed_item_ids') or ())
        if str(x).strip().isdigit()
    }

    # 1. Load & strictly validate host evidence-pins.json + coordinator pins.
    present_build_caches = _discover_present_build_caches(cache_root)
    applicable_classes = ['scraps', 'build-caches'] if present_build_caches else ['scraps']
    try:
        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
    except (PinError, OSError) as error:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'cache_root': str(cache_root),
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'error': f'invalid evidence pin manifest: {error}',
        }

    # 2. Inspect Docker containers ONCE per batch (I1, I6: fail closed when docker missing/broken).
    docker_present, containers, docker_err = _inspect_containers(
        docker_bin=docker_bin, require_docker=require_docker,
    )
    if containers is None:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'cache_root': str(cache_root),
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'error': f'docker_unavailable: {docker_err}',
        }

    # 3. Scan /proc (paths + unknown partial procs + local live drivers), /proc/locks, and GPU PIDs ONCE (I1, I4, N2).
    if _process_paths is _DEFAULT_PROCESS_PATHS:
        if agent_extra_roots:
            busy_paths, partial_procs, unknown_partial_procs = _scan_processes_detailed(
                cache_root, ignore_self_pid=True, extra_roots=agent_extra_roots,
            )
        else:
            busy_paths, partial_procs, unknown_partial_procs = _scan_processes_detailed(
                cache_root, ignore_self_pid=True,
            )
    else:
        busy_paths, partial_procs = _process_paths(cache_root, ignore_self_pid=True)
        unknown_partial_procs = []
    local_driver_refs = scan_live_driver_refs()

    # 3b. [B1] Scan remote-only active job scripts locally where they live on this host.
    remote_script_refs: list[dict] = []
    remote_script_scan_failures: list[dict] = []
    if remote_script_jobs:
        remote_roots_list: list[Path] = []
        for raw_r in raw_remote_allowed:
            if raw_r:
                rp = Path(os.path.normpath(str(raw_r)))
                if rp not in remote_roots_list:
                    remote_roots_list.append(rp)
        for local_cand in (
            cache_root,
            cache_root.parent if cache_root.name == 'caches' else None,
        ):
            if local_cand is not None:
                lp = Path(os.path.normpath(str(local_cand)))
                if lp not in remote_roots_list:
                    remote_roots_list.append(lp)
        remote_roots_tuple = tuple(remote_roots_list)
        remote_tracked_cache: dict[Path, frozenset[str] | None] = {}
        seen_remote_fail: set[tuple[str, str, str]] = set()
        for rjob in remote_script_jobs:
            if not isinstance(rjob, dict):
                continue
            r_cmd = str(rjob.get('command') or '')
            r_wd = str(rjob.get('workdir') or '')
            r_src = str(rjob.get('source') or 'active_job')
            r_jid = rjob.get('job_id')
            r_jname = str(rjob.get('job_name') or '')
            r_item_raw = rjob.get('item_id')
            r_item_id = int(r_item_raw) if (r_item_raw is not None and str(r_item_raw).strip().isdigit()) else None
            r_tseq = rjob.get('ticket_seq')
            r_toks, r_paths, r_fails = _extract_wip_tokens_and_paths_from_job(
                r_cmd,
                r_wd,
                remote_roots_tuple,
                allow_agent_scratch=True,
                tracked_files_cache=remote_tracked_cache,
            )
            if r_toks or r_paths:
                remote_script_refs.append({
                    'label': f'remote_active_job:{r_src}({r_jname})',
                    'paths': r_paths,
                    'tokens': r_toks,
                    'text': r_cmd,
                })
            if r_fails:
                enriched_fails: list[dict] = []
                for rf in r_fails:
                    s_val = str(rf.get('script') or '')
                    r_val = str(rf.get('reason') or 'scan_failed')
                    d_key = (r_src, s_val, r_val)
                    if d_key in seen_remote_fail:
                        continue
                    seen_remote_fail.add(d_key)
                    r_scope_raw = rjob.get('scope_hosts')
                    r_scope_hosts = (
                        sorted({str(h) for h in r_scope_raw if h})
                        if isinstance(r_scope_raw, (list, tuple)) and r_scope_raw
                        else [host]
                    )
                    rec = {
                        'source': r_src,
                        'job_id': r_jid,
                        'job_name': r_jname,
                        'item_id': r_item_id,
                        'host': host,
                        'scope_hosts': r_scope_hosts,
                        'ticket_seq': r_tseq,
                        'script': s_val,
                        'reason': r_val,
                        'detail': str(rf.get('detail') or ''),
                    }
                    remote_script_scan_failures.append(rec)
                    enriched_fails.append(rec)
                if enriched_fails:
                    existing_keys = {
                        (str(b.get('reason') or ''), b.get('item_id'))
                        for b in wip_liveness_blocks
                    }
                    for blk in _wip_liveness_block_entries(enriched_fails):
                        bkey = (str(blk.get('reason') or ''), blk.get('item_id'))
                        if bkey not in existing_keys:
                            existing_keys.add(bkey)
                            wip_liveness_blocks.append(blk)
                            if blk['reason'] not in wip_liveness_block_reasons:
                                wip_liveness_block_reasons.append(blk['reason'])

    held_inodes = held_lock_inodes()
    host_builds_dir = (real(cache_root) / 'builds') if cache_root.exists() else (cache_root / 'builds')
    wip_cards_lock_refs, wip_cards_lock_err = _scan_active_wip_cards_locks(host_builds_dir, held_inodes)
    combined_active_refs = active_refs + remote_script_refs + local_driver_refs + wip_cards_lock_refs
    clone_refs = _collect_clone_base_refs(host_builds_dir)
    sup_slot_eval, sup_inst_eval = _evaluate_host_superseded_state(
        host_builds_dir,
        superseded_wip_slots,
        wip_slots_map,
        clone_refs,
        extra_block_reason=wip_cards_lock_err,
        now=now,
    )
    has_running_wip = any(c.is_wip and c.running for c in containers)
    gpu_pids = _gpu_compute_pids(nvidia_smi_bin=nvidia_smi_bin) if has_running_wip else set()

    # N2: In apply mode, fail closed immediately if unknown same-uid processes cannot be inspected.
    if mode == 'apply' and unknown_partial_procs:
        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:6])
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'cache_root': str(cache_root),
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'partial_procs': partial_procs,
            'unreadable_user_procs': unknown_partial_procs,
            'error': f'unreadable_user_processes_fail_closed: {sample}',
        }

    # 4. Classify Docker containers.
    protected_serving: list[dict] = []
    surviving_containers: list[ContainerInfo] = []
    surviving_mounts: list[tuple[Path, str, bool]] = []
    surviving_wip_instances: dict[str, list[str]] = {}
    reclaimable_wip_mounts: dict[Path, list[str]] = {}
    reclaimable_container_instances: dict[str, list[tuple[str, str]]] = {}
    reclaimable_container_mounts: dict[Path, list[tuple[str, str, bool]]] = {}
    reclaimable_container_infos: list[ContainerInfo] = []
    reclaimable_container_mounts_by_id: dict[str, list[Path]] = {}
    reclaimable_container_active_by_id: dict[str, bool] = {}
    reclaimable_containers: list[dict] = []
    reclaimable_idle_pids: set[int] = set()
    kept_containers: list[dict] = []
    scan_cache: dict[Path, tuple[float, int, set[int], str]] = {}

    for c in containers:
        c_active = _container_is_active(c)
        if not include_scraps or (not c.is_wip and not c.is_golden):
            surviving_containers.append(c)
            if c.is_wip and c.wip_instance:
                surviving_wip_instances.setdefault(c.wip_instance, []).append(c.name)
            for src, _dst in c.mounts:
                surviving_mounts.append((src, c.name, c_active))
            if c.is_serving:
                protected_serving.append({
                    'id': c.container_id[:12],
                    'name': c.name,
                    'status': c.status,
                    'running': c.running,
                    'reason': 'live_serving_container',
                })
            continue

        if c.is_golden and not c.is_wip:
            g_reasons = _evaluate_golden_container(
                c,
                now=now,
                older_hours=older_hours,
                pins=pins,
                active_refs=combined_active_refs,
                cache_root=cache_root,
                unknown_partial_procs=unknown_partial_procs,
                wip_liveness_block_reasons=wip_liveness_block_reasons,
                wip_liveness_blocks=wip_liveness_blocks,
                open_item_ids=open_item_ids,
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
                'wip_role': 'golden',
                'wip_instance': '',
                'wip_mount': None,
                'age_hours': age_hours,
                'bytes': 0,
                'meta': {'container_family': 'golden', 'golden_slug': c.golden_slug},
            }
            if g_reasons:
                entry['reasons'] = g_reasons
                kept_containers.append(entry)
                surviving_containers.append(c)
                for src, _dst in c.mounts:
                    surviving_mounts.append((src, c.name, c_active))
            else:
                entry['reason'] = 'exited_golden_container_idle'
                reclaimable_containers.append(entry)
                reclaimable_container_infos.append(c)
                c_mount_srcs_g: list[Path] = []
                for src, _dst in c.mounts:
                    if src not in c_mount_srcs_g:
                        reclaimable_container_mounts.setdefault(src, []).append((c.container_id, c.name, c_active))
                        c_mount_srcs_g.append(src)
                for ref in _extract_container_broad_mount_refs([c], cache_root, extra_roots=agent_extra_roots):
                    for ref_path in ref.get('paths', ()):
                        rp = Path(ref_path)
                        if rp not in c_mount_srcs_g:
                            reclaimable_container_mounts.setdefault(rp, []).append((c.container_id, c.name, c_active))
                            c_mount_srcs_g.append(rp)
                reclaimable_container_mounts_by_id[c.container_id] = c_mount_srcs_g
                reclaimable_container_active_by_id[c.container_id] = c_active
            continue

        c_sup_info = sup_inst_eval.get(c.wip_instance) if c.wip_instance else None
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
            active_refs=combined_active_refs,
            cache_root=cache_root,
            docker_bin=docker_bin,
            scan_cache=scan_cache if mode == 'plan' else None,
            unknown_partial_procs=unknown_partial_procs,
            wip_liveness_block_reasons=wip_liveness_block_reasons,
            wip_liveness_blocks=wip_liveness_blocks,
            wip_slot_item_ids=wip_slot_item_ids,
            active_item_ids=active_item_ids,
            superseded_inst_info=c_sup_info,
            now=now,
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
            surviving_containers.append(c)
            if c.wip_instance:
                surviving_wip_instances.setdefault(c.wip_instance, []).append(c.name)
            for src, _dst in c.mounts:
                surviving_mounts.append((src, c.name, c_active))
        else:
            base_c_reason = 'verified_idle_sleep_wip_container' if c.running else 'exited_wip_container_idle'
            if c_sup_info and c_sup_info.get('eligible'):
                entry['reason'] = f'{c_sup_info["reason"]} ({base_c_reason})'
                entry['early_reclaim'] = True
                entry['item_closed'] = bool(c_sup_info.get('item_closed'))
            else:
                entry['reason'] = base_c_reason
            reclaimable_containers.append(entry)
            reclaimable_container_infos.append(c)
            reclaimable_idle_pids.update(c_idle_pids)
            if c.wip_instance:
                reclaimable_container_instances.setdefault(c.wip_instance, []).append((c.container_id, c.name))
            c_mount_srcs: list[Path] = []
            if c.wip_mount is not None:
                reclaimable_wip_mounts.setdefault(c.wip_mount, []).append(c.name)
                reclaimable_container_mounts.setdefault(c.wip_mount, []).append((c.container_id, c.name, c_active))
                c_mount_srcs.append(c.wip_mount)
            for src, _dst in c.mounts:
                if src not in c_mount_srcs:
                    reclaimable_container_mounts.setdefault(src, []).append((c.container_id, c.name, c_active))
                    c_mount_srcs.append(src)
            for ref in _extract_container_broad_mount_refs([c], cache_root, extra_roots=agent_extra_roots):
                for ref_path in ref.get('paths', ()):
                    rp = Path(ref_path)
                    if rp not in c_mount_srcs:
                        reclaimable_container_mounts.setdefault(rp, []).append((c.container_id, c.name, c_active))
                        c_mount_srcs.append(rp)
            reclaimable_container_mounts_by_id[c.container_id] = c_mount_srcs
            reclaimable_container_active_by_id[c.container_id] = c_active

    # -------------------- PLAN MODE (STRICTLY READ-ONLY) --------------------
    if mode == 'plan':
        if include_logit_dumps:
            if is_remote:
                return {
                    'host': host, 'role': role, 'status': 'skipped', 'skip_reason': 'logit_dumps_local_coordinator_only',
                    'exit_code': 0, 'cleanup_class': cleanup_class, 'applicable_classes': applicable_classes,
                    'present_build_caches': present_build_caches, 'detail': f'remote host {host} is not scanned for --class logit-dumps',
                    'cache_root': str(real(cache_root)) if cache_root.exists() else str(cache_root),
                    'candidates': [], 'kept': [], 'removed': [], 'errors': [], 'totals': _ld_totals(),
                }
            try:
                if older_hours < LOGIT_DUMP_MIN_OLDER_THAN_HOURS:
                    raise ValueError(f'--class logit-dumps requires older_than_hours >= {LOGIT_DUMP_MIN_OLDER_THAN_HOURS:g}h (got {older_hours:g}h)')
                approved_logit_runs = normalize_approved_logit_runs(payload.get('approved_logit_runs'))
                approved_by, approval_item, approval_item_id = normalize_approval_provenance(payload.get('approved_by'), payload.get('approval_item'))
                wd_dir = _resolve_work_data_dir_for_logit_dumps(cache_root, payload)
                if wd_dir is None:
                    raise LivenessError('work_data_dir_not_found_for_logit_dumps')
                raw_db = payload.get('peerswarm_db_path')
                if not isinstance(raw_db, str) or not raw_db.strip():
                    raise LivenessError('peerswarm_db_path_required_for_logit_dumps')
                repo_root_p = Path(r).expanduser() if isinstance(r := payload.get('repo_root'), str) and r.strip() else None
                ld_ctx = _build_logit_dump_context(
                    work_data_dir=wd_dir, root_dev=os.stat(wd_dir).st_dev, db_path=Path(raw_db).expanduser(),
                    approved_runs=approved_logit_runs, repo_root=repo_root_p,
                    coordinator_host=str(payload.get('coordinator_host') or host), cache_root=cache_root,
                    now_dt=now_dt, coordinator_pins=coordinator_pins, docker_bin=docker_bin,
                    require_docker=require_docker, extra_active_refs=active_refs,
                    collect_hints=True, approval_item_id=approval_item_id,
                    ignore_job_ids={int(x) for x in (payload.get('ignore_job_ids') or ()) if str(x).strip().isdigit()},
                    ignore_ticket_seqs={int(x) for x in (payload.get('ignore_ticket_seqs') or ()) if str(x).strip().isdigit()},
                )
                ld_cands, ld_kept, ld_recl_b, ld_kept_b, ld_warns, ld_hints, ld_non_dump = _plan_work_data_logit_dumps(
                    approved_runs=approved_logit_runs, ctx=ld_ctx, now=now, cutoff=cutoff, me_uid=os.getuid(),
                )
            except (LivenessError, PinError, OSError, ValueError) as error:
                return {'host': host, 'role': role, 'status': 'error', 'exit_code': 2, 'cleanup_class': cleanup_class, 'cache_root': str(cache_root), 'error': f'logit_dumps_plan_error: {error}'}
            return {
                'host': host, 'role': role, 'status': 'ok', 'exit_code': 0, 'cleanup_class': cleanup_class,
                'applicable_classes': applicable_classes, 'present_build_caches': present_build_caches,
                'present_wip_instances': [], 'kache_status': 'skipped_for_logit_dumps',
                'cache_root': str(real(cache_root)) if cache_root.exists() else str(cache_root),
                'docker_present': docker_present, 'partial_procs': partial_procs,
                'unreadable_user_procs': unknown_partial_procs, 'placement_current_targets': {}, 'frozen_usage': '',
                'protected_serving_containers': protected_serving, 'approved_by': approved_by, 'approval_item': approval_item,
                'plan_hints': ld_hints, 'non_dump_file_counts': ld_non_dump, 'warnings': ld_warns,
                'remote_script_scan_failures': [], 'candidates': ld_cands, 'kept': _attach_reason_keys(ld_kept),
                'removed': [], 'errors': [], 'totals': _ld_totals(reclaimable_paths=len(ld_cands), reclaimable_bytes=ld_recl_b, kept_paths=len(ld_kept), kept_bytes=ld_kept_b),
            }

        plan_container_refs = _extract_container_broad_mount_refs(
            surviving_containers, cache_root, extra_roots=agent_extra_roots,
        )
        plan_active_refs = combined_active_refs + plan_container_refs
        measure_deadline = time.monotonic() + KEPT_MEASURE_BUDGET_SECS
        fs_reclaimable: list[FsCandidate] = []
        fs_kept: list[FsCandidate] = []
        placement_current: dict[str, dict] = {}
        warnings: list[str] = []
        if include_scraps:
            try:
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
                    surviving_wip_instances=surviving_wip_instances,
                    reclaimable_container_instances=reclaimable_container_instances,
                    reclaimable_container_mounts=reclaimable_container_mounts,
                    busy_paths=busy_paths,
                    ignore_busy_pids=reclaimable_idle_pids,
                    held_inodes=held_inodes,
                    recent_wip_instances=recent_wip_instances,
                    active_wip_instances=active_wip_instances,
                    wip_slots_map=wip_slots_map,
                    active_refs=plan_active_refs,
                    active_sparkinfer_revs=active_sparkinfer_revs,
                    scan_cache=scan_cache,
                    unknown_partial_procs=unknown_partial_procs,
                    wip_liveness_block_reasons=wip_liveness_block_reasons,
                    wip_liveness_blocks=wip_liveness_blocks,
                    wip_slot_item_ids=wip_slot_item_ids,
                    active_item_ids=active_item_ids,
                    superseded_slot_eval=sup_slot_eval,
                    superseded_inst_eval=sup_inst_eval,
                    clone_refs=clone_refs,
                    item_policy=item_policy,
                    source_checkout_attribution=source_checkout_attribution,
                    is_remote=is_remote,
                    role=role,
                    legacy_cache_root=legacy_cache_root,
                    remote_tmp_root=remote_tmp_root,
                    remote_var_tmp_root=remote_var_tmp_root,
                    remote_worktree_extra_roots=remote_worktree_extra_roots,
                    active_job_unit_bases=active_job_unit_bases,
                    closed_worktree_names=closed_worktree_names,
                    older_hours=older_hours,
                    surviving_container_instances=set(surviving_wip_instances.keys()),
                    superseded_wip_slots=superseded_wip_slots,
                    wip_cards_lock_err=wip_cards_lock_err,
                    fleet_wip_slots_prune_allowed=fleet_wip_slots_prune_allowed,
                    fleet_present_wip_instances=fleet_present_wip_instances,
                    measure_kept=True,
                    measure_deadline=measure_deadline,
                )
            except LivenessError as error:
                return {
                    'host': host,
                    'role': role,
                    'status': 'error',
                    'exit_code': 2,
                    'cache_root': str(cache_root),
                    'applicable_classes': applicable_classes,
                    'present_build_caches': present_build_caches,
                    'error': f'liveness_metadata_error: {error}',
                }

        bc_reclaimable: list[dict] = []
        bc_kept: list[dict] = []
        kache_status = 'present' if any(c.startswith('kache/') for c in present_build_caches) else 'no_kache_store'
        if include_build_caches:
            bc_reclaimable, bc_kept, bc_warnings, kache_status = _plan_host_build_caches(
                cache_root,
                now_dt=now_dt,
                now=now,
                cutoff=cutoff,
                older_hours=older_hours,
                pins=pins,
                surviving_mounts=surviving_mounts,
                busy_paths=busy_paths,
                ignore_busy_pids=reclaimable_idle_pids,
                held_inodes=held_inodes,
                active_refs=plan_active_refs,
                build_cache_block_reasons=build_cache_block_reasons,
                unknown_partial_procs=unknown_partial_procs,
                explicit_kache_bin=explicit_kache_bin,
                scraps_pending_delete=bool(fs_reclaimable),
                no_kache=no_kache,
                measure_kept=True,
                measure_deadline=measure_deadline,
            )
            warnings.extend(bc_warnings)

        docker_reclaimable: list[dict] = []
        docker_kept: list[dict] = []
        if include_docker and docker_present:
            dk_images, dk_img_err = _inspect_docker_images(
                docker_bin=docker_bin, require_docker=require_docker,
            )
            if dk_images is None:
                return {
                    'host': host,
                    'role': role,
                    'status': 'error',
                    'exit_code': 2,
                    'cache_root': str(cache_root),
                    'applicable_classes': applicable_classes,
                    'present_build_caches': present_build_caches,
                    'error': f'docker_images_unavailable: {dk_img_err}',
                }
            unique_by_id, bc_df = _inspect_docker_df(docker_bin=docker_bin)
            docker_reclaimable, docker_kept, dk_warnings = _plan_host_docker_gc(
                now=now,
                older_hours=older_hours,
                containers=containers,
                surviving_containers=surviving_containers,
                reclaimable_container_infos=reclaimable_container_infos,
                images=dk_images,
                unique_size_by_id=unique_by_id,
                build_cache_df=bc_df,
                active_refs=plan_active_refs,
                pins=pins,
                build_cache_block_reasons=build_cache_block_reasons,
                unknown_partial_procs=unknown_partial_procs,
                current_dev_toolchain=current_dev_toolchain,
                current_base_digests=current_base_digests,
                current_release_tag=current_release_tag,
                wip_liveness_block_reasons=wip_liveness_block_reasons,
                wip_liveness_blocks=wip_liveness_blocks,
                live_pids=live_pids,
                controller_wip_sh_active=controller_wip_sh_active,
                fail_closed_live_pids=is_remote,
                open_item_ids=open_item_ids,
            )
            warnings.extend(dk_warnings)

        trash_reclaimable: list[dict] = []
        trash_kept: list[dict] = []
        if include_scraps or include_build_caches:
            trash_reclaimable, trash_kept = _plan_orphaned_gc_trash(
                cache_root,
                now=now,
                trash_cutoff=trash_cutoff,
                cleanup_class=cleanup_class,
                surviving_mounts=surviving_mounts,
                busy_paths=busy_paths,
                ignore_busy_pids=reclaimable_idle_pids,
                held_inodes=held_inodes,
                unknown_partial_procs=unknown_partial_procs,
                active_refs=plan_container_refs,
            )

        candidates_out = list(reclaimable_containers)
        for c in fs_reclaimable:
            item = {
                'kind': c.kind,
                'cleanup_class': 'scraps',
                'target': str(c.path),
                'rel': c.rel,
                'bytes': c.allocated,
                'age_hours': round(max(0.0, (now - c.newest) / 3600.0), 2) if c.newest > 0 else 0.0,
                'reason': c.reason,
                'meta': c.meta,
            }
            if c.inode_id is not None:
                item['inode'] = {'dev': c.inode_id[0], 'ino': c.inode_id[1]}
            candidates_out.append(item)
        nest_plan, _ = _nest_wip_plan(cache_root, {
            c.path: c.inode_id for c in fs_reclaimable if c.kind in ('wip_slot', 'wip_root') and c.inode_id
        }, warnings)
        candidates_out.extend(nest_plan)
        candidates_out.extend(bc_reclaimable)
        candidates_out.extend(docker_reclaimable)
        candidates_out.extend(trash_reclaimable)

        kept_out = list(kept_containers)
        for c in fs_kept:
            kept_out.append({
                'kind': c.kind,
                'cleanup_class': 'scraps',
                'target': str(c.path),
                'rel': c.rel,
                'bytes': c.allocated,
                'age_hours': round(max(0.0, (now - c.newest) / 3600.0), 2) if c.newest > 0 else 0.0,
                'reasons': c.reasons,
                'meta': c.meta,
            })
        kept_out.extend(bc_kept)
        kept_out.extend(docker_kept)
        kept_out.extend(trash_kept)

        if include_scraps:
            warnings.extend(_stale_wip_container_warnings(kept_containers, cache_root))
        reclaimable_docker_images = sum(1 for d in docker_reclaimable if d.get('kind') == 'docker_image')
        reclaimable_docker_bytes = sum(int(d.get('bytes', 0)) for d in docker_reclaimable)
        reclaimable_bytes = (
            sum(c.allocated for c in fs_reclaimable)
            + sum(c['bytes'] for c in nest_plan)
            + sum(int(b.get('bytes', 0)) for b in bc_reclaimable)
            + reclaimable_docker_bytes
            + sum(int(t.get('bytes', 0)) for t in trash_reclaimable)
        )
        return {
            'host': host,
            'role': role,
            'status': 'ok',
            'exit_code': 0,
            'cleanup_class': cleanup_class,
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'present_wip_instances': _collect_present_wip_instances(
                cache_root, containers, legacy_cache_root=legacy_cache_root,
            ),
            'kache_status': kache_status,
            'cache_root': str(real(cache_root)) if cache_root.exists() else str(cache_root),
            'docker_present': docker_present,
            'partial_procs': partial_procs,
            'unreadable_user_procs': unknown_partial_procs,
            'placement_current_targets': placement_current,
            'frozen_usage': _frozen_usage(cache_root, warnings.append),
            'protected_serving_containers': protected_serving,
            'warnings': warnings,
            'remote_script_scan_failures': remote_script_scan_failures,
            'candidates': candidates_out,
            'kept': _attach_reason_keys(kept_out),
            'removed': [],
            'errors': [],
            'totals': {
                'reclaimable_containers': len(reclaimable_containers),
                'reclaimable_paths': len(fs_reclaimable) + len(bc_reclaimable) + len(trash_reclaimable) + len(nest_plan),
                'reclaimable_build_caches': len(bc_reclaimable),
                'reclaimable_docker_images': reclaimable_docker_images,
                'reclaimable_docker_bytes': reclaimable_docker_bytes,
                'reclaimable_bytes': reclaimable_bytes,
                'kept_containers': len(kept_containers),
                'kept_paths': len(fs_kept) + len(bc_kept) + len(trash_kept),
                'kept_docker_images': sum(1 for d in docker_kept if d.get('kind') == 'docker_image'),
                'kept_bytes': sum(int(k.get('bytes', 0)) for k in kept_out),
                'removed_containers': 0,
                'removed_paths': 0,
                'removed_build_caches': 0,
                'removed_docker_images': 0,
                'reclaimed_docker_bytes': 0,
                'reclaimed_bytes_allocated': 0,
                'reclaimed_bytes_df': 0,
            },
        }

    # -------------------- APPLY MODE (TWO-PHASE FAIL-CLOSED WITH FSYNCED AUDIT) --------------------
    lock_file = None
    work_lock_file = None

    def _lock_busy_report(skip_reason: str, detail: str) -> dict:
        return {
            'host': host,
            'role': role,
            'status': 'lock_busy',
            'skip_reason': skip_reason,
            'exit_code': 0,
            'cleanup_class': cleanup_class,
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'kache_status': 'present' if any(c.startswith('kache/') for c in present_build_caches) else 'no_kache_store',
            'cache_root': str(cache_root),
            'error': detail,
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [],
            'totals': {
                'reclaimable_containers': 0,
                'reclaimable_paths': 0,
                'reclaimable_build_caches': 0,
                'reclaimable_docker_images': 0,
                'reclaimable_docker_bytes': 0,
                'reclaimable_bytes': 0,
                'kept_containers': 0,
                'kept_paths': 0,
                'kept_docker_images': 0,
                'kept_bytes': 0,
                'removed_containers': 0,
                'removed_paths': 0,
                'removed_build_caches': 0,
                'removed_docker_images': 0,
                'reclaimed_docker_bytes': 0,
                'reclaimed_bytes_allocated': 0,
                'reclaimed_bytes_df': 0,
            },
        }

    if cache_root.is_dir():
        try:
            lock_file = open(cache_root / 'cache-gc.lock', 'a', encoding='utf-8')
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if lock_file is not None:
                lock_file.close()
            return _lock_busy_report('cache_gc_lock_held', 'another cache-gc is running on this host')
        except OSError as error:
            if lock_file is not None:
                lock_file.close()
            return {
                'host': host,
                'role': role,
                'status': 'error',
                'exit_code': 2,
                'cleanup_class': cleanup_class,
                'applicable_classes': applicable_classes,
                'present_build_caches': present_build_caches,
                'cache_root': str(cache_root),
                'error': f'cannot lock cache-gc.lock: {error}',
            }

    # Catch #7: On local raptor, also acquire non-blocking work/gc.lock alongside caches/cache-gc.lock
    # so cache-gc --apply never races with `peerswarm gc --apply` or `worktree remove`!
    if work_gc_lock_path:
        wlp = Path(work_gc_lock_path)
        if wlp.parent.is_dir():
            try:
                work_lock_file = open(wlp, 'a', encoding='utf-8')
                fcntl.flock(work_lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if work_lock_file is not None:
                    work_lock_file.close()
                if lock_file is not None:
                    lock_file.close()
                return _lock_busy_report(
                    'peerswarm_gc_lock_held',
                    f'another peerswarm gc --apply or worktree remove holds {wlp}',
                )
            except OSError as error:
                if work_lock_file is not None:
                    work_lock_file.close()
                if lock_file is not None:
                    lock_file.close()
                return {
                    'host': host,
                    'role': role,
                    'status': 'error',
                    'exit_code': 2,
                    'cleanup_class': cleanup_class,
                    'applicable_classes': applicable_classes,
                    'present_build_caches': present_build_caches,
                    'cache_root': str(cache_root),
                    'error': f'cannot lock {wlp}: {error}',
                }

    removed: list[dict] = []
    errors: list[str] = []
    kept_out: list[dict] = list(kept_containers)
    host_audit_rows: list[dict] = []
    removed_containers = 0
    removed_paths = 0
    removed_build_caches = 0
    removed_docker_images = 0
    reclaimed_docker_bytes = 0
    reclaimed_alloc = 0
    free_before = _free_bytes_safe(cache_root) if cache_root.is_dir() else 0

    def _audit_path_ready() -> Path:
        if not cache_root.exists():
            cache_root.mkdir(parents=True, exist_ok=True)
        return cache_root / AUDIT_LOG_FILE

    def _write_host_audit(row: dict) -> None:
        if session_id is not None:
            row = {**row, 'session': session_id, 'session_id': session_id}
        audit_file = _audit_path_ready()
        append_jsonl_fsync(audit_file, [row])
        host_audit_rows.append(row)

    def _abort_result(err_msg: str, *, unreadable_user_procs: list[dict] | None = None) -> dict:
        out = {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'cleanup_class': cleanup_class,
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'cache_root': str(cache_root),
            'error': err_msg,
            'removed': removed,
            'kept': _attach_reason_keys(kept_out),
            'errors': errors + [err_msg],
            'host_audit_rows': host_audit_rows,
            'totals': {
                'reclaimable_containers': len(reclaimable_containers),
                'reclaimable_paths': 0,
                'reclaimable_build_caches': 0,
                'reclaimable_docker_images': 0,
                'reclaimable_docker_bytes': 0,
                'reclaimable_bytes': 0,
                'kept_containers': len(kept_containers),
                'kept_paths': 0,
                'kept_docker_images': 0,
                'removed_containers': removed_containers,
                'removed_paths': removed_paths,
                'removed_build_caches': removed_build_caches,
                'removed_docker_images': removed_docker_images,
                'reclaimed_docker_bytes': reclaimed_docker_bytes,
                'reclaimed_bytes_allocated': reclaimed_alloc,
                'reclaimed_bytes_df': max(0, _free_bytes_safe(cache_root) - free_before) if cache_root.is_dir() else 0,
            },
        }
        if unreadable_user_procs is not None:
            out['unreadable_user_procs'] = unreadable_user_procs
        return out

    try:
        if include_logit_dumps:
            if is_remote:
                return _abort_result('logit_dumps_apply_local_coordinator_only')
            if older_hours < LOGIT_DUMP_MIN_OLDER_THAN_HOURS:
                return _abort_result(f'--class logit-dumps requires older_than_hours >= {LOGIT_DUMP_MIN_OLDER_THAN_HOURS:g}h (got {older_hours:g}h)')
            plan_in_sha256 = str(payload.get('plan_in_sha256') or '').strip()
            if approved_paths is None or not plan_in_sha256:
                return _abort_result('logit_dumps_apply_requires_reviewed_plan')
            try:
                approved_logit_runs = normalize_approved_logit_runs(payload.get('approved_logit_runs'))
                approved_by, approval_item, approval_item_id = normalize_approval_provenance(payload.get('approved_by'), payload.get('approval_item'))
            except ValueError as error:
                return _abort_result(str(error))
            wd_dir = _resolve_work_data_dir_for_logit_dumps(cache_root, payload)
            raw_db = payload.get('peerswarm_db_path')
            if wd_dir is None:
                return _abort_result('work_data_dir_not_found_for_logit_dumps')
            if not isinstance(raw_db, str) or not raw_db.strip():
                return _abort_result('peerswarm_db_path_required_for_logit_dumps')
            repo_root_p = Path(r).expanduser() if isinstance(r := payload.get('repo_root'), str) and r.strip() else None
            raw_fps = payload.get('approved_file_fingerprints') or {}
            ld_rem, ld_kept, ld_errs, ld_warns, ld_alloc, ld_abort = _apply_work_data_logit_dumps(
                work_data_dir=wd_dir, root_dev=os.stat(wd_dir).st_dev, db_path=Path(raw_db).expanduser(),
                approved_runs=approved_logit_runs, approved_paths=list(approved_paths),
                approved_file_fingerprints=({str(k): dict(v) for k, v in raw_fps.items() if isinstance(v, dict)} if isinstance(raw_fps, dict) else {}),
                plan_in_sha256=plan_in_sha256, approved_by=approved_by, approval_item=approval_item,
                approval_item_id=approval_item_id, repo_root=repo_root_p,
                coordinator_host=str(payload.get('coordinator_host') or host),
                cache_root=cache_root, now_dt=now_dt, cutoff=cutoff, me_uid=os.getuid(),
                coordinator_pins=coordinator_pins, docker_bin=docker_bin, require_docker=require_docker,
                extra_active_refs=active_refs, actor=actor, actor_source=actor_source,
                run_id=run_id, host=host, write_host_audit=_write_host_audit,
                ignore_job_ids={int(x) for x in (payload.get('ignore_job_ids') or ()) if str(x).strip().isdigit()},
                ignore_ticket_seqs={int(x) for x in (payload.get('ignore_ticket_seqs') or ()) if str(x).strip().isdigit()},
            )
            removed.extend(ld_rem)
            kept_out.extend(ld_kept)
            errors.extend(ld_errs)
            removed_paths += len(ld_rem)
            reclaimed_alloc += ld_alloc
            if ld_abort:
                return _abort_result(ld_abort)
            freed_df = max(0, (_free_bytes_safe(cache_root) if cache_root.is_dir() else 0) - free_before)
            return {
                'host': host, 'role': role, 'status': 'ok' if not errors else 'partial_error',
                'exit_code': 1 if errors else 0, 'cleanup_class': cleanup_class,
                'applicable_classes': applicable_classes, 'present_build_caches': present_build_caches,
                'present_wip_instances': [], 'kache_status': 'skipped_for_logit_dumps',
                'cache_root': str(real(cache_root)) if cache_root.exists() else str(cache_root),
                'docker_present': docker_present, 'partial_procs': partial_procs,
                'unreadable_user_procs': unknown_partial_procs, 'placement_current_targets': {}, 'frozen_usage': '',
                'protected_serving_containers': protected_serving, 'approved_by': approved_by, 'approval_item': approval_item,
                'warnings': ld_warns, 'remote_script_scan_failures': [], 'candidates': [], 'kept': _attach_reason_keys(kept_out),
                'removed': removed, 'errors': errors, 'host_audit_rows': host_audit_rows,
                'totals': _ld_totals(reclaimable_paths=len(approved_paths), kept_paths=len(ld_kept), kept_bytes=sum(int(k.get('bytes', 0)) for k in kept_out), removed_paths=removed_paths, reclaimed_bytes_allocated=reclaimed_alloc, reclaimed_bytes_df=freed_df),
            }

        # Phase 1: Remove verified-idle WIP containers using CHEAP targeted per-container re-verify (I1).
        # Track every container outcome explicitly so Phase 2 deletes unlocked wip_root/wip_run paths in the
        # SAME pass ONLY when every container that mounted/owned them succeeded in Phase 1 (or vanished)
        # AND live post-Phase-1 + per-path rechecks confirm zero surviving/new mounts or processes.
        approved_cids = set(approved_container_ids) if approved_container_ids is not None else None
        initial_container_ids = {c.container_id for c in containers}
        reclaimable_container_info_by_id = {c.container_id: c for c in reclaimable_container_infos}
        removed_cids: set[str] = set()
        gone_cids: set[str] = set()
        failed_or_kept_cids: dict[str, str] = {}
        failed_or_kept_instances: dict[str, list[str]] = {}
        failed_or_kept_mounts: list[tuple[Path, str, bool]] = []

        def _record_failed_or_kept_container(
            cid_k: str,
            cname: str,
            wip_inst: str,
            mounts_iter,
            *,
            was_active: bool = True,
            reason: str = 'kept',
        ) -> None:
            failed_or_kept_cids[cid_k] = reason
            if wip_inst:
                lst = failed_or_kept_instances.setdefault(wip_inst, [])
                if cname not in lst:
                    lst.append(cname)
            for m_path in mounts_iter:
                if m_path is None:
                    continue
                rm = real(m_path)
                item = (rm, cname, bool(was_active))
                if item not in failed_or_kept_mounts:
                    failed_or_kept_mounts.append(item)

        def _collect_container_mounts(cid_k: str, match: ContainerInfo | None) -> list[Path]:
            out_m = list(reclaimable_container_mounts_by_id.get(cid_k, ()))
            if match is not None:
                if match.wip_mount is not None:
                    out_m.append(match.wip_mount)
                out_m.extend(src for src, _dst in match.mounts)
                for ref in _extract_container_broad_mount_refs([match], cache_root):
                    out_m.extend(Path(p) for p in ref.get('paths', ()))
            return out_m

        for idx_c, entry in enumerate(reclaimable_containers, start=1):
            cid = entry['id']
            if approved_cids is not None and cid not in approved_cids:
                _record_failed_or_kept_container(
                    cid,
                    entry['target'],
                    str(entry.get('wip_instance') or ''),
                    reclaimable_container_mounts_by_id.get(cid, ()),
                    was_active=reclaimable_container_active_by_id.get(cid, bool(entry.get('running', True))),
                    reason='not_in_approved_plan',
                )
                kept_out.append({**entry, 'reasons': ['not_in_approved_plan']})
                continue
            if not HEX64_RE.fullmatch(cid):
                _record_failed_or_kept_container(
                    cid,
                    entry['target'],
                    str(entry.get('wip_instance') or ''),
                    reclaimable_container_mounts_by_id.get(cid, ()),
                    was_active=reclaimable_container_active_by_id.get(cid, bool(entry.get('running', True))),
                    reason='invalid_container_id',
                )
                errors.append(f'refusing non-64-hex container id {cid!r} for {entry["target"]}')
                continue
            # Re-verify pins immediately before each container removal.
            try:
                real.cache_clear()
                pins = load_host_pins(cache_root, now_dt, coordinator_pins)
            except (PinError, OSError) as error:
                return _abort_result(f'invalid evidence pin manifest mid-run: {error}')

            # I1: Targeted single-container inspect (NOT full-host inspect of all containers!).
            fresh_match, inspect_err = _inspect_single_container(cid, docker_bin=docker_bin)
            if inspect_err == 'gone':
                gone_cids.add(cid)
                continue
            if fresh_match is None:
                return _abort_result(f'docker_unavailable_mid_run: {inspect_err}')

            # Targeted docker top + GPU PIDs + candidate-scoped /proc check (I1 + I4).
            recheck_reasons: list[str] = []
            recheck_idle_pids: set[int] = set()
            is_golden_entry = bool(entry.get('wip_role') == 'golden' or fresh_match.is_golden)
            if fresh_match.paused or fresh_match.restarting:
                recheck_reasons.append(f'container_state:{fresh_match.status}')
            if is_golden_entry:
                if fresh_match.running or fresh_match.status.strip().lower() != 'exited':
                    recheck_reasons.append(f'golden_container_not_exited:{fresh_match.status}')
            elif fresh_match.running:
                cmd_str = ' '.join(fresh_match.cmd).strip() if fresh_match.cmd else ' '.join(fresh_match.entrypoint).strip()
                if not SLEEP_INF_RE.fullmatch(cmd_str):
                    recheck_reasons.append(f'non_sleep_cmd:{cmd_str or "<empty>"}')
                fresh_gpu = _gpu_compute_pids(nvidia_smi_bin=nvidia_smi_bin)
                is_idle, top_reason, top_pids = _check_docker_top(cid, fresh_gpu, docker_bin=docker_bin)
                if not is_idle:
                    recheck_reasons.append(top_reason)
                else:
                    recheck_idle_pids = top_pids
            is_c_early = bool(entry.get('early_reclaim')) and not is_golden_entry
            is_c_closed = bool(entry.get('item_closed'))
            re_builds_dir = (real(cache_root) / 'builds') if cache_root.exists() else None
            if is_c_early and fresh_match.wip_instance and re_builds_dir is not None:
                fresh_clones = _collect_clone_base_refs(re_builds_dir)
                _, fresh_wc_err = _scan_active_wip_cards_locks(re_builds_dir, held_lock_inodes())
                _, fresh_inst_eval = _evaluate_host_superseded_state(
                    re_builds_dir, superseded_wip_slots, wip_slots_map, fresh_clones,
                    extra_block_reason=fresh_wc_err, now=now,
                )
                fi = fresh_inst_eval.get(fresh_match.wip_instance)
                if not fi or not fi.get('eligible'):
                    recheck_reasons.append(str((fi or {}).get('protect_reason') or 'superseded_no_longer_eligible'))
                    is_c_early = False
                else:
                    is_c_closed = bool(fi.get('item_closed'))
            activity_ts = max(fresh_match.created_ts, fresh_match.started_ts, fresh_match.finished_ts)
            eff_container_cutoff = (
                now - max(float(older_hours), GOLDEN_CONTAINER_MIN_AGE_HOURS) * 3600.0
                if is_golden_entry
                else cutoff
            )
            if activity_ts <= 0:
                recheck_reasons.append('unparseable_container_timestamp')
            elif not is_c_early and activity_ts >= eff_container_cutoff:
                recheck_reasons.append('within_grace_window')
            elif is_c_early and not is_c_closed and (age := now - activity_ts) < SUPERSEDED_ITEM_QUIET_SECS:
                recheck_reasons.append(f'protected: container active <12h ago ({max(0.0, age) / 3600.0:.1f}h)')

            slot_tokens = tuple(wip_slots_map.get(fresh_match.wip_instance, ())) if fresh_match.wip_instance else ()
            c_tokens = tuple(t for t in (
                fresh_match.name, fresh_match.wip_instance,
                f'wip-{fresh_match.wip_instance}' if fresh_match.wip_instance else '',
                *slot_tokens,
            ) if t)
            proc_busy, proc_unknown = _proc_check_target(
                fresh_match.wip_mount if (fresh_match.wip_mount and fresh_match.wip_mount.exists()) else None,
                cache_root=cache_root,
                tokens=c_tokens,
                ignore_pids=recheck_idle_pids,
            )
            if proc_unknown:
                sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in proc_unknown[:4])
                return _abort_result(
                    f'unreadable_user_processes_mid_run: {sample}',
                    unreadable_user_procs=proc_unknown,
                )
            if proc_busy:
                recheck_reasons.append(proc_busy)

            if not recheck_reasons and fresh_match.wip_mount is not None and fresh_match.wip_mount.exists():
                re_newest, _, re_inodes, re_err = _scan_tree(
                    fresh_match.wip_mount, cutoff, stop_early=not is_c_early,
                )
                if re_err:
                    recheck_reasons.append(f'wip_mount_scan_failed:{re_err}')
                elif not is_c_early and re_newest >= cutoff:
                    recheck_reasons.append('wip_mount_recently_modified')
                elif is_c_early and not is_c_closed and (age := now - re_newest) < SUPERSEDED_ITEM_QUIET_SECS:
                    recheck_reasons.append(f'protected: slot modified <12h ago ({max(0.0, age) / 3600.0:.1f}h)')
                if re_inodes & held_lock_inodes():
                    recheck_reasons.append('wip_mount_holds_locked_file')

            for m_src, _dst in fresh_match.mounts:
                if cache_root.exists() and inside(m_src, real(cache_root)):
                    pin_r = _pin_reason_for_path(m_src, pins)
                    if pin_r:
                        recheck_reasons.append(pin_r)
                        break
            if fresh_match.wip_instance:
                for rel in (f'builds/wip-{fresh_match.wip_instance}', f'wip-run/{fresh_match.wip_instance}'):
                    pin_r = _pin_reason_for_rel(rel, pins)
                    if pin_r and pin_r not in recheck_reasons:
                        recheck_reasons.append(pin_r)
            wip_lock_r = _probe_wip_build_locks(
                re_builds_dir, fresh_match.wip_mount, fresh_match.wip_instance, held_lock_inodes(), cutoff,
                check_mtime=not is_c_early,
            )
            if wip_lock_r:
                recheck_reasons.append(wip_lock_r)

            if recheck_reasons:
                _record_failed_or_kept_container(
                    cid,
                    fresh_match.name or entry['target'],
                    fresh_match.wip_instance or str(entry.get('wip_instance') or ''),
                    _collect_container_mounts(cid, fresh_match),
                    was_active=_container_is_active(fresh_match),
                    reason=recheck_reasons[0],
                )
                kept_out.append({**entry, 'reasons': [f'rechecked:{r}' for r in recheck_reasons]})
                continue

            # B1: Write + fsync durable intent row BEFORE stopping/removing container!
            intent_row = {
                'timestamp_utc': utc_stamp(),
                'run_id': run_id,
                'event': 'gc.delete_intent',
                'phase': 'container',
                'actor': actor,
                'actor_source': actor_source,
                'host': host,
                'kind': 'wip_container',
                'container_id': cid,
                'target': entry['target'],
                'bytes': 0,
                'reason': entry.get('reason', ''),
            }
            try:
                _write_host_audit(intent_row)
            except OSError as error:
                return _abort_result(f'failed writing durable delete intent audit: {error}')

            result_status = 'removed'
            result_error = ''
            try:
                if fresh_match.running:
                    stop_res = subprocess.run(
                        [docker_bin, 'stop', '-t', '5', cid],
                        capture_output=True, text=True, timeout=30,
                    )
                    if stop_res.returncode != 0:
                        result_status = 'error'
                        result_error = f'docker stop {entry["target"]} ({cid[:12]}) failed: {stop_res.stderr.strip()}'
                if result_status == 'removed':
                    # N4: pass -v to avoid leaking anonymous volumes!
                    rm_res = subprocess.run(
                        [docker_bin, 'rm', '-v', cid],
                        capture_output=True, text=True, timeout=30,
                    )
                    if rm_res.returncode != 0:
                        result_status = 'error'
                        result_error = f'docker rm -v {entry["target"]} ({cid[:12]}) failed: {rm_res.stderr.strip()}'
            except (OSError, subprocess.SubprocessError) as error:
                result_status = 'error'
                result_error = f'docker remove {entry["target"]} failed: {error}'

            # B1: Write + fsync durable result row IMMEDIATELY after delete attempt!
            result_row = {
                'timestamp_utc': utc_stamp(),
                'run_id': run_id,
                'event': 'gc.delete_result',
                'phase': 'container',
                'actor': actor,
                'actor_source': actor_source,
                'host': host,
                'kind': 'wip_container',
                'container_id': cid,
                'target': entry['target'],
                'bytes': 0,
                'reason': entry.get('reason', ''),
                'result': result_status,
            }
            if result_error:
                result_row['error'] = result_error
            try:
                _write_host_audit(result_row)
            except OSError as error:
                return _abort_result(f'failed writing durable delete result audit: {error}')

            if result_status == 'removed':
                removed_containers += 1
                removed_cids.add(cid)
                removed.append({**entry, 'result': 'removed'})
            else:
                _record_failed_or_kept_container(
                    cid,
                    fresh_match.name or entry['target'],
                    fresh_match.wip_instance or str(entry.get('wip_instance') or ''),
                    _collect_container_mounts(cid, fresh_match),
                    was_active=_container_is_active(fresh_match),
                    reason='docker_rm_failed',
                )
                errors.append(result_error)
            if idx_c % 10 == 0 or idx_c == len(reclaimable_containers):
                log(f'[{host}] phase1 containers {idx_c}/{len(reclaimable_containers)} (removed={removed_containers}, errors={len(errors)})')

        # Phase 2: Re-query live Docker mounts and /proc ONCE after Phase 1 before planning deletions.
        real.cache_clear()
        _, post_containers, post_derr = _inspect_containers(
            docker_bin=docker_bin, require_docker=require_docker,
        )
        if post_containers is None:
            return _abort_result(f'docker_unavailable_post_container_phase: {post_derr}')
        post_container_ids = {c.container_id for c in post_containers}
        post_wip_instances: dict[str, list[str]] = {}
        for c in post_containers:
            if c.is_wip and c.wip_instance:
                lst = post_wip_instances.setdefault(c.wip_instance, [])
                if c.name not in lst:
                    lst.append(c.name)
        for inst_k, names_k in failed_or_kept_instances.items():
            lst = post_wip_instances.setdefault(inst_k, [])
            for nm in names_k:
                if nm not in lst:
                    lst.append(nm)
        live_mounts: list[tuple[Path, str, bool]] = [
            (src, c.name, _container_is_active(c))
            for c in post_containers
            for src, _dst in c.mounts
        ]
        for fm in failed_or_kept_mounts:
            if fm not in live_mounts:
                live_mounts.append(fm)
        post_container_refs = _extract_container_broad_mount_refs(
            post_containers, cache_root, extra_roots=agent_extra_roots,
        )
        if _process_paths is _DEFAULT_PROCESS_PATHS:
            if agent_extra_roots:
                busy_paths, partial_procs, unknown_partial_procs = _scan_processes_detailed(
                    cache_root, ignore_self_pid=True, extra_roots=agent_extra_roots,
                )
            else:
                busy_paths, partial_procs, unknown_partial_procs = _scan_processes_detailed(
                    cache_root, ignore_self_pid=True,
                )
        else:
            busy_paths, partial_procs = _process_paths(cache_root, ignore_self_pid=True)
            unknown_partial_procs = []
        if unknown_partial_procs:
            sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_partial_procs[:6])
            return _abort_result(
                f'unreadable_user_processes_before_fs_phase: {sample}',
                unreadable_user_procs=unknown_partial_procs,
            )
        local_driver_refs = scan_live_driver_refs()
        held_inodes = held_lock_inodes()
        host_builds_dir = (real(cache_root) / 'builds') if cache_root.exists() else (cache_root / 'builds')
        wip_cards_lock_refs, wip_cards_lock_err = _scan_active_wip_cards_locks(host_builds_dir, held_inodes)
        combined_active_refs = active_refs + remote_script_refs + local_driver_refs + wip_cards_lock_refs
        phase2_active_refs = combined_active_refs + post_container_refs
        clone_refs = _collect_clone_base_refs(host_builds_dir)
        sup_slot_eval, sup_inst_eval = _evaluate_host_superseded_state(
            host_builds_dir,
            superseded_wip_slots,
            wip_slots_map,
            clone_refs,
            extra_block_reason=wip_cards_lock_err,
            now=now,
        )
        try:
            pins = load_host_pins(cache_root, now_dt, coordinator_pins)
        except (PinError, OSError) as error:
            return _abort_result(f'invalid evidence pin manifest before fs phase: {error}')

        fs_reclaimable: list[FsCandidate] = []
        fs_kept: list[FsCandidate] = []
        placement_current: dict[str, dict] = {}
        warnings: list[str] = []
        if include_scraps:
            try:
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
                    surviving_wip_instances=post_wip_instances,
                    busy_paths=busy_paths,
                    held_inodes=held_inodes,
                    recent_wip_instances=recent_wip_instances,
                    active_wip_instances=active_wip_instances,
                    wip_slots_map=wip_slots_map,
                    active_refs=phase2_active_refs,
                    active_sparkinfer_revs=active_sparkinfer_revs,
                    scan_cache=scan_cache,
                    wip_liveness_block_reasons=wip_liveness_block_reasons,
                    wip_liveness_blocks=wip_liveness_blocks,
                    wip_slot_item_ids=wip_slot_item_ids,
                    active_item_ids=active_item_ids,
                    superseded_slot_eval=sup_slot_eval,
                    superseded_inst_eval=sup_inst_eval,
                    clone_refs=clone_refs,
                    item_policy=item_policy,
                    source_checkout_attribution=source_checkout_attribution,
                    is_remote=is_remote,
                    role=role,
                    legacy_cache_root=legacy_cache_root,
                    remote_tmp_root=remote_tmp_root,
                    remote_var_tmp_root=remote_var_tmp_root,
                    remote_worktree_extra_roots=remote_worktree_extra_roots,
                    active_job_unit_bases=active_job_unit_bases,
                    closed_worktree_names=closed_worktree_names,
                    older_hours=older_hours,
                    surviving_container_instances=set(post_wip_instances.keys()),
                    superseded_wip_slots=superseded_wip_slots,
                    wip_cards_lock_err=wip_cards_lock_err,
                    fleet_wip_slots_prune_allowed=fleet_wip_slots_prune_allowed,
                    fleet_present_wip_instances=fleet_present_wip_instances,
                    measure_kept=False,
                )
            except LivenessError as error:
                return _abort_result(f'liveness_metadata_error before fs phase: {error}')

        for c in fs_kept:
            kept_out.append({
                'kind': c.kind, 'target': str(c.path), 'rel': c.rel,
                'bytes': c.allocated, 'reasons': c.reasons, 'meta': c.meta,
            })

        deleted_wip = {}
        deleted_slots = set()
        approved_path_set = set(approved_paths) if approved_paths is not None else None
        emptied_wip_inodes: set[tuple[int, int]] = set()
        emptied_wip_slots_parents: set[Path] = set()
        skipped_cycle_insts: set[str] = set()
        # Process wip_slot_meta strictly AFTER wip_root/wip_run removals so meta pruning
        # can verify on-disk root deletion actually succeeded before unlinking metadata.
        fs_reclaimable = (
            [c for c in fs_reclaimable if c.kind != 'wip_slot_meta']
            + [c for c in fs_reclaimable if c.kind == 'wip_slot_meta']
        )
        if cache_root.is_dir() and fs_reclaimable:
            real_root = real(cache_root)
            builds_dir = real_root / 'builds'
            sec_root_fds: dict[Path, tuple[int, os.stat_result]] = {}
            try:
                root_fd = os.open(real_root, _ROOT_OPEN_FLAGS)
                root_stat = os.fstat(root_fd)
            except OSError as error:
                return _abort_result(f'cannot open cache root for removal ({real_root}): {error}')
            try:
                for idx_p, cand in enumerate(fs_reclaimable, start=1):
                    c_inst_p = str(cand.meta.get('wip_instance') or '')
                    if approved_path_set is not None and str(cand.path) not in approved_path_set:
                        if cand.kind == 'wip_root' and c_inst_p:
                            skipped_cycle_insts.add(c_inst_p)
                        kept_out.append({
                            'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                            'bytes': cand.allocated, 'reasons': ['not_in_approved_plan'], 'meta': cand.meta,
                        })
                        continue
                    # Single-pass container -> path safety barrier: if any container mounted/owned
                    # this path (either in the approved plan or in Step 4), verify that EVERY such
                    # container was successfully removed (or is absent from Docker) before deleting.
                    store_parent_dep = (
                        real(cand.path.parent)
                        if cand.kind in ('placement_staging', 'placement_publication')
                        else None
                    )
                    step4_deps = _reclaimable_container_deps(
                        cand.path,
                        cand.kind,
                        c_inst_p,
                        reclaimable_container_instances,
                        reclaimable_container_mounts,
                        store_only_parent=store_parent_dep,
                        broad_roots=_broad_mount_roots(real_root),
                    )
                    req_dep_cids = sorted(
                        set(approved_path_deps.get(str(cand.path), ()))
                        | {cid_d for cid_d, _ in step4_deps}
                    )
                    if req_dep_cids:
                        unremoved_dep = ''
                        for dep_cid in req_dep_cids:
                            dep_ok = (
                                dep_cid not in failed_or_kept_cids
                                and dep_cid not in post_container_ids
                                and (
                                    dep_cid in removed_cids
                                    or dep_cid in gone_cids
                                    or dep_cid not in initial_container_ids
                                )
                            )
                            if not dep_ok:
                                unremoved_dep = dep_cid
                                break
                        if unremoved_dep:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated,
                                'reasons': [f'rechecked:dependent_container_not_removed:{unremoved_dep[:12]}'],
                                'meta': cand.meta,
                            })
                            continue
                        cand.meta['unlocked_by_container_ids'] = req_dep_cids
                        if not cand.meta.get('early_reclaim'):
                            cand.reason = 'idle_after_container_removal'
                        elif 'idle_after_container_removal' not in cand.reason:
                            cand.reason = f'{cand.reason} (idle_after_container_removal)'
                    # Re-verify cache_root identity & pins immediately before each path deletion.
                    real.cache_clear()
                    try:
                        _verify_root_identity(cache_root, root_fd, root_stat)
                        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
                        _verify_root_identity(cache_root, root_fd, root_stat)
                    except (PinError, OSError) as error:
                        return _abort_result(f'invalid evidence pin manifest mid-run: {error}')

                    pin_r = _pin_reason_for_path(cand.path, pins)
                    if not pin_r and cand.root_path is not None:
                        rel_sub_p = cand.path.relative_to(cand.root_path).as_posix()
                        for p in pins:
                            if p.rel and (p.rel == rel_sub_p or p.rel == cand.path.name or rel_sub_p.endswith('/' + p.rel)):
                                pin_r = f'evidence_pin:{p.owner}'
                                break
                    if not pin_r and cand.kind in (
                        'build', 'ad_hoc_cache', 'legacy_build', 'work_scratch',
                        'work_data_scratch', 'work_data_build_cache',
                        'remote_task_snapshot', 'remote_var_tmp', 'remote_worktree_extra',
                    ):
                        try:
                            _, revision = parity_references()
                        except LivenessError as error:
                            return _abort_result(f'parity recheck: {error}')
                        pin_r = _match_sparkinfer_revision(cand.path, {revision})
                    if pin_r:
                        if cand.kind == 'wip_root' and c_inst_p:
                            skipped_cycle_insts.add(c_inst_p)
                        kept_out.append({
                            'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                            'bytes': cand.allocated, 'reasons': [f'rechecked:{pin_r}'], 'meta': cand.meta,
                        })
                        continue
                    if cand.kind in ('placement_staging', 'placement_publication'):
                        try:
                            archives, _ = parity_references()
                            sym_r = parity_reason(cand.path, archives, staging=cand.kind == 'placement_staging')
                            sym_r = sym_r or _placement_symlink_recheck(cand.path)
                        except LivenessError as error:
                            return _abort_result(f'parity recheck: {error}')
                        if sym_r:
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{sym_r}'], 'meta': cand.meta,
                            })
                            continue

                    # I3: Open candidate descriptor-bound (primary cache_root OR guarded secondary root).
                    is_sec_cand = cand.root_path is not None
                    try:
                        if is_sec_cand:
                            s_root = real(cand.root_path)
                            if s_root not in sec_root_fds:
                                sfd = os.open(s_root, _ROOT_OPEN_FLAGS)
                                sec_root_fds[s_root] = (sfd, os.fstat(sfd))
                            sfd, sstat = sec_root_fds[s_root]
                            _verify_root_identity(cand.root_path, sfd, sstat)
                            (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
                             lock_fds, created_inodes, adjusted_mtimes, lock_reason) = _open_secondary_candidate_fd(
                                sfd, s_root, cand.path, cand.kind,
                            )
                        else:
                            (parent_fd, child_name, target_fd, target_stat, ancestor_inodes,
                             lock_fds, created_inodes, adjusted_mtimes, lock_reason) = _open_candidate_fd(
                                root_fd, real_root, cand.path, kind=cand.kind, allow_multihost_roots=True,
                            )
                    except OSError as error:
                        if cand.kind == 'wip_root' and c_inst_p:
                            skipped_cycle_insts.add(c_inst_p)
                        errors.append(f'{cand.path}: {error}')
                        continue
                    if lock_reason:
                        if cand.kind == 'wip_root' and c_inst_p:
                            skipped_cycle_insts.add(c_inst_p)
                        kept_out.append({
                            'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                            'bytes': cand.allocated, 'reasons': [f'rechecked:{lock_reason}'], 'meta': cand.meta,
                        })
                        continue

                    try:
                        # I8: Verify reviewed-plan inode matches exact opened descriptor inode!
                        expected_ino = approved_inodes.get(str(cand.path))
                        if expected_ino is not None and (target_stat.st_dev, target_stat.st_ino) != expected_ino:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:inode_changed_since_plan'], 'meta': cand.meta,
                            })
                            continue

                        # I2: Per-candidate Docker mount + WIP instance + container cmd/env re-check right before deleting EACH path!
                        fresh_mounts, fresh_c_refs, mnt_err, fresh_wip_insts = _live_docker_protection_snapshot(
                            real_root, docker_bin=docker_bin, require_docker=require_docker,
                            return_wip_instances=True, extra_roots=agent_extra_roots,
                        )
                        if fresh_mounts is None:
                            return _abort_result(f'docker_unavailable_mid_fs_phase: {mnt_err}')
                        store_parent = (
                            real(cand.path.parent)
                            if cand.kind in ('placement_staging', 'placement_publication')
                            else None
                        )
                        mnt_r = _mount_protection_reason(
                            cand.path, fresh_mounts,
                            store_only_parent=store_parent,
                            broad_roots=_broad_mount_roots(real_root),
                        )
                        if not mnt_r:
                            eff_surv_kind = 'wip_run' if (cand.kind == 'legacy_build' and c_inst_p) else cand.kind
                            mnt_r = _surviving_wip_instance_reason(
                                eff_surv_kind, c_inst_p, fresh_wip_insts,
                            )
                        if not mnt_r and fresh_c_refs:
                            c_ref_r = _active_ref_reasons(fresh_c_refs, full_path=str(cand.path))
                            if c_ref_r:
                                mnt_r = c_ref_r[0]
                        if mnt_r:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{mnt_r}'], 'meta': cand.meta,
                            })
                            continue

                        # I2 + I4 + N2: Candidate-scoped /proc re-check right before deleting EACH path!
                        cand_tokens = _candidate_driver_tokens(cand, builds_dir, wip_slots_map)
                        proc_busy, proc_unknown = _proc_check_target(
                            cand.path, cache_root=(cand.root_path if is_sec_cand else real_root), tokens=cand_tokens,
                        )
                        if proc_unknown:
                            sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in proc_unknown[:4])
                            return _abort_result(
                                f'unreadable_user_processes_mid_fs_phase: {sample}',
                                unreadable_user_procs=proc_unknown,
                            )
                        if proc_busy:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{proc_busy}'], 'meta': cand.meta,
                            })
                            continue
                        if cand.kind in ('remote_tmp', 'remote_var_tmp', 'remote_worktree_extra', 'work_data_scratch', 'work_data_build_cache'):
                            fresh_unix_socks, fresh_unix_err = _load_live_unix_socket_paths()
                            unix_r = _find_live_unix_socket_reason(cand.path, fresh_unix_socks, fresh_unix_err)
                            if unix_r:
                                kept_out.append({
                                    'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                    'bytes': cand.allocated, 'reasons': [f'rechecked:{unix_r}'], 'meta': cand.meta,
                                })
                                continue

                        # I3 + N1: Descriptor-bound scan_fd with created lock inodes & parent mtime compensation!
                        is_early_reclaim = bool(cand.meta.get('early_reclaim'))
                        min_age_h_c = cand.meta.get('min_age_hours')
                        cand_cutoff = (
                            min(cutoff, now - float(min_age_h_c) * 3600.0)
                            if isinstance(min_age_h_c, (int, float)) and min_age_h_c > 0
                            else cutoff
                        )
                        fresh_cand = Candidate(cand.path, cand.kind)
                        scan_fd(
                            fresh_cand, cand_cutoff, target_fd=target_fd, target_stat=target_stat,
                            stop_early=not is_early_reclaim, ignore_inodes=created_inodes, adjusted_mtimes=adjusted_mtimes,
                        )
                        own_lock_inodes = {os.fstat(fd).st_ino for fd in lock_fds}
                        if fresh_cand.reason:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{fresh_cand.reason}'], 'meta': cand.meta,
                            })
                            continue
                        if not is_early_reclaim and fresh_cand.newest >= cand_cutoff:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:used_again'], 'meta': cand.meta,
                            })
                            continue
                        if is_early_reclaim and cand.newest > 0 and fresh_cand.newest > cand.newest:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:modified_since_plan'], 'meta': cand.meta,
                            })
                            continue
                        if is_early_reclaim and not cand.meta.get('item_closed') and (age := now - fresh_cand.newest) < SUPERSEDED_ITEM_QUIET_SECS:
                            lbl = 'source checkout' if cand.kind == 'source_checkout' else 'slot'
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated,
                                'reasons': [f'rechecked:protected: {lbl} modified <12h ago ({max(0.0, age) / 3600.0:.1f}h)'],
                                'meta': cand.meta,
                            })
                            continue
                        if (fresh_cand.inodes & held_lock_inodes()) - own_lock_inodes:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:holds_locked_file'], 'meta': cand.meta,
                            })
                            continue
                        if cand.kind == 'wip_root' and not is_early_reclaim:
                            wip_lock_recent = False
                            for lfd in lock_fds:
                                try:
                                    lst = os.fstat(lfd)
                                    if (lst.st_dev, lst.st_ino) not in created_inodes and lst.st_mtime >= cutoff:
                                        wip_lock_recent = True
                                        break
                                except OSError:
                                    continue
                            if wip_lock_recent:
                                if c_inst_p:
                                    skipped_cycle_insts.add(c_inst_p)
                                kept_out.append({
                                    'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                    'bytes': cand.allocated, 'reasons': ['rechecked:wip_lock_within_grace_window'], 'meta': cand.meta,
                                })
                                continue

                        # Re-verify clone-base, sealed-successor, content markers, wip-slots, and git-checkout invariants right before removal.
                        re_extra_reason = ''
                        if cand.kind == 'remote_worktree_extra':
                            re_bind_err = _check_closed_worktree_binding(cand.path, closed_worktree_names)
                            if re_bind_err:
                                re_extra_reason = re_bind_err
                            elif item_policy is None:
                                re_extra_reason = 'protected: item_policy_unavailable'
                            else:
                                re_ids = _extract_candidate_item_ids(cand.path.name)
                                if re_ids & open_item_ids:
                                    re_extra_reason = f'active_open_item:#{sorted(re_ids & open_item_ids)[0]}'
                                elif re_ids & active_item_ids:
                                    re_extra_reason = f'active_item:#{sorted(re_ids & active_item_ids)[0]}'
                            if not re_extra_reason and target_fd is not None:
                                re_extra_reason = _check_cuteafd_snapshot_at(target_fd)
                            if not re_extra_reason:
                                re_extra_reason = _scan_protected_content_markers(cand.path, kind=cand.kind)
                        elif cand.kind == 'remote_unit':
                            if active_job_unit_bases is None:
                                re_extra_reason = 'protected: active_job_units_unavailable'
                            elif target_fd is not None:
                                re_extra_reason = _scan_protected_content_markers(cand.path, kind=cand.kind)
                        elif cand.kind in ('ad_hoc_cache', 'remote_task_snapshot', 'remote_var_tmp'):
                            re_extra_reason = _scan_protected_content_markers(cand.path, kind=cand.kind)
                        elif cand.kind in ('work_data_scratch', 'work_data_build_cache'):
                            if item_policy is None:
                                re_extra_reason = 'protected: item_policy_unavailable'
                            else:
                                re_ids = _extract_candidate_item_ids(cand.path.name)
                                if cand.kind == 'work_data_build_cache':
                                    re_ids |= _extract_candidate_item_ids(cand.path.parent.name)
                                if re_ids & open_item_ids:
                                    re_extra_reason = f'active_open_item:#{sorted(re_ids & open_item_ids)[0]}'
                                elif re_ids & active_item_ids:
                                    re_extra_reason = f'active_item:#{sorted(re_ids & active_item_ids)[0]}'
                            if not re_extra_reason:
                                if cand.kind == 'work_data_build_cache':
                                    re_extra_reason = _scan_protected_content_markers(
                                        cand.path,
                                        kind=cand.kind,
                                        max_depth=_BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_DEPTH,
                                        max_entries=_BUILD_CACHE_CONTENT_MARKER_SCAN_MAX_ENTRIES,
                                    )
                                else:
                                    re_extra_reason = _scan_protected_content_markers(cand.path, kind=cand.kind)
                            if not re_extra_reason and cand.kind == 'work_data_scratch':
                                re_extra_reason = _scan_work_data_receipt_markers(cand.path)
                        elif cand.kind == 'wip_slot_meta':
                            c_slot_m = str(cand.meta.get('slot') or '')
                            if not fleet_wip_slots_prune_allowed:
                                re_extra_reason = 'protected: wip_slot_meta_requires_fleet_plan'
                            elif c_inst_p and c_inst_p in fleet_present_wip_instances:
                                re_extra_reason = f'protected: remote_host_wip_exists:{c_inst_p}'
                            elif c_inst_p and c_inst_p in skipped_cycle_insts:
                                re_extra_reason = f'local_wip_root_deletion_skipped:wip-{c_inst_p}'
                            elif c_inst_p and c_inst_p in fresh_wip_insts:
                                re_extra_reason = f'surviving_wip_container:{c_inst_p}'
                            elif c_inst_p and _lstat_mode(builds_dir / f'wip-{c_inst_p}') is not None:
                                re_extra_reason = f'local_wip_root_exists:wip-{c_inst_p}'
                            elif c_inst_p and _lstat_mode(real_root / 'wip-run' / c_inst_p) is not None:
                                re_extra_reason = f'local_wip_run_exists:{c_inst_p}'
                            elif not c_inst_p and c_slot_m and _lstat_mode(builds_dir / 'wip' / 'slots' / c_slot_m) is not None:
                                re_extra_reason = f'local_wip_slot_exists:{c_slot_m}'
                        elif cand.kind in ('wip_root', 'wip_slot', 'wip_run', 'wip_helper'):
                            fresh_clones = _collect_clone_base_refs(builds_dir)
                            c_inst = c_inst_p
                            c_slot = str(cand.meta.get('slot') or '')
                            cycle_ign = set(cand.meta.get('dead_clone_cycle') or ()) - skipped_cycle_insts
                            if cand.kind == 'wip_slot':
                                re_extra_reason = _clone_base_reason(c_inst, c_slot, fresh_clones)
                            elif c_inst:
                                re_extra_reason = _root_clone_base_reason(
                                    builds_dir, c_inst, wip_slots_map, fresh_clones,
                                    extra_ignore_instances=cycle_ign,
                                )
                            if not re_extra_reason and is_early_reclaim:
                                _, fresh_wc_err = _scan_active_wip_cards_locks(builds_dir, held_lock_inodes())
                                fresh_se, fresh_ie = _evaluate_host_superseded_state(
                                    builds_dir, superseded_wip_slots, wip_slots_map, fresh_clones,
                                    extra_block_reason=fresh_wc_err, now=now,
                                    extra_clone_ignore=cycle_ign if cand.kind == 'wip_root' else frozenset(),
                                )
                                ev_now = fresh_se.get((c_inst, c_slot)) if cand.kind == 'wip_slot' else fresh_ie.get(c_inst)
                                if not ev_now or not ev_now.get('eligible'):
                                    re_extra_reason = str((ev_now or {}).get('protect_reason') or 'superseded_no_longer_eligible')
                        elif cand.kind == 'source_checkout':
                            c_arm = str(cand.meta.get('arm') or '')
                            c_sha12 = str(cand.meta.get('sha12') or '')
                            git_ok, git_r, fresh_git = _inspect_commit_scoped_source_checkout(cand.path, c_sha12)
                            if not git_ok:
                                re_extra_reason = git_r
                            else:
                                cand.meta.update(fresh_git)
                                src_slot_attr = (source_checkout_attribution or {}).get('slot_attribution') or {}
                                bj_r, bj_active, _, _ = _inspect_task_build_jsons(
                                    cand.path.parent, cand.path, c_arm, c_sha12, src_slot_attr,
                                )
                                if bj_r:
                                    re_extra_reason = bj_r
                                elif bj_active and not cand.meta.get('item_closed'):
                                    re_extra_reason = 'protected: active build-json target'
                        if re_extra_reason:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [f'rechecked:{re_extra_reason}'], 'meta': cand.meta,
                            })
                            continue

                        cur_entry = os.lstat(child_name, dir_fd=parent_fd)
                        if not _same_inode(cur_entry, target_stat):
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': ['rechecked:entry_replaced_before_deletion'], 'meta': cand.meta,
                            })
                            continue

                        # B1: Write + fsync durable intent row BEFORE removing path!
                        intent_row = {
                            'timestamp_utc': utc_stamp(),
                            'run_id': run_id,
                            'event': 'gc.delete_intent',
                            'phase': 'filesystem',
                            'actor': actor,
                            'actor_source': actor_source,
                            'host': host,
                            'kind': cand.kind,
                            'target': str(cand.path),
                            'rel': cand.rel,
                            'bytes': cand.allocated,
                            'inode': {'dev': target_stat.st_dev, 'ino': target_stat.st_ino},
                            'reason': cand.reason,
                        }
                        try:
                            _write_host_audit(intent_row)
                        except OSError as error:
                            return _abort_result(f'failed writing durable delete intent audit: {error}')

                        nest_slots = set()
                        if payload.get('reviewed_nest_wip') and cand.kind in ('wip_root', 'wip_slot'):
                            try:
                                nest_slots = _nest_deleted_slots(cand.path, cand.kind, target_fd)
                            except OSError as error:
                                warnings.append(f'SparkNest keeping archives for {cand.path}: {error}')
                        del_status = 'removed'
                        del_error = ''
                        try:
                            _remove_opened_entry(parent_fd, child_name, target_fd, target_stat, allow_symlink=False)
                        except _ReusedDuringDelete as reused:
                            del_status = 'reused_skipped'
                            del_error = str(reused)
                        except OSError as error:
                            del_status = 'error'
                            del_error = f'{cand.path}: {error}'

                        # B1: Write + fsync durable result row IMMEDIATELY after removal attempt!
                        result_row = {
                            'timestamp_utc': utc_stamp(),
                            'run_id': run_id,
                            'event': 'gc.delete_result',
                            'phase': 'filesystem',
                            'actor': actor,
                            'actor_source': actor_source,
                            'host': host,
                            'kind': cand.kind,
                            'target': str(cand.path),
                            'rel': cand.rel,
                            'bytes': cand.allocated,
                            'reason': cand.reason,
                            'result': del_status,
                        }
                        if del_error:
                            result_row['error'] = del_error
                        try:
                            _write_host_audit(result_row)
                        except OSError as error:
                            return _abort_result(f'failed writing durable delete result audit: {error}')

                        if del_status == 'removed':
                            removed_paths += 1
                            reclaimed_alloc += cand.allocated
                            if cand.kind == 'wip_run':
                                emptied_wip_inodes.update(ancestor_inodes)
                            elif cand.kind == 'wip_slot_meta' and cand.path.parent != (real_root / 'wip-slots'):
                                emptied_wip_slots_parents.add(cand.path.parent)
                            if (
                                cand.kind == 'source_checkout'
                                and cand.meta.get('is_linked_worktree')
                                and cand.meta.get('git_common_dir')
                            ):
                                prune_err = _prune_git_worktree(str(cand.meta['git_common_dir']))
                                if prune_err:
                                    warnings.append(prune_err)
                            if cand.kind in ('wip_root', 'wip_slot'):
                                deleted_wip[cand.path] = (target_stat.st_dev, target_stat.st_ino)
                                deleted_slots.update(nest_slots)
                            removed.append({
                                'kind': cand.kind,
                                'target': str(cand.path),
                                'rel': cand.rel,
                                'bytes': cand.allocated,
                                'reason': cand.reason,
                                'meta': cand.meta,
                                'result': 'removed',
                            })
                        elif del_status == 'reused_skipped':
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            kept_out.append({
                                'kind': cand.kind, 'target': str(cand.path), 'rel': cand.rel,
                                'bytes': cand.allocated, 'reasons': [del_error], 'meta': cand.meta,
                            })
                        else:
                            if cand.kind == 'wip_root' and c_inst_p:
                                skipped_cycle_insts.add(c_inst_p)
                            errors.append(del_error)
                    finally:
                        if target_fd is not None:
                            os.close(target_fd)
                        for fd in lock_fds:
                            os.close(fd)
                        os.close(parent_fd)
                    if idx_p % 25 == 0 or idx_p == len(fs_reclaimable):
                        log(f'[{host}] phase2 paths {idx_p}/{len(fs_reclaimable)} (removed={removed_paths}, errors={len(errors)})')

                # Prune emptied wip-slots/<inst> subdirs after stale metadata removal (never wip-slots/ itself).
                if emptied_wip_slots_parents:
                    ws_top = real_root / 'wip-slots'
                    for sub_p in sorted(emptied_wip_slots_parents):
                        if sub_p.parent != ws_top or sub_p.is_symlink():
                            continue
                        try:
                            os.rmdir(sub_p)
                        except OSError:
                            pass

                # Prune emptied wip-run parent directories strictly along removed ancestor chains.
                if emptied_wip_inodes:
                    wip_fd = None
                    try:
                        wip_fd = _open_rel_dir_fd(root_fd, ('wip-run',), enum_leaf=True)
                    except OSError:
                        wip_fd = None
                    if wip_fd is not None:
                        try:
                            real.cache_clear()
                            try:
                                _verify_root_identity(cache_root, root_fd, root_stat)
                                pins = load_host_pins(cache_root, now_dt, coordinator_pins)
                                _verify_root_identity(cache_root, root_fd, root_stat)
                            except (PinError, OSError) as error:
                                return _abort_result(f'invalid evidence pin manifest before wip-run prune: {error}')

                            protected_wip_paths = [
                                c.path for c in fs_kept if c.kind == 'wip_run'
                            ]
                            for k_item in kept_out:
                                if isinstance(k_item, dict) and k_item.get('kind') == 'wip_run' and k_item.get('target'):
                                    protected_wip_paths.append(Path(k_item['target']))

                            def _wip_empty_rel(path: Path) -> str:
                                try:
                                    return str(path.relative_to(real_root))
                                except ValueError:
                                    return str(path)

                            def _on_wip_empty_intent(path: Path, st: os.stat_result) -> None:
                                _write_host_audit({
                                    'timestamp_utc': utc_stamp(),
                                    'run_id': run_id,
                                    'event': 'gc.delete_intent',
                                    'phase': 'filesystem',
                                    'actor': actor,
                                    'actor_source': actor_source,
                                    'host': host,
                                    'kind': 'wip_run_empty_parent',
                                    'target': str(path),
                                    'rel': _wip_empty_rel(path),
                                    'bytes': 0,
                                    'inode': {'dev': st.st_dev, 'ino': st.st_ino},
                                    'reason': 'emptied_wip_run_parent',
                                })

                            def _on_wip_empty_result(
                                path: Path, st: os.stat_result, status: str, err_text: str,
                            ) -> None:
                                row = {
                                    'timestamp_utc': utc_stamp(),
                                    'run_id': run_id,
                                    'event': 'gc.delete_result',
                                    'phase': 'filesystem',
                                    'actor': actor,
                                    'actor_source': actor_source,
                                    'host': host,
                                    'kind': 'wip_run_empty_parent',
                                    'target': str(path),
                                    'rel': _wip_empty_rel(path),
                                    'bytes': 0,
                                    'reason': 'emptied_wip_run_parent',
                                    'result': status,
                                }
                                if err_text:
                                    row['error'] = err_text
                                _write_host_audit(row)

                            try:
                                prune_empty(
                                    real_root / 'wip-run', cutoff, pins=pins,
                                    root=real_root, root_fd=root_fd, dir_fd=wip_fd,
                                    emptied_inodes=emptied_wip_inodes,
                                    protected_paths=protected_wip_paths,
                                    only_emptied=True,
                                    on_intent=_on_wip_empty_intent,
                                    on_result=_on_wip_empty_result,
                                )
                            except OSError as error:
                                return _abort_result(
                                    f'failed writing durable wip-run empty parent audit: {error}'
                                )
                        finally:
                            os.close(wip_fd)
            finally:
                for sfd, _sstat in sec_root_fds.values():
                    try:
                        os.close(sfd)
                    except OSError:
                        pass
                os.close(root_fd)

        def audit_nest(row):
            _write_host_audit({**row, 'timestamp_utc': utc_stamp(), 'run_id': run_id, 'phase': 'sparknest',
                               'actor': actor, 'actor_source': actor_source, 'host': host})

        try:
            nest_removed = _apply_nest_wip(
                cache_root, deleted_wip, deleted_slots, payload.get('reviewed_nest_wip'), warnings, audit_nest,
            )
        except OSError as error:
            return _abort_result(f'failed writing durable SparkNest audit: {error}')
        removed.extend(nest_removed)
        removed_paths += len(nest_removed)
        reclaimed_alloc += sum(item['bytes'] for item in nest_removed)

        # Sweep aged crash-leftover .gc-trash-* directories (under cache-gc.lock so no concurrent
        # cache-gc on this host can own an active .gc-trash-*; requires O_NOFOLLOW real dir, owned
        # by os.geteuid(), same st_dev as parent, age >= gc_trash_max_age_secs, unmounted, no /proc refs).
        trash_reclaimable_count = 0
        trash_reclaimable_bytes = 0
        trash_kept_count = 0
        if (include_scraps or include_build_caches) and cache_root.is_dir():
            real_root = real(cache_root)
            me_euid = os.geteuid()
            try:
                sw_flags = _ROOT_OPEN_FLAGS | (_O_NOATIME if _O_NOATIME else 0)
                try:
                    sweep_root_fd = os.open(real_root, sw_flags)
                except OSError as error:
                    if _O_NOATIME and error.errno == errno.EPERM:
                        sweep_root_fd = os.open(real_root, _ROOT_OPEN_FLAGS)
                    else:
                        raise
                sweep_root_stat = os.fstat(sweep_root_fd)
            except OSError as error:
                return _abort_result(f'cannot open cache root for gc_trash sweep ({real_root}): {error}')
            try:
                for parent_fd, parent_path, parent_stat, parent_rel in _iter_gc_trash_parents(sweep_root_fd, real_root):
                    try:
                        trash_names = sorted(n for n in os.listdir(parent_fd) if n.startswith(GC_TRASH_PREFIX))
                    except OSError:
                        continue
                    for tname in trash_names:
                        trash_rel = f'{parent_rel}/{tname}' if parent_rel else tname
                        trash_path = parent_path / tname
                        try:
                            _verify_root_identity(cache_root, sweep_root_fd, sweep_root_stat)
                        except OSError as error:
                            return _abort_result(f'cache root identity changed during gc_trash sweep: {error}')

                        def _record_trash_kept(reasons: list[str], *, bytes_val: int = 0, newest_ts: float = 0.0) -> None:
                            nonlocal trash_kept_count
                            trash_kept_count += 1
                            kept_out.append({
                                'kind': 'gc_trash',
                                'cleanup_class': cleanup_class,
                                'target': str(trash_path),
                                'rel': trash_rel,
                                'bytes': bytes_val,
                                'age_hours': round(max(0.0, (now - newest_ts) / 3600.0), 2) if newest_ts > 0 else 0.0,
                                'reasons': reasons,
                                'meta': {'parent_rel': parent_rel},
                            })

                        if approved_path_set is not None and str(trash_path) not in approved_path_set:
                            _record_trash_kept(['not_in_approved_plan'])
                            continue

                        try:
                            lstat_tr = os.lstat(tname, dir_fd=parent_fd)
                        except FileNotFoundError:
                            continue
                        except OSError as error:
                            _record_trash_kept([f'unreadable: {trash_rel} ({error})'])
                            continue
                        if stat.S_ISLNK(lstat_tr.st_mode):
                            _record_trash_kept([f'refusing symlink gc_trash at {trash_rel}'], newest_ts=lstat_tr.st_mtime)
                            continue
                        if not stat.S_ISDIR(lstat_tr.st_mode):
                            _record_trash_kept([f'non_directory_gc_trash:{trash_rel}'], newest_ts=lstat_tr.st_mtime)
                            continue
                        if lstat_tr.st_dev != parent_stat.st_dev:
                            _record_trash_kept([f'crosses_filesystem_mount:{trash_rel}'], newest_ts=lstat_tr.st_mtime)
                            continue
                        if lstat_tr.st_uid != me_euid:
                            _record_trash_kept([f'different_owner_uid:{lstat_tr.st_uid}'], newest_ts=lstat_tr.st_mtime)
                            continue
                        try:
                            trash_fd = _open_dir_nofollow(parent_fd, tname, context='gc_trash', noatime=True)
                        except FileNotFoundError:
                            continue
                        except OSError as error:
                            _record_trash_kept([f'unreadable: {trash_rel} ({error})'], newest_ts=lstat_tr.st_mtime)
                            continue
                        try:
                            trash_stat = os.fstat(trash_fd)
                            if trash_stat.st_dev != parent_stat.st_dev:
                                _record_trash_kept([f'crosses_filesystem_mount:{trash_rel}'], newest_ts=trash_stat.st_mtime)
                                continue
                            if trash_stat.st_uid != me_euid:
                                _record_trash_kept([f'different_owner_uid:{trash_stat.st_uid}'], newest_ts=trash_stat.st_mtime)
                                continue
                            if not _same_inode(trash_stat, lstat_tr):
                                _record_trash_kept(['rechecked:entry_replaced_before_deletion'], newest_ts=trash_stat.st_mtime)
                                continue
                            expected_ino = approved_inodes.get(str(trash_path))
                            if expected_ino is not None and (trash_stat.st_dev, trash_stat.st_ino) != expected_ino:
                                _record_trash_kept(['rechecked:inode_changed_since_plan'], newest_ts=trash_stat.st_mtime)
                                continue

                            fresh_tr = Candidate(trash_path, 'gc_trash')
                            scan_fd(
                                fresh_tr, trash_cutoff,
                                target_fd=trash_fd, target_stat=trash_stat,
                                stop_early=True, use_atime=False,
                                include_dir_mtime=True,
                            )
                            if fresh_tr.reason:
                                _record_trash_kept([f'rechecked:{fresh_tr.reason}'], bytes_val=fresh_tr.allocated, newest_ts=fresh_tr.newest)
                                continue
                            if fresh_tr.newest >= trash_cutoff:
                                _record_trash_kept(['within_gc_trash_grace_window'], bytes_val=fresh_tr.allocated, newest_ts=fresh_tr.newest)
                                continue
                            if fresh_tr.inodes & held_lock_inodes():
                                _record_trash_kept(['rechecked:holds_locked_file'], bytes_val=fresh_tr.allocated, newest_ts=fresh_tr.newest)
                                continue

                            real.cache_clear()
                            cur_mounts_tr, cur_c_refs_tr, mnt_err_tr = _live_docker_protection_snapshot(
                                real_root, docker_bin=docker_bin, require_docker=require_docker,
                            )
                            if cur_mounts_tr is None:
                                return _abort_result(f'docker_unavailable_mid_gc_trash_sweep: {mnt_err_tr}')
                            mnt_r_tr = _mount_protection_reason(
                                trash_path, cur_mounts_tr, broad_roots=_broad_mount_roots(real_root),
                            )
                            if not mnt_r_tr and cur_c_refs_tr:
                                tr_ref_r = _active_ref_reasons(cur_c_refs_tr, full_path=str(trash_path))
                                if tr_ref_r:
                                    mnt_r_tr = tr_ref_r[0]
                            if mnt_r_tr:
                                _record_trash_kept([f'rechecked:{mnt_r_tr}'], bytes_val=fresh_tr.allocated, newest_ts=fresh_tr.newest)
                                continue
                            proc_busy_tr, proc_unknown_tr = _proc_check_target(
                                trash_path, cache_root=real_root, ignore_pids=None,
                            )
                            if proc_unknown_tr:
                                sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in proc_unknown_tr[:4])
                                return _abort_result(
                                    f'unreadable_user_processes_mid_gc_trash_sweep: {sample}',
                                    unreadable_user_procs=proc_unknown_tr,
                                )
                            if proc_busy_tr:
                                _record_trash_kept([f'rechecked:{proc_busy_tr}'], bytes_val=fresh_tr.allocated, newest_ts=fresh_tr.newest)
                                continue

                            cur_tr = os.lstat(tname, dir_fd=parent_fd)
                            if not stat.S_ISDIR(cur_tr.st_mode) or not _same_inode(cur_tr, trash_stat):
                                _record_trash_kept(['rechecked:entry_replaced_before_deletion'], bytes_val=fresh_tr.allocated, newest_ts=fresh_tr.newest)
                                continue

                            trash_reclaimable_count += 1
                            trash_reclaimable_bytes += fresh_tr.allocated
                            intent_row = {
                                'timestamp_utc': utc_stamp(),
                                'run_id': run_id,
                                'event': 'gc.delete_intent',
                                'phase': 'gc_trash_sweep',
                                'actor': actor,
                                'actor_source': actor_source,
                                'host': host,
                                'kind': 'gc_trash',
                                'target': str(trash_path),
                                'rel': trash_rel,
                                'bytes': fresh_tr.allocated,
                                'inode': {'dev': trash_stat.st_dev, 'ino': trash_stat.st_ino},
                                'reason': 'aged_orphaned_gc_trash',
                            }
                            try:
                                _write_host_audit(intent_row)
                            except OSError as error:
                                return _abort_result(f'failed writing durable gc_trash intent audit: {error}')

                            tr_status = 'removed'
                            tr_err = ''
                            try:
                                os.lseek(trash_fd, 0, os.SEEK_SET)
                                if _clear_dir_fd is _DEFAULT_CLEAR_DIR_FD:
                                    _clear_dir_fd(trash_fd, me_euid, expected_dev=parent_stat.st_dev)
                                else:
                                    _clear_dir_fd(trash_fd, me_euid)
                                cur_after = os.lstat(tname, dir_fd=parent_fd)
                                if not stat.S_ISDIR(cur_after.st_mode) or not _same_inode(cur_after, trash_stat):
                                    raise PermissionError(f'trash directory replaced during removal: {tname!r}')
                                os.rmdir(tname, dir_fd=parent_fd)
                            except OSError as error:
                                tr_status = 'error'
                                tr_err = f'{trash_path}: {error}'

                            result_row = {
                                'timestamp_utc': utc_stamp(),
                                'run_id': run_id,
                                'event': 'gc.delete_result',
                                'phase': 'gc_trash_sweep',
                                'actor': actor,
                                'actor_source': actor_source,
                                'host': host,
                                'kind': 'gc_trash',
                                'target': str(trash_path),
                                'rel': trash_rel,
                                'bytes': fresh_tr.allocated if tr_status == 'removed' else 0,
                                'reason': 'aged_orphaned_gc_trash',
                                'result': tr_status,
                            }
                            if tr_err:
                                result_row['error'] = tr_err
                            try:
                                _write_host_audit(result_row)
                            except OSError as error:
                                return _abort_result(f'failed writing durable gc_trash result audit: {error}')

                            if tr_status == 'removed':
                                removed_paths += 1
                                reclaimed_alloc += fresh_tr.allocated
                                removed.append({
                                    'kind': 'gc_trash',
                                    'cleanup_class': cleanup_class,
                                    'target': str(trash_path),
                                    'rel': trash_rel,
                                    'bytes': fresh_tr.allocated,
                                    'reason': 'aged_orphaned_gc_trash',
                                    'meta': {'parent_rel': parent_rel},
                                    'result': 'removed',
                                })
                            else:
                                errors.append(tr_err)
                        finally:
                            os.close(trash_fd)
            finally:
                os.close(sweep_root_fd)

        # Phase 3 (OPT-IN ONLY: --class build-caches | all): Evict kache via CLI and clear idle build caches.
        # Under --class all, Phase 1 + Phase 2 (scraps) ALWAYS finish BEFORE Phase 3 so unlinked build
        # targets drop hardlinks into kache before kache stats/gc runs.
        bc_reclaimable: list[dict] = []
        bc_kept: list[dict] = []
        kache_status = 'present' if any(c.startswith('kache/') for c in present_build_caches) else 'no_kache_store'
        if include_build_caches and cache_root.is_dir():
            real.cache_clear()
            fresh_mounts_bc, fresh_c_refs_bc, mnt_err_bc = _live_docker_protection_snapshot(
                cache_root, docker_bin=docker_bin, require_docker=require_docker,
            )
            if fresh_mounts_bc is None:
                return _abort_result(f'docker_unavailable_before_build_caches_phase: {mnt_err_bc}')
            if failed_or_kept_mounts:
                fresh_mounts_bc = list(fresh_mounts_bc) + [
                    fm for fm in failed_or_kept_mounts if fm not in fresh_mounts_bc
                ]
            if _process_paths is _DEFAULT_PROCESS_PATHS:
                busy_paths_bc, _, unknown_bc = _scan_processes_detailed(cache_root, ignore_self_pid=True)
            else:
                busy_paths_bc, _ = _process_paths(cache_root, ignore_self_pid=True)
                unknown_bc = []
            if unknown_bc:
                sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_bc[:6])
                return _abort_result(
                    f'unreadable_user_processes_before_build_caches_phase: {sample}',
                    unreadable_user_procs=unknown_bc,
                )
            try:
                pins = load_host_pins(cache_root, now_dt, coordinator_pins)
            except (PinError, OSError) as error:
                return _abort_result(f'invalid evidence pin manifest before build_caches phase: {error}')
            bc_reclaimable, bc_kept, bc_warnings, kache_status = _plan_host_build_caches(
                cache_root,
                now_dt=now_dt,
                now=now,
                cutoff=cutoff,
                older_hours=older_hours,
                pins=pins,
                surviving_mounts=fresh_mounts_bc,
                busy_paths=busy_paths_bc,
                ignore_busy_pids=None,
                held_inodes=held_lock_inodes(),
                active_refs=combined_active_refs + fresh_c_refs_bc,
                build_cache_block_reasons=build_cache_block_reasons,
                unknown_partial_procs=unknown_bc,
                explicit_kache_bin=explicit_kache_bin,
                scraps_pending_delete=False,
                no_kache=no_kache,
            )
            warnings.extend(bc_warnings)
            kept_out.extend(bc_kept)

            real_root = real(cache_root)
            try:
                bc_root_fd = os.open(real_root, _ROOT_OPEN_FLAGS)
                bc_root_stat = os.fstat(bc_root_fd)
            except OSError as error:
                return _abort_result(f'cannot open cache root for build_caches ({real_root}): {error}')
            try:
                for bc_item in bc_reclaimable:
                    bc_target = Path(bc_item['target'])
                    if approved_path_set is not None and str(bc_target) not in approved_path_set:
                        kept_out.append({**bc_item, 'reasons': ['not_in_approved_plan']})
                        continue
                    real.cache_clear()
                    try:
                        _verify_root_identity(cache_root, bc_root_fd, bc_root_stat)
                        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
                        _verify_root_identity(cache_root, bc_root_fd, bc_root_stat)
                    except (PinError, OSError) as error:
                        return _abort_result(f'invalid evidence pin manifest mid-build-caches: {error}')

                    # Per-candidate Docker mount + container cmd/env + /proc re-check right before evicting/clearing!
                    cur_mounts, cur_c_refs, cm_err = _live_docker_protection_snapshot(
                        real_root, docker_bin=docker_bin, require_docker=require_docker,
                    )
                    if cur_mounts is None:
                        return _abort_result(f'docker_unavailable_mid_build_caches: {cm_err}')
                    mnt_r = _mount_protection_reason(
                        bc_target, cur_mounts, broad_roots=_broad_mount_roots(real_root), active_only=True,
                    )
                    if not mnt_r and cur_c_refs:
                        active_c_refs = [r for r in cur_c_refs if r.get('container_active') is not False]
                        bc_ref_r = _active_ref_reasons(active_c_refs, full_path=str(bc_target))
                        if bc_ref_r:
                            mnt_r = bc_ref_r[0]
                    if mnt_r:
                        kept_out.append({**bc_item, 'reasons': [f'rechecked:{mnt_r}']})
                        continue
                    bc_ignore_pids = _kache_daemon_pids() if bc_item['kind'] == 'kache' else None
                    proc_busy, proc_unknown = _proc_check_target(
                        bc_target, cache_root=real_root, ignore_pids=bc_ignore_pids,
                    )
                    if proc_unknown:
                        sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in proc_unknown[:4])
                        return _abort_result(
                            f'unreadable_user_processes_mid_build_caches: {sample}',
                            unreadable_user_procs=proc_unknown,
                        )
                    if proc_busy:
                        kept_out.append({**bc_item, 'reasons': [f'rechecked:{proc_busy}']})
                        continue

                    if bc_item['kind'] == 'kache':
                        kache_bin = (bc_item.get('meta') or {}).get('kache_bin')
                        if not kache_bin:
                            errors.append(f'kache binary missing for {bc_target}')
                            continue
                        try:
                            st_k = os.lstat(bc_target)
                            if not stat.S_ISDIR(st_k.st_mode):
                                kept_out.append({**bc_item, 'reasons': ['rechecked:not_a_real_directory']})
                                continue
                            expected_ino = approved_inodes.get(str(bc_target))
                            if expected_ino is not None and (st_k.st_dev, st_k.st_ino) != expected_ino:
                                kept_out.append({**bc_item, 'reasons': ['rechecked:inode_changed_since_plan']})
                                continue
                        except OSError as error:
                            errors.append(f'{bc_target}: {error}')
                            continue

                        max_age_arg = _format_kache_max_age(older_hours)
                        intent_row = {
                            'timestamp_utc': utc_stamp(),
                            'run_id': run_id,
                            'event': 'gc.delete_intent',
                            'phase': 'build_caches',
                            'actor': actor,
                            'actor_source': actor_source,
                            'host': host,
                            'kind': 'kache',
                            'target': str(bc_target),
                            'rel': bc_item['rel'],
                            'bytes': int(bc_item.get('bytes', 0)),
                            'max_age': max_age_arg,
                            'reason': bc_item.get('reason', 'kache_unused_entries_older_than_cutoff'),
                        }
                        try:
                            _write_host_audit(intent_row)
                        except OSError as error:
                            return _abort_result(f'failed writing durable kache intent audit: {error}')

                        k_status = 'evicted'
                        k_err = ''
                        reclaimed_k = 0
                        k_payload: dict = {}
                        try:
                            k_res = subprocess.run(
                                [str(kache_bin), 'gc', '--max-age', max_age_arg, '--json'],
                                capture_output=True, text=True,
                                env={**os.environ, 'KACHE_CACHE_DIR': str(bc_target)},
                                timeout=600,
                            )
                            if k_res.returncode != 0:
                                k_status = 'error'
                                k_err = f'kache_gc_nonzero_exit: exit {k_res.returncode}: {k_res.stderr.strip()}'
                            else:
                                raw_out = k_res.stdout.strip()
                                parsed_k = json.loads(raw_out)
                                if not isinstance(parsed_k, dict):
                                    k_status = 'error'
                                    k_err = f'kache_gc_malformed_json: non-object JSON: {raw_out[:200]}'
                                elif parsed_k.get('success') is False:
                                    k_status = 'error'
                                    k_err = f'kache_gc_reported_failure: {raw_out[:200]}'
                                elif not isinstance(parsed_k.get('disk_bytes_reclaimed'), int) or parsed_k['disk_bytes_reclaimed'] < 0:
                                    k_status = 'error'
                                    k_err = f'kache_gc_missing_reclaimed_bytes: missing disk_bytes_reclaimed: {raw_out[:200]}'
                                else:
                                    k_payload = parsed_k
                                    reclaimed_k = int(parsed_k['disk_bytes_reclaimed'])
                                    k_status = 'evicted' if reclaimed_k > 0 else 'skipped'
                        except subprocess.TimeoutExpired:
                            k_status = 'error'
                            k_err = 'kache_gc_timeout: timed out after 600s'
                        except ValueError as error:
                            k_status = 'error'
                            k_err = f'kache_gc_malformed_json: {error}'
                        except (OSError, subprocess.SubprocessError) as error:
                            k_status = 'error'
                            k_err = f'kache_gc_spawn_error: {error}'

                        result_row = {
                            'timestamp_utc': utc_stamp(),
                            'run_id': run_id,
                            'event': 'gc.delete_result',
                            'phase': 'build_caches',
                            'actor': actor,
                            'actor_source': actor_source,
                            'host': host,
                            'kind': 'kache',
                            'target': str(bc_target),
                            'rel': bc_item['rel'],
                            'bytes': reclaimed_k,
                            'reason': bc_item.get('reason', ''),
                            'result': k_status,
                        }
                        if k_payload:
                            result_row['kache'] = k_payload
                        if k_err:
                            result_row['error'] = k_err
                        try:
                            _write_host_audit(result_row)
                        except OSError as error:
                            return _abort_result(f'failed writing durable kache result audit: {error}')

                        if k_status == 'error':
                            errors.append(k_err)
                        else:
                            removed_build_caches += 1
                            removed_paths += 1
                            reclaimed_alloc += reclaimed_k
                            removed.append({
                                'kind': 'kache',
                                'cleanup_class': 'build-caches',
                                'target': str(bc_target),
                                'rel': bc_item['rel'],
                                'bytes': reclaimed_k,
                                'reason': bc_item.get('reason', ''),
                                'meta': {**(bc_item.get('meta') or {}), 'kache': k_payload},
                                'result': k_status,
                            })
                        continue

                    # Directory build cache (sccache, jit, cargo-home, cargo-home-x86_64, export-cache):
                    # Descriptor-bound clear of directory contents via atomic rename-aside while keeping
                    # the user-owned top dir inode intact (and holding Cargo .package-cache flocks for cargo-home*).
                    bc_name = bc_item['rel']
                    if bc_name not in BUILD_CACHE_DIR_NAMES:
                        errors.append(f'refusing unexpected build_cache name: {bc_name!r}')
                        continue
                    try:
                        bc_fd = _open_dir_nofollow(bc_root_fd, bc_name, context='build_cache', noatime=True)
                    except OSError as error:
                        errors.append(f'{bc_target}: {error}')
                        continue
                    cargo_lock_fds: list[int] = []
                    try:
                        bc_stat = os.fstat(bc_fd)
                        expected_ino = approved_inodes.get(str(bc_target))
                        if expected_ino is not None and (bc_stat.st_dev, bc_stat.st_ino) != expected_ino:
                            kept_out.append({**bc_item, 'reasons': ['rechecked:inode_changed_since_plan']})
                            continue
                        atime_err, atime_lag_secs = _inspect_build_cache_mount_atime(
                            bc_target, st_dev=bc_stat.st_dev,
                        )
                        if atime_err:
                            kept_out.append({**bc_item, 'reasons': [f'rechecked:{atime_err}']})
                            continue
                        is_noatime_fallback = (atime_lag_secs is None)
                        bc_use_atime = not is_noatime_fallback
                        bc_atime_lag = 0.0 if is_noatime_fallback else float(atime_lag_secs)
                        bc_min_hours = (
                            max(float(older_hours), BUILD_CACHE_NOATIME_MIN_AGE_HOURS)
                            if is_noatime_fallback
                            else float(older_hours)
                        )
                        bc_cutoff = min(cutoff, now - bc_min_hours * 3600.0) if is_noatime_fallback else cutoff
                        own_cargo_lock_inodes: set[int] = set()
                        if _is_cargo_home_store(bc_name):
                            cargo_lock_fds, own_cargo_lock_inodes, cargo_lock_reason = (
                                _acquire_cargo_package_cache_locks(
                                    bc_fd, bc_name, expected_dev=bc_stat.st_dev, hold=True,
                                )
                            )
                            if cargo_lock_reason:
                                kept_out.append({**bc_item, 'reasons': [f'rechecked:{cargo_lock_reason}']})
                                continue
                        fresh_bc = Candidate(bc_target, 'build_cache')
                        scan_fd(
                            fresh_bc, bc_cutoff,
                            target_fd=bc_fd, target_stat=bc_stat,
                            stop_early=True, use_atime=bc_use_atime,
                            atime_lag_secs=bc_atime_lag,
                            include_dir_mtime=True,
                        )
                        if fresh_bc.reason:
                            kept_out.append({**bc_item, 'reasons': [f'rechecked:{fresh_bc.reason}']})
                            continue
                        if _is_candidate_recent(
                            fresh_bc, bc_cutoff, use_atime=bc_use_atime, atime_lag_secs=bc_atime_lag,
                        ):
                            kept_out.append({**bc_item, 'reasons': ['rechecked:used_again']})
                            continue
                        if (fresh_bc.inodes & held_lock_inodes()) - own_cargo_lock_inodes:
                            kept_out.append({**bc_item, 'reasons': ['rechecked:holds_locked_file']})
                            continue

                        # Final pre-rename Docker mount + container cmd/env + /proc re-check right AFTER Cargo locks and
                        # scan_fd (which can take seconds on a large idle store) and immediately BEFORE
                        # creating any trash dir or performing the very first rename-aside.
                        real.cache_clear()
                        pre_rename_mounts, pre_rename_c_refs, prm_err = _live_docker_protection_snapshot(
                            real_root, docker_bin=docker_bin, require_docker=require_docker,
                        )
                        if pre_rename_mounts is None:
                            return _abort_result(f'docker_unavailable_mid_build_caches: {prm_err}')
                        prm_r = _mount_protection_reason(
                            bc_target, pre_rename_mounts, broad_roots=_broad_mount_roots(real_root), active_only=True,
                        )
                        if not prm_r and pre_rename_c_refs:
                            active_prm_refs = [r for r in pre_rename_c_refs if r.get('container_active') is not False]
                            prm_ref_r = _active_ref_reasons(active_prm_refs, full_path=str(bc_target))
                            if prm_ref_r:
                                prm_r = prm_ref_r[0]
                        if prm_r:
                            kept_out.append({**bc_item, 'reasons': [f'rechecked:{prm_r}']})
                            continue
                        pre_rename_proc_busy, pre_rename_proc_unknown = _proc_check_target(
                            bc_target, cache_root=real_root, ignore_pids=None,
                        )
                        if pre_rename_proc_unknown:
                            sample = ', '.join(
                                f'{p["pid"]}:{p["comm"]}' for p in pre_rename_proc_unknown[:4]
                            )
                            return _abort_result(
                                f'unreadable_user_processes_mid_build_caches: {sample}',
                                unreadable_user_procs=pre_rename_proc_unknown,
                            )
                        if pre_rename_proc_busy:
                            kept_out.append({**bc_item, 'reasons': [f'rechecked:{pre_rename_proc_busy}']})
                            continue

                        cur_bc = os.lstat(bc_name, dir_fd=bc_root_fd)
                        if not stat.S_ISDIR(cur_bc.st_mode) or not _same_inode(cur_bc, bc_stat):
                            kept_out.append({**bc_item, 'reasons': ['rechecked:entry_replaced_before_deletion']})
                            continue

                        intent_row = {
                            'timestamp_utc': utc_stamp(),
                            'run_id': run_id,
                            'event': 'gc.delete_intent',
                            'phase': 'build_caches',
                            'actor': actor,
                            'actor_source': actor_source,
                            'host': host,
                            'kind': 'build_cache',
                            'target': str(bc_target),
                            'rel': bc_name,
                            'bytes': int(bc_item.get('bytes', 0)),
                            'inode': {'dev': bc_stat.st_dev, 'ino': bc_stat.st_ino},
                            'reason': 'idle_build_cache_unreferenced',
                        }
                        try:
                            _write_host_audit(intent_row)
                        except OSError as error:
                            return _abort_result(f'failed writing durable build_cache intent audit: {error}')

                        bc_status = 'removed'
                        bc_err = ''
                        try:
                            _clear_build_cache_dir_atomic(
                                bc_root_fd,
                                bc_root_stat,
                                bc_fd,
                                bc_stat,
                                bc_name,
                                os.getuid(),
                                release_locks=cargo_lock_fds,
                            )
                        except OSError as error:
                            bc_status = 'error'
                            bc_err = f'{bc_target}: {error}'

                        result_row = {
                            'timestamp_utc': utc_stamp(),
                            'run_id': run_id,
                            'event': 'gc.delete_result',
                            'phase': 'build_caches',
                            'actor': actor,
                            'actor_source': actor_source,
                            'host': host,
                            'kind': 'build_cache',
                            'target': str(bc_target),
                            'rel': bc_name,
                            'bytes': int(bc_item.get('bytes', 0)) if bc_status == 'removed' else 0,
                            'reason': 'idle_build_cache_unreferenced',
                            'result': bc_status,
                        }
                        if bc_err:
                            result_row['error'] = bc_err
                        try:
                            _write_host_audit(result_row)
                        except OSError as error:
                            return _abort_result(f'failed writing durable build_cache result audit: {error}')

                        if bc_status == 'removed':
                            removed_build_caches += 1
                            removed_paths += 1
                            reclaimed_alloc += int(bc_item.get('bytes', 0))
                            removed.append({
                                'kind': 'build_cache',
                                'cleanup_class': 'build-caches',
                                'target': str(bc_target),
                                'rel': bc_name,
                                'bytes': int(bc_item.get('bytes', 0)),
                                'reason': 'idle_build_cache_unreferenced',
                                'meta': bc_item.get('meta') or {},
                                'result': 'removed',
                            })
                        else:
                            errors.append(bc_err)
                    finally:
                        while cargo_lock_fds:
                            lfd = cargo_lock_fds.pop()
                            try:
                                os.close(lfd)
                            except OSError:
                                pass
                        os.close(bc_fd)
            finally:
                os.close(bc_root_fd)

        # Phase 4 (OPT-IN ONLY: --class docker | all): Safe, age-gated (>=48h) unused Docker image
        # & Docker build-cache GC. Always runs AFTER Phase 1 (containers) so images freed by Phase-1
        # container removal can be cleaned in the same pass when --class all is requested, while
        # strictly refusing to remove any image referenced by surviving/failed containers or protected tags.
        docker_reclaimable: list[dict] = []
        docker_kept: list[dict] = []
        if include_docker and docker_present:
            real.cache_clear()
            _, post_dk_containers, post_dk_cerr = _inspect_containers(
                docker_bin=docker_bin, require_docker=require_docker,
            )
            if post_dk_containers is None:
                return _abort_result(f'docker_unavailable_before_docker_phase: {post_dk_cerr}')
            post_dk_images, post_dk_ierr = _inspect_docker_images(
                docker_bin=docker_bin, require_docker=require_docker,
            )
            if post_dk_images is None:
                return _abort_result(f'docker_images_unavailable_before_docker_phase: {post_dk_ierr}')
            if _process_paths is _DEFAULT_PROCESS_PATHS:
                _, _, unknown_dk = _scan_processes_detailed(cache_root, ignore_self_pid=True)
            else:
                _process_paths(cache_root, ignore_self_pid=True)
                unknown_dk = []
            if unknown_dk:
                sample = ', '.join(f'{p["pid"]}:{p["comm"]}' for p in unknown_dk[:6])
                return _abort_result(
                    f'unreadable_user_processes_before_docker_phase: {sample}',
                    unreadable_user_procs=unknown_dk,
                )
            try:
                pins = load_host_pins(cache_root, now_dt, coordinator_pins)
            except (PinError, OSError) as error:
                return _abort_result(f'invalid evidence pin manifest before docker phase: {error}')

            post_dk_container_ids = {c.container_id for c in post_dk_containers}
            surv_dk_containers = list(post_dk_containers)
            for fk_cid in failed_or_kept_cids:
                if fk_cid not in post_dk_container_ids and fk_cid in reclaimable_container_info_by_id:
                    surv_dk_containers.append(reclaimable_container_info_by_id[fk_cid])
            post_dk_refs = _extract_container_broad_mount_refs(surv_dk_containers, cache_root)
            unique_by_id_dk, bc_df_dk = _inspect_docker_df(docker_bin=docker_bin)
            docker_reclaimable, docker_kept, dk_warnings = _plan_host_docker_gc(
                now=now,
                older_hours=older_hours,
                containers=surv_dk_containers,
                surviving_containers=surv_dk_containers,
                reclaimable_container_infos=[],
                images=post_dk_images,
                unique_size_by_id=unique_by_id_dk,
                build_cache_df=bc_df_dk,
                active_refs=combined_active_refs + post_dk_refs,
                pins=pins,
                build_cache_block_reasons=build_cache_block_reasons,
                unknown_partial_procs=unknown_dk,
                current_dev_toolchain=current_dev_toolchain,
                current_base_digests=current_base_digests,
                current_release_tag=current_release_tag,
                wip_liveness_block_reasons=wip_liveness_block_reasons,
                wip_liveness_blocks=wip_liveness_blocks,
                live_pids=live_pids,
                controller_wip_sh_active=controller_wip_sh_active,
                fail_closed_live_pids=is_remote,
                open_item_ids=open_item_ids,
            )
            warnings.extend(dk_warnings)
            kept_out.extend(docker_kept)

            plan_in_active = (
                approved_container_ids is not None
                or approved_paths is not None
                or approved_image_ids is not None
                or approved_image_tags is not None
                or approved_docker_build_cache is not None
            )
            approved_img_set = (
                {_normalize_image_id(x) for x in approved_image_ids if isinstance(x, str) and x}
                if approved_image_ids is not None
                else (set() if plan_in_active else None)
            )
            approved_tag_map = (
                dict(approved_image_tags)
                if approved_image_tags is not None
                else ({} if plan_in_active else None)
            )
            untagged_by_img_id: dict[str, set[str]] = {}
            base_digests_set_dk = {_normalize_image_id(d) for d in current_base_digests if d}
            newest_release_by_repo_dk: dict[str, tuple[int, int, int]] = {}
            newest_created_by_repo_dk: dict[str, float] = {}
            docker_older_hours_dk = max(float(older_hours), DOCKER_GC_MIN_AGE_HOURS)
            docker_cutoff_dk = now - docker_older_hours_dk * 3600.0
            for img_rec in post_dk_images:
                img_cts_r = _parse_docker_ts(img_rec.get('Created'))
                for full_tag in (img_rec.get('RepoTags') or ()):
                    if not isinstance(full_tag, str) or full_tag == '<none>:<none>':
                        continue
                    repo_r, tag_r = _split_image_repo_tag(full_tag)
                    if img_cts_r > newest_created_by_repo_dk.get(repo_r, 0.0):
                        newest_created_by_repo_dk[repo_r] = img_cts_r
                    if repo_r in _CUTEAFD_RELEASE_REPOS:
                        ver_r = _parse_semver_tag(tag_r)
                        if ver_r is not None:
                            prev_r = newest_release_by_repo_dk.get(repo_r)
                            if prev_r is None or ver_r > prev_r:
                                newest_release_by_repo_dk[repo_r] = ver_r

            step4_recl_by_img: dict[str, set[str]] = {}
            for rc in reclaimable_container_infos:
                rnid = _normalize_image_id(rc.image_id)
                if rnid:
                    step4_recl_by_img.setdefault(rnid, set()).add(rc.container_id)
                if rc.image_ref:
                    rnref = _normalize_image_id(rc.image_ref)
                    if rnref:
                        step4_recl_by_img.setdefault(rnref, set()).add(rc.container_id)

            # G4: Always process `docker_image_tag` alias untags BEFORE `docker_image` removals so
            # stale multi-tag images with dead `:pinned-<sha>-<dead_pid>` tags drop cleanly to 1 tag.
            ordered_docker_reclaimable = (
                [d for d in docker_reclaimable if d.get('kind') == 'docker_image_tag']
                + [d for d in docker_reclaimable if d.get('kind') != 'docker_image_tag']
            )
            for d_item in ordered_docker_reclaimable:
                dkind = d_item.get('kind')
                if dkind == 'docker_image_tag':
                    full_tag = str(d_item.get('target') or '').strip()
                    img_id = _normalize_image_id(str(d_item.get('id') or (d_item.get('meta') or {}).get('image_id') or ''))
                    if approved_tag_map is not None:
                        if full_tag not in approved_tag_map or approved_tag_map[full_tag] != img_id:
                            kept_out.append({**d_item, 'reasons': ['not_in_approved_plan']})
                            continue
                    try:
                        real.cache_clear()
                        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
                    except (PinError, OSError) as error:
                        return _abort_result(f'invalid evidence pin manifest mid-docker-tag-phase: {error}')

                    tag_re_reasons: list[str] = []
                    if controller_wip_sh_active:
                        tag_re_reasons.append('protected_active_wip_sh_on_controller')
                    if is_remote and live_pids is None:
                        tag_re_reasons.append('protected_controller_live_pids_unavailable')
                    is_dead_pin_now, pin_pid_now = _is_dead_pinned_dev_tag(
                        full_tag,
                        live_pids,
                        controller_wip_sh_active=controller_wip_sh_active,
                        fail_closed_if_none=is_remote,
                    )
                    if not is_dead_pin_now:
                        tag_re_reasons.append(f'pinned_dev_tag_pid_alive:{pin_pid_now}')
                    live_img_t, img_t_err = _inspect_single_docker_image(img_id, docker_bin=docker_bin)
                    if img_t_err == 'gone':
                        continue
                    if live_img_t is None:
                        return _abort_result(f'docker_image_inspect_mid_run: {img_t_err}')
                    live_tags_t = [
                        str(t) for t in (live_img_t.get('RepoTags') or ())
                        if isinstance(t, str) and t and t != '<none>:<none>'
                    ]
                    live_digests_t = [
                        str(d) for d in (live_img_t.get('RepoDigests') or ())
                        if isinstance(d, str) and d
                    ]
                    if full_tag not in live_tags_t:
                        continue
                    # Strict alias-only invariant: NEVER untag the sole remaining tag on an image!
                    if len(live_tags_t) < 2:
                        tag_re_reasons.append('untag_requires_at_least_two_tags')
                    # Honor all image-level protections (age >= 48h, base/unmanaged digest, active refs, pins, containers).
                    live_t_cts = _parse_docker_ts(live_img_t.get('Created'))
                    if live_t_cts <= 0:
                        tag_re_reasons.append('unparseable_image_timestamp')
                    elif live_t_cts >= docker_cutoff_dk:
                        tag_re_reasons.append(f'within_docker_grace_window:min_{docker_older_hours_dk:g}h')
                    live_t_cfg = live_img_t.get('Config') if isinstance(live_img_t.get('Config'), dict) else {}
                    live_t_labels = live_t_cfg.get('Labels') if isinstance(live_t_cfg.get('Labels'), dict) else {}
                    _, live_t_prot = _classify_docker_image_tags(
                        img_id,
                        live_tags_t,
                        live_digests_t,
                        current_dev_toolchain=current_dev_toolchain,
                        current_base_digests=base_digests_set_dk,
                        current_release_tag=current_release_tag,
                        newest_release_by_repo=newest_release_by_repo_dk,
                        live_pids=live_pids,
                        controller_wip_sh_active=controller_wip_sh_active,
                        fail_closed_live_pids=is_remote,
                        img_labels=live_t_labels,
                        created_ts=live_t_cts,
                        now=now,
                        older_hours=docker_older_hours_dk,
                        newest_created_by_repo=newest_created_by_repo_dk,
                        open_item_ids=open_item_ids,
                    )
                    for tp in live_t_prot:
                        if tp.startswith(('protected_base_image', 'unmanaged_')):
                            tag_re_reasons.append(tp)
                    live_t_bpids = _active_docker_build_pids()
                    if live_t_bpids:
                        tag_re_reasons.append(f'active_docker_build_process:{",".join(live_t_bpids[:4])}')
                    tag_re_reasons.extend(
                        _image_matches_active_refs(img_id, live_tags_t, live_digests_t, combined_active_refs + post_dk_refs)
                    )
                    hex_t = img_id.removeprefix('sha256:')
                    for pin in pins:
                        hay_t = f'{pin.rel} {pin.reason}'
                        if (hex_t and hex_t[:12] in hay_t) or any(t in hay_t for t in live_tags_t):
                            tag_re_reasons.append(f'evidence_pin:{pin.owner}')
                            break
                    _, cur_ctrs_t, cur_ctrs_t_err = _inspect_containers(
                        docker_bin=docker_bin, require_docker=require_docker,
                    )
                    if cur_ctrs_t is None:
                        return _abort_result(f'docker_unavailable_mid_docker_tag_phase: {cur_ctrs_t_err}')
                    ctrs_using_img_t: list[str] = []
                    for cur_ct in cur_ctrs_t:
                        ct_nid = _normalize_image_id(cur_ct.image_id)
                        ct_ref_hex = cur_ct.image_ref.lower().removeprefix('sha256:') if cur_ct.image_ref else ''
                        if (
                            ct_nid == img_id
                            or (cur_ct.image_ref and (cur_ct.image_ref in live_tags_t or cur_ct.image_ref in live_digests_t))
                            or (hex_t and len(ct_ref_hex) >= 12 and hex_t.startswith(ct_ref_hex))
                        ):
                            ctrs_using_img_t.append(cur_ct.name)
                    if ctrs_using_img_t:
                        tag_re_reasons.append(f'used_by_container:{",".join(sorted(set(ctrs_using_img_t)))}')
                    if tag_re_reasons:
                        kept_out.append({
                            **d_item,
                            'reasons': [f'rechecked:{r}' for r in list(dict.fromkeys(tag_re_reasons))],
                        })
                        continue

                    intent_row = {
                        'timestamp_utc': utc_stamp(),
                        'run_id': run_id,
                        'event': 'gc.delete_intent',
                        'phase': 'docker',
                        'actor': actor,
                        'actor_source': actor_source,
                        'host': host,
                        'kind': 'docker_image_tag',
                        'image_id': img_id,
                        'rm_target': full_tag,
                        'no_prune': True,
                        'target': full_tag,
                        'bytes': 0,
                        'reason': d_item.get('reason', ''),
                    }
                    try:
                        _write_host_audit(intent_row)
                    except OSError as error:
                        return _abort_result(f'failed writing durable docker_image_tag intent audit: {error}')

                    tg_status = 'removed'
                    tg_err = ''
                    try:
                        tg_res = subprocess.run(
                            [docker_bin, 'image', 'rm', '--no-prune', full_tag],
                            capture_output=True, text=True, timeout=60,
                        )
                        if tg_res.returncode != 0:
                            stderr_tg = (tg_res.stderr or '').strip()
                            if 'no such image' in stderr_tg.lower():
                                tg_status = 'skipped'
                            else:
                                tg_status = 'error'
                                tg_err = f'docker image rm --no-prune {full_tag} failed: {stderr_tg}'
                    except (OSError, subprocess.SubprocessError) as error:
                        tg_status = 'error'
                        tg_err = f'docker image rm --no-prune {full_tag} failed: {error}'

                    result_row = {
                        'timestamp_utc': utc_stamp(),
                        'run_id': run_id,
                        'event': 'gc.delete_result',
                        'phase': 'docker',
                        'actor': actor,
                        'actor_source': actor_source,
                        'host': host,
                        'kind': 'docker_image_tag',
                        'image_id': img_id,
                        'rm_target': full_tag,
                        'no_prune': True,
                        'target': full_tag,
                        'bytes': 0,
                        'reason': d_item.get('reason', ''),
                        'result': tg_status,
                    }
                    if tg_err:
                        result_row['error'] = tg_err
                    try:
                        _write_host_audit(result_row)
                    except OSError as error:
                        return _abort_result(f'failed writing durable docker_image_tag result audit: {error}')

                    if tg_status == 'removed':
                        untagged_by_img_id.setdefault(img_id, set()).add(full_tag)
                        removed.append({**d_item, 'result': 'removed'})
                    elif tg_status == 'error':
                        errors.append(tg_err)
                    continue

                if dkind == 'docker_image':
                    img_id = _normalize_image_id(str(d_item.get('id') or ''))
                    if approved_img_set is not None and img_id not in approved_img_set:
                        kept_out.append({**d_item, 'reasons': ['not_in_approved_plan']})
                        continue
                    req_img_deps = sorted(
                        set(approved_image_deps.get(img_id, ()))
                        | set(step4_recl_by_img.get(img_id, ()))
                    )
                    if req_img_deps:
                        unremoved_dep = ''
                        for dep_cid in req_img_deps:
                            dep_ok = (
                                dep_cid not in failed_or_kept_cids
                                and dep_cid not in post_dk_container_ids
                                and (
                                    dep_cid in removed_cids
                                    or dep_cid in gone_cids
                                    or dep_cid not in initial_container_ids
                                )
                            )
                            if not dep_ok:
                                unremoved_dep = dep_cid
                                break
                        if unremoved_dep:
                            kept_out.append({
                                **d_item,
                                'reasons': [f'rechecked:dependent_container_not_removed:{unremoved_dep[:12]}'],
                            })
                            continue
                    try:
                        real.cache_clear()
                        pins = load_host_pins(cache_root, now_dt, coordinator_pins)
                    except (PinError, OSError) as error:
                        return _abort_result(f'invalid evidence pin manifest mid-docker-phase: {error}')

                    # Targeted live re-inspect right before `docker image rm` to catch concurrent
                    # `:latest`/release re-tags or newly created containers referencing this image.
                    live_img, img_err = _inspect_single_docker_image(img_id, docker_bin=docker_bin)
                    if img_err == 'gone':
                        continue
                    if live_img is None:
                        return _abort_result(f'docker_image_inspect_mid_run: {img_err}')
                    live_tags = [
                        str(t) for t in (live_img.get('RepoTags') or ())
                        if isinstance(t, str) and t and t != '<none>:<none>'
                    ]
                    live_digests = [
                        str(d) for d in (live_img.get('RepoDigests') or ())
                        if isinstance(d, str) and d
                    ]
                    re_reasons: list[str] = []
                    if not live_tags:
                        re_reasons.append('dangling_requires_writer_exclusion')
                    live_cfg_dk = live_img.get('Config') if isinstance(live_img.get('Config'), dict) else {}
                    live_labels_dk = live_cfg_dk.get('Labels') if isinstance(live_cfg_dk.get('Labels'), dict) else {}
                    live_cts_dk = _parse_docker_ts(live_img.get('Created'))
                    stale_r, prot_r = _classify_docker_image_tags(
                        img_id,
                        live_tags,
                        live_digests,
                        current_dev_toolchain=current_dev_toolchain,
                        current_base_digests=base_digests_set_dk,
                        current_release_tag=current_release_tag,
                        newest_release_by_repo=newest_release_by_repo_dk,
                        live_pids=live_pids,
                        controller_wip_sh_active=controller_wip_sh_active,
                        fail_closed_live_pids=is_remote,
                        img_labels=live_labels_dk,
                        created_ts=live_cts_dk,
                        now=now,
                        older_hours=docker_older_hours_dk,
                        newest_created_by_repo=newest_created_by_repo_dk,
                        open_item_ids=open_item_ids,
                    )
                    re_reasons.extend(prot_r)
                    if not stale_r and not re_reasons:
                        re_reasons.append('unmanaged_non_cuteafd_image')
                    # Verify exact RepoTags/RepoDigests still match the approved plan's meta (and
                    # Docker-phase snapshot, minus any dead `:pinned-*` tags untagged in this same
                    # Phase-4 pass) so ANY newly attached or mutated tag/digest fails safe.
                    removed_tags_this_run = untagged_by_img_id.get(img_id, set())
                    step_meta = d_item.get('meta') or {}
                    step_tags = frozenset(
                        str(t) for t in (step_meta.get('repo_tags') or ())
                        if isinstance(t, str) and t and t != '<none>:<none>'
                    ) - removed_tags_this_run
                    step_digests = frozenset(
                        str(d) for d in (step_meta.get('repo_digests') or ())
                        if isinstance(d, str) and d
                    )
                    live_tag_set = frozenset(live_tags)
                    live_digest_set = frozenset(live_digests)
                    expected_refs = approved_image_refs.get(img_id)
                    if expected_refs is not None:
                        plan_tags_raw, plan_digests = expected_refs
                        plan_tags = plan_tags_raw - removed_tags_this_run
                        if not plan_tags:
                            re_reasons.append('dangling_requires_writer_exclusion')
                        if live_tag_set != plan_tags:
                            added_t = sorted(live_tag_set - plan_tags)
                            suffix_t = f':{",".join(added_t[:3])}' if added_t else ''
                            re_reasons.append(f'image_tags_changed_since_plan{suffix_t}')
                        if live_digest_set != plan_digests:
                            added_d = sorted(live_digest_set - plan_digests)
                            suffix_d = f':{",".join(added_d[:3])}' if added_d else ''
                            re_reasons.append(f'image_digests_changed_since_plan{suffix_d}')
                    if not step_tags:
                        re_reasons.append('dangling_requires_writer_exclusion')
                    if live_tag_set != step_tags:
                        added_st = sorted(live_tag_set - step_tags)
                        suffix_st = f':{",".join(added_st[:3])}' if added_st else ''
                        re_reasons.append(f'image_tags_changed_mid_run{suffix_st}')
                    if live_digest_set != step_digests:
                        added_sd = sorted(live_digest_set - step_digests)
                        suffix_sd = f':{",".join(added_sd[:3])}' if added_sd else ''
                        re_reasons.append(f'image_digests_changed_mid_run{suffix_sd}')
                    live_img_bpids = _active_docker_build_pids()
                    if live_img_bpids:
                        re_reasons.append(f'active_docker_build_process:{",".join(live_img_bpids[:4])}')
                    re_reasons.extend(
                        _image_matches_active_refs(img_id, live_tags, live_digests, combined_active_refs + post_dk_refs)
                    )
                    hex_p = img_id.removeprefix('sha256:')
                    for pin in pins:
                        hay = f'{pin.rel} {pin.reason}'
                        if (hex_p and hex_p[:12] in hay) or any(t in hay for t in live_tags):
                            re_reasons.append(f'evidence_pin:{pin.owner}')
                            break
                    _, cur_ctrs_dk, cur_ctrs_err = _inspect_containers(
                        docker_bin=docker_bin, require_docker=require_docker,
                    )
                    if cur_ctrs_dk is None:
                        return _abort_result(f'docker_unavailable_mid_docker_phase: {cur_ctrs_err}')
                    live_using: list[str] = []
                    for cur_c in cur_ctrs_dk:
                        c_nid = _normalize_image_id(cur_c.image_id)
                        c_ref_hex = cur_c.image_ref.lower().removeprefix('sha256:') if cur_c.image_ref else ''
                        if (
                            c_nid == img_id
                            or (cur_c.image_ref and (cur_c.image_ref in live_tags or cur_c.image_ref in live_digests))
                            or (hex_p and len(c_ref_hex) >= 12 and hex_p.startswith(c_ref_hex))
                        ):
                            live_using.append(cur_c.name)
                    if live_using:
                        re_reasons.append(f'used_by_container:{",".join(sorted(set(live_using)))}')
                    if re_reasons:
                        kept_out.append({
                            **d_item,
                            'reasons': [f'rechecked:{r}' for r in list(dict.fromkeys(re_reasons))],
                        })
                        continue

                    # NEVER pass `-f` and NEVER delete by mutable tag name: always delete by the
                    # approved immutable image ID with `--no-prune`, and ONLY when `len(live_tags) >= 1`.
                    # - Deleting by immutable ID cannot untag a different image if a tag moved, and
                    #   `--no-prune` prevents implicitly pruning unapproved parent layers.
                    # - Dangling (`len(live_tags) == 0`) images are deferred
                    #   (`dangling_requires_writer_exclusion`): absent Docker daemon writer exclusion
                    #   or conditional delete, a standalone `docker tag` attaching a sole `:latest`
                    #   tag during `gc.delete_intent` would be removed by non-forced
                    #   `docker image rm --no-prune <id>` (Moby `daemon/images/image_delete.go`).
                    # - For tagged images (`len(live_tags) >= 1`), non-forced `docker image rm <id>`
                    #   refuses deletion if a second tag is concurrently attached (even during the
                    #   `gc.delete_intent` audit write or within the same repository:
                    #   `conflict: ... image is referenced in multiple repositories`), which
                    #   `_classify_docker_image_rm_conflict` maps to an audited skip.
                    if len(live_tags) < 1:
                        kept_out.append({
                            **d_item,
                            'reasons': ['rechecked:dangling_requires_writer_exclusion'],
                        })
                        continue
                    rm_cmd = [docker_bin, 'image', 'rm', '--no-prune', img_id]
                    intent_row = {
                        'timestamp_utc': utc_stamp(),
                        'run_id': run_id,
                        'event': 'gc.delete_intent',
                        'phase': 'docker',
                        'actor': actor,
                        'actor_source': actor_source,
                        'host': host,
                        'kind': 'docker_image',
                        'image_id': img_id,
                        'rm_target': img_id,
                        'no_prune': True,
                        'repo_tags': live_tags,
                        'target': d_item['target'],
                        'bytes': int(d_item.get('bytes', 0)),
                        'reason': d_item.get('reason', ''),
                    }
                    try:
                        _write_host_audit(intent_row)
                    except OSError as error:
                        return _abort_result(f'failed writing durable docker_image intent audit: {error}')

                    dk_status = 'removed'
                    dk_err = ''
                    dk_skip_reason = ''
                    dk_detail = ''
                    try:
                        rm_res = subprocess.run(
                            rm_cmd,
                            capture_output=True, text=True, timeout=120,
                        )
                        if rm_res.returncode != 0:
                            stderr_clean = (rm_res.stderr or '').strip()
                            conflict_reason = _classify_docker_image_rm_conflict(stderr_clean)
                            if conflict_reason is not None:
                                dk_status = 'skipped'
                                dk_skip_reason = conflict_reason
                                dk_detail = stderr_clean
                            elif 'no such image' in stderr_clean.lower():
                                dk_status = 'skipped'
                                dk_skip_reason = 'docker_image_already_gone'
                                dk_detail = stderr_clean
                            else:
                                dk_status = 'error'
                                dk_err = f'docker image rm --no-prune {d_item["target"]} ({img_id[:19]}) failed: {stderr_clean}'
                    except (OSError, subprocess.SubprocessError) as error:
                        dk_status = 'error'
                        dk_err = f'docker image rm --no-prune {d_item["target"]} failed: {error}'

                    est_b = int(d_item.get('bytes', 0))
                    result_row = {
                        'timestamp_utc': utc_stamp(),
                        'run_id': run_id,
                        'event': 'gc.delete_result',
                        'phase': 'docker',
                        'actor': actor,
                        'actor_source': actor_source,
                        'host': host,
                        'kind': 'docker_image',
                        'image_id': img_id,
                        'rm_target': img_id,
                        'no_prune': True,
                        'repo_tags': live_tags,
                        'target': d_item['target'],
                        'bytes': est_b if dk_status == 'removed' else 0,
                        'reason': d_item.get('reason', ''),
                        'result': dk_status,
                    }
                    if dk_skip_reason:
                        result_row['skip_reason'] = dk_skip_reason
                    if dk_detail:
                        result_row['detail'] = dk_detail
                    if dk_err:
                        result_row['error'] = dk_err
                    try:
                        _write_host_audit(result_row)
                    except OSError as error:
                        return _abort_result(f'failed writing durable docker_image result audit: {error}')

                    if dk_status == 'removed':
                        removed_docker_images += 1
                        reclaimed_docker_bytes += est_b
                        reclaimed_alloc += est_b
                        out_meta = dict(d_item.get('meta') or {})
                        if req_img_deps:
                            out_meta['unlocked_by_container_ids'] = req_img_deps
                        removed.append({**d_item, 'meta': out_meta, 'result': 'removed'})
                    elif dk_status == 'skipped':
                        if dk_skip_reason != 'docker_image_already_gone':
                            kept_out.append({
                                **d_item,
                                'reasons': [dk_skip_reason],
                            })
                    else:
                        errors.append(dk_err)

                elif dkind == 'docker_build_cache':
                    if plan_in_active and not approved_docker_build_cache:
                        kept_out.append({**d_item, 'reasons': ['not_in_approved_plan']})
                        continue
                    live_bpids = _active_docker_build_pids()
                    if live_bpids:
                        kept_out.append({
                            **d_item,
                            'reasons': [f'rechecked:active_docker_build_process:{",".join(live_bpids[:4])}'],
                        })
                        continue
                    raw_until = (d_item.get('meta') or {}).get('until_hours')
                    parsed_until = int(DOCKER_GC_MIN_AGE_HOURS)
                    if (
                        isinstance(raw_until, (int, float))
                        and not isinstance(raw_until, bool)
                        and math.isfinite(float(raw_until))
                    ):
                        parsed_until = int(min(float(raw_until), float(DOCKER_GC_MAX_UNTIL_HOURS)))
                    until_hours = min(
                        DOCKER_GC_MAX_UNTIL_HOURS,
                        max(int(DOCKER_GC_MIN_AGE_HOURS), parsed_until),
                    )
                    intent_row = {
                        'timestamp_utc': utc_stamp(),
                        'run_id': run_id,
                        'event': 'gc.delete_intent',
                        'phase': 'docker',
                        'actor': actor,
                        'actor_source': actor_source,
                        'host': host,
                        'kind': 'docker_build_cache',
                        'target': 'docker:build-cache',
                        'until_hours': until_hours,
                        'bytes': int(d_item.get('bytes', 0)),
                        'reason': d_item.get('reason', f'docker_build_cache_older_than_{until_hours}h'),
                    }
                    try:
                        _write_host_audit(intent_row)
                    except OSError as error:
                        return _abort_result(f'failed writing durable docker_build_cache intent audit: {error}')

                    bp_status = 'removed'
                    bp_err = ''
                    reclaimed_bp = 0
                    try:
                        bp_res = subprocess.run(
                            [docker_bin, 'builder', 'prune', '-f', '--filter', f'until={until_hours}h'],
                            capture_output=True, text=True, timeout=600,
                        )
                        if bp_res.returncode != 0:
                            bp_status = 'error'
                            bp_err = f'docker builder prune exited {bp_res.returncode}: {bp_res.stderr.strip()}'
                        else:
                            m_rec = _DOCKER_RECLAIMED_LINE_RE.search(bp_res.stdout or '')
                            if m_rec is not None:
                                reclaimed_bp = _parse_docker_size_bytes(m_rec.group(1))
                    except (OSError, subprocess.SubprocessError) as error:
                        bp_status = 'error'
                        bp_err = f'docker builder prune failed: {error}'

                    result_row = {
                        'timestamp_utc': utc_stamp(),
                        'run_id': run_id,
                        'event': 'gc.delete_result',
                        'phase': 'docker',
                        'actor': actor,
                        'actor_source': actor_source,
                        'host': host,
                        'kind': 'docker_build_cache',
                        'target': 'docker:build-cache',
                        'until_hours': until_hours,
                        'bytes': reclaimed_bp if bp_status == 'removed' else 0,
                        'reason': d_item.get('reason', f'docker_build_cache_older_than_{until_hours}h'),
                        'result': bp_status,
                    }
                    if bp_err:
                        result_row['error'] = bp_err
                    try:
                        _write_host_audit(result_row)
                    except OSError as error:
                        return _abort_result(f'failed writing durable docker_build_cache result audit: {error}')

                    if bp_status == 'removed':
                        reclaimed_docker_bytes += reclaimed_bp
                        reclaimed_alloc += reclaimed_bp
                        removed.append({
                            **d_item,
                            'bytes': reclaimed_bp,
                            'result': 'removed',
                        })
                    else:
                        errors.append(bp_err)

        if include_scraps:
            warnings.extend(_stale_wip_container_warnings(kept_containers, cache_root))
        reclaimable_docker_images_apply = sum(1 for d in docker_reclaimable if d.get('kind') == 'docker_image')
        reclaimable_docker_bytes_apply = sum(int(d.get('bytes', 0)) for d in docker_reclaimable)
        free_after = _free_bytes_safe(cache_root) if cache_root.is_dir() else 0
        freed_df = max(0, free_after - free_before)
        return {
            'host': host,
            'role': role,
            'status': 'ok' if not errors else 'partial_error',
            'exit_code': 1 if errors else 0,
            'cleanup_class': cleanup_class,
            'applicable_classes': applicable_classes,
            'present_build_caches': present_build_caches,
            'present_wip_instances': _collect_present_wip_instances(
                cache_root, post_containers, legacy_cache_root=legacy_cache_root,
            ),
            'kache_status': kache_status,
            'cache_root': str(real(cache_root)) if cache_root.exists() else str(cache_root),
            'docker_present': docker_present,
            'partial_procs': partial_procs,
            'unreadable_user_procs': unknown_partial_procs,
            'placement_current_targets': placement_current,
            'frozen_usage': _frozen_usage(cache_root, warnings.append),
            'protected_serving_containers': protected_serving,
            'warnings': warnings,
            'remote_script_scan_failures': remote_script_scan_failures,
            'candidates': [],
            'kept': _attach_reason_keys(kept_out),
            'removed': removed,
            'errors': errors,
            'host_audit_rows': host_audit_rows,
            'totals': {
                'reclaimable_containers': len(reclaimable_containers),
                'reclaimable_paths': len(fs_reclaimable) + len(bc_reclaimable) + trash_reclaimable_count,
                'reclaimable_build_caches': len(bc_reclaimable),
                'reclaimable_docker_images': reclaimable_docker_images_apply,
                'reclaimable_docker_bytes': reclaimable_docker_bytes_apply,
                'reclaimable_bytes': (
                    sum(c.allocated for c in fs_reclaimable)
                    + sum(int(b.get('bytes', 0)) for b in bc_reclaimable)
                    + reclaimable_docker_bytes_apply
                    + trash_reclaimable_bytes
                ),
                'kept_containers': len(kept_containers),
                'kept_paths': len(fs_kept) + len(bc_kept) + trash_kept_count,
                'kept_docker_images': sum(1 for d in kept_out if d.get('kind') == 'docker_image'),
                'kept_bytes': sum(int(k.get('bytes', 0)) for k in kept_out),
                'removed_containers': removed_containers,
                'removed_paths': removed_paths,
                'removed_build_caches': removed_build_caches,
                'removed_docker_images': removed_docker_images,
                'reclaimed_docker_bytes': reclaimed_docker_bytes,
                'reclaimed_bytes_allocated': reclaimed_alloc,
                'reclaimed_bytes_df': freed_df,
            },
        }
    except KeyboardInterrupt:
        try:
            _write_host_audit({
                'timestamp_utc': utc_stamp(),
                'run_id': run_id,
                'event': 'gc.host_apply_interrupted',
                'actor': actor,
                'actor_source': actor_source,
                'host': host,
                'removed_containers': removed_containers,
                'removed_paths': removed_paths,
            })
        except OSError:
            pass
        raise
    except OSError as error:
        return _abort_result(f'unexpected OSError during apply: {error}')
    finally:
        if work_lock_file is not None:
            work_lock_file.close()
        if lock_file is not None:
            lock_file.close()


def run_cli_payload(payload: dict) -> None:
    result = run_host_agent(payload)
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()


if __name__ == '__main__':
    raw = sys.stdin.read()
    run_cli_payload(json.loads(raw))
