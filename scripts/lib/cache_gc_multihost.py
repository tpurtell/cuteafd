"""Multi-host fail-closed orchestration for scripts/dev/cache-gc (Item #584).

Coordinates read-only ``--plan`` (default) and explicit ``--apply`` (optionally
constrained to a reviewed ``--plan-in FILE``) across every CuteAFD build host
(``raptor``, ``maxq``, LAN build seeds ``kakapo`` / ``cassowary``, and serving
Sparks ``ostrich`` .. ``moa``) with:

- PeerSwarm SQLite read-only liveness cross-checks (``jobs``, ``resource_tickets``,
  and active ``items``/``merges``/``reviews``/``subagents`` — failing closed on
  missing columns, malformed JSON, or busy/unreadable DBs);
- Zero-SSH fail-closed skip of any host covered by a held OR queued
  ``--exclusive`` ticket (#580), including conservative fail-closed on unmapped
  exclusive tickets;
- Per-host shared PeerSwarm lease acquisition (``peerswarm resource hold --wait 0``)
  for the duration of each host session, released immediately on completion;
- Live coordinator driver-process scanning (``wip-cards.py``, ``build-process.py``,
  ``wip.sh``, ``run.sh``) and active ``systemd --user`` ``peerswarm-cuteafd-*``
  units shipped globally to all hosts;
- Coordinator + per-host ``evidence-pins.json`` enforcement and per-host
  ``placement-inputs/current`` / ``v4-placement-inputs/current`` + ``INPUTS.json``
  fail-closed validation;
- Per-delete host-side fsynced intent+result audit rows + immediate per-host
  fsynced coordinator audit persistence, abort/signal safety, and configurable
  ``--apply-timeout`` (timeout during ``--apply`` marks ``apply_timeout_deletions_unknown``,
  exit code 2).
"""
from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
import datetime as dt
import getpass
import hashlib
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shlex
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib

import cache_gc_host_agent as host_agent

LivenessError = host_agent.LivenessError

HOST_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')
ACTOR_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
SESSION_ID_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$')
RESOURCE_LOCK_RE = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$')
REQUIRED_LOCKS_ENV = 'CACHE_GC_REQUIRED_LOCKS'
SYSTEMD_UNIT_SLUG_RE = re.compile(
    r'^peerswarm-cuteafd-(.+?)(?:-\d{8}-\d{6}-r\d+-[0-9a-f]+)?\.(?:service|timer)$'
)
REPOSITORY = 'tpurtell/cuteafd'
DEFAULT_OLDER_THAN_HOURS = 24.0
DEFAULT_KEEP_NEWEST_PLACEMENTS = 10
DEFAULT_SSH_CONNECT_TIMEOUT = 8
DEFAULT_PLAN_TIMEOUT = 900
DEFAULT_APPLY_TIMEOUT = 1800
DEFAULT_PLAN_MAX_AGE_MINUTES = 60.0
DEFAULT_LEGACY_CACHE_ROOT = '~/.cache/cuteafd'
DEFAULT_REMOTE_TMP_ROOT = '/tmp'
DEFAULT_REMOTE_VAR_TMP_ROOT = '/var/tmp'
WIP_SLOT_MIN_RECENT_SECS = 24.0 * 3600.0
CLOSED_ITEM_STATUSES = frozenset({'done', 'closed', 'cancelled'})
_CLOSED_WORKTREE_STATUSES = CLOSED_ITEM_STATUSES | frozenset({'removed', 'deleted', 'pruned'})
_PROTECTED_WORKTREE_BINDING_NAMES = frozenset({
    '.', '..', 'dev', 'main', 'master', 'head', 'origin', 'upstream',
    'work', 'tasks', 'peers', 'cuteafd', 'peerswarm', 'peerswarm.state',
    'cute-worktrees', 'worktrees', 'caches', 'builds', 'scratch', 'tmp',
})


def _binding_basename_from_branch(raw_branch: object) -> str:
    """Extract the verified leaf directory basename from a PeerSwarm Git branch name."""
    if not isinstance(raw_branch, str):
        return ''
    text = raw_branch.strip()
    if not text:
        return ''
    if text.startswith('refs/heads/'):
        text = text[len('refs/heads/'):]
    elif text.startswith('refs/remotes/'):
        text = text[len('refs/remotes/'):]
    text = text.rstrip('/')
    if not text:
        return ''
    leaf = text.rsplit('/', 1)[-1].strip()
    if (
        not leaf
        or '/' in leaf
        or '\\' in leaf
        or '\x00' in leaf
        or leaf.startswith('.')
        or leaf.lower() in _PROTECTED_WORKTREE_BINDING_NAMES
    ):
        return ''
    return leaf


def _binding_basename_from_path(raw_path: object) -> str:
    """Extract the verified directory basename from a PeerSwarm worktree/task path."""
    if not isinstance(raw_path, str):
        return ''
    text = raw_path.strip().rstrip('/')
    if not text:
        return ''
    leaf = os.path.basename(os.path.normpath(text)).strip()
    if (
        not leaf
        or '/' in leaf
        or '\\' in leaf
        or '\x00' in leaf
        or leaf.startswith('.')
        or leaf.lower() in _PROTECTED_WORKTREE_BINDING_NAMES
    ):
        return ''
    return leaf
_BUILDS_TASK_PATH_RE = re.compile(r'/builds/([A-Za-z0-9][A-Za-z0-9_.-]*)(?=/|$)')
_JOB_SCRIPT_EXTENSIONS = host_agent._JOB_SCRIPT_EXTENSIONS
_JOB_SCRIPT_MAX_BYTES = host_agent._JOB_SCRIPT_MAX_BYTES
_JOB_SCRIPT_MAX_FILES = host_agent._JOB_SCRIPT_MAX_FILES
_JOB_SCRIPT_MAX_HOPS = host_agent._JOB_SCRIPT_MAX_HOPS
_WIP_TOKEN_NOISE = host_agent._WIP_TOKEN_NOISE
_WIP_SCRIPT_ASSIGN_RE = host_agent._WIP_SCRIPT_ASSIGN_RE
_WIP_SCRIPT_FLAG_RE = host_agent._WIP_SCRIPT_FLAG_RE
_WIP_SCRIPT_ARM_RE = host_agent._WIP_SCRIPT_ARM_RE
_SCRIPT_DIR_VAR_RE = host_agent._SCRIPT_DIR_VAR_RE
_SCRIPT_VAR_PREFIX_RE = host_agent._SCRIPT_VAR_PREFIX_RE
_SCRIPT_REF_TOKEN_RE = host_agent._SCRIPT_REF_TOKEN_RE
LEASE_READY_TIMEOUT_SECS = 25.0
LEASE_MAX_RUN_MARGIN_SECS = 300
PRESSURE_CHECK_WAIT_SECS = 8
BUILD_CACHE_BLOCKING_RESOURCES = frozenset({
    'build', 'maxq-build', 'cpu-gate', 'export-mem',
    'kakapo', 'cassowary', 'ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa', 'sparks',
})

_REMOTE_BOOTSTRAP = (
    "import json,sys,types;"
    "d=json.load(sys.stdin);"
    "mod=types.ModuleType('__remote_agent__');sys.modules[mod.__name__]=mod;"
    "ns=vars(mod);ns['_remote_parity_manifest']=d['parity_manifest'];"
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
          totalCount
          nodes { ... on HeadRefForcePushedEvent { beforeCommit { oid } afterCommit { oid } } }
        }
      }
    }
  }
}
"""


class ConfigError(ValueError):
    """Raised when peerswarm.toml, --plan-in, or host selection cannot be validated."""


@dataclass(frozen=True)
class HostSpec:
    name: str
    role: str
    is_local: bool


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
    host_shared_lock: dict[str, str]
    host_exclusive_build_lock: dict[str, str] = field(default_factory=dict)
    resource_capacities: dict[str, int] = field(default_factory=dict)
    pressure_checked_resources: set[str] = field(default_factory=set)
    serving_exclusive_resources: set[str] = field(default_factory=set)
    remote_nogit_gc_roots: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExclusiveLease:
    seq: int
    state: str  # 'held' or 'queued'
    resources: tuple[str, ...]
    owner: str
    task: str
    command: str
    lease_kind: str = 'exclusive'  # 'exclusive' (exclusive=1) or 'serving_lock' (capacity=1 sparks/rhea/moa)


@dataclass(frozen=True)
class LeaseGrant:
    acquired: bool
    lock: str
    ticket_seq: int | None = None
    exclusive: bool = False
    status: str = 'ok'  # 'ok' | 'skipped' | 'error'
    skip_reason: str = ''
    detail: str = ''
    granted_resources: tuple[str, ...] = ()


@dataclass
class PeerswarmLiveness:
    db_path: Path
    exclusive_hosts: dict[str, list[ExclusiveLease]] = field(default_factory=dict)
    active_refs_by_host: dict[str, list[dict]] = field(default_factory=dict)
    global_active_refs: list[dict] = field(default_factory=list)
    active_jobs_by_host: dict[str, list[dict]] = field(default_factory=dict)
    active_tickets_by_host: dict[str, list[dict]] = field(default_factory=dict)
    active_tickets_count: int = 0
    active_jobs_count: int = 0
    active_item_ids: set[int] = field(default_factory=set)
    active_job_workdirs: set[str] = field(default_factory=set)
    active_job_unit_bases: set[str] | None = None
    closed_worktree_names: set[str] | None = None
    worktree_item_ids: dict[str, int | None] = field(default_factory=dict)
    script_scan_failures: list[dict] = field(default_factory=list)
    remote_script_jobs_by_host: dict[str, list[dict]] = field(default_factory=dict)
    open_item_ids: set[int] = field(default_factory=set)
    closed_item_ids: set[int] = field(default_factory=set)
    open_item_data_refs: set[str] = field(default_factory=set)
    open_item_ref_tokens: set[str] = field(default_factory=set)
    finished_job_item_by_id: dict[int, int | None] = field(default_factory=dict)
    items_table_present: bool = False
    logit_dump_missing_tables: list[str] = field(default_factory=list)
    logit_dump_missing_columns: list[str] = field(default_factory=list)
    narrowed_sparks_lock_held: bool = False
    narrowed_sparks_ticket_seqs: set[int] = field(default_factory=set)
    unnarrowed_sparks_ticket_seqs: set[int] = field(default_factory=set)
    item_owner_by_id: dict[int, str] = field(default_factory=dict)
    item_last_job_end_ts: dict[int, float] = field(default_factory=dict)
    item_unparseable_job_ts: set[int] = field(default_factory=set)
    itemless_live_peers: set[str] = field(default_factory=set)
    itemless_live_unknown_owner: bool = False
    has_job_item_id: bool = False
    has_job_finished_at: bool = False
    job_task_attribution: dict[str, dict[str, set]] = field(default_factory=dict)
    job_path_attribution: dict[str, dict[str, set]] = field(default_factory=dict)


@dataclass(frozen=True)
class _ShellWord:
    text: str
    unquoted_assign_prefix: bool
    whole_single_quoted: bool
    any_quoted: bool
    unquoted_flag_eq_prefix: bool


_SPARK_ENV_KEYS = frozenset({'SPARK_HOSTS'})
_PYTHON_SAFE_NOARG_FLAGS = frozenset({
    '-u', '-B', '-E', '-I', '-O', '-OO', '-P', '-s', '-S', '-v', '-q', '-b', '-bb', '-d',
})


class _TrustedRepoRoots:
    """Trusted repo/worktree roots for G7 verified-launcher resolution (mirrors peerswarm exclusive_hosts.rs)."""

    def __init__(self, repo_root: Path, state_dir: Path) -> None:
        self.repo_roots: list[Path] = [repo_root]
        try:
            canon_repo = repo_root.resolve(strict=True)
            if canon_repo not in self.repo_roots:
                self.repo_roots.append(canon_repo)
        except OSError:
            pass
        peers = state_dir / 'peers'
        self.peers_dirs: list[Path] = [peers]
        try:
            canon_peers = peers.resolve(strict=True)
            if canon_peers not in self.peers_dirs:
                self.peers_dirs.append(canon_peers)
        except OSError:
            pass

    def is_trusted_root_lexical(self, dir_path: Path) -> bool:
        raw = str(dir_path)
        if not dir_path.is_absolute() or any(seg in ('..', '.') for seg in raw.split('/')):
            return False
        if any(r == dir_path for r in self.repo_roots):
            return True
        for peers_dir in self.peers_dirs:
            try:
                rel = dir_path.relative_to(peers_dir)
            except ValueError:
                continue
            comps = rel.parts
            if (len(comps) == 2 and comps[1] == 'main') or (len(comps) == 3 and comps[1] == 'tasks'):
                return True
        return False

    def is_trusted_root(self, dir_path: Path) -> bool:
        if not self.is_trusted_root_lexical(dir_path):
            return False
        try:
            canon = dir_path.resolve(strict=True)
        except OSError:
            return True
        return self.is_trusted_root_lexical(canon)

    def resolve_trusted_local_workdir(self, host: str, workdir: str) -> Path | None:
        if host.strip() != 'local':
            return None
        trimmed = workdir.strip()
        if not trimmed:
            return None
        if not trimmed.startswith('/') or any(seg in ('..', '.') for seg in trimmed.split('/')):
            return None
        p = Path(trimmed)
        return p if self.is_trusted_root(p) else None

    def strip_trusted_launcher_rel_lexical(self, abs_path: str) -> str | None:
        if not abs_path.startswith('/') or any(seg in ('..', '.') for seg in abs_path.split('/')):
            return None
        for rel in ('run.sh', 'scripts/launch/run-family.sh', 'scripts/bench/golden-run.py'):
            suffix = f'/{rel}'
            if abs_path.endswith(suffix):
                root_str = abs_path[:-len(suffix)]
                if root_str and self.is_trusted_root(Path(root_str)):
                    return rel
        return None

    def verify_trusted_absolute_launcher(self, abs_path: str) -> str | None:
        """Verify launcher path lexically AND by canonicalizing the launcher file itself."""
        rel = self.strip_trusted_launcher_rel_lexical(abs_path)
        if rel is None:
            return None
        try:
            canon = Path(abs_path).resolve(strict=True)
        except OSError:
            return None
        if not canon.is_file():
            return None
        canon_rel = self.strip_trusted_launcher_rel_lexical(str(canon))
        return rel if canon_rel == rel else None

    def verify_trusted_relative_launcher(self, workdir: Path, rel: str) -> bool:
        """Resolve a relative launcher against its trusted workdir and canonicalize on disk."""
        if not self.is_trusted_root(workdir):
            return False
        return self.verify_trusted_absolute_launcher(str(workdir / rel)) == rel


def _classify_verified_spark_launcher(
    path: str,
    workdir: Path | None,
    trusted_roots: _TrustedRepoRoots,
) -> str | None:
    """Allowlist of verified launchers with proven Spark target-bounding semantics (mirrors peerswarm exclusive_hosts.rs).

    - ``'run_family'``: ``./run.sh``, ``scripts/launch/run-family.sh``, or a canonicalized regular
      file at an absolute path to one of those rooted in a trusted repo/worktree root.
    - ``'golden_run'``: ``scripts/bench/golden-run.py`` or a trusted canonicalized absolute path.
    - Relative launchers are resolved against ``workdir`` and canonicalized on disk (failing closed
      when ``workdir`` is unavailable, untrusted, missing the launcher, or symlink-escaping).
    - Bare ``run.sh`` (PATH lookup), untrusted/missing/symlink-escaped paths, ``..`` segments, and
      any other script or binary return ``None`` (fail closed to all Sparks).
    """
    if not path or path.startswith('-') or '..' in path.split('/'):
        return None
    if path.startswith('/'):
        rel = trusted_roots.verify_trusted_absolute_launcher(path)
        if rel in ('run.sh', 'scripts/launch/run-family.sh'):
            return 'run_family'
        if rel == 'scripts/bench/golden-run.py':
            return 'golden_run'
        return None
    # Reject bare `run.sh` (which resolves via `PATH`); require explicit `./run.sh` or exact repo-relative path.
    if path == './run.sh':
        rel, launcher = 'run.sh', 'run_family'
    else:
        rel_cand = path[2:] if path.startswith('./') else path
        if rel_cand == 'scripts/launch/run-family.sh':
            rel, launcher = 'scripts/launch/run-family.sh', 'run_family'
        elif rel_cand == 'scripts/bench/golden-run.py':
            rel, launcher = 'scripts/bench/golden-run.py', 'golden_run'
        else:
            return None
    if workdir is None or not trusted_roots.verify_trusted_relative_launcher(workdir, rel):
        return None
    return launcher


def _is_shell_ident(s: str) -> bool:
    if not s:
        return False
    first = s[0]
    if not ((first.isascii() and first.isalpha()) or first == '_'):
        return False
    return all((c.isascii() and c.isalnum()) or c == '_' for c in s[1:])


def _split_env_assignment(s: str) -> tuple[str, str] | None:
    if '=' not in s:
        return None
    k, v = s.split('=', 1)
    return (k, v) if _is_shell_ident(k) else None


def _is_python_cmd(base: str) -> bool:
    if base in ('python', 'python3'):
        return True
    if base.startswith('python3.'):
        rest = base[len('python3.'):]
        return bool(rest) and all(c.isascii() and c.isdigit() for c in rest)
    return False


def _lex_simple_command(cmd: str) -> list[_ShellWord] | None:
    """Lex a single simple POSIX-like command fail-closed (mirrors peerswarm exclusive_hosts.rs).

    Strips trailing `#` comments at unquoted word boundaries. Rejects compound chains (`;`, `&&`,
    `||`, `|`), backgrounding (`&`), multi-line scripts (`\\n`), subshells (`(`, `)`),
    redirections/heredocs (`<`, `>`), command/variable expansions (`$`, `` ` ``), and unclosed
    quotes or dangling escapes.
    """
    trimmed = cmd.strip()
    if not trimmed or '\x00' in trimmed:
        return None
    words: list[_ShellWord] = []
    i = 0
    n = len(trimmed)
    while i < n:
        ch = trimmed[i]
        if ch in (' ', '\t', '\r'):
            i += 1
            continue
        if ch == '#':
            nl = trimmed.find('\n', i)
            if nl != -1 and any(not c.isspace() for c in trimmed[nl + 1:]):
                return None
            break
        if ch in ('\n', ';', '&', '|', '(', ')', '<', '>', '`', '$'):
            return None

        text_parts: list[str] = []
        any_quoted = False
        saw_unquoted_eq = False
        saw_quoted_before_eq = False
        single_quote_spans = 0
        other_spans = 0

        while i < n:
            c = trimmed[i]
            if c in (' ', '\t', '\r'):
                break
            if c in ('\n', ';', '&', '|', '(', ')', '<', '>', '`', '$'):
                return None
            if c == "'":
                i += 1
                any_quoted = True
                single_quote_spans += 1
                if not saw_unquoted_eq:
                    saw_quoted_before_eq = True
                end_q = trimmed.find("'", i)
                if end_q == -1:
                    return None
                text_parts.append(trimmed[i:end_q])
                i = end_q + 1
            elif c == '"':
                i += 1
                any_quoted = True
                other_spans += 1
                if not saw_unquoted_eq:
                    saw_quoted_before_eq = True
                closed = False
                while i < n:
                    qc = trimmed[i]
                    i += 1
                    if qc == '"':
                        closed = True
                        break
                    if qc in ('$', '`'):
                        return None
                    if qc == '\\':
                        if i >= n:
                            return None
                        nxt = trimmed[i]
                        i += 1
                        if nxt in ('"', '\\', '$', '`'):
                            text_parts.append(nxt)
                        elif nxt == '\n':
                            pass
                        else:
                            text_parts.append('\\')
                            text_parts.append(nxt)
                    else:
                        text_parts.append(qc)
                if not closed:
                    return None
            elif c == '\\':
                i += 1
                any_quoted = True
                other_spans += 1
                if not saw_unquoted_eq:
                    saw_quoted_before_eq = True
                if i >= n:
                    return None
                nxt = trimmed[i]
                i += 1
                if nxt != '\n':
                    text_parts.append(nxt)
            else:
                i += 1
                other_spans += 1
                if c == '=' and not saw_unquoted_eq:
                    saw_unquoted_eq = True
                text_parts.append(c)

        text = ''.join(text_parts)
        unquoted_assign_prefix = (
            saw_unquoted_eq
            and not saw_quoted_before_eq
            and '=' in text
            and _is_shell_ident(text.split('=', 1)[0])
        )
        unquoted_flag_eq_prefix = saw_unquoted_eq and not saw_quoted_before_eq and text.startswith('--')
        whole_single_quoted = single_quote_spans == 1 and other_spans == 0
        words.append(_ShellWord(
            text=text,
            unquoted_assign_prefix=unquoted_assign_prefix,
            whole_single_quoted=whole_single_quoted,
            any_quoted=any_quoted,
            unquoted_flag_eq_prefix=unquoted_flag_eq_prefix,
        ))
    return words if words else None


def _parse_spark_host_list(raw: str, spark_set: set[str]) -> list[str] | None:
    trimmed = raw.strip()
    if not trimmed or '$' in trimmed:
        return None
    out: list[str] = []
    for part in trimmed.split(','):
        part = part.strip()
        if not part:
            return None
        if '@' in part:
            user, rest = part.split('@', 1)
            if not user or not all((c.isascii() and c.isalnum()) or c in ('_', '-', '.') for c in user):
                return None
            host_port = rest
        else:
            host_port = part
        if ':' in host_port:
            host, port = host_port.split(':', 1)
            if not port or not all(c.isascii() and c.isdigit() for c in port):
                return None
            base = host
        else:
            base = host_port
        if base not in spark_set:
            return None
        if base not in out:
            out.append(base)
    return out if out else None


def _parse_single_command_spark_targets(
    cmd: str,
    workdir: Path | None,
    spark_set: set[str],
    *,
    trusted_roots: _TrustedRepoRoots,
) -> list[str] | None:
    """Extract explicit Spark targets from a SINGLE unambiguous simple command invoking a verified
    launcher (`./run.sh`, `scripts/launch/run-family.sh`, or `scripts/bench/golden-run.py`).

    Mirrors ``peerswarm/src/exclusive_hosts.rs`` (`parse_single_command_spark_targets`) 1-to-1:
    fails closed (`None`) on arbitrary scripts/binaries, bare `run.sh`, untrusted absolute paths,
    `env -C`/`--chdir`, compound chains, comments-only, shell/code wrappers (`bash -c`, `sh -c`,
    `python -c`), dynamic variables (`$`), mismatched env/flag mechanisms (e.g. `SPARK_HOSTS=...`
    on `golden-run.py`), or conflicting/unknown target values.
    """
    words = _lex_simple_command(cmd)
    if not words:
        return None
    idx = 0
    env_spark_hosts: list[str] | None = None
    env_spark_count: int | None = None

    # 1. Leading shell env assignments (`KEY=VAL` before the command word).
    while idx < len(words) and words[idx].unquoted_assign_prefix:
        key, val = words[idx].text.split('=', 1)
        if key in _SPARK_ENV_KEYS:
            parsed = _parse_spark_host_list(val, spark_set)
            if parsed is None:
                return None
            env_spark_hosts = parsed
        elif key == 'SPARK_COUNT':
            s_val = val.strip()
            if not (s_val.isascii() and s_val.isdigit()):
                return None
            env_spark_count = int(s_val)
        idx += 1
    if idx >= len(words):
        return None

    # 2. Unwrap `env [opts] [KEY=VAL ...] CMD ...` (bounded).
    for _ in range(4):
        if idx >= len(words) or words[idx].text.rsplit('/', 1)[-1] != 'env':
            break
        idx += 1
        while idx < len(words):
            w = words[idx].text
            if w == '--':
                idx += 1
                break
            if w in ('-i', '--ignore-environment'):
                env_spark_hosts = None
                env_spark_count = None
                idx += 1
            elif w in ('-0', '--null', '-v', '--debug'):
                idx += 1
            elif w in ('-u', '--unset'):
                if idx + 1 >= len(words):
                    return None
                nxt_k = words[idx + 1].text
                if nxt_k in _SPARK_ENV_KEYS or nxt_k == 'SPARK_COUNT':
                    return None
                idx += 2
            elif w.startswith('--unset='):
                k_un = w[len('--unset='):]
                if k_un in _SPARK_ENV_KEYS or k_un == 'SPARK_COUNT':
                    return None
                idx += 1
            elif w.startswith('-'):
                # Reject `-C`/`--chdir`, `-S`/`--split-string`, and any unknown `env` flag fail-closed.
                return None
            else:
                break
        while idx < len(words):
            kv = _split_env_assignment(words[idx].text)
            if kv is None:
                break
            key, val = kv
            if key in _SPARK_ENV_KEYS:
                parsed = _parse_spark_host_list(val, spark_set)
                if parsed is None:
                    return None
                env_spark_hosts = parsed
            elif key == 'SPARK_COUNT':
                s_val = val.strip()
                if not (s_val.isascii() and s_val.isdigit()):
                    return None
                env_spark_count = int(s_val)
            idx += 1
    if idx >= len(words):
        return None

    # 3. Require a verified launcher with known target-bounding semantics; fail closed otherwise.
    cmd_word = words[idx].text
    if not cmd_word:
        return None
    base = cmd_word.rsplit('/', 1)[-1]
    if _is_python_cmd(base):
        a = idx + 1
        while a < len(words):
            opt = words[a].text
            if opt in _PYTHON_SAFE_NOARG_FLAGS:
                a += 1
            elif opt in ('-W', '-X'):
                if a + 1 >= len(words):
                    return None
                a += 2
            elif opt.startswith('-'):
                # Reject `-c`, `-m`, `-`, `-i`, and unknown interpreter flags fail-closed.
                return None
            else:
                break
        if a >= len(words):
            return None
        if _classify_verified_spark_launcher(words[a].text, workdir, trusted_roots) != 'golden_run':
            return None
        launcher = 'golden_run'
        args_start = a + 1
    elif base in ('bash', 'sh'):
        # Only allow direct execution of a verified shell launcher (`bash ./run.sh`); reject `-c`, `-lc`, etc.
        if idx + 1 >= len(words):
            return None
        if _classify_verified_spark_launcher(words[idx + 1].text, workdir, trusted_roots) != 'run_family':
            return None
        launcher = 'run_family'
        args_start = idx + 2
    else:
        launcher = _classify_verified_spark_launcher(cmd_word, workdir, trusted_roots)
        if launcher is None:
            return None
        args_start = idx + 1

    # 4. Parse only the verified target mechanism owned by this launcher.
    if launcher == 'run_family':
        set_spark_hosts: list[str] | None = None
        set_spark_count: int | None = None
        a = args_start
        while a < len(words):
            w = words[a]
            if not w.any_quoted and w.text == '--':
                return None
            if w.text in ('--sparks', '--spark-hosts') or w.text.startswith(('--sparks=', '--spark-hosts=')):
                return None
            set_kv: str | None = None
            if not w.any_quoted and w.text == '--set':
                if a + 1 >= len(words):
                    return None
                set_kv = words[a + 1].text
                a += 2
            elif w.unquoted_flag_eq_prefix and w.text.startswith('--set='):
                set_kv = w.text[len('--set='):]
                a += 1
            else:
                a += 1
            if set_kv is not None:
                if '=' not in set_kv:
                    return None
                key, val = set_kv.split('=', 1)
                if key == 'SPARK_HOSTS':
                    parsed = _parse_spark_host_list(val, spark_set)
                    if parsed is None:
                        return None
                    if set_spark_hosts is not None and set(set_spark_hosts) != set(parsed):
                        return None
                    set_spark_hosts = parsed
                elif key == 'SPARK_COUNT':
                    s_val = val.strip()
                    if not (s_val.isascii() and s_val.isdigit()):
                        return None
                    n = int(s_val)
                    if set_spark_count is not None and set_spark_count != n:
                        return None
                    set_spark_count = n
        if env_spark_hosts is not None and set_spark_hosts is not None:
            if set(env_spark_hosts) != set(set_spark_hosts):
                return None
            found = env_spark_hosts
        elif env_spark_hosts is not None:
            found = env_spark_hosts
        elif set_spark_hosts is not None:
            found = set_spark_hosts
        else:
            return None
        if env_spark_count is not None and set_spark_count is not None and env_spark_count != set_spark_count:
            return None
        count = env_spark_count if env_spark_count is not None else set_spark_count
        if count is not None and (count == 0 or count != len(found)):
            return None
        return found

    # launcher == 'golden_run': strictly uses CLI `--spark-hosts` before `--` (ignores SPARK_HOSTS env).
    found_gr: list[str] | None = None
    a = args_start
    while a < len(words):
        w = words[a]
        if not w.any_quoted and w.text == '--':
            if any(
                t.text in ('--sparks', '--spark-hosts')
                or t.text.startswith(('--sparks=', '--spark-hosts='))
                for t in words[a + 1:]
            ):
                return None
            break
        if w.text == '--sparks' or w.text.startswith('--sparks='):
            return None
        allow_flag_eq = w.unquoted_flag_eq_prefix or (w.whole_single_quoted and ',' in w.text)
        if allow_flag_eq and w.text.startswith('--spark-hosts='):
            if found_gr is not None:
                return None
            parsed = _parse_spark_host_list(w.text[len('--spark-hosts='):], spark_set)
            if parsed is None:
                return None
            found_gr = parsed
            a += 1
            continue
        if not w.any_quoted and w.text == '--spark-hosts':
            if found_gr is not None or a + 1 >= len(words):
                return None
            parsed = _parse_spark_host_list(words[a + 1].text, spark_set)
            if parsed is None:
                return None
            found_gr = parsed
            a += 2
            continue
        a += 1
    return found_gr


def _extract_explicit_spark_targets(
    commands: Iterable[tuple[str, Path | None]],
    spark_hosts: Iterable[str],
    *,
    trusted_roots: _TrustedRepoRoots,
) -> list[str] | None:
    """Extract an explicit strict subset of serving Spark hostnames across command sources (G7).

    Each item in ``commands`` is ``(command_str, trusted_workdir_or_none)``. Every non-empty command
    MUST be a single unambiguous simple command invoking a verified launcher (``./run.sh``,
    ``scripts/launch/run-family.sh``, or ``scripts/bench/golden-run.py``, resolved and canonicalized
    against ``trusted_roots`` and its ``workdir``) with its verified target option. Fails closed to
    ``None`` (all Sparks) if ANY non-empty command source is opaque, missing workdir context for a
    relative launcher, compound (`;`, `&&`, `||`, `|`), shell-wrapped (`bash -c`, `sh -c`,
    `python -c`), dynamic (`$`), uses `env -C`/`--chdir`, non-launcher (`echo`), or covers all Sparks.
    """
    spark_list = list(dict.fromkeys(str(h) for h in spark_hosts if h))
    spark_set = set(spark_list)
    if len(spark_set) < 2:
        return None
    found: set[str] = set()
    saw_nonempty = False
    for cmd, workdir in commands:
        if not cmd or not cmd.strip():
            continue
        saw_nonempty = True
        targets = _parse_single_command_spark_targets(cmd, workdir, spark_set, trusted_roots=trusted_roots)
        if targets is None:
            return None
        found.update(targets)
    if not saw_nonempty or not found or len(found) >= len(spark_set):
        return None
    return [h for h in spark_list if h in found]


def validate_session_id(raw: str | None) -> str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or not SESSION_ID_RE.fullmatch(cleaned):
        raise ConfigError(
            f'invalid --session {raw!r}: must match [A-Za-z0-9][A-Za-z0-9._:-]{{0,127}}'
        )
    return cleaned


def parse_required_locks(raw: str | None) -> tuple[str, ...] | None:
    """Parse and validate CACHE_GC_REQUIRED_LOCKS (comma-separated resource lock names; fail closed)."""
    if raw is None:
        return None
    if not raw.strip():
        raise ConfigError(
            f'invalid {REQUIRED_LOCKS_ENV}: value must be a non-empty comma-separated list of resource lock names'
        )
    locks: list[str] = []
    seen: set[str] = set()
    for part in raw.split(','):
        cleaned = part.strip()
        if not cleaned:
            raise ConfigError(
                f'invalid {REQUIRED_LOCKS_ENV} {raw!r}: contains empty resource lock name'
            )
        if not RESOURCE_LOCK_RE.fullmatch(cleaned):
            raise ConfigError(
                f'invalid {REQUIRED_LOCKS_ENV} {raw!r}: malformed resource lock name {cleaned!r}'
            )
        if cleaned not in seen:
            seen.add(cleaned)
            locks.append(cleaned)
    return tuple(locks)


def _validate_required_exclusive_locks(
    inventory: ClusterInventory,
    spec: HostSpec,
    required_locks: tuple[str, ...],
) -> LeaseGrant | None:
    """Verify CACHE_GC_REQUIRED_LOCKS is known in peerswarm.toml and covered by spec's exclusive build locks.

    Returns ``None`` when satisfied, or an error ``LeaseGrant`` (fail-closed, zero lease/deletion) on mismatch.
    """
    computed_lock = inventory.host_exclusive_build_lock.get(
        spec.name, inventory.host_shared_lock.get(spec.name, ''),
    )
    computed_parts = [lk for lk in computed_lock.split(',') if lk]
    known_resources = set(inventory.resource_capacities.keys())
    unknown = [lk for lk in required_locks if lk not in known_resources]
    if unknown:
        return LeaseGrant(
            acquired=False,
            lock=computed_lock,
            exclusive=True,
            status='error',
            skip_reason='required_locks_unknown',
            detail=(
                f'{REQUIRED_LOCKS_ENV} requires unknown resource lock(s) not defined in peerswarm.toml: '
                f'{",".join(unknown)}'
            ),
        )
    computed_set = set(computed_parts)
    uncovered = [lk for lk in required_locks if lk not in computed_set]
    if uncovered:
        return LeaseGrant(
            acquired=False,
            lock=computed_lock,
            exclusive=True,
            status='error',
            skip_reason='required_locks_uncovered',
            detail=(
                f'{REQUIRED_LOCKS_ENV} requires lock(s) {",".join(uncovered)} not covered by host '
                f'{spec.name!r} exclusive build lock set {computed_lock or "<none>"!r}'
            ),
        )
    return None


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
    """Load cluster hosts, groups, resource->host and host->shared-lock maps from peerswarm.toml."""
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
        if hname not in hosts:
            hosts[hname] = HostSpec(
                name=hname,
                role=role,
                is_local=(hname == coordinator_host),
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
    resource_capacities: dict[str, int] = {}
    pressure_checked_resources: set[str] = set()
    defs = resources_cfg.get('definitions') or {}
    ssh_host_resources: dict[str, list[str]] = {}
    local_resources: list[str] = []
    for res_name, cfg in defs.items():
        if not isinstance(cfg, dict):
            continue
        rname = str(res_name)
        try:
            resource_capacities[rname] = int(cfg.get('capacity', 1))
        except (TypeError, ValueError):
            resource_capacities[rname] = 1
        if cfg.get('pressure_check'):
            pressure_checked_resources.add(rname)
        ssh_host = cfg.get('ssh_host')
        if ssh_host:
            sh = _validate_hostname(str(ssh_host))
            resource_hosts[rname] = [sh]
            ssh_host_resources.setdefault(sh, []).append(rname)
        elif rname == 'sparks':
            resource_hosts['sparks'] = list(sparks)
        else:
            resource_hosts[rname] = [coordinator_host]
            local_resources.append(rname)
    for hname in host_order:
        resource_hosts.setdefault(hname, [hname])

    sparks_pool_cfg = pools_cfg.get('sparks') if isinstance(pools_cfg.get('sparks'), dict) else {}
    legacy_bare = [
        _validate_hostname(str(m))
        for m in (sparks_pool_cfg.get('legacy_bare_members') or ())
        if str(m).strip()
    ]
    if 'sparks' not in resource_hosts:
        resource_hosts['sparks'] = legacy_bare or list(sparks)

    # Serving capacity=1 locks (sparks, concrete ostrich..moa, and kakapo-gpu /
    # cassowary-gpu companion locks) are acquired with exclusive=0 in production;
    # treat them as zero-SSH host guards just like exclusive=1 tickets.
    # Multi-slot build-seed locks (kakapo/cassowary capacity=3) remain non-exclusive
    # when held as single build slots (exclusive=0 without their -gpu companion).
    spark_set = set(sparks)
    serving_exclusive_resources: set[str] = {
        'sparks',
        *(h for h in spark_set if resource_capacities.get(h, 1) == 1),
    }
    for rname, cap in resource_capacities.items():
        if cap != 1:
            continue
        mapped_hosts = resource_hosts.get(rname, [])
        if rname == 'sparks' or (mapped_hosts and set(mapped_hosts).issubset(spark_set)):
            serving_exclusive_resources.add(rname)

    # Derive canonical non-exclusive shared PeerSwarm resource lock per host (I7)
    # and canonical exclusive build lock(s) per host for Phase 3 build-caches/all --apply (I-B).
    raw_order = [str(r) for r in (resources_cfg.get('order') or [])]
    order_index = {r: idx for idx, r in enumerate(raw_order)}

    def _canonical_lock_order(names: list[str]) -> list[str]:
        unique: list[str] = []
        seen_names: set[str] = set()
        for n in names:
            if n not in seen_names:
                seen_names.add(n)
                unique.append(n)
        return sorted(unique, key=lambda r: (order_index.get(r, len(order_index)), r))

    host_shared_lock: dict[str, str] = {}
    host_exclusive_build_lock: dict[str, str] = {}
    for hname in host_order:
        if hname == coordinator_host:
            if 'build' in defs:
                host_shared_lock[hname] = 'build'
            elif 'cpu-gate' in defs:
                host_shared_lock[hname] = 'cpu-gate'
            elif local_resources:
                host_shared_lock[hname] = local_resources[0]
            coord_build_locks = _canonical_lock_order([
                r for r in local_resources
                if r in BUILD_CACHE_BLOCKING_RESOURCES or r.endswith('-build')
            ])
            if coord_build_locks:
                host_exclusive_build_lock[hname] = ','.join(coord_build_locks)
            elif hname in host_shared_lock:
                host_exclusive_build_lock[hname] = host_shared_lock[hname]
            continue
        mapped = ssh_host_resources.get(hname, [])
        build_res = _canonical_lock_order([r for r in mapped if r.endswith('-build')])
        if build_res:
            host_shared_lock[hname] = build_res[0]
            host_exclusive_build_lock[hname] = ','.join(build_res)
        elif hname in mapped:
            host_shared_lock[hname] = hname
            host_exclusive_build_lock[hname] = hname
        elif hname in sparks and 'sparks' in defs:
            host_shared_lock[hname] = 'sparks'
            host_exclusive_build_lock[hname] = 'sparks'
        elif mapped:
            host_shared_lock[hname] = mapped[0]
            host_exclusive_build_lock[hname] = mapped[0]

    worktrees_cfg = data.get('worktrees') or {}
    # [worktrees].extra_roots is monitoring-only (`peerswarm disk`/`gc` visibility);
    # ONLY explicit [worktrees].remote_nogit_gc_roots opts a root into remote NOGIT snapshot GC.
    remote_nogit_gc_roots: list[str] = []
    for raw_er in (worktrees_cfg.get('remote_nogit_gc_roots') or ()):
        if isinstance(raw_er, str) and raw_er.strip():
            er_s = raw_er.strip()
            if er_s not in remote_nogit_gc_roots:
                remote_nogit_gc_roots.append(er_s)

    return ClusterInventory(
        repo_root=repo_root,
        state_dir=state_dir,
        coordinator_host=coordinator_host,
        hosts=hosts,
        host_order=host_order,
        lan_seeds=lan_seeds,
        sparks=sparks,
        resource_hosts=resource_hosts,
        host_shared_lock=host_shared_lock,
        host_exclusive_build_lock=host_exclusive_build_lock,
        resource_capacities=resource_capacities,
        pressure_checked_resources=pressure_checked_resources,
        serving_exclusive_resources=serving_exclusive_resources,
        remote_nogit_gc_roots=remote_nogit_gc_roots,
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


# ------------------------- PeerSwarm SQLite Liveness (Fail Closed) -------------------------


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    try:
        rows = conn.execute(f'PRAGMA table_info({table})').fetchall()
    except sqlite3.Error as error:
        raise LivenessError(f'failed inspecting columns of table {table!r}: {error}') from error
    return {str(r[1]) for r in rows}


def _existing_tables(conn: sqlite3.Connection) -> set[str]:
    try:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    except sqlite3.Error as error:
        raise LivenessError(f'failed listing PeerSwarm SQLite tables: {error}') from error
    return {str(r[0]) for r in rows}


_PEERSWARM_GC_VALUE_OPTS = frozenset({
    '--root', '--host', '--kinds', '--older-than-hours',
    '--actor', '--session', '--out', '--request',
})
_PEERSWARM_GC_BOOL_OPTS = frozenset({'--apply', '--plan', '--json', '--allow-busy'})
_PEERSWARM_DISK_VALUE_OPTS = frozenset({'--root', '--scan-out', '--host'})
_PEERSWARM_DISK_BOOL_OPTS = frozenset({'--json', '--allow-busy'})


def _normalize_peerswarm_host(raw: str | None, coordinator_host: str) -> str:
    h = (raw or '').strip()
    if not h or h == 'local':
        return coordinator_host
    return h


def _parse_peerswarm_remote_driver_targets(
    *,
    jhost: str,
    jlocks: list,
    jname: str,
    jcmd: str,
    inventory: ClusterInventory,
    resolved_peerswarm_bin: str | None = None,
) -> tuple[str, ...] | None:
    """Return canonical remote target hosts for a PeerSwarm #585 remote driver job, else None (fail closed).

    Per PeerSwarm #585 R2 (I4), every dashboard cleanup/preview/storage-scan driver runs on the
    coordinator with empty ``locks_json`` and names its remote target host(s) via ``--host``.
    Returns a non-empty tuple of canonical remote hosts ONLY when all 5 structural conditions hold;
    otherwise returns ``None`` so the job stays attributed to ``inventory.coordinator_host``.
    """
    # 1. Must be a coordinator job holding no static locks on the job row itself.
    if jhost != inventory.coordinator_host or jlocks:
        return None

    # 2. Command must parse cleanly as non-empty POSIX argv via shlex.split.
    if not jcmd or not jcmd.strip():
        return None
    try:
        argv = shlex.split(jcmd)
    except ValueError:
        return None
    if not argv:
        return None

    # 3. argv[0] basename must be "peerswarm" (or exact resolved path matching _resolve_peerswarm_bin).
    exe0 = argv[0]
    if not exe0 or exe0.endswith('/'):
        return None
    exe_ok = os.path.basename(exe0) == 'peerswarm'
    if not exe_ok and resolved_peerswarm_bin:
        try:
            ps_path = shutil.which(resolved_peerswarm_bin) or resolved_peerswarm_bin
            ps_resolved = Path(ps_path).resolve()
            exe_path = Path(exe0)
            if exe0 == resolved_peerswarm_bin:
                exe_ok = True
            elif exe_path.is_absolute():
                exe_ok = exe_path.resolve() == ps_resolved
            elif '/' not in exe0:
                which_exe0 = shutil.which(exe0)
                exe_ok = bool(which_exe0) and Path(which_exe0).resolve() == ps_resolved
        except OSError:
            exe_ok = False
    if not exe_ok:
        return None

    try:
        repo_root_resolved = inventory.repo_root.resolve()
    except OSError:
        return None

    def _validate_root(raw_root: str) -> bool:
        if not raw_root or raw_root.startswith('-'):
            return False
        root_path = Path(raw_root)
        if not root_path.is_absolute():
            return False
        try:
            return root_path.resolve() == repo_root_resolved
        except OSError:
            return False

    # Parse optional global options before the subcommand (`--root <p>` / `--root=<p>`, `--json`).
    idx = 1
    seen_root = False
    while idx < len(argv):
        tok = argv[idx]
        if tok == '--root':
            if seen_root or idx + 1 >= len(argv):
                return None
            if not _validate_root(argv[idx + 1]):
                return None
            seen_root = True
            idx += 2
        elif tok.startswith('--root='):
            if seen_root:
                return None
            if not _validate_root(tok[len('--root='):]):
                return None
            seen_root = True
            idx += 1
        elif tok == '--json':
            idx += 1
        elif tok.startswith('-'):
            return None
        else:
            break

    if idx >= len(argv):
        return None
    subcmd = argv[idx]
    idx += 1

    # 4. Subcommand must be strictly `gc` (--apply or --plan + --host + matching job name)
    #    or `disk` (--scan-out + --host + matching job name).
    if subcmd not in ('gc', 'disk'):
        return None

    value_opts = _PEERSWARM_GC_VALUE_OPTS if subcmd == 'gc' else _PEERSWARM_DISK_VALUE_OPTS
    bool_opts = _PEERSWARM_GC_BOOL_OPTS if subcmd == 'gc' else _PEERSWARM_DISK_BOOL_OPTS

    raw_host: str | None = None
    has_apply = False
    has_plan = False
    has_scan_out = False
    has_request = False
    has_out = False
    has_allow_busy = False

    while idx < len(argv):
        tok = argv[idx]
        if not tok.startswith('--') or tok == '--':
            return None
        if '=' in tok:
            opt, val = tok.split('=', 1)
            if opt not in value_opts:
                return None
            idx += 1
        elif tok in bool_opts:
            if tok == '--apply':
                if has_apply:
                    return None
                has_apply = True
            elif tok == '--plan':
                if has_plan:
                    return None
                has_plan = True
            elif tok == '--allow-busy':
                if has_allow_busy:
                    return None
                has_allow_busy = True
            idx += 1
            continue
        elif tok in value_opts:
            if idx + 1 >= len(argv):
                return None
            opt = tok
            val = argv[idx + 1]
            idx += 2
        else:
            return None

        if opt == '--root':
            if seen_root or not _validate_root(val):
                return None
            seen_root = True
        elif opt == '--host':
            if raw_host is not None or not val or not val.strip() or val.startswith('-'):
                return None
            raw_host = val
        elif opt == '--scan-out':
            if has_scan_out or not val or not val.strip() or val.startswith('-'):
                return None
            has_scan_out = True
        elif opt == '--request':
            if has_request or not val or not val.strip() or val.startswith('-'):
                return None
            has_request = True
        elif opt == '--out':
            if has_out or not val or not val.strip() or val.startswith('-'):
                return None
            has_out = True
        else:
            if not val or val.startswith('-'):
                return None

    if raw_host is None:
        return None

    if subcmd == 'gc':
        if has_apply == has_plan:
            return None
        if has_apply:
            if has_out or not (jname.startswith('host-gc-apply-') and len(jname) > len('host-gc-apply-')):
                return None
        else:
            if has_request or not (jname.startswith('host-gc-plan-') and len(jname) > len('host-gc-plan-')):
                return None
        raw_targets = raw_host.split(',')
    else:
        if not has_scan_out:
            return None
        if not (jname.startswith('host-storage-') and len(jname) > len('host-storage-')):
            return None
        if ',' in raw_host:
            return None
        raw_targets = [raw_host]

    # 5. Every parsed target host (canonicalized via normalize_host) must be a known host in
    #    inventory.hosts, non-duplicate, and MUST NOT include inventory.coordinator_host.
    targets: list[str] = []
    seen_targets: set[str] = set()
    for part in raw_targets:
        stripped = part.strip()
        if not stripped:
            return None
        canon = _normalize_peerswarm_host(stripped, inventory.coordinator_host)
        if canon not in inventory.hosts:
            return None
        if canon == inventory.coordinator_host:
            return None
        if canon in seen_targets:
            return None
        seen_targets.add(canon)
        targets.append(canon)

    if not targets:
        return None
    return tuple(targets)


_extract_wip_refs_from_text = host_agent._extract_wip_refs_from_text
_path_within_roots = host_agent._path_within_roots
_extract_script_dir_vars = host_agent._extract_script_dir_vars
_wip_liveness_block_entries = host_agent._wip_liveness_block_entries


def _read_bounded_regular_script(
    path: Path,
    max_bytes: int | None = None,
    *,
    require_same_uid: bool = False,
) -> tuple[str, str, str, tuple[int, int] | None]:
    return host_agent._read_bounded_regular_script(
        path,
        max_bytes=_JOB_SCRIPT_MAX_BYTES if max_bytes is None else max_bytes,
        require_same_uid=require_same_uid,
    )


def _wip_liveness_block_reasons(failures: list[dict]) -> list[str]:
    """Build deterministic fail-closed WIP protection reasons from script scan failures."""
    return [entry['reason'] for entry in host_agent._wip_liveness_block_entries(failures)]


def _extract_wip_tokens_and_paths_from_job(
    command: str,
    workdir: str,
    base_allowed_roots: tuple[Path, ...],
    *,
    allow_agent_scratch: bool = False,
    tracked_files_cache: dict[Path, frozenset[str] | None] | None = None,
    scan_meta: dict | None = None,
) -> tuple[list[str], list[str], list[dict]]:
    """Delegate to host_agent's single-source-of-truth bounded wrapper script scanner."""
    return host_agent._extract_wip_tokens_and_paths_from_job(
        command,
        workdir,
        base_allowed_roots,
        allow_agent_scratch=allow_agent_scratch,
        tracked_files_cache=tracked_files_cache,
        max_bytes=_JOB_SCRIPT_MAX_BYTES,
        max_files=_JOB_SCRIPT_MAX_FILES,
        max_hops=_JOB_SCRIPT_MAX_HOPS,
        scan_meta=scan_meta,
    )


_MULTIHOST_UNSCOPED_CUE_RE = re.compile(
    r'(?:--sparks\b|\bsparks\b|\bSPARK_HOSTS?\b|\bSPARKS=|\bwip\.sh\b|\bwip-cards(?:\.py)?\b'
    r'|\bgolden-run\b|\bplacement-parity\b|\bland-pr\b|\brollout-placement\b|\bcache-gc\b'
    r'|\bDOCKER_HOST\b|\bdocker\s+(?:-H|--host|--context)\b)'
)
_REMOTE_EXEC_CMD_RE = re.compile(r'(?:^|[\s;|&(])(?:ssh|scp|rsync)\b')
_REMOTE_EXEC_VAR_LINE_RE = re.compile(r'(?:^|[\s;|&(])(?:ssh|scp|rsync)\b(?:\\\n|[^\n;])*[$`]')
_UNINSPECTED_EXEC_SCAN_REASONS = frozenset({
    'missing',
    'missing_scoped_py',
    'unreadable',
    'non_regular',
    'truncated',
    'outside_allowed_roots',
    'realpath_error',
    'unresolved_relative',
    'max_depth_exceeded',
    'file_cap_exceeded',
})


_KNOWN_COMPLETE_SCAN_FAILURE_REASONS: frozenset[str] = frozenset()


def _extract_work_data_rel_refs(text: str) -> list[str]:
    """Extract normalized ``work/data/``-relative paths (with OR without a ``data/`` prefix)."""
    return host_agent._extract_work_data_rel_refs_from_text(text)


def _extract_work_data_ref_tokens(text: str) -> list[str]:
    """Extract lowercased run-directory / item-slug tokens referenced in open-item text."""
    return host_agent._extract_run_ref_tokens_from_text(text)


def _extract_artifact_rel_ref(rel_path: str) -> str:
    """Normalize an artifact ``rel_path`` into a ``work/data/``-relative ref when applicable."""
    raw = str(rel_path or '').strip().lstrip('/')
    if not raw:
        return ''
    for prefix in ('peerswarm.state/work/data/', 'work/data/', 'data/'):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    return host_agent._normalize_work_data_rel_ref(raw)


def _scan_failure_leaves_exec_uninspected(
    failures: list[dict] | None,
    scan_meta: dict | None = None,
) -> bool:
    """Return True whenever a script-scan failure left executable content uninspected.

    Fail-closed default: any non-empty failure list defaults to True (even for empty or
    unrecognized future failure reason codes) unless every failure carries a reason explicitly
    allowlisted in ``_KNOWN_COMPLETE_SCAN_FAILURE_REASONS``.
    """
    if isinstance(scan_meta, dict) and scan_meta.get('top_level_failure'):
        return True
    if not failures:
        return False
    for sf in failures:
        if not isinstance(sf, dict):
            return True
        reason = str(sf.get('reason') or '').strip()
        if not reason or reason in _UNINSPECTED_EXEC_SCAN_REASONS:
            return True
        if reason not in _KNOWN_COMPLETE_SCAN_FAILURE_REASONS:
            return True
    return False


def _validate_finite_positive_float(
    val: object,
    flag_name: str,
    *,
    scale_to_secs: float = 1.0,
    now_ts: float | None = None,
) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ConfigError(f'{flag_name} must be finite and positive')
    fval = float(val)
    if not math.isfinite(fval) or fval <= 0:
        raise ConfigError(f'{flag_name} must be finite and positive')
    scaled_secs = fval * scale_to_secs
    if not math.isfinite(scaled_secs):
        raise ConfigError(f'{flag_name} must be finite and positive (duration overflows seconds)')
    if now_ts is not None and not math.isfinite(now_ts - scaled_secs):
        raise ConfigError(f'{flag_name} must be finite and positive (cutoff overflows timestamp)')
    return fval


def _extract_top_level_resource_exec_locks(command: str) -> list[str] | None:
    """If ``command`` is a single top-level ``peerswarm ... resource exec --locks <L> ... -- ...``
    invocation (with no unquoted top-level shell operators separating sibling commands),
    return the parsed list of lock names; otherwise return ``None``."""
    if 'resource' not in command or '--locks' not in command:
        return None
    try:
        lex = shlex.shlex(command, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return None
    if not tokens:
        return None
    # Reject compound top-level shell chains (e.g. `peerswarm resource exec --locks gpu1 -- a; bash other.sh`)
    # because the trailing command would run outside the --locks scope.
    if any(t in (';', '&&', '||', '|', '&') for t in tokens):
        return None
    idx = 0
    # Allow leading `env` and KEY=VAL assignments before peerswarm binary.
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == 'env':
            idx += 1
            while idx < len(tokens) and (tokens[idx].startswith('-') or '=' in tokens[idx]):
                idx += 1
            continue
        if '=' in tok and not tok.startswith('-'):
            k = tok.split('=', 1)[0]
            if k.replace('_', '').isalnum():
                idx += 1
                continue
        break
    if idx >= len(tokens):
        return None
    if Path(tokens[idx]).name != 'peerswarm':
        return None
    idx += 1
    # Skip global peerswarm flags before `resource exec`
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == 'resource':
            break
        if tok in ('--root', '--db', '--config'):
            idx += 2
        elif tok.startswith('--'):
            idx += 1
        else:
            return None
    if idx + 1 >= len(tokens) or tokens[idx] != 'resource' or tokens[idx + 1] != 'exec':
        return None
    idx += 2
    locks: list[str] = []
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == '--':
            break
        if tok == '--locks':
            if idx + 1 >= len(tokens):
                return None
            raw_val = tokens[idx + 1]
            idx += 2
        elif tok.startswith('--locks='):
            raw_val = tok[len('--locks='):]
            idx += 1
        else:
            idx += 1
            continue
        if '$' in raw_val:
            return None
        for part in raw_val.split(','):
            p = part.strip()
            if p and p not in locks:
                locks.append(p)
    return locks if locks else None


def _infer_coordinator_job_scope_hosts(
    inventory: ClusterInventory,
    *,
    jlocks: list[str],
    command: str,
    workdir: str,
    scan_meta: dict | None = None,
    failures: list[dict] | None = None,
    raw_host: str | None = None,
) -> list[str] | None:
    """Scope coordinator-side script-scan failures by host & job relevance, failing closed when uncertain.

    Fail-closed contract:
    - Any blank or unrecognized job host (``raw_host`` empty or outside ``inventory.hosts``) MUST
      stay cluster-wide (``None``).
    - Any scan failure that leaves executable content uninspected (including ``missing_scoped_py``,
      ``missing``, ``unreadable``, ``non_regular``, ``truncated``, ``outside_allowed_roots``,
      ``unresolved_relative``, ``realpath_error``, depth/file cap, or any empty/unrecognized
      failure reason) MUST stay cluster-wide (``None``). An advisory PeerSwarm resource lock does
      not restrict where an unread script or missing Python file can execute work, and the unread
      file itself may be the only place that names a remote host.
    - Narrowing to a host subset is permitted ONLY when trustworthy non-script job metadata
      establishes the execution scope (handled separately for validated ``peerswarm gc|disk --host``
      drivers and non-coordinator ``jobs.host`` workers) or when no executable content was left
      uninspected AND explicit mappable locks (including pool locks ``gpu:N``, ``sparks:N``,
      ``lan_seeds:N``) + zero remote/multi-host or variable-targeted ``ssh``/``scp``/``rsync``
      cues hold.
    """
    if raw_host is not None:
        raw_host_stripped = raw_host.strip()
        if (
            raw_host_stripped != 'local'
            and raw_host_stripped != inventory.coordinator_host
            and raw_host_stripped not in inventory.hosts
        ):
            return None

    if _scan_failure_leaves_exec_uninspected(failures, scan_meta):
        return None

    explicit_locks: list[str] = [str(x).strip() for x in jlocks if str(x).strip()]
    cmd_locks = _extract_top_level_resource_exec_locks(command)
    if cmd_locks:
        for lk in cmd_locks:
            if lk not in explicit_locks:
                explicit_locks.append(lk)
    if not explicit_locks:
        return None

    locked_hosts: set[str] = set()
    for lk in explicit_locks:
        mapped = inventory.resource_hosts.get(lk)
        if mapped:
            locked_hosts.update(mapped)
        elif lk in inventory.hosts:
            locked_hosts.add(lk)
        elif lk.startswith('gpu:') and lk.split(':', 1)[1].isdigit() and int(lk.split(':', 1)[1]) > 0:
            locked_hosts.add(inventory.coordinator_host)
        elif lk.startswith('sparks:') and lk.split(':', 1)[1].isdigit() and int(lk.split(':', 1)[1]) > 0:
            if not inventory.sparks:
                return None
            locked_hosts.update(inventory.sparks)
        elif lk.startswith('lan_seeds:') and lk.split(':', 1)[1].isdigit() and int(lk.split(':', 1)[1]) > 0:
            if not inventory.lan_seeds:
                return None
            locked_hosts.update(inventory.lan_seeds)
        else:
            # Unknown/unmapped resource lock -> fail closed across all hosts.
            return None

    texts: list[str] = [command, workdir]
    if isinstance(scan_meta, dict):
        for st in (scan_meta.get('scanned_texts') or ()):
            if isinstance(st, str) and st:
                texts.append(st)
    combined = '\n'.join(t for t in texts if t)

    if _MULTIHOST_UNSCOPED_CUE_RE.search(combined):
        return None

    if _REMOTE_EXEC_CMD_RE.search(combined) and _REMOTE_EXEC_VAR_LINE_RE.search(combined):
        return None

    mentioned_remote: set[str] = set()
    for h in inventory.hosts:
        if h == inventory.coordinator_host:
            continue
        if re.search(rf'(?<![A-Za-z0-9_-]){re.escape(h)}(?![A-Za-z0-9_-])', combined):
            mentioned_remote.add(h)

    return sorted({inventory.coordinator_host, *locked_hosts, *mentioned_remote})


def _read_current_dev_toolchain(repo_root: Path) -> tuple[str, list[str]]:
    """Read current dev-toolchain hash and pinned base digests safely (AST-only, no code exec)."""
    tc_file = repo_root / 'scripts' / 'build' / 'dev-toolchain.py'
    if not tc_file.is_file():
        return '', []
    try:
        tree = ast.parse(tc_file.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, SyntaxError):
        return '', []
    inputs: tuple[str, ...] = ()
    base_digests: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
            continue
        name = node.targets[0].id
        if name == 'INPUTS':
            try:
                val = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(val, (tuple, list)) and all(isinstance(x, str) for x in val):
                inputs = tuple(val)
        elif name == 'BASE_DIGESTS':
            try:
                val = ast.literal_eval(node.value)
            except (ValueError, SyntaxError):
                continue
            if isinstance(val, dict):
                for d in val.values():
                    if isinstance(d, str) and d.strip():
                        base_digests.append(host_agent._normalize_image_id(d.strip()))
    tc_hash = ''
    if inputs:
        try:
            digest = hashlib.sha256()
            for rel_name in inputs:
                digest.update(rel_name.encode('utf-8') + b'\0' + (repo_root / rel_name).read_bytes() + b'\0')
            tc_hash = digest.hexdigest()[:16]
        except OSError:
            tc_hash = ''
    return tc_hash, sorted(set(base_digests))


def _read_current_release_tag(repo_root: Path) -> str:
    """Return the highest ``vX.Y.Z`` release tag in ``repo_root`` (or ``''`` if unavailable)."""
    git_env = {k: v for k, v in os.environ.items() if not k.startswith('GIT_')}
    try:
        res = subprocess.run(
            ['git', '--no-optional-locks', '-C', str(repo_root), 'tag', '--list', 'v*'],
            capture_output=True, text=True, timeout=10, env=git_env,
        )
    except (OSError, subprocess.SubprocessError):
        return ''
    if res.returncode != 0:
        return ''
    best_ver: tuple[int, int, int] | None = None
    best_tag = ''
    for line in res.stdout.splitlines():
        tag = line.strip()
        ver = host_agent._parse_semver_tag(tag)
        if ver is not None and (best_ver is None or ver > best_ver):
            best_ver = ver
            best_tag = tag
    return best_tag


def _extract_remote_exec_host_and_inner(command: str, coordinator_host: str) -> tuple[str | None, str]:
    """If ``command`` is a ``peerswarm ... job _remote-exec --host <H> ... -- <inner>`` wrapper,
    return ``(normalized_remote_host, inner_command)`` when targeting a non-coordinator host."""
    if '_remote-exec' not in command:
        return None, command
    m = re.search(r'\bjob\s+_remote-exec\b', command)
    if m is None:
        return None, command
    tail = command[m.end():]
    sep_match = re.search(r'(?:^|\s)--(?:\s+|$)', tail)
    header = tail[:sep_match.start()] if sep_match is not None else tail
    inner = tail[sep_match.end():].strip() if sep_match is not None else ''
    host_match = re.search(r'(?:^|\s)--host(?:\s+|=)([A-Za-z0-9][A-Za-z0-9_.-]*)', header)
    if host_match is None:
        return None, command
    norm_h = _normalize_peerswarm_host(host_match.group(1), coordinator_host)
    if norm_h == coordinator_host:
        return None, command
    return norm_h, (inner or command)


def _registered_wip_refs(conn, tables, live_ids, excluded_ids):
    """Read after script scans to include new registrations and newly launched jobs.

    Registrations are positive evidence, never a complete list. Keep existing
    scan failures, inferred refs and remote probes even for registered jobs.
    """
    try:
        if 'job_wip_slots' not in tables:
            if 'schema_meta' in tables:
                version = conn.execute("SELECT value FROM schema_meta WHERE key='version'").fetchone()
                if version and int(version[0]) >= 35:
                    raise LivenessError('missing PeerSwarm job_wip_slots table')
            return
        for jid, instance, slot, root, status in conn.execute(
            'SELECT s.job_id, s.instance, s.slot, s.root_path, j.status '
            'FROM job_wip_slots s LEFT JOIN jobs j ON j.id = s.job_id'
        ):
            if not isinstance(jid, int) or jid <= 0 or status is None:
                raise LivenessError('orphaned or invalid PeerSwarm job_wip_slots row')
            if jid not in live_ids and (
                jid in excluded_ids or status not in ('running', 'staging', 'dispatching', 'queued')
            ):
                continue
            if not (
                isinstance(slot, str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}', slot)
                and isinstance(instance, str)
                and (not instance or re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,40}', instance))
                and isinstance(root, str) and (not root or (
                    root.startswith('/') and not {'.', '..'}.intersection(root.split('/'))
                    and not any(c in root for c in '\0\r\n')
                ))
            ):
                raise LivenessError(f'malformed WIP registration on job #{jid}')
            tokens = [slot]
            if instance:
                tokens.extend((instance, f'wip-{instance}', f'{instance}:{slot}'))
            else:
                tokens.extend(('wip', 'cuteafd-coordinator-wip', 'cuteafd-spark-expert-wip'))
            if root:
                tokens.append(Path(root).name)
            yield {
                'label': f'active_job:#{jid}(registered_wip)',
                'paths': [root, str(Path(root) / 'slots' / slot)] if root else [],
                'tokens': tokens, 'registered_slot': slot,
                # Without an instance, wip-run/SLOT is the layout or its parent.
                'text': '' if instance else f'wip-run/{slot}',
                'registered_layout': instance or slot,
            }
    except (sqlite3.Error, ValueError, TypeError) as error:
        raise LivenessError(f'failed reading PeerSwarm job_wip_slots: {error}') from error


_LOGIT_DUMP_REQUIRED_SCHEMA: dict[str, tuple[str, ...]] = {
    'jobs': ('id', 'name', 'host', 'workdir', 'locks_json', 'command', 'status', 'item_id'),
    'items': ('id', 'status', 'worktree_path', 'branch', 'title', 'body'),
    'item_comments': ('item_id', 'body'),
    'artifacts': ('item_id', 'rel_path', 'description', 'title'),
    'operator_asks': ('status', 'subject', 'body', 'artifact_path'),
    'messages': ('acked_at', 'subject', 'body', 'artifact_path', 'kind', 'item_id'),
    'reviews': ('id', 'status', 'artifact_path', 'branch', 'item_id', 'summary', 'report_path'),
}


def load_peerswarm_liveness(
    db_path: Path,
    inventory: ClusterInventory,
    *,
    sqlite_timeout: float = 5.0,
    ignore_job_ids: set[int] | None = None,
    ignore_ticket_seqs: set[int] | None = None,
    peerswarm_bin: str | None = None,
) -> PeerswarmLiveness:
    """Open PeerSwarm SQLite strictly read-only and extract active jobs, leases, and exclusive hosts."""
    if not db_path.is_file():
        raise LivenessError(f'PeerSwarm database not found: {db_path}')
    excluded_job_ids: set[int] = set(ignore_job_ids or ())
    own_job_env = (os.environ.get('PEERSWARM_JOB_ID') or '').strip()
    if own_job_env.isdigit():
        excluded_job_ids.add(int(own_job_env))
    excluded_ticket_seqs: set[int] = set(ignore_ticket_seqs or ())

    uri = f'file:{db_path.resolve()}?mode=ro'
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=sqlite_timeout)
    except sqlite3.Error as error:
        raise LivenessError(f'cannot open PeerSwarm database read-only ({db_path}): {error}') from error

    liveness = PeerswarmLiveness(db_path=db_path.resolve())
    try:
        tables = _existing_tables(conn)
        for required in ('jobs', 'resource_tickets'):
            if required not in tables:
                raise LivenessError(f'PeerSwarm database missing required table {required!r}: {db_path}')

        job_cols = _table_columns(conn, 'jobs')
        required_job_cols = {'id', 'name', 'host', 'workdir', 'locks_json', 'command', 'status'}
        missing_job_cols = sorted(required_job_cols - job_cols)
        if missing_job_cols:
            raise LivenessError(f'PeerSwarm jobs table missing required columns {missing_job_cols}: {db_path}')

        ticket_cols = _table_columns(conn, 'resource_tickets')
        required_ticket_cols = {'seq', 'resources_json', 'exclusive', 'state', 'owner', 'command'}
        missing_ticket_cols = sorted(required_ticket_cols - ticket_cols)
        if missing_ticket_cols:
            raise LivenessError(
                f'PeerSwarm resource_tickets table missing required columns {missing_ticket_cols}: {db_path}'
            )

        def normalize_host(raw: str | None) -> str:
            return _normalize_peerswarm_host(raw, inventory.coordinator_host)

        resolved_peerswarm_bin = _resolve_peerswarm_bin(inventory.repo_root, peerswarm_bin)

        def normalize_pool_resources(raw_list: list[str]) -> list[str]:
            normalized: list[str] = []
            for res in raw_list:
                if res.startswith('sparks:') and res.split(':', 1)[1].isdigit():
                    candidates = list(inventory.sparks) if inventory.sparks else ['sparks']
                    for cand in candidates:
                        if cand not in normalized:
                            normalized.append(cand)
                elif res.startswith('gpu:') and res.split(':', 1)[1].isdigit():
                    gpu_members = [
                        r for r in ('gpu0', 'gpu1')
                        if r in inventory.resource_hosts
                    ] or [res]
                    for g in gpu_members:
                        if g not in normalized:
                            normalized.append(g)
                elif res not in normalized:
                    normalized.append(res)
            return normalized

        def is_unknown_host(raw: str | None) -> bool:
            s = (raw or '').strip()
            return bool(
                s
                and s != 'local'
                and s != inventory.coordinator_host
                and s not in inventory.hosts
            )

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
                elif res.startswith('sparks:') and res.split(':', 1)[1].isdigit():
                    for h in inventory.sparks:
                        if h not in mapped:
                            mapped.append(h)
                elif res.startswith('lan_seeds:') and res.split(':', 1)[1].isdigit():
                    for h in inventory.lan_seeds:
                        if h not in mapped:
                            mapped.append(h)
                elif res.startswith('gpu:') and res.split(':', 1)[1].isdigit():
                    if inventory.coordinator_host not in mapped:
                        mapped.append(inventory.coordinator_host)
            return mapped

        def add_ref(hosts: list[str], ref: dict):
            if not hosts:
                liveness.global_active_refs.append(ref)
                return
            for h in hosts:
                liveness.active_refs_by_host.setdefault(h, []).append(ref)

        seen_scan_failures: set[tuple] = set()
        remote_script_jobs_by_key: dict[tuple[str, int | None, str], dict] = {}
        tracked_files_cache: dict[Path, frozenset[str] | None] = {}

        def record_liveness_scan_failures(
            failures: list[dict],
            *,
            source: str,
            job_id: int | None = None,
            job_name: str = '',
            item_id: int | None = None,
            host: str | None = None,
            scope_hosts: list[str] | None = None,
            ticket_seq: int | None = None,
        ) -> None:
            norm_scope = sorted(set(scope_hosts)) if scope_hosts else None
            scope_key = tuple(norm_scope) if norm_scope is not None else None
            for item in failures:
                script_val = str(item.get('script') or '')
                reason_val = str(item.get('reason') or 'scan_failed')
                dedup_key = (item_id, host, scope_key, script_val, reason_val)
                if dedup_key in seen_scan_failures:
                    continue
                seen_scan_failures.add(dedup_key)
                liveness.script_scan_failures.append({
                    'source': source,
                    'job_id': job_id,
                    'job_name': job_name,
                    'item_id': item_id,
                    'host': host,
                    'scope_hosts': norm_scope,
                    'ticket_seq': ticket_seq,
                    'script': script_val,
                    'reason': reason_val,
                    'detail': str(item.get('detail') or ''),
                })

        def enqueue_remote_script_job(
            target_host: str,
            *,
            source: str,
            job_id: int | None,
            job_name: str,
            item_id: int | None,
            workdir: str,
            command: str,
            ticket_seq: int | None = None,
            scope_hosts: list[str] | None = None,
        ) -> None:
            if not command:
                return
            norm_scope = sorted({target_host, *(h for h in (scope_hosts or ()) if h)})
            rkey = (target_host, job_id, command)
            existing = remote_script_jobs_by_key.get(rkey)
            if existing is not None:
                existing['scope_hosts'] = sorted(set(existing.get('scope_hosts') or ()) | set(norm_scope))
                return
            entry = {
                'source': source,
                'job_id': job_id,
                'job_name': job_name,
                'item_id': item_id,
                'host': target_host,
                'scope_hosts': norm_scope,
                'workdir': workdir,
                'command': command,
                'ticket_seq': ticket_seq,
            }
            remote_script_jobs_by_key[rkey] = entry
            liveness.remote_script_jobs_by_host.setdefault(target_host, []).append(entry)

        # 1. Active jobs (running / staging / dispatching / queued) + lookup map for fenced tickets
        #    and same-item_id prior slot build linkage.
        base_script_roots: tuple[Path, ...] = tuple(dict.fromkeys(
            Path(os.path.realpath(p)) for p in (inventory.repo_root, inventory.state_dir)
        ))
        job_select = ['id', 'name', 'host', 'workdir', 'locks_json', 'command', 'status']
        has_peer_id = 'peer_id' in job_cols
        has_item_id = 'item_id' in job_cols
        has_finished_at = 'finished_at' in job_cols
        has_last_checked_at = 'last_checked_at' in job_cols
        has_ticket_seq = 'ticket_seq' in job_cols
        has_unit_name = 'unit_name' in job_cols
        has_log_path = 'log_path' in job_cols
        has_exit_file = 'exit_file' in job_cols
        liveness.has_job_item_id = has_item_id
        liveness.has_job_finished_at = has_finished_at
        for opt_col, present in (
            ('peer_id', has_peer_id), ('item_id', has_item_id),
            ('finished_at', has_finished_at), ('last_checked_at', has_last_checked_at),
            ('ticket_seq', has_ticket_seq), ('unit_name', has_unit_name),
            ('log_path', has_log_path), ('exit_file', has_exit_file),
        ):
            if present:
                job_select.append(opt_col)
        registered_ref_ids: set[int] = set()
        all_jobs_by_id: dict[int, dict] = {}
        jobs_by_ticket_seq: dict[int, list[dict]] = {}
        trusted_repo_roots = _TrustedRepoRoots(inventory.repo_root, inventory.state_dir)
        try:
            rows = conn.execute(f'SELECT {", ".join(job_select)} FROM jobs').fetchall()
        except sqlite3.Error as error:
            raise LivenessError(f'failed querying jobs table: {error}') from error

        # Only populate active_job_unit_bases when all unit-tracking columns exist;
        # leave as None otherwise so the host agent fails closed on remote-unit sweeping.
        if has_unit_name and has_log_path and has_exit_file:
            liveness.active_job_unit_bases = set()
        else:
            liveness.active_job_unit_bases = None

        def _record_job_builds_attr(path_or_cmd: str, item_id_val: int, peer_val: str, *, is_path: bool) -> None:
            if not path_or_cmd:
                return
            matched_any = False
            for task_name in _BUILDS_TASK_PATH_RE.findall(path_or_cmd):
                if task_name in host_agent.PROTECTED_BUILD_STORES or task_name.startswith('wip-'):
                    continue
                matched_any = True
                tb = liveness.job_task_attribution.setdefault(task_name, {'item_ids': set(), 'owners': set()})
                tb['item_ids'].add(item_id_val)
                if peer_val:
                    tb['owners'].add(peer_val.strip().lower())
            if is_path and matched_any:
                for pkey in _normalized_abs_path_keys(path_or_cmd):
                    pb = liveness.job_path_attribution.setdefault(pkey, {'item_ids': set(), 'owners': set()})
                    pb['item_ids'].add(item_id_val)
                    if peer_val:
                        pb['owners'].add(peer_val.strip().lower())

        def _record_active_unit_refs(raw_unit: str, raw_log: str, raw_exit: str) -> list[str]:
            found_bases: list[str] = []
            u_clean = raw_unit.strip()
            if u_clean:
                if liveness.active_job_unit_bases is not None:
                    liveness.active_job_unit_bases.add(u_clean)
                u_base = u_clean
                for sfx in ('.service', '.timer'):
                    if u_base.endswith(sfx):
                        u_base = u_base[:-len(sfx)]
                if u_base:
                    if liveness.active_job_unit_bases is not None:
                        liveness.active_job_unit_bases.add(u_base)
                    found_bases.append(u_base)
            for raw_p in (raw_log, raw_exit):
                p_clean = raw_p.strip()
                if not p_clean:
                    continue
                if ':' in p_clean and not p_clean.startswith('/'):
                    _h, _, p_clean = p_clean.partition(':')
                fname = Path(p_clean).name
                if not fname:
                    continue
                if liveness.active_job_unit_bases is not None:
                    liveness.active_job_unit_bases.add(fname)
                for is_d in (False, True):
                    ok_u, stem_u = host_agent._parse_remote_unit_entry(fname, is_dir=is_d)
                    if ok_u and stem_u:
                        if liveness.active_job_unit_bases is not None:
                            liveness.active_job_unit_bases.add(stem_u)
                        if stem_u not in found_bases:
                            found_bases.append(stem_u)
                        break
            return found_bases

        for row in rows:
            rec_j = dict(zip(job_select, row))
            jid = int(rec_j['id'])
            jname = str(rec_j['name'] or '')
            raw_jhost = str(rec_j['host'] or '')
            jhost = normalize_host(raw_jhost)
            jworkdir = str(rec_j['workdir'] or '')
            jlocks_raw = str(rec_j['locks_json'] or '[]')
            jcmd = str(rec_j['command'] or '')
            jstatus = str(rec_j['status'] or '')
            jpeer = str(rec_j.get('peer_id') or '') if has_peer_id else ''
            junit_name = str(rec_j.get('unit_name') or '') if has_unit_name else ''
            jlog_path = str(rec_j.get('log_path') or '') if has_log_path else ''
            jexit_file = str(rec_j.get('exit_file') or '') if has_exit_file else ''
            raw_item = rec_j.get('item_id') if has_item_id else None
            jitem_id = int(raw_item) if (raw_item is not None and str(raw_item).strip().isdigit()) else None
            all_jobs_by_id[jid] = {
                'id': jid, 'name': jname, 'host': jhost, 'raw_host': raw_jhost, 'workdir': jworkdir,
                'command': jcmd, 'status': jstatus, 'peer_id': jpeer, 'item_id': jitem_id,
                'unit_name': junit_name,
            }
            if jstatus not in ('running', 'staging', 'dispatching', 'queued'):
                liveness.finished_job_item_by_id[jid] = jitem_id
            if has_ticket_seq and rec_j.get('ticket_seq') is not None:
                try:
                    tseq_val = int(rec_j['ticket_seq'])
                except (TypeError, ValueError):
                    pass
                else:
                    jobs_by_ticket_seq.setdefault(tseq_val, []).append(all_jobs_by_id[jid])
            if jitem_id is not None:
                _record_job_builds_attr(jworkdir, jitem_id, jpeer, is_path=True)
                _record_job_builds_attr(jcmd, jitem_id, jpeer, is_path=False)
            if jstatus not in ('running', 'staging', 'dispatching', 'queued'):
                if jitem_id is not None and has_finished_at:
                    raw_end = rec_j.get('finished_at') or (rec_j.get('last_checked_at') if has_last_checked_at else None)
                    if raw_end is None or not str(raw_end).strip():
                        liveness.item_unparseable_job_ts.add(jitem_id)
                    else:
                        try:
                            end_ts = host_agent._parse_utc(str(raw_end)).timestamp()
                        except ValueError:
                            liveness.item_unparseable_job_ts.add(jitem_id)
                        else:
                            prev = liveness.item_last_job_end_ts.get(jitem_id)
                            if prev is None or end_ts > prev:
                                liveness.item_last_job_end_ts[jitem_id] = end_ts
                continue
            active_unit_tokens = _record_active_unit_refs(junit_name, jlog_path, jexit_file)
            if jid in excluded_job_ids:
                continue
            registered_ref_ids.add(jid)
            liveness.active_jobs_count += 1
            if jitem_id is not None:
                liveness.active_item_ids.add(jitem_id)
            else:
                peer_norm = jpeer.strip().lower()
                if peer_norm:
                    liveness.itemless_live_peers.add(peer_norm)
                else:
                    liveness.itemless_live_unknown_owner = True
            if jworkdir:
                liveness.active_job_workdirs.add(jworkdir)
            try:
                jlocks = json.loads(jlocks_raw) if jlocks_raw else []
                if not isinstance(jlocks, list):
                    raise ValueError('locks_json is not a list')
            except ValueError as error:
                raise LivenessError(f'malformed locks_json on active job #{jid}: {error}') from error
            remote_driver_targets = _parse_peerswarm_remote_driver_targets(
                jhost=jhost,
                jlocks=jlocks,
                jname=jname,
                jcmd=jcmd,
                inventory=inventory,
                resolved_peerswarm_bin=resolved_peerswarm_bin,
            )
            job_entry = {
                'id': jid, 'name': jname, 'status': jstatus, 'peer_id': jpeer, 'workdir': jworkdir,
            }
            if remote_driver_targets is not None:
                hosts = list(remote_driver_targets)
                for target_host in remote_driver_targets:
                    liveness.active_jobs_by_host.setdefault(target_host, []).append(dict(job_entry))
            else:
                hosts = [jhost]
                for h in map_resources_to_hosts([str(x) for x in jlocks]):
                    if h not in hosts:
                        hosts.append(h)
                liveness.active_jobs_by_host.setdefault(jhost, []).append(job_entry)
            is_remote_host_job = (not is_unknown_host(raw_jhost)) and (jhost != inventory.coordinator_host)
            job_scan_meta: dict = {}
            script_tokens, script_paths, script_failures = _extract_wip_tokens_and_paths_from_job(
                jcmd,
                jworkdir,
                base_script_roots,
                allow_agent_scratch=True,
                tracked_files_cache=tracked_files_cache,
                scan_meta=job_scan_meta,
            )
            if is_remote_host_job:
                # [B1] Remote-only scripts live on `jhost`, NOT on the coordinator. Delegate scanning
                # to `jhost`'s own host agent instead of falsely blocking unrelated hosts!
                # [N1] Carry the full host list and keep coordinator-side failures for any extra locked hosts.
                enqueue_remote_script_job(
                    jhost,
                    source=f'#{jid}',
                    job_id=jid,
                    job_name=jname,
                    item_id=jitem_id,
                    workdir=jworkdir,
                    command=jcmd,
                    scope_hosts=hosts,
                )
                extra_hosts = [h for h in hosts if h != jhost]
                if extra_hosts and script_failures:
                    record_liveness_scan_failures(
                        script_failures,
                        source=f'#{jid}',
                        job_id=jid,
                        job_name=jname,
                        item_id=jitem_id,
                        host=jhost,
                        scope_hosts=extra_hosts,
                    )
            elif script_failures:
                if remote_driver_targets is not None:
                    scope_hosts = sorted(set(remote_driver_targets))
                else:
                    scope_hosts = _infer_coordinator_job_scope_hosts(
                        inventory,
                        jlocks=[str(x) for x in jlocks],
                        command=jcmd,
                        workdir=jworkdir,
                        scan_meta=job_scan_meta,
                        failures=script_failures,
                        raw_host=raw_jhost,
                    )
                record_liveness_scan_failures(
                    script_failures,
                    source=f'#{jid}',
                    job_id=jid,
                    job_name=jname,
                    item_id=jitem_id,
                    host=jhost,
                    scope_hosts=scope_hosts,
                )
            ref_paths = list(dict.fromkeys(([jworkdir] if jworkdir else []) + script_paths))
            ref_tokens = list(dict.fromkeys(([jname] if jname else []) + active_unit_tokens + script_tokens))
            ref = {
                'label': f'active_job:#{jid}({jname})',
                'paths': ref_paths,
                'tokens': ref_tokens,
                'text': jcmd,
                'data_paths': list(job_scan_meta.get('data_paths') or ()),
                'data_refs': list(job_scan_meta.get('data_refs') or ()),
                'data_tokens': list(job_scan_meta.get('data_tokens') or ()),
            }
            add_ref(hosts, ref)
            liveness.global_active_refs.append(ref)

        # 1b. Same-item_id slot linkage: protect WIP slots created by prior jobs belonging to any
        #     item_id that currently has an active (running/staging/dispatching/queued) job.
        if liveness.active_item_ids:
            prior_by_item: dict[int, list[dict]] = {}
            for pj in all_jobs_by_id.values():
                p_item = pj.get('item_id')
                if p_item is None or p_item not in liveness.active_item_ids:
                    continue
                if pj['status'] in ('running', 'staging', 'dispatching', 'queued', 'cancelled'):
                    continue
                registered_ref_ids.add(pj['id'])
                prior_by_item.setdefault(p_item, []).append(pj)
            for p_item, p_list in prior_by_item.items():
                p_list.sort(key=lambda item: item['id'], reverse=True)
                for pj in p_list:
                    p_scan_meta: dict = {}
                    p_tokens, p_paths, _p_failures = _extract_wip_tokens_and_paths_from_job(
                        pj['command'],
                        pj['workdir'],
                        base_script_roots,
                        allow_agent_scratch=True,
                        tracked_files_cache=tracked_files_cache,
                        scan_meta=p_scan_meta,
                    )
                    if pj['workdir'] and pj['workdir'] not in p_paths:
                        p_paths = [pj['workdir'], *p_paths]
                    p_dpaths = list(p_scan_meta.get('data_paths') or ())
                    p_drefs = list(p_scan_meta.get('data_refs') or ())
                    p_dtoks = list(p_scan_meta.get('data_tokens') or ())
                    if p_tokens or p_paths or p_dpaths or p_drefs or p_dtoks:
                        liveness.global_active_refs.append({
                            'label': f"active_item_job:#{pj['id']}({pj['name']},item={p_item})",
                            'paths': p_paths,
                            'tokens': p_tokens,
                            'text': '',
                            'data_paths': p_dpaths,
                            'data_refs': p_drefs,
                            'data_tokens': p_dtoks,
                        })

        # 2. Active resource tickets (held AND queued).
        t_cols = ['seq', 'resources_json', 'exclusive', 'state', 'owner', 'command']
        opt_t_cols = ['task', 'branch', 'job_id', 'fenced_job_id', 'item_id', 'pid', 'granted_resources_json']
        present_opt = [c for c in opt_t_cols if c in ticket_cols]
        query_cols = t_cols + present_opt
        try:
            t_rows = conn.execute(
                f"SELECT {', '.join(query_cols)} FROM resource_tickets WHERE state IN ('held', 'queued')"
            ).fetchall()
        except sqlite3.Error as error:
            raise LivenessError(f'failed querying resource_tickets table: {error}') from error

        # G1 snapshot-skew fix: if a ticket started while we were scanning active job scripts,
        # look up its linked job row on demand so relative ticket paths resolve from the job's real workdir!
        missing_linked_jids: set[int] = set()
        for row in t_rows:
            rec_pre = dict(zip(query_cols, row))
            for jkey in ('job_id', 'fenced_job_id'):
                jv = rec_pre.get(jkey)
                if jv is not None and int(jv) not in all_jobs_by_id:
                    missing_linked_jids.add(int(jv))
        if missing_linked_jids:
            placeholders = ', '.join('?' for _ in missing_linked_jids)
            try:
                extra_j_rows = conn.execute(
                    f'SELECT {", ".join(job_select)} FROM jobs WHERE id IN ({placeholders})',
                    sorted(missing_linked_jids),
                ).fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying linked jobs table: {error}') from error
            for erow in extra_j_rows:
                rec_ej = dict(zip(job_select, erow))
                ejid = int(rec_ej['id'])
                raw_ei = rec_ej.get('item_id') if has_item_id else None
                ej_item = int(raw_ei) if (raw_ei is not None and str(raw_ei).strip().isdigit()) else None
                all_jobs_by_id[ejid] = {
                    'id': ejid,
                    'name': str(rec_ej['name'] or ''),
                    'host': normalize_host(rec_ej['host']),
                    'raw_host': str(rec_ej['host'] or ''),
                    'workdir': str(rec_ej['workdir'] or ''),
                    'command': str(rec_ej['command'] or ''),
                    'status': str(rec_ej['status'] or ''),
                    'peer_id': str(rec_ej.get('peer_id') or '') if has_peer_id else '',
                    'item_id': ej_item,
                }

        active_ticket_wt_names: set[str] = set()
        for row in t_rows:
            rec = dict(zip(query_cols, row))
            seq = int(rec['seq'])
            if seq in excluded_ticket_seqs:
                continue
            raw_res = str(rec['resources_json'] or '[]')
            try:
                res_list = json.loads(raw_res)
                if not isinstance(res_list, list) or not all(isinstance(x, str) for x in res_list):
                    raise ValueError('resources_json must be a JSON array of strings')
            except ValueError as error:
                raise LivenessError(f'malformed resources_json on ticket #{seq}: {error}') from error
            exclusive = bool(rec['exclusive'])
            state = str(rec['state'] or '')
            raw_granted = rec.get('granted_resources_json')
            if state == 'held' and raw_granted is not None and str(raw_granted).strip():
                try:
                    granted_list = json.loads(str(raw_granted))
                    if not isinstance(granted_list, list) or not all(isinstance(x, str) for x in granted_list):
                        raise ValueError('granted_resources_json must be a JSON array of strings')
                except ValueError as error:
                    raise LivenessError(f'malformed granted_resources_json on ticket #{seq}: {error}') from error
                if granted_list:
                    res_list = granted_list
            res_list = normalize_pool_resources(res_list)
            owner = str(rec['owner'] or '')
            command = str(rec['command'] or '')
            task = str(rec.get('task') or '')
            branch = str(rec.get('branch') or '')
            is_own_job_ticket = any(
                rec.get(k) is not None and int(rec[k]) in excluded_job_ids
                for k in ('job_id', 'fenced_job_id')
            )
            if is_own_job_ticket and not exclusive:
                continue
            liveness.active_tickets_count += 1
            hosts = map_resources_to_hosts(res_list)

            linked_jobs: list[dict] = []
            missing_linked_job = False
            for jkey in ('job_id', 'fenced_job_id'):
                jid_val = rec.get(jkey)
                if jid_val is not None:
                    if int(jid_val) in all_jobs_by_id:
                        linked = all_jobs_by_id[int(jid_val)]
                        if linked not in linked_jobs:
                            linked_jobs.append(linked)
                    else:
                        missing_linked_job = True
            for linked in jobs_by_ticket_seq.get(seq, ()):
                if linked not in linked_jobs:
                    linked_jobs.append(linked)
            job_workdirs: list[Path] = []
            cmd_sources: list[tuple[str, Path | None]] = []
            untrusted_linked_workdir = False
            for lj in linked_jobs:
                registered_ref_ids.add(lj['id'])
                wd_resolved = trusted_repo_roots.resolve_trusted_local_workdir(
                    str(lj.get('raw_host') or ''), str(lj.get('workdir') or ''),
                )
                if wd_resolved is None:
                    untrusted_linked_workdir = True
                else:
                    if wd_resolved not in job_workdirs:
                        job_workdirs.append(wd_resolved)
                    cmd_sources.append((str(lj.get('command') or ''), wd_resolved))
            # Only inherit a workdir onto `resource_tickets.command` when all linked jobs share a
            # single unambiguous trusted workdir; otherwise keep `None` (requires verified abs path).
            ticket_wd = job_workdirs[0] if len(job_workdirs) == 1 else None
            cmd_sources.insert(0, (command, ticket_wd))

            ticket_summary = {
                'seq': seq,
                'state': state,
                'resources': list(res_list),
                'exclusive': exclusive,
                'owner': owner,
                'task': task,
            }
            for h in (hosts if hosts else list(inventory.host_order)):
                liveness.active_tickets_by_host.setdefault(h, []).append(ticket_summary)

            # I7 + N5 + Catch #3 + G7:
            # 1) ANY held OR queued --exclusive ticket skips its host(s) with 0 SSH!
            #    Unmapped exclusive tickets conservatively fail closed across ALL hosts.
            # 2) ANY held OR queued capacity=1 serving lock (sparks, rhea, moa) skips its
            #    host(s) with 0 SSH even when exclusive=0. For coarse `sparks` locks whose
            #    associated command(s) are all single simple commands explicitly targeting a
            #    strict subset of Sparks, narrow the skip strictly to the targeted Sparks so
            #    idle untargeted Sparks can still be cleaned without `--allow-busy`.
            if state in ('held', 'queued') and exclusive:
                if 'sparks' in res_list:
                    liveness.unnarrowed_sparks_ticket_seqs.add(seq)
                lease = ExclusiveLease(
                    seq=seq,
                    state=state,
                    resources=tuple(res_list),
                    owner=owner,
                    task=task,
                    command=command[:160],
                    lease_kind='exclusive',
                )
                target_excl_hosts = hosts if hosts else list(inventory.host_order)
                for h in target_excl_hosts:
                    liveness.exclusive_hosts.setdefault(h, []).append(lease)
            elif state in ('held', 'queued'):
                serving_res = [r for r in res_list if r in inventory.serving_exclusive_resources]
                if serving_res:
                    narrowed_sparks: list[str] | None = None
                    if (
                        'sparks' in serving_res
                        and inventory.sparks
                        and not missing_linked_job
                        and not untrusted_linked_workdir
                    ):
                        narrowed_sparks = _extract_explicit_spark_targets(
                            cmd_sources, inventory.sparks, trusted_roots=trusted_repo_roots,
                        )
                    if narrowed_sparks is not None:
                        other_serving_res = [r for r in serving_res if r != 'sparks']
                        serving_hosts = list(dict.fromkeys(
                            narrowed_sparks + map_resources_to_hosts(other_serving_res)
                        ))
                        liveness.narrowed_sparks_lock_held = True
                        liveness.narrowed_sparks_ticket_seqs.add(seq)
                    else:
                        if 'sparks' in serving_res:
                            liveness.unnarrowed_sparks_ticket_seqs.add(seq)
                        serving_hosts = map_resources_to_hosts(serving_res)
                    lease = ExclusiveLease(
                        seq=seq,
                        state=state,
                        resources=tuple(serving_res),
                        owner=owner,
                        task=task,
                        command=command[:160],
                        lease_kind='serving_lock',
                    )
                    for h in serving_hosts:
                        liveness.exclusive_hosts.setdefault(h, []).append(lease)

            paths: list[str] = []
            tokens: list[str] = [t for t in (task, branch) if t]
            for t_wt_name in (_binding_basename_from_branch(branch), _binding_basename_from_path(task)):
                if t_wt_name:
                    active_ticket_wt_names.add(t_wt_name)
            extra_text = [command]
            ticket_workdir = next((lj['workdir'] for lj in linked_jobs if lj.get('workdir')), '')
            if not ticket_workdir and rec.get('pid') is not None:
                try:
                    t_pid = int(rec['pid'])
                    if t_pid > 0:
                        proc_cwd = os.readlink(f'/proc/{t_pid}/cwd')
                        if proc_cwd and Path(proc_cwd).is_dir():
                            ticket_workdir = proc_cwd
                except (OSError, ValueError, TypeError):
                    pass
            effective_ticket_workdir = ticket_workdir or str(inventory.repo_root)
            ticket_item_id = _parse_positive_item_id(rec.get('item_id'))
            if ticket_item_id is None:
                ticket_item_id = next((lj['item_id'] for lj in linked_jobs if lj.get('item_id') is not None), None)
            if ticket_item_id is not None:
                liveness.active_item_ids.add(ticket_item_id)
            else:
                t_peer = next((lj['peer_id'] for lj in linked_jobs if lj.get('peer_id')), '') or owner
                t_peer_norm = t_peer.strip().lower()
                if t_peer_norm:
                    liveness.itemless_live_peers.add(t_peer_norm)
                else:
                    liveness.itemless_live_unknown_owner = True
            first_linked = linked_jobs[0] if linked_jobs else None
            remote_exec_host, remote_exec_inner = _extract_remote_exec_host_and_inner(
                command, inventory.coordinator_host,
            )
            linked_remote_host = next(
                (
                    lj['host'] for lj in linked_jobs
                    if lj.get('host')
                    and lj['host'] != inventory.coordinator_host
                    and lj['host'] in inventory.hosts
                ),
                None,
            )
            ticket_unknown_host = any(is_unknown_host(lj.get('raw_host')) for lj in linked_jobs) or (
                remote_exec_host is not None and is_unknown_host(remote_exec_host)
            )
            ticket_remote_host = None if ticket_unknown_host else (linked_remote_host or remote_exec_host)
            t_scan_meta: dict = {}
            t_script_tokens, t_script_paths, t_script_failures = _extract_wip_tokens_and_paths_from_job(
                command,
                effective_ticket_workdir,
                base_script_roots,
                allow_agent_scratch=True,
                tracked_files_cache=tracked_files_cache,
                scan_meta=t_scan_meta,
            )
            if ticket_unknown_host:
                if t_script_failures:
                    record_liveness_scan_failures(
                        t_script_failures,
                        source=f"#{first_linked['id']}" if first_linked else f'lease#{seq}',
                        job_id=first_linked['id'] if first_linked else None,
                        job_name=first_linked['name'] if first_linked else task,
                        item_id=ticket_item_id,
                        host=(first_linked.get('raw_host') or '').strip() if first_linked else (remote_exec_host or ''),
                        scope_hosts=None,
                        ticket_seq=seq,
                    )
            elif ticket_remote_host is not None:
                # [B1] Remote job/ticket scripts are scanned on `ticket_remote_host`, not on coordinator.
                ticket_scope_hosts = sorted({ticket_remote_host, *hosts})
                if first_linked is None or first_linked['status'] in ('running', 'staging', 'dispatching', 'queued'):
                    enqueue_remote_script_job(
                        ticket_remote_host,
                        source=f"#{first_linked['id']}" if first_linked else f'lease#{seq}',
                        job_id=first_linked['id'] if first_linked else None,
                        job_name=first_linked['name'] if first_linked else task,
                        item_id=ticket_item_id,
                        workdir=ticket_workdir,
                        command=first_linked['command'] if first_linked else remote_exec_inner,
                        ticket_seq=seq,
                        scope_hosts=ticket_scope_hosts,
                    )
                    extra_ticket_hosts = [h for h in ticket_scope_hosts if h != ticket_remote_host]
                    if extra_ticket_hosts and t_script_failures:
                        record_liveness_scan_failures(
                            t_script_failures,
                            source=f"#{first_linked['id']}" if first_linked else f'lease#{seq}',
                            job_id=first_linked['id'] if first_linked else None,
                            job_name=first_linked['name'] if first_linked else task,
                            item_id=ticket_item_id,
                            host=ticket_remote_host,
                            scope_hosts=extra_ticket_hosts,
                            ticket_seq=seq,
                        )
            elif t_script_failures:
                t_scope = _infer_coordinator_job_scope_hosts(
                    inventory,
                    jlocks=list(res_list),
                    command=command,
                    workdir=effective_ticket_workdir,
                    scan_meta=t_scan_meta,
                    failures=t_script_failures,
                    raw_host=first_linked.get('raw_host') if first_linked is not None else None,
                )
                record_liveness_scan_failures(
                    t_script_failures,
                    source=f"#{first_linked['id']}" if first_linked else f'lease#{seq}',
                    job_id=first_linked['id'] if first_linked else None,
                    job_name=first_linked['name'] if first_linked else task,
                    item_id=ticket_item_id,
                    host=inventory.coordinator_host,
                    scope_hosts=t_scope,
                    ticket_seq=seq,
                )
            tokens.extend(t for t in t_script_tokens if t not in tokens)
            paths.extend(p for p in t_script_paths if p not in paths)
            ticket_data_paths: list[str] = list(t_scan_meta.get('data_paths') or ())
            ticket_data_refs: list[str] = list(t_scan_meta.get('data_refs') or ())
            ticket_data_tokens: list[str] = list(t_scan_meta.get('data_tokens') or ())
            for linked in linked_jobs:
                if linked['workdir']:
                    paths.append(linked['workdir'])
                if linked['name']:
                    tokens.append(linked['name'])
                if linked['command']:
                    extra_text.append(linked['command'])
                    l_scan_meta: dict = {}
                    l_toks, l_paths, l_failures = _extract_wip_tokens_and_paths_from_job(
                        linked['command'],
                        linked['workdir'],
                        base_script_roots,
                        allow_agent_scratch=True,
                        tracked_files_cache=tracked_files_cache,
                        scan_meta=l_scan_meta,
                    )
                    if linked['status'] in ('running', 'staging', 'dispatching', 'queued'):
                        if is_unknown_host(linked.get('raw_host')):
                            if l_failures:
                                record_liveness_scan_failures(
                                    l_failures,
                                    source=f"#{linked['id']}",
                                    job_id=linked['id'],
                                    job_name=linked['name'],
                                    item_id=linked.get('item_id'),
                                    host=str(linked.get('raw_host') or '').strip(),
                                    scope_hosts=None,
                                    ticket_seq=seq,
                                )
                        elif linked['host'] != inventory.coordinator_host:
                            linked_scope_hosts = sorted({linked['host'], *hosts})
                            enqueue_remote_script_job(
                                linked['host'],
                                source=f"#{linked['id']}",
                                job_id=linked['id'],
                                job_name=linked['name'],
                                item_id=linked.get('item_id'),
                                workdir=linked['workdir'],
                                command=linked['command'],
                                ticket_seq=seq,
                                scope_hosts=linked_scope_hosts,
                            )
                            extra_linked_hosts = [h for h in linked_scope_hosts if h != linked['host']]
                            if extra_linked_hosts and l_failures:
                                record_liveness_scan_failures(
                                    l_failures,
                                    source=f"#{linked['id']}",
                                    job_id=linked['id'],
                                    job_name=linked['name'],
                                    item_id=linked.get('item_id'),
                                    host=linked['host'],
                                    scope_hosts=extra_linked_hosts,
                                    ticket_seq=seq,
                                )
                        elif l_failures:
                            l_scope = _infer_coordinator_job_scope_hosts(
                                inventory,
                                jlocks=list(res_list),
                                command=linked['command'],
                                workdir=linked['workdir'],
                                scan_meta=l_scan_meta,
                                failures=l_failures,
                                raw_host=linked.get('raw_host'),
                            )
                            record_liveness_scan_failures(
                                l_failures,
                                source=f"#{linked['id']}",
                                job_id=linked['id'],
                                job_name=linked['name'],
                                item_id=linked.get('item_id'),
                                host=linked['host'],
                                scope_hosts=l_scope,
                                ticket_seq=seq,
                            )
                    tokens.extend(t for t in l_toks if t not in tokens)
                    paths.extend(p for p in l_paths if p not in paths)
                    ticket_data_paths.extend(p for p in (l_scan_meta.get('data_paths') or ()) if p not in ticket_data_paths)
                    ticket_data_refs.extend(r for r in (l_scan_meta.get('data_refs') or ()) if r not in ticket_data_refs)
                    ticket_data_tokens.extend(t for t in (l_scan_meta.get('data_tokens') or ()) if t not in ticket_data_tokens)
            ref = {
                'label': f'active_lease:#{seq}({state},res={",".join(res_list)})',
                'paths': list(dict.fromkeys(paths)),
                'tokens': list(dict.fromkeys(tokens)),
                'text': ' '.join(t for t in extra_text if t),
                'data_paths': ticket_data_paths,
                'data_refs': ticket_data_refs,
                'data_tokens': ticket_data_tokens,
            }
            add_ref(hosts, ref)
            liveness.global_active_refs.append(ref)

        liveness.global_active_refs.extend(
            _registered_wip_refs(conn, tables, registered_ref_ids, excluded_job_ids)
        )

        # 3. PeerSwarm PM tables (items, merges, reviews, subagents, worktrees) — FAIL CLOSED on missing columns/errors (I5).
        closed_wt_candidates: set[str] | None = None
        excluded_wt_names: set[str] = set(active_ticket_wt_names)
        for active_wd in liveness.active_job_workdirs:
            wd_name = _binding_basename_from_path(active_wd)
            if wd_name:
                excluded_wt_names.add(wd_name)

        def _record_open_item_text(raw_text: str | None, *, include_tokens: bool = True) -> None:
            if not raw_text:
                return
            txt = str(raw_text)
            liveness.open_item_data_refs.update(_extract_work_data_rel_refs(txt))
            if include_tokens:
                liveness.open_item_ref_tokens.update(_extract_work_data_ref_tokens(txt))

        liveness.items_table_present = 'items' in tables
        liveness.logit_dump_missing_tables = [
            tbl for tbl in _LOGIT_DUMP_REQUIRED_SCHEMA if tbl not in tables
        ]
        liveness.logit_dump_missing_columns = []
        for req_tbl, req_cols in _LOGIT_DUMP_REQUIRED_SCHEMA.items():
            if req_tbl not in tables:
                continue
            present_cols = _table_columns(conn, req_tbl)
            for missing_col in sorted(set(req_cols) - present_cols):
                liveness.logit_dump_missing_columns.append(f'{req_tbl}.{missing_col}')

        if 'items' in tables:
            icols = _table_columns(conn, 'items')
            req_i = {'id', 'status', 'worktree_path', 'branch'}
            if not req_i.issubset(icols):
                raise LivenessError(
                    f'PeerSwarm items table missing required columns {sorted(req_i - icols)}: {db_path}'
                )
            has_owner_peer = 'owner_peer' in icols
            has_title = 'title' in icols
            has_body = 'body' in icols
            i_cols_list = ['id', 'status', 'worktree_path', 'branch']
            if has_owner_peer:
                i_cols_list.append('owner_peer')
            if has_title:
                i_cols_list.append('title')
            if has_body:
                i_cols_list.append('body')
            i_select = ', '.join(i_cols_list)
            try:
                i_rows = conn.execute(f'SELECT {i_select} FROM items').fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying items table: {error}') from error
            closed_wt_candidates = set()
            idx_owner_peer = i_cols_list.index('owner_peer') if has_owner_peer else -1
            idx_title = i_cols_list.index('title') if has_title else -1
            idx_body = i_cols_list.index('body') if has_body else -1
            for row in i_rows:
                iid, istatus, wp, br = row[0], row[1], row[2], row[3]
                iid_int = int(iid)
                if idx_owner_peer >= 0 and row[idx_owner_peer] and str(row[idx_owner_peer]).strip():
                    liveness.item_owner_by_id[iid_int] = str(row[idx_owner_peer]).strip().lower()
                item_wt_names = [
                    nm for nm in (_binding_basename_from_branch(br), _binding_basename_from_path(wp))
                    if nm
                ]
                if str(istatus or '').strip().lower() in CLOSED_ITEM_STATUSES:
                    liveness.closed_item_ids.add(iid_int)
                    if iid_int in liveness.active_item_ids:
                        excluded_wt_names.update(item_wt_names)
                    else:
                        closed_wt_candidates.update(item_wt_names)
                    continue
                liveness.open_item_ids.add(iid_int)
                excluded_wt_names.update(item_wt_names)
                if idx_title >= 0 and row[idx_title]:
                    _record_open_item_text(row[idx_title])
                if idx_body >= 0 and row[idx_body]:
                    _record_open_item_text(row[idx_body])
                if wp:
                    _record_open_item_text(wp, include_tokens=False)
                paths = [str(wp)] if wp else []
                tokens = [str(br)] if br else []
                if paths or tokens:
                    liveness.global_active_refs.append({
                        'label': f'active_item:#{iid_int}', 'paths': paths, 'tokens': tokens, 'text': '',
                    })

            if liveness.open_item_ids:
                for pj in all_jobs_by_id.values():
                    if pj.get('item_id') in liveness.open_item_ids:
                        _record_open_item_text(pj.get('workdir'), include_tokens=False)
                        _record_open_item_text(pj.get('command'), include_tokens=False)
                        if pj.get('name'):
                            _record_open_item_text(pj.get('name'))

            if 'item_comments' in tables:
                ccols = _table_columns(conn, 'item_comments')
                req_c = {'item_id', 'body'}
                if not req_c.issubset(ccols):
                    raise LivenessError(
                        f'PeerSwarm item_comments table missing required columns {sorted(req_c - ccols)}: {db_path}'
                    )
                try:
                    c_rows = conn.execute(
                        "SELECT c.body FROM item_comments c "
                        "JOIN items i ON i.id = c.item_id "
                        "WHERE lower(trim(coalesce(i.status, ''))) NOT IN ('done', 'closed', 'cancelled')"
                    ).fetchall()
                except sqlite3.Error as error:
                    raise LivenessError(f'failed querying item_comments table: {error}') from error
                for (cbody,) in c_rows:
                    _record_open_item_text(cbody)

            if 'artifacts' in tables:
                acols = _table_columns(conn, 'artifacts')
                req_a = {'item_id', 'rel_path'}
                if not req_a.issubset(acols):
                    raise LivenessError(
                        f'PeerSwarm artifacts table missing required columns {sorted(req_a - acols)}: {db_path}'
                    )
                a_select_cols = ['a.rel_path']
                if 'description' in acols:
                    a_select_cols.append('a.description')
                if 'title' in acols:
                    a_select_cols.append('a.title')
                try:
                    a_rows = conn.execute(
                        f"SELECT {', '.join(a_select_cols)} FROM artifacts a "
                        "JOIN items i ON i.id = a.item_id "
                        "WHERE lower(trim(coalesce(i.status, ''))) NOT IN ('done', 'closed', 'cancelled')"
                    ).fetchall()
                except sqlite3.Error as error:
                    raise LivenessError(f'failed querying artifacts table: {error}') from error
                for a_row in a_rows:
                    arel = a_row[0]
                    if arel:
                        art_norm = _extract_artifact_rel_ref(str(arel))
                        if art_norm:
                            liveness.open_item_data_refs.add(art_norm)
                        _record_open_item_text(str(arel))
                    for extra_a in a_row[1:]:
                        _record_open_item_text(extra_a)

        if 'operator_asks' in tables:
            ok_cols = _table_columns(conn, 'operator_asks')
            req_ok = {'status', 'subject'}
            if not req_ok.issubset(ok_cols):
                raise LivenessError(
                    f'PeerSwarm operator_asks table missing required columns {sorted(req_ok - ok_cols)}: {db_path}'
                )
            ok_sel = ['subject']
            if 'body' in ok_cols:
                ok_sel.append('body')
            if 'artifact_path' in ok_cols:
                ok_sel.append('artifact_path')
            try:
                ok_rows = conn.execute(
                    f"SELECT {', '.join(ok_sel)} FROM operator_asks "
                    "WHERE lower(trim(coalesce(status, ''))) NOT IN ('answered', 'closed', 'dismissed', 'cancelled')"
                ).fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying operator_asks table: {error}') from error
            for ok_row in ok_rows:
                for val in ok_row:
                    if val:
                        art_norm = _extract_artifact_rel_ref(str(val))
                        if art_norm and '/' in str(val):
                            liveness.open_item_data_refs.add(art_norm)
                        _record_open_item_text(str(val))

        if 'messages' in tables:
            msg_cols = _table_columns(conn, 'messages')
            req_msg = {'acked_at', 'subject'}
            if not req_msg.issubset(msg_cols):
                raise LivenessError(
                    f'PeerSwarm messages table missing required columns {sorted(req_msg - msg_cols)}: {db_path}'
                )
            msg_sel = ['m.subject']
            if 'body' in msg_cols:
                msg_sel.append('m.body')
            if 'artifact_path' in msg_cols:
                msg_sel.append('m.artifact_path')
            has_msg_kind = 'kind' in msg_cols
            has_msg_item = 'item_id' in msg_cols
            if has_msg_item and 'items' in tables:
                kind_clause = "lower(trim(coalesce(m.kind, ''))) != 'chat'" if has_msg_kind else '1=1'
                msg_sql = (
                    f"SELECT {', '.join(msg_sel)} FROM messages m "
                    "LEFT JOIN items i ON i.id = m.item_id "
                    f"WHERE m.acked_at IS NULL AND ({kind_clause} "
                    "OR (i.id IS NOT NULL AND lower(trim(coalesce(i.status, ''))) NOT IN ('done', 'closed', 'cancelled')))"
                )
            else:
                kind_clause = " AND lower(trim(coalesce(m.kind, ''))) != 'chat'" if has_msg_kind else ''
                msg_sql = f"SELECT {', '.join(msg_sel)} FROM messages m WHERE m.acked_at IS NULL{kind_clause}"
            try:
                msg_rows = conn.execute(msg_sql).fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying messages table: {error}') from error
            for msg_row in msg_rows:
                for val in msg_row:
                    if val:
                        art_norm = _extract_artifact_rel_ref(str(val))
                        if art_norm and '/' in str(val):
                            liveness.open_item_data_refs.add(art_norm)
                        _record_open_item_text(str(val))

        if 'merges' in tables:
            mcols = _table_columns(conn, 'merges')
            req_m = {'id', 'status', 'branch'}
            if not req_m.issubset(mcols):
                raise LivenessError(
                    f'PeerSwarm merges table missing required columns {sorted(req_m - mcols)}: {db_path}'
                )
            try:
                m_rows = conn.execute(
                    "SELECT id, branch FROM merges WHERE status IN ('pending', 'testing', 'approved')"
                ).fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying merges table: {error}') from error
            for mid, br in m_rows:
                if br:
                    m_name = _binding_basename_from_branch(br)
                    if m_name:
                        excluded_wt_names.add(m_name)
                    liveness.global_active_refs.append({
                        'label': f'active_merge:#{mid}', 'paths': [], 'tokens': [str(br)], 'text': '',
                    })

        if 'reviews' in tables:
            rcols = _table_columns(conn, 'reviews')
            req_r = {'id', 'status', 'artifact_path', 'branch'}
            if not req_r.issubset(rcols):
                raise LivenessError(
                    f'PeerSwarm reviews table missing required columns {sorted(req_r - rcols)}: {db_path}'
                )
            has_review_item_id = 'item_id' in rcols
            has_review_summary = 'summary' in rcols
            has_review_report = 'report_path' in rcols
            r_cols_sel = ['id', 'artifact_path', 'branch']
            if has_review_item_id:
                r_cols_sel.append('item_id')
            if has_review_summary:
                r_cols_sel.append('summary')
            if has_review_report:
                r_cols_sel.append('report_path')
            r_select = ', '.join(r_cols_sel)
            try:
                r_rows = conn.execute(
                    f"SELECT {r_select} FROM reviews "
                    "WHERE status IN ('pending', 'in_progress', 'changes_requested')"
                ).fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying reviews table: {error}') from error
            idx_r_iid = r_cols_sel.index('item_id') if has_review_item_id else -1
            idx_r_sum = r_cols_sel.index('summary') if has_review_summary else -1
            idx_r_rep = r_cols_sel.index('report_path') if has_review_report else -1
            for row_r in r_rows:
                rid, ap, br = row_r[0], row_r[1], row_r[2]
                # G2: Ignore stale reviews attached to done/closed/cancelled items (matches peerswarm/src/gc.rs #1016).
                if idx_r_iid >= 0 and row_r[idx_r_iid] is not None:
                    r_iid = _parse_positive_item_id(row_r[idx_r_iid])
                    if r_iid is not None and r_iid in liveness.closed_item_ids:
                        continue
                if ap:
                    art_norm = _extract_artifact_rel_ref(str(ap))
                    if art_norm:
                        liveness.open_item_data_refs.add(art_norm)
                    _record_open_item_text(str(ap))
                if idx_r_sum >= 0 and row_r[idx_r_sum]:
                    _record_open_item_text(str(row_r[idx_r_sum]))
                if idx_r_rep >= 0 and row_r[idx_r_rep]:
                    rep_norm = _extract_artifact_rel_ref(str(row_r[idx_r_rep]))
                    if rep_norm:
                        liveness.open_item_data_refs.add(rep_norm)
                    _record_open_item_text(str(row_r[idx_r_rep]))
                r_name = _binding_basename_from_branch(br)
                if r_name:
                    excluded_wt_names.add(r_name)
                paths = [str(ap)] if ap else []
                tokens = [str(br)] if br else []
                if paths or tokens:
                    liveness.global_active_refs.append({
                        'label': f'active_review:#{rid}', 'paths': paths, 'tokens': tokens, 'text': '',
                    })

        if 'subagents' in tables:
            scols = _table_columns(conn, 'subagents')
            req_s = {'id', 'status', 'worktree_path'}
            if not req_s.issubset(scols):
                raise LivenessError(
                    f'PeerSwarm subagents table missing required columns {sorted(req_s - scols)}: {db_path}'
                )
            try:
                s_rows = conn.execute(
                    "SELECT id, worktree_path FROM subagents WHERE status = 'running'"
                ).fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying subagents table: {error}') from error
            for sid, wp in s_rows:
                if wp:
                    s_name = _binding_basename_from_path(wp)
                    if s_name:
                        excluded_wt_names.add(s_name)
                    liveness.global_active_refs.append({
                        'label': f'active_subagent:#{sid}', 'paths': [str(wp)], 'tokens': [], 'text': '',
                    })

        if 'worktrees' in tables:
            wcols = _table_columns(conn, 'worktrees')
            req_w = {'path', 'item_id'}
            if not req_w.issubset(wcols):
                raise LivenessError(
                    f'PeerSwarm worktrees table missing required columns {sorted(req_w - wcols)}: {db_path}'
                )
            has_w_branch = 'branch' in wcols
            has_w_task_slug = 'task_slug' in wcols
            has_w_status = 'status' in wcols
            w_select = ['path', 'item_id']
            if has_w_branch:
                w_select.append('branch')
            if has_w_task_slug:
                w_select.append('task_slug')
            if has_w_status:
                w_select.append('status')
            try:
                w_rows = conn.execute(f'SELECT {", ".join(w_select)} FROM worktrees').fetchall()
            except sqlite3.Error as error:
                raise LivenessError(f'failed querying worktrees table: {error}') from error
            liveness.worktree_item_ids = _build_worktree_item_map((r[0], r[1]) for r in w_rows)
            idx_br = w_select.index('branch') if has_w_branch else -1
            idx_slug = w_select.index('task_slug') if has_w_task_slug else -1
            idx_st = w_select.index('status') if has_w_status else -1
            for w_row in w_rows:
                w_path = w_row[0]
                w_iid = _parse_positive_item_id(w_row[1])
                w_path_name = _binding_basename_from_path(w_path)
                w_br_name = _binding_basename_from_branch(w_row[idx_br]) if idx_br >= 0 else ''
                w_slug_name = _binding_basename_from_path(w_row[idx_slug]) if idx_slug >= 0 else ''
                w_st_norm = str(w_row[idx_st] or '').strip().lower() if idx_st >= 0 else ''
                w_status_active = bool(w_st_norm) and w_st_norm not in _CLOSED_WORKTREE_STATUSES
                is_closed_wt = (
                    not w_status_active
                    and w_iid is not None
                    and w_iid in liveness.closed_item_ids
                    and w_iid not in liveness.active_item_ids
                )
                if is_closed_wt:
                    if closed_wt_candidates is not None:
                        for nm in (w_path_name, w_br_name):
                            if nm:
                                closed_wt_candidates.add(nm)
                else:
                    for nm in (w_path_name, w_br_name, w_slug_name):
                        if nm:
                            excluded_wt_names.add(nm)

        if closed_wt_candidates is not None:
            liveness.closed_worktree_names = closed_wt_candidates - excluded_wt_names
        else:
            liveness.closed_worktree_names = None
    finally:
        conn.close()

    return liveness


# ------------------------- Systemd User Units & Host Lease Acquisition -------------------------


def collect_systemd_user_unit_refs(systemctl_bin: str = 'systemctl') -> list[dict]:
    """Inspect active/activating/reloading/deactivating peerswarm-cuteafd-* user units (N5)."""
    if not shutil.which(systemctl_bin):
        return []
    try:
        probe = subprocess.run(
            [systemctl_bin, '--user', 'is-system-running'],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    state_text = probe.stdout.strip()
    if state_text not in ('running', 'degraded'):
        return []

    try:
        listed = subprocess.run(
            [
                systemctl_bin, '--user', 'list-units',
                '--type=service,timer',
                '--state=active,activating,reloading,deactivating',
                '--no-legend', '--no-pager', '--plain',
                'peerswarm-cuteafd-*',
            ],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LivenessError(f'systemctl --user list-units failed: {error}') from error
    if listed.returncode != 0:
        raise LivenessError(f'systemctl --user list-units exited {listed.returncode}: {listed.stderr.strip()}')

    own_unit = (os.environ.get('PEERSWARM_JOB_UNIT') or '').strip()
    own_unit_names = set()
    if own_unit:
        own_unit_names.add(own_unit)
        if not own_unit.endswith(('.service', '.timer')):
            own_unit_names.add(f'{own_unit}.service')

    units: list[str] = []
    for line in listed.stdout.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 4:
            continue
        unit_name, _load, _active, sub = parts[0], parts[1], parts[2], parts[3]
        if sub in ('dead', 'exited', 'failed'):
            continue
        if unit_name in own_unit_names:
            continue
        units.append(unit_name)
    if not units:
        return []

    details: dict[str, dict[str, str]] = {}
    try:
        shown = subprocess.run(
            [
                systemctl_bin, '--user', 'show',
                '--property=Id,WorkingDirectory,ExecStart,Description',
                '--', *units,
            ],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise LivenessError(f'systemctl --user show failed: {error}') from error
    if shown.returncode != 0:
        raise LivenessError(f'systemctl --user show exited {shown.returncode}: {shown.stderr.strip()}')

    cur_block: dict[str, str] = {}
    for line in shown.stdout.splitlines() + ['']:
        if not line.strip():
            uid = cur_block.get('Id', '').strip()
            if uid:
                details[uid] = cur_block
            cur_block = {}
            continue
        if '=' in line:
            k, v = line.split('=', 1)
            cur_block[k] = v

    refs: list[dict] = []
    for unit_name in units:
        blk = details.get(unit_name, {})
        tokens = [unit_name]
        m = SYSTEMD_UNIT_SLUG_RE.match(unit_name)
        if m and m.group(1):
            tokens.append(m.group(1))
        desc = blk.get('Description', '').strip()
        if ':' in desc:
            tail = desc.rsplit(':', 1)[-1].strip()
            if tail:
                tokens.append(tail)
        workdir = blk.get('WorkingDirectory', '').strip()
        exec_start = blk.get('ExecStart', '').strip()
        refs.append({
            'label': f'systemd_unit:{unit_name}',
            'paths': [workdir] if workdir else [],
            'tokens': sorted(set(t for t in tokens if t)),
            'text': ' '.join(t for t in (desc, exec_start) if t),
        })
    return refs


def _resolve_peerswarm_bin(repo_root: Path, explicit_bin: str | None = None) -> str | None:
    if explicit_bin:
        return explicit_bin if shutil.which(explicit_bin) or Path(explicit_bin).is_file() else None
    env_bin = (os.environ.get('PEERSWARM_BIN') or '').strip()
    if env_bin:
        return env_bin if (shutil.which(env_bin) or Path(env_bin).is_file()) else None
    candidate = repo_root / 'peerswarm/target/release/peerswarm'
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    return shutil.which('peerswarm')


@contextmanager
def acquire_peerswarm_host_lease(
    inventory: ClusterInventory,
    spec: HostSpec,
    lock_name: str,
    *,
    mode: str,
    actor: str,
    max_run_secs: int,
    wait_secs: int = 0,
    exclusive: bool = False,
    peerswarm_bin: str | None = None,
):
    """Hold a PeerSwarm host lease for this host session (I7 shared; I-B --exclusive for Phase 3).

    Uses --wait 0 for standard locks (fail fast when busy/queued) and a short wait
    (PRESSURE_CHECK_WAIT_SECS = 8) for pressure_check=true locks like maxq-build.
    """
    if not lock_name:
        yield LeaseGrant(
            acquired=False,
            lock='',
            exclusive=exclusive,
            status='error',
            skip_reason='no_host_lock_configured',
            detail=f'no PeerSwarm resource lock configured for host {spec.name!r}',
        )
        return

    exe = _resolve_peerswarm_bin(inventory.repo_root, peerswarm_bin)
    if not exe:
        yield LeaseGrant(
            acquired=False,
            lock=lock_name,
            exclusive=exclusive,
            status='error',
            skip_reason='peerswarm_binary_missing',
            detail='peerswarm executable not found; refusing to run without host lease',
        )
        return

    tmp_dir = tempfile.TemporaryDirectory(prefix=f'cache-gc-lease-{spec.name}-')
    ready_file = Path(tmp_dir.name) / 'grant.json'
    wait_val = max(0, int(wait_secs))
    cmd = [
        exe,
        'resource', 'hold',
        '--root', str(inventory.repo_root),
        '--locks', lock_name,
        *(['--exclusive'] if exclusive else []),
        '--wait', str(wait_val),
        '--max-run', str(max(60, int(max_run_secs))),
        '--owner', actor,
        '--task', f'cache-gc-{mode}',
        '--ready-file', str(ready_file),
    ]
    busy_skip_reason = 'build_lock_busy' if exclusive else 'host_lease_unavailable'
    lease_kind_label = 'exclusive build lock' if exclusive else 'shared host lease'
    proc = None
    try:
        try:
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
            )
        except OSError as error:
            yield LeaseGrant(
                acquired=False,
                lock=lock_name,
                exclusive=exclusive,
                status='error',
                skip_reason='lease_spawn_failed',
                detail=f'failed spawning peerswarm resource hold: {error}',
            )
            return

        deadline = time.monotonic() + max(LEASE_READY_TIMEOUT_SECS, float(wait_val) + 15.0)
        granted_info = None
        ready_read_error: str | None = None
        while time.monotonic() < deadline:
            if ready_file.is_file():
                try:
                    granted_info = json.loads(ready_file.read_text(encoding='utf-8'))
                except (OSError, ValueError) as error:
                    ready_read_error = str(error)
                    granted_info = None
                break
            if proc.poll() is not None:
                break
            time.sleep(0.025)

        def _fail_grant(skip_reason: str, detail: str) -> LeaseGrant:
            if proc is not None and proc.poll() is None:
                proc.terminate()
            return LeaseGrant(
                acquired=False,
                lock=lock_name,
                exclusive=exclusive,
                status='error',
                skip_reason=skip_reason,
                detail=detail,
            )

        if ready_read_error is not None:
            yield _fail_grant(
                'lease_grant_malformed',
                f'peerswarm resource hold ready-file unreadable/malformed: {ready_read_error}',
            )
            return

        if granted_info is not None:
            if not isinstance(granted_info, dict):
                yield _fail_grant(
                    'lease_grant_malformed',
                    f'peerswarm resource hold ready-file root must be a JSON object (got {type(granted_info).__name__})',
                )
                return
            requested_locks = tuple(lk for lk in lock_name.split(',') if lk)
            granted_res = requested_locks
            raw_res = granted_info.get('resources')
            if raw_res is not None:
                if not isinstance(raw_res, list) or not all(isinstance(r, str) for r in raw_res):
                    yield _fail_grant(
                        'lease_grant_malformed',
                        f'peerswarm resource hold ready-file contained invalid resources: {raw_res!r}',
                    )
                    return
                granted_res = tuple(raw_res)
                missing_granted = [lk for lk in requested_locks if lk not in granted_res]
                if missing_granted:
                    yield _fail_grant(
                        'lease_grant_mismatch',
                        (
                            f'peerswarm resource hold granted {",".join(granted_res) or "<none>"} '
                            f'which is missing requested lock(s): {",".join(missing_granted)}'
                        ),
                    )
                    return
            elif exclusive:
                yield _fail_grant(
                    'lease_grant_malformed',
                    'peerswarm resource hold ready-file missing resources list for --exclusive lease',
                )
                return
            if exclusive and 'exclusive' in granted_info and granted_info.get('exclusive') is not True:
                yield _fail_grant(
                    'lease_not_exclusive',
                    f'peerswarm resource hold granted non-exclusive ticket for --exclusive request {lock_name!r}',
                )
                return
            seq = granted_info.get('ticket_seq')
            if seq is not None and (isinstance(seq, bool) or not isinstance(seq, int)):
                yield _fail_grant(
                    'lease_grant_malformed',
                    f'peerswarm resource hold ready-file ticket_seq is malformed: {seq!r}',
                )
                return
            yield LeaseGrant(
                acquired=True,
                lock=lock_name,
                ticket_seq=seq,
                exclusive=exclusive,
                status='ok',
                granted_resources=granted_res,
            )
            return

        # Lease was NOT granted within ready timeout or exited immediately.
        rc = proc.poll()
        if rc is None:
            proc.terminate()
            try:
                _, err_text = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                _, err_text = proc.communicate()
            excl_flag = ' --exclusive' if exclusive else ''
            yield LeaseGrant(
                acquired=False,
                lock=lock_name,
                exclusive=exclusive,
                status='skipped',
                skip_reason=busy_skip_reason,
                detail=(
                    f'peerswarm resource hold --locks {lock_name}{excl_flag} --wait {wait_val} '
                    f'timed out: {(err_text or "").strip()}'
                ),
            )
            return

        err_text = (proc.stderr.read() if proc.stderr else '').strip()
        if rc in (75, 124):
            # peerswarm/src/resource.rs exits 75 (EXIT_WAIT_TIMEOUT) when wait expires; accept 124 too.
            yield LeaseGrant(
                acquired=False,
                lock=lock_name,
                exclusive=exclusive,
                status='skipped',
                skip_reason=busy_skip_reason,
                detail=f'{lease_kind_label} {lock_name!r} unavailable (--wait {wait_val}, exit {rc}): {err_text}',
            )
            return
        if rc == 77:
            yield LeaseGrant(
                acquired=False,
                lock=lock_name,
                exclusive=exclusive,
                status='error',
                skip_reason='nested_lock_refused',
                detail=f'nested lock refused for {lock_name!r}: {err_text}',
            )
            return
        yield LeaseGrant(
            acquired=False,
            lock=lock_name,
            exclusive=exclusive,
            status='error',
            skip_reason='lease_acquisition_failed',
            detail=f'peerswarm resource hold --locks {lock_name} exited {rc}: {err_text}',
        )
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if proc.stderr is not None:
                try:
                    proc.stderr.close()
                except OSError:
                    pass
        tmp_dir.cleanup()


# ------------------------- Coordinator Shared Context (Fail Closed) -------------------------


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


def _parse_positive_item_id(raw: object) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if text.isdigit():
        val = int(text)
        if val > 0:
            return val
    return None


def _normalized_abs_path_keys(raw: str) -> set[str]:
    cleaned = raw.strip()
    if not cleaned or not os.path.isabs(cleaned):
        return set()
    keys = {os.path.normpath(cleaned)}
    try:
        keys.add(os.path.realpath(cleaned))
    except OSError:
        pass
    return keys


def _build_worktree_item_map(rows: Iterable[tuple[object, object]]) -> dict[str, int | None]:
    """Map normalized/canonical absolute worktree paths to an unambiguous item_id or None.

    A path maps to ``None`` (fail-closed) when its ``worktrees.item_id`` is NULL/invalid or when
    multiple rows normalize/resolve to the same path with conflicting values.
    """
    raw_vals: dict[str, set[int | None]] = {}
    for raw_path, raw_item in rows:
        if not isinstance(raw_path, str):
            continue
        keys = _normalized_abs_path_keys(raw_path)
        if not keys:
            continue
        item_val = _parse_positive_item_id(raw_item)
        for key in keys:
            raw_vals.setdefault(key, set()).add(item_val)
    resolved: dict[str, int | None] = {}
    for key, vals in raw_vals.items():
        if len(vals) == 1:
            resolved[key] = next(iter(vals))
        else:
            resolved[key] = None
    return resolved


def _resolve_worktree_item_id(
    workdir_cand_sets: list[set[str]],
    norm_worktree_items: Mapping[str, int | None],
    norm_ignored_workdirs: set[str],
) -> int | None:
    """Resolve an item-less wip-slots record's workdir strictly against worktrees.item_id.

    Returns an unambiguous positive ``item_id`` ONLY when every recorded workdir path resolves
    canonically to a matching ``worktrees`` row with the same non-NULL ``item_id`` and does not
    alias an ignored root (e.g. main checkout). Otherwise returns ``None`` (fail closed).
    """
    if not workdir_cand_sets or not norm_worktree_items:
        return None
    resolved_items: set[int] = set()
    for cand_set in workdir_cand_sets:
        if not cand_set or (cand_set & norm_ignored_workdirs):
            return None
        matched_vals = {norm_worktree_items[c] for c in cand_set if c in norm_worktree_items}
        if len(matched_vals) != 1:
            return None
        only = next(iter(matched_vals))
        if only is None:
            return None
        resolved_items.add(only)
    if len(resolved_items) == 1:
        return next(iter(resolved_items))
    return None


def _parse_superseded_by(raw: object, default_instance: str) -> dict | None:
    """Parse #829 superseded_by ({wip_instance, slot, revision} dict or string form)."""
    if raw is None:
        return None
    if isinstance(raw, dict):
        slot = str(raw.get('slot') or '').strip()
        inst_raw = raw.get('wip_instance') if 'wip_instance' in raw else raw.get('instance')
        inst = str(inst_raw or '').strip()
        rev = str(raw.get('revision') or '').strip() or None
        if not slot:
            return {'valid': False}
        return {'valid': True, 'wip_instance': inst, 'slot': slot, 'revision': rev}
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        if ':' in text:
            inst, slot = (p.strip() for p in text.split(':', 1))
        else:
            inst, slot = default_instance, text
        if not slot:
            return {'valid': False}
        return {'valid': True, 'wip_instance': inst, 'slot': slot, 'revision': None}
    return {'valid': False}


def _read_wip_slot_records(cache_root: Path) -> list[tuple[Path, float, dict]]:
    """Read & validate all ROOT/wip-slots/**/*.json files (fail closed on symlink/unreadable/bad JSON)."""
    slots_dir = cache_root / 'wip-slots'
    try:
        st_slots = os.lstat(slots_dir)
    except FileNotFoundError:
        return []
    except OSError as error:
        raise LivenessError(f'cannot stat wip-slots directory ({slots_dir}): {error}') from error
    if not stat.S_ISDIR(st_slots.st_mode):
        raise LivenessError(f'wip-slots is not a real directory (symlink or non-dir): {slots_dir}')
    try:
        entries = sorted(slots_dir.iterdir())
    except OSError as error:
        raise LivenessError(f'cannot read wip-slots directory ({slots_dir}): {error}') from error
    json_files: list[Path] = []
    for entry in entries:
        try:
            est = os.lstat(entry)
        except OSError as error:
            raise LivenessError(f'cannot stat wip-slots entry ({entry}): {error}') from error
        if stat.S_ISLNK(est.st_mode):
            raise LivenessError(f'refusing symlink inside wip-slots ({entry})')
        if stat.S_ISREG(est.st_mode) and entry.suffix == '.json':
            json_files.append(entry)
        elif stat.S_ISDIR(est.st_mode):
            try:
                sub_entries = sorted(entry.iterdir())
            except OSError as error:
                raise LivenessError(f'cannot read wip-slots subdirectory ({entry}): {error}') from error
            for sub in sub_entries:
                try:
                    sst = os.lstat(sub)
                except OSError as error:
                    raise LivenessError(f'cannot stat wip-slots file ({sub}): {error}') from error
                if stat.S_ISLNK(sst.st_mode):
                    raise LivenessError(f'refusing symlink inside wip-slots ({sub})')
                if stat.S_ISREG(sst.st_mode) and sub.suffix == '.json':
                    json_files.append(sub)
    records: list[tuple[Path, float, dict]] = []
    for path in json_files:
        try:
            st = path.lstat()
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            raise LivenessError(f'unreadable or malformed wip-slots file ({path}): {error}') from error
        if not isinstance(data, dict):
            raise LivenessError(f'wip-slots file root must be a JSON object ({path})')
        records.append((path, st.st_mtime, data))
    return records


def _build_item_policy_payload(
    liveness: PeerswarmLiveness,
    *,
    include_logit_refs: bool = False,
) -> dict:
    payload = {
        'has_job_item_id': liveness.has_job_item_id,
        'has_job_finished_at': liveness.has_job_finished_at,
        'items_table_present': liveness.items_table_present,
        'logit_dump_missing_tables': list(liveness.logit_dump_missing_tables),
        'logit_dump_missing_columns': list(liveness.logit_dump_missing_columns),
        'active_item_ids': sorted(liveness.active_item_ids),
        'open_item_ids': sorted(liveness.open_item_ids),
        'closed_item_ids': sorted(liveness.closed_item_ids),
        'item_last_job_end_ts': {str(k): v for k, v in liveness.item_last_job_end_ts.items()},
        'item_unparseable_job_ts': sorted(liveness.item_unparseable_job_ts),
        'item_owner_by_id': {str(k): v for k, v in liveness.item_owner_by_id.items()},
        'itemless_live_peers': sorted(liveness.itemless_live_peers),
        'itemless_live_unknown_owner': liveness.itemless_live_unknown_owner,
        'open_item_data_refs': sorted(liveness.open_item_data_refs),
    }
    if include_logit_refs:
        payload['open_item_ref_tokens'] = sorted(liveness.open_item_ref_tokens)
        payload['finished_job_item_by_id'] = {
            str(k): v for k, v in liveness.finished_job_item_by_id.items()
        }
    return payload


def _build_superseded_and_source_payload(
    wip_records: list[tuple[Path, float, dict]],
    liveness: PeerswarmLiveness,
    active_refs: list[dict],
    *,
    now_ts: float,
    ignore_workdirs: set[str] | frozenset[str] = frozenset(),
    include_logit_refs: bool = False,
) -> tuple[dict, list[dict], dict]:
    """Evaluate simple Review #3045 policy for superseded WIP slots and build source-checkout attribution."""
    item_policy = _build_item_policy_payload(liveness, include_logit_refs=include_logit_refs)
    norm_wt = _build_worktree_item_map(liveness.worktree_item_ids.items()) if liveness.worktree_item_ids else {}
    norm_ign = {k for iw in ignore_workdirs if iw for k in _normalized_abs_path_keys(iw)}
    norm_act_wd = {k for w in liveness.active_job_workdirs if w and not (_normalized_abs_path_keys(w) & norm_ign) for k in _normalized_abs_path_keys(w)}
    live_br_refs = [r for r in active_refs if not str(r.get('label') or '').startswith(('active_item:#', 'active_review:#', 'active_merge:#'))]

    # Some valid slot names (e.g. tmp) are ignored by generic token matching.
    registered = {r['registered_slot']: r['label'] for r in active_refs if r.get('registered_slot')}
    task_attr = {k: {'item_ids': set(v['item_ids']), 'owners': set(v['owners'])} for k, v in liveness.job_task_attribution.items()}
    path_attr = {k: {'item_ids': set(v['item_ids']), 'owners': set(v['owners'])} for k, v in liveness.job_path_attribution.items()}
    slot_attr: dict[str, dict] = {}
    merged_sup: dict[tuple[str, str], dict] = {}
    sup_graph: dict[tuple[str, str], tuple[str, str]] = {}

    def _add_attr(bucket_map: dict, key: str, iid: int, owners: set[str]) -> None:
        b = bucket_map.setdefault(key, {'item_ids': set(), 'owners': set()})
        b['item_ids'].add(iid)
        b['owners'].update(owners)

    for _path, _mtime, data in wip_records:
        inst, slot = str(data.get('wip_instance') or '').strip(), str(data.get('slot') or '').strip()
        if not slot:
            continue
        raw_item = data.get('item_id')
        has_exp = raw_item is not None and (not isinstance(raw_item, str) or raw_item.strip() != '')
        item_id = _parse_positive_item_id(raw_item) if has_exp else None
        wd_sets: list[set[str]] = []
        slot_act = f'referenced_by_{registered[slot]}' if slot in registered else ''
        for k in ('workdir', 'worktree', 'worktree_path'):
            if isinstance(v := data.get(k), str) and v.strip():
                wkeys = _normalized_abs_path_keys(v.strip())
                wd_sets.append(wkeys)
                if not (wkeys & norm_ign) and (wkeys & norm_act_wd):
                    slot_act = f'active_workdir:{v.strip()}'
        if not has_exp and norm_wt and wd_sets:
            item_id = _resolve_worktree_item_id(wd_sets, norm_wt, norm_ign)
        owners = {o.strip().lower() for o in (data.get('owner'), liveness.item_owner_by_id.get(item_id) if item_id is not None else None) if isinstance(o, str) and o.strip()}
        sa = slot_attr.setdefault(f'{inst}:{slot}', {'item_id': item_id, 'owners': set()})
        sa['item_id'] = sa['item_id'] if sa['item_id'] is not None else item_id
        sa['owners'].update(owners)
        if item_id is not None:
            if tname := str(data.get('task') or '').strip():
                _add_attr(task_attr, tname, item_id, owners)
            for pkey in (pk for ws in wd_sets for pk in ws):
                matched_any = False
                for task_name in _BUILDS_TASK_PATH_RE.findall(pkey):
                    if task_name in host_agent.PROTECTED_BUILD_STORES or task_name.startswith('wip-'):
                        continue
                    matched_any = True
                    _add_attr(task_attr, task_name, item_id, owners)
                if matched_any:
                    _add_attr(path_attr, pkey, item_id, owners)
        parsed_sb = _parse_superseded_by(data.get('superseded_by'), inst)
        if parsed_sb is None:
            continue
        br = str(data.get('branch') or '').strip()
        if not slot_act and br and br.lower() not in _WIP_TOKEN_NOISE:
            if hits := host_agent._active_ref_reasons(live_br_refs, tokens=(br,)):
                slot_act = hits[0]
        pair = (inst, slot)
        if ex := merged_sup.get(pair):
            if ex['superseded_by'] != parsed_sb or (ex['item_id'] is not None and item_id is not None and ex['item_id'] != item_id):
                ex['conflict'] = True
            ex['item_id'] = ex['item_id'] if ex['item_id'] is not None else item_id
            ex['owners'].update(owners)
            ex['slot_active_reason'] = ex['slot_active_reason'] or slot_act
        else:
            merged_sup[pair] = {'wip_instance': inst, 'slot': slot, 'item_id': item_id, 'owners': set(owners),
                                'superseded_by': parsed_sb, 'conflict': False, 'slot_active_reason': slot_act}
        if parsed_sb.get('valid'):
            sup_graph[pair] = (parsed_sb['wip_instance'], parsed_sb['slot'])

    superseded_list: list[dict] = []
    for pair, rec in sorted(merged_sup.items()):
        sb = rec['superseded_by']
        has_cycle = False
        if sb.get('valid'):
            seen, cur = {pair}, sup_graph.get(pair)
            for _ in range(16):
                if cur is None:
                    break
                if cur in seen:
                    has_cycle = True
                    break
                seen.add(cur)
                cur = sup_graph.get(cur)
        if rec['conflict'] or not sb.get('valid') or has_cycle:
            msg = 'conflicting wip-slots metadata' if rec['conflict'] else ('malformed superseded_by' if not sb.get('valid') else 'superseded_by cycle')
            elig, istate, preason, hprot = False, '', f'protected: {msg}', False
        else:
            elig, istate, preason, hprot = host_agent._evaluate_simple_item_policy(rec['item_id'], rec['owners'], item_policy, now_ts)
        superseded_list.append({
            'wip_instance': rec['wip_instance'], 'slot': rec['slot'], 'item_id': rec['item_id'], 'owners': sorted(rec['owners']),
            'superseded_by': {'wip_instance': sb['wip_instance'], 'slot': sb['slot'], 'revision': sb.get('revision')} if sb.get('valid') else None,
            'policy_eligible': elig, 'item_state': istate, 'protect_reason': preason, 'hard_protect': hprot,
            'slot_active_reason': rec['slot_active_reason'],
        })
    src_attr = {
        'task_attribution': {k: {'item_ids': sorted(v['item_ids']), 'owners': sorted(v['owners'])} for k, v in task_attr.items() if v['item_ids']},
        'path_attribution': {k: {'item_ids': sorted(v['item_ids']), 'owners': sorted(v['owners'])} for k, v in path_attr.items() if v['item_ids']},
        'slot_attribution': {k: {'item_id': v['item_id'], 'owners': sorted(v['owners'])} for k, v in slot_attr.items() if v['item_id'] is not None},
    }
    return item_policy, superseded_list, src_attr


def _load_wip_slots_state(
    cache_root: Path,
    cutoff: float,
    active_refs: list[dict],
    coordinator_pins: list[dict],
    *,
    now_ts: float | None = None,
    active_item_ids: set[int] | frozenset[int] = frozenset(),
    active_workdirs: set[str] | frozenset[str] = frozenset(),
    ignore_workdirs: set[str] | frozenset[str] = frozenset(),
    worktree_item_ids: Mapping[str, int | None] | None = None,
    wip_records: list[tuple[Path, float, dict]] | None = None,
) -> tuple[dict[str, list[str]], set[str], set[str], dict[str, list[int]]]:
    """Inspect ROOT/wip-slots (fail closed on unreadable dir or malformed JSON: I5).

    Protects any slot touched within at least 24 hours (even under shorter `--older-than-hours`
    runs) or referenced by active refs / active job item_id / workdir / pins, while still allowing
    multi-day unreferenced slots (>24h, closed items) to be reclaimed cleanly.

    Returns ``(slots_map, recent_instances, active_instances, slot_item_ids)``, where
    ``slot_item_ids[inst]`` lists all attributed ``item_id`` values ONLY when every ``wip-slots``
    record for ``inst`` carries an explicit valid ``item_id`` or (when ``item_id`` is absent,
    null, or empty) an unambiguous ``workdir -> worktrees.item_id`` match. Legacy records without
    a matching ``worktrees`` row or with ``worktrees.item_id IS NULL`` stay untagged so scoped
    fail-closed blocking keeps them protected conservatively.
    """
    slots_map: dict[str, list[str]] = {}
    recent_instances: set[str] = set()
    active_instances: set[str] = set()
    raw_slot_items: dict[str, set[int]] = {}
    unattributed_instances: set[str] = set()
    slot_recent_cutoff = min(cutoff, now_ts - WIP_SLOT_MIN_RECENT_SECS) if now_ts is not None else cutoff
    norm_worktree_items = _build_worktree_item_map(worktree_item_ids.items()) if worktree_item_ids else {}
    norm_ignored_workdirs: set[str] = set()
    for iw in ignore_workdirs:
        if iw:
            norm_ignored_workdirs.add(os.path.normpath(iw))
            try:
                norm_ignored_workdirs.add(os.path.realpath(iw))
            except OSError:
                pass
    norm_active_workdirs: set[str] = set()
    for w in active_workdirs:
        if w:
            w_cands = {os.path.normpath(w)}
            try:
                w_cands.add(os.path.realpath(w))
            except OSError:
                pass
            # [N4] Ignore main-checkout workdir matches so slots built from main checkout rely on item_id/refs.
            if w_cands & norm_ignored_workdirs:
                continue
            norm_active_workdirs.update(w_cands)

    records = _read_wip_slot_records(cache_root) if wip_records is None else wip_records
    if not records:
        return slots_map, recent_instances, active_instances, {}

    for _path, mtime, data in records:
        inst = str(data.get('wip_instance') or '').strip()
        slot = str(data.get('slot') or '').strip()
        if not inst:
            continue
        if slot:
            slots_map.setdefault(inst, [])
            if slot not in slots_map[inst]:
                slots_map[inst].append(slot)
        if mtime >= slot_recent_cutoff:
            recent_instances.add(inst)
        raw_slot_item = data.get('item_id')
        has_explicit_item = (
            raw_slot_item is not None
            and (not isinstance(raw_slot_item, str) or raw_slot_item.strip() != '')
        )
        slot_item_int: int | None = _parse_positive_item_id(raw_slot_item) if has_explicit_item else None
        record_workdir_cands: list[set[str]] = []
        for wd_key in ('workdir', 'worktree', 'worktree_path'):
            raw_wd = data.get(wd_key)
            if raw_wd is None:
                continue
            if not isinstance(raw_wd, str):
                record_workdir_cands.append(set())
                continue
            wd_val = raw_wd.strip()
            if not wd_val:
                continue
            wd_cands = {os.path.normpath(wd_val)}
            try:
                wd_cands.add(os.path.realpath(wd_val))
            except OSError:
                pass
            if not (wd_cands & norm_ignored_workdirs) and (wd_cands & norm_active_workdirs):
                active_instances.add(inst)
            record_workdir_cands.append(_normalized_abs_path_keys(wd_val))
        if not has_explicit_item and norm_worktree_items and record_workdir_cands:
            slot_item_int = _resolve_worktree_item_id(
                record_workdir_cands,
                norm_worktree_items,
                norm_ignored_workdirs,
            )
        if slot_item_int is not None:
            raw_slot_items.setdefault(inst, set()).add(slot_item_int)
            if slot_item_int in active_item_ids:
                active_instances.add(inst)
        else:
            unattributed_instances.add(inst)
        branch_val = str(data.get('branch') or '').strip()
        if branch_val and branch_val.lower() not in _WIP_TOKEN_NOISE:
            has_sup = data.get('superseded_by') is not None
            branch_refs = (
                [
                    r for r in active_refs
                    if str(r.get('label') or '') != f'active_item:#{slot_item_int}'
                    and not str(r.get('label') or '').startswith(('active_review:#', 'active_merge:#'))
                ]
                if (has_sup and slot_item_int is not None)
                else active_refs
            )
            if host_agent._active_ref_reasons(branch_refs, tokens=(branch_val,)):
                active_instances.add(inst)

    pin_rels = {str(p.get('rel', '')) for p in coordinator_pins}
    for inst, s_list in slots_map.items():
        if any(
            rel in (f'builds/wip-{inst}', f'wip-run/{inst}')
            or rel.startswith(f'builds/wip-{inst}/')
            or rel.startswith(f'wip-run/{inst}/')
            for rel in pin_rels
        ):
            active_instances.add(inst)
            continue
        toks = tuple(t for t in (inst, f'wip-{inst}', *s_list) if t)
        if host_agent._active_ref_reasons(active_refs, tokens=toks):
            active_instances.add(inst)

    slot_item_ids: dict[str, list[int]] = {
        inst: sorted(iids)
        for inst, iids in raw_slot_items.items()
        if iids and inst not in unattributed_instances
    }
    return slots_map, recent_instances, active_instances, slot_item_ids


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
                return None
            oids = [pr['headRefOid'], *(item['commit']['oid'] for item in history['nodes'])]
            timeline = pr['timelineItems']
            if timeline['totalCount'] > len(timeline['nodes']):
                return None
            for event in timeline['nodes']:
                for side in ('beforeCommit', 'afterCommit'):
                    if event.get(side):
                        oids.append(event[side]['oid'])
            for oid in oids:
                commits.setdefault(oid, number)
        if not page['pageInfo']['hasNextPage']:
            return commits
        after = page['pageInfo']['endCursor']


def _collect_coordinator_placement_metadata(cache_root: Path) -> set[str]:
    """Propagate frozen sets and legacy current SparkInfer revisions to each host."""
    builds_dir = cache_root / 'builds'
    revs = host_agent._sealed_set_references(builds_dir)
    for store_name in host_agent.PLACEMENT_STORES:
        store_dir = builds_dir / store_name
        if not store_dir.exists() and not store_dir.is_symlink():
            continue
        cur = store_dir / 'current'
        if cur.is_symlink():
            resolved = Path(os.path.realpath(cur))
            real_store = Path(os.path.realpath(store_dir))
            if resolved.parent != real_store or not resolved.is_dir():
                raise LivenessError(f'invalid coordinator {store_name}/current symlink -> {resolved}')
            revs.update(host_agent._read_current_inputs_metadata(real_store, resolved))
        elif cur.exists():
            raise LivenessError(f'coordinator {store_name}/current is not a symlink: {cur}')
    return revs


# ------------------------- Reviewed Plan (--plan-in) Validation (I8) -------------------------


_EXCLUSIVE_HOSTS_SUPPORT_CACHE: dict[tuple[str, int], bool] = {}


def query_peerswarm_exclusive_hosts(
    inventory: ClusterInventory,
    *,
    ignore_ticket_seqs: set[int] | None = None,
    ignore_job_ids: set[int] | None = None,
    peerswarm_bin: str | None = None,
) -> dict | None:
    """Optional #585 integration: query `peerswarm resource exclusive-hosts --json` when supported.

    Returns parsed JSON dict containing ``hosts`` on success, or ``None`` when the installed
    ``peerswarm`` binary does not yet implement ``exclusive-hosts`` (falling back to direct SQLite).
    """
    exe = _resolve_peerswarm_bin(inventory.repo_root, peerswarm_bin)
    if not exe:
        return None
    try:
        mtime_ns = os.stat(exe).st_mtime_ns
    except OSError:
        mtime_ns = 0
    cache_key = (exe, mtime_ns)
    if _EXCLUSIVE_HOSTS_SUPPORT_CACHE.get(cache_key) is False:
        return None

    cmd = [exe, 'resource', 'exclusive-hosts', '--root', str(inventory.repo_root), '--json']
    for seq in sorted(ignore_ticket_seqs or ()):
        cmd.extend(['--ignore-ticket', str(int(seq))])
    for jid in sorted(ignore_job_ids or ()):
        cmd.extend(['--ignore-job', str(int(jid))])
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if res.returncode != 0:
        err_low = (res.stderr or '').lower()
        if any(tok in err_low for tok in ('unrecognized subcommand', 'unknown subcommand', 'unsupported', 'invalid subcommand')):
            _EXCLUSIVE_HOSTS_SUPPORT_CACHE[cache_key] = False
        return None
    try:
        data = json.loads(res.stdout)
    except ValueError:
        return None
    if not isinstance(data, dict) or not isinstance(data.get('hosts'), dict):
        return None
    _EXCLUSIVE_HOSTS_SUPPORT_CACHE[cache_key] = True
    return data


def _merge_exclusive_hosts_api(liveness: PeerswarmLiveness, api_data: dict) -> None:
    """Merge `peerswarm resource exclusive-hosts --json` in_use verdicts into PeerswarmLiveness."""
    hosts_map = api_data.get('hosts')
    if not isinstance(hosts_map, dict):
        return
    for hname, info in hosts_map.items():
        if not isinstance(info, dict) or not info.get('in_use'):
            continue
        raw_seq = info.get('ticket_seq')
        seq = int(raw_seq) if isinstance(raw_seq, int) else 0
        reason = str(info.get('reason') or 'exclusive_lease_held')
        state = 'queued' if 'queued' in reason else 'held'
        lease_kind = 'serving_lock' if 'serving' in reason else 'exclusive'
        raw_res = info.get('blocking_resources') or []
        res_tuple = tuple(str(r) for r in raw_res if isinstance(r, str))
        # G7: If SQLite liveness already narrowed a coarse `sparks` serving_lock ticket to an
        # explicit subset of Sparks (with zero unnarrowed sparks tickets), do not re-widen it
        # onto untargeted Sparks from an older binary.
        if (
            lease_kind == 'serving_lock'
            and seq
            and seq in liveness.narrowed_sparks_ticket_seqs
            and not liveness.unnarrowed_sparks_ticket_seqs
            and res_tuple == ('sparks',)
        ):
            continue
        holder = str(info.get('holder') or '')
        existing = liveness.exclusive_hosts.get(hname, [])
        if seq and any(e.seq == seq for e in existing):
            continue
        existing.append(ExclusiveLease(
            seq=seq,
            state=state,
            resources=res_tuple,
            owner=holder,
            task=reason,
            command='',
            lease_kind=lease_kind,
        ))
        liveness.exclusive_hosts[hname] = existing


def _plan_content_sha256(report: dict) -> str:
    """Canonical SHA-256 over a plan JSON object excluding its own ``plan_sha256`` field."""
    body = {k: v for k, v in report.items() if k != 'plan_sha256'}
    raw = json.dumps(body, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def load_and_validate_plan_in(
    plan_path: Path,
    *,
    target_hosts: list[HostSpec],
    cache_root: Path,
    now_dt: dt.datetime,
    max_age_minutes: float = DEFAULT_PLAN_MAX_AGE_MINUTES,
    cleanup_class: str = 'scraps',
    no_kache: bool = False,
    allow_busy: bool = False,
) -> dict[str, dict]:
    """Load & strictly validate a reviewed --plan JSON artifact for --apply --plan-in FILE (I8)."""
    max_age_minutes = _validate_finite_positive_float(
        max_age_minutes, '--plan-max-age-minutes', scale_to_secs=60.0, now_ts=now_dt.timestamp(),
    )
    if not plan_path.is_file():
        raise ConfigError(f'--plan-in file not found: {plan_path}')
    try:
        raw_plan_bytes = plan_path.read_bytes()
        data = json.loads(raw_plan_bytes.decode('utf-8'))
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ConfigError(f'cannot read/parse --plan-in ({plan_path}): {error}') from error
    plan_file_sha256 = hashlib.sha256(raw_plan_bytes).hexdigest()
    if not isinstance(data, dict):
        raise ConfigError(f'--plan-in root must be a JSON object: {plan_path}')
    if data.get('schema') != 1:
        raise ConfigError(f'--plan-in unsupported schema {data.get("schema")!r} (expected 1): {plan_path}')
    if data.get('mode') != 'plan':
        raise ConfigError(f'--plan-in mode must be "plan" (got {data.get("mode")!r}): {plan_path}')
    plan_class = str(data.get('cleanup_class') or data.get('class') or 'scraps')
    if plan_class != cleanup_class:
        raise ConfigError(
            f'--plan-in cleanup class mismatch: plan was generated for --class {plan_class!r} '
            f'but --apply requested --class {cleanup_class!r} ({plan_path})'
        )
    if cleanup_class == 'logit-dumps':
        recorded_plan_sha = data.get('plan_sha256')
        expected_plan_sha = _plan_content_sha256(data)
        if not isinstance(recorded_plan_sha, str) or recorded_plan_sha != expected_plan_sha:
            raise ConfigError(
                f'--plan-in plan_sha256 missing or mismatch for --class logit-dumps ({plan_path}); '
                'plan may have been edited or corrupted — re-run --plan --plan-out FILE'
            )
    if bool(data.get('no_kache', False)) != bool(no_kache):
        raise ConfigError(
            f'--plan-in --no-kache mismatch: plan had no_kache={bool(data.get("no_kache", False))} '
            f'but --apply requested no_kache={bool(no_kache)} ({plan_path})'
        )
    raw_plan_allow_busy = data.get('allow_busy', False)
    if not isinstance(raw_plan_allow_busy, bool):
        raise ConfigError(
            f'--plan-in invalid allow_busy value {raw_plan_allow_busy!r} (expected boolean): {plan_path}'
        )
    if raw_plan_allow_busy != bool(allow_busy):
        raise ConfigError(
            f'--plan-in --allow-busy mismatch: plan had allow_busy={raw_plan_allow_busy} '
            f'but --apply requested allow_busy={bool(allow_busy)} ({plan_path})'
        )

    raw_ts = data.get('generated_at_utc')
    if not isinstance(raw_ts, str) or not raw_ts.strip():
        raise ConfigError(f'--plan-in missing generated_at_utc: {plan_path}')
    try:
        plan_dt = host_agent._parse_utc(raw_ts)
    except ValueError as error:
        raise ConfigError(f'--plan-in invalid generated_at_utc {raw_ts!r}: {error}') from error
    age_secs = (now_dt - plan_dt).total_seconds()
    if age_secs > max_age_minutes * 60.0:
        raise ConfigError(
            f'reviewed plan is stale (age {age_secs / 60.0:.1f}m > --plan-max-age-minutes {max_age_minutes:g}m): '
            f'{plan_path}; re-run --plan first'
        )
    if age_secs < -300.0:
        raise ConfigError(f'reviewed plan timestamp {raw_ts!r} is >5m in the future relative to UTC now: {plan_path}')

    raw_hosts = data.get('hosts')
    if not isinstance(raw_hosts, list):
        raise ConfigError(f'--plan-in missing "hosts" array: {plan_path}')
    plan_hosts_map: dict[str, dict] = {}
    for entry in raw_hosts:
        if isinstance(entry, dict) and isinstance(entry.get('host'), str):
            plan_hosts_map[entry['host']] = entry

    reviewed: dict[str, dict] = {}
    for spec in target_hosts:
        if spec.name not in plan_hosts_map:
            raise ConfigError(
                f'requested host {spec.name!r} is missing from reviewed plan {plan_path} '
                f'(plan hosts: {sorted(plan_hosts_map.keys())})'
            )
        ph = plan_hosts_map[spec.name]
        p_cache_root = ph.get('cache_root')
        if spec.is_local and p_cache_root and cache_root.exists():
            if host_agent.real(Path(p_cache_root)) != host_agent.real(cache_root):
                raise ConfigError(
                    f'reviewed plan local cache_root ({p_cache_root}) does not match --root ({cache_root})'
                )
        cands = ph.get('candidates') or []
        approved_cids: list[str] = []
        approved_paths: list[str] = []
        approved_inodes: dict[str, list[int]] = {}
        approved_file_fingerprints: dict[str, dict] = {}
        approved_logit_planned_unique_bytes: int = 0
        approved_path_deps: dict[str, list[str]] = {}
        approved_image_ids: list[str] = []
        approved_image_deps: dict[str, list[str]] = {}
        approved_image_refs: dict[str, dict[str, list[str]]] = {}
        approved_image_tags: dict[str, str] = {}
        approved_docker_build_cache = False
        for c in cands:
            if not isinstance(c, dict):
                continue
            kind = c.get('kind')
            meta = c.get('meta') if isinstance(c.get('meta'), dict) else {}
            deps = [
                str(x) for x in (meta.get('depends_on_container_ids') or ())
                if isinstance(x, str) and x
            ]
            if kind == 'wip_container':
                cid = c.get('id')
                if isinstance(cid, str) and cid:
                    approved_cids.append(cid)
            elif kind == 'docker_image_tag':
                tag_tgt = c.get('target')
                tag_iid = c.get('id') or meta.get('image_id')
                if isinstance(tag_tgt, str) and tag_tgt and isinstance(tag_iid, str) and tag_iid:
                    approved_image_tags[tag_tgt] = host_agent._normalize_image_id(tag_iid)
            elif kind == 'docker_image':
                iid = c.get('id')
                if isinstance(iid, str) and iid:
                    norm_iid = host_agent._normalize_image_id(iid)
                    approved_image_ids.append(norm_iid)
                    if deps:
                        approved_image_deps[norm_iid] = deps
                    if 'repo_tags' in meta or 'repo_digests' in meta:
                        approved_image_refs[norm_iid] = {
                            'repo_tags': [
                                str(t) for t in (meta.get('repo_tags') or ())
                                if isinstance(t, str) and t and t != '<none>:<none>'
                            ],
                            'repo_digests': [
                                str(d) for d in (meta.get('repo_digests') or ())
                                if isinstance(d, str) and d
                            ],
                        }
            elif kind == 'docker_build_cache':
                approved_docker_build_cache = True
            else:
                tgt = c.get('target')
                if isinstance(tgt, str) and tgt:
                    approved_paths.append(tgt)
                    ino = c.get('inode')
                    if isinstance(ino, dict) and 'dev' in ino and 'ino' in ino:
                        approved_inodes[tgt] = [int(ino['dev']), int(ino['ino'])]
                    if kind == 'work_data_logit_dump':
                        if (
                            not isinstance(ino, dict)
                            or 'dev' not in ino
                            or 'ino' not in ino
                            or 'size' not in meta
                            or 'mtime_ns' not in meta
                        ):
                            raise ConfigError(
                                f'--plan-in logit-dump candidate missing required inode/size/mtime_ns '
                                f'fingerprint ({tgt}) in {plan_path}'
                            )
                        planned_b = int(c.get('bytes', 0))
                        approved_logit_planned_unique_bytes += planned_b
                        fp_rec: dict[str, int | str] = {
                            'dev': int(ino['dev']),
                            'ino': int(ino['ino']),
                            'size': int(meta['size']),
                            'mtime_ns': int(meta['mtime_ns']),
                            'alloc_bytes': int(meta.get('alloc_bytes', planned_b)),
                            'planned_bytes': planned_b,
                            'rel': str(c.get('rel') or ''),
                        }
                        if meta.get('ctime_ns') is not None:
                            fp_rec['ctime_ns'] = int(meta['ctime_ns'])
                        approved_file_fingerprints[tgt] = fp_rec
                    if deps:
                        approved_path_deps[tgt] = deps
        reviewed[spec.name] = {
            'status': str(ph.get('status', 'error')),
            'reviewed_nest_wip': [c for c in cands if isinstance(c, dict) and c.get('kind') == 'sparknest_wip'],
            'cache_root': p_cache_root,
            'plan_in_sha256': plan_file_sha256,
            'approved_cids': approved_cids,
            'approved_paths': approved_paths,
            'approved_inodes': approved_inodes,
            'approved_file_fingerprints': approved_file_fingerprints,
            'approved_logit_planned_unique_bytes': (
                approved_logit_planned_unique_bytes if cleanup_class == 'logit-dumps' else None
            ),
            'approved_path_deps': approved_path_deps,
            'approved_image_ids': approved_image_ids,
            'approved_image_deps': approved_image_deps,
            'approved_image_refs': approved_image_refs,
            'approved_image_tags': approved_image_tags,
            'approved_docker_build_cache': approved_docker_build_cache,
            'present_wip_instances': (
                [str(x) for x in ph['present_wip_instances'] if isinstance(x, str) and x]
                if isinstance(ph.get('present_wip_instances'), list)
                else None
            ),
            'host_lease': ph.get('host_lease') if isinstance(ph.get('host_lease'), dict) else {},
            'plan_entry': ph,
        }
    return reviewed


# ------------------------- Local Subprocess & Remote SSH Execution -------------------------


def run_local_host_agent_subprocess(
    payload: dict,
    *,
    timeout_secs: int = DEFAULT_PLAN_TIMEOUT,
    python_bin: str = sys.executable,
    stream_stderr: bool = False,
) -> dict:
    """Run cache_gc_host_agent.py locally in a subprocess so --apply-timeout/--remote-timeout are enforced."""
    host = str(payload.get('host', 'local'))
    role = str(payload.get('role', 'coordinator'))
    mode = str(payload.get('mode', 'plan'))
    raw_in = json.dumps(payload)
    cmd = [python_bin, str(Path(host_agent.__file__).resolve())]

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
    except OSError as error:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'local host agent spawn failed: {error}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [str(error)],
            'totals': _empty_host_totals(),
        }

    def _feed_stdin():
        assert proc.stdin is not None
        try:
            proc.stdin.write(raw_in)
            proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _drain_stdout():
        assert proc.stdout is not None
        try:
            stdout_chunks.append(proc.stdout.read())
        except OSError:
            pass
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _drain_stderr():
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                stderr_chunks.append(line)
                if stream_stderr:
                    sys.stderr.write(line)
                    sys.stderr.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    t_in = threading.Thread(target=_feed_stdin, daemon=True)
    t_out = threading.Thread(target=_drain_stdout, daemon=True)
    t_err = threading.Thread(target=_drain_stderr, daemon=True)
    t_in.start()
    t_out.start()
    t_err.start()

    try:
        proc.wait(timeout=timeout_secs)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        t_in.join(timeout=2)
        t_out.join(timeout=2)
        t_err.join(timeout=2)
        if mode == 'apply':
            return {
                'host': host,
                'role': role,
                'status': 'apply_timeout_deletions_unknown',
                'deletions_unknown': True,
                'exit_code': 2,
                'error': (
                    f'local apply timed out after {timeout_secs}s; agent may have '
                    f'partially completed deletions — inspect '
                    f'{payload.get("cache_root") or "<cache_root>"}/{host_agent.AUDIT_LOG_FILE} '
                    f'for durable per-delete records'
                ),
                'candidates': [],
                'kept': [],
                'removed': [],
                'errors': [f'local apply timeout ({timeout_secs}s): deletions unknown'],
                'totals': _empty_host_totals(),
            }
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'local plan timed out after {timeout_secs}s',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [f'local plan timeout ({timeout_secs}s)'],
            'totals': _empty_host_totals(),
        }

    t_in.join(timeout=5)
    t_out.join(timeout=5)
    t_err.join(timeout=5)
    stdout_text = ''.join(stdout_chunks)
    stderr_text = ''.join(stderr_chunks)
    if proc.returncode != 0:
        detail = stderr_text.strip() or stdout_text.strip() or f'local agent exited {proc.returncode}'
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'local agent failed (exit {proc.returncode}): {detail}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [detail],
            'totals': _empty_host_totals(),
        }
    try:
        parsed = json.loads(stdout_text or '')
    except ValueError as error:
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': f'local agent returned invalid JSON: {error}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [str(error)],
            'totals': _empty_host_totals(),
        }
    if not isinstance(parsed, dict):
        return {
            'host': host,
            'role': role,
            'status': 'error',
            'exit_code': 2,
            'error': 'local agent JSON is not an object',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': ['invalid JSON root'],
            'totals': _empty_host_totals(),
        }
    return parsed


def run_remote_host_agent(
    host: str,
    payload: dict,
    *,
    timeout_secs: int = DEFAULT_PLAN_TIMEOUT,
    connect_timeout_secs: int = DEFAULT_SSH_CONNECT_TIMEOUT,
    ssh_bin: str = 'ssh',
    stream_stderr: bool = False,
) -> dict:
    """Execute cache_gc_host_agent.py on remote host over BatchMode SSH with JSON stdin/stdout."""
    _validate_hostname(host)
    mode = str(payload.get('mode', 'plan'))
    script_text = Path(host_agent.__file__).read_text(encoding='utf-8')
    envelope = json.dumps({'script': script_text, 'payload': payload,
                           'parity_manifest': host_agent.parity_manifest_text()})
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

    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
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

    def _feed_stdin():
        assert proc.stdin is not None
        try:
            proc.stdin.write(envelope)
            proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass

    def _drain_stdout():
        assert proc.stdout is not None
        try:
            stdout_chunks.append(proc.stdout.read())
        except OSError:
            pass
        finally:
            try:
                proc.stdout.close()
            except OSError:
                pass

    def _drain_stderr():
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                stderr_chunks.append(line)
                if stream_stderr:
                    sys.stderr.write(line)
                    sys.stderr.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stderr.close()
            except OSError:
                pass

    stdin_thread = threading.Thread(target=_feed_stdin, daemon=True)
    stdout_thread = threading.Thread(target=_drain_stdout, daemon=True)
    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stdin_thread.start()
    stdout_thread.start()
    stderr_thread.start()

    try:
        proc.wait(timeout=timeout_secs)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        stdin_thread.join(timeout=2)
        stdout_thread.join(timeout=2)
        stderr_thread.join(timeout=2)
        if mode == 'apply':
            # B1: Timed-out --apply MUST NOT be labeled unreachable/removed=[]; exit code 2!
            return {
                'host': host,
                'role': str(payload.get('role', 'remote')),
                'status': 'apply_timeout_deletions_unknown',
                'deletions_unknown': True,
                'exit_code': 2,
                'error': (
                    f'ssh apply timed out after {timeout_secs}s; remote agent may have '
                    f'completed or still be executing deletions — inspect '
                    f'{host}:<cache_root>/{host_agent.AUDIT_LOG_FILE} for durable per-delete records'
                ),
                'candidates': [],
                'kept': [],
                'removed': [],
                'errors': [f'apply timeout ({timeout_secs}s): deletions unknown'],
                'totals': _empty_host_totals(),
            }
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

    stdin_thread.join(timeout=5)
    stdout_thread.join(timeout=5)
    stderr_thread.join(timeout=5)
    stdout_text = ''.join(stdout_chunks)
    stderr_text = ''.join(stderr_chunks)
    if proc.returncode == 255:
        detail = stderr_text.strip() or 'ssh exited 255'
        if mode == 'apply':
            return {
                'host': host,
                'role': str(payload.get('role', 'remote')),
                'status': 'apply_timeout_deletions_unknown' if 'timed out' in detail.lower() else 'unreachable',
                'exit_code': 2 if 'timed out' in detail.lower() else 1,
                'error': f'host unreachable via ssh during apply: {detail}',
                'candidates': [],
                'kept': [],
                'removed': [],
                'errors': [detail],
                'totals': _empty_host_totals(),
            }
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

    if proc.returncode != 0:
        detail = stderr_text.strip() or (stdout_text or '').strip() or f'remote exited {proc.returncode}'
        return {
            'host': host,
            'role': str(payload.get('role', 'remote')),
            'status': 'error',
            'exit_code': 2,
            'error': f'remote agent failed (exit {proc.returncode}): {detail}',
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [detail],
            'totals': _empty_host_totals(),
        }

    try:
        parsed = json.loads(stdout_text or '')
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
    }


def _skipped_exclusive_host_report(spec: HostSpec, leases: list[ExclusiveLease]) -> dict:
    has_held = any(l.state == 'held' for l in leases)
    has_exclusive = any(l.lease_kind == 'exclusive' for l in leases)
    if has_exclusive:
        skip_reason = 'exclusive_lease_held' if has_held else 'exclusive_lease_queued'
    else:
        skip_reason = 'serving_lease_held' if has_held else 'serving_lease_queued'
    lease_summaries = [
        f'ticket #{l.seq} ({l.state}, kind={l.lease_kind}, owner={l.owner or "?"}, resources={",".join(l.resources)}'
        + (f', task={l.task}' if l.task else '') + ')'
        for l in leases
    ]
    return {
        'host': spec.name,
        'role': spec.role,
        'status': 'skipped',
        'skip_reason': skip_reason,
        'exit_code': 0,
        'ssh_invoked': False,
        'exclusive_leases': [
            {
                'seq': l.seq, 'state': l.state, 'kind': l.lease_kind, 'resources': list(l.resources),
                'owner': l.owner, 'task': l.task, 'command': l.command,
            }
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


def _lease_unavailable_host_report(spec: HostSpec, grant: LeaseGrant) -> dict:
    if grant.status == 'error':
        return {
            'host': spec.name,
            'role': spec.role,
            'status': 'error',
            'skip_reason': grant.skip_reason or 'lease_error',
            'exit_code': 2,
            'ssh_invoked': False,
            'error': grant.detail,
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [grant.detail],
            'totals': _empty_host_totals(),
        }
    return {
        'host': spec.name,
        'role': spec.role,
        'status': 'skipped',
        'skip_reason': grant.skip_reason or 'host_lease_unavailable',
        'exit_code': 0,
        'ssh_invoked': False,
        'error': None,
        'detail': grant.detail,
        'candidates': [],
        'kept': [],
        'removed': [],
        'errors': [],
        'totals': _empty_host_totals(),
    }


# ------------------------- Durable Per-Host Audit & Formatting (B1) -------------------------


def _write_atomic(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f'.{path.name}.{os.getpid()}.tmp'
    with open(tmp, 'w', encoding='utf-8') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def _append_host_audit_fsync(
    cache_root: Path,
    host_res: dict,
    *,
    ts: str,
    run_id: str,
    actor: str,
    actor_source: str,
    is_local: bool,
    session_id: str | None = None,
    cleanup_class: str = 'scraps',
    allow_busy: bool = False,
) -> None:
    """Immediately append + fsync one host's apply audit rows on the coordinator (B1)."""
    if not cache_root.is_dir():
        return
    audit_file = cache_root / host_agent.AUDIT_LOG_FILE
    session_fields = {'session': session_id, 'session_id': session_id} if session_id is not None else {}
    rows: list[dict] = []
    # Remote hosts wrote intent+result on their own disk; mirror their host_audit_rows onto coordinator too.
    if not is_local:
        for hrow in (host_res.get('host_audit_rows') or ()):
            if isinstance(hrow, dict):
                rows.append({**session_fields, **hrow} if session_fields else hrow)
    for item in (host_res.get('removed') or ()):
        rows.append({
            'timestamp_utc': ts,
            'run_id': run_id,
            **session_fields,
            'event': 'gc.remove',
            'actor': actor,
            'actor_source': actor_source,
            'cleanup_class': item.get('cleanup_class', cleanup_class),
            'allow_busy': bool(allow_busy),
            'host': host_res['host'],
            'kind': item.get('kind', ''),
            'target': item.get('target', ''),
            'bytes': int(item.get('bytes', 0)),
            'reason': item.get('reason', ''),
            'result': item.get('result', 'removed'),
        })
    summary_row = {
        'timestamp_utc': host_agent.utc_stamp(),
        'run_id': run_id,
        **session_fields,
        'event': (
            'gc.host_apply_timeout'
            if host_res.get('status') == 'apply_timeout_deletions_unknown'
            else 'gc.host_summary'
        ),
        'actor': actor,
        'actor_source': actor_source,
        'cleanup_class': cleanup_class,
        'allow_busy': bool(allow_busy),
        'host': host_res['host'],
        'status': host_res.get('status', ''),
        'skip_reason': host_res.get('skip_reason'),
        'deletions_unknown': bool(host_res.get('deletions_unknown', False)),
        'totals': host_res.get('totals', {}),
        'errors': host_res.get('errors', []),
    }
    rows.append(summary_row)
    try:
        host_agent.append_jsonl_fsync(audit_file, rows)
    except OSError as error:
        print(f'cache-gc: could not append audit log {audit_file}: {error}', file=sys.stderr, flush=True)


def _append_abort_audit_fsync(
    cache_root: Path,
    *,
    run_id: str,
    actor: str,
    actor_source: str,
    reason: str,
    completed_hosts: list[str],
    pending_hosts: list[str],
    session_id: str | None = None,
) -> None:
    if not cache_root.is_dir():
        return
    ts = host_agent.utc_stamp()
    session_fields = {'session': session_id, 'session_id': session_id} if session_id is not None else {}
    row = {
        'timestamp_utc': ts,
        'run_id': run_id,
        **session_fields,
        'event': 'gc.apply_aborted',
        'actor': actor,
        'actor_source': actor_source,
        'reason': reason,
        'completed_hosts': completed_hosts,
        'pending_hosts': pending_hosts,
    }
    try:
        host_agent.append_jsonl_fsync(cache_root / host_agent.AUDIT_LOG_FILE, [row])
    except OSError as error:
        print(f'cache-gc: could not append abort audit row: {error}', file=sys.stderr, flush=True)
    host_agent.append_gc_log(
        cache_root,
        f"{ts} multihost-apply ABORTED actor={actor} completed={','.join(completed_hosts) or 'none'} "
        f"pending={','.join(pending_hosts) or 'none'} reason={reason}",
        do_fsync=True,
    )


def _append_apply_summary_log(cache_root: Path, report: dict) -> None:
    if not cache_root.is_dir():
        return
    ts = report['generated_at_utc']
    actor = report['actor']
    totals = report['totals']
    sess = f" session={report['session']}" if report.get('session') else ''
    allow_busy_tok = ' allow_busy=true' if report.get('allow_busy') else ''
    summary = (
        f"{ts} multihost-apply actor={actor}{sess} class={report.get('cleanup_class', 'scraps')}{allow_busy_tok} "
        f"hosts={','.join(report['hosts_requested'])} "
        f"removed_containers={totals['removed_containers']} removed_paths={totals['removed_paths']} "
        f"removed_build_caches={totals.get('removed_build_caches', 0)} "
        f"reclaimed_alloc={_gib(totals['reclaimed_bytes_allocated'])} reclaimed_df={_gib(totals['reclaimed_bytes_df'])} "
        f"ok={totals['hosts_ok']} skipped={totals['hosts_skipped']} "
        f"lock_busy={totals.get('hosts_lock_busy', 0)} "
        f"unreachable={totals['hosts_unreachable']} errors={totals['hosts_error']}"
    )
    host_agent.append_gc_log(cache_root, summary, do_fsync=True)


def _gib(value: int | float) -> str:
    return f'{value / (1 << 30):.2f} GiB'


def format_human_report(report: dict, *, verbose: bool = False) -> str:
    """Format a crisp human-readable per-host report for --plan or --apply."""
    lines: list[str] = []
    mode_label = 'PLAN (read-only; pass --apply to remove)' if report['mode'] == 'plan' else 'APPLY'
    lines.append(f"=== CuteAFD Multi-Host cache-gc [{mode_label}] ===")
    sess_label = f" | session={report['session']}" if report.get('session') else ''
    allow_busy_label = ' | allow_busy=true' if report.get('allow_busy') else ''
    lines.append(
        f"UTC: {report['generated_at_utc']} | actor={report['actor']}{sess_label} | "
        f"class={report.get('cleanup_class', 'scraps')}{allow_busy_label} | "
        f"older_than={report['older_than_hours']:g}h | keep_newest_placements={report['keep_newest_placements']}"
    )
    if report.get('plan_in'):
        sha_part = f" (sha256={report['plan_in_sha256'][:16]}...)" if report.get('plan_in_sha256') else ''
        lines.append(f"Reviewed plan (--plan-in): {report['plan_in']}{sha_part}")
    if report.get('cleanup_class') == 'logit-dumps':
        lines.append(
            'Scope: local coordinator peerswarm.state/work/data/ only (remote hosts are not scanned)'
        )
    liveness_info = report.get('liveness') or {}
    active_jobs_val = liveness_info.get('active_jobs')
    active_tickets_val = liveness_info.get('active_tickets')
    liveness_str = (
        f"(active_jobs={active_jobs_val}, active_tickets={active_tickets_val})"
        if active_jobs_val is not None or active_tickets_val is not None
        else '(not inspected)'
    )
    lines.append(
        f"Hosts ({len(report['hosts_requested'])}): {', '.join(report['hosts_requested'])} | "
        f"PeerSwarm DB: {report['peerswarm_db']} {liveness_str}"
    )
    pins_active = report.get('coordinator_pins_active')
    pins_str = str(pins_active) if pins_active is not None else 'not inspected'
    lines.append(f"Coordinator pins: active={pins_str} | placement=frozen (#670)")
    scan_failures = liveness_info.get('script_scan_failures') or []
    if scan_failures:
        lines.append(
            f"WARNING: active script scan incomplete ({len(scan_failures)} failure(s); "
            f"scoped WIP containers, wip_root, wip_run, and Docker image/build-cache removal BLOCKED fail-closed):"
        )
        for sf in scan_failures[:12]:
            scope_parts: list[str] = []
            if sf.get('item_id') is not None:
                scope_parts.append(f"item=#{sf['item_id']}+untagged")
            else:
                scope_parts.append('untagged')
            if sf.get('scope_hosts'):
                scope_parts.append(f"hosts={','.join(sf['scope_hosts'])}")
            scope_tag = f" ({', '.join(scope_parts)})" if scope_parts else ''
            lines.append(
                f"  - {sf.get('source', '?')}{scope_tag} [{sf.get('reason', '?')}] "
                f"{sf.get('script', '?')}: {sf.get('detail', '')}"
            )
        if len(scan_failures) > 12:
            lines.append(f"  ... and {len(scan_failures) - 12} more script scan failures")
    pending_remote = liveness_info.get('remote_script_scan_pending') or []
    if pending_remote:
        lines.append(
            f"NOTE: remote script scan pending on unreachable/error host(s): {', '.join(pending_remote)}"
        )

    for h in report['hosts']:
        t = h.get('totals') or _empty_host_totals()
        lines.append('')
        header = f"--- Host: {h['host']} ({h.get('role', '')}) [status={h.get('status', '?')}] ---"
        lines.append(header)
        if h.get('status') == 'skipped':
            lines.append(f"  SKIPPED ({h.get('skip_reason')}): {h.get('detail') or h.get('error') or ''}")
            continue
        if h.get('status') == 'lock_busy':
            lines.append(f"  LOCK_BUSY ({h.get('skip_reason')}): {h.get('error') or h.get('detail') or ''}")
            continue
        if h.get('status') in ('unreachable', 'error', 'apply_timeout_deletions_unknown'):
            lines.append(f"  ERROR: {h.get('error')}")
            continue
        if h.get('cache_root'):
            app_classes = ', '.join(h.get('applicable_classes') or ['scraps'])
            lines.append(f"  cache_root: {h['cache_root']} | applicable_classes: [{app_classes}]")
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
        if h.get('frozen_usage'):
            lines.append(f"  {h['frozen_usage']}")
        for w in (h.get('warnings') or []):
            lines.append(f"  WARNING: {w}")

        if report['mode'] == 'plan':
            dk_plan_str = (
                f" docker_images={t.get('reclaimable_docker_images', 0)}"
                if (report.get('cleanup_class') in ('docker', 'all') or t.get('reclaimable_docker_images', 0))
                else ''
            )
            dk_kept_str = (
                f" docker_images={t.get('kept_docker_images', 0)}"
                if (report.get('cleanup_class') in ('docker', 'all') or t.get('kept_docker_images', 0))
                else ''
            )
            kept_bytes_val = int(t.get('kept_bytes', 0)) or sum(int(k.get('bytes', 0)) for k in (h.get('kept') or ()))
            kept_bytes_str = f" allocated={_gib(kept_bytes_val)}" if kept_bytes_val > 0 else ''
            lines.append(
                f"  reclaimable: containers={t['reclaimable_containers']} paths={t['reclaimable_paths']}{dk_plan_str} "
                f"allocated={_gib(t['reclaimable_bytes'])} | kept: containers={t['kept_containers']} paths={t['kept_paths']}{dk_kept_str}{kept_bytes_str}"
            )
            for item in h.get('candidates', ()):
                if item['kind'] == 'wip_container':
                    lines.append(
                        f"    [PLAN REMOVE] wip_container  state={item.get('state')} age={item.get('age_hours', 0):.1f}h  "
                        f"{item['target']} ({item.get('short_id')})  reason={item.get('reason')}"
                    )
                elif item['kind'] == 'docker_image':
                    lines.append(
                        f"    [PLAN REMOVE] docker_image          {_gib(item.get('bytes', 0)):>10}  "
                        f"age={item.get('age_hours', 0):.1f}h  {item['target']} ({item.get('short_id')})  reason={item.get('reason')}"
                    )
                elif item['kind'] == 'docker_image_tag':
                    lines.append(
                        f"    [PLAN UNTAG]  docker_image_tag      {_gib(0):>10}  "
                        f"age={item.get('age_hours', 0):.1f}h  {item['target']} ({item.get('short_id')})  reason={item.get('reason')}"
                    )
                else:
                    lines.append(
                        f"    [PLAN REMOVE] {item['kind']:21} {_gib(item.get('bytes', 0)):>10}  "
                        f"age={item.get('age_hours', 0):.1f}h  {item.get('rel') or item['target']}  reason={item.get('reason')}"
                    )
        else:
            dk_rem_str = (
                f" docker_images={t.get('removed_docker_images', 0)}"
                if (report.get('cleanup_class') in ('docker', 'all') or t.get('removed_docker_images', 0))
                else ''
            )
            lines.append(
                f"  removed: containers={t['removed_containers']} paths={t['removed_paths']}{dk_rem_str} "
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
                    kb = int(k.get('bytes', 0))
                    sz_str = f'{_gib(kb):>10}  ' if kb > 0 else ''
                    lines.append(
                        f"    [KEPT] {k['kind']:21} {sz_str}{k.get('rel') or k['target']}: {'; '.join(k.get('reasons', ()))}"
                    )
            else:
                reason_counts: dict[str, int] = {}
                notable: list[dict] = []
                for k in kept_items:
                    rs = k.get('reasons') or []
                    for r in rs:
                        key = r.split(':', 1)[0].split(' ', 1)[0]
                        reason_counts[key] = reason_counts.get(key, 0) + 1
                    if any(
                        r.removeprefix('rechecked:').startswith((
                            'evidence_pin', 'current_symlink_target', 'active_container_processes',
                            'active_gpu_process', 'referenced_by_', 'active_sparkinfer_revision',
                            'locked_', 'locked by active cpu-gate',
                            'locked by active wip build', 'cargo_package_cache_locked',
                            'in_use_by_process', 'live_driver_process', 'hard_protected',
                            'invalid_current_symlink', 'crosses_filesystem_mount', 'unreadable_user_procs',
                            'noatime_mount_cannot_verify_usage', 'mount_options_unreadable',
                            'active_job_unit', 'locked_by_active_remote_launcher',
                            'different_owner_uid', 'active_open_item', 'active_item',
                            'active_open_item_data_ref', 'active_open_item_ref_token',
                            'unattributed_no_item_id', 'unresolved_item_id',
                            'within_logit_dump_ttl_window', 'run_dir_age_scan_incomplete',
                            'not_in_approved_plan',
                            'not_cuteafd_snapshot', 'not_bound_to_closed_worktree',
                            'live_unix_socket_in_use', 'unix_sockets_unreadable',
                            'wip_liveness_incomplete', 'container_removed_this_run',
                            'active_script_scan_incomplete', 'protected:',
                            'locked by active wip-cards',
                            'used_by_container', 'protected_base_image', 'protected_latest_tag',
                            'protected_current_release_tag', 'protected_current_dev_toolchain',
                            'unmanaged_digest_pinned_image', 'docker_image_rm_conflict',
                            'image_tags_changed_', 'image_digests_changed_',
                            'active_docker_build_process', 'dependent_container_not_removed',
                        ))
                        for r in rs
                    ):
                        notable.append(k)
                summary_str = ', '.join(f'{k}={v}' for k, v in sorted(reason_counts.items()))
                lines.append(f"  kept breakdown ({len(kept_items)} items): {summary_str}")
                for k in notable[:25]:
                    kb = int(k.get('bytes', 0))
                    sz_str = f'{_gib(kb):>10}  ' if kb > 0 else ''
                    lines.append(
                        f"    [PROTECTED] {k['kind']:21} {sz_str}{k.get('rel') or k['target']}: {'; '.join(k.get('reasons', ()))}"
                    )
                if len(notable) > 25:
                    lines.append(f"    ... and {len(notable) - 25} more protected items (pass --verbose for full list)")

    gt = report['totals']
    lines.append('')
    lines.append('=== Cluster Totals ===')
    if report['mode'] == 'plan':
        dk_tot = (
            f" reclaimable_docker_images={gt.get('reclaimable_docker_images', 0)}"
            f" reclaimable_docker_bytes={_gib(gt.get('reclaimable_docker_bytes', 0))}"
            if (report.get('cleanup_class') in ('docker', 'all') or gt.get('reclaimable_docker_images', 0))
            else ''
        )
        lines.append(
            f"hosts_ok={gt['hosts_ok']} hosts_skipped={gt['hosts_skipped']} "
            f"hosts_lock_busy={gt.get('hosts_lock_busy', 0)} "
            f"hosts_unreachable={gt['hosts_unreachable']} hosts_error={gt['hosts_error']} | "
            f"reclaimable_containers={gt['reclaimable_containers']} reclaimable_paths={gt['reclaimable_paths']} "
            f"reclaimable_build_caches={gt.get('reclaimable_build_caches', 0)}{dk_tot} "
            f"reclaimable_allocated={_gib(gt['reclaimable_bytes'])}"
        )
    else:
        dk_tot_r = (
            f" removed_docker_images={gt.get('removed_docker_images', 0)}"
            f" reclaimed_docker_bytes={_gib(gt.get('reclaimed_docker_bytes', 0))}"
            if (report.get('cleanup_class') in ('docker', 'all') or gt.get('removed_docker_images', 0))
            else ''
        )
        lines.append(
            f"hosts_ok={gt['hosts_ok']} hosts_skipped={gt['hosts_skipped']} "
            f"hosts_lock_busy={gt.get('hosts_lock_busy', 0)} "
            f"hosts_unreachable={gt['hosts_unreachable']} hosts_error={gt['hosts_error']} | "
            f"removed_containers={gt['removed_containers']} removed_paths={gt['removed_paths']} "
            f"removed_build_caches={gt.get('removed_build_caches', 0)}{dk_tot_r} "
            f"reclaimed_allocated={_gib(gt['reclaimed_bytes_allocated'])} reclaimed_df={_gib(gt['reclaimed_bytes_df'])}"
        )
    return '\n'.join(lines) + '\n'


def _collect_coordinator_live_pids(proc_root: Path = Path('/proc')) -> tuple[list[int] | None, list[str]]:
    """Collect live PIDs and any active ``wip.sh`` processes on the coordinator host (``raptor``).

    Returns ``(sorted_pids_or_None, active_wip_sh_procs)``. Returns ``(None, [])`` when
    ``proc_root`` cannot be read so remote hosts fail closed and keep ``:pinned-<sha>-<pid>`` tags.
    """
    try:
        entries = os.listdir(proc_root)
    except OSError:
        return None, []
    my_pid = os.getpid()
    pids: list[int] = []
    wip_sh_procs: list[str] = []
    for name in entries:
        if not name.isdigit():
            continue
        pid = int(name)
        pids.append(pid)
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
            wip_sh_procs.append(f'{pid}:wip.sh')
    pids.sort()
    return pids, wip_sh_procs


def _liveness_has_active_wip_sh(cur_liveness: PeerswarmLiveness) -> bool:
    """Return True when PeerSwarm active jobs, live drivers, or systemd units indicate an active ``wip.sh``."""
    for ref in cur_liveness.global_active_refs:
        if not isinstance(ref, dict):
            continue
        label = str(ref.get('label') or '')
        if not label.startswith(('active_job:', 'live_driver:', 'systemd_unit:')):
            continue
        txt = str(ref.get('text') or '')
        if 'wip.sh' in txt:
            return True
        for tok in (ref.get('tokens') or ()):
            if isinstance(tok, str) and (Path(tok).name == 'wip.sh' or tok.endswith('/wip.sh')):
                return True
    return False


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
    cleanup_class: str = 'scraps',
    no_kache: bool = False,
    allow_busy: bool = False,
    session_id: str | None = None,
    no_placement_prune: bool = False,
    peerswarm_db: Path | None = None,
    now_utc: dt.datetime | None = None,
    plan_in: Path | None = None,
    plan_max_age_minutes: float = DEFAULT_PLAN_MAX_AGE_MINUTES,
    plan_out: Path | None = None,
    json_output: bool = False,
    verbose: bool = False,
    ssh_connect_timeout: int = DEFAULT_SSH_CONNECT_TIMEOUT,
    plan_timeout: int = DEFAULT_PLAN_TIMEOUT,
    apply_timeout: int = DEFAULT_APPLY_TIMEOUT,
    remote_runner=None,
    local_runner=None,
    pr_commits_loader=None,
    lease_manager=None,
    driver_refs_loader=None,
    systemd_refs_loader=None,
    live_pids_loader=None,
    docker_bin: str = 'docker',
    nvidia_smi_bin: str = 'nvidia-smi',
    peerswarm_bin: str | None = None,
    kache_bin: str | None = None,
    legacy_cache_root: str | Path | None = None,
    remote_tmp_root: str | Path | None = None,
    remote_var_tmp_root: str | Path | None = None,
    remote_worktree_extra_roots: Iterable[str | Path] | None = None,
) -> tuple[int, dict]:
    """Run read-only --plan (default) or explicit --apply across selected CuteAFD build hosts."""
    now_dt = (now_utc or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    now_ts = now_dt.timestamp()
    older_than_hours = _validate_finite_positive_float(
        older_than_hours, '--older-than-hours', scale_to_secs=3600.0, now_ts=now_ts,
    )
    plan_max_age_minutes = _validate_finite_positive_float(
        plan_max_age_minutes, '--plan-max-age-minutes', scale_to_secs=60.0, now_ts=now_ts,
    )
    if keep_newest_placements < 0:
        raise ConfigError('--keep-newest must be non-negative')
    if plan_in is not None and not apply:
        raise ConfigError('--plan-in requires --apply')
    if cleanup_class not in host_agent.CLEANUP_CLASSES:
        raise ConfigError(
            f'invalid --class {cleanup_class!r}: expected one of {", ".join(host_agent.CLEANUP_CLASSES)}'
        )
    if apply and cleanup_class in ('build-caches', 'docker', 'logit-dumps', 'all') and plan_in is None:
        raise ConfigError(
            f'--apply with --class {cleanup_class!r} requires --plan-in FILE '
            '(generate and review a plan first with --plan --plan-out FILE)'
        )
    allow_busy = bool(allow_busy)
    validated_session = validate_session_id(session_id)
    required_locks = parse_required_locks(os.environ.get(REQUIRED_LOCKS_ENV))

    actor_name, actor_source = validate_actor(actor)
    now_iso = now_dt.strftime('%Y-%m-%dT%H:%M:%SZ')
    run_id = f'gc-{now_dt.strftime("%Y%m%dT%H%M%SZ")}-{os.getpid()}'
    cutoff = now_ts - older_than_hours * 3600.0

    inventory = load_cluster_inventory(config_path)
    target_hosts = resolve_hosts(inventory, hosts_spec)
    db_path = peerswarm_db if peerswarm_db is not None else (inventory.state_dir / 'work' / 'peerswarm.db')
    reviewed_plan_by_host: dict[str, dict] | None = None

    def _finalize_report(
        final_host_results: list[dict],
        *,
        coordinator_pins_active: int | None,
        open_pr_commits_count: int | None,
        liveness_summary: dict[str, object],
    ) -> tuple[int, dict]:
        # Aggregate cluster totals & fail-closed exit code.
        totals = {
            'hosts_ok': 0,
            'hosts_skipped': 0,
            'hosts_lock_busy': 0,
            'hosts_unreachable': 0,
            'hosts_error': 0,
            'reclaimable_containers': 0,
            'reclaimable_paths': 0,
            'reclaimable_build_caches': 0,
            'reclaimable_docker_images': 0,
            'reclaimable_docker_bytes': 0,
            'reclaimable_bytes': 0,
            'kept_bytes': 0,
            'removed_containers': 0,
            'removed_paths': 0,
            'removed_build_caches': 0,
            'removed_docker_images': 0,
            'reclaimed_docker_bytes': 0,
            'reclaimed_bytes_allocated': 0,
            'reclaimed_bytes_df': 0,
        }
        worst_exit = 0
        for h in final_host_results:
            st = h.get('status', 'error')
            ec = int(h.get('exit_code', 0))
            if st == 'ok':
                totals['hosts_ok'] += 1
            elif st == 'skipped':
                totals['hosts_skipped'] += 1
            elif st == 'lock_busy':
                totals['hosts_lock_busy'] += 1
            elif st == 'unreachable':
                totals['hosts_unreachable'] += 1
                worst_exit = max(worst_exit, 1)
            elif st == 'partial_error':
                totals['hosts_error'] += 1
                worst_exit = max(worst_exit, 1)
            elif st == 'apply_timeout_deletions_unknown':
                totals['hosts_error'] += 1
                worst_exit = max(worst_exit, 2)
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
            totals['reclaimable_build_caches'] += int(ht.get('reclaimable_build_caches', 0))
            totals['reclaimable_docker_images'] += int(ht.get('reclaimable_docker_images', 0))
            totals['reclaimable_docker_bytes'] += int(ht.get('reclaimable_docker_bytes', 0))
            totals['reclaimable_bytes'] += int(ht.get('reclaimable_bytes', 0))
            totals['kept_bytes'] += int(ht.get('kept_bytes', 0)) or sum(
                int(k.get('bytes', 0)) for k in (h.get('kept') or ())
            )
            totals['removed_containers'] += int(ht.get('removed_containers', 0))
            totals['removed_paths'] += int(ht.get('removed_paths', 0))
            totals['removed_build_caches'] += int(ht.get('removed_build_caches', 0))
            totals['removed_docker_images'] += int(ht.get('removed_docker_images', 0))
            totals['reclaimed_docker_bytes'] += int(ht.get('reclaimed_docker_bytes', 0))
            totals['reclaimed_bytes_allocated'] += int(ht.get('reclaimed_bytes_allocated', 0))
            totals['reclaimed_bytes_df'] += int(ht.get('reclaimed_bytes_df', 0))

        report = {
            'schema': 1,
            'mode': 'apply' if apply else 'plan',
            'cleanup_class': cleanup_class,
            'class': cleanup_class,
            'no_kache': no_kache,
            'allow_busy': allow_busy,
            'run_id': run_id,
            'session': validated_session,
            'session_id': validated_session,
            'generated_at_utc': now_iso,
            'actor': actor_name,
            'actor_source': actor_source,
            'older_than_hours': older_than_hours,
            'keep_newest_placements': keep_newest_placements,
            'plan_in': str(plan_in) if plan_in is not None else None,
            'plan_in_sha256': (
                next((v.get('plan_in_sha256') for v in reviewed_plan_by_host.values() if v.get('plan_in_sha256')), None)
                if reviewed_plan_by_host
                else None
            ),
            'hosts_requested': [s.name for s in target_hosts],
            'peerswarm_db': str(db_path.resolve()),
            'coordinator_pins_active': coordinator_pins_active,
            'open_pr_commits_count': open_pr_commits_count,
            'liveness': liveness_summary,
            'totals': totals,
            'hosts': final_host_results,
        }
        if cleanup_class == 'logit-dumps' and not apply:
            report['plan_sha256'] = _plan_content_sha256(report)

        if plan_out is not None:
            _write_atomic(plan_out, json.dumps(report, indent=2) + '\n')

        if apply:
            _append_apply_summary_log(cache_root, report)

        if json_output:
            print(json.dumps(report, indent=2))
        else:
            sys.stdout.write(format_human_report(report, verbose=verbose))

        return worst_exit, report

    # Fail closed immediately BEFORE touching PeerSwarm/hosts if --allow-busy conflicts with CACHE_GC_REQUIRED_LOCKS.
    if allow_busy and required_locks is not None:
        conflict_grant = LeaseGrant(
            acquired=False,
            lock='',
            exclusive=False,
            status='error',
            skip_reason='allow_busy_conflicts_required_locks',
            detail=(
                f'--allow-busy conflicts with {REQUIRED_LOCKS_ENV}={",".join(required_locks)}: '
                '--allow-busy bypasses PeerSwarm host leases and cannot satisfy required locks'
            ),
        )
        conflict_results = [_lease_unavailable_host_report(spec, conflict_grant) for spec in target_hosts]
        if apply:
            for spec, res in zip(target_hosts, conflict_results):
                _append_host_audit_fsync(
                    cache_root, res, ts=now_iso, run_id=run_id,
                    actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                    session_id=validated_session, cleanup_class=cleanup_class,
                    allow_busy=allow_busy,
                )
        return _finalize_report(
            conflict_results,
            coordinator_pins_active=None,
            open_pr_commits_count=None,
            liveness_summary={'active_jobs': None, 'active_tickets': None, 'exclusive_hosts': None},
        )

    # I8: Validate reviewed --plan-in BEFORE touching PeerSwarm/hosts!
    if plan_in is not None:
        reviewed_plan_by_host = load_and_validate_plan_in(
            plan_in,
            target_hosts=target_hosts,
            cache_root=cache_root,
            now_dt=now_dt,
            max_age_minutes=plan_max_age_minutes,
            cleanup_class=cleanup_class,
            no_kache=no_kache,
            allow_busy=allow_busy,
        )

    # I4 + N5: Helper to load PeerSwarm DB + optional exclusive-hosts API + live drivers + systemd user units.
    _load_drivers = driver_refs_loader or host_agent.scan_live_driver_refs
    _load_systemd = systemd_refs_loader or collect_systemd_user_unit_refs
    own_job_env = (os.environ.get('PEERSWARM_JOB_ID') or '').strip()
    own_job_ids = {int(own_job_env)} if own_job_env.isdigit() else set()

    def _skipped_logit_dumps_remote_host_report(spec: HostSpec) -> dict:
        return {
            'host': spec.name,
            'role': spec.role,
            'status': 'skipped',
            'skip_reason': 'logit_dumps_local_coordinator_only',
            'exit_code': 0,
            'ssh_invoked': False,
            'detail': (
                f'--class logit-dumps only scans local coordinator ({inventory.coordinator_host}) '
                f'peerswarm.state/work/data/; remote host {spec.name} is not scanned'
            ),
            'warnings': [
                f'logit_dumps_local_coordinator_only: remote host {spec.name} is not scanned '
                f'(--class logit-dumps only scans coordinator {inventory.coordinator_host} peerswarm.state/work/data/)'
            ],
            'candidates': [],
            'kept': [],
            'removed': [],
            'errors': [],
            'totals': _empty_host_totals(),
        }

    def load_full_liveness(ignore_ticket_seqs: set[int] | None = None) -> PeerswarmLiveness:
        liv = load_peerswarm_liveness(
            db_path,
            inventory,
            ignore_ticket_seqs=ignore_ticket_seqs,
            peerswarm_bin=peerswarm_bin,
        )
        if cleanup_class == 'logit-dumps' and (
            liv.logit_dump_missing_tables or liv.logit_dump_missing_columns
        ):
            missing_parts: list[str] = []
            if liv.logit_dump_missing_tables:
                missing_parts.append(f'missing table(s): {", ".join(liv.logit_dump_missing_tables)}')
            if liv.logit_dump_missing_columns:
                missing_parts.append(f'missing column(s): {", ".join(liv.logit_dump_missing_columns)}')
            raise LivenessError(
                f'PeerSwarm database schema incomplete for --class logit-dumps '
                f'({"; ".join(missing_parts)}) ({db_path})'
            )
        if not allow_busy:
            api_excl = query_peerswarm_exclusive_hosts(
                inventory,
                ignore_ticket_seqs=ignore_ticket_seqs,
                ignore_job_ids=own_job_ids,
                peerswarm_bin=peerswarm_bin,
            )
            if api_excl is not None:
                _merge_exclusive_hosts_api(liv, api_excl)
        liv.global_active_refs.extend(_load_drivers())
        liv.global_active_refs.extend(_load_systemd())
        return liv

    # Fail closed on unreadable/corrupt PeerSwarm SQLite BEFORE touching any host!
    liveness = load_full_liveness()
    observed_scan_failures_lock = threading.Lock()
    observed_scan_failures: list[dict] = []
    observed_scan_failure_keys: set[tuple] = set()
    observed_remote_jobs_by_host: dict[str, list[dict]] = {}
    observed_remote_job_keys: set[tuple[str, str]] = set()

    def _record_observed_scan_failure_list(failures: list[dict]) -> None:
        if not failures:
            return
        with observed_scan_failures_lock:
            for sf in failures:
                scope_hosts = sf.get('scope_hosts')
                scope_key = tuple(scope_hosts) if isinstance(scope_hosts, list) else None
                key = (
                    str(sf.get('source') or ''),
                    sf.get('item_id'),
                    scope_key,
                    str(sf.get('script') or ''),
                    str(sf.get('reason') or ''),
                )
                if key not in observed_scan_failure_keys:
                    observed_scan_failure_keys.add(key)
                    observed_scan_failures.append(dict(sf))

    def _record_observed_scan_failures(liv: PeerswarmLiveness) -> None:
        _record_observed_scan_failure_list(liv.script_scan_failures)
        if liv.remote_script_jobs_by_host:
            with observed_scan_failures_lock:
                for rhost, rjobs in liv.remote_script_jobs_by_host.items():
                    for rj in rjobs:
                        src = str(rj.get('source') or 'remote_job')
                        rk = (rhost, src)
                        if rk not in observed_remote_job_keys:
                            observed_remote_job_keys.add(rk)
                            observed_remote_jobs_by_host.setdefault(rhost, []).append(dict(rj))

    _record_observed_scan_failures(liveness)
    if liveness.script_scan_failures:
        has_global_scope = any(not sf.get('scope_hosts') for sf in liveness.script_scan_failures)
        scoped_union = sorted({
            h for sf in liveness.script_scan_failures for h in (sf.get('scope_hosts') or ())
        })
        scope_desc = 'ALL(cluster-wide)' if has_global_scope else ','.join(scoped_union)
        host_agent.log(
            f'active script scan incomplete ({len(liveness.script_scan_failures)} failure(s), '
            f'scope={scope_desc}); blocking scoped WIP container/wip_root/wip_run and '
            f'Docker image/build-cache removal fail-closed'
        )

    # Validate coordinator evidence-pins.json BEFORE touching any host!
    host_agent.real.cache_clear()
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
    wip_slot_records = _read_wip_slot_records(cache_root)
    wip_slots_map, recent_wip_instances, active_wip_instances, wip_slot_item_ids = _load_wip_slots_state(
        cache_root, cutoff, all_active_refs, coordinator_pins_payload,
        now_ts=now_dt.timestamp(),
        active_item_ids=liveness.active_item_ids,
        active_workdirs=liveness.active_job_workdirs,
        ignore_workdirs={str(inventory.repo_root)},
        worktree_item_ids=liveness.worktree_item_ids,
        wip_records=wip_slot_records,
    )
    remote_script_allowed_roots = [
        str(p) for p in dict.fromkeys(
            Path(os.path.realpath(r)) for r in (inventory.repo_root, inventory.state_dir)
        )
    ]

    active_sparkinfer_revs = _collect_coordinator_placement_metadata(cache_root)
    repo_si_rev = _read_repo_sparkinfer_revision(inventory.repo_root)
    if repo_si_rev:
        active_sparkinfer_revs.add(repo_si_rev)
    if cleanup_class in ('docker', 'all'):
        current_dev_toolchain, current_base_digests = _read_current_dev_toolchain(inventory.repo_root)
        current_release_tag = _read_current_release_tag(inventory.repo_root)
    else:
        current_dev_toolchain, current_base_digests, current_release_tag = '', [], ''

    if host_agent.PLACEMENT_MIGRATION_FREEZE or no_placement_prune:
        open_pr_commits: dict[str, int] | None = None
    else:
        loader = pr_commits_loader or query_open_pr_commits
        open_pr_commits = loader()

    if local_runner is not None:
        exec_local = lambda p, _timeout: local_runner(p)
    else:
        exec_local = lambda p, timeout: run_local_host_agent_subprocess(
            p,
            timeout_secs=timeout,
            stream_stderr=(p.get('mode') == 'apply' and not json_output),
        )
    exec_remote = remote_runner or (
        lambda h, p, timeout: run_remote_host_agent(
            h, p,
            timeout_secs=timeout,
            connect_timeout_secs=ssh_connect_timeout,
            stream_stderr=(p.get('mode') == 'apply' and not json_output),
        )
    )

    def _acquire_lease(spec: HostSpec, *, mode: str, max_run_secs: int, exclusive: bool = False):
        if exclusive:
            lock_name = inventory.host_exclusive_build_lock.get(
                spec.name, inventory.host_shared_lock.get(spec.name, ''),
            )
        else:
            lock_name = inventory.host_shared_lock.get(spec.name, '')
        lock_parts = [lk for lk in lock_name.split(',') if lk]
        wait_secs = (
            PRESSURE_CHECK_WAIT_SECS
            if any(lk in inventory.pressure_checked_resources for lk in lock_parts)
            else 0
        )
        if lease_manager is not None:
            return lease_manager(
                spec, lock_name,
                mode=mode, actor=actor_name, max_run_secs=max_run_secs, exclusive=exclusive,
            )
        return acquire_peerswarm_host_lease(
            inventory, spec, lock_name,
            mode=mode, actor=actor_name, max_run_secs=max_run_secs,
            wait_secs=wait_secs,
            exclusive=exclusive,
            peerswarm_bin=peerswarm_bin,
        )

    def _build_cache_host_block_reasons(spec: HostSpec, cur_liveness: PeerswarmLiveness) -> list[str]:
        reasons: list[str] = []
        for job in cur_liveness.active_jobs_by_host.get(spec.name, ()):
            reasons.append(f"active_host_job:#{job['id']}({job['name']},{job['status']})")
        for ticket in cur_liveness.active_tickets_by_host.get(spec.name, ()):
            res_list = ticket.get('resources') or []
            blocking = [
                r for r in res_list
                if (r in BUILD_CACHE_BLOCKING_RESOURCES or r in inventory.serving_exclusive_resources or r.endswith('-build'))
                and spec.name in inventory.resource_hosts.get(r, [])
            ]
            if blocking:
                reasons.append(
                    f"active_build_lock:#{ticket['seq']}({ticket['state']},res={','.join(blocking)})"
                )
        return reasons

    _load_live_pids = live_pids_loader or _collect_coordinator_live_pids
    all_fleet_targeted = (
        {s.name for s in target_hosts} == set(inventory.host_order)
        and cleanup_class in ('scraps', 'all')
    )
    fleet_wip_slots_prune_allowed = False
    fleet_present_wip_instances: list[str] = []

    def _is_untargeted_narrowed_spark(spec: HostSpec, liv: PeerswarmLiveness) -> bool:
        return (
            not allow_busy
            and cleanup_class == 'scraps'
            and inventory.host_shared_lock.get(spec.name) == 'sparks'
            and bool(liv.narrowed_sparks_ticket_seqs)
            and not liv.unnarrowed_sparks_ticket_seqs
            and not liv.exclusive_hosts.get(spec.name)
            and not liv.active_jobs_by_host.get(spec.name)
        )

    def build_host_payload(
        spec: HostSpec,
        mode: str,
        cur_liveness: PeerswarmLiveness,
        *,
        approved_cids=None,
        approved_paths=None,
        approved_inodes=None,
        approved_file_fingerprints=None,
        approved_logit_planned_unique_bytes=None,
        plan_in_sha256=None,
        approved_path_deps=None,
        approved_image_ids=None,
        approved_image_deps=None,
        approved_image_refs=None,
        approved_image_tags=None,
        approved_docker_build_cache=None,
        expected_cache_root=None,
    ) -> dict:
        refs = list(cur_liveness.global_active_refs) + list(cur_liveness.active_refs_by_host.get(spec.name, ()))
        for inst in sorted(recent_wip_instances | active_wip_instances):
            slot_names = tuple(wip_slots_map.get(inst, ()))
            ref_toks = list(dict.fromkeys(t for t in (inst, f'wip-{inst}', *slot_names) if t))
            if ref_toks:
                refs.append({
                    'label': f'wip_slot:{"active" if inst in active_wip_instances else "recent"}({inst})',
                    'paths': [],
                    'tokens': ref_toks,
                    'text': '',
                })
        host_cache_root = str(cache_root) if spec.is_local else None
        _record_observed_scan_failures(cur_liveness)
        bc_blocks = (
            _build_cache_host_block_reasons(spec, cur_liveness)
            if cleanup_class in ('build-caches', 'docker', 'all') and not allow_busy
            else []
        )
        cur_all_refs = list(cur_liveness.global_active_refs)
        for h_refs in cur_liveness.active_refs_by_host.values():
            cur_all_refs.extend(h_refs)
        item_policy, superseded_wip_slots, source_checkout_attribution = _build_superseded_and_source_payload(
            wip_slot_records,
            cur_liveness,
            cur_all_refs,
            now_ts=now_dt.timestamp(),
            ignore_workdirs={str(inventory.repo_root)},
            include_logit_refs=(cleanup_class == 'logit-dumps' and spec.is_local),
        )
        host_scan_failures = [
            sf for sf in cur_liveness.script_scan_failures
            if not sf.get('scope_hosts') or spec.name in sf['scope_hosts']
        ]
        wip_block_entries = _wip_liveness_block_entries(host_scan_failures)
        wip_blocks = [b['reason'] for b in wip_block_entries]
        coord_live_pids, coord_wip_sh_procs = _load_live_pids()
        coord_wip_sh_active = bool(coord_wip_sh_procs) or _liveness_has_active_wip_sh(cur_liveness)
        eff_legacy_root: str | None = None
        if legacy_cache_root is not None:
            raw_leg = str(legacy_cache_root).strip()
            eff_legacy_root = raw_leg if raw_leg else None
        elif not spec.is_local:
            eff_legacy_root = DEFAULT_LEGACY_CACHE_ROOT
        eff_remote_tmp_root: str | None = None
        eff_remote_var_tmp_root: str | None = None
        eff_remote_wt_extra_roots: list[str] = []
        if not spec.is_local:
            if remote_tmp_root is not None:
                raw_rtmp = str(remote_tmp_root).strip()
                eff_remote_tmp_root = raw_rtmp if raw_rtmp else None
            else:
                eff_remote_tmp_root = DEFAULT_REMOTE_TMP_ROOT
            if remote_var_tmp_root is not None:
                raw_rvtmp = str(remote_var_tmp_root).strip()
                eff_remote_var_tmp_root = raw_rvtmp if raw_rvtmp else None
            else:
                eff_remote_var_tmp_root = DEFAULT_REMOTE_VAR_TMP_ROOT
            if remote_worktree_extra_roots is not None:
                eff_remote_wt_extra_roots = [
                    str(p).strip() for p in remote_worktree_extra_roots if str(p).strip()
                ]
            else:
                eff_remote_wt_extra_roots = list(inventory.remote_nogit_gc_roots)
        return {
            'host': spec.name,
            'role': spec.role,
            'is_remote': not spec.is_local,
            'mode': mode,
            'cleanup_class': cleanup_class,
            'no_kache': no_kache,
            'actor': actor_name,
            'actor_source': actor_source,
            'run_id': run_id,
            'session': validated_session,
            'session_id': validated_session,
            'now_utc': now_iso,
            'older_than_hours': older_than_hours,
            'keep_newest_placements': keep_newest_placements,
            'no_placement_prune': host_agent.PLACEMENT_MIGRATION_FREEZE or no_placement_prune,
            'cache_root': host_cache_root,
            'legacy_cache_root': eff_legacy_root,
            'remote_tmp_root': eff_remote_tmp_root,
            'remote_var_tmp_root': eff_remote_var_tmp_root,
            'remote_worktree_extra_roots': eff_remote_wt_extra_roots,
            'active_job_unit_bases': (
                sorted(cur_liveness.active_job_unit_bases)
                if cur_liveness.active_job_unit_bases is not None
                else None
            ),
            'closed_worktree_names': (
                sorted(cur_liveness.closed_worktree_names)
                if cur_liveness.closed_worktree_names is not None
                else None
            ),
            'work_gc_lock_path': str(inventory.state_dir / 'work' / 'gc.lock') if spec.is_local else None,
            'expected_cache_root': expected_cache_root,
            'coordinator_pins': coordinator_pins_payload,
            'recent_wip_instances': sorted(recent_wip_instances),
            # The agent treats the first component of a nested wip-run layout
            # as its instance, even for unnamed slots. It filters the token tmp.
            'active_wip_instances': sorted(active_wip_instances | {
                r['registered_layout'] for r in refs if r.get('registered_layout')
            }),
            'wip_slots_map': wip_slots_map,
            'wip_slot_item_ids': wip_slot_item_ids,
            'active_item_ids': sorted(cur_liveness.active_item_ids),
            'superseded_wip_slots': superseded_wip_slots,
            'item_policy': item_policy,
            'source_checkout_attribution': source_checkout_attribution,
            'active_refs': refs,
            'build_cache_host_block_reasons': bc_blocks,
            'wip_liveness_block_reasons': wip_blocks,
            'wip_liveness_blocks': wip_block_entries,
            'script_scan_failures': host_scan_failures,
            'remote_script_jobs': list(cur_liveness.remote_script_jobs_by_host.get(spec.name, ())),
            'remote_script_allowed_roots': remote_script_allowed_roots,
            'active_sparkinfer_revs': sorted(active_sparkinfer_revs),
            'current_dev_toolchain': current_dev_toolchain,
            'current_base_digests': current_base_digests,
            'current_release_tag': current_release_tag,
            'live_pids': coord_live_pids,
            'controller_wip_sh_active': coord_wip_sh_active,
            'controller_wip_sh_procs': coord_wip_sh_procs,
            'fleet_wip_slots_prune_allowed': bool(spec.is_local and fleet_wip_slots_prune_allowed),
            'fleet_present_wip_instances': list(fleet_present_wip_instances) if spec.is_local else [],
            'open_pr_commits': open_pr_commits,
            'approved_container_ids': approved_cids,
            'approved_paths': approved_paths,
            'approved_inodes': approved_inodes or {},
            'approved_file_fingerprints': approved_file_fingerprints or {},
            'approved_logit_planned_unique_bytes': approved_logit_planned_unique_bytes,
            'plan_in_sha256': plan_in_sha256,
            # Never authorize shared archives from the implicit --apply plan or cron.
            'reviewed_nest_wip': (reviewed_plan_by_host[spec.name]['reviewed_nest_wip']
                                  if spec.is_local and mode == 'apply' and reviewed_plan_by_host else []),
            'approved_path_deps': approved_path_deps or {},
            'approved_image_ids': approved_image_ids,
            'approved_image_deps': approved_image_deps or {},
            'approved_image_refs': approved_image_refs or {},
            'approved_image_tags': approved_image_tags,
            'approved_docker_build_cache': approved_docker_build_cache,
            'require_docker': True,
            'docker_bin': docker_bin,
            'nvidia_smi_bin': nvidia_smi_bin,
            'kache_bin': kache_bin,
        }

    # -------------------- PLAN PHASE (skipped when --apply --plan-in supplies reviewed targets) --------------------
    planned_by_idx: dict[int, dict] = {}
    if reviewed_plan_by_host is None:
        # Group non-exclusive hosts by shared PeerSwarm lock so hosts sharing one lock (e.g. sparks)
        # run sequentially without self-contention while distinct locks run concurrently (I7).
        # Under --allow-busy, host leases and host-level exclusive skips are bypassed, so each host
        # plans independently while still reading PeerSwarm DB for per-entry/per-store protection.
        # G2 fleet-wide wip-slots gate: when planning the entire fleet, run remote hosts first so
        # the coordinator receives the complete remote `present_wip_instances` union before deciding
        # whether any `wip-slots/*.json` metadata file can safely be pruned.
        groups_by_lock: dict[str, list[tuple[int, HostSpec]]] = {}
        deferred_coord_plan: list[tuple[int, HostSpec]] = []
        for idx, spec in enumerate(target_hosts):
            if cleanup_class == 'logit-dumps' and not spec.is_local:
                planned_by_idx[idx] = _skipped_logit_dumps_remote_host_report(spec)
                continue
            if not allow_busy:
                excl = liveness.exclusive_hosts.get(spec.name)
                if excl:
                    planned_by_idx[idx] = _skipped_exclusive_host_report(spec, excl)
                    continue
            if all_fleet_targeted and spec.is_local:
                deferred_coord_plan.append((idx, spec))
                continue
            lock_key = (
                f'__allow_busy_{spec.name}'
                if allow_busy
                else inventory.host_shared_lock.get(spec.name, f'__unmapped_{spec.name}')
            )
            groups_by_lock.setdefault(lock_key, []).append((idx, spec))

        def _run_plan_group(group: list[tuple[int, HostSpec]]) -> list[tuple[int, dict]]:
            results: list[tuple[int, dict]] = []
            for idx, spec in group:
                if allow_busy:
                    post_liv = load_full_liveness()
                    payload = build_host_payload(spec, 'plan', post_liv)
                    if spec.is_local:
                        res = exec_local(payload, plan_timeout)
                    else:
                        res = exec_remote(spec.name, payload, plan_timeout)
                    _record_observed_scan_failure_list(res.get('remote_script_scan_failures') or [])
                    res['active_peerswarm_jobs'] = post_liv.active_jobs_by_host.get(spec.name, [])
                    res['host_lease'] = {'skipped_allow_busy': True}
                    results.append((idx, res))
                    continue
                if _is_untargeted_narrowed_spark(spec, liveness):
                    post_liv = load_full_liveness()
                    post_excl = post_liv.exclusive_hosts.get(spec.name)
                    if post_excl:
                        results.append((idx, _skipped_exclusive_host_report(spec, post_excl)))
                        continue
                    if _is_untargeted_narrowed_spark(spec, post_liv):
                        payload = build_host_payload(spec, 'plan', post_liv)
                        res = exec_remote(spec.name, payload, plan_timeout) if not spec.is_local else exec_local(payload, plan_timeout)
                        _record_observed_scan_failure_list(res.get('remote_script_scan_failures') or [])
                        res['active_peerswarm_jobs'] = post_liv.active_jobs_by_host.get(spec.name, [])
                        res['host_lease'] = {
                            'bypassed_narrowed_sparks_lock': True,
                            'narrowed_sparks_ticket_seqs': sorted(post_liv.narrowed_sparks_ticket_seqs),
                        }
                        results.append((idx, res))
                        continue
                    if post_liv.narrowed_sparks_ticket_seqs and post_liv.active_jobs_by_host.get(spec.name):
                        results.append((idx, _lease_unavailable_host_report(
                            spec,
                            LeaseGrant(
                                acquired=False,
                                lock='sparks',
                                exclusive=False,
                                status='lock_busy',
                                skip_reason='active_job_on_host',
                                detail=f'active PeerSwarm job targeting {spec.name} prevents narrowed sparks bypass',
                            ),
                        )))
                        continue
                    # Narrowed sparks ticket was released; fall through to acquire normal lease.
                with _acquire_lease(
                    spec, mode='plan', max_run_secs=plan_timeout + LEASE_MAX_RUN_MARGIN_SECS,
                ) as grant:
                    if not grant.acquired:
                        results.append((idx, _lease_unavailable_host_report(spec, grant)))
                        continue
                    # Re-check PeerSwarm DB right AFTER acquiring shared lease (closes cross-resource race!).
                    own_seq = {grant.ticket_seq} if grant.ticket_seq is not None else None
                    post_liv = load_full_liveness(ignore_ticket_seqs=own_seq)
                    post_excl = post_liv.exclusive_hosts.get(spec.name)
                    if post_excl:
                        results.append((idx, _skipped_exclusive_host_report(spec, post_excl)))
                        continue
                    payload = build_host_payload(spec, 'plan', post_liv)
                    if spec.is_local:
                        res = exec_local(payload, plan_timeout)
                    else:
                        res = exec_remote(spec.name, payload, plan_timeout)
                    _record_observed_scan_failure_list(res.get('remote_script_scan_failures') or [])
                    res['active_peerswarm_jobs'] = post_liv.active_jobs_by_host.get(spec.name, [])
                    res['host_lease'] = {'lock': grant.lock, 'ticket_seq': grant.ticket_seq}
                    results.append((idx, res))
            return results

        if len(groups_by_lock) <= 1:
            for grp in groups_by_lock.values():
                for idx, res in _run_plan_group(grp):
                    planned_by_idx[idx] = res
        else:
            with ThreadPoolExecutor(max_workers=min(len(groups_by_lock), 6)) as pool:
                for grp_results in pool.map(_run_plan_group, list(groups_by_lock.values())):
                    for idx, res in grp_results:
                        planned_by_idx[idx] = res

        if deferred_coord_plan:
            remote_indices = [
                i for i, sp in enumerate(target_hosts) if not sp.is_local
            ]
            all_remote_ok = all(
                i in planned_by_idx
                and planned_by_idx[i].get('status') == 'ok'
                and isinstance(planned_by_idx[i].get('present_wip_instances'), list)
                for i in remote_indices
            )
            if all_remote_ok:
                fleet_wip_slots_prune_allowed = True
                fleet_present_wip_instances = sorted({
                    str(inst)
                    for i in remote_indices
                    for inst in (planned_by_idx[i].get('present_wip_instances') or ())
                    if isinstance(inst, str) and inst
                })
            for idx, res in _run_plan_group(deferred_coord_plan):
                planned_by_idx[idx] = res
    elif all_fleet_targeted:
        remote_names = [h for h in inventory.host_order if h != inventory.coordinator_host]
        all_rev_remote_ok = all(
            h in reviewed_plan_by_host
            and reviewed_plan_by_host[h].get('status') == 'ok'
            and isinstance(reviewed_plan_by_host[h].get('present_wip_instances'), list)
            for h in remote_names
        )
        if all_rev_remote_ok:
            fleet_wip_slots_prune_allowed = True
            fleet_present_wip_instances = sorted({
                str(inst)
                for h in remote_names
                for inst in (reviewed_plan_by_host[h].get('present_wip_instances') or ())
                if isinstance(inst, str) and inst
            })

    # -------------------- APPLY PHASE (SEQUENTIAL PER HOST, IMMEDIATE FSYNCED AUDIT, SIGNAL SAFE) --------------------
    host_results: list[dict] = []
    if not apply:
        for idx in range(len(target_hosts)):
            host_results.append(planned_by_idx[idx])
    else:
        completed_hosts: list[str] = []

        def _execute_host_apply(
            spec: HostSpec,
            fresh_liveness: PeerswarmLiveness,
            *,
            approved_cids: list[str],
            approved_paths: list[str],
            approved_inodes: dict[str, list[int]],
            approved_file_fingerprints: dict[str, dict] | None = None,
            approved_logit_planned_unique_bytes: int | None = None,
            plan_in_sha256: str | None = None,
            approved_path_deps: dict[str, list[str]],
            approved_image_ids: list[str],
            approved_image_deps: dict[str, list[str]],
            approved_image_refs: dict[str, dict[str, list[str]]],
            approved_image_tags: dict[str, str],
            approved_docker_build_cache: bool,
            expected_cr: str | None,
            lease_info: dict,
            lease_log_label: str,
        ) -> None:
            nonlocal wip_slot_records, wip_slots_map, recent_wip_instances, active_wip_instances, wip_slot_item_ids
            # Refresh wip-slots with live drivers right before apply on this host.
            fresh_all_refs = list(fresh_liveness.global_active_refs)
            for h_refs in fresh_liveness.active_refs_by_host.values():
                fresh_all_refs.extend(h_refs)
            wip_slot_records = _read_wip_slot_records(cache_root)
            wip_slots_map, recent_wip_instances, active_wip_instances, wip_slot_item_ids = _load_wip_slots_state(
                cache_root, cutoff, fresh_all_refs, coordinator_pins_payload,
                now_ts=now_dt.timestamp(),
                active_item_ids=fresh_liveness.active_item_ids,
                active_workdirs=fresh_liveness.active_job_workdirs,
                ignore_workdirs={str(inventory.repo_root)},
                worktree_item_ids=fresh_liveness.worktree_item_ids,
                wip_records=wip_slot_records,
            )

            apply_payload = build_host_payload(
                spec, 'apply', fresh_liveness,
                approved_cids=approved_cids,
                approved_paths=approved_paths,
                approved_inodes=approved_inodes,
                approved_file_fingerprints=approved_file_fingerprints,
                approved_logit_planned_unique_bytes=approved_logit_planned_unique_bytes,
                plan_in_sha256=plan_in_sha256,
                approved_path_deps=approved_path_deps,
                approved_image_ids=approved_image_ids,
                approved_image_deps=approved_image_deps,
                approved_image_refs=approved_image_refs,
                approved_image_tags=approved_image_tags,
                approved_docker_build_cache=approved_docker_build_cache,
                expected_cache_root=expected_cr,
            )
            if not json_output:
                dk_log = (
                    f', approved_docker_images={len(approved_image_ids)}'
                    f', approved_docker_build_cache={approved_docker_build_cache}'
                    if cleanup_class in ('docker', 'all')
                    else ''
                )
                host_agent.log(
                    f'[apply] host={spec.name} starting '
                    f'(approved_containers={len(approved_cids)}, approved_paths={len(approved_paths)}{dk_log}, '
                    f'{lease_log_label}, timeout={apply_timeout}s)'
                )
            if spec.is_local:
                apply_res = exec_local(apply_payload, apply_timeout)
            else:
                apply_res = exec_remote(spec.name, apply_payload, apply_timeout)
            _record_observed_scan_failure_list(apply_res.get('remote_script_scan_failures') or [])
            apply_res['active_peerswarm_jobs'] = fresh_liveness.active_jobs_by_host.get(spec.name, [])
            apply_res['host_lease'] = lease_info
            host_results.append(apply_res)
            # B1: Immediately flush + fsync this host's audit rows BEFORE moving to the next host!
            _append_host_audit_fsync(
                cache_root, apply_res, ts=now_iso, run_id=run_id,
                actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                session_id=validated_session, cleanup_class=cleanup_class,
                allow_busy=allow_busy,
            )
            completed_hosts.append(spec.name)

        prev_sigterm = None
        installed_sigterm = False
        if threading.current_thread() is threading.main_thread():
            def _handle_sigterm(_signum, _frame):
                raise KeyboardInterrupt('received SIGTERM during --apply')
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, _handle_sigterm)
            installed_sigterm = True
        try:
            for idx, spec in enumerate(target_hosts):
                approved_file_fingerprints: dict[str, dict] = {}
                approved_logit_planned_unique_bytes: int | None = None
                host_plan_in_sha256: str | None = None
                if cleanup_class == 'logit-dumps' and not spec.is_local:
                    res = _skipped_logit_dumps_remote_host_report(spec)
                    host_results.append(res)
                    _append_host_audit_fsync(
                        cache_root, res, ts=now_iso, run_id=run_id,
                        actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                        session_id=validated_session, cleanup_class=cleanup_class,
                        allow_busy=allow_busy,
                    )
                    completed_hosts.append(spec.name)
                    continue
                if reviewed_plan_by_host is not None:
                    rev = reviewed_plan_by_host[spec.name]
                    if rev['status'] != 'ok':
                        res = {
                            'host': spec.name,
                            'role': spec.role,
                            'status': 'skipped',
                            'skip_reason': f'reviewed_plan_host_not_ok:{rev["status"]}',
                            'exit_code': 0,
                            'ssh_invoked': False,
                            'detail': f'host status in reviewed plan was {rev["status"]!r}; skipping apply',
                            'candidates': [], 'kept': [], 'removed': [], 'errors': [],
                            'totals': _empty_host_totals(),
                        }
                        host_results.append(res)
                        _append_host_audit_fsync(
                            cache_root, res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue
                    approved_cids = rev['approved_cids']
                    approved_paths = rev['approved_paths']
                    approved_inodes = rev['approved_inodes']
                    approved_file_fingerprints = rev.get('approved_file_fingerprints') or {}
                    approved_logit_planned_unique_bytes = rev.get('approved_logit_planned_unique_bytes')
                    host_plan_in_sha256 = rev.get('plan_in_sha256')
                    approved_path_deps = rev.get('approved_path_deps') or {}
                    approved_image_ids = rev.get('approved_image_ids') or []
                    approved_image_deps = rev.get('approved_image_deps') or {}
                    approved_image_refs = rev.get('approved_image_refs') or {}
                    approved_image_tags = rev.get('approved_image_tags') or {}
                    approved_docker_build_cache = bool(rev.get('approved_docker_build_cache', False))
                    expected_cr = rev['cache_root']
                    if (
                        not approved_cids
                        and not approved_paths
                        and not approved_image_ids
                        and not approved_image_tags
                        and not approved_docker_build_cache
                    ):
                        res = {
                            **rev['plan_entry'],
                            'removed': [],
                            'candidates': [],
                        }
                        host_results.append(res)
                        _append_host_audit_fsync(
                            cache_root, res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue
                else:
                    plan_res = planned_by_idx[idx]
                    if plan_res.get('status') != 'ok':
                        host_results.append(plan_res)
                        _append_host_audit_fsync(
                            cache_root, plan_res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue
                    plan_cands = plan_res.get('candidates') or []
                    if not plan_cands:
                        res = {**plan_res, 'removed': []}
                        host_results.append(res)
                        _append_host_audit_fsync(
                            cache_root, res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue
                    approved_cids = [c['id'] for c in plan_cands if c.get('kind') == 'wip_container' and c.get('id')]
                    approved_image_ids = [
                        host_agent._normalize_image_id(c['id'])
                        for c in plan_cands
                        if c.get('kind') == 'docker_image' and c.get('id')
                    ]
                    approved_docker_build_cache = any(c.get('kind') == 'docker_build_cache' for c in plan_cands)
                    approved_image_deps = {
                        host_agent._normalize_image_id(c['id']): [
                            str(x) for x in (c.get('meta') or {}).get('depends_on_container_ids', ()) if isinstance(x, str) and x
                        ]
                        for c in plan_cands
                        if c.get('kind') == 'docker_image' and c.get('id')
                        and (c.get('meta') or {}).get('depends_on_container_ids')
                    }
                    approved_image_refs = {
                        host_agent._normalize_image_id(c['id']): {
                            'repo_tags': [
                                str(t) for t in ((c.get('meta') or {}).get('repo_tags') or ())
                                if isinstance(t, str) and t and t != '<none>:<none>'
                            ],
                            'repo_digests': [
                                str(d) for d in ((c.get('meta') or {}).get('repo_digests') or ())
                                if isinstance(d, str) and d
                            ],
                        }
                        for c in plan_cands
                        if c.get('kind') == 'docker_image' and c.get('id')
                        and isinstance(c.get('meta'), dict)
                        and ('repo_tags' in c['meta'] or 'repo_digests' in c['meta'])
                    }
                    approved_image_tags = {
                        str(c['target']): host_agent._normalize_image_id(str(c.get('id') or (c.get('meta') or {}).get('image_id') or ''))
                        for c in plan_cands
                        if c.get('kind') == 'docker_image_tag' and c.get('target')
                        and (c.get('id') or (c.get('meta') or {}).get('image_id'))
                    }
                    approved_paths = [
                        c['target'] for c in plan_cands
                        if c.get('kind') not in ('wip_container', 'docker_image', 'docker_image_tag', 'docker_build_cache') and c.get('target')
                    ]
                    approved_inodes = {
                        c['target']: [int(c['inode']['dev']), int(c['inode']['ino'])]
                        for c in plan_cands
                        if c.get('kind') not in ('wip_container', 'docker_image', 'docker_image_tag', 'docker_build_cache')
                        and c.get('target') and isinstance(c.get('inode'), dict)
                    }
                    if cleanup_class == 'logit-dumps':
                        approved_logit_planned_unique_bytes = 0
                        for c in plan_cands:
                            if c.get('kind') != 'work_data_logit_dump' or not c.get('target'):
                                continue
                            planned_b = int(c.get('bytes', 0))
                            approved_logit_planned_unique_bytes += planned_b
                            ino = c.get('inode')
                            meta = c.get('meta') if isinstance(c.get('meta'), dict) else {}
                            if (
                                isinstance(ino, dict)
                                and 'dev' in ino
                                and 'ino' in ino
                                and 'size' in meta
                                and 'mtime_ns' in meta
                            ):
                                fp_rec: dict[str, int | str] = {
                                    'dev': int(ino['dev']),
                                    'ino': int(ino['ino']),
                                    'size': int(meta['size']),
                                    'mtime_ns': int(meta['mtime_ns']),
                                    'alloc_bytes': int(meta.get('alloc_bytes', planned_b)),
                                    'planned_bytes': planned_b,
                                    'rel': str(c.get('rel') or ''),
                                }
                                if meta.get('ctime_ns') is not None:
                                    fp_rec['ctime_ns'] = int(meta['ctime_ns'])
                                approved_file_fingerprints[str(c['target'])] = fp_rec
                    approved_path_deps = {
                        c['target']: [
                            str(x) for x in (c.get('meta') or {}).get('depends_on_container_ids', ()) if isinstance(x, str) and x
                        ]
                        for c in plan_cands
                        if c.get('kind') not in ('wip_container', 'docker_image', 'docker_image_tag', 'docker_build_cache')
                        and c.get('target')
                        and (c.get('meta') or {}).get('depends_on_container_ids')
                    }
                    expected_cr = plan_res.get('cache_root')

                if allow_busy:
                    # Operator Decision #18543: bypass host-level busy skips & PeerSwarm host leases
                    # while refreshing live PeerSwarm jobs/tickets/drivers/systemd for per-entry guards.
                    fresh_liveness = load_full_liveness()
                    _execute_host_apply(
                        spec,
                        fresh_liveness,
                        approved_cids=approved_cids,
                        approved_paths=approved_paths,
                        approved_inodes=approved_inodes,
                        approved_file_fingerprints=approved_file_fingerprints,
                        approved_logit_planned_unique_bytes=approved_logit_planned_unique_bytes,
                        plan_in_sha256=host_plan_in_sha256,
                        approved_path_deps=approved_path_deps,
                        approved_image_ids=approved_image_ids,
                        approved_image_deps=approved_image_deps,
                        approved_image_refs=approved_image_refs,
                        approved_image_tags=approved_image_tags,
                        approved_docker_build_cache=approved_docker_build_cache,
                        expected_cr=expected_cr,
                        lease_info={'skipped_allow_busy': True},
                        lease_log_label='allow_busy=True',
                    )
                    continue

                # Acquire PeerSwarm host lease for the entire apply session on this host:
                # shared build slot for scraps (I7), exclusive host build lock(s) for build-caches/docker/all (I-B).
                # Belt-and-braces (#585 R4): when CACHE_GC_REQUIRED_LOCKS is set, verify every required lock
                # is defined in peerswarm.toml and covered by this host's exclusive build lock set BEFORE
                # acquiring any lease or removing anything.
                apply_exclusive = cleanup_class in ('build-caches', 'docker', 'all')
                if apply_exclusive and required_locks is not None:
                    req_err = _validate_required_exclusive_locks(inventory, spec, required_locks)
                    if req_err is not None:
                        res = _lease_unavailable_host_report(spec, req_err)
                        host_results.append(res)
                        _append_host_audit_fsync(
                            cache_root, res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue

                # Re-check PeerSwarm DB BEFORE acquiring host lease!
                pre_liveness = load_full_liveness()
                pre_excl = pre_liveness.exclusive_hosts.get(spec.name)
                if pre_excl:
                    res = _skipped_exclusive_host_report(spec, pre_excl)
                    host_results.append(res)
                    _append_host_audit_fsync(
                        cache_root, res, ts=now_iso, run_id=run_id,
                        actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                        session_id=validated_session, cleanup_class=cleanup_class,
                        allow_busy=allow_busy,
                    )
                    completed_hosts.append(spec.name)
                    continue

                # G7: Re-verify right before apply that a coarse `sparks` lock is STILL held solely
                # by narrowed non-exclusive serving ticket(s) excluding this Spark, with zero
                # exclusive/serving/full-sparks tickets and zero active jobs targeting this host.
                if not apply_exclusive and _is_untargeted_narrowed_spark(spec, pre_liveness):
                    _execute_host_apply(
                        spec,
                        pre_liveness,
                        approved_cids=approved_cids,
                        approved_paths=approved_paths,
                        approved_inodes=approved_inodes,
                        approved_path_deps=approved_path_deps,
                        approved_image_ids=approved_image_ids,
                        approved_image_deps=approved_image_deps,
                        approved_image_refs=approved_image_refs,
                        approved_image_tags=approved_image_tags,
                        approved_docker_build_cache=approved_docker_build_cache,
                        expected_cr=expected_cr,
                        lease_info={
                            'bypassed_narrowed_sparks_lock': True,
                            'narrowed_sparks_ticket_seqs': sorted(pre_liveness.narrowed_sparks_ticket_seqs),
                        },
                        lease_log_label='narrowed_sparks_lock=True',
                    )
                    continue
                if (
                    not apply_exclusive
                    and inventory.host_shared_lock.get(spec.name) == 'sparks'
                    and pre_liveness.narrowed_sparks_ticket_seqs
                    and pre_liveness.active_jobs_by_host.get(spec.name)
                ):
                    res = _lease_unavailable_host_report(
                        spec,
                        LeaseGrant(
                            acquired=False,
                            lock='sparks',
                            exclusive=False,
                            status='lock_busy',
                            skip_reason='active_job_on_host',
                            detail=f'active PeerSwarm job targeting {spec.name} prevents narrowed sparks bypass',
                        ),
                    )
                    host_results.append(res)
                    _append_host_audit_fsync(
                        cache_root, res, ts=now_iso, run_id=run_id,
                        actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                        session_id=validated_session, cleanup_class=cleanup_class,
                        allow_busy=allow_busy,
                    )
                    completed_hosts.append(spec.name)
                    continue

                # Add LEASE_MAX_RUN_MARGIN_SECS headroom so the lease outlives post-grant checks & remote timeout (N-R4-2).
                with _acquire_lease(
                    spec,
                    mode='apply',
                    max_run_secs=apply_timeout + LEASE_MAX_RUN_MARGIN_SECS,
                    exclusive=apply_exclusive,
                ) as grant:
                    if not grant.acquired:
                        res = _lease_unavailable_host_report(spec, grant)
                        host_results.append(res)
                        _append_host_audit_fsync(
                            cache_root, res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue

                    if apply_exclusive and required_locks is not None:
                        held_locks = set(
                            grant.granted_resources or tuple(lk for lk in grant.lock.split(',') if lk)
                        )
                        missing_held = [lk for lk in required_locks if lk not in held_locks]
                        if not grant.exclusive or missing_held:
                            detail = (
                                f'acquired host lease {grant.lock!r} (exclusive={grant.exclusive}) does not satisfy '
                                f'{REQUIRED_LOCKS_ENV}={",".join(required_locks)}'
                                + (f' (missing: {",".join(missing_held)})' if missing_held else '')
                            )
                            res = _lease_unavailable_host_report(
                                spec,
                                LeaseGrant(
                                    acquired=False,
                                    lock=grant.lock,
                                    exclusive=True,
                                    status='error',
                                    skip_reason='required_locks_not_held',
                                    detail=detail,
                                ),
                            )
                            host_results.append(res)
                            _append_host_audit_fsync(
                                cache_root, res, ts=now_iso, run_id=run_id,
                                actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                                session_id=validated_session, cleanup_class=cleanup_class,
                                allow_busy=allow_busy,
                            )
                            completed_hosts.append(spec.name)
                            continue

                    # Re-check PeerSwarm DB & wip-slots AFTER acquiring lease (closes cross-resource race!).
                    own_seq = {grant.ticket_seq} if grant.ticket_seq is not None else None
                    fresh_liveness = load_full_liveness(ignore_ticket_seqs=own_seq)
                    fresh_excl = fresh_liveness.exclusive_hosts.get(spec.name)
                    if fresh_excl:
                        res = _skipped_exclusive_host_report(spec, fresh_excl)
                        host_results.append(res)
                        _append_host_audit_fsync(
                            cache_root, res, ts=now_iso, run_id=run_id,
                            actor=actor_name, actor_source=actor_source, is_local=spec.is_local,
                            session_id=validated_session, cleanup_class=cleanup_class,
                            allow_busy=allow_busy,
                        )
                        completed_hosts.append(spec.name)
                        continue

                    excl_note = ', exclusive=True' if grant.exclusive else ''
                    _execute_host_apply(
                        spec,
                        fresh_liveness,
                        approved_cids=approved_cids,
                        approved_paths=approved_paths,
                        approved_inodes=approved_inodes,
                        approved_file_fingerprints=approved_file_fingerprints,
                        approved_logit_planned_unique_bytes=approved_logit_planned_unique_bytes,
                        plan_in_sha256=host_plan_in_sha256,
                        approved_path_deps=approved_path_deps,
                        approved_image_ids=approved_image_ids,
                        approved_image_deps=approved_image_deps,
                        approved_image_refs=approved_image_refs,
                        approved_image_tags=approved_image_tags,
                        approved_docker_build_cache=approved_docker_build_cache,
                        expected_cr=expected_cr,
                        lease_info={
                            'lock': grant.lock,
                            'ticket_seq': grant.ticket_seq,
                            'exclusive': grant.exclusive,
                        },
                        lease_log_label=f'lock={grant.lock}{excl_note}',
                    )
        except (KeyboardInterrupt, LivenessError, host_agent.PinError, OSError) as exc:
            pending_hosts = [s.name for s in target_hosts if s.name not in completed_hosts]
            _append_abort_audit_fsync(
                cache_root,
                run_id=run_id,
                actor=actor_name,
                actor_source=actor_source,
                reason=f'{type(exc).__name__}: {exc}',
                completed_hosts=completed_hosts,
                pending_hosts=pending_hosts,
                session_id=validated_session,
            )
            raise
        finally:
            if installed_sigterm and prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)

    remote_script_scan_pending: list[str] = []
    seen_pending_remote: set[str] = set()
    for h_res in host_results:
        h_name = str(h_res.get('host') or '')
        if h_res.get('status') not in ('unreachable', 'error', 'apply_timeout_deletions_unknown'):
            continue
        for rj in observed_remote_jobs_by_host.get(h_name, ()):
            src = str(rj.get('source') or 'remote_job')
            entry = f'{src}@{h_name}'
            if entry not in seen_pending_remote:
                seen_pending_remote.add(entry)
                remote_script_scan_pending.append(entry)

    requested_host_names = {s.name for s in target_hosts}
    relevant_scan_failures = [
        sf for sf in observed_scan_failures
        if not sf.get('scope_hosts') or bool(set(sf['scope_hosts']) & requested_host_names)
    ]

    return _finalize_report(
        host_results,
        coordinator_pins_active=len(coordinator_pins_payload),
        open_pr_commits_count=None if open_pr_commits is None else len(open_pr_commits),
        liveness_summary={
            'active_jobs': liveness.active_jobs_count,
            'active_tickets': liveness.active_tickets_count,
            'exclusive_hosts': sorted(liveness.exclusive_hosts.keys()),
            'script_scan_failures': observed_scan_failures,
            'wip_slot_removal_blocked': bool(relevant_scan_failures),
            'remote_script_scan_pending': remote_script_scan_pending,
        },
    )
