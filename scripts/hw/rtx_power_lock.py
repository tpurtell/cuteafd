#!/usr/bin/env python3
"""Reference-counted, crash-safe RTX 425 W power lock for shared one-card timing.

Provides ONE authoritative CLI and Python library entry point so concurrent
single-card RTX timing jobs (kernel duels, A/B benchmarks, roofline runs) can
safely share raptor's global ``gpu-powerd`` 425/425 W cap without an earlier
job restoring floating 600 W power mid-measurement.

Invariants (TJ Ask #229, #30771, Ask #341 / Item #1066):
- ONLY per-card ``gpu.<idx>.max_w`` is ever written (425 W when locked, 600 W
  when restored to floating). Thermal-protection keys are never passed.
- Every ``gpu-powerd set`` transition (0 -> 1 lock, 1 -> 0 restore, and
  reap-to-zero restore) requires exit status 0, the exact confirmation line
  ``wrote <config_path>``, and live ``gpu-powerd status --json`` confirmation.
- Every holder lease is bound to ``(pid, pid_start_ticks, boot_id)`` from
  ``/proc/<pid>/stat`` and ``/proc/sys/kernel/random/boot_id``, plus an
  optional PeerSwarm ``resource_tickets.seq`` lease (from ``--ticket``,
  ``PEERSWARM_RESOURCE_TICKET``, or ``PEERSWARM_LEASE_TICKET``).
- Every ``acquire``, ``release``, ``reap``, and ``status`` call serializes on
  an advisory ``flock(LOCK_EX)`` lockfile, reaps dead holders first, and
  automatically restores floating 600 W if live holders drop to zero.

CLI examples:
    # Preferred wrapper mode (holds lock, forwards signals, waits for child
    # exit before releasing):
    scripts/hw/rtx_power_lock.py exec --reason "duel-gpu0" -- ./run_duel.sh
    scripts/hw/rtx_power_lock.py --exec --reason "duel-gpu0" -- ./run_duel.sh

    # Explicit acquire / release mode (pass --pid $$ from bash):
    scripts/hw/rtx_power_lock.py acquire --pid $$ --holder-id duel-0 --reason "duel-gpu0"
    scripts/hw/rtx_power_lock.py release --holder-id duel-0

    # Inspect or reap dead holders:
    scripts/hw/rtx_power_lock.py status --json
    scripts/hw/rtx_power_lock.py reap --json
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import errno
import fcntl
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import tomllib
from typing import Any, Iterator, Mapping, Sequence

SCHEMA_VERSION = 1
DEFAULT_TARGET_WATTS = 425
DEFAULT_RESTORE_WATTS = 600
MIN_WATTS = 150
MAX_WATTS = 600
DEFAULT_GPUS = (0, 1)
DEFAULT_CONFIG_PATH = "/etc/gpu-powerd/config.toml"
DEFAULT_RELOAD_TIMEOUT_S = 15.0
DEFAULT_POLL_INTERVAL_S = 0.25
DEFAULT_SET_TIMEOUT_S = 660.0
DEFAULT_STATUS_TIMEOUT_S = 15.0
DEFAULT_STOP_GRACE_S = 30.0
LIMIT_TOLERANCE_W = 0.5

_THIS_REPO = Path(__file__).resolve().parents[2]
_SAFE_SET_ARG_RE = re.compile(r"^gpu\.(0|[1-9][0-9]*)\.max_w=([1-9][0-9]*)$")
_HOLDER_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
_FORBIDDEN_KEY_TOKENS = (
    "base" + "_w",
    "fallback" + "_w",
    "system_budget_w",
    "hard_c",
    "target_c",
    "throttle_start_c",
    "sensor_fail_w",
)


class PowerLockError(RuntimeError):
    """Base error for RTX power-lock operations."""


class PowerLockWriteError(PowerLockError):
    """Raised when ``gpu-powerd set`` fails or omits its confirmation line."""


class PowerLockVerifyError(PowerLockError):
    """Raised when ``gpu-powerd status`` fails to confirm the expected state."""


class PowerLockConflictError(PowerLockError):
    """Raised on incompatible active target wattage/GPUs or duplicate holder."""


class PowerLockDriftError(PowerLockError):
    """Raised when live ``gpu-powerd`` drifted from the recorded active lock."""


class PowerLockNotFoundError(PowerLockError):
    """Raised when releasing an unknown holder without ``if_present=True``."""


class PowerLockStateError(PowerLockError):
    """Raised when lock state on disk is corrupt or fails safety checks."""


class PowerLockConfig:
    """Immutable configuration and command injection surface for the shared power lock.

    Implemented without ``@dataclass`` so callers loading this module via
    ``importlib.util.spec_from_file_location`` without registering ``sys.modules``
    never hit ``dataclasses`` module-namespace lookup failures under PEP 563.
    """

    __slots__ = (
        "state_dir",
        "config_path",
        "gpu_powerd_bin",
        "sudo_bin",
        "no_sudo",
        "peerswarm_db",
        "reload_timeout_s",
        "poll_interval_s",
        "set_timeout_s",
        "status_timeout_s",
    )

    def __init__(
        self,
        state_dir: Path,
        config_path: str = DEFAULT_CONFIG_PATH,
        gpu_powerd_bin: str = "gpu-powerd",
        sudo_bin: str | None = None,
        no_sudo: bool = False,
        peerswarm_db: Path | None = None,
        reload_timeout_s: float = DEFAULT_RELOAD_TIMEOUT_S,
        poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
        set_timeout_s: float = DEFAULT_SET_TIMEOUT_S,
        status_timeout_s: float = DEFAULT_STATUS_TIMEOUT_S,
    ) -> None:
        object.__setattr__(self, "state_dir", Path(state_dir))
        object.__setattr__(self, "config_path", _validate_config_path(config_path))
        object.__setattr__(self, "gpu_powerd_bin", str(gpu_powerd_bin))
        object.__setattr__(self, "sudo_bin", sudo_bin)
        object.__setattr__(self, "no_sudo", bool(no_sudo))
        object.__setattr__(self, "peerswarm_db", Path(peerswarm_db) if peerswarm_db is not None else None)
        object.__setattr__(
            self, "reload_timeout_s", _validate_non_negative_float(reload_timeout_s, "reload_timeout_s")
        )
        object.__setattr__(
            self, "poll_interval_s", _validate_positive_float(poll_interval_s, "poll_interval_s")
        )
        object.__setattr__(
            self, "set_timeout_s", _validate_positive_float(set_timeout_s, "set_timeout_s")
        )
        object.__setattr__(
            self, "status_timeout_s", _validate_positive_float(status_timeout_s, "status_timeout_s")
        )

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("PowerLockConfig is immutable")

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={getattr(self, k)!r}" for k in self.__slots__)
        return f"PowerLockConfig({fields})"

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        *,
        state_dir: Path | str | None = None,
        config_path: str | None = None,
        gpu_powerd_bin: str | None = None,
        sudo_bin: str | None = None,
        no_sudo: bool | None = None,
        peerswarm_db: Path | str | None = None,
        reload_timeout_s: float | None = None,
        poll_interval_s: float | None = None,
        set_timeout_s: float | None = None,
        status_timeout_s: float | None = None,
    ) -> "PowerLockConfig":
        environ = os.environ if env is None else env
        resolved_state = (
            Path(state_dir).expanduser()
            if state_dir is not None
            else default_state_dir(environ)
        )
        resolved_config = (
            config_path
            if config_path is not None
            else (environ.get("CUTEAFD_GPU_POWERD_CONFIG") or DEFAULT_CONFIG_PATH)
        )
        resolved_powerd = (
            gpu_powerd_bin
            if gpu_powerd_bin is not None
            else (environ.get("CUTEAFD_GPU_POWERD_BIN") or "gpu-powerd")
        )
        env_sudo = environ.get("CUTEAFD_RTX_POWER_SUDO_BIN")
        if sudo_bin is not None:
            resolved_sudo: str | None = sudo_bin
        elif env_sudo is not None:
            resolved_sudo = env_sudo
        else:
            resolved_sudo = None

        if no_sudo is not None:
            resolved_no_sudo = bool(no_sudo)
        else:
            raw_no_sudo = (environ.get("CUTEAFD_RTX_POWER_NO_SUDO") or "").strip().lower()
            resolved_no_sudo = raw_no_sudo in ("1", "true", "yes", "on") or (
                resolved_sudo is not None and resolved_sudo.strip().lower() in ("", "none")
            )

        if peerswarm_db is not None:
            resolved_db: Path | None = Path(peerswarm_db).expanduser()
        else:
            resolved_db = default_peerswarm_db(resolved_state, environ)

        return cls(
            state_dir=resolved_state,
            config_path=_validate_config_path(resolved_config),
            gpu_powerd_bin=resolved_powerd,
            sudo_bin=resolved_sudo,
            no_sudo=resolved_no_sudo,
            peerswarm_db=resolved_db,
            reload_timeout_s=_validate_non_negative_float(
                DEFAULT_RELOAD_TIMEOUT_S if reload_timeout_s is None else reload_timeout_s,
                "reload_timeout_s",
            ),
            poll_interval_s=_validate_positive_float(
                DEFAULT_POLL_INTERVAL_S if poll_interval_s is None else poll_interval_s,
                "poll_interval_s",
            ),
            set_timeout_s=_validate_positive_float(
                DEFAULT_SET_TIMEOUT_S if set_timeout_s is None else set_timeout_s,
                "set_timeout_s",
            ),
            status_timeout_s=_validate_positive_float(
                DEFAULT_STATUS_TIMEOUT_S if status_timeout_s is None else status_timeout_s,
                "status_timeout_s",
            ),
        )


def _home(env: Mapping[str, str] | None) -> Path:
    raw = None if env is None else env.get("HOME")
    return (Path(raw) if raw else Path.home()).expanduser().resolve()


def _read_toml_state_dir(ps_root: Path) -> Path | None:
    cfg = ps_root / "peerswarm.toml"
    if not cfg.is_file():
        return None
    try:
        data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project") if isinstance(data, dict) else None
    rel = str((project or {}).get("state_dir") or "peerswarm.state")
    return (ps_root / rel).resolve()


def _swarm_root_and_state(
    start: Path | None = None, env: Mapping[str, str] | None = None
) -> tuple[Path | None, Path | None]:
    environ = os.environ if env is None else env
    explicit = (environ.get("PEERSWARM_ROOT") or "").strip()
    if explicit:
        root = Path(explicit).expanduser().resolve()
        sd = _read_toml_state_dir(root)
        if sd is not None:
            return root, sd

    cur = (start or _THIS_REPO).resolve()
    candidates = [p for p in (cur, *cur.parents) if (p / "peerswarm.toml").is_file()]
    if not candidates:
        return None, None
    for outer in reversed(candidates):
        sd = _read_toml_state_dir(outer)
        if sd is not None and (cur == sd or cur.is_relative_to(sd)):
            return outer, sd
    first = candidates[0]
    return first, _read_toml_state_dir(first)


def _root_belongs_to_home(root: Path, home: Path) -> bool:
    if root.is_relative_to(home):
        return True
    dev_link = home / "Developer"
    if dev_link.is_symlink():
        try:
            if root.is_relative_to(dev_link.resolve()):
                return True
        except OSError:
            pass
    return False


def default_state_dir(env: Mapping[str, str] | None = None) -> Path:
    """Resolve the shared host RTX power-lock state directory.

    Resolution order:
    1. ``CUTEAFD_RTX_POWER_LOCK_DIR`` (explicit override; pytest sets this),
    2. ``PEERSWARM_STATE_DIR/work/rtx-power-lock`` (exported by PeerSwarm jobs),
    3. ``CUTEAFD_LOCK_DIR/rtx-power-lock`` (legacy test lock override),
    4. ``<swarm state_dir>/work/rtx-power-lock`` when the checkout lives under
       ``$HOME`` (nested worktrees share the outer repository's state),
    5. ``$HOME/Developer/cuteafd/peerswarm.state/work/rtx-power-lock``.
    """
    environ = os.environ if env is None else env
    explicit = (environ.get("CUTEAFD_RTX_POWER_LOCK_DIR") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    ps_state = (environ.get("PEERSWARM_STATE_DIR") or "").strip()
    if ps_state:
        return Path(ps_state).expanduser() / "work" / "rtx-power-lock"
    legacy_lock = (environ.get("CUTEAFD_LOCK_DIR") or "").strip()
    if legacy_lock:
        return Path(legacy_lock).expanduser() / "rtx-power-lock"
    home = _home(environ)
    root, sd = _swarm_root_and_state(env=environ)
    if root is not None and sd is not None and _root_belongs_to_home(root, home):
        return sd / "work" / "rtx-power-lock"
    return home / "Developer" / "cuteafd" / "peerswarm.state" / "work" / "rtx-power-lock"


def default_peerswarm_db(
    state_dir: Path | None = None, env: Mapping[str, str] | None = None
) -> Path:
    """Resolve the read-only PeerSwarm SQLite database for ticket checks."""
    environ = os.environ if env is None else env
    explicit = (environ.get("CUTEAFD_RTX_POWER_PEERSWARM_DB") or "").strip()
    if explicit:
        return Path(explicit).expanduser()
    if state_dir is not None:
        colocated = state_dir.parent / "peerswarm.db"
        if colocated.is_file():
            return colocated
    ps_state = (environ.get("PEERSWARM_STATE_DIR") or "").strip()
    if ps_state:
        return Path(ps_state).expanduser() / "work" / "peerswarm.db"
    home = _home(environ)
    root, sd = _swarm_root_and_state(env=environ)
    if root is not None and sd is not None and _root_belongs_to_home(root, home):
        return sd / "work" / "peerswarm.db"
    return home / "Developer" / "cuteafd" / "peerswarm.state" / "work" / "peerswarm.db"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return val


def _validate_positive_float(value: float, name: str) -> float:
    val = _validate_non_negative_float(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return val


def _validate_config_path(path: str) -> str:
    text = str(path).strip()
    if not text or not text.startswith("/") or "\n" in text or "\r" in text or "\x00" in text:
        raise ValueError(f"config_path must be an absolute path without control chars: {path!r}")
    return text


def _validate_watts(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if not (MIN_WATTS <= value <= MAX_WATTS):
        raise ValueError(f"{name} must be within {MIN_WATTS}..{MAX_WATTS} W, got {value}")
    return value


def parse_gpus(raw: str | Sequence[int]) -> tuple[int, ...]:
    """Parse and validate a canonical sorted tuple of distinct GPU indices."""
    items: list[int] = []
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if not parts:
            raise ValueError("gpus must not be empty")
        for part in parts:
            if not re.fullmatch(r"0|[1-9][0-9]*", part):
                raise ValueError(f"invalid GPU index {part!r} in {raw!r}")
            items.append(int(part))
    else:
        for entry in raw:
            if isinstance(entry, bool) or not isinstance(entry, int) or entry < 0:
                raise ValueError(f"invalid GPU index {entry!r}")
            items.append(entry)
        if not items:
            raise ValueError("gpus must not be empty")
    if len(set(items)) != len(items):
        raise ValueError(f"duplicate GPU index in {raw!r}")
    return tuple(sorted(items))


def _validate_holder_id(holder_id: str) -> str:
    text = str(holder_id).strip()
    if not _HOLDER_ID_RE.fullmatch(text):
        raise ValueError(
            f"invalid holder_id {holder_id!r} (expected 1..128 chars of [A-Za-z0-9._:@/-])"
        )
    return text


def _generate_holder_id(pid: int) -> str:
    return f"rtxlock-{pid}-{secrets.token_hex(4)}"


def _sanitize_context(text: str, *, max_len: int = 180) -> str:
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or "")).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    # Strip any accidental mention of forbidden thermal-key names from user reason strings.
    for token in _FORBIDDEN_KEY_TOKENS:
        cleaned = re.sub(re.escape(token), "forbidden-key", cleaned, flags=re.IGNORECASE)
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 3].rstrip() + "..."
    return cleaned or "rtx-timing"


def _assert_safe_powerd_set_args(kv_args: Sequence[str]) -> None:
    if not kv_args:
        raise PowerLockError("refusing empty gpu-powerd set argument list")
    for arg in kv_args:
        lower = arg.lower()
        for forbidden in _FORBIDDEN_KEY_TOKENS:
            if forbidden in lower:
                raise PowerLockError(f"refusing forbidden gpu-powerd key in {arg!r}")
        match = _SAFE_SET_ARG_RE.fullmatch(arg)
        if not match:
            raise PowerLockError(f"refusing non-max_w gpu-powerd argument {arg!r}")
        watts = int(match.group(2))
        _validate_watts(watts, "gpu-powerd max_w")


def read_boot_id() -> str | None:
    """Read Linux kernel boot UUID so stale records never survive a host reboot."""
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
        return value or None
    except OSError:
        return None


def read_proc_stat(pid: int) -> tuple[str, int, int] | None:
    """Return ``(state, ppid, start_ticks)`` from ``/proc/<pid>/stat``.

    Parses past the last ``)`` so process names containing spaces or parentheses
    are handled safely, matching ``peerswarm/src/proc_util.rs``.
    """
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    open_idx = text.find("(")
    close_idx = text.rfind(")")
    if open_idx < 0 or close_idx <= open_idx:
        return None
    fields = text[close_idx + 1 :].strip().split()
    if len(fields) <= 19:
        return None
    state = fields[0][:1]
    try:
        ppid = int(fields[1])
        start_ticks = int(fields[19])
    except ValueError:
        return None
    if start_ticks <= 0:
        return None
    return state, ppid, start_ticks


def is_process_alive(pid: int, expected_start_ticks: int) -> bool:
    """True iff ``pid`` exists, is non-zombie, and matches ``expected_start_ticks``."""
    if (
        isinstance(pid, bool)
        or isinstance(expected_start_ticks, bool)
        or not isinstance(pid, int)
        or not isinstance(expected_start_ticks, int)
        or pid <= 0
        or expected_start_ticks <= 0
    ):
        return False
    stat = read_proc_stat(pid)
    if stat is None:
        return False
    state, _ppid, actual_ticks = stat
    if state in ("Z", "X"):
        return False
    return actual_ticks == expected_start_ticks


def _resolve_ticket_from_env(env: Mapping[str, str] | None = None) -> int | None:
    environ = os.environ if env is None else env
    for key in ("PEERSWARM_RESOURCE_TICKET", "PEERSWARM_LEASE_TICKET"):
        raw = (environ.get(key) or "").strip()
        if raw:
            if not re.fullmatch(r"[1-9][0-9]*", raw):
                raise ValueError(f"invalid {key}={raw!r} (expected positive integer)")
            return int(raw)
    return None


def _query_peerswarm_ticket(db_path: Path, ticket_seq: int) -> tuple[bool, str | None]:
    """Check read-only whether ``resource_tickets.seq == ticket_seq`` is still held."""
    if not db_path.is_file():
        return False, "peerswarm_db_missing"
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        row = conn.execute(
            "SELECT state, pid, pid_start_ticks FROM resource_tickets WHERE seq = ?1",
            (ticket_seq,),
        ).fetchone()
    except sqlite3.OperationalError as exc:
        msg = str(exc).lower()
        if "locked" in msg or "busy" in msg:
            raise PowerLockStateError(
                f"PeerSwarm DB {db_path} busy while checking ticket #{ticket_seq}: {exc}"
            ) from exc
        raise PowerLockStateError(
            f"failed to query PeerSwarm DB {db_path} for ticket #{ticket_seq}: {exc}"
        ) from exc
    except sqlite3.Error as exc:
        raise PowerLockStateError(
            f"failed to query PeerSwarm DB {db_path} for ticket #{ticket_seq}: {exc}"
        ) from exc
    finally:
        if conn is not None:
            conn.close()

    if row is None:
        return False, "peerswarm_ticket_missing"
    state, t_pid, t_start_ticks = row[0], row[1], row[2]
    if str(state) != "held":
        return False, f"peerswarm_ticket_state_{state}"
    if (
        isinstance(t_pid, int)
        and isinstance(t_start_ticks, int)
        and t_pid > 0
        and t_start_ticks > 0
        and not is_process_alive(t_pid, t_start_ticks)
    ):
        return False, "peerswarm_ticket_pid_dead"
    return True, None


def _inspect_holder_liveness(
    holder: Mapping[str, Any], current_boot_id: str | None
) -> tuple[bool, str | None]:
    pid = holder.get("pid")
    start_ticks = holder.get("pid_start_ticks")
    if (
        isinstance(pid, bool)
        or isinstance(start_ticks, bool)
        or not isinstance(pid, int)
        or not isinstance(start_ticks, int)
        or pid <= 0
        or start_ticks <= 0
    ):
        return False, "invalid_pid_record"

    recorded_boot = holder.get("boot_id")
    if recorded_boot and current_boot_id and recorded_boot != current_boot_id:
        return False, "boot_id_changed"

    stat = read_proc_stat(pid)
    if stat is None:
        return False, "pid_not_found"
    proc_state, _ppid, actual_ticks = stat
    if proc_state in ("Z", "X"):
        return False, f"pid_state_{proc_state}"
    if actual_ticks != start_ticks:
        return False, "pid_start_ticks_mismatch"

    ticket_seq = holder.get("peerswarm_ticket_seq")
    if ticket_seq is not None:
        if isinstance(ticket_seq, bool) or not isinstance(ticket_seq, int) or ticket_seq <= 0:
            return False, "invalid_peerswarm_ticket"
        raw_db = holder.get("peerswarm_db_path")
        if not raw_db:
            return False, "peerswarm_db_missing"
        alive_ticket, ticket_reason = _query_peerswarm_ticket(Path(str(raw_db)), ticket_seq)
        if not alive_ticket:
            return False, ticket_reason

    return True, None


@contextlib.contextmanager
def _state_flock(state_dir: Path) -> Iterator[None]:
    if state_dir.is_symlink():
        raise PowerLockStateError(f"power-lock state_dir must not be a symlink: {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    if state_dir.is_symlink():
        raise PowerLockStateError(f"power-lock state_dir must not be a symlink: {state_dir}")
    lock_path = state_dir / "lock"
    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(lock_path), flags, 0o644)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PowerLockStateError(f"power-lock lockfile must not be a symlink: {lock_path}") from exc
        raise
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _empty_state() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "active": None,
        "pending_restore": None,
        "holders": [],
    }


def _load_state(state_dir: Path) -> dict[str, Any]:
    state_path = state_dir / "state.json"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(str(state_path), flags)
    except FileNotFoundError:
        return _empty_state()
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise PowerLockStateError(f"state.json must not be a symlink: {state_path}") from exc
        raise PowerLockStateError(f"unable to open {state_path}: {exc}") from exc
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            raw = handle.read()
    except OSError as exc:
        raise PowerLockStateError(f"unable to read {state_path}: {exc}") from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise PowerLockStateError(f"corrupt power-lock state JSON at {state_path}: {exc}") from exc

    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION:
        raise PowerLockStateError(
            f"unsupported power-lock state schema in {state_path}: {data!r}"
        )
    holders = data.get("holders")
    active = data.get("active")
    pending = data.get("pending_restore")
    if not isinstance(holders, list) or not all(isinstance(h, dict) for h in holders):
        raise PowerLockStateError(f"invalid holders list in {state_path}")
    if active is not None and not isinstance(active, dict):
        raise PowerLockStateError(f"invalid active block in {state_path}")
    if pending is not None and not isinstance(pending, dict):
        raise PowerLockStateError(f"invalid pending_restore block in {state_path}")
    return {
        "schema_version": SCHEMA_VERSION,
        "active": dict(active) if active is not None else None,
        "pending_restore": dict(pending) if pending is not None else None,
        "holders": [dict(h) for h in holders],
    }


def _fsync_dir(path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dfd = os.open(str(path), flags)
    except OSError:
        return
    try:
        os.fsync(dfd)
    except OSError:
        pass
    finally:
        os.close(dfd)


def _save_state(state_dir: Path, state: Mapping[str, Any]) -> None:
    state_path = state_dir / "state.json"
    if state_path.is_symlink():
        raise PowerLockStateError(f"state.json must not be a symlink: {state_path}")
    payload = (json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8")
    tmp_name = f"state.json.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    tmp_path = state_dir / tmp_name
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(tmp_path), flags, 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(state_path))
        _fsync_dir(state_dir)
    except BaseException:
        try:
            os.unlink(str(tmp_path))
        except OSError:
            pass
        raise


def _build_set_command(
    config: PowerLockConfig,
    *,
    gpus: tuple[int, ...],
    watts: int,
    config_path: str,
    agent_context: str,
) -> list[str]:
    _validate_watts(watts, "watts")
    kv_args = [f"gpu.{idx}.max_w={watts}" for idx in gpus]
    _assert_safe_powerd_set_args(kv_args)

    base_cmd = [config.gpu_powerd_bin, "set", *kv_args]
    if config_path != DEFAULT_CONFIG_PATH:
        base_cmd.extend(["--config", config_path])

    if config.no_sudo or (
        config.sudo_bin is not None and config.sudo_bin.strip().lower() in ("", "none")
    ):
        return base_cmd

    if config.sudo_bin is not None:
        sudo_path = config.sudo_bin
    elif os.geteuid() == 0:
        return base_cmd
    else:
        sudo_path = shutil.which("agent-sudo") or shutil.which("sudo") or ""
        if not sudo_path:
            raise PowerLockWriteError("neither agent-sudo nor sudo found on PATH")

    if Path(sudo_path).name == "agent-sudo":
        return [sudo_path, "--agent-context", _sanitize_context(agent_context), *base_cmd]
    return [sudo_path, *base_cmd]


def _run_powerd_set(
    config: PowerLockConfig,
    *,
    gpus: tuple[int, ...],
    watts: int,
    config_path: str,
    agent_context: str,
) -> tuple[int, str, bool, list[str]]:
    cmd = _build_set_command(
        config,
        gpus=gpus,
        watts=watts,
        config_path=config_path,
        agent_context=agent_context,
    )
    expected_wrote = f"wrote {config_path}"
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=config.set_timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PowerLockWriteError(f"failed to invoke gpu-powerd set ({cmd!r}): {exc}") from exc

    output = proc.stdout or ""
    wrote_confirmed = any(line.strip() == expected_wrote for line in output.splitlines())
    return proc.returncode, output, wrote_confirmed, cmd


def read_powerd_status(
    config: PowerLockConfig,
    *,
    gpus: tuple[int, ...] = DEFAULT_GPUS,
) -> dict[str, Any]:
    """Query live ``gpu-powerd status --json`` read-only and parse managed GPUs."""
    cmd = [config.gpu_powerd_bin, "status", "--json"]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=config.status_timeout_s,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise PowerLockVerifyError(f"failed to run {' '.join(cmd)}: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-400:]
        raise PowerLockVerifyError(
            f"{' '.join(cmd)} exited {proc.returncode}" + (f": {detail}" if detail else "")
        )

    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise PowerLockVerifyError(f"invalid JSON from {' '.join(cmd)}: {exc}") from exc
    if not isinstance(data, dict):
        raise PowerLockVerifyError(f"unexpected JSON payload from {' '.join(cmd)}")

    running = bool(data.get("running") is True)
    config_error = data.get("config_error")
    gpus_raw = data.get("gpus")
    if not isinstance(gpus_raw, list):
        raise PowerLockVerifyError("gpu-powerd status JSON missing 'gpus' list")

    by_index: dict[int, dict[str, Any]] = {}
    for item in gpus_raw:
        if not isinstance(item, dict) or not isinstance(item.get("index"), int):
            continue
        idx = item["index"]
        max_w_raw = item.get("max_w")
        limit_w_raw = item.get("limit_w")
        if max_w_raw is None or limit_w_raw is None:
            raise PowerLockVerifyError(f"gpu-powerd status GPU {idx} missing max_w/limit_w")
        max_w = float(max_w_raw)
        limit_w = float(limit_w_raw)
        if not (math.isfinite(max_w) and math.isfinite(limit_w)):
            raise PowerLockVerifyError(f"gpu-powerd status GPU {idx} non-finite power values")
        reading = item.get("reading") if isinstance(item.get("reading"), dict) else {}
        reading_limit_raw = reading.get("limit_w")
        reading_limit_w = (
            float(reading_limit_raw)
            if isinstance(reading_limit_raw, (int, float))
            and not isinstance(reading_limit_raw, bool)
            and math.isfinite(float(reading_limit_raw))
            else None
        )
        plan = item.get("plan") if isinstance(item.get("plan"), dict) else {}
        by_index[idx] = {
            "index": idx,
            "max_w": max_w,
            "limit_w": limit_w,
            "reading_limit_w": reading_limit_w,
            "bound": plan.get("bound"),
            "reason": plan.get("reason"),
        }

    missing = [idx for idx in gpus if idx not in by_index]
    if missing:
        raise PowerLockVerifyError(
            f"gpu-powerd status missing managed GPU index(es) {missing}; reported {sorted(by_index)}"
        )

    return {
        "running": running,
        "config_error": config_error,
        "budget_w": data.get("budget_w"),
        "gpus": {idx: by_index[idx] for idx in gpus},
    }


def _check_status_match(
    snap: Mapping[str, Any],
    *,
    gpus: tuple[int, ...],
    expected_max_w: int,
    require_limit_le: bool = False,
    require_limit_eq: bool = False,
) -> str | None:
    if not snap.get("running"):
        return "gpu-powerd daemon is not running"
    cfg_err = snap.get("config_error")
    if cfg_err not in (None, ""):
        return f"gpu-powerd config_error: {cfg_err}"
    gpu_map = snap.get("gpus") or {}
    for idx in gpus:
        entry = gpu_map.get(idx)
        if entry is None:
            return f"GPU {idx} missing from gpu-powerd status"
        max_w = float(entry["max_w"])
        limit_w = float(entry["limit_w"])
        reading_limit_w = entry.get("reading_limit_w")
        if abs(max_w - float(expected_max_w)) > 1e-6:
            return f"GPU {idx} max_w={max_w:g} W (expected {expected_max_w} W)"
        if require_limit_eq:
            if abs(limit_w - float(expected_max_w)) > LIMIT_TOLERANCE_W:
                return (
                    f"GPU {idx} limit_w={limit_w:g} W (expected {expected_max_w} W; "
                    f"reason={entry.get('reason')!r})"
                )
            if (
                reading_limit_w is not None
                and abs(float(reading_limit_w) - float(expected_max_w)) > LIMIT_TOLERANCE_W
            ):
                return (
                    f"GPU {idx} reading limit_w={float(reading_limit_w):g} W "
                    f"(expected {expected_max_w} W)"
                )
        elif require_limit_le:
            if limit_w > float(expected_max_w) + LIMIT_TOLERANCE_W:
                return f"GPU {idx} limit_w={limit_w:g} W exceeds cap {expected_max_w} W"
            if (
                reading_limit_w is not None
                and float(reading_limit_w) > float(expected_max_w) + LIMIT_TOLERANCE_W
            ):
                return (
                    f"GPU {idx} reading limit_w={float(reading_limit_w):g} W "
                    f"exceeds cap {expected_max_w} W"
                )
    return None


def _wait_powerd_status(
    config: PowerLockConfig,
    *,
    gpus: tuple[int, ...],
    expected_max_w: int,
    require_limit_le: bool = False,
    require_limit_eq: bool = False,
    timeout_s: float,
    fail_fast_on_max_mismatch: bool = False,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.0, timeout_s)
    last_reason = "no status sample collected"
    while True:
        try:
            snap = read_powerd_status(config, gpus=gpus)
        except PowerLockVerifyError as exc:
            last_reason = str(exc)
            snap = None
        else:
            if snap.get("config_error") not in (None, ""):
                raise PowerLockVerifyError(
                    f"gpu-powerd reported config_error: {snap['config_error']}"
                )
            if fail_fast_on_max_mismatch:
                max_mismatch = _check_status_match(
                    snap, gpus=gpus, expected_max_w=expected_max_w
                )
                if max_mismatch is not None:
                    raise PowerLockDriftError(
                        f"gpu-powerd drifted while waiting for exact limit: {max_mismatch}"
                    )
            mismatch = _check_status_match(
                snap,
                gpus=gpus,
                expected_max_w=expected_max_w,
                require_limit_le=require_limit_le,
                require_limit_eq=require_limit_eq,
            )
            if mismatch is None:
                return snap
            last_reason = mismatch

        now = time.monotonic()
        if now >= deadline:
            raise PowerLockVerifyError(
                f"gpu-powerd status did not reach max_w={expected_max_w} W on GPUs {list(gpus)} "
                f"within {timeout_s:g}s: {last_reason}"
            )
        time.sleep(min(config.poll_interval_s, max(0.0, deadline - now)))


def _restore_floating_locked(
    state: dict[str, Any],
    config: PowerLockConfig,
    *,
    reason: str,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Restore floating max_w from ``state['pending_restore']`` under flock."""
    pending = state.get("pending_restore")
    if not isinstance(pending, dict):
        raise PowerLockStateError("cannot restore floating power without pending_restore metadata")
    restore_watts = _validate_watts(int(pending["restore_watts"]), "restore_watts")
    gpus = parse_gpus(pending["gpus"])
    config_path = _validate_config_path(str(pending.get("config_path") or config.config_path))

    context = (
        f"Restore RTX floating max_w={restore_watts} on GPUs {','.join(map(str, gpus))} "
        f"(refcount 0) after {_sanitize_context(reason, max_len=80)}; 850 W budget unchanged"
    )
    rc, output, wrote_confirmed, _cmd = _run_powerd_set(
        config,
        gpus=gpus,
        watts=restore_watts,
        config_path=config_path,
        agent_context=context,
    )
    if rc != 0 or not wrote_confirmed:
        raise PowerLockWriteError(
            f"failed to restore floating max_w={restore_watts} W (rc={rc}, "
            f"wrote_confirmed={wrote_confirmed}, expected='wrote {config_path}'): "
            f"{output.strip()[-400:]}"
        )

    verified = _wait_powerd_status(
        config,
        gpus=gpus,
        expected_max_w=restore_watts,
        require_limit_le=False,
        require_limit_eq=False,
        timeout_s=config.reload_timeout_s,
    )
    restored_spec = dict(pending)
    state["pending_restore"] = None
    state["active"] = None
    _save_state(config.state_dir, state)
    return output, verified, restored_spec


def _restore_spec_from_state(
    state: Mapping[str, Any],
    reaped: Sequence[Mapping[str, Any]],
    config: PowerLockConfig,
    reason: str,
) -> dict[str, Any]:
    source = state.get("active") or state.get("pending_restore") or (reaped[0] if reaped else {})
    restore_watts = int(source.get("restore_watts", DEFAULT_RESTORE_WATTS))
    gpus = list(parse_gpus(source.get("gpus", DEFAULT_GPUS)))
    config_path = _validate_config_path(str(source.get("config_path") or config.config_path))
    return {
        "restore_watts": restore_watts,
        "gpus": gpus,
        "config_path": config_path,
        "reason": reason,
        "recorded_at_utc": _utc_now(),
    }


def _reap_locked(
    state: dict[str, Any],
    config: PowerLockConfig,
    *,
    restore_reason: str | None = None,
) -> dict[str, Any]:
    """Reap dead holders under flock and restore floating power if count hits zero."""
    current_boot_id = read_boot_id()
    live_holders: list[dict[str, Any]] = []
    reaped: list[dict[str, Any]] = []

    for holder in state["holders"]:
        alive, cause = _inspect_holder_liveness(holder, current_boot_id)
        if alive:
            live_holders.append(holder)
        else:
            reaped.append(
                {
                    "holder_id": holder.get("holder_id"),
                    "pid": holder.get("pid"),
                    "pid_start_ticks": holder.get("pid_start_ticks"),
                    "peerswarm_ticket_seq": holder.get("peerswarm_ticket_seq"),
                    "reason": holder.get("reason"),
                    "reap_cause": cause,
                    "restore_watts": holder.get("restore_watts", DEFAULT_RESTORE_WATTS),
                    "gpus": holder.get("gpus", list(DEFAULT_GPUS)),
                    "config_path": holder.get("config_path", config.config_path),
                }
            )

    had_holders = len(state["holders"]) > 0
    if reaped:
        state["holders"] = live_holders
        if live_holders:
            _save_state(config.state_dir, state)
            return {
                "reaped": reaped,
                "reaped_ids": {str(r["holder_id"]) for r in reaped if r.get("holder_id")},
                "restored": False,
                "restore_output": "",
                "live_status": None,
            }
        # Live holders dropped from >0 to 0: journal pending_restore before writing.
        state["pending_restore"] = _restore_spec_from_state(
            state,
            reaped,
            config,
            restore_reason or "reaped dead power-lock holders",
        )
        state["active"] = None
        _save_state(config.state_dir, state)

    # Also recover an inconsistent state where active is set with zero holders.
    if not state["holders"] and state["active"] is not None and state["pending_restore"] is None:
        state["pending_restore"] = _restore_spec_from_state(
            state,
            reaped,
            config,
            restore_reason or "recovered orphaned active lock",
        )
        state["active"] = None
        _save_state(config.state_dir, state)

    if not state["holders"] and state["pending_restore"] is not None:
        output, verified, _spec = _restore_floating_locked(
            state,
            config,
            reason=restore_reason
            or str(state["pending_restore"].get("reason") or "reaped dead power-lock holders"),
        )
        return {
            "reaped": reaped,
            "reaped_ids": {str(r["holder_id"]) for r in reaped if r.get("holder_id")},
            "restored": True,
            "restore_output": output,
            "live_status": verified,
            "had_holders": had_holders,
        }

    return {
        "reaped": reaped,
        "reaped_ids": {str(r["holder_id"]) for r in reaped if r.get("holder_id")},
        "restored": False,
        "restore_output": "",
        "live_status": None,
    }


def _rollback_failed_lock_locked(
    state: dict[str, Any],
    config: PowerLockConfig,
    *,
    reason: str,
) -> str | None:
    """Best-effort rollback to floating after a 0->1 lock wrote config then failed."""
    try:
        _restore_floating_locked(state, config, reason=f"rollback failed lock ({reason})")
        return None
    except PowerLockError as rb_exc:
        return str(rb_exc)


def acquire(
    config: PowerLockConfig | None = None,
    *,
    holder_id: str | None = None,
    pid: int | None = None,
    ticket_seq: int | None = None,
    bind_env_ticket: bool = True,
    target_watts: int = DEFAULT_TARGET_WATTS,
    restore_watts: int = DEFAULT_RESTORE_WATTS,
    gpus: str | Sequence[int] = DEFAULT_GPUS,
    reason: str = "rtx-timing",
    owner: str | None = None,
    wait_limit_exact_s: float = 0.0,
) -> dict[str, Any]:
    """Acquire a reference-counted RTX power lock lease."""
    cfg = PowerLockConfig.from_env() if config is None else config
    norm_gpus = parse_gpus(gpus)
    norm_target = _validate_watts(target_watts, "target_watts")
    norm_restore = _validate_watts(restore_watts, "restore_watts")
    if norm_target >= norm_restore:
        raise ValueError(
            f"target_watts ({norm_target}) must be less than restore_watts ({norm_restore})"
        )
    wait_exact = _validate_non_negative_float(wait_limit_exact_s, "wait_limit_exact_s")

    resolved_pid = os.getpid() if pid is None else pid
    if isinstance(resolved_pid, bool) or not isinstance(resolved_pid, int) or resolved_pid <= 1:
        raise ValueError(f"holder pid must be an integer > 1, got {resolved_pid!r}")
    proc_stat = read_proc_stat(resolved_pid)
    if proc_stat is None or proc_stat[0] in ("Z", "X"):
        raise PowerLockError(f"holder pid {resolved_pid} is not a live non-zombie process")
    pid_start_ticks = proc_stat[2]
    boot_id = read_boot_id()

    resolved_holder_id = (
        _generate_holder_id(resolved_pid)
        if holder_id is None
        else _validate_holder_id(holder_id)
    )

    resolved_ticket = ticket_seq
    if resolved_ticket is None and bind_env_ticket:
        resolved_ticket = _resolve_ticket_from_env()
    peerswarm_db_str: str | None = None
    if resolved_ticket is not None:
        if isinstance(resolved_ticket, bool) or not isinstance(resolved_ticket, int) or resolved_ticket <= 0:
            raise ValueError(f"ticket_seq must be a positive integer, got {resolved_ticket!r}")
        if cfg.peerswarm_db is None:
            raise PowerLockStateError("cannot bind PeerSwarm ticket without peerswarm_db path")
        alive_ticket, ticket_reason = _query_peerswarm_ticket(cfg.peerswarm_db, resolved_ticket)
        if not alive_ticket:
            raise PowerLockError(
                f"PeerSwarm ticket #{resolved_ticket} is not held ({ticket_reason})"
            )
        peerswarm_db_str = str(cfg.peerswarm_db.resolve())

    clean_reason = _sanitize_context(reason, max_len=120)
    resolved_owner = _sanitize_context(
        owner or os.environ.get("PEERSWARM_PEER") or os.environ.get("USER") or "unknown",
        max_len=64,
    )

    new_holder = {
        "holder_id": resolved_holder_id,
        "pid": resolved_pid,
        "pid_start_ticks": pid_start_ticks,
        "boot_id": boot_id,
        "peerswarm_ticket_seq": resolved_ticket,
        "peerswarm_db_path": peerswarm_db_str,
        "reason": clean_reason,
        "owner": resolved_owner,
        "acquired_at_utc": _utc_now(),
        "gpus": list(norm_gpus),
        "target_watts": norm_target,
        "restore_watts": norm_restore,
        "config_path": cfg.config_path,
    }

    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        reap_res = _reap_locked(state, cfg)

        if any(h.get("holder_id") == resolved_holder_id for h in state["holders"]):
            raise PowerLockConflictError(
                f"power-lock holder_id {resolved_holder_id!r} is already active"
            )

        if not state["holders"]:
            # 0 -> 1 transition: journal pending_restore before mutating gpu-powerd.
            state["pending_restore"] = {
                "restore_watts": norm_restore,
                "gpus": list(norm_gpus),
                "config_path": cfg.config_path,
                "reason": clean_reason,
                "recorded_at_utc": _utc_now(),
            }
            _save_state(cfg.state_dir, state)

            lock_context = (
                f"Lock RTX max_w={norm_target} on GPUs {','.join(map(str, norm_gpus))} "
                f"(refcount 0->1) for {clean_reason}; floating {norm_restore} W restored on last exit"
            )
            try:
                rc, output, wrote_confirmed, _cmd = _run_powerd_set(
                    cfg,
                    gpus=norm_gpus,
                    watts=norm_target,
                    config_path=cfg.config_path,
                    agent_context=lock_context,
                )
            except PowerLockWriteError:
                state["pending_restore"] = None
                _save_state(cfg.state_dir, state)
                raise

            if not wrote_confirmed:
                state["pending_restore"] = None
                _save_state(cfg.state_dir, state)
                raise PowerLockWriteError(
                    f"gpu-powerd set did not confirm write for max_w={norm_target} W "
                    f"(rc={rc}, expected='wrote {cfg.config_path}'): {output.strip()[-400:]}"
                )

            if rc != 0:
                rb_err = _rollback_failed_lock_locked(state, cfg, reason=f"set exited {rc}")
                rb_note = f"; rollback failed: {rb_err}" if rb_err else "; rolled back to floating"
                raise PowerLockWriteError(
                    f"gpu-powerd set exited {rc} after writing config{rb_note}: "
                    f"{output.strip()[-400:]}"
                )

            try:
                verified = _wait_powerd_status(
                    cfg,
                    gpus=norm_gpus,
                    expected_max_w=norm_target,
                    require_limit_le=True,
                    require_limit_eq=False,
                    timeout_s=cfg.reload_timeout_s,
                )
            except PowerLockError as exc:
                rb_err = _rollback_failed_lock_locked(state, cfg, reason="status verify failed")
                rb_note = f"; rollback failed: {rb_err}" if rb_err else "; rolled back to floating"
                raise PowerLockVerifyError(f"{exc}{rb_note}") from exc

            active_meta = {
                "target_watts": norm_target,
                "restore_watts": norm_restore,
                "gpus": list(norm_gpus),
                "config_path": cfg.config_path,
                "locked_at_utc": _utc_now(),
                "writer_holder_id": resolved_holder_id,
                "writer_pid": resolved_pid,
                "wrote_line": f"wrote {cfg.config_path}",
            }
            state["active"] = active_meta
            state["pending_restore"] = None
            state["holders"] = [new_holder]
            _save_state(cfg.state_dir, state)
            result = {
                "action": "locked",
                "holder_id": resolved_holder_id,
                "pid": resolved_pid,
                "pid_start_ticks": pid_start_ticks,
                "peerswarm_ticket_seq": resolved_ticket,
                "refcount": 1,
                "wrote": True,
                "target_watts": norm_target,
                "restore_watts": norm_restore,
                "gpus": list(norm_gpus),
                "config_path": cfg.config_path,
                "active": active_meta,
                "powerd_output": output,
                "live_status": verified,
                "reaped": reap_res["reaped"],
                "reap_restored": reap_res["restored"],
            }
        else:
            # N -> N+1 join: check compatibility and live drift without rewriting.
            active = state.get("active")
            if not isinstance(active, dict):
                raise PowerLockStateError("active lock metadata missing while live holders exist")
            active_target = int(active["target_watts"])
            active_restore = int(active["restore_watts"])
            active_gpus = parse_gpus(active["gpus"])
            active_config = _validate_config_path(str(active["config_path"]))
            if (
                active_target != norm_target
                or active_restore != norm_restore
                or active_gpus != norm_gpus
                or active_config != cfg.config_path
            ):
                raise PowerLockConflictError(
                    f"incompatible power-lock request (target={norm_target} W, "
                    f"restore={norm_restore} W, gpus={list(norm_gpus)}, config={cfg.config_path}) "
                    f"while active lock holds (target={active_target} W, "
                    f"restore={active_restore} W, gpus={list(active_gpus)}, config={active_config}) "
                    f"with {len(state['holders'])} live holder(s)"
                )

            try:
                live_snap = read_powerd_status(cfg, gpus=norm_gpus)
            except PowerLockVerifyError as exc:
                raise PowerLockDriftError(
                    f"cannot verify live gpu-powerd status before joining active lock: {exc}"
                ) from exc
            mismatch = _check_status_match(
                live_snap,
                gpus=norm_gpus,
                expected_max_w=norm_target,
                require_limit_le=True,
                require_limit_eq=False,
            )
            if mismatch is not None:
                raise PowerLockDriftError(
                    f"live gpu-powerd drifted away from active {norm_target} W lock: {mismatch}"
                )

            state["holders"].append(new_holder)
            _save_state(cfg.state_dir, state)
            result = {
                "action": "joined",
                "holder_id": resolved_holder_id,
                "pid": resolved_pid,
                "pid_start_ticks": pid_start_ticks,
                "peerswarm_ticket_seq": resolved_ticket,
                "refcount": len(state["holders"]),
                "wrote": False,
                "target_watts": norm_target,
                "restore_watts": norm_restore,
                "gpus": list(norm_gpus),
                "config_path": cfg.config_path,
                "active": active,
                "powerd_output": "",
                "live_status": live_snap,
                "reaped": reap_res["reaped"],
                "reap_restored": reap_res["restored"],
            }

    # Optional thermal cool-down wait runs OUTSIDE flock so concurrent peers are not blocked.
    if wait_exact > 0.0:
        try:
            settled = _wait_powerd_status(
                cfg,
                gpus=norm_gpus,
                expected_max_w=norm_target,
                require_limit_le=True,
                require_limit_eq=True,
                timeout_s=wait_exact,
                fail_fast_on_max_mismatch=True,
            )
            result["live_status"] = settled
        except BaseException:
            try:
                release(
                    resolved_holder_id,
                    config=cfg,
                    reason=f"wait-limit-exact-failed:{clean_reason}",
                    if_present=True,
                )
            except PowerLockError:
                pass
            raise

    return result


def release(
    holder_id: str,
    config: PowerLockConfig | None = None,
    *,
    reason: str | None = None,
    if_present: bool = False,
) -> dict[str, Any]:
    """Release ``holder_id``; restores floating 600 W only when the last holder leaves."""
    cfg = PowerLockConfig.from_env() if config is None else config
    norm_holder_id = _validate_holder_id(holder_id)

    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        reap_res = _reap_locked(state, cfg, restore_reason=reason)

        idx = next(
            (i for i, h in enumerate(state["holders"]) if h.get("holder_id") == norm_holder_id),
            None,
        )
        if idx is None:
            if norm_holder_id in reap_res["reaped_ids"]:
                return {
                    "action": "reaped_and_restored" if reap_res["restored"] else "reaped_and_kept",
                    "holder_id": norm_holder_id,
                    "refcount": len(state["holders"]),
                    "restored": reap_res["restored"],
                    "wrote": reap_res["restored"],
                    "powerd_output": reap_res["restore_output"],
                    "live_status": reap_res["live_status"],
                    "reaped": reap_res["reaped"],
                    "remaining_holders": [h.get("holder_id") for h in state["holders"]],
                }
            if if_present:
                return {
                    "action": "already_absent",
                    "holder_id": norm_holder_id,
                    "refcount": len(state["holders"]),
                    "restored": reap_res["restored"],
                    "wrote": reap_res["restored"],
                    "powerd_output": reap_res["restore_output"],
                    "live_status": reap_res["live_status"],
                    "reaped": reap_res["reaped"],
                    "remaining_holders": [h.get("holder_id") for h in state["holders"]],
                }
            raise PowerLockNotFoundError(f"power-lock holder {norm_holder_id!r} is not active")

        removed = state["holders"].pop(idx)
        if state["holders"]:
            _save_state(cfg.state_dir, state)
            return {
                "action": "kept",
                "holder_id": norm_holder_id,
                "refcount": len(state["holders"]),
                "restored": False,
                "wrote": False,
                "powerd_output": "",
                "live_status": None,
                "reaped": reap_res["reaped"],
                "remaining_holders": [h.get("holder_id") for h in state["holders"]],
            }

        # 1 -> 0 transition: journal pending_restore before mutating gpu-powerd.
        restore_reason = reason or str(removed.get("reason") or "rtx-timing")
        state["pending_restore"] = _restore_spec_from_state(
            state,
            [removed],
            cfg,
            restore_reason,
        )
        state["active"] = None
        _save_state(cfg.state_dir, state)

        output, verified, restored_spec = _restore_floating_locked(
            state, cfg, reason=restore_reason
        )
        return {
            "action": "restored",
            "holder_id": norm_holder_id,
            "refcount": 0,
            "restored": True,
            "wrote": True,
            "restore_watts": restored_spec["restore_watts"],
            "gpus": restored_spec["gpus"],
            "config_path": restored_spec["config_path"],
            "powerd_output": output,
            "live_status": verified,
            "reaped": reap_res["reaped"],
            "remaining_holders": [],
        }


def reap(
    config: PowerLockConfig | None = None,
    *,
    reason: str | None = None,
) -> dict[str, Any]:
    """Reap dead holders under flock and restore floating power if count hits zero."""
    cfg = PowerLockConfig.from_env() if config is None else config
    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        reap_res = _reap_locked(state, cfg, restore_reason=reason)
        return {
            "action": "restored" if reap_res["restored"] else ("reaped" if reap_res["reaped"] else "noop"),
            "refcount": len(state["holders"]),
            "restored": reap_res["restored"],
            "wrote": reap_res["restored"],
            "reaped": reap_res["reaped"],
            "live_holders": list(state["holders"]),
            "active": state["active"],
            "pending_restore": state["pending_restore"],
            "powerd_output": reap_res["restore_output"],
            "live_status": reap_res["live_status"],
        }


def status(
    config: PowerLockConfig | None = None,
    *,
    reap_dead: bool = True,
    include_live: bool = True,
) -> dict[str, Any]:
    """Return lock state, optionally reaping dead holders first (default True)."""
    cfg = PowerLockConfig.from_env() if config is None else config
    if not reap_dead and not cfg.state_dir.exists():
        state = _empty_state()
        reap_res = {"reaped": [], "restored": False, "restore_output": "", "live_status": None}
        return _format_status_result(cfg, state, reap_res, include_live=include_live)

    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        if reap_dead:
            reap_res = _reap_locked(state, cfg)
        else:
            reap_res = {"reaped": [], "restored": False, "restore_output": "", "live_status": None}
        return _format_status_result(cfg, state, reap_res, include_live=include_live)


def _format_status_result(
    cfg: PowerLockConfig,
    state: Mapping[str, Any],
    reap_res: Mapping[str, Any],
    *,
    include_live: bool,
) -> dict[str, Any]:
    active = state["active"]
    live_status = reap_res["live_status"]
    live_error: str | None = None
    drifted = False
    if include_live:
        check_gpus = parse_gpus(active["gpus"]) if isinstance(active, dict) else DEFAULT_GPUS
        if live_status is None:
            try:
                live_status = read_powerd_status(cfg, gpus=check_gpus)
            except PowerLockVerifyError as exc:
                live_error = str(exc)
        if isinstance(active, dict):
            if live_status is None:
                drifted = True
            else:
                mismatch = _check_status_match(
                    live_status,
                    gpus=check_gpus,
                    expected_max_w=int(active["target_watts"]),
                    require_limit_le=True,
                    require_limit_eq=False,
                )
                if mismatch is not None:
                    drifted = True
                    live_error = mismatch

    return {
        "state_dir": str(cfg.state_dir),
        "locked": bool(state["holders"]),
        "refcount": len(state["holders"]),
        "active": active,
        "pending_restore": state["pending_restore"],
        "holders": list(state["holders"]),
        "reaped": reap_res["reaped"],
        "restored": reap_res["restored"],
        "live_status": live_status,
        "live_error": live_error,
        "drifted": drifted,
    }


@contextlib.contextmanager
def hold(
    config: PowerLockConfig | None = None,
    *,
    holder_id: str | None = None,
    ticket_seq: int | None = None,
    bind_env_ticket: bool = True,
    target_watts: int = DEFAULT_TARGET_WATTS,
    restore_watts: int = DEFAULT_RESTORE_WATTS,
    gpus: str | Sequence[int] = DEFAULT_GPUS,
    reason: str = "rtx-timing",
    owner: str | None = None,
    wait_limit_exact_s: float = 0.0,
) -> Iterator[dict[str, Any]]:
    """Context manager holding a shared RTX power lock for the current process."""
    cfg = PowerLockConfig.from_env() if config is None else config
    lease = acquire(
        cfg,
        holder_id=holder_id,
        pid=os.getpid(),
        ticket_seq=ticket_seq,
        bind_env_ticket=bind_env_ticket,
        target_watts=target_watts,
        restore_watts=restore_watts,
        gpus=gpus,
        reason=reason,
        owner=owner,
        wait_limit_exact_s=wait_limit_exact_s,
    )
    try:
        yield lease
    finally:
        handled = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
        prev: dict[int, Any] = {}
        in_main = threading.current_thread() is threading.main_thread()
        if in_main:
            for sig in handled:
                prev[sig] = signal.signal(sig, signal.SIG_IGN)
        try:
            release(lease["holder_id"], config=cfg, reason=reason, if_present=True)
        finally:
            if in_main:
                for sig, handler in prev.items():
                    signal.signal(sig, handler)


def exec_command(
    command: Sequence[str],
    config: PowerLockConfig | None = None,
    *,
    holder_id: str | None = None,
    ticket_seq: int | None = None,
    bind_env_ticket: bool = True,
    target_watts: int = DEFAULT_TARGET_WATTS,
    restore_watts: int = DEFAULT_RESTORE_WATTS,
    gpus: str | Sequence[int] = DEFAULT_GPUS,
    reason: str = "rtx-timing",
    owner: str | None = None,
    wait_limit_exact_s: float = 0.0,
    stop_grace_s: float = DEFAULT_STOP_GRACE_S,
    quiet: bool = False,
) -> int:
    """Run ``command`` under a shared RTX power lock with signal-safe teardown.

    The wrapper stays alive for the lifetime of ``command`` (bound to its own
    PID), forwards SIGTERM/SIGINT/SIGHUP to the child's process group, waits
    for the child to exit before releasing the power lock, and refuses to mask
    a failed floating-power restore with exit code 0.
    """
    if not command:
        raise ValueError("exec requires a command after --")
    grace = _validate_non_negative_float(stop_grace_s, "stop_grace_s")
    cfg = PowerLockConfig.from_env() if config is None else config

    lease = acquire(
        cfg,
        holder_id=holder_id,
        pid=os.getpid(),
        ticket_seq=ticket_seq,
        bind_env_ticket=bind_env_ticket,
        target_watts=target_watts,
        restore_watts=restore_watts,
        gpus=gpus,
        reason=reason,
        owner=owner,
        wait_limit_exact_s=wait_limit_exact_s,
    )
    if not quiet:
        _print_human_acquire(lease, stream=sys.stderr)

    received_signal: list[int | None] = [None]
    child_ref: list[subprocess.Popen[Any] | None] = [None]
    handled_signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    prev_handlers: dict[int, Any] = {}

    def _signal_child_group(proc: subprocess.Popen[Any], signum: int) -> None:
        try:
            os.killpg(proc.pid, signum)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                proc.send_signal(signum)
            except ProcessLookupError:
                pass

    def _on_signal(signum: int, _frame: Any) -> None:
        if received_signal[0] is None:
            received_signal[0] = signum
        proc = child_ref[0]
        if proc is not None and proc.poll() is None:
            _signal_child_group(proc, signum)

    child_rc = 0
    release_error: BaseException | None = None
    release_res: dict[str, Any] | None = None
    try:
        for sig in handled_signals:
            prev_handlers[sig] = signal.signal(sig, _on_signal)

        if received_signal[0] is not None:
            child_rc = 128 + received_signal[0]
        else:
            child_env = dict(os.environ)
            child_env["CUTEAFD_RTX_POWER_LOCK_HOLDER_ID"] = str(lease["holder_id"])
            child_env["CUTEAFD_RTX_POWER_LOCK_WATTS"] = str(lease["target_watts"])
            child_env["CUTEAFD_RTX_POWER_LOCK_DIR"] = str(cfg.state_dir)
            proc = subprocess.Popen(
                list(command),
                env=child_env,
                start_new_session=True,
            )
            child_ref[0] = proc
            if received_signal[0] is not None and proc.poll() is None:
                _signal_child_group(proc, received_signal[0])

            while True:
                if received_signal[0] is not None:
                    deadline = time.monotonic() + grace
                    while proc.poll() is None and time.monotonic() < deadline:
                        try:
                            proc.wait(timeout=min(0.2, max(0.01, deadline - time.monotonic())))
                        except subprocess.TimeoutExpired:
                            pass
                    if proc.poll() is None:
                        _signal_child_group(proc, signal.SIGKILL)
                        proc.wait()
                    child_rc = 128 + received_signal[0]
                    break
                try:
                    child_rc = proc.wait(timeout=0.2)
                    if received_signal[0] is not None:
                        child_rc = 128 + received_signal[0]
                    break
                except subprocess.TimeoutExpired:
                    continue
    finally:
        # Ignore termination signals briefly while releasing so restore cannot be cut in half.
        for sig in handled_signals:
            signal.signal(sig, signal.SIG_IGN)
        try:
            release_res = release(
                lease["holder_id"], config=cfg, reason=reason, if_present=True
            )
            if not quiet:
                _print_human_release(release_res, stream=sys.stderr)
        except BaseException as exc:
            release_error = exc
            print(f"rtx-power-lock: release failed: {exc}", file=sys.stderr)
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)

    if release_error is not None:
        return child_rc if child_rc != 0 else 76
    return child_rc


def _format_live_gpus(live_status: Mapping[str, Any] | None) -> str:
    if not isinstance(live_status, Mapping):
        return ""
    gpus = live_status.get("gpus")
    if not isinstance(gpus, Mapping) or not gpus:
        return ""
    parts = []
    for idx in sorted(gpus, key=lambda k: int(k)):
        g = gpus[idx]
        parts.append(f"gpu{idx}:max={g['max_w']:g}W,limit={g['limit_w']:g}W")
    return " ".join(parts)


def _print_human_acquire(res: Mapping[str, Any], *, stream: Any = sys.stdout) -> None:
    out = str(res.get("powerd_output") or "").strip()
    if out:
        print(out, file=stream)
    live = _format_live_gpus(res.get("live_status"))
    suffix = f" ({live})" if live else ""
    print(
        f"rtx-power-lock: action={res['action']} holder_id={res['holder_id']} "
        f"refcount={res['refcount']} watts={res['target_watts']} "
        f"gpus={','.join(map(str, res['gpus']))} wrote={res['wrote']}{suffix}",
        file=stream,
    )


def _print_human_release(res: Mapping[str, Any], *, stream: Any = sys.stdout) -> None:
    out = str(res.get("powerd_output") or "").strip()
    if out:
        print(out, file=stream)
    live = _format_live_gpus(res.get("live_status"))
    suffix = f" ({live})" if live else ""
    print(
        f"rtx-power-lock: action={res['action']} holder_id={res['holder_id']} "
        f"refcount={res['refcount']} restored={res['restored']} wrote={res['wrote']}{suffix}",
        file=stream,
    )


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--state-dir", type=Path, help="shared power-lock state directory")
    parser.add_argument("--config", dest="config_path", help="gpu-powerd config.toml path")
    parser.add_argument("--gpu-powerd-bin", help="gpu-powerd binary path")
    parser.add_argument("--sudo-bin", help="sudo/agent-sudo path (empty string disables sudo)")
    parser.add_argument("--no-sudo", action="store_true", help="invoke gpu-powerd directly without sudo")
    parser.add_argument("--peerswarm-db", type=Path, help="PeerSwarm SQLite DB path for ticket checks")
    parser.add_argument("--reload-timeout", type=float, help="seconds to wait for gpu-powerd reload")
    parser.add_argument("--poll-interval", type=float, help="seconds between status polls")
    parser.add_argument("--set-timeout", type=float, help="seconds to wait for gpu-powerd set")


def _add_acquire_args(parser: argparse.ArgumentParser, *, allow_pid: bool) -> None:
    parser.add_argument("--holder-id", help="explicit unique holder id (auto-generated if omitted)")
    if allow_pid:
        parser.add_argument(
            "--pid",
            type=int,
            help="live owner PID to bind lease to (default: parent PID; pass --pid $$ from bash)",
        )
        parser.add_argument(
            "--holder-id-file",
            type=Path,
            help="write acquired holder_id to this file atomically",
        )
    parser.add_argument("--ticket", type=int, help="PeerSwarm resource_tickets.seq to bind")
    parser.add_argument(
        "--no-ticket",
        action="store_true",
        help="do not auto-bind PEERSWARM_RESOURCE_TICKET / PEERSWARM_LEASE_TICKET",
    )
    parser.add_argument("--watts", type=int, default=DEFAULT_TARGET_WATTS, help="locked max_w per GPU (default 425)")
    parser.add_argument("--restore-watts", type=int, default=DEFAULT_RESTORE_WATTS, help="floating max_w on restore (default 600)")
    parser.add_argument("--gpus", default="0,1", help="comma-separated GPU indices (default 0,1)")
    parser.add_argument("--reason", default="rtx-timing", help="short reason for audit and agent-sudo context")
    parser.add_argument("--owner", help="owner label (default PEERSWARM_PEER or USER)")
    parser.add_argument(
        "--wait-limit-exact",
        type=float,
        default=0.0,
        help="optional seconds (outside flock) to wait for applied limit_w == watts",
    )


def _config_from_args(args: argparse.Namespace) -> PowerLockConfig:
    return PowerLockConfig.from_env(
        state_dir=args.state_dir,
        config_path=args.config_path,
        gpu_powerd_bin=args.gpu_powerd_bin,
        sudo_bin=args.sudo_bin,
        no_sudo=True if args.no_sudo else None,
        peerswarm_db=args.peerswarm_db,
        reload_timeout_s=args.reload_timeout,
        poll_interval_s=args.poll_interval,
        set_timeout_s=args.set_timeout,
    )


def _normalize_cli_argv(argv: Sequence[str]) -> list[str]:
    """Support both ``rtx_power_lock.py exec ... -- cmd`` and ``--exec ... -- cmd``."""
    args = list(argv)
    if "--" in args:
        sep = args.index("--")
        head, tail = args[:sep], args[sep:]
    else:
        head, tail = args, []
    if "--exec" in head and not any(tok in ("acquire", "release", "reap", "status", "exec") for tok in head):
        head = [tok for tok in head if tok != "--exec"]
        return ["exec", *head, *tail]
    return args


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reference-counted, crash-safe RTX 425 W power lock."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_acq = sub.add_parser("acquire", help="acquire or join the shared RTX power lock")
    _add_common_args(p_acq)
    _add_acquire_args(p_acq, allow_pid=True)
    p_acq.add_argument("--json", action="store_true", help="emit JSON output")

    p_rel = sub.add_parser("release", help="release a holder and restore floating power if last")
    _add_common_args(p_rel)
    p_rel.add_argument("--holder-id", help="holder id returned by acquire")
    p_rel.add_argument("--holder-id-file", type=Path, help="read holder id from this file")
    p_rel.add_argument("--reason", help="optional reason for restore context")
    p_rel.add_argument("--if-present", action="store_true", help="succeed even if holder is absent")
    p_rel.add_argument("--json", action="store_true", help="emit JSON output")

    p_reap = sub.add_parser("reap", help="reap dead holders and restore floating power if none remain")
    _add_common_args(p_reap)
    p_reap.add_argument("--reason", help="optional reason for restore context")
    p_reap.add_argument("--json", action="store_true", help="emit JSON output")

    p_st = sub.add_parser("status", help="inspect shared power lock (reaps dead holders by default)")
    _add_common_args(p_st)
    p_st.add_argument("--no-reap", action="store_true", help="inspect state without reaping or restoring")
    p_st.add_argument("--no-live-check", action="store_true", help="skip live gpu-powerd status query")
    p_st.add_argument("--json", action="store_true", help="emit JSON output")

    p_exec = sub.add_parser("exec", help="run a command while holding the shared RTX power lock")
    _add_common_args(p_exec)
    _add_acquire_args(p_exec, allow_pid=False)
    p_exec.add_argument(
        "--stop-grace",
        type=float,
        default=DEFAULT_STOP_GRACE_S,
        help="seconds to wait for child exit after signal before SIGKILL (default 30)",
    )
    p_exec.add_argument("--quiet", action="store_true", help="suppress status lines on stderr")
    p_exec.add_argument("command", nargs=argparse.REMAINDER, help="-- CMD [ARGS...]")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    norm_argv = _normalize_cli_argv(sys.argv[1:] if argv is None else argv)
    parser = _build_parser()
    args = parser.parse_args(norm_argv)

    try:
        cfg = _config_from_args(args)
        if args.subcommand == "acquire":
            owner_pid = os.getppid() if args.pid is None else args.pid
            res = acquire(
                cfg,
                holder_id=args.holder_id,
                pid=owner_pid,
                ticket_seq=args.ticket,
                bind_env_ticket=not args.no_ticket,
                target_watts=args.watts,
                restore_watts=args.restore_watts,
                gpus=args.gpus,
                reason=args.reason,
                owner=args.owner,
                wait_limit_exact_s=args.wait_limit_exact,
            )
            if args.holder_id_file is not None:
                try:
                    args.holder_id_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp = args.holder_id_file.with_name(
                        f".{args.holder_id_file.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}"
                    )
                    tmp.write_text(f"{res['holder_id']}\n", encoding="utf-8")
                    os.replace(str(tmp), str(args.holder_id_file))
                except BaseException:
                    try:
                        release(
                            res["holder_id"],
                            config=cfg,
                            reason="holder-id-file-write-failed",
                            if_present=True,
                        )
                    except PowerLockError:
                        pass
                    raise
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True))
            else:
                _print_human_acquire(res)
            return 0

        if args.subcommand == "release":
            holder_id = args.holder_id
            if not holder_id and args.holder_id_file is not None:
                holder_id = args.holder_id_file.read_text(encoding="utf-8").strip()
            if not holder_id:
                raise ValueError("release requires --holder-id or --holder-id-file")
            res = release(
                holder_id,
                config=cfg,
                reason=args.reason,
                if_present=args.if_present,
            )
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True))
            else:
                _print_human_release(res)
            return 0

        if args.subcommand == "reap":
            res = reap(cfg, reason=args.reason)
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True))
            else:
                out = str(res.get("powerd_output") or "").strip()
                if out:
                    print(out)
                print(
                    f"rtx-power-lock: action={res['action']} reaped={len(res['reaped'])} "
                    f"refcount={res['refcount']} restored={res['restored']}"
                )
            return 0

        if args.subcommand == "status":
            res = status(
                cfg,
                reap_dead=not args.no_reap,
                include_live=not args.no_live_check,
            )
            if args.json:
                print(json.dumps(res, indent=2, sort_keys=True))
            else:
                live = _format_live_gpus(res.get("live_status"))
                suffix = f" ({live})" if live else ""
                print(
                    f"rtx-power-lock: locked={res['locked']} refcount={res['refcount']} "
                    f"drifted={res['drifted']} restored={res['restored']}{suffix}"
                )
                for h in res["holders"]:
                    print(
                        f"  holder={h['holder_id']} pid={h['pid']} "
                        f"ticket={h.get('peerswarm_ticket_seq')} owner={h.get('owner')} "
                        f"reason={h.get('reason')}"
                    )
            return 0

        if args.subcommand == "exec":
            cmd = list(args.command)
            if cmd and cmd[0] == "--":
                cmd = cmd[1:]
            if not cmd:
                raise ValueError("exec requires a command after --")
            return exec_command(
                cmd,
                config=cfg,
                holder_id=args.holder_id,
                ticket_seq=args.ticket,
                bind_env_ticket=not args.no_ticket,
                target_watts=args.watts,
                restore_watts=args.restore_watts,
                gpus=args.gpus,
                reason=args.reason,
                owner=args.owner,
                wait_limit_exact_s=args.wait_limit_exact,
                stop_grace_s=args.stop_grace,
                quiet=args.quiet,
            )

        raise ValueError(f"unknown subcommand: {args.subcommand}")
    except (ValueError, PowerLockError, OSError) as exc:
        print(f"rtx-power-lock: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
