#!/usr/bin/env python3
"""Reference-counted, crash-safe RTX 425 W power lock for shared one-card timing.

Single authoritative CLI and Python library entry point so concurrent RTX timing
jobs share raptor's global ``gpu-powerd`` Locked 425/425 W mode without an earlier
job restoring Floating 600/600 W mid-measurement (TJ Ask #229, #30771, Ask #341 /
Item #1066).

Invariants:
- Strictly two modes under the 850 W budget: Locked 425/425 W and Floating
  600/600 W on GPUs (0, 1) in ``/etc/gpu-powerd/config.toml``. Only
  ``gpu.0.max_w`` and ``gpu.1.max_w`` are ever written; thermal keys never.
- Every ``gpu-powerd set`` write requires exit 0, exact confirmation line
  ``wrote /etc/gpu-powerd/config.toml``, and live ``gpu-powerd status --json``
  verification. Unknown write outcomes keep ``pending_restore`` persisted.
- Holders bind to ``(pid, pid_start_ticks, boot_id, pid_ns, hostname)`` plus an
  optional PeerSwarm ``resource_tickets.seq`` lease.
- One canonical host state dir (``~/.local/state/cuteafd/rtx-power-lock``)
  persists across reboots and is shared across every checkout and worktree.
"""
from __future__ import annotations

import argparse, contextlib, errno, fcntl, json, math, os, pwd, re, secrets, shutil, signal, socket, sqlite3, stat, subprocess, sys, threading, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

SCHEMA_VERSION = 1
LOCK_WATTS = 425
RESTORE_WATTS = 600
LOCK_GPUS: tuple[int, ...] = (0, 1)
DEFAULT_CONFIG_PATH = Path("/etc/gpu-powerd/config.toml")
SYSTEM_POWERD_PATHS: tuple[Path, ...] = (
    Path("/usr/local/sbin/gpu-powerd"),
    Path("/usr/sbin/gpu-powerd"),
    Path("/usr/local/bin/gpu-powerd"),
    Path("/usr/bin/gpu-powerd"),
)
TEST_STATE_DIR_ENV = "CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR"

DEFAULT_RELOAD_TIMEOUT_S = 15.0
DEFAULT_POLL_INTERVAL_S = 0.25
DEFAULT_SET_TIMEOUT_S = 660.0
DEFAULT_STATUS_TIMEOUT_S = 15.0
DEFAULT_STOP_GRACE_S = 30.0
DEFAULT_RESTORE_BACKOFF_S = 600.0
LIMIT_TOLERANCE_W = 0.5

_ALLOWED_SET_ARGS: dict[int, tuple[str, ...]] = {
    LOCK_WATTS: tuple(f"gpu.{i}.max_w={LOCK_WATTS}" for i in LOCK_GPUS),
    RESTORE_WATTS: tuple(f"gpu.{i}.max_w={RESTORE_WATTS}" for i in LOCK_GPUS),
}
_SAFE_SET_ARG_RE = re.compile(r"^gpu\.(0|1)\.max_w=(425|600)$")
_HOLDER_ID_RE = re.compile(r"^[A-Za-z0-9._:@/-]{1,128}$")
_FORBIDDEN_KEY_TOKENS = (
    "base" + "_w", "fallback" + "_w", "system_budget_w",
    "hard_c", "target_c", "throttle_start_c", "sensor_fail_w",
)


class PowerLockError(RuntimeError): pass
class PowerLockWriteError(PowerLockError): pass
class PowerLockVerifyError(PowerLockError): pass
class PowerLockConflictError(PowerLockError): pass
class PowerLockDriftError(PowerLockError): pass
class PowerLockNotFoundError(PowerLockError): pass
class PowerLockStateError(PowerLockError): pass
class PowerLockUnavailableError(PowerLockError): pass


def _canonical_home() -> Path:
    try:
        return Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
    except (KeyError, OSError):
        return Path.home().resolve()

def default_state_dir(env: Mapping[str, str] | None = None) -> Path:
    """Return the single canonical host state directory (or test-only override)."""
    environ = os.environ if env is None else env
    return Path(override).expanduser() if (override := (environ.get(TEST_STATE_DIR_ENV) or "").strip()) else _canonical_home() / ".local" / "state" / "cuteafd" / "rtx-power-lock"

def default_peerswarm_db(env: Mapping[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    return Path(ps).expanduser() / "work" / "peerswarm.db" if (ps := (environ.get("PEERSWARM_STATE_DIR") or "").strip()) else _canonical_home() / "Developer" / "cuteafd" / "peerswarm.state" / "work" / "peerswarm.db"


def _check_float(value: float, name: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) < 0.0 or (positive and float(value) <= 0.0):
        raise ValueError(f"{name} must be finite and {'> 0' if positive else '>= 0'}, got {value!r}")
    return float(value)


class PowerLockConfig:
    """Immutable binary/path/timeout config (no @dataclass for spec_from_file_location safety)."""

    __slots__ = ("state_dir", "gpu_powerd_bin", "sudo_bin", "no_sudo", "peerswarm_db",
                 "reload_timeout_s", "poll_interval_s", "set_timeout_s", "status_timeout_s")

    def __init__(self, state_dir: Path | str | None = None, *, gpu_powerd_bin: str = "gpu-powerd",
                 sudo_bin: str | None = None, no_sudo: bool = False, peerswarm_db: Path | str | None = None,
                 reload_timeout_s: float = DEFAULT_RELOAD_TIMEOUT_S, poll_interval_s: float = DEFAULT_POLL_INTERVAL_S,
                 set_timeout_s: float = DEFAULT_SET_TIMEOUT_S, status_timeout_s: float = DEFAULT_STATUS_TIMEOUT_S) -> None:
        for k, v in (("state_dir", Path(state_dir).expanduser() if state_dir is not None else default_state_dir()),
                     ("gpu_powerd_bin", str(gpu_powerd_bin)), ("sudo_bin", sudo_bin), ("no_sudo", bool(no_sudo)),
                     ("peerswarm_db", Path(peerswarm_db).expanduser() if peerswarm_db is not None else default_peerswarm_db()),
                     ("reload_timeout_s", _check_float(reload_timeout_s, "reload_timeout_s", positive=False)),
                     ("poll_interval_s", _check_float(poll_interval_s, "poll_interval_s", positive=True)),
                     ("set_timeout_s", _check_float(set_timeout_s, "set_timeout_s", positive=True)),
                     ("status_timeout_s", _check_float(status_timeout_s, "status_timeout_s", positive=True))):
            object.__setattr__(self, k, v)

    def __setattr__(self, name: str, value: Any) -> None: raise AttributeError("PowerLockConfig is immutable")
    def __repr__(self) -> str: return "PowerLockConfig(" + ", ".join(f"{k}={getattr(self, k)!r}" for k in self.__slots__) + ")"


def _utc_now() -> str: return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
def _is_int(val: Any, min_val: int = 1) -> bool: return not isinstance(val, bool) and isinstance(val, int) and val >= min_val


def _validate_holder_id(holder_id: str) -> str:
    text = str(holder_id).strip()
    if not _HOLDER_ID_RE.fullmatch(text):
        raise ValueError(f"invalid holder_id {holder_id!r}")
    return text

def _sanitize_context(text: str, *, max_len: int = 180) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or ""))).strip()
    for token in _FORBIDDEN_KEY_TOKENS:
        cleaned = re.sub(re.escape(token), "forbidden-key", cleaned, flags=re.IGNORECASE)
    return (cleaned[: max_len - 3].rstrip() + "...") if len(cleaned) > max_len else (cleaned or "rtx-timing")

def _assert_safe_powerd_set_args(kv_args: Sequence[str]) -> None:
    if not kv_args:
        raise PowerLockError("refusing empty gpu-powerd set argument list")
    for arg in kv_args:
        if any(tok in arg.lower() for tok in _FORBIDDEN_KEY_TOKENS):
            raise PowerLockError(f"refusing forbidden gpu-powerd key in {arg!r}")
        if not _SAFE_SET_ARG_RE.fullmatch(arg):
            raise PowerLockError(f"refusing non-two-mode gpu-powerd argument {arg!r}")
    if tuple(kv_args) not in _ALLOWED_SET_ARGS.values():
        raise PowerLockError(f"refusing asymmetric gpu-powerd args {list(kv_args)!r}; only 425/425 or 600/600")


def read_boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip() or None
    except OSError:
        return None

def read_pid_ns(pid: int | None = None) -> str:
    target = "self" if pid is None else str(pid)
    try:
        ns = os.readlink(f"/proc/{target}/ns/pid").strip()
    except OSError as exc:
        raise PowerLockStateError(f"cannot read PID namespace /proc/{target}/ns/pid: {exc}") from exc
    if not ns:
        raise PowerLockStateError(f"empty PID namespace /proc/{target}/ns/pid")
    return ns

def read_hostname() -> str:
    if not (name := socket.gethostname().strip()):
        raise PowerLockStateError("cannot determine host name")
    return name

def read_proc_stat(pid: int) -> tuple[str, int, int] | None:
    if not _is_int(pid):
        return None
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    lo, hi = text.find("("), text.rfind(")")
    fields = text[hi + 1 :].strip().split() if 0 <= lo < hi else []
    if len(fields) <= 19:
        return None
    try:
        ppid, start_ticks = int(fields[1]), int(fields[19])
    except ValueError:
        return None
    return (fields[0][:1], ppid, start_ticks) if start_ticks > 0 else None

def is_process_alive(pid: int, expected_start_ticks: int) -> bool:
    stat = read_proc_stat(pid) if (_is_int(pid) and _is_int(expected_start_ticks)) else None
    return stat is not None and stat[0] not in ("Z", "X") and stat[2] == expected_start_ticks

def _resolve_ticket_from_env() -> int | None:
    for key in ("PEERSWARM_RESOURCE_TICKET", "PEERSWARM_LEASE_TICKET"):
        if (raw := (os.environ.get(key) or "").strip()):
            if not re.fullmatch(r"[1-9][0-9]*", raw):
                raise ValueError(f"invalid {key}={raw!r} (expected positive integer)")
            return int(raw)
    return None


def _query_peerswarm_ticket(db_path: Path, ticket_seq: int, *, conservative_on_error: bool) -> tuple[bool, str | None, str | None]:
    """Check ``resource_tickets.seq`` read-only; if conservative, any DB error treats holder as alive."""
    if not db_path.is_file():
        if conservative_on_error:
            return True, None, f"peerswarm_db_missing:{db_path}"
        raise PowerLockStateError(f"PeerSwarm DB missing at {db_path} for ticket #{ticket_seq}")
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.25 if conservative_on_error else 5.0)
        row = conn.execute("SELECT state, pid, pid_start_ticks FROM resource_tickets WHERE seq = ?1", (ticket_seq,)).fetchone()
    except (sqlite3.Error, OSError) as exc:
        if conservative_on_error:
            return True, None, f"peerswarm_db_error:{exc}"
        raise PowerLockStateError(f"PeerSwarm DB query failed for ticket #{ticket_seq}: {exc}") from exc
    finally:
        if conn is not None:
            conn.close()
    if row is None:
        return False, "peerswarm_ticket_missing", None
    state, t_pid, t_ticks = row
    if str(state) != "held":
        return False, f"peerswarm_ticket_state_{state}", None
    if _is_int(t_pid) and _is_int(t_ticks) and not is_process_alive(t_pid, t_ticks):
        return False, "peerswarm_ticket_pid_dead", None
    return True, None, None


def _validate_holder_record(holder: Any, index: int) -> dict[str, Any]:
    if not isinstance(holder, dict):
        raise PowerLockStateError(f"holder[{index}] is not an object")
    hid = holder.get("holder_id")
    if not isinstance(hid, str) or not _HOLDER_ID_RE.fullmatch(hid):
        raise PowerLockStateError(f"holder[{index}] has invalid holder_id: {hid!r}")
    if not _is_int(holder.get("pid"), 2) or not _is_int(holder.get("pid_start_ticks")):
        raise PowerLockStateError(f"holder {hid!r} has malformed pid/pid_start_ticks")
    boot_id = holder.get("boot_id")
    if (boot_id is not None and (not isinstance(boot_id, str) or not boot_id.strip())) or (boot_id is None and read_boot_id() is not None):
        raise PowerLockStateError(f"holder {hid!r} has missing/malformed boot_id")
    for field in ("pid_ns", "hostname"):
        if not isinstance(holder.get(field), str) or not holder[field].strip():
            raise PowerLockStateError(f"holder {hid!r} has missing/invalid {field}")
    ticket, db_path = holder.get("peerswarm_ticket_seq"), holder.get("peerswarm_db_path")
    if ticket is not None and (not _is_int(ticket) or not isinstance(db_path, str) or not db_path.strip()):
        raise PowerLockStateError(f"holder {hid!r} has malformed ticket/db metadata")
    if ticket is None and db_path is not None and (not isinstance(db_path, str) or not db_path.strip()):
        raise PowerLockStateError(f"holder {hid!r} has malformed peerswarm_db_path")
    return dict(holder)


def _inspect_holder_liveness(holder: Mapping[str, Any], boot_id: str | None, pid_ns: str, hostname: str) -> tuple[bool, str | None, str | None]:
    hid = holder["holder_id"]
    if holder["hostname"] != hostname:
        raise PowerLockStateError(f"holder {hid!r} belongs to host {holder['hostname']!r}, not {hostname!r}")
    if holder.get("boot_id") and boot_id and holder["boot_id"] != boot_id:
        return False, "boot_id_changed", None
    if holder["pid_ns"] != pid_ns:
        raise PowerLockStateError(f"holder {hid!r} belongs to PID namespace {holder['pid_ns']!r}, not {pid_ns!r}")
    stat = read_proc_stat(holder["pid"])
    if stat is None:
        return False, "pid_not_found", None
    if stat[0] in ("Z", "X"):
        return False, f"pid_state_{stat[0]}", None
    if stat[2] != holder["pid_start_ticks"]:
        return False, "pid_start_ticks_mismatch", None
    if holder.get("peerswarm_ticket_seq") is not None:
        return _query_peerswarm_ticket(Path(str(holder["peerswarm_db_path"])), holder["peerswarm_ticket_seq"], conservative_on_error=True)
    return True, None, None


@contextlib.contextmanager
def _state_flock(state_dir: Path) -> Iterator[None]:
    if state_dir.is_symlink():
        raise PowerLockStateError(f"power-lock state_dir must not be a symlink: {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    if state_dir.is_symlink():
        raise PowerLockStateError(f"power-lock state_dir must not be a symlink: {state_dir}")
    lock_path = state_dir / "lock"
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o644)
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

def _load_state(state_dir: Path) -> dict[str, Any]:
    state_path = state_dir / "state.json"
    try:
        fd = os.open(str(state_path), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return {"schema_version": SCHEMA_VERSION, "active": None, "pending_restore": None, "last_restore_failure_at": None, "holders": []}
    except OSError as exc:
        raise PowerLockStateError(f"state.json must not be a symlink: {state_path}" if exc.errno == errno.ELOOP else f"unable to open {state_path}: {exc}") from exc
    try:
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            data = json.loads(handle.read())
    except (OSError, json.JSONDecodeError) as exc:
        raise PowerLockStateError(f"corrupt power-lock state JSON at {state_path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("holders"), list):
        raise PowerLockStateError(f"invalid power-lock state schema in {state_path}")
    active, pending = data.get("active"), data.get("pending_restore")
    if active is not None and (not isinstance(active, dict) or ("watts" in active and active["watts"] != LOCK_WATTS) or ("gpus" in active and tuple(active["gpus"]) != LOCK_GPUS)):
        raise PowerLockStateError(f"invalid active block in {state_path}")
    if pending is not None and not isinstance(pending, dict):
        raise PowerLockStateError(f"invalid pending_restore block in {state_path}")
    last_fail_raw = data.get("last_restore_failure_at")
    last_fail: float | None = None
    if last_fail_raw is not None:
        last_fail = _finite_num(last_fail_raw)
        if last_fail is None or last_fail < 0.0:
            raise PowerLockStateError(f"invalid last_restore_failure_at in {state_path}")
    holders, seen = [], set()
    for idx, entry in enumerate(data["holders"]):
        rec = _validate_holder_record(entry, idx)
        if rec["holder_id"] in seen:
            raise PowerLockStateError(f"duplicate holder_id {rec['holder_id']!r} in {state_path}")
        seen.add(rec["holder_id"])
        holders.append(rec)
    return {"schema_version": SCHEMA_VERSION, "active": dict(active) if active is not None else None,
            "pending_restore": dict(pending) if pending is not None else None,
            "last_restore_failure_at": last_fail, "holders": holders}

def _save_state(state_dir: Path, state: Mapping[str, Any]) -> None:
    state_path = state_dir / "state.json"
    if state_path.is_symlink():
        raise PowerLockStateError(f"state.json must not be a symlink: {state_path}")
    tmp = state_dir / f"state.json.tmp.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}"
    fd = os.open(str(tmp), os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o644)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write((json.dumps(state, indent=2, sort_keys=True) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp), str(state_path))
        with contextlib.suppress(OSError):
            dfd = os.open(str(state_dir), os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(str(tmp))
        raise

def _journal_restore(state: dict[str, Any], cfg: PowerLockConfig, reason: str, *, clear_active: bool = True) -> None:
    state["pending_restore"] = {"reason": reason, "recorded_at_utc": _utc_now()}
    if clear_active:
        state["active"] = None
    _save_state(cfg.state_dir, state)


def _is_executable(path: str | Path) -> bool:
    p = str(path)
    return os.path.isfile(p) and os.access(p, os.X_OK)


def _resolve_powerd_bin(
    gpu_powerd_bin: str = "gpu-powerd",
    *,
    search_paths: Sequence[Path | str] | None = None,
) -> str | None:
    """Resolve ``gpu-powerd`` strictly from system paths unless an explicit path was given.

    Never searches ``$PATH`` for the bare ``"gpu-powerd"`` name so user-modifiable
    locations (e.g. ``/home/linuxbrew/.linuxbrew/bin/gpu-powerd``) cannot shadow the
    root-owned system binary (``/usr/local/sbin/gpu-powerd``).
    """
    if os.sep in gpu_powerd_bin or (os.altsep and os.altsep in gpu_powerd_bin):
        return gpu_powerd_bin if _is_executable(gpu_powerd_bin) else None
    if gpu_powerd_bin == "gpu-powerd":
        for cand in (SYSTEM_POWERD_PATHS if search_paths is None else search_paths):
            if _is_executable(cand):
                return str(cand)
    return None


def _check_root_owned_path(path: Path, *, expect_dir: bool) -> str | None:
    """Verify ``path`` is root-owned (uid 0), not group/world-writable, and of expected type."""
    try:
        st = os.stat(str(path))
    except OSError as exc:
        return f"{path} cannot be stat'd ({exc})"
    perm = stat.S_IMODE(st.st_mode)
    if expect_dir:
        if not stat.S_ISDIR(st.st_mode):
            return f"{path} is not a directory (uid={st.st_uid}, mode=0o{perm:04o})"
    else:
        if not stat.S_ISREG(st.st_mode):
            return f"{path} is not a regular file (uid={st.st_uid}, mode=0o{perm:04o})"
        if (perm & 0o111) == 0:
            return f"{path} is not executable (uid={st.st_uid}, mode=0o{perm:04o})"
    if st.st_uid != 0:
        return f"{path} is owned by uid={st.st_uid} (expected uid=0/root, mode=0o{perm:04o})"
    if (perm & 0o022) != 0:
        return f"{path} is group/world-writable (uid={st.st_uid}, mode=0o{perm:04o}; require mode & 0o022 == 0)"
    return None


def _validate_privileged_powerd_bin(powerd_bin: str) -> str:
    """Fail closed before real sudo/agent-sudo unless binary + every parent dir up to / are root-owned and safe."""
    if not str(powerd_bin).strip():
        raise PowerLockError("refusing privileged gpu-powerd set: binary path is empty")
    real = os.path.realpath(str(powerd_bin))
    real_path = Path(real)
    if not real_path.is_absolute():
        raise PowerLockError(
            f"refusing privileged gpu-powerd set: resolved path {real!r} is not absolute"
        )
    violation = _check_root_owned_path(real_path, expect_dir=False)
    role = "binary"
    if violation is None:
        for parent in real_path.parents:
            if (violation := _check_root_owned_path(parent, expect_dir=True)) is not None:
                role = "parent directory"
                break
    if violation is not None:
        via = f" (resolved from {powerd_bin!r})" if real != powerd_bin else ""
        raise PowerLockError(
            f"refusing privileged gpu-powerd set: {role} {violation}{via}; "
            "privileged execution requires a root-owned, non-group/world-writable regular executable "
            "and parent directory chain up to / (expected /usr/local/sbin/gpu-powerd)"
        )
    return real


def _resolve_sudo_exec(sudo_path: str) -> str | None:
    if os.sep in sudo_path or (os.altsep and os.altsep in sudo_path):
        return sudo_path if _is_executable(Path(sudo_path)) else None
    return shutil.which(sudo_path)


def _default_sudo_path() -> str:
    if os.geteuid() == 0:
        return ""
    return shutil.which("agent-sudo") or shutil.which("sudo") or ""


def _is_privileged_sudo(canonical_sudo: str) -> bool:
    """Return True when ``canonical_sudo`` (already realpath-resolved) is a root-owned sudo/agent-sudo.

    - Any root-owned setuid binary (e.g. ``/usr/local/bin/agent-sudo``, ``/usr/bin/sudo``)
      always returns True regardless of parent directory permissions.
    - Any other root-owned, non-writable executable binary whose ancestors up to ``/`` are
      root-owned and non-writable also returns True (covers non-setuid daemon/cap-backed sudo).
    - Non-root unit-test mocks (or non-setuid mocks under writable ``/tmp`` / test dirs) return False.
    """
    try:
        st = os.stat(canonical_sudo)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode) or st.st_uid != 0:
        return False
    if (st.st_mode & stat.S_ISUID) != 0:
        return True
    real_path = Path(canonical_sudo)
    return (
        _check_root_owned_path(real_path, expect_dir=False) is None
        and all(_check_root_owned_path(parent, expect_dir=True) is None for parent in real_path.parents)
    )


def _build_set_command(cfg: PowerLockConfig, *, watts: int, agent_context: str) -> list[str]:
    if watts not in _ALLOWED_SET_ARGS:
        raise PowerLockError(f"refusing disallowed target wattage {watts} W (only 425 or 600)")
    kv_args = list(_ALLOWED_SET_ARGS[watts])
    _assert_safe_powerd_set_args(kv_args)
    powerd_bin = _resolve_powerd_bin(cfg.gpu_powerd_bin)
    if powerd_bin is None:
        if cfg.gpu_powerd_bin == "gpu-powerd":
            raise PowerLockUnavailableError(
                "system gpu-powerd binary not found in "
                f"{', '.join(str(p) for p in SYSTEM_POWERD_PATHS)} "
                "(expected /usr/local/sbin/gpu-powerd; $PATH is not searched)"
            )
        raise PowerLockUnavailableError(f"gpu-powerd binary not found: {cfg.gpu_powerd_bin!r}")
    base_cmd = [powerd_bin, "set", *kv_args]
    if cfg.no_sudo or (cfg.sudo_bin is not None and cfg.sudo_bin.strip().lower() in ("", "none")):
        return base_cmd
    sudo_path = cfg.sudo_bin if cfg.sudo_bin is not None else _default_sudo_path()
    if not sudo_path:
        if os.geteuid() == 0:
            return base_cmd
        raise PowerLockWriteError("neither agent-sudo nor sudo found on PATH")
    resolved_sudo = _resolve_sudo_exec(sudo_path)
    if not resolved_sudo:
        raise PowerLockWriteError(f"sudo wrapper not found or not executable: {sudo_path!r}")
    canonical_sudo = os.path.realpath(resolved_sudo)
    if _is_privileged_sudo(canonical_sudo):
        powerd_bin = _validate_privileged_powerd_bin(powerd_bin)
        base_cmd = [powerd_bin, "set", *kv_args]
    is_agent_sudo = Path(sudo_path).name == "agent-sudo" or Path(canonical_sudo).name == "agent-sudo"
    return [canonical_sudo, "--agent-context", _sanitize_context(agent_context), *base_cmd] if is_agent_sudo else [canonical_sudo, *base_cmd]

def _run_powerd_set(
    cfg: PowerLockConfig,
    *,
    watts: int,
    agent_context: str,
    cmd: list[str] | None = None,
) -> tuple[int, str, bool]:
    argv = _build_set_command(cfg, watts=watts, agent_context=agent_context) if cmd is None else list(cmd)
    try:
        proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=cfg.set_timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PowerLockWriteError(f"failed to invoke gpu-powerd set ({argv!r}): {exc}") from exc
    output = proc.stdout or ""
    return proc.returncode, output, any(line.strip() == f"wrote {DEFAULT_CONFIG_PATH}" for line in output.splitlines())


def _finite_num(val: Any) -> float | None:
    return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)) else None

def read_powerd_status(config: PowerLockConfig | None = None, *, resolved_bin: str | None = None) -> dict[str, Any]:
    """Query live ``gpu-powerd status --json`` read-only and parse GPUs (0, 1)."""
    cfg = PowerLockConfig() if config is None else config
    powerd_bin = resolved_bin if resolved_bin is not None else _resolve_powerd_bin(cfg.gpu_powerd_bin)
    if powerd_bin is None:
        if cfg.gpu_powerd_bin == "gpu-powerd":
            raise PowerLockVerifyError(
                f"failed to run {cfg.gpu_powerd_bin} status --json: binary not found in system paths "
                f"({', '.join(str(p) for p in SYSTEM_POWERD_PATHS)})"
            )
        raise PowerLockVerifyError(f"failed to run {cfg.gpu_powerd_bin} status --json: binary not found")
    cmd = [powerd_bin, "status", "--json"]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=cfg.status_timeout_s, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise PowerLockVerifyError(f"failed to run {' '.join(cmd)}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[-400:]
        raise PowerLockVerifyError(f"{' '.join(cmd)} exited {proc.returncode}" + (f": {detail}" if detail else ""))
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise PowerLockVerifyError(f"invalid JSON from {' '.join(cmd)}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("gpus"), list):
        raise PowerLockVerifyError(f"unexpected JSON payload from {' '.join(cmd)}")
    by_idx: dict[int, dict[str, Any]] = {}
    for item in data["gpus"]:
        if not isinstance(item, dict) or not isinstance(item.get("index"), int):
            continue
        idx, max_w, limit_w = item["index"], _finite_num(item.get("max_w")), _finite_num(item.get("limit_w"))
        if max_w is None or limit_w is None:
            raise PowerLockVerifyError(f"gpu-powerd status GPU {idx} invalid max_w/limit_w")
        r_lim = _finite_num((item.get("reading") or {}).get("limit_w")) if isinstance(item.get("reading"), dict) else None
        plan = item.get("plan") if isinstance(item.get("plan"), dict) else {}
        by_idx[idx] = {"index": idx, "max_w": max_w, "limit_w": limit_w, "reading_limit_w": r_lim, "bound": plan.get("bound"), "reason": plan.get("reason")}
    if (missing := [i for i in LOCK_GPUS if i not in by_idx]):
        raise PowerLockVerifyError(f"gpu-powerd status missing GPU(s) {missing}; reported {sorted(by_idx)}")
    return {"running": data.get("running") is True, "config_error": data.get("config_error"), "budget_w": data.get("budget_w"), "gpus": {i: by_idx[i] for i in LOCK_GPUS}}

def _check_status_match(snap: Mapping[str, Any], *, expected_max_w: int, require_limit_le: bool = False) -> str | None:
    if not snap.get("running"):
        return "gpu-powerd daemon is not running"
    if snap.get("config_error") not in (None, ""):
        return f"gpu-powerd config_error: {snap['config_error']}"
    for idx in LOCK_GPUS:
        entry = (snap.get("gpus") or {}).get(idx)
        if entry is None:
            return f"GPU {idx} missing from gpu-powerd status"
        max_w, limit_w = float(entry["max_w"]), float(entry["limit_w"])
        if abs(max_w - float(expected_max_w)) > 1e-6:
            return f"GPU {idx} max_w={max_w:g} W (expected {expected_max_w} W)"
        if require_limit_le and limit_w > float(expected_max_w) + LIMIT_TOLERANCE_W:
            return f"GPU {idx} limit_w={limit_w:g} W exceeds cap {expected_max_w} W"
        if require_limit_le and (r_lim := entry.get("reading_limit_w")) is not None and float(r_lim) > float(expected_max_w) + LIMIT_TOLERANCE_W:
            return f"GPU {idx} reading limit_w={float(r_lim):g} W exceeds cap {expected_max_w} W"
    return None

def _non_floating(snap: Mapping[str, Any]) -> bool:
    return any(abs(float(snap["gpus"][i]["max_w"]) - float(RESTORE_WATTS)) > 1e-6 for i in LOCK_GPUS)

def _wait_powerd_status(cfg: PowerLockConfig, *, expected_max_w: int, require_limit_le: bool) -> dict[str, Any]:
    deadline, last_reason = time.monotonic() + max(0.0, cfg.reload_timeout_s), "no status sample"
    while True:
        try:
            snap = read_powerd_status(cfg)
        except PowerLockVerifyError as exc:
            last_reason = str(exc)
        else:
            if snap.get("config_error") not in (None, ""):
                raise PowerLockVerifyError(f"gpu-powerd reported config_error: {snap['config_error']}")
            if (mismatch := _check_status_match(snap, expected_max_w=expected_max_w, require_limit_le=require_limit_le)) is None:
                return snap
            last_reason = mismatch
        if (now := time.monotonic()) >= deadline:
            raise PowerLockVerifyError(f"gpu-powerd status did not reach max_w={expected_max_w} W within {cfg.reload_timeout_s:g}s: {last_reason}")
        time.sleep(min(cfg.poll_interval_s, max(0.0, deadline - now)))

def _restore_floating_locked(state: dict[str, Any], cfg: PowerLockConfig, *, reason: str) -> tuple[str, dict[str, Any]]:
    ctx = f"Restore RTX floating max_w={RESTORE_WATTS} on GPUs 0,1 (refcount 0) after {_sanitize_context(reason, max_len=80)}; 850 W budget unchanged"
    try:
        rc, output, wrote = _run_powerd_set(cfg, watts=RESTORE_WATTS, agent_context=ctx)
        if rc != 0 or not wrote:
            raise PowerLockWriteError(f"failed to restore floating max_w={RESTORE_WATTS} W (rc={rc}, wrote_confirmed={wrote}, expected='wrote {DEFAULT_CONFIG_PATH}'): {output.strip()[-400:]}")
        verified = _wait_powerd_status(cfg, expected_max_w=RESTORE_WATTS, require_limit_le=False)
    except PowerLockError:
        state["last_restore_failure_at"] = time.time()
        _save_state(cfg.state_dir, state)
        raise
    state["pending_restore"], state["active"], state["last_restore_failure_at"] = None, None, None
    _save_state(cfg.state_dir, state)
    return output, verified


def _reap_locked(
    state: dict[str, Any],
    cfg: PowerLockConfig,
    *,
    restore_reason: str | None = None,
    observe_untracked: bool = False,
    respect_backoff: bool = False,
    backoff_s: float = DEFAULT_RESTORE_BACKOFF_S,
) -> dict[str, Any]:
    boot_id, pid_ns, hostname = read_boot_id(), read_pid_ns(), read_hostname()
    live_holders, reaped, warnings = [], [], []
    for h in state["holders"]:
        alive, cause, warn = _inspect_holder_liveness(h, boot_id, pid_ns, hostname)
        if warn:
            warnings.append(f"{h['holder_id']}: {warn}")
        (live_holders if alive else reaped).append(
            h if alive else {"holder_id": h["holder_id"], "pid": h["pid"], "pid_start_ticks": h["pid_start_ticks"],
                             "peerswarm_ticket_seq": h.get("peerswarm_ticket_seq"), "reason": h.get("reason"), "reap_cause": cause}
        )

    def _res(*, restored: bool = False, untracked_lock: bool = False, backoff_remaining_s: float | None = None,
             out: str = "", live: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"reaped": reaped, "restored": restored, "untracked_lock": untracked_lock,
                "backoff_remaining_s": backoff_remaining_s, "restore_output": out, "live_status": live, "warnings": warnings}

    if reaped:
        state["holders"] = live_holders
        if live_holders:
            _save_state(cfg.state_dir, state)
            return _res()
        _journal_restore(state, cfg, restore_reason or "reaped dead power-lock holders")
    if not state["holders"] and state["active"] is not None and state["pending_restore"] is None:
        _journal_restore(state, cfg, restore_reason or "recovered orphaned active lock")
    if not state["holders"] and state["pending_restore"] is not None:
        if respect_backoff and backoff_s > 0.0 and (last_fail := state.get("last_restore_failure_at")) is not None:
            elapsed = time.time() - float(last_fail)
            if 0.0 <= elapsed < backoff_s:
                return _res(backoff_remaining_s=backoff_s - elapsed)
        out, verified = _restore_floating_locked(state, cfg, reason=restore_reason or str(state["pending_restore"].get("reason") or "pending restore"))
        return _res(restored=True, out=out, live=verified)
    if not state["holders"] and observe_untracked:
        live = read_powerd_status(cfg)
        if _non_floating(live):
            # Zero state evidence: never disturb untracked external 425 W locks mid-run.
            return _res(untracked_lock=True, live=live)
        if (mismatch := _check_status_match(live, expected_max_w=RESTORE_WATTS)):
            raise PowerLockVerifyError(mismatch)
        return _res(live=live)
    return _res()


def _try_rollback(state: dict[str, Any], cfg: PowerLockConfig, *, reason: str) -> str:
    try:
        _restore_floating_locked(state, cfg, reason=f"rollback failed lock ({reason})")
        return "; rolled back to floating"
    except PowerLockError as exc:
        return f"; rollback failed: {exc}"


def acquire(
    config: PowerLockConfig | None = None, *, holder_id: str | None = None, pid: int | None = None,
    ticket_seq: int | None = None, bind_env_ticket: bool = True, reason: str = "rtx-timing", owner: str | None = None,
) -> dict[str, Any]:
    """Acquire or join the shared Locked 425/425 W RTX power lock."""
    cfg = PowerLockConfig() if config is None else config
    r_pid = os.getpid() if pid is None else pid
    if not _is_int(r_pid, 2):
        raise ValueError(f"holder pid must be an integer > 1, got {r_pid!r}")
    proc_stat = read_proc_stat(r_pid)
    if proc_stat is None or proc_stat[0] in ("Z", "X"):
        raise PowerLockError(f"holder pid {r_pid} is not a live non-zombie process")
    self_ns, target_ns = read_pid_ns(), read_pid_ns(r_pid)
    if target_ns != self_ns:
        raise PowerLockStateError(f"refusing to bind pid {r_pid} across PID namespaces ({target_ns} != {self_ns})")
    r_hid = f"rtxlock-{r_pid}-{secrets.token_hex(4)}" if holder_id is None else _validate_holder_id(holder_id)

    r_ticket = _resolve_ticket_from_env() if (ticket_seq is None and bind_env_ticket) else ticket_seq
    db_str: str | None = None
    if r_ticket is not None:
        if not _is_int(r_ticket):
            raise ValueError(f"ticket_seq must be a positive integer, got {r_ticket!r}")
        alive_t, t_reason, _ = _query_peerswarm_ticket(cfg.peerswarm_db, r_ticket, conservative_on_error=False)
        if not alive_t:
            raise PowerLockError(f"PeerSwarm ticket #{r_ticket} is not held ({t_reason})")
        db_str = str(cfg.peerswarm_db.resolve())

    clean_reason = _sanitize_context(reason, max_len=120)
    new_holder = {
        "holder_id": r_hid, "pid": r_pid, "pid_start_ticks": proc_stat[2], "boot_id": read_boot_id(),
        "pid_ns": self_ns, "hostname": read_hostname(), "peerswarm_ticket_seq": r_ticket, "peerswarm_db_path": db_str,
        "reason": clean_reason, "owner": _sanitize_context(owner or os.environ.get("PEERSWARM_PEER") or os.environ.get("USER") or "unknown", max_len=64),
        "acquired_at_utc": _utc_now(),
    }

    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        rr = _reap_locked(state, cfg, observe_untracked=False, respect_backoff=False)
        if any(h["holder_id"] == r_hid for h in state["holders"]):
            raise PowerLockConflictError(f"power-lock holder_id {r_hid!r} is already active")

        if not state["holders"]:
            ctx = f"Lock RTX max_w={LOCK_WATTS} on GPUs 0,1 (refcount 0->1) for {clean_reason}; floating {RESTORE_WATTS} W restored on last exit"
            # Validate command and privileged binary ownership BEFORE journaling pending_restore
            # so pre-flight refusals (missing binary, non-root/writable --gpu-powerd-bin) leave state clean,
            # and reuse the exact pre-built argv so post-journal resolution changes cannot fail before spawn.
            set_cmd = _build_set_command(cfg, watts=LOCK_WATTS, agent_context=ctx)
            # 0 -> 1: journal pending_restore BEFORE gpu-powerd set and KEEP it on ANY unknown
            # outcome (BaseException, timeout, missing 'wrote', or non-zero exit).
            _journal_restore(state, cfg, clean_reason, clear_active=False)
            try:
                rc, output, wrote_ok = _run_powerd_set(cfg, watts=LOCK_WATTS, agent_context=ctx, cmd=set_cmd)
            except BaseException:
                raise
            if not wrote_ok:
                raise PowerLockWriteError(f"gpu-powerd set did not confirm write for max_w={LOCK_WATTS} W (rc={rc}, expected='wrote {DEFAULT_CONFIG_PATH}'): {output.strip()[-400:]}")
            if rc != 0:
                raise PowerLockWriteError(f"gpu-powerd set exited {rc} after writing config{_try_rollback(state, cfg, reason=f'set exited {rc}')}: {output.strip()[-400:]}")
            try:
                live_snap = _wait_powerd_status(cfg, expected_max_w=LOCK_WATTS, require_limit_le=True)
            except PowerLockError as exc:
                raise PowerLockVerifyError(f"{exc}{_try_rollback(state, cfg, reason='status verify failed')}") from exc
            active_meta = {"watts": LOCK_WATTS, "gpus": list(LOCK_GPUS), "locked_at_utc": _utc_now(),
                           "writer_holder_id": r_hid, "writer_pid": r_pid, "wrote_line": f"wrote {DEFAULT_CONFIG_PATH}"}
            state["active"], state["pending_restore"], state["last_restore_failure_at"], state["holders"] = active_meta, None, None, [new_holder]
            _save_state(cfg.state_dir, state)
            action, wrote = "locked", True
        else:
            active_meta = state.get("active")
            if not isinstance(active_meta, dict):
                raise PowerLockStateError("active lock metadata missing while live holders exist")
            try:
                live_snap = read_powerd_status(cfg)
            except PowerLockVerifyError as exc:
                raise PowerLockDriftError(f"cannot verify live gpu-powerd status before joining: {exc}") from exc
            if (mismatch := _check_status_match(live_snap, expected_max_w=LOCK_WATTS, require_limit_le=True)):
                raise PowerLockDriftError(f"live gpu-powerd drifted away from active {LOCK_WATTS} W lock: {mismatch}")
            state["holders"].append(new_holder)
            _save_state(cfg.state_dir, state)
            action, wrote, output = "joined", False, ""

        return {"action": action, "holder_id": r_hid, "pid": r_pid, "pid_start_ticks": proc_stat[2],
                "peerswarm_ticket_seq": r_ticket, "refcount": len(state["holders"]), "wrote": wrote, "watts": LOCK_WATTS,
                "gpus": list(LOCK_GPUS), "active": active_meta, "powerd_output": output, "live_status": live_snap,
                "reaped": rr["reaped"], "reap_restored": rr["restored"], "warnings": rr["warnings"]}


def release(holder_id: str, config: PowerLockConfig | None = None, *, reason: str | None = None, if_present: bool = False) -> dict[str, Any]:
    """Release ``holder_id``; removes caller FIRST, restores floating 600 W on 1->0."""
    cfg, norm_id = PowerLockConfig() if config is None else config, _validate_holder_id(holder_id)

    def _rel_res(action: str, state: Mapping[str, Any], *, restored: bool, untracked_lock: bool = False,
                 out: str = "", live: dict[str, Any] | None = None, reaped: list | None = None, warnings: list | None = None) -> dict[str, Any]:
        return {"action": action, "holder_id": norm_id, "refcount": len(state["holders"]), "restored": restored,
                "untracked_lock": untracked_lock, "wrote": restored, "powerd_output": out, "live_status": live,
                "reaped": list(reaped or ()), "remaining_holders": [h["holder_id"] for h in state["holders"]],
                "warnings": list(warnings or ())}

    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        idx = next((i for i, h in enumerate(state["holders"]) if h["holder_id"] == norm_id), None)
        if idx is not None:
            # Remove caller FIRST and persist atomically before inspecting other holders or restoring.
            removed = state["holders"].pop(idx)
            restore_reason = reason or str(removed.get("reason") or "rtx-timing")
            if state["holders"]:
                _save_state(cfg.state_dir, state)
                rr = _reap_locked(state, cfg, restore_reason=restore_reason, observe_untracked=False, respect_backoff=False)
                return _rel_res("restored" if rr["restored"] else "kept", state, restored=rr["restored"], out=rr["restore_output"], live=rr["live_status"], reaped=rr["reaped"], warnings=rr["warnings"])
            _journal_restore(state, cfg, restore_reason)
            out, verified = _restore_floating_locked(state, cfg, reason=restore_reason)
            return _rel_res("restored", state, restored=True, out=out, live=verified)

        rr = _reap_locked(state, cfg, restore_reason=reason or f"release absent holder {norm_id}", observe_untracked=True, respect_backoff=False)
        if if_present:
            if rr["restored"]:
                action = "restored"
            elif rr["untracked_lock"]:
                action = "untracked_lock_observed"
            else:
                action = "already_absent"
            return _rel_res(action, state, restored=rr["restored"], untracked_lock=rr["untracked_lock"], out=rr["restore_output"], live=rr["live_status"], reaped=rr["reaped"], warnings=rr["warnings"])
        if rr["restored"]:
            note = " (restored tracked lock to 600 W)"
        elif rr["untracked_lock"]:
            note = " (untracked non-floating max_w observed; left untouched)"
        else:
            note = ""
        raise PowerLockNotFoundError(f"power-lock holder {norm_id!r} is not active{note}")


def reap(
    config: PowerLockConfig | None = None,
    *,
    reason: str | None = None,
    force: bool = False,
    restore_backoff_s: float = DEFAULT_RESTORE_BACKOFF_S,
) -> dict[str, Any]:
    """Reap dead holders and restore floating 600 W ONLY when owned state proves a tracked lock."""
    cfg = PowerLockConfig() if config is None else config
    backoff = _check_float(restore_backoff_s, "restore_backoff_s", positive=False)
    with _state_flock(cfg.state_dir):
        state = _load_state(cfg.state_dir)
        rr = _reap_locked(state, cfg, restore_reason=reason, observe_untracked=True, respect_backoff=not force, backoff_s=backoff)
        if rr["restored"]:
            action = "restored"
        elif rr["backoff_remaining_s"] is not None:
            action = "restore_backoff"
        elif rr["untracked_lock"]:
            action = "untracked_lock_observed"
        elif rr["reaped"]:
            action = "reaped"
        else:
            action = "noop"
        return {"action": action, "refcount": len(state["holders"]), "restored": rr["restored"],
                "untracked_lock": rr["untracked_lock"], "wrote": rr["restored"], "reaped": rr["reaped"],
                "live_holders": list(state["holders"]), "active": state["active"],
                "pending_restore": state["pending_restore"],
                "last_restore_failure_at": state.get("last_restore_failure_at"),
                "restore_backoff_remaining_s": rr["backoff_remaining_s"],
                "powerd_output": rr["restore_output"], "live_status": rr["live_status"], "warnings": rr["warnings"]}


def status(config: PowerLockConfig | None = None, *, reap_dead: bool = True, include_live: bool = True) -> dict[str, Any]:
    """Inspect shared power lock (reaps tracked dead holders by default; flags untracked locks)."""
    cfg = PowerLockConfig() if config is None else config
    empty_rr = {"reaped": [], "restored": False, "untracked_lock": False, "backoff_remaining_s": None, "restore_output": "", "live_status": None, "warnings": []}
    if not reap_dead and not cfg.state_dir.exists():
        state, rr = {"schema_version": SCHEMA_VERSION, "active": None, "pending_restore": None, "last_restore_failure_at": None, "holders": []}, empty_rr
    else:
        with _state_flock(cfg.state_dir):
            state = _load_state(cfg.state_dir)
            rr = _reap_locked(state, cfg, observe_untracked=False, respect_backoff=False) if reap_dead else empty_rr

    live_status, live_error, drifted, untracked_lock = rr["live_status"], None, False, False
    if include_live:
        if live_status is None:
            try:
                live_status = read_powerd_status(cfg)
            except PowerLockVerifyError as exc:
                live_error = str(exc)
        if state["holders"]:
            if live_status is None:
                drifted = True
            elif (mismatch := _check_status_match(live_status, expected_max_w=LOCK_WATTS, require_limit_le=True)):
                drifted, live_error = True, mismatch
        elif live_status is not None:
            untracked_lock = _non_floating(live_status)
            live_error = _check_status_match(live_status, expected_max_w=RESTORE_WATTS)

    healthy = not drifted and not untracked_lock and live_error is None and state["pending_restore"] is None and (bool(state["holders"]) or state["active"] is None)
    return {"state_dir": str(cfg.state_dir), "locked": bool(state["holders"]), "refcount": len(state["holders"]),
            "active": state["active"], "pending_restore": state["pending_restore"],
            "last_restore_failure_at": state.get("last_restore_failure_at"), "holders": list(state["holders"]),
            "reaped": rr["reaped"], "restored": rr["restored"], "live_status": live_status, "live_error": live_error,
            "drifted": drifted, "untracked_lock": untracked_lock, "healthy": healthy, "warnings": list(rr["warnings"])}


def ensure_floating(
    config: PowerLockConfig | None = None,
    *,
    allow_unavailable: bool = True,
    config_path: Path | str | None = None,
    search_paths: Sequence[Path | str] | None = None,
) -> dict[str, Any]:
    """Fail closed before a floating-mode run if live ``max_w != 600`` W (read-only)."""
    cfg = PowerLockConfig() if config is None else config
    cfg_path = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    resolved_bin = _resolve_powerd_bin(cfg.gpu_powerd_bin, search_paths=search_paths)
    if resolved_bin is None:
        if cfg_path.exists() or cfg_path.is_symlink():
            loc = (
                f"in system paths ({', '.join(str(p) for p in SYSTEM_POWERD_PATHS)})"
                if cfg.gpu_powerd_bin == "gpu-powerd"
                else "at that explicit path"
            )
            raise PowerLockUnavailableError(
                f"refusing floating-mode run: {cfg_path} exists on this host but gpu-powerd binary "
                f"({cfg.gpu_powerd_bin!r}) was not found {loc}"
            )
        if allow_unavailable:
            return {"available": False, "floating": True, "live_status": None}
        raise PowerLockUnavailableError(
            f"refusing floating-mode run: gpu-powerd binary ({cfg.gpu_powerd_bin!r}) was not found"
        )
    if cfg.state_dir.exists():
        with _state_flock(cfg.state_dir):
            state = _load_state(cfg.state_dir)
    else:
        state = {"holders": [], "active": None, "pending_restore": None}

    live = read_powerd_status(cfg, resolved_bin=resolved_bin)
    if not live["running"] or live.get("config_error") not in (None, ""):
        raise PowerLockVerifyError(f"refusing floating-mode run: {_check_status_match(live, expected_max_w=RESTORE_WATTS)}")
    if not _non_floating(live):
        return {"available": True, "floating": True, "live_status": live}

    boot_id, pid_ns, hostname = read_boot_id(), read_pid_ns(), read_hostname()
    live_ids = [h["holder_id"] for h in state["holders"] if _inspect_holder_liveness(h, boot_id, pid_ns, hostname)[0]]
    detail = _format_live_gpus(live)
    if live_ids:
        raise PowerLockDriftError(f"refusing floating-mode run: live gpu-powerd is not floating 600 W ({detail}) while {len(live_ids)} power-lock holder(s) ({', '.join(live_ids)}) are active")
    if state.get("pending_restore") is not None or state.get("active") is not None or bool(state.get("holders")):
        raise PowerLockDriftError(f"refusing floating-mode run: live gpu-powerd is not floating 600 W ({detail}) with 0 live power-lock holders; run 'scripts/hw/rtx_power_lock.py reap' to restore 600 W")
    raise PowerLockDriftError(f"refusing floating-mode run: live gpu-powerd is not floating 600 W ({detail}) with 0 power-lock holders (untracked external lock); wait for the external job to finish or restore floating 600 W at a job boundary")


@contextlib.contextmanager
def hold(
    config: PowerLockConfig | None = None, *, holder_id: str | None = None, ticket_seq: int | None = None,
    bind_env_ticket: bool = True, reason: str = "rtx-timing", owner: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Context manager holding the shared 425/425 W power lock for this process."""
    cfg = PowerLockConfig() if config is None else config
    lease = acquire(cfg, holder_id=holder_id, pid=os.getpid(), ticket_seq=ticket_seq, bind_env_ticket=bind_env_ticket, reason=reason, owner=owner)
    primary_exc: BaseException | None = None
    try:
        yield lease
    except BaseException as exc:
        primary_exc = exc
        raise
    finally:
        sigs = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
        prev = {s: signal.signal(s, signal.SIG_IGN) for s in sigs} if threading.current_thread() is threading.main_thread() else {}
        try:
            release(lease["holder_id"], config=cfg, reason=reason, if_present=True)
        except BaseException as rel_exc:
            if primary_exc is not None:
                print(f"rtx-power-lock: release failed while unwinding {type(primary_exc).__name__}: {rel_exc}", file=sys.stderr)
            else:
                raise
        finally:
            for sig, handler in prev.items():
                signal.signal(sig, handler)


def exec_command(
    command: Sequence[str], config: PowerLockConfig | None = None, *, holder_id: str | None = None,
    ticket_seq: int | None = None, bind_env_ticket: bool = True, reason: str = "rtx-timing",
    owner: str | None = None, stop_grace_s: float = DEFAULT_STOP_GRACE_S, quiet: bool = False,
) -> int:
    """Run ``command`` under the shared 425/425 W lock with signal-safe teardown."""
    if not command:
        raise ValueError("exec requires a command after --")
    grace, cfg = _check_float(stop_grace_s, "stop_grace_s", positive=False), PowerLockConfig() if config is None else config
    lease = acquire(cfg, holder_id=holder_id, pid=os.getpid(), ticket_seq=ticket_seq, bind_env_ticket=bind_env_ticket, reason=reason, owner=owner)
    if not quiet:
        _print_human("acquire", lease, stream=sys.stderr)

    got_sig: list[int | None] = [None]
    child_ref: list[subprocess.Popen[Any] | None] = [None]
    handled = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    prev_handlers: dict[int, Any] = {}

    def _sig_child(proc: subprocess.Popen[Any], signum: int) -> None:
        with contextlib.suppress(ProcessLookupError):
            try:
                os.killpg(proc.pid, signum)
            except PermissionError:
                proc.send_signal(signum)

    def _on_sig(signum: int, _frame: Any) -> None:
        got_sig[0] = got_sig[0] or signum
        if child_ref[0] is not None and child_ref[0].poll() is None:
            _sig_child(child_ref[0], signum)

    child_rc, release_err = 0, None
    try:
        prev_handlers = {s: signal.signal(s, _on_sig) for s in handled}
        if got_sig[0] is not None:
            child_rc = 128 + got_sig[0]
        else:
            env = {**os.environ, "CUTEAFD_RTX_POWER_LOCK_HOLDER_ID": str(lease["holder_id"]), "CUTEAFD_RTX_POWER_LOCK_WATTS": str(LOCK_WATTS)}
            proc = child_ref[0] = subprocess.Popen(list(command), env=env, start_new_session=True)
            if got_sig[0] is not None and proc.poll() is None:
                _sig_child(proc, got_sig[0])
            while proc.poll() is None and got_sig[0] is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.2)
            if proc.poll() is None and got_sig[0] is not None:
                try:
                    proc.wait(timeout=grace)
                except subprocess.TimeoutExpired:
                    _sig_child(proc, signal.SIGKILL)
                    proc.wait()
            child_rc = (128 + got_sig[0]) if got_sig[0] is not None else int(proc.returncode or 0)
    finally:
        for sig in handled:
            signal.signal(sig, signal.SIG_IGN)
        try:
            rel_res = release(lease["holder_id"], config=cfg, reason=reason, if_present=True)
            if not quiet:
                _print_human("release", rel_res, stream=sys.stderr)
        except BaseException as exc:
            release_err = exc
            print(f"rtx-power-lock: release failed: {exc}", file=sys.stderr)
        finally:
            for sig, handler in prev_handlers.items():
                signal.signal(sig, handler)
    return (child_rc if child_rc != 0 else 76) if release_err is not None else child_rc


def _validate_main_checkout_script(script: Path, *, _test_root: Path | str | None = None) -> Path:
    resolved = script.expanduser().resolve()
    main_hint = _canonical_home() / "Developer" / "cuteafd" / "scripts" / "hw" / "rtx_power_lock.py"
    if not resolved.is_file():
        raise PowerLockError(f"reap timer script does not exist: {resolved}")
    check_parts = resolved.parts
    if _test_root is not None:
        root_resolved = Path(_test_root).expanduser().resolve()
        try:
            check_parts = resolved.relative_to(root_resolved).parts
        except ValueError:
            pass
    if "peerswarm.state" in check_parts:
        raise PowerLockError(
            f"refusing to install reap timer from peerswarm.state path ({resolved}); "
            f"run install-reap-timer from the main checkout (e.g., {main_hint})"
        )
    if len(resolved.parents) < 3 or resolved.parent.name != "hw" or resolved.parents[1].name != "scripts":
        raise PowerLockError(
            f"refusing to install reap timer from non-checkout script path ({resolved}); "
            f"run install-reap-timer from the main checkout (e.g., {main_hint})"
        )
    repo_root = resolved.parents[2]
    git_entry = repo_root / ".git"
    if not os.path.lexists(git_entry):
        raise PowerLockError(
            f"refusing to install reap timer outside a git checkout ({resolved}; missing {git_entry}); "
            f"run install-reap-timer from the main checkout (e.g., {main_hint})"
        )
    if git_entry.is_symlink() or not git_entry.is_dir():
        raise PowerLockError(
            f"refusing to install reap timer from linked git worktree ({resolved}; {git_entry} is not a .git directory); "
            f"run install-reap-timer from the main checkout (e.g., {main_hint})"
        )
    return resolved


def install_reap_timer(
    *,
    unit_dir: Path | str | None = None,
    script_path: Path | str | None = None,
    enable: bool = False,
    _test_root: Path | str | None = None,
) -> dict[str, Any]:
    """Install systemd user reap service + timer files pinned to the main checkout (runs systemctl only if enable=True)."""
    tpl_dir = Path(__file__).resolve().parent / "systemd"
    svc, tmr = "cuteafd-rtx-power-lock-reap.service", "cuteafd-rtx-power-lock-reap.timer"
    dest = Path(unit_dir).expanduser() if unit_dir is not None else _canonical_home() / ".config" / "systemd" / "user"
    raw_script = Path(script_path) if script_path is not None else Path(__file__)
    script = _validate_main_checkout_script(raw_script, _test_root=_test_root)
    rendered = re.sub(r"^ExecStart=.*$", f"ExecStart=/usr/bin/env python3 {script} reap", (tpl_dir / svc).read_text(encoding="utf-8"), count=1, flags=re.MULTILINE)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / svc).write_text(rendered, encoding="utf-8")
    (dest / tmr).write_text((tpl_dir / tmr).read_text(encoding="utf-8"), encoding="utf-8")
    if enable:
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", "--now", tmr], check=True)
    return {"unit_dir": str(dest), "service_path": str(dest / svc), "timer_path": str(dest / tmr), "script_path": str(script),
            "enabled": enable, "activate_command": f"systemctl --user daemon-reload && systemctl --user enable --now {tmr}"}


def _format_live_gpus(live: Mapping[str, Any] | None) -> str:
    gpus = live.get("gpus") if isinstance(live, Mapping) else None
    return " ".join(f"gpu{i}:max={gpus[i]['max_w']:g}W,limit={gpus[i]['limit_w']:g}W" for i in sorted(gpus, key=int)) if isinstance(gpus, Mapping) and gpus else ""

def _print_human(kind: str, res: Mapping[str, Any], *, stream: Any = sys.stdout) -> None:
    if (out := str(res.get("powerd_output") or "").strip()):
        print(out, file=stream)
    suffix = f" ({live})" if (live := _format_live_gpus(res.get("live_status"))) else ""
    untracked_txt = " untracked_lock=True" if res.get("untracked_lock") else ""
    backoff_txt = f" backoff_remaining_s={float(res['restore_backoff_remaining_s']):.1f}" if res.get("restore_backoff_remaining_s") is not None else ""
    lines = {
        "acquire": f"rtx-power-lock: action={res.get('action')} holder_id={res.get('holder_id')} refcount={res.get('refcount')} watts={res.get('watts')} gpus=0,1 wrote={res.get('wrote')}{suffix}",
        "release": f"rtx-power-lock: action={res.get('action')} holder_id={res.get('holder_id')} refcount={res.get('refcount')} restored={res.get('restored')} wrote={res.get('wrote')}{untracked_txt}{suffix}",
        "reap": f"rtx-power-lock: action={res.get('action')} reaped={len(res.get('reaped') or ())} refcount={res.get('refcount')} restored={res.get('restored')}{untracked_txt}{backoff_txt}{suffix}",
        "status": f"rtx-power-lock: locked={res.get('locked')} refcount={res.get('refcount')} healthy={res.get('healthy')} drifted={res.get('drifted')} untracked_lock={res.get('untracked_lock')} restored={res.get('restored')}{suffix}",
        "install-reap-timer": f"installed {res.get('service_path')} and {res.get('timer_path')}" + ("" if res.get("enabled") else f"\nactivate with: {res.get('activate_command')}"),
    }
    if kind in lines:
        print(lines[kind], file=stream)
    if kind == "status":
        for h in res["holders"]:
            print(f"  holder={h['holder_id']} pid={h['pid']} ticket={h.get('peerswarm_ticket_seq')} owner={h.get('owner')} reason={h.get('reason')}", file=stream)


def _build_parser() -> argparse.ArgumentParser:
    def _group(*specs: tuple[str, dict[str, Any]]) -> argparse.ArgumentParser:
        p = argparse.ArgumentParser(add_help=False)
        for flag, kw in specs:
            p.add_argument(flag, **kw)
        return p

    common = _group(("--state-dir", {"type": Path}), ("--gpu-powerd-bin", {"default": "gpu-powerd"}), ("--sudo-bin", {}),
                    ("--no-sudo", {"action": "store_true"}), ("--peerswarm-db", {"type": Path}),
                    ("--reload-timeout", {"type": float, "default": DEFAULT_RELOAD_TIMEOUT_S}),
                    ("--poll-interval", {"type": float, "default": DEFAULT_POLL_INTERVAL_S}),
                    ("--set-timeout", {"type": float, "default": DEFAULT_SET_TIMEOUT_S}))
    acq_opts = _group(("--holder-id", {}), ("--ticket", {"type": int}), ("--no-ticket", {"action": "store_true"}),
                      ("--reason", {"default": "rtx-timing"}), ("--owner", {}))
    json_opt = _group(("--json", {"action": "store_true"}))

    parser = argparse.ArgumentParser(description="Reference-counted, crash-safe RTX 425 W power lock.")
    sub = parser.add_subparsers(dest="subcommand", required=True)
    for name, parents, help_txt, opts in (
        ("acquire", [common, acq_opts, json_opt], "acquire or join 425/425 W lock", (("--pid", {"type": int, "required": True, "help": "live owner PID (required)"}), ("--holder-id-file", {"type": Path}))),
        ("release", [common, json_opt], "release holder and restore 600/600 W if last", (("--holder-id", {}), ("--holder-id-file", {"type": Path}), ("--reason", {}), ("--if-present", {"action": "store_true"}))),
        ("reap", [common, json_opt], "reap dead holders and restore tracked 600/600 W locks", (("--reason", {}), ("--force", {"action": "store_true", "help": "ignore restore failure backoff and retry immediately"}))),
        ("status", [common, json_opt], "inspect shared power lock", (("--no-reap", {"action": "store_true"}), ("--no-live-check", {"action": "store_true"}))),
        ("exec", [common, acq_opts], "run command while holding 425/425 W lock", (("--stop-grace", {"type": float, "default": DEFAULT_STOP_GRACE_S}), ("--quiet", {"action": "store_true"}), ("command", {"nargs": argparse.REMAINDER, "help": "-- CMD [ARGS...]"}))),
        ("install-reap-timer", [json_opt], "install systemd user reap service & timer", (("--unit-dir", {"type": Path}), ("--script-path", {"type": Path}), ("--enable", {"action": "store_true"}))),
    ):
        sp = sub.add_parser(name, parents=parents, help=help_txt)
        for flag, kw in opts:
            sp.add_argument(flag, **kw)
    return parser


def _write_holder_id_file(path: Path, holder_id: str, cfg: PowerLockConfig) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.{secrets.token_hex(4)}")
        tmp.write_text(f"{holder_id}\n", encoding="utf-8")
        os.replace(str(tmp), str(path))
    except BaseException:
        with contextlib.suppress(PowerLockError):
            release(holder_id, config=cfg, reason="holder-id-file-write-failed", if_present=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else list(argv))
    try:
        if args.subcommand == "install-reap-timer":
            res = install_reap_timer(unit_dir=args.unit_dir, script_path=args.script_path, enable=args.enable)
        else:
            cfg = PowerLockConfig(
                state_dir=args.state_dir, gpu_powerd_bin=args.gpu_powerd_bin, sudo_bin=args.sudo_bin, no_sudo=bool(args.no_sudo),
                peerswarm_db=args.peerswarm_db, reload_timeout_s=args.reload_timeout, poll_interval_s=args.poll_interval, set_timeout_s=args.set_timeout,
            )
            if args.subcommand == "exec":
                cmd = list(args.command[1:] if args.command[:1] == ["--"] else args.command)
                if not cmd:
                    raise ValueError("exec requires a command after --")
                return exec_command(cmd, config=cfg, holder_id=args.holder_id, ticket_seq=args.ticket, bind_env_ticket=not args.no_ticket,
                                    reason=args.reason, owner=args.owner, stop_grace_s=args.stop_grace, quiet=args.quiet)
            if args.subcommand == "acquire":
                res = acquire(cfg, holder_id=args.holder_id, pid=args.pid, ticket_seq=args.ticket, bind_env_ticket=not args.no_ticket, reason=args.reason, owner=args.owner)
                if args.holder_id_file is not None:
                    _write_holder_id_file(args.holder_id_file, res["holder_id"], cfg)
            elif args.subcommand == "release":
                if not (hid := args.holder_id or (args.holder_id_file.read_text(encoding="utf-8").strip() if args.holder_id_file else "")):
                    raise ValueError("release requires --holder-id or --holder-id-file")
                res = release(hid, config=cfg, reason=args.reason, if_present=args.if_present)
            elif args.subcommand == "reap":
                res = reap(cfg, reason=args.reason, force=bool(args.force))
            elif args.subcommand == "status":
                res = status(cfg, reap_dead=not args.no_reap, include_live=not args.no_live_check)
            else:
                raise ValueError(f"unknown subcommand: {args.subcommand}")
        print(json.dumps(res, indent=2, sort_keys=True)) if args.json else _print_human(args.subcommand, res)
        return 0
    except (ValueError, PowerLockError, OSError) as exc:
        print(f"rtx-power-lock: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
