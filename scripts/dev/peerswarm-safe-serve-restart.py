#!/usr/bin/env python3
"""Sealed, pidfd-guarded safe restart & recovery tool for `peerswarm serve`.

Design invariants:
- Uses Linux `os.pidfd_open(pid)` + `signal.pidfd_send_signal(pidfd, sig)` after
  verifying `(pid, starttime_ticks, argv, cwd, exe_sha256)` (including `(deleted)`
  symlink targets after atomic inode replacement). Kernel `pidfd` guarantees no
  signal can ever be delivered to a reused PID.
- Spawns an independent detached guard process (`start_new_session=True`) inheriting
  the open `pidfd` BEFORE `SIGSTOP`. The script refuses to send `SIGSTOP` unless
  the guard confirms readiness over a pipe. If the script crashes, is `SIGKILL`ed,
  its entire process group is killed, or the monotonic freeze deadline expires,
  the guard unconditionally sends `SIGCONT` via `pidfd_send_signal` (ignoring
  `ESRCH` if already exited) and NEVER starts a server.
- All slow checks (SHA-256 hashing, single-process environment parity, `ocr` binary
  verification, tmux `remain-on-exit`, pre-freeze DB baseline) run BEFORE `SIGSTOP`.
- Inside the freeze window, ONLY fast bounded checks run (`starttime_ticks` re-check,
  `sqlite3 -readonly` running-OCR query with tight timeout, `/proc` full descendant
  scan reporting only `(pid, comm)` without private argv, monotonic deadline check).
- Bounded retries occur ONLY on pre-freeze "busy" results before any signal is sent.
  Any failed check, uncertain state, or frozen attempt stops immediately with zero
  automatic retry.
- Supports both `--mode restart` (running server) and `--mode recover-stopped`
  (already-exited server or rollback recovery without double-start).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import select
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# Hard safety caps
DEFAULT_FREEZE_LIMIT_MS = 500.0
DEFAULT_DB_QUERY_TIMEOUT_MS = 150.0
SAFE_META_KEYS = (
    "version",
    "ocr_enabled",
    "ocr_worker_heartbeat_at",
    "ocr_cooldown_until_google",
    "ocr_cooldown_until_anthropic",
    "ocr_cooldown_until_openai",
)
TMUX_INJECTED_ENV_NAMES = frozenset(
    {"COLORTERM", "TERM_PROGRAM", "TERM_PROGRAM_VERSION", "TMUX", "TMUX_PANE"}
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_proc_stat_fields(pid: int) -> tuple[str, str, int, int]:
    """Return (comm, state, ppid, starttime_ticks) from /proc/<pid>/stat."""
    raw = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    lp = raw.find("(")
    rp = raw.rfind(")")
    if lp < 0 or rp <= lp:
        raise ValueError(f"malformed /proc/{pid}/stat")
    comm = raw[lp + 1 : rp]
    rest = raw[rp + 2 :].split()
    state = rest[0]
    ppid = int(rest[1])
    starttime_ticks = int(rest[19])
    return comm, state, ppid, starttime_ticks


def all_threads_stopped(pid: int) -> tuple[bool, int, dict[str, int]]:
    """Verify EVERY thread in /proc/<pid>/task/*/stat is in kernel state 'T' (stopped)."""
    task_dir = Path(f"/proc/{pid}/task")
    states: dict[str, int] = {}
    total = 0
    for entry in os.listdir(task_dir):
        if not entry.isdigit():
            continue
        raw = (task_dir / entry / "stat").read_text(encoding="utf-8", errors="replace")
        rp = raw.rfind(")")
        if rp < 0:
            raise ValueError(f"malformed task stat for {pid}/{entry}")
        st = raw[rp + 2 :].split()[0]
        states[st] = states.get(st, 0) + 1
        total += 1
    return (total > 0 and set(states.keys()) == {"T"}), total, states


def read_proc_identity(pid: int, include_hash: bool = True) -> dict[str, Any]:
    comm, state, ppid, starttime_ticks = read_proc_stat_fields(pid)
    raw_cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
    argv = [a.decode("utf-8", "replace") for a in raw_cmd if a]
    cwd = os.readlink(f"/proc/{pid}/cwd")
    exe_link = os.readlink(f"/proc/{pid}/exe")
    out: dict[str, Any] = {
        "pid": pid,
        "comm": comm,
        "state": state,
        "ppid": ppid,
        "starttime_ticks": starttime_ticks,
        "argv": argv,
        "cwd": cwd,
        "exe_link": exe_link,
    }
    if include_hash:
        out["exe_sha256"] = sha256_file(Path(f"/proc/{pid}/exe"))
    return out


def open_verified_pidfd(
    pid: int,
    expected_starttime: int,
    expected_argv: list[str],
    expected_cwd: str,
    expected_exe_sha256: str,
) -> tuple[int, dict[str, Any]]:
    """Open Linux pidfd and verify full identity AFTER opening (closing pre-open reuse race)."""
    pidfd = os.pidfd_open(pid, 0)
    try:
        ident = read_proc_identity(pid, include_hash=True)
        if ident["starttime_ticks"] != expected_starttime:
            raise RuntimeError(
                f"starttime_ticks mismatch: got {ident['starttime_ticks']} expected {expected_starttime}"
            )
        if ident["argv"] != expected_argv:
            raise RuntimeError(f"argv mismatch: got {ident['argv']!r} expected {expected_argv!r}")
        if ident["cwd"] != expected_cwd:
            raise RuntimeError(f"cwd mismatch: got {ident['cwd']!r} expected {expected_cwd!r}")
        if ident["exe_sha256"] != expected_exe_sha256:
            raise RuntimeError(
                f"exe_sha256 mismatch: got {ident['exe_sha256']} expected {expected_exe_sha256}"
            )
        # Re-read starttime after hashing to confirm PID did not recycle before pidfd_open completed
        _, _, _, st2 = read_proc_stat_fields(pid)
        if st2 != expected_starttime:
            raise RuntimeError("starttime_ticks changed during verification")
        return pidfd, ident
    except Exception:
        os.close(pidfd)
        raise


def scan_descendants_and_ocr_safe(
    root_pid: int, ocr_bin_realpath: str | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Single fast /proc scan finding ALL descendants of root_pid AND any `ocr` processes.

    Never reads or returns private command-line arguments.
    """
    children_map: dict[int, list[int]] = {}
    comms: dict[int, str] = {}
    ocr_procs: list[dict[str, Any]] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        p = int(name)
        try:
            comm, state, ppid, st = read_proc_stat_fields(p)
        except Exception:
            continue
        children_map.setdefault(ppid, []).append(p)
        comms[p] = comm
        exe_match = False
        if ocr_bin_realpath and p != root_pid:
            try:
                if os.path.realpath(f"/proc/{p}/exe") == ocr_bin_realpath:
                    exe_match = True
            except Exception:
                pass
        if (exe_match or comm == "ocr") and p != root_pid:
            ocr_procs.append({"pid": p, "comm": comm, "state": state, "ppid": ppid, "starttime_ticks": st})

    found: list[dict[str, Any]] = []
    stack = list(children_map.get(root_pid, []))
    seen: set[int] = set()
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        found.append({"pid": c, "comm": comms.get(c, "")})
        stack.extend(children_map.get(c, []))
    found.sort(key=lambda x: x["pid"])
    ocr_procs.sort(key=lambda x: x["pid"])
    return found, ocr_procs


def list_ocr_processes_safe(ocr_bin_realpath: str | None) -> list[dict[str, Any]]:
    """Find any running `ocr` worker processes by comm/exe realpath without reading private argv."""
    found: list[dict[str, Any]] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        p = int(name)
        try:
            comm, state, ppid, st = read_proc_stat_fields(p)
            exe_match = False
            if ocr_bin_realpath:
                try:
                    exe_real = os.path.realpath(f"/proc/{p}/exe")
                    if exe_real == ocr_bin_realpath:
                        exe_match = True
                except Exception:
                    pass
            if exe_match or comm == "ocr":
                found.append({"pid": p, "comm": comm, "state": state, "ppid": ppid, "starttime_ticks": st})
        except Exception:
            continue
    found.sort(key=lambda x: x["pid"])
    return found


def run_ro_sqlite(db_path: Path, sql: str, timeout_secs: float) -> tuple[bool, str, str]:
    """Execute a read-only sqlite3 query with a strict timeout."""
    try:
        res = subprocess.run(
            ["sqlite3", "-readonly", "-separator", "|", str(db_path), sql],
            capture_output=True,
            text=True,
            timeout=max(0.02, timeout_secs),
        )
    except subprocess.TimeoutExpired:
        return False, "", f"sqlite3 -readonly timed out after {timeout_secs:.3f}s"
    except Exception as e:
        return False, "", f"sqlite3 -readonly error: {e}"
    if res.returncode != 0:
        return False, res.stdout.strip(), res.stderr.strip() or f"exit={res.returncode}"
    return True, res.stdout.strip(), ""


def query_running_ocr_count(db_path: Path, timeout_secs: float) -> tuple[bool, int, str]:
    sql = (
        "SELECT COUNT(*) FROM reviews "
        "WHERE review_engine='ocr' AND ocr_status='running' AND status IN ('pending','in_progress');"
    )
    ok, out, err = run_ro_sqlite(db_path, sql, timeout_secs)
    if not ok:
        return False, -1, err
    lines = [l for l in out.splitlines() if l.strip()]
    if len(lines) != 1:
        return False, -1, f"unexpected row count: {lines!r}"
    try:
        return True, int(lines[0]), ""
    except ValueError as e:
        return False, -1, f"invalid count {lines[0]!r}: {e}"


def query_open_reviews_and_settings(db_path: Path, timeout_secs: float = 1.0) -> dict[str, Any]:
    keys_sql = ",".join(f"'{k}'" for k in SAFE_META_KEYS)
    ok_v, ver_out, ver_err = run_ro_sqlite(
        db_path,
        "SELECT COUNT(*), COALESCE(MIN(value), '') FROM schema_meta WHERE key='version';",
        timeout_secs,
    )
    if not ok_v:
        raise RuntimeError(f"failed reading schema_meta version: {ver_err}")
    if ver_out != "1|23":
        raise RuntimeError(f"expected single schema_meta version row 1|23, got {ver_out!r}")

    ok_m, meta_out, meta_err = run_ro_sqlite(
        db_path,
        f"SELECT key, value FROM schema_meta WHERE key IN ({keys_sql}) ORDER BY key;",
        timeout_secs,
    )
    if not ok_m:
        raise RuntimeError(f"failed reading non-secret schema_meta: {meta_err}")
    meta: dict[str, str] = {}
    for line in meta_out.splitlines():
        if "|" in line:
            k, v = line.split("|", 1)
            meta[k] = v

    ok_r, rev_out, rev_err = run_ro_sqlite(
        db_path,
        "SELECT id, round, author_peer, reviewer_peer, review_engine, status, COALESCE(ocr_status,'') "
        "FROM reviews WHERE status IN ('pending','in_progress') ORDER BY id;",
        timeout_secs,
    )
    if not ok_r:
        raise RuntimeError(f"failed reading open reviews: {rev_err}")
    open_reviews: list[dict[str, Any]] = []
    for line in rev_out.splitlines():
        parts = line.split("|")
        if len(parts) == 7:
            open_reviews.append(
                {
                    "id": int(parts[0]),
                    "round": int(parts[1]),
                    "author_peer": parts[2],
                    "reviewer_peer": parts[3],
                    "review_engine": parts[4],
                    "status": parts[5],
                    "ocr_status": parts[6],
                }
            )
    return {"schema_version": "23", "safe_meta": meta, "open_reviews": open_reviews}


def read_proc_env_dict(pid: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in Path(f"/proc/{pid}/environ").read_bytes().split(b"\x00"):
        if b"=" in item:
            k, v = item.split(b"=", 1)
            out[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
    return out


def compute_tmux_pane_env(tmux_server_pid: int, tmux_session: str) -> dict[str, str]:
    env = read_proc_env_dict(tmux_server_pid)
    for args in [["tmux", "show-environment", "-g"], ["tmux", "show-environment", "-t", tmux_session]]:
        res = subprocess.run(args, capture_output=True, text=True, check=True, timeout=2.0)
        for line in res.stdout.splitlines():
            if line.startswith("-"):
                env.pop(line[1:], None)
            elif "=" in line:
                k, v = line.split("=", 1)
                env[k] = v
    return env


def compare_env_parity(
    old_env: dict[str, str],
    new_env: dict[str, str],
    ocr_bin_hint: str,
) -> dict[str, Any]:
    """Compare env names + HOME/PATH same-or-different + ocr binary metadata. NEVER prints env values."""
    old_names = set(old_env.keys())
    new_names = set(new_env.keys())
    only_old = sorted(old_names - new_names)
    only_new = sorted(new_names - old_names)
    unexpected_missing_in_new = sorted(set(only_old) - TMUX_INJECTED_ENV_NAMES)

    def resolve_ocr(path_val: str) -> dict[str, Any]:
        p = Path(ocr_bin_hint)
        resolved = str(p) if p.is_absolute() and p.is_file() else shutil.which(ocr_bin_hint, path=path_val)
        if not resolved:
            return {"found": False}
        real = os.path.realpath(resolved)
        st = os.stat(real)
        return {
            "found": True,
            "resolved": resolved,
            "realpath": real,
            "mode": oct(st.st_mode & 0o777),
            "uid": st.st_uid,
            "gid": st.st_gid,
            "size": st.st_size,
            "sha256": sha256_file(Path(real)),
        }

    old_ocr = resolve_ocr(old_env.get("PATH", ""))
    new_ocr = resolve_ocr(new_env.get("PATH", ""))
    same_ocr = (
        old_ocr.get("found") is True
        and new_ocr.get("found") is True
        and old_ocr["realpath"] == new_ocr["realpath"]
        and old_ocr["sha256"] == new_ocr["sha256"]
        and old_ocr["uid"] == new_ocr["uid"]
    )
    return {
        "old_var_count": len(old_names),
        "new_var_count": len(new_names),
        "only_in_old_names": only_old,
        "only_in_new_names": only_new,
        "unexpected_missing_in_new_names": unexpected_missing_in_new,
        "home_comparison": "same" if old_env.get("HOME") == new_env.get("HOME") else "different",
        "path_comparison": "same" if old_env.get("PATH") == new_env.get("PATH") else "different",
        "old_ocr_bin": old_ocr,
        "new_ocr_bin": new_ocr,
        "ocr_bin_identical": same_ocr,
    }


def is_tcp_port_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def probe_http_endpoints(host: str, port: int, timeout: float = 5.0) -> dict[str, Any]:
    """Unauthenticated GET / (expect 200) + GET /api/overview (expect 401; zero tokens)."""
    dl = time.monotonic() + timeout
    root_status = None
    api_status = None
    last_err = ""
    while time.monotonic() < dl:
        try:
            c1 = http.client.HTTPConnection(host, port, timeout=1.0)
            c1.request("GET", "/")
            r1 = c1.getresponse()
            r1.read()
            c1.close()
            root_status = r1.status

            c2 = http.client.HTTPConnection(host, port, timeout=1.0)
            c2.request("GET", "/api/overview")
            r2 = c2.getresponse()
            r2.read()
            c2.close()
            api_status = r2.status
            if root_status == 200 and api_status == 401:
                return {"ok": True, "root_status": root_status, "api_overview_unauth_status": api_status}
        except Exception as e:
            last_err = str(e)
        time.sleep(0.05)
    return {
        "ok": False,
        "root_status": root_status,
        "api_overview_unauth_status": api_status,
        "error": last_err,
    }


def run_detached_guard(args: argparse.Namespace) -> int:
    """Independent detached guard process (`start_new_session=True`).

    Inherits `pidfd`, `ctrl_r`, and `ack_w`. Verifies exact `(guard_pid, guard_starttime)`
    and saves target identity + hard monotonic deadline BEFORE sending READY.
    If parent dies (EOF) or deadline expires before DISARM, unconditionally sends
    SIGCONT to exact `pidfd` (ignoring ESRCH if already exited). NEVER starts a server.
    """
    pidfd = args.guard_pidfd
    ctrl_r = args.guard_ctrl_r
    ack_w = args.guard_ack_w
    status_path = Path(args.guard_status_file)
    freeze_limit_ms = float(args.guard_freeze_limit_ms)

    def write_status(payload: dict[str, Any]) -> None:
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, status_path)

    if args.allow_test_hooks and args.test_guard_fail_before_freeze:
        write_status(
            {
                "guard_pid": os.getpid(),
                "guard_action": "simulated_fail_before_ready",
                "sigcont_sent": False,
            }
        )
        os.close(ack_w)
        return 77

    if args.allow_test_hooks and args.test_guard_slow_start_ms > 0:
        time.sleep(args.test_guard_slow_start_ms / 1000.0)

    # Verify exact target PID + starttime BEFORE sending READY!
    try:
        _, _, _, cur_st = read_proc_stat_fields(args.guard_pid)
    except Exception as e:
        write_status(
            {
                "guard_pid": os.getpid(),
                "guard_action": "refused_target_unreadable",
                "target_pid": args.guard_pid,
                "expected_starttime": args.guard_starttime,
                "error": str(e),
                "sigcont_sent": False,
            }
        )
        os.close(ack_w)
        return 78

    if cur_st != args.guard_starttime:
        write_status(
            {
                "guard_pid": os.getpid(),
                "guard_action": "refused_target_starttime_mismatch",
                "target_pid": args.guard_pid,
                "expected_starttime": args.guard_starttime,
                "observed_starttime": cur_st,
                "sigcont_sent": False,
            }
        )
        os.close(ack_w)
        return 79

    # Save exact target identity & hard resume deadline BEFORE parent is permitted to send SIGSTOP
    ready_mono = time.monotonic()
    deadline_mono = ready_mono + (freeze_limit_ms / 1000.0)
    write_status(
        {
            "guard_pid": os.getpid(),
            "guard_pgid": os.getpgrp(),
            "guard_action": "armed",
            "target_pid": args.guard_pid,
            "target_starttime": args.guard_starttime,
            "freeze_limit_ms": freeze_limit_ms,
            "ready_mono": ready_mono,
            "deadline_mono": deadline_mono,
            "sigcont_sent": False,
        }
    )

    # Acknowledge readiness BEFORE parent is permitted to send SIGSTOP
    os.write(ack_w, b"READY\n")
    os.close(ack_w)

    reason = "deadline_expired"
    disarmed = False
    while True:
        rem = deadline_mono - time.monotonic()
        if rem <= 0:
            reason = "deadline_expired"
            break
        rlist, _, _ = select.select([ctrl_r], [], [], min(rem, 0.02))
        if rlist:
            data = os.read(ctrl_r, 64)
            if not data:
                reason = "parent_eof_crash_or_kill"
                break
            if b"DISARM" in data:
                disarmed = True
                reason = "disarmed_cleanly"
                break

    sigcont_sent = False
    esrch = False
    if not disarmed:
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGCONT)
            sigcont_sent = True
        except ProcessLookupError:
            esrch = True
        except OSError as e:
            if e.errno == 3:  # ESRCH
                esrch = True
            else:
                write_status(
                    {
                        "guard_pid": os.getpid(),
                        "guard_action": "sigcont_error",
                        "error": str(e),
                        "reason": reason,
                    }
                )
                return 2

    write_status(
        {
            "guard_pid": os.getpid(),
            "guard_pgid": os.getpgrp(),
            "guard_action": "completed",
            "target_pid": args.guard_pid,
            "target_starttime": args.guard_starttime,
            "reason": reason,
            "disarmed": disarmed,
            "sigcont_sent": sigcont_sent,
            "target_already_exited_esrch": esrch,
            "ready_mono": ready_mono,
            "deadline_mono": deadline_mono,
            "completed_mono": time.monotonic(),
            "elapsed_ms": round((time.monotonic() - ready_mono) * 1000.0, 2),
        }
    )
    return 0


def spawn_server_once(args: argparse.Namespace) -> dict[str, Any]:
    """Spawn ONE server instance after confirming target port is unoccupied."""
    if is_tcp_port_open(args.bind_host, args.port):
        raise RuntimeError(f"target port {args.bind_host}:{args.port} is already occupied; refusing double-start")

    if args.spawn_mode == "tmux":
        # Verify remain-on-exit on window before respawn-pane (without -k!)
        win_target = args.tmux_pane.rsplit(".", 1)[0]
        opt = subprocess.run(
            ["tmux", "show-window-options", "-t", win_target, "remain-on-exit"],
            capture_output=True,
            text=True,
            check=True,
            timeout=2.0,
        ).stdout.strip()
        if opt != "remain-on-exit on":
            raise RuntimeError(f"expected 'remain-on-exit on' on {win_target}, got {opt!r}")
        cmd_str = " ".join(shlex.quote(x) for x in ([args.new_bin] + args.new_args))
        subprocess.run(
            ["tmux", "respawn-pane", "-t", args.tmux_pane, "-c", args.expected_cwd, cmd_str],
            check=True,
            timeout=5.0,
        )
        # Wait briefly for pane PID to appear
        new_pid = None
        dl = time.monotonic() + 3.0
        while time.monotonic() < dl:
            out = subprocess.run(
                ["tmux", "list-panes", "-t", args.tmux_pane, "-F", "#{pane_pid} #{pane_dead}"],
                capture_output=True,
                text=True,
                check=True,
                timeout=2.0,
            ).stdout.strip()
            parts = out.split()
            if len(parts) == 2 and parts[1] == "0":
                new_pid = int(parts[0])
                break
            time.sleep(0.05)
        if new_pid is None:
            raise RuntimeError("tmux respawn-pane did not yield a live pane PID")
        return {"spawn_mode": "tmux", "new_pid": new_pid}

    # Direct spawn mode (isolated fake tests)
    spawn_env = dict(os.environ)
    if args.direct_spawn_env_json:
        spawn_env = json.loads(Path(args.direct_spawn_env_json).read_text(encoding="utf-8"))
    log_out = open(args.direct_spawn_log, "ab") if args.direct_spawn_log else subprocess.DEVNULL
    try:
        pr = subprocess.Popen(
            [args.new_bin] + args.new_args,
            cwd=args.expected_cwd,
            env=spawn_env,
            stdin=subprocess.DEVNULL,
            stdout=log_out,
            stderr=log_out,
            start_new_session=True,
        )
    finally:
        if log_out is not subprocess.DEVNULL:
            log_out.close()
    return {"spawn_mode": "direct", "new_pid": pr.pid}


def verify_post_start(
    args: argparse.Namespace,
    new_pid: int,
    old_pid: int | None,
    pre_baseline: dict[str, Any],
    old_env_for_parity: dict[str, str] | None,
) -> dict[str, Any]:
    http_res = probe_http_endpoints(args.bind_host, args.port, timeout=args.start_timeout_secs)
    if not http_res["ok"]:
        raise RuntimeError(f"new server HTTP probe failed: {http_res}")
    if old_pid is not None and new_pid == old_pid:
        raise RuntimeError(f"new PID {new_pid} equals old PID {old_pid}")
    new_ident = read_proc_identity(new_pid, include_hash=True)
    if new_ident["exe_sha256"] != args.new_bin_sha256:
        raise RuntimeError(
            f"new server exe_sha256 mismatch: {new_ident['exe_sha256']} != {args.new_bin_sha256}"
        )
    if new_ident["cwd"] != args.expected_cwd:
        raise RuntimeError(f"new server cwd mismatch: {new_ident['cwd']} != {args.expected_cwd}")

    post_baseline = query_open_reviews_and_settings(Path(args.db_path), timeout_secs=2.0)
    # Check ZERO reviews were lost, duplicated, or moved to peer fallback since restart
    pre_by_id = {r["id"]: r for r in pre_baseline["open_reviews"]}
    post_by_id = {r["id"]: r for r in post_baseline["open_reviews"]}
    interrupted: list[dict[str, Any]] = []
    for rid, pre_r in pre_by_id.items():
        if pre_r["review_engine"] == "ocr":
            # Query exact current row for this review ID (even if it completed normally!)
            ok, row_out, err = run_ro_sqlite(
                Path(args.db_path),
                f"SELECT id, review_engine, status, COALESCE(ocr_status,''), COALESCE(ocr_error,'') FROM reviews WHERE id={rid};",
                1.0,
            )
            if not ok or not row_out:
                interrupted.append({"id": rid, "reason": f"missing_or_unreadable: {err}"})
                continue
            p = row_out.split("|", 4)
            cur_engine, cur_status, cur_ocr_status, cur_ocr_err = p[1], p[2], p[3], p[4]
            if cur_ocr_status == "fallback" or "recovered via peer fallback" in cur_ocr_err:
                interrupted.append(
                    {
                        "id": rid,
                        "pre": pre_r,
                        "post_engine": cur_engine,
                        "post_status": cur_status,
                        "post_ocr_status": cur_ocr_status,
                    }
                )

    env_post = None
    if old_env_for_parity is not None:
        new_env = read_proc_env_dict(new_pid)
        env_post = compare_env_parity(old_env_for_parity, new_env, args.ocr_bin)
        if not env_post["ocr_bin_identical"]:
            raise RuntimeError(f"post-start OCR binary parity failed: {env_post}")

    if interrupted:
        raise RuntimeError(f"OCR review(s) interrupted or moved to peer fallback: {interrupted}")

    # Verify non-secret settings did not flip `ocr_enabled`
    if pre_baseline["safe_meta"].get("ocr_enabled") != post_baseline["safe_meta"].get("ocr_enabled"):
        raise RuntimeError(
            f"ocr_enabled changed across restart: {pre_baseline['safe_meta'].get('ocr_enabled')!r} -> "
            f"{post_baseline['safe_meta'].get('ocr_enabled')!r}"
        )

    return {
        "http_probe": http_res,
        "new_identity": new_ident,
        "post_baseline": post_baseline,
        "post_env_parity": env_post,
        "pre_open_review_count": len(pre_by_id),
        "post_open_review_count": len(post_by_id),
        "interrupted_reviews": interrupted,
    }


def write_report(path: str | None, data: dict[str, Any]) -> None:
    txt = json.dumps(data, indent=2) + "\n"
    if path:
        Path(path).write_text(txt, encoding="utf-8")
    print(txt, end="")


def run_restart_mode(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {
        "mode": "restart",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "target_pid": args.pid,
        "freeze_limit_ms": args.freeze_limit_ms,
        "ok": False,
    }
    db_path = Path(args.db_path)
    new_bin_path = Path(args.new_bin)

    # 1. Pre-freeze SLOW checks (before ANY signal!)
    if not new_bin_path.is_file():
        report["error"] = f"new binary missing: {new_bin_path}"
        write_report(args.report_json, report)
        return 10
    actual_new_hash = sha256_file(new_bin_path)
    if actual_new_hash != args.new_bin_sha256:
        report["error"] = f"new binary sha256 mismatch: {actual_new_hash} != {args.new_bin_sha256}"
        write_report(args.report_json, report)
        return 11

    try:
        pidfd, old_ident = open_verified_pidfd(
            args.pid,
            args.expected_starttime,
            args.expected_argv,
            args.expected_cwd,
            args.expected_exe_sha256,
        )
    except Exception as e:
        report["action"] = "abort_identity_mismatch"
        report["sigstop_sent"] = False
        report["error"] = str(e)
        write_report(args.report_json, report)
        return 12

    report["old_identity"] = old_ident
    try:
        # Environment parity check BEFORE freeze (names + HOME/PATH same/diff + ocr bin metadata only)
        old_env = read_proc_env_dict(args.pid)
        if args.spawn_mode == "tmux":
            if not args.tmux_server_pid or not args.tmux_pane:
                raise RuntimeError("--tmux-server-pid and --tmux-pane are required for --spawn-mode tmux")
            sess_name = args.tmux_pane.split(":", 1)[0]
            new_env = compute_tmux_pane_env(args.tmux_server_pid, sess_name)
            # Also verify remain-on-exit on BEFORE freezing
            win_target = args.tmux_pane.rsplit(".", 1)[0]
            opt = subprocess.run(
                ["tmux", "show-window-options", "-t", win_target, "remain-on-exit"],
                capture_output=True,
                text=True,
                check=True,
                timeout=2.0,
            ).stdout.strip()
            if opt != "remain-on-exit on":
                raise RuntimeError(f"remain-on-exit is not on for {win_target}: {opt!r}")
            report["tmux_remain_on_exit"] = opt
        elif args.direct_spawn_env_json:
            new_env = json.loads(Path(args.direct_spawn_env_json).read_text(encoding="utf-8"))
        else:
            new_env = dict(os.environ)

        env_parity = compare_env_parity(old_env, new_env, args.ocr_bin)
        report["pre_env_parity"] = env_parity
        if env_parity["home_comparison"] != "same":
            raise RuntimeError("HOME differs between old server and spawn environment")
        if env_parity["unexpected_missing_in_new_names"]:
            raise RuntimeError(
                f"unexpected env vars missing in spawn environment: {env_parity['unexpected_missing_in_new_names']}"
            )
        if not env_parity["ocr_bin_identical"]:
            raise RuntimeError(f"OCR binary mismatch between old and spawn environments: {env_parity}")

        # 2. Bounded pre-freeze BUSY polling (ONLY retries on clean pre-freeze busy; ZERO signals sent!)
        ocr_real = env_parity["old_ocr_bin"].get("realpath")
        t_wait_start = time.monotonic()
        busy_checks: list[dict[str, Any]] = []
        pre_baseline = None
        for attempt in range(1, args.max_busy_attempts + 1):
            pre_baseline = query_open_reviews_and_settings(db_path, timeout_secs=1.0)
            ok_cnt, run_cnt, cnt_err = query_running_ocr_count(db_path, timeout_secs=1.0)
            if not ok_cnt:
                raise RuntimeError(f"pre-freeze sqlite3 -readonly error: {cnt_err}")
            desc, ocr_procs = scan_descendants_and_ocr_safe(args.pid, ocr_real)
            busy_checks.append(
                {
                    "attempt": attempt,
                    "running_ocr_count": run_cnt,
                    "descendant_count": len(desc),
                    "descendants": desc,
                    "ocr_process_count": len(ocr_procs),
                    "ocr_processes": ocr_procs,
                }
            )
            # Disagreement check: if DB says 0 running OCR reviews but a detached `ocr` process exists
            # (or vice versa), treat as busy/uncertain before freeze.
            if run_cnt == 0 and not desc and not ocr_procs:
                break
            if attempt >= args.max_busy_attempts or (time.monotonic() - t_wait_start) >= args.max_total_wait_secs:
                report["action"] = "abort_pre_freeze_busy"
                report["sigstop_sent"] = False
                report["busy_checks"] = busy_checks
                write_report(args.report_json, report)
                return 20
            time.sleep(args.busy_retry_delay_secs)

        assert pre_baseline is not None
        report["pre_baseline"] = pre_baseline
        report["busy_checks"] = busy_checks

        # 3. Spawn independent detached guard process inheriting `pidfd` BEFORE SIGSTOP!
        ctrl_r, ctrl_w = os.pipe()
        ack_r, ack_w = os.pipe()
        guard_status_file = Path(args.guard_status_file)
        guard_expected_st = (
            args.expected_starttime + 999999
            if (args.allow_test_hooks and args.test_guard_wrong_target)
            else args.expected_starttime
        )
        guard_cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode",
            "_guard",
            "--guard-pid",
            str(args.pid),
            "--guard-starttime",
            str(guard_expected_st),
            "--guard-pidfd",
            str(pidfd),
            "--guard-ctrl-r",
            str(ctrl_r),
            "--guard-ack-w",
            str(ack_w),
            "--guard-status-file",
            str(guard_status_file),
            "--guard-freeze-limit-ms",
            str(args.freeze_limit_ms),
        ]
        if args.allow_test_hooks:
            guard_cmd.append("--allow-test-hooks")
            if args.test_guard_fail_before_freeze:
                guard_cmd.append("--test-guard-fail-before-freeze")
            if args.test_guard_slow_start_ms > 0:
                guard_cmd.extend(["--test-guard-slow-start-ms", str(args.test_guard_slow_start_ms)])

        guard_proc = subprocess.Popen(
            guard_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=(pidfd, ctrl_r, ack_w),
        )
        os.close(ctrl_r)
        os.close(ack_w)

        # Wait for READY ack from detached guard (if it fails or starts late -> ZERO SIGSTOP sent!)
        ready_ok = False
        rlist, _, _ = select.select([ack_r], [], [], args.guard_ready_timeout_secs)
        if rlist:
            ack_data = os.read(ack_r, 32)
            if ack_data.startswith(b"READY"):
                ready_ok = True
        os.close(ack_r)

        if not ready_ok:
            os.close(ctrl_w)
            try:
                guard_proc.terminate()
                guard_proc.wait(timeout=2.0)
            except Exception:
                try:
                    guard_proc.kill()
                    guard_proc.wait(timeout=2.0)
                except Exception:
                    pass
            report["action"] = "abort_guard_failed_before_freeze"
            report["sigstop_sent"] = False
            report["sigkill_sent"] = False
            if guard_status_file.is_file():
                report["guard_status"] = json.loads(guard_status_file.read_text(encoding="utf-8"))
            write_report(args.report_json, report)
            return 21

        # 4. FREEZE WINDOW (STRICT <= freeze_limit_ms; ONLY fast checks; NO auto-retry!)
        t_freeze = time.monotonic()
        deadline = t_freeze + (args.freeze_limit_ms / 1000.0)
        signal.pidfd_send_signal(pidfd, signal.SIGSTOP)
        report["sigstop_sent"] = True

        # Optional isolated test hooks (NEVER enabled in live rollout!)
        if args.allow_test_hooks and args.test_crash_after_sigstop:
            os._exit(99)
        if args.allow_test_hooks and args.test_pgid_kill_after_sigstop:
            os.killpg(os.getpgrp(), signal.SIGKILL)

        def resume_and_abort(action: str, detail: str, rc: int) -> int:
            try:
                signal.pidfd_send_signal(pidfd, signal.SIGCONT)
                sigcont_ok = True
            except ProcessLookupError:
                sigcont_ok = False
            freeze_ms = round((time.monotonic() - t_freeze) * 1000.0, 2)
            try:
                os.write(ctrl_w, b"DISARM\n")
                os.close(ctrl_w)
            except OSError:
                pass
            guard_proc.wait(timeout=2.0)
            report["action"] = action
            report["detail"] = detail
            report["sigcont_sent"] = sigcont_ok
            report["sigkill_sent"] = False
            report["freeze_ms"] = freeze_ms
            if guard_status_file.is_file():
                report["guard_status"] = json.loads(guard_status_file.read_text(encoding="utf-8"))
            write_report(args.report_json, report)
            return rc

        # Wait briefly for EVERY thread in /proc/<pid>/task/*/stat to reach kernel state 'T'
        st_ok = False
        thread_count = 0
        thread_states: dict[str, int] = {}
        while time.monotonic() < min(deadline, t_freeze + 0.12):
            try:
                _, _, _, cur_st = read_proc_stat_fields(args.pid)
                all_t, thread_count, thread_states = all_threads_stopped(args.pid)
            except Exception as e:
                return resume_and_abort("abort_stat_failed_while_frozen", str(e), 22)
            if cur_st != args.expected_starttime:
                return resume_and_abort("abort_starttime_mismatch_while_frozen", f"{cur_st}", 23)
            if all_t:
                st_ok = True
                break
            time.sleep(0.002)
        report["frozen_thread_count"] = thread_count
        report["frozen_thread_states"] = thread_states
        if not st_ok:
            return resume_and_abort(
                "abort_not_all_threads_stopped_in_time",
                f"threads={thread_count} states={thread_states}",
                24,
            )

        if args.allow_test_hooks and args.test_crash_after_threads_stopped:
            os._exit(97)

        if args.allow_test_hooks and args.test_freeze_delay_ms > 0:
            time.sleep(args.test_freeze_delay_ms / 1000.0)

        rem = deadline - time.monotonic()
        if rem <= 0:
            return resume_and_abort("abort_freeze_deadline_exceeded", "pre-db deadline reached", 25)

        # Fast read-only DB running-OCR check with tight timeout bounded by remaining deadline
        db_to = min(args.db_query_timeout_ms / 1000.0, max(0.01, rem - 0.01))
        ok_cnt, run_cnt, cnt_err = query_running_ocr_count(db_path, timeout_secs=db_to)
        if not ok_cnt:
            return resume_and_abort("abort_ro_db_error_while_frozen", cnt_err, 26)
        if run_cnt > 0:
            return resume_and_abort("abort_committed_running_review_while_frozen", f"running={run_cnt}", 27)

        if args.allow_test_hooks and args.test_crash_after_db_check:
            os._exit(96)

        if time.monotonic() >= deadline:
            return resume_and_abort("abort_freeze_deadline_exceeded", "post-db deadline reached", 25)

        # Fast full descendant + detached ocr scan (NO private argv read)
        desc_frozen, ocr_frozen = scan_descendants_and_ocr_safe(args.pid, ocr_real)
        if desc_frozen or ocr_frozen:
            return resume_and_abort(
                "abort_child_or_ocr_process_while_frozen",
                f"descendants={desc_frozen} ocr_procs={ocr_frozen}",
                28,
            )

        # Final monotonic deadline check BEFORE SIGKILL
        if time.monotonic() >= deadline:
            return resume_and_abort("abort_freeze_deadline_exceeded", "pre-kill deadline reached", 25)

        # 5. COMMIT POINT: SIGKILL exact frozen pidfd -> cannot run another instruction!
        signal.pidfd_send_signal(pidfd, signal.SIGKILL)
        freeze_ms = round((time.monotonic() - t_freeze) * 1000.0, 2)
        report["sigkill_sent"] = True
        report["sigcont_sent"] = False
        report["freeze_ms"] = freeze_ms

        # Wait until kernel confirms exact pidfd exited (pollable pidfd becomes readable on exit!)
        exited_r, _, _ = select.select([pidfd], [], [], 3.0)
        if not exited_r:
            raise RuntimeError("frozen PID did not exit within 3s after SIGKILL")
        # Also confirm /proc/<pid> is gone (or different starttime) before spawning new server
        exit_dl = time.monotonic() + 2.0
        while time.monotonic() < exit_dl:
            try:
                _, _, _, cur_st = read_proc_stat_fields(args.pid)
                if cur_st != args.expected_starttime:
                    break
            except FileNotFoundError:
                break
            time.sleep(0.01)

        # Disarm guard now that old server is confirmed fully exited
        try:
            os.write(ctrl_w, b"DISARM\n")
            os.close(ctrl_w)
        except OSError:
            pass
        guard_proc.wait(timeout=2.0)
        if guard_status_file.is_file():
            report["guard_status"] = json.loads(guard_status_file.read_text(encoding="utf-8"))

        if args.allow_test_hooks and args.test_fail_after_kill:
            report["action"] = "simulated_crash_after_kill_before_spawn"
            write_report(args.report_json, report)
            os._exit(98)

        # 6. Spawn ONE new server & run full post-start verification
        spawn_res = spawn_server_once(args)
        report["spawn"] = spawn_res
        post_res = verify_post_start(args, spawn_res["new_pid"], args.pid, pre_baseline, old_env)
        report["post_verify"] = post_res
        report["total_outage_ms"] = round((time.monotonic() - t_freeze) * 1000.0, 2)
        report["action"] = "restarted_cleanly"
        report["ok"] = True
        write_report(args.report_json, report)
        return 0
    except Exception as e:
        report["error"] = str(e)
        write_report(args.report_json, report)
        return 30
    finally:
        os.close(pidfd)


def run_recover_stopped_mode(args: argparse.Namespace) -> int:
    """Safe recovery/rollback when old server is already stopped (no signals sent)."""
    report: dict[str, Any] = {
        "mode": "recover-stopped",
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "ok": False,
    }
    db_path = Path(args.db_path)
    new_bin_path = Path(args.new_bin)
    try:
        if not new_bin_path.is_file():
            raise RuntimeError(f"target binary missing: {new_bin_path}")
        actual_hash = sha256_file(new_bin_path)
        if actual_hash != args.new_bin_sha256:
            raise RuntimeError(f"target binary sha256 mismatch: {actual_hash} != {args.new_bin_sha256}")

        # Ensure old PID (if provided) is truly dead (never start a second copy!)
        if args.pid is not None and args.expected_starttime is not None:
            try:
                _, _, _, cur_st = read_proc_stat_fields(args.pid)
                if cur_st == args.expected_starttime:
                    raise RuntimeError(f"server PID {args.pid} is still running; use --mode restart, not recover-stopped")
            except FileNotFoundError:
                pass

        if is_tcp_port_open(args.bind_host, args.port):
            raise RuntimeError(f"port {args.bind_host}:{args.port} is occupied; refusing double-start")

        pre_baseline = query_open_reviews_and_settings(db_path, timeout_secs=2.0)
        report["pre_baseline"] = pre_baseline
        ok_cnt, run_cnt, err = query_running_ocr_count(db_path, timeout_secs=2.0)
        if not ok_cnt:
            raise RuntimeError(f"sqlite3 -readonly error: {err}")
        if run_cnt > 0:
            raise RuntimeError(f"DB still reports {run_cnt} running OCR review(s); refusing blind start")

        ocr_real = os.path.realpath(args.ocr_bin) if Path(args.ocr_bin).exists() else None
        ocr_procs = list_ocr_processes_safe(ocr_real)
        report["ocr_processes_found"] = ocr_procs
        if ocr_procs:
            raise RuntimeError(f"running ocr process(es) detected: {ocr_procs}; refusing start")

        spawn_res = spawn_server_once(args)
        report["spawn"] = spawn_res
        post_res = verify_post_start(args, spawn_res["new_pid"], args.pid, pre_baseline, None)
        report["post_verify"] = post_res
        report["action"] = "recovered_cleanly"
        report["ok"] = True
        write_report(args.report_json, report)
        return 0
    except Exception as e:
        report["error"] = str(e)
        write_report(args.report_json, report)
        return 40


def main() -> int:
    ap = argparse.ArgumentParser(description="Sealed pidfd-guarded safe restart/recovery for peerswarm serve")
    ap.add_argument("--mode", required=True, choices=["restart", "recover-stopped", "_guard"])
    ap.add_argument("--pid", type=int)
    ap.add_argument("--expected-starttime", type=int)
    ap.add_argument("--expected-argv", action="append", default=[])
    ap.add_argument("--expected-cwd")
    ap.add_argument("--expected-exe-sha256")
    ap.add_argument("--db-path")
    ap.add_argument("--new-bin")
    ap.add_argument("--new-bin-sha256")
    ap.add_argument("--new-args", action="append", default=[])
    ap.add_argument("--ocr-bin", default="/home/tj/.local/bin/ocr")
    ap.add_argument("--bind-host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7788)
    ap.add_argument("--spawn-mode", choices=["tmux", "direct"], default="tmux")
    ap.add_argument("--tmux-pane", default="cuteafd-swarm-dashboard:0.0")
    ap.add_argument("--tmux-server-pid", type=int)
    ap.add_argument("--direct-spawn-env-json")
    ap.add_argument("--direct-spawn-log")
    ap.add_argument("--guard-status-file")
    ap.add_argument("--guard-ready-timeout-secs", type=float, default=2.0)
    ap.add_argument("--freeze-limit-ms", type=float, default=DEFAULT_FREEZE_LIMIT_MS)
    ap.add_argument("--db-query-timeout-ms", type=float, default=DEFAULT_DB_QUERY_TIMEOUT_MS)
    ap.add_argument("--max-busy-attempts", type=int, default=3)
    ap.add_argument("--busy-retry-delay-secs", type=float, default=5.0)
    ap.add_argument("--max-total-wait-secs", type=float, default=30.0)
    ap.add_argument("--start-timeout-secs", type=float, default=8.0)
    ap.add_argument("--report-json")
    # Internal guard args
    ap.add_argument("--guard-pid", type=int)
    ap.add_argument("--guard-starttime", type=int)
    ap.add_argument("--guard-pidfd", type=int)
    ap.add_argument("--guard-ctrl-r", type=int)
    ap.add_argument("--guard-ack-w", type=int)
    ap.add_argument("--guard-freeze-limit-ms", type=float)
    # Isolated test hooks (ONLY honored when --allow-test-hooks is passed; NEVER used live!)
    ap.add_argument("--allow-test-hooks", action="store_true")
    ap.add_argument("--test-crash-after-sigstop", action="store_true")
    ap.add_argument("--test-crash-after-threads-stopped", action="store_true")
    ap.add_argument("--test-crash-after-db-check", action="store_true")
    ap.add_argument("--test-pgid-kill-after-sigstop", action="store_true")
    ap.add_argument("--test-guard-fail-before-freeze", action="store_true")
    ap.add_argument("--test-guard-wrong-target", action="store_true")
    ap.add_argument("--test-guard-slow-start-ms", type=float, default=0.0)
    ap.add_argument("--test-freeze-delay-ms", type=float, default=0.0)
    ap.add_argument("--test-fail-after-kill", action="store_true")
    args = ap.parse_args()

    if args.mode == "_guard":
        return run_detached_guard(args)
    if args.mode == "restart":
        return run_restart_mode(args)
    return run_recover_stopped_mode(args)


if __name__ == "__main__":
    sys.exit(main())
