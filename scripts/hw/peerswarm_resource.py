#!/usr/bin/env python3
"""Python client for PeerSwarm's SQLite fair resource & lock scheduler.

Replaces the legacy flock/hwq implementation in scripts/hw/hwlock.py,
scripts/build/build-slot.sh, and scripts/build/build-resource.py. All locking,
FIFO queuing, bounded backfill, nesting refusal, and dead-PID reaping are
delegated to the Rust `peerswarm resource` binary.
"""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

LAN_SEEDS = ('kakapo', 'cassowary')
ORDER = ('sparks', 'gpu0', 'gpu1', 'rhea', 'moa', *LAN_SEEDS, 'maxq', 'maxq-build', 'build', 'cpu-gate')
STOP_GRACE_S = 80.0
HARD_STOP_S = STOP_GRACE_S + 5.0
NESTED_EXIT = 77
MAX_RUN_EXIT = 124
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


def canonical(names) -> list[str]:
    cleaned = [str(n).strip().removesuffix('.lock') for n in names if str(n).strip()]
    unknown = sorted(set(cleaned) - set(ORDER))
    if unknown:
        raise ValueError(f'unknown hardware locks: {unknown}')
    return [n for n in ORDER if n in cleaned]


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
    """Return True iff every named resource currently has zero held slots in PeerSwarm."""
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
    return all(by_name.get(name, {}).get('held_slots', 0) == 0 for name in ordered)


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
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _read_stderr_detail(stderr_path: Path, limit: int = 500) -> str:
    try:
        return stderr_path.read_text(errors='replace').strip()[-limit:] if stderr_path.is_file() else ''
    except OSError:
        return ''


def _warn_best_effort(message: str) -> None:
    try:
        sys.stderr.write(message)
        sys.stderr.flush()
    except OSError:
        pass


@contextlib.contextmanager
def _defer_signals():
    """Temporarily defer callable main-thread termination handlers across child spawn
    without modifying the kernel signal mask (so the child never inherits blocked signals).

    Installs inside `try:` and protects the entire restoration loop in `finally:` so
    every swapped handler is restored even if an asynchronous signal fires inside or
    between swaps, then replays every deferred callback in arrival order while
    preserving and re-raising the first exception.
    """
    deferred: list[tuple[int, object, object]] = []
    saved: dict[int, object] = {}
    if threading.current_thread() is not threading.main_thread():
        yield deferred
        return
    try:
        for name in ('SIGTERM', 'SIGINT', 'SIGHUP'):
            sig = getattr(signal, name, None)
            if sig is None:
                continue
            orig = signal.getsignal(sig)
            if callable(orig):
                saved[sig] = orig

                def _defer(signum, frame, _orig=orig):
                    deferred.append((signum, frame, _orig))

                signal.signal(sig, _defer)
        yield deferred
    finally:
        pending_exc: BaseException | None = None
        remaining = list(saved.items())
        attempts = 0
        max_attempts = max(1, len(remaining)) * 8
        while remaining and attempts < max_attempts:
            attempts += 1
            try:
                while remaining:
                    sig, orig = remaining[0]
                    signal.signal(sig, orig)
                    remaining.pop(0)
            except BaseException as exc:
                if pending_exc is None:
                    pending_exc = exc
        for signum, frame, handler in list(deferred):
            if not callable(handler):
                continue
            try:
                handler(signum, frame)
            except BaseException as exc:
                if pending_exc is None:
                    pending_exc = exc
        if pending_exc is not None:
            raise pending_exc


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
    expected_exceptions: tuple[type[BaseException], ...] = (),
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
        stderr_path = Path(td) / 'hold.stderr'
        helper_max_run = max(1, int(max_run)) if max_run is not None else None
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
        if helper_max_run is not None:
            argv.extend(['--max-run', str(helper_max_run)])

        proc: subprocess.Popen | None = None
        watchdog: threading.Timer | None = None
        grant_data: dict | None = None
        granted = False
        grant_t: float | None = None
        post_grant_exc: BaseException | None = None
        lease_loss_raised = False

        def _is_overrun(exit_code: int | None) -> bool:
            if OVERRAN[0]:
                return True
            if helper_max_run is None:
                return False
            if exit_code == MAX_RUN_EXIT:
                OVERRAN[0] = True
                return True
            if grant_t is not None and (time.monotonic() - grant_t) >= helper_max_run:
                OVERRAN[0] = True
                return True
            return False

        try:
            with stderr_path.open('wb') as stderr_file, _defer_signals():
                proc = subprocess.Popen(
                    argv,
                    env=_base_env(),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=stderr_file,
                )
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
                    detail = _read_stderr_detail(stderr_path, limit=300)
                    suffix = f': {detail}' if detail else ''
                    raise RuntimeError(f'peerswarm resource hold failed (exit {ret}){suffix}')
                time.sleep(0.1)

            grant_data = json.loads(ready.read_text())
            granted = True
            grant_t = time.monotonic()

            try:
                if helper_max_run is not None:
                    def _on_overrun():
                        OVERRAN[0] = True
                        os.kill(os.getpid(), signal.SIGTERM)

                    watchdog = threading.Timer(float(helper_max_run), _on_overrun)
                    watchdog.daemon = True
                    watchdog.start()

                if preflight:
                    check_preflight(preflight, preflight_timeout)

                early_before_yield = proc.poll()
                if early_before_yield is not None:
                    if _is_overrun(early_before_yield):
                        raise TimeoutError(
                            f'max-run ({helper_max_run}s) reached before yield for {",".join(ordered)}'
                        )
                    if cancelled is not None and cancelled():
                        raise Cancelled('cancelled while acquiring resource lease')
                    detail = _read_stderr_detail(stderr_path)
                    suffix = f': {detail}' if detail else ''
                    lease_loss_raised = True
                    raise RuntimeError(
                        f'peerswarm resource hold for {",".join(ordered)} exited before yield '
                        f'(exit {early_before_yield}){suffix}'
                    )

                prev_held = os.environ.get('CUTEAFD_HW_LOCKS_HELD')
                prev_ps = os.environ.get('PEERSWARM_LOCKS_HELD')
                merged = ','.join(canonical([*(prev_held.split(',') if prev_held else []), *ordered]))
                os.environ['CUTEAFD_HW_LOCKS_HELD'] = merged
                os.environ['PEERSWARM_LOCKS_HELD'] = merged
                try:
                    yield grant_data
                finally:
                    if prev_held is None:
                        os.environ.pop('CUTEAFD_HW_LOCKS_HELD', None)
                    else:
                        os.environ['CUTEAFD_HW_LOCKS_HELD'] = prev_held
                    if prev_ps is None:
                        os.environ.pop('PEERSWARM_LOCKS_HELD', None)
                    else:
                        os.environ['PEERSWARM_LOCKS_HELD'] = prev_ps
            except BaseException as exc:
                post_grant_exc = exc
                raise
        finally:
            if watchdog is not None:
                watchdog.cancel()
            if proc is not None:
                is_cancelled = False
                if cancelled is not None:
                    try:
                        is_cancelled = bool(cancelled())
                    except Exception:
                        is_cancelled = False
                raw_exit = proc.poll() if (granted and not lease_loss_raised) else None
                expected_types = (KeyboardInterrupt, SystemExit, Cancelled, *expected_exceptions)
                expected_shutdown = (
                    _is_overrun(raw_exit)
                    or is_cancelled
                    or isinstance(post_grant_exc, expected_types)
                )
                early_exit = raw_exit if not expected_shutdown else None
                _stop_proc(proc, timeout=15.0)
                if early_exit is not None:
                    detail = _read_stderr_detail(stderr_path)
                    suffix = f': {detail}' if detail else ''
                    if post_grant_exc is None:
                        raise RuntimeError(
                            f'peerswarm resource hold for {",".join(ordered)} lost lease early '
                            f'(exit {early_exit}){suffix}'
                        )
                    _warn_best_effort(
                        f'peerswarm_resource: hold helper for {",".join(ordered)} exited early '
                        f'(exit {early_exit}) while lease was held{suffix}\n'
                    )
