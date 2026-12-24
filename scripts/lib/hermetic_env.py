"""Environments for the processes that tests start (#846).

A test that hands a helper `{**os.environ, ...}` puts every variable of the job that
started pytest, API keys included, into that call's arguments, and pytest prints a
frame's argument values when the call fails. minimal_env() gives a child only:

- the names cpu-gate's script tests already get (gate_privacy.base, CHILD_DEFAULTS,
  NO_LOGINS, TMPDIR and GIT_CEILING_DIRECTORIES), plus locale, terminal and Python
  start-up basics, the job's device, offline and thread-count limits, and the simulated
  machine of a Rust test that runs a helper from here, and
- whatever this pytest process set or changed after it started: conftest and
  monkeypatch settings, the stubs and fake hosts tests point helpers at. A name counts
  as set while the monkeypatch.setenv that set it is in force, also when the job had
  already started with that same value.

Everything else inherited from the launching job is dropped, whatever its name, so a
direct pytest run in a job behaves like one under cpu-gate.

Import this module before any fixture changes the environment: scripts/tests/conftest.py
imports it first. Start-up values are kept only as digests.
"""
from __future__ import annotations

import hashlib
import os
import sys
import weakref

INHERITED = frozenset((
    'PATH', 'HOME', 'USER', 'LOGNAME', 'LANG', 'LC_ALL', 'LC_CTYPE', 'TZ', 'TERM',
    'TMPDIR', 'TMP', 'TEMP', 'GIT_CEILING_DIRECTORIES', 'GIT_TERMINAL_PROMPT',
    'GIT_CONFIG_GLOBAL', 'GIT_CONFIG_NOSYSTEM', 'HF_HUB_DISABLE_IMPLICIT_TOKEN', 'HF_TOKEN_PATH',
    'PYTHONDONTWRITEBYTECODE', 'PYTHONNOUSERSITE', 'PYTHONPATH', 'VIRTUAL_ENV',
    'PYTEST_XDIST_WORKER', 'PYTEST_XDIST_WORKER_COUNT',
    # Limits the job set: hidden GPUs stay hidden, offline stays offline, and a child computes
    # with the same thread count (a different one can change floating-point bits).
    'CUDA_VISIBLE_DEVICES', 'NVIDIA_VISIBLE_DEVICES', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE',
    'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'MKL_DOMAIN_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    # The simulated machine a Rust test hands its Python helper (SimulatedHost::launcher_command):
    # sizes and device counts only. Without it a planner child measures the real host.
    'CUTEAFD_TEST_HOST',
))


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode('utf-8', 'surrogateescape')).digest()


_STARTUP = {name: _digest(value) for name, value in os.environ.items()}


# Names each live MonkeyPatch has set and not undone. The digests alone cannot tell a value
# a test set again from the same value inherited unchanged.
_PATCHED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _record_setenv(monkeypatch_type: type) -> None:
    setenv, undo = monkeypatch_type.setenv, monkeypatch_type.undo

    def recording_setenv(self, name, value, prepend=None):
        setenv(self, name, value, prepend)
        _PATCHED.setdefault(self, set()).add(name)

    def recording_undo(self):
        undo(self)
        _PATCHED.pop(self, None)

    monkeypatch_type.setenv, monkeypatch_type.undo = recording_setenv, recording_undo


if 'pytest' in sys.modules:
    _record_setenv(sys.modules['pytest'].MonkeyPatch)


def _set_by_tests(name: str, value: str) -> bool:
    return _STARTUP.get(name) != _digest(value) or any(name in names for names in _PATCHED.values())


def minimal_env(extra: dict[str, str] | None = None, /, **overrides: str) -> dict[str, str]:
    """The child environment: allowed inherited names, test-set values, then `extra`, `overrides`."""
    env = {name: value for name, value in os.environ.items() if name in INHERITED or _set_by_tests(name, value)}
    env.update(extra or {})
    env.update(overrides)
    return env
