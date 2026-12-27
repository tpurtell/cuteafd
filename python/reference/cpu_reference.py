"""Run CPU references via python3 -m cpu_reference [python options] script.py ..."""

import ctypes
import os
import sys

PR_SET_THP_DISABLE = 41


def disable_thp():
    """Avoid synchronous huge-page compaction during large CPU tensor allocations."""
    # Linux PR_SET_THP_DISABLE applies even to MADV_HUGEPAGE and survives exec.
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    prctl.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    if prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) == -1:
        err = ctypes.get_errno()
        raise OSError(err, f"PR_SET_THP_DISABLE: {os.strerror(err)}")
    os.environ["NUMPY_MADVISE_HUGEPAGE"] = "0"


if __name__ == "__main__":
    disable_thp()
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
