"""Live target exports for hy4f and its TP2 geometry."""

from ._hy4 import append_target_work


def append_live_work(work, ctx):
    append_target_work(work, ctx, "hy4f")
