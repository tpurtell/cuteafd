#!/usr/bin/env python3
"""Measure overlap while V4.1 compact Spark reductions are queued.

Run on a single coordinator process exported with nsys export --type sqlite.
Use trace-relative --start-ns and --end-ns to isolate warmed decode. Example
    python3 scripts/bench/nsys-spark-overlap.py trace.sqlite --start-ns 500000000

NativePendingFfn::finish_values joins the shared contribution, lands Spark
replies, then launches reduce_compact_eight. Match eager launches preceded
on the same host thread by cuStreamWaitValue32 (ignoring kernel name lookup).
From launch API return until GPU execution starts, the reduction is pending.
This includes earlier stream work, event dependencies and scheduling delays.
CUPTI does not identify the waited address, RDMA completion or Spark compute.
Times are interval unions across lanes and devices, in ns. Kernel names at
gap edges may belong to different lanes. Only complete gaps are classified.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sqlite3


def union(spans):
    merged = []
    for start, end in sorted(spans):
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def intersect(left, right):
    """Intersect sorted disjoint intervals."""
    j = 0
    for start, end in left:
        while j < len(right) and right[j][1] <= start:
            j += 1
        i = j
        while i < len(right) and right[i][0] < end:
            yield max(start, right[i][0]), min(end, right[i][1])
            i += 1


def duration(spans):
    return sum(b - a for a, b in spans)


def analyze(db, lo, hi):
    names = dict(db.execute("SELECT id, value FROM StringIds"))
    reductions = {}
    gaps = []
    busy = []
    shared_adds = []
    previous = None
    for start, end, name_id, correlation, graph in db.execute("""
            SELECT start, end, shortName, correlationId, graphId
            FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > ? AND start < ?
            ORDER BY start, end""", (lo, hi)):
        name = names[name_id]
        if name == "add_tp2_shared":
            shared_adds.append((start, end))
        if name == "reduce_compact_eight" and not graph and start >= lo:
            if correlation in reductions:
                raise ValueError("ambiguous reduction correlation ID")
            reductions[correlation] = start
        if busy and start > busy[-1][1]:
            if previous == "add_tp2_shared" and name == "reduce_compact_eight":
                gaps.append((busy[-1][1], start))
        if not busy or start > busy[-1][1]:
            busy.append([start, end])
            previous = name
        elif end > busy[-1][1]:
            busy[-1][1] = end
            previous = name

    pending = []
    matched = 0
    last = defaultdict(str)
    # Include launches submitted before the left boundary. Correlation IDs
    # are process-local, so reject multi-process reports.
    # Nsight globalTid packs the thread ID in the low 24 bits.
    processes = db.execute("""
        SELECT count(*) FROM (
            SELECT DISTINCT globalPid FROM CUPTI_ACTIVITY_KIND_KERNEL
            UNION
            SELECT DISTINCT (globalTid & ~0xffffff) FROM CUPTI_ACTIVITY_KIND_RUNTIME
        )""").fetchone()[0]
    if processes != 1:
        raise ValueError("expected one coordinator process")
    for tid, correlation, end, name_id in db.execute("""
            SELECT globalTid, correlationId, end, nameId
            FROM CUPTI_ACTIVITY_KIND_RUNTIME WHERE start < ? ORDER BY start""", (hi,)):
        name = names[name_id]
        if name.startswith("cuKernelGetName"):
            continue
        if (correlation in reductions and name.startswith(("cudaLaunchKernel", "cuLaunchKernel"))
                and last[tid].startswith("cuStreamWaitValue32")):
            matched += 1
            pending.append((max(lo, end), reductions[correlation]))
        last[tid] = name
    if not matched:
        raise ValueError("no wait followed by eager compact reduction in window")
    pending = union(pending)
    copies = union(db.execute("""
        SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE end > ? AND start < ?
        UNION ALL
        SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE end > ? AND start < ?
        """, (lo, hi, lo, hi)))
    exposed = list(intersect(gaps, pending))
    return {
        "eager_reductions": len(reductions),
        "wait_matched": matched,
        "pending_ns": duration(pending),
        "pending_with_kernel_ns": duration(intersect(pending, busy)),
        "pending_with_shared_add_ns": duration(intersect(pending, union(shared_adds))),
        "add_to_reduce_gaps": len(gaps),
        "add_to_reduce_ns": duration(gaps),
        "add_to_reduce_pending_ns": duration(exposed),
        "add_to_reduce_pending_with_copy_or_set_ns": duration(intersect(exposed, copies)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("database", type=Path)
    parser.add_argument("--start-ns", type=int, default=0)
    parser.add_argument("--end-ns", type=int, default=2**63 - 1)
    args = parser.parse_args()
    with sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
        print(json.dumps(analyze(connection, args.start_ns, args.end_ns), indent=2))
