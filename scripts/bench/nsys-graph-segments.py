#!/usr/bin/env python3
"""Attribute GPU kernel time in a warmed Nsight Systems node trace.

Launch with PROFILE=nsys PROFILE_NSYS_GRAPH_TRACE=node. After warmup use
docker exec COORDINATOR nsys start --session=cuteafd-profile
and the corresponding stop around one fixed workload per report. For GLM54
collect SPECULATOR=off and SPECULATOR=dflash2 DRAFT_LENGTH=3 separately.
Use --start-ns and --end-ns to exclude prefill and teardown if needed.
Export each with nsys export --type sqlite --output run.sqlite run.nsys-rep
then run python3 scripts/bench/nsys-graph-segments.py run.sqlite > run.csv.

Each eager kernel is grouped by the preceding and following graph IDs on
its own process/device/context/stream. Blank neighbors are window edges.
IDs are local to one trace. Compare kernel names and grid shapes across
runs. An eager group may contain multiple operations including draft work.
Times sum kernel durations, excluding copies, waits and host gaps. Parallel
streams can overlap. This measures neither critical path nor potential gain.
"""

import argparse
import csv
from itertools import groupby
from pathlib import Path
import sqlite3
import sys


def segments(connection, start, end):
    """Attribute eager work when the next graph on this stream becomes known."""
    events = connection.execute("""
        SELECT k.globalPid, k.deviceId, k.contextId, k.streamId,
               NULLIF(k.graphId, 0), k.end - k.start,
               COALESCE(s.value, 'name_id=' || k.demangledName), k.gridX, k.gridY, k.gridZ
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds s ON s.id = k.demangledName
        WHERE (?1 IS NULL OR k.start >= ?1) AND (?2 IS NULL OR k.end <= ?2)
        ORDER BY k.globalPid, k.deviceId, k.contextId, k.streamId, k.start, k.gridId
    """, (start, end))
    totals = {}
    for stream, kernels in groupby(events, key=lambda row: row[:4]):
        previous = None
        pending = {}

        def flush(following):
            for shape, (count, ns) in pending.items():
                key = (*stream, 'eager', None, previous, following, *shape)
                add(totals, key, count, ns)
            pending.clear()

        for row in kernels:
            graph, duration, *shape = row[4:]
            if graph is None:
                add(pending, tuple(shape), 1, duration)
            else:
                flush(graph)
                previous = graph
                add(totals, (*stream, 'graph', graph, None, None, *shape), 1, duration)
        flush(None)
    return totals


def add(table, key, count, ns):
    old_count, old_ns = table.get(key, (0, 0))
    table[key] = old_count + count, old_ns + ns


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('database', type=Path)
    parser.add_argument('--start-ns', type=int, help='include kernels starting at or after this trace timestamp')
    parser.add_argument('--end-ns', type=int, help='include kernels ending at or before this trace timestamp')
    args = parser.parse_args()
    try:
        with sqlite3.connect(args.database.resolve().as_uri() + '?mode=ro', uri=True) as connection:
            if connection.execute("SELECT 1 FROM sqlite_master WHERE name='CUPTI_ACTIVITY_KIND_GRAPH_TRACE'").fetchone():
                if connection.execute('SELECT 1 FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE LIMIT 1').fetchone():
                    parser.error('whole-graph events present, collect with PROFILE_NSYS_GRAPH_TRACE=node')
            totals = segments(connection, args.start_ns, args.end_ns)
    except sqlite3.Error as error:
        parser.error(f'cannot read Nsight Systems node export: {error}')
    if not totals:
        parser.error('no complete kernels in selected window')
    writer = csv.writer(sys.stdout)
    writer.writerow(['global_pid', 'device', 'context', 'stream', 'mode', 'graph_id',
                     'previous_graph', 'next_graph', 'kernel', 'grid_x', 'grid_y', 'grid_z',
                     'calls', 'kernel_ns'])
    for key, values in sorted(totals.items(), key=lambda item: -item[1][1]):
        writer.writerow((*key, *values))
    for mode in ('eager', 'graph'):
        rows = [values for key, values in totals.items() if key[4] == mode]
        print(f'{mode} {sum(n for n, _ in rows)} kernels {sum(t for _, t in rows)} ns', file=sys.stderr)


if __name__ == '__main__':
    main()
