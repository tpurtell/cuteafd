"""Coordinator scheduling over a full concurrent request batch, including admission.

Linux comm names may be truncated (e.g. table-read-reac). Match threads by
TID and start ticks. Only threads present at both boundaries have deltas.
A thread that exits or changes identity during a snapshot is omitted from
that boundary. Threads missed at both boundaries do not appear in the report.
"""
from pathlib import Path
import time


def _identity(task):
    # stat field 2 is a parenthesized comm that can itself contain ')' or spaces.
    head, _, tail = (task / 'stat').read_text(errors='replace').rpartition(')')
    return int(tail.split()[19]), head.partition('(')[2]  # field 22, counting from state


def _host():
    cpu = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    try:
        some = Path('/proc/pressure/cpu').read_text().splitlines()[0]
        pressure_us = int(some.split('total=')[1])
    except (OSError, IndexError, ValueError):
        pressure_us = None
    return time.monotonic_ns(), sum(cpu), cpu[3] + cpu[4], pressure_us


class Coordinator:
    def __init__(self, pid):
        self.root = Path('/proc') / str(pid)
        self.pid = pid
        self.start, self.comm = _identity(self.root)
        # Reject missing or unusable counters before any warm-up requests.
        self._snapshot()

    def _snapshot(self):
        tasks = {}
        for task in (self.root / 'task').iterdir():
            try:
                start, name = _identity(task)
                counters = tuple(map(int, (task / 'schedstat').read_text().split()))
                if len(counters) != 3:
                    raise ValueError(f'unexpected schedstat for {task}')
                # Recheck after reading counters to avoid attributing a reused TID.
                if _identity(task)[0] == start:
                    tasks[int(task.name), start] = (name, time.monotonic_ns(), counters)
            except (FileNotFoundError, ProcessLookupError):
                continue  # This thread exited during collection.
        if _identity(self.root)[0] != self.start or (self.pid, self.start) not in tasks:
            raise ValueError(f'coordinator PID {self.pid} changed or lacks schedstat')
        if not any(counters[2] for _, _, counters in tasks.values()):
            raise ValueError('coordinator scheduler counters unavailable')
        return tasks

    def begin(self):
        return self._snapshot(), _host()

    def finish(self, before):
        (tasks, (t0, total0, idle0, psi0)) = before
        t1, total1, idle1, psi1 = _host()
        after = self._snapshot()
        threads = []
        for key in sorted(tasks.keys() & after.keys()):
            _, start, previous = tasks[key]
            name, end, current = after[key]
            run, wait, slices = (b - a for a, b in zip(previous, current))
            if min(run, wait, slices) < 0:
                raise ValueError(f'scheduler counters went backwards for TID {key[0]}')
            threads.append(dict(tid=key[0], start_ticks=key[1], comm=name, interval_ns=end-start,
                                runtime_ns=run, runqueue_ns=wait, timeslices=slices))
        return dict(pid=self.pid, process_start_ticks=self.start, comm=self.comm,
                    batch_ns=t1-t0, threads=threads,
                    started_tids=sorted(tid for tid, _ in after.keys() - tasks.keys()),
                    exited_tids=sorted(tid for tid, _ in tasks.keys() - after.keys()),
                    cpu_busy_pct=100 * (1 - (idle1-idle0)/(total1-total0)) if total1 > total0 else None,
                    psi_cpu_pct=(psi1-psi0)*100_000/(t1-t0) if psi1 is not None and psi0 is not None
                    and psi1 >= psi0 and t1 > t0 else None)
