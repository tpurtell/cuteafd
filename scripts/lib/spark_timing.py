"""Timing guards shared by GB10 benchmarks and duel drivers. No CUDA imports."""
import math
import os
from pathlib import Path
import re

FAST_RANGES = ((5, 9), (15, 19))
CPUSET = ','.join(f'{lo}-{hi}' for lo, hi in FAST_RANGES)
FAST_CORES = frozenset(cpu for lo, hi in FAST_RANGES for cpu in range(lo, hi + 1))
BASE_LIMIT_PERCENT = 0.3

# Read the effective mask inside Docker, before the payload starts. Docker's
# requested cpuset alone would miss a parent cgroup restricting that mask.
CONTAINER_CHECK = f'''cores=$(awk '/^Cpus_allowed_list:/ {{print $2}}' /proc/self/status)
echo "Spark CPU affinity: $cores" >&2
[ "$cores" = "{CPUSET}" ] || {{ echo "expected {CPUSET}" >&2; exit 87; }}
exec "$@"'''


def pin_process():
    """Pin before importing libraries that create helper threads."""
    try:
        os.sched_setaffinity(0, FAST_CORES)
        actual = os.sched_getaffinity(0)
    except OSError as error:
        raise ValueError(f'cannot pin and verify Spark CPU affinity {CPUSET}: {error}') from error
    if actual != FAST_CORES:
        raise ValueError(f'Spark CPU affinity {sorted(actual)}, expected {CPUSET}')
    return sorted(actual)


def available_bytes():
    match = re.search(r'^MemAvailable:\s+(\d+) kB$', Path('/proc/meminfo').read_text(), re.MULTILINE)
    if not match:
        raise ValueError('missing MemAvailable in /proc/meminfo')
    return int(match[1]) * 1024


def check_memory(host, available, limits):
    """Charge all co-resident workers on ONE host. Docker excludes CUDA on GB10."""
    limits = list(limits)
    if not limits or any(type(n) is not int or n <= 0 for n in [available, *limits]):
        raise ValueError(f'{host}: expected positive byte counts for available memory and worker limits')
    total = sum(limits)
    if total > available:
        raise ValueError(f'{host}: concurrent limits {limits} sum to {total} bytes, only {available} available')
    return dict(host=host, available_bytes=available, limits_bytes=limits, total_bytes=total)


def check_bases(first, second):
    """Compare two positive session totals, independent of label order."""
    if not all(math.isfinite(t) and t > 0 for t in (first, second)):
        raise ValueError('invalid Spark base timings')
    drift = 100 * abs(first - second) / min(first, second)
    if not math.isfinite(drift):
        raise ValueError('invalid Spark timing drift')
    return dict(base=first, base_check=second, drift_percent=drift, limit_percent=BASE_LIMIT_PERCENT,
                valid=drift <= BASE_LIMIT_PERCENT or math.isclose(drift, BASE_LIMIT_PERCENT, rel_tol=1e-12))
