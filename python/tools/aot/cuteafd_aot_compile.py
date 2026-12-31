"""CPU-only cold-miss subprocess for one EXL3 or FP8 package.

Use --stage-dir instead of --output and --build-dir. The new, private
directory contains build/ and package/. The launcher owns the idle-host
lease, host-shared /export-slots mount, cleanup and CAS publication.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
import _export_jobs as jobs  # noqa: E402


def performance_cores(root: Path = Path('/sys/devices/system/cpu')) -> int:
    """Match host-isa.sh on heterogeneous GB10 within this process's cpuset."""
    allowed = os.sched_getaffinity(0)
    frequencies = []
    for cpu in allowed:
        try:
            value = int((root / f'cpu{cpu}/cpufreq/cpuinfo_max_freq').read_text())
        except (OSError, ValueError):
            continue
        if value > 0:
            frequencies.append(value)
    return frequencies.count(max(frequencies)) if frequencies else len(allowed)


def configure_workers(role: str) -> int:
    available = jobs.host_allocatable_memory()
    if role == 'spark':
        jobs.check_spark_memory()
    cap = min(performance_cores(), available // (jobs.WORKER_RAM_MIB << 20))
    if role == 'coordinator' and available < jobs.SPARK_MEMORY_FLOOR:
        cap = 1  # Small coordinators may still compile serially.
    if cap < 1:
        raise RuntimeError(f'insufficient allocatable memory for one {jobs.WORKER_RAM_MIB} MiB worker')
    for key in ('CUTEAFD_EXPORT_HOST_WORKERS', 'CUTEAFD_EXPORT_JOBS'):
        if value := os.environ.get(key):
            if int(value) < 1:
                raise ValueError(f'{key} must be positive')
            cap = min(cap, int(value))
    # One shared namespace so independent invocations compete for the same
    # locks. The per-package worker count must never exceed the host limit.
    slots = os.environ.get('CUTEAFD_EXPORT_HOST_SLOT_DIR') or '/export-slots'
    if not Path(slots).is_dir():
        raise RuntimeError(f'missing host export slot directory {slots}')
    os.environ.update(CUTEAFD_EXPORT_HOST_CLASS=f'lazy-{role}',
                      CUTEAFD_EXPORT_HOST_SLOT_DIR=slots, CUTEAFD_EXPORT_SLOT_DIR=slots,
                      CUTEAFD_EXPORT_HOST_WORKERS=str(cap), CUTEAFD_EXPORT_JOBS=str(cap))
    return cap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('family', choices=('exl3', 'fp8'))
    parser.add_argument('--role', choices=('spark', 'coordinator'), required=True)
    parser.add_argument('--stage-dir', required=True, type=Path)
    parser.add_argument('--verify-metadata', required=True, type=Path)
    args, build_args = parser.parse_known_args()
    if not args.verify_metadata.is_file():
        parser.error(f'missing Stage A metadata: {args.verify_metadata}')
    if os.environ.get('CUTEAFD_AOT_OFFLINE') == '1':
        parser.error('offline mode forbids lazy AOT compilation')
    if 'torch' in sys.modules:
        parser.error('lazy compiler requires a fresh process before Torch import')
    os.environ.update(CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    cap = configure_workers(args.role)
    args.stage_dir.mkdir(mode=0o700)
    print(f'[aot] compiling {args.family} for {args.role}, host limit {cap} workers',
          file=sys.stderr, flush=True)
    # EXL3 pool workers acquire their own lifetime slots. Taking a parent slot
    # would deadlock a one-worker coordinator. FP8 compiles in this process.
    with jobs.export_slot() if args.family == 'fp8' else nullcontext():
        if args.family == 'fp8':
            import package_fp8_moe_aot as package
        else:
            import package_exl3_aot as package
        sys.argv = [package.__file__, 'build', *build_args, '--role', args.role,
                    '--verify-metadata', str(args.verify_metadata),
                    '--build-dir', str(args.stage_dir / 'build'),
                    '--output', str(args.stage_dir / 'package')]
        package.main()


if __name__ == '__main__':
    main()
