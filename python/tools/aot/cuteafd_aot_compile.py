"""CPU-only cold-miss subprocess for one EXL3/FP8 package or dense object.

For dense, pass --program NAME and the same worklist options used for
--metadata-only. The verified object, headers and manifest go in package/.

Use --stage-dir instead of --output and --build-dir. The new, private
directory holds package/ and any build/ scratch. The launcher owns the idle-host
lease, host-shared /export-slots mount, cleanup and CAS publication.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext, suppress
import json
import os
from pathlib import Path
import shutil
import signal
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'lib')]
import _export_jobs as jobs  # noqa: E402
from _dsa_topk_match import ALLOW_NONDETERMINISTIC_FLAG  # noqa: E402


def performance_cores(role: str, root: Path = Path('/sys/devices/system/cpu')) -> int:
    """Match host-isa.sh on heterogeneous GB10 within this process's cpuset."""
    allowed = os.sched_getaffinity(0)
    if role != 'spark':
        return len(allowed)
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
    worker_bytes = jobs.WORKER_RAM_MIB << 20
    cap = min(performance_cores(role), jobs.host_allocatable_memory() // worker_bytes)
    if role == 'spark':
        headroom = jobs.check_spark_memory() - jobs.SPARK_MEMORY_FLOOR
        cap = min(cap, max(1, headroom // worker_bytes))
    if cap < 1:
        raise RuntimeError(f'insufficient allocatable memory for one {jobs.WORKER_RAM_MIB} MiB worker')
    for key, value in (('CUTEAFD_EXPORT_HOST_WORKERS', os.environ.get('CUTEAFD_EXPORT_HOST_WORKERS')),
                       ('CUTEAFD_EXPORT_JOBS', os.environ.get('CUTEAFD_EXPORT_JOBS'))):
        if value is not None:
            if not value.isdecimal() or int(value) < 1:
                raise ValueError(f'{key} must be a positive integer')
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


def terminate(signum, frame):
    # EXL3 workers own sessions. Unwind the pool's BaseException cleanup
    # instead of leaving those sessions alive after the parent times out.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise SystemExit(128 + signum)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('family', choices=('exl3', 'fp8', 'dense'))
    parser.add_argument('--record-exl3-inputs', action='store_true',
                        help='record dependency receipts in each EXL3 worker')
    parser.add_argument('--record-fp8-inputs', action='store_true',
                        help='consume verified sibling reuse/ and record each new FP8 object in objects/')
    parser.add_argument('--record-dense-inputs', action='store_true',
                        help='record compiler dependencies alongside package/ in inputs.json')
    parser.add_argument('--program', help='full dense_trellis_k6 program name')
    parser.add_argument('--role', choices=('spark', 'coordinator'), required=True)
    parser.add_argument('--stage-dir', required=True, type=Path)
    parser.add_argument('--verify-metadata', required=True, type=Path)
    # Downstream argparse parsers accept abbreviated switches. Keep
    # staging, role and Stage B verification exclusively under our control.
    args, build_args = parser.parse_known_args()
    owned = ('--role', '--stage-dir', '--verify-metadata')
    reserved = ('--output', '--build-dir', '--metadata-only', '--compare-package')
    if args.record_fp8_inputs and args.family != 'fp8':
        parser.error('--record-fp8-inputs requires fp8')
    if args.record_exl3_inputs and args.family != 'exl3':
        parser.error('--record-exl3-inputs requires exl3')
    owned += ('--record-fp8-inputs', '--record-exl3-inputs')
    if args.family == 'dense':
        if args.role != 'coordinator' or not args.program:
            parser.error('dense requires --role coordinator and --program NAME')
        owned += ('--program', '--record-dense-inputs')
        reserved += ('--runtime', '--output-dir', '--compile-dense-program', '--compare-programs',
                     '--capability', '--only', '--ergo-bms-only', ALLOW_NONDETERMINISTIC_FLAG)
    else:
        if args.record_dense_inputs:
            parser.error('--record-dense-inputs requires dense')
        if args.program is not None:
            parser.error('--program requires dense')
        owned += ('--runtime',)
    reserved += owned
    seen = set()
    for token in sys.argv[1:]:
        option = token.partition('=')[0]
        if option in owned and option not in seen:
            seen.add(option)
        elif option.startswith('--') and any(name.startswith(option) for name in reserved):
            parser.error(f'forbidden or repeated option: {option}')
    if not args.verify_metadata.is_file():
        parser.error(f'missing Stage A metadata: {args.verify_metadata}')
    if os.environ.get('CUTEAFD_AOT_OFFLINE') == '1':
        parser.error('offline mode forbids lazy AOT compilation')
    try:
        predicted = json.loads(args.verify_metadata.read_bytes(),
                              parse_constant=lambda value: parser.error(f'invalid Stage A metadata: {value}'))
    except (OSError, ValueError) as exc:
        parser.error(f'invalid Stage A metadata: {exc}')
    if not isinstance(predicted, dict):
        parser.error('Stage A metadata must be a JSON object')
    if 'torch' in sys.modules:
        parser.error('lazy compiler requires a fresh process before Torch import')
    os.environ.update(CUDA_VISIBLE_DEVICES='', NVIDIA_VISIBLE_DEVICES='void')
    cap = configure_workers(args.role)
    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        args.stage_dir.mkdir(mode=0o700)
        created = args.stage_dir.lstat()
        try:
            dispatch(args, build_args, cap, predicted)
        except BaseException:
            # Never clean an existing stage or a replacement at the same path.
            with suppress(OSError):
                if os.path.samestat(created, args.stage_dir.lstat()):
                    shutil.rmtree(args.stage_dir)
            raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def start_recording(stage, *, fp8=False):
    import _export_cache as cache
    roots = cache.Roots(HERE.parents[2])
    # Native writes to generated headers are invisible to Python audit hooks.
    roots.scratch += (str(stage.resolve()),)
    if fp8:
        roots.scratch += (str((stage.parent / 'reuse').resolve()),)
    cache.SingleProcessRecorder(roots).install()
    cache.install_dynamic_import_record()
    cache.install_bookkeeping_pauses()
    return cache.ProgramCache(stage / 'package', record_only=True)


def dispatch(args, build_args, cap, predicted):
    print(f'[aot] compiling {args.family} for {args.role}, host limit {cap} workers',
          file=sys.stderr, flush=True)
    # EXL3 pool workers acquire their own lifetime slots. Taking a parent slot
    # would deadlock a one-worker coordinator. FP8 and a single dense
    # object compile in this process, with the slot held through verification.
    with nullcontext() if args.family == 'exl3' else jobs.export_slot():
        recording = None
        if args.record_dense_inputs or args.record_fp8_inputs or args.record_exl3_inputs:
            import _export_cache as cache
            exporter_name = {'dense': 'export_b12x_dsv4_aot', 'fp8': 'package_fp8_moe_aot',
                             'exl3': 'package_exl3_aot'}[args.family]
            if cache.ACTIVE is not None or 'b12x' in sys.modules or exporter_name in sys.modules:
                raise RuntimeError('dependency recording requires a fresh worker')
            # _pinned_sparkinfer otherwise installs a separate backend
            # cache when the build environment leaks into the worker.
            for key in ('CUTEAFD_EXPORT_CACHE', 'CUTEAFD_EXPORT_CACHE_OUTPUTS', cache.READS_ENV):
                os.environ.pop(key, None)
            if args.record_fp8_inputs or args.record_exl3_inputs:
                # Torch enumerates the environment during bootstrap. Only pass
                # compiler controls to the installed expert recorder so serving
                # options, image labels and external source overrides stay out.
                for key in tuple(os.environ):
                    if (key.startswith("CUTEAFD_") and not key.startswith("CUTEAFD_EXPORT_")
                            and key not in ("CUTEAFD_BUILD_KIND", "CUTEAFD_BUILD_ROOT",
                                            "CUTEAFD_ROLE", "CUTEAFD_CUDA_ARCH")):
                        del os.environ[key]
            # EXL3 uses spawn. Its workers must install hooks themselves
            # after reservation and before importing the compiler.
            if not args.record_exl3_inputs:
                recording = start_recording(args.stage_dir, fp8=args.record_fp8_inputs)
        if args.family == 'dense':
            import export_b12x_dsv4_aot as exporter
            print(f'[aot] compiling {args.program}', file=sys.stderr, flush=True)
            try:
                exporter.main(argv=[*build_args, '--capability', '120',
                                    '--compile-dense-program', str(args.verify_metadata), args.program,
                                    '--output-dir', str(args.stage_dir / 'package')],
                              predicted=predicted, recording=recording)
            finally:
                if recording is not None:
                    recording.close()
            return
        if args.family == 'fp8':
            import package_fp8_moe_aot as package
        else:
            import package_exl3_aot as package
        sys.argv = [package.__file__, 'build', *build_args, '--role', args.role,
                    '--verify-metadata', str(args.verify_metadata),
                    '--build-dir', str(args.stage_dir / 'build'),
                    '--output', str(args.stage_dir / 'package')]
        # Keep the validated snapshot through publication even if the
        # admission file changes while waiting for a slot.
        if args.record_fp8_inputs:
            try:
                package.main(predicted=predicted, recording=recording)
            finally:
                recording.close()
        elif args.record_exl3_inputs:
            package.main(predicted=predicted, record_inputs=True)
        else:
            package.main(predicted=predicted)


if __name__ == '__main__':
    main()
