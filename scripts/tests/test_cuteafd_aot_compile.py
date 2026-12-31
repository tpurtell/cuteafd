"""Exercise the lazy compiler's CPU admission and package dispatch."""
import fcntl
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python/tools/aot'))
import cuteafd_aot_compile as compiler  # noqa: E402

jobs = compiler.jobs
GIB = 1 << 30


@pytest.fixture
def slots(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 32 * GIB)
    monkeypatch.setattr(compiler, 'performance_cores', lambda: 20)
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 32 * GIB)
    with patch.dict(os.environ, {'CUTEAFD_EXPORT_HOST_SLOT_DIR': str(tmp_path)}, clear=True):
        yield tmp_path


def test_performance_cores_in_cpuset(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {0, 2, 3})
    assert compiler.performance_cores(tmp_path) == 3
    for cpu, value in enumerate([2, 4, 3, 3]):
        root = tmp_path / f'cpu{cpu}/cpufreq'
        root.mkdir(parents=True)
        (root / 'cpuinfo_max_freq').write_text(str(value))
    assert compiler.performance_cores(tmp_path) == 2


@pytest.mark.parametrize('gib,limit,expected', [(12, 100, 4), (32, 100, 10), (90, 100, 20), (90, 3, 3)])
def test_lazy_worker_limits(slots, monkeypatch, gib, limit, expected):
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: gib * GIB)
    os.environ.update(CUTEAFD_EXPORT_HOST_WORKERS='200', CUTEAFD_EXPORT_JOBS=str(limit))
    assert compiler.configure_workers('spark') == expected
    assert jobs.host_worker_cap() == jobs.export_jobs() == expected


def test_low_memory_spark_refused_coordinator_serial(slots, monkeypatch):
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 32 * GIB - 1)
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 32 * GIB - 1)
    with pytest.raises(RuntimeError, match='SM121.*32 GiB'):
        compiler.configure_workers('spark')
    assert compiler.configure_workers('coordinator') == 1


def test_memory_rechecked_after_wait_and_slot_released(slots, monkeypatch):
    compiler.configure_workers('spark')
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 31 * GIB)
    with pytest.raises(RuntimeError, match='SM121'):
        with jobs.export_slot():
            pytest.fail('must refuse before Torch import')
    with (slots / '0.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize('family', ['exl3', 'fp8'])
def test_lazy_build_dispatch(slots, monkeypatch, family):
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    metadata = slots / 'stage-a.json'
    metadata.touch()
    stage = slots / 'private'
    argv = ['compile', family, '--role', 'coordinator', '--stage-dir', str(stage),
            '--verify-metadata', str(metadata), '--cuda-include', 'inc', '--cuda-libdir', 'lib',
            '--runtime', 'rt', '--capacities', '16']
    if family == 'fp8':
        import package_fp8_moe_aot as package
        argv.extend(['--geometry', 'mimo', '--layouts', 'tp1'])
    else:
        import package_exl3_aot as package
        argv.extend(['--cuda-driver', 'cuda', '--cxx', 'c++'])
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 8 * GIB)
    called = []

    def dispatch():
        assert sys.argv[1] == 'build'
        assert stage.stat().st_mode & 0o777 == 0o700
        assert sys.argv[-4:] == ['--build-dir', str(stage / 'build'), '--output', str(stage / 'package')]
        assert sys.argv[-8:-4] == ['--role', 'coordinator', '--verify-metadata', str(metadata)]
        assert sys.argv[sys.argv.index('--capacities') + 1] == '16'
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        assert os.environ['NVIDIA_VISIBLE_DEVICES'] == 'void'
        assert jobs.export_jobs() == 1
        with (slots / '0.lock').open('a') as lock:
            if family == 'fp8':
                with pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                # EXL3's one worker must still be able to take the sole slot.
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        called.append(True)

    monkeypatch.setattr(package, 'main', dispatch)
    compiler.main()
    assert len(called) == 1
    with (slots / '0.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize('extra', [[], ['--verify-metadata', 'absent']])
def test_missing_stage_a_refuses_before_dispatch(slots, monkeypatch, extra, capsys):
    monkeypatch.setattr(sys, 'argv', ['compile', 'fp8', '--role', 'spark', '--stage-dir', str(slots / 'private'), *extra])
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert 'metadata' in capsys.readouterr().err
    assert not list(slots.glob('*.lock'))


def test_offline_and_preexisting_stage_refused(slots, monkeypatch, capsys):
    metadata = slots / 'stage-a.json'
    metadata.touch()
    stage = slots / 'private'
    monkeypatch.setattr(sys, 'argv', ['compile', 'fp8', '--role', 'spark',
                                     '--stage-dir', str(stage), '--verify-metadata', str(metadata)])
    os.environ['CUTEAFD_AOT_OFFLINE'] = '1'
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert 'offline' in capsys.readouterr().err
    assert not stage.exists()
    del os.environ['CUTEAFD_AOT_OFFLINE']
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    stage.mkdir()
    with pytest.raises(FileExistsError):
        compiler.main()
    assert not list(slots.glob('*.lock'))


def test_build_slots_do_not_use_lazy_memory_floor(slots, monkeypatch):
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 0)
    os.environ.update(CUTEAFD_EXPORT_SLOT_DIR=str(slots), CUTEAFD_EXPORT_JOBS='2')
    with jobs.export_slot():
        assert jobs.export_jobs() == 2
