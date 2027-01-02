"""Exercise the lazy compiler's CPU admission and package dispatch."""
import fcntl
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python/tools/aot'))
import cuteafd_aot_compile as compiler  # noqa: E402
from test_glmf_wide_decode_export import exporter  # noqa: E402,F401

jobs = compiler.jobs
GIB = 1 << 30


@pytest.fixture
def slots(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 128 * GIB)
    monkeypatch.setattr(compiler, 'performance_cores', lambda role: 20)
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 32 * GIB)
    with patch.dict(os.environ, {'CUTEAFD_EXPORT_HOST_SLOT_DIR': str(tmp_path)}, clear=True):
        yield tmp_path


def test_performance_cores_in_cpuset(tmp_path, monkeypatch):
    monkeypatch.setattr(os, 'sched_getaffinity', lambda _: {0, 2, 3})
    assert compiler.performance_cores('spark', tmp_path) == 3
    for cpu, value in enumerate([2, 4, 3, 3]):
        root = tmp_path / f'cpu{cpu}/cpufreq'
        root.mkdir(parents=True)
        (root / 'cpuinfo_max_freq').write_text(str(value))
    assert compiler.performance_cores('spark', tmp_path) == 2
    assert compiler.performance_cores('coordinator', tmp_path) == 3


@pytest.mark.parametrize('gib,limit,expected', [(12, 100, 4), (32, 100, 10), (90, 100, 20), (90, 3, 3)])
def test_lazy_worker_limits(slots, monkeypatch, gib, limit, expected):
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: gib * GIB)
    os.environ.update(CUTEAFD_EXPORT_HOST_WORKERS='200', CUTEAFD_EXPORT_JOBS=str(limit))
    assert compiler.configure_workers('spark') == expected
    assert jobs.host_worker_cap() == jobs.export_jobs() == expected


def test_low_memory_spark_refused_coordinator_admitted(slots, monkeypatch):
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 32 * GIB - 1)
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 32 * GIB - 1)
    with pytest.raises(RuntimeError, match='SM121.*32 GiB'):
        compiler.configure_workers('spark')
    assert compiler.configure_workers('coordinator') == 10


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
    metadata.write_text('{}')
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
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 5 * GIB)
    called = []

    configure = compiler.configure_workers

    def replace_prediction(role):
        metadata.write_text('{"changed": true}')
        return configure(role)

    monkeypatch.setattr(compiler, 'configure_workers', replace_prediction)

    def dispatch(**kwargs):
        assert kwargs == {'predicted': {}}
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
    metadata.write_text('{}')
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
    sentinel = stage / 'previous'
    sentinel.touch()
    with pytest.raises(FileExistsError):
        compiler.main()
    assert sentinel.exists()
    assert not list(slots.glob('*.lock'))


def test_build_slots_do_not_use_lazy_memory_floor(slots, monkeypatch):
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: 0)
    os.environ.update(CUTEAFD_EXPORT_SLOT_DIR=str(slots), CUTEAFD_EXPORT_JOBS='2')
    with jobs.export_slot():
        assert jobs.export_jobs() == 2


@pytest.mark.parametrize('gib,expected', [(32, 1), (37, 1), (38, 2), (55, 7)])
def test_spark_reserves_floor_for_waiting_workers(slots, monkeypatch, gib, expected):
    monkeypatch.setattr(jobs, 'mem_available_bytes', lambda _: gib * GIB)
    assert compiler.configure_workers('spark') == expected


@pytest.mark.parametrize('key', ['CUTEAFD_EXPORT_HOST_WORKERS', 'CUTEAFD_EXPORT_JOBS'])
@pytest.mark.parametrize('value', ['0', '-2', 'abc', ''])
def test_invalid_worker_caps(slots, key, value):
    os.environ[key] = value
    with pytest.raises(ValueError, match=key):
        compiler.configure_workers('coordinator')


def test_host_limit_and_minimum_memory(slots, monkeypatch):
    os.environ.update(CUTEAFD_EXPORT_JOBS='20', CUTEAFD_EXPORT_HOST_WORKERS='4')
    assert compiler.configure_workers('coordinator') == 4
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 3 * GIB)
    assert compiler.configure_workers('coordinator') == 1
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 3 * GIB - 1)
    with pytest.raises(RuntimeError, match='3072 MiB'):
        compiler.configure_workers('coordinator')


@pytest.mark.parametrize('role', ['spark', 'coordinator'])
def test_recheck_cgroup_after_wait(slots, monkeypatch, role):
    compiler.configure_workers(role)
    monkeypatch.setattr(jobs, 'host_allocatable_memory', lambda: 3 * GIB - 1)
    with pytest.raises(RuntimeError, match='3072 MiB'):
        with jobs.export_slot():
            pytest.fail('insufficient cgroup headroom')
    with (slots / '0.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.fixture
def invocation(slots, monkeypatch):
    monkeypatch.delitem(sys.modules, 'torch', raising=False)
    metadata = slots / 'stage-a.json'
    metadata.write_text('{}')
    stage = slots / 'private'
    monkeypatch.setattr(sys, 'argv', ['compile', 'fp8', '--role', 'coordinator',
                                     '--stage-dir', str(stage), '--verify-metadata', str(metadata)])
    return stage, metadata


@pytest.mark.parametrize('flag', [
    '--', '--output', '--out=elsewhere', '--build-dir', '--b=build', '--metadata-only',
    '--met', '--compare-package', '--compare=x', '--role=spark', '--rol=spark',
    '--stage-dir=x', '--verify-metadata=x', '--ver=x', '--run=x', '--runtime=x',
])
def test_forbidden_args_before_side_effects(invocation, flag, capsys):
    stage, _ = invocation
    sys.argv.extend(['--runtime', 'lib.so', flag])
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert 'forbidden' in capsys.readouterr().err
    assert not stage.exists() and 'CUTEAFD_EXPORT_HOST_CLASS' not in os.environ


@pytest.mark.parametrize('contents', ['{', 'null', '[]', '42', '{"x": NaN}'])
def test_metadata_must_be_object(invocation, contents, capsys):
    stage, metadata = invocation
    metadata.write_text(contents)
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert 'Stage A metadata' in capsys.readouterr().err
    assert not stage.exists()


def test_torch_loaded_refused(invocation, monkeypatch, capsys):
    stage, _ = invocation
    monkeypatch.setitem(sys.modules, 'torch', object())
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert 'Torch' in capsys.readouterr().err
    assert not stage.exists()


@pytest.mark.parametrize('cancel', [False, True])
def test_failure_cleans_private_stage_and_releases_slot(invocation, monkeypatch, cancel):
    import package_fp8_moe_aot as package
    stage, _ = invocation
    original = signal.getsignal(signal.SIGTERM)

    def fail(**kwargs):
        (stage / 'incomplete').touch()
        if cancel:
            try:
                signal.raise_signal(signal.SIGTERM)
            finally:
                assert signal.getsignal(signal.SIGTERM) == signal.SIG_IGN
                signal.raise_signal(signal.SIGTERM)
        raise RuntimeError('failed')

    monkeypatch.setattr(package, 'main', fail)
    with pytest.raises(SystemExit if cancel else RuntimeError, match='143' if cancel else 'failed'):
        compiler.main()
    assert signal.getsignal(signal.SIGTERM) == original
    assert not stage.exists()
    with (stage.parent / '0.lock').open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_cleanup_leaves_replacement_stage_untouched(invocation, monkeypatch):
    stage, _ = invocation

    def replace(*args):
        stage.rename(stage.with_name('moved'))
        stage.mkdir()
        raise RuntimeError('replaced')

    monkeypatch.setattr(compiler, 'dispatch', replace)
    with pytest.raises(RuntimeError, match='replaced'):
        compiler.main()
    assert stage.is_dir()


@pytest.mark.parametrize('extra', [
    ['--output-dir=outside'], ['--output-d', 'outside'], ['--compile-dense', 'other.json', 'other'],
    ['--runtime=rt.so'], ['--run', 'rt.so'], ['--allow-nondeterministic-dsa-topk'], ['--allow'],
    ['--record-dense-inputs', '--record-dense-inputs'],
    ['--program=other'], ['--capability=121'], ['--cap=121'], ['--only=suffix'], ['--metadata-only'],
])
def test_dense_owns_selection_target_and_stage(invocation, extra, capsys):
    stage, _ = invocation
    sys.argv[1] = 'dense'
    sys.argv.extend(['--program', 'name', *extra])
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert 'forbidden' in capsys.readouterr().err
    assert not stage.exists() and not list(stage.parent.glob('*.lock'))


@pytest.mark.parametrize('role,extra,error', [
    ('coordinator', [], 'requires'),
    ('spark', ['--program', 'name'], 'requires'),
    ('coordinator', ['--program', 'name'], 'offline'),
])
def test_dense_admission_before_slot(invocation, monkeypatch, capsys, role, extra, error):
    stage, _ = invocation
    sys.argv[1] = 'dense'
    sys.argv[3] = role
    sys.argv.extend(extra)
    monkeypatch.setenv('CUTEAFD_AOT_OFFLINE', '1')
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert error in capsys.readouterr().err
    assert not stage.exists() and not list(stage.parent.glob('*.lock'))


@pytest.mark.parametrize('family', ['fp8', 'exl3'])
@pytest.mark.parametrize('extra', [['--program', 'name'], ['--record-dense-inputs']])
def test_program_is_dense_only(invocation, family, extra, capsys):
    stage, _ = invocation
    sys.argv[1] = family
    sys.argv.extend(extra)
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert f'{extra[0]} requires dense' in capsys.readouterr().err
    assert not stage.exists() and not list(stage.parent.glob('*.lock'))


@pytest.mark.parametrize('fail', [False, True])
def test_dense_dispatch(invocation, monkeypatch, exporter, fail):  # noqa: F811
    stage, metadata = invocation
    sys.argv[1] = 'dense'
    worklist = ['--geometry', 'dense_trellis_k6', '--dense-trellis-families', 'glimmer']
    sys.argv.extend(['--program', 'name', *worklist])
    monkeypatch.setenv('CUTEAFD_EXPORT_JOBS', '1')
    monkeypatch.setitem(sys.modules, 'export_b12x_dsv4_aot', exporter)
    configure = compiler.configure_workers

    def replace_prediction(role):
        metadata.unlink()
        return configure(role)

    monkeypatch.setattr(compiler, 'configure_workers', replace_prediction)
    slot = stage.parent / '0.lock'

    def check_export(*, argv, predicted, recording):
        assert recording is None
        assert predicted == {} and not metadata.exists()
        assert argv == [*worklist, '--capability', '120', '--compile-dense-program', str(metadata),
                        'name', '--output-dir', str(stage / 'package')]
        assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['NVIDIA_VISIBLE_DEVICES'] == 'void'
        with slot.open() as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (stage / 'package').mkdir()
        if fail:
            raise ValueError('metadata mismatch')

    monkeypatch.setattr(exporter, 'main', check_export)
    if fail:
        with pytest.raises(ValueError, match='metadata mismatch'):
            compiler.main()
        assert not stage.exists()
    else:
        compiler.main()
        assert (stage / 'package').is_dir()
    with slot.open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.parametrize('fail', [False, True])
def test_dense_recording_dispatch_and_cleanup(invocation, monkeypatch, exporter, fail):  # noqa: F811
    import _export_cache as cache
    stage, _ = invocation
    sys.argv[1] = 'dense'
    sys.argv.extend(['--program', 'name', '--record-dense-inputs'])
    for name in ('b12x', 'export_b12x_dsv4_aot'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    inherited = ('CUTEAFD_EXPORT_CACHE', 'CUTEAFD_EXPORT_CACHE_OUTPUTS', cache.READS_ENV)
    for key in inherited:
        monkeypatch.setenv(key, 'must-be-removed')
    monkeypatch.setattr(cache, 'ACTIVE', None)
    monkeypatch.setattr(cache, 'install_dynamic_import_record', lambda: None)
    monkeypatch.setattr(cache, 'install_bookkeeping_pauses', lambda: None)

    def install(recorder):
        assert not any(key in os.environ for key in inherited)
        recorder.active = True
        monkeypatch.setattr(cache, 'ACTIVE', recorder)
        monkeypatch.setitem(sys.modules, 'export_b12x_dsv4_aot', exporter)

    def export(*, argv, predicted, recording):
        assert recording.enabled and recording.store is None and recording.recorder is cache.ACTIVE
        assert '--record-dense-inputs' not in argv
        (stage / 'package').mkdir()
        (stage / 'inputs.json').write_text('{}')
        if fail:
            raise RuntimeError('late failure')

    monkeypatch.setattr(cache.SingleProcessRecorder, 'install', install)
    monkeypatch.setattr(exporter, 'main', export)
    if fail:
        with pytest.raises(RuntimeError, match='late failure'):
            compiler.main()
        assert not stage.exists()
    else:
        compiler.main()
        assert (stage / 'inputs.json').is_file()


@pytest.mark.parametrize('family', ['exl3', 'dense', 'fp8'])
@pytest.mark.parametrize('owner', ['fp8', 'exl3'])
def test_expert_recording_switch_is_owned(invocation, family, owner, capsys):
    stage, _ = invocation
    sys.argv[1] = family
    option = f'--record-{owner}-inputs'
    sys.argv.append(option)
    if family == owner:
        sys.argv.append(option)
    with pytest.raises(SystemExit, match='2'):
        compiler.main()
    assert option in capsys.readouterr().err
    assert not stage.exists() and not list(stage.parent.glob('*.lock'))


def test_exl3_worker_installs_hooks_before_compiler_imports(slots, monkeypatch):
    import builtins
    from types import SimpleNamespace
    import _export_cache as cache
    import package_exl3_aot as package

    events = []
    monkeypatch.setattr(package, '_WORKER_PROGRAM_CACHE', None)
    monkeypatch.setattr(cache.SingleProcessRecorder, 'install', lambda self: events.append('record'))
    monkeypatch.setattr(cache, 'install_dynamic_import_record', lambda: events.append('imports'))
    monkeypatch.setattr(cache, 'install_bookkeeping_pauses', lambda: events.append('pauses'))
    monkeypatch.setattr(cache, 'ProgramCache', lambda *a, **kw: object())
    monkeypatch.setattr(package, '_pinned_sparkinfer_module', lambda: events.append('pin'))
    original = builtins.__import__

    def observe(name, *args, **kwargs):
        if name == 'b12x._lib.aot_target':
            events.append('b12x')
            return SimpleNamespace(describe_target=None)
        if name == 'torch':
            raise RuntimeError('stopped before Torch import')
        return original(name, *args, **kwargs)

    args = SimpleNamespace(record_inputs=True, build_dir=slots / 'build')
    monkeypatch.setattr(builtins, '__import__', observe)
    with pytest.raises(RuntimeError, match='stopped before Torch import'):
        package.compile_variant((args, (12, 0), slots, 2304, 384, 1, 6, 'bf16', {}))
    assert events == ['record', 'imports', 'pauses', 'pin', 'b12x']


def test_exl3_dispatch_removes_serving_environment_before_spawn(invocation, monkeypatch):
    import builtins
    from types import SimpleNamespace
    import _export_cache as cache

    sys.argv[1] = 'exl3'
    sys.argv.append('--record-exl3-inputs')
    monkeypatch.setattr(cache, 'ACTIVE', None)
    for name in ('b12x', 'package_exl3_aot'):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv('CUTEAFD_ENGINE_COMMIT', 'serving-only')
    monkeypatch.setenv('CUTEAFD_ROLE', 'coordinator')
    original = builtins.__import__
    calls = []

    def observe(name, *args, **kwargs):
        if name == 'package_exl3_aot':
            assert 'CUTEAFD_ENGINE_COMMIT' not in os.environ
            assert os.environ['CUTEAFD_ROLE'] == 'coordinator'
            return SimpleNamespace(__file__=name, main=lambda **kw: calls.append(kw))
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', observe)
    compiler.main()
    assert calls == [{'predicted': {}, 'record_inputs': True}]


def test_installed_exl3_prediction_holds_a_slot_before_export(slots, monkeypatch):
    import package_exl3_aot as package

    monkeypatch.setattr(sys, "argv", ["package_exl3_aot.py", "build", "--role", "coordinator",
                                     "--metadata-only", "--installed-prediction", "--output", str(slots / "plan")])
    calls = []

    def predict(args):
        assert args.metadata_only
        with (slots / "0.lock").open() as handle, pytest.raises(BlockingIOError):
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        calls.append(args.output)

    monkeypatch.setattr(package, "build", predict)
    package.main()
    assert calls == [slots / "plan"]
    with (slots / "0.lock").open() as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
