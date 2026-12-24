"""CPU-only coverage of Spark timing, including the sealed-arm scheduler."""
import contextlib
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace

import pytest


def load(name):
    path = Path(__file__).resolve().parents[1] / 'bench' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


golden = load('golden-run')
hy4f = load('hy4f-sm121-decode')
timing = golden.spark_timing


def test_effective_affinity(monkeypatch):
    pinned = []
    monkeypatch.setattr(timing.os, 'sched_setaffinity', lambda pid, cores: pinned.append((pid, cores)))
    monkeypatch.setattr(timing.os, 'sched_getaffinity', lambda pid: pinned[-1][1])
    expected = [5, 6, 7, 8, 9, 15, 16, 17, 18, 19]
    assert timing.pin_process() == expected
    assert pinned == [(0, set(expected))]
    monkeypatch.setattr(timing.os, 'sched_getaffinity', lambda pid: set(expected[:-1]))
    with pytest.raises(ValueError, match='affinity'):
        timing.pin_process()


@pytest.mark.parametrize('cores,success', [('5-9,15-19', True), ('5-9,15-18', False), ('0-19', False), ('', False)])
def test_container_readback_before_exec(tmp_path, cores, success):
    status = tmp_path / 'status'
    status.write_text(f'Cpus_allowed_list:\t{cores}\n')
    guard = timing.CONTAINER_CHECK.replace('/proc/self/status', str(status))
    run = subprocess.run(['bash', '-c', guard, 'spark-timing', 'echo', 'ran'], text=True, capture_output=True)
    assert run.returncode == (0 if success else 87)
    assert run.stdout.strip() == ('ran' if success else '')


def sample(host='kakapo', available=100 << 30, cached=False):
    return dict(host=host, bytes=available, cached=cached, boot_id='boot', age_seconds=0, carveout_bytes=2 << 30)


def test_charge_limits_per_host(monkeypatch):
    rows = [sample(host='rhea'), sample(host='moa')]
    checks = golden.timed_memory(['rhea', 'moa'], [[102 << 30], [99 << 30]], rows)
    assert len(checks) == 2
    monkeypatch.setattr(golden.spark_plan, 'sample', lambda *_: [sample()])
    with pytest.raises(ValueError, match='concurrent limits'):
        golden.timed_memory(['kakapo'], [[26 << 30, 25 << 30, 25 << 30, 25 << 30]])
    monkeypatch.setattr(golden.spark_plan, 'sample', lambda *_: [sample(cached=True)])
    with pytest.raises(ValueError, match='fresh idle'):
        golden.timed_memory(['kakapo'], [[1]])


@pytest.mark.parametrize('timed', [True, False])
def test_experts_only_not_rtx_coordinator(timed, monkeypatch):
    monkeypatch.setattr(golden.cards, 'cdi_gpu_args', lambda _: [])
    sparks = dict(hosts=['moa'], peers_csv='peer', port=123, ready_timeout=123, args=[], env={}, layers=[],
                  core_view_args={'a': []})
    state = dict(sparks=sparks, mode='command', hub='/hub', snapshot_container='/snapshot', task='t', gpus=[0],
                 serving_args=[], timeout=10, timing=timed, extra_mounts=[])
    slot = dict(root='/slot', artifacts={}, variants={}, packages={}, snapshot='/snapshot', hub='/hub',
                serving_args=[], image_id='img', spark_policy=[], worker_budget_bytes=1)
    worker = golden.worker_command(state, 'a', 0, slot)
    coord, _ = golden.docker_command(state, 'a', dict(env={}), slot, '/output', ['test'])
    assert ('--cpuset-cpus' in worker) == timed
    assert (timing.CONTAINER_CHECK in worker) == timed
    assert '--cpuset-cpus' not in coord and timing.CONTAINER_CHECK not in coord


@pytest.fixture
def session(tmp_path, monkeypatch):
    (tmp_path / 'config.json').write_text('{}')
    monkeypatch.setenv('CUTEAFD_BUILD_ROOT', str(tmp_path))
    monkeypatch.setenv('CUTEAFD_DEV_MEMORY', '16g')
    monkeypatch.delenv('CUTEAFD_HW_LOCKS_HELD', raising=False)
    leases = []
    launches = []
    root = tmp_path / 'session/golden'

    def hold(*args, **kwargs):
        leases.append(kwargs['exclusive'])
        return contextlib.nullcontext()

    def slot(state, name, arm):
        return dict(root='/slot', artifacts={}, variants={}, packages={}, snapshot='/snapshot', hub='/hub',
                    serving_args=[], image_id='img', image='image', sealed_image_id='img', seal_sha256=arm['slot'],
                    seccomp='/seccomp', gpu='GB10', compute_cap='12.1', stats={}, native_test=None, toolchain='tool',
                    source_manifest_sha256='src', artifact_manifest_sha256='art', scratch='/scratch')

    outputs = {'base': '100', 'entry': '90', 'base-check': '100.3'}

    def launch(argv, stdout, **kwargs):
        cmd = shlex.split(argv[-1])
        launches.append(cmd)
        name = cmd[cmd.index('--name') + 1].removeprefix('golden-session-')
        stdout.write(f'SPARK_TIMING_TOTAL={outputs[name]}\n')
        return SimpleNamespace(wait=lambda timeout: 0, poll=lambda: 0)

    monkeypatch.setattr(golden, 'check_sm121', slot)
    monkeypatch.setattr(golden.hwlock, 'hold', hold)
    monkeypatch.setattr(golden.spark_plan, 'sample', lambda *_: [sample()])
    monkeypatch.setattr(golden, 'ssh', lambda *args, **kwargs: None)
    monkeypatch.setattr(golden, 'teardown_worker', lambda *_: None)
    monkeypatch.setattr(golden, 'copy_back', lambda *_: None)
    monkeypatch.setattr(golden.subprocess, 'Popen', launch)
    common = ['--task', 'session', '--family', 'hy4f', '--model', str(tmp_path), '--sm121-host', 'kakapo',
              '--arm', 'entry=inst:cand', '--arm', 'base=inst:ref', '--arm-env', 'base:FLAG=on',
              '--arm-arg', 'base:--variant=base', '--command']
    args = ['--spark-timing', 'base', '--sm121-cuda-bytes', str(20 << 30), '--sm121-cuda-bytes', str(30 << 30)]
    return SimpleNamespace(root=root, leases=leases, launches=launches, outputs=outputs, timed=args,
                           run=lambda *extra: golden.main([*common, *extra, '--', 'bench']))


def test_unmeasured_session_unchanged(session):
    assert session.run() == 0
    assert session.leases == [False] and len(session.launches) == 2
    assert all('--cpuset-cpus' not in cmd and timing.CONTAINER_CHECK not in cmd for cmd in session.launches)
    assert not (session.root / 'spark-timing.json').exists()


def test_timed_session_brackets_entry_and_preserves_base(session):
    assert session.run(*session.timed, '--repeats', '2') == 0
    assert session.leases == [True]
    plan = json.loads((session.root / 'plan.json').read_text())
    assert [n for n, _ in plan['order']] == ['base', 'entry', 'base-check', 'base-check', 'entry', 'base']
    for cmd in session.launches:
        assert cmd[cmd.index('--cpuset-cpus') + 1] == '5-9,15-19' and timing.CONTAINER_CHECK in cmd
    for arm in ('base', 'base-check'):
        rec = json.loads((session.root / arm / 'r1/argv.json').read_text())
        assert rec['arm_env'] == {'FLAG': 'on'} and rec['golden'] == ['bench', '--variant=base']
        assert rec['slot'] == 'inst:ref' and rec['timing_memory'][0]['total_bytes'] == 66 << 30
    verdict = json.loads((session.root / 'spark-timing.json').read_text())
    assert verdict['valid'] and len(verdict['checks']) == 2


@pytest.mark.parametrize('value', ['100.31', '99', 'NaN', 'inf', '0', '1\nSPARK_TIMING_TOTAL=1', ''])
def test_unstable_or_invalid_timing_fails_closed(session, value):
    session.outputs['base-check'] = value
    assert session.run(*session.timed) == 1
    assert 'INCONCLUSIVE' in (session.root / 'summary.md').read_text()


def test_over_budget_refuses_before_container(session):
    assert session.run(*session.timed, '--sm121-cuda-bytes', str(35 << 30)) != 0
    assert not session.launches


def test_reject_missing_budget_or_conflicting_alias(session):
    assert session.run('--spark-timing', 'base') == 2
    assert session.run(*session.timed, '--arm', 'base-check=inst:other') == 2
    assert session.run(*session.timed, '--spark-timing-regex', 'empty') == 2
    assert not session.leases


def test_graph_warmup_immediately_precedes_samples():
    events = []
    graph = lambda name: SimpleNamespace(replay=lambda: events.append(name))
    cuda = SimpleNamespace(Event=lambda **_: SimpleNamespace(record=lambda: events.append('event'),
                                                            elapsed_time=lambda end: 1.0),
                           synchronize=lambda: events.append('sync'))
    flush = SimpleNamespace(fill_=lambda i: events.append('flush'))
    times = hy4f.time_pair([graph('b'), graph('c')], flush, cuda)
    assert times == dict(base=1000, base_check=1000, candidate=1000)
    assert events.count('b') == 2 * events.count('c') == 12 * 17
    for i in range(0, len(events), 66):
        arm = events[i]
        assert events[i:i+66] == [arm] + ['flush', 'event', arm, 'event'] * 16 + ['sync']


def test_base_seal_mismatch_invalidates_session(session, monkeypatch):
    original = golden.check_sm121

    def mismatched(state, name, arm):
        slot = original(state, name, arm)
        if name == 'base-check':
            slot['seal_sha256'] = 'different'
        return slot

    monkeypatch.setattr(golden, 'check_sm121', mismatched)
    assert session.run(*session.timed) == 1
    assert 'different sealed artifacts' in (session.root / 'summary.md').read_text()


def test_hy4f_screen_requires_stable_base(capsys):
    rows = [dict(baseline_us=100, base_check_us=t, candidate_us=80) for t in (99, 101)]
    hy4f.report(rows, {})
    assert '"screen": "advance"' in capsys.readouterr().out
    rows[0]['base_check_us'] = 100
    with pytest.raises(SystemExit) as exc:
        hy4f.report(rows, {})
    assert exc.value.code != 0
    report = capsys.readouterr().out
    assert '"screen": "inconclusive"' in report and 'speedup' not in report


def test_pin_error_reports_expected_affinity(monkeypatch):
    def denied(*args):
        raise PermissionError('denied')

    monkeypatch.setattr(timing.os, 'sched_setaffinity', denied)
    with pytest.raises(ValueError, match='5-9,15-19') as error:
        timing.pin_process()
    assert isinstance(error.value.__cause__, PermissionError)


@pytest.mark.parametrize('issue', ['no-ticket', 'shared', 'wrong-ticket', 'partial', 'unrelated', 'no-gpu', None])
def test_timed_lease_must_be_exclusive_and_ours(session, monkeypatch, issue):
    monkeypatch.setenv('CUTEAFD_HW_LOCKS_HELD', 'kakapo,kakapo-gpu')
    # Deterministic even if pytest is a direct child of the container init.
    monkeypatch.setattr(golden.os, 'getppid', golden.os.getpid)
    monkeypatch.delenv('PEERSWARM_RESOURCE_TICKET', raising=False)
    if issue != 'no-ticket':
        monkeypatch.setenv('PEERSWARM_RESOURCE_TICKET', '42')
    monkeypatch.setattr(golden.hwlock, 'peerswarm_bin', lambda: 'peerswarm')

    def status(argv, **kwargs):
        assert argv[-3:] == ['--json', 'resource', 'status']
        holder = dict(seq=42, exclusive=True, pid=golden.os.getppid())
        seed = dict(holder, slots=[0, 1, 2])
        if issue == 'shared':
            seed['exclusive'] = False
        elif issue == 'wrong-ticket':
            seed['seq'] = 43
        elif issue == 'partial':
            seed['slots'] = [0, 1]
        elif issue == 'unrelated':
            seed['pid'] = 0
        rows = [dict(name='kakapo', capacity=3, holders=[seed])]
        if issue != 'no-gpu':
            rows.append(dict(name='kakapo-gpu', capacity=1, holders=[dict(holder, slots=[0])]))
        return SimpleNamespace(stdout=json.dumps(dict(resources=rows)))

    monkeypatch.setattr(golden, 'run', status)
    assert session.run(*session.timed) == (2 if issue else 0)
    assert not session.leases
    assert len(session.launches) == (0 if issue else 3)
