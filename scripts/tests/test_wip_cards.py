import importlib.util
from http.client import IncompleteRead
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('wip_cards', ROOT / 'scripts/bench/wip-cards.py')
cards = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cards)
OBSERVER_GPU_UUIDS = cards.observer_gpu_uuids


REAL_LISTENING_PORTS = cards.listening_ports
REAL_CHECK_LAUNCHER_SUBMODULES = cards.check_launcher_submodules
REAL_SLOT_LAUNCHER = cards.slot_launcher
REAL_PREFLIGHT_DEPLOYMENT = cards.preflight_deployment


@pytest.fixture(autouse=True)
def no_stop_handlers(monkeypatch, tmp_path):
    """main() would install its stop handlers in the pytest process; tests that
    need a stop set cards.STOP themselves."""
    monkeypatch.setattr(cards, 'install_stop_handlers', lambda: None)
    monkeypatch.setitem(cards.STOP, 'signal', None)
    monkeypatch.setattr(cards, '_LIVE', {})
    # Tests must never enqueue against the shared cluster hardware queue.
    monkeypatch.setattr(cards.hwlock, 'LOCK_DIR', tmp_path / 'locks')
    # Nor read the live host's listening sockets: a real card serving a kit's fixed
    # ADDR port would fail every grant-time preflight. Guard tests stub `run` directly.
    monkeypatch.setattr(cards, 'listening_ports', lambda: set())
    # Nor inspect the launcher checkouts' submodules: most tests name placeholder
    # repos. test_uninitialized_arm_submodule_refuses_before_any_lock runs the real check.
    monkeypatch.setattr(cards, 'check_launcher_submodules', lambda *args: None)
    # Nor read sealed slots' source stamps: placeholder arms serve through --repo.
    # test_each_slot_arm_validates_against_its_own_launcher runs the real resolution.
    monkeypatch.setattr(cards, 'slot_launcher', lambda name, arm, repo, task, dry: (str(repo), cards.git_head(repo)))
    monkeypatch.delenv('CUTEAFD_HW_LOCKS_HELD', raising=False)
    monkeypatch.delenv('CUTEAFD_HW_GATE_TICKETS', raising=False)
    cards.bench_panels.cache_clear()
    monkeypatch.setattr(cards, 'observer_gpu_uuids', lambda devices: ','.join(f'GPU-host-{device}' for device in devices))
    monkeypatch.setattr(cards, 'preflight_deployment', lambda job, arm: {
        'speculator': job['entry']['set'].get('SPECULATOR', 'dspark').replace('auto', 'dspark'),
        'spark_roles': [dict(rank=i, experts=True, audio_encoder=bool((job.get('needs') or {}).get('audio')))
                        for i in range(len(job['entry'].get('sparks', [])))],
        'artifact_requirements': {'spark_packages': {}, 'spark_tp_role': (job.get('needs') or {}).get('tp_role')}})
    bin_dir = tmp_path / '.cuteafd-test-bin'
    bin_dir.mkdir(exist_ok=True)
    cuteafd_bin = bin_dir / 'cuteafd'
    fixture_path = ROOT / 'scripts/bench/fixtures/bench-panels-v1.json'
    cuteafd_bin.write_text(
        f'#!/usr/bin/env python3\nimport pathlib, sys\n'
        f'if sys.argv[1:] == ["bench", "panels", "--json"]:\n'
        f'    sys.stdout.write(pathlib.Path({str(fixture_path)!r}).read_text())\n'
        f'    raise SystemExit(0)\n'
        f'raise SystemExit(1)\n'
    )
    cuteafd_bin.chmod(0o755)
    monkeypatch.setenv('PATH', f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")


@pytest.fixture
def entry(tmp_path):
    base = tmp_path / 'model.config'
    base.write_text('MODEL_ID=test/model\nBENCH_SIMULATED=on\n')
    return dict(name='v41-min', family='deepseek_v41', config=str(base), gpus=[0], sparks=['ostrich', 'dodo', 'emu'], set={'SPARK_COUNT': '3', 'ADDR': '0.0.0.0:8500', 'EXPERT_PORT': '19600', 'API_KEY_FILE': '/foreign/key'}, source_matrix='kit')


def make(entry, tmp_path, arm='baseline', instance='test-base'):
    return cards.generate(entry, arm, dict(instance=instance, slot='s'), tmp_path, tmp_path / 'api-key', {}, set(), None, 1)


def test_console_observer_records_policy_stats(entry, tmp_path, monkeypatch):
    job = cards.generate(entry, 'candidate', dict(instance='policy-test', slot='s'),
                         tmp_path, tmp_path / 'key', {}, {'console'}, None, 1)
    stop = tmp_path / 'observer.stop'
    monkeypatch.setenv('CUTEAFD_SMOKE_STOP', str(stop))
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost:8500')
    calls = []

    def http(url, path, **kwargs):
        calls.append(path)
        if path == '/v1/stats':
            stop.touch()
            return {'draft_policy': {'policy': 'history', 'short_share': 0.125, 'head_skips': 2}}
        return {'type': 'snapshot'}

    monkeypatch.setattr(cards, 'http', http)
    monkeypatch.setattr(cards, 'console_frames', lambda *args: None)
    monkeypatch.setattr(cards.time, 'sleep', lambda _: None)
    cards.observe(job)
    record = json.loads((Path(job['state']) / 'policy-stats.jsonl').read_text())
    assert record['stats']['draft_policy'] == {'policy': 'history', 'short_share': 0.125, 'head_skips': 2}
    assert calls == ['/v1/console/snapshot', '/v1/stats']


def test_matrix_private_key_and_complete_lanes(entry, tmp_path):
    job = make(entry, tmp_path)
    matrix = json.loads((Path(job['state']) / 'matrix.json').read_text())
    e = matrix['entries'][0]
    assert 'BENCH_SIMULATED' not in e['set']
    assert 'BENCH_SIMULATED' not in Path(e['config']).read_text()
    assert e['set']['API_KEY_FILE'] == str(tmp_path / 'api-key')
    assert e['set']['ENABLE_BENCH'] == 'on'
    assert e['set']['SPARK_2_HOST'] == 'emu'
    assert e['set']['SPARK_2_LANE_A'] == '10.55.0.3'
    assert e['set']['SPARK_2_LANE_B'] == '10.55.1.3'
    assert e['set']['WIP_INSTANCE'] == 'test-base'
    assert e['run_args'] == ['--wip', 's']
    assert job['simulated']


def test_secondary_rail_only_for_v41(entry, tmp_path):
    # Only V4.1's launcher reads SPARK_i_LANE_B; other families reject unused keys.
    entry = dict(entry, name='glm-min', family='glm5')
    e = json.loads((Path(make(entry, tmp_path)['state']) / 'matrix.json').read_text())['entries'][0]
    assert e['set']['SPARK_2_LANE_A'] == '10.55.0.3'
    assert not any(key.endswith('_LANE_B') for key in e['set'])


@pytest.mark.parametrize('source', ['config', 'set', 'override'])
def test_glm_ring_expectation_is_observer_only(entry, tmp_path, source):
    entry['observer'] = dict(argv=['python3', 'ring-observer.py'], timeout_s=300)
    overrides = {}
    if source == 'config':
        with Path(entry['config']).open('a') as stream:
            stream.write('BENCH_EXPECT_GLM_RING=on\n')
    elif source == 'set':
        entry['set']['BENCH_EXPECT_GLM_RING'] = 'on'
    else:
        overrides['BENCH_EXPECT_GLM_RING'] = 'on'
    job = cards.generate(entry, 'candidate', dict(instance='ring-test', slot='s'),
                         tmp_path, tmp_path / 'key', overrides, set(), None, 1)
    generated = json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]
    assert 'BENCH_EXPECT_GLM_RING' not in generated['set']
    assert 'BENCH_EXPECT_GLM_RING' not in Path(generated['config']).read_text()
    assert generated['observer']['argv'] == ['env', 'BENCH_EXPECT_GLM_RING=on', 'python3', 'ring-observer.py']
    assert entry['observer']['argv'] == ['python3', 'ring-observer.py']


def test_glm_ring_expectation_requires_preserved_observer(entry, tmp_path):
    entry['set']['BENCH_EXPECT_GLM_RING'] = 'on'
    with pytest.raises(ValueError, match='requires an observer'):
        make(entry, tmp_path)
    entry['observer'] = dict(argv=['python3', 'ring-observer.py'])
    with pytest.raises(ValueError, match='probe replacement'):
        cards.generate(entry, 'candidate', dict(instance='ring-test', slot='s'),
                       tmp_path, tmp_path / 'key', {}, {'memory'}, None, 1)


def test_dense_candidate_cards_are_zero_spark_and_do_not_change_release_matrix():
    names = ['qwen35-9b-bf16-min', 'qwen38-27b-bf16-min']
    dense = json.loads((ROOT / 'scripts/tests/fixtures/matrix-dense-qwen.json').read_text())['entries']
    assert [card['name'] for card in dense] == names
    assert [cards.config(ROOT / 'scripts/bench/kits/gate' / card['config'])['MODEL_ID'] for card in dense] == [
        'Qwen/Qwen3.5-9B', 'Qwen/Qwen3.8-27B']
    for card in dense:
        values = cards.config(ROOT / 'scripts/bench/kits/gate' / card['config'])
        assert card['family'] == 'qwen3_5' and card['sparks'] == [] and card['gpus'] == [1]
        assert values['SPARK_COUNT'] == '0' and values['EXPERT_BACKEND'] == 'local'
        assert values['CONCURRENCY'] == '8' and values['POOL_TOKENS'] == 'auto'
        assert values['SPECULATOR'] == 'off' and values['VISION'] == values['AUDIO'] == 'off'
    release = json.loads((ROOT / 'scripts/bench/release-smoke.example.json').read_text())
    assert not set(names).intersection(card['name'] for card in release['entries'])


def test_key_file_created_private_and_never_printed(tmp_path, entry, monkeypatch, capsys):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'base=test:s', '--state', str(state), '--dry-run'])
    assert cards.main() == 0
    key = state / 'api-key'
    assert key.stat().st_mode & 0o777 == 0o600
    assert key.read_text().strip() not in capsys.readouterr().out


@pytest.mark.parametrize('dry', [False, True])
def test_build_only_builds_without_generating_or_launching_jobs(tmp_path, entry, monkeypatch, dry):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    calls = []

    def build(items, arms, selected, dest, task, dry_run, seed):
        calls.append((items, selected, dest, task, dry_run, seed))
        arms['base']['root'] = '/sealed/root'

    def forbidden(*args, **kwargs):
        pytest.fail('build-only must not generate or launch smoke jobs')

    monkeypatch.setattr(cards, 'build_arms', build)
    monkeypatch.setattr(cards, 'generate', forbidden)
    monkeypatch.setattr(cards, 'detached', forbidden)
    argv = ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
            '--arm', 'base=test:s', '--state', str(state), '--task', 'build-only',
            '--build', 'base=HEAD', '--build-only', '--seed-host', 'rhea',
            '--set', 'v41-min:SPARK_COUNT=4']
    monkeypatch.setattr(sys, 'argv', argv + (['--dry-run'] if dry else []))
    assert cards.main() == 0
    assert len(calls) == 1
    items, selected, dest, task, dry_run, seed = calls[0]
    # build_arms receives the ref already pinned to a commit (#315).
    assert (dest, task, dry_run, seed) == (state, 'build-only', dry, 'rhea')
    assert items == {'base': _real_head(cards.REPO)}
    assert selected[0]['set']['SPARK_COUNT'] == '4'
    assert len(selected[0]['sparks']) == 4
    plan = json.loads((state / 'plan.json').read_text())
    assert plan['jobs'] == [] and plan['arms']['base']['root'] == '/sealed/root'
    assert not (state / 'api-key').exists()


@pytest.mark.parametrize('extra', [[], ['--build', 'base=HEAD', '--cleanup']])
def test_build_only_requires_build_and_refuses_cleanup(tmp_path, entry, monkeypatch, extra):
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--arm', 'base=test:s', '--build-only', *extra])
    with pytest.raises(SystemExit) as error:
        cards.main()
    assert error.value.code == 2


def test_parallel_refuses_published_and_overlap(entry, tmp_path):
    a = make(entry, tmp_path)
    b_entry = {**entry, 'name': 'other', 'gpus': [1], 'sparks': ['rhea', 'moa'], 'set': {'SPARK_COUNT': '2', 'ADDR': '0.0.0.0:8501', 'EXPERT_PORT': '19601'}}
    b = make(b_entry, tmp_path, 'candidate', 'test-candidate')
    cards.parallel_safe([a, b], 2)
    a['metadata']['published'] = True
    with pytest.raises(ValueError, match='performance card'):
        cards.parallel_safe([a, b], 2)
    a['metadata'].pop('published')
    b['entry']['gpus'] = [0]
    with pytest.raises(ValueError, match='overlap'):
        cards.parallel_safe([a, b], 2)


def test_parallel_real_perf_refused(entry, tmp_path):
    job = make(entry, tmp_path)
    job['simulated'] = False
    with pytest.raises(ValueError, match='correctness-only'):
        cards.parallel_safe([job], 2)


def test_grouped_smoke_preferred_for_shared_arm(entry, tmp_path):
    a = make(entry, tmp_path)
    b = make({**entry, 'name': 'other'}, tmp_path)
    assert cards.smoke_groups([a, b], 2) == [[a, b]]
    b['arm'] = 'candidate'
    assert cards.smoke_groups([a, b], 2) == [[a], [b]]




def test_smoke_no_outer_lock_and_detached_numeric_exit(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    command = cards.smoke_command('/driver', ROOT, job)
    assert 'flock' not in command
    seen = []
    monkeypatch.setattr(subprocess, 'Popen', lambda cmd, **kw: seen.append((cmd, kw)))
    cards.detached(command, tmp_path / 'log', tmp_path / 'exit', {'CUTEAFD_API_KEY': 'secret'})
    cmd, kwargs = seen[0]
    assert cmd[0] == 'setsid'
    assert 'secret' not in str(cmd)
    assert cmd[1] == '--wait'
    assert 'printf' in cmd[4] and '$rc' in cmd[4]
    assert kwargs['env']['CUTEAFD_API_KEY'] == 'secret'


def test_stop_signal_reaches_detached_smoke_which_finishes_its_teardown(tmp_path, monkeypatch):
    import signal
    # A stand-in smoke that tears down for a moment on SIGTERM, then exits 143.
    smoke = [sys.executable, '-c', 'import pathlib,signal,sys,time\n'
             f'd=pathlib.Path({str(tmp_path)!r})\n'
             'def stop(*_):\n    time.sleep(0.5); (d/"torn-down").write_text(""); sys.exit(143)\n'
             'signal.signal(signal.SIGTERM, stop); (d/"ready").write_text("")\n'
             'while True: time.sleep(0.05)\n']
    process = cards.detached(smoke, tmp_path / 'driver.log', tmp_path / 'exit', dict(os.environ))
    end = time.time() + 10
    while not (tmp_path / 'ready').exists():
        assert time.time() < end and process.poll() is None
        time.sleep(0.02)
    # What the handler does on SIGTERM: forward to the smoke's process group,
    # whose bash wrapper must wait for smoke rather than exit first.
    cards.forward_stop(signal.SIGTERM)
    assert cards.wait_detached(process, grace=30) == 143
    assert (tmp_path / 'torn-down').exists()
    assert (tmp_path / 'exit').read_text().strip() == '143'
    assert cards.stopped_code() == 128 + signal.SIGTERM
    assert not cards._LIVE


def test_stopped_wip_cards_starts_no_further_job(entry, tmp_path, monkeypatch):
    import signal
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave', '--repeats', '1',
                                      '--arm', 'base=b:s', '--arm', 'cand=c:s', '--state', str(tmp_path / 'state'), '--binary', sys.executable])
    monkeypatch.setattr(cards, 'assert_absent', lambda job: None)
    monkeypatch.setattr(cards, 'binary_supports', lambda *args: None)
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps(dict(slot=arm['slot'], seal_sha256='seal', artifact_manifest_sha256='artifacts')))
    started = []
    def detached(cmd, log, exit_file, env):
        started.append(cmd)
        cards.STOP['signal'] = signal.SIGTERM  # the stop arrives while the first job runs
        exit_file.write_text('143\n')
        return SimpleNamespace(wait=lambda timeout=None: 143, pid=0)
    monkeypatch.setattr(cards, 'detached', detached)
    monkeypatch.setattr(cards, 'write_summary', lambda *args: None)
    assert cards.main() == 128 + signal.SIGTERM
    assert len(started) == 1


def test_prelaunch_foreign_container_refused(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    monkeypatch.setattr(cards, 'run', lambda cmd: SimpleNamespace(stdout='cuteafd-coordinator-' + job['entry']['set']['INSTANCE'] + '\n'))
    with pytest.raises(ValueError, match='foreign'):
        cards.assert_absent(job)


def test_prelaunch_bound_addr_port_refused(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    monkeypatch.setattr(cards, 'listening_ports', REAL_LISTENING_PORTS)
    port = int(cards.resolve_container_keys(job['entry'])['addr'].rpartition(':')[2])
    listening = f'LISTEN 0 128 0.0.0.0:{port} 0.0.0.0:*\n'
    monkeypatch.setattr(cards, 'run', lambda cmd: SimpleNamespace(stdout=listening if cmd[0] == 'ss' else ''))
    with pytest.raises(ValueError, match=f'ADDR port {port} is already bound'):
        cards.assert_port_free(job)


def test_prelaunch_free_addr_port_passes(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    monkeypatch.setattr(cards, 'listening_ports', REAL_LISTENING_PORTS)
    port = int(cards.resolve_container_keys(job['entry'])['addr'].rpartition(':')[2])
    other = f'LISTEN 0 128 0.0.0.0:{port + 1} 0.0.0.0:*\nLISTEN 0 128 [::]:22 [::]:*\n'
    monkeypatch.setattr(cards, 'run', lambda cmd: SimpleNamespace(stdout=other if cmd[0] == 'ss' else ''))
    cards.assert_port_free(job)


def test_container_absence_is_checked_at_grant_not_before_queuing(entry, tmp_path, monkeypatch):
    # A job may queue behind a running task that still holds a container of the same
    # name; refusing it up front wastes the queue slot. Absence is rechecked once
    # smoke holds the card's locks (the prelaunch hook).
    job = make(entry, tmp_path)
    arm = dict(instance='test-base', slot='s')
    sealed = json.dumps(dict(slot='s', seal_sha256='h', artifact_manifest_sha256='a'))
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: sealed)
    artifacts = cards.preflight_job(job, arm)
    assert artifacts['raptor'] == dict(slot='s', seal_sha256='h', artifact_manifest_sha256='a')
    name = 'cuteafd-coordinator-' + job['entry']['set']['INSTANCE']
    monkeypatch.setattr(cards, 'run', lambda cmd: SimpleNamespace(stdout=name + '\n'))
    with pytest.raises(ValueError, match='existing .*container'):
        cards.preflight_at_grant(job, arm)


def test_binary_defaults_to_the_arms_sealed_slot_binary(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'home')
    arm = dict(instance='test-base', slot='s')
    monkeypatch.setattr(cards.shutil, 'which', lambda name: None)
    with pytest.raises(ValueError, match='not on PATH'):
        cards.resolve_binary(None, arm)
    binary = tmp_path / 'home/Developer/cuteafd/peerswarm.state/caches/builds/wip-test-base/slots/s/coordinator/workspace/.cuteafd-wip/cuteafd'
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/bin/sh\n')
    assert cards.resolve_binary(None, arm) == str(binary)
    # An externally reused slot names its own instance for the same default.
    assert cards.resolve_binary(None, dict(arm, wip_instance='test-base')) == str(binary)
    monkeypatch.setattr(cards.shutil, 'which', lambda name: '/opt/bin/cuteafd')
    assert cards.resolve_binary(None, arm) == '/opt/bin/cuteafd'
    assert cards.resolve_binary('/built/cuteafd', arm) == '/built/cuteafd'
    monkeypatch.setattr(cards.shutil, 'which', lambda name: None)
    assert cards.resolve_binary(None, arm, dry=True) == 'cuteafd'
    with pytest.raises(ValueError, match='neither a file nor on PATH'):
        cards.resolve_binary('/no/such/cuteafd', arm)
    with pytest.raises(ValueError, match='release arm'):
        cards.resolve_binary(None, dict(instance='i', slot='s', release='v3.0.0'))
    with pytest.raises(ValueError, match='sealed slot has no binary'):
        cards.resolve_binary(None, dict(instance='unbuilt', slot='s'))


def test_slot_check_every_host_and_seal(monkeypatch):
    calls = []
    monkeypatch.setattr(cards, 'run', lambda cmd: calls.append(cmd) or SimpleNamespace(stdout='{}'))
    arm = dict(instance='test', slot='s')
    for host in ('raptor', 'rhea', 'moa'):
        cards.slot_check(arm, host)
    assert calls[1][:4] == ['ssh', '-o', 'BatchMode=yes', 'rhea']
    assert calls[2][:4] == ['ssh', '-o', 'BatchMode=yes', 'moa']
    assert all('FINGERPRINT' in str(c) and 'artifact_manifest_sha256' in str(c) for c in calls)
    monkeypatch.setattr(cards, 'run', lambda cmd: (_ for _ in ()).throw(subprocess.CalledProcessError(1, cmd, stderr='missing META')))
    with pytest.raises(ValueError, match='rhea: missing or unsealed'):
        cards.slot_check(arm, 'rhea')


@pytest.mark.parametrize('family,tag,count', [('glm5', 'glm', 4), ('glm5_flash', 'glmf', 2), ('qwen4', 'qwen4', 4)])
@pytest.mark.parametrize('declared_by', ['config', 'model'])
def test_matrix_nvfp4_required_spark_packages_are_in_build_set(entry, family, tag, count, declared_by, tmp_path, monkeypatch):
    values = {'SPARK_COUNT': str(count)}
    name = 'unlabelled-native-card'
    if declared_by == 'config':
        monkeypatch.setenv('HF_HOME', str(tmp_path))
        snap = tmp_path / 'hub/models--test--model/snapshots/rev'
        snap.mkdir(parents=True)
        (snap / 'config.json').write_text(json.dumps({'quantization_config': {'quant_method': 'modelopt', 'moe_quant_algo': 'NVFP4'}}))
        values['MODEL_REVISION'] = 'rev'
    else:
        values['MODEL_ID'] = 'nvidia/Model-NVFP4'
    matrix_entry = {**entry, 'name': name, 'family': family, 'set': values}
    build = cards.build_scopes([matrix_entry])
    built = set(build['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';'))
    assert f'{tag}={count}' in build['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'].split(';')
    # native/cmake/shared/fp8_moe.cmake expands nvfp4 to both historical
    # nvfp4 and mandatory all-row nvfp4a4 packages at supported TP layouts.
    cmake = (ROOT / 'native/cmake/shared/fp8_moe.cmake').read_text()
    assert tag + ':nvfp4' in built
    expansion = cmake.split('set(CUTEAFD_FP8_MOE_ENTRIES)\n', 1)[1].split(
        'foreach(entry IN LISTS CUTEAFD_FP8_MOE_ENTRIES)', 1)[0]
    script = tmp_path / 'expand.cmake'
    script.write_text(f'set(CUTEAFD_EXPERT_FAMILIES {tag}:nvfp4 step5:nvfp4)\n'
                      + expansion + '\nmessage("ENTRIES=${CUTEAFD_FP8_MOE_ENTRIES}")\n')
    result = subprocess.run(['cmake', '-P', str(script)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert f'ENTRIES={tag}:nvfp4;{tag}:nvfp4a4;step5:nvfp4\n' in result.stderr
    assert 'list(APPEND requested_layouts "tp${count}")' in cmake
    assert count in (2, 4)
    assert 'glmfdense:nvfp4' not in built


def test_build_stages_union_identical_scopes_and_no_outer_gpu_lock(entry, tmp_path, monkeypatch, capsys):
    other = {**entry, 'name': 'glmf-min', 'family': 'glm5_flash', 'sparks': ['rhea', 'moa'],
             'set': {'MODEL_ID': 'zai-org/GLM-5.3-Flash', 'SPARK_COUNT': '2'}}
    arms = cards.arms_from(['base=b:s', 'candidate=c:s'])
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'native-phase')
    # A revision whose wip.sh predates build slots keeps the outer build.lock.
    monkeypatch.setattr(cards, 'build_slot_capable', lambda rev: False)
    monkeypatch.setattr(cards, 'seed_option_capable', lambda rev: True)
    cards.build_arms({'base': 'HEAD', 'candidate': 'HEAD'}, arms, [entry, other], tmp_path, 'task', True)
    for arm in ('base', 'candidate'):
        cfg = cards.config(tmp_path / ('build-' + arm + '.config'))
        hosts = [cfg[f'SPARK_{i}_HOST'] for i in range(int(cfg['SPARK_COUNT']))]
        # The union's five serving hosts, padded to six ranks with a pool Spark; the
        # default seed (build-only kakapo) is wip.sh's WIP_SEED_HOST, never a rank (#117).
        assert set(hosts) == {'moa', 'rhea', 'ostrich', 'dodo', 'emu', 'kiwi'} and len(hosts) == 6
        assert cards.DEFAULT_SEED not in hosts
    output = capsys.readouterr().out
    assert output.count('identical build scopes') == 2
    assert 'resource exec --locks build' in output and 'gpu1.lock' not in output
    scopes = cards.build_scopes([entry])
    assert scopes['CUTEAFD_WIP_SPARK_TP_ROLES'] == 'tp3'
    assert 'CUTEAFD_WIP_EXPORT_LOCKS' not in scopes
    # Qwen has no Spark FP8 layout: its scope is the NVFP4 family (CMake adds the coordinator FP8 sibling).
    qwen = {**entry, 'name': 'qwen38-nvfp4-min', 'family': 'qwen4', 'sparks': [],
            'set': {'MODEL_ID': 'nvidia/Qwen3.8-Flash-Next-NVFP4', 'SPARK_COUNT': '0'}}
    built = cards.build_scopes([qwen, other])
    families = built['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';')
    # A 0-Spark card adds coordinator scopes only (per-card derivation).
    assert 'qwen4:nvfp4' not in families and 'glmf:fp8' in families
    coordinator = built['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'].split(';')
    assert 'qwen4:nvfp4' in coordinator and 'qwen4:fp8' not in coordinator
    nvfp4 = [{**entry, 'name': 'glm53-nvfp4-min', 'family': 'glm5',
              'set': {**entry['set'], 'MODEL_ID': 'nvidia/GLM-5.3-NVFP4'}},
             {**other, 'name': 'glmf-nvfp4-min', 'family': 'glm5_flash',
              'set': {**other['set'], 'MODEL_ID': 'nvidia/GLM-5.3-Flash-NVFP4'}}]
    scopes = cards.build_scopes(nvfp4)
    families = set(scopes['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';'))
    coordinator = set(scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'].split(';'))
    assert {'glm:nvfp4', 'glmf:nvfp4'} <= families
    assert 'glmfdense:nvfp4' not in families
    assert coordinator == families | {'glmfdense:nvfp4'}
    assert 'glm:fp8' not in families and 'glmf:fp8' not in families
    wip = (cards.REPO / 'wip.sh').read_text()
    coordinator_leg = wip.split('build_coordinator() {', 1)[1].split('build_expert() (', 1)[0]
    assert 'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES:-${CUTEAFD_WIP_EXPERT_FAMILIES:-}' in coordinator_leg
    expert_leg = wip.split('build_expert() (', 1)[1]
    assert 'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES' not in expert_leg


@pytest.mark.parametrize('name,tag,model', [
    ('v4-flash-min', 'dsv4f', 'deepseek-ai/DeepSeek-V4-Flash'),
    ('v4-pro-exl3-max', 'dsv4p', 'wrldsuksgo2mars/DeepSeek-V4-Pro-EXL3-K2-Core-K6'),
])
@pytest.mark.parametrize('gpus,override,wants_tp2', [([0], None, False), ([0, 1], None, True), ([0], '2', True), ([0, 1], '1', False)])
def test_v4_scopes_keep_full_experts_and_add_dual_rtx_halves(entry, name, tag, model, gpus, override, wants_tp2):
    values = {'MODEL_ID': model, 'SPARK_COUNT': '4'}
    if override is not None:
        values['RTX_GPUS'] = override
    scope = cards.build_scopes([{**entry, 'name': name, 'family': 'deepseek_v4', 'gpus': gpus, 'set': values}])
    families = set(scope['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';'))
    assert tag + ':rtx_backbone' in families
    assert (tag + ':rtx_tp2' in families) == wants_tp2
    assert tag + ':spark' in families


def test_seed_host_moves_the_build_seed_off_moa(entry, tmp_path, monkeypatch):
    arms = cards.arms_from(['base=b:s'])
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'native-phase')
    for separate in (False, True):
        monkeypatch.setattr(cards, 'seed_option_capable', lambda rev: separate)
        cards.build_arms({'base': 'HEAD'}, arms, [entry], tmp_path, 'task', True, 'rhea')
        cfg = cards.config(tmp_path / 'build-base.config')
        hosts = [cfg[f'SPARK_{i}_HOST'] for i in range(int(cfg['SPARK_COUNT']))]
        # Legacy wip.sh builds on SPARK_0_HOST; a separate seed is passed as WIP_SEED_HOST.
        assert (hosts[0] == 'rhea') == (not separate)
        assert set(entry['sparks']) <= set(hosts) and hosts.count('rhea') == (0 if separate else 1)


def test_legacy_build_lock_is_coarse_and_recorded(entry, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'legacy-full-build')
    monkeypatch.setattr(cards, 'toolchain_hash', lambda rev: '0123456789abcdef')
    arms = cards.arms_from(['base=b:s'])
    cards.build_arms({'base': 'old'}, arms, [entry], tmp_path, 'task', True)
    text = capsys.readouterr().out
    assert 'legacy arm: GPU lock held for the full build' in text
    assert 'resource exec --locks gpu1 --wait 1800' in text
    assert arms['base']['build_lock_mode'] == 'legacy-full-build'
    assert 'source-base' in text and 'cp ' not in text


def test_source_lock_capability_detection(monkeypatch):
    texts = iter(['CUDA_VISIBLE_DEVICES=', 'CUDA_VISIBLE_DEVICES=', 'CUTEAFD_WIP_EXPORT_LOCKS', 'CUTEAFD_WIP_EXPORT_LOCK_FILES', 'old', 'old'])
    monkeypatch.setattr(cards, 'run', lambda cmd: SimpleNamespace(stdout=next(texts)))
    assert cards.build_lock_mode('cpu') == 'cpu-export'
    assert cards.build_lock_mode('new') == 'native-phase'
    assert cards.build_lock_mode('old') == 'legacy-full-build'


def test_requested_panels_preflight_and_report(entry, tmp_path):
    bad = {**entry, 'profile': 'panels:decode,fidelity'}
    with pytest.raises(ValueError, match='unknown requested panel: decode'):
        make(bad, tmp_path)
    job = make({**entry, 'profile': 'panels:decode_content,fidelity'}, tmp_path)
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    (report_dir / 'report.json').write_text(json.dumps({'panels': [{'id': 'fidelity'}]}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed'
    assert 'decode_content' in row['error']
    (report_dir / 'report.json').write_text(json.dumps({'panels': [{'id': 'fidelity'}, {'id': 'decode_content'}]}))
    assert cards.summarize_job(job, 0)['status'] == 'pass'



@pytest.mark.parametrize('status', ['fail', 'failed'])
def test_failed_panel_fails_zero_exit_done_report(entry, tmp_path, status):
    job = make({**entry, 'profile': 'panels:shared_prefix', 'baseline': False}, tmp_path)
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    panel = {'id': 'shared_prefix', 'status': status, 'error': 'retained 32768 tokens C1: HTTP 400: empty assistant'}
    report = {'status': 'done', 'panels': [panel]}
    (report_dir / 'report.json').write_text(json.dumps(report))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and row['failure_kind'] == 'measurement'
    assert row['error'] == 'panel shared_prefix: ' + panel['error']
    panel.update(status='done', error=None)
    (report_dir / 'report.json').write_text(json.dumps(report))
    assert cards.summarize_job(job, 0)['status'] == 'pass'


def test_summary_reads_c8_from_the_concurrency_sweep(entry, tmp_path):
    job = make(entry, tmp_path)
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    card = {'decode': [{'content': 'code', 'tok_s': 48.0}], 'prefill': {'tok_s': 2700.0}, 'prefill_tail': {'tok_s': 2500.0},
            'concurrency': [{'width': 4, 'aggregate_tok_s': 70.0}, {'width': 8, 'aggregate_tok_s': 90.5},
                            {'width': 16, 'aggregate_tok_s': 114.0}]}
    (report_dir / 'report.json').write_text(json.dumps({'baseline': {'card': card}}))
    row = cards.summarize_job(job, 0)
    assert (row['C1'], row['C8'], row['8K'], row['8K w/tail']) == (48.0, 90.5, 2700.0, 2500.0)
    card['concurrency'] = [{'width': 4, 'aggregate_tok_s': 70.0}]
    (report_dir / 'report.json').write_text(json.dumps({'baseline': {'card': card}}))
    assert cards.summarize_job(job, 0)['C8'] is None


def test_summary_records_card_and_sweep_decode_prompt_identity(entry, tmp_path):
    job = make(entry, tmp_path)
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    card = {'decode_prompts': 'decode-fixed-v1', 'decode': [{'content': 'code', 'tok_s': 48.0, 'prompt_sha256': 'c1hash'},
            {'content': 'prose', 'tok_s': 40.0, 'prompt_sha256': 'prosehash'}],
            'concurrency': [{'width': 1, 'aggregate_tok_s': 48.0, 'prompt_sha256': 'c1hash'},
                            {'width': 8, 'aggregate_tok_s': 90.5, 'prompt_sha256': 'c8hash'}]}
    (report_dir / 'report.json').write_text(json.dumps({'baseline': {'card': card}}))
    row = cards.summarize_job(job, 0)
    assert row['prompt_identity'] == {'C1': 'c1hash', 'C8': 'c8hash'}
    assert row['decode_prompts'] == 'decode-fixed-v1'
    # A card from before fixed decode prompts records no identity at all.
    for rate in (*card['decode'], *card['concurrency']):
        rate.pop('prompt_sha256')
    card.pop('decode_prompts')
    (report_dir / 'report.json').write_text(json.dumps({'baseline': {'card': card}}))
    row = cards.summarize_job(job, 0)
    assert 'prompt_identity' not in row and 'decode_prompts' not in row
    # A client sweep's points carry their own timed-prompt hashes.
    state = tmp_path / 'sweep'
    (state / 'reports' / 'd').mkdir(parents=True)
    points = [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 200.0, 'prompt_sha256': 's1'},
              {'c': 8, 'phase': 'levels', 'aggregate_tok_s': 640.0, 'prompt_sha256': 's8'},
              {'c': 1, 'phase': 'post_load', 'aggregate_tok_s': 198.0, 'prompt_sha256': 'p1'},
              {'c': 1, 'phase': 'sustained', 'aggregate_tok_s': 150.0}]
    (state / 'reports' / 'd' / 'sweep.json').write_text(json.dumps({'decode_prompts': 'decode-fixed-v1', 'points': points, 'prefill': []}))
    sweep_job = dict(card='c', arm='a', repeat=1, simulated=False, state=str(state),
                     entry=dict(name='d', profile='panels:', levels=[1, 8], set={}, sparks=[]))
    row = cards.summarize_job(sweep_job, 0)
    assert row['status'] == 'pass', row.get('error')
    assert row['prompt_identity'] == {'sweep C1': 's1', 'sweep C8': 's8', 'post-load C1': 'p1'}
    assert row['decode_prompts'] == 'decode-fixed-v1'


def _retry_row(arm, repeat, windows):
    """A summary row whose sweep C1 point has one timed window per (selected attempt,
    value) in `windows`, through the real sweep.json extraction."""
    def attempts(selected, value):
        return [{'attempt': k, 'aggregate_tok_s': value if k == selected else value * 0.9, 'prompt_sha256': 'h',
                 'window_health': {'dirty': k < selected, 'dirty_reasons': ['cpu_psi>5.0%'] if k < selected else []}}
                for k in range(selected + 1)]
    values = [value for _, value in windows]
    if len(windows) == 1:
        selected, value = windows[0]
        point = {'c': 1, 'phase': 'levels', 'aggregate_tok_s': value, 'prompt_sha256': 'h',
                 'selected_attempt': selected, 'window_health': {'dirty': False}, 'attempts': attempts(selected, value)}
    else:
        point = {'c': 1, 'phase': 'levels', 'aggregate_tok_s': sorted(values)[len(values) // 2], 'prompt_sha256': 'h',
                 'level_repeats': len(windows), 'window_health': {'dirty': False},
                 'level_summary': {'total_windows': len(windows), 'clean_windows': len(windows)},
                 'windows': [{'window': i + 1, 'aggregate_tok_s': value, 'selected_attempt': selected,
                              'window_health': {'dirty': False}, 'attempts': attempts(selected, value)}
                             for i, (selected, value) in enumerate(windows)]}
    return dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, prompt_identity={'sweep C1': 'h'},
                **{'sweep C1': point['aggregate_tok_s']}, sweep_windows=cards.sweep_window_rows({'points': [point]}))


def test_summary_pairs_dirty_window_retries_on_matched_attempt_indices(tmp_path):
    # #383: a retry decodes into the cache its first attempt warmed. Attempt k pairs only with attempt k.
    rows = [_retry_row('base', 1, [(0, 100.0)]), _retry_row('cand', 1, [(0, 99.0)]),    # both clean first attempts
            _retry_row('base', 2, [(1, 104.0)]), _retry_row('cand', 2, [(0, 99.0)]),    # warm retry vs cold first: excluded
            _retry_row('base', 3, [(1, 103.0)]), _retry_row('cand', 3, [(1, 102.0)])]   # both retried once: k with k
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('sweep C1',))[1])
    assert c1['pairs'] == 2 and c1['asymmetric_retry_repeats'] == [2]
    assert c1['retry_attempt_windows'] == {'2': [dict(window=1, baseline_attempt=1, candidate_attempt=0, matched=False)]}
    assert c1['median_delta'] == pytest.approx(-1.0)
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert ('Asymmetric dirty-window retries (one arm retried a window the other did not; a retry decodes into a warm '
            'cache): only windows with the same attempt index in both arms are paired, and a repeat with none is left '
            'out of Paired %: c sweep C1 cand/base r2 (excluded r2)') in text


def test_matched_attempt_pair_keeps_only_symmetric_windows_of_a_level():
    base = _retry_row('base', 1, [(0, 100.0), (1, 130.0), (0, 102.0)])
    cand = _retry_row('cand', 1, [(0, 90.0), (0, 80.0), (0, 94.0)])
    # Window 2 is a warm retry against a cold first attempt; windows 1 and 3 pair on attempt 0.
    a, b, windows = cards.matched_attempt_pair(base, cand, 'sweep C1')
    assert (a, b) == (101.0, 92.0)
    assert [w['matched'] for w in windows] == [True, False, True]
    # Every window on the same attempt index: the rows' own values.
    assert cards.matched_attempt_pair(base, base, 'sweep C1')[:2] == (base['sweep C1'], base['sweep C1'])
    # Rows without window records pair as before.
    plain = dict(card='c', arm='x', repeat=1, status='pass', simulated=False, C1=5.0)
    assert cards.matched_attempt_pair(plain, {**plain, 'C1': 6.0}, 'C1') == (5.0, 6.0, [])


def test_summary_pairs_decode_metrics_only_on_matched_prompts(tmp_path):
    def row(arm, repeat, c1, identity):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1, **{'8K': 1000.0 + repeat})
        if identity:
            made.update(prompt_identity={'C1': identity}, decode_prompts='decode-fixed-v1')
        return made
    rows = [row('base', 1, 100.0, 'h'), row('cand', 1, 110.0, 'h'),     # both arms sent the same fixed prompt
            row('base', 2, 100.0, None), row('cand', 2, 150.0, 'h'),    # one arm predates fixed prompts
            row('base', 3, 100.0, None), row('cand', 3, 120.0, None)]   # both earlier builds: unverifiable
    _medians, paired = cards.summary_math(rows, ['base', 'cand'], ('C1', '8K'))
    c1 = next(p for p in paired if p['metric'] == 'C1')
    assert c1['pairs'] == 1 and c1['unmatched_prompt_repeats'] == [2] and c1['unverifiable_prompt_repeats'] == [3]
    assert c1['median_percent'] == pytest.approx(10.0)
    other = next(p for p in paired if p['metric'] == '8K')
    assert other['pairs'] == 3 and 'unmatched_prompt_repeats' not in other and 'unverifiable_prompt_repeats' not in other
    # A changed prompt set is unmatched too, never a speed change.
    rows[1]['prompt_identity'] = {'C1': 'h2'}
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1['pairs'] == 0 and c1['unmatched_prompt_repeats'] == [1, 2]
    rows[1]['prompt_identity'] = {'C1': 'h'}
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert 'Decode prompts: fixed set decode-fixed-v1' in text
    assert 'Unmatched decode prompts, left out of Paired %: c C1 cand/base r2.' in text
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert next(p for p in summary['paired_deltas'] if p['metric'] == 'C1')['unmatched_prompt_repeats'] == [2]


def test_summary_table_shows_no_ratio_for_unmatched_decode_prompts(tmp_path):
    # An earlier build (random nonces) against a fixed-prompt build: no valid pair,
    # so the medians' 1.5x must not read as a speed change.
    rows = [dict(card='c', arm='base', repeat=1, status='pass', simulated=False, C1=100.0, **{'8K': 1000.0}),
            dict(card='c', arm='cand', repeat=1, status='pass', simulated=False, C1=150.0, **{'8K': 1100.0},
                 prompt_identity={'C1': 'h'}, decode_prompts='decode-fixed-v1')]
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 150 | unmatched |  | 0 |' in text
    assert '| 1.5 |' not in text
    # Metrics without a prompt identity keep their ratio and pair.
    assert '| c | 8K | 1000 | 1100 | 1.1 | 10 | 1 |' in text
    assert 'their Ratio shows "unmatched"' in text


def test_summary_ratio_checks_every_median_row_not_just_pairs(tmp_path):
    # The old-prompt baseline passes only r1 and the fixed-prompt candidate only r2:
    # no repeat pairs, so no unmatched repeat, yet the medians compare other prompts.
    def row(arm, repeat, status, c1, identity):
        made = dict(card='c', arm=arm, repeat=repeat, status=status, simulated=False, C1=c1)
        if identity:
            made.update(prompt_identity={'C1': identity}, decode_prompts='decode-fixed-v1')
        return made
    rows = [row('base', 1, 'pass', 100.0, None), row('cand', 1, 'failed', None, None),
            row('base', 2, 'failed', None, None), row('cand', 2, 'pass', 150.0, 'h')]
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1['pairs'] == 0 and 'unmatched_prompt_repeats' not in c1 and c1['unmatched_medians'] is True
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 150 | unmatched |  | 0 |' in text
    assert 'Unmatched decode prompts behind the medians (no Ratio): c C1 cand/base.' in text
    # Both arms on one fixed prompt, each passing a different repeat: the ratio stands.
    rows[0].update(prompt_identity={'C1': 'h'}, decode_prompts='decode-fixed-v1')
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert 'unmatched_medians' not in c1
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    assert '| c | C1 | 100 | 150 | 1.5 |  | 0 |' in (tmp_path / 'summary.md').read_text()


def test_summary_ratio_is_unmatched_when_one_arm_mixes_prompt_identities(tmp_path):
    def row(arm, repeat, c1, identity):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1)
        if identity:
            made.update(prompt_identity={'C1': identity}, decode_prompts='decode-fixed-v1')
        return made
    # The candidate's r1 predates fixed prompts and its r2 has them; the baseline
    # has them in both. Only r2 pairs, but the candidate's median mixes both sets.
    rows = [row('base', 1, 100.0, 'h'), row('cand', 1, 200.0, None), row('base', 2, 100.0, 'h'), row('cand', 2, 110.0, 'h')]
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1['pairs'] == 1 and c1['unmatched_prompt_repeats'] == [1] and c1['unmatched_medians'] is True
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    assert '| c | C1 | 100 | 155 | unmatched | 10 | 1 |' in (tmp_path / 'summary.md').read_text()
    # Legacy rows on both sides (no identity anywhere): random per-launch nonces,
    # so nothing shows the arms decoded the same text. No pair and no ratio.
    for r in rows:
        r.pop('prompt_identity', None)
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert 'unmatched_medians' not in c1 and 'unmatched_prompt_repeats' not in c1
    assert c1['pairs'] == 0 and c1['unverifiable_prompt_repeats'] == [1, 2] and c1['unverifiable_medians'] is True


def test_summary_legacy_decode_rows_are_unverifiable_but_other_metrics_still_pair(tmp_path):
    # Two builds that both predate fixed decode prompts: equal (missing) identities
    # prove nothing, so C1 gets no Ratio or Paired %; 8K has no prompt identity
    # and keeps its pairing.
    rows = [dict(card='c', arm=arm, repeat=r, status='pass', simulated=False, C1=c1, **{'8K': k, 'sweep C1': c1})
            for arm, r, c1, k in [('base', 1, 100.0, 1000.0), ('cand', 1, 120.0, 1100.0),
                                  ('base', 2, 100.0, 1000.0), ('cand', 2, 120.0, 1100.0)]]
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 120 | unverifiable |  | 0 |' in text
    assert '| c | sweep C1 | 100 | 120 | unverifiable |  | 0 |' in text
    assert '| c | 8K | 1000 | 1100 | 1.1 | 10 | 2 |' in text
    assert 'Unverifiable decode prompts, left out of Paired % and Ratio: c C1 cand/base, c sweep C1 cand/base.' in text
    # Fixed identities on both arms restore the pair.
    for r in rows:
        r['prompt_identity'] = {'C1': 'h', 'sweep C1': 's'}
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 120 | 1.2 | 20 | 2 |' in text and 'Unverifiable' not in text


def test_summary_records_each_decode_cells_throttle(entry, tmp_path):
    job = make(entry, tmp_path)
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    capped = {'verdict': 'throttled', 'covered_s': 1.4, 'reason_covered_s': 1.4, 'throttle_s': 1.4, 'fraction': 1.0,
              'reasons': ['sw_power_cap'], 'sm_clock_mean_mhz': 1800.0, 'power_limit_mean_w': 400.0}
    free = {'verdict': 'clean', 'covered_s': 2.0, 'reason_covered_s': 2.0, 'throttle_s': 0.0, 'fraction': 0.0}
    card = {'decode': [{'content': 'code', 'tok_s': 160.0, 'throttle': capped}],
            'concurrency': [{'width': 8, 'aggregate_tok_s': 420.0, 'throttle': free}]}
    (report_dir / 'report.json').write_text(json.dumps({'baseline': {'card': card}}))
    row = cards.summarize_job(job, 0)
    assert row['throttle'] == {'C1': capped, 'C8': free}
    assert cards.throttled(row, 'C1') and not cards.throttled(row, 'C8') and not cards.throttled(row, '8K')
    # A cell whose interval was partly unread is unknown: not clean either.
    row['throttle']['C8'] = {**free, 'verdict': 'unknown', 'reason_covered_s': 0.5}
    assert cards.throttled(row, 'C8') and cards.metric_value(row, 'C8') is None
    row['throttle']['C8'] = free
    assert cards.metric_value(row, 'C1') is None and cards.metric_value(row, 'C8') == 420.0
    state = tmp_path / 'sweep'
    (state / 'reports' / 'd').mkdir(parents=True)
    points = [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 155.4, 'throttle': capped},
              {'c': 8, 'phase': 'levels', 'aggregate_tok_s': 600.0, 'throttle': free},
              {'c': 4, 'phase': 'sustained', 'aggregate_tok_s': 300.0, 'throttle': free,
               'sustained': {'pool_sha256': 'pool4'}}]
    (state / 'reports' / 'd' / 'sweep.json').write_text(json.dumps({'points': points, 'prefill': []}))
    row = cards.summarize_job(dict(card='c', arm='a', repeat=1, simulated=False, state=str(state),
                                   entry=dict(name='d', profile='panels:', levels=[1, 8], set={}, sparks=[])), 0)
    assert row['throttle'] == {'sweep C1': capped, 'sweep C8': free, 'sustained C4': free}
    # The sustained pool's digest is its prompt identity.
    assert row['prompt_identity'] == {'sustained C4': 'pool4'}


def test_summary_leaves_throttled_cells_out_of_medians_and_pairs_with_counts(tmp_path):
    capped = {'verdict': 'throttled', 'throttle_s': 1.4, 'fraction': 1.0, 'reasons': ['sw_power_cap'],
              'sm_clock_mean_mhz': 1807.0, 'power_limit_mean_w': 400.0}
    def row(arm, repeat, c1, sweep, throttle=None):
        made = dict(card='c', arm=arm, repeat=repeat, status='pass', simulated=False, C1=c1, **{'sweep C1': sweep},
                    prompt_identity={'C1': 'h', 'sweep C1': 's'})
        if throttle:
            made['throttle'] = throttle
        return made
    rows = [row('a', 1, 200.0, 207.8), row('b', 1, 202.0, 204.6),
            row('a', 2, 240.0, 155.4, {'sweep C1': capped}), row('b', 2, 238.0, 198.0),
            row('a', 3, 220.0, 200.0), row('b', 3, 222.0, 202.0, {'C1': {'verdict': 'clean'}})]
    medians, paired = cards.summary_math(rows, ['a', 'b'], ('C1', 'sweep C1'))
    a = next(m for m in medians if m['arm'] == 'a')
    # a's capped r2 sweep C1 (155.4) is out of its median: median(207.8, 200.0).
    assert a['sweep C1'] == pytest.approx(203.9) and a['throttled'] == {'sweep C1': 1}
    assert 'throttled' not in next(m for m in medians if m['arm'] == 'b')
    sweep = next(p for p in paired if p['metric'] == 'sweep C1')
    assert sweep['pairs'] == 2 and sweep['throttle_excluded_repeats'] == [2]
    c1 = next(p for p in paired if p['metric'] == 'C1')
    assert c1['pairs'] == 3 and 'throttle_excluded_repeats' not in c1
    cards.write_summary(tmp_path, rows, {'a': {}, 'b': {}})
    text = (tmp_path / 'summary.md').read_text()
    # The medians stand; the Ratio uses repeats eligible in both arms (r1, r3):
    # median(204.6, 202.0) / median(207.8, 200.0).
    assert '| c | sweep C1 | 203.9 | 202 | 0.9971 |' in text and '| 2 (+1 throttle-excluded) |' in text
    assert '## Throttled Decode Cells' in text and 'c sweep C1 b/a: 1 pair(s)' in text
    assert '| c | a | 2 | sweep C1 | 155.4 | throttled | 1.4 | 1 | sw_power_cap | 1807 | 400 |' in text
    # Nothing throttled: no section and plain pair counts.
    for r in rows:
        r.pop('throttle', None)
    cards.write_summary(tmp_path, rows, {'a': {}, 'b': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert 'Throttled' not in text and 'throttle-excluded' not in text


def test_summary_ratio_ignores_throttle_records_on_failed_or_simulated_rows():
    # A failed (quality) row keeps its metric and throttle record, and a simulated
    # row may carry one too; neither enters a median, so neither switches the Ratio.
    capped = {'verdict': 'throttled', 'throttle_s': 1.4, 'fraction': 1.0, 'reasons': ['sw_power_cap']}
    rows = [dict(card='c', arm=arm, repeat=r, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
            for arm, r, v in [('base', 1, 100.0), ('cand', 1, 90.0), ('base', 2, 200.0), ('cand', 3, 170.0)]]
    rows.append(dict(card='c', arm='base', repeat=4, status='failed', simulated=False, C1=150.0,
                     prompt_identity={'C1': 'h'}, throttle={'C1': capped}))
    rows.append(dict(card='c', arm='cand', repeat=5, status='pass', simulated=True, C1=150.0,
                     prompt_identity={'C1': 'h'}, throttle={'C1': capped}))
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert 'matched_ratio' not in c1 and 'throttle_excluded_repeats' not in c1
    # The same record on a passing row does switch it to repeats eligible in both arms.
    rows[2]['throttle'] = {'C1': capped}
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1['matched_ratio'] == pytest.approx(0.9)


def test_summary_ratio_uses_the_same_eligible_repeats_in_both_arms(tmp_path):
    # Base r2 ran throttled. Both clean pairs are -10%, but the arms' medians
    # (100 vs median(90, 180) = 135) would read 1.35.
    capped = {'verdict': 'throttled', 'throttle_s': 1.4, 'fraction': 1.0, 'reasons': ['sw_power_cap']}
    rows = [dict(card='c', arm=arm, repeat=r, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
            for arm, r, v in [('base', 1, 100.0), ('cand', 1, 90.0), ('base', 2, 200.0), ('cand', 2, 180.0)]]
    rows[2]['throttle'] = {'C1': capped}
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1['matched_ratio'] == pytest.approx(0.9) and c1['median_percent'] == pytest.approx(-10.0)
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | C1 | 100 | 135 | 0.9 | -10 | 1 (+1 throttle-excluded) |' in text and '1.35' not in text
    # An unknown cell is excluded the same way.
    rows[2]['throttle'] = {'C1': {'verdict': 'unknown'}}
    assert next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])['matched_ratio'] == pytest.approx(0.9)
    # No repeat eligible in both arms: no Ratio at all.
    rows[1]['throttle'] = {'C1': capped}
    c1 = next(p for p in cards.summary_math(rows, ['base', 'cand'], ('C1',))[1])
    assert c1['matched_ratio'] is None and c1['pairs'] == 0
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    assert '| c | C1 | 100 | 180 | n/a |  | 0 (+2 throttle-excluded) |' in (tmp_path / 'summary.md').read_text()


def test_matched_prompts_mixed_old_new_pair_fails_whole_not_per_metric(tmp_path):
    # Under --matched-prompts the old arm's seeded C1 nonce and the new arm's fixed
    # tag tokenize differently, so the strict whole-pair attestation fails both rows;
    # the per-metric exclusion is only for ordinary (unseeded) runs.
    rows = []
    for arm, hashes, identity in [('base', ['seeded-c1', 'shared'], None), ('cand', ['fixed-c1', 'shared'], {'C1': 'h'})]:
        state = tmp_path / arm
        state.mkdir()
        row = dict(card='c', arm=arm, repeat=1, status='pass', simulated=False, C1=100.0, nonce_seed='seed',
                   first_prompt_token_hash=hashes[0], prompt_token_hashes=sorted(hashes), state=str(state))
        if identity:
            row.update(prompt_identity=identity, decode_prompts='decode-fixed-v1')
        rows.append(row)
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    assert all(r['status'] == 'failed' and 'matched pair mismatched prompt token hashes' in r['error'] for r in rows)
    assert all((Path(r['state']) / 'exit').read_text() == '81\n' for r in rows)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    c1 = next(p for p in summary['paired_deltas'] if p['metric'] == 'C1')
    assert c1['pairs'] == 0 and 'unmatched_prompt_repeats' not in c1
    assert 'Unmatched decode prompts' not in (tmp_path / 'summary.md').read_text()

def test_instance_hash_within_run_limit(entry, tmp_path):
    job = make({**entry, 'name': 'very-long-card-name-' * 5}, tmp_path, instance='long-' + 'a' * 35)
    instance = job['entry']['set']['INSTANCE']
    assert len(instance) == 41
    assert cards.NAME.fullmatch(instance)
    assert instance == cards.short_instance('long-' + 'a' * 35 + '-' + 'very-long-card-name-' * 5 + '-r1')
    assert cards.short_instance('a' * 50) != cards.short_instance('a' * 49 + 'b')


def test_matched_seed_same_across_arms_new_per_pair(entry, tmp_path, monkeypatch):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave', '--matched-prompts', '--arm', 'base=b:s', '--arm', 'candidate=c:s', '--state', str(state), '--dry-run'])
    assert cards.main() == 0
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    assert jobs[0]['nonce_seed'] == jobs[1]['nonce_seed']
    assert jobs[0]['nonce_seed'] != jobs[2]['nonce_seed']
    assert all('console' not in job['probes'] and 'observer' not in job['entry'] for job in jobs)


def test_matched_round_metrics_and_pair_hash_failure(tmp_path):
    events = [{'e': 'admit', 'id': 1, 'prompt': 42, 'max': 320}, {'e': 'round', 't0': 0, 't1': 10, 'req': [[1, 4, 4, 2, 3, 0, 0]]}, {'e': 'round', 't0': 10, 't1': 30, 'req': [[1, 4, 4, 2, 3, 0, 1]]}]
    (tmp_path / 'console-frames.jsonl').write_text(json.dumps({'ev': events}) + '\n')
    request = cards.matched_requests(tmp_path)[0]
    assert request['round_service_tok_s'] == 200
    assert request['emitted_tok_s'] is None  # Missing first/retire evidence is not invented.
    assert request['tokens_per_step'] == 3
    assert request['ms_per_step'] == 15
    rows = []
    for arm, token_hashes in [('base', ['a', 'c']), ('candidate', ['b', 'c'])]:
        state = tmp_path / arm
        state.mkdir()
        rows.append(dict(card='c', arm=arm, repeat=1, nonce_seed='seed', first_prompt_token_hash=token_hashes[0],
                         prompt_token_hashes=sorted(token_hashes), state=str(state), status='pass'))
    cards.validate_matched_pairs(rows, ['base', 'candidate'])
    assert all(row['status'] == 'failed' for row in rows)
    assert all((Path(row['state']) / 'exit').read_text() == '81\n' for row in rows)
    # Concurrent admission reorders the same prompts: the first hash differs, the set does not.
    rows = []
    for arm, token_hashes in [('base', ['a', 'b']), ('candidate', ['b', 'a'])]:
        state = tmp_path / ('same-' + arm)
        state.mkdir()
        rows.append(dict(card='c', arm=arm, repeat=1, nonce_seed='seed', first_prompt_token_hash=token_hashes[0],
                         prompt_token_hashes=sorted(token_hashes), state=str(state), status='pass'))
    cards.validate_matched_pairs(rows, ['base', 'candidate'])
    assert all(row['status'] == 'pass' for row in rows)


def test_matched_sweeps_verify_hashes_without_console_rounds(tmp_path):
    # #72: a prefill-only sweep (max_tokens 1) emits no decode rounds; its pairs
    # match by prompt token hash alone.
    def job(entry):
        state = tmp_path / entry['name']
        (state / 'smoke' / 'logs').mkdir(parents=True)
        (state / 'smoke' / 'logs' / 'x.coordinator.log').write_text(
            '2026-10-14T17:13:52.242369Z  INFO cuteafd::shared::probe: matched benchmark prompt engine="d" '
            'prompt_tokens=8192 prompt_token_hash="73b4ebf8f4958775"\n'
            '2026-10-14T17:13:53.242369Z  INFO cuteafd::shared::probe: benchmark output-dependent prompt engine="d" '
            'prompt_tokens=439\n'
            '2026-10-14T17:13:54.242369Z  INFO cuteafd::shared::probe: benchmark arm-local prompt engine="d" '
            'prompt_tokens=1217\n')
        (state / 'reports' / entry['name']).mkdir(parents=True)
        (state / 'reports' / entry['name'] / 'sweep.json').write_text(json.dumps({'points': [], 'prefill': []}))
        return dict(card='c', arm='a', repeat=1, simulated=False, state=str(state), nonce_seed='s', entry=entry)
    prefill = cards.summarize_job(job(dict(name='p', profile='panels:', prefill_lengths=[8192], set={}, sparks=[])), 0)
    assert prefill['status'] == 'pass' and prefill['first_prompt_token_hash'] == '73b4ebf8f4958775'
    # The follow-up prompt is counted, not compared: it has no hash of its own.
    assert prefill['prompt_token_hashes'] == ['73b4ebf8f4958775'] and prefill['follow_up_prompts'] == 1
    assert prefill['arm_local_prompts'] == 1
    decode = cards.summarize_job(job(dict(name='d', profile='panels:', levels=[1, 16], set={}, sparks=[])), 0)
    assert decode['status'] == 'pass' and decode['requests'] == []
    missing_job = job(dict(name='missing', profile='panels:', levels=[1, 16], set={}, sparks=[]))
    next((Path(missing_job['state']) / 'smoke' / 'logs').glob('*.coordinator.log')).write_text('')
    missing = cards.summarize_job(missing_job, 0)
    assert missing['status'] == 'failed' and 'no prompt token hashes' in missing['error']
    # Fidelity-only runs (no baseline) score through the probe endpoint and decode nothing either.
    def with_report(entry):
        made = job(entry)
        report = Path(made['state']) / 'reports' / entry['name'] / 'report.json'
        report.write_text(json.dumps({'panels': [{'id': 'fidelity', 'status': 'pass'}]}))
        return made
    fidelity = cards.summarize_job(with_report(dict(name='f', profile='panels:fidelity', baseline=False, set={}, sparks=[])), 0)
    assert 'per-request console rounds' not in (fidelity.get('error') or ''), fidelity.get('error')
    # Decode and fidelity both match by admission hashes without a console.
    mixed = cards.summarize_job(with_report(dict(name='m', profile='panels:fidelity', set={}, sparks=[])), 0)
    assert mixed['status'] == 'pass' and mixed['requests'] == []


def _coordinator_log(deterministic, follow_up_tokens):
    """A coordinator log: input-determined prompts with hashes, then the
    chat-template check's second turn, which re-renders the model's own
    reasoning and tool call and so differs between arms by design."""
    lines = [f'2026-10-14T17:13:52.242369Z  INFO cuteafd::shared::probe: matched benchmark prompt engine="deepseek_v41" '
             f'prompt_tokens={tokens} prompt_token_hash={hash_}' for tokens, hash_ in deterministic]
    lines.append('2026-10-14T17:13:53.242369Z  INFO cuteafd::shared::probe: benchmark output-dependent prompt '
                 f'engine="deepseek_v41" prompt_tokens={follow_up_tokens}')
    return '\n'.join(lines) + '\n'


def _matched_row(directory, arm, text):
    """The match evidence `summarize_job` keeps for one arm's log."""
    hashes = cards.prompt_token_hashes(text)
    directory.mkdir(parents=True, exist_ok=True)
    return dict(card='c', arm=arm, repeat=1, nonce_seed='seed', follow_up_prompts=cards.follow_up_prompts(text),
                arm_local_prompts=cards.arm_local_prompts(text),
                first_prompt_token_hash=hashes[0], prompt_token_hashes=sorted(hashes), state=str(directory), status='pass')


def test_matched_pair_ignores_the_follow_up_prompt_and_still_gates_the_rest(tmp_path):
    # The template check's second turn re-renders the model's own reasoning and
    # tool call, so its prompt differs between arms by design; every other
    # prompt of the pair still has to match.
    prompts = [(48, '1111111111111111'), (437, '2222222222222222'), (1217, '3333333333333333')]
    logs = {'base': _coordinator_log(prompts, 439), 'candidate': _coordinator_log(prompts, 420)}
    assert all(cards.follow_up_prompts(text) == 1 for text in logs.values())
    rows = [_matched_row(tmp_path / 'match' / arm, arm, text) for arm, text in logs.items()]
    cards.validate_matched_pairs(rows, ['base', 'candidate'])
    assert all(row['status'] == 'pass' for row in rows)
    # One differing input-determined prompt still fails the pair.
    logs['candidate'] = _coordinator_log(prompts[:2] + [(1217, '4444444444444444')], 420)
    rows = [_matched_row(tmp_path / 'mismatch' / arm, arm, text) for arm, text in logs.items()]
    cards.validate_matched_pairs(rows, ['base', 'candidate'])
    assert all(row['status'] == 'failed' for row in rows)
    assert all((Path(row['state']) / 'exit').read_text() == '81\n' for row in rows)


def test_matched_pair_with_a_crashed_arm_is_unverifiable_not_a_failure_of_the_other(tmp_path):
    # #2914: dev was expected to crash before any benchmark prompt; the candidate
    # completed and passed. Its own result stands and the pairing is reported as
    # unverifiable, never as a mismatch that fails the healthy arm with exit 81.
    prompts = [(48, '1111111111111111'), (437, '2222222222222222')]
    healthy = _matched_row(tmp_path / 'candidate', 'candidate', _coordinator_log(prompts, 439))
    healthy['simulated'] = True
    (tmp_path / 'candidate' / 'exit').write_text('0\n')
    crashed_dir = tmp_path / 'dev'
    crashed_dir.mkdir()
    (crashed_dir / 'exit').write_text('101\n')
    crashed = dict(card='c', arm='dev', repeat=1, nonce_seed='seed', first_prompt_token_hash=None, prompt_token_hashes=[],
                   state=str(crashed_dir), status='failed', exit_code=101, error='./run.sh exited 101', simulated=True)
    rows = [crashed, healthy]
    cards.write_summary(tmp_path, rows, {'dev': {}, 'candidate': {}})
    assert healthy['status'] == 'pass' and 'exit_code' not in healthy
    assert (tmp_path / 'candidate' / 'exit').read_text() == '0\n'
    assert healthy['matched_pair'] == dict(status='unverifiable', reason='dev produced no prompt token hashes')
    assert json.loads((tmp_path / 'candidate' / 'result.json').read_text())['status'] == 'pass'
    # The crashed arm keeps its own failure, not a pair-mismatch stamp.
    assert crashed['exit_code'] == 101 and (crashed_dir / 'exit').read_text() == '101\n'
    assert 'mismatched prompt token hashes' not in json.dumps(crashed)
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['unverifiable_pairs'] == [dict(card='c', arm='candidate', repeat=1, reason='dev produced no prompt token hashes')]
    text = (tmp_path / 'summary.md').read_text()
    assert '1 of 2 jobs passed.' in text
    assert 'Matched pairs unverifiable' in text and 'c/candidate/r1 (dev produced no prompt token hashes)' in text
    # Once a resumed dev produces matching hashes the mark clears.
    resumed = _matched_row(tmp_path / 'dev-resumed', 'dev', _coordinator_log(prompts, 439))
    cards.validate_matched_pairs([resumed, healthy], ['dev', 'candidate'])
    assert 'matched_pair' not in healthy and healthy['status'] == 'pass'
    # With a third arm, the two arms that produced hashes are still compared.
    third = [crashed, _matched_row(tmp_path / 'b3', 'b', _coordinator_log(prompts, 439)),
             _matched_row(tmp_path / 'c3', 'c', _coordinator_log(prompts[:1], 439))]
    cards.validate_matched_pairs(third, ['dev', 'b', 'c'])
    assert [row['status'] for row in third] == ['failed', 'failed', 'failed'] and crashed['exit_code'] == 101
    assert third[1]['exit_code'] == third[2]['exit_code'] == 81
    # Both arms with hashes that differ still fail the pair.
    other = _matched_row(tmp_path / 'dev2', 'dev', _coordinator_log(prompts[:1] + [(437, '3333333333333333')], 439))
    pair = [other, _matched_row(tmp_path / 'candidate2', 'candidate', _coordinator_log(prompts, 439))]
    cards.validate_matched_pairs(pair, ['dev', 'candidate'])
    assert all(row['status'] == 'failed' and row['exit_code'] == 81 and 'matched_pair' not in row for row in pair)


def test_matched_pair_ignores_extra_arm_local_prompts_and_still_gates_shared_prompts(tmp_path):
    prompts = [(48, '1111111111111111'), (437, '2222222222222222')]
    local = 'benchmark arm-local prompt engine="test" prompt_tokens=1217\n' * 20
    logs = {'base': _coordinator_log(prompts, 439), 'candidate': _coordinator_log(prompts, 439) + local}
    rows = [_matched_row(tmp_path / 'match' / arm, arm, text) for arm, text in logs.items()]
    assert [row['arm_local_prompts'] for row in rows] == [0, 20]
    cards.validate_matched_pairs(rows, ['base', 'candidate'])
    assert all(row['status'] == 'pass' for row in rows)
    logs['candidate'] = _coordinator_log(prompts[:1] + [(437, '3333333333333333')], 439) + local
    rows = [_matched_row(tmp_path / 'mismatch' / arm, arm, text) for arm, text in logs.items()]
    cards.validate_matched_pairs(rows, ['base', 'candidate'])
    assert all(row['status'] == 'failed' for row in rows)
    assert all((Path(row['state']) / 'exit').read_text() == '81\n' for row in rows)


REMOTE_BUILDS = f'{cards.cuteafd_paths.REMOTE_CACHE_ROOT}/builds'
LEGACY_BUILDS = f'{cards.cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT}/builds'


def test_cleanup_foreign_root_refused(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    (root / 'foreign').write_text('keep')
    script = cards.cleanup_script(dict(instance='test', slot='s'), 'task')
    prefix = 'import subprocess\nsubprocess.check_output=lambda cmd,**kw: ""\n'
    result = subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)}, text=True, capture_output=True)
    assert result.returncode and 'refusing unowned' in result.stderr
    assert (root / 'foreign').exists()


def test_cleanup_foreign_container_refused(tmp_path):
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    script = cards.cleanup_script(dict(instance='test', slot='s'), 'task')
    prefix = '''import subprocess
subprocess.check_output=lambda cmd,**kw: '[{"Config":{"Env":["WIP_INSTANCE=foreign"]},"Mounts":[]}]' if 'inspect' in cmd else 'foreign-id'
subprocess.run=lambda *a,**kw: (_ for _ in ()).throw(RuntimeError('must not remove'))
'''
    result = subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)}, text=True, capture_output=True)
    assert result.returncode and 'refusing foreign container' in result.stderr
    assert root.exists()


def test_cleanup_leaves_another_instances_legacy_slot_registration(tmp_path):
    # The legacy wip-slots/<slot>.json is shared by every instance using that
    # slot name; cleaning one instance must neither remove nor refuse on it.
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    slots = home / 'Developer/cuteafd/peerswarm.state/caches/wip-slots'
    slots.mkdir(parents=True)
    (slots / 's.json').write_text(json.dumps(dict(wip_instance='other', slot='s')))
    (slots / 'test').mkdir()
    (slots / 'test' / 's.json').write_text(json.dumps(dict(wip_instance='test', slot='s')))
    script = cards.cleanup_script(dict(instance='test', slot='s'), 'task')
    prefix = 'import subprocess\nsubprocess.check_output=lambda cmd,**kw: ""\n'
    result = subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)}, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (slots / 's.json').exists() and not (slots / 'test' / 's.json').exists() and not root.exists()
    # A foreign entry in the instance's own registration is still refused.
    root.mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    (slots / 'test' / 's.json').write_text(json.dumps(dict(wip_instance='other', slot='s')))
    result = subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)}, text=True, capture_output=True)
    assert result.returncode and 'refusing foreign registration' in result.stderr


def test_cleanup_retires_canonical_and_pre_move_serve_overlays(tmp_path):
    # run-family stages serve overlays under the cache root's wip-run; overlays a
    # live slot staged before the move still sit in the pre-PeerSwarm tree.
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    canonical = home / cards.cuteafd_paths.REMOTE_CACHE_ROOT / 'wip-run/test'
    legacy = home / cards.cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT / 'wip-run/test'
    for runs in (canonical, legacy):
        (runs / 's/serve-default/bin').mkdir(parents=True)
    (legacy / 'other/serve-default/bin').mkdir(parents=True)
    script = cards.cleanup_script(dict(instance='test', slot='s'), 'task')
    prefix = 'import subprocess\nsubprocess.check_output=lambda cmd,**kw: ""\n'
    run = lambda: subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)},
                                 text=True, capture_output=True)
    result = run()
    assert result.returncode == 0, result.stderr
    assert not (canonical / 's').exists() and not (legacy / 's').exists()
    # Another slot's pre-move overlay keeps the instance root alive.
    assert (legacy / 'other').exists() and root.exists()
    shutil.rmtree(legacy / 'other')
    assert run().returncode == 0 and not root.exists()


def test_cleanup_multi_slot_instance_slot_by_slot(tmp_path):
    # An instance can hold several slots; each cleanup removes only its own
    # build root, overlay and registrations, and the last one takes the root.
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    for slot in ('a', 'b'):
        (root / 'slots' / slot / 'coordinator').mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    runs = home / 'Developer/cuteafd/peerswarm.state/caches/wip-run' / 'test'
    slots = home / 'Developer/cuteafd/peerswarm.state/caches/wip-slots' / 'test'
    for slot in ('a', 'b'):
        (runs / slot).mkdir(parents=True)
        slots.mkdir(parents=True, exist_ok=True)
        (slots / f'{slot}.json').write_text(json.dumps(dict(wip_instance='test', slot=slot)))
    prefix = 'import subprocess\nsubprocess.check_output=lambda cmd,**kw: ""\n'
    env = {**os.environ, 'HOME': str(home)}
    clean = lambda slot: subprocess.run(
        [sys.executable, '-c', prefix + cards.cleanup_script(dict(instance='test', slot=slot), 'task')],
        env=env, text=True, capture_output=True)

    first = clean('a')
    assert first.returncode == 0, first.stderr
    assert root.exists() and (root / 'slots' / 'b').exists() and not (root / 'slots' / 'a').exists()
    assert (runs / 'b').exists() and not (runs / 'a').exists()
    assert (slots / 'b.json').exists() and not (slots / 'a.json').exists()

    second = clean('b')
    assert second.returncode == 0, second.stderr
    assert not root.exists()
    assert not (runs / 'b').exists() and not (slots / 'b.json').exists()


def _docker_stub_prefix(containers, removed):
    """Stub docker inside a cleanup script: CONTAINERS maps name -> (env, mount sources);
    `docker rm -f` appends the id to REMOVED (a file)."""
    return f"""import json, subprocess
containers={containers!r}
def check_output(cmd, **kw):
    if cmd[:2]==['docker','ps'] and '--filter' in cmd:
        name=cmd[cmd.index('--filter')+1][len('name=^'):-1]
        return name+'\\n' if name in containers else ''
    if cmd[:2]==['docker','ps']:
        gone=open({str(removed)!r}).read().split() if __import__('os').path.exists({str(removed)!r}) else []
        return ''.join(n+'\\n' for n in containers if n not in gone)
    if cmd[:2]==['docker','inspect']:
        env,sources=containers[cmd[2]]
        return json.dumps([dict(Config=dict(Env=env),Mounts=[dict(Source=s) for s in sources])])
    raise AssertionError(cmd)
def run(cmd, **kw):
    assert cmd[:3]==['docker','rm','-f'], cmd
    open({str(removed)!r},'a').write(cmd[3]+'\\n')
subprocess.check_output=check_output
subprocess.run=run
"""


def test_cleanup_runs_on_each_hosts_own_canonical_root(tmp_path, monkeypatch):
    # A Spark resolves the root under its own home (uids and homes differ between
    # hosts); raptor's script names raptor's own builds root. Neither names the other.
    remote = cards.cleanup_script(dict(instance='test', slot='s'), 'task')
    monkeypatch.setenv('CUTEAFD_BUILD_ROOT', str(tmp_path / 'raptor-builds'))
    raptor_root = tmp_path / 'raptor-builds/wip-test'
    local = cards.cleanup_script(dict(instance='test', slot='s', root=str(raptor_root)), 'task', local=True)
    assert f"pathlib.Path('~/{REMOTE_BUILDS}/wip-test').expanduser()" in remote and str(raptor_root) not in remote
    assert str(cards.cuteafd_paths.builds_root(cards.REPO)) not in remote
    assert f"pathlib.Path({str(raptor_root)!r})" in local
    assert f"root_base=pathlib.Path({str(tmp_path / 'raptor-builds')!r})" in local  # the configured anchor
    assert repr(LEGACY_BUILDS) in remote  # the pre-move tree, read for cleanup only
    home = tmp_path / 'home'
    for script, root in ((remote, home / REMOTE_BUILDS / 'wip-test'), (local, raptor_root)):
        _sealed_slot(root, instance='test', role='spark-expert')
        (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
        removed = tmp_path / 'removed'
        name = 'cuteafd-spark-expert-wip-test'
        prefix = _docker_stub_prefix({name: (['WIP_INSTANCE=test'], [str(root)])}, removed)
        result = subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)},
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        assert not root.exists() and removed.read_text().split() == [name]
        removed.unlink()
    assert not (home / LEGACY_BUILDS).exists()


def test_cleanup_root_follows_a_raptor_root_with_a_nested_name(tmp_path):
    # A raptor WIP_ROOT under builds/<rel> is the same <rel> under the Spark's home.
    root = cards.cuteafd_paths.builds_root(cards.REPO) / 'configured/wip'
    script = cards.cleanup_script(dict(instance='test', slot='s', root=str(root)), 'task')
    assert f"pathlib.Path('~/{REMOTE_BUILDS}/configured/wip').expanduser()" in script
    with pytest.raises(ValueError, match='names no root on a Spark or seed'):
        cards.cleanup_script(dict(instance='test', slot='s', root=str(tmp_path / 'elsewhere')), 'task')


def _pre_move_root(tmp_path, payload):
    """The state wip-cards left on a Spark before Council #36: the canonical root
    wip.sh built (no marker of its own) and the claim marker in the legacy tree."""
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    legacy = home / LEGACY_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    payload(root)
    legacy.mkdir(parents=True)
    (legacy / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    return home, root, legacy


def _clean(tmp_path, home, containers):
    removed = tmp_path / 'removed'
    prefix = _docker_stub_prefix(containers, removed)
    script = cards.cleanup_script(dict(instance='test', slot='s'), 'task')
    result = subprocess.run([sys.executable, '-c', prefix + script], env={**os.environ, 'HOME': str(home)},
                            text=True, capture_output=True)
    return result, (removed.read_text().split() if removed.exists() else [])


def test_cleanup_retires_a_sealed_root_whose_marker_predates_the_move(tmp_path):
    home, root, legacy = _pre_move_root(tmp_path, lambda r: _sealed_slot(r, instance='test', role='spark-expert'))
    (root / 'slots/s/seed-host').write_text('kakapo\n')  # per-slot records are part of a sealed slot
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(root)])})
    assert result.returncode == 0, result.stderr
    assert not root.exists() and not legacy.exists() and removed == [name]


@pytest.mark.parametrize('payload', ['unsealed', 'foreign-instance', 'bad-seal', 'unknown-role', 'no-slots', 'slot-symlink'])
def test_cleanup_refuses_a_pre_move_root_whose_payload_is_not_proven_ours(tmp_path, payload):
    # The legacy marker names the task, not what the canonical root holds: the root
    # is ours only if every slot in it is sealed for this instance. Nothing is removed.
    def build(root):
        if payload == 'unsealed':
            (root / 'slots/s/spark-expert').mkdir(parents=True)
        elif payload == 'foreign-instance':
            _sealed_slot(root, instance='other', role='spark-expert')
        elif payload == 'bad-seal':
            (_sealed_slot(root, instance='test', role='spark-expert') / 'FINGERPRINT').write_text('bad\n')
        elif payload == 'unknown-role':
            _sealed_slot(root, instance='test', role='spark-expert')
            (root / 'slots/s/other-role').mkdir()
        elif payload == 'slot-symlink':
            _sealed_slot(tmp_path / 'foreign', instance='test', role='spark-expert')
            (root / 'slots').mkdir()
            (root / 'slots/s').symlink_to(tmp_path / 'foreign/slots/s')
        else:
            (root / 'build').mkdir()
    home, root, legacy = _pre_move_root(tmp_path, build)
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(root)])})
    if payload == 'slot-symlink':  # caught by the path checks, before ownership
        assert result.returncode and 'through a symlink: ' + str(root / 'slots/s') in result.stderr, result.stderr
    else:
        assert result.returncode and 'refusing unowned WIP root ' + str(root) in result.stderr, result.stderr
        assert 'vouches only for slots sealed for test' in result.stderr
    assert removed == [] and root.exists() and (legacy / '.wip-card-owner.json').exists()


@pytest.mark.parametrize('link', ['builds', 'cache', 'overlay-parent'])
def test_cleanup_refuses_a_symlinked_component_before_removing_anything(tmp_path, link):
    # Not only the root: any component below the home (or raptor's builds root)
    # that is a symlink could steer a removal elsewhere. Checked before any rm.
    home = tmp_path / 'home'
    elsewhere = tmp_path / 'elsewhere'
    target = elsewhere / 'wip-test'
    _sealed_slot(target, instance='test', role='spark-expert')
    (target / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    root = home / REMOTE_BUILDS / 'wip-test'
    if link == 'builds':
        root.parent.parent.mkdir(parents=True)
        root.parent.symlink_to(elsewhere)
    elif link == 'cache':
        (home / 'Developer/cuteafd/peerswarm.state').mkdir(parents=True)
        (home / 'Developer/cuteafd/peerswarm.state/caches').symlink_to(tmp_path / 'caches-elsewhere')
        (tmp_path / 'caches-elsewhere/builds').mkdir(parents=True)
        (tmp_path / 'caches-elsewhere/builds/wip-test').symlink_to(target)
    else:
        _sealed_slot(root, instance='test', role='spark-expert')
        (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
        (home / cards.cuteafd_paths.REMOTE_CACHE_ROOT).mkdir(parents=True, exist_ok=True)
        (elsewhere / 'runs/test/s').mkdir(parents=True)
        (home / 'Developer/cuteafd/peerswarm.state/caches/wip-run').symlink_to(elsewhere / 'runs')
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(root)])})
    assert result.returncode and 'through a symlink' in result.stderr, result.stderr
    assert removed == [] and (target / 'slots/s').exists()
    assert link != 'overlay-parent' or (elsewhere / 'runs/test/s').exists()


@pytest.mark.parametrize('script', ['cleanup', 'marker'])
def test_raptor_root_outside_the_configured_builds_tree_is_refused(tmp_path, monkeypatch, script):
    # The anchor comes from configuration, never from the root: a crafted root whose
    # own parent would contain it is refused before any script runs.
    monkeypatch.setenv('CUTEAFD_BUILD_ROOT', str(tmp_path / 'raptor-builds'))
    crafted = tmp_path / 'attacker/wip-test'
    with pytest.raises(ValueError, match='not under the configured builds tree'):
        if script == 'cleanup':
            cards.cleanup_script(dict(instance='test', slot='s', root=str(crafted)), 'task', local=True)
        else:
            cards.owner_marker_script(str(crafted), 'task', 'test', 's', 'a' * 40, local=True)


@pytest.mark.parametrize('script', ['cleanup', 'marker'])
def test_raptor_builds_anchor_reached_through_a_symlink_is_refused(tmp_path, monkeypatch, script):
    # The configured anchor itself is validated: a symlinked component below the home
    # would steer a removal (or a marker) into another tree.
    home = tmp_path / 'home'
    target = tmp_path / 'elsewhere/builds/wip-test'
    _sealed_slot(target, instance='test')
    (target / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    (home / 'Developer').mkdir(parents=True)
    (home / 'Developer/link').symlink_to(tmp_path / 'elsewhere')
    monkeypatch.setenv('CUTEAFD_BUILD_ROOT', str(home / 'Developer/link/builds'))
    root = home / 'Developer/link/builds/wip-test'
    if script == 'cleanup':
        text = _docker_stub_prefix({}, tmp_path / 'removed') + cards.cleanup_script(
            dict(instance='test', slot='s', root=str(root)), 'task', local=True)
    else:
        text = cards.owner_marker_script(str(root), 'task', 'test', 's', 'a' * 40, local=True)
    result = subprocess.run([sys.executable, '-c', text], env={**os.environ, 'HOME': str(home)},
                            text=True, capture_output=True)
    assert result.returncode and 'refusing builds anchor' in result.stderr, result.stderr
    assert (target / 'slots/s/coordinator/META.json').exists() and not (tmp_path / 'removed').exists()


@pytest.mark.parametrize('proof_file', ['META.json', 'FINGERPRINT'])
def test_pre_move_seal_proofs_must_be_regular_files(tmp_path, proof_file):
    # A seal proof is the role directory's own regular file: a symlink to a valid
    # proof elsewhere vouches for nothing.
    def build(root):
        role = _sealed_slot(root, instance='test', role='spark-expert')
        real = _sealed_slot(tmp_path / 'proofs', instance='test', role='spark-expert')
        (role / proof_file).unlink()
        (role / proof_file).symlink_to(real / proof_file)
    home, root, legacy = _pre_move_root(tmp_path, build)
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(root)])})
    assert result.returncode and 'vouches only for slots sealed for test' in result.stderr, result.stderr
    assert removed == [] and root.exists()
    # The claim refuses to adopt it the same way.
    script = cards.owner_marker_script(str(cards.cuteafd_paths.builds_root(cards.REPO) / 'wip-test'), 'task', 'test', 's', 'a' * 40)
    result = subprocess.run([sys.executable, '-c', script], env={**os.environ, 'HOME': str(home)}, text=True, capture_output=True)
    assert result.returncode and 'vouches only for slots sealed for this instance' in result.stderr
    assert not (root / '.wip-card-owner.json').exists()


def test_cleanup_verifies_registrations_before_removing_a_container(tmp_path):
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    _sealed_slot(root, instance='test', role='spark-expert')
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    (home / 'Developer/cuteafd/peerswarm.state/caches/wip-slots/test').mkdir(parents=True)
    (home / 'Developer/cuteafd/peerswarm.state/caches/wip-slots/test/s.json').write_text(json.dumps(dict(wip_instance='other', slot='s')))
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(root)])})
    assert result.returncode and 'refusing foreign registration' in result.stderr
    assert removed == [] and (root / 'slots/s').exists()


def test_cleanup_finds_a_container_that_still_mounts_the_legacy_root(tmp_path):
    home = tmp_path / 'home'
    legacy = home / LEGACY_BUILDS / 'wip-test'
    (legacy / 'slots/s/spark-expert').mkdir(parents=True)
    (legacy / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(legacy)])})
    assert result.returncode == 0, result.stderr
    assert not legacy.exists() and removed == [name]


@pytest.mark.parametrize('legacy_marker', [None, 'foreign'])
def test_cleanup_refuses_an_unowned_or_foreign_legacy_root(tmp_path, legacy_marker):
    # The legacy tree is read for cleanup only: without this task's marker it is
    # never removed, even when the canonical root is ours.
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    legacy = home / LEGACY_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    legacy.mkdir(parents=True)
    (legacy / 'keep').write_text('keep')
    if legacy_marker:
        (legacy / '.wip-card-owner.json').write_text(json.dumps(dict(task=legacy_marker, instance='test')))
    result, removed = _clean(tmp_path, home, {})
    assert result.returncode
    assert ('refusing foreign WIP root ' if legacy_marker else 'refusing unowned WIP root ') + str(legacy) in result.stderr
    assert (legacy / 'keep').exists() and root.exists()


def test_cleanup_refuses_a_container_mounting_another_root(tmp_path):
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    root.mkdir(parents=True)
    (root / '.wip-card-owner.json').write_text(json.dumps(dict(task='task', instance='test')))
    name = 'cuteafd-spark-expert-wip-test'
    result, removed = _clean(tmp_path, home, {name: (['WIP_INSTANCE=test'], [str(tmp_path / 'elsewhere')])})
    assert result.returncode and 'refusing foreign container' in result.stderr
    assert root.exists() and removed == []


def test_owner_marker_goes_to_the_hosts_canonical_root_and_honours_a_pre_move_claim(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    legacy = home / LEGACY_BUILDS / 'wip-test'
    env = {**os.environ, 'HOME': str(home)}
    owner = dict(task='task', instance='test')
    raptor_root = cards.cuteafd_paths.builds_root(cards.REPO) / 'wip-test'
    script = cards.owner_marker_script(str(raptor_root), 'task', 'test', 's', 'a' * 40)
    assert str(raptor_root) not in script  # a Spark never sees raptor's path
    result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads((root / '.wip-card-owner.json').read_text()) == owner
    assert not (home / '.cache').exists()  # nothing new under the pre-PeerSwarm root
    # A root built before the move holds slots sealed for the instance and no marker
    # of its own; the claim that went to the legacy tree still proves it is ours.
    (root / '.wip-card-owner.json').unlink()
    for slot in ('s', 'other'):
        _sealed_slot(root, slot=slot, instance='test', role='spark-expert')
    legacy.mkdir(parents=True)
    (legacy / '.wip-card-owner.json').write_text(json.dumps(owner))
    result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads((root / '.wip-card-owner.json').read_text()) == owner
    # ...but not for a payload it cannot vouch for.
    (root / '.wip-card-owner.json').unlink()
    (root / 'slots/unsealed/spark-expert').mkdir(parents=True)
    result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode and 'vouches only for slots sealed for this instance' in result.stderr
    assert not (root / '.wip-card-owner.json').exists()
    (legacy / '.wip-card-owner.json').write_text(json.dumps(dict(owner, task='foreign')))
    result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode and 'foreign WIP owner (pre-PeerSwarm marker)' in result.stderr
    assert not (root / '.wip-card-owner.json').exists()
    # raptor writes into its own configured builds root.
    (legacy / '.wip-card-owner.json').unlink()
    monkeypatch.setenv('CUTEAFD_BUILD_ROOT', str(tmp_path / 'raptor'))
    local_root = tmp_path / 'raptor/wip-test'
    script = cards.owner_marker_script(str(local_root), 'task', 'test', 's', 'a' * 40, local=True)
    result = subprocess.run([sys.executable, '-c', script], env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads((local_root / '.wip-card-owner.json').read_text()) == owner


def test_summary_medians_paired_not_ratio_of_medians():
    rows = [dict(card='c', arm=arm, repeat=i, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
            for i, values in enumerate(((10, 20), (100, 110), (20, 40)), 1) for arm, v in zip(('base', 'candidate'), values)]
    medians, paired = cards.summary_math(rows, ['base', 'candidate'])
    assert medians[0]['C1'] == 20
    assert medians[1]['C1'] == 40
    delta = next(p for p in paired if p['metric'] == 'C1')
    assert delta['median_delta'] == 10
    assert delta['median_percent'] == 100
    assert delta['pairs'] == 3
    rows[0]['simulated'] = True
    assert next(p for p in cards.summary_math(rows, ['base', 'candidate'])[1] if p['metric'] == 'C1')['pairs'] == 2


def test_pool_precheck_and_red_square():
    assert cards.admitted_pool('\x1b[3madmitted_pool_tokens\x1b[0m=1048576') == 1048576
    assert cards.admitted_pool('GLM admission placement=attention context; pool 2097152 tokens, 64 sequences') == 2097152
    png = cards.base64.b64decode(cards.red_square().split(',')[1])
    assert cards.struct.unpack('>II', png[16:24]) == (224, 224)


def _wip_function(name, end):
    text = (ROOT / 'wip.sh').read_text()
    start = text.index(name)
    helpers = text[text.index('# Native/AOT outputs are cached by input key'):text.index('build_coordinator() {')]
    return helpers + text[start:text.index(end, start)]


def _trace_tools(tmp_path, extra=None):
    tools = tmp_path / 'tools'
    tools.mkdir()
    # The export cache is cold: a native phase that requires every export to be
    # cached fails as export-cache.py does (exit 3) and the caller takes its turn.
    cold = 'case "$*" in *CUTEAFD_EXPORT_CACHE_REQUIRE_HIT=1*) exit 3;; esac\n'
    scripts = {
        'ssh': '#!/bin/sh\nprintf "ssh %s\\n" "$*" >> "$TRACE"\n' + cold + 'printf "image-id\\n"\n',
        'docker': '#!/bin/sh\nprintf "docker %s\\n" "$*" >> "$TRACE"\n' + cold + 'printf "image-id\\n"\n',
        'flock': '#!/bin/sh\nprintf "flock %s\\n" "$*" >> "$TRACE"\n',
        # hwlock stand-in: record the turn, then run the command it guards.
        'python3': '#!/bin/sh\ncase "$1" in */build-process.py) exec ' + sys.executable + ' "$@";; esac\nprintf "turn %s\\n" "$*" >> "$TRACE"\ncase "$*" in *waiting-serving*) exit 1;; esac\nwhile [ "$1" != -- ]; do shift; done; shift\nprintf "begin\\n" >> "$TRACE"\n"$@"\nrc=$?\nprintf "end\\n" >> "$TRACE"\nexit $rc\n',
        'timeout': '#!/bin/sh\nwhile [ "${1#-}" != "$1" ]; do shift; done; shift\nexec "$@"\n',
        **(extra or {})}
    for name, script in scripts.items():
        (tools / name).write_text(script)
        (tools / name).chmod(0o755)
    return tools


def test_spark_leg_does_not_reacquire_its_parent_resource(tmp_path):
    function = _wip_function('build_expert() (', '\n# Role builders end here.') + '\nnative_store_has() { return 1; }\n'
    text = (ROOT / 'wip.sh').read_text()
    tools = _trace_tools(tmp_path)
    home = tmp_path / 'home'
    (home / cards.cuteafd_paths.REMOTE_CACHE_ROOT).mkdir(parents=True, exist_ok=True)
    trace = tmp_path / 'trace'
    setup = f'''set -euo pipefail
repo_root={str(ROOT)!r}
sync_seed_source() {{ :; }}
release_die() {{ exit 2; }}
slot=test seed_host=rhea spark_container=owned SPARK_EXPERT_DOCKER_DEV=image
wip_spark_image_layers='[]'; declare -A wip_spark_image_ids=([rhea]=image)
wip_spark_tp_roles='tp3;tp6' bf16_families= audio_aot=OFF wip_pmul_spark=
'''
    subprocess.run(['bash', '-c', setup + function + '\nbuild_expert'], check=True,
                   env={**os.environ, 'HOME': str(home), 'PATH': str(tools) + ':' + os.environ['PATH'], 'TRACE': str(trace)})
    lines = trace.read_text().splitlines()
    rust = next(i for i, line in enumerate(lines) if line.endswith('/wip/output/expert rust'))
    assert not any(line.startswith('turn ') for line in lines)
    native = next(i for i, line in enumerate(lines) if line.endswith('/wip/output/expert native') and not line.startswith('turn '))
    finalize = next(i for i, line in enumerate(lines) if 'finalize-wip-slot.sh' in line)
    assert rust < native < finalize
    assert not any(line.startswith('flock') for line in lines)
    assert 'CUDA_VISIBLE_DEVICES=' in lines[native]


def test_coordinator_export_follows_rust_on_cpu(tmp_path):
    function = _wip_function('build_coordinator() {', '\nbuild_expert() (') + '\nnative_store_has() { return 1; }\n'
    tools = _trace_tools(tmp_path)
    trace = tmp_path / 'trace'
    setup = f'''set -euo pipefail
repo_root={str(ROOT)!r}
sync_local_source() {{ :; }}
release_die() {{ exit 2; }}
cuteafd_compiler_cache_warn() {{ :; }}
slot=test coordinator_container=owned COORDINATOR_DOCKER_DEV=image bf16_families= audio_aot=OFF
'''
    subprocess.run(['bash', '-c', setup + function + '\nbuild_coordinator all /frozen/source'], check=True,
                   env={**os.environ, 'PATH': str(tools) + ':' + os.environ['PATH'], 'TRACE': str(trace)})
    lines = trace.read_text().splitlines()
    rust = next(i for i, line in enumerate(lines) if line.endswith('/wip/output/coordinator rust'))
    native = next(i for i, line in enumerate(lines) if line.endswith('/wip/output/coordinator native'))
    assert rust < native
    assert 'CUDA_VISIBLE_DEVICES=' in lines[native]
    assert not any('hwlock.py --locks gpu1' in line for line in lines)
    wip = (ROOT / 'wip.sh').read_text()
    assert '/wip-export-gpu.lock' not in wip


def test_split_native_phase_requires_matching_rust_source_and_cache_mode():
    text = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    assert 'phase="${6:-all}"' in text
    assert '[[ "$phase" == native || "$phase" == export ]] || cuteafd_build_cache_cargo_offline' in text
    assert 'rust_phase_marker="$CARGO_TARGET_DIR-${host_isas[0]}/.wip-rust-phase-fingerprint"' in text
    assert '"$wip_rust_fingerprint ${host_isas[*]}" && -x "$(cuteafd_host_isa_daemon "$CARGO_TARGET_DIR" "${host_isas[0]}")"' in text
    assert '[[ "$phase" != rust ]] || exit 0' in text


def test_native_export_has_no_in_container_lock_compatibility():
    text = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    assert 'export_lock_fds' not in text
    assert 'flock -w 1800' not in text
    assert 'Hardware admission and lifetime are owned by wip.sh' in text


@pytest.mark.parametrize('matched', [False, True])
def test_explicit_nonce_overrides_auto_and_inherited(entry, tmp_path, monkeypatch, capsys, matched):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    args = ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--arm', 'base=b:s',
            '--state', str(state), '--nonce-seed', 'explicit seed', '--dry-run']
    args += ['--interleave', '--matched-prompts', '--arm', 'candidate=c:s'] if matched else ['--matrix']
    args += ['--probe', 'v41-min:', '--probe', 'base:v41-min:fabric']
    monkeypatch.setenv('CUTEAFD_BENCH_NONCE_SEED', 'inherited')
    monkeypatch.setattr(sys, 'argv', args)
    assert cards.main() == 0
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    assert all(job['nonce_seed'] == 'explicit seed' for job in jobs)
    assert all('observer' not in job['entry'] and 'console' not in job['probes'] for job in jobs)
    for job in jobs:
        dest = Path(job['state'])
        report = dest / 'reports' / 'one' / 'report.json'
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({'baseline': {'quality': {'checks': [], 'status': 'pass'}}}))
        logs = dest / 'smoke' / 'logs'
        logs.mkdir(parents=True)
        (logs / 'one.coordinator.log').write_text('matched benchmark prompt engine="d" prompt_tokens=48 '
            'prompt_token_hash=0123456789abcdef')
        (dest / 'console-frames.jsonl').write_text(json.dumps({'ev': [{'e': 'round', 't0': 0, 't1': 10, 'req': [[1, 4, 4, 2, 3, 0, 0]]}]}) + '\n')
        row = cards.summarize_job(job, 0)
        assert row['status'] == 'pass' and row['first_prompt_token_hash'] == '0123456789abcdef'
        assert row['requests'][0]['steps'] == 1
    output = capsys.readouterr().out
    assert "CUTEAFD_BENCH_NONCE_SEED='explicit seed'" in output
    assert 'inherited' not in output
    assert all(json.loads((Path(job['state']) / 'job.json').read_text())['nonce_seed'] == 'explicit seed' for job in jobs)


def test_arm_overrides_only_selected_arm_and_card(entry, tmp_path, monkeypatch, capsys):
    kit = tmp_path / 'kit'
    kit.mkdir()
    other = {**entry, 'name': 'other'}
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry, other])))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', 'other',
        '--interleave', '--repeats', '1', '--arm', 'off=b:s', '--arm', 'on=c:s', '--state', str(state),
        '--set', 'v41-min:PREFILL_PACKING=exact',
        '--arm-set', 'on:v41-min:PREFILL_PACKING=unrestricted',
        '--dry-run'])
    assert cards.main() == 0
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    for job in jobs:
        settings = job['entry']['set']
        base = cards.config(Path(job['state']) / 'base.config')
        if job['card'] == 'other':
            assert 'PREFILL_PACKING' not in settings
        else:
            enabled = job['arm'] == 'on'
            assert settings['PREFILL_PACKING'] == ('unrestricted' if enabled else 'exact')
            assert base['PREFILL_PACKING'] == settings['PREFILL_PACKING']
    assert '"PREFILL_PACKING": "unrestricted"' in capsys.readouterr().out


def test_arm_config_edits_apply_after_generation(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--matrix', '--arm', 'old=b:s', '--arm', 'new=c:s', '--state', str(state),
        '--arm-set', 'old:COORDINATOR_GPU=0', '--arm-unset', 'old:COORDINATOR_GPUS',
        '--arm-set', 'new:COORDINATOR_GPUS=1', '--arm-set', 'old:EMPTY=', '--dry-run'])
    assert cards.main() == 0
    for job in json.loads((state / 'plan.json').read_text())['jobs']:
        dest = Path(job['state'])
        settings = job['entry']['set']
        assert cards.config(dest / 'base.config') == settings
        assert json.loads((dest / 'matrix.json').read_text())['entries'][0]['set'] == settings
        assert json.loads((dest / 'job.json').read_text())['entry']['set'] == settings
        if job['arm'] == 'old':
            assert settings['COORDINATOR_GPU'] == '0' and settings['EMPTY'] == ''
            assert 'COORDINATOR_GPUS' not in settings
        else:
            assert settings['COORDINATOR_GPUS'] == '1' and 'COORDINATOR_GPU' not in settings


@pytest.mark.parametrize('key', ['MEDIA_FEATURES_DIR', 'AUDIO_FEATURES_DIR'])
def test_reference_feature_directory_is_an_isolated_arm_setting(entry, tmp_path, monkeypatch, key):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    features = tmp_path / 'sealed-features'
    features.mkdir()
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--matrix', '--arm', 'native=b:s', '--arm', 'reference=c:s',
        '--arm-wip', 'native=shared', '--arm-wip', 'reference=shared', '--state', str(state),
        '--arm-set', f'reference:{key}={features}', '--dry-run'])
    assert cards.main() == 0
    for job in json.loads((state / 'plan.json').read_text())['jobs']:
        settings = job['entry']['set']
        assert cards.config(Path(job['state']) / 'base.config') == settings
        if job['arm'] == 'reference':
            assert settings[key] == str(features)
        else:
            assert key not in settings


@pytest.mark.parametrize('extra,match', [
    (['--arm-set', 'foreign:MODEL_ID=x'], 'unknown override arm'),
    (['--arm-unset', 'foreign:MODEL_ID'], 'unknown override arm'),
    (['--arm-unset', 'base:API_KEY_FILE'], 'driver owns'),
    (['--arm-set', 'base:API_KEY_FILE=x'], 'driver owns'),
    (['--arm-unset', 'base:bad-key'], 'invalid override'),
    (['--arm-set', 'base:MODEL_ID=x', '--arm-unset', 'base:MODEL_ID'], 'both set and unset'),
])
def test_arm_config_edit_validation(entry, tmp_path, monkeypatch, extra, match):
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(_kit(tmp_path, entry)),
        '--cards', 'v41-min', '--matrix', '--arm', 'base=b:s', '--state', str(tmp_path / 'state'),
        '--dry-run', *extra])
    with pytest.raises(ValueError, match=match):
        cards.main()


@pytest.mark.parametrize('override,match', [('foreign:v41-min:MODEL_ID=x', 'unknown override arm'),
    ('base:foreign:MODEL_ID=x', 'selected cards'), ('base:v41-min:API_KEY_FILE=x', 'driver owns')])
def test_arm_override_validation(entry, tmp_path, monkeypatch, override, match):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'base=b:s', '--state', str(tmp_path / 'state'), '--arm-set', override, '--dry-run'])
    with pytest.raises(ValueError, match=match):
        cards.main()


@pytest.mark.parametrize('seed', [None, 'explicit'])
def test_runtime_seed_is_explicit_only(entry, tmp_path, monkeypatch, seed):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    args = ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'base=b:s', '--state', str(state),
            '--binary', sys.executable]
    if seed is not None:
        args += ['--nonce-seed', seed]
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setenv('CUTEAFD_BENCH_NONCE_SEED', 'inherited')
    monkeypatch.setattr(cards, 'assert_absent', lambda job: None)
    monkeypatch.setattr(cards, 'binary_supports', lambda *args: None)
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps(dict(slot=arm['slot'], seal_sha256='seal', artifact_manifest_sha256='artifacts')))
    seen = []
    def detached(cmd, log, exit_file, env):
        seen.append(env)
        exit_file.write_text('0\n')
        return SimpleNamespace(wait=lambda timeout=None: 0, pid=0)
    monkeypatch.setattr(cards, 'detached', detached)
    monkeypatch.setattr(cards, 'summarize_job', lambda job, code: dict(card=job['card'], arm=job['arm'], repeat=1, simulated=True, status='pass'))
    monkeypatch.setattr(cards, 'write_summary', lambda *args: None)
    assert cards.main() == 0
    assert seen[0].get('CUTEAFD_BENCH_NONCE_SEED') == seed


@pytest.mark.parametrize('status', ['pass', 'fail', 'failed'])
def test_summary_extracts_exact_cache_check(entry, tmp_path, status):
    job = make(entry, tmp_path)
    report = Path(job['state']) / 'reports' / 'one' / 'report.json'
    report.parent.mkdir(parents=True)
    check = {'id': 'cache_exact', 'status': status, 'summary': 'byte-exact restore'}
    report.write_text(json.dumps({'baseline': {'quality': {'checks': [check], 'status': status}}}))
    row = cards.summarize_job(job, 0)
    assert row['cache'] == check
    assert row['status'] == ('pass' if status == 'pass' else 'failed')


def test_shared_wip_same_slot_and_distinct_serving_instances(entry, tmp_path):
    arms = cards.arms_from(['off=usage-off:s', 'on=usage-on:s'])
    cards.shared_wip(arms,['off=usage-build','on=usage-build'],[],1)
    jobs = [cards.generate(entry,n,a,tmp_path,tmp_path/'api-key',{},set(),None,1) for n,a in arms.items()]
    assert {j['entry']['set']['WIP_INSTANCE'] for j in jobs} == {'usage-build'}
    assert len({j['entry']['set']['INSTANCE'] for j in jobs}) == 2
    # A base and a candidate sealed in different slots of one instance.
    split = cards.arms_from(['base=peer-base:9', 'cand=peer-cand:8'])
    cards.shared_wip(split,['base=one-build','cand=one-build'],[],1)
    split_jobs = {n: cards.generate(entry,n,a,tmp_path,tmp_path/'api-key',{},set(),None,1) for n,a in split.items()}
    assert {j['entry']['set']['WIP_INSTANCE'] for j in split_jobs.values()} == {'one-build'}
    assert len({j['entry']['set']['INSTANCE'] for j in split_jobs.values()}) == 2
    assert {n: j['entry']['run_args'][1] for n, j in split_jobs.items()} == {'base': '9', 'cand': '8'}
    for builds,parallel in [(['off=HEAD'],1),([],2)]:
        with pytest.raises(ValueError,match='refuses'):
            cards.shared_wip(cards.arms_from(['off=off:s']),['off=shared'],builds,parallel)


def test_shared_external_wip_cleanup_never_deletes_build(monkeypatch):
    monkeypatch.setattr(cards,'cleanup_script',lambda *a: pytest.fail('external build cleanup'))
    cards.cleanup({'off':{'instance':'off','slot':'s','wip_instance':'shared'},'on':{'instance':'on','slot':'s','wip_instance':'shared'}},'task',False)


@pytest.mark.parametrize('dry', [True, False])
def test_release_arm_uses_same_launcher_without_wip(entry, tmp_path, monkeypatch, dry):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    argv = ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave',
            '--repeats', '1', '--arm', 'candidate=v3s1a-c:s',
            '--arm-release', 'release=v3s1a-release:v2.0.0', '--state', str(state),
            '--repo', '/same-candidate-launcher', '--binary', sys.executable]
    if dry:
        argv.append('--dry-run')
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(cards, 'assert_absent', lambda job: None)
    monkeypatch.setattr(cards, 'binary_supports', lambda *args: None)
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps(
        dict(image='release', image_id='sha256:abc', repo_digests=['digest']) if 'release' in arm
        else dict(slot='s', seal_sha256='seal', artifact_manifest_sha256='artifacts')))
    commands = []
    def detached(cmd, log, exit_file, env):
        commands.append(cmd)
        exit_file.write_text('0\n')
        return SimpleNamespace(wait=lambda timeout=None: 0, pid=0)
    monkeypatch.setattr(cards, 'detached', detached)
    monkeypatch.setattr(cards, 'summarize_job', lambda job, code: dict(card=job['card'], arm=job['arm'], repeat=1, simulated=True, status='pass'))
    monkeypatch.setattr(cards, 'write_summary', lambda *args: None)
    assert cards.main() == 0
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    release = next(job for job in jobs if job['arm'] == 'release')
    assert release['entry']['run_args'] == []
    values = release['entry']['set']
    assert 'WIP_INSTANCE' not in values and 'WIP_ROOT' not in values
    assert values['COORDINATOR_DOCKER_INFERENCE'] == 'ghcr.io/tpurtell/cuteafd-coordinator:v2.0.0'
    assert values['SPARK_EXPERT_DOCKER_INFERENCE'] == 'ghcr.io/tpurtell/cuteafd-spark-expert:v2.0.0'
    assert jobs[0]['entry']['run_args'] == ['--wip', 's']
    assert all(cmd[cmd.index('--repo') + 1] == '/same-candidate-launcher' for cmd in commands)
    if not dry:
        saved = json.loads((Path(release['state']) / 'job.json').read_text())
        assert saved['artifacts']['raptor']['image_id'] == 'sha256:abc'


@pytest.mark.parametrize('dense', [False, True])
def test_release_arm_worker_image_only_for_spark_entries(entry, tmp_path, dense):
    if dense:
        entry = dict(entry, name='dense-min', family='qwen3_5', sparks=[],
                     set={'SPARK_COUNT': '0', 'ADDR': '0.0.0.0:8501'})
    arm = cards.arms_from([], ['release=r:v2.0.0'])['release']
    job = cards.generate(entry, 'release', arm, tmp_path, tmp_path / 'key', {}, set(), None, 1)
    values = job['entry']['set']
    assert job['entry']['run_args'] == []
    assert values['COORDINATOR_DOCKER_INFERENCE'] == 'ghcr.io/tpurtell/cuteafd-coordinator:v2.0.0'
    assert ('SPARK_EXPERT_DOCKER_INFERENCE' in values) == (not dense)
    if not dense:
        assert values['SPARK_EXPERT_DOCKER_INFERENCE'] == 'ghcr.io/tpurtell/cuteafd-spark-expert:v2.0.0'
    else:
        assert 'EXPERT_PORT' not in values


def test_release_arm_validation_and_cleanup(entry, tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='unique'):
        cards.arms_from(['base=b:s'], ['base=r:v2.0.0'])
    with pytest.raises(ValueError, match='unique'):
        cards.arms_from(['base=b:s'], ['release=b:v2.0.0'])
    with pytest.raises(ValueError, match='invalid release'):
        cards.arms_from([], ['release=r:v2.0.0/other'])
    arms = cards.arms_from([], ['release=r:v2.0.0'])
    with pytest.raises(ValueError, match='invalid --arm-wip'):
        cards.shared_wip(arms, ['release=shared'], [], 1)
    with pytest.raises(ValueError, match='refuses release'):
        cards.build_arms({'release': 'HEAD'}, arms, [entry], tmp_path, 'task', True)
    monkeypatch.setattr(cards, 'cleanup_script', lambda *a: pytest.fail('release cleanup'))
    cards.cleanup(arms, 'task', False)


def test_release_arm_checks_local_and_remote_images(monkeypatch):
    calls = []
    monkeypatch.setattr(cards, 'run', lambda cmd: calls.append(cmd) or SimpleNamespace(
        stdout=json.dumps([dict(Id='sha256:abc', RepoDigests=['digest'])])))
    arm = cards.arms_from([], ['release=r:v2.0.0'])['release']
    for host in ('raptor', 'kiwi'):
        meta = json.loads(cards.slot_check(arm, host))
        assert meta['image_id'] == 'sha256:abc'
    assert calls[0] == ['docker', 'image', 'inspect', 'ghcr.io/tpurtell/cuteafd-coordinator:v2.0.0']
    assert calls[1][:4] == ['ssh', '-o', 'BatchMode=yes', 'kiwi']
    assert 'cuteafd-spark-expert:v2.0.0' in calls[1][-1]


def _sealed_slot(root, slot='s', role='coordinator', instance='inst'):
    import hashlib
    p = root / 'slots' / slot / role
    (p / 'workspace/.cuteafd-wip').mkdir(parents=True)
    (p / 'SOURCE_SHA256SUMS').write_text('source\n')
    (p / 'workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS').write_text('artifacts\n')
    meta = json.dumps(dict(slot=slot, role=role, wip_instance=instance,
        source_manifest_sha256=hashlib.sha256(b'source\n').hexdigest(),
        artifact_manifest_sha256=hashlib.sha256(b'artifacts\n').hexdigest())).encode()
    (p / 'META.json').write_bytes(meta)
    (p / 'FINGERPRINT').write_text(hashlib.sha256(meta).hexdigest() + '\n')
    return p


def test_slot_check_reads_host_root_without_any_container(tmp_path, monkeypatch):
    # A build stops its WIP containers; the seal check reads the bind-mounted
    # root on the host and never execs, starts or needs a container.
    root = tmp_path / 'wip-inst'
    slot = _sealed_slot(root)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    log = tmp_path / 'docker.log'
    (bin_dir / 'docker').write_text(f'#!/bin/sh\necho "$@" >> {log}\nexit 1\n')
    (bin_dir / 'docker').chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    arm = dict(instance='serving', wip_instance='inst', slot='s', root=str(root))
    meta = json.loads(cards.slot_check(arm, 'raptor'))
    assert meta['seal_source'] == 'host:' + str(slot)
    assert not log.exists()
    # Without a recorded root: the stopped container's /wip mount, inspected only.
    arm.pop('root')
    (bin_dir / 'docker').write_text(f'#!/bin/sh\necho "$@" >> {log}\n[ "$1" = inspect ] && echo {root}\n')
    meta = json.loads(cards.slot_check(arm, 'raptor'))
    assert meta['seal_source'] == 'host:' + str(slot)
    assert all(line.startswith('inspect ') for line in log.read_text().splitlines())
    # Integrity checks are unchanged: a tampered artifact manifest is refused.
    (slot / 'workspace/.cuteafd-wip/ARTIFACT_SHA256SUMS').write_text('changed\n')
    with pytest.raises(ValueError, match='raptor: missing or unsealed WIP slot serving:s: .*ARTIFACT_SHA256SUMS seal mismatch'):
        cards.slot_check(arm, 'raptor')


@pytest.mark.parametrize('pcm_audio', [False, True])
def test_slot_check_attests_pcm_symbol_independently(tmp_path, monkeypatch, pcm_audio):
    root = tmp_path / 'wip-inst'
    _sealed_slot(root)
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    symbols = '0000 T cuteafd_audio_required\n'
    if pcm_audio:
        symbols += '0001 T cuteafd_pcm_required\n'
    nm = bin_dir / 'nm'
    nm.write_text('#!/bin/sh\ncat <<\'SYMBOLS\'\n' + symbols + 'SYMBOLS\n')
    nm.chmod(0o755)
    monkeypatch.setenv('PATH', f'{bin_dir}:{os.environ["PATH"]}')
    meta = json.loads(cards.slot_check(dict(instance='inst', slot='s', root=str(root)), 'raptor'))
    assert meta['contents']['audio'] is True
    assert meta['contents']['pcm_audio'] is pcm_audio


def _kit(tmp_path, *entries):
    kit = tmp_path / 'kit'
    kit.mkdir(exist_ok=True)
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=list(entries))))
    return kit


def test_panels_levels_and_post_load_reach_every_job(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave', '--repeats', '1',
        '--arm', 'a=b:s', '--arm', 'c=d:s', '--state', str(state), '--panels', 'none', '--levels', '1,16', '--post-load-c1', '--dry-run'])
    assert cards.main() == 0
    for job in json.loads((state / 'plan.json').read_text())['jobs']:
        matrix = json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]
        assert matrix['profile'] == 'panels:'
        assert matrix['levels'] == [1, 16] and matrix['post_load_c1'] is True


def test_panels_none_with_a_probe_is_a_readiness_run(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'none', '--probe', 'v41-min:console', '--dry-run'])
    assert cards.main() == 0
    job = json.loads((state / 'plan.json').read_text())['jobs'][0]
    entry = json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]
    assert entry['profile'] == 'panels:' and entry['baseline'] is False


def test_post_load_repeat_reaches_every_job(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave', '--repeats', '1',
        '--arm', 'a=b:s', '--arm', 'c=d:s', '--state', str(state), '--panels', 'none', '--levels', '1,16', '--post-load-c1',
        '--post-load-repeat', '--dry-run'])
    assert cards.main() == 0
    for job in json.loads((state / 'plan.json').read_text())['jobs']:
        matrix = json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]
        assert matrix['post_load_c1'] is True and matrix['post_load_repeat'] is True


@pytest.mark.parametrize('tokens', ['1536', '0'])
def test_sweep_tokens_reach_every_job(entry, tmp_path, monkeypatch, tokens):
    """0 is the omit-max_tokens probe (#951); any value reaches every job as given."""
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave', '--repeats', '1',
        '--arm', 'a=b:s', '--arm', 'c=d:s', '--state', str(state), '--panels', 'none', '--levels', '1,16',
        '--sweep-tokens', tokens, '--dry-run'])
    assert cards.main() == 0
    for job in json.loads((state / 'plan.json').read_text())['jobs']:
        matrix = json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]
        assert matrix['sweep_tokens'] == int(tokens)


@pytest.mark.parametrize('extra,match', [(['--post-load-c1'], 'needs --levels'),
    (['--levels', '1,16', '--post-load-repeat'], 'needs --post-load-c1'), (['--panels', 'none'], 'runs nothing'),
    (['--sweep-tokens', '1536'], 'needs --levels'), (['--levels', '1,16', '--sweep-tokens', '-1'], '1..8192'),
    (['--levels', '1,16', '--sweep-tokens', '8193'], '1..8192'),
    (['--levels', '1,1'], 'distinct'), (['--panels', 'bogus'], 'unknown requested panel')])
def test_subset_flags_refuse_nonsense(entry, tmp_path, monkeypatch, extra, match):
    kit = _kit(tmp_path, entry)
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(tmp_path / 'state'), *extra, '--dry-run'])
    with pytest.raises((SystemExit, ValueError), match=None) as caught:
        cards.main()
    if caught.type is ValueError:
        assert match in str(caught.value)


def test_profile_dir_is_per_job_and_driver_owned(entry, tmp_path):
    job = cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key',
                         {'PROFILE': 'expert-timing,transport-timing'}, set(), None, 1)
    values = job['entry']['set']
    assert values['PROFILE_DIR'] == str(Path(job['state']) / 'profile')
    assert (Path(job['state']) / 'profile').is_dir()
    assert 'PROFILE_DIR=' + values['PROFILE_DIR'] in (Path(job['state']) / 'base.config').read_text()
    with pytest.raises(ValueError, match='PROFILE_DIR is owned by the driver'):
        cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {'PROFILE_DIR': '/x'}, set(), None, 1)


def test_profile_collection_pulls_each_spark_and_records_failures(entry, tmp_path, monkeypatch):
    job = cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {'PROFILE': 'expert-timing'}, set(), None, 1)
    seen = []
    def fake(cmd, **kwargs):
        seen.append(cmd)
        if 'emu:' in cmd[-2]:
            raise subprocess.CalledProcessError(23, cmd, stderr='no such dir')
        Path(cmd[-1], 'expert-timing-' + cmd[-2].split(':')[0] + '-rank0.jsonl').write_text('{}\n')
    monkeypatch.setattr(cards.subprocess, 'run', fake)
    result = cards.collect_profile(job)
    assert [c[-2].split(':')[0] for c in seen] == ['ostrich', 'dodo', 'emu']
    assert result['hosts']['emu'].startswith('failed') and result['hosts']['ostrich'] == 'collected'
    assert 'expert-timing-dodo-rank0.jsonl' in result['files']


def test_nsys_profile_frames_the_sweep_with_a_window(entry, tmp_path):
    with pytest.raises(ValueError, match='PROFILE=nsys and PROFILE_SPARK=nsys capture the timed sweep'):
        cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {'PROFILE': 'nsys'}, set(), None, 1)
    job = cards.generate({**entry, 'levels': [1]}, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key',
                         {'PROFILE': 'nsys,draft-timing'}, set(), None, 1)
    window = job['entry']['window']
    coordinator = 'cuteafd-coordinator-' + job['entry']['set']['INSTANCE']
    assert window['open']['argv'] == ['docker', 'exec', coordinator, '/usr/local/cuda/bin/nsys', 'start', '--session=cuteafd-profile']
    assert window['close']['argv'][-2:] == ['stop', '--session=cuteafd-profile']
    assert window['open']['required'] and window['close']['required']
    matrix = json.loads((Path(job['state']) / 'matrix.json').read_text())
    assert matrix['entries'][0]['window'] == window
    # Other switches add no window.
    plain = cards.generate({**entry, 'levels': [1]}, 'b', dict(instance='q', slot='s'), tmp_path, tmp_path / 'key',
                           {'PROFILE': 'expert-timing'}, set(), None, 1)
    assert 'window' not in plain['entry']


def test_census_final_sample_hook_composes_with_profiler(entry, tmp_path):
    job = cards.generate({**entry, 'levels': [1]}, 'a', dict(instance='p', slot='s'),
                         tmp_path, tmp_path / 'key', {'PROFILE': 'census,nsys'}, set(), None, 1)
    close = job['entry']['window']['close']
    assert '--census-final-sample' in ' '.join(close['argv'])
    assert 'stop --session=cuteafd-profile' in ' '.join(close['argv'])
    assert close['required']
    plain = cards.generate({**entry, 'levels': [1]}, 'b', dict(instance='q', slot='s'),
                           tmp_path, tmp_path / 'key', {'PROFILE': 'census'}, set(), None, 1)
    assert '--census-final-sample' in plain['entry']['window']['close']['argv']


def test_census_marker_uses_server_clock_and_is_idempotent(tmp_path, monkeypatch):
    job = {'state': str(tmp_path), 'entry': {'name': 'test'}}
    log = tmp_path / 'smoke/logs/test.coordinator.log'
    log.parent.mkdir(parents=True)
    log.write_text('2026-11-04T12:00:01.000000Z INFO cuteafd::thermal: current={"queried_s":1.0}\n')
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost:8500')
    monkeypatch.setattr(cards, 'http', lambda url, path: {'now_s': 32.0, 'current': {'queried_s': 31.0}})
    monkeypatch.setattr(cards.time, 'time', lambda: pytest.fail('client clock must not timestamp census marker'))
    cards.census_final_sample(job)
    cards.merge_census_marker(job)
    cards.merge_census_marker(job)
    text = log.read_text()
    assert text.count('final server thermal sample') == 1
    assert '2026-11-04T12:00:32.000000Z INFO cuteafd::bench_census:' in text
    log.write_text('no server clock anchors\n')
    with pytest.raises(ValueError, match='clock anchors'):
        cards.merge_census_marker(job)


def test_census_marker_accepts_teardown_anchor_after_final_sample(tmp_path):
    # A teardown thermal query logged after the final census sample is still a
    # valid clock anchor; only a sample older than every anchor is rejected.
    job = {'state': str(tmp_path), 'entry': {'name': 'test'}}
    log = tmp_path / 'smoke/logs/test.coordinator.log'
    log.parent.mkdir(parents=True)
    (tmp_path / 'census-final-thermal.json').write_text(json.dumps({'now_s': 32.0}))
    log.write_text('2026-11-04T12:00:01.000000Z INFO cuteafd::thermal: current={"queried_s":1.0}\n'
                   '2026-11-04T12:00:33.625000Z INFO cuteafd::thermal: current={"queried_s":33.625}\n')
    cards.merge_census_marker(job)
    assert '2026-11-04T12:00:32.000000Z INFO cuteafd::bench_census:' in log.read_text()
    (tmp_path / 'census-final-thermal.json').write_text(json.dumps({'now_s': 0.5}))
    log.write_text('2026-11-04T12:00:01.000000Z INFO cuteafd::thermal: current={"queried_s":1.0}\n')
    with pytest.raises(ValueError, match='precedes every daemon thermal anchor'):
        cards.merge_census_marker(job)


@pytest.mark.parametrize('now', [True, -1, float('nan'), float('inf'), '32'])
def test_census_final_sample_rejects_invalid_clock(tmp_path, monkeypatch, now):
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost:8500')
    monkeypatch.setattr(cards, 'http', lambda url, path: {'now_s': now})
    with pytest.raises(ValueError, match='server clock'):
        cards.census_final_sample({'state': str(tmp_path)})
    assert not (tmp_path / 'census-final-thermal.json').exists()


def test_session_name_matches_the_launcher():
    text = (ROOT / 'scripts/lib/release-common.sh').read_text()
    assert f'RELEASE_NSYS_SESSION={cards.NSYS_SESSION}\n' in text


def test_profiler_reports_are_summarized_by_name_and_size(entry, tmp_path, monkeypatch):
    entry = {**entry, 'sparks': [], 'set': {**entry['set'], 'SPARK_COUNT': '0'}, 'levels': [1], 'profile': 'panels:'}
    job = cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {'PROFILE': 'nsys'}, set(), None, 1)
    profile = Path(job['entry']['set']['PROFILE_DIR'])
    sweep = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name'] / 'sweep.json'
    sweep.parent.mkdir(parents=True)
    sweep.write_text(json.dumps({'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 50.0}]}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and 'produced no .nsys-rep report' in row['error']
    (profile / 'nsys-raptor.nsys-rep').write_bytes(b'x' * 3 * 2**20)
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass', row
    assert row['profile']['reports'] == [{'name': 'nsys-raptor.nsys-rep', 'bytes': 3 * 2**20}]
    cards.write_summary(tmp_path, [row], {'a': {}})
    assert 'nsys-raptor.nsys-rep (3.0 MiB)' in (tmp_path / 'summary.md').read_text()


def test_expert_routes_profile_needs_a_route_log(entry, tmp_path):
    entry = {**entry, 'sparks': [], 'set': {**entry['set'], 'SPARK_COUNT': '0'}, 'levels': [1], 'profile': 'panels:'}
    job = cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key',
                         {'PROFILE': 'expert-routes'}, set(), None, 1)
    profile = Path(job['entry']['set']['PROFILE_DIR'])
    sweep = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name'] / 'sweep.json'
    sweep.parent.mkdir(parents=True)
    sweep.write_text(json.dumps({'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 50.0}]}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and 'PROFILE=expert-routes wrote no route log' in row['error']
    (profile / 'expert-routes-raptor.jsonl').write_text('{"event": "expert_routes"}\n')
    (profile / 'expert-input-raptor-00000.safetensors').write_bytes(b'x')
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass', row
    assert row['profile']['expert_routes'] == [{'name': 'expert-routes-raptor.jsonl', 'bytes': 27}]
    assert row['profile']['expert_inputs'] == 1


def test_sweep_rows_and_sweep_only_jobs(entry, tmp_path):
    entry = {**entry, 'profile': 'panels:', 'levels': [1, 16], 'post_load_c1': True}
    job = make(entry, tmp_path)
    sweep = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name'] / 'sweep.json'
    sweep.parent.mkdir(parents=True)
    sweep.write_text(json.dumps({'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 50.0},
        {'c': 16, 'phase': 'levels', 'aggregate_tok_s': 400.0}, {'c': 1, 'phase': 'post_load', 'aggregate_tok_s': 47.5}]}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass', row
    assert (row['sweep C1'], row['sweep C16'], row['post-load C1']) == (50.0, 400.0, 47.5)
    assert row.get('C1') is None  # the baseline's C1 is a different measurement


def test_verify_shapes_reach_every_job_alone_and_frame_nsys(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'none', '--verify-shapes', '4x8; 5,4x7;4x8@64', '--verify-context', '2048',
        '--verify-repeats', '10', '--dry-run'])
    assert cards.main() == 0
    job = json.loads((state / 'plan.json').read_text())['jobs'][0]
    matrix = json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]
    assert matrix['sweep_verify'] == dict(shapes=['4x8', '5,4x7', '4x8@64'], context=2048, repeats=10)
    assert matrix['profile'] == 'panels:' and 'levels' not in matrix
    for argv in (['--verify-shapes', '4x8', '--levels', '8'], ['--verify-shapes', '4x0x'], ['--verify-repeats', '3']):
        monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
            '--state', str(tmp_path / 'bad'), '--panels', 'none', *argv, '--dry-run'])
        with pytest.raises(SystemExit):
            cards.main()
    profiled = cards.generate({**entry, 'sweep_verify': dict(shapes=['4x8'])}, 'a', dict(instance='p', slot='s'), tmp_path,
                              tmp_path / 'key', {'PROFILE': 'nsys'}, set(), None, 1)
    assert profiled['entry']['window']['open']['argv'][-2:] == ['start', '--session=cuteafd-profile']


def test_verify_sweep_rows_and_isolation_failure(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:', 'sweep_verify': dict(shapes=['4x8', '5,4x7'])}, tmp_path)
    sweep = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name'] / 'sweep.json'
    sweep.parent.mkdir(parents=True)
    sample = lambda shape, r, b, ms: dict(shape=shape, real_rows=r, natural_bucket=b, bucket=b, contexts=[1024] * 8,
        replay_ready=True, graphed=True, graph=dict(captures=0, misses=0, eager_runs=0), warmups=3,
        verify_ms=[ms + 0.2, ms, ms + 0.1], select_ms=[0.3, 0.2, 0.4])
    verify = dict(record=dict(family='glm5_flash', timing_scope='x', samples=[sample('4x8', 32, 32, 40.0), sample('5,4x7', 33, 64, 45.0)]),
                  warm=dict(family='glm5_flash', timing_scope='x', samples=[]), isolation=dict(passed=True, reference_tokens=16,
                  restored_cached_tokens=2000))
    sweep.write_text(json.dumps({'points': [], 'verify': verify}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass', row
    assert [(r['R'], r['B'], r['verify_ms'], r['select_ms'], r['contexts']) for r in row['verify_shapes']] == \
        [(32, 32, 40.1, 0.3, [1024]), (33, 64, 45.1, 0.3, [1024])]
    verify['isolation']['passed'] = False
    sweep.write_text(json.dumps({'points': [], 'verify': verify}))
    assert cards.summarize_job(job, 0)['status'] == 'failed'


def test_binary_without_sweep_fields_is_refused(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    monkeypatch.setattr(cards.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stderr='  v41 family=x set={}', stdout=''))
    with pytest.raises(ValueError, match='predates smoke fields levels, post_load_c1'):
        cards.binary_supports('/old/cuteafd', ROOT, job, ['levels', 'post_load_c1'])
    monkeypatch.setattr(cards.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stderr='levels=Some([1]) post_load_c1=true', stdout=''))
    cards.binary_supports('/new/cuteafd', ROOT, job, ['levels', 'post_load_c1'])


def test_old_runner_without_server_prelude_is_refused_before_hardware(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    for marker in ['', 'warm_prelude=client-local']:
        monkeypatch.setattr(cards.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stderr=marker, stdout=''))
        with pytest.raises(ValueError, match='/old/cuteafd lacks the server-owned warm prelude'):
            cards.binary_supports('/old/cuteafd', ROOT, job, ['warm_prelude'])
    monkeypatch.setattr(cards.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stderr='warm_prelude=server-v1', stdout=''))
    cards.binary_supports('/new/cuteafd', ROOT, job, ['warm_prelude'])


def test_toolchain_hash_matches_canonical_head_identity():
    canonical = subprocess.run([sys.executable, str(ROOT / 'scripts/build/dev-toolchain.py')],
                               capture_output=True, text=True, check=True).stdout.strip()
    assert cards.toolchain_hash('HEAD') == canonical


def test_toolchain_hash_legacy_revisions_keep_the_original_inputs(monkeypatch):
    import hashlib
    inputs = ('docker/Dockerfile.dev', 'docker/entrypoint.sh',
              'scripts/build/install-dev-cache-tools.sh', 'scripts/build/dev-toolchain.py')
    blobs = {name: b'# legacy input\n' for name in inputs}
    expected = hashlib.sha256()
    for name in inputs:
        expected.update(name.encode() + b'\0' + blobs[name] + b'\0')
    monkeypatch.setattr(cards.subprocess, 'run', lambda argv, **kwargs:
                        SimpleNamespace(returncode=0, stdout=blobs[argv[-1].split(':', 1)[1]]))
    assert cards.toolchain_hash('legacy') == expected.hexdigest()[:16]


def test_build_config_is_staging_only_with_card_overrides_and_tagged_images(tmp_path, monkeypatch):
    # #72: a 4-Spark MiMo card was staged on six hosts with SPARK_TP=6 forced into
    # the build config, its --set overrides were ignored and untagged dev images
    # were used. Export scope comes from the card; TP never from the staging set.
    kit = ROOT / 'scripts/bench/kits/gate'
    card = cards.load_cards(kit, ['mimo26-flash-max'])[0]
    card['set']['RTX_EXPERT_LAYERS'] = '0'
    arms = cards.arms_from(['baseline=x:a', 'candidate=y:b'])
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'native-phase')
    cards.build_arms({'baseline': 'HEAD', 'candidate': 'HEAD'}, arms, [card], tmp_path, 'task', True)
    cfg = cards.config(tmp_path / 'build-candidate.config')
    assert 'SPARK_TP' not in cfg and 'SPARK_EP' not in cfg
    assert cfg['RTX_EXPERT_LAYERS'] == '0' and cfg['MODEL_ID'].startswith('XiaomiMiMo/')
    tag = 'tc-' + subprocess.run([sys.executable, str(ROOT / 'scripts/build/dev-toolchain.py')], capture_output=True, text=True).stdout.strip()
    assert cfg['COORDINATOR_DOCKER_DEV'] == 'cuteafd-coordinator-dev:' + tag
    assert cfg['SPARK_EXPERT_DOCKER_DEV'] == 'cuteafd-spark-expert-dev:' + tag
    scopes = cards.build_scopes([card])
    assert scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'mimof=4'
    assert scopes['CUTEAFD_WIP_AUDIO_AOT'] == 'ON'
    assert cards.slot_needs(card) == {'coordinator': ['fp8/fp8-mimof'], 'spark': ['fp8/fp8-mimof'], 'audio': True,
                                      'tp_role': None, 'nvfp4': False}


@pytest.mark.parametrize('audio,enabled', [(None, True), ('auto', True), ('on', True), ('off', False)])
def test_muse_audio_scope_matches_card_request(tmp_path, audio, enabled):
    cfg = tmp_path / 'muse.config'
    cfg.write_text('FAMILY=muse_spark\nMODEL_ID=wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-Core-K6\nSPARK_COUNT=4\n')
    card = dict(family='muse_spark', config=str(cfg), gpus=[0], sparks=['ostrich', 'dodo', 'emu', 'kiwi'],
                set={} if audio is None else dict(AUDIO=audio))
    scopes = cards.build_scopes([card])
    assert (scopes.get('CUTEAFD_WIP_AUDIO_AOT') == 'ON') == enabled
    assert cards.slot_needs(card)['audio'] == enabled


@pytest.mark.parametrize('size,gpus,count', [('min', [0], 4), ('max', [0, 1], 6)])
def test_gate_muse_cards_use_real_hosts_and_native_defaults(size, gpus, count):
    kit = ROOT / 'scripts/bench/kits/gate'
    card = cards.load_cards(kit, [f'muse-spark-exl3-k4-mc-{size}'])[0]
    values = {**cards.config(card['config']), **card['set']}
    hosts = ['ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'][:count]
    assert card['family'] == 'muse_spark' and card['gpus'] == gpus
    assert card['sparks'] == hosts and values['SPARK_COUNT'] == str(count)
    assert values['MODEL_ID'] == 'wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC'
    assert values['MODEL_REVISION'] == 'cc5dc2537083177e3f02ea0b2d9dfc179d40425c'
    assert values['SPECULATOR'] == 'dflash2' and values['POOL_TOKENS'] == 'auto'
    assert values['VISION'] == ('spark' if size == 'min' else 'auto')
    assert values['AUDIO'] == 'auto'
    for rank, host in enumerate(hosts):
        assert values[f'SPARK_{rank}_HOST'] == host
        assert values[f'SPARK_{rank}_LANE_A'] == f'10.55.0.{rank + 1}'
    entries = [entry for matrix in kit.glob('matrix-*.json')
               for entry in json.loads(matrix.read_text())['entries']]
    for key in ('ADDR', 'EXPERT_PORT'):
        assert sum(entry.get('set', {}).get(key) == values[key] for entry in entries) == 1
    # The retired standalone Core-K6 checkpoint has no gate card.
    with pytest.raises(ValueError, match='unknown cards'):
        cards.load_cards(kit, [f'muse-spark-exl3-{size}'])


def test_gate_kit_cards_load_live_matrix_checkpoints():
    # 2026-11-23: a retired gate card loaded the 635 GB official Step-5 FP8
    # release off the NAS. Every card must load a checkpoint the published
    # matrix still carries as a live cell (current, held or pending), and must
    # not be a card the matrix lists as retired.
    kit = ROOT / 'scripts/bench/kits/gate'
    published = json.loads((ROOT / 'benchmarks/current-matrix.json').read_text())
    live = {row['checkpoint'] for row in published['cells']
            if any(row[column]['status'] != 'na' for column in ('1rtx', '2rtx'))}
    retired = {entry['name'] for entry in published['retired']}
    names = [entry['name'] for matrix in sorted(kit.glob('matrix-*.json'))
             for entry in json.loads(matrix.read_text())['entries']]
    assert names
    stale = {}
    for card in cards.load_cards(kit, names):
        model = {**cards.config(card['config']), **card['set']}.get('MODEL_ID')
        if model not in live:
            stale[card['name']] = model
    assert not stale, f'gate cards load checkpoints that are not live in current-matrix.json: {stale}'
    # Nor may a card sit on a (checkpoint, layout) cell the matrix retired. A
    # retired-list name alone is history (e.g. a v3 card on the same config);
    # what removes a card is its own cell's retirement.
    for card in cards.load_cards(kit, names):
        model = {**cards.config(card['config']), **card['set']}['MODEL_ID']
        row = next(row for row in published['cells'] if row['checkpoint'] == model)
        cell = row[f"{len(card['gpus'])}rtx"]
        assert not (cell['status'] == 'na' and cell.get('reason', '').lower().startswith('retired')), \
            f"{card['name']}: its {len(card['gpus'])}rtx cell is retired ({cell['reason']})"
    assert retired  # names the matrix retired are history, not gate cards by themselves


@pytest.mark.parametrize('size,count', [('min', 4), ('max', 6)])
def test_gate_muse_mc_cards_are_separate_from_legacy_support(size, count):
    card = cards.load_cards(ROOT / 'scripts/bench/kits/gate', [f'muse-spark-exl3-k4-mc-{size}'])[0]
    values = {**cards.config(card['config']), **card['set']}
    assert card['config'].endswith(f'muse-spark-exl3-k4-mc-{size}.config')
    assert values['MODEL_ID'] == 'wrldsuksgo2mars/Muse-Spark-Open-EXL3-K4-MC'
    assert values['CORE_VIEW'] == 'original'
    assert len(card['sparks']) == count
    if size == 'min':
        assert values['MAX_CONTEXT_TOKENS'] == 'auto'


@pytest.mark.parametrize('size,gpus,count', [('min', [1], 4), ('max', [0, 1], 6)])
def test_gate_glm53_cards_use_the_live_k4_mc_original_checkpoint(size, gpus, count):
    card = cards.load_cards(ROOT / 'scripts/bench/kits/gate', [f'glm53-mc-original-{size}'])[0]
    values = {**cards.config(ROOT / card['config']), **card['set']}
    assert card['config'].endswith(f'glm53-exl3-k4-mc-{size}.config')
    assert values['MODEL_ID'] == 'wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC'
    assert values['MODEL_REVISION'] == '2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e'
    assert values['CORE_VIEW'] == 'original'
    assert card['gpus'] == gpus and card['sparks'] == list(cards.HOSTS[:count])


def test_archived_v41_sim5090_matches_pinned_tp4_reproduction():
    entries = json.loads((ROOT / 'scripts/tests/fixtures/retired-gate-cards.json').read_text())['entries']
    card = next(e for e in entries if e['name'] == 'v41-flash-sim5090')
    values = {**cards.config(ROOT / card['config']), **card['set']}
    assert card['gpus'] == [0]
    assert card['sparks'] == ['ostrich', 'dodo', 'emu', 'kiwi']
    assert values['MODEL_ID'] == 'deepseek-ai/DeepSeek-V4.1-Flash-1017'
    expected = {
        'RTX_GPUS': '1', 'COORDINATOR_GPUS': '0',
        'GPU_MEMORY_CAP': '31.8GiB', 'SPARK_INTAKE': 'pinned',
        'MAX_CONTEXT_TOKENS': '1048576',
        'SPECULATOR': 'dspark', 'SPARK_COUNT': '4',
    }
    assert {key: values[key] for key in expected} == expected
    # The prefill reserve is the planner's (TJ 2026-10-27): no row pin.
    assert 'PREFILL_BATCH_TOKENS' not in values and 'PREFILL_ROWS' not in values
    assert [values[f'SPARK_{rank}_HOST'] for rank in range(4)] == card['sparks']
    for key in ('ADDR', 'EXPERT_PORT'):
        assert sum(entry.get('set', {}).get(key) == values[key] for entry in entries) == 1


def test_build_staging_follows_card_coordinator_gpu(tmp_path, monkeypatch):
    # A card pinned to GPU0 (GPU1 held by another session) stages its WIP build
    # container on GPU0 too; without the key the default stays GPU1.
    kit = ROOT / 'scripts/bench/kits/gate'
    card = cards.load_cards(kit, ['v4-pro-exl3-max'])[0]
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'native-phase')
    arms = cards.arms_from(['base=x:a'])
    for sub in ('gpu0', 'pair', 'default', 'bad'):
        (tmp_path / sub).mkdir()
    card['set']['COORDINATOR_GPUS'] = '0'
    cards.build_arms({'base': 'HEAD'}, arms, [card], tmp_path / 'gpu0', 'task', True)
    assert cards.config(tmp_path / 'gpu0/build-base.config')['COORDINATOR_GPUS'] == '0'
    # The staging container binds the pair's primary alone.
    card['set']['COORDINATOR_GPUS'] = '1,0'
    cards.build_arms({'base': 'HEAD'}, cards.arms_from(['base=x:a']), [card], tmp_path / 'pair', 'task', True)
    assert cards.config(tmp_path / 'pair/build-base.config')['COORDINATOR_GPUS'] == '1'
    card['set'].pop('COORDINATOR_GPUS')
    base = cards.config(ROOT / card['config']).get('COORDINATOR_GPUS', '1').split(',')[0]
    cards.build_arms({'base': 'HEAD'}, cards.arms_from(['base=x:a']), [card], tmp_path / 'default', 'task', True)
    assert cards.config(tmp_path / 'default/build-base.config')['COORDINATOR_GPUS'] == base
    card['set']['COORDINATOR_GPUS'] = '2'
    with pytest.raises(ValueError, match='must start with GPU 0 or 1'):
        cards.build_arms({'base': 'HEAD'}, cards.arms_from(['base=x:a']), [card], tmp_path / 'bad', 'task', True)


def _fake_slot(packages=(), audio=True, pcm_audio=True):
    return lambda arm, host: json.dumps(dict(slot=arm['slot'], seal_sha256='seal', artifact_manifest_sha256='art',
                                             contents=dict(packages=list(packages), audio=audio, pcm_audio=pcm_audio)))


def _run_main(monkeypatch, argv, slot=None, rc_for=lambda job: 0, results=None, smoke_envs=None):
    """Runs main() with hardware stubbed: no containers, a sealed slot, and a
    smoke 'process' that writes an exit code and (optionally) a result. The binary
    must exist (it never runs); the sealed-slot default needs a built slot."""
    if '--binary' not in argv:
        argv = [*argv, '--binary', sys.executable]
    monkeypatch.setattr(sys, 'argv', ['wip-cards', *argv])
    monkeypatch.setattr(cards, 'assert_absent', lambda job: None)
    monkeypatch.setattr(cards, 'slot_check', slot or _fake_slot())
    monkeypatch.setattr(cards, 'binary_supports', lambda *a, **k: None)
    launched = []
    def detached(cmd, log, exit_file, env):
        job = json.loads((exit_file.parent / 'job.json').read_text())
        launched.append(job['card'] + '/' + job['arm'])
        if smoke_envs is not None:
            smoke_envs.append(dict(env))
        # Real smoke invokes this hook immediately before run.sh, under the turn.
        cards.preflight_at_grant(job, {'instance': job['arm'], 'slot': 's'})
        exit_file.write_text(f'{rc_for(job)}\n')
        return SimpleNamespace(wait=lambda timeout=None: 0, pid=0)
    monkeypatch.setattr(cards, 'detached', detached)
    def summarize(job, code):
        row = dict(card=job['card'], arm=job['arm'], repeat=job['repeat'], simulated=False,
                   status='pass' if code == 0 else 'failed', exit_code=code)
        if not code:
            row['precheck'] = {'speculator': 'dspark'}
        if code:
            row.update(error='launcher said no', failure_kind='launch')
        cards.save(Path(job['state']) / 'result.json', row)
        return row
    monkeypatch.setattr(cards, 'summarize_job', summarize)
    return cards.main(), launched


def test_multi_arm_without_mode_is_refused_with_a_clear_message(entry, tmp_path, monkeypatch, capsys):
    kit = _kit(tmp_path, entry)
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--arm', 'a=b:s', '--arm', 'c=d:s', '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()
    assert '--interleave' in capsys.readouterr().err


def test_resume_keeps_passed_jobs_and_reruns_failed_keeping_old_diagnosis(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry, {**entry, 'name': 'other'})
    state = tmp_path / 'state'
    argv = ['--kit', str(kit), '--cards', 'v41-min', 'other', '--matrix', '--arm', 'a=b:s', '--state', str(state)]
    rc, launched = _run_main(monkeypatch, argv, rc_for=lambda job: 1 if job['card'] == 'other' else 0)
    assert rc == 1 and sorted(launched) == ['other/a', 'v41-min/a']
    # A plain retry is refused, never silently mixed with the earlier run.
    with pytest.raises(ValueError, match='--resume'):
        _run_main(monkeypatch, argv)
    rc, launched = _run_main(monkeypatch, argv + ['--resume'])
    assert rc == 0 and launched == ['other/a']
    other = next(state.glob('other-a-r1*'))
    assert json.loads((other / 'attempt-1' / 'result.json').read_text())['error'] == 'launcher said no'
    assert json.loads((other / 'result.json').read_text())['status'] == 'pass'
    summary = json.loads((state / 'summary.json').read_text())
    assert sorted(r['status'] for r in summary['rows']) == ['pass', 'pass']


def test_default_state_is_fresh_when_the_default_task_collides(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    monkeypatch.setenv('HOME', str(tmp_path))
    builds = tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds'
    argv = ['--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s']
    _run_main(monkeypatch, argv)
    first = [p for p in builds.iterdir() if p.name.startswith('cards-')]
    assert len(first) == 1
    # Same default name again (a same-second rerun): a fresh state, not a refusal.
    original = cards.argparse.ArgumentParser.parse_args
    def same_task(self, *a, **k):
        args = original(self, *a, **k)
        args.task = first[0].name
        return args
    monkeypatch.setattr(cards.argparse.ArgumentParser, 'parse_args', same_task)
    _run_main(monkeypatch, argv)
    assert (builds / (first[0].name + '-2')).is_dir()
    assert list((builds / (first[0].name + '-2')).glob('*/exit'))


def test_preflight_refuses_missing_packages_and_audio_before_any_launch(tmp_path, monkeypatch):
    gate = ROOT / 'scripts/bench/kits/gate'
    argv = ['--kit', str(gate), '--cards', 'mimo26-flash-max', 'glmf-mc-original-max', '--matrix', '--arm', 'c=x:s',
            '--state', str(tmp_path / 'state')]
    with pytest.raises(ValueError) as caught:
        _run_main(monkeypatch, argv, slot=_fake_slot(packages=['fp8/fp8-mimof'], audio=False))
    message = str(caught.value)
    assert 'preflight failed before queuing' in message
    assert 'built without the audio tower (AUDIO=auto)' in message
    assert 'lacks exl3/exl3-glmf-k34, fp8/fp8-glmf' in message
    assert not list((tmp_path / 'state').glob('*/exit'))
    assert json.loads((tmp_path / 'state' / 'preflight.json').read_text())['status'] == 'failed'
    rc, launched = _run_main(monkeypatch, argv + ['--resume'], slot=_fake_slot(
        packages=['fp8/fp8-mimof', 'exl3/exl3-glmf-k34', 'fp8/fp8-glmf'], audio=True))
    assert rc == 0 and sorted(launched) == ['glmf-mc-original-max/c', 'mimo26-flash-max/c']


@pytest.mark.parametrize('pcm_audio', [False, None])
def test_muse_preflight_refuses_missing_pcm_before_any_launch(tmp_path, monkeypatch, pcm_audio):
    argv = ['--kit', str(ROOT / 'scripts/bench/kits/gate'), '--cards', 'muse-spark-exl3-k4-mc-max',
            '--matrix', '--arm', 'c=x:s', '--state', str(tmp_path / 'state')]
    with pytest.raises(ValueError, match='cuteafd_pcm_required'):
        _run_main(monkeypatch, argv, slot=_fake_slot(packages=['exl3/exl3-muse-k45'],
                                                   audio=True, pcm_audio=pcm_audio))
    assert not list((tmp_path / 'state').glob('*/exit'))
    assert json.loads((tmp_path / 'state' / 'preflight.json').read_text())['status'] == 'failed'
    rc, launched = _run_main(monkeypatch, argv + ['--resume'], slot=_fake_slot(
        packages=['exl3/exl3-muse-k45'], audio=True, pcm_audio=True))
    assert rc == 0 and launched == ['muse-spark-exl3-k4-mc-max/c']


def test_preflight_only_and_grant_hook(tmp_path, monkeypatch, capsys):
    gate = ROOT / 'scripts/bench/kits/gate'
    state = tmp_path / 'state'
    argv = ['--kit', str(gate), '--cards', 'qwen38-exl3-min', '--matrix', '--arm', 'c=x:s', '--state', str(state), '--preflight-only']
    rc, launched = _run_main(monkeypatch, argv, slot=_fake_slot(packages=['exl3/exl3-qwen4-k45', 'fp8/fp8-qwen4-nvfp4a4']))
    assert rc == 0 and launched == []
    assert not cards.hwlock.LOCK_DIR.exists()
    job = json.loads((state / 'qwen38-exl3-min-c-r1' / 'job.json').read_text())
    hook = job['entry']['prelaunch']['argv']
    assert hook[-2] == '--preflight-job' and job['entry']['prelaunch']['required'] is True
    # At grant: same checks; a rebuilt slot (different seal) is refused.
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--preflight-job', hook[-1]])
    assert cards.main() == 0
    monkeypatch.setattr(cards, 'slot_check', lambda arm, host: json.dumps(dict(slot='s', seal_sha256='other', artifact_manifest_sha256='art',
                                                                         contents=dict(packages=['exl3/exl3-qwen4-k45', 'fp8/fp8-qwen4-nvfp4a4'], audio=True))))
    with pytest.raises(ValueError, match='sealed artifacts changed since enqueue'):
        cards.main()


def test_trace_is_per_job_owned_and_checked(entry, tmp_path):
    job = cards.generate(entry, 'a', dict(instance='t', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1, trace=True)
    trace = Path(job['state']) / 'speculation-trace.jsonl'
    assert job['entry']['set']['SPECULATION_TRACE'] == str(trace)
    assert job['entry']['observer']['argv'][-2] == '--observe'
    with pytest.raises(ValueError, match='--trace owns SPECULATION_TRACE'):
        cards.generate(entry, 'a', dict(instance='t', slot='s'), tmp_path, tmp_path / 'key', {'SPECULATION_TRACE': '/x'}, set(), None, 1, trace=True)
    report = Path(job['state']) / 'reports' / 'one' / 'report.json'
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({'baseline': {'quality': {'checks': [], 'status': 'pass'}}}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and row['failure_kind'] == 'measurement'
    assert 'speculation trace is empty' in row['error']
    trace.write_text('{"type":"draft_round"}\n{"type":"draft_round"}\n')
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass' and row['trace']['records'] == 2 and row['trace']['path'] == str(trace)
    off = cards.generate(entry, 'b', dict(instance='u', slot='s'), tmp_path, tmp_path / 'key', {'SPECULATOR': 'off'}, set(), None, 1, trace=True)
    (Path(off['state']) / 'reports' / 'one').mkdir(parents=True)
    (Path(off['state']) / 'reports' / 'one' / 'report.json').write_text(report.read_text())
    row = cards.summarize_job(off, 0)
    assert row['status'] == 'pass' and row['trace']['expected'] is False


def test_arm_specific_config_on_one_build_end_to_end(tmp_path, monkeypatch):
    # Two arms on one sealed build that differ only by placement (gap 5).
    gate = ROOT / 'scripts/bench/kits/gate'
    state = tmp_path / 'state'
    argv = ['--kit', str(gate), '--cards', 'mimo26-flash-max', '--interleave', '--repeats', '2',
            '--arm', 'tp2=m-a:s', '--arm', 'zero=m-b:s', '--arm-wip', 'tp2=shared', '--arm-wip', 'zero=shared',
            '--arm-set', 'tp2:mimo26-flash-max:RTX_EXPERT_LAYERS=41', '--arm-set', 'zero:mimo26-flash-max:RTX_EXPERT_LAYERS=0',
            '--state', str(state), '--dry-run']
    _run_main(monkeypatch, argv)
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    assert [j['arm'] for j in jobs] == ['tp2', 'zero', 'zero', 'tp2']
    for job in jobs:
        values = cards.config(Path(job['state']) / 'base.config')
        assert values['RTX_EXPERT_LAYERS'] == ('41' if job['arm'] == 'tp2' else '0')
        assert values['WIP_INSTANCE'] == 'shared' and job['entry']['run_args'] == ['--wip', 's']
    assert len({j['entry']['set']['INSTANCE'] for j in jobs}) == 4


def test_first_real_error_wins_and_kinds_are_distinguished(entry, tmp_path):
    job = make(entry, tmp_path)
    dest = Path(job['state'])
    logs = dest / 'smoke' / 'logs'
    logs.mkdir(parents=True)
    name = job['entry']['name']
    (logs / (name + '.log')).write_text('starting\ndodo expert worker exited:\n'
        'Error: audio library: /opt/cuteafd/lib/libcuteafd_native.so: undefined symbol: cuteafd_audio_required\n'
        'error: ./run.sh exited exit status: 1 (log x)\nError response from daemon: No such container: c\n')
    (dest / 'smoke' / 'state.json').write_text(json.dumps({name: {'status': 'failed', 'error': './run.sh exited exit status: 1 (log x)'}}))
    job['nonce_seed'] = 'seed'
    row = cards.summarize_job(job, 1)
    assert row['failure_kind'] == 'launch'
    assert row['error'] == 'dodo expert worker exited:' or 'undefined symbol: cuteafd_audio_required' in row['error']
    assert row['errors'][0] == row['error'] and any('./run.sh exited' in e for e in row['errors'][1:])
    # A later derived check (the prompt hash) never replaces it.
    cards.validate_matched_pairs([{**row, 'nonce_seed': 'seed', 'state': str(dest)}], ['baseline'])
    assert json.loads((dest / 'result.json').read_text())['error'] == row['error']
    # Served, then a correctness check failed: quality, with the check's own words.
    job2 = make(entry, tmp_path, arm='q', instance='q')
    report = Path(job2['state']) / 'reports' / 'one' / 'report.json'
    report.parent.mkdir(parents=True)
    report.write_text(json.dumps({'baseline': {'quality': {'status': 'fail', 'checks': [
        {'id': 'spec_lossless', 'status': 'fail', 'summary': 'greedy drafts-on/off token IDs differ at 12'}]}}}))
    row = cards.summarize_job(job2, 0)
    assert row['failure_kind'] == 'quality' and 'spec_lossless: greedy drafts-on/off token IDs differ' in row['error']


def test_arm_pairs_match_lane_tags_and_fall_back_to_the_first_arm():
    assert cards.arm_pairs(['base', 'cand']) == [('cand', 'base')]
    assert cards.arm_pairs(['base1', 'cand1', 'base2', 'cand2']) == [('cand1', 'base1'), ('cand2', 'base2')]
    assert cards.arm_pairs(['base', 'a', 'b']) == [('a', 'base'), ('b', 'base')]
    assert cards.arm_pairs(['base1', 'cand1', 'cand2']) == [('cand1', 'base1'), ('cand2', 'base1')]


def test_summary_md_ratios_pair_each_lane_with_its_own_baseline(tmp_path):
    values = dict(base1=100.0, cand1=110.0, base2=200.0, cand2=180.0)
    rows = [dict(card='c', arm=arm, repeat=1, status='pass', simulated=False, C1=v, prompt_identity={'C1': 'h'})
            for arm, v in values.items()]
    medians, paired = cards.summary_math(rows, list(values))
    by = {(p['candidate'], p['baseline']): p['median_percent'] for p in paired if p['metric'] == 'C1'}
    assert by == {('cand1', 'base1'): pytest.approx(10.0), ('cand2', 'base2'): pytest.approx(-10.0)}
    cards.write_summary(tmp_path, rows, {arm: {} for arm in values})
    text = (tmp_path / 'summary.md').read_text()
    assert '| cand1/base1 | Paired % | Pairs | cand2/base2 | Paired % | Pairs |' in text
    assert '| c | C1 | 100 | 110 | 200 | 180 | 1.1 | 10 | 1 | 0.9 | -10 | 1 |' in text


def test_summary_md_has_before_after_ratios_and_failures(tmp_path):
    identity = {'C1': 'h', 'sweep C16': 's16', 'post-load C1': 'p1'}
    rows = [dict(card='c', arm=arm, repeat=r, status='pass', simulated=False, C1=c1, **{'sweep C16': c16, 'post-load C1': p},
                 prompt_identity=identity)
            for r, (arm, c1, c16, p) in enumerate([('base', 100.0, 800.0, 95.0), ('cand', 110.0, 880.0, 100.0)], 1)]
    rows[1]['repeat'] = 1
    rows.append(dict(card='d', arm='cand', repeat=1, status='failed', simulated=False, error='undefined symbol: x', failure_kind='launch'))
    cards.write_summary(tmp_path, rows, {'base': {}, 'cand': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '## Before -> after' in text
    assert '| c | C1 | 100 | 110 | 1.1 | 10 | 1 |' in text
    assert '| c | sweep C16 | 800 | 880 | 1.1 |' in text and 'post-load C1' in text
    assert '**d / cand / r1** (launch): undefined symbol: x' in text


def test_panels_alone_skip_the_baseline_and_prefill_lengths_reach_the_sweep(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'prefill', '--prefill-lengths', '8192', '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['profile'] == 'panels:prefill' and e['baseline'] is False and e['prefill_lengths'] == [8192]
    for listed, expected in [('baseline,prefill', None), ('none', None)]:
        state2 = tmp_path / ('s-' + listed.replace(',', '-'))
        monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
            '--state', str(state2), '--panels', listed, '--prefill-lengths', '8192', '--dry-run'])
        assert cards.main() == 0
        assert json.loads(next(state2.glob('*/matrix.json')).read_text())['entries'][0].get('baseline') is expected


def test_prefill_idle_seconds_reaches_matrix_and_rejects_invalid(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    for value in ['0', '1.5']:
        state = tmp_path / ('idle-' + value)
        monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
            '--matrix', '--arm', 'a=b:s', '--state', str(state), '--panels', 'none',
            '--prefill-lengths', '8310', '--prefill-idle-seconds', value, '--dry-run'])
        assert cards.main() == 0
        matrix = json.loads(next(state.glob('*/matrix.json')).read_text())
        assert matrix['entries'][0]['prefill_idle_seconds'] == float(value)
    for value in ['-1', 'nan', 'inf', '1e30']:
        monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
            '--matrix', '--arm', 'a=b:s', '--state', str(tmp_path / 'invalid'),
            '--prefill-lengths', '8310', '--prefill-idle-seconds', value, '--dry-run'])
        with pytest.raises(SystemExit):
            cards.main()
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--matrix', '--arm', 'a=b:s', '--prefill-idle-seconds', '1', '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()


def test_readiness_only_row_needs_no_report(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:', 'baseline': False}, tmp_path)
    row = cards.summarize_job(job, 0)
    assert 'expected one report' not in (row.get('error') or '')
    assert not any('expected one report' in e for e in row.get('errors', []))


def test_prefill_sweep_rows(entry, tmp_path):
    entry = {**entry, 'profile': 'panels:', 'prefill_lengths': [8192]}
    job = make(entry, tmp_path)
    sweep = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name'] / 'sweep.json'
    sweep.parent.mkdir(parents=True)
    sweep.write_text(json.dumps({'points': [], 'prefill': [{'length': 8192, 'prompt_tokens': 8192, 'tok_s': 9000.0, 'ttft_s': 0.91},
        {'length': 8296, 'label': '8K w/tail', 'prompt_tokens': 8296, 'tok_s': 8800.0, 'ttft_s': 0.94}]}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass' and row['prefill 8192'] == 9000.0 and row['prefill 8192 TTFT s'] == 0.91
    assert row['8K w/tail'] == 8800.0


def test_build_scopes_are_per_card_zero_spark_and_family_counts():
    base = {'config': '/dev/null'}
    qwen_model = 'wrldsuksgo2mars/Qwen3.8-Flash-Next-EXL3-K4.25-PLE-FP8-v1'
    glm_model = 'wrldsuksgo2mars/GLM-5.3-EXL3-K4-MC'
    local = {**base, 'name': 'qwen38-exl3-min', 'family': 'qwen4', 'sparks': [], 'set': {'MODEL_ID': qwen_model, 'SPARK_COUNT': '0'}}
    glm = {**base, 'name': 'glm53-mc-original-max', 'family': 'glm5', 'sparks': list(cards.HOSTS), 'set': {'MODEL_ID': glm_model, 'SPARK_COUNT': '6'}}
    mixed = cards.build_scopes([glm, local])
    spark = set(mixed['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';'))
    assert not any(scope.startswith('qwen4:') for scope in spark)
    assert 'qwen4:exl3-k45' in mixed['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'].split(';')
    assert mixed['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'glm=6'
    assert mixed['CUTEAFD_WIP_QWEN4_AOT'] == 'ON'
    qwen4 = {**local, 'sparks': list(cards.HOSTS[:4]), 'set': {'MODEL_ID': qwen_model, 'SPARK_COUNT': '4'}}
    both = cards.build_scopes([glm, qwen4])
    assert 'qwen4:exl3-k45' in both['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';')
    assert both['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'glm=6;qwen4=4'


def _slot_with_roles(roles, verified=True, nvfp4=(), error=None):
    return lambda arm, host: json.dumps(dict(slot=arm['slot'], seal_sha256='seal', artifact_manifest_sha256='art',
        contents=dict(packages=[], audio=True, tp_roles=None if roles is None else dict(
            roles=list(roles), verified=verified, nvfp4=list(nvfp4), error=error))))


@pytest.mark.parametrize('roles,verified,error,message', [
    # The #98 slot: built for the TP4 set, no extra roles.
    ([], False, None, 'attests Spark TP roles <none>, not tp3'),
    (['tp2', 'tp6'], True, None, 'attests Spark TP roles tp2;tp6, not tp3'),
    (['tp3'], False, None, 'TP symbols are not verified for tp3'),
    (None, True, None, 'has no V41_EXPERT_TP_AOT.json'),
    ([], False, 'TP manifest hash mismatch', 'cannot attest Spark TP role tp3: TP manifest hash mismatch'),
])
def test_preflight_validates_attested_spark_tp_roles_before_enqueue(tmp_path, monkeypatch, roles, verified, error, message):
    """#98: the card-derived Spark TP (v41-flash-strided-min: three Sparks, TP3) must be attested by
    every rank's slot before enqueue, as the launcher refuses it at launch."""
    gate = ROOT / 'scripts/bench/kits/gate'
    argv = ['--kit', str(gate), '--cards', 'v41-flash-strided-min', '--matrix', '--arm', 'c=x:s',
            '--state', str(tmp_path / 'state')]
    with pytest.raises(ValueError) as caught:
        _run_main(monkeypatch, argv, slot=_slot_with_roles(roles, verified, error=error))
    text = str(caught.value)
    assert 'preflight failed before queuing' in text and message in text
    for host in ('ostrich', 'dodo', 'emu'):
        assert f'{host}: slot s' in text
    assert 'CUTEAFD_WIP_SPARK_TP_ROLES=tp3' in text
    assert not list((tmp_path / 'state').glob('*/exit'))
    # A slot that attests tp3 with verified symbols launches.
    rc, launched = _run_main(monkeypatch, argv + ['--resume'], slot=_slot_with_roles(['tp3']))
    assert rc == 0 and launched == ['v41-flash-strided-min/c']


def test_attested_spark_tp_roles_are_checked_again_at_grant(tmp_path, monkeypatch):
    gate = ROOT / 'scripts/bench/kits/gate'
    state = tmp_path / 'state'
    argv = ['--kit', str(gate), '--cards', 'v41-flash-strided-min', '--matrix', '--arm', 'c=x:s', '--state', str(state),
            '--preflight-only']
    rc, launched = _run_main(monkeypatch, argv, slot=_slot_with_roles(['tp2', 'tp3', 'tp6']))
    assert rc == 0 and launched == []
    job = json.loads((state / 'v41-flash-strided-min-c-r1' / 'job.json').read_text())
    assert job['needs']['tp_role'] == 'tp3'
    hook = job['entry']['prelaunch']['argv']
    # At grant the slot no longer attests tp3 (rebuilt or swapped): refused.
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--preflight-job', hook[-1]])
    monkeypatch.setattr(cards, 'slot_check', _slot_with_roles(['tp2']))
    with pytest.raises(ValueError, match='attests Spark TP roles tp2, not tp3'):
        cards.main()


@pytest.mark.parametrize('keys,role', [
    ({'SPARK_COUNT': '4'}, None),
    # A native count other than 4 is TP=count at launch.
    ({'SPARK_COUNT': '3'}, 'tp3'),
    ({'SPARK_COUNT': '5'}, 'tp5'),
    ({'SPARK_COUNT': '6'}, 'tp6'),
    ({'SPARK_COUNT': '8'}, 'tp8'),
    ({'SPARK_COUNT': '2'}, 'tp2'),
    ({'SPARK_COUNT': '0'}, None),
])
def test_v41_tp_role_matches_the_launcher_derivation(tmp_path, keys, role):
    config = tmp_path / 'c.config'
    config.write_text('MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash\n')
    card = dict(name='v', family='deepseek_v41', config=str(config), set=keys, sparks=[])
    assert cards.slot_needs(card)['tp_role'] == role
    glmf_keys = {**keys, 'MODEL_ID': 'wrldsuksgo2mars/GLM-5.3-Flash-EXL3-K3.25-MC'}
    assert cards.slot_needs({**card, 'family': 'glm5_flash', 'set': glmf_keys})['tp_role'] is None


def test_seal_check_reports_attested_roles_from_the_slot(tmp_path, monkeypatch):
    import hashlib
    root = tmp_path / 'wip-inst'
    slot = _sealed_slot(root, role='spark-expert')
    art = slot / 'workspace/.cuteafd-wip'
    (art / 'libcuteafd_native.so').write_bytes(b'lib')
    manifest = json.dumps(dict(schema=1, spark_tp_roles=['tp3'], symbols_verified=True,
                               native_library_sha256=hashlib.sha256(b'lib').hexdigest(),
                               nvfp4_spark_tp_roles=[])).encode()
    (art / 'V41_EXPERT_TP_AOT.json').write_bytes(manifest)
    meta = json.loads((slot / 'META.json').read_text())
    meta.update(spark_tp_roles=['tp3'], v41_expert_tp_manifest_sha256=hashlib.sha256(manifest).hexdigest())
    data = json.dumps(meta).encode()
    (slot / 'META.json').write_bytes(data)
    (slot / 'FINGERPRINT').write_text(hashlib.sha256(data).hexdigest() + '\n')
    # Spark hosts read the spark-expert role; run the seal script as each host does.
    script = cards.SLOT_SEAL_CHECK
    result = subprocess.run(['python3', '-c', script, 's', 'spark-expert', 'inst', 'none', str(root), '-'],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    roles = json.loads(result.stdout)['contents']['tp_roles']
    assert roles == dict(roles=['tp3'], verified=True, nvfp4=[], error=None)
    # Every seal check reports the field, so preflight can never skip it.
    (art / 'V41_EXPERT_TP_AOT.json').unlink()
    result = subprocess.run(['python3', '-c', script, 's', 'spark-expert', 'inst', 'none', str(root), '-'],
                            capture_output=True, text=True)
    assert json.loads(result.stdout)['contents']['tp_roles'] is None
    (art / 'V41_EXPERT_TP_AOT.json').write_bytes(manifest)
    # A library that no longer matches its manifest cannot attest a role.
    (art / 'libcuteafd_native.so').write_bytes(b'other')
    result = subprocess.run(['python3', '-c', script, 's', 'spark-expert', 'inst', 'none', str(root), '-'],
                            capture_output=True, text=True)
    assert json.loads(result.stdout)['contents']['tp_roles']['error'] == 'native library hash mismatch'


def test_lossless_set_panel_and_file_reach_the_smoke_entry(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    cases = tmp_path / 'cases.json'
    cases.write_text(json.dumps([{'id': 'glmf-v19-base', 'prompt': 'Write code.', 'nonce': '7ec2b2071ff95934-0000000026',
                                  'source': 'drafter-efficiency-serving-v19', 'reconstructed': True}]))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'baseline,spec_lossless_set', '--lossless-set', str(cases), '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['profile'] == 'panels:baseline,spec_lossless_set' and e['lossless_set'] == str(cases.resolve())
    assert 'baseline' not in e  # Listed baseline keeps the card's baseline (and its single spec_lossless).
    # Without the panel the file has nothing to feed.
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(tmp_path / 's2'), '--panels', 'baseline', '--lossless-set', str(cases), '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()


@pytest.mark.parametrize('concurrency', [1, 4, 64])
def test_lossless_concurrency_reaches_smoke_entry(entry, tmp_path, monkeypatch, concurrency):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'spec_lossless_set', '--lossless-concurrency', str(concurrency), '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['lossless_concurrency'] == concurrency


@pytest.mark.parametrize('panels,concurrency', [('spec_lossless_set', '0'), ('spec_lossless_set', '65'), ('baseline', '4')])
def test_lossless_concurrency_refuses_invalid_requests(entry, tmp_path, monkeypatch, panels, concurrency):
    kit = _kit(tmp_path, entry)
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(tmp_path / 'state'), '--panels', panels, '--lossless-concurrency', concurrency, '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()


def test_lossless_row_dumps_reach_the_smoke_entry_only_when_asked(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    argv = ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
            '--panels', 'spec_lossless_set', '--dry-run']
    monkeypatch.setattr(sys, 'argv', argv + ['--state', str(tmp_path / 'plain')])
    assert cards.main() == 0
    job = next((tmp_path / 'plain').glob('*/matrix.json')).parent
    plain = json.loads((job / 'matrix.json').read_text())['entries'][0]
    assert 'lossless_dump' not in plain and 'PROBE_DUMP_ROOT' not in plain['set']
    assert 'PROBE_DUMP_ROOT' not in (job / 'base.config').read_text() and not (job / 'lossless-rows').exists()
    monkeypatch.setattr(sys, 'argv', argv + ['--state', str(tmp_path / 'dump'), '--dump-lossless-rows', 'code-2,code-5:70-90'])
    assert cards.main() == 0
    job = next((tmp_path / 'dump').glob('*/matrix.json')).parent
    e = json.loads((job / 'matrix.json').read_text())['entries'][0]
    assert e['lossless_dump'] == {'cases': ['code-2', 'code-5'], 'start': 70, 'end': 90}
    assert e['set']['PROBE_DUMP_ROOT'] == str(job / 'lossless-rows') and (job / 'lossless-rows').is_dir()
    # Apart from the dump itself, the entry is the plain one.
    e.pop('lossless_dump')
    assert {k for k in e if e[k] != plain[k]} <= {'set', 'config', 'prelaunch', 'precheck'}
    e['set'].pop('PROBE_DUMP_ROOT')
    assert {k for k in e['set'] if e['set'][k] != plain['set'][k]} == {'API_KEY_FILE'}
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(tmp_path / 's2'), '--panels', 'baseline', '--dump-lossless-rows', 'code-2:1-2', '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()


@pytest.mark.parametrize('text, message', [
    ('code-2', 'expected CASE'), ('code-2:5', 'expected CASE'), ('code-2:9-3', 'window'), ('code-2:0-128', 'window'),
    ('code-2,code-2:1-2', 'distinct'), ('nope:1-2', 'not in the lossless set: nope'),
])
def test_malformed_lossless_row_dumps_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        cards.parse_lossless_dump(text)


@pytest.mark.parametrize('cases, message', [
    ([], '1 to 64 cases'),
    ({'id': 'a'}, '1 to 64 cases'),
    ([{'id': 'a', 'prompt': 'p'}], 'string id, prompt and nonce'),
    ([{'id': 'a', 'prompt': 'p', 'nonce': 'n', 'extra': 1}], 'string id, prompt and nonce'),
    ([{'id': 'a b', 'prompt': 'p', 'nonce': 'n'}], 'invalid or duplicate case id'),
    ([{'id': 'a', 'prompt': 'p', 'nonce': 'n'}, {'id': 'a', 'prompt': 'q', 'nonce': 'm'}], 'invalid or duplicate case id'),
    ([{'id': 'a', 'prompt': 'p', 'nonce': 'x]'}], 'brackets or control'),
])
def test_malformed_lossless_sets_are_refused_before_hardware(tmp_path, cases, message):
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(cases))
    with pytest.raises(ValueError, match=message):
        cards.load_lossless_set(path)


def test_shipped_lossless_set_is_valid():
    path = cards.REPO / 'scripts/bench/fixtures/spec-lossless-set-v1.json'
    assert cards.load_lossless_set(path) == str(path)
    cases = json.loads(path.read_text())
    assert len({c['nonce'] for c in cases}) == len(cases)
    assert next(c for c in cases if c['id'] == 'glmf-v19-base')['reconstructed'] is True


def test_lossless_set_gate_fails_the_row_and_names_failing_cases(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:baseline,spec_lossless_set'}, tmp_path)
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    rows = [{'id': 'code-1', 'pass': True}, {'id': 'code-2', 'pass': False}]
    panel = {'id': 'spec_lossless_set', 'status': 'done', 'passes': [{'gate': 'fail', 'passed': 1, 'total': 2,
             'summary': 'dflash: 1/2 lossless; code-2: ids identical, but 1 of 128 rows differ from token 40', 'rows': rows,
             'set': {'name': 'spec-lossless-set-v1'}, 'evidence': {'code-2': {'nonce': '002888898b'}}}]}
    report = {'baseline': {'quality': {'status': 'pass', 'checks': [{'id': 'spec_lossless', 'status': 'pass'}]}}, 'panels': [panel]}
    (report_dir / 'report.json').write_text(json.dumps(report))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and row['failure_kind'] == 'quality'
    assert row['lossless_set']['failing'] == ['code-2'] and 'code-2: ids identical' in row['error']
    assert 'evidence' not in row['lossless_set']
    assert cards.spec_cell(row) == 'pass; set 1/2 fail (code-2)'
    panel['passes'][0].update(gate='pass', passed=2)
    rows[1]['pass'] = True
    (report_dir / 'report.json').write_text(json.dumps(report))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'pass' and row['lossless_set']['status'] == 'pass'
    assert 'row_dump' not in row['lossless_set']
    panel['passes'][0]['row_dump'] = {'dir': '/d', 'manifest': '/d/manifest.json'}
    (report_dir / 'report.json').write_text(json.dumps(report))
    assert cards.summarize_job(job, 0)['lossless_set']['row_dump']['manifest'] == '/d/manifest.json'
    # A requested dump the server never wrote fails the job instead of passing silently.
    job['entry']['lossless_dump'] = {'cases': ['code-2'], 'start': 1, 'end': 2}
    assert cards.summarize_job(job, 0)['status'] == 'pass'
    del panel['passes'][0]['row_dump']
    (report_dir / 'report.json').write_text(json.dumps(report))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and 'wrote no row dump' in row['error']
    # A panel that errored before any pass is a failure, not a silent skip.
    panel.update(status='failed', passes=[], error='drafts on: HTTP 500')
    (report_dir / 'report.json').write_text(json.dumps(report))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and 'HTTP 500' in row['error']
    # No speculator: the server marks the panel unsupported.
    panel.update(status='unsupported', error='no speculator: nothing to check')
    (report_dir / 'report.json').write_text(json.dumps(report))
    assert cards.summarize_job(job, 0)['lossless_set']['status'] == 'skipped'


def test_context_load_options_reach_matrix(entry, tmp_path, monkeypatch, capsys):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'context-state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'context_load', '--context-lengths', '32768,131072', '--context-levels', '1,8,16', '--context-suffix', '512', '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['profile'] == 'panels:context_load' and e['baseline'] is False
    assert e['context_lengths'] == [32768, 131072] and e['context_levels'] == [1, 8, 16]
    assert e['context_suffix'] == 512
    assert 'context_suffix=512' in capsys.readouterr().out


def test_run_timeout_overrides_one_cards_sweep_limit(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'timeout-state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--run-timeout', 'v41-min=3600', '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['run_timeout_s'] == 3600


@pytest.mark.parametrize('value', ['v41-min=0', 'v41-min=-5', 'v41-min=oops', 'other-card=3600'])
def test_run_timeout_rejects_bad_values_and_unselected_cards(entry, tmp_path, monkeypatch, value):
    kit = _kit(tmp_path, entry)
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(tmp_path / 'bad-timeout'), '--run-timeout', value, '--dry-run'])
    with pytest.raises((SystemExit, ValueError)):
        cards.main()


@pytest.mark.parametrize('option,value', [('--context-lengths', '255'), ('--context-lengths', '1048577'),
    ('--context-lengths', 'oops'), ('--context-levels', '0'), ('--context-levels', '257'), ('--context-levels', '8,8'),
    ('--context-suffix', '-1'), ('--context-suffix', '1048577'), ('--context-suffix', 'oops')])
def test_context_load_invalid_options_fail_before_hardware(entry, tmp_path, monkeypatch, option, value):
    kit = _kit(tmp_path, entry)
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(tmp_path / 'bad-context'), '--panels', 'context_load', option, value, '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()


def test_context_load_reuse_failure_fails_card(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:context_load'}, tmp_path)
    reports = Path(job['state']) / 'reports' / 'context'
    reports.mkdir(parents=True)
    (reports / 'report.json').write_text(json.dumps({'status': 'done', 'panels': [
        {'id': 'context_load', 'passes': [{'points': [{'context': 32768, 'c': 1, 'status': 'failed'}]}]}]}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and 'prefix-reuse failure' in row['error']


def test_exact_state_golden_runs_against_the_live_server_at_sweep_end(entry, tmp_path):
    golden = ['/opt/x/cuteafd', 'v41-golden', '--golden', '/g']
    with pytest.raises(ValueError, match='--exact-state runs at the end of the sweep'):
        cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                       exact_state=golden)
    job = cards.generate({**entry, 'levels': [1]}, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key',
                         {}, set(), None, 1, exact_state=golden)
    close = job['entry']['window']['close']
    assert close['required'] and close['argv'][:2] == ['sh', '-c']
    assert '--resume-url "$CUTEAFD_SMOKE_URL"' in close['argv'][2]
    assert close['argv'][4:8] == golden and close['argv'][-1] == str(Path(job['state']) / 'exact-state')
    with pytest.raises(ValueError, match='--exact-state uses the measurement window'):
        cards.generate({**entry, 'levels': [1]}, 'b', dict(instance='q', slot='s'), tmp_path, tmp_path / 'key',
                       {'PROFILE': 'nsys'}, set(), None, 1, exact_state=golden)


def test_client_runs_against_the_live_server_after_readiness(entry, tmp_path):
    client = ['/opt/x/agentic', 'record', '--output', 'session.json']
    with pytest.raises(ValueError, match='--client needs --panels none'):
        cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                       client=client)
    none = {**entry, 'profile': 'panels:', 'baseline': False}
    with pytest.raises(ValueError, match='--client needs --panels none and no sweep'):
        cards.generate({**none, 'levels': [1]}, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key',
                       {}, set(), None, 1, client=client)
    for kwargs in (dict(exact_state=['/x', 'g']), dict(cold_hosts=['raptor'])):
        with pytest.raises(ValueError, match='excludes --exact-state and --cold-window'):
            cards.generate(none, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                           client=client, **kwargs)
    with pytest.raises(ValueError, match='--client-timeout must be'):
        cards.generate(none, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                       client=client, client_timeout=0)
    job = cards.generate(none, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                         client=client)
    hook = job['entry']['precheck']
    out = Path(job['state']) / 'client'
    assert out.is_dir() and hook['required'] and hook['timeout_s'] == cards.CLIENT_TIMEOUT_S + 180 == 3780
    assert job['client'][:3] == ['env', f'CUTEAFD_CLIENT_OUT={out}', f'CUTEAFD_API_KEY_FILE={tmp_path / "key"}']
    assert job['client'][-len(client):] == client and hook['argv'][2].index('--precheck') < hook['argv'][2].index('/opt/x/agentic')
    assert json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]['precheck'] == hook
    # A card that already has a precheck (an expected pool) runs it first, then the client.
    job = cards.generate(none, 'b', dict(instance='q', slot='s'), tmp_path, tmp_path / 'key', {}, set(), 4096, 1,
                         client=client, client_timeout=600)
    hook = job['entry']['precheck']
    assert hook['argv'][:2] == ['sh', '-c'] and hook['timeout_s'] == 600 + 180
    assert hook['argv'][2].index('--precheck') < hook['argv'][2].index('/opt/x/agentic')
    with pytest.raises(ValueError, match='7200 s hook limit'):
        cards.generate(none, 'c', dict(instance='r', slot='s'), tmp_path, tmp_path / 'key', {}, set(), 4096, 1,
                       client=client, client_timeout=7200)


def test_client_hook_runs_in_its_output_directory(entry, tmp_path):
    none = {**entry, 'profile': 'panels:', 'baseline': False}
    job = cards.generate(none, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                         client=['sh', '-c', 'pwd > where; printf %s "$CUTEAFD_SMOKE_URL" > url; exit 3'])
    result = subprocess.run(job['entry']['precheck']['argv'], env={**os.environ, 'CUTEAFD_SMOKE_URL': 'http://h:1'})
    out = Path(job['state']) / 'client'
    assert result.returncode == 3
    assert (out / 'where').read_text().strip() == str(out) and (out / 'url').read_text() == 'http://h:1'


def test_client_dry_run_shows_the_hook_and_requires_panels_none(entry, tmp_path, monkeypatch, capsys):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    base = ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'base=b:s',
            '--state', str(state), '--dry-run', '--client', '/opt/x/agentic record --output s.json']
    monkeypatch.setattr(sys, 'argv', base)
    with pytest.raises(SystemExit):
        cards.main()
    assert '--client needs --panels none' in capsys.readouterr().err
    monkeypatch.setattr(sys, 'argv', base + ['--panels', 'none', '--client-timeout', '5400'])
    assert cards.main() == 0
    job = json.loads((state / 'plan.json').read_text())['jobs'][0]
    assert job['entry']['baseline'] is False and job['entry']['profile'] == 'panels:'
    assert job['entry']['precheck']['timeout_s'] == 5580
    output = capsys.readouterr().out
    assert '# smoke client (after readiness' in output and '/opt/x/agentic record --output s.json' in output


def test_fabric_probe_card_selector(entry, tmp_path):
    probes, scoped = cards.probe_selection(['v41-min:console,fabric'], [entry], {'a': {}, 'b': {}})
    assert not scoped
    assert probes['v41-min'] == {'console', 'fabric'}
    for arm in ('a', 'b'):
        job = cards.generate(entry, arm, dict(instance=arm, slot='s'), tmp_path,
                             tmp_path / 'key', {}, probes['v41-min'], None, 1)
        assert job['entry']['fabric'] is True


def test_fabric_probe_arm_selector(entry, tmp_path):
    probes, scoped = cards.probe_selection(['v41-min:', 'on:v41-min:fabric'], [entry], {'off': {}, 'on': {}})
    for arm, enabled in [('off', False), ('on', True)]:
        selected = probes['v41-min'] | scoped.get(arm, {}).get('v41-min', set())
        job = cards.generate(entry, arm, dict(instance=arm, slot='s'), tmp_path,
                             tmp_path / 'key', {}, selected, None, 1)
        assert job['entry']['fabric'] is enabled
    with pytest.raises(ValueError, match='probe arm'):
        cards.probe_selection(['missing:v41-min:fabric'], [entry], {'on': {}})


def test_arm_probe_preserves_card_defaults(entry, tmp_path, monkeypatch):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[{**entry, 'probes': ['console']}])))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--interleave', '--repeats', '1', '--arm', 'off=b:s', '--arm', 'on=c:s',
        '--probe', 'on:v41-min:fabric', '--state', str(state), '--dry-run'])
    assert cards.main() == 0
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    assert all(set(job['probes']) == {'console', 'fabric'} for job in jobs)
    assert all('observer' in job['entry'] for job in jobs)


def test_fabric_assessment_timed_contamination_and_unknown():
    phases = [dict(name='warmup', timed=False, assessments=['SparkNest traffic: x']),
              dict(name='decode', timed=True, assessments=['SparkNest traffic: x', 'foreign traffic: x',
                                                          'storage attribution unavailable: x', 'xmit_wait rising above idle: x'])]
    caveats = cards.fabric_assessment(phases)
    assert len(caveats) == 1
    assert all('decode:' in c and 'informational' in c for c in caveats)
    assert cards.fabric_assessment([]) == []


def test_mapped_table_backend_change_makes_the_ab_rerun(tmp_path):
    report = dict(panels=[dict(id='decode_content', passes=[dict(rows=[
        dict(mapped_tables=[dict(name='engram', backend='mincore-routed')], fabric=dict(name='decode_content/0')),
        dict(mapped_tables=[dict(name='engram', backend='mmap-fallback')], fabric=dict(name='decode_content/1')),
    ])])])
    caveats, contaminated = cards.table_backend_findings(cards.table_backend_phases(report))
    assert contaminated
    assert any('decode_content/1: engram read backend changed from mincore-routed to mmap-fallback' in c
               for c in caveats)
    rows = [dict(card='c', arm=arm, repeat=1, simulated=False, status='pass', C1=10,
                 table_caveats=caveats, table_contaminated=contaminated) for arm in ['base', 'candidate']]
    cards.write_summary(tmp_path, rows, {'base': {}, 'candidate': {}})
    assert json.loads((tmp_path / 'summary.json').read_text())['ab_verdict'] == 'rerun'
    text = (tmp_path / 'summary.md').read_text()
    assert 'A/B Verdict: Rerun' in text and 'mapped-table backend change' in text
    assert 'engram read backend changed' in text


def test_mmap_backend_from_startup_is_configuration_not_a_rerun(tmp_path):
    report = dict(panels=[dict(id='speed', passes=[dict(
        mapped_tables=[dict(name='ple', backend='mmap-fallback')])])])
    caveats, contaminated = cards.table_backend_findings(cards.table_backend_phases(report))
    assert not contaminated
    assert len(caveats) == 1 and 'configuration only' in caveats[0]
    rows = [dict(card='c', arm='candidate', repeat=1, simulated=False, status='pass', C1=10,
                 table_caveats=caveats, table_contaminated=contaminated)]
    cards.write_summary(tmp_path, rows, {'candidate': {}})
    assert json.loads((tmp_path / 'summary.json').read_text())['ab_verdict'] == 'eligible'
    assert 'Rerun' not in (tmp_path / 'summary.md').read_text()


def test_summary_retains_fabric_and_requires_rerun(tmp_path):
    rows = [dict(card='c', arm=arm, repeat=1, simulated=False, status='pass', C1=10,
                 fabric=[dict(name='decode', timed=True, ports=[dict(host='coordinator',device='nic',port=1,
                     sent_bytes=1_000_000_000,received_bytes=1_000_000_000,engine_sent_bytes=40,engine_received_bytes=40,
                     seconds=1, sparknest_sent_bytes=50,sparknest_received_bytes=50)])],
                 fabric_caveats=['decode: SparkNest traffic: rerun'] if arm == 'candidate' else [])
            for arm in ['base','candidate']]
    cards.write_summary(tmp_path, rows, {'base': {}, 'candidate': {}})
    data = json.loads((tmp_path/'summary.json').read_text())
    assert data['ab_verdict'] == 'rerun'
    assert data['rows'][1]['fabric'][0]['ports'][0]['sparknest_sent_bytes'] == 50
    text = (tmp_path/'summary.md').read_text()
    assert 'A/B Verdict: Rerun' in text and 'Fabric By Arm And Phase' in text
    assert 'SparkNest' in text and 'unknown' in text
    assert 'Fabric Health By Arm And Phase' in text and 'Retransmits (% of packets)' in text


def test_fabric_health_caveat_only_gates_timed_phases():
    warning = 'fabric health: port: retransmits 0.6% of packets exceed 0.5%'
    phases = [dict(name='warmup', timed=False, assessments=[warning]),
              dict(name='decode', timed=True, assessments=[warning])]
    assert cards.fabric_assessment(phases) == []
    phases[1]['ports'] = [dict(health=dict(retransmit_pct=0.6, retransmit_judged=True))]
    assert 'results remain valid' in cards.fabric_assessment(phases)[0]
    assert cards.fabric_rerun_reasons(phases) == []


def test_coordinator_host_load_is_advisory_and_never_forces_a_rerun(tmp_path):
    # A quiet coordinator records low values with no advisory. CPU pressure,
    # memory pressure and reclaim are each reported as advisory caveats, but
    # host load alone leaves the A/B eligible: calibration showed these bars do
    # not predict real slowdowns, so only paired evidence earns a rerun.
    quiet = dict(name='decode', timed=True, ports=[],
                 host_load=dict(cpu_some_avg10=1.0, memory_some_avg10=0.5, pgscan_pages_per_s=0.0, seconds=10))
    assert cards.host_load_advisories([quiet]) == []
    assert cards.fabric_assessment([quiet]) == []
    contaminated = [
        dict(cpu_some_avg10=25.0, memory_some_avg10=0.5, pgscan_pages_per_s=0.0),
        dict(cpu_some_avg10=1.0, memory_some_avg10=9.0, pgscan_pages_per_s=0.0),
        dict(cpu_some_avg10=1.0, memory_some_avg10=0.5, pgscan_pages_per_s=2000.0),
    ]
    phases = [dict(name='decode', timed=True, ports=[], host_load=load) for load in contaminated]
    assert cards.fabric_rerun_reasons(phases) == []
    advisories = cards.host_load_advisories(phases)
    assert all('(advisory)' in a for a in advisories), advisories
    assert any('CPU pressure' in a and '25.0%' in a for a in advisories), advisories
    assert any('memory pressure' in a and '9.0%' in a for a in advisories), advisories
    assert any('page reclaim' in a and '2000 pages/s' in a for a in advisories), advisories
    assert cards.host_load_advisories([dict(phases[0], timed=False)]) == []
    assert set(advisories) <= set(cards.fabric_assessment(phases))
    rows = [dict(card='c', arm='candidate', repeat=1, simulated=False, status='pass', C1=10, fabric=phases)]
    cards.write_summary(tmp_path, rows, {'candidate': {}})
    assert json.loads((tmp_path / 'summary.json').read_text())['ab_verdict'] == 'eligible'
    assert 'A/B Verdict: Rerun' not in (tmp_path / 'summary.md').read_text()


def _checkout(path, run_sh=True):
    path.mkdir(parents=True)
    subprocess.run(['git', 'init', '-q', str(path)], check=True)
    if run_sh:
        (path / 'run.sh').write_text('#!/bin/sh\n')
    subprocess.run(['git', '-C', str(path), '-c', 'user.name=t', '-c', 'user.email=t@t', 'add', '-A'], check=True)
    subprocess.run(['git', '-C', str(path), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '--allow-empty', '-m', 'x'], check=True)
    return subprocess.run(['git', '-C', str(path), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()


def _per_arm_dry_run(entry, tmp_path, monkeypatch, capsys, extra):
    kit = tmp_path / 'kit'
    kit.mkdir(exist_ok=True)
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--state', str(state),
                                      '--task', 'perarm', '--dry-run', *extra])
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'native-phase')
    monkeypatch.setattr(cards, 'build_slot_capable', lambda rev: True)
    monkeypatch.setattr(cards, 'seed_option_capable', lambda rev: True)
    assert cards.main() == 0
    out = capsys.readouterr().out
    smoke = [line for line in out.splitlines() if 'bench smoke' in line]
    plan = json.loads((state / 'plan.json').read_text())
    return smoke, plan


def test_build_arms_serve_through_their_own_source_checkout(entry, tmp_path, monkeypatch, capsys):
    smoke, plan = _per_arm_dry_run(entry, tmp_path, monkeypatch, capsys,
                                   ['--arm', 'base=b:s1', '--arm', 'cand=c:s2', '--build', 'base=HEAD', '--build', 'cand=HEAD', '--repo', '/global'])
    home = Path.home() / 'Developer/cuteafd/peerswarm.state/caches/builds/perarm'
    assert len(smoke) == 2
    for arm in ('base', 'cand'):
        wanted = str(home / ('source-' + arm))
        assert any(f'--repo {wanted} ' in line for line in smoke)
        assert plan['arms'][arm]['repo'] == wanted
        assert next(j for j in plan['jobs'] if j['arm'] == arm)['launcher']['repo'] == wanted
    assert not any('/global' in line for line in smoke)


def test_coordinator_only_build_claims_its_root_before_any_build_work(tmp_path, monkeypatch):
    # A 0-Spark (coordinator-only) export claims the WIP root on raptor before the
    # source checkout runs, so a failed or interrupted build still leaves a root
    # this task owns and a later --resume never has to adopt an unowned one.
    home = tmp_path / 'home'
    monkeypatch.setattr(Path, 'home', lambda: home)
    config = tmp_path / 'zero.config'
    config.write_text('MODEL_ID=zai-org/GLM-5.3\nSPARK_COUNT=0\n')
    card = dict(name='zero', family='glm5', config=str(config), sparks=[], set={})
    root = home / 'Developer/cuteafd/peerswarm.state/caches/builds/wip-test-base'
    marker = root / '.wip-card-owner.json'
    revision = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    real = subprocess.run
    seen = []
    def run(cmd, **kwargs):
        if not isinstance(cmd, list) or cmd[0] == 'git':
            return real(cmd, **kwargs)
        if '-c' in cmd:  # the owner marker writes under the redirected home
            return real(cmd, **kwargs, env={**os.environ, 'HOME': str(home)})
        seen.append((Path(str(cmd[0])).name, marker.is_file()))
        return subprocess.CompletedProcess(cmd, 0, '' if kwargs.get('text') else b'', '')
    def build(cmd, **kwargs):
        seen.append((Path(str(cmd[0])).name, marker.is_file()))
        return 0
    monkeypatch.setattr(cards, 'run_build', build)
    monkeypatch.setattr(cards.subprocess, 'run', run)
    cards.build_arms({'base': revision}, cards.arms_from(['base=test-base:s']), [card], tmp_path, 'task', False)
    assert seen, 'build_arms ran no build command'
    assert all(claimed for _name, claimed in seen), seen
    assert json.loads(marker.read_text()) == dict(task='task', instance='test-base')
    assert json.loads((tmp_path / 'plan.json').read_text())['arms']['base']['cleanup_hosts']


def test_arm_repo_overrides_arm_wip_and_unmapped_arm_falls_back_to_repo(entry, tmp_path, monkeypatch, capsys):
    pinned, fallback = tmp_path / 'pinned', tmp_path / 'fallback'
    pinned_head, fallback_head = _checkout(pinned), _checkout(fallback)
    smoke, plan = _per_arm_dry_run(entry, tmp_path, monkeypatch, capsys,
                                   ['--arm', 'a=a:s', '--arm', 'b=b:s2', '--arm-wip', 'a=shared-a', '--arm-repo', f'a={pinned}', '--repo', str(fallback)])
    jobs = {j['arm']: j for j in plan['jobs']}
    assert jobs['a']['launcher'] == dict(repo=str(pinned), commit=pinned_head)
    assert jobs['b']['launcher'] == dict(repo=str(fallback), commit=fallback_head)
    assert sum(f'--repo {pinned} ' in line for line in smoke) == 1 and sum(f'--repo {fallback} ' in line for line in smoke) == 1


def _dry_run_with_launcher(entry, tmp_path, monkeypatch, run_sh):
    # #320: --dry-run runs the real path's CPU deployment preflight through the arm's launcher.
    monkeypatch.setattr(cards, 'preflight_deployment', REAL_PREFLIGHT_DEPLOYMENT)
    launcher = tmp_path / 'launcher'
    _checkout(launcher)
    (launcher / 'run.sh').write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$(dirname "$0")/argv"\n' + run_sh)
    (launcher / 'run.sh').chmod(0o755)
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--interleave', '--repeats', '2',
                                      '--arm', 'base=b:s', '--arm', 'cand=c:s', '--arm-repo', f'base={launcher}',
                                      '--arm-repo', f'cand={launcher}', '--state', str(tmp_path / 'state'), '--dry-run'])
    return launcher


def test_dry_run_fails_on_a_layout_the_launcher_refuses(entry, tmp_path, monkeypatch, capsys):
    refusal = 'sizing-only layout: Ergo serving without Spark expert ranks has no qualified launch path (not launchable in this build)'
    launcher = _dry_run_with_launcher(entry, tmp_path, monkeypatch, f"echo '{refusal}' >&2\nexit 2\n")
    with pytest.raises(ValueError, match='dry-run deployment preflight failed:\n  v41-min/base: '
                       'launcher deployment preflight refused: ' + re.escape(refusal)) as error:
        cards.main()
    # Once per arm and card, not per repeat.
    assert str(error.value).splitlines()[1:] == [
        f'  v41-min/{arm}: launcher deployment preflight refused: {refusal}' for arm in ('base', 'cand')]
    assert {'--dry-run', '--total-capacity'} <= set((launcher / 'argv').read_text().splitlines())
    assert 'bench smoke' not in capsys.readouterr().out


def test_dry_run_passes_a_layout_the_launcher_admits(entry, tmp_path, monkeypatch, capsys):
    launcher = _dry_run_with_launcher(entry, tmp_path, monkeypatch,
                                      'echo planning\necho \'{"spark_roles": [], "speculator": "dspark"}\'\n')
    assert cards.main() == 0
    assert {'--dry-run', '--total-capacity'} <= set((launcher / 'argv').read_text().splitlines())
    out = capsys.readouterr().out
    assert sum('bench smoke' in line for line in out.splitlines()) == 4
    assert 'deployment preflight skipped' not in out


def test_dry_run_skips_deployment_preflight_for_a_launcher_it_does_not_create(entry, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cards, 'preflight_deployment', REAL_PREFLIGHT_DEPLOYMENT)
    monkeypatch.setenv('CUTEAFD_BUILD_ROOT', str(tmp_path / 'builds'))
    monkeypatch.setattr(cards, 'build_lock_mode', lambda rev: 'native-phase')
    monkeypatch.setattr(cards, 'build_slot_capable', lambda rev: True)
    monkeypatch.setattr(cards, 'seed_option_capable', lambda rev: True)
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
                                      '--state', str(tmp_path / 'state'), '--task', 'dry-skip', '--dry-run',
                                      '--arm', 'base=b:s1', '--build', 'base=HEAD'])
    assert cards.main() == 0
    out = capsys.readouterr().out.splitlines()
    source = tmp_path / 'builds/dry-skip/source-base'
    assert f'# deployment preflight skipped for arm base: launcher {source} does not exist in a dry run' \
        ' (a --build source or slot launcher checkout)' in out
    assert sum('bench smoke' in line for line in out) == 1


def test_build_ref_is_pinned_once_across_build_and_launcher(entry, tmp_path, monkeypatch, capsys, fake_repo):
    # A symbolic --build ref is resolved once, before the builds; if work moves it while
    # the (hours-long) build runs, the build record and the launcher phase keep the commit
    # that was resolved first, never the moved ref (#315).
    repo = fake_repo
    monkeypatch.setattr(cards, 'REPO', repo)
    monkeypatch.setattr(cards, 'toolchain_hash', lambda revision: 'fixture-toolchain')
    subprocess.run(['git', '-C', str(repo), 'commit', '--allow-empty', '-qm', 'second fixture'], check=True)
    ref = 'refs/wip-cards-315-pin'
    def git(*args):
        return subprocess.run(['git', '-C', str(cards.REPO), *args], capture_output=True, text=True, check=True).stdout.strip()
    first, moved = git('rev-parse', 'HEAD'), git('rev-parse', 'HEAD~1')
    assert first != moved
    git('update-ref', ref, first)
    real_build_arms = cards.build_arms
    def build_arms_then_move(builds, *args):
        git('update-ref', ref, moved)  # dev advances while the build runs
        real_build_arms(builds, *args)
    monkeypatch.setattr(cards, 'build_arms', build_arms_then_move)
    try:
        _smoke, plan = _per_arm_dry_run(entry, tmp_path, monkeypatch, capsys,
                                        ['--arm', 'base=b:s', '--build', f'base={ref}'])
        assert git('rev-parse', ref) == moved  # the ref really did move between the phases
        arm = plan['arms']['base']
        assert arm['build_revision'] == first and arm['repo_commit'] == first
    finally:
        git('update-ref', '-d', ref)


def _git(path, *args):
    return subprocess.run(['git', '-C', str(path), '-c', 'user.name=t', '-c', 'user.email=t@t',
                           '-c', 'protocol.file.allow=always', *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def _checkout_with_submodule(tmp_path, name):
    """A launcher checkout whose third_party/sparkinfer submodule is pinned by
    third_party/sparkinfer.lock.json, plus a clone of it with the submodule never
    initialized (a fresh `git worktree add`)."""
    upstream = tmp_path / 'sparkinfer-upstream'
    if not upstream.exists():
        _checkout(upstream, run_sh=False)
    pinned = _real_head(upstream)
    repo = tmp_path / name
    _checkout(repo)
    _git(repo, 'submodule', '-q', 'add', str(upstream), 'third_party/sparkinfer')
    (repo / 'third_party/sparkinfer.lock.json').write_text(json.dumps(dict(schema=1, revision=pinned)))
    (repo / 'scripts/dev').mkdir(parents=True)
    (repo / 'scripts/dev/submodule-init-local').write_text('#!/bin/sh\n')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-qm', 'pin sparkinfer')
    fresh = tmp_path / (name + '-fresh')
    _git(tmp_path, 'clone', '-q', str(repo), str(fresh))
    return repo, fresh, pinned


def test_uninitialized_arm_submodule_refuses_before_any_lock(entry, tmp_path, monkeypatch, capsys):
    # #2722: the seal checks the build copy, but run.sh verifies the live arm worktree's
    # SparkInfer source; an uninitialized one must refuse before any build, seed lease
    # or hardware ticket, naming the worktree and its own submodule-init-local.
    monkeypatch.setattr(cards, 'check_launcher_submodules', REAL_CHECK_LAUNCHER_SUBMODULES)
    good, fresh, pinned = _checkout_with_submodule(tmp_path, 'launcher')
    assert cards.submodule_problems(good) == []
    assert cards.submodule_problems(fresh) == ['third_party/sparkinfer is not initialized']
    def forbidden(*args, **kwargs):
        raise AssertionError('took a build, seed or hardware step before refusing')
    monkeypatch.setattr(cards, 'build_arms', forbidden)
    monkeypatch.setattr(cards.hwlock, 'hold', forbidden)
    with pytest.raises(ValueError) as refused:
        _per_arm_dry_run(entry, tmp_path, monkeypatch, capsys,
                         ['--arm', 'a=a:s', '--arm', 'b=b:s2', '--arm-repo', f'a={fresh}', '--repo', str(good)])
    message = str(refused.value)
    assert 'refused before taking any lock' in message
    assert f'arm a: launcher worktree {fresh}: third_party/sparkinfer is not initialized' in message
    assert f"fix with {fresh / 'scripts/dev/submodule-init-local'}" in message
    assert 'arm b' not in message
    assert not (fresh / 'third_party/sparkinfer/.git').exists()  # refused, never initialized for its owner
    # A submodule checked out away from the recorded commit, and a lock that disagrees
    # with the gitlink, refuse too.
    _git(good / 'third_party/sparkinfer', 'commit', '-q', '--allow-empty', '-m', 'local edit')
    assert cards.submodule_problems(good)[0].startswith('third_party/sparkinfer is checked out at ')
    _git(good / 'third_party/sparkinfer', 'checkout', '-q', pinned)
    (good / 'third_party/sparkinfer.lock.json').write_text(json.dumps(dict(schema=1, revision='0' * 40)))
    assert cards.submodule_problems(good) == [f'third_party/sparkinfer is at {pinned[:12]}, not 000000000000 pinned by sparkinfer.lock.json']


def _launcher_fixture(tmp_path):
    """A source repository whose dev commit's launcher rejects L2_PREFETCH and whose
    candidate commit (on a branch) accepts it, with a minimal checkout helper in
    place of wip-source-checkout.sh. Returns (repo, dev_commit, candidate_commit)."""
    repo = tmp_path / 'source'
    def launcher(accepts):
        run_sh = repo / 'run.sh'
        run_sh.write_text('#!/bin/sh\n'
                          + ('' if accepts else 'case "$*" in *L2_PREFETCH=*) echo "L2_PREFETCH is unsupported" >&2; exit 2;; esac\n')
                          + 'echo \'{"spark_roles": [], "speculator": "dspark"}\'\n')
        run_sh.chmod(0o755)
    repo.mkdir()
    _git(repo, 'init', '-q', '-b', 'dev')
    helper = repo / 'scripts/build/wip-source-checkout.sh'
    helper.parent.mkdir(parents=True)
    helper.write_text('#!/bin/sh\nset -e\ngit -C "$1" worktree add -q --detach "$3" "$2"\n')
    launcher(accepts=False)
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-qm', 'dev launcher')
    dev = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', '-qb', 'candidate')
    launcher(accepts=True)
    _git(repo, 'commit', '-qam', 'candidate launcher accepts L2_PREFETCH')
    candidate = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'checkout', '-q', 'dev')
    return repo, dev, candidate


def _stamped_slot(home, instance, slot, stamp):
    workspace = home / 'Developer/cuteafd/peerswarm.state/caches/builds' / ('wip-' + instance) / 'slots' / slot / 'coordinator/workspace'
    workspace.mkdir(parents=True)
    if stamp is not None:
        (workspace / '.cuteafd-source-revision').write_text(stamp + '\n')


def test_each_slot_arm_validates_against_its_own_launcher(entry, tmp_path, monkeypatch):
    # #2831: the candidate's launcher accepts a key dev's rejects. Each WIP slot arm
    # resolves the launcher of the commit its slot records, so dev's refusal never
    # reaches the candidate and the candidate's launcher never serves dev's binary.
    monkeypatch.setattr(cards, 'slot_launcher', REAL_SLOT_LAUNCHER)
    monkeypatch.setattr(cards, 'preflight_deployment', REAL_PREFLIGHT_DEPLOYMENT)
    repo, dev, candidate = _launcher_fixture(tmp_path)
    home = tmp_path / 'home'
    monkeypatch.setattr(Path, 'home', lambda: home)
    monkeypatch.setattr(cards, 'REPO', repo)
    _stamped_slot(home, 'ab-base', 'base', dev)
    _stamped_slot(home, 'ab-cand', 'cand', candidate)
    arms = cards.resolve_launchers(cards.arms_from(['base=ab-base:base', 'cand=ab-cand:cand']), [], {}, repo,
                                   tmp_path, 'per-arm', False)
    # dev's slot serves through the checkout wip-cards runs from, which sits at its commit;
    # the candidate's through its own checkout, never the global one.
    assert arms['base'] == {**arms['base'], 'repo': str(repo), 'repo_commit': dev}
    own = home / 'Developer/cuteafd/peerswarm.state/caches/builds/per-arm' / ('launcher-' + candidate[:12])
    assert arms['cand'] == {**arms['cand'], 'repo': str(own), 'repo_commit': candidate}
    assert _git(own, 'rev-parse', 'HEAD') == candidate
    for name, accepted in (('base', False), ('cand', True)):
        job = make(entry, tmp_path / name, arm=name, instance=arms[name]['instance'])
        job['entry']['set']['L2_PREFETCH'] = 'auto'
        if accepted:
            assert cards.preflight_deployment(job, arms[name])['speculator'] == 'dspark'
        else:
            with pytest.raises(ValueError, match='L2_PREFETCH is unsupported'):
                cards.preflight_deployment(job, arms[name])
    # A rerun (--resume) reuses the candidate's launcher checkout.
    again = cards.resolve_launchers(cards.arms_from(['cand=ab-cand:cand']), [], {}, repo, tmp_path, 'per-arm', False)
    assert again['cand']['repo'] == str(own)
    # A slot that records no source, or a dirty one, refuses instead of using the global launcher.
    _stamped_slot(home, 'ab-none', 'none', None)
    with pytest.raises(ValueError, match=r'none: WIP slot ab-none:none records no source revision.*--arm-repo none=PATH'):
        cards.resolve_launchers(cards.arms_from(['none=ab-none:none']), [], {}, repo, tmp_path, 'per-arm', False)
    _stamped_slot(home, 'ab-dirty', 'dirty', candidate + ' dirty')
    with pytest.raises(ValueError, match='not a clean commit'):
        cards.resolve_launchers(cards.arms_from(['dirty=ab-dirty:dirty']), [], {}, repo, tmp_path, 'per-arm', False)
    # --arm-repo still overrides a slot, with or without a recorded source.
    pinned = cards.resolve_launchers(cards.arms_from(['none=ab-none:none']), [f'none={own}'], {}, repo, tmp_path, 'per-arm', False)
    assert pinned['none']['repo'] == str(own) and pinned['none']['repo_commit'] == candidate


def test_slot_launcher_reuses_its_own_checkout_with_publishing_submodules_uninitialized(tmp_path, monkeypatch):
    # #2924: wip-source-checkout.sh initializes only the build submodules; the launcher it
    # made must pass the clean check slot_launcher reuses it under (the grant-time preflight),
    # not refuse as "not a clean checkout".
    monkeypatch.setattr(cards, 'slot_launcher', REAL_SLOT_LAUNCHER)
    repo, _fresh, pinned = _checkout_with_submodule(tmp_path, 'source')
    publishing = tmp_path / 'gptqmodel-upstream'
    _checkout(publishing, run_sh=False)
    _git(repo, 'submodule', '-q', 'add', str(publishing), 'third_party/gptqmodel')
    (repo / 'third_party/gptqmodel.lock.json').write_text(json.dumps(dict(schema=1, revision=_real_head(publishing))))
    helper = repo / 'scripts/build/wip-source-checkout.sh'
    helper.parent.mkdir(parents=True)
    # As the real script: build submodules only, never the publishing ones.
    helper.write_text('#!/bin/sh\nset -e\ngit -C "$1" worktree add -q --detach "$3" "$2"\n'
                      'git -C "$3" -c protocol.file.allow=always submodule -q update --init -- third_party/sparkinfer\n')
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-qm', 'publishing submodule')
    candidate = _git(repo, 'rev-parse', 'HEAD')
    _git(repo, 'commit', '-q', '--allow-empty', '-m', 'dev moves on')
    home = tmp_path / 'home'
    monkeypatch.setattr(Path, 'home', lambda: home)
    monkeypatch.setattr(cards, 'REPO', repo)
    _stamped_slot(home, 'ab-cand', 'cand', candidate)
    own = home / 'Developer/cuteafd/peerswarm.state/caches/builds/grant' / ('launcher-' + candidate[:12])
    for _turn in ('preflight', 'grant-time preflight'):
        arms = cards.resolve_launchers(cards.arms_from(['cand=ab-cand:cand']), [], {}, repo, tmp_path, 'grant', False)
        assert arms['cand']['repo'] == str(own) and arms['cand']['repo_commit'] == candidate
    status = _git(own, 'submodule', 'status')
    assert f'-{_real_head(publishing)} third_party/gptqmodel' in status
    assert f' {pinned} third_party/sparkinfer' in status
    assert cards.submodule_problems(own) == []
    # A build submodule left uninitialized still refuses, and so does a publishing one away from its pin.
    _git(own, 'submodule', '-q', 'deinit', '-f', 'third_party/sparkinfer')
    assert cards.submodule_problems(own) == ['third_party/sparkinfer is not initialized']
    with pytest.raises(ValueError, match='is not a clean checkout of'):
        cards.resolve_launchers(cards.arms_from(['cand=ab-cand:cand']), [], {}, repo, tmp_path, 'grant', False)
    _git(own, '-c', 'protocol.file.allow=always', 'submodule', '-q', 'update', '--init', '--', 'third_party/sparkinfer')
    _git(own, '-c', 'protocol.file.allow=always', 'submodule', '-q', 'update', '--init', '--', 'third_party/gptqmodel')
    assert cards.submodule_problems(own) == []
    _git(own / 'third_party/gptqmodel', 'commit', '-q', '--allow-empty', '-m', 'local edit')
    assert cards.submodule_problems(own)[0].startswith('third_party/gptqmodel is checked out at ')


def test_launcher_optional_submodules_are_exactly_those_the_source_checkout_skips():
    text = (cards.REPO / 'scripts/build/wip-source-checkout.sh').read_text()
    gitmodules = (cards.REPO / '.gitmodules').read_text()
    paths = set(re.findall(r'^\s*path = (\S+)$', gitmodules, re.M))
    initialized = set(re.findall(r'submodule_from_local "\$dest" (\S+)', text))
    assert initialized and initialized <= paths
    assert cards.LAUNCHER_OPTIONAL_SUBMODULES == paths - initialized


def test_per_arm_repo_preflight_refusals(tmp_path, monkeypatch):
    arms = lambda: cards.arms_from(['a=a:s', 'b=b:s2'])
    no_run, plain = tmp_path / 'no-run', tmp_path / 'plain'
    _checkout(no_run, run_sh=False)
    plain.mkdir()
    (plain / 'run.sh').write_text('#!/bin/sh\n')
    good = tmp_path / 'good'
    _checkout(good)
    with pytest.raises(ValueError, match='no run.sh'):
        cards.resolve_launchers(arms(), [f'a={no_run}'], {}, good, tmp_path, 'perarm', False)
    with pytest.raises(ValueError, match='not a git checkout'):
        cards.resolve_launchers(arms(), [f'a={plain}'], {}, good, tmp_path, 'perarm', False)
    with pytest.raises(ValueError, match='invalid --arm-repo'):
        cards.resolve_launchers(arms(), [f'zz={good}'], {}, good, tmp_path, 'perarm', False)
    with pytest.raises(ValueError, match='refuses --build'):
        cards.resolve_launchers(arms(), [f'a={good}'], {'a': 'HEAD'}, good, tmp_path, 'perarm', False)
    # A built arm's checkout must sit at the commit resolve_builds pinned, never a ref re-resolved here.
    head = subprocess.run(['git', '-C', str(cards.REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True).stdout.strip()
    monkeypatch.setattr(Path, 'home', lambda: tmp_path / 'home')
    source = tmp_path / 'home/Developer/cuteafd/peerswarm.state/caches/builds/perarm/source-a'
    _checkout(source)
    with pytest.raises(ValueError, match='not its built revision'):
        cards.resolve_launchers(arms(), [], {'a': head}, good, tmp_path, 'perarm', False)
    monkeypatch.setattr(cards, 'git_head', lambda repo: head if Path(repo) == source else _real_head(repo))
    resolved = cards.resolve_launchers(arms(), [], {'a': head}, good, tmp_path, 'perarm', False)
    assert resolved['a']['repo'] == str(source) and resolved['a']['repo_commit'] == head
    assert resolved['b']['repo'] == str(good)


def _real_head(repo):
    result = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def test_summary_row_records_the_launcher(tmp_path):
    job = dict(card='c', arm='a', repeat=1, simulated=True, state=str(tmp_path), launcher=dict(repo='/r', commit='abc'),
               entry=dict(name='c', set={}))
    assert cards.summarize_job(job, 1)['launcher'] == dict(repo='/r', commit='abc')


def test_every_required_smoke_field_is_advertised_by_the_dry_run():
    # binary_supports looks for FIELD= in the smoke dry-run line; a field wip-cards can
    # require but smoke.rs never prints would refuse every binary, however new.
    source = (ROOT / 'scripts/bench/wip-cards.py').read_text()
    block = source[source.index("    fields = ['fabric', 'warm_prelude']"):source.index('    # Everything checkable without hardware')]
    required = {name for name in re.findall(r"\['([a-z_0-9]+)'\]", block)
                if name not in ('entry', 'launcher', 'repo', 'binary', 'set')}
    dry_run = (ROOT / 'rust/crates/cuteafd-bench/src/smoke.rs').read_text()
    line = next(text for text in dry_run.splitlines() if 'api_key_file={}' in text)
    advertised = set(re.findall(r'([a-z_0-9]+)=\{', line))
    assert 'lossless_concurrency' in required
    assert required <= advertised, sorted(required - advertised)


@pytest.mark.parametrize('damage', ['', 'revision', 'seal', 'instance', 'unsealed-revision', 'extra-slot',
                                    'meta-symlink', 'sums-symlink', 'workspace-symlink'])
def test_owner_marker_adopts_only_matching_sealed_retry_root(tmp_path, damage):
    import hashlib
    home = tmp_path / 'home'
    root = home / REMOTE_BUILDS / 'wip-test'
    role = root / 'slots/s/coordinator'
    art = role / 'workspace/.cuteafd-wip'
    art.mkdir(parents=True)
    revision = 'a' * 40
    raw_revision = (revision + '\n').encode()
    (role / 'workspace/.cuteafd-source-revision').write_bytes(raw_revision)
    source = (hashlib.sha256(raw_revision).hexdigest() + '  ./.cuteafd-source-revision\n').encode()
    if damage == 'unsealed-revision':
        source = b'not the source revision\n'
    (role / 'SOURCE_SHA256SUMS').write_bytes(source)
    (art / 'ARTIFACT_SHA256SUMS').write_bytes(b'fixture')
    meta = dict(slot='s', role='coordinator', wip_instance='other' if damage == 'instance' else 'test',
                source_manifest_sha256=hashlib.sha256(source).hexdigest(),
                artifact_manifest_sha256=hashlib.sha256(b'fixture').hexdigest())
    raw = json.dumps(meta).encode()
    (role / 'META.json').write_bytes(raw)
    (role / 'FINGERPRINT').write_text(hashlib.sha256(raw).hexdigest() if damage != 'seal' else 'bad')
    if damage == 'extra-slot':
        (root / 'slots/foreign').mkdir()
    if damage in ('meta-symlink', 'sums-symlink'):
        # Same bytes, but the proof is a symlink to a copy outside the role directory.
        name = 'META.json' if damage == 'meta-symlink' else 'SOURCE_SHA256SUMS'
        copy = tmp_path / ('copy-' + name)
        copy.write_bytes((role / name).read_bytes())
        (role / name).unlink()
        (role / name).symlink_to(copy)
    if damage == 'workspace-symlink':
        moved = tmp_path / 'moved-workspace'
        (role / 'workspace').rename(moved)
        (role / 'workspace').symlink_to(moved)
    raptor_root = cards.cuteafd_paths.builds_root(cards.REPO) / 'wip-test'  # the same root under the Spark's home
    script = cards.owner_marker_script(str(raptor_root), 'task', 'test', 's', 'b' * 40 if damage == 'revision' else revision)
    result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True,
                            env={**os.environ, 'HOME': str(home)}, timeout=10)
    marker = root / '.wip-card-owner.json'
    if damage:
        assert result.returncode and not marker.exists()
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(marker.read_text()) == dict(task='task', instance='test')


def _expert_leg(tmp_path, has):
    """build_expert with native_store_has answering from `has` in order; returns trace lines."""
    function = _wip_function('build_expert() (', '\n# Role builders end here.')
    tools = _trace_tools(tmp_path)
    home = tmp_path / 'home'
    (home / cards.cuteafd_paths.REMOTE_CACHE_ROOT).mkdir(parents=True, exist_ok=True)
    trace = tmp_path / 'trace'
    answers = tmp_path / 'answers'
    answers.write_text(''.join(f'{int(not a)}\n' for a in has))
    setup = f'''set -euo pipefail
repo_root={str(ROOT)!r}
sync_seed_source() {{ :; }}
release_die() {{ exit 2; }}
slot=test seed_host=kakapo spark_container=owned SPARK_EXPERT_DOCKER_DEV=image
wip_spark_image_layers='[]'; declare -A wip_spark_image_ids=([kakapo]=image)
wip_spark_tp_roles='tp3;tp6' bf16_families= audio_aot=OFF wip_pmul_spark=
'''
    stub = f'''
native_store_has() {{ local rc; rc="$(head -1 {str(answers)!r})"; sed -i 1d {str(answers)!r}; printf 'has %s\\n' "$rc" >> "$TRACE"; return "$rc"; }}
'''
    subprocess.run(['bash', '-c', setup + function + stub + '\nbuild_expert'], check=True, timeout=30,
                   env={**os.environ, 'HOME': str(home), 'PATH': str(tools) + ':' + os.environ['PATH'], 'TRACE': str(trace)})
    return trace.read_text().splitlines()


def test_native_cache_hit_on_a_lan_seed_restores_without_rebuilding(tmp_path):
    lines = _expert_leg(tmp_path, [True])
    native = [line for line in lines if line.endswith('/wip/output/expert native')]
    assert len(native) == 1 and 'CUTEAFD_WIP_NATIVE_REQUIRE_HIT=1' in native[0]


@pytest.mark.parametrize('stop', [None, 'TERM', 'INT', 'HUP'])
def test_one_serving_turn_covers_all_arms_repeats_and_teardown(entry, tmp_path, monkeypatch, stop):
    import contextlib
    import signal
    events, smoke_envs = [], []
    held = []
    real_hold = cards.hwlock.hold
    @contextlib.contextmanager
    def hold(names, wait, *args, **kwargs):
        assert not held
        assert wait == 123
        events.append('grant')
        with real_hold(names, wait, *args, **kwargs):
            held.extend(names)
            try:
                yield
            finally:
                events.append('release')
                held.clear()
    monkeypatch.setattr(cards.hwlock, 'hold', hold)
    original_preflight = cards.preflight_at_grant
    def at_grant(job, arm):
        assert held == ['sparks', 'gpu0']
        events.append('prelaunch-' + job['arm'])
        return original_preflight(job, arm)
    monkeypatch.setattr(cards, 'preflight_at_grant', at_grant)
    def finished(job):
        assert held
        events.append('teardown-' + job['arm'])
        if stop:
            cards.forward_stop(getattr(signal, 'SIG' + stop))
            return 128 + getattr(signal, 'SIG' + stop)
        return 0
    argv = ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'], '--interleave',
            '--repeats', '2', '--arm', 'base=b:s', '--arm', 'cand=c:s', '--wait', '123',
            '--state', str(tmp_path / 'state')]
    rc, launched = _run_main(monkeypatch, argv, rc_for=finished, smoke_envs=smoke_envs)
    assert rc == (128 + getattr(signal, 'SIG' + stop) if stop else 0)
    expected = ['base'] if stop else ['base', 'cand', 'cand', 'base']
    assert launched == ['v41-min/' + arm for arm in expected]
    assert events == ['grant', *[event for arm in expected for event in ('prelaunch-' + arm, 'teardown-' + arm)], 'release']
    assert all(env['CUTEAFD_HW_LOCKS_HELD'] == 'sparks,gpu0' for env in smoke_envs)
    assert not held
    assert cards.hwlock.is_free(['sparks', 'gpu0'])


@pytest.mark.parametrize('mode', ['legacy-full-build', 'native-phase'])
def test_all_build_paths_finish_before_shared_serving_turn(entry, tmp_path, monkeypatch, mode):
    import contextlib
    events = []
    @contextlib.contextmanager
    def hold(*args, **kwargs):
        assert events == ['build-base', 'build-cand']
        events.append('grant')
        yield
        events.append('release')
    def build(builds, arms, *args):
        # Each build's own lock/export behavior is unchanged; never under the
        # serving union, including old wip.sh's full-build hardware lock.
        for name in builds:
            assert 'grant' not in events
            arms[name]['build_lock_mode'] = mode
            events.append('build-' + name)
    monkeypatch.setattr(cards, 'build_arms', build)
    monkeypatch.setattr(cards.hwlock, 'hold', hold)
    real_resolve = cards.resolve_launchers
    monkeypatch.setattr(cards, 'resolve_launchers', lambda arms, repos, builds, *args:
                        real_resolve(arms, repos, {}, *args))
    argv = ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'], '--interleave',
            '--repeats', '1', '--arm', 'base=b:s', '--arm', 'cand=c:s',
            '--build', 'base=HEAD', '--build', 'cand=HEAD', '--state', str(tmp_path / 'state')]
    assert _run_main(monkeypatch, argv)[0] == 0
    assert events == ['build-base', 'build-cand', 'grant', 'release']


def test_serving_lock_union_follows_the_resolved_layout():
    import itertools
    for gpus, hosts, exclusive, family in itertools.product(
            ([0], [1], [0, 1]), ([], ['ostrich'], ['rhea'], ['moa'], ['rhea', 'moa']),
            (None, False, True), ('deepseek_v41', 'glm5_flash')):
        entry = dict(gpus=gpus, sparks=hosts, family=family)
        if exclusive is not None:
            entry['exclusive'] = exclusive
        expected = (['sparks'] if set(hosts) & set(cards.HOSTS[:4]) else []) + [f'gpu{gpu}' for gpu in (0, 1) if gpu in gpus]
        expected += [host for host in ('rhea', 'moa') if host in hosts]
        assert cards.serving_locks([dict(entry=entry)]) == expected


def test_serving_lock_cases_match_the_shared_parity_fixture():
    # Rust smoke.rs locks_for reads the same table (lock_cases_match_the_shared_parity_fixture).
    fixture = json.loads((ROOT / 'rust/crates/cuteafd-bench/tests/fixtures/serving-locks.json').read_text())
    for case in fixture['cases']:
        entry = dict(gpus=case['gpus'], sparks=case['sparks'], family=case.get('family'))
        if 'exclusive' in case:
            entry['exclusive'] = case['exclusive']
        expected = [lock.removesuffix('.lock') for lock in case['locks']]
        assert cards.serving_locks([dict(entry=entry)]) == expected, case['name']


def test_card_layout_is_the_lock_source():
    # V4.1 min card: one coordinator GPU and three pool Sparks.
    card = dict(config='unused.config', gpus=[0], sparks=['ostrich', 'dodo', 'emu'],
                resolved_values={'COORDINATOR_GPUS': '0', 'SPARK_COUNT': '3'})
    assert cards.card_layout(card) == ([0], ['ostrich', 'dodo', 'emu'])
    assert cards.layout_locks([cards.card_layout(card)]) == ['sparks', 'gpu0']
    # A 0-Spark card keeps its GPUs and takes no sparks lock, even on GPU0.
    card['resolved_values'] = {'COORDINATOR_GPUS': '0,1', 'SPARK_COUNT': '0'}
    assert cards.serving_locks([dict(entry=dict(gpus=[0, 1], sparks=[]))]) == ['gpu0', 'gpu1']
    # The 2-RTX + 6-Spark layout: pool Sparks plus rhea and moa.
    card['resolved_values'] = {'COORDINATOR_GPUS': '0,1', 'SPARK_COUNT': '6',
                               'SPARK_4_HOST': 'rhea', 'SPARK_5_HOST': 'moa'}
    assert cards.layout_locks([cards.card_layout(card)]) == ['sparks', 'gpu0', 'gpu1', 'rhea', 'moa']


def test_print_locks_never_builds_or_serves(entry, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        pytest.fail('--print-locks must not build, preflight or take a lock')
    monkeypatch.setattr(cards, 'build_arms', forbidden)
    monkeypatch.setattr(cards, 'resolve_launchers', forbidden)
    monkeypatch.setattr(cards.hwlock, 'hold', forbidden)
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'],
                        '--matrix', '--arm', 'base=b:s', '--state', str(tmp_path / 'state'), '--print-locks'])
    assert cards.main() == 0
    assert capsys.readouterr().out.strip() == 'sparks,gpu0'


def test_dry_run_prints_one_turn_after_builds(entry, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'],
                        '--interleave', '--repeats', '2', '--arm', 'base=b:s', '--arm', 'cand=c:s',
                        '--state', str(tmp_path / 'state'), '--dry-run'])
    assert cards.main() == 0
    output = capsys.readouterr().out
    assert output.count('single serving turn') == 1
    assert 'hwlock --locks sparks,gpu0 --wait 21600' in output
    assert output.count('setsid ') == 4
    assert not cards.hwlock.LOCK_DIR.exists()


def test_stop_during_serving_turn_wait_does_not_launch(entry, tmp_path, monkeypatch):
    import contextlib
    import signal
    @contextlib.contextmanager
    def cancelled(*args, **kwargs):
        cards.forward_stop(signal.SIGTERM)
        assert kwargs['cancelled']()
        raise cards.hwlock.Cancelled()
        yield
    monkeypatch.setattr(cards.hwlock, 'hold', cancelled)
    rc, launched = _run_main(monkeypatch, ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'],
                               '--matrix', '--arm', 'base=b:s', '--state', str(tmp_path / 'state')])
    assert rc == 143 and not launched


@pytest.mark.parametrize('sig', ['TERM', 'INT', 'HUP'])
def test_real_stopped_smoke_tears_down_before_parent_unlocks(entry, tmp_path, monkeypatch, sig):
    import signal
    signum = getattr(signal, 'SIG' + sig)
    job = make(entry, tmp_path)
    smoke = [sys.executable, '-c', 'import pathlib,signal,sys,time,os\n'
             f'd=pathlib.Path({str(tmp_path)!r})\n'
             'def stop(n,_):\n    time.sleep(0.05); (d/"torn-down").touch(); sys.exit(128+n)\n'
             'for n in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP): signal.signal(n,stop)\n'
             '(d/"ready").write_text(os.environ["CUTEAFD_HW_LOCKS_HELD"])\n'
             'while True: time.sleep(0.01)\n']
    with cards.serving_turn([job], dict(os.environ), 5):
        env = {**os.environ, 'CUTEAFD_HW_LOCKS_HELD': 'sparks,gpu0'}
        process = cards.detached(smoke, tmp_path / 'driver.log', tmp_path / 'exit', env)
        try:
            deadline = time.monotonic() + 10
            while not (tmp_path / 'ready').exists():
                assert time.monotonic() < deadline and process.poll() is None
                time.sleep(0.01)
            assert not cards.hwlock.is_free(['sparks', 'gpu0', 'gpu1'])
            cards.forward_stop(signum)
            assert cards.wait_detached(process, grace=5) == 128 + signum
            assert (tmp_path / 'torn-down').exists()
            assert not cards.hwlock.is_free(['sparks', 'gpu0', 'gpu1'])
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=5)
    assert cards.hwlock.is_free(['sparks', 'gpu0', 'gpu1'])


def test_failed_teardown_prevents_next_arm(entry, tmp_path, monkeypatch):
    finished = []
    original = cards.wait_detached
    def wait(process):
        code = original(process)
        finished.append('base')
        return code
    monkeypatch.setattr(cards, 'wait_detached', wait)
    real_main = cards.main
    def main():
        def absent(job):
            if finished:
                raise ValueError('refusing existing (possibly foreign) container: leftover')
        monkeypatch.setattr(cards, 'assert_absent', absent)
        return real_main()
    monkeypatch.setattr(cards, 'main', main)
    with pytest.raises(ValueError, match='leftover'):
        _run_main(monkeypatch, ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'],
                   '--interleave', '--repeats', '1', '--arm', 'base=b:s', '--arm', 'cand=c:s',
                   '--state', str(tmp_path / 'state')])
    assert finished == ['base']


@pytest.mark.parametrize('value', ['0', '-1', 'nan', 'inf'])
def test_serving_wait_must_be_positive_finite(monkeypatch, value):
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--wait', value])
    with pytest.raises(SystemExit) as error:
        cards.main()
    assert error.value.code == 2


def test_failed_build_never_takes_serving_turn(entry, tmp_path, monkeypatch):
    def build(*args, **kwargs):
        raise ValueError('build failed: base')
    def forbidden(*args, **kwargs):
        pytest.fail('a failed build must not queue for serving')
    monkeypatch.setattr(cards, 'build_arms', build)
    monkeypatch.setattr(cards.hwlock, 'hold', forbidden)
    with pytest.raises(ValueError, match='build failed'):
        _run_main(monkeypatch, ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'],
                   '--matrix', '--arm', 'base=b:s', '--build', 'base=HEAD', '--state', str(tmp_path / 'state')])


def test_serving_turn_takes_no_ticket_when_the_hold_covers_it(entry, tmp_path, monkeypatch):
    # An enclosing hold that covers the whole set needs no inner ticket, and the
    # child smokes inherit the canonical union.
    def forbidden(*args, **kwargs):
        pytest.fail('a covering hold needs no inner ticket')
    monkeypatch.setattr(cards.hwlock, 'hold', forbidden)
    env = {'CUTEAFD_HW_LOCKS_HELD': 'sparks.lock,gpu0.lock'}
    with cards.serving_turn([make(entry, tmp_path)], env, 5):
        assert env['CUTEAFD_HW_LOCKS_HELD'] == 'sparks,gpu0'


def test_nested_hold_must_cover_the_whole_serving_set(entry, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('a lock the outer hold does not cover must never be queued')
    monkeypatch.setattr(cards.hwlock, 'hold', forbidden)
    # #2364: the outer hwlock held sparks,gpu0 while the V4.1 card resolved both GPUs.
    job = make({**entry, 'gpus': [0, 1]}, tmp_path)
    with pytest.raises(ValueError, match=r'gpu1.*cannot be granted'):
        with cards.serving_turn([job], {'CUTEAFD_HW_LOCKS_HELD': 'sparks,gpu0'}, 5):
            pytest.fail('nothing may run')
    # A hold that covers none of them fails the same way.
    job = make(entry, tmp_path)
    with pytest.raises(ValueError, match=r'sparks,gpu0'):
        with cards.serving_turn([job], {'CUTEAFD_HW_LOCKS_HELD': 'rhea'}, 5):
            pytest.fail('nothing may run')


def test_resume_with_every_job_kept_never_queues(entry, tmp_path, monkeypatch):
    argv = ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'], '--matrix',
            '--arm', 'base=b:s', '--state', str(tmp_path / 'state')]
    assert _run_main(monkeypatch, argv)[0] == 0
    def forbidden(*args, **kwargs):
        pytest.fail('no pending jobs, so there must be no serving turn')
    monkeypatch.setattr(cards.hwlock, 'hold', forbidden)
    rc, launched = _run_main(monkeypatch, argv + ['--resume'])
    assert rc == 0 and not launched


def test_serving_turn_wait_is_bounded(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    locks = cards.hwlock.LOCK_DIR
    marker = tmp_path / 'holding'
    # Another job holds gpu0 via PeerSwarm SQLite lease.
    other = subprocess.Popen(
        cards.hwlock.exec_argv(
            ['gpu0'],
            [sys.executable, '-c', f'import pathlib,time; pathlib.Path({str(marker)!r}).touch(); time.sleep(30)'],
            wait=10,
            owner='test-other',
        ),
        env={**os.environ, 'PEERSWARM_STATE_DIR': str(locks), 'PEERSWARM_ROOT': os.environ.get('PEERSWARM_ROOT', str(ROOT))},
    )
    try:
        end = time.time() + 10
        while not marker.exists():
            assert time.time() < end, 'the other holder never started'
            time.sleep(0.02)
        with pytest.raises(TimeoutError, match='timed out'):
            with cards.serving_turn([job], {}, 1):
                pytest.fail('a conflicting turn cannot be granted')
    finally:
        other.terminate()
        other.wait(timeout=30)


def test_grouped_smoke_inherits_union_turn(entry, tmp_path, monkeypatch):
    entries = [dict(entry, name='one', family='glm5_flash', gpus=[0], sparks=['ostrich'],
                    set={'MODEL_ID': 'zai-org/GLM-5.3-Flash', 'SPARK_COUNT': '1', 'ADDR': '0.0.0.0:8500', 'EXPERT_PORT': '19600'}),
               dict(entry, name='two', family='glm5_flash', gpus=[1], sparks=['rhea', 'moa'],
                    set={'MODEL_ID': 'zai-org/GLM-5.3-Flash', 'SPARK_COUNT': '2', 'ADDR': '0.0.0.0:8501', 'EXPERT_PORT': '19601'})]
    state = tmp_path / 'state'
    seen = []
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(_kit(tmp_path, *entries)),
                        '--cards', 'one', 'two', '--matrix', '--parallel', '2', '--arm', 'base=b:s',
                        '--binary', sys.executable, '--state', str(state)])
    monkeypatch.setattr(cards, 'slot_check', _fake_slot(packages=['fp8/fp8-glmf']))
    monkeypatch.setattr(cards, 'assert_absent', lambda job: seen.append(('absent', job['card'])))
    monkeypatch.setattr(cards, 'binary_supports', lambda *args: None)
    def detached(cmd, log, exit_file, env):
        assert env['CUTEAFD_HW_LOCKS_HELD'] == 'sparks,gpu0,gpu1,rhea,moa'
        assert not cards.hwlock.is_free(['sparks', 'gpu0', 'gpu1', 'rhea', 'moa'])
        seen.append('launch')
        exit_file.write_text('0\n')
        return SimpleNamespace(wait=lambda timeout=None: 0, pid=0)
    monkeypatch.setattr(cards, 'detached', detached)
    monkeypatch.setattr(cards, 'summarize_job', lambda job, code: dict(card=job['card'], arm=job['arm'],
                          repeat=1, simulated=True, status='pass'))
    monkeypatch.setattr(cards, 'write_summary', lambda *args: None)
    assert cards.main() == 0
    assert seen == ['launch', ('absent', 'one'), ('absent', 'two')]


def test_null_exclusive_does_not_widen_v41_locks():
    # V4.1's exclusive default is a scheduling rule; the card resolved GPU1 only.
    assert cards.serving_locks([{'entry': dict(family='deepseek_v41', exclusive=None, gpus=[1])}]) == ['gpu1']
    assert cards.serving_locks([{'entry': dict(family='deepseek_v41', exclusive=True, gpus=[0],
                                              sparks=['ostrich', 'dodo', 'emu'])}]) == ['sparks', 'gpu0']


def test_cancelled_smoke_skips_remote_profile_collection(entry, tmp_path, monkeypatch):
    import signal
    real_main = cards.main
    def main():
        def forbidden(*args):
            pytest.fail('remote postprocessing must not extend stop teardown')
        monkeypatch.setattr(cards, 'summarize_job', forbidden)
        return real_main()
    monkeypatch.setattr(cards, 'main', main)
    def stopped(job):
        cards.forward_stop(signal.SIGTERM)
        return 143
    rc, launched = _run_main(monkeypatch, ['--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'],
                          '--interleave', '--repeats', '1', '--arm', 'base=b:s', '--arm', 'cand=c:s',
                          '--state', str(tmp_path / 'state')], rc_for=stopped)
    assert rc == 143 and launched == ['v41-min/base']


@pytest.mark.parametrize('utilization', [0.287833, 0.300341])
def test_771_zero_ecn_and_retransmits_never_rerun(tmp_path, utilization):
    phases = [dict(name='prefill/65536', timed=True, assessments=[
        'fabric health: coordinator mlx5_0/1: no ECN marking under load',
        'fabric health: coordinator mlx5_0/1: retransmits 0% of packets (warning above 0.5%)'],
        ports=[dict(host='coordinator', health=dict(verdict='warn', ecn_marked_packets=0,
            retransmit_pct=0.0, retransmit_judged=True, utilization=utilization))])]
    assert cards.fabric_assessment(phases) == []
    assert cards.fabric_rerun_reasons(phases) == []
    rows = [dict(card='glm-max', arm='candidate', repeat=1, simulated=False, status='pass', fabric=phases,
                 fabric_caveats=cards.fabric_assessment(phases))]
    cards.write_summary(tmp_path, rows, {'candidate': {}})
    assert json.loads((tmp_path / 'summary.json').read_text())['ab_verdict'] == 'eligible'
    assert 'Rerun' not in (tmp_path / 'summary.md').read_text()


def test_771_old_receiver_uses_exact_peer_not_whole_fabric():
    # #771 2026-10-26T08:37: recorded Step 8K ostrich counters.
    spark = dict(host='10.55.0.1:19843', device='rocep1s0f0', port=1, seconds=5.019005078,
        sent_bytes=5_806_438_220, received_bytes=5_908_870_656,
        engine_sent_bytes=5_745_843_392, engine_received_bytes=109_576_192,
        peers=[dict(peer='00000000000000000000ffff0a370016')])
    coordinator = dict(host='coordinator', peers=[dict(peer='00000000000000000000ffff0a370001',
        sent_bytes=6_018_321_408, received_bytes=5_920_040_192),
        dict(peer='00000000000000000000ffff0a370002', sent_bytes=6_018_321_408, received_bytes=5_920_040_192)])
    phase = dict(name='prefill/8192', timed=True, ports=[spark, coordinator],
        assessments=['foreign traffic: 10.55.0.1:19843 9.2 Gb/s received'])
    assert cards.fabric_rerun_reasons([phase]) == []
    assert cards.fabric_assessment([phase]) == []
    # A real foreign ingress still clears the same threshold, despite peers.
    spark['received_bytes'] += 6_000_000_000
    assert len(cards.fabric_rerun_reasons([phase])) == 1
    phase['timed'] = False
    assert cards.fabric_rerun_reasons([phase]) == []


def test_771_used_down_port_only_is_rerun():
    p = dict(state='1: DOWN', engine_received_bytes=1)
    assert cards.fabric_rerun_reasons([dict(timed=True, ports=[p])])
    p['engine_received_bytes'] = 0
    assert cards.fabric_rerun_reasons([dict(timed=True, ports=[p])]) == []


@pytest.mark.parametrize('error', [ValueError('fatal preflight refusal'), OSError('missing binary')])
def test_771_fatal_preflight_boundary_exits_nonzero(monkeypatch, capsys, error):
    def fail():
        raise error
    monkeypatch.setattr(cards, 'main', fail)
    assert cards.cli() == 2
    assert str(error) in capsys.readouterr().err


def test_771_missing_binary_cli_exit(tmp_path):
    # The real hidden preflight hook reads the job before taking any locks.
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/bench/wip-cards.py'),
        '--preflight-job', str(tmp_path / 'missing-job.json')], capture_output=True, text=True)
    assert result.returncode == 2
    assert 'missing-job.json' in result.stderr and 'wip-cards:' in result.stderr


def test_771_detached_leader_propagates_fatal_status(tmp_path):
    # Force setsid's fork path: without --wait the outer process reports 0.
    command = [sys.executable, '-c',
        'import subprocess,sys; sys.exit(subprocess.run(sys.argv[1:], start_new_session=True).returncode)',
        'setsid', '--wait', 'bash', '-c', 'exit 82']
    assert subprocess.run(command, timeout=10).returncode == 82
    process = cards.detached(['/missing/fabric-binary'], tmp_path / 'log', tmp_path / 'exit', dict(os.environ))
    assert cards.wait_detached(process, grace=5) == 127
    assert (tmp_path / 'exit').read_text().strip() == '127'


def test_771_missing_borrowed_binary_real_cli(entry, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT / 'scripts/bench/wip-cards.py'),
        '--task', 'fabric-missing-binary', '--state', str(tmp_path / 'state'),
        '--kit', str(_kit(tmp_path, entry)), '--cards', entry['name'], '--matrix',
        '--arm', 'candidate=fabric-owned:gate', '--arm-repo', f'candidate={ROOT}',
        '--binary', str(tmp_path / 'missing-cuteafd'), '--preflight-only'], capture_output=True, text=True, timeout=30)
    assert result.returncode == 2
    assert 'is neither a file nor on PATH' in result.stderr
    assert not (tmp_path / 'state/preflight.json').exists()


def test_771_cleanup_includes_recorded_seed_hosts(monkeypatch):
    calls = []
    monkeypatch.setattr(cards, 'run', lambda cmd: calls.append(cmd) or SimpleNamespace(stdout=''))
    cards.cleanup({'owned': dict(instance='fabric-owned', slot='gate',
        cleanup_hosts=['cassowary', 'future-seed'])}, 'fabric-verdict', False)
    hosts = [cmd[3] for cmd in calls if cmd[0] == 'ssh']
    assert hosts.count('cassowary') == 1
    assert 'future-seed' in hosts


def test_771_live_chip_uses_rate_and_actual_down_not_ecn_or_relative_link_speed():
    import shutil
    node = shutil.which('node')
    if not node:
        pytest.skip('node unavailable')
    source = ROOT / 'rust/crates/cuteafd-api/assets/cuteafd-ui.js'
    script = r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const context = {window: {}, document: {documentElement: {}}, getComputedStyle: () => ({getPropertyValue: () => ''})};
vm.createContext(context); vm.runInContext(fs.readFileSync(process.argv[1], 'utf8'), context);
const health = {verdict: 'warn', ecn_marked_packets: 0, retransmit_pct: 0, retransmit_judged: true, moved_gb: 5};
const p = {device: 'mlx5_0', port: 1, state: '4: ACTIVE', link_gbps: 100, health_since_start: health};
const host = {engine: [{device: 'mlx5_0', port: 1, sent_bytes: 1}], ports: [p, {...p, port: 2, link_gbps: 200}]};
let model = () => context.window.CuteUI.fabricModel({hosts: {coordinator: host}}, 0);
assert.equal(model().problems.length, 0); assert.equal(model().hosts[0].rows[0].verdict, 'ok');
p.state = null; assert.equal(model().problems.length, 0);
p.state = '1: DOWN'; assert.equal(model().problems[0].issue, 'down');
p.state = '4: ACTIVE'; health.retransmit_pct = 0.51; assert.equal(model().problems[0].issue, 'retransmits');
health.retransmit_judged = false; health.moved_gb = 1; assert.equal(model().problems.length, 0);
assert.equal(model().hosts[0].rows[0].verdict, 'idle');
"""
    subprocess.run([node, '-e', script, str(source)], check=True, capture_output=True, text=True)


def test_771_registered_storage_above_threshold_is_not_hidden_by_own_slack():
    port = dict(seconds=1, sent_bytes=10_600_000_000, received_bytes=0,
        engine_sent_bytes=10_000_000_000, engine_received_bytes=0,
        sparknest_sent_bytes=600_000_000, sparknest_received_bytes=0)
    reasons = cards.fabric_rerun_reasons([dict(timed=True, ports=[port])])
    assert len(reasons) == 1 and 'SparkNest traffic:' in reasons[0]


def test_existing_arm_adopts_its_containers_wip_mount_root(tmp_path, monkeypatch):
    # A build with a custom WIP_ROOT: the seal check finds it from the container's
    # /wip mount, so the smoke binary and WIP_ROOT must name that same root.
    root = tmp_path / 'custom-root'
    binary = root / 'slots/s/coordinator/workspace/.cuteafd-wip/cuteafd'
    binary.parent.mkdir(parents=True)
    binary.write_text('')
    calls = []

    def inspect(cmd, **kwargs):
        calls.append(cmd[-1])
        mounted = cmd[-1] == 'cuteafd-coordinator-wip-shared'
        return SimpleNamespace(returncode=0 if mounted else 1, stdout=str(root) + '\n' if mounted else '')

    monkeypatch.setattr(cards.subprocess, 'run', inspect)
    monkeypatch.setattr(cards.shutil, 'which', lambda name: None)
    arms = {'base': dict(instance='a', slot='s', wip_instance='shared'),
            'built': dict(instance='b', slot='s', root='/built/root'),
            'release': dict(instance='r', slot=None, release='v3.0.1'),
            'gone': dict(instance='g', slot='s')}
    cards.adopt_roots(arms)
    assert arms['base']['root'] == str(root)
    assert cards.resolve_binary(None, arms['base']) == str(binary)
    assert arms['built']['root'] == '/built/root'
    assert 'root' not in arms['release'] and 'root' not in arms['gone']
    assert calls == ['cuteafd-coordinator-wip-shared', 'cuteafd-coordinator-wip-g']


def test_arm_env_takes_only_private_diagnostics():
    arms = {'off': {}, 'on': {}}
    assert cards.arm_env_from(['on:CUTEAFD_DIAG_K6_BF16_PARTIALS=1'], arms) == {'on': {'CUTEAFD_DIAG_K6_BF16_PARTIALS': '1'}}
    for bad in ['on:RUST_LOG=debug', 'on:CUTEAFD_PREFILL_PACKING=exact', 'gone:CUTEAFD_DIAG_X=1', 'on:CUTEAFD_DIAG_X=a\nb']:
        with pytest.raises(ValueError):
            cards.arm_env_from([bad], arms)


def test_arm_env_reaches_only_its_own_job():
    text = (ROOT / 'scripts/bench/wip-cards.py').read_text()
    launch = text[text.index("job_env = dict(env)"):text.index("process = detached(smoke_command(")]
    # Inherited private diagnostics never leak into an arm that did not ask for them.
    assert "if k.startswith('CUTEAFD_DIAG_')" in launch and "del job_env[key]" in launch
    assert "job_env.update(job.get('arm_env', {}))" in launch


def test_cold_window_drops_page_cache_when_the_timed_sweep_opens(entry, tmp_path, monkeypatch):
    monkeypatch.setattr(cards.shutil, 'which', lambda name: f'/opt/bin/{name}')
    with pytest.raises(ValueError, match='--cold-window drops the page cache'):
        cards.generate(entry, 'a', dict(instance='p', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1,
                       cold_hosts=['raptor'])
    job = cards.generate({**entry, 'levels': [1]}, 'a', dict(instance='p', slot='s'), tmp_path,
                         tmp_path / 'key', {}, set(), None, 1, cold_hosts=['raptor'])
    assert job['entry']['window']['open']['argv'] == ['/opt/bin/nest', 'drop-caches', '--host', 'raptor']
    # Prefill points purge per point (before warm-up and timed request), not via the window.
    job = cards.generate({**entry, 'prefill_lengths': [8192, 65536], 'levels': [1]}, 'e', dict(instance='t', slot='s'),
                         tmp_path, tmp_path / 'key', {}, set(), None, 1, cold_hosts=['raptor'])
    assert job['entry']['prefill_purge']['argv'] == ['/opt/bin/nest', 'drop-caches', '--host', 'raptor']
    assert 'window' not in job['entry']
    # With PROFILE=nsys the purge runs first, then the nsys sessions start.
    job = cards.generate({**entry, 'prefill_lengths': [8192]}, 'b', dict(instance='q', slot='s'), tmp_path,
                         tmp_path / 'key', {'PROFILE': 'nsys'}, set(), None, 1, cold_hosts=['raptor'])
    script = job['entry']['window']['open']['argv'][2]
    assert script.index('/opt/bin/nest drop-caches --host raptor') < script.index('start --session=')
    with pytest.raises(ValueError, match='both use the measurement window'):
        cards.generate({**entry, 'levels': [1]}, 'c', dict(instance='r', slot='s'), tmp_path, tmp_path / 'key',
                       {}, set(), None, 1, exact_state=['/x', 'g'], cold_hosts=['raptor'])
    monkeypatch.setattr(cards.shutil, 'which', lambda name: None)
    with pytest.raises(ValueError, match='needs the SparkNest `nest` CLI'):
        cards.generate({**entry, 'prefill_lengths': [8192]}, 'd', dict(instance='s', slot='s'), tmp_path,
                       tmp_path / 'key', {}, set(), None, 1, cold_hosts=['raptor'])


def test_omitted_expert_port_uses_launcher_default_in_preflight_and_assert_absent(entry, tmp_path, monkeypatch):
    omitted = {**entry, 'set': {k: v for k, v in entry['set'].items() if k != 'EXPERT_PORT'}}
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[omitted])))
    state = tmp_path / 'state'
    monkeypatch.setattr(cards, 'slot_check', _fake_slot())
    monkeypatch.setattr(cards, 'binary_supports', lambda *a, **k: None)
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', omitted['name'], '--matrix',
        '--arm', 'base=b:s', '--state', str(state), '--binary', sys.executable,
        '--preflight-only',
    ])
    assert cards.main() == 0
    assert json.loads((state / 'preflight.json').read_text())['status'] == 'pass'
    plan = json.loads((state / 'plan.json').read_text())
    job = plan['jobs'][0]
    assert 'EXPERT_PORT' not in job['entry']['set']
    assert cards.LAUNCHER_DEFAULTS == {'EXPERT_PORT': '19441', 'ADDR': '0.0.0.0:8000'}
    assert cards.container_targets(job) == [
        ('raptor', 'cuteafd-coordinator-' + job['entry']['set']['INSTANCE']),
        *((host, f'cuteafd-spark-expert-{host}-19441') for host in omitted['sparks']),
    ]
    seen = []
    monkeypatch.setattr(cards, 'listening_ports', REAL_LISTENING_PORTS)
    monkeypatch.setattr(cards, 'run', lambda cmd: seen.append(cmd) or SimpleNamespace(stdout=''))
    cards.preflight_at_grant(job, {'instance': 'b', 'slot': 's'})
    # One container listing per host, then one listen-port check on raptor.
    assert len(seen) == 1 + len(omitted['sparks']) + 1 and seen[-1] == ['ss', '-Hltn']
    monkeypatch.setattr(cards, 'run', lambda cmd: SimpleNamespace(stdout='cuteafd-spark-expert-ostrich-19441\n'))
    with pytest.raises(ValueError, match='cuteafd-spark-expert-ostrich-19441'):
        cards.assert_absent(job)


@pytest.mark.parametrize('extra_argv,expected', [
    (['--set', 'v41-min:EXPERT_PORT=99999'], 'EXPERT_PORT must be in 1..65535'),
    (['--arm-set', 'base:EXPERT_PORT=0'], 'EXPERT_PORT must be in 1..65535'),
    (['--set', 'v41-min:EXPERT_PORT=not-a-port'], 'EXPERT_PORT must be in 1..65535'),
])
def test_invalid_container_keys_fail_at_preflight_before_hardware_grant(entry, tmp_path, monkeypatch, extra_argv, expected):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    monkeypatch.setattr(cards, 'slot_check', _fake_slot())
    monkeypatch.setattr(cards, 'binary_supports', lambda *a, **k: None)
    granted = []
    monkeypatch.setattr(cards, 'serving_turn', lambda *a, **k: granted.append(True))
    monkeypatch.setattr(sys, 'argv', [
        'wip-cards', '--kit', str(kit), '--cards', entry['name'], '--matrix',
        '--arm', 'base=b:s', '--state', str(state), '--binary', sys.executable,
        *extra_argv,
    ])
    with pytest.raises(ValueError, match=expected):
        cards.main()
    assert not granted
    preflight = json.loads((state / 'preflight.json').read_text())
    assert preflight['status'] == 'failed'
    assert any(expected in problem for problem in preflight['problems'])
    job = make(entry, tmp_path / 'direct')
    job['entry']['set'].pop('INSTANCE')
    with pytest.raises(ValueError, match='INSTANCE must be'):
        cards.preflight_job(job, {'instance': 'test-base', 'slot': 's'})


def test_panels_allowlist_derives_from_bench_cli_and_matches_fixture(entry, tmp_path):
    fixture = json.loads((ROOT / 'scripts/bench/fixtures/bench-panels-v1.json').read_text())
    assert 'shared_prefix' in fixture
    assert cards.bench_panels() == frozenset(fixture)
    assert cards.requested_panels('panels:shared_prefix') == ['shared_prefix']
    assert cards.requested_panels('panels:shared_prefix,baseline') == ['shared_prefix', 'baseline']
    job = cards.generate({**entry, 'profile': 'panels:shared_prefix'}, 'a', dict(instance='p', slot='s'),
                         tmp_path, tmp_path / 'key', {}, set(), None, 1)
    assert job['entry']['profile'] == 'panels:shared_prefix'
    with pytest.raises(ValueError, match='unknown requested panel: not_a_panel'):
        cards.requested_panels('panels:not_a_panel')
    cards.bench_panels.cache_clear()
    with pytest.raises(ValueError, match='bench panels --json failed'):
        cards.bench_panels(str(tmp_path / 'missing-cuteafd'))
    bad_bin = tmp_path / 'bad-cuteafd'
    bad_bin.write_text('#!/bin/sh\necho "not-json"\n')
    bad_bin.chmod(0o755)
    cards.bench_panels.cache_clear()
    with pytest.raises(ValueError, match='bench panels --json returned invalid JSON'):
        cards.bench_panels(str(bad_bin))


def test_observer_slow_cleanup_exits_within_hook_wait_and_preserves_failures(entry, tmp_path, monkeypatch):
    job = cards.generate(entry, 'candidate', dict(instance='obs-test', slot='s'),
                         tmp_path, tmp_path / 'key', {}, {'memory', 'console'}, None, 1)
    assert job['entry']['observer']['finish_timeout_s'] == cards.OBSERVER_FINISH_TIMEOUT_S == 5
    assert cards.observer_teardown_budget(job) == pytest.approx(3.5)
    hook_wait_s = 0.5
    job['entry']['observer']['finish_timeout_s'] = hook_wait_s
    job['entry']['sparks'] = []  # This test isolates coordinator sampler teardown.
    budget_s = cards.observer_teardown_budget(job)
    assert 0.1 <= budget_s < hook_wait_s
    stop = tmp_path / 'observer.stop'
    monkeypatch.setenv('CUTEAFD_SMOKE_STOP', str(stop))
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost:8500')
    killed = []

    class SlowSampler:
        def __init__(self, stdout):
            self.stdout = stdout
            self.stderr = SimpleNamespace(read=lambda: 'sampler boom')

        def poll(self):
            return None

        def wait(self, timeout=None):
            time.sleep(min(timeout or 10.0, 10.0))
            raise subprocess.TimeoutExpired(['docker', 'run'], timeout or 10.0)

        def kill(self):
            killed.append(True)

    def fake_popen(cmd, **kwargs):
        kwargs['stdout'].write('{"time":1.0,"devices":[{"gpu":0,"raw_bytes":2,"sampler_bytes":1,"corrected_bytes":1}]}\n')
        kwargs['stdout'].flush()
        return SlowSampler(kwargs['stdout'])

    def slow_run(cmd, **kwargs):
        timeout = kwargs.get('timeout', 120)
        time.sleep(min(timeout, 10.0))
        raise subprocess.TimeoutExpired(cmd, timeout)

    def slow_console_frames(url, stop_path, output):
        while not stop_path.exists():
            time.sleep(0.01)
        time.sleep(2.0)

    def http(url, path, **kwargs):
        if path == '/v1/stats':
            stop.touch()
            return {'dspark_policy': {}}
        return {'type': 'snapshot'}

    monkeypatch.setattr(cards.subprocess, 'Popen', fake_popen)
    monkeypatch.setattr(cards, 'run', slow_run)
    monkeypatch.setattr(cards, 'console_frames', slow_console_frames)
    monkeypatch.setattr(cards, 'http', http)
    started = time.monotonic()
    cards.observe(job)
    elapsed = time.monotonic() - started
    assert elapsed < hook_wait_s
    assert killed == [True]
    teardown = json.loads((Path(job['state']) / 'observer-teardown.json').read_text())
    assert teardown['finish_timeout_s'] == hook_wait_s
    assert teardown['budget_s'] == pytest.approx(budget_s, abs=0.01)
    assert [p['phase'] for p in teardown['phases']] == ['sampler_cleanup', 'sampler_wait', 'reader_join']
    assert [p['status'] for p in teardown['phases']] == ['timeout', 'timeout', 'timeout']

    # Required observer failures (e.g. empty memory samples) still raise after bounded teardown.
    stop.unlink()
    monkeypatch.setattr(cards.subprocess, 'Popen', lambda cmd, **kw: SlowSampler(kw['stdout']))
    with pytest.raises(ValueError, match='memory probe produced no samples'):
        cards.observe(job)


def test_trace_rejects_nonempty_off_only_cycles(entry, tmp_path):
    job = cards.generate(entry, 'a', dict(instance='t', slot='s'), tmp_path, tmp_path / 'key', {}, set(), None, 1, trace=True)
    job['entry'].update(profile='panels:', baseline=False)
    trace = Path(job['state']) / 'speculation-trace.jsonl'
    trace.write_text(('{}\n'.format(json.dumps({'cycle_ms': 10, 'depths': [0]}))) * 10)
    row = cards.summarize_job(job, 0)
    assert row['failure_kind'] == 'measurement'
    assert 'zero proposed tokens' in row['error']
    trace.write_text(('{}\n'.format(json.dumps({'cycle_ms': 10, 'depths': [3]}))) * 10)
    assert cards.summarize_job(job, 0)['status'] == 'pass'
    logs = Path(job['state']) / 'smoke' / 'logs'
    logs.mkdir(parents=True)
    (logs / 'test.coordinator.log').write_text('DRAFT_LENGTH=5 ignored: no speculator\n')
    assert 'no speculator' in cards.summarize_job(job, 0)['error']


@pytest.mark.parametrize('speculator', ['dspark', 'dfly2'])
def test_planned_speculator_identity_is_stable_and_explicit(entry, tmp_path, speculator):
    job = make(entry, tmp_path)
    cards.planned_speculator(job, {'speculator': speculator})
    assert job['planned_speculator'] == speculator
    with pytest.raises(ValueError, match='changed since enqueue'):
        cards.planned_speculator(job, {'speculator': 'off'})
    job.pop('planned_speculator')
    job['entry']['set']['SPECULATOR'] = 'off'
    cards.planned_speculator(job, {'speculator': 'off'})
    with pytest.raises(ValueError, match='differs from requested'):
        cards.planned_speculator(job, {'speculator': speculator})
    job.pop('planned_speculator')
    job['entry']['set'].update(SPECULATOR='auto', DRAFT_LENGTH='5')
    with pytest.raises(ValueError, match='no speculator'):
        cards.planned_speculator(job, {'speculator': 'off'})


@pytest.mark.parametrize('mode, settings', [
    ('dfly2', [{'name': 'speculator', 'value': 'dfly2', 'source': 'resolved'}]),
    ('off', [{'name': 'mtp', 'value': '0'}, {'name': 'dspark', 'value': 'false'}]),
    ('mtp', [{'name': 'mtp', 'value': '3'}]),
    ('dspark', [{'name': 'dspark', 'value': 'true'}]),
    ('dspark', [{'name': 'draft', 'value': '/models/redhat-dspark'}]),
    ('dflash2', [{'name': 'draft', 'value': '/models/dflash2'}]),
])
def test_precheck_attests_the_served_speculator(entry, tmp_path, monkeypatch, mode, settings):
    job = make(entry, tmp_path)
    job['planned_speculator'] = mode
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost')
    monkeypatch.setattr(cards, 'http', lambda url, path, **kw: {'settings': settings})
    cards.precheck(job)
    assert json.loads((Path(job['state']) / 'precheck.json').read_text())['speculator'] == mode
    job['planned_speculator'] = 'dfly2' if mode != 'dfly2' else 'off'
    with pytest.raises(ValueError, match='differs from served'):
        cards.precheck(job)
    assert json.loads((Path(job['state']) / 'precheck.json').read_text())['status'] == 'failed'


def test_report_fails_silent_drafter_off_even_if_strict_panel_skips(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:spec_lossless_set'}, tmp_path)
    job['planned_speculator'] = 'dfly2'
    report_dir = Path(job['state']) / 'reports' / 'one'
    report_dir.mkdir(parents=True)
    report = {'server': {'configuration': {'settings': [{'name': 'speculator', 'value': 'off', 'source': 'resolved'}]}},
              'panels': [{'id': 'spec_lossless_set', 'status': 'unsupported'}]}
    (report_dir / 'report.json').write_text(json.dumps(report))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed'
    assert 'planned speculator dfly2 differs from served off' in row['error']


@pytest.mark.parametrize('profile,expected', [('', 'off'), ('draft-timing', 'on (perturbing)'),
    ('transport-timing', 'on (perturbing)'), ('census', 'off')])
def test_layer_timing_reported_in_result_and_summary(entry, tmp_path, profile, expected):
    job = cards.generate(entry, 'a', dict(instance='a', slot='s'), tmp_path, tmp_path / 'key',
                         {'PROFILE': profile}, set(), None, 1)
    job['entry'].update(profile='panels:', baseline=False)
    row = cards.summarize_job(job, 0)
    assert row['instrumentation']['per_layer_timing'] == expected
    cards.write_summary(tmp_path, [row], {'a': {}})
    assert f'| {expected} |' in (tmp_path / 'summary.md').read_text()
    assert json.loads((tmp_path / 'summary.json').read_text())['rows'][0]['instrumentation']['per_layer_timing'] == expected


def test_deployment_preflight_uses_the_same_launcher_admission(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    arm = dict(instance="test-base", slot="s", repo=str(ROOT))
    # Bypass only the autouse sandbox stub for this bounded command-contract test.
    original = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(original)
    calls = []
    def launch(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return SimpleNamespace(stdout='launcher summary\n{"spark_roles": [], "speculator": "dspark"}\n')
    monkeypatch.setattr(original, "run", launch)
    assert original.preflight_deployment(job, arm) == {"spark_roles": [], "speculator": "dspark"}
    cmd, kwargs = calls[0]
    assert cmd[:3] == [str(ROOT / "run.sh"), "--config", job["entry"]["config"]]
    assert "--dry-run" in cmd and "--total-capacity" in cmd
    assert "--restart" not in cmd and kwargs["timeout"] == 300
    assert "--wip" in cmd and "SPARK_COUNT=3" in cmd
    def refused(cmd, **kwargs):
        raise subprocess.CalledProcessError(2, cmd, stderr="planner: does not fit")
    monkeypatch.setattr(original, "run", refused)
    with pytest.raises(ValueError, match="planner: does not fit"):
        original.preflight_deployment(job, arm)


@pytest.mark.parametrize("media_rank", [None, 2])
def test_deployment_preflight_checks_only_assigned_spark_roles(entry, tmp_path, monkeypatch, media_rank):
    job = make(entry, tmp_path)
    job['needs'] = dict(coordinator=[], spark=['experts-not-needed'], audio=False, tp_role='tp3')
    roles = [] if media_rank is None else [dict(rank=media_rank, experts=False, encoder={}, audio_encoder=None)]
    monkeypatch.setattr(cards, 'preflight_deployment', lambda *args: dict(spark_roles=roles))
    checked = []
    def seal(arm, host):
        checked.append(host)
        return json.dumps(dict(slot='s', seal_sha256='seal', artifact_manifest_sha256='art', contents=dict(packages=[], tp_roles=[])))
    monkeypatch.setattr(cards, 'slot_check', seal)
    cards.preflight_job(job, dict(instance='test-base', slot='s'))
    assert checked == ['raptor'] + ([] if media_rank is None else [job['entry']['sparks'][media_rank]])
    seen = []
    monkeypatch.setattr(cards, 'run', lambda cmd: seen.append(cmd) or SimpleNamespace(stdout=''))
    cards.assert_absent(job)
    assert len(seen) == len(checked)
    assert all(host in str(seen) for host in checked if host != 'raptor')


@pytest.mark.parametrize('tp', [5, 6])
def test_ml4_preflight_requires_exact_rank_packages(entry, tmp_path, monkeypatch, tp):
    card = {**entry, 'name': 'ml4-card', 'family': 'mistral_large4',
            'sparks': list(cards.HOSTS[:tp]), 'set': {'SPARK_COUNT': str(tp)}}
    job = make(card, tmp_path)
    package = 'exl3/exl3-ml4-k45'
    job['needs'] = dict(coordinator=[package], spark=[package], audio=False)
    monkeypatch.setattr(cards, 'preflight_deployment', lambda job, arm: {
        'spark_roles': [dict(rank=i, experts=True) for i in range(tp)], 'artifact_requirements': {}})
    layouts = cards.exl3_spark_layouts('ml4:exl3-k45', tp)
    variants = [f'{package}/{layout}' for layout in layouts]
    def slot(arm, host):
        return json.dumps(dict(slot='s', seal_sha256='f07142-seal', artifact_manifest_sha256='art',
            contents=dict(packages=[package], spark_variants=variants, audio=False)))
    monkeypatch.setattr(cards, 'slot_check', slot)
    cards.preflight_job(job, dict(instance='test', slot='s'))
    # A registered package and balanced aliases do not prove the compact export.
    variants.remove(f'{package}/{layouts[-1]}')
    variants.append(f'{package}/tp{tp}-rank{tp-1}/m1' if tp == 5 else f'{package}/tp5-rank0/m1')
    with pytest.raises(ValueError) as error:
        cards.preflight_job(job, dict(instance='test', slot='s'))
    message = str(error.value)
    assert all(text in message for text in ('ml4-card', 'mistral_large4', layouts[-1], 'f07142-seal'))


def test_ml4_min_max_scope_union_includes_both_counts():
    selected = cards.load_cards(ROOT / 'scripts/bench/kits/gate', ['ml4-exl3-min', 'ml4-exl3-max'])
    scope = cards.build_scopes(selected)
    assert set(scope['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'].split(';')) == {'ml4=5', 'ml4=6'}
    assert cards.exl3_spark_layouts('ml4:exl3-k45', 5) == [f'tp5-compact-rank{rank}/m1' for rank in range(5)]
    assert cards.exl3_spark_layouts('ml4:exl3-k45', 6) == [f'tp6-rank{rank}/m1' for rank in range(6)]


def test_scope_and_package_needs_share_global_arm_settings(entry, tmp_path):
    entry.update(family='mistral_large4')
    Path(entry['config']).write_text('MODEL_ID=wrldsuksgo2mars/Mistral-Large-4-EXL3-K4\nSPARK_COUNT=4\nSPARK_TP=4\n')
    variant = cards.resolved_card(entry, {'SPARK_COUNT': '5'}, {'SPARK_TP'})
    assert variant['resolved_values']['SPARK_COUNT'] == '5'
    assert 'SPARK_TP' not in variant['resolved_values']
    assert cards.build_scopes([variant])['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'ml4=5'
    assert cards.slot_needs(variant)['spark'] == ['exl3/exl3-ml4-k45']
    assert 'SPARK_TP' not in make(variant, tmp_path)['entry']['set']


def test_shared_launcher_package_verifier_requires_every_rank(tmp_path):
    spec = importlib.util.spec_from_file_location('spark_preflight', ROOT / 'scripts/launch/preflight-spark-packages.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    package = 'exl3/exl3-ml4-k45'
    layouts = cards.exl3_spark_layouts('ml4:exl3-k45', 5)
    for layout in layouts[:-1]:
        directory = tmp_path / package / layout
        directory.mkdir(parents=True)
        (directory / 'libcuteafd_exl3.so').touch()
    with pytest.raises(ValueError, match='tp5-compact-rank4/m1'):
        verifier.verify(tmp_path, {package: layouts}, 'ml4 seal fixture')
    directory = tmp_path / package / layouts[-1]
    directory.mkdir(parents=True)
    (directory / 'libcuteafd_exl3.so').touch()
    verifier.verify(tmp_path, {package: layouts}, 'ml4 seal fixture')


def test_pmul_spark_preflight_matches_exact_worker_companion_and_native_library(tmp_path):
    import hashlib
    spec = importlib.util.spec_from_file_location('spark_preflight', ROOT / 'scripts/launch/preflight-spark-packages.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    manifest = tmp_path / 'PROGRAMS.json'
    manifest.write_bytes(b'{"role":"spark"}')
    expected = hashlib.sha256(manifest.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match='missing native Spark library'):
        verifier.verify_pmul(tmp_path, manifest, expected, 'worker')
    (tmp_path / 'libcuteafd_native.so').touch()
    verifier.verify_pmul(tmp_path, manifest, expected, 'worker')
    manifest.write_bytes(b'{"role":"coordinator"}')
    with pytest.raises(ValueError, match='differs from the validated SM121 companion'):
        verifier.verify_pmul(tmp_path, manifest, expected, 'worker')


def test_spark_package_preflight_resolves_the_slot_on_the_sparks_own_home(tmp_path, monkeypatch, capsys):
    """The launcher passes a ~-relative WIP slot root; the Spark expands it against its own HOME,
    which need not be the coordinator's."""
    spec = importlib.util.spec_from_file_location('spark_preflight', ROOT / 'scripts/launch/preflight-spark-packages.py')
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    package, layout = 'exl3/exl3-glmf-k34', 'tp4-rank0/m1'
    rel = f'{cards.cuteafd_paths.REMOTE_CACHE_ROOT}/builds/wip-inst/slots/s/spark-expert/workspace/.cuteafd-wip'
    directory = tmp_path / rel / package / layout
    directory.mkdir(parents=True)
    (directory / 'libcuteafd_exl3.so').touch()
    monkeypatch.setenv('HOME', str(tmp_path))
    argv = ['preflight', json.dumps({package: [layout]}), 'glmf fixture', '~/' + rel]
    monkeypatch.setattr(sys, 'argv', argv)
    assert verifier.main() == 0
    monkeypatch.setenv('HOME', str(tmp_path / 'elsewhere'))
    assert verifier.main() == 2
    assert 'missing Spark package exl3/exl3-glmf-k34/tp4-rank0/m1' in capsys.readouterr().err
    launcher = (ROOT / 'scripts/launch/run-family.sh').read_text()
    # The launcher resolves the slot on the Spark itself: its container's /wip mount,
    # else the root under its own cache root (test_remote_cache_root runs it).
    assert '"${root:-%s}/slots/%s/spark-expert/workspace/.cuteafd-wip"' in launcher
    assert LEGACY_BUILDS not in launcher


def test_seal_inventory_reads_libraries_not_registered_directories(tmp_path):
    root = tmp_path / 'wip'
    slot = _sealed_slot(root)
    artifacts = slot / 'workspace/.cuteafd-wip'
    good = artifacts / 'exl3/exl3-ml4-k45/tp5-compact-rank0/m1'
    good.mkdir(parents=True)
    (good / 'libcuteafd_exl3.so').touch()
    (artifacts / 'exl3/exl3-ml4-k45/tp5-compact-rank1/m1').mkdir(parents=True)
    meta = json.loads(cards.slot_check(dict(instance='inst', slot='s', root=str(root)), 'raptor'))
    assert meta['contents']['spark_variants'] == ['exl3/exl3-ml4-k45/tp5-compact-rank0/m1']


def test_global_count_override_builds_and_launches_same_topology(entry, tmp_path, monkeypatch):
    entry['family'] = 'mistral_large4'
    Path(entry['config']).write_text('MODEL_ID=wrldsuksgo2mars/Mistral-Large-4-EXL3-K4\nBENCH_SIMULATED=on\n')
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    seen = []
    monkeypatch.setattr(cards, 'build_arms', lambda builds, arms, selected, *args: seen.extend(selected))
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', entry['name'],
        '--matrix', '--arm', 'c=test:s', '--arm-set', 'c:SPARK_COUNT=5', '--state', str(state), '--dry-run'])
    assert cards.main() == 0
    job = json.loads((state / 'plan.json').read_text())['jobs'][0]
    assert job['entry']['set']['SPARK_COUNT'] == '5'
    assert len(job['entry']['sparks']) == 5
    assert cards.build_scopes(seen)['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'ml4=5'


def test_release_preflight_verifies_exact_packages_without_gpu(entry, tmp_path, monkeypatch):
    job = make(entry, tmp_path)
    package = 'exl3/exl3-ml4-k45'
    monkeypatch.setattr(cards, 'preflight_deployment', lambda *args: {
        'spark_roles': [dict(rank=0, experts=True)],
        'artifact_requirements': {'spark_packages': {package: ['tp5-compact-rank4/m1']}}})
    monkeypatch.setattr(cards, 'slot_check', lambda *args: json.dumps(dict(image='image:tag', image_id='digest', repo_digests=[])))
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        assert '--gpus' not in str(command)
        assert 'tp5-compact-rank4/m1' in str(command)
        assert 'def verify(' in kwargs['input']
        raise subprocess.CalledProcessError(2, command, stderr='missing Spark package tp5-compact-rank4/m1')
    monkeypatch.setattr(cards, 'run', run)
    with pytest.raises(ValueError, match='missing Spark package tp5-compact-rank4/m1'):
        cards.preflight_job(job, dict(release='v4.1.2'))
    assert len(commands) == 1


@pytest.mark.parametrize('attested,refused', [([], True), (['tp3', 'tp6'], True), (['tp7'], False)])
def test_unequal_v41_world_needs_its_own_attested_role(attested, refused):
    """A V4.1 TP7 card (adjacent-width packages) is refused before enqueue unless
    every rank's slot attests tp7 itself; another world's role never stands in."""
    card = dict(name='v', family='deepseek_v41', config='', set={'SPARK_COUNT': '7'}, sparks=[])
    assert cards.v41_tp_role(card, {'SPARK_COUNT': '7'})['tp_role'] == 'tp7'
    problems = cards.tp_role_problems('kiwi', 's', 'tp7', False,
        dict(tp_roles=dict(roles=attested, verified=True, nvfp4=[], error=None)))
    assert bool(problems) == refused, problems
    if refused:
        assert 'not tp7' in problems[0] and 'CUTEAFD_WIP_SPARK_TP_ROLES=tp7' in problems[0]
    # A slot with no role manifest at all is refused too (the #1105 shape).
    missing = cards.tp_role_problems('kiwi', 's', 'tp7', False, dict(tp_roles=None))
    assert missing and 'has no V41_EXPERT_TP_AOT.json' in missing[0]


@pytest.mark.parametrize('phase,gauges,active,expected', [
    ('starting', {}, None, 'loading'),
    ('ready', {'prefilling_n': 1, 'active': 1}, None, 'prefill'),
    ('ready', {'active': 2}, None, 'decode'),
    ('ready', {}, {'panel': 'baseline'}, 'panel:baseline'),
    ('ready', {}, None, 'ready-idle'),
])
def test_spark_memory_phase(monkeypatch, phase, gauges, active, expected):
    def http(url, path, **kwargs):
        assert kwargs['timeout'] == .5
        return ({'starting': phase == 'starting', 'g': gauges} if path.endswith('snapshot')
                else {'active': active})
    monkeypatch.setattr(cards, 'http', http)
    diagnostics = []
    assert cards.spark_memory_phase('http://localhost', diagnostics) == expected
    assert diagnostics
    assert all(row['status'] == 'ok' and row['exception_type'] is None for row in diagnostics)
    assert all(row['timeout_s'] == .5 and row['elapsed_s'] >= 0 for row in diagnostics)


@pytest.mark.parametrize('endpoint', ['/v1/console/snapshot', '/v1/bench/status'])
def test_spark_memory_phase_timeout_diagnostics(monkeypatch, endpoint):
    calls = []
    def http(url, path, **kwargs):
        calls.append(path)
        assert kwargs['timeout'] == .5
        if path == endpoint:
            raise TimeoutError('timed out')
        return {'g': {}}
    monkeypatch.setattr(cards, 'http', http)
    # Patch only wip-cards' view of the clock. Patching the shared time module
    # let pytest/xdist's own monotonic reads drain a finite tick list and kill
    # the worker (#2226). Each telemetry call reads the clock twice, 0.5 s apart.
    ticks = iter(10. + .5 * n for n in range(1000))
    monkeypatch.setattr(cards, 'time', SimpleNamespace(monotonic=lambda: next(ticks)))
    diagnostics = []
    assert cards.spark_memory_phase('http://localhost', diagnostics) == 'unavailable'
    assert calls[-1] == endpoint
    request = next(row for row in diagnostics if row.get('endpoint') == endpoint)
    assert request == dict(endpoint=endpoint, timeout_s=.5, elapsed_s=.5,
                           status='unavailable', exception_type='TimeoutError', error='timed out')
    assert diagnostics[-1]['source'] == 'phase-classification'


@pytest.mark.parametrize('endpoint', ['/v1/console/snapshot', '/v1/bench/status'])
@pytest.mark.parametrize('boundary', ['ready', 'post-sweep'])
@pytest.mark.parametrize('error', [TimeoutError('timed out'), IncompleteRead(b'{', 20)])
def test_spark_memory_boundary_preserves_ready_on_telemetry_failure(entry, tmp_path, monkeypatch, endpoint, boundary, error):
    job = cards.generate(entry, 'probe', dict(instance='boundary', slot='s'), tmp_path,
                         tmp_path / 'key', {}, {'memory'}, None, 1)
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost')
    def http(url, path, **kwargs):
        assert kwargs['timeout'] == 3.
        if path == endpoint:
            raise error
        return {'g': {}}
    monkeypatch.setattr(cards, 'http', http)
    sampled = []
    def run(command, **kwargs):
        rank = len(sampled)
        host = job['entry']['sparks'][rank]
        sampled.append(host)
        return SimpleNamespace(stdout=json.dumps(dict(rank=rank, host=host, mem={'MemAvailable': 2**30})))
    # A single worker makes the mocked sampling order deterministic.
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(cards.concurrent.futures, 'ThreadPoolExecutor', lambda **kwargs: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(cards, 'run', run)
    if boundary == 'ready':
        cards.precheck(job)
        assert json.loads((Path(job['state']) / 'precheck.json').read_text())['status'] == 'pass'
    else:
        cards.spark_memory_boundary(job, boundary)
    assert sampled == job['entry']['sparks']
    evidence = json.loads((Path(job['state']) / f'memory-phase-{boundary}.json').read_text())
    assert evidence['ready'] is True and evidence['boundary'] == boundary
    assert evidence['phase'] == 'unavailable'
    assert any(row.get('endpoint') == endpoint and row['exception_type'] == type(error).__name__
               for row in evidence['telemetry'])
    for rank in range(len(sampled)):
        row = json.loads((Path(job['state']) / f'memory-spark-rank{rank}-{boundary}.jsonl').read_text())
        assert all(row[key] == value for key, value in evidence.items())
        assert row['mem']['MemAvailable'] == 2**30


@pytest.mark.parametrize('failure', ['sampling', 'identity', 'guard'])
def test_spark_memory_boundary_real_failures_stay_hard(entry, tmp_path, monkeypatch, failure):
    entry['sparks'] = ['ostrich']
    job = cards.generate(entry, 'probe', dict(instance='boundary', slot='s'), tmp_path,
                         tmp_path / 'key', {}, {'memory'}, None, 1)
    job['memory_guard_bytes'] = 512 * 1024 * 1024
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost')
    def http(*args, **kwargs):
        raise TimeoutError('timed out')
    monkeypatch.setattr(cards, 'http', http)
    stopped = []
    monkeypatch.setattr(cards, 'stop_memory_worker', lambda job, host: stopped.append(host))
    def run(command, **kwargs):
        if failure == 'sampling':
            raise subprocess.TimeoutExpired(command, 8)
        return SimpleNamespace(stdout=json.dumps(dict(rank=0, host='foreign' if failure == 'identity' else 'ostrich',
                                                      mem={'MemAvailable': 1})))
    monkeypatch.setattr(cards, 'run', run)
    with pytest.raises((subprocess.TimeoutExpired, ValueError, RuntimeError)):
        cards.precheck(job)
    assert json.loads((Path(job['state']) / 'precheck.json').read_text())['status'] == 'failed'
    assert stopped == (['ostrich'] if failure == 'guard' else [])
    assert json.loads((Path(job['state']) / 'memory-phase-ready.json').read_text())['ready'] is True


def test_launch_and_preflight_refuse_unconfirmed_cleanup_marker(tmp_path):
    home = tmp_path / 'home'
    marker = home / '.cache/cuteafd/instances/failed/unconfirmed-containers.json'
    marker.parent.mkdir(parents=True)
    marker.write_text(json.dumps([dict(host='kiwi', container='cuteafd-spark-expert-kiwi-19441')]))
    # The marker is checked before configs, checkpoints or Docker are touched,
    # including the launcher's CPU-only dry-run used by card preflight.
    for args in ([], ['--dry-run', '--total-capacity']):
        result = subprocess.run(['bash', str(ROOT / 'scripts/launch/run-family.sh'), *args],
                                env={**os.environ, 'HOME': str(home), 'PATH': f'{fake_bin(tmp_path, "abc123")}:{os.environ["PATH"]}'},
                                capture_output=True, text=True, timeout=5)
        assert result.returncode != 0
        assert str(marker) in result.stderr and 'kiwi' in result.stderr
        assert 'unconfirmed container teardown' in result.stderr
        assert marker.exists()
    # A marker whose containers are now absent is stale: cleared, launch goes on
    # (and fails later for lack of a config, not on the marker).
    for ssh_body in (None, ''):
        marker.write_text(json.dumps([dict(host='kiwi', container='cuteafd-spark-expert-kiwi-19441')]))
        path = fake_bin(tmp_path / ('absent' if ssh_body is not None else 'broken'), '', ssh_fails=ssh_body is None)
        result = subprocess.run(['bash', str(ROOT / 'scripts/launch/run-family.sh'), '--dry-run', '--total-capacity'],
                                env={**os.environ, 'HOME': str(home), 'PATH': f'{path}:{os.environ["PATH"]}'},
                                capture_output=True, text=True, timeout=5)
        if ssh_body is None:  # failed verification keeps refusing
            assert marker.exists() and 'unconfirmed container teardown' in result.stderr
        else:
            assert not marker.exists() and 'cleared stale cleanup marker' in result.stderr
            assert 'unconfirmed container teardown' not in result.stderr


def fake_bin(root, listed, ssh_fails=False):
    bindir = Path(root) / 'fakebin'
    bindir.mkdir(parents=True, exist_ok=True)
    for name in ('ssh', 'docker'):
        (bindir / name).write_text('#!/bin/sh\nexit 255\n' if ssh_fails and name == 'ssh'
                                   else f'#!/bin/sh\necho "{listed}"\n')
        (bindir / name).chmod(0o755)
    return bindir


def test_spark_memory_stream_has_bytes_no_cuda_and_stops_on_eof():
    command = cards.spark_memory_command(2, 'emu', 5)
    assert command[:2] == ['ssh', '-T'] and 'ConnectTimeout=5' in command
    assert 'cuda' not in cards.SPARK_MEMORY_SAMPLER.lower()
    child = subprocess.Popen([sys.executable, '-I', '-u', '-c', cards.SPARK_MEMORY_SAMPLER,
                              '2', 'emu', '5'], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
    try:
        first = json.loads(child.stdout.readline())
        assert first['rank'] == 2 and first['host'] == 'emu'
        assert first['phase'] == 'loading'
        assert set(first['mem']) == {'MemAvailable', 'MemFree', 'Cached', 'SReclaimable',
            'AnonPages', 'PageTables', 'SecPageTables', 'Slab', 'VmallocUsed'}
        assert first['mem']['MemAvailable'] > 0
        assert all(value is None or value % 1024 == 0 for value in first['mem'].values())
        child.stdin.write('{"phase":')
        child.stdin.flush()
        child.stdout.readline()  # Partial control frames cannot abort the sampler.
        child.stdin.write('"decode"}\n')
        child.stdin.flush()
        for _ in range(10):
            if json.loads(child.stdout.readline())['phase'] == 'decode':
                break
        else:
            pytest.fail('phase update never reached sampler')
        child.stdin.close()
        assert child.wait(timeout=2) == 0, child.stderr.read()
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)


def test_spark_memory_report_rank_phase_minima(tmp_path):
    records = [dict(time=i, rank=0, host='ostrich', phase=phase,
                    mem={'MemAvailable': available, 'Cached': cached, 'SecPageTables': None})
               for i, (phase, available, cached) in enumerate([
                   ('loading', 3000, 100), ('decode', 2000, 50), ('decode', 2500, 200)])]
    (tmp_path / 'memory-spark-rank0.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
    rank = cards.spark_memory_report(tmp_path)['0']
    assert rank['samples'] == 3 and rank['min_mem_available_bytes'] == 2000
    assert rank['phases']['loading']['min_mem_available_bytes'] == 3000
    assert rank['phases']['decode'] == dict(samples=2, min_mem_available_bytes=2000,
                                          peak_bytes={'MemAvailable': 2500, 'Cached': 200})


def test_spark_memory_guard_only_triggers_below_threshold(tmp_path, monkeypatch):
    from io import StringIO
    stopped = []
    monkeypatch.setattr(cards, 'stop_memory_worker', lambda job, host: stopped.append(host))
    threshold = 512 * 1024 * 1024
    for margin, enabled, expected in [(threshold, threshold, False), (1, 0, False), (1, threshold, True)]:
        sample = dict(rank=0, host='ostrich', phase='decode', mem={'MemAvailable': margin})
        output, errors = StringIO(), []
        child = SimpleNamespace(stdout=StringIO(json.dumps(sample) + '\n'))
        cards.spark_memory_read(child, output, enabled, {}, 0, 'ostrich', errors)
        assert bool(errors) == expected
        assert bool(json.loads(output.getvalue()).get('guard')) == expected
    assert stopped == ['ostrich']


def test_spark_guard_checks_exact_owned_worker_mount(entry, tmp_path, monkeypatch):
    import shlex
    job = make(entry, tmp_path)
    commands = []
    monkeypatch.setattr(cards, 'run', lambda cmd, **kwargs: commands.append(cmd))
    cards.stop_memory_worker(job, 'ostrich')
    argv = shlex.split(commands[0][-1])
    program, name, layout = argv[-3:]
    assert name == 'cuteafd-spark-expert-ostrich-' + job['entry']['set']['EXPERT_PORT']
    assert layout.endswith('/serve-' + job['entry']['set']['INSTANCE'] + '/bin')
    real_run = subprocess.run
    for owned in (False, True):
        stopped = []
        info = dict(Id='immutable-card-id', Mounts=[dict(Destination='/opt/cuteafd/bin',
                    Source='/home/tj' + layout if owned else '/foreign/bin')])
        def fake_run(cmd, **kwargs):
            if cmd[1] == 'inspect':
                return SimpleNamespace(returncode=0, stdout=json.dumps([info]))
            stopped.append(cmd)
        monkeypatch.setattr(subprocess, 'run', fake_run)
        monkeypatch.setattr(sys, 'argv', ['guard', name, layout])
        if owned:
            exec(program, {})
            assert stopped == [['docker', 'stop', '-t', '1', 'immutable-card-id']]
        else:
            with pytest.raises(RuntimeError, match='refusing foreign card worker'):
                exec(program, {})
            assert not stopped
    monkeypatch.setattr(subprocess, 'run', real_run)


@pytest.mark.parametrize('hosts', [[], ['moa', 'dodo']])
def test_memory_observer_samples_selected_hosts_and_closes_streams(entry, tmp_path, monkeypatch, hosts):
    import shlex
    entry.update(sparks=hosts, set={'SPARK_COUNT': str(len(hosts))})
    job = cards.generate(entry, 'candidate', dict(instance='streams-test', slot='s'),
                         tmp_path, tmp_path / 'key', {}, {'memory'}, None, 1)
    stop = tmp_path / 'observer.stop'
    monkeypatch.setenv('CUTEAFD_SMOKE_STOP', str(stop))
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost:8500')
    real_popen = subprocess.Popen
    selected, children = [], []

    class Coordinator:
        returncode = None
        stderr = SimpleNamespace(read=lambda: '')
        def poll(self):
            return None
        def wait(self, timeout=None):
            self.returncode = 0
            return 0

    def popen(cmd, **kwargs):
        if cmd[0] == 'docker':
            kwargs['stdout'].write('{"devices":[{"gpu":0,"raw_bytes":3,"sampler_bytes":1,"corrected_bytes":2}]}\n')
            kwargs['stdout'].flush()
            if not hosts:
                stop.touch()
            return Coordinator()
        assert cmd[0] == 'ssh' and cmd[-2] in hosts
        args = shlex.split(cmd[-1])
        selected.append((int(args[-3]), cmd[-2]))
        child = real_popen([sys.executable, *args[1:]], **kwargs)
        children.append(child)
        return child

    def phase(url, diagnostics):
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if all((Path(job['state']) / f'memory-spark-rank{r}.jsonl').stat().st_size for r in range(len(hosts))):
                stop.touch()
                return 'ready-idle'
            time.sleep(.01)
        pytest.fail('selected Spark streams did not produce samples')

    monkeypatch.setattr(cards.subprocess, 'Popen', popen)
    monkeypatch.setattr(cards, 'run', lambda *args, **kwargs: None)
    monkeypatch.setattr(cards, 'spark_memory_phase', phase)
    cards.observe(job)
    assert selected == list(enumerate(hosts))
    assert all(child.returncode == 0 and child.stdin.closed for child in children)
    summary = cards.spark_memory_report(Path(job['state']))
    assert [summary[str(r)]['host'] for r in range(len(hosts))] == hosts
    assert all(rank['samples'] > 0 and rank['min_mem_available_bytes'] > 0 for rank in summary.values())
    assert cards.peaks(Path(job['state'])) == {'0': dict(raw_bytes=3, sampler_bytes=1, corrected_bytes=2)}


def test_spark_memory_minima_are_in_text_summary(tmp_path):
    row = dict(card='test', arm='probe', repeat=1, status='pass', simulated=False, spark_memory={
        '2': dict(host='moa', samples=10, min_mem_available_bytes=2**30,
                  phases={'decode': dict(samples=8, min_mem_available_bytes=2**30)})})
    cards.write_summary(tmp_path, [row], {'probe': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert 'Spark Host Memory' in text and 'moa' in text and 'decode' in text
    assert '1073741824' in text


@pytest.mark.parametrize('ending', ['lifetime', 'lost-heartbeat'])
def test_spark_memory_sampler_bounds_remote_lifetime(ending):
    lifetime = '.15' if ending == 'lifetime' else '30'
    source = cards.SPARK_MEMORY_SAMPLER
    if ending == 'lost-heartbeat':
        # Exercise the watchdog path without waiting five seconds in the suite.
        source = source.replace('began - heartbeat > 5', 'began - heartbeat > .15')
    child = subprocess.Popen([sys.executable, '-I', '-u', '-c', source, '0', 'ostrich', lifetime],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert child.wait(timeout=2) == 0, child.stderr.read()
        assert json.loads(child.stdout.readline())['host'] == 'ostrich'
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=2)
        child.stdin.close()


def test_spark_memory_unit_error_identifies_field():
    from unittest.mock import patch
    from pathlib import Path as HostPath
    from io import StringIO
    with patch.object(HostPath, 'read_text', return_value='MemAvailable: 123 MB\n'), \
         patch.object(sys, 'argv', ['sampler', '0', 'ostrich', '1']):
        # The control channel is idle; the fixture reaches meminfo validation.
        with patch('select.select', return_value=([], [], [])):
            with pytest.raises(RuntimeError, match='MemAvailable.*unit'):
                exec(cards.SPARK_MEMORY_SAMPLER, {})


def test_observer_telemetry_calls_have_short_timeouts(entry, tmp_path, monkeypatch):
    job = cards.generate(entry, 'candidate', dict(instance='http-test', slot='s'),
                         tmp_path, tmp_path / 'key', {}, {'console'}, None, 1, trace=True)
    stop = tmp_path / 'observer.stop'
    monkeypatch.setenv('CUTEAFD_SMOKE_STOP', str(stop))
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost:8500')
    calls = []
    def http(url, path, **kwargs):
        calls.append((path, kwargs.get('timeout')))
        if path == '/v1/stats':
            stop.touch()
        return {'active': None}
    monkeypatch.setattr(cards, 'http', http)
    monkeypatch.setattr(cards, 'console_frames', lambda *args: None)
    cards.observe(job)
    assert calls == [('/v1/bench/status', .5), ('/v1/console/snapshot', .5), ('/v1/stats', .5)]


def test_spark_memory_boundaries_are_wired_and_merged(entry, tmp_path, monkeypatch):
    entry.update(levels=[1], window=dict(open=dict(argv=['true'], timeout_s=10),
                                       close=dict(argv=['echo', 'existing'], timeout_s=12)))
    job = cards.generate(entry, 'probe', dict(instance='boundary', slot='s'), tmp_path,
                         tmp_path / 'key', {}, {'memory'}, None, 1)
    assert '--precheck' in job['entry']['precheck']['argv']
    close = job['entry']['window']['close']
    assert 'existing' in str(close['argv']) and '--spark-memory-boundary' in str(close['argv'])
    assert close['timeout_s'] == 32
    monkeypatch.setenv('CUTEAFD_SMOKE_URL', 'http://localhost')
    phases = iter(['loading', 'ready-idle'])
    monkeypatch.setattr(cards, 'spark_memory_phase', lambda url, diagnostics, timeout: next(phases))
    real_run = subprocess.run
    commands = []
    def run(command, **kwargs):
        import shlex
        commands.append(command)
        args = shlex.split(command[-1])
        return real_run([sys.executable, *args[1:]], capture_output=True, text=True,
                        stdin=subprocess.DEVNULL, timeout=kwargs['timeout'], check=True)
    monkeypatch.setattr(cards, 'run', run)
    cards.precheck(job)
    cards.spark_memory_boundary(job, 'post-sweep')
    assert len(commands) == 6
    report = cards.spark_memory_report(Path(job['state']))
    assert len(report) == 3
    for rank in report.values():
        assert rank['samples'] == 2 and rank['phases']['ready-idle']['samples'] == 2
    for boundary in ['ready', 'post-sweep']:
        sample = json.loads((Path(job['state']) / f'memory-spark-rank0-{boundary}.jsonl').read_text())
        assert sample['boundary'] == boundary and sample['phase'] == 'ready-idle'


def test_spark_teardown_kills_all_before_reaping(entry, tmp_path, monkeypatch):
    from io import StringIO
    entry.update(sparks=['moa', 'dodo'], set={'SPARK_COUNT': '2'})
    job = cards.generate(entry, 'probe', dict(instance='teardown', slot='s'), tmp_path,
                         tmp_path / 'key', {}, {'memory'}, None, 1)
    stop = tmp_path / 'observer.stop'
    stop.touch()
    monkeypatch.setenv('CUTEAFD_SMOKE_STOP', str(stop))
    events = []
    class Child:
        def __init__(self, pid):
            self.pid, self.returncode = pid, None
            self.stdin = StringIO()
            self.stdout = StringIO(json.dumps(dict(rank=pid, host=entry['sparks'][pid],
                phase='loading', mem={'MemAvailable': 1024})) + '\n')
        def poll(self):
            return self.returncode
        def kill(self):
            events.append(('kill', self.pid))
            self.returncode = -9
        def wait(self, timeout):
            if self.returncode is None:
                raise subprocess.TimeoutExpired('ssh', timeout)
            events.append(('reap', self.pid, timeout))
            return self.returncode
    children = []
    class Coordinator:
        def wait(self, timeout):
            return 0
    def popen(cmd, **kwargs):
        if cmd[0] == 'docker':
            kwargs['stdout'].write('{"devices":[]}\n')
            kwargs['stdout'].flush()
            return Coordinator()
        child = Child(len(children))
        children.append(child)
        return child
    monkeypatch.setattr(cards.subprocess, 'Popen', popen)
    monkeypatch.setattr(cards, 'run', lambda *args, **kwargs: None)
    cards.observe(job)
    assert events[:2] == [('kill', 0), ('kill', 1)]
    assert [e[:2] for e in events[2:]] == [('reap', 0), ('reap', 1)]
    assert all(e[2] > 2 for e in events[2:])
    assert all(child.stdin.closed for child in children)


@pytest.mark.parametrize('devices', [[1], [1, 0]])
def test_sampler_uses_host_uuids_before_cuda_in_cdi_filtered_container(monkeypatch, capsys, devices):
    import ctypes
    events = []
    uuids = ','.join(f'GPU-host-{device}' for device in devices)
    monkeypatch.setenv('CARD_GPUS', ','.join(map(str, devices)))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', ','.join(map(str, devices)))
    monkeypatch.setenv('CARD_GPU_UUIDS', uuids)

    def cuda_device(index):
        # Numeric host ordinal 1 does not exist after CDI filters to one card.
        assert os.environ['CUDA_VISIBLE_DEVICES'] == uuids
        assert index < len(devices)
        events.append(('cuda', index))
        return 0

    def memory(free, total):
        free._obj.value, total._obj.value = 100, 200
        return 0

    def processes(handle, count, rows):
        count._obj.value = 1
        rows[0].pid, rows[0].usedGpuMemory = os.getpid(), 20
        return 0

    # No numeric-index NVML lookup exists in the filtered-container fixture.
    nv = SimpleNamespace(nvmlInit_v2=lambda: 0, nvmlDeviceGetHandleByPciBusId_v2=lambda *args: 0,
        nvmlDeviceGetComputeRunningProcesses_v3=processes)
    cuda = SimpleNamespace(cudaSetDevice=cuda_device, cudaFree=lambda *args: 0,
        cudaMemGetInfo=memory, cudaDeviceGetPCIBusId=lambda *args: 0)
    monkeypatch.setattr(ctypes, 'CDLL', lambda name: nv if name == 'libnvidia-ml.so.1' else cuda)
    monkeypatch.setattr(time, 'sleep', lambda _: (_ for _ in ()).throw(InterruptedError()))
    with pytest.raises(InterruptedError):
        exec(cards.CUDA_SAMPLER, {})
    sample = json.loads(capsys.readouterr().out)
    assert [row['gpu'] for row in sample['devices']] == devices
    assert all(row['sampler_bytes'] == 20 for row in sample['devices'])
    assert events[:len(devices)] == [('cuda', index) for index in range(len(devices))]


def test_observer_uses_same_host_resolver_as_launcher(monkeypatch):
    seen = []
    def run(cmd, **kwargs):
        seen.append(cmd)
        assert cmd[-2:] == ['1,0', '2']
        assert 'release_resolve_coordinator_gpus' in cmd[2]
        assert cmd[4] == str(ROOT / 'scripts/lib/release-common.sh')
        assert kwargs['timeout'] == 30
        return SimpleNamespace(stdout='GPU-second\nGPU-first\n')
    monkeypatch.setattr(cards, 'run', run)
    assert OBSERVER_GPU_UUIDS([1, 0]) == 'GPU-second,GPU-first'
    assert len(seen) == 1


def test_observer_context_handoff_is_measured_atomic_and_logical(entry, tmp_path):
    entry.update(gpus=[1, 0], sparks=[], set={'SPARK_COUNT': '0'})
    job = cards.generate(entry, 'candidate', dict(instance='observer-context', slot='s'),
                         tmp_path, tmp_path / 'key', {}, {'memory'}, None, 1)
    dest = Path(job['state'])
    handoff = Path(job['entry']['set']['PROFILE_DIR']) / 'observer-context.json'
    assert json.loads(handoff.read_text()) == {'pending': True}
    samples = dest / 'memory.jsonl'
    samples.write_text('{')
    assert not cards.publish_observer_context(job)
    assert json.loads(handoff.read_text()) == {'pending': True}
    samples.write_text(json.dumps({'devices': [dict(gpu=0, sampler_bytes=234), dict(gpu=1, sampler_bytes=123)]}) + '\n')
    assert cards.publish_observer_context(job)
    assert json.loads(handoff.read_text()) == {'0': 123, '1': 234}
    assert not handoff.with_suffix('.tmp').exists()
    samples.write_text('{"devices":[{"gpu":1,"sampler_bytes":0}]}\n')
    with pytest.raises(ValueError, match='invalid measured observer'):
        cards.publish_observer_context(job)


def test_launcher_mounts_and_declares_observer_for_coordinator_only(tmp_path):
    profile = tmp_path / 'profile'
    profile.mkdir()
    (profile / 'observer-context.json').write_text('{"pending":true}\n')
    source = (ROOT / 'scripts/launch/run-family.sh').read_text()
    block = 'shared_profile_args() {\n' + source.split('shared_profile_args() {\n', 1)[1].split('\n}\n', 1)[0] + '\n}\n'
    shell = f'source {ROOT}/scripts/lib/release-common.sh\n' + '''
get() { case "$1" in PROFILE_DIR) printf '%s' "$TEST_PROFILE_DIR";; esac; }
''' + block + '\nshared_profile_args\nprintf "%s\\0" "${profile_args[@]}"'
    result = subprocess.run(['bash', '-c', shell], env={**os.environ, 'TEST_PROFILE_DIR': str(profile)}, capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
    args = result.stdout.decode().split('\0')
    assert f'{profile}:{profile}' in args
    assert f'CUTEAFD_OBSERVER_CONTEXT_FILE={profile}/observer-context.json' in args
    # Spark launchers call only release_profile_docker_args, never shared_profile_args.
    shell = f'source {ROOT}/scripts/lib/release-common.sh\nrelease_profile_docker_args "" "$TEST_PROFILE_DIR" rhea\nprintf "%s\\0" "${{RELEASE_PROFILE_ARGS[@]}}"'
    result = subprocess.run(['bash', '-c', shell], env={**os.environ, 'TEST_PROFILE_DIR': str(profile)}, capture_output=True)
    assert result.returncode == 0, result.stderr.decode()
    assert b'CUTEAFD_OBSERVER_CONTEXT_FILE' not in result.stdout


def test_failed_memory_only_resume_recreates_pending_before_preflight(entry, tmp_path, monkeypatch):
    entry.update(sparks=[], set={'SPARK_COUNT': '0'})
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    argv = ['--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
            '--state', str(state), '--probe', 'v41-min:memory']
    rc, _ = _run_main(monkeypatch, argv, rc_for=lambda job: 1)
    assert rc == 1
    seen = []
    def deployment(job, arm):
        path = Path(job['entry']['set']['PROFILE_DIR']) / 'observer-context.json'
        assert json.loads(path.read_text()) == {'pending': True}
        seen.append(path)
        return {'spark_roles': [], 'artifact_requirements': {}}
    monkeypatch.setattr(cards, 'preflight_deployment', deployment)
    rc, launched = _run_main(monkeypatch, argv + ['--resume'])
    assert rc == 0 and launched == ['v41-min/a'] and seen


def test_sampled_panel_config_reaches_matrix(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'sampled-state'
    settings = {'contents': ['code'], 'temperature': 1.0, 'top_p': 0.95, 'seed': 42}
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state), '--panels', 'decode_content',
        '--panel-config', 'decode_content=' + json.dumps(settings), '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['profile'] == 'panels:decode_content' and e['baseline'] is False
    assert e['panel_config'] == {'decode_content': settings}


@pytest.mark.parametrize('text', ['code', '=null', 'decode_content=null', 'decode_content={bad}'])
def test_panel_config_rejects_non_objects(text):
    with pytest.raises(ValueError):
        cards.parse_panel_config(text)


def test_warm_lossless_panel_config_reaches_matrix(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'warm-lossless-state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state), '--panels', 'spec_lossless_set',
        '--panel-config', 'spec_lossless_set={"warm":true}', '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['profile'] == 'panels:spec_lossless_set' and e['baseline'] is False
    assert e['panel_config'] == {'spec_lossless_set': {'warm': True}}


@pytest.mark.parametrize('fail_fourth,short_hit,require_partial', [(False, False, False), (True, False, False),
    (False, True, False), (False, False, True)])
def test_image_prefix_probe_receipts_and_http_failure(tmp_path, monkeypatch, fail_fourth, short_hit, require_partial):
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    calls = []
    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'data': [{'id': 'test'}]}).encode())
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if self.path == '/v1/responses/input_tokens':
                prefix = body['input'][0]['content'][0]['text']
                count = 1201 if ' odd.' in prefix else 1200
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps(dict(exact_token_count=True, input_tokens=count)).encode())
                return
            if self.path == '/v1/bench/probe':
                cold = body['spec'].get('cold', False)
                self.send_response(200)
                self.end_headers()
                state = dict(end=3, sha256='capture', bytes=12)
                self.wfile.write(json.dumps(dict(probe=dict(cold=cold, no_speculation=True,
                    generated=[6 if cold else 7, 8, 9], prompt_ids=[1, 2, 3], rows=[],
                    states=[dict(kind='prompt', **state)] + ([] if cold else [dict(kind='restore', **state)]),
                    cached_tokens=0 if cold else 3))).encode())
                return
            calls.append(body)
            index = (len(calls) - 1) % 5
            if fail_fourth and len(calls) == 4:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"injected restore failure"}')
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'choices': [{'message': {'content':
                ['21', '35', 'Red and blue.', 'Yes.', 'Yes.'][index]}}], 'usage': {
                'prompt_tokens': 1201 if ' odd.' in body['messages'][0]['content'][0]['text'] else 1200,
                'prompt_cache_hit_tokens': (1 if short_hit else (1201 if ' odd.' in body['messages'][0]['content'][0]['text'] else 1200)) if index == 4 else 0,
                'prefix_cache_source': 'device' if index == 4 else 'miss'}}).encode())
    server = ThreadingHTTPServer(('127.0.0.1', 0), Server)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv('CUTEAFD_API_KEY', 'fixture')
    try:
        url = f'http://127.0.0.1:{server.server_port}'
        if fail_fourth:
            with pytest.raises(RuntimeError, match='HTTP 500'):
                cards.image_prefix_probe(url, tmp_path)
            assert 'HTTP 500' in json.loads((tmp_path / 'image-prefix-attempt-1/image-prefix-even-image-b.json').read_text())['error']
            assert len(calls) == 4
        elif require_partial:
            with pytest.raises(ValueError, match='request 4 did not partially hit'):
                cards.image_prefix_probe(url, tmp_path, tmp_path / 'rows')
            assert len(calls) == 4
        elif short_hit:
            with pytest.raises(ValueError, match='exact image ancestor did not hit'):
                cards.image_prefix_probe(url, tmp_path)
        else:
            assert len(cards.image_prefix_probe(url, tmp_path)) == 15
            assert len(list((tmp_path / 'image-prefix-attempt-1').glob('image-prefix-*.json'))) == 42
            assert calls[0]['messages'][0]['content'][0] == calls[3]['messages'][0]['content'][0]
            assert len(calls[10]['messages'][0]['content'][0]['text']) > 100_000
            assert len(calls[4]['messages']) == 3
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.mark.parametrize('failure', [None, 'miss', 'tokens', 'row', 'exact'])
def test_partial_image_probe_scores_the_same_continuation_on_a_divergent_seed(tmp_path, monkeypatch, failure):
    import math
    import struct

    calls = []
    def http(url, path, body=None, timeout=120):
        calls.append((path, body))
        if path == '/v1/responses/input_tokens':
            return {'exact_token_count': True, 'input_tokens': 8}
        if path == '/v1/chat/completions':
            return {'usage': {'prompt_cache_hit_tokens': 0, 'prefix_cache_source': 'miss'}}
        spec = body['spec']
        cold = spec['cold']
        assert spec['score_reuse_prefix'] is not cold
        root = Path(spec['dump_rows'])
        root.mkdir()
        positions = spec['score_positions']
        h = json.dumps({'log_probs': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()
        raw = struct.pack('<Q', len(h)) + h
        for i, _ in enumerate(positions):
            if failure == 'row' and not cold and i == 0:
                continue
            probabilities = (0.75, 0.25) if cold or i else (0.25, 0.75)
            (root / f'row-{i:08}.safetensors').write_bytes(raw + struct.pack('<ff', *map(math.log, probabilities)))
        restore = None if cold else {'prefix_restore': {'partial': failure != 'exact', 'plan': {
            'fidelity': 'ApproximateReplay', 'target_end': positions[0], 'lag': {'replay_start': 3, 'source_end': 6}}}}
        return {'probe': dict(engine='deepseek_v41', provenance=restore,
                              cold=cold, no_speculation=True, score_path='decode', error=None, generated=[],
                              scored=len(positions), rows=[dict(position=i, finite=True) for i in positions],
                              prompt_ids=[int(failure == 'tokens' and not cold)] * 40,
                              cached_tokens=0 if cold or failure == 'miss' else 3)}
    monkeypatch.setattr(cards, 'http', http)
    args = ('fixture', tmp_path, tmp_path, 'even', 'test', 'quality namespace', 'data:image/png;base64,xx',
            'divergent seed', 'diverged target')
    if failure:
        reason = {'miss': 'unexpected scoring cache hit', 'tokens': 'prompt IDs differ', 'row': 'dumps do not cover',
                  'exact': 'scoring used an exact ancestor'}[failure]
        with pytest.raises(ValueError, match=reason):
            cards.image_partial_fidelity(*args)
    else:
        result = cards.image_partial_fidelity(*args)
        assert result == {'variant': 'even', 'cached': 3, 'rows': 24,
                          'mean_kl': pytest.approx(math.log(3) / 48), 'max_kl': pytest.approx(math.log(3) / 2),
                          'top1_agreement': pytest.approx(23 / 24)}
    assert [path for path, _ in calls] == ['/v1/responses/input_tokens', '/v1/bench/probe',
                                          '/v1/chat/completions', '/v1/bench/probe']
    seed = calls[2][1]['messages']
    fixed = calls[1][1]['body']['messages']
    assert calls[1][1]['body'] == calls[3][1]['body']
    assert fixed[-1] == {'role': 'assistant', 'content': cards.IMAGE_CONTINUATION}
    assert seed[0]['content'][:-1] == fixed[0]['content'][:-1]
    assert seed[0]['content'][-1]['text'] == 'divergent seed'
    assert fixed[0]['content'][-1]['text'] == 'diverged target'


def test_arm_scoped_image_prefix_partial_mounts_row_dumps_only_on_candidate(entry, tmp_path, monkeypatch):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--interleave', '--arm', 'candidate=test:s', '--arm', 'base=base:s', '--probe', 'v41-min:image-prefix',
        '--probe', 'candidate:v41-min:image-prefix-partial', '--state', str(state), '--dry-run'])
    assert cards.main() == 0
    jobs = {j['arm']: j for j in json.loads((state / 'plan.json').read_text())['jobs']}
    candidate = jobs['candidate']
    assert candidate['entry']['precheck']['required']
    assert Path(candidate['entry']['set']['PROBE_DUMP_ROOT']).is_dir()
    assert 'PROBE_DUMP_ROOT' not in jobs['base']['entry']['set']


@pytest.mark.parametrize('probe', ['image', 'image-prefix', 'image-prefix-partial'])
def test_matched_prompts_refuses_arm_scoped_image_probe(entry, tmp_path, monkeypatch, probe):
    kit = tmp_path / 'kit'
    kit.mkdir()
    (kit / 'matrix-main.json').write_text(json.dumps(dict(entries=[entry])))
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--interleave', '--matched-prompts', '--arm', 'candidate=test:s', '--arm', 'base=base:s',
        '--probe', f'candidate:v41-min:{probe}', '--state', str(tmp_path / 'state'), '--dry-run'])
    with pytest.raises(ValueError, match='image probe'):
        cards.main()



@pytest.mark.parametrize('base_path', ['server-v1', 'client-v1'])
def test_matched_speed_waves_ignore_prelude_and_prechecks(tmp_path, base_path):
    report = {'panels': [
        {'id': 'decode_content', 'status': 'done', 'passes': [{'rows': [{}]}]},
        {'id': 'concurrency', 'status': 'done', 'passes': [{'points': [{'c': 2, 'errors': 0, 'prompts': 'distinct-v1'}]}]},
        {'id': 'spec_lossless_set', 'status': 'done', 'passes': [{}]},
    ]}
    start = 1_800_000_000
    rows = []
    def line(second, value):
        stamp = cards.datetime.datetime.fromtimestamp(second, cards.datetime.timezone.utc).isoformat()
        return f'{stamp} INFO matched benchmark prompt prompt_token_hash={value:016x}'
    for arm, path, timed in [('base', base_path, [5, 6]), ('dev', 'server-v1', [6, 5])]:
        dest = tmp_path / arm
        dest.mkdir()
        window = {'start_unix_s': start, 'end_unix_s': start + 8, 'prelude_path': path}
        phase = [1, *([2, 3] if arm == 'base' else [3, 9]), *timed]
        log = '\n'.join([line(start - 1, 7 if arm == 'base' else 8),
                         *(line(start + i, value) for i, value in enumerate(phase)),
                         'INFO benchmark arm-local prompt'])
        measured, untimed = cards.measured_prompt_hashes(log, window, report)
        assert len(untimed) == 3
        rows.append(dict(card='card', arm=arm, repeat=1, state=str(dest), nonce_seed='same',
                         status='pass', simulated=False, measured_prompt_waves=measured, matched_panel_window=window))
    cards.write_summary(tmp_path, rows, {'base': {}, 'dev': {}})
    assert all(row['status'] == 'pass' for row in rows)
    assert f'card/base/r1: {base_path}' in (tmp_path / 'summary.md').read_text()
    rows[0]['measured_prompt_waves'][0], rows[1]['measured_prompt_waves'][0] = ['different'], ['first']
    cards.validate_matched_pairs(rows, ['base', 'dev'])
    assert all(row['exit_code'] == 81 for row in rows)
    with pytest.raises(ValueError, match='expected 5 panel admissions, got 0'):
        cards.measured_prompt_hashes('', window, report)


def test_scoped_matched_panels_accept_arm_local_image_prefix(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'scoped-state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min',
        '--interleave', '--matched-prompts', '--arm', 'candidate=test:s', '--arm', 'base=base:s',
        '--panels', 'decode_content,concurrency,spec_lossless_set', '--probe', 'candidate:v41-min:image-prefix',
        '--state', str(state), '--repeats', '1', '--dry-run'])
    assert cards.main() == 0
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    assert all(job['entry']['matched_panel_window'] for job in jobs)
    assert len({job['nonce_seed'] for job in jobs}) == 1
    assert jobs[0]['entry']['precheck']['required']

def test_image_prefix_attempts_preserve_failed_verdict_and_receipts(tmp_path, monkeypatch):
    def attempt(url, dest, dump_root):
        cards.save(dest / 'response.json', {'cached_tokens': 7})
        raise ValueError('next-turn exactness injected')
    monkeypatch.setattr(cards, 'image_prefix_attempt', attempt)
    for _ in range(2):
        with pytest.raises(ValueError, match='next-turn exactness injected'):
            cards.image_prefix_probe('fixture', tmp_path)
    for number in [1, 2]:
        path = tmp_path / f'image-prefix-attempt-{number}'
        assert json.loads((path / 'response.json').read_text()) == {'cached_tokens': 7}
        assert json.loads((path / 'verdict.json').read_text()) == {
            'status': 'failed', 'error': 'next-turn exactness injected'}


@pytest.mark.parametrize('failure', [None, 'state', 'repeat', 'reference'])
def test_next_turn_fidelity_checks_capture_and_self_determinism(failure):
    import copy
    state = dict(end=40061, sha256='captured', bytes=38370299)
    reference = dict(prompt_ids=[1, 2], generated=[10240, 1], rows=[{'hash': 'fixed'}],
                     states=[dict(kind='prompt', **state)])
    warm = dict(reference, states=[dict(kind='restore', **state), dict(kind='prompt', **state)])
    repeat = copy.deepcopy(warm)
    if failure == 'state': warm['states'][0]['sha256'] = 'corrupted'
    if failure == 'repeat': repeat['generated'] = [16520, 1]
    if failure == 'reference': reference['generated'] = [16520, 1]
    if failure:
        with pytest.raises(ValueError): cards.image_next_turn_fidelity(reference, warm, repeat)
    else:
        cards.image_next_turn_fidelity(reference, warm, repeat)


def test_sustained_levels_panel_config_reaches_matrix(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'sustained-state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state), '--panels', 'none', '--levels', '8,16',
        '--panel-config', 'concurrency={"sustained":true,"multiplier":4}', '--dry-run'])
    assert cards.main() == 0
    e = json.loads(next(state.glob('*/matrix.json')).read_text())['entries'][0]
    assert e['levels'] == [8, 16]
    assert e['panel_config'] == {'concurrency': {'sustained': True, 'multiplier': 4}}


def test_detached_termination_cannot_publish_child_success(tmp_path):
    import signal
    smoke = [sys.executable, '-c', 'import pathlib,signal,sys,time\n'
             f'd=pathlib.Path({str(tmp_path)!r})\n'
             'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))\n'
             '(d/"ready").touch()\nwhile True: time.sleep(0.01)\n']
    process = cards.detached(smoke, tmp_path / 'driver.log', tmp_path / 'exit', dict(os.environ))
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / 'ready').exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.01)
        cards.forward_stop(signal.SIGTERM)
        assert cards.wait_detached(process, grace=5) == 143
        assert (tmp_path / 'exit').read_text().strip() == '143'
        assert 'terminated' in (tmp_path / 'driver.log').read_text()
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)


def test_serving_turn_is_bounded_by_its_jobs_budgets(entry, tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    # The card's own timeouts become the turn's hwlock --max-run (no new knob):
    # launch + run budget, hooks, smoke teardown and driver slack, per job.
    import contextlib
    seen = []
    @contextlib.contextmanager
    def hold(names, wait, *args, **kwargs):
        seen.append(kwargs['max_run'])
        yield []
    monkeypatch.setattr(cards.hwlock, 'hold', hold)
    short = make({**entry, 'timeout_s': 100, 'run_timeout_s': 200}, tmp_path / 'a')
    long = make({**entry, 'timeout_s': 100, 'run_timeout_s': 5000}, tmp_path / 'b')
    with cards.serving_turn([short], {}, 5):
        pass
    with cards.serving_turn([short, long], {}, 5):
        pass
    expected = (100 + 200 + 120 + short['entry']['prelaunch']['timeout_s']
                + short['entry']['precheck']['timeout_s'] + cards.SMOKE_STOP_GRACE_S + cards.JOB_DRIVER_SLACK_S)
    assert seen[0] == expected == cards.job_max_run(short)
    assert seen[1] == cards.job_max_run(short) + cards.job_max_run(long)
    assert cards.job_max_run(long) - cards.job_max_run(short) == 4800


def test_summary_lists_graph_captures_per_timed_band(tmp_path):
    bands = [dict(band='levels C1', available=True, captures=0, device_captures=0, misses=0, eager_runs=0, zero_captures=True),
             dict(band='levels C16', available=True, captures=2, device_captures=1, misses=3, eager_runs=1, zero_captures=False),
             dict(band='prefill 8192', available=False, reason='no start sample', zero_captures=None)]
    rows = [dict(card='c', arm='candidate', repeat=1, simulated=False, status='pass', C1=10, graph_bands=bands)]
    cards.write_summary(tmp_path, rows, {'candidate': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '## Graph Captures Per Timed Band' in text
    assert '| c | candidate | 1 | 1 | levels C1 | 0 | 0 | 0 | 0 | yes |' in text
    assert '| c | candidate | 1 | 1 | levels C16 | 2 | 1 | 3 | 1 | NO |' in text
    assert 'unavailable: no start sample' in text
    assert json.loads((tmp_path / 'summary.json').read_text())['rows'][0]['graph_bands'] == bands


def test_summary_lists_context_load_bands_with_thermals_and_eager_sites(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:context_load'}, tmp_path)
    reports = Path(job['state']) / 'reports' / 'context'
    reports.mkdir(parents=True)
    thermal = dict(seconds=20.0, power_cap_s=2.5, thermal_slowdown_s=0.5, busy_sm_clock_mhz=2400.0,
                   max_temperature_c=81.0, min_tlimit_headroom_c=6.0, gpus=[])
    bands = [dict(band='context 32768 C8', available=True, captures=0, device_captures=0, misses=4, eager_runs=4,
                  zero_captures=True, thermal=thermal,
                  sites=[dict(site='v41.exchange', eager_runs=3, misses=3, spans_devices=True),
                         dict(site='v41.decode', eager_runs=1, misses=1, spans_devices=False),
                         dict(site='v41.verify', eager_runs=0, updates=2)])]
    (reports / 'report.json').write_text(json.dumps({'status': 'done', 'panels': [
        {'id': 'context_load', 'passes': [{'points': [{'context': 32768, 'c': 8, 'status': 'ok'}], 'graph_bands': bands}]}]}))
    row = cards.summarize_job(job, 0)
    assert row['graph_bands'] == bands and 'context_graph_bands' not in row
    cards.write_summary(tmp_path, [{**row, 'card': 'c', 'arm': 'candidate', 'repeat': 1, 'status': 'pass'}], {'candidate': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert ('| c | candidate | 1 | 1 | context 32768 C8 | 0 | 0 | 4 | 4 | yes | 2.5 | 0.5 | 2400 | 81 | 6 '
            '| v41.exchange* 3, v41.decode 1 |') in text


def _band(name, captures, thermal=None, sites=()):
    return dict(band=name, available=True, captures=captures, device_captures=captures, misses=captures,
                eager_runs=0, zero_captures=captures == 0, thermal=thermal, sites=list(sites))


def _sweep_pass(number, tok_s, captures):
    """One pass of a fixture sweep.json, as smoke's Sweep::from_passes labels it."""
    return {'pass': number, 'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': tok_s, 'graph': {'captures': captures}}],
            'thermal': {'decode': {'seconds': 10.0}},
            'graph_bands': [{**_band('levels C1', captures), 'pass': number}]}


def test_sweep_passes_keep_every_band_and_headline_the_final_pass(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:', 'levels': [1], 'sweep_passes': 2}, tmp_path)
    assert job['entry']['sweep_passes'] == 2
    sweep_dir = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name']
    sweep_dir.mkdir(parents=True)
    first, final = _sweep_pass(1, 50.0, 7), _sweep_pass(2, 55.0, 0)
    (sweep_dir / 'sweep.json').write_text(json.dumps({**final, 'passes': [first, final]}))
    row = cards.summarize_job(job, 0)
    assert row['sweep C1'] == 55.0 and row['headline_pass'] == 2, 'headline speed is the final pass'
    assert [p['pass'] for p in row['passes']] == [1, 2] and {p['passes'] for p in row['passes']} == {2}
    assert row['passes'][0]['sweep']['points'][0]['aggregate_tok_s'] == 50.0
    assert row['passes'][0]['sweep']['thermal'] == {'decode': {'seconds': 10.0}}
    assert [(b['pass'], b['captures']) for b in row['graph_bands']] == [(1, 7), (2, 0)]
    assert row['status'] == 'pass', row.get('error')
    cards.write_summary(tmp_path, [{**row, 'card': 'c', 'arm': 'candidate', 'repeat': 1}], {'candidate': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert 'Headline speed is the final same-server pass (pass 2 of each launch)' in text
    assert '| Card | Arm | Repeat | Pass | Band |' in text
    assert '| c | candidate | 1 | 1 | levels C1 | 7 | 7 | 7 | 0 | NO |' in text
    assert '| c | candidate | 1 | 2 | levels C1 | 0 | 0 | 0 | 0 | yes |' in text
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert [(p['pass'], p['headline'], [b['captures'] for b in p['graph_bands']]) for p in summary['passes']] == \
        [(1, False, [7]), (2, True, [0])]
    assert summary['rows'][0]['passes'][1]['sweep']['graph_bands'][0]['pass'] == 2


def test_sweep_passes_keep_context_load_points_and_thermals_per_pass(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:context_load', 'sweep_passes': 2}, tmp_path)
    reports = Path(job['state']) / 'reports' / 'context'
    reports.mkdir(parents=True)
    hot = dict(seconds=20.0, power_cap_s=2.5, thermal_slowdown_s=0.0, busy_sm_clock_mhz=2400.0,
               max_temperature_c=81.0, min_tlimit_headroom_c=6.0, gpus=[])
    records = [{'points': [{'context': 32768, 'c': 8, 'status': 'ok', 'aggregate_tok_s': rate}], 'thermal': {'seconds': 30.0},
                'graph_bands': [_band('context 32768 C8', captures, hot, [dict(site='v41.decode', eager_runs=2)] if captures else [])]}
               for rate, captures in ((100.0, 5), (120.0, 0))]
    (reports / 'report.json').write_text(json.dumps({'status': 'done', 'panels': [{'id': 'context_load', 'passes': records}]}))
    row = cards.summarize_job(job, 0)
    assert [p['context_load']['points'][0]['aggregate_tok_s'] for p in row['passes']] == [100.0, 120.0]
    assert [p['context_load']['thermal'] for p in row['passes']] == [{'seconds': 30.0}] * 2
    assert [(b['pass'], b['captures']) for b in row['graph_bands']] == [(1, 5), (2, 0)]
    assert row['status'] == 'pass', row.get('error')
    cards.write_summary(tmp_path, [{**row, 'card': 'c', 'arm': 'a', 'repeat': 1}], {'a': {}})
    text = (tmp_path / 'summary.md').read_text()
    assert '| c | a | 1 | 1 | context 32768 C8 | 5 | 5 | 5 | 0 | NO | 2.5 | 0 | 2400 | 81 | 6 |' in text
    assert '| c | a | 1 | 2 | context 32768 C8 | 0 | 0 | 0 | 0 | yes | 2.5 |' in text


def test_sweep_passes_fail_when_the_runner_recorded_fewer_passes(entry, tmp_path):
    """An older smoke binary ignores sweep_passes and records one pass: that is a measurement failure."""
    job = make({**entry, 'profile': 'panels:', 'levels': [1], 'sweep_passes': 3}, tmp_path)
    sweep_dir = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name']
    sweep_dir.mkdir(parents=True)
    (sweep_dir / 'sweep.json').write_text(json.dumps(_sweep_pass(1, 50.0, 0) | {'pass': None}))
    row = cards.summarize_job(job, 0)
    assert row['status'] == 'failed' and row['failure_kind'] == 'measurement'
    assert 'sweep_passes=3 but sweep recorded 1 pass' in row['error']
    assert 'passes' not in row


def test_single_pass_rows_record_no_pass_list(entry, tmp_path):
    job = make({**entry, 'profile': 'panels:', 'levels': [1]}, tmp_path)
    assert 'sweep_passes' not in job['entry'], 'default 1 leaves the smoke entry unchanged'
    sweep_dir = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name']
    sweep_dir.mkdir(parents=True)
    (sweep_dir / 'sweep.json').write_text(json.dumps({'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 50.0}],
                                                     'graph_bands': [_band('levels C1', 0)]}))
    row = cards.summarize_job(job, 0)
    assert 'passes' not in row and 'headline_pass' not in row and row['status'] == 'pass'
    cards.write_summary(tmp_path, [{**row, 'card': 'c', 'arm': 'a', 'repeat': 1}], {'a': {}})
    assert 'passes' not in json.loads((tmp_path / 'summary.json').read_text())
    assert 'Headline speed is the final' not in (tmp_path / 'summary.md').read_text()


def test_pass_snapshots_pair_sweep_and_context_passes():
    assert cards.pass_snapshots(None, []) == []
    assert cards.pass_snapshots({'points': []}, [{'points': []}]) == [], 'one pass records no list'
    sweep = {'passes': [_sweep_pass(1, 1.0, 1), _sweep_pass(2, 2.0, 0)]}
    context = [{'points': [], 'graph_bands': [_band('context 8192 C1', 1)]}, {'points': [], 'graph_bands': []}]
    snapshots = cards.pass_snapshots(sweep, context)
    assert [(s['pass'], s['passes']) for s in snapshots] == [(1, 2), (2, 2)]
    assert snapshots[0]['context_load']['graph_bands'][0] == {**_band('context 8192 C1', 1), 'pass': 1}
    assert snapshots[1]['sweep']['points'][0]['aggregate_tok_s'] == 2.0


def test_sweep_passes_reuse_one_server_per_job(entry, tmp_path, monkeypatch, capsys):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'none', '--levels', '1,16', '--sweep-passes', '2', '--dry-run'])
    assert cards.main() == 0
    out = capsys.readouterr().out
    jobs = json.loads((state / 'plan.json').read_text())['jobs']
    assert len(jobs) == 1, 'two passes are one job, not a second launch'
    matrix = json.loads((Path(jobs[0]['state']) / 'matrix.json').read_text())
    assert len(matrix['entries']) == 1 and matrix['entries'][0]['sweep_passes'] == 2
    assert out.count('bench smoke') == 1, 'one smoke run, so one server launch'
    assert '# sweep_passes=2: one server launch' in out
    single = cards.job_max_run({'entry': {**matrix['entries'][0], 'sweep_passes': 1}})
    expected_per_pass = int(matrix['entries'][0].get('run_timeout_s', 900)) * cards.entry_window_scale(matrix['entries'][0])
    assert cards.job_max_run({'entry': matrix['entries'][0]}) - single == expected_per_pass


def test_sweep_passes_reach_context_load_panels(entry, tmp_path, monkeypatch):
    kit = _kit(tmp_path, entry)
    state = tmp_path / 'state'
    monkeypatch.setattr(cards, 'bench_panels', lambda binary=None: {'context_load', 'concurrency'})
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix', '--arm', 'a=b:s',
        '--state', str(state), '--panels', 'context_load', '--sweep-passes', '3', '--dry-run'])
    assert cards.main() == 0
    job = json.loads((state / 'plan.json').read_text())['jobs'][0]
    assert json.loads((Path(job['state']) / 'matrix.json').read_text())['entries'][0]['sweep_passes'] == 3


@pytest.mark.parametrize('extra', [['--levels', '1', '--sweep-passes', '0'], ['--levels', '1', '--sweep-passes', '21'],
                                   ['--panels', 'baseline', '--sweep-passes', '2']])
def test_sweep_passes_refuse_nothing_to_repeat_or_out_of_range(entry, tmp_path, monkeypatch, extra):
    kit = _kit(tmp_path, entry)
    monkeypatch.setattr(cards, 'bench_panels', lambda binary=None: {'context_load'})
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(tmp_path / 'state'), *extra, '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()


def test_summary_flags_only_differing_resolved_drafters(tmp_path):
    whole = dict(kind='dflash2', placement='whole', ranks=[{'cuda_rank': 1}], lead={'cuda_rank': 1}, arena_bytes=[10])
    split = dict(kind='dflash2', placement='split', ranks=[{'cuda_rank': 1}, {'cuda_rank': 0}], lead={'cuda_rank': 1}, arena_bytes=[6, 4])
    rows = [dict(card='c', arm=arm, repeat=repeat, simulated=False, status='pass', C1=10, drafter=layout)
            for repeat, layouts in enumerate([(whole, split), (split, split), (None, whole)], 1)
            for arm, layout in zip(['base', 'candidate'], layouts)]
    cards.write_summary(tmp_path, rows, {'base': {}, 'candidate': {}})
    summary = json.loads((tmp_path / 'summary.json').read_text())
    assert summary['ab_verdict'] == 'eligible'
    assert [diff['repeat'] for diff in summary['drafter_differences']] == [1, 3]
    assert summary['drafter_differences'][0]['arms'] == dict(base=whole, candidate=split)
    text = (tmp_path / 'summary.md').read_text()
    assert 'Resolved Drafter Differences' in text and 'base: not reported' in text


def test_job_max_run_and_observer_timeout_scale_with_window_retries_and_repeats(entry, tmp_path):
    """Both `job_max_run` and the observer hook timeout scale with `level_repeats * (1 + dirty_retries)`."""
    def gen(e, dest):
        return cards.generate(e, 'baseline', dict(instance='test-base', slot='s'), dest, dest / 'api-key', {}, {'memory'}, None, 1)

    base_entry = {**entry, 'profile': 'panels:', 'levels': [1, 4], 'timeout_s': 200, 'run_timeout_s': 300}
    cases = [
        (None, 1, 0),
        ({'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 0, 'level_repeats': 1}, 1, 0),
        ({'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 1}, 1, 2),
        ({'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 0, 'level_repeats': 3}, 3, 0),
        ({'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 3}, 3, 2),
    ]
    base_job = gen(base_entry, tmp_path / 'base')
    base_max_run = cards.job_max_run(base_job)
    assert base_job['entry']['observer']['timeout_s'] == 200 + 300 * 1 + 120

    for idx, (sweep_window, repeats, retries) in enumerate(cases):
        e = {**base_entry}
        if sweep_window is not None:
            e['sweep_window'] = sweep_window
        job = gen(e, tmp_path / f'case-{idx}')
        scale = repeats * (1 + retries)
        assert cards.entry_window_scale(job['entry']) == scale
        expected_run = 300 * scale
        assert cards.job_max_run(job) - base_max_run == expected_run - 300
        expected_obs = min(200 + expected_run + 120, 7200)
        assert job['entry']['observer']['timeout_s'] == expected_obs

    # Large scale still respects smoke's 7200 s hook cap for the observer while job_max_run grows unbounded.
    huge = {**base_entry, 'timeout_s': 900, 'run_timeout_s': 900,
            'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 4, 'level_repeats': 3}}
    huge_job = gen(huge, tmp_path / 'huge')
    assert huge_job['entry']['observer']['timeout_s'] == 7200
    assert cards.job_max_run(huge_job) > 900 + 900 * 15

    # Panels + sweep scales both parts of `run`, and prefill_purge adds `(1 + dirty_retries)` timed purges.
    both_base = {**base_entry, 'profile': 'smoke', 'prefill_lengths': [8192],
                 'prefill_purge': {'argv': ['true'], 'timeout_s': 60, 'required': True},
                 'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 0, 'level_repeats': 1}}
    both_retry = {**both_base,
                  'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 2}}
    # delta = 2 * run_delta + purge_delta = 2 * (300*6 - 300) + 2 * 60 = 3000 + 120 = 3120
    assert cards.job_max_run({'entry': both_retry}) - cards.job_max_run({'entry': both_base}) == 3120


def test_sweep_window_cli_defaults_overrides_validation_and_opt_out(entry, tmp_path, monkeypatch, capsys):
    kit = _kit(tmp_path, entry)
    # Default --levels enables sweep_window with 5.0% PSI, 20 captures, 2 retries, K=1.
    state = tmp_path / 'defaults'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state), '--panels', 'none', '--levels', '1,4', '--dry-run'])
    assert cards.main() == 0
    out = capsys.readouterr().out
    matrix = json.loads((Path(json.loads((state / 'plan.json').read_text())['jobs'][0]['state']) / 'matrix.json').read_text())['entries'][0]
    assert matrix['sweep_window'] == {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 1}
    assert '# sweep_window=' in out

    # Explicit overrides including `none` disable, zero-tolerance captures, and K=3 repeats.
    state2 = tmp_path / 'custom'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state2), '--panels', 'none', '--levels', '1,4',
        '--window-cpu-psi-max', 'none', '--window-captures-max', '0',
        '--dirty-window-retries', '4', '--level-repeats', '3', '--dry-run'])
    assert cards.main() == 0
    capsys.readouterr()
    m2 = json.loads((Path(json.loads((state2 / 'plan.json').read_text())['jobs'][0]['state']) / 'matrix.json').read_text())['entries'][0]
    assert m2['sweep_window'] == {'cpu_psi_max_pct': None, 'captures_max': 0, 'dirty_retries': 4, 'level_repeats': 3}
    assert cards.job_max_run({'entry': m2}) > cards.job_max_run({'entry': matrix})

    # Explicit --dirty-window-retries 0 with untouched thresholds and K=1 omits sweep_window (old-binary opt-out).
    state3 = tmp_path / 'optout'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state3), '--panels', 'none', '--levels', '1,4',
        '--dirty-window-retries', '0', '--dry-run'])
    assert cards.main() == 0
    capsys.readouterr()
    m3 = json.loads((Path(json.loads((state3 / 'plan.json').read_text())['jobs'][0]['state']) / 'matrix.json').read_text())['entries'][0]
    assert 'sweep_window' not in m3

    # Explicit threshold with --dirty-window-retries 0 retains sweep_window.
    state4 = tmp_path / 'thresh-only'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state4), '--panels', 'none', '--levels', '1,4',
        '--window-cpu-psi-max', '3.5', '--dirty-window-retries', '0', '--dry-run'])
    assert cards.main() == 0
    capsys.readouterr()
    m4 = json.loads((Path(json.loads((state4 / 'plan.json').read_text())['jobs'][0]['state']) / 'matrix.json').read_text())['entries'][0]
    assert m4['sweep_window'] == {'cpu_psi_max_pct': 3.5, 'captures_max': 20, 'dirty_retries': 0, 'level_repeats': 1}

    # binary_supports refuses older smoke binaries that lack sweep_window= in --dry-run output.
    job_sw = make({**entry, 'profile': 'panels:', 'levels': [1, 4], 'sweep_window': m4['sweep_window']}, tmp_path / 'bin-sw')
    monkeypatch.setattr(cards.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stderr='levels=Some([1, 4])', stdout=''))
    with pytest.raises(ValueError, match='predates smoke fields sweep_window'):
        cards.binary_supports('/old/cuteafd', ROOT, job_sw, ['sweep_window'])
    monkeypatch.setattr(cards.subprocess, 'run', lambda *a, **k: SimpleNamespace(returncode=0, stderr='levels=Some([1, 4]) sweep_window={}', stdout=''))
    cards.binary_supports('/new/cuteafd', ROOT, job_sw, ['sweep_window'])

    # Invalid flag combinations and out-of-range values fail argument parsing.
    for extra in [
        ['--levels', '1', '--window-cpu-psi-max', '-1'],
        ['--levels', '1', '--window-cpu-psi-max', '101'],
        ['--levels', '1', '--window-cpu-psi-max', 'bogus'],
        ['--levels', '1', '--window-captures-max', '-1'],
        ['--levels', '1', '--window-captures-max', 'bogus'],
        ['--levels', '1', '--dirty-window-retries', '-1'],
        ['--levels', '1', '--dirty-window-retries', '11'],
        ['--levels', '1', '--level-repeats', '0'],
        ['--levels', '1', '--level-repeats', '12'],
        ['--panels', 'baseline', '--dirty-window-retries', '2'],
        ['--panels', 'baseline', '--window-cpu-psi-max', '5'],
        ['--prefill-lengths', '8192', '--level-repeats', '3'],
    ]:
        monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
            '--arm', 'a=b:s', '--state', str(tmp_path / 'bad'), *extra, '--dry-run'])
        with pytest.raises(SystemExit):
            cards.main()


def test_sweep_c1_rejects_level_repeats_gt_1_and_allows_k1(entry, tmp_path, monkeypatch, capsys):
    c1_entry = {**entry, 'levels': [1], 'sweep_c1': {'contexts': [64], 'seeds': [4242]}}
    c1_root = tmp_path / 'c1-kit'
    c1_root.mkdir()
    kit = _kit(c1_root, c1_entry)

    # CLI --level-repeats > 1 with a sweep_c1 card fails up front.
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(tmp_path / 'bad-cli'), '--panels', 'none',
        '--levels', '1', '--level-repeats', '3', '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()
    err = capsys.readouterr().err
    assert '--level-repeats > 1 is not supported with sweep_c1' in err

    # Default K=1 with dirty retries stays allowed on sweep_c1 cards.
    state_ok = tmp_path / 'ok-k1'
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(state_ok), '--panels', 'none',
        '--levels', '1', '--dirty-window-retries', '2', '--dry-run'])
    assert cards.main() == 0
    capsys.readouterr()
    m_ok = json.loads((Path(json.loads((state_ok / 'plan.json').read_text())['jobs'][0]['state']) / 'matrix.json').read_text())['entries'][0]
    assert m_ok['sweep_c1'] == {'contexts': [64], 'seeds': [4242]}
    assert m_ok['sweep_window'] == {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 1}

    # A kit matrix entry combining sweep_c1 with sweep_window.level_repeats > 1 also fails up front.
    bad_root = tmp_path / 'bad-kit'
    bad_root.mkdir()
    bad_kit = _kit(bad_root, {
        **c1_entry,
        'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 3},
    })
    monkeypatch.setattr(sys, 'argv', ['wip-cards', '--kit', str(bad_kit), '--cards', 'v41-min', '--matrix',
        '--arm', 'a=b:s', '--state', str(tmp_path / 'bad-matrix'), '--dry-run'])
    with pytest.raises(SystemExit):
        cards.main()
    err = capsys.readouterr().err
    assert '--level-repeats > 1 is not supported with sweep_c1' in err


def test_matched_pair_preserves_equality_under_asymmetric_dirty_retry_and_rejects_drift(entry, tmp_path):
    """Arm A retries a dirty C4 window (logging 4 extra duplicate prompt hashes) while Arm B
    is clean on attempt 0: matched-pair validation passes because every retry re-sent identical
    prompts, and fails loudly if a retry drifted prompts or changed prompt_sha256."""
    def make_arm(arm_name, c4_attempts, log_hashes, c4_out_sha='out-c4'):
        job = make({**entry, 'profile': 'panels:', 'levels': [1, 4],
                    'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 1}},
                   tmp_path, arm=arm_name)
        job['nonce_seed'] = 'shared-seed-1'
        dest = Path(job['state'])
        (dest / 'smoke' / 'logs').mkdir(parents=True)
        log_lines = [f'2026-12-06T15:00:0{i}Z INFO cuteafd::shared::probe: matched benchmark prompt '
                     f'engine="deepseek_v41" prompt_tokens=48 prompt_token_hash="{h}"'
                     for i, h in enumerate(log_hashes)]
        (dest / 'smoke' / 'logs' / f"{job['entry']['name']}.coordinator.log").write_text('\n'.join(log_lines) + '\n')
        selected = c4_attempts[-1]
        c1_health = {'window_cpu_psi_pct': 0.8, 'cpu_psi_avg10': 1.0, 'effective_cpu_psi_pct': 0.8,
                     'graph_captures_delta': 0, 'dirty': False, 'dirty_reasons': []}
        sweep = {
            'decode_prompts': 'decode-fixed-v1',
            'points': [
                {'c': 1, 'phase': 'levels', 'aggregate_tok_s': 60.0, 'prompt_sha256': 'sha-c1', 'output_sha256': 'out-c1',
                 'window_health': c1_health, 'contaminated': False, 'selected_attempt': 0,
                 'attempts': [{'attempt': 0, 'aggregate_tok_s': 60.0, 'prompt_sha256': 'sha-c1',
                               'output_sha256': 'out-c1', 'window_health': c1_health}]},
                {'c': 4, 'phase': 'levels', 'aggregate_tok_s': selected['aggregate_tok_s'],
                 'prompt_sha256': selected['prompt_sha256'], 'output_sha256': c4_out_sha,
                 'window_health': selected['window_health'], 'contaminated': False,
                 'selected_attempt': selected['attempt'], 'attempts': c4_attempts},
            ],
            'prefill': [],
        }
        sweep_dir = dest / 'reports' / 'sweep-only' / job['entry']['name']
        sweep_dir.mkdir(parents=True)
        (sweep_dir / 'sweep.json').write_text(json.dumps(sweep))
        row = cards.summarize_job(job, 0)
        row['simulated'] = False
        return row

    dirty_h = {'window_cpu_psi_pct': 14.2, 'cpu_psi_avg10': 9.0, 'effective_cpu_psi_pct': 14.2,
               'graph_captures_delta': 0, 'dirty': True, 'dirty_reasons': ['cpu_psi>5.0%']}
    clean_h = {'window_cpu_psi_pct': 1.1, 'cpu_psi_avg10': 2.0, 'effective_cpu_psi_pct': 1.1,
               'graph_captures_delta': 0, 'dirty': False, 'dirty_reasons': []}
    c4_hashes = ['aaaa000000000001', 'aaaa000000000002', 'aaaa000000000003', 'aaaa000000000004']
    base_hashes = ['0000000000000001', '0000000000000002', *c4_hashes]

    row_a = make_arm('base', [
        {'attempt': 0, 'aggregate_tok_s': 150.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': dirty_h},
        {'attempt': 1, 'aggregate_tok_s': 195.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': clean_h},
    ], [*base_hashes, *c4_hashes])
    row_b = make_arm('cand', [
        {'attempt': 0, 'aggregate_tok_s': 200.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': clean_h},
    ], base_hashes)

    assert row_a['status'] == 'pass' and row_b['status'] == 'pass'
    assert row_a['retry_prompt_admissions'] == 4 and 'retry_prompt_admissions' not in row_b
    out_dir = tmp_path / 'summary-ok'
    out_dir.mkdir()
    cards.write_summary(out_dir, [row_a, row_b], {'base': {}, 'cand': {}})
    assert row_a['status'] == 'pass' and row_b['status'] == 'pass'
    summary = json.loads((out_dir / 'summary.json').read_text())
    c4_pair = next(p for p in summary['paired_deltas'] if p['metric'] == 'sweep C4')
    # The prompts still match, but a warm retry never pairs with the other arm's cold first attempt (#383).
    assert c4_pair['pairs'] == 0 and c4_pair['asymmetric_retry_repeats'] == [1]
    assert 'output_differs_repeats' not in c4_pair and 'unmatched_prompt_repeats' not in c4_pair
    assert summary['window_health_summary']['retries_used'] == 1
    assert summary['window_health_summary']['contaminated_bands'] == 0
    md = (out_dir / 'summary.md').read_text()
    assert '## Timed Sweep Window Health' in md and 'clean (retried x1)' in md
    assert 'Output text differs' not in md

    # Negative 1: If retry drifted to different prompt hashes in coordinator.log -> exit 81 failure!
    drift_hashes = ['bbbb000000000001', 'bbbb000000000002', 'bbbb000000000003', 'bbbb000000000004']
    row_drift = make_arm('base2', [
        {'attempt': 0, 'aggregate_tok_s': 150.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': dirty_h},
        {'attempt': 1, 'aggregate_tok_s': 195.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': clean_h},
    ], [*base_hashes, *drift_hashes])
    row_clean = make_arm('cand2', [
        {'attempt': 0, 'aggregate_tok_s': 200.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': clean_h},
    ], base_hashes)
    cards.validate_matched_pairs([row_drift, row_clean], ['base2', 'cand2'])
    assert row_drift['status'] == 'failed' and row_clean['status'] == 'failed'
    assert row_drift['exit_code'] == 81 and row_clean['exit_code'] == 81

    # Negative 2: If retry attempt recorded a different prompt_sha256 -> summarize_job fails measurement!
    row_bad_sha = make_arm('base3', [
        {'attempt': 0, 'aggregate_tok_s': 150.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4', 'window_health': dirty_h},
        {'attempt': 1, 'aggregate_tok_s': 195.0, 'prompt_sha256': 'sha-c4-DIFFERENT', 'output_sha256': 'out-c4', 'window_health': clean_h},
    ], [*base_hashes, *c4_hashes])
    assert row_bad_sha['status'] == 'failed' and 'changed prompt_sha256' in row_bad_sha['error']

    # Output text difference across matched arms is explicitly reported (not silently ignored).
    row_out_a = make_arm('base4', [
        {'attempt': 0, 'aggregate_tok_s': 195.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4-A', 'window_health': clean_h},
    ], base_hashes, c4_out_sha='out-c4-A')
    row_out_b = make_arm('cand4', [
        {'attempt': 0, 'aggregate_tok_s': 200.0, 'prompt_sha256': 'sha-c4', 'output_sha256': 'out-c4-B', 'window_health': clean_h},
    ], base_hashes, c4_out_sha='out-c4-B')
    out_diff_dir = tmp_path / 'summary-out-diff'
    out_diff_dir.mkdir()
    cards.write_summary(out_diff_dir, [row_out_a, row_out_b], {'base4': {}, 'cand4': {}})
    diff_summary = json.loads((out_diff_dir / 'summary.json').read_text())
    diff_c4 = next(p for p in diff_summary['paired_deltas'] if p['metric'] == 'sweep C4')
    assert diff_c4['output_differs_repeats'] == [1]
    assert 'Output text differs across matched arms' in (out_diff_dir / 'summary.md').read_text()


def test_summary_reports_contaminated_windows_k_repeats_and_backward_compat(entry, tmp_path):
    # Arm A: K=3 with 2 clean + 1 dirty window; Arm B: K=3 with all 3 windows contaminated.
    dirty_h = {'window_cpu_psi_pct': 16.5, 'cpu_psi_avg10': 12.0, 'effective_cpu_psi_pct': 16.5,
               'graph_captures_delta': 24, 'dirty': True, 'dirty_reasons': ['cpu_psi>5.0%', 'graph_captures>20']}
    clean_h = {'window_cpu_psi_pct': 1.2, 'cpu_psi_avg10': 1.5, 'effective_cpu_psi_pct': 1.2,
               'graph_captures_delta': 0, 'dirty': False, 'dirty_reasons': []}

    def build_k3(arm_name, contaminated, clean_n, dirty_n, tok_s, health):
        job = make({**entry, 'profile': 'panels:', 'levels': [1],
                    'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 3}},
                   tmp_path, arm=arm_name)
        sweep_dir = Path(job['state']) / 'reports' / 'sweep-only' / job['entry']['name']
        sweep_dir.mkdir(parents=True)
        windows = [
            {'window': i + 1, 'aggregate_tok_s': tok_s + i, 'contaminated': i >= clean_n,
             'selected_attempt': 0, 'window_health': clean_h if i < clean_n else dirty_h,
             'prompt_sha256': f'p{i}', 'output_sha256': f'o{i}',
             'attempts': [{'attempt': 0, 'aggregate_tok_s': tok_s + i, 'prompt_sha256': f'p{i}',
                           'output_sha256': f'o{i}', 'window_health': clean_h if i < clean_n else dirty_h}]}
            for i in range(3)
        ]
        sweep = {'decode_prompts': 'decode-fixed-v1', 'points': [{
            'c': 1, 'phase': 'levels', 'aggregate_tok_s': tok_s, 'prompt_sha256': 'sha-k3', 'output_sha256': 'out-k3',
            'window_health': health, 'contaminated': contaminated, 'selected_attempt': 0,
            'level_repeats': 3,
            'level_summary': {'total_windows': 3, 'clean_windows': clean_n, 'dirty_windows': dirty_n,
                              'used_windows': [0, 1] if clean_n == 2 else [0, 1, 2], 'selected_window': 0, 'total_attempts': 3 + dirty_n},
            'windows': windows,
        }], 'prefill': []}
        (sweep_dir / 'sweep.json').write_text(json.dumps(sweep))
        row = cards.summarize_job(job, 0)
        row['simulated'] = False
        return row

    row_a = build_k3('base', False, 2, 1, 55.0, clean_h)
    row_b = build_k3('cand', True, 0, 3, 45.0, dirty_h)
    assert row_a['status'] == 'pass' and row_b['status'] == 'pass'
    out = tmp_path / 'k3-summary'
    out.mkdir()
    cards.write_summary(out, [row_a, row_b], {'base': {}, 'cand': {}})
    summary = json.loads((out / 'summary.json').read_text())
    whs = summary['window_health_summary']
    assert whs['total_windows'] == 6 and whs['clean_windows'] == 2 and whs['dirty_windows'] == 4
    assert whs['contaminated_bands'] == 1 and len(whs['contaminated']) == 1
    assert whs['contaminated'][0]['arm'] == 'cand'
    pair = next(p for p in summary['paired_deltas'] if p['metric'] == 'sweep C1')
    assert pair['contaminated_repeats'] == [1]
    md = (out / 'summary.md').read_text()
    assert 'mixed (2/3 clean)' in md and 'CONTAMINATED' in md and 'Contaminated bands' in md
    assert len(row_a['sweep_windows'][0]['windows']) == 3

    # Older smoke binary recording 1 repeat when level_repeats=3 was requested fails measurement.
    stale_job = make({**entry, 'profile': 'panels:', 'levels': [1],
                      'sweep_window': {'cpu_psi_max_pct': 5.0, 'captures_max': 20, 'dirty_retries': 2, 'level_repeats': 3}},
                     tmp_path, arm='stale')
    stale_dir = Path(stale_job['state']) / 'reports' / 'sweep-only' / stale_job['entry']['name']
    stale_dir.mkdir(parents=True)
    (stale_dir / 'sweep.json').write_text(json.dumps({'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 50.0}], 'prefill': []}))
    stale_row = cards.summarize_job(stale_job, 0)
    assert stale_row['status'] == 'failed' and stale_row['failure_kind'] == 'measurement'
    assert 'level_repeats=3' in stale_row['error']

    # Legacy sweep.json without window_health produces no window_health_summary (backward compat).
    legacy_job = make({**entry, 'profile': 'panels:', 'levels': [1]}, tmp_path, arm='legacy')
    legacy_dir = Path(legacy_job['state']) / 'reports' / 'sweep-only' / legacy_job['entry']['name']
    legacy_dir.mkdir(parents=True)
    (legacy_dir / 'sweep.json').write_text(json.dumps({'points': [{'c': 1, 'phase': 'levels', 'aggregate_tok_s': 50.0}], 'prefill': []}))
    legacy_row = cards.summarize_job(legacy_job, 0)
    assert legacy_row['status'] == 'pass' and 'sweep_windows' not in legacy_row
    legacy_out = tmp_path / 'legacy-summary'
    legacy_out.mkdir()
    cards.write_summary(legacy_out, [legacy_row], {'legacy': {}})
    assert 'window_health_summary' not in json.loads((legacy_out / 'summary.json').read_text())
    assert 'Timed Sweep Window Health' not in (legacy_out / 'summary.md').read_text()


def test_inline_check_failure_shows_stderr_not_script():
    error = subprocess.CalledProcessError(1, ['python3', '-c', 'SCRIPT BODY'], stderr='Traceback\nAssertionError: META seal mismatch\n')
    message = str(cards.inline_check_error(error, 'raptor', 'owner marker'))
    assert 'META seal mismatch' in message and 'SCRIPT BODY' not in message


def test_claim_root_foreign_owner_names_task_and_remedy(tmp_path, monkeypatch):
    root = cards.cuteafd_paths.builds_root(cards.REPO) / 'wip-fo-test'
    script = cards.owner_marker_script(str(root), 'mine', 'fo-test', 's', 'a' * 40, local=True)
    error = subprocess.CalledProcessError(1, ['python3', '-c', script], stderr="AssertionError: foreign WIP owner task='other-task'\n")
    monkeypatch.setattr(cards, 'run', lambda *a, **k: (_ for _ in ()).throw(error))
    arm = {'build_role': 'coordinator', 'instance': 'fo-test', 'slot': 's', 'seed_explicit': False}
    with pytest.raises(ValueError) as caught:
        cards.claim_root(str(root), 'mine', arm, 'a' * 40, [])
    text = str(caught.value)
    assert 'fo-test' in text and "'other-task'" in text and 'use a fresh instance name' in text and 'SCRIPT' not in text
    assert 'foreign WIP owner task=' in script


def test_legacy_marker_foreign_owner_names_task_and_remedy():
    error = subprocess.CalledProcessError(1, ['python3', '-c', 'X'], stderr="AssertionError: foreign WIP owner (pre-PeerSwarm marker) task='old-task'\n")
    text = str(cards.inline_check_error(error, 'raptor', 'owner marker', 'fo-test'))
    assert 'fo-test' in text and "'old-task'" in text and 'use a fresh instance name' in text
    script = cards.owner_marker_script(str(cards.cuteafd_paths.builds_root(cards.REPO) / 'wip-fo-test'), 'mine', 'fo-test', 's', 'a' * 40, local=True)
    assert '(pre-PeerSwarm marker) task=' in script
