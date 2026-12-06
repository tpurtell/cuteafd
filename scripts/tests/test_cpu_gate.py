"""scripts/dev/cpu-gate: verdicts from parsed test summaries, never exit codes alone."""
import contextlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
LOADER = importlib.machinery.SourceFileLoader('cpu_gate', str(ROOT / 'scripts/dev/cpu-gate'))
SPEC = importlib.util.spec_from_loader('cpu_gate', LOADER)
gate = importlib.util.module_from_spec(SPEC)
LOADER.exec_module(gate)

BUILD_OK = '{"reason":"build-finished","success":true}\n'
REAL_PLACEMENT_INPUTS = gate.placement_inputs


@pytest.fixture(autouse=True)
def matched_placement_inputs(monkeypatch):
    """Suites under test here are not about placement inputs; test_placement_* use the real resolver."""
    monkeypatch.setattr(gate, 'placement_inputs', lambda source, env, args: ({'stub': True}, None))


@pytest.fixture(autouse=True)
def task_folders_in_tmp_path(tmp_path, monkeypatch):
    """These tests use tmp_path as the task folder, which must be in the gate's build folder."""
    monkeypatch.setattr(gate, 'BUILDS', tmp_path)


@pytest.fixture(autouse=True)
def script_tools_found(monkeypatch):
    """The tool checks have their own tests (test_cpu_gate_privacy.py)."""
    monkeypatch.setattr(gate, 'script_tools', lambda path: Path('/checked/peerswarm'))


@pytest.fixture(autouse=True)
def no_dependency_fetch(monkeypatch):
    """The fetch step has its own tests (test_cpu_gate_privacy.py)."""
    monkeypatch.setattr(gate, 'fetch_dependencies', lambda source, root, args, env: None)


ARGS = SimpleNamespace(cargo_build_timeout=60, cargo_timeout=60, scripts_timeout=60, skip_live_planners=False, cargo_jobs=4, pytest_jobs=4)


def _fake(monkeypatch, outputs):
    """outputs: list of (exit, text) in call order for run_logged."""
    calls = []
    def run_logged(cmd, log_path, env, cwd, timeout):
        code, text = outputs[len(calls)]
        calls.append(cmd)
        Path(log_path).write_text(text)
        return code, 1.0
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    monkeypatch.setattr(
        gate, 'prepare_nextest_reuse',
        lambda source, root, args, env, nextest: dict(
            cargo_metadata=gate.private_logs(root) / 'nextest-cargo-metadata.json',
            binaries_metadata=gate.private_logs(root) / 'nextest-binaries-metadata.json',
            nextest_meta_s=0,
        ),
    )
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: '')
    return calls


def test_missing_toolchain_refuses_before_any_work(tmp_path, monkeypatch, capsys):
    """With no candidate location supplying cargo/rustc, the gate still refuses
    before touching the build directory."""
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-rustup')
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'path-probe'])
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('PATH', '/nonexistent')
    monkeypatch.delenv('CARGO_HOME', raising=False)
    with pytest.raises(SystemExit) as refused:
        gate.main()
    assert refused.value.code == 2
    assert 'cargo, rustc not on PATH' in capsys.readouterr().err
    assert not (tmp_path / 'builds/path-probe').exists()


def test_toolchain_path_recovers_cargo_from_the_standard_locations(tmp_path, monkeypatch):
    """A systemd unit starts without ~/.cargo/bin; the gate must find a stub there
    instead of refusing, and leave a working PATH alone."""
    stub = tmp_path / '.cargo/bin'
    stub.mkdir(parents=True)
    for tool in gate.TOOLCHAIN:
        (stub / tool).write_text('#!/bin/sh\n')
        (stub / tool).chmod(0o755)
    path, used = gate.toolchain_path({'HOME': str(tmp_path), 'PATH': ''})
    assert used == str(stub)
    assert path.split(os.pathsep)[0] == str(stub)
    assert shutil.which('cargo', path=path) == str(stub / 'cargo')
    assert shutil.which('rustc', path=path) == str(stub / 'rustc')
    # A working PATH is returned untouched, whatever the standard locations hold.
    path, used = gate.toolchain_path({'HOME': str(tmp_path), 'PATH': str(stub)})
    assert (path, used) == (str(stub), None)
    # $CARGO_HOME wins over ~/.cargo, which still comes before the persistent home.
    cargo_home = tmp_path / 'cargo-home'
    (cargo_home / 'bin').mkdir(parents=True)
    for tool in gate.TOOLCHAIN:
        (cargo_home / 'bin' / tool).write_text('#!/bin/sh\n')
        (cargo_home / 'bin' / tool).chmod(0o755)
    path, used = gate.toolchain_path({'HOME': str(tmp_path), 'CARGO_HOME': str(cargo_home), 'PATH': ''})
    assert used == str(cargo_home / 'bin') and path.split(os.pathsep)[0] == str(cargo_home / 'bin')
    assert path.split(os.pathsep)[1] == str(stub)
    # Homebrew's prefix and the toolchain rustup resolves follow those three.
    brew, rustup_bin = tmp_path / 'homebrew/bin', tmp_path / 'rustup/toolchains/1.99.1/bin'
    for directory in (brew, rustup_bin):
        directory.mkdir(parents=True)
        for tool in gate.TOOLCHAIN:
            (directory / tool).write_text('#!/bin/sh\n')
            (directory / tool).chmod(0o755)
    empty = {'HOME': str(tmp_path / 'empty'), 'PATH': '/nonexistent'}
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', brew)
    path, used = gate.toolchain_path(empty)
    assert used == str(brew) and path.split(os.pathsep)[0] == str(brew)
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    monkeypatch.setattr(gate, 'rustup_toolchain_bin', lambda root=gate.RUSTUP_HOME, env=None: rustup_bin)
    path, used = gate.toolchain_path(empty)
    assert used == str(rustup_bin) and path.split(os.pathsep)[0] == str(rustup_bin)
    # Nothing to add: unchanged and reported as not found, so main still refuses.
    monkeypatch.setattr(gate, 'rustup_toolchain_bin', lambda root=gate.RUSTUP_HOME, env=None: None)
    assert gate.toolchain_path({'HOME': str(tmp_path / 'empty'), 'PATH': '/nonexistent'}) == ('/nonexistent', None)


def test_rustup_toolchain_bin_asks_rustup_for_its_toolchain(tmp_path):
    toolchain = tmp_path / 'toolchains/1.99.1/bin'
    toolchain.mkdir(parents=True)
    cargo = toolchain / 'cargo'
    cargo.write_text('#!/bin/sh\n')
    cargo.chmod(0o755)
    root = tmp_path / 'rustup'
    (root / 'bin').mkdir(parents=True)
    rustup = root / 'bin/rustup'
    rustup.write_text(f'#!/bin/sh\n[ "$1" = which ] && echo {cargo}\n')
    rustup.chmod(0o755)
    assert gate.rustup_toolchain_bin(root=root, env={'PATH': ''}) == toolchain
    assert gate.rustup_toolchain_bin(root=tmp_path / 'absent') is None
    rustup.write_text('#!/bin/sh\nexit 1\n')
    assert gate.rustup_toolchain_bin(root=root, env={'PATH': ''}) is None
    rustup.write_text(f'#!/bin/sh\necho {tmp_path / "missing/cargo"}\n')
    assert gate.rustup_toolchain_bin(root=root, env={'PATH': ''}) is None


def test_cargo_passes_only_with_parsed_tests_and_no_failures(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 12 passed; 0 failed; 1 ignored; 0 measured\ntest result: ok. 3 passed; 0 failed; 0 ignored\n'
    _fake(monkeypatch, [(0, BUILD_OK), (0, ok)])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'pass' and result['passed'] == 15 and result['binaries'] == 2
    # Exit 0 but nothing ran (e.g. a wrapper that masked a missing lock): failed.
    _fake(monkeypatch, [(0, BUILD_OK), (0, 'fd: unbound variable\n')])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and 'no test summaries' in result['error']
    bad = ok + 'test a::b ... FAILED\ntest result: FAILED. 4 passed; 1 failed; 0 ignored\n'
    _fake(monkeypatch, [(0, BUILD_OK), (101, bad)])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and result['failing'] == ['a::b']
    _fake(monkeypatch, [(1, 'error[E0425]: cannot find value\nerror: could not compile\n')])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and 'E0425' in result['error']


@pytest.mark.parametrize('build', ['', 'error: compile failed\n',
                                   '{"reason":"build-finished","success":false}\n',
                                   BUILD_OK + '{"reason":"compiler-message","message":{"level":"error"}}\n'])
def test_masked_compile_failure_never_runs_stale_test_binaries(tmp_path, monkeypatch, build):
    (tmp_path / 'logs').mkdir()
    calls = _fake(monkeypatch, [(0, build), (0, 'test result: ok. 8 passed; 0 failed; 0 ignored\n')])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and not result['build_complete']
    assert len(calls) == 1 and '--message-format=json-render-diagnostics' in calls[0]
    calls = _fake(monkeypatch, [(0, build), (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])
    assert gate.benches(ROOT, tmp_path, ARGS, {})['status'] == 'failed'
    assert len(calls) == len(gate.BENCHES)


def test_zero_exit_does_not_mask_test_failure_counts(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    _fake(monkeypatch, [(0, BUILD_OK), (0, 'test a::b ... FAILED\n'
                                             'test result: FAILED. 8 passed; 1 failed; 0 ignored\n')])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and result['failing'] == ['a::b']


@pytest.mark.parametrize('problem', ['timeout', 'missing-summary', 'moved', 'base-empty', 'shared-test'])
def test_base_comparison_does_not_mask_infrastructure_failures(tmp_path, monkeypatch, problem):
    suite = dict(suite='cargo', status='pass', passed=8, failed=0, failing=[], exit=0)
    head = dict(head='a', suites=[dict(suite)], status='pass', dirty=False, moved=False)
    base = dict(head='b', suites=[dict(suite)], status='pass', dirty=False, moved=False)
    if problem == 'timeout':
        head['suites'][0].update(status='failed', exit=124)
    elif problem == 'missing-summary':
        head['suites'][0].update(status='failed')
    elif problem == 'moved':
        head['moved'] = True
    elif problem == 'base-empty':
        base['suites'][0].update(status='failed', passed=0)
    else:
        for side in (head, base):
            side['suites'][0].update(status='failed', failed=1, failing=['a::b'], exit=101)
    monkeypatch.setattr(gate, 'gate', lambda source, *a, **k: head if source == ROOT else base)
    monkeypatch.setattr(gate, 'checked', lambda *a, **k: '')
    args = SimpleNamespace(task='test', source=ROOT, base='base', skip_live_planners=False, cargo=True)
    code = gate.run_gate(args, tmp_path)
    assert code == (0 if problem == 'shared-test' else 1)


def test_child_shell_preserves_errexit_inside_agent_and_list(tmp_path):
    script = tmp_path / 'gate.sh'
    script.write_text('set -euo pipefail\nfalse\nprintf false-green\\n\n')
    result = subprocess.run(['bash', '-c', 'true && eval \'bash "$1"\' && echo green', '_', str(script)],
                            text=True, capture_output=True)
    assert result.returncode != 0 and not result.stdout


def test_live_planner_skip_is_explicit_and_recorded(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**{**vars(ARGS), 'skip_live_planners': True}), {})
    test_cmd = calls[1]
    assert test_cmd[-1] == '--exact' and test_cmd.count('--skip') == len(set(gate.FULL_TESTS) | set(gate.LIVE_PLANNERS) | set(gate.MERGE_INSTALLED_PLANNERS))
    assert result['skipped_live_planners'] == list((*gate.LIVE_PLANNERS, *gate.INSTALLED_PLANNERS, *gate.MERGE_INSTALLED_PLANNERS))
    record = {'task': 't', 'verdict': 'pass', 'head': 'a' * 40, 'dirty': False, 'suites': [result]}
    assert 'live planner tests skipped' in gate.render(record)


@pytest.mark.parametrize('full', [False, True])
@pytest.mark.parametrize('nextest', [False, True])
def test_default_and_full_select_the_same_named_tests_in_both_runners(tmp_path, monkeypatch, full, nextest):
    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 1 passed; 0 failed; 0 ignored\n'
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, ok), (0, ok)])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(1, 0, 0)], []))
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=full), {})
    assert result['status'] == 'pass' and result['full'] == full
    assert result['skipped_full_tests'] == ([] if full else list(gate.FULL_TESTS))
    assert result['skipped_live_planners'] == []
    command = calls[1]
    if nextest:
        assert command[command.index('--profile') + 1] == ('cpu-gate-full' if full else 'cpu-gate')
        assert ('-E' in command) != full
        if not full:
            assert command[command.index('-E') + 1] == ' & '.join(f'not test(={name})' for name in gate.FULL_TESTS)
    else:
        assert command.count('--skip') == (0 if full else len(gate.FULL_TESTS))
        if not full:
            assert command[-1] == '--exact'
            assert command[command.index('--') + 1:-1:2] == ['--skip'] * len(gate.FULL_TESTS)
            assert command[command.index('--') + 2:-1:2] == list(gate.FULL_TESTS)
    record = {'task': 't', 'verdict': 'pass', 'head': 'a' * 40, 'dirty': False, 'suites': [result]}
    assert ('merge gate (use --full for releases)' in gate.render(record)) != full
    assert len(gate.FULL_TESTS) == len(set(gate.FULL_TESTS))
    for name in gate.INSTALLED_PLANNERS:
        assert name in gate.FULL_TESTS
    assert not set(gate.MERGE_INSTALLED_PLANNERS).intersection(gate.FULL_TESTS)


@pytest.mark.parametrize('nextest', [False, True])
@pytest.mark.parametrize('installed', [False, True])
def test_full_gate_runs_installed_planners_without_inventory_prechecks(tmp_path, monkeypatch, nextest, installed):
    (tmp_path / 'logs').mkdir()
    hf_home, programs = tmp_path / 'hf', tmp_path / 'PROGRAMS.json'
    if installed:
        hf_home.mkdir()
        programs.write_text('{"programs":[]}')
    summary = ('test result: ok. 3 passed; 0 failed; 0 ignored\n' if installed else
               ''.join(f'test {name} ... FAILED\nrequired input missing\n' for name in gate.INSTALLED_PLANNERS)
               + 'test result: FAILED. 0 passed; 3 failed; 0 ignored\n')
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0 if installed else 101, summary),
                              (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report:
            ([(3, 0, 0)], []) if installed else ([(0, 3, 0)], list(gate.INSTALLED_PLANNERS)))
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=True), {
        'CUTEAFD_DEPLOYMENT_TEST_HF_HOME': str(hf_home), 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(programs)})
    assert result['status'] == ('pass' if installed else 'failed')
    assert result['skipped_full_tests'] == result['skipped_live_planners'] == []
    assert set(result['failing']) == (set() if installed else set(gate.INSTALLED_PLANNERS))
    assert '--skip' not in calls[1] and '-E' not in calls[1]
    receipt = gate.render({'task': 't', 'verdict': result['status'], 'head': 'a' * 40,
                           'dirty': False, 'suites': [result]})
    assert 'planner tests skipped' not in receipt


@pytest.mark.parametrize('nextest', [False, True])
def test_failed_live_v4_provenance_is_not_reported_as_skipped(tmp_path, monkeypatch, nextest):
    (tmp_path / 'logs').mkdir()
    reason = ('stale V4 placement inputs: exported fork "125a8882" differs from tree '
              '"78cfee4e"; regenerate inputs')
    failed = ''.join(f'test {name} ... FAILED\n{reason}\n' for name in gate.LIVE_PLANNERS)
    failed += 'test result: FAILED. 8 passed; 4 failed; 0 ignored\n'
    calls = _fake(monkeypatch, [(0, BUILD_OK), (101, failed),
                                (0, 'test result: ok. 2 passed; 0 failed; 0 ignored\n')])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(8, 4, 0)], list(gate.LIVE_PLANNERS)))
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=True), {})
    assert result['status'] == 'failed' and result['failed'] == 4
    assert set(result['failing']) == set(gate.LIVE_PLANNERS)
    assert result['skipped_full_tests'] == result['skipped_live_planners'] == []
    assert result['error'] == '4 failed; placement inputs: stale-v4-placement-inputs'
    record = {'task': 't', 'verdict': 'failed', 'head': 'a' * 40, 'dirty': False, 'suites': [result]}
    receipt = gate.render(record)
    assert '| cargo | failed |' in receipt and 'stale-v4-placement-inputs' in receipt
    assert reason not in receipt and '125a8882' not in receipt
    assert 'live planner tests skipped' not in receipt
    assert 'default tier' not in receipt and 'full tier' in receipt
    assert 'installed-checkpoint planner tests skipped' not in receipt
    for name in gate.LIVE_PLANNERS:
        assert name not in ' '.join(calls[1])


@pytest.mark.parametrize('full', [False, True])
@pytest.mark.parametrize('inventory', ['home', 'hf-home', 'override'])
@pytest.mark.parametrize('programs_override', [False, True])
def test_installed_deployment_inventory_is_enabled_for_both_tiers(tmp_path, monkeypatch, full, inventory, programs_override):
    (tmp_path / 'logs').mkdir()
    calls = []
    def run_logged(cmd, path, env, cwd, timeout):
        calls.append(dict(env))
        Path(path).write_text(BUILD_OK if len(calls) == 1 else
                              'test result: ok. 1 passed; 0 failed; 0 ignored\n')
        return 0, 1.
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    monkeypatch.setattr(gate, 'checked', lambda cmd, **kwargs: '')
    env = {'HOME': str(tmp_path)}
    expected = str(tmp_path / '.cache/huggingface')
    if inventory in ('hf-home', 'override'):
        env['HF_HOME'] = expected = str(tmp_path / 'hf-home')
    if inventory == 'override':
        env['CUTEAFD_DEPLOYMENT_TEST_HF_HOME'] = expected = str(tmp_path / 'selected-inventory')
    if programs_override:
        env['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] = str(tmp_path / 'PROGRAMS.json')
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=full), env)
    assert result['status'] == 'pass'
    assert calls[1].get('CUTEAFD_DEPLOYMENT_TEST_HF_HOME') == expected
    manifest = env.get('CUTEAFD_DEPLOYMENT_TEST_PROGRAMS',
                       str(tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds/placement-inputs/current/share/PROGRAMS.json'))
    assert all(call['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] == manifest for call in calls)
    assert result['deployment_test_programs'] == manifest
    assert calls[1].get('CUTEAFD_TEST_PYTHON') == '/gate-venv/bin/python'
    assert 'CUTEAFD_TEST_PYTHON' not in env
    assert ('CUTEAFD_DEPLOYMENT_TEST_HF_HOME' in env) == (inventory == 'override')


def test_full_tier_adds_only_its_missing_profile_for_an_older_base(tmp_path, monkeypatch):
    source = tmp_path / 'base'
    profile = source / 'rust/.config/nextest.toml'
    profile.parent.mkdir(parents=True)
    profile.write_text('[profile.cpu-gate]\nretries = 0\n[profile.cpu-gate.junit]\npath = "junit.xml"\n')
    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 1 passed; 0 failed; 0 ignored\n'
    _fake(monkeypatch, [(0, BUILD_OK), (0, ok), (0, ok)])
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(1, 0, 0)], []))
    result = gate.cargo(source, tmp_path, SimpleNamespace(**vars(ARGS), full=True), {})
    assert result['status'] == 'pass'
    import tomllib
    config = tomllib.loads((gate.private_logs(tmp_path) / 'nextest.toml').read_text())
    assert set(config['profile']) == {'cpu-gate', 'cpu-gate-full'}
    assert config['profile']['cpu-gate-full']['junit']['report-skipped'] == 'all'


def test_scripts_parse_failing_ids_and_empty_runs(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/usr/bin/python3'))
    # An id counts once pytest lists it (review #450), so the fake also answers --collect-only.
    module = 'scripts/tests/test_cpu_gate.py'
    calls = _fake(monkeypatch, [(1, f'FAILED {module}::test_y - assert 0\n=== 1 failed, 20 passed, 2 skipped in 3.10s ===\n'),
                                (0, f'{module}::test_x\n{module}::test_y\n2 tests collected in 0.01s\n')])
    result = gate.scripts(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and result['failing'] == [f'{module}::test_y'] and result['ids_certain']
    assert (result['passed'], result['failed'], result['skipped']) == (20, 1, 2)
    assert '--collect-only' in calls[1] and calls[1][-1] == module
    _fake(monkeypatch, [(0, '808 passed in 100.00s\n')])
    assert gate.scripts(ROOT, tmp_path, ARGS, {})['status'] == 'pass'
    _fake(monkeypatch, [(5, 'no tests ran in 0.01s\n')])
    assert gate.scripts(ROOT, tmp_path, ARGS, {})['status'] == 'failed'


def test_build_slot_refuses_unknown_resource(tmp_path):
    result = subprocess.run(
        [gate.HWLOCK.peerswarm_bin(), '--root', str(ROOT), 'resource', 'exec', '--locks', 'nonexistent', '--', 'true'],
        capture_output=True, text=True,
        env={**os.environ, 'PEERSWARM_STATE_DIR': str(tmp_path / 'ps-state')},
    )
    assert result.returncode != 0 and 'unknown resource' in result.stderr
    result = subprocess.run(
        gate.HWLOCK.exec_argv(['build'], ['true'], wait=5, owner='test-build-slot'),
        capture_output=True, text=True,
        env={**os.environ, 'PEERSWARM_STATE_DIR': str(tmp_path / 'ps-state')},
    )
    assert result.returncode == 0 and (tmp_path / 'ps-state/work/peerswarm.db').is_file()


def test_benches_record_medians_and_fail_on_a_bound_or_an_empty_run(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    ran = ('C16 block 7 + copy 32, medians: round 37.1 us, plan 9.7 us, shape 12.6 us, observe 14.8 us\n'
           'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n')
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, ran)])
    envs = []
    original = gate.run_logged
    def run_logged(cmd, log_path, env, cwd, timeout):
        envs.append(env)
        return original(cmd, log_path, env, cwd, timeout)
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    result = gate.benches(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'pass' and result['passed'] == 1
    assert result['medians']['draft_history_bench'] == {'round': 37.1, 'plan': 9.7, 'shape': 12.6, 'observe': 14.8}
    assert '--release' in calls[0] and '--ignored' in calls[1]
    assert envs[1]['CUTEAFD_POLICY_BENCH_MAX_US'] == '1200'
    record = {'task': 't', 'verdict': 'pass', 'head': 'a' * 40, 'dirty': False, 'suites': [result]}
    assert 'round 37 us' in gate.render(record)
    over = 'medians: round 1500.0 us, plan 500.0 us, shape 500.0 us, observe 500.0 us\nround median 1500.0 us exceeds 1200 us\n' \
           'test result: FAILED. 0 passed; 1 failed; 0 ignored\n'
    _fake(monkeypatch, [(0, BUILD_OK), (101, over)])
    result = gate.benches(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and result['failing'] == ['draft_history_bench']
    assert result['medians']['draft_history_bench']['round'] == 1500.
    _fake(monkeypatch, [(0, BUILD_OK), (0, 'running 0 tests\n')])
    assert gate.benches(ROOT, tmp_path, ARGS, {})['status'] == 'failed'


def test_benches_flag_runs_only_the_bench_suite(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(gate, 'prepare', lambda source, root, owned=False: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'abc' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'build_cargo', lambda *a, **k: pytest.fail('cargo built'))
    monkeypatch.setattr(gate, 'run_cargo_tests', lambda *a, **k: pytest.fail('cargo ran'))
    monkeypatch.setattr(gate, 'scripts', lambda *a, **k: pytest.fail('scripts ran'))
    monkeypatch.setattr(gate, 'build_benches', lambda *a, **k: (seen.append('benches:build') or {'stub': True}, None))
    monkeypatch.setattr(gate, 'run_benches_tests',
                        lambda *a, **k: seen.append('benches:run') or {'suite': 'benches', 'status': 'pass'})
    args = SimpleNamespace(**{**vars(ARGS), 'cargo': False, 'scripts': False, 'benches': True})
    assert gate.gate(ROOT, tmp_path, args)['status'] == 'pass' and seen == ['benches:build', 'benches:run']


def _git(cwd, *args):
    subprocess.run(['git', '-C', str(cwd), *args], check=True, capture_output=True,
                   env={**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't',
                        'GIT_COMMITTER_EMAIL': 't@t', 'GIT_ALLOW_PROTOCOL': 'file'})


def test_pin_changes_refuses_an_uncommitted_submodule_bump(tmp_path):

    sub = tmp_path / 'sub'
    sub.mkdir()
    _git(sub, 'init', '-q')
    (sub / 'f').write_text('1')
    _git(sub, 'add', 'f')
    _git(sub, 'commit', '-qm', 'one')
    top = tmp_path / 'top'
    top.mkdir()
    _git(top, 'init', '-q')
    _git(top, '-c', 'protocol.file.allow=always', 'submodule', 'add', '-q', str(sub), 'third_party/sub')
    _git(top, 'commit', '-qm', 'pin')
    assert gate.pin_changes(top) == []
    # Edits inside the submodule with the same commit are not a pin change.
    (top / 'third_party/sub/f').write_text('dirty')
    assert gate.pin_changes(top) == []
    _git(top / 'third_party/sub', 'checkout', '-q', 'f')
    # A checked-out newer commit (unstaged) and a staged bump are both refused.
    (top / 'third_party/sub/f').write_text('2')
    _git(top / 'third_party/sub', 'commit', '-qam', 'two')
    assert gate.pin_changes(top) == ['third_party/sub']
    _git(top, 'add', 'third_party/sub')
    assert gate.pin_changes(top) == ['third_party/sub']
    _git(top, 'commit', '-qm', 'bump')
    assert gate.pin_changes(top) == []


def test_prepare_refuses_a_moved_pin_only_in_the_gated_source(tmp_path, monkeypatch):
    """The --base worktree is the gate's own: re-detached at each base, its submodule still
    sits at the previous base's pin, which `submodule update` then fixes. Refusing there broke
    every second --base run; the gated source is still checked."""
    monkeypatch.setattr(gate, 'pin_changes', lambda source: ['third_party/sparkinfer'])
    calls = []
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: calls.append(cmd) or '')
    with pytest.raises(SystemExit, match='submodule pins differ'):
        gate.prepare(tmp_path, tmp_path / 'head')
    gate.prepare(tmp_path, tmp_path / 'base', owned=True)
    assert any('submodule' in cmd for cmd in calls)


def test_gate_records_the_starting_head_and_fails_when_it_moves(tmp_path, monkeypatch):
    """A checkout that changes while the gate runs must not be credited with its tests."""
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda source, root, owned=False: None)
    heads = iter(['aaaa', 'bbbb'])
    def checked(cmd, **k):
        return next(heads) + '\n' if 'rev-parse' in cmd else ''
    monkeypatch.setattr(gate, 'checked', checked)
    monkeypatch.setattr(gate, 'scripts', lambda *a: {'suite': 'scripts', 'status': 'pass'})
    args = SimpleNamespace(cargo=False, scripts=True, benches=False)
    record = gate.gate(ROOT, tmp_path, args)
    assert record['head'] == 'aaaa' and record['moved'] and record['status'] == 'failed'


def test_nextest_machine_report_includes_crashes_and_skips(tmp_path):
    report = tmp_path / 'junit.xml'
    report.write_text('''<testsuites><testsuite name="crate">
      <testcase name="ok"/><testcase name="bad"><failure/></testcase>
      <testcase name="crash"><error/></testcase><testcase name="ignored"><skipped/></testcase>
    </testsuite></testsuites>''')
    assert gate.parse_nextest(report) == ([(1, 2, 1)], ['bad', 'crash'])
    assert gate.parse_nextest(tmp_path / 'missing') == ([], [])
    report.write_text('<testsuites>')
    assert gate.parse_nextest(report) == ([], [])


def test_worker_budget_reaches_both_runners(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])
    envs = []
    run_logged = gate.run_logged
    def capture_env(cmd, path, env, cwd, timeout):
        envs.append(env)
        return run_logged(cmd, path, env, cwd, timeout)
    monkeypatch.setattr(gate, 'run_logged', capture_env)
    gate.cargo(ROOT, tmp_path, ARGS, {})
    assert all(env['CARGO_BUILD_JOBS'] == env['RUST_TEST_THREADS'] == '4' for env in envs)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/usr/bin/python3'))
    calls = _fake(monkeypatch, [(0, '1 passed in 1.00s\n')])
    gate.scripts(ROOT, tmp_path, ARGS, {})
    assert calls[0][calls[0].index('-n', 3) + 1] == '4'


@pytest.mark.parametrize('skip', [False, True])
def test_every_rust_test_run_gets_the_gate_python(tmp_path, monkeypatch, skip):
    (tmp_path / 'logs').mkdir()
    _fake(monkeypatch, [(0, BUILD_OK), (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])
    run_logged, envs = gate.run_logged, []
    monkeypatch.setattr(gate, 'run_logged', lambda cmd, path, env, cwd, timeout:
                        envs.append(env) or run_logged(cmd, path, env, cwd, timeout))
    args = SimpleNamespace(**{**vars(ARGS), 'skip_live_planners': skip})
    assert gate.cargo(ROOT, tmp_path, args, {})['status'] == 'pass'
    assert envs[1]['CUTEAFD_TEST_PYTHON'] == '/gate-venv/bin/python' and 'CUTEAFD_TEST_PYTHON' not in envs[0]


def test_slow_runs_only_explicit_cpu_tests(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 1 passed; 0 failed; 0 ignored\n'
    slow_crates = tuple(dict.fromkeys(crate for crate, _ in gate.SLOW_TESTS))
    calls = _fake(monkeypatch, [
        (0, BUILD_OK),
        *[(0, BUILD_OK)] * len(slow_crates),
        (0, ok),
        *[(0, ok)] * len(gate.SLOW_TESTS),
    ])
    args = SimpleNamespace(**vars(ARGS), slow=True)
    result = gate.cargo(ROOT, tmp_path, args, {})
    assert result['status'] == 'pass'
    assert len(calls) == 2 + len(slow_crates) + len(gate.SLOW_TESTS)
    for call, crate in zip(calls[1:1 + len(slow_crates)], slow_crates):
        assert '-p' in call and call[call.index('-p') + 1] == crate and '--no-run' in call
    assert all('--ignored' in call and '--include-ignored' not in call for call in calls[2 + len(slow_crates):])


def test_suites_overlap_without_changing_receipt_order(tmp_path, monkeypatch):
    import threading
    barrier = threading.Barrier(2, timeout=5)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'abc' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    def run(name):
        barrier.wait()
        return {'suite': name, 'status': 'pass'}
    monkeypatch.setattr(gate, 'build_cargo', lambda *a, **k: ({'stub': True}, None))
    monkeypatch.setattr(gate, 'run_cargo_tests', lambda *a, **k: run('cargo'))
    monkeypatch.setattr(gate, 'scripts', lambda *a: run('scripts'))
    args = SimpleNamespace(cargo=True, scripts=True, benches=False)
    assert [s['suite'] for s in gate.gate(ROOT, tmp_path, args)['suites']] == ['cargo', 'scripts']


def test_missing_nextest_report_cannot_be_masked_by_passing_doctests(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, BUILD_OK), (0, 'test result: ok. 2 passed; 0 failed; 0 ignored\n')])
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert calls[1][4:6] == ['nextest', 'run']
    config = gate.private_logs(tmp_path) / 'nextest.toml'  # this run's own (review #450)
    assert str(gate.private_logs(tmp_path) / 'nextest') in config.read_text()
    assert calls[1][calls[1].index('--config-file') + 1] == str(config)
    assert result['status'] == 'failed' and result['exit'] != 0


def test_launcher_inputs_link_readonly_files_but_copy_mutable_tree_files(tmp_path, monkeypatch):
    import launcher_sandbox
    source, cache, clone = (tmp_path / name for name in ('source', 'cache', 'clone'))
    source.mkdir()
    cache.mkdir()
    (source / 'readonly.py').write_text('original')
    (source / 'mutable.sh').write_text('original')
    with monkeypatch.context() as patch:
        patch.setattr(launcher_sandbox, '_ROOT', cache)
        patch.setattr(launcher_sandbox, '_TEMPLATES', {})
        launcher_sandbox.copy_tree(source, clone)
        other = tmp_path / 'other'
        launcher_sandbox.copy_tree(source, other)
        assert (clone / 'readonly.py').stat().st_ino == (other / 'readonly.py').stat().st_ino
        (clone / 'mutable.sh').write_text('edited')
        assert (other / 'mutable.sh').read_text() == (source / 'mutable.sh').read_text() == 'original'
        launcher_sandbox.copy_input(source / 'readonly.py', tmp_path / 'input')
        assert (tmp_path / 'input').stat().st_ino != (source / 'readonly.py').stat().st_ino


def test_scratch_report_groups_by_test_and_stem(tmp_path):
    tmp = tmp_path / 'tmp'
    for worker, repeat in (('popen-gw0', 0), ('popen-gw3', 1)):
        path = tmp / 'pytest' / worker / f'test_big_fixture{repeat}' / 'blob'
        path.parent.mkdir(parents=True)
        path.write_bytes(b'x' * (1 << 20))
    (tmp / 'pytest/popen-gw1/test_small0').mkdir(parents=True)
    (tmp / 'pytest/popen-gw1/test_small0/a').write_bytes(b'x' * 4096)
    for pid in (11, 12):
        (tmp / f'cuteafd-fabric-{pid}').mkdir(parents=True)
        (tmp / f'cuteafd-fabric-{pid}/f').write_bytes(b'x' * 65536)
    (tmp / 'tmpab12cd34').write_bytes(b'x' * 8192)
    rows = gate.scratch_usage(tmp, top=3)
    assert [row['name'] for row in rows] == ['pytest:test_big_fixture', 'cuteafd-fabric', 'tmp*']
    assert rows[0]['bytes'] >= 2 << 20
    assert gate.scratch_usage(tmp_path / 'missing') == []
    text = gate.render({'task': 't', 'verdict': 'pass', 'head': 'a' * 40, 'dirty': False, 'suites': [], 'scratch': rows})
    assert 'Largest scratch consumers' in text and 'pytest:test_big_fixture' in text


def _scratch_tree(root):
    for side in ('head', 'base'):
        for name in (*gate.SCRATCH, *gate.PRIMARY_TARGETS,
                     'target-cpu-gate-kache-deadbeef1234', 'target-cpu-gate-release-plain-cafebabe5678'):
            (root / side / name / 'deep').mkdir(parents=True)
            (root / side / name / 'deep/file').write_text('x')
        for primary in gate.PRIMARY_TARGETS:
            (root / side / f'.{primary}.lock').write_text('')
        (root / side / 'logs').mkdir()
        (root / side / 'logs/pytest.log').write_text('kept')
    (root / 'head/tmp/deep').chmod(0o500)  # tests leave read-only directories behind


@pytest.mark.parametrize('keep, outcome', [(False, 'pass'), (False, 'raise'), (True, 'pass')])
def test_scratch_is_removed_on_every_exit_unless_kept(tmp_path, monkeypatch, keep, outcome):
    root = tmp_path / 'builds/task'
    _scratch_tree(root)
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(gate, 'gate_lease', lambda: gate.nullcontext(None))

    def run_gate(args, root):
        if outcome == 'raise':
            raise KeyboardInterrupt('signal 15')
        return 0
    monkeypatch.setattr(gate, 'run_gate', run_gate)
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'task'] + (['--keep'] if keep else []))
    if outcome == 'raise':
        assert gate.main() in (130, 143)
        assert json.loads((root / 'cpu-gate.json').read_text())['verdict'] == 'terminated'
    else:
        assert gate.main() == 0
    for side in ('head', 'base'):
        assert (root / side / 'logs/pytest.log').read_text() == 'kept'
        for name in (*gate.SCRATCH, 'target-cpu-gate-kache-deadbeef1234', 'target-cpu-gate-release-plain-cafebabe5678'):
            assert (root / side / name).exists() == keep
        for primary in gate.PRIMARY_TARGETS:
            assert (root / side / primary / 'deep/file').read_text() == 'x'
            assert (root / side / f'.{primary}.lock').is_file()
    if keep:
        (root / 'head/tmp/deep').chmod(0o700)  # let pytest's basetemp cleanup remove it


def test_primary_target_reused_and_preserved_across_sequential_runs(tmp_path, monkeypatch):
    """Sequential retries on the same --task reuse deterministic primary targets and preserve artifacts."""
    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 2 passed; 0 failed; 0 ignored\n'
    bench_ok = ('medians: round 37.1 us, plan 9.7 us, shape 12.6 us, observe 14.8 us\n'
                'test result: ok. 1 passed; 0 failed; 0 ignored\n')

    for mode, extra_env in (('plain', {}), ('kache', {'CUTEAFD_KACHE_ACTIVE': '/bin/true'})):
        seen_targets = []
        outputs = [(0, BUILD_OK), (0, ok), (1, 'error[E0425]: boom\n'), (0, BUILD_OK), (0, ok)]

        def run_logged(cmd, log_path, env, cwd, timeout):
            code, text = outputs[len(seen_targets)]
            target = Path(env['CARGO_TARGET_DIR'])
            seen_targets.append(target)
            marker = target / 'incremental-marker.rlib'
            marker.write_text((marker.read_text() if marker.exists() else '') + '1')
            Path(log_path).write_text(text)
            return code, 1.0

        monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, e=extra_env: {**env, **e})
        monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
        monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
        monkeypatch.setattr(gate, 'run_logged', run_logged)
        monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
        monkeypatch.setattr(gate, 'checked', lambda cmd, **k: '')

        r1 = gate.cargo(ROOT, tmp_path, ARGS, {})
        r2 = gate.cargo(ROOT, tmp_path, ARGS, {})
        r3 = gate.cargo(ROOT, tmp_path, ARGS, {})
        expected = tmp_path / f'target-cpu-gate-{mode}'
        assert r1['status'] == 'pass' and r2['status'] == 'failed' and r3['status'] == 'pass'
        assert seen_targets == [expected] * 5
        assert r1['compiler_cache']['target'] == r3['compiler_cache']['target'] == str(expected)
        assert (expected / 'incremental-marker.rlib').read_text() == '11111'
        assert (tmp_path / f'.target-cpu-gate-{mode}.lock').is_file()

        # Release benches also reuse their deterministic per-mode primary target.
        bench_targets = []
        bench_outputs = [(0, BUILD_OK), (0, bench_ok), (0, BUILD_OK), (0, bench_ok)]

        def bench_run_logged(cmd, log_path, env, cwd, timeout):
            code, text = bench_outputs[len(bench_targets)]
            bench_targets.append(Path(env['CARGO_TARGET_DIR']))
            Path(log_path).write_text(text)
            return code, 1.0

        monkeypatch.setattr(gate, 'run_logged', bench_run_logged)
        b1 = gate.benches(ROOT, tmp_path, ARGS, {})
        b2 = gate.benches(ROOT, tmp_path, ARGS, {})
        expected_rel = tmp_path / f'target-cpu-gate-release-{mode}'
        assert b1['status'] == 'pass' and b2['status'] == 'pass'
        assert bench_targets == [expected_rel] * 4
        assert expected_rel.is_dir()


def test_kache_and_plain_targets_are_strictly_separated(tmp_path, monkeypatch):
    """Holding the kache primary flock never blocks or mixes with a plain build on the same --task."""
    import fcntl as _fcntl

    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 1 passed; 0 failed; 0 ignored\n'
    kache_primary = tmp_path / 'target-cpu-gate-kache'
    kache_primary.mkdir()
    (kache_primary / 'ro-kache-blob.rlib').write_text('kache')
    (kache_primary / 'ro-kache-blob.rlib').chmod(0o444)

    kache_lock = tmp_path / '.target-cpu-gate-kache.lock'
    fd = os.open(kache_lock, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        seen = []

        def run_logged(cmd, log_path, env, cwd, timeout):
            seen.append(Path(env['CARGO_TARGET_DIR']))
            Path(log_path).write_text(BUILD_OK if len(seen) == 1 else ok)
            return 0, 1.0

        monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
        monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
        monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
        monkeypatch.setattr(gate, 'run_logged', run_logged)
        monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
        monkeypatch.setattr(gate, 'checked', lambda cmd, **k: '')

        result = gate.cargo(ROOT, tmp_path, ARGS, {})
        assert result['status'] == 'pass'
        assert seen == [tmp_path / 'target-cpu-gate-plain'] * 2
        assert (tmp_path / 'target-cpu-gate-plain').is_dir()
        assert (kache_primary / 'ro-kache-blob.rlib').read_text() == 'kache'
        assert not (kache_primary / 'ro-kache-blob.rlib').is_symlink()
        assert not list(kache_primary.glob('*.lock'))
    finally:
        (kache_primary / 'ro-kache-blob.rlib').chmod(0o644)
        os.close(fd)


def test_primary_target_flock_contention_uses_overflow_and_cleans_up_on_exit(tmp_path, monkeypatch, capsys):
    """Contention on primary flock falls back to -{run_id}, cleans overflow on pass/error, and recovers on death."""
    (tmp_path / 'logs').mkdir()
    ok = 'test result: ok. 1 passed; 0 failed; 0 ignored\n'
    primary = tmp_path / 'target-cpu-gate-kache'
    primary.mkdir()
    (primary / 'keep.rlib').write_text('primary')
    lock_path = tmp_path / '.target-cpu-gate-kache.lock'
    ready_path = tmp_path / 'holder-ready'

    # Hold the primary flock in a real child subprocess so we verify cross-process flock + kernel release on SIGKILL.
    holder = subprocess.Popen(
        [sys.executable, '-c',
         'import fcntl, os, pathlib, sys, time\n'
         'fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n'
         'fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
         'pathlib.Path(sys.argv[2]).write_text("ready")\n'
         'time.sleep(60)\n',
         str(lock_path), str(ready_path)],
    )
    try:
        deadline = time.monotonic() + 10
        while not ready_path.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.01)

        monkeypatch.setattr(gate, 'compiler_cache_env',
                            lambda source, root, env: {**env, 'CUTEAFD_KACHE_ACTIVE': '/bin/true'})
        monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
        monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
        monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
        monkeypatch.setattr(gate, 'checked', lambda cmd, **k: '')

        # 1. Clean pass under contention: uses overflow -{run_id}, deletes overflow + its lock on exit, keeps primary.
        seen_pass = []

        def run_pass(cmd, log_path, env, cwd, timeout):
            target = Path(env['CARGO_TARGET_DIR'])
            seen_pass.append(target)
            (target / 'artifact.o').write_text('overflow')
            Path(log_path).write_text(BUILD_OK if len(seen_pass) == 1 else ok)
            return 0, 1.0

        monkeypatch.setattr(gate, 'run_logged', run_pass)
        r_pass = gate.cargo(ROOT, tmp_path, ARGS, {})
        assert r_pass['status'] == 'pass'
        overflow_pass = seen_pass[0]
        assert overflow_pass.name.startswith('target-cpu-gate-kache-') and overflow_pass != primary
        assert seen_pass == [overflow_pass, overflow_pass]
        assert not overflow_pass.exists(), 'overflow target must be removed on clean exit'
        assert not (tmp_path / f'.{overflow_pass.name}.lock').exists()
        assert (primary / 'keep.rlib').read_text() == 'primary'
        assert 'using overflow target' in capsys.readouterr().err

        # 2. Exception/error exit under contention: STILL deletes overflow target and preserves primary.
        seen_err = []

        def run_boom(cmd, log_path, env, cwd, timeout):
            target = Path(env['CARGO_TARGET_DIR'])
            seen_err.append(target)
            (target / 'partial.o').write_text('boom')
            raise RuntimeError('simulated compile crash')

        monkeypatch.setattr(gate, 'run_logged', run_boom)
        with pytest.raises(RuntimeError, match='simulated compile crash'):
            gate.cargo(ROOT, tmp_path, ARGS, {})
        overflow_err = seen_err[0]
        assert overflow_err.name.startswith('target-cpu-gate-kache-') and overflow_err != primary
        assert not overflow_err.exists(), 'overflow target must be removed on error exit'
        assert not (tmp_path / f'.{overflow_err.name}.lock').exists()
        assert (primary / 'keep.rlib').read_text() == 'primary'

        # 3. With keep=True under contention: overflow target is marked kept and its lock stays (unlocked).
        seen_keep = []

        def run_keep(cmd, log_path, env, cwd, timeout):
            target = Path(env['CARGO_TARGET_DIR'])
            seen_keep.append(target)
            (target / 'inspect.o').write_text('kept')
            Path(log_path).write_text(BUILD_OK if len(seen_keep) == 1 else ok)
            return 0, 1.0

        monkeypatch.setattr(gate, 'run_logged', run_keep)
        assert gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), keep=True), {})['status'] == 'pass'
        kept_overflow = seen_keep[0]
        kept_lock = tmp_path / f'.{kept_overflow.name}.lock'
        assert (kept_overflow / 'inspect.o').read_text() == 'kept'
        assert (kept_overflow / gate.KEPT_MARKER_NAME).is_file()
        assert kept_lock.is_file()
        # Lock is released cleanly (unlocked), and clean_scratch honors .cpu-gate-kept.
        import fcntl as _fcntl
        probe_fd = os.open(kept_lock, os.O_RDONLY | os.O_CLOEXEC)
        try:
            _fcntl.flock(probe_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)
        assert gate._try_clean_overflow_target(kept_overflow) is False
        assert (kept_overflow / 'inspect.o').read_text() == 'kept'
        assert kept_lock.is_file()
    finally:
        holder.kill()
        holder.wait(timeout=5)

    # 4. After SIGKILL of the lock holder, OS kernel releases flock immediately: next run re-acquires primary.
    seen_after = []

    def run_after(cmd, log_path, env, cwd, timeout):
        seen_after.append(Path(env['CARGO_TARGET_DIR']))
        Path(log_path).write_text(BUILD_OK if len(seen_after) == 1 else ok)
        return 0, 1.0

    monkeypatch.setattr(gate, 'run_logged', run_after)
    assert gate.cargo(ROOT, tmp_path, ARGS, {})['status'] == 'pass'
    assert seen_after == [primary, primary]


def test_clean_scratch_skips_live_overflow_and_reclaims_dead_overflow(tmp_path):
    """clean_scratch removes tmp/ and dead overflows, skips live locked overflows, and preserves all primaries."""
    import fcntl as _fcntl

    root = tmp_path / 'task'
    head = root / 'head'
    (head / 'tmp/pytest').mkdir(parents=True)
    for primary in gate.PRIMARY_TARGETS:
        (head / primary / 'deps').mkdir(parents=True)
        (head / primary / 'deps/a.rlib').write_text('keep')

    live_overflow = head / 'target-cpu-gate-kache-live11112222'
    dead_overflow = head / 'target-cpu-gate-kache-dead33334444'
    legacy_overflow = head / 'target-cpu-gate-plain-old55556666'
    for d in (live_overflow, dead_overflow, legacy_overflow):
        (d / 'debug').mkdir(parents=True)
        (d / 'debug/x').write_text('x')

    dead_lock = head / f'.{dead_overflow.name}.lock'
    dead_lock.write_text('')  # unlocked -> dead/orphaned
    live_lock = head / f'.{live_overflow.name}.lock'
    fd = os.open(live_lock, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        removed = gate.clean_scratch(root)
        assert str(head / 'tmp') in removed
        assert str(dead_overflow) in removed
        assert str(legacy_overflow) in removed
        assert str(live_overflow) not in removed
        assert not (head / 'tmp').exists()
        assert not dead_overflow.exists() and not dead_lock.exists()
        assert not legacy_overflow.exists()
        assert (live_overflow / 'debug/x').read_text() == 'x'
        for primary in gate.PRIMARY_TARGETS:
            assert (head / primary / 'deps/a.rlib').read_text() == 'keep'
    finally:
        os.close(fd)


def test_clean_scratch_reclaims_unlocked_legacy_targets_and_preserves_locked(tmp_path):
    """Exact legacy target-cpu-gate and target-cpu-gate-release are cleaned when unlocked and preserved when locked."""
    import fcntl as _fcntl

    root = tmp_path / 'task'
    head, base = root / 'head', root / 'base'
    for side in (head, base):
        for primary in gate.PRIMARY_TARGETS:
            (side / primary / 'deps').mkdir(parents=True)
            (side / primary / 'deps/keep.rlib').write_text('primary')

    head_legacy = head / 'target-cpu-gate'
    head_legacy_rel = head / 'target-cpu-gate-release'
    base_legacy_locked = base / 'target-cpu-gate'
    base_legacy_rel_locked = base / 'target-cpu-gate-release'
    for d in (head_legacy, head_legacy_rel, base_legacy_locked, base_legacy_rel_locked):
        (d / 'debug').mkdir(parents=True)
        (d / 'debug/old.rlib').write_text('legacy')

    # Unlocked stale lock beside head_legacy_rel must be reclaimed along with the dir.
    head_rel_lock = head / '.target-cpu-gate-release.lock'
    head_rel_lock.write_text('')

    # Active locks on base legacy targets must protect them from cleanup.
    base_lock = base / '.target-cpu-gate.lock'
    base_rel_lock = base / '.target-cpu-gate-release.lock'
    fd_base = os.open(base_lock, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    fd_base_rel = os.open(base_rel_lock, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        _fcntl.flock(fd_base, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        _fcntl.flock(fd_base_rel, _fcntl.LOCK_EX | _fcntl.LOCK_NB)

        removed = gate.clean_scratch(root)
        assert str(head_legacy) in removed
        assert str(head_legacy_rel) in removed
        assert str(base_legacy_locked) not in removed
        assert str(base_legacy_rel_locked) not in removed
        assert not head_legacy.exists()
        assert not head_legacy_rel.exists() and not head_rel_lock.exists()
        assert (base_legacy_locked / 'debug/old.rlib').read_text() == 'legacy'
        assert (base_legacy_rel_locked / 'debug/old.rlib').read_text() == 'legacy'
        for side in (head, base):
            for primary in gate.PRIMARY_TARGETS:
                assert (side / primary / 'deps/keep.rlib').read_text() == 'primary'
    finally:
        os.close(fd_base)
        os.close(fd_base_rel)

    # Once locks are released, legacy targets on base are reclaimed too.
    removed_after = gate.clean_scratch(root)
    assert str(base_legacy_locked) in removed_after
    assert str(base_legacy_rel_locked) in removed_after
    assert not base_legacy_locked.exists() and not base_lock.exists()
    assert not base_legacy_rel_locked.exists() and not base_rel_lock.exists()
    for side in (head, base):
        for primary in gate.PRIMARY_TARGETS:
            assert (side / primary / 'deps/keep.rlib').read_text() == 'primary'


def test_concurrent_same_task_scratch_is_isolated_and_clean_exit_preserves_sibling(tmp_path, monkeypatch):
    """Concurrent invocations on the same --task get isolated tmp/run-<id> dirs and only clean their own."""
    import threading

    task_root = tmp_path / 'builds/shared-task'
    head = task_root / 'head'
    (head / 'logs').mkdir(parents=True)
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'prepare', lambda source, root, owned=False: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'deadbeef' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/usr/bin/python3'))
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})

    both_started = threading.Barrier(2, timeout=10)
    run_a_cleaned = threading.Event()
    observed = {}
    obs_lock = threading.Lock()

    def run_logged(cmd, log_path, env, cwd, timeout):
        tmpdir = Path(env['TMPDIR'])
        basetemp = Path(cmd[cmd.index('--basetemp') + 1])
        marker = tmpdir / 'my-marker.txt'
        pytest_file = basetemp / 'worker-file.txt'
        pytest_file.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(tmpdir.name)
        pytest_file.write_text(tmpdir.name)

        with obs_lock:
            slot = 'A' if 'A' not in observed else 'B'
            observed[slot] = {
                'tmpdir': tmpdir,
                'basetemp': basetemp,
                'ceiling': Path(env['GIT_CEILING_DIRECTORIES']),
                'marker': marker,
                'pytest_file': pytest_file,
                'path_first': Path(env['PATH'].split(os.pathsep)[0]),
            }
        both_started.wait()
        if slot == 'B':
            assert run_a_cleaned.wait(timeout=10), 'Run A did not finish cleanup in time'
            # Run A has already exited AND called clean_scratch(task_root); Run B's scratch must be untouched!
            assert tmpdir.is_dir()
            assert marker.read_text() == tmpdir.name
            assert pytest_file.read_text() == tmpdir.name
            (tmpdir / 'after-a-exit.txt').write_text('still-usable')
        Path(log_path).write_text('=== 3 passed in 0.10s ===\n')
        return 0, 0.1

    monkeypatch.setattr(gate, 'run_logged', run_logged)
    args = SimpleNamespace(**vars(ARGS), cargo=False, scripts=True, benches=False, jobs=1, keep=False)
    results = {}

    def run_one(label):
        results[label] = gate.gate(ROOT, head, args)
        with obs_lock:
            if not run_a_cleaned.is_set():
                # Simulate the first-finishing run's main() finally calling clean_scratch(task_root)
                # while the sibling run is still mid-test.
                gate.clean_scratch(task_root)
                run_a_cleaned.set()

    t_a = threading.Thread(target=run_one, args=('A',))
    t_b = threading.Thread(target=run_one, args=('B',))
    t_a.start()
    t_b.start()
    t_a.join(timeout=15)
    t_b.join(timeout=15)
    assert not t_a.is_alive() and not t_b.is_alive()
    assert results['A']['status'] == 'pass' and results['B']['status'] == 'pass'

    a, b = observed['A'], observed['B']
    assert a['tmpdir'] != b['tmpdir']
    assert a['tmpdir'].parent == head / 'tmp' and a['tmpdir'].name.startswith('run-')
    assert b['tmpdir'].parent == head / 'tmp' and b['tmpdir'].name.startswith('run-')
    assert a['basetemp'] == a['tmpdir'] / 'pytest'
    assert b['basetemp'] == b['tmpdir'] / 'pytest'
    assert a['path_first'] == a['tmpdir'] / 'gate-bin'
    assert b['path_first'] == b['tmpdir'] / 'gate-bin'
    assert a['ceiling'] == b['ceiling'] == head / 'tmp'
    # After both runs finish, both per-run scratch dirs and empty head/tmp are cleaned up cleanly.
    gate.clean_scratch(task_root)
    assert not a['tmpdir'].exists() and not b['tmpdir'].exists()
    assert not (head / 'tmp').exists()


def test_clean_scratch_respects_live_run_scratch_locks_and_reclaims_dead_runs(tmp_path):
    """clean_scratch preserves live locked tmp/run-* dirs, reclaims crashed/unlocked run-* dirs, and recovers after SIGKILL."""
    root = tmp_path / 'task'
    head = root / 'head'
    tmp_dir = head / 'tmp'
    live_run = tmp_dir / 'run-live11112222'
    dead_run = tmp_dir / 'run-dead33334444'
    legacy_flat = tmp_dir / 'legacy-flat'
    for d in (live_run, dead_run, legacy_flat):
        (d / 'sub').mkdir(parents=True)
        (d / 'sub/data').write_text(d.name)

    dead_lock = tmp_dir / '.run-dead33334444.lock'
    dead_lock.write_text('')  # unlocked -> crashed/orphaned
    tmp_lock = head / '.tmp.lock'
    live_lock = tmp_dir / '.run-live11112222.lock'
    ready = tmp_path / 'holder-ready'

    holder = subprocess.Popen(
        [sys.executable, '-c',
         'import fcntl, os, pathlib, sys, time\n'
         'fd_tmp = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n'
         'fcntl.flock(fd_tmp, fcntl.LOCK_SH)\n'
         'fd_run = os.open(sys.argv[2], os.O_CREAT | os.O_RDWR, 0o600)\n'
         'fcntl.flock(fd_run, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
         'pathlib.Path(sys.argv[3]).write_text("ready")\n'
         'time.sleep(60)\n',
         str(tmp_lock), str(live_lock), str(ready)],
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.02)

        removed = gate.clean_scratch(root)
        assert str(dead_run) in removed
        assert str(live_run) not in removed
        assert str(tmp_dir) not in removed
        assert not dead_run.exists() and not dead_lock.exists()
        assert (live_run / 'sub/data').read_text() == live_run.name
        assert live_lock.is_file()
        assert (legacy_flat / 'sub/data').read_text() == legacy_flat.name
    finally:
        holder.kill()
        holder.wait(timeout=5)

    # After SIGKILL releases flocks, clean_scratch reclaims the crashed run, legacy entry, and empty head/tmp.
    removed_after = gate.clean_scratch(root)
    assert str(tmp_dir) in removed_after
    assert not live_run.exists() and not live_lock.exists()
    assert not legacy_flat.exists()
    assert not tmp_dir.exists()
    assert tmp_lock.is_file()  # shared .tmp.lock stays in place to preserve flock inode identity


def test_concurrent_same_task_subprocesses_isolate_tmp_and_pytest_scratch(tmp_path):
    """End-to-end: two real cpu-gate --scripts processes on the same --task run concurrently and clean only their own scratch."""
    repo, builds = tmp_path / 'repo', tmp_path / 'builds'
    for rel in ('scripts/dev/cpu-gate', 'scripts/dev/gate-requirements.txt', 'scripts/lib/cuteafd_paths.py',
                'scripts/lib/gate_privacy.py', 'scripts/hw/peerswarm_resource.py', 'scripts/build/compiler-cache.sh'):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, repo / rel)
    for stub in ('assert-build-filesystem.py', 'verify-sparkinfer-source.py'):
        p = repo / 'scripts/build' / stub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('')
    (repo / 'peerswarm.toml').write_text('')
    (repo / 'pytest.ini').write_text('[pytest]\n')
    coord = tmp_path / 'coord'
    coord.mkdir()
    probe = f'''
import os, pathlib, time
COORD = pathlib.Path({str(coord)!r})
def test_isolated_scratch(tmp_path):
    tmpdir = pathlib.Path(os.environ['TMPDIR'])
    assert tmpdir.parent.name == 'tmp' and tmpdir.name.startswith('run-')
    assert tmp_path.is_relative_to(tmpdir / 'pytest')
    marker = tmpdir / 'scratch.txt'
    marker.write_text(tmpdir.name)
    (tmp_path / 'case.txt').write_text(tmpdir.name)
    # First run writes its run_dir and exits immediately; second run waits until the first exits,
    # proving the first run's cleanup never removes the second run's TMPDIR or pytest basetemp.
    first = COORD / 'first.txt'
    try:
        fd = os.open(first, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.write(fd, str(tmpdir).encode())
        os.close(fd)
        # Wait until second has created its own marker before exiting.
        deadline = time.monotonic() + 30
        while not (COORD / 'second-ready').exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
    except FileExistsError:
        (COORD / 'second-dir.txt').write_text(str(tmpdir))
        (COORD / 'second-ready').write_text('1')
        deadline = time.monotonic() + 30
        while not (COORD / 'first-exited').exists():
            assert time.monotonic() < deadline
            time.sleep(0.02)
        assert marker.read_text() == tmpdir.name
        assert (tmp_path / 'case.txt').read_text() == tmpdir.name
'''
    (repo / 'scripts/tests').mkdir(parents=True)
    (repo / 'scripts/tests/test_probe.py').write_text(probe)
    for d in ('home', 'caches', 'state', 'cargo-home'):
        (tmp_path / d).mkdir()
    (tmp_path / 'caches/gate-venv').symlink_to(sys.prefix)
    fake_ps = tmp_path / 'peerswarm-fake'
    fake_ps.write_text('#!/bin/sh\n[ "$1" = --version ] && echo peerswarm fake && exit 0\nexit 1\n')
    fake_ps.chmod(0o755)
    git_env = {**os.environ, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
               'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}
    for cmd in (['init', '-q'], ['add', '.'], ['commit', '-qm', 'probe']):
        subprocess.run(['git', '-C', str(repo), *cmd], check=True, capture_output=True, env=git_env)

    env = {
        'PATH': os.pathsep.join((os.environ['PATH'], '/usr/bin', '/bin', '/usr/sbin', '/sbin')),
        'HOME': str(tmp_path / 'home'),
        'CUTEAFD_CACHE_ROOT': str(tmp_path / 'caches'),
        'CUTEAFD_BUILD_ROOT': str(builds),
        'CARGO_HOME': str(tmp_path / 'cargo-home'),
        'CUTEAFD_BUILD_CACHES': 'off',
        'PEERSWARM_BIN': str(fake_ps),
        'PEERSWARM_STATE_DIR': str(tmp_path / 'state'),
    }
    cmd = [sys.executable, str(repo / 'scripts/dev/cpu-gate'), '--task', 'same-task',
           '--jobs', '1', '--scripts', 'scripts/tests/test_probe.py']
    p1 = subprocess.Popen(cmd, env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p2 = subprocess.Popen(cmd, env=env, cwd=repo, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        # Wait for whichever process claimed 'first' to exit completely, then signal the other to verify its scratch.
        deadline = time.monotonic() + 60
        first_proc = None
        while time.monotonic() < deadline:
            if p1.poll() is not None:
                first_proc, second_proc = p1, p2
                break
            if p2.poll() is not None:
                first_proc, second_proc = p2, p1
                break
            time.sleep(0.05)
        assert first_proc is not None, 'neither concurrent cpu-gate process finished in time'
        first_out, first_err = first_proc.communicate(timeout=10)
        assert first_proc.returncode == 0, f'first failed:\n{first_out}\n{first_err}'
        # First process is completely gone; verify its own run dir is cleaned while second's still exists.
        first_dir = Path((coord / 'first.txt').read_text())
        second_dir = Path((coord / 'second-dir.txt').read_text())
        assert first_dir != second_dir
        assert not first_dir.exists()
        assert second_dir.is_dir()
        (coord / 'first-exited').write_text('1')
        second_out, second_err = second_proc.communicate(timeout=60)
        assert second_proc.returncode == 0, f'second failed:\n{second_out}\n{second_err}'
        assert not second_dir.exists()
        assert not (builds / 'same-task/head/tmp').exists()
        assert (builds / 'same-task/.cpu-gate.lock').is_file()
    finally:
        for p in (p1, p2):
            if p.poll() is None:
                p.kill()
                p.wait(timeout=5)


def test_keep_marks_run_scratch_and_overflow_target_and_survives_followup_runs(tmp_path, monkeypatch):
    """--keep writes durable .cpu-gate-kept markers on run-* scratch and overflow targets;
    subsequent clean_scratch() and non---keep retries preserve them while still cleaning unkept dead entries."""
    import fcntl as _fcntl

    task_root = tmp_path / 'builds/keep-task'
    head = task_root / 'head'
    (head / 'logs').mkdir(parents=True)
    primary = head / 'target-cpu-gate-kache'
    primary.mkdir(parents=True)
    (primary / 'primary.rlib').write_text('primary')

    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'prepare', lambda source, root, owned=False: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'deadbeef' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env',
                        lambda source, root, env: {**env, 'CUTEAFD_KACHE_ACTIVE': '/bin/true'})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/usr/bin/python3'))
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})

    # Hold primary kache flock in a child process so both runs exercise overflow targets + run-* scratch.
    primary_lock = head / '.target-cpu-gate-kache.lock'
    ready = tmp_path / 'holder-ready'
    holder = subprocess.Popen(
        [sys.executable, '-c',
         'import fcntl, os, pathlib, sys, time\n'
         'fd = os.open(sys.argv[1], os.O_CREAT | os.O_RDWR, 0o600)\n'
         'fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)\n'
         'pathlib.Path(sys.argv[2]).write_text("ready")\n'
         'time.sleep(60)\n',
         str(primary_lock), str(ready)],
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.02)

        # 1. Run with keep=True: retains run-* scratch and overflow target with .cpu-gate-kept markers.
        kept_seen = {}

        def run_kept(cmd, log_path, env, cwd, timeout):
            tmpdir = Path(env['TMPDIR'])
            kept_seen['tmp'] = tmpdir
            (tmpdir / 'debug-note.txt').write_text('inspect-me')
            if 'CARGO_TARGET_DIR' in env:
                target = Path(env['CARGO_TARGET_DIR'])
                kept_seen['target'] = target
                (target / 'overflow.o').write_text('inspect-obj')
                Path(log_path).write_text(BUILD_OK if '--no-run' in cmd else
                                          'test result: ok. 1 passed; 0 failed; 0 ignored\n')
            else:
                Path(log_path).write_text('=== 1 passed in 0.05s ===\n')
            return 0, 0.1

        monkeypatch.setattr(gate, 'run_logged', run_kept)
        args_keep = SimpleNamespace(**vars(ARGS), cargo=True, scripts=True, benches=False, jobs=1, keep=True)
        assert gate.gate(ROOT, head, args_keep)['status'] == 'pass'

        kept_tmp = kept_seen['tmp']
        kept_target = kept_seen['target']
        kept_tmp_lock = head / 'tmp' / f'.{kept_tmp.name}.lock'
        kept_target_lock = head / f'.{kept_target.name}.lock'
        assert kept_tmp.is_dir() and (kept_tmp / 'debug-note.txt').read_text() == 'inspect-me'
        assert (kept_tmp / gate.KEPT_MARKER_NAME).is_file()
        assert kept_tmp_lock.is_file()
        assert kept_target.is_dir() and kept_target != primary and (kept_target / 'overflow.o').read_text() == 'inspect-obj'
        assert (kept_target / gate.KEPT_MARKER_NAME).is_file()
        assert kept_target_lock.is_file()

        # Both locks must be released (unlocked) once the --keep run finishes so 24h cache-gc can reclaim them later.
        for lp in (kept_tmp_lock, kept_target_lock):
            fd = os.open(lp, os.O_RDONLY | os.O_CLOEXEC)
            try:
                _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            finally:
                os.close(fd)

        # Also plant unlocked non-kept dead scratch/overflow/legacy entries AND a kept dir without a lockfile.
        dead_run = head / 'tmp/run-dead99998888'
        (dead_run / 'x').mkdir(parents=True)
        (head / 'tmp/.run-dead99998888.lock').write_text('')
        legacy_flat = head / 'tmp/legacy-flat'
        legacy_flat.mkdir()
        (legacy_flat / 'old').write_text('stale')
        dead_overflow = head / 'target-cpu-gate-kache-dead77776666'
        (dead_overflow / 'debug').mkdir(parents=True)
        (head / '.target-cpu-gate-kache-dead77776666.lock').write_text('')
        kept_no_lock = head / 'tmp/run-keptnolock11'
        kept_no_lock.mkdir()
        (kept_no_lock / gate.KEPT_MARKER_NAME).write_text('')
        (kept_no_lock / 'artifact.txt').write_text('stay')

        # 2. Follow-up normal run (keep=False) + clean_scratch(task_root):
        #    cleans its own run-* / overflow and all unkept dead entries, but PRESERVES all --keep entries!
        retry_seen = {}

        def run_retry(cmd, log_path, env, cwd, timeout):
            retry_seen['tmp'] = Path(env['TMPDIR'])
            if 'CARGO_TARGET_DIR' in env:
                retry_seen['target'] = Path(env['CARGO_TARGET_DIR'])
                Path(log_path).write_text(BUILD_OK if '--no-run' in cmd else
                                          'test result: ok. 1 passed; 0 failed; 0 ignored\n')
            else:
                Path(log_path).write_text('=== 1 passed in 0.05s ===\n')
            return 0, 0.1

        monkeypatch.setattr(gate, 'run_logged', run_retry)
        args_normal = SimpleNamespace(**vars(ARGS), cargo=True, scripts=True, benches=False, jobs=1, keep=False)
        assert gate.gate(ROOT, head, args_normal)['status'] == 'pass'
        removed = gate.clean_scratch(task_root)

        assert retry_seen['tmp'] != kept_tmp and not retry_seen['tmp'].exists()
        assert retry_seen['target'] != kept_target and not retry_seen['target'].exists()
        assert not dead_run.exists() and not (head / 'tmp/.run-dead99998888.lock').exists()
        assert not legacy_flat.exists()
        assert not dead_overflow.exists() and not (head / '.target-cpu-gate-kache-dead77776666.lock').exists()
        assert str(dead_run) in removed and str(dead_overflow) in removed and str(legacy_flat) in removed
        assert str(kept_tmp) not in removed and str(kept_target) not in removed and str(head / 'tmp') not in removed

        # All --keep entries and their locks remain completely intact.
        assert (head / 'tmp').is_dir()
        assert (kept_tmp / 'debug-note.txt').read_text() == 'inspect-me'
        assert (kept_tmp / gate.KEPT_MARKER_NAME).is_file()
        assert kept_tmp_lock.is_file()
        assert (kept_no_lock / 'artifact.txt').read_text() == 'stay'
        assert (kept_target / 'overflow.o').read_text() == 'inspect-obj'
        assert (kept_target / gate.KEPT_MARKER_NAME).is_file()
        assert kept_target_lock.is_file()
        assert (primary / 'primary.rlib').read_text() == 'primary'
    finally:
        holder.kill()
        holder.wait(timeout=5)


def test_acquire_task_lock_waits_for_delete_recreates_dir_and_shares_concurrent_runs(tmp_path):
    """acquire_task_lock blocks on LOCK_EX during task-dir deletion, detects unlinked inode via
    fstat-vs-lstat, recreates task_dir cleanly, and lets concurrent cpu-gate runs share LOCK_SH."""
    import fcntl as _fcntl
    import threading

    # Case 1: Cache-gc holds LOCK_EX on old .cpu-gate.lock, deletes task_dir, then releases LOCK_EX.
    # Waiting cpu-gate must NOT enter the deleted dir; it detects the unlinked inode and recreates task_dir.
    task_dir = tmp_path / 'builds/raced-task'
    task_dir.mkdir(parents=True)
    stale = task_dir / 'stale.txt'
    stale.write_text('old-data')
    lock_path = task_dir / gate.TASK_LOCK_NAME
    gc_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    _fcntl.flock(gc_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)

    entered = threading.Event()
    release_gate = threading.Event()
    observed = {}
    errors = []

    def waiter():
        try:
            with gate.acquire_task_lock(task_dir) as acquired_path:
                observed['path'] = acquired_path
                observed['dir_exists'] = task_dir.is_dir()
                observed['stale_exists'] = stale.exists()
                observed['lock_stat'] = os.lstat(lock_path)
                # While inside acquire_task_lock, LOCK_EX | LOCK_NB must fail with BlockingIOError.
                probe_fd = os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
                try:
                    try:
                        _fcntl.flock(probe_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                        observed['exclusive_blocked'] = False
                    except BlockingIOError:
                        observed['exclusive_blocked'] = True
                finally:
                    os.close(probe_fd)
                entered.set()
                assert release_gate.wait(timeout=10)
        except BaseException as exc:
            errors.append(exc)
            entered.set()

    t = threading.Thread(target=waiter)
    t.start()
    try:
        # Give waiter time to open the old lock inode and block in flock(LOCK_SH); it must NOT enter yet.
        assert not entered.wait(timeout=0.2), 'acquire_task_lock entered while LOCK_EX was held'
        # Simulate cache-gc deleting the whole task directory while holding LOCK_EX, then releasing LOCK_EX.
        stale.unlink()
        lock_path.unlink()
        task_dir.rmdir()
        os.close(gc_fd)
        gc_fd = None

        assert entered.wait(timeout=10), 'acquire_task_lock did not wake and recreate task_dir'
        assert not errors, errors
        assert observed['path'] == lock_path
        assert observed['dir_exists'] is True
        assert observed['stale_exists'] is False
        assert observed['exclusive_blocked'] is True

        # While waiter still holds LOCK_SH, a second concurrent acquire_task_lock MUST coexist without blocking!
        with gate.acquire_task_lock(task_dir) as second_path:
            assert second_path == lock_path
            assert os.lstat(lock_path).st_ino == observed['lock_stat'].st_ino
    finally:
        if gc_fd is not None:
            os.close(gc_fd)
        release_gate.set()
        t.join(timeout=10)
    assert not t.is_alive() and not errors

    # Once all LOCK_SH holders exit, .cpu-gate.lock stays on disk and LOCK_EX succeeds immediately.
    assert lock_path.is_file()
    probe = os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        _fcntl.flock(probe, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    finally:
        os.close(probe)

    # Case 2: Lock file replaced (new inode) inside same task_dir while waiter blocked on old inode.
    old_fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC)
    _fcntl.flock(old_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    old_ino = os.fstat(old_fd).st_ino
    entered2 = threading.Event()
    observed2 = {}
    errors2 = []

    def waiter2():
        try:
            with gate.acquire_task_lock(task_dir):
                # Prove waiter2 holds LOCK_SH on the NEW lock inode (not the unlinked old_ino).
                probe2 = os.open(lock_path, os.O_RDONLY | os.O_CLOEXEC)
                try:
                    observed2['live_ino'] = os.fstat(probe2).st_ino
                    try:
                        _fcntl.flock(probe2, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                        observed2['locked_new'] = False
                    except BlockingIOError:
                        observed2['locked_new'] = True
                finally:
                    os.close(probe2)
                entered2.set()
        except BaseException as exc:
            errors2.append(exc)
            entered2.set()

    t2 = threading.Thread(target=waiter2)
    t2.start()
    try:
        assert not entered2.wait(timeout=0.2)
        lock_path.unlink()
        # Keep an extra file open so the recreated lock file gets a distinct inode.
        new_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600)
        new_ino = os.fstat(new_fd).st_ino
        os.close(new_fd)
        assert new_ino != old_ino
        os.close(old_fd)
        old_fd = None
        assert entered2.wait(timeout=10)
    finally:
        if old_fd is not None:
            os.close(old_fd)
        t2.join(timeout=10)
    assert not errors2
    assert observed2 == {'live_ino': new_ino, 'locked_new': True}


def test_interrupt_stops_running_suites(tmp_path):
    log_path = tmp_path / 'log'
    import threading
    result = {}
    worker = threading.Thread(target=lambda: result.update(code=gate.run_logged(
        ['sh', '-c', 'sleep 60 & wait'], log_path, dict(os.environ), tmp_path, 120)))
    gate.STOPPING.clear()
    worker.start()
    try:
        deadline = time.time() + 10
        while not gate.CHILDREN and time.time() < deadline:
            time.sleep(0.01)
        with pytest.raises(KeyboardInterrupt):
            gate.interrupt(15, None)
        worker.join(10)
        assert not worker.is_alive() and result['code'][0] != 0
        assert gate.run_logged(['true'], tmp_path / 'log2', dict(os.environ), tmp_path, 10)[0] == 130
    finally:
        gate.STOPPING.clear()


def test_gate_keeps_cargo_cache_and_only_listed_settings(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    tool = tmp_path / 'launcher'
    tool.write_text('#!/bin/sh\n')
    tool.chmod(0o755)
    (tmp_path / 'store').mkdir()
    kept = {
        'CMAKE_C_COMPILER_LAUNCHER': str(tool),
        'CMAKE_CXX_COMPILER_LAUNCHER': str(tool),
        'CMAKE_CUDA_COMPILER_LAUNCHER': str(tool),
        'CUTEAFD_KACHE': str(tool),
        'CUTEAFD_KACHE_CACHE_DIR': str(tmp_path / 'store'),
        'SCCACHE_DIR': str(tmp_path / 'store'),
        'RUSTC_WRAPPER': str(tool),
        'RUSTC_WORKSPACE_WRAPPER': str(tool),
    }
    # Not listed: an outer build's state, names that only share a prefix, and plain names.
    removed = {'CUTEAFD_KACHE_MODE': 'enabled', 'KACHE_DIR': str(tool), 'CUTEAFD_SCCACHE_DIR': str(tool),
               'RUSTFLAGS': '-Awarnings', 'CC': 'cc', 'CXX': 'c++', 'PLAIN_LOOKING_NAME': 'FAKE_VALUE'}
    for key, value in {**kept, **removed}.items():
        monkeypatch.setenv(key, value)
    for key in gate.privacy.LOCK_NAMES:
        monkeypatch.delenv(key, raising=False)
    seen = {}

    def run_logged(cmd, log_path, env, cwd, timeout):
        kind = 'scripts' if 'pytest' in cmd else 'build' if '--no-run' in cmd else 'tests'
        seen[kind] = dict(env)
        Path(log_path).write_text({'scripts': '=== 5 passed in 0.10s ===\n', 'build': BUILD_OK,
                                   'tests': 'test result: ok. 3 passed; 0 failed; 0 ignored\n'}[kind])
        return 0, 1.0

    monkeypatch.setattr(gate, 'prepare', lambda source, root, owned=False: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'deadbeef' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/usr/bin/python3'))
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    args = SimpleNamespace(**vars(ARGS), cargo=True, scripts=True, benches=False, jobs=1)
    record = gate.gate(ROOT, tmp_path, args)
    assert record['status'] == 'pass' and set(seen) == {'build', 'tests', 'scripts'}
    for kind in ('build', 'tests'):
        assert {key: seen[kind].get(key) for key in kept} == kept
        assert seen[kind]['CARGO_NET_OFFLINE'] == 'true'
        assert seen[kind]['CUTEAFD_BUILD_ROOT'] == str(tmp_path.resolve())
    assert not set(kept) & set(seen['scripts']) and 'CUTEAFD_BUILD_ROOT' not in seen['scripts']
    assert not any({'CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES'} & set(env) for env in seen.values())
    assert seen['scripts']['CUTEAFD_TEST_PYTHON'] == '/usr/bin/python3'
    for env in seen.values():
        assert not set(removed) & set(env)
        assert env['GIT_CONFIG_GLOBAL'] == os.devnull and env['GIT_CONFIG_NOSYSTEM'] == '1'
    # Receipts may name listed settings only: any other name could be outside text.
    for suite in record['suites']:
        assert not set(removed) - {'CUTEAFD_KACHE_MODE', 'CC', 'CXX'} & set(suite['scrubbed_env'])


WORKER_LEASE_ENV = {
    'PEERSWARM_HOST_ROLE': 'worker',
    'PEERSWARM_LOCKS_HELD': 'cpu-gate,maxq',
    'CUTEAFD_HW_LOCKS_HELD': 'cpu-gate,maxq',
    'PEERSWARM_REMOTE_FENCE_ID': '661:793',
    'PEERSWARM_REMOTE_HOST': 'maxq',
    'PEERSWARM_REMOTE_CLAIM_DIR': '/tmp/claim',
    'PEERSWARM_PARENT_ALLOC_SLOTS': '{"maxq": [0]}',
    'PEERSWARM_PARENT_EXCLUSIVE': '0',
    'PEERSWARM_PARENT_RELEASE_BY_EPOCH': '1.0',
}


def test_tests_never_inherit_the_gate_or_parent_lease(tmp_path, monkeypatch):
    """A worker gate borrows its parent's fenced lease for its build-slot turns only: fixtures that
    run peerswarm/hwlock on their own roots must not be refused as nested worker turns (#661)."""
    (tmp_path / 'logs').mkdir()
    for key, value in WORKER_LEASE_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv('PEERSWARM_ROOT', str(tmp_path))
    monkeypatch.setenv('PEERSWARM_JOB_ID', '661')
    seen = []

    def run_logged(cmd, log_path, env, cwd, timeout):
        seen.append((cmd, dict(env)))
        if 'pytest' in cmd:
            Path(log_path).write_text('=== 5 passed in 0.10s ===\n')
        elif '--no-run' in cmd:
            Path(log_path).write_text(BUILD_OK)
        else:
            Path(log_path).write_text('test result: ok. 3 passed; 0 failed; 0 ignored\n')
        return 0, 1.0

    monkeypatch.setattr(gate, 'prepare', lambda source, root, owned=False: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'deadbeef' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/usr/bin/python3'))
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    record = gate.gate(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), cargo=True, scripts=True, benches=False, jobs=1))
    assert record['status'] == 'pass'
    builds = [env for cmd, env in seen if '--no-run' in cmd]
    tests = [env for cmd, env in seen if '--no-run' not in cmd]
    assert len(builds) == 1 and len(tests) == 2
    # `peerswarm resource exec` itself needs the lease. The command it starts is wrapped, so
    # Cargo and its build scripts get none of it, and no value is in the arguments.
    assert all(builds[0][key] == value for key, value in WORKER_LEASE_ENV.items())
    command = next(cmd for cmd, _ in seen if '--no-run' in cmd)
    names = command[command.index('cargo') - 2].split(',')
    assert 'CARGO_BUILD_JOBS' in names and not set(gate.privacy.LOCK_NAMES) & set(names)
    assert not any(value in part for value in ('661:793', '/tmp/claim') for part in command)
    for env in tests:
        assert not set(WORKER_LEASE_ENV) & set(env)
        assert 'PEERSWARM_ROOT' not in env and 'PEERSWARM_JOB_ID' not in env
    for suite in record['suites']:
        assert set(WORKER_LEASE_ENV) <= set(suite['scrubbed_env'])


def test_v4_live_planners_are_explicit_full_tier_requirements():
    assert set(gate.LIVE_PLANNERS) <= set(gate.FULL_TESTS)
    assert 'families::deepseek_v4::placement_tests::planner_equals_runtime_deepseek_v4_measured' in gate.LIVE_PLANNERS
    assert 'serving_capacity::v4_placement::tp2_tests::real_tp2_costs_match_catalog_reference' in gate.LIVE_PLANNERS


@pytest.mark.parametrize('code,text,error', [
    (0, 'kept::test: test\n', None),
    (0, 'kept::test: test\nkept::test: test\n', None),
    (0, 'kept::test_suffix: test\n', 'match zero tests'),
    (0, '', 'inventory is empty'),
    (1, 'kept::test: test\n', 'inventory failed'),
    (124, 'kept::test: test\n', 'inventory failed'),
])
def test_full_exclusions_require_exact_compiled_test_ids(tmp_path, monkeypatch, code, text, error):
    (tmp_path / 'logs').mkdir()
    monkeypatch.setattr(gate, 'FULL_TESTS', ('kept::test',))
    monkeypatch.setattr(gate, 'MERGE_INSTALLED_PLANNERS', ('kept::test',))
    def run_logged(cmd, path, env, cwd, timeout):
        assert '--list' in cmd and '--format' in cmd
        assert 'build-slot.sh' not in ' '.join(cmd)
        path.write_text(text)
        return code, 1.
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    result = gate.validate_full_test_ids(ROOT, tmp_path, ARGS, {})
    if error:
        assert error in result['error']
    else:
        assert 'error' not in result
    assert result['missing_full_tests'] == ([] if 'kept::test: test' in text else ['kept::test'])
    # Dead MERGE_INSTALLED_PLANNERS ids are rejected too.
    if not error:
        monkeypatch.setattr(gate, 'MERGE_INSTALLED_PLANNERS', ('removed::installed',))
        dead = gate.validate_full_test_ids(ROOT, tmp_path, ARGS, {})
        assert 'MERGE_INSTALLED_PLANNERS ids match zero tests: removed::installed' in dead['error']
        assert dead['missing_merge_installed_planners'] == ['removed::installed']


@pytest.mark.parametrize('full', [False, True])
@pytest.mark.parametrize('nextest', [False, True])
def test_dead_full_exclusion_refuses_before_either_runner(tmp_path, monkeypatch, full, nextest):
    (tmp_path / 'logs').mkdir()
    calls = _fake(monkeypatch, [(0, BUILD_OK)])
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest' if nextest else None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {
        'error': 'FULL_TESTS ids match zero tests: removed::test', 'missing_full_tests': ['removed::test']})
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=full), {})
    assert result['status'] == 'failed' and 'removed::test' in result['error']
    assert len(calls) == 1


def test_named_step5_refusal_cases_are_not_full_tier_exclusions():
    assert not any('local_without_bf16_tail_export' in name or 'spark_count_one' in name
                   or 'spark_count_three' in name or 'spark_count_eight' in name
                   for name in gate.FULL_TESTS)
    assert 'plan::families::step5::tests::native_prefill_refuses_missing_spark_packages' in gate.FULL_TESTS
    assert 'plan::families::step5::tests::nvfp4_min_card_admits_native_w4a4_and_bf16_root_stays_reference_only' in gate.FULL_TESTS


def test_gate_requirements_check_uses_only_the_gate_venv_and_fails_fast(tmp_path, monkeypatch):
    expected = gate.parse_requirements()
    assert len(expected) >= 40 and expected.get('pytest') == '9.1.1'
    assert 'torch' not in expected and 'transformers' not in expected
    worktree, gate_venv = tmp_path / 'worktree', tmp_path / 'Developer/cuteafd/peerswarm.state/caches/gate-venv'
    for python in (worktree / '.venv/bin/python', gate_venv / 'bin/python'):
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\n')
        python.chmod(0o755)
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setattr(gate, 'REPO', worktree)
    monkeypatch.setattr(gate, 'installed_packages', lambda python: dict(expected))
    assert gate.python_for(worktree) == gate_venv / 'bin/python'
    # With no gate venv the gate stops with the command that creates one. It uses no other.
    gate_venv.rename(tmp_path / 'moved-venv')
    with pytest.raises(SystemExit, match='no gate Python at .*uv venv'):
        gate.python_for(worktree)
    (tmp_path / 'moved-venv').rename(gate_venv)
    # Mismatched venv fails fast with exact sync command: missing, wrong version, or extra quant packages.
    for mutated, detail in (
        ({k: v for k, v in expected.items() if k != 'pytest-xdist'}, 'missing: pytest-xdist==3.8.0'),
        ({**expected, 'numpy': '1.26.4'}, 'version mismatch: numpy==1.26.4 (expected 2.5.3)'),
        ({**expected, 'bad|name': '1'}, 'unexpected packages: unreadable==1'),
        ({**expected, '': '1'}, 'unexpected packages: unreadable==1'),
        ({**expected, 'torch': '2.14.1+cu130', 'transformers': '5.19.0'}, 'unexpected packages: torch==2.14.1+cu130'),
    ):
        monkeypatch.setattr(gate, 'installed_packages', lambda python, m=mutated: m)
        with pytest.raises(SystemExit) as refused:
            gate.python_for(worktree)
        message = str(refused.value)
        assert detail in message and 'uv pip sync --python' in message and 'bad|name' not in message


def test_the_package_list_keeps_a_nameless_package(tmp_path):
    site = tmp_path / 'site'
    for name, metadata in (('named-1', 'Metadata-Version: 2.1\nName: Some_Pkg\nVersion: 1\n'),
                           ('broken-2', 'Metadata-Version: 2.1\nVersion: 2\n')):
        (site / f'{name}.dist-info').mkdir(parents=True)
        (site / f'{name}.dist-info/METADATA').write_text(metadata)
    python = tmp_path / 'python'  # this Python, seeing only that folder's packages
    python.write_text(f'#!{sys.executable} -I\nimport sys\nsys.path = [{str(site)!r}] + [p for p in sys.path if "site-packages" not in p]\n'
                      'exec(sys.argv[sys.argv.index("-c") + 1])\n')
    python.chmod(0o755)
    assert gate.installed_packages(python) == {'some-pkg': '1', '': '2'}


@pytest.mark.parametrize('nextest', [False, True])
def test_missing_installed_programs_manifest_surfaces_in_receipt_error(tmp_path, monkeypatch, nextest):
    (tmp_path / 'logs').mkdir()
    test_id = 'shared::experts::rtx::local_physical_tests::installed_glm_local_physical_equals_serving'
    reason = f'required installed PROGRAMS.json missing: {tmp_path}/placement-inputs/current/share/PROGRAMS.json'
    failed = f'test {test_id} ... FAILED\nError: {reason}\ntest result: FAILED. 8 passed; 1 failed; 0 ignored\n'
    _fake(monkeypatch, [(0, BUILD_OK), (101, failed),
                        (0, 'test result: ok. 2 passed; 0 failed; 0 ignored\n')])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(8, 1, 0)], [test_id]))
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=False), {})
    assert result['status'] == 'failed' and result['failing'] == [test_id]
    assert result['error'] == '1 failed; placement inputs: missing-programs-manifest'
    receipt = gate.render({'task': 't', 'verdict': 'failed', 'head': 'a' * 40, 'dirty': False, 'suites': [result]})
    assert 'missing-programs-manifest' in receipt and reason not in receipt and test_id in receipt


def test_help_warns_against_systemd_supplementary_groups():
    assert '216/GROUP' in gate.__doc__
    assert 'gate-requirements.txt' in gate.__doc__


def test_gate_lease_counts_waiters_and_releases(tmp_path):
    with gate.gate_lease(tmp_path, slots=3, timeout=2) as first:
        with gate.gate_lease(tmp_path, slots=3, timeout=2) as second:
            with gate.gate_lease(tmp_path, slots=3, timeout=2) as third:
                assert {first['slot'], second['slot'], third['slot']} == {0, 1, 2}
                with pytest.raises(TimeoutError, match='timed out'):
                    with gate.gate_lease(tmp_path, slots=3, timeout=1):
                        pytest.fail('a fourth gate acquired a lease')
        with gate.gate_lease(tmp_path, slots=3, timeout=2) as reused:
            assert reused['slot'] in (1, 2)


def test_gate_lease_exclusive_and_stopping(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'STOPPING', gate.threading.Event())
    with gate.gate_lease(tmp_path, slots=1, timeout=2):
        gate.STOPPING.set()
        with pytest.raises(KeyboardInterrupt, match='terminated while waiting'):
            with gate.gate_lease(tmp_path, slots=1, timeout=60):
                pytest.fail('a stopped gate acquired a lease')


def test_compiler_cache_setup_retains_cache_configuration(tmp_path):
    wrapper = tmp_path / 'kache'
    wrapper.write_text('#!/bin/sh\n[ "$1" = --version ] && exit 0\nexit 1\n')
    wrapper.chmod(0o755)
    env, _ = gate.scrub_compiler_cache_env(os.environ)
    env.update(HOME=str(tmp_path), CUTEAFD_KACHE=str(wrapper),
               CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'cache'), KEEP_VAR='kept')
    configured = gate.compiler_cache_env(ROOT, tmp_path / 'build', env)
    assert configured['CUTEAFD_KACHE_ACTIVE'] == str(wrapper)
    assert configured['RUSTC_WRAPPER'] == str(ROOT / 'scripts/build/compiler-cache.sh')
    assert configured['KACHE_CACHE_DIR'] == str(tmp_path / 'cache' / gate.platform.machine())
    assert configured['KEEP_VAR'] == 'kept'
    assert configured['CARGO_INCREMENTAL'] == '0'
    assert gate.compiler_cache_receipt(configured, tmp_path / 'target', tmp_path / 'build')['mode'] == 'kache'
    warning = Path(configured['CUTEAFD_KACHE_WARNING_DIR']) / 'first-failure'
    warning.parent.mkdir()
    warning.write_text('exit 124: timed out')
    assert gate.compiler_cache_receipt(configured, tmp_path / 'target', tmp_path / 'build')['mode'] == 'fallback'


def test_missing_compiler_cache_is_fail_soft(tmp_path, capsys):
    env, _ = gate.scrub_compiler_cache_env(os.environ)
    env['CUTEAFD_KACHE'] = '/nonexistent/kache'
    configured = gate.compiler_cache_env(ROOT, tmp_path, env)
    assert not configured.get('RUSTC_WRAPPER')
    assert 'using plain compilers' in capsys.readouterr().err


def test_build_slot_termination_while_waiting_is_not_success(tmp_path, monkeypatch):
    monkeypatch.setattr(gate.HWLOCK, 'LOCK_DIR', tmp_path)
    ps_root = os.environ.get('PEERSWARM_ROOT', str(ROOT))
    env = {**os.environ, 'PEERSWARM_STATE_DIR': str(tmp_path), 'PEERSWARM_ROOT': ps_root}
    with gate.HWLOCK.hold(['build'], wait=5, owner='test-blocker', exclusive=True):
        process = subprocess.Popen(
            gate.HWLOCK.exec_argv(['build'], ['true'], wait=30, owner='test-waiter'),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            time.sleep(0.3)
            os.killpg(process.pid, 15)
            process.communicate(timeout=5)
            assert process.returncode == 143
        finally:
            if process.poll() is None:
                os.killpg(process.pid, 9)
                process.wait()


def test_build_leg_notification_records_termination(tmp_path):
    helper = ROOT / 'scripts/lib/build-supervision.sh'
    process = subprocess.Popen(['bash', '-c', f'source "{helper}"; exec 8>"$1"; work() {{ sleep 60; }}; build_run_leg fixture work',
                                'test', str(tmp_path / 'completion')],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        time.sleep(0.2)
        os.killpg(process.pid, 15)
        _, error = process.communicate(timeout=5)
        assert (tmp_path / 'completion').read_text() == 'fixture 143\n'
        assert 'terminated' in error
    finally:
        if process.poll() is None:
            os.killpg(process.pid, 9)
            process.wait()


LEASE_WAIT_MARKER = b'waiting for peerswarm cpu-gate lease'


def _read_until_stderr_marker(stderr, marker, timeout):
    """Observe a raw pipe, including markers split across reads, within one deadline."""
    import selectors

    seen = bytearray()
    deadline = time.monotonic() + timeout
    # A buffered readline() can read ahead into Python's buffer; select()
    # only observes the kernel pipe and then misses already-buffered lines.
    with selectors.DefaultSelector() as selector:
        selector.register(stderr, selectors.EVENT_READ)
        while marker not in seen:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not selector.select(remaining):
                break
            chunk = os.read(stderr.fileno(), 4096)
            if not chunk:
                break
            seen.extend(chunk)
    return bytes(seen)


@pytest.mark.parametrize('payload', [
    b'resolved child tools\n' + LEASE_WAIT_MARKER + b'\n',
    b'x' * 4093 + b'\n' + LEASE_WAIT_MARKER + b'\n',
], ids=['two-lines-one-write', 'marker-crosses-read-boundary'])
def test_stderr_marker_observer_handles_coalesced_lines(payload):
    # Deliver both lines in one write and keep the child/pipe open. No later
    # write or EOF can rescue a marker stranded inside a buffered readline().
    command = [sys.executable, '-c',
               f'import os,sys; os.write(2, {payload!r}); sys.stdin.buffer.read(1)']
    # Deliberately keep the default buffered wrapper here so a future
    # readline-based observer reproduces the original read-ahead bug.
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert LEASE_WAIT_MARKER in _read_until_stderr_marker(process.stderr, LEASE_WAIT_MARKER, 10)
        assert process.poll() is None
    finally:
        process.terminate()
        process.communicate(timeout=5)


def test_stderr_marker_observer_times_out_on_partial_line():
    import selectors

    partial = b'waiting for peerswarm '
    command = [sys.executable, '-c',
               f'import os,select,sys; os.write(2, {partial!r}); select.select([sys.stdin], [], [], 10)']
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # Confirm the incomplete line is in the kernel pipe before starting
        # the short observation deadline. The child will not close it yet.
        with selectors.DefaultSelector() as selector:
            selector.register(process.stderr, selectors.EVENT_READ)
            assert selector.select(10)
        assert _read_until_stderr_marker(process.stderr, LEASE_WAIT_MARKER, 0.1) == partial
        assert process.poll() is None
    finally:
        process.terminate()
        process.communicate(timeout=5)


def test_cpu_gate_terminated_in_lease_queue_writes_nonzero_receipt(tmp_path):
    state_dir = tmp_path / 'ps-state'
    state_dir.mkdir(parents=True)
    builds_dir = tmp_path / 'builds'
    with gate.gate_lease(state_dir, slots=1, timeout=5):
        ps_root = os.environ.get('PEERSWARM_ROOT', str(ROOT))
        env = {
            **os.environ,
            'HOME': str(tmp_path),
            'PEERSWARM_STATE_DIR': str(state_dir),
            'PEERSWARM_ROOT': ps_root,
            'CUTEAFD_BUILD_ROOT': str(builds_dir),
        }
        # The test holds `cpu-gate` in-process as an unrelated peer; the spawned
        # cpu-gate is an independent waiter, not a nested child of that lease.
        env.pop('PEERSWARM_LOCKS_HELD', None)
        env.pop('CUTEAFD_HW_LOCKS_HELD', None)
        process = subprocess.Popen(
            [sys.executable, str(ROOT / 'scripts/dev/cpu-gate'), '--task', 'terminated-lease',
             '--scripts'],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=True,
        )
        try:
            assert LEASE_WAIT_MARKER in _read_until_stderr_marker(process.stderr, LEASE_WAIT_MARKER, 10)
            process.terminate()
            process.communicate(timeout=10)
            assert process.returncode == 143
            with pytest.raises(ProcessLookupError):
                os.killpg(process.pid, 0)
            record = json.loads((builds_dir / 'terminated-lease/cpu-gate.json').read_text())
            assert record['verdict'] == 'terminated' and record['exit'] == 143
        finally:
            if process.poll() is None:
                os.killpg(process.pid, 9)
                process.wait()


def test_hold_reaps_helper_when_sigterm_hits_popen(tmp_path, monkeypatch):
    """SIGTERM delivered during Popen must still terminate and reap `peerswarm resource hold`."""
    import signal as sig_mod

    state_dir = tmp_path / 'ps-state'
    state_dir.mkdir(parents=True)
    monkeypatch.setenv('PEERSWARM_STATE_DIR', str(state_dir))
    monkeypatch.setenv('PEERSWARM_ROOT', os.environ.get('PEERSWARM_ROOT', str(ROOT)))

    real_popen = gate.HWLOCK.subprocess.Popen
    spawned: list[subprocess.Popen] = []

    def popen_with_mid_spawn_sigterm(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        spawned.append(proc)
        os.kill(os.getpid(), sig_mod.SIGTERM)
        return proc

    monkeypatch.setattr(gate.HWLOCK.subprocess, 'Popen', popen_with_mid_spawn_sigterm)
    prev = sig_mod.signal(sig_mod.SIGTERM, lambda s, _f: (_ for _ in ()).throw(KeyboardInterrupt(f'signal {s}')))
    try:
        with pytest.raises(KeyboardInterrupt, match='signal 15'):
            with gate.HWLOCK.hold(['cpu-gate'], wait=10, owner='test-mid-spawn-sigterm'):
                raise AssertionError('hold must unwind on SIGTERM')
    finally:
        sig_mod.signal(sig_mod.SIGTERM, prev)

    assert len(spawned) == 1
    assert spawned[0].poll() is not None, 'peerswarm resource hold helper was orphaned alive'


def test_hold_preserves_helper_stderr_on_failure(tmp_path, monkeypatch):
    """Non-zero hold helper exit surfaces its stderr tail in RuntimeError without holding caller pipes."""
    fake_bin = tmp_path / 'fake-peerswarm-fail'
    fake_bin.write_text(
        '#!/usr/bin/env python3\n'
        'import sys\n'
        'sys.stderr.write("sqlite schema mismatch: expected v24\\n")\n'
        'sys.stderr.flush()\n'
        'sys.exit(3)\n'
    )
    fake_bin.chmod(0o755)
    monkeypatch.setattr(gate.HWLOCK, 'peerswarm_bin', lambda: str(fake_bin))

    with pytest.raises(RuntimeError, match=r'exit 3.*sqlite schema mismatch: expected v24'):
        with gate.HWLOCK.hold(['cpu-gate'], wait=5, owner='test-stderr-detail'):
            raise AssertionError('hold must fail when helper exits non-zero')


def test_term_ignoring_suite_has_bounded_unwind_and_terminated_receipt(tmp_path, monkeypatch):
    import threading
    (tmp_path / 'logs').mkdir()
    ready = tmp_path / 'ready'
    root = tmp_path / 'builds/term-ignoring'
    root.mkdir(parents=True)
    suite_log = tmp_path / 'logs/suite.log'
    command = [sys.executable, '-c',
               'import signal,time,pathlib; signal.signal(signal.SIGTERM, signal.SIG_IGN); '
               f'pathlib.Path({str(ready)!r}).touch(); time.sleep(120)']
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'gate_lease', lambda: gate.nullcontext(None))
    monkeypatch.setattr(gate, 'checked', lambda *a, **k: 'deadbeef')
    monkeypatch.setattr(gate.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'term-ignoring'])
    gate.STOPPING.clear()
    gate.TERMINATED_SIGNAL = None

    def run_gate(args, root):
        with gate.ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(gate.run_logged, command, suite_log, dict(os.environ), tmp_path, 180)
            deadline = time.monotonic() + 10
            while not ready.exists():
                assert time.monotonic() < deadline
                threading.Event().wait(0.01)
            gate.interrupt(15, None)
            result.result()

    monkeypatch.setattr(gate, 'run_gate', run_gate)
    try:
        started = time.monotonic()
        assert gate.main() == 143
        assert time.monotonic() - started < 13
        record = json.loads((root / 'cpu-gate.json').read_text())
        assert record['verdict'] == 'terminated' and record['exit'] == 143
        assert not gate.CHILDREN
    finally:
        gate.STOPPING.clear()
        gate.TERMINATED_SIGNAL = None


def test_child_path_resolves_rustup_before_fixture_changes_home(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    toolchain = home / '.rustup/toolchains/stable/bin'
    toolchain.mkdir(parents=True)
    for name in ('cargo', 'rustc'):
        binary = toolchain / name
        binary.write_text('#!/bin/sh\nprintf "resolved-toolchain\\n"\n')
        binary.chmod(0o755)
    rustup = home / '.cargo/bin/rustup'
    rustup.parent.mkdir(parents=True)
    rustup.write_text(f'#!/bin/sh\nprintf "%s\\n" "{toolchain / "cargo"}"\n')
    rustup.chmod(0o755)
    brew = tmp_path / 'brew/bin'
    brew.mkdir(parents=True)
    (brew / 'nasm').write_text('#!/bin/sh\nexit 0\n')
    (brew / 'nasm').chmod(0o755)
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', brew)
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'absent')
    path, receipt = gate.resolved_child_tools({'HOME': str(home), 'PATH': str(rustup.parent)})
    result = subprocess.run(['rustc', '-V'], env={'HOME': str(tmp_path / 'fixture-home'), 'PATH': path},
                            text=True, capture_output=True, check=True)
    assert result.stdout == 'resolved-toolchain\n'
    assert receipt['tools']['rustc'] == str(toolchain / 'rustc')
    assert receipt['tools']['nasm'] == str(brew / 'nasm')


def test_cache_stats_uses_configured_build_event_root(tmp_path, monkeypatch):
    root = tmp_path / 'head'
    stats = {'summary': {'local_hits': 12, 'remote_hits': 2, 'misses': 3}}
    calls = []
    def run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout=json.dumps(stats))
    monkeypatch.setattr(gate.subprocess, 'run', run)
    receipt = gate.compiler_cache_receipt({'CUTEAFD_KACHE_ACTIVE': '/kache',
                                          'KACHE_CONFIG': str(root / 'compiler-cache/config.toml')}, root / 'target', root)
    assert receipt['event_root'] == str(root)
    assert receipt['hits'] == 14 and receipt['misses'] == 3
    assert calls[-1] == ['/kache', '--json', 'stats', '--root', str(root), '--full']


def test_build_channel_waits_for_remote_descendants_to_stop(tmp_path):
    # Model docker exec/SSH: the remote supervisor and exporter belong to a
    # different session and receive only stdin EOF, not the caller's signal.
    supervisor = str(ROOT / 'scripts/build/build-process.py')
    remote = [sys.executable, supervisor, '--channel', '--grace', '0.5', '--',
              sys.executable, '-c', 'import os,signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); '
              'print(os.getpid(),flush=True); time.sleep(30)']
    relay = 'import subprocess,sys; sys.exit(subprocess.call(sys.argv[1:], start_new_session=True))'
    with subprocess.Popen([sys.executable, supervisor, '--pipe', '--grace', '3', '--',
                           sys.executable, '-c', relay, *remote], stdout=subprocess.PIPE, text=True) as process:
        import selectors
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ)
            assert selector.select(5)
            pid = int(process.stdout.readline())
        try:
            process.terminate()
            assert process.wait(timeout=5) == 143
            assert not Path(f'/proc/{pid}').exists()
        finally:
            if process.poll() is None:
                process.kill()


# Placement-input resolution: a checkout validates against the publication that records its own key.

def _publication_tree(tmp_path, edit=None):
    """A copy of this checkout's exporter sources and a store holding its publication."""
    import placement_publications as publications
    checkout = tmp_path / 'checkout'
    for relative in ('scripts/build', 'scripts/lib', 'python/tools', 'examples/configs', 'scripts/qualify/deepseek_v41'):
        shutil.copytree(ROOT / relative, checkout / relative, ignore=shutil.ignore_patterns('__pycache__'))
    for relative in ('third_party/sparkinfer.lock.json', 'benchmarks/current-matrix.json',
                     'native/cmake/shared/fp8_moe.cmake',
                     'rust/crates/cuteafd-loader/src/serving_capacity/spark_memory.json',
                     'rust/crates/cuteafd-core/src/dspark_verify.rs', 'rust/crates/cuteafd-core/src/serving_capacity.rs'):
        (checkout / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, checkout / relative)
    fingerprints = publications.checkout_fingerprints(checkout)
    home = tmp_path / 'home'
    builds = home / 'Developer/cuteafd/peerswarm.state/caches/builds'
    for kind, store in publications.STORES.items():
        for name, fingerprint in (('a' * 40, {**fingerprints[kind], 'source_tree_sha256': 'old'}),
                                  ('b' * 40, fingerprints[kind])):
            publication = builds / store / name
            (publication / 'share').mkdir(parents=True)
            (publication / 'share/PROGRAMS.json').write_text('{}')
            (publication / 'INPUTS.json').write_text(json.dumps(
                {'schema': 1, 'engine_commit': name, **fingerprint, 'exports': [], 'files': {}}, indent=2))
        (builds / store / 'current').symlink_to('a' * 40)  # current is newer dev; this branch is on an older base
    if edit:
        (checkout / edit).write_text((checkout / edit).read_text() + '\n# unpublished edit\n')
    return checkout, home


@pytest.fixture
def placement_lib(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / 'scripts/lib'))


def _placement_args(**overrides):
    return SimpleNamespace(**{'cargo': True, 'skip_live_planners': False, 'cargo_filter': None, 'full': True, **overrides})


def test_placement_branch_on_an_older_base_resolves_its_own_publication(tmp_path, placement_lib):
    checkout, home = _publication_tree(tmp_path)
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args())
    assert error is None
    store = home / 'Developer/cuteafd/peerswarm.state/caches/builds'
    assert record['all']['path'] == str(store / 'placement-inputs' / ('b' * 40) / 'share/PROGRAMS.json')
    assert record['v4']['path'] == str(store / 'v4-placement-inputs' / ('b' * 40))
    assert record['all']['how'] == 'matching publication' and record['all']['engine_commit'] == 'b' * 40
    env = gate.apply_placement_inputs({}, record)
    assert env['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] == record['all']['path']
    assert env['CUTEAFD_V4_PLACEMENT_INPUTS'] == record['v4']['path']
    # When current matches it is preferred.
    for kind in ('placement-inputs', 'v4-placement-inputs'):
        (store / kind / 'current').unlink()
        (store / kind / 'current').symlink_to('b' * 40)
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args())
    assert error is None and record['all']['how'] == record['v4']['how'] == 'current'


def test_placement_unpublished_exporter_edit_fails_fast_before_compiling(tmp_path, placement_lib, monkeypatch):
    checkout, home = _publication_tree(tmp_path, edit='python/tools/aot/package_exl3_aot.py')
    started = time.monotonic()
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args())
    assert time.monotonic() - started < 5
    assert 'no placement-inputs publication records' in error and 'python/tools/aot/package_exl3_aot.py' in error
    assert 'no v4-placement-inputs publication' in error and 'export-placement-inputs.py --output' in error
    assert record['all']['path'] is None
    # The default tier does not run live V4 planners: only the all-family inventory is required.
    _, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args(full=False))
    assert 'v4-placement-inputs' not in error and 'placement-inputs publication' in error
    # main() fails with a receipt before any lease or Cargo work.
    monkeypatch.setattr(gate, 'placement_inputs', REAL_PLACEMENT_INPUTS)
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setenv('HOME', str(home))
    for variable in gate.PLACEMENT_VARIABLES.values():  # a surrounding gate exports these
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('took a gate lease'))
    monkeypatch.setattr(gate, 'build_cargo', lambda *a, **k: pytest.fail('compiled'))
    monkeypatch.setattr(gate, 'cargo', lambda *a, **k: pytest.fail('compiled'))
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 't', '--source', str(ROOT)])
    monkeypatch.setattr(gate, '_placement_publications', lambda source: __import__('placement_publications'))
    monkeypatch.setattr(gate, 'placement_inputs', lambda source, env, args: REAL_PLACEMENT_INPUTS(checkout, env, args))
    assert gate.main() == 1
    receipt = json.loads((tmp_path / 'builds/t/cpu-gate.json').read_text())
    assert receipt['verdict'] == 'failed' and 'placement inputs: no placement-inputs publication' in receipt['error']


def test_placement_explicit_override_is_kept_only_when_it_matches(tmp_path, placement_lib):
    checkout, home = _publication_tree(tmp_path)
    store = home / 'Developer/cuteafd/peerswarm.state/caches/builds/placement-inputs'
    stale = str(store / ('a' * 40) / 'share/PROGRAMS.json')
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home), 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': stale},
                                          _placement_args(full=False))
    assert 'explicit CUTEAFD_DEPLOYMENT_TEST_PROGRAMS' in error and 'source_tree_sha256' in error
    good = str(store / ('b' * 40) / 'share/PROGRAMS.json')
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home), 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': good},
                                          _placement_args(full=False))
    assert error is None and record['all'] == dict(path=good, how='explicit CUTEAFD_DEPLOYMENT_TEST_PROGRAMS',
                                                    key=record['all']['key'], matches=True)
    assert gate.apply_placement_inputs({'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': good}, record)[
        'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] == good
    # Another file beside the set's own is not that set, whatever INPUTS.json two folders up says (review #462).
    other = store / ('b' * 40) / 'other/PROGRAMS.json'
    other.parent.mkdir()
    other.write_text('{}')
    for wrong in (other, store / ('b' * 40) / 'share/OTHER.json'):
        record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home), 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(wrong)},
                                              _placement_args(full=False))
        assert error and 'explicit CUTEAFD_DEPLOYMENT_TEST_PROGRAMS' in error, 'a file outside the set was accepted'
    # Given through a link: the real path is checked and used, so a link changed later changes nothing.
    link = tmp_path / 'link.json'
    link.symlink_to(good)
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home), 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(link)},
                                          _placement_args(full=False))
    link.unlink()
    link.symlink_to(stale)
    assert error is None and gate.apply_placement_inputs({'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(link)}, record)[
        'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] == good
    invalid = store / 'fake private directory'
    Path(good).parent.parent.rename(invalid)
    link.unlink()
    link.symlink_to(invalid / 'share/PROGRAMS.json')
    rejected, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home), 'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': str(link)},
                                            _placement_args(full=False))
    assert error and 'invalid path' in error and str(invalid) not in error
    assert rejected['all']['path'] is None
    invalid.rename(Path(good).parent.parent)
    # A set found through `current` is named by its own real path (placement_publications.resolve does this).
    for kind in ('placement-inputs', 'v4-placement-inputs'):
        (store.parent / kind / 'current').unlink()
        (store.parent / kind / 'current').symlink_to('b' * 40)
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args())
    assert error is None and record['all']['how'] == 'current' and record['all']['path'] == good
    assert record['v4']['path'] == str(store.parent / 'v4-placement-inputs' / ('b' * 40))


def test_placement_uses_only_the_gates_build_folder_and_never_an_unmatched_current(tmp_path, placement_lib):
    """With --source, the tested checkout's own store could hold another set (#122)."""
    checkout, home = _publication_tree(tmp_path)
    own_store = home / 'Developer/cuteafd/peerswarm.state/caches/builds'
    gate_builds = tmp_path / 'gate-builds'
    # The gate's store has only `current`, whose key is wrong. The checkout's own store matches.
    shutil.copytree(own_store, gate_builds, symlinks=True, ignore=shutil.ignore_patterns('b' * 40))
    env = {'HOME': str(home), 'CUTEAFD_BUILD_ROOT': str(gate_builds)}
    record, error = REAL_PLACEMENT_INPUTS(checkout, env, _placement_args())
    assert 'no placement-inputs publication records' in error and 'no v4-placement-inputs publication' in error
    assert record['all']['path'] is None and record['v4']['path'] is None
    # The reverse: the gate's store matches and the checkout's own store does not.
    (tmp_path / 'other').mkdir()
    matching = tmp_path / 'other/builds'
    shutil.copytree(own_store, matching, symlinks=True)
    for kind in ('placement-inputs', 'v4-placement-inputs'):
        (own_store / kind / ('b' * 40)).rename(tmp_path / f'moved-{kind}')
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args())
    assert error, 'the checkout store must not match by itself'
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home), 'CUTEAFD_BUILD_ROOT': str(matching)}, _placement_args())
    assert error is None and record['all']['path'] == str(matching / 'placement-inputs' / ('b' * 40) / 'share/PROGRAMS.json')
    assert record['v4']['path'] == str(matching / 'v4-placement-inputs' / ('b' * 40))


@pytest.mark.parametrize('skip', [False, True])
def test_a_filtered_run_uses_a_matching_set_or_a_path_that_cannot_exist(tmp_path, placement_lib, skip):
    """Never `current` with another key: most Rust tests that read it do not check its key."""
    checkout, home = _publication_tree(tmp_path)
    store = home / 'Developer/cuteafd/peerswarm.state/caches/builds'
    args = _placement_args(cargo_filter='some_test', skip_live_planners=skip)
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, args)
    env = gate.apply_placement_inputs({}, record)
    assert error is None and env['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] == \
        str(store / 'placement-inputs' / ('b' * 40) / 'share/PROGRAMS.json')
    for kind in ('placement-inputs', 'v4-placement-inputs'):  # only `current` is left, with the wrong key
        (store / kind / ('b' * 40)).rename(tmp_path / f'moved-{kind}')
    record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, args)
    env = gate.apply_placement_inputs({}, record)
    assert error is None and {kind: env[name] for kind, name in gate.PLACEMENT_VARIABLES.items()} == gate.NO_MATCHING_INPUTS
    # Without a key, nothing can match either.
    record, error = REAL_PLACEMENT_INPUTS(tmp_path / 'no-checkout', {'HOME': str(home)}, args)
    assert error is None and gate.apply_placement_inputs({}, record)['CUTEAFD_V4_PLACEMENT_INPUTS'] == \
        gate.NO_MATCHING_INPUTS['v4']


def test_placement_resolution_is_skipped_only_without_cargo(tmp_path, placement_lib):
    checkout, home = _publication_tree(tmp_path, edit='python/tools/aot/package_exl3_aot.py')
    for args in (_placement_args(cargo=False), _placement_args(cargo=False, cargo_filter='some_test'),
                 _placement_args(cargo=False, skip_live_planners=True)):
        record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, args)
        assert error is None and 'skipped' in record
    # Focused and --skip-live-planners runs: resolve when possible, never refuse, never `current`.
    for args in (_placement_args(cargo_filter='some_test'), _placement_args(skip_live_planners=True)):
        record, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, args)
        assert error is None and record['all']['path'] is None and record['v4']['path'] is None
        env = gate.apply_placement_inputs({}, record)
        assert {kind: env[name] for kind, name in gate.PLACEMENT_VARIABLES.items()} == gate.NO_MATCHING_INPUTS


@pytest.mark.parametrize('filtered', [False, True])
def test_a_skip_live_run_uses_only_a_set_whose_key_was_checked(tmp_path, placement_lib, monkeypatch, filtered):
    """Tests outside the planner lists read the set too (launch_parity). Unfiltered --skip-live-planners
    runs used `current`, or an inherited setting, without a check (review #450)."""
    checkout, home = _publication_tree(tmp_path)
    store = home / 'Developer/cuteafd/peerswarm.state/caches/builds'
    current = str(store / 'placement-inputs/current/share/PROGRAMS.json')  # exists, with another key
    stale = str(store / 'placement-inputs' / ('a' * 40) / 'share/PROGRAMS.json')
    good = str(store / 'placement-inputs' / ('b' * 40) / 'share/PROGRAMS.json')
    args = _placement_args(skip_live_planners=True, cargo_filter='some_test' if filtered else None, full=False)

    def used(source, inherited):
        """What Cargo is given for the all-family set, through the gate's own steps."""
        env = {'HOME': str(home), **inherited}
        record, error = REAL_PLACEMENT_INPUTS(source, env, args)
        if error:
            return error
        (tmp_path / 'logs').mkdir(exist_ok=True)
        envs = []
        _fake(monkeypatch, [(0, BUILD_OK), (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])

        def run_logged(cmd, path, env, cwd, timeout):
            envs.append(env)
            Path(path).write_text(BUILD_OK)
            return 0, 1.
        monkeypatch.setattr(gate, 'run_logged', run_logged)
        gate.cargo(source, tmp_path, SimpleNamespace(**{**vars(ARGS), **vars(args)}), gate.apply_placement_inputs(env, record))
        return envs[0]['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS']

    assert Path(current).is_file() and Path(stale).is_file(), 'the wrong sets must exist, or this test proves nothing'
    assert used(checkout, {}) == good
    assert used(checkout, {'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': good}) == good
    assert 'explicit CUTEAFD_DEPLOYMENT_TEST_PROGRAMS' in used(checkout, {'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': stale})
    # A checkout whose key cannot be computed (an older --source): nothing was checked, so nothing is used.
    for inherited in ({}, {'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': stale}, {'CUTEAFD_DEPLOYMENT_TEST_PROGRAMS': current}):
        assert used(tmp_path / 'no-checkout', inherited) == gate.NO_MATCHING_INPUTS['all'], 'an unchecked set was used'
    for kind in ('placement-inputs', 'v4-placement-inputs'):  # only `current` is left, with the wrong key
        (store / kind / ('b' * 40)).rename(tmp_path / f'moved-{kind}')
    assert used(checkout, {}) == gate.NO_MATCHING_INPUTS['all'], 'a set with another key was used'
    # A full run still stops.
    _, error = REAL_PLACEMENT_INPUTS(checkout, {'HOME': str(home)}, _placement_args(full=False))
    assert 'no placement-inputs publication records' in error
    _, error = REAL_PLACEMENT_INPUTS(tmp_path / 'no-checkout', {'HOME': str(home)}, _placement_args(full=False))
    assert 'cannot compute placement inputs key' in error


def test_placement_key_matches_the_real_checkout_and_its_current_publication():
    sys.path.insert(0, str(ROOT / 'scripts/lib'))
    import placement_publications as publications
    fingerprints = publications.checkout_fingerprints(ROOT)
    assert set(fingerprints) == {'all', 'v4'}
    assert set(fingerprints['v4']['engine_sources_sha256']) <= set(fingerprints['all']['engine_sources_sha256'])
    assert publications.inputs_key(fingerprints['all']) == publications.inputs_key(json.loads(json.dumps(fingerprints['all'])))


def test_merge_installed_planners_are_unique_in_input_tests_and_match_programs_errors():
    assert len(gate.MERGE_INSTALLED_PLANNERS) == len(set(gate.MERGE_INSTALLED_PLANNERS))
    assert set(gate.MERGE_INSTALLED_PLANNERS) <= set(gate.INSTALLED_INPUT_TESTS)
    assert not set(gate.MERGE_INSTALLED_PLANNERS).intersection(gate.FULL_TESTS)
    for sample in (
        'required installed PROGRAMS.json missing: /tmp/PROGRAMS.json',
        'required installed PROGRAMS.json: /tmp/PROGRAMS.json',
    ):
        assert [code for code, pattern in gate.PLACEMENT_INPUT_REASONS if pattern.search(sample)] == \
            ['missing-programs-manifest']


@pytest.mark.parametrize('cpus,mem_gib,cap', [(64, 183, 21), (24, 94, 8), (24, 30, 5), (2, 4, 1)])
def test_host_test_capacity_derives_from_cores_and_memory(monkeypatch, cpus, mem_gib, cap):
    monkeypatch.delenv('CUTEAFD_TEST_THREAD_CAP', raising=False)
    monkeypatch.setattr(gate.os, 'cpu_count', lambda: cpus)
    pages = {'SC_PAGE_SIZE': 4096, 'SC_PHYS_PAGES': mem_gib * (1 << 30) // 4096}
    monkeypatch.setattr(gate.os, 'sysconf', lambda name: pages[name])
    assert gate.host_test_capacity() == cap
    monkeypatch.setenv('CUTEAFD_TEST_THREAD_CAP', '3')
    assert gate.host_test_capacity() == 3


def test_default_budget_and_suite_split_respect_the_host_cap(monkeypatch):
    monkeypatch.delenv('CUTEAFD_TEST_JOBS', raising=False)
    monkeypatch.delenv('CUTEAFD_TEST_THREAD_CAP', raising=False)
    monkeypatch.setattr(gate.os, 'cpu_count', lambda: 24)
    pages = {'SC_PAGE_SIZE': 4096, 'SC_PHYS_PAGES': 94 * (1 << 30) // 4096}
    monkeypatch.setattr(gate.os, 'sysconf', lambda name: pages[name])
    assert gate.default_test_jobs() == 12  # min(24 // 2, 2 * 8)
    # The #581 shape: cargo alone at --jobs 20 on maxq runs 8 test threads, not 20.
    assert gate.suite_jobs(20, False, gate.host_test_capacity()) == (8, 8)
    assert gate.suite_jobs(16, True, gate.host_test_capacity()) == (8, 8)
    assert gate.suite_jobs(16, True, 21) == (8, 8)  # raptor's usual --jobs 16 is unchanged
    assert gate.suite_jobs(5, True, 21) == (2, 3)
    monkeypatch.setenv('CUTEAFD_TEST_JOBS', '6')
    assert gate.default_test_jobs() == 6

@pytest.mark.parametrize('second', [
    'test result: oktest b ... ok',
    'test result: FAILEDtest b ... FAILED',
])
def test_garbled_cargo_binary_summary_blocks_base_comparison(second):
    first = ('     Running unittests src/lib.rs (target/one)\n'
             'running 2 tests\ntest shared ... FAILED\n'
             'test result: FAILED. 1 passed; 1 failed; 0 ignored\n')
    text = first + '     Running tests/two.rs (target/two)\nrunning 1 test\n' + second
    totals = [tuple(map(int, m)) for m in gate.CARGO_RESULT.findall(text)]
    assert gate.cargo_summaries_complete(first, totals)
    assert not gate.cargo_summaries_complete(text, totals)
    head = dict(suite='cargo', status='failed', passed=1, failed=1, failing=['shared'],
                exit=101, ids_certain=False)
    base = dict(head, ids_certain=True)
    record = dict(suites=[head], base=dict(suites=[base]))
    gate.compare_suites(record, SimpleNamespace(cargo=True))
    assert record['verdict'] == 'failed'
    assert record['new_failing'] == {'cargo': None}


def test_each_checkout_has_its_own_test_policy(tmp_path):
    source = tmp_path / 'base'
    script = source / 'scripts/dev/cpu-gate'
    script.parent.mkdir(parents=True)
    script.write_text("LIVE_PLANNERS = ('old::live',)\nINSTALLED_PLANNERS = ()\n"
                      "FULL_TESTS = ('old::test', *LIVE_PLANNERS)\n"
                      "MERGE_INSTALLED_PLANNERS = ('old::merge',)\n")
    args = SimpleNamespace(base='fixture')
    assert gate.test_policy(source, args)['FULL_TESTS'] == ('old::test', 'old::live')
    assert gate.test_policy(ROOT, args)['FULL_TESTS'] == gate.FULL_TESTS
    script.write_text("FULL_TESTS = arbitrary_call()\n")
    with pytest.raises((ValueError, KeyError)):
        gate.test_policy(source, args)


def test_relaxed_summary_says_no_placement_publication_matches():
    record = {'task': 't', 'verdict': 'failed', 'head': 'a' * 40, 'dirty': False, 'suites': [
        {'suite': 'cargo', 'status': 'failed', 'failed': 21,
         'placement_inputs': {'all': {'key': 'k' * 64, 'how': None, 'path': None},
                              'v4': {'key': 'unknown', 'how': None, 'path': None}}}]}
    text = gate.render(record)
    assert f"No placement publication matches inputs key {'k' * 16} (all)" in text
    assert 'matches inputs key unknown (v4)' in text
    assert 'failures (about 21) are expected until master publishes at landing' in text
    assert gate.NO_MATCHING_INPUTS['all'] in text and 'export-placement-inputs.py' in text
    record['suites'][0]['placement_inputs']['all'] = {'key': 'k' * 64, 'how': 'latest', 'path': '/p/share/PROGRAMS.json'}
    assert 'No placement publication matches inputs key kkkk' not in gate.render(record)


def test_parse_locks_held_matches_peerswarm_csv_format():
    assert gate.parse_locks_held({}) == []
    assert gate.parse_locks_held({'PEERSWARM_LOCKS_HELD': ''}) == []
    assert gate.parse_locks_held({'PEERSWARM_LOCKS_HELD': ' ,  , '}) == []
    assert gate.parse_locks_held({'PEERSWARM_LOCKS_HELD': ' build , cpu-gate.lock, build '}) == ['build', 'cpu-gate']
    assert gate.parse_locks_held({'CUTEAFD_HW_LOCKS_HELD': 'gpu0,sparks'}) == ['gpu0', 'sparks']
    assert gate.parse_locks_held({'PEERSWARM_LOCKS_HELD': '', 'CUTEAFD_HW_LOCKS_HELD': 'gpu0'}) == ['gpu0']
    assert gate.parse_locks_held({'PEERSWARM_LOCKS_HELD': '  ', 'CUTEAFD_HW_LOCKS_HELD': 'gpu0'}) == ['gpu0']


@pytest.mark.parametrize('env_vars, argv, expected_held, expected_missing', [
    ({'PEERSWARM_LOCKS_HELD': 'cpu-gate'}, ['--cargo'], 'holding cpu-gate', 'does not hold build'),
    ({'PEERSWARM_LOCKS_HELD': 'cpu-gate'}, [], 'holding cpu-gate', 'does not hold build'),
    ({'PEERSWARM_LOCKS_HELD': 'cpu-gate'}, ['--benches'], 'holding cpu-gate', 'does not hold build'),
    ({'PEERSWARM_LOCKS_HELD': 'gpu0'}, ['--scripts'], 'holding gpu0', 'does not hold cpu-gate'),
    ({'PEERSWARM_LOCKS_HELD': 'gpu0'}, ['--cargo'], 'holding gpu0', 'does not hold build, cpu-gate'),
    ({'PEERSWARM_LOCKS_HELD': 'gpu0'}, ['--cargo', 'focused_test'], 'holding gpu0', 'does not hold build'),
    ({'PEERSWARM_LOCKS_HELD': 'build'}, ['--cargo'], 'holding build', 'does not hold cpu-gate'),
    ({'CUTEAFD_HW_LOCKS_HELD': 'cpu-gate'}, ['--cargo'], 'holding cpu-gate', 'does not hold build'),
    ({'PEERSWARM_LOCKS_HELD': '', 'CUTEAFD_HW_LOCKS_HELD': 'cpu-gate'}, ['--cargo'], 'holding cpu-gate', 'does not hold build'),
    ({'PEERSWARM_LOCKS_HELD': 'fakeharmless122'}, ['--cargo'], 'holding other-lock', 'does not hold build, cpu-gate'),
])
def test_startup_refuses_outer_lease_missing_required_locks(
    tmp_path, monkeypatch, capsys, env_vars, argv, expected_held, expected_missing
):
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('took a gate lease'))
    monkeypatch.setattr(gate, 'run_gate', lambda *a, **k: pytest.fail('started the gate'))
    for name in ('PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD', 'PEERSWARM_HOST_ROLE', 'PEERSWARM_REMOTE_FENCE_ID'):
        monkeypatch.delenv(name, raising=False)
    for name, value in env_vars.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'nested-probe', *argv])
    assert gate.main() == gate.HWLOCK.NESTED_EXIT
    err = capsys.readouterr().err
    assert 'nested-lock-refused:' in err
    assert expected_held in err and expected_missing in err
    assert gate.NESTED_LOCK_GUIDANCE in err
    assert 'fakeharmless122' not in err
    assert not (tmp_path / 'builds/nested-probe').exists()


@pytest.mark.parametrize('env_vars, argv', [
    ({'PEERSWARM_LOCKS_HELD': 'cpu-gate'}, ['--scripts']),
    ({'PEERSWARM_LOCKS_HELD': 'build,cpu-gate'}, ['--cargo']),
    ({'PEERSWARM_LOCKS_HELD': 'cpu-gate,build'}, []),
    ({'PEERSWARM_LOCKS_HELD': 'build,cpu-gate'}, ['--benches']),
    ({'PEERSWARM_LOCKS_HELD': 'build'}, ['--cargo', 'focused_test']),
    ({'PEERSWARM_LOCKS_HELD': 'gpu0'}, ['--scripts', 'scripts/tests/test_cpu_gate.py']),
    ({'PEERSWARM_LOCKS_HELD': ''}, ['--cargo']),
    ({'PEERSWARM_HOST_ROLE': 'worker', 'PEERSWARM_LOCKS_HELD': 'maxq-build', 'PEERSWARM_REMOTE_FENCE_ID': '12:34'},
     ['--cargo']),
])
def test_startup_allows_outer_lease_that_covers_required_locks(tmp_path, monkeypatch, env_vars, argv):
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate.signal, 'signal', lambda *a: None)
    monkeypatch.setattr(gate, 'gate_lease', lambda: gate.nullcontext(None))
    ran = []
    monkeypatch.setattr(gate, 'run_gate', lambda args, root: ran.append(True) or 0)
    for name in ('PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD', 'PEERSWARM_HOST_ROLE', 'PEERSWARM_REMOTE_FENCE_ID'):
        monkeypatch.delenv(name, raising=False)
    for name, value in env_vars.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'allowed-probe', *argv])
    assert gate.main() == 0 and ran == [True]


def test_compile_failure_exit_77_explains_nested_lock_refusal(tmp_path, monkeypatch):
    (tmp_path / 'logs').mkdir()
    # 1. Without any peerswarm refusal line in cargo-build.log (and through gate.cargo()).
    empty_log = tmp_path / 'logs/empty-build.log'
    empty_log.write_text('')
    message = gate.compile_failure(empty_log, 77)
    assert message.startswith('nested-lock-refused:')
    assert 'does not hold build' in message
    assert gate.NESTED_LOCK_GUIDANCE in message
    assert f'(exit 77; private log {empty_log})' in message
    assert 'missing or unsuccessful build-finished event' not in message

    _fake(monkeypatch, [(77, '')])
    result = gate.cargo(ROOT, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and result['build_exit'] == 77
    assert 'nested-lock-refused:' in result['error']
    assert 'missing or unsuccessful build-finished event' not in result['error']

    # 2. With PeerSwarm #304 refusal line naming outer job and missing lock; secret job name stays private.
    refusal_log = tmp_path / 'logs/refusal-build.log'
    refusal_log.write_text(
        'peerswarm resource: refusing nested lock acquisition for ["build"]: '
        'this command already runs inside ticket #99 on ["cpu-gate"] held by job #42 '
        "'SECRET_JOB_NAME_306' (PID 1234), which does not hold [\"build\"]. "
        'A command inside a lease may only re-request locks that lease holds.\n'
    )
    detailed = gate.compile_failure(refusal_log, 77)
    assert detailed.startswith('nested-lock-refused: outer job #42 (ticket #99) holds cpu-gate and does not hold build.')
    assert gate.NESTED_LOCK_GUIDANCE in detailed
    assert 'SECRET_JOB_NAME_306' not in detailed
    assert 'missing or unsuccessful build-finished event' not in detailed

    # 3. Direct resource exec refusal (no outer job), enclosing gate refusal, and shared-vs-exclusive refusal.
    for text, expected in (
        ('peerswarm resource: refusing nested lock acquisition for ["build"]: '
         'this command already runs inside ticket #15 on ["gpu0"] held by \'user\' (PID 7), '
         'which does not hold ["build"].\n',
         'nested-lock-refused: outer lease (ticket #15) holds gpu0 and does not hold build.'),
        ("peerswarm resource: refusing nested lock 'build' inside enclosing gate ticket #11 "
         'on ["cpu-gate"] held by job #5 \'gate\' (PID 12) which only declares ["cpu-gate"]\n',
         'nested-lock-refused: outer job #5 (ticket #11) holds cpu-gate and does not hold build.'),
        ('peerswarm resource: refusing nested --exclusive lock acquisition for ["build"]: '
         'this command already runs inside ticket #20 on ["build"] held by job #8 \'shared\' (PID 9), '
         'a shared (non-exclusive) lease.\n',
         'nested-lock-refused: outer job #8 (ticket #20) is a shared (non-exclusive) lease on build.'),
        ('peerswarm resource: refusing nested lock acquisition for ["cpu-gate"]\n',
         'nested-lock-refused: outer PeerSwarm lease does not hold cpu-gate.'),
    ):
        refusal_log.write_text(text)
        out = gate.compile_failure(refusal_log, 77)
        assert out.startswith(expected) and gate.NESTED_LOCK_GUIDANCE in out

    # 4. Worker-mode exit-77 refusal never leaks fence IDs, hostnames or claim paths.
    refusal_log.write_text(
        'peerswarm resource: worker mode refused lock ["build"]: parent lease \'990122:990123\' '
        "is not active (parent claim directory '/nonexistent/fakeclaim122' does not exist)\n"
    )
    worker_out = gate.compile_failure(refusal_log, 77)
    assert worker_out.startswith('nested-lock-refused: worker mode refused the build lock')
    assert gate.WORKER_LEASE_GUIDANCE in worker_out
    assert '990122:990123' not in worker_out and 'fakeclaim122' not in worker_out


def test_gate_lease_nested_refusal_reports_exit_77_receipt(tmp_path, monkeypatch):
    """If PEERSWARM_LOCKS_HELD was stripped before startup and gate_lease hits exit 77, report nested-lock-refused."""
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate.signal, 'signal', lambda *a: None)
    for name in ('PEERSWARM_LOCKS_HELD', 'CUTEAFD_HW_LOCKS_HELD', 'PEERSWARM_HOST_ROLE', 'PEERSWARM_REMOTE_FENCE_ID'):
        monkeypatch.delenv(name, raising=False)

    @contextlib.contextmanager
    def refused_hold(*a, **k):
        raise ValueError('nested lock acquisition refused for cpu-gate')
        yield

    monkeypatch.setattr(gate.HWLOCK, 'hold', refused_hold)
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'lease-77', '--scripts'])
    assert gate.main() == gate.HWLOCK.NESTED_EXIT
    receipt = json.loads((tmp_path / 'builds/lease-77/cpu-gate.json').read_text())
    assert receipt['verdict'] == 'failed' and receipt['exit'] == gate.HWLOCK.NESTED_EXIT
    assert receipt['error'].startswith('nested-lock-refused:') and 'does not hold cpu-gate' in receipt['error']


def test_gate_lease_does_not_reclassify_post_acquisition_value_error(monkeypatch):
    """A matching ValueError raised inside the body after gate_lease acquires must propagate unchanged."""
    exited = []

    @contextlib.contextmanager
    def ok_hold(*a, **k):
        try:
            yield {'slots': {'cpu-gate': [1]}, 'ticket_seq': 42}
        finally:
            exited.append(True)

    monkeypatch.setattr(gate.HWLOCK, 'hold', ok_hold)
    with pytest.raises(ValueError, match='nested lock acquisition refused inside body'):
        with gate.gate_lease():
            raise ValueError('nested lock acquisition refused inside body')
    assert exited == [True]


def test_gate_lease_exclusive_refusal_does_not_claim_held_cpu_gate_missing(monkeypatch):
    """When cpu-gate is already held shared and maxq requests exclusive cpu-gate, report exclusivity conflict."""
    monkeypatch.setenv('PEERSWARM_LOCKS_HELD', 'cpu-gate')

    @contextlib.contextmanager
    def refused_exclusive(*a, **k):
        raise ValueError('nested lock acquisition refused for cpu-gate')
        yield

    monkeypatch.setattr(gate.HWLOCK, 'hold', refused_exclusive)
    with pytest.raises(gate.NestedLockRefused) as exc_info:
        with gate.gate_lease(slots=1):
            pass
    msg = str(exc_info.value)
    assert msg.startswith('nested-lock-refused:')
    assert 'exclusive cpu-gate lease' in msg
    assert 'does not hold cpu-gate' not in msg


def test_subprocess_startup_refuses_nested_lease_through_restart_clean(tmp_path):
    """End-to-end entry()/restart_clean()/main() stops fast with exit 77 and creates no build dir."""
    builds_dir = tmp_path / 'builds'
    env = {
        **os.environ,
        'HOME': str(tmp_path),
        'CUTEAFD_BUILD_ROOT': str(builds_dir),
        'PEERSWARM_LOCKS_HELD': 'cpu-gate',
    }
    env.pop('PEERSWARM_HOST_ROLE', None)
    env.pop('PEERSWARM_REMOTE_FENCE_ID', None)
    done = subprocess.run(
        [sys.executable, str(ROOT / 'scripts/dev/cpu-gate'), '--task', 'nested-subproc', '--cargo'],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert done.returncode == gate.HWLOCK.NESTED_EXIT
    assert 'nested-lock-refused:' in done.stderr
    assert 'holding cpu-gate that does not hold build' in done.stderr
    assert gate.NESTED_LOCK_GUIDANCE in done.stderr
    assert not (builds_dir / 'nested-subproc').exists()


def test_contending_acquire_scratch_and_overflow_target_never_unlink_live_lock(tmp_path):
    """Failed LOCK_EX acquisition on run-* scratch or overflow target must close fd and re-raise
    without unlinking the live owner's lock file or disturbing its flock."""
    import fcntl as _fcntl

    head = tmp_path / 'task/head'
    head.mkdir(parents=True)

    # 1. acquire_scratch_dir contention with identical run_id preserves the live lock inode and flock.
    with gate.acquire_scratch_dir(head, 'dup11112222') as run_tmp:
        marker = run_tmp / 'owner.txt'
        marker.write_text('alive')
        run_lock = head / 'tmp/.run-dup11112222.lock'
        orig_stat = os.lstat(run_lock)

        fds_before = len(os.listdir('/proc/self/fd'))
        with pytest.raises(BlockingIOError):
            with gate.acquire_scratch_dir(head, 'dup11112222'):
                pytest.fail('contending acquire_scratch_dir unexpectedly succeeded')
        assert len(os.listdir('/proc/self/fd')) == fds_before

        after_stat = os.lstat(run_lock)
        assert (after_stat.st_dev, after_stat.st_ino) == (orig_stat.st_dev, orig_stat.st_ino)
        assert marker.read_text() == 'alive'
        probe_fd = os.open(run_lock, os.O_RDWR | os.O_CLOEXEC)
        try:
            with pytest.raises(BlockingIOError):
                _fcntl.flock(probe_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
        finally:
            os.close(probe_fd)
    assert not (head / 'tmp/run-dup11112222').exists()
    assert not (head / 'tmp/.run-dup11112222.lock').exists()

    # 2. acquire_target_dir overflow contention with identical run_id preserves the live lock inode and flock.
    primary_lock = head / '.target-cpu-gate-kache.lock'
    primary_fd = os.open(primary_lock, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    _fcntl.flock(primary_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
    try:
        with gate.acquire_target_dir(head, 'target-cpu-gate', 'kache', 'dup33334444') as overflow_dir:
            assert overflow_dir.name == 'target-cpu-gate-kache-dup33334444'
            obj = overflow_dir / 'owner.o'
            obj.write_text('owned')
            overflow_lock = head / '.target-cpu-gate-kache-dup33334444.lock'
            orig_stat = os.lstat(overflow_lock)

            fds_before = len(os.listdir('/proc/self/fd'))
            with pytest.raises(BlockingIOError):
                with gate.acquire_target_dir(head, 'target-cpu-gate', 'kache', 'dup33334444'):
                    pytest.fail('contending overflow acquire_target_dir unexpectedly succeeded')
            assert len(os.listdir('/proc/self/fd')) == fds_before

            after_stat = os.lstat(overflow_lock)
            assert (after_stat.st_dev, after_stat.st_ino) == (orig_stat.st_dev, orig_stat.st_ino)
            assert obj.read_text() == 'owned'
            probe_fd = os.open(overflow_lock, os.O_RDWR | os.O_CLOEXEC)
            try:
                with pytest.raises(BlockingIOError):
                    _fcntl.flock(probe_fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            finally:
                os.close(probe_fd)
        assert not (head / 'target-cpu-gate-kache-dup33334444').exists()
        assert not (head / '.target-cpu-gate-kache-dup33334444.lock').exists()
    finally:
        os.close(primary_fd)


def test_clean_scratch_opens_locks_rdwr_with_ro_fallback_and_fails_closed_on_flock_oserror(tmp_path, monkeypatch):
    """clean_scratch opens lockfiles O_RDWR (for Linux NFS LOCK_EX), falls back to O_RDONLY on EACCES/EROFS,
    and fails closed without deleting or crashing if flock raises EBADF/EOPNOTSUPP."""
    import errno as _errno
    import fcntl as _fcntl

    root = tmp_path / 'task'
    head = root / 'head'
    run_dir = head / 'tmp/run-dead11112222'
    legacy = head / 'tmp/legacy-entry'
    overflow = head / 'target-cpu-gate-kache-dead33334444'
    for d in (run_dir, legacy, overflow):
        d.mkdir(parents=True)
        (d / 'data').write_text(d.name)
    run_lock = head / 'tmp/.run-dead11112222.lock'
    tmp_lock = head / '.tmp.lock'
    overflow_lock = head / '.target-cpu-gate-kache-dead33334444.lock'
    for lp in (run_lock, tmp_lock, overflow_lock):
        lp.write_text('')

    # 1. Simulated EBADF / EOPNOTSUPP on flock fails closed: nothing deleted, no crash, zero fd leaks.
    for err_no in (_errno.EBADF, _errno.EOPNOTSUPP):
        open_flags_seen = []
        real_open = os.open

        def record_open(path, flags, *args, **kwargs):
            if str(path).endswith('.lock'):
                open_flags_seen.append(flags)
            return real_open(path, flags, *args, **kwargs)

        def fail_flock(fd, op):
            raise OSError(err_no, os.strerror(err_no))

        fds_before = len(os.listdir('/proc/self/fd'))
        with monkeypatch.context() as mp:
            mp.setattr(os, 'open', record_open)
            mp.setattr(_fcntl, 'flock', fail_flock)
            removed = gate.clean_scratch(root)
        assert len(os.listdir('/proc/self/fd')) == fds_before
        assert removed == []
        assert open_flags_seen and all((f & os.O_RDWR) == os.O_RDWR for f in open_flags_seen)
        assert (run_dir / 'data').read_text() == run_dir.name
        assert (legacy / 'data').read_text() == legacy.name
        assert (overflow / 'data').read_text() == overflow.name
        assert run_lock.is_file() and tmp_lock.is_file() and overflow_lock.is_file()

    # 2. EACCES/EROFS on O_RDWR falls back to O_RDONLY cleanly on local filesystems.
    real_open = os.open
    fallback_seen = []

    def eacces_on_rdwr(path, flags, *args, **kwargs):
        if str(path).endswith('.lock') and (flags & os.O_RDWR) == os.O_RDWR:
            fallback_seen.append(('rdwr_denied', str(path)))
            raise PermissionError(_errno.EACCES, 'Permission denied', str(path))
        if str(path).endswith('.lock'):
            fallback_seen.append(('rdonly_ok', str(path)))
        return real_open(path, flags, *args, **kwargs)

    fds_before = len(os.listdir('/proc/self/fd'))
    with monkeypatch.context() as mp:
        mp.setattr(os, 'open', eacces_on_rdwr)
        removed = gate.clean_scratch(root)
    assert len(os.listdir('/proc/self/fd')) == fds_before
    assert any(tag == 'rdwr_denied' for tag, _ in fallback_seen)
    assert any(tag == 'rdonly_ok' for tag, _ in fallback_seen)
    assert str(overflow) in removed and not overflow.exists() and not overflow_lock.exists()
    assert not run_dir.exists() and not run_lock.exists() and not (head / 'tmp').exists()


def test_phase_a_build_lease_acquired_and_released_strictly_before_cpu_gate_lease(tmp_path, monkeypatch):
    """Phase A runs ALL cargo/nextest commands inside --locks build; Phase B holds ONLY cpu-gate; target flock stays held."""
    import fcntl as _fcntl

    events = []
    held_locks = set()
    target_dir_seen = []
    listed = ''.join(f'{name}: test\n' for name in {*gate.FULL_TESTS, *gate.MERGE_INSTALLED_PLANNERS})

    def fake_exec_argv(locks, command, **kwargs):
        return ['fake-hwlock', ','.join(locks), '--', *command]

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if stderr_path is not None:
            Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
            Path(stderr_path).write_text('')
        if cmd[0] == 'fake-hwlock':
            locks = cmd[1].split(',')
            assert locks == ['build'], f'Phase A requested unexpected locks: {locks}'
            assert 'cpu-gate' not in held_locks, f'cpu-gate held while acquiring {locks}: {events}'
            held_locks.update(locks)
            target_dir_seen.append(Path(env['CARGO_TARGET_DIR']))
            if '--no-run' in cmd:
                events.append('phase-a:build')
                Path(log_path).write_text(BUILD_OK)
            elif '--list' in cmd:
                events.append('phase-a:inventory')
                Path(log_path).write_text(listed)
            elif 'metadata' in cmd:
                events.append('phase-a:cargo-meta')
                Path(log_path).write_text('{}')
            elif '--list-type' in cmd:
                events.append('phase-a:nextest-list')
                Path(log_path).write_text('{}')
            else:
                pytest.fail(f'unexpected build-locked command: {cmd}')
            held_locks.difference_update(locks)
            return 0, 1.0
        # Zero unlocked cargo/nextest calls may run in Phase A before cpu-gate is held.
        assert 'cpu-gate' in held_locks and 'build' not in held_locks, (
            f'unlocked command ran outside cpu-gate/build contract: cmd={cmd}, held={held_locks}, events={events}'
        )
        if 'nextest' in cmd and 'run' in cmd:
            assert '--cargo-metadata' in cmd and '--binaries-metadata' in cmd
            assert '--workspace' not in cmd and '--locked' not in cmd
            # Verify primary target flock is STILL held across Phase A -> Phase B.
            lock_path = gate._target_lock_path(target_dir_seen[0].parent, target_dir_seen[0].name)
            fd = os.open(lock_path, os.O_RDWR)
            try:
                with pytest.raises(BlockingIOError):
                    _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            finally:
                os.close(fd)
            events.append('phase-b:nextest-run')
            Path(log_path).write_text('')
            return 0, 1.0
        if '--doc' in cmd:
            events.append('phase-b:doc')
            Path(log_path).write_text('test result: ok. 2 passed; 0 failed; 0 ignored\n')
            return 0, 0.5
        events.append('phase-b:other')
        Path(log_path).write_text('test result: ok. 1 passed; 0 failed; 0 ignored\n')
        return 0, 0.5

    @contextlib.contextmanager
    def fake_gate_lease():
        assert 'build' not in held_locks, f'build still held when acquiring cpu-gate: {events}'
        events.append('cpu-gate:enter')
        held_locks.add('cpu-gate')
        try:
            yield {'slot': 0, 'slots': 3, 'ticket': 101, 'wait_s': 0.0}
        finally:
            held_locks.discard('cpu-gate')
            events.append('cpu-gate:exit')

    def fake_scripts(source, root, args, env):
        assert 'cpu-gate' in held_locks and 'build' not in held_locks, f'bad locks in pytest: {held_locks}'
        events.append('phase-b:pytest')
        return dict(suite='scripts', status='pass', passed=5, failed=0, skipped=0, failing=[], exit=0, test_s=1)

    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', fake_exec_argv)
    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    monkeypatch.setattr(gate, 'gate_lease', fake_gate_lease)
    monkeypatch.setattr(gate, 'scripts', fake_scripts)
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(10, 0, 0)], []))
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'a' * 40 if 'rev-parse' in cmd else '')

    args = SimpleNamespace(**vars(ARGS), cargo=True, scripts=True, benches=False, cargo_filter=None,
                           pytest_target='scripts/tests', jobs=4, full=False, slow=False)
    record = gate.gate(ROOT, tmp_path / 'head', args, take_lease=True)
    assert record['status'] == 'pass'
    assert record['gate_lease'] == {'slot': 0, 'slots': 3, 'ticket': 101, 'wait_s': 0.0}
    assert events[:5] == ['phase-a:build', 'phase-a:inventory', 'phase-a:cargo-meta', 'phase-a:nextest-list', 'cpu-gate:enter']
    assert events.index('cpu-gate:enter') < events.index('phase-b:nextest-run') < events.index('cpu-gate:exit')
    assert events.index('cpu-gate:enter') < events.index('phase-b:pytest') < events.index('cpu-gate:exit')


def test_phase_a_inventory_and_nextest_metadata_run_inside_build_lock_with_consistent_env(tmp_path, monkeypatch):
    """All Phase A cargo/nextest commands run under --locks build with identical keep_only env (zero unlocked calls)."""
    listed = ''.join(f'{name}: test\n' for name in {*gate.FULL_TESTS, *gate.MERGE_INSTALLED_PLANNERS})
    seen = []

    def fake_exec_argv(locks, command, **kwargs):
        return ['fake-hwlock', ','.join(locks), str(kwargs.get('nice')), '--', *command]

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if stderr_path is not None:
            Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
            Path(stderr_path).write_text('')
        seen.append((cmd, dict(env)))
        if '--no-run' in cmd:
            Path(log_path).write_text(BUILD_OK)
        elif '--list' in cmd:
            Path(log_path).write_text(listed)
        elif 'metadata' in cmd or '--list-type' in cmd:
            Path(log_path).write_text('{}')
        else:
            Path(log_path).write_text('test result: ok. 2 passed; 0 failed; 0 ignored\n')
        return 0, 0.5

    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', fake_exec_argv)
    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: {**env, 'RUSTC_WRAPPER': '/bin/kache'})
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'kache', 'hits': 1, 'misses': 0})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(2, 0, 0)], []))
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setenv('PEERSWARM_RESOURCE_TICKET', '999')

    args = SimpleNamespace(**vars(ARGS), cargo_filter=None, full=False, slow=False, keep=False)
    result = gate.cargo(ROOT, tmp_path / 'head', args, {'HOME': str(tmp_path), 'CARGO_NET_OFFLINE': 'true'})
    assert result['status'] == 'pass'

    phase_a = seen[:4]
    phase_b = seen[4:]
    assert len(phase_a) == 4 and len(phase_b) == 2
    keep_sets = []
    for cmd, env in phase_a:
        assert cmd[:4] == ['fake-hwlock', 'build', '19', '--'], f'Phase A step not inside build lock: {cmd}'
        assert 'PEERSWARM_RESOURCE_TICKET' in env, 'lock command needs lock_env'
        keep_idx = cmd.index('-c') + 2
        kept = set(cmd[keep_idx].split(','))
        assert 'CARGO_TARGET_DIR' in kept and 'CARGO_BUILD_JOBS' in kept and 'RUSTC_WRAPPER' in kept
        assert not (kept & set(gate.privacy.LOCK_NAMES)), f'lease var leaked into keep_only: {kept}'
        assert 'CUTEAFD_TEST_PYTHON' not in kept
        keep_sets.append(kept)
    assert all(kept == keep_sets[0] for kept in keep_sets), f'Phase A keep_only env drifted: {keep_sets}'
    for cmd, env in phase_b:
        assert cmd[0] != 'fake-hwlock', f'Phase B command unexpectedly took build lock: {cmd}'
        assert env['RUSTC_WRAPPER'] == '/bin/kache'
        assert env['CARGO_TARGET_DIR'] == phase_a[0][1]['CARGO_TARGET_DIR']
        assert env['CUTEAFD_TEST_PYTHON'] == '/gate-venv/bin/python'
        assert not (set(env) & set(gate.privacy.LOCK_NAMES))


@pytest.mark.parametrize('mode', ['cargo', 'cargo_all', 'benches', 'cargo_ok_bench_fail', 'base'])
def test_compile_failure_never_acquires_cpu_gate_lease(tmp_path, monkeypatch, mode):
    """Failed Phase A compiles never acquire cpu-gate/base and explicitly report skipped suites in the receipt."""
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('compile failure acquired cpu-gate lease'))
    monkeypatch.setattr(gate, 'scripts', lambda *a, **k: pytest.fail('compile failure ran scripts suite'))
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    checked_cmds = []

    def fake_checked(cmd, **k):
        checked_cmds.append(cmd)
        return 'a' * 40 if 'rev-parse' in cmd else ''

    monkeypatch.setattr(gate, 'checked', fake_checked)

    def fail_compile(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if mode == 'cargo_ok_bench_fail' and '--release' not in cmd:
            Path(log_path).write_text(BUILD_OK)
            return 0, 1.0
        Path(log_path).write_text('error[E0308]: mismatched types\n')
        return 101, 2.0

    monkeypatch.setattr(gate, 'run_logged', fail_compile)
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: ['hwlock', *command])

    args = SimpleNamespace(
        **vars(ARGS),
        task='fail-phase-a',
        source=ROOT,
        cargo=(mode in ('cargo', 'cargo_all', 'cargo_ok_bench_fail', 'base')),
        scripts=(mode in ('cargo', 'cargo_all', 'cargo_ok_bench_fail', 'base')),
        benches=(mode in ('benches', 'cargo_all', 'cargo_ok_bench_fail')),
        cargo_filter=None,
        pytest_target='scripts/tests',
        jobs=4,
        full=False,
        slow=False,
        base='HEAD~1' if mode == 'base' else None,
        take_gate_lease=True,
    )
    code = gate.run_gate(args, tmp_path)
    assert code == 1
    receipt = json.loads((tmp_path / 'cpu-gate.json').read_text())
    markdown = (tmp_path / 'cpu-gate.md').read_text()
    assert receipt['verdict'] == 'failed'
    assert receipt.get('gate_lease') is None
    assert 'base' not in receipt
    assert not any('worktree' in cmd for cmd in checked_cmds), 'base worktree should not be prepared after head compile failure'
    by_suite = {s['suite']: s for s in receipt['suites']}
    if mode in ('cargo', 'base'):
        assert list(by_suite) == ['cargo', 'scripts']
        assert by_suite['cargo']['status'] == 'failed'
        assert by_suite['scripts']['status'] == 'skipped'
        assert by_suite['scripts']['note'] == 'skipped after Phase A compile failure'
        assert '| scripts | skipped |' in markdown and 'skipped after Phase A compile failure' in markdown
    elif mode == 'cargo_all':
        assert list(by_suite) == ['cargo', 'scripts', 'benches']
        assert by_suite['cargo']['status'] == 'failed'
        for skipped_name in ('scripts', 'benches'):
            assert by_suite[skipped_name]['status'] == 'skipped'
            assert by_suite[skipped_name]['note'] == 'skipped after Phase A compile failure'
    elif mode == 'cargo_ok_bench_fail':
        assert list(by_suite) == ['cargo', 'scripts', 'benches']
        assert by_suite['benches']['status'] == 'failed'
        assert by_suite['cargo']['status'] == 'skipped'
        assert by_suite['cargo']['build_complete'] is True and by_suite['cargo']['build_exit'] == 0
        assert by_suite['cargo']['note'] == 'skipped after Phase A compile failure'
        assert by_suite['scripts']['status'] == 'skipped'
        assert by_suite['scripts']['note'] == 'skipped after Phase A compile failure'
    else:
        assert list(by_suite) == ['benches']
        assert by_suite['benches']['status'] == 'failed'


@pytest.mark.parametrize('with_base', [False, True])
def test_partial_bench_compile_failure_fails_phase_a_without_cpu_gate_lease(tmp_path, monkeypatch, with_base):
    """If 1 of N benches fails to compile in Phase A, fail Phase A immediately without acquiring cpu-gate or --base."""
    two_benches = (
        ('cuteafd-core', 'bench_ok', 'all', 'ok_bench', {'CUTEAFD_POLICY_BENCH_MAX_US': '1200'}),
        ('cuteafd-core', 'bench_bad', 'all', 'bad_bench', {'CUTEAFD_POLICY_BENCH_MAX_US': '1200'}),
    )
    monkeypatch.setattr(gate, 'BENCHES', two_benches)
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('partial bench compile failure acquired cpu-gate'))
    monkeypatch.setattr(gate, 'scripts', lambda *a, **k: pytest.fail('partial bench compile failure ran scripts'))
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    checked_cmds = []

    def fake_checked(cmd, **k):
        checked_cmds.append(cmd)
        return 'a' * 40 if 'rev-parse' in cmd else ''

    monkeypatch.setattr(gate, 'checked', fake_checked)
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: ['hwlock', ','.join(locks), *command])

    build_calls = []

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        assert cmd[:2] == ['hwlock', 'build'], f'bench compile ran outside build lock: {cmd}'
        build_calls.append(Path(log_path).name)
        if 'bench_ok' in Path(log_path).name:
            Path(log_path).write_text(BUILD_OK)
            return 0, 1.0
        Path(log_path).write_text('error[E0308]: mismatched types\n')
        return 101, 1.5

    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    args = SimpleNamespace(
        **vars(ARGS),
        task='partial-bench-fail',
        source=ROOT,
        cargo=False,
        scripts=True,
        benches=True,
        cargo_filter=None,
        pytest_target='scripts/tests',
        jobs=4,
        full=False,
        slow=False,
        base='HEAD~1' if with_base else None,
        take_gate_lease=True,
    )
    assert gate.run_gate(args, tmp_path) == 1
    assert build_calls == ['bench-bench_ok-build.log', 'bench-bench_bad-build.log']
    receipt = json.loads((tmp_path / 'cpu-gate.json').read_text())
    assert receipt['verdict'] == 'failed'
    assert receipt.get('gate_lease') is None
    assert 'base' not in receipt
    assert not any('worktree' in cmd for cmd in checked_cmds)
    by_suite = {s['suite']: s for s in receipt['suites']}
    assert by_suite['benches']['status'] == 'failed'
    assert by_suite['benches']['build_exit'] == 101
    assert by_suite['benches']['build_complete'] is False
    assert by_suite['benches']['failing'] == ['bench_bad']
    assert by_suite['scripts']['status'] == 'skipped'
    assert by_suite['scripts']['note'] == 'skipped after Phase A compile failure'


def test_base_mode_builds_both_sides_in_phase_a_then_shares_one_cpu_gate_lease(tmp_path, monkeypatch):
    """With --base and take_gate_lease, head and base finish Phase A before ONE cpu-gate lease runs both Phase Bs."""
    events = []
    held_locks = set()

    def fake_exec_argv(locks, command, **k):
        return ['fake-hwlock', ','.join(locks), '--', *command]

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        side = 'base' if 'base-src' in str(cwd) else 'head'
        if cmd[0] == 'fake-hwlock':
            assert 'cpu-gate' not in held_locks, f'cpu-gate held during {side} Phase A: {events}'
            events.append(f'{side}:build')
            Path(log_path).write_text(BUILD_OK)
            return 0, 1.0
        assert 'cpu-gate' in held_locks, f'cpu-gate not held during {side} Phase B: {events}'
        events.append(f'{side}:test')
        Path(log_path).write_text('test result: ok. 2 passed; 0 failed; 0 ignored\n')
        return 0, 1.0

    @contextlib.contextmanager
    def fake_gate_lease():
        events.append('cpu-gate:enter')
        held_locks.add('cpu-gate')
        try:
            yield {'slot': 1, 'slots': 3, 'ticket': 202, 'wait_s': 0.2}
        finally:
            held_locks.discard('cpu-gate')
            events.append('cpu-gate:exit')

    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', fake_exec_argv)
    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    monkeypatch.setattr(gate, 'gate_lease', fake_gate_lease)
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    monkeypatch.setattr(gate, 'test_policy', lambda source, args: {
        'FULL_TESTS': (), 'LIVE_PLANNERS': (), 'INSTALLED_PLANNERS': (), 'MERGE_INSTALLED_PLANNERS': ()
    })

    def fake_checked(cmd, **k):
        if 'worktree' in cmd:
            (tmp_path / 'base-src/rust').mkdir(parents=True, exist_ok=True)
            return ''
        return 'b' * 40 if 'rev-parse' in cmd else ''

    monkeypatch.setattr(gate, 'checked', fake_checked)
    args = SimpleNamespace(
        **vars(ARGS), task='base-decouple', source=ROOT, base='HEAD~1',
        cargo=True, scripts=False, benches=False, cargo_filter=None,
        pytest_target='scripts/tests', jobs=4, full=False, slow=False, take_gate_lease=True,
    )
    assert gate.run_gate(args, tmp_path) == 0
    assert events == [
        'head:build', 'base:build',
        'cpu-gate:enter', 'head:test', 'base:test', 'cpu-gate:exit',
    ]
    receipt = json.loads((tmp_path / 'cpu-gate.json').read_text())
    expected_lease = {'slot': 1, 'slots': 3, 'ticket': 202, 'wait_s': 0.2}
    assert receipt['gate_lease'] == expected_lease
    assert receipt['base']['gate_lease'] == expected_lease
    assert args.gate_lease == expected_lease

    # Scripts-only --base (outer gate_lease held in main(), take_gate_lease=False) also records the lease on both sides.
    monkeypatch.setattr(gate, 'scripts', lambda *a: dict(
        suite='scripts', status='pass', passed=3, failed=0, skipped=0, failing=[], exit=0, test_s=1))
    outer_lease = {'slot': 2, 'slots': 3, 'ticket': 303, 'wait_s': 0.1}
    scripts_args = SimpleNamespace(
        **vars(ARGS), task='base-scripts-lease', source=ROOT, base='HEAD~1',
        cargo=False, scripts=True, benches=False, cargo_filter=None,
        pytest_target='scripts/tests', jobs=4, full=False, slow=False,
        take_gate_lease=False, gate_lease=outer_lease,
    )
    assert gate.run_gate(scripts_args, tmp_path / 'scripts-only') == 0
    scripts_receipt = json.loads((tmp_path / 'scripts-only/cpu-gate.json').read_text())
    assert scripts_receipt['gate_lease'] == outer_lease
    assert scripts_receipt['base']['gate_lease'] == outer_lease


def test_base_mode_base_phase_a_compile_failure_never_acquires_cpu_gate_lease(tmp_path, monkeypatch):
    """If head compiles in Phase A but base fails Phase A, never acquire cpu-gate and record skipped head suites."""
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('base compile failure acquired cpu-gate'))
    monkeypatch.setattr(gate, 'scripts', lambda *a, **k: pytest.fail('base compile failure ran scripts'))
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    monkeypatch.setattr(gate, 'test_policy', lambda source, args: {
        'FULL_TESTS': (), 'LIVE_PLANNERS': (), 'INSTALLED_PLANNERS': (), 'MERGE_INSTALLED_PLANNERS': ()
    })
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: ['fake-hwlock', ','.join(locks), *command])

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if 'base-src' in str(cwd):
            Path(log_path).write_text('error[E0425]: cannot find value\n')
            return 101, 1.0
        Path(log_path).write_text(BUILD_OK)
        return 0, 1.0

    def fake_checked(cmd, **k):
        if 'worktree' in cmd:
            (tmp_path / 'base-src/rust').mkdir(parents=True, exist_ok=True)
            return ''
        return 'c' * 40 if 'rev-parse' in cmd else ''

    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    monkeypatch.setattr(gate, 'checked', fake_checked)
    args = SimpleNamespace(
        **vars(ARGS), task='base-compile-fail', source=ROOT, base='HEAD~1',
        cargo=True, scripts=True, benches=False, cargo_filter=None,
        pytest_target='scripts/tests', jobs=4, full=False, slow=False, take_gate_lease=True,
    )
    assert gate.run_gate(args, tmp_path) == 1
    receipt = json.loads((tmp_path / 'cpu-gate.json').read_text())
    markdown = (tmp_path / 'cpu-gate.md').read_text()
    assert receipt['verdict'] == 'failed'
    assert receipt.get('gate_lease') is None
    assert receipt['base'].get('gate_lease') is None
    head_by = {s['suite']: s for s in receipt['suites']}
    base_by = {s['suite']: s for s in receipt['base']['suites']}
    assert head_by['cargo']['status'] == 'skipped'
    assert head_by['cargo']['note'] == 'skipped after base Phase A compile failure'
    assert head_by['cargo']['build_complete'] is True
    assert head_by['scripts']['status'] == 'skipped'
    assert head_by['scripts']['note'] == 'skipped after base Phase A compile failure'
    assert base_by['cargo']['status'] == 'failed'
    assert base_by['scripts']['status'] == 'skipped'
    assert base_by['scripts']['note'] == 'skipped after Phase A compile failure'
    assert '- base scripts: skipped (skipped after Phase A compile failure)' in markdown


def test_nextest_phase_b_uses_prebuilt_metadata_and_never_recompiles(tmp_path, monkeypatch):
    """End-to-end with real cargo-nextest: Phase B runs prebuilt binaries even when src is broken and cargo/rustc are absent."""
    import platform as _platform
    import pwd as _pwd
    nextest_bin = gate.nextest_for(os.environ)
    if not nextest_bin:
        real_home = Path(_pwd.getpwuid(os.getuid()).pw_dir)
        candidate = real_home / 'Developer/cuteafd/peerswarm.state/caches/cargo-home' / _platform.machine() / 'bin/cargo-nextest'
        if candidate.is_file() and os.access(candidate, os.X_OK):
            nextest_bin = str(candidate)
    if not nextest_bin:
        pytest.skip('cargo-nextest not installed on this host')
    repo = tmp_path / 'mini-repo'
    rust = repo / 'rust'
    (rust / 'src').mkdir(parents=True)
    (rust / '.config').mkdir(parents=True)
    (rust / '.config/nextest.toml').write_text(
        '[profile.cpu-gate]\nretries = 0\nfail-fast = false\n'
        '[profile.cpu-gate.junit]\npath = "junit.xml"\nreport-skipped = "all"\n'
    )
    (rust / 'Cargo.toml').write_text('[package]\nname = "mini"\nversion = "0.1.0"\nedition = "2021"\n')
    (rust / 'src/lib.rs').write_text('#[test]\nfn phase_b_no_rebuild() { assert_eq!(2 + 2, 4); }\n')
    # Generate Cargo.lock so --locked works offline.
    subprocess.run(['cargo', 'generate-lockfile'], cwd=rust, check=True, capture_output=True)

    task_root = tmp_path / 'builds/mini-task'
    task_root.mkdir(parents=True)
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'nextest_for', lambda env: nextest_bin)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    monkeypatch.setattr(gate, 'test_policy', lambda source, args: {
        'FULL_TESTS': (), 'LIVE_PLANNERS': (), 'INSTALLED_PLANNERS': (), 'MERGE_INSTALLED_PLANNERS': ()
    })
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: list(command))

    builds = gate.build_folder(task_root)
    env = {
        'PATH': os.environ['PATH'],
        'HOME': os.environ['HOME'],
        'CUTEAFD_BUILD_ROOT': str(builds),
        'CARGO_NET_OFFLINE': 'true',
    }
    args = SimpleNamespace(
        cargo_build_timeout=120, cargo_timeout=60, skip_live_planners=True,
        cargo_jobs=2, cargo_filter='phase_b_no_rebuild', full=False, slow=False, keep=False,
    )
    target = task_root / 'target-cpu-gate-plain'
    target.mkdir()
    prepared, failure = gate.build_cargo(repo, task_root, args, env, target, task_root / 'cache-run', [])
    assert failure is None and prepared is not None
    cargo_meta, bins_meta = prepared['nextest_reuse']
    assert cargo_meta.is_file() and bins_meta.is_file()

    # Corrupt source AND poison CARGO/RUSTC in Phase B: any recompile attempt would immediately fail!
    (rust / 'src/lib.rs').write_text('THIS IS NOT VALID RUST SYNTAX {{{{\n')
    prepared['env']['CARGO'] = '/nonexistent/cargo'
    prepared['env']['RUSTC'] = '/nonexistent/rustc'
    result = gate.run_cargo_tests(repo, task_root, args, prepared)
    assert result['status'] == 'pass' and result['passed'] == 1 and result['failed'] == 0


@pytest.mark.parametrize('with_base', [False, True])
def test_run_gate_captures_started_timestamp_before_phase_a_and_phase_b(tmp_path, monkeypatch, with_base):
    """receipt['started'] is captured before entering gate() or _run_base_two_phase() (before build, wait, and tests)."""
    clock = {'now': '2026-12-06T10:00:00+0000'}
    events = []

    def fake_strftime(fmt, *a):
        events.append(('strftime', clock['now']))
        return clock['now']

    def fake_side_record(head):
        return dict(
            source=str(ROOT), head=head, dirty=False, moved=False, scratch=[], scrubbed_env=[],
            placement_inputs={'stub': True}, gate_lease={'slot': 0, 'slots': 3, 'ticket': 1, 'wait_s': 0.0},
            phase_a_failed=False, status='pass',
            suites=[dict(suite='cargo', status='pass', passed=3, failed=0, failing=[], exit=0, test_s=5)],
        )

    def fake_gate(source, root, args, owned=False, take_lease=False):
        events.append(('gate:start', clock['now']))
        clock['now'] = '2026-12-06T10:12:34+0000'
        events.append(('gate:end', clock['now']))
        return fake_side_record('a' * 40)

    def fake_base_two_phase(args, root):
        events.append(('base_two_phase:start', clock['now']))
        clock['now'] = '2026-12-06T10:25:00+0000'
        events.append(('base_two_phase:end', clock['now']))
        return fake_side_record('a' * 40), fake_side_record('b' * 40)

    monkeypatch.setattr(gate.time, 'strftime', fake_strftime)
    monkeypatch.setattr(gate, 'gate', fake_gate)
    monkeypatch.setattr(gate, '_run_base_two_phase', fake_base_two_phase)

    args = SimpleNamespace(
        **vars(ARGS),
        task='started-before-phases',
        source=ROOT,
        base='HEAD~1' if with_base else None,
        cargo=True,
        scripts=False,
        benches=False,
        cargo_filter=None,
        pytest_target='scripts/tests',
        jobs=4,
        full=False,
        slow=False,
        take_gate_lease=True,
    )
    assert gate.run_gate(args, tmp_path) == 0
    receipt = json.loads((tmp_path / 'cpu-gate.json').read_text())
    assert receipt['started'] == '2026-12-06T10:00:00+0000'
    assert events[0] == ('strftime', '2026-12-06T10:00:00+0000')
    expected_entry = 'base_two_phase:start' if with_base else 'gate:start'
    assert events[1] == (expected_entry, '2026-12-06T10:00:00+0000')


def test_slow_prebuilds_package_selections_in_phase_a_under_build_lock(tmp_path, monkeypatch):
    """--slow prebuilds every unique SLOW_TESTS -p crate inside Phase A under --locks build before cpu-gate."""
    slow_crates = tuple(dict.fromkeys(crate for crate, _ in gate.SLOW_TESTS))
    listed = ''.join(f'{name}: test\n' for name in {*gate.FULL_TESTS, *gate.MERGE_INSTALLED_PLANNERS})
    events = []
    held_locks = set()
    phase_a_slow_builds = []

    def fake_exec_argv(locks, command, **kwargs):
        return ['fake-hwlock', ','.join(locks), '--', *command]

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if stderr_path is not None:
            Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
            Path(stderr_path).write_text('')
        if cmd[0] == 'fake-hwlock':
            locks = cmd[1].split(',')
            assert locks == ['build'], f'Phase A requested unexpected locks: {locks}'
            assert 'cpu-gate' not in held_locks, f'cpu-gate held during Phase A: {events}'
            held_locks.update(locks)
            if '--no-run' in cmd and '--workspace' in cmd:
                events.append('phase-a:workspace-build')
                Path(log_path).write_text(BUILD_OK)
                dur = 2.0
            elif '--no-run' in cmd and '-p' in cmd:
                crate = cmd[cmd.index('-p') + 1]
                phase_a_slow_builds.append((crate, list(cmd)))
                events.append(f'phase-a:slow-build:{crate}')
                Path(log_path).write_text(BUILD_OK)
                dur = 1.5
            elif '--list' in cmd:
                events.append('phase-a:inventory')
                Path(log_path).write_text(listed)
                dur = 0.5
            elif 'metadata' in cmd:
                events.append('phase-a:cargo-meta')
                Path(log_path).write_text('{}')
                dur = 0.5
            elif '--list-type' in cmd:
                events.append('phase-a:nextest-list')
                Path(log_path).write_text('{}')
                dur = 0.5
            else:
                pytest.fail(f'unexpected build-locked command: {cmd}')
            held_locks.difference_update(locks)
            return 0, dur
        assert 'cpu-gate' in held_locks and 'build' not in held_locks, (
            f'Phase B command ran with wrong locks: cmd={cmd}, held={held_locks}'
        )
        if 'nextest' in cmd and 'run' in cmd:
            events.append('phase-b:nextest-run')
            Path(log_path).write_text('')
            return 0, 1.0
        if '--doc' in cmd:
            events.append('phase-b:doc')
            Path(log_path).write_text('test result: ok. 1 passed; 0 failed; 0 ignored\n')
            return 0, 0.5
        if '--ignored' in cmd:
            crate = cmd[cmd.index('-p') + 1]
            events.append(f'phase-b:slow-run:{crate}')
            Path(log_path).write_text('test result: ok. 1 passed; 0 failed; 0 ignored\n')
            return 0, 0.5
        pytest.fail(f'unexpected Phase B command: {cmd}')

    @contextlib.contextmanager
    def fake_gate_lease():
        assert 'build' not in held_locks
        events.append('cpu-gate:enter')
        held_locks.add('cpu-gate')
        try:
            yield {'slot': 0, 'slots': 3, 'ticket': 77, 'wait_s': 0.0}
        finally:
            held_locks.discard('cpu-gate')
            events.append('cpu-gate:exit')

    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', fake_exec_argv)
    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    monkeypatch.setattr(gate, 'gate_lease', fake_gate_lease)
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(5, 0, len(gate.SLOW_TESTS))], []))
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'a' * 40 if 'rev-parse' in cmd else '')

    args = SimpleNamespace(
        **vars(ARGS), cargo=True, scripts=False, benches=False, cargo_filter=None,
        pytest_target='scripts/tests', jobs=4, full=False, slow=True,
    )
    record = gate.gate(ROOT, tmp_path / 'head', args, take_lease=True)
    assert record['status'] == 'pass'
    assert tuple(crate for crate, _ in phase_a_slow_builds) == slow_crates
    for crate, cmd in phase_a_slow_builds:
        assert cmd[:3] == ['fake-hwlock', 'build', '--']
        assert '--locked' in cmd and '--no-run' in cmd and '--message-format=json-render-diagnostics' in cmd
        assert cmd[cmd.index('-p') + 1] == crate
    expected_prefix = [
        'phase-a:workspace-build',
        *(f'phase-a:slow-build:{crate}' for crate in slow_crates),
        'phase-a:inventory',
        'phase-a:cargo-meta',
        'phase-a:nextest-list',
        'cpu-gate:enter',
    ]
    assert events[:len(expected_prefix)] == expected_prefix
    assert events[-1] == 'cpu-gate:exit'
    cargo_suite = next(s for s in record['suites'] if s['suite'] == 'cargo')
    assert cargo_suite['build_s'] == round(2.0 + 1.5 * len(slow_crates))


@pytest.mark.parametrize('with_base', [False, True])
def test_slow_prebuild_failure_fails_phase_a_without_acquiring_cpu_gate_lease(tmp_path, monkeypatch, with_base):
    """If a --slow package prebuild fails in Phase A, fail immediately without acquiring cpu-gate or running scripts."""
    slow_crates = tuple(dict.fromkeys(crate for crate, _ in gate.SLOW_TESTS))
    failing_crate = slow_crates[-1]
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('slow prebuild failure acquired cpu-gate lease'))
    monkeypatch.setattr(gate, 'scripts', lambda *a, **k: pytest.fail('slow prebuild failure ran scripts'))
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: pytest.fail('inventory ran after slow prebuild failure'))
    checked_cmds = []

    def fake_checked(cmd, **k):
        checked_cmds.append(cmd)
        return 'a' * 40 if 'rev-parse' in cmd else ''

    monkeypatch.setattr(gate, 'checked', fake_checked)
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: ['fake-hwlock', ','.join(locks), *command])

    build_cmds = []

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        assert cmd[:2] == ['fake-hwlock', 'build'], f'slow prebuild ran outside build lock: {cmd}'
        build_cmds.append(cmd)
        if '-p' in cmd and cmd[cmd.index('-p') + 1] == failing_crate:
            Path(log_path).write_text('error[E0433]: failed to resolve\n')
            return 101, 1.5
        Path(log_path).write_text(BUILD_OK)
        return 0, 1.0

    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    args = SimpleNamespace(
        **vars(ARGS),
        task='slow-prebuild-fail',
        source=ROOT,
        cargo=True,
        scripts=True,
        benches=False,
        cargo_filter=None,
        pytest_target='scripts/tests',
        jobs=4,
        full=False,
        slow=True,
        base='HEAD~1' if with_base else None,
        take_gate_lease=True,
    )
    assert gate.run_gate(args, tmp_path) == 1
    assert len(build_cmds) == 1 + len(slow_crates)
    receipt = json.loads((tmp_path / 'cpu-gate.json').read_text())
    assert receipt['verdict'] == 'failed'
    assert receipt.get('gate_lease') is None
    assert 'base' not in receipt
    assert not any('worktree' in cmd for cmd in checked_cmds)
    by_suite = {s['suite']: s for s in receipt['suites']}
    assert by_suite['cargo']['status'] == 'failed'
    assert by_suite['cargo']['build_exit'] == 101
    assert by_suite['cargo']['build_complete'] is False
    assert f'compile failed ({failing_crate}):' in by_suite['cargo']['error']
    assert by_suite['cargo']['build_log'].endswith(f'cargo-slow-build-{failing_crate}.log')
    assert by_suite['scripts']['status'] == 'skipped'
    assert by_suite['scripts']['note'] == 'skipped after Phase A compile failure'


def test_run_build_locked_separates_lock_wait_from_post_grant_timeout(tmp_path, monkeypatch):
    """Phase A build-locked commands give --locks build its own wait budget and pass step timeout via --max-run."""
    (tmp_path / 'logs').mkdir()
    listed = ''.join(f'{name}: test\n' for name in {*gate.FULL_TESTS, *gate.MERGE_INSTALLED_PLANNERS})
    recorded = []

    def fake_run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None):
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        if stderr_path is not None:
            Path(stderr_path).parent.mkdir(parents=True, exist_ok=True)
            Path(stderr_path).write_text('')
        recorded.append((list(cmd), timeout))
        if '--no-run' in cmd:
            Path(log_path).write_text(BUILD_OK)
        elif '--list' in cmd:
            Path(log_path).write_text(listed)
        elif 'metadata' in cmd or '--list-type' in cmd:
            Path(log_path).write_text('{}')
        return 0, 0.5

    monkeypatch.setattr(gate, 'run_logged', fake_run_logged)
    monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'BUILD_LOCK_WAIT', 1800)

    def flag_val(cmd, flag):
        return cmd[cmd.index(flag) + 1]

    hard_stop = int(gate.HWLOCK.HARD_STOP_S)
    short_args = SimpleNamespace(
        **{**vars(ARGS), 'cargo_build_timeout': 300, 'cargo_timeout': 12},
        cargo_filter=None, full=False, slow=True,
    )
    target = tmp_path / 'target-cpu-gate-plain'
    target.mkdir()
    prepared, failure = gate.build_cargo(
        ROOT, tmp_path, short_args, {'HOME': str(tmp_path), 'CARGO_NET_OFFLINE': 'true'}, target, tmp_path / 'cache', [],
    )
    assert failure is None and prepared is not None

    slow_crates = tuple(dict.fromkeys(crate for crate, _ in gate.SLOW_TESTS))
    # Order in build_cargo: workspace build, slow crate builds, inventory (--list), cargo metadata, nextest list.
    assert len(recorded) == 1 + len(slow_crates) + 3
    expected_budgets = (
        [300] * (1 + len(slow_crates))
        + [12, 12, 300]
    )
    for (cmd, outer_timeout), expected_run in zip(recorded, expected_budgets):
        assert flag_val(cmd, '--locks') == 'build'
        assert flag_val(cmd, '--wait') == '1800'
        assert flag_val(cmd, '--max-run') == str(expected_run)
        assert outer_timeout == 1800 + expected_run + hard_stop

    # Inventory specifically uses args.cargo_timeout for --max-run while waiting up to BUILD_LOCK_WAIT.
    inv_cmd, inv_outer = recorded[1 + len(slow_crates)]
    assert '--list' in inv_cmd and flag_val(inv_cmd, '--wait') == '1800' and flag_val(inv_cmd, '--max-run') == '12'
    assert inv_outer == 1800 + 12 + hard_stop

    # build_benches uses the same separation with args.cargo_build_timeout.
    recorded.clear()
    bench_target = tmp_path / 'target-cpu-gate-release-plain'
    bench_target.mkdir()
    bench_prepared, bench_failure = gate.build_benches(
        ROOT, tmp_path, short_args, {'HOME': str(tmp_path), 'CARGO_NET_OFFLINE': 'true'},
        bench_target, tmp_path / 'bench-cache', [],
    )
    assert bench_failure is None and bench_prepared is not None
    assert len(recorded) == len(gate.BENCHES)
    for cmd, outer_timeout in recorded:
        assert flag_val(cmd, '--wait') == '1800'
        assert flag_val(cmd, '--max-run') == '300'
        assert outer_timeout == 1800 + 300 + hard_stop

    # Explicit max_wait overrides BUILD_LOCK_WAIT for both --wait and outer run_logged timeout.
    recorded.clear()
    code, _ = gate.run_build_locked(
        ['cargo', '--version'], tmp_path / 'logs/explicit-wait.log',
        {'HOME': str(tmp_path)}, tmp_path, tmp_path, timeout=7, max_wait=45,
    )
    assert code == 0 and len(recorded) == 1
    cmd, outer_timeout = recorded[0]
    assert flag_val(cmd, '--wait') == '45'
    assert flag_val(cmd, '--max-run') == '7'
    assert outer_timeout == 45 + 7 + hard_stop


def test_run_build_locked_waits_for_build_slot_beyond_short_command_timeout(tmp_path, monkeypatch):
    """Real peerswarm resource exec: queuing longer than a short command timeout still succeeds, while post-grant overrun exits 124 and wait overrun exits 75."""
    import threading

    state_dir = tmp_path / 'ps-state'
    state_dir.mkdir()
    monkeypatch.setenv('PEERSWARM_STATE_DIR', str(state_dir))
    monkeypatch.setattr(gate.HWLOCK, 'LOCK_DIR', state_dir)

    builds = tmp_path / 'builds'
    task_root = builds / 't'
    (task_root / 'logs').mkdir(parents=True)
    monkeypatch.setattr(gate, 'BUILDS', builds)
    gate.build_folder(task_root)
    env = {'PATH': os.environ['PATH'], 'HOME': os.environ['HOME'], 'CUTEAFD_BUILD_ROOT': str(builds)}
    ps_env = {**os.environ, 'PEERSWARM_STATE_DIR': str(state_dir)}

    def start_blocker(tag):
        ready = tmp_path / f'{tag}.ready'
        release = tmp_path / f'{tag}.release'
        script = (
            'import pathlib, sys, time\n'
            'pathlib.Path(sys.argv[1]).write_text("ready")\n'
            'deadline = time.monotonic() + 20\n'
            'while not pathlib.Path(sys.argv[2]).exists() and time.monotonic() < deadline:\n'
            '    time.sleep(0.05)\n'
        )
        proc = subprocess.Popen(
            gate.HWLOCK.exec_argv(
                ['build'], [sys.executable, '-c', script, str(ready), str(release)],
                wait=10, owner=f'test-blocker-{tag}', exclusive=True,
            ),
            env=ps_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        deadline = time.monotonic() + 10
        while not ready.is_file():
            if proc.poll() is not None:
                out, err = proc.communicate()
                pytest.fail(f'blocker exited early ({proc.returncode}): {out} {err}')
            assert time.monotonic() < deadline, 'blocker failed to acquire build lock'
            time.sleep(0.05)
        return proc, release

    def stop_blocker(proc, release):
        release.write_text('go')
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, 9)
            proc.communicate(timeout=5)

    def build_queued_owners():
        res = subprocess.run(
            [gate.HWLOCK.peerswarm_bin(), '--root', str(gate.HWLOCK.repo_root()), '--json', 'resource', 'status'],
            env=ps_env, capture_output=True, text=True, check=True,
        )
        data = json.loads(res.stdout)
        build_entry = next(entry for entry in data['resources'] if entry['name'] == 'build')
        return [(q['owner'], q.get('max_run_secs')) for q in build_entry.get('queued', [])]

    # 1. Holding --locks build longer than timeout=1s must NOT fail the queued command before grant.
    proc, release = start_blocker('queue')
    result = {}
    ok_log = task_root / 'logs/queued-ok.log'
    try:
        def run_waiter():
            result['res'] = gate.run_build_locked(
                [sys.executable, '-c', 'print("kept::test: test")'],
                ok_log, env, task_root, tmp_path, timeout=1, max_wait=15, owner='cpu-gate-wait-test',
            )

        waiter = threading.Thread(target=run_waiter)
        waiter.start()
        q_deadline = time.monotonic() + 10
        while ('cpu-gate-wait-test', 1) not in build_queued_owners():
            assert waiter.is_alive(), f'waiter exited before queueing: {result}'
            assert time.monotonic() < q_deadline, f'waiter never queued: {build_queued_owners()}'
            time.sleep(0.05)
        # Keep the slot blocked longer than the 1s command timeout.
        time.sleep(1.5)
        assert waiter.is_alive(), f'waiter timed out while waiting for build lock: {result}'
        stop_blocker(proc, release)
        waiter.join(timeout=10)
        assert not waiter.is_alive(), 'waiter did not finish after build slot released'
    finally:
        if proc.poll() is None:
            stop_blocker(proc, release)

    code, elapsed = result['res']
    assert code == 0, f'queued build-locked command failed (exit {code}): {ok_log.read_text(errors="replace")}'
    assert elapsed >= 1.5
    assert 'kept::test: test' in ok_log.read_text(errors='replace')

    # 2. Once granted, a command that hangs past timeout=1s is stopped via --max-run with exit 124.
    hang_log = task_root / 'logs/post-grant-hang.log'
    code, elapsed = gate.run_build_locked(
        [sys.executable, '-c', 'import time; time.sleep(30)'],
        hang_log, env, task_root, tmp_path, timeout=1, max_wait=15, owner='cpu-gate-hang-test',
    )
    assert code == 124 and elapsed < 10.0

    # 3. Exhausting max_wait=1s while blocked exits cleanly with 75 (not outer timeout 124).
    proc2, release2 = start_blocker('wait-expire')
    try:
        wait_log = task_root / 'logs/wait-expired.log'
        code, elapsed = gate.run_build_locked(
            [sys.executable, '-c', 'print("should-not-run")'],
            wait_log, env, task_root, tmp_path, timeout=30, max_wait=1, owner='cpu-gate-wait-expire',
        )
        assert code == 75 and elapsed < 10.0
        assert 'should-not-run' not in wait_log.read_text(errors='replace')
    finally:
        stop_blocker(proc2, release2)


def test_workspace_build_scripts_watch_only_existing_paths_in_git_worktree(tmp_path):
    """On a real Git worktree without generated stamp/identity files, no rust/crates/*/build.rs emits missing rerun-if-changed paths."""
    path_env, _ = gate.toolchain_path(os.environ)
    clean_env = {**os.environ, 'PATH': path_env}
    for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE', 'CARGO_FEATURE_TEST_SUPPORT'):
        clean_env.pop(key, None)

    build_scripts = sorted((ROOT / 'rust/crates').glob('*/build.rs'))
    assert build_scripts
    bins = {}
    for script in build_scripts:
        crate = script.parent.name
        binary = tmp_path / f'{crate}-build'
        subprocess.run(['rustc', str(script), '--edition=2021', '-o', str(binary)],
                       env=clean_env, check=True, capture_output=True, text=True)
        bins[crate] = binary

    def emitted_rerun_paths(binary, manifest, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        env = {**clean_env, 'CARGO_MANIFEST_DIR': str(manifest), 'OUT_DIR': str(out_dir), 'CUTEAFD_BUILD_COMMIT': ''}
        res = subprocess.run([str(binary)], env=env, check=True, capture_output=True, text=True)
        paths = []
        for line in res.stdout.splitlines():
            if line.startswith('cargo:rerun-if-changed='):
                raw = line.split('=', 1)[1]
                paths.append((manifest / raw) if not Path(raw).is_absolute() else Path(raw))
        return paths

    # Check the real checkout itself first.
    for crate, binary in bins.items():
        paths = emitted_rerun_paths(binary, ROOT / 'rust/crates' / crate, tmp_path / 'real-out' / crate)
        assert paths, f'{crate}/build.rs emitted no rerun-if-changed directives'
        missing = [str(p) for p in paths if not p.exists()]
        assert not missing, f'{crate}/build.rs emitted non-existent paths on checkout: {missing}'

    # Check a fresh linked Git worktree without .cuteafd-source-revision or BUILD_IDENTITY.json.
    origin = tmp_path / 'origin'
    origin.mkdir()
    _git(origin, 'init', '-q')
    (origin / 'scripts/fixtures/agentic-repo').mkdir(parents=True)
    (origin / 'scripts/fixtures/agentic-repo/sample.py').write_text('x = 1\n')
    for crate in bins:
        (origin / 'rust/crates' / crate).mkdir(parents=True)
        (origin / 'rust/crates' / crate / 'build.rs').write_text('// stub\n')
    _git(origin, 'add', '.')
    _git(origin, 'commit', '-qm', 'init')
    wt = tmp_path / 'wt'
    _git(origin, 'worktree', 'add', '-q', '-b', 'wt-check', str(wt))
    assert not (wt / '.cuteafd-source-revision').exists()
    assert not (wt / 'BUILD_IDENTITY.json').exists()

    for crate, binary in bins.items():
        paths = emitted_rerun_paths(binary, wt / 'rust/crates' / crate, tmp_path / 'wt-out' / crate)
        assert paths, f'{crate}/build.rs emitted no rerun-if-changed directives on worktree'
        missing = [str(p) for p in paths if not p.exists()]
        assert not missing, f'{crate}/build.rs emitted non-existent paths on worktree: {missing}'
        assert all(p.name not in ('.cuteafd-source-revision', 'BUILD_IDENTITY.json') for p in paths)


def test_phase_b_doctests_do_not_recompile_workspace_crates_in_git_worktree(tmp_path, monkeypatch):
    """Phase B `cargo test --doc` runs doctest snippets without recompiling crates using the real build.rs scripts."""
    import platform as _platform
    import pwd as _pwd
    import re as _re

    nextest_bin = gate.nextest_for(os.environ)
    if not nextest_bin:
        real_home = Path(_pwd.getpwuid(os.getuid()).pw_dir)
        candidate = real_home / 'Developer/cuteafd/peerswarm.state/caches/cargo-home' / _platform.machine() / 'bin/cargo-nextest'
        if candidate.is_file() and os.access(candidate, os.X_OK):
            nextest_bin = str(candidate)
    if not nextest_bin:
        pytest.skip('cargo-nextest not installed on this host')

    path_env, _ = gate.toolchain_path(os.environ)
    git_env = {**os.environ, 'PATH': path_env, 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t',
               'GIT_COMMITTER_NAME': 't', 'GIT_COMMITTER_EMAIL': 't@t'}
    for key in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE'):
        git_env.pop(key, None)

    def run_git(cwd, *git_args):
        subprocess.run(['git', '-C', str(cwd), *git_args], env=git_env, check=True, capture_output=True, text=True)

    origin = tmp_path / 'origin'
    rust = origin / 'rust'
    (rust / '.config').mkdir(parents=True)
    (rust / '.config/nextest.toml').write_text(
        '[profile.cpu-gate]\nretries = 0\nfail-fast = false\n'
        '[profile.cpu-gate.junit]\npath = "junit.xml"\nreport-skipped = "all"\n'
    )
    (rust / 'Cargo.toml').write_text(
        '[workspace]\nresolver = "2"\nmembers = ["crates/cuteafd-bench", "crates/cuteafd-daemon"]\n'
    )
    (origin / 'scripts/fixtures/agentic-repo').mkdir(parents=True)
    (origin / 'scripts/fixtures/agentic-repo/sample.py').write_text('VALUE = 42\n')

    bench_dir = rust / 'crates/cuteafd-bench'
    (bench_dir / 'src').mkdir(parents=True)
    (bench_dir / 'Cargo.toml').write_text('[package]\nname = "cuteafd-bench"\nversion = "0.1.0"\nedition = "2021"\n')
    shutil.copy2(ROOT / 'rust/crates/cuteafd-bench/build.rs', bench_dir / 'build.rs')
    (bench_dir / 'src/lib.rs').write_text(
        'include!(concat!(env!("OUT_DIR"), "/agentic_repo.rs"));\n'
        '/// ```\n'
        '/// assert_eq!(cuteafd_bench::answer(), 42);\n'
        '/// ```\n'
        'pub fn answer() -> i32 { 42 }\n'
        '#[test]\n'
        'fn bench_unit_ok() {\n'
        '    assert!(!AGENTIC_REPO.is_empty());\n'
        '    assert_ne!(env!("CUTEAFD_BUILD_COMMIT"), "unknown");\n'
        '}\n'
    )

    daemon_dir = rust / 'crates/cuteafd-daemon'
    (daemon_dir / 'src').mkdir(parents=True)
    (daemon_dir / 'Cargo.toml').write_text(
        '[package]\nname = "cuteafd-daemon"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\ncuteafd-bench = { path = "../cuteafd-bench" }\n'
    )
    shutil.copy2(ROOT / 'rust/crates/cuteafd-daemon/build.rs', daemon_dir / 'build.rs')
    (daemon_dir / 'src/main.rs').write_text(
        'fn main() {\n'
        '    let _ = (env!("CUTEAFD_BUILD_COMMIT"), env!("CUTEAFD_BUILD_DIRTY"), env!("CUTEAFD_BUILD_TOOLCHAIN"));\n'
        '    assert_eq!(cuteafd_bench::answer(), 42);\n'
        '}\n'
        '#[test]\n'
        'fn daemon_unit_ok() {\n'
        '    assert_eq!(cuteafd_bench::answer(), 42);\n'
        '    assert_ne!(env!("CUTEAFD_BUILD_COMMIT"), "unknown");\n'
        '}\n'
    )
    subprocess.run(['cargo', 'generate-lockfile'], cwd=rust, env=git_env, check=True, capture_output=True)

    run_git(origin, 'init', '-q')
    run_git(origin, 'add', '.')
    run_git(origin, 'commit', '-qm', 'mini-workspace')
    wt = tmp_path / 'wt'
    run_git(origin, 'worktree', 'add', '-q', '-b', 'phase-b-doc', str(wt))
    assert not (wt / '.cuteafd-source-revision').exists()
    assert not (wt / 'BUILD_IDENTITY.json').exists()

    task_root = tmp_path / 'builds/doc-phase-b'
    task_root.mkdir(parents=True)
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'nextest_for', lambda env: nextest_bin)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'test_policy', lambda source, args: {
        'FULL_TESTS': (), 'LIVE_PLANNERS': (), 'INSTALLED_PLANNERS': (), 'MERGE_INSTALLED_PLANNERS': ()
    })
    monkeypatch.setattr(gate.HWLOCK, 'exec_argv', lambda locks, command, **k: list(command))

    builds = gate.build_folder(task_root)
    env = {
        'PATH': path_env,
        'HOME': os.environ['HOME'],
        'CUTEAFD_BUILD_ROOT': str(builds),
        'CARGO_NET_OFFLINE': 'true',
    }
    args = SimpleNamespace(
        cargo_build_timeout=120, cargo_timeout=60, skip_live_planners=True,
        cargo_jobs=2, cargo_filter=None, full=False, slow=False, keep=False,
    )
    target = task_root / 'target-cpu-gate-plain'
    target.mkdir()

    def compiled_crates(log_text):
        return _re.findall(r'^\s*Compiling\s+(\S+)', log_text, _re.M)

    # Phase A builds once, then inventory & nextest metadata must compile zero crates.
    prepared, failure = gate.build_cargo(wt, task_root, args, env, target, task_root / 'cache-run', [])
    assert failure is None and prepared is not None
    logs = gate.private_logs(task_root)
    assert compiled_crates((logs / 'cargo-test-inventory.log').read_text(errors='replace')) == []
    assert compiled_crates((logs / 'nextest-binaries-metadata.stderr.log').read_text(errors='replace')) == []

    # An immediate repeat --no-run compiles zero crates.
    repeat = subprocess.run(
        ['cargo', 'test', '--workspace', '--locked', '--no-run'],
        cwd=wt / 'rust', env=prepared['env'], check=True, capture_output=True, text=True,
    )
    assert compiled_crates(repeat.stdout + repeat.stderr) == []

    # Phase B runs nextest AND `cargo test --doc`: doctest snippets compile/run, zero workspace crates recompile.
    result = gate.run_cargo_tests(wt, task_root, args, prepared)
    assert result['status'] == 'pass' and result['passed'] == 3 and result['failed'] == 0
    doc_text = (logs / 'cargo-doc.log').read_text(errors='replace')
    assert 'Doc-tests cuteafd_bench' in doc_text
    assert '1 passed; 0 failed' in doc_text
    assert compiled_crates(doc_text) == [], f'Phase B --doc recompiled crates: {doc_text}'

    # Negative control: a missing rerun-if-changed path forces ordinary crate recompilation alongside doctests.
    bench_build = wt / 'rust/crates/cuteafd-bench/build.rs'
    bench_build.write_text(
        bench_build.read_text().replace(
            'fn main() {',
            'fn main() {\n    println!("cargo:rerun-if-changed=/nonexistent/missing-sentinel");',
            1,
        )
    )
    subprocess.run(
        ['cargo', 'test', '--workspace', '--locked', '--no-run'],
        cwd=wt / 'rust', env=prepared['env'], check=True, capture_output=True, text=True,
    )
    dirty_doc = subprocess.run(
        ['cargo', 'test', '--workspace', '--locked', '--doc'],
        cwd=wt / 'rust', env=prepared['env'], check=True, capture_output=True, text=True,
    )
    dirty_text = dirty_doc.stdout + dirty_doc.stderr
    assert 'Doc-tests cuteafd_bench' in dirty_text
    assert 'cuteafd-bench' in compiled_crates(dirty_text)
