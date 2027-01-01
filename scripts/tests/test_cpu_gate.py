"""scripts/dev/cpu-gate: verdicts from parsed test summaries, never exit codes alone."""
import base64
import contextlib
import hashlib
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sqlite3
import sys
import time
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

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
    # Exercise the coordinator path on every test host unless explicitly testing sync.
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: True)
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


@pytest.fixture
def rust_toolchain_resolved(monkeypatch):
    """For main() tests about something else. The toolchain pin check has its own
    tests (test_resolve_rust_toolchain_*, test_main_honors_rust_toolchain_*); run
    for real here it probes this host's rustup, whose toolchains conftest's private
    HOME hides from a rustup found on PATH (maxq's ~/.cargo/bin)."""
    monkeypatch.setattr(gate, 'resolve_rust_toolchain', lambda source, env: (dict(env), None, None))


ARGS = SimpleNamespace(cargo_build_timeout=60, cargo_timeout=60, scripts_timeout=60, skip_live_planners=False, cargo_jobs=4, pytest_jobs=4)


def _fake(monkeypatch, outputs):
    """outputs: list of (exit, text) in call order for run_logged."""
    calls = []
    def run_logged(cmd, log_path, env, cwd, timeout, stderr_path=None, *, stdin=None):
        code, text = outputs[len(calls)]
        calls.append(cmd)
        Path(log_path).write_text(text)
        if stderr_path is not None:
            Path(stderr_path).write_text('')
        return code, 1.0
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'run_logged', run_logged)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    monkeypatch.setattr(
        gate, 'prepare_nextest_reuse',
        lambda source, root, args, env, nextest, **k: dict(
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


def _make_rust_env(tmp_path, *, channel='1.98.1', installed=(), default_ver='1.95.0',
                   with_rustup=True, homebrew_ver=None):
    """Build a synthetic repo + rustup/homebrew environment for Rust toolchain pinning tests."""
    source = tmp_path / 'repo'
    (source / 'rust').mkdir(parents=True)
    if channel is not None:
        (source / 'rust/rust-toolchain.toml').write_text(
            f'[toolchain]\nchannel = "{channel}"\nprofile = "minimal"\n',
            encoding='utf-8',
        )
    home = tmp_path / 'home'
    home.mkdir()
    cargo_bin = home / '.cargo/bin'
    cargo_bin.mkdir(parents=True)
    if with_rustup:
        rustup_home = home / '.rustup'
        toolchains = rustup_home / 'toolchains'
        toolchains.mkdir(parents=True)
        entries = list(installed)
        if not any(name.startswith('stable') for name in entries):
            entries.insert(0, 'stable-x86_64-unknown-linux-gnu')
        for tc in entries:
            tc_bin = toolchains / tc / 'bin'
            tc_bin.mkdir(parents=True, exist_ok=True)
            ver = tc.split('-', 1)[0] if tc[0].isdigit() else default_ver
            for tool in ('cargo', 'rustc'):
                exe = tc_bin / tool
                exe.write_text(f'#!/bin/sh\necho "{tool} {ver} (deadbeef 2026-01-01)"\n')
                exe.chmod(0o755)
        lines = '\n'.join(
            f'{tc} (default)' if idx == 0 else tc for idx, tc in enumerate(entries)
        )
        rustup = cargo_bin / 'rustup'
        rustup.write_text(
            '#!/bin/sh\n'
            'if [ "$1" = toolchain ] && [ "$2" = list ]; then\n'
            f'  printf "%s\\n" "{lines}"\n'
            '  exit 0\n'
            'fi\n'
            'if [ "$1" = which ] && [ "$2" = cargo ]; then\n'
            '  tc="${RUSTUP_TOOLCHAIN:-stable}"\n'
            f'  for dir in "{toolchains}"/"$tc" "{toolchains}"/"$tc"-*; do\n'
            '    if [ -x "$dir/bin/cargo" ]; then echo "$dir/bin/cargo"; exit 0; fi\n'
            '  done\n'
            '  exit 1\n'
            'fi\n'
            'exit 1\n'
        )
        rustup.chmod(0o755)
        for tool in ('cargo', 'rustc'):
            proxy = cargo_bin / tool
            proxy.write_text(
                '#!/bin/sh\n'
                'tc="${RUSTUP_TOOLCHAIN:-stable}"\n'
                f'for dir in "{toolchains}"/"$tc" "{toolchains}"/"$tc"-*; do\n'
                f'  if [ -x "$dir/bin/{tool}" ]; then exec "$dir/bin/{tool}" "$@"; fi\n'
                'done\n'
                'exit 1\n'
            )
            proxy.chmod(0o755)
        path_dir = cargo_bin
    else:
        brew_bin = tmp_path / 'homebrew/bin'
        brew_bin.mkdir(parents=True)
        ver = homebrew_ver or '1.100.1'
        for tool in ('cargo', 'rustc'):
            exe = brew_bin / tool
            exe.write_text(f'#!/bin/sh\necho "{tool} {ver} (20ddd0171 2026-11-25) (Homebrew)"\n')
            exe.chmod(0o755)
        path_dir = brew_bin
    return source, home, {'HOME': str(home), 'PATH': str(path_dir)}


def test_resolve_rust_toolchain_selects_installed_pinned_channel_over_older_default(tmp_path, monkeypatch):
    """When rustup is installed with older default (1.95.0) plus pinned 1.98.1, set RUSTUP_TOOLCHAIN=1.98.1,
    return matching provenance, and ensure resolved_child_tools puts the 1.98.1 toolchain bin first on PATH."""
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    source, home, env = _make_rust_env(
        tmp_path,
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu', '1.98.1-x86_64-unknown-linux-gnu'],
        default_ver='1.95.0',
        with_rustup=True,
    )
    resolved_env, note, provenance = gate.resolve_rust_toolchain(source, env)
    assert resolved_env['RUSTUP_TOOLCHAIN'] == '1.98.1'
    assert 'RUSTUP_TOOLCHAIN=1.98.1' in (note or '')
    assert provenance == {
        'pinned_rustc': '1.98.1',
        'used_rustc': '1.98.1 (deadbeef)',
        'matches_pin': True,
    }
    path, receipt = gate.resolved_child_tools(resolved_env)
    expected_bin = home / '.rustup/toolchains/1.98.1-x86_64-unknown-linux-gnu/bin'
    assert receipt['toolchain_bin'] == str(expected_bin)
    assert receipt['tools']['rustc'] == str(expected_bin / 'rustc')
    out = subprocess.run(['rustc', '--version'], env={'HOME': str(tmp_path / 'other'), 'PATH': path},
                         text=True, capture_output=True, check=True)
    assert 'rustc 1.98.1' in out.stdout


def test_resolve_rust_toolchain_selects_from_opt_rustup(tmp_path, monkeypatch):
    """When ~/.rustup is absent and /opt/rustup carries the pinned channel, select both RUSTUP_TOOLCHAIN and RUSTUP_HOME."""
    source, home, env = _make_rust_env(
        tmp_path,
        channel='1.98.1',
        installed=['1.98.1-x86_64-unknown-linux-gnu'],
        default_ver='1.98.1',
        with_rustup=True,
    )
    opt_rustup = tmp_path / 'opt-rustup'
    (home / '.rustup').rename(opt_rustup)
    # Rewire fake rustup/proxies to use opt_rustup toolchains.
    old_tc = str(home / '.rustup/toolchains')
    new_tc = str(opt_rustup / 'toolchains')
    for tool in ('rustup', 'cargo', 'rustc'):
        p = home / '.cargo/bin' / tool
        p.write_text(p.read_text().replace(old_tc, new_tc))
    monkeypatch.setattr(gate, 'RUSTUP_HOME', opt_rustup)
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    resolved_env, note, provenance = gate.resolve_rust_toolchain(source, env)
    assert resolved_env['RUSTUP_TOOLCHAIN'] == '1.98.1'
    assert resolved_env['RUSTUP_HOME'] == str(opt_rustup)
    assert provenance == {
        'pinned_rustc': '1.98.1',
        'used_rustc': '1.98.1 (deadbeef)',
        'matches_pin': True,
    }


@pytest.mark.parametrize('override', ['stable', '1.99.0', '1.95.0', '1.98.1-beta.1'])
def test_resolve_rust_toolchain_fails_closed_on_mismatched_override(tmp_path, monkeypatch, override):
    """Inherited RUSTUP_TOOLCHAIN that does not match rust/rust-toolchain.toml always fails closed."""
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    source, _, env = _make_rust_env(
        tmp_path,
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu', '1.98.1-x86_64-unknown-linux-gnu',
                   '1.99.0-x86_64-unknown-linux-gnu'],
        default_ver='1.95.0',
        with_rustup=True,
    )
    env['RUSTUP_TOOLCHAIN'] = override
    with pytest.raises(SystemExit) as refused:
        gate.resolve_rust_toolchain(source, env)
    msg = str(refused.value)
    assert 'rust-toolchain-mismatch' in msg
    assert '1.98.1' in msg
    assert 'value withheld' in msg
    if override != '1.98.1':
        assert override not in msg


@pytest.mark.parametrize('override', ['1.98.1', '1.98.1-x86_64-unknown-linux-gnu'])
def test_resolve_rust_toolchain_accepts_matching_override_only_when_installed(tmp_path, monkeypatch, override):
    """Matching inherited RUSTUP_TOOLCHAIN succeeds if installed in rustup and fails closed if missing."""
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    source, _, env = _make_rust_env(
        tmp_path / 'present',
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu', '1.98.1-x86_64-unknown-linux-gnu'],
        default_ver='1.95.0',
        with_rustup=True,
    )
    env['RUSTUP_TOOLCHAIN'] = override
    resolved_env, _, provenance = gate.resolve_rust_toolchain(source, env)
    assert resolved_env['RUSTUP_TOOLCHAIN'] == override
    assert provenance == {
        'pinned_rustc': '1.98.1',
        'used_rustc': '1.98.1 (deadbeef)',
        'matches_pin': True,
    }

    missing_src, _, missing_env = _make_rust_env(
        tmp_path / 'missing',
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu'],
        default_ver='1.100.1',
        with_rustup=True,
    )
    missing_env['RUSTUP_TOOLCHAIN'] = override
    with pytest.raises(SystemExit, match='rust-toolchain-missing'):
        gate.resolve_rust_toolchain(missing_src, missing_env)


@pytest.mark.parametrize('default_ver', ['1.95.0', '1.99.0', '1.100.1'])
def test_resolve_rust_toolchain_fails_closed_when_rustup_missing_pin_regardless_of_active_version(
        tmp_path, monkeypatch, default_ver):
    """When rustup is installed and the pinned channel is missing, fail closed even if active rustc is newer."""
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    source, _, env = _make_rust_env(
        tmp_path,
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu'],
        default_ver=default_ver,
        with_rustup=True,
    )
    with pytest.raises(SystemExit) as refused:
        gate.resolve_rust_toolchain(source, env)
    msg = str(refused.value)
    assert 'rust-toolchain-missing' in msg
    assert '1.98.1' in msg
    assert default_ver in msg
    assert 'rustup toolchain install 1.98.1' in msg


def test_resolve_rust_toolchain_no_rustup_fails_closed_when_older_or_unreadable(tmp_path, monkeypatch):
    """On hosts without rustup, active rustc < pinned channel (or unreadable) fails closed."""
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    source, _, env = _make_rust_env(tmp_path / 'older', channel='1.98.1', with_rustup=False, homebrew_ver='1.95.0')
    with pytest.raises(SystemExit) as refused:
        gate.resolve_rust_toolchain(source, env)
    msg = str(refused.value)
    assert 'rust-toolchain-too-old' in msg
    assert '1.95.0' in msg and '1.98.1' in msg

    unreadable_src, _, unreadable_env = _make_rust_env(
        tmp_path / 'unreadable', channel='1.98.1', with_rustup=False, homebrew_ver='1.100.1'
    )
    rustc_path = Path(unreadable_env['PATH']) / 'rustc'
    rustc_path.write_text('#!/bin/sh\necho "broken output"\n')
    with pytest.raises(SystemExit, match='rust-toolchain-unreadable'):
        gate.resolve_rust_toolchain(unreadable_src, unreadable_env)


@pytest.mark.parametrize('homebrew_ver, expected_match', [
    ('1.100.1', False),
    ('1.98.1', True),
])
def test_resolve_rust_toolchain_no_rustup_allows_ge_pin_and_records_receipt_provenance(
        tmp_path, monkeypatch, homebrew_ver, expected_match):
    """Hosts without rustup (e.g. Homebrew rustc 1.100.1 on raptor) allow >= pin with a visible log note
    and record pinned_rustc, used_rustc, and matches_pin in the published receipt."""
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    source, _, env = _make_rust_env(tmp_path, channel='1.98.1', with_rustup=False, homebrew_ver=homebrew_ver)
    resolved_env, note, provenance = gate.resolve_rust_toolchain(source, env)
    assert 'RUSTUP_TOOLCHAIN' not in resolved_env
    assert note and homebrew_ver in note and '1.98.1' in note
    if not expected_match:
        assert 'warning:' in note and 'matches_pin=false' in note
    assert provenance == {
        'pinned_rustc': '1.98.1',
        'used_rustc': f'{homebrew_ver} (20ddd0171)',
        'matches_pin': expected_match,
    }
    path, receipt = gate.resolved_child_tools(resolved_env)
    assert receipt['toolchain_bin'] is None
    out = subprocess.run(['rustc', '--version'], env={'HOME': env['HOME'], 'PATH': path},
                         text=True, capture_output=True, check=True)
    assert f'rustc {homebrew_ver}' in out.stdout

    # Verify publishable() and render() carry the exact provenance into cpu-gate.json and cpu-gate.md.
    record = dict(
        task='tc-prov', verdict='pass', status='pass', head='a' * 40, dirty=False,
        source=str(ROOT), rust_toolchain=provenance, suites=[],
    )
    verdict, md = gate.publish(record, tmp_path)
    assert verdict == 'pass'
    published = json.loads((tmp_path / 'cpu-gate.json').read_text())
    assert published['rust_toolchain'] == {
        'pinned_rustc': '1.98.1',
        'used_rustc': f'{homebrew_ver} (20ddd0171)',
        'matches_pin': expected_match,
    }
    assert f'used {homebrew_ver} (20ddd0171) (pinned 1.98.1,' in md
    assert ('matches pin' if expected_match else 'differs from pin') in md


def test_resolve_rust_toolchain_noop_when_toolchain_file_absent(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    source, _, env = _make_rust_env(tmp_path, channel=None, with_rustup=True)
    resolved_env, note, provenance = gate.resolve_rust_toolchain(source, env)
    assert resolved_env == env and note is None and provenance is None


def test_main_honors_rust_toolchain_before_resolving_tools_and_records_receipt(tmp_path, monkeypatch):
    """main() pins RUSTUP_TOOLCHAIN before resolved_child_tools(), fails fast on missing/mismatched pins
    before builds/, and records rust_toolchain provenance on args (and into published receipts)."""
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'RUSTUP_HOME', tmp_path / 'no-opt-rustup')
    monkeypatch.setattr(gate, 'HOMEBREW_BIN', tmp_path / 'no-homebrew')
    monkeypatch.delenv('RUSTUP_TOOLCHAIN', raising=False)
    monkeypatch.delenv('RUSTUP_HOME', raising=False)
    monkeypatch.delenv('CARGO_HOME', raising=False)

    # 1. Missing pinned channel fails fast even when rustup's default rustc is newer, before touching builds/.
    bad_source, _, bad_env = _make_rust_env(
        tmp_path / 'missing-pin',
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu'],
        default_ver='1.100.1',
        with_rustup=True,
    )
    monkeypatch.setenv('HOME', bad_env['HOME'])
    monkeypatch.setenv('PATH', bad_env['PATH'])
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'tc-fail', '--source', str(bad_source), '--cargo', 'x'])
    with pytest.raises(SystemExit) as refused:
        gate.main()
    assert 'rust-toolchain-missing' in str(refused.value)
    assert 'rustup toolchain install 1.98.1' in str(refused.value)
    assert not (tmp_path / 'builds/tc-fail').exists()

    # 2. Mismatched inherited RUSTUP_TOOLCHAIN fails closed before builds/.
    ok_source, ok_home, ok_env = _make_rust_env(
        tmp_path / 'ok-pin',
        channel='1.98.1',
        installed=['stable-x86_64-unknown-linux-gnu', '1.98.1-x86_64-unknown-linux-gnu'],
        default_ver='1.95.0',
        with_rustup=True,
    )
    monkeypatch.setenv('HOME', ok_env['HOME'])
    monkeypatch.setenv('PATH', ok_env['PATH'])
    monkeypatch.setenv('RUSTUP_TOOLCHAIN', 'stable')
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'tc-mismatch', '--source', str(ok_source), '--cargo', 'x'])
    with pytest.raises(SystemExit, match='rust-toolchain-mismatch'):
        gate.main()
    assert not (tmp_path / 'builds/tc-mismatch').exists()

    # 3. Installed pinned channel sets RUSTUP_TOOLCHAIN before resolved_child_tools() and records matches_pin=True.
    monkeypatch.delenv('RUSTUP_TOOLCHAIN', raising=False)
    seen = {}

    def stop_at_run_gate(args, root):
        seen['toolchain'] = os.environ.get('RUSTUP_TOOLCHAIN')
        seen['resolved'] = args.resolved_tools
        seen['rust_toolchain'] = args.rust_toolchain
        return 0

    monkeypatch.setattr(gate, 'assert_build_filesystem', lambda path: None)
    monkeypatch.setattr(gate, 'run_gate', stop_at_run_gate)
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'tc-ok', '--source', str(ok_source), '--cargo', 'x'])
    assert gate.main() == 0
    assert seen['toolchain'] == '1.98.1'
    assert seen['resolved']['toolchain_bin'] == str(ok_home / '.rustup/toolchains/1.98.1-x86_64-unknown-linux-gnu/bin')
    assert seen['rust_toolchain'] == {
        'pinned_rustc': '1.98.1',
        'used_rustc': '1.98.1 (deadbeef)',
        'matches_pin': True,
    }

    # 4. Host without rustup (Homebrew 1.100.1 >= 1.98.1) succeeds and records matches_pin=False on args.
    brew_source, _, brew_env = _make_rust_env(
        tmp_path / 'brew-host',
        channel='1.98.1',
        with_rustup=False,
        homebrew_ver='1.100.1',
    )
    monkeypatch.setenv('HOME', brew_env['HOME'])
    monkeypatch.setenv('PATH', brew_env['PATH'])
    monkeypatch.delenv('RUSTUP_TOOLCHAIN', raising=False)
    seen.clear()
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'tc-brew', '--source', str(brew_source), '--cargo', 'x'])
    assert gate.main() == 0
    assert seen['toolchain'] is None
    assert seen['rust_toolchain'] == {
        'pinned_rustc': '1.98.1',
        'used_rustc': '1.100.1 (20ddd0171)',
        'matches_pin': False,
    }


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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
    result = gate.cargo(ROOT, tmp_path, SimpleNamespace(**vars(ARGS), full=full, require_qwen4moe=full), env)
    assert result['status'] == 'pass'
    assert calls[1].get('CUTEAFD_DEPLOYMENT_TEST_HF_HOME') == expected
    manifest = env.get('CUTEAFD_DEPLOYMENT_TEST_PROGRAMS',
                       str(tmp_path / 'Developer/cuteafd/peerswarm.state/caches/builds/placement-inputs/current/share/PROGRAMS.json'))
    assert all(call['CUTEAFD_DEPLOYMENT_TEST_PROGRAMS'] == manifest for call in calls)
    assert result['deployment_test_programs'] == manifest
    assert calls[1].get('CUTEAFD_TEST_PYTHON') == '/gate-venv/bin/python'
    assert calls[1].get('CUTEAFD_REQUIRE_QWEN4MOE_COMPANION') == ('1' if full else None)
    assert 'CUTEAFD_REQUIRE_QWEN4MOE_COMPANION' not in env
    assert 'CUTEAFD_TEST_PYTHON' not in env
    assert ('CUTEAFD_DEPLOYMENT_TEST_HF_HOME' in env) == (inventory == 'override')


@pytest.mark.parametrize('flags', [[], ['--full', '--skip-live-planners'], ['--full', '--cargo', 'budget_cli']])
def test_qwen_companion_requirement_cannot_skip_the_installed_sweep(monkeypatch, capsys, flags):
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'kit-required', '--require-qwen4moe', *flags])
    with pytest.raises(SystemExit) as stopped:
        gate.main()
    assert stopped.value.code == 2
    assert '--require-qwen4moe requires --full' in capsys.readouterr().err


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


def test_build_slot_refuses_unknown_resource(tmp_path):
    result = subprocess.run(
        [gate.HWLOCK.peerswarm_bin(), '--root', str(ROOT), 'resource', 'exec', '--locks', 'nonexistent', '--', 'true'],
        capture_output=True, text=True,
        env={**minimal_env(), 'PEERSWARM_STATE_DIR': str(tmp_path / 'ps-state')},
    )
    assert result.returncode != 0 and 'unknown resource' in result.stderr
    result = subprocess.run(
        gate.HWLOCK.exec_argv(['build'], ['true'], wait=5, owner='test-build-slot'),
        capture_output=True, text=True,
        env={**minimal_env(), 'PEERSWARM_STATE_DIR': str(tmp_path / 'ps-state')},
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
                   env={**minimal_env(), 'GIT_AUTHOR_NAME': 't', 'GIT_AUTHOR_EMAIL': 't@t', 'GIT_COMMITTER_NAME': 't',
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
    barrier = threading.Barrier(2, timeout=120)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'checked', lambda cmd, **k: 'abc' if 'rev-parse' in cmd else '')
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
def test_scratch_is_removed_on_every_exit_unless_kept(tmp_path, monkeypatch, rust_toolchain_resolved, keep, outcome):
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

        monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, e=extra_env, **k: {**env, **e})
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

        monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
         'time.sleep(600)\n',
         str(lock_path), str(ready_path)],
    )
    try:
        deadline = time.monotonic() + 120
        while not ready_path.exists():
            assert time.monotonic() < deadline and holder.poll() is None
            time.sleep(0.01)

        monkeypatch.setattr(gate, 'compiler_cache_env',
                            lambda source, root, env, **k: {**env, 'CUTEAFD_KACHE_ACTIVE': '/bin/true'})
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
        holder.wait(timeout=60)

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
         'time.sleep(600)\n',
         str(tmp_lock), str(live_lock), str(ready)],
    )
    try:
        deadline = time.monotonic() + 120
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
        holder.wait(timeout=60)

    # After SIGKILL releases flocks, clean_scratch reclaims the crashed run, legacy entry, and empty head/tmp.
    removed_after = gate.clean_scratch(root)
    assert str(tmp_dir) in removed_after
    assert not live_run.exists() and not live_lock.exists()
    assert not legacy_flat.exists()
    assert not tmp_dir.exists()
    assert tmp_lock.is_file()  # shared .tmp.lock stays in place to preserve flock inode identity


def test_interrupt_stops_running_suites(tmp_path):
    log_path = tmp_path / 'log'
    import threading
    result = {}
    worker = threading.Thread(target=lambda: result.update(code=gate.run_logged(
        ['sh', '-c', 'sleep 600 & wait'], log_path, minimal_env(), tmp_path, 120)))
    gate.STOPPING.clear()
    worker.start()
    try:
        deadline = time.monotonic() + 120
        while not gate.CHILDREN:
            assert time.monotonic() < deadline and worker.is_alive()
            time.sleep(0.01)
        with pytest.raises(KeyboardInterrupt):
            gate.interrupt(15, None)
        worker.join(120)
        assert not worker.is_alive() and result['code'][0] != 0
        assert gate.run_logged(['true'], tmp_path / 'log2', minimal_env(), tmp_path, 10)[0] == 130
    finally:
        gate.STOPPING.clear()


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


def test_v4_live_planners_are_explicit_full_tier_requirements():
    assert set(gate.LIVE_PLANNERS) <= set(gate.FULL_TESTS)
    for sms in (188, 170):
        assert f'families::deepseek_v4::placement_tests::planner_equals_runtime_deepseek_v4_sm{sms}' in gate.LIVE_PLANNERS
    assert 'families::deepseek_v4::placement_tests::planner_equals_runtime_deepseek_v4_measured' in gate.LIVE_PLANNERS
    assert 'serving_capacity::v4_placement::tp2_tests::real_tp2_costs_match_catalog_reference' in gate.LIVE_PLANNERS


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
    test_id = 'families::kimi_k3::device::packing_inventory_tests::installed_kimi_programs_equal_runtime_required_packing_inventory'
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


@pytest.mark.parametrize("remote", [False, True])
def test_kache_remote_disables_mutable_predictions(tmp_path, remote):
    import tomllib

    env, _ = gate.scrub_compiler_cache_env(os.environ)
    env.update(HOME=str(tmp_path), CUTEAFD_KACHE=shutil.which('true'),
               CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'local'),
               CUTEAFD_KACHE_REMOTE=str(tmp_path / 'remote') if remote else '',
               KACHE_INPUT_PREDICTIONS='1')
    configured = gate.compiler_cache_env(ROOT, tmp_path / 'build', env)
    cache = tomllib.loads(Path(configured['KACHE_CONFIG']).read_text())['cache']
    assert configured['KACHE_INPUT_PREDICTIONS'] == ('0' if remote else '1')
    assert configured['KACHE_CACHE_DIR'] == str(tmp_path / 'local' / gate.platform.machine())
    if remote:
        assert cache['input_predictions'] is False
        assert cache['remote'] == dict(type='filesystem', path=str(tmp_path / 'remote'),
                                       prefix='artifacts/' + gate.platform.machine())
    else:
        assert 'input_predictions' not in cache
        assert 'remote' not in cache


def test_missing_compiler_cache_is_fail_soft(tmp_path, capsys):
    env, _ = gate.scrub_compiler_cache_env(os.environ)
    env['CUTEAFD_KACHE'] = '/nonexistent/kache'
    configured = gate.compiler_cache_env(ROOT, tmp_path, env)
    assert not configured.get('RUSTC_WRAPPER')
    assert 'using plain compilers' in capsys.readouterr().err


def test_prepared_rust_target_keeps_stable_wrapper_paths_and_isolates_per_run_telemetry(tmp_path):
    """Repeated runs of one task reuse identical wrapper/compiler paths while isolating per-run telemetry."""
    import concurrent.futures
    import shlex
    import stat as _stat

    kache_log = tmp_path / 'kache-invocations.jsonl'
    kache = tmp_path / 'fake-kache'
    kache.write_text(
        '#!/usr/bin/env python3\n'
        'import json, os, subprocess, sys\n'
        'if sys.argv[1:] == ["--version"]:\n'
        '    sys.exit(0)\n'
        'if sys.argv[1:3] == ["--json", "stats"]:\n'
        '    with open(os.environ["TEST_KACHE_LOG"], "a") as out:\n'
        '        out.write(json.dumps({"kind": "stats", "argv": sys.argv[1:]}) + "\\n")\n'
        '    print(json.dumps({"summary": {"local_hits": 1, "remote_hits": 0, "prefetch_hits": 0, "misses": 0}}))\n'
        '    sys.exit(0)\n'
        'with open(os.environ["TEST_KACHE_LOG"], "a") as out:\n'
        '    out.write(json.dumps({\n'
        '        "kind": "compile",\n'
        '        "event_root": os.environ.get("KACHE_EVENT_ROOT"),\n'
        '        "config": os.environ.get("KACHE_CONFIG"),\n'
        '        "warning_dir": os.environ.get("CUTEAFD_KACHE_WARNING_DIR"),\n'
        '        "argv": sys.argv[1:],\n'
        '    }) + "\\n")\n'
        'if os.environ.get("TEST_KACHE_FAIL") == "1":\n'
        '    sys.exit(2)\n'
        'sys.exit(subprocess.call(sys.argv[1:]))\n'
    )
    kache.chmod(0o755)

    head = tmp_path / 'task' / 'head'
    base_env, _ = gate.scrub_compiler_cache_env(os.environ)
    base_env.update(
        HOME=str(tmp_path),
        CUTEAFD_KACHE=str(kache),
        CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'cache'),
        TEST_KACHE_LOG=str(kache_log),
    )

    with gate.prepared_rust_target(ROOT, head, ARGS, base_env, 'target-cpu-gate') as (env1, target1, run1, _):
        cc1_mtime = Path(env1['CC']).stat().st_mtime_ns
        launcher1_mtime = Path(env1['RUSTC_WRAPPER']).stat().st_mtime_ns
        # Run 1 fails kache once -> fallback recorded strictly inside run1.
        r1 = subprocess.run([env1['CC'], '--version'], env={**env1, 'TEST_KACHE_FAIL': '1'},
                            capture_output=True, text=True)
        assert r1.returncode == 0
        receipt1 = gate.compiler_cache_receipt(env1, target1, run1)

    with gate.prepared_rust_target(ROOT, head, ARGS, base_env, 'target-cpu-gate') as (env2, target2, run2, _):
        # Run 2 invokes via CMake launcher + CC shim: must wrap the real compiler ONCE through kache
        # and stay cached despite run1's fallback record.
        r2 = subprocess.run([env2['CMAKE_C_COMPILER_LAUNCHER'], env2['CC'], '--version'], env=env2,
                            capture_output=True, text=True)
        assert r2.returncode == 0
        receipt2 = gate.compiler_cache_receipt(env2, target2, run2)

    wrappers = head / 'compiler-cache-wrappers'
    assert target1 == target2 == head / 'target-cpu-gate-kache'
    assert _stat.S_IMODE(wrappers.stat().st_mode) == 0o700
    assert _stat.S_IMODE(run1.stat().st_mode) == 0o700
    assert _stat.S_IMODE(run2.stat().st_mode) == 0o700

    # All compiler and launcher paths are byte-for-byte identical across runs and live outside compiler-cache-runs/.
    for key in ('CC', 'CXX', 'CUTEAFD_KACHE_SHIM_DIR', 'RUSTC_WRAPPER',
                'CMAKE_C_COMPILER_LAUNCHER', 'CMAKE_CXX_COMPILER_LAUNCHER'):
        assert env1[key] == env2[key], f'{key} changed across runs: {env1[key]} != {env2[key]}'
        assert 'compiler-cache-runs' not in env1[key]
        assert Path(env1[key]).resolve().is_relative_to(wrappers.resolve())
    assert env1['RUSTC_WRAPPER'] == str((wrappers / 'compiler-cache.sh').resolve())
    assert Path(env2['CC']).stat().st_mtime_ns == cc1_mtime
    assert Path(env2['RUSTC_WRAPPER']).stat().st_mtime_ns == launcher1_mtime

    # Shim body matches _export_cache.resolve_compiler_shim contract: `exec <.../compiler-cache.sh> <real_cc> "$@"`.
    exec_line = next(line for line in Path(env1['CC']).read_text().splitlines() if line.startswith('exec '))
    parts = shlex.split(exec_line)
    assert parts[1] == env1['RUSTC_WRAPPER'] and parts[1].endswith('/compiler-cache.sh')
    assert Path(parts[2]).is_file()

    # Per-run telemetry, config, and failure records remain completely isolated.
    assert run1 != run2
    assert env1['KACHE_EVENT_ROOT'] == str(run1.resolve())
    assert env2['KACHE_EVENT_ROOT'] == str(run2.resolve())
    assert env1['KACHE_CONFIG'] != env2['KACHE_CONFIG']
    assert env1['CUTEAFD_KACHE_WARNING_DIR'] != env2['CUTEAFD_KACHE_WARNING_DIR']
    assert receipt1['mode'] == 'fallback' and receipt1['event_root'] == str(run1) and receipt1['hits'] == 1
    assert receipt2['mode'] == 'kache' and receipt2['event_root'] == str(run2) and receipt2['hits'] == 1

    events = [json.loads(line) for line in kache_log.read_text().splitlines()]
    compiles = [e for e in events if e['kind'] == 'compile']
    stats_queries = [e for e in events if e['kind'] == 'stats']
    assert len(compiles) == 2
    assert compiles[0]['event_root'] == str(run1.resolve())
    assert compiles[1]['event_root'] == str(run2.resolve())
    assert compiles[1]['argv'][0] == parts[2]  # wrapped real compiler once, not the shim script
    assert [q['argv'] for q in stats_queries] == [
        ['--json', 'stats', '--root', str(run1), '--full'],
        ['--json', 'stats', '--root', str(run2), '--full'],
    ]

    # Concurrent cold setup sharing the same wrapper_root is race-free (unique temp files + os.replace).
    cold_wrappers = tmp_path / 'concurrent' / 'compiler-cache-wrappers'
    def setup_one(idx):
        return gate.compiler_cache_env(ROOT, tmp_path / 'concurrent' / 'runs' / f'r{idx}', base_env,
                                       wrapper_root=cold_wrappers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(setup_one, range(4)))
    assert len({r['CC'] for r in results}) == 1
    assert len({r['RUSTC_WRAPPER'] for r in results}) == 1
    assert not list(cold_wrappers.rglob('*.tmp'))


def test_stable_wrapper_survives_deleted_synced_source_checkout(tmp_path):
    """Synced remote checkouts change path every job; staged wrappers remain identical and runnable after GC."""
    kache = tmp_path / 'kache'
    kache.write_text('#!/bin/sh\n[ "$1" = --version ] && exit 0\nexec "$@"\n')
    kache.chmod(0o755)

    def make_source(name):
        src = tmp_path / name
        for rel in ('scripts/build/compiler-cache.sh', 'scripts/build/assert-build-filesystem.py',
                    'scripts/build/kache-max-size.py', 'scripts/lib/peerswarm.sh'):
            dst = src / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst)
        return src

    gen1 = make_source('sync-gen-1')
    gen2 = make_source('sync-gen-2')
    head = tmp_path / 'task' / 'head'
    base_env, _ = gate.scrub_compiler_cache_env(os.environ)
    base_env.update(HOME=str(tmp_path), CUTEAFD_KACHE=str(kache),
                    CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'cache'))

    with gate.prepared_rust_target(gen1, head, ARGS, base_env, 'target-cpu-gate') as (env1, _, _, _):
        pass
    # Delete gen1 as remote sync GC would between jobs.
    shutil.rmtree(gen1)
    assert subprocess.run([env1['CMAKE_C_COMPILER_LAUNCHER'], env1['CC'], '--version'],
                          env=env1, capture_output=True).returncode == 0

    with gate.prepared_rust_target(gen2, head, ARGS, base_env, 'target-cpu-gate') as (env2, _, _, _):
        for key in ('CC', 'CXX', 'CUTEAFD_KACHE_SHIM_DIR', 'RUSTC_WRAPPER',
                    'CMAKE_C_COMPILER_LAUNCHER', 'CMAKE_CXX_COMPILER_LAUNCHER'):
            assert env1[key] == env2[key]
        assert subprocess.run([env2['CMAKE_C_COMPILER_LAUNCHER'], env2['CC'], '--version'],
                              env=env2, capture_output=True).returncode == 0


def test_reused_task_cmake_install_prefix_preserved_and_stale_cache_self_heals(tmp_path):
    """Real CMake repro of turbojpeg-sys #758: pre-fix stale caches self-heal once, then stay stable across runs."""
    cmake_bin = shutil.which('cmake')
    assert cmake_bin, 'cmake is required for cpu-gate script tests'

    kache = tmp_path / 'kache'
    kache.write_text('#!/bin/sh\n[ "$1" = --version ] && exit 0\nexec "$@"\n')
    kache.chmod(0o755)

    # Minimal libjpeg-turbo-style CMakeLists.txt: overrides CMAKE_INSTALL_PREFIX to an unwritable
    # default path whenever CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT is true (which CMake
    # re-triggers when CMAKE_C_COMPILER changes over an existing CMakeCache.txt).
    src = tmp_path / 'libjpeg_repro'
    src.mkdir()
    (src / 'CMakeLists.txt').write_text(
        'cmake_minimum_required(VERSION 3.10)\n'
        'project(repro C)\n'
        'if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)\n'
        '  set(CMAKE_INSTALL_PREFIX "/opt/libjpeg-turbo" CACHE PATH "" FORCE)\n'
        'endif()\n'
        'add_library(repro STATIC a.c)\n'
        'install(TARGETS repro ARCHIVE DESTINATION lib)\n'
    )
    (src / 'a.c').write_text('int repro_ok(void) { return 0; }\n')

    head = tmp_path / 'task' / 'head'
    base_env, _ = gate.scrub_compiler_cache_env(os.environ)
    base_env.update(HOME=str(tmp_path), CUTEAFD_KACHE=str(kache),
                    CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'cache'))

    # Seed a pre-fix CMakeCache.txt inside target-cpu-gate-kache pointing at an old per-run shim path.
    out_dir = head / 'target-cpu-gate-kache' / 'debug' / 'build' / 'turbojpeg-sys-deadbeef' / 'out'
    bld_dir = out_dir / 'build'
    bld_dir.mkdir(parents=True)
    old_shim = head / 'compiler-cache-runs' / 'oldrun000000' / 'compiler-cache' / 'bin' / '0000' / 'cc'
    old_shim.parent.mkdir(parents=True)
    old_shim.write_text('#!/bin/sh\nexec /usr/bin/cc "$@"\n')
    old_shim.chmod(0o755)
    subprocess.run([cmake_bin, str(src), f'-DCMAKE_INSTALL_PREFIX={out_dir}', f'-DCMAKE_C_COMPILER={old_shim}'],
                   cwd=bld_dir, env=base_env, check=True, capture_output=True)
    shutil.rmtree(head / 'compiler-cache-runs' / 'oldrun000000')

    # Run 1 (transition from pre-fix layout): stale CMakeCache.txt is cleared before Cargo runs,
    # so cmake-rs configures cleanly with the stable wrapper and preserves CMAKE_INSTALL_PREFIX.
    with gate.prepared_rust_target(ROOT, head, ARGS, base_env, 'target-cpu-gate') as (env1, target1, _, _):
        assert target1 == head / 'target-cpu-gate-kache'
        assert not (bld_dir / 'CMakeCache.txt').exists()
        assert not (bld_dir / 'CMakeFiles').exists()
        cfg1 = subprocess.run(
            [cmake_bin, str(src), f'-DCMAKE_INSTALL_PREFIX={out_dir}',
             f'-DCMAKE_C_COMPILER={env1["CC"]}', f'-DCMAKE_CXX_COMPILER={env1["CXX"]}'],
            cwd=bld_dir, env=env1, capture_output=True, text=True, check=True,
        )
        assert 'You have changed variables' not in cfg1.stderr
        subprocess.run([cmake_bin, '--build', '.', '--target', 'install'],
                       cwd=bld_dir, env=env1, check=True, capture_output=True)
        assert (out_dir / 'lib' / 'librepro.a').is_file()

    # Run 2 (reused task slug, new run_id): CMakeCache.txt matches the stable wrapper (including
    # cmake-rs's unused CMAKE_CXX_COMPILER:UNINITIALIZED entry on a C-only project), is NOT
    # purged, and re-running cmake preserves CMAKE_INSTALL_PREFIX without wiping the cache.
    cache_before = (bld_dir / 'CMakeCache.txt').read_text()
    assert f'CMAKE_INSTALL_PREFIX:PATH={out_dir}' in cache_before
    assert f'CMAKE_CXX_COMPILER:UNINITIALIZED={env1["CXX"]}' in cache_before
    with gate.prepared_rust_target(ROOT, head, ARGS, base_env, 'target-cpu-gate') as (env2, target2, _, _):
        assert target2 == target1
        assert (bld_dir / 'CMakeCache.txt').is_file()
        assert (bld_dir / 'CMakeFiles').is_dir()
        cfg2 = subprocess.run(
            [cmake_bin, str(src), f'-DCMAKE_INSTALL_PREFIX={out_dir}',
             f'-DCMAKE_C_COMPILER={env2["CC"]}', f'-DCMAKE_CXX_COMPILER={env2["CXX"]}'],
            cwd=bld_dir, env=env2, capture_output=True, text=True, check=True,
        )
        assert 'You have changed variables' not in cfg2.stderr
        assert '/opt/libjpeg-turbo' not in (bld_dir / 'CMakeCache.txt').read_text()
        subprocess.run([cmake_bin, '--build', '.', '--target', 'install'],
                       cwd=bld_dir, env=env2, check=True, capture_output=True)
        assert (out_dir / 'lib' / 'librepro.a').is_file()

    # Run 3 (after CMake reconfigure turned CMAKE_C_COMPILER into UNINITIALIZED while keeping
    # CMAKE_C_COMPILER-ADVANCED:INTERNAL=1): steady state stays intact, no false purge.
    with gate.prepared_rust_target(ROOT, head, ARGS, base_env, 'target-cpu-gate') as (env3, target3, _, _):
        assert target3 == target1
        assert (bld_dir / 'CMakeCache.txt').is_file()
        assert (bld_dir / 'CMakeFiles').is_dir()


def test_purge_stale_cmake_caches_handles_managed_transitions_and_plain_mode(tmp_path):
    """purge_stale_cmake_caches removes only stale cpu-gate-managed caches and leaves matching ones alone."""
    head = tmp_path / 'head'
    cc_cur = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    cc_old_sha = head / 'compiler-cache-wrappers' / 'bin' / '0000111122223333' / 'cc'
    cc_old_run = head / 'compiler-cache-runs' / 'oldrun123456' / 'compiler-cache' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    launcher_cur = head / 'compiler-cache-wrappers' / 'compiler-cache.sh'
    launcher_old_sync = tmp_path / 'sync-gen-1' / 'scripts' / 'build' / 'compiler-cache.sh'
    for path in (cc_cur, cc_old_sha, cc_old_run, launcher_cur, launcher_old_sync):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\n')
        path.chmod(0o755)

    target = head / 'target-cpu-gate-kache'
    def seed(crate, text):
        bld = target / 'debug' / 'build' / crate / 'out' / 'build'
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('x')
        (bld / 'CMakeCache.txt').write_text(text)
        return bld

    same = seed('same-1', f'CMAKE_C_COMPILER:FILEPATH={cc_cur}\nCMAKE_C_COMPILER_LAUNCHER:STRING={launcher_cur}\n')
    stale_run = seed('stale-run-2', f'CMAKE_C_COMPILER:FILEPATH={cc_old_run}\nCMAKE_C_COMPILER_LAUNCHER:STRING={launcher_cur}\n')
    stale_sha = seed('stale-sha-3', f'CMAKE_C_COMPILER:FILEPATH={cc_old_sha}\nCMAKE_C_COMPILER_LAUNCHER:STRING={launcher_cur}\n')
    stale_launcher = seed('stale-launcher-4', f'CMAKE_C_COMPILER:FILEPATH={cc_cur}\nCMAKE_C_COMPILER_LAUNCHER:STRING={launcher_old_sync}\n')

    env = {'PATH': os.environ['PATH'], 'CC': str(cc_cur), 'CMAKE_C_COMPILER_LAUNCHER': str(launcher_cur)}
    purged = gate.purge_stale_cmake_caches(target, env)
    assert set(purged) == {str(stale_run), str(stale_sha), str(stale_launcher)}
    assert (same / 'CMakeCache.txt').is_file() and (same / 'CMakeFiles').is_dir()
    for stale in (stale_run, stale_sha, stale_launcher):
        assert not (stale / 'CMakeCache.txt').exists() and not (stale / 'CMakeFiles').exists()

    # Plain mode (CC/launcher unset): plain system cc stays untouched; any remaining cpu-gate-managed
    # compiler wrapper or compiler-cache.sh launcher is purged.
    sys_cc = shutil.which('cc')
    assert sys_cc
    plain_ok = seed('plain-ok-5', f'CMAKE_C_COMPILER:FILEPATH={sys_cc}\n')
    plain_stale_launcher = seed('plain-stale-6', f'CMAKE_C_COMPILER:FILEPATH={sys_cc}\nCMAKE_C_COMPILER_LAUNCHER:STRING={launcher_cur}\n')
    plain_stale_cc = seed('plain-stale-7', f'CMAKE_C_COMPILER:FILEPATH={cc_cur}\n')
    purged_plain = gate.purge_stale_cmake_caches(target, {'PATH': os.environ['PATH']})
    assert set(purged_plain) == {str(same), str(plain_stale_launcher), str(plain_stale_cc)}
    assert (plain_ok / 'CMakeCache.txt').is_file() and (plain_ok / 'CMakeFiles').is_dir()
    for stale in (same, plain_stale_launcher, plain_stale_cc):
        assert not (stale / 'CMakeCache.txt').exists() and not (stale / 'CMakeFiles').exists()


def test_purge_stale_cmake_caches_preserves_custom_project_compilers_and_launchers(tmp_path):
    """Build-script/project-selected compilers and launchers outside cpu-gate management are never purged."""
    import shlex

    sys_cc = shutil.which('cc')
    assert sys_cc
    sys_cc_real = os.path.realpath(sys_cc)
    head = tmp_path / 'head'
    cc_managed = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    launcher_managed = head / 'compiler-cache-wrappers' / 'compiler-cache.sh'
    custom_clang = tmp_path / 'toolchains' / 'llvm' / 'bin' / 'clang'
    custom_cross = tmp_path / 'toolchains' / 'cross' / 'bin' / 'aarch64-linux-gnu-gcc'
    custom_launcher = tmp_path / 'tools' / 'ccache'
    for path in (launcher_managed, custom_clang, custom_cross, custom_launcher):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\n')
        path.chmod(0o755)
    cc_managed.parent.mkdir(parents=True, exist_ok=True)
    cc_managed.write_text(f'#!/bin/sh\nexec {shlex.quote(str(launcher_managed))} {shlex.quote(sys_cc_real)} "$@"\n')
    cc_managed.chmod(0o755)

    target = head / 'target-cpu-gate-kache'
    def seed(crate, text):
        bld = target / 'debug' / 'build' / crate / 'out' / 'build'
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('keep')
        (bld / 'CMakeCache.txt').write_text(text)
        return bld

    clang_bld = seed('custom-clang-1', f'CMAKE_C_COMPILER:FILEPATH={custom_clang}\n')
    cross_bld = seed(
        'custom-cross-2',
        f'CMAKE_C_COMPILER:FILEPATH={custom_cross}\nCMAKE_C_COMPILER_LAUNCHER:STRING={custom_launcher}\n',
    )
    custom_launcher_on_managed = seed(
        'custom-launcher-3',
        f'CMAKE_C_COMPILER:FILEPATH={cc_managed}\nCMAKE_C_COMPILER_LAUNCHER:STRING={custom_launcher}\n',
    )

    kache_env = {'PATH': os.environ['PATH'], 'CC': str(cc_managed), 'CMAKE_C_COMPILER_LAUNCHER': str(launcher_managed)}
    assert gate.purge_stale_cmake_caches(target, kache_env) == []
    for bld in (clang_bld, cross_bld, custom_launcher_on_managed):
        assert (bld / 'CMakeCache.txt').is_file()
        assert (bld / 'CMakeFiles' / 'stamp').read_text() == 'keep'

    # In plain mode, custom project compilers/launchers still remain untouched (while managed cc is purged).
    assert gate.purge_stale_cmake_caches(target, {'PATH': os.environ['PATH']}) == [str(custom_launcher_on_managed)]
    for bld in (clang_bld, cross_bld):
        assert (bld / 'CMakeCache.txt').is_file()
        assert (bld / 'CMakeFiles' / 'stamp').read_text() == 'keep'


def test_purge_stale_cmake_caches_handles_plain_to_managed_transition(tmp_path):
    """Plain-to-managed transitions purge caches whose plain compiler matches the active shim's real compiler."""
    import shlex

    sys_cc = shutil.which('cc')
    assert sys_cc
    sys_cc_real = os.path.realpath(sys_cc)
    head = tmp_path / 'head'
    launcher_managed = head / 'compiler-cache-wrappers' / 'compiler-cache.sh'
    cc_managed = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    cxx_managed = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'c++'
    custom_clang = tmp_path / 'toolchains' / 'llvm' / 'bin' / 'clang'
    custom_ccache = tmp_path / 'tools' / 'ccache'
    for path in (launcher_managed, custom_clang, custom_ccache):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\n')
        path.chmod(0o755)
    cc_managed.parent.mkdir(parents=True, exist_ok=True)
    cc_managed.write_text(f'#!/bin/sh\nexec {shlex.quote(str(launcher_managed))} {shlex.quote(sys_cc_real)} "$@"\n')
    cc_managed.chmod(0o755)
    cxx_managed.write_text(f'#!/bin/sh\nexec {shlex.quote(str(launcher_managed))} {shlex.quote(sys_cc_real)} "$@"\n')
    cxx_managed.chmod(0o755)

    target = head / 'target-cpu-gate-kache'
    def seed(crate, text):
        bld = target / 'debug' / 'build' / crate / 'out' / 'build'
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('x')
        (bld / 'CMakeCache.txt').write_text(text)
        return bld

    plain_symlink_cc = seed('plain-symlink-cc', f'CMAKE_C_COMPILER:FILEPATH={sys_cc}\n')
    plain_real_cc = seed('plain-real-cc', f'CMAKE_C_COMPILER:FILEPATH={sys_cc_real}\n')
    managed_missing_launcher = seed('managed-no-launcher', f'CMAKE_C_COMPILER:FILEPATH={cc_managed}\n')
    managed_c_only_ok = seed(
        'managed-c-only-ok',
        f'CMAKE_C_COMPILER:FILEPATH={cc_managed}\nCMAKE_C_COMPILER_LAUNCHER:STRING={launcher_managed}\n',
    )
    custom_clang_ccache = seed(
        'custom-clang-ccache',
        f'CMAKE_C_COMPILER:FILEPATH={custom_clang}\nCMAKE_C_COMPILER_LAUNCHER:STRING={custom_ccache}\n',
    )

    kache_env = {
        'PATH': os.environ['PATH'],
        'CC': str(cc_managed),
        'CXX': str(cxx_managed),
        'CMAKE_C_COMPILER_LAUNCHER': str(launcher_managed),
        'CMAKE_CXX_COMPILER_LAUNCHER': str(launcher_managed),
    }
    purged = gate.purge_stale_cmake_caches(target, kache_env)
    assert set(purged) == {str(plain_symlink_cc), str(plain_real_cc), str(managed_missing_launcher)}
    for stale in (plain_symlink_cc, plain_real_cc, managed_missing_launcher):
        assert not (stale / 'CMakeCache.txt').exists() and not (stale / 'CMakeFiles').exists()
    # Steady-state C-only managed cache (even with CXX launcher in env) and custom clang+ccache are preserved.
    for kept in (managed_c_only_ok, custom_clang_ccache):
        assert (kept / 'CMakeCache.txt').is_file() and (kept / 'CMakeFiles').is_dir()


def test_purge_stale_cmake_caches_preserves_c_only_cache_with_uninitialized_cxx_compiler(tmp_path):
    """Real turbojpeg-sys #738 shape: cmake-rs writes CMAKE_CXX_COMPILER:UNINITIALIZED on C-only projects."""
    head = tmp_path / 'head'
    launcher = head / 'compiler-cache-wrappers' / 'compiler-cache.sh'
    cc_cur = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    cxx_cur = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'c++'
    cc_old = head / 'compiler-cache-runs' / 'oldrun123456' / 'compiler-cache' / 'bin' / '0000' / 'cc'
    for path in (launcher, cc_cur, cxx_cur, cc_old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\n')
        path.chmod(0o755)

    target = head / 'target-cpu-gate-kache'

    def seed(crate, text):
        bld = target / 'debug' / 'build' / crate / 'out' / 'build'
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('x')
        (bld / 'CMakeCache.txt').write_text(text)
        return bld

    # Exact turbojpeg-sys CMakeCache.txt shape from maxq #15823/#15971: C enabled with launcher,
    # CXX unused (UNINITIALIZED only, no CXX launcher or language markers).
    turbojpeg_run1 = seed(
        'turbojpeg-sys-run1',
        f'CMAKE_C_COMPILER:STRING={cc_cur}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
        f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_cur}\n',
    )
    # Run 2 reconfigure shape: C compiler reverted to UNINITIALIZED, C-ADVANCED marker stays.
    turbojpeg_run2_ok = seed(
        'turbojpeg-sys-run2-ok',
        f'CMAKE_C_COMPILER:UNINITIALIZED={cc_cur}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
        f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_cur}\n',
    )
    # Run 2 reconfigure shape where enabled C compiler IS stale -> MUST still purge.
    turbojpeg_run2_stale_cc = seed(
        'turbojpeg-sys-run2-stale-cc',
        f'CMAKE_C_COMPILER:UNINITIALIZED={cc_old}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n',
    )
    # Run 2 reconfigure shape where enabled C language lacks launcher -> MUST still purge.
    turbojpeg_run2_no_launcher = seed(
        'turbojpeg-sys-run2-no-launcher',
        f'CMAKE_C_COMPILER:UNINITIALIZED={cc_cur}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n',
    )
    # Cargo 1.100 nested build-dir layout: debug/build/<crate>/<hash>/out/build/CMakeCache.txt
    nested_ok = target / 'debug' / 'build' / 'turbojpeg-sys' / 'abcd1234' / 'out' / 'build'
    (nested_ok / 'CMakeFiles').mkdir(parents=True)
    (nested_ok / 'CMakeCache.txt').write_text(
        f'CMAKE_C_COMPILER:STRING={cc_cur}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
        f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_cur}\n'
    )
    nested_stale = target / 'debug' / 'build' / 'turbojpeg-sys' / 'deadbeef' / 'out' / 'build'
    (nested_stale / 'CMakeFiles').mkdir(parents=True)
    (nested_stale / 'CMakeCache.txt').write_text(
        f'CMAKE_C_COMPILER:STRING={cc_old}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
    )

    kache_env = {
        'PATH': os.environ['PATH'],
        'CC': str(cc_cur),
        'CXX': str(cxx_cur),
        'CMAKE_C_COMPILER_LAUNCHER': str(launcher),
        'CMAKE_CXX_COMPILER_LAUNCHER': str(launcher),
    }
    purged = gate.purge_stale_cmake_caches(target, kache_env)
    assert set(purged) == {str(turbojpeg_run2_stale_cc), str(turbojpeg_run2_no_launcher), str(nested_stale)}
    for kept in (turbojpeg_run1, turbojpeg_run2_ok, nested_ok):
        assert (kept / 'CMakeCache.txt').is_file() and (kept / 'CMakeFiles').is_dir()
    for stale in (turbojpeg_run2_stale_cc, turbojpeg_run2_no_launcher, nested_stale):
        assert not (stale / 'CMakeCache.txt').exists() and not (stale / 'CMakeFiles').exists()


def test_purge_stale_cmake_caches_ignores_preseeded_unused_language_flags_and_launcher(tmp_path):
    """Preseeded FLAGS/LAUNCHER on an UNINITIALIZED unused language do not count as enabled; real markers do."""
    head = tmp_path / 'head'
    launcher = head / 'compiler-cache-wrappers' / 'compiler-cache.sh'
    custom_launcher = tmp_path / 'tools' / 'ccache'
    cc_cur = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    cxx_cur = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'c++'
    cxx_old = head / 'compiler-cache-wrappers' / 'bin' / '0000111122223333' / 'c++'
    for path in (launcher, custom_launcher, cc_cur, cxx_cur, cxx_old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\n')
        path.chmod(0o755)

    target = head / 'target-cpu-gate-kache'

    def seed(crate, text):
        bld = target / 'debug' / 'build' / crate / 'out' / 'build'
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('x')
        (bld / 'CMakeCache.txt').write_text(text)
        return bld

    c_header = (
        f'CMAKE_C_COMPILER:STRING={cc_cur}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
    )
    # C-only caches where CXX is UNINITIALIZED (stale compiler wrapper) with preseeded FLAGS and/or LAUNCHER:
    # none of these prove CMake enabled CXX, so none may be purged.
    preseeded_all = seed(
        'c-only-preseeded-flags-and-launcher',
        c_header
        + f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_old}\n'
        + 'CMAKE_CXX_FLAGS:STRING=-O2\n'
        + f'CMAKE_CXX_COMPILER_LAUNCHER:STRING={launcher}\n',
    )
    preseeded_flags_only = seed(
        'c-only-preseeded-flags-only',
        c_header
        + f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_old}\n'
        + 'CMAKE_CXX_FLAGS:STRING=-O2\n',
    )
    preseeded_custom_launcher = seed(
        'c-only-preseeded-custom-launcher',
        c_header
        + f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_old}\n'
        + 'CMAKE_CXX_FLAGS:STRING=-O2\n'
        + f'CMAKE_CXX_COMPILER_LAUNCHER:STRING={custom_launcher}\n',
    )

    # Caches where CXX actually WAS enabled (detection marker written by CMake) and compiler changed -> MUST purge.
    enabled_advanced = seed(
        'cxx-enabled-advanced',
        c_header
        + f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_old}\n'
        + 'CMAKE_CXX_COMPILER-ADVANCED:INTERNAL=1\n',
    )
    enabled_ar = seed(
        'cxx-enabled-ar',
        c_header
        + f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_old}\n'
        + 'CMAKE_CXX_COMPILER_AR:FILEPATH=/usr/bin/gcc-ar\n',
    )
    enabled_ranlib = seed(
        'cxx-enabled-ranlib',
        c_header
        + f'CMAKE_CXX_COMPILER:UNINITIALIZED={cxx_old}\n'
        + 'CMAKE_CXX_COMPILER_RANLIB:FILEPATH=/usr/bin/gcc-ranlib\n',
    )

    for bld in (preseeded_all, preseeded_flags_only, preseeded_custom_launcher):
        entries = gate._parse_cmake_cache_entries(bld / 'CMakeCache.txt')
        assert not gate._cmake_language_enabled(entries, 'CXX')
    for bld in (enabled_advanced, enabled_ar, enabled_ranlib):
        entries = gate._parse_cmake_cache_entries(bld / 'CMakeCache.txt')
        assert gate._cmake_language_enabled(entries, 'CXX')

    kache_env = {
        'PATH': os.environ['PATH'],
        'CC': str(cc_cur),
        'CXX': str(cxx_cur),
        'CMAKE_C_COMPILER_LAUNCHER': str(launcher),
        'CMAKE_CXX_COMPILER_LAUNCHER': str(launcher),
    }
    purged = gate.purge_stale_cmake_caches(target, kache_env)
    assert set(purged) == {str(enabled_advanced), str(enabled_ar), str(enabled_ranlib)}
    for kept in (preseeded_all, preseeded_flags_only, preseeded_custom_launcher):
        assert (kept / 'CMakeCache.txt').is_file() and (kept / 'CMakeFiles').is_dir()
    for stale in (enabled_advanced, enabled_ar, enabled_ranlib):
        assert not (stale / 'CMakeCache.txt').exists() and not (stale / 'CMakeFiles').exists()


def test_stable_cargo_linker_keeps_cargo_fresh_across_two_source_checkouts(tmp_path, monkeypatch):
    """Staging .cargo/link-with-lld.sh keeps CARGO_TARGET_*_LINKER stable across dirA -> dirB and invalidates on edits (#738)."""
    import platform as _platform
    if _platform.system() != 'Linux':
        pytest.skip('Linux-only linker config')
    monkeypatch.setattr(gate, 'BUILDS', tmp_path)
    gate.BUILD_FOLDERS.clear()

    def make_checkout(name):
        src = tmp_path / name
        (src / '.cargo').mkdir(parents=True)
        shutil.copy2(ROOT / '.cargo/config.toml', src / '.cargo/config.toml')
        shutil.copy2(ROOT / '.cargo/link-with-lld.sh', src / '.cargo/link-with-lld.sh')
        (src / 'rust/src').mkdir(parents=True)
        (src / 'rust/Cargo.toml').write_text('[package]\nname = "mini_fresh"\nversion = "0.1.0"\nedition = "2021"\n')
        (src / 'rust/src/lib.rs').write_text('pub fn answer() -> i32 { 42 }\n#[test] fn ok() { assert_eq!(answer(), 42); }\n')
        return src

    gen1 = make_checkout('j15823')
    gen2 = make_checkout('j15971')
    head = tmp_path / 'task' / 'head'
    base_env, _ = gate.scrub_compiler_cache_env(os.environ)
    base_env.update(CUTEAFD_BUILD_CACHES='off', CUTEAFD_BUILD_ROOT=str(tmp_path.resolve()))
    triple = gate._rustc_host_triple(base_env)
    assert triple
    linker_var = gate._cargo_target_linker_env_var(triple)
    expected_sha1 = hashlib.sha256((gen1 / '.cargo/link-with-lld.sh').read_bytes()).hexdigest()

    with gate.prepared_rust_target(gen1, head, ARGS, base_env, 'target-cpu-gate') as (env1, target1, _, _):
        assert linker_var in env1
        staged = Path(env1[linker_var])
        assert staged == (head / 'compiler-cache-wrappers' / f'link-with-lld-{expected_sha1}.sh').resolve()
        assert staged.is_file() and os.access(staged, os.X_OK)
        mtime1 = staged.stat().st_mtime_ns
        run1 = subprocess.run(
            ['cargo', 'test', '--no-run', '-v'],
            cwd=gen1 / 'rust', env={**env1, 'CARGO_TARGET_DIR': str(target1)},
            capture_output=True, text=True, check=True,
        )
        assert f'linker={staged}' in run1.stderr

    # Delete gen1 as remote sync GC would between jobs, then build gen2 against the same target dir.
    shutil.rmtree(gen1)
    with gate.prepared_rust_target(gen2, head, ARGS, base_env, 'target-cpu-gate') as (env2, target2, _, _):
        assert target2 == target1
        assert env2[linker_var] == env1[linker_var]
        assert Path(env2[linker_var]).stat().st_mtime_ns == mtime1
        run2 = subprocess.run(
            ['cargo', 'test', '--no-run', '-v'],
            cwd=gen2 / 'rust', env={**env2, 'CARGO_TARGET_DIR': str(target2),
                                    'CARGO_LOG': 'cargo::core::compiler::fingerprint=info'},
            capture_output=True, text=True, check=True,
        )
        assert 'Fresh mini_fresh' in run2.stderr
        assert 'Dirty mini_fresh' not in run2.stderr
        assert 'Compiling mini_fresh' not in run2.stderr

    # Modifying .cargo/link-with-lld.sh must produce a new content-qualified staged path and invalidate Cargo.
    edited = (gen2 / '.cargo/link-with-lld.sh').read_bytes() + b'\n# linker wrapper change\n'
    (gen2 / '.cargo/link-with-lld.sh').write_bytes(edited)
    expected_sha3 = hashlib.sha256(edited).hexdigest()
    assert expected_sha3 != expected_sha1
    with gate.prepared_rust_target(gen2, head, ARGS, base_env, 'target-cpu-gate') as (env3, target3, _, _):
        assert target3 == target1
        staged3 = Path(env3[linker_var])
        assert staged3 != staged
        assert staged3 == (head / 'compiler-cache-wrappers' / f'link-with-lld-{expected_sha3}.sh').resolve()
        assert staged3.is_file() and os.access(staged3, os.X_OK)
        assert staged3.read_bytes() == edited
        run3 = subprocess.run(
            ['cargo', 'test', '--no-run', '-v'],
            cwd=gen2 / 'rust', env={**env3, 'CARGO_TARGET_DIR': str(target3),
                                    'CARGO_LOG': 'cargo::core::compiler::fingerprint=info'},
            capture_output=True, text=True, check=True,
        )
        assert 'Compiling mini_fresh' in run3.stderr
        assert 'Fresh mini_fresh' not in run3.stderr
        assert f'linker={staged3}' in run3.stderr

    # Symlinked wrapper_root is refused fail-soft without writing through the symlink.
    outside = tmp_path / 'outside'
    outside.mkdir(mode=0o700)
    bad_wrappers = tmp_path / 'bad-wrappers'
    bad_wrappers.symlink_to(outside)
    fallback = gate.stable_cargo_linker_env(gen2, bad_wrappers, base_env)
    assert linker_var not in fallback
    assert list(outside.iterdir()) == []


def test_purge_stale_cmake_caches_skips_symlinks_at_every_level(tmp_path):
    """Symlinks at any segment under target are skipped so purge_stale_cmake_caches never touches external paths."""
    head = tmp_path / 'head'
    stale_cc = head / 'compiler-cache-runs' / 'oldrun000000' / 'compiler-cache' / 'bin' / '0000' / 'cc'
    cur_cc = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    cur_cc.parent.mkdir(parents=True)
    cur_cc.write_text('#!/bin/sh\n')
    cur_cc.chmod(0o755)
    stale_text = f'CMAKE_C_COMPILER:FILEPATH={stale_cc}\n'
    env = {'PATH': os.environ['PATH'], 'CC': str(cur_cc)}

    outside = tmp_path / 'outside'
    def make_external_cache(rel):
        bld = outside / rel
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('external')
        (bld / 'CMakeCache.txt').write_text(stale_text)
        return bld

    ext_profile = make_external_cache('profile/build/crate-p/out/build')
    ext_build = make_external_cache('build-dir/crate-b/out/build')
    ext_crate = make_external_cache('crate-dir/out/build')
    ext_out = make_external_cache('out-dir/build')
    ext_out_sub = make_external_cache('out-sub')
    ext_cache_holder = make_external_cache('cache-file')
    ext_cmf_holder = make_external_cache('cmf-only')

    target = head / 'target-cpu-gate-kache'
    (target / 'debug' / 'build').mkdir(parents=True)
    (target / 'release').mkdir(parents=True)

    # Plant symlinks at every single directory/file level inside target.
    (target / 'symlink-profile').symlink_to(outside / 'profile')
    (target / 'release' / 'build').symlink_to(outside / 'build-dir')
    (target / 'debug' / 'build' / 'crate-link').symlink_to(outside / 'crate-dir')

    (target / 'debug' / 'build' / 'crate-out-link').mkdir()
    (target / 'debug' / 'build' / 'crate-out-link' / 'out').symlink_to(outside / 'out-dir')

    (target / 'debug' / 'build' / 'crate-sub-link' / 'out').mkdir(parents=True)
    (target / 'debug' / 'build' / 'crate-sub-link' / 'out' / 'build').symlink_to(ext_out_sub)

    cache_link_bld = target / 'debug' / 'build' / 'crate-cache-link' / 'out' / 'build'
    cache_link_bld.mkdir(parents=True)
    (cache_link_bld / 'CMakeCache.txt').symlink_to(ext_cache_holder / 'CMakeCache.txt')

    cmf_link_bld = target / 'debug' / 'build' / 'crate-cmf-link' / 'out' / 'build'
    cmf_link_bld.mkdir(parents=True)
    (cmf_link_bld / 'CMakeCache.txt').write_text(stale_text)
    (cmf_link_bld / 'CMakeFiles').symlink_to(ext_cmf_holder / 'CMakeFiles')

    purged = gate.purge_stale_cmake_caches(target, env)
    # Only the genuine non-symlinked CMakeCache.txt inside target may be purged; its symlinked CMakeFiles is untouched.
    assert purged == [str(cmf_link_bld)]
    assert not (cmf_link_bld / 'CMakeCache.txt').exists()
    assert (cmf_link_bld / 'CMakeFiles').is_symlink()

    # Every external file outside target remains completely intact.
    for ext in (ext_profile, ext_build, ext_crate, ext_out, ext_out_sub, ext_cache_holder, ext_cmf_holder):
        assert (ext / 'CMakeCache.txt').is_file()
        assert (ext / 'CMakeFiles' / 'stamp').read_text() == 'external'

    # A symlinked target directory itself is refused without touching its destination.
    target_link = head / 'target-symlink'
    target_link.symlink_to(outside)
    assert gate.purge_stale_cmake_caches(target_link, env) == []
    assert (ext_profile / 'CMakeCache.txt').is_file()


def test_purge_stale_cmake_caches_scans_nested_out_even_when_direct_out_exists(tmp_path):
    """Nested <crate>/<hash>/out CMake caches are still detected and purged when <crate>/out/ also exists."""
    head = tmp_path / 'head'
    launcher = head / 'compiler-cache-wrappers' / 'compiler-cache.sh'
    cc_cur = head / 'compiler-cache-wrappers' / 'bin' / 'aaaa1111bbbb2222' / 'cc'
    cc_old = head / 'compiler-cache-runs' / 'oldrun123456' / 'compiler-cache' / 'bin' / '0000' / 'cc'
    for path in (launcher, cc_cur, cc_old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('#!/bin/sh\n')
        path.chmod(0o755)

    fresh_cache = (
        f'CMAKE_C_COMPILER:STRING={cc_cur}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
    )
    stale_cache = (
        f'CMAKE_C_COMPILER:STRING={cc_old}\n'
        f'CMAKE_C_COMPILER_LAUNCHER:STRING={launcher}\n'
        f'CMAKE_C_COMPILER-ADVANCED:INTERNAL=1\n'
    )

    target = head / 'target-cpu-gate-kache'

    def seed_dir(bld, text):
        (bld / 'CMakeFiles').mkdir(parents=True)
        (bld / 'CMakeFiles' / 'stamp').write_text('x')
        (bld / 'CMakeCache.txt').write_text(text)
        return bld

    # Case 1: Crate dir has BOTH a fresh direct out/build/ AND a stale nested <hash>/out/build/
    # plus a fresh nested <hash2>/out/build/.
    crate_both = target / 'debug' / 'build' / 'turbojpeg-sys'
    direct_fresh = seed_dir(crate_both / 'out' / 'build', fresh_cache)
    nested_stale = seed_dir(crate_both / 'deadbeef' / 'out' / 'build', stale_cache)
    nested_fresh = seed_dir(crate_both / 'abcd1234' / 'out' / 'build', fresh_cache)

    # Case 2: Crate dir has an empty direct out/ directory alongside a stale nested <hash>/out/CMakeCache.txt.
    crate_empty_direct = target / 'debug' / 'build' / 'mixed-crate'
    (crate_empty_direct / 'out').mkdir(parents=True)
    nested_direct_stale = seed_dir(crate_empty_direct / '11223344' / 'out', stale_cache)

    env = {
        'PATH': os.environ['PATH'],
        'CC': str(cc_cur),
        'CMAKE_C_COMPILER_LAUNCHER': str(launcher),
    }
    purged = gate.purge_stale_cmake_caches(target, env)
    assert set(purged) == {str(nested_stale), str(nested_direct_stale)}
    for stale in (nested_stale, nested_direct_stale):
        assert not (stale / 'CMakeCache.txt').exists()
        assert not (stale / 'CMakeFiles').exists()
    for kept in (direct_fresh, nested_fresh):
        assert (kept / 'CMakeCache.txt').is_file()
        assert (kept / 'CMakeFiles').is_dir()


@pytest.mark.parametrize('status', [0, 17])
def test_build_leg_only_owner_notifies(tmp_path, status):
    helper = ROOT / 'scripts/lib/build-supervision.sh'
    completion = tmp_path / 'completion'
    # Reinstall the inherited trap to model the fork-before-exec window
    # deterministically, without relying on signal delivery timing.
    script = r"""
        source "$1"
        exec 8>"$2"
        result=$3
        work() {
            local inherited
            inherited=$(trap -p EXIT)
            (eval "$inherited"; exit 0)
            return "$result"
        }
        build_run_leg fixture work
    """
    process = subprocess.run(['bash', '-c', script, 'test', helper, completion, str(status)], timeout=30)
    assert process.returncode == status
    assert completion.read_text() == f'fixture {status}\n'


def test_build_leg_notification_records_termination(tmp_path):
    helper = ROOT / 'scripts/lib/build-supervision.sh'
    ready = tmp_path / 'ready'
    # Keep the fork-before-exec race, but a sleep that survives TERM must
    # not hold communicate() open. It still inherits the notification fd.
    script = r"""
        source "$1"
        exec 8>"$2"
        ready=$3
        work() { sleep 600 >/dev/null 2>&1 & : >"$ready"; wait; }
        build_run_leg fixture work
    """
    process = subprocess.Popen(['bash', '-c', script, 'test', helper, tmp_path / 'completion', ready],
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        deadline = time.monotonic() + 120
        while not ready.exists():
            assert time.monotonic() < deadline and process.poll() is None
            time.sleep(0.02)
        os.killpg(process.pid, 15)
        _, error = process.communicate(timeout=60)
        assert (tmp_path / 'completion').read_text() == 'fixture 143\n'
        assert 'terminated' in error
    finally:
        # The group can outlive its leader if TERM arrived during fork.
        with contextlib.suppress(ProcessLookupError):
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
        assert LEASE_WAIT_MARKER in _read_until_stderr_marker(process.stderr, LEASE_WAIT_MARKER, 120)
        assert process.poll() is None
    finally:
        process.terminate()
        process.communicate(timeout=60)


def test_stderr_marker_observer_times_out_on_partial_line():
    import selectors

    partial = b'waiting for peerswarm '
    command = [sys.executable, '-c',
               f'import os,select,sys; os.write(2, {partial!r}); select.select([sys.stdin], [], [])']
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        # Confirm the incomplete line is in the kernel pipe before starting
        # the short observation deadline. The child will not close it yet.
        with selectors.DefaultSelector() as selector:
            selector.register(process.stderr, selectors.EVENT_READ)
            assert selector.select(120)
        assert _read_until_stderr_marker(process.stderr, LEASE_WAIT_MARKER, 0.1) == partial
        assert process.poll() is None
    finally:
        process.terminate()
        process.communicate(timeout=60)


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


@pytest.mark.parametrize('cpus,mem_gib,cap', [(64, 183, 21), (24, 94, 4), (24, 18, 3), (2, 4, 1)])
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
    assert gate.host_test_capacity() == 4
    assert gate.default_test_jobs() == 8  # min(24 // 2, 2 * 4)
    # On <= 24-vCPU maxq, per-suite cap stays <= 4 even if --jobs 20 or --jobs 16 is passed (#581, #738).
    assert gate.suite_jobs(20, False, gate.host_test_capacity()) == (4, 4, 0, False)
    assert gate.suite_jobs(16, True, gate.host_test_capacity()) == (4, 4, 0, False)
    assert gate.suite_jobs(gate.default_test_jobs(), True, gate.host_test_capacity(), run_mcq=True, run_scripts=True) == (4, 3, 1, True)
    # 64-vCPU raptor keeps full throughput.
    assert gate.suite_jobs(16, True, 21) == (8, 8, 0, False)
    assert gate.suite_jobs(5, True, 21) == (2, 3, 0, False)
    monkeypatch.setenv('CUTEAFD_TEST_JOBS', '6')
    assert gate.default_test_jobs() == 6


def test_host_build_jobs_cap_and_maxq_build_capacity(monkeypatch):
    """Phase A CARGO_BUILD_JOBS is host-CPU-capped and peerswarm.toml limits maxq-build to 2 slots (#738)."""
    import tomllib

    for cpus, expected_build_cap in ((64, 16), (48, 12), (24, 8), (12, 4), (2, 1)):
        monkeypatch.setattr(gate.os, 'cpu_count', lambda c=cpus: c)
        assert gate.host_build_jobs_cap() == expected_build_cap

    # On 24-vCPU maxq, omitted cargo_jobs/cargo_build_jobs never falls back to hardcoded 16.
    monkeypatch.setattr(gate.os, 'cpu_count', lambda: 24)
    pages = {'SC_PAGE_SIZE': 4096, 'SC_PHYS_PAGES': 94 * (1 << 30) // 4096}
    monkeypatch.setattr(gate.os, 'sysconf', lambda name: pages[name])
    monkeypatch.delenv('CUTEAFD_TEST_THREAD_CAP', raising=False)
    bare = SimpleNamespace()
    assert gate._resolve_cargo_build_jobs(bare) == 8
    assert gate._resolve_cargo_test_threads(bare) == 4
    assert gate._resolve_cargo_build_jobs(SimpleNamespace(cargo_build_jobs=16)) == 8
    assert gate._resolve_cargo_build_jobs(SimpleNamespace(cargo_build_jobs=4)) == 4

    # On 64-vCPU raptor, Phase A keeps 16 cargo build jobs.
    monkeypatch.setattr(gate.os, 'cpu_count', lambda: 64)
    pages_raptor = {'SC_PAGE_SIZE': 4096, 'SC_PHYS_PAGES': 183 * (1 << 30) // 4096}
    monkeypatch.setattr(gate.os, 'sysconf', lambda name: pages_raptor[name])
    assert gate._resolve_cargo_build_jobs(bare) == 16
    assert gate._resolve_cargo_test_threads(bare) == 21

    # peerswarm.toml keeps maxq-build capacity at 2 (with <= 8 default_build_jobs).
    ps_cfg = tomllib.loads((ROOT / 'peerswarm.toml').read_text(encoding='utf-8'))
    maxq_build = ps_cfg['resources']['definitions']['maxq-build']
    assert maxq_build['capacity'] == 2
    assert maxq_build['default_build_jobs'] <= 8


def test_suite_jobs_accounts_for_mcq_within_total_budget_and_serializes_when_tight(tmp_path, monkeypatch):
    # Rust + scripts + MCQ (default full cpu-gate): cargo + pytest + mcq <= jobs when overlapping,
    # scaling MCQ workers proportionally within cap and MCQ_MAX_WORKERS, and serializing scripts + MCQ
    # whenever no spare Python worker exists (jobs <= 2).
    assert gate.suite_jobs(32, True, 21, run_mcq=True, run_scripts=True) == (16, 11, 5, True)
    assert gate.suite_jobs(16, True, 21, run_mcq=True, run_scripts=True) == (8, 5, 3, True)
    assert gate.suite_jobs(16, True, 8, run_mcq=True, run_scripts=True) == (8, 5, 3, True)
    assert gate.suite_jobs(12, True, 8, run_mcq=True, run_scripts=True) == (6, 4, 2, True)
    assert gate.suite_jobs(20, True, 8, run_mcq=True, run_scripts=True) == (8, 8, 4, True)
    assert gate.suite_jobs(5, True, 21, run_mcq=True, run_scripts=True) == (2, 2, 1, True)
    assert gate.suite_jobs(3, True, 21, run_mcq=True, run_scripts=True) == (1, 1, 1, True)
    assert gate.suite_jobs(2, True, 21, run_mcq=True, run_scripts=True) == (1, 1, 1, False)
    assert gate.suite_jobs(1, True, 21, run_mcq=True, run_scripts=True) == (1, 1, 1, False)

    # Scripts + MCQ only (no Rust): overlap when jobs >= 2; serialize at jobs == 1.
    assert gate.suite_jobs(16, False, 21, run_mcq=True, run_scripts=True) == (16, 11, 5, True)
    assert gate.suite_jobs(16, False, 8, run_mcq=True, run_scripts=True) == (8, 8, 5, True)
    assert gate.suite_jobs(8, False, 21, run_mcq=True, run_scripts=True) == (8, 5, 3, True)
    assert gate.suite_jobs(2, False, 21, run_mcq=True, run_scripts=True) == (2, 1, 1, True)
    assert gate.suite_jobs(1, False, 21, run_mcq=True, run_scripts=True) == (1, 1, 1, False)

    # Rust + MCQ only (no scripts): overlap when jobs >= 2; serialize at jobs == 1.
    assert gate.suite_jobs(16, True, 21, run_mcq=True, run_scripts=False) == (11, 1, 5, True)
    assert gate.suite_jobs(2, True, 21, run_mcq=True, run_scripts=False) == (1, 1, 1, True)
    assert gate.suite_jobs(1, True, 21, run_mcq=True, run_scripts=False) == (1, 1, 1, False)

    # MCQ alone: scales up to MCQ_MAX_WORKERS within --jobs and cap.
    assert gate.suite_jobs(16, False, 21, run_mcq=True, run_scripts=False) == (16, 16, gate.MCQ_MAX_WORKERS, False)
    assert gate.suite_jobs(6, False, 21, run_mcq=True, run_scripts=False) == (6, 6, 6, False)
    assert gate.suite_jobs(16, False, 4, run_mcq=True, run_scripts=False) == (4, 4, 4, False)

    # Invariant across all budgets/caps/combinations: active concurrent CPUs never exceed --jobs or cap.
    for cap in (1, 4, 8, 21):
        for jobs in (1, 2, 3, 4, 5, 8, 12, 16, 20, 32):
            for has_rust in (False, True):
                for has_scripts in (False, True):
                    for has_mcq in (False, True):
                        if not (has_rust or has_scripts or has_mcq):
                            continue
                        concurrent = has_rust and (has_scripts or has_mcq)
                        cargo_j, pytest_j, mcq_j, mcq_conc = gate.suite_jobs(
                            jobs, concurrent, cap, run_mcq=has_mcq, run_scripts=has_scripts,
                        )
                        if has_rust:
                            assert 1 <= cargo_j <= cap
                        if has_scripts:
                            assert 1 <= pytest_j <= cap
                        if has_mcq:
                            assert 1 <= mcq_j <= min(cap, gate.MCQ_MAX_WORKERS)
                        else:
                            assert mcq_j == 0 and not mcq_conc
                        if jobs <= 1:
                            peak = max(
                                [cargo_j] * has_rust + [pytest_j] * has_scripts + [mcq_j] * has_mcq
                            )
                        elif has_scripts and has_mcq and not mcq_conc:
                            peak = (cargo_j if has_rust else 0) + max(pytest_j, mcq_j)
                        else:
                            peak = (
                                (cargo_j if has_rust else 0)
                                + (pytest_j if has_scripts else 0)
                                + (mcq_j if has_mcq else 0)
                            )
                        assert peak <= jobs, (
                            f'oversubscribed: jobs={jobs} cap={cap} rust={has_rust} '
                            f'scripts={has_scripts} mcq={has_mcq} -> {(cargo_j, pytest_j, mcq_j, mcq_conc)}'
                        )

    # Phase B execution check: jobs=2 with cargo+scripts+mcq runs scripts and mcq sequentially;
    # jobs=2 with scripts+mcq only overlaps scripts and mcq concurrently.
    import threading
    monkeypatch.setattr(gate, '_finalize_side', lambda *a, **k: dict(suites=a[4]))

    events = []
    scripts_done = threading.Event()

    def fake_cargo(*a, **k):
        return {'suite': 'cargo', 'status': 'pass'}

    def fake_scripts_seq(*a, **k):
        events.append('scripts:start')
        time.sleep(0.02)
        events.append('scripts:end')
        scripts_done.set()
        return {'suite': 'scripts', 'status': 'pass'}

    def fake_mcq_seq(*a, **k):
        assert scripts_done.is_set(), 'mcq must not overlap scripts when mcq_concurrent is False'
        events.append('mcq:start')
        return {'suite': 'mcq', 'status': 'pass'}

    monkeypatch.setattr(gate, 'run_cargo_tests', fake_cargo)
    monkeypatch.setattr(gate, 'scripts', fake_scripts_seq)
    monkeypatch.setattr(gate, 'mcq', fake_mcq_seq)
    c_j, p_j, m_j, m_conc = gate.suite_jobs(2, True, 21, run_mcq=True, run_scripts=True)
    assert not m_conc
    side_seq = dict(
        source=ROOT, root=tmp_path, head='a' * 40, run_tmp=tmp_path, owned=False,
        script_env={}, scrubbed_env=[], held=set(), placement=None,
        cargo_prepared={}, benches_prepared=None,
        args=SimpleNamespace(
            **vars(ARGS), cargo=True, benches=False, scripts=True, mcq=True,
            jobs=2, mcq_jobs=m_j, mcq_concurrent=m_conc,
        ),
    )
    res_seq = gate._run_side_phase_b(side_seq, lease=None)
    assert [s['suite'] for s in res_seq['suites']] == ['cargo', 'scripts', 'mcq']
    assert events == ['scripts:start', 'scripts:end', 'mcq:start']

    # Now with spare budget (scripts+mcq, jobs=2 -> mcq_concurrent=True): both overlap at a barrier.
    barrier = threading.Barrier(2, timeout=5)
    monkeypatch.setattr(
        gate, 'scripts', lambda *a, **k: (barrier.wait(), {'suite': 'scripts', 'status': 'pass'})[1]
    )
    monkeypatch.setattr(
        gate, 'mcq', lambda *a, **k: (barrier.wait(), {'suite': 'mcq', 'status': 'pass'})[1]
    )
    _, p_j2, m_j2, m_conc2 = gate.suite_jobs(2, False, 21, run_mcq=True, run_scripts=True)
    assert m_conc2
    side_conc = dict(
        side_seq,
        args=SimpleNamespace(
            **{**vars(ARGS), 'pytest_jobs': p_j2}, cargo=False, benches=False, scripts=True, mcq=True,
            jobs=2, mcq_jobs=m_j2, mcq_concurrent=m_conc2,
        ),
    )
    res_conc = gate._run_side_phase_b(side_conc, lease=None)
    assert [s['suite'] for s in res_conc['suites']] == ['scripts', 'mcq']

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


def test_relaxed_summary_explains_unmatched_grouped_inputs():
    placement = {kind: {'key': 'k' * 64, 'how': 'unmatched', 'path': None}
                 for kind in gate.PLACEMENT_VARIABLES}
    record = {'task': 't', 'verdict': 'failed', 'head': 'a' * 40, 'dirty': False, 'suites': [
        {'suite': 'cargo', 'status': 'failed', 'failed': 1, 'placement_inputs': placement}]}
    text = gate.render(record)
    for path in gate.NO_MATCHING_INPUTS.values():
        assert f'This relaxed run used {path}' in text
    assert 'are expected until a matching pair is staged' in text
    assert '--stage-placement-only' in text and '--placement-release' in text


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


def test_gate_lease_nested_refusal_reports_exit_77_receipt(tmp_path, monkeypatch, rust_toolchain_resolved):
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
        **minimal_env(),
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
        timeout=120,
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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


@pytest.mark.parametrize('mode', ['cargo', 'cargo_all', 'benches', 'cargo_ok_bench_fail', 'base'])
def test_compile_failure_never_acquires_cpu_gate_lease(tmp_path, monkeypatch, mode):
    """Failed Phase A compiles never acquire cpu-gate/base and explicitly report skipped suites in the receipt."""
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('compile failure acquired cpu-gate lease'))
    monkeypatch.setattr(gate, 'scripts', lambda *a, **k: pytest.fail('compile failure ran scripts suite'))
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: {})
    checked_cmds = []

    def fake_checked(cmd, **k):
        checked_cmds.append(cmd)
        if 'for-each-ref' in cmd:
            return 'refs/remotes/origin/dev'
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    checked_cmds = []

    def fake_checked(cmd, **k):
        checked_cmds.append(cmd)
        if 'for-each-ref' in cmd:
            return 'refs/remotes/origin/dev'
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
        if 'for-each-ref' in cmd:
            return 'refs/remotes/origin/dev'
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
        if 'for-each-ref' in cmd:
            return 'refs/remotes/origin/dev'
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

    monkeypatch.setattr(gate, 'checked', lambda cmd, **kw: 'refs/remotes/origin/dev' if 'for-each-ref' in cmd
                        else 'a' * 40 if 'rev-parse' in cmd else '')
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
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
    monkeypatch.setattr(gate, 'compiler_cache_env', lambda source, root, env, **k: dict(env))
    monkeypatch.setattr(gate, 'compiler_cache_receipt', lambda *a: {'mode': 'plain', 'hits': None, 'misses': None})
    monkeypatch.setattr(gate, 'nextest_for', lambda env: None)
    monkeypatch.setattr(gate, 'python_for', lambda source: Path('/gate-venv/bin/python'))
    monkeypatch.setattr(gate, 'prepare', lambda *a, **k: None)
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: pytest.fail('inventory ran after slow prebuild failure'))
    checked_cmds = []

    def fake_checked(cmd, **k):
        checked_cmds.append(cmd)
        if 'for-each-ref' in cmd:
            return 'refs/remotes/origin/dev'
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




@pytest.mark.parametrize('flags, expected', [
    ({}, (True, True, True, False)),
    ({'scripts': 'scripts/tests'}, (False, True, True, False)),
    ({'scripts': 'python/tests'}, (False, True, False, False)),
    ({'scripts': 'scripts/tests/test_cpu_gate.py'}, (False, True, False, False)),
    ({'scripts': 'scripts/tests/test_cpu_gate.py::test_cargo_passes_only_with_parsed_tests_and_no_failures'},
     (False, True, False, False)),
    ({'cargo': 'foo'}, (True, False, False, False)),
    ({'mcq': True}, (False, False, True, False)),
    ({'benches': True}, (False, False, False, True)),
    ({'scripts': 'scripts/tests/test_cpu_gate.py', 'mcq': True}, (False, True, True, False)),
])
def test_mcq_selection_preserves_focused_script_and_cargo_gates(flags, expected):
    args = SimpleNamespace(**({**dict(cargo=None, scripts=None, mcq=False, benches=False), **flags}))
    gate.configure_suites(args)
    assert (args.cargo, args.scripts, args.mcq, args.benches) == expected
    if expected[2]:
        assert 'cpu-gate' in gate.required_peerswarm_locks(args)


def test_mcq_image_accepts_only_matching_immutable_local_image(monkeypatch):
    toolchain, base, image = ('1' * 16, 'nvcr.io/nvidia/pytorch:26.05-py3@sha256:' + '2' * 64,
                              'sha256:' + '3' * 64)
    monkeypatch.setattr(gate.platform, 'machine', lambda: 'x86_64')
    def probe(argv, **kw):
        assert kw['timeout'] == 30
        return base if argv[-1] == 'amd64' else toolchain

    monkeypatch.setattr(gate, 'checked', probe)
    calls = []

    def inspect(cmd, **kw):
        calls.append(cmd)
        assert kw['stdin'] == subprocess.DEVNULL
        assert cmd[:4] == ['docker', 'image', 'inspect', '--format']
        # First candidate's stale label must not be accepted.
        tag = '0' * 16 if len(calls) == 1 else toolchain
        return SimpleNamespace(returncode=0, stdout=f'{image} amd64 {tag} {base}')

    monkeypatch.setattr(gate.subprocess, 'run', inspect)
    assert gate.mcq_image(ROOT, ['docker'], {}) == (image, toolchain)
    assert len(calls) == 2
    assert all('pull' not in cmd for cmd in calls)


@pytest.mark.parametrize('code, output, expected', [
    (0, '12 passed, 5 skipped in 2.00s\n', 'pass'),
    (1, '11 passed, 1 failed, 5 skipped in 2.00s\n', 'failed'),
    (2, '1 error in 2.00s\n', 'failed'),
    (0, '5 skipped in 2.00s\n', 'failed'),
    (0, 'no summary\n', 'failed'),
    (124, '', 'failed'),
])
def test_mcq_reports_independent_suite_and_cleans_own_container(tmp_path, monkeypatch, code, output, expected):
    sources = tmp_path / 'source'
    tests = sources / 'quantization/tests'
    tests.mkdir(parents=True)
    # No hard-coded allowlist: every test_*.py under quantization/tests is selected
    # (both test_mcq_*.py and other quantization test modules), while helpers/conftest are skipped.
    for name in ('test_mcq_first.py', 'test_mcq_new.py', 'test_other.py', 'conftest.py', 'mcq_helper.py'):
        (tests / name).write_text('# runner fixture\n')
    image, toolchain = 'sha256:' + '1' * 64, '2' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    monkeypatch.setattr(gate, 'pytest_ids', lambda *a, **kw: ([], {}, True))
    root = tmp_path / 'gate'
    root.mkdir()
    runner = []

    def run(cmd, log, env, cwd, timeout, **kw):
        runner.append(cmd)
        assert kw['stdin'] == subprocess.DEVNULL
        assert '--gpus' not in cmd and '--device' not in cmd
        assert cmd[cmd.index('--runtime') + 1] == 'runc'
        assert cmd[cmd.index('--cpus') + 1] == str(getattr(ARGS, 'mcq_jobs', 1))
        assert cmd[cmd.index('--network') + 1] == 'none'
        assert cmd[cmd.index('--pull') + 1] == 'never'
        assert cmd[cmd.index('--pids-limit') + 1] == '8192'  # #1250
        expected_mem = gate.container_memory_default()
        assert cmd[cmd.index('--memory') + 1] == expected_mem  # #1259
        assert cmd[cmd.index('--memory-swap') + 1] == expected_mem  # #1259
        assert cmd.count('--memory') == 1 and cmd.count('--memory-swap') == 1
        assert '--read-only' in cmd and '--privileged' not in cmd
        assert 'CUDA_VISIBLE_DEVICES=' in cmd
        assert 'NVIDIA_VISIBLE_DEVICES=void' in cmd
        assert 'HOME=/gate-home' in cmd
        assert f'MCQ_QWEN4_MOE_OVERLAY={gate.MCQ_VENDOR_OVERLAY}' in cmd
        assert 'HF_MODULES_CACHE=/tmp/hf-modules' in cmd
        assert f'PYTHONPATH={gate._mcq_pythonpath(sources)}' in cmd
        assert str(sources / 'python/reference') in gate._mcq_pythonpath(sources).split(os.pathsep)
        assert image in cmd
        assert cmd[-3:] == [
            'quantization/tests/test_mcq_first.py',
            'quantization/tests/test_mcq_new.py',
            'quantization/tests/test_other.py',
        ]
        assert all('/var/run/docker.sock,dst=' not in part for part in cmd)
        log.write_text(output)
        return code, 2.0

    def cleanup(cmd, **kw):
        assert kw['stdin'] == subprocess.DEVNULL
        assert cmd[-3:] == ['rm', '-f', runner[0][runner[0].index('--name') + 1]]
        return SimpleNamespace(returncode=1, stderr='No such container')

    monkeypatch.setattr(gate, 'run_logged', run)
    monkeypatch.setattr(gate.subprocess, 'run', cleanup)
    result = gate.mcq(sources, root, ARGS, {})
    assert result['suite'] == 'mcq' and result['status'] == expected
    assert result['note'] == gate.MCQ_SCOPE and 'not covered' not in result['note']
    assert result['image_id'] == image and result['toolchain_hash'] == toolchain
    if code == 0 and expected == 'pass':
        assert (result['passed'], result['skipped']) == (12, 5)
        assert '5 skipped (see private log)' in gate.render(dict(
            task='mcq', verdict='pass', head='a' * 40, dirty=False, suites=[result]))


def test_container_memory_default_reads_shared_constant_and_fails_closed(tmp_path, monkeypatch):
    meminfo = tmp_path / 'meminfo'
    cases = [
        ('MemTotal: 192730508 kB\n', '24g'),
        ('MemTotal: 50331648 kB\n', '24g'),
        ('MemTotal: 50331646 kB\n', str(24 * 1024**3 - 1024)),
        ('MemTotal: 16777216 kB\n', str(8 * 1024**3)),
        ('MemTotal: 16777217 kB\n', str(8 * 1024**3 + 512)),
        ('MemTotal: 8192 kB\n', str(6 * 1024**2)),
        ('', '24g'),
        ('MemTotal: 16777216 kB\nMemTotal: 16777216 kB\n', '24g'),
        ('MemTotal: 0 kB\n', '24g'),
    ]
    for text, expected in cases:
        meminfo.write_text(text)
        assert gate.container_memory_default(meminfo=meminfo) == expected
    assert gate.container_memory_default(meminfo=tmp_path / 'missing') == '24g'
    fake_repo = tmp_path / 'repo'
    lib = fake_repo / 'scripts/lib/peerswarm-ephemeral.sh'
    lib.parent.mkdir(parents=True)
    monkeypatch.setattr(gate, 'REPO', fake_repo)
    for bad_text in (
        '',
        'CUTEAFD_CONTAINER_MEMORY_DEFAULT=0g\n',
        'CUTEAFD_CONTAINER_MEMORY_DEFAULT=5m\n',
        'CUTEAFD_CONTAINER_MEMORY_DEFAULT=24g\nCUTEAFD_CONTAINER_MEMORY_DEFAULT=16g\n',
        'CUTEAFD_CONTAINER_MEMORY_DEFAULT=unlimited\n',
    ):
        lib.write_text(bad_text)
        with pytest.raises(ValueError, match='CUTEAFD_CONTAINER_MEMORY_DEFAULT'):
            gate.container_memory_default(meminfo=meminfo)


def test_mcq_single_pass_wires_overlay_env_and_validates_mcq_timeout(tmp_path, monkeypatch):
    """MCQ runs all quantization/tests/test_*.py modules in a single container pass with
    MCQ_QWEN4_MOE_OVERLAY and HF_MODULES_CACHE set, honors positive --mcq-timeout, and rejects <= 0."""
    source = tmp_path / 'source'
    tests = source / 'quantization/tests'
    tests.mkdir(parents=True)
    (tests / 'test_mcq_fork.py').write_text('def test_fork(): pass\n')
    (tests / 'test_mcq_qwen4_moe.py').write_text(
        'OVERLAY = "MCQ_QWEN4_MOE_OVERLAY"\ndef test_qwen(): pass\n'
    )
    (tests / 'test_mcq_mixed_run.py').write_text(
        'from transformers.models import qwen4_moe\ndef test_mixed(): pass\n'
    )
    image, toolchain = 'sha256:' + 'c' * 64, 'd' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    root = tmp_path / 'gate'
    root.mkdir()
    calls = []

    def run(cmd, log, env, cwd, timeout, **kw):
        calls.append((cmd, timeout))
        log.write_text('14 passed, 3 skipped in 3.00s\n')
        return 0, 3.0

    real_run = subprocess.run
    monkeypatch.setattr(gate, 'run_logged', run)
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))
    mcq_args = SimpleNamespace(**vars(ARGS), mcq_timeout=4200)
    result = gate.mcq(source, root, mcq_args, {})
    assert result['status'] == 'pass'
    assert (result['passed'], result['failed'], result['skipped']) == (14, 0, 3)
    assert len(calls) == 1
    cmd, timeout = calls[0]
    assert timeout == 4200
    assert cmd[-3:] == [
        'quantization/tests/test_mcq_fork.py',
        'quantization/tests/test_mcq_mixed_run.py',
        'quantization/tests/test_mcq_qwen4_moe.py',
    ]
    pp = next(part.split('=', 1)[1] for part in cmd if part.startswith('PYTHONPATH='))
    assert gate.MCQ_VENDOR_OVERLAY not in pp.split(os.pathsep)
    assert str(source / 'third_party/transformers/src') in pp.split(os.pathsep)
    assert f'MCQ_QWEN4_MOE_OVERLAY={gate.MCQ_VENDOR_OVERLAY}' in cmd
    assert 'HF_MODULES_CACHE=/tmp/hf-modules' in cmd

    # Zero or negative mcq_timeout must fail explicitly instead of silently falling back to scripts_timeout.
    for bad in (0, -10):
        with pytest.raises(ValueError, match='mcq_timeout must be positive'):
            gate.mcq(source, root, SimpleNamespace(**vars(ARGS), mcq_timeout=bad), {})
        monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 't', '--mcq', '--mcq-timeout', str(bad)])
        with pytest.raises(SystemExit) as refused:
            gate.main()
        assert refused.value.code == 2


def test_mcq_parallel_container_command_and_runner_contract(tmp_path, monkeypatch):
    """When mcq_jobs > 1 with multiple modules, mcq() launches ONE container with --cpus=mcq_jobs
    running _MCQ_PARALLEL_RUNNER, keeping collection serial and failing closed on failures/crashes/unknown summaries."""
    source = tmp_path / 'source'
    tests = source / 'quantization/tests'
    tests.mkdir(parents=True)
    ref_pkg = source / 'python/reference/families/ling3'
    ref_pkg.mkdir(parents=True)
    (ref_pkg / 'sources.py').write_text('PROBE = "ok"\n')
    (tests / 'test_mcq_alpha.py').write_text(
        'import pytest\n'
        'from families.ling3 import sources\n'
        'def test_ok_a(): assert sources.PROBE == "ok"\n'
        'def test_skip_a(): pytest.skip("optional")\n'
    )
    (tests / 'test_mcq_beta.py').write_text(
        'def test_ok_b1(): assert True\n'
        'def test_ok_b2(): assert True\n'
    )
    (tests / 'test_mcq_dev_only.py').write_text(
        'import pytest\n'
        '@pytest.mark.dev\n'
        'def test_only_dev(): assert True\n'
    )
    (tests / 'test_mcq_distortion.py').write_text(
        'import pytest\n'
        'def test_s1(): assert True\n'
        'def test_s2(): assert True\n'
        'def test_s3(): assert True\n'
        'def test_s4(): assert True\n'
        '@pytest.mark.dev\n'
        'def test_s_dev(): assert True\n'
    )
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)

    image, toolchain = 'sha256:' + 'e' * 64, 'f' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    root = tmp_path / 'gate'
    root.mkdir()
    seen_cmds = []

    def run_intercept(cmd, log_path, env, cwd, timeout, **kw):
        seen_cmds.append(cmd)
        assert cmd[cmd.index('--cpus') + 1] == '4'
        assert '--read-only' in cmd and '--network' in cmd and cmd[cmd.index('--network') + 1] == 'none'
        assert '--tmpfs' in cmd and cmd[cmd.index('--tmpfs') + 1].startswith('/tmp:rw,nosuid,nodev,exec,mode=1777,size=')
        py_path_arg = next(part for part in cmd if part.startswith('PYTHONPATH='))
        assert str(source / 'python/reference') in py_path_arg.split('=', 1)[1].split(os.pathsep)
        py_idx = cmd.index(image) + 1
        assert cmd[py_idx] == '-c'
        assert cmd[py_idx + 1] == gate._MCQ_PARALLEL_RUNNER
        assert cmd[py_idx + 2] == '4'
        # Execute the real parallel runner locally in a temp basetemp with the container PYTHONPATH!
        local_base = str(tmp_path / 'local-basetemp')
        local_args = [sys.executable, '-c', gate._MCQ_PARALLEL_RUNNER, '4', local_base, *cmd[py_idx + 4:]]
        local_env = {**os.environ, 'PYTHONPATH': py_path_arg.split('=', 1)[1]}
        proc = subprocess.run(local_args, cwd=source, env=local_env, capture_output=True, text=True, timeout=60)
        log_path.write_text(proc.stdout + proc.stderr)
        return proc.returncode, 1.0

    real_run = subprocess.run
    monkeypatch.setattr(gate, 'run_logged', run_intercept)
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))

    par_args = SimpleNamespace(**vars(ARGS), mcq_jobs=4)
    res = gate.mcq(source, root, par_args, {})
    assert len(seen_cmds) == 1
    assert res['status'] == 'pass'
    assert (res['passed'], res['failed'], res['skipped']) == (7, 0, 1)
    log_text = Path(res['log']).read_text()
    # Deterministic sorted module + shard output order in the combined private log.
    pos_a = log_text.index('--- quantization/tests/test_mcq_alpha.py ')
    pos_b = log_text.index('--- quantization/tests/test_mcq_beta.py ')
    pos_d = log_text.index('--- quantization/tests/test_mcq_dev_only.py ')
    pos_s1 = log_text.index('--- quantization/tests/test_mcq_distortion.py#shard1/4 ')
    pos_s4 = log_text.index('--- quantization/tests/test_mcq_distortion.py#shard4/4 ')
    assert pos_a < pos_b < pos_d < pos_s1 < pos_s4
    assert '2 deselected' in log_text.splitlines()[-1]

    # Failure case: failing test ID propagates and recollects cleanly via serial --collect-only.
    (tests / 'test_mcq_gamma.py').write_text('def test_boom(): assert False\n')
    subprocess.run(['git', '-C', str(source), 'add', 'quantization/tests/test_mcq_gamma.py'], check=True)
    collect_cmds = []

    def run_fail_and_collect(cmd, log_path, env, cwd, timeout, **kw):
        py_path_arg = next(part for part in cmd if part.startswith('PYTHONPATH='))
        local_env = {**os.environ, 'PYTHONPATH': py_path_arg.split('=', 1)[1]}
        py_idx = cmd.index(image) + 1
        if '--collect-only' in cmd:
            collect_cmds.append(cmd)
            assert '-c' not in cmd[py_idx:]
            local = [sys.executable, '-m', 'pytest', '--collect-only', '-q', '-p', 'no:cacheprovider',
                     '-p', 'no:randomly', '-o', 'addopts=', '--basetemp', str(tmp_path / 'local-collect'),
                     '-m', 'not dev', cmd[-1]]
            proc = subprocess.run(local, cwd=source, env=local_env, capture_output=True, text=True, timeout=60)
            log_path.write_text(proc.stdout + proc.stderr)
            return proc.returncode, 0.5
        local_args = [sys.executable, '-c', gate._MCQ_PARALLEL_RUNNER, '4', str(tmp_path / 'local-basetemp-fail'),
                      *cmd[py_idx + 4:]]
        proc = subprocess.run(local_args, cwd=source, env=local_env, capture_output=True, text=True, timeout=60)
        log_path.write_text(proc.stdout + proc.stderr)
        return proc.returncode, 1.0

    monkeypatch.setattr(gate, 'run_logged', run_fail_and_collect)
    fail_res = gate.mcq(source, root, par_args, {})
    assert fail_res['status'] == 'failed'
    assert (fail_res['passed'], fail_res['failed'], fail_res['skipped']) == (7, 1, 1)
    assert fail_res['failing'] == ['quantization/tests/test_mcq_gamma.py::test_boom']
    assert fail_res['ids_certain'] is True
    assert len(collect_cmds) == 1

    # Fail-closed on crash/missing summary in one module even when sibling modules pass.
    (tests / 'test_mcq_gamma.py').write_text('import os; os._exit(9)\n')
    crash_res = gate.mcq(source, root, par_args, {})
    assert crash_res['status'] == 'failed'
    assert 'no pytest summary parsed' in crash_res['error']

    # Fail-closed on unknown summary word in one module even when sibling modules pass.
    (tests / 'test_mcq_gamma.py').write_text(
        'import os, sys\n'
        'def test_emit_unknown(capsys):\n'
        '    with capsys.disabled():\n'
        '        sys.stdout.write("\\n=== 1 passed, 1 rerun in 0.01s ===\\n")\n'
        '        sys.stdout.flush()\n'
        '    os._exit(0)\n'
    )
    unknown_res = gate.mcq(source, root, par_args, {})
    assert unknown_res['status'] == 'failed'
    assert 'unknown-pytest-summary' in unknown_res['error']

    # Fail-closed on an empty module (pytest exit 5 with 0 deselected) even when sibling modules pass.
    (tests / 'test_mcq_gamma.py').write_text('# intentionally contains zero tests\n')
    empty_res = gate.mcq(source, root, par_args, {})
    assert empty_res['status'] == 'failed'
    assert empty_res['exit'] == 5


def test_dev_image_overlay_and_sdist_reproducibility_contract():
    """qwen4_moe.requirements.txt is tracked in dev-toolchain.py INPUTS, copied directly by Dockerfile.dev
    with --require-hashes on amd64 (zero hand-copied overlay list), rsynced for arm64 builds, and
    sdist installs pin --exclude-newer."""
    spec = importlib.util.spec_from_file_location('dev_toolchain_test', ROOT / 'scripts/build/dev-toolchain.py')
    dev_tc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dev_tc)
    req_rel = 'quantization/mcq/adapters/qwen4_moe.requirements.txt'
    assert req_rel in dev_tc.INPUTS
    for entry in dev_tc.INPUTS:
        assert (ROOT / entry).is_file(), f'missing dev-toolchain INPUT: {entry}'

    dockerfile = (ROOT / 'docker/Dockerfile.dev').read_text(encoding='utf-8')
    assert f'COPY {req_rel} /tmp/qwen4_moe.requirements.txt' in dockerfile
    assert '--require-hashes' in dockerfile
    assert '-r /tmp/qwen4_moe.requirements.txt' in dockerfile
    assert 'rm -f /tmp/qwen4_moe.requirements.txt' in dockerfile
    assert '--exclude-newer' in dockerfile

    # pypcre builds from source with -march=native unless told otherwise (SIGILL on maxq,
    # no AVX-512), and uv would reuse a cached native build: its own uncached, portable step.
    pypcre = [step for step in re.split(r'\n(?=[A-Z]+ )', dockerfile) if '"pypcre==' in step]
    assert len(pypcre) == 1 and pypcre[0].startswith('RUN PYPCRE_DISABLE_NATIVE_FLAGS=1 uv pip install ')
    assert '--no-cache' in pypcre[0] and '"pypcre==0.6.6"' in pypcre[0] and '--mount=type=cache' not in pypcre[0]

    # Every pinned pkg==ver in qwen4_moe.requirements.txt must come from the file, never hand-copied in Dockerfile.dev.
    req_text = (ROOT / req_rel).read_text(encoding='utf-8')
    pins = []
    for line in req_text.splitlines():
        clean = line.split('#', 1)[0].strip()
        if clean:
            pins.append(clean.split()[0])
    assert len(pins) >= 10
    for pin in pins:
        assert pin not in dockerfile, f'hand-copied overlay pin {pin!r} found in docker/Dockerfile.dev'

    # Spark arm64 builds rsync build context explicitly; they must include qwen4_moe.requirements.txt.
    build_sh = (ROOT / 'scripts/build/build-dev-images.sh').read_text(encoding='utf-8')
    assert req_rel in build_sh


def test_mcq_fails_closed_with_no_test_inventory_or_matching_image(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    tests = source / 'quantization/tests'
    tests.mkdir(parents=True)
    assert gate.mcq(source, tmp_path, ARGS, {})['error'] == 'no MCQ test files found'
    (tests / 'test_mcq_one.py').write_text('# runner fixture\n')

    def no_image(*a):
        raise ValueError('unmatched')

    monkeypatch.setattr(gate, 'mcq_image', no_image)
    result = gate.mcq(source, tmp_path, ARGS, {})
    assert result['status'] == 'failed' and 'no usable checkout-matched' in result['error']


def test_mcq_requested_suite_is_not_silently_removed_if_phase_a_fails():
    args = SimpleNamespace(cargo=True, scripts=True, mcq=True, benches=False)
    skipped = gate._skipped_suite_entries(args, [dict(suite='cargo', status='failed')], 'compile failed')
    assert [suite['suite'] for suite in skipped] == ['scripts', 'mcq']
    assert all(suite['status'] == 'skipped' for suite in skipped)


def test_mcq_failure_ids_recollect_in_same_image_for_base_compare(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    tests = source / 'quantization/tests'
    tests.mkdir(parents=True)
    module = 'quantization/tests/test_mcq_one.py'
    test_id = module + '::test_witness'
    (source / module).write_text('def test_witness(): pass\n')
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', '-C', str(source), 'add', module], check=True)
    image, toolchain = 'sha256:' + 'a' * 64, 'b' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    root = tmp_path / 'gate'
    root.mkdir()
    seen = []

    def run(cmd, log, env, cwd, timeout, **kw):
        seen.append(cmd)
        assert image in cmd
        if '--collect-only' in cmd:
            assert cmd[-1] == module
            log.write_text(f'{test_id}\n\n1 test collected in 1.00s\n')
            return 0, 1.
        log.write_text(f'FAILED {test_id} - private output\n1 failed, 1 passed in 1.00s\n')
        return 1, 1.

    def cleanup(cmd, **kw):
        assert cmd[-1] == seen[-1][seen[-1].index('--name') + 1]
        return SimpleNamespace(returncode=1, stderr='No such container')

    monkeypatch.setattr(gate, 'run_logged', run)
    real_run = subprocess.run
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        cleanup(cmd, **kw) if cmd[0] == 'docker' else real_run(cmd, **kw))
    result = gate.mcq(source, root, ARGS, {})
    assert result['failing'] == [test_id] and result['ids_certain'] and result['status'] == 'failed'
    assert len(seen) == 2 and '--collect-only' in seen[1]
    collect_pytest = seen[1][seen[1].index('pytest') + 1:]
    assert collect_pytest[collect_pytest.index('-m') + 1] == 'not dev'
    record = dict(task='mcq', head='a' * 40, dirty=False, source=str(source), suites=[result],
                  base=dict(head='b' * 40, source=str(source), suites=[result]))
    gate.compare_suites(record, SimpleNamespace(mcq=True))
    assert record['verdict'] == 'pass' and record['new_failing'] == {'mcq': []}
    shown = gate.publishable(record)
    assert shown['suites'][0]['failing'] == [test_id]


def mcq_revision(source, *, tests=True, toolchain=True):
    """Real tracked tree, including deliberately old revisions without one input."""
    source.mkdir()
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    if tests:
        module = source / 'quantization/tests/test_mcq_one.py'
        module.parent.mkdir(parents=True)
        module.write_text('def test_witness(): pass\n')
    if toolchain:
        script = source / 'scripts/build/dev-toolchain.py'
        script.parent.mkdir(parents=True)
        script.write_text('# toolchain stub; never execute this fixture\n')
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(source), '-c', 'user.name=gate', '-c',
                    'user.email=gate@example.invalid', 'commit', '-qm', 'base', '--allow-empty'], check=True)
    return subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()


@pytest.mark.parametrize('tests, toolchain, absent', [
    (False, True, 'no tracked MCQ test modules'),
    (True, False, 'no tracked dev-toolchain.py'),
    (False, False, 'no tracked MCQ test modules'),
])
def test_mcq_legacy_base_absence_requires_pinned_tree_evidence(tmp_path, monkeypatch, tests, toolchain, absent):
    source = tmp_path / 'old'
    head = mcq_revision(source, tests=tests, toolchain=toolchain)

    def forbidden(*a):
        pytest.fail('legacy baselines must not execute a runner')

    monkeypatch.setattr(gate, 'mcq_image', forbidden)
    result = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=head)
    assert result['status'] == 'not_present' and absent in result['note']
    assert result['passed'] == result['failed'] == 0 and result['failing'] == []
    # A base can retain untracked files from a different checkout; their
    # existence is not evidence that its pinned commit supports this suite.
    module = source / 'quantization/tests/test_mcq_other.py'
    module.parent.mkdir(parents=True, exist_ok=True)
    module.write_text('def test_new(): pass\n')
    assert gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=head)['status'] == 'not_present'


def test_mcq_new_head_missing_inputs_and_base_checkout_failures_fail_closed(tmp_path, monkeypatch):
    source = tmp_path / 'present'
    pin = mcq_revision(source)
    module = source / 'quantization/tests/test_mcq_one.py'
    module.unlink()
    # The HEAD tree still declares MCQ: a broken base checkout isn't legacy.
    lost = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)
    assert lost['status'] == 'failed' and 'could not verify MCQ inputs' in lost['error']
    head = gate.mcq(source, tmp_path, ARGS, {})
    assert head['status'] == 'failed' and head['error'] == 'no MCQ test files found'
    # Verify a git error also cannot stand in for a missing pinned tree.
    bad_tree = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head='f' * 40)
    assert bad_tree['status'] == 'failed' and 'could not verify MCQ inputs' in bad_tree['error']
    module.write_text('def test_witness(): pass\n')

    def no_image(*a):
        raise ValueError('image unavailable')

    monkeypatch.setattr(gate, 'mcq_image', no_image)
    base = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)
    assert base['status'] == 'failed' and 'no usable checkout-matched' in base['error']
    assert gate.mcq(source, tmp_path, ARGS, {})['status'] == 'failed'


@pytest.mark.parametrize('failed, missing, base_status, moved, want_ids, verdict', [
    (False, False, 'not_present', False, [], 'pass'),
    (True, False, 'not_present', False, ['new'], 'failed'),
    (False, True, 'not_present', False, None, 'failed'),
    (False, False, 'failed', False, None, 'failed'),
    (False, False, 'not_present', True, None, 'failed'),
    (True, False, 'pass', False, ['new'], 'failed'),
])
def test_mcq_legacy_base_compare_counts_all_new_failures_and_never_masks_runner_failures(
        failed, missing, base_status, moved, want_ids, verdict):
    head = dict(suite='mcq', status='failed' if failed or missing else 'pass',
                passed=0 if missing else 1, failed=int(failed), failing=['new'] if failed else [],
                ids_certain=True, exit=1 if failed or missing else 0)
    base = dict(suite='mcq', status=base_status, passed=1 if base_status == 'pass' else 0,
                failed=0, failing=[], ids_certain=True, note='legacy base: tests not present')
    record = dict(task='mcq', head='a' * 40, dirty=False, suites=[head],
                  base=dict(head='b' * 40, moved=moved, suites=[base]))
    gate.compare_suites(record, SimpleNamespace(mcq=True))
    assert record['new_failing']['mcq'] == want_ids and record['verdict'] == verdict
    if base_status == 'not_present':
        assert 'base mcq: not_present (legacy base: tests not present)' in gate.render(record)


def test_mcq_toolchain_probe_timeout_fails_base_not_empty(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    pin = mcq_revision(source)
    real_run = subprocess.run
    commands = []

    def timed(cmd, **kw):
        if cmd[0] == sys.executable:
            commands.append(cmd)
            assert kw['timeout'] == 30
            raise subprocess.TimeoutExpired(cmd, 30)
        return real_run(cmd, **kw)

    monkeypatch.setattr(gate.subprocess, 'run', timed)
    result = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)
    assert result['status'] == 'failed' and 'no usable checkout-matched' in result['error']
    assert len(commands) == 1


def test_mcq_legacy_absence_is_only_permitted_on_owned_base_side(tmp_path):
    source = tmp_path / 'source'
    pin = mcq_revision(source, tests=False, toolchain=False)
    scratch = tmp_path / 'tmp'
    scratch.mkdir()
    side = dict(source=source, root=tmp_path, head=pin, run_tmp=scratch,
                args=SimpleNamespace(**vars(ARGS), cargo=False, scripts=False, mcq=True, benches=False, jobs=1),
                held=set(), script_env={}, scrubbed_env=[], placement={'stub': True})
    base = gate._run_side_phase_b({**side, 'owned': True}, lease=None)
    head = gate._run_side_phase_b({**side, 'owned': False}, lease=None)
    assert base['status'] == 'pass' and base['suites'][0]['status'] == 'not_present'
    assert head['status'] == 'failed' and head['suites'][0]['status'] == 'failed'


def test_mcq_genuine_base_collection_error_is_not_an_empty_baseline(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    pin = mcq_revision(source)
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: ('sha256:' + 'a' * 64, 'b' * 16))
    monkeypatch.setattr(gate, 'pytest_ids', lambda *a, **kw: ([], {}, False))

    def run(cmd, log, *a, **kw):
        log.write_text('1 error in 1.00s\n')
        return 2, 1.

    real_run = subprocess.run
    monkeypatch.setattr(gate, 'run_logged', run)
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))
    base = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)
    assert base['status'] == 'failed' and base['exit'] == 2 and base['failed'] == 1
    head = dict(suite='mcq', status='pass', passed=1, failed=0, failing=[], ids_certain=True)
    record = dict(suites=[head], base=dict(suites=[base]))
    gate.compare_suites(record, SimpleNamespace(mcq=True))
    assert record['verdict'] == 'failed' and record['new_failing'] == {'mcq': None}


@pytest.mark.parametrize('stale', ['quantization/tests/test_mcq_stale.py',
                                  'quantization/tests/test_other_stale.py',
                                  'quantization/tests/mcq_stale_helper.py'])
def test_mcq_pinned_base_rejects_stale_untracked_modules_but_head_scope_stays_complete(
        tmp_path, monkeypatch, stale):
    source = tmp_path / 'source'
    pin = mcq_revision(source)
    tracked = 'quantization/tests/test_mcq_one.py'
    # First check the clean owned base's actual target list.
    assert gate.mcq_base_inputs(source, pin, {}) == ([tracked], None)
    path = source / stale
    path.write_text('def test_stale(): pass\n')
    assert gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)['status'] == 'failed'
    assert path.is_file(), 'gate must not delete caller files'
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: ('sha256:' + 'a' * 64, 'b' * 16))
    seen = []

    def run(cmd, log, *a, **kw):
        seen.append(cmd)
        log.write_text('1 passed in 1.00s\n')
        return 0, 1.

    real_run = subprocess.run
    monkeypatch.setattr(gate, 'run_logged', run)
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))
    # A head can intentionally include new not-yet-committed tests, preserving
    # the existing head glob behavior; helpers themselves aren't test targets.
    assert gate.mcq(source, tmp_path, ARGS, {})['status'] == 'pass'
    expected = sorted([tracked, stale] if Path(stale).name.startswith('test_') else [tracked])
    assert seen[0][-len(expected):] == expected
    path.unlink()
    assert gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)['status'] == 'pass'
    assert seen[-1][-1] == tracked


@pytest.mark.parametrize('changed', ['quantization/tests/test_mcq_one.py', 'scripts/build/dev-toolchain.py'])
def test_mcq_present_base_refuses_changed_tracked_inputs(tmp_path, changed):
    source = tmp_path / 'source'
    pin = mcq_revision(source)
    path = source / changed
    path.write_text('# changed tracked input\n')
    result = gate.mcq(source, tmp_path, ARGS, {}, legacy_base_head=pin)
    assert result['status'] == 'failed' and 'could not verify MCQ inputs' in result['error']
    assert path.read_text() == '# changed tracked input\n'


def test_scripts_suite_includes_python_tests_when_unfocused_and_pins_rootdir(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'scripts/tests').mkdir(parents=True)
    (source / 'python/tests').mkdir(parents=True)
    root = tmp_path / 'gate'
    (root / 'logs').mkdir(parents=True)
    (root / 'tmp').mkdir(parents=True)
    calls = _fake(monkeypatch, [
        (0, '20 passed in 1.00s\n'),
        (0, '10 passed in 1.00s\n'),
        (0, '5 passed in 1.00s\n'),
    ])
    env = {'TMPDIR': str(root / 'tmp')}

    # Unfocused --scripts runs both scripts/tests and python/tests with --rootdir .
    full_args = SimpleNamespace(**vars(ARGS), pytest_target=gate.DEFAULT_PYTEST_TARGET, mcq=True)
    res_full = gate.scripts(source, root, full_args, dict(env))
    assert res_full['status'] == 'pass' and res_full['passed'] == 20
    assert 'note' not in res_full
    assert calls[0][calls[0].index('--rootdir') + 1] == '.'
    assert calls[0][-2:] == ['scripts/tests', 'python/tests']

    # Focused --scripts python/tests runs only python/tests and still pins --rootdir .
    focused_args = SimpleNamespace(**vars(ARGS), pytest_target='python/tests', mcq=False)
    res_focused = gate.scripts(source, root, focused_args, dict(env))
    assert res_focused['status'] == 'pass' and res_focused['passed'] == 10
    assert calls[1][calls[1].index('--rootdir') + 1] == '.'
    assert calls[1][-1] == 'python/tests' and 'scripts/tests' not in calls[1]

    # A minimal checkout without python/tests runs scripts/tests cleanly.
    minimal = tmp_path / 'minimal'
    (minimal / 'scripts/tests').mkdir(parents=True)
    res_minimal = gate.scripts(minimal, root, full_args, dict(env))
    assert res_minimal['status'] == 'pass' and res_minimal['passed'] == 5
    assert calls[2][-1] == 'scripts/tests' and 'python/tests' not in calls[2]


def test_pytest_ids_collects_python_tests_with_repo_rootdir(tmp_path, monkeypatch):
    """Failing python/tests nodes stay repo-relative (not stripped by python/pyproject.toml)."""
    root = tmp_path / 'gate'
    (root / 'logs').mkdir(parents=True)
    (root / 'tmp').mkdir(parents=True)
    target_id = 'python/tests/test_exl3_bridge_grid.py::Exl3BridgeGridTests::test_invalid_export_grid_rejected'
    env = {'TMPDIR': str(root / 'tmp')}
    ids, cases, certain = gate.pytest_ids(
        ROOT, root, ARGS, env, Path(sys.executable), [target_id], suite='scripts',
    )
    assert certain is True
    assert ids == [target_id]
    assert target_id in cases
    names = gate.privacy.SourceNames([ROOT], cases=cases)
    assert names.identifier(target_id) == target_id


@pytest.fixture
def parity_checkout(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    source.mkdir()
    builds = tmp_path / 'builds'
    monkeypatch.setattr(gate, 'BUILDS', builds)

    def git(*cmd):
        return subprocess.check_output(['git', '-C', str(source), '-c', 'user.name=Test',
                                        '-c', 'user.email=test@example.org', *cmd], text=True)

    def commit(name):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('test')
        git('add', name)
        git('commit', '-qm', name)
        return git('rev-parse', 'HEAD').strip()

    git('init', '-q', '-b', 'dev')
    manifest = source / gate.parity.MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes((ROOT / gate.parity.MANIFEST).read_bytes())
    lock = source / gate.parity.LOCK
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_bytes((ROOT / gate.parity.LOCK).read_bytes())
    git('add', gate.parity.MANIFEST, gate.parity.LOCK)
    commit('README.md')
    git('update-ref', 'refs/remotes/origin/dev', 'HEAD')
    git('checkout', '-qb', 'task')
    args = SimpleNamespace(source=source, base=None, task='test', skip_live_planners=False)
    monkeypatch.setattr(gate, 'publish', lambda record, root: (record['verdict'], ''))
    monkeypatch.setattr(gate, 'gate', lambda *a, **kw: dict(head=git('rev-parse', 'HEAD').strip(), status='pass'))
    work = tmp_path / 'work'
    (work / 'data').mkdir(parents=True)
    monkeypatch.setattr(gate.parity, 'work_root', lambda: work)
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: True)
    monkeypatch.setattr(gate.parity, 'ROOT', source)
    monkeypatch.setenv('PEERSWARM_JOB_UNIT', 'test.service')
    monkeypatch.setenv('PEERSWARM_JOB_ID', '42')
    db = sqlite3.connect(work / 'peerswarm.db')
    db.execute("""CREATE TABLE jobs (id INTEGER PRIMARY KEY, command TEXT, unit_name TEXT,
                  host TEXT, exec_mode TEXT, workdir TEXT, log_path TEXT, status TEXT, exit_code INTEGER,
                  finished_at TEXT, cancel_requested INTEGER, terminate_requested INTEGER)""")
    yield args, git, commit, builds, db
    db.close()


def parity_job(checkout, *, during=lambda: None):
    args, git, _, _, db = checkout
    head = git('rev-parse', 'HEAD').strip()
    command = f'scripts/dev/placement-parity --head {head} --inputs /archive.json'
    db.execute("""INSERT INTO jobs VALUES (42, ?, 'test.service', 'local', 'local', ?, 'data/test.log',
                  'running', NULL, NULL, 0, 0)""", (command, str(args.source)))
    db.commit()

    def outputs():
        during()
        p = gate.parity
        pins = {name: ('Reader pins ' + json.dumps(row)).encode()
                for name, row in zip(p.OUTPUTS[:2], p.archive_spec()['batches'], strict=True)}
        cases = ''.join(f'<testcase name="{name}"/>' for name in p.ARCHIVE_TESTS)
        rust = ''.join(f'test {p.RUST_TEST}{name} ... ok\n' for name in p.RUST_CASES)
        return {**pins, 'junit.xml': f'<testsuite>{cases}</testsuite>'.encode(), 'rust.txt': rust.encode()}

    log = gate.parity.work_root() / 'data/test.log'
    with log.open('w') as stream, contextlib.redirect_stdout(stream):
        gate.parity.publish(git, head, outputs)
    db.execute("UPDATE jobs SET status='succeeded', exit_code=0, finished_at='finished'")
    db.commit()
    return log.with_suffix('.parity')


@pytest.mark.parametrize('name', [
    'scripts/lib/placement_groups/store.py', 'scripts/build/placement-offline.py',
    'scripts/dev/placement-parity', 'rust/crates/cuteafd-loader-placement/src/plan/inputs/grouped.rs',
    'rust/crates/cuteafd-loader-placement/src/plan/inputs/grouped/tests.rs', 'scripts/tests/test_kernel_records.py',
])
def test_parity_only_for_placement_deltas(parity_checkout, name):
    args, git, commit, builds, db = parity_checkout
    commit('unrelated')
    assert gate.run_gate(args, builds) == 0
    head = commit(name)
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)
    parity_job(parity_checkout)
    assert gate.run_gate(args, builds) == 0
    commit('also-unrelated')
    args.base = head
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)


@pytest.mark.parametrize('column,value', [
    ('status', 'failed'), ('status', 'running'), ('exit_code', 1), ('host', 'maxq'),
    ('exec_mode', 'remote'), ('command', 'echo scripts/dev/placement-parity'),
    ('unit_name', 'other.service'), ('id', 43), ('cancel_requested', 1), ('workdir', '/other'),
])
def test_raptor_rejects_advisory_without_matching_job(parity_checkout, column, value):
    args, git, commit, builds, db = parity_checkout
    head = commit('scripts/dev/placement-parity')
    parity_job(parity_checkout)
    args.placement_advisory = gate.parity.require(git, head)
    db.execute(f'UPDATE jobs SET {column}=?', (value,))
    db.commit()
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)


@pytest.mark.parametrize('file', ['baseline.pin', 'candidate.pin', 'junit.xml', 'rust.txt', 'receipt.json', 'log'])
def test_retained_files_and_log_checked_again_after_gate(parity_checkout, monkeypatch, file):
    args, git, commit, builds, db = parity_checkout
    head = commit('scripts/dev/placement-parity')
    folder = parity_job(parity_checkout)
    target = folder.with_suffix('.log') if file == 'log' else folder / file

    def changed(*a, **kw):
        target.write_bytes(b'')
        return dict(head=head, status='pass')

    monkeypatch.setattr(gate, 'gate', changed)
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)


def test_parity_drift_during_job(parity_checkout):
    args, git, commit, builds, db = parity_checkout
    commit('scripts/dev/placement-parity')
    with pytest.raises(ValueError, match='changed during'):
        parity_job(parity_checkout, during=lambda: commit('changed'))
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)


def test_parity_uses_origin_over_stale_local_dev(parity_checkout):
    args, git, commit, builds, db = parity_checkout
    landed = commit('scripts/build/placement-offline.py')
    git('update-ref', 'refs/remotes/origin/dev', landed)
    commit('unrelated')
    assert gate.run_gate(args, builds) == 0


def test_synced_worker_uses_raptor_base_even_with_stale_origin(parity_checkout, monkeypatch):
    args, git, commit, builds, db = parity_checkout
    stale = git('rev-parse', 'HEAD').strip()
    landed = commit('scripts/build/placement-offline.py')
    git('update-ref', gate.parity.ORIGIN, landed)
    unrelated = commit('unrelated')
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: False)
    git('update-ref', gate.parity.ORIGIN, stale)
    with pytest.raises(SystemExit, match='computed on raptor'):
        gate.run_gate(args, builds)
    args.placement_merge_base = landed
    assert gate.run_gate(args, builds) == 0
    # A coverage change below an unrelated tip must still require the exact
    # raptor receipt. Neither a newer --base nor a stale remote may mask it.
    changed = commit('scripts/dev/placement-parity')
    head = commit('unrelated-tip')
    args.base = changed
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: True)
    git('update-ref', gate.parity.ORIGIN, landed)
    parity_job(parity_checkout)
    args.base = None  # This fixture stubs a single-suite gate, not a baseline comparison.
    args.placement_advisory = gate.parity.require(git, head)
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: False)
    git('update-ref', gate.parity.ORIGIN, stale)
    assert gate.run_gate(args, builds) == 0
    args.placement_merge_base = unrelated
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)


def test_landed_placement_tip_requires_proof_on_both_hosts(parity_checkout, monkeypatch):
    args, git, commit, builds, _ = parity_checkout
    head = commit('scripts/dev/placement-parity')
    git('update-ref', gate.parity.ORIGIN, head)
    args.placement_merge_base = head
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)
    parity_job(parity_checkout)
    assert gate.run_gate(args, builds) == 0
    hint = gate.parity.require(git, head)
    git('update-ref', '-d', gate.parity.ORIGIN)
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: False)
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, builds)
    args.placement_advisory = hint
    assert gate.run_gate(args, builds) == 0


def test_authority_recomputes_merge_base_and_worker_is_advisory(parity_checkout, monkeypatch):
    args, git, commit, builds, db = parity_checkout
    base = git('rev-parse', 'HEAD').strip()
    recent = commit('scripts/build/placement-jobs.json')
    head = commit('unrelated')
    folder = parity_job(parity_checkout)
    hint = gate.parity.require(git, head)
    receipt = json.loads((folder / 'receipt.json').read_bytes())
    assert receipt['scope'] == 'archive-replay'
    assert receipt['archive_revision'] == gate.parity.archive_spec()['revision']
    assert receipt['active_revision'] == json.loads((ROOT / gate.parity.LOCK).read_bytes())['revision']
    assert receipt['job_id'] == 42 and receipt['host'] == 'raptor' and receipt['merge_base'] == base
    assert receipt['sha256'] == {f: gate.parity.digest((folder / f).read_bytes()) for f in gate.parity.OUTPUTS}
    args.placement_merge_base = recent
    with pytest.raises(SystemExit, match='differs from origin/dev'):
        gate.run_gate(args, builds)
    git('update-ref', '-d', 'refs/remotes/origin/dev')
    args.placement_merge_base = base
    with pytest.raises(SystemExit, match='missing origin/dev'):
        gate.run_gate(args, builds)
    monkeypatch.setattr(gate.parity, 'coordinator', lambda: False)
    remote = builds.parent / 'remote'
    monkeypatch.setattr(gate, 'BUILDS', remote)
    args.placement_merge_base = head[:12]
    with pytest.raises(SystemExit, match='full ancestor'):
        gate.run_gate(args, remote)
    args.placement_merge_base = head
    args.placement_advisory = hint
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, remote)
    args.placement_advisory = None
    args.placement_merge_base = base
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, remote)

    for field in ('scope', 'active_revision', 'archive_revision'):
        args.placement_advisory = base64.urlsafe_b64encode(json.dumps({**receipt, field: ''}).encode())
        with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
            gate.run_gate(args, remote)
    args.placement_advisory = hint
    seen = []
    monkeypatch.setattr(gate, 'publish', lambda record, root: (record['verdict'], seen.append(record) or ''))
    assert gate.run_gate(args, remote) == 0
    public = gate.publishable(dict(seen[0], suites=[], dirty=False))
    assert public['placement_parity'] == 'advisory, pending raptor check'
    assert 'advisory, pending raptor check' in gate.render(public)
    commit('more')
    with pytest.raises(SystemExit, match='run scripts/dev/placement-parity'):
        gate.run_gate(args, remote)


def test_parity_source_coverage():
    from scripts.lib.placement_groups import assembly, queries, recipes, store

    def watched(path):
        return any(path == p or (p.endswith('/') and path.startswith(p)) for p in gate.parity.PATHS)

    for path in (*assembly.ASSEMBLY_HELPERS, recipes.JOBS, 'rust/Cargo.lock', 'scripts/build/export-placement-inputs.py',
                 'python/tools/aot/export_b12x_dense_trellis_k6_aot.py', gate.parity.MANIFEST):
        assert watched(path)
    for module in (*queries._implementation(), 'recipes.py', 'identity.py', 'normalizer.py', 'records.py'):
        assert watched(str(store.MODULES / module))
    for path in (ROOT / store.MODULES).glob('*.py'):
        assert watched(str(path.relative_to(ROOT)))
    assert not watched('third_party/sparkinfer.lock.json')


def test_maxq_job_counters_keep_available_numeric_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(gate, 'CGROUP_ROOT', tmp_path)
    monkeypatch.setattr(gate, 'SELF_CGROUP', tmp_path / 'self')
    gate.SELF_CGROUP.write_text('0::/private-unit\n')
    group = tmp_path / 'private-unit'
    group.mkdir()
    (group / 'cpu.stat').write_text('usage_usec 180\nuser_usec 120\n')
    (group / 'memory.current').write_text('8192\n')
    (group / 'cpu.pressure').write_text('some total=413 avg10=1.20\n')
    (group / 'io.pressure').write_text('some avg10=1.20 total=372\nfull avg10=0.01 total=9\n')
    (group / 'memory.pressure').write_text('some avg10=1.20 total=malformed\n')
    assert gate.gate_counters() == dict(inode=group.stat().st_ino, cpu_us=180,
                                        memory_bytes=8192, cpu_wait_us=413, io_wait_us=372)


@pytest.mark.parametrize('node,filename,logged', [
    ('maxq.local', 'nextest-cargo-metadata.json', True),
    ('maxq', 'cargo-build.log', True),
    ('maxq', 'slow-private-test.log', False),
    ('raptor', 'cargo-build.log', False),
])
def test_resource_edges_survive_missing_cgroup_and_failed_command(
        tmp_path, monkeypatch, capsys, node, filename, logged):
    monkeypatch.setattr(gate.platform, 'node', lambda: node)
    monkeypatch.setattr(gate, 'SELF_CGROUP', tmp_path / 'absent')
    code, _ = gate.run_logged([sys.executable, '-c', 'print("private-output"); raise SystemExit(7)'],
                              tmp_path / filename, {}, tmp_path, 10)
    assert code == 7
    assert (tmp_path / filename).read_text() == 'private-output\n'
    stderr = capsys.readouterr().err
    if not logged:
        assert not stderr
        return
    assert 'private' not in stderr
    records = [json.loads(line.removeprefix('cpu-gate: resource ')) for line in stderr.splitlines()]
    assert [r['edge'] for r in records] == ['begin', 'end']
    assert all(r['phase'] == Path(filename).stem and r['run'] == gate.RUN_ID and r['job'] == {}
               for r in records)
    assert records[0]['monotonic_us'] <= records[1]['monotonic_us']
    assert all(r['utc_us'] > 0 for r in records)


def test_resource_logging_error_preserves_child_exit_and_spawn_exception(tmp_path, monkeypatch):
    monkeypatch.setattr(gate.platform, 'node', lambda: 'maxq')
    monkeypatch.setattr(gate, 'SELF_CGROUP', tmp_path / 'absent')
    calls = []

    def closed(message):
        calls.append(json.loads(message.removeprefix('resource '))['edge'])
        raise ValueError('closed stream')

    monkeypatch.setattr(gate, 'log', closed)
    assert gate.run_logged(['false'], tmp_path / 'cargo-build.log', {}, tmp_path, 10)[0] == 1
    with pytest.raises(FileNotFoundError):
        gate.run_logged([str(tmp_path / 'missing')], tmp_path / 'cargo-test.log', {}, tmp_path, 10)
    assert calls == ['begin', 'end', 'begin', 'end']


def test_stopped_gate_emits_no_resource_edges(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gate.platform, 'node', lambda: 'maxq')
    monkeypatch.setattr(gate.STOPPING, 'is_set', lambda: True)
    assert gate.run_logged(['true'], tmp_path / 'pytest.log', {}, tmp_path, 10)[0] == 130
    assert not capsys.readouterr().err


@pytest.mark.parametrize('dev_args', [
    ['--dev'],
    ['--dev', ''],
    ['--dev', '   '],
    ['--dev', '*'],
    ['--dev', '**'],
    ['--dev', 'all'],
    ['--dev', 'ALL'],
    ['--dev', '.'],
    ['--dev', './'],
    ['--dev', '..'],
    ['--dev', 'rust'],
    ['--dev', 'python'],
    ['--dev', 'scripts'],
    ['--dev', 'mcq'],
    ['--dev', 'quantization'],
    ['--dev', 'tests'],
    ['--dev', 'dev'],
    ['--dev', 'dev_tests'],
    ['--dev', '::'],
    ['--dev', '::mc_dev_tests'],
    ['--dev', 'mc_dev_tests::'],
    ['--dev', 'cuteafd-loader-qwen4'],
    ['--dev', 'cuteafd-loader-qwen4::all'],
    ['--dev', 'cuteafd-loader-qwen4::tests'],
    ['--dev', 'cuteafd-loader-qwen4::dev'],
    ['--dev', 'cuteafd-loader-qwen4::dev_tests'],
    ['--dev', 'cuteafd-loader-qwen4::*'],
    ['--dev', 'rust::all'],
    ['--dev', 'tests::all'],
    ['--dev', 'scripts/tests'],
    ['--dev', 'scripts/tests/'],
    ['--dev', 'python/tests'],
    ['--dev', 'quantization/tests'],
    ['--dev', 'scripts/tests/test_*_dev.py'],
    ['--dev', 'quantization/tests/test_*_dev.py'],
    ['--dev', 'scripts/tests/../test_foo_dev.py'],
    ['--dev', '/tmp/test_foo_dev.py'],
    ['--dev', 'rust/crates/cuteafd-loader-qwen4/src/plan/families/qwen4_moe/mc_dev_tests.rs'],
])
def test_dev_tier_refuses_blanket_and_invalid_targets_with_no_force_override(tmp_path, monkeypatch, capsys, dev_args):
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'gate_lease', lambda *a, **k: pytest.fail('blanket --dev acquired lease'))
    monkeypatch.setattr(gate, 'run_gate', lambda *a, **k: pytest.fail('blanket --dev started gate'))
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'dev-refused', *dev_args])
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert gate.DEV_TIER_GUIDANCE in err
    assert not (tmp_path / 'builds/dev-refused').exists()


def test_dev_tier_has_no_force_override_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(sys, 'argv', ['cpu-gate', '--task', 'dev-force', '--dev', 'all', '--force'])
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code == 2
    assert 'unrecognized arguments: --force' in capsys.readouterr().err


@pytest.mark.parametrize('extra_flag', [
    ['--full'],
    ['--slow'],
    ['--cargo'],
    ['--cargo', 'foo'],
    ['--scripts'],
    ['--scripts', 'scripts/tests/test_cpu_gate.py'],
    ['--mcq'],
    ['--benches'],
    ['--base', 'HEAD~1'],
])
def test_dev_tier_refuses_combining_with_full_slow_or_other_suites(tmp_path, monkeypatch, capsys, extra_flag):
    monkeypatch.setattr(gate, 'BUILDS', tmp_path / 'builds')
    monkeypatch.setattr(gate, 'run_gate', lambda *a, **k: pytest.fail('combined --dev started gate'))
    monkeypatch.setattr(
        sys, 'argv',
        ['cpu-gate', '--task', 'dev-combo', '--dev', 'cuteafd-loader-qwen4::mc_dev_tests', *extra_flag],
    )
    with pytest.raises(SystemExit) as exc:
        gate.main()
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert '--dev cannot be combined with' in err
    assert gate.DEV_TIER_GUIDANCE in err


def _nextest_dev_inventory_json(suites):
    """Build realistic `cargo-nextest list --list-type full --message-format json` payload."""
    rust_suites = {}
    for pkg, testcases in suites.items():
        rust_suites[pkg] = {
            'package-name': pkg,
            'binary-id': pkg,
            'kind': 'lib',
            'status': 'listed',
            'testcases': {
                name: {
                    'kind': 'test',
                    'ignored': ignored,
                    'filter-match': {'status': 'matches' if ignored else 'mismatch'},
                }
                for name, ignored in testcases
            },
        }
    return json.dumps({'rust-suites': rust_suites})


@pytest.mark.parametrize('nextest', [False, True])
def test_dev_tier_runs_targeted_rust_only_and_isolates_from_default_full_slow(tmp_path, monkeypatch, nextest):
    (tmp_path / 'logs').mkdir()
    dev_id_1 = 'plan::families::qwen4_moe::mc_dev_tests::mc_routed_int8_prefill_all_quants_dev'
    dev_id_2 = 'plan::families::qwen4_moe::mc_dev_tests::mc_views_plan_with_every_tensor_classified_all_quants_dev'
    non_dev_like = 'plan::families::qwen4_moe::mc_tests::mc_dev_tests_like_non_dev'
    non_dev_installed = 'plan::families::qwen4_moe::mc_tests::installed_mc_snapshots_check'
    non_ignored_dev = 'plan::families::qwen4_moe::mc_dev_tests::not_ignored_case'
    if nextest:
        inv_text = _nextest_dev_inventory_json({
            'cuteafd-loader-qwen4': [
                (dev_id_1, True),
                (dev_id_2, True),
                (non_dev_like, True),
                (non_dev_installed, True),
                (non_ignored_dev, False),
            ],
        })
    else:
        inv_text = ''.join(f'{name}: test\n' for name in (dev_id_1, dev_id_2, non_dev_like, non_dev_installed))
    ok = 'test result: ok. 2 passed; 0 failed; 0 ignored\n'
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, inv_text), (0, ok)])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(2, 0, 0)], []))
    monkeypatch.setattr(gate, 'validate_full_test_ids', lambda *a: pytest.fail('dev run must skip FULL_TESTS inventory'))
    args = SimpleNamespace(
        **vars(ARGS),
        cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['cuteafd-loader-qwen4::mc_dev_tests'],
    )
    gate.configure_suites(args, source=ROOT)
    assert args.dev_mode is True
    assert (args.cargo, args.scripts, args.mcq, args.benches) == (True, False, False, False)
    assert gate.required_peerswarm_locks(args) == ['build']
    result = gate.cargo(ROOT, tmp_path, args, {})
    assert result['status'] == 'pass' and result['dev'] is True and result['passed'] == 2
    assert result['note'] == 'dev tier (targeted)'
    # Build compiles only the targeted crate, not --workspace.
    build_cmd = calls[0]
    assert '-p' in build_cmd and build_cmd[build_cmd.index('-p') + 1] == 'cuteafd-loader-qwen4'
    assert '--workspace' not in build_cmd
    # Phase A collects dev inventory; Phase B executes ONLY exact resolved dev-tier test IDs.
    assert len(calls) == 3
    inv_cmd, test_cmd = calls[1], calls[2]
    if nextest:
        assert '--list-type' in inv_cmd and inv_cmd[inv_cmd.index('--list-type') + 1] == 'full'
        assert '--run-ignored' in inv_cmd and inv_cmd[inv_cmd.index('--run-ignored') + 1] == 'ignored-only'
        assert '--run-ignored' in test_cmd and test_cmd[test_cmd.index('--run-ignored') + 1] == 'ignored-only'
        expr = test_cmd[test_cmd.index('-E') + 1]
        assert expr == (
            f'(package(=cuteafd-loader-qwen4) & binary_id(=cuteafd-loader-qwen4) & test(={dev_id_1}))'
            f' | (package(=cuteafd-loader-qwen4) & binary_id(=cuteafd-loader-qwen4) & test(={dev_id_2}))'
        )
        assert non_dev_like not in expr and non_dev_installed not in expr and non_ignored_dev not in expr
    else:
        assert '--list' in inv_cmd and '--ignored' in inv_cmd
        assert '-p' in test_cmd and test_cmd[test_cmd.index('-p') + 1] == 'cuteafd-loader-qwen4'
        assert '--ignored' in test_cmd and '--exact' in test_cmd
        exact_args = test_cmd[test_cmd.index('--exact') + 1:]
        assert exact_args == [dev_id_1, dev_id_2]
        assert non_dev_like not in test_cmd and non_dev_installed not in test_cmd
    rendered = gate.render({'task': 'dev', 'verdict': 'pass', 'head': 'a' * 40, 'dirty': False, 'suites': [result]})
    assert 'dev tier (targeted)' in rendered and 'merge gate' not in rendered

    # Unmatched dev target (empty dev inventory) fails closed in Phase A without executing tests.
    empty_inv = _nextest_dev_inventory_json({'cuteafd-loader-qwen4': []}) if nextest else ''
    empty_calls = _fake(monkeypatch, [(0, BUILD_OK), (0, empty_inv)])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: pytest.fail('must not run tests on empty inventory'))
    empty_res = gate.cargo(ROOT, tmp_path, args, {})
    assert empty_res['status'] == 'failed' and 'no dev tests matched' in empty_res['error']
    assert 'cuteafd-loader-qwen4::mc_dev_tests' in empty_res['error']
    assert len(empty_calls) == 2


@pytest.mark.parametrize('nextest', [False, True])
def test_dev_tier_rust_enforces_dev_membership_and_colon_boundaries(tmp_path, monkeypatch, nextest):
    """Non-dev #[ignore] tests (slow soaks, hardware tests, non-*_dev_tests modules) and partial
    non-::-boundary substrings are never selected by --dev on either Rust backend."""
    (tmp_path / 'logs').mkdir()
    dev_id = 'plan::families::qwen4_moe::mc_dev_tests::mc_routed_int8_prefill_all_quants_dev'
    slow_crate, slow_id = gate.SLOW_TESTS[0]
    hw_id = 'verbs::local_client::tests::rdma_loopback_mc_dev_tests'
    non_dev_like = 'plan::families::qwen4_moe::mc_tests::mc_dev_tests_like_helper'
    non_dev_suffix = 'plan::families::qwen4_moe::mc_dev_tests_extra::case_x'

    # Direct predicate checks: only *_dev_tests:: modules (and never SLOW_TESTS) qualify.
    assert gate._is_dev_rust_test('cuteafd-loader-qwen4', dev_id) is True
    assert gate._is_dev_rust_test('cuteafd-loader-qwen4', 'plan::mc_dev_tests::sub::case_a') is True
    assert gate._is_dev_rust_test(slow_crate, slow_id) is False
    assert gate._is_dev_rust_test('cuteafd-transport', hw_id) is False
    assert gate._is_dev_rust_test('cuteafd-loader-qwen4', non_dev_like) is False
    assert gate._is_dev_rust_test('cuteafd-loader-qwen4', non_dev_suffix) is False
    assert gate._is_dev_rust_test('cuteafd-loader-qwen4', 'plan::dev_tests::blanket_case') is False

    # Rejected selectors: non-dev ignored targets, slow soaks, hardware tests, partial substrings, broad ancestors.
    rejected_selectors = [
        f'{slow_crate}::{slow_id}',
        f'cuteafd-transport::{hw_id}',
        f'cuteafd-loader-qwen4::{non_dev_like}',
        'cuteafd-loader-qwen4::mc_tests',
        'cuteafd-loader-qwen4::mc_dev_tests_extra',
        'cuteafd-loader-qwen4::mc_dev',
        'cuteafd-loader-qwen4::mc_dev_tests::mc_routed_int8_prefill',
        'cuteafd-loader-qwen4::mc_routed_int8_prefill',
        'cuteafd-loader-qwen4::plan',
        'plan::families',
    ]
    nextest_payload = _nextest_dev_inventory_json({
        'cuteafd-loader-qwen4': [
            (dev_id, True),
            (non_dev_like, True),
            (non_dev_suffix, True),
            ('plan::families::qwen4_moe::mc_dev_tests::unignored_test', False),
        ],
        slow_crate: [(slow_id, True)],
        'cuteafd-transport': [(hw_id, True)],
    })
    cargo_payload = ''.join(f'{name}: test\n' for name in (dev_id, non_dev_like, non_dev_suffix, slow_id, hw_id))
    for selector in rejected_selectors:
        inv_text = nextest_payload if nextest else cargo_payload
        calls = _fake(monkeypatch, [(0, BUILD_OK), (0, inv_text)])
        if nextest:
            monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
            monkeypatch.setattr(gate, 'parse_nextest', lambda report: pytest.fail(f'ran rejected selector {selector}'))
        args = SimpleNamespace(
            **vars(ARGS),
            cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
            dev=[selector],
        )
        gate.configure_suites(args, source=ROOT)
        res = gate.cargo(ROOT, tmp_path, args, {})
        assert res['status'] == 'failed', f'expected {selector} to fail closed'
        assert 'no dev tests matched' in res['error'] and selector in res['error']
        assert len(calls) == 2, f'rejected selector {selector} must never execute tests'

    # Valid ::-boundary selectors (module, full module, module::test, crate::module::test) all resolve to dev_id only.
    for valid_selector in (
        'cuteafd-loader-qwen4::mc_dev_tests',
        f'cuteafd-loader-qwen4::{dev_id}',
        'cuteafd-loader-qwen4::plan::families::qwen4_moe::mc_dev_tests',
        'mc_dev_tests::mc_routed_int8_prefill_all_quants_dev',
    ):
        inv_text = nextest_payload if nextest else cargo_payload
        calls = _fake(monkeypatch, [(0, BUILD_OK), (0, inv_text), (0, 'test result: ok. 1 passed; 0 failed; 0 ignored\n')])
        if nextest:
            monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
            monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(1, 0, 0)], []))
        args = SimpleNamespace(
            **vars(ARGS),
            cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
            dev=[valid_selector],
        )
        gate.configure_suites(args, source=ROOT)
        res = gate.cargo(ROOT, tmp_path, args, {})
        assert res['status'] == 'pass' and res['passed'] == 1
        assert len(calls) == 3
        test_cmd = calls[2]
        if nextest:
            assert test_cmd[test_cmd.index('-E') + 1] == (
                f'(package(=cuteafd-loader-qwen4) & binary_id(=cuteafd-loader-qwen4) & test(={dev_id}))'
            )
        else:
            assert test_cmd[test_cmd.index('--exact') + 1:] == [dev_id]


@pytest.mark.parametrize('nextest', [False, True])
def test_dev_tier_rust_validates_every_selector_before_union_identically(tmp_path, monkeypatch, nextest):
    """A valid Rust --dev selector paired with a typo or non-dev target fails closed identically
    in both nextest and Cargo fallback before executing any tests."""
    (tmp_path / 'logs').mkdir()
    dev_id_1 = 'plan::families::qwen4_moe::mc_dev_tests::mc_routed_int8_prefill_all_quants_dev'
    dev_id_2 = 'plan::families::qwen4_moe::spark_dev_tests::mc_spark_layouts_admit_and_price_all_snapshots_dev'
    non_dev_id = 'plan::families::qwen4_moe::mc_tests::installed_mc_snapshots_check'
    inv_text = (
        _nextest_dev_inventory_json({
            'cuteafd-loader-qwen4': [(dev_id_1, True), (dev_id_2, True), (non_dev_id, True)],
        })
        if nextest else
        ''.join(f'{name}: test\n' for name in (dev_id_1, dev_id_2, non_dev_id))
    )

    # 1. (valid_target, typo_target) fails closed identically on both nextest and Cargo fallback.
    typo_target = 'cuteafd-loader-qwen4::mc_dev_tests::typo_does_not_exist'
    calls = _fake(monkeypatch, [(0, BUILD_OK), (0, inv_text)])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: pytest.fail('nextest ran despite typo selector'))
    typo_args = SimpleNamespace(
        **vars(ARGS),
        cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=[f'cuteafd-loader-qwen4::mc_dev_tests::mc_routed_int8_prefill_all_quants_dev', typo_target],
    )
    gate.configure_suites(typo_args, source=ROOT)
    typo_res = gate.cargo(ROOT, tmp_path, typo_args, {})
    assert typo_res['status'] == 'failed' and typo_res['dev'] is True
    assert 'no dev tests matched' in typo_res['error'] and typo_target in typo_res['error']
    assert len(calls) == 2

    # 2. (valid_target, non_dev_ignored_target) fails closed identically too.
    non_dev_target = f'cuteafd-loader-qwen4::{non_dev_id}'
    calls2 = _fake(monkeypatch, [(0, BUILD_OK), (0, inv_text)])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
    non_dev_args = SimpleNamespace(
        **vars(ARGS),
        cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['cuteafd-loader-qwen4::mc_dev_tests', non_dev_target],
    )
    gate.configure_suites(non_dev_args, source=ROOT)
    non_dev_res = gate.cargo(ROOT, tmp_path, non_dev_args, {})
    assert non_dev_res['status'] == 'failed'
    assert 'no dev tests matched' in non_dev_res['error'] and non_dev_target in non_dev_res['error']
    assert len(calls2) == 2

    # 3. Two valid selectors pass and run the deduplicated union of exact IDs.
    calls3 = _fake(monkeypatch, [(0, BUILD_OK), (0, inv_text), (0, 'test result: ok. 2 passed; 0 failed; 0 ignored\n')])
    if nextest:
        monkeypatch.setattr(gate, 'nextest_for', lambda env: '/tools/cargo-nextest')
        monkeypatch.setattr(gate, 'parse_nextest', lambda report: ([(2, 0, 0)], []))
    both_args = SimpleNamespace(
        **vars(ARGS),
        cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=[
            'cuteafd-loader-qwen4::mc_dev_tests::mc_routed_int8_prefill_all_quants_dev',
            'cuteafd-loader-qwen4::spark_dev_tests',
        ],
    )
    gate.configure_suites(both_args, source=ROOT)
    both_res = gate.cargo(ROOT, tmp_path, both_args, {})
    assert both_res['status'] == 'pass' and both_res['passed'] == 2
    assert len(calls3) == 3
    if nextest:
        expr = calls3[2][calls3[2].index('-E') + 1]
        assert dev_id_1 in expr and dev_id_2 in expr and non_dev_id not in expr
    else:
        assert calls3[2][calls3[2].index('--exact') + 1:] == [dev_id_1, dev_id_2]


def test_dev_tier_python_and_mcq_targeting_and_standard_exclusion(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'scripts/tests').mkdir(parents=True)
    (source / 'python/tests').mkdir(parents=True)
    (source / 'quantization/tests').mkdir(parents=True)
    (source / 'scripts/tests/test_regular.py').write_text('def test_ok(): pass\n')
    (source / 'scripts/tests/test_feature_dev.py').write_text('def test_dev_case(): pass\n')
    (source / 'quantization/tests/test_mcq_std.py').write_text('def test_std(): pass\n')
    (source / 'quantization/tests/test_mcq_heavy_dev.py').write_text('def test_heavy(): pass\n')

    # Standard _mcq_test_files automatically excludes *_dev.py files.
    assert gate._mcq_test_files(source) == ['quantization/tests/test_mcq_std.py']

    root = tmp_path / 'gate'
    (root / 'logs').mkdir(parents=True)
    (root / 'tmp').mkdir(parents=True)
    calls = _fake(monkeypatch, [
        (0, '5 passed in 1.00s\n'),
        (0, 'scripts/tests/test_feature_dev.py::test_dev_case\n\n1 test collected in 0.01s\n'),
        (0, 'scripts/tests/test_feature_dev.py::test_dev_case\n\n1 test collected in 0.01s\n'),
        (0, '1 passed in 1.00s\n'),
        (0, 'scripts/tests/test_regular.py::test_ok\n\n1 test collected in 0.01s\n'),
        (0, '1 passed in 1.00s\n'),
    ])
    env = {'TMPDIR': str(root / 'tmp')}

    # 1. Default scripts run excludes -m "not dev" and --ignore-glob=*_dev.py, then collect-only checks *_dev.py.
    std_args = SimpleNamespace(**vars(ARGS), pytest_target=gate.DEFAULT_PYTEST_TARGET, mcq=True)
    assert gate.scripts(source, root, std_args, dict(env))['status'] == 'pass'
    pytest_args0 = calls[0][calls[0].index('pytest') + 1:]
    assert pytest_args0[pytest_args0.index('-m') + 1] == 'not dev'
    assert f'--ignore-glob={gate.DEV_PY_IGNORE_GLOB}' in pytest_args0
    dev_collect_args0 = calls[1][calls[1].index('pytest') + 1:]
    assert '--collect-only' in dev_collect_args0 and '-m' not in dev_collect_args0
    assert dev_collect_args0[-1] == 'scripts/tests/test_feature_dev.py'

    # 2. Targeted --dev on test_*_dev.py pre-validates and runs ONLY that file without not-dev exclusion or gate locks.
    dev_file_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_feature_dev.py'],
    )
    gate.configure_suites(dev_file_args, source=source)
    assert (dev_file_args.cargo, dev_file_args.scripts, dev_file_args.mcq) == (False, True, False)
    assert gate.required_peerswarm_locks(dev_file_args) == []
    res_dev = gate.scripts(source, root, dev_file_args, dict(env))
    assert res_dev['status'] == 'pass' and res_dev['dev'] is True
    collect_args1 = calls[2][calls[2].index('pytest') + 1:]
    assert '--collect-only' in collect_args1 and '-m' not in collect_args1
    assert collect_args1[-1] == 'scripts/tests/test_feature_dev.py'
    pytest_args1 = calls[3][calls[3].index('pytest') + 1:]
    assert '-m' not in pytest_args1
    assert f'--ignore-glob={gate.DEV_PY_IGNORE_GLOB}' not in pytest_args1
    assert pytest_args1[-1] == 'scripts/tests/test_feature_dev.py'

    # 3. Targeted --dev on a regular file pre-validates and runs with -m dev.
    dev_mark_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_regular.py::test_ok'],
    )
    gate.configure_suites(dev_mark_args, source=source)
    assert gate.scripts(source, root, dev_mark_args, dict(env))['status'] == 'pass'
    collect_args2 = calls[4][calls[4].index('pytest') + 1:]
    assert '--collect-only' in collect_args2 and collect_args2[collect_args2.index('-m') + 1] == 'dev'
    assert collect_args2[-1] == 'scripts/tests/test_regular.py::test_ok'
    pytest_args2 = calls[5][calls[5].index('pytest') + 1:]
    assert pytest_args2[pytest_args2.index('-m') + 1] == 'dev'
    assert pytest_args2[-1] == 'scripts/tests/test_regular.py::test_ok'

    # 4. Standard MCQ passes -m "not dev" and excludes *_dev.py (then collect-only checks *_dev.py);
    # targeted --dev MCQ pre-validates and runs ONLY the dev file.
    image, toolchain = 'sha256:' + 'a' * 64, 'b' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    monkeypatch.setattr(gate, 'pytest_ids', lambda *a, **kw: ([], {}, True))
    mcq_cmds = []

    def fake_mcq_run(cmd, log, env, cwd, timeout, **kw):
        mcq_cmds.append(cmd)
        if '--collect-only' in cmd:
            log.write_text('quantization/tests/test_mcq_heavy_dev.py::test_heavy\n\n1 test collected in 0.01s\n')
        else:
            log.write_text('2 passed in 1.00s\n')
        return 0, 1.0

    real_run = subprocess.run
    monkeypatch.setattr(gate, 'run_logged', fake_mcq_run)
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))
    std_mcq = gate.mcq(source, root, ARGS, {})
    assert std_mcq['status'] == 'pass'
    mcq_pytest0 = mcq_cmds[0][mcq_cmds[0].index('pytest') + 1:]
    assert mcq_pytest0[mcq_pytest0.index('-m') + 1] == 'not dev'
    assert mcq_pytest0[-1] == 'quantization/tests/test_mcq_std.py'
    assert 'quantization/tests/test_mcq_heavy_dev.py' not in mcq_pytest0
    mcq_dev_collect0 = mcq_cmds[1][mcq_cmds[1].index('pytest') + 1:]
    assert '--collect-only' in mcq_dev_collect0 and '-m' not in mcq_dev_collect0
    assert mcq_dev_collect0[-1] == 'quantization/tests/test_mcq_heavy_dev.py'

    dev_mcq_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['quantization/tests/test_mcq_heavy_dev.py'],
    )
    gate.configure_suites(dev_mcq_args, source=source)
    assert (dev_mcq_args.cargo, dev_mcq_args.scripts, dev_mcq_args.mcq) == (False, False, True)
    assert gate.required_peerswarm_locks(dev_mcq_args) == []
    dev_mcq = gate.mcq(source, root, dev_mcq_args, {})
    assert dev_mcq['status'] == 'pass' and dev_mcq['dev'] is True
    mcq_collect = mcq_cmds[2][mcq_cmds[2].index('pytest') + 1:]
    assert '--collect-only' in mcq_collect and '-m' not in mcq_collect
    assert mcq_collect[-1] == 'quantization/tests/test_mcq_heavy_dev.py'
    mcq_pytest1 = mcq_cmds[3][mcq_cmds[3].index('pytest') + 1:]
    assert '-m' not in mcq_pytest1
    assert mcq_pytest1[-1] == 'quantization/tests/test_mcq_heavy_dev.py'


def test_dev_tier_python_and_mcq_per_target_validation_and_mcq_collect_marker(tmp_path, monkeypatch):
    """Per-target validation fails closed when a valid --dev target is paired with an empty/non-dev target
    for both standard Python and MCQ, and MCQ collect-only passes the active -m marker filter."""
    source = tmp_path / 'source'
    (source / 'scripts/tests').mkdir(parents=True)
    (source / 'quantization/tests').mkdir(parents=True)
    (source / 'scripts/tests/conftest.py').write_text((ROOT / 'python/tests/conftest.py').read_text(encoding='utf-8'))
    (source / 'scripts/tests/test_marked_cases.py').write_text(
        'import pytest\n'
        'def test_unmarked(): assert True\n'
        '@pytest.mark.dev\n'
        'def test_marked_dev(): assert True\n'
    )
    (source / 'scripts/tests/test_regular_only.py').write_text('def test_only_std(): assert True\n')
    (source / 'scripts/tests/test_dedicated_dev.py').write_text('def test_dedicated(): assert True\n')
    (source / 'scripts/tests/test_empty_dev.py').write_text('# intentionally empty dev file\n')
    (source / 'quantization/tests/test_mcq_marked_cases.py').write_text(
        'import pytest\n'
        '@pytest.mark.dev\n'
        'def test_mcq_marked_dev(): assert True\n'
    )
    (source / 'quantization/tests/test_mcq_regular_only.py').write_text('def test_mcq_std_only(): assert True\n')
    (source / 'quantization/tests/test_mcq_dedicated_dev.py').write_text('def test_mcq_dedicated(): assert True\n')
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)

    def fresh_gate(label):
        r = tmp_path / f'gate-{label}'
        (r / 'logs').mkdir(parents=True)
        (r / 'tmp').mkdir(parents=True)
        return r, {**gate.child_env(), 'TMPDIR': str(r / 'tmp')}

    # --- Standard Python (real pytest end-to-end via gate.scripts) ---
    monkeypatch.setattr(gate, 'python_for', lambda s: Path(sys.executable))

    # 1. Valid marker target + non-dev target fails closed naming the offending target.
    root, env = fresh_gate('py-pair')
    pair_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_marked_cases.py', 'scripts/tests/test_regular_only.py'],
    )
    gate.configure_suites(pair_args, source=source)
    assert all(entry['marker_only'] for entry in pair_args.dev_script_targets)
    pair_res = gate.scripts(source, root, pair_args, dict(env))
    assert pair_res['status'] == 'failed' and pair_res['dev'] is True
    assert 'no dev tests matched' in pair_res['error']
    assert 'scripts/tests/test_regular_only.py' in pair_res['error']

    # 2. Valid *_dev.py target + non-dev regular target fails closed naming the non-dev target.
    root, env = fresh_gate('py-mixed-fail')
    mixed_fail_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_dedicated_dev.py', 'scripts/tests/test_regular_only.py'],
    )
    gate.configure_suites(mixed_fail_args, source=source)
    mixed_fail_res = gate.scripts(source, root, mixed_fail_args, dict(env))
    assert mixed_fail_res['status'] == 'failed'
    assert 'scripts/tests/test_regular_only.py' in mixed_fail_res['error']

    # 2b. Valid *_dev.py target + empty *_dev.py target fails closed naming the empty file.
    root, env = fresh_gate('py-empty-dev')
    empty_dev_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_dedicated_dev.py', 'scripts/tests/test_empty_dev.py'],
    )
    gate.configure_suites(empty_dev_args, source=source)
    empty_dev_res = gate.scripts(source, root, empty_dev_args, dict(env))
    assert empty_dev_res['status'] == 'failed'
    assert 'scripts/tests/test_empty_dev.py' in empty_dev_res['error']

    # 3. Valid marked node + unmarked node in the same file fails closed naming the unmarked node.
    root, env = fresh_gate('py-node-fail')
    node_fail_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_marked_cases.py::test_marked_dev', 'scripts/tests/test_marked_cases.py::test_unmarked'],
    )
    gate.configure_suites(node_fail_args, source=source)
    node_fail_res = gate.scripts(source, root, node_fail_args, dict(env))
    assert node_fail_res['status'] == 'failed'
    assert 'scripts/tests/test_marked_cases.py::test_unmarked' in node_fail_res['error']

    # 4. Valid *_dev.py + valid @pytest.mark.dev regular file run in separate marker groups and both pass.
    root, env = fresh_gate('py-mixed-ok')
    mixed_ok_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['scripts/tests/test_dedicated_dev.py', 'scripts/tests/test_marked_cases.py'],
    )
    gate.configure_suites(mixed_ok_args, source=source)
    assert [e['marker_only'] for e in mixed_ok_args.dev_script_targets] == [False, True]
    mixed_ok_res = gate.scripts(source, root, mixed_ok_args, dict(env))
    assert mixed_ok_res['status'] == 'pass' and mixed_ok_res['dev'] is True and mixed_ok_res['passed'] == 2

    # --- MCQ (--collect-only -m dev pre-validation, pair fail-closed, and failure recollection) ---
    root, _ = fresh_gate('mcq')
    image, toolchain = 'sha256:' + 'e' * 64, 'f' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    real_run = subprocess.run
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))

    # 5. MCQ valid marker target + non-dev marker target fails closed BEFORE running tests, and collect-only passes -m dev.
    mcq_seen = []

    def fake_mcq_pair(cmd, log, env_, cwd, timeout, **kw):
        mcq_seen.append(cmd)
        assert '--collect-only' in cmd, 'must fail during pre-validation without executing MCQ tests'
        pytest_part = cmd[cmd.index('pytest') + 1:]
        assert pytest_part[pytest_part.index('-m') + 1] == 'dev'
        target = cmd[-1]
        if target == 'quantization/tests/test_mcq_marked_cases.py':
            log.write_text('quantization/tests/test_mcq_marked_cases.py::test_mcq_marked_dev\n\n1 test collected in 0.01s\n')
            return 0, 0.5
        log.write_text('\nno tests collected (1 deselected) in 0.01s\n')
        return 5, 0.5

    monkeypatch.setattr(gate, 'run_logged', fake_mcq_pair)
    mcq_pair_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['quantization/tests/test_mcq_marked_cases.py', 'quantization/tests/test_mcq_regular_only.py'],
    )
    gate.configure_suites(mcq_pair_args, source=source)
    assert all(entry['marker_only'] for entry in mcq_pair_args.dev_mcq_targets)
    mcq_pair_res = gate.mcq(source, root, mcq_pair_args, {})
    assert mcq_pair_res['status'] == 'failed' and mcq_pair_res['dev'] is True
    assert 'no dev tests matched' in mcq_pair_res['error']
    assert 'quantization/tests/test_mcq_regular_only.py' in mcq_pair_res['error']
    assert len(mcq_seen) == 2

    # 6. Failing marker-only MCQ --dev test passes `-m dev` in BOTH pre-validation and failure recollection collect-only.
    mcq_fail_seen = []
    fail_id = 'quantization/tests/test_mcq_marked_cases.py::test_mcq_marked_dev'

    def fake_mcq_fail(cmd, log, env_, cwd, timeout, **kw):
        mcq_fail_seen.append(cmd)
        pytest_part = cmd[cmd.index('pytest') + 1:]
        assert pytest_part[pytest_part.index('-m') + 1] == 'dev'
        if '--collect-only' in pytest_part:
            log.write_text(f'{fail_id}\n\n1/2 tests collected (1 deselected) in 0.01s\n')
            return 0, 0.5
        log.write_text(f'FAILED {fail_id} - boom\n1 failed, 1 passed in 0.50s\n')
        return 1, 0.5

    monkeypatch.setattr(gate, 'run_logged', fake_mcq_fail)
    mcq_fail_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['quantization/tests/test_mcq_marked_cases.py'],
    )
    gate.configure_suites(mcq_fail_args, source=source)
    assert mcq_fail_args.dev_mcq_targets[0]['marker_only'] is True
    mcq_fail_res = gate.mcq(source, root, mcq_fail_args, {})
    assert mcq_fail_res['status'] == 'failed' and mcq_fail_res['failing'] == [fail_id]
    assert mcq_fail_res['ids_certain'] is True
    # 3 container calls: pre-validation (--collect-only -m dev), run (-rs -m dev), failure recollection (--collect-only -m dev).
    assert len(mcq_fail_seen) == 3
    assert '--collect-only' in mcq_fail_seen[0] and '--collect-only' not in mcq_fail_seen[1] and '--collect-only' in mcq_fail_seen[2]

    # 7. Mixed MCQ (*_dev.py + @pytest.mark.dev file) pre-validates and runs each group with its own marker args.
    mcq_mixed_seen = []

    def fake_mcq_mixed(cmd, log, env_, cwd, timeout, **kw):
        mcq_mixed_seen.append(cmd)
        if '--collect-only' in cmd:
            log.write_text(f'{cmd[-1]}::test_case\n\n1 test collected in 0.01s\n')
        else:
            log.write_text('1 passed in 0.50s\n')
        return 0, 0.5

    monkeypatch.setattr(gate, 'run_logged', fake_mcq_mixed)
    mcq_mixed_args = SimpleNamespace(
        **vars(ARGS), cargo=None, scripts=None, mcq=False, benches=False, full=False, slow=False, base=None,
        dev=['quantization/tests/test_mcq_dedicated_dev.py', 'quantization/tests/test_mcq_marked_cases.py'],
    )
    gate.configure_suites(mcq_mixed_args, source=source)
    assert [e['marker_only'] for e in mcq_mixed_args.dev_mcq_targets] == [False, True]
    mcq_mixed_res = gate.mcq(source, root, mcq_mixed_args, {})
    assert mcq_mixed_res['status'] == 'pass' and mcq_mixed_res['dev'] is True and mcq_mixed_res['passed'] == 2
    assert len(mcq_mixed_seen) == 4
    c0, c1, r0, r1 = [cmd[cmd.index('pytest') + 1:] for cmd in mcq_mixed_seen]
    assert '--collect-only' in c0 and '-m' not in c0 and c0[-1] == 'quantization/tests/test_mcq_dedicated_dev.py'
    assert '--collect-only' in c1 and c1[c1.index('-m') + 1] == 'dev' and c1[-1] == 'quantization/tests/test_mcq_marked_cases.py'
    assert '--collect-only' not in r0 and '-m' not in r0 and r0[-1] == 'quantization/tests/test_mcq_dedicated_dev.py'
    assert '--collect-only' not in r1 and r1[r1.index('-m') + 1] == 'dev' and r1[-1] == 'quantization/tests/test_mcq_marked_cases.py'


def test_real_pytest_dev_marker_and_dev_file_isolation_zero_warnings(tmp_path):
    """Real pytest with registered `dev` marker excludes *_dev.py and @pytest.mark.dev by default with zero warnings."""
    suite = tmp_path / 'suite'
    suite.mkdir()
    (suite / 'conftest.py').write_text((ROOT / 'python/tests/conftest.py').read_text(encoding='utf-8'))
    (suite / 'test_std.py').write_text(
        'import pytest\n'
        'def test_fast(): assert True\n'
        '@pytest.mark.dev\n'
        'def test_marked_dev(): assert True\n'
    )
    (suite / 'test_matrix_dev.py').write_text('def test_exhaustive(): assert True\n')
    # Standard gate invocation: runs only test_fast (1 passed, 1 deselected), zero PytestUnknownMarkWarning.
    std = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--rootdir', str(suite),
         '-W', 'error::pytest.PytestUnknownMarkWarning', '-m', 'not dev',
         f'--ignore-glob={gate.DEV_PY_IGNORE_GLOB}', str(suite)],
        capture_output=True, text=True, timeout=30,
    )
    assert std.returncode == 0, std.stdout + std.stderr
    assert '1 passed' in std.stdout and '1 deselected' in std.stdout
    # Targeted dev file invocation: runs only test_exhaustive with zero warnings.
    dev_file = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '--rootdir', str(suite),
         '-W', 'error::pytest.PytestUnknownMarkWarning', str(suite / 'test_matrix_dev.py')],
        capture_output=True, text=True, timeout=30,
    )
    assert dev_file.returncode == 0, dev_file.stdout + dev_file.stderr
    assert '1 passed' in dev_file.stdout
    # Verify real repo conftest files register the `dev` marker cleanly.
    for test_dir in ('scripts/tests', 'python/tests', 'quantization/tests'):
        markers = subprocess.run(
            [sys.executable, '-m', 'pytest', '--markers', '-p', 'no:cacheprovider', '--rootdir', str(ROOT),
             str(ROOT / test_dir)],
            capture_output=True, text=True, timeout=30,
        )
        assert markers.returncode == 0, markers.stdout + markers.stderr
        assert '@pytest.mark.dev:' in markers.stdout, f'missing dev marker registration in {test_dir}'


def test_standard_scripts_and_mcq_collect_only_dev_files_and_fail_on_broken_import(tmp_path, monkeypatch):
    """Standard `scripts` and `mcq` gate lanes run `--collect-only -q` over `*_dev.py` files without
    executing them, and fail closed naming the broken dev module when a helper rename breaks an import."""
    source = tmp_path / 'source'
    (source / 'scripts/tests').mkdir(parents=True)
    (source / 'python/tests').mkdir(parents=True)
    (source / 'quantization/tests').mkdir(parents=True)
    (source / 'scripts/tests/conftest.py').write_text((ROOT / 'python/tests/conftest.py').read_text(encoding='utf-8'))
    (source / 'scripts/tests/test_std_mod.py').write_text(
        'HELPER_VALUE = 42\n'
        'def test_std_ok(): assert HELPER_VALUE == 42\n'
    )
    (source / 'python/tests/test_py_dev.py').write_text(
        'import sys\n'
        'from pathlib import Path\n'
        'sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/tests"))\n'
        'from test_std_mod import HELPER_VALUE\n'
        'def test_never_executes_in_standard_gate():\n'
        '    assert False, "dev body must not run during standard --collect-only"\n'
    )
    (source / 'quantization/tests/test_mcq_std.py').write_text('def test_std(): assert True\n')
    (source / 'quantization/tests/test_mcq_ok_dev.py').write_text('def test_ok(): assert True\n')
    (source / 'quantization/tests/test_mcq_broken_dev.py').write_text('from nonexistent_helper import missing\n')
    subprocess.run(['git', 'init', '-q', str(source)], check=True)
    subprocess.run(['git', '-C', str(source), 'add', '.'], check=True)

    def fresh_gate(label):
        r = tmp_path / f'gate-{label}'
        (r / 'logs').mkdir(parents=True)
        (r / 'tmp').mkdir(parents=True)
        return r, {**gate.child_env(), 'TMPDIR': str(r / 'tmp')}

    # 1. Real pytest via gate.scripts: valid *_dev.py collects cleanly without running its failing body.
    monkeypatch.setattr(gate, 'python_for', lambda s: Path(sys.executable))
    root, env = fresh_gate('scripts-ok')
    std_args = SimpleNamespace(**{**vars(ARGS), 'pytest_target': gate.DEFAULT_PYTEST_TARGET, 'mcq': True, 'pytest_jobs': 1})
    ok_res = gate.scripts(source, root, std_args, dict(env))
    assert ok_res['status'] == 'pass', ok_res
    assert ok_res['passed'] == 1 and ok_res['failed'] == 0

    # 2. Renaming HELPER_VALUE breaks python/tests/test_py_dev.py import: standard scripts gate fails closed.
    (source / 'scripts/tests/test_std_mod.py').write_text(
        'RENAMED_HELPER = 42\n'
        'def test_std_ok(): assert RENAMED_HELPER == 42\n'
    )
    root, env = fresh_gate('scripts-broken')
    broken_res = gate.scripts(source, root, std_args, dict(env))
    assert broken_res['status'] == 'failed', broken_res
    assert broken_res['passed'] == 1 and broken_res['failed'] >= 1
    assert broken_res['failing'] == ['python/tests/test_py_dev.py']
    assert broken_res['ids_certain'] is True
    assert 'dev-tier collect-only failed' in broken_res['error']
    assert 'python/tests/test_py_dev.py' in broken_res['error']
    assert any(path.endswith('pytest-dev-collect-check.log') for path in broken_res.get('logs', ()))

    # 3. Standard MCQ lane collects quantization/tests/*_dev.py and fails closed on collection error.
    root, _ = fresh_gate('mcq-broken')
    image, toolchain = 'sha256:' + 'c' * 64, 'd' * 16
    monkeypatch.setattr(gate, 'mcq_image', lambda *a: (image, toolchain))
    real_run = subprocess.run
    monkeypatch.setattr(gate.subprocess, 'run', lambda cmd, **kw:
                        SimpleNamespace(returncode=1, stderr='No such container')
                        if cmd[0] == 'docker' else real_run(cmd, **kw))
    mcq_seen = []

    def fake_mcq_collect_fail(cmd, log, env_, cwd, timeout, **kw):
        mcq_seen.append(cmd)
        if '--collect-only' in cmd:
            log.write_text(
                'quantization/tests/test_mcq_ok_dev.py::test_ok\n'
                'ERROR quantization/tests/test_mcq_broken_dev.py\n'
                '1 test collected, 1 error in 0.25s\n'
            )
            return 2, 0.25
        log.write_text('1 passed in 0.50s\n')
        return 0, 0.50

    monkeypatch.setattr(gate, 'run_logged', fake_mcq_collect_fail)
    mcq_res = gate.mcq(source, root, ARGS, {})
    assert mcq_res['status'] == 'failed', mcq_res
    assert mcq_res['passed'] == 1 and mcq_res['failed'] == 1
    assert mcq_res['failing'] == ['quantization/tests/test_mcq_broken_dev.py']
    assert mcq_res['ids_certain'] is True
    assert 'dev-tier collect-only failed' in mcq_res['error']
    assert 'quantization/tests/test_mcq_broken_dev.py' in mcq_res['error']
    assert len(mcq_seen) == 2
    run_args = mcq_seen[0][mcq_seen[0].index('pytest') + 1:]
    collect_args = mcq_seen[1][mcq_seen[1].index('pytest') + 1:]
    assert run_args[run_args.index('-m') + 1] == 'not dev'
    assert '--collect-only' in collect_args and '-m' not in collect_args
    assert collect_args[-2:] == [
        'quantization/tests/test_mcq_broken_dev.py',
        'quantization/tests/test_mcq_ok_dev.py',
    ]
