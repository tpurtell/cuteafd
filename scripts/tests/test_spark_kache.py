"""Exercise Spark WIP cache admission and the config used by the build."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tomllib

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT / 'scripts/build'
spec = importlib.util.spec_from_file_location('cache_plan', BUILD / 'build-cache-plan.py')
plan = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plan)


@pytest.fixture
def spark(tmp_path, monkeypatch, capsys):
    root = tmp_path / 'cache'
    nest = tmp_path / 'nest'
    nest.mkdir()
    source = Path(shutil.which('true'))
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    binary = root / 'tools/aarch64' / digest / 'kache'
    binary.parent.mkdir(parents=True)
    shutil.copy(source, binary)
    monkeypatch.setattr(plan, 'IMMUTABLE_SHA', digest)
    monkeypatch.setattr(plan, 'NEST', nest)
    monkeypatch.setattr(plan, 'nvme_cache', lambda path: None)
    monkeypatch.setattr(plan.filesystem, 'check_path', lambda path: None)
    monkeypatch.setenv('CUTEAFD_CACHE_ROOT', str(root))
    monkeypatch.setenv('CUTEAFD_KACHE', '1')
    monkeypatch.setenv('CUTEAFD_BUILD_CACHES', 'on')
    for key in ['CUTEAFD_KACHE_REMOTE', 'CUTEAFD_KACHE_CACHE_DIR']:
        monkeypatch.delenv(key, raising=False)
    findmnt = tmp_path / 'findmnt'
    findmnt.write_text('#!/bin/sh\necho fuse.sparknest\n')
    findmnt.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path) + ':' + os.environ['PATH'])

    def render(host='moa', arch='aarch64', wip=True, deferred=False):
        monkeypatch.setattr(plan.platform, 'node', lambda: host)
        monkeypatch.setattr(sys, 'argv', ['plan', '--build-root', str(tmp_path / 'build'),
                            '--container-home', '/wip/home', '--toolchain', 'abc', '--arch', arch]
                            + (['--spark-wip'] if wip else []))
        assert plan.main() == 0
        args = capsys.readouterr().out.splitlines()
        env = dict(args[i+1].split('=', 1) for i, arg in enumerate(args) if arg == '-e')
        mounts = [args[i+1] for i, arg in enumerate(args) if arg == '--mount']
        assert (f'io.cuteafd.kache-l2-deferred={digest}' in args) == deferred
        if env['CUTEAFD_KACHE_REMOTE']:
            assert env['CUTEAFD_KACHE_IMMUTABLE_SHA256'] == digest
            assert env['CUTEAFD_KACHE_REMOTE'] == '/opt/cuteafd-kache-remote'
            assert f'type=bind,src={binary},dst=/opt/cuteafd-kache,readonly' in mounts
            assert f'type=bind,src={nest},dst=/opt/cuteafd-kache-remote' in mounts
        else:
            assert not any('kache-remote' in m for m in mounts)
            assert 'CUTEAFD_KACHE_IMMUTABLE_SHA256' not in env
        if env['CUTEAFD_KACHE']:
            assert f'type=bind,src={root}/kache/{arch},dst=/opt/cuteafd-kache-cache/{arch}' in mounts
        return env
    return render, binary, nest


def test_spark_scope_and_overrides(spark, monkeypatch):
    render, _, nest = spark
    for host in ('ostrich', 'dodo', 'emu', 'kiwi', 'rhea', 'moa'):
        assert render(host)['CUTEAFD_KACHE_REMOTE']
    for host in ('kakapo', 'cassowary', 'custom'):
        assert not render(host)['CUTEAFD_KACHE_REMOTE']
    monkeypatch.setenv('CUTEAFD_KACHE_REMOTE', str(nest))
    assert render('kakapo')['CUTEAFD_KACHE_REMOTE']
    assert not render(wip=False)['CUTEAFD_KACHE_REMOTE']
    assert not render(arch='x86_64')['CUTEAFD_KACHE_REMOTE']
    for invalid in ['', str(nest.parent)]:
        monkeypatch.setenv('CUTEAFD_KACHE_REMOTE', invalid)
        assert not render()['CUTEAFD_KACHE_REMOTE']
    monkeypatch.delenv('CUTEAFD_KACHE_REMOTE')
    monkeypatch.setenv('CUTEAFD_BUILD_CACHES', 'off')
    assert not render()['CUTEAFD_KACHE_REMOTE']


def test_missing_or_untrusted_binary_and_wrong_mount_keep_l1(spark, monkeypatch, tmp_path):
    render, binary, _ = spark
    def local(deferred=False):
        env = render(deferred=deferred)
        assert env['CUTEAFD_KACHE'] and not env['CUTEAFD_KACHE_REMOTE']
    monkeypatch.setenv('CUTEAFD_KACHE', str(binary))
    assert render()['CUTEAFD_KACHE_REMOTE']
    link = tmp_path / 'link'
    link.symlink_to(binary)
    monkeypatch.setenv('CUTEAFD_KACHE', str(link))
    local()
    monkeypatch.setenv('CUTEAFD_KACHE', shutil.which('false'))
    local()
    monkeypatch.setenv('CUTEAFD_KACHE', '1')
    (tmp_path / 'findmnt').write_text('#!/bin/sh\necho ext4\n')
    local(deferred=True)
    (tmp_path / 'findmnt').write_text('#!/bin/sh\necho fuse.sparknest\n')
    binary.write_bytes(b'wrong')
    local()
    binary.unlink()
    local()


def test_wip_ignores_unpinned_remote(tmp_path):
    wrapper = shutil.which('true')
    remote = tmp_path / 'remote'
    subprocess.run(['bash', '-euc', 'source "$1"; cuteafd_kache_setup "$HOME/build"; '
                    'test "$CUTEAFD_KACHE_MODE" = enabled', 'bash', BUILD / 'compiler-cache.sh'],
                   check=True, env=dict(PATH=os.environ['PATH'], HOME=str(tmp_path),
                                        CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'local'),
                                        CUTEAFD_WIP_DEV_IMAGE_ID='image', CUTEAFD_KACHE=wrapper,
                                        CUTEAFD_KACHE_REMOTE=str(remote)))
    cfg = tomllib.loads((tmp_path / 'build/compiler-cache/config.toml').read_text())['cache']
    assert 'remote' not in cfg
    assert not remote.exists()


def test_container_rechecks_bind_and_disables_predictions(tmp_path):
    wrapper = tmp_path / 'kache'
    wrapper.write_text('#!/bin/sh\necho "$*" >>"$HOME/log"\n')
    wrapper.chmod(0o755)
    pin = hashlib.sha256(Path(wrapper).read_bytes()).hexdigest()
    remote = tmp_path / 'remote'
    remote.mkdir()
    env = dict(PATH=os.environ['PATH'], HOME=str(tmp_path), CUTEAFD_KACHE=str(wrapper),
               CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'local'), CUTEAFD_KACHE_REMOTE=str(remote),
               KACHE_INPUT_PREDICTIONS='1', KACHE_SOCKET_PATH='/unrelated')
    script = '''
set -euo pipefail
source "$1"
cuteafd_kache_setup "$HOME/build"
echo "$CUTEAFD_KACHE_MODE $KACHE_INPUT_PREDICTIONS ${KACHE_SOCKET_PATH:-none}"
'''
    for digest, expected in [('0'*64, 'disabled 1 /unrelated'), (pin, 'enabled 0 none')]:
        result = subprocess.run(['bash', '-c', script, 'bash', BUILD / 'compiler-cache.sh'],
                                env={**env, 'CUTEAFD_KACHE_IMMUTABLE_SHA256': digest},
                                text=True, capture_output=True, check=True)
        assert result.stdout.strip() == expected
    cfg = tomllib.loads((tmp_path / 'build/compiler-cache/config.toml').read_text())['cache']
    assert cfg['remote'] == dict(type='filesystem', path=str(remote), prefix='artifacts/' + os.uname().machine)
    assert cfg['input_predictions'] is cfg['prefetch_enabled'] is False
    assert cfg['ignore_env'] and not cfg['out_dir_alias']
    assert cfg['daemon_idle_timeout_secs'] == 120
    assert cfg['local_store'] == str(tmp_path / 'local' / os.uname().machine)
    assert cfg['runtime_dir'] == str(tmp_path / 'build/kache-run')
    assert not list(remote.iterdir())
    assert (tmp_path / 'log').read_text().splitlines() == ['--version', 'daemon start']


@pytest.mark.parametrize('remote', ['__unset__', '', '/mnt/sparknest/build-cache/kache'])
def test_wip_remote_shell_forwards_cache_policy(tmp_path, remote):
    # Run the SSH receiver up to the first image probe. Capture the real
    # build-caches.sh -> build-cache-plan.py arguments and environment.
    wip = (ROOT / 'wip.sh').read_text().split('ensure_remote_container() {', 1)[1]
    receiver = wip.split('mkdir -p "$root"\ncache_args=()', 1)[1].split('image_id="$(docker', 1)[0]
    script = '''
set -euo pipefail
root="$HOME"
uname() { echo aarch64; }
python3() {
  printf '%s\\n' "$@" "${CUTEAFD_KACHE_REMOTE-UNSET}" >&2
  printf '%s\\n' -e CUTEAFD_KACHE_IMMUTABLE_SHA256=abc
}
''' + receiver + 'echo "$l2"'
    args = ['ctr', 'img', '1', remote, '__unset__', str(ROOT), 'inst', 'build', 'fs',
            '0', 'on', 'abc', 'root', '__unset__', '0']
    result = subprocess.run(['bash', '-c', script, 'bash', *args], check=True,
                            env=dict(PATH=os.environ['PATH'], HOME=str(tmp_path),
                                     CUTEAFD_KACHE_REMOTE='stale'), text=True, capture_output=True)
    assert result.stderr.splitlines()[-4:] == ['--arch', 'aarch64', '--spark-wip',
                                               'UNSET' if remote == '__unset__' else remote]
    assert result.stdout.strip() == 'abc'


@pytest.mark.parametrize('readonly,activity', [
    (False, 'idle'), (True, 'idle'), (True, 'compile'),
    (True, 'daemon.sock'), (True, 'daemon-pr123.sock'),
])
def test_phase_drains_before_exit_and_keeps_original_status(tmp_path, readonly, activity, monkeypatch):
    wrapper = tmp_path / 'kache'
    wrapper.write_text('#!/bin/sh\necho "$*" >>"$HOME/log"\nif [ "$2" = stop ]; then exit 1; fi\n')
    wrapper.chmod(0o755)
    remote = Path('/sys') if readonly else tmp_path
    if readonly:
        assert not os.access(remote, os.W_OK)
    env = dict(PATH=os.environ['PATH'], HOME=str(tmp_path), CUTEAFD_KACHE=str(wrapper),
               CUTEAFD_KACHE_CACHE_DIR=str(tmp_path / 'local'), CUTEAFD_KACHE_REMOTE=str(remote),
               CUTEAFD_KACHE_IMMUTABLE_SHA256=hashlib.sha256(wrapper.read_bytes()).hexdigest())
    phase = (BUILD / 'build-wip-artifacts.sh').read_text()
    body = phase[phase.index('cuteafd_compiler_cache_setup "$build_dir"'):phase.index('# kache restores')]
    script = 'source "$1"\nbuild_dir="$HOME/build"\n' + body + 'test "$CUTEAFD_KACHE_MODE" = enabled\n'
    if activity.endswith('.sock'):
        runtime = tmp_path / 'build/kache-run'
        runtime.mkdir(parents=True)
        monkeypatch.chdir(runtime)  # Keep the AF_UNIX address short on deep worktrees.
        with socket.socket(socket.AF_UNIX) as sock:
            sock.bind(activity)
    if activity == 'compile':
        script += '"$RUSTC_WRAPPER" rustc test.rs\n'
    script += 'exit 17'
    result = subprocess.run(['bash', '-euc', script, 'bash', BUILD / 'compiler-cache.sh'],
                            env=env, text=True, capture_output=True)
    assert result.returncode == 17, result.stderr
    cfg = tomllib.loads((tmp_path / 'build/compiler-cache/config.toml').read_text())['cache']
    assert ('remote' not in cfg) == readonly
    calls = (tmp_path / 'log').read_text().splitlines()
    expected = ['--version'] + ([] if readonly else ['daemon start'])
    if activity == 'compile':
        expected.append('rustc test.rs')
    drain = not readonly or activity != 'idle'
    assert calls == expected + (['daemon stop'] if drain else [])
    assert ('did not confirm drain' in result.stderr) == drain
    assert ('L2 unavailable, keeping L1' in result.stderr) == readonly


@pytest.mark.parametrize('existing,running,pin,deferred,old_deferred,code', [
    ('abc', 'true', 'abc', '', '', 0),
    ('abc', 'true', '', 'abc', '', 0),  # running during transient outage
    ('abc', 'false', '', 'abc', '', 2),  # stopped, cannot mount safely
    ('old', 'true', '', 'abc', '', 2),
    ('abc', 'true', '', '', '', 2),  # explicit opt-out
    ('', 'true', 'abc', '', 'abc', 0),  # L1-only container created during outage
    ('', 'true', 'abc', '', 'old', 2),
])
def test_existing_l2_reuse(existing, running, pin, deferred, old_deferred, code):
    wip = (ROOT / 'wip.sh').read_text().split('ensure_remote_container() {', 1)[1]
    body = wip[wip.index('  existing_l2='):wip.index('  if [[ "$cpu_only" == 1 ]]; then')]
    script = '''
docker() {
  case "$*" in
    *State.Running*) echo "$running" ;;
    *kache-l2-deferred*) echo "$previous" ;;
    *kache-l2*) echo "$existing" ;;
    *) exit 99 ;;
  esac
}
''' + body
    result = subprocess.run(['bash', '-euc', script], text=True, capture_output=True,
                            env=dict(container='wip', existing=existing, running=running, l2=pin,
                                     deferred_l2=deferred, previous=old_deferred))
    assert result.returncode == code, result.stderr
    if code == 2:
        assert '--recreate' in result.stderr
        if running == 'false':
            assert 'SparkNest is unavailable' in result.stderr
            assert 'retry after recovery' in result.stderr
        else:
            assert 'L2 changed' in result.stderr
