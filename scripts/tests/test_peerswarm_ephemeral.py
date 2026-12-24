"""CPU-only fixture tests for job-generation labels and cap admission."""
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / 'scripts/lib/peerswarm-ephemeral.sh'
spec = importlib.util.spec_from_file_location('ephemeral_memory', ROOT / 'scripts/lib/peerswarm-ephemeral-memory.py')
mem = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mem)
GEN = 'a' * 32
WS = 'b' * 64
UNIT = f'peerswarm-cuteafd-test-r1-{GEN}.service'


def run_prepare(**overrides):
    env = {'PATH': '/usr/bin:/bin', 'PEERSWARM_JOB_GEN': GEN,
           'PEERSWARM_JOB_WORKSPACE': WS, 'PEERSWARM_JOB_UNIT': UNIT,
           'PEERSWARM_JOB_ID': '99', 'PEERSWARM_RESOURCE_TICKET': '45'}
    env.update(overrides)
    return subprocess.run(['bash', '-euc', 'source "$1"; peerswarm_ephemeral_prepare; '
                           'printf "%s\\n" "${DOCKER_HOST:-}" "${PEERSWARM_EPHEMERAL_ARGS[@]}"',
                           'test', str(LIB)], env=env, capture_output=True, text=True)


def test_precise_generation_tuple_and_ticket():
    out = run_prepare()
    assert out.returncode == 0, out.stderr
    assert out.stdout.splitlines() == ['unix:///var/run/docker.sock', '--restart=no',
        '--label', 'io.peerswarm.managed=ephemeral-job',
        '--label', f'io.peerswarm.workspace={WS}', '--label', 'io.peerswarm.job_id=99',
        '--label', f'io.peerswarm.unit={UNIT}', '--label', f'io.peerswarm.generation={GEN}',
        '--label', 'io.peerswarm.ticket_seq=45']


def test_legacy_generation_inert_even_with_nonlocal_context():
    out = run_prepare(PEERSWARM_JOB_GEN='', DOCKER_HOST='tcp://example.invalid:2375')
    assert out.returncode == 0 and out.stdout.splitlines() == ['tcp://example.invalid:2375']


@pytest.mark.parametrize('field,value', [('PEERSWARM_JOB_GEN','a'), ('PEERSWARM_JOB_WORKSPACE',''),
    ('PEERSWARM_JOB_ID','0'), ('PEERSWARM_JOB_UNIT','other-r1-'+'c'*32+'.service'),
    ('PEERSWARM_RESOURCE_TICKET','name'), ('DOCKER_CONTEXT','remote'),
    ('DOCKER_HOST','tcp://example.invalid:2375'), ('DOCKER_TLS_VERIFY','1')])
def test_invalid_identity_or_endpoint_fails_closed(field, value):
    assert run_prepare(**{field: value}).returncode == 2


def test_optional_ticket_for_unlocked_job():
    out = run_prepare(PEERSWARM_RESOURCE_TICKET='')
    assert out.returncode == 0 and 'ticket_seq' not in out.stdout


def test_cap_is_measured_and_tighter_explicit_preserved():
    text = 'MemTotal: 60000000 kB\nMemAvailable: 41943040 kB\n'
    assert mem.resolve_cap('', text) == 40*1024**3
    assert mem.resolve_cap('10.5g', text) == 11274289152
    with pytest.raises(ValueError, match='headroom'):
        mem.resolve_cap('41g', text)


@pytest.mark.parametrize('meminfo', ['', 'MemAvailable: -1 kB\n', 'MemAvailable: 42 MB\n',
    'MemAvailable: 41943040 kB\nMemAvailable: 8 kB\n', 'MemAvailable: 0 kB\n'])
def test_invalid_capacity_observation(meminfo):
    with pytest.raises(ValueError):
        mem.resolve_cap('', meminfo)


def test_only_ephemeral_wrappers_enroll_and_both_paths_share_args():
    dev = (ROOT/'scripts/build/cuteafd-dev.sh').read_text()
    assert dev.index('"${PEERSWARM_EPHEMERAL_ARGS[@]}"') < dev.index('if [[ -n "$cold_cache_dir" ]]')
    assert 'docker "${docker_args[@]}"' in dev and 'exec docker "${docker_args[@]}"' in dev
    suite = (ROOT/'scripts/dev/sparkinfer-suite').read_text()
    assert '"${PEERSWARM_EPHEMERAL_ARGS[@]}" --memory' in suite
    build = (ROOT/'build.sh').read_text()
    assert '"${PEERSWARM_EPHEMERAL_ARGS[@]}"' in build
    for path in ['wip.sh', 'scripts/launch/run-family.sh']:
        assert 'peerswarm_ephemeral_prepare' not in (ROOT/path).read_text()


def test_admission_precedes_dispatch_and_refuses_unknown(tmp_path):
    cli = tmp_path / 'fake'
    cli.write_text('#!/bin/bash\n[[ "$*" == "--root /root resource ephemeral-admit --cap 9000000 --auto" ]] || exit 1\nprintf "8000000 /work/cid file\\n"\n')
    cli.chmod(0o700)
    env = {'PATH': '/usr/bin:/bin', 'PEERSWARM_JOB_GEN': GEN,
           'PEERSWARM_EPHEMERAL_CLI': str(cli), 'PEERSWARM_ROOT': '/root'}
    cmd = ['bash', '-euc', 'source "$1"; peerswarm_ephemeral_admit 9000000 "$2"; '
           'printf "%s\\n" "$PEERSWARM_ADMITTED_CAP" "${PEERSWARM_RECEIPT_ARGS[@]}"', 'test', str(LIB)]
    ok = subprocess.run(cmd+[''], env=env, capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.splitlines() == ['8000000', '--cidfile', '/work/cid file']
    denied = subprocess.run(cmd+['9m'], env=env, capture_output=True, text=True)
    assert denied.returncode == 2 and denied.stdout == ''


def test_remote_attempt_is_durable_before_cid(tmp_path):
    parent = tmp_path / 'unit.exit.launches'
    parent.mkdir()
    env = {'PATH': '/usr/bin:/bin', 'PEERSWARM_JOB_GEN': GEN,
           'PEERSWARM_EPHEMERAL_REMOTE': str(parent), 'PEERSWARM_REMOTE_EXIT': str(tmp_path/'unit.exit')}
    cmd = ['bash', '-euc', 'source "$1"; peerswarm_ephemeral_admit 9000000; '
           'printf "%s\\n" "${PEERSWARM_RECEIPT_ARGS[1]}"', 'test', str(LIB)]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    cid = Path(out.stdout.strip())
    assert cid.parent.parent == parent and cid.parent.is_dir() and not cid.exists()


def test_partial_rollout_preserves_labels_and_blocks_old_callers():
    identity = {'PEERSWARM_JOB_GEN': GEN, 'PEERSWARM_JOB_WORKSPACE': 'v2:'+WS,
                'PEERSWARM_JOB_UNIT': UNIT, 'PEERSWARM_JOB_ID': '99', 'PATH': '/usr/bin:/bin'}
    cli = {'PEERSWARM_EPHEMERAL_CLI': '/opt/peerswarm'}
    # An older script calling the new library without declaring admission.
    assert run_prepare(**identity, **cli).returncode == 2
    cmd = ['bash', '-euc', 'source "$1"; peerswarm_ephemeral_prepare v2; '
           'printf "%s\\n" "${PEERSWARM_EPHEMERAL_ARGS[@]}"', 'test', str(LIB)]
    def prepare(**env):
        return subprocess.run(cmd, env={**identity, **env}, capture_output=True, text=True)
    assert prepare().returncode == 2
    assert prepare(PEERSWARM_JOB_WORKSPACE='v3:'+WS, **cli).returncode == 2
    assert prepare(PEERSWARM_EPHEMERAL_REMOTE='/other.launches',
                   PEERSWARM_REMOTE_EXIT='/other').returncode == 2
    remote_exit = '/job/'+UNIT.removesuffix('.service')+'.exit'
    remote = prepare(PEERSWARM_EPHEMERAL_REMOTE=remote_exit+'.launches',
                     PEERSWARM_REMOTE_EXIT=remote_exit)
    for out in (prepare(PEERSWARM_JOB_WORKSPACE=WS), prepare(**cli), remote):
        assert out.returncode == 0, out.stderr
        assert 'io.peerswarm.workspace='+WS in out.stdout.splitlines()
        assert 'v2:' not in out.stdout


def _expected_host_default_cap(meminfo=Path('/proc/meminfo')):
    try:
        totals = re.findall(r'^MemTotal:\s+([0-9]+)\s+kB\s*$', meminfo.read_text(), re.M)
    except OSError:
        return '24g'
    if len(totals) == 1 and re.fullmatch(r'[1-9][0-9]{0,15}', totals[0]):
        half_bytes = int(totals[0]) * 512
        if half_bytes < 24 * 1024**3:
            return str(max(6 * 1024**2, half_bytes))
    return '24g'


@pytest.mark.parametrize('requested,expected', [
    ('', '24g'),
    ('16g', '16g'),
    ('48g', '48g'),
    ('72g', '72g'),
    ('16G', '16G'),
    ('6m', '6m'),
    ('512M', '512M'),
    ('6144k', '6144k'),
    ('6144K', '6144K'),
    ('6291456', '6291456'),
    ('6291456b', '6291456b'),
    ('6291456B', '6291456B'),
])
def test_unmanaged_memory_helper_accepts_default_and_valid_caps(tmp_path, requested, expected):
    # Caller-exported CUTEAFD_CONTAINER_MEMORY_DEFAULT must be overwritten on source.
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text('MemTotal: 192730508 kB\n')
    env = {'PATH': '/usr/bin:/bin', 'CUTEAFD_CONTAINER_MEMORY_DEFAULT': '0'}
    out = subprocess.run(
        ['bash', '-euc', 'source "$1"; cuteafd_unmanaged_container_memory "$2" "$3"',
         'test', str(LIB), requested, str(meminfo)],
        env=env, capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == expected


@pytest.mark.parametrize('meminfo_text,expected', [
    ('MemTotal: 192730508 kB\n', '24g'),
    ('MemTotal: 50331648 kB\n', '24g'),
    ('MemTotal: 50331646 kB\n', str(24 * 1024**3 - 1024)),
    ('MemTotal: 16777216 kB\n', str(8 * 1024**3)),
    ('MemTotal: 16777216 kB', str(8 * 1024**3)),  # no trailing newline
    ('MemTotal: 16777217 kB\n', str(8 * 1024**3 + 512)),
    ('MemTotal: 8192 kB\n', str(6 * 1024**2)),  # clamped >= 6 MiB
    ('', '24g'),
    ('MemTotal: 16777216 kB\nMemTotal: 16777216 kB\n', '24g'),
    ('MemTotal: 0 kB\n', '24g'),
    ('MemTotal: 08192 kB\n', '24g'),
])
def test_unmanaged_memory_helper_scales_with_host_memtotal(tmp_path, meminfo_text, expected):
    meminfo = tmp_path / 'meminfo'
    meminfo.write_text(meminfo_text)
    out = subprocess.run(
        ['bash', '-euc', 'source "$1"; cuteafd_unmanaged_container_memory "" "$2"',
         'test', str(LIB), str(meminfo)],
        env={'PATH': '/usr/bin:/bin'}, capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == expected


def test_unmanaged_memory_helper_meminfo_fallback_and_explicit_override_on_small_host(tmp_path):
    # Missing or directory meminfo falls back to 24g.
    for path in (tmp_path / 'missing', tmp_path):
        out = subprocess.run(
            ['bash', '-euc', 'source "$1"; cuteafd_unmanaged_container_memory "" "$2"',
             'test', str(LIB), str(path)],
            env={'PATH': '/usr/bin:/bin'}, capture_output=True, text=True,
        )
        assert out.returncode == 0 and out.stdout.strip() == '24g'
    # Explicit CUTEAFD_DEV_MEMORY is preserved verbatim even on a small-RAM host.
    small = tmp_path / 'small-meminfo'
    small.write_text('MemTotal: 16777216 kB\n')
    out = subprocess.run(
        ['bash', '-euc', 'source "$1"; cuteafd_unmanaged_container_memory "16g" "$2"',
         'test', str(LIB), str(small)],
        env={'PATH': '/usr/bin:/bin'}, capture_output=True, text=True,
    )
    assert out.returncode == 0 and out.stdout.strip() == '16g'


@pytest.mark.parametrize('bad', [
    '0', '0g', '00g', '-16g', '5m', '6143k', '6291455', '16', '16gb', '10.5g',
    'max', 'unlimited', ' 16g', '16g --privileged', '1' + '0' * 18, '9999999999g',
])
def test_unmanaged_memory_helper_refuses_zero_and_malformed_caps(bad):
    out = subprocess.run(
        ['bash', '-euc', 'source "$1"; cuteafd_unmanaged_container_memory "$2"', 'test', str(LIB), bad],
        env={'PATH': '/usr/bin:/bin'}, capture_output=True, text=True,
    )
    assert out.returncode == 2
    assert out.stdout == ''
    assert 'CUTEAFD_DEV_MEMORY' in out.stderr


def _make_cuteafd_dev_fixture(tmp_path):
    repo = tmp_path / 'repo'
    for relative in ('scripts/build/cuteafd-dev.sh', 'scripts/lib/peerswarm-ephemeral.sh'):
        dst = repo / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, dst)
    (repo / 'scripts/lib/release-common.sh').write_text('release_ensure_dev_image() { :; }\n')
    (repo / 'scripts/lib/peerswarm.sh').write_text(
        'cuteafd_cache_root() { printf "%s/cache\\n" "$HOME"; }\n'
        'peerswarm_repo_root() { printf "%s\\n" "$HOME"; }\n'
    )
    (repo / 'scripts/build/compiler-cache.sh').write_text('')
    (repo / 'scripts/build/build-caches.sh').write_text(
        'cuteafd_build_cache_defaults() { :; }\n'
        'cuteafd_build_cache_docker_args() {\n'
        '  if [[ "${CUTEAFD_BUILD_CACHES:-on}" == off ]]; then\n'
        '    local cold="$1/cache/cold-$$"\n'
        '    mkdir -p "$cold/x"\n'
        '    printf "%s\\n" "--mount" "type=bind,src=$cold/x,dst=/tmp/cold"\n'
        '  else\n'
        '    printf "%s\\n" "-e" "CUTEAFD_FIXTURE_CACHE=1"\n'
        '  fi\n'
        '}\n'
    )
    fakebin = tmp_path / 'bin'
    fakebin.mkdir()
    py = fakebin / 'python3'
    py.write_text(f'#!{sys.executable}\n' + '''
import importlib.util, os, sys
from pathlib import Path
name = Path(sys.argv[1]).name
args = sys.argv[2:]
if name == "peerswarm-ephemeral-memory.py":
    spec = importlib.util.spec_from_file_location("m", Path(os.environ["ORIGINAL"]) / "scripts/lib/peerswarm-ephemeral-memory.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    try:
        print(m.resolve_cap(args[0], "MemAvailable: 67108864 kB\\n"))
    except ValueError as err:
        print(err, file=sys.stderr)
        sys.exit(2)
elif name in ("verify-sparkinfer-source.py", "assert-build-filesystem.py"):
    pass
elif name == "dev-toolchain.py":
    print("fixture-toolchain")
else:
    raise AssertionError(name)
''')
    docker = fakebin / 'docker'
    docker.write_text(f'#!{sys.executable}\n' + '''
import json, os, sys
args = sys.argv[1:]
with open(os.environ["DOCKER_CALLS"], "a") as out:
    out.write(json.dumps(args) + "\\n")
if args[:2] == ["image", "inspect"]:
    print("sha256:fixture")
elif args[0] != "run":
    raise AssertionError(args)
''')
    for tool in (py, docker):
        tool.chmod(0o755)
    base_env = {
        'PATH': f'{fakebin}:/usr/bin:/bin',
        'HOME': str(tmp_path),
        'DOCKER_CALLS': str(tmp_path / 'docker.jsonl'),
        'ORIGINAL': str(ROOT),
    }
    return repo, base_env


def _docker_run_calls(tmp_path):
    log = tmp_path / 'docker.jsonl'
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if json.loads(line)[0] == 'run']


@pytest.mark.parametrize('extra_env,expected_cap', [
    ({}, None),
    ({'CUTEAFD_DEV_MEMORY': '16g'}, '16g'),
    ({'CUTEAFD_DEV_MEMORY': '48g'}, '48g'),
    ({'CUTEAFD_BUILD_CACHES': 'off'}, None),
])
def test_cuteafd_dev_unmanaged_memory_cap_default_and_override(tmp_path, extra_env, expected_cap):
    repo, env = _make_cuteafd_dev_fixture(tmp_path)
    res = subprocess.run(
        ['bash', str(repo / 'scripts/build/cuteafd-dev.sh'), 'cpu', '--', 'true'],
        env={**env, **extra_env}, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    runs = _docker_run_calls(tmp_path)
    assert len(runs) == 1
    argv = runs[0]
    expected = _expected_host_default_cap() if expected_cap is None else expected_cap
    assert argv[argv.index('--pids-limit') + 1] == '8192'
    assert argv[argv.index('--memory') + 1] == expected
    assert argv[argv.index('--memory-swap') + 1] == expected
    assert argv.count('--memory') == 1 and argv.count('--memory-swap') == 1
    assert '--cidfile' not in argv


@pytest.mark.parametrize('bad', ['0', '0g', '-16g', '5m', '16gb', 'max'])
def test_cuteafd_dev_unmanaged_refuses_invalid_memory_before_docker_run(tmp_path, bad):
    repo, env = _make_cuteafd_dev_fixture(tmp_path)
    res = subprocess.run(
        ['bash', str(repo / 'scripts/build/cuteafd-dev.sh'), 'cpu', '--', 'true'],
        env={**env, 'CUTEAFD_DEV_MEMORY': bad}, capture_output=True, text=True,
    )
    assert res.returncode == 2
    assert not _docker_run_calls(tmp_path)


@pytest.mark.parametrize('requested,expect_flag,admitted_bytes', [
    ('', '--auto', str(64 * 1024**3)),
    ('16g', '', str(16 * 1024**3)),
    ('100g', None, None),
])
def test_cuteafd_dev_managed_job_preserves_ephemeral_admission(tmp_path, requested, expect_flag, admitted_bytes):
    repo, env = _make_cuteafd_dev_fixture(tmp_path)
    cli = tmp_path / 'fake-peerswarm'
    cli.write_text(
        '#!/bin/bash\n'
        'set -euo pipefail\n'
        'printf "%s\\n" "$*" > "$ADMIT_LOG"\n'
        'cap=""\n'
        'while [[ $# -gt 0 ]]; do\n'
        '  if [[ "$1" == --cap ]]; then cap="$2"; shift 2; else shift; fi\n'
        'done\n'
        'printf "%s %s/cid\\n" "$cap" "$HOME"\n'
    )
    cli.chmod(0o755)
    managed_env = {
        **env,
        'ADMIT_LOG': str(tmp_path / 'admit.txt'),
        'PEERSWARM_ROOT': str(tmp_path),
        'PEERSWARM_EPHEMERAL_CLI': str(cli),
        'PEERSWARM_JOB_GEN': GEN,
        'PEERSWARM_JOB_WORKSPACE': 'v2:' + WS,
        'PEERSWARM_JOB_UNIT': UNIT,
        'PEERSWARM_JOB_ID': '99',
    }
    if requested:
        managed_env['CUTEAFD_DEV_MEMORY'] = requested
    res = subprocess.run(
        ['bash', str(repo / 'scripts/build/cuteafd-dev.sh'), 'cpu', '--', 'true'],
        env=managed_env, capture_output=True, text=True,
    )
    if admitted_bytes is None:
        assert res.returncode == 2
        assert not _docker_run_calls(tmp_path)
        return
    assert res.returncode == 0, res.stderr
    admit_args = (tmp_path / 'admit.txt').read_text().strip()
    assert f'--cap {admitted_bytes}' in admit_args
    assert ('--auto' in admit_args) == (expect_flag == '--auto')
    runs = _docker_run_calls(tmp_path)
    assert len(runs) == 1
    argv = runs[0]
    assert argv[argv.index('--memory') + 1] == admitted_bytes
    assert argv[argv.index('--memory-swap') + 1] == admitted_bytes
    assert argv.count('--memory') == 1 and argv.count('--memory-swap') == 1
    assert argv[argv.index('--cidfile') + 1] == f'{tmp_path}/cid'
