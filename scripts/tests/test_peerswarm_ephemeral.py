"""CPU-only fixture tests for job-generation labels and cap admission."""
import importlib.util
from pathlib import Path
import subprocess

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
