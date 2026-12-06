"""Fresh single-role builds succeed; paired and cloned slots stay strict."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('role,arch', [('coordinator', '120'), ('expert', '121')])
@pytest.mark.parametrize('value', [None, 'ON', 'OFF', 'on', 'ON; touch /bad'])
def test_wip_audio_aot_reaches_both_native_architectures(role, arch, value):
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    options = 'expert_families=' + script.split('expert_families=', 1)[1].split('[[ "$cuda_arch"', 1)[0]
    cmake = 'cmake \\\n' + script.split('\ncmake \\\n', 1)[1].split('\ncmake --build', 1)[0]
    env = {key: val for key, val in os.environ.items() if not key.startswith('CUTEAFD_WIP_')}
    if value is not None:
        env['CUTEAFD_WIP_AUDIO_AOT'] = value
    command = ('set -euo pipefail\nrole=$1; cuda_arch=$2; source_dir=fixture; build_dir=fixture\n'
               'coordinator_aot=OFF; xgrammar=OFF; spark_tp_roles=; expert_families=; bf16_families=\n'
               'compiler_cache_cmake_args=()\n'
               'cmake() { printf "%s\\n" "$@"; }\n' + options + '\n' + cmake)
    result = subprocess.run(['bash', '-c', command, 'test', role, arch], env=env,
                            capture_output=True, text=True, timeout=10)
    if value not in (None, 'ON', 'OFF'):
        assert result.returncode == 2
        assert 'CUTEAFD_WIP_AUDIO_AOT must be ON or OFF' in result.stderr
        assert not result.stdout
        return
    assert result.returncode == 0, result.stderr
    assert f'-DCUTEAFD_ENABLE_AUDIO_AOT={value or "OFF"}' in result.stdout.splitlines()
    assert f'-DCUTEAFD_CUDA_ARCHITECTURES={arch}' in result.stdout.splitlines()


@pytest.mark.parametrize('value', [None, 'ON', 'OFF', 'on', 'ON; touch /bad'])
def test_wip_audio_opt_in_is_validated_before_operations_and_forwarded(value):
    script = (ROOT / 'wip.sh').read_text()
    validation = 'audio_aot=' + script.split('audio_aot=', 1)[1].split('\nbf16_families=', 1)[0]
    env = {key: val for key, val in os.environ.items() if not key.startswith('CUTEAFD_WIP_')}
    if value is not None:
        env['CUTEAFD_WIP_AUDIO_AOT'] = value
    coordinator = 'build_coordinator() {' + script.split('build_coordinator() {', 1)[1].split('\nbuild_expert()', 1)[0]
    expert = 'build_expert() (' + script.split('build_expert() (', 1)[1].split('\n# Role builders end here.', 1)[0]
    # The native-store helpers both builders call (wip.sh defines them just before).
    helpers = script[script.index('# Native/AOT outputs are cached by input key'):script.index('build_coordinator() {')]
    command = ('set -euo pipefail\nrelease_die() { printf "%s\\n" "$*" >&2; exit 2; }\n' + validation + '\n'
               'slot=test; coordinator_container=coordinator; spark_container=spark; seed_host=fixture\n'
               'COORDINATOR_DOCKER_DEV=fixture; SPARK_EXPERT_DOCKER_DEV=fixture\n'
               'wip_spark_image_layers="[]"; declare -A wip_spark_image_ids=([fixture]=fixture)\n'
               'wip_spark_tp_roles=; bf16_families=; wip_pmul_union=; wip_pmul_spark=; wip_pmul_rtx=\n'
               'cuteafd_cache_root() { echo /fixture-cache; }\n'
               'sync_local_source() { :; }; sync_seed_source() { :; }\n'
               'docker() { printf "docker %s\\n" "$*"; }\n'
               'ssh() { printf "ssh %s\\n" "$*"; }\n'
               'timeout() { shift 2; "$@"; }\n' + helpers + 'wip_pipe() { shift 3; \"$@\"; }; wip_exec() { \"$@\"; }; native_store_has() { return 1; }\n' + coordinator + '\n' + expert + '\n'
               'build_coordinator all /frozen/source\nbuild_expert\n')
    result = subprocess.run(['bash', '-c', command], env=env, capture_output=True, text=True, timeout=10)
    if value not in (None, 'ON', 'OFF'):
        assert result.returncode == 2
        assert 'CUTEAFD_WIP_AUDIO_AOT must be ON or OFF' in result.stderr
        assert 'docker' not in result.stdout and 'ssh' not in result.stdout
        return
    assert result.returncode == 0, result.stderr
    builds = [line for line in result.stdout.splitlines() if '/build-wip-artifacts.sh' in line]
    # Both roles run Cargo, then the native phase (which a native-cache hit restores).
    assert len(builds) == 4
    assert all(f'CUTEAFD_WIP_AUDIO_AOT={value or "OFF"}' in line for line in builds)
    assert 'coordinator 120' in builds[0] and builds[0].endswith(' rust')
    assert 'coordinator 120' in builds[1] and builds[1].endswith(' native')
    assert 'expert 121' in builds[2] and builds[2].endswith(' rust')
    assert 'expert 121' in builds[3] and builds[3].endswith(' native')
    assert script.index(validation) < script.index('release_load_config "$config"')


def check_readiness(tmp_path, role, present, from_slot=''):
    text = (ROOT / 'wip.sh').read_text()
    block = text.split('# wip-slot-readiness:start', 1)[1].split('# wip-slot-readiness:end', 1)[0]
    block += text.split('wip_check_expert_readiness() {', 1)[1].split('\n}\n', 1)[0]
    slots = tmp_path / 'slots'
    for part in present:
        workspace = slots / 'test' / part / 'workspace'
        workspace.mkdir(parents=True)
        (workspace / 'cuteafd.config').write_text('config')
        (workspace.parent / 'FINGERPRINT').write_text('fingerprint')
    bins = tmp_path / 'bin'
    bins.mkdir()
    docker = bins / 'docker'
    docker.write_text('''#!/usr/bin/env python3
import os, subprocess, sys
script = sys.stdin.read().replace('/wip/slots', os.environ['MOCK_SLOTS'])
sys.exit(subprocess.run(['bash', '-s', '--', 'test'], input=script, text=True).returncode)
''')
    docker.chmod(0o755)
    ssh = bins / 'ssh'
    ssh.write_text('#!/usr/bin/env bash\nshift 3\nexec "$@"\n')
    ssh.chmod(0o755)
    return subprocess.run(['bash', '-c', 'set -euo pipefail\nwip_spark_leg=1; role=$1; from_slot=$2; slot=test; '
                           'coordinator_container=fixture; spark_container=fixture; seed_host=fixture\n' + block,
                           'test', role, from_slot], capture_output=True, text=True, timeout=10,
                          env={**os.environ, 'MOCK_SLOTS': str(slots), 'PATH': str(bins)+':'+os.environ['PATH']})


@pytest.mark.parametrize('role', ['coordinator', 'expert'])
def test_fresh_role_only_build_needs_only_selected_artifacts(tmp_path, role):
    present = [role if role == 'coordinator' else 'spark-expert']
    result = check_readiness(tmp_path, role, present)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('role', ['coordinator', 'expert', 'both'])
@pytest.mark.parametrize('present', [[], ['coordinator'], ['spark-expert']])
def test_cloned_and_both_role_builds_require_both_artifacts(tmp_path, role, present):
    result = check_readiness(tmp_path, role, present, 'baseline' if role != 'both' else '')
    assert result.returncode != 0


@pytest.mark.parametrize('role', ['coordinator', 'expert', 'both'])
def test_complete_pair_passes(tmp_path, role):
    result = check_readiness(tmp_path, role, ['coordinator', 'spark-expert'], 'baseline')
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('role', ['coordinator', 'expert'])
def test_selected_role_still_requires_its_artifacts(tmp_path, role):
    result = check_readiness(tmp_path, role, [])
    assert result.returncode != 0


def test_wip_state_symlink_is_excluded_from_source_staging(tmp_path):
    source = tmp_path / 'repo'
    source.mkdir()
    cache = tmp_path / 'cache'
    cache.mkdir()
    (source / '.cuteafd-wip').symlink_to(cache, target_is_directory=True)
    text = (ROOT / 'wip.sh').read_text()
    block = text.split('snapshot_args=(\n', 1)[1].split('\n)', 1)[0]
    stage = tmp_path / 'stage'
    result = subprocess.run(['bash', '-c', 'snapshot_args=(\n'+block+'\n)\n'
                             'rsync "${snapshot_args[@]}" "$1/" "$2/"', 'test', str(source), str(stage)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert not (stage / '.cuteafd-wip').is_symlink()
    release_stage = tmp_path / 'release-stage'
    result = subprocess.run([str(ROOT / 'scripts/build/stage-release-source.sh'), str(source), str(release_stage)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert not (release_stage / '.cuteafd-wip').is_symlink()


def transformers_verifier():
    spec = importlib.util.spec_from_file_location(
        'transformers_source', ROOT / 'scripts/build/verify-transformers-source.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def transformers_fixture(tmp_path):
    module = transformers_verifier()
    source = tmp_path / 'transformers'
    for name in module.REQUIRED:
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('pinned fixture\n')
    lock = tmp_path / 'transformers.lock.json'
    lock.write_text(json.dumps({
        'schema': 1, 'repository': 'https://github.com/malaiwah/transformers.git',
        'revision': 'a' * 40, 'source_tree_sha256': module.source_tree_sha256(source),
    }))
    return module, source, lock


def test_transformers_lock_matches_checkout_gitlink():
    module = transformers_verifier()
    lock = module.verify(ROOT / 'third_party/transformers', ROOT / 'third_party/transformers.lock.json')
    gitlink = subprocess.check_output(
        ['git', '-C', str(ROOT), 'ls-tree', 'HEAD', 'third_party/transformers'], text=True)
    assert lock['revision'] == gitlink.split()[2]


def test_metadata_free_transformers_freeze_verifies_and_rejects_modified_dependency(tmp_path):
    module, source, lock = transformers_fixture(tmp_path)
    frozen = tmp_path / 'frozen'
    shutil.copytree(source, frozen)
    assert module.verify(frozen, lock)['revision'] == 'a' * 40
    (frozen / 'src/transformers/dependency.py').write_text('changed dependency')
    with pytest.raises(module.VerificationError, match='content does not match'):
        module.verify(frozen, lock)


def test_transformers_requires_include_bytes_inputs_and_confined_links(tmp_path):
    module, source, lock = transformers_fixture(tmp_path)
    (source / module.REQUIRED[-1]).unlink()
    with pytest.raises(module.VerificationError, match='incomplete'):
        module.verify(source, lock)
    (source / module.REQUIRED[-1]).write_text('pinned fixture\n')
    (source / 'escape.py').symlink_to(lock)
    with pytest.raises(module.VerificationError, match='symlink escapes'):
        module.verify(source, lock)


@pytest.mark.parametrize('scope', ['glm:exl3-k45', 'glm:fp8'])
def test_expert_codec_scope_installs_nonempty_program_manifest(tmp_path, scope):
    cmake = (ROOT / 'native/cmake/shared/dsv4_programs.cmake').read_text()
    logic = cmake[:cmake.index('set(CUTEAFD_DSV4_EXPORT_ARGS')]
    configure = tmp_path / 'codec.cmake'
    configure.write_text('set(CUTEAFD_CUDA_ARCHITECTURES 121)\n'
        'set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)\n'
        f'set(CUTEAFD_EXPERT_FAMILIES "{scope}")\n' + logic
        + '\nmessage(STATUS "GEOMETRY=${CUTEAFD_PROGRAM_GEOMETRY}")\n')
    result = subprocess.run(['cmake', '-P', str(configure)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert 'GEOMETRY=expert_reply' in result.stdout
    build, output = tmp_path / 'build', tmp_path / 'output'
    generated = build / 'native/dsv4_programs/dsv4_programs.json'
    generated.parent.mkdir(parents=True)
    generated.write_text(json.dumps(dict(schema=1, programs=[dict(name='expert_reply_quantize')])))
    output.mkdir()
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    block = '# Generic-family tables' + script.split('# Generic-family tables', 1)[1].split(
        '# Publish this build', 1)[0]
    env = dict(PATH=os.environ['PATH'], role='expert', expert_families=scope,
               build_dir=str(build), output_dir=str(output))
    for hit in ['0', '1']:
        result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block],
            env={**env, 'native_hit': hit}, capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert json.loads((output / 'PROGRAMS.json').read_text())['programs'] == [dict(name='expert_reply_quantize')]
    generated.unlink()
    result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block],
        env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode != 0


@pytest.mark.parametrize('role,arch', [('coordinator', 120), ('expert', 121)])
def test_v41_only_scope_preserves_native_segment_program_manifest(tmp_path, role, arch):
    spec = importlib.util.spec_from_file_location('v41_scopes', ROOT / 'scripts/lib/wip_aot_scopes.py')
    scopes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scopes)
    card = dict(config='fixture', family='deepseek_v41', set=dict(MODEL_ID='deepseek-ai/DeepSeek-V4.1-Flash-1017',
        SPARK_COUNT='4'))
    derived = scopes.family_scopes([card], lambda _: {})
    assert derived['CUTEAFD_WIP_V41_AOT'] == 'ON'
    assert derived.get('CUTEAFD_WIP_DSV4_AOT', 'OFF') == 'OFF'
    cmake = (ROOT / 'native/cmake/shared/dsv4_programs.cmake').read_text()
    logic = cmake[:cmake.index('set(CUTEAFD_DSV4_EXPORT_ARGS')]
    configure = tmp_path / 'native-v41.cmake'
    configure.write_text(f'set(CUTEAFD_CUDA_ARCHITECTURES {arch})\n'
        'set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)\nset(CUTEAFD_ENABLE_V41_EXPERT_AOT ON)\n' + logic
        + '\nmessage(STATUS "GEOMETRY=${CUTEAFD_PROGRAM_GEOMETRY}")\n')
    result = subprocess.run(['cmake', '-P', str(configure)], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert 'native_experts' in result.stdout
    build, output = tmp_path / 'build', tmp_path / 'output'
    generated = build / 'native/dsv4_programs/dsv4_programs.json'
    generated.parent.mkdir(parents=True)
    # These are the exporter's width keys across every supported V4.1 Spark TP count.
    sys.path.insert(0, str(ROOT / 'python/tools/lib'))
    try:
        from spark_packages import native_spark_artifacts
        widths = sorted({a.logical for values in native_spark_artifacts('v41').values() for a in values})
    finally:
        sys.path.pop(0)
    assert len(widths) == 9
    programs = [dict(name=f'native_experts_v41_w{width}_segments') for width in widths]
    generated.write_text(json.dumps(dict(schema=1, programs=programs)))
    output.mkdir()
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    block = '# Generic-family tables' + script.split('# Generic-family tables', 1)[1].split('# Publish this build', 1)[0]
    env = dict(PATH=os.environ['PATH'], role=role, v41_expert_aot='ON',
        build_dir=str(build), output_dir=str(output), **derived)
    for hit in ['0', '1']:
        result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block],
            env={**env, 'native_hit': hit}, capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        assert json.loads((output / 'PROGRAMS.json').read_text())['programs'] == programs
    generated.unlink()
    result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block], env={**env, 'native_hit': '0'},
        capture_output=True, text=True, timeout=10)
    assert result.returncode != 0, 'missing current manifest must not seal an empty table'


@pytest.mark.parametrize('role', ['coordinator', 'expert'])
@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('family', ['GLMF', 'QWEN_DENSE'])
def test_wip_programs_stage_current_table_or_empty_even_after_previous_opt_in(tmp_path, role, enabled, family):
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    block = '# Generic-family tables' + script.split('# Generic-family tables', 1)[1]
    build = tmp_path / 'build'
    output = tmp_path / 'output'
    generated = build / 'native/dsv4_programs/dsv4_programs.json'
    generated.parent.mkdir(parents=True)
    generated.write_text('{"schema":1,"programs":[{"name":"current"}]}\n')
    output.mkdir()
    for name in ('cuteafd', 'libcuteafd_native.so', 'V41_EXPERT_AOT.json',
                 'V41_EXPERT_TP_AOT.json', 'V41_FP8_AOT.json'):
        (output / name).write_text('artifact')
    (output / 'V41_EXPERT_WORKSPACES').mkdir()
    (output / 'PROGRAMS.json').write_text('stale table')
    env = {key: value for key, value in os.environ.items() if not key.startswith('CUTEAFD_WIP_')}
    env.update(role=role, source_dir=str(ROOT), build_dir=str(build), output_dir=str(output), v41_expert_aot='OFF')
    env[f'CUTEAFD_WIP_{family}_AOT'] = 'ON' if enabled else 'OFF'
    result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    expected = [{'name': 'current'}] if role == 'coordinator' and enabled else []
    assert json.loads((output / 'PROGRAMS.json').read_text())['programs'] == expected
    sums = (output / 'ARTIFACT_SHA256SUMS').read_text()
    assert hashlib.sha256((output / 'PROGRAMS.json').read_bytes()).hexdigest() + '  PROGRAMS.json' in sums
    if role == 'coordinator' and enabled:
        generated.unlink()
        result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block], env=env,
                                capture_output=True, text=True, timeout=10)
        assert result.returncode != 0


@pytest.mark.parametrize('role,scope,refused', [
    ('expert', 'glmf:nvfp4;glmfdense:nvfp4', True),
    ('expert', 'glmfdense:fp8', True),
    ('expert', 'glmf:nvfp4', False),
    ('expert', '', False),
    ('coordinator', 'glmf:nvfp4;glmfdense:nvfp4', False),
])
def test_wip_refuses_coordinator_only_dense_scope_on_spark(role, scope, refused):
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    block = 'expert_families=' + script.split('expert_families=', 1)[1].split('# Optional Spark siblings', 1)[0]
    result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + block],
                            env={**os.environ, 'role': role, 'CUTEAFD_WIP_EXPERT_FAMILIES': scope},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == (2 if refused else 0)
    if refused:
        assert 'glmfdense is coordinator-only' in result.stderr


def test_pinned_transformers_digest_invalidates_rust_with_old_source_mtimes(tmp_path):
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    block = 'wip_tree_fingerprint() {' + script.split('wip_tree_fingerprint() {', 1)[1].split('\nrust_phase_marker=', 1)[0]
    source = tmp_path / 'source'
    build = tmp_path / 'build'
    build.mkdir()
    for name in ('rust/main.rs', 'native/a.cc', 'python/a.py', 'third_party/transformers/src/a.py'):
        path = source / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('same source')
    target = source / 'rust/main.rs'
    env = {**os.environ, 'source_dir': str(source), 'build_dir': str(build),
           'transformers_source_digest': 'a' * 64}
    command = ['bash', '-c', 'set -euo pipefail\n' + block +
               '\nprintf "%s" "$wip_current_fingerprint" >"$wip_fingerprint_marker"']
    assert subprocess.run(command, env=env, capture_output=True).returncode == 0
    os.utime(target, (1, 1))
    assert subprocess.run(command, env=env, capture_output=True).returncode == 0
    assert target.stat().st_mtime == 1
    env['transformers_source_digest'] = 'b' * 64
    assert subprocess.run(command, env=env, capture_output=True).returncode == 0
    assert target.stat().st_mtime > 1
    assert (source / 'third_party/transformers/src/a.py').stat().st_mtime > 1


@pytest.mark.parametrize('role', ['coordinator', 'spark-expert'])
def test_finalizer_retains_checked_programs_and_frozen_transformers_identity(tmp_path, role):
    module, transformers, lock = transformers_fixture(tmp_path)
    source = tmp_path / 'source'
    (source / 'third_party').mkdir(parents=True)
    shutil.copytree(transformers, source / 'third_party/transformers')
    shutil.copyfile(lock, source / 'third_party/transformers.lock.json')
    scripts = source / 'scripts/build'
    scripts.mkdir(parents=True)
    for name in ('verify-transformers-source.py', 'verify-release-source-manifest.py', 'wip-slot-reuse.py',
                 'package-pmul-programs.py'):
        shutil.copyfile(ROOT / 'scripts/build' / name, scripts / name)
    (scripts / 'verify-sparkinfer-source.py').write_text('print("fixture-sparkinfer")\n')
    output = tmp_path / 'output'
    output.mkdir()
    for name in ('cuteafd', 'libcuteafd_native.so', 'V41_EXPERT_AOT.json', 'V41_FP8_AOT.json'):
        (output / name).write_text('artifact')
    (output / 'cuteafd').chmod(0o755)
    (output / 'V41_EXPERT_TP_AOT.json').write_text('{"schema":1,"spark_tp_roles":[]}')
    (output / 'PROGRAMS.json').write_text('{"schema":1,"programs":[]}')
    sums = ''.join(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + path.name + '\n'
                   for path in sorted(output.iterdir()))
    (output / 'V41_EXPERT_WORKSPACES').mkdir()
    (output / 'ARTIFACT_SHA256SUMS').write_text(sums)
    script = (ROOT / 'scripts/build/finalize-wip-slot.sh').read_text().replace('/wip/', str(tmp_path / 'wip') + '/')
    command = ['bash', '-c', script, 'finalize', str(source), role, 'WP9', str(output), 'base', 'sha256:base']
    claim = [sys.executable, str(scripts / 'wip-slot-reuse.py'), 'claim', '--root', str(tmp_path / 'wip'),
             '--slot', 'WP9', '--generation']
    subprocess.run([*claim, 'first'], check=True)
    env = {**os.environ, 'CUTEAFD_WIP_SLOT_GENERATION': 'first'}
    result = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
    assert result.returncode == 0, result.stderr
    frozen = tmp_path / 'wip/slots/WP9' / role
    assert (frozen / 'workspace/.cuteafd-wip/PROGRAMS.json').read_bytes() == (output / 'PROGRAMS.json').read_bytes()
    meta = json.loads((frozen / 'META.json').read_text())
    assert meta['transformers_revision'] == 'a' * 40
    assert meta['transformers_source_sha256'] == module.source_tree_sha256(transformers)
    subprocess.run([*claim, 'second'], check=True)
    incumbent = (frozen / 'FINGERPRINT').read_bytes()
    late = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
    assert late.returncode and "slot WP9 was claimed by build second" in late.stderr
    assert (frozen / 'FINGERPRINT').read_bytes() == incumbent
    assert not list((tmp_path / 'wip/incoming').iterdir())
    env['CUTEAFD_WIP_SLOT_GENERATION'] = 'second'
    (output / 'cuteafd').write_text('new daemon')
    sums = ''.join(hashlib.sha256((output / name).read_bytes()).hexdigest() + '  ' + name + '\n'
                   for name in (line.split('  ', 1)[1] for line in sums.splitlines()))
    (output / 'ARTIFACT_SHA256SUMS').write_text(sums)
    replaced = subprocess.run(command, capture_output=True, text=True, timeout=10, env=env)
    assert replaced.returncode == 0, replaced.stderr
    assert (frozen / 'workspace/.cuteafd-wip/cuteafd').read_text() == 'new daemon'
    assert (frozen / 'FINGERPRINT').read_bytes() != incumbent
    (output / 'PROGRAMS.json').write_text('corrupted')
    assert subprocess.run(command, capture_output=True, text=True, env=env).returncode != 0


def test_wip_verifies_transformers_before_both_role_builds_and_frozen_source(tmp_path):
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    assert script.index('verify-transformers-source.py') < script.index('cuteafd_host_isa_cargo_build ')
    assert script.index('verify-transformers-source.py') > script.index('case "$role" in')
    assert '--print-source-digest' in script
    freeze = (ROOT / 'wip.sh').read_text()
    assert freeze.index('verify-transformers-source.py') > freeze.index('rsync "${snapshot_args[@]}"')
    assert freeze.index('verify-transformers-source.py') < freeze.index('ensure_local_image()')
    block = freeze.split('snapshot_args=(\n', 1)[1].split('\n)', 1)[0]
    _, transformers, lock = transformers_fixture(tmp_path)
    repo = tmp_path / 'repo'
    (repo / 'third_party').mkdir(parents=True)
    shutil.copytree(transformers, repo / 'third_party/transformers')
    shutil.copyfile(lock, repo / 'third_party/transformers.lock.json')
    stage = tmp_path / 'stage'
    result = subprocess.run(['bash', '-c', 'snapshot_args=(\n' + block + '\n)\n'
                             'rsync "${snapshot_args[@]}" "$1/" "$2/"', 'test', str(repo), str(stage)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    transformers_verifier().verify(stage / 'third_party/transformers', stage / 'third_party/transformers.lock.json')


def _wip_dry_run(*args):
    return subprocess.run(['bash', str(ROOT / 'wip.sh'), '--dry-run', '--slot', 'new', *args],
                          capture_output=True, text=True, timeout=60, cwd=ROOT)


def test_zero_spark_coordinator_from_slot_skips_spark_leg():
    config = ROOT / 'examples/configs/qwen38-exl3-min.config'
    result = _wip_dry_run('--role', 'coordinator', '--from-slot', 'old', '--config', str(config))
    assert result.returncode == 0, result.stderr
    assert 'Spark leg: off' in result.stdout


def test_zero_spark_expert_role_still_refused():
    config = ROOT / 'examples/configs/qwen38-exl3-min.config'
    result = _wip_dry_run('--role', 'expert', '--config', str(config))
    assert result.returncode != 0
    assert 'no active Spark hosts' in result.stderr


@pytest.mark.parametrize("script_name,source_var", [
    ("build-wip-artifacts.sh", "build_dir"),
    ("build-release-artifacts.sh", "build_root"),
])
@pytest.mark.parametrize("coordinator,nvfp4", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("draft_tp2", [False, True])
def test_v41_exact_workspace_manifests_survive_artifact_staging(tmp_path, script_name, source_var, coordinator, nvfp4, draft_tp2):
    text = (ROOT / "scripts/build" / script_name).read_text()
    start = text.index("# Keep planner workspace inputs identical")
    end = text.index("\n# Always", start)
    block = text[start:end]
    build = tmp_path / "build"
    output = tmp_path / "output"
    staged = output / "V41_EXPERT_WORKSPACES"
    staged.mkdir(parents=True)
    (staged / "stale.json").write_text("stale")
    expected = {}
    for role, native_dir in [("rtx_backbone", "v41_local_experts"), ("rtx_tp2", "v41_tp2_experts")]:
        for fmt, directory, name in [("mxfp4", native_dir, "v41_experts.json"),
                                     ("nvfp4", "v41_nvfp4_" + role, "v41_nvfp4_experts.json")]:
            if fmt == "nvfp4" and not nvfp4:
                continue
            path = build / "native" / directory / name
            path.parent.mkdir(parents=True)
            payload = json.dumps({"role": role, "format": fmt, "variants": [{"core_scratch_nbytes": 1234567}]}).encode()
            path.write_bytes(payload)
            if coordinator:
                expected[f"{fmt}_{role}.json"] = payload
    if draft_tp2:
        path = build / "native/v41_dspark_tp2_experts/v41_experts.json"
        path.parent.mkdir(parents=True)
        payload = json.dumps({"role": "dspark_tp2", "variants": [{"core_scratch_nbytes": 7654321}]}).encode()
        path.write_bytes(payload)
        if coordinator:
            expected["mxfp4_dspark_tp2.json"] = payload
    env = {**os.environ, source_var: str(build), "output_dir": str(output),
           "coordinator_aot": "ON" if coordinator else "OFF", "nvfp4_aot": "ON" if nvfp4 else "OFF",
           # WIP: the V4.1 switches a V4.1-scoped build derives from these.
           "v41_coordinator_aot": "ON" if coordinator else "OFF", "v41_nvfp4_aot": "ON" if nvfp4 else "OFF",
           "CUTEAFD_RELEASE_NVFP4_AOT": "ON" if nvfp4 else "OFF"}
    result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + block], env=env,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert {p.name: p.read_bytes() for p in staged.iterdir()} == expected
    if coordinator:
        (build / "native/v41_local_experts/v41_experts.json").unlink()
        result = subprocess.run(["bash", "-c", "set -euo pipefail\n" + block], env=env,
                                capture_output=True, text=True, timeout=10)
        assert result.returncode != 0  # A linked role cannot silently lose its exact workspace contract.


def test_v41_workspace_manifests_reach_sealed_slots_and_release_images():
    finalize = (ROOT / "scripts/build/finalize-wip-slot.sh").read_text()
    assert 'cp -a "$build_output/V41_EXPERT_WORKSPACES" "$incoming/workspace/.cuteafd-wip/V41_EXPERT_WORKSPACES"' in finalize
    docker = (ROOT / "docker/Dockerfile.release").read_text()
    assert "COPY .cuteafd-release-image/V41_EXPERT_WORKSPACES /opt/cuteafd/share/V41_EXPERT_WORKSPACES" in docker
    wip = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    assert "find bin-variants lib-variants V41_EXPERT_WORKSPACES -type f" in wip
    release = (ROOT / "build.sh").read_text()
    assert 'find coordinator/V41_EXPERT_WORKSPACES spark-expert/V41_EXPERT_WORKSPACES -type f' in release


@pytest.mark.parametrize('role,export_status', [('both', 0), ('both', 23), ('coordinator', 0)])
def test_distribution_precedes_export_even_on_failure_or_coordinator_retry(tmp_path, role, export_status):
    text = (ROOT / 'wip.sh').read_text()
    flow = text.split('wip_build_selected_roles() {', 1)[1].split('\n}\n', 1)[0]
    trace = tmp_path / 'trace'
    script = f"""set -euo pipefail
staging_dir=/frozen/source
role={role}; wip_reused_coordinator=0; wip_reused_expert=0
build_coordinator() {{ echo coordinator-$1 >> '{trace}'; [[ $1 != native ]] || return {export_status}; }}
wip_build_resource_acquire() {{ echo lease >> '{trace}'; }}
build_expert() {{ echo sealed >> '{trace}'; }}
wip_retain_counterpart() {{ :; }}
wip_build_resource_release() {{ echo release >> '{trace}'; }}
wip_distribute_sealed_expert() {{ echo distribute >> '{trace}'; }}
{flow}
"""
    result = subprocess.run(['bash', '-c', script], capture_output=True, text=True, timeout=10)
    assert result.returncode == export_status, result.stderr
    expected = ['coordinator-rust'] + (['lease', 'sealed'] if role == 'both' else [])
    assert trace.read_text().splitlines() == expected + ['release', 'distribute', 'coordinator-native']


def test_coordinator_retry_discovers_sealed_seed_slot_after_dry_run():
    text = (ROOT / 'wip.sh').read_text()
    probe = text.split('# A coordinator-only retry repairs', 1)[1].split('# Probe only after', 1)[0]
    assert text.index('# A coordinator-only retry repairs') > text.index('if ((dry_run)); then')
    assert 'docker inspect' in probe and 'FINGERPRINT' in probe and 'wip_spark_leg=1' in probe


@pytest.mark.parametrize('running', ['true', 'false'])
def test_distribution_stops_only_seed_it_restarted(tmp_path, running):
    text = (ROOT / 'wip.sh').read_text()
    helper = 'wip_distribute_sealed_expert() (' + text.split('wip_distribute_sealed_expert() (', 1)[1].split('\n)\n', 1)[0] + '\n)\n'
    trace = tmp_path / 'trace'
    setup = f"""set -euo pipefail
wip_spark_leg=1 seed_host=fixture spark_container=owned
ssh() {{ echo "$*" >> '{trace}'; [[ $* != *inspect* ]] || echo {running}; }}
wip_check_expert_readiness() {{ :; }}
wip_distribute_locks() {{ :; }}
distribute_expert_slot() {{ echo distribute >> '{trace}'; }}
"""
    result = subprocess.run(['bash', '-c', setup + helper + '\nwip_distribute_sealed_expert'], capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    calls = trace.read_text()
    assert 'distribute' in calls
    assert ('docker stop' in calls) == (running == 'false')
    assert ('docker start' in calls) == (running == 'false')


def _peerswarm_bin():
    """The binary scripts resolve (PEERSWARM_BIN, the checkout's build, then PATH):
    a task worktree's peerswarm submodule is usually not built."""
    spec = importlib.util.spec_from_file_location('peerswarm_resource', ROOT / 'scripts/hw/peerswarm_resource.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.peerswarm_bin()


def _distribution_script(tmp_path, held, targets, *, bytes_='321798555', transfer=':'):
    """wip_distribute_sealed_expert with the real PeerSwarm resource scheduler and
    build-process.py on a private PEERSWARM_STATE_DIR."""
    text = (ROOT / 'wip.sh').read_text()
    start = text.index('# wip_distribute_bound BYTES:')
    helpers = text[text.index('wip_distribute_locks() {'):start] + text[start:text.index('\nwip_build_selected_roles() {')]
    seed_lock = text[text.index('wip_seed_lock() {'):text.index('\n# Docker exec and SSH')]
    trace = tmp_path / 'trace'
    locks = tmp_path / 'locks'
    locks.mkdir(parents=True)
    (tmp_path / 'scripts/build').mkdir(parents=True)
    shutil.copy(ROOT / 'scripts/build/build-process.py', tmp_path / 'scripts/build/build-process.py')
    real_ps = _peerswarm_bin()
    spy_ps = tmp_path / 'peerswarm-spy'
    spy_ps.write_text(f"""#!/usr/bin/env python3
import json, os, sys
with open({str(trace)!r}, 'a') as f:
    f.write('turn ' + json.dumps(sys.argv[1:]) + '\\n')
os.execv({real_ps!r}, [{real_ps!r}, *sys.argv[1:]])
""")
    spy_ps.chmod(0o755)
    ps_root = os.environ.get('PEERSWARM_ROOT', str(ROOT))
    probe_script = tmp_path / 'probe_sparks.py'
    probe_script.write_text(
        f"import json, subprocess\n"
        f"d = json.loads(subprocess.check_output([{real_ps!r}, '--root', {ps_root!r}, '--json', 'resource', 'status'], text=True))\n"
        f"s = next(r['held_slots'] for r in d['resources'] if r['name'] == 'sparks')\n"
        f"print('sparks-held' if s else 'sparks-free')\n"
    )
    probe = f"python3 {probe_script} >> '{trace}'"
    return trace, locks, f"""set -euo pipefail
repo_root='{tmp_path}' wip_spark_leg=1 seed_host=kakapo spark_container=owned slot=s1
wip_target_hosts=({' '.join(targets)})
CUTEAFD_HW_LOCKS_HELD='{held}'
peerswarm_bin() {{ printf '%s\\n' '{spy_ps}'; }}
peerswarm_repo_root() {{ printf '%s\\n' '{ps_root}'; }}
release_is_lan_seed() {{ [[ $1 == kakapo || $1 == cassowary ]]; }}
release_die() {{ echo "die: $*" >> '{trace}'; exit 1; }}
ssh() {{ case "$*" in *'du -sb'*) printf '{bytes_}\\t/wip/slots/s1/spark-expert\\n' ;; *) echo true ;; esac; }}
wip_check_expert_readiness() {{ :; }}
distribute_expert_slot() {{ {probe}; echo "distribute ${{CUTEAFD_HW_LOCKS_HELD:-}} $slot ${{wip_target_hosts[*]}}" >> '{trace}'; {transfer}; }}
{seed_lock}
{helpers}
wip_distribute_sealed_expert
"""


def _run_distribution(tmp_path, held, targets, **kwargs):
    trace, locks, script = _distribution_script(tmp_path, held, targets, **kwargs)
    scratch = tmp_path / 'tmp'
    scratch.mkdir()
    ps_root = os.environ.get('PEERSWARM_ROOT', str(ROOT))
    result = subprocess.run(
        ['bash', '-c', script],
        capture_output=True,
        text=True,
        timeout=60,
        env={**os.environ, 'PEERSWARM_STATE_DIR': str(locks), 'PEERSWARM_ROOT': ps_root, 'TMPDIR': str(scratch)},
    )
    # The job script never outlives the step.
    assert not list(scratch.iterdir())
    return result, trace.read_text().splitlines() if trace.exists() else []


@pytest.mark.parametrize('targets, locks', [
    (['ostrich', 'dodo', 'emu'], 'sparks'),
    (['ostrich', 'rhea', 'moa'], 'moa,rhea,sparks'),
    (['rhea'], 'rhea'),
])
def test_distribution_runs_as_a_bounded_hwlock_child(tmp_path, targets, locks):
    result, calls = _run_distribution(tmp_path, '', targets)
    assert result.returncode == 0, result.stderr
    turn = json.loads(calls[0].removeprefix('turn '))
    # The queued command is the real transfer under build-process.py, never `true`.
    command = turn[turn.index('--') + 1:]
    assert command[1].endswith('scripts/build/build-process.py') and command[-2] == 'bash'
    assert 'true' not in command
    assert turn[turn.index('--locks') + 1] == locks
    assert turn[turn.index('--max-run') + 1] == '600'
    canonical = ','.join(lock for lock in ('sparks', 'rhea', 'moa') if lock in locks.split(','))
    assert calls[1:] == ['sparks-held' if 'sparks' in locks else 'sparks-free',
                         f'distribute {canonical} s1 {" ".join(targets)}']


def test_distribution_failure_is_named(tmp_path):
    result, calls = _run_distribution(tmp_path, '', ['ostrich'], transfer='exit 3')
    assert result.returncode == 1
    assert calls[-1] == 'die: Spark WIP slot distribution on sparks failed (exit 3)'


def test_distribution_waits_out_a_busy_lock_and_names_the_timeout(tmp_path, monkeypatch):
    import time
    monkeypatch.setenv('CUTEAFD_WIP_DISTRIBUTE_WAIT_S', '1')
    trace, locks, script = _distribution_script(tmp_path, '', ['ostrich'])
    ready = locks / 'blocker.json'
    real_ps = _peerswarm_bin()
    ps_root = os.environ.get('PEERSWARM_ROOT', str(ROOT))
    blocker = subprocess.Popen(
        [real_ps, '--root', ps_root, 'resource', 'hold', '--locks', 'sparks', '--wait', '10',
         '--owner', 'test-blocker', '--ready-file', str(ready)],
        env={**os.environ, 'PEERSWARM_STATE_DIR': str(locks), 'PEERSWARM_ROOT': ps_root},
    )
    try:
        deadline = time.monotonic() + 10
        while not ready.is_file():
            assert time.monotonic() < deadline and blocker.poll() is None
            time.sleep(0.05)
        result = subprocess.run(
            ['bash', '-c', script],
            capture_output=True,
            text=True,
            timeout=60,
            env={**os.environ, 'PEERSWARM_STATE_DIR': str(locks), 'PEERSWARM_ROOT': ps_root},
        )
    finally:
        blocker.terminate()
        blocker.wait(timeout=10)
    assert result.returncode == 1
    calls = trace.read_text().splitlines()
    assert calls[-1] == 'die: no fair turn on sparks for Spark WIP slot distribution within 1s'
    assert not any(call.startswith('distribute') for call in calls)


@pytest.mark.parametrize('bytes_, bound', [
    ('', 3600), ('unknown', 3600), ('0', 600), ('321798555', 600),
    ('15000000000', 600), ('20000000000', 700), ('200000000000', 3600),
])
def test_distribution_bound_follows_the_slot_size(bytes_, bound):
    text = (ROOT / 'wip.sh').read_text()
    helper = text[text.index('wip_distribute_bound() {'):text.index('\n# wip_write_distribute_job FILE')]
    result = subprocess.run(['bash', '-c', 'set -euo pipefail\n' + helper + f'\nwip_distribute_bound "{bytes_}"'],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == str(bound)


def test_distribution_under_held_locks_takes_no_second_turn(tmp_path):
    result, calls = _run_distribution(tmp_path, 'sparks,gpu1', ['ostrich', 'dodo'])
    assert result.returncode == 0, result.stderr
    assert calls == ['sparks-free', 'distribute sparks,gpu1 s1 ostrich dodo']


def test_no_hardware_queue_waits_on_true_then_takes_flocks():
    """A fair turn covers the work it orders: hwlock runs the guarded step as its
    child (with --max-run when it should backfill), never `-- true` followed by
    the caller's own flocks, which hwlock cannot bound (#2724)."""
    import re
    for path in ('wip.sh', 'run.sh', 'build.sh', *[str(p.relative_to(ROOT)) for p in (ROOT / 'scripts').rglob('*')
                                                    if p.suffix in ('.sh', '.py') and 'tests' not in p.parts]):
        text = (ROOT / path).read_text()
        assert not re.search(r"hwlock\.py.*(-- true\b|'--', 'true')", text), path

@pytest.mark.parametrize("role", ["expert", "coordinator"])
def test_pmul_only_scope_stages_generated_native_table(tmp_path, role):
    script = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    block = "# Generic-family tables" + script.split("# Generic-family tables", 1)[1].split(
        "# Publish this build", 1)[0]
    build, output = tmp_path / "build", tmp_path / "output"
    generated = build / "native/dsv4_programs/dsv4_programs.json"
    generated.parent.mkdir(parents=True)
    output.mkdir()
    # The copy operation is independent of the programs contained in the table.
    table = (ROOT / "rust/crates/cuteafd-ffi/tests/fixtures/exlr8_grouped_programs_sm121.json").read_bytes()
    generated.write_bytes(table)
    env = dict(PATH=os.environ["PATH"], role=role, CUTEAFD_PMUL_AOT_DIR=str(tmp_path),
               build_dir=str(build), output_dir=str(output))
    subprocess.run(["bash", "-ec", block], env=env, check=True, timeout=10)
    assert (output / "PROGRAMS.json").read_bytes() == table
