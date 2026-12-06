"""CPU-only matrix derivation and fail-closed image coverage contracts."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from launcher_sandbox import copy_launcher_shared_inputs, seed_exl3_index

REPO = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('release_scope', REPO / 'scripts/build/release-scope.py')
SCOPE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCOPE)
P = 'CUTEAFD_RELEASE_'
GLM_PROGRAMS = ['dense_trellis_k6', 'glm', 'glm2', 'glm2_stage', 'glm_stage']


def test_default_matrix_cli_ignores_publisher_override(monkeypatch, capsys):
    monkeypatch.setenv('CUTEAFD_RELEASE_MATRIX', '/not/the/shipping/matrix.json')
    monkeypatch.setattr('sys.argv', ['release-scope.py', 'default-matrix'])
    SCOPE.main()
    assert capsys.readouterr().out.strip() == SCOPE.DEFAULT_MATRIX


@pytest.fixture
def matrix(tmp_path):
    (tmp_path / 'glm.config').write_text('FAMILY=glm5\nMODEL_ID=fixture/glm\nSPARK_COUNT=4\nRTX_GPUS=1\n')
    (tmp_path / 'flash.config').write_text('FAMILY=glm5_flash\nMODEL_ID=fixture/flash-nvfp4\nSPARK_COUNT=4\n')
    path = tmp_path / 'matrix.json'
    path.write_text(json.dumps(dict(defaults=dict(set=dict(AUDIO='off')), entries=[
        dict(name='glm-fp8', family='glm5', config='glm.config', sparks=['rank-a', 'rank-b'], gpus=[0, 1],
             set=dict(SPARK_COUNT='2', RTX_GPUS='1')),
        dict(name='flash-nvfp4', family='glm5_flash', config='flash.config', sparks=[], gpus=[0]),
    ])))
    # The helper imports WIP derivation from the source repo, not a fixture repo.
    return tmp_path, path


@pytest.fixture
def fixture_repo(matrix, monkeypatch):
    repo, path = matrix
    real = SCOPE.scopes_module(REPO)
    monkeypatch.setattr(SCOPE, 'scopes_module', lambda _: real)
    return repo, path


@pytest.mark.parametrize('audio,enabled', [('auto', True), ('on', True), ('off', False)])
def test_muse_release_audio_scope(fixture_repo, audio, enabled):
    import os
    seed_exl3_index(os.environ['HF_HOME'], 'fixture/muse-exl3')
    repo, path = fixture_repo
    (repo / 'muse.config').write_text(f'FAMILY=muse_spark\nMODEL_ID=fixture/muse-exl3\nSPARK_COUNT=4\nAUDIO={audio}\n')
    write_json(path, dict(entries=[dict(name='muse', family='muse_spark', config='muse.config')]))
    derived, _ = SCOPE.derive(repo, path, 'muse', {})
    assert derived[P + 'AUDIO_AOT'] == ('ON' if enabled else 'OFF')
    assert SCOPE.requirements(repo, path, 'muse')[0]['audio'] == enabled


@pytest.mark.parametrize('role', ['coordinator', 'expert'])
def test_muse_release_inventory_requires_pcm_symbol(tmp_path, role):
    root = tmp_path / role
    write_json(root / 'share/PROGRAMS.json', dict(programs=[]))
    wanted = [dict(name='muse', family='muse_spark', programs=[], experts=[], spark_experts=[],
                   spark_count=4, context_split=False, audio=True)]
    with pytest.raises(ValueError, match='cuteafd_pcm_required'):
        SCOPE.check_inventory(root, role, wanted, symbols={'cuteafd_audio_required'})
    SCOPE.check_inventory(root, role, wanted, symbols={'cuteafd_audio_required', 'cuteafd_pcm_required'})


def test_union_equals_per_entry_derivation(fixture_repo):
    repo, path = fixture_repo
    union, entries = SCOPE.derive(repo, path, environ={})
    per_entry = [SCOPE.derive(repo, path, entry['name'], {})[0] for entry in entries]
    for key, value in union.items():
        if key.endswith('_AOT'):
            assert value == ('ON' if any(e[key] == 'ON' for e in per_entry) or key.removeprefix(P) in SCOPE.PREVIOUS_RELEASE_FLOOR else 'OFF')
        else:
            expected = set().union(*(SCOPE.tokens(e[key]) for e in per_entry))
            expected |= SCOPE.PREVIOUS_RELEASE_FLOOR.get(key.removeprefix(P), set())
            if key == P + 'GENERIC_SPARK_COUNTS':
                assert expected <= SCOPE.tokens(value)
            elif key == P + 'SPARK_TP_ROLES':
                assert SCOPE.tokens(value) == expected | {'tp5', 'tp7', 'tp8'}
            else:
                assert SCOPE.tokens(value) == expected
    assert SCOPE.PREVIOUS_RELEASE_FLOOR['GENERIC_SPARK_COUNTS'] <= SCOPE.tokens(union[P + 'GENERIC_SPARK_COUNTS'])
    assert SCOPE.PREVIOUS_RELEASE_FLOOR['EXPERT_FAMILIES'] <= SCOPE.tokens(union[P + 'EXPERT_FAMILIES'])
    assert SCOPE.requirements(repo, path, 'glm-fp8')[0]['spark_count'] == 2  # set wins over config
    assert not SCOPE.requirements(repo, path, 'glm-fp8')[0]['dual']  # set wins over gpus


def test_full_release_expands_width_aliases_without_widening_card_scopes(fixture_repo):
    repo, path = fixture_repo
    full, _ = SCOPE.derive(repo, path, 'all', {})
    counts = SCOPE.tokens(full[P + 'GENERIC_SPARK_COUNTS'])
    assert {f'glm:exl3={world}' for world in (5, 7, 8)} <= counts
    assert {f'glmf:{format}={world}' for format in ('nvfp4', 'nvfp4a4')
            for world in (2, 3, 4, 5, 6)} <= counts
    assert not {f'glmf:{format}={world}' for format in ('nvfp4', 'nvfp4a4')
                for world in (7, 8)} & counts
    card, _ = SCOPE.derive(repo, path, 'glm-fp8', {})
    assert SCOPE.tokens(card[P + 'GENERIC_SPARK_COUNTS']) == {'glm=2'}
    explicit, _ = SCOPE.derive(repo, path, 'explicit', {
        P + 'EXPERT_FAMILIES': 'glm:exl3-k45', P + 'GENERIC_SPARK_COUNTS': 'glm:exl3=4'})
    assert explicit[P + 'GENERIC_SPARK_COUNTS'] == 'glm:exl3=4'


def test_full_release_expands_native_roles_without_widening_explicit_scope(fixture_repo):
    repo, path = fixture_repo
    selected = 'dsv4f:spark;dsv4p:spark'
    full, _ = SCOPE.derive(repo, path, 'all', {P + 'EXPERT_FAMILIES': selected})
    experts = SCOPE.tokens(full[P + 'EXPERT_FAMILIES'])
    # Equal worlds keep their role names; unequal worlds resolve each request
    # to both adjacent width artifacts. Only the all-scope expands coverage.
    assert {f'{family}:spark_tp{world}' for family in ('dsv4f', 'dsv4p')
            for world in (2, 3, 5, 6, 7, 8)} <= experts
    explicit, _ = SCOPE.derive(repo, path, 'explicit', {P + 'EXPERT_FAMILIES': selected})
    assert explicit[P + 'EXPERT_FAMILIES'] == selected


def test_raw_environment_adds_but_does_not_shrink(fixture_repo):
    repo, path = fixture_repo
    added, _ = SCOPE.derive(repo, path, environ={P + 'EXPERT_FAMILIES': 'qwen4:nvfp4', P + 'GLM_AOT': 'OFF',
                                               P + 'MIMO_GEOMETRIES': 'mimof,mimof2'})
    assert added[P + 'GLM_AOT'] == 'ON'
    assert SCOPE.PREVIOUS_RELEASE_FLOOR['EXPERT_FAMILIES'] <= SCOPE.tokens(added[P + 'EXPERT_FAMILIES'])
    assert SCOPE.PREVIOUS_RELEASE_FLOOR['MIMO_GEOMETRIES'] <= SCOPE.tokens(added[P + 'MIMO_GEOMETRIES'])
    empty, _ = SCOPE.derive(repo, path, environ={P + 'EXPERT_FAMILIES': ''})
    assert SCOPE.PREVIOUS_RELEASE_FLOOR['EXPERT_FAMILIES'] <= SCOPE.tokens(empty[P + 'EXPERT_FAMILIES'])


def test_selectors_and_explicit(fixture_repo):
    repo, path = fixture_repo
    family, entries = SCOPE.derive(repo, path, 'glm5_flash', {})
    assert [e['name'] for e in entries] == ['flash-nvfp4']
    assert family[P + 'EXPERT_FAMILIES'] == 'glmf:nvfp4;glmfdense:nvfp4'
    assert family[P + 'GLM_AOT'] == 'OFF'
    assert family[P + 'MIMO_AOT'] == 'OFF'
    assert family[P + 'SPARK_TP_ROLES'] == ''
    both, _ = SCOPE.derive(repo, path, 'glm-fp8,flash-nvfp4', {})
    all_scope = SCOPE.derive(repo, path, 'all', {})[0]
    assert all_scope[P + 'SPARK_TP_ROLES'] == 'tp2;tp3;tp5;tp6;tp7;tp8'
    for key in SCOPE.PREVIOUS_RELEASE_FLOOR:
        all_scope[P + key] = both[P + key]
    assert both == all_scope
    explicit, entries = SCOPE.derive(repo, path, 'explicit', {P + 'EXPERT_FAMILIES': 'glm:fp8', P + 'GLM_AOT': 'OFF'})
    assert not entries
    assert explicit[P + 'EXPERT_FAMILIES'] == 'glm:fp8'
    assert explicit[P + 'GLM_AOT'] == 'OFF'
    assert SCOPE.requirements(repo, path, 'explicit') == []
    with pytest.raises(ValueError, match='unknown release scope'):
        SCOPE.derive(repo, path, 'missing', {})


def test_ernie_target_candidate_release_scope(fixture_repo):
    repo, path = fixture_repo
    ordinary, _ = SCOPE.derive(repo, path, 'all', {})
    assert ordinary[P + 'ERNIE55F_AOT'] == 'OFF'
    assert 'ernie55f:' not in ordinary[P + 'EXPERT_FAMILIES']
    model = repo / 'ernie'
    write_json(model / 'config.json', {'model_type': 'ernie5_5_moe',
                                       'quantization_config': {'quant_method': 'exl3', 'bits': 4}})
    stem = 'model.layers.1.block_sparse_moe.experts.0.w1'
    write_json(model / 'model.safetensors.index.json', {'weight_map': {
        f'{stem}.{suffix}': 'weights.safetensors' for suffix in ('trellis', 'mul1')}})
    (repo / 'ernie.config').write_text(f'MODEL_ID={model}\nSPARK_COUNT=3\nRTX_GPUS=2\n')
    write_json(path, {'entries': [{'name': 'ernie-target', 'family': 'ernie55_flash', 'config': 'ernie.config'}]})
    target, _ = SCOPE.derive(repo, path, 'ernie-target', {})
    assert target[P + 'ERNIE55F_AOT'] == 'ON'
    assert all(v == 'OFF' for k, v in target.items() if k.endswith('_AOT') and k != P + 'ERNIE55F_AOT')
    assert target[P + 'EXPERT_FAMILIES'] == 'ernie55f:exl3-k45-mul1'
    assert target[P + 'GENERIC_SPARK_COUNTS'] == 'ernie55f=3'
    wanted = SCOPE.requirements(repo, path, 'ernie-target')[0]
    assert wanted['programs'] == ['dense_trellis_k6', 'ernie55f']
    assert wanted['experts'] == wanted['spark_experts'] == ['ernie55f:exl3-k45-mul1']
    assert wanted['spark_layouts'] == {'ernie55f:exl3-k45-mul1': [f'tp3-compact-rank{r}' for r in range(3)]}
    assert wanted['dual'] is True
    root = repo / 'test-release'
    write_json(root / 'share/PROGRAMS.json', {'programs': [dict(family='dense_trellis_k6'), dict(family='ernie55f')]})
    with pytest.raises(ValueError, match='target-only ERNIE programs'):
        SCOPE.check_inventory(root, 'coordinator', [wanted], symbols=set())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def fake_inventory(root, family='glm'):
    import hashlib
    programs = [dict(family=name, name=f'{name}_norm')
                for name in GLM_PROGRAMS if family == 'glm'] or [dict(family=family, name='norm')]
    write_json(root / 'share/PROGRAMS.json', dict(programs=programs))
    for role in ('coordinator', 'expert'):
        target = root / role
        write_json(target / 'share/PROGRAMS.json', dict(programs=programs))
        package = target / 'lib/fp8/fp8-glm'
        layouts = ['tp1', 'tp2']
        files = {}
        for layout in layouts:
            name = f'{layout}/libcuteafd_fp8_moe.so'
            file = package / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'fake compiled package')
            files[name] = dict(bytes=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        write_json(package / 'manifest.json', dict(role='spark' if role == 'expert' else role,
                                                  layouts={layout: {} for layout in layouts}, files=files))
    return root


def test_inventory_requires_actual_program_family_and_package(fixture_repo, tmp_path):
    repo, matrix = fixture_repo
    wanted = SCOPE.requirements(repo, matrix, 'glm-fp8')
    root = fake_inventory(tmp_path / 'images')
    SCOPE.check_inventory(root / 'coordinator', 'coordinator', wanted, symbols=set())
    SCOPE.check_inventory(root / 'expert', 'expert', wanted, symbols=set())
    write_json(root / 'coordinator/share/PROGRAMS.json', dict(programs=[dict(family='dsv4f')]))
    with pytest.raises(ValueError, match='entry glm-fp8.*missing program families.*glm'):
        SCOPE.check_inventory(root / 'coordinator', 'coordinator', wanted, symbols=set())
    write_json(root / 'coordinator/share/PROGRAMS.json', dict(programs=[dict(family=family) for family in GLM_PROGRAMS]))
    (root / 'coordinator/lib/fp8/fp8-glm/manifest.json').unlink()
    with pytest.raises(ValueError, match='entry glm-fp8.*manifest.json'):
        SCOPE.check_inventory(root / 'coordinator', 'coordinator', wanted, symbols=set())


@pytest.mark.parametrize('dual', [False, True])
@pytest.mark.parametrize('missing', GLM_PROGRAMS)
def test_glm_inventory_requires_full_static_namespaces(fixture_repo, tmp_path, dual, missing):
    repo, matrix = fixture_repo
    data = json.loads(matrix.read_text())
    data['entries'][0]['set']['RTX_GPUS'] = '2' if dual else '1'
    write_json(matrix, data)
    wanted = SCOPE.requirements(repo, matrix, 'glm-fp8')
    required = GLM_PROGRAMS if dual else [p for p in GLM_PROGRAMS if p not in ('glm2', 'glm2_stage')]
    assert wanted[0]['programs'] == required
    root = fake_inventory(tmp_path / 'images') / 'coordinator'
    manifest = root / 'share/PROGRAMS.json'
    data = json.loads(manifest.read_text())
    if dual:
        data['programs'].append(dict(family='glm', name='glm_context', op='scored_index_topk'))
    write_json(manifest, data)
    SCOPE.check_inventory(root, 'coordinator', wanted, symbols=set())
    data['programs'] = [p for p in data['programs'] if p['family'] != missing]
    write_json(manifest, data)
    if missing not in required:
        SCOPE.check_inventory(root, 'coordinator', wanted, symbols=set())
        return
    with pytest.raises(ValueError, match=f'missing program families.*{missing}'):
        SCOPE.check_inventory(root, 'coordinator', wanted, symbols=set())


@pytest.mark.parametrize('family,world', [
    (family, world)
    for family in ('dsv4f', 'dsv4p')
    for world in SCOPE.spark_packages_module().package_worlds(family, 'mxfp4')
])
def test_native_spark_inventory_requires_every_width_artifact(tmp_path, family, world):
    kind = 'spark' if world == 4 else f'spark_tp{world}'
    artifacts = SCOPE.spark_packages_module().native_spark_artifacts(family)[world]
    symbols = {artifact.prefix(family) + 'launch' for artifact in artifacts}
    wanted = [dict(name=f'{family}-tp{world}', family='deepseek_v4', programs=[],
                   experts=[], spark_experts=[f'{family}:{kind}'], spark_count=world,
                   native_spark_symbols={f'{family}:{kind}': sorted(symbols)},
                   context_split=False, audio=False)]
    SCOPE.check_inventory(tmp_path, 'expert', wanted, symbols=symbols)
    for symbol in symbols:
        with pytest.raises(ValueError, match=f'missing native expert package.*{symbol}'):
            SCOPE.check_inventory(tmp_path, 'expert', wanted, symbols=symbols - {symbol})


@pytest.mark.parametrize('family', ['dsv4f', 'dsv4p'])
def test_shipping_native_spark_scopes_pass_the_same_width_inventory(tmp_path, monkeypatch, family):
    wanted = SCOPE.requirements(REPO, REPO / SCOPE.DEFAULT_MATRIX, 'all')
    selected = []
    for entry in wanted:
        scopes = [item for item in entry['spark_experts'] if item.startswith(f'{family}:spark')]
        if scopes:
            selected.append({**entry, 'spark_experts': scopes, 'programs': [], 'audio': False})
    assert selected
    artifacts = SCOPE.spark_packages_module().native_spark_artifacts(family)
    symbols = {artifact.prefix(family) + 'launch'
               for entry in selected for artifact in artifacts[entry['spark_tp']]}
    def no_checkout_policy():
        raise AssertionError('remote inventory checks must use serialized requirements')
    monkeypatch.setattr(SCOPE, 'spark_packages_module', no_checkout_policy)
    SCOPE.check_inventory(tmp_path, 'expert', json.loads(json.dumps(selected)), symbols=symbols)


def test_glm_context_program_must_not_be_satisfied_by_neutral_namespace(fixture_repo, tmp_path):
    repo, matrix = fixture_repo
    data = json.loads(matrix.read_text())
    data['entries'][0]['set']['RTX_GPUS'] = '2'
    write_json(matrix, data)
    wanted = SCOPE.requirements(repo, matrix, 'glm-fp8')
    root = fake_inventory(tmp_path / 'images') / 'coordinator'
    manifest = root / 'share/PROGRAMS.json'
    data = json.loads(manifest.read_text())
    data['programs'].append(dict(family='dense_trellis_k6', op='scored_index_topk'))
    write_json(manifest, data)
    with pytest.raises(ValueError, match='missing context-split programs'):
        SCOPE.check_inventory(root, 'coordinator', wanted, symbols=set())


def test_inventory_rejects_missing_spark_layout_and_corruption(fixture_repo, tmp_path):
    repo, matrix = fixture_repo
    wanted = SCOPE.requirements(repo, matrix, 'glm-fp8')
    root = fake_inventory(tmp_path / 'images') / 'expert'
    manifest = root / 'lib/fp8/fp8-glm/manifest.json'
    data = json.loads(manifest.read_text())
    del data['layouts']['tp2']
    write_json(manifest, data)
    with pytest.raises(ValueError, match='entry glm-fp8.*missing layouts.*tp2'):
        SCOPE.check_inventory(root, 'expert', wanted, symbols=set())
    data['layouts']['tp2'] = {}
    write_json(manifest, data)
    (root / 'lib/fp8/fp8-glm/tp2/libcuteafd_fp8_moe.so').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='hash mismatch'):
        SCOPE.check_inventory(root, 'expert', wanted, symbols=set())


def test_exact_spark_slices_are_not_satisfied_by_padded_package(tmp_path):
    root = fake_inventory(tmp_path / 'images') / 'expert'
    path = root / 'lib/fp8/fp8-glm/manifest.json'
    manifest = json.loads(path.read_text())
    manifest['layouts']['tp6'] = {'intermediate': 2048}
    write_json(path, manifest)
    with pytest.raises(ValueError, match='missing layouts.*tp6-w256.*tp6-w384'):
        SCOPE.check_package(root, 'fp8/fp8-glm', ['tp6'], 'expert')


def test_resources_do_not_override_config_topology(fixture_repo):
    repo, matrix = fixture_repo
    entry = SCOPE.requirements(repo, matrix, 'flash-nvfp4')[0]
    assert entry['spark_count'] == 4  # resource list is empty; config still wins
    assert not entry['dual']


def test_coordinator_requires_qwen_exact_width_siblings(tmp_path):
    root = fake_inventory(tmp_path / 'images') / 'coordinator'
    path = root / 'lib/fp8/fp8-glm/manifest.json'
    manifest = json.loads(path.read_text())
    manifest['layouts']['tp2'] = {'intermediate': 640}
    write_json(path, manifest)
    with pytest.raises(ValueError, match='missing layouts.*tp2-w256.*tp2-w384'):
        SCOPE.check_package(root, 'fp8/fp8-glm', ['tp1', 'tp2'], 'coordinator')


def test_stdin_checker_has_no_repository_or_working_directory_dependency(tmp_path):
    import subprocess
    helper = REPO / 'scripts/build/release-scope.py'
    result = subprocess.run(['python3', '-', 'check-files', '--role', 'coordinator', '--root', str(tmp_path),
                             '--requirements', '[]'], input=helper.read_text(), cwd='/', text=True,
                            capture_output=True)
    # It gets as far as the native inventory read, not __file__ resolution.
    assert 'libcuteafd_native.so' in result.stderr
    assert 'IndexError' not in result.stderr


def test_qwen_dual_coordinator_requires_exact_layouts_without_geometry_metadata(tmp_path):
    wanted = [dict(name='qwen-dual', family='qwen4', programs=['qwen4'], experts=['qwen4:nvfp4'],
                   spark_experts=[], spark_count=0, dual=True, audio=False, context_split=False)]
    root = fake_inventory(tmp_path / 'images', family='qwen4') / 'coordinator'
    import shutil
    base = root / 'lib/fp8/fp8-glm'
    shutil.copytree(base, root / 'lib/fp8/fp8-qwen4-nvfp4')
    with pytest.raises(ValueError, match='qwen-dual.*missing layouts.*tp2-w256.*tp2-w384'):
        SCOPE.check_inventory(root, 'coordinator', wanted, symbols=set())


def test_pending_tags_cleanup_runs_after_success_and_failure(tmp_path):
    import subprocess
    build = (REPO / 'build.sh').read_text()
    cleanup = 'release_pending_cleanup() {' + build.split('release_pending_cleanup() {', 1)[1].split("trap 'exit 130' INT", 1)[0]
    # The extraction retains the parent EXIT trap; image promotion never clears it.
    assert 'trap - EXIT' not in build.split('coordinator_container="$(docker create', 1)[1].split('release_ssh "$seed_host" bash', 1)[0]
    for status in (0, 2):
        log = tmp_path / f'cleanup-{status}.log'
        script = tmp_path / 'ssh'
        script.write_text('#!/bin/sh\nprintf "%s\n" "$*" >> "$CLEANUP_LOG"\n')
        script.chmod(0o755)
        result = subprocess.run(['bash', '-c', f"""set -euo pipefail
export PATH={tmp_path}:/usr/bin:/bin CLEANUP_LOG={log}
COORDINATOR_DOCKER_INFERENCE=coordinator-pending-123
SPARK_EXPERT_DOCKER_INFERENCE=spark-pending-123
RELEASE_BUILD_HOSTS=(fixture-a fixture-b)
release_ssh_opts=(-o BatchMode=yes)
docker() {{ printf '%s\n' "$*" >> "$CLEANUP_LOG"; }}
{cleanup}
exit {status}
"""], capture_output=True, text=True)
        assert result.returncode == status, result.stderr
        lines = log.read_text().splitlines()
        assert lines == ['image rm coordinator-pending-123',
                         '-o BatchMode=yes fixture-a docker image rm spark-pending-123',
                         '-o BatchMode=yes fixture-b docker image rm spark-pending-123']


def test_release_requirements_use_matrix_and_configs_at_build_revision(tmp_path):
    import shutil
    import subprocess
    repo = tmp_path / 'revision-repo'
    shutil.copytree(REPO / 'scripts/lib', repo / 'scripts/lib', ignore=shutil.ignore_patterns('__pycache__'))
    copy_launcher_shared_inputs(REPO, repo)
    config = repo / 'examples/configs/fixture.config'
    config.parent.mkdir(parents=True)
    config.write_text('FAMILY=glm5\nMODEL_ID=fixture/glm\nSPARK_COUNT=4\nRTX_GPUS=1\n')
    matrix = repo / SCOPE.DEFAULT_MATRIX
    write_json(matrix, dict(entries=[dict(name='glm-fixture', family='glm5',
                                         config='examples/configs/fixture.config')]))
    (repo / 'cuteafd.config').write_text('FAMILY=glm5\n')
    subprocess.run(['git', 'init', '-q', str(repo)], check=True)
    subprocess.run(['git', '-C', str(repo), 'add', '.'], check=True)
    subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Fixture', '-c',
                    'user.email=fixture@example.invalid', 'commit', '-qm', 'Fixture'], check=True)
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    # Import only the freshly archived revision, in an isolated interpreter:
    # neither sys.path nor an already cached helper may hide missing inputs.
    import io
    import sys
    import tarfile
    policy = json.loads((repo / 'scripts/build/spark-package-ranges.json').read_text())
    archive = subprocess.check_output(['git', '-C', str(repo), 'archive', revision, '--',
                                       *policy['shared_inputs']])
    archived = tmp_path / 'archived'
    archived.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as tree:
        tree.extractall(archived, filter='data')
    subprocess.run([sys.executable, '-I', '-c',
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('archived_scopes', sys.argv[1]); "
        "module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); "
        "assert 8 in module.native_spark_artifacts('v41')",
        str(archived / 'scripts/lib/wip_aot_scopes.py')],
        check=True, capture_output=True, text=True, timeout=30)
    publisher_helper = repo / 'python/tools/lib/spark_packages.py'
    publisher_helper.unlink()  # Fixture inputs can be linked to the session cache.
    publisher_helper.write_text("raise AssertionError('publisher checkout used')\n")
    config.write_text('FAMILY=glm5\nMODEL_ID=fixture/glm\nSPARK_COUNT=0\nRTX_GPUS=2\n')
    matrix.write_text('{"entries": []}')
    wanted = SCOPE.revision_requirements(repo, revision)
    assert wanted[0]['spark_count'] == 4
    assert not wanted[0]['dual']


def write_floor_packages(root, role, packages):
    import hashlib
    for package, layouts in packages.items():
        path = root / 'lib' / package
        files = {}
        for layout in layouts:
            name = layout + ('/m1' if package.startswith('exl3/') and role == 'expert' else '') + '/libcuteafd_package.so'
            file = path / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(b'fake package')
            files[name] = dict(bytes=file.stat().st_size, sha256=hashlib.sha256(file.read_bytes()).hexdigest())
        manifest = dict(role='spark' if role == 'expert' else role, files=files)
        if package.startswith('exl3/'):
            manifest.update(schema='cuteafd.exl3-package.v1', variants=[dict(directory=layout + '/m1') for layout in layouts])
        else:
            manifest['layouts'] = {layout: {} for layout in layouts}
        write_json(path / 'manifest.json', manifest)


def test_floor_inventory_requires_qwen_tp6_and_mimo_bf16(fixture_repo, tmp_path):
    repo, matrix = fixture_repo
    floor = next(e for e in SCOPE.requirements(repo, matrix, 'all') if e['family'] == 'release_floor')
    root = tmp_path / 'inventory'
    packages = floor['packages']['expert']
    assert 'tp6' in packages['fp8/fp8-qwen4-nvfp4']
    assert 'tp6' in packages['fp8/fp8-qwen4-nvfp4a4']
    assert not any(l.startswith('tp6') for l in packages['exl3/exl3-qwen4-k45'])
    write_floor_packages(root, 'expert', packages)
    SCOPE.check_inventory(root, 'expert', [floor], symbols=set())
    path = root / 'lib/fp8/fp8-qwen4-nvfp4/manifest.json'
    manifest = json.loads(path.read_text())
    del manifest['layouts']['tp6']
    write_json(path, manifest)
    with pytest.raises(ValueError, match='v2.0.0-export-floor.*missing layouts.*tp6'):
        SCOPE.check_inventory(root, 'expert', [floor], symbols=set())
    write_floor_packages(root, 'expert', packages)
    (root / 'lib/fp8/fp8-mimo-bf16/manifest.json').unlink()
    with pytest.raises(ValueError, match='v2.0.0-export-floor.*manifest.json'):
        SCOPE.check_inventory(root, 'expert', [floor], symbols=set())
    env = SCOPE.derive(repo, matrix, 'all', {P + 'FP8_MOE_BF16_FAMILIES': ''})[0]
    assert env[P + 'FP8_MOE_BF16_FAMILIES'] == 'mimo'
    assert 'qwen4:nvfp4=6' in SCOPE.tokens(env[P + 'GENERIC_SPARK_COUNTS'])
    assert 'qwen4=6' not in SCOPE.tokens(env[P + 'GENERIC_SPARK_COUNTS'])


def test_format_counts_reach_nvfp4_but_not_exl3(fixture_repo, tmp_path):
    import subprocess
    env = SCOPE.derive(*fixture_repo, 'all', {})[0]
    counts = env[P + 'GENERIC_SPARK_COUNTS']
    for filename, start, end, extra, output in [
        ('fp8_moe.cmake', '    foreach(count IN LISTS CUTEAFD_GENERIC_SPARK_COUNTS)',
         '    if(requested_layouts)', 'set(count_family qwen4)\nset(entry qwen4:nvfp4)', 'requested_layouts'),
        ('exl3.cmake', '  foreach(count IN LISTS CUTEAFD_GENERIC_SPARK_COUNTS)',
         '\n  if(CUTEAFD_EXL3_ROLE STREQUAL "spark" AND', 'set(CUTEAFD_EXL3_GEOMETRY qwen4)', 'requested_counts'),
    ]:
        source = (REPO / 'native/cmake/shared' / filename).read_text()
        block = start + source.split(start, 1)[1].split(end, 1)[0]
        script = tmp_path / (filename + '.test')
        script.write_text(f'set(CUTEAFD_GENERIC_SPARK_COUNTS "{counts}")\n{extra}\n{block}\nmessage("COUNTS=${{{output}}}")\n')
        result = subprocess.run(['cmake', '-P', str(script)], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        resolved = result.stderr.strip().removeprefix('COUNTS=').split(';')
        assert ('tp6' in resolved) if filename == 'fp8_moe.cmake' else ('6' not in resolved)


def test_v2_v41_role_floor_requires_native_roles_not_nvfp4(tmp_path):
    # v2.0.0 shipped native V4.1 Spark roles tp2/tp3/tp4/tp6 and no NVFP4 Spark
    # roles; NVFP4 Spark roles are new in v3 and come from matrix entries.
    repo = Path(__file__).resolve().parents[2]
    matrix = repo / 'scripts/bench/release-smoke-v3.json'
    floor = [e for e in SCOPE.requirements(repo, matrix, 'all') if e['name'].startswith('v2.0.0-v41-tp')]
    assert sorted(e['spark_tp'] for e in floor) == [2, 3, 4, 6]
    assert not any(e['nvfp4'] for e in floor)


@pytest.mark.parametrize('quant,count,gpus', [('nvfp4', 4, 1), ('fp8', 6, 2)])
def test_step5_release_derives_native_mixed_packages(tmp_path, monkeypatch, quant, count, gpus):
    real = SCOPE.scopes_module(REPO)
    monkeypatch.setattr(SCOPE, 'scopes_module', lambda _: real)
    (tmp_path / 'step.config').write_text(
        f'FAMILY=step5\nMODEL_ID=fixture/step5-{quant}\nSPARK_COUNT={count}\nRTX_GPUS={gpus}\n')
    matrix = tmp_path / 'matrix.json'
    matrix.write_text(json.dumps(dict(entries=[dict(name='step5', family='step5', config='step.config')])))
    derived, _ = SCOPE.derive(tmp_path, matrix, 'step5', {})
    assert derived[P + 'STEP5_AOT'] == 'ON'
    assert SCOPE.tokens(derived[P + 'EXPERT_FAMILIES']) == {f'step5:{quant}', 'step5:bf16'}
    requirement = SCOPE.requirements(tmp_path, matrix, 'step5')[0]
    assert requirement['programs'] == (['step5', 'step52'] if gpus == 2 else ['step5'])
    checked = []
    monkeypatch.setattr(SCOPE, 'check_package', lambda root, package, layouts, role, verified: checked.append((package, layouts)))
    root = tmp_path / 'image'
    write_json(root / 'share/PROGRAMS.json', dict(programs=[dict(family=family) for family in requirement['programs']]))
    SCOPE.check_inventory(root, 'coordinator', [requirement], symbols=set())
    suffix = '' if quant == 'fp8' else '-nvfp4a4'
    assert sorted(checked) == sorted([(f'fp8/fp8-step5{suffix}', ['tp1', 'tp2'] if gpus == 2 else ['tp1']),
                                      ('fp8/fp8-step5-bf16-weights', ['tp1', 'tp2'] if gpus == 2 else ['tp1'])])
    checked.clear()
    SCOPE.check_inventory(root, 'expert', [requirement], symbols=set())
    assert sorted(checked) == sorted([(f'fp8/fp8-step5{suffix}', [f'tp{count}']),
                                      ('fp8/fp8-step5-bf16-weights', [f'tp{count}'])])


def test_kimi_release_derives_coordinator_programs(tmp_path, monkeypatch):
    import os
    seed_exl3_index(os.environ['HF_HOME'], 'fixture/Kimi-K3-EXL3-K2')
    real = SCOPE.scopes_module(REPO)
    monkeypatch.setattr(SCOPE, 'scopes_module', lambda _: real)
    (tmp_path / 'kimi.config').write_text(
        'FAMILY=kimi_k3\nMODEL_ID=fixture/Kimi-K3-EXL3-K2\nSPARK_COUNT=6\nRTX_GPUS=1\n')
    matrix = tmp_path / 'matrix.json'
    matrix.write_text(json.dumps(dict(entries=[dict(name='kimi', family='kimi_k3', config='kimi.config')])))
    derived, _ = SCOPE.derive(tmp_path, matrix, 'kimi', {})
    assert derived[P + 'KIMIK3_AOT'] == 'ON'
    assert derived[P + 'STEP5_AOT'] == 'OFF'
    assert SCOPE.requirements(tmp_path, matrix, 'kimi')[0]['programs'] == ['dense_trellis_k6', 'kimi_split', 'kimik3']


@pytest.mark.parametrize('checkpoint,k31', [
    ({'architectures': ['KimiK31ForConditionalGeneration']}, True),
    ({'model_type': 'kimi_k31'}, True),
    ({'text_config': {'dsa_config': {'dsa_layers': [4, 8]}}}, True),
    ({'dsa_config': {'dsa_layers': [4, 8]}}, True),
    ({'architectures': ['KimiK3ForConditionalGeneration']}, False),
    ({}, False),
])
def test_kimi_program_sources_agree_with_checkpoint_metadata(tmp_path, monkeypatch, checkpoint, k31):
    real = SCOPE.scopes_module(REPO)
    monkeypatch.setattr(SCOPE, 'scopes_module', lambda _: real)
    monkeypatch.setenv('HF_HOME', str(tmp_path / 'hf'))
    # A misleading repository name must not select the K3.1 variant.
    model = 'fixture/Kimi-K3.1-EXL3-K2'
    seed_exl3_index(tmp_path / 'hf', model, revision='revision')
    config = tmp_path / 'hf/hub/models--fixture--Kimi-K3.1-EXL3-K2/snapshots/revision/config.json'
    checkpoint = {'model_type': 'kimi_k3', **checkpoint}
    if 'text_config' in checkpoint:
        checkpoint['text_config'] = {'num_hidden_layers': 93, **checkpoint['text_config']}
    else:
        checkpoint['num_hidden_layers'] = 93
    write_json(config, checkpoint)
    (tmp_path / 'kimi.config').write_text(
        f'FAMILY=kimi_k3\nMODEL_ID={model}\nMODEL_REVISION=revision\nSPARK_COUNT=0\nRTX_GPUS=2\n')
    matrix = tmp_path / 'matrix.json'
    write_json(matrix, dict(entries=[dict(name='kimi', family='kimi_k3', config='kimi.config')]))
    wanted = {'kimik3', 'dense_trellis_k6', 'kimi_split'} | ({'kimik31'} if k31 else set())
    assert set(SCOPE.requirements(tmp_path, matrix, 'kimi')[0]['programs']) == wanted

    # CMake always ships both variants; placement inputs must inventory that union.
    cmake = (REPO / 'native/cmake/shared/dsv4_programs.cmake').read_text()
    block = cmake.split('if(CUTEAFD_ENABLE_KIMIK3_AOT)\n', 1)[1].split('\nif(CUTEAFD_ENABLE_MUSE_AOT)', 1)[0]
    import re
    geometries = re.findall(r'set\(CUTEAFD_PROGRAM_GEOMETRY "([^"]+)"\)', block)
    shipped = {'kimik3', 'kimik31', 'dense_trellis_k6', 'kimi_split'}
    assert len(geometries) == 2
    for geometry in geometries:
        assert set(geometry.removeprefix('${CUTEAFD_PROGRAM_GEOMETRY},').split(',')) == shipped
    spec = importlib.util.spec_from_file_location('k31_placement_inputs', REPO / 'scripts/build/export-placement-inputs.py')
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    monkeypatch.setattr(publisher, 'live_configs', lambda: [])
    args = publisher.export_jobs()[0][2]
    assert shipped <= set(args[args.index('--geometry') + 1].split(','))
    assert wanted <= shipped


def test_unrelated_release_keeps_kimi_disabled(tmp_path, monkeypatch):
    import os
    seed_exl3_index(os.environ['HF_HOME'], 'fixture/GLM-5.3-EXL3-K4')
    real = SCOPE.scopes_module(REPO)
    monkeypatch.setattr(SCOPE, 'scopes_module', lambda _: real)
    (tmp_path / 'glm.config').write_text(
        'FAMILY=glm5\nMODEL_ID=fixture/GLM-5.3-EXL3-K4\nSPARK_COUNT=4\nRTX_GPUS=1\n')
    matrix = tmp_path / 'matrix.json'
    matrix.write_text(json.dumps(dict(entries=[dict(name='glm', family='glm5', config='glm.config')])))
    derived, _ = SCOPE.derive(tmp_path, matrix, 'glm', {})
    assert derived[P + 'KIMIK3_AOT'] == 'OFF'
    assert derived[P + 'GLM_AOT'] == 'ON'
    assert SCOPE.requirements(tmp_path, matrix, 'glm')[0]['programs'] == [
        p for p in GLM_PROGRAMS if p not in ('glm2', 'glm2_stage')
    ]


def test_build_sh_forwards_every_aot_switch_to_the_coordinator_export():
    """Each derived AOT switch must reach the coordinator build container, or the
    family's programs silently drop out of the release image (Kimi K3, v4.0.0-rc1)."""
    build = (REPO / 'build.sh').read_text()
    export = build.split('/source/scripts/build/build-release-artifacts.sh /source coordinator', 1)[0]
    export = export.rsplit('docker run', 1)[1]
    missing = [s for s in SCOPE.SWITCHES if f'-e "{P}{s}_AOT=' not in export]
    assert not missing, missing


def test_release_image_stages_the_shared_scope_inputs(tmp_path):
    import subprocess
    import sys
    dockerfile = (REPO / 'docker/Dockerfile.release').read_text()
    stage = next(line for line in dockerfile.splitlines()
                 if line.startswith('RUN --mount=type=bind,target=/cuteafd-source '))
    import shlex
    command = shlex.split(stage.split(' python3 ', 1)[1])
    source = tmp_path / 'source'
    copy_launcher_shared_inputs(REPO, source)
    destination = tmp_path / 'image'
    subprocess.run([sys.executable, '-I', *command[:-2], str(source), str(destination)],
                   check=True, capture_output=True, text=True, timeout=30)
    for relative in json.loads((source / 'scripts/build/spark-package-ranges.json').read_text())['shared_inputs']:
        assert (destination / relative).read_bytes() == (REPO / relative).read_bytes()


def test_shared_input_staging_can_precede_explicit_copy(tmp_path):
    import launcher_sandbox
    root = tmp_path / 'repo'
    target = root / 'scripts/lib/release-common.sh'
    target.parent.mkdir(parents=True)
    launcher_sandbox.copy_input(REPO / 'scripts/lib/release-common.sh', target)
    path = root / 'scripts/lib/checkpoint-family.py'
    other = tmp_path / 'other.py'
    other.hardlink_to(path)
    launcher_sandbox.copy_input(REPO / 'scripts/lib/checkpoint-family.py', path)
    assert path.read_bytes() == other.read_bytes() == (REPO / 'scripts/lib/checkpoint-family.py').read_bytes()
    assert path.stat().st_ino == other.stat().st_ino


@pytest.mark.parametrize("matrix", ["release-smoke-v4.json", "../tests/fixtures/retired-release-example-cards.json"])
def test_release_matrix_showcases_both_compressed_v41_reply_formats(matrix):
    document = json.loads((REPO / "scripts/bench" / matrix).read_text())
    base = next(entry for entry in document["entries"] if entry["name"] == "v41-flash-max")
    assert "SPARK_PREFILL_REPLY_FORMAT" not in base["set"]
    assert "SPARK_DECODE_REPLY_FORMAT" not in base["set"]
    assert not document.get("defaults", {}).get("run_args")
    for codec in ("fp8", "nvfp4"):
        entry = next(entry for entry in document["entries"] if entry["name"] == f"v41-flash-max-{codec}-reply")
        assert entry["gpus"] == base["gpus"] and entry["sparks"] == base["sparks"]
        assert not entry.get("run_args")
        assert entry["set"]["SPARK_PREFILL_REPLY_FORMAT"] == codec
        assert entry["set"]["SPARK_DECODE_REPLY_FORMAT"] == codec
        def config_values(path):
            return dict(line.split("=", 1) for line in path.read_text().splitlines()
                        if line and not line.startswith("#"))

        config = config_values(REPO / entry["config"])
        baseline = config_values(REPO / base["config"])
        assert config == {**baseline, "SPARK_PREFILL_REPLY_FORMAT": codec,
                          "SPARK_DECODE_REPLY_FORMAT": codec}
        assert config["COORDINATOR_DOCKER_INFERENCE"].startswith("ghcr.io/")
        assert config["SPARK_EXPERT_DOCKER_INFERENCE"].startswith("ghcr.io/")


def test_retired_v4_flash_max_remains_in_stock_export_scope(tmp_path):
    matrix = REPO / SCOPE.DEFAULT_MATRIX
    payload = json.loads(matrix.read_text())
    assert not any(e['name'] == 'v4-flash-max' for e in payload['entries'])
    assert any(e['name'] == 'v4-flash-max' for e in payload['retired'])
    env, _ = SCOPE.derive(REPO, matrix, 'all', {})
    assert 'dsv4f:rtx_tp2' in SCOPE.tokens(env[P + 'EXPERT_FAMILIES'])
    entry = next(e for e in SCOPE.requirements(REPO, matrix, 'all')
                 if e['name'] == 'v4-flash-export-max')
    assert entry['dual'] and entry['spark_count'] == 0
    assert {'dsv4f:rtx_backbone', 'dsv4f:rtx_tp2'} <= set(entry['experts'])
    assert {'dsv4f', 'dsv4f2'} <= set(entry['programs'])
    # Inventory regression: even if the symbols are linked, startup cannot
    # resolve the TP2 package without its indexed native manifest record.
    write_json(tmp_path / 'share/PROGRAMS.json', dict(programs=[
        dict(family='dsv4f', op='scored_index_topk'), dict(family='dsv4f2')]))
    manifest = tmp_path / 'share/V41_EXPERT_TP_AOT.json'
    records = {'dsv4f:rtx_backbone': dict(family='dsv4f', role='rtx_backbone', variants=[{}])}
    write_json(manifest, dict(native_packages=records))
    symbols = {'cuteafd_dsv4f_local_expert_launch', 'cuteafd_dsv4f_tp2_expert_launch'}
    with pytest.raises(ValueError, match='V41_EXPERT_TP_AOT.json missing native expert package dsv4f:rtx_tp2'):
        SCOPE.check_inventory(tmp_path, 'coordinator', [entry], symbols=symbols)
    records['dsv4f:rtx_tp2'] = dict(family='dsv4f', role='rtx_tp2', variants=[{}])
    write_json(manifest, dict(native_packages=records))
    SCOPE.check_inventory(tmp_path, 'coordinator', [entry], symbols=symbols)


def test_release_all_includes_ernie_export_only_until_cards_are_ready():
    matrix = REPO / SCOPE.DEFAULT_MATRIX
    result, entries = SCOPE.derive(REPO, matrix, 'all', {})
    assert result[P + 'ERNIE55F_AOT'] == 'ON'
    assert 'ernie55f:exl3-k45-mul1' in result[P + 'EXPERT_FAMILIES'].split(';')
    names = {e['name'] for e in entries if e['family'] == 'ernie55_flash'}
    assert names == {'ernie55-flash-export-min', 'ernie55-flash-export-max'}
    smoke = json.loads(matrix.read_text())
    assert not any(e['family'] == 'ernie55_flash' for e in smoke['entries'])
    wanted = SCOPE.requirements(REPO, matrix, 'ernie55_flash')
    assert {(entry['spark_count'], entry['dual']) for entry in wanted} == {(2, False), (0, True)}
    assert all(entry['programs'] == ['dense_trellis_k6', 'ernie55f']
               and entry['experts'] == ['ernie55f:exl3-k45-mul1'] for entry in wanted)
    min_entry = next(e for e in wanted if e['spark_count'])
    # The native intermediate width 2048 has sixteen 128-row blocks, so
    # TP2 splits evenly; compact uneven-tail packages are for e.g. TP3.
    assert min_entry['spark_layouts'] == {'ernie55f:exl3-k45-mul1': ['tp2-rank0', 'tp2-rank1']}
    scoped, _ = SCOPE.derive(REPO, matrix, 'mistral_large4', {})
    assert scoped[P + 'ERNIE55F_AOT'] == 'OFF'


def test_release_all_includes_lfm3_export_only_until_cards_are_ready():
    matrix = REPO / SCOPE.DEFAULT_MATRIX
    result, entries = SCOPE.derive(REPO, matrix, 'all', {})
    assert result[P + 'LFM3_AOT'] == 'ON'
    assert not any(item.startswith('lfm3') for item in result[P + 'EXPERT_FAMILIES'].split(';'))
    names = {e['name'] for e in entries if e['family'] == 'lfm3'}
    assert names == {'lfm3-1.7b-export-min', 'lfm3-1.7b-export-max'}
    smoke = json.loads(matrix.read_text())
    assert not any(e['family'] == 'lfm3' for e in smoke['entries'])
    wanted = SCOPE.requirements(REPO, matrix, 'lfm3')
    assert {(entry['spark_count'], entry['dual']) for entry in wanted} == {(0, False), (0, True)}
    assert all(entry['programs'] == ['lfm3'] and entry['experts'] == [] for entry in wanted)
    scoped, _ = SCOPE.derive(REPO, matrix, 'mistral_large4', {})
    assert scoped[P + 'LFM3_AOT'] == 'OFF'


def test_release_all_includes_ml4_min_compact_and_max():
    matrix = REPO / SCOPE.DEFAULT_MATRIX
    result, _ = SCOPE.derive(REPO, matrix, 'all', {})
    assert result[P + 'ML4_AOT'] == 'ON'
    assert 'ml4:exl3-k45' in result[P + 'EXPERT_FAMILIES'].split(';')
    assert {'ml4=5', 'ml4=6'} <= set(result[P + 'GENERIC_SPARK_COUNTS'].split(';'))
    wanted = SCOPE.requirements(REPO, matrix, 'mistral_large4')
    assert {(entry['spark_tp'], entry['dual']) for entry in wanted} == {(5, False), (6, True)}
    assert all('ml4' in entry['programs'] for entry in wanted)


def test_release_ml4_compact_layouts_are_checked(tmp_path):
    package = 'exl3/exl3-ml4-k45'
    root = tmp_path / 'lib' / package
    write_json(root / 'manifest.json', dict(schema='cuteafd.exl3-package.v1', role='spark',
        variants=[dict(directory=f'tp5-rank{rank}/m1') for rank in range(5)], files={'dummy.so': {}}))
    layouts = [layout.removesuffix('/m1') for layout in SCOPE.scopes_module(REPO).exl3_spark_layouts('ml4:exl3-k45', 5)]
    with pytest.raises(ValueError, match='tp5-compact-rank0'):
        SCOPE.check_package(tmp_path, package, layouts, 'expert')


def test_stdin_ml4_inventory_uses_serialized_compact_layouts(tmp_path):
    import subprocess
    requirement = next(e for e in SCOPE.requirements(REPO, REPO / SCOPE.DEFAULT_MATRIX, 'mistral_large4')
                       if e['spark_tp'] == 5)
    assert requirement['spark_layouts']['ml4:exl3-k45'] == [f'tp5-compact-rank{r}' for r in range(5)]
    library = tmp_path / 'lib/libcuteafd_native.so'
    library.parent.mkdir()
    subprocess.run(['cc', '-shared', '-x', 'c', '-', '-o', str(library)],
                   input='void fixture(void) {}', text=True, check=True)
    package = tmp_path / 'lib/exl3/exl3-ml4-k45'
    write_json(package / 'manifest.json', dict(schema='cuteafd.exl3-package.v1', role='spark',
        variants=[dict(directory=f'tp5-rank{r}/m1') for r in range(5)], files={}))
    helper = REPO / 'scripts/build/release-scope.py'
    result = subprocess.run(['python3', '-', 'check-files', '--role', 'expert', '--root', str(tmp_path),
        '--requirements', json.dumps([requirement])], input=helper.read_text(), cwd='/',
        text=True, capture_output=True)
    assert result.returncode != 0
    assert 'tp5-compact-rank0/m1' in result.stderr
    assert '__file__' not in result.stderr and 'IndexError' not in result.stderr
