"""placement-sources.json covers every engine file the placement exporters can read.

The compiled tier of a publication's fingerprint hashes exactly the files in
scripts/build/placement-sources.json. This test makes that list sound: it walks
the full static import closure (module level and function level, transitively)
of every placement exporter and of the comparison worker that runs them, plus
every repo file those modules name by a literal path, and fails if any is
missing from the list. An exporter that newly imports or opens a repo file
fails here until the list is updated, so files outside the list (for example
python/tools/qualify) cannot change compiled programs unnoticed.
"""
import ast
import importlib.util
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
SOURCES = json.loads((ROOT / 'scripts/build/placement-sources.json').read_text())
JOBS = json.loads((ROOT / 'scripts/build/placement-jobs.json').read_text())
# The worker puts these on sys.path before running an exporter (compare-sm-exports.py worker()).
SEARCH = (ROOT / 'python/tools/lib', ROOT / 'python/tools/aot')
ORCHESTRATION = ('scripts/build/compare-sm-exports.py', 'scripts/build/export-placement-inputs.py',
                 'scripts/build/kernel-records.py')
# Repo-relative path literals the closure names that are not compile inputs, each for a stated reason.
NOT_INPUTS = (
    'third_party/',                                   # the fork: pinned by sparkinfer.lock.json's tree hash
    'scripts/build/assert-build-filesystem.py',       # output-path safety check
    'scripts/build/export-cache.py',                  # cache wrapper around the same worker
    'scripts/build/placement-',                       # placement-sources/jobs.json: hashed by name in the tier
    # Job selection: their only effect is the job list, hashed as placement-jobs.json (selection tier too).
    'benchmarks/', 'examples/configs', 'scripts/lib/', 'scripts/build/release-scope.py',
    'rust/crates/cuteafd-loader/src/serving_capacity/spark_memory.json',
    # Fallback for baselines predating python/tools/lib/spark_packages.py (routed_package_layouts).
    'rust/crates/cuteafd-loader/src/plan/experts.rs',
    # Paths used only by non-placement export modes of the same modules (CMake, audio/vision towers, scope CLI).
    'native/families/', 'native/shared/', 'python/reference/', 'scripts/bench/',
)
PREFIXES = ('python/', 'scripts/', 'rust/', 'native/', 'examples/', 'benchmarks/', 'docker/')


def module_path(name, directory):
    """A repo-local module file for an absolute import name, or None (stdlib, fork, torch...)."""
    head = name.split('.')[0]
    for base in (directory, *SEARCH):
        for candidate in (base / f'{head}.py', base / head / '__init__.py'):
            if candidate.is_file():
                parts = name.split('.')
                target = base.joinpath(*parts)
                for full in (target.with_suffix('.py'), target / '__init__.py'):
                    if full.is_file():
                        return full
                return candidate
    return None


def literal_paths(tree):
    """Repo-relative paths named by string constants, joined with / or not."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            value = node.value.strip()
            if value.startswith(PREFIXES) and ' ' not in value and '\n' not in value:
                found.add(value.rstrip('/'))
    return found


def closure():
    """(modules, named paths) reachable from every placement exporter and the worker."""
    entries = {ROOT / path for path in ORCHESTRATION}
    for jobs in JOBS.values():
        for _, exporter, _ in jobs:
            entries.add(ROOT / 'python/tools/aot' / exporter)
    pending, modules, named = list(entries), set(), set()
    while pending:
        path = pending.pop()
        if path in modules:
            continue
        modules.add(path)
        if path == ROOT / 'python/tools/aot/live_programs/__init__.py':
            pending.extend(sorted(p for p in path.parent.glob('*.py') if p != path))
        tree = ast.parse(path.read_text(), filename=str(path))
        named |= literal_paths(tree)
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module, *(f'{node.module}.{alias.name}' for alias in node.names)]
            elif isinstance(node, ast.ImportFrom) and node.level:
                names = [(node.module or '')]
            for name in names:
                found = module_path(name, path.parent) if name else None
                if found is not None and found.is_relative_to(ROOT) and 'third_party' not in found.parts:
                    pending.append(found)
    return modules, named


def relative(path):
    return str(path.relative_to(ROOT))


def test_placement_job_specs_match_what_the_exporters_derive():
    spec = importlib.util.spec_from_file_location('placement_jobs_check', ROOT / 'scripts/build/export-placement-inputs.py')
    publisher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(publisher)
    assert JOBS == publisher.derived_jobs(), (
        'scripts/build/placement-jobs.json is stale: python3 scripts/build/export-placement-inputs.py --write-jobs')
    # --p3c-k3-kv must only be attached to jobs that actually export MiMo, Step-5 or Muse.
    for kind, jobs in JOBS.items():
        for name, _, extra in jobs:
            has_p3c_flag = '--p3c-k3-kv' in extra
            geom = extra[extra.index('--geometry') + 1].split(',') if '--geometry' in extra else []
            expects_p3c = name == 'programs' and any(g == 'all' or g.startswith(('mimo', 'step5', 'muse')) for g in geom)
            assert has_p3c_flag == expects_p3c, (kind, name, extra)


def test_the_jobs_build_both_slot_classes_of_nemochonk_with_int8_decode():
    """#1477: a NemoChonk checkpoint has no cap on its codes, and its experts decode in INT8 on the cards."""
    registry = _publisher().load('placement_fitq_jobs', ROOT / 'python/tools/lib/_fitq_aot.py')
    jobs = {name: (exporter, args) for name, exporter, args in JOBS['all']}
    for geometry in ('nemochonk_nano', 'nemochonk_flash'):
        for menu in registry.FITQ_SLOT_CLASSES.values():
            exporter, args = jobs[f'exl3/exl3-{geometry}-k{registry.FITQ_SLOT_TAGS[menu]}-fitq']
            assert exporter == 'package_exl3_aot.py'
            assert args[args.index('--bits') + 1] == ','.join(map(str, menu))
            assert args[args.index('--role') + 1] == 'coordinator' and '--fitq-a8-decode' in args
    nano_fp8_exporter, nano_fp8_args = jobs['fp8/fp8-nemochonk_nano']
    assert nano_fp8_exporter == 'package_fp8_moe_aot.py'
    assert nano_fp8_args[nano_fp8_args.index('--layouts') + 1] == 'tp1,tp2'
    assert nano_fp8_args[nano_fp8_args.index('--role') + 1] == 'coordinator'


@pytest.mark.parametrize('config, family, geometry, slot, sparks', [
    ('glm53-flash-fitq2-4bpw-auto-min', 'glm5_flash', 'glmf', 'X', 1),
    ('glm53-flash-fitq2-4bpw-auto-max', 'glm5_flash', 'glmf', 'X', 0),
    ('hy4.1-flash-fitq2-4bpw-1rtx-1spark', 'hy4_flash', 'hy4f', 'X', 1),
    ('hy4.1-flash-fitq2-4bpw-min', 'hy4_flash', 'hy4f', 'X', 0),
    ('hy4.1-flash-fitq2-4bpw-max', 'hy4_flash', 'hy4f', 'X', 0),
    ('hy4.1-flash-fitq2-k4-min', 'hy4_flash', 'hy4f', 'X', 0),
    ('glm54-fitq2-2bpw-min', 'glm54', 'glm', 'M', 2),
    ('glm54-fitq2-2bpw-max', 'glm54', 'glm', 'M', 4),
    ('glm54-fitq2-3.25bpw-1rtx-4spark', 'glm54', 'glm', 'X', 4),
    ('glm54-fitq2-3.25bpw-max', 'glm54', 'glm', 'X', 4),
    ('glm54-fitq2-k4-max', 'glm54', 'glm', 'X', 4),
    ('glm54-fitq2-k4-1rtx-4spark', 'glm54', 'glm', 'X', 4)])
def test_a_fitq2_config_selects_its_slot_class_without_the_package(tmp_path, monkeypatch, config, family, geometry, slot,
                                                                   sparks):
    """#1187: the job list must not depend on whether the published package is installed on the host."""
    publisher = _publisher()
    scope = publisher.load('placement_scope', ROOT / 'scripts/build/release-scope.py')
    config = f'examples/configs/{config}.config'
    assert config in publisher.live_configs()
    wip, installed = scope.scopes_module(ROOT), None
    if wip.checkpoint_snapshot(wip.read_config(ROOT / config)) is not None:
        installed = scope.entry_scopes(ROOT, {'config': config, 'set': {}})[2]
    monkeypatch.setenv('HF_HOME', str(tmp_path))
    monkeypatch.setenv('HF_HUB_OFFLINE', '1')
    found, _, scopes = scope.entry_scopes(ROOT, {'config': config, 'set': {}})
    package = scopes['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES']
    registry = wip._load_fitq_aot_registry()
    menu = registry.FITQ_SLOT_CLASSES[slot]
    assert found == family and package == f'{geometry}:exl3-k{registry.FITQ_SLOT_TAGS[menu]}-fitq'
    assert scopes[f'CUTEAFD_WIP_{wip.PROGRAM_SWITCHES[family]}_AOT'] == 'ON'
    assert scopes['CUTEAFD_WIP_EXPERT_FAMILIES'] == (package if sparks else '')
    if installed:  # The vision programs are in every release image.
        assert {**installed, 'CUTEAFD_WIP_VISION_ATTENTION_AOT': scopes['CUTEAFD_WIP_VISION_ATTENTION_AOT']} == scopes
    exporter, args = {name: job for name, *job in JOBS['all']}['exl3/exl3-' + package.replace(':exl3-', '-')]
    assert exporter == 'package_exl3_aot.py'
    assert args[args.index('--bits') + 1] == ','.join(map(str, menu))
    # Only the published revision is known without its files.
    with pytest.raises(ValueError, match=r'config\.json .*is missing|config\.json is missing'):
        scope.entry_scopes(ROOT, {'config': config, 'set': {'MODEL_REVISION': 'a' * 40}})
    if sparks:
        worlds = scope.FITQ_SPARK_WORLDS
        assert sparks in worlds and 3 in worlds and 5 in worlds
        for world in (3, 5, 7, 8):
            _, _, odd = scope.entry_scopes(ROOT, {'config': config, 'set': {'SPARK_COUNT': str(world)}})
            assert odd['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == f'{geometry}:fitq={world}'
        with pytest.raises(ValueError, match=re.escape(f'require Spark TP in {worlds}')):
            scope.entry_scopes(ROOT, {'config': config, 'set': {'SPARK_COUNT': '9'}})


def test_ernie55f_ordinary_and_target_candidate_placement_are_exact():
    publisher = _publisher()
    ordinary = {name: (exporter, args) for name, exporter, args in JOBS['all']}
    args = ordinary['programs'][1]
    assert 'ernie55f' in args[args.index('--geometry') + 1].split(',')
    assert 'ernie55f' in args[args.index('--dense-trellis-families') + 1].split(',')
    assert ordinary['exl3/exl3-ernie55f-k45-mul1'] == (
        'package_exl3_aot.py', ['--geometry', 'ernie55f', '--bits', '4,5',
        '--capacities', publisher.compare.EXL3_CAPACITIES, '--role', 'coordinator', '--codebook', 'mul1'])
    assert all('ernie55f' not in arg for _, _, extra in JOBS['v4'] for arg in extra)
    assert publisher.export_jobs(ernie55f_target=True) == [
        ('programs', 'export_b12x_dsv4_aot.py', [
            '--geometry', 'ernie55f,dense_trellis_k6', '--max-context', '1048576',
            '--decode-rows', '64', '--prefill-rows', '4096', '--dense-trellis-families', 'ernie55f']),
        ('exl3/exl3-ernie55f-k45-mul1', 'package_exl3_aot.py', [
            '--geometry', 'ernie55f', '--bits', '4,5', '--capacities', publisher.compare.EXL3_CAPACITIES,
            '--role', 'coordinator', '--codebook', 'mul1']),
    ]


def test_ernie55f_target_requires_separate_verified_source_and_lock(tmp_path, monkeypatch):
    publisher = _publisher()
    for key in ('CUTEAFD_SPARKINFER_SOURCE_DIR', 'CUTEAFD_SPARKINFER_LOCK_FILE'):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match='requires both'):
        publisher.target_candidate_source()
    monkeypatch.setenv('CUTEAFD_SPARKINFER_SOURCE_DIR', str(publisher.ROOT / 'third_party/sparkinfer'))
    monkeypatch.setenv('CUTEAFD_SPARKINFER_LOCK_FILE', str(publisher.ROOT / 'third_party/sparkinfer.lock.json'))
    with pytest.raises(ValueError, match='separately staged'):
        publisher.target_candidate_source()
    source, lock_path = tmp_path / 'source', tmp_path / 'candidate-lock.json'
    source.mkdir()
    lock = {'revision': 'a' * 40, 'source_tree_sha256': 'b' * 64}
    published = json.loads((ROOT / 'third_party/sparkinfer.lock.json').read_text())
    monkeypatch.setenv('CUTEAFD_SPARKINFER_SOURCE_DIR', str(source))
    monkeypatch.setenv('CUTEAFD_SPARKINFER_LOCK_FILE', str(lock_path))
    def verify(s, p):
        assert (s, p) == (source, lock_path)
        return json.loads(p.read_text())
    monkeypatch.setattr(publisher.compare, 'load_file', lambda *args: type('Verifier', (), {'verify': staticmethod(verify)}))
    for invalid in ({**lock, 'revision': published['revision']}, {**lock, 'source_tree_sha256': published['source_tree_sha256']}):
        lock_path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match='published fork'):
            publisher.target_candidate_source()
    lock_path.write_text(json.dumps(lock))
    assert publisher.target_candidate_source() == (source, lock_path, lock)


@pytest.mark.parametrize('wrong_provenance', [False, True])
def test_ernie55f_target_staging_uses_candidate_provenance_not_publication(tmp_path, monkeypatch, wrong_provenance):
    publisher = _publisher()
    monkeypatch.setattr(publisher, 'admit_placement_workers', lambda requested: 1)
    source, lock_path = tmp_path / 'source', tmp_path / 'candidate-lock.json'
    lock = {'revision': 'a' * 40, 'source_tree_sha256': 'b' * 64}
    monkeypatch.setattr(publisher, 'target_candidate_source', lambda: (source, lock_path, lock))
    monkeypatch.setattr(publisher, 'source_hashes', lambda kind: {})
    monkeypatch.setattr(publisher.compare, 'load_file', lambda *args: type('F', (), {'check_path': staticmethod(lambda p: None)}))
    monkeypatch.setattr(publisher, 'worker_command', lambda payload, _: ['worker', json.dumps(payload)])
    seen = []
    def fake_worker(command, *, env, **kwargs):
        payload = json.loads(command[-1])
        assert env['CUTEAFD_SPARKINFER_SOURCE_DIR'] == str(source)
        assert env['CUTEAFD_SPARKINFER_LOCK_FILE'] == str(lock_path)
        assert env['CUDA_VISIBLE_DEVICES'] == ''
        assert not payload.get('program_records')
        seen.append(payload['exporter'])
        (Path(payload['output']) / 'comparison-context.json').write_text(json.dumps({
            'sparkinfer_revision': 'old-pin' if wrong_provenance else lock['revision'],
            'source_tree_sha256': lock['source_tree_sha256'],
            'cuda_initialized': False, 'capability': [12, 0],
            'exporter': payload['exporter'], 'args': payload['args'],
        }))
    monkeypatch.setattr(publisher.subprocess, 'run', fake_worker)
    staging = tmp_path / 'stage'
    if wrong_provenance:
        with pytest.raises(ValueError, match='worker provenance mismatch'):
            publisher.stage_target_candidate(staging, 30, 1)
        assert not (staging / 'INPUTS.json').exists()
        assert not (staging / 'CANDIDATE_INPUTS.json').exists()
        return
    publisher.stage_target_candidate(staging, 30, 1)
    assert seen == ['export_b12x_dsv4_aot.py', 'package_exl3_aot.py']
    assert not (staging / 'INPUTS.json').exists()
    data = json.loads((staging / 'CANDIDATE_INPUTS.json').read_text())
    assert data['scope'] == 'ernie55f-target'
    assert data['sparkinfer_revision'] == lock['revision']
    assert data['source_tree_sha256'] == lock['source_tree_sha256']
    assert len(data['exports']) == 2
    assert len(data['files']) == 2


def test_ernie55f_target_rejects_publication_options(tmp_path, monkeypatch):
    publisher = _publisher()
    monkeypatch.setattr(publisher.sys, 'argv', ['export-placement-inputs.py', '--ernie55f-target',
                                               '--staging', str(tmp_path / 'stage'), '--output', str(tmp_path / 'pub')])
    with pytest.raises(SystemExit) as error:
        publisher.main()
    assert error.value.code == 2


@pytest.mark.parametrize('kind', ['all', 'v4'])
def test_compiled_tier_covers_the_full_static_closure_of_the_exporters(kind):
    modules, named = closure()
    listed = set(SOURCES['compiled'][kind])
    missing_modules = sorted(relative(path) for path in modules if relative(path) not in listed)
    assert not missing_modules, f'add to placement-sources.json compiled.{kind}: {missing_modules}'
    files = {path for path in named if (ROOT / path).is_file()}
    missing_files = sorted(path for path in files if path not in listed and not path.startswith(NOT_INPUTS))
    assert not missing_files, f'exporters name repo files outside compiled.{kind}: {missing_files}'


def test_listed_sources_exist_and_tiers_are_disjoint():
    for kind in ('all', 'v4'):
        compiled = SOURCES['compiled'][kind]
        selection = SOURCES['selection'][kind]['files']
        assert compiled == sorted(set(compiled)) and all((ROOT / path).is_file() for path in compiled + selection)
        assert not set(compiled) & set(selection)
    assert set(SOURCES['compiled']['v4']) <= set(SOURCES['compiled']['all'])


def test_qualify_bench_and_hf_tools_are_outside_the_closure():
    modules, _ = closure()
    assert not [path for path in modules if path.is_relative_to(ROOT / 'python/tools') and
                path.relative_to(ROOT / 'python/tools').parts[0] in ('qualify', 'bench', 'hf')]


def test_closure_walk_sees_module_level_function_level_and_transitive_imports(tmp_path, monkeypatch):
    lib, aot = tmp_path / 'python/tools/lib', tmp_path / 'python/tools/aot'
    for directory in (lib, aot):
        directory.mkdir(parents=True)
    (aot / 'export_x_aot.py').write_text('import helper_a\ndef run():\n    from helper_b import value\n')
    (lib / 'helper_a.py').write_text('import os\nimport helper_c\n')
    (lib / 'helper_b.py').write_text('PATH = "scripts/build/layout.json"\n')
    (lib / 'helper_c.py').write_text('')
    (lib / 'unused.py').write_text('')
    monkeypatch.setattr(__import__('sys').modules[__name__], 'ROOT', tmp_path)
    monkeypatch.setattr(__import__('sys').modules[__name__], 'SEARCH', (lib, aot))
    monkeypatch.setattr(__import__('sys').modules[__name__], 'ORCHESTRATION', ())
    monkeypatch.setattr(__import__('sys').modules[__name__], 'JOBS', {'all': [['x', 'export_x_aot.py', []]], 'v4': []})
    modules, named = closure()
    assert {relative(path) for path in modules} == {'python/tools/aot/export_x_aot.py', 'python/tools/lib/helper_a.py',
                                                    'python/tools/lib/helper_b.py', 'python/tools/lib/helper_c.py'}
    assert 'scripts/build/layout.json' in named


def _publisher():
    spec = importlib.util.spec_from_file_location('reattest_publisher', ROOT / 'scripts/build/export-placement-inputs.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('requested,available,host_limit,local_limit,expected', [
    (16, 95, '16', None, 3),              # memory caps an oversized explicit request
    (2, 150, '16', None, 2),              # tighter explicit CLI request wins
    (16, 150, '2', None, 2),              # tighter host limit wins
    (16, 150, '16', '1', 1),              # tighter package env limit wins
    (None, 60, '16', '12', 2),            # same cap for the default
    (None, 30, '16', '12', 1),            # exact minimum, no rounding up
])
def test_placement_worker_admission_respects_memory_and_operator_caps(
        monkeypatch, requested, available, host_limit, local_limit, expected):
    publisher = _publisher()
    monkeypatch.setattr(publisher, 'placement_memory_available', lambda: available * 1024**3)
    monkeypatch.setenv('CUTEAFD_EXPORT_HOST_WORKERS', host_limit)
    if local_limit is None:
        monkeypatch.delenv('CUTEAFD_EXPORT_JOBS', raising=False)
    else:
        monkeypatch.setenv('CUTEAFD_EXPORT_JOBS', local_limit)
    assert publisher.admit_placement_workers(requested) == expected


@pytest.mark.parametrize('requested', [None, 1, 128])
def test_placement_worker_admission_refuses_subminimum_budget(monkeypatch, requested):
    publisher = _publisher()
    monkeypatch.setattr(publisher, 'placement_memory_available', lambda: 30 * 1024**3 - 1)
    with pytest.raises(ValueError, match='at least 30 GiB'):
        publisher.admit_placement_workers(requested)


@pytest.mark.parametrize('requested', [0, -1])
def test_placement_worker_admission_rejects_invalid_requested_count(monkeypatch, requested):
    publisher = _publisher()
    monkeypatch.setattr(publisher, 'placement_memory_available',
                        lambda: pytest.fail('invalid request must not sample memory'))
    with pytest.raises(ValueError, match='--workers must be positive'):
        publisher.admit_placement_workers(requested)


@pytest.mark.parametrize('error', [OSError('unreadable meminfo'), ValueError('malformed MemAvailable')])
def test_placement_worker_admission_fails_closed_on_invalid_memory(monkeypatch, error):
    publisher = _publisher()
    def read_failure():
        raise error
    monkeypatch.setattr(publisher, 'placement_memory_available', read_failure)
    with pytest.raises(ValueError, match='requires valid MemAvailable/cgroup headroom'):
        publisher.admit_placement_workers(8)


def test_placement_worker_admission_refuses_all_compile_entrypoints_before_staging(tmp_path, monkeypatch):
    publisher = _publisher()
    monkeypatch.setattr(publisher, 'placement_memory_available', lambda: 0)
    monkeypatch.setattr(publisher.compare, 'load_file', lambda *args: publisher)
    dest, stage = tmp_path / 'output', tmp_path / 'staging'
    monkeypatch.delenv('PEERSWARM_PLACEMENT_ADMISSION', raising=False)
    with pytest.raises(ValueError, match='admitted CPU'):
        publisher.publish(dest, stage, 30, 8)
    assert not dest.exists() and not stage.exists()
    for action in (
        lambda: publisher.stage_target_candidate(stage, 30, 8),
        lambda: publisher.compare.v4_placement_inputs(dest, stage, 30, 8),
    ):
        with pytest.raises(ValueError, match='at least 30 GiB'):
            action()
        assert not dest.exists() and not stage.exists()


@pytest.mark.parametrize('mode,expected_workers', [
    ('all-programs', 8), ('all-heavy', 2), ('v4', 3), ('target', 2),
])
def test_placement_compile_entrypoint_uses_admitted_pool(tmp_path, monkeypatch, mode, expected_workers):
    from types import SimpleNamespace

    publisher = _publisher()
    monkeypatch.setattr(publisher, 'placement_memory_available', lambda: 95 * 1024**3)
    monkeypatch.setenv('CUTEAFD_EXPORT_HOST_WORKERS', '16')
    monkeypatch.delenv('CUTEAFD_EXPORT_JOBS', raising=False)
    monkeypatch.delenv('CUTEAFD_PLACEMENT_PROGRAM_WORKERS', raising=False)
    monkeypatch.setattr(publisher, 'source_hashes', lambda kind: {})
    monkeypatch.setattr(publisher, 'require_job_specs', lambda: None)
    monkeypatch.setattr(publisher, 'target_candidate_source', lambda: (tmp_path / 'source',
                        tmp_path / 'lock', {'revision': 'pinned', 'source_tree_sha256': 'pinned-tree'}))
    monkeypatch.setattr(publisher.compare, 'load_file', lambda name, path:
                        publisher if name == 'v4_publication_records' else SimpleNamespace(check_path=lambda p: None))
    if mode.startswith('all-'):
        jobs = ([('programs', 'exporter', ['--geometry', 'test'])] if mode == 'all-programs'
                else [('exl3/test', 'package_exl3_aot.py', [])])
        monkeypatch.setattr(publisher, 'export_jobs', lambda: jobs)
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
        G = 1024**3
        receipt = publisher.placement_host_plan(128*G, 128*G, 2, 16)
        monkeypatch.setenv('PEERSWARM_PLACEMENT_ADMISSION', json.dumps(receipt))
        monkeypatch.setattr(publisher, 'placement_container_limits', lambda: 68*G)
        monkeypatch.setattr(publisher, 'placement_cpu_limit', lambda: 16)
        publisher.sys.path.insert(0, str(ROOT / 'python/tools/lib'))
        import allocatable_memory
        monkeypatch.setattr(allocatable_memory, 'host_allocatable_memory', lambda: 64*G)

    class PoolObserved(Exception):
        pass

    def pool_probe(*, max_workers):
        assert max_workers == expected_workers
        raise PoolObserved

    # Stop at actual pool construction. No exporter, compiler, or worker is
    # invoked: each publication path must use the independently measured cap.
    monkeypatch.setattr(publisher, 'ThreadPoolExecutor', pool_probe)
    monkeypatch.setattr(publisher.compare, 'ThreadPoolExecutor', pool_probe)
    dest, stage = tmp_path / 'output', tmp_path / 'staging'
    with pytest.raises(PoolObserved):
        if mode.startswith('all-'):
            publisher.publish(dest, stage, 30, 8)
        elif mode == 'v4':
            publisher.compare.v4_placement_inputs(dest, stage, 30, 8)
        else:
            publisher.stage_target_candidate(stage, 30, 8)
    assert not (dest / 'INPUTS.json').exists()
    assert not (stage / 'CANDIDATE_INPUTS.json').exists()


def test_placement_metadata_only_commands_need_no_memory_admission(tmp_path, monkeypatch):
    publisher = _publisher()
    def no_compilation():
        pytest.fail('metadata-only invocation unexpectedly measured compiler memory')
    monkeypatch.setattr(publisher, 'placement_memory_available', no_compilation)
    monkeypatch.setattr(publisher, 'admitted_placement_workers', lambda _: no_compilation())
    jobs = tmp_path / 'placement-jobs.json'
    monkeypatch.setattr(publisher, 'JOBS', jobs)
    monkeypatch.setattr(publisher, 'derived_jobs', lambda: {'all': []})
    monkeypatch.setattr(publisher.sys, 'argv', ['export-placement-inputs.py', '--write-jobs'])
    publisher.main()
    assert json.loads(jobs.read_text()) == {'all': []}
    reattest_calls = []
    monkeypatch.setattr(publisher, 'reattest', lambda *args: reattest_calls.append(args))
    monkeypatch.setattr(publisher.sys, 'argv', ['export-placement-inputs.py', '--output', str(tmp_path / 'new'),
                                               '--reattest-from', str(tmp_path / 'old')])
    publisher.main()
    assert reattest_calls == [(tmp_path / 'new', tmp_path / 'old', 'all')]


def _source_publication(publisher, path, fingerprint):
    (path / 'share').mkdir(parents=True)
    (path / 'share/PROGRAMS.json').write_text('{"schema": 1, "programs": []}')
    (path / 'CHANGES.json').write_text('{"leaks": []}')
    files = {'share/PROGRAMS.json': publisher.compare.sha((path / 'share/PROGRAMS.json').read_bytes())}
    lock = json.loads((ROOT / 'third_party/sparkinfer.lock.json').read_text())
    (path / 'INPUTS.json').write_text(json.dumps({'schema': 1, 'engine_commit': 'a' * 40, 'sparkinfer_revision': lock['revision'],
                                                  'source_tree_sha256': lock['source_tree_sha256'], **fingerprint,
                                                  'exports': [], 'files': files, 'program_records': {}}, indent=2))


def test_reattest_copies_compiled_bytes_and_records_the_checkouts_selection_tier(tmp_path, monkeypatch):
    publisher = _publisher()
    monkeypatch.setattr(publisher.compare, 'load_file', lambda name, path: type('F', (), {'check_path': staticmethod(lambda p: None)}))
    ours = publisher.source_hashes('all')
    source, output = tmp_path / 'store' / ('a' * 40), tmp_path / 'store' / ('b' * 40)
    _source_publication(publisher, source, {**ours, 'selection_sources_sha256': {'examples/configs/old.config': 'x'}})
    (source / 'lib/fp8/fp8-pkg/tp1').mkdir(parents=True)
    publisher.reattest(output, source)
    # Empty package directories are planner inputs too: the copy keeps them.
    assert (output / 'lib/fp8/fp8-pkg/tp1').is_dir()
    metadata = json.loads((output / 'INPUTS.json').read_text())
    assert metadata['selection_sources_sha256'] == ours['selection_sources_sha256']
    assert metadata['engine_sources_sha256'] == ours['engine_sources_sha256']
    assert metadata['reattested_from']['engine_commit'] == 'a' * 40
    assert (output / 'share/PROGRAMS.json').read_bytes() == (source / 'share/PROGRAMS.json').read_bytes()
    assert metadata['files'] == json.loads((source / 'INPUTS.json').read_text())['files']
    # A different compiled tier, a modified source file or a current link is refused.
    for case in ('compiled', 'modified', 'current'):
        other = tmp_path / case / ('a' * 40)
        fingerprint = {**ours, 'engine_sources_sha256': {'x': 'y'}} if case == 'compiled' else ours
        _source_publication(publisher, other, fingerprint)
        if case == 'modified':
            (other / 'share/PROGRAMS.json').write_text('tampered')
        target = tmp_path / case / ('current' if case == 'current' else 'c' * 40)
        with pytest.raises(ValueError, match='compiled tier differs|differs from its INPUTS|land-pr'):
            publisher.reattest(target, other)
        assert not (target / 'INPUTS.json').exists()


def test_placement_worker_large_selection_survives_exec_and_cache_keys(tmp_path, monkeypatch):
    import subprocess
    import sys

    publisher = _publisher()
    labels = [f"geometry_{row:05d}_retained_native_program" for row in range(5000)]
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", "off")
    monkeypatch.setenv("CUTEAFD_EXPORT_HOST_WORKERS", "1")
    monkeypatch.setenv("CUTEAFD_EXPORT_JOBS", "1")
    monkeypatch.setenv("CUTEAFD_EXPORT_SLOT_DIR", str(tmp_path / 'slots'))
    monkeypatch.setenv("CUTEAFD_EXPORT_HOST_SLOT_DIR", str(tmp_path / 'slots'))
    command = publisher.worker_command({"output": str(tmp_path), "selected_objects": labels}, tmp_path)
    assert max(map(len, command)) < 4096
    request = Path(command[-1])
    assert len(request.read_bytes()) > 131072
    observed = []
    monkeypatch.setattr(publisher.compare, "worker", lambda payload, *, placement_mode: observed.append((payload, placement_mode)))
    monkeypatch.setattr(publisher, 'placement_memory_available',
                        lambda: pytest.fail('child worker must use its parent admission'))
    monkeypatch.setattr(sys, "argv", command[1:])
    publisher.main()
    assert observed == [({"output": str(tmp_path), "selected_objects": labels}, True)]
    request.write_bytes(b"{}")
    refused = subprocess.run(command, capture_output=True, text=True)
    assert refused.returncode and "checksum mismatch" in refused.stderr
