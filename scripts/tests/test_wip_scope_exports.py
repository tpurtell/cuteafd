"""WIP builds export only what their scope's cards run: V4.1 and vision follow the scope (CPU only)."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
from pathlib import Path
import subprocess
import sys

import pytest

from launcher_sandbox import seed_exl3_index

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts/lib'))
import wip_aot_scopes as aot  # noqa: E402

V41_COORDINATOR = ('V41_LOCAL_EXPERT', 'V41_TP2_EXPERT', 'V41_FP8', 'V41_ATTENTION', 'V41_HC_LAGGED', 'V41_NARROW')
SCOPE_KEYS = ('V41_AOT', 'VISION_ATTENTION_AOT', 'KIMIK3_AOT', 'GLMF_AOT', 'MUSE_AOT')


def scopes(family, model, count, **extra):
    if 'EXL3' in model or family in ('kimi_k3', 'muse_spark', 'mistral_large4'):
        seed_exl3_index(os.environ['HF_HOME'], 'test/' + model)
    _, derived = aot.config_scopes(dict(FAMILY=family, MODEL_ID='test/' + model, SPARK_COUNT=str(count),
                                        RTX_GPUS='1', **extra))
    return derived


def test_kimi_pmul_scope_uses_mc_selected_routed_codec(tmp_path):
    import hashlib
    import json
    from mc_manifest import view_fingerprint
    # Typed routed fields of the published MC package at 958dfca1.
    routed = {"bits": 1.5, "codebook": "pmul1x-f16", "format": "exlr8-v4", "layout": "native-unit",
              "tensor_namespace": "language_model.model.layers.{layer}.block_sparse_moe.experts.exlr8.", "width": "k1p5"}
    q = {"quant_method": "exlr8", "format": "exlr8-v4", "checkpoint_format": "exlr8-v4", "routed_experts": routed}
    config = {"quantization_config": q, "text_config": {"quantization_config": q.copy()}}
    manifest = {"required_features": ["exlr8-pmul1x-f16-k1p5"], "shared_inventory_sha256": "0" * 64, "variants": []}
    def install(view, name, config):
        raw = json.dumps(config).encode()
        (tmp_path / name).write_bytes(raw)
        hashes = {name: hashlib.sha256(raw).hexdigest()}
        manifest["variants"] = [v for v in manifest["variants"] if v["name"] != view]
        manifest["variants"].append({"name": view, "config": name, "metadata_sha256": hashes,
                                     "fingerprint": view_fingerprint(view, manifest["shared_inventory_sha256"], hashes)})
        (tmp_path / "cuteafd-mc.json").write_text(json.dumps(manifest))
    install("original", "config.json", config)
    install("k8-compact", "config.k8.json", config)
    values = {"MODEL_ID": str(tmp_path), "CORE_VIEW": "k8-compact", "SPARK_COUNT": "6"}
    card = {"family": "kimi_k3", "resolved_values": values}
    derived = aot.family_scopes([card], None)
    assert derived["CUTEAFD_WIP_KIMIK3_AOT"] == "ON"
    assert derived["CUTEAFD_WIP_REQUIRES_PMUL"] == "1"
    assert derived["CUTEAFD_WIP_EXPERT_FAMILIES"] == derived["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == ""
    assert derived["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""
    (tmp_path / "config.k8.json").write_text("{}")
    with pytest.raises(ValueError, match="config digest mismatch"):
        aot.family_scopes([card], None)
    for quant in (dict(q, bits=2), dict(q, bits=1.5, routed_experts={k: v for k, v in routed.items() if k != "bits"})):
        install("k8-compact", "config.k8.json", dict(config, quantization_config=quant))
        with pytest.raises(ValueError, match="invalid Kimi PMUL routed codec"):
            aot.family_scopes([card], None)
    install("k8-compact", "config.k8.json", dict(config, quantization_config=dict(q, bits=1.5)))
    assert aot.family_scopes([card], None)["CUTEAFD_WIP_REQUIRES_PMUL"] == "1"
    config["text_config"]["quantization_config"]["routed_experts"] = dict(routed, width="k2")
    install("k8-compact", "config.k8.json", config)
    with pytest.raises(ValueError, match="invalid Kimi PMUL routed codec"):
        aot.family_scopes([card], None)


def test_kimi_pmul_scope_supports_native_exlr8_v4_manifest(tmp_path):
    import struct
    # Offline scope derivation (no snapshot present): EXLR8_MANIFEST selects PMUL, never GLM EXLR8 v2.
    offline_card = {"family": "kimi_k3", "resolved_values": {
        "MODEL_ID": "kindlingai/Kimi-K3.1-Pro-exlr8-k1p5", "EXLR8_MANIFEST": "k1p5", "SPARK_COUNT": "6", "RTX_GPUS": "2"}}
    derived = aot.family_scopes([offline_card], None)
    assert derived["CUTEAFD_WIP_KIMIK3_AOT"] == "ON"
    assert derived["CUTEAFD_WIP_REQUIRES_PMUL"] == "1"
    assert "CUTEAFD_WIP_EXLR8_AOT" not in derived
    assert derived["CUTEAFD_WIP_EXPERT_FAMILIES"] == derived["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == ""
    assert derived["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""

    # Local synthetic native EXLR8 v4 Kimi snapshot validates header + manifest and rejects CORE_VIEW != original.
    (tmp_path / "experts").mkdir()
    (tmp_path / "manifests").mkdir()
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "kimi_k31", "architectures": ["KimiK31ForConditionalGeneration"]}))
    header = json.dumps({"__metadata__": {"format": "exlr8-v4", "scheme": "exlr8-trellis-v4", "model": "KimiK31ForConditionalGeneration"}}).encode()
    (tmp_path / "experts/exlr8-layer-001.index.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    manifest = {"format": "exlr8-v4-manifest", "name": "k1p5", "version": "1",
                "requires": {"trellis": ["k1p5 pmul1x-f16", "k2 pmul1x-f16"], "stores": [], "mixing": "none"}}
    (tmp_path / "manifests/exlr8-manifest-k1p5.json").write_text(json.dumps(manifest))

    local_card = {"family": "kimi_k3", "resolved_values": {
        "MODEL_ID": str(tmp_path), "EXLR8_MANIFEST": "k1p5", "SPARK_COUNT": "6", "RTX_GPUS": "2"}}
    local_derived = aot.family_scopes([local_card], None)
    assert local_derived["CUTEAFD_WIP_KIMIK3_AOT"] == "ON"
    assert local_derived["CUTEAFD_WIP_REQUIRES_PMUL"] == "1"
    assert "CUTEAFD_WIP_EXLR8_AOT" not in local_derived

    with pytest.raises(ValueError, match="requires EXLR8_MANIFEST"):
        aot.family_scopes([{"family": "kimi_k3", "resolved_values": {"MODEL_ID": str(tmp_path), "SPARK_COUNT": "6"}}], None)
    with pytest.raises(ValueError, match="requires CORE_VIEW=original"):
        aot.family_scopes([{"family": "kimi_k3", "resolved_values": {
            "MODEL_ID": str(tmp_path), "EXLR8_MANIFEST": "k1p5", "CORE_VIEW": "k8-compact", "SPARK_COUNT": "6"}}], None)
    with pytest.raises(ValueError, match="missing EXLR8 v4 manifest"):
        aot.family_scopes([{"family": "kimi_k3", "resolved_values": {
            "MODEL_ID": str(tmp_path), "EXLR8_MANIFEST": "bogus", "SPARK_COUNT": "6"}}], None)


def test_kimi_scope_requests_shared_vision_but_no_v41_exports():
    derived = scopes('kimi_k3', 'Kimi-K3-EXL3-K2', 6)
    assert derived['CUTEAFD_WIP_KIMIK3_AOT'] == 'ON'
    assert 'CUTEAFD_WIP_V41_AOT' not in derived
    assert derived['CUTEAFD_WIP_VISION_ATTENTION_AOT'] == 'ON'
    assert derived['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'kimik3:exl3-k23'


@pytest.mark.parametrize('count,roles', [(4, ''), (6, 'tp6'), (0, '')])
def test_v41_scope_requests_v41_exports_only(count, roles):
    derived = scopes('deepseek_v41', 'DeepSeek-V4.1-Flash', count)
    assert derived['CUTEAFD_WIP_V41_AOT'] == 'ON'
    assert derived['CUTEAFD_WIP_SPARK_TP_ROLES'] == roles
    # V4.1 serves its tower through its own kernels, not the shared vision exports.
    assert 'CUTEAFD_WIP_VISION_ATTENTION_AOT' not in derived


@pytest.mark.parametrize('family,model', [('glm5_flash', 'GLM-5.3-Flash-NVFP4'), ('qwen4', 'Qwen3.8-Flash-Next-EXL3'),
                                          ('muse_spark', 'Muse-Spark-Open-EXL3-K4-Core-K6'),
                                          ('mistral_large4', 'Mistral-Large-4-EXL3-K4'),
                                          ('minimax_m3', 'MiniMax-M3.1-Flash'), ('kimi_k3', 'Kimi-K3-EXL3-K2'),
                                          ('inkling2', 'Inkling-2-Small-MXFP8'), ('step5', 'Step-5-Preview')])
def test_vision_families_request_vision_unless_off(family, model):
    assert scopes(family, model, 4)['CUTEAFD_WIP_VISION_ATTENTION_AOT'] == 'ON'
    assert 'CUTEAFD_WIP_VISION_ATTENTION_AOT' not in scopes(family, model, 4, VISION='off')
    assert 'CUTEAFD_WIP_V41_AOT' not in scopes(family, model, 4)


@pytest.mark.parametrize('family,model', [('mimo_v2', 'MiMo-V2.6-Pro'), ('glm5', 'GLM-5.3-EXL3-K4'),
                                          ('deepseek_v4', 'DeepSeek-V4-Flash')])
def test_towers_without_shared_vision_attention_request_none(family, model):
    derived = scopes(family, model, 4)
    assert 'CUTEAFD_WIP_VISION_ATTENTION_AOT' not in derived and 'CUTEAFD_WIP_V41_AOT' not in derived


def test_card_union_carries_each_cards_switches():
    seed_exl3_index(os.environ['HF_HOME'], 'test/Kimi-K3-EXL3-K2')
    cards = [dict(family='kimi_k3', name='kimi', config='k'), dict(family='deepseek_v41', name='v41', config='v'),
             dict(family='glm5_flash', name='glmf', config='g')]
    configs = dict(k=dict(MODEL_ID='test/Kimi-K3-EXL3-K2', SPARK_COUNT='6'),
                   v=dict(MODEL_ID='test/DeepSeek-V4.1-Flash', SPARK_COUNT='6'),
                   g=dict(MODEL_ID='test/GLM-5.3-Flash-NVFP4', SPARK_COUNT='4'))
    derived = aot.family_scopes(cards, configs.__getitem__)
    assert {key: derived.get('CUTEAFD_WIP_' + key) for key in SCOPE_KEYS} == dict(
        V41_AOT='ON', VISION_ATTENTION_AOT='ON', KIMIK3_AOT='ON', GLMF_AOT='ON', MUSE_AOT=None)


def test_release_all_scope_is_unchanged_by_wip_only_switches():
    import importlib.util
    spec = importlib.util.spec_from_file_location('release_scope_wip_only', ROOT / 'scripts/build/release-scope.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    derived, _ = module.derive(ROOT, ROOT / module.DEFAULT_MATRIX, 'all', {})
    assert not any(key.endswith(('_V41_AOT', '_VISION_ATTENTION_AOT')) for key in derived)
    assert derived['CUTEAFD_RELEASE_ERNIE55F_AOT'] == 'ON'
    assert derived['CUTEAFD_RELEASE_ERGO_AOT'] == 'OFF'
    assert 'ernie55f:exl3-k45-mul1' in derived['CUTEAFD_RELEASE_EXPERT_FAMILIES'].split(';')
    assert derived['CUTEAFD_RELEASE_LFM3_AOT'] == 'ON'
    # The release builder keeps both always on.
    release = (ROOT / 'scripts/build/build-release-artifacts.sh').read_text()
    assert '-DCUTEAFD_ENABLE_V41_EXPERT_AOT=ON \\' in release
    assert '-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT="${CUTEAFD_RELEASE_VISION_ATTENTION_AOT:-ON}"' in release
    for flag in V41_COORDINATOR:
        assert f'-DCUTEAFD_ENABLE_{flag}_AOT="$coordinator_aot"' in release


def cmake_flags(role, env):
    """The CMake -D flags build-wip-artifacts.sh passes for ROLE under ENV (no build)."""
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    roles = script[script.index('case "$role" in'):script.index('[[ "$cuda_arch" =~')]
    cmake = 'cmake \\\n' + script.split('\ncmake \\\n', 1)[1].split('\n# One process budget', 1)[0]
    command = ('set -euo pipefail\nrole=$1; cuda_arch=$2; source_dir=fixture; build_dir=fixture\n'
               'spark_tp_roles="${CUTEAFD_WIP_SPARK_TP_ROLES:-}"; compiler_cache_cmake_args=()\n'
               'cmake() { printf "%s\\n" "$@"; }\n'
               + roles[roles.index('esac') + len('esac'):] + '\n' + cmake)
    clean = {key: value for key, value in os.environ.items() if not key.startswith('CUTEAFD_WIP_')}
    result = subprocess.run(['bash', '-c', command, 'test', role, '120' if role == 'coordinator' else '121'],
                            env={**clean, **env, 'coordinator_aot': 'ON' if role == 'coordinator' else 'OFF',
                                 'xgrammar': 'OFF'},
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    return dict(line[2:].split('=', 1) for line in result.stdout.splitlines() if line.startswith('-D'))


def flags_for(family, model, count, role='coordinator'):
    derived = scopes(family, model, count)
    env = {key: value for key, value in derived.items()}
    if role == 'expert':
        env['CUTEAFD_WIP_EXPERT_FAMILIES'] = derived['CUTEAFD_WIP_EXPERT_FAMILIES']
    else:
        env['CUTEAFD_WIP_EXPERT_FAMILIES'] = derived['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES']
        env.pop('CUTEAFD_WIP_SPARK_TP_ROLES', None)
    return cmake_flags(role, env)


def test_kimi_coordinator_flags_turn_v41_off_and_shared_vision_on():
    flags = flags_for('kimi_k3', 'Kimi-K3-EXL3-K2', 6)
    assert flags['CUTEAFD_ENABLE_VISION_ATTENTION_AOT'] == 'ON'
    for flag in V41_COORDINATOR + ('V41_EXPERT', 'V41_NVFP4'):
        assert flags[f'CUTEAFD_ENABLE_{flag}_AOT'] == 'OFF', flag
    assert flags['CUTEAFD_ENABLE_KIMIK3_AOT'] == 'ON'
    assert flags['CUTEAFD_EXPERT_FAMILIES'] == 'kimik3:exl3-k23'


@pytest.mark.parametrize('role', ['coordinator', 'expert'])
def test_v41_flags_keep_todays_artifact_set(role):
    flags = flags_for('deepseek_v41', 'DeepSeek-V4.1-Flash', 6, role)
    on = 'ON' if role == 'coordinator' else 'OFF'
    for flag in V41_COORDINATOR:
        assert flags[f'CUTEAFD_ENABLE_{flag}_AOT'] == on, flag
    assert flags['CUTEAFD_ENABLE_V41_EXPERT_AOT'] == 'ON'
    assert flags['CUTEAFD_ENABLE_V41_NVFP4_AOT'] == 'ON'
    # V4.1 never needed the shared vision exports; it now omits them.
    assert flags['CUTEAFD_ENABLE_VISION_ATTENTION_AOT'] == 'OFF'


@pytest.mark.parametrize('families,roles', [('dsv4f:rtx_backbone;dsv4f:spark_tp2', ''), ('', 'tp6')])
def test_native_expert_base_stays_on_for_v4_native_families_and_spark_roles(families, roles):
    flags = cmake_flags('expert', {'CUTEAFD_WIP_EXPERT_FAMILIES': families, 'CUTEAFD_WIP_SPARK_TP_ROLES': roles})
    assert flags['CUTEAFD_ENABLE_V41_EXPERT_AOT'] == 'ON'
    assert flags['CUTEAFD_ENABLE_V41_NVFP4_AOT'] == 'OFF'


def test_vision_family_flags_enable_vision_only():
    flags = flags_for('glm5_flash', 'GLM-5.3-Flash-NVFP4', 4)
    assert flags['CUTEAFD_ENABLE_VISION_ATTENTION_AOT'] == 'ON'
    assert all(flags[f'CUTEAFD_ENABLE_{flag}_AOT'] == 'OFF' for flag in V41_COORDINATOR + ('V41_EXPERT',))


def test_ernie_target_scope_uses_only_backbone_codebooks(tmp_path):
    model = tmp_path / 'ernie'
    model.mkdir()
    (model / 'config.json').write_text(json.dumps({'model_type': 'ernie5_5_moe',
                                                  'quantization_config': {'quant_method': 'exl3', 'bits': 4}}))
    target = 'model.layers.1.block_sparse_moe.experts.0.w1'
    draft = 'model.mtp.layers.0.block_sparse_moe.experts.0.w1'
    index = model / 'model.safetensors.index.json'
    def write_index(codebook):
        index.write_text(json.dumps({'weight_map': {f'{stem}.{marker}': 'weights.safetensors'
                                                   for stem, markers in ((target, ('trellis', codebook)),
                                                                         (draft, ('trellis', 'mcg')))
                                                   for marker in markers}}))
    write_index('mul1')
    values = {'MODEL_ID': str(model), 'FAMILY': 'ernie55_flash', 'RTX_GPUS': '2', 'SPARK_COUNT': '0'}
    family, local = aot.config_scopes(values)
    assert family == 'ernie55_flash'
    assert local == {'CUTEAFD_WIP_ERNIE55F_AOT': 'ON',
                     'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES': 'ernie55f:exl3-k45-mul1',
                     'CUTEAFD_WIP_EXPERT_FAMILIES': '', 'CUTEAFD_WIP_GENERIC_SPARK_COUNTS': '',
                     'CUTEAFD_WIP_SPARK_TP_ROLES': ''}
    _, spark = aot.config_scopes({**values, 'SPARK_COUNT': '8'})
    assert spark['CUTEAFD_WIP_EXPERT_FAMILIES'] == 'ernie55f:exl3-k45-mul1'
    assert spark['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'ernie55f=8'
    for role, flag in (('coordinator', 'ON'), ('expert', 'OFF')):
        flags = cmake_flags(role, spark)
        assert flags['CUTEAFD_ENABLE_ERNIE55F_AOT'] == flag
        assert flags['CUTEAFD_ENABLE_V41_EXPERT_AOT'] == 'OFF'
    assert cmake_flags('coordinator', {})['CUTEAFD_ENABLE_ERNIE55F_AOT'] == 'OFF'
    write_index('mcg')
    with pytest.raises(ValueError, match='MUL1 only'):
        aot.config_scopes(values)
    write_index('mul1')
    (model / 'config.json').write_text(json.dumps({'model_type': 'ernie5_5_moe',
                                                  'quantization_config': {'quant_method': 'exl3', 'bits': 5}}))
    with pytest.raises(ValueError, match='K4 expert metadata'):
        aot.config_scopes(values)


def test_ernie_scope_seal_refuses_unrelated_programs(tmp_path):
    manifest = tmp_path / 'PROGRAMS.json'
    manifest.write_text(json.dumps({'programs': [{'family': 'glm'}]}))
    with pytest.raises(ValueError, match='target-only ERNIE programs'):
        aot.check_programs('ernie55_flash', manifest)


@pytest.mark.parametrize('key', ['CUTEAFD_WIP_V41_AOT', 'CUTEAFD_WIP_VISION_ATTENTION_AOT', 'CUTEAFD_WIP_LFM3_AOT', 'CUTEAFD_WIP_ERGO_AOT'])
def test_invalid_switch_values_are_refused(tmp_path, key):
    result = subprocess.run(['bash', str(ROOT / 'scripts/build/build-wip-artifacts.sh'), str(ROOT), 'expert', '121',
                             str(tmp_path / 'b'), str(tmp_path / 'o'), 'rust'],
                            env={'PATH': '/usr/bin:/bin', key: 'yes', 'TMPDIR': str(tmp_path),
                                 'CARGO_HOME': str(tmp_path / 'cargo')},
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 2 and f'{key} must be ON or OFF' in result.stderr


def test_out_of_scope_v41_manifests_are_explicit_and_empty():
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    assert '"enabled":false,"variants":[]' in script and 'V41_EXPERT_AOT.json' in script
    assert '{"schema":1,"role":"%s","enabled":false}' in script


def test_wip_forwards_both_switches_to_both_legs_and_the_build_key():
    wip = (ROOT / 'wip.sh').read_text()
    coordinator = wip.split('local -a coordinator_build=(docker exec', 1)[1].split('"$coordinator_container"', 1)[0]
    expert = wip.split('build_command="docker exec', 1)[1].split('\n', 1)[0]
    for key in ('V41_AOT', 'VISION_ATTENTION_AOT'):
        assert f'CUTEAFD_WIP_{key}=' in coordinator and f'CUTEAFD_WIP_{key}=' in expert
    assert 'VISION_ATTENTION_AOT V41_AOT CARGO_FEATURES; do' in wip


def native_key(source, tmp_path, *, families='', bf16='', tp_roles='', exl3='ON', nvfp4='ON', ernie55f=None, lfm3=None, ergo=None, qwen4_moe=None):
    """build-wip-artifacts.sh's wip_native_key over SOURCE (environment held fixed)."""
    script = (ROOT / 'scripts/build/build-wip-artifacts.sh').read_text()
    start = script.index('wip_native_key() {')
    function = script[start:script.index('\n}\n', start) + 3]
    clean = {key: value for key, value in os.environ.items() if not key.startswith(('CUTEAFD_WIP_', 'CUTEAFD_CUTE'))}
    # As in a real build, the environment carries keyed scope switches.
    env = {**clean, 'CUTEAFD_WIP_DEV_IMAGE_ID': 'sha256:fixture', 'CUTEAFD_WIP_HOST_ISA': 'x86-64-v4',
           'CUTEAFD_WIP_KIMIK3_AOT': 'ON', 'role': 'coordinator', 'cuda_arch': '120',
           'source_dir': str(source), 'audio_aot': 'OFF', 'exl3_aot': exl3, 'nvfp4_aot': nvfp4,
           'expert_families': families, 'bf16_families': bf16, 'spark_tp_roles': tp_roles,
           'coordinator_aot': 'ON', 'xgrammar': 'ON', 'v41_expert_aot': 'OFF', 'v41_coordinator_aot': 'OFF',
           'v41_nvfp4_aot': 'OFF', 'vision_attention_aot': 'OFF'}
    if ernie55f is not None:
        env['CUTEAFD_WIP_ERNIE55F_AOT'] = ernie55f
    if lfm3 is not None:
        env['CUTEAFD_WIP_LFM3_AOT'] = lfm3
    if ergo is not None:
        env['CUTEAFD_WIP_ERGO_AOT'] = ergo
    if qwen4_moe is not None:
        env['CUTEAFD_WIP_QWEN4_MOE_AOT'] = qwen4_moe
    command = ('set -euo pipefail\nsource "$source_dir/scripts/build/wip-native-store.sh"\n'
               'host_isas=(x86-64-v4)\n' + function + 'wip_native_key\n')
    result = subprocess.run(['bash', '-c', command],
                            env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.fixture
def source_copy(tmp_path):
    source = tmp_path / 'source'
    files = ['scripts/build/kernel-input-rules.json', 'scripts/build/native-key-files.py',
             'scripts/build/wip-native-store.sh',
             'scripts/build/kernel-records.py', 'scripts/build/compare-sm-exports.py',
             'scripts/build/export-placement-inputs.py', 'scripts/build/build-wip-artifacts.sh',
             'python/tools/aot/export_b12x_dsv4_aot.py', 'python/tools/lib/spark_packages.py',
             'native/CMakeLists.txt', 'third_party/sparkinfer.lock.json',
             'rust/crates/cuteafd-core/src/concurrency.rs', 'rust/crates/cuteafd-core/src/dspark_verify.rs',
             'rust/crates/cuteafd-core/src/serving_capacity.rs', 'rust/crates/cuteafd-core/src/lib.rs']
    for name in files:
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes((ROOT / name).read_bytes())
    (source / 'scripts/tests').mkdir(parents=True)
    (source / 'python/tests').mkdir(parents=True)
    (source / 'python/tests/test_fixture.py').write_text('x = 1\n')
    return source


@pytest.mark.parametrize('name', ['scripts/build/kernel-records.py', 'scripts/build/compare-sm-exports.py',
                                  'scripts/build/export-placement-inputs.py', 'python/tests/test_fixture.py',
                                  'rust/crates/cuteafd-core/src/lib.rs'])
def test_non_input_tooling_leaves_the_native_key_unchanged(source_copy, tmp_path, name):
    before = native_key(source_copy, tmp_path)
    with (source_copy / name).open('a') as handle:
        handle.write('\n# edit\n')
    assert native_key(source_copy, tmp_path) == before


@pytest.mark.parametrize('name', ['python/tools/aot/export_b12x_dsv4_aot.py', 'python/tools/lib/spark_packages.py',
                                  'native/CMakeLists.txt', 'scripts/build/build-wip-artifacts.sh',
                                  'scripts/build/kernel-input-rules.json',
                                  'rust/crates/cuteafd-core/src/concurrency.rs',
                                  'rust/crates/cuteafd-core/src/dspark_verify.rs',
                                  'rust/crates/cuteafd-core/src/serving_capacity.rs'])
def test_exporter_and_build_inputs_change_the_native_key(source_copy, tmp_path, name):
    before = native_key(source_copy, tmp_path)
    with (source_copy / name).open('a') as handle:
        handle.write('\n')
    assert native_key(source_copy, tmp_path) != before


@pytest.mark.parametrize('scope', [dict(families='qwen4:exl3-k4'), dict(families='qwen4:fp8'),
                                  dict(families='qwen4:fp8', bf16='qwen4'), dict(tp_roles='tp6'),
                                  dict(exl3='OFF'), dict(nvfp4='OFF')])
def test_native_key_binds_resolved_export_scope(source_copy, tmp_path, scope):
    # These are resolved shell variables, not CUTEAFD_WIP_* environment values.
    assert native_key(source_copy, tmp_path, **scope) != native_key(source_copy, tmp_path)


def test_native_key_binds_ernie_candidate_only_when_on(source_copy, tmp_path):
    baseline = native_key(source_copy, tmp_path)
    assert native_key(source_copy, tmp_path, ernie55f='OFF') == baseline
    assert native_key(source_copy, tmp_path, ernie55f='ON') != baseline


def test_native_key_binds_lfm3_only_when_on(source_copy, tmp_path):
    baseline = native_key(source_copy, tmp_path)
    assert native_key(source_copy, tmp_path, lfm3='OFF') == baseline
    assert native_key(source_copy, tmp_path, lfm3='ON') != baseline


def test_lfm3_scope_is_rtx_only_and_validates_50_fused_programs(tmp_path, monkeypatch):
    import importlib.util
    import sys
    import types

    for config_name in ('lfm3-1.7b-nvfp4-min.config', 'lfm3-1.7b-nvfp4-max.config'):
        values = aot.read_config(ROOT / 'examples/configs' / config_name)
        family, derived = aot.config_scopes(values)
        assert family == 'lfm3'
        assert derived == {
            'CUTEAFD_WIP_LFM3_AOT': 'ON',
            'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES': '',
            'CUTEAFD_WIP_EXPERT_FAMILIES': '',
            'CUTEAFD_WIP_GENERIC_SPARK_COUNTS': '',
            'CUTEAFD_WIP_SPARK_TP_ROLES': '',
        }
        coord = cmake_flags('coordinator', derived)
        assert coord['CUTEAFD_ENABLE_LFM3_AOT'] == 'ON'
        assert coord['CUTEAFD_ENABLE_V41_EXPERT_AOT'] == 'OFF'
        assert coord['CUTEAFD_ENABLE_VISION_ATTENTION_AOT'] == 'OFF'
        expert = cmake_flags('expert', derived)
        assert expert['CUTEAFD_ENABLE_LFM3_AOT'] == 'OFF'
    assert cmake_flags('coordinator', {})['CUTEAFD_ENABLE_LFM3_AOT'] == 'OFF'
    assert cmake_flags('expert', {})['CUTEAFD_ENABLE_LFM3_AOT'] == 'OFF'
    for bad in (dict(SPARK_COUNT='1'), dict(EXPERT_BACKEND='spark'), dict(SPARK_HOSTS='s0')):
        values = {**aot.read_config(ROOT / 'examples/configs/lfm3-1.7b-nvfp4-min.config'), **bad}
        with pytest.raises(ValueError, match='RTX-only and has no Spark layout'):
            aot.config_scopes(values)
    # Stub b12x so lfm3_programs.py can be checked offline against lfm3_manifest_ok.
    stub_pkg = types.ModuleType('b12x')
    stub_integ = types.ModuleType('b12x.integration')
    stub_cuteafd = types.ModuleType('b12x.integration.cuteafd')
    stub_lfm3 = types.ModuleType('b12x.integration.cuteafd.lfm3')
    for fn in ('compile_rms_norm', 'compile_post_norm_residual', 'compile_post_norm_residual_pre_norm',
               'compile_embedding', 'compile_short_conv', 'compile_qkv_post', 'compile_gqa_gated'):
        setattr(stub_lfm3, fn, lambda *a, **kw: None)
    stub_pointwise = types.ModuleType('b12x.integration.cuteafd.pointwise')
    stub_pointwise.compile_bf16_projection_aot = lambda *a, **kw: None
    stub_rope = types.ModuleType('b12x.integration.cuteafd.rope')
    stub_rope.compile_rope_tables_aot = lambda *a, **kw: None
    stub_fp8_moe = types.ModuleType('b12x.integration.cuteafd.fp8_moe')
    stub_fp8_moe.GEOMETRIES = {'lfm3_dense_nvfp4': types.SimpleNamespace(with_tp=lambda w: ('lfm3', w))}
    stub_fp8_moe.compile_fp8_moe_aot = lambda *a, **kw: None
    stub_cuteafd.lfm3 = stub_lfm3
    stub_cuteafd.pointwise = stub_pointwise
    stub_cuteafd.rope = stub_rope
    stub_cuteafd.fp8_moe = stub_fp8_moe
    for name, mod in (('b12x', stub_pkg), ('b12x.integration', stub_integ),
                      ('b12x.integration.cuteafd', stub_cuteafd),
                      ('b12x.integration.cuteafd.lfm3', stub_lfm3),
                      ('b12x.integration.cuteafd.pointwise', stub_pointwise),
                      ('b12x.integration.cuteafd.rope', stub_rope),
                      ('b12x.integration.cuteafd.fp8_moe', stub_fp8_moe)):
        monkeypatch.setitem(sys.modules, name, mod)
    # The b12x stubs cannot pass the pinned-tree check; skip it whether or not an
    # earlier test in this worker already imported the real module.
    monkeypatch.setitem(sys.modules, '_pinned_sparkinfer', types.SimpleNamespace())
    spec = importlib.util.spec_from_file_location('lfm3_programs_check', ROOT / 'python/tools/aot/lfm3_programs.py')
    lfm3_prog = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lfm3_prog)
    emitted = lfm3_prog.programs(64, 4096)
    assert len(emitted) == 50
    manifest_data = {
        'families': {'lfm3': {'decode_rows': 64, 'prefill_rows': 4096}},
        'programs': [{'family': 'lfm3', 'name': f'lfm3_{suffix}'} for suffix, _, _, _ in emitted],
    }
    manifest = tmp_path / 'PROGRAMS.json'
    manifest.write_text(json.dumps({'programs': [{'family': 'glm'}]}))
    with pytest.raises(ValueError, match='fused SM120 LFM3 programs'):
        aot.check_programs('lfm3', manifest)
    manifest.write_text(json.dumps(manifest_data))
    aot.check_programs('lfm3', manifest)
    # #322: a CUTEAFD_LIVE_ROW_FAMILIES=...,lfm3 build adds one *_live twin per program but the rope tables.
    twins = [{'family': 'lfm3', 'name': f'{p["name"]}_live', 'params': {'live_rows': True}}
             for p in manifest_data['programs'] if p['name'] != 'lfm3_rope_tables']
    assert len(twins) == 49
    manifest.write_text(json.dumps(dict(manifest_data, programs=manifest_data['programs'] + twins)))
    aot.check_programs('lfm3', manifest)
    for bad in (twins[:-1], twins + [{'family': 'lfm3', 'name': 'lfm3_rope_tables_live', 'params': {'live_rows': True}}],
                twins[:-1] + [dict(twins[-1], name='lfm3_other_live')], twins + [twins[0]]):
        manifest.write_text(json.dumps(dict(manifest_data, programs=manifest_data['programs'] + bad)))
        with pytest.raises(ValueError, match='fused SM120 LFM3 programs'):
            aot.check_programs('lfm3', manifest)
    # Scoped release builds derive CUTEAFD_RELEASE_LFM3_AOT=ON and validate coordinator PROGRAMS.json only.
    scope_spec = importlib.util.spec_from_file_location('release_scope_lfm3', ROOT / 'scripts/build/release-scope.py')
    scope_mod = importlib.util.module_from_spec(scope_spec)
    scope_spec.loader.exec_module(scope_mod)
    matrix = tmp_path / 'lfm3-matrix.json'
    matrix.write_text(json.dumps({'entries': [{
        'name': 'lfm3-nvfp4-min', 'family': 'lfm3', 'config': 'examples/configs/lfm3-1.7b-nvfp4-min.config', 'set': {},
    }]}))
    derived, _ = scope_mod.derive(ROOT, matrix, 'lfm3', {})
    assert derived['CUTEAFD_RELEASE_LFM3_AOT'] == 'ON'
    assert all(v == 'OFF' for k, v in derived.items() if k.endswith('_AOT') and k != 'CUTEAFD_RELEASE_LFM3_AOT')
    wanted = scope_mod.requirements(ROOT, matrix, 'lfm3')
    assert wanted[0]['programs'] == ['lfm3'] and wanted[0]['spark_count'] == 0
    coord_root = tmp_path / 'coord'
    (coord_root / 'share').mkdir(parents=True)
    (coord_root / 'share/PROGRAMS.json').write_text(json.dumps(manifest_data))
    scope_mod.check_inventory(coord_root, 'coordinator', wanted, symbols=set())
    scope_mod.check_inventory(tmp_path / 'spark', 'expert', wanted, symbols=set())
    bad_manifest = dict(manifest_data, programs=manifest_data['programs'][:-1])
    (coord_root / 'share/PROGRAMS.json').write_text(json.dumps(bad_manifest))
    with pytest.raises(ValueError, match='fused SM120 LFM3 programs'):
        scope_mod.check_inventory(coord_root, 'coordinator', wanted, symbols=set())


def test_native_key_binds_qwen4_moe_only_when_on(source_copy, tmp_path):
    baseline = native_key(source_copy, tmp_path)
    assert native_key(source_copy, tmp_path, qwen4_moe='OFF') == baseline
    assert native_key(source_copy, tmp_path, qwen4_moe='ON') != baseline


def test_qwen4_moe_dual_role_aot_scope_and_manifest_contract(tmp_path):
    # Shipping 'all' release scope keeps CUTEAFD_RELEASE_QWEN4_MOE_AOT=OFF.
    spec = importlib.util.spec_from_file_location('release_scope_qwen4_moe', ROOT / 'scripts/build/release-scope.py')
    release_scope = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release_scope)
    all_env, _ = release_scope.derive(ROOT, ROOT / 'scripts/bench/release-smoke-v5.json', 'all', {})
    assert all_env['CUTEAFD_RELEASE_QWEN4_MOE_AOT'] == 'OFF'

    # Explicit qwen4_moe release scope enables CUTEAFD_RELEASE_QWEN4_MOE_AOT=ON with zero external expert packages.
    matrix = tmp_path / 'qwen4-moe-matrix.json'
    matrix.write_text(json.dumps(dict(entries=[dict(
        name='qwen4-moe-6spark', family='qwen4_moe',
        config='examples/configs/qwen4-35b-a3b-fp8-1rtx-6spark.config',
        sparks=['s0', 's1', 's2', 's3', 's4', 's5'], gpus=[0], set={},
    )])))
    qwen_env, _ = release_scope.derive(ROOT, matrix, 'qwen4_moe', {})
    assert qwen_env['CUTEAFD_RELEASE_QWEN4_MOE_AOT'] == 'ON'
    assert qwen_env['CUTEAFD_RELEASE_QWEN4_AOT'] == 'OFF'
    assert qwen_env['CUTEAFD_RELEASE_EXPERT_FAMILIES'] == ''
    assert qwen_env['CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS'] == ''

    # WIP scopes cover 0..8 Sparks, refuse 9, and wire CUTEAFD_ENABLE_QWEN4_MOE_AOT=ON on BOTH roles.
    for count in (0, 1, 2, 4, 6, 8):
        derived = scopes('qwen4_moe', 'Qwen/Qwen4-35B-A3B-FP8', count)
        assert derived['CUTEAFD_WIP_QWEN4_MOE_AOT'] == 'ON'
        assert 'CUTEAFD_WIP_QWEN4_AOT' not in derived
        assert derived['CUTEAFD_WIP_EXPERT_FAMILIES'] == ''
        assert derived['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == ''
        assert 'CUTEAFD_WIP_VISION_ATTENTION_AOT' not in derived
        assert cmake_flags('coordinator', derived)['CUTEAFD_ENABLE_QWEN4_MOE_AOT'] == 'ON'
        assert cmake_flags('coordinator', derived)['CUTEAFD_ENABLE_QWEN4_AOT'] == 'OFF'
        assert cmake_flags('expert', derived)['CUTEAFD_ENABLE_QWEN4_MOE_AOT'] == 'ON'
    with pytest.raises(ValueError, match='invalid Spark TP 9|supports 0..8 Sparks'):
        scopes('qwen4_moe', 'Qwen/Qwen4-35B-A3B-FP8', 9)
    # Offline model fallback detects Qwen/Qwen4-35B-A3B-FP8 cleanly.
    assert aot.config_family({'MODEL_ID': 'Qwen/Qwen4-35B-A3B-FP8'}) == 'qwen4_moe'

    # Widened 32-program W8A8 + 46-template core inventory contract on BOTH roles.
    contract = aot.qwen4_moe_role_contract(ROOT)
    assert contract['coordinator']['sm'] == 120
    assert len(contract['coordinator']['routed']) == 32
    assert len(contract['coordinator']['core']) == 46
    assert contract['spark']['sm'] == 121
    assert len(contract['spark']['routed']) == 32
    assert contract['spark']['core'] == []

    coord_programs = (
        [{'family': 'qwen4moe', 'name': name, 'op': 'core'} for name in contract['coordinator']['core']]
        + [{'family': 'qwen4moe', 'name': name, 'op': 'routed_w8a8',
            'geometry': {'arch': 120, 'receipt_sha256': digests[0], 'object_sha256': digests[1]}}
           for name, digests in contract['coordinator']['routed'].items()]
    )
    spark_programs = [
        {'family': 'qwen4moe', 'name': name, 'op': 'routed_w8a8',
         'geometry': {'arch': 121, 'receipt_sha256': digests[0], 'object_sha256': digests[1]}}
        for name, digests in contract['spark']['routed'].items()
    ]
    assert len(coord_programs) == 78 and len(spark_programs) == 32
    assert aot.qwen4_moe_manifest_ok({'programs': coord_programs}, role='coordinator', contract=contract)
    assert aot.qwen4_moe_manifest_ok({'programs': spark_programs}, role='spark', contract=contract)
    # Cross-role mismatch, missing program, legacy 13-program subset, or tampered digest must fail closed.
    assert not aot.qwen4_moe_manifest_ok({'programs': spark_programs}, role='coordinator', contract=contract)
    assert not aot.qwen4_moe_manifest_ok({'programs': coord_programs}, role='spark', contract=contract)
    assert not aot.qwen4_moe_manifest_ok({'programs': spark_programs[:13]}, role='spark', contract=contract)
    tampered = [json.loads(json.dumps(p)) for p in spark_programs]
    tampered[0]['geometry']['object_sha256'] = '0' * 64
    assert not aot.qwen4_moe_manifest_ok({'programs': tampered}, role='spark', contract=contract)

    # release-scope.py check_inventory validates both coordinator (78) and expert (32) manifests cleanly.
    wanted = release_scope.requirements(ROOT, matrix, 'qwen4_moe')
    coord_root = tmp_path / 'coord-root'
    (coord_root / 'share').mkdir(parents=True)
    (coord_root / 'share/PROGRAMS.json').write_text(json.dumps({'programs': coord_programs}))
    release_scope.check_inventory(coord_root, 'coordinator', wanted, symbols=set())
    spark_root = tmp_path / 'spark-root'
    (spark_root / 'share').mkdir(parents=True)
    (spark_root / 'share/PROGRAMS.json').write_text(json.dumps({'programs': spark_programs}))
    release_scope.check_inventory(spark_root, 'expert', wanted, symbols=set())
    # Tampered Spark inventory fails closed.
    (spark_root / 'share/PROGRAMS.json').write_text(json.dumps({'programs': tampered}))
    with pytest.raises(ValueError, match='widened 32-program SM121 W8A8 Qwen4 MoE Spark inventory'):
        release_scope.check_inventory(spark_root, 'expert', wanted, symbols=set())

    # finalize-wip-slot.sh refuses an incomplete Spark slot manifest for qwen4_moe before touching the slot.
    spark_out = tmp_path / 'spark-out'
    spark_out.mkdir()
    (spark_out / 'cuteafd').write_text('#!/bin/sh\n')
    (spark_out / 'cuteafd').chmod(0o755)
    (spark_out / 'libcuteafd_native.so').write_text('stub\n')
    (spark_out / 'PROGRAMS.json').write_text(json.dumps({'programs': spark_programs[:13]}))
    res = subprocess.run(['bash', str(ROOT / 'scripts/build/finalize-wip-slot.sh'), str(ROOT),
                          'spark-expert', 'test', str(spark_out), 'image', 'image-id'],
                         env={**os.environ, 'CUTEAFD_WIP_PROGRAM_FAMILY': 'qwen4_moe'},
                         capture_output=True, text=True, timeout=30)
    assert res.returncode == 2 and 'cannot seal Spark expert slot for qwen4_moe' in res.stderr
    assert 'CUTEAFD_WIP_QWEN4_MOE_AOT=ON' in res.stderr


def test_native_key_covers_every_rust_source_the_native_build_reads():
    # A Rust file CMake or an exporter reads for shared constants is an export
    # input: missing from the key, editing it would restore stale exports.
    spec = importlib.util.spec_from_file_location('native_key_files', ROOT / 'scripts/build/native-key-files.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    referenced = set()
    pattern = re.compile(r'rust/crates/[A-Za-z0-9_./-]+\.rs')
    for tree in ('native', 'python/tools/aot', 'python/tools/lib'):
        for path in (ROOT / tree).rglob('*'):
            if path.suffix in ('.txt', '.cmake', '.py') and '/tests/' not in path.as_posix():
                referenced.update(pattern.findall(path.read_text()))
    assert referenced, 'expected the native build to read Rust constants'
    assert referenced <= set(module.EXTERNAL_INPUTS), sorted(referenced - set(module.EXTERNAL_INPUTS))


def test_shipped_v4_pro_k2_config_scopes_the_k23_package_the_launcher_loads():
    # The uniform K2 checkpoint decodes with the k23 tier pair (v41_catalog
    # exl3_catalog_or_read(.., &[2, 3]); the planner's deployment names the same).
    values = aot.read_config(ROOT / 'examples/configs/deepseek-v4-pro-exl3-max.config')
    assert 'K2' in values['MODEL_ID']
    family, derived = aot.config_scopes({**values, 'FAMILY': 'deepseek_v4'})
    assert family == 'deepseek_v4'
    assert 'dsv4p:exl3-k23' in derived['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'].split(';')
    assert 'dsv4p:exl3-k23' in derived['CUTEAFD_WIP_EXPERT_FAMILIES'].split(';')
    assert derived['CUTEAFD_WIP_DSV4_AOT'] == 'ON' and 'CUTEAFD_WIP_V41_AOT' not in derived


def test_minimax_scope_uses_only_native_w4a4_expert_package():
    derived = scopes('minimax_m3', 'MiniMax-M3.1-Flash', 4)
    assert derived['CUTEAFD_WIP_MINIMAX_AOT'] == 'ON'
    assert derived['CUTEAFD_WIP_EXPERT_FAMILIES'] == 'minimax:nvfp4a4'
    assert derived['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'minimax:nvfp4a4'
    assert 'minimax=4' in derived['CUTEAFD_WIP_GENERIC_SPARK_COUNTS']


def test_inkling2_scope_exports_attention_and_shared_native_or_exl3_packages():
    for model, experts in (('Inkling-2-Small-MXFP8', 'inkling2:mxfp8'),
                           ('Inkling-2-Small', 'inkling2:mxfp8;inkling2:nvfp4a4')):
        derived = scopes('inkling2', model, 4)
        assert derived['CUTEAFD_WIP_INKLING2_AOT'] == 'ON'
        assert derived['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == experts
        assert derived['CUTEAFD_WIP_EXPERT_FAMILIES'] == experts
        assert derived['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'inkling2=4'
        assert cmake_flags('coordinator', derived)['CUTEAFD_ENABLE_INKLING2_AOT'] == 'ON'
        assert cmake_flags('expert', derived)['CUTEAFD_ENABLE_INKLING2_AOT'] == 'OFF'
    exl3 = scopes('inkling2', 'Inkling-2-Small-EXL3-K4-MC', 4)
    assert exl3['CUTEAFD_WIP_INKLING2_AOT'] == 'ON'
    assert exl3['CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES'] == 'inkling2:exl3-k45'
    assert exl3['CUTEAFD_WIP_EXPERT_FAMILIES'] == 'inkling2:exl3-k45'
    assert exl3['CUTEAFD_WIP_GENERIC_SPARK_COUNTS'] == 'inkling2=4'


def test_vision_scope_matches_every_shared_tower_family():
    """The WIP vision switch and the launch preflight cover every family the daemon builds a shared still tower for.

    `TowerSpec::encoder_id` maps each `ImageFamily` to its launcher family; MiMo's ABI-1 tower needs no AOT export.
    """
    source = (ROOT / 'rust/crates/cuteafd-daemon/src/shared/vision.rs').read_text()
    body = source[source.index('let family = match self.image_family() {'):]
    body = body[:body.index('};')]
    towers = set(re.findall(r'ImageFamily::\w+ => "(\w+)"', body)) - {'mimo_v2'}
    # inkling2_mini shares ImageFamily::Inkling2 ("inkling2") in vision.rs.
    expected = towers | {'inkling2_mini'}
    assert towers and expected == aot.VISION_ATTENTION_FAMILIES
    launcher = (ROOT / 'scripts/launch/run-family.sh').read_text()
    case = re.search(r'\n\s*([\w|]+)\) media_caps\+=\(vision\) ;;', launcher)
    assert case and set(case.group(1).split('|')) == expected


def test_native_key_binds_ergo_only_when_on(source_copy, tmp_path):
    baseline = native_key(source_copy, tmp_path)
    assert native_key(source_copy, tmp_path, ergo='OFF') == baseline
    assert native_key(source_copy, tmp_path, ergo='ON') != baseline


def test_ergo_scope_enables_union_aot_on_both_roles_without_external_packages(tmp_path):
    for config_name in ('ergo-mxfp4-min.config', 'ergo-mxfp4-max.config',
                        'ergo-exl3-k4-mc-min.config', 'ergo-exl3-k4-mc-max.config'):
        values = aot.read_config(ROOT / 'examples/configs' / config_name)
        family, derived = aot.config_scopes(values)
        assert family == 'ergo'
        assert derived == {
            'CUTEAFD_WIP_ERGO_AOT': 'ON',
            'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES': '',
            'CUTEAFD_WIP_EXPERT_FAMILIES': '',
            'CUTEAFD_WIP_GENERIC_SPARK_COUNTS': '',
            'CUTEAFD_WIP_SPARK_TP_ROLES': '',
        }
        for role in ('coordinator', 'expert'):
            flags = cmake_flags(role, derived)
            assert flags['CUTEAFD_ENABLE_ERGO_AOT'] == 'ON'
            assert flags['CUTEAFD_ENABLE_V41_EXPERT_AOT'] == 'OFF'
            assert flags['CUTEAFD_ENABLE_VISION_ATTENTION_AOT'] == 'OFF'
    assert cmake_flags('coordinator', {})['CUTEAFD_ENABLE_ERGO_AOT'] == 'OFF'
    assert cmake_flags('expert', {})['CUTEAFD_ENABLE_ERGO_AOT'] == 'OFF'
    wip = (ROOT / 'wip.sh').read_text()
    coordinator = wip.split('local -a coordinator_build=(docker exec', 1)[1].split('"$coordinator_container"', 1)[0]
    expert = wip.split('build_command="docker exec', 1)[1].split('\n', 1)[0]
    assert 'CUTEAFD_WIP_ERGO_AOT=' in coordinator and 'CUTEAFD_WIP_ERGO_AOT=' in expert
    manifest = tmp_path / 'PROGRAMS.json'
    manifest.write_text(json.dumps({'programs': [{'family': 'glm'}]}))
    with pytest.raises(ValueError, match='lacks Ergo program families'):
        aot.check_programs('ergo', manifest)
    manifest.write_text(json.dumps({'programs': [
        {'family': name} for name in ('ergo_attention', 'ergo_mxfp4', 'ergo_exl3', 'ergo_tp', 'dense_trellis_k6')
    ]}))
    aot.check_programs('ergo', manifest)
    # Scoped release builds derive CUTEAFD_RELEASE_ERGO_AOT=ON and validate both roles' PROGRAMS.json.
    spec = importlib.util.spec_from_file_location('release_scope_ergo', ROOT / 'scripts/build/release-scope.py')
    scope_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scope_mod)
    matrix = tmp_path / 'ergo-matrix.json'
    matrix.write_text(json.dumps({'entries': [{
        'name': 'ergo-mxfp4-min', 'family': 'ergo', 'config': 'examples/configs/ergo-mxfp4-min.config', 'set': {},
    }]}))
    derived, _ = scope_mod.derive(ROOT, matrix, 'ergo', {})
    assert derived['CUTEAFD_RELEASE_ERGO_AOT'] == 'ON'
    assert all(v == 'OFF' for k, v in derived.items() if k.endswith('_AOT') and k != 'CUTEAFD_RELEASE_ERGO_AOT')
    wanted = scope_mod.requirements(ROOT, matrix, 'ergo')
    assert wanted[0]['programs'] == ['dense_trellis_k6', 'ergo_attention', 'ergo_exl3', 'ergo_mxfp4', 'ergo_tp']
    coord_root = tmp_path / 'coord'
    (coord_root / 'share').mkdir(parents=True)
    (coord_root / 'share/PROGRAMS.json').write_text(manifest.read_text())
    scope_mod.check_inventory(coord_root, 'coordinator', wanted, symbols=set())
    spark_root = tmp_path / 'spark'
    (spark_root / 'share').mkdir(parents=True)
    (spark_root / 'share/PROGRAMS.json').write_text(json.dumps({'programs': [
        {'family': 'ergo_mxfp4'}, {'family': 'ergo_exl3'},
    ]}))
    scope_mod.check_inventory(spark_root, 'expert', wanted, symbols=set())
    (spark_root / 'share/PROGRAMS.json').write_text(json.dumps({'programs': [{'family': 'ergo_mxfp4'}]}))
    with pytest.raises(ValueError, match='missing Ergo Spark program families'):
        scope_mod.check_inventory(spark_root, 'expert', wanted, symbols=set())


def _make_elf64_dso(path, e_machine):
    buf = bytearray(64)
    buf[0:6] = b'\x7fELF\x02\x01'
    buf[16:18] = (3).to_bytes(2, 'little')  # ET_DYN
    buf[18:20] = e_machine.to_bytes(2, 'little')
    path.write_bytes(bytes(buf))
    return path


def _fresh_union_qwen4_moe_programs(sm):
    import base64
    import hashlib
    kit_spec = importlib.util.spec_from_file_location(
        'qwen4moe_kit_test', ROOT / 'scripts/build/package-qwen4moe-program-kit.py'
    )
    kit_mod = importlib.util.module_from_spec(kit_spec)
    kit_spec.loader.exec_module(kit_mod)

    programs = []
    if sm == 120:
        core_fixture = json.loads((ROOT / 'rust/crates/cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json').read_text())
        for row in core_fixture:
            name = row['name']
            programs.append({
                'name': name,
                'family': 'qwen4moe',
                'op': name.removeprefix('qwen4moe_'),
                'capacity_rows': row['capacity_rows'],
                'scratch_bytes_at_capacity': row['scratch'],
                'pointers': [{'name': p, 'dtype': 'bfloat16', 'shape': '[rows]', 'role': 'in'} for p in row['pointers']],
                'scalars': [{'name': f's{i}', 'type': 'int32'} for i in range(len(row['scalar_kinds']))],
                'geometry': row['geometry'],
            })
    for rows, units, owned in kit_mod.WIDENED_GEOMETRIES:
        scratch = {
            1: 49_408,
            64: 2_572_880,
            128: 5_141_712,
            2048: 82_206_672,
            2752: 110_463_824,
            4096: 164_409_296,
            8192: 328_818_592,
        }[rows]
        # Intentionally fresh union-role digests (distinct from historical 29eac503 digests).
        receipt_sha = hashlib.sha256(f'fresh-v9-union-receipt:sm{sm}:r{rows}:u{units}:n{owned}'.encode()).hexdigest()
        object_sha = hashlib.sha256(f'fresh-v9-union-object:sm{sm}:r{rows}:u{units}:n{owned}'.encode()).hexdigest()
        table_name = 'qwen4moe_fp8_' + base64.urlsafe_b64encode(bytes.fromhex(receipt_sha)).decode('ascii').rstrip('=')
        label = f'qwen4moe_fp8_r{rows}_u{units}_n{owned}'
        programs.append({
            'name': table_name,
            'family': 'qwen4moe',
            'op': 'routed_w8a8',
            'object_file': label + '.o',
            'rank_receipt_file': label + '.rank-receipt.json',
            'object_sha256': object_sha,
            'capacity_rows': rows,
            'scratch_bytes_at_capacity': {'scratch': scratch},
            'pointers': kit_mod.expected_routed_pointers(owned),
            'scalars': [{'name': 'rows', 'type': 'int32'}],
            'geometry': {
                'arch': sm,
                'receipt_sha256': receipt_sha,
                'object_sha256': object_sha,
                'rank_geometry': {
                    'recipe': 'qwen4moe:fp8',
                    'hidden': 2048,
                    'intermediate': 512,
                    'experts': 256,
                    'top_k': 8,
                    'tile_m': 16,
                    'unit_order': 'ascending_expert_then_logical_unit',
                    'activation': 'dynamic_e4m3_f32_k128',
                    'weight_scale': 'f32_128x128',
                    'wire': 'bf16',
                    'max_rows': rows,
                    'units_per_expert': units,
                    'owned_units': owned,
                    'scratch_regions': {'main': [0, scratch]},
                },
            },
        })
    return kit_mod, programs


def test_qwen4_moe_fresh_union_object_requires_actual_rank_artifacts(tmp_path):
    kit, routed = _fresh_union_qwen4_moe_programs(121)
    program = dict(routed[0])
    row = kit.validate_routed_program(program, 121)
    # Schema validation does not mean actual object validation. With
    # --objects-dir present fresh union artifacts cannot be silently absent.
    with pytest.raises(ValueError, match="missing union object"):
        kit.verify_objects_dir(tmp_path, [row], 183)
    for field in ("object_file", "rank_receipt_file"):
        with pytest.raises(ValueError, match="incomplete union object/receipt"):
            kit.validate_routed_program({k: v for k, v in program.items() if k != field}, 121)
    bad = dict(program, object_file="qwen4moe_fp8_r1_u1_n1.o",
               rank_receipt_file="qwen4moe_fp8_r1_u1_n1.rank-receipt.json")
    with pytest.raises(ValueError, match="filename disagrees"):
        kit.validate_routed_program(bad, 121)


def test_qwen4_moe_program_kit_sidecar_and_union_role_binding(tmp_path):
    kit_mod, coord_programs = _fresh_union_qwen4_moe_programs(120)
    _, spark_programs = _fresh_union_qwen4_moe_programs(121)
    lock_file = ROOT / 'third_party/sparkinfer.lock.json'

    # 1. Package coordinator (SM120 / x86_64) and Spark (SM121 / aarch64) kits with fresh union SHAs.
    coord_dir = tmp_path / 'coordinator'
    spark_dir = tmp_path / 'spark'
    coord_dir.mkdir()
    spark_dir.mkdir()
    (coord_dir / 'PROGRAMS.json').write_text(json.dumps({'schema': 1, 'programs': coord_programs}))
    (spark_dir / 'PROGRAMS.json').write_text(json.dumps({'schema': 1, 'programs': spark_programs}))
    coord_lib = _make_elf64_dso(coord_dir / 'libcuteafd_native.so', 62)
    spark_lib = _make_elf64_dso(spark_dir / 'libcuteafd_native.so', 183)

    kit_mod.package_kit(
        role='coordinator', manifest_path=coord_dir / 'PROGRAMS.json',
        native_lib_path=coord_lib, output_dir=coord_dir / 'qwen4moe', sparkinfer_lock_path=lock_file,
    )
    kit_mod.package_kit(
        role='spark', manifest_path=spark_dir / 'PROGRAMS.json',
        native_lib_path=spark_lib, output_dir=spark_dir / 'qwen4moe', sparkinfer_lock_path=lock_file,
    )

    # Fresh SHAs pass wip_aot_scopes.check_programs(..., require_kit=True) on BOTH roles!
    aot.check_programs('qwen4_moe', coord_dir / 'PROGRAMS.json', role='coordinator',
                       require_kit=True, native_lib=coord_lib, sparkinfer_lock=lock_file)
    aot.check_programs('qwen4_moe', spark_dir / 'PROGRAMS.json', role='spark',
                       require_kit=True, native_lib=spark_lib, sparkinfer_lock=lock_file)

    # 2. attach-spark binds the verified SM121 role receipt into the coordinator ProgramKit.
    kit_mod.attach_spark_role(
        kit_dir=coord_dir / 'qwen4moe',
        spark_receipt_path=spark_dir / 'qwen4moe/roles/spark/role-receipt.json',
        spark_manifest_path=spark_dir / 'PROGRAMS.json',
        spark_native_lib_path=spark_lib,
    )
    verified = kit_mod.verify_kit(
        role='coordinator', manifest_path=coord_dir / 'PROGRAMS.json',
        kit_dir=coord_dir / 'qwen4moe', native_lib_path=coord_lib,
        sparkinfer_lock_path=lock_file, require_spark=True,
    )
    assert len(kit_mod.WIDENED_GEOMETRIES) == 52
    assert kit_mod.EXPECTED_ROUTED_PROGRAMS == 52
    for unit in (2048, 2752):
        assert sum(1 for r, _, _ in kit_mod.WIDENED_GEOMETRIES if r == unit) == 10
    assert set(verified['roles'].keys()) == {'coordinator', 'spark'}
    assert verified['roles']['coordinator']['program_count'] == 52
    assert verified['roles']['spark']['program_count'] == 52

    # 3. release-scope.py check_inventory verifies fresh union SHAs through share/qwen4moe + libcuteafd_native.so.
    spec = importlib.util.spec_from_file_location('release_scope_kit', ROOT / 'scripts/build/release-scope.py')
    release_scope = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release_scope)
    matrix = tmp_path / 'qwen4-moe-matrix.json'
    matrix.write_text(json.dumps(dict(entries=[dict(
        name='qwen4-moe-6spark', family='qwen4_moe',
        config='examples/configs/qwen4-35b-a3b-fp8-1rtx-6spark.config',
        sparks=['s0', 's1', 's2', 's3', 's4', 's5'], gpus=[0], set={},
    )])))
    wanted = release_scope.requirements(ROOT, matrix, 'qwen4_moe')
    rel_coord = tmp_path / 'rel-coord'
    (rel_coord / 'share').mkdir(parents=True)
    (rel_coord / 'lib').mkdir(parents=True)
    shutil.copy2(coord_dir / 'PROGRAMS.json', rel_coord / 'share/PROGRAMS.json')
    shutil.copy2(coord_lib, rel_coord / 'lib/libcuteafd_native.so')
    shutil.copytree(coord_dir / 'qwen4moe', rel_coord / 'share/qwen4moe')
    release_scope.check_inventory(rel_coord, 'coordinator', wanted, symbols=set())

    # 4. Fail-closed checks: missing kit, tampered manifest, tampered DSO, wrong ELF machine, wrong lock.
    bare_coord = tmp_path / 'bare-coord'
    bare_coord.mkdir()
    shutil.copy2(coord_dir / 'PROGRAMS.json', bare_coord / 'PROGRAMS.json')
    with pytest.raises(ValueError, match='ProgramKit sidecar'):
        aot.check_programs('qwen4_moe', bare_coord / 'PROGRAMS.json', role='coordinator', require_kit=True)

    # finalize-wip-slot.sh refuses a coordinator slot without qwen4moe/ sidecar when family is qwen4_moe.
    (bare_coord / 'cuteafd').write_text('#!/bin/sh\n')
    (bare_coord / 'cuteafd').chmod(0o755)
    shutil.copy2(coord_lib, bare_coord / 'libcuteafd_native.so')
    res = subprocess.run(
        ['bash', str(ROOT / 'scripts/build/finalize-wip-slot.sh'), str(ROOT),
         'coordinator', 'test', str(bare_coord), 'image', 'image-id'],
        env={**os.environ, 'CUTEAFD_WIP_PROGRAM_FAMILY': 'qwen4_moe'},
        capture_output=True, text=True, timeout=30,
    )
    assert res.returncode == 2 and 'cannot seal coordinator slot for qwen4_moe' in res.stderr

    # Tampered libcuteafd_native.so fails closed.
    bad_lib = tmp_path / 'tampered.so'
    bad_lib.write_bytes(coord_lib.read_bytes() + b'\x90')
    with pytest.raises(ValueError, match='library_sha256'):
        kit_mod.verify_kit(role='coordinator', manifest_path=coord_dir / 'PROGRAMS.json',
                           kit_dir=coord_dir / 'qwen4moe', native_lib_path=bad_lib)

    # Wrong ELF e_machine (aarch64 DSO for coordinator) fails closed at packaging time.
    wrong_machine = _make_elf64_dso(tmp_path / 'wrong-arch.so', 183)
    with pytest.raises(ValueError, match='e_machine'):
        kit_mod.package_kit(role='coordinator', manifest_path=coord_dir / 'PROGRAMS.json',
                            native_lib_path=wrong_machine, output_dir=tmp_path / 'bad-kit')

    # Tampered PROGRAMS.json fails closed.
    (rel_coord / 'share/PROGRAMS.json').write_text((rel_coord / 'share/PROGRAMS.json').read_text() + ' ')
    with pytest.raises(ValueError, match='manifest_sha256'):
        release_scope.check_inventory(rel_coord, 'coordinator', wanted, symbols=set())

    # Tampered role-receipt.json fails closed.
    tampered_kit = tmp_path / 'tampered-kit'
    shutil.copytree(coord_dir / 'qwen4moe', tampered_kit)
    rr = tampered_kit / 'roles/coordinator/role-receipt.json'
    rr.write_text(rr.read_text() + ' ')
    with pytest.raises(ValueError, match='receipt_sha256'):
        kit_mod.verify_kit(role='coordinator', manifest_path=coord_dir / 'PROGRAMS.json',
                           kit_dir=tampered_kit, native_lib_path=coord_lib)

    # Mismatched sparkinfer.lock.json fails closed.
    bad_lock = tmp_path / 'bad-lock.json'
    bad_lock.write_text(json.dumps({'revision': '0' * 40, 'source_tree_sha256': '1' * 64}))
    with pytest.raises(ValueError, match='sparkinfer'):
        kit_mod.verify_kit(role='coordinator', manifest_path=coord_dir / 'PROGRAMS.json',
                           kit_dir=coord_dir / 'qwen4moe', native_lib_path=coord_lib, sparkinfer_lock_path=bad_lock)

    # 5. Shipping OFF path leaves wip_native_required_items untouched (zero qwen4moe entries).
    store_script = str(ROOT / 'scripts/build/wip-native-store.sh')
    for role_name, expected_receipt in (
        ('coordinator', 'qwen4moe/roles/coordinator/role-receipt.json'),
        ('expert', 'qwen4moe/roles/spark/role-receipt.json'),
    ):
        for flag, expect_kit in (('OFF', False), ('ON', True)):
            cmd = (f'set -euo pipefail; source "{store_script}"; '
                   f'host_isas=(x86-64-v4); role={role_name}; v41_coordinator_aot=OFF; v41_nvfp4_aot=OFF; '
                   f'expert_families=""; bf16_families=""; exl3_aot=OFF; qwen4_moe_aot={flag}; '
                   'wip_native_required_items')
            out = subprocess.run(['bash', '-c', cmd], capture_output=True, text=True, timeout=30)
            assert out.returncode == 0, out.stderr
            assert ('qwen4moe/kit.json' in out.stdout) is expect_kit, out.stdout
            assert (expected_receipt in out.stdout) is expect_kit, out.stdout


@pytest.mark.parametrize("geometries,capability", [
    (["qwen4moe", "qwen4moe_fp8", "expert_reply"], 120),
    (["qwen4moe_fp8", "expert_reply"], 121),
])
def test_qwen4moe_manifest_family_capacity_key(geometries, capability):
    import ast
    from types import SimpleNamespace

    # Execute the actual family registration from the shared exporter; only
    # substitute the compile worklist, which requires the native SDK.
    tree = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    registration = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                        and ast.unparse(node.test) == "{'qwen4moe', 'qwen4moe_fp8'} & set(geometries)")
    manifest = {"families": {}, "family_capacities": {}}
    scope = dict(geometries=geometries, manifest=manifest, work=[],
                 args=SimpleNamespace(decode_rows=64, prefill_rows=4096, max_context=1048576),
                 props=SimpleNamespace(major=12, minor=capability % 10),
                 qwen4moe_work=lambda *_: [])
    exec(compile(ast.Module(body=[registration], type_ignores=[]), "dispatch", "exec"), scope)
    assert manifest["family_capacities"] == {"qwen4moe": {"max_context": 1048576}}
    assert manifest["families"].keys() == manifest["family_capacities"].keys()


def test_qwen4moe_aot_exporter_requests_2048_and_2752_matching_kit_geometries():
    import ast
    import functools
    import sys
    from types import ModuleType

    kit_spec = importlib.util.spec_from_file_location(
        'qwen4moe_kit_export_parity', ROOT / 'scripts/build/package-qwen4moe-program-kit.py'
    )
    kit_mod = importlib.util.module_from_spec(kit_spec)
    kit_spec.loader.exec_module(kit_mod)

    tree = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    caps_assign = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "QWEN4MOE_ROUTED_CAPACITIES" for t in node.targets)
    )
    work_fn = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "qwen4moe_work"
    )
    ns = {"functools": functools}
    exec(compile(ast.Module(body=[caps_assign, work_fn], type_ignores=[]), "export", "exec"), ns)
    assert ns["QWEN4MOE_ROUTED_CAPACITIES"] == (64, 128, 2048, 2752, 4096)

    seen_capacities = []
    def fake_inventory(*, capacities=()):
        seen_capacities.append(tuple(capacities))
        slices = (
            (1, 128), (1, 146), (1, 147), (1, 170), (1, 171),
            (1, 204), (1, 205), (1, 256), (2, 512), (4, 1024),
        )
        out = [{"max_rows": 1, "units_per_expert": 4, "owned_units": 1024}]
        for cap in capacities:
            for u, n in slices:
                out.append({"max_rows": cap, "units_per_expert": u, "owned_units": n})
        out.append({"max_rows": 8192, "units_per_expert": 1, "owned_units": 171})
        return out

    fake_b12x = ModuleType("b12x")
    fake_int = ModuleType("b12x.integration")
    fake_cute = ModuleType("b12x.integration.cuteafd")
    fake_topo = ModuleType("b12x.integration.cuteafd._qwen4moe_topology")
    fake_topo.program_inventory = fake_inventory
    fake_w8a8 = ModuleType("b12x.integration.cuteafd.qwen4moe_w8a8")
    fake_w8a8.compile_qwen4moe_w8a8_aot = lambda **kw: kw
    injected = {
        "b12x": fake_b12x,
        "b12x.integration": fake_int,
        "b12x.integration.cuteafd": fake_cute,
        "b12x.integration.cuteafd._qwen4moe_topology": fake_topo,
        "b12x.integration.cuteafd.qwen4moe_w8a8": fake_w8a8,
    }
    saved = {k: sys.modules.get(k) for k in injected}
    try:
        sys.modules.update(injected)
        items = ns["qwen4moe_work"](["qwen4moe_fp8"], 121)
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    assert seen_capacities == [(64, 128, 2048, 2752, 4096)]
    geoms = tuple(
        (params["max_rows"], params["units_per_expert"], params["owned_units"])
        for _, _, op, params, _ in items
        if op == "routed_w8a8"
    )
    assert geoms == kit_mod.WIDENED_GEOMETRIES
    assert len(geoms) == 52
    assert kit_mod.KIT_SCHEMA == "qwen4moe.program-kit.v3"
    assert kit_mod.ROLE_RECEIPT_SCHEMA == "qwen4moe.union-role-receipt.v3"


def test_qwen4moe_program_kit_rejects_stale_v2_schema_with_explicit_v3_diagnostic(tmp_path):
    kit_spec = importlib.util.spec_from_file_location(
        'qwen4moe_kit_schema_v3', ROOT / 'scripts/build/package-qwen4moe-program-kit.py'
    )
    kit_mod = importlib.util.module_from_spec(kit_spec)
    kit_spec.loader.exec_module(kit_mod)

    manifest_path = tmp_path / "PROGRAMS.json"
    manifest_path.write_text('{"schema": 1, "programs": []}\n', encoding="utf-8")
    kit_dir = tmp_path / "qwen4moe"
    kit_dir.mkdir()
    (kit_dir / "kit.json").write_text('{"schema": "qwen4moe.program-kit.v2"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"qwen4moe\.program-kit\.v3.*52-program"):
        kit_mod.verify_kit(role="coordinator", manifest_path=manifest_path, kit_dir=kit_dir)
    with pytest.raises(ValueError, match=r"qwen4moe\.union-role-receipt\.v3.*52-program"):
        kit_mod.validate_role_receipt_doc({"schema": "qwen4moe.union-role-receipt.v2"}, "coordinator")
