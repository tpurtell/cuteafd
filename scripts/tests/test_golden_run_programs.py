"""CPU checks for coordinator exports in golden-run."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CRATES = ROOT / 'rust/crates'
SPEC = importlib.util.spec_from_file_location('golden_run', ROOT / 'scripts/bench/golden-run.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

HELP = """Usage: cuteafd qwen4-golden --snapshot <SNAPSHOT>
Options:
      --snapshot <SNAPSHOT>
      --fp8-decode <FP8_DECODE> [default: false]
      --decode-rows <DECODE_ROWS> [default: auto]
      --gqa-kv-cache <GQA_KV_CACHE> [default: fp8]
      --mtp-fp8-head <MTP_FP8_HEAD> [default: false]
"""


@pytest.fixture
def check(tmp_path, monkeypatch):
    fixtures = CRATES / 'cuteafd-loader/tests/fixtures'
    cases = json.loads((fixtures / 'launch-families.json').read_text())
    flash = next(case['config'] for case in cases if case['name'] == 'qwen4')
    moe = json.loads((fixtures / 'qwen4_moe_text_config.json').read_text())
    for label, config in [('flash', flash), ('text', flash['text_config']), ('moe', moe)]:
        (tmp_path / label).mkdir()
        (tmp_path / label / 'config.json').write_text(json.dumps(config))
    manifest = tmp_path / 'workspace/.cuteafd-wip/PROGRAMS.json'
    manifest.parent.mkdir(parents=True)
    slot = dict(instance='test', slot='cand', root=str(tmp_path), image_id='image')
    monkeypatch.setattr(runner, 'verify_slot', lambda arm: slot.copy())
    monkeypatch.setattr(runner, 'verify_sparkinfer', lambda slot: None)
    monkeypatch.setattr(runner, 'image_record', lambda image: {})
    monkeypatch.setattr(runner, 'sealed_help', lambda slot, cmd: HELP)
    monkeypatch.setattr(runner, 'container_exists', lambda name: False)

    def run(*args, snapshot='flash', mode='golden', partial=False, omit=None):
        if partial:
            source = CRATES / 'cuteafd-family-qwen4/src/families/qwen4/fixtures/head_split_programs.json'
            programs = json.loads(source.read_text())['programs']
        else:
            source = CRATES / 'cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json'
            programs = json.loads(source.read_text())
        manifest.write_text(json.dumps({'programs': [p for p in programs if p['name'] != omit]}))
        state = dict(mode=mode, task='test', family='qwen4', hub=str(tmp_path),
                     snapshot_container=str(tmp_path / 'moe'), golden=['qwen4-golden'])
        arm = dict(args=[f'--snapshot={tmp_path / snapshot}', *args], env={})
        runner.preflight(state, {'B': arm}, at_grant=False)

    return run


@pytest.mark.parametrize('snapshot', ['flash', 'text'])
def test_moe_only_slot_rejected_for_flash_next_arm(check, snapshot):
    with pytest.raises(ValueError, match='arm B: test:cand PROGRAMS.json lacks Flash Next .*qwen4_router_scores'):
        check(snapshot=snapshot)


def test_moe_and_raw_modes_do_not_require_flash_next(check):
    check(snapshot='moe')
    check(mode='command')
    check(mode='native-test')


def test_flash_next_requires_fixed_ops_but_fp8_head_is_opt_in(check):
    with pytest.raises(ValueError, match='qwen4_router_scores'):
        check(partial=True, omit='qwen4_router_scores')
    check(partial=True, omit='qwen4_head_fp8')
    with pytest.raises(ValueError, match='qwen4_head_fp8'):
        check('--mtp-fp8-head=true', partial=True, omit='qwen4_head_fp8')


def test_partial_flash_next_export_only_requires_selected_fp8_programs(check):
    with pytest.raises(ValueError, match='qwen4_gdn_w8_m64') as exc:
        check('--fp8-decode', 'true', partial=True)
    assert 'm128' not in str(exc.value)
    with pytest.raises(ValueError, match='qwen4_gdn_w8_m128') as exc:
        check('--fp8-decode=true', '--decode-rows=128', '--gqa-kv-cache=i8:i4', partial=True)
    assert 'qwen4_attn_post_c_kv_i8_i4' in str(exc.value)
    assert 'qwen4_attn_o_w8_m4096' in str(exc.value)
    assert 'm64' not in str(exc.value)
