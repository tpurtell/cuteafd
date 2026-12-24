"""CPU checks for coordinator exports in golden-run."""
import importlib.util
import json
from pathlib import Path
import re

import pytest

ROOT = Path(__file__).resolve().parents[2]
CRATES = ROOT / 'rust/crates'
SPEC = importlib.util.spec_from_file_location('golden_run', ROOT / 'scripts/bench/golden-run.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)

HELP = """Usage: cuteafd qwen4-golden --snapshot <SNAPSHOT>
Options:
      --snapshot <SNAPSHOT>
      --fp8-decode <FP8_DECODE> [default: false] [possible values: true, false]
      --decode-rows <DECODE_ROWS> [default: auto]
      --gqa-kv-cache <GQA_KV_CACHE> [default: fp8]
      --mtp-fp8-head <MTP_FP8_HEAD> [default: false] [possible values: true, false]
"""


def test_every_golden_subcommand_is_a_daemon_command():
    cli = (CRATES / 'cuteafd-daemon/src/cli.rs').read_text()
    commands = set(re.findall(r'name = "([a-z0-9-]+-golden)"', cli))
    commands |= {re.sub(r'(?<!^)(?=[A-Z])', '-', name).lower()
                 for name in re.findall(r'^    (\w+Golden)\(', cli, re.MULTILINE)}
    assert runner.SUBCOMMANDS['glm54'] == 'glm54-golden'
    assert set(runner.SUBCOMMANDS.values()) <= commands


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


@pytest.mark.parametrize('value', ['TRUE', 'yes', '1', 'on'])
@pytest.mark.parametrize('flag,missing', [('--fp8-decode', 'qwen4_gdn_w8_m64'), ('--mtp-fp8-head', 'qwen4_head_fp8')])
def test_fp8_checks_respect_sealed_choices_then_recognize_enabled_values(check, monkeypatch, value, flag, missing):
    with pytest.raises(ValueError, match='invalid choice'):
        check(flag, value, partial=True, omit='qwen4_head_fp8')
    monkeypatch.setattr(runner, 'sealed_help', lambda slot, cmd: HELP.replace(' [possible values: true, false]', ''))
    with pytest.raises(ValueError, match=missing):
        check(flag, value, partial=True, omit='qwen4_head_fp8')


@pytest.mark.parametrize('rows', ['0', '-5', '129', '64x', '6_4', ''])
def test_bad_flash_decode_rows_identify_arm_and_slot(check, rows):
    with pytest.raises(ValueError, match='arm B: test:cand --decode-rows must be auto or an integer in 1..128'):
        check('--fp8-decode=true', f'--decode-rows={rows}', partial=True)


@pytest.mark.parametrize('rows,cap', [('AUTO', 64), ('1', 64), ('64', 64), ('65', 128), ('+65', 128)])
def test_flash_decode_cap_rounds_up(check, rows, cap):
    with pytest.raises(ValueError, match=f'qwen4_gdn_w8_m{cap}'):
        check('--fp8-decode=true', f'--decode-rows={rows}', partial=True)


@pytest.mark.parametrize('relative', ['flash/config.json', 'workspace/.cuteafd-wip/PROGRAMS.json'])
def test_bad_program_inputs_identify_arm_slot_and_path(check, tmp_path, relative):
    check(partial=True)
    slot = dict(instance='test', slot='cand', root=str(tmp_path))
    path = tmp_path / relative
    path.unlink()
    for contents in (None, '{'):
        if contents:
            path.write_text(contents)
        with pytest.raises(ValueError, match=f'arm B: test:cand cannot read .*{path.name}'):
            runner.check_flash_next_programs('B', slot, {'--snapshot': str(tmp_path / 'flash')}, {})


QWEN35_HELP = """Usage: cuteafd qwen35-golden
Options:
      --snapshot <SNAPSHOT>
      --golden <GOLDEN>
      --exact-head-sweep <ROWS>
      --check-headers
      --decode-graphs <DECODE_GRAPHS> [default: true] [possible values: true, false]
"""


@pytest.fixture
def qwen35_sweep():
    return dict(mode='golden', family='qwen35', hub='/hub', snapshot_container='/model',
                golden=['qwen35-golden', '--snapshot', '/model', '--golden', '/reference'])


@pytest.mark.parametrize('sweep', [('--exact-head-sweep', '64'), ('--exact-head-sweep=64',)])
def test_qwen35_header_probe_omits_only_exact_head_sweep(monkeypatch, qwen35_sweep, sweep):
    arm = dict(args=[*sweep, '--decode-graphs', 'true'], env={'CUTEAFD_TARGET_HEAD': 'exact'})
    run = runner.run_args(qwen35_sweep, arm)
    runner.validate_golden_cli(qwen35_sweep, arm, QWEN35_HELP)
    monkeypatch.setattr(runner, 'coordinator_mounts', lambda *args, **kwargs: [])
    monkeypatch.setattr(runner, 'coordinator_env', lambda *args, **kwargs: {})

    def probe(cmd, **kwargs):
        assert cmd[cmd.index('qwen35-golden'):] == [
            *qwen35_sweep['golden'], '--decode-graphs', 'true', '--check-headers',
        ]
        return runner.subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(runner.subprocess, 'run', probe)
    runner.check_sealed_headers(qwen35_sweep, 'exact', arm, {'image_id': 'image'})
    assert runner.run_args(qwen35_sweep, arm) == run


@pytest.mark.parametrize('sweep', [
    ('--exact-head-sweep',),
    ('--exact-head-sweep=',),
    ('--exact-head-sweep=65',),
    ('--exact-head-sweep=garbage',),
    ('--exact-head-sweep=64', '--exact-head-sweep', '128'),
    ('--exact-head-sweep=64', '--decode-graphs', 'false'),
    ('--exact-head-sweep=64', '--check-headers'),
])
def test_qwen35_header_preflight_rejects_invalid_sweep(qwen35_sweep, sweep):
    with pytest.raises(ValueError, match='--exact-head-sweep'):
        runner.validate_golden_cli(qwen35_sweep, dict(args=list(sweep), env={'CUTEAFD_TARGET_HEAD': 'exact'}), QWEN35_HELP)


@pytest.mark.parametrize('mode', [None, '', 'tensor', 'EXACT'])
def test_qwen35_sweep_requires_exact_head(qwen35_sweep, mode):
    env = {} if mode is None else {'CUTEAFD_TARGET_HEAD': mode}
    arm = dict(args=['--exact-head-sweep=64'], env=env)
    with pytest.raises(ValueError, match='CUTEAFD_TARGET_HEAD=exact'):
        runner.validate_golden_cli(qwen35_sweep, arm, QWEN35_HELP)
    env['CUTEAFD_TARGET_HEAD'] = ' exact '
    runner.validate_golden_cli(qwen35_sweep, arm, QWEN35_HELP)
