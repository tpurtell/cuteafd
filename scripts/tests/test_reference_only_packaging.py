"""Reference-only publication storage and privacy contracts, without hardware."""
import importlib.util
import json
import re
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('reference_packaging', ROOT / 'scripts/bench/package-reference-only-fidelity.py')
packager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packager)


def missed_limits(check):
    """Each limit this fidelity check's numbers miss: the verdict's reason and the published label."""
    verdict = check['metrics']['verdict']
    generated, tripwires = verdict['generated'], packager.POLICY_EXPECT['tripwires']
    missed = {}
    if generated['kl'] > verdict['kl_max']:
        missed['generated KL above'] = f"KL {generated['kl']:.4f} over {verdict['kl_max']:g}"
    for reason, label, value, limit in (
            ('generated top-1 below', 'top-1', generated['top1'], verdict['top1_min']),
            ('confident top-1 below', 'confident top-1', generated['confident_top1'],
             max(tripwires['confident_top1_min'], verdict['confident_top1_min'])),
            ('top-3 below', 'top-3', generated['top3_contained'], max(tripwires['top3_min'], verdict['top3_min']))):
        if value < limit:
            missed[reason] = f'{label} {100 * value:.2f}% under {100 * limit:g}%'
    return missed


def unnamed_limits(check, texts):
    """Missed limits that the report's verdict or one of the published texts leaves out."""
    reasons = '; '.join(check['metrics']['verdict']['reasons'])
    return [reason for reason, label in missed_limits(check).items()
            if not texts or reason not in reasons
            or any(not re.search(rf'(?<!confident ){re.escape(label)}', text) for text in texts)]


def published_cards():
    """Each README card with its fidelity check and the texts that must name a missed limit."""
    archived = {row['report'] for row in json.loads((ROOT / 'benchmarks/current-matrix.json').read_text())['retired']}
    cells = {}
    for cell in re.findall(r'<td\b.*?</td>', (ROOT / 'README.md').read_text(), re.S):
        for card in set(re.findall(r'(benchmarks/[^"\s]+)/card\.svg', cell)):
            cells.setdefault(card, []).append(cell)
    for card, texts in cells.items():
        report = json.loads((ROOT / card / 'report.json').read_text())
        check, = [c for c in report['baseline']['quality']['checks'] if c['id'] == 'fidelity']
        if check['status'] in ('unsupported', 'skipped'):
            continue
        if check['status'] == 'fail' or card not in archived:  # archived images stay as published
            texts = texts + [(ROOT / card / name).read_text() for name in ('card.svg', 'report.svg')]
        yield card, check, texts


def test_published_cards_meet_or_name_every_limit():
    assert packager.POLICY_EXPECT == dict(top1_min=.90, kl_max=.06,
                                          tripwires=dict(confident_top1_min=.96, top3_min=.97,
                                                         confident_drop_margin=.01, top3_drop_margin=.005))
    cards = list(published_cards())
    assert cards
    assert {card: unnamed for card, check, texts in cards if (unnamed := unnamed_limits(check, texts))} == {}


def test_a_missed_limit_left_out_of_any_place_is_caught():
    card, check, texts = next(c for c in published_cards() if c[0].endswith('-ergo-mxfp4-max'))
    missed = missed_limits(check)
    assert list(missed) == ['generated KL above', 'confident top-1 below']
    assert unnamed_limits(check, texts) == [] and len(texts) == 3  # README cell, card.svg, report.svg
    for reason, label in missed.items():
        for i, text in enumerate(texts):
            assert unnamed_limits(check, [*texts[:i], text.replace(label, ''), *texts[i + 1:]]) == [reason]
        silent = json.loads(json.dumps(check))
        silent['metrics']['verdict']['reasons'] = [r for r in check['metrics']['verdict']['reasons'] if reason not in r]
        assert unnamed_limits(silent, texts) == [reason]
    assert unnamed_limits(check, []) == list(missed)


def test_golden_runtime_producer_passes_packager_validator(tmp_path, monkeypatch):
    import base64
    import hashlib
    import importlib.metadata
    import json
    import sys
    from types import SimpleNamespace
    from fidelity_windows import collect_runtime_platform, finish_golden

    files = {'tokenizers/fake.so': b'native', 'tokenizers-1.dist-info/WHEEL': b'Wheel-Version: 1.0\n'}
    rows = []
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        encoded = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).decode().rstrip('=')
        rows.append(f'{name},sha256={encoded},{len(content)}\n')
    record = ''.join(rows)
    metadata = {'RECORD': record}
    dist = SimpleNamespace(read_text=lambda name: metadata.get(name), locate_file=lambda name: tmp_path / name)
    monkeypatch.setattr(importlib.metadata, 'distribution', lambda name: dist)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda _: (12, 1))))
    monkeypatch.setenv('CUTEAFD_REFERENCE_IMAGE', 'reference:test')
    monkeypatch.setenv('CUTEAFD_REFERENCE_IMAGE_SHA256', 'sha256:' + 'a' * 64)
    runtime = collect_runtime_platform()
    assert packager.validate_runtime_platform(runtime) == runtime
    assert 'tokenizers_wheel_archive_sha256' not in runtime
    assert 'tokenizers_wheel_sha256' not in runtime
    metadata['direct_url.json'] = json.dumps({'url': 'https://example.org/tokenizers.whl',
                                            'archive_info': {'hashes': {'sha256': 'b' * 64}}})
    runtime = collect_runtime_platform()
    assert runtime['tokenizers_wheel_archive_sha256'] == 'b' * 64
    assert packager.validate_runtime_platform(runtime) == runtime
    out = tmp_path / 'golden'
    out.mkdir()
    finish_golden(out, dict(set_sha256='test', family='test', checkpoint='test'), [])
    assert packager.validate_runtime_platform(json.loads((tmp_path / 'platform.json').read_text())) == runtime
    assert (out / 'platform.json').read_bytes() == (tmp_path / 'platform.json').read_bytes()
    sealed = {name: {'sha256': packager.digest(tmp_path / name)} for name in ('platform.json', 'golden/platform.json')}
    assert packager.sealed_runtime(tmp_path, sealed) == runtime
    (tmp_path / 'platform.json').unlink()
    only_golden = {'golden/platform.json': sealed['golden/platform.json']}
    assert packager.sealed_runtime(tmp_path, only_golden) == runtime
    (out / 'platform.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='sealed runtime provenance'):
        packager.sealed_runtime(tmp_path, only_golden)
    with pytest.raises(ValueError, match='schema'):
        packager.validate_runtime_platform({**runtime, 'tokenizers_wheel_sha256': 'c' * 64})
    (tmp_path / 'tokenizers/fake.so').write_bytes(b'tampered')
    with pytest.raises(ValueError, match='differs from RECORD'):
        collect_runtime_platform()


def test_top1024_storage_uses_stable_f16_ties_and_normalized_target():
    rows = np.full((2, 1100), -8., dtype='<f2')
    rows[:, 1099] = -1.
    window = dict(tokens=[0, 1099, 1098], roles=['ctx', 'gen', 'ctx'], score_from=1)
    result = packager.compact_tensors(rows, window)
    assert result['top_ids'][0].tolist() == [1099] + list(range(1023))
    assert result['roles'].tolist() == [1, 0]
    assert result['positions'].tolist() == [1, 2]
    assert result['next_token_ids'].tolist() == [1099, 1098]
    for i, target in enumerate([1099, 1098]):
        raw = rows[i].astype(np.float64)
        expected = raw[target] - np.log(np.exp(raw).sum())
        assert result['next_token_log_prob'][i] == np.float32(expected)
        tail = np.delete(raw, result['top_ids'][i])
        assert result['tail_log_mass'][i] == np.float32(np.log(np.exp(tail).sum()))
        assert np.array_equal(result['top_log_probs'][i], rows[i, result['top_ids'][i]])
    rows[0, 0] = np.nan
    with pytest.raises(ValueError, match='non-finite'):
        packager.compact_tensors(rows, window)


def test_public_panel_preserves_tokens_and_generation_identity_not_deployment():
    source = dict(set_sha256='sealed', windows=[dict(tokens=[1, 2], roles=['ctx', 'gen'], score_from=1)],
                  generation_server=dict(build=dict(commit='a' * 40, remote='https://github.com/example/private-repo.git'),
                                         model='Qwen/model', family='qwen4',
                                         settings=[dict(name='snapshot', value='/home/tj/private')]))
    public = packager.public_panel(source)
    assert public['windows'] == source['windows']
    assert public['generation_server'] == dict(build=dict(commit='a' * 40), model='Qwen/model', family='qwen4')
    assert 'settings' in source['generation_server']
    assert 'remote' in source['generation_server']['build']
    assert public['publication_provenance']['source_set_sha256'] == 'sealed'
    source['windows'][0]['provenance'] = 'ghp_' + 'a' * 30
    with pytest.raises(ValueError, match='credential'):
        packager.public_panel(source)


def test_public_panel_drops_provider_request_ids_and_costs_and_keeps_provider_and_model():
    call = dict(function=dict(name='read', arguments='{}'), type='function')
    generation = dict(text_source='api', provider='Some Host', response_model='z-ai/glm-5.4', raw_response_sha256='c' * 64, usage=dict(completion_tokens=7))
    source = dict(set_sha256='sealed', windows=[dict(tokens=[1, 2], roles=['ctx', 'gen'], score_from=1, provenance=dict(
        generation=dict(generation, response_id='gen-123', usage=dict(
            completion_tokens=7, cost=.01, cost_details=dict(upstream_inference_cost=.01), is_byok=False), tool_calls=[dict(call, id='chatcmpl-tool-1')])))])
    public = packager.public_panel(source)
    assert public['windows'][0]['provenance']['generation'] == dict(generation, tool_calls=[call])
    assert source['windows'][0]['provenance']['generation']['response_id'] == 'gen-123'


def test_checkpoint_license_ships_unchanged_and_is_named(tmp_path):
    ours, theirs = tmp_path / 'ours', tmp_path / 'theirs'
    ours.write_text('MIT License\n')
    theirs.write_bytes('GLM-5.4 License\r\n\nCopyright 版权所有\n'.encode())
    entries, terms = packager.copy_licences(tmp_path, ours)
    assert [e['path'] for e in entries] == ['LICENSE'] and terms.endswith('its own upstream license')
    entries, terms = packager.copy_licences(tmp_path, ours, theirs)
    assert (tmp_path / 'CHECKPOINT_LICENSE').read_bytes() == theirs.read_bytes()
    assert entries == [dict(path=n, sha256=packager.digest(p)) for n, p in (('LICENSE', ours), ('CHECKPOINT_LICENSE', theirs))]
    assert 'the GLM-5.4 License, included unchanged as CHECKPOINT_LICENSE' in terms


def test_public_panel_strips_engine_server_deployment_metadata_and_remote():
    engine_server = dict(
        build=dict(commit='b' * 40, dirty=False, remote='https://github.com/example/private-repo.git', version='0.1.0'),
        executor='serve-native',
        family='deepseek_v41',
        model='deepseek-ai/DeepSeek-V4.1-Flash-1214',
        settings=[dict(name='peers', value='192.0.2.1:19881'), dict(name='CONSOLE_URL', value='http://private-host.internal:8781')],
        snapshot='/private/cache/snapshot',
    )
    source = dict(
        set_sha256='sealed',
        windows=[dict(
            tokens=[1, 2], roles=['ctx', 'gen'], score_from=1,
            provenance=dict(generation=dict(text_source='engine', engine_server=engine_server)),
        )],
        generation_server=dict(family='deepseek_v41', model='deepseek-ai/DeepSeek-V4.1-Flash-1214'),
    )
    public = packager.public_panel(source)
    cleaned = public['windows'][0]['provenance']['generation']['engine_server']
    assert cleaned == dict(
        build=dict(commit='b' * 40, dirty=False, version='0.1.0'),
        family='deepseek_v41',
        model='deepseek-ai/DeepSeek-V4.1-Flash-1214',
    )
    assert 'settings' in source['windows'][0]['provenance']['generation']['engine_server']


def test_seal_paths_cannot_escape(tmp_path):
    for value in ('../secret', '/secret', '.'):
        with pytest.raises(ValueError):
            packager.contained(tmp_path, value)
    (tmp_path / 'link').symlink_to('/etc/passwd')
    with pytest.raises(ValueError):
        packager.contained(tmp_path, 'link')

def test_retokenized_panel_caveat_discloses_provisional_legacy_extension():
    panel = dict(windows=[dict(tokenizer_length_extension=dict(reason="extended for tokenizer length"))],
                 retokenized_text_source=dict(caveat="not Step-5's own greedy path; model-generated-span property does not hold."))
    caveat = packager.panel_caveat(panel)
    assert 'extended for tokenizer length' in caveat
    assert 'not byte-comparable' in caveat
    assert 'model-generated-span property does not hold' in caveat
    assert 'not a Step-5-generated panel' in caveat
    assert '#302' in caveat


def test_own_model_text_has_no_borrowed_panel_caveat():
    panel = dict(checkpoint='official', generation_arm=dict(checkpoint='official', text_source='hf'), windows=[])
    assert packager.own_text(panel)
    assert packager.panel_caveat(panel) == ''
    panel['generation_arm']['text_source'] = 'api'
    assert packager.panel_caveat(panel) == ''
    panel['generation_arm']['checkpoint'] = 'borrowed'
    assert not packager.own_text(panel)
    assert '#302' in packager.panel_caveat(panel)


def test_hosted_text_description_discloses_generation_separately_from_logits():
    panel = dict(checkpoint='official', generation_arm=dict(checkpoint='official', text_source='api'))
    description = ('Text generated through `vendor/model` on Cloudflare, fallback disabled, effort high. '
                   'Hosted precision unknown; reference logits independently computed from official MXFP8 weights.')
    assert packager.text_source_note(panel, description) == description + '\n'
    with pytest.raises(ValueError, match='API text requires --text-source-description'):
        packager.text_source_note(panel)
    with pytest.raises(ValueError, match='must not be empty'):
        packager.text_source_note(panel, '  ')
    with pytest.raises(ValueError, match='credential'):
        packager.text_source_note(panel, 'ghp_' + 'a' * 30)
    panel['generation_arm']['text_source'] = 'hf'
    assert packager.text_source_note(panel) == 'Text source: `hf` from the scored model.\n'


def test_reference_card_labels_exclusions_and_independent_implementation():
    arithmetic = 'IEEE F32; native activation QDQ; vision, MTP, BF16 narrowing'
    meta = dict(arithmetic=dict(excluded='vision, MTP, BF16 narrowing'))
    assert packager.arithmetic_note(meta, arithmetic) == (
        'IEEE F32; native activation QDQ. Not modelled: vision, MTP, BF16 narrowing.')
    assert packager.arithmetic_note({}, arithmetic) == arithmetic
    assert packager.arithmetic_note(meta, 'Already complete.') == 'Already complete.'
    assert packager.implementation_note('Independent F32 port of two pinned integrations') == (
        'Reference implementation: Independent F32 port of two pinned integrations.\n'
        'Tokenizer runtime, platform and oracle seal hashes are in qualification.json.\n')


@pytest.mark.parametrize('tool_name', ['package-reference-only-fidelity', 'finalize-fidelity-dataset'])
def test_reference_cli_forwards_hosted_text_description(tmp_path, monkeypatch, tool_name):
    import sys
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location('reference_cli', ROOT / f'scripts/bench/{tool_name}.py')
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    source = tmp_path / 'source'
    (source / 'golden').mkdir(parents=True)
    (source / 'golden/meta.json').write_text(json.dumps(dict(source_pin={})))
    description = 'Hosted vendor/model, Cloudflare only, high effort, unknown precision; independent MXFP8 logits.'
    calls = []

    class Packaged(Exception):
        pass

    def package(*args, **kwargs):
        calls.append((args, kwargs))
        raise Packaged

    if tool_name == 'finalize-fidelity-dataset':
        validator = SimpleNamespace(validate_reference_only=lambda *a, **k: dict(passed=True))
        publisher = SimpleNamespace(package=package, validate_source_pins=lambda *a: None)
        monkeypatch.setattr(tool, 'load_tool', lambda name: validator if name == 'validate-fidelity-dataset' else publisher)
        def expected_source_pins(meta, source_root):
            assert meta == dict(source_pin={})
            assert source_root == source
            return dict(expected='pins')
        monkeypatch.setattr(tool, 'expected_source_pins', expected_source_pins)
    else:
        monkeypatch.setattr(tool, 'package', package)
    monkeypatch.setattr(sys, 'argv', ['tool', '--source', str(source), '--out', str(tmp_path / 'out'),
        '--tokenizer', str(tmp_path / 'tokenizer.json'), '--license', str(ROOT / 'LICENSE'), '--config', 'test',
        '--text-source-description', description])
    with pytest.raises(Packaged):
        tool.main()
    assert len(calls) == 1
    assert calls[0][1]['text_source_description'] == description
    if tool_name == 'finalize-fidelity-dataset':
        assert calls[0][1]['expected_source_pins'] == dict(expected='pins')


def test_text_checkpoint_guard_accepts_only_same_model_or_declared_higher_fidelity():
    from fidelity_windows import validate_text_source
    panel = dict(checkpoint='quant', generation_arm=dict(checkpoint='original'))
    with pytest.raises(ValueError, match='borrowed window text'):
        validate_text_source(panel)
    panel['text_source_declaration'] = dict(scored_checkpoint='quant', text_checkpoint='original',
        relationship='higher_fidelity_same_model', source_kind='original_checkpoint', evidence='vendor base_model mapping')
    validate_text_source(panel)
    assert packager.own_text(panel)
    panel['text_source_declaration']['scored_checkpoint'] = 'other'
    with pytest.raises(ValueError, match='borrowed window text'):
        validate_text_source(panel)


def test_sparse_launch_disclosure_preserves_tiles_and_rejects_missing_parameters():
    launch = dict(official_launch_configuration=False, num_stages=1, block_regions=16,
                  kernel='_sparse_attn_prefill_kernel')
    note = packager.sparse_launch_note(dict(sparse_attention_launch=launch))
    assert 'not the official' in note and 'num_stages=1' in note
    assert 'tiles and region-loop order remain unchanged' in note
    assert packager.sparse_launch_note({}) == ''
    for key, wrong in (('official_launch_configuration', True), ('num_stages', 3), ('block_regions', 8)):
        with pytest.raises(ValueError, match='unsupported'):
            packager.sparse_launch_note(dict(sparse_attention_launch={**launch, key: wrong}))


@pytest.mark.parametrize('decode_gen,prefill_gen', [(8306, 7065), (16000, 1000)])
def test_standard_generated_rows_are_informational_for_every_panel(decode_gen, prefill_gen):
    from fidelity_split import split
    windows = []
    for half, total in [('decode', decode_gen), ('prefill', prefill_gen)]:
        for index, wid in enumerate(split()['sealed'][half]):
            count = min(512, max(0, total - index * 512))
            block = 'E' if wid == 'legacy' else wid[0].upper()
            windows.append(dict(id=wid, block=block, roles=['gen'] + ['ctx'] * (512 - count) + ['gen'] * count,
                                score_from=1))
    result = packager.standard_generated_rows(dict(windows=windows))
    assert result == dict(tier='standard-v2', decode_generated_positions=decode_gen,
                          prefill_generated_positions=prefill_gen,
                          max_min_ratio=max(decode_gen, prefill_gen) / min(decode_gen, prefill_gen),
                          informational_only=True)
    note = packager.standard_generated_note(result)
    assert f'decode {decode_gen:,}; prefill {prefill_gen:,}' in note
    assert 'Informational only' in note and 'not resampled' in note
    assert 'per-position rates' in note


def test_published_quick_note_tracks_the_rust_bench_subset():
    rust = (ROOT / 'rust/crates/cuteafd-bench/src/fidelity_dataset.rs').read_text()
    sealed = re.search(r'pub const QUICK_WINDOWS:.*?= \[(.*?)\];', rust).group(1)
    ids = re.findall(r'"([^"]+)"', sealed)
    assert packager.bench_quick_note() == f'The bench quick subset is {",".join(ids)} (4,096 rows).\n\n'


def test_new_sets_need_ten_thousand_generated_rows_per_half():
    rows = lambda decode, prefill: dict(decode_generated_positions=decode, prefill_generated_positions=prefill)
    packager.require_new_set_generated_rows(rows(10_000, 10_000))
    for decode, prefill, short in ((9_999, 10_000, 'decode has 9,999'), (12_000, 9_371, 'prefill has 9,371')):
        with pytest.raises(ValueError, match=short):
            packager.require_new_set_generated_rows(rows(decode, prefill))


def test_dense_root_wording_is_unchanged_and_v41_root_comes_from_the_manifest():
    # Dense/Step-5 goldens record no root arithmetic: their cards keep the original text byte for byte.
    assert packager.root_description({}, {'reference_snapshot': {'precision': 'official BF16'}}) == (
        'BF16 root', 'Checkpoint-native BF16/F32 tensors and family activation arithmetic, bounded attention, '
        'fixed GEMM rows 128, MTP/cache off.', 'Transformers source')
    # V4.1 has no BF16 master: the root precision is the set manifest's, the arithmetic the golden's own.
    meta = {'root_arithmetic': {'arithmetic': 'Official inference/model.py block by block.', 'source': 'official inference/model.py'}}
    panel = {'reference_snapshot': {'precision': 'official FP8 block dense + MXFP4 experts (no vendor BF16 master)'}}
    precision, arithmetic, source = packager.root_description(meta, panel)
    assert precision == 'root (official FP8 block dense + MXFP4 experts (no vendor BF16 master))'
    assert (arithmetic, source) == ('Official inference/model.py block by block.', 'official inference/model.py')


@pytest.mark.parametrize('root', [packager.KIMI_F32_ROOT, packager.KIMI_K31_F32_ROOT])
def test_sealed_f32_arithmetic_supplies_precision_without_mutating_panel(root):
    import copy
    panel = {'reference_snapshot': {}}
    original = copy.deepcopy(panel)
    meta = {'root_arithmetic': copy.deepcopy(root)}
    precision, arithmetic, source = packager.root_description(meta, panel)
    assert precision == 'root (native MXFP4 experts and shipped BF16/F32 dense tensors, computed in F32)'
    assert arithmetic == root['arithmetic']
    assert source == root['source']
    assert panel == original
    for key in ('arithmetic', 'source'):
        changed = copy.deepcopy(meta)
        changed['root_arithmetic'][key] += ' changed'
        with pytest.raises(ValueError, match='missing reference precision'):
            packager.root_description(changed, panel)
    with pytest.raises(ValueError, match='missing reference precision'):
        packager.root_description({'root_arithmetic': {'arithmetic': 'unknown', 'source': 'unknown'}}, panel)


def test_source_pin_trees_accept_flat_and_nested_and_fail_closed():
    import copy
    flat = {'revision': 'a' * 40, 'model_sha256': 'b' * 64,
            'transformers': '4.57.6', 'checkpoint': 'moonshotai/Kimi-K3'}
    assert packager.validate_source_pins(flat) == flat
    nested = {'base': flat, 'upstream': {'revision': 'c' * 40, 'files': {'decoder.py': 'd' * 64}}}
    assert packager.validate_source_pins(nested) == nested
    assert packager.validate_source_pins(nested, copy.deepcopy(nested)) == nested
    for changed in (dict(nested, base={}), dict(nested, base={'revision': 'e' * 40}),
                    dict(nested, upstream={'revision': 'f' * 40, 'files': {'decoder.py': 'd' * 64}}),
                    dict(nested, unknown=['a' * 40]), dict(nested, unknown=7)):
        with pytest.raises(ValueError, match='source pin'):
            packager.validate_source_pins(changed, nested)
    assert packager.validate_source_pins(dict(flat, transformers='5.28.0.dev0'))
    for value in ('arbitrary descriptive text', '5.28.0.dev', '5.28.0.dev0+local', '5.28.0-dirty', [], 1, None):
        with pytest.raises(ValueError, match='source pin'):
            packager.validate_source_pins({'unknown': value})


def test_published_minimax_flat_pins_are_unchanged():
    published = {
        'cache_programs_sha256': '254a333163abe9332ef223eafff55c0f21c80d40035e4ad002adf8d9694d74bd',
        'fidelity_windows_sha256': 'c3e7ee1805ecd5ec34d1df7a278852d99f92ef1fa440a63aeb0c7aaf72353d21',
        'golden_sha256': '7b4ec6125c90dce48bc86134e93f81589943c9bcdc8c35cf9a2b1fb5e4b6d9f4',
        'model_sha256': 'a0d896d8a4102675008f1e08d9f798cd5bce18bba360993701fe075f171c7f8d',
        'revision': '54e4e69dfc452b1e94a426c24a4fdeeaa8e3ad5e',
        'shape_invariant_sha256': '248de2ac87d65d1a44ba06261afafea159a77708d8a52615911251742e77e14f',
        'transformers_revision': '6b6792ff3b1a434913dc59659d4461acc9c3a51a',
        'transformers_sources_sha256': '36cc69a80fef409a0339d16b9285d96214aa8021901d1a71007735121fc2437d',
        'vllm_revision': '2d40c0609fd672e845ddfef0324ab6d8dd616af4',
        'vllm_sources_sha256': '2fa9e9653084bb940af5f615e297a35390729c098ee54e695614ec50109b2793'}
    # Source pins from immutable 87e0e905 / minimax-m3_1-flash-v1_20261105_own-text-native.
    assert packager.validate_source_pins(published) == published


def test_k31_finalizer_reconstructs_source_identity_and_rejects_tampering(tmp_path, monkeypatch):
    import copy
    import hashlib
    import sys
    from families.kimi_k3 import k31, model
    spec = importlib.util.spec_from_file_location('finalizer', ROOT / 'scripts/bench/finalize-fidelity-dataset.py')
    finalizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(finalizer)
    runtime = {name: 'a' * 64 for name in ('fla_source_sha256', 'transformers_source_sha256',
                                          'compressed_tensors_source_sha256')}
    snapshot = tmp_path / k31.REVISION
    snapshot.mkdir()
    (snapshot / 'config.json').write_text(json.dumps({'model_type': 'kimi_k31'}))
    monkeypatch.setattr(model, 'source_identity', lambda path: {'revision': model.REVISION})
    pins = k31.source_identity(snapshot)
    pins.update(runtime)
    files = {'reference_adapter_sha256': ROOT / 'python/reference/families/kimi_k3/model.py',
             'reference_runner_sha256': ROOT / 'python/reference/families/kimi_k3/golden.py',
             'indexer_ops_sha256': ROOT / 'python/reference/families/mistral_large4/ops.py',
             'shape_invariant_sha256': ROOT / 'python/reference/shape_invariant.py'}
    pins.update({name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in files.items()})
    meta = {'source_pin': pins, 'source_identity_provider': 'families.kimi_k3.k31'}
    expected = finalizer.expected_source_pins(meta)
    assert expected == pins
    assert packager.validate_source_pins(pins, expected) == pins
    with pytest.raises(ValueError, match='source pin'):
        packager.validate_source_pins(pins)
    bad = copy.deepcopy(meta)
    bad['source_pin']['upstream']['vllm']['files']['vllm/models/kimi_k3/nvidia/dsa.py'] = 'f' * 64
    source = tmp_path / 'source'
    (source / 'golden').mkdir(parents=True)
    (source / 'golden/meta.json').write_text(json.dumps(bad))
    validator = type('Validator', (), {'validate_reference_only': staticmethod(lambda *a, **k: {'passed': True})})()
    monkeypatch.setattr(finalizer, 'load_tool', lambda name: validator if name == 'validate-fidelity-dataset' else packager)
    monkeypatch.setattr(sys, 'argv', ['finalize', '--source', str(source), '--out', str(tmp_path / 'out'),
        '--tokenizer', str(snapshot / 'tokenizer_config.json'), '--license', str(ROOT / 'LICENSE'), '--config', 'test'])
    with pytest.raises(ValueError, match='source pin identity differs'):
        finalizer.main()
    assert not (tmp_path / 'out').exists()


@pytest.mark.parametrize('separate_gates', [False, True])
def test_official_forward_roundtrips_into_reference_provenance(separate_gates):
    import copy
    meta = dict(snapshot_identity={}, source_pin={}, platform={}, tokenizers='test', torch='test',
                transformers='test', attention='eager', mtp=False, use_cache=False,
                official_forward=dict(passed=True, comparison='eager IDs; candidate-native weights; scoring unforced',
                                      layers=[dict(layer=1, natural_routing=dict(selection_flip_tokens=1))]))
    if separate_gates:
        meta['gates'] = {'arithmetic': 'F32'}
    original = copy.deepcopy(meta)
    qualification = json.loads(json.dumps({'reference_provenance': packager.reference_provenance(meta, {})}))
    assert qualification['reference_provenance']['official_forward'] == meta['official_forward']
    assert 'candidate-native weights; scoring unforced' in packager.official_forward_note(meta)
    if separate_gates:
        assert qualification['reference_provenance']['gates'] == meta['gates']
    assert meta == original
    without = {key: value for key, value in meta.items() if key != 'official_forward'}
    without['gates'] = {'arithmetic': 'F32'}
    assert 'official_forward' not in packager.reference_provenance(without, {})
    assert packager.official_forward_note(without) == ''


def test_reference_definition_reaches_provenance_and_card():
    meta = dict(snapshot_identity={}, source_pin={}, platform={}, tokenizers='test', torch='test',
                transformers='test', attention='eager', mtp=False, use_cache=False,
                official_forward=dict(passed=True, comparison='untiled versus fixed-M128'),
                reference_definition=dict(rounding_points=dict(kda_qk_round='f32'), tile_geometry=dict(linear_rows=128),
                                          statement='Deliberately F32 at the four rounding points.'))
    provenance = json.loads(json.dumps(packager.reference_provenance(meta, {})))
    assert provenance['reference_definition'] == meta['reference_definition']
    assert packager.official_forward_note(meta) == ('Forward qualification: untiled versus fixed-M128.\n'
                                                    'Reference definition: Deliberately F32 at the four rounding points.\n')
    without = {k: v for k, v in meta.items() if k != 'reference_definition'}
    assert 'reference_definition' not in packager.reference_provenance(without, {})
    assert packager.official_forward_note(without) == 'Forward qualification: untiled versus fixed-M128.\n'


def test_reference_role_metrics_and_card_explain_aggregate_nll():
    validation = dict(nll=3.4, scored_tokens=10, nll_gen=.2, nll_ctx=8.2,
                      gen_top1=.95, scored_tokens_gen=6, scored_tokens_ctx=4)
    metrics = packager.reference_role_metrics(validation)
    assert metrics == {key: value for key, value in validation.items() if key not in ('nll', 'scored_tokens')}
    note = packager.reference_role_note(metrics)
    assert 'Generated-row NLL 0.200000000' in note
    assert 'context-row NLL 8.200000000' in note
    assert '95.0000%' in note
    assert 'Aggregate NLL includes trailing-context rows' in note
    assert 'engine and reference score the same tokens' in note
    with pytest.raises(ValueError, match='aggregate NLL'):
        packager.reference_role_metrics({**validation, 'nll': 4})
    with pytest.raises(ValueError, match='counts mismatch'):
        packager.reference_role_metrics({**validation, 'scored_tokens_gen': 7})
    with pytest.raises(ValueError, match='generated top-1'):
        packager.reference_role_metrics({**validation, 'gen_top1': 1.1})


def test_reference_role_metrics_without_generated_rows():
    metrics = packager.reference_role_metrics(dict(nll=.5, scored_tokens=10,
        nll_gen=None, nll_ctx=.5, gen_top1=None, scored_tokens_gen=0, scored_tokens_ctx=10))
    assert 'n/a (no rows)' in packager.reference_role_note(metrics)


@pytest.mark.parametrize('family,fragment', [('muse_spark', 'BF16'), ('mistral_large4', 'FP8')])
def test_family_golden_roots_map_to_their_precision(family, fragment):
    root = packager.golden_root(family)
    assert fragment in packager.reference_precision(dict(root_arithmetic=root), dict())


def test_glm54_root_is_looked_up_for_its_own_family_only():
    pytest.importorskip('torch')  # GLM-5.4's own check reads its arithmetic from golden.py.
    root = packager.golden_root('glm54')
    assert packager.reference_precision(dict(root_arithmetic=root), dict(family='glm54')) == 'BF16 checkpoint (F32 computation)'
    with pytest.raises(ValueError, match='invalid GLM-5.4 root arithmetic'):
        packager.reference_precision(dict(root_arithmetic=dict(root, source='other')), dict(family='glm54'))


def test_every_listed_root_is_found_without_torch():
    """Matching by arithmetic walks through the whole list, so no entry may need Torch."""
    script = """
import importlib.util, sys
sys.modules['torch'] = None
spec = importlib.util.spec_from_file_location('packager', sys.argv[1])
packager = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packager)
for root, label in packager.ROOT_PRECISIONS:
    assert packager.reference_precision(dict(root_arithmetic=root()), {}) == label
print(len(packager.ROOT_PRECISIONS))
"""
    done = subprocess.run([sys.executable, '-c', script, packager.__file__], capture_output=True, text=True)
    assert done.returncode == 0 and int(done.stdout) >= 12, done.stderr[-2000:]


def test_ling3_root_maps_to_official_fp8_f32():
    from families.ling3 import sources
    root = packager.ling3_root()
    assert root == sources.ROOT_ARITHMETIC
    assert packager.reference_precision(dict(root_arithmetic=root), dict()) == packager.LING3_PRECISION
    label = packager.root_description(dict(root_arithmetic=root), dict(family='ling3'))[0]
    assert label.startswith('root (official FP8 block-128 release') and 'no vendor BF16 master' in label


def test_hy4_full_root_maps_to_bf16_f32():
    root = packager.hy4_full_root()
    assert packager.reference_precision(dict(root_arithmetic=root), dict()) == 'BF16 checkpoint (F32 computation)'
    _, arithmetic, source = packager.root_description({'root_arithmetic': root}, {'family': 'hy4'})
    assert 'adjacent-pair RoPE' in arithmetic and 'adjacent-pair RoPE' in source


def test_text_source_provenance_places_limitation_next_to_top1(tmp_path):
    metrics = packager.reference_role_metrics(dict(
        nll=.8, scored_tokens=10, nll_gen=.4, nll_ctx=1.4, gen_top1=.9407,
        scored_tokens_gen=6, scored_tokens_ctx=4))
    limitation = 'OpenRouter tencent/hy4 Tencent endpoint reports quantization=fp4; scoring is F32 on BF16.'
    note = packager.reference_role_note(metrics, provider_limitation=limitation)
    lines = note.splitlines()
    assert '94.0700%' in lines[0]
    assert lines[1] == f'Provider limitation: {limitation}'
    path = tmp_path / 'endpoint.json'
    payload = {'endpoint': 'https://openrouter.ai/api/v1/chat/completions', 'model': 'tencent/hy4',
               'provider': 'Tencent', 'quantization': 'fp4', 'provider_limitation': limitation}
    path.write_text(json.dumps(payload))
    assert packager.load_text_source_provenance(path) == payload
    empty = tmp_path / 'empty.json'
    empty.write_text('{}')
    with pytest.raises(ValueError, match='non-empty'):
        packager.load_text_source_provenance(empty)


def test_hy4_readme_distinguishes_f32_engram_qdq_from_stock_bf16():
    root = packager.hy4_root()
    _, arithmetic, _ = packager.root_description({'root_arithmetic': root}, {'family': 'hy4_flash'})
    assert 'Engram E4M3 quantize-dequantize in F32' in arithmetic
    assert 'not the stock Transformers BF16 lookup arithmetic' in arithmetic


def test_v41_root_arithmetic_maps_to_official_fp8_mxfp4():
    precision = packager.reference_precision(dict(root_arithmetic=dict(packager.V41_ROOT)), dict())
    assert precision.startswith('official FP8 block dense + MXFP4 experts')
    with pytest.raises(ValueError, match='unrecognized'):
        packager.reference_precision(dict(root_arithmetic=dict(arithmetic='x', source='y')), dict())


def test_v41_1214_reference_pins_and_snapshot_contract(tmp_path):
    """#808: DeepSeek-V4.1-Flash-1214 golden source pins, V41_ROOT arithmetic, and encoding.py
    chat-encoder identity pass reference validation and packaging checks without 1017 hardcoding."""
    import hashlib
    from fidelity_windows import validate_text_source, verify_snapshot

    revision = '8108c1f477ea07125394e8be834696f6f9b13cfe'
    checkpoint = 'deepseek-ai/DeepSeek-V4.1-Flash-1214'
    snap = tmp_path / revision
    (snap / 'encoding').mkdir(parents=True)
    (snap / 'config.json').write_text('{"model_type":"deepseek_v41"}')
    (snap / 'tokenizer.json').write_text('{"version":"1.0"}')
    (snap / 'encoding/encoding.py').write_text('def encode_messages(*a, **k): return ""\ndef tokenize_prompt(p, t): return []\n')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

    arm = {
        'checkpoint': checkpoint,
        'snapshot_revision': revision,
        'config_sha256': sha(snap / 'config.json'),
        'tokenizer_sha256': sha(snap / 'tokenizer.json'),
        'chat_template_kind': 'checkpoint_encoder',
        'chat_template_sha256': sha(snap / 'encoding/encoding.py'),
        'chat_encoder_file': 'encoding/encoding.py',
        'text_source': 'engine',
    }
    panel = {
        'family': 'deepseek_v41',
        'checkpoint': checkpoint,
        'tokenizer_sha256': arm['tokenizer_sha256'],
        'generation_arm': arm,
        'reference_snapshot': {k: arm[k] for k in ('checkpoint', 'snapshot_revision', 'config_sha256', 'tokenizer_sha256')},
        'windows': [],
    }
    validate_text_source(panel)
    assert packager.own_text(panel)
    assert packager.panel_caveat(panel) == ''
    identity = verify_snapshot(panel, snap)
    assert identity['checkpoint'] == checkpoint
    assert identity['snapshot_revision'] == revision

    source_pin = {
        'revision': revision,
        'model_py_sha256': 'a' * 64,
        'kernel_torch_sha256': 'b' * 64,
        'golden_sha256': 'c' * 64,
        'inference_config_sha256': 'd' * 64,
    }
    assert packager.validate_source_pins(source_pin) == source_pin
    meta = {'root_arithmetic': dict(packager.V41_ROOT), 'source_pin': source_pin}
    precision, arithmetic, source = packager.root_description(meta, panel)
    assert precision == f'root ({packager.V41_PRECISION})'
    assert arithmetic == packager.V41_ROOT['arithmetic']
    assert source == packager.V41_ROOT['source']


def test_identity_note_binds_the_computed_set_and_requires_all_windows_equal(tmp_path):
    proof = dict(old_set='a' * 64, new_set='b' * 64, old_rules='c' * 64, new_rules='d' * 64, all_equal=True,
                 windows=[dict(id='a00', equal=True), dict(id='a01', equal=True)])
    path = tmp_path / 'proof.json'
    path.write_text(json.dumps(proof))
    note = packager.identity_note(path, 'a' * 64)
    assert note['equivalent_set_sha256'] == 'b' * 64 and note['windows'] == 2
    with pytest.raises(ValueError, match='does not cover'):
        packager.identity_note(path, 'e' * 64)
    proof['windows'][1]['equal'] = False
    path.write_text(json.dumps(proof))
    with pytest.raises(ValueError, match='differing window'):
        packager.identity_note(path, 'a' * 64)


def test_standard_panel_omits_deployment_from_every_server_copy():
    from fidelity_windows import set_hash
    identity = dict(build=dict(commit='a' * 40, dirty=False), family='nemochonk', model='example/model')
    server = dict(identity, settings=[dict(name='peers', value='192.0.2.1:19881')],
                  snapshot='/private/snapshot', executor='serve-native')
    source = dict(generation_server=server, windows=[
        dict(tokens=[1, 2], roles=['ctx', 'gen'], score_from=1, provenance=dict(server=server))
    ])
    source['set_sha256'] = set_hash(source)
    public = packager.public_panel(source)
    assert public['generation_server'] == public['windows'][0]['provenance']['server'] == identity
    assert public['windows'][0] == dict(source['windows'][0], provenance=dict(server=identity))
    assert public['publication_provenance']['source_set_sha256'] == public['set_sha256'] == set_hash(source)


@pytest.mark.parametrize('text', [
    'torch::Tensor', 'aten::add', 'std::decay', 'prefixfd00::1', 'fd00::1suffix',
    'v10.0.0.1', '10.0.0.1rc1', 'release_v10.0.0.1', 'release_10.0.0.1.2', '1.10.0.0.1', '10.0.0.1.2',
    'https://8.8.8.8:443', '[2001:4860:4860::8888]:443',
])
def test_local_endpoint_check_allows_names_versions_and_global_addresses(text):
    packager.reject_local_endpoints(text)


@pytest.mark.parametrize('endpoint', [
    '10.0.0.1:1234', 'http://[fd00::1]:1234', '192.168.1.1', '::', '::1',
    'served on 192.168.1.5.', '192.168.1.5. Next', 'http://192.168.1.5.', 'fd00::1.',
    'node_192.168.1.5', 'release_10.0.0.1', 'node_fd00::1_primary',
    'fd00::abcd', '[::ffff:10.0.0.1]:80', 'http://127.0.0.1:8000/path',
    'peers=8.8.8.8:1234,172.16.0.1:1234', 'fe80::1%eth0',
])
def test_public_panel_rejects_stray_local_endpoints_without_echoing(endpoint):
    source = dict(set_sha256='sealed', windows=[dict(provenance=dict(extra=[endpoint]))])
    with pytest.raises(ValueError, match='local network address') as error:
        packager.public_panel(source)
    assert endpoint not in str(error.value)


def test_public_panel_allows_loopback_only_in_generated_prose_and_blocks_private_ips():
    for field in ('content', 'reasoning_content'):
        ok = dict(set_sha256='sealed', windows=[dict(
            provenance=dict(generation={field: 'Example URL: http://127.0.0.1:8000/v1 or [::1]:8000'}))
        ])
        packager.public_panel(ok)
        for private in ('192.168.1.5', '10.0.0.1', '172.16.0.1', 'fd00::1', 'fe80::1', '0.0.0.0', '::'):
            bad = dict(set_sha256='sealed', windows=[dict(
                provenance=dict(generation={field: f'Leaked host {private}'}))
            ])
            with pytest.raises(ValueError, match='local network address'):
                packager.public_panel(bad)
    # Loopback remains rejected in generation metadata fields such as endpoint.
    bad_endpoint = dict(set_sha256='sealed', windows=[dict(
        provenance=dict(generation=dict(endpoint='http://127.0.0.1:8000/v1')))
    ])
    with pytest.raises(ValueError, match='local network address'):
        packager.public_panel(bad_endpoint)


def test_public_panel_omits_local_loopback_api_endpoint_and_keeps_global_or_rejects_private():
    for loopback in ('http://127.0.0.1:18394/v1/chat/completions', 'http://[::1]:18394/v1/chat/completions'):
        source = dict(
            set_sha256='sealed',
            generation_arm=dict(text_source='api', checkpoint='inclusionAI/Ling-3.3-flash', endpoint=loopback),
            generation_server=dict(family='ling33', model='inclusionAI/Ling-3.3-flash', endpoint=loopback),
            windows=[dict(
                tokens=[1, 2], roles=['ctx', 'gen'], score_from=1,
                provenance=dict(
                    generation=dict(text_source='api', endpoint=loopback, response_model='inclusionAI/Ling-3.3-flash'),
                    server=dict(text_source='api', endpoint=loopback, family='ling33', model='inclusionAI/Ling-3.3-flash'),
                ),
            )],
        )
        public = packager.public_panel(source)
        assert 'endpoint' not in public['generation_arm']
        assert 'endpoint' not in public['generation_server']
        assert 'endpoint' not in public['windows'][0]['provenance']['generation']
        assert 'endpoint' not in public['windows'][0]['provenance']['server']
        assert source['generation_arm']['endpoint'] == loopback
        assert public['set_sha256'] == public['publication_provenance']['source_set_sha256'] == 'sealed'
    global_url = 'https://openrouter.ai/api/v1/chat/completions'
    hosted = dict(
        set_sha256='sealed',
        generation_arm=dict(text_source='api', endpoint=global_url),
        windows=[dict(provenance=dict(generation=dict(text_source='api', endpoint=global_url),
                                      server=dict(text_source='api', endpoint=global_url)))],
    )
    public_hosted = packager.public_panel(hosted)
    assert public_hosted['generation_arm']['endpoint'] == global_url
    assert public_hosted['windows'][0]['provenance']['generation']['endpoint'] == global_url
    assert public_hosted['windows'][0]['provenance']['server']['endpoint'] == global_url
    for bad in ('http://10.0.0.1:18394/v1/chat/completions', 'http://192.168.1.5:18394/v1/chat/completions',
                'http://0.0.0.0:18394/v1/chat/completions', 'http://127.0.0.1:18394/v1/192.168.1.5',
                'http://127.0.0.1:18394/v1?host=10.0.0.1'):
        rejected = dict(set_sha256='sealed', generation_arm=dict(text_source='api', endpoint=bad), windows=[])
        with pytest.raises(ValueError, match='local network address'):
            packager.public_panel(rejected)


def test_hy4_flash_publication_binds_engram_arithmetic_to_revision():
    from families.hy4_flash import sources
    for revision, (checkpoint, config, index) in sources.CHECKPOINTS.items():
        exact = checkpoint == "tencent/Hy4.1-flash"
        panel = dict(family="hy4_flash", checkpoint=checkpoint)
        meta = dict(snapshot_identity=dict(checkpoint=checkpoint, snapshot_revision=revision),
                    source_pin=dict(checkpoint=checkpoint, revision=revision, config_sha256=config, index_sha256=index),
                    root_arithmetic=sources.EXACT_ROWS_ARITHMETIC if exact else sources.ROOT_ARITHMETIC)
        packager.validate_hy4_flash_root(meta, panel)
        _, arithmetic, _ = packager.root_description(meta, panel)
        assert ("exact BF16 Engram rows" in arithmetic) == exact
        with pytest.raises(ValueError, match="Engram arithmetic"):
            packager.validate_hy4_flash_root(
                dict(meta, root_arithmetic=sources.ROOT_ARITHMETIC if exact else sources.EXACT_ROWS_ARITHMETIC), panel)
        with pytest.raises(ValueError, match="source pins"):
            packager.validate_hy4_flash_root(meta, dict(panel, checkpoint="tencent/Hy4-flash" if exact else "tencent/Hy4.1-flash"))
