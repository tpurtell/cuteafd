"""Quant file layout rule: whole layers per file, one stack per file (item 392)."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'quantization'))
sys.path.insert(0, str(ROOT / 'scripts/lib'))
import file_layout  # noqa: E402
import mc_manifest  # noqa: E402
import repack_layout  # noqa: E402


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, bytes); deterministic layout."""
    header, offset, payload = {'__metadata__': {'format': 'pt'}}, 0, b''
    for name, (dtype, shape, data) in sorted(tensors.items()):
        header[name] = dict(dtype=dtype, shape=shape, data_offsets=[offset, offset + len(data)])
        offset += len(data)
        payload += data
    encoded = json.dumps(header, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    path.write_bytes(struct.pack('<Q', len(encoded)) + encoded + payload)


def blob(name, size):
    return (hashlib.sha256(name.encode()).digest() * (size // 32 + 1))[:size]


def test_pack_stack_keeps_layers_whole_and_balances():
    sizes = {f'model.layers.{layer}.mlp.experts.{e}.w.trellis': 10 for layer in range(6) for e in range(4)}
    sizes['lm_head.weight'] = 7
    files = file_layout.pack_stack(sizes, min_bytes=50, max_bytes=100)
    assert sum(len(f) for f in files) == len(sizes)
    for names in files:
        assert sum(sizes[n] for n in names) <= 100
    owner = {n: i for i, names in enumerate(files) for n in names}
    for layer in range(6):
        assert len({owner[f'model.layers.{layer}.mlp.experts.{e}.w.trellis'] for e in range(4)}) == 1
    # Numeric, not lexical, layer order; outer tensors last.
    assert files[0][0].startswith('model.layers.0.') and 'lm_head.weight' in files[-1]
    assert [n for n in files[0] if '.layers.1.' in n]


def test_oversized_layer_gets_its_own_file_and_small_tail_folds():
    sizes = {f'layers.{layer}.experts.{e}.up': 30 for layer in range(3) for e in range(3)}
    files = file_layout.pack_stack(sizes, min_bytes=20, max_bytes=50)
    assert [len(f) for f in files] == [3, 3, 3]
    tail = file_layout.pack_stack({'layers.0.a': 40, 'layers.1.a': 40, 'norm.weight': 1},
                                  min_bytes=20, max_bytes=45)
    assert tail == [['layers.0.a'], ['layers.1.a', 'norm.weight']]
    # A short tail that cannot merge is rebalanced across the last two files.
    for count, size, expected in ((9, 11, [44, 22, 33]), (7, 14, [42, 28, 28])):
        files = file_layout.pack_stack({f'layers.{i}.a': size for i in range(count)}, min_bytes=20, max_bytes=50)
        assert [len(f) * size for f in files] == expected
    with pytest.raises(ValueError):
        file_layout.pack_stack({'a': 1}, min_bytes=10, max_bytes=5)


def test_layer_units_cover_decoder_drafter_and_tables():
    assert file_layout.layer_unit('language_model.model.layers.12.self_attn.q_proj.weight') == (
        'language_model.model.layers.', 12)
    assert file_layout.layer_unit('mtp.0.eh_proj.weight') == ('mtp.', 0)
    assert file_layout.layer_unit('model.embed_tokens.weight') is None
    assert file_layout.is_expert('layers.3.feed_forward.experts.7.up_proj.trellis')
    assert not file_layout.is_expert('layers.3.mlp.shared_experts.up_proj.weight')
    assert file_layout.is_table('model.layers.1.engram_layer.multi_head_embedding.embedding.weight')
    assert file_layout.is_table('layers.14.engram.embed.scale')
    assert file_layout.is_table('model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_7.weight')
    assert not file_layout.is_table('model.layers.1.engram_layer.key_projs.0.weight')
    assert not file_layout.is_table('layers.1.engram.wkv.weight')


def mc_maps():
    """Ergo-shaped MC: K8/K6 reuse names, experts in 4 blocks per layer, K6 alias."""
    shared, original, k8, k6 = {}, {}, {}, {}
    for layer in range(3):
        shared[f'layers.{layer}.attention_norm.weight'] = f'native-layer-{layer:03d}-0001.safetensors'
        for block in range(4):
            shared[f'layers.{layer}.feed_forward.experts.{block}.up_proj.trellis'] = (
                f'shared-layer-{layer:03d}-experts-{block}-0001.safetensors')
        original[f'layers.{layer}.attention.wo.weight'] = f'original-layer-{layer:03d}-0001.safetensors'
        k8[f'layers.{layer}.attention.wo.trellis'] = f'k8-compact-layer-{layer:03d}-0001.safetensors'
        k6[f'layers.{layer}.attention.wo.trellis'] = f'k6-compact-layer-{layer:03d}-0001.safetensors'
    k8['mtp.0.eh_proj.trellis'] = 'k8-compact-layer-mtp-0001.safetensors'
    k6['mtp.0.eh_proj.trellis'] = 'k8-compact-layer-mtp-0001.safetensors'  # drafter alias
    return {'original': shared | original, 'k8-compact': shared | k8, 'k6-compact': shared | k6}


def test_mc_stacks_separate_views_with_reused_names():
    maps = mc_maps()
    stacks = file_layout.mc_tensor_stacks(maps)
    assert stacks['k8-compact-layer-001-0001.safetensors', 'layers.1.attention.wo.trellis'] == 'k8-compact'
    assert stacks['k6-compact-layer-001-0001.safetensors', 'layers.1.attention.wo.trellis'] == 'k6-compact'
    assert stacks['k8-compact-layer-mtp-0001.safetensors', 'mtp.0.eh_proj.trellis'] == 'k8-compact'
    assert stacks['native-layer-000-0001.safetensors', 'layers.0.attention_norm.weight'] == 'native'
    errors = file_layout.check_layout(file_layout.files_of(maps.values()), stacks)
    assert errors == [f'experts layers.{layer} spans 4 files' for layer in range(3)]


def test_checker_refuses_mixed_stacks_and_split_layers():
    weight_map = {'layers.0.mlp.experts.0.w': 'a.safetensors', 'layers.0.self_attn.q.weight': 'a.safetensors',
                  'layers.1.self_attn.q.weight': 'b.safetensors', 'layers.1.self_attn.k.weight': 'c.safetensors',
                  'layers.1.engram.embed.weight': 'd.safetensors', 'layers.1.engram.embed.scale': 'e.safetensors'}
    stacks = file_layout.plain_tensor_stacks(weight_map)
    errors = file_layout.check_layout(file_layout.files_of([weight_map]), stacks)
    assert errors == ['a.safetensors mixes stacks core, experts', 'core layers.1 spans 2 files']
    with pytest.raises(ValueError, match='one-file-per-layer'):
        file_layout.require_layout(file_layout.files_of([weight_map]), stacks)


def test_plan_files_is_compliant_by_construction():
    stacks = {'experts': {f'layers.{l}.experts.{e}.w': 3 for l in range(5) for e in range(3)},
              'native': {f'layers.{l}.norm.weight': 1 for l in range(5)} | {'embed.weight': 4}}
    plan = file_layout.plan_files(stacks, min_bytes=5, max_bytes=10)
    assert all(f.startswith(stack + '-') for f, (stack, _) in plan.items())
    physical = {(f, n): stack for f, (stack, names) in plan.items() for n in names}
    assert file_layout.check_layout({f: names for f, (_, names) in plan.items()}, physical) == []
    with pytest.raises(ValueError, match='unsafe stack'):
        file_layout.plan_files({'../x': {'a': 1}})


def build_mc_snapshot(root):
    """A tiny Ergo-style MC snapshot with block-split experts on disk."""
    maps = mc_maps()
    files = {}
    for view, weight_map in maps.items():
        for name, filename in weight_map.items():
            dtype, shape = ('BF16', [4, 2]) if name.endswith('.weight') else ('I16', [2, 2, 2])
            files.setdefault(filename, {})[name] = (dtype, shape, blob(filename + name, 16))
    for filename, tensors in files.items():
        write_safetensors(root / filename, tensors)
    shared = set.intersection(*(set(m.items()) for m in maps.values()))
    core = {}
    for view, weight_map in maps.items():
        index, config, quantize, _ = mc_manifest.FILES[view]
        (root / index).write_text(json.dumps(dict(metadata=dict(total_size=16 * len(weight_map)),
                                                  weight_map=weight_map)))
        (root / config).write_text(json.dumps(dict(model_type='ergo', view=view)))
        (root / quantize).write_text(json.dumps(dict(quant_method='exl3', view=view)))
        core[view] = sorted(n for n, f in weight_map.items() if (n, f) not in shared)
    manifest = mc_manifest.build(root, source_repo='org/src', source_revision='a' * 40, core_tensors=core)
    (root / 'cuteafd-mc.json').write_text(json.dumps(manifest))
    (root / 'README.md').write_text('card\n')
    return maps


def test_repack_snapshot_is_byte_identical_and_loader_consistent(tmp_path):
    source, staging = tmp_path / 'snapshot', tmp_path / 'staging'
    source.mkdir()
    maps = build_mc_snapshot(source)
    assert file_layout.audit(source)['violations']
    with pytest.raises(ValueError, match='one-file-per-layer'):
        file_layout.require_snapshot_layout(source)

    record = repack_layout.repack(source, staging, workers=1, max_bytes=10_000, log=lambda _: None)
    assert record['complete']
    sealed = {f: row for f, row in record['files'].items() if 'sha256' in row}
    assert file_layout.require_snapshot_layout(staging)['files'] == len(sealed)
    for filename, row in sealed.items():
        assert hashlib.sha256((staging / filename).read_bytes()).hexdigest() == row['sha256']
    assert record['tensor_map']['k6-compact']['layers.1.attention.wo.trellis']['source'] == (
        'k6-compact-layer-001-0001.safetensors')
    assert (staging / 'README.md').read_text() == 'card\n'
    manifest = json.loads((staging / 'cuteafd-mc.json').read_text())
    mc_manifest.validate(manifest, staging)  # loader-equivalent digests and fingerprints
    for view, old_map in maps.items():
        new_map = json.loads((staging / mc_manifest.FILES[view][0]).read_text())['weight_map']
        assert new_map.keys() == old_map.keys()
        for name in old_map:
            old_header, old_base = repack_layout.read_header(source / old_map[name])
            new_header, new_base = repack_layout.read_header(staging / new_map[name])
            old, new = old_header[name], new_header[name]
            assert (old['dtype'], old['shape']) == (new['dtype'], new['shape'])
            with open(source / old_map[name], 'rb') as a, open(staging / new_map[name], 'rb') as b:
                a.seek(old_base + old['data_offsets'][0])
                b.seek(new_base + new['data_offsets'][0])
                assert a.read(16) == b.read(16)
    # K6's drafter alias still points at the K8 stack's bytes.
    k6 = json.loads((staging / 'model.k6.safetensors.index.json').read_text())['weight_map']
    assert k6['mtp.0.eh_proj.trellis'].startswith('k8-compact-')
    with pytest.raises(FileExistsError):
        repack_layout.repack(source, staging, workers=1, max_bytes=10_000, log=lambda _: None)


def test_repack_one_stack_slice_and_plan_only(tmp_path, capsys):
    source, staging = tmp_path / 'snapshot', tmp_path / 'staging'
    source.mkdir()
    build_mc_snapshot(source)
    repack_layout.repack(source, tmp_path / 'unused', dry_run=True, max_bytes=10_000)
    assert 'experts: 1 files' in capsys.readouterr().out
    assert not (tmp_path / 'unused').exists()
    record = repack_layout.repack(source, staging, stacks=['original'], workers=1, max_bytes=10_000,
                                  log=lambda _: None)
    assert not record['complete']
    assert [f for f, row in record['files'].items() if 'sha256' in row] == ['original-00001-of-00001.safetensors']
    assert sorted(p.name for p in staging.iterdir()) == ['layout-repack-original.json',
                                                         'original-00001-of-00001.safetensors']
    with pytest.raises(ValueError, match='outside'):
        repack_layout.repack(source, source / 'inside', workers=1)


def test_engram_table_found_through_index_under_any_shard_name():
    table = 'model.layers.1.engram_layer.multi_head_embedding.embedding.weight'
    engram = dict(layers=[dict(tensor=table, parts=[dict(tensor=table[:-7] + '.strided_00000',
                                                         file='engram-fp8-layer-01-part-00000.safetensors')])])
    mc_manifest._check_engram_index(engram, {table: 'tables-00001-of-00001.safetensors'}, [])
    with pytest.raises(ValueError, match='BF16 Engram'):
        mc_manifest._check_engram_index(engram, {table: 't.safetensors', 'x.weight': 't.safetensors'}, [])


def test_repack_resume_reverifies_and_rejected_shards_never_get_final_names(tmp_path, monkeypatch):
    source, staging = tmp_path / 'snapshot', tmp_path / 'staging'
    source.mkdir()
    build_mc_snapshot(source)
    repack_layout.repack(source, staging, stacks=['original'], workers=1, max_bytes=10_000, log=lambda _: None)
    full = repack_layout.repack(source, staging, workers=1, max_bytes=10_000, resume=True, log=lambda _: None)
    assert full['complete'] and full['producer_check'] == dict(status='no-producer-validation')
    # A readback mismatch leaves only the .partial, so a rerun is not blocked by a bad final file.
    target = tmp_path / 'bad'
    real = repack_layout._hash_span
    monkeypatch.setattr(repack_layout, '_hash_span', lambda *a: real(*a)[::-1])
    with pytest.raises(ValueError, match='differ from source'):
        repack_layout.repack(source, target, stacks=['native'], workers=1, max_bytes=10_000, log=lambda _: None)
    assert not list(target.glob('native-*.safetensors'))
    assert list(target.glob('.native-*.partial'))


def test_truncated_readback_raises_instead_of_spinning(tmp_path):
    path = tmp_path / 'short.bin'
    path.write_bytes(b'abc')
    with open(path, 'rb') as stream, pytest.raises(ValueError, match='truncated'):
        repack_layout._hash_span(stream, 0, 10)


def test_producer_hashes_checked_for_every_source_file(tmp_path):
    source = tmp_path / 'snapshot'
    source.mkdir()
    build_mc_snapshot(source)
    weights = sorted(p.name for p in source.glob('*.safetensors'))
    good = {n: hashlib.sha256((source / n).read_bytes()).hexdigest() for n in weights}
    (source / 'package-validation.json').write_text(json.dumps(dict(new_file_sha256=good)))
    record = repack_layout.repack(source, tmp_path / 'a', workers=1, max_bytes=10_000, log=lambda _: None)
    assert record['producer_check']['source_files'] == len(weights)
    bad = dict(good, **{weights[0]: '0' * 64})
    (source / 'package-validation.json').write_text(json.dumps(dict(new_file_sha256=bad)))
    with pytest.raises(ValueError, match='producer SHA256'):
        repack_layout.repack(source, tmp_path / 'b', workers=1, max_bytes=10_000, log=lambda _: None)
