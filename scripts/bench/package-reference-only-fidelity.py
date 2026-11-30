#!/usr/bin/env python3
"""Stage a sealed oracle as top-1024 reference-only data; never upload or calibrate."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.numpy import save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'python/reference'))
from fidelity_windows import (
    LONGCTX_PROFILE,
    LONGCTX_SCORED_ROWS,
    LONGCTX_WINDOWS,
    canonical,
    is_constructed_fixture_flag,
    load_json_strict,
    validate_longctx_prefix_probe,
    validate_longctx_prefix_qualification,
    validate_public_metadata,
    validate_public_text,
    validate_reference,
    validate_set,
    validate_snapshot_binding,
    validate_text_source,
)
from checkpoint_tokenizer import load_tokenizer, tokenizer_identity
from fidelity_split import standard_layout

QUICK = ['legacy', 'a00', 'a04', 'a08', 'a20', 'c00', 'd00', 'e00']
POLICY_EXPECT = dict(top1_min=.90, kl_max=.06,
                     tripwires=dict(confident_top1_min=.96, top3_min=.97,
                                    confident_drop_margin=.01, top3_drop_margin=.005))
CAVEAT = ('The source shared text panel contains repeated unrelated source-text splices in 33 scored suffixes; '
          'see cuteafd issue #302. These are teacher-forced reference rows, '
          'not evidence of coherent free-running generation. NLL is not a cross-model quality ranking.')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def contained(root, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts or any(p in ('.', '..') for p in path.parts):
        raise ValueError('unsafe input path')
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()) or result.is_symlink():
        raise ValueError('input escapes sealed root')
    return result


def contained_no_symlink(root, relative):
    path = Path(relative)
    if path.is_absolute() or not path.parts or any(p in ('.', '..') for p in path.parts):
        raise ValueError('unsafe input path')
    cur = root
    for part in path.parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError('symlinked input path refused')
    result = cur.resolve()
    if not result.is_relative_to(root.resolve()):
        raise ValueError('input escapes sealed root')
    return result


def verify_longctx_raw_prefix2_files(source, panel, meta, proof, inventory):
    """Bind each required raw prefix/2 logits.bin to its exact sealed relative path and verify on disk."""
    vocab = proof['vocab']
    golden = source / 'golden'
    # 1. Verify canonical longest_boundary raw logits.bin on disk and in golden-seal.json.
    lb = proof['longest_boundary']
    meta_windows = meta.get('windows')
    if not isinstance(meta_windows, list):
        raise ValueError('real longctx-v1 packaging requires golden meta window entries')
    lb_entry = next((w for w in meta_windows if isinstance(w, dict) and w.get('id') == lb['source_window']), None)
    if lb_entry is None or not isinstance(lb_entry.get('path'), str):
        raise ValueError('real longctx-v1 packaging missing longest_boundary golden window entry')
    lb_rel = str(Path('golden') / lb_entry['path'] / 'logits.bin')
    lb_path = contained_no_symlink(source, lb_rel)
    lb_expected_bytes = LONGCTX_SCORED_ROWS * vocab * 4
    lb_inv = inventory.get(lb_rel)
    if (not lb_path.is_file() or lb_path.stat().st_size != lb_expected_bytes
            or digest(lb_path) != lb['logits_sha256']
            or lb_inv is None or lb_inv.get('sha256') != lb['logits_sha256']
            or lb_inv.get('bytes') != lb_expected_bytes):
        raise ValueError('real longctx-v1 longest_boundary raw logits.bin missing, altered, or unsealed')
    # 2. Verify both band probes (16-24K & 24-32K) raw logits.bin on disk and in golden-seal.json.
    probe_metas = sorted(golden.glob('prefix-gate-*/meta.json'))
    if len(probe_metas) != 2:
        raise ValueError('real longctx-v1 packaging requires two raw prefix-gate-* probe directories')
    seen_bands = set()
    for probe_meta_path in probe_metas:
        probe_dir_rel = probe_meta_path.parent.relative_to(source)
        contained_no_symlink(source, probe_dir_rel)
        pm_rel = str(probe_meta_path.relative_to(source))
        contained_no_symlink(source, pm_rel)
        probe_win_path = probe_meta_path.parent / 'windows.json'
        pw_rel = str(probe_win_path.relative_to(source))
        contained_no_symlink(source, pw_rel)
        # Read-once-hash-once for probe JSONs and verify both against golden-seal.json.
        pw_bytes = probe_win_path.read_bytes()
        pm_bytes = probe_meta_path.read_bytes()
        pw_inv = inventory.get(pw_rel)
        pm_inv = inventory.get(pm_rel)
        if (pw_inv is None or pw_inv.get('sha256') != hashlib.sha256(pw_bytes).hexdigest()
                or pw_inv.get('bytes') != len(pw_bytes)
                or pm_inv is None or pm_inv.get('sha256') != hashlib.sha256(pm_bytes).hexdigest()
                or pm_inv.get('bytes') != len(pm_bytes)):
            raise ValueError('real longctx-v1 raw probe metadata missing, altered, or unsealed')
        probe_set = load_json_strict(pw_bytes, pw_rel)
        probe_meta = load_json_strict(pm_bytes, pm_rel)
        validate_longctx_prefix_probe(probe_set, panel)
        band = probe_set['length_band']
        if band in seen_bands:
            raise ValueError(f'duplicate raw prefix/2 probe for band {band}')
        seen_bands.add(band)
        band_proof = proof['bands'][band]
        if (probe_set['source_window'] != band_proof['source_window']
                or probe_meta.get('set_sha256') != probe_set['set_sha256']
                or probe_meta.get('source_pin') != meta['source_pin']
                or probe_meta.get('snapshot_identity') != meta['snapshot_identity']
                or probe_meta.get('mtp') is not False
                or probe_meta.get('use_cache') is not False
                or probe_meta.get('attention') != 'eager'
                or probe_meta.get('geometry', 'tiled') != 'tiled'
                or 'official_full' in probe_meta
                or len(probe_meta.get('windows', [])) != 2):
            raise ValueError(f'real longctx-v1 {band} raw probe metadata or execution policy differs from sealed golden')
        for i, entry in enumerate(probe_meta['windows']):
            size = band_proof['lengths'][i]
            expected_bytes = (size - band_proof['proof_score_from']) * vocab * 4
            rel_tokens = str(probe_dir_rel / entry['path'] / 'tokens.bin')
            tok_disk = contained_no_symlink(source, rel_tokens)
            tok_inv = inventory.get(rel_tokens)
            if (not tok_disk.is_file() or tok_inv is None
                    or tok_inv.get('sha256') != digest(tok_disk)
                    or tok_inv.get('bytes') != tok_disk.stat().st_size):
                raise ValueError(f'real longctx-v1 {band} raw probe tokens.bin missing, altered, or unsealed')
            rel_logits = str(probe_dir_rel / entry['path'] / 'logits.bin')
            disk_path = contained_no_symlink(source, rel_logits)
            inv_entry = inventory.get(rel_logits)
            expected_sha = band_proof['logits_sha256'][i]
            if (not disk_path.is_file() or disk_path.stat().st_size != expected_bytes
                    or digest(disk_path) != expected_sha
                    or inv_entry is None or inv_entry.get('sha256') != expected_sha
                    or inv_entry.get('bytes') != expected_bytes):
                raise ValueError(f'real longctx-v1 {band} raw probe logits.bin missing, altered, or unsealed')
    if seen_bands != {'16-24K', '24-32K'}:
        raise ValueError('real longctx-v1 packaging requires both 16-24K and 24-32K raw probes on disk')


def expected_source_pins_from_meta(meta):
    """Load the identity provider recorded by the sealed golden, never a family alias."""
    import importlib
    provider = meta.get('source_identity_provider')
    if provider is None:
        return None
    if not isinstance(provider, str) or not re.fullmatch(r'families(?:\.[A-Za-z_]\w*)+', provider):
        raise ValueError('invalid reference source identity provider')
    module = importlib.import_module(provider)
    identity = getattr(module, 'expected_source_identity', None)
    if identity is None:
        return None
    runtime = {key: value for key, value in meta['source_pin'].items()
               if key.endswith('_source_sha256')}
    return identity(runtime)


def validate_source_pins(pins, expected=None):
    """Validate pin trees; descriptive leaves require an exact reference-code identity."""
    from collections.abc import Mapping
    def visit(value, wanted, path):
        if isinstance(value, Mapping):
            if not value or any(not isinstance(key, str) or not key for key in value):
                raise ValueError('invalid source pin mapping')
            if wanted is not None and (not isinstance(wanted, Mapping) or value.keys() != wanted.keys()):
                raise ValueError('source pin identity differs: ' + path)
            for key, child in value.items():
                visit(child, wanted[key] if wanted is not None else None, path + '.' + key)
            return
        if not isinstance(value, str) or not value:
            raise ValueError('invalid source pin leaf: ' + path)
        if wanted is not None:
            if not isinstance(wanted, str) or value != wanted:
                raise ValueError('source pin identity differs: ' + path)
            return
        if not (re.fullmatch(r'[0-9a-f]{40}|[0-9a-f]{64}', value)
                or re.fullmatch(r'\d+\.\d+\.\d+', value)
                or path.rsplit('.', 1)[-1] == 'checkpoint'
                and re.fullmatch(r'[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*', value)):
            raise ValueError('invalid source pin leaf: ' + path)
    if not isinstance(pins, Mapping):
        raise ValueError('invalid source pin mapping')
    visit(pins, expected, 'source_pin')
    return pins


def compact_tensors(full, window):
    """Match existing publication storage, including F16 boundary-tie ordering."""
    n, vocab = full.shape
    if vocab <= 1024 or n != len(window['tokens']) - window['score_from']:
        raise ValueError('invalid full-row geometry')
    ids = np.empty((n, 1024), dtype='<u4')
    probabilities = np.empty((n, 1024), dtype='<f2')
    tails, next_lps = np.empty(n, dtype='<f4'), np.empty(n, dtype='<f4')
    for i in range(n):
        raw = full[i].astype(np.float64)
        if not np.isfinite(raw).all():
            raise ValueError('non-finite oracle row')
        threshold = np.partition(raw, vocab - 1024)[-1024]
        above = np.flatnonzero(raw > threshold)
        tied = np.flatnonzero(raw == threshold)[:1024 - len(above)]
        order = np.concatenate((above, tied))
        order = order[np.lexsort((order, -raw[order]))]
        mask = np.ones(vocab, dtype=bool)
        mask[order] = False
        tail = raw[mask]
        peak = np.max(tail)
        tails[i] = peak + np.log(np.exp(tail - peak).sum(dtype=np.float64))
        peak = np.max(raw)
        normalizer = peak + np.log(np.exp(raw - peak).sum(dtype=np.float64))
        target = window['tokens'][window['score_from'] + i]
        if not 0 <= target < vocab:
            raise ValueError('next token outside vocabulary')
        next_lps[i] = raw[target] - normalizer
        ids[i], probabilities[i] = order, full[i, order]
    start = window['score_from']
    return dict(positions=np.arange(start, start + n, dtype='<u4'),
                next_token_ids=np.array(window['tokens'][start:], dtype='<u4'),
                roles=np.array([r == 'gen' for r in window['roles'][start:]], dtype='u1'),
                top_ids=ids, top_log_probs=probabilities, tail_log_mass=tails,
                next_token_log_prob=next_lps)


# Scored generated rows each standard half of a newly packaged set needs (TJ, 2026-10-20).
# The loader admits published sets from 6,500; new sets are built to this larger floor.
NEW_SET_GENERATED_MIN = 10_000


def require_new_set_generated_rows(rows):
    short = {half: rows[f'{half}_generated_positions'] for half in ('decode', 'prefill')
             if rows[f'{half}_generated_positions'] < NEW_SET_GENERATED_MIN}
    if short:
        raise ValueError(f'new fidelity sets need {NEW_SET_GENERATED_MIN:,} scored generated rows per half; '
                         + ', '.join(f'{half} has {count:,}' for half, count in short.items()))


def standard_generated_rows(panel):
    """Report natural row counts using the consumer's fixed split, never resample."""
    from fidelity_split import standard_ids
    windows = {window['id']: window for window in panel['windows']}
    counts = {}
    for name in ('decode', 'prefill'):
        ids = standard_ids(panel['windows'], name)
        counts[name] = sum(window['roles'][window['score_from']:].count('gen')
                           for window in (windows[wid] for wid in ids))
    small, large = min(counts.values()), max(counts.values())
    return dict(tier='standard-v2', decode_generated_positions=counts['decode'],
                prefill_generated_positions=counts['prefill'],
                max_min_ratio=large / small if small else None, informational_only=True)


def standard_generated_note(counts):
    ratio = counts['max_min_ratio']
    ratio_text = f'{ratio:.6f}' if ratio is not None else 'undefined (zero generated rows)'
    return (f'Standard-v2 generated scored positions: decode {counts["decode_generated_positions"]:,}; '
            f'prefill {counts["prefill_generated_positions"]:,}; max/min ratio {ratio_text}. '
            'Informational only: fixed window IDs are not resampled; each half reports per-position rates.\n')


def reference_role_metrics(validation):
    counts = [validation['scored_tokens_' + role] for role in ('gen', 'ctx')]
    if (any(not isinstance(count, int) or count < 0 for count in counts)
            or sum(counts) != validation['scored_tokens']):
        raise ValueError('reference role counts mismatch')
    for role, count in zip(('gen', 'ctx'), counts):
        value = validation['nll_' + role]
        if (count and (value is None or not np.isfinite(value) or value < 0)
                or not count and value is not None):
            raise ValueError('reference role NLL mismatch')
    top1 = validation['gen_top1']
    if (counts[0] and (top1 is None or not np.isfinite(top1) or not 0 <= top1 <= 1)
            or not counts[0] and top1 is not None):
        raise ValueError('reference generated top-1 mismatch')
    weighted = sum((validation['nll_' + role] or 0) * count
                   for role, count in zip(('gen', 'ctx'), counts)) / sum(counts)
    if not np.isclose(weighted, validation['nll'], rtol=1e-9, atol=1e-8):
        raise ValueError('reference role aggregate NLL mismatch')
    return {key: validation[key] for key in
            ('nll_gen', 'nll_ctx', 'gen_top1', 'scored_tokens_gen', 'scored_tokens_ctx')}


def longctx_role_note(metrics, provider_limitation=None):
    top1 = f'{100 * metrics["gen_top1"]:.4f}%' if metrics['gen_top1'] is not None else 'n/a (no rows)'
    limitation = ''
    if provider_limitation:
        validate_public_text(provider_limitation, scored_text=True)
        limitation = f'Provider limitation: {provider_limitation.strip()}\n'
    return (f'Generated-row NLL {metrics["nll_gen"]:.9f} nat/token '
            f'({metrics["scored_tokens_gen"]:,} rows; 0 context rows; 0 block C rows); '
            f'reference top-1 agreement with generated text {top1}.\n'
            f'{limitation}')


def longctx_prefix_note(proof):
    b1 = proof['bands']['16-24K']
    b2 = proof['bands']['24-32K']
    lb = proof['longest_boundary']
    return (f'Long-context prefix/2 short/extended band checks (starting 64 tokens before each canonical scored suffix; '
            f'16-24K: {b1["lengths"][0]}/{b1["lengths"][1]} at proof_score_from={b1["proof_score_from"]}; '
            f'24-32K: {b2["lengths"][0]}/{b2["lengths"][1]} at proof_score_from={b2["proof_score_from"]}) '
            'each have 512 finite, bit-identical common F32 rows and zero argmax disagreements.\n'
            f'Longest-boundary check (single canonical length {lb["length"]} at canonical_score_from={lb["canonical_score_from"]}) '
            'has 512 finite, bit-exact F32 rows and zero argmax disagreements.\n')


def require_explicit_tripwires(expect):
    tripwires = expect.get('tripwires') if isinstance(expect, dict) else None
    if (not isinstance(tripwires, dict)
            or not all(isinstance(tripwires.get(k), (int, float)) and np.isfinite(tripwires[k])
                       for k in ('confident_top1_min', 'top3_min', 'confident_drop_margin', 'top3_drop_margin'))
            or not (0.0 <= tripwires['confident_top1_min'] <= 1.0 and 0.0 <= tripwires['top3_min'] <= 1.0)
            or tripwires['confident_drop_margin'] != 0.01 or tripwires['top3_drop_margin'] != 0.005):
        raise ValueError('longctx-v1 requires explicit valid POLICY_EXPECT tripwires')


def reference_role_note(metrics, provider_limitation=None):
    def number(value):
        return f'{value:.9f}' if value is not None else 'n/a (no rows)'
    top1 = f'{100 * metrics["gen_top1"]:.4f}%' if metrics['gen_top1'] is not None else 'n/a (no rows)'
    limitation = ''
    if provider_limitation:
        validate_public_text(provider_limitation, scored_text=True)
        limitation = f'Provider limitation: {provider_limitation.strip()}\n'
    return (f'Generated-row NLL {number(metrics["nll_gen"])} nat/token '
            f'({metrics["scored_tokens_gen"]:,} rows); context-row NLL {number(metrics["nll_ctx"])} nat/token '
            f'({metrics["scored_tokens_ctx"]:,} rows); reference top-1 agreement with generated text {top1}.\n'
            f'{limitation}'
            'Aggregate NLL includes trailing-context rows appended after short completions; '
            'these can be out-of-distribution and make aggregate NLL non-comparable across models. '
            'They remain valid teacher-forced fidelity probes: engine and reference score the same tokens.\n')


def load_text_source_provenance(path):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not data:
        raise ValueError('text-source provenance must be a non-empty JSON object')
    validate_public_metadata(data)
    return data


def own_text(panel):
    try:
        validate_text_source(panel)
    except ValueError:
        return False
    return True


def text_source_note(panel, description=None):
    if description is not None:
        if not isinstance(description, str) or not description.strip():
            raise ValueError('text-source description must not be empty')
        validate_public_text(description, scored_text=True)
        return description.strip() + '\n'
    if panel['generation_arm'].get('text_source') == 'api':
        raise ValueError('API text requires --text-source-description naming model, provider, effort and hosted precision')
    if own_text(panel):
        return f'Text source: `{panel["generation_arm"].get("text_source", "local")}` from the scored model.\n'
    return f'Text was generated by `{panel["generation_arm"]["checkpoint"]}`, not by the reference root.\n'


def arithmetic_note(meta, arithmetic):
    excluded = meta.get('arithmetic', {}).get('excluded')
    # Older sealed goldens joined the exclusions into an unlabelled final clause.
    if isinstance(excluded, str) and excluded and arithmetic.endswith('; ' + excluded):
        return arithmetic[:-len('; ' + excluded)] + '. Not modelled: ' + excluded + '.'
    return arithmetic


def implementation_note(source):
    return (f'Reference implementation: {source}.\n'
            'Tokenizer runtime, platform and oracle seal hashes are in qualification.json.\n')


def panel_caveat(panel):
    caveat = '' if own_text(panel) else CAVEAT
    if panel.get('retokenized_text_source'):
        caveat += ' ' + panel['retokenized_text_source']['caveat']
        caveat += ' Provisional chat windows were re-rendered with the target chat template; all windows were retokenized. This is not a Step-5-generated panel.'
    if any(w.get('tokenizer_length_extension') for w in panel['windows']):
        caveat += ' Legacy window: extended for tokenizer length. Window 0 is not byte-comparable with other families legacy windows.'
    return caveat


def sparse_launch_note(meta):
    launch = meta.get('sparse_attention_launch')
    if launch is None:
        return ''
    if (launch.get('official_launch_configuration') is not False or launch.get('num_stages') != 1
            or launch.get('block_regions') != 16 or launch.get('kernel') != '_sparse_attn_prefill_kernel'):
        raise ValueError('unsupported sparse reference launch configuration')
    return ('This is not the official sparse-attention launch configuration: the adapter sets num_stages=1; '
            'official region/head/dimension tiles and region-loop order remain unchanged.\n')


KIMI_F32_ROOT = {
    'arithmetic': 'Reference computed entirely in F32 from the native checkpoint: exact group-32 MXFP4 to F32; '
                  'shipped BF16/F32 dense tensors upcast to F32; F32 activations, block history, router, norms, '
                  'KDA recurrence and eager attention; TF32 disabled in Torch and Triton, highest matmul precision; '
                  'one expert matrix dequantized at a time from a per-layer packed GPU cache; fixed-M128 linears; '
                  'MTP/cache off.\n\nCheckpoint-format note: the release zero-pads native KDA A_log from 96 active heads '
                  'to 128. Each affected tensor is narrowed to the first 96 only after all 32 unused F32 values '
                  'are verified bit-exact positive zero. Per-layer shapes and tail SHA256 checks are recorded in '
                  'reference_provenance.gates.kda_a_log_zero_padding; all other tensor shapes remain strict.',
    'source': 'official checkpoint Python decoder; exact E2M1/E8M0 group-32 MXFP4 decoded directly to F32',
}
KIMI_F32_PRECISION = 'native MXFP4 experts and shipped BF16/F32 dense tensors, computed in F32'
KIMI_K31_F32_ROOT = {**KIMI_F32_ROOT, 'source': (
    'hash-checked official K3 decoder plus isolated K3.1 DSA adapter, cross-checked against pinned vLLM and SGLang; '
    'F32 indexer does not emulate serving E4M3/UE8M0 QDQ; original/fixed-row comparison shares the DSA adapter')}


# Exact sealed root arithmetic written by a family golden -> the root precision it computes.
V41_ROOT = {
    'arithmetic': 'Official inference/model.py block by block with a torch emulation of kernel.py (FP8 block dense, '
                  'MXFP4 experts, FP4 compressed KV); Engram tables row-gathered from the checkpoint shards; MTP and caches off.',
    'source': 'official inference/model.py and kernel emulation',
}
V41_PRECISION = 'official FP8 block dense + MXFP4 experts (no vendor BF16 master)'


def golden_root(family):
    import importlib
    module = importlib.import_module(f'families.{family}.golden')
    return module.Family.golden_meta(None)['root_arithmetic']


def hy4_root():
    from families.hy4_flash.sources import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


def hy4_full_root():
    from families.hy4.sources import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


def ernie55_flash_root():
    from families.ernie55_flash.sources import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


def inkling2_mini_root():
    from families.inkling2_mini.golden import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


ROOT_PRECISIONS = [
    (lambda: KIMI_F32_ROOT, KIMI_F32_PRECISION),
    (lambda: KIMI_K31_F32_ROOT, KIMI_F32_PRECISION),
    (lambda: V41_ROOT, V41_PRECISION),
    (lambda: golden_root('muse_spark'), 'BF16 checkpoint (F32 computation)'),
    (hy4_root, 'BF16 checkpoint (F32 computation; native Engram FP8 round-trip)'),
    (hy4_full_root, 'BF16 checkpoint (F32 computation)'),
    (ernie55_flash_root, 'BF16 checkpoint (F32 computation)'),
    (lambda: golden_root('mistral_large4'), 'official FP8 block-128 (no vendor BF16 master), computed in F32'),
]


def reference_precision(meta, panel):
    precision = panel.get('reference_snapshot', {}).get('precision')
    if isinstance(precision, str) and precision.strip():
        return precision
    for root, label in ROOT_PRECISIONS:
        if meta.get('root_arithmetic') == root():
            return label
    # Mini's golden module imports Torch; unrelated references must package without it.
    if panel.get('family') == 'inkling2_mini' and meta.get('root_arithmetic') == inkling2_mini_root():
        return 'official mixed NVFP4/MXFP8 checkpoint with BF16 dense compute and F32 islands'
    raise ValueError('missing reference precision: unrecognized sealed root arithmetic')


def root_description(meta, panel):
    """Card wording for the logit root: (root label, arithmetic line, pinned
    source). A golden that records its reference arithmetic (V4.1: official
    FP8/MXFP4 root, no BF16 master) states the root precision from the set
    manifest's reference snapshot; dense BF16 goldens keep their wording."""
    root = meta.get('root_arithmetic')
    if root is None:
        return ('BF16 root', 'Checkpoint-native BF16/F32 tensors and family activation arithmetic, bounded attention, '
                'fixed GEMM rows 128, MTP/cache off.', 'Transformers source')
    arithmetic = root['arithmetic']
    if panel.get('family') == 'hy4_flash' and root == hy4_root():
        arithmetic += (' The golden performs Engram E4M3 quantize-dequantize in F32, '
                       'not the stock Transformers BF16 lookup arithmetic.')
    return (f'root ({reference_precision(meta, panel)})', arithmetic, root['source'])


def validate_runtime_platform(runtime):
    required = {'schema', 'image', 'image_sha256', 'compute_capability',
                'tokenizers_dist_sha256', 'tokenizers_hash_kind', 'dependency_install',
                'tokenizers_native_sha256', 'tokenizers_record_sha256'}
    optional = {'tokenizers_wheel_archive_sha256'}
    if (not required <= runtime.keys() or runtime.keys() - required - optional
            or runtime['schema'] != 'cuteafd.fidelity.platform/1'
            or runtime['tokenizers_hash_kind'] != 'sha256 of canonical RECORD-verified installed file inventory'):
        raise ValueError('invalid reference runtime schema')
    for key in required | optional:
        if key.endswith('_sha256') and key in runtime:
            value = runtime[key]
            if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
                raise ValueError('invalid reference runtime digest')
    capability = runtime['compute_capability']
    if (not isinstance(capability, list) or len(capability) != 2
            or any(type(v) is not int or v < 0 for v in capability)
            or not isinstance(runtime['image'], str) or not runtime['image']
            or not isinstance(runtime['dependency_install'], str) or not runtime['dependency_install']):
        raise ValueError('invalid reference runtime identity')
    validate_public_metadata(runtime)
    return copy.deepcopy(runtime)


def public_panel(panel):
    public = copy.deepcopy(panel)
    # Keep immutable generation identity, not deployment arguments or local paths.
    server = public.get('generation_server', {})
    public['generation_server'] = {k: server[k] for k in ('build', 'family', 'model') if k in server}
    # Superseded internal allocation record of early top-up sets (the window ids and per-block
    # counts carry the allocation); never consumed.
    public.pop('topup', None)
    public['publication_provenance'] = {
        **public.get('publication_provenance', {}),
        'source_set_sha256': panel['set_sha256'],
        'identity': 'tokens/roles/score geometry unchanged; deployment settings omitted',
    }
    validate_public_metadata(public)
    return public


def identity_note(path, set_id):
    """An audited equivalence between the computed set and a later manifest of the same tokens."""
    proof = json.loads(Path(path).read_text())
    if proof.get('old_set') != set_id or proof.get('all_equal') is not True or not proof.get('windows'):
        raise ValueError('identity proof does not cover this set with all windows equal')
    if any(not w.get('equal') for w in proof['windows']):
        raise ValueError('identity proof has a differing window')
    return dict(equivalent_set_sha256=proof['new_set'], computed_rules_sha256=proof['old_rules'],
                equivalent_rules_sha256=proof['new_rules'], windows=len(proof['windows']),
                proof_sha256=digest(Path(path)),
                statement='Logits were computed on this set; the equivalent set has byte-identical window tokens, '
                          'roles and score geometry and differs only in recipe metadata.')


def reference_provenance(meta, panel):
    provenance = {k: meta[k] for k in ('snapshot_identity', 'source_pin', 'platform', 'tokenizers', 'torch',
                                      'transformers', 'attention', 'mtp', 'use_cache')}
    if meta.get('source_identity_provider'):
        provenance['source_identity_provider'] = meta['source_identity_provider']
    provenance['gates'] = meta['gates'] if 'gates' in meta else {
        k: meta[k] for k in ('arithmetic', 'expert_storage', 'official_forward', 'fixed_rows') if k in meta}
    if not provenance['gates']:
        raise ValueError('golden records no reference gates')
    # A family's gate block must not hide a separately recorded forward comparison.
    if 'official_forward' in meta:
        provenance['official_forward'] = copy.deepcopy(meta['official_forward'])
    provenance['native_fp32_parameters'] = meta.get(
        'native_fp32_parameters', 'checkpoint F32 tensors kept F32; all computation in F32')
    if meta.get('harness_commit'):
        provenance['harness_commit'] = meta['harness_commit']
    if meta.get('root_arithmetic') is not None:
        provenance['root_arithmetic'] = meta['root_arithmetic']
        provenance['reference_precision'] = reference_precision(meta, panel)
    if sparse_launch_note(meta):
        provenance['sparse_attention_launch'] = meta['sparse_attention_launch']
    return provenance


def official_forward_note(meta):
    comparison = meta.get('official_forward', {}).get('comparison')
    return f'Forward qualification: {comparison}.\n' if comparison else ''


def package(source, out, config, tokenizer_path, license_path, identity=None, *, expected_source_pins=None,
            text_source_description=None, text_source_provenance=None, profile='standard',
            allow_constructed_fixture=False, pre_publish_check=None,
            resolve_source_identity_provider=False):
    if profile not in ('standard', LONGCTX_PROFILE):
        raise ValueError(f'unsupported packaging profile: {profile}')
    if out.exists() or not config or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.' for c in config) or config in ('.', '..'):
        raise ValueError('output must be fresh and config must be a safe component')
    is_longctx = profile == LONGCTX_PROFILE

    def read_checked_json(name):
        raw = contained(source, name).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        parsed = load_json_strict(raw, name) if is_longctx else json.loads(raw)
        return parsed, sha

    meta, meta_sha = read_checked_json('golden/meta.json')
    panel, panel_sha = read_checked_json('golden/windows.json')
    validation, _ = read_checked_json('reference-validation.json')
    seal, seal_sha = read_checked_json('golden-seal.json')
    full_seal, full_seal_sha = read_checked_json('full.sha256.json')
    panel_constructed = is_constructed_fixture_flag(panel, 'panel')
    meta_constructed = is_constructed_fixture_flag(meta, 'golden meta')
    val_constructed = is_constructed_fixture_flag(validation, 'reference validation')
    proof_obj = meta.get('prefix_qualification')
    proof_constructed = (
        is_constructed_fixture_flag(proof_obj, 'prefix_qualification')
        if isinstance(proof_obj, dict) else False
    )
    is_constructed = panel_constructed or meta_constructed or val_constructed or proof_constructed
    if is_longctx:
        if panel.get('profile') != LONGCTX_PROFILE:
            raise ValueError('longctx-v1 packaging requires a panel with profile="longctx-v1"')
        if is_constructed:
            if not allow_constructed_fixture:
                raise ValueError('non_quality_constructed_fixture is refused in real packaging paths')
            if not (panel_constructed and meta_constructed and val_constructed and proof_constructed):
                raise ValueError('constructed fixture requires non_quality_constructed_fixture=true in panel, meta, validation, and prefix_qualification')
        validate_set(panel, allow_constructed_fixture=allow_constructed_fixture)
        if meta.get('family') != panel['family'] or meta.get('checkpoint') != panel['checkpoint']:
            raise ValueError('golden meta family/checkpoint differs from panel')
        # Finding #10: strict longctx snapshot binding applies ONLY to longctx-v1;
        # standard panels retain optional-pin semantics (e.g., fidelity-set.py --backend probe).
        validate_snapshot_binding(panel, meta['snapshot_identity'])
    else:
        if panel.get('profile') is not None:
            raise ValueError('standard packaging refuses non-standard panel profile')
        if is_constructed:
            raise ValueError('non_quality_constructed_fixture is refused in standard packaging')
    validate_text_source(panel)
    text_description = text_source_note(panel, text_source_description)
    rows, rows_sha = read_checked_json('full/rows.json')
    set_id = panel['set_sha256']
    caveat = panel_caveat(panel)
    launch_note = sparse_launch_note(meta)
    if panel['family'] == 'step5' and not launch_note:
        raise ValueError('Step-5 reference must disclose its sparse launch configuration')
    layout_ok = (len(panel['windows']) == LONGCTX_WINDOWS) if is_longctx else bool(standard_layout(panel['windows']))
    if not (validation['passed'] is True and validation['engine_parity'] is False
            and validation['set_sha256'] == seal['set_sha256'] == full_seal['set_sha256'] == meta['set_sha256'] == rows['set_sha256'] == set_id
            and validation['golden_seal_sha256'] == seal_sha
            and validation['full_seal_sha256'] == seal['full_seal_sha256'] == full_seal_sha
            and validation['scored_tokens'] == meta['scored_tokens'] == LONGCTX_SCORED_ROWS * len(panel['windows'])
            and np.isfinite(meta['nll']) and meta['nll'] >= 0 and abs(validation['nll'] - meta['nll']) <= 1e-8
            and layout_ok
            and meta['mtp'] is False and meta['use_cache'] is False and meta['attention'] == 'eager'):
        raise ValueError('unsealed or mismatched oracle evidence')
    inventory = {e['path']: e for e in seal['files']}
    for name, observed_sha in (
        ('golden/meta.json', meta_sha),
        ('golden/windows.json', panel_sha),
        ('full/rows.json', rows_sha),
    ):
        if observed_sha != inventory[name]['sha256']:
            raise ValueError('sealed metadata differs')
    # Review #363 NIT 3: only import a family source_identity_provider AFTER golden/meta.json passes seal verification.
    if is_longctx and expected_source_pins is None and resolve_source_identity_provider:
        expected_source_pins = expected_source_pins_from_meta(meta)
    proof = meta.get('prefix_qualification')
    if is_longctx:
        # Finding #1: route longctx-v1 admission through validate_reference() so geometry="official-full"
        # and any official_full key are refused consistently across sealer and packager.
        proof_vocab = validate_reference(meta, panel, allow_constructed_fixture=allow_constructed_fixture)
        if proof_vocab != rows['vocab']:
            raise ValueError('prefix/2 vocab mismatches oracle rows vocab')
        if not is_constructed:
            proof_sha = hashlib.sha256(canonical(proof)).hexdigest()
            if (validation.get('schema') != 'cuteafd.fidelity.reference-validation/2'
                    or validation.get('profile') != LONGCTX_PROFILE
                    or validation.get('prefix2_raw_verified') is not True
                    or validation.get('prefix2_proof_sha256') != proof_sha):
                raise ValueError('real longctx-v1 packaging requires raw-verified reference-validation/2 prefix/2 proof')
            # Finding #8: bind every required raw logit to its exact sealed relative path and verify on disk.
            verify_longctx_raw_prefix2_files(source, panel, meta, proof, inventory)
    else:
        if (not isinstance(proof, dict)
                or proof.get('passed') is not True or proof.get('finite') is not True or proof.get('rows') != 512
                or proof.get('different_rows') != [] or proof.get('argmax_disagreements') != 0
                or proof.get('lengths') != [576, 640] or proof.get('score_from') != 64
                or proof.get('fixed_rows') != 128 or proof.get('set_sha256') != set_id
                or proof.get('snapshot_identity') != meta['snapshot_identity']):
            raise ValueError('invalid reference prefix qualification')
    validate_source_pins(meta['source_pin'], expected_source_pins)
    if meta['source_pin'].get('checkpoint', meta['checkpoint']) != meta['checkpoint']:
        raise ValueError('source pin checkpoint differs')
    if rows['dtype'] != '<f2' or rows['kind'] != 'log_softmax':
        raise ValueError('unsupported oracle rows')
    tokenizer = load_tokenizer(tokenizer_path)
    tokenizer_pin = tokenizer_identity(tokenizer_path.parent)
    if (tokenizer_pin['tokenizer_sha256'] != meta['snapshot_identity']['tokenizer_sha256']
            or tokenizer_pin.get('tokenizer_files') != meta['snapshot_identity'].get('tokenizer_files')):
        raise ValueError('reference tokenizer differs')
    for window in panel['windows']:
        bad_media = (window.get('media', []) != []) if is_longctx else bool(window.get('media'))
        if bad_media or len(window['tokens']) - window['score_from'] != 512:
            raise ValueError('only the sealed text panel is supported')
        text = (tokenizer.decode(window['tokens']) if tokenizer_pin.get('tokenizer_kind') else
                tokenizer.decode(window['tokens'], skip_special_tokens=False))
        validate_public_text(text, scored_text=True)
    precision, arithmetic, runtime_source = root_description(meta, panel)
    public = public_panel(panel)
    provenance = reference_provenance(meta, panel)
    runtime, runtime_sha = read_checked_json('platform.json')
    if runtime_sha != inventory['platform.json']['sha256']:
        raise ValueError('sealed runtime provenance differs')
    provenance['runtime'] = validate_runtime_platform(runtime)
    equivalence = identity_note(identity, set_id) if identity else None
    if equivalence:
        provenance['equivalent_set'] = equivalence
    role_metrics = reference_role_metrics(validation)
    if is_longctx:
        if (role_metrics['scored_tokens_gen'] != LONGCTX_SCORED_ROWS * LONGCTX_WINDOWS
                or role_metrics['scored_tokens_ctx'] != 0
                or role_metrics['nll_ctx'] is not None):
            raise ValueError('longctx-v1 requires 100% generated scored rows and zero context rows')
        generated_rows = None
    else:
        generated_rows = standard_generated_rows(panel)
        require_new_set_generated_rows(generated_rows)
    expect = copy.deepcopy(POLICY_EXPECT)
    expect_provenance = 'declared policy floors; independent of engine measurements'
    if panel['family'] == 'inkling2_mini':
        # This pinned root mixes 20 NVFP4 and 4 MXFP8 equally sized expert banks.
        # Both payload (4.667) and payload plus block scales (5.125) are mid-tier.
        expect.update(top1_min=.93, kl_max=.05)
        expect_provenance = '3 to <6 routed expert bpw tier; pooled generated rows, independent of engine measurements'
    if is_longctx:
        require_explicit_tripwires(expect)
    provider_provenance = load_text_source_provenance(text_source_provenance) if text_source_provenance else None
    entries = {e['id']: e for e in rows['windows']}
    sealed_rows = {e['path']: e for e in full_seal['files']}
    if set(entries) != {w['id'] for w in panel['windows']} or len(entries) != len(panel['windows']):
        raise ValueError('oracle coverage differs')
    window_specs = []
    for window in panel['windows']:
        wid = window['id']
        if not wid or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in wid):
            raise ValueError('unsafe window id')
        entry = entries[wid]
        path = contained(source / 'full', entry['path'])
        if (entry['positions'] != list(range(window['score_from'], len(window['tokens'])))
                or entry['shape'] != [512, rows['vocab']]
                or entry['sha256'] != sealed_rows[entry['path']]['sha256']):
            raise ValueError('full oracle checksum or geometry differs')
        window_specs.append((window, wid, entry, path))
    if not license_path.is_file():
        raise ValueError(f'missing license file: {license_path}')
    # Review #363 #3 & #4: keep staging_parent private (0700), build inside a normal-umask
    # child staged_out, copy-and-hash each row file once into private scratch before compacting
    # (zero double-open TOCTOU), run ALL privacy/pre_publish checks BEFORE renaming staged_out -> out,
    # and always clean up only this run's staging_parent in finally.
    out.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = Path(tempfile.mkdtemp(prefix=f'.{out.name}.staging-', dir=out.parent))
    try:
        staged_out = staging_parent / out.name
        staged_out.mkdir()
        destination = staged_out / config
        destination.mkdir(parents=True)
        (destination / 'windows.json').write_bytes(canonical(public) + b'\n')
        license_bytes = license_path.read_bytes()
        validate_public_text(license_bytes.decode('utf-8'))
        (destination / 'LICENSE').write_bytes(license_bytes)
        expected_row_bytes = 512 * rows['vocab'] * 2
        files = []
        for window, wid, entry, path in window_specs:
            # Copy source bytes ONCE into private 0700 parent while computing SHA-256 (eliminates TOCTOU).
            private_copy = staging_parent / f'.row-{wid}.f16'
            hasher = hashlib.sha256()
            copied = 0
            with path.open('rb') as src_stream, private_copy.open('wb') as dst_stream:
                while chunk := src_stream.read(8 * 1024 * 1024):
                    hasher.update(chunk)
                    dst_stream.write(chunk)
                    copied += len(chunk)
            if copied != expected_row_bytes or hasher.hexdigest() != entry['sha256']:
                raise ValueError('full oracle checksum or geometry differs')
            try:
                full = np.memmap(private_copy, dtype='<f2', mode='r', shape=(512, rows['vocab']))
                tensors = compact_tensors(full, window)
                del full
            finally:
                private_copy.unlink(missing_ok=True)
            target = destination / f'{wid}.safetensors'
            save_file(tensors, str(target))
            files.append(dict(window=wid, path=target.name, bytes=target.stat().st_size,
                              sha256=digest(target), shape=[512, 1024], source_full_sha256=entry['sha256']))
            print(f'packaged {config}/{wid}', flush=True)
        if is_longctx:
            # Review #363 #5: encode staged-only / non-publishable limits inside qualification.json
            # and manifest.json (before hashing) so copying the folder can never strip the staging guard.
            qualification = dict(schema='cuteafd.fidelity.qualification/2', profile=LONGCTX_PROFILE,
                                 kind='reference',
                                 qualifies=False,
                                 reference_checks_passed=not is_constructed,
                                 staged_only=True,
                                 publishable=False,
                                 **role_metrics,
                                 engine_parity=False,
                                 qualification_scope='longctx-v1 (16K-32K only): staged reference logits, storage and prefix/2 checks only; does not prove engine quality or authorize publishing',
                                 set_sha256=set_id, nll=meta['nll'], scored_tokens=meta['scored_tokens'],
                                 prefix_qualification=meta['prefix_qualification'], reference_validation=validation,
                                 reference_provenance=provenance, panel_caveat=caveat)
            if is_constructed:
                qualification['non_quality_constructed_fixture'] = True
        else:
            qualification = dict(schema='cuteafd.fidelity.qualification/1', kind='reference', qualifies=True,
                                 **role_metrics, standard_generated_rows=generated_rows,
                                 engine_parity=False, qualification_scope='reference logits, storage and prefix invariance',
                                 set_sha256=set_id, nll=meta['nll'], scored_tokens=meta['scored_tokens'],
                                 prefix_qualification=meta['prefix_qualification'], reference_validation=validation,
                                 reference_provenance=provenance, panel_caveat=caveat)
        if provider_provenance is not None:
            qualification['text_source_provenance'] = provider_provenance
        validate_public_metadata(qualification)
        (destination / 'qualification.json').write_bytes(canonical(qualification) + b'\n')
        snapshot = meta['snapshot_identity']
        manifest = dict(schema='cuteafd.fidelity.dataset/2' if is_longctx else 'cuteafd.fidelity.dataset/1',
                        **({'profile': LONGCTX_PROFILE, 'scope_tokens': [16384, 32768],
                            'staged_only': True, 'publishable': False} if is_longctx else {}),
                        kind='reference-top1024-plus-tail', config=config,
                        family=panel['family'], checkpoint=panel['checkpoint'], root_checkpoint=dict(id=snapshot['checkpoint'], revision=snapshot['snapshot_revision']),
                        set_sha256=set_id, vocab=rows['vocab'], top_k=1024,
                        expect=expect, expect_provenance=expect_provenance,
                        windows_sha256=digest(destination / 'windows.json'), qualification_sha256=digest(destination / 'qualification.json'),
                        files=files, licence_files=[dict(path='LICENSE', sha256=digest(destination / 'LICENSE'))],
                        packaging_source_commit=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                        packaging_source_sha256=digest(Path(__file__)),
                        publication_status=('CONSTRUCTED_MOCK_ONLY' if is_constructed else 'STAGED_ONLY') if is_longctx else 'REFERENCE',
                        text_checkpoint=panel['generation_arm']['checkpoint'], panel_caveat=caveat)
        if is_longctx and is_constructed:
            manifest['non_quality_constructed_fixture'] = True
        if launch_note:
            manifest['reference_execution'] = dict(sparse_attention_launch=meta['sparse_attention_launch'])
        manifest['reference_sha256'] = hashlib.sha256(canonical(manifest)).hexdigest()
        validate_public_metadata(manifest)
        (destination / 'manifest.json').write_bytes(canonical(manifest) + b'\n')
        provider_limitation = provider_provenance.get('provider_limitation') if provider_provenance else None
        if is_longctx:
            panel_description = ('Long-context panel (`longctx-v1`, 16,384-32,768 tokens ONLY, full tier only): '
                                 '32 independent windows (8 per block x length_band cell; blocks A and B only; '
                                 'zero block C rows; 100% generated scored rows; no quick or standard subsets).\n')
            subset_line = ''
            role_note_text = longctx_role_note(role_metrics, provider_limitation=provider_limitation)
            std_note_text = ''
            prefix_note_text = longctx_prefix_note(proof)
            publish_line = 'Staged reference checks only (`staged_only: true`, `publishable: false`); does not prove engine quality and is not publishable until dataset/2 consumer support is enabled.\n'
            if is_constructed:
                fixture_banner = (
                    '> **NON-QUALITY CONSTRUCTED FIXTURE (`staged_only: true`, `publishable: false`):** '
                    'Mock pipeline test artifact only (`non_quality_constructed_fixture: true`); '
                    'never valid fidelity or release evidence.\n\n'
                )
            else:
                fixture_banner = (
                    '> **STAGED ONLY (`staged_only: true`, `publishable: false`):** '
                    'Staged long-context reference bundle pending dataset/2 consumer support; '
                    'does not prove engine quality and must not be published or used as quality evidence.\n\n'
                )
        else:
            panel_description = ('Own-model text: fixed prompts, checkpoint chat template, and real fixture tool execution.\n'
                                 if own_text(panel) else
                                 'Provisional foreign-text panel: chat windows use the target chat template; all 64 windows were retokenized with character-span roles.\n'
                                 if panel.get('retokenized_text_source') else
                                 'All 64 windows, tokens, roles and score geometry are unchanged from the pinned shared panel.\n')
            subset_line = 'The bench quick subset is legacy,a00,a04,a08,a20,c00,d00,e00 (4,096 rows).\n\n'
            role_note_text = reference_role_note(role_metrics, provider_limitation=provider_limitation)
            std_note_text = standard_generated_note(generated_rows)
            prefix_note_text = 'The 576/640-token prefix probes have 512 byte-identical common F32 rows and zero argmax disagreements.\n'
            publish_line = 'No engine run is required to finish or publish this dataset.\n'
            fixture_banner = ''
        provider_json_block = (
            '\nCaptured text-source endpoint metadata:\n\n```json\n'
            + json.dumps(provider_provenance, indent=2, sort_keys=True)
            + '\n```\n\n'
            if provider_provenance else ''
        )
        card = (f'# {config}\n\n{fixture_banner}Numerical fidelity reference dataset, not a training corpus or a general quality ranking.\n\n'
                f'Official {precision}: `{snapshot["checkpoint"]}` at `{snapshot["snapshot_revision"]}`.\n'
                f'{text_description}'
                f'{panel_description}'
                f'{subset_line}'
                '## Qualification\n\n'
                f'{meta["scored_tokens"]:,} scored positions; reference NLL {meta["nll"]:.15f} nat/token.\n'
                f'{role_note_text}'
                f'{std_note_text}'
                f'{prefix_note_text}'
                f'{arithmetic_note(meta, arithmetic)}\n'
                f'{official_forward_note(meta)}'
                f'{launch_note}'
                f'{implementation_note(runtime_source)}'
                f'{publish_line}'
                f'Declared policy floors: top-1 >={expect["top1_min"]:.0%}, KL <={expect["kl_max"]:.2f} nat, '
                'confident top-1 >=96%, top-3 >=97%.\n\n'
                '## Storage\n\n'
                'One safetensors file per window: U32 positions, next_token_ids and top_ids; U8 roles; F16 top_log_probs; '
                'F32 tail_log_mass and next_token_log_prob. Top-1024 selection uses the sealed full F16 rows with lower-ID boundary ties.\n'
                'Tail and target masses normalize the F16 oracle; no paired engine equivalence is asserted.\n\n'
                + (f'## Panel Caveat\n\n{caveat}\n\n' if caveat else '') +
                '## Provenance And Privacy\n\n'
                f'Source set: `{set_id}`. Raw deployment settings and local paths are omitted.\n'
                + provider_json_block
                + (f'Equivalent set: `{equivalence["equivalent_set_sha256"]}` (recipe rules `{equivalence["equivalent_rules_sha256"][:12]}`; '
                   f'computed under `{equivalence["computed_rules_sha256"][:12]}`) has byte-identical tokens, roles and score geometry '
                   f'in all {equivalence["windows"]} windows; audit proof sha256 `{equivalence["proof_sha256"]}`.\n' if equivalence else '') +
                'Public text and metadata pass credential/private-key/personal-data screening. Original public MIT notice is preserved verbatim.\n'
                'Reference data is MIT licensed; the official checkpoint remains subject to its own upstream license.\n')
        validate_public_text(card, scored_text=True)
        (destination / 'README.md').write_text(card)
        if is_longctx and is_constructed:
            # Constructed mock fixtures are NEVER publishable index entries; emit a
            # non-qualifying receipt instead of config-entry.json.
            result = dict(
                name=config,
                path=f'{config}/manifest.json',
                sha256=digest(destination / 'manifest.json'),
                non_quality_constructed_fixture=True,
                qualifies=False,
                staged_only=True,
                publishable=False,
                publication_status='CONSTRUCTED_MOCK_ONLY',
            )
            (staged_out / 'mock-fixture-receipt.json').write_bytes(canonical(result) + b'\n')
        elif is_longctx:
            # Finding #9 / #363 #5: keep longctx-v1 staged-only (no live config-entry.json advertisement)
            # until the cuteafd-bench dataset/2 + qualification/2 consumer lands on dev.
            result = dict(
                name=config,
                path=f'{config}/manifest.json',
                sha256=digest(destination / 'manifest.json'),
                profile=LONGCTX_PROFILE,
                consumer_schema='cuteafd.fidelity.dataset/2',
                staged_only=True,
                publishable=False,
                publication_status='STAGED_ONLY',
            )
            (staged_out / 'staged-entry.json').write_bytes(canonical(result) + b'\n')
        else:
            # This is an index entry, not a replacement for the shared live configs.json.
            result = dict(name=config, path=f'{config}/manifest.json', sha256=digest(destination / 'manifest.json'))
            (staged_out / 'config-entry.json').write_bytes(canonical(result) + b'\n')
        if pre_publish_check is not None:
            pre_publish_check(destination, manifest)
        staged_out.rename(out)
        return result
    finally:
        shutil.rmtree(staging_parent, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'out', 'tokenizer', 'license'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--config', required=True)
    parser.add_argument('--profile', choices=('standard', LONGCTX_PROFILE), default='standard',
                        help='dataset profile (default: standard schema/1; longctx-v1 emits schema/2)')
    parser.add_argument('--identity-proof', type=Path, help='audited token-identity proof to a later manifest')
    parser.add_argument('--text-source-description', help='public text provenance; required for API text: model, provider, effort, hosted precision and independent reference logits')
    parser.add_argument('--text-source-provenance', type=Path, help='optional JSON file recording captured text-source endpoint/provider metadata and any provider limitation')
    parser.add_argument('--allow-constructed-fixture-for-mock-test', action='store_true',
                        help='mock-test only: admit non_quality_constructed_fixture=true inputs for longctx-v1')
    args = parser.parse_args()
    kwargs = dict(
        text_source_description=args.text_source_description,
        text_source_provenance=args.text_source_provenance,
    )
    if args.profile != 'standard':
        kwargs.update(
            profile=args.profile,
            allow_constructed_fixture=args.allow_constructed_fixture_for_mock_test,
            resolve_source_identity_provider=True,
        )
    print(json.dumps(package(args.source, args.out, args.config, args.tokenizer, args.license,
                             args.identity_proof, **kwargs), indent=2))
    print('Staged only; no upload or engine qualification performed.')


if __name__ == '__main__':
    main()
