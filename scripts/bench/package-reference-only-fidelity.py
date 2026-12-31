#!/usr/bin/env python3
"""Stage a sealed oracle as top-1024 reference-only data; never upload or calibrate."""
import argparse
import copy
import hashlib
import ipaddress
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.parse

import numpy as np
from safetensors.numpy import save_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'python/reference'))
from fidelity_windows import (NATIVE_QWEN4_GEOMETRY, NATIVE_QWEN4_PROOF, canonical,
                              reference_geometry, validate_public_metadata, validate_public_text,
                              validate_text_source, validated_text_geometry, validate_native_standard_panel)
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
                or re.fullmatch(r'\d+\.\d+\.\d+(\.dev\d+)?', value)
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


def bench_quick_note():
    # Published datasets use the sealed bench-v1 subset even when the raw
    # reference records a larger quick_windows list for local JSON scoring.
    return f'The bench quick subset is {",".join(QUICK)} ({512 * len(QUICK):,} rows).\n\n'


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


LING3_PRECISION = ('official FP8 block-128 release (BF16 embeddings, routers and head as stored; '
                   'no vendor BF16 master), computed in F32')


def ling3_root():
    from families.ling3.sources import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


def inkling2_mini_root():
    from families.inkling2_mini.golden import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


def qwen4_moe_root():
    from families.qwen4_moe.sources import ROOT_ARITHMETIC
    return ROOT_ARITHMETIC


ROOT_PRECISIONS = [
    (qwen4_moe_root, 'BF16 checkpoint (F32 computation)'),
    (lambda: KIMI_F32_ROOT, KIMI_F32_PRECISION),
    (lambda: KIMI_K31_F32_ROOT, KIMI_F32_PRECISION),
    (lambda: V41_ROOT, V41_PRECISION),
    (lambda: golden_root('muse_spark'), 'BF16 checkpoint (F32 computation)'),
    (lambda: golden_root('muse_glimmer'), 'BF16 checkpoint (F32 computation)'),
    (lambda: golden_root('ergo'), 'BF16 checkpoint (native mixed BF16/F32 computation)'),
    (hy4_root, 'BF16 checkpoint (F32 computation; native Engram FP8 round-trip)'),
    (hy4_full_root, 'BF16 checkpoint (F32 computation)'),
    (ernie55_flash_root, 'BF16 checkpoint (F32 computation)'),
    (lambda: golden_root('mistral_large4'), 'official FP8 block-128 (no vendor BF16 master), computed in F32'),
    (ling3_root, LING3_PRECISION),
]


def validate_hy4_flash_root(meta, panel):
    from families.hy4_flash import sources
    snapshot = meta["snapshot_identity"]
    revision = snapshot["snapshot_revision"]
    if revision not in sources.CHECKPOINTS:
        raise ValueError("unknown Hy4-flash snapshot revision")
    checkpoint, config, index = sources.CHECKPOINTS[revision]
    pins = meta["source_pin"]
    if (snapshot["checkpoint"] != checkpoint or panel["checkpoint"] != checkpoint
            or pins.get("checkpoint") != checkpoint or pins.get("revision") != revision
            or pins.get("config_sha256") != config or pins.get("index_sha256") != index):
        raise ValueError("Hy4-flash checkpoint and source pins differ")
    expected = sources.ROOT_ARITHMETIC if revision == sources.REVISION else sources.EXACT_ROWS_ARITHMETIC
    if meta.get("root_arithmetic") != expected:
        raise ValueError("Hy4-flash Engram arithmetic differs from the pinned checkpoint")


def reference_precision(meta, panel):
    if panel.get("family") == "hy4_flash":
        from families.hy4_flash import sources
        if meta.get("root_arithmetic") == sources.EXACT_ROWS_ARITHMETIC:
            return "BF16 checkpoint (F32 computation, exact BF16 Engram rows)"
    if panel.get('family') == 'ling33':
        from families.ling33.golden import ROOT_ARITHMETIC
        if meta.get('root_arithmetic') != ROOT_ARITHMETIC:
            raise ValueError('invalid Ling-3.3 root arithmetic')
        return 'official FP8 block-128 release (F32 computation with BF16 M-RoPE phases)'
    if panel.get('family') == 'nemochonk':
        from families.nemochonk.sources import root_arithmetic
        if meta.get('root_arithmetic') != root_arithmetic(meta['snapshot_identity']['snapshot_revision']):
            raise ValueError('invalid NemoChonk root arithmetic')
        return 'official BF16 core and MXFP4 routed experts (F32 computation)'
    # Its golden module imports Torch, so it stays out of ROOT_PRECISIONS, which every family walks through.
    if panel.get('family') == 'glm54':
        if meta.get('root_arithmetic') != golden_root('glm54'):
            raise ValueError('invalid GLM-5.4 root arithmetic')
        return 'BF16 checkpoint (F32 computation)'
    if panel.get('family') == 'qwen4_moe':
        if meta.get('geometry') == NATIVE_QWEN4_GEOMETRY:
            from families.qwen4_moe.native_contract import ROOT_ARITHMETIC
            expected = ROOT_ARITHMETIC
        else:
            expected = qwen4_moe_root()
        if meta.get('root_arithmetic') != expected:
            raise ValueError('invalid Qwen4 MoE root arithmetic')
        return 'BF16 checkpoint (F32 computation)'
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
    if panel.get('family') == 'lfm3' and meta.get('geometry') == 'official-full':
        return ('BF16 root', 'Unmodified pinned LiquidAI full-sequence BF16 forward, full-length vocabulary '
                'head, eager attention, TF32/MTP/cache off; no tiled or prefix-equality claim.',
                'LiquidAI pinned Transformers checkpoint code')
    root = meta.get('root_arithmetic')
    if panel.get('family') == 'qwen4_moe' and meta.get('geometry') == NATIVE_QWEN4_GEOMETRY:
        reference_precision(meta, panel)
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


def sealed_runtime(source, inventory):
    # finish_golden writes identical runtime metadata beside and inside golden/.
    # A private conversion may transfer just the sealed golden/ tree.
    names = [name for name in ('platform.json', 'golden/platform.json') if name in inventory]
    if not names or len({inventory[name]['sha256'] for name in names}) != 1:
        raise ValueError('missing or inconsistent sealed runtime provenance')
    for name in names:
        if digest(contained(source, name)) != inventory[name]['sha256']:
            raise ValueError('sealed runtime provenance differs')
    return validate_runtime_platform(json.loads(contained(source, names[0]).read_bytes()))


def _public_server(server):
    if not isinstance(server, dict):
        return server
    cleaned = {k: copy.deepcopy(server[k]) for k in ('build', 'family', 'model') if k in server}
    if isinstance(cleaned.get('build'), dict):
        cleaned['build'].pop('remote', None)
    return cleaned


def reject_local_endpoints(value, *, _allow_loopback=False, _path=()):
    """Catch deployment addresses outside known server fields. Never echo a match."""
    if isinstance(value, dict):
        for key, item in value.items():
            reject_local_endpoints(key)
            # Model-generated prose fields (already encoded verbatim in window tokens)
            # may cite loopback examples like 127.0.0.1 when explaining local-server
            # source files (e.g. client.rs). Private/link-local/unspecified addresses
            # remain rejected everywhere, and loopback stays rejected in all metadata.
            prose = (_path == ('windows', 'provenance', 'generation')
                     and key in ('content', 'reasoning_content')
                     and isinstance(item, str))
            reject_local_endpoints(item, _allow_loopback=prose, _path=(*_path, key))
    elif isinstance(value, list):
        for item in value:
            reject_local_endpoints(item, _allow_loopback=False, _path=_path)
    elif isinstance(value, str):
        # Check all JSON strings, including readable window text and prompts.
        # Treat underscores as host-label separators and a final period as
        # punctuation. Keep namespace names and longer dotted versions intact.
        ipv4 = r'(?:[0-9]{1,3}\.){3}[0-9]{1,3}'
        ipv6 = rf'(?:[0-9a-fA-F]{{0,4}}:){{2,7}}(?:{ipv4}|[0-9a-fA-F]{{0,4}})'
        start = r'(?<![^\W_])(?<!\.)'
        end = r'(?![^\W_]|\.\w)'
        for candidate in re.findall(rf'{start}(?:{ipv4}|(?<!:){ipv6}(?!:)){end}', value):
            try:
                address = ipaddress.ip_address(candidate)
            except ValueError:
                continue
            if not address.is_global and not (_allow_loopback and address.is_loopback):
                raise ValueError('local network address in publication metadata')


def copy_licences(destination, license_path, checkpoint_license=None):
    """(manifest entries, the card's words on the checkpoint's terms). Both texts ship byte for byte."""
    copies = {'LICENSE': license_path}
    terms = 'the official checkpoint remains subject to its own upstream license'
    if checkpoint_license is not None:
        copies['CHECKPOINT_LICENSE'] = checkpoint_license
        title = checkpoint_license.read_text(encoding='utf-8').strip().splitlines()[0].strip()
        terms += f', the {title}, included unchanged as CHECKPOINT_LICENSE'
    for name, path in copies.items():
        shutil.copyfile(path, destination / name)
    return [dict(path=name, sha256=digest(destination / name)) for name in copies], terms


def _drop_loopback_api_endpoint(record):
    """Omit local loopback bind URLs recorded by --backend api against a local server."""
    if not isinstance(record, dict) or record.get('text_source') != 'api':
        return
    endpoint = record.get('endpoint')
    if not isinstance(endpoint, str):
        return
    parsed = urllib.parse.urlsplit(endpoint)
    if (parsed.scheme not in ('http', 'https') or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment):
        return
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        return
    if not address.is_loopback:
        return
    reject_local_endpoints(parsed.path)
    record.pop('endpoint', None)


def public_panel(panel):
    public = copy.deepcopy(panel)
    # Keep immutable generation identity, not deployment arguments, git remotes, or local paths.
    public['generation_server'] = _public_server(public.get('generation_server', {}))
    _drop_loopback_api_endpoint(public.get('generation_arm'))
    for window in public.get('windows', []):
        if not isinstance(window, dict):
            continue
        provenance = window.get('provenance')
        if not isinstance(provenance, dict):
            continue
        generation = provenance.get('generation')
        if isinstance(generation, dict):
            if 'engine_server' in generation:
                generation['engine_server'] = _public_server(generation['engine_server'])
            _drop_loopback_api_endpoint(generation)
            # The provider's request identifiers and our bill: no reader needs them. Its name, model and token counts stay.
            generation.pop('response_id', None)
            for key in ('cost', 'cost_details', 'is_byok'):
                (generation.get('usage') or {}).pop(key, None)
            for call in generation.get('tool_calls') or []:
                call.pop('id', None)
        win_server = provenance.get('server')
        if isinstance(win_server, dict) and any(k in win_server for k in ('settings', 'executor', 'snapshot', 'build')):
            provenance['server'] = _public_server(win_server)
        else:
            _drop_loopback_api_endpoint(win_server)
    # Superseded internal allocation record of early top-up sets (the window ids and per-block
    # counts carry the allocation); never consumed.
    public.pop('topup', None)
    public['publication_provenance'] = {
        **public.get('publication_provenance', {}),
        'source_set_sha256': panel['set_sha256'],
        'identity': 'tokens/roles/score geometry unchanged; deployment settings omitted',
    }
    validate_public_metadata(public)
    reject_local_endpoints(public)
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
    if panel.get('family') == 'lfm3' and meta.get('geometry') == 'official-full':
        return {k: meta[k] for k in ('snapshot_identity', 'source_pin', 'geometry', 'reference',
                                      'dtype', 'torch', 'transformers', 'cuda', 'attention', 'mtp', 'use_cache')}
    provenance = {k: meta[k] for k in ('snapshot_identity', 'source_pin', 'platform', 'tokenizers', 'torch',
                                      'transformers', 'attention', 'mtp', 'use_cache')}
    if meta.get('geometry') == NATIVE_QWEN4_GEOMETRY:
        provenance['geometry'] = NATIVE_QWEN4_GEOMETRY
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
    # Geometry and rounding points that define the logits (a family whose tiling changes them).
    if meta.get('reference_definition') is not None:
        provenance['reference_definition'] = copy.deepcopy(meta['reference_definition'])
    if meta.get('root_arithmetic') is not None:
        provenance['root_arithmetic'] = meta['root_arithmetic']
        provenance['reference_precision'] = reference_precision(meta, panel)
    if sparse_launch_note(meta):
        provenance['sparse_attention_launch'] = meta['sparse_attention_launch']
    return provenance


def official_forward_note(meta):
    comparison = meta.get('official_forward', {}).get('comparison')
    note = f'Forward qualification: {comparison}.\n' if comparison else ''
    if meta.get('reference_definition'):
        note += f"Reference definition: {meta['reference_definition']['statement']}\n"
    return note


def qwen_hosted_text_note(expected):
    from families.qwen4_moe.hosted_text import LENGTH_USAGE, CONTEXT_USAGE, NORMALIZED_USAGE, WIRE_FREE_USAGE
    if expected["hosted_usage_matching"] == WIRE_FREE_USAGE:
        text = (f'Hosted model text: OpenRouter model `{expected["hosted_model"]}`, '
                f'provider `{expected["hosted_provider"]}`, returned model `{expected["hosted_response_model"]}`. '
                'High reasoning effort; hosted revision and precision unknown. '
                'Exact native visible reason/content segments, provider prompt and structurally reconciled completion counts; '
                'no provider native-ID attestation. All historical controls are context, including the exact uncounted '
                'terminal separator for a proved stop. Mid-content length excludes only exact locally synthesized terminal closure. '
                'Proved trailing ASCII layout normalization in reasoning-only length retains only exact visible IDs; '
                'discarded whitespace and closure contribute zero generated rows. Reference arithmetic remains separate F32.\n')
        validate_public_text(text, scored_text=True)
        return text
    normalized = expected["hosted_usage_matching"] == NORMALIZED_USAGE
    context = expected["hosted_usage_matching"] in (CONTEXT_USAGE, NORMALIZED_USAGE)
    count_label = "retained completion" if expected["hosted_usage_matching"] in (LENGTH_USAGE, CONTEXT_USAGE, NORMALIZED_USAGE) else "completion"
    length_note = ('For a proved cap-truncated reasoning-only response, only the exact visible prefix is retained; '
                   'the verified local historical-turn closure controls are excluded. '
                   if expected["hosted_usage_matching"] in (LENGTH_USAGE, CONTEXT_USAGE, NORMALIZED_USAGE) else '')
    # Sealed context evidence verifies only on its exact source/adapter tree;
    # stray untracked fixture files change the inventory and fail closed.
    context_note = ('Structured tool turns are separately accounted context-only receipts; the provider-reported completion count '
                    'can differ from local envelope length, and local normalized envelopes are not attributed to provider tokens. '
                    'Only exact deterministic read-only public fixture results '
                    'can condition one following visible turn; no tool envelope contributes generated rows. '
                    if context else '')
    if normalized:
        counts = ("provider prompt and ordinary visible-turn completion/reasoning counts, or "
                  "raw untrimmed visible reasoning/completion counts (proved normalized length turns)")
        normalization_note = (
            "In the separately proved reasoning-only length mode, exact ordinary raw visible token counts "
            "match reported reasoning and completion; only the byte-exact retained native prefix is scored. "
            "Discarded trailing ASCII layout whitespace and synthesized closure controls contribute no generated rows. "
            "Ordinary modes retain exact untrimmed count matching. ")
    else:
        counts = (f"provider prompt, {count_label} (visible turns only) and visible reasoning counts"
                  if context else f"provider prompt, {count_label} and visible reasoning counts")
        normalization_note = ""
    text = (f'Hosted model text: OpenRouter model `{expected["hosted_model"]}`, '
            f'provider `{expected["hosted_provider"]}`, returned model `{expected["hosted_response_model"]}`. '
            'High reasoning effort requested; actual hosted checkpoint revision and precision unknown. '
            'Visible text reconstructed using the pinned local BF16-root native tokenizer; '
            f'{counts} must match exactly (not proof of native IDs). '
            + length_note + context_note + normalization_note + 'Reference arithmetic remains separate F32.\n')
    validate_public_text(text, scored_text=True)
    return text


def qwen_hosted_panel(panel):
    return (panel.get("family") == "qwen4_moe" and
            panel.get("generation_arm", {}).get("generation_identity_schema") in
            ("cuteafd.qwen4_moe.hosted-own-text/1", "cuteafd.qwen4_moe.hosted-own-text/2",
             "cuteafd.qwen4_moe.hosted-own-text/3", "cuteafd.qwen4_moe.hosted-own-text/4"))


# Qwen4's physical native F32 proof is frozen at c06. Publication may name
# c93 only through the separately reviewed, exact non-MTP equivalence cert.
# Fail closed until the actual post-score certificate has been reviewed.
QWEN_TARGET_ROOT_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
QWEN_SCORER_COMMIT = "87e808c09d1a82525981555b92eba2595dc58d82"
QWEN_ROOT_EQUIVALENCE_SHA256 = "d67af92df15421f5be35568db0a43ed9302f62500f70d832525771f8450369cb"
QWEN_ROOT_EQUIVALENCE_SCHEMA = "cuteafd.qwen4_moe.non-mtp-equivalence/1"
QWEN_ROOT_EQUIVALENCE_COUNTS = {
    "total_tensors": 1466, "non_mtp_tensors": 1435,
    "checked_changed_shard_non_mtp": 1207, "identical_blob_non_mtp": 228,
    "scorer_read_tensors": 1102, "excluded_mtp_tensors": 31, "changed_mtp_tensors": 31,
}
QWEN_ROOT_EQUIVALENCE_FIELDS = {
    "schema", "checkpoint", "scoring_source_revision", "target_root_revision",
    "scorer_source_commit", "arithmetic_path_sha256", "scoring_source_pin_sha256",
    "scoring_lfs_lock_sha256", "config_sha256", "tokenizer_sha256", "tokenizer_files",
    "tensor_index_sha256", "scoring_headers_sha256", "target_headers_sha256",
    "scoring_lfs_inventory_sha256", "target_lfs_inventory_sha256", "read_set_sha256",
    "evidence_manifest_sha256", "changed_mtp_names_sha256", "counts", "passed",
}


def validate_qwen_root_equivalence(path, meta, panel, source_pin, *, approved_sha256):
    """Validate compact cert only after reopening the immutable c06 raw proof.

    The trust anchor is the exact reviewed canonical digest, never a caller's
    self-attested passed/count assertion. The package entry point has no
    digest override. The keyword here allows protocol-only unit testing.
    """
    from families.qwen4_moe import sources, qualification
    from families.qwen4_moe.hosted_text import unique_json

    if (panel.get("family") != "qwen4_moe" or meta.get("geometry") != NATIVE_QWEN4_GEOMETRY):
        raise ValueError("root equivalence is exclusive to native Qwen4 F32 publication")
    if not sources.digest_is_sha256(approved_sha256):
        raise ValueError("reviewed Qwen4 root-equivalence certificate SHA is not bound")
    if path is None or Path(path).is_symlink() or not Path(path).is_file():
        raise ValueError("Qwen4 publication requires the reviewed root-equivalence certificate")
    raw = Path(path).read_bytes()
    cert = unique_json(raw)
    if not isinstance(cert, dict) or set(cert) != QWEN_ROOT_EQUIVALENCE_FIELDS:
        raise ValueError("Qwen4 root-equivalence certificate schema fields differ")
    cert_bytes = canonical(cert)
    cert_sha = hashlib.sha256(cert_bytes).hexdigest()
    if raw not in (cert_bytes, cert_bytes + b"\n") or cert_sha != approved_sha256:
        raise ValueError("Qwen4 root-equivalence certificate canonical SHA differs")
    if (cert["passed"] is not True or cert["counts"] != QWEN_ROOT_EQUIVALENCE_COUNTS
            or any(type(v) is not int for v in cert["counts"].values())
            or not sources.digest_is_sha256(cert["evidence_manifest_sha256"])):
        raise ValueError("Qwen4 root-equivalence certificate coverage differs")
    source_sha = hashlib.sha256(canonical(source_pin)).hexdigest()
    proof = meta.get(NATIVE_QWEN4_PROOF, {})
    if (panel.get("checkpoint") != sources.CHECKPOINT or meta.get("checkpoint") != sources.CHECKPOINT
            or panel.get("reference_snapshot") != qualification.IDENTITY
            or meta.get("snapshot_identity") != qualification.IDENTITY
            or meta.get("source_pin") != source_pin or source_pin.get("checkpoint") != sources.CHECKPOINT
            or source_pin.get("revision") != sources.REVISION
            or meta.get("harness_commit") != QWEN_SCORER_COMMIT
            or meta.get("set_sha256") != panel.get("set_sha256")
            or proof.get("set_sha256") != panel.get("set_sha256")
            or proof.get("snapshot_identity") != qualification.IDENTITY
            or proof.get("arithmetic_path_sha256") != source_pin.get("arithmetic_path_sha256")
            or proof.get("longest_window_fit", {}).get("source_pin_sha256") != source_sha
            or proof.get("same_length_replay", {}).get("source_pin_sha256") != source_sha):
        raise ValueError("Qwen4 root-equivalence source must remain the actual sealed c06 proof")
    # Old source facts are those independently reopened by the reference
    # validator. The new target facts and read-set identities are frozen by
    # the reviewed equivalence audit; no target payload/forward claim.
    expected = {
        "schema": QWEN_ROOT_EQUIVALENCE_SCHEMA,
        "checkpoint": sources.CHECKPOINT,
        "scoring_source_revision": sources.REVISION,
        "target_root_revision": QWEN_TARGET_ROOT_REVISION,
        "scorer_source_commit": QWEN_SCORER_COMMIT,
        "arithmetic_path_sha256": source_pin.get("arithmetic_path_sha256"),
        "scoring_source_pin_sha256": source_sha,
        "scoring_lfs_lock_sha256": source_pin.get("lfs_lock_sha256"),
        "config_sha256": qualification.IDENTITY["config_sha256"],
        "tokenizer_sha256": qualification.IDENTITY["tokenizer_sha256"],
        "tokenizer_files": qualification.IDENTITY["tokenizer_files"],
        "tensor_index_sha256": sources.METADATA["model.safetensors.index.json"],
        "scoring_headers_sha256": sources.HEADERS_SHA256,
        "target_headers_sha256": sources.HEADERS_SHA256,
        "scoring_lfs_inventory_sha256": source_pin.get("payload_inventory_sha256"),
        "target_lfs_inventory_sha256": "075acef89cee79f630e43fbce88f036a809d3a46eb81627c244e7dbc2cdb62ec",
        "read_set_sha256": "39f5fcf522ee9134948fd94e6d7ef7a967b0028adc7db248fd33342aea44ef0b",
        "changed_mtp_names_sha256": "20c1434311dfe591366e00420920a9ff59a5f99be2d2e897796f5a583b902b34",
    }
    if (source_pin.get("arithmetic_path_sha256") != "81f0c8459819a3bd2a14817a7afdbd85697c197826725197235b17569f00e066"
            or source_pin.get("lfs_lock_sha256") != "50244a27bbac855e7a335b5c2d088cfdd3de0f67359df74c83127b93cc02cc02"
            or source_pin.get("payload_inventory_sha256") != "f4b5e3f40bdce92f030e8e897de18e309dac7514b97699bace201530d402433c"
            or source_pin.get("headers_sha256") != sources.HEADERS_SHA256
            or source_pin.get("config_sha256") != qualification.IDENTITY["config_sha256"]
            or any(cert[k] != v for k, v in expected.items())):
        raise ValueError("Qwen4 root-equivalence certificate source or target binding differs")
    validate_public_metadata(cert)
    return {
        "scoring_source_revision": cert["scoring_source_revision"],
        "target_root_revision": cert["target_root_revision"],
        "root_equivalence_sha256": cert_sha,
    }, cert


def qwen_root_equivalence_note(lineage):
    if lineage is None:
        return ""
    return (f'Physical F32 scoring used BF16 root `{lineage["scoring_source_revision"]}`; '
            f'publication target `{lineage["target_root_revision"]}` is bound by the reviewed non-MTP '
            f'root-equivalence certificate `{lineage["root_equivalence_sha256"]}` in qualification.json. '
            'All 1,435 non-MTP tensors are equivalent; 31 MTP tensors are excluded from scoring and proof. '
            'Config, tokenizer and tensor index are unchanged. No new target-root physical execution, '
            'target payload verification or engine parity is claimed. All raw scoring provenance remains at the source root.\n')


def package(source, out, config, tokenizer_path, license_path, identity=None, *, expected_source_pins=None,
            text_source_description=None, text_source_provenance=None, root_equivalence=None, checkpoint_license=None):
    if out.exists() or not config or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.' for c in config) or config in ('.', '..'):
        raise ValueError('output must be fresh and config must be a safe component')
    read = lambda name: json.loads(contained(source, name).read_text())
    meta, panel = read('golden/meta.json'), read('golden/windows.json')
    if panel.get("family") == "hy4_flash":
        validate_hy4_flash_root(meta, panel)
    if root_equivalence is not None and panel.get('family') != 'qwen4_moe':
        raise ValueError('root equivalence is exclusive to native Qwen4 F32 publication')
    root_lineage = root_certificate = None
    geometry_name = reference_geometry(meta, panel, require_native_qwen4=True)
    if geometry_name == NATIVE_QWEN4_GEOMETRY:
        validate_native_standard_panel(panel)
        if any(meta.get(k) != panel.get(k) for k in ('family', 'checkpoint', 'set_sha256')):
            raise ValueError('native F32 golden/set identity differs')
    validate_text_source(panel)
    qwen_hosted = qwen_hosted_panel(panel)
    wire_free = qwen_hosted and panel["generation_arm"]["generation_identity_schema"] == "cuteafd.qwen4_moe.hosted-own-text/4"
    text_description = None if qwen_hosted else text_source_note(panel, text_source_description)
    validation, seal, full_seal = read('reference-validation.json'), read('golden-seal.json'), read('full.sha256.json')
    rows = read('full/rows.json')
    set_id = panel['set_sha256']
    caveat = panel_caveat(panel)
    launch_note = sparse_launch_note(meta)
    if panel['family'] == 'step5' and not launch_note:
        raise ValueError('Step-5 reference must disclose its sparse launch configuration')
    if geometry_name == NATIVE_QWEN4_GEOMETRY and launch_note:
        raise ValueError('native F32 reference cannot claim an alternate sparse launch')
    if not (validation['passed'] is True and validation['engine_parity'] is False
            and validation['set_sha256'] == seal['set_sha256'] == full_seal['set_sha256'] == meta['set_sha256'] == rows['set_sha256'] == set_id
            and validation['golden_seal_sha256'] == digest(source / 'golden-seal.json')
            and validation['full_seal_sha256'] == seal['full_seal_sha256'] == digest(source / 'full.sha256.json')
            and validation['scored_tokens'] == meta['scored_tokens'] == 512 * len(panel['windows'])
            and np.isfinite(meta['nll']) and abs(validation['nll'] - meta['nll']) <= 1e-8
            and standard_layout(panel['windows'])
            and meta['mtp'] is False and meta['use_cache'] is False and meta['attention'] == 'eager'):
        raise ValueError('unsealed or mismatched oracle evidence')
    inventory = {e['path']: e for e in seal['files']}
    runtime = sealed_runtime(source, inventory)
    if panel['family'] == 'qwen4_moe':
        from families.qwen4_moe import sources as qsrc
        if identity is not None or text_source_provenance is not None or text_source_description is not None:
            raise ValueError('Qwen4 MoE cannot substitute text or set identity')
        # Native is the only supported Qwen4 Standard-v2 package geometry.
        # A direct packager invocation must independently reopen the sealed raw
        # proof and recheck actual F32 -> F16/compact conversion. The validator
        # returns the verified source pins from that same pass (no duplicate
        # reading of the raw qualification in this invocation).
        import importlib.util
        spec = importlib.util.spec_from_file_location('qwen4_moe_reference_validator',
                                                     Path(__file__).with_name('validate-fidelity-dataset.py'))
        validator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(validator)
        observed, expected = validator.validated_reference_and_source(source)
        if observed != validation:
            raise ValueError('native F32 reference validation differs from reopened evidence')
        if expected_source_pins is not None and expected_source_pins != expected:
            raise ValueError('Qwen4 MoE source provider differs')
        expected_source_pins = expected
        if qwen_hosted:
            text_description = qwen_hosted_text_note(expected)
        if digest(license_path) != qsrc.METADATA['LICENSE']:
            raise ValueError('Qwen4 MoE original LICENSE differs')
    for name in ('golden/meta.json', 'golden/windows.json', 'full/rows.json'):
        if digest(source / name) != inventory[name]['sha256']:
            raise ValueError('sealed metadata differs')
    official_full = geometry_name == 'official-full'
    native_f32 = geometry_name == NATIVE_QWEN4_GEOMETRY
    if native_f32:
        qualified_vocab, geometry_evidence = validated_text_geometry(meta, panel, require_native_qwen4=True)
        proof = geometry_evidence[NATIVE_QWEN4_PROOF]
        if (qualified_vocab != rows['vocab'] or validation.get('geometry') != NATIVE_QWEN4_GEOMETRY
                or validation.get('native_f32_qualification_sha256') != hashlib.sha256(canonical(proof)).hexdigest()):
            raise ValueError('native F32 validation vocabulary or proof binding differs')
        if canonical(meta["source_pin"]) != canonical(expected_source_pins):
            raise ValueError("native F32 package source differs from independently verified typed pins")
        # The original raw validator has run above, on c06, without any
        # lineage override. Bind certificate only after its actual source
        # pins/proof were independently reopened, before writing output.
        root_lineage, root_certificate = validate_qwen_root_equivalence(
            root_equivalence, meta, panel, expected_source_pins,
            approved_sha256=QWEN_ROOT_EQUIVALENCE_SHA256)
        cross = proof['cross_length_agreement']
        qualification_scope = "reference logits, storage, exact same-length replay and bounded cross-length agreement"
        geometry_note = ("Each Qwen4 window was scored independently at its true length in native F32. "
                         "The production S512 replay matched the sealed reference hidden-state and scored-logit hashes exactly. "
                         "On the designated S576/S640 pair, all 512 common positions agreed on argmax; "
                         f"mean forward KL was {cross['kl']:.17g} and relative logit L2 was {cross['relative_logit_l2']:.17g}. "
                         "The limits are 1e−6 and 1e−4, respectively. This is reference-only qualification.\n")
    elif official_full:
        # This explicit family contract is distinct from the tiled reference proof.
        from families.lfm3.model import CHECKPOINT, REVISION, SOURCE_HASHES
        if (panel['family'] != 'lfm3' or meta['checkpoint'] != CHECKPOINT
                or meta['snapshot_identity']['checkpoint'] != CHECKPOINT
                or meta['snapshot_identity']['snapshot_revision'] != REVISION
                or meta['snapshot_identity']['config_sha256'] != SOURCE_HASHES['config.json']
                or meta['snapshot_identity']['tokenizer_sha256'] != SOURCE_HASHES['tokenizer.json']
                or meta['official_full']['layers'] != 24 or meta['dtype'] != 'bf16'
                or meta['transformers'] != '5.25.0'
                or validated_text_geometry(meta, panel)[0] != rows['vocab'] or rows['vocab'] != 128000):
            raise ValueError('invalid LFM3 official-full reference identity')
        validate_source_pins(meta['source_pin'], SOURCE_HASHES)
        geometry_evidence = {"official_full": meta["official_full"]}
        qualification_scope = "official full-sequence reference logits and storage"
        geometry_note = ("All 64 official full-sequence forward windows completed every layer and full-length head. "
                         "No fixed-tile prefix invariance or engine parity is claimed.\n")
    elif geometry_name == 'independent-windows':
        _, geometry_evidence = validated_text_geometry(meta, panel)
        qualification_scope = "reference logits, storage and independent native-window arithmetic"
        geometry_note = ("Each window was scored independently with the checkpoint's native router, expert matrices "
                         "and full-length vocabulary head. Long windows use qualified GQA head groups. "
                         "Cross-window prefix equivalence is unqualified.\n")
        validate_source_pins(meta['source_pin'], expected_source_pins)
    elif geometry_name == 'tiled':
        proof = meta['prefix_qualification']
        if (proof.get('passed') is not True or proof.get('finite') is not True or proof.get('rows') != 512
                or proof.get('different_rows') != [] or proof.get('argmax_disagreements') != 0
                or proof.get('lengths') != [576, 640] or proof.get('score_from') != 64
                or proof.get('fixed_rows') != 128 or proof.get('set_sha256') != set_id
                or proof.get('snapshot_identity') != meta['snapshot_identity']):
            raise ValueError('invalid reference prefix qualification')
        geometry_evidence = {"prefix_qualification": proof}
        qualification_scope = "reference logits, storage and prefix invariance"
        geometry_note = "The 576/640-token prefix probes have 512 byte-identical common F32 rows and zero argmax disagreements.\n"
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
        if window.get('media') or len(window['tokens']) - window['score_from'] != 512:
            raise ValueError('only the sealed text panel is supported')
        text = (tokenizer.decode(window['tokens']) if tokenizer_pin.get('tokenizer_kind') else
                tokenizer.decode(window['tokens'], skip_special_tokens=False))
        validate_public_text(text, scored_text=True)
    precision, arithmetic, runtime_source = root_description(meta, panel)
    public = public_panel(panel)
    destination = out / config
    destination.mkdir(parents=True)
    (destination / 'windows.json').write_bytes(canonical(public) + b'\n')
    licences, checkpoint_terms = copy_licences(destination, license_path, checkpoint_license)
    entries = {e['id']: e for e in rows['windows']}
    sealed_rows = {e['path']: e for e in full_seal['files']}
    if set(entries) != {w['id'] for w in panel['windows']} or len(entries) != len(panel['windows']):
        raise ValueError('oracle coverage differs')
    files = []
    for window in panel['windows']:
        wid = window['id']
        if not wid or any(c not in 'abcdefghijklmnopqrstuvwxyz0123456789_-' for c in wid):
            raise ValueError('unsafe window id')
        entry = entries[wid]
        path = contained(source / 'full', entry['path'])
        if (entry['positions'] != list(range(window['score_from'], len(window['tokens'])))
                or entry['shape'] != [512, rows['vocab']] or path.stat().st_size != 512 * rows['vocab'] * 2
                or digest(path) != entry['sha256'] or entry['sha256'] != sealed_rows[entry['path']]['sha256']):
            raise ValueError('full oracle checksum or geometry differs')
        full = np.memmap(path, dtype='<f2', mode='r', shape=(512, rows['vocab']))
        tensors = compact_tensors(full, window)
        target = destination / f'{wid}.safetensors'
        save_file(tensors, str(target))
        files.append(dict(window=wid, path=target.name, bytes=target.stat().st_size,
                          sha256=digest(target), shape=[512, 1024], source_full_sha256=entry['sha256']))
        print(f'packaged {config}/{wid}', flush=True)
    provenance = reference_provenance(meta, panel)
    provenance['runtime'] = runtime
    equivalence = identity_note(identity, set_id) if identity else None
    if equivalence:
        provenance['equivalent_set'] = equivalence
    generated_rows = standard_generated_rows(panel)
    require_new_set_generated_rows(generated_rows)
    role_metrics = reference_role_metrics(validation)
    expect = copy.deepcopy(POLICY_EXPECT)
    expect_provenance = 'declared policy floors; independent of engine measurements'
    if official_full:
        expect.update(top1_min=.93, kl_max=.05)
    if panel['family'] == 'inkling2_mini':
        # This pinned root mixes 20 NVFP4 and 4 MXFP8 equally sized expert banks.
        # Both payload (4.667) and payload plus block scales (5.125) are mid-tier.
        expect.update(top1_min=.93, kl_max=.05)
        expect_provenance = '3 to <6 routed expert bpw tier; pooled generated rows, independent of engine measurements'
    provider_provenance = load_text_source_provenance(text_source_provenance) if text_source_provenance else None
    qualification = dict(schema='cuteafd.fidelity.qualification/1', kind='reference', qualifies=True,
                         **role_metrics, standard_generated_rows=generated_rows,
                         engine_parity=False, qualification_scope=qualification_scope,
                         set_sha256=set_id, nll=meta['nll'], scored_tokens=meta['scored_tokens'],
                         **geometry_evidence, reference_validation=validation,
                         reference_provenance=provenance, panel_caveat=caveat)
    if provider_provenance is not None:
        qualification['text_source_provenance'] = provider_provenance
    if root_lineage is not None:
        qualification.update(root_lineage, root_equivalence=root_certificate)
    validate_public_metadata(qualification)
    reject_local_endpoints(qualification)
    (destination / 'qualification.json').write_bytes(canonical(qualification) + b'\n')
    snapshot = meta['snapshot_identity']
    manifest = dict(schema='cuteafd.fidelity.dataset/1', kind='reference-top1024-plus-tail', config=config,
                    family=panel['family'], checkpoint=panel['checkpoint'], root_checkpoint=dict(id=snapshot['checkpoint'], revision=snapshot['snapshot_revision']),
                    set_sha256=set_id, vocab=rows['vocab'], top_k=1024,
                    expect=expect, expect_provenance=expect_provenance,
                    windows_sha256=digest(destination / 'windows.json'), qualification_sha256=digest(destination / 'qualification.json'),
                    files=files, licence_files=licences,
                    packaging_source_commit=subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip(),
                    packaging_source_sha256=digest(Path(__file__)),
                    publication_status='REFERENCE',
                    text_checkpoint=panel['generation_arm']['checkpoint'], panel_caveat=caveat)
    if root_lineage is not None:
        manifest.update(root_lineage)
        manifest['root_checkpoint']['revision'] = root_lineage['target_root_revision']
    if official_full or native_f32:
        manifest['reference_execution'] = dict(geometry=geometry_name, tiling=False, head='full-length')
    if launch_note:
        manifest['reference_execution'] = dict(sparse_attention_launch=meta['sparse_attention_launch'])
    if wire_free:
        from families.qwen4_moe.hosted_text import WIRE_FREE_RECIPE
        manifest["recipe_deviation"] = {"id":WIRE_FREE_RECIPE,
            "deviation_manifest_sha256":expected["hosted_deviation_manifest_sha256"],
            "recipe_identity_sha256":expected["hosted_recipe_identity_sha256"],
            "cross_family_incomparable_blocks":["A","D"]}
    manifest['reference_sha256'] = hashlib.sha256(canonical(manifest)).hexdigest()
    validate_public_metadata(manifest)
    reject_local_endpoints(manifest)
    (destination / 'manifest.json').write_bytes(canonical(manifest) + b'\n')
    panel_description = ('Hosted own-model visible text: fixed prompts, local checkpoint-native reconstruction, '
                         'provider receipts, and real fixture tool execution; synthetic template/control and '
                         'normalized tool syntax are context rows.\n' if qwen_hosted else
                         'Own-model text: fixed prompts, checkpoint chat template, and real fixture tool execution.\n'
                         if own_text(panel) else
                         'Provisional foreign-text panel: chat windows use the target chat template; all 64 windows were retokenized with character-span roles.\n'
                         if panel.get('retokenized_text_source') else
                         'All 64 windows, tokens, roles and score geometry are unchanged from the pinned shared panel.\n')
    if wire_free:
        panel_description = (
            '### Recipe deviation: hosted-wire-tool-free-ad/1 (A/D not cross-family comparable)\n\n'
            'Hosted own-model text: all 53 fixed single-turn requests were captured once, and validated offline. '
            'A uses a new public fixture task set and explicit tree/source excerpts without actual tools, edits or execution. '
            'D03–05 use in-prompt fixture schemas and visible JSON selection (name/arguments); no wire tools or native tool envelopes. '
            'D00–02 keep the existing JSON prompts without provider response-format injection. '
            'B/E retain the original task families with deterministic whole-public-file admission and E opening geometry reservation. '
            'No tool execution occurred. Reasoning plus content are scored on the same native teacher-forced IDs; '
            'all template controls and padding are context. A/D coverage differs from other families, so their block scores are not comparable.\n\n'
            '| Window | Provider reasoning tokens | Visible reasoning | Visible content | Generated | Context | JSON status |\n'
            '|---|---:|---:|---:|---:|---:|---|\n')
        for w in panel["windows"]:
            if w["id"]=="legacy" or w["block"]=="C":continue
            p = w["provenance"]
            split = p["hosted_visible_split"]
            status = p.get("hosted_json_validity", {})
            json_label = status.get("status","n/a") + (" (fenced)" if status.get("markdown_fenced") else "")
            panel_description += (f'| {w["id"]} | {split["provider_reasoning_tokens"]} | {split["visible_reasoning_tokens"]} | '
                                  f'{split["visible_content_tokens"]} | {split["generated_tokens"]} | {split["context_tokens"]} | {json_label} |\n')
        panel_description += '\n'
    provider_limitation = provider_provenance.get('provider_limitation') if provider_provenance else None
    provider_json_block = (
        '\nCaptured text-source endpoint metadata:\n\n```json\n'
        + json.dumps(provider_provenance, indent=2, sort_keys=True)
        + '\n```\n\n'
        if provider_provenance else ''
    )
    card = (f'# {config}\n\nNumerical fidelity reference dataset, not a training corpus or a general quality ranking.\n\n'
            f'Official {precision}: `{snapshot["checkpoint"]}` at `{snapshot["snapshot_revision"]}`.\n'
            f'{qwen_root_equivalence_note(root_lineage)}'
            f'{text_description}'
            f'{panel_description}'
            f'{bench_quick_note()}'
            '## Qualification\n\n'
            f'{meta["scored_tokens"]:,} scored positions; reference NLL {meta["nll"]:.15f} nat/token.\n'
            f'{reference_role_note(role_metrics, provider_limitation=provider_limitation)}'
            f'{standard_generated_note(generated_rows)}'
            f'{geometry_note}'
            f'{arithmetic_note(meta, arithmetic)}\n'
            f'{official_forward_note(meta)}'
            f'{launch_note}'
            f'{implementation_note(runtime_source)}'
            'No engine run is required to finish or publish this dataset.\n'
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
            f'Reference data is MIT licensed; {checkpoint_terms}.\n')
    validate_public_text(card, scored_text=True)
    (destination / 'README.md').write_text(card)
    # This is an index entry, not a replacement for the shared live configs.json.
    index = dict(name=config, path=f'{config}/manifest.json', sha256=digest(destination / 'manifest.json'))
    (out / 'config-entry.json').write_bytes(canonical(index) + b'\n')
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'out', 'tokenizer', 'license'):
        parser.add_argument('--' + name, required=True, type=Path)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint-license', type=Path, help="the checkpoint's own license, shipped unchanged and named in the card")
    parser.add_argument('--identity-proof', type=Path, help='audited token-identity proof to a later manifest')
    parser.add_argument('--root-equivalence', type=Path,
                        help='exact reviewed Qwen4 non-MTP root-equivalence certificate (no digest override)')
    parser.add_argument('--text-source-description', help='public text provenance; required for API text: model, provider, effort, hosted precision and independent reference logits')
    parser.add_argument('--text-source-provenance', type=Path, help='optional JSON file recording captured text-source endpoint/provider metadata and any provider limitation')
    args = parser.parse_args()
    print(json.dumps(package(args.source, args.out, args.config, args.tokenizer, args.license,
                             args.identity_proof, text_source_description=args.text_source_description,
                             text_source_provenance=args.text_source_provenance,
                             root_equivalence=args.root_equivalence, checkpoint_license=args.checkpoint_license), indent=2))
    print('Staged only; no upload or engine qualification performed.')


if __name__ == '__main__':
    main()
