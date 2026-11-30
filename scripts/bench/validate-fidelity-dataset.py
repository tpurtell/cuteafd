#!/usr/bin/env python3
"""Validate and seal original-quality fidelity logits, without an engine run."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        while data := stream.read(1 << 20):
            h.update(data)
    return h.hexdigest()


def lse(values):
    peak = np.max(values)
    return peak + np.log(np.exp(values - peak).sum(dtype=np.float64))


def validate_reference_only(root, *, seal=False):
    """Validate an oracle dataset without implying engine parity or calibration."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'python/reference'))
    from fidelity_windows import (
        LONGCTX_PROFILE,
        LONGCTX_PROOF_SHIFT,
        LONGCTX_SCORED_ROWS,
        canonical,
        is_constructed_fixture_flag,
        load_json_strict,
        load_set,
        prefix_comparison,
        validate_longctx_prefix_probe,
        validate_qualification,
        validate_reference,
        validate_snapshot_binding,
        validate_text_source,
    )
    root = root.resolve()
    golden = root / 'golden'

    def no_symlink_under(base, path):
        rel = path.relative_to(base)
        cur = base
        for part in rel.parts:
            cur = cur / part
            if cur.is_symlink():
                raise ValueError(f'symlinked dataset path refused: {cur.relative_to(base)}')
        resolved = path.resolve()
        if not resolved.is_relative_to(base.resolve()):
            raise ValueError(f'dataset path escapes root: {path}')
        return resolved

    manifest = load_set(golden / 'windows.json')
    is_longctx = manifest.get('profile') == LONGCTX_PROFILE
    parse_json = (lambda raw, label: load_json_strict(raw, label)) if is_longctx else (lambda raw, _label: json.loads(raw))
    validate_text_source(manifest)
    meta = parse_json((golden / 'meta.json').read_bytes(), 'golden/meta.json')
    if is_constructed_fixture_flag(meta, 'golden meta'):
        raise ValueError('non_quality_constructed_fixture is refused by real reference validator/sealer')
    for key in ('family', 'checkpoint', 'set_sha256'):
        if meta.get(key) != manifest[key]:
            raise ValueError(f'golden/set {key} mismatch')
    identity = meta['snapshot_identity']
    if is_longctx:
        validate_snapshot_binding(manifest, identity)
    else:
        snapshot = manifest.get('reference_snapshot', {
            key: manifest['generation_arm'][key] for key in
            ('checkpoint', 'snapshot_revision', 'config_sha256', 'tokenizer_sha256')
            if key in manifest['generation_arm']})
        if any(identity.get(key) != value for key, value in snapshot.items()):
            raise ValueError('golden snapshot identity mismatch')
    proof = meta.get('prefix_qualification')
    band2_ext_logits = None
    required_probe_relpaths = set()
    proof_vocab = None
    if is_longctx:
        # Finding #1: enforce full tiled-only reference admission (rejects official-full & official_full key).
        proof_vocab = validate_reference(meta, manifest)
        source_pin = meta['source_pin']
        probes = sorted(golden.glob('prefix-gate-*/meta.json'))
        if len(probes) != 2:
            raise ValueError('longctx-v1 reference requires two raw band prefix/2 probes (16-24K and 24-32K)')
        seen_bands = set()
        for probe_meta_path in probes:
            # Finding #12: reject symlinked probe directories or files before reading.
            probe_root = probe_meta_path.parent
            no_symlink_under(golden, probe_root)
            no_symlink_under(golden, probe_meta_path)
            probe_win_path = probe_root / 'windows.json'
            no_symlink_under(golden, probe_win_path)
            required_probe_relpaths.add(str(probe_meta_path.relative_to(root)))
            required_probe_relpaths.add(str(probe_win_path.relative_to(root)))
            probe_meta = parse_json(probe_meta_path.read_bytes(), str(probe_meta_path.relative_to(root)))
            probe_set = parse_json(probe_win_path.read_bytes(), str(probe_win_path.relative_to(root)))
            validate_longctx_prefix_probe(probe_set, manifest)
            band = probe_set['length_band']
            if band in seen_bands:
                raise ValueError(f'duplicate raw prefix/2 probe for band {band}')
            seen_bands.add(band)
            band_proof = proof['bands'][band]
            source = next((w for w in manifest['windows'] if w['id'] == band_proof['source_window']), None)
            # Finding #2: require raw probe source_pin & tiled execution policy to match golden.
            if (source is None or probe_set['source_window'] != band_proof['source_window']
                    or probe_meta.get('set_sha256') != probe_set['set_sha256']
                    or probe_meta.get('family') != manifest['family']
                    or probe_meta.get('checkpoint') != manifest['checkpoint']
                    or probe_meta.get('snapshot_identity') != identity
                    or probe_meta.get('source_pin') != source_pin
                    or probe_meta.get('mtp') is not False
                    or probe_meta.get('use_cache') is not False
                    or probe_meta.get('attention') != 'eager'
                    or probe_meta.get('geometry', 'tiled') != 'tiled'
                    or 'official_full' in probe_meta):
                raise ValueError(f'prefix/2 {band} probe provenance, source_pin, or tiled execution policy mismatch')
            if len(probe_set['windows']) != 2 or len(probe_meta['windows']) != 2:
                raise ValueError(f'prefix/2 {band} probe coverage mismatch')
            arrays = []
            for i, (window, entry) in enumerate(zip(probe_set['windows'], probe_meta['windows'])):
                size = band_proof['lengths'][i]
                proof_start = band_proof['proof_score_from']
                if (window['tokens'] != source['tokens'][:size]
                        or entry['positions'] != list(range(proof_start, size))
                        or entry.get('vocab') != proof_vocab):
                    raise ValueError(f'prefix/2 {band} probe pinning or vocab mismatch')
                rel_entry = Path(entry['path'])
                if rel_entry.is_absolute() or not rel_entry.parts or any(p in ('.', '..') for p in rel_entry.parts):
                    raise ValueError(f'prefix/2 {band} probe path unsafe')
                folder_raw = probe_root / rel_entry
                no_symlink_under(probe_root, folder_raw)
                no_symlink_under(golden, folder_raw)
                tok_file = folder_raw / 'tokens.bin'
                no_symlink_under(golden, tok_file)
                if np.fromfile(tok_file, dtype='<i4').tolist() != window['tokens']:
                    raise ValueError(f'prefix/2 {band} probe tokens mismatch')
                path = folder_raw / 'logits.bin'
                no_symlink_under(golden, path)
                required_probe_relpaths.add(str(tok_file.relative_to(root)))
                required_probe_relpaths.add(str(path.relative_to(root)))
                if (digest(path) != band_proof['logits_sha256'][i]
                        or path.stat().st_size != (size - proof_start) * proof_vocab * 4):
                    raise ValueError(f'prefix/2 {band} probe hash/extent mismatch')
                arrays.append(np.memmap(path, dtype='<f4', mode='r', shape=(size - proof_start, proof_vocab)))
            observed = prefix_comparison(*arrays)
            if not observed['passed'] or any(observed[k] != band_proof[k] for k in observed):
                raise ValueError(f'raw prefix/2 {band} qualification failed')
            if band == '24-32K':
                band2_ext_logits = arrays[1]
        if seen_bands != {'16-24K', '24-32K'} or band2_ext_logits is None:
            raise ValueError('longctx-v1 raw prefix/2 probes must cover both 16-24K and 24-32K')
    else:
        validate_qualification(proof, manifest, identity)
        probes = list(golden.glob('prefix-gate-*/meta.json'))
        if len(probes) != 1:
            raise ValueError('reference requires one raw prefix probe')
        probe_root = probes[0].parent
        probe_meta = json.loads(probes[0].read_text())
        probe_set = load_set(probe_root / 'windows.json')
        source = next((w for w in manifest['windows'] if w['id'] == proof.get('source_window')), None)
        if (probe_meta.get('set_sha256') != probe_set['set_sha256']
                or probe_meta.get('family') != manifest['family'] or probe_meta.get('checkpoint') != manifest['checkpoint']):
            raise ValueError('prefix probe metadata mismatch')
        if source is None or probe_meta.get('snapshot_identity') != identity:
            raise ValueError('prefix source/identity mismatch')
        arrays = []
        if len(probe_set['windows']) != 2 or len(probe_meta['windows']) != 2:
            raise ValueError('prefix probe coverage mismatch')
        for i, (window, entry) in enumerate(zip(probe_set['windows'], probe_meta['windows'])):
            size = proof['lengths'][i]
            if window['tokens'] != source['tokens'][:size] or entry['positions'] != list(range(proof['score_from'], size)):
                raise ValueError('prefix probe pinning mismatch')
            folder = (probe_root / entry['path']).resolve()
            if not folder.is_relative_to(probe_root.resolve()):
                raise ValueError('prefix probe path escapes root')
            if np.fromfile(folder / 'tokens.bin', dtype='<i4').tolist() != window['tokens']:
                raise ValueError('prefix probe tokens mismatch')
            path = folder / 'logits.bin'
            if digest(path) != proof['logits_sha256'][i] or path.stat().st_size != (size - proof['score_from']) * proof['vocab'] * 4:
                raise ValueError('prefix probe hash/extent mismatch')
            arrays.append(np.memmap(path, dtype='<f4', mode='r', shape=(size - proof['score_from'], proof['vocab'])))
        observed = prefix_comparison(*arrays)
        if not observed['passed'] or any(observed[k] != proof[k] for k in observed):
            raise ValueError('raw prefix qualification failed')
    if meta.get('mtp') is not False or meta.get('use_cache') is not False or meta.get('attention') != 'eager':
        raise ValueError('reference execution policy differs')
    entries = {w['id']: w for w in meta['windows']}
    expected = {w['id'] for w in manifest['windows']}
    if len(entries) != len(meta['windows']) or set(entries) != expected:
        raise ValueError('golden window coverage mismatch')
    rows = parse_json((root / 'full/rows.json').read_bytes(), 'full/rows.json')
    compact = parse_json((root / 'reference.json').read_bytes(), 'reference.json')
    if (rows.get('schema') != 'cuteafd.fidelity.rows/1' or rows.get('dtype') != '<f2'
            or rows.get('kind') != 'log_softmax' or compact.get('schema') != 'cuteafd.fidelity.reference/2'):
        raise ValueError('converted reference format mismatch')
    for document in (rows, compact):
        if any(document.get(k) != manifest[k] for k in ('family', 'checkpoint', 'set_sha256')):
            raise ValueError('converted reference identity mismatch')
    if (compact.get('quick_windows') != manifest['quick_windows']
            or compact.get('source', {}).get('snapshot_identity') != identity
            or compact.get('source', {}).get('prefix_qualification') != proof):
        raise ValueError('compact reference provenance mismatch')
    if is_longctx and (rows.get('vocab') != proof_vocab or compact.get('vocab') != proof_vocab
                       or any(w.get('vocab') != proof_vocab for w in meta['windows'])):
        raise ValueError('longctx-v1 vocabulary mismatch across proof, golden entries, rows.json, and reference.json')
    row_entries = {w['id']: w for w in rows['windows']}
    compact_entries = {w['id']: w for w in compact['windows']}
    if (len(row_entries) != len(rows['windows']) or len(compact_entries) != len(compact['windows'])
            or set(row_entries) != expected or set(compact_entries) != expected):
        raise ValueError('converted reference coverage mismatch')
    def contained(base, name):
        path = (base / name).resolve()
        if not path.is_relative_to(base.resolve()):
            raise ValueError('dataset path escapes its root')
        return path
    total, count = 0.0, 0
    role_losses = {'ctx': 0.0, 'gen': 0.0}
    role_counts = {'ctx': 0, 'gen': 0}
    gen_matches = 0
    for window in manifest['windows']:
        entry, full, summary = entries[window['id']], row_entries[window['id']], compact_entries[window['id']]
        positions = list(range(window['score_from'], len(window['tokens'])))
        folder = contained(golden, entry['path'])
        vocab = entry['vocab']
        if entry['positions'] != positions or vocab != rows['vocab'] or vocab != compact['vocab']:
            raise ValueError('window geometry mismatch')
        if is_longctx and vocab != proof_vocab:
            raise ValueError('longctx-v1 canonical window vocab differs from prefix/2 proof vocab')
        if np.fromfile(folder / 'tokens.bin', dtype='<i4').tolist() != window['tokens']:
            raise ValueError('golden tokens differ from pinned windows')
        if json.loads((folder / 'meta.json').read_text()) != entry:
            raise ValueError('per-window meta mismatch')
        if full['shape'] != [len(positions), vocab] or full['positions'] != positions:
            raise ValueError('full row shape mismatch')
        full_path = contained(root / 'full', full['path'])
        if digest(full_path) != full['sha256'] or full_path.stat().st_size != len(positions) * vocab * 2:
            raise ValueError('full row file hash/extent mismatch')
        if (folder / 'logits.bin').stat().st_size != len(positions) * vocab * 4:
            raise ValueError('golden logits extent mismatch')
        logits = np.memmap(folder / 'logits.bin', dtype='<f4', mode='r', shape=(len(positions), vocab))
        if is_longctx and window['id'] == proof['longest_boundary']['source_window']:
            if digest(folder / 'logits.bin') != proof['longest_boundary']['logits_sha256']:
                raise ValueError('prefix/2 longest_boundary raw logits checksum mismatch')
            # Finding #7: compare canonical longest-boundary F32 rows bit-exact against the
            # independent 24-32K extended probe's tail 512 F32 rows covering the same positions.
            lb_cmp = prefix_comparison(logits, band2_ext_logits[LONGCTX_PROOF_SHIFT:])
            if (not lb_cmp['passed'] or not lb_cmp['finite']
                    or lb_cmp['rows'] != LONGCTX_SCORED_ROWS
                    or lb_cmp['different_rows'] != []
                    or lb_cmp['argmax_disagreements'] != 0):
                raise ValueError('prefix/2 longest_boundary F32 rows disagree with independent 24-32K extended probe')
        stored = np.memmap(full_path, dtype='<f2', mode='r', shape=logits.shape)
        if any(summary.get(k) != window[k] for k in ('tokens', 'roles', 'score_from', 'block', 'bucket')):
            raise ValueError('compact window pinning mismatch')
        if len(summary['positions']) != len(positions):
            raise ValueError('compact position coverage mismatch')
        loss = 0.0
        for i, (row, pos) in enumerate(zip(logits, positions)):
            values = row.astype(np.float64)
            if not np.isfinite(values).all():
                raise ValueError('non-finite golden logits')
            logp = values - lse(values)
            if not np.array_equal(logp.astype('<f2'), stored[i]):
                raise ValueError('full rows differ from golden log-softmax')
            record = summary['positions'][i]
            top = record['top']
            k = len(top)
            if not 1 <= k <= vocab or k != summary['top_k']:
                raise ValueError('invalid compact top-k')
            threshold = np.partition(values, vocab - k)[vocab - k]
            better = np.flatnonzero(values > threshold)
            order = np.concatenate((better, np.flatnonzero(values == threshold)[:k - len(better)]))
            order = order[np.lexsort((order, -values[order]))].tolist()
            if [item['id'] for item in top] != order or any(abs(item['lp'] - logp[item['id']]) > 0.000006 for item in top):
                raise ValueError('compact top probabilities mismatch')
            omitted = np.ones(vocab, dtype=bool)
            omitted[order] = False
            tail = math.log(max(float(np.exp(logp[omitted]).sum(dtype=np.float64)), 1e-30))
            if abs(record['tail_lp'] - tail) > 0.000006:
                raise ValueError('compact tail probability mismatch')
            target = window['tokens'][pos]
            if record['pos'] != pos or record['next'] != target or abs(record['next_lp'] - logp[target]) > 0.000006:
                raise ValueError('compact next-token probability mismatch')
            row_loss = -float(logp[target])
            loss += row_loss
            role = window['roles'][pos]
            role_losses[role] += row_loss
            role_counts[role] += 1
            if role == 'gen':
                gen_matches += int(np.argmax(values)) == target
        if (entry['scored_tokens'] != len(positions)
                or not math.isclose(entry['nll'], loss / len(positions), abs_tol=1e-8)):
            raise ValueError('window NLL/scored_tokens mismatch')
        total += loss
        count += len(positions)
    if count != meta['scored_tokens'] or not math.isclose(meta['nll'], total / count, abs_tol=1e-8):
        raise ValueError('aggregate NLL mismatch')
    excluded = {'full.sha256.json', 'golden-seal.json', 'reference-validation.json'}
    def inventory(base):
        paths = [p for p in sorted(base.rglob('*')) if p.is_file() and p.name not in excluded]
        if any(not p.resolve().is_relative_to(base.resolve()) for p in paths):
            raise ValueError('sealed file escapes dataset root')
        return [{'path': str(p.relative_to(base)), 'bytes': p.stat().st_size, 'sha256': digest(p)} for p in paths]
    if seal:
        for name in ('full.sha256.json', 'golden-seal.json'):
            if (root / name).exists():
                raise ValueError('refusing to overwrite an immutable seal')
    # Compute full dataset inventory ONCE and reuse it across longctx probe-coverage check,
    # seal creation, and seal verification (also deriving full/ inventory without re-hashing).
    root_inventory = inventory(root)
    if is_longctx:
        inv_paths = {entry['path'] for entry in root_inventory}
        if not required_probe_relpaths <= inv_paths:
            raise ValueError('longctx-v1 raw prefix/2 probe files missing from dataset inventory')
    full_dir = root / 'full'
    full_dir_resolved = full_dir.resolve()
    full_inventory = []
    for entry in root_inventory:
        if entry['path'].startswith('full/'):
            rel_full = entry['path'][len('full/'):]
            if not (full_dir / rel_full).resolve().is_relative_to(full_dir_resolved):
                raise ValueError('sealed file escapes dataset root')
            full_inventory.append({'path': rel_full, 'bytes': entry['bytes'], 'sha256': entry['sha256']})
    if seal:
        (root / 'full.sha256.json').write_bytes(canonical({'schema': 'cuteafd.fidelity.full-seal/1',
            'set_sha256': manifest['set_sha256'], 'files': full_inventory}) + b'\n')
        full_seal_sha = digest(root / 'full.sha256.json')
        (root / 'golden-seal.json').write_bytes(canonical({'schema': 'cuteafd.fidelity.golden-seal/1',
            'set_sha256': manifest['set_sha256'], 'snapshot_identity': identity,
            'full_seal_sha256': full_seal_sha, 'files': root_inventory}) + b'\n')
    else:
        full_seal_sha = digest(root / 'full.sha256.json')
    full_seal = json.loads((root / 'full.sha256.json').read_text())
    golden_seal = json.loads((root / 'golden-seal.json').read_text())
    if (full_seal['set_sha256'] != manifest['set_sha256'] or full_seal['files'] != full_inventory
            or golden_seal['set_sha256'] != manifest['set_sha256'] or golden_seal['snapshot_identity'] != identity
            or golden_seal['full_seal_sha256'] != full_seal_sha
            or golden_seal['files'] != root_inventory):
        raise ValueError('dataset seal mismatch')
    golden_seal_sha = digest(root / 'golden-seal.json')
    if is_longctx:
        if role_counts['ctx'] != 0 or role_counts['gen'] != count:
            raise ValueError('longctx-v1 reference requires 100% generated rows and 0 context rows')
        return dict(schema='cuteafd.fidelity.reference-validation/2', profile=LONGCTX_PROFILE,
                    passed=True, engine_parity=False,
                    prefix2_raw_verified=True,
                    prefix2_proof_sha256=hashlib.sha256(canonical(proof)).hexdigest(),
                    windows=len(entries), scored_tokens=count, nll=total / count,
                    nll_gen=role_losses['gen'] / role_counts['gen'],
                    nll_ctx=None,
                    gen_top1=gen_matches / role_counts['gen'],
                    scored_tokens_gen=role_counts['gen'], scored_tokens_ctx=0,
                    set_sha256=manifest['set_sha256'], golden_seal_sha256=golden_seal_sha,
                    full_seal_sha256=full_seal_sha)
    return dict(schema='cuteafd.fidelity.reference-validation/1', passed=True, engine_parity=False,
                windows=len(entries), scored_tokens=count, nll=total / count,
                nll_gen=role_losses['gen'] / role_counts['gen'] if role_counts['gen'] else None,
                nll_ctx=role_losses['ctx'] / role_counts['ctx'] if role_counts['ctx'] else None,
                gen_top1=gen_matches / role_counts['gen'] if role_counts['gen'] else None,
                scored_tokens_gen=role_counts['gen'], scored_tokens_ctx=role_counts['ctx'],
                set_sha256=manifest['set_sha256'], golden_seal_sha256=golden_seal_sha,
                full_seal_sha256=full_seal_sha)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='root with golden/, full/, reference.json')
    parser.add_argument('--seal', action='store_true', help='create immutable seals after checking the reference')
    args = parser.parse_args()
    result = validate_reference_only(args.source, seal=args.seal)
    (args.source / 'reference-validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
