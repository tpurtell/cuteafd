"""Restore a complete MaxQ Ergo run, audit every fit and seal the three-view MC package."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
from datetime import datetime, timezone
from itertools import chain

from hy4_flash.export import verify_original_discovery
from inkling2.handoff import native
from inkling2.publish import LFS_ATTRIBUTES, publication_inventory, regular
from kimi_k3.uniform_k2.storage import atomic_json, canonical, sha256_file
from panel_corpus import V3_PANEL
from . import recipe, transfer
from .export import DirectMCWriter, Source, projections
from .handoff import check_adoption
from .publish import TARGET

BARS = {4: .01, 6: .001, 8: .0001}
ADOPTION_ROOT = Path('/srv/sparknest/import-sources/ergo-mc-192')
BLOCKS = [f'layer-{i:03}' for i in range(recipe.LAYERS)] + ['outer']


def load(path):
    return json.loads(regular(path).read_bytes())


def validate_completion(root, identity):
    key = transfer.digest(identity)
    encoded = load(root / 'encoding-complete.json')
    frontier = load(root / 'frontier.json')
    if (encoded.get('status') != 'passed' or encoded.get('identity_sha256') != key
            or encoded.get('source_revision') != recipe.SOURCE_REVISION
            or encoded.get('layers') != recipe.LAYERS or encoded.get('encode_operations') != 32770
            or frontier.get('identity_sha256') != key or frontier.get('phase') != 'encoded'
            or frontier.get('next_layer') != recipe.LAYERS or frontier['stage'] is not None
            or frontier.get('retire') != [] or any((root / 'stages').iterdir())):
        raise ValueError('encoded frontier, completed operations or retired activation banks differ')
    return encoded


def check_metric(row):
    bits = row['bits']
    nmse, bpw = row['heldout_nmse'], row['effective_bits_per_weight']
    if (type(bits) is not int or bits not in BARS or row.get('heldout_passed') is not True
            or row.get('heldout_bar') != BARS[bits] or not 0 <= nmse <= BARS[bits]
            or not math.isfinite(bpw) or bpw < bits or row['heldout_rows'] < 1 or row['hessian_rows'] < 1):
        raise ValueError('failed or missing held-out fit evidence for ' + row['module'])
    routed_down = bits == 4 and row['module'].endswith('.down_proj')
    shared_down = row['module'].endswith('.shared_down_proj')
    if routed_down or shared_down:
        raw = row.get('heldout_raw_nmse')
        if (not isinstance(raw, (int, float)) or not math.isfinite(raw) or raw < 0
                or (routed_down and (row.get('heldout_objective') != recipe.DOWN_GATE
                                     or row.get('hessian_row_weight') != recipe.DOWN_SENSITIVITY
                                     or row.get('hessian_route_gamma') is not True))
                or (shared_down and (row.get('heldout_objective') != 'native-shared-post-rmsnorm'
                                     or row.get('hessian_objective') != 'unit-route-inverse-native-rms'))):
            raise ValueError('missing native down normalization evidence for ' + row['module'])
    if bits == 4:
        counts = [row[k] for k in ('natural_rows', 'augmented_rows', 'identity_rows')]
        ranks = row['augmented_rank_counts']
        if (any(type(n) is not int or n < 0 for n in counts + ranks) or len(ranks) != 8
                or sum(ranks) != counts[1] or sum(counts) != row['effective_rows']
                or sum(counts) != row['hessian_rows'] or sum(counts) != max(counts[0], 1024)
                or not re.fullmatch('[0-9a-f]{32}', row['selection_xxh3_128'])):
            raise ValueError('incomplete routed Hessian recovery evidence for ' + row['module'])


def metric_rows(root, source):
    rows = []
    for i, label in enumerate(BLOCKS):
        core, experts = projections(source.block(None if label == 'outer' else i))
        expected = {(name, bits) for name in core for bits in (8, 6)} | {(name, 4) for name in experts}
        block = load(root / 'metrics' / (label + '.json'))
        keys = {(row['module'], row['bits']) for row in block}
        if keys != expected or len(keys) != len(block):
            raise ValueError('incomplete or duplicate metric inventory at ' + label)
        for row in block:
            check_metric(row)
        rows.extend(block)
    if len(rows) != source.audit['encode_operations']:
        raise ValueError('audited module count differs from checkpoint')
    return rows


def combine_writers(root, writer, *, parent=None, rows=None):
    groups, names = {}, set()
    sources = [(root / 'writers' / label, label, False) for label in BLOCKS]
    if parent is not None:
        sources = [(parent / 'writers' / label, label, True) for label in BLOCKS[:5]] + sources[4:]
        by_module = {r['module']: r for r in rows if r['bits'] == 4}
    for directory, label, inherited in sources:
        state = load(directory / 'direct-write-state.json')
        identity = state['identity']
        if (any(state[k] != writer.state[k] for k in ('schema', 'source_snapshot', 'source_inventory', 'shard_target'))
                or (transfer.digest(identity) != transfer.PARENT_WRITER if inherited else identity != writer.identity)
                or (label not in state['groups'] and not (inherited and label == 'layer-004'))
                or any(directory.glob('*.safetensors'))):
            raise ValueError('rolling writer identity, source or sealed frontier differs for ' + label)
        for key, group in state['groups'].items():
            if (key in groups or (key != label and not key.startswith(label + '-experts-'))
                    or not group.get('complete') or (parent is not None and (key in transfer.PARENT_GROUPS) != inherited)):
                raise ValueError('foreign, duplicate or partial writer group in ' + label)
            if parent is None:
                manifest = dict(schema='cuteafd-ergo-sealed-group-v1', identity=identity, label=key, group=group)
            else:
                manifest = load(directory / '.transfer-manifests' / (key + '.json'))
            transfer.validate_manifest(manifest)
            if manifest['group'] != group or manifest['label'] != key or manifest['identity'] != identity:
                raise ValueError('rolling writer differs from its acknowledged original manifest')
            if parent is not None and not inherited and '-experts-' in key:
                data = group['expert_recipes']
                if transfer.expert_recipes(key, [by_module[m['module']] for m in data]) != data:
                    raise ValueError('final numerical measurements differ from sealed recipe evidence')
            for shard in group['shards']:
                name = shard['filename']
                if name in names or load(directory / (name + '.receipt.json')) != shard['receipt']:
                    raise ValueError('duplicate shard or altered rolling producer receipt')
                names.add(name)
            groups[key] = group
    if parent is not None:
        expected = set(BLOCKS) | {f'layer-{layer:03}-experts-{i:03}-{i+8:03}'
                                  for layer in range(1, recipe.LAYERS) for i in range(0, recipe.EXPERTS, 8)}
        if groups.keys() != expected:
            raise ValueError('missing full layered group inventory')
    payload = sum(s['receipt']['payload_bytes'] for g in groups.values() for s in g['shards'])
    if payload != writer.header.audit['package_payload_bytes']:
        raise ValueError('sealed payload differs from complete audited checkpoint geometry')
    writer.state['groups'] = groups


def assets(directory, rows, audit, identity, *, prefix_seals=None):
    if 'continuation' in identity:
        seals = transfer.prefix_seals(prefix_seals or {})
        # The CSV is a derived report. Keep the historical records untouched
        # and identify the exact sealed group for each inherited K4 fit.
        published = []
        for row in rows:
            if row['bits'] == 4 and 'recipe_version' not in row:
                layer, expert = map(int, re.fullmatch(
                    r'layers[.](\d+)[.]feed_forward[.]experts[.](\d+)[.](?:up_proj|down_proj)', row['module']).groups())
                start = expert // 8 * 8
                label = f'layer-{layer:03}-experts-{start:03}-{start+8:03}'
                row = dict(row, recipe_version=transfer.ORDINARY, original_group_sha256=seals[label])
            published.append(row)
        rows = published

    directory.mkdir(exist_ok=True)
    errors = directory / 'per-module-errors.csv'
    temporary = directory / 'per-module-errors.partial'
    fields = ['module', 'bits'] + sorted(set(chain.from_iterable(rows)) - {'module', 'bits'})
    with temporary.open('w', newline='') as f:
        csv_writer = csv.DictWriter(f, fieldnames=fields)
        csv_writer.writeheader()
        for row in rows:
            csv_writer.writerow({k: canonical(v) if isinstance(v, (dict, list, tuple)) else v for k, v in row.items()})
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(errors)
    attrs, card = directory / '.gitattributes', directory / 'README.md'
    attrs.write_bytes(LFS_ATTRIBUTES)
    dataset = identity['dataset']
    if dataset['repo_id'] != V3_PANEL.repo_id or dataset['revision'] != V3_PANEL.revision:
        raise ValueError('calibration panel differs from the pinned recipe')
    components = identity['components']
    order = ('agentic', 'exl3_standard', 'long_context')
    if set(components) != set(order) or tuple(identity['component_order']) != order:
        raise ValueError('incomplete v3 calibration component evidence')
    counts = ', '.join(f"{name} {components[name]['tokens']:,}" for name in order)
    size = audit['indexed_payload_bytes']
    addendum = ""
    if 'continuation' in identity:
        corrected = sum(r.get('recipe_version') == transfer.FALLBACK for r in rows)
        addendum = (f"\nThe versioned continuation preserved the original 2,072 passing measurements. "
                    f"After an ordinary K4 routed down projection failed its gate, {corrected} projections "
                    "used one additional fit with a diagonal calibration Hessian term for the native row "
                    "with the largest relative reconstruction error. Each accepted retry passed the "
                    "0.01 calibration and held-out NMSE limits. The CSV records each prospective expert's "
                    "recipe, its prior group seal and the measured source-row evidence.\n")
    card.write_text(f"""---
library_name: cuteafd
license: other
license_name: amazon-ergo-open-weight-license
license_link: LICENSE.md
base_model: {recipe.SOURCE_REPO}
datasets:
- {V3_PANEL.repo_id}
tags:
- exl3
- mixture-of-experts
---

# Amazon Ergo EXL3 K4 MC

## What multi-core means

Each view shares the same K4 routed experts and the source embeddings, routers, normalization and residual scales.

| View | Indexed payload | Core |
| --- | ---: | --- |
| original | {size['original']/2**30:.2f} GiB | Source core weights |
| k8-compact | {size['k8-compact']/2**30:.2f} GiB | K8 attention, dense and shared expert projections, and head |
| k6-compact | {size['k6-compact']/2**30:.2f} GiB | K6 projections and head |

## How it was made

The encoder used the BF16 checkpoint at revision `{recipe.SOURCE_REVISION}`. Calibration covered real source code, worked mathematics, function-call schemas, multilingual text, ExLlamaV3 standard raw text, and 16K/32K multi-turn agentic traces and long-document QA in windows of up to 2,048 tokens.

| Recipe | Value |
| --- | --- |
| Codebook | MUL1, 0x83DCD12D, whole projections, automatic output scales |
| Bits | K4 routed experts, K8 and K6 core from the same Hessian |
| Seed and regularization | 787 and sigma 0.025 |
| Hessian accumulation | FP32 products of bounded row groups summed in FP64 |
| Ordering | Causal layer order with K8 core and K4 expert replay |
| Calibration tokens, in order | {counts} |
| Low-row recovery | Natural top-8 routes, ranked candidates 9–16, then identity observations to reach 1,024 |
| Held-out NMSE limits | K4 0.01, K6 0.001, K8 0.0001 |

For routed down projections the calibration row weight is the native route coefficient divided by the RMS of the source down output, including the model epsilon. Shared down projections use the reciprocal RMS with a unit coefficient. This scalar sensitivity approximates the normalization during Hessian fitting. The held-out check applies the complete learned normalization to each source and reconstructed output, then weights routed errors by the native route coefficient. The CSV also reports raw down-projection NMSE.

{addendum}
The per-module CSV records the measured error and scale-inclusive bits per weight for all {len(rows):,} encodes.

## Running it

Use an Ergo-aware loader with EXL3 MUL1 support. The default safetensors index selects the original core. The compact core indexes are identified in `cuteafd-mc.json`.

## License

The checkpoint includes the upstream [Amazon Ergo Open-Weights License](LICENSE.md).
""")
    return {file.name: file for file in (errors, attrs, card)}


def adoption_location(path, root, host):
    if path != ADOPTION_ROOT or not path.parent.is_dir():
        raise ValueError('expected the Ergo task leaf under the existing SparkNest import-sources directory')
    if path == root or path in root.parents or root in path.parents:
        raise ValueError('producer receipts and the SparkNest adoption leaf must be disjoint')
    check_adoption(path / 'package', path / 'publication', path / 'hf-stage', native('disk', 'ls'), host)


def claim_adoption(path, root, identity):
    """Claim only the task leaf; interrupted claims may resume an empty directory."""
    transfer.private(path)
    stamp = dict(schema='ergo-sparknest-adoption-v1', production_root=str(root),
                 identity_sha256=transfer.digest(identity))
    with (path / '.claim.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        marker = path / 'owner.json'
        if marker.exists():
            if load(marker) != stamp:
                raise ValueError('SparkNest adoption leaf belongs to a different production run')
        elif set(path.iterdir()) == {path / '.claim.lock'}:
            atomic_json(marker, stamp)
        else:
            raise ValueError('unowned contents in SparkNest adoption leaf')


def finish(root, snapshot, remote_checkout, remote_root, host, adoption_root):
    root = root.resolve(strict=True)
    adoption_location(adoption_root, root, host)
    output, publication = adoption_root / 'package', adoption_root / 'publication'
    receipts = root / 'finish'
    receipts.mkdir(mode=0o700, exist_ok=True)
    with (receipts / 'finish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = load(root / 'identity.json')
        encoded = validate_completion(root, identity)
        completed = receipts / 'numerical-complete.json'
        if completed.exists():
            proof = load(completed)
            if (proof.get('status') != 'passed' or proof['source_identity_sha256'] != transfer.digest(identity)
                    or proof['repository'] != recipe.TARGET_REPO or proof['output'] != str(output)
                    or proof != load(publication / 'numerical-complete.json')
                    or proof['validation_sha256'] != sha256_file(output / 'package-validation.json')
                    or proof['identity'] != publication_inventory(output, target=TARGET)['identity']):
                raise ValueError('completed numerical package no longer matches its receipts')
            return proof
        source = Source(snapshot)
        rows = metric_rows(root, source)
        parent = None
        seals = {}
        first = root / 'writers' / BLOCKS[0]
        if 'continuation' in identity:
            from .run import parent_records, producer_prefix
            if identity['continuation'] != transfer.CONTINUATION:
                raise ValueError('unknown Ergo continuation')
            parent = Path(load(root / 'parent.json')['parent_root']).resolve(strict=True)
            transfer.validate_lineage({k: v for k, v in identity.items() if k != 'continuation'}, load(parent / 'identity.json'))
            records = parent_records(parent)
            seals = producer_prefix(parent)
            for path, checksum in records.items():
                if path.startswith('metrics/') and sha256_file(regular(root / path)) != checksum:
                    raise ValueError('original block metrics changed')
            # Layer 4 combines old core and expert stages with the new group.
            # Check the original 504 measurements byte-for-byte by canonical JSON.
            by_key = {(r['module'], r['bits']): r for r in rows}
            original = [r for path in records if path.startswith(('stages/fit-', 'stages/ergo-l04-experts-'))
                        for r in load(parent / path)['metadata']['metrics']]
            if len(original) != 504 or any(by_key[(r['module'], r['bits'])] != r for r in original):
                raise ValueError('inherited layer-004 measurements differ from original parent receipts')
            first = root / 'writers' / BLOCKS[4]
        regular(first / 'direct-write-state.json')
        rolling = DirectMCWriter(first, source, identity)
        combine_writers(root, rolling, parent=parent, rows=rows)
        required = sum(s['receipt']['file_identity']['bytes'] for g in rolling.state['groups'].values()
                       for s in g['shards'] if not (output / s['filename']).is_file())
        # restore_groups rechecks exact free space after reclaiming its own
        # verified-directory partials on an interrupted restore.
        if not output.exists() and shutil.disk_usage(adoption_root.parent).free < required:
            raise ValueError('insufficient free bytes on the primary SparkNest adoption filesystem')
        claim_adoption(adoption_root, root, identity)
        transfer.private(publication)
        writer = DirectMCWriter(output, source, identity)
        writer.prefix_seals = seals
        writer.state['groups'] = rolling.state['groups']
        transfer.restore_groups(writer, remote_checkout=remote_checkout, remote_root=remote_root)
        result = writer.finalize(assets=assets(receipts / 'assets', rows, source.audit, identity, prefix_seals=seals))
        mapping = load(output / 'model.safetensors.index.json')['weight_map']
        discovery = verify_original_discovery(output, mapping, model_type=source.config['model_type'],
                                              reference_revision=recipe.SOURCE_REVISION)
        plan = publication_inventory(output, target=TARGET)
        if (result['status'] != 'validated-headers-and-byte-exactness' or result['identity'] != writer.identity
                or plan['repo_id'] != recipe.TARGET_REPO):
            raise ValueError('MC validation or publication inventory differs from the completed run')
        complete = dict(status='passed', identity=writer.identity, output=str(output), repository=recipe.TARGET_REPO,
                        revision=recipe.SOURCE_REVISION, package_validation=str(output / 'package-validation.json'),
                        validation_sha256=sha256_file(output / 'package-validation.json'), plain_loader=discovery,
                        source_identity_sha256=encoded['identity_sha256'], encode_operations=len(rows),
                        completed_at=datetime.now(timezone.utc).isoformat())
        atomic_json(publication / 'numerical-complete.json', complete)
        atomic_json(receipts / 'numerical-complete.json', complete)
        return complete


def add_paths(parser):
    for option in ('root', 'snapshot', 'remote-checkout', 'remote-root', 'adoption-root'):
        parser.add_argument('--' + option, type=Path, required=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    add_paths(parser)
    args = parser.parse_args()
    host = socket.gethostname().split('.')[0].lower()
    if host != 'maxq':
        parser.error('restore and finalization must run on the MaxQ producer host')
    os.umask(0o077)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    print(json.dumps(finish(**vars(args), host=host), sort_keys=True))
