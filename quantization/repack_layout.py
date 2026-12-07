"""Repack a published quant snapshot into the one-file-per-layer stack layout.

Reads a snapshot read-only (headers, then each tensor's bytes once) and writes
new shard files to a separate staging folder. Tensor names, dtypes, shapes and
bytes never change: each tensor's SHA256 is taken from the source stream and
again from the written file, and both must match. Only file grouping, the
view indexes and the cuteafd-mc.json digests change. Never uploads, never
writes inside the source and never deletes anything.

  repack_layout.py SNAPSHOT STAGING --plan            print the plan only
  repack_layout.py SNAPSHOT STAGING --stack original  repack one stack
  repack_layout.py SNAPSHOT STAGING                   repack all + metadata

Pure standard library, so it runs on any build host without containers.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/lib'))
import file_layout  # noqa: E402
import mc_manifest  # noqa: E402

CHUNK = 64 << 20
SCHEMA = 'cuteafd-quant-layout-repack-v1'
# Rewritten from the plan (indexes, manifest) or produced by this tool.
GENERATED = set(file_layout.INDEXES.values()) | {file_layout.MC_MANIFEST, 'layout-repack.json'}


def read_header(path):
    with open(path, 'rb') as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f'truncated safetensors prefix: {path}')
        size, = struct.unpack('<Q', raw)
        if not 2 <= size <= 64 << 20:
            raise ValueError(f'invalid safetensors header size: {path}')
        header = json.loads(stream.read(size))
        payload = os.fstat(stream.fileno()).st_size - 8 - size
    cursor = 0
    for start, end in sorted(v['data_offsets'] for k, v in header.items() if k != '__metadata__'):
        if start != cursor or end < start:
            raise ValueError(f'non-contiguous safetensors payload: {path}')
        cursor = end
    if cursor != payload:
        raise ValueError(f'unindexed safetensors payload bytes: {path}')
    return header, 8 + size


def load_source(snapshot):
    """Index maps, stacks and per-tensor (file, base, dtype, shape, start, end)."""
    snapshot = Path(snapshot)
    file_tensors, stacks = file_layout.snapshot_layout(snapshot)
    maps = {view: json.loads((snapshot / index).read_text())['weight_map']
            for view, index in file_layout.INDEXES.items() if (snapshot / index).is_file()}
    tensors, metadata = {}, {}
    for filename, names in sorted(file_tensors.items()):
        header, base = read_header(snapshot / filename)
        physical = set(header) - {'__metadata__'}
        if physical != set(names):
            raise ValueError(f'{filename} holds tensors the indexes do not map to it')
        metadata[filename] = header.get('__metadata__')
        for name in names:
            item = header[name]
            tensors[filename, name] = dict(file=filename, base=base, dtype=item['dtype'], shape=item['shape'],
                                 start=item['data_offsets'][0], end=item['data_offsets'][1])
    return dict(maps=maps, stacks=stacks, tensors=tensors, metadata=metadata, files=file_tensors)


def plan(source, *, max_bytes=file_layout.MAX_FILE_BYTES):
    by_stack = {}
    for (filename, name), stack in source['stacks'].items():
        t = source['tensors'][filename, name]
        if name in by_stack.setdefault(stack, {}):
            raise ValueError(f'{stack} holds two physical copies of {name}')
        by_stack[stack][name] = t['end'] - t['start']
    files = file_layout.plan_files(by_stack, min_bytes=min(max_bytes, file_layout.MIN_FILE_BYTES),
                                   max_bytes=max_bytes)
    rows = {}
    for filename, (stack, names) in files.items():
        units = sorted({file_layout.layer_unit(n) for n in names} - {None}, key=lambda u: (u[0], u[1]))
        rows[filename] = dict(stack=stack, names=names,
                              payload_bytes=sum(by_stack[stack][n] for n in names),
                              layers=[f'{p}{i}' for p, i in units],
                              outer=sorted(n for n in names if file_layout.layer_unit(n) is None))
    # Old physical tensor -> new file; each view index follows its own tensor.
    placed = {(row['stack'], name): filename for filename, row in rows.items() for name in row['names']}
    moved = {old: placed[stack, old[1]] for old, stack in source['stacks'].items()}
    new_stacks = {(filename, name): row['stack'] for filename, row in rows.items() for name in row['names']}
    file_layout.require_layout({f: r['names'] for f, r in rows.items()}, new_stacks, what='repack plan')
    return dict(files=rows, moved=moved)


def summary(layout):
    stacks = {}
    for filename, row in layout['files'].items():
        s = stacks.setdefault(row['stack'], dict(files=0, bytes=0, sizes=[], ranges=[]))
        s['files'] += 1
        s['bytes'] += row['payload_bytes']
        s['sizes'].append(row['payload_bytes'])
        layers = row['layers']
        span = (f'{layers[0]}..{layers[-1]}' if len(layers) > 1 else layers[0]) if layers else ''
        if row['outer']:
            span = (span + ' + ' if span else '') + f'{len(row["outer"])} outer'
        s['ranges'].append(f'{filename} {row["payload_bytes"] / 1e9:.2f} GB {span}')
    return stacks


def print_plan(layout, source):
    before = file_layout.check_layout(source['files'], source['stacks'])
    print(f'source: {len(source["files"])} weight files, {len(before)} layout violations')
    for line in before[:5]:
        print('  ' + line)
    total = 0
    for stack, s in sorted(summary(layout).items()):
        total += s['files']
        print(f'{stack}: {s["files"]} files, {s["bytes"] / 1e9:.2f} GB, '
              f'min {min(s["sizes"]) / 1e9:.2f} GB, max {max(s["sizes"]) / 1e9:.2f} GB')
        for line in s['ranges']:
            print('  ' + line)
    print(f'packed: {total} weight files')


def _hash_span(stream, offset, length, *extra):
    stream.seek(offset)
    digest = hashlib.sha256()
    while length:
        block = stream.read(min(CHUNK, length))
        if not block:
            raise ValueError('file truncated while hashing')
        digest.update(block)
        for other in extra:
            other.update(block)
        length -= len(block)
    return digest.hexdigest()


def _copy_file(job):
    """Write (or, resuming, re-verify) one packed shard.

    Returns per-tensor SHA256 of the source spans (equal to the readback of
    the written file) and the SHA256 of the whole written file.
    """
    snapshot, staging, filename, names, tensors, metadata, resume = job
    header, offset = {}, 0
    if metadata is not None:
        header['__metadata__'] = metadata
    for name in names:
        t = tensors[name]
        length = t['end'] - t['start']
        header[name] = dict(dtype=t['dtype'], shape=t['shape'], data_offsets=[offset, offset + length])
        offset += length
    encoded = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode()
    encoded += b' ' * (-len(encoded) % 8)
    prefix = struct.pack('<Q', len(encoded)) + encoded
    destination = Path(staging) / filename
    temporary = destination.with_name('.' + filename + '.partial')
    existed = destination.exists()
    if existed and not resume:
        raise FileExistsError(f'{destination} already exists; check it before rerunning')
    source_digest = {}
    handles = {}
    try:
        out = None if existed else open(temporary, 'wb')
        try:
            if out is not None:
                out.write(prefix)
            for name in names:
                t = tensors[name]
                stream = handles.get(t['file'])
                if stream is None:
                    stream = handles[t['file']] = open(Path(snapshot) / t['file'], 'rb')
                stream.seek(t['base'] + t['start'])
                remaining, digest = t['end'] - t['start'], hashlib.sha256()
                while remaining:
                    block = stream.read(min(CHUNK, remaining))
                    if not block:
                        raise ValueError(f'source tensor truncated: {name}')
                    if out is not None:
                        out.write(block)
                    digest.update(block)
                    remaining -= len(block)
                source_digest[name] = digest.hexdigest()
            if out is not None:
                out.flush()
                os.fsync(out.fileno())
        finally:
            if out is not None:
                out.close()
    finally:
        for stream in handles.values():
            stream.close()
    # Verify before the final name exists: a rejected shard stays a .partial.
    checked = destination if existed else temporary
    if checked.stat().st_size != len(prefix) + offset:
        raise ValueError(f'packed shard length differs: {filename}')
    written, base = read_header(checked)
    whole, readback = hashlib.sha256(), {}
    with open(checked, 'rb') as stream:
        if stream.read(len(prefix)) != prefix or base != len(prefix):
            raise ValueError(f'packed shard header differs from plan: {filename}')
        whole.update(prefix)
        for name in names:  # names are in offset order, so this reads the file once
            item, t = written[name], tensors[name]
            if (item['dtype'], item['shape']) != (t['dtype'], t['shape']):
                raise ValueError(f'packed descriptor differs: {name}')
            start, end = item['data_offsets']
            readback[name] = _hash_span(stream, base + start, end - start, whole)
    if readback != source_digest:
        raise ValueError(f'packed tensor bytes differ from source: {filename}')
    if not existed:
        os.link(temporary, destination)  # never replaces an existing file
        temporary.unlink()
    return filename, dict(bytes=destination.stat().st_size, sha256=whole.hexdigest(), tensors=len(names),
                          tensor_sha256=source_digest, resumed=existed)


def _source_file_sha256(path):
    with open(path, 'rb') as stream:
        return path.name, _hash_span(stream, 0, os.fstat(stream.fileno()).st_size)


def verify_producer(snapshot, source, receipts, workers):
    """Whole source files against package-validation.json, and core tensor proofs."""
    path = Path(snapshot) / 'package-validation.json'
    if not path.is_file():
        return dict(status='no-producer-validation')
    validation = json.loads(path.read_text())
    expected = {f: d for f, d in validation.get('new_file_sha256', {}).items() if f.endswith('.safetensors')}
    if set(expected) != set(source['files']):
        raise ValueError('producer validation does not list exactly the source weight files')
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        actual = dict(pool.map(_source_file_sha256, [Path(snapshot) / f for f in sorted(expected)]))
    bad = sorted(f for f in expected if actual[f] != expected[f])
    if bad:
        raise ValueError(f'source files differ from producer SHA256: {bad[:4]}')
    proofs = validation.get('original_core_tensor_sha256', {})
    packed = {}
    for receipt in receipts.values():
        packed.update(receipt['tensor_sha256'])  # name collisions only between K8/K6, never in proofs
    checked = [n for n in proofs if n in packed]
    if any(packed[n] != proofs[n] for n in checked):
        raise ValueError('packed tensor differs from producer source tensor proof')
    return dict(status='passed', source_files=len(expected), source_bytes=sum(
        (Path(snapshot) / f).stat().st_size for f in expected), tensor_proofs_checked=len(checked))


def new_metadata(source, layout, snapshot):
    """New view indexes and an MC manifest with recomputed digests."""
    snapshot = Path(snapshot)
    out = {}
    for view, weight_map in source['maps'].items():
        index_name = file_layout.INDEXES[view]
        document = json.loads((snapshot / index_name).read_text())
        document['weight_map'] = {name: layout['moved'][old, name] for name, old in sorted(weight_map.items())}
        out[index_name] = (json.dumps(document, indent=2, sort_keys=True) + '\n').encode()
    manifest_path = snapshot / file_layout.MC_MANIFEST
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        shared = None
        for variant in manifest['variants']:
            weights = json.loads(out[variant['index']])['weight_map']
            digest = mc_manifest.shared_inventory_digest(weights, variant['core_tensors'])
            if shared not in (None, digest):
                raise ValueError('repacked views disagree on the shared inventory')
            shared = digest
            variant['metadata_sha256'][variant['index']] = hashlib.sha256(out[variant['index']]).hexdigest()
        manifest['shared_inventory_sha256'] = shared
        for variant in manifest['variants']:
            variant['fingerprint'] = mc_manifest.view_fingerprint(variant['name'], shared, variant['metadata_sha256'])
        mc_manifest.validate(manifest)
        out[file_layout.MC_MANIFEST] = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
    return out


def repack(snapshot, staging, *, stacks=None, workers=4, max_bytes=file_layout.MAX_FILE_BYTES,
           dry_run=False, resume=False, log=print):
    snapshot, staging = Path(snapshot).resolve(strict=True), Path(staging).resolve()
    if staging == snapshot or snapshot in staging.parents or staging in snapshot.parents:
        raise ValueError('staging must be outside the source snapshot')
    source = load_source(snapshot)
    layout = plan(source, max_bytes=max_bytes)
    metadata = new_metadata(source, layout, snapshot)
    if dry_run:
        print_plan(layout, source)
        return dict(layout=layout, metadata=metadata)
    selected = set(stacks) if stacks else {row['stack'] for row in layout['files'].values()}
    unknown = selected - {row['stack'] for row in layout['files'].values()}
    if unknown:
        raise ValueError(f'unknown stacks: {sorted(unknown)}')
    staging.mkdir(parents=True, exist_ok=True)
    origin = {(stack, name): old for old, stack in source['stacks'].items() for name in (old[1],)}
    jobs = []
    for filename, row in sorted(layout['files'].items()):
        if row['stack'] in selected:
            tensors = {n: source['tensors'][origin[row['stack'], n]] for n in row['names']}
            jobs.append((str(snapshot), str(staging), filename, row['names'], tensors,
                         _shared_metadata(source, tensors.values()), resume))
    receipts = {}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for filename, receipt in pool.map(_copy_file, jobs):
            receipts[filename] = receipt
            log(f'{"verified" if receipt["resumed"] else "sealed"} {filename} '
                f'{receipt["bytes"] / 1e9:.2f} GB, {receipt["tensors"]} tensors')
    complete = selected == {row['stack'] for row in layout['files'].values()}
    producer = None
    if complete:
        producer = verify_producer(snapshot, source, receipts, workers)
        log(f'producer check: {producer}')
        for name, data in metadata.items():
            _write_new(staging / name, data)
        for item in sorted(snapshot.iterdir()):
            if (item.is_file() and not item.name.endswith('.safetensors') and item.name not in GENERATED):
                _write_new(staging / item.name, item.read_bytes())
    tensor_map = {}
    for old, stack in sorted(source['stacks'].items()):
        new_file = layout['moved'][old]
        if new_file in receipts:
            tensor_map.setdefault(stack, {})[old[1]] = dict(
                source=old[0], file=new_file, sha256=receipts[new_file]['tensor_sha256'][old[1]])
    record = dict(schema=SCHEMA, source=str(snapshot), stacks=sorted(selected), complete=complete,
                  producer_check=producer,
                  files={f: dict(stack=r['stack'], layers=r['layers'], outer=r['outer'],
                                 payload_bytes=r['payload_bytes'],
                                 **({k: receipts[f][k] for k in ('bytes', 'sha256')} if f in receipts else {}))
                         for f, r in layout['files'].items()},
                  tensor_map=tensor_map,
                  metadata_sha256={n: hashlib.sha256(d).hexdigest() for n, d in metadata.items()})
    name = 'layout-repack.json' if complete else f'layout-repack-{"-".join(sorted(selected))}.json'
    _write_new(staging / name, (json.dumps(record, indent=1, sort_keys=True) + '\n').encode())
    return record


def _shared_metadata(source, tensors):
    values = {json.dumps(source['metadata'][t['file']], sort_keys=True) for t in tensors}
    return json.loads(values.pop()) if len(values) == 1 else None


def _write_new(path, data):
    with open(path, 'xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('staging', type=Path)
    parser.add_argument('--plan', action='store_true', help='print the plan and write nothing')
    parser.add_argument('--stack', action='append', help='repack only these stacks (repeatable)')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--resume', action='store_true',
                        help='re-verify (never rewrite) packed files already in staging')
    parser.add_argument('--max-gb', type=float, default=file_layout.MAX_FILE_BYTES / 1e9)
    parser.add_argument('--audit', action='store_true', help='print the source layout audit only')
    args = parser.parse_args(argv)
    if args.audit:
        print(json.dumps(file_layout.audit(args.snapshot), indent=1, sort_keys=True))
        return
    result = repack(args.snapshot, args.staging, stacks=args.stack, workers=args.workers,
                    max_bytes=int(args.max_gb * 1e9), dry_run=args.plan, resume=args.resume)
    if not args.plan:
        print(json.dumps(dict(stacks=result['stacks'], complete=result['complete'],
                              files=sum('sha256' in f for f in result['files'].values()),
                              producer_check=result['producer_check']), sort_keys=True))


if __name__ == '__main__':
    main()
