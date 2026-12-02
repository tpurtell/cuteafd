"""Move closed Ergo MC groups over authenticated SSH with durable receiver receipts."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import struct
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

from inkling2.publish import manifest_digest, regular
from kimi_k3.uniform_k2.storage import atomic_json, canonical, file_identity, fsync_directory, read_header, verify_receipt
from .recipe import SOURCE_REPO, SOURCE_REVISION, TARGET_REPO

CHUNK = 4 << 20
MAX_MESSAGE = 32 << 20
LABEL = r'(?:outer|layer-(?:0[0-5][0-9]|06[0-3])(?:-experts-[0-9]{3}-[0-9]{3})?)'
HEX = r'[a-f0-9]{64}'


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


# Original stopped production run, including the exact 131 acknowledged seals
# and the 51 remaining stage, gate, timing, frontier and attempt records.
PARENT_KEY = '1d0aaf4f8c52749f72e660bb11bd47bf06586b8f1806bfd28d4105ab1bb07122'
PARENT_WRITER = 'b4c5ac4bea5d3eabf3b820b086919cdbf16595102c1268f2c351113da226bfd1'
LAST_PARENT_GROUP = 'layer-004-experts-240-248'
CONTINUATION = dict(schema='ergo-native-row-continuation-v1', parent_identity_sha256=PARENT_KEY,
                    parent_revision='92331c215d29d86d2af19b848e570117dd8aac3e',
                    parent_manifests_sha256='62370db648ded66f9c82b1b08ba2fd4170e40a405d5387db831859c6333968b1',
                    parent_records_sha256='21dbc7e087b6de3a5530b4aa5dc3a8603505eda71497f9e4eaf2460a7767a38d',
                    prior_group_sha256='82306b3bb6ec3b42e647e85ed1839593add92ddc75c3a33030cb40345eab04f8')
PARENT_GROUPS = ({f'layer-{layer:03}' for layer in range(4)} |
                 {f'layer-{layer:03}-experts-{i:03}-{i+8:03}'
                  for layer in range(1, 5) for i in range(0, 248 if layer == 4 else 256, 8)})
ORDINARY = 'ergo-routed-k4-v2'
FALLBACK = 'ergo-routed-k4-native-row-v1'
ROW_FIELDS = ('fallback_row_index', 'ordinary_source_row_nmse', 'native_row_energy', 'calibration_reference',
              'coefficient', 'diagonal_before', 'diagonal_after', 'ordinary_heldout_error', 'ordinary_heldout_energy',
              'fallback_calibration_rows', 'fallback_calibration_error', 'fallback_calibration_energy',
              'fallback_calibration_nmse')


def validate_lineage(identity, parent):
    if digest(parent) not in (PARENT_KEY, PARENT_WRITER):
        raise ValueError("unexpected original Ergo numerical identity")
    allowed = {"quantization/ergo/" + f + ".py" for f in
               ("experts", "row_objective", "run", "transfer", "export", "finish")}
    added = {"quantization/ergo/row_objective.py", "quantization/ergo/finish.py"}
    if (identity.keys() != parent.keys() or identity["code"].keys() != parent["code"].keys() | added
            or any(identity[k] != v for k, v in parent.items() if k != "code")
            or any(identity["code"][k] != v for k, v in parent["code"].items() if k not in allowed)):
        raise ValueError("continuation changed source, corpus, runtime or unrelated producer code")


def prefix_seals(seals):
    if (seals.keys() != PARENT_GROUPS or digest(seals) != CONTINUATION['parent_manifests_sha256']
            or seals[LAST_PARENT_GROUP] != CONTINUATION['prior_group_sha256']):
        raise ValueError('original Ergo group inventory differs from the frozen prefix')
    return seals


def f32(value):
    return struct.unpack('f', struct.pack('f', value))[0]


def expert_recipes(label, metrics):
    """Extract the reviewed per-module evidence bound into both producer and receiver seals."""
    match = re.fullmatch(r'layer-(\d{3})-experts-(\d{3})-(\d{3})', label)
    if not match or label in PARENT_GROUPS:
        raise ValueError('native-row recipe requires a prospective expert group')
    layer, start, stop = map(int, match.groups())
    expected = [f'layers.{layer}.feed_forward.experts.{i}.{leaf}' for i in range(start, stop)
                for leaf in ('up_proj', 'down_proj')]
    if (not 4 <= layer < 64 or start % 8 or stop != start + 8 or stop > 256
            or [m['module'] for m in metrics] != expected):
        raise ValueError('invalid expert recipe inventory')
    result = []
    for m in metrics:
        recipe = m.get('recipe_version')
        row = {k: m[k] for k in ('module', 'recipe_version', 'bits', 'heldout_nmse', 'heldout_bar',
                                  'heldout_passed', 'heldout_reference_energy', 'natural_rows', 'augmented_rows',
                                  'prior_group_sha256', *ROW_FIELDS) if k in m}
        if (m['bits'] != 4 or m['heldout_bar'] != .01 or m['heldout_passed'] is not True
                or not 0 <= m['heldout_nmse'] <= .01 or m.get('prior_group_sha256') != CONTINUATION['prior_group_sha256']):
            raise ValueError('invalid prospective K4 gate or parent group seal')
        if recipe == ORDINARY:
            if any(k in row for k in ROW_FIELDS):
                raise ValueError('ordinary K4 row carries exceptional evidence')
        elif recipe == FALLBACK and m['module'].endswith('.down_proj'):
            if any(k not in row or type(row[k]) not in (float, int) or not math.isfinite(row[k]) for k in ROW_FIELDS):
                raise ValueError('missing finite source, calibration or ordinary gate evidence')
            if (type(m['fallback_row_index']) is not int or not 0 <= m['fallback_row_index'] < 4096
                    or type(m['fallback_calibration_rows']) is not int or m['fallback_calibration_rows'] < 1
                    or m['fallback_calibration_rows'] != m['natural_rows'] + m['augmented_rows']
                    or m['heldout_reference_energy'] != m['ordinary_heldout_energy']
                    or min(m[k] for k in ('ordinary_source_row_nmse', 'native_row_energy', 'calibration_reference',
                                          'coefficient', 'ordinary_heldout_energy', 'fallback_calibration_energy')) <= 0
                    or m['coefficient'] != m['calibration_reference'] / m['native_row_energy']
                    or m['diagonal_before'] < 0 or m['diagonal_after'] != f32(m['diagonal_before'] + f32(m['coefficient']))
                    or m['ordinary_heldout_error'] / m['ordinary_heldout_energy'] <= .01
                    or not 0 <= m['fallback_calibration_nmse'] <= .01
                    or m['fallback_calibration_nmse'] != m['fallback_calibration_error'] / m['fallback_calibration_energy']):
                raise ValueError('inconsistent native-row source or calibration gate evidence')
        else:
            raise ValueError('unapproved K4 recipe or projection')
        result.append(row)
    return result


def receiver_prefix(root):
    """Only read the original directory and its immutable ACKs."""
    directory = root / PARENT_WRITER
    seals = {}
    for child in directory.iterdir():
        if re.fullmatch(LABEL, child.name):
            m = json.loads(regular(child / 'group.json').read_bytes())
            validate_manifest(m)
            if m['label'] != child.name or digest(m['identity']) != PARENT_WRITER:
                raise ValueError('original receiver label or writer differs')
            seals[child.name] = verified(child, m)['manifest']
    return prefix_seals(seals)


def send(pipe, value):
    pipe.write(canonical(value).encode() + b'\n')
    pipe.flush()


def read(pipe):
    line = pipe.readline(MAX_MESSAGE + 1)
    if not line.endswith(b'\n') or len(line) > MAX_MESSAGE:
        raise ValueError('missing or oversized transfer control message')
    return json.loads(line)


def private(path):
    path = Path(path).absolute()
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError('transfer path traverses a symlink')
    path.mkdir(mode=0o700, exist_ok=True)
    st = path.stat()
    if not path.is_dir() or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError('transfer directory must be private and owned by this user')
    fsync_directory(path.parent)
    return path


def validate_manifest(manifest):
    label, group, identity = (manifest[k] for k in ('label', 'group', 'identity'))
    layered = 'continuation' in identity
    if layered:
        if identity['continuation'] != CONTINUATION or label in PARENT_GROUPS:
            raise ValueError('invalid continuation or attempt to replace a prior group')
        if '-experts-' in label:
            evidence = group.get('expert_recipes', [])
            tensors = {m['module'] + '.' + suffix for m in evidence for suffix in ('trellis', 'suh', 'svh', 'mul1')}
            names = [n for shard in group['shards'] for n in shard['names']]
            if (expert_recipes(label, evidence) != evidence or tensors != set(names) or len(names) != len(tensors)
                    or any(shard['kind'] != 'shared' for shard in group['shards'])):
                raise ValueError('invalid sealed recipe evidence')
        elif 'expert_recipes' in group:
            raise ValueError('unexpected recipes for core group')
    elif 'expert_recipes' in group or 'quantization/ergo/row_objective.py' in identity.get('code', {}):
        raise ValueError('native-row producer requires a versioned continuation')
    schema = 'cuteafd-ergo-sealed-group-v2' if layered else 'cuteafd-ergo-sealed-group-v1'
    if (manifest['schema'] != schema or not re.fullmatch(LABEL, label)
            or identity.get('family') != 'ergo' or identity.get('source_repo') != SOURCE_REPO
            or identity.get('source_revision') != SOURCE_REVISION or group.get('complete') is not True
            or not group['shards']):
        raise ValueError('invalid Ergo producer or incomplete group')
    seen = set()
    for shard in group['shards']:
        name, kind, receipt = shard['filename'], shard['kind'], shard['receipt']
        prefix = '(?:native|shared)' if kind == 'shared' else re.escape(kind)
        if (kind not in ('shared', 'original', 'k8-compact', 'k6-compact') or name in seen
                or not re.fullmatch(f'{prefix}-{label}-[0-9]{{4}}[.]safetensors', name)
                or receipt['identity']['group'] != label or receipt['identity']['kind'] != kind
                or receipt['identity']['producer'] != identity or not re.fullmatch(HEX, receipt['sha256'])
                or sorted(shard['names']) != receipt['tensors'] or not shard['names']
                or receipt['file_identity']['bytes'] < 10):
            raise ValueError('invalid sealed shard receipt')
        seen.add(name)


def source_oid(snapshot, filename):
    path = snapshot / filename
    if (snapshot.name != SOURCE_REVISION or snapshot.parent.name != 'snapshots'
            or snapshot.parent.parent.name != 'models--' + SOURCE_REPO.replace('/', '--')
            or not path.is_symlink()):
        raise ValueError('cross-host source proof requires the pinned HF blob alias')
    match = re.fullmatch(r'\.\./\.\./blobs/(' + HEX + ')', os.readlink(path))
    if match is None:
        raise ValueError('invalid pinned source LFS alias')
    return match[1]


def manifest_for(writer, label):
    group = writer.state['groups'][label]
    identity = writer.identity
    if 'continuation' in identity and label in PARENT_GROUPS:
        identity = group['shards'][0]['receipt']['identity']['producer']
        if digest(identity) != PARENT_WRITER:
            raise ValueError('inherited group has a foreign original producer')
    schema = 'cuteafd-ergo-sealed-group-v2' if 'continuation' in identity else 'cuteafd-ergo-sealed-group-v1'
    manifest = dict(schema=schema, identity=identity, label=label,
                    group=group, source_oids={})
    validate_manifest(manifest)
    for shard in group['shards']:
        for name, proof in shard['receipt'].get('original_tensor_proofs', {}).items():
            location = writer.source_inventory['locations'][name]
            path = writer.source / location['shard']
            if (str(path.resolve()) != proof['source_path'] or file_identity(path) != proof['source_file_identity']
                    or location['source_name'] != proof['source_name']):
                raise ValueError('pinned source differs from the producer proof')
            if path.is_symlink():
                manifest['source_oids'][location['shard']] = source_oid(writer.source, location['shard'])
    return manifest


def check_header(path, shard, group):
    header, offset = read_header(path)
    header.pop('__metadata__', None)
    kind = shard['kind']
    if (header.keys() != set(shard['names'])
            or any([v['dtype'], v['shape']] != list(group['specs'][kind][name])
                   or v['data_offsets'][1] - v['data_offsets'][0] != group['sizes'][kind][name]
                   for name, v in header.items())
            or path.stat().st_size - offset != shard['receipt']['payload_bytes']):
        raise ValueError('transferred safetensors header differs from sealed group')


def copy_shard(stream, target, shard, group):
    remaining = shard['receipt']['file_identity']['bytes']
    checksum = hashlib.sha256()
    with target.open('xb') as out:
        try:
            while remaining:
                data = stream.read(min(remaining, CHUNK))
                if not data:
                    raise EOFError('interrupted sealed shard transfer')
                out.write(data)
                checksum.update(data)
                remaining -= len(data)
            if checksum.hexdigest() != shard['receipt']['sha256']:
                raise ValueError('received shard SHA256 differs from producer receipt')
            out.flush()
            os.fsync(out.fileno())
            check_header(target, shard, group)
        except BaseException:
            target.unlink()
            raise


def verified(directory, manifest):
    ack = json.loads(regular(directory / 'ack.json').read_bytes())
    if (ack.get('expert_recipes') != manifest['group'].get('expert_recipes')
            or ack['manifest'] != digest(manifest) or json.loads(regular(directory / 'group.json').read_bytes()) != manifest
            or set(ack['files']) != {s['filename'] for s in manifest['group']['shards']}):
        raise ValueError('stored group differs from requested seal')
    for shard in manifest['group']['shards']:
        name = shard['filename']
        if file_identity(regular(directory / name)) != ack['files'][name]:
            raise ValueError('durable group shard changed')
    return ack


def receive(root, stream, reply):
    manifest = read(stream)
    validate_manifest(manifest)
    group, label = manifest['group'], manifest['label']
    if digest(manifest['identity']) == PARENT_WRITER:
        if label not in PARENT_GROUPS:
            raise ValueError('old producer namespace is frozen')
        send(reply, verified(root / PARENT_WRITER / label, manifest))
        return
    if 'continuation' in manifest['identity']:
        anchor = root / PARENT_WRITER / LAST_PARENT_GROUP
        prior = json.loads(regular(anchor / 'group.json').read_bytes())
        validate_lineage({k: v for k, v in manifest['identity'].items() if k != 'continuation'}, prior['identity'])
        if verified(anchor, prior)['manifest'] != CONTINUATION['prior_group_sha256']:
            raise ValueError('receiver lacks the immutable prior group')
    run = private(private(root) / digest(manifest['identity']))
    final = run / label
    with (run / (label + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pending = run / ('.' + label + '.pending.json')
        seal = digest(manifest)
        if pending.exists() and json.loads(regular(pending).read_bytes()) != seal:
            raise ValueError('interrupted group belongs to a different seal')
        if final.exists():
            ack = verified(final, manifest)
            if pending.exists():
                pending.unlink()
                fsync_directory(run)
            send(reply, ack)
            return
        temp = private(run / ('.' + label + '.partial'))
        stamp = temp / 'group.json'
        if stamp.exists() and json.loads(regular(stamp).read_bytes()) != manifest:
            raise ValueError('interrupted group belongs to a different seal')
        if not pending.exists():
            atomic_json(pending, seal)
        paths = [temp / s['filename'] for s in group['shards']]
        try:
            # A terminated atomic_json may leave a tempfile in this locked,
            # private group leaf. Remove its exact mkstemp pattern on retry.
            for residue in temp.glob('.json-*'):
                if re.fullmatch(r'[.]json-[a-z0-9_]{8}', residue.name):
                    regular(residue).unlink()
            if not stamp.exists():
                atomic_json(stamp, manifest)
            # Discard interrupted v1 partial bytes only after matching their seal.
            for path in paths:
                if path.exists():
                    regular(path).unlink()
            required = sum(s['receipt']['file_identity']['bytes'] for s in group['shards'])
            if shutil.disk_usage(temp).free < required:
                raise ValueError('insufficient receiver space for sealed group')
            send(reply, {'send': seal})
            files = {}
            for shard, path in zip(group['shards'], paths, strict=True):
                copy_shard(stream, path, shard, group)
                files[path.name] = file_identity(path)
            if stream.read(1):
                raise ValueError('trailing group payload')
            ack = dict(manifest=seal, files=files)
            if 'expert_recipes' in group:
                ack['expert_recipes'] = group['expert_recipes']
            atomic_json(temp / 'ack.json', ack)
            temp.rename(final)
            fsync_directory(run)
            pending.unlink()
            fsync_directory(run)
            send(reply, ack)
        finally:
            if temp.exists():
                # The pending digest keeps the retry bound to this producer.
                for path in [*paths, stamp, temp / 'ack.json']:
                    if path.exists():
                        regular(path).unlink()
                temp.rmdir()
                fsync_directory(run)


def fetch(root, stream, reply):
    req = read(stream)
    if not re.fullmatch(HEX, req['run']) or not re.fullmatch(LABEL, req['label']):
        raise ValueError('invalid group request')
    directory = private(private(root) / req['run']) / req['label']
    manifest = json.loads(regular(directory / 'group.json').read_bytes())
    validate_manifest(manifest)
    if req['run'] != digest(manifest['identity']) or req['seal'] != digest(manifest):
        raise ValueError('requested group differs from durable content')
    verified(directory, manifest)
    send(reply, {'seal': req['seal']})
    names = [s['filename'] for s in manifest['group']['shards']]
    if not req['files'] or req['files'] != [n for n in names if n in req['files']]:
        raise ValueError('invalid restore file inventory')
    for name in req['files']:
        with regular(directory / name).open('rb') as source:
            shutil.copyfileobj(source, reply, CHUNK)


def checked_receiver(checkout, revision, command):
    """Run a receiver only from the clean revision shared with this sender."""
    checkout = Path(checkout)
    if not checkout.is_absolute():
        raise ValueError('receiver checkout must be absolute')
    # Verify before importing the receiver. GIT_OPTIONAL_LOCKS keeps concurrent
    # read-only clean checks from touching the worktree index.
    guard = """set -eu
export GIT_OPTIONAL_LOCKS=0 PYTHONDONTWRITEBYTECODE=1
cd "$1"
test "$(pwd -P)" = "$1"
head=$(git rev-parse HEAD)
test "$head" = "$2"
dirty=$(git status --porcelain --untracked-files=all)
test -z "$dirty"
shift 2
exec "$@"
"""
    return ['sh', '-c', guard, 'ergo-receiver', str(checkout), revision, *command]


def receiver_ssh(checkout, command):
    local = Path(__file__).resolve().parents[2]
    revision = subprocess.check_output(['git', '-C', str(local), 'rev-parse', 'HEAD'], text=True).strip()
    return ['ssh', '-T', '-oBatchMode=yes', '-oStrictHostKeyChecking=yes', '-oForwardAgent=no',
            'raptor', shlex.join(checked_receiver(checkout, revision, command))]


def peer_command(action, checkout, root):
    python = ['env', 'PYTHONPATH=' + str(checkout / 'quantization'), 'python3']
    if action == 'inspect':
        # Existing v1 peers already have verified() and the original manifests.
        # Inspect their committed metadata without changing the wire protocol.
        code = '''from pathlib import Path
import json, sys
from ergo.transfer import regular, send, verified
directory = Path(sys.argv[1])
manifest = None
if directory.exists():
    manifest = json.loads(regular(directory / 'group.json').read_bytes())
    verified(directory, manifest)
send(sys.stdout.buffer, manifest)
'''
        return [*python, '-c', code, str(root)]
    return [*python, '-m', 'ergo.transfer', action, str(root)]


@contextmanager
def remote(action, checkout, root):
    checkout, root = Path(checkout), Path(root)
    if not checkout.is_absolute() or not root.is_absolute():
        raise ValueError('remote checkout and stage root must be absolute')
    command = peer_command(action, checkout, root)
    ssh = receiver_ssh(checkout, command)
    with subprocess.Popen(ssh, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        try:
            yield process.stdin, process.stdout
            process.stdin.close()
            if process.stdout.read(1) or process.wait() != 0:
                raise RuntimeError('SSH transfer did not finish successfully')
        finally:
            if process.poll() is None:
                process.kill()


def remember(writer, manifest):
    directory = private(writer.output / '.transfer-manifests')
    path = directory / (manifest['label'] + '.json')
    if path.exists():
        if json.loads(regular(path).read_bytes()) != manifest:
            raise ValueError('recorded producer seal differs')
    else:
        atomic_json(path, manifest)


def producer_manifest(writer, label, remote_checkout, remote_root):
    current = manifest_for(writer, label)
    path = writer.output / '.transfer-manifests' / (label + '.json')
    if path.exists():
        original = json.loads(regular(path).read_bytes())
    else:
        directory = Path(remote_root) / digest(current['identity']) / label
        with remote('inspect', remote_checkout, directory) as (_, reply):
            original = read(reply)
        if original is None:
            if 'continuation' in writer.identity and label in PARENT_GROUPS:
                raise ValueError('original sealed group is missing')
            return current  # First push. Pin this manifest once raptor acknowledges it.
    validate_manifest(original)
    if 'continuation' in writer.identity and label in PARENT_GROUPS:
        if digest(original) != writer.prefix_seals[label]:
            raise ValueError('inherited manifest differs from the verified original prefix')
    if original != current:
        expected = deepcopy(original)
        for shard, local in zip(expected['group']['shards'], current['group']['shards'], strict=True):
            shard['receipt'] = local_receipt(writer, original, shard, local['receipt']['file_identity'])
        if expected != current:
            raise ValueError('writer group content differs from the original producer seal')
    if not path.exists():
        remember(writer, original)
    return original


def push_group(writer, label, *, remote_checkout, remote_root):
    """Call after write_group. A retry checks raptor before retiring any remaining local shard."""
    if 'continuation' in writer.identity and label in PARENT_GROUPS:
        raise ValueError('cannot push inherited groups from a continuation writer')
    manifest = producer_manifest(writer, label, remote_checkout, remote_root)
    seal = digest(manifest)
    shards = manifest['group']['shards']
    local_shards = writer.state['groups'][label]['shards']
    for shard in local_shards:
        path = writer.output / shard['filename']
        sidecar = json.loads(regular(str(path) + '.receipt.json').read_bytes())
        if sidecar != shard['receipt']:
            raise ValueError('local producer sidecar differs')
        if path.exists():
            verify_receipt(regular(path), shard['receipt'])
    with remote('receive', remote_checkout, remote_root) as (stream, reply):
        send(stream, manifest)
        ack = read(reply)
        if ack == {'send': seal}:
            for shard in shards:
                with regular(writer.output / shard['filename']).open('rb') as source:
                    shutil.copyfileobj(source, stream, CHUNK)
            stream.close()
            ack = read(reply)
        if (ack.get('expert_recipes') != manifest['group'].get('expert_recipes')
                or ack['manifest'] != seal or ack['files'].keys() != {s['filename'] for s in shards}
                or any(ack['files'][s['filename']]['bytes'] != s['receipt']['file_identity']['bytes'] for s in shards)):
            raise ValueError('receiver did not acknowledge this complete group')
    # Preserve the acknowledged producer manifest before unlinking any local inode.
    remember(writer, manifest)
    for shard in local_shards:
        path = writer.output / shard['filename']
        if path.exists():
            verify_receipt(regular(path), shard['receipt'])
            path.unlink()
    fsync_directory(writer.output)
    return seal


def local_receipt(writer, manifest, shard, identity):
    receipt = deepcopy(shard['receipt'])
    if identity.keys() != receipt['file_identity'].keys() or identity['bytes'] != receipt['file_identity']['bytes']:
        raise ValueError('local shard identity or size differs from producer seal')
    if 'continuation' in getattr(writer, 'identity', {}):
        receipt['restored_from'] = dict(group_manifest_sha256=digest(manifest),
                                        producer_receipt_sha256=digest(shard['receipt']))
    receipt['file_identity'] = identity
    for name, proof in receipt.get('original_tensor_proofs', {}).items():
        location = writer.source_inventory['locations'][name]
        path = writer.source / location['shard']
        if location['source_name'] != proof['source_name']:
            raise ValueError('pinned source tensor name differs')
        if str(path.resolve()) != proof['source_path'] or file_identity(path) != proof['source_file_identity']:
            if manifest['source_oids'].get(location['shard']) != source_oid(writer.source, location['shard']):
                raise ValueError('pinned source LFS identity differs across hosts')
            proof.update(source_path=str(path.resolve()), source_file_identity=file_identity(path))
    return receipt


def rebound(writer, manifest, shard, destination):
    return local_receipt(writer, manifest, shard, file_identity(destination))


def assemble(writer, remote_root):
    """On raptor, link verified groups into a fresh writer on the staging filesystem."""
    run = private(private(remote_root) / digest(writer.identity))
    directories = sorted(run.iterdir())
    if 'continuation' in writer.identity:
        writer.prefix_seals = receiver_prefix(remote_root)
        directories = [remote_root / PARENT_WRITER / k for k in sorted(writer.prefix_seals)] + directories
    for directory in directories:
        if not re.fullmatch(LABEL, directory.name):
            continue
        manifest = json.loads(regular(directory / 'group.json').read_bytes())
        validate_manifest(manifest)
        if directory.parent == run:
            owner = manifest['identity'] == writer.identity
        else:
            owner = digest(manifest) == writer.prefix_seals[directory.name]
        if not owner or manifest['label'] != directory.name:
            raise ValueError('received group belongs to another producer')
        verified(directory, manifest)
        remember(writer, manifest)
        group = deepcopy(manifest['group'])
        for shard in group['shards']:
            name = shard['filename']
            source, target = regular(directory / name), writer.output / name
            if target.exists():
                if not regular(target).samefile(source):
                    raise ValueError('unowned assembled output exists')
            else:
                os.link(source, target)
            shard['receipt'] = rebound(writer, manifest, shard, target)
            atomic_json(str(target) + '.receipt.json', shard['receipt'])
        old = writer.state['groups'].get(directory.name)
        if old is not None and old != group:
            raise ValueError('existing assembled writer group differs')
        writer.state['groups'][directory.name] = group
    atomic_json(writer.state_path, writer.state)


def _restore_groups(writer, *, remote_checkout, remote_root):
    groups = writer.state['groups']
    missing = 0
    for group in groups.values():
        for shard in group['shards']:
            target = writer.output / shard['filename']
            partial = target.with_suffix('.restore-partial')
            if partial.exists():
                regular(partial).unlink()
            if not target.exists():
                missing += shard['receipt']['file_identity']['bytes']
    if shutil.disk_usage(writer.output).free < missing:
        raise ValueError('insufficient capacity to restore the complete package')
    for label in sorted(groups):
        manifest = producer_manifest(writer, label, remote_checkout, remote_root)
        group = manifest['group']
        updated = deepcopy(group)
        absent = {}
        for shard in updated['shards']:
            target = writer.output / shard['filename']
            if not target.exists():
                absent[shard['filename']] = shard
                continue
            sidecar = json.loads(regular(str(target) + '.receipt.json').read_bytes())
            if sidecar != rebound(writer, manifest, shard, regular(target)):
                raise ValueError('existing local shard differs from the expected restore receipt')
            shard['receipt'] = sidecar
        if absent:
            with remote('fetch', remote_checkout, remote_root) as (stream, reply):
                seal = digest(manifest)
                send(stream, dict(run=digest(manifest['identity']), label=label, seal=seal, files=list(absent)))
                stream.close()
                if read(reply) != {'seal': seal}:
                    raise ValueError('remote restore seal differs')
                for name, shard in absent.items():
                    target = writer.output / name
                    temp = target.with_suffix('.restore-partial')
                    if temp.exists():
                        regular(temp).unlink()
                    copy_shard(reply, temp, shard, group)
                    shard['receipt'] = rebound(writer, manifest, shard, temp)
                    # Record the verified inode before installing it. After interruption
                    # an installed file always has its matching receipt.
                    atomic_json(str(target) + '.receipt.json', shard['receipt'])
                    os.link(temp, target)
                    temp.unlink()
                    fsync_directory(writer.output)
        groups[label] = updated
    atomic_json(writer.state_path, writer.state)


def restore_groups(writer, *, remote_checkout, remote_root):
    """On MaxQ, recover retired shards after freeing activation banks, before finalization."""
    with (writer.output / '.restore.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _restore_groups(writer, remote_checkout=remote_checkout, remote_root=remote_root)


def clean_groups(root, publication, handoff):
    """Retire matching private transfer payloads. Keep the per-group receipts and manifests."""
    identity = {k: publication[k] for k in ('repo_id', 'revision', 'manifest_sha256')}
    if (publication.get('schema') != 'cuteafd-ergo-publication-complete-v1'
            or publication.get('status') != 'passed' or identity['repo_id'] != TARGET_REPO
            or not re.fullmatch('[a-f0-9]{40,64}', identity['revision'])
            or manifest_digest(publication['files']) != identity['manifest_sha256']
            or handoff.get('schema') != 'cuteafd-ergo-handoff-complete-v2' or handoff.get('status') != 'passed'
            or handoff.get('identity') != identity or handoff.get('one_fabric_copy_per_file') is not True):
        raise ValueError('matching Ergo publication and verified placement required for scratch retirement')
    run = private(private(root) / digest(publication['identity']))
    directories = sorted(d for d in run.iterdir() if re.fullmatch(LABEL, d.name))
    inherited = {}
    if 'continuation' in publication['identity']:
        if publication['identity']['continuation'] != CONTINUATION:
            raise ValueError('unrecognized continuation at retirement')
        inherited = receiver_prefix(root)
        directories += [root / PARENT_WRITER / k for k in sorted(inherited)]
    if digest(publication['identity']) == PARENT_WRITER:
        raise ValueError('original Ergo prefix is immutable')
    weights = {n: r for n, r in publication['files'].items() if n.endswith('.safetensors')}
    seen = set()
    pending = []
    for directory in directories:
        manifest = json.loads(regular(directory / 'group.json').read_bytes())
        validate_manifest(manifest)
        owned = directory.parent == run
        if ((manifest['identity'] != publication['identity'] if owned else digest(manifest) != inherited[directory.name])
                or manifest['label'] != directory.name):
            raise ValueError('unowned group in transfer staging')
        ack = json.loads(regular(directory / 'ack.json').read_bytes())
        if ack['manifest'] != digest(manifest):
            raise ValueError('transfer receipt differs')
        for shard in manifest['group']['shards']:
            name, receipt = shard['filename'], shard['receipt']
            row = weights.get(name)
            if (row is None or name in seen or row['hub_oid'] != receipt['sha256'] or row['sha256'] != receipt['sha256']
                    or row['bytes'] != receipt['file_identity']['bytes']):
                raise ValueError('transfer payload differs from published weight')
            seen.add(name)
            if owned:
                pending.append((directory / name, ack['files'][name]))
    if not seen or seen != weights.keys():
        raise ValueError('staged and published weight inventories differ')
    marker = run / 'retirement.json'
    if marker.exists():
        if json.loads(regular(marker).read_bytes()) != identity:
            raise ValueError('retirement belongs to another publication')
    else:
        for path, expected in pending:
            if file_identity(regular(path)) != expected:
                raise ValueError('staged payload changed before retirement')
        atomic_json(marker, identity)
    for path, expected in pending:
        if path.exists():
            if file_identity(regular(path)) != expected:
                raise ValueError('refusing to retire replaced payload')
            path.unlink()
    for directory in directories:
        if directory.parent == run:
            fsync_directory(directory)
    return identity


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('receive', 'fetch', 'cleanup', 'prefix'))
    parser.add_argument('root', type=Path)
    parser.add_argument('--publication', type=Path)
    parser.add_argument('--handoff', type=Path)
    args = parser.parse_args()
    if args.action == 'prefix':
        send(sys.stdout.buffer, receiver_prefix(args.root))
    elif args.action == 'cleanup':
        if not args.publication or not args.handoff:
            parser.error('cleanup requires --publication and --handoff')
        print(json.dumps(clean_groups(args.root, json.loads(regular(args.publication).read_bytes()),
                                      json.loads(regular(args.handoff).read_bytes()))))
    else:
        (receive if args.action == 'receive' else fetch)(args.root, sys.stdin.buffer, sys.stdout.buffer)
