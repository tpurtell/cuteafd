"""Explicit post-publication ownership transfer; never downloads checkpoint files.

Stage verified local files as hard links, import offline without copying, verify
all snapshot hashes and readiness, then separately authorize owned-tree cleanup.
Inherited files use supported metadata-only hard links entirely inside SparkNest;
parent and destination Hub OIDs and sizes must agree before linking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import shlex
import stat
import subprocess
import socket
import tempfile
import time
import tomllib


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_json(path, value):
    """Durably replace ``path`` with compact, key-sorted JSON and a trailing newline."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".json-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as file:
            file.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load(path):
    return json.loads(Path(path).read_text())


def contained(path, root):
    return path == root or root in path.parents


def relative(name):
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ('.', '..') for p in path.parts):
        raise ValueError('invalid published relative path: ' + name)
    return path


def verified_inputs(packet_path, audit_path):
    packet, audit = load(packet_path), load(audit_path)
    if (audit['packet_sha256'] != sha256_file(packet_path)
            or audit['repo_id'] != packet['repo_id']
            or audit['status'] != 'anonymous-exact-tree-sizes-and-payload-identities-verified'):
        raise ValueError('publication audit does not match approved packet')
    files = packet['new_files'] | packet['copy_files']
    if files.keys() != audit['files'].keys():
        raise ValueError('published inventory differs')
    for name, row in files.items():
        relative(name)
        remote = audit['files'][name]
        if name != '.gitattributes' and (remote['bytes'], remote['sha256']) != (row['bytes'], row['sha256']):
            raise ValueError('published file differs: ' + name)
    commit = audit['commit']
    if len(commit) != 40 or any(c not in '0123456789abcdef' for c in commit):
        raise ValueError('immutable published commit required')
    if len(packet['repo_id'].split('/')) != 2 or any(not p or p in ('.', '..') or '\\' in p for p in packet['repo_id'].split('/')):
        raise ValueError('invalid repo id')
    return packet, audit


def stage(package, destination, packet_path, audit_path, attributes, receipt_path, sources=None, inherited=None):
    """Preflight every file before creating any link; no EXDEV copy fallback."""
    package, destination = Path(package).resolve(), Path(destination).absolute()
    receipt_path = Path(receipt_path).absolute()
    packet, audit = verified_inputs(packet_path, audit_path)
    if contained(destination, package) or contained(package, destination) or contained(receipt_path, destination):
        raise ValueError('package, stage and receipts must be disjoint')
    if destination.exists():
        raise FileExistsError(destination)
    sources = sources or {}
    if not sources.keys() <= audit['files'].keys():
        raise ValueError('source override not published')
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    device = parent.stat().st_dev
    inherited = inherited or {}
    if not inherited.keys() <= packet['copies'].keys():
        raise ValueError('inherited alias must be an approved server copy')
    rows, blobs = {}, {}
    for name, remote in sorted(audit['files'].items()):
        if name in inherited:
            alias = inherited[name]
            if alias['bytes'] != remote['bytes'] or alias['sha256'] != remote['sha256']:
                raise ValueError('inherited alias proof differs: ' + name)
            rows[name] = dict(alias, inherited=True)
            continue
        source = Path(attributes if name == '.gitattributes' else sources.get(name, package / name)).resolve(strict=True)
        md = source.stat()
        if not stat.S_ISREG(md.st_mode) or md.st_dev != device:
            raise ValueError('source not on staging filesystem; no copying: ' + str(source))
        if md.st_size != remote['bytes'] or sha256_file(source) != remote['sha256']:
            raise ValueError('source differs from published file: ' + name)
        if name == '.gitattributes' or remote['storage'] != 'lfs':
            h = hashlib.sha1(f'blob {md.st_size}\0'.encode())
            with source.open('rb') as stream:
                while chunk := stream.read(4 << 20):
                    h.update(chunk)
            oid = h.hexdigest()
            if remote.get('git_blob', oid) != oid:
                raise ValueError('published git OID differs: ' + name)
        else:
            oid = remote['sha256']
        rows[name] = dict(source=str(source), oid=oid, bytes=md.st_size, sha256=remote['sha256'],
                          device=md.st_dev, inode=md.st_ino, mtime_ns=md.st_mtime_ns)
        blobs.setdefault(oid, source)
    # Equal content may come from distinct inodes; the cache stores one backing per OID.
    canonical_metadata = {}
    for row in rows.values():
        if not row.get('inherited'):
            canonical_metadata.setdefault(row['oid'], {k: row[k] for k in ('source', 'device', 'inode', 'mtime_ns')})
    for name, row in rows.items():
        if row.get('inherited'):
            continue
        source = Path(row['source'])
        md = source.stat()
        if (md.st_dev, md.st_ino, md.st_size, md.st_mtime_ns) != (row['device'], row['inode'], row['bytes'], row['mtime_ns']):
            raise ValueError('source changed before staging: ' + name)
        row.update(canonical_metadata[row['oid']], validated_source=str(source))
    repo = destination / ('models--' + packet['repo_id'].replace('/', '--'))
    (repo / 'blobs').mkdir(parents=True)
    snapshot = repo / 'snapshots' / audit['commit']
    snapshot.mkdir(parents=True)
    for oid, source in blobs.items():
        os.link(source, repo / 'blobs' / oid)
    for name, row in rows.items():
        if row.get('inherited'):
            continue
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(os.path.relpath(repo / 'blobs' / row['oid'], path.parent))
        md = path.stat()
        if (md.st_dev, md.st_ino, md.st_mtime_ns) != (row['device'], row['inode'], row['mtime_ns']):
            raise ValueError('source changed during staging: ' + name)
    (repo / 'refs').mkdir()
    (repo / 'refs/main').write_text(audit['commit'])
    receipt = dict(schema='cuteafd-postpublish-stage-v1', status='hardlinks-staged',
        repo_id=packet['repo_id'], commit=audit['commit'], repo=str(repo), package=str(package),
        packet_sha256=sha256_file(packet_path), audit_sha256=sha256_file(audit_path),
        files=rows, copied_bytes=0, fetched_bytes=0)
    atomic_json(receipt_path, receipt)
    return receipt


def inherited_proofs(packet_path, audit_path, hub):
    """Prove server-copy identities from both pinned Hub listings, no payload IO."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_api import RepoFile
    packet, audit = verified_inputs(packet_path, audit_path)
    api = HfApi(token=False)
    trees = {}
    for repo, revision in ((packet['parent_repo'], packet['parent_revision']), (packet['repo_id'], audit['commit'])):
        trees[repo] = {v.path: v for v in api.list_repo_tree(repo, revision=revision, recursive=True) if isinstance(v, RepoFile)}
    parent = Path(hub).resolve() / ('models--' + packet['parent_repo'].replace('/', '--')) / 'snapshots' / packet['parent_revision']
    proofs = {}
    for name, source in packet['copies'].items():
        relative(source)
        a, b = trees[packet['parent_repo']][source], trees[packet['repo_id']][name]
        oid = a.lfs.sha256 if a.lfs else a.blob_id
        other = b.lfs.sha256 if b.lfs else b.blob_id
        expected = audit['files'][name]
        if a.size != b.size or a.size != expected['bytes'] or oid != other:
            raise ValueError('pinned parent/destination OIDs differ: ' + name)
        if (a.lfs and oid != expected['sha256']) or (not a.lfs and oid != expected['git_blob']):
            raise ValueError('Hub identity differs from anonymous audit: ' + name)
        path = parent / source
        if path.stat().st_size != a.size:
            raise ValueError('parent snapshot size differs: ' + name)
        proofs[name] = dict(source=str(path), oid=oid, bytes=a.size, sha256=expected['sha256'],
            parent_repo=packet['parent_repo'], parent_revision=packet['parent_revision'])
    return proofs


def alias_inherited(stage_receipt, hub, receipt_path, *, limit=None):
    """Supported link(2) within the mount: same inode, replicas and payload."""
    staged = load(stage_receipt)
    hub = Path(hub).resolve()
    repo = hub / ('models--' + staged['repo_id'].replace('/', '--'))
    snapshot = repo / 'snapshots' / staged['commit']
    rows = [(n, r) for n, r in staged['files'].items() if r.get('inherited')]
    if limit is not None:
        rows = rows[:limit]
    done = {}
    (repo / 'blobs').mkdir(parents=True, exist_ok=True)
    for name, row in rows:
        source = Path(row['source'])
        if not contained(source.resolve(), hub):
            raise ValueError('alias source outside SparkNest hub')
        blob = repo / 'blobs' / row['oid']
        before = source.stat()
        if before.st_size != row['bytes']:
            raise ValueError('alias source size differs')
        if blob.exists():
            md = blob.stat()
            if (md.st_dev, md.st_ino) != (before.st_dev, before.st_ino):
                raise ValueError('existing blob is not metadata alias: ' + name)
        else:
            os.link(source, blob, follow_symlinks=True)
        md = blob.stat()
        if (md.st_dev, md.st_ino) != (before.st_dev, before.st_ino) or md.st_nlink < 2:
            raise ValueError('metadata hardlink identity not preserved')
        target = snapshot / name
        target.parent.mkdir(parents=True, exist_ok=True)
        link = os.path.relpath(blob, target.parent)
        if target.is_symlink():
            if os.readlink(target) != link:
                raise ValueError('existing snapshot alias differs')
        elif target.exists():
            raise FileExistsError(target)
        else:
            target.symlink_to(link)
        done[name] = dict(inode=md.st_ino, nlink=md.st_nlink, device=md.st_dev, source=row['source'], blob=str(blob))
        atomic_json(receipt_path, dict(status='metadata-aliases-created', files=done, copied_bytes=0, fetched_bytes=0))
    return dict(status='metadata-aliases-created', files=done, copied_bytes=0, fetched_bytes=0)


def import_staged(stage_receipt, receipt_path, *, nest='nest'):
    staged = load(stage_receipt)
    if staged['status'] != 'hardlinks-staged':
        raise ValueError('completed staging receipt required')
    if Path(receipt_path).exists():
        raise FileExistsError(receipt_path)
    for name, row in staged['files'].items():
        if row.get('inherited'):
            continue
        path = Path(staged['repo']) / 'snapshots' / staged['commit'] / name
        md = path.stat()
        if (md.st_dev, md.st_ino, md.st_size, md.st_mtime_ns) != (row['device'], row['inode'], row['bytes'], row['mtime_ns']):
            raise ValueError('staged file changed: ' + name)
    command = [nest, 'hf', 'import', staged['repo'], '--offline', '--no-copy', '--json']
    start = subprocess.run(command, capture_output=True, text=True, check=True, timeout=120)
    job = json.loads(start.stdout)['job']
    # Keep one bounded blocking CLI wait, not an agent-side polling loop.
    result = subprocess.run([nest, 'jobs', str(job), '--wait', '--json'], capture_output=True,
                            text=True, check=True, timeout=7200)
    raw = json.loads(result.stdout)
    progress, terminal = raw['import'], raw['job']
    receipt = dict(schema='cuteafd-postpublish-import-v1', command=command, job=job,
        stage_sha256=sha256_file(stage_receipt), result=raw, copied_bytes=progress['copied_bytes'], fetched_bytes=0)
    atomic_json(receipt_path, receipt)
    if (terminal.get('error') or terminal.get('cancelled') or not terminal['finished']
            or progress['errors'] or progress.get('cancelled') or progress['copied_bytes'] != 0):
        raise ValueError('offline no-copy import did not complete cleanly; inspect receipt')
    receipt['status'] = 'offline-no-copy-imported'
    atomic_json(receipt_path, receipt)
    return receipt


# Verification receipts that authorize cleanup: every imported file's size and sha256 proven, with the
# loader's readiness plan ('...-and-readiness-verified') or without it (the loader is not required).
HASHES_VERIFIED = 'imported-hashes-verified'
READINESS_VERIFIED = 'imported-hashes-and-readiness-verified'
VERIFIED = (HASHES_VERIFIED, READINESS_VERIFIED)


def verified_loader(verified):
    """The loader state of a verification receipt that authorizes cleanup: 'passed' or 'not run'."""
    status = verified.get('status')
    loader = verified.get('loader', 'passed' if status == READINESS_VERIFIED else None)
    if (status, loader) not in ((READINESS_VERIFIED, 'passed'), (HASHES_VERIFIED, 'not run')):
        raise ValueError('verified imported snapshot required before cleanup')
    return loader


def verify(stage_receipt, import_receipt, hub, planner=None, programs=None, v4=None, receipt_path=None,
           coordinator_weight_budget_gib=None):
    """Every imported snapshot file against the staged size and sha256, then, when a planner is given,
    the loader's readiness plan on every view. The loader is optional: without a planner the receipt
    says 'imported-hashes-verified' with loader 'not run'. A planner that was run must pass."""
    if receipt_path is None:
        raise ValueError('a verification receipt path is required')
    if planner is not None and (programs is None or v4 is None):
        raise ValueError('the readiness plan needs --programs and --v4 with --planner')
    staged, imported = load(stage_receipt), load(import_receipt)
    if imported.get('status') != 'offline-no-copy-imported' or imported['stage_sha256'] != sha256_file(stage_receipt):
        raise ValueError('matching completed no-copy import required')
    hub = Path(hub).resolve()
    repo = hub / ('models--' + staged['repo_id'].replace('/', '--'))
    snapshot = repo / 'snapshots' / staged['commit']
    actual = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob('*') if p.is_file()}
    if actual != staged['files'].keys():
        raise ValueError('imported snapshot file inventory differs')
    for name, row in staged['files'].items():
        path = snapshot / name
        if path.stat().st_size != row['bytes'] or sha256_file(path) != row['sha256']:
            raise ValueError('imported snapshot differs: ' + name)
    views = ['original', 'k8-compact', 'k6-compact'] if (snapshot / 'cuteafd-mc.json').exists() else [None]
    if planner is None:
        views = []
    env = dict(os.environ, HF_HOME=str(hub.parent), CUTEAFD_DEPLOYMENT_TEST_PROGRAMS=str(programs),
               CUTEAFD_V4_PLACEMENT_INPUTS=str(v4))
    plans = {}
    for view in views:
        command = [str(planner), 'plan', staged['repo_id'], '--revision', staged['commit'],
            '--hf-home', str(hub.parent), '--layout', '--rtx', '2', '--spark-ranks', '6',
            '--workspace-manifest', str(programs), '--json', '--require-ready']
        if view:
            command += ['--core-view', view]
        if coordinator_weight_budget_gib is not None:
            command += ['--coordinator-weight-budget-gib', str(coordinator_weight_budget_gib)]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600, env=env)
        plan = dict(command=command, exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr)
        plans[view or 'native'] = plan
        atomic_json(receipt_path, dict(status='verification-running', plans=plans))
        if result.returncode:
            raise ValueError('normal HF_HOME readiness failed; inspect receipt')
        parsed = json.loads(result.stdout)
        if (not parsed['fits'] or parsed['config_error'] or parsed['missing_shards']
                or parsed['numerics_deviations'] or parsed.get('hints')):
            raise ValueError('imported checkpoint not ready')
    receipt = dict(schema='cuteafd-postpublish-verify-v1',
        status=HASHES_VERIFIED if planner is None else READINESS_VERIFIED,
        loader='not run' if planner is None else 'passed',
        stage_sha256=sha256_file(stage_receipt), import_sha256=sha256_file(import_receipt),
        repo_id=staged['repo_id'], commit=staged['commit'], snapshot=str(snapshot),
        verified_files=len(actual), plans=plans, copied_bytes=0, fetched_bytes=0)
    atomic_json(receipt_path, receipt)
    return receipt


def dependency_check(roots, inventory, receipt_path=None):
    """Check explicitly inventoried remaining packet scripts/plans on their hosts."""
    roots = sorted(str(Path(p).absolute()) for p in roots)
    if not inventory or not all(paths for paths in inventory.values()):
        raise ValueError('nonempty dependency input inventory required')
    checks = []
    for host, paths in sorted(inventory.items()):
        for path in sorted(paths):
            if not Path(path).is_absolute():
                raise ValueError('absolute dependency input path required')
            if host == socket.gethostname():
                raw = Path(path).read_bytes()
            else:
                command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host,
                           'python3 -I -c ' + shlex.quote(
                               'import pathlib,sys;sys.stdout.buffer.write(pathlib.Path(sys.argv[1]).read_bytes())')
                           + ' ' + shlex.quote(path)]
                raw = subprocess.run(command, capture_output=True, check=True, timeout=120).stdout
            text = raw.decode('utf-8')
            if any(root in text for root in roots):
                raise ValueError('remaining dependency references cleanup root: ' + host + ':' + path)
            checks.append(dict(host=host, path=path, sha256=hashlib.sha256(raw).hexdigest()))
    result = dict(schema='cuteafd-postpublish-dependencies-v1', status='no-cleanup-root-references',
                  cleanup_host=socket.gethostname(), roots=roots, inventory=inventory,
                  checks=checks, checked_at=time.time())
    if receipt_path is not None:
        atomic_json(receipt_path, result)
    return result


SPARKNEST_HUB = Path('/mnt/sparknest/hf-home/hub')


def check_dependency_receipt(roots, dependency_receipt):
    dependencies = load(dependency_receipt)
    if (dependencies.get('schema') != 'cuteafd-postpublish-dependencies-v1'
            or dependencies.get('status') != 'no-cleanup-root-references'
            or dependencies.get('cleanup_host') != socket.gethostname()
            or dependencies.get('roots') != sorted(map(str, roots))
            or not 0 <= time.time() - dependencies.get('checked_at', 0) <= 3600
            or any(contained(Path(dependency_receipt).resolve(), root) for root in roots)):
        raise ValueError('matching fresh dependency-check receipt required before cleanup')
    current = dependency_check(roots, dependencies['inventory'])
    if current['checks'] != dependencies['checks']:
        raise ValueError('dependency input changed since preflight')


def check_processes(roots, package_inodes=()):
    # Preserve the existing visible-proc guard; inspect each visible source
    # independently so inaccessible maps cannot hide readable FDs. Ptrace
    # restrictions may hide unrelated processes even with the same UID.
    inaccessible = set()
    # Shell/systemd wrappers may contain the exact invocation in their argv.
    # Exempt ancestor command lines only, never their cwd, mappings or FDs.
    wrappers = {str(os.getpid())}
    if package_inodes:
        pid = os.getppid()
        while pid > 0 and str(pid) not in wrappers:
            wrappers.add(str(pid))
            try:
                status = Path(f'/proc/{pid}/status').read_text().splitlines()
                pid = int(next(line.split()[1] for line in status if line.startswith('PPid:')))
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                break
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        if package_inodes:
            try:
                cmdline = (proc / 'cmdline').read_bytes()
            except PermissionError:
                inaccessible.add(proc.name)
            except (FileNotFoundError, ProcessLookupError):
                continue
            else:
                if proc.name not in wrappers and any(os.fsencode(root) in cmdline for root in roots):
                    raise ValueError('process ' + proc.name + ' command references cleanup root')
        try:
            fds = list((proc / 'fd').iterdir())
        except PermissionError:
            inaccessible.add(proc.name)
            fds = []
        except (FileNotFoundError, ProcessLookupError):
            continue
        for entry in [proc / 'cwd', proc / 'exe'] + fds:
            try:
                target = entry.resolve()
                if any(contained(target, root) for root in roots):
                    raise ValueError('process ' + proc.name + ' still references cleanup root')
            except PermissionError:
                inaccessible.add(proc.name)
            except (FileNotFoundError, ProcessLookupError):
                pass
            if package_inodes:
                try:
                    md = entry.stat()
                except PermissionError:
                    inaccessible.add(proc.name)
                except (FileNotFoundError, ProcessLookupError):
                    pass
                else:
                    if (md.st_dev, md.st_ino) in package_inodes:
                        raise ValueError('process ' + proc.name + ' still holds package inode')
        try:
            maps = (proc / 'maps').read_text().splitlines()
        except PermissionError:
            inaccessible.add(proc.name)
            continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        for line in maps:
            fields = line.split(None, 5)
            if len(fields) == 6 and fields[5].startswith('/') and any(contained(Path(fields[5]), root) for root in roots):
                raise ValueError('process ' + proc.name + ' still references cleanup root')
            if package_inodes and len(fields) >= 5 and fields[4] != '0':
                major, minor = fields[3].split(':')
                if (os.makedev(int(major, 16), int(minor, 16)), int(fields[4])) in package_inodes:
                    raise ValueError('process ' + proc.name + ' still maps package inode')
    return len(inaccessible)


def current_jobs():
    # The remote worker (e.g. maxq) does not own the coordinator's SQLite DB.
    # Obtain a current inventory from the configured coordinator via its normal
    # CLI, never from a stale local DB copy. Keep command details out of receipts.
    repo = Path.home() / 'Developer/cuteafd'
    coordinator = tomllib.loads((Path(__file__).resolve().parents[1] / 'peerswarm.toml').read_text())['project']['coordinator_host']
    command = [str(repo / 'peerswarm/target/release/peerswarm'), '--root', str(repo), 'job', 'list', '--json']
    if coordinator != socket.gethostname():
        command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', coordinator, shlex.join(command)]
    raw = subprocess.run(command, capture_output=True, check=True, timeout=120).stdout
    jobs = json.loads(raw)
    # Current CLI caps the result at 100. Refuse a possibly truncated inventory.
    if not isinstance(jobs, list) or len(jobs) >= 100:
        raise ValueError('complete active job inventory required')
    return jobs


def check_jobs(root, scratch):
    prefixes = [str(p) for p in (root, *root.parents) if p != scratch and contained(p, scratch)]
    for row in current_jobs():
        if row['status'] not in ('running', 'staging', 'dispatching'):
            raise ValueError('unexpected status in active job inventory')
        if (str(row['id']) == os.environ.get('PEERSWARM_JOB_ID')
                and row['unit_name'] == os.environ.get('PEERSWARM_JOB_UNIT')):
            continue  # This cleanup's own durable job necessarily names its root.
        if any(prefix in (row.get(field) or '') for prefix in prefixes
               for field in ('command', 'workdir', 'brief_path', 'log_path', 'exit_file')):
            raise ValueError(f"active job {row['id']} references cleanup package or run root")


def canonical_proof(path, root):
    path = Path(path).absolute()
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode) or contained(path, root):
        raise ValueError('cleanup proof must be a canonical file outside the package: ' + str(path))
    raw = path.read_bytes()
    return path, json.loads(raw), hashlib.sha256(raw).hexdigest()


def regular_inventory(root, *, snapshot=False):
    if not root.is_dir() or root.resolve(strict=True) != root or root.is_mount():
        raise ValueError('cleanup directory is missing, mounted or not canonical: ' + str(root))
    files, directories = {}, set()
    root_device = root.stat().st_dev

    def raise_walk_error(error):
        raise error

    for base, dirs, names in os.walk(root, followlinks=False, onerror=raise_walk_error):
        for name in dirs + names:
            path = Path(base) / name
            md = path.lstat()
            if stat.S_ISDIR(md.st_mode):
                if path.is_mount() or md.st_dev != root_device:
                    raise ValueError('unexpected mount in cleanup inventory: ' + str(path))
                directories.add(path)
                continue
            if md.st_dev != root_device or (not stat.S_ISREG(md.st_mode)
                    and not (snapshot and path.is_symlink() and path.is_file())):
                raise ValueError('unexpected symlink or special file in cleanup inventory: ' + str(path))
            files[path.relative_to(root).as_posix()] = path
    required_dirs = {parent for path in files.values() for parent in path.parents
                     if parent != root and contained(parent, root)}
    if directories != required_dirs:
        raise ValueError('unexpected empty directory in cleanup inventory')
    return files


def file_state(path):
    md = path.stat()
    if not stat.S_ISREG(md.st_mode):
        raise ValueError('package proof must name a regular file: ' + str(path))
    return md.st_dev, md.st_ino, md.st_size, md.st_mtime_ns, md.st_ctime_ns, md.st_nlink


def scratch_package_cleanup(root, scratch, verify_receipt, receipt_path, protected, dependency_receipt,
                            stage_receipt, import_receipt, packet, audit, *, dry_run):
    """Only unlink the precise published MCQ package, never a whole scratch run.

    Proof receipts must remain outside it. Exact inventory and surviving
    SparkNest inode identity are checked afresh; duplicate-content blobs backed
    by a different inode are not sufficient. Caller must also fence producers
    and supply all their dependency roots/scripts, as for build-root cleanup.
    """
    proofs = {}
    records = {}
    for name, path in (('verification', verify_receipt), ('stage', stage_receipt),
                       ('import', import_receipt), ('packet', packet), ('audit', audit),
                       ('dependency', dependency_receipt)):
        if path is None:
            raise ValueError('scratch cleanup requires stage, import, MCQ packet and audit receipts')
        path, row, sha = canonical_proof(path, root)
        proofs[name] = dict(path=str(path), sha256=sha)
        records[name] = row
    if receipt_path.exists() or receipt_path.is_symlink() or receipt_path.resolve() != receipt_path:
        raise ValueError('scratch cleanup requires a new canonical receipt outside the package')
    verified, staged, imported, pkt, audited = (records[n] for n in ('verification', 'stage', 'import', 'packet', 'audit'))
    if (verified.get('schema') != 'cuteafd-postpublish-verify-v1' or verified.get('status') not in VERIFIED
            or staged.get('schema') != 'cuteafd-postpublish-stage-v1' or staged.get('status') != 'hardlinks-staged'
            or imported.get('schema') != 'cuteafd-postpublish-import-v1' or imported.get('status') != 'offline-no-copy-imported'
            or pkt.get('schema') != 'cuteafd-mcq-postpublish-packet-v1'
            or audited.get('schema') != 'cuteafd-mcq-postpublish-audit-v1'
            or audited.get('token') is not False or pkt.get('copies') or pkt.get('copy_files')
            or any(row.get('copied_bytes') != 0 or row.get('fetched_bytes') != 0 for row in (verified, staged, imported))
            or verified.get('stage_sha256') != proofs['stage']['sha256']
            or imported.get('stage_sha256') != proofs['stage']['sha256']
            or verified.get('import_sha256') != proofs['import']['sha256']
            or staged.get('packet_sha256') != proofs['packet']['sha256']
            or staged.get('audit_sha256') != proofs['audit']['sha256']
            or staged.get('package') != str(root)):
        raise ValueError('scratch cleanup requires exact matching verified MCQ stage/import/package receipts')
    verified_loader(verified)
    terminal, progress = imported['result']['job'], imported['result']['import']
    if (terminal.get('finished') is not True or terminal.get('error') or terminal.get('cancelled')
            or progress.get('errors') or progress.get('cancelled') or progress.get('copied_bytes') != 0):
        raise ValueError('scratch cleanup requires a completed zero-copy import')
    # Existing publication identity rules, then the stricter scratch ownership proof.
    verified_inputs(packet, audit)
    if (staged['repo_id'] != verified['repo_id'] or staged['repo_id'] != pkt['repo_id']
            or staged['commit'] != verified['commit'] or staged['commit'] != audited['commit']
            or staged['commit'] != pkt.get('revision')
            or audited.get('receipt_sha256') != pkt.get('receipt_sha256')
            or set(staged['files']) != set(audited['files'])
            or verified['verified_files'] != len(staged['files'])):
        raise ValueError('scratch cleanup publication identity or inventory differs')
    snapshot = SPARKNEST_HUB / ('models--' + staged['repo_id'].replace('/', '--')) / 'snapshots' / staged['commit']
    if verified['snapshot'] != str(snapshot) or snapshot.resolve(strict=True) != snapshot:
        raise ValueError('scratch cleanup requires the verified SparkNest snapshot')
    files, published = regular_inventory(root), regular_inventory(snapshot, snapshot=True)
    expected = set(staged['files'])
    # The Hub's generated attributes are staged from outside the MCQ package.
    if '.gitattributes' not in expected or set(files) != expected - {'.gitattributes'} or set(published) != expected or not files:
        raise ValueError('scratch package or published snapshot inventory differs')
    witnessed = {}
    inodes = {}
    for name, row in staged['files'].items():
        if (relative(name).as_posix() != name or row.get('inherited')
                or (row['bytes'], row['sha256']) != (audited['files'][name]['bytes'], audited['files'][name]['sha256'])):
            raise ValueError('scratch staged file proof differs: ' + name)
        oid = row['oid']
        if len(oid) not in (40, 64) or any(c not in '0123456789abcdef' for c in oid):
            raise ValueError('invalid staged blob identity: ' + name)
        remote = audited['files'][name]
        if oid != (remote['sha256'] if remote['storage'] == 'lfs' else remote['git_blob']):
            raise ValueError('staged blob differs from publication: ' + name)
        blob = snapshot.parent.parent / 'blobs' / oid
        if blob.resolve(strict=True) != blob or not stat.S_ISREG(blob.lstat().st_mode):
            raise ValueError('SparkNest blob is not a canonical regular file: ' + name)
        state = file_state(blob)
        if file_state(published[name])[:3] != state[:3] or not contained(published[name].resolve(), snapshot.parent.parent):
            raise ValueError('SparkNest snapshot does not retain verified blob: ' + name)
        source = files.get(name, blob)  # attributes: hash the published blob only
        before = file_state(source)
        if (before[:4] != (row['device'], row['inode'], row['bytes'], row['mtime_ns'])
                or before != state or (name in files and (row.get('validated_source') != str(source) or before[-1] < 2))):
            raise ValueError('package file lacks its verified surviving SparkNest hard link: ' + name)
        if sha256_file(source) != row['sha256'] or file_state(source) != before or file_state(blob) != state:
            raise ValueError('package or published payload changed: ' + name)
        if name in files:
            inodes.setdefault(before[:2], []).append(name)
        witnessed[name] = dict(source=source, blob=blob, state=before)
    for names in inodes.values():
        if witnessed[names[0]]['state'][-1] <= len(names):
            raise ValueError('cleanup would remove the last package inode link')

    def recheck():
        if regular_inventory(root) != files or regular_inventory(snapshot, snapshot=True) != published:
            raise ValueError('scratch inventory changed during cleanup preflight')
        for name, witness in witnessed.items():
            if any(file_state(path) != witness['state'] for path in (witness['source'], witness['blob'], published[name])):
                raise ValueError('scratch inode changed during cleanup preflight: ' + name)
        for proof in proofs.values():
            if sha256_file(proof['path']) != proof['sha256']:
                raise ValueError('cleanup proof changed during preflight')
        check_dependency_receipt([root], dependency_receipt)
        check_jobs(root, scratch)
        return check_processes([root], inodes.keys())

    inaccessible = recheck()
    # Evidence files live in the run's postpublish directory and are preserved.
    # No last-link intermediates are eligible under this stricter scratch mode.
    before = shutil.disk_usage(root).free
    intent = dict(schema='cuteafd-postpublish-cleanup-v1', status='cleanup-preflight-verified' if dry_run else 'cleanup-started',
        scope='verified-mcq-package-only', roots=[str(root)], snapshot=str(snapshot), proofs=proofs,
        loader=verified_loader(verified), verification_sha256=proofs['verification']['sha256'], dependency_check_sha256=proofs['dependency']['sha256'],
        protected=list(map(str, protected)), verified_package_files=len(files),
        processes_with_inaccessible_proc_entries=inaccessible,
        process_check_note='Visible /proc checks only; caller must fence all producers and protect dependencies.',
        logical_unlinked_bytes=sum(witnessed[n]['state'][2] for n in files),
        retained_hardlink_payload_bytes=sum(witnessed[names[0]]['state'][2] for names in inodes.values()),
        removed_last_link_intermediate_bytes=0,
        byte_accounting_note='Hard-linked package bytes remain in SparkNest; this is not disk reclamation.', free_before=before)
    atomic_json(receipt_path, intent)
    if dry_run:
        return intent
    # Recheck after the durable intent. No readiness-to-delete assertion is
    # carried forward from an earlier dry run. Producers must stay fenced.
    intent['processes_with_inaccessible_proc_entries'] = recheck()
    shutil.rmtree(root)
    intent.update(status='owned-intermediates-removed', free_after=shutil.disk_usage(scratch).free)
    intent['observed_free_delta_bytes'] = intent['free_after'] - before
    intent['free_delta_note'] = 'Host-wide free-space delta, affected by concurrent work; hardlinks are not reclaimed payload.'
    atomic_json(receipt_path, intent)
    return intent


def cleanup(verify_receipt, roots, receipt_path, protected, dependency_receipt, *,
            stage_receipt=None, import_receipt=None, packet=None, audit=None, dry_run=False, apply=False):
    """Delete explicit build roots, or a receipt-bound MCQ scratch package.

    The scratch mode requires all matching proof receipts and an explicit mode.
    Caller must keep producers fenced and supply every running job's
    source/dependency roots as protected. Build-root logs and JSON evidence are
    preserved outside the removed trees; scratch package bytes survive intact in
    SparkNest. A dry-run receipt is not an authorization for a later unlink.
    """
    verified = load(verify_receipt)
    loader = verified_loader(verified)
    state = Path.home() / 'Developer/cuteafd/peerswarm.state'
    build_root = (state / 'caches/builds').resolve()
    scratch = state / 'work/scratch'
    roots = [Path(p).absolute() for p in roots]
    receipt_path = Path(receipt_path).absolute()
    protected = [Path(p).resolve() for p in protected] + [Path(verified['snapshot']).resolve()]
    scratch_mode = any(contained(root, scratch) for root in roots)
    for root in roots:
        allowed = (contained(root, scratch) and root != scratch and scratch.resolve() == scratch) if scratch_mode else (
            root != build_root and contained(root, build_root))
        if (root.is_symlink() or root.resolve() != root or not allowed
                or contained(receipt_path.resolve(), root) or contained(Path(verify_receipt).resolve(), root)
                or any(contained(p, root) or contained(root, p) for p in protected)):
            raise ValueError('cleanup root is unsafe or protected: ' + str(root))
    if not roots or len(set(roots)) != len(roots) or any(a != b and contained(a, b) for a in roots for b in roots):
        raise ValueError('empty, duplicate or overlapping cleanup roots')
    if apply and dry_run:
        raise ValueError('choose --apply or --dry-run')
    if scratch_mode:
        if len(roots) != 1 or not (dry_run or apply):
            raise ValueError('scratch cleanup needs one registered package root and --dry-run or explicit --apply')
        return scratch_package_cleanup(roots[0], scratch, verify_receipt, receipt_path, protected, dependency_receipt,
                                       stage_receipt, import_receipt, packet, audit, dry_run=dry_run)
    if any(p is not None for p in (stage_receipt, import_receipt, packet, audit)):
        raise ValueError('scratch package receipts are not applicable to build-root cleanup')
    check_dependency_receipt(roots, dependency_receipt)
    check_processes(roots)
    evidence = receipt_path.parent / (receipt_path.stem + '-retained')
    if not dry_run:
        evidence.mkdir(parents=True, exist_ok=False)
    before = shutil.disk_usage(build_root).free
    logical = 0
    inodes = {}
    for i, root in enumerate(roots):
        for path in root.rglob('*'):
            if path.is_symlink() or not path.is_file():
                continue
            md = path.stat()
            logical += md.st_size
            key = (md.st_dev, md.st_ino)
            entry = inodes.setdefault(key, dict(bytes=md.st_size, nlink=md.st_nlink, removed_links=0))
            entry['removed_links'] += 1
            if not dry_run and path.suffix in ('.json', '.jsonl', '.log', '.stderr', '.txt', '.py', '.sh'):
                dest = evidence / str(i) / path.relative_to(root)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, dest)
    intent = dict(schema='cuteafd-postpublish-cleanup-v1', status='cleanup-preflight-verified' if dry_run else 'cleanup-started',
        loader=loader, verification_sha256=sha256_file(verify_receipt), dependency_check_sha256=sha256_file(dependency_receipt),
        roots=list(map(str, roots)),
        protected=list(map(str, protected)), retained=None if dry_run else str(evidence), logical_unlinked_bytes=logical,
        retained_hardlink_payload_bytes=sum(r['bytes'] for r in inodes.values() if r['nlink'] > r['removed_links']),
        removed_last_link_intermediate_bytes=sum(r['bytes'] for r in inodes.values() if r['nlink'] == r['removed_links']),
        byte_accounting_note='Unique inode sizes; external hardlinks retain payload, last-link bytes are not a physical reclaim measurement.',
        free_before=before)
    atomic_json(receipt_path, intent)
    if dry_run:
        return intent
    for root in roots:
        shutil.rmtree(root)
    intent.update(status='owned-intermediates-removed', free_after=shutil.disk_usage(build_root).free)
    intent['observed_free_delta_bytes'] = intent['free_after'] - before
    intent['free_delta_note'] = 'Host-wide free-space delta, affected by concurrent work; hardlinks are not reclaimed payload.'
    atomic_json(receipt_path, intent)
    return intent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    s = commands.add_parser('stage')
    for key in ('package', 'destination', 'packet', 'audit', 'attributes', 'receipt'):
        s.add_argument('--' + key, type=Path, required=True)
    s.add_argument('--sources', type=Path)
    s.add_argument('--inherited', type=Path)
    a = commands.add_parser('alias')
    for key in ('stage-receipt', 'hub', 'receipt'):
        a.add_argument('--' + key, type=Path, required=True)
    a.add_argument('--limit', type=int)
    p = commands.add_parser('prove-inherited')
    for key in ('packet', 'audit', 'hub', 'receipt'):
        p.add_argument('--' + key, type=Path, required=True)
    i = commands.add_parser('import')
    i.add_argument('--stage-receipt', type=Path, required=True)
    i.add_argument('--receipt', type=Path, required=True)
    i.add_argument('--nest', default='nest', help='Installed nest executable (absolute path for service environments)')
    v = commands.add_parser('verify')
    for key in ('stage-receipt', 'import-receipt', 'hub', 'receipt'):
        v.add_argument('--' + key, type=Path, required=True)
    for key in ('planner', 'programs', 'v4'):
        v.add_argument('--' + key, type=Path,
                       help='Optional loader readiness plan (all three together); without them only the hashes are verified')
    v.add_argument('--coordinator-weight-budget-gib', type=float,
                   help='Explicit weights-only cap used by the qualified readiness plan')
    d = commands.add_parser('check-dependencies')
    d.add_argument('--inventory', type=Path, required=True)
    d.add_argument('--root', type=Path, action='append', required=True)
    d.add_argument('--receipt', type=Path, required=True)
    c = commands.add_parser('cleanup')
    for key in ('verify-receipt', 'receipt', 'dependency-receipt'):
        c.add_argument('--' + key, type=Path, required=True)
    c.add_argument('--root', type=Path, action='append', required=True)
    c.add_argument('--protected', type=Path, action='append', required=True)
    for key in ('stage-receipt', 'import-receipt', 'packet', 'audit'):
        c.add_argument('--' + key, type=Path, help='Exact bound MCQ proof input, required for work/scratch package cleanup')
    mode = c.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Validate and write a receipt without unlinking')
    mode.add_argument('--apply', action='store_true', help='Explicit authorization mode required for scratch package unlink')
    args = vars(parser.parse_args())
    action = args.pop('action')
    args['receipt_path'] = args.pop('receipt')
    if action in ('stage', 'prove-inherited'):
        args['packet_path'], args['audit_path'] = args.pop('packet'), args.pop('audit')
    if action == 'prove-inherited':
        receipt = args.pop('receipt_path')
        result = inherited_proofs(**args)
        atomic_json(receipt, result)
        print(json.dumps(dict(status='pinned-Hub-copy-identities-proven', files=len(result))))
        return
    if action == 'stage':
        args['sources'] = load(args['sources']) if args['sources'] else None
        args['inherited'] = load(args['inherited']) if args['inherited'] else None
    if action in ('cleanup', 'check-dependencies'):
        args['roots'] = args.pop('root')
    if action == 'check-dependencies':
        args['inventory'] = load(args['inventory'])
    result = {'stage': stage, 'alias': alias_inherited, 'import': import_staged, 'verify': verify,
              'check-dependencies': dependency_check, 'cleanup': cleanup}[action](**args)
    print(json.dumps({k: v for k, v in result.items() if k not in ('files', 'plans', 'result')}, sort_keys=True))


if __name__ == '__main__':
    main()
