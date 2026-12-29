"""Bound kache v3 packs, manifests and abandoned staging files. Expiry is a recoverable miss."""
from contextlib import ExitStack
import os
from pathlib import Path
import re
import stat
import time


MOUNT = Path('/mnt/sparknest')


def plan(cap_bytes, mount=MOUNT, *, created=None):
    # Replay the reviewed age boundary even if an object has since turned 24h old.
    if created is None:
        created = int(time.time())
    if type(cap_bytes) is not int or cap_bytes <= 0:
        raise ValueError('expected a positive integer cap')
    if not os.path.ismount(mount):
        raise ValueError(f'SparkNest not mounted at {mount}')
    cache = mount / 'build-cache/kache'
    root = cache / 'artifacts/aarch64/v3'
    device = mount.stat().st_dev

    def directory(path):
        info = path.lstat()
        if info.st_dev != device:
            raise ValueError(f'cache directory crosses mount boundary: {path}')
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f'indirect cache directory: {path}')
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f'expected a cache directory, found non-directory: {path}')

    current = mount
    for part in root.relative_to(mount).parts:
        current /= part
        try:
            directory(current)
        except FileNotFoundError:
            # A killed first publisher may leave only the staging directory.
            if current == cache or cache not in current.parents:
                raise
            break

    # Group orphaned objects too. Use the newest timestamp in each pair to
    # protect a recent publication even when its counterpart is much older.
    entries = {}
    for kind, suffix in [('manifests', '.json'), ('packs', '.tar.zst')]:
        folder = root / kind
        try:
            directory(folder)
        except FileNotFoundError:
            continue
        for crate in folder.iterdir():
            directory(crate)
            for obj in crate.iterdir():
                key = obj.name.removesuffix(suffix)
                if key == obj.name or not re.fullmatch('[0-9a-f]{64}', key):
                    raise ValueError(f'unrecognized kache object: {obj}')
                info = obj.lstat()
                if info.st_dev != device or not stat.S_ISREG(info.st_mode):
                    raise ValueError(f'indirect cache object: {obj}')
                entry = entries.setdefault((crate.name, key), {'mtime': 0, 'bytes': 0, 'objects': [], 'versions': []})
                entry['mtime'] = max(entry['mtime'], info.st_mtime)
                entry['bytes'] += info.st_size
                entry['versions'].append(_version(info))
                entry['objects'].append(str(obj.relative_to(root)))

    total = remaining = sum(entry['bytes'] for entry in entries.values())
    cutoff = created - 86400
    candidates = []
    # tempfile::NamedTempFile uses .tmp + six alphanumerics. Never follow
    # links or sweep arbitrary dotfiles. Keep recent stages out of the plan
    # entirely, so ordinary in-flight renames do not invalidate a review.
    staging = cache / '.kache-tmp'
    try:
        directory(staging)
    except FileNotFoundError:
        pass
    else:
        for obj in sorted(staging.iterdir()):
            if not re.fullmatch(r'\.tmp[A-Za-z0-9]{6}', obj.name):
                raise ValueError(f'unrecognized staging file: {obj}')
            try:
                info = obj.lstat()
            except FileNotFoundError:
                continue
            if info.st_dev != device or not stat.S_ISREG(info.st_mode):
                raise ValueError(f'indirect staging file: {obj}')
            if info.st_mtime < cutoff:
                candidates.append(dict(staging=True, mtime=info.st_mtime, bytes=info.st_size,
                                       objects=[str(obj.relative_to(cache))], versions=[_version(info)]))

    for identity in sorted(entries, key=lambda key: (entries[key]['mtime'], key)):
        entry = entries[identity]
        if remaining <= cap_bytes or entry['mtime'] >= cutoff:
            break
        candidates.append(entry)
        remaining -= entry['bytes']
    return {'root': str(root), 'created': created, 'cap_bytes': cap_bytes,
            'pack_and_manifest_bytes': total, 'projected_bytes': remaining,
            'protected_excess_bytes': max(0, remaining - cap_bytes), 'candidates': candidates}


def _version(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns, info.st_mtime_ns]


def _check_fresh(created):
    now = time.time()
    if created > now:
        raise ValueError('plan timestamp is in the future')
    if created < now - 3600:
        raise ValueError('expired plan')


def apply_reviewed(review, audit, agent):
    if not isinstance(review, dict) or type(review.get('created')) is not int:
        raise ValueError('invalid plan')
    _check_fresh(review['created'])
    found = False
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields, _, fs = line.partition(' - ')
        fields = fields.split()
        if len(fields) < 6 or len(fs.split()) < 3:
            raise ValueError('unexpected mountinfo format')
        if fields[4] == str(MOUNT) and fs.split()[0] == 'fuse.sparknest':
            found = True
    if not found:
        raise ValueError('expected SparkNest FUSE mount')
    _apply(review, audit, agent, MOUNT)


def _apply(review, audit, agent, mount):
    # Never use paths from the review. Recompute and require an exact match.
    current = plan(review.get('cap_bytes'), mount, created=review['created'])
    _check_fresh(current['created'])
    if current != review:
        raise ValueError('inventory changed, review a fresh plan')
    with ExitStack() as handles:
        base = os.open(mount, os.O_DIRECTORY | os.O_NOFOLLOW)
        handles.callback(os.close, base)
        device = os.fstat(base).st_dev
        root = Path(current['root']).relative_to(mount)
        for entry in current['candidates']:
            with ExitStack() as pair:
                objects = []
                for name, version in zip(entry['objects'], entry['versions'], strict=True):
                    path = (root.parents[2] if entry.get("staging") else root) / name
                    fd, parents = agent._open_rel_dir_fd(base, path.parent.parts, collect_inodes=True)
                    pair.callback(os.close, fd)
                    if any(dev != device for dev, _ in parents) or version[0] != device:
                        raise ValueError('cache mount changed')
                    objects.append((fd, path.name, version))

                def record(event):
                    agent.append_jsonl_fsync(audit, [dict(entry, event=event, timestamp=time.time())])

                record('gc.delete_intent')
                # Expire the manifest first. An interrupted pair leaves an orphan pack.
                for fd, name, version in objects:
                    info = os.stat(name, dir_fd=fd, follow_symlinks=False)
                    if not stat.S_ISREG(info.st_mode) or _version(info) != version:
                        raise ValueError('cache object changed')
                    _check_fresh(current['created'])
                    os.unlink(name, dir_fd=fd)
                record('gc.deleted')
