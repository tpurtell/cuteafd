#!/usr/bin/env python3
"""Store byte-identical finalized files of each ROOT once, as hard links.

Expert packages keep one directory per rank of every cluster size, so the same
library sits under many paths. Run on a finished, immutable tree right before it
is sealed or copied into an image: every path keeps its name, mode, ownership
and bytes, and no file is ever mutated in place. Docker, tar, `cp -a` and
`rsync -H` keep hard links within one copy but not across copies, so each ROOT
is linked on its own. A ROOT that does not exist has nothing to link.
"""
from __future__ import annotations

import argparse
import errno
import hashlib
import os
from pathlib import Path
import secrets
import stat
import sys


def sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _raise_walk_error(error: OSError) -> None:
    raise error


def _iter_regular_files(root: Path) -> list[tuple[Path, os.stat_result]]:
    """Collect regular files under `root` in deterministic order without following symlinks."""
    root_info = root.lstat()
    if stat.S_ISLNK(root_info.st_mode):
        raise ValueError(f'refusing symlink root: {root}')
    if not stat.S_ISDIR(root_info.st_mode):
        raise ValueError(f'not a directory: {root}')
    entries: list[tuple[Path, os.stat_result]] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        current = Path(dirpath)
        dirnames.sort()
        filenames.sort()
        for name in dirnames:
            child = current / name
            info = child.lstat()
            if not stat.S_ISDIR(info.st_mode):
                raise ValueError(f'not a regular file: {child}')
        for name in filenames:
            child = current / name
            info = child.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f'not a regular file: {child}')
            entries.append((child, info))
    entries.sort(key=lambda item: item[0].relative_to(root).parts)
    return entries


def _atomic_hard_link(owner: Path, target: Path) -> None:
    """Atomically replace `target` with a hard link to `owner` via a sibling temp link."""
    for _ in range(16):
        pending = target.with_name(f'.link-{os.getpid()}-{secrets.token_hex(6)}')
        try:
            os.link(owner, pending, follow_symlinks=False)
        except FileExistsError:
            continue
        try:
            os.replace(pending, target)
        except BaseException:
            try:
                pending.unlink()
            except OSError:
                pass
            raise
        return
    raise RuntimeError(f'failed to allocate unique temp link beside {target}')


def _process_tree(root: Path, *, check_only: bool) -> dict:
    """Link (or verify links for) identical finalized regular files under `root`."""
    # (dev, size, mode, uid, gid, sha256) -> [(canonical_path, (dev, ino)), ...]
    owners: dict[tuple[int, int, int, int, int, str], list[tuple[Path, tuple[int, int]]]] = {}
    digests: dict[tuple[int, int], str] = {}  # (dev, ino) -> sha256; linked paths hash once
    stored: dict[tuple[int, int], int] = {}   # surviving (dev, ino) -> size
    unlinked: list[tuple[Path, Path]] = []
    files = paths_bytes = 0

    for path, info in _iter_regular_files(root):
        files += 1
        paths_bytes += info.st_size
        inode = (info.st_dev, info.st_ino)
        digest = digests.get(inode)
        if digest is None:
            digest = sha256(path)
            digests[inode] = digest
        key = (info.st_dev, info.st_size, info.st_mode, info.st_uid, info.st_gid, digest)
        group = owners.get(key)
        if group is None:
            owners[key] = [(path, inode)]
            stored[inode] = info.st_size
            continue
        if any(owner_inode == inode for _, owner_inode in group):
            continue
        if check_only:
            unlinked.append((group[0][0], path))
            stored[inode] = info.st_size
            continue
        linked = False
        for owner_path, _ in group:
            try:
                _atomic_hard_link(owner_path, path)
                linked = True
                break
            except OSError as exc:
                if exc.errno in (errno.EMLINK, errno.EXDEV):
                    continue
                raise
        if not linked:
            group.append((path, inode))
            stored[inode] = info.st_size

    if check_only and unlinked:
        first_owner, first_dup = unlinked[0]
        raise ValueError(
            f'{root}: {len(unlinked)} unlinked duplicate file(s) remain '
            f'(e.g. {first_owner} and {first_dup})'
        )
    return {
        'files': files,
        'bytes': paths_bytes,
        'stored_files': len(stored),
        'stored_bytes': sum(stored.values()),
    }


def link_tree(root: Path) -> dict:
    """Link identical finalized regular files under `root`; count paths, stored files and bytes."""
    return _process_tree(root, check_only=False)


def check_tree(root: Path) -> dict:
    """Verify every identical regular file on the same device under `root` shares one inode."""
    return _process_tree(root, check_only=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--check',
        action='store_true',
        help='verify hard links without modifying files; fail if unlinked duplicates remain',
    )
    parser.add_argument('roots', nargs='+', type=Path, metavar='ROOT')
    args = parser.parse_args(argv)
    action = check_tree if args.check else link_tree
    verb = 'checked' if args.check else 'linked'
    for root in args.roots:
        if not os.path.lexists(root):
            continue
        result = action(root)
        print(
            f"{verb} {root}: {result['files']} files, {result['bytes'] / 1e6:.0f} MB -> "
            f"{result['stored_files']} stored, {result['stored_bytes'] / 1e6:.0f} MB",
            flush=True,
        )
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except ValueError as exc:
        print(f'error: {exc}', file=sys.stderr)
        raise SystemExit(1)
