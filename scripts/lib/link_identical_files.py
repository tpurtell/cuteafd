#!/usr/bin/env python3
"""Store byte-identical files of each ROOT once, as hard links.

Expert packages keep one directory per rank of every cluster size, so the same
library sits under many paths. Run on a finished tree right before it is sealed
or copied into an image: every path keeps its name, mode and bytes. Docker, tar
and `cp -a` keep hard links within one copy but not across copies, so each ROOT
is linked on its own. A ROOT that does not exist has nothing to link.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import stat


def sha256(path: Path) -> str:
    with path.open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def link_tree(root: Path) -> dict:
    """Link identical files under `root`; count paths, stored files and bytes."""
    owners = {}  # (size, mode, uid, gid, sha256) -> the path that holds the bytes
    digests = {}  # inode -> sha256, so a linked tree is not read again per path
    files = paths_bytes = 0
    for path in sorted(root.rglob('*')):
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            continue
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'not a regular file: {path}')
        files += 1
        paths_bytes += info.st_size
        inode = (info.st_dev, info.st_ino)
        if inode not in digests:
            digests[inode] = sha256(path)
        key = (info.st_size, info.st_mode, info.st_uid, info.st_gid, digests[inode])
        owner = owners.setdefault(key, path)
        if owner is path or owner.lstat().st_ino == info.st_ino:
            continue
        # Link beside the target, then rename over it: the path never disappears.
        pending = path.with_name(f'.{path.name}.link-{os.getpid()}')
        os.link(owner, pending)
        os.replace(pending, path)
    return {'files': files, 'bytes': paths_bytes, 'stored_files': len(owners),
            'stored_bytes': sum(key[0] for key in owners)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('roots', nargs='+', type=Path, metavar='ROOT')
    for root in parser.parse_args().roots:
        if not root.is_dir():
            continue
        result = link_tree(root)
        print(f"linked {root}: {result['files']} files, {result['bytes'] / 1e6:.0f} MB -> "
              f"{result['stored_files']} stored, {result['stored_bytes'] / 1e6:.0f} MB", flush=True)


if __name__ == '__main__':
    main()
