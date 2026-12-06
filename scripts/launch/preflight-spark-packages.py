#!/usr/bin/env python3
"""CPU-only proof of the deployment's exact Spark packages, before startup."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


def verify(root, requirements, identity):
    seal = root.parent.parent / "META.json"
    if seal.is_file():
        identity += " seal " + hashlib.sha256(seal.read_bytes()).hexdigest()
    for package, layouts in requirements.items():
        for layout in layouts:
            directory = root / package / layout
            library = 'libcuteafd_exl3.so' if package.startswith('exl3/') else 'libcuteafd_fp8moe.so'
            if not (directory / library).is_file():
                raise ValueError(f'{identity}: missing Spark package {package}/{layout}')


def verify_pmul(root, manifest, expected, identity):
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f'{identity}: PMUL worker PROGRAMS.json differs from the validated SM121 companion')
    if not (root / "libcuteafd_native.so").is_file():
        raise ValueError(f'{identity}: missing native Spark library for PMUL')


def main():
    try:
        parser = argparse.ArgumentParser()
        parser.add_argument('requirements')
        parser.add_argument('identity')
        parser.add_argument('root', nargs='?', type=Path)
        parser.add_argument('--pmul-manifest-sha256')
        args = parser.parse_args()
        root = args.root.expanduser() if args.root is not None else Path('/opt/cuteafd/lib')
        verify(root, json.loads(args.requirements), args.identity)
        if args.pmul_manifest_sha256 is not None:
            manifest = root / 'PROGRAMS.json' if args.root is not None else root.parent / 'share/PROGRAMS.json'
            verify_pmul(root, manifest, args.pmul_manifest_sha256, args.identity)
    except (ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
