#!/usr/bin/env python3
"""Print `sha256  path` for every file that is an input of the WIP native build.

Key only the trees and helper scripts the WIP native build actually executes or
reads: native/ (minus tests/docs), python/tools/aot/, codegen helpers in
python/tools/lib/, the exact build/packaging scripts invoked during the native
phase, and the Rust sources CMake and the exporters read for shared constants
(EXTERNAL_INPUTS). Unrelated Python reference/qualification trees, release or
placement scripts, and cache/scheduling plumbing never invalidate the native
bundle key.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
from pathlib import Path
import sys

TREES = ('native', 'python/tools/aot', 'python/tools/lib')
# Non-codegen tooling under python/tools/lib/ that never changes native outputs.
NON_NATIVE_LIB_IGNORES = (
    'python/tools/lib/_export_cache.py',
    'python/tools/lib/_export_jobs.py',
    'python/tools/lib/allocatable_memory.py',
    'python/tools/lib/deepseek_v4_benchmark.py',
    'python/tools/lib/exl3_reference.py',
    'python/tools/lib/export_cache_site/**',
)
# Exact scripts/build/ files executed or read by native/CMakeLists.txt and
# build-wip-artifacts.sh during the native phase.
BUILD_SCRIPTS = (
    'scripts/build/build-wip-artifacts.sh',
    'scripts/build/host-isa.sh',
    'scripts/build/import-pmul-aot.py',
    'scripts/build/mxfp4-layouts.json',
    'scripts/build/package-pmul-programs.py',
    'scripts/build/package-qwen4moe-program-kit.py',
    'scripts/build/prepare-xgrammar-unicode.py',
    'scripts/build/spark-package-ranges.json',
    'scripts/build/vision-owner-registry.py',
    'scripts/build/wip-native-store.sh',
    'scripts/build/write-v41-expert-tp-manifest.py',
)
# Read by native/CMakeLists.txt (V4.1 concurrency and draft capacities, MXFP4
# policy inputs) and by python/tools/lib (v41_capacities.py, mxfp4_layouts.py).
EXTERNAL_INPUTS = (
    'rust/crates/cuteafd-core/src/concurrency.rs',
    'rust/crates/cuteafd-core/src/dspark_verify.rs',
    'rust/crates/cuteafd-core/src/serving_capacity.rs',
)


def keyed_files(root: Path):
    ignore = tuple(json.loads((root / 'scripts/build/kernel-input-rules.json').read_text())['ignore']) + NON_NATIVE_LIB_IGNORES
    seen: set[str] = set()
    for tree in TREES:
        base = root / tree
        if not base.is_dir():
            continue
        for path in base.rglob('*'):
            relative = path.relative_to(root).as_posix()
            if path.is_file() and relative not in seen and not any(fnmatch.fnmatch(relative, pattern) for pattern in ignore):
                seen.add(relative)
                yield relative
    for relative in (*BUILD_SCRIPTS, *EXTERNAL_INPUTS):
        if relative in seen:
            continue
        if not (root / relative).is_file():
            raise SystemExit(f'native key input is missing: {relative}')
        seen.add(relative)
        yield relative


def main():
    root = Path(sys.argv[1]).resolve()
    for relative in sorted(keyed_files(root), key=lambda name: name.encode()):
        print(hashlib.sha256((root / relative).read_bytes()).hexdigest() + '  ' + relative)


if __name__ == '__main__':
    main()
