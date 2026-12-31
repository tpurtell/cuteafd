#!/usr/bin/env python3
"""Generate SOURCE_HASHES.json from a staged runtime root using its Python ABI.

Run this with the exporter interpreter after staging python/ and the verified
third_party/sparkinfer/ bundle, lock file, shared inputs and kernel-records.py.
Only the lock's existence matters here. Its digest stays out of program keys.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import symtable


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[2]
cache = load_module("cache", ROOT / "python/tools/lib/_export_cache.py")
verifier = load_module("verifier", Path(__file__).with_name("verify-sparkinfer-source.py"))


# Dockerfile.release stages the layout inputs via shared_inputs and
# kernel-records.py separately. Their parent directories are partial trees.
EXTRA_FILES = (
    "scripts/build/kernel-records.py",
    "scripts/lib/cuteafd_paths.py",
    "scripts/lib/wip_aot_scopes.py",
    "scripts/lib/checkpoint-family.py",
    "scripts/launch/preflight-spark-packages.py",
    "scripts/build/spark-package-ranges.json",
    "scripts/build/mxfp4-layouts.json",
    "rust/crates/cuteafd-core/src/dspark_verify.rs",
    "rust/crates/cuteafd-core/src/serving_capacity.rs",
)


def source_hashes(root: Path):
    files, dirs, pydefs = {}, {}, {}
    trees = ("python", "third_party/sparkinfer")
    ancestors = {parent for name in (*trees, *EXTRA_FILES) for parent in Path(name).parents}
    for parent in ancestors:
        path = root / parent
        if path.is_symlink() or not path.is_dir():
            raise ValueError(f"invalid source ancestor: {path}")
    stat_only = {"src:" + parent.as_posix(): "dir" for parent in ancestors}
    # EXL3 probes the pin's existence. FP8 probes native/, which is optional
    # in a staged image. Neither path supplies contents or listings.
    for relative, allowed in (("third_party/sparkinfer.lock.json", ("file",)),
                              ("native", ("dir", "absent"))):
        path = root / relative
        kind = cache.stat_kind(path)
        if path.is_symlink() or kind not in allowed:
            raise ValueError(f"invalid staged probe: {path}")
        stat_only["src:" + relative] = kind
    for relative in EXTRA_FILES:
        path = root / relative
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid staged input: {path}")
        files["src:" + relative] = cache.file_digest(path)
        if files["src:" + relative] is None:
            raise ValueError(f"unreadable source: {path}")
    for relative in trees:
        tree = root / relative
        if not tree.is_dir():
            raise ValueError(f"missing source tree: {tree}")
        for path in (tree, *tree.rglob("*")):
            name = "src:" + path.relative_to(root).as_posix()
            if path.is_symlink():
                raise ValueError(f"unexpected source symlink: {path}")
            if cache._is_bytecode_path(str(path)):
                continue
            if path.is_dir():
                entries = sorted(p.name for p in path.iterdir() if not cache._is_bytecode_path(str(p)))
                dirs[name] = dict(entries=entries, listing_sha256=cache.stable(entries),
                                  dist_sha256=cache.dist_listing(path))
                continue
            if not path.is_file():
                raise ValueError(f"unexpected source entry: {path}")
            files[name] = cache.file_digest(path)
            if files[name] is None:
                raise ValueError(f"unreadable source: {path}")
            # Only AOT drivers record pydefs. The recorder promotes methods
            # and locals to the top-level binding and falls back to whole
            # files for ambiguous names. Use the same digest implementation.
            if cache._is_aot_driver_name(name):
                source = path.read_bytes()
                for symbol in symtable.symtable(source, str(path), "exec").get_symbols():
                    if not (symbol.is_assigned() or symbol.is_imported()):
                        continue
                    key = symbol.get_name()
                    digest = cache.pydef_digest(path, key)
                    if digest is not None:
                        pydefs[f"{name}|{key}"] = digest
    return dict(files=files, dirs=dirs, pydefs=pydefs, user_magic=False, stat_only=stat_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--lock", type=Path, default=ROOT / "third_party/sparkinfer.lock.json")
    args = parser.parse_args()
    root = args.root.resolve()
    verifier.verify(root / "third_party/sparkinfer", args.lock, runtime=True)
    print(json.dumps(source_hashes(root), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
