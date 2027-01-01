#!/usr/bin/env python3
"""Stage a pinned SparkInfer runtime tree in a new directory.

After a pin change, regenerate third_party/sparkinfer.runtime.txt with
--print-manifest, review the changes, then set runtime_bundle_sha256 with
--print-digest. Normal staging checks both digests before publication.
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def imports(path: Path, package: str = ""):
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            if node.level and not package:
                continue
            name = importlib.util.resolve_name("." * node.level + (node.module or ""), package)
            yield name
            for alias in node.names:
                yield name + "." + alias.name
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Exporter dispatch tables (including NemoChonk) use module literals.
            if not package and node.value.startswith("b12x."):
                yield node.value


def manifest(source: Path):
    modules = {}
    files = {"LICENSE", "pyproject.toml"}
    for path in (source / "b12x").rglob("*"):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        relative = path.relative_to(source)
        if path.suffix == ".py":
            stem = relative.parent if path.name == "__init__.py" else relative.with_suffix("")
            modules[".".join(stem.parts)] = relative
        else:
            files.add(relative.as_posix())

    pending = [name for name in modules if name.startswith("b12x.gemm.trellis_linear._v41_")]

    for directory in ("aot", "lib"):
        for path in (ROOT / "python/tools" / directory).rglob("*.py"):
            pending.extend(imports(path))
    # Includes kernel-records, compare-sm-exports and the read-only import smoke.
    for path in (ROOT / "scripts/build").glob("*.py"):
        pending.extend(imports(path))
    while pending:
        name = pending.pop()
        if name not in modules:
            continue
        relative = modules.pop(name)
        files.add(relative.as_posix())
        package = ".".join(relative.parent.parts)
        pending.extend(imports(source / relative, package))
        pending.extend(".".join(relative.parts[:i]) for i in range(1, len(relative.parts)))
    return sorted(files)


SOURCE = ROOT / "third_party/sparkinfer"
LOCK = SOURCE.with_suffix(".lock.json")
MANIFEST = SOURCE.with_suffix(".runtime.txt")


def stage(source: Path, destination: Path, names: list[str]) -> None:
    if names != sorted(set(names)):
        raise ValueError("expected a sorted, unique runtime file list")
    for name in names:
        path = source / name
        if (not (name in {"LICENSE", "pyproject.toml"} or name.startswith("b12x/"))
                or ".." in Path(name).parts or path.resolve() != path or not path.is_file()):
            raise ValueError(f"invalid runtime file: {name!r}")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--print-manifest", action="store_true")
    action.add_argument("--print-digest", action="store_true")
    action.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.print_manifest:
        print(*manifest(SOURCE), sep="\n")
        return

    spec = importlib.util.spec_from_file_location(
        "verifier", Path(__file__).with_name("verify-sparkinfer-source.py"))
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    if args.output:
        verifier.verify(SOURCE, LOCK)
        if args.output.exists() or args.output.is_symlink():
            parser.error("output already exists")
        args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent if args.output else None) as tmp:
        bundle = Path(tmp) / "sparkinfer"
        stage(SOURCE, bundle, MANIFEST.read_text().splitlines())
        if args.print_digest:
            print(verifier.source_tree_sha256(bundle, runtime=True))
            return
        verifier.verify(bundle, LOCK, runtime=True)
        bundle.rename(args.output)


if __name__ == "__main__":
    main()
