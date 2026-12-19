#!/usr/bin/env python3
"""Validate a native_discovery collect directory and emit reviewable declaration inputs.

In an admitted development CPU image run
python3 -B -m scripts.lib.placement_groups.native_discovery collect OUTPUT
and pin the printed completion digest. Validate OUTPUT on the same checkout.
Review the resulting declarations before dispatch with placement-produce.py.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.lib.placement_groups import declarations, queries, recipes, sources, toolchain
from scripts.lib.placement_groups.identity import canonical, hexdigest, key, parse, xxh128
from scripts.lib.placement_groups.native_discovery import LOCK, _write


def read(path):
    if path.resolve(strict=True) != path.absolute() or not path.is_file():
        raise ValueError(f"expected regular discovery file at {path}")
    return path.read_bytes()


def reads(trees, directory, payload, digest):
    # The receipt hashes the expected request. Independently verify what
    # was supplied to the worker and refuse a non-import-only run.
    if canonical(parse(read(directory / "payload.json"))) != canonical(payload):
        raise ValueError(f"discovery worker request differs at {directory}")
    output = directory / "output"
    if output.is_symlink() or not output.is_dir() or any(output.iterdir()):
        raise ValueError(f"expected empty discovery output at {directory}")
    raw = read(directory / "reads.json")
    if xxh128(raw) != digest:
        raise ValueError(f"discovery reads changed after collection at {directory}")
    row = parse(raw)
    if set(row) != {"payload", "queries", "sha256"} or row["payload"] != key("payload", payload):
        raise ValueError(f"unexpected discovery payload at {directory}")
    selectors = row["queries"]
    names = row["sha256"]
    if not names or queries.from_reads(names) != [q for q in selectors if q[0] == "file"]:
        raise ValueError(f"missing or inconsistent discovery reads at {directory}")
    # -B prevents bytecode writes, but CPython can still load an existing
    # cache. The V4.1 capacity module resolves its own file and then parses
    # dspark_verify.rs. A stat alone would leave its Python logic unbound.
    capacity = "python/tools/lib/v41_capacities.py"
    if (["stat", "engine", capacity, "lstat"] in selectors and capacity not in names):
        raise ValueError(f"discovery lacks {capacity} source read at {directory}; recollect in a clean checkout")
    for op, *fields in selectors:
        if op == "file":
            repo, path = fields
            name = f"{sources.FORK}/{path}" if repo == "fork" else path
            resolved, kind, _ = trees[repo].resolve(path)
            if kind != "file" or trees[repo].files[resolved].sha256 != names[name]:
                raise ValueError(f"discovery source changed at {name}")
    if payload and "scripts/lib/placement_groups/compiler.py" not in names:
        raise ValueError("native worker did not observe its compiler source")
    return selectors


def worker_queries(request, observed):
    """Include deferred policy inputs before the host seals the worker closure."""
    recipe = request["recipe"]
    if not isinstance(recipe, list) or recipe[0] != "export_b12x_slices_aot.py":
        return observed
    args = recipe[1]
    # export_b12x_slices_aot.export defers native_prefill until the capacity
    # loop. Discovery imports the layout helper without executing that loop.
    role = declarations._option(args, "--role") if "--role" in args else "spark"
    if "--standard-names" in args and role not in ("coordinator", "dspark_tp2"):
        policy = ["file", "engine", "rust/crates/cuteafd-core/src/serving_capacity.rs"]
        if policy not in observed:
            return queries.specification([*observed, policy])
    return observed


def validate(root, trees, complete_sha256):
    build_kind = "development"
    engine = trees["engine"].files
    marker = root / "complete.json"
    raw = read(marker)
    if sha256(raw).hexdigest() != hexdigest(complete_sha256, 64):
        raise ValueError("discovery completion digest mismatch")
    complete = parse(raw)
    image = complete["proof"]["image_id"]
    if not image.startswith("sha256:"):
        raise ValueError("missing immutable discovery image")
    hexdigest(image[7:], 64)
    lock = parse(engine[LOCK].data)
    proof = dict(image_id=image, toolchain_xxh128=toolchain.host_identity(ROOT, lock, build_kind))
    catalogs = read(root / "catalog/catalogs.json")
    data = parse(catalogs)
    _, requests = declarations.requests(trees, **data)
    jobs = engine[recipes.JOBS].xxh128
    receipts = complete["reads"]
    expected = dict(proof=proof, reads=receipts, implementation=queries._implementation(), jobs=jobs,
                    fork=engine[sources.LOCK].xxh128, catalogs=xxh128(catalogs), count=len(requests))
    if canonical(complete) != canonical(expected):
        raise ValueError("discovery inventory or implementation changed")
    directories = {"complete.json", "catalog"} | {f"{i}-{sms}" for i in range(len(requests)) for sms in (170, 188)}
    if set(receipts) != directories - {"complete.json"} or {path.name for path in root.iterdir()} != directories:
        raise ValueError("incomplete or unexpected discovery target inventory")
    catalog = reads(trees, root / "catalog", {}, receipts["catalog"])
    dependencies = {}
    for i, request in enumerate(requests):
        name = request["name"]
        phases = dict(catalog=catalog)
        for sms in (170, 188):
            directory = root / f"{i}-{sms}"
            observed = reads(trees, directory, dict(request=request, sms=sms), receipts[directory.name])
            phases[f"sm{sms}"] = worker_queries(request, observed)
        observed = queries._job_closure(trees, phases, name, build_kind)
        dependencies[name] = dict(phases=phases, closure_xxh128=key("closure", observed))
    if read(marker) != raw:
        raise ValueError("discovery completion changed during validation")
    return dict(schema=1, toolchain=lock, jobs_xxh128=jobs, dependencies=dependencies, **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--complete-sha256", required=True)
    args = parser.parse_args()
    doc = validate(args.evidence, sources.snapshot(ROOT), args.complete_sha256)
    _write(args.inputs, doc)
    print(canonical(dict(groups=len(doc["dependencies"]), inputs_xxh128=xxh128(args.inputs.read_bytes()))).decode())
