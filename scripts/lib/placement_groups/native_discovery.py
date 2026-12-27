"""Collect native catalog and group reads in the CPU image for offline review."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys

from . import catalog, declarations, discovery, dispatcher, queries, recipes, sources, toolchain
from .identity import key, parse, xxh128
from .native_trace import Trace

ROOT = sources.ROOT
LOCK = "scripts/build/placement-toolchain.lock.json"


def admit(workers):
    # Recompute the host grant against the compiler container's actual cgroup
    # limit and current headroom before starting any native worker.
    exporter = runpy.run_path(str(ROOT / "scripts/build/export-placement-inputs.py"))
    return exporter["admitted_placement_workers"](workers)


def _write(path, doc):
    # Catalog insertion order is semantic. Do not sort until after normalizer.split.
    with path.open("xb") as target:
        target.write(json.dumps(doc, allow_nan=False, separators=(",", ":")).encode())


def _invocations():
    return {"engine": sources.Tree({name: sources.File("100644", (ROOT / name).read_bytes())
                                    for name in (recipes.JOBS, sources.LOCK)})}


def _catalog(output):
    commands = {scope: recipes.invocation(_invocations(), scope) for scope in ("all", *catalog.CONTEXTS)}
    with Trace() as trace:
        from b12x._lib.aot_target import describe_target
        describe_target((12, 0), sm_count=188, preserve_existing=False)
        import torch
        import export_b12x_dsv4_aot as exporter
        import export_b12x_dense_trellis_k6_aot as dense
        entries = {}
        for scope, command in commands.items():
            if command["exporter"] != Path(exporter.__file__).name:
                raise ValueError("unexpected placement catalog exporter")
            args = exporter.parse_args(["--output-dir", str(output), *command["args"]])
            entries[scope] = recipes.catalog_only(exporter, args, torch.cuda.get_device_properties(0))
        families = declarations._option(commands["all"]["args"], "--dense-trellis-families").split(",")
        data = dict(catalogs=entries, dense=catalog.dense_recipe(
            dense, families, declarations.a8_decode_families(commands["all"]["args"]),
            declarations.fitq_dense_codes(commands["all"]["args"])))
    if torch.cuda.is_initialized() or any(output.iterdir()):
        raise ValueError("catalog generated artifacts or initialized CUDA")
    _write(output.parent / "catalogs.json", data)
    return trace.result()


def _worker(directory):
    dispatcher.bootstrap()
    payload = parse((directory / "payload.json").read_bytes())
    output = directory / "output"
    output.mkdir()
    rows = dispatcher.inspect_job(output=output, **payload) if payload else _catalog(output)
    _write_reads(directory, payload, rows)


def _write_reads(directory, payload, rows):
    hashes = dispatcher.source_hashes(rows)
    _write(directory / "reads.json", dict(payload=key("payload", payload), queries=rows, sha256=hashes))


def _run(directory, payload, build_kind):
    directory.mkdir()
    _write(directory / "payload.json", payload)
    env = discovery._worker_env(build_kind, dict(engine=ROOT,
        fork=os.environ["CUTEAFD_SPARKINFER_SOURCE_DIR"], scratch=directory))
    subprocess.run([sys.executable, "-B", "-X", f"pycache_prefix={directory}/pycache",
                    "-m", __spec__.name, "worker", str(directory)],
                   cwd=ROOT, env=env, check=True, timeout=180)
    print(directory.name, payload.get("request", {}).get("name", "catalog"), flush=True)
    return directory.name, xxh128((directory / "reads.json").read_bytes())


def collect(root, workers):
    build_kind = "development"
    workers = admit(workers)
    root.mkdir()
    lock = parse((ROOT / LOCK).read_bytes())
    proof = toolchain.attest(ROOT, lock, build_kind, os.environ["CUTEAFD_EXPORT_IMAGE_ID"])
    trees = _invocations()
    implementation = queries._implementation()
    receipts = dict([_run(root / "catalog", {}, build_kind)])
    data = parse((root / "catalog/catalogs.json").read_bytes())
    _, requests = declarations.requests(trees, **data)
    with ThreadPoolExecutor(workers) as pool:
        pending = [pool.submit(_run, root / f"{i}-{sms}", dict(request=request, sms=sms), build_kind)
                   for i, request in enumerate(requests) for sms in (170, 188)]
        for task in pending:
            name, receipt = task.result()
            receipts[name] = receipt
    if implementation != queries._implementation():
        raise ValueError("native discovery implementation changed during collection")
    _write(root / "complete.json", dict(proof=proof, implementation=implementation, reads=receipts,
        jobs=trees["engine"].files[recipes.JOBS].xxh128, fork=trees["engine"].files[sources.LOCK].xxh128,
        catalogs=xxh128((root / "catalog/catalogs.json").read_bytes()), count=len(requests)))


def execute(scratch, sms):
    row = parse((scratch / "input.json").read_bytes())
    context, records, fragments = dispatcher.execute_checked(
        row["request"], sms, scratch / str(sms) / "output", row["phases"])
    # The dispatcher has verified the same source set on every record.
    for record in records.values():
        if record.pop("source_reads_sha256") != context["source_reads_sha256"]:
            raise ValueError("worker did not report its full measured read set")
    (scratch / f"{sms}.json").write_text(json.dumps(
        [context, records, {name: data.decode() for name, data in fragments.items()}], allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("collect", "worker", "execute"):
        command = commands.add_parser(action)
        command.add_argument("directory", type=Path)
        if action == "execute":
            command.add_argument("--sms", type=int, choices=(170, 188), required=True)
        elif action == "collect":
            command.add_argument("--workers", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    directory = args.directory.resolve()
    if args.action == "worker":
        _worker(directory)
    elif args.action == "execute":
        execute(directory, args.sms)
    else:
        collect(directory, args.workers)
        print(hashlib.sha256((directory / "complete.json").read_bytes()).hexdigest())
