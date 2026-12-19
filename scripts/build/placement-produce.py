#!/usr/bin/env python3
"""Produce private placement groups with a scheduled build,export-mem lease.

Supply the reviewed placement-offline.py declare output and its XXH3-128.
Use --only repeatedly for a bounded run. Without --only all jobs are selected.
Pass a pinned receipt map for reuse, otherwise existing keys are rebuilt and
compared. --output receives a new receipt map for the selected jobs. Only a
complete pinned map is suitable for placement-offline.py plan.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.lib.placement_groups import discovery, queries, sources, store, toolchain
from scripts.lib.placement_groups.identity import canonical, key, parse, xxh128


def _fragments(fragments, sms):
    # EXL3 and V4.1 stamp the actual comparison target. No other differences,
    # including JSON member order used by the catalog, are permitted.
    for name, raw in fragments.items():
        doc = parse(raw)
        if "physical_sms" in doc:
            if type(doc["physical_sms"]) is not int or doc["physical_sms"] != sms:
                raise ValueError(f"incorrect physical_sms in {name}")
            doc["physical_sms"] = 188
        yield name, json.dumps(doc, allow_nan=False)


def combine(job, selection, lock, results):
    """Keep SM188 planner metadata and prove object parity on independent targets."""
    for sms, (context, records, _) in zip((170, 188), results, strict=True):
        if (context["cuda_initialized"] is not False or context["sms"] != sms
                or context["capability"] != [12, 0] or context["build_kind"] != job.build_kind
                or context["sparkinfer_revision"] != selection.revision
                or context["source_tree_sha256"] != selection.source_tree_sha256
                or key("read-results", context["source_reads_sha256"]) != job.reads_xxh128
                or not job.accepts_labels(records)):
            raise ValueError(f"wrong worker target, pin, source reads or labels for {job.name}")
    (other, earlier, previous), (context, records, fragments) = results
    if other | {"sms": 188} != context or list(earlier) != list(records):
        raise ValueError("worker provenance or object inventory differs across targets")
    if dict(_fragments(previous, 170)) != dict(_fragments(fragments, 188)):
        raise ValueError("planner fragments differ across targets")
    for label, record in records.items():
        if earlier[label]["object_sha256"] != record["object_sha256"]:
            raise ValueError(f"SM170 object mismatch for {label}")
        for field in ("plan", "planner_metadata", "scratch_bytes_at_capacity", "abi_sha256"):
            if ((field in earlier[label]) != (field in record)
                    or json.dumps(earlier[label].get(field), allow_nan=False, sort_keys=True)
                    != json.dumps(record.get(field), allow_nan=False, sort_keys=True)):
                raise ValueError(f"SM170 {field} mismatch for {label}")
        record["sm170_object_sha256"] = earlier[label]["object_sha256"]
    return context | {"toolchain": lock}, records, fragments


def _image():
    from scripts.lib.placement_groups.native_discovery import admit
    admit(1)
    scratch = Path("/opt/cuteafd-target")
    lock = parse((ROOT / "scripts/build/placement-toolchain.lock.json").read_bytes())
    attestation = toolchain.attest(ROOT, lock, "development", os.environ["CUTEAFD_EXPORT_IMAGE_ID"])
    for sms in (170, 188):
        work = scratch / str(sms)
        work.mkdir()
        env = discovery._worker_env("development", dict(engine=ROOT, fork=os.environ["CUTEAFD_SPARKINFER_SOURCE_DIR"],
                                                         scratch=work))
        subprocess.run([sys.executable, "-B", "-X", f"pycache_prefix={work}/pycache",
                        "-m", "scripts.lib.placement_groups.native_discovery",
                        "execute", str(scratch), "--sms", str(sms)], cwd=ROOT, check=True, env=env)
    (scratch / "attestation.json").write_bytes(canonical(attestation))


def compile_group(scratch, job, row, selection, lock):
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        directory = Path(tmp)
        (directory / "input.json").write_bytes(canonical(row))
        subprocess.run([ROOT / "scripts/build/cuteafd-dev.sh", "cpu", "--", "env", "CUDA_VISIBLE_DEVICES=",
                        "python3", "-B", "scripts/build/placement-produce.py", "_image"],
                       cwd=ROOT, env=dict(os.environ, CUTEAFD_DEV_TARGET_DIR=tmp, CUDA_VISIBLE_DEVICES="",
                                          CUTEAFD_PLACEMENT_EXPORT="1", CUTEAFD_PLACEMENT_POLICY_WORKERS="1"),
                       stdin=subprocess.DEVNULL, stdout=sys.stderr, check=True)
        attested = parse((directory / "attestation.json").read_bytes())
        if attested["toolchain_xxh128"] != job.toolchain_xxh128:
            raise ValueError("wrong compiler attestation")
        results = []
        for sms in (170, 188):
            context, records, fragments = parse((directory / f"{sms}.json").read_bytes())
            for record in records.values():
                record["source_reads_sha256"] = context["source_reads_sha256"]
            results.append((context, records, {name: data.encode() for name, data in fragments.items()}))
        queries.require_same(sources.snapshot(ROOT), row["phases"], job, job.build_kind)
        return combine(job, selection, lock, results)


def produce(args):
    offline = runpy.run_path(str(ROOT / "scripts/build/placement-offline.py"))
    doc = offline["reviewed"](args.declarations.read_bytes(), args.declarations_xxh128)
    lock = parse((ROOT / "scripts/build/placement-toolchain.lock.json").read_bytes())
    if canonical(lock) != canonical(doc["toolchain"]) or lock["build_kind"] != "development":
        raise ValueError("expected locked development compiler")
    layout = doc.pop("layout")
    if bool(args.receipts) != bool(args.receipts_xxh128):
        raise ValueError("supply receipt map and digest together")
    pins = offline["receipt_map"](args.receipts.read_bytes(), args.receipts_xxh128) if args.receipts else {}

    def bind():
        trees = sources.snapshot(ROOT)
        selection = offline["derive"](trees, layout, {})
        return offline["bind_jobs"](dict(doc, selection=asdict(selection)), False, trees=trees, attached=False)

    selection, jobs = bind()
    rows = {row["job_xxh128"]: row for row in doc["groups"]}
    selected = [job for job in jobs if not args.only or job.name in args.only]
    if not selected or args.only and len(args.only) != len(selected):
        raise ValueError("unknown or duplicate placement job")
    if args.stage.resolve(strict=True) != args.stage.absolute():
        raise ValueError("expected private stage without links")
    if os.path.lexists(args.output):
        raise FileExistsError(args.output)
    subprocess.run([sys.executable, "-B", ROOT / "scripts/build/assert-build-filesystem.py", args.stage, args.scratch],
                   check=True, stdout=sys.stderr)
    root = store._parent(args.stage, "placement-offline", create=True)
    report = store.plan_reuse(root, selected, pins, verify_skips=args.verify_skips)
    if report["counts"]["blocked"]:
        raise ValueError("damaged placement groups")
    receipts = {}
    for job in selected:
        identity = job.identity()
        def worker(bound, row=rows[identity]):
            return compile_group(args.scratch, bound, row, selection, lock)
        group = store.produce(root, job, worker, verify=args.verify_skips or identity not in pins,
                              expected_receipt=pins.get(identity))
        if group.receipt_xxh128 != pins.get(identity, group.receipt_xxh128):
            raise ValueError("sealed group differs from supplied receipt")
        receipts[identity] = group.receipt_xxh128
        print(job.name, identity, group.receipt_xxh128, file=sys.stderr, flush=True)
    if store.plan_reuse(root, selected, receipts)["reusable"] != receipts:
        raise ValueError("changed placement group inventory")
    if bind() != (selection, jobs):
        raise ValueError("changed placement declarations or group inventory")
    data = canonical(receipts)
    offline["write_new"](args.output, data)
    return dict(declarations_xxh128=args.declarations_xxh128, receipts_xxh128=xxh128(data),
                groups=len(receipts), complete=len(receipts) == len(jobs), counts=report["counts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "scratch", "declarations", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--declarations-xxh128", required=True)
    parser.add_argument("--only", action="append")
    parser.add_argument("--receipts", type=Path)
    parser.add_argument("--receipts-xxh128")
    parser.add_argument("--verify-skips", action="store_true")
    args = parser.parse_args()
    try:
        print(canonical(produce(args)).decode())
    except (ValueError, TypeError, LookupError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    if sys.argv[1:] == ["_image"]:
        _image()
    else:
        main()
