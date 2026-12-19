#!/usr/bin/env python3
"""Assemble or verify a private placement set from presealed groups.

Use declare with reviewed JSON pinned by raw XXH3-128. Supply schema 1,
toolchain, jobs_xxh128 over placement-jobs.json, catalogs keyed by scope
(native catalog_only results in original order), dense (shared dense recipe
or null), and dependencies by job containing phases
and closure_xxh128 from discovery. No measured records are consumed.

Use reuse with the reviewed declarations and a pinned candidate receipt map
(an empty object for a cold start). Missing keys require build, existing
unpinned keys and release or --verify-skips hits require verified rebuilds.
Corruption reports blocked jobs and exits 1 without writing --reused-receipts.
Check pinned_missing for expected groups absent from this stage before
dispatch. Combine the verified subset with new seals before planning.

All job keys include identity.py, normalizer.py, records.py, _trace.py,
discovery.py, queries.py, sources.py, toolchain.py, native_trace.py,
dispatcher.py and native_discovery.py. Generic keys also
include recipes.py. Edits to these modules invalidate the corresponding jobs.
Run native workers with placement-produce.py. Keep orchestration
(compare-sm-exports.py and kernel-records.py) outside the measured worker.
Never filter recorded reads to match declarations. Extra reads fail sealing.
Historical receipts include harness reads and cannot predict production hits.

Plan joins the resulting declarations with separately pinned receipts
(JSON object mapping job_xxh128 to GROUP.json XXH3-128). Use the reported
set_xxh128, declarations_xxh128 and receipts_xxh128 with assemble and verify. Stage
groups with store.produce under STAGE/placement-offline. The plan command never
opens that store. Supply the same PMUL pair at planning and assembly.
For historical parity only, --recorded accepts serialized store.Group rows
instead, with no toolchain lock or discovery claims.

Assemble reproduces both views, comparing any existing seal. Verify takes
the resulting receipt digest and needs neither packet files nor a worker.
Replicate takes the same pins as verify and --destination pointing to a
separate existing private stage. It copies absent immutable groups and
both views under DESTINATION/placement-offline, including the PMUL worker
companion. External PMUL packets remain separate. Retry with the same pins
after an interruption. Conflicting content is never overwritten.
These operations never change current, write refs or dispatch an export.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import asdict
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.lib.placement_groups import catalog, declarations, queries, recipes, sources, store, toolchain
from scripts.lib.placement_groups.declarations import catalog_digest
from scripts.lib.placement_groups import selection as selectors
from scripts.lib.placement_groups.identity import canonical, hexdigest, key, parse, xxh128


def fields(value, *names):
    if not isinstance(value, dict) or set(value) != set(names):
        raise ValueError(f"expected fields {names}")


def derive(trees, layout, pmul):
    tree = trees["engine"]
    lock = parse(tree.files[sources.LOCK].data)
    return store.Selection(lock["revision"], lock["source_tree_sha256"], layout, selectors.digest(tree), pmul)


def check_catalogs(layout, rows, expected):
    """Validate each scope against ordered pre-dispatch projections, without opening groups."""
    fields(expected, "all", *catalog.CONTEXTS)
    generic = {row["request"]["name"]: row["request"]["recipe"]["projection"]
               for row in rows if "/programs/" in row["request"]["name"]}
    for scope in ("all", *catalog.CONTEXTS):
        view = layout[scope]
        fields(view, "runs", "capacities", "families", "family_capacities")
        counts = Counter()
        previous = None
        for name, count in view["runs"]:
            if name == previous or not name.startswith(scope + "/programs/") or type(count) is not int or count <= 0:
                raise ValueError(f"invalid program run for {scope}")
            previous = name
            counts[name] += count
        parts = {name: part for name, part in generic.items() if name.startswith(scope + "/programs/")}
        if not parts or counts != {name: len(part["programs"]) for name, part in parts.items()}:
            raise ValueError(f"program inventory differs for {scope}")
        for field in ("families", "family_capacities"):
            names = [name for part in parts.values() for name in part[field]]
            if len(set(names)) != len(names) or sorted(names) != sorted(view[field]):
                raise ValueError(f"{field} inventory differs for {scope}")
        positions, programs = Counter(), []
        for name, count in view["runs"]:
            start = positions[name]
            positions[name] += count
            programs.extend(parts[name]["programs"][start:positions[name]])
        if catalog_digest(dict(view, programs=programs)) != hexdigest(expected[scope]):
            raise ValueError(f"catalog order or capacities differ for {scope}")


def bind_jobs(plan, recorded, *, trees=None, attached=True):
    fields(plan, "schema", "selection", "groups", *([] if recorded else ["toolchain", "catalogs_xxh128"]))
    if canonical(plan["schema"]) != b"1" or not isinstance(plan["groups"], list):
        raise ValueError("invalid offline plan")
    selection = store.Selection(**plan["selection"])
    if recorded:
        lock = parse((ROOT / sources.LOCK).read_bytes())
        if (selection.revision, selection.source_tree_sha256) != (lock["revision"], lock["source_tree_sha256"]):
            raise ValueError("offline plan selects a different fork")
    else:
        if trees is None:
            trees = sources.snapshot(ROOT)
        if selection != derive(trees, selection.layout, selection.pmul_aot_inputs):
            raise ValueError("offline selection differs from source snapshot. Check ignored or untracked "
                             "examples/configs/*.config files included locally but absent from the landed Git tree")
        compiler = plan["toolchain"]
        kind = compiler["build_kind"]
        toolchain.host_identity(ROOT, compiler, kind)
        jobs = parse(trees["engine"].files[recipes.JOBS].data)
        packages = {}
        for scope, generic in (("all", ("programs",)), ("v4", catalog.CONTEXTS)):
            for row in jobs[scope]:
                if row[0] in generic:
                    continue
                name = scope + "/" + row[0]
                if name in packages:
                    raise ValueError(f"duplicate package {name}")
                packages[name] = row
        if selection.layout["packages"] != list(packages):
            raise ValueError("package inventory differs from placement jobs")

    bound = []
    for row in plan["groups"]:
        if recorded:
            fields(row, "job", "receipt_xxh128")
            job = store.Job(**row["job"])
        else:
            fields(row, "request", "phases", "job_xxh128", *(["receipt_xxh128"] if attached else []))
            request = row["request"]
            name = request["name"]
            if "/programs/" in name:
                fields(request, "name", "owner", "recipe", "labels")
            else:
                fields(request, "name", "owner", "recipe")
                package = packages[name]
                local, exporter, args = package
                if request["owner"] != catalog.package_owner(package) or request["recipe"] != [exporter, args, local]:
                    raise ValueError("package differs from checked-in invocation")
            job = queries.bind_job(trees, row["phases"], request, compiler, kind)
            if job.identity() != hexdigest(row["job_xxh128"]):
                raise ValueError(f"stale discovery declaration for {job.name}")
        bound.append(job)
    if not recorded:
        check_catalogs(selection.layout, plan["groups"], plan["catalogs_xxh128"])
    selection.validate_jobs(bound)
    return selection, bound


def bind(plan, recorded, *, trees=None):
    selection, jobs = bind_jobs(plan, recorded, trees=trees)
    return selection, [store.Group(job, hexdigest(row["receipt_xxh128"]))
                       for job, row in zip(jobs, plan["groups"], strict=True)]


def reviewed(raw, digest):
    if xxh128(raw) != hexdigest(digest):
        raise ValueError("declaration digest mismatch")
    doc = parse(raw)
    fields(doc, "schema", "layout", "toolchain", "groups", "catalogs_xxh128")
    return doc


def write_new(path, data):
    # Link a complete file without overwriting a previous result or following a symlink.
    with tempfile.NamedTemporaryFile(dir=path.parent) as staging:
        staging.write(data)
        staging.flush()
        os.link(staging.name, path)


def declare(args):
    raw = args.inputs.read_bytes()
    if xxh128(raw) != hexdigest(args.inputs_xxh128):
        raise ValueError("reviewed input digest mismatch")
    inputs = parse(raw)
    toolchain.host_identity(ROOT, inputs["toolchain"], inputs["toolchain"]["build_kind"])
    doc = declarations.generate(sources.snapshot(ROOT), inputs)
    check_catalogs(doc["layout"], doc["groups"], doc["catalogs_xxh128"])
    data = canonical(doc)
    write_new(args.declarations, data)
    return dict(action="declare", groups=len(doc["groups"]), inputs_xxh128=args.inputs_xxh128,
                declarations_xxh128=xxh128(data))


def receipt_map(raw, digest):
    if xxh128(raw) != hexdigest(digest):
        raise ValueError("receipt map digest mismatch")
    receipts = parse(raw)
    if not isinstance(receipts, dict):
        raise ValueError("expected a receipt map")
    return receipts


def attach_receipts(doc, raw, digest):
    receipts = receipt_map(raw, digest)
    if set(receipts) != {row["job_xxh128"] for row in doc["groups"]}:
        raise ValueError("receipt keys differ from declared jobs")
    for row in doc["groups"]:
        fields(row, "request", "phases", "job_xxh128")
        row["receipt_xxh128"] = hexdigest(receipts[row["job_xxh128"]])


def reuse(args):
    doc = reviewed(args.declarations.read_bytes(), args.declarations_xxh128)
    candidates = receipt_map(args.receipts.read_bytes(), args.receipts_xxh128)
    layout = doc.pop("layout")

    def targets():
        trees = sources.snapshot(ROOT)
        selection = derive(trees, layout, {})
        return bind_jobs(dict(doc, selection=asdict(selection)), False, trees=trees, attached=False)

    selection, jobs = targets()
    report = store.plan_reuse(args.stage / "placement-offline", jobs, candidates, verify_skips=args.verify_skips)
    if targets() != (selection, jobs):
        raise ValueError("placement inputs changed during reuse planning")
    subset = canonical(report["reusable"])
    if args.reused_receipts and not report["counts"]["blocked"]:
        write_new(args.reused_receipts, subset)
    return dict(action="reuse", declarations_xxh128=args.declarations_xxh128, receipts_xxh128=args.receipts_xxh128,
                reused_receipts_xxh128=xxh128(subset), selection_xxh128=selection.selection_xxh128, **report)


def plan_set(args):
    raw = args.declarations.read_bytes()
    doc = reviewed(raw, args.declarations_xxh128)
    receipts_raw = args.receipts.read_bytes()
    attach_receipts(doc, receipts_raw, args.receipts_xxh128)
    trees = sources.snapshot(ROOT)
    packets = selectors.pmul(args.pmul_root, args.pmul_worker)
    doc["selection"] = asdict(derive(trees, doc.pop("layout"), packets))
    selection, groups = bind(doc, False, trees=trees)
    # Preserve exact declaration bytes including whitespace for independent replay.
    envelope = dict(schema=1, selection=doc["selection"],
                    receipts_json=receipts_raw.decode(), receipts_xxh128=args.receipts_xxh128,
                    declarations_json=raw.decode(), declarations_xxh128=args.declarations_xxh128)
    expected_set = key("set", selection.inputs(groups))
    write_new(args.plan, canonical(envelope))
    return dict(action="plan", receipts_xxh128=args.receipts_xxh128, groups=len(groups),
                selection_xxh128=selection.selection_xxh128,
                set_xxh128=expected_set, declarations_xxh128=args.declarations_xxh128)


def bind_plan(args):
    plan = parse(args.plan.read_bytes())
    if args.recorded:
        if args.declarations_xxh128 is not None or args.receipts_xxh128 is not None:
            raise ValueError("recorded evidence has no reviewed declarations or receipt map")
    else:
        fields(plan, "schema", "selection", "receipts_json", "receipts_xxh128",
               "declarations_json", "declarations_xxh128")
        if canonical(plan["schema"]) != b"1" or plan["declarations_xxh128"] != args.declarations_xxh128:
            raise ValueError("supply the matching --declarations-xxh128")
        doc = reviewed(plan["declarations_json"].encode(), args.declarations_xxh128)
        if plan["receipts_xxh128"] != args.receipts_xxh128:
            raise ValueError("supply the matching --receipts-xxh128")
        attach_receipts(doc, plan["receipts_json"].encode(), args.receipts_xxh128)
        if canonical(doc.pop("layout")) != canonical(plan["selection"]["layout"]):
            raise ValueError("layout differs from reviewed declarations")
        plan = dict(doc, selection=plan["selection"])

    def checked():
        selection, groups = bind(plan, args.recorded)
        if key("set", selection.inputs(groups)) != hexdigest(args.set_xxh128):
            raise ValueError("offline set key mismatch")
        return selection, groups

    return checked


def run(args):
    if args.action == "declare":
        return declare(args)
    if args.action == "reuse":
        return reuse(args)
    if args.action == "plan":
        return plan_set(args)
    root = args.stage / "placement-offline"
    checked = bind_plan(args)
    selection, groups = checked()
    copied = {}
    if args.action == "replicate":
        snapshot, copied = store.replicate(root, args.destination / "placement-offline", selection, groups,
                                           args.receipt_xxh128, before_seal=checked)
    elif args.action == "verify":
        snapshot = store.read(root, selection, groups, args.receipt_xxh128)
        checked()
    else:
        if bool(args.pmul_root) != bool(args.pmul_worker):
            raise ValueError("supply both PMUL paths together")
        packets = (args.pmul_root, args.pmul_worker) if args.pmul_root else None
        snapshot = store.publish(root, selection, groups, packets=packets, verify=True, before_seal=checked)
    if snapshot.receipt_bytes > store.BUDGET:
        raise ValueError("placement receipts exceed 5 MiB")
    return dict(action=args.action, recorded=args.recorded, groups=len(groups), views=len(snapshot.files),
                declarations_xxh128=args.declarations_xxh128, receipts_xxh128=args.receipts_xxh128,
                set_xxh128=snapshot.directory.name, receipt_xxh128=snapshot.receipt_xxh128,
                receipt_bytes=snapshot.receipt_bytes, receipt_budget=store.BUDGET,
                receipt_warning=snapshot.receipt_bytes * 5 > store.BUDGET * 4, **copied)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--stage", type=Path, required=True)
    common.add_argument("--plan", type=Path, required=True)
    common.add_argument("--set-xxh128", required=True)
    common.add_argument("--declarations-xxh128", help="required for a reviewed plan")
    common.add_argument("--receipts-xxh128", help="required for a reviewed plan")
    common.add_argument("--recorded", action="store_true", help="use archived job identities without discovery")
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("declare", help="generate requests from reviewed pre-dispatch inputs")
    generate.add_argument("--inputs", type=Path, required=True)
    generate.add_argument("--inputs-xxh128", required=True)
    generate.add_argument("--declarations", type=Path, required=True)
    pinned = argparse.ArgumentParser(add_help=False)
    pinned.add_argument("--declarations", type=Path, required=True)
    pinned.add_argument("--declarations-xxh128", required=True)
    pinned.add_argument("--receipts", type=Path, required=True)
    pinned.add_argument("--receipts-xxh128", required=True)
    reuse_cmd = commands.add_parser("reuse", parents=[pinned], help="verify reuse candidates before dispatch")
    reuse_cmd.add_argument("--stage", type=Path, required=True)
    reuse_cmd.add_argument("--verify-skips", action="store_true")
    reuse_cmd.add_argument("--reused-receipts", type=Path, help="write a new map of verified hits")
    plan = commands.add_parser("plan", parents=[pinned], help="derive a new plan from independently pinned declarations")
    plan.add_argument("--plan", type=Path, required=True)
    plan.add_argument("--pmul-root", type=Path)
    plan.add_argument("--pmul-worker", type=Path)
    assemble = commands.add_parser("assemble", parents=[common])
    assemble.add_argument("--pmul-root", type=Path)
    assemble.add_argument("--pmul-worker", type=Path)
    verify = commands.add_parser("verify", parents=[common])
    verify.add_argument("--receipt-xxh128", required=True)
    replicate = commands.add_parser("replicate", parents=[common], help="copy missing seals into a private stage")
    replicate.add_argument("--receipt-xxh128", required=True)
    replicate.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            result = run(args)
    except (OSError, LookupError, ValueError, TypeError, AttributeError, struct.error,
            subprocess.SubprocessError, RuntimeError) as exc:
        parser.error(str(exc))
    print(canonical(result).decode())
    if args.action == "reuse" and result["counts"]["blocked"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
