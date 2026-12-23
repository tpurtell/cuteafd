#!/usr/bin/env python3
"""Stage Qwen4 MoE planner inputs from sealed WIP slots.

Use stage --programs <publication>/share/PROGRAMS.json --coordinator <coordinator
slot> --spark <spark-expert slot> [--placement-release <grouped release>].
An export-only Spark native-store entry must also carry its exact NATIVE_KEY_INPUTS
(the bytes hashed by wip_native_key). Copy the printed immutable directory under
the same store on both hosts. cpu-gate --full --require-qwen4moe checks presence.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import runpy
import stat
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
import cuteafd_paths
import placement_publications
import placement_switch
from placement_groups import store
from placement_groups.identity import canonical, parse, relative

ROOT = Path(os.environ.get("CUTEAFD_SOURCE_ROOT") or cuteafd_paths.linked_worktree_root(ROOT) or ROOT).resolve()
BUILD = ROOT / "scripts/build"
LOCK = "third_party/sparkinfer.lock.json"
KIT = runpy.run_path(str(BUILD / "package-qwen4moe-program-kit.py"))
PROGRAMS = "PROGRAMS.json"
MARKER = "binding.json"
# Pin the kit's ABI and exporter. Selection and the dense catalog are checked
# independently on each use, including after a placement reattestation.
SOURCES = (LOCK, "scripts/build/package-qwen4moe-program-kit.py",
           "python/tools/aot/export_b12x_dsv4_aot.py", "python/tools/aot/live_programs/qwen4moe.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def plain(path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"expected regular file: {path}")
    return path.read_bytes()


def document(path):
    try:
        result = parse(plain(path))
        if not isinstance(result, dict):
            raise ValueError("expected JSON object")
        return result
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def binding(source):
    return dict(schema=2, sources={name: sha(plain(source / name)) for name in SOURCES})


def exl3(share):
    store._directory(share)
    directory = share / "exl3"
    store._directory(directory)
    files = {}
    for path in directory.rglob("*"):
        if not stat.S_ISDIR(path.lstat().st_mode):
            files[str(path.relative_to(share))] = plain(path)
    if not files:
        raise ValueError(f"empty EXL3 inventory: {directory}")
    return files


def publication(programs, release, fingerprints):
    """Authenticate the requested publication, even when staging outside cpu-gate."""
    root = programs.parent.parent
    if release:
        if root.name != "all" or len(root.parents) < 4:
            raise ValueError(f"{root}: expected grouped all publication")
        builds = root.parents[3]
        doc = placement_switch.install(builds, release, deep=True)
        expected = builds / "placement-sets/sets" / doc["set"] / "all"
        if root != expected or canonical(doc["fingerprints"]) != canonical(fingerprints):
            raise ValueError(f"{root}: grouped release differs from selected checkout or publication")
        return
    if root.name == "all" and (root.parent / "SET.json").is_file():
        raise ValueError(f"{root}: grouped placement requires --placement-release")
    receipt = document(root / "INPUTS.json")
    if (type(receipt.get("schema")) is not int or receipt["schema"] != 1
            or placement_publications.inputs_key(receipt) != placement_publications.inputs_key(fingerprints["all"])):
        raise ValueError(f"{root}: stale placement provenance")
    actual = {"share/" + name: sha(data) for name, data in exl3(programs.parent).items()}
    actual["share/PROGRAMS.json"] = sha(plain(programs))
    recorded = {name: digest for name, digest in receipt.get("files", {}).items()
                if name == "share/PROGRAMS.json" or name.startswith("share/exl3/")}
    if actual != recorded:
        raise ValueError(f"{root}: placement PROGRAMS or EXL3 checksum mismatch")
    if document(programs).get("sparkinfer_revision") != fingerprints["all"]["sparkinfer_revision"]:
        raise ValueError(f"{programs}: placement pin mismatch")


def dense_rows(path, shapes):
    # The native union deduplicates equal shapes under the first contributing
    # family. Symbols and object hashes depend on that label, planner ABI does not.
    rows, live = [], []
    widths = {width for shape in shapes for width in shape}
    for row in document(path)["programs"]:
        if row["family"] != "dense_trellis_k6":
            continue
        params = row["params"]
        if row["op"] == "v41_core":
            continue
        transform = row["op"] in {"trellis_input", "trellis_output"}
        fields = ("features",) if transform else ("input_features", "output_features")
        for field in fields:
            if type(params.get(field)) is not int or params[field] <= 0:
                raise ValueError(f"{path}: {row['name']} ({row['op']}) needs positive params.{field}")
        if not (params["features"] in widths if transform else tuple(params[k] for k in fields) in shapes):
            continue
        abi = {k: v for k, v in row.items() if k not in ("name", "entry", "object_sha256")}
        # The WIP union also exports live-row transforms. Verify the extra
        # pointer and require the entire remaining ABI to match a static row.
        if params.get("live_rows") is True:
            abi["params"] = dict(params)
            abi["geometry"] = dict(row["geometry"])
            abi["pointers"] = list(row["pointers"])
            del abi["params"]["live_rows"]
            if (abi["geometry"].pop("live_rows") is not True or abi["pointers"].pop() !=
                    {"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}):
                raise ValueError("invalid live-row dense transform")
            live.append(canonical(abi))
        else:
            rows.append(canonical(abi))
    if not set(live) <= set(rows):
        raise ValueError("live-row dense transform differs from static ABI")
    return sorted(rows)


def check_dense(selected, candidate):
    dense = runpy.run_path(str(ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py"))
    shapes = {(i, o) for _, i, o, _ in (*dense["QWEN4MOE_SHAPES"], dense["QWEN4MOE_MTP_FC"])}
    expected = dense_rows(selected, shapes)
    if not expected or dense_rows(candidate, shapes) != expected:
        raise ValueError(f"{candidate}: Qwen4 MoE dense_trellis_k6 differs from {selected}")


def verify(directory, role, *, paired=False, native=False):
    manifest = directory / PROGRAMS
    if document(manifest).get("sparkinfer_revision") != document(ROOT / LOCK)["revision"]:
        raise ValueError(f"{manifest}: SparkInfer revision mismatch")
    KIT["verify_kit"](role=role, manifest_path=manifest, kit_dir=directory / "qwen4moe",
                      native_lib_path=directory / "libcuteafd_native.so" if native else None,
                      sparkinfer_lock_path=ROOT / LOCK, require_spark=paired, require_compact_core=paired)


def native_inputs(source):
    return subprocess.check_output([sys.executable, "-I", BUILD / "native-key-files.py", source])


def producer(slot, role, source=None):
    """Return the sealed source, output and SHA inventory for one role."""
    store._directory(slot)
    if role == "spark" and not os.path.lexists(slot / "META.json"):
        # A native-only export has no Rust slot. Replay the native key's source
        # suffix against the verified coordinator snapshot used for both builds.
        inputs = plain(slot / "NATIVE_KEY_INPUTS")
        hashes = native_inputs(source)
        if (sha(inputs) != slot.name or plain(slot / "COMPLETE") != (slot.name + "\n").encode()
                or not inputs.startswith(b"schema 3\nrole expert\narch 121 aarch64\n")
                or not inputs.endswith(plain(source / LOCK) + hashes)):
            raise ValueError(f"{slot}: Spark native cache key does not bind this source")
        output, sums = slot / "output", slot / "NATIVE_SHA256SUMS"
    else:
        meta = document(slot / "META.json")
        if meta.get("role") != ("spark-expert" if role == "spark" else "coordinator") or not meta.get("build_key"):
            raise ValueError(f"{slot}: wrong WIP role or missing key")
        runpy.run_path(str(BUILD / "wip-slot-reuse.py"))["verify"](slot, meta["build_key"])
        source = slot / "workspace"
        # Full native closure at production, scoped Qwen identity at consumption.
        subprocess.run([sys.executable, "-I", BUILD / "verify-sparkinfer-source.py",
                        "--source", source / "third_party/sparkinfer", "--lock", ROOT / LOCK],
                       check=True, stdout=sys.stderr)
        recorded = checksums(slot / "SOURCE_SHA256SUMS")
        if (native_inputs(source) != native_inputs(ROOT) or binding(source) != binding(ROOT)
                or any(recorded.get(name) != sha(plain(source / name)) for name in SOURCES)):
            raise ValueError(f"{slot}: native Qwen4 MoE inputs differ from sealed checkout")
        output = source / ".cuteafd-wip"
        sums = output / "ARTIFACT_SHA256SUMS"
    return source, output, checksums(sums)


def checksums(sums):
    hashes = {}
    for line in plain(sums).decode().splitlines():
        digest, name = line.split(maxsplit=1)
        name = relative(name.removeprefix("./"))
        if name in hashes:
            raise ValueError(f"{sums}: duplicate checksum for {name}")
        hashes[name] = digest
    return hashes


def copy_role(directory, slot, role, source=None):
    source, output, hashes = producer(slot, role, source)
    names = [PROGRAMS, "libcuteafd_native.so", "qwen4moe/kit.json", f"qwen4moe/roles/{role}/role-receipt.json"]
    if role == "coordinator":
        names.append("qwen4moe/core/core-receipt.json")
        if "qwen4moe/roles/spark/role-receipt.json" in hashes:
            names.append("qwen4moe/roles/spark/role-receipt.json")
    for name in names:
        store._parent(output, *Path(name).parts[:-1])
        data = plain(output / name)
        if sha(data) != hashes.get(name):
            raise ValueError(f"{slot}: missing or stale producer checksum for {name}")
        target = directory / name
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_bytes(data)
        if name.endswith(".json"):
            document(target)
    verify(directory, role, native=True)
    return source


def stage(args, destination, expected, programs):
    runpy.run_path(str(BUILD / "export-placement-inputs.py"))["refuse_current"](destination)
    subprocess.run([sys.executable, "-I", BUILD / "assert-build-filesystem.py", destination], check=True)
    parent = store._parent(destination.parent.parent, destination.parent.name, create=True)
    if os.path.lexists(destination):
        raise FileExistsError(destination)
    publication(programs, args.placement_release, placement_publications.checkout_fingerprints(ROOT))
    with tempfile.TemporaryDirectory(dir=parent) as temporary:
        bundle, spark = Path(temporary) / "coordinator", Path(temporary) / "spark"
        source = copy_role(bundle, args.coordinator, "coordinator")
        copy_role(spark, args.spark, "spark", source)
        KIT["attach_spark_role"](
            kit_dir=bundle / "qwen4moe",
            spark_receipt_path=spark / "qwen4moe/roles/spark/role-receipt.json",
            spark_manifest_path=spark / PROGRAMS, spark_native_lib_path=spark / "libcuteafd_native.so")
        verify(bundle, "coordinator", paired=True)
        check_dense(programs, bundle / PROGRAMS)
        files = {str(path.relative_to(bundle)): plain(path) for path in bundle.rglob("*.json")}
        store._install(destination, MARKER, expected, files, [])
    print(destination)


def resolve(bundle, expected, programs, output):
    """The caller has validated the full publication via validate_placement_inputs."""
    try:
        bundle.lstat()
    except FileNotFoundError:
        print(f"Qwen4 MoE companion absent at {bundle}. Missing opt-in programs remain exempt.", file=sys.stderr)
        return
    if os.path.lexists(output):
        raise FileExistsError(output)
    _, files = store._read(bundle, MARKER, expected)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        private = Path(temporary)
        for name, data in files.items():
            if name != PROGRAMS and not name.startswith("qwen4moe/"):
                raise ValueError(f"{bundle}: unexpected file {name}")
            path = private / relative(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            document(path)
        verify(private, "coordinator", paired=True)
        check_dense(programs, private / PROGRAMS)
    store._install(output, MARKER, expected, {**files, **exl3(programs.parent)}, [])
    print(f"Verified Qwen4 MoE companion {bundle}, kit sha256={sha(files['qwen4moe/kit.json'])}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=cuteafd_paths.builds_root(ROOT) / "qwen4moe-placement-inputs")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("stage")
    select = commands.add_parser("resolve")
    for command in (build, select):
        command.add_argument("--programs", type=Path, required=True)
    build.add_argument("--placement-release")
    for name in ("coordinator", "spark"):
        build.add_argument("--" + name, type=Path, required=True)
    select.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    programs = args.programs.absolute()
    if programs.parts[-2:] != ("share", PROGRAMS):
        parser.error(f"{programs}: expected share/PROGRAMS.json")
    programs = programs.parent.parent.resolve(strict=True) / "share" / PROGRAMS
    expected = binding(ROOT)
    destination = args.store.absolute() / sha(canonical(expected))
    if args.command == "stage":
        stage(args, destination, expected, programs)
    else:
        store._directory(destination.parent)
        resolve(destination, expected, programs, args.output)


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError) as error:
        sys.exit(f"Qwen4 MoE placement inputs: {error}")
