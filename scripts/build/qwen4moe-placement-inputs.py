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


def dense_rows(path, dense):
    # Bind by the same policy keys as CompactCore. A multi-family union may
    # deduplicate a shape under another family's symbol (e.g. GLM's TP2 Q).
    manifest = document(path)
    family = manifest["families"]["dense_trellis_k6"]
    architectures = family["architectures"]
    for key in ("abi_version", "fitq_abi"):
        if type(family.get(key)) is not int or family[key] != 1:
            raise ValueError(f"{path}: unsupported dense_trellis_k6 {key}")
    if not isinstance(architectures, list) or "qwen4moe" not in architectures:
        raise ValueError(f"{path}: missing dense_trellis_k6 Qwen4 MoE architecture")

    programs = {}
    for row in manifest["programs"]:
        if row["family"] == "dense_trellis_k6":
            name = row["name"]
            if name in programs:
                raise ValueError(f"{path}: duplicate dense program {name}")
            programs[name] = row

    def abi(item):
        return {k: v for k, v in item.items() if k not in ("name", "entry", "object_sha256")}

    def program(stem, op, **params):
        name = "dense_trellis_k6_" + stem
        row = programs.get(name)
        if not row or row.get("op") != op:
            raise ValueError(f"{path}: missing or incorrect {op} program {name}")
        for key, value in params.items():
            if canonical(row["params"].get(key)) != canonical(value):
                raise ValueError(f"{path}: {name} ({op}) needs params.{key}={value}")
        # The WIP union can also include a live-row transform. Its only
        # differences are the live flag and the final live-rows pointer.
        exact = abi(row)
        if op in ("trellis_input", "trellis_output") and name + "_live" in programs:
            live = abi(programs[name + "_live"])
            twin = dict(exact, params=dict(row["params"], live_rows=True),
                        geometry=dict(row["geometry"], live_rows=True),
                        pointers=[*row["pointers"], dict(name="live_rows_ptr", dtype="int32", shape="[1]", role="in")])
            if canonical(live) != canonical(twin):
                raise ValueError(f"{path}: live-row dense transform differs from {name}")
        return exact

    def shape(p):
        return p["input_features"], p["output_features"], p["sharded_side"]

    # Qwen owns side-1 geometries only. Follow input and output transforms
    # independently through each policy, even when their widths overlap.
    shapes = {shape(p) for p in dense["row_policies"](("qwen4moe",))}
    policies = [p for p in family["row_policies"] if shape(p) in shapes]
    # Regenerate aliases in this union's order before comparing ABIs across
    # unions. The placement exporter does not request optional FITQ A8 decode.
    base = [{k: v for k, v in p.items() if k not in ("a8_decode_input", "a8_decode_program")} for p in policies]
    recipe = [p for p in dense["row_policies"](architectures) if shape(p) in shapes]
    if canonical(base) != canonical(recipe):
        raise ValueError(f"{path}: invalid Qwen4 MoE dense_trellis_k6 row_policies")

    rows = []
    decode_rows = dense["FITQ_A8_DECODE_MAX_ROWS"]
    for p in policies:
        k, n, side = shape(p)
        book, bits = p["codebook"], p.get("bits", 6)
        projection = dict(input_features=k, output_features=n, sharded_side=side)
        steps = [program(p["native_input"], "trellis_input", features=k),
                 program(p["output_program"], "trellis_output", features=n),
                 program(p["native_program"], "trellis_linear", **projection)]
        for field, op in (("fused_program", "trellis_linear_fused"), ("a8_program", "trellis_linear_fitq_h128_a8")):
            if field in p:
                steps.append(program(p[field], op, **projection))
        rows.append(canonical([k, n, side, bits, book, steps]))
        if "a8_decode_input" in p or "a8_decode_program" in p:
            program(p["a8_decode_input"], "trellis_input_fitq_a8_decode",
                    input_features=k, codebook=book, max_rows=decode_rows)
            program(p["a8_decode_program"], "trellis_linear_fitq_a8_decode_prequant",
                    **projection, bits=bits, codebook=book, fitq_abi=family["fitq_abi"], max_rows=decode_rows)

    # These WIP-only stacks have vector output widths, and the joined activation
    # has no projection parameters. They are separate from the MUL1 price table.
    stacks = {stem: (k, list(widths), counters)
              for stem, k, widths, counters in dense["A8_DECODE_STACKS"]["qwen4moe"]}
    for stack in family.get("a8_decode_stacks", []):
        if stack["stack"] not in stacks:
            continue
        k, widths, counters = stacks[stack["stack"]]
        if stack["output_widths"] != widths or stack["input_features"] != k:
            raise ValueError(f"{path}: incorrect Qwen4 MoE A8 stack widths")
        program(stack["input_program"], "trellis_input_fitq_a8_decode", input_features=k,
                output_features=stack["input_owner"], codebook=stack["codebook"], max_rows=decode_rows)
        program(stack["core_program"], "trellis_linear_fitq_a8_decode_stacked", input_features=k,
                output_widths=widths, codebook=stack["codebook"], counter_owner=counters,
                fitq_abi=family["fitq_abi"], max_rows=decode_rows)
        program(stack["output_program"], "trellis_output_stacked", widths=widths, max_rows=decode_rows)
        if stack["stack"] == "shared_gate_up":
            program(dense["QWEN4MOE_JOINED_ACT"], "qwen4moe_shared_act_joined")

    for field, op, stems in (
        ("v41_programs", "v41_core", dense["v41_program_names"](("qwen4moe",), 120)),
        ("mul1_programs", "mul1_decode", dense["mul1_program_names"](("qwen4moe",), 120)),
    ):
        if not stems or not isinstance(family.get(field), list):
            raise ValueError(f"{path}: missing {field} for Qwen4 MoE")
        for name in stems:
            if family[field].count(name) != 1:
                raise ValueError(f"{path}: expected {name} once in {field}")
            rows.append(canonical([name, program(name, op)]))
    return sorted(rows)


def check_dense(selected, candidate):
    dense = runpy.run_path(str(ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py"))

    def read(path):
        try:
            return dense_rows(path, dense)
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError(f"{path}: malformed Qwen4 MoE dense_trellis_k6 record: {error}") from error

    if read(selected) != read(candidate):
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
        source = slot / "workspace"
        store._directory(source)
        runpy.run_path(str(BUILD / "wip-slot-reuse.py"))["verify"](slot, meta["build_key"])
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
