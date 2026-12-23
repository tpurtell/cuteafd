#!/usr/bin/env python3
"""Stage a CPU planner companion from two verified WIP native export directories.

Run 'stage --programs <publication>/share/PROGRAMS.json --source <native source>
--coordinator <SM120 output> --spark <SM121 output>' once for a pair built from
the same source. Copy the printed directory intact under the same store on both
gate hosts. The installed sweep resolves it against the selected publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/lib"))
import cuteafd_paths
import placement_publications

LOCK = ROOT / "third_party/sparkinfer.lock.json"
KIT = runpy.run_path(str(ROOT / "scripts/build/package-qwen4moe-program-kit.py"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_sources(root):
    hashes = subprocess.check_output([sys.executable, "-I", ROOT / "scripts/build/native-key-files.py", root])
    return hashlib.sha256(hashes).hexdigest()


def verify(directory, role, *, paired=False, library=None):
    manifest = directory / "PROGRAMS.json"
    if json.loads(manifest.read_bytes())["sparkinfer_revision"] != json.loads(LOCK.read_bytes())["revision"]:
        raise ValueError(f"{manifest}: SparkInfer revision mismatch")
    KIT["verify_kit"](role=role, manifest_path=manifest, kit_dir=directory / "qwen4moe",
                      native_lib_path=library,
                      sparkinfer_lock_path=LOCK, require_spark=paired, require_compact_core=paired)


def stage(args, destination, binding):
    if native_sources(args.source) != binding["native_sources"]:
        raise ValueError("native export source differs from checkout")
    subprocess.run([sys.executable, "-I", ROOT / "scripts/build/verify-sparkinfer-source.py",
                    "--lock", LOCK, "--source", args.source / "third_party/sparkinfer"],
                   check=True, stdout=sys.stderr)
    verify(args.spark, "spark", library=args.spark / "libcuteafd_native.so")
    subprocess.run([sys.executable, "-I", ROOT / "scripts/build/assert-build-filesystem.py", destination], check=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        shutil.copytree(args.coordinator / "qwen4moe", bundle / "qwen4moe")
        shutil.copyfile(args.coordinator / "PROGRAMS.json", bundle / "PROGRAMS.json")
        verify(bundle, "coordinator", library=args.coordinator / "libcuteafd_native.so")
        KIT["attach_spark_role"](
            kit_dir=bundle / "qwen4moe",
            spark_receipt_path=args.spark / "qwen4moe/roles/spark/role-receipt.json",
            spark_manifest_path=args.spark / "PROGRAMS.json",
            spark_native_lib_path=args.spark / "libcuteafd_native.so")
        verify(bundle, "coordinator", paired=True)
        metadata = dict(binding, kit_sha256=sha(bundle / "qwen4moe/kit.json"))
        (bundle / "binding.json").write_text(json.dumps(metadata, sort_keys=True) + "\n")
        bundle.rename(destination)
    print(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, default=cuteafd_paths.builds_root(ROOT) / "qwen4moe-placement-inputs")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("stage")
    resolve = commands.add_parser("resolve")
    for command in (build, resolve):
        command.add_argument("--programs", type=Path, required=True)
    for name in ("source", "coordinator", "spark"):
        build.add_argument("--" + name, type=Path, required=True)
    resolve.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # The Rust sweep validates its full selected publication before resolving.
    programs = args.programs.resolve(strict=True)
    if programs.parts[-2:] != ("share", "PROGRAMS.json"):
        raise ValueError(f"{programs}: expected a placement publication's share/PROGRAMS.json")
    fingerprint = placement_publications.checkout_fingerprints(ROOT)["all"]
    if json.loads(programs.read_bytes())["sparkinfer_revision"] != fingerprint["sparkinfer_revision"]:
        raise ValueError(f"{programs}: placement pin mismatch")
    binding = dict(schema=1, placement_key=placement_publications.inputs_key(fingerprint),
                   programs_sha256=sha(programs), native_sources=native_sources(ROOT))
    key = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    bundle = args.store / key
    if args.command == "stage":
        publication = programs.parent.parent
        if (publication / "INPUTS.json").exists():
            recorded = placement_publications.recorded_fingerprint(publication)
            if not recorded or placement_publications.inputs_key(recorded) != binding["placement_key"]:
                raise ValueError(f"{publication}: placement inputs differ from checkout")
        elif not (publication.name == "all" and (publication.parent / "SET.json").is_file()):
            raise ValueError(f"{publication}: missing placement provenance")
        stage(args, bundle, binding)
        return
    try:
        bundle.lstat()
    except FileNotFoundError:
        print(f"Qwen4 MoE companion absent at {bundle}; missing opt-in programs remain exempt", file=sys.stderr)
        return
    # Validate the private copy the planner actually consumes. Its EXL3 inputs
    # always come from the selected publication, never from a WIP export.
    output = args.output
    shutil.copytree(bundle / "qwen4moe", output / "qwen4moe")
    shutil.copyfile(bundle / "PROGRAMS.json", output / "PROGRAMS.json")
    if json.loads((bundle / "binding.json").read_bytes()) != dict(binding, kit_sha256=sha(output / "qwen4moe/kit.json")):
        raise ValueError(f"{bundle}: Qwen4 MoE companion binding mismatch")
    verify(output, "coordinator", paired=True)
    (output / "exl3").symlink_to(programs.with_name("exl3").resolve(strict=True), target_is_directory=True)
    print(f"Verified Qwen4 MoE companion {bundle}, kit sha256={sha(output / 'qwen4moe/kit.json')}", file=sys.stderr)


if __name__ == "__main__":
    main()
