#!/usr/bin/env python3
"""Link or verify the Ling class banks: the Spark EXL3 union, or the coordinator's NextN FP8 kit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python/tools/lib"), str(ROOT / "python/tools/aot")]
import ling3_decode_package as ling  # noqa: E402

FORMAT = "exl3-k45-mul1"


def spark_banks(worlds):
    if not worlds or any(type(w) is not int or not 1 <= w <= 8 for w in worlds):
        raise ValueError("Ling Spark worlds must be in 1..8")
    return [bank for bank in ling.worklist()
            if bank.role == "spark" and bank.format == FORMAT and bank.world in worlds]


def nextn_bank():
    """The one bank the native NextN drafter's routed experts run on the coordinator."""
    return ling.LingDecodeIdentity("fp8", "rtx", 1, 1280, "once0-v1")


def link_args(build_dir):
    # CMake resolves the target-specific compiler, CUDA libs and CuTe DSL runtime.
    cxx, include, libdir, driver, runtime = (build_dir / "ling3-link.txt").read_text().splitlines()
    for path in (cxx, include, Path(libdir) / "libcudart.so", driver, runtime):
        if not Path(path).exists():
            raise ValueError(f"missing Ling link input: {path}")
    return SimpleNamespace(cxx=cxx, cuda_include=Path(include), cuda_libdir=Path(libdir),
                           cuda_driver=Path(driver), runtime=Path(runtime))


def build_bank(bank, work: Path, output: Path, links, revision: str, tree: str):
    payload, = ling.candidate_worklist(work, revision, tree, format=bank.format, role=bank.role, world=bank.world,
                                       width=bank.width, activation_class=bank.activation_class, prefill=bank.prefill)
    subprocess.run([sys.executable, str(ROOT / "scripts/build/compare-sm-exports.py"), "--_worker", json.dumps(payload)],
                   check=True, cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_SOURCE_ROOT=str(ROOT)))
    plan = ling.prepare_link(payload, output, links)
    destination = Path(plan["destination"])
    destination.mkdir(parents=True)
    for command in plan["commands"]:
        Path(command[command.index("-o") + 1]).parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, check=True)
    for name, source in plan["copy_files"].items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    ling.seal_link_receipt(payload, output, links, plan)


def read_union(manifest):
    union = json.loads(manifest.read_text())
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    if (type(union.get("schema")) is not int or union["schema"] != 1 or not isinstance(union.get("programs"), list)
            or union.get("capability", [12, 1]) != [12, 1]
            or union.get("sparkinfer_revision", lock["revision"]) != lock["revision"]):
        raise ValueError("expected an SM121 PROGRAMS.json at the pinned SparkInfer revision")
    return union, lock["revision"], lock["source_tree_sha256"]


def bank_index(root, banks, revision, tree):
    # These DSOs have a separate class ABI. They are indexed alongside, not
    # dispatched through, the native library's program table.
    actual = ling._installed_files(root)
    expected = {f"{b.artifact_directory}/{name}" for b in banks for name in ling.bank_files(b)}
    if actual != expected:
        raise ValueError(f"Ling Spark bank inventory mismatch: {sorted(actual ^ expected)}")
    return ling.kit_document("spark", revision, tree, [
        ling.kit_entry(bank, ling._sealed_bank_files(root, bank, revision, tree)) for bank in banks])


def verify(manifest: Path, worlds: list[int]):
    union, revision, tree = read_union(manifest)
    expected = bank_index(manifest.resolve().parent / "ling3", spark_banks(worlds), revision, tree)
    if union.get("capability") != [12, 1] or union.get("sparkinfer_revision") != revision:
        raise ValueError("Ling Spark union lacks SM121 provenance")
    if ling.kit_digest(union.get("ling3_spark")) != ling.kit_digest(expected):
        raise ValueError("Ling Spark union does not match sealed banks")
    return expected


def package(manifest, worlds, build_dir):
    union, revision, tree = read_union(manifest)
    # A Ling-only WIP build starts with the empty PROGRAMS.json stub.
    union.update(capability=[12, 1], sparkinfer_revision=revision)
    banks = spark_banks(worlds)
    links = link_args(build_dir)
    output = ling.candidate_root(manifest.parent) / "ling3"
    build_dir = build_dir.resolve()
    manifest = manifest.absolute()
    with tempfile.TemporaryDirectory(dir=build_dir, prefix="ling3-") as work, \
            tempfile.TemporaryDirectory(dir=manifest.parent, prefix=".ling3-") as stage:
        root = Path(stage) / "ling3"
        for bank in banks:
            build_bank(bank, Path(work), root, links, revision, tree)
        union["ling3_spark"] = bank_index(root, banks, revision, tree)
        staged = Path(stage) / "PROGRAMS.json"
        staged.write_text(json.dumps(union, indent=2) + "\n")
        if output.exists():
            shutil.rmtree(output)
        root.rename(output)
        staged.replace(manifest)


def verify_nextn(manifest: Path):
    root, bank = manifest.resolve().parent / "ling3", nextn_bank()
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    revision, tree = lock["revision"], lock["source_tree_sha256"]
    files = ling._sealed_bank_files(root, bank, revision, tree)
    expected = ling.kit_document("rtx", revision, tree, [ling.kit_entry(bank, files)])
    if json.loads((root / "rtx" / ling.KIT_FILE).read_text()) != expected:
        raise ValueError("Ling NextN kit does not match its sealed bank")
    return expected


def package_nextn(manifest, build_dir):
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    links, bank = link_args(build_dir), nextn_bank()
    output = ling.candidate_root(manifest.parent) / "ling3"
    with tempfile.TemporaryDirectory(dir=build_dir.resolve(), prefix="ling3-") as work, \
            tempfile.TemporaryDirectory(dir=output.parent, prefix=".ling3-") as stage:
        root = Path(stage) / "ling3"
        build_bank(bank, Path(work), root, links, lock["revision"], lock["source_tree_sha256"])
        ling.publish_kit("rtx", root, [bank])
        if output.exists():
            shutil.rmtree(output)
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--worlds", help="comma-separated Spark rank counts")
    target.add_argument("--nextn", action="store_true", help="the coordinator's NextN expert kit")
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-dir", type=Path, help="native CMake build directory")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.nextn:
        if not args.verify:
            package_nextn(args.manifest, args.build_dir)
        print(f"Ling NextN kit {ling.kit_digest(verify_nextn(args.manifest))}")
        return
    worlds = [int(w) for w in args.worlds.split(",")]
    if not args.verify:
        package(args.manifest, worlds, args.build_dir)
    kit = verify(args.manifest, worlds)
    print(f"Ling Spark union {ling.kit_digest(kit)}: {len(kit['banks'])} banks")


if __name__ == "__main__":
    main()
