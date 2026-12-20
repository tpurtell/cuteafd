#!/usr/bin/env python3
"""Link or verify the Ling class banks: the Spark union (EXL3 + FP8), or the coordinator's RTX kit."""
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

FORMATS = ling.FORMATS


def spark_banks(worlds):
    if not worlds or any(type(w) is not int or not 1 <= w <= 8 for w in worlds):
        raise ValueError("Ling Spark worlds must be in 1..8")
    return [bank for bank in ling.worklist()
            if bank.role == "spark" and bank.format in FORMATS and bank.world in worlds]


def rtx_banks():
    """Every RTX onboarding and NextN bank: TP1 (w1280) and TP2 (w640) across EXL3 and FP8."""
    banks = [bank for bank in ling.worklist() if bank.role == "rtx" and bank.format in FORMATS]
    if not banks:
        raise ValueError("Ling has no RTX class banks")
    return banks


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


def read_rtx_pin(manifest: Path):
    """Require the coordinator programs and adjoining class banks to share a fork."""
    programs = json.loads(manifest.read_text())
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    if (not isinstance(programs, dict) or type(programs.get("schema")) is not int or programs["schema"] != 1
            or programs.get("capability") != [12, 0] or programs.get("sparkinfer_revision") != lock["revision"]
            or not isinstance(programs.get("programs"), list)):
        raise ValueError("expected an SM120 Ling PROGRAMS.json at the pinned SparkInfer revision")
    if not any(isinstance(p, dict) and p.get("family") == "ling3" for p in programs["programs"]):
        raise ValueError("SM120 Ling PROGRAMS.json requires at least one ling3 family program")
    return lock["revision"], lock["source_tree_sha256"]


def verify_rtx(manifest: Path):
    root, banks = manifest.resolve().parent / "ling3", rtx_banks()
    revision, tree = read_rtx_pin(manifest)
    expected = ling.kit_document("rtx", revision, tree, [
        ling.kit_entry(bank, ling._sealed_bank_files(root, bank, revision, tree)) for bank in banks])
    if json.loads((root / "rtx" / ling.KIT_FILE).read_text()) != expected:
        raise ValueError("Ling RTX kit does not match its sealed banks")
    return expected


def package_rtx(manifest, build_dir):
    revision, tree = read_rtx_pin(manifest)
    links, banks = link_args(build_dir), rtx_banks()
    output = ling.candidate_root(manifest.parent) / "ling3"
    with tempfile.TemporaryDirectory(dir=build_dir.resolve(), prefix="ling3-") as work, \
            tempfile.TemporaryDirectory(dir=output.parent, prefix=".ling3-") as stage:
        root = Path(stage) / "ling3"
        for bank in banks:
            build_bank(bank, Path(work), root, links, revision, tree)
        ling.publish_kit("rtx", root, banks)
        if output.exists():
            shutil.rmtree(output)
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--worlds", help="comma-separated Spark rank counts")
    target.add_argument("--rtx", action="store_true", help="the coordinator's RTX onboarding and NextN expert kit")
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-dir", type=Path, help="native CMake build directory")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.rtx:
        if not args.verify:
            package_rtx(args.manifest, args.build_dir)
        print(f"Ling RTX kit {ling.kit_digest(verify_rtx(args.manifest))}")
        return
    worlds = [int(w) for w in args.worlds.split(",")]
    if not args.verify:
        package(args.manifest, worlds, args.build_dir)
    kit = verify(args.manifest, worlds)
    print(f"Ling Spark union {ling.kit_digest(kit)}: {len(kit['banks'])} banks")


if __name__ == "__main__":
    main()
