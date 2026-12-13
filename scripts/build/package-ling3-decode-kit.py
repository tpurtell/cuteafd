#!/usr/bin/env python3
"""Build the Ling-3.2-flash class banks and their role kit (RTX or Spark).

    package-ling3-decode-kit.py --role rtx --work DIR --output DIR/ling3
    package-ling3-decode-kit.py --role spark --world N --work DIR --output DIR/ling3

Run from the source tree inside the matching development container, without a GPU. Each bank
(format x exact width x SwiGLU class) is captured, linked and sealed by its own exporter
(python/tools/aot/ling3_decode_package.py); the kit then lists exactly those banks. OUTPUT is
the directory a slot installs as share/ling3, beside PROGRAMS.json.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python/tools/lib"), str(ROOT / "python/tools/aot")]
import ling3_decode_package as ling  # noqa: E402

FORMATS = ling.FORMATS


def spark_banks(world: int):
    """Every bank a `world`-rank Spark group can hold: both EXL3 and FP8 formats, all widths and classes."""
    banks = [bank for bank in ling.worklist()
             if bank.format in FORMATS and (bank.role, bank.world) == ("spark", world)]
    if not banks:
        raise SystemExit(f"Ling has no Spark class banks for a world of {world}")
    return banks


def rtx_banks():
    """Every RTX onboarding bank: TP1 (w1280) and TP2 (w640) across both EXL3 and FP8 formats."""
    banks = [bank for bank in ling.worklist() if bank.format in FORMATS and bank.role == "rtx"]
    if not banks:
        raise SystemExit("Ling has no RTX class banks")
    return banks


def link_args(machine: str):
    """The toolchain paths native/cmake/shared/exl3.cmake resolves in the development images."""
    target = {"x86_64": "x86_64-linux", "aarch64": "sbsa-linux"}[machine]
    return SimpleNamespace(
        cxx="/usr/bin/c++",
        cuda_include=Path(f"/usr/local/cuda/targets/{target}/include"),
        cuda_libdir=Path(f"/usr/local/cuda-13.2/targets/{target}/lib"),
        cuda_driver=Path(f"/usr/local/cuda/targets/{target}/lib/stubs/libcuda.so"),
        runtime=Path("/usr/local/lib/python3.12/dist-packages/nvidia_cutlass_dsl/cu13/lib/libcute_dsl_runtime.so"))


def build_bank(bank, work: Path, output: Path, links, revision: str, tree: str):
    payload, = ling.candidate_worklist(work, revision, tree, format=bank.format, role=bank.role, world=bank.world,
                                       width=bank.width, activation_class=bank.activation_class)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--role", choices=ling.ROLES, default="spark")
    parser.add_argument("--world", type=int, default=None, help="Spark rank count (required for --role spark)")
    parser.add_argument("--work", type=Path, required=True, help="private capture directory, replaced")
    parser.add_argument("--output", type=Path, required=True, help="the kit directory, replaced")
    args = parser.parse_args()
    if args.role == "spark":
        if args.world is None:
            raise SystemExit("--role spark requires --world N")
        banks = spark_banks(args.world)
    else:
        if args.world is not None:
            raise SystemExit("--role rtx packages both TP1 and TP2; omit --world")
        banks = rtx_banks()
    links = link_args(platform.machine())
    missing = [str(path) for path in (links.cuda_include, links.cuda_libdir / "libcudart.so", links.cuda_driver,
                                      links.runtime) if not path.exists()]
    if missing:
        raise SystemExit(f"missing link inputs: {', '.join(missing)}")
    work, output = args.work.resolve(), args.output.resolve()
    for directory in (work, output):
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True)
    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    for bank in banks:
        build_bank(bank, work, output, links, lock["revision"], lock["source_tree_sha256"])
    _, digest = ling.publish_kit(args.role, output, banks)
    shutil.rmtree(work)
    print(f"Ling {args.role} kit {digest}: {', '.join(bank.directory for bank in banks)}")


if __name__ == "__main__":
    main()
