"""Carry verified V4.1 MUL1 rank manifests to the planner, without Spark binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/tools/lib"))
from _fitq_aot import FITQ_A8_DECODE_CAPACITIES


def check(condition, detail):
    if not condition:
        raise ValueError(f"invalid Spark EXL3 metadata: {detail}")


def variants(name, manifest):
    check(re.fullmatch(r"exl3-v41-k[0-9p]+-mul1", name), name)
    check(manifest["schema"] == "cuteafd.exl3-package.v1" and manifest["role"] == "spark"
          and manifest["compute"] == [12, 1] and manifest["geometry"] == "v41"
          and manifest["codebook"] == "mul1" and manifest.get("mul1_a8_decode") is True, name)
    layouts = set(manifest["requested_layouts"])
    check(layouts, name)
    for layout in layouts:
        match = re.fullmatch(r"tp([1-9][0-9]*)(-compact)?-rank([0-9]+)", layout)
        check(match, layout)
        world, compact, rank = match.groups()
        check(int(rank) < int(world) and all(
            f"tp{world}{compact or ''}-rank{i}" in layouts for i in range(int(world))), layout)
    dirs = {v["directory"] for v in manifest["variants"]}
    for layout in layouts:
        if "-compact-" not in layout:
            check(all(f"{layout}/m{m}-a8-decode" in dirs for m in FITQ_A8_DECODE_CAPACITIES), layout)
    for directory in sorted(dirs):
        layout, capacity = directory.split("/")
        check(layout in layouts and re.fullmatch(r"m[0-9]+(-a8(-decode)?)?", capacity), directory)
        yield f"{directory}/v41_exl3.json"


def pack(exl3):
    packages = {}
    for path in sorted(exl3.glob("exl3-v41-k*-mul1/manifest.json")):
        name = path.parent.name
        inventory = path.read_bytes().decode()
        packages[name] = dict(manifest=inventory, files={
            rel: (path.parent / rel).read_bytes().decode() for rel in variants(name, json.loads(inventory))
        })
    check(packages, "missing MUL1 INT8 Spark packages")
    return packages


def install(packages, exl3, dest=None):
    check(packages, "empty receipt")
    for name, package in packages.items():
        spark = json.loads(package["manifest"])
        paths = list(variants(name, spark))
        rtx = json.loads((exl3 / name / "manifest.json").read_bytes())
        check(rtx["role"] == "coordinator" and rtx["compute"] == [12, 0]
              and rtx["geometry"] == spark["geometry"] and rtx["codebook"] == spark["codebook"]
              and rtx.get("mul1_a8_decode") is True
              and rtx["sparkinfer_revision"] == spark["sparkinfer_revision"], name)
        if dest is not None:
            (dest / name).mkdir(parents=True, exist_ok=True)
            (dest / name / "manifest.json").write_text(package["manifest"])
        for rel in paths:
            data = package["files"][rel].encode()
            check(hashlib.sha256(data).hexdigest() == spark["files"][rel]["sha256"], rel)
            if dest is None:
                continue
            target = dest / name / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def inventory_digest(exl3, staged):
    required = {path.parent.name for path in exl3.glob("exl3-v41-k*-mul1/manifest.json")
                if json.loads(path.read_bytes()).get("mul1_a8_decode")}
    if not required and not staged.exists():
        return "none"
    packages = pack(staged)
    check(required == set(packages), "coordinator and Spark package sets differ")
    install(packages, exl3)
    digest = hashlib.sha256()
    for name in sorted(packages):
        digest.update(packages[name]["manifest"].encode())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exl3", type=Path)
    parser.add_argument("receipt", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--install", type=Path)
    mode.add_argument("--inventory-digest", action="store_true")
    args = parser.parse_args()
    if args.inventory_digest:
        print(inventory_digest(args.exl3, args.receipt))
    elif args.install:
        install(json.loads(args.receipt.read_bytes()), args.exl3, args.install)
    else:
        args.receipt.write_text(json.dumps(pack(args.exl3), sort_keys=True))
