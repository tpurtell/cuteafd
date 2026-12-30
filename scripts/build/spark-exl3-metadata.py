"""Carry verified V4.1 MUL1 rank manifests to the planner, without Spark binaries."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/tools/lib"))
from _fitq_aot import FITQ_A8_DECODE_CAPACITIES, FITQ_A8_DECODE_TARGETS


def check(condition, detail):
    if not condition:
        raise ValueError(f"invalid Spark EXL3 metadata: {detail}")


def capacities(name, manifest, role):
    check(re.fullmatch(r"exl3-v41-k[0-9p]+-mul1", name), name)
    check(manifest["schema"] == "cuteafd.exl3-package.v1" and manifest["role"] == role
          and manifest["compute"] == list(FITQ_A8_DECODE_TARGETS[role][0]) and manifest["geometry"] == "v41"
          and manifest["codebook"] == "mul1" and manifest.get("mul1_a8_decode") is True, f"{name} {role}")
    rows = manifest["requested_capacities"]
    check(isinstance(rows, list) and rows and all(type(n) is int and n > 0 for n in rows)
          and len(set(rows)) == len(rows), f"{name} requested_capacities")
    return set(rows)


def variants(name, manifest):
    rows = capacities(name, manifest, "spark")
    check(isinstance(manifest["requested_layouts"], list), "invalid requested layouts")
    layouts = set(manifest["requested_layouts"])
    check(len(layouts) == len(manifest["requested_layouts"]), "duplicate requested layouts")
    check(any("-compact-" not in layout for layout in layouts), "missing ordinary Spark layout")
    dirs = {v["directory"] for v in manifest["variants"]}
    check(len(dirs) == len(manifest["variants"]), "duplicate variants")
    for layout in layouts:
        match = re.fullmatch(r"tp([1-9][0-9]*)(-compact)?-rank(0|[1-9][0-9]*)", layout)
        check(match, layout)
        world, compact, rank = match.groups()
        check(int(rank) < int(world) and all(
            f"tp{world}{compact or ''}-rank{i}" in layouts for i in range(int(world))), layout)
        for n in rows:
            check(f"{layout}/m{n}" in dirs, f"missing requested capacity {layout}/m{n}")
        if not compact:
            for n in FITQ_A8_DECODE_CAPACITIES:
                check(f"{layout}/m{n}-a8-decode" in dirs, f"missing {layout}/m{n}-a8-decode")
    for directory in dirs:
        layout, capacity = directory.split("/")
        check(layout in layouts and re.fullmatch(r"m[1-9][0-9]*(-a8(-decode)?|-segments)?", capacity), directory)
    paths = {f"{directory}/v41_exl3.json" for directory in dirs}
    check(paths == {p for p in manifest["files"] if p.endswith("/v41_exl3.json")}, f"{name} inventory files")
    return paths


def verified_files(name, manifest, files):
    paths = variants(name, manifest)
    check(set(files) == paths, f"{name} receipt files")
    for rel, text in files.items():
        data = text.encode()
        expected = manifest["files"][rel]
        check(len(data) == expected["bytes"] and hashlib.sha256(data).hexdigest() == expected["sha256"], rel)


def inventories(exl3):
    return {path.parent.name: path.read_bytes().decode()
            for path in sorted(exl3.glob("exl3-v41-k*-mul1/manifest.json"))}


def pack(exl3):
    packages = {}
    for name, inventory in inventories(exl3).items():
        manifest = json.loads(inventory)
        root = exl3 / name
        files = {path.relative_to(root).as_posix(): path.read_bytes().decode()
                 for path in root.glob("*/*/v41_exl3.json")}
        verified_files(name, manifest, files)
        packages[name] = dict(manifest=inventory, files=files)
    check(packages, "missing MUL1 INT8 Spark packages")
    return packages


def install(packages, exl3, dest=None):
    coordinator = inventories(exl3)
    check(packages and set(packages) == set(coordinator), "coordinator and Spark package sets differ")
    # Validate the complete pair before creating any coordinator planning files.
    for name, package in packages.items():
        spark = json.loads(package["manifest"])
        rtx = json.loads(coordinator[name])
        verified_files(name, spark, package["files"])
        check(capacities(name, rtx, "coordinator") == set(spark["requested_capacities"]),
              f"{name} requested_capacities differ")
        check(rtx["sparkinfer_revision"] == spark["sparkinfer_revision"], f"{name} SparkInfer revision")
    if dest is not None:
        for name, package in packages.items():
            for rel, text in {"manifest.json": package["manifest"], **package["files"]}.items():
                target = dest / name / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(text.encode())


def inventory_digest(exl3, staged):
    if not staged.exists() and not any(json.loads(raw).get("mul1_a8_decode") for raw in inventories(exl3).values()):
        return "none"
    packages = pack(staged)
    install(packages, exl3)
    # Match the worker's LC_ALL=C sha256sum of relative paths, including package names.
    digest = hashlib.sha256()
    for name in sorted(packages):
        checksum = hashlib.sha256(packages[name]["manifest"].encode()).hexdigest()
        digest.update(f"{checksum}  {name}/manifest.json\n".encode())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exl3", type=Path)
    parser.add_argument("receipt", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--install", type=Path)
    mode.add_argument("--inventory-digest", action="store_true")
    args = parser.parse_args()
    try:
        if args.inventory_digest:
            print(inventory_digest(args.exl3, args.receipt))
        elif args.install:
            install(json.loads(args.receipt.read_bytes()), args.exl3, args.install)
        else:
            args.receipt.write_text(json.dumps(pack(args.exl3), sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
        parser.error(f"Spark EXL3 receipt: {error}")
