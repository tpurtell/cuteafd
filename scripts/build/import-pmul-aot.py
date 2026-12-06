#!/usr/bin/env python3
"""Import the pinned native standalone PMUL C headers and objects into a compiled engine union."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def load_module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


package = load_module(ROOT / "scripts/build/package-pmul-programs.py")
inspect_object = load_module(ROOT / "scripts/qualify/deepseek_v41/inspect-cute-object.py")
kernel_records = load_module(ROOT / "scripts/build/kernel-records.py")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cubin_resources(blob):
    # Inspect the bytes already authenticated from the host object, independent
    # of the export manifest. cuobjdump reads cubins without opening a device.
    tool = shutil.which("cuobjdump") or "/usr/local/cuda/bin/cuobjdump"
    with tempfile.NamedTemporaryFile(suffix=".cubin") as cubin:
        cubin.write(blob)
        cubin.flush()
        report = subprocess.check_output([tool, "--dump-resource-usage", cubin.name], text=True)
    functions = {}
    for block in re.split(r"(?m)^\s*Function\s+", report)[1:]:
        name, colon, body = block.partition(":")
        if not colon or not name or name in functions:
            raise ValueError("invalid cuobjdump function resource record")
        fields = re.findall(r"\b(REG|SHARED|STACK|LOCAL):(\d+)\b", body)
        values = {field: int(size) for field, size in fields}
        if len(fields) != 4 or values.keys() != {"REG", "SHARED", "STACK", "LOCAL"}:
            raise ValueError(f"{name}: incomplete or duplicate cubin resource fields")
        functions[name] = tuple(values[field] for field in ("REG", "SHARED", "STACK", "LOCAL"))
    if not functions:
        raise ValueError("cuobjdump returned no cubin function resources")
    return functions


def object_entry(directory, entry, sm, host):
    name = entry["name"]
    obj = directory / f"{name}.o"
    data = obj.read_bytes()
    header = (directory / f"{name}.h").read_bytes()
    if (sha(data), len(data), sha(header), len(header)) != (
            entry["object_sha256"], entry["object_bytes"], entry["header_sha256"], entry["header_bytes"]):
        raise ValueError(f"{name}: standalone object/header differs from native manifest")
    machine = {"x86_64": 62, "aarch64": 183}[host]
    if data[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<HH", data, 16) != (1, machine):
        raise ValueError(f"{name}: expected a {host} ELF64 relocatable host object")
    images = [blob for _, blob in inspect_object.cuda_images(data)]
    if (not images or [sha(blob) for blob in images] != entry["cubin_sha256s"]
            or sum(map(len, images)) != entry["cubin_bytes"]):
        raise ValueError(f"{name}: embedded CUDA images differ from native manifest")
    measured = {}
    for i, blob in enumerate(images):
        flags = struct.unpack_from("<I", blob, 48)[0]
        if (flags >> 8) & 0xff != sm:
            raise ValueError(f"{name}: cubin target differs from SM{sm}")
        elf = kernel_records.elf_resources(blob)
        resources = cubin_resources(blob)
        if resources.keys() != elf.keys():
            raise ValueError(f"{name}: cubin resource function inventory differs from ELF")
        for function, (reg, shared, stack, local) in resources.items():
            if (reg, shared) != (elf[function]["registers"], elf[function]["static_smem_bytes"]):
                raise ValueError(f"{name}: kernel resources differ from ELF metadata")
            if stack or local:
                raise ValueError(f"{name}: cubin {function} uses STACK={stack} LOCAL={local}")
            measured[i, function] = (hex(flags), len(blob), reg, shared, stack, local)
    recorded = {(r["image_index"], r["function"]): (r["elf_flags"], r["cubin_bytes"], r["reg"],
                                                       r["shared"], r["stack"], r["local"])
                for r in entry["resources"]}
    if not measured or measured != recorded or len(recorded) != len(entry["resources"]):
        raise ValueError(f"{name}: kernel resources differ from native audit")
    pointers, scalars = len(entry["pointers"]), len(entry["scalars"])
    symbol = entry["entry"]
    if entry["header"]["symbol"] != symbol or entry["header"]["argument_count"] != pointers + scalars + 1:
        raise ValueError(f"{name}: native header provenance differs")
    text = header.decode()
    symbols = [f"_mlir_{name}_cuda_init", f"_mlir_{name}_cuda_load_to_device", symbol]
    if any(not re.search(r"\bvoid\s+" + re.escape(s) + r"\s*\(", text) for s in symbols):
        raise ValueError(f"{name}: missing native call target in exported header")
    nm = subprocess.check_output(["nm", "-g", "--defined-only", str(obj)], text=True)
    definitions = {fields[-1] for line in nm.splitlines()
                   if len(fields := line.split()) == 3 and fields[1] in {"T", "W"}}
    if not definitions.issuperset(symbols):
        raise ValueError(f"{name}: missing native call target in object symbol table")
    row = '{"%s", %s, %d, "%s", 0}' % (name, ", ".join(symbols), pointers, "i" * scalars)
    return data, header, row


def verify_export_manifest(manifest, sm, pin, contract):
    role = "coordinator" if sm == 120 else "spark"
    if (manifest.get("schema_version"), manifest.get("source_commit"), manifest.get("role"), manifest.get("arch")) != (
            1, pin, role, f"sm{sm}"):
        raise ValueError(f"standalone SM{sm} export does not match source pin {pin} and role {role}")
    programs = manifest["programs"]
    package.verify_entries(programs, role, contract)
    return programs


def integrate(directory, sm, host, fork, lock, output=None, stage=None):
    pin, contract = package.verified_authority(ROOT, fork, lock)
    raw = (directory / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    programs = verify_export_manifest(manifest, sm, pin, contract)
    role = manifest["role"]
    if output is not None and (sm, host) not in ((120, "x86_64"), (121, "aarch64")):
        raise ValueError("PMUL runtime requires x86_64 SM120 or aarch64 SM121 host objects")
    blocks = {e["name"]: object_entry(directory, e, sm, host) for e in programs}
    if (manifest["total_object_bytes"] != sum(len(obj) for obj, _, _ in blocks.values())
            or manifest["total_cubin_bytes"] != sum(e["cubin_bytes"] for e in programs)):
        raise ValueError("standalone PMUL object/cubin totals differ")
    if stage is not None:
        stage.mkdir(parents=True, exist_ok=True)
        for name, (obj, header, _) in blocks.items():
            (stage / f"{name}.o").write_bytes(obj)
            (stage / f"{name}.h").write_bytes(header)
        (stage / "manifest.json").write_bytes(raw)
    if output is not None:
        union_file = output / "dsv4_programs.json"
        table_file = output / "dsv4_programs.h"
        union = json.loads(union_file.read_bytes())
        table = table_file.read_text().splitlines()
        prefix = "#define CUTEAFD_DSV4_PROGRAMS "
        before = [e["name"] for e in union["programs"]]
        tables = [i for i, line in enumerate(table) if line.startswith(prefix)]
        if (union.get("schema") != 1 or union.get("sparkinfer_revision") != pin
                or union.get("capability") != [12, sm - 120] or len(tables) != 1
                or f"#define CUTEAFD_DSV4_CC_MINOR {sm - 120}" not in table
                or any(name.startswith(package.PREFIX) for name in before)):
            raise ValueError("engine union pin, capability, table or inventory differs")
        i = tables[0]
        if len(before) != len(set(before)) or not before or re.findall(r'\{"([^"]+)",', table[i]) != before:
            raise ValueError("engine union program names differ from the generated native table")
        for name in blocks:
            if any((output / f"{name}{ext}").exists() for ext in (".o", ".h")):
                raise ValueError(f"{name}: engine export already contains an object or header")
        for name, (obj, header, _) in blocks.items():
            (output / f"{name}.o").write_bytes(obj)
            (output / f"{name}.h").write_bytes(header)
        table[i] += ", " + ", ".join(row for _, _, row in blocks.values())
        table[i:i] = [f'#include "{name}.h"' for name in blocks]
        union["programs"].extend(programs)
        table_file.write_text("\n".join(table) + "\n")
        union_file.write_text(json.dumps(union, indent=2) + "\n")
    print(f"Verified {len(blocks)} {role} PMUL objects ({host}, sm{sm}), fork={pin}, export_sha256={sha(raw)}")
    return programs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export-dir", type=Path, required=True)
    p.add_argument("--sm", type=int, choices=[120, 121], required=True)
    p.add_argument("--host", choices=["x86_64", "aarch64"], required=True)
    p.add_argument("--source", type=Path, default=ROOT / "third_party/sparkinfer")
    p.add_argument("--lock", type=Path, default=ROOT / "third_party/sparkinfer.lock.json")
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--stage", type=Path, help="stage the verified native export for a build container")
    dest.add_argument("--union", type=Path, help="directory of an existing compiled engine union")
    a = p.parse_args()
    integrate(a.export_dir, a.sm, a.host, a.source, a.lock, a.union, a.stage)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError, struct.error, subprocess.CalledProcessError) as exc:
        sys.exit(f"PMUL AOT import: {exc}")
