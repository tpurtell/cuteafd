#!/usr/bin/env python3
"""Verify pinned PMUL exports for placement metadata and native dispatch."""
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
from typing import NamedTuple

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
        const = re.search(r"\bCONSTANT\[0\]:(\d+)\b", body)
        functions[name] = (values["REG"], values["SHARED"], values["STACK"], values["LOCAL"],
                           int(const[1]) if const else None)
    if not functions:
        raise ValueError("cuobjdump returned no cubin function resources")
    return functions


def object_entry(directory, entry, sm, host):
    name = entry["name"]
    obj = directory / f"{name}.o"
    data = obj.read_bytes()
    header = (directory / f"{name}.h").read_bytes()
    if (any(type(entry[key]) is not int for key in ("object_bytes", "header_bytes", "cubin_bytes"))
            or (sha(data), len(data), sha(header), len(header)) != (
                entry["object_sha256"], entry["object_bytes"], entry["header_sha256"], entry["header_bytes"])):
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
        for function, (reg, shared, stack, local, const) in resources.items():
            if (reg, shared) != (elf[function]["registers"], elf[function]["static_smem_bytes"]):
                raise ValueError(f"{name}: kernel resources differ from ELF metadata")
            if stack or local:
                raise ValueError(f"{name}: cubin {function} uses STACK={stack} LOCAL={local}")
            measured[i, function] = (hex(flags), len(blob), reg, shared, stack, local, const)
    recorded = {
        (r["image_index"], r["function"]): (r["elf_flags"], r["cubin_bytes"], r["reg"],
                                           r["shared"], r["stack"], r["local"], r.get("const0"))
        for r in entry["resources"]
    }
    counts = ("image_index", "cubin_bytes", "reg", "shared", "stack", "local")
    if (not measured or measured != recorded or len(recorded) != len(entry["resources"])
            or any(type(r[k]) is not int for r in entry["resources"] for k in counts)
            or any(type(r.get("const0", 0)) is not int for r in entry["resources"])):
        raise ValueError(f"{name}: kernel resources differ from native audit")
    pointers, scalars = len(entry["pointers"]), len(entry["scalars"])
    symbol = entry["entry"]
    if (entry["header"]["symbol"] != symbol or type(entry["header"]["argument_count"]) is not int
            or entry["header"]["argument_count"] != pointers + scalars + 1):
        raise ValueError(f"{name}: native header provenance differs")
    text = header.decode()
    symbols = [f"_mlir_{name}_cuda_init", f"_mlir_{name}_cuda_load_to_device", symbol]
    # Match the pinned wrapper ABI without importing the fork's GPU stack.
    args = [p["name"] for p in entry["pointers"]]
    ints = [s["name"] for s in entry["scalars"]]
    signature = [f"{name}_Kernel_Module_t *module", *("void *" + arg for arg in args),
                 *("int32_t " + arg for arg in ints), "cudaStream_t stream"]
    ordered = ["&" + arg for arg in (*args, *ints, "stream", "ret")]
    prototypes = [f"void {s}(void **);" for s in symbols[:2]]
    prototypes.append(f"void {symbol}(void **args, int32_t num_args);")
    compact = re.sub(r"\s+", "", text)
    if any(re.sub(r"\s+", "", proto) not in compact for proto in prototypes):
        raise ValueError(f"{name}: missing native call target in exported header")
    wrapper = [f'static inline int32_t cute_dsl_{name}_wrapper({", ".join(signature)})',
               'void *args[%d] = {%s};' % (len(ordered), ", ".join(ordered)),
               f"{symbol}(args, {len(ordered)});"]
    if any(re.sub(r"\s+", "", line) not in compact for line in wrapper):
        raise ValueError(f"{name}: exported wrapper differs from PMUL ABI")
    # Inspect exactly the bytes read above, even if a producer replaces the path.
    with tempfile.TemporaryFile() as verified:
        verified.write(data)
        verified.seek(0)
        nm = subprocess.check_output(["nm", "-g", "--defined-only", "/dev/stdin"], stdin=verified, text=True)
    definitions = {fields[-1] for line in nm.splitlines()
                   if len(fields := line.split()) == 3 and fields[1] in {"T", "W"}}
    if not definitions.issuperset(symbols):
        raise ValueError(f"{name}: missing native call target in object symbol table")
    return data, header


def verify_export_manifest(manifest, sm, pin, contract):
    role = "coordinator" if sm == 120 else "spark"
    if (type(manifest.get("schema_version")) is not int or manifest["schema_version"] != 1
            or (manifest.get("source_commit"), manifest.get("role"), manifest.get("arch")) != (pin, role, f"sm{sm}")):
        raise ValueError(f"standalone SM{sm} export does not match source pin {pin} and role {role}")
    programs = manifest["programs"]
    package.verify_entries(programs, role, contract)
    return programs


class _Packet(NamedTuple):
    raw: bytes
    role: str
    programs: list
    files: dict[str, bytes]


def _verify_export(directory, sm, host, pin, contract):
    if (sm, host) not in ((120, "x86_64"), (121, "aarch64")):
        raise ValueError("PMUL runtime requires x86_64 SM120 or aarch64 SM121 host objects")
    raw = (directory / "manifest.json").read_bytes()
    manifest = package.loads(raw)
    programs = verify_export_manifest(manifest, sm, pin, contract)
    files = {}
    for entry in programs:
        name = entry["name"]
        files[name + ".o"], files[name + ".h"] = object_entry(directory, entry, sm, host)
    if files.keys() != {p.name for p in directory.iterdir() if p.suffix in (".o", ".h")}:
        raise ValueError(f"standalone SM{sm} object/header inventory differs from manifest")
    if (any(type(manifest[key]) is not int for key in ("total_object_bytes", "total_cubin_bytes"))
            or manifest["total_object_bytes"] != sum(len(data) for name, data in files.items() if name.endswith(".o"))
            or manifest["total_cubin_bytes"] != sum(e["cubin_bytes"] for e in programs)):
        raise ValueError("standalone PMUL object/cubin totals differ")
    role = manifest["role"]
    print(f"Verified {len(programs)} {role} PMUL objects ({host}, sm{sm}), fork={pin}, export_sha256={sha(raw)}")
    return _Packet(raw, role, programs, files)


def _merge(generic, packet, pin, contract):
    """Append in packet order without modifying the generic replay manifest."""
    package.verify_union(generic, packet.role, pin)
    if package.entries(generic):
        raise ValueError("engine union already contains reserved PMUL programs")
    merged = {**generic, "programs": generic["programs"] + packet.programs}
    package.verify(merged, packet.role, pin, contract)
    return merged


def placement_union(generic, root, worker, fork, lock, expected):
    """Revalidate both packets on every assembly, including generic replay hits."""
    pin, contract = package.verified_authority(ROOT, fork, lock)
    rtx = _verify_export(root / "sm120", 120, "x86_64", pin, contract)
    spark = _verify_export(root / "sm121", 121, "aarch64", pin, contract)
    data = package.verified_worker(worker, pin, contract, spark.programs)
    if {"sm120": sha(rtx.raw), "sm121": sha(spark.raw), "worker_union": sha(data)} != expected:
        raise ValueError("PMUL export or linked worker changed during placement")
    return _merge(generic, rtx, pin, contract), data, rtx.programs


def _native_table(table, union):
    """Recognize only the exporter's single-line initializer list."""
    macros = [i for i, line in enumerate(table) if re.match(r"\s*#\s*define\s+CUTEAFD_DSV4_PROGRAMS\b", line)]
    minor = [line for line in table if re.match(r"\s*#\s*define\s+CUTEAFD_DSV4_CC_MINOR\b", line)]
    prefix = "#define CUTEAFD_DSV4_PROGRAMS "
    if (len(macros) != 1 or not table[macros[0]].startswith(prefix)
            or minor != [f'#define CUTEAFD_DSV4_CC_MINOR {union["capability"][1]}']):
        raise ValueError("missing or invalid native program table or CC_MINOR")
    body = table[macros[0]][len(prefix):]
    rows = re.findall(r'\{"[^"]+", [^{}]+\}', body)
    if ", ".join(rows) != body or [row.split('"', 2)[1] for row in rows] != [p["name"] for p in union["programs"]]:
        raise ValueError("engine union program names differ from the generated native table")
    for entry, row in zip(union["programs"], rows):
        name = entry["name"]
        if name.startswith(package.PREFIX):
            fields = row[1:-1].split(", ")
            kinds = "i" * len(entry["scalars"])
            if fields[1:] != [f"_mlir_{name}_cuda_init", f"_mlir_{name}_cuda_load_to_device",
                              entry["entry"], str(len(entry["pointers"])), f'"{kinds}"', "0"]:
                raise ValueError(f"{name}: native program table disagrees with PMUL ABI")
    return macros[0]


def _emit_native(output, packet, pin, contract):
    union_file = output / "dsv4_programs.json"
    table_file = output / "dsv4_programs.h"
    generic = package.loads(union_file.read_bytes())
    merged = _merge(generic, packet, pin, contract)
    table = table_file.read_text().splitlines()
    i = _native_table(table, generic)
    for filename in packet.files:
        path = output / filename
        if path.exists() or path.is_symlink():
            raise ValueError(f"{path}: engine export already contains an object or header")
    for entry in packet.programs:
        name = entry["name"]
        symbols = [f"_mlir_{name}_cuda_init", f"_mlir_{name}_cuda_load_to_device", entry["entry"]]
        table[i] += ', {"%s", %s, %d, "%s", 0}' % (
            name, ", ".join(symbols), len(entry["pointers"]), "i" * len(entry["scalars"]))
    table[i:i] = [f'#include "{entry["name"]}.h"' for entry in packet.programs]
    _native_table(table, merged)
    for filename, data in packet.files.items():
        with (output / filename).open("xb") as out:
            out.write(data)
    table_file.write_text("\n".join(table) + "\n")
    union_file.write_text(json.dumps(merged, indent=2) + "\n")


def integrate(directory, sm, host, fork, lock, output=None, stage=None):
    pin, contract = package.verified_authority(ROOT, fork, lock)
    packet = _verify_export(directory, sm, host, pin, contract)
    if stage is not None:
        stage.mkdir(parents=True, exist_ok=True)
        for filename, data in packet.files.items():
            (stage / filename).write_bytes(data)
        (stage / "manifest.json").write_bytes(packet.raw)
    if output is not None:
        _emit_native(output, packet, pin, contract)
    return packet.programs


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
