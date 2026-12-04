#!/usr/bin/env python3
"""Assemble one Qwen4 MoE program table from sealed core exports and a qualified expert role."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from package_qwen4moe_rank_objects import ROLES, allocated_sections, require, sha


def core_record(directory, census, contract, arch, host, machine):
    name = census["name"]
    require(re.fullmatch(r"qwen4moe_[a-z0-9_]+", name) and not name.startswith("qwen4moe_fp8_"),
            f"invalid core program name {name}")
    obj = directory / (name + ".o")
    header = (directory / (name + ".h")).read_bytes()
    receipt = json.loads((directory / (name + ".json")).read_bytes())
    data = obj.read_bytes()
    allocated_sections(data, machine)
    require(sha(data) == census["object_sha256"] == receipt["object_sha256"]
            and sha(header) == census["header_sha256"], f"{name}: object/header digest mismatch")
    require((receipt["schema"], receipt["arch"], receipt["host_machine"], receipt["name"])
            == ("qwen4moe.bf16-core-program.v1", arch, host, name), f"{name}: wrong host or SM")
    require(contract == {field: receipt[field] for field in ("abi", "geometry", "capacity_rows", "scratch_bytes")},
            f"{name}: declared ABI, geometry or scratch differs from sealed contract")
    abi = receipt["abi"]
    pointers = [dict(zip(("name", "dtype", "shape", "role"), p, strict=True)) for p in abi["pointers"]]
    scalars = [dict(zip(("name", "type"), s, strict=True)) for s in abi["scalars"]]
    require(abi["stream"] == "stream" and all(s["type"] == "int32" for s in scalars)
            and receipt["header"]["argument_count"] == len(pointers) + len(scalars) + 1,
            f"{name}: unsupported launch ABI")
    funcs = (f"_mlir_{name}_cuda_init", f"_mlir_{name}_cuda_load_to_device", receipt["header"]["symbol"])
    require(all(re.fullmatch(r"_mlir_[A-Za-z0-9_]+", symbol) for symbol in funcs),
            f"{name}: invalid header symbol")
    for symbol, signature in zip(funcs, ("void **", "void **", "void **args, int32_t num_args"), strict=True):
        require(f"void {symbol}({signature});".encode() in header, f"{name}: missing C header declaration")
    record = dict(name=name, family="qwen4moe", op=name.removeprefix("qwen4moe_"), pointers=pointers,
                  scalars=scalars, geometry=receipt["geometry"], capacity_rows=receipt["capacity_rows"],
                  scratch_bytes_at_capacity=receipt["scratch_bytes"])
    return record, obj, funcs


def assemble(args, out):
    arch, host, machine = ROLES[args.role]
    census = json.loads(args.core_census.read_bytes())[str(arch)]
    contracts = json.loads(args.core_abi.read_bytes())
    names = {p["name"] for p in census}
    require(len(names) == len(census) == 46 and set(contracts) == names
            and {p.stem for p in args.core.glob("*.json")} == names,
            "incomplete or repeated sealed core inventory")
    expert = json.loads((args.expert / "link-receipt.json").read_bytes())
    manifest = (args.expert / "PROGRAMS.json").read_bytes()
    archive = args.expert / "libqwen4moe_expert_objects.a"
    require((expert["role"], expert["sm"], expert["host"]) == (args.role, arch, host)
            and sha(archive.read_bytes()) == expert["archive_sha256"]
            and sha(manifest) == expert["manifest_sha256"], "expert role identity mismatch")
    experts = json.loads(manifest)["programs"]
    expected = [p["table_name"] for p in expert["programs"]]
    require(len(set(expected)) == len(expected) == args.expected_experts and [e["name"] for e in experts] == expected
            and not names.intersection(expected), "inconsistent expert table inventory")
    expert_header = (args.expert / "qwen4moe_programs.h").read_text()
    for record, proof in zip(experts, expert["programs"], strict=True):
        g = record["geometry"]
        require(g["receipt_sha256"] == proof["receipt_sha256"] and g["object_sha256"] == proof["source_object_sha256"]
                and record["op"] == "routed_w8a8", f"{record['name']}: stale physical expert identity")
        # Consume the existing fragment unchanged; verify that every row binds its three original symbols.
        symbols = proof["symbols"]
        funcs = [next(physical for source, physical in symbols.items() if source.endswith(ending))
                 for ending in ("_cuda_init", "_cuda_load_to_device")]
        funcs.append(next(physical for source, physical in symbols.items()
                          if source.startswith("_mlir_") and "__mlir_ciface_" in source))
        row = '{"' + record["name"] + '",' + ",".join(funcs) + ',12,"i",0}'
        require(expert_header.count(row) == 1, f"{record['name']}: wrong qualified expert header")
    shutil.copyfile(archive, out / archive.name)
    (out / "qwen4moe_programs.h").write_text(expert_header)
    objects, records, decls, rows = [], [], [], []
    for entry in sorted(census, key=lambda e: e["name"]):
        record, obj, (init, load, launch) = core_record(args.core, entry, contracts[entry["name"]], arch, host, machine)
        objects.append(obj)
        records.append(record)
        decls.extend((f'extern "C" void {init}(void **);', f'extern "C" void {load}(void **);',
                      f'extern "C" void {launch}(void **, int32_t);'))
        rows.append('{"' + record["name"] + f'",{init},{load},{launch},{len(record["pointers"])},'
                    + '"' + 'i' * len(record["scalars"]) + '",0}')
    subprocess.run([args.ar, "crsD", out / "libqwen4moe_core_objects.a", *objects], check=True)
    (out / "qwen4moe_core_programs.h").write_text("#pragma once\n#include <stdint.h>\n" + "\n".join(decls)
        + "\n#define QWEN4MOE_CORE_PROGRAMS " + ", \\\n".join(rows) + "\n")
    (out / "dsv4_programs.h").write_text('#pragma once\n#include "qwen4moe_core_programs.h"\n'
        '#include "qwen4moe_programs.h"\n' + f"#define CUTEAFD_DSV4_CC_MINOR {arch % 10}\n"
        "#define CUTEAFD_DSV4_PROGRAMS QWEN4MOE_CORE_PROGRAMS, QWEN4MOE_PROGRAMS\n")
    contexts = {e["geometry"]["max_context"] for e in records if e["name"].startswith("qwen4moe_index_topk_")}
    require(len(contexts) == 1 and next(iter(contexts)) > 0, "inconsistent QSA context capacities")
    manifest = dict(capacities=dict(decode_rows=128, prefill_rows=4096, max_context=contexts.pop()),
                    programs=records + experts)
    (out / "PROGRAMS.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=ROLES, required=True)
    parser.add_argument("--expected-experts", type=int, default=32)
    parser.add_argument("--ar", default="ar")
    for name in ("core", "core-census", "core-abi", "expert", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "output already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        out = Path(temp) / "role"
        out.mkdir()
        assemble(args, out)
        out.rename(args.output)


if __name__ == "__main__":
    main()
