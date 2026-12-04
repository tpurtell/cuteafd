#!/usr/bin/env python3
"""Link a qwen4moe:fp8 expert subset for one physical role on its native build host."""
import argparse
import base64
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tempfile

ROLES = {"coordinator": (120, "x86_64", 62), "spark": (121, "aarch64", 183)}
API = ("count", "info", "load", "launch")
PREFIX = "cuteafd_dsv4_program_"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def symbols(obj, *nm_options, nm="nm"):
    out = subprocess.check_output([nm, "-P", *nm_options, obj], text=True)
    return {line.split()[0] for line in out.splitlines() if line.strip()}


def elf_table_audit(libpath, records, provenance, machine, nm="nm", readelf="readelf"):
    """Audit ELF machine, dynamic API, every table row's relocations, and struct fields."""
    blob = libpath.read_bytes()
    require(blob[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", blob, 16) == (3, machine),
            f"expected little-endian ELF64 ET_DYN e_machine={machine}")
    syms = {}
    for line in subprocess.check_output([nm, "-a", "-P", libpath], text=True).splitlines():
        w = line.split()
        if len(w) >= 3 and w[1].lower() != "u":
            syms[w[0]] = (int(w[2], 16), int(w[3], 16) if len(w) > 3 else 0)
    base, size = syms["_ZN12_GLOBAL__N_18programsE"]
    count = len(records)
    require(count > 0 and size % count == 0, "unexpected program table size")
    stride = size // count
    rels = {}
    for line in subprocess.check_output([readelf, "-rW", libpath], text=True).splitlines():
        w = line.split()
        if len(w) >= 4 and w[2].endswith("_RELATIVE"):
            # GNU readelf prints addend at w[3] for RELA; llvm-readelf prints `0x...` or symbol+addend.
            rels[int(w[0], 16)] = int(w[-1], 16)
    phoff = struct.unpack_from("<Q", blob, 32)[0]
    phentsize, phnum = struct.unpack_from("<HH", blob, 54)
    def va_to_off(va):
        for j in range(phnum):
            typ, _, off, vaddr, _, filesz, _, _ = struct.unpack_from("<IIQQQQQQ", blob, phoff + j * phentsize)
            if typ == 1 and vaddr <= va < vaddr + filesz:
                return off + (va - vaddr)
        raise ValueError(f"unmapped virtual address {va:#x}")
    def cstring(va):
        pos = va_to_off(va)
        return blob[pos:blob.index(0, pos)].decode("ascii")
    seen_funcs = set()
    for i, (record, proof) in enumerate(zip(records, provenance, strict=True)):
        row = base + i * stride
        require(cstring(rels[row]) == record["name"] == proof["table_name"],
                f"row {i}: table name mismatch")
        entries = [
            next(v for k, v in proof["symbols"].items() if k.endswith("_cuda_init")),
            next(v for k, v in proof["symbols"].items() if k.endswith("_cuda_load_to_device")),
            next(v for k, v in proof["symbols"].items() if k.startswith("_mlir_") and "__mlir_ciface_" in k),
        ]
        for slot, fn in enumerate(entries, 1):
            addr = rels[row + slot * 8]
            require(addr == syms[fn][0], f"row {i} slot {slot}: relocation mismatch for {fn}")
            seen_funcs.add(addr)
        row_off = va_to_off(row)
        ptrs = struct.unpack_from("<I", blob, row_off + 32)[0]
        kinds = cstring(rels[row + 40])
        min_sms = struct.unpack_from("<I", blob, row_off + 48)[0]
        require((ptrs, kinds, min_sms) == (12, "i", 0),
                f"row {i}: unexpected Program metadata {(ptrs, kinds, min_sms)}")
    require(len(seen_funcs) == 3 * count, "duplicate function relocation in expert table")
    return dict(stride=stride, table_relocations=3 * count)


def allocated_sections(data, machine):
    """Check ELF64 ET_REL and fingerprint the loadable section contents before and after objcopy."""
    require(data[:6] == b"\x7fELF\x02\x01" and struct.unpack_from("<HH", data, 16) == (1, machine),
            f"expected little-endian ELF64 ET_REL e_machine={machine}")
    offset, = struct.unpack_from("<Q", data, 40)
    size, count, names = struct.unpack_from("<HHH", data, 58)
    require(size == 64 and names < count and offset + size * count <= len(data), "invalid section table")
    sections = list(struct.iter_unpack("<IIQQQQIIQQ", data[offset:offset+count*size]))
    start, length = sections[names][4:6]
    strings = data[start:start+length]
    result = {}
    for name_at, kind, flags, _, pos, n, _, _, align, stride in sections:
        if flags & 2:  # SHF_ALLOC
            end = strings.index(0, name_at)
            name = strings[name_at:end].decode("ascii")
            require(name not in result and (kind == 8 or pos+n <= len(data)), "invalid allocated ELF section")
            result[name] = [kind, flags, n, align, stride, None if kind == 8 else sha(data[pos:pos+n])]
    require(result, "no loadable sections")
    return result


def qualify(entry, args, out, machine):
    arch, cap, u, n = (entry[k] for k in ("arch", "max_rows", "units", "owned_units"))
    stem = f"qwen4moe_w8a8_h2048_i512_u{u}"
    key = f"sm{arch}-r{cap}-u{u}-n{n}"
    require(entry["path"] == key and entry["name"] == stem and u in (1, 2, 4)
            and 0 < cap < 2**31 and 0 < n <= 1024, "inconsistent layout in trusted index")
    raw = (args.native_root/key/"receipt.json").read_bytes()
    digest = sha(raw)
    require(entry["sha256"]["receipt.json"] == digest, "receipt digest mismatch")
    receipt = json.loads(raw)
    name = "qwen4moe_fp8_" + base64.urlsafe_b64encode(bytes.fromhex(digest)).decode().rstrip("=")
    source = args.declarations/name
    obj = source/(stem+".o")
    data = obj.read_bytes()
    object_sha = sha(data)
    require(receipt["schema"] == "qwen4moe.w8a8-rank-program.v1" and receipt["arch"] == arch
            and receipt["name"] == stem and receipt["object_sha256"] == object_sha == entry["sha256"][obj.name],
            "receipt/object identity mismatch")
    sections = allocated_sections(data, machine)
    header = (source/(stem+".h")).read_bytes()
    require(sha(header) == entry["sha256"][stem+".h"], "AOT header mismatch")
    spec, = json.loads((source/"dsv4_programs.json").read_bytes())["programs"]
    geometry = receipt["geometry"]
    require(geometry["recipe"] == "qwen4moe:fp8" and geometry["max_rows"] == cap
            and geometry["units_per_expert"] == u and geometry["owned_units"] == n, "static geometry mismatch")
    require(spec["name"] == name and spec["op"] == "routed_w8a8" and spec["family"] == "qwen4moe"
            and spec["capacity_rows"] == cap and spec["scratch_bytes_at_capacity"] == receipt["scratch_bytes"]
            and spec["geometry"] == dict(arch=arch, rank_geometry=geometry, receipt_sha256=digest,
                                         object_sha256=object_sha), "source declaration differs from receipt")
    require([[p[k] for k in ("name","dtype","shape","role")] for p in spec["pointers"]] == receipt["abi"]["pointers"]
            and len(spec["pointers"]) == 12 and spec["scalars"] == [{"name":"rows","type":"int32"}]
            and receipt["abi"]["scalars"] == [["rows","int32"]] and receipt["abi"]["stream"] == "stream",
            "linked expert ABI mismatch")
    exported = symbols(obj, "-g", "--defined-only", nm=args.nm)
    require(exported and all(re.fullmatch(r"(?:_mlir_)?" + stem + r"_[A-Za-z0-9_]+", s) for s in exported),
            "unexpected external definition in native expert object")
    entries = [f"_mlir_{stem}_cuda_init", f"_mlir_{stem}_cuda_load_to_device", receipt["header"]["symbol"]]
    require(all(s in exported and ("void "+s+"(").encode() in header for s in entries), "missing native entry")
    mapping = {s:f"q4_{digest}_{s}" for s in sorted(exported)}
    path = out/"objects"/(key+".o")
    rename = out/"objects"/(key+".symbols")
    rename.write_text("".join(f"{s} {v}\n" for s,v in mapping.items()))
    subprocess.run([args.objcopy, "--redefine-syms", rename, obj, path], check=True)
    require(allocated_sections(path.read_bytes(), machine) == sections, "namespace changed loadable bytes")
    require(symbols(path,"-g","--defined-only", nm=args.nm) == set(mapping.values()) and
            symbols(path,"-u", nm=args.nm) == symbols(obj,"-u", nm=args.nm), "unexpected qualified definitions or changed imports")
    return spec, [mapping[s] for s in entries], path, dict(path=key, table_name=name, receipt_sha256=digest,
        source_object_sha256=object_sha, qualified_object_sha256=sha(path.read_bytes()), symbols=mapping,
        allocated_sections=sections)


def inspect(libpath, records):
    class Info(ctypes.Structure):
        _fields_ = [("name",ctypes.c_char*64),("pointers",ctypes.c_uint32),("scalars",ctypes.c_uint32),
                    ("scalar_kinds",ctypes.c_char*16)]
    lib = ctypes.CDLL(str(libpath), mode=os.RTLD_NOW | os.RTLD_LOCAL)
    count = lib.cuteafd_dsv4_program_count
    count.argtypes, count.restype = [], ctypes.c_uint32
    info = lib.cuteafd_dsv4_program_info
    info.argtypes, info.restype = [ctypes.c_uint32,ctypes.POINTER(Info)], ctypes.c_int32
    require(count() == len(records), "linked count differs")
    for i,r in enumerate(records):
        actual = Info()
        require(info(i,ctypes.byref(actual)) == 0 and actual.name.decode() == r["name"]
                and (actual.pointers, actual.scalars, actual.scalar_kinds) == (12,1,b"i"), "linked record differs")
    require(info(len(records), ctypes.byref(Info())) != 0, "out-of-range info must fail")


def package(args, out):
    arch, host, machine = ROLES[args.role]
    native_host = platform.machine() == host
    require(native_host or args.allow_cross, f"{args.role} requires a {host} build host (pass --allow-cross to cross-link)")
    raw_index = args.inventory.read_bytes()
    index = json.loads(raw_index)
    require(index["package"] == "qwen4moe:fp8", "unexpected package")
    (out/"objects").mkdir()
    records, decls, rows, objects, provenance = [], [], [], [], []
    for e in sorted((e for e in index["programs"] if e["arch"] == arch),key=lambda e:e["path"]):
        record, (init, load, launch), obj, proof = qualify(e,args,out,machine)
        records.append(record)
        objects.append(obj)
        provenance.append(proof)
        decls.extend([f'extern "C" void {s}(void **);' for s in (init,load)])
        decls.append(f'extern "C" void {launch}(void **, int32_t);')
        rows.append(f'{{"{record["name"]}",{init},{load},{launch},12,"i",0}}')
    require(records and len(set(objects)) == len(records) == len({r["name"] for r in records}), "empty or repeated export")
    # Keep the header fragment and object archive consumable by the future combined role table.
    (out/"qwen4moe_programs.h").write_text("#pragma once\n#include <stdint.h>\n"+"\n".join(decls)
        +"\n#define QWEN4MOE_PROGRAMS "+", \\\n".join(rows)+"\n")
    (out/"dsv4_programs.h").write_text('#pragma once\n#include "qwen4moe_programs.h"\n'
        +f"#define CUTEAFD_DSV4_CC_MINOR {arch%10}\n#define CUTEAFD_DSV4_PROGRAMS QWEN4MOE_PROGRAMS\n")
    (out/"PROGRAMS.json").write_text(json.dumps({"programs":records},indent=2)+"\n")
    archive = out/"libqwen4moe_expert_objects.a"
    subprocess.run([args.ar,"crsD",archive,*objects],check=True)
    api = {PREFIX+s for s in API}
    (out/"exports.map").write_text("{global: "+"; ".join(sorted(api))+"; local: *;};\n")
    library = out/"libqwen4moe_expert_table.so"
    subprocess.run([args.cxx,"-std=c++17","-shared","-fPIC","-O2","-pthread",
        "-I"+str(out),"-I"+str(args.native_shared/"include"),"-I"+str(args.cuda/"include"),
        args.native_shared/"src/dsv4_programs.cc",archive,"-Wl,-z,defs,-Bsymbolic",
        "-Wl,--version-script="+str(out/"exports.map"),"-L"+str(args.cuda/"lib64"),"-lcudart",
        "-L"+str(args.runtime.parent),"-l:"+args.runtime.name,"-o",library],check=True)
    require(symbols(library,"-D","--defined-only", nm=args.nm) == api, "unexpected subset dynamic ABI")
    elf_audit = elf_table_audit(library, records, provenance, machine, nm=args.nm, readelf=args.readelf)
    if native_host:
        inspect(library,records)
    proof = dict(package=index["package"],scope="expert-only native program table",role=args.role,
        host=host,sm=arch,build_host=platform.machine(),dlopen_verified=native_host,
        elf_table_relocations=elf_audit["table_relocations"],
        inventory_sha256=sha(raw_index),runtime_sha256=sha(args.runtime.read_bytes()),
        shared_launcher_sha256=sha((args.native_shared/"src/dsv4_programs.cc").read_bytes()),
        library_sha256=sha(library.read_bytes()), archive_sha256=sha(archive.read_bytes()),
        manifest_sha256=sha((out/"PROGRAMS.json").read_bytes()), programs=provenance)
    (out/"link-receipt.json").write_text(json.dumps(proof,indent=2)+"\n")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("inventory","native-root","declarations","native-shared","cuda","runtime","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--role",choices=ROLES,required=True)
    p.add_argument("--cxx",default="c++")
    p.add_argument("--objcopy",default="objcopy")
    p.add_argument("--ar",default="ar")
    p.add_argument("--nm",default="nm")
    p.add_argument("--readelf",default="readelf")
    p.add_argument("--allow-cross",action="store_true")
    args=p.parse_args()
    require(not args.output.exists(),"output already exists")
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        result=Path(temp)/"result"
        result.mkdir()
        package(args,result)
        result.rename(args.output)


if __name__=="__main__":
    main()
