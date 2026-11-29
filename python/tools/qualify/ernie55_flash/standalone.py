"""Export standalone ERNIE programs CPU-only, then run checkpoint oracles on matching hardware."""
from __future__ import annotations

import argparse
import ctypes as C
from importlib import import_module
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import traceback


_SPECS = {
    "mhc": {"mhc_pre": ("mhc", "mhc_pre", {}), "mhc_head": ("mhc", "mhc_head", {})},
    "hca": {f"hca{h}": ("hca", "hca", {"heads": h}) for h in (64, 32)},
    "compressor": {"swa": ("compressor", "swa_write", {}), "pool": ("compressor", "compressor_pool", {}),
                   "commit": ("compressor", "compressor_commit", {})},
    "output": {
        **{f"phase_{m}": ("output", "phase", {"mode": m}) for m in ("target", "draft")},
        **{f"vha_{op}_{h}_{d}": ("output", f"vha_{op}", {"heads": h, "dim": d})
           for h in (64, 32) for d in (512, 256) for op in ("partial", "apply")},
        **{f"gate{w}": ("output", "gate", {"width": w}) for w in (4096, 8192, 16384)},
        "multimax": ("output", "multimax", {}), "router": ("router", "router", {}),
    },
}
_SCALARS = {"int32": C.c_int32, "int64": C.c_int64, "float32": C.c_float}


def _module_words(header, label):
    match = re.search(r"typedef struct\s*\{\s*cudaLibrary_t module(?:\[(\d+)\])?;\s*\}\s*"
                      + re.escape(label) + r"_Kernel_Module_t;", header)
    if not match:
        raise ValueError(f"{label}: unrecognized generated module handle")
    return int(match[1] or "1")


def export(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES", ""):
        raise ValueError("offline export requires CUDA_VISIBLE_DEVICES to be empty")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from b12x._lib.aot_target import describe_target
    describe_target(args.arch)
    from b12x.integration.cuteafd._common import exportable_compilation, validate_exported_header
    import torch

    out = args.directory
    out.mkdir(parents=True, exist_ok=True)
    for suite in args.suite:
        for label, (mod, op, kwargs) in _SPECS[suite].items():
            factory = getattr(import_module("b12x.integration.cuteafd.ernie55_" + mod),
                              "compile_ernie55_" + op + "_aot")
            with exportable_compilation():
                program = factory(**kwargs)
                program.export_to_c(str(out), label, label)
            header = out / (label + ".h")
            abi = validate_exported_header(program, header, label)
            words = _module_words(header.read_text(), label)
            scratch = program.scratch_bytes(1)
            if {k: v * 3 for k, v in scratch.items()} != program.scratch_bytes(3):
                raise ValueError(f"{label}: nonlinear scratch formula")
            subprocess.run(["cc", "-shared", "-o", str(out / (label + ".so")), str(out / (label + ".o"))],
                           check=True)
            data = dict(abi=abi, arch=args.arch, host=platform.machine(), module_words=words,
                        geometry=program.geometry, scratch_per_row=scratch,
                        operands=[(o.name, str(o.dtype).removeprefix("torch."), o.align, o.role)
                                  for o in program.operands], scalars=[(s.name, s.ctype) for s in program.scalars])
            (out / (label + ".json")).write_text(json.dumps(data, indent=2) + "\n")
            print(f"EXPORTED {label} {args.arch} {words} module words", flush=True)
    assert not torch.cuda.is_initialized()


def _args_ptr(values):
    return (C.c_void_p * len(values))(*(C.addressof(value) for value in values))


class LoadedProgram:
    """Raw generated C ABI handle kept alive for the single-device qualification process."""
    def __init__(self, directory, label, device, arch):
        self.label = label
        self.device = device
        manifest = json.loads((directory / (label + ".json")).read_text())
        if manifest["arch"] != arch or manifest["host"] != platform.machine():
            raise ValueError(f"{label}: host or GPU architecture differs from export")
        header = (directory / (label + ".h")).read_text()
        words = _module_words(header, label)
        if manifest["module_words"] != words:
            raise ValueError(f"{label}: manifest and header disagree on module size")
        self.geometry = manifest["geometry"]
        self.scratch_per_row = manifest["scratch_per_row"]
        self.operands = manifest["operands"]
        self.scalars = manifest["scalars"]
        self.library = C.CDLL(str((directory / (label + ".so")).resolve()))
        pointers = C.POINTER(C.c_void_p)
        self.entry = getattr(self.library, manifest["abi"]["symbol"])
        self.entry.argtypes = [pointers, C.c_int32]
        self.entry.restype = None
        if manifest["abi"]["argument_count"] != len(self.operands) + len(self.scalars) + 1:
            raise ValueError(f"{label}: inconsistent ABI arity")
        self.module = (C.c_void_p * words)()
        module_ptr = C.c_void_p(C.addressof(self.module))
        status = C.c_int32()
        for operation, values in (("init", [module_ptr, status]),
                                  ("load_to_device", [module_ptr, C.c_int32(device), status])):
            function = getattr(self.library, f"_mlir_{label}_cuda_{operation}")
            function.argtypes = [pointers]
            function.restype = None
            function(_args_ptr(values))
            if status.value:
                raise RuntimeError(f"{label}: {operation} returned CUDA status {status.value}")

    def scratch_bytes(self, rows):
        return {key: int(rows) * value for key, value in self.scratch_per_row.items()}

    def launch(self, *tensors, scalars, stream=None):
        import torch
        if len(tensors) != len(self.operands) or len(scalars) != len(self.scalars):
            raise ValueError(f"{self.label}: invalid launch arity")
        values = []
        for (name, dtype, align, _), tensor in zip(self.operands, tensors, strict=True):
            if (tensor.device != torch.device("cuda", self.device) or not tensor.is_contiguous()
                    or tensor.data_ptr() % align or tensor.dtype != getattr(torch, dtype)):
                raise ValueError(f"{self.label}.{name}: wrong tensor layout, dtype, alignment or device")
            values.append(C.c_void_p(tensor.data_ptr()))
        values.extend(_SCALARS[kind](value) for (_, kind), value in zip(self.scalars, scalars, strict=True))
        current = torch.cuda.current_stream(self.device) if stream is None else stream
        status = C.c_int32()
        values.extend((C.c_void_p(current.cuda_stream), status))
        self.entry(_args_ptr(values), len(values))
        if status.value:
            raise RuntimeError(f"{self.label}: launch returned CUDA status {status.value}")


def run(args):
    import torch
    from cutlass.runtime import find_runtime_libraries
    runtimes = [C.CDLL(path, mode=C.RTLD_GLOBAL) for path in find_runtime_libraries(enable_tvm_ffi=False)]
    if not runtimes:
        raise RuntimeError("CuTe DSL runtime libraries missing")
    device = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device)
    failures = []
    for suite in args.suite:
        programs = {label: LoadedProgram(args.directory, label, device, f"sm{major}{minor}")
                    for label in _SPECS[suite]}
        try:
            if suite == "hca":
                from hca_attention import run as qualify
                metrics = {label: qualify(args.snapshot, program) for label, program in programs.items()}
            elif suite == "output":
                from output import run as qualify
                metrics = qualify(args.snapshot, programs)
            else:
                qualify = import_module(suite).run
                metrics = qualify(args.snapshot, *programs.values())
        except AssertionError:
            # A numerical mismatch leaves the context usable by the remaining suites.
            traceback.print_exc()
            failures.append(suite)
            continue
        torch.cuda.synchronize(device)
        print(json.dumps({"suite": suite, "result": metrics}), flush=True)
    if failures:
        raise SystemExit(f"failed oracle suites: {', '.join(failures)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    for name in ("export", "run"):
        command = subcommands.add_parser(name)
        command.add_argument("--directory", required=True, type=Path)
        command.add_argument("--suite", nargs="+", choices=_SPECS, default=list(_SPECS))
        if name == "export":
            command.add_argument("--arch", choices=("sm120", "sm121"), required=True)
        else:
            command.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    (export if args.command == "export" else run)(args)


if __name__ == "__main__":
    main()
