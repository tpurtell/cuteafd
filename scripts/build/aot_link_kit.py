"""Install a release-image link kit, or cold-test it without a GPU or source checkout.

In either release image run python3 /opt/cuteafd/scripts/build/aot_link_kit.py smoke.
The smoke deliberately runs separately from baking the image. It builds one real
program in a disposable directory and leaves no kernel pack behind.
"""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SHARE = ROOT / "share"
KIT = SHARE / "aot-link-kit"
IDENTITY = SHARE / "AOT_TOOLCHAIN_IDENTITY.json"
CUDA = Path("/usr/local/cuda")
SOURCES = (
    "src/dsv4_programs.cc", "src/cuteafd_kernels.version",
    "include/cuteafd_dsv4_programs.h", "include/cuteafd_fp8_moe.h",
    "include/cuteafd_experts.h", "include/cuteafd_exl3_wire.h",
    "include/cuteafd_status.h", "include/memory_failure.h", "include/cuteafd_memory_kind.h",
)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def output(*argv):
    return subprocess.check_output(argv, text=True, env={**os.environ, "LC_ALL": "C"}).strip()


def target(machine, role, capability):
    # RFC cache namespace labels. The exporter selects its own DSL instruction
    # target (sm_120a / sm_121a) from the numeric capability.
    return {
        ("x86_64", "coordinator", "120"): "sm_120f",
        ("aarch64", "expert", "121"): "sm_121",
    }[machine, role, capability]


def link_recipe(machine, runtime):
    import package_exl3_aot as exl3
    import package_fp8_moe_aot as fp8

    cuda_lib = CUDA / "lib64"
    driver = cuda_lib / "stubs/libcuda.so"
    inputs = {"cudart": cuda_lib / "libcudart.so", "cuda_driver": driver,
              "cute_dsl_runtime": runtime}
    args = SimpleNamespace(cxx="/usr/bin/g++", cuda_include=CUDA / "include",
                           cuda_libdir=cuda_lib, cuda_driver=driver, runtime=runtime)
    flags = ["-O3", "-DNDEBUG", "-std=c++17", "-fPIC", "-ffp-contract=off", "-fvisibility=hidden",
             "-fvisibility-inlines-hidden"]
    if machine == "x86_64":
        flags.append("-march=x86-64")
    # Templates are argv arrays, never shell commands. Expand the repeated
    # object argument in exporter order. Keep $ORIGIN literal and stubs off RUNPATH.
    raw = Path("{raw}")
    bridge, routes = exl3.variant_link_commands(args, raw, Path("{destination}"), True,
                                               labels=["{label}"])
    return {
        "schema": 1, "host_machine": machine,
        "libraries": {name: {"path": str(path), "resolved": str(path.resolve(strict=True)),
                             "sha256": digest(path)} for name, path in inputs.items()},
        "archive": ["/usr/bin/ar", "rcsD", "{build}/objects.a", "{build}/{label}.o"],
        "generic": [
            args.cxx, *flags, "-I{kit}/include", "-I{build}", f"-I{args.cuda_include}",
            "{kit}/src/dsv4_programs.cc", "-shared", "-Wl,--whole-archive", "{build}/objects.a",
            "-Wl,--no-whole-archive", *map(str, inputs.values()),
            "-Wl,--version-script={kit}/src/cuteafd_kernels.version", "-Wl,-z,defs",
            "-Wl,--enable-new-dtags", f"-Wl,-rpath,{runtime.parent}:{cuda_lib}:$ORIGIN",
            "-o", "{target}",
        ],
        "exl3": bridge, "exl3_routes": routes,
        "fp8": fp8.variant_link_command(args, raw, Path("{object_root}"), Path("{target}"), ["{stem}"]),
    }


def cutlass_records():
    names = {"nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-base",
             "nvidia-cutlass-dsl-libs-core", "nvidia-cutlass-dsl-libs-cu13"}
    names.update(name for dist in metadata.distributions()
                 if (name := (dist.name or "").lower().replace("_", "-")).startswith("nvidia-cutlass-dsl-libs-"))
    records = {}
    for name in names:
        record = metadata.distribution(name).read_text("RECORD")
        if not record:
            raise ValueError(f"{name} lacks a wheel RECORD")
        records[name] = hashlib.sha256(record.encode()).hexdigest()
    return hashlib.sha256(canonical(records)).hexdigest()


def identity(arch, recipe, manifest):
    import _export_cache as cache
    from package_exl3_aot import _cuda_include_tree_digest

    include = CUDA / "include"
    (include / "cuda_runtime.h").resolve(strict=True)
    facts = {
        "schema": 2, "arch_sm": arch, "host_machine": recipe["host_machine"],
        "python_xy": f"{sys.version_info.major}.{sys.version_info.minor}",
        "cutlass_dsl_version": metadata.version("nvidia-cutlass-dsl"),
        "cutlass_dsl_record_sha256": cutlass_records(),
        "tvm_ffi_version": metadata.version("apache-tvm-ffi"),
        "cuda_tile_version": metadata.version("cuda-tile"),
        "triton_version": metadata.version("triton"),
        "ptxas_version": output(CUDA / "bin/ptxas", "--version"),
        "cxx_version": output(recipe["generic"][0], "--version") + "\n" + output("/usr/bin/ld", "--version"),
        "cuda_headers_sha256": _cuda_include_tree_digest(str(include), cache),
        "cute_dsl_runtime_sha256": recipe["libraries"]["cute_dsl_runtime"]["sha256"],
        "link_kit_sha256": hashlib.sha256(manifest).hexdigest(),
        "static_env": {k: v for k, v in cache.static_environment().items()
                       if k.startswith(("CUTE_DSL_", "CUTLASS_", "NVCC_", "PTXAS_", "TRITON_"))},
    }
    return canonical({**facts, "toolchain_key": cache.stable(facts)})


def materialize(source=None):
    machine = platform.machine()
    arch = target(machine, os.environ["CUTEAFD_ROLE"], os.environ["CUTEAFD_CUDA_ARCH"])
    if KIT.is_symlink():
        raise ValueError(f"unexpected AOT link kit symlink: {KIT}")
    # Check the tree before writing anything. Extra headers beside the wrapper
    # can shadow generated inputs, and directory links can redirect installation.
    for path in KIT.rglob("*"):
        if path.is_symlink() or (not path.is_dir() and
                path.relative_to(KIT).as_posix() not in (*SOURCES, "link_recipe.json", "manifest.json")):
            raise ValueError(f"unexpected AOT link kit input: {path}")
    if source:
        for name in SOURCES:
            dest = KIT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.unlink(missing_ok=True)
            shutil.copyfile(source / name, dest)
    runtime_dir = output(sys.executable, "-m", "cutlass.cute.export.aot_config", "--libdir")
    recipe = link_recipe(machine, Path(runtime_dir) / "libcute_dsl_runtime.so")

    def publish(path, data):
        if source:
            path.unlink(missing_ok=True)
            path.write_bytes(data)
        elif path.read_bytes() != data:
            raise ValueError(f"stale AOT link kit: {path}")

    publish(KIT / "link_recipe.json", canonical(recipe))
    files = {name: digest(KIT / name) for name in (*SOURCES, "link_recipe.json")}
    manifest = canonical({"schema": 1, "files": files})
    publish(KIT / "manifest.json", manifest)
    publish(IDENTITY, identity(arch, recipe, manifest))


def verify_dso(path, env):
    dynamic = output("readelf", "-d", path)
    if any("stubs" in line for line in dynamic.splitlines() if "(RUNPATH)" in line):
        raise ValueError("CUDA driver stubs must not appear in DT_RUNPATH")
    subprocess.run(["bash", ROOT / "scripts/build/verify-kernels-dso.sh",
                    "--kernels", path, "--native", ROOT / "lib/libcuteafd_native.so",
                    "--cuteafd", ROOT / "bin/cuteafd", "--manifest", path.parent / "dsv4_programs.json"],
                   check=True, env=env)
    symbols = output("nm", "-a", path)
    if "cuteafd_memory_failure" in symbols or "memory_failure.cc" in symbols:
        raise ValueError("kernel DSO duplicates the native memory-failure owner")


def smoke_environment(build):
    # Start with image dependencies and pinned compiler knobs only. Do not
    # inherit export caches, worker budgets, build kinds, or host slot paths.
    env = {key: os.environ[key] for key in ("PATH", "LD_LIBRARY_PATH", "PYTHONPATH", "CUDA_HOME",
                                           "CUTEAFD_CUDA_ARCH", "CUTEAFD_ROLE") if key in os.environ}
    env.update(json.loads(IDENTITY.read_bytes())["static_env"])
    # Numeric container UIDs may lack a passwd entry. Keep Torch's cache and
    # getpass lookups independent of the host account.
    env.update(USER="cuteafd", LOGNAME="cuteafd", HOME=str(build), XDG_CACHE_HOME=str(build / "cache"),
               TORCHINDUCTOR_CACHE_DIR=str(build / "torchinductor"),
               CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void",
               CUTE_DSL_CACHE_DIR=str(build / "dsl"), TRITON_CACHE_DIR=str(build / "triton"),
               CUTEAFD_EXPORT_SLOT_DIR=str(build / "slots"), CUTEAFD_EXPORT_HOST_SLOT_DIR=str(build / "host"),
               TMPDIR=str(build), CUTEAFD_EXPORT_JOBS="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def probe_expert_links(recipe, obj, env):
    # Exercise the three packager templates without compiling a model. Reuse
    # the exported CuTe object for the two DSL bridges. Take API addresses
    # to force CUDA symbol resolution without ever executing a device call.
    build = obj.parent
    (build / "routes").mkdir()
    bridge = '#include <cuda_runtime.h>\nextern "C" auto probe() { return &cudaRuntimeGetVersion; }\n'
    (build / "v41_exl3_bridge.cc").write_text(bridge)
    (build / "fp8moe_bridge.cc").write_text(bridge)
    (build / "routes/v41_exl3_routes.cc").write_text(
        '#include <cuda.h>\nextern "C" auto probe() { return &cuDriverGetVersion; }\n')
    libs = recipe["libraries"]
    (build / "libcuda.so.1").symlink_to(libs["cuda_driver"]["path"])
    # The packagers rely on their runtime loader. Only the probe subprocess
    # sees the stub alias, never the linked DSOs' RUNPATH.
    paths = [str(build), str(Path(libs["cute_dsl_runtime"]["path"]).parent),
             str(Path(libs["cudart"]["path"]).parent)]
    probe_env = dict(env, LD_LIBRARY_PATH=os.pathsep.join(paths))
    for step in ("exl3", "exl3_routes", "fp8"):
        command = [arg.format(raw=build, object_root=build, label=obj.stem, stem=obj.stem,
                              destination=build, target=build / "libcuteafd_fp8moe.so")
                   for arg in recipe[step]]
        subprocess.run(command, check=True, env=env)
        subprocess.run([sys.executable, "-c", """
import ctypes, os, sys
probe = ctypes.CDLL(sys.argv[1], mode=os.RTLD_NOW | os.RTLD_LOCAL).probe
probe.restype = ctypes.c_void_p
if not probe():
    raise RuntimeError("unresolved CUDA entry point")
""", command[command.index("-o") + 1]], env=probe_env, check=True)


def link_generic(build, recipe, labels, target, env):
    # Bound each ar invocation even for long paths. rcsD appends new
    # members in argument order. Never reuse an archive across groups.
    if not labels:
        raise ValueError("empty AOT link group")
    if os.path.lexists(build / "objects.a") or os.path.lexists(target):
        raise ValueError("expected fresh link stage")
    *prefix, member = recipe["archive"]
    for offset in range(0, len(labels), 128):
        argv = [arg.format(build=build) for arg in prefix]
        argv.extend(member.format(build=build, label=name) for name in labels[offset:offset + 128])
        subprocess.run(argv, check=True, env=env)
    subprocess.run([arg.format(kit=KIT, build=build, target=target)
                    for arg in recipe["generic"]], check=True, env=env)
    verify_dso(target, env)


# Bump with the Rust dense group manifest format in aot_package/dense/link.rs.
DENSE_GROUP_FORMAT = "cuteafd dense group sm120 v1"


def dense_owner(manifest, identity):
    group = manifest["group"]
    entries = group["entries"]
    names = [record["name"] for record in manifest["programs"]]
    if (manifest["schema"] != 1 or manifest["capability"] != [12, 0] or not names
            or names != sorted(set(names)) or names != [name for name, _ in entries]
            or any(not re.fullmatch(r"dense_trellis_k6_[a-zA-Z0-9_]+", name) or len(name) >= 128
                   or not re.fullmatch(r"[a-f0-9]{64}", key) for name, key in entries)
            or identity["arch_sm"] != "sm_120f"
            or any(group[k] != identity[k] for k in ("arch_sm", "toolchain_key", "link_kit_sha256"))):
        raise ValueError("invalid SM120 dense group ownership")
    key = hashlib.sha256(canonical([DENSE_GROUP_FORMAT, entries, group["link_kit_sha256"],
                                    group["toolchain_key"], group["arch_sm"]])).hexdigest()
    if group["group_key"] != key or group["library"] != f"libcuteafd_launch_{key}.so":
        raise ValueError("dense group key or library mismatch")
    return names


def link_dense(build):
    from cuteafd_aot_compile import configure_workers, jobs

    if os.environ.get("CUTEAFD_AOT_OFFLINE") == "1":
        raise ValueError("offline cache mode forbids lazy linking")
    os.environ.update(CUDA_VISIBLE_DEVICES="", NVIDIA_VISIBLE_DEVICES="void")
    configure_workers("coordinator")
    with jobs.export_slot():
        materialize()
        manifest = json.loads((build / "dsv4_programs.json").read_bytes())
        names = dense_owner(manifest, json.loads(IDENTITY.read_bytes()))
        print(f'[aot] linking {len(names)} dense programs into {manifest["group"]["library"]}',
              file=sys.stderr, flush=True)
        import export_b12x_dsv4_aot as exporter
        from b12x.integration.cuteafd import validate_exported_header
        from package_exl3_aot import verify_object_target

        rows = []
        for program in manifest["programs"]:
            name, geometry = program["name"], program["geometry"]
            obj = build / f"{name}.o"
            if (program["family"] != "dense_trellis_k6" or "card_plans" in program
                    or digest(obj) != program["object_sha256"]):
                raise ValueError(f"{name}: invalid SM120 dense object")
            verify_object_target(obj, (12, 0))
            scalars = [(s["name"], s["type"]) for s in program["scalars"]]
            if geometry.get("runtime_sm_count"):
                scalars.append(("device_sm_count", "int32"))
            kinds, public = exporter.native_scalar_abi(name, geometry, scalars)
            abi = SimpleNamespace(name=name, operands=[SimpleNamespace(name=p["name"]) for p in program["pointers"]],
                                  scalars=[SimpleNamespace(name=n, ctype=t) for n, t in scalars])
            checked = validate_exported_header(abi, build / f"{name}.h", "cuteafd_" + name)
            if (checked["symbol"] != program["entry"] or len(public) > 16
                    or checked["argument_count"] + 1 > 64):
                raise ValueError(f"{name}: dense header ABI mismatch")
            row = exporter.native_table_entry(name, [exporter.native_module(name, checked["symbol"])],
                                              len(abi.operands), kinds, exporter.program_minimum_sms(name, geometry))
            if (build / f"{name}.table").read_text() != exporter.native_table_header([name], 0, [row]):
                raise ValueError(f"{name}: dense table disagrees with selected ABI")
            rows.append(row)
        (build / "dsv4_programs.h").write_text(exporter.native_table_header(names, 0, rows))
        link_generic(build, json.loads((KIT / "link_recipe.json").read_bytes()), names,
                     build / manifest["group"]["library"], smoke_environment(build))


def cold_link(build):
    recipe = json.loads((KIT / "link_recipe.json").read_bytes())
    env = smoke_environment(build)
    subprocess.run([sys.executable, ROOT / "python/tools/aot/export_b12x_dsv4_aot.py",
                    "--output-dir", build, "--geometry", "expert_reply", "--only", "reduce",
                    "--capability", env["CUTEAFD_CUDA_ARCH"]], env=env, check=True)
    obj, = build.glob("*.o")
    target = build / "libcuteafd_kernels.so"
    link_generic(build, recipe, [obj.stem], target, env)
    probe_expert_links(recipe, obj, env)


if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "python/tools" / directory) for directory in ("lib", "aot")]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("install", "verify", "smoke", "link-dense"))
    parser.add_argument("--source", type=Path, help="native/shared tree (install only)")
    parser.add_argument("--build", type=Path, help="private pinned input stage (link-dense only)")
    args = parser.parse_args()
    if (args.action == "install") != bool(args.source):
        parser.error("provide --source exactly for install")
    if (args.action == "link-dense") != (args.build is not None):
        parser.error("provide --build exactly for link-dense")
    if args.action == "link-dense":
        link_dense(args.build.resolve(strict=True))
    else:
        materialize(args.source)
    if args.action == "smoke":
        with tempfile.TemporaryDirectory() as directory:
            cold_link(Path(directory))
