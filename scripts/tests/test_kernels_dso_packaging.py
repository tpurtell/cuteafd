"""Tests for Item #738 Phase 3A: single shared baseline x86-64 libcuteafd_kernels.so."""
from __future__ import annotations

import hashlib
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
VERSION_SCRIPT = ROOT / "native/shared/src/cuteafd_kernels.version"
VERIFY_SCRIPT = ROOT / "scripts/build/verify-kernels-dso.sh"
SELFTEST_SRC = ROOT / "native/tests/kernels_dso_selftest.cc"
INCLUDE_DIR = ROOT / "native/shared/include"
CHECK_HOST_ISA = ROOT / "scripts/build/check-host-isa.py"
WIP_NATIVE_STORE = ROOT / "scripts/build/wip-native-store.sh"
RELEASE_COMMON = ROOT / "scripts/lib/release-common.sh"


def test_release_and_wip_packaging_ship_one_shared_kernels_dso_never_duplicated():
    dockerfile = (ROOT / "docker/Dockerfile.release").read_text()
    assert "COPY .cuteafd-release-image/libcuteafd_kernels.so /opt/cuteafd/lib/libcuteafd_kernels.so" in dockerfile
    assert "x86-64-v4/libcuteafd_kernels.so" not in dockerfile

    build_sh = (ROOT / "build.sh").read_text()
    assert 'docker cp "$coordinator_container:/opt/cuteafd/lib/libcuteafd_kernels.so" "$repo_root/dist/coordinator/libcuteafd_kernels.so"' in build_sh
    assert 'docker cp "$container:/opt/cuteafd/lib/libcuteafd_kernels.so" "$destination/libcuteafd_kernels.so"' in build_sh
    assert "coordinator/libcuteafd_kernels.so" in build_sh
    assert "spark-expert/libcuteafd_kernels.so" in build_sh
    assert "x86-64-v4/libcuteafd_kernels.so" not in build_sh

    rel_art = (ROOT / "scripts/build/build-release-artifacts.sh").read_text()
    assert 'test -s "$output_dir/libcuteafd_kernels.so"' in rel_art
    assert '"$output_dir/libcuteafd_native.so" "$output_dir/libcuteafd_kernels.so"' in rel_art
    assert 'verify-kernels-dso.sh' in rel_art
    assert '--selftest "$build_root/native/cuteafd_kernels_dso_selftest"' in rel_art
    assert '--cuteafd "$output_dir/cuteafd"' in rel_art

    wip_art = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    native_items_line = wip_art.split("native_items=(", 1)[1].split(")", 1)[0]
    assert "libcuteafd_kernels.so" in native_items_line.split()
    assert "lib-variants/$host_isa/libcuteafd_kernels.so" not in wip_art
    assert '[[ ! -f libcuteafd_kernels.so ]] || kernels_files+=(libcuteafd_kernels.so)' in wip_art
    assert 'rm -f "$build_dir/native/libcuteafd_kernels.so"' in wip_art
    assert wip_art.count("verify-kernels-dso.sh") == 2

    finalize = (ROOT / "scripts/build/finalize-wip-slot.sh").read_text()
    assert "$incoming/workspace/.cuteafd-wip/libcuteafd_kernels.so" in finalize
    assert "verify-kernels-dso.sh" in finalize

    cmake = (ROOT / "native/CMakeLists.txt").read_text()
    assert 'file(REMOVE "${CMAKE_CURRENT_BINARY_DIR}/libcuteafd_kernels.so")' in cmake

    run_family = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert run_family.count('mv "$raw/libcuteafd_kernels.so" "$tmp_dir/lib/"') == 2
    assert 'sha256sum "$wip_layout/lib/libcuteafd_native.so" "$wip_layout/lib/libcuteafd_kernels.so"' in run_family

    golden_run = (ROOT / "scripts/bench/golden-run.py").read_text()
    assert golden_run.count("f'{SLOT_LIB}/libcuteafd_kernels.so'") == 3

    intake = (ROOT / "scripts/bench/ab-spark-intake.sh").read_text()
    assert "COPY libcuteafd_kernels.so /opt/cuteafd/lib/libcuteafd_kernels.so" in intake
    assert "COPY lib-variants/ /opt/cuteafd/lib/" in intake
    assert "rm -rf /opt/cuteafd/lib/exl3 /opt/cuteafd/lib/fp8 /opt/cuteafd/lib/libcuteafd_kernels.so" in intake

    for selftest_name in (
        "ernie55_moe_post_selftest.py",
        "minimax_mxfp8_padding_selftest.py",
        "draft_bf16_projection_selftest.py",
        "inkling_drafter_stage_selftest.py",
    ):
        text = (ROOT / "native/tests" / selftest_name).read_text()
        assert "cuteafd_dsv4_program_" not in text, selftest_name
        assert "FileNotFoundError" in text, selftest_name


def test_wip_native_store_requires_kernels_dso_and_rejects_presplit_entry(tmp_path: Path):
    script_with_aot = (
        f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; '
        'role=coordinator; host_isas=(x86-64-v4); v41_coordinator_aot=OFF; v41_nvfp4_aot=OFF; '
        'v41_expert_aot=OFF; exl3_aot=OFF; expert_families=""; bf16_families=""; '
        'CUTEAFD_WIP_MINIMAX_AOT=ON; wip_native_required_items'
    )
    res = subprocess.run(["bash", "-c", script_with_aot], capture_output=True, text=True, check=True)
    assert "file libcuteafd_kernels.so" in res.stdout.splitlines()

    script_without_aot = (
        f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; '
        'role=coordinator; host_isas=(x86-64-v4); v41_coordinator_aot=OFF; v41_nvfp4_aot=OFF; '
        'v41_expert_aot=OFF; exl3_aot=OFF; expert_families=""; bf16_families=""; '
        'wip_native_required_items'
    )
    res_off = subprocess.run(["bash", "-c", script_without_aot], capture_output=True, text=True, check=True)
    assert "file libcuteafd_kernels.so" not in res_off.stdout.splitlines()

    # Stale pre-split cache entry missing libcuteafd_kernels.so must be rejected.
    entry = tmp_path / "entry"
    out = entry / "output"
    for d in ("lib-variants", "V41_EXPERT_WORKSPACES"):
        (out / d).mkdir(parents=True)
    for name in (
        "libcuteafd_native.so",
        "PROGRAMS.json",
        "V41_EXPERT_AOT.json",
        "V41_EXPERT_TP_AOT.json",
        "V41_FP8_AOT.json",
    ):
        (out / name).write_bytes(b"ok\n")
    sums = "\n".join(
        f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  ./{n}"
        for n in sorted(p.name for p in out.iterdir() if p.is_file())
    )
    (entry / "NATIVE_SHA256SUMS").write_text(sums + "\n")
    (entry / "COMPLETE").write_text("deadbeef\n")
    req = tmp_path / "required"
    req.write_text(res.stdout)

    check = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; wip_native_store_valid "{entry}" "{req}"'],
        capture_output=True,
        text=True,
    )
    assert check.returncode != 0
    assert "missing required file libcuteafd_kernels.so" in check.stderr

    # Adding libcuteafd_kernels.so and updating NATIVE_SHA256SUMS makes the entry valid.
    (out / "libcuteafd_kernels.so").write_bytes(b"kernels\n")
    sums = "\n".join(
        f"{hashlib.sha256((out / n).read_bytes()).hexdigest()}  ./{n}"
        for n in sorted(p.name for p in out.iterdir() if p.is_file())
    )
    (entry / "NATIVE_SHA256SUMS").write_text(sums + "\n")
    check_ok = subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{WIP_NATIVE_STORE}"; wip_native_store_valid "{entry}" "{req}"'],
        capture_output=True,
        text=True,
    )
    assert check_ok.returncode == 0, check_ok.stderr


def test_release_stage_wip_tree_places_kernels_dso_in_lib_not_share(tmp_path: Path):
    wip_root = tmp_path / "wip"
    slot_ws = wip_root / "slots/test-slot/coordinator/workspace"
    art = slot_ws / ".cuteafd-wip"
    (art / "lib-variants/x86-64-v4").mkdir(parents=True)
    (art / "bin-variants/x86-64-v4").mkdir(parents=True)
    (slot_ws / "docker").mkdir(parents=True)
    (slot_ws / "third_party/sparkinfer").mkdir(parents=True)
    (slot_ws / "scripts/build").mkdir(parents=True)

    (art / "cuteafd").write_text("#!/bin/sh\n")
    (art / "cuteafd").chmod(0o755)
    (art / "bin-variants/x86-64-v4/cuteafd").write_text("#!/bin/sh\n")
    (art / "libcuteafd_native.so").write_bytes(b"native-v2")
    (art / "lib-variants/x86-64-v4/libcuteafd_native.so").write_bytes(b"native-v4")
    (art / "libcuteafd_kernels.so").write_bytes(b"kernels-baseline")
    (art / "PROGRAMS.json").write_text('{"programs":[]}\n')
    (slot_ws / "docker/release-entrypoint.sh").write_text("#!/bin/sh\n")
    (slot_ws / "third_party/sparkinfer.lock.json").write_text("{}\n")
    (slot_ws / "scripts/build/verify-sparkinfer-source.py").write_text("#!/usr/bin/env python3\n")

    dest = tmp_path / "staged"
    dest.mkdir()
    res = subprocess.run(
        [
            "bash",
            "-c",
            f'set -euo pipefail; export WIP_ROOT="{wip_root}"; source "{RELEASE_COMMON}"; '
            f'release_stage_wip_tree nonexistent-container test-slot coordinator "{dest}"',
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, res.stderr
    assert (dest / "lib/libcuteafd_native.so").read_bytes() == b"native-v2"
    assert (dest / "lib/x86-64-v4/libcuteafd_native.so").read_bytes() == b"native-v4"
    assert (dest / "lib/libcuteafd_kernels.so").read_bytes() == b"kernels-baseline"
    assert not (dest / "share/libcuteafd_kernels.so").exists()
    assert not (dest / "lib/x86-64-v4/libcuteafd_kernels.so").exists()


@pytest.mark.skipif(
    platform.machine() != "x86_64" or shutil.which("cc") is None or shutil.which("nm") is None,
    reason="requires x86_64 C compiler and binutils",
)
def test_kernels_version_script_hides_stubs_and_baseline_isa_has_no_avx(tmp_path: Path):
    stub_src = tmp_path / "stub.c"
    stub_obj = tmp_path / "stub.o"
    stub_archive = tmp_path / "libstub.a"
    wrapper_src = tmp_path / "wrapper.c"
    wrapper_obj = tmp_path / "wrapper.o"
    dso = tmp_path / "libcuteafd_kernels.so"

    stub_src.write_text(
        "int _mlir_cuteafd_fake_kernel_cuda_init(void **a) { (void)a; return 0; }\n"
        "int cuteafd_fake_kernel_stub(int n) { int s = 0; for (int i = 0; i < n; ++i) s += i; return s; }\n"
    )
    wrapper_src.write_text(
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "struct Info { char name[128]; uint32_t pointers, scalars; char kinds[16]; };\n"
        "extern int _mlir_cuteafd_fake_kernel_cuda_init(void **);\n"
        "extern int cuteafd_fake_kernel_stub(int);\n"
        '__attribute__((visibility("default"))) uint32_t cuteafd_kernels_program_count(void) { void *a[1] = {0}; return (uint32_t)_mlir_cuteafd_fake_kernel_cuda_init(a) + (uint32_t)(cuteafd_fake_kernel_stub(4) > 0 ? 1 : 0); }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *o) { if (i >= 1 || !o) return 1; memset(o, 0, sizeof(*o)); strcpy(o->name, "fake_prog"); o->pointers = 1; o->scalars = 1; o->kinds[0] = \'i\'; return 0; }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_load(uint32_t i) { return i == 0 ? 0 : 1; }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *st) { (void)p;(void)s;(void)st; return i == 0 ? 0 : 1; }\n'
    )
    compile_flags = ["-fPIC", "-O2", "-march=x86-64", "-ffp-contract=off", "-fvisibility=hidden"]
    subprocess.run(["cc", "-c", *compile_flags, str(stub_src), "-o", str(stub_obj)], check=True)
    subprocess.run(["ar", "qcs", str(stub_archive), str(stub_obj)], check=True)
    subprocess.run(["cc", "-c", *compile_flags, str(wrapper_src), "-o", str(wrapper_obj)], check=True)
    subprocess.run(
        [
            "cc",
            "-shared",
            str(wrapper_obj),
            "-Wl,--whole-archive",
            str(stub_archive),
            "-Wl,--no-whole-archive",
            f"-Wl,--version-script={VERSION_SCRIPT}",
            "-Wl,-z,defs",
            "-Wl,--enable-new-dtags",
            "-Wl,-rpath,$ORIGIN",
            "-o",
            str(dso),
        ],
        check=True,
    )

    # 1. Dynamic symbol table exports ONLY the 4 explicit cuteafd_kernels_program_* entry points.
    nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(dso)], text=True)
    exported = {
        line.split()[-1].split("@", 1)[0]
        for line in nm_out.splitlines()
        if len(line.split()) >= 3 and line.split()[1] in ("T", "W", "D", "B", "R")
    }
    expected = {
        "cuteafd_kernels_program_count",
        "cuteafd_kernels_program_info",
        "cuteafd_kernels_program_load",
        "cuteafd_kernels_program_launch",
    }
    assert exported == expected, exported

    # 2. Baseline x86-64 compilation emits zero AVX/AVX2/AVX-512 instructions.
    disasm = subprocess.check_output(["objdump", "-dw", str(dso)], text=True)
    assert not re.search(r"\b(?:ymm|zmm)[0-9]+\b|\bk[0-7]\b", disasm), "AVX/AVX-512 leaked into baseline x86-64 DSO"

    # 3. Release host-ISA checker accepts the baseline DSO and never exempts libcuteafd_kernels.so.
    isa_check = subprocess.run([sys.executable, str(CHECK_HOST_ISA), str(dso)], capture_output=True, text=True)
    assert isa_check.returncode == 0, isa_check.stderr

    # 4. DT_RUNPATH (not legacy DT_RPATH) is recorded with $ORIGIN.
    dyn = subprocess.check_output(["readelf", "-d", str(dso)], text=True)
    assert "(RUNPATH)" in dyn and "$ORIGIN" in dyn, dyn
    assert "(RPATH)" not in dyn, dyn


@pytest.mark.skipif(
    shutil.which("cc") is None or shutil.which("c++") is None or shutil.which("nm") is None,
    reason="requires C/C++ compiler and binutils",
)
def test_verify_kernels_dso_script_gates_real_exports_selftest_and_failures(tmp_path: Path):
    native_src = tmp_path / "native.c"
    native_so = tmp_path / "libcuteafd_native.so"
    native_src.write_text(
        "#include <stdint.h>\n"
        "#include <stddef.h>\n"
        "typedef struct { const char *a,*b,*c; int32_t l,co; size_t by; int32_t bk; uintptr_t h; } mf_t;\n"
        "typedef void (*cb_t)(const mf_t *);\n"
        "static cb_t g_cb = 0;\n"
        "void cuteafd_set_memory_failure_callback(cb_t cb) { g_cb = cb; }\n"
        "void cuteafd_memory_failure(const mf_t *f) { if (g_cb) g_cb(f); }\n"
    )
    subprocess.run(["cc", "-shared", "-fPIC", str(native_src), "-o", str(native_so)], check=True)

    kernels_src = tmp_path / "kernels.c"
    kernels_so = tmp_path / "libcuteafd_kernels.so"
    kernels_src.write_text(
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "struct Info { char name[128]; uint32_t pointers, scalars; char kinds[16]; };\n"
        "uint32_t hidden_stub(void) { return 1; }\n"
        '__attribute__((visibility("default"))) uint32_t cuteafd_kernels_program_count(void) { return hidden_stub(); }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_info(uint32_t i, struct Info *o) {\n'
        '  if (i >= 1 || !o) return 1; memset(o, 0, sizeof(*o)); strcpy(o->name, "ok_prog"); o->pointers = 1; o->scalars = 1; o->kinds[0] = \'i\'; return 0;\n'
        "}\n"
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_load(uint32_t i) { return i == 0 ? 0 : 1; }\n'
        '__attribute__((visibility("default"))) int32_t cuteafd_kernels_program_launch(uint32_t i, void *const *p, const uint64_t *s, void *st) { (void)p;(void)s;(void)st; return i == 0 ? 0 : 1; }\n'
    )
    base_flags = ["-shared", "-fPIC", "-O2", "-fvisibility=hidden", "-Wl,-z,defs"]
    if platform.machine() == "x86_64":
        base_flags.append("-march=x86-64")
    subprocess.run(
        [
            "cc",
            *base_flags,
            f"-Wl,--version-script={VERSION_SCRIPT}",
            "-Wl,--enable-new-dtags",
            "-Wl,-rpath,$ORIGIN",
            str(kernels_src),
            "-o",
            str(kernels_so),
        ],
        check=True,
    )

    selftest_bin = tmp_path / "cuteafd_kernels_dso_selftest"
    subprocess.run(
        ["c++", "-std=c++17", "-UNDEBUG", f"-I{INCLUDE_DIR}", str(SELFTEST_SRC), "-ldl", "-o", str(selftest_bin)],
        check=True,
    )

    # Positive: exact 4 exports + RUNPATH + real C++ reversed-order dlopen selftest passes.
    ok = subprocess.run(
        [str(VERIFY_SCRIPT), "--kernels", str(kernels_so), "--native", str(native_so), "--selftest", str(selftest_bin)],
        capture_output=True,
        text=True,
    )
    assert ok.returncode == 0, ok.stderr
    assert "kernels_dso_selftest: PASS" in ok.stdout
    assert "verify-kernels-dso: PASS" in ok.stdout

    # Negative 1: leaked extra symbol (dropped version script) fails closed.
    leaked_so = tmp_path / "libcuteafd_kernels_leaked.so"
    subprocess.run(
        ["cc", *base_flags, "-Wl,--enable-new-dtags", "-Wl,-rpath,$ORIGIN", str(kernels_src), "-o", str(leaked_so)],
        check=True,
    )
    # Without version script, default-visibility extra symbol leaks if added.
    extra_src = tmp_path / "kernels_extra.c"
    extra_src.write_text(
        kernels_src.read_text()
        + '__attribute__((visibility("default"))) void cuteafd_set_memory_failure_callback(void *p) { (void)p; }\n'
    )
    subprocess.run(
        ["cc", *base_flags, "-Wl,--enable-new-dtags", "-Wl,-rpath,$ORIGIN", str(extra_src), "-o", str(leaked_so)],
        check=True,
    )
    bad_export = subprocess.run(
        [str(VERIFY_SCRIPT), "--kernels", str(leaked_so), "--native", str(native_so)],
        capture_output=True,
        text=True,
    )
    assert bad_export.returncode != 0
    assert "dynamic export set mismatch" in bad_export.stderr

    # Negative 2: legacy program symbol still exported by libcuteafd_native.so fails closed.
    legacy_native_src = tmp_path / "legacy_native.c"
    legacy_native_so = tmp_path / "libcuteafd_native_legacy.so"
    legacy_native_src.write_text(native_src.read_text() + "uint32_t cuteafd_dsv4_program_count(void) { return 0; }\n")
    subprocess.run(["cc", "-shared", "-fPIC", str(legacy_native_src), "-o", str(legacy_native_so)], check=True)
    bad_native = subprocess.run(
        [str(VERIFY_SCRIPT), "--kernels", str(kernels_so), "--native", str(legacy_native_so)],
        capture_output=True,
        text=True,
    )
    assert bad_native.returncode != 0
    assert "still exports program table symbols" in bad_native.stderr

    # Negative 3: legacy DT_RPATH (without --enable-new-dtags) fails closed.
    rpath_so = tmp_path / "libcuteafd_kernels_rpath.so"
    subprocess.run(
        [
            "cc",
            *base_flags,
            f"-Wl,--version-script={VERSION_SCRIPT}",
            "-Wl,--disable-new-dtags",
            "-Wl,-rpath,$ORIGIN",
            str(kernels_src),
            "-o",
            str(rpath_so),
        ],
        check=True,
    )
    bad_rpath = subprocess.run(
        [str(VERIFY_SCRIPT), "--kernels", str(rpath_so), "--native", str(native_so)],
        capture_output=True,
        text=True,
    )
    assert bad_rpath.returncode != 0
    assert "DT_RPATH" in bad_rpath.stderr or "DT_RUNPATH" in bad_rpath.stderr


@pytest.mark.skipif(
    shutil.which("cc") is None
    or shutil.which("ar") is None
    or shutil.which("cmake") is None
    or shutil.which("ninja") is None,
    reason="requires C compiler, ar, cmake, and ninja",
)
def test_dsv4_programs_archive_uses_response_file_beyond_arg_max(tmp_path: Path):
    dsv4_cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text(encoding="utf-8")
    assert "dsv4_programs.ar.rsp" in dsv4_cmake
    assert "/*.o" not in dsv4_cmake

    # Compile one tiny object and expose 1,500 symlinks under a deep build path
    # (> 2.4 MiB total argv, exceeding Linux ARG_MAX = 2 MiB) via the real
    # dsv4_programs.cmake Ninja rule.
    obj_count = 1500
    src = tmp_path / "tiny.c"
    src.write_text("int cuteafd_rsp_probe(void) { return 7; }\n", encoding="utf-8")
    base_obj = tmp_path / "base.o"
    subprocess.run(["cc", "-c", str(src), "-o", str(base_obj)], check=True)

    exporter = tmp_path / "fake_exporter.py"
    exporter.write_text(
        "#!/usr/bin/env python3\n"
        "import pathlib, sys\n"
        "out = pathlib.Path(sys.argv[sys.argv.index('--output-dir') + 1])\n"
        "out.mkdir(parents=True, exist_ok=True)\n"
        "(out / 'dsv4_programs.h').write_text('')\n"
        "(out / 'dsv4_programs.json').write_text('{}')\n"
        f"base = pathlib.Path({str(base_obj)!r})\n"
        f"for idx in range({obj_count}):\n"
        "    (out / f\"prog_{idx:05d}_{'x' * 180}.o\").symlink_to(base)\n",
        encoding="utf-8",
    )
    exporter.chmod(0o755)

    proj = tmp_path / "proj"
    proj.mkdir()
    build = (
        tmp_path
        / ("build with spaces " + "a" * 120)
        / ("b" * 120)
        / ("c" * 200)
        / ("d" * 200)
        / ("e" * 200)
        / ("f" * 200)
        / ("g" * 200)
        / ("h" * 200)
    )
    (proj / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(dsv4_ar_rsp NONE)\n"
        f'set(CMAKE_AR "{shutil.which("ar")}")\n'
        f'set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / "native"}")\n'
        'set(CUTEAFD_CUDA_ARCHITECTURES "120")\n'
        "set(CUTEAFD_ENABLE_GLM54_AOT ON)\n"
        "set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)\n"
        f'set(Python3_EXECUTABLE "{exporter}")\n'
        "add_custom_target(cuteafd_verify_sparkinfer_source)\n"
        f'include("{ROOT / "native/cmake/shared/dsv4_programs.cmake"}")\n',
        encoding="utf-8",
    )
    subprocess.run(["cmake", "-S", str(proj), "-B", str(build), "-G", "Ninja"], check=True, timeout=60)
    subprocess.run(
        ["cmake", "--build", str(build), "--target", "cuteafd_dsv4_programs_export"],
        check=True,
        timeout=120,
    )
    out_dir = build / "dsv4_programs"
    argv_bytes = sum(len(str(p)) + 1 for p in out_dir.glob("*.o"))
    assert argv_bytes > 2 * 1024 * 1024, argv_bytes
    archive = out_dir / "libcuteafd_dsv4_programs.a"
    members = subprocess.check_output(["ar", "t", str(archive)], text=True).splitlines()
    assert len(members) == obj_count
    assert not (build / "dsv4_programs.ar.rsp").exists()
