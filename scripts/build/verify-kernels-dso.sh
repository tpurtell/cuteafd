#!/usr/bin/env bash
# Verify a built libcuteafd_kernels.so against its export-set, ELF RUNPATH,
# host-ISA, and runtime dlopen/loader contracts.
#
# Usage:
#   verify-kernels-dso.sh --kernels PATH --native PATH \
#     [--selftest PATH] [--cuteafd PATH --manifest PATH]
#
# Runs CPU-only (no GPU required). When the library needs libcuda.so.1 and no
# real CUDA driver is installed (e.g. CPU-only build containers), resolves the
# CUDA toolkit's libcuda stub.
set -euo pipefail

kernels=""
native=""
selftest=""
cuteafd=""
manifest=""

while (($# > 0)); do
  case "$1" in
    --kernels) kernels="${2:?--kernels requires a path}"; shift 2 ;;
    --native) native="${2:?--native requires a path}"; shift 2 ;;
    --selftest) selftest="${2:?--selftest requires a path}"; shift 2 ;;
    --cuteafd) cuteafd="${2:?--cuteafd requires a path}"; shift 2 ;;
    --manifest) manifest="${2:?--manifest requires a path}"; shift 2 ;;
    *)
      echo "verify-kernels-dso.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$kernels" || -z "$native" ]]; then
  echo "usage: verify-kernels-dso.sh --kernels PATH --native PATH [--selftest PATH] [--cuteafd PATH --manifest PATH]" >&2
  exit 2
fi
if [[ ( -n "$cuteafd" && -z "$manifest" ) || ( -z "$cuteafd" && -n "$manifest" ) ]]; then
  echo "verify-kernels-dso.sh: --cuteafd and --manifest must be passed together" >&2
  exit 2
fi

test -s "$kernels" || { echo "verify-kernels-dso.sh: missing or empty kernel library: $kernels" >&2; exit 1; }
test -s "$native" || { echo "verify-kernels-dso.sh: missing or empty native library: $native" >&2; exit 1; }

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1. Exact dynamic export set, absence of legacy/callback leaks, and ELF RUNPATH check.
python3 - "$kernels" "$native" <<'PY'
import re
import subprocess
import sys
from pathlib import Path

kernels = Path(sys.argv[1])
native = Path(sys.argv[2])

EXPECTED_EXPORTS = {
    "cuteafd_kernels_program_count",
    "cuteafd_kernels_program_info",
    "cuteafd_kernels_program_load",
    "cuteafd_kernels_program_launch",
}
DYNAMIC_DEF_TYPES = {"T", "W", "D", "B", "R", "V", "u", "i", "G", "S"}


def defined_dyn_symbols(path: Path) -> set[str]:
    out = subprocess.check_output(["nm", "-D", "--defined-only", str(path)], text=True)
    syms: set[str] = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[1] in DYNAMIC_DEF_TYPES:
            syms.add(parts[2].split("@", 1)[0])
    return syms


kernel_syms = defined_dyn_symbols(kernels)
missing = sorted(EXPECTED_EXPORTS - kernel_syms)
unexpected = sorted(kernel_syms - EXPECTED_EXPORTS)
if missing or unexpected:
    sys.stderr.write(
        f"verify-kernels-dso.sh: {kernels} dynamic export set mismatch "
        f"(missing={missing}, unexpected={unexpected})\n"
    )
    sys.exit(1)

native_syms = defined_dyn_symbols(native)
leaked_in_native = sorted(
    sym for sym in native_syms
    if sym.startswith(("cuteafd_dsv4_program_", "cuteafd_kernels_program_"))
    or sym == "cuteafd_kernels_api"
)
if leaked_in_native:
    sys.stderr.write(
        f"verify-kernels-dso.sh: {native} still exports program table symbols: {leaked_in_native}\n"
    )
    sys.exit(1)

dyn = subprocess.check_output(["readelf", "-d", str(kernels)], text=True)
if "(RUNPATH)" not in dyn:
    sys.stderr.write(f"verify-kernels-dso.sh: {kernels} lacks DT_RUNPATH\n")
    sys.exit(1)
if "(RPATH)" in dyn:
    sys.stderr.write(f"verify-kernels-dso.sh: {kernels} has legacy DT_RPATH\n")
    sys.exit(1)
needed = re.findall(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]", dyn)
if "libcuteafd_native.so" in needed:
    sys.stderr.write(f"verify-kernels-dso.sh: {kernels} must not depend on libcuteafd_native.so\n")
    sys.exit(1)
PY

# 2. On x86_64, audit baseline host-ISA compliance on the real kernel DSO.
if [[ "$(uname -m)" == x86_64 && -f "$script_dir/check-host-isa.py" ]]; then
  python3 "$script_dir/check-host-isa.py" "$kernels"
fi

# 3. Runtime dlopen checks (C++ reversed-order selftest and/or real Rust cuteafd programs-check).
if [[ -n "$selftest" || -n "$cuteafd" ]]; then
  cuda_driver_present() {
    local cache
    cache="$(ldconfig -p 2>/dev/null || true)"
    grep -q 'libcuda\.so\.1 ' <<<"$cache"
  }
  needs_libcuda() {
    local dyn
    dyn="$(readelf -d "$kernels" "$native" 2>/dev/null || true)"
    grep -q '\[libcuda\.so\.1\]' <<<"$dyn"
  }

  stub_dir=""
  if needs_libcuda && ! cuda_driver_present; then
    for candidate in /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/targets/*/lib/stubs/libcuda.so; do
      if [[ -f "$candidate" ]]; then
        stub_dir="$(mktemp -d)"
        trap 'rm -rf -- "$stub_dir"' EXIT
        ln -s "$candidate" "$stub_dir/libcuda.so.1"
        break
      fi
    done
    [[ -n "$stub_dir" ]] || {
      echo "verify-kernels-dso.sh: no CUDA driver and no toolkit libcuda stub found" >&2
      exit 2
    }
  fi

  if [[ -n "$stub_dir" ]]; then
    export LD_LIBRARY_PATH="$stub_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi

  if [[ -n "$selftest" ]]; then
    test -x "$selftest" || { echo "verify-kernels-dso.sh: missing executable selftest: $selftest" >&2; exit 1; }
    "$selftest" "$kernels" "$native"
  fi

  if [[ -n "$cuteafd" ]]; then
    test -x "$cuteafd" || { echo "verify-kernels-dso.sh: missing executable daemon: $cuteafd" >&2; exit 1; }
    test -s "$manifest" || { echo "verify-kernels-dso.sh: missing or empty manifest: $manifest" >&2; exit 1; }
    parent_dir="$(dirname "$native")"
    sibling="$parent_dir/libcuteafd_kernels.so"
    if [[ ! -f "$sibling" && ( "$(basename "$parent_dir")" == x86-64-v2 || "$(basename "$parent_dir")" == x86-64-v4 ) ]]; then
      sibling="$(dirname "$parent_dir")/libcuteafd_kernels.so"
    fi
    if [[ -f "$sibling" && "$(realpath "$sibling")" == "$(realpath "$kernels")" ]]; then
      env -u CUTEAFD_KERNELS_LIB "$cuteafd" programs-check --native-lib "$native" --manifest "$manifest"
    else
      CUTEAFD_KERNELS_LIB="$kernels" "$cuteafd" programs-check --native-lib "$native" --manifest "$manifest"
    fi
  fi
fi

echo "verify-kernels-dso: PASS ($kernels)"
