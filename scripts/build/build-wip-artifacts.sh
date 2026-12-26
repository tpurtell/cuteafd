#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: build-wip-artifacts.sh SOURCE_DIR ROLE CUDA_ARCH BUILD_DIR OUTPUT_DIR [all|rust|native|export]" >&2
  exit 2
}

[[ $# -eq 5 || $# -eq 6 ]] || usage
phase="${6:-all}"
# Name the failing line and command: a container exec only reports an exit code.
trap 'status=$?; echo "build-wip-artifacts.sh: line $LINENO: \"$BASH_COMMAND\" exited $status (role ${2:-?}, phase $phase)" >&2' ERR
# export: only the native/AOT outputs and their native-store entry, no Cargo and
# no daemon (an export host such as maxq; the slot's own native phase then
# restores the entry with CUTEAFD_WIP_NATIVE_REQUIRE_HIT=1).
case "$phase" in all|rust|native|export) ;; *) usage ;; esac
source_dir="$(realpath "$1")"
role="$2"
cuda_arch="$3"
build_dir="$(realpath -m "$4")"
output_dir="$(realpath -m "$5")"
# Check source and destinations before creating files or invoking Cargo. This
# also rejects NTFS exposed under a container alias such as /scratch.
python3 "$(dirname "$0")/assert-build-filesystem.py" "$source_dir" "$build_dir" "$output_dir" "${CARGO_HOME:-$HOME/.cargo}" "${TMPDIR:-/tmp}"

case "$role" in
  coordinator)
    coordinator_aot=ON
    xgrammar=ON
    ;;
  expert)
    coordinator_aot=OFF
    xgrammar=OFF
    ;;
  *)
    echo "ROLE must be coordinator or expert" >&2
    exit 2
    ;;
esac
spark_tp_roles="${CUTEAFD_WIP_SPARK_TP_ROLES:-}"
if [[ -n "$spark_tp_roles" ]]; then
  IFS=';' read -ra spark_tp_role_list <<<"$spark_tp_roles"
  for spark_tp_role in "${spark_tp_role_list[@]}"; do
    case "$spark_tp_role" in
      tp2|tp3|tp5|tp6|tp7|tp8) ;;
      *) echo "CUTEAFD_WIP_SPARK_TP_ROLES accepts only tp2, tp3, tp5, tp6, tp7 and tp8, got: $spark_tp_role" >&2; exit 2 ;;
    esac
  done
  [[ "$role" == expert ]] ||
    { echo "CUTEAFD_WIP_SPARK_TP_ROLES is only valid for the expert role" >&2; exit 2; }
fi

# Extra routed-expert kernel families (FAMILY:ROLE list, e.g. dsv4f:spark),
# validated by native/cmake/shared/expert_families.cmake.
# Both builds take the same list; CMake keeps the entries for its architecture.
expert_families="${CUTEAFD_WIP_EXPERT_FAMILIES:-}"
[[ "$role" != expert || ";$expert_families;" != *";glmfdense:"* ]] || { echo "CUTEAFD_WIP_EXPERT_FAMILIES: glmfdense is coordinator-only; remove it from the Spark expert scope" >&2; exit 2; }
# DeepSeek V4.1 exports follow the build's scope (wip_aot_scopes.py derives ON
# for a V4.1 card): its native and NVFP4 experts on both roles, and on the
# coordinator its RTX expert, FP8, attention, mHC and narrow-projection exports.
# The native expert build is also the base of the DeepSeek V4 native families and
# of explicit Spark TP roles, so those keep it without the rest of V4.1.
v41_aot="${CUTEAFD_WIP_V41_AOT:-OFF}"
case "$v41_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_V41_AOT must be ON or OFF, got: $v41_aot" >&2; exit 2 ;; esac
v41_expert_aot=OFF
if [[ "$v41_aot" == ON || -n "${spark_tp_roles:-}" || ";$expert_families;" =~ \;dsv4[fp]:(spark|spark_tp[2-8]|rtx_backbone|rtx_tp2)\; ]]; then
  v41_expert_aot=ON
fi
v41_coordinator_aot=OFF
[[ "$role" != coordinator || "$v41_aot" != ON ]] || v41_coordinator_aot=ON
# Shared BF16 vision attention for the bundled towers that run it (Qwen4, GLM
# Flash, Muse, ML4; derived per card unless VISION=off). V4.1 and MiMo towers need none.
vision_attention_aot="${CUTEAFD_WIP_VISION_ATTENTION_AOT:-OFF}"
case "$vision_attention_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_VISION_ATTENTION_AOT must be ON or OFF, got: $vision_attention_aot" >&2; exit 2 ;; esac
# Optional Spark siblings retain unquantized BF16 expert inputs. Empty keeps
# the existing artifact set; requesting one also requires its main FP8 family.
bf16_families="${CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES:-}"
IFS=';' read -ra bf16_family_list <<<"$bf16_families"
for bf16_family in "${bf16_family_list[@]}"; do
  case "$bf16_family" in
    mimo|mimop|mimof|glm|glmf|qwen4|step5) ;;
    *) echo "CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES: unknown family $bf16_family" >&2; exit 2 ;;
  esac
  [[ ";$expert_families;" == *";$bf16_family:fp8;"* ]] ||
    { echo "CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES=$bf16_family needs $bf16_family:fp8 in CUTEAFD_WIP_EXPERT_FAMILIES" >&2; exit 2; }
done
# Official-only WIP builds may skip the EXL3 quantization AOT entirely. The
# default stays ON so every existing slot and script is byte-compatible; the
# native expert path does not require the EXL3 package.
hy4f_live_core="${CUTEAFD_WIP_HY4F_LIVE_CORE:-OFF}"
case "$hy4f_live_core" in ON|OFF) ;; *) echo "CUTEAFD_WIP_HY4F_LIVE_CORE must be ON or OFF" >&2; exit 2 ;; esac
# Families with FITQ INT8 decode programs in this build (default: every supported FITQ 2.0 family); empty for none.
fitq_a8_decode="${CUTEAFD_WIP_FITQ_A8_DECODE-qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33}"
fitq_a8_decode="${fitq_a8_decode//,/;}"
# FITQ codes besides fq6 and plain8 with dense core programs in this build; empty for none.
fitq_dense_codes="${CUTEAFD_WIP_FITQ_DENSE_CODES:-}"
exl3_aot="${CUTEAFD_WIP_EXL3_AOT:-ON}"
nvfp4_aot="${CUTEAFD_WIP_NVFP4_AOT:-ON}"
audio_aot="${CUTEAFD_WIP_AUDIO_AOT:-OFF}"
case "$audio_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_AUDIO_AOT must be ON or OFF, got: $audio_aot" >&2; exit 2 ;; esac
case "$exl3_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_EXL3_AOT must be ON or OFF, got: $exl3_aot" >&2; exit 2 ;; esac
case "$nvfp4_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_NVFP4_AOT must be ON or OFF, got: $nvfp4_aot" >&2; exit 2 ;; esac
# The NVFP4 (W4A4) expert exports are V4.1's own family.
v41_nvfp4_aot=OFF
[[ "$nvfp4_aot" != ON || "${v41_aot:-OFF}" != ON ]] || v41_nvfp4_aot=ON
# EXLR8 programs (wip_aot_scopes.py derives ON from EXLR8_MANIFEST): the coordinator
# adds the fork's coordinator set to its program table, the Spark builds the routed
# serving set alone. Always passed explicitly: a reused build tree's CMake cache
# would otherwise keep an earlier build's ON.
exlr8_aot="${CUTEAFD_WIP_EXLR8_AOT:-OFF}"
case "$exlr8_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_EXLR8_AOT must be ON or OFF, got: $exlr8_aot" >&2; exit 2 ;; esac
# Coordinator namespaces that export zero-waste *_live decode programs (#300):
# comma- or semicolon-separated, default the qualified glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33
# (the CMake default), empty disables. Always passed explicitly so a reused build
# tree's CMake cache never keeps an earlier list.
live_row_families="${CUTEAFD_WIP_LIVE_ROW_FAMILIES-glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33}"
[[ "$live_row_families" =~ ^([a-z][a-z0-9_]*([,;][a-z][a-z0-9_]*)*)?$ ]] ||
  { echo "CUTEAFD_WIP_LIVE_ROW_FAMILIES must be a comma-separated list of live-row namespaces, got: $live_row_families" >&2; exit 2; }
live_row_families="${live_row_families//,/;}"
lfm3_aot="${CUTEAFD_WIP_LFM3_AOT:-OFF}"
case "$lfm3_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_LFM3_AOT must be ON or OFF, got: $lfm3_aot" >&2; exit 2 ;; esac
ling33_aot="${CUTEAFD_WIP_LING33_AOT:-OFF}"
case "$ling33_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_LING33_AOT must be ON or OFF" >&2; exit 2 ;; esac
ling3_aot="${CUTEAFD_WIP_LING3_AOT:-OFF}"
case "$ling3_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_LING3_AOT must be ON or OFF, got: $ling3_aot" >&2; exit 2 ;; esac
ling3_spark_worlds="${CUTEAFD_WIP_LING3_SPARK_WORLDS:-}"
[[ -z "$ling3_spark_worlds" || "$ling3_spark_worlds" =~ ^[1-8](,[1-8])*$ ]] ||
  { echo "invalid CUTEAFD_WIP_LING3_SPARK_WORLDS: $ling3_spark_worlds" >&2; exit 2; }
[[ "$role" == expert ]] || ling3_spark_worlds=""
# The Ling class banks this role packages: its Spark worlds, or the coordinator's RTX onboarding + NextN experts.
ling3_banks=()
if [[ -n "$ling3_spark_worlds" ]]; then ling3_banks=(--worlds "$ling3_spark_worlds")
elif [[ "$role" == coordinator && "$ling3_aot" == ON ]]; then ling3_banks=(--rtx); fi
# Ergo programs (wip_aot_scopes.py derives ON for Ergo configs): coordinator
# exports attention/MXFP4/EXL3/TP/dense-core programs; Spark exports MXFP4/EXL3.
ergo_aot="${CUTEAFD_WIP_ERGO_AOT:-OFF}"
case "${CUTEAFD_WIP_ERGO_BMS:-OFF}" in
  OFF) ;;
  ON)
    [[ "$role" == coordinator && "$cuda_arch" == 120 && "$ergo_aot" == ON ]] ||
      { echo "CUTEAFD_WIP_ERGO_BMS requires the SM120 Ergo coordinator" >&2; exit 2; }
    ;;
  *) echo "CUTEAFD_WIP_ERGO_BMS must be ON or OFF" >&2; exit 2 ;;
esac
case "$ergo_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_ERGO_AOT must be ON or OFF, got: $ergo_aot" >&2; exit 2 ;; esac
qwen4_moe_aot="${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}"
case "$qwen4_moe_aot" in ON|OFF) ;; *) echo "CUTEAFD_WIP_QWEN4_MOE_AOT must be ON or OFF, got: $qwen4_moe_aot" >&2; exit 2 ;; esac
qwen4_moe_spark_role_receipt="${CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT:-}"
if [[ -n "$qwen4_moe_spark_role_receipt" ]]; then
  [[ "$role" == coordinator ]] ||
    { echo "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT is only valid for the coordinator role" >&2; exit 2; }
  [[ "$qwen4_moe_aot" == ON ]] ||
    { echo "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT requires CUTEAFD_WIP_QWEN4_MOE_AOT=ON" >&2; exit 2; }
  [[ "${phase:-all}" == rust || "${phase:-all}" == export || -f "$qwen4_moe_spark_role_receipt" ]] ||
    { echo "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT does not exist: $qwen4_moe_spark_role_receipt" >&2; exit 2; }
fi
[[ "$cuda_arch" =~ ^[0-9]+$ ]] || {
  echo "CUDA_ARCH must be numeric" >&2
  exit 2
}
[[ -f "$source_dir/rust/Cargo.toml" && -f "$source_dir/native/CMakeLists.txt" ]] || {
  echo "SOURCE_DIR is not a CUTEAFD source tree: $source_dir" >&2
  exit 2
}

python3 "$source_dir/scripts/build/verify-sparkinfer-source.py" \
  --source "$source_dir/third_party/sparkinfer" \
  --lock "$source_dir/third_party/sparkinfer.lock.json"
# GLM's include_bytes! inputs are compiled into the daemon in both roles.
transformers_source_digest="$(python3 "$source_dir/scripts/build/verify-transformers-source.py" \
  --source "$source_dir/third_party/transformers" \
  --lock "$source_dir/third_party/transformers.lock.json" --print-source-digest)"
if [[ "$xgrammar" == ON ]]; then
  python3 "$source_dir/scripts/build/verify-xgrammar-source.py" \
    --source "$source_dir/third_party/xgrammar" \
    --lock "$source_dir/third_party/xgrammar.lock.json"
fi

mkdir -p "$build_dir" "$output_dir"
if [[ "${CUTEAFD_BUILD_CACHES:-on}" == off ]]; then
  cold_cache="$(mktemp -d "$build_dir/cold-cache.XXXXXXXX")"
  export CARGO_HOME="$cold_cache/cargo"
  export CUTEAFD_KACHE= CUTEAFD_SCCACHE_CUDA=0
  export TORCH_EXTENSIONS_DIR="$cold_cache/torch-extensions" XDG_CACHE_HOME="$cold_cache/xdg"
  export B12X_ROCE_CACHE_DIR="$cold_cache/roce" TRITON_CACHE_DIR="$cold_cache/triton"
  export TORCHINDUCTOR_CACHE_DIR="$cold_cache/torchinductor"
fi
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$build_dir/cache/torchinductor}"
mkdir -p "${CARGO_HOME:-$HOME/.cargo}" "$TORCHINDUCTOR_CACHE_DIR"
source "$(dirname "${BASH_SOURCE[0]}")/build-caches.sh"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$build_dir/cache/torch-extensions}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$build_dir/cache/xdg}"
export B12X_ROCE_CACHE_DIR="${B12X_ROCE_CACHE_DIR:-$build_dir/cache/roce}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$build_dir/cache/triton}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$B12X_ROCE_CACHE_DIR" "$TRITON_CACHE_DIR"
export PYO3_PYTHON=python3
export PYTHONPATH="$source_dir/third_party/sparkinfer:$source_dir/python/reference/cuteafd_reference:$source_dir/python/reference${PYTHONPATH:+:$PYTHONPATH}"
source "$(dirname "${BASH_SOURCE[0]}")/compiler-cache.sh"
cuteafd_compiler_cache_setup "$build_dir"
# kache restores hardlinks; plain and cached Cargo must not share outputs.
export CARGO_TARGET_DIR="$build_dir/cargo-target$( [[ "${CUTEAFD_KACHE_MODE:-disabled}" != enabled ]] || printf -- '-kache' )"
# Host CPU targets (scripts/build/host-isa.sh): a WIP slot builds only the ISA
# its host runs (GB10 on a Spark, x86-64-v4 on an AVX-512 coordinator);
# CUTEAFD_WIP_HOST_ISA overrides (e.g. "x86-64-v2 x86-64-v4" for both). Each ISA
# builds into $CARGO_TARGET_DIR-<isa>.
source "$(dirname "${BASH_SOURCE[0]}")/host-isa.sh"
cuteafd_build_parallelism
host_isa_text="$(cuteafd_host_isa_list wip "${CUTEAFD_WIP_HOST_ISA:-}")"
mapfile -t host_isas <<<"$host_isa_text"
host_isa_cmake="${host_isa_text//$'\n'/;}"
export CUTEAFD_WIP_HOST_ISA_RESOLVED="${host_isas[*]}"
[[ "$phase" == native || "$phase" == export ]] || cuteafd_build_cache_cargo_offline "$source_dir/rust/Cargo.toml"
if [[ "$phase" == native || "$phase" == export ]] && ! cuteafd_compiler_cache_check_cmake_compilers "$build_dir/native"; then
  # Copied configure metadata can name a different compiler shim. Objects and
  # AOT outputs remain reusable; only the stale configure identity is discarded.
  rm -f "$build_dir/native/CMakeCache.txt"
  rm -rf "$build_dir/native/CMakeFiles"
fi
cuteafd_compiler_cache_check_cmake_compilers "$build_dir/native"
compiler_cache_cmake_args=()
mapfile -t compiler_cache_cmake_args < <(cuteafd_compiler_cache_cmake_args "$build_dir/native")

# The WIP sync chain (rsync -a + docker cp) can leave source mtimes older
# than the previous build's fingerprints; cargo/ninja then silently reuse
# stale objects and the slot ships binaries that do not match the frozen
# source. Fingerprint each build tree's content and, only where it changed,
# refresh mtimes so the dependency trackers see the new content. Python
# tools drive the AOT exports, so a python change also refreshes native/.
wip_tree_fingerprint() {
  find "$@" -type f \( -name '*.rs' -o -name '*.toml' -o -name '*.lock' -o -name '*.cu' -o -name '*.cc' -o -name '*.h' -o -name '*.cmake' -o -name 'CMakeLists.txt' -o -name '*.py' \) \
    -print0 | sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}'
}
# Coordinator Cargo features (wip.sh validates jemalloc and dev-* names).
cargo_features="${CUTEAFD_WIP_CARGO_FEATURES:-}"
cargo_feature_args=()
[[ -z "$cargo_features" ]] || cargo_feature_args=(--features "$cargo_features")
wip_rust_fingerprint="$(printf '%s %s features=%s\n' "$(wip_tree_fingerprint "$source_dir/rust")" "$transformers_source_digest" "$cargo_features" | sha256sum | awk '{print $1}')"
wip_native_cpp_fingerprint="$(wip_tree_fingerprint "$source_dir/native")"
wip_native_aot_fingerprint="$(wip_tree_fingerprint "$source_dir/python/tools/aot" "$source_dir/python/tools/lib")"
# verify-sparkinfer-source.py already binds third_party/sparkinfer to its lockfile,
# and every SparkInfer CMake export target depends on CUTEAFD_SPARKINFER_LOCK_FILE.
wip_sparkinfer_fingerprint="$(sha256sum "$source_dir/third_party/sparkinfer.lock.json" | awk '{print $1}')"
wip_fingerprint_marker="$build_dir/.source-content-fingerprint"
wip_previous_fingerprint="$(cat "$wip_fingerprint_marker" 2>/dev/null || true)"
wip_previous_rust="$(cut -d' ' -f1 <<<"$wip_previous_fingerprint")"
wip_previous_native_cpp="$(cut -d' ' -f2 <<<"$wip_previous_fingerprint")"
wip_previous_native_aot="$(cut -d' ' -f3 <<<"$wip_previous_fingerprint")"
wip_previous_sparkinfer="$(cut -d' ' -f4 <<<"$wip_previous_fingerprint")"
if [[ -z "$wip_previous_fingerprint" || "$wip_previous_rust" != "$wip_rust_fingerprint" ]]; then
  find "$source_dir/rust" "$source_dir/third_party/transformers/src" -type f -exec touch {} +
fi
if [[ -z "$wip_previous_fingerprint" || "$wip_previous_native_cpp" != "$wip_native_cpp_fingerprint" ]]; then
  find "$source_dir/native" -type f -exec touch {} +
fi
if [[ -z "$wip_previous_fingerprint" || "$wip_previous_native_aot" != "$wip_native_aot_fingerprint" ]]; then
  find "$source_dir/python/tools/aot" "$source_dir/python/tools/lib" -type f -exec touch {} +
fi
if [[ -z "$wip_previous_fingerprint" || "$wip_previous_sparkinfer" != "$wip_sparkinfer_fingerprint" ]]; then
  touch "$source_dir/third_party/sparkinfer.lock.json"
fi
wip_current_fingerprint="$wip_rust_fingerprint $wip_native_cpp_fingerprint $wip_native_aot_fingerprint $wip_sparkinfer_fingerprint"

renice -n 19 -p "$$" >/dev/null 2>&1 || true
if [[ -z "${CARGO_BUILD_JOBS:-}" ]]; then
  unset CARGO_BUILD_JOBS
fi
[[ -n "${RUST_TEST_THREADS:-}" ]] || unset RUST_TEST_THREADS
[[ -n "${CMAKE_BUILD_PARALLEL_LEVEL:-}" ]] || unset CMAKE_BUILD_PARALLEL_LEVEL
rust_phase_marker="$CARGO_TARGET_DIR-${host_isas[0]}/.wip-rust-phase-fingerprint"
wip_phase_log="$output_dir/BUILD_PHASES.tsv"
wip_phase_mark() {
  # PHASE SECONDS [DETAIL]: one row per completed phase, read by finalize-wip-slot.sh.
  printf '%s\t%s\t%s\t%s\n' "$role" "$1" "$2" "${3:-}" >>"$wip_phase_log"
  printf 'WIP phase %s %s: %ss%s\n' "$role" "$1" "$2" "${3:+ ($3)}"
}
# A fresh build starts the table; the native phase and a retried Rust phase append.
[[ "$phase" == native || "$phase" == export || "${CUTEAFD_WIP_PHASE_APPEND:-0}" == 1 ]] || : >"$wip_phase_log"

# Native outputs (library, AOT exports, packages, manifests) are a pure function
# of their inputs: native/, python/, the build helpers, the pinned submodule
# trees, every scope switch, role, architecture and the dev toolchain. A hit
# restores the previous outputs and skips CMake and every GPU export; Cargo
# still builds the daemon. The store is shared by instances on this host.
# wip.sh imports and publishes entries between this per-instance store
# (/wip/cache/native-store, on the host's NVMe build root) and the host-wide
# <cache root>/native-store/<arch>, by hardlink, so instances share them.
native_store_root="${CUTEAFD_WIP_NATIVE_STORE:-$(dirname "$build_dir")/../cache/native-store}"
native_store_root="$(realpath -m "$native_store_root")"
native_items=(libcuteafd_native.so libcuteafd_kernels.so lib-variants PROGRAMS.json V41_EXPERT_AOT.json V41_EXPERT_TP_AOT.json V41_FP8_AOT.json V41_EXPERT_WORKSPACES exl3 fp8)
[[ "$qwen4_moe_aot" != ON ]] || native_items+=(qwen4moe)
((${#ling3_banks[@]} == 0)) || native_items+=(ling3)
source "$source_dir/scripts/build/wip-native-store.sh"
_wip_sorted_tokens() {
  local raw="${1//,/;}"
  [[ -n "$raw" ]] || return 0
  tr ';' '\n' <<<"$raw" | sed '/^$/d' | LC_ALL=C sort -u | paste -sd';' -
}
_wip_ordered_tokens() {
  local raw="${1//,/;}"
  [[ -n "$raw" ]] || return 0
  tr ';' '\n' <<<"$raw" | sed '/^$/d' | awk '!seen[$0]++' | paste -sd';' -
}
wip_native_key() {
  local family_var active_families=() active_live_rows=()
  local context_split_effective=OFF mimo_geoms="" glmf_wide="" max_ctx="" live_rows_effective=""
  if [[ "$role" == coordinator ]]; then
    for family_var in \
      DSV4 ERNIE55F GLM GLM54 GLMF HY4 HY4F INKLING2 INKLING2_MINI KIMIK3 LFM3 LING3 LING33 MIMO MINIMAX ML4 MUSE MUSE_GLIMMER NEMOCHONK QWEN4 QWEN_DENSE STEP5; do
      local var_name="CUTEAFD_WIP_${family_var}_AOT"
      [[ "${!var_name:-OFF}" != ON ]] || active_families+=("$family_var")
    done
    if [[ "${CUTEAFD_WIP_GLM_AOT:-OFF}" == ON || "${CUTEAFD_WIP_GLM54_AOT:-OFF}" == ON || "${CUTEAFD_WIP_GLMF_AOT:-OFF}" == ON || "${CUTEAFD_WIP_DSV4_AOT:-OFF}" == ON || "${CUTEAFD_WIP_ML4_AOT:-OFF}" == ON ]]; then
      context_split_effective="${CUTEAFD_WIP_CONTEXT_SPLIT_AOT:-ON}"
    fi
    [[ "${CUTEAFD_WIP_MIMO_AOT:-OFF}" != ON ]] || mimo_geoms="$(_wip_ordered_tokens "${CUTEAFD_WIP_MIMO_GEOMETRIES:-mimo}")"
    [[ "${CUTEAFD_WIP_GLMF_AOT:-OFF}" != ON ]] || glmf_wide="${CUTEAFD_WIP_GLMF_WIDE_DECODE_ROWS:-128}"
    if ((${#active_families[@]} > 0)) || [[ "$v41_coordinator_aot" == ON || "$ergo_aot" == ON || "$qwen4_moe_aot" == ON || "$exlr8_aot" == ON ]]; then
      max_ctx="${CUTEAFD_WIP_DSV4_MAX_CONTEXT:-1048576}"
    fi
    if [[ "$context_split_effective" != only ]]; then
      local live_lower="${live_row_families,,}"
      if [[ "$live_lower" == all ]]; then
        live_rows_effective="all"
      elif [[ -n "$live_lower" && "$live_lower" != off && "$live_lower" != none && "$live_lower" != false && "$live_lower" != 0 ]]; then
        local ns active_ns
        local -a live_candidates
        IFS=';' read -ra live_candidates <<<"$(_wip_ordered_tokens "$live_row_families")"
        for ns in "${live_candidates[@]}"; do
          active_ns=0
          case "$ns" in
            dsv4) [[ "${CUTEAFD_WIP_DSV4_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            glm) [[ "${CUTEAFD_WIP_GLM_AOT:-OFF}" == ON || "$exlr8_aot" == ON ]] && active_ns=1 ;;
            glm54) [[ "${CUTEAFD_WIP_GLM54_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            ling33) [[ "${CUTEAFD_WIP_LING33_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            glmf) [[ "${CUTEAFD_WIP_GLMF_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            mimo) [[ "${CUTEAFD_WIP_MIMO_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            qwen4) [[ "${CUTEAFD_WIP_QWEN4_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            qwen35) [[ "${CUTEAFD_WIP_QWEN_DENSE_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            qwen4moe) [[ "$qwen4_moe_aot" == ON ]] && active_ns=1 ;;
            step5) [[ "${CUTEAFD_WIP_STEP5_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            kimik3) [[ "${CUTEAFD_WIP_KIMIK3_AOT:-OFF}" == ON || -n "${CUTEAFD_PMUL_AOT_DIR:-}" ]] && active_ns=1 ;;
            muse) [[ "${CUTEAFD_WIP_MUSE_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            glimmer) [[ "${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            ml4) [[ "${CUTEAFD_WIP_ML4_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            minimax) [[ "${CUTEAFD_WIP_MINIMAX_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            inkling2) [[ "${CUTEAFD_WIP_INKLING2_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            inkling2_mini) [[ "${CUTEAFD_WIP_INKLING2_MINI_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            hy4f) [[ "${CUTEAFD_WIP_HY4F_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            hy4) [[ "${CUTEAFD_WIP_HY4_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            ernie55f) [[ "${CUTEAFD_WIP_ERNIE55F_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            lfm3) [[ "${CUTEAFD_WIP_LFM3_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            ling3) [[ "${CUTEAFD_WIP_LING3_AOT:-OFF}" == ON ]] && active_ns=1 ;;
            ergo) [[ "$ergo_aot" == ON ]] && active_ns=1 ;;
            *) active_ns=1 ;;
          esac
          ((active_ns == 0)) || active_live_rows+=("$ns")
        done
        if ((${#active_live_rows[@]} > 0)); then
          live_rows_effective="$(IFS=';'; echo "${active_live_rows[*]}")"
        fi
      fi
    fi
  fi
  local default_fitq_a8_decode="qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33"
  local effective_fitq_a8_decode="${fitq_a8_decode-$default_fitq_a8_decode}"
  effective_fitq_a8_decode="${effective_fitq_a8_decode//,/;}"
  {
    printf 'schema 3\nrole %s\narch %s %s\n' "$role" "$cuda_arch" "$(uname -m)"
    # The dev image (wip.sh passes its ID) fixes CUDA, CuTe-DSL, Triton and torch.
    printf 'image %s\n' "${CUTEAFD_WIP_DEV_IMAGE_ID:?the native cache needs the dev image ID}"
    # Canonical resolved bundle membership + effective features (never raw CUTEAFD_WIP_* dumps).
    printf 'features coordinator_aot=%s xgrammar=%s audio=%s exl3=%s nvfp4=%s v41_expert=%s v41_coord=%s v41_nvfp4=%s vision=%s exlr8=%s ergo=%s qwen4_moe=%s lineinfo=%s\n' \
      "$coordinator_aot" "$xgrammar" "$audio_aot" "$exl3_aot" "$nvfp4_aot" \
      "$v41_expert_aot" "$v41_coordinator_aot" "$v41_nvfp4_aot" "$vision_attention_aot" \
      "$exlr8_aot" "$ergo_aot" "$qwen4_moe_aot" "${CUTEAFD_WIP_EXPORT_LINEINFO:-OFF}"
    [[ "${CUTEAFD_WIP_NANO_REPLY:-OFF}" != ON ]] || printf 'nano-reply ON\n'
    printf 'host-isas %s\n' "${host_isas[*]}"
    [[ "${CUTEAFD_WIP_ERGO_BMS:-OFF}" != ON ]] || printf 'ergo-bms ON\n'
    [[ "${hy4f_live_core:-OFF}" != ON || "$role" != coordinator ]] || printf 'hy4f-live-core ON\n'
    [[ "$(_wip_sorted_tokens "$effective_fitq_a8_decode")" == "$(_wip_sorted_tokens "$default_fitq_a8_decode")" ]] || printf 'fitq-a8-decode %s\n' "$(_wip_sorted_tokens "$effective_fitq_a8_decode")"
    [[ -z "${fitq_dense_codes:-}" || "$role" != coordinator ]] || printf 'fitq-dense-codes %s\n' "$(_wip_sorted_tokens "$fitq_dense_codes")"
    printf 'expert-families %s\n' "$(_wip_sorted_tokens "$expert_families")"
    if [[ "$exlr8_aot" == ON ]]; then
      printf 'exlr8-families %s\n' "$(_wip_sorted_tokens "${CUTEAFD_WIP_EXLR8_FAMILIES:-}")"
    fi
    if [[ "$role" == expert ]]; then
      printf 'bf16-families %s\nspark-tp-roles %s\ngeneric-spark-counts %s\nling3-spark-worlds %s\n' \
        "$(_wip_sorted_tokens "$bf16_families")" \
        "$(_wip_sorted_tokens "$spark_tp_roles")" \
        "$(_wip_sorted_tokens "${CUTEAFD_WIP_GENERIC_SPARK_COUNTS:-}")" \
        "${ling3_spark_worlds:-}"
    else
      printf 'coordinator-families %s\ncontext-split %s\nmimo-geometries %s\nglmf-wide %s\ndsv4-max-context %s\nlive-rows %s\n' \
        "${active_families[*]}" "$context_split_effective" "$mimo_geoms" "$glmf_wide" "$max_ctx" "$live_rows_effective"
    fi
    # Codegen-affecting env overrides (never host/memory/slot/pairing knobs).
    env | { grep -E '^(CUTEAFD_EXL3_ROUTE_BLOCKS|CUTEAFD_EXPORT_NARROW_AOT|CUTEAFD_EXPORT_HC_LAGGED|B12X_DSA_TOPK_DETERMINISTIC|CUTE_DSL_|CUTLASS_|NVCC_|PTXAS_|TRITON_)' || true; } |
      { grep -vE '^(TRITON_CACHE_DIR|CUTE_DSL_CACHE_DIR)=' || true; } |
      LC_ALL=C sort
    if [[ -n "${CUTEAFD_PMUL_AOT_DIR:-}" ]]; then
      sha256sum <"$CUTEAFD_PMUL_AOT_DIR/manifest.json"
      (cd "$source_dir" && sha256sum scripts/build/kernel-records.py scripts/qualify/deepseek_v41/inspect-cute-object.py)
    fi
    if [[ -n "${ling3_banks[*]:-}" ]]; then
      # Class captures use the comparison worker and kernel recorder, which
      # the normal native key excludes from unrelated family builds.
      (cd "$source_dir" && sha256sum scripts/build/{compare-sm-exports,kernel-records}.py scripts/qualify/deepseek_v41/inspect-cute-object.py)
    fi
    wip_native_required_items | LC_ALL=C sort
    # Only submodule locks consumed by the native phase (never Rust-only transformers
    # or host-only tools; xgrammar only when enabled).
    cat "$source_dir/third_party/sparkinfer.lock.json"
    if [[ "$xgrammar" == ON ]]; then
      cat "$source_dir/third_party/xgrammar.lock.json"
    fi
    python3 "$source_dir/scripts/build/native-key-files.py" "$source_dir"
  } | sha256sum | awk '{print $1}'
}
if [[ "$phase" == export ]]; then
  :
elif [[ "$phase" != native ]]; then
  rust_started=$SECONDS
  for host_isa in "${host_isas[@]}"; do
    cuteafd_host_isa_cargo_build "$CARGO_TARGET_DIR" "$host_isa" "$source_dir/rust/Cargo.toml" --quiet "${cargo_feature_args[@]}"
  done
  printf '%s %s' "$wip_rust_fingerprint" "${host_isas[*]}" >"$rust_phase_marker"
  wip_phase_mark rust $((SECONDS - rust_started)) "kache ${CUTEAFD_KACHE_MODE:-disabled}$([[ -f "${CUTEAFD_KACHE_WARNING_DIR:-/nonexistent}/first-failure" ]] && echo ' fallback')${cargo_features:+ features $cargo_features}"
else
  [[ "$(cat "$rust_phase_marker" 2>/dev/null || true)" == "$wip_rust_fingerprint ${host_isas[*]}" && -x "$(cuteafd_host_isa_daemon "$CARGO_TARGET_DIR" "${host_isas[0]}")" ]] ||
    { echo 'native phase needs a successful rust phase for this source and cache mode' >&2; exit 2; }
fi

native_key=""
native_entry=""
native_hit=0
# The host probe reads this same inventory before skipping its export turn.
wip_native_required_items >"$output_dir/.native-cache-required"
if [[ "${CUTEAFD_WIP_NATIVE_CACHE:-on}" == on && "${CUTEAFD_BUILD_CACHES:-on}" != off && -n "${CUTEAFD_WIP_DEV_IMAGE_ID:-}" ]]; then
  native_key_started=$SECONDS
  native_key="$(wip_native_key)"
  native_entry="$native_store_root/$role-$cuda_arch/$native_key"
  if wip_native_store_valid "$native_entry" "$output_dir/.native-cache-required"; then
    native_hit=1
  fi
  [[ "$phase" == native || "$phase" == export ]] ||
    wip_phase_mark native-key $((SECONDS - native_key_started)) "$native_key $([[ $native_hit == 1 ]] && echo hit || echo miss)"
fi
# wip.sh reads this after the rust phase: a hit needs no GPU turn for the native phase.
# The key is written even on a miss, so wip.sh can import a host-wide entry.
rm -f "$output_dir/.native-cache-hit" "$output_dir/.native-cache-key"
[[ -z "$native_key" ]] || printf '%s %s\n' "$role-$cuda_arch" "$native_key" >"$output_dir/.native-cache-key"
((native_hit == 0)) || printf '%s\n' "$native_key" >"$output_dir/.native-cache-hit"
if [[ "$phase" == native && "${CUTEAFD_WIP_NATIVE_REQUIRE_HIT:-0}" == 1 ]] && ((native_hit == 0)); then
  echo 'native cache entry disappeared; the native phase needs its GPU turn' >&2
  exit 3
fi
[[ "$phase" != rust ]] || exit 0

native_started=$SECONDS
# The output holds exactly this build's native files: no package from an earlier
# build's scopes survives into the slot.
for item in "${native_items[@]}"; do rm -rf "${output_dir:?}/$item"; done
rm -rf "${output_dir:?}/qwen4moe" "${output_dir:?}/ling3"
if ((native_hit)); then
  echo "WIP native outputs: reusing $native_entry (no CMake, no export)"
  # Only native files are restored: the daemon and its provenance come from Cargo.
  cp -a "$native_entry/output/." "$output_dir/"
  touch "$native_entry/COMPLETE"
  # The build tree is untouched: keep its native fingerprints, record the new Rust one.
  printf '%s %s %s %s' "$wip_rust_fingerprint" "$wip_previous_native_cpp" "$wip_previous_native_aot" "$wip_previous_sparkinfer" >"$wip_fingerprint_marker"
else
# Clear the native fingerprint fields before mutating $build_dir/native so an
# interrupted build cannot leave newer outputs behind while claiming the prior pin.
printf '%s   ' "$([[ "$phase" == export ]] && echo "$wip_previous_rust" || echo "$wip_rust_fingerprint")" >"$wip_fingerprint_marker"
# Hardware admission and lifetime are owned by wip.sh on the host.
cmake \
  "${compiler_cache_cmake_args[@]}" \
  -S "$source_dir/native" \
  -B "$build_dir/native" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUTEAFD_BUILD_KIND=development \
  -DCUTEAFD_ENABLE_CUDA=ON \
  -DCUTEAFD_ENABLE_VISION_ATTENTION_AOT="$vision_attention_aot" \
  -DCUTEAFD_ENABLE_AUDIO_AOT="$audio_aot" \
  -DCUTEAFD_ENABLE_V41_EXPERT_AOT="$v41_expert_aot" \
  -DCUTEAFD_SPARK_TP_ROLES="$spark_tp_roles" \
  -DCUTEAFD_EXPERT_FAMILIES="$expert_families" \
  -DCUTEAFD_GENERIC_SPARK_COUNTS="${CUTEAFD_WIP_GENERIC_SPARK_COUNTS:-}" \
  -DCUTEAFD_FP8_MOE_BF16_FAMILIES="$bf16_families" \
  -DCUTEAFD_ENABLE_V41_NVFP4_AOT="$v41_nvfp4_aot" \
  -DCUTEAFD_HY4F_LIVE_CORE="$hy4f_live_core" \
  -DCUTEAFD_FITQ_A8_DECODE="$fitq_a8_decode" \
  -DCUTEAFD_FITQ_DENSE_CODES="$fitq_dense_codes" \
  -DCUTEAFD_ENABLE_EXL3_PACKAGES="$exl3_aot" \
  -DCUTEAFD_ENABLE_V41_LOCAL_EXPERT_AOT="$v41_coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_TP2_EXPERT_AOT="$v41_coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_FP8_AOT="$v41_coordinator_aot" \
  -DCUTEAFD_DSV4_MAX_CONTEXT="${CUTEAFD_WIP_DSV4_MAX_CONTEXT:-1048576}" \
  -DCUTEAFD_ENABLE_DSV4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_DSV4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_GLM_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_GLM_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_GLM54_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_GLM54_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_LING33_AOT="$( [[ "$role" == coordinator ]] && echo "$ling33_aot" || echo OFF)" \
  -DCUTEAFD_CONTEXT_SPLIT_AOT="$( [[ "$role" == coordinator && ( "${CUTEAFD_WIP_GLM_AOT:-OFF}" == ON || "${CUTEAFD_WIP_GLM54_AOT:-OFF}" == ON || "${CUTEAFD_WIP_GLMF_AOT:-OFF}" == ON || "${CUTEAFD_WIP_DSV4_AOT:-OFF}" == ON || "${CUTEAFD_WIP_ML4_AOT:-OFF}" == ON ) ]] && echo "${CUTEAFD_WIP_CONTEXT_SPLIT_AOT:-ON}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MIMO_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_MIMO_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_MIMO_GEOMETRIES="$(g="${CUTEAFD_WIP_MIMO_GEOMETRIES:-mimo}"; echo "${g//,/;}")" \
  -DCUTEAFD_ENABLE_GLMF_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_GLMF_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_GLMF_WIDE_DECODE_ROWS="${CUTEAFD_WIP_GLMF_WIDE_DECODE_ROWS:-128}" \
  -DCUTEAFD_LIVE_ROW_FAMILIES="$live_row_families" \
  -DCUTEAFD_ENABLE_QWEN4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_QWEN4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_QWEN_DENSE_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_QWEN_DENSE_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_STEP5_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_STEP5_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_KIMIK3_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_KIMIK3_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MUSE_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_MUSE_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_ML4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_ML4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MINIMAX_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_MINIMAX_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_INKLING2_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_INKLING2_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_INKLING2_MINI_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_INKLING2_MINI_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_HY4F_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_HY4F_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_HY4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_HY4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_ERNIE55F_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_ERNIE55F_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_LFM3_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_LFM3_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_LING3_SPARK_AOT="$( [[ -n "$ling3_spark_worlds" ]] && echo ON || echo OFF)" \
  -DCUTEAFD_ENABLE_LING3_AOT="$( [[ "$role" == coordinator ]] && echo "$ling3_aot" || echo OFF)" \
  -DCUTEAFD_ENABLE_ERGO_AOT="$ergo_aot" \
  -DCUTEAFD_WIP_ERGO_BMS="${CUTEAFD_WIP_ERGO_BMS:-OFF}" \
  -DCUTEAFD_ENABLE_QWEN4_MOE_AOT="$qwen4_moe_aot" \
  -DCUTEAFD_ENABLE_NEMOCHONK_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_NEMOCHONK_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MUSE_GLIMMER_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_EXLR8_AOT="$exlr8_aot" \
  -DCUTEAFD_EXLR8_FAMILIES="${CUTEAFD_WIP_EXLR8_FAMILIES:-}" \
  -DCUTEAFD_ENABLE_V41_ATTENTION_AOT="$v41_coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_HC_LAGGED_AOT="$v41_coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_NARROW_AOT="$v41_coordinator_aot" \
  -DCUTEAFD_ENABLE_RDMA=ON \
  -DCUTEAFD_EXPORT_LINEINFO="${CUTEAFD_WIP_EXPORT_LINEINFO:-OFF}" \
  -DCUTEAFD_HOST_ISA="${host_isa_cmake:-}" \
  -DCUTEAFD_PMUL_AOT_DIR="${CUTEAFD_PMUL_AOT_DIR:-}" \
  -DCUTEAFD_SPARKINFER_SOURCE_DIR="$source_dir/third_party/sparkinfer" \
  -DCUTEAFD_SPARKINFER_LOCK_FILE="$source_dir/third_party/sparkinfer.lock.json" \
  -DCUTEAFD_ENABLE_NCCL=OFF \
  -DCUTEAFD_ENABLE_XGRAMMAR="$xgrammar" \
  -DCUTEAFD_XGRAMMAR_SOURCE_DIR="$source_dir/third_party/xgrammar" \
  -DCUTEAFD_XGRAMMAR_LOCK_FILE="$source_dir/third_party/xgrammar.lock.json" \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DCUTEAFD_CUDA_ARCHITECTURES="$cuda_arch"
# Exports run through the content-addressed export cache (scripts/build/export-cache.py):
# keyed by the compiler image and what each export read, shared by every build on
# this host. Without the mounted store or an image ID each export just runs.
if [[ "${CUTEAFD_BUILD_CACHES:-on}" != off && "${CUTEAFD_WIP_EXPORT_CACHE:-on}" == on && -n "${CUTEAFD_WIP_DEV_IMAGE_ID:-}" \
      && -n "${CUTEAFD_EXPORT_CACHE:-}" && "${CUTEAFD_EXPORT_CACHE}" != off ]]; then
  export CUTEAFD_EXPORT_IMAGE_ID="$CUTEAFD_WIP_DEV_IMAGE_ID"
  export CUTEAFD_EXPORT_CACHE_STATS="$build_dir/export-cache-stats.jsonl"
  rm -f "$CUTEAFD_EXPORT_CACHE_STATS"
else
  export CUTEAFD_EXPORT_CACHE=off
fi
# One process budget shared by CPU variant workers across all Ninja package jobs.
export CUDA_VISIBLE_DEVICES=""
export NVIDIA_VISIBLE_DEVICES=void
export CUTEAFD_EXPORT_SLOT_DIR="${CUTEAFD_EXPORT_SLOT_DIR:-$build_dir/cache/export-slots}"
mapfile -t native_build_args < <(cuteafd_native_build_args)
if ! wip_needs_kernels_lib; then
  rm -f "$build_dir/native/libcuteafd_kernels.so"
fi
cmake --build "$build_dir/native" -- "${native_build_args[@]}"
printf '%s' "$wip_current_fingerprint" >"$wip_fingerprint_marker"

install -m 0755 "$build_dir/native/libcuteafd_native.so" "$output_dir/libcuteafd_native.so"
rm -f "$output_dir/libcuteafd_kernels.so"
if wip_needs_kernels_lib; then
  if [[ ! -s "$build_dir/native/libcuteafd_kernels.so" ]]; then
    echo "WIP native build did not produce required libcuteafd_kernels.so" >&2
    exit 1
  fi
  install -m 0755 "$build_dir/native/libcuteafd_kernels.so" "$output_dir/libcuteafd_kernels.so"
  "$source_dir/scripts/build/verify-kernels-dso.sh" \
    --kernels "$output_dir/libcuteafd_kernels.so" \
    --native "$output_dir/libcuteafd_native.so" \
    --selftest "$build_dir/native/cuteafd_kernels_dso_selftest"
fi
mkdir -p "$output_dir/lib-variants"
for host_isa in "${host_isas[@]:1}"; do
  install -D -m 0755 "$build_dir/native/$host_isa/libcuteafd_native.so" "$output_dir/lib-variants/$host_isa/libcuteafd_native.so"
done
# The coordinator program manifest (DeepSeek V4, GLM, GLM Flash, MiMo, Qwen; an empty table
# when none was built), as the release images carry it at /opt/cuteafd/share/PROGRAMS.json:
# run-family.sh --wip serves those families from it.
if [[ -s "$build_dir/native/dsv4_programs/dsv4_programs.json" ]]; then
  install -m 0644 "$build_dir/native/dsv4_programs/dsv4_programs.json" "$output_dir/PROGRAMS.json"
else
  printf '%s\n' '{"schema":1,"programs":[]}' >"$output_dir/PROGRAMS.json"
fi
# The EXL3 package is only built and installed when the opt-in is ON. An
# official-only WIP build (CUTEAFD_WIP_EXL3_AOT=OFF) has no exl3/ directory and
# the native launch path never references one.
if [[ "$exl3_aot" == ON ]]; then
  IFS=';' read -ra wip_family_list <<<"$expert_families"
  for wip_family in "${wip_family_list[@]}"; do
    [[ "$wip_family" == *:exl3-k* ]] || continue
    [[ "$role" == coordinator && "$wip_family" == ergo:exl3-* ]] && continue
    [[ "$role" == expert && "$wip_family" == v41_dspark:exl3-* ]] && continue
    wip_package="exl3-${wip_family%%:*}-${wip_family#*:exl3-}"
    python3 "$source_dir/python/tools/aot/package_exl3_aot.py" install \
      --package "$build_dir/native/$wip_package" --output "$output_dir/exl3/$wip_package"
    python3 "$source_dir/python/tools/aot/package_exl3_aot.py" verify \
      --package "$output_dir/exl3/$wip_package" --role "$role"
  done
fi
# Exact FP8 expert packages (FAMILY:fp8 entries) ship as fp8/fp8-FAMILY.
IFS=';' read -ra wip_fp8_list <<<"$expert_families"
fp8_revision="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$source_dir/third_party/sparkinfer.lock.json")"
for wip_family in "${wip_fp8_list[@]}"; do
  case "$wip_family" in
    *:fp8|nemochonk_nano:mxfp4|nemochonk_flash:mxfp4) wip_package="fp8-${wip_family%%:*}" ;;
    step5:bf16) wip_package="fp8-step5-bf16-weights" ;;
    step5:nvfp4) wip_package="fp8-step5-nvfp4a4" ;;
    # ModelOpt NVFP4 calibrated W4A4 share the fp8_moe programs.
    *:nvfp4|*:nvfp4a4|*:mxfp8) wip_package="fp8-${wip_family%%:*}-${wip_family#*:}" ;;
    *) continue ;;
  esac
  mkdir -p "$output_dir/fp8"
  # A FAMILY:nvfp4 entry also builds the default W4A4 sibling (fp8_moe.cmake).
  wip_packages=("$wip_package")
  # Stage only requested siblings; discard an older slot's opt-in after opt-out.
  if [[ "$role" == expert && "$wip_family" == *:fp8 ]]; then
    rm -rf "$output_dir/fp8/${wip_package}-bf16"
    [[ ";$bf16_families;" != *";${wip_family%%:*};"* ]] ||
      wip_packages+=("${wip_package}-bf16")
  fi
  [[ "$wip_family" == *:nvfp4 && "$wip_family" != step5:nvfp4 ]] && wip_packages+=("${wip_package}a4")
  # Exact NVFP4 wire input sibling (fp8_moe.cmake): Spark ranks of MiniMax.
  [[ "$role" == expert && "$wip_family" == minimax:nvfp4a4 ]] && wip_packages+=("${wip_package}-nvfp4w")
  # Local Qwen NVFP4 keeps its MTP experts in FP8: CMake builds the TP1 FP8 sibling on the
  # coordinator (fp8_moe.cmake); stage it as release images do.
  [[ "$role" == coordinator && "$wip_family" == qwen4:nvfp4* ]] && wip_packages+=("fp8-qwen4")
  for wip_package in "${wip_packages[@]}"; do
    rm -rf "$output_dir/fp8/$wip_package"
    cp -a "$build_dir/native/fp8/$wip_package" "$output_dir/fp8/$wip_package"
    fp8_input_args=()
    [[ "$wip_package" != *-bf16 ]] || fp8_input_args=(--input bf16)
    [[ "$wip_package" != *-nvfp4w ]] || fp8_input_args=(--input nvfp4)
    python3 "$source_dir/python/tools/aot/package_fp8_moe_aot.py" verify \
      --package "$output_dir/fp8/$wip_package" --sparkinfer-revision "$fp8_revision" --role "$role" "${fp8_input_args[@]}"
  done
done
# V4.1 manifests. Out-of-scope ones are explicit empty records, never a stale table.
if [[ "$v41_expert_aot" == ON ]]; then
  install -m 0644 "$build_dir/native/v41_experts/v41_experts.json" "$output_dir/V41_EXPERT_AOT.json"
else
  printf '{"schema":1,"role":"%s","enabled":false,"variants":[]}\n' "$role" >"$output_dir/V41_EXPERT_AOT.json"
fi
# Keep planner workspace inputs identical to the linked coordinator exports.
rm -rf "$output_dir/V41_EXPERT_WORKSPACES"
mkdir -p "$output_dir/V41_EXPERT_WORKSPACES"
if [[ "$v41_coordinator_aot" == ON ]]; then
  for expert_role in rtx_backbone rtx_tp2; do
    expert_dir=v41_local_experts
    [[ "$expert_role" != rtx_tp2 ]] || expert_dir=v41_tp2_experts
    install -m 0644 "$build_dir/native/$expert_dir/v41_experts.json" \
      "$output_dir/V41_EXPERT_WORKSPACES/mxfp4_${expert_role}.json"
    if [[ "$v41_nvfp4_aot" == ON ]]; then
      install -m 0644 "$build_dir/native/v41_nvfp4_$expert_role/v41_nvfp4_experts.json" \
        "$output_dir/V41_EXPERT_WORKSPACES/nvfp4_${expert_role}.json"
    fi
  done
  if [[ -f "$build_dir/native/v41_dspark_tp2_experts/v41_experts.json" ]]; then
    install -m 0644 "$build_dir/native/v41_dspark_tp2_experts/v41_experts.json" \
      "$output_dir/V41_EXPERT_WORKSPACES/mxfp4_dspark_tp2.json"
  fi
fi
# Always emit the built-role manifest (empty for the legacy default). Roles are
# derived from the AOT export manifests CMake actually produced and bound to the
# built library hash, so a stale/partial export cannot advertise a role.
nvfp4_manifest_args=()
[[ "$v41_nvfp4_aot" != ON ]] || nvfp4_manifest_args+=(--nvfp4)
python3 "$source_dir/scripts/build/write-v41-expert-tp-manifest.py" \
  "${nvfp4_manifest_args[@]}" \
  --role "$role" \
  --requested "$spark_tp_roles" \
  --native-build-dir "$build_dir/native" \
  --native-library "$build_dir/native/libcuteafd_native.so" \
  --output "$output_dir/V41_EXPERT_TP_AOT.json"
if [[ "$v41_coordinator_aot" == ON ]]; then
  install -m 0644 "$build_dir/native/v41_fp8/v41_fp8.json" "$output_dir/V41_FP8_AOT.json"
else
  printf '{"schema":1,"role":"%s","enabled":false}\n' "$role" >"$output_dir/V41_FP8_AOT.json"
fi
fi
if [[ "${phase:-all}" != export ]]; then
install -m 0755 "$(cuteafd_host_isa_daemon "$CARGO_TARGET_DIR" "${host_isas[0]}")" "$output_dir/cuteafd"
rm -rf "$output_dir/bin-variants"
mkdir -p "$output_dir/bin-variants"
for host_isa in "${host_isas[@]:1}"; do
  install -D -m 0755 "$(cuteafd_host_isa_daemon "$CARGO_TARGET_DIR" "$host_isa")" "$output_dir/bin-variants/$host_isa/cuteafd"
done
fi
if [[ "${phase:-all}" != export ]]; then
  # Atomic replace via a sibling temp file so a hardlinked clone (wip-slot-reuse.py `cp -al`) is never mutated in place.
  prov_tmp="$(mktemp "$output_dir/.COMPILER_PROVENANCE.json.XXXXXX")"
  if ! python3 "$(dirname "${BASH_SOURCE[0]}")/write-compiler-provenance.py" \
      "$source_dir" "$output_dir/cuteafd" "$prov_tmp"; then
    rm -f "$prov_tmp"
    exit 1
  fi
  chmod 0644 "$prov_tmp"
  mv -f "$prov_tmp" "$output_dir/COMPILER_PROVENANCE.json"
fi
# Generic-family tables must come from this build, not an earlier role/opt-in.
# A native-cache hit restored the table with the rest of the native outputs.
# Native V4.1 experts follow the scope above; generic EXL3/FP8 scopes and
# optional package flags use that same codec table.
if ((${native_hit:-0})); then
  :
elif [[ -n "${CUTEAFD_PMUL_AOT_DIR:-}" || "${v41_expert_aot:-OFF}" == ON || ( "$role" == coordinator && "${CUTEAFD_WIP_DSV4_AOT:-OFF};${CUTEAFD_WIP_GLM_AOT:-OFF};${CUTEAFD_WIP_GLM54_AOT:-OFF};${CUTEAFD_WIP_LING33_AOT:-OFF};${CUTEAFD_WIP_MIMO_AOT:-OFF};${CUTEAFD_WIP_GLMF_AOT:-OFF};${CUTEAFD_WIP_QWEN4_AOT:-OFF};${CUTEAFD_WIP_QWEN_DENSE_AOT:-OFF};${CUTEAFD_WIP_STEP5_AOT:-OFF};${CUTEAFD_WIP_KIMIK3_AOT:-OFF};${CUTEAFD_WIP_MUSE_AOT:-OFF};${CUTEAFD_WIP_ML4_AOT:-OFF};${CUTEAFD_WIP_MINIMAX_AOT:-OFF};${CUTEAFD_WIP_INKLING2_AOT:-OFF};${CUTEAFD_WIP_INKLING2_MINI_AOT:-OFF};${CUTEAFD_WIP_HY4F_AOT:-OFF};${CUTEAFD_WIP_HY4_AOT:-OFF};${CUTEAFD_WIP_ERNIE55F_AOT:-OFF};${CUTEAFD_WIP_LFM3_AOT:-OFF};${CUTEAFD_WIP_NEMOCHONK_AOT:-OFF};${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF};$ling3_aot" == *ON* ) || "${CUTEAFD_WIP_EXLR8_AOT:-OFF}" == ON || "${ergo_aot:-OFF}" == ON || "${qwen4_moe_aot:-OFF}" == ON \
    || ( "$role" == expert && ( -n "${expert_families:-}${bf16_families:-}" || "${exl3_aot:-OFF}" == ON || "${v41_nvfp4_aot:-OFF}" == ON || "${v41_expert_aot:-OFF}" == ON ) ) ]]; then
  install -m 0644 "$build_dir/native/dsv4_programs/dsv4_programs.json" "$output_dir/PROGRAMS.json"
else
  printf '%s\n' '{"schema":1,"programs":[]}' >"$output_dir/PROGRAMS.json"
fi
# Finalize the union before other packages bind its digest.
if ((${#ling3_banks[@]})); then
  ling3_mode=(--build-dir "$build_dir/native")
  ((${native_hit:-0} == 0)) || ling3_mode=(--verify)
  python3 "$source_dir/scripts/build/package-ling3-spark.py" "${ling3_banks[@]}" \
    --manifest "$output_dir/PROGRAMS.json" "${ling3_mode[@]}"
fi
if [[ "${qwen4_moe_aot:-OFF}" == ON ]]; then
  qwen4_moe_role="$([[ "$role" == coordinator ]] && echo coordinator || echo spark)"
  if ((${native_hit:-0} == 0)); then
    python3 "$source_dir/scripts/build/package-qwen4moe-program-kit.py" package \
      --role "$qwen4_moe_role" \
      --manifest "$output_dir/PROGRAMS.json" \
      --native-lib "$output_dir/libcuteafd_native.so" \
      --sparkinfer-lock "$source_dir/third_party/sparkinfer.lock.json" \
      --objects-dir "$build_dir/native/dsv4_programs" \
      --output "$output_dir/qwen4moe"
  fi
  python3 "$source_dir/scripts/build/package-qwen4moe-program-kit.py" verify \
    --role "$qwen4_moe_role" \
    --manifest "$output_dir/PROGRAMS.json" \
    --native-lib "$output_dir/libcuteafd_native.so" \
    --sparkinfer-lock "$source_dir/third_party/sparkinfer.lock.json" \
    --kit "$output_dir/qwen4moe"
fi
# Publish this build's native outputs for the next build with the same key.
if [[ -n "${CUTEAFD_PMUL_AOT_DIR:-}" ]] && ! grep -q kimi_pmul1x_k1p5_ "$output_dir/PROGRAMS.json"; then
  echo "PMUL object selection produced no native PMUL program inventory" >&2
  exit 1
fi
if [[ -n "${native_key:-}" ]] && ((${native_hit:-0} == 0)); then
  native_stage="$native_store_root/$role-$cuda_arch/.stage-$native_key-$$"
  rm -rf "$native_stage"
  mkdir -p "$native_stage/output"
  for item in "${native_items[@]}"; do
    [[ ! -e "$output_dir/$item" ]] || cp -a "$output_dir/$item" "$native_stage/output/"
  done
  (cd "$native_stage/output" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >../NATIVE_SHA256SUMS)
  printf '%s\n' "$native_key" >"$native_stage/COMPLETE"
  if [[ -e "$native_entry" ]]; then
    rm -rf "$native_stage"  # another build published the same key first
  else
    mv -T "$native_stage" "$native_entry" 2>/dev/null || rm -rf "$native_stage"
  fi
  # Keep the most recently used entries per role and architecture.
  find "$native_store_root/$role-$cuda_arch" -mindepth 2 -maxdepth 2 -name COMPLETE -printf '%T@ %h\n' |
    sort -rn | tail -n +"$((${CUTEAFD_WIP_NATIVE_KEEP:-16} + 1))" | cut -d' ' -f2- |
    while IFS= read -r stale; do rm -rf "$stale"; done
fi
export_cache_summary=""
if [[ -s "${CUTEAFD_EXPORT_CACHE_STATS:-/nonexistent}" ]] && ((${native_hit:-0} == 0)); then
  export_cache_summary="$(python3 -c 'import collections,json,sys
c=collections.Counter(json.loads(l)["event"] for l in open(sys.argv[1]) if l.strip())
print(" ".join(f"{k} {c[k]}" for k in ("hit","miss","uncacheable") if c[k]))' "$CUTEAFD_EXPORT_CACHE_STATS")"
fi
[[ -z "${native_started:-}" ]] ||
  wip_phase_mark native $((SECONDS - native_started)) "$([[ ${native_hit:-0} == 1 ]] && echo reused || echo built)${export_cache_summary:+; exports $export_cache_summary}"

if [[ "$role" == coordinator && "${CUTEAFD_WIP_PAIR_FROM_SLOT:-0}" == 1 ]]; then
  # wip.sh pairs this output with the completed worker before sealing the slot.
  rm -f "$output_dir/PROGRAMS.spark.json"
else
  python3 "$source_dir/scripts/build/package-pmul-programs.py" --primary "$output_dir/PROGRAMS.json" --role "$role"
fi
[[ "${phase:-all}" != export ]] || exit 0
if [[ -f "$output_dir/libcuteafd_kernels.so" ]]; then
  "$source_dir/scripts/build/verify-kernels-dso.sh" \
    --kernels "$output_dir/libcuteafd_kernels.so" \
    --native "$output_dir/libcuteafd_native.so" \
    --cuteafd "$output_dir/cuteafd" \
    --manifest "$output_dir/PROGRAMS.json"
fi
# Attach the verified SM121 Spark role receipt after native-store restore/publish
# so the coordinator native cache stays pure SM120 and shared across 0-Spark and
# Spark-connected slots while every Spark-connected slot seals with roles/spark/.
if [[ "${qwen4_moe_aot:-OFF}" == ON && "$role" == coordinator ]]; then
  qwen4_moe_spark_receipt="${qwen4_moe_spark_role_receipt:-${CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT:-}}"
  if [[ -n "$qwen4_moe_spark_receipt" ]]; then
    python3 "$source_dir/scripts/build/package-qwen4moe-program-kit.py" attach-spark \
      --kit "$output_dir/qwen4moe" \
      --spark-receipt "$qwen4_moe_spark_receipt"
    python3 "$source_dir/scripts/build/package-qwen4moe-program-kit.py" verify \
      --role coordinator \
      --manifest "$output_dir/PROGRAMS.json" \
      --native-lib "$output_dir/libcuteafd_native.so" \
      --sparkinfer-lock "$source_dir/third_party/sparkinfer.lock.json" \
      --kit "$output_dir/qwen4moe" \
      --require-spark
  fi
fi
(
  cd "$output_dir"
  pmul_files=()
  [[ ! -f PROGRAMS.spark.json ]] || pmul_files+=(PROGRAMS.spark.json)
  qwen4_moe_kit_files=()
  [[ ! -d qwen4moe ]] || mapfile -t qwen4_moe_kit_files < <(find qwen4moe -type f | LC_ALL=C sort)
  ling3_kit_files=()
  [[ ! -d ling3 ]] || mapfile -t ling3_kit_files < <(find ling3 -type f | LC_ALL=C sort)
  kernels_files=()
  [[ ! -f libcuteafd_kernels.so ]] || kernels_files+=(libcuteafd_kernels.so)
  sha256sum cuteafd libcuteafd_native.so ${kernels_files[@]+"${kernels_files[@]}"} V41_EXPERT_AOT.json V41_EXPERT_TP_AOT.json V41_FP8_AOT.json PROGRAMS.json ${pmul_files[@]+"${pmul_files[@]}"} \
    $(find bin-variants lib-variants V41_EXPERT_WORKSPACES -type f | LC_ALL=C sort) \
    ${ling3_kit_files[@]+"${ling3_kit_files[@]}"} \
    ${qwen4_moe_kit_files[@]+"${qwen4_moe_kit_files[@]}"} >ARTIFACT_SHA256SUMS
  sha256sum -c ARTIFACT_SHA256SUMS
)
