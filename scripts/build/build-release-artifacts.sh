#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: build-release-artifacts.sh SOURCE_DIR ROLE CUDA_ARCH OUTPUT_DIR" >&2
  exit 2
}

[[ $# -eq 4 ]] || usage
source_dir="$(realpath "$1")"
role="$2"
cuda_arch="$3"
output_dir="$(realpath -m "$4")"
mkdir -p "$output_dir"
export CUTEAFD_EXPORT_CACHE_STATS="${CUTEAFD_EXPORT_CACHE_STATS:-$output_dir/EXPORT_CACHE_STATS.jsonl}"
: >"$CUTEAFD_EXPORT_CACHE_STATS"
if [[ -z "${CUTEAFD_EXPORT_CACHE:-}" || "$CUTEAFD_EXPORT_CACHE" == off ]]; then
  printf '%s\n' '{"event":"bypassed","layer":"invocation","reason":"cache disabled"}' >>"$CUTEAFD_EXPORT_CACHE_STATS"
elif [[ "${CUTEAFD_EXPORT_IMAGE_ID:-}" != sha256:* ]]; then
  printf '%s\n' '{"event":"bypassed","layer":"invocation","reason":"missing or invalid CUTEAFD_EXPORT_IMAGE_ID"}' >>"$CUTEAFD_EXPORT_CACHE_STATS"
  echo "release export cache requires the admitted compiler image ID (CUTEAFD_EXPORT_IMAGE_ID)" >&2
  exit 2
fi
# Where the writable build root is created. Unset keeps the historical in-container
# /tmp scratch; build.sh relocates it to a unique per-task path on the host, mounted
# at the identical path in the container, so a release build never depends on how
# large a container's default /tmp happens to be. mktemp is given an absolute
# template, so honoring this variable is what makes the relocation real: a mere
# TMPDIR export would be ignored by the template.
build_root_parent="${CUTEAFD_RELEASE_BUILD_ROOT:-/tmp}"
# The build containers run as the invoking user rather than root (build.sh passes
# --user): that UID has no passwd entry and no home the image created, so the
# writable home and cache roots the caller named are created before Cargo, CMake
# or TorchInductor touches them (Cargo does create its own home leaf, but not the
# human home above it).
for writable_root in "${HOME:-}" "${CARGO_HOME:-}" "${TORCHINDUCTOR_CACHE_DIR:-}"; do
  [[ -n "$writable_root" ]] || continue
  mkdir -p "$writable_root"
done
# Reject unsafe output/cache filesystems before staging or invoking Cargo.
# SOURCE_DIR is a read-only input: the release container mounts it `/source:ro`
# and this script stages a writable copy into the build root below, so probing
# the source here would only trip the guard's fail-closed read-only rule. The
# cargo target is guarded because it is where the daemon is written, and the build
# root parent because the default target lives beneath it. Each filesystem is
# probed once: with no target override the parent already covers it, and the parent
# is added separately only when a relocated target points elsewhere. With the hook
# unset this is the historical output, /tmp, cargo-home probe.
build_root_probe=()
if [[ -n "${CARGO_TARGET_DIR:-}" && "$CARGO_TARGET_DIR" != "$build_root_parent" ]]; then
  build_root_probe=("$build_root_parent")
fi
python3 "$(dirname "$0")/assert-build-filesystem.py" \
  "$output_dir" "${CARGO_TARGET_DIR:-$build_root_parent}" "${CARGO_HOME:-$HOME/.cargo}" \
  ${build_root_probe[@]+"${build_root_probe[@]}"}

# Report the real cause here instead of an opaque mktemp failure: a requested build
# root the container cannot write means the bind mount is missing, or it exists on
# the host as a user the container does not run as.
if ! test -w "$build_root_parent"; then
  echo "release build root is not writable inside this container: $build_root_parent" >&2
  echo "it must exist on the host and be bind-mounted at the identical path (see build.sh --help)" >&2
  exit 2
fi

case "${CUTEAFD_RELEASE_LFM3_AOT:-OFF}" in ON|OFF) ;; *) echo "CUTEAFD_RELEASE_LFM3_AOT must be ON or OFF" >&2; exit 2 ;; esac
ling33_aot="${CUTEAFD_RELEASE_LING33_AOT:-OFF}"
case "$ling33_aot" in ON|OFF) ;; *) echo "CUTEAFD_RELEASE_LING33_AOT must be ON or OFF" >&2; exit 2 ;; esac
case "${CUTEAFD_RELEASE_ERGO_AOT:-OFF}" in ON|OFF) ;; *) echo "CUTEAFD_RELEASE_ERGO_AOT must be ON or OFF" >&2; exit 2 ;; esac
case "${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" in ON|OFF) ;; *) echo "CUTEAFD_RELEASE_QWEN4_MOE_AOT must be ON or OFF" >&2; exit 2 ;; esac
case "${CUTEAFD_RELEASE_SERIALIZE_HOST_ISA:-0}" in 0|1) ;; *) echo "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA must be 0 or 1" >&2; exit 2 ;; esac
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
# Opt-in Spark expert roles. Empty is the default and keeps
# the historical Spark TP4 shard (and every release default) byte-identical.
# Release images carry the audio tower: AUDIO=auto serves it for qualified checkpoints.
audio_aot="${CUTEAFD_RELEASE_AUDIO_AOT:-ON}"
case "$audio_aot" in ON|OFF) ;; *) echo "CUTEAFD_RELEASE_AUDIO_AOT must be ON or OFF, got: $audio_aot" >&2; exit 2 ;; esac
spark_tp_roles="${CUTEAFD_RELEASE_SPARK_TP_ROLES:-}"
spark_tp_role_list=()
if [[ -n "$spark_tp_roles" ]]; then
  IFS=';' read -ra spark_tp_role_list <<<"$spark_tp_roles"
  for spark_tp_role in "${spark_tp_role_list[@]}"; do
    case "$spark_tp_role" in
      tp2|tp3|tp5|tp6|tp7|tp8) ;;
      *) echo "CUTEAFD_RELEASE_SPARK_TP_ROLES accepts only tp2, tp3, tp5, tp6, tp7 and tp8, got: $spark_tp_role" >&2; exit 2 ;;
    esac
  done
  [[ "$role" == expert ]] ||
    { echo "CUTEAFD_RELEASE_SPARK_TP_ROLES is only valid for the expert role" >&2; exit 2; }
fi

# Extra routed-expert kernel families (FAMILY:ROLE list, e.g. dsv4f:spark),
# validated by native/cmake/shared/expert_families.cmake. Empty keeps the V4.1 image.
# Both builds take the same list; CMake keeps the entries for its architecture.
expert_families="${CUTEAFD_RELEASE_EXPERT_FAMILIES:-}"
# Optional Spark siblings retain unquantized BF16 expert inputs. Empty keeps
# the existing artifact set; requesting one also requires its main FP8 family.
bf16_families="${CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES:-}"
IFS=';' read -ra bf16_family_list <<<"$bf16_families"
for bf16_family in "${bf16_family_list[@]}"; do
  case "$bf16_family" in
    mimo|mimop|mimof|glm|glmf|qwen4) ;;
    *) echo "CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES: unknown family $bf16_family" >&2; exit 2 ;;
  esac
  [[ ";$expert_families;" == *";$bf16_family:fp8;"* ]] ||
    { echo "CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES=$bf16_family needs $bf16_family:fp8 in CUTEAFD_RELEASE_EXPERT_FAMILIES" >&2; exit 2; }
done
# Default FITQ ragged routed-expert packages when NemoChonk-Flash FITQ experts
# are in scope (both coordinator and Spark). `${VAR-default}` preserves an
# explicitly empty override (`CUTEAFD_RELEASE_FITQ_RAGGED=""`) and keeps
# narrowed scopes without NemoChonk-Flash FITQ experts empty.
default_fitq_ragged=""
nemochonk_fitq_pattern=';nemochonk_flash:exl3-k[^;]*-fitq;'
if [[ ";$expert_families;" =~ $nemochonk_fitq_pattern ]]; then
  default_fitq_ragged="nemochonk_flash"
fi
fitq_ragged="${CUTEAFD_RELEASE_FITQ_RAGGED-$default_fitq_ragged}"
fitq_ragged="${fitq_ragged//,/;}"
fitq_ragged_pattern='^(glm|glmf|qwen4moe|hy4f|v41|nemochonk_nano|nemochonk_flash|ling33_unclamped|ling33_clamp10)(;(glm|glmf|qwen4moe|hy4f|v41|nemochonk_nano|nemochonk_flash|ling33_unclamped|ling33_clamp10))*$'
[[ -z "$fitq_ragged" || "$fitq_ragged" =~ $fitq_ragged_pattern ]] || {
  echo "CUTEAFD_RELEASE_FITQ_RAGGED must be a semicolon or comma list of FITQ 2.0 routed geometries, got: $fitq_ragged" >&2
  exit 2
}
vision_attention_aot="${CUTEAFD_RELEASE_VISION_ATTENTION_AOT:-ON}"
case "$vision_attention_aot" in
  ON|OFF) ;;
  *) echo "CUTEAFD_RELEASE_VISION_ATTENTION_AOT must be ON or OFF, got: $vision_attention_aot" >&2; exit 2 ;;
esac
# Default native FITQ 2.0 fq6 vision AOT (fitq2_{hy4f,glm54,ling33,nemochonk} in
# libcuteafd_native.so) when Hy4-flash, GLM-5.4, Ling-3.3 or NemoChonk FITQ 2.0 experts
# are in scope and vision attention AOT is enabled (both coordinator and Spark).
# `${VAR-default}` preserves explicit caller overrides (`ON`, `OFF`, or empty
# `""` normalized to `OFF`).
default_fitq2_vision_aot="OFF"
fitq2_vision_pattern=';(hy4f|glm|ling33_unclamped|ling33_clamp10|nemochonk_nano|nemochonk_flash):exl3-k[^;]*-fitq;'
if [[ "$vision_attention_aot" == ON && ";$expert_families;" =~ $fitq2_vision_pattern ]]; then
  default_fitq2_vision_aot="ON"
fi
fitq2_vision_aot="${CUTEAFD_RELEASE_FITQ2_VISION_AOT-$default_fitq2_vision_aot}"
[[ -n "$fitq2_vision_aot" ]] || fitq2_vision_aot="OFF"
case "$fitq2_vision_aot" in
  ON|OFF) ;;
  *) echo "CUTEAFD_RELEASE_FITQ2_VISION_AOT must be ON, OFF or empty, got: $fitq2_vision_aot" >&2; exit 2 ;;
esac
if [[ "$fitq2_vision_aot" == ON && "$vision_attention_aot" != ON ]]; then
  echo "CUTEAFD_RELEASE_FITQ2_VISION_AOT=ON requires CUTEAFD_RELEASE_VISION_ATTENTION_AOT=ON" >&2
  exit 2
fi
# Package each supported checkpoint decoder family, including K4/K5.
[[ "$cuda_arch" =~ ^[0-9]+$ ]] || {
  echo "CUDA_ARCH must be numeric" >&2
  exit 2
}
[[ -f "$source_dir/rust/Cargo.toml" && -f "$source_dir/native/CMakeLists.txt" ]] || {
  echo "SOURCE_DIR is not a CUTEAFD source tree: $source_dir" >&2
  exit 2
}
[[ -f "$source_dir/THIRD_PARTY_NOTICES.md" ]] || {
  echo "SOURCE_DIR is missing THIRD_PARTY_NOTICES.md" >&2
  exit 2
}
python3 "$source_dir/scripts/build/verify-sparkinfer-source.py" \
  --source "$source_dir/third_party/sparkinfer" \
  --lock "$source_dir/third_party/sparkinfer.lock.json"
# GLM's include_bytes! inputs are compiled into the daemon in both roles.
python3 "$source_dir/scripts/build/verify-transformers-source.py" \
  --source "$source_dir/third_party/transformers" \
  --lock "$source_dir/third_party/transformers.lock.json"
if [[ "$xgrammar" == ON ]]; then
  python3 "$source_dir/scripts/build/verify-xgrammar-source.py" \
    --source "$source_dir/third_party/xgrammar" \
    --lock "$source_dir/third_party/xgrammar.lock.json"
fi

build_root="$(mktemp -d "$build_root_parent/cuteafd-release-build.XXXXXX")"
trap 'rm -rf "$build_root"' EXIT
mkdir -p "$build_root/source"
# The cargo target and the install source must agree. Default to the writable
# staged copy; an explicit external override is honored for both so a caller
# that relocates the target cannot leave the install pointing at the old path.
cargo_target_dir="${CARGO_TARGET_DIR:-$build_root/source/rust/target}"
tar \
  -C "$source_dir" \
  --exclude=.git \
  --exclude='*/.git' \
  --exclude='.venv*' \
  --exclude='*/.venv*' \
  --exclude=.mypy_cache \
  --exclude='*/.mypy_cache' \
  --exclude=.pytest_cache \
  --exclude='*/.pytest_cache' \
  --exclude=.ruff_cache \
  --exclude='*/.ruff_cache' \
  --exclude=__pycache__ \
  --exclude='*/__pycache__' \
  --exclude='*.pyc' \
  --exclude='*.pyo' \
  --exclude=.cuteafd-cache \
  --exclude=.cuteafd-release \
  --exclude=.cuteafd-release-image \
  --exclude=.cuteafd-wip \
  --exclude=peerswarm.state \
  --exclude=peerswarm/target \
  --exclude=dist \
  --exclude=rust/target \
  --exclude='native/build*' \
  -cf - . |
  tar -C "$build_root/source" -xf -

python3 "$build_root/source/scripts/build/verify-sparkinfer-source.py" \
  --source "$build_root/source/third_party/sparkinfer" \
  --lock "$build_root/source/third_party/sparkinfer.lock.json" \
  --require-no-python-cache
python3 "$build_root/source/scripts/build/verify-transformers-source.py" \
  --source "$build_root/source/third_party/transformers" \
  --lock "$build_root/source/third_party/transformers.lock.json"
if [[ "$xgrammar" == ON ]]; then
  python3 "$build_root/source/scripts/build/verify-xgrammar-source.py" \
    --source "$build_root/source/third_party/xgrammar" \
    --lock "$build_root/source/third_party/xgrammar.lock.json"
fi

if [[ "${CUTEAFD_BUILD_CACHES:-on}" == off ]]; then
  cold_cache="$(mktemp -d "$build_root/cold-cache.XXXXXXXX")"
  export CARGO_HOME="$cold_cache/cargo"
  export CUTEAFD_KACHE= CUTEAFD_SCCACHE_CUDA=0
  export TORCH_EXTENSIONS_DIR="$cold_cache/torch-extensions" XDG_CACHE_HOME="$cold_cache/xdg"
  export B12X_ROCE_CACHE_DIR="$cold_cache/roce" TRITON_CACHE_DIR="$cold_cache/triton"
  export TORCHINDUCTOR_CACHE_DIR="$cold_cache/torchinductor"
fi
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$build_root/cache/torchinductor}"
mkdir -p "${CARGO_HOME:-$HOME/.cargo}" "$TORCHINDUCTOR_CACHE_DIR"
source "$(dirname "${BASH_SOURCE[0]}")/build-caches.sh"
export PYTHONDONTWRITEBYTECODE=1
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$build_root/cache/torch-extensions}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$build_root/cache/xdg}"
export B12X_ROCE_CACHE_DIR="${B12X_ROCE_CACHE_DIR:-$build_root/cache/roce}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$build_root/cache/triton}"
mkdir -p "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$B12X_ROCE_CACHE_DIR" "$TRITON_CACHE_DIR"
if [[ "${CUTEAFD_RELEASE_SERIALIZE_HOST_ISA:-0}" == 1 ]]; then
  # Under a capped coordinator export, bound aggregate nested AOT workers across
  # all concurrent Ninja package builds through one per-build local slot directory
  # while retaining the host-wide CUTEAFD_EXPORT_HOST_SLOT_DIR (/export-slots).
  export CUTEAFD_EXPORT_SLOT_DIR="${CUTEAFD_EXPORT_SLOT_DIR:-$build_root/cache/export-slots}"
  mkdir -p "$CUTEAFD_EXPORT_SLOT_DIR"
fi
export PYTHONPATH="$build_root/source/third_party/sparkinfer:$build_root/source/python/reference/cuteafd_reference:$build_root/source/python/reference${PYTHONPATH:+:$PYTHONPATH}"
export PYO3_PYTHON=python3
export CUDA_VISIBLE_DEVICES=""
export NVIDIA_VISIBLE_DEVICES=void
renice -n 19 -p "$$" >/dev/null 2>&1 || true
compiler_cache_cmake_args=()
source "$(dirname "${BASH_SOURCE[0]}")/compiler-cache.sh"
cuteafd_compiler_cache_setup "$build_root"
cuteafd_compiler_cache_check_cmake_compilers "$build_root/native"
mapfile -t compiler_cache_cmake_args < <(cuteafd_compiler_cache_cmake_args "$build_root/native")
cargo_target_dir+="$( [[ "${CUTEAFD_KACHE_MODE:-disabled}" != enabled ]] || printf -- '-kache' )"
export CARGO_TARGET_DIR="$cargo_target_dir"
cuteafd_build_cache_cargo_offline "$build_root/source/rust/Cargo.toml"
# Host CPU targets (scripts/build/host-isa.sh): GB10-tuned on the Spark leg; the
# coordinator ships a portable x86-64-v2 base plus an x86-64-v4 variant. Each
# daemon builds into its own target directory; the variants build side by side
# unless CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1 serializes them under a memory cap.
source "$(dirname "${BASH_SOURCE[0]}")/host-isa.sh"
cuteafd_build_parallelism
host_isa_text="$(cuteafd_host_isa_list release "${CUTEAFD_RELEASE_HOST_ISA:-}")"
mapfile -t host_isas <<<"$host_isa_text"
host_isa_cmake="${host_isa_text//$'\n'/;}"
echo "Host ISA targets: ${host_isas[*]} (base ${host_isas[0]})"
# Cargo's release profile by default: thin LTO with one codegen unit cost 3.0x
# the daemon build (84 -> 249 s) for ~0.3% on the host policy bench (2026-10-13).
# CUTEAFD_RELEASE_RUST_LTO / _CODEGEN_UNITS opt in (e.g. thin / 1).
[[ -z "${CUTEAFD_RELEASE_RUST_LTO:-}" ]] || export CARGO_PROFILE_RELEASE_LTO="$CUTEAFD_RELEASE_RUST_LTO"
[[ -z "${CUTEAFD_RELEASE_RUST_CODEGEN_UNITS:-}" ]] || export CARGO_PROFILE_RELEASE_CODEGEN_UNITS="$CUTEAFD_RELEASE_RUST_CODEGEN_UNITS"
# Coordinator-only Cargo features. Keep tuned glibc by default; explicitly set
# CUTEAFD_RELEASE_COORDINATOR_FEATURES=jemalloc for allocator comparisons.
cargo_feature_args=()
if [[ "$role" == coordinator ]]; then
  coordinator_features="${CUTEAFD_RELEASE_COORDINATOR_FEATURES:-}"
  [[ ! " ${coordinator_features//,/ } " =~ \ dev- ]] ||
    { echo "release coordinator features may not include dev-* hooks: $coordinator_features" >&2; exit 2; }
  [[ -z "$coordinator_features" ]] || cargo_feature_args=(--features "$coordinator_features")
fi
host_isa_jobs=()
if [[ "${CUTEAFD_RELEASE_SERIALIZE_HOST_ISA:-0}" == 1 ]]; then
  for host_isa in "${host_isas[@]}"; do
    cuteafd_host_isa_cargo_build "$cargo_target_dir" "$host_isa" "$build_root/source/rust/Cargo.toml" ${cargo_feature_args[@]+"${cargo_feature_args[@]}"}
  done
else
  for host_isa in "${host_isas[@]}"; do
    cuteafd_host_isa_cargo_build "$cargo_target_dir" "$host_isa" "$build_root/source/rust/Cargo.toml" ${cargo_feature_args[@]+"${cargo_feature_args[@]}"} &
    host_isa_jobs+=("$!")
  done
  for host_isa_job in "${host_isa_jobs[@]}"; do wait "$host_isa_job"; done
fi

# Release images serve the native V4.1 path. The DS4 Flash/Pro AOT bridge is
# retained for development commands, but must not add legacy generated kernels
# or ABI coupling to the release artifact.
cmake \
  "${compiler_cache_cmake_args[@]}" \
  -S "$build_root/source/native" \
  -B "$build_root/native" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCUTEAFD_BUILD_KIND=release \
  -DCUTEAFD_ENABLE_CUDA=ON \
  -DCUTEAFD_ENABLE_VISION_ATTENTION_AOT="$vision_attention_aot" \
  -DCUTEAFD_ENABLE_FITQ2_VISION_AOT="$fitq2_vision_aot" \
  -DCUTEAFD_ENABLE_AUDIO_AOT="$audio_aot" \
  -DCUTEAFD_ENABLE_V41_EXPERT_AOT=ON \
  -DCUTEAFD_SPARK_TP_ROLES="$spark_tp_roles" \
  -DCUTEAFD_EXPERT_FAMILIES="$expert_families" \
  -DCUTEAFD_GENERIC_SPARK_COUNTS="${CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS:-}" \
  -DCUTEAFD_FP8_MOE_BF16_FAMILIES="$bf16_families" \
  -DCUTEAFD_ENABLE_V41_NVFP4_AOT="${CUTEAFD_RELEASE_NVFP4_AOT:-ON}" \
  -DCUTEAFD_ENABLE_EXL3_PACKAGES=ON \
  -DCUTEAFD_ENABLE_V41_LOCAL_EXPERT_AOT="$coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_TP2_EXPERT_AOT="$coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_FP8_AOT="$coordinator_aot" \
  -DCUTEAFD_DSV4_MAX_CONTEXT="${CUTEAFD_RELEASE_DSV4_MAX_CONTEXT:-1048576}" \
  -DCUTEAFD_ENABLE_DSV4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_DSV4_AOT:-ON}" || echo OFF)" \
  -DCUTEAFD_ENABLE_GLM_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_GLM_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_GLM54_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_GLM54_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_LING33_AOT="$( [[ "$role" == coordinator ]] && echo "$ling33_aot" || echo OFF)" \
  -DCUTEAFD_FITQ_DENSE_CODES="$( [[ "$role" != coordinator ]] || { d=""; [[ "${CUTEAFD_RELEASE_NEMOCHONK_AOT:-OFF}" != ON ]] || d="fq4p5;fq5;fq5p5"; v="${CUTEAFD_RELEASE_FITQ_DENSE_CODES-$d}"; echo "${v//,/;}" ; } )" \
  -DCUTEAFD_FITQ_RAGGED="$fitq_ragged" \
  -DCUTEAFD_CONTEXT_SPLIT_AOT="$( [[ "$role" == coordinator && ( "${CUTEAFD_RELEASE_GLM_AOT:-OFF}" == ON || "${CUTEAFD_RELEASE_GLM54_AOT:-OFF}" == ON || "${CUTEAFD_RELEASE_GLMF_AOT:-OFF}" == ON || "${CUTEAFD_RELEASE_DSV4_AOT:-ON}" == ON || "${CUTEAFD_RELEASE_ML4_AOT:-OFF}" == ON ) ]] && echo "${CUTEAFD_RELEASE_CONTEXT_SPLIT_AOT:-ON}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MIMO_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_MIMO_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_MIMO_GEOMETRIES="$(g="${CUTEAFD_RELEASE_MIMO_GEOMETRIES:-mimo,mimo2,mimop,mimop2}"; echo "${g//,/;}")" \
  -DCUTEAFD_ENABLE_GLMF_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_GLMF_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_QWEN4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_QWEN4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_QWEN_DENSE_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_QWEN_DENSE_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_STEP5_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_STEP5_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_KIMIK3_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_KIMIK3_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MUSE_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_MUSE_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_ML4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_ML4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MINIMAX_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_MINIMAX_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_INKLING2_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_INKLING2_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_INKLING2_MINI_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_INKLING2_MINI_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_HY4F_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_HY4F_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_HY4_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_HY4_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_ERNIE55F_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_ERNIE55F_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_LFM3_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_LFM3_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_ERGO_AOT="${CUTEAFD_RELEASE_ERGO_AOT:-OFF}" \
  -DCUTEAFD_ENABLE_QWEN4_MOE_AOT="${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" \
  -DCUTEAFD_ENABLE_NEMOCHONK_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_NEMOCHONK_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_MUSE_GLIMMER_AOT="$( [[ "$role" == coordinator ]] && echo "${CUTEAFD_RELEASE_MUSE_GLIMMER_AOT:-OFF}" || echo OFF)" \
  -DCUTEAFD_ENABLE_V41_ATTENTION_AOT="$coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_HC_LAGGED_AOT="$coordinator_aot" \
  -DCUTEAFD_ENABLE_V41_NARROW_AOT="$coordinator_aot" \
  -DCUTEAFD_ENABLE_RDMA=ON \
  -DCUTEAFD_HOST_ISA="${host_isa_cmake:-}" \
  -DCUTEAFD_SPARKINFER_SOURCE_DIR="$build_root/source/third_party/sparkinfer" \
  -DCUTEAFD_SPARKINFER_LOCK_FILE="$build_root/source/third_party/sparkinfer.lock.json" \
  -DCUTEAFD_ENABLE_NCCL=OFF \
  -DCUTEAFD_ENABLE_XGRAMMAR="$xgrammar" \
  -DCUTEAFD_XGRAMMAR_SOURCE_DIR="$build_root/source/third_party/xgrammar" \
  -DCUTEAFD_XGRAMMAR_LOCK_FILE="$build_root/source/third_party/xgrammar.lock.json" \
  -DPython3_EXECUTABLE="$(command -v python3)" \
  -DCUTEAFD_CUDA_ARCHITECTURES="$cuda_arch"
mapfile -t native_build_args < <(cuteafd_native_build_args)
cmake --build "$build_root/native" -- "${native_build_args[@]}"

install -d "$output_dir"
cuteafd_host_isa_install "$output_dir" "$build_root/native" "$cargo_target_dir" "${host_isas[@]}"
prov_tmp="$(mktemp "$output_dir/.COMPILER_PROVENANCE.json.XXXXXX")"
if ! python3 "$(dirname "${BASH_SOURCE[0]}")/write-compiler-provenance.py" \
    "$source_dir" "$output_dir/cuteafd" "$prov_tmp"; then
  rm -f "$prov_tmp"
  exit 1
fi
chmod 0644 "$prov_tmp"
mv -f "$prov_tmp" "$output_dir/COMPILER_PROVENANCE.json"
IFS=';' read -ra release_family_list <<<"$expert_families"
# Like fp8/, the exl3/ directory always exists so the release image can COPY it
# when the scope ships no EXL3 family (a deepseek_v41-scoped build has none).
rm -rf "${output_dir:?}/exl3"
install -d "$output_dir/exl3"
for release_family in "${release_family_list[@]}"; do
  [[ "$release_family" == *:exl3-k* ]] || continue
  # Ergo's coordinator uses union PROGRAMS.json (ergo_exl3_grouped); exl3-ergo-k45-mul1 is Spark-only.
  [[ "$role" == coordinator && "$release_family" == ergo:exl3-* ]] && continue
  # V4.1 EXL3 MTP (v41_dspark) runs on RTX coordinator only; exl3.cmake skips it on Spark.
  [[ "$role" == expert && "$release_family" == v41_dspark:exl3-* ]] && continue
  release_package="exl3-${release_family%%:*}-${release_family#*:exl3-}"
  python3 "$build_root/source/python/tools/aot/package_exl3_aot.py" install \
    --package "$build_root/native/$release_package" --output "$output_dir/exl3/$release_package"
  python3 "$build_root/source/python/tools/aot/package_exl3_aot.py" verify \
    --package "$output_dir/exl3/$release_package" --role "$role"
done
# Exact FP8 expert packages (FAMILY:fp8 entries) ship as fp8/fp8-FAMILY; the
# directory always exists so the release image can COPY it.
# CMake automatically builds the TP1 FP8 MTP sibling for local Qwen NVFP4.
# Stage it on the coordinator without requesting an unsupported Spark layout.
if [[ "$role" == coordinator ]]; then
  for release_family in "${release_family_list[@]}"; do
    case "$release_family" in
      qwen4:nvfp4|qwen4:nvfp4a4)
        release_family_list+=(qwen4:fp8)
        break
        ;;
    esac
  done
fi
rm -rf "${output_dir:?}/fp8"
mkdir -p "$output_dir/fp8"
fp8_revision="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["revision"])' "$build_root/source/third_party/sparkinfer.lock.json")"
for release_family in "${release_family_list[@]}"; do
  case "$release_family" in
    *:fp8|nemochonk_nano:mxfp4|nemochonk_flash:mxfp4) release_package="fp8-${release_family%%:*}" ;;
    step5:bf16) release_package="fp8-step5-bf16-weights" ;;
    step5:nvfp4) release_package="fp8-step5-nvfp4a4" ;;
    # ModelOpt NVFP4 calibrated W4A4 share the fp8_moe programs.
    *:nvfp4|*:nvfp4a4|*:mxfp8) release_package="fp8-${release_family%%:*}-${release_family#*:}" ;;
    *) continue ;;
  esac
  # GLM 5.3 Flash's NVFP4 dense MLP and Inkling 2 Mini (TP1 coordinator-only,
  # 0 Sparks) run on the coordinator only; fp8_moe.cmake skips both in the
  # Spark build, so the expert role has no package to stage.
  [[ "$role" == expert && ( "$release_family" == glmfdense:* || "$release_family" == inkling2_mini:* ) ]] && continue
  mkdir -p "$output_dir/fp8"
  # A FAMILY:nvfp4 entry also builds the default W4A4 sibling (fp8_moe.cmake).
  release_packages=("$release_package")
  # Stage only requested siblings; discard an older slot's opt-in after opt-out.
  if [[ "$role" == expert && "$release_family" == *:fp8 ]]; then
    rm -rf "$output_dir/fp8/${release_package}-bf16"
    [[ ";$bf16_families;" != *";${release_family%%:*};"* ]] ||
      release_packages+=("${release_package}-bf16")
  fi
  [[ "$release_family" == *:nvfp4 && "$release_family" != step5:nvfp4 ]] && release_packages+=("${release_package}a4")
  # Exact NVFP4 wire input sibling (fp8_moe.cmake): Spark ranks of MiniMax.
  [[ "$role" == expert && "$release_family" == minimax:nvfp4a4 ]] && release_packages+=("${release_package}-nvfp4w")
  for release_package in "${release_packages[@]}"; do
    rm -rf "$output_dir/fp8/$release_package"
    cp -a "$build_root/native/fp8/$release_package" "$output_dir/fp8/$release_package"
    fp8_input_args=()
    [[ "$release_package" != *-bf16 ]] || fp8_input_args=(--input bf16)
    [[ "$release_package" != *-nvfp4w ]] || fp8_input_args=(--input nvfp4)
    python3 "$build_root/source/python/tools/aot/package_fp8_moe_aot.py" verify \
      --package "$output_dir/fp8/$release_package" --sparkinfer-revision "$fp8_revision" --role "$role" "${fp8_input_args[@]}"
  done
done
install -m 0644 "$build_root/native/v41_experts/v41_experts.json" "$output_dir/V41_EXPERT_AOT.json"
# Keep planner workspace inputs identical to the linked coordinator exports.
rm -rf "$output_dir/V41_EXPERT_WORKSPACES"
mkdir -p "$output_dir/V41_EXPERT_WORKSPACES"
if [[ "$coordinator_aot" == ON ]]; then
  for expert_role in rtx_backbone rtx_tp2; do
    expert_dir=v41_local_experts
    [[ "$expert_role" != rtx_tp2 ]] || expert_dir=v41_tp2_experts
    install -m 0644 "$build_root/native/$expert_dir/v41_experts.json" \
      "$output_dir/V41_EXPERT_WORKSPACES/mxfp4_${expert_role}.json"
    if [[ "${CUTEAFD_RELEASE_NVFP4_AOT:-ON}" == ON ]]; then
      install -m 0644 "$build_root/native/v41_nvfp4_$expert_role/v41_nvfp4_experts.json" \
        "$output_dir/V41_EXPERT_WORKSPACES/nvfp4_${expert_role}.json"
    fi
  done
  if [[ -f "$build_root/native/v41_dspark_tp2_experts/v41_experts.json" ]]; then
    install -m 0644 "$build_root/native/v41_dspark_tp2_experts/v41_experts.json" \
      "$output_dir/V41_EXPERT_WORKSPACES/mxfp4_dspark_tp2.json"
  fi
fi
# Always write the built-role manifest, including the empty-role default, so
# the release Dockerfile can COPY it unconditionally. Every listed role is
# derived from the AOT export manifest CMake actually produced.
nvfp4_manifest_args=()
[[ "${CUTEAFD_RELEASE_NVFP4_AOT:-ON}" != ON ]] || nvfp4_manifest_args+=(--nvfp4)
python3 "$build_root/source/scripts/build/write-v41-expert-tp-manifest.py" \
  "${nvfp4_manifest_args[@]}" \
  --role "$role" \
  --requested "$spark_tp_roles" \
  --native-build-dir "$build_root/native" \
  --native-library "$build_root/native/libcuteafd_native.so" \
  --output "$output_dir/V41_EXPERT_TP_AOT.json"
if [[ "$coordinator_aot" == ON ]]; then
  # Automatic RTX placement requires the full local-expert ABI in release images.
  # Read the dynamic symbol table instead of loading the library: exports run in
  # CPU-only containers with no CUDA driver, and loading pulls in libcuda.so.1.
  # Collect the names first: `nm | grep -q` under pipefail fails on SIGPIPE when
  # grep exits early on a large table. Strip symbol versions (name@@VER).
  v41_symbols="$(nm -D --defined-only "$output_dir/libcuteafd_native.so" | awk '{sub(/@.*/, "", $NF); print $NF}')"
  for v41_symbol in cuteafd_v41_local_expert_info cuteafd_v41_tp2_expert_info; do
    grep -qx "$v41_symbol" <<<"$v41_symbols" ||
      { echo "release native library lacks $v41_symbol" >&2; exit 1; }
  done
  install -m 0644 "$build_root/native/v41_fp8/v41_fp8.json" "$output_dir/V41_FP8_AOT.json"
else
  printf '%s\n' '{"schema":1,"role":"expert","enabled":false}' >"$output_dir/V41_FP8_AOT.json"
fi
# Every expert release enables native V4.1 and EXL3 packages, so its codec
# table must exist. Do not silently publish an empty manifest on build failure.
if [[ "$role" == expert || -s "$build_root/native/dsv4_programs/dsv4_programs.json" ]]; then
  install -m 0644 "$build_root/native/dsv4_programs/dsv4_programs.json" "$output_dir/PROGRAMS.json"
else
  printf '%s\n' '{"schema":1,"programs":[]}' >"$output_dir/PROGRAMS.json"
fi
# Dockerfile.release copies this directory, so it exists, empty, without the switch too.
rm -rf "${output_dir:?}/qwen4moe"
if [[ "${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" == ON ]]; then
  qwen4_moe_role="$([[ "$role" == coordinator ]] && echo coordinator || echo spark)"
  python3 "$build_root/source/scripts/build/package-qwen4moe-program-kit.py" package \
    --role "$qwen4_moe_role" \
    --manifest "$output_dir/PROGRAMS.json" \
    --native-lib "$output_dir/libcuteafd_native.so" \
    --sparkinfer-lock "$build_root/source/third_party/sparkinfer.lock.json" \
    --objects-dir "$build_root/native/dsv4_programs" \
    --output "$output_dir/qwen4moe"
  python3 "$build_root/source/scripts/build/package-qwen4moe-program-kit.py" verify \
    --role "$qwen4_moe_role" \
    --manifest "$output_dir/PROGRAMS.json" \
    --native-lib "$output_dir/libcuteafd_native.so" \
    --sparkinfer-lock "$build_root/source/third_party/sparkinfer.lock.json" \
    --kit "$output_dir/qwen4moe"
else
  mkdir "$output_dir/qwen4moe"
fi
install -m 0644 \
  "$build_root/source/THIRD_PARTY_NOTICES.md" \
  "$output_dir/THIRD_PARTY_NOTICES.md"
install -m 0644 \
  "$build_root/source/third_party/sparkinfer/LICENSE" \
  "$output_dir/SPARKINFER_LICENSE"
install -m 0644 \
  "$build_root/source/third_party/xgrammar/LICENSE" \
  "$output_dir/XGRAMMAR_LICENSE"
install -m 0644 \
  "$build_root/source/third_party/xgrammar.lock.json" \
  "$output_dir/XGRAMMAR_PROVENANCE.json"
python3 "$build_root/source/scripts/build/sparkinfer-release-provenance.py" \
  --source "$build_root/source/third_party/sparkinfer" \
  --lock "$build_root/source/third_party/sparkinfer.lock.json" \
  --license "$output_dir/SPARKINFER_LICENSE" \
  --notices "$output_dir/THIRD_PARTY_NOTICES.md" \
  --write "$output_dir/SPARKINFER_PROVENANCE.json"
(
  cd "$output_dir"
  sha256sum \
    THIRD_PARTY_NOTICES.md \
    SPARKINFER_PROVENANCE.json \
    SPARKINFER_LICENSE >SPARKINFER_SHA256SUMS
  sha256sum -c SPARKINFER_SHA256SUMS
  sha256sum \
    THIRD_PARTY_NOTICES.md \
    XGRAMMAR_PROVENANCE.json \
    XGRAMMAR_LICENSE >XGRAMMAR_SHA256SUMS
  sha256sum -c XGRAMMAR_SHA256SUMS
)
test -x "$output_dir/cuteafd"
test -s "$output_dir/libcuteafd_native.so"
test -s "$output_dir/libcuteafd_kernels.so"
# Audit the shipped AOT host code before image assembly: coordinator wrappers
# link into the base native library, shared baseline kernel DSO, EXL3 and FP8
# packages. The v4 pair is gated separately at runtime; the Rust daemon also has
# dispatched CRC routines.
if [[ "$role" == coordinator && "$(uname -m)" == x86_64 ]]; then
  python3 "$source_dir/scripts/build/check-host-isa.py" \
    "$output_dir/libcuteafd_native.so" "$output_dir/libcuteafd_kernels.so" "$output_dir/exl3" "$output_dir/fp8"
fi
# Always verify the real shipped libcuteafd_kernels.so: exact dynamic export set,
# RUNPATH, reversed-order dlopen/single-callback selftest, and Rust loader parity
# against PROGRAMS.json.
"$source_dir/scripts/build/verify-kernels-dso.sh" \
  --kernels "$output_dir/libcuteafd_kernels.so" \
  --native "$output_dir/libcuteafd_native.so" \
  --selftest "$build_root/native/cuteafd_kernels_dso_selftest" \
  --cuteafd "$output_dir/cuteafd" \
  --manifest "$output_dir/PROGRAMS.json"
test -s "$output_dir/V41_EXPERT_TP_AOT.json"
test -s "$output_dir/THIRD_PARTY_NOTICES.md"
test -s "$output_dir/SPARKINFER_PROVENANCE.json"
test -s "$output_dir/SPARKINFER_LICENSE"
test -s "$output_dir/SPARKINFER_SHA256SUMS"
test -s "$output_dir/XGRAMMAR_PROVENANCE.json"
test -s "$output_dir/XGRAMMAR_LICENSE"
test -s "$output_dir/XGRAMMAR_SHA256SUMS"
python3 "$source_dir/scripts/build/export-cache.py" stats "$CUTEAFD_EXPORT_CACHE_STATS"
