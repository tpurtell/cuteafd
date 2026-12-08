#!/usr/bin/env bash
# Coordinator release-export memory cap and derived job budget helper.
#
# CUTEAFD_EXPORT_MEMORY is an opt-in coordinator-only hard memory ceiling
# (--memory / --memory-swap in canonical integer bytes, no additional swap)
# paired with a conservative heuristic per-phase job throttle:
#   * Rust phase: serializes x86 host-ISA Cargo builds (CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1)
#     and sets CARGO_BUILD_JOBS.
#   * Native CMake/Ninja + Python AOT export phase: emits a single deduplicated
#     CMAKE_BUILD_PARALLEL_LEVEL honoring min(explicit CUTEAFD_RELEASE_NATIVE_BUILD_JOBS, derived)
#     and CUTEAFD_EXPORT_JOBS honoring min(explicit CUTEAFD_EXPORT_JOBS, derived),
#     with a per-build CUTEAFD_EXPORT_SLOT_DIR while preserving host-wide /export-slots.
#
# Unset / empty CUTEAFD_EXPORT_MEMORY changes nothing: zero extra docker flags,
# zero env overrides, and unchanged parallel dual-ISA Cargo builds.

_release_export_memory_py="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/release-export-memory.py"

release_export_memory_validate() {
  local value="${1:-}"
  [[ -z "$value" ]] && return 0
  python3 "$_release_export_memory_py" validate -- "$value"
}

release_export_memory_bytes() {
  local value="${1:-}"
  [[ -z "$value" ]] && return 0
  python3 "$_release_export_memory_py" bytes -- "$value"
}

release_export_memory_flags() {
  local value="${1:-}"
  [[ -z "$value" ]] && return 0
  python3 "$_release_export_memory_py" docker-memory-args -- "$value"
}

# Resolve the coordinator release-export memory plan into caller-visible variables
# and docker-run arrays. Checks parser exit status directly and fails closed (exit 2)
# on malformed, overflowing, or sub-minimum values.
#
# Usage: release_export_memory_resolve MEMORY_VALUE [EXPLICIT_NATIVE_JOBS] [EXPLICIT_EXPORT_JOBS]
release_export_memory_resolve() {
  local value="${1:-}"
  local explicit_native="${2:-}"
  local explicit_export="${3:-}"
  release_export_memory_cap_bytes=""
  release_export_memory_cap_mib=""
  release_export_memory_budget_mib=""
  release_export_memory_avail_cpus=""
  release_export_derived_cargo_jobs=""
  release_export_derived_cmake_jobs=""
  release_export_derived_export_jobs=""
  release_export_cargo_jobs=""
  release_export_cmake_jobs=""
  release_export_export_jobs=""
  release_export_memory_args=()
  release_export_jobs_env_args=()
  coordinator_native_build_env_args=()
  if [[ -z "$value" ]]; then
    if [[ -n "$explicit_native" ]]; then
      coordinator_native_build_env_args=(-e "CMAKE_BUILD_PARALLEL_LEVEL=$explicit_native")
    fi
    return 0
  fi

  local plan_line status=0
  plan_line="$(
    python3 "$_release_export_memory_py" plan \
      --native-jobs="$explicit_native" \
      --export-jobs="$explicit_export" \
      -- "$value"
  )" || status=$?
  (( status == 0 )) || return "$status"

  IFS=$'\t' read -r \
    release_export_memory_cap_bytes \
    release_export_memory_cap_mib \
    release_export_memory_budget_mib \
    release_export_memory_avail_cpus \
    release_export_derived_cargo_jobs \
    release_export_derived_cmake_jobs \
    release_export_derived_export_jobs \
    release_export_cargo_jobs \
    release_export_cmake_jobs \
    release_export_export_jobs <<<"$plan_line"

  release_export_memory_args=(
    --memory "$release_export_memory_cap_bytes"
    --memory-swap "$release_export_memory_cap_bytes"
  )
  coordinator_native_build_env_args=(
    -e "CMAKE_BUILD_PARALLEL_LEVEL=$release_export_cmake_jobs"
  )
  release_export_jobs_env_args=(
    -e "CARGO_BUILD_JOBS=$release_export_cargo_jobs"
    -e "CUTEAFD_EXPORT_JOBS=$release_export_export_jobs"
    -e "CUTEAFD_RELEASE_SERIALIZE_HOST_ISA=1"
  )
  return 0
}
