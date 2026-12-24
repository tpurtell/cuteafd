#!/usr/bin/env bash
# Shared by the build and wip.sh's host-side no-GPU-turn probe.
wip_needs_kernels_lib() {
  [[ -n "${CUTEAFD_PMUL_AOT_DIR:-}" || -n "${expert_families:-}" || "${v41_expert_aot:-OFF}" == ON \
     || "${v41_nvfp4_aot:-OFF}" == ON || "${exl3_aot:-OFF}" == ON \
     || "${exlr8_aot:-OFF}" == ON || "${ergo_aot:-OFF}" == ON || "${qwen4_moe_aot:-OFF}" == ON ]] && return 0
  if [[ "${role:-}" == coordinator ]]; then
    [[ "${CUTEAFD_WIP_DSV4_AOT:-OFF};${CUTEAFD_WIP_GLM_AOT:-OFF};${CUTEAFD_WIP_GLM54_AOT:-OFF};${CUTEAFD_WIP_MIMO_AOT:-OFF};${CUTEAFD_WIP_GLMF_AOT:-OFF};${CUTEAFD_WIP_QWEN4_AOT:-OFF};${CUTEAFD_WIP_QWEN_DENSE_AOT:-OFF};${CUTEAFD_WIP_STEP5_AOT:-OFF};${CUTEAFD_WIP_KIMIK3_AOT:-OFF};${CUTEAFD_WIP_MUSE_AOT:-OFF};${CUTEAFD_WIP_ML4_AOT:-OFF};${CUTEAFD_WIP_MINIMAX_AOT:-OFF};${CUTEAFD_WIP_INKLING2_AOT:-OFF};${CUTEAFD_WIP_INKLING2_MINI_AOT:-OFF};${CUTEAFD_WIP_HY4F_AOT:-OFF};${CUTEAFD_WIP_HY4_AOT:-OFF};${CUTEAFD_WIP_ERNIE55F_AOT:-OFF};${CUTEAFD_WIP_LFM3_AOT:-OFF};${CUTEAFD_WIP_NEMOCHONK_AOT:-OFF};${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF};${ling3_aot:-OFF}" == *ON* ]] && return 0
  fi
  return 1
}

wip_native_required_items() {
  local item family package
  for item in libcuteafd_native.so PROGRAMS.json V41_EXPERT_AOT.json V41_EXPERT_TP_AOT.json V41_FP8_AOT.json; do
    printf 'file %s\n' "$item"
  done
  ! wip_needs_kernels_lib || printf 'file %s\n' libcuteafd_kernels.so
  printf 'dir %s\n' lib-variants V41_EXPERT_WORKSPACES
  for item in "${host_isas[@]:1}"; do
    printf 'file lib-variants/%s/libcuteafd_native.so\n' "$item"
  done
  if [[ "$v41_coordinator_aot" == ON ]]; then
    for item in rtx_backbone rtx_tp2; do
      printf 'file V41_EXPERT_WORKSPACES/mxfp4_%s.json\n' "$item"
      [[ "$v41_nvfp4_aot" != ON ]] || printf 'file V41_EXPERT_WORKSPACES/nvfp4_%s.json\n' "$item"
    done
    printf 'file V41_EXPERT_WORKSPACES/mxfp4_dspark_tp2.json\n'
  fi
  local -a families
  IFS=';' read -ra families <<<"$expert_families"
  for family in "${families[@]}"; do
    case "$family" in
      *:exl3-k*)
        [[ "$exl3_aot" == ON ]] || continue
        [[ "$role" == coordinator && "$family" == ergo:exl3-* ]] && continue
        [[ "$role" == expert && "$family" == v41_dspark:exl3-* ]] && continue
        printf 'dir exl3\nfile exl3/exl3-%s-%s/manifest.json\n' "${family%%:*}" "${family#*:exl3-}"
        continue ;;
      *:fp8|nemochonk_nano:mxfp4|nemochonk_flash:mxfp4) package="fp8-${family%%:*}" ;;
      step5:bf16) package=fp8-step5-bf16-weights ;;
      step5:nvfp4) package=fp8-step5-nvfp4a4 ;;
      *:nvfp4|*:nvfp4a4) package="fp8-${family%%:*}-${family#*:}" ;;
      *) continue ;;
    esac
    printf 'dir fp8\nfile fp8/%s/manifest.json\n' "$package"
    if [[ "$role" == expert && "$family" == *:fp8 && ";$bf16_families;" == *";${family%%:*};"* ]]; then
      printf 'file fp8/%s-bf16/manifest.json\n' "$package"
    fi
    if [[ "$family" == *:nvfp4 && "$family" != step5:nvfp4 ]]; then
      printf 'file fp8/%sa4/manifest.json\n' "$package"
    fi
    if [[ "$role" == expert && "$family" == minimax:nvfp4a4 ]]; then
      printf 'file fp8/%s-nvfp4w/manifest.json\n' "$package"
    fi
    if [[ "$role" == coordinator && "$family" == qwen4:nvfp4* ]]; then
      printf 'file fp8/fp8-qwen4/manifest.json\n'
    fi
  done
  [[ -z "${ling3_spark_worlds:-}" ]] || printf 'dir ling3\n'
  [[ "$role" != coordinator || "${ling3_aot:-OFF}" != ON ]] || printf 'dir ling3\nfile ling3/rtx/kit.json\n'
  if [[ "${qwen4_moe_aot:-${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}}" == ON ]]; then
    printf 'dir qwen4moe\nfile qwen4moe/kit.json\n'
    if [[ "$role" == coordinator ]]; then
      printf 'file qwen4moe/roles/coordinator/role-receipt.json\nfile qwen4moe/core/core-receipt.json\n'
    else
      printf 'file qwen4moe/roles/spark/role-receipt.json\n'
    fi
  fi
}

wip_native_store_valid() {
  local entry="$1" required="$2" kind item
  [[ -f "$entry/COMPLETE" ]] || return 1
  if [[ ! -s "$required" ]]; then
    echo "WIP native cache: refusing $entry: missing required inventory $required" >&2
    return 1
  fi
  while read -r kind item; do
    if [[ ( "$kind" == file && -f "$entry/output/$item" ) || ( "$kind" == dir && -d "$entry/output/$item" ) ]]; then
      continue
    fi
    echo "WIP native cache: refusing $entry: missing required $kind $item" >&2
    return 1
  done <"$required"
  if ! (cd "$entry/output" && sha256sum --quiet --strict -c ../NATIVE_SHA256SUMS); then
    echo "WIP native cache: refusing $entry: native checksums failed" >&2
    return 1
  fi
}
