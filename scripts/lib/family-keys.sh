#!/usr/bin/env bash
# Per-family configuration-key registries: which KEY=VALUE launch keys each
# launch path actually reads. release/launch/run-family.sh sources this after
# scripts/lib/release-common.sh; scripts/tests/test_options_doc.py sources it
# directly to check docs/options.md against real accept/refuse behaviour.
# shellcheck shell=bash
# A configuration key this family's launch path never reads is a hard error.
# Unknown names already die at parse ("unknown configuration key"). The allowed
# set is static: the keys that path reads (get/key/cfg, or, for DeepSeek V4.1,
# the variables its loader and launch read). Empty values are not keys.
release_reject_unused_keys() {
  local family="$1"
  shift
  local -A allowed=()
  local key
  for key in "$@"; do allowed[$key]=1; done
  # Site build settings share the config file with launch; the launch path ignores them.
  for key in WIP_BUILD_SEED; do allowed[$key]=1; done
  local -a unused=()
  for key in "${!cfg_file[@]}"; do
    [[ -n "${allowed[$key]:-}" ]] || unused+=("$key")
  done
  ((${#unused[@]} == 0)) || release_die "unused configuration key: $(printf '%s\n' "${unused[@]}" | sort | paste -sd' ' -)"
}
# KV cache launch keys (docs/options.md "KV cache keys"), one line per kind of cache
# the family stores: `KEY DEFAULT [VALUE...]` in canonical spelling, default first. A
# line with only its default is a format the family's kernels fix: the key may spell
# it out, never change it. A key for a kind the family does not store is refused by
# name (release_reject_kv_kinds). The planner reads the same keys and values
# (rust/crates/cuteafd-daemon/src/commands/plan.rs `kv_cache_keys`). The GLM
# families' MLA records other than fp8 (and ML4's non-fp8 mtp_dspark ring), and the
# Kimi / Hy4 integer records (MLA, Kimi's MLA DFlash2 ring, Hy4-flash's SWA-512 ring),
# are accepted here; run-family.sh then checks them with the plan's Rust resolver before
# stopping any service. GLM 5.3 / ML4, GLM Flash, Kimi, Hy4, and Hy4-flash serve their records
# (the check still refuses GLM 5.3's FP8 attention weights, untested Kimi / Hy4 /
# Hy4-flash integer-KV regimes, and an image without the record's programs). Each has its own
# switch (cuteafd_core::K2_MLA_KV_SERVING for GLM 5.3 / ML4, GLM_FLASH_K2_MLA_KV_SERVING,
# KIMI_K2_MLA_KV_SERVING, HY4_K2_MLA_KV_SERVING, HY4_FLASH_K2_MLA_KV_SERVING).
family_kv_caches() {
  local family="$1" checkpoint_family="${2:-$1}"
  case "$family" in
    glm5)
      echo 'MLA_KV_CACHE fp8 bf16 i8 i8:i8 i4 i4:i8 i4m i4m:i8'
      # Mistral Large 4's bundled mtp_dspark is an MLA drafter with windowed rings (no i4).
      if [[ "$checkpoint_family" == mistral_large4 ]]; then echo 'DRAFT_KV_CACHE fp8 bf16 i8'; else echo 'DRAFT_KV_CACHE fp8 bf16'; fi
      ;;
    ernie55_flash) printf '%s\n' 'MLA_KV_CACHE i8 bf16 fp8 i8:i8 i4 i4:i8 i4m i4m:i8' 'DRAFT_KV_CACHE fp8' ;;
    # NoPE records: no RoPE storage to name.
    glm5_flash) printf '%s\n' 'MLA_KV_CACHE fp8 bf16 i8 i4 i4m' 'DRAFT_KV_CACHE fp8 bf16' ;;
    # The plan refuses BMS pages (i4m, i4m:i8) on two RTX, with decode graphs or with several prefill waves. The drafter's
    # ring is windowed (no i4).
    glm54) printf '%s\n' 'MLA_KV_CACHE fp8 bf16 i8 i8:i8 i4 i4:i8 i4m i4m:i8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    # Kimi's DRAFT_KV_CACHE names the block dSpark's GQA planes (fp8, bf16) or the MLA
    # DFlash2 drafters' windowed MLA records (also i8; no i4).
    kimi_k3) printf '%s\n' 'MLA_KV_CACHE fp8 bf16 i8 i8:i8 i4 i4:i8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    # i4m and i4m:i8 are the opt-in BMS pages (one RTX, or two with ContextSplit).
    hy4) echo 'MLA_KV_CACHE fp8 bf16 i8 i8:i8 i4 i4:i8 i4m i4m:i8' ;;
    # The SWA-512 ring is an MLA record of its own: integer launches default to i8/i8 (and
    # pair MLA_KV_CACHE=i8|i8:i8|i4|i4:i8 with SWA_KV_CACHE=i8; the ring's RoPE key follows
    # MLA_KV_CACHE); non-integer launches match (fp8/fp8 or bf16/bf16). The opt-in BMS pages
    # (i4m, i4m:i8; one RTX or ContextSplit on two) are DSA records only and pair with SWA_KV_CACHE=i8 likewise.
    hy4_flash) printf '%s\n' 'MLA_KV_CACHE i8 bf16 fp8 i8:i8 i4 i4:i8 i4m i4m:i8' 'SWA_KV_CACHE i8 bf16 fp8' ;;
    qwen4) echo 'GQA_KV_CACHE fp8 bf16 i8 i8:i4 i4 i4m i8:i4m' ;;
    qwen4_moe) printf '%s\n' 'GQA_KV_CACHE fp8 bf16 i8 i8:i4 i4 i4m i8:i4m i4mr' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    qwen3_5) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8 i8:i4 i4 i4m i8:i4m i4mr' 'DRAFT_KV_CACHE i8 bf16 fp8' ;;
    minimax_m3) printf '%s\n' 'GQA_KV_CACHE fp8 bf16 i8 i8:i4 i4 i4m i8:i4m i4mr' 'DRAFT_KV_CACHE bf16 fp8' ;;
    step5) printf '%s\n' 'GQA_KV_CACHE fp8 bf16 i8 i8:i4 i4 i4m i8:i4m' 'SWA_KV_CACHE fp8 bf16 i8' ;;
    ergo) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8' 'SWA_KV_CACHE i8 bf16 fp8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    muse_glimmer) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8 i8:i4 i4 i8:i4m i4m i8:i4mr i4mr' 'SWA_KV_CACHE i8 bf16 fp8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    muse_spark) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8 i8:i4 i4 i4m i8:i4m' 'SWA_KV_CACHE i8 bf16 fp8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    inkling2) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8 i8:i4 i4' 'SWA_KV_CACHE i8 bf16 fp8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    inkling2_mini) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8 i8:i4 i4 i4m i8:i4m' 'SWA_KV_CACHE i8 bf16 fp8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    mimo_v2) printf '%s\n' 'GQA_KV_CACHE i8 bf16 fp8 i8:i4 i4 i4m i8:i4m i8:i4mr' 'SWA_KV_CACHE i8 bf16 fp8' 'DRAFT_KV_CACHE i8 bf16 fp8' ;;
    # The drafter's rings are windowed MLA records (no i4).
    ling33) printf '%s\n' 'MLA_KV_CACHE fp8 bf16 i8 i8:i8 i4 i4:i8 i4m i4m:i8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    # The rings of the DFlash2 drafter are windowed planes (no i4).
    lfm3) printf '%s\n' 'GQA_KV_CACHE fp8 bf16 i8 i8:i4 i4 i4m i8:i4m' 'SWA_KV_CACHE fp8 bf16 i8' 'DRAFT_KV_CACHE fp8 bf16 i8' ;;
    nemochonk) printf '%s\n' 'GQA_KV_CACHE fp8 bf16 i8 i8:i4 i4' 'DRAFT_KV_CACHE bf16 fp8 i8' ;;
  esac
}
# MLA records with no RoPE key (NoPE): MLA_KV_CACHE names no RoPE component.
family_kv_mla_nope() { [[ "$1" == glm5_flash ]]; }
_kv_cache_kind() {
  case "$1" in
    MLA_KV_CACHE) echo MLA ;;
    GQA_KV_CACHE) echo full-attention GQA ;;
    SWA_KV_CACHE) echo sliding-window ;;
    DRAFT_KV_CACHE) echo selectable drafter ;;
  esac
}
# A KV cache key for a kind of cache the family does not store dies naming the family
# and the keys it has.
release_reject_kv_kinds() {
  local family="$1" checkpoint_family="${2:-$1}" key keys
  keys="$(family_kv_caches "$family" "$checkpoint_family" | cut -d' ' -f1 | paste -sd' ' -)"
  for key in MLA_KV_CACHE GQA_KV_CACHE SWA_KV_CACHE DRAFT_KV_CACHE; do
    [[ -n "${cfg_file[$key]:-}" && " $keys " != *" $key "* ]] || continue
    release_die "$key does not apply to $family: it has no $(_kv_cache_kind "$key") cache this key selects (its KV cache keys: $(sed 's/ /, /g' <<<"${keys:-none}"))"
  done
}
# Set VAR to this launch's canonical value of the family's KV cache KEY (`fp8:bf16` is
# `fp8`, `i8:i8` is `i8`): its default when unset; a value the family does not store
# today dies. Reads `family`, `checkpoint_family` and the launch config (`get`).
release_kv_cache() {
  local -n _release_kv_value="$1"
  local key="$2" line default values value
  # Consume the registry output fully: grep -m1 can close the pipe while
  # the producer is writing later keys, making pipefail reject a valid key.
  line="$(family_kv_caches "$family" "${checkpoint_family:-$family}" | grep "^$key ")" ||
    release_die "$key does not apply to $family: it has no $(_kv_cache_kind "$key") cache this key selects"
  read -r _ default values <<<"$line"
  value="$(get "$key" "$default")"
  case "$key" in
    MLA_KV_CACHE)
      if [[ "$value" == *:* && "${value#*:}" != bf16 ]] && family_kv_mla_nope "$family"; then
        release_die "$key=$value: $family MLA records have no RoPE key (NoPE); name the latent alone"
      fi
      [[ "$value" != *:bf16 ]] || value="${value%:bf16}"
      ;;
    GQA_KV_CACHE) [[ "$value" != *:* || "${value%%:*}" != "${value#*:}" ]] || value="${value%%:*}" ;;
  esac
  # Exactly one allowed token: a value with spaces is never a member, even if each word is.
  local allowed
  for allowed in $default $values; do
    if [[ "$value" == "$allowed" ]]; then
      _release_kv_value="$value"
      return
    fi
  done
  if [[ "$key" == SWA_KV_CACHE && "$value" == i4 && ( "$family" == step5 || "$family" == muse_spark || "$family" == lfm3 ) ]]; then
    release_die "$key=$value is not a $family windowed KV cache format (supported: fp8, bf16, i8)"
  fi
  release_die "$key=$(get "$key") is not a $family KV cache format (supported: $(sed 's/ /, /g' <<<"$default${values:+ $values}"))"
}
_spark_slot_keys() {
  local rank suffix
  for rank in 0 1 2 3 4 5 6 7; do
    for suffix in "$@"; do printf 'SPARK_%s_%s\n' "$rank" "$suffix"; done
  done
}
# Families whose planner and serve CLI support opt-in #1520 partial/online RTX expert
# cache swapping (`EXPERT_SWAP_BOUNDARY=off|static|on`; matches Rust
# `EXPERT_SWAP_BOUNDARY_FAMILIES` in `cuteafd-loader-plan/src/plan/mod.rs`).
EXPERT_SWAP_BOUNDARY_FAMILIES=(glm5_flash glm54 hy4_flash nemochonk ling33 qwen4_moe deepseek_v41)
family_supports_expert_swap_boundary() {
  local family
  for family in "${EXPERT_SWAP_BOUNDARY_FAMILIES[@]}"; do
    [[ "$family" != "$1" ]] || return 0
  done
  return 1
}
# Of those, the families that can split the prefill of partly cached layers (`EXPERT_PREFILL_ON_CARD`; matches Rust
# `EXPERT_PREFILL_ON_CARD_FAMILIES`).
EXPERT_PREFILL_ON_CARD_FAMILIES=(nemochonk ling33 glm54)
family_supports_expert_prefill_on_card() {
  [[ " ${EXPERT_PREFILL_ON_CARD_FAMILIES[*]} " == *" $1 "* ]]
}
# Keys every non-V4.1 launch path reads, plus the keys only that family reads.
# WIP_INSTANCE and WIP_ROOT are the shared `--wip` slot staging root (the
# start_coordinator block below passes both to every rank's staging script).
_family_allowed_keys() {
  local checkpoint_family="${2:-$1}" registry_dir
  registry_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
  printf '%s\n' CORE_VIEW FP8_PREFILL ATTENTION_PRECISION GRAPH_PREWARM GRAPH_DONOR_ALWAYS GRAPH_DONOR_COLD_LAG
  family_kv_caches "$1" "$checkpoint_family" | cut -d' ' -f1
  [[ -z "$(family_prefix_points "$1")" ]] || echo PREFIX_POINT_BOUNDARIES
  ! family_supports_expert_swap_boundary "$1" || echo EXPERT_SWAP_BOUNDARY
  ! family_supports_expert_prefill_on_card "$1" || echo EXPERT_PREFILL_ON_CARD
  cat <<'EOF'
VISION
AUDIO
MEDIA_FEATURES_DIR
AUDIO_FEATURES_DIR
GPU_MEMORY_CAP
SPARK_MEMORY_CAP
GPU_RESERVE
SPARK_RESERVE
SPARK_CARVEOUT
FAMILY_RESERVE
MEMORY_PADDING
GRAPH_DISABLE_LOW_MEM
GRAPH_NODE_PADDING
KV_TARGET_TOKENS
KV_MIN_TOKENS
KV_MAX_TOKENS
MAPPED_SCALE_PRELOAD_GIB
INSTANCE
MODEL_ID
MODEL_REVISION
FAMILY
SPARK_COUNT
SPARK_HOSTS
EXPERT_BACKEND
COORDINATOR_DOCKER_INFERENCE
COORDINATOR_DOCKER_DEV
WIP_INSTANCE
WIP_ROOT
SPECULATOR
DRAFT_LENGTH
DRAFT_POLICY
EMBEDDING
COORDINATOR_GPUS
CONCURRENCY
DECODE_GRAPHS
DECODE_GRAPH_BUCKETS
DECODE_LANES
DECODE_ROWS
DECODE_SHARE
SERVED_MODEL_ID
ADDR
RTX_GPUS
COORDINATOR_SPLIT
POOL_TOKENS
PREFIX_CACHE_ENTRIES
PREFIX_CACHE_MARK_MIB
HOST_CACHE_BYTES
HOST_CACHE_PLACEMENT
KV_TIER
MAX_OUTPUT_TOKENS
KV_DECODE_RESERVE_CHUNK
KV_RESERVE_DRAIN_BUFFER
KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS
LOOP_ABORT_RUN
LOOP_ABORT_COPIES
LOOP_FAST_SPAN
LOOP_FAST_COPIES
THERMAL
API_KEY_FILE
ENABLE_BENCH
CONSOLE_ASSETS
USAGE
GATEWAY
SIDECAR_DEVICE
SIDECAR_LFM3
SIDECAR_LFM3_REVISION
SIDECAR_LFM3_SPECULATOR
SIDECAR_LFM3_POOL_TOKENS
SIDECAR_LFM3_MAX_CONCURRENT
SIDECAR_LFM3_PREFILL_CHUNK
SIDECAR_LFM3_GPU
SIDECAR_LFM3_ALIAS
SIDECAR_ASR
SIDECAR_ASR_REVISION
SIDECAR_ASR_POOL_TOKENS
SIDECAR_ASR_MAX_NEW_TOKENS
SIDECAR_ASR_GPU
SIDECAR_ASR_ALIAS
SIDECAR_TTS
SIDECAR_TTS_REVISION
SIDECAR_TTS_GPU
SIDECAR_TTS_DEFAULT_VOICE
SIDECAR_TTS_ALIAS
ELASTIC_VMM
ELASTIC_VMM_SLAB_MIB
SIDECAR_PREFIX_FLOOR
SIDECAR_STAGE_TIMEOUT_MS
ELASTIC_VMM_MIN_DWELL_MS
ELASTIC_VMM_IDLE_EVICT_MS
EOF
  if [[ "$1" == qwen3_5 ]]; then
    cat <<'EOF'
ATTENTION_PLACEMENT
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
GRAPH_TRACE
MAX_CONTEXT_TOKENS
PREFILL_PACKING
SPECULATOR_DEPTH
SPECULATOR_MODEL_ID
SPECULATOR_MODEL_REVISION
PROBE_DUMP_ROOT
SPECULATION_TRACE
PROFILE
PROFILE_DIR
PROFILE_NCU_KERNEL
PROFILE_NCU_COUNT
PROFILE_NCU_SET
PROFILE_NCU_SKIP
PROFILE_NSYS_GPU_METRICS
PROFILE_NSYS_CPU
PROFILE_NSYS_GRAPH_TRACE
PROFILE_NSYS_ROOT
TARGET_HEAD
HOST_WAIT
IDLE_PARK_SECONDS
HOST_ISA
EOF
    # Inventory hosts are accepted but never contacted by this RTX-only family.
    _spark_slot_keys HOST LANE_A
    return
  fi
  if [[ "$1" == lfm3 || "$1" == muse_glimmer ]]; then
    [[ "$1" != muse_glimmer ]] || printf '%s\n' VISION_REPLICAS MEDIA_CACHE_BYTES EXL3_PREFILL EXL3_DECODE TP2_DFLASH SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATION_TRACE EXPERT_PORT SPARK_EXPERT_DOCKER_DEV SPARK_EXPERT_DOCKER_INFERENCE
    # The official DFlash2 drafter of LFM3 (the default on one RTX).
    [[ "$1" != lfm3 ]] || printf '%s\n' SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATOR_FP8 SPECULATION_TRACE PREFIX_DRAFT
    cat <<'EOF'
ATTENTION_PLACEMENT
CONSOLE_TEXT
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
GRAPH_TRACE
MAX_CONTEXT_TOKENS
PREFILL_PACKING
PREFILL_ROWS
PREFILL_WAVES
PROBE_DUMP_ROOT
PROFILE
PROFILE_DIR
PROFILE_NCU_KERNEL
PROFILE_NCU_COUNT
PROFILE_NCU_SET
PROFILE_NCU_SKIP
PROFILE_NSYS_GPU_METRICS
PROFILE_NSYS_CPU
PROFILE_NSYS_GRAPH_TRACE
PROFILE_NSYS_ROOT
TARGET_HEAD
HOST_WAIT
IDLE_PARK_SECONDS
HOST_ISA
EOF
    # Both accept inventory from shared site configs. LFM3 remains RTX-only.
    # Glimmer can launch one explicitly selected encoder-only worker.
    _spark_slot_keys HOST LANE_A
    return
  fi
  if [[ "$1" == deepseek_v4 || "$1" == mimo_v2 || "$1" == glm5 || "$1" == kimi_k3 || "$1" == minimax_m3 || "$1" == hy4_flash || "$1" == hy4 || "$1" == glm54 || "$1" == ling33 ]]; then
    printf '%s\n' EXPERT_USAGE
  fi
  # Kimi K3, Step-5 and Muse Spark (WIP slots only): the shared serve contract
  # and Spark workers, no media or family modes yet; Step-5 takes an opt-in
  # MTP depth, Muse a DFlash2 drafter and its partial-reply format.
  if [[ "$1" == kimi_k3 || "$1" == step5 || "$1" == muse_spark || "$1" == minimax_m3 || "$1" == inkling2 || "$1" == inkling2_mini || "$1" == hy4_flash || "$1" == hy4 || "$1" == ernie55_flash || "$1" == ergo || "$1" == ling33 || "$1" == nemochonk || "$1" == glm54 ]]; then
    cat <<'EOF'
ATTENTION_PLACEMENT
SPARK_EXPERT_DOCKER_INFERENCE
SPARK_EXPERT_DOCKER_DEV
EXPERT_PORT
MAX_CONTEXT_TOKENS
RDMA_BOND_BALANCE
HOST_ISA
PROBE_DUMP_ROOT
TARGET_HEAD
SPARK_INTAKE
SPARK_PREFILL_REPLY_FORMAT
SPARK_DECODE_REPLY_FORMAT
SPARK_REPLY_TRANSFORM
HOST_WAIT
IDLE_PARK_SECONDS
CONSOLE_TEXT
ATTENTION_PLAN_ROWS
PROFILE
PROFILE_DIR
PROFILE_NCU_KERNEL
PROFILE_NCU_COUNT
PROFILE_NCU_SET
PROFILE_NCU_SKIP
PROFILE_NSYS_GPU_METRICS
PROFILE_NSYS_CPU
PROFILE_NSYS_GRAPH_TRACE
PROFILE_NSYS_ROOT
PROFILE_EXPERT_INPUT_SAMPLE
PROFILE_EXPERT_ROUTE_WEIGHTS
PROFILE_SPARK
PROFILE_SPARK_RANKS
PROFILE_SPARK_NCU_KERNEL
PROFILE_SPARK_NCU_COUNT
PROFILE_SPARK_NCU_SET
PROFILE_SPARK_NCU_SKIP
PROFILE_SPARK_NSYS_GPU_METRICS
EOF
    [[ "$1" != kimi_k3 ]] || printf '%s\n' DRAFT_CONTEXT_WINDOW SPECULATION_TRACE SPECULATOR_FP8 TP2_DFLASH RTX_EXPERT_LAYERS SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE
    [[ "$1" != step5 ]] || printf '%s\n' SPECULATION_TRACE GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE SPECULATOR_DEPTH RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING
    [[ "$1" != muse_spark ]] || printf '%s\n' TP2_DFLASH RTX_EXPERT_LAYERS SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATION_TRACE PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING EXPERT_PARTIAL_BF16_MAX_ROWS
    [[ "$1" != muse_spark ]] || printf '%s\n' VISION_REPLICAS MEDIA_CACHE_BYTES GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE
    [[ "$1" != minimax_m3 ]] || printf '%s\n' RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE SPECULATION_TRACE
    [[ "$1" != inkling2 && "$1" != inkling2_mini && "$1" != step5 && "$1" != kimi_k3 && "$1" != minimax_m3 && "$1" != hy4_flash && "$1" != hy4 && "$1" != nemochonk ]] || printf '%s\n' VISION_REPLICAS MEDIA_CACHE_BYTES
    [[ "$1" != inkling2 ]] || printf '%s\n' SPECULATION_TRACE DRAFT_POLICY SPECULATOR_FP8 RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE
    [[ "$1" != inkling2_mini ]] || printf '%s\n' SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATION_TRACE DRAFT_POLICY PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE
    [[ "$1" != hy4_flash ]] || printf '%s\n' EXL3_PREFILL EXL3_DECODE TP2_DFLASH SPECULATION_TRACE RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE L2_PREFETCH ENGRAM_PLACEMENT ENGRAM_WARM ENGRAM_MODEL_ID ENGRAM_MODEL_REVISION
    [[ "$1" != hy4 ]] || printf '%s\n' TP2_DFLASH SPECULATION_TRACE RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE L2_PREFETCH
    [[ "$1" != ernie55_flash ]] || printf '%s\n' TP2_DFLASH RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_SPAN_ROWS PREFILL_PACKING PREFIX_PARTIAL GPU_GRAPH_RESERVE GRAPH_TRACE SPECULATION_TRACE
    [[ "$1" != ergo ]] || printf '%s\n' ERGO_EXPERT_ACTIVATIONS ERGO_EXPERT_INPUT ERGO_SPARK_EXL3 SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATOR_FP8 RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_SPAN_ROWS PREFILL_PACKING PREFIX_PARTIAL GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE SPECULATION_TRACE
    [[ "$1" != ling33 ]] || printf '%s\n' EXL3_PREFILL EXL3_DECODE FITQ2_NATIVE_NON128 SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATION_TRACE RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_SPAN_ROWS PREFILL_PACKING PREFIX_PARTIAL GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE VISION_REPLICAS MEDIA_CACHE_BYTES

    [[ "$1" != nemochonk ]] || printf '%s\n' EXL3_PREFILL EXL3_DECODE SPECULATOR_DEPTH RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_PACKING PREFIX_PARTIAL GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP GRAPH_TRACE SPECULATION_TRACE
    [[ "$1" != glm54 ]] || printf '%s\n' EXL3_PREFILL EXL3_DECODE FITQ2_NATIVE_NON128 SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION SPECULATOR_FP8 DRAFT_CONTEXT_SLOTS DRAFT_SEQUENCES SPECULATION_TRACE RTX_EXPERT_LAYERS PREFILL_ROWS PREFILL_WAVES PREFILL_SPAN_ROWS PREFILL_PACKING VISION_REPLICAS MEDIA_CACHE_BYTES VIDEO_BURST GRAPH_TRACE
    _spark_slot_keys HOST LANE_A
    return
  fi
  [[ "$1" == mimo_v2 || "$1" == glm5 || "$1" == qwen4_moe ]] || printf '%s\n' PREFILL_BATCH_TOKENS
  [[ "$1" == glm5 || "$1" == qwen4_moe ]] || printf '%s\n' CHAT_TEMPLATE_FROM EXPERT_INPUT
  cat <<'EOF'
VISION_REPLICAS
RDMA_BOND_BALANCE
HOST_ISA
ATTENTION_PLACEMENT
SPARK_EXPERT_DOCKER_INFERENCE
SPARK_EXPERT_DOCKER_DEV
EXPERT_PORT
MAX_CONTEXT_TOKENS
RTX_EXPERT_LAYERS
PROBE_DUMP_ROOT
SPECULATION_TRACE
TARGET_HEAD
SPARK_INTAKE
SPARK_PREFILL_REPLY_FORMAT
SPARK_DECODE_REPLY_FORMAT
SPARK_REPLY_TRANSFORM
HOST_WAIT
IDLE_PARK_SECONDS
CONSOLE_TEXT
ATTENTION_PLAN_ROWS
PROFILE
PROFILE_DIR
PROFILE_NCU_KERNEL
PROFILE_NCU_COUNT
PROFILE_NCU_SET
PROFILE_NCU_SKIP
PROFILE_NSYS_GPU_METRICS
PROFILE_NSYS_CPU
PROFILE_NSYS_GRAPH_TRACE
PROFILE_NSYS_ROOT
PROFILE_EXPERT_INPUT_SAMPLE
PROFILE_EXPERT_ROUTE_WEIGHTS
PROFILE_SPARK
PROFILE_SPARK_RANKS
PROFILE_SPARK_NCU_KERNEL
PROFILE_SPARK_NCU_COUNT
PROFILE_SPARK_NCU_SET
PROFILE_SPARK_NCU_SKIP
PROFILE_SPARK_NSYS_GPU_METRICS
EOF
  _spark_slot_keys HOST LANE_A
  # MC-FITQ checkpoints: GLM Flash (#465; dense + routed prefill precision, #491) and
  # Qwen4 MoE (#610; routed prefill precision).
  [[ "$1" != glm5_flash && "$1" != qwen4_moe ]] || printf '%s\n' EXL3_PREFILL EXL3_DECODE
  [[ "$1" != glm5 && "$1" != mimo_v2 && "$1" != kimi_k3 && "$1" != glm5_flash ]] || printf '%s\n' TP2_DFLASH
  case "$1" in
    deepseek_v4)
      cat <<'EOF'
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
GRAPH_TRACE
TP2_DSPARK_EXPERTS
PREFILL_PACKING
PREFILL_ROWS
PREFILL_WAVES
PREFILL_SPAN_ROWS
RTX_EXPERT_PEER
EOF
      ;;
    glm5)
      cat <<'EOF'
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
SPARK_GRAPH_RESERVE
GRAPH_TRACE
EXPERT_USAGE
HTTP_QUEUE_DEPTH
HTTP_QUEUE_WAIT_MS
MEDIA_CACHE_BYTES
PREFILL_PACKING
PREFILL_ROWS
PREFILL_WAVES
PREFILL_SPAN_ROWS
L2_PREFETCH
FP8_SCALES
SPECULATOR_FP8
DRAFT_CONTEXT_SLOTS
DRAFT_SEQUENCES
SPECULATOR_MODEL_ID
SPECULATOR_MODEL_REVISION
EOF
      ;;
    glm5_flash)
      cat <<'EOF'
CUDA_MODULE_LOADING
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
SPARK_GRAPH_RESERVE
GRAPH_TRACE
L2_PREFETCH
FP8_SCALES
SPECULATOR_FP8
DRAFT_CONTEXT_SLOTS
DRAFT_SEQUENCES
SPECULATOR_MODEL_ID
SPECULATOR_MODEL_REVISION
MEDIA_CACHE_BYTES
PREFIX_DRAFT
GLM5_FLASH_KDA_FP8
GLM5_FLASH_KDA_SPLIT
GLM5_FLASH_INDEX_CACHE
PREFILL_WAVES
PREFILL_ROWS
PREFILL_SPAN_ROWS
GLM5_FLASH_FP8_HEAD
GLM5_FLASH_DRAFT_LINEAR
GLM5_FLASH_TARGET_HEAD
GLM5_FLASH_EXL3_WORKER_PATH
GLM5_FLASH_EXL3_ROUTE_DUMP
GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS
GLM5_FLASH_KDA_STATE
GLM5_FLASH_EXL3_SCHEDULE
GLM5_FLASH_PREFIX_MARKS
GLM5_FLASH_REPLAY_RECORDS
PREFILL_PACKING
EOF
      ;;
    mimo_v2)
      cat <<'EOF'
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
SPARK_GRAPH_RESERVE
GRAPH_TRACE
MIMO_WEIGHT_POLICY
MIMO_FP8_HEAD
MIMO_FP8_O_PROJ
SPECULATOR_MODEL_ID
SPECULATOR_MODEL_REVISION
SPECULATOR_DEPTH
MEDIA_CACHE_BYTES
HTTP_QUEUE_DEPTH
HTTP_QUEUE_WAIT_MS
PREFIX_DRAFT
PREFILL_PACKING
PREFILL_ROWS
PREFILL_WAVES
PREFIX_PARTIAL
RTX_EXPERT_PEER
L2_PREFETCH
FP8_SCALES
DRAFT_CONTEXT_SLOTS
DRAFT_SEQUENCES
SPECULATOR_FP8
EOF
      ;;
    qwen4)
      cat <<'EOF'
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
SPARK_GRAPH_RESERVE
GRAPH_TRACE
PREFILL_PACKING
QWEN_FP8_DECODE
QWEN_FP8_HEAD
PREFILL_ROWS
PREFILL_WAVES
SPECULATOR_DEPTH
MEDIA_CACHE_BYTES
L2_PREFETCH
FP8_SCALES
ENGRAM_PLACEMENT
ENGRAM_WARM
EOF
      ;;
    qwen4_moe)
      cat <<'EOF'
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
SPARK_GRAPH_RESERVE
GRAPH_TRACE
PREFILL_PACKING
PREFILL_ROWS
PREFILL_WAVES
SPECULATOR_DEPTH
SPECULATOR_MODEL_ID
SPECULATOR_MODEL_REVISION
PREFIX_DRAFT
MEDIA_CACHE_BYTES
L2_PREFETCH
FP8_SCALES
ENGRAM_PLACEMENT
ENGRAM_WARM
EOF
      ;;
  esac
}
# PREFIX_POINT_BOUNDARIES when it is unset, for the families that accept it.
#   N: a snapshot in front of each of the last N messages, plus the one in front of the first user message
#   auto: the server's own default: the one in front of the first user message, on GLM-5.4 also one in front of the answer
#   0: neither; for families where that snapshot has not run on hardware yet
family_prefix_points() {
  case "$1" in
    # Qwen templates can remove old thinking; retain the exact frontier before
    # the generation message, not an approximate reconstruction of that state.
    qwen3_5|qwen4) echo 1 ;;
    hy4_flash|glm5_flash|mimo_v2|glm5|glm54|qwen4_moe|muse_glimmer|nemochonk|ernie55_flash|step5|kimi_k3) echo auto ;;
    muse_spark|inkling2|inkling2_mini|minimax_m3|lfm3|hy4|deepseek_v4|deepseek_v41|ergo|ling33) echo 0 ;;
  esac
}
# Each shared-executor port opts in here after its serve CLI accepts the shape.
family_prefill_mode() {
  case "$1" in
    step5|kimi_k3|muse_spark|minimax_m3|inkling2|inkling2_mini|hy4_flash|hy4|qwen4|qwen4_moe|deepseek_v4|deepseek_v41|lfm3|muse_glimmer|nemochonk) echo units ;;
    glm5|glm5_flash|glm54|ling33|mimo_v2|ernie55_flash|ergo) echo units-span ;;
    *) echo legacy ;;
  esac
}
# Families that have cleared bitwise spec==decode + ABBA qualification for
# zero-waste `*d_live_rows` bucketed decode/verify graphs (#300): unset/auto
# defaults to ON when *_live programs/ABI and thresholds align (glm5_flash #299,
# minimax_m3 #321, deepseek_v4 #317, deepseek_v41 #383, glm5 [GLM 5.3 + ML4] #315,
# step5 #319, mimo_v2 [V2.6 Pro] #312, qwen4/qwen4_moe #313, kimi_k3 [Kimi K3 / K3.1] #316, ernie55_flash #314,
# hy4 #648, muse_spark #649, ergo #651, inkling2 #650, muse_glimmer #1085).
# The single launcher list: docs/options.md's DECODE_GRAPH_BUCKETS matrix row and
# the daemon's serve commands (commands/family.rs) are tested against it.
DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES=(glm5_flash minimax_m3 deepseek_v4 deepseek_v41 glm5 step5 mimo_v2 qwen4 qwen4_moe kimi_k3 ernie55_flash hy4 muse_spark ergo inkling2 muse_glimmer)
# Wired families under qualification (lfm3, hy4_flash #648, inkling2_mini
# #650: slower at C1): `on` captures bucketed
# decode graphs, auto and off keep the fixed/exact ladder outside a measured profile.
DECODE_GRAPH_BUCKET_WIRED_FAMILIES=(lfm3 hy4_flash inkling2_mini)
# Families whose decode graphs are section graphs recorded per row bucket and nothing else
# (glm54 #1212, ling33 #1399): auto and on say what they do, off is refused, and their
# serve command has no switch to forward to.
DECODE_GRAPH_BUCKET_ONLY_FAMILIES=(glm54 ling33)
family_has_only_decode_graph_buckets() {
  local family
  for family in "${DECODE_GRAPH_BUCKET_ONLY_FAMILIES[@]}"; do
    [[ "$family" != "$1" ]] || return 0
  done
  return 1
}
family_supports_decode_graph_buckets() {
  local family
  for family in "${DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES[@]}"; do
    [[ "$family" != "$1" ]] || return 0
  done
  return 1
}
# Families whose serve CLI resolves DECODE_GRAPH_BUCKETS: the qualified and
# wired families. Explicit values are forwarded. The bucket-only families
# accept unset/auto/on and refuse `off`; every other family accepts
# unset/auto/off (staying on exact-row graphs) and fails closed on `on`, here
# and in its serve command.
family_wires_decode_graph_buckets() {
  local family
  for family in "${DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES[@]}" "${DECODE_GRAPH_BUCKET_WIRED_FAMILIES[@]}"; do
    [[ "$family" != "$1" ]] || return 0
  done
  return 1
}
release_check_decode_graph_buckets() {
  local family="$1" decode_graphs="$2" value="$3"
  [[ -n "$value" ]] || return 0
  case "$value" in
    on)
      [[ "$decode_graphs" == on ]] || release_die "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on"
      if ! family_wires_decode_graph_buckets "$family" && ! family_has_only_decode_graph_buckets "$family"; then
        local qualified wired
        printf -v qualified '%s, ' "${DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES[@]}"
        printf -v wired '%s, ' "${DECODE_GRAPH_BUCKET_WIRED_FAMILIES[@]}"
        release_die "DECODE_GRAPH_BUCKETS=on is not yet qualified for $family (qualified: ${qualified%, }; wired: ${wired%, }); use auto or off"
      fi
      ;;
    off)
      if [[ "$decode_graphs" == on ]] && family_has_only_decode_graph_buckets "$family"; then
        release_die "DECODE_GRAPH_BUCKETS=off: $family records its decode graphs per row bucket and has no exact-row graphs; use auto or on, or DECODE_GRAPHS=off"
      fi
      ;;
    auto) ;;
    *) release_die "DECODE_GRAPH_BUCKETS must be auto, on, or off" ;;
  esac
}
release_prefill_shape() {
  local deployment="$1" family="$2" mode
  mode="$(family_prefill_mode "$family")"
  PREFILL_ROWS="$(jq -er '.prefill_unit_rows | select(type == "number" and . > 0)' <<<"$deployment")" ||
    release_die "the $family deployment plan names no prefill unit rows"
  PREFILL_WAVES="$(jq -er '.prefill_waves | select(type == "number" and . > 0)' <<<"$deployment")" ||
    release_die "the $family deployment plan names no prefill waves"
  if [[ "$mode" == units-span ]]; then
    PREFILL_SPAN_ROWS="$(jq -er '.prefill_span_rows | select(type == "number" and . > 0)' <<<"$deployment")" ||
      release_die "the $family deployment plan names no prefill span rows"
    echo "Resolved prefill: PREFILL_ROWS=$PREFILL_ROWS PREFILL_WAVES=$PREFILL_WAVES PREFILL_SPAN_ROWS=$PREFILL_SPAN_ROWS"
  elif [[ "$mode" == units ]]; then
    echo "Resolved prefill: PREFILL_ROWS=$PREFILL_ROWS PREFILL_WAVES=$PREFILL_WAVES"
  fi
}
# WIP bypasses artifact readiness, never the planner's deployment guards.
release_validate_deployment() {
  local plan="$1" family="$2" card_summary=""
  if ! jq -e --arg family "$family" --arg wip "$wip_slot" \
    '.version == 1 and .family == $family and .launch.family == $family and .spark_admission == "coordinator_authoritative" and (.executable == true or ($wip != "" and .wip_launchable == true))' <<<"$plan" >/dev/null; then
    card_summary="$(jq -r '.report.card_memory_sample // empty' <<<"$plan" 2>/dev/null || true)"
    [[ -z "$card_summary" ]] || echo "card memory: $card_summary" >&2
    jq -r '.report.hints[]?' <<<"$plan" >&2 || true
    release_die "invalid deployment specification"
  fi
}
# Generic serve families whose Rust CLI accepts `--engram-peers` and wires
# coordinator Remote Engram admission (qwen4, qwen4_moe, hy4_flash).
# DeepSeek V4.1 uses its own launch path and never emits `--engram-peers`.
ENGRAM_PEERS_SUPPORTED_FAMILIES=(qwen4 qwen4_moe hy4_flash)
family_supports_engram_peers() {
  local family
  for family in ${ENGRAM_PEERS_SUPPORTED_FAMILIES[@]+"${ENGRAM_PEERS_SUPPORTED_FAMILIES[@]}"}; do
    [[ "$family" != "$1" ]] || return 0
  done
  return 1
}
# Physical ranks can own Remote Engram tables or media without joining the expert transport world.
release_deployment_spark_roles() {
  local deployment="$1" inventory="$2"
  spark_expert_world="$(jq -er '.spark_expert_world | select(type == "number" and . >= 0 and . <= 8 and . == floor)' <<<"$deployment")" ||
    release_die "the deployment plan names no Spark expert world"
  jq -e --argjson inventory "$inventory" '
    .spark_ranks as $n | .spark_expert_world as $world |
    ([.spark_roles[] | select(.engram == true)] | length) as $engram_world |
    (.spark_roles | length) == $n and
    ([.spark_roles[].rank] | length == (unique | length)) and
    all(.spark_roles[];
      (.rank | type) == "number" and .rank == (.rank | floor) and
      .rank >= 0 and .rank < $inventory and
      (.experts or .engram or .encoder or .audio_encoder or .drafter or ((.sidecars // []) | length > 0))) and
    ([.spark_roles[] | select(.experts == true) | .rank] == [range($world)]) and
    ([.spark_roles[] | select(.engram == true) | .rank] == [range($engram_world)]) and
    ($world == 0 or $engram_world == 0 or $engram_world == $world) and
    all(.spark_roles[]; (.experts | type) == "boolean") and
    all(.spark_roles[]; (.engram == null or (.engram | type) == "boolean"))' <<<"$deployment" >/dev/null ||
    release_die "the deployment plan has inconsistent Spark roles"
  mapfile -t spark_worker_ranks < <(jq -r '.spark_roles[] | select(.experts or .engram or .encoder or .audio_encoder or .drafter or ((.sidecars // []) | length > 0)) | .rank' <<<"$deployment")
  mapfile -t spark_expert_ranks < <(jq -r '.spark_roles[] | select(.experts) | .rank' <<<"$deployment")
  mapfile -t spark_engram_ranks < <(jq -r '.spark_roles[] | select(.engram == true) | .rank' <<<"$deployment")
  spark_engram_world="${#spark_engram_ranks[@]}"
  spark_transport_world="$spark_expert_world"
  ((spark_transport_world > 0)) || spark_transport_world="$spark_engram_world"
  mapfile -t spark_vision_ranks < <(jq -r '.spark_roles[] | select(.encoder) | .rank' <<<"$deployment")
  mapfile -t spark_audio_ranks < <(jq -r '.spark_roles[] | select(.audio_encoder) | .rank' <<<"$deployment")
  mapfile -t spark_sidecar_ranks < <(jq -r '.spark_roles[] | select(((.sidecars // []) | length) > 0) | .rank' <<<"$deployment")
  jq -e 'all(.spark_roles[]; .drafter == null)' <<<"$deployment" >/dev/null ||
    release_die "unsupported Spark drafter role: no standalone drafter worker is available"
  local rank
  for rank in "${spark_worker_ranks[@]}"; do
    [[ -n "$(get "SPARK_${rank}_HOST")" && -n "$(get "SPARK_${rank}_LANE_A")" ]] ||
      release_die "Spark role rank $rank has no configured host or lane"
    release_spark_role_budget "$deployment" "$rank" >/dev/null || return 1
  done
}
release_spark_role_has_experts() {
  jq -e --argjson rank "$2" '.spark_roles[] | select(.rank == $rank) | .experts == true' <<<"$1" >/dev/null
}
release_spark_role_has_engram() {
  jq -e --argjson rank "$2" '.spark_roles[] | select(.rank == $rank) | .engram == true' <<<"$1" >/dev/null
}
release_spark_role_has_transport_worker() {
  jq -e --argjson rank "$2" '.spark_roles[] | select(.rank == $rank) | (.experts == true or .engram == true)' <<<"$1" >/dev/null
}
release_spark_role_ready_marker() {
  local deployment="$1" rank="$2"
  if release_spark_role_has_transport_worker "$deployment" "$rank"; then
    echo 'worker bootstrap ready'
  elif jq -e --argjson rank "$rank" '.spark_roles[] | select(.rank == $rank) | ((.sidecars // []) | length) > 0' <<<"$deployment" >/dev/null; then
    echo 'sidecar-only worker ready'
  elif jq -e --argjson rank "$rank" '.spark_roles[] | select(.rank == $rank) | .audio_encoder' <<<"$deployment" >/dev/null; then
    echo 'audio encoder ready'
  else
    echo 'vision encoder ready'
  fi
}
release_spark_worker_budget() {
  local deployment="$1" ranks="$2"
  jq -er --argjson ranks "$ranks" '
    [.spark_roles[] | select(.experts) | .rank] as $experts |
    [.memory_layout.devices[] | select(.kind == "spark") |
      select(.index as $index | any($experts[]; . == $index)) | .worker_budget_bytes] |
    select(length == $ranks and all(.[]; type == "number" and . > 0)) |
    max' <<<"$deployment" ||
    release_die "the deployment plan names no Spark worker allocation ceiling"
}
release_spark_role_budget() {
  jq -er --argjson rank "$2" '
    [.memory_layout.devices[] | select(.kind == "spark" and .index == $rank) | .worker_budget_bytes] |
    select(length == 1 and all(.[]; type == "number" and . > 0)) | .[0]' <<<"$1" ||
    release_die "the deployment plan names no Spark worker allocation ceiling for rank $2"
}
# DeepSeek V4.1 reads shell variables after release_load_config, not get().
_v41_allowed_keys() {
  cat <<'EOF'
GRAPH_PREWARM
GRAPH_DONOR_ALWAYS
GRAPH_DONOR_COLD_LAG
EXPERT_USAGE
EXPERT_SWAP_BOUNDARY
EXL3_DECODE
EXL3_PREFILL
ADDR
API_KEY_FILE
ATTENTION_PLACEMENT
ATTENTION_PLAN_ROWS
ATTENTION_PRECISION
AUDIO
MEDIA_FEATURES_DIR
AUDIO_FEATURES_DIR
CONCURRENCY
DECODE_GRAPHS
DECODE_GRAPH_BUCKETS
DECODE_LANES
DECODE_ROWS
DECODE_SHARE
CONSOLE_ASSETS
CONSOLE_TEXT
COORDINATOR_DOCKER_DEV
COORDINATOR_DOCKER_INFERENCE
COORDINATOR_GPUS
GPU_MEMORY_CAP
SPARK_MEMORY_CAP
GPU_RESERVE
SPARK_RESERVE
SPARK_CARVEOUT
FAMILY_RESERVE
MEMORY_PADDING
GRAPH_DISABLE_LOW_MEM
GRAPH_NODE_PADDING
GPU_GRAPH_RESERVE
GPU_GRAPH_RESERVE_EXTRA
GPU_GRAPH_RESERVE_EXTRA_CAP
SPARK_GRAPH_RESERVE
GRAPH_TRACE
KV_TARGET_TOKENS
KV_MIN_TOKENS
KV_MAX_TOKENS
CUDA_MODULE_LOADING
DRAFT_POLICY
DRAFT_LENGTH
EMBEDDING
ENABLE_BENCH
ENGRAM_WARM
ENGRAM_PLACEMENT
ENGRAM_MODEL_ID
ENGRAM_MODEL_REVISION
SPECULATOR_MODEL_ID
SPECULATOR_MODEL_REVISION
EXPERT_PORT
FP8_PREFILL
GATEWAY
SIDECAR_DEVICE
SIDECAR_LFM3
SIDECAR_LFM3_REVISION
SIDECAR_LFM3_SPECULATOR
SIDECAR_LFM3_POOL_TOKENS
SIDECAR_LFM3_MAX_CONCURRENT
SIDECAR_LFM3_PREFILL_CHUNK
SIDECAR_LFM3_GPU
SIDECAR_LFM3_ALIAS
SIDECAR_ASR
SIDECAR_ASR_REVISION
SIDECAR_ASR_POOL_TOKENS
SIDECAR_ASR_MAX_NEW_TOKENS
SIDECAR_ASR_GPU
SIDECAR_ASR_ALIAS
SIDECAR_TTS
SIDECAR_TTS_REVISION
SIDECAR_TTS_GPU
SIDECAR_TTS_DEFAULT_VOICE
SIDECAR_TTS_ALIAS
ELASTIC_VMM
ELASTIC_VMM_SLAB_MIB
SIDECAR_PREFIX_FLOOR
SIDECAR_STAGE_TIMEOUT_MS
ELASTIC_VMM_MIN_DWELL_MS
ELASTIC_VMM_IDLE_EVICT_MS
HOST_CACHE_BYTES
HOST_CACHE_PLACEMENT
KV_TIER
HOST_ISA
HTTP_QUEUE_DEPTH
HTTP_QUEUE_WAIT_MS
INSTANCE
KV_POOL_SIZE
L2_PREFETCH
MAPPED_SCALE_PRELOAD_GIB
MAX_CONTEXT_TOKENS
MAX_OUTPUT_TOKENS
KV_DECODE_RESERVE_CHUNK
KV_RESERVE_DRAIN_BUFFER
KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS
LOOP_ABORT_RUN
LOOP_ABORT_COPIES
LOOP_FAST_SPAN
LOOP_FAST_COPIES
MODEL_ID
MODEL_REVISION
FAMILY
POOL_TOKENS
PREFILL_BATCH_TOKENS
PREFILL_PACKING
PREFILL_WAVES
PREFIX_CACHE_ENTRIES
PREFIX_CACHE_MARK_MIB
PREFIX_POINT_BOUNDARIES
PROBE_DUMP_ROOT
PROFILE
PROFILE_DIR
PROFILE_EXPERT_INPUT_SAMPLE
PROFILE_EXPERT_ROUTE_WEIGHTS
PROFILE_NCU_COUNT
PROFILE_NCU_KERNEL
PROFILE_NCU_SET
PROFILE_NCU_SKIP
PROFILE_NSYS_GPU_METRICS
PROFILE_NSYS_CPU
PROFILE_NSYS_GRAPH_TRACE
PROFILE_NSYS_ROOT
PROFILE_SPARK
PROFILE_SPARK_RANKS
PROFILE_SPARK_NCU_KERNEL
PROFILE_SPARK_NCU_COUNT
PROFILE_SPARK_NCU_SET
PROFILE_SPARK_NCU_SKIP
PROFILE_SPARK_NSYS_GPU_METRICS
RDMA_BOND_BALANCE
RTX_EXPERT_LAYERS
RTX_GPUS
SERVED_MODEL_ID
SPARK_COUNT
SPARK_EXPERT_DOCKER_DEV
SPARK_EXPERT_DOCKER_INFERENCE
SPARK_HOSTS
SPECULATION_TRACE
SPECULATOR
SPARK_INTAKE
SPARK_PREFILL_REPLY_FORMAT
SPARK_DECODE_REPLY_FORMAT
SPARK_REPLY_TRANSFORM
HOST_WAIT
IDLE_PARK_SECONDS
TARGET_HEAD
THERMAL
TP2_ATTENTION
TP2_DSPARK_EXPERTS
TP2_OUTPUT_PROJECTION
TP2_QUERY_PROJECTION
USAGE
V41_FP8_HEAD
VISION
VISION_REPLICAS
WIP_INSTANCE
WIP_ROOT
EOF
  _spark_slot_keys HOST LANE_A LANE_B
}
