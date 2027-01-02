#!/usr/bin/env bash
# Launch any supported checkpoint: DeepSeek V4.1 (serve-native, its own section
# below), DeepSeek V4, GLM 5.x, GLM 5.3 Flash, MiMo V2 or Qwen 3.8 Flash Next
# (the family's serve command on one or two RTX, routed experts on the first
# SPARK_COUNT Sparks, or SPARK_HOSTS in explicit rank order) from the release
# images named in the config, or a ./wip.sh slot's artifacts (--wip). ./run.sh
# starts this for every family; the family comes from the snapshot's
# config.json (scripts/lib/checkpoint-family.py), or --family. Containers use
# run.sh's names, so ./stop.sh stops them.
set -euo pipefail
launch_argv=("$@")
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$repo_root/scripts/lib/release-common.sh"
source "$repo_root/scripts/lib/cdi-gpus.sh"
release_kernel_cache >/dev/null
# Host networking exposes every listener to ss, but only sockets held in
# this container's private PID namespace get a pid. A healthy response alone
# may come from another server while our coordinator is still trying to bind.
coordinator_healthy() {
  local url="$1" cid listeners
  curl --max-time 5 -sf "$url/health" >/dev/null || return 1
  cid="$(<"$2")" || release_die "missing coordinator ID in $2"
  [[ -n "$cid" ]] || release_die "empty coordinator ID in $2"
  if ! listeners="$(docker exec "$cid" ss -H -ltnp "sport = :${url##*:}")"; then
    docker logs --tail 200 "$cid" >&2 || true
    release_die "coordinator exited during startup or could not inspect API port ${url##*:}"
  fi
  if [[ "$listeners" != *pid=* ]]; then
    docker logs --tail 200 "$cid" >&2 || true
    release_die "coordinator does not own API port ${url##*:}"
  fi
  # The listener could have changed since the first probe. Require readiness
  # after confirming ownership, before any authenticated model request.
  curl --max-time 5 -sf "$url/health" >/dev/null
}

# Keep cleanup armed through the last HTTP probe, including V4.1 model discovery.
check_started_coordinator() {
  local cid
  cid="$(<"$1")"
  if [[ -z "$cid" || "$(docker inspect -f '{{.State.Status}}' "$cid" 2>/dev/null)" != running ]]; then
    [[ -z "$cid" ]] || docker logs --tail 200 "$cid" >&2 || true
    release_die "coordinator exited during startup"
  fi
}

wip_ephemeral_dirs=()
cleanup_wip_ephemeral_dirs() {
  local dir
  if [[ -n "${RELEASE_WIP_ACTIVE_TMP:-}" ]]; then
    rm -rf "$RELEASE_WIP_ACTIVE_TMP"
    RELEASE_WIP_ACTIVE_TMP=""
  fi
  for dir in ${wip_ephemeral_dirs[@]+"${wip_ephemeral_dirs[@]}"}; do
    [[ -z "$dir" ]] || rm -rf "$dir"
  done
  wip_ephemeral_dirs=()
}
_startup_pid_running() {
  local pid="$1" stat_line="" state=""
  kill -0 "$pid" 2>/dev/null || return 1
  if [[ -r "/proc/$pid/stat" ]]; then
    stat_line="$(cat "/proc/$pid/stat" 2>/dev/null)" || return 1
    state="${stat_line##*) }"
    state="${state%% *}"
    [[ "$state" != Z && "$state" != X ]] || return 1
  fi
  return 0
}
drain_worker_start_pids() {
  local deadline=$((SECONDS + 30))
  local pid any_alive
  while ((${#@} > 0)); do
    any_alive=0
    for pid in "$@"; do
      if _startup_pid_running "$pid"; then
        any_alive=1
        break
      fi
    done
    ((any_alive)) || break
    if ((SECONDS >= deadline)); then
      for pid in "$@"; do
        ! _startup_pid_running "$pid" || kill -TERM "$pid" 2>/dev/null || true
      done
      sleep 0.2
      for pid in "$@"; do
        ! _startup_pid_running "$pid" || kill -KILL "$pid" 2>/dev/null || true
      done
      break
    fi
    sleep 0.1
  done
  for pid in "$@"; do
    wait "$pid" 2>/dev/null || true
  done
}
trap cleanup_wip_ephemeral_dirs EXIT
trap 'cleanup_wip_ephemeral_dirs; trap - INT; kill -INT $$' INT
trap 'cleanup_wip_ephemeral_dirs; trap - TERM; kill -TERM $$' TERM
namespace_root="$(readlink -f "${CUTEAFD_NAMESPACE_ROOT:-/mnt/sparknest}")"
namespace_hf_home="$namespace_root/hf-home"
# SparkNest is preferred whenever the selected namespace has a hub. An absent
# namespace selects the site's HF_HOME, including in isolated launcher tests.
site_hub=0
if [[ -d "$namespace_hf_home" ]]; then
  [[ -z "${CUTEAFD_NAMESPACE_ROOT:-}" ]] || export HF_HOME="$namespace_hf_home"
  container_hf_home="$namespace_hf_home"
else
  site_hub=1
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  container_hf_home="$HF_HOME"
fi
config="$repo_root/cuteafd.config"
restart=0
restart_all=0
family=""
embedding_override=""
wip_slot=""
dry_run=0
dry_run_total_capacity=0
dry_run_card_memory_sample=""
dry_run_card_memory_sample_abs=""
# --set KEY=VALUE overrides one configuration key for this launch (validated by
# the same key grammar as the file).
declare -A cfg_overrides=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) config="${2:?--config requires FILE}"; shift 2 ;;
    --family) family="${2:?--family requires ID}"; shift 2 ;;
    --embedding-placement) embedding_override="${2:?--embedding-placement requires host or gpu}"; shift 2 ;;
    --set)
      setting="${2:?--set requires KEY=VALUE}"
      [[ "$setting" == *=* ]] || release_die "--set requires KEY=VALUE, not $setting"
      release_known_key "${setting%%=*}" || release_die "unknown configuration key: ${setting%%=*}"
      cfg_overrides[${setting%%=*}]="${setting#*=}"; shift 2 ;;
    --restart) restart=1; shift ;;
    --all) restart_all=1; shift ;;
    --wip) wip_slot="${2:?--wip requires SLOT}"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    --total-capacity) dry_run_total_capacity=1; shift ;;
    --card-memory-sample) dry_run_card_memory_sample="${2:?--card-memory-sample requires FILE}"; shift 2 ;;
    *) echo "usage: $0 [--config FILE] [--family ID] [--set KEY=VALUE]... [--embedding-placement host|gpu] [--restart [--all]] [--wip SLOT] [--dry-run [--total-capacity] [--card-memory-sample FILE]]" >&2; exit 2 ;;
  esac
done
((restart_all == 0 || restart == 1)) || release_die "--all requires --restart"
((restart == 0 || dry_run == 0)) || release_die "--restart and --dry-run are mutually exclusive"
((dry_run_total_capacity == 0 || dry_run == 1)) || release_die "--total-capacity requires --dry-run"
if [[ -n "$dry_run_card_memory_sample" ]]; then
  ((dry_run == 1)) || release_die "--card-memory-sample requires --dry-run"
  [[ -f "$dry_run_card_memory_sample" && -r "$dry_run_card_memory_sample" ]] ||
    release_die "card memory sample file not found or unreadable: $dry_run_card_memory_sample"
  dry_run_card_memory_sample_abs="$(readlink -f "$dry_run_card_memory_sample")"
fi
[[ -z "$embedding_override" ]] || cfg_overrides[EMBEDDING]="$embedding_override"
# Overrides are appended to a copy of the file (a later line wins in every
# parser), so they get exactly the file's validation. The copy is named by its
# content and kept beside the other launch state.
if ((${#cfg_overrides[@]})); then
  [[ -f "$config" ]] || release_die "configuration file not found: $config"
  merged="$(cat "$config"; printf '
# run.sh --set
'; for key in $(printf '%s
' "${!cfg_overrides[@]}" | sort); do printf '%s=%s
' "$key" "${cfg_overrides[$key]}"; done)"
  merged_dir="$(cuteafd_cache_root)/run-config"
  mkdir -p "$merged_dir"
  merged_path="$merged_dir/$(printf '%s
' "$merged" | sha256sum | cut -c1-16).config"
  printf '%s
' "$merged" >"$merged_path.tmp.$$" && mv "$merged_path.tmp.$$" "$merged_path"
  config="$merged_path"
fi
# Plain KEY=VALUE lines; the launch reads only the keys below.
declare -A cfg cfg_file=()
while IFS='=' read -r key value; do
  release_known_key "$key" || release_die "unknown configuration key: $key"
  cfg[$key]="$value"
  # Only keys the file (or a launch override) set. Later expansion writes
  # SPARK_<rank>_* into cfg without the operator having named them.
  [[ -z "$value" ]] || cfg_file[$key]=1
done < <(grep -E '^[A-Z_0-9]+=' "$config")
[[ -z "${SPARK_COUNT:-}" ]] || { cfg[SPARK_COUNT]="$SPARK_COUNT"; cfg_file[SPARK_COUNT]=1; }
[[ -z "${SPARK_HOSTS:-}" ]] || { cfg[SPARK_HOSTS]="$SPARK_HOSTS"; cfg_file[SPARK_HOSTS]=1; }
for key in "${!cfg[@]}"; do
  if [[ "$key" == *_HOST || "$key" == *_HOSTS || "$key" == WIP_BUILD_SEED ]]; then
    release_validate_host_value "$key" "${cfg[$key]}"
  fi
done
get() { printf '%s' "${cfg[$1]:-${2:-}}"; }
_RELEASE_EXPLICIT_OVERRIDE_KEYS=""
if ((${#cfg_overrides[@]})); then
  _RELEASE_EXPLICIT_OVERRIDE_KEYS="$(IFS=,; printf '%s' "${!cfg_overrides[*]}")"
fi
# Some admission paths stop the old cluster before sampling free memory.
if ((restart)); then release_kernel_cache --prepare >/dev/null; fi
release_resolve_managed_lease
if ((RELEASE_MANAGED_LEASE && dry_run && ${#RELEASE_LEASE_GPUS[@]} == 0)); then
  # Allow --dry-run under non-GPU leases (e.g. --locks build / cpu-gate).
  RELEASE_MANAGED_LEASE=0
fi
if ((RELEASE_MANAGED_LEASE)); then
  release_validate_spark_hosts_against_lease "$(get SPARK_HOSTS)"
  release_validate_coordinator_gpu_selectors_against_lease "$(get COORDINATOR_GPUS)"
  if [[ -z "$(get SPARK_HOSTS)" ]]; then
    if ((${#RELEASE_LEASE_SPARKS[@]} == 0)); then
      if [[ -n "$(get SPARK_COUNT)" ]]; then
        [[ "$(get SPARK_COUNT)" =~ ^[0-9]+$ ]] || release_die "SPARK_COUNT must be a non-negative integer"
        (($(get SPARK_COUNT) == 0)) ||
          release_die "SPARK_COUNT=$(get SPARK_COUNT) requires Spark hosts, but managed lease grants no Sparks"
      fi
      [[ "$(get EXPERT_BACKEND auto)" != spark ]] ||
        release_die "EXPERT_BACKEND=spark requires Spark hosts, but managed lease grants no Sparks"
      cfg[SPARK_COUNT]=0
      unset 'cfg[SPARK_HOSTS]'
      for _r in {0..7}; do
        unset "cfg[SPARK_${_r}_HOST]" "cfg[SPARK_${_r}_LANE_A]" "cfg[SPARK_${_r}_LANE_B]"
      done
    elif [[ "$(get EXPERT_BACKEND auto)" != local && "$(get SPARK_COUNT)" != 0 ]]; then
      _want_n="${#RELEASE_LEASE_SPARKS[@]}"
      if [[ -n "$(get SPARK_COUNT)" ]]; then
        [[ "$(get SPARK_COUNT)" =~ ^[0-9]+$ ]] || release_die "SPARK_COUNT must be a non-negative integer"
        (($(get SPARK_COUNT) <= ${#RELEASE_LEASE_SPARKS[@]})) ||
          release_die "SPARK_COUNT=$(get SPARK_COUNT) exceeds leased Spark count ${#RELEASE_LEASE_SPARKS[@]} ($(IFS=,; echo "${RELEASE_LEASE_SPARKS[*]}"))"
        _want_n="$(get SPARK_COUNT)"
      fi
      _all_cfg_leased=1
      for ((_r = 0; _r < _want_n; _r++)); do
        _cfg_h="$(get "SPARK_${_r}_HOST")"
        if [[ -z "$_cfg_h" ]] || ! release_host_in_leased_sparks "$_cfg_h"; then
          _all_cfg_leased=0
          break
        fi
      done
      if ((!_all_cfg_leased)); then
        cfg[SPARK_HOSTS]="$(IFS=,; echo "${RELEASE_LEASE_SPARKS[*]:0:_want_n}")"
        cfg[SPARK_COUNT]="$_want_n"
      else
        cfg[SPARK_COUNT]="$_want_n"
        for ((_r = _want_n; _r < 8; _r++)); do
          unset "cfg[SPARK_${_r}_HOST]" "cfg[SPARK_${_r}_LANE_A]" "cfg[SPARK_${_r}_LANE_B]"
        done
      fi
    else
      for _r in {0..7}; do
        unset "cfg[SPARK_${_r}_HOST]" "cfg[SPARK_${_r}_LANE_A]" "cfg[SPARK_${_r}_LANE_B]"
      done
    fi
  fi
fi
previous_worker_endpoints() {
  docker inspect --format '{{json .Config.Cmd}}' "$coordinator_name" 2>/dev/null |
    python3 -c '
import json, sys
cmd = json.load(sys.stdin)
peers = []
for flag, value in zip(cmd, cmd[1:]):
    if flag in ("--peers", "--engram-peers"):
        peers.extend(value.split(","))
    elif flag == "--vision-peers" and "serve-muse-glimmer" in cmd:
        # Encoder listens on EXPERT_PORT + 1, container name uses EXPERT_PORT.
        for endpoint in value.split(","):
            host, _, port = endpoint.rpartition(":")
            if host and port.isdigit() and 1 < int(port) <= 65535:
                peers.append(f"{host}:{int(port) - 1}")
print(",".join(dict.fromkeys(filter(None, peers))))' 2>/dev/null || true
}
# A bounded smoke teardown that could not confirm a container's removal leaves
# <instances>/<instance>/unconfirmed-containers.json. Before this launch or
# dry-run preflight, every listed container is re-checked: one verifiably gone
# (its host answers and lists no such container) is cleared from its marker. A
# remaining entry refuses the launch only when its host is one this launch may
# use: raptor, plus every Spark it may select (a superset of the planner's
# pick; an unreachable host never counts as cleaned up). RTX-only families
# ignore the Spark inventory (the topology below forces 0 ranks).
marker_launch_hosts() {
  local count rank host
  local -a listed=()
  if [[ "$(get EXPERT_BACKEND auto)" != local && "$family" != qwen3_5 && "$family" != lfm3 &&
        ( "$family" != muse_glimmer || -n "${cfg_file[SPARK_COUNT]:-}${cfg_file[SPARK_HOSTS]:-}" ) ]]; then
    if [[ -n "$(get SPARK_HOSTS)" ]]; then
      IFS=, read -r -a listed <<<"$(get SPARK_HOSTS)"
    else
      for rank in {0..7}; do
        host="$(get "SPARK_${rank}_HOST")"
        [[ -n "$host" ]] || break
        listed+=("$host")
      done
    fi
    count="$(get SPARK_COUNT)"
    [[ ! "$count" =~ ^[0-9]+$ ]] || listed=(${listed[@]+"${listed[@]:0:count}"})
  fi
  local IFS=,
  printf '%s' "raptor${listed[*]+,${listed[*]}}"
}
# A spread checkpoint keeps some files on one Spark only; while SparkNest cannot
# reach that host, reading them blocks (the CPU planner reads every header).
# Name the host before the planner instead of hanging until a caller's timeout.
nest_snapshots_available() {
  local helper="$repo_root/scripts/lib/nest-availability.py" missing
  [[ -f "$helper" ]] || return 0
  missing="$(timeout -k 5 120 python3 -I "$helper" "$@")" ||
    release_die "checkpoint unavailable: ${missing:-SparkNest availability check failed}"
}
# companion_select KEY DEFAULT_MODEL DEFAULT_REVISION WHAT [OTHER_REMEDIES]: resolve the checkpoint that KEY_MODEL_ID and
# KEY_MODEL_REVISION name (default: DEFAULT_MODEL at DEFAULT_REVISION, as in launch_settings.rs) and that a launch
# reads beside its own. WHAT says what comes from it. Sets companion_model, companion_revision and
# RELEASE_HUB_SNAPSHOT; the planner and the coordinator get the same path.
companion_model="" companion_revision=""
companion_select() {
  local key="$1" relative status=0
  companion_model="$(get "${key}_MODEL_ID")"
  companion_revision="$(get "${key}_MODEL_REVISION")"
  if [[ "${companion_model:-$2}" == "$2" ]]; then companion_revision="${companion_revision:-$3}"; fi
  companion_model="${companion_model:-$2}"
  [[ "$companion_model" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$ ]] ||
    release_die "${key}_MODEL_ID must be a Hugging Face repo id: $companion_model"
  [[ -n "$companion_revision" ]] ||
    companion_revision="$(release_resolve_model_revision "$companion_model" "" "$hf_home")" ||
    release_die "the revision of ${key}_MODEL_ID=$companion_model could not be resolved (error above); set ${key}_MODEL_REVISION"
  [[ "$companion_revision" =~ ^[0-9a-f]{40,64}$ ]] ||
    release_die "${key}_MODEL_REVISION must be 40..64 lowercase hex: $companion_revision"
  relative="hub/models--${companion_model//\//--}/snapshots/$companion_revision"
  # An absent snapshot names its download; any other failure is release_hub_mounts' to report.
  timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" test -d "$hf_home/$relative" || status=$?
  ((status != 124 && status != 137)) ||
    release_die "checkpoint unavailable: checking $hf_home/$relative did not answer in time (SparkNest mount)"
  ((status != 1)) ||
    release_die "$4 from $companion_model@$companion_revision, which is missing: download it (nest hf download $companion_model --revision $companion_revision)${5:- or set ${key}_MODEL_ID}"
  release_hub_mounts "$namespace_root" "$site_hub" "$hf_home" "$relative"
  nest_snapshots_available "$RELEASE_HUB_SNAPSHOT"
}
# ENGRAM_MODEL_ID / ENGRAM_MODEL_REVISION name the checkpoint the Engram tables of CHECKPOINT come
# from when it has none the engine runs.
engram_args=() engram_model="" engram_revision=""
# engram_source_select CHECKPOINT DEFAULT_MODEL DEFAULT_REVISION
engram_source_select() {
  companion_select ENGRAM "$2" "$3" "the Engram tables of $1 come"
  engram_model="$companion_model" engram_revision="$companion_revision"
  engram_args=(--engram-snapshot "$RELEASE_HUB_SNAPSHOT")
}
# SPECULATOR_MODEL_ID / SPECULATOR_MODEL_REVISION name the checkpoint a V4.1 FITQ 2.0 target takes its dSpark from.
v41_drafter_args=() v41_drafter=""
v41_drafter_select() {
  local files=" or set"
  if [[ "$(get SPECULATOR_MODEL_ID "$V41_FITQ_DSPARK_MODEL")" == "$V41_FITQ_DSPARK_MODEL" ]]; then
    files=", or only the drafter's files (hf download $V41_FITQ_DSPARK_MODEL config.json model.safetensors.index.json ${V41_FITQ_DSPARK_SHARDS[*]} --revision $(get SPECULATOR_MODEL_REVISION "$V41_FITQ_DSPARK_MODEL_REVISION")), or set SPECULATOR=off or"
  fi
  companion_select SPECULATOR "$V41_FITQ_DSPARK_MODEL" "$V41_FITQ_DSPARK_MODEL_REVISION" "the dSpark drafter of $1 comes" "$files SPECULATOR_MODEL_ID"
  # The planner opens and checks it, before a restart stops anything and again with the whole plan.
  v41_drafter="$companion_model@$companion_revision"
  v41_drafter_args=(--drafter-snapshot "$RELEASE_HUB_SNAPSHOT")
}
# engram_source_refuse CHECKPOINT: it runs its own tables, so naming others is an error.
engram_source_refuse() {
  [[ -z "$(get ENGRAM_MODEL_ID)$(get ENGRAM_MODEL_REVISION)" ]] ||
    release_die "$1 has its own Engram tables; unset ENGRAM_MODEL_ID and ENGRAM_MODEL_REVISION"
}
# Any marker (not only the first: a concurrent launch may have just cleared it)
# runs the check, which reads them all.
for cleanup_marker in "$HOME"/.cache/cuteafd/instances/*/unconfirmed-containers.json; do
  [[ -e "$cleanup_marker" ]] || continue
  marker_hosts="$(marker_launch_hosts)"
  if ! marker_refusal="$(python3 -I "$repo_root/scripts/lib/cleanup-markers.py" \
      --instances "$HOME/.cache/cuteafd/instances" --hosts "$marker_hosts")"; then
    release_die "refusing launch on ${marker_hosts//,/, }: unconfirmed container teardown: ${marker_refusal:-marker check failed}"
  fi
  break
done
# Attention compute never inherits a weight or cache format.
attention_precision="$(get ATTENTION_PRECISION)"
attention_precision_args=()
case "$attention_precision" in
  "") ;; # The typed CLI owns the shared BF16 default.
  bf16|fp8) attention_precision_args=(--attention-precision "$attention_precision") ;;
  *) release_die "ATTENTION_PRECISION must be bf16 or fp8" ;;
esac
# Validate precision syntax before planner containers, SSH, or namespace work.
fp8_prefill="$(get FP8_PREFILL auto)"
case "$fp8_prefill" in
  auto|off) ;;
  *)
    declare -A fp8_groups_seen=()
    IFS=',' read -r -a fp8_groups <<<"$fp8_prefill"
    [[ -n "$fp8_prefill" && "$fp8_prefill" != *, ]] || release_die "FP8_PREFILL must be auto, off or a projection group list"
    for group in "${fp8_groups[@]}"; do
      case "$group" in mla|index|attention|ffn|kda-in|kda-o|experts) ;; *) release_die "FP8_PREFILL invalid group: $group" ;; esac
      [[ -z "${fp8_groups_seen[$group]:-}" ]] || release_die "FP8_PREFILL repeats group: $group"
      fp8_groups_seen[$group]=1
    done ;;
esac
export CUTEAFD_FP8_PREFILL="$fp8_prefill"
# EXL3_PREFILL (GLM Flash, Qwen4 MoE and V4.1 EXL3 checkpoints): auto (default) runs int8 prefill where its
# quality is checked, which is FITQ: the dense core of the compact trellis views, and the routed experts'
# prefill units above 128 rows on the package's A8 exports. int8 asks for it, also for V4.1's MUL1 experts, and
# refuses a package without those exports; exact prefills at 16 bits. part:mode items (parts core, rtx, sparks)
# ask for the dense core and the routed experts apart, e.g. core:int8,rtx:exact; the engine checks them. The
# coordinator's plan seals the mode into the Spark workers' selection.
fitq_prefill="$(get EXL3_PREFILL auto)"
exl3_prefill_part='(core|rtx|sparks):(auto|int8|exact)'
[[ "$fitq_prefill" =~ ^(auto|int8|exact)$ || "$fitq_prefill" =~ ^$exl3_prefill_part(,$exl3_prefill_part)*$ ]] ||
  release_die "EXL3_PREFILL must be auto, int8 or exact, or part:mode items separated by commas (parts core, rtx and sparks; modes auto, int8 and exact)"
# The plan gets the same value, so that it refuses and prices what the server will run. auto is its default too.
exl3_plan_args=()
[[ "$fitq_prefill" == auto ]] || exl3_plan_args=(--exl3-prefill "$fitq_prefill")
# The plan selects FITQ 2.0 decode and verify precision for the dense core and routed experts.
# Pass the resolved choice to the server so it binds the programs the planner priced.
fitq_decode="$(get EXL3_DECODE auto)"
exl3_decode_part='(core|rtx|sparks):(auto|int8|exact)'
[[ "$fitq_decode" =~ ^(auto|int8|exact)$ || "$fitq_decode" =~ ^$exl3_decode_part(,$exl3_decode_part)*$ ]] ||
  release_die "EXL3_DECODE must be auto, int8 or exact, or part:mode items separated by commas (parts core, rtx and sparks; modes auto, int8 and exact)"
exl3_request=("EXL3_PREFILL=$fitq_prefill")
if [[ "$fitq_decode" != auto ]]; then
  exl3_plan_args+=(--exl3-decode "$fitq_decode")
  exl3_request+=("EXL3_DECODE=$fitq_decode")
fi
# Refused before anything starts: a release never serves pages from a checkout.
case "$(get CONSOLE_ASSETS off)" in
  on) [[ -n "$wip_slot" ]] || release_die "CONSOLE_ASSETS=on serves pages from a checkout and needs --wip SLOT; release images serve their compiled-in pages" ;;
  off) ;;
  *) release_die "CONSOLE_ASSETS must be on or off" ;;
esac
# release_coordinator_device_args UUID...: the coordinator container's GPUs for
# every family. CUDA_VISIBLE_DEVICES lists them in logical order, primary first,
# so CUDA ordinal N is logical GPU N (entry/head and V4.1's larger ownership
# share on 0) whatever the host order, and plans' rtx:N owners need no mapping.
release_coordinator_device_args() {
  local csv
  csv="$(IFS=,; printf '%s' "$*")"
  cuteafd_cdi_gpu_args "$csv" || exit 2
  RELEASE_COORDINATOR_DEVICE_ARGS=("${CUTEAFD_CDI_ARGS[@]}" -e "CUDA_VISIBLE_DEVICES=$csv")
}
source "$repo_root/scripts/lib/family-keys.sh"
source "$repo_root/scripts/lib/attention-placement.sh"
vision="$(get VISION auto)"
audio="$(get AUDIO auto)"
vision_replicas="$(get VISION_REPLICAS 1)"
[[ "$vision_replicas" =~ ^[1-8]$ ]] || release_die "VISION_REPLICAS must be 1..8"
release_validate_media_placement VISION "$vision"
release_validate_media_placement AUDIO "$audio"
# One device memory policy for every family (docs/options.md): caps, reserves
# and KV target/min/max become global cuteafd flags on the plan and the serve
# argv alike; the Spark cap and reserve also reach every Spark worker.
coordinator_budget="$(get GPU_MEMORY_CAP)"
memory_get() { get "$1"; }
release_memory_args memory_policy_args memory_get
# The plan takes the resolved per-GPU cap (the smaller of the card and the key) separately.
release_memory_args plan_memory_args memory_get GPU_MEMORY_CAP
release_memory_args spark_memory_args memory_get GPU_MEMORY_CAP GPU_RESERVE FAMILY_RESERVE MEMORY_PADDING GRAPH_DISABLE_LOW_MEM KV_TARGET_TOKENS KV_MIN_TOKENS KV_MAX_TOKENS
# RDMA_BOND_BALANCE: the coordinator's expert QPs connect with RoCE v2 flow labels it chooses,
# so a coordinator port that is an LACP bond carries as many of them on each member: off
# (default: the kernel's per-QP labels, re-rolled at every start), labels (fixed labels, the
# same placement at every start) or probe (labels measured onto alternating members; see
# rust/crates/cuteafd-transport/src/bond.rs). Workers need no setting.
bond_balance="$(get RDMA_BOND_BALANCE off)"
case "$bond_balance" in off|labels|probe) ;; *) release_die "RDMA_BOND_BALANCE must be off, labels or probe" ;; esac
bond_args=()
[[ "$bond_balance" == off ]] || bond_args=(-e "CUTEAFD_RDMA_BOND_BALANCE=$bond_balance")
# HOST_ISA (auto, x86-64-v2 or x86-64-v4): the coordinator daemon's host CPU build;
# auto picks x86-64-v4 on AVX-512 hosts (rust/crates/cuteafd-ffi/src/host_isa.rs).
host_isa="$(get HOST_ISA auto)"
case "$host_isa" in
  auto) ;;
  x86-64-v2|x86-64-v4) bond_args+=(-e "CUTEAFD_HOST_ISA=$host_isa") ;;
  *) release_die "HOST_ISA must be auto, x86-64-v2 or x86-64-v4" ;;
esac
# ---------------------------------------------------------------------------
# Launch features every family shares. Each sets arrays the coordinator (and
# workers) `docker run` expand; DeepSeek V4.1's section calls the same ones.
# ---------------------------------------------------------------------------
# PROBE_DUMP_ROOT=/abs/host/dir: remote benchmark probes (POST /v1/bench/probe; `cuteafd bench
# fidelity run --dump-dir`, scripts/bench/glmf-teacher-kl.py) may stream full-vocabulary rows
# (dump_rows) into new leaves under it (CUTEAFD_PROBE_DUMP_ROOT, mounted at the same path); unset,
# remote probes cannot write rows.
shared_probe_args() {
probe_args=()
probe_root="$(get PROBE_DUMP_ROOT)"
if [[ -n "$probe_root" ]]; then
  [[ "$probe_root" == /* && -d "$probe_root" ]] || { echo "PROBE_DUMP_ROOT must be an existing absolute directory" >&2; exit 2; }
  release_require_writable_state --allow-read-only-files "$probe_root"
  probe_args=(-v "$probe_root:$probe_root" -e "CUTEAFD_PROBE_DUMP_ROOT=$probe_root")
fi
local feature_key feature_root
for feature_key in MEDIA_FEATURES_DIR AUDIO_FEATURES_DIR; do
  feature_root="$(get "$feature_key")"
  [[ -n "$feature_root" ]] || continue
  [[ "$feature_root" == /* && -d "$feature_root" ]] \
    || release_die "$feature_key must be an existing absolute directory"
  probe_args+=(-v "$feature_root:$feature_root:ro" -e "CUTEAFD_$feature_key=$feature_root")
done
}
# DRAFT_POLICY: history (the default: keep while the calibrated product stays
# above 0.3, with exploration), clamped (history with each round's cut set from
# the online round-cost ratio) or off (verify no drafts). DRAFT_LENGTH is the fixed-width
# measurement override. Sets draft_policy_args for the serve command.
shared_draft_policy_args() {
draft_policy_args=()
case "$(get DRAFT_POLICY history)" in
  history) ;;
  clamped) draft_policy_args=(--draft-policy clamped) ;;
  off) draft_policy_args=(--draft-policy off) ;;
  *) echo "DRAFT_POLICY must be history, clamped or off" >&2; exit 2 ;;
esac
}
# SPECULATION_TRACE=/abs/host/file.jsonl: the per-cycle speculation trace
# (CUTEAFD_SPECULATION_TRACE; read by scripts/bench/speculation-replay.py).
shared_trace_args() {
trace_args=()
trace="$(get SPECULATION_TRACE)"
if [[ -n "$trace" ]]; then
  [[ "$trace" == /* ]] || { echo 'SPECULATION_TRACE must be an absolute path' >&2; exit 2; }
  mkdir -p "$(dirname "$trace")"
  release_require_writable_state --file "$trace"
  trace_args+=(-v "$(dirname "$trace"):$(dirname "$trace")" -e "CUTEAFD_SPECULATION_TRACE=$trace")
fi
# TARGET_HEAD: every family's BF16 target vocabulary head (rust shared::target_head). Unset or
# tensor (default) runs BF16 tensor cores with FP32 accumulation at every row count; exact is a
# diagnostic (the pedantic FP32 GEMM on CUDA cores). FP8 heads run their own programs. Forwarded
# only when set, so default launch lines are unchanged.
case "$(get TARGET_HEAD)" in
  "") ;;
  tensor|exact) trace_args+=(-e "CUTEAFD_TARGET_HEAD=$(get TARGET_HEAD)") ;;
  *) echo "TARGET_HEAD must be tensor or exact" >&2; exit 2 ;;
esac
}
# THERMAL=on (default): a background thread samples each coordinator GPU through NVML
# (temperature, T.Limit headroom, power and limit, SM clock, clock-event reasons and their
# cumulative throttle seconds) for /v1/stats, /v1/thermal, the console and every bench
# report's per-phase throttle summary; off disables it. A host power governor's state file
# (gpu-powerd's /run/gpu-powerd, when present) is mounted read-only at the daemon's own
# state path so the report carries it. CUTEAFD_GPU_POWERD_DIR names the host directory the
# governor publishes in (a real host leaves it unset); script tests point it at a fixture
# directory so a launch line does not depend on which host runs the test.
# Spark workers sample their own GPU too (shared_worker_env_args).
shared_thermal_args() {
thermal="$(get THERMAL on)"
case "$thermal" in on|off) ;; *) echo "THERMAL must be on or off" >&2; exit 2 ;; esac
thermal_args=(-e "CUTEAFD_THERMAL=$thermal")
powerd_dir="${CUTEAFD_GPU_POWERD_DIR:-/run/gpu-powerd}"
[[ ! -d "$powerd_dir" ]] || thermal_args+=(-v "$powerd_dir:/run/gpu-powerd:ro")
}
resolve_exl3_decode() {
  local deployment_json="$1" planned_decode
  planned_decode="$(jq -r '.resolved_settings.exl3_decode.value // empty' <<<"$deployment_json")"
  if [[ "$fitq_decode" == *auto* && -n "$planned_decode" ]]; then
    echo "EXL3_DECODE=$fitq_decode -> $planned_decode ($(jq -r '.resolved_settings.exl3_decode.provenance' <<<"$deployment_json"))" >&2
    fitq_decode="$planned_decode"
    # The server gets the answer, not `auto`: with the reason it can log why it decodes at 16 bits.
    fitq_decode_why="$(jq -r '.resolved_settings.exl3_decode.provenance | capture("^auto: 16 bits(?: for the (?:experts|dense core))?, because (?<why>.*)$"; "s").why // empty' <<<"$deployment_json")"
  fi
}
# The coordinator environment every family reads:
# SPARK_INTAKE: how routed partials reach the coordinator GPU (auto, gpu, pinned
# or host; see rust/crates/cuteafd-daemon/src/shared/spark_intake.rs).
# CONSOLE_TEXT=on (default) lets the live console at / stream generated token text to
# viewers holding the console unlock cookie; CONSOLE_TEXT=off disables it for everyone.
# FP8_PREFILL selects activation precision over resident FP8 weights. auto
# retains format-aware expert defaults; off and explicit groups affect FP8 only.
# ATTENTION_PLACEMENT (validated per family before this) reaches the server too.
# HOST_WAIT (block, default; or spin) is how serving's host threads wait:
# block spins 10 ms in each critical-path wait, then sleeps (the Spark exchange
# worker spins as long, then paces its polling): a less loaded machine; spin
# spins throughout, one busy core per waiting thread. IDLE_PARK_SECONDS
# (default 30): with no active request for that long every polling thread
# parks. Coordinator and Spark workers both read them.
shared_coordinator_env_args() {
intake="$(get SPARK_INTAKE auto)"
case "$intake" in auto|gpu|pinned|host) ;; *) echo "SPARK_INTAKE must be auto, gpu, pinned or host" >&2; exit 2 ;; esac
console_text="$(get CONSOLE_TEXT on)"
case "$console_text" in on|off) ;; *) echo "CONSOLE_TEXT must be on or off" >&2; exit 2 ;; esac
spark_prefill_reply_format="$(get SPARK_PREFILL_REPLY_FORMAT "")"
spark_decode_reply_format="$(get SPARK_DECODE_REPLY_FORMAT "")"
for phase in prefill decode; do
  key="spark_${phase}_reply_format"
  case "${!key}" in ""|bf16|fp8|nvfp4|i8|i6) ;; *) release_die "SPARK_${phase^^}_REPLY_FORMAT must be bf16, fp8, nvfp4, i8 or i6" ;; esac
done
ergo_expert_activations="$(get ERGO_EXPERT_ACTIVATIONS "")"
case "$ergo_expert_activations" in ""|a4|a8) ;; *) release_die "ERGO_EXPERT_ACTIVATIONS must be a4 or a8" ;; esac
ergo_spark_exl3="$(get ERGO_SPARK_EXL3 "")"
case "$ergo_spark_exl3" in ""|rank|grouped) ;; *) release_die "ERGO_SPARK_EXL3 must be rank or grouped" ;; esac
ergo_expert_input="$(get ERGO_EXPERT_INPUT "")"
case "$ergo_expert_input" in ""|fp8|bf16) ;; *) release_die "ERGO_EXPERT_INPUT must be fp8 or bf16" ;; esac
# The reference transform on compressed partial replies; checked before any container below.
spark_reply_transform="$(get SPARK_REPLY_TRANSFORM "")"
attention_plan_rows="$(get ATTENTION_PLAN_ROWS auto)"
if [[ $attention_plan_rows != auto && ! $attention_plan_rows =~ ^[1-9][0-9]*$ ]]; then
  release_die "ATTENTION_PLAN_ROWS must be auto or a positive integer"
fi
shared_env_args=(-e "HF_HOME=$container_hf_home" -e "CUTEAFD_SPARK_INTAKE=$intake"
  -e "CUTEAFD_CONSOLE_TEXT=$([[ $console_text == on ]] && echo true || echo false)"
  -e "CUTEAFD_ATTENTION_PLACEMENT=$attention_placement" -e "CUTEAFD_FP8_PREFILL=$fp8_prefill"
  -e "CUTEAFD_EXL3_PREFILL=$fitq_prefill"
  -e "CUTEAFD_SPARK_ADMISSION_TIMEOUT_SECONDS=${CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS:-900}")
# Called after the plan, whose answer has replaced `auto` in fitq_decode; without an answer the server keeps its own default.
if [[ $fitq_decode != *auto* ]]; then
  shared_env_args+=(-e "CUTEAFD_EXL3_DECODE=$fitq_decode")
  [[ -z "${fitq_decode_why:-}" ]] || shared_env_args+=(-e "CUTEAFD_EXL3_DECODE_WHY=$fitq_decode_why")
fi
if [[ -n $spark_prefill_reply_format ]]; then
  shared_env_args+=(-e "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT=$spark_prefill_reply_format")
fi
if [[ -n $spark_decode_reply_format ]]; then
  shared_env_args+=(-e "CUTEAFD_SPARK_DECODE_REPLY_FORMAT=$spark_decode_reply_format")
fi
if [[ -n $spark_reply_transform ]]; then
  shared_env_args+=(-e "CUTEAFD_SPARK_REPLY_TRANSFORM=$spark_reply_transform")
fi
if [[ $attention_plan_rows != auto ]]; then
  shared_env_args+=(-e "CUTEAFD_ATTENTION_PLAN_ROWS=$attention_plan_rows")
fi
if [[ -n $ergo_expert_activations ]]; then
  shared_env_args+=(-e "CUTEAFD_ERGO_EXPERT_ACTIVATIONS=$ergo_expert_activations")
fi
if [[ -n $ergo_spark_exl3 ]]; then
  shared_env_args+=(-e "CUTEAFD_ERGO_SPARK_EXL3=$ergo_spark_exl3")
fi
if [[ -n $ergo_expert_input ]]; then
  shared_env_args+=(-e "CUTEAFD_ERGO_EXPERT_INPUT=$ergo_expert_input")
fi
if [[ -n "${CUTEAFD_PUSH_SOCKET:-}" ]]; then
  shared_env_args+=(-e "CUTEAFD_PUSH_SOCKET=$CUTEAFD_PUSH_SOCKET")
fi
# Unset keys leave the binary defaults (block, 30 s).
wait_env_args=()
host_wait="$(get HOST_WAIT "")"
if [[ -n $host_wait ]]; then
  case "$host_wait" in spin|block) ;; *) release_die "HOST_WAIT must be spin or block" ;; esac
  wait_env_args+=(-e "CUTEAFD_HOST_WAIT=$host_wait")
fi
idle_park="$(get IDLE_PARK_SECONDS "")"
if [[ -n $idle_park ]]; then
  [[ $idle_park =~ ^[0-9]+(\.[0-9]+)?$ && ! $idle_park =~ ^0+(\.0+)?$ ]] \
    || release_die "IDLE_PARK_SECONDS must be a positive number of seconds"
  wait_env_args+=(-e "CUTEAFD_IDLE_PARK_SECONDS=$idle_park")
fi
shared_env_args+=("${wait_env_args[@]}")
shared_worker_env_args=(-e "HF_HOME=$container_hf_home" -e "CUTEAFD_FP8_PREFILL=$fp8_prefill" -e "CUTEAFD_THERMAL=$(get THERMAL on)"
  "${wait_env_args[@]}" "${spark_graph_env[@]}")
# A Spark worker binds its reply kernels from the same selection as the coordinator's plan.
if [[ -n $spark_prefill_reply_format ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT=$spark_prefill_reply_format")
fi
if [[ -n $spark_decode_reply_format ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_SPARK_DECODE_REPLY_FORMAT=$spark_decode_reply_format")
fi
# Ergo Spark expert ranks bind the coordinator's MXFP4 activation programs.
if [[ -n $ergo_expert_activations ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_ERGO_EXPERT_ACTIVATIONS=$ergo_expert_activations")
fi
if [[ -n $ergo_spark_exl3 ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_ERGO_SPARK_EXL3=$ergo_spark_exl3")
fi
if [[ -n $ergo_expert_input ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_ERGO_EXPERT_INPUT=$ergo_expert_input")
fi
if [[ -n $spark_reply_transform ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_SPARK_REPLY_TRANSFORM=$spark_reply_transform")
fi
if [[ -n "${CUTEAFD_PUSH_SOCKET:-}" ]]; then
  shared_worker_env_args+=(-e "CUTEAFD_PUSH_SOCKET=$CUTEAFD_PUSH_SOCKET")
fi
}
shared_bench_nonce_args() {
bench_nonce_env_args=()
[[ -z "${CUTEAFD_BENCH_NONCE_SEED:-}" ]] || bench_nonce_env_args+=(-e "CUTEAFD_BENCH_NONCE_SEED=$CUTEAFD_BENCH_NONCE_SEED")
# Elastic VMM qualification/test hooks: forwarded only when explicitly set in the
# launching environment (unset leaves launch argv completely unchanged).
local elastic_hook
for elastic_hook in \
  CUTEAFD_ELASTIC_VMM_ASSERT_PAGE_TABLE \
  CUTEAFD_ELASTIC_VMM_TEST_DUMMY_FILL \
  CUTEAFD_ELASTIC_VMM_TEST_UNMAPPED_LENT_TRAP \
  CUTEAFD_ELASTIC_VMM_TEST_STRAY_READ_MODE; do
  [[ -z "${!elastic_hook:-}" ]] || bench_nonce_env_args+=(-e "$elastic_hook=${!elastic_hook}")
done
# Private diagnostics: every CUTEAFD_DIAG_* variable in the launching
# environment reaches the coordinator unchanged (an env-gated hook reads its
# own name). Nothing else passes this way; unset, the argv is unchanged.
while IFS= read -r name; do
  bench_nonce_env_args+=(-e "$name=${!name}")
done < <(compgen -e CUTEAFD_DIAG_ | sort)
# CUTEAFD_DIAG_CUDA_LAUNCH_BLOCKING=1 makes CUDA report a kernel fault at the
# faulting launch instead of a later API call (diagnostic only; slow).
[[ "${CUTEAFD_DIAG_CUDA_LAUNCH_BLOCKING:-}" != 1 ]] || bench_nonce_env_args+=(-e CUDA_LAUNCH_BLOCKING=1)
# CUTEAFD_DIAG_CUDA_DEVICE_MAX_CONNECTIONS / _MAX_COPY_CONNECTIONS=N (1-32) set
# CUDA's hardware work-queue counts for the coordinator (A/B only).
local key value
for key in CONNECTIONS COPY_CONNECTIONS; do
  value=$(printenv "CUTEAFD_DIAG_CUDA_DEVICE_MAX_$key") || continue
  [[ "$value" =~ ^[0-9]+$ ]] && (( value >= 1 && value <= 32 )) \
    || { echo "run-family: CUTEAFD_DIAG_CUDA_DEVICE_MAX_$key must be 1-32, got '$value'" >&2; exit 2; }
  bench_nonce_env_args+=(-e "CUDA_DEVICE_MAX_$key=$value")
done
}
# PROFILE=switch[,switch...] turns on profiling for one launch, the same way in
# every family, through release-common.sh:
#   census            CUTEAFD_GRAPH_CENSUS=1 (graph capture/replay census) and
#                     CUTEAFD_STARTUP_MEMORY_PROBE=1 (the startup memory ledger:
#                     free/tracked/untracked bytes per device at each load stage,
#                     logged as `startup memory probe`). With PROFILE_DIR the
#                     native per-capture records go to
#                     PROFILE_DIR/graph-census-captures-HOST.jsonl (without it,
#                     /tmp/cuteafd-graph-census-captures.jsonl in the container).
#   ernie-startup-attribution  CUTEAFD_ERNIE_STARTUP_ATTRIBUTION=1 (ERNIE-only
#                     phase-scoped native memory diagnostic, independently
#                     opt-in; even census alone leaves it off).
#   transport-timing  CUTEAFD_PROTOCOL_V2_TCP_TIMING=1 (expert exchange timing)
#   expert-timing     CUTEAFD_EXPERT_TIMING=1 (Spark worker expert compute timing)
#   expert-routes     CUTEAFD_EXPERT_ROUTES=1 (needs PROFILE_DIR): the coordinator logs every
#                     serving Spark wave's top-k expert ids, one JSONL record per (step,
#                     MoE layer), to PROFILE_DIR/expert-routes-HOST.jsonl (format: the
#                     cuteafd-transport route_log module; scored offline by
#                     scripts/bench/expert-route-balance.py). GLM 5.3 also saves the MoE
#                     input rows (BF16, up to 64 per layer-step) of the first
#                     PROFILE_EXPERT_INPUT_SAMPLE (default 64, 0 = none) serving
#                     layer-steps as PROFILE_DIR/expert-input-HOST-NNNNN.safetensors.
#                     PROFILE_EXPERT_ROUTE_WEIGHTS=on adds each narrow wave's gate weights.
#   draft-timing      CUTEAFD_DRAFT_TIMING=1 (drafter device and host launch spans)
#   nsys              the coordinator runs under `nsys profile` (cuda, nvtx, osrt, CUDA
#                     graph nodes; no CPU sampling), collection paused until
#                     `docker exec COORDINATOR nsys start --session=cuteafd-profile`
#                     and written by `... nsys stop --session=cuteafd-profile` (or a
#                     `docker stop`, never `docker rm -f`) to PROFILE_DIR/nsys-HOST.nsys-rep.
#                     wip-cards opens the window after the sweep's first warm wave and
#                     closes it at sweep end: `--set CARD:PROFILE=nsys --levels ...`.
#                     PROFILE_NSYS_GRAPH_TRACE=graph traces whole graphs instead of
#                     individual nodes (default node). A layout whose deployment
#                     plan declares cross_device_graph_kernels (graphs with
#                     kernels on both coordinator GPUs: V4.1 with TP2 dSpark
#                     experts) resolves to graph and refuses node, because nsys
#                     node tracing faults when such a graph is instantiated (#2094).
#                     The rule applies to an nsys older than 2026.5.2 (measured
#                     fixed) or of unknown version; the launch logs the version.
#                     PROFILE_NSYS_ROOT=/abs/dir (dev and profiling only) runs
#                     DIR/nsys, mounted read-only, instead of the image's install.
#                     PROFILE_NSYS_CPU=on adds CPU sampling and context switches
#                     (host-side stalls; perturbs host timing). That container
#                     alone gets --cap-add PERFMON (perf_event_open is otherwise
#                     denied by seccomp) and refuses to start if nsys's
#                     environment check says it cannot sample.
#                     PROFILE_NSYS_GPU_METRICS=all also samples every GPU's clocks,
#                     power and DRAM/SM activity into the same report (an index
#                     list uses nsys's device order, not CUDA's).
#   ncu               the coordinator runs under `ncu`, replaying PROFILE_NCU_COUNT
#                     (default 20) launches whose name matches the required regex
#                     PROFILE_NCU_KERNEL after skipping the first PROFILE_NCU_SKIP
#                     matching launches (default 0; `ncu --launch-skip`, so the
#                     replayed ones are steady-state serving, not readiness),
#                     collecting section set PROFILE_NCU_SET (default full), into
#                     PROFILE_DIR/ncu-HOST.ncu-rep, written when the coordinator
#                     stops (`docker stop`).
# nsys and ncu wrap the coordinator (one of them per launch); Spark workers get
# the other switches. PROFILE_SPARK=nsys|ncu wraps Spark expert workers the same
# way, independently of PROFILE (coordinator and Sparks in one launch, or either
# alone; it needs PROFILE_DIR too):
#   PROFILE_SPARK_RANKS  comma list of the wrapped Spark ranks (default 0: every
#                     profiled rank perturbs the exchange timing).
#   nsys              paused under session cuteafd-profile in each wrapped worker;
#                     wip-cards opens and closes it with the coordinator's window
#                     (`ssh HOST docker exec WORKER nsys start|stop --session=...`).
#                     PROFILE_SPARK_NSYS_GPU_METRICS=all samples the GB10's metrics.
#                     Report: PROFILE_DIR/nsys-HOST-rankR.nsys-rep on that Spark.
#   ncu               PROFILE_SPARK_NCU_KERNEL (required regex), PROFILE_SPARK_NCU_COUNT
#                     (default 20), PROFILE_SPARK_NCU_SKIP (default 0) and
#                     PROFILE_SPARK_NCU_SET (default full), as for the coordinator.
#                     Report: PROFILE_DIR/ncu-HOST-rankR.ncu-rep, written when the
#                     worker stops (`docker stop`, never `docker rm -f`).
# A wrapped container carries the cuteafd.graceful-stop label (SIGINT, 300 s), so
# ./stop.sh and smoke teardown stop it gracefully before removing it. Both
# profilers run as the host user; they need the driver's
# RmProfilingAdminOnly=0 and no extra capabilities. The binary is resolved inside
# the container at start, not from the host's install: /usr/local/bin/<tool> if
# it is there, otherwise the newest versioned copy (ncu under
# /opt/nvidia/nsight-compute/<version>/ncu; nsys also accepts
# /usr/local/cuda/bin/nsys, then /opt/nvidia/nsight-systems/<version>/nsys).
# Every profiled container also gets CUTEAFD_PROFILE_HOST (the physical host,
# never the container id). PROFILE_DIR=/abs/dir is created on each host, mounted
# at the same path and passed as CUTEAFD_PROFILE_DIR; writers name files by host
# and rank. wip-cards owns PROFILE_DIR and copies Spark files back.
# Arguments: the deployment plan JSON (its cross_device_graph_kernels fact
# selects the nsys graph-trace level) and the coordinator image (its nsys
# version decides whether that fact matters).
shared_profile_args() {
local profile_cross_device_graphs profile_nsys_version=""
profile_cross_device_graphs="$(jq -r '.cross_device_graph_kernels // false' <<<"$1")" ||
  release_die "deployment plan is not readable for profiling"
if [[ ",$(get PROFILE)," == *,nsys,* && "$profile_cross_device_graphs" == true ]]; then
  profile_nsys_version="$(release_profile_nsys_version "$2" "$(get PROFILE_NSYS_ROOT)")" || profile_nsys_version=""
fi
release_profile_docker_args "$(get PROFILE)" "$(get PROFILE_DIR)" "$(hostname -s)" "$(get PROFILE_SPARK)"
profile_args=(${RELEASE_PROFILE_ARGS[@]+"${RELEASE_PROFILE_ARGS[@]}"})
# Only the coordinator owns this observer; Spark workers must not subtract it.
if [[ -n "$(get PROFILE_DIR)" && -f "$(get PROFILE_DIR)/observer-context.json" ]]; then
  profile_args+=(-e "CUTEAFD_OBSERVER_CONTEXT_FILE=$(get PROFILE_DIR)/observer-context.json")
fi
release_profile_sample_args "$(get PROFILE)" "$(get PROFILE_EXPERT_INPUT_SAMPLE)" "$(get PROFILE_EXPERT_ROUTE_WEIGHTS)"
profile_args+=(${RELEASE_PROFILE_SAMPLE_ARGS[@]+"${RELEASE_PROFILE_SAMPLE_ARGS[@]}"})
RELEASE_PROFILE_NSYS_GRAPH_TRACE="$(get PROFILE_NSYS_GRAPH_TRACE)" \
RELEASE_PROFILE_CROSS_DEVICE_GRAPHS="$profile_cross_device_graphs" \
RELEASE_PROFILE_NSYS_VERSION="$profile_nsys_version" RELEASE_PROFILE_NSYS_ROOT="$(get PROFILE_NSYS_ROOT)" \
RELEASE_PROFILE_NSYS_CPU="$(get PROFILE_NSYS_CPU)" release_profile_wrapper "$(get PROFILE)" "$(get PROFILE_DIR)" "$(hostname -s)" coordinator \
  "$(get PROFILE_NCU_KERNEL)" "$(get PROFILE_NCU_COUNT)" "$(get PROFILE_NCU_SET)" "$(get PROFILE_NSYS_GPU_METRICS)" "$(get PROFILE_NCU_SKIP)"
profile_wrapper=(${RELEASE_PROFILE_WRAPPER[@]+"${RELEASE_PROFILE_WRAPPER[@]}"})
profile_wrapper_args=(${RELEASE_PROFILE_WRAPPER_DOCKER_ARGS[@]+"${RELEASE_PROFILE_WRAPPER_DOCKER_ARGS[@]}"})
[[ -z "$(get PROFILE_DIR)" ]] || { mkdir -p "$(get PROFILE_DIR)"; release_require_writable_state "$(get PROFILE_DIR)"; }
}
# Sets spark_profile_wrapper and spark_profile_wrapper_args for one Spark rank
# (empty unless PROFILE_SPARK selects it). Arguments: HOST RANK WORLD.
spark_profile_wrapper_for() {
release_profile_spark_wrapper "$(get PROFILE_SPARK)" "$(get PROFILE_SPARK_RANKS)" "$(get PROFILE_DIR)" "$1" "$2" "$3" \
  "$(get PROFILE_SPARK_NCU_KERNEL)" "$(get PROFILE_SPARK_NCU_COUNT)" "$(get PROFILE_SPARK_NCU_SET)" \
  "$(get PROFILE_SPARK_NCU_SKIP)" "$(get PROFILE_SPARK_NSYS_GPU_METRICS)"
spark_profile_wrapper=(${RELEASE_PROFILE_WRAPPER[@]+"${RELEASE_PROFILE_WRAPPER[@]}"})
spark_profile_wrapper_args=(${RELEASE_PROFILE_WRAPPER_DOCKER_ARGS[@]+"${RELEASE_PROFILE_WRAPPER_DOCKER_ARGS[@]}"})
}
lfm3_draft_revision=2e5428869729d8afd7824b06d88c531d06593a92
# Resolve the LFM3 snapshot and its own TP1 drafter once for both plan and serve.
shared_lfm3_args() {
  local primary_family="$1"
  if [[ "$(get ELASTIC_VMM off)" == on && "$primary_family" != qwen4 && "$primary_family" != qwen4_moe ]]; then
    release_die "ELASTIC_VMM=on is currently admitted only for qwen4/qwen4_moe (got $primary_family); set ELASTIC_VMM=off"
  fi
  lfm3_mount_args=()
  lfm3_args=()
  lfm3_enabled=0 lfm3_pinned=0
  lfm3_pool="" lfm3_max_concurrent="" lfm3_prefill_chunk="" lfm3_gpu_sel="" lfm3_rev="" lfm3_aliases=""
  lfm3_model_id="" lfm3_snapshot=""
  # Keep the primary snapshot and mount list intact while checking companions.
  local RELEASE_HUB_SNAPSHOT
  local -a RELEASE_HUB_MOUNTS
  local lfm3_spec rel="" draft_path=""
  lfm3_spec="$(get SIDECAR_LFM3 "")"
  if [[ -n "$lfm3_spec" && "$lfm3_spec" != off ]]; then
    [[ "$primary_family" != lfm3 ]] ||
      release_die "SIDECAR_LFM3 is unsupported when the primary family is already lfm3; set SIDECAR_LFM3=off"
    lfm3_enabled=1
    lfm3_pool="$(get SIDECAR_LFM3_POOL_TOKENS 131072)"
    lfm3_max_concurrent="$(get SIDECAR_LFM3_MAX_CONCURRENT 8)"
    lfm3_prefill_chunk="$(get SIDECAR_LFM3_PREFILL_CHUNK "")"
    lfm3_gpu_sel="$(get SIDECAR_LFM3_GPU auto)"
    lfm3_rev="$(get SIDECAR_LFM3_REVISION "")"
    lfm3_aliases="$(get SIDECAR_LFM3_ALIAS "")"

    lfm3_speculator="$(get SIDECAR_LFM3_SPECULATOR auto)"
    release_validate_sidecar_lfm3_values \
      "$lfm3_rev" "$lfm3_pool" "$lfm3_max_concurrent" "$lfm3_prefill_chunk" "$lfm3_gpu_sel" "$lfm3_aliases" "$lfm3_speculator"

    local default_lfm3_id="LiquidAI/LFM3-1.7B-NVFP4"
    local default_lfm3_rev="cfe4b5eabe33e828256f760f72c0af600ceff0ad"
    if [[ "$lfm3_spec" == on ]]; then
      lfm3_model_id="$default_lfm3_id"
      [[ -n "$lfm3_rev" ]] || lfm3_rev="$default_lfm3_rev"
    elif [[ "$lfm3_spec" == /* ]]; then
      lfm3_snapshot="$(release_resolve_bounded "$lfm3_spec")" || exit 2
      lfm3_model_id="$default_lfm3_id"
      lfm3_mount_args+=(-v "$lfm3_snapshot:$lfm3_snapshot:ro")
    elif [[ "$lfm3_spec" == */* && "$lfm3_spec" != *[[:space:]]* ]]; then
      lfm3_model_id="$lfm3_spec"
      if [[ -z "$lfm3_rev" && "$lfm3_model_id" == "$default_lfm3_id" ]]; then
        lfm3_rev="$default_lfm3_rev"
      fi
    else
      release_die "SIDECAR_LFM3 must be off, on, a Hugging Face repo ID (ORG/MODEL), or an absolute snapshot directory path"
    fi

    if [[ -z "$lfm3_snapshot" ]]; then
      if [[ -z "$lfm3_rev" ]]; then
        lfm3_rev="$(release_resolve_model_revision "$lfm3_model_id" "" "$hf_home")" ||
          release_die "SIDECAR_LFM3_REVISION is empty and the revision of $lfm3_model_id could not be resolved"
      fi
      [[ "$lfm3_rev" =~ ^[0-9a-f]{40,64}$ ]] ||
        release_die "resolved SIDECAR_LFM3_REVISION is not 40..64 lowercase hex: $lfm3_rev"
      rel="hub/models--${lfm3_model_id//\//--}/snapshots/$lfm3_rev"
      release_hub_mounts "$namespace_root" "$site_hub" "$hf_home" "$rel"
      lfm3_snapshot="$RELEASE_HUB_SNAPSHOT"
    fi
    lfm3_require_config "$lfm3_snapshot" "SIDECAR_LFM3 snapshot missing config.json: $lfm3_snapshot"
    [[ "$lfm3_gpu_sel" != rtx:* ]] || lfm3_pinned=1
    lfm3_args=(
      --sidecar-lfm3-snapshot "$lfm3_snapshot"
      --sidecar-lfm3-pool-tokens "$lfm3_pool"
      --sidecar-lfm3-max-sequences "$lfm3_max_concurrent"
    )
    [[ -z "$lfm3_prefill_chunk" ]] || lfm3_args+=(--sidecar-lfm3-prefill-rows "$lfm3_prefill_chunk")
    if [[ "$(get ELASTIC_VMM off)" == on ]]; then
      [[ "$lfm3_speculator" != dflash2 ]] || release_die "SIDECAR_LFM3_SPECULATOR=dflash2 requires ELASTIC_VMM=off"
      [[ "$lfm3_speculator" != auto ]] || echo "note: LFM3 sidecar serves without a drafter: ELASTIC_VMM has no drafter storage" >&2
      lfm3_speculator=off
    elif [[ "$lfm3_speculator" != off ]]; then
      lfm3_speculator=dflash2
      local draft_rel="hub/models--LiquidAI--LFM3-1.7B-DFlash2/snapshots/$lfm3_draft_revision"
      lfm3_require_config "$hf_home/$draft_rel" \
        "missing LFM3 sidecar drafter: run nest hf download LiquidAI/LFM3-1.7B-DFlash2 --revision $lfm3_draft_revision or set SIDECAR_LFM3_SPECULATOR=off"
      release_hub_mounts "$namespace_root" "$site_hub" "$hf_home" "$draft_rel"
      draft_path="$RELEASE_HUB_SNAPSHOT"
      lfm3_args+=(--sidecar-lfm3-draft "$draft_path")
    fi
    # A custom host HF_HOME can resolve outside the mounted namespace. Bind
    # that hub once at its real path so relative links into blobs still work.
    if [[ -n "$rel$draft_path" && "$site_hub" == 0 && "$hf_home" != "$container_hf_home" ]]; then
      local sidecar_hub
      sidecar_hub="$(release_resolve_bounded "$hf_home/hub")" || exit 2
      [[ "$sidecar_hub" == "$namespace_root/"* ]] || lfm3_mount_args+=(-v "$sidecar_hub:$sidecar_hub:ro")
    fi
    nest_snapshots_available "$lfm3_snapshot" ${draft_path:+"$draft_path"}
  fi
}

lfm3_require_config() {
  local status=0
  timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" test -f "$1/config.json" || status=$?
  case "$status" in
    0) ;;
    1) release_die "$2" ;;
    124|137) release_die "checkpoint unavailable: checking $1/config.json did not answer in time (SparkNest mount)" ;;
    *) release_die "checking $1/config.json failed (status $status)" ;;
  esac
}

shared_deployment_args() {
  readiness_args=(--require-ready)
  [[ -z "$wip_slot" ]] || readiness_args=()
  shared_lfm3_args "$1"
  shift
  if ((lfm3_enabled)) && [[ "$(get ELASTIC_VMM off)" != on ]]; then
    readiness_args+=("${lfm3_args[@]}")
    if [[ "$lfm3_speculator" == dflash2 ]]; then
      # A common logical memory cap can conceal different physical SM counts.
      local sms
      sms="$(release_cuda_device_values sms "$@")" || release_die "cannot query coordinator SM counts"
      readiness_args+=(--sidecar-lfm3-sms "$sms")
    fi
  fi
  local asr_spec tts_spec
  asr_spec="$(get SIDECAR_ASR "")"
  if [[ -n "$asr_spec" && "$asr_spec" != off ]]; then
    readiness_args+=(--sidecar-asr-pool-tokens "$(get SIDECAR_ASR_POOL_TOKENS 8192)")
  fi
  tts_spec="$(get SIDECAR_TTS "")"
  if [[ -n "$tts_spec" && "$tts_spec" != off ]]; then
    readiness_args+=(--sidecar-tts)
  fi
}

# Both deployment paths have already called release_reject_unused_keys. The
# family registry decides which reserves are supported. Build each device's
# arguments once so the plan charges exactly what the launch requests.
shared_graph_reserve_args() {
  local key value
  gpu_graph_env=()
  for key in GPU_GRAPH_RESERVE GPU_GRAPH_RESERVE_EXTRA GPU_GRAPH_RESERVE_EXTRA_CAP; do
    value="$(get "$key")"
    [[ -z "$value" ]] || gpu_graph_env+=(-e "CUTEAFD_$key=$value")
  done
  spark_graph_env=()
  value="$(get SPARK_GRAPH_RESERVE)"
  [[ -z "$value" ]] || spark_graph_env+=(-e "CUTEAFD_SPARK_GRAPH_RESERVE=$value")
  plan_profile_env=("${gpu_graph_env[@]}" "${spark_graph_env[@]}")
}
shared_graph_census_args() {
local graph_trace
graph_census_args=("${gpu_graph_env[@]}")
graph_policy_args=()
case "$(get GRAPH_PREWARM on)" in
  on) ;;
  # Rank-local sites capture lazily; spanning sites always prewarm (#2303).
  off) graph_policy_args+=(--graph-no-prewarm) ;;
  *) release_die 'GRAPH_PREWARM must be on or off' ;;
esac
graph_donor_always="$(get GRAPH_DONOR_ALWAYS off)"
case "$graph_donor_always" in
  on) graph_policy_args+=(--graph-donor-always) ;;
  off) ;;
  *) release_die 'GRAPH_DONOR_ALWAYS must be on or off' ;;
esac
graph_donor_cold_lag="$(get GRAPH_DONOR_COLD_LAG 0)"
[[ "$graph_donor_cold_lag" =~ ^[0-9]+$ ]] || release_die 'GRAPH_DONOR_COLD_LAG must be a non-negative integer'
if [[ "$graph_donor_cold_lag" =~ [1-9] ]]; then
  [[ "$graph_donor_always" == on ]] || release_die 'GRAPH_DONOR_COLD_LAG requires GRAPH_DONOR_ALWAYS=on when non-zero'
  graph_policy_args+=(--graph-donor-cold-lag "$graph_donor_cold_lag")
fi
graph_trace="$(get GRAPH_TRACE)"
if [[ -n "$graph_trace" ]]; then
  [[ "$graph_trace" == /* && -d "$(dirname "$graph_trace")" ]] || { printf '%s\n' 'GRAPH_TRACE needs an absolute path in an existing directory' >&2; exit 2; }
  graph_census_args+=(-v "$(dirname "$graph_trace"):/run/cuteafd-graph-trace" -e "CUTEAFD_GRAPH_TRACE=/run/cuteafd-graph-trace/$(basename "$graph_trace")")
fi
if [[ "${CUTEAFD_GRAPH_CENSUS:-}" == 1 ]]; then
  [[ -n "$wip_layout" ]] || { printf '%s\n' 'Graph census requires a WIP build' >&2; exit 2; }
  graph_census_args+=(-e CUTEAFD_GRAPH_CENSUS=1 -e 'RUST_LOG=info,cuteafd::graph_capture=debug')
  if [[ -n "${CUTEAFD_GRAPH_CENSUS_CONTROL:-}" ]]; then
    [[ "$CUTEAFD_GRAPH_CENSUS_CONTROL" == /* && -f "$CUTEAFD_GRAPH_CENSUS_CONTROL" ]] || { printf '%s\n' 'Graph census control must be an existing absolute file' >&2; exit 2; }
    # Mount its parent so atomic file replacement remains visible to the server.
    graph_census_args+=(-v "$(dirname "$CUTEAFD_GRAPH_CENSUS_CONTROL"):/run/cuteafd-graph-census:ro"
      -e "CUTEAFD_GRAPH_CENSUS_CONTROL=/run/cuteafd-graph-census/$(basename "$CUTEAFD_GRAPH_CENSUS_CONTROL")")
  fi
fi
if [[ -n "${CUTEAFD_GRAPH_EAGER:-}" ]]; then
  [[ -n "$wip_layout" ]] || { printf '%s\n' 'Graph eager override requires a WIP build' >&2; exit 2; }
  [[ "$CUTEAFD_GRAPH_EAGER" == layer_row ]] || { printf '%s\n' 'Graph eager override must be layer_row' >&2; exit 2; }
  [[ "${CUTEAFD_GRAPH_CENSUS:-}" != 1 ]] || { printf '%s\n' 'Graph eager A/B requires census timing disabled' >&2; exit 2; }
  graph_census_args+=(-e CUTEAFD_GRAPH_EAGER=layer_row)
fi
}
# The experts' decode use that earlier servers of this instance saved (#1744): the plan ranks partial layers by it as the
# server will. Only an existing file is mounted, so that Docker never creates the folder. Older images ignore the variable.
saved_use_plan_args() {
local boundary="$1" dir
dir="$(release_usage_dir "$2")" || exit 2
saved_use_mounts=()
[[ "$boundary" != off ]] && compgen -G "$dir/expert-use-*.json" >/dev/null || return 0
saved_use_mounts=(-v "$dir:/run/cuteafd/usage:ro" -e CUTEAFD_USAGE_DIR=/run/cuteafd/usage)
}
# API keys, the live console and usage records: arguments for the serve command
# (api_args) and the coordinator's mounts (api_mount_args), the same in every family.
# The in-server benchmark keeps its history (SQLite) on the host (bench_dir).
shared_api_state() {
local image="$1" api_instance="$2"
bench_dir="$HOME/.cache/cuteafd/bench"
# Share the host's checksum-verified fidelity references with the dashboard
# (no HF re-download, no 429s). Mounted outside /tmp/cuteafd-home: a bind mount
# there makes Docker create root-owned parents, and the non-root coordinator
# can then no longer create its placement handoff under that home.
fidelity_cache="$HOME/.cache/cuteafd/fidelity"
# A store deleted under a running container comes back root-owned (Docker
# recreates missing bind sources) and the dashboard then fails with EACCES.
# Every launch on this host shares these two, so a refusal here refuses them all:
# exit 78 tells wip-cards to end its turn instead of trying the other arms.
(release_require_owned_state "$bench_dir" "$fidelity_cache") || exit 78
mkdir -p "$fidelity_cache" "$bench_dir" || exit 78
release_require_writable_state "$bench_dir" || exit 78
release_require_writable_state --allow-read-only-files "$fidelity_cache" || exit 78
api_args=() api_mount_args=()
API_KEY_FILE="$(get API_KEY_FILE "${API_KEY_FILE:-}")"
ENABLE_BENCH="$(get ENABLE_BENCH on)"
release_prepare_api_key "$ENABLE_BENCH" "$api_instance"
usage="$(get USAGE on)"
case "$usage" in on|off) ;; *) echo "USAGE must be on or off" >&2; exit 2 ;; esac
console_supported=0
if release_console_supported "$image" "${wip_layout:+$wip_layout/bin/cuteafd}"; then
  console_supported=1
  release_prepare_console "$api_instance"
  release_require_writable_state "$USAGE_DIR"
  api_mount_args+=(--mount "type=bind,src=$CONSOLE_SECRET_FILE,dst=/run/cuteafd-console-secret,readonly" -v "$USAGE_DIR:/run/cuteafd/usage")
  api_args+=(--console-secret-file /run/cuteafd-console-secret --usage-dir /run/cuteafd/usage --usage "$usage")
  # Locked pages show the operator how to print the unlock link; never the secret.
  console_port="${ADDR:-${addr:-0.0.0.0:8000}}"
  api_mount_args+=(-e "CUTEAFD_CONSOLE_LINK_COMMAND=$(release_console_link_command "http://$(hostname):${console_port##*:}")")
fi
if [[ -n "$API_KEY_FILE" ]]; then
  [[ -f "$API_KEY_FILE" && -r "$API_KEY_FILE" ]] || { echo "API_KEY_FILE must name a readable file" >&2; exit 2; }
  API_KEY_FILE="$(readlink -f "$API_KEY_FILE")"
  api_mount_args+=(--mount "type=bind,src=$API_KEY_FILE,dst=/run/cuteafd-api-key,readonly")
  api_args+=(--api-key-file /run/cuteafd-api-key)
fi
# CONSOLE_ASSETS=on (WIP launches only) serves the dashboard pages and their
# shared assets from this checkout, re-read on every page load: edit, save,
# reload the browser, with no rebuild or restart. A release image always serves
# its compiled-in pages.
if [[ "$(get CONSOLE_ASSETS off)" == on ]]; then
  for asset_dir in cuteafd-api cuteafd-bench cuteafd-usage; do
    api_mount_args+=(--mount "type=bind,src=$repo_root/rust/crates/$asset_dir/assets,dst=/run/cuteafd-assets/$asset_dir,readonly")
  done
  api_mount_args+=(-e CUTEAFD_CONSOLE_PAGE=/run/cuteafd-assets/cuteafd-api/console.html
    -e CUTEAFD_CONSOLE_ASSETS=/run/cuteafd-assets/cuteafd-api
    -e CUTEAFD_BENCH_PAGE=/run/cuteafd-assets/cuteafd-bench/bench.html
    -e CUTEAFD_USAGE_PAGE=/run/cuteafd-assets/cuteafd-usage/usage.html)
fi
case "$ENABLE_BENCH" in
  on) api_args+=(--enable-bench) ;;
  off) ;;
  *) echo "ENABLE_BENCH must be on or off" >&2; exit 2 ;;
esac
# GATEWAY=off drops the Messages/Responses/Realtime routes; unset keeps the binary default (on).
gateway="$(get GATEWAY "")"
case "$gateway" in on|off) api_args+=(--gateway "$gateway") ;; "") ;; *) echo "GATEWAY must be on or off" >&2; exit 2 ;; esac
if ((${#sidecar_api_args[@]})); then
  api_args+=("${sidecar_api_args[@]}")
fi
if ((${#sidecar_mount_args[@]})); then
  api_mount_args+=("${sidecar_mount_args[@]}")
fi
}

# Opt-in sidecars (`SIDECAR_LFM3`, `SIDECAR_ASR`, and/or `SIDECAR_TTS`; default off -> zero args, zero overhead).
# Resolves snapshots, `SIDECAR_DEVICE` (`auto|rtx|spark|spark-idle`), and aliases, refuses
# unsupported Spark placement (LFM3 Phase A -> PR 2c) or self-sidecar on lfm3,
# and verifies Spark/RTX physical headroom alongside the primary deployment plan before any container starts.
sidecar_api_args=()
sidecar_mount_args=()
sidecar_auth_mount_args=()
sidecar_summary=""
sidecar_tts_summary=""
sidecar_spark_plan_hash=""
sidecar_spark_asr_rank=""
sidecar_spark_asr_port=""
sidecar_spark_asr_lane=""
sidecar_spark_asr_host=""
sidecar_spark_asr_plan_hash=""
sidecar_spark_asr_snapshot=""
sidecar_spark_asr_snapshot_rel=""
sidecar_spark_asr_model_id=""
sidecar_spark_asr_pool=""
sidecar_spark_asr_max_new=""
sidecar_spark_asr_sidecar_only=0
sidecar_spark_asr_dedicated=0
sidecar_spark_tts_rank=""
sidecar_spark_tts_port=""
sidecar_spark_tts_lane=""
sidecar_spark_tts_host=""
sidecar_spark_tts_plan_hash=""
sidecar_spark_tts_snapshot=""
sidecar_spark_tts_snapshot_rel=""
sidecar_spark_tts_model_id=""
sidecar_spark_tts_rev=""
sidecar_spark_tts_default_voice=""
sidecar_spark_tts_sidecar_only=0
sidecar_spark_tts_dedicated=0
sidecar_spark_auth_file=""
sidecar_spark_auth_dir=""
sidecar_spark_remote_auth_dir=""
sidecar_spark_remote_auth_file=""
sidecar_spark_remote_auth_token=""
sidecar_spark_auth_hosts=()

shared_sidecar_cleanup_auth_files() {
  local local_dir="${sidecar_spark_auth_dir:-}"
  local remote_dir="${sidecar_spark_remote_auth_dir:-}"
  local remote_token="${sidecar_spark_remote_auth_token:-}"
  local -a hosts=("${sidecar_spark_auth_hosts[@]+"${sidecar_spark_auth_hosts[@]}"}")
  sidecar_spark_auth_dir=""
  sidecar_spark_auth_file=""
  sidecar_spark_remote_auth_dir=""
  sidecar_spark_remote_auth_file=""
  sidecar_spark_remote_auth_token=""
  sidecar_spark_auth_hosts=()
  if [[ -n "$local_dir" && "$local_dir" =~ /cuteafd-sidecar-auth-[0-9a-f]{32}$ ]]; then
    rm -rf -- "$local_dir" 2>/dev/null || true
  fi
  if [[ -n "$remote_dir" && "$remote_dir" =~ ^/tmp/cuteafd-sidecar-auth-[0-9a-f]{32}$ && "$remote_token" =~ ^[0-9a-f]{32}$ ]]; then
    local host rm_cmd
    rm_cmd="if [ -f '$remote_dir/owner.token' ] && [ \"\$(cat '$remote_dir/owner.token' 2>/dev/null)\" = '$remote_token' ]; then rm -rf -- '$remote_dir'; fi"
    for host in "${hosts[@]+"${hosts[@]}"}"; do
      [[ -n "$host" ]] || continue
      if declare -F release_ssh >/dev/null 2>&1; then
        release_ssh -o ConnectTimeout=5 "$host" "$rm_cmd" >/dev/null || true
      else
        ssh -o ConnectTimeout=5 "$host" "$rm_cmd" >/dev/null || true
      fi
    done
  fi
}

shared_sidecar_prepare_auth_file() {
  [[ -n "$sidecar_spark_asr_rank" || -n "$sidecar_spark_tts_rank" ]] || return 0
  local -a unique_hosts=()
  local h
  for h in "$sidecar_spark_asr_host" "$sidecar_spark_tts_host"; do
    [[ -n "$h" ]] || continue
    if [[ " ${unique_hosts[*]-} " != *" $h "* ]]; then
      unique_hosts+=("$h")
    fi
  done
  ((${#unique_hosts[@]} > 0)) || return 0
  local auth_root="${TMPDIR:-/tmp}"
  auth_root="${auth_root%/}"
  [[ -n "$auth_root" ]] || auth_root="/tmp"
  local launch_id owner_token
  launch_id="$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  [[ "$launch_id" =~ ^[0-9a-f]{32}$ ]] || release_die "failed generating private sidecar auth launch id"
  owner_token="$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')"
  [[ "$owner_token" =~ ^[0-9a-f]{32}$ ]] || release_die "failed generating private sidecar auth owner token"
  local candidate_local_dir="$auth_root/cuteafd-sidecar-auth-${launch_id}"
  (umask 077 && mkdir -m 0700 "$candidate_local_dir") ||
    release_die "failed creating private sidecar auth directory $candidate_local_dir"
  # Record local auth dir only AFTER `mkdir` succeeds so traps never remove pre-existing paths.
  sidecar_spark_auth_dir="$candidate_local_dir"
  sidecar_spark_auth_file="$sidecar_spark_auth_dir/auth.key"
  (
    umask 077
    head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$sidecar_spark_auth_file"
    chmod 0600 "$sidecar_spark_auth_file"
  )
  sidecar_auth_mount_args=(-v "$sidecar_spark_auth_file:/run/cuteafd/sidecar/auth.key:ro")
  local remote_dir="/tmp/cuteafd-sidecar-auth-${launch_id}"
  local remote_file="$remote_dir/auth.key"
  # Record remote_dir + per-launch owner_token BEFORE SSH staging so ambiguous SSH failures
  # still trigger ownership-verified rollback (deleting ONLY if `owner.token` matches this launch,
  # never touching any pre-existing directory where `mkdir` failed).
  sidecar_spark_remote_auth_dir="$remote_dir"
  sidecar_spark_remote_auth_file="$remote_file"
  sidecar_spark_remote_auth_token="$owner_token"
  sidecar_spark_auth_hosts=()
  # Stage the 32-byte secret into a private per-launch 0700 directory over SSH stdin
  # (never in remote argv or logs, atomic `mkdir` refuses pre-existing paths/symlinks,
  # and `owner.token` binds ownership strictly to this launch).
  local stage_cmd="umask 077 && mkdir -m 0700 '$remote_dir' && { printf '%s\n' '$owner_token' > '$remote_dir/owner.token' && chmod 0600 '$remote_dir/owner.token' && install -m 0600 /dev/stdin '$remote_file' || { rm -rf -- '$remote_dir'; exit 1; }; }"
  for h in "${unique_hosts[@]}"; do
    sidecar_spark_auth_hosts+=("$h")
    if declare -F release_ssh >/dev/null 2>&1; then
      release_ssh "$h" "$stage_cmd" <"$sidecar_spark_auth_file" ||
        release_die "$h: failed staging 0600 CAFDSC03 sidecar auth secret"
    else
      ssh "$h" "$stage_cmd" <"$sidecar_spark_auth_file" ||
        release_die "$h: failed staging 0600 CAFDSC03 sidecar auth secret"
    fi
  done
}

shared_sidecar_args() {
  local primary_family="$1" deployment_json="$2" gpu_uuids_csv="$3"
  local configured_sparks="${4:-0}" expert_port_base="${5:-9100}"
  local spark_samples="${6:-}"
  sidecar_api_args=()
  sidecar_mount_args=()
  sidecar_auth_mount_args=()
  sidecar_summary=""
  sidecar_tts_summary=""
  sidecar_spark_plan_hash=""
  sidecar_spark_asr_rank=""
  sidecar_spark_asr_port=""
  sidecar_spark_asr_lane=""
  sidecar_spark_asr_host=""
  sidecar_spark_asr_plan_hash=""
  sidecar_spark_asr_snapshot=""
  sidecar_spark_asr_snapshot_rel=""
  sidecar_spark_asr_model_id=""
  sidecar_spark_asr_pool=""
  sidecar_spark_asr_max_new=""
  sidecar_spark_asr_sidecar_only=0
  sidecar_spark_asr_dedicated=0
  sidecar_spark_tts_rank=""
  sidecar_spark_tts_port=""
  sidecar_spark_tts_lane=""
  sidecar_spark_tts_host=""
  sidecar_spark_tts_plan_hash=""
  sidecar_spark_tts_snapshot=""
  sidecar_spark_tts_snapshot_rel=""
  sidecar_spark_tts_model_id=""
  sidecar_spark_tts_rev=""
  sidecar_spark_tts_default_voice=""
  sidecar_spark_tts_sidecar_only=0
  sidecar_spark_tts_dedicated=0
  sidecar_spark_auth_file=""
  sidecar_spark_auth_dir=""
  sidecar_spark_remote_auth_dir=""
  sidecar_spark_remote_auth_file=""
  sidecar_spark_remote_auth_token=""
  sidecar_spark_auth_hosts=()

  local sidecar_device
  sidecar_device="$(get SIDECAR_DEVICE auto)"
  [[ -n "$sidecar_device" ]] || sidecar_device=auto
  release_validate_sidecar_device_value "$sidecar_device"

  local -a extra=() reserved_args=() summary_parts=()
  ((${dry_run_total_capacity:-0} == 0)) || extra=(--total-capacity)

  local elastic_vmm elastic_slab_mib elastic_prefix_floor elastic_stage_timeout_ms elastic_min_dwell_ms elastic_idle_evict_ms
  elastic_vmm="$(get ELASTIC_VMM off)"
  elastic_slab_mib="$(get ELASTIC_VMM_SLAB_MIB "")"
  elastic_prefix_floor="$(get SIDECAR_PREFIX_FLOOR "")"
  elastic_stage_timeout_ms="$(get SIDECAR_STAGE_TIMEOUT_MS "")"
  elastic_min_dwell_ms="$(get ELASTIC_VMM_MIN_DWELL_MS "")"
  elastic_idle_evict_ms="$(get ELASTIC_VMM_IDLE_EVICT_MS "")"
  release_validate_elastic_vmm_values \
    "$elastic_vmm" "$elastic_slab_mib" "$elastic_prefix_floor" \
    "$elastic_stage_timeout_ms" "$elastic_min_dwell_ms" "$elastic_idle_evict_ms"
  elastic_slab_mib="${elastic_slab_mib:-16}"
  elastic_prefix_floor="${elastic_prefix_floor:-0.25}"
  elastic_stage_timeout_ms="${elastic_stage_timeout_ms:-2000}"
  elastic_min_dwell_ms="${elastic_min_dwell_ms:-5000}"
  elastic_idle_evict_ms="${elastic_idle_evict_ms:-60000}"

  if [[ "$elastic_vmm" == on ]]; then
    local proc_ver="${CUTEAFD_TEST_PROC_VERSION:-}"
    if [[ -z "$proc_ver" && -r /proc/version ]]; then
      proc_ver="$(cat /proc/version 2>/dev/null || true)"
    fi
    if [[ "${proc_ver,,}" == *microsoft* || "${proc_ver,,}" == *wsl* ]]; then
      release_die "ELASTIC_VMM=on is unsupported on WSL; set ELASTIC_VMM=off"
    fi
    if [[ "$(get HOST_CACHE_PLACEMENT auto)" == spark ]]; then
      release_die "ELASTIC_VMM=on is incompatible with HOST_CACHE_PLACEMENT=spark; use auto or local"
    fi
    if [[ "$gpu_uuids_csv" == *,* ]]; then
      release_die "ELASTIC_VMM=on is unsupported on multi-GPU TP2 layouts (PageOwners::Parity); use 1 RTX PRO 6000 or set ELASTIC_VMM=off"
    fi
  fi

  sidecar_mount_args+=("${lfm3_mount_args[@]}")
  # --- 2. Parse, validate & resolve Qwen3-ASR STT sidecar (`SIDECAR_ASR`, RTX or SM121 Spark) ---
  local asr_enabled=0 asr_pinned=0
  local asr_pool="" asr_max_new="" asr_gpu="" asr_rev="" asr_aliases=""
  local asr_model_id="" asr_snapshot="" asr_snapshot_rel="" asr_is_local_path=0
  local asr_spec
  asr_spec="$(get SIDECAR_ASR "")"
  if [[ -n "$asr_spec" && "$asr_spec" != off ]]; then
    asr_enabled=1
    asr_pool="$(get SIDECAR_ASR_POOL_TOKENS 8192)"
    asr_max_new="$(get SIDECAR_ASR_MAX_NEW_TOKENS 4096)"
    asr_gpu="$(get SIDECAR_ASR_GPU auto)"
    asr_rev="$(get SIDECAR_ASR_REVISION "")"
    asr_aliases="$(get SIDECAR_ASR_ALIAS "")"

    release_validate_sidecar_asr_values \
      "$asr_rev" "$asr_pool" "$asr_max_new" "$asr_gpu" "$asr_aliases"

    local default_asr_id="Qwen/Qwen3-ASR-0.6B"
    local default_asr_rev="5eb144179a02acc5e5ba31e748d22b0cf3e303b0"
    if [[ "$asr_spec" == on ]]; then
      asr_model_id="$default_asr_id"
      [[ -n "$asr_rev" ]] || asr_rev="$default_asr_rev"
    elif [[ "$asr_spec" == /* ]]; then
      asr_snapshot="$(release_resolve_bounded "$asr_spec")" || exit 2
      [[ -d "$asr_snapshot" ]] || release_die "SIDECAR_ASR local snapshot directory not found: $asr_spec"
      asr_model_id="$default_asr_id"
      asr_is_local_path=1
    elif [[ "$asr_spec" == */* && "$asr_spec" != *[[:space:]]* ]]; then
      asr_model_id="$asr_spec"
      if [[ -z "$asr_rev" && "$asr_model_id" == "$default_asr_id" ]]; then
        asr_rev="$default_asr_rev"
      fi
    else
      release_die "SIDECAR_ASR must be off, on, a Hugging Face repo ID (ORG/MODEL), or an absolute snapshot directory path"
    fi

    if [[ -z "$asr_snapshot" ]]; then
      if [[ -z "$asr_rev" ]]; then
        asr_rev="$(release_resolve_model_revision "$asr_model_id" "" "$hf_home")" ||
          release_die "SIDECAR_ASR_REVISION is empty and the revision of $asr_model_id could not be resolved"
      fi
      [[ "$asr_rev" =~ ^[0-9a-f]{40,64}$ ]] ||
        release_die "resolved SIDECAR_ASR_REVISION is not 40..64 lowercase hex: $asr_rev"
      asr_snapshot_rel="hub/models--${asr_model_id//\//--}/snapshots/$asr_rev"
      asr_snapshot="$(release_resolve_bounded "$hf_home/$asr_snapshot_rel")" || exit 2
      [[ -d "$asr_snapshot" ]] ||
        release_die "SIDECAR_ASR snapshot is missing: $asr_model_id@$asr_rev ($hf_home/$asr_snapshot_rel)"
    fi
    [[ "$asr_gpu" == rtx:* ]] && asr_pinned=1
  fi

  local tts_enabled=0 tts_pinned=0
  local tts_gpu_sel="" tts_rev="" tts_default_voice="" tts_aliases=""
  local tts_model_id="" tts_snapshot="" tts_snapshot_rel="" tts_is_local_path=0
  local tts_spec
  tts_spec="$(get SIDECAR_TTS "")"
  if [[ -n "$tts_spec" && "$tts_spec" != off ]]; then
    tts_enabled=1
    tts_gpu_sel="$(get SIDECAR_TTS_GPU auto)"
    tts_rev="$(get SIDECAR_TTS_REVISION "")"
    tts_default_voice="$(get SIDECAR_TTS_DEFAULT_VOICE vivian)"
    tts_aliases="$(get SIDECAR_TTS_ALIAS "")"

    release_validate_sidecar_tts_values \
      "$tts_rev" "$tts_gpu_sel" "$tts_default_voice" "$tts_aliases"

    local default_tts_id="Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"
    local default_tts_rev="85e237c12c027371202489a0ec509ded67b5e4b5"
    if [[ "$tts_spec" == on ]]; then
      tts_model_id="$default_tts_id"
      [[ -n "$tts_rev" ]] || tts_rev="$default_tts_rev"
    elif [[ "$tts_spec" == /* ]]; then
      tts_snapshot="$(release_resolve_bounded "$tts_spec")" || exit 2
      [[ -d "$tts_snapshot" ]] || release_die "SIDECAR_TTS local snapshot directory not found: $tts_spec"
      tts_model_id="$default_tts_id"
      tts_is_local_path=1
    elif [[ "$tts_spec" == */* && "$tts_spec" != *[[:space:]]* ]]; then
      tts_model_id="$tts_spec"
      if [[ -z "$tts_rev" && "$tts_model_id" == "$default_tts_id" ]]; then
        tts_rev="$default_tts_rev"
      fi
    else
      release_die "SIDECAR_TTS must be off, on, a Hugging Face repo ID (ORG/MODEL), or an absolute snapshot directory path"
    fi

    if [[ -z "$tts_snapshot" ]]; then
      if [[ -z "$tts_rev" ]]; then
        tts_rev="$(release_resolve_model_revision "$tts_model_id" "" "$hf_home")" ||
          release_die "SIDECAR_TTS_REVISION is empty and the revision of $tts_model_id could not be resolved"
      fi
      [[ "$tts_rev" =~ ^[0-9a-f]{40,64}$ ]] ||
        release_die "resolved SIDECAR_TTS_REVISION is not 40..64 lowercase hex: $tts_rev"
      tts_snapshot_rel="hub/models--${tts_model_id//\//--}/snapshots/$tts_rev"
      tts_snapshot="$(release_resolve_bounded "$hf_home/$tts_snapshot_rel")" || exit 2
      [[ -d "$tts_snapshot" ]] ||
        release_die "SIDECAR_TTS snapshot is missing: $tts_model_id@$tts_rev ($hf_home/$tts_snapshot_rel)"
    fi
    [[ "$tts_gpu_sel" == rtx:* ]] && tts_pinned=1
  fi

  if ((!lfm3_enabled && !asr_enabled && !tts_enabled)); then
    if [[ "$elastic_vmm" == on ]]; then
      sidecar_api_args=(
        --elastic-vmm on
        --elastic-vmm-slab-mib "$elastic_slab_mib"
        --sidecar-prefix-floor "$elastic_prefix_floor"
        --sidecar-stage-timeout-ms "$elastic_stage_timeout_ms"
        --elastic-vmm-min-dwell-ms "$elastic_min_dwell_ms"
        --elastic-vmm-idle-evict-ms "$elastic_idle_evict_ms"
      )
      sidecar_summary="elastic VMM primary KV enabled (slab=${elastic_slab_mib} MiB, prefix_floor=${elastic_prefix_floor}, no sidecar configured)"
    fi
    return 0
  fi

  # --- Phase 2: Admit explicitly pinned (`spark*` / `rtx:<idx>`) sidecars BEFORE `auto`/`rtx` ---
  # Follows `plan/sidecar.rs` RFC §3.2 order: explicit Spark pins (largest first: TTS -> ASR),
  # explicit RTX pins (LFM3 -> TTS -> ASR), then unpinned (TTS -> LFM3 -> ASR) so Spark-hosted
  # sidecars claim idle/shared Sparks with 0 B RTX delta and spread cleanly before co-hosting.
  local -a admit_order=()
  if ((tts_enabled)) && [[ "$tts_gpu_sel" == spark* ]]; then admit_order+=(tts); fi
  if ((asr_enabled)) && [[ "$asr_gpu" == spark* ]]; then admit_order+=(asr); fi
  ((lfm3_enabled && lfm3_pinned)) && admit_order+=(lfm3)
  ((tts_enabled && tts_pinned)) && admit_order+=(tts)
  ((asr_enabled && asr_pinned)) && admit_order+=(asr)
  if ((tts_enabled)) && [[ "$tts_gpu_sel" != spark* && "$tts_gpu_sel" != rtx:* ]]; then admit_order+=(tts); fi
  ((lfm3_enabled && !lfm3_pinned)) && admit_order+=(lfm3)
  if ((asr_enabled)) && [[ "$asr_gpu" != spark* && "$asr_gpu" != rtx:* ]]; then admit_order+=(asr); fi

  local lfm3_device="" lfm3_est_bytes=0 lfm3_est_mib="" lfm3_rem_mib="" lfm3_slot_mib="" lfm3_lend_mib=""
  local asr_placement="" asr_device="" asr_est_bytes=0 asr_est_mib="" asr_rem_mib="" asr_slot_mib="" asr_lend_mib=""
  local asr_admit_json=""
  local tts_placement="" tts_device="" tts_est_bytes=0 tts_est_mib="" tts_rem_mib="" tts_slot_mib="" tts_lend_mib=""
  local tts_admit_json="" tts_owner_bytes=""
  local -A rem_mib_by_device=()
  local -a non_lfm3_reserved_args=() reserved_spark_args=()
  local elastic_dummy_reserved=0
  local kind
  for kind in "${admit_order[@]}"; do
    if [[ "$kind" == lfm3 ]]; then
      local admit_json est_bytes
      local -a lfm3_extra=(--lfm3-speculator "$lfm3_speculator" --lfm3-prefill-rows "${lfm3_prefill_chunk:-4096}")
      if [[ "$elastic_vmm" == on ]]; then
        lfm3_extra=(--elastic-vmm --elastic-vmm-slab-mib "$elastic_slab_mib" --sidecar-prefix-floor "$elastic_prefix_floor")
        ((elastic_dummy_reserved == 0)) || lfm3_extra+=(--elastic-dummy-reserved)
      fi
      admit_json="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" sidecar-admit \
        --kind lfm3 --uuids "$gpu_uuids_csv" --deployment /dev/stdin \
        --sidecar-device "$sidecar_device" --gpu "$lfm3_gpu_sel" \
        --configured-sparks "$configured_sparks" \
        --pool-tokens "$lfm3_pool" --max-concurrent "$lfm3_max_concurrent" \
        ${reserved_args[@]+"${reserved_args[@]}"} \
        ${extra[@]+"${extra[@]}"} ${lfm3_extra[@]+"${lfm3_extra[@]}"} \
        ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"} <<<"$deployment_json")" || exit 2
      lfm3_device="$(jq -er '.logical_device' <<<"$admit_json")" || release_die "invalid sidecar admission JSON"
      est_bytes="$(jq -er '.estimated_bytes' <<<"$admit_json")"
      lfm3_est_bytes="$est_bytes"
      lfm3_est_mib="$(jq -er '(.estimated_bytes / 1048576) | ceil' <<<"$admit_json")"
      lfm3_rem_mib="$(jq -er '(.remaining_primary_kv_bytes / 1048576) | floor' <<<"$admit_json")"
      if [[ "$elastic_vmm" == on ]]; then
        lfm3_slot_mib="$(jq -er '(.elastic_slot_bytes / 1048576) | ceil' <<<"$admit_json")"
        lfm3_lend_mib="$(jq -er '(.lendable_kv_bytes / 1048576) | floor' <<<"$admit_json")"
        elastic_dummy_reserved=1
      fi
      reserved_args+=(--reserved-bytes "${lfm3_device}:${est_bytes}")
      rem_mib_by_device["$lfm3_device"]="$lfm3_rem_mib"
    elif [[ "$kind" == asr ]]; then
      local -a spark_sample_args=() asr_elastic_extra=()
      if [[ "$elastic_vmm" == on ]]; then
        asr_elastic_extra=(--elastic-vmm --elastic-vmm-slab-mib "$elastic_slab_mib" --sidecar-prefix-floor "$elastic_prefix_floor")
        ((elastic_dummy_reserved == 0)) || asr_elastic_extra+=(--elastic-dummy-reserved)
      fi
      if ((${dry_run_total_capacity:-0} == 0 && configured_sparks > 0)) && [[ "$asr_gpu" != rtx* && "$sidecar_device" != rtx ]]; then
        if [[ -z "$spark_samples" && "${dry_run:-0}" == 0 ]]; then
          local -a _sc_sample_hosts=()
          local _sr _sh
          for ((_sr = 0; _sr < configured_sparks; _sr++)); do
            _sh="$(get "SPARK_${_sr}_HOST" "")"
            [[ -n "$_sh" ]] || release_die "missing SPARK_${_sr}_HOST for configured Spark rank ${_sr} (configured_sparks=${configured_sparks}); cannot probe live Spark headroom for SIDECAR_ASR"
            _sc_sample_hosts+=("$_sh")
          done
          spark_samples="$(release_spark_memory_samples "${_sc_sample_hosts[@]}")" || exit 1
        fi
        [[ -z "$spark_samples" ]] || spark_sample_args=(--spark-memory-samples "$spark_samples")
      fi
      asr_admit_json="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" sidecar-admit \
        --kind asr --uuids "$gpu_uuids_csv" --deployment /dev/stdin \
        --sidecar-device "$sidecar_device" --gpu "$asr_gpu" \
        --configured-sparks "$configured_sparks" \
        --pool-tokens "$asr_pool" \
        ${spark_sample_args[@]+"${spark_sample_args[@]}"} \
        ${reserved_spark_args[@]+"${reserved_spark_args[@]}"} \
        ${reserved_args[@]+"${reserved_args[@]}"} \
        ${extra[@]+"${extra[@]}"} ${asr_elastic_extra[@]+"${asr_elastic_extra[@]}"} \
        ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"} <<<"$deployment_json")" || exit 2
      asr_placement="$(jq -er '.placement // "rtx"' <<<"$asr_admit_json")" || release_die "invalid ASR sidecar admission JSON"
      if [[ "$asr_placement" == spark ]]; then
        local _asr_sr _asr_sb
        _asr_sr="$(jq -er '.spark_rank' <<<"$asr_admit_json")"
        _asr_sb="$(jq -er '.estimated_bytes' <<<"$asr_admit_json")"
        reserved_spark_args+=(--reserved-spark-rank "${_asr_sr}:${_asr_sb}:1")
      else
        asr_device="$(jq -er '.logical_device' <<<"$asr_admit_json")" || release_die "invalid ASR sidecar admission JSON"
        asr_est_bytes="$(jq -er '.estimated_bytes' <<<"$asr_admit_json")"
        asr_est_mib="$(jq -er '(.estimated_bytes / 1048576) | ceil' <<<"$asr_admit_json")"
        asr_rem_mib="$(jq -er '(.remaining_primary_kv_bytes / 1048576) | floor' <<<"$asr_admit_json")"
        if [[ "$elastic_vmm" == on ]]; then
          asr_slot_mib="$(jq -er '(.elastic_slot_bytes / 1048576) | ceil' <<<"$asr_admit_json")"
          asr_lend_mib="$(jq -er '(.lendable_kv_bytes / 1048576) | floor' <<<"$asr_admit_json")"
          elastic_dummy_reserved=1
        fi
        reserved_args+=(--reserved-bytes "${asr_device}:${asr_est_bytes}")
        non_lfm3_reserved_args+=(--reserved-bytes "${asr_device}:${asr_est_bytes}")
        rem_mib_by_device["$asr_device"]="$asr_rem_mib"
      fi
    else
      local -a tts_spark_sample_args=() tts_elastic_extra=()
      if [[ "$elastic_vmm" == on ]]; then
        tts_elastic_extra=(--elastic-vmm --elastic-vmm-slab-mib "$elastic_slab_mib" --sidecar-prefix-floor "$elastic_prefix_floor")
        ((elastic_dummy_reserved == 0)) || tts_elastic_extra+=(--elastic-dummy-reserved)
      fi
      if ((${dry_run_total_capacity:-0} == 0 && configured_sparks > 0)) && [[ "$tts_gpu_sel" != rtx* && "$sidecar_device" != rtx ]]; then
        if [[ -z "$spark_samples" && "${dry_run:-0}" == 0 ]]; then
          local -a _tts_sample_hosts=()
          local _tsr _tsh
          for ((_tsr = 0; _tsr < configured_sparks; _tsr++)); do
            _tsh="$(get "SPARK_${_tsr}_HOST" "")"
            [[ -n "$_tsh" ]] || release_die "missing SPARK_${_tsr}_HOST for configured Spark rank ${_tsr} (configured_sparks=${configured_sparks}); cannot probe live Spark headroom for SIDECAR_TTS"
            _tts_sample_hosts+=("$_tsh")
          done
          spark_samples="$(release_spark_memory_samples "${_tts_sample_hosts[@]}")" || exit 1
        fi
        [[ -z "$spark_samples" ]] || tts_spark_sample_args=(--spark-memory-samples "$spark_samples")
      fi
      tts_admit_json="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" sidecar-admit \
        --kind tts --uuids "$gpu_uuids_csv" --deployment /dev/stdin \
        --sidecar-device "$sidecar_device" --gpu "$tts_gpu_sel" \
        --configured-sparks "$configured_sparks" \
        ${tts_spark_sample_args[@]+"${tts_spark_sample_args[@]}"} \
        ${reserved_spark_args[@]+"${reserved_spark_args[@]}"} \
        ${reserved_args[@]+"${reserved_args[@]}"} \
        ${extra[@]+"${extra[@]}"} ${tts_elastic_extra[@]+"${tts_elastic_extra[@]}"} \
        ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"} <<<"$deployment_json")" || exit 2
      tts_placement="$(jq -er '.placement // "rtx"' <<<"$tts_admit_json")" || release_die "invalid TTS sidecar admission JSON"
      if [[ "$tts_placement" == spark ]]; then
        local _tts_sr _tts_sb
        _tts_sr="$(jq -er '.spark_rank' <<<"$tts_admit_json")"
        _tts_sb="$(jq -er '.estimated_bytes' <<<"$tts_admit_json")"
        reserved_spark_args+=(--reserved-spark-rank "${_tts_sr}:${_tts_sb}:1")
      else
        local tts_native_check_bytes
        tts_device="$(jq -er '.logical_device' <<<"$tts_admit_json")" || release_die "invalid TTS sidecar admission JSON"
        tts_est_bytes="$(jq -er '.estimated_bytes' <<<"$tts_admit_json")"
        tts_native_check_bytes="$(jq -er '.native_ledger_bytes // .estimated_bytes' <<<"$tts_admit_json")"
        tts_owner_bytes="$(jq -ce '.owner_bytes | select((add) == $total)' --argjson total "$tts_native_check_bytes" <<<"$tts_admit_json")" ||
          release_die "TTS owner charges do not match admission"
        tts_est_mib="$(jq -er '(.estimated_bytes / 1048576) | ceil' <<<"$tts_admit_json")"
        tts_rem_mib="$(jq -er '(.remaining_primary_kv_bytes / 1048576) | floor' <<<"$tts_admit_json")"
        if [[ "$elastic_vmm" == on ]]; then
          tts_slot_mib="$(jq -er '(.elastic_slot_bytes / 1048576) | ceil' <<<"$tts_admit_json")"
          tts_lend_mib="$(jq -er '(.lendable_kv_bytes / 1048576) | floor' <<<"$tts_admit_json")"
          elastic_dummy_reserved=1
        fi
        reserved_args+=(--reserved-bytes "${tts_device}:${tts_est_bytes}")
        non_lfm3_reserved_args+=(--reserved-bytes "${tts_device}:${tts_est_bytes}")
        rem_mib_by_device["$tts_device"]="$tts_rem_mib"
      fi
    fi
  done

  # Recheck elastic RTX sidecars against the final cumulative static reserves
  # on the same GPU (e.g., TTS admitted before LFM3's 122 MiB graph reserve),
  # never double-counting any sidecar's own static reserve or the shared dummy slab.
  if [[ "$elastic_vmm" == on ]]; then
    if ((lfm3_enabled)) && ((${#non_lfm3_reserved_args[@]} > 0)); then
      local recheck_json
      local -a lfm3_recheck_extra=(--elastic-vmm --elastic-vmm-slab-mib "$elastic_slab_mib" --sidecar-prefix-floor "$elastic_prefix_floor")
      ((asr_est_bytes + tts_est_bytes == 0)) || lfm3_recheck_extra+=(--elastic-dummy-reserved)
      recheck_json="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" sidecar-admit \
        --kind lfm3 --uuids "$gpu_uuids_csv" --deployment /dev/stdin --gpu "rtx:${lfm3_device}" \
        --pool-tokens "$lfm3_pool" --max-concurrent "$lfm3_max_concurrent" \
        "${non_lfm3_reserved_args[@]}" \
        ${extra[@]+"${extra[@]}"} "${lfm3_recheck_extra[@]}" \
        ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"} <<<"$deployment_json")" || exit 2
      lfm3_rem_mib="$(jq -er '(.remaining_primary_kv_bytes / 1048576) | floor' <<<"$recheck_json")"
      lfm3_slot_mib="$(jq -er '(.elastic_slot_bytes / 1048576) | ceil' <<<"$recheck_json")"
      lfm3_lend_mib="$(jq -er '(.lendable_kv_bytes / 1048576) | floor' <<<"$recheck_json")"
      rem_mib_by_device["$lfm3_device"]="$lfm3_rem_mib"
    fi
    if ((tts_enabled)) && [[ "$tts_placement" != spark ]] && ((lfm3_enabled && lfm3_est_bytes > 0)); then
      local tts_recheck_json
      local -a tts_recheck_extra=(--elastic-vmm --elastic-vmm-slab-mib "$elastic_slab_mib" --sidecar-prefix-floor "$elastic_prefix_floor" --elastic-dummy-reserved)
      local tts_other_bytes=$((lfm3_est_bytes + asr_est_bytes))
      tts_recheck_json="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" sidecar-admit \
        --kind tts --uuids "$gpu_uuids_csv" --deployment /dev/stdin --gpu "rtx:${tts_device}" \
        --reserved-bytes "${tts_device}:${tts_other_bytes}" \
        ${extra[@]+"${extra[@]}"} "${tts_recheck_extra[@]}" \
        ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"} <<<"$deployment_json")" || exit 2
      tts_rem_mib="$(jq -er '(.remaining_primary_kv_bytes / 1048576) | floor' <<<"$tts_recheck_json")"
      tts_slot_mib="$(jq -er '(.elastic_slot_bytes / 1048576) | ceil' <<<"$tts_recheck_json")"
      tts_lend_mib="$(jq -er '(.lendable_kv_bytes / 1048576) | floor' <<<"$tts_recheck_json")"
      rem_mib_by_device["$tts_device"]="$tts_rem_mib"
    fi
    if ((asr_enabled)) && [[ "$asr_placement" != spark ]] && ((lfm3_enabled && lfm3_est_bytes > 0)); then
      local asr_recheck_json
      local -a asr_recheck_extra=(--elastic-vmm --elastic-vmm-slab-mib "$elastic_slab_mib" --sidecar-prefix-floor "$elastic_prefix_floor" --elastic-dummy-reserved)
      local asr_other_bytes=$((lfm3_est_bytes + tts_est_bytes))
      asr_recheck_json="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" sidecar-admit \
        --kind asr --uuids "$gpu_uuids_csv" --deployment /dev/stdin --gpu "rtx:${asr_device}" \
        --pool-tokens "$asr_pool" \
        --reserved-bytes "${asr_device}:${asr_other_bytes}" \
        ${extra[@]+"${extra[@]}"} "${asr_recheck_extra[@]}" \
        ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"} <<<"$deployment_json")" || exit 2
      asr_rem_mib="$(jq -er '(.remaining_primary_kv_bytes / 1048576) | floor' <<<"$asr_recheck_json")"
      asr_slot_mib="$(jq -er '(.elastic_slot_bytes / 1048576) | ceil' <<<"$asr_recheck_json")"
      asr_lend_mib="$(jq -er '(.lendable_kv_bytes / 1048576) | floor' <<<"$asr_recheck_json")"
      rem_mib_by_device["$asr_device"]="$asr_rem_mib"
    fi
  fi

  # --- Phase 3: Enforce in-process RTX constraints & emit deterministic sidecar flags ---
  # In-process coordinator RTX Qwen3-ASR supports single-GPU (1xRTX) and 2-card TP2 (2xRTX)
  # primary launches via shared GpuTurn fairness (>2 coordinator RTX GPUs fail closed);
  # Spark-hosted remote ASR/TTS run over TCP CAFDSC03 without touching coordinator RTX contexts.
  local -a primary_gpu_uuids=()
  if [[ -n "$gpu_uuids_csv" ]]; then
    IFS=',' read -r -a primary_gpu_uuids <<<"$gpu_uuids_csv"
  fi
  if ((asr_enabled)) && [[ "$asr_placement" != spark ]] && ((${#primary_gpu_uuids[@]} > 2)); then
    release_die "SIDECAR_ASR supports single-GPU (1xRTX) and 2-card TP2 (2xRTX) primary launches only (selected ${#primary_gpu_uuids[@]} coordinator RTX GPUs)"
  fi
  if ((lfm3_enabled)); then
    sidecar_api_args+=("${lfm3_args[@]}" --sidecar-lfm3-model-id "$lfm3_model_id" --sidecar-lfm3-device "$lfm3_device")
    [[ -z "$lfm3_aliases" ]] || sidecar_api_args+=(--sidecar-lfm3-alias "$lfm3_aliases")
  fi

  # Resolve Spark sidecar endpoints and compute one canonical `sidecar_spark_plan_hash`
  # matching `plan/sidecar.rs::compute_sidecar_plan_hash` across all Spark-hosted sidecars.
  local sidecar_port_offset=3
  [[ "$primary_family" != deepseek_v41 ]] || sidecar_port_offset=103
  local spark_sidecar_port=$((expert_port_base + sidecar_port_offset))

  local asr_rank="" asr_est_bytes="" asr_deduction_bytes="" asr_native_bytes="" asr_blas_bytes="" asr_reason=""
  local asr_sidecar_only_flag=0 asr_dedicated_flag=0 asr_lane="" asr_host="" asr_port=""
  if ((asr_enabled)) && [[ "$asr_placement" == spark ]]; then
    asr_rank="$(jq -er '.spark_rank' <<<"$asr_admit_json")"
    asr_est_bytes="$(jq -er '.estimated_bytes' <<<"$asr_admit_json")"
    asr_est_mib="$(jq -er '(.estimated_bytes / 1048576) | ceil' <<<"$asr_admit_json")"
    asr_deduction_bytes="$(jq -er '.deduction_bytes' <<<"$asr_admit_json")"
    asr_native_bytes="$(jq -er '.native_ledger_bytes' <<<"$asr_admit_json")"
    asr_blas_bytes="$(jq -er '.blas_bytes' <<<"$asr_admit_json")"
    asr_reason="$(jq -er '.reason' <<<"$asr_admit_json")"
    asr_sidecar_only_flag="$(jq -r 'if .sidecar_only then 1 else 0 end' <<<"$asr_admit_json")"
    asr_dedicated_flag="$(jq -r 'if .truly_dedicated then 1 else 0 end' <<<"$asr_admit_json")"
    asr_host="$(get "SPARK_${asr_rank}_HOST" "")"
    asr_lane="$(get "SPARK_${asr_rank}_LANE_A" "")"
    [[ -n "$asr_host" && -n "$asr_lane" ]] ||
      release_die "Spark ASR rank $asr_rank has no configured SPARK_${asr_rank}_HOST / SPARK_${asr_rank}_LANE_A"
    asr_port="$spark_sidecar_port"
  fi

  local tts_rank="" tts_spark_est_bytes="" tts_deduction_bytes="" tts_native_bytes="" tts_blas_bytes="" tts_reason=""
  local tts_sidecar_only_flag=0 tts_dedicated_flag=0 tts_lane="" tts_host="" tts_port=""
  if ((tts_enabled)) && [[ "$tts_placement" == spark ]]; then
    tts_rank="$(jq -er '.spark_rank' <<<"$tts_admit_json")"
    tts_spark_est_bytes="$(jq -er '.estimated_bytes' <<<"$tts_admit_json")"
    tts_est_mib="$(jq -er '(.estimated_bytes / 1048576) | ceil' <<<"$tts_admit_json")"
    tts_deduction_bytes="$(jq -er '.deduction_bytes' <<<"$tts_admit_json")"
    tts_native_bytes="$(jq -er '.native_ledger_bytes' <<<"$tts_admit_json")"
    tts_blas_bytes="$(jq -er '.blas_bytes' <<<"$tts_admit_json")"
    tts_reason="$(jq -er '.reason' <<<"$tts_admit_json")"
    tts_sidecar_only_flag="$(jq -r 'if .sidecar_only then 1 else 0 end' <<<"$tts_admit_json")"
    tts_dedicated_flag="$(jq -r 'if .truly_dedicated then 1 else 0 end' <<<"$tts_admit_json")"
    tts_host="$(get "SPARK_${tts_rank}_HOST" "")"
    tts_lane="$(get "SPARK_${tts_rank}_LANE_A" "")"
    [[ -n "$tts_host" && -n "$tts_lane" ]] ||
      release_die "Spark TTS rank $tts_rank has no configured SPARK_${tts_rank}_HOST / SPARK_${tts_rank}_LANE_A"
    tts_port="$spark_sidecar_port"
  fi

  if [[ -n "$asr_rank" || -n "$tts_rank" ]]; then
    local -a plan_hash_rows=()
    if [[ -n "$tts_rank" ]]; then
      plan_hash_rows+=("$(printf '%04d 0 %06d qwen3-tts|%s|rank=%s|port=%s|pool=0|max_new=0|native=%s|total=%s' \
        "$tts_rank" "$tts_port" "$tts_model_id" "$tts_rank" "$tts_port" "$tts_native_bytes" "$tts_spark_est_bytes")")
    fi
    if [[ -n "$asr_rank" ]]; then
      plan_hash_rows+=("$(printf '%04d 2 %06d qwen3-asr|%s|rank=%s|port=%s|pool=%s|max_new=%s|native=%s|total=%s' \
        "$asr_rank" "$asr_port" "$asr_model_id" "$asr_rank" "$asr_port" "$asr_pool" "$asr_max_new" "$asr_native_bytes" "$asr_est_bytes")")
    fi
    sidecar_spark_plan_hash="$({
      printf 'cuteafd-sidecar-plan-v1\n'
      printf '%s\n' "${plan_hash_rows[@]}" | LC_ALL=C sort | sed 's/^[^ ]* [^ ]* [^ ]* //'
    } | sha256sum | awk '{print $1}')"
  fi

  local asr_spark_summary=""
  if ((asr_enabled)); then
    if [[ "$asr_placement" == spark ]]; then
      sidecar_spark_asr_rank="$asr_rank"
      sidecar_spark_asr_port="$asr_port"
      sidecar_spark_asr_lane="$asr_lane"
      sidecar_spark_asr_host="$asr_host"
      sidecar_spark_asr_plan_hash="$sidecar_spark_plan_hash"
      sidecar_spark_asr_snapshot="$asr_snapshot"
      sidecar_spark_asr_snapshot_rel="$asr_snapshot_rel"
      sidecar_spark_asr_model_id="$asr_model_id"
      sidecar_spark_asr_pool="$asr_pool"
      sidecar_spark_asr_max_new="$asr_max_new"
      sidecar_spark_asr_sidecar_only="$asr_sidecar_only_flag"
      sidecar_spark_asr_dedicated="$asr_dedicated_flag"

      sidecar_api_args+=(
        --sidecar-asr-peer "${asr_lane}:${asr_port}"
        --sidecar-asr-auth-file /run/cuteafd/sidecar/auth.key
        --sidecar-asr-plan-hash "$sidecar_spark_plan_hash"
        --sidecar-asr-spark-rank "$asr_rank"
        --sidecar-asr-model-id "$asr_model_id"
        --sidecar-asr-pool-tokens "$asr_pool"
        --sidecar-asr-max-new-tokens "$asr_max_new"
        --sidecar-asr-deduction-bytes "$asr_deduction_bytes"
        --sidecar-asr-native-ledger-bytes "$asr_native_bytes"
        --sidecar-asr-blas-bytes "$asr_blas_bytes"
        --sidecar-asr-placement-reason "$asr_reason"
      )
      ((asr_sidecar_only_flag == 0)) || sidecar_api_args+=(--sidecar-asr-sidecar-only)
      ((asr_dedicated_flag == 0)) || sidecar_api_args+=(--sidecar-asr-dedicated)
      [[ -z "$asr_aliases" ]] || sidecar_api_args+=(--sidecar-asr-alias "$asr_aliases")
      asr_spark_summary="$asr_model_id on Spark rank $asr_rank ($asr_host, ${asr_lane}:${asr_port}, pool=$asr_pool, max_new_tokens=$asr_max_new, ~${asr_est_mib} MiB SM121, 0 B RTX KV delta)"
    else
      ((asr_is_local_path == 0)) || sidecar_mount_args+=(-v "$asr_snapshot:$asr_snapshot:ro")
      sidecar_api_args+=(
        --sidecar-asr-snapshot "$asr_snapshot"
        --sidecar-asr-model-id "$asr_model_id"
        --sidecar-asr-device "$asr_device"
        --sidecar-asr-pool-tokens "$asr_pool"
        --sidecar-asr-max-new-tokens "$asr_max_new"
      )
      [[ -z "$asr_aliases" ]] || sidecar_api_args+=(--sidecar-asr-alias "$asr_aliases")
    fi
  fi

  if ((tts_enabled)); then
    if [[ "$tts_placement" == spark ]]; then
      sidecar_spark_tts_rank="$tts_rank"
      sidecar_spark_tts_port="$tts_port"
      sidecar_spark_tts_lane="$tts_lane"
      sidecar_spark_tts_host="$tts_host"
      sidecar_spark_tts_plan_hash="$sidecar_spark_plan_hash"
      sidecar_spark_tts_snapshot="$tts_snapshot"
      sidecar_spark_tts_snapshot_rel="$tts_snapshot_rel"
      sidecar_spark_tts_model_id="$tts_model_id"
      sidecar_spark_tts_rev="$tts_rev"
      sidecar_spark_tts_default_voice="$tts_default_voice"
      sidecar_spark_tts_sidecar_only="$tts_sidecar_only_flag"
      sidecar_spark_tts_dedicated="$tts_dedicated_flag"

      sidecar_api_args+=(
        --sidecar-tts-peer "${tts_lane}:${tts_port}"
        --sidecar-tts-auth-file /run/cuteafd/sidecar/auth.key
        --sidecar-tts-plan-hash "$sidecar_spark_plan_hash"
        --sidecar-tts-spark-rank "$tts_rank"
        --sidecar-tts-model-id "$tts_model_id"
        --sidecar-tts-default-voice "$tts_default_voice"
        --sidecar-tts-deduction-bytes "$tts_deduction_bytes"
        --sidecar-tts-native-ledger-bytes "$tts_native_bytes"
        --sidecar-tts-blas-bytes "$tts_blas_bytes"
        --sidecar-tts-placement-reason "$tts_reason"
      )
      [[ -z "$tts_rev" ]] || sidecar_api_args+=(--sidecar-tts-revision "$tts_rev")
      ((tts_sidecar_only_flag == 0)) || sidecar_api_args+=(--sidecar-tts-sidecar-only)
      ((tts_dedicated_flag == 0)) || sidecar_api_args+=(--sidecar-tts-dedicated)
      [[ -z "$tts_aliases" ]] || sidecar_api_args+=(--sidecar-tts-alias "$tts_aliases")
      sidecar_tts_summary="$tts_model_id on Spark rank $tts_rank ($tts_host, ${tts_lane}:${tts_port}, default_voice=$tts_default_voice, ~${tts_est_mib} MiB SM121, 0 B RTX KV delta)"
    else
      ((tts_is_local_path == 0)) || sidecar_mount_args+=(-v "$tts_snapshot:$tts_snapshot:ro")
      sidecar_api_args+=(
        --sidecar-tts-snapshot "$tts_snapshot"
        --sidecar-tts-model-id "$tts_model_id"
        --sidecar-tts-device "$tts_device"
        --sidecar-tts-owner-bytes "$tts_owner_bytes"
        --sidecar-tts-default-voice "$tts_default_voice"
      )
      [[ -z "$tts_aliases" ]] || sidecar_api_args+=(--sidecar-tts-alias "$tts_aliases")
      if [[ "$elastic_vmm" == on ]]; then
        sidecar_tts_summary="$tts_model_id on logical GPU $tts_device via ELASTIC_VMM (default_voice=$tts_default_voice, static reserve ~${tts_est_mib} MiB, elastic slot ${tts_slot_mib} MiB from ${tts_lend_mib} MiB lendable primary KV, slab=${elastic_slab_mib} MiB)"
      else
        sidecar_tts_summary="$tts_model_id on logical GPU $tts_device (default_voice=$tts_default_voice, ~${tts_est_mib} MiB in-process, ~${tts_rem_mib} MiB primary KV headroom left)"
      fi
    fi
  fi

  if [[ "$elastic_vmm" == on ]]; then
    sidecar_api_args+=(
      --elastic-vmm on
      --elastic-vmm-slab-mib "$elastic_slab_mib"
      --sidecar-prefix-floor "$elastic_prefix_floor"
      --sidecar-stage-timeout-ms "$elastic_stage_timeout_ms"
      --elastic-vmm-min-dwell-ms "$elastic_min_dwell_ms"
      --elastic-vmm-idle-evict-ms "$elastic_idle_evict_ms"
    )
  fi

  if ((lfm3_enabled && asr_enabled)) && [[ "$asr_placement" != spark && "$lfm3_device" == "$asr_device" && "$elastic_vmm" != on ]]; then
    local asr_dev_rem_mib="${rem_mib_by_device["$asr_device"]:-$asr_rem_mib}"
    summary_parts+=(
      "$lfm3_model_id on logical GPU $lfm3_device (pool=$lfm3_pool, max_concurrent=$lfm3_max_concurrent, speculator=$lfm3_speculator, ~${lfm3_est_mib} MiB in-process)"
      "$asr_model_id on logical GPU $asr_device (pool=$asr_pool, max_new_tokens=$asr_max_new, ~${asr_est_mib} MiB in-process; ~${asr_dev_rem_mib} MiB cumulative primary KV headroom left on logical GPU $asr_device)"
    )
  else
    if ((lfm3_enabled)); then
      if [[ "$elastic_vmm" == on ]]; then
        summary_parts+=("$lfm3_model_id on logical GPU $lfm3_device via ELASTIC_VMM (pool=$lfm3_pool, max_concurrent=$lfm3_max_concurrent, static reserve ~${lfm3_est_mib} MiB, elastic slot ${lfm3_slot_mib} MiB from ${lfm3_lend_mib} MiB lendable primary KV, slab=${elastic_slab_mib} MiB)")
      else
        summary_parts+=("$lfm3_model_id on logical GPU $lfm3_device (pool=$lfm3_pool, max_concurrent=$lfm3_max_concurrent, speculator=$lfm3_speculator, ~${lfm3_est_mib} MiB in-process, ~${lfm3_rem_mib} MiB primary KV headroom left)")
      fi
    fi
    if ((asr_enabled)); then
      if [[ "$asr_placement" == spark ]]; then
        summary_parts+=("$asr_spark_summary")
      elif [[ "$elastic_vmm" == on ]]; then
        summary_parts+=("$asr_model_id on logical GPU $asr_device via ELASTIC_VMM (pool=$asr_pool, max_new_tokens=$asr_max_new, static reserve ~${asr_est_mib} MiB, elastic slot ${asr_slot_mib} MiB from ${asr_lend_mib} MiB lendable primary KV, slab=${elastic_slab_mib} MiB)")
      else
        local asr_dev_rem_mib="${rem_mib_by_device["$asr_device"]:-$asr_rem_mib}"
        summary_parts+=("$asr_model_id on logical GPU $asr_device (pool=$asr_pool, max_new_tokens=$asr_max_new, ~${asr_est_mib} MiB in-process, ~${asr_dev_rem_mib} MiB primary KV headroom left)")
      fi
    fi
  fi
  if ((tts_enabled)); then
    summary_parts+=("$sidecar_tts_summary")
  fi

  local part
  for part in "${summary_parts[@]}"; do
    sidecar_summary+="${sidecar_summary:+; }$part"
  done
  # Re-resolve coordinator CUDA_MODULE_LOADING now that Spark vs RTX ASR placement is final
  # (remote Spark ASR does not run in-process on coordinator RTX and does not force EAGER).
  shared_module_loading_args resolved
}

# CUDA_MODULE_LOADING (LAZY or EAGER; unset: the CUDA default, LAZY), coordinator
# only. A lazily loaded kernel's first launch waits for the device to idle, which
# never happens behind a stream wait only the engine thread releases (a cold 5090
# card hung in a first-shape cuBLAS draft GEMM). EAGER loads every library kernel
# at startup instead: about 17 s and 212 MiB more on an RTX 5090.
# When any in-process coordinator sidecar (`SIDECAR_LFM3`, RTX `SIDECAR_ASR`, or
# `SIDECAR_TTS`) or `ELASTIC_VMM=on` is enabled, unset automatically defaults to EAGER
# so CUDA modules load before primary KV sizing and never deadlock a live primary
# decode behind a stream wait; explicit LAZY fails closed. Remote Spark ASR
# (`sidecar_spark_asr_rank`) does not force coordinator EAGER.
coordinator_module_loading_args=()
shared_module_loading_args() {
  local phase="${1:-early}"
  local mode lfm3_spec asr_spec tts_spec elastic_vmm sidecar_active=0
  mode="$(get CUDA_MODULE_LOADING "")"
  lfm3_spec="$(get SIDECAR_LFM3 "")"
  asr_spec="$(get SIDECAR_ASR "")"
  tts_spec="$(get SIDECAR_TTS "")"
  elastic_vmm="$(get ELASTIC_VMM off)"
  [[ -n "$lfm3_spec" && "$lfm3_spec" != off ]] && sidecar_active=1
  if [[ -n "$asr_spec" && "$asr_spec" != off ]]; then
    if [[ "$phase" == resolved ]]; then
      [[ -n "$sidecar_spark_asr_rank" ]] || sidecar_active=1
    else
      local asr_gpu_hint sidecar_dev_hint
      asr_gpu_hint="$(get SIDECAR_ASR_GPU auto)"
      sidecar_dev_hint="$(get SIDECAR_DEVICE auto)"
      # Only treat ASR as unambiguously in-process RTX during the early phase;
      # defer ambiguous `auto` placement until `resolved` so idle Spark placement
      # can still run with explicit `CUDA_MODULE_LOADING=LAZY` on the coordinator.
      if [[ "$asr_gpu_hint" == rtx* ]] || [[ "$asr_gpu_hint" == auto && "$sidecar_dev_hint" == rtx ]]; then
        sidecar_active=1
      fi
    fi
  fi
  if [[ -n "$tts_spec" && "$tts_spec" != off ]]; then
    if [[ "$phase" == resolved ]]; then
      [[ -n "$sidecar_spark_tts_rank" ]] || sidecar_active=1
    else
      local tts_gpu_hint sidecar_dev_hint_tts
      tts_gpu_hint="$(get SIDECAR_TTS_GPU auto)"
      sidecar_dev_hint_tts="$(get SIDECAR_DEVICE auto)"
      # Only treat TTS as unambiguously in-process RTX during the early phase;
      # defer ambiguous `auto` placement until `resolved` so idle Spark placement
      # can still run with explicit `CUDA_MODULE_LOADING=LAZY` on the coordinator.
      if [[ "$tts_gpu_hint" == rtx* ]] || [[ "$tts_gpu_hint" == auto && "$sidecar_dev_hint_tts" == rtx ]]; then
        sidecar_active=1
      fi
    fi
  fi
  [[ "$elastic_vmm" == on ]] && sidecar_active=1
  coordinator_module_loading_args=()
  case "$mode" in
    "")
      if ((sidecar_active)); then
        coordinator_module_loading_args=(-e "CUDA_MODULE_LOADING=EAGER")
      fi
      ;;
    LAZY)
      if ((sidecar_active)); then
        if [[ -n "$lfm3_spec" && "$lfm3_spec" != off && ( -z "$asr_spec" || "$asr_spec" == off ) && ( -z "$tts_spec" || "$tts_spec" == off ) ]]; then
          release_die "CUDA_MODULE_LOADING=LAZY cannot be combined with SIDECAR_LFM3=$lfm3_spec: in-process sidecars require CUDA_MODULE_LOADING=EAGER so CUDA modules load before primary KV sizing and never deadlock a live primary decode behind a stream wait; unset CUDA_MODULE_LOADING or set CUDA_MODULE_LOADING=EAGER"
        elif [[ "$elastic_vmm" == on && ( -z "$lfm3_spec" || "$lfm3_spec" == off ) && ( -z "$asr_spec" || "$asr_spec" == off ) && ( -z "$tts_spec" || "$tts_spec" == off ) ]]; then
          release_die "CUDA_MODULE_LOADING=LAZY cannot be combined with ELASTIC_VMM=on: elastic VMM requires CUDA_MODULE_LOADING=EAGER; unset CUDA_MODULE_LOADING or set CUDA_MODULE_LOADING=EAGER"
        else
          release_die "CUDA_MODULE_LOADING=LAZY cannot be combined with in-process sidecars; unset CUDA_MODULE_LOADING or set CUDA_MODULE_LOADING=EAGER"
        fi
      fi
      coordinator_module_loading_args=(-e "CUDA_MODULE_LOADING=LAZY")
      ;;
    EAGER)
      coordinator_module_loading_args=(-e "CUDA_MODULE_LOADING=EAGER")
      ;;
    *)
      release_die "CUDA_MODULE_LOADING must be LAZY or EAGER"
      ;;
  esac
}

shared_surface_unqualified_work_warnings() {
  local container="$1" logs="" lines=""
  logs="$(docker logs "$container" 2>&1)" || return 0
  lines="$(grep -F '[UNQUALIFIED_WORK]' <<<"$logs" || true)"
  [[ -z "$lines" ]] || printf '%s\n' "$lines" >&2
}

v41_deployment_plan() {
  # A restarting server can write its first usage file when it stops.
  # Resolve mounts afresh for both preflight and final admission.
  local -a saved_use_mounts
  saved_use_plan_args "$v41_expert_swap_boundary" "${INSTANCE:-default}"
  docker run --rm --network none ${plan_profile_env[@]+"${plan_profile_env[@]}"} "${count_mounts[@]}" ${saved_use_mounts[@]+"${saved_use_mounts[@]}"} "${lfm3_mount_args[@]}" "$COORDINATOR_DOCKER_INFERENCE" \
  "${count_command[@]}" plan "$v41_snapshot" --fp8-prefill "$(get FP8_PREFILL auto)" --vision "$VISION" --audio "$AUDIO" \
  --deployment "${readiness_args[@]}" "${count_args[@]}" "${exl3_plan_args[@]}" --rtx "$RELEASE_RTX_GPUS" \
  "${plan_memory_args[@]}" ${v41_cap_args[@]+"${v41_cap_args[@]}"} \
  --pool-tokens "$count_pool" --prefill-rows "$count_prefill" --max-context-tokens "$MAX_CONTEXT_TOKENS" \
  --concurrency "$CONCURRENCY" --prefix-cache-entries "$PREFIX_CACHE_ENTRIES" "${v41_mark_args[@]}" --host-cache-bytes "$HOST_CACHE_BYTES"
}
v41_require_heads() {
  jq -e '.report.attention_placement == "heads"' <<<"$1" >/dev/null ||
    release_die "DeepSeek V4.1 deployment did not admit ATTENTION_PLACEMENT=heads"
}

# ---------------------------------------------------------------------------
# DeepSeek V4.1 (serve-native). Its launch differs from the other families in
# the release loader it validates with (scripts/lib/release-common.sh), its
# coordinator-first placement handoff, Spark TP role attestation, the
# fingerprint (CUTEAFD_RELEASE_CONFIG_SHA256) and readiness on the advertised
# model. Every launch feature shared with the other families (speculation
# trace and policy switches, profile wrappers, graph census, thermal sampler,
# probe dumps, Spark intake, console text, API keys and console, serving
# identity) comes from the shared helpers above, so it reaches V4.1 with no
# V4.1 code. Engram tables need no mount of their own: they are read from the
# checkpoint under the full namespace mount, kept local on raptor by sparknest
# (ENGRAM_WARM below optionally warms them into the page cache after readiness).
# ---------------------------------------------------------------------------
launch_deepseek_v41() {
# V4.1 has no audio tower. Refuse explicit requests before its plan or serve
# can start any containers; the shared automatic default does not apply.
local AUDIO requested_audio
requested_audio="$(get AUDIO off)"
[[ "$requested_audio" == off ]] || release_die "AUDIO=$requested_audio is unsupported for DeepSeek V4.1; use AUDIO=off"
# The release loader validates every key (run.sh --set overrides are in $config).
if ((dry_run)); then
  release_load_config "$config" dry-run
else
  release_load_config "$config" serve
fi
AUDIO=off
release_memory_args memory_policy_args release_memory_variable
release_memory_args plan_memory_args release_memory_variable GPU_MEMORY_CAP
release_memory_args spark_memory_args release_memory_variable GPU_MEMORY_CAP GPU_RESERVE FAMILY_RESERVE MEMORY_PADDING GRAPH_DISABLE_LOW_MEM KV_TARGET_TOKENS KV_MIN_TOKENS KV_MAX_TOKENS
# V4.1 serves its established ranges until its runtime consumes solver placement.
attention_placement="${ATTENTION_PLACEMENT:-auto}"
release_check_attention_placement "$attention_placement" deepseek_v41
case "$EMBEDDING" in host|gpu) ;; *) release_die "EMBEDDING must be host or gpu" ;; esac
if [[ -n "$wip_slot" ]]; then
  [[ "$wip_slot" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || release_die "invalid WIP slot name: $wip_slot"
  # WIP artifacts run inside the development images with a release-shaped
  # /opt/cuteafd layout bind-mounted from a per-host staging directory.
  COORDINATOR_DOCKER_INFERENCE="$COORDINATOR_DOCKER_DEV"
  SPARK_EXPERT_DOCKER_INFERENCE="$SPARK_EXPERT_DOCKER_DEV"
fi
release_validate_tp2_options
[[ -z "$HTTP_QUEUE_DEPTH" || ( "$HTTP_QUEUE_DEPTH" =~ ^[1-9][0-9]*$ && "$HTTP_QUEUE_DEPTH" -le 4096 ) ]] || release_die "HTTP_QUEUE_DEPTH must be in 1..4096"
[[ "$HTTP_QUEUE_WAIT_MS" =~ ^[0-9]+$ ]] || release_die "HTTP_QUEUE_WAIT_MS must be non-negative"
[[ "$HOST_CACHE_BYTES" == auto || "$HOST_CACHE_BYTES" =~ ^[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?$ ]] || release_die "HOST_CACHE_BYTES must be auto, 0, or a byte size"
# HOST_CACHE_PLACEMENT (auto|local|spark; default auto): local pins coordinator host RAM;
# auto prefers coordinator pinned RAM whenever host admission fits the quota, and promotes to
# Spark remote-arena/kv when local host admission cannot fit the quota, Spark attic fits without
# starving ENGRAM_PLACEMENT=auto, and RDMA + GPUDirect dma-buf checks pass (emitting
# [UNQUALIFIED_WORK] on promotion, and falling back cleanly to off with full host-off GPU
# prefix snapshots if live Spark setup/attach fails before commit or after confirmed cleanup); explicit spark attaches 2 MiB-striped Spark remote-arena/kv arenas
# first per SPARK_ADMISSION_ORDER via GPUDirect dma-buf RDMA
# (forwarded to `serve-native --host-cache-placement` below; all non-V4.1 families reject spark).
v41_host_cache_placement="$(get HOST_CACHE_PLACEMENT auto)"
case "$v41_host_cache_placement" in auto|local|spark) ;; *) release_die "HOST_CACHE_PLACEMENT must be auto, local or spark" ;; esac
[[ "$v41_host_cache_placement" != spark || "$SPARK_COUNT" -gt 0 ]] ||
  release_die "HOST_CACHE_PLACEMENT=spark requires at least one Spark peer"
release_kv_tier_normalize "$(get KV_TIER off)" v41_kv_tier
[[ "$v41_kv_tier" != spark && "$v41_kv_tier" != spark-ddr5 || "$SPARK_COUNT" -gt 0 ]] ||
  release_die "KV_TIER=$v41_kv_tier requires at least one Spark peer"
case "$SPECULATOR" in auto|dspark|off) ;; *) release_die "SPECULATOR must be auto, dspark or off for DeepSeek V4.1" ;; esac
# Unset follows DRAFT_POLICY over the drafter's native seven-token block.
draft_length="$DRAFT_LENGTH"
[[ -z "$draft_length" || "$draft_length" =~ ^[1-9][0-9]*$ ]] ||
  release_die "DRAFT_LENGTH must be a positive integer"
shared_draft_policy_args
release_validate_verbs_device_map
# V41_FP8_HEAD: unset/auto is resolved once by the shared loader parser to
# packed (exact BF16 target weights, coarse dSpark plane), on one or two RTX.
# all keeps one E4M3 copy, off retains BF16, draft retains BF16 plus draft FP8.
# Forward the same unresolved setting to planner and server; do not duplicate
# their representation policy in the launcher.
v41_fp8_head_args=()
case "${V41_FP8_HEAD:-}" in
  "") ;;
  auto|off|draft|all|packed)
    [[ -z "${CUTEAFD_V41_FP8_HEAD:-}" || "$CUTEAFD_V41_FP8_HEAD" == "$V41_FP8_HEAD" ]] ||
      release_die "V41_FP8_HEAD=$V41_FP8_HEAD conflicts with CUTEAFD_V41_FP8_HEAD=$CUTEAFD_V41_FP8_HEAD in the environment; set one"
    v41_fp8_head_args=(-e "CUTEAFD_V41_FP8_HEAD=$V41_FP8_HEAD") ;;
  *) release_die "V41_FP8_HEAD must be auto, off, draft, all or packed" ;;
esac
# CUDA_MODULE_LOADING (LAZY or EAGER; unset defaults to EAGER when SIDECAR_LFM3 is
# active, else the CUDA default LAZY), coordinator only.
shared_module_loading_args
v41_module_loading_args=(${coordinator_module_loading_args[@]+"${coordinator_module_loading_args[@]}"})
# L2_PREFETCH (off, auto = 3/4 of the L2, or MiB; unset: off): one-lane decode and
# verify passes pull the next layer's weights into L2 while each layer's routed
# experts are on the Sparks (serve-native --l2-prefetch).
v41_l2_prefetch="$(get L2_PREFETCH)"
[[ -z "$v41_l2_prefetch" || "$v41_l2_prefetch" =~ ^(off|auto|[0-9]+)$ ]] ||
  release_die "L2_PREFETCH must be off, auto or a MiB count"
# ENGRAM_WARM (on|off; default off): after readiness, read both Engram tables once
# into the page cache on a background thread (serve-native --engram-warm), for hosts
# with RAM for the tables whose checkpoint store has slow random reads.
# MAPPED_SCALE_PRELOAD_GIB (auto or GiB; default auto) controls host memory preload for
# mapped Engram tables: `auto` applies an 8 GiB cap to preload ONLY separate split
# per-row scale tensors when Engram stays local, the host has at least 64 GB of RAM
# installed (MemTotal >= 60 GiB), and scales fit after fixed host owners and local host
# cache (never preloads full row tables, never pushes HOST_CACHE_PLACEMENT=auto to
# Sparks, lets ENGRAM_PLACEMENT=auto promote to Sparks, and is allowed with
# ENGRAM_PLACEMENT=spark); explicit `0` disables preload; an explicit positive GiB cap
# that holds every table (about 189 GiB for the official checkpoint) loads them all
# before readiness, while a smaller positive cap that holds the scales (~6 GiB /
# ~1.43 GiB FITQ 2.0) preloads those alone.
v41_mapped_scale_preload_gib="$(get MAPPED_SCALE_PRELOAD_GIB auto)"
[[ "$v41_mapped_scale_preload_gib" == auto || "$v41_mapped_scale_preload_gib" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] ||
  release_die "MAPPED_SCALE_PRELOAD_GIB must be auto or a non-negative number ($v41_mapped_scale_preload_gib)"
v41_engram_warm="$(get ENGRAM_WARM off)"
case "$v41_engram_warm" in on|off) ;; *) release_die "ENGRAM_WARM must be on or off" ;; esac
# ENGRAM_PLACEMENT (auto|local|spark; default auto): auto is fit-driven across all Spark
# topologies (SPARK_COUNT > 0) with ABI-supported 264 B/row FP8/StridedPLE Engram tables,
# using Spark RemoteArenas whenever local preload leaves Engram bytes un-preloaded,
# ENGRAM_WARM=off, Spark leftovers fit after remote-arena/kv, all Spark peers share one
# coordinator RDMA endpoint, and every Spark commits (staying local on shortfall/ABI/routing
# limits, or falling back to mapped-only local on Spark decline; verified 1x RTX 96 GB + 4x Spark
# FP8/StridedPLE cells promote silently, unverified cells emit [UNQUALIFIED_WORK]). Explicit spark
# refuses ENGRAM_WARM=on, SPARK_COUNT=0, and explicit nonzero MAPPED_SCALE_PRELOAD_GIB (RFC #425 R2 §5, #810, #1684).
v41_engram_placement="$(get ENGRAM_PLACEMENT auto)"
case "$v41_engram_placement" in auto|local|spark) ;; *) release_die "ENGRAM_PLACEMENT must be auto, local or spark" ;; esac
v41_expert_swap_boundary="$(get EXPERT_SWAP_BOUNDARY off)"
release_validate_expert_swap_boundary "$v41_expert_swap_boundary"
v41_expert_swap_boundary_args=()
if [[ "$v41_expert_swap_boundary" != off ]]; then
  v41_expert_swap_boundary_args=(--expert-swap-boundary "$v41_expert_swap_boundary")
fi
[[ "$v41_engram_placement" != spark || "$v41_engram_warm" != on ]] ||
  release_die "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
[[ "$v41_engram_placement" != spark || "$v41_mapped_scale_preload_gib" == auto || "$v41_mapped_scale_preload_gib" =~ ^(0+([.]0*)?|[.]0+)$ ]] ||
  release_die "ENGRAM_PLACEMENT=spark cannot be combined with nonzero MAPPED_SCALE_PRELOAD_GIB ($v41_mapped_scale_preload_gib); set MAPPED_SCALE_PRELOAD_GIB=0 or auto"
[[ "$v41_engram_placement" != spark || "$SPARK_COUNT" -gt 0 ]] ||
  release_die "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
case "$RTX_GPUS" in auto|1|2) ;; *) release_die "RTX_GPUS must be auto, 1, or 2" ;; esac
[[ "$RTX_EXPERT_LAYERS" == auto || "$RTX_EXPERT_LAYERS" == all || "$RTX_EXPERT_LAYERS" =~ ^[0-9]+$ ]] ||
  release_die "DeepSeek V4.1 RTX_EXPERT_LAYERS must be auto, all or a non-negative layer count"
# V4.1 has 40 routed-expert layers, so `all` is exactly 40 here.
[[ "$RTX_EXPERT_LAYERS" != all ]] || RTX_EXPERT_LAYERS=40
((!RELEASE_CONCURRENCY_EXPLICIT)) || [[ "$CONCURRENCY" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || release_die "CONCURRENCY must be in 1..64"
[[ "$PREFIX_CACHE_ENTRIES" == auto || "$PREFIX_CACHE_ENTRIES" =~ ^[0-9]+$ ]] || release_die "PREFIX_CACHE_ENTRIES must be auto or non-negative"
# The plan never raises V4.1's mark budget: its marks are small. A set one reaches the plan and the server.
local -a v41_mark_args
release_mark_args v41_mark_args "$(get PREFIX_CACHE_MARK_MIB)"
[[ "$MAX_CONTEXT_TOKENS" == auto ]] || { [[ "$MAX_CONTEXT_TOKENS" =~ ^[1-9][0-9]{0,6}$ ]] && ((MAX_CONTEXT_TOKENS <= 1048576)); } || release_die "MAX_CONTEXT_TOKENS must be auto or in 1..1048576"
[[ "$MAX_OUTPUT_TOKENS" =~ ^-?[0-9]+$ ]] || release_die "MAX_OUTPUT_TOKENS must be an integer (<= 0: bounded only by the context)"
[[ "$PREFILL_BATCH_TOKENS" =~ ^[0-9]+$ ]] && ((PREFILL_BATCH_TOKENS >= 80 && PREFILL_BATCH_TOKENS <= 4096)) || release_die "PREFILL_BATCH_TOKENS must be in 80..4096"
[[ -z "$KV_POOL_SIZE" || "$KV_POOL_SIZE" =~ ^[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?$ ]] || release_die "KV_POOL_SIZE has an invalid unit"
((restart == 0 || dry_run == 0)) || release_die "--restart and --dry-run are mutually exclusive"

# Resolve the one SSH option set used by every remote step below: preflight reads,
# expert launch, readiness polling and the EXIT cleanup. Placed after argument,
# config and value validation so a mistyped CUTEAFD_RELEASE_SSH_CONFIG fails before
# any host is contacted, and before the daemon/image checks so --dry-run and every
# action share one answer. Stock resolution stays the default.
release_configure_ssh_transport

for tool in docker ssh curl jq ss nvidia-smi sha256sum python3; do release_need "$tool"; done
docker info >/dev/null 2>&1 || release_die "local Docker daemon is unavailable"
docker image inspect "$COORDINATOR_DOCKER_INFERENCE" >/dev/null 2>&1 ||
  release_die "coordinator image is missing: $COORDINATOR_DOCKER_INFERENCE (pull the published pair, or build it with a config whose COORDINATOR_DOCKER_INFERENCE names this tag)"
hf_home="${HF_HOME:-$namespace_root/hf-home}"
release_resolve_local_model_revision "$hf_home"
# COORDINATOR_GPUS (ordered, primary first) or the lowest-index GPU is logical
# GPU 0; with an explicit pair, the selection below checks that pair and never
# substitutes the free-memory pick.
release_resolve_coordinator_gpus "$COORDINATOR_GPUS" "$RTX_GPUS"
profile_bytes="$(release_cuda_total_bytes "$RELEASE_COORDINATOR_GPU_UUID")" || release_die "cannot query coordinator CUDA capacity"
profile="$(release_coordinator_profile "$profile_bytes" "$GPU_MEMORY_CAP")" || release_die "cannot resolve coordinator capacity profile"
read -r profile_cap default_concurrency <<<"$profile"
((RELEASE_CONCURRENCY_EXPLICIT)) || CONCURRENCY="$default_concurrency"
[[ "$PREFIX_CACHE_ENTRIES" != auto ]] || PREFIX_CACHE_ENTRIES=$((CONCURRENCY <= 16 ? 20 : (5 * CONCURRENCY + 3) / 4))
if ((profile_cap <= 32 << 30)); then
  if [[ -z "${cfg_overrides[EMBEDDING]:-}" ]] && ! grep -Eq '^[[:space:]]*EMBEDDING[[:space:]]*=[[:space:]]*[^#[:space:]]' "$config"; then
    EMBEDDING=host
  fi
fi
snapshot_rel="hub/models--${RELEASE_MODEL_ID//\//--}/snapshots/$RELEASE_MODEL_REVISION"
release_hub_mounts "$namespace_root" "$site_hub" "$hf_home" "$snapshot_rel"
namespace_mount_args=("${RELEASE_HUB_MOUNTS[@]}")
# The snapshot release_hub_mounts resolved under its bound (#692): resolving it
# again would run outside any timeout. The availability check needs the resolved
# path for its mount test; it runs before any checkpoint file is read, and the
# planner and the coordinator get the same path.
v41_snapshot="$RELEASE_HUB_SNAPSHOT"
nest_snapshots_available "$v41_snapshot"
v41_quant_method="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" \
  jq -r '.quantization_config.quant_method // empty' "$v41_snapshot/config.json")" ||
  release_die "checkpoint unavailable: reading $hf_home/$snapshot_rel/config.json failed or did not answer in time"
[[ "$SPECULATOR" != auto ]] || SPECULATOR=dspark
# A FITQ 2.0 package stores its drafter in BF16, which the engine does not run.
if [[ "$v41_quant_method" == fitq && "$SPECULATOR" == dspark ]]; then
  v41_drafter_select "$RELEASE_MODEL_ID"
elif [[ -n "$(get SPECULATOR_MODEL_ID)$(get SPECULATOR_MODEL_REVISION)" ]]; then
  # A drafter that would never run is a mistake in the config; the planner refuses it with the same words.
  v41_no_drafter="drafts with its own dSpark"
  [[ "$SPECULATOR" == dspark ]] || v41_no_drafter="does not draft with SPECULATOR=$SPECULATOR"
  release_die "$RELEASE_MODEL_ID $v41_no_drafter; unset SPECULATOR_MODEL_ID and SPECULATOR_MODEL_REVISION"
fi
# An EXL3 checkpoint has no Engram tables. Spark workers read no Engram tensor.
if [[ "$v41_quant_method" == exl3 ]]; then
  # The planner's refusal (v41_catalog/exl3.rs), before --restart stops anything.
  [[ "$v41_engram_placement" != spark ]] ||
    release_die "ENGRAM_PLACEMENT=spark is unsupported for an EXL3 checkpoint: its Engram tables come from a companion checkpoint that only the coordinator opens; use ENGRAM_PLACEMENT=local"
  engram_source_select "$RELEASE_MODEL_ID" "$V41_ENGRAM_MODEL" "$V41_ENGRAM_MODEL_REVISION"
else
  engram_source_refuse "$RELEASE_MODEL_ID"
fi
coordinator="$RELEASE_COORDINATOR_CONTAINER_NAME"
spark_prefix="$RELEASE_SPARK_CONTAINER_PREFIX"
[[ "$TP2_DSPARK_EXPERTS" != on || "$SPECULATOR" == dspark ]] || release_die "TP2_DSPARK_EXPERTS requires dSpark"

RELEASE_RECLAIM_ARGS=()
((restart == 0)) || release_coordinator_reclaim_args "$coordinator"
expert_format=native
model_is_nvfp4="$(jq -r '.quantization_config.moe_quant_algo // empty' "$hf_home/$snapshot_rel/config.json" 2>/dev/null || true)"
[[ "$model_is_nvfp4" == "NVFP4" ]] && expert_format=nvfp4
gpu_selection_mode="$RTX_GPUS"
# A 32 GB card serves V4.1 alone unless the operator explicitly named a pair in COORDINATOR_GPUS.
if [[ "$gpu_selection_mode" == auto && ( "$COORDINATOR_GPUS" != *,* || "${RELEASE_COORDINATOR_GPUS_EXPLICIT:-1}" == 0 ) ]] &&
  ((profile_cap <= 32 << 30)); then
  gpu_selection_mode=1
  if ((RELEASE_MANAGED_LEASE)) && [[ "${RELEASE_COORDINATOR_GPUS_EXPLICIT:-0}" == 0 && "$COORDINATOR_GPUS" == *,* ]]; then
    COORDINATOR_GPUS="${RELEASE_LEASE_GPUS[0]}"
  fi
fi
compact_selection_args=()
((dry_run_total_capacity == 0)) && [[ -z "$dry_run_card_memory_sample_abs" ]] || compact_selection_args+=(--total-capacity)
# Exact VRAM and RTX_EXPERT_LAYERS admission run in `cuteafd plan --deployment`
# and `release_admit_coordinator_gpus` below; `select` resolves GPUs and P2P only.
gpu_selection="$(python3 "$repo_root/scripts/lib/coordinator-gpus.py" select \
  --selectors "$COORDINATOR_GPUS" \
  --mode "$gpu_selection_mode" \
  "${compact_selection_args[@]}" ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"})" || exit 2
RELEASE_RTX_GPUS="$(jq -r '.count' <<<"$gpu_selection")"
if [[ "$attention_placement" == heads && "$RELEASE_RTX_GPUS" == 2 ]]; then
  TP2_ATTENTION=on
fi
if [[ "$v41_quant_method" == fitq && "$RELEASE_RTX_GPUS" == 2 && "$RTX_EXPERT_LAYERS" =~ ^0+$ && "$v41_expert_swap_boundary" == off ]]; then
  release_die "V4.1 FITQ TP2 FFN execution requires at least one local routed layer. Set RTX_EXPERT_LAYERS=auto or 1, or use RTX_GPUS=1"
fi
release_resolve_tp2_dspark_experts deepseek_v41 "$RELEASE_RTX_GPUS"
if release_tp2_enabled; then
  ((RELEASE_RTX_GPUS == 2)) || release_die "TP2 options require two selected RTX GPUs; use --rtx-gpus 2"
fi
mapfile -t release_gpu_uuids < <(jq -r '.gpus[].uuid' <<<"$gpu_selection")
mapfile -t release_gpu_indices < <(jq -r '.gpus[].index' <<<"$gpu_selection")
mapfile -t release_gpu_pci < <(jq -r '.gpus[].pci' <<<"$gpu_selection")
gpu_uuid_csv="$(IFS=,; echo "${release_gpu_uuids[*]}")"
gpu_index_csv="$(IFS=,; echo "${release_gpu_indices[*]}")"
gpu_pci_csv="$(IFS=,; echo "${release_gpu_pci[*]}")"
release_coordinator_device_args "${release_gpu_uuids[@]}"

sparkinfer_commit="$(python3 "$repo_root/scripts/build/verify-sparkinfer-source.py" --source "$repo_root/third_party/sparkinfer" --lock "$repo_root/third_party/sparkinfer.lock.json" --print-revision)"
wip_layout=""
if [[ -n "$wip_slot" ]]; then
  release_wip_slot_instance "$wip_slot"
  release_wip_serving_layout "${INSTANCE:-}"
  wip_coordinator_container="$(release_wip_container coordinator)"
  wip_spark_container="$(release_wip_container spark-expert)"
  # WIP_ROOT as each Spark resolves it: the same <rel> under that host's own cache
  # root, unexpanded for its shell (__default__ when unset), and the root a Spark
  # falls back to when no container (running or stopped) names its /wip mount.
  wip_remote_wip_root="$(release_remote_wip_root)" || exit 2
  wip_remote_root_default="$(release_remote_cache_root)/builds/$(release_remote_wip_rel)" || exit 2
  release_ensure_dev_image "$COORDINATOR_DOCKER_INFERENCE"
  if ((dry_run)); then
    # Dry-run never mutates caches/wip-run/: stage into a private temp dir removed on EXIT.
    release_stage_wip_ephemeral "$wip_coordinator_container" "$wip_slot" coordinator
    wip_layout="$RELEASE_WIP_LAYOUT"
    wip_ephemeral_dirs+=("$wip_layout")
  else
    wip_layout_base="$(cuteafd_cache_root)/wip-run/$WIP_LAYOUT_SLOT"
    release_stage_wip_layout "$wip_coordinator_container" "$wip_slot" coordinator "$wip_layout_base"
    wip_layout="$RELEASE_WIP_LAYOUT"
  fi
  if [[ -f "$wip_layout/lib/libcuteafd_kernels.so" ]]; then
    engine_commit="wip-$wip_slot-$(sha256sum "$wip_layout/lib/libcuteafd_native.so" "$wip_layout/lib/libcuteafd_kernels.so" | sha256sum | cut -c1-12)"
  else
    engine_commit="wip-$wip_slot-$(sha256sum "$wip_layout/lib/libcuteafd_native.so" | cut -c1-12)"
  fi
else
  engine_commit="$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$COORDINATOR_DOCKER_INFERENCE")"
  image_sparkinfer="$(docker image inspect -f '{{index .Config.Labels "io.cuteafd.sparkinfer.revision"}}' "$COORDINATOR_DOCKER_INFERENCE")"
  [[ -n "$engine_commit" && "$engine_commit" != '<no value>' ]] || release_die "coordinator image has no engine revision"
  [[ "$image_sparkinfer" == "$sparkinfer_commit" ]] || release_die "coordinator image uses another SparkInfer revision (run ./build.sh)"
fi

case "${PREFILL_PACKING:-}" in
  ""|unrestricted|exact) ;;
  *) release_die "PREFILL_PACKING must be unrestricted or exact" ;;
esac
# Select and admit the count before touching any serving container or Spark.
count_args=(--available-sparks "$RELEASE_AVAILABLE_SPARKS" --mapped-scale-preload-gib "$v41_mapped_scale_preload_gib")
[[ "${v41_host_cache_placement:-auto}" == auto ]] || count_args+=(--host-cache-placement "$v41_host_cache_placement")
[[ "${v41_kv_tier:-off}" == off ]] || count_args+=(--kv-tier "$v41_kv_tier")
[[ "${v41_engram_placement:-auto}" == auto ]] || count_args+=(--engram-placement "$v41_engram_placement")
[[ "${v41_engram_warm:-off}" != on ]] || count_args+=(--engram-warm)
count_args+=(${engram_args[@]+"${engram_args[@]}"} ${v41_drafter_args[@]+"${v41_drafter_args[@]}"} ${v41_expert_swap_boundary_args[@]+"${v41_expert_swap_boundary_args[@]}"})
# Pass loader-resolved values: the planner's plain config parser does not parse
# shell quoting/comments or supply the loader's default Spark inventory.
count_config_text="$(printf '%s=%s\n' TP2_DSPARK_EXPERTS "$TP2_DSPARK_EXPERTS" SPECULATOR "$SPECULATOR" EXPERT_USAGE "$(get EXPERT_USAGE on)"
  for ((rank = 0; rank < SPARK_COUNT; rank++)); do
    host_key="SPARK_${rank}_HOST"
    printf '%s=%s\n' "$host_key" "${!host_key}"
  done)"
count_config_dir="$(cuteafd_cache_root)/run-config"
mkdir -p "$count_config_dir"
count_config="$count_config_dir/plan-$(printf '%s\n' "$count_config_text" | sha256sum | cut -c1-16).config"
printf '%s\n' "$count_config_text" >"$count_config.tmp.$$" && mv "$count_config.tmp.$$" "$count_config"
count_args+=(--config /run/cuteafd-plan.config)
[[ "$TP2_ATTENTION" != on ]] || attention_placement=heads
count_args+=(--attention-placement "$attention_placement")
v41_decode_graphs="$(get DECODE_GRAPHS on)"
case "$v41_decode_graphs" in
  on|off) ;;
  *) release_die "DECODE_GRAPHS must be on or off" ;;
esac
count_args+=(--decode-graphs "$v41_decode_graphs")
v41_decode_graph_buckets="$(get DECODE_GRAPH_BUCKETS)"
release_check_decode_graph_buckets deepseek_v41 "$v41_decode_graphs" "$v41_decode_graph_buckets"
[[ -z "$v41_decode_graph_buckets" ]] || count_args+=(--decode-graph-buckets "$v41_decode_graph_buckets")
v41_decode_lanes="$(get DECODE_LANES)"
[[ -z "$v41_decode_lanes" || "$v41_decode_lanes" =~ ^[12]$ ]] || release_die "DECODE_LANES must be 1 or 2"
if [[ "$v41_expert_swap_boundary" != off && "$v41_decode_lanes" == 2 ]]; then
  release_die "deepseek_v41: EXPERT_SWAP_BOUNDARY=$v41_expert_swap_boundary requires 1 decode lane (got DECODE_LANES=2); set DECODE_LANES=1 or leave DECODE_LANES unset"
fi
[[ -z "$v41_decode_lanes" ]] || count_args+=(--decode-lanes "$v41_decode_lanes")
v41_decode_rows="$(get DECODE_ROWS)"
[[ -z "$v41_decode_rows" || "$v41_decode_rows" == auto || "$v41_decode_rows" =~ ^[1-9][0-9]*$ ]] ||
  release_die "DECODE_ROWS must be auto or a positive integer"
# Without drafting, V4.1's maximum concurrency and boot verify demand are both 64.
if [[ "$SPECULATOR" == off && "$v41_decode_rows" =~ ^[0-9]+$ ]] &&
   (( ${#v41_decode_rows} > 2 || v41_decode_rows > 64 )); then
  release_die "V4.1 without drafting supports at most 64 decode rows. Lower DECODE_ROWS to 64 or use auto. Nothing was stopped."
fi
[[ -z "$v41_decode_rows" ]] || count_args+=(--decode-rows "$v41_decode_rows")
[[ -z "$draft_length" ]] || count_args+=(--draft-length "$draft_length")
count_args+=("${attention_precision_args[@]}")
((RELEASE_SPARK_COUNT_EXPLICIT == 0)) || count_args+=(--spark-ranks "$SPARK_COUNT")
# Keep checkpoint paths unchanged inside the full namespace mount.
count_mounts=(-e "HF_HOME=$container_hf_home" ${v41_fp8_head_args[@]+"${v41_fp8_head_args[@]}"} "${namespace_mount_args[@]}"
  -v "$count_config:/run/cuteafd-plan.config:ro")
if [[ -n "$dry_run_card_memory_sample_abs" ]]; then
  sample_card_totals=()
  for uuid in "${release_gpu_uuids[@]}"; do
    if [[ "$uuid" == "$RELEASE_COORDINATOR_GPU_UUID" ]]; then
      sample_card_totals+=("$profile_bytes")
    else
      card_total="$(release_cuda_total_bytes "$uuid")" || release_die "cannot query coordinator CUDA capacity"
      sample_card_totals+=("$card_total")
    fi
  done
  count_mounts+=(-v "$dry_run_card_memory_sample_abs:/run/cuteafd-card-memory-sample:ro")
  count_args+=(--card-memory-sample /run/cuteafd-card-memory-sample --card-memory-sample-label "$dry_run_card_memory_sample"
    --card-memory-sample-total-bytes "$(IFS=,; echo "${sample_card_totals[*]}")")
fi
if [[ -n "$wip_layout" ]]; then
  count_mounts+=(-v "$wip_layout/bin:/opt/cuteafd/bin:ro" -v "$wip_layout/lib:/opt/cuteafd/lib:ro"
    -v "$wip_layout/share:/opt/cuteafd/share:ro" --entrypoint /opt/cuteafd/bin/cuteafd)
fi
count_pool="${POOL_TOKENS:-auto}"; [[ "$count_pool" != auto ]] || count_pool=0
count_command=()
[[ -n "$wip_layout" ]] || count_command=(cuteafd)
[[ "$RTX_EXPERT_LAYERS" == auto ]] || count_args+=(--rtx-expert-layers "$RTX_EXPERT_LAYERS")
count_args+=(--embedding-placement "$EMBEDDING")
count_prefill=0
((RELEASE_PREFILL_EXPLICIT == 0)) || count_prefill="$PREFILL_BATCH_TOKENS"
v41_prefill_waves="$(get PREFILL_WAVES)"
[[ -z "$v41_prefill_waves" || "$v41_prefill_waves" =~ ^[1-4]$ ]] || release_die "PREFILL_WAVES must be 1 to 4 for DeepSeek V4.1"
[[ -z "$v41_prefill_waves" ]] || count_args+=(--prefill-waves "$v41_prefill_waves")
[[ "$SPECULATOR" != off ]] || count_args+=(--native-mtp-layers 0)
[[ -z "$KV_POOL_SIZE" ]] || count_args+=(--kv-pool-size "$KV_POOL_SIZE")
count_args+=(--speculator "$SPECULATOR")
deployment_peers=()
for ((rank = 0; rank < RELEASE_AVAILABLE_SPARKS; rank++)); do
  lane_key="SPARK_${rank}_LANE_A"
  deployment_peers+=("${!lane_key}:$EXPERT_PORT")
done
((${#deployment_peers[@]} == 0)) || count_args+=(--deployment-peers "$(IFS=,; echo "${deployment_peers[*]}")")
spark_memory_samples=""
restart_stopped=""
# Check FITQ settings before stopping the old instance, including default precision modes.
# The plan also opens the drafter of a FITQ 2.0 package: a stage that is missing or another geometry is refused here.
# A checkpoint without int8 prefill for a part asked int8, and part:mode items the plan refuses (a part given twice,
# rtx and sparks apart), are refused before --restart stops anything. The full plan below, which needs the old
# workers gone, refuses a package without the programs.
if ((restart)) && [[ "$v41_quant_method" == fitq || "$fitq_prefill$fitq_decode" == *int8* || "$fitq_prefill$fitq_decode" == *:* ]]; then
  v41_check_label="${exl3_request[*]}"
  if [[ "$v41_quant_method" == fitq ]]; then v41_check_label="V4.1 FITQ checkpoint"; fi
  docker run --rm --network none "${count_mounts[@]}" "$COORDINATOR_DOCKER_INFERENCE" "${count_command[@]}" plan "$v41_snapshot" \
    --resolve-settings-only --speculator "$SPECULATOR" ${v41_drafter_args[@]+"${v41_drafter_args[@]}"} "${exl3_plan_args[@]}" >/dev/null ||
    release_die "$v41_check_label: refused by the plan above; nothing was stopped"
fi
release_reject_unused_keys deepseek_v41 $(_v41_allowed_keys)
shared_deployment_args deepseek_v41 "${release_gpu_uuids[@]}"
shared_graph_reserve_args
v41_cap_args=(--gpu-memory-cap "$profile_cap")
if [[ -n "$dry_run_card_memory_sample_abs" && -z "$GPU_MEMORY_CAP" ]]; then
  v41_cap_args=()
fi
# Check the image's placement support before stopping the old workers.
# The final deployment still uses fresh Spark memory samples after teardown.
if ((restart && !dry_run)) && [[ "$TP2_ATTENTION" == on ]]; then
  v41_cold_plan="$(v41_deployment_plan)" &&
    (release_validate_deployment "$v41_cold_plan" deepseek_v41) ||
    release_die "DeepSeek V4.1 heads preflight failed; nothing was stopped"
  v41_require_heads "$v41_cold_plan"
fi
if ((restart && !dry_run)); then
  if ((restart_all && !RELEASE_MANAGED_LEASE)); then
    RELEASE_UNMANAGED_ALL=1
  fi
  if ((RELEASE_MANAGED_LEASE)); then
    local -a v41_early_hosts=()
    for ((rank = 0; rank < SPARK_COUNT; rank++)); do
      host_key="SPARK_${rank}_HOST"
      [[ -z "${!host_key:-}" ]] || v41_early_hosts+=("${!host_key}")
    done
    RELEASE_STOP_HOSTS=("${v41_early_hosts[@]}")
    RELEASE_STOP_HOSTS_SELECTED=1
  fi
  release_stop_services "$coordinator" "$spark_prefix" "$gpu_index_csv" "${INSTANCE:-default}"
  ((restart_all == 0)) || release_stop_all_worker_containers
  restart_stopped=1
fi
if ((dry_run == 0 && SPARK_COUNT > 0)) && [[ -z "$(get SPARK_MEMORY_CAP)" ]]; then
  sample_hosts=()
  for ((rank = 0; rank < SPARK_COUNT; rank++)); do
    host_key="SPARK_${rank}_HOST"; sample_hosts+=("${!host_key}")
  done
  spark_memory_samples="$(release_spark_memory_samples "${sample_hosts[@]}")" || exit 1
  count_args+=(--spark-memory-samples "$spark_memory_samples")

fi
count_plan="$(v41_deployment_plan)"
release_validate_deployment "$count_plan" deepseek_v41 ||
  { [[ -z "${restart_stopped:-}" ]] || echo "old workers were stopped; fix the reported admission constraint before restarting" >&2; exit 1; }
if [[ "$TP2_ATTENTION" == on ]]; then
  v41_require_heads "$count_plan"
fi
resolve_exl3_decode "$count_plan"
v41_weight_budget_gib="$(jq -er '.resolved_settings.coordinator_weight_budget_gib.value' <<<"$count_plan")"
release_deployment_spark_roles "$count_plan" "$SPARK_COUNT"
release_admit_coordinator_gpus "$gpu_uuid_csv" "$count_plan" ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"}
resolved_decode_lanes="$(jq -er '.decode_lanes | select(. == 1 or . == 2)' <<<"$count_plan")" ||
  release_die "DeepSeek V4.1 deployment does not name one or two decode lanes"
resolved_decode_rows="$(jq -er '.decode_rows | select(type == "number" and . >= 1)' <<<"$count_plan")" ||
  release_die "DeepSeek V4.1 deployment does not name a supported verify-row budget"
if [[ -z "$v41_decode_rows" || "$v41_decode_rows" == auto ]]; then
  if [[ "$RELEASE_RTX_GPUS" == 1 && "$resolved_decode_lanes" == 1 && "$resolved_decode_rows" -lt 128 ]]; then
    echo "V4.1 auto DECODE_ROWS capped by boot demand: 128 -> $resolved_decode_rows"
  fi
fi
selected_count="$(jq -er '.spark_ranks' <<<"$count_plan")"
if ((RELEASE_SPARK_COUNT_EXPLICIT)); then
  ((selected_count <= SPARK_COUNT)) || release_die "planner requested more Spark ranks than configured: $selected_count > $SPARK_COUNT"
  [[ "$selected_count" == "$SPARK_COUNT" ]] || echo "Spark roles use $selected_count of $SPARK_COUNT configured ranks"
fi
if ((spark_expert_world > 0)); then
  v41_worker_budget="$(release_spark_worker_budget "$count_plan" "$spark_expert_world")" || exit 1
fi
release_prefill_shape "$count_plan" deepseek_v41
PREFILL_BATCH_TOKENS="$PREFILL_ROWS"
V41_PREFILL_WAVES="$PREFILL_WAVES"
# The reserve the units cut (the standard 8192, or the planner's fit cap).
V41_PREFILL_RESERVE_ROWS="$(jq -er '.prefill_reserve_rows | select(type == "number" and . > 0)' <<<"$count_plan")" ||
  release_die "the deepseek_v41 deployment plan names no prefill reserve"
spark_tp="$(jq -er '.topology.tp' <<<"$count_plan")"
spark_tp_roles_required="$(jq -r '.artifact_requirements.spark_tp_role // ""' <<<"$count_plan")"
SPECULATOR="$(jq -er '.speculator' <<<"$count_plan")"
KV_POOL_SIZE="$(jq -r '.admission.kv_pool_size // ""' <<<"$count_plan")"
[[ -n "$POOL_TOKENS" || -n "$KV_POOL_SIZE" ]] || POOL_TOKENS=auto

expert_capacity="$(release_v41_expert_capacity "$PREFILL_BATCH_TOKENS")" ||
  release_die "cannot resolve expert row capacity"
mapfile -t hosts < <(release_spark_values HOST)
mapfile -t lanes < <(release_spark_values LANE_A)
declare -A v41_spark_wip_layout_slot=()
v41_spark_preflight_script="$(declare -f release_wip_tree_digest release_publish_wip_layout; cat <<'REMOTE'
set -euo pipefail
image="$1"; engine="$2"; sparkinfer="$3"; snapshot_rel="$4"; host="$5"
wip_slot="${6:-__none__}"
wip_spark_container="${7:-cuteafd-spark-expert-wip}"
wip_layout_slot="${8:-$wip_slot}"
wip_root_arg="${9:-__default__}"; wip_instance_arg="${10:-__none__}"
namespace_root="${11:-/mnt/sparknest}"
hf_home="${12:?missing HF_HOME}"
# This Spark's canonical cache root, expanded from its own $HOME by the ssh login shell.
cache_root="${13:?missing remote cache root}"
dry_run_mode="${14:-0}"
expected_exl3="${15:-none}"
[[ "$wip_instance_arg" != __none__ ]] || wip_instance_arg=
[[ "$wip_root_arg" != __default__ ]] || wip_root_arg="$cache_root/builds/wip${wip_instance_arg:+-$wip_instance_arg}"
wip_cp() { # slot files come from the container when it exists, else from the WIP root
  if docker container inspect "$wip_spark_container" >/dev/null 2>&1; then docker cp "$wip_spark_container:/wip/$1" "$2"
  else [[ -e "$wip_root_arg/${1%/.}" ]] && cp -a "$wip_root_arg/$1" "$2"; fi
}
# Every failure names the host and the check: this block runs over SSH, so a
# bare nonzero exit would otherwise surface as an unexplained transport error.
# Diagnostics go to stderr; stdout carries only WIP_STAGED_LAYOUT_SLOT when staging.
die() { echo "spark preflight on $host: $*" >&2; exit 1; }
docker info >/dev/null 2>&1 || die "the Docker daemon is unavailable"
if ! docker image inspect "$image" >/dev/null 2>&1; then
  registry="${image%%/*}"
  [[ "$wip_slot" != __none__ && "$image" == */* && ( "$registry" == *.* || "$registry" == *:* || "$registry" == localhost ) ]] || die "inference image is missing: $image (pull or distribute it)"
  docker pull "$image" >&2 || die "cannot pull $image"
fi
if [[ "$wip_slot" == __none__ ]]; then
[[ "$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$image")" == "$engine" ]] ||
  die "$image has another engine revision"
fi
image_sparkinfer="$(docker image inspect -f '{{index .Config.Labels "io.cuteafd.sparkinfer.revision"}}' "$image")"
if [[ "$wip_slot" == __none__ && "$image_sparkinfer" != "$sparkinfer" ]]; then
  # WIP launches run the shared development image, which has its own rebuild.
  [[ "$wip_slot" == __none__ ]] && remedy="./build.sh, or pull the matching pair" ||
    remedy="scripts/build/build-dev-images.sh, then ./wip.sh --recreate"
  die "$image carries SparkInfer ${image_sparkinfer:-<none>} but this checkout pins $sparkinfer; rebuild with $remedy"
fi
[[ -d "$hf_home/$snapshot_rel" ]] || die "model snapshot is missing: $snapshot_rel"
if find "$hf_home/$snapshot_rel" -xtype l -print -quit | grep -q .; then
  die "model snapshot has dangling links: $snapshot_rel"
fi
if [[ "$wip_slot" != __none__ ]]; then
  if [[ "$dry_run_mode" == 1 ]]; then
    # Dry-run verifies into a private ephemeral temp dir and never touches $cache_root/wip-run/.
    tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/cuteafd-wip-dryrun-XXXXXX")"
  else
    layout_base="$cache_root/wip-run/$wip_layout_slot"
    parent="$(dirname "$layout_base")"
    base="$(basename "$layout_base")"
    mkdir -p "$parent"
    tmp_dir="$(mktemp -d --suffix=.tmp "$parent/.${base}.stage-XXXXXX")"
  fi
  chmod 0755 "$tmp_dir"
  trap '[[ -z "${tmp_dir:-}" ]] || rm -rf "$tmp_dir"' EXIT
  raw="$tmp_dir/.raw"
  mkdir -p "$raw" "$tmp_dir/bin" "$tmp_dir/lib" "$tmp_dir/share"
  wip_cp "slots/$wip_slot/spark-expert/workspace/.cuteafd-wip/." "$raw/" ||
    die "WIP slot $wip_slot has no spark-expert artifacts in $wip_spark_container or $wip_root_arg"
  wip_cp "slots/$wip_slot/spark-expert/workspace/docker/release-entrypoint.sh" "$raw/" ||
    die "WIP slot $wip_slot lacks docker/release-entrypoint.sh"
  if [[ "$expected_exl3" != none ]]; then
    actual_exl3="$(cd "$raw/exl3" && export LC_ALL=C && sha256sum exl3-v41-k*-mul1/manifest.json | sha256sum)" ||
      die "missing Spark MUL1 package inventory"
    [[ "${actual_exl3%% *}" == "$expected_exl3" ]] || die "Spark MUL1 package differs from coordinator planning metadata"
  elif [[ -e "$raw/spark-exl3.json" ]]; then
    die "Spark MUL1 package requires coordinator planning metadata; rebuild the WIP slot with --role both"
  fi
  mv "$raw/cuteafd" "$tmp_dir/bin/cuteafd"
  mv "$raw/libcuteafd_native.so" "$tmp_dir/lib/"
  [[ ! -f "$raw/libcuteafd_kernels.so" ]] || mv "$raw/libcuteafd_kernels.so" "$tmp_dir/lib/"
  if [[ -d "$raw/bin-variants" ]]; then cp -a "$raw/bin-variants/." "$tmp_dir/bin/"; rm -rf "$raw/bin-variants"; fi
  if [[ -d "$raw/lib-variants" ]]; then cp -a "$raw/lib-variants/." "$tmp_dir/lib/"; rm -rf "$raw/lib-variants"; fi
  [[ ! -d "$raw/exl3" ]] || mv "$raw/exl3" "$tmp_dir/lib/exl3"
  [[ ! -d "$raw/fp8" ]] || mv "$raw/fp8" "$tmp_dir/lib/fp8"
  mv "$raw/"* "$tmp_dir/share/"
  mkdir -p "$tmp_dir/source/third_party" "$tmp_dir/source/scripts/build"
  slot_source="slots/$wip_slot/spark-expert/workspace"
  wip_cp "$slot_source/third_party/sparkinfer" "$tmp_dir/source/third_party/"
  wip_cp "$slot_source/third_party/sparkinfer.lock.json" "$tmp_dir/source/third_party/"
  wip_cp "$slot_source/scripts/build/verify-sparkinfer-source.py" "$tmp_dir/source/scripts/build/"
  PYTHONDONTWRITEBYTECODE=1 python3 "$tmp_dir/source/scripts/build/verify-sparkinfer-source.py" \
    --source "$tmp_dir/source/third_party/sparkinfer" --lock "$tmp_dir/source/third_party/sparkinfer.lock.json" >&2 || die "slot SparkInfer verification failed"
  rm -rf "$raw"
  if [[ "$dry_run_mode" != 1 ]]; then
    digest="$(release_wip_tree_digest "$tmp_dir")" || die "failed to hash staged WIP layout"
    target="${layout_base}@${digest}"
    release_publish_wip_layout "$tmp_dir" "$target" "$digest" || die "failed to publish staged WIP layout $target"
    tmp_dir=""
    printf 'WIP_STAGED_LAYOUT_SLOT=%s\n' "${wip_layout_slot}@${digest}"
  fi
fi
REMOTE
)"
expected_exl3=none
if [[ -n "$wip_slot" ]] && ((spark_expert_world > 0)) &&
   { [[ -e "$wip_layout/share/exl3" ]] || compgen -G "$wip_layout/lib/exl3/exl3-v41-k*-mul1/manifest.json" >/dev/null; }; then
  expected_exl3="$(python3 "$repo_root/scripts/build/spark-exl3-metadata.py" \
    "$wip_layout/lib/exl3" "$wip_layout/share/exl3" --inventory-digest)" ||
    release_die "missing or invalid coordinator Spark EXL3 receipt; rebuild the WIP slot with --role both"
fi
for i in "${spark_worker_ranks[@]}"; do
  host="${hosts[$i]}"
  spark_manifest="$(release_ssh -o ConnectTimeout=10 "$host" bash -s -- "$SPARK_EXPERT_DOCKER_INFERENCE" "$engine_commit" "$sparkinfer_commit" "$snapshot_rel" "$host" "${wip_slot:-__none__}" "${wip_spark_container:-__none__}" "${WIP_LAYOUT_SLOT:-__none__}" "${wip_remote_wip_root:-__default__}" "${WIP_INSTANCE:-__none__}" "$namespace_root" "$hf_home" "$(release_remote_cache_root)" "$dry_run" "$expected_exl3" <<<"$v41_spark_preflight_script")" || release_die "Spark host preflight failed on $host (see the messages above)"
  if [[ -n "$wip_slot" && "$dry_run" == 0 ]]; then
    mapfile -t staged_receipts < <(printf '%s\n' "$spark_manifest" | sed -n 's/^WIP_STAGED_LAYOUT_SLOT=//p')
    ((${#staged_receipts[@]} == 1)) ||
      release_die "Spark host preflight on $host did not report a single WIP_STAGED_LAYOUT_SLOT receipt for slot $wip_slot (got ${#staged_receipts[@]})"
    staged_slot="${staged_receipts[0]}"
    staged_suffix="${staged_slot#"${WIP_LAYOUT_SLOT}@"}"
    [[ "$staged_slot" == "${WIP_LAYOUT_SLOT}@"* && "$staged_suffix" =~ ^[0-9a-f]{16}$ ]] ||
      release_die "unexpected Spark staged layout from $host: $staged_slot"
    v41_spark_wip_layout_slot[$i]="$staged_slot"
  fi
done

# A native Spark TP other than TP4 needs the matching SM121 expert role baked
# into the Spark image. The published universal release pair advertises every
# extra role at once (label `io.cuteafd.spark_tp_roles`, read with the pre-rename
# `io.cuteafd.v41.spark_tp_roles` as a fallback), so one published image pair
# serves every planned Spark count and this launch selects the role it needs.
# A missing role is refused here, before any service is stopped or replaced.
spark_advertised_roles=""
if [[ -n "$spark_tp_roles_required" ]]; then
  for i in "${spark_expert_ranks[@]}"; do
    host="${hosts[$i]}"
    if [[ -n "${wip_slot:-}" ]]; then
      # Slots overlay a toolchain image: its label cannot describe their exports.
      advertised_roles="$(release_ssh -o ConnectTimeout=10 "$host" \
        "if [ \"\$(docker container inspect -f '{{.State.Running}}' '$wip_spark_container' 2>/dev/null)\" = true ]; then docker exec -i '$wip_spark_container' python3 - '$wip_slot' '${expert_format:-native}' '$spark_tp_roles_required'; else WIP_SLOTS=\"\$(r=\$(docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$wip_spark_container' 2>/dev/null || true); echo \"\${r:-$wip_remote_root_default}\")/slots\" python3 - '$wip_slot' '${expert_format:-native}' '$spark_tp_roles_required'; fi" <<'PY'
import hashlib
import json
import os
import pathlib
import sys

slot = sys.argv[1]
root = pathlib.Path(os.environ.get('WIP_SLOTS', '/wip/slots')) / slot / 'spark-expert'
try:
    meta_bytes = (root / 'META.json').read_bytes()
    assert hashlib.sha256(meta_bytes).hexdigest() == (root / 'FINGERPRINT').read_text().strip(), 'metadata fingerprint mismatch'
    meta = json.loads(meta_bytes)
    assert meta.get('schema') == 1 and meta.get('slot') == slot and meta.get('role') == 'spark-expert', 'wrong slot identity'
    artifacts = root / 'workspace/.cuteafd-wip'
    manifest_bytes = (artifacts / 'V41_EXPERT_TP_AOT.json').read_bytes()
    assert hashlib.sha256(manifest_bytes).hexdigest() == meta.get('v41_expert_tp_manifest_sha256'), 'TP manifest hash mismatch'
    manifest = json.loads(manifest_bytes)
    roles = manifest.get('spark_tp_roles')
    assert manifest.get('schema') == 1 and isinstance(roles, list) and all(isinstance(role, str) and role.startswith('tp') and role[2:].isdigit() and 1 <= int(role[2:]) <= 8 for role in roles), 'invalid TP roles'
    assert roles == meta.get('spark_tp_roles'), 'slot and artifact roles differ'
    assert manifest.get('symbols_verified') is True, 'TP symbols are not verified'
    if sys.argv[2] == 'nvfp4':
        assert sys.argv[3] in manifest.get('nvfp4_spark_tp_roles', []), 'NVFP4 TP role is not built'
    assert hashlib.sha256((artifacts / 'libcuteafd_native.so').read_bytes()).hexdigest() == manifest.get('native_library_sha256'), 'native library hash mismatch'
    print(';'.join(roles))
except (OSError, ValueError, AssertionError) as error:
    sys.exit(f'WIP slot {slot}: {error}')
PY
      )" || release_die "$host cannot verify the expert roles of WIP slot $wip_slot; rebuild the slot with ./wip.sh"
    else
      advertised_roles="$(
        release_ssh -o ConnectTimeout=10 "$host" \
          "docker image inspect -f '{{or (index .Config.Labels \"io.cuteafd.spark_tp_roles\") (index .Config.Labels \"io.cuteafd.v41.spark_tp_roles\")}}' '$SPARK_EXPERT_DOCKER_INFERENCE'"
      )" || release_die "$host cannot report the role label of $SPARK_EXPERT_DOCKER_INFERENCE; is the Spark image present on that host?"
    fi
    if [[ ";$advertised_roles;" != *";$spark_tp_roles_required;"* ]]; then
      if [[ -n "${wip_slot:-}" ]]; then
        release_die "$host WIP slot $wip_slot does not advertise required expert role $spark_tp_roles_required (advertised: ${advertised_roles:-<none>}); rebuild with CUTEAFD_WIP_SPARK_TP_ROLES=$spark_tp_roles_required"
      fi
      release_die "$host Spark image does not advertise required expert role $spark_tp_roles_required (advertised: ${advertised_roles:-<none>}); refusing an unbuilt TP$spark_tp world: use the published universal release pair, or rebuild with CUTEAFD_RELEASE_SPARK_TP_ROLES=$spark_tp_roles_required"
    fi
    if [[ "${expert_format:-native}" == nvfp4 && -z "${wip_slot:-}" ]]; then
      release_ssh -o ConnectTimeout=10 "$host" docker run --rm --network none \
        --entrypoint python3 "$SPARK_EXPERT_DOCKER_INFERENCE" -c '
import hashlib, json, pathlib, sys
root = pathlib.Path("/opt/cuteafd")
manifest = json.loads((root / "share/V41_EXPERT_TP_AOT.json").read_text())
assert manifest.get("symbols_verified") is True, "NVFP4 TP symbols are not verified"
assert sys.argv[1] in manifest.get("nvfp4_spark_tp_roles", []), "NVFP4 TP role is not built"
assert hashlib.sha256((root / "lib/libcuteafd_native.so").read_bytes()).hexdigest() == manifest.get("native_library_sha256"), "NVFP4 library hash mismatch"
' "$spark_tp_roles_required" || release_die "$host lacks verified NVFP4 $spark_tp_roles_required exports; rebuild the Spark image"
    fi
    [[ -n "$spark_advertised_roles" ]] || spark_advertised_roles="$advertised_roles"
  done
fi

peers="$(jq -er '.peers | join(",")' <<<"$count_plan")"
spark_prefix="$RELEASE_SPARK_CONTAINER_PREFIX"
# Launch features shared with every family, validated before a dry run returns
# and before any service is stopped.
shared_coordinator_env_args
shared_bench_nonce_args
shared_trace_args
shared_probe_args
shared_profile_args "$count_plan" "$COORDINATOR_DOCKER_INFERENCE"
shared_graph_census_args
shared_thermal_args
shared_sidecar_args deepseek_v41 "$count_plan" "$gpu_uuid_csv" "$SPARK_COUNT" "$EXPERT_PORT" "${spark_memory_samples:-}"
v41_module_loading_args=(${coordinator_module_loading_args[@]+"${coordinator_module_loading_args[@]}"})
if [[ -n "$sidecar_spark_asr_rank" || -n "$sidecar_spark_tts_rank" ]]; then
  v41_sc_check="$repo_root/scripts/launch/preflight-native-media.py"
  v41_sc_ranks=()
  for v41_sc_r in "$sidecar_spark_asr_rank" "$sidecar_spark_tts_rank"; do
    [[ -n "$v41_sc_r" ]] || continue
    if [[ " ${spark_worker_ranks[*]} " != *" $v41_sc_r "* ]]; then
      spark_worker_ranks+=("$v41_sc_r")
    fi
    if [[ " ${v41_sc_ranks[*]-} " != *" $v41_sc_r "* ]]; then
      v41_sc_ranks+=("$v41_sc_r")
    fi
  done
  # Verify Spark sidecar native symbols on every assigned Spark before stopping any service (RFC §1).
  for v41_sc_r in "${v41_sc_ranks[@]}"; do
    v41_sc_caps=()
    [[ "$v41_sc_r" != "$sidecar_spark_asr_rank" ]] || v41_sc_caps+=(qwen3-asr)
    [[ "$v41_sc_r" != "$sidecar_spark_tts_rank" ]] || v41_sc_caps+=(qwen3-tts)
    v41_sc_host="${hosts[$v41_sc_r]}"
    if [[ -n "$wip_slot" ]]; then
      v41_sc_slot_path="slots/$wip_slot/spark-expert/workspace/.cuteafd-wip/libcuteafd_native.so"
      printf -v v41_sc_cap_args '%q ' WIP "${v41_sc_caps[@]}"
      printf -v v41_sc_cmd 'root=$(docker inspect -f %q %q 2>/dev/null || true); exec python3 - "${root:-%s}/%s" %s' \
        '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}' \
        "$wip_spark_container" "$(release_remote_cache_root)/builds/wip${WIP_INSTANCE:+-$WIP_INSTANCE}" "$v41_sc_slot_path" "$v41_sc_cap_args"
    else
      printf -v v41_sc_cmd '%q ' docker run --rm --network none -i --entrypoint python3 "$SPARK_EXPERT_DOCKER_INFERENCE" \
        - /opt/cuteafd/lib/libcuteafd_native.so RELEASE "${v41_sc_caps[@]}"
    fi
    release_ssh -T -o ConnectTimeout=10 "$v41_sc_host" "$v41_sc_cmd" <"$v41_sc_check" ||
      release_die "$v41_sc_host lacks Spark sidecar native runtime symbols (${v41_sc_caps[*]}) before startup"
  done
fi
fingerprint="$(printf '%s\n' "$engine_commit" "$RELEASE_MODEL_ID" "$RELEASE_MODEL_REVISION" "$ADDR" "$RELEASE_RTX_GPUS" "$gpu_uuid_csv" "$gpu_pci_csv" "$CONCURRENCY" "${HTTP_QUEUE_DEPTH:-$CONCURRENCY}" "$HTTP_QUEUE_WAIT_MS" "$HOST_CACHE_BYTES" "host-cache-placement=${v41_host_cache_placement}" "engram-placement=${v41_engram_placement}" "engram-warm=${v41_engram_warm}" "expert-swap-boundary=${v41_expert_swap_boundary}" ${engram_args[@]+"engram=$engram_model@$engram_revision"} ${v41_drafter_args[@]+"drafter=$v41_drafter"} ${sidecar_api_args[@]+"sidecar=${sidecar_api_args[*]}"} "$RTX_EXPERT_LAYERS" "${KV_POOL_SIZE}${POOL_TOKENS:+:planner=$POOL_TOKENS}" "$EMBEDDING" "$VISION" "$AUDIO" "memory=${memory_policy_args[*]}" "$PREFIX_CACHE_ENTRIES" ${v41_mark_args[@]+"marks=${v41_mark_args[*]}"} "$MAX_CONTEXT_TOKENS" "$MAX_OUTPUT_TOKENS" "$PREFILL_BATCH_TOKENS" "prefill-waves=${V41_PREFILL_WAVES:-}" "prefill-reserve=${V41_PREFILL_RESERVE_ROWS:-}" "decode-lanes=${resolved_decode_lanes}" "decode-rows=${resolved_decode_rows}" "decode-graphs=${v41_decode_graphs}" "$SPECULATOR" "draft-policy=$(get DRAFT_POLICY history)" "${draft_length:-auto}" "$TP2_ATTENTION" "$TP2_QUERY_PROJECTION" "$TP2_OUTPUT_PROJECTION" "$TP2_DSPARK_EXPERTS" "${CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP:-}" "${CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES:-}" "${v41_worker_budget:-}" "$SPARK_COUNT" "$(release_hosts_csv)" "$peers" "spark-tp=${spark_tp}" "v41-spark-tp-roles=${spark_tp_roles_required}" | sha256sum | awk '{print $1}')"

if ((dry_run)); then
  echo "Dry-run checks passed for native V4.1; no services changed."
  echo "  coordinator container: $coordinator"
  echo "  RTX layout: $RELEASE_RTX_GPUS GPU(s), host indices $gpu_index_csv"
  echo "  physical GPUs: $gpu_uuid_csv"
  echo "  TP2 attention/query/output/draft experts: $TP2_ATTENTION/$TP2_QUERY_PROJECTION/$TP2_OUTPUT_PROJECTION/$TP2_DSPARK_EXPERTS"
  echo "  Spark ranks: $SPARK_COUNT; hosts: $(release_hosts_csv)"
  echo "  Spark peers: $peers"
  echo "  Spark owners: coordinator-authoritative typed admission"
  echo "  Spark TP: $spark_tp"
  [[ -z "$spark_tp_roles_required" ]] ||
    echo "  Spark image must advertise V41 expert role: $spark_tp_roles_required (selected rank advertises: ${spark_advertised_roles:-<unreadable>})"
  echo "  graph node padding: ${GRAPH_NODE_PADDING:-2.5%} (independent of GPU_RESERVE)"
  echo "  memory policy: ${memory_policy_args[*]:-defaults (full GPU cap, family reserves, 2M KV target)}"
  echo "  host cache placement: $v41_host_cache_placement; engram placement: $v41_engram_placement"
  ((${#engram_args[@]} == 0)) || echo "  Engram tables: $engram_model@$engram_revision"
  [[ -z "$v41_drafter" ]] || echo "  dSpark drafter: $v41_drafter"
  [[ -z "$sidecar_summary" ]] || echo "  in-process sidecar(s): $sidecar_summary"
  echo "  prefill batch tokens: $PREFILL_BATCH_TOKENS; expert capacity: $expert_capacity"
  echo "  dSpark draft: ${draft_length:+fixed }${draft_length:-$(get DRAFT_POLICY history) (native block 7)}"
  [[ -z "${CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP:-}" ]] || echo "  RDMA device map: $CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP"
  [[ -z "${CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES:-}" ]] || echo "  RDMA execution lanes: $CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES"
  echo "  release identity: $fingerprint"
  v41_card_memory="$(jq -r '.report.card_memory_sample // empty' <<<"$count_plan" 2>/dev/null || true)"
  echo "card memory: ${v41_card_memory:-planning tables}" >&2
  printf '%s\n' "$count_plan"
  exit 0
fi
shared_api_state "$COORDINATOR_DOCKER_INFERENCE" "${INSTANCE:-default}"
if ((restart)); then
  if [[ -z "${restart_stopped:-}" ]]; then
    if ((restart_all && !RELEASE_MANAGED_LEASE)); then
      RELEASE_UNMANAGED_ALL=1
    fi
    if ((RELEASE_MANAGED_LEASE)); then
      local -a v41_restart_hosts=()
      for i in "${spark_worker_ranks[@]}"; do v41_restart_hosts+=("${hosts[$i]}"); done
      RELEASE_STOP_HOSTS=("${v41_restart_hosts[@]}")
      RELEASE_STOP_HOSTS_SELECTED=1
    fi
    release_stop_services "$coordinator" "$spark_prefix" "$gpu_index_csv" "${INSTANCE:-default}"
    ((restart_all == 0)) || release_stop_all_worker_containers
  fi
else
  docker inspect "$coordinator" >/dev/null 2>&1 && release_die "$coordinator already exists; use --restart"
  for i in "${spark_worker_ranks[@]}"; do
    remote="${spark_prefix}-${hosts[$i]}-${EXPERT_PORT}"
    release_ssh "${hosts[$i]}" "! docker inspect '$remote' >/dev/null 2>&1" || release_die "$remote already exists; use --restart"
    if ((RELEASE_MANAGED_LEASE)) && ! release_host_shared_seed_lease "${hosts[$i]}"; then
      existing_workers="$(release_remote_foreign_serving_workers "${hosts[$i]}" "${INSTANCE:-default}" "$EXPERT_PORT")"
      [[ -z "$existing_workers" ]] ||
        release_die "${hosts[$i]} already has serving worker container(s): $(tr '\n' ' ' <<<"$existing_workers"); use --restart"
    fi
  done
fi

ss -ltn "sport = :${ADDR##*:}" 2>/dev/null | tail -n +2 | grep -q . &&
  release_die "API port ${ADDR##*:} is already in use"
for i in "${spark_worker_ranks[@]}"; do
  worker_ports=()
  if release_spark_role_has_transport_worker "$count_plan" "$i"; then
    worker_ports+=("$EXPERT_PORT")
  fi
  if [[ " ${spark_vision_ranks[*]-} " == *" $i "* ]]; then
    worker_ports+=("$((EXPERT_PORT + 100))")
  fi
  if [[ "$i" == "$sidecar_spark_asr_rank" ]]; then
    worker_ports+=("$sidecar_spark_asr_port")
  elif [[ "$i" == "$sidecar_spark_tts_rank" ]]; then
    worker_ports+=("$sidecar_spark_tts_port")
  fi
  for worker_port in ${worker_ports[@]+"${worker_ports[@]}"}; do
    release_ssh "${hosts[$i]}" \
      "! ss -ltn 'sport = :$worker_port' 2>/dev/null | tail -n +2 | grep -q ." ||
      release_die "${hosts[$i]}:$worker_port is already in use; stop the development worker first"
  done
done

v41_saved_identity=0
v41_worker_start_pids=()
v41_started_dir="$(mktemp -d "${TMPDIR:-/tmp}/cuteafd-v41-started-XXXXXX")"
v41_coordinator_cidfile="$v41_started_dir/coordinator.cid"
wip_ephemeral_dirs+=("$v41_started_dir")
cleanup() {
  local cid="" i
  if ((${#v41_worker_start_pids[@]} > 0)); then
    drain_worker_start_pids "${v41_worker_start_pids[@]}"
    v41_worker_start_pids=()
  fi
  if [[ -s "$v41_coordinator_cidfile" ]]; then
    cid="$(tr -d '[:space:]' <"$v41_coordinator_cidfile" 2>/dev/null || true)"
    if [[ -n "$cid" && "$cid" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
      docker rm -f "$cid" >/dev/null 2>&1 || true
    fi
  fi
  for i in ${spark_worker_ranks[@]+"${spark_worker_ranks[@]}"}; do
    cid="$(sed -n 's/^CUTEAFD_CID=//p' "$v41_started_dir/rank-${i}-${hosts[$i]}.cid" 2>/dev/null | tail -n 1 | tr -d '[:space:]' || true)"
    if [[ -n "$cid" && "$cid" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && { ((!RELEASE_MANAGED_LEASE)) || release_host_allowed_by_lease "${hosts[$i]}"; }; then
      release_ssh "${hosts[$i]}" "docker rm -f '$cid' >/dev/null 2>&1 || true" || true
    fi
  done
  if ((v41_saved_identity)); then
    v41_saved_identity=0
    release_clear_launch_identity "${INSTANCE:-}"
  fi
  shared_sidecar_cleanup_auth_files
  cleanup_wip_ephemeral_dirs
}
trap cleanup EXIT
trap 'cleanup; trap - EXIT; trap - INT; kill -INT $$' INT
trap 'cleanup; trap - EXIT; trap - TERM; kill -TERM $$' TERM
shared_sidecar_prepare_auth_file
release_managed_docker_labels "${INSTANCE:-}" "$ADDR" "$EXPERT_PORT" "$gpu_index_csv"
v41_launched_sparks=()
for i in "${spark_worker_ranks[@]}"; do v41_launched_sparks+=("${hosts[$i]}"); done

# Workers bootstrap first; the coordinator selects exact owners over TCP.
# Optional RDMA tuning values travel to both roles only when the operator sets
# them, so a multi-homed six-rank launch can pin the rail without changing any
# default. Values were format-checked above by release_validate_verbs_device_map.
rdma_env_args=("${bond_args[@]}")
# Optional V4.1 coordinator switches from the operator's environment, forwarded only when set.
# (CONSOLE_TEXT and THERMAL are configuration keys, as for every family.)
for switch_name in CUTEAFD_STAGE_CHAIN CUTEAFD_WINDOW_BATCH CUTEAFD_V41_FP8_HEAD; do
  # The V41_FP8_HEAD key (validated above) takes the place of its environment spelling.
  [[ "$switch_name" != CUTEAFD_V41_FP8_HEAD || ${#v41_fp8_head_args[@]} == 0 ]] || continue
  [[ -z "${!switch_name:-}" ]] || rdma_env_args+=(-e "$switch_name=${!switch_name}")
done
rdma_env_args+=(${v41_fp8_head_args[@]+"${v41_fp8_head_args[@]}"} ${v41_module_loading_args[@]+"${v41_module_loading_args[@]}"})
# RDMA_BOND_BALANCE (off, labels or probe): the coordinator's RoCE flow labels on a
# bonded port; see the generic launch below.
case "${RDMA_BOND_BALANCE:-off}" in
  off) ;;
  labels|probe) rdma_env_args+=(-e "CUTEAFD_RDMA_BOND_BALANCE=$RDMA_BOND_BALANCE") ;;
  *) release_die "RDMA_BOND_BALANCE must be off, labels or probe" ;;
esac
for rdma_env_name in CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES; do
  [[ -n "${!rdma_env_name:-}" ]] && rdma_env_args+=(-e "$rdma_env_name=${!rdma_env_name}")
done


wip_mount_args=()
if [[ -n "$wip_layout" ]]; then
  wip_mount_args=(
    -v "$wip_layout/bin:/opt/cuteafd/bin:ro" -v "$wip_layout/lib:/opt/cuteafd/lib:ro"
    -v "$wip_layout/share:/opt/cuteafd/share:ro"
    -v "$wip_layout/source:/source:ro"
    -e PYTHONPATH=/source/third_party/sparkinfer
    -e "PATH=/opt/cuteafd/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    -e CUTEAFD_NATIVE_LIB=/opt/cuteafd/lib/libcuteafd_native.so
    --entrypoint /opt/cuteafd/share/release-entrypoint.sh
  )
fi

# Reuse the admitted count, shape and expert placement for the cold tower.
# Never re-plan a different local prefix or emit a second selection diagnostic.
encoder_rank=-1
encoder_hash=
encoder_port=$((EXPERT_PORT + 100))
vision_args=()
serve_vision="$VISION"
if [[ "$VISION" != off ]]; then
  encoder_plan="$count_plan"
  encoder_kind="$(jq -r '.encoder.kind.kind // "off"' <<<"$encoder_plan")"
  encoder_hash="$(jq -r '.encoder_plan_hash' <<<"$encoder_plan")"
  case "$encoder_kind" in
    spark)
      encoder_rank="$(jq -er '.encoder.kind.rank' <<<"$encoder_plan")"
      encoder_host="${hosts[$encoder_rank]}"
      encoder_peers=()
      for vision_rank in "${spark_vision_ranks[@]}"; do encoder_peers+=("${lanes[$vision_rank]}:$encoder_port"); done
      encoder_peer="$(IFS=,; echo "${encoder_peers[*]}")"
      vision_args=(--vision-peers "$encoder_peer" --encoder-plan-hash "$encoder_hash" --encoder-revision "$RELEASE_MODEL_REVISION") ;;
    rtx)
      encoder_rank="$(jq -er '.encoder.kind.gpu' <<<"$encoder_plan")"
      [[ "$encoder_rank" =~ ^[01]$ && "$encoder_rank" -lt "$RELEASE_RTX_GPUS" ]] ||
        release_die "invalid V4.1 vision GPU $encoder_rank for $RELEASE_RTX_GPUS RTX"
      serve_vision="rtx:$encoder_rank" ;;
    *) release_die "vision placement unavailable; use VISION=off or provide tower headroom" ;;
  esac
  echo "  vision placement: $encoder_kind rank=$encoder_rank hash=$encoder_hash"
fi

start_coordinator() {
echo "== starting native RTX coordinator =="
local -a args=(--vision "$serve_vision" --audio "$AUDIO" serve-native "${attention_precision_args[@]}" "${vision_args[@]}" --snapshot "$v41_snapshot" --native-lib /opt/cuteafd/lib/libcuteafd_native.so --rtx-gpus "$RELEASE_RTX_GPUS" --embedding-placement "$EMBEDDING" --listen "$ADDR" --prefill-batch-tokens "$PREFILL_BATCH_TOKENS" --concurrency "$CONCURRENCY" --prefix-cache-entries "$PREFIX_CACHE_ENTRIES" "${v41_mark_args[@]}" --max-context-tokens "$MAX_CONTEXT_TOKENS" --max-output-tokens "$MAX_OUTPUT_TOKENS" --mapped-scale-preload-gib "$v41_mapped_scale_preload_gib")
[[ -z "$peers" ]] || args+=(--peers "$peers")
case "$(get EXPERT_USAGE on)" in
  on) args+=(--expert-usage) ;;
  off) args+=(--expert-usage=false) ;;
  *) release_die "EXPERT_USAGE must be on or off" ;;
esac
release_kv_reserve_args v41_kv_args
args+=("${v41_kv_args[@]}")
# Loop abort (boot-time only): unset keeps the daemon's shipped defaults.
for pair in 'LOOP_ABORT_RUN:--loop-abort-run' 'LOOP_ABORT_COPIES:--loop-abort-copies' \
  'LOOP_FAST_SPAN:--loop-fast-span' 'LOOP_FAST_COPIES:--loop-fast-copies'; do
  key_name="${pair%%:*}"; flag="${pair#*:}"
  [[ -z "${!key_name:-}" ]] || args+=("$flag" "${!key_name}")
done
[[ -z "${PREFILL_PACKING:-}" ]] || args+=(--prefill-packing "$PREFILL_PACKING")
[[ -z "$v41_decode_lanes" && "$v41_expert_swap_boundary" == off ]] || args+=(--decode-lanes "$resolved_decode_lanes")
if [[ ${v41_decode_graphs:-on} == on ]]; then args+=(--decode-graphs true); else args+=(--decode-graphs false); fi
if [[ -n "${v41_decode_graph_buckets:-}" ]] && family_wires_decode_graph_buckets deepseek_v41; then
  args+=(--decode-graph-buckets "$v41_decode_graph_buckets")
fi
[[ ( -z "$v41_decode_rows" || "$v41_decode_rows" == auto ) && "$resolved_decode_rows" == 64 ]] || args+=(--decode-rows "$resolved_decode_rows")
[[ -z "${V41_PREFILL_WAVES:-}" ]] || args+=(--prefill-waves "$V41_PREFILL_WAVES")
# DECODE_SHARE: as for every family (the engine's default 0.2; 0 prefills whole prompts).
[[ -z "$(get DECODE_SHARE)" ]] || args+=(--decode-share "$(get DECODE_SHARE)")
[[ -z "${V41_PREFILL_RESERVE_ROWS:-}" ]] || args+=(--prefill-reserve-rows "$V41_PREFILL_RESERVE_ROWS")
args+=("${memory_policy_args[@]}" --coordinator-weight-budget-gib "$v41_weight_budget_gib")
[[ -z "$spark_memory_samples" ]] || args+=(--spark-memory-samples "$spark_memory_samples")
[[ -z "${SERVED_MODEL_ID:-}" ]] || args+=(--model-id "$SERVED_MODEL_ID")
args+=("${api_args[@]}")
args+=(--http-queue-depth "${HTTP_QUEUE_DEPTH:-$CONCURRENCY}" --http-queue-wait-ms "$HTTP_QUEUE_WAIT_MS")
[[ "$RTX_EXPERT_LAYERS" == auto ]] || args+=(--rtx-expert-layers "$RTX_EXPERT_LAYERS")
args+=(--host-cache-bytes "$HOST_CACHE_BYTES")
[[ "${v41_host_cache_placement:-auto}" == auto ]] || args+=(--host-cache-placement "$v41_host_cache_placement")
[[ "${v41_kv_tier:-off}" == off ]] || args+=(--kv-tier "$v41_kv_tier")
[[ -z "$KV_POOL_SIZE" ]] || args+=(--kv-pool-size "$KV_POOL_SIZE")
if [[ -n "${POOL_TOKENS:-}" ]]; then
  planner_tokens="$POOL_TOKENS"; [[ "$planner_tokens" != auto ]] || planner_tokens=0
  args+=(--pool-tokens "$planner_tokens")
fi
[[ "$SPECULATOR" != dspark ]] || args+=(--dspark)
[[ -z "$draft_length" ]] || args+=(--draft-length "$draft_length")
args+=("${draft_policy_args[@]}")
[[ "$TP2_ATTENTION" != on ]] || args+=(--tp2-attention)
[[ "$TP2_QUERY_PROJECTION" != on ]] || args+=(--tp2-query-projection)
[[ "$TP2_OUTPUT_PROJECTION" != on ]] || args+=(--tp2-output-projection)
[[ "$TP2_DSPARK_EXPERTS" != on ]] || args+=(--tp2-dspark-experts)
[[ -z "$v41_l2_prefetch" ]] || args+=(--l2-prefetch "$v41_l2_prefetch")
[[ "$v41_engram_warm" != on ]] || args+=(--engram-warm)
[[ "${v41_engram_placement:-auto}" == auto ]] || args+=(--engram-placement "$v41_engram_placement")
args+=(${engram_args[@]+"${engram_args[@]}"} ${v41_drafter_args[@]+"${v41_drafter_args[@]}"} ${v41_expert_swap_boundary_args[@]+"${v41_expert_swap_boundary_args[@]}"})
release_serving_docker_args
docker run -d --cidfile "$v41_coordinator_cidfile" "${RELEASE_SERVING_ARGS[@]}" --name "$coordinator" --restart no "${RELEASE_COORDINATOR_DEVICE_ARGS[@]}" ${RELEASE_MANAGED_LABELS[@]+"${RELEASE_MANAGED_LABELS[@]}"} --network host --ipc host --ulimit memlock=-1:-1 --device=/dev/infiniband \
  --security-opt "seccomp=$repo_root/docker/seccomp-code-bench.json" \
  -e "CUTEAFD_RELEASE_CONFIG_SHA256=$fingerprint" -e "RUST_LOG=${RUST_LOG:-info}" \
  -e "CUTEAFD_V41_IMAGE_ADMISSIONS=${CUTEAFD_V41_IMAGE_ADMISSIONS:-2}" \
  "${rdma_env_args[@]}" "${bench_nonce_env_args[@]}" "${trace_args[@]}" "${graph_census_args[@]}" ${profile_args[@]+"${profile_args[@]}"} \
  "${shared_env_args[@]}" "${thermal_args[@]}" "${probe_args[@]}" \
  "${wip_mount_args[@]}" \
  "${api_mount_args[@]}" ${sidecar_auth_mount_args[@]+"${sidecar_auth_mount_args[@]}"} -e "CUTEAFD_IMAGE=$COORDINATOR_DOCKER_INFERENCE" -v "$bench_dir:/run/cuteafd/bench" -v "$fidelity_cache:/run/cuteafd/fidelity" -e CUTEAFD_FIDELITY_CACHE=/run/cuteafd/fidelity \
  ${profile_wrapper_args[@]+"${profile_wrapper_args[@]}"} \
  "${namespace_mount_args[@]}" "$COORDINATOR_DOCKER_INFERENCE" ${profile_wrapper[@]+"${profile_wrapper[@]}"} cuteafd "${graph_policy_args[@]}" "${args[@]}" >/dev/null
release_save_launch_identity "${INSTANCE:-}" "$ADDR" "$EXPERT_PORT" \
  "$(IFS=,; echo "${v41_launched_sparks[*]}")" "$gpu_index_csv" deepseek_v41 "$RELEASE_CONFIG"
v41_saved_identity=1
}
deadline=$((SECONDS + ${CUTEAFD_RELEASE_READY_TIMEOUT_SECONDS:-900}))
if [[ -n "${CUTEAFD_TEST_POST_PROBE_BARRIER_DIR:-}" ]]; then
  _barrier_dir="$CUTEAFD_TEST_POST_PROBE_BARRIER_DIR"
  [[ -d "$_barrier_dir" && ! -L "$_barrier_dir" && -O "$_barrier_dir" ]] ||
    release_die "CUTEAFD_TEST_POST_PROBE_BARRIER_DIR must be an owned non-symlink directory"
  [[ "$(stat -c '%a' "$_barrier_dir" 2>/dev/null || true)" == "700" ]] ||
    release_die "CUTEAFD_TEST_POST_PROBE_BARRIER_DIR must have mode 0700"
  [[ ! -L "$_barrier_dir/ready" ]] || release_die "post-probe barrier ready path must not be a symlink"
  printf '%s\n' "$$" > "$_barrier_dir/.ready.$$"
  mv -f "$_barrier_dir/.ready.$$" "$_barrier_dir/ready"
  echo "== waiting for post-probe barrier acknowledgment =="
  while true; do
    [[ ! -L "$_barrier_dir/ack" ]] || release_die "post-probe barrier ack path must not be a symlink"
    [[ ! -f "$_barrier_dir/ack" ]] || break
    ((SECONDS < deadline)) || release_die "post-probe barrier acknowledgment timed out"
    sleep 0.1
  done
  [[ "$(cat "$_barrier_dir/ack" 2>/dev/null || true)" == "ok" ]] ||
    release_die "post-probe barrier aborted by caller"
fi
echo "== starting native Spark experts =="
release_configure_ssh_transport
v41_worker_start_pids=()
for i in "${spark_worker_ranks[@]}"; do
  host="${hosts[$i]}"; remote="${spark_prefix}-${host}-${EXPERT_PORT}"
  # ssh joins its arguments into one remote command line, which drops empty
  # arguments and shifts every later position; quote each one explicitly.
  if ! worker_budget="$(release_spark_role_budget "$count_plan" "$i" 2>/dev/null)"; then
    worker_budget=$((120 * 1024 * 1024 * 1024))
  fi
  v41_worker_layout_slot="__none__"
  if [[ -n "$wip_slot" ]]; then
    v41_worker_layout_slot="${v41_spark_wip_layout_slot[$i]:-}"
    [[ -n "$v41_worker_layout_slot" ]] ||
      release_die "missing staged WIP layout receipt for Spark rank $i ($host)"
  fi
  remote_args=("$SPARK_EXPERT_DOCKER_INFERENCE" "$remote" "$i" "$worker_budget" "$EXPERT_PORT" "$snapshot_rel" "$fingerprint" "$spark_transport_world" "${CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP:-}" "${CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES:-}" "${RUST_LOG:-info}" "$v41_worker_layout_slot")
  worker_encoder_rank=-1
  for vision_rank in "${spark_vision_ranks[@]}"; do
    [[ "$vision_rank" != "$i" ]] || worker_encoder_rank="$i"
  done
  remote_args+=("$worker_encoder_rank" "$encoder_port" "$encoder_hash" "$RELEASE_MODEL_REVISION")
  if release_spark_role_has_transport_worker "$count_plan" "$i"; then remote_args+=(1); else remote_args+=(0); fi
  # Optional Spark-hosted Qwen3-ASR and/or Qwen3-TTS sidecar args (`--sidecar-args ...`)
  if [[ "$i" == "$sidecar_spark_asr_rank" || "$i" == "$sidecar_spark_tts_rank" ]]; then
    v41_sc_lane="${sidecar_spark_asr_lane:-$sidecar_spark_tts_lane}"
    v41_sc_port="${sidecar_spark_asr_port:-$sidecar_spark_tts_port}"
    if [[ "$i" == "$sidecar_spark_tts_rank" ]]; then
      v41_sc_lane="$sidecar_spark_tts_lane"
      v41_sc_port="$sidecar_spark_tts_port"
    fi
    v41_sc_only=1
    ! release_spark_role_has_transport_worker "$count_plan" "$i" || v41_sc_only=0
    remote_args+=(--sidecar-args
      "${v41_sc_lane}:${v41_sc_port}"
      "$sidecar_spark_remote_auth_file"
      "$sidecar_spark_plan_hash"
      "$v41_sc_only")
    if [[ "$i" == "$sidecar_spark_asr_rank" ]]; then
      remote_args+=(--asr
        "$sidecar_spark_asr_snapshot"
        "${sidecar_spark_asr_snapshot_rel:-__local__}"
        "$sidecar_spark_asr_model_id"
        "$sidecar_spark_asr_pool"
        "$sidecar_spark_asr_max_new")
    fi
    if [[ "$i" == "$sidecar_spark_tts_rank" ]]; then
      remote_args+=(--tts
        "$sidecar_spark_tts_snapshot"
        "${sidecar_spark_tts_snapshot_rel:-__local__}"
        "$sidecar_spark_tts_model_id"
        "$sidecar_spark_tts_default_voice")
    fi
  fi
  # Docker options for this worker follow a sentinel, after every positional argument:
  # PROFILE switches (absent unless set), the shared worker environment and a
  # PROFILE_SPARK rank's stop options; its profiler argv follows --profile-wrapper.
  release_profile_docker_args "${PROFILE:-}" "${PROFILE_DIR:-}" "$host" "${PROFILE_SPARK:-}"
  release_managed_docker_labels "${INSTANCE:-}" "$ADDR" "$EXPERT_PORT" "" "$host"
  remote_args+=(--profile-args ${RELEASE_MANAGED_LABELS[@]+"${RELEASE_MANAGED_LABELS[@]}"} ${RELEASE_PROFILE_ARGS[@]+"${RELEASE_PROFILE_ARGS[@]}"} "${shared_worker_env_args[@]}")
  release_profile_spark_wrapper "${PROFILE_SPARK:-}" "${PROFILE_SPARK_RANKS:-}" "${PROFILE_DIR:-}" "$host" "$i" "$SPARK_COUNT" \
    "${PROFILE_SPARK_NCU_KERNEL:-}" "${PROFILE_SPARK_NCU_COUNT:-}" "${PROFILE_SPARK_NCU_SET:-}" \
    "${PROFILE_SPARK_NCU_SKIP:-}" "${PROFILE_SPARK_NSYS_GPU_METRICS:-}"
  if ((${#RELEASE_PROFILE_WRAPPER[@]})); then
    remote_args+=("${RELEASE_PROFILE_WRAPPER_DOCKER_ARGS[@]}" --profile-wrapper "${RELEASE_PROFILE_WRAPPER[@]}")
  fi
  # SPARK_MEMORY_CAP / SPARK_RESERVE: the worker's global memory flags, always
  # the last segment, behind their own sentinel.
  [[ -z "${spark_memory_args[*]-}" ]] || remote_args+=(--memory-args "${spark_memory_args[@]}")
  ssh ${release_ssh_opts[@]+"${release_ssh_opts[@]}"} "$host" "$(declare -f release_die release_hub_mounts release_serving_docker_args release_kernel_cache release_require_owned_state release_require_writable_state cuteafd_cdi_require cuteafd_cdi_gpu_args); export -f release_die release_hub_mounts release_serving_docker_args release_kernel_cache release_require_owned_state release_require_writable_state cuteafd_cdi_require cuteafd_cdi_gpu_args; CUTEAFD_KERNEL_CACHE_DIR=$(printf %q "${CUTEAFD_KERNEL_CACHE_DIR:-}") HF_HOME=$(printf %q "$hf_home") CUTEAFD_SITE_HUB=$site_hub CUTEAFD_NAMESPACE_ROOT=$(printf %q "$namespace_root") CUTEAFD_REMOTE_CACHE_ROOT=$(release_remote_cache_root) bash -s -- $(printf '%q ' "${remote_args[@]}")" >"$v41_started_dir/rank-${i}-${host}.cid" <<'REMOTE' &
set -euo pipefail
namespace_root="${CUTEAFD_NAMESPACE_ROOT:-/mnt/sparknest}"
image="$1"; name="$2"; rank="$3"; budget="$4"; port="$5"; snapshot_rel="$6"; fingerprint="$7"; world="$8"
# Optional RDMA tuning, forwarded only when the operator set it.
rdma_env="${9:-}"; execution_lanes="${10:-}"
# The operator's RUST_LOG reaches the worker too (a quoted heredoc does not
# see the caller's environment).
rust_log="${11:-info}"
wip_slot="${12:-__none__}"
wip_layout_slot="$wip_slot"
encoder_args=()
if [[ "$rank" == "${13:--1}" ]]; then
  encoder_flag=--encoder
  [[ "${17}" == 1 ]] || encoder_flag=--encoder-only
  encoder_args=("$encoder_flag" --encoder-listen "0.0.0.0:${14}" --encoder-plan-hash "${15}" --encoder-revision "${16}" --encoder-max-tokens 1024)
fi
wip_args=()
if [[ "$wip_slot" != __none__ ]]; then
  # This Spark's canonical cache root, expanded from its own $HOME by the ssh login shell.
  layout="${CUTEAFD_REMOTE_CACHE_ROOT:?missing remote cache root}/wip-run/$wip_layout_slot"
  wip_leaf="${wip_layout_slot##*/}"
  wip_serving_instance="${wip_leaf#serve-}"
  wip_serving_instance="${wip_serving_instance%%@*}"
  wip_args=(--label "io.cuteafd.serving.instance=$wip_serving_instance"
    -v "$layout/bin:/opt/cuteafd/bin:ro" -v "$layout/lib:/opt/cuteafd/lib:ro"
    -v "$layout/share:/opt/cuteafd/share:ro"
    -v "$layout/source:/source:ro" -e PYTHONPATH=/source/third_party/sparkinfer
    -e "PATH=/opt/cuteafd/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    -e CUTEAFD_NATIVE_LIB=/opt/cuteafd/lib/libcuteafd_native.so
    --entrypoint /opt/cuteafd/share/release-entrypoint.sh)
fi
memory_args=()
for ((memory_at = 1; memory_at <= $#; memory_at++)); do
  [[ "${!memory_at}" != --memory-args ]] || { memory_args=("${@:memory_at+1}"); set -- "${@:1:memory_at-1}"; break; }
done
profile_args=() profile_wrapper=()
for ((profile_at = 1; profile_at <= $#; profile_at++)); do
  [[ "${!profile_at}" != --profile-args ]] || { profile_args=("${@:profile_at+1}"); set -- "${@:1:profile_at-1}"; break; }
done
hf_home="${HF_HOME:?missing HF_HOME}"
release_hub_mounts "$namespace_root" "$CUTEAFD_SITE_HUB" "$hf_home" "$snapshot_rel"
worker_snapshot="$RELEASE_HUB_SNAPSHOT"
worker_mounts=("${RELEASE_HUB_MOUNTS[@]}")
append_unique_mount() {
  local spec="$1" dst existing existing_dst
  dst="${spec#*:}"; dst="${dst%%:*}"
  for existing in "${worker_mounts[@]}" ${sidecar_worker_mounts[@]+"${sidecar_worker_mounts[@]}"}; do
    [[ "$existing" != -v ]] || continue
    existing_dst="${existing#*:}"; existing_dst="${existing_dst%%:*}"
    [[ "$existing_dst" != "$dst" ]] || return 0
  done
  sidecar_worker_mounts+=(-v "$spec")
}
sidecar_worker_args=() sidecar_worker_mounts=()
for ((sc_at = 1; sc_at <= $#; sc_at++)); do
  if [[ "${!sc_at}" == --sidecar-args ]]; then
    sc_vals=("${@:sc_at+1}")
    sc_listen="${sc_vals[0]}" sc_auth="${sc_vals[1]}" sc_hash="${sc_vals[2]}" sc_only="${sc_vals[3]}"
    append_unique_mount "$sc_auth:/run/cuteafd/sidecar/auth.key:ro"
    [[ "$sc_only" != 1 ]] || sidecar_worker_args+=(--sidecar-only)
    sidecar_worker_args+=(
      --sidecar-listen "$sc_listen"
      --sidecar-auth-file /run/cuteafd/sidecar/auth.key
      --sidecar-plan-hash "$sc_hash"
    )
    sc_idx=4
    while ((sc_idx < ${#sc_vals[@]})); do
      case "${sc_vals[sc_idx]}" in
        --asr)
          sc_snap="${sc_vals[sc_idx+1]}" sc_snap_rel="${sc_vals[sc_idx+2]}"
          sc_model="${sc_vals[sc_idx+3]}" sc_pool="${sc_vals[sc_idx+4]}" sc_max_new="${sc_vals[sc_idx+5]}"
          if [[ "$sc_snap_rel" != __local__ ]]; then
            release_hub_mounts "$namespace_root" "$CUTEAFD_SITE_HUB" "$hf_home" "$sc_snap_rel"
            sc_worker_snap="$RELEASE_HUB_SNAPSHOT"
            for ((m_idx = 0; m_idx + 1 < ${#RELEASE_HUB_MOUNTS[@]}; m_idx += 2)); do
              append_unique_mount "${RELEASE_HUB_MOUNTS[m_idx+1]}"
            done
          else
            sc_worker_snap="$sc_snap"
            append_unique_mount "$sc_snap:$sc_snap:ro"
          fi
          sidecar_worker_args+=(
            --sidecar-asr-snapshot "$sc_worker_snap"
            --sidecar-asr-model-id "$sc_model"
            --sidecar-asr-pool-tokens "$sc_pool"
            --sidecar-asr-max-new-tokens "$sc_max_new"
          )
          sc_idx=$((sc_idx + 6))
          ;;
        --tts)
          sc_tts_snap="${sc_vals[sc_idx+1]}" sc_tts_rel="${sc_vals[sc_idx+2]}"
          sc_tts_model="${sc_vals[sc_idx+3]}" sc_tts_voice="${sc_vals[sc_idx+4]}"
          if [[ "$sc_tts_rel" != __local__ ]]; then
            release_hub_mounts "$namespace_root" "$CUTEAFD_SITE_HUB" "$hf_home" "$sc_tts_rel"
            sc_tts_worker_snap="$RELEASE_HUB_SNAPSHOT"
            for ((m_idx = 0; m_idx + 1 < ${#RELEASE_HUB_MOUNTS[@]}; m_idx += 2)); do
              append_unique_mount "${RELEASE_HUB_MOUNTS[m_idx+1]}"
            done
          else
            sc_tts_worker_snap="$sc_tts_snap"
            append_unique_mount "$sc_tts_snap:$sc_tts_snap:ro"
          fi
          sidecar_worker_args+=(
            --sidecar-tts-snapshot "$sc_tts_worker_snap"
            --sidecar-tts-model-id "$sc_tts_model"
            --sidecar-tts-default-voice "$sc_tts_voice"
          )
          sc_idx=$((sc_idx + 5))
          ;;
        *)
          release_die "unexpected token in --sidecar-args: ${sc_vals[sc_idx]}"
          ;;
      esac
    done
    break
  fi
done
for ((profile_at = 0; profile_at < ${#profile_args[@]}; profile_at++)); do
  if [[ "${profile_args[profile_at]}" == --profile-wrapper ]]; then
    profile_wrapper=("${profile_args[@]:profile_at+1}")
    profile_args=("${profile_args[@]:0:profile_at}")
    break
  fi
done
for ((profile_at = 0; profile_at + 1 < ${#profile_args[@]}; profile_at++)); do
  [[ "${profile_args[profile_at]}" != -v ]] || { mkdir -p "${profile_args[profile_at+1]%%:*}"; release_require_writable_state "${profile_args[profile_at+1]%%:*}"; }
done
rdma_args=()
[[ -z "$rdma_env" ]] || rdma_args+=(-e "CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP=$rdma_env")
[[ -z "$execution_lanes" ]] || rdma_args+=(-e "CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES=$execution_lanes")
# A fixed INFO default makes the worker's structured startup evidence
# (`rank`/`world`/`role`/`intermediate`) observable; without it EnvFilter is
# ERROR and the readiness line never reaches the container log. This adds no
# positional argument, so the worker argument contract is unchanged.
release_serving_docker_args
cuteafd_cdi_gpu_args all || exit 2
expert_args=(--rank "$rank" --device-budget-bytes "$budget")
[[ "${17}" != 1 ]] || expert_args=(--rank "$rank" --world "$world" --device-budget-bytes "$budget" --listen "0.0.0.0:$port")
cid_dir="$(mktemp -d "${TMPDIR:-/tmp}/cuteafd-worker-cid-XXXXXX")"
cid_file="$cid_dir/cid"
rm_started_cid() {
  if [[ -s "$cid_file" ]]; then
    local _c
    _c="$(tr -d '[:space:]' <"$cid_file" 2>/dev/null || true)"
    [[ -z "$_c" ]] || docker rm -f "$_c" >/dev/null 2>&1 || true
  fi
  rm -rf "$cid_dir"
}
trap 'rm -rf "$cid_dir"' EXIT
trap 'rm_started_cid; exit 143' HUP INT TERM
trap 'rm_started_cid; exit 141' PIPE
run_rc=0
docker run -d --cidfile "$cid_file" "${RELEASE_SERVING_ARGS[@]}" --name "$name" --restart no "${CUTEAFD_CDI_ARGS[@]}" --network host --ipc host --ulimit memlock=-1:-1 --device=/dev/infiniband -e "CUTEAFD_RELEASE_CONFIG_SHA256=$fingerprint" -e "RUST_LOG=$rust_log" "${rdma_args[@]}" "${wip_args[@]}" ${profile_args[@]+"${profile_args[@]}"} "${worker_mounts[@]}" ${sidecar_worker_mounts[@]+"${sidecar_worker_mounts[@]}"} "$image" ${profile_wrapper[@]+"${profile_wrapper[@]}"} cuteafd ${memory_args[@]+"${memory_args[@]}"} expertd-native --snapshot "$worker_snapshot" --native-lib /opt/cuteafd/lib/libcuteafd_native.so "${expert_args[@]}" "${encoder_args[@]}" ${sidecar_worker_args[@]+"${sidecar_worker_args[@]}"} >/dev/null || run_rc=$?
if [[ -s "$cid_file" ]]; then
  if ! printf 'CUTEAFD_CID=%s\n' "$(tr -d '[:space:]' <"$cid_file")"; then
    rm_started_cid
    exit 141
  fi
fi
exit "$run_rc"
REMOTE
  v41_worker_start_pids+=("$!")
done
v41_worker_start_failed=0
for pid in ${v41_worker_start_pids[@]+"${v41_worker_start_pids[@]}"}; do wait "$pid" || v41_worker_start_failed=1; done
v41_worker_start_pids=()
((v41_worker_start_failed == 0)) || exit 1
release_managed_docker_labels "${INSTANCE:-}" "$ADDR" "$EXPERT_PORT" "$gpu_index_csv"

worker_ready_markers=()
for i in "${spark_worker_ranks[@]}"; do
  if [[ "$i" == "$sidecar_spark_asr_rank" || "$i" == "$sidecar_spark_tts_rank" ]] && ! release_spark_role_has_transport_worker "$count_plan" "$i"; then
    worker_ready_markers[i]='sidecar-only worker ready'
  else
    worker_ready_markers[i]="$(release_spark_role_ready_marker "$count_plan" "$i")"
  fi
done

# Bootstrap-ready workers can still exit while waiting for coordinator selection.
# Keep inspecting every rank until all are ready, reading each marker only once.
# A connect-and-close probe is an invalid selection frame and kills the worker.
while true; do
  workers_ready=1
  for i in "${!worker_ready_markers[@]}"; do
    host="${hosts[$i]}"; remote="${spark_prefix}-${host}-${EXPERT_PORT}"
    # Only a successful inspect can establish terminal state. Retry transport
    # and daemon failures under the same deadline as a still-loading worker.
    if worker_state="$(release_ssh "$host" "
      state=\$(docker inspect -f '{{.State.Status}}:{{.State.ExitCode}}' '$remote') || exit 1
      case \$state in
        running:*)
          [ -z '${worker_ready_markers[i]}' ] || docker logs '$remote' 2>&1 | grep -q '${worker_ready_markers[i]}'
          ;;
        exited:*|dead:*) echo \"\$state\" ;;
        *) exit 1 ;;
      esac" 2>/dev/null)"; then
      # Ignore any login banner preceding the probe's output.
      if [[ "${worker_state##*$'\n'}" =~ ^(exited|dead):([0-9]+)$ ]]; then
        worker_failure="$host native expert rank $i ${BASH_REMATCH[1]} during startup (exit code ${BASH_REMATCH[2]})"
        release_ssh "$host" "docker logs --tail 100 '$remote'" >&2 || true
        release_die "$worker_failure"
      fi
      worker_ready_markers[i]=''
    elif ((SECONDS >= deadline)); then
      release_ssh "$host" "docker logs --tail 100 '$remote'" >&2 || true
      release_die "$host native expert did not become ready"
    else
      workers_ready=0
    fi
  done
  ((workers_ready)) && break
  sleep 1
done

start_coordinator
api_url="$(release_probe_url "$ADDR")"
until coordinator_healthy "$api_url" "$v41_coordinator_cidfile" &&
  release_api_advertises_native_model "$api_url" "$RELEASE_NATIVE_API_MODEL_ID"; do
  [[ "$(docker inspect -f '{{.State.Status}}' "$coordinator" 2>/dev/null)" == running ]] || { docker logs --tail 200 "$coordinator" >&2 || true; release_die "native coordinator exited during startup"; }
  ((SECONDS < deadline)) || { docker logs --tail 200 "$coordinator" >&2 || true; release_die "native API did not become ready"; }
  sleep 1
done
check_started_coordinator "${v41_coordinator_cidfile}"
# Keep host-side sidecar auth bind-mount files for the container lifetime (so restarts
# preserve `/run/cuteafd/sidecar/auth.key`); teardown/stop paths remove them alongside the containers.
trap cleanup_wip_ephemeral_dirs EXIT
trap 'cleanup_wip_ephemeral_dirs; trap - INT; kill -INT $$' INT
trap 'cleanup_wip_ephemeral_dirs; trap - TERM; kill -TERM $$' TERM
echo "CUTEAFD native API is ready at $api_url/v1/"
if ((console_supported)); then release_print_console_link "http://$(hostname):${ADDR##*:}"; fi
echo "  API model: $RELEASE_NATIVE_API_MODEL_ID"
echo "  checkpoint: $RELEASE_MODEL_ID@$RELEASE_MODEL_REVISION"
((${#engram_args[@]} == 0)) || echo "  Engram tables: $engram_model@$engram_revision"
[[ -z "$v41_drafter" ]] || echo "  dSpark drafter: $v41_drafter"
echo "  RTX layout: $RELEASE_RTX_GPUS GPU(s), host indices $gpu_index_csv ($gpu_uuid_csv)"
echo "  cache: FP4 compressed source, FP8 SWA, FP4 index"
echo "  concurrency: $CONCURRENCY; retained turns: $PREFIX_CACHE_ENTRIES"
echo "  context/output: $MAX_CONTEXT_TOKENS/$MAX_OUTPUT_TOKENS; dSpark: $SPECULATOR"
shared_surface_unqualified_work_warnings "$coordinator"
}

# The family: run.sh passes --family; a direct call reads the checkpoint's own config.json.
core_view="$(get CORE_VIEW original)"
case "$core_view" in
  original|fp8-compact) selected_config=config.json ;;
  k8-compact) selected_config=config.k8.json ;;
  k6-compact) selected_config=config.k6.json ;;
  *) release_die "CORE_VIEW must be original, k8-compact, k6-compact or fp8-compact" ;;
esac
detected_family="$(release_config_family "$config" "CORE_VIEW=$core_view")"
# FAMILY names the build family for a checkpoint whose metadata is not local yet (wip.sh);
# by launch the metadata is local, so the declared family must be the one it names.
[[ -z "$(get FAMILY)" || "$(get FAMILY)" == "$detected_family" ]] ||
  release_die "FAMILY=$(get FAMILY) does not match the checkpoint ($detected_family)"
[[ -n "$family" ]] || family="$detected_family"
core_view_args=(--core-view "$core_view")
serve_core_view_args=()
case "$family" in
  glm5|glm5_flash|glm54|kimi_k3|step5|muse_spark|minimax_m3|inkling2|inkling2_mini|hy4_flash|hy4|ernie55_flash|ergo|qwen4_moe|nemochonk) serve_core_view_args=("${core_view_args[@]}") ;;
  *) [[ "$core_view" == original ]] || release_die "CORE_VIEW=$core_view is unsupported for $family" ;;
esac
# Opt-in #1405 native packed GPU execution for FITQ 2.0 kv_a (plain8 rot_out=64)
# and fq6 vision GEMMs on Ling-3.3 and GLM-5.4 (off by default; forwarded to plan,
# coordinator serve, and Spark expertd-native vision workers).
fitq2_native_non128="$(get FITQ2_NATIVE_NON128 off)"
case "$fitq2_native_non128" in
  off|on) ;;
  *) release_die "FITQ2_NATIVE_NON128 must be on or off" ;;
esac
fitq2_native_non128_args=()
fitq2_native_non128_worker_args=""
if [[ "$fitq2_native_non128" == on ]]; then
  [[ "$family" == ling33 || "$family" == glm54 ]] ||
    release_die "FITQ2_NATIVE_NON128=on is unsupported for $family (supported: ling33, glm54)"
  fitq2_native_non128_args=(--fitq2-native-non128)
  fitq2_native_non128_worker_args=" --fitq2-native-non128"
fi
# Opt-in #1520 partial/online RTX expert cache swap boundary for FITQ 2.0 paging
# families (off by default; forwarded as --expert-swap-boundary to cuteafd plan and
# coordinator serve only — Spark expertd-native workers construct pull_export
# unconditionally and never consume this key).
expert_swap_boundary="$(get EXPERT_SWAP_BOUNDARY off)"
release_validate_expert_swap_boundary "$expert_swap_boundary"
expert_swap_boundary_args=()
if [[ "$expert_swap_boundary" != off ]]; then
  if ! family_supports_expert_swap_boundary "$family"; then
    printf -v _esb_supported '%s, ' "${EXPERT_SWAP_BOUNDARY_FAMILIES[@]}"
    release_die "EXPERT_SWAP_BOUNDARY=$expert_swap_boundary is unsupported for $family (supported: ${_esb_supported%, })"
  fi
  expert_swap_boundary_args=(--expert-swap-boundary "$expert_swap_boundary")
fi
# Test switch for the prefill of partly cached layers; the plan and the coordinator take it, the Sparks do not.
expert_prefill_on_card="$(get EXPERT_PREFILL_ON_CARD none)"
release_validate_expert_prefill_on_card "$expert_prefill_on_card"
if [[ "$expert_prefill_on_card" != none ]]; then
  family_supports_expert_prefill_on_card "$family" ||
    release_die "EXPERT_PREFILL_ON_CARD=$expert_prefill_on_card is unsupported for $family (supported: ${EXPERT_PREFILL_ON_CARD_FAMILIES[*]})"
  [[ "$expert_swap_boundary" != off ]] ||
    release_die "EXPERT_PREFILL_ON_CARD=$expert_prefill_on_card needs EXPERT_SWAP_BOUNDARY=static or on"
  expert_swap_boundary_args+=(--expert-prefill-on-card "$expert_prefill_on_card")
fi

# Only for explicit transport diagnostics. Keep the Docker plan, coordinator
# and remote workers on the same geometry, including the dry deployment plan.
ring_profile_env=()
if [[ ",$(get PROFILE)," == *,transport-timing,* ]]; then
  for key in CUTEAFD_VERBS_HOST_RING_DEPTH CUTEAFD_VERBS_HOST_RING_SLOT_BYTES; do
    value="${!key-}"
    [[ -n "${value//[[:space:]]/}" ]] || continue
    case "$family" in
      glm5|glm5_flash|mimo_v2|step5|qwen4_moe) ;;
      *) release_die "$key is unsupported for $family transport profiling" ;;
    esac
    ring_profile_env+=(-e "$key=$value")
  done
fi

[[ "$family" == deepseek_v41 || "$family" == deepseek_v4 || "$(get TP2_DSPARK_EXPERTS off)" != on ]] ||
  release_die "TP2_DSPARK_EXPERTS requires V4/V4.1, two selected RTX GPUs and dSpark"
if [[ "$family" == deepseek_v41 ]]; then
  [[ "$detected_family" == deepseek_v41 ]] ||
    release_die "--family deepseek_v41 does not match the checkpoint ($detected_family)"
  attention_placement="$(get ATTENTION_PLACEMENT auto)"
  launch_deepseek_v41
  exit 0
fi
# Validate the name before it is used to identify allocations during admission.
if ((RELEASE_MANAGED_LEASE)); then
  if [[ -z "$(get INSTANCE)" ]]; then
    cfg[INSTANCE]="$RELEASE_LEASE_INSTANCE"
  fi
  if [[ ",$_RELEASE_EXPLICIT_OVERRIDE_KEYS," != *,ADDR,* ]]; then
    _cur_addr="$(get ADDR)"
    if [[ -z "${cfg_file[ADDR]:-}" || "${_cur_addr##*:}" == 8000 ]]; then
      if [[ -n "$_cur_addr" && "$_cur_addr" == *:* ]]; then
        _bind_host="${_cur_addr%:*}"
      elif [[ "$family" == ergo ]]; then
        _bind_host="127.0.0.1"
      else
        _bind_host="0.0.0.0"
      fi
      cfg[ADDR]="${_bind_host}:${RELEASE_LEASE_API_PORT}"
    fi
  fi
  if [[ ",$_RELEASE_EXPLICIT_OVERRIDE_KEYS," != *,EXPERT_PORT,* ]]; then
    _cur_ep="$(get EXPERT_PORT)"
    if [[ -z "${cfg_file[EXPERT_PORT]:-}" || "$_cur_ep" == 19441 ]]; then
      cfg[EXPERT_PORT]="$RELEASE_LEASE_EXPERT_PORT"
    fi
  fi
fi
instance="$(get INSTANCE)"
[[ -z "$instance" || "$instance" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$ ]] || { echo "INSTANCE must be [A-Za-z0-9_.-]" >&2; exit 2; }
coordinator_name="cuteafd-coordinator${instance:+-$instance}"
model="$(get MODEL_ID)"
revision="$(get MODEL_REVISION)"
hf_home="${HF_HOME:-$namespace_root/hf-home}"
hub="$(release_resolve_bounded "$hf_home/hub")" || exit 2
root="$hub/models--${model//\//--}"
if [[ -z "$revision" ]]; then
  revision="$(release_resolve_model_revision "$model" "" "$hf_home")" ||
    { echo "MODEL_REVISION is empty and the revision of $model could not be resolved (error above); fix that, or set MODEL_REVISION" >&2; exit 1; }
fi
snapshot_rel="hub/models--${model//\//--}/snapshots/$revision"
# Resolves and checks the snapshot under the SparkNest deadline (#692).
release_hub_mounts "$namespace_root" "$site_hub" "$hf_home" "$snapshot_rel"
snapshot="$RELEASE_HUB_SNAPSHOT"
if [[ "$selected_config" == config.json && ! -f "$snapshot/config.json" && -f "$snapshot/params.json" ]]; then
  selected_config=params.json
fi
generic_worker_mounts=("${RELEASE_HUB_MOUNTS[@]}")
# Family, the serving command and the layers with routed experts (a checkpoint
# file read, bounded like the resolution above).
[[ "$selected_config" != config.json || -f "$snapshot/config.json" || ! -f "$snapshot/params.json" ]] ||
  selected_config=params.json
described_status=0
described="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" \
  python3 "$repo_root/scripts/lib/checkpoint-family.py" "$snapshot/$selected_config")" || described_status=$?
case "$described_status" in
  0) ;;
  124|137) release_die "checkpoint unavailable: reading $hf_home/$snapshot_rel/$selected_config did not answer in time (SparkNest mount)" ;;
  *) exit 2 ;;
esac
read -r detected model_type first_layer last_layer <<<"$described"
case "$detected:$(get SPARK_PREFILL_REPLY_FORMAT):$(get SPARK_DECODE_REPLY_FORMAT)" in
  ergo:*|*:i8:*|*:i6:*|*:*:i8|*:*:i6)
    [[ "$detected" == ergo ]] ||
      release_die "SPARK_PREFILL_REPLY_FORMAT / SPARK_DECODE_REPLY_FORMAT = i8 or i6 is an Ergo reply format" ;;
esac
# Ergo resolves mean per phase at startup against its checkpoint (docs/options.md); svd is not bound yet.
case "$(get SPARK_REPLY_TRANSFORM "")" in
  ""|off) ;;
  mean) [[ "$detected" == ergo ]] ||
    release_die "SPARK_REPLY_TRANSFORM=mean applies to Ergo's per-expert partial replies; leave it off" ;;
  svd) release_die "SPARK_REPLY_TRANSFORM=svd is refused: the reply-transform kernels are not bound in this build; leave it off" ;;
  *) release_die "SPARK_REPLY_TRANSFORM must be off, mean or svd" ;;
esac
[[ -z "$family" || "$family" == "$detected" ]] ||
  { echo "--family $family does not match the checkpoint ($detected, model_type $model_type)" >&2; exit 2; }
family="$detected"
if [[ "$family" == qwen4_moe && ${#ring_profile_env[@]} -gt 0 ]]; then
  jq -e '.quantization_config.quant_method | . == "fp8" or . == "exl3" or . == "fitq"' "$snapshot/$selected_config" >/dev/null ||
    release_die "Spark ring overrides require a Qwen4 MoE FP8, EXL3 or FITQ checkpoint"
fi
if [[ "$family" == hy4_flash ]]; then
  # A model trained on BF16 Engram rows (engram_fp8_embedding false) reads its own tables. For any other, a
  # FITQ 2.0 package without FP8 Engram tables (engram_fp8 in its cuteafd.json) takes them, and an
  # unencoded vision tower, from a second checkpoint (hy4_flash/second_source.rs).
  hy4f_quant="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" \
    jq -r 'if (.text_config // .).engram_fp8_embedding == false then "bf16-tables" else .quantization_config.quant_method // "" end' \
    "$snapshot/$selected_config")" ||
    release_die "checkpoint unavailable: reading $hf_home/$snapshot_rel/$selected_config failed or did not answer in time"
  if [[ "$hy4f_quant" == bf16-tables ]]; then
    [[ "$(get ENGRAM_PLACEMENT auto)" != spark ]] ||
      release_die "ENGRAM_PLACEMENT=spark is unsupported for BF16 Engram tables (engram_fp8_embedding is false); use ENGRAM_PLACEMENT=local"
    engram_source_refuse "$model"
  elif [[ "$hy4f_quant" == fitq ]]; then
    # One limit for finding and reading the file: both can hang on a stalled SparkNest mount.
    hy4f_tables="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" sh -c \
      '[ ! -f "$1" ] || exec jq ".engram_fp8 != null" "$1"' sh "$snapshot/cuteafd.json")" ||
      release_die "checkpoint unavailable: reading $hf_home/$snapshot_rel/cuteafd.json failed or did not answer in time"
    if [[ "$hy4f_tables" == true ]]; then
      [[ "$(get ENGRAM_PLACEMENT auto)" != spark ]] ||
        release_die "ENGRAM_PLACEMENT=spark is not supported yet for a Hy4-flash FITQ 2.0 checkpoint with its own FP8 Engram tables: it has not been tested; use ENGRAM_PLACEMENT=local"
      engram_source_refuse "$model"
    else
      [[ "$(get ENGRAM_PLACEMENT auto)" != spark ]] ||
        release_die "ENGRAM_PLACEMENT=spark is unsupported for a Hy4-flash FITQ 2.0 checkpoint: its Engram tables come from a second checkpoint that only the coordinator opens; use ENGRAM_PLACEMENT=local"
      engram_source_select "$model" "$HY4_FLASH_ENGRAM_MODEL" "$HY4_FLASH_ENGRAM_MODEL_REVISION"
    fi
  else
    engram_source_refuse "$model"
  fi
fi
# The checkpoint's own family names its deployment plan; Mistral Large 4 runs
# the GLM 5.3 engine (serve-glm, its keys and lanes) as the engine's ml4 variant. Two GPUs:
# auto resolves to the ml42 page-partitioned context placement (one rank on one GPU runs the
# head split); heads and layers are explicit requests, and a missing context program falls
# back to whole-layer owners. The bundled mtp_dspark
# defaults on at its checkpoint-native depth; SPECULATOR=off disables it.
checkpoint_family="$family"
if [[ "$family" == mistral_large4 ]]; then
  family=glm5
  [[ -n "${cfg[SPECULATOR]+set}" ]] || cfg[SPECULATOR]=dspark
  case "$(get SPECULATOR dspark)" in
    off|dspark) ;;
    *) release_die "Mistral Large 4 drafts only with its bundled mtp_dspark (SPECULATOR=dspark or off)" ;;
  esac
  case "$(get ATTENTION_PLACEMENT auto)" in
    auto|layers|heads|context) ;;
    *) release_die "Mistral Large 4 attention placement is auto, layers, heads or context" ;;
  esac
fi
# A KV cache key for a kind of cache this family does not store is refused by name
# before any value is read; each family below reads its own keys' values.
release_reject_kv_kinds "$family" "$checkpoint_family"
# Muse's drafter cache is validated whether or not this launch drafts (SPECULATOR=off still
# refuses a bad DRAFT_KV_CACHE); it is forwarded only when the DFlash2 drafter is served.
[[ "$family" != muse_spark && "$family" != muse_glimmer ]] || release_kv_cache muse_draft_kv DRAFT_KV_CACHE
[[ "$family" != qwen4_moe ]] || release_kv_cache qwen4_draft_kv DRAFT_KV_CACHE
# The rings of Ling-3.3's drafter: checked with or without one, sent to the plan and the server only with one.
[[ "$family" != ling33 ]] || release_kv_cache ling_draft_kv DRAFT_KV_CACHE
# The rings of LFM3's drafter: checked with or without one; a value that is set goes to the plan and the server
# with one. Unset, neither is told anything and both keep FP8.
[[ "$family" != lfm3 ]] || release_kv_cache lfm3_draft_kv DRAFT_KV_CACHE
# Refuse retired GLM/ML4 keys before handling their values or staging anything.
if [[ "$family" == glm5 ]]; then
  for key in CHAT_TEMPLATE_FROM EXPERT_INPUT RTX_EXPERT_PEER PREFILL_BATCH_TOKENS; do
    [[ -z "$(get "$key")" ]] || release_die "unused configuration key: $key"
  done
fi
if [[ -n "$(get RTX_EXPERT_LAYERS)" ]]; then
  cfg[RTX_EXPERT_LAYERS]="$(release_onboard "$(get RTX_EXPERT_LAYERS)" "$model" "$revision")" || exit 2
fi
attention_placement="$(get ATTENTION_PLACEMENT auto)"
# Per-family acceptance lives in scripts/lib/attention-placement.sh, which the
# options page test drives for every family x value.
release_check_attention_placement "$attention_placement" "$family"
case "$family" in
  deepseek_v4) serve=serve-dsv4 ;;
  glm5) serve=serve-glm ;;
  glm5_flash) serve=serve-glmf ;;
  glm54) serve=serve-glm54 ;;
  mimo_v2) serve=serve-mimo ;;
  qwen4) serve=serve-qwen4 ;;
  qwen4_moe) serve=serve-qwen4 ;;
  qwen3_5) serve=serve-qwen35 ;;
  kimi_k3) serve=serve-kimi ;;
  minimax_m3) serve=serve-minimax ;;
  inkling2) serve=serve-inkling2 ;;
  inkling2_mini) serve=serve-inkling2-mini ;;
  hy4_flash) serve=serve-hy4f ;;
  hy4) serve=serve-hy4 ;;
  ernie55_flash) serve=serve-ernie55f ;;
  lfm3) serve=serve-lfm3 ;;
  ergo) serve=serve-ergo ;;
  ling33) serve=serve-ling33 ;;
  nemochonk) serve=serve-nemochonk ;;
  step5) serve=serve-step5 ;;
  muse_spark) serve=serve-muse ;;
  muse_glimmer) serve=serve-muse-glimmer ;;
  *) echo "run-family.sh serves DeepSeek V4, GLM 5.x, GLM 5.3 Flash, GLM-5.4, MiMo V2, Qwen 3.8, Kimi K3, Step-5, Muse Spark, Muse-Glimmer, Inkling, Inkling 2 Mini, Hy4-flash, Hy4, ERNIE, LFM3, Ergo, Ling and NemoChonk checkpoints, not $family (./run.sh serves DeepSeek V4.1)" >&2; exit 2 ;;
esac
# These commands own automatic context, pool and Spark budgets independently of media.
standalone_family=0
[[ "$family" != minimax_m3 && "$family" != kimi_k3 && "$family" != inkling2 && "$family" != inkling2_mini && "$family" != hy4_flash && "$family" != hy4 && "$family" != step5 && "$family" != muse_spark && "$family" != ernie55_flash && "$family" != lfm3 && "$family" != muse_glimmer && "$family" != ergo && "$family" != ling33 && "$family" != nemochonk && "$family" != glm54 ]] || standalone_family=1
if [[ "$family" == kimi_k3 || "$family" == muse_glimmer || "$family" == minimax_m3 || "$family" == inkling2 || "$family" == inkling2_mini || "$family" == step5 || "$family" == glm54 || "$family" == ling33 ]]; then
  case "$audio" in auto|off) audio=off ;; *) release_die "$family has no bundled audio execution owner" ;; esac
fi
if [[ "$family" == hy4_flash ]]; then
  # The bundled ViT is the only Hy4 media tower; there is no audio owner.
  case "$audio" in auto|off) audio=off ;; *) release_die "Hy4-flash has no bundled audio execution owner" ;; esac
fi
if [[ "$family" == hy4 ]]; then
  case "$audio" in auto|off) audio=off ;; *) release_die "Hy4 has no bundled audio execution owner" ;; esac
fi
if [[ "$family" == ernie55_flash ]]; then
  # Match the daemon's authentication boundary before planning or starting workers.
  ernie_api_key="$(get API_KEY_FILE "${API_KEY_FILE:-}")"
  if [[ -n "$ernie_api_key" ]]; then
    [[ -f "$ernie_api_key" && -r "$ernie_api_key" ]] || release_die "API_KEY_FILE must name a readable file"
  elif ! python3 -c '
import ipaddress, sys
host, sep, port = sys.argv[1].rpartition(":")
try:
    loopback = bool(sep) and ipaddress.ip_address(host.removeprefix("[").removesuffix("]")).is_loopback
except ValueError:
    loopback = False
sys.exit(not loopback)
' "$(get ADDR 0.0.0.0:8000)"; then
    release_die "ERNIE non-loopback ADDR requires API_KEY_FILE; set a readable key file or ADDR=127.0.0.1:8000"
  fi
  case "$vision:$audio" in
    auto:auto|auto:off|off:auto|off:off) vision=off; audio=off ;;
    *) release_die "ERNIE has no media execution owner" ;;
  esac
  [[ -n "$(get GRAPH_PREWARM)" ]] || cfg[GRAPH_PREWARM]=off
  [[ "$(get PREFIX_PARTIAL off)" == off ]] || release_die "ERNIE requires exact prefix frontiers (PREFIX_PARTIAL=off)"
  # 1 RTX + Sparks runs the shared prefill depth; the planner admits the waves (one unit without Sparks).
  [[ "$(get PREFILL_WAVES 1)" =~ ^[1-4]$ ]] || release_die "ERNIE PREFILL_WAVES must be 1 to 4"
  [[ -z "$(get SPARK_PREFILL_REPLY_FORMAT)$(get SPARK_DECODE_REPLY_FORMAT)" ]] ||
    release_die "ERNIE Spark replies require native FP32 (do not set a reply format override)"
  [[ -z "$(get SPECULATOR_MODEL_ID)$(get SPECULATOR_MODEL_REVISION)" ]] || release_die "ERNIE uses only its bundled dSpark"
fi
if [[ "$family" == ergo ]]; then
  case "$vision:$audio" in
    auto:auto|auto:off|off:auto|off:off) vision=off; audio=off ;;
    *) release_die "Ergo has no media execution owner" ;;
  esac
fi
if [[ "$family" == qwen3_5 ]]; then
  case "$vision:$audio" in
    auto:auto|auto:off|off:auto|off:off) vision=off; audio=off ;;
    *) release_die "dense Qwen bundled media execution is not qualified" ;;
  esac
fi
if [[ "$family" == lfm3 ]]; then
  case "$vision:$audio" in
    auto:auto|auto:off|off:auto|off:off) vision=off; audio=off ;;
    *) release_die "LFM3 has no bundled media execution owner" ;;
  esac
  [[ "$(get PREFIX_PARTIAL off)" == off ]] || release_die "LFM3 requires exact prefix frontiers (PREFIX_PARTIAL=off)"
  # Its native full and sliding attention programs have a BF16 tier only.
  [[ -z "$attention_precision" || "$attention_precision" == bf16 ]] ||
    release_die "LFM3 has no FP8 attention tier (ATTENTION_PRECISION=bf16)"
fi
if [[ "$family" == ling33 ]]; then
  [[ -z "$attention_precision" || "$attention_precision" == bf16 ]] ||
    release_die "Ling-3.3 attention requires ATTENTION_PRECISION=bf16"
  attention_precision_args=()
fi
if [[ "$family" == nemochonk ]]; then
  case "$audio" in
    auto|off) audio=off ;;
    *) release_die "NemoChonk has no bundled audio tower" ;;
  esac
  [[ -z "$attention_precision" || "$attention_precision" == bf16 ]] ||
    release_die "NemoChonk DSA attention has a BF16 tier only (ATTENTION_PRECISION=bf16)"
  attention_precision_args=()
fi
# Routed coordinators with exact restores, up to three prefill waves and
# 0–8 Spark ranks. Keep their KV and drafter choices independent.
case "$family" in
  ergo) exact_routed_name=Ergo ;;
  ling33) exact_routed_name=Ling-3.3 ;;
  nemochonk) exact_routed_name=NemoChonk ;;
  *) exact_routed_name="" ;;
esac
if [[ -n "$exact_routed_name" ]]; then
  [[ "$(get PREFIX_PARTIAL off)" == off ]] || release_die "$exact_routed_name requires exact prefix frontiers (PREFIX_PARTIAL=off)"
  [[ "$(get PREFILL_WAVES 1)" =~ ^[1-3]$ ]] || release_die "$exact_routed_name PREFILL_WAVES must be 1 to 3"
fi
if [[ "$family" == qwen4_moe ]]; then
  case "$audio" in
    auto|off) audio=off ;;
    *) release_die "Qwen4 MoE has no bundled audio tower" ;;
  esac
fi
# VISION and AUDIO default to auto for every family, as the release configs
# set them. Qualified MiMo, GLM Flash and Qwen towers are placed Spark-first by
# the encoder plan below; DeepSeek V4 and GLM 5.3 have no tower, so auto starts
# none and serves text only.
# Declared bundled audio is validated strictly by the encoder plan, not disabled here.
release_validate_verbs_device_map
audio="$(release_resolve_audio_mode "$audio" "$root/snapshots/$revision")"
# Auto/spark placement is resolved by the encoder plan below.
# An explicit count or host list bounds the available inventory.
available_sparks=0
for rank in {0..7}; do
  [[ -n "$(get "SPARK_${rank}_HOST")" ]] || break
  available_sparks=$((available_sparks + 1))
done
count_explicit=0
[[ -z "${cfg_file[SPARK_COUNT]:-}${cfg_file[SPARK_HOSTS]:-}" ]] || count_explicit=1
ranks="$(get SPARK_COUNT "$available_sparks")"
if [[ -n "$(get SPARK_HOSTS)" ]]; then
  IFS=, read -r -a count_hosts <<<"$(get SPARK_HOSTS)"
  ranks="$(get SPARK_COUNT "${#count_hosts[@]}")"
  host_rows="$(
    # The shared resolver reads shell variables; generic launch config lives in cfg.
    for rank in {0..7}; do
      for field in HOST LANE_A LANE_B; do
        key="SPARK_${rank}_${field}"
        printf -v "$key" '%s' "$(get "$key")"
      done
    done
    release_spark_host_rows "$(get SPARK_HOSTS)" "$ranks"
  )" || exit 2
  while read -r rank host lane_a lane_b; do
    cfg[SPARK_${rank}_HOST]="$host"
    cfg[SPARK_${rank}_LANE_A]="$lane_a"
    cfg[SPARK_${rank}_LANE_B]="$lane_b"
  done <<<"$host_rows"
  if ((RELEASE_MANAGED_LEASE)); then
    for ((rank = ranks; rank < 8; rank++)); do
      unset "cfg[SPARK_${rank}_HOST]" "cfg[SPARK_${rank}_LANE_A]" "cfg[SPARK_${rank}_LANE_B]"
    done
  fi
  available_sparks=0
  for rank in {0..7}; do
    [[ -n "$(get "SPARK_${rank}_HOST")" ]] || break
    available_sparks=$((available_sparks + 1))
  done
fi
configured_ranks="$available_sparks"
backend="$(get EXPERT_BACKEND auto)"
case "$backend" in
  auto|spark) ;;
  local)
    ((count_explicit == 0 || ranks == 0)) || release_die "EXPERT_BACKEND=local conflicts with exact SPARK_COUNT/SPARK_HOSTS=$ranks"
    ranks=0 ;;
  *) echo "EXPERT_BACKEND must be auto, local or spark" >&2; exit 2 ;;
esac
if [[ "$family" == qwen3_5 ]]; then
  [[ "$backend" != spark && ( "$count_explicit" == 0 || "$ranks" == 0 ) ]] ||
    release_die "dense Qwen has no Spark layout or dense-FFN offboarding"
  ranks=0
  backend=local
fi
if [[ "$family" == ernie55_flash ]]; then
  [[ "$ranks" =~ ^[0-8]$ ]] || release_die "ERNIE supports 0–8 Spark ranks"
  count_explicit=1
fi
if [[ "$family" == muse_glimmer ]]; then
  # Only an explicit count or host list selects an encoder-only Spark.
  [[ "$backend" != spark ]] || release_die "Muse-Glimmer has no Spark experts"
  ((count_explicit)) || ranks=0
  count_explicit=1
  if [[ "$ranks" == 1 ]]; then
    [[ "$vision" != off ]] || release_die "Muse-Glimmer VISION=off requires SPARK_COUNT=0 (no Spark experts)"
    [[ "$vision" == auto || "$vision" == spark || "$vision" == spark:0 ]] ||
      release_die "Muse-Glimmer Spark rank 0 only serves VISION=auto, spark or spark:0"
  elif [[ "$ranks" == 0 ]]; then
    backend=local
    case "$vision" in
      off|auto|rtx|rtx:0|rtx:1) ;;
      *) release_die "Muse-Glimmer vision requires VISION=auto, rtx, rtx:0, rtx:1 (TP2) or off without a Spark" ;;
    esac
  else
    release_die "Muse-Glimmer supports at most one encoder-only Spark"
  fi
  [[ "$vision" == off || "$vision_replicas" == 1 ]] || release_die "Muse-Glimmer uses one vision tower"
  [[ "$(get PREFIX_PARTIAL off)" == off ]] || release_die "Muse-Glimmer requires exact prefix frontiers"
  [[ -z "$attention_precision" || "$attention_precision" == bf16 ]] ||
    release_die "Muse-Glimmer requires ATTENTION_PRECISION=bf16"
fi
if [[ "$family" == lfm3 ]]; then
  [[ "$backend" != spark && ( "$count_explicit" == 0 || "$ranks" == 0 ) ]] ||
    release_die "LFM3 is RTX-only and has no Spark layout"
  ranks=0
  backend=local
fi
if [[ -n "$exact_routed_name" ]]; then
  [[ "$ranks" =~ ^[0-8]$ ]] || release_die "$exact_routed_name supports 0–8 Spark ranks"
  # Ling-3.3 FITQ and NemoChonk FITQ 2.0 must let the planner resolve automatic Spark
  # counts for an implicit inventory (matching wip.sh's auto table and plan_spark_count).
  if [[ "$family" == nemochonk ]]; then
    nemochonk_fitq="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" \
      jq -r '.quantization_config.quant_method == "fitq"' "$snapshot/$selected_config")" ||
      release_die "checkpoint unavailable: reading $hf_home/$snapshot_rel/$selected_config failed or did not answer in time"
    [[ "$nemochonk_fitq" == true ]] || count_explicit=1
  elif [[ "$family" != ling33 ]]; then
    count_explicit=1
  fi
fi
if [[ "$family" == qwen4_moe ]]; then
  [[ "$ranks" =~ ^[0-8]$ ]] || release_die "Qwen4 MoE supports 0–8 Spark ranks"
fi
coordinator_image="$(get COORDINATOR_DOCKER_INFERENCE)"
# --wip SLOT serves a ./wip.sh slot: the development images run its artifacts, staged from
# the WIP containers into an immutable release-shaped /opt/cuteafd layout per host (as ./run.sh --wip
# does for DeepSeek V4.1). --dry-run stages into a private ephemeral temp dir instead of wip-run/.
wip_layout="" wip_mount_args=()
if [[ -n "$wip_slot" ]]; then
  [[ "$wip_slot" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || { echo "invalid WIP slot name: $wip_slot" >&2; exit 2; }
  WIP_INSTANCE="${WIP_INSTANCE:-$(get WIP_INSTANCE)}"
  # The WIP root the slot was staged under: the environment wins, else the
  # config (as V4.1's release_load_config reads it), else the default layout.
  WIP_ROOT="${WIP_ROOT:-$(get WIP_ROOT)}"
  release_wip_slot_instance "$wip_slot"
  release_wip_serving_layout "$instance"
  wip_coordinator_container="$(release_wip_container coordinator)"
  wip_spark_container="$(release_wip_container spark-expert)"
  # WIP_ROOT as each Spark resolves it: the same <rel> under that host's own cache
  # root, unexpanded for its shell (__default__ when unset), and the root a Spark
  # falls back to when no container (running or stopped) names its /wip mount.
  wip_remote_wip_root="$(release_remote_wip_root)" || exit 2
  wip_remote_root_default="$(release_remote_cache_root)/builds/$(release_remote_wip_rel)" || exit 2
  coordinator_image="$(get COORDINATOR_DOCKER_DEV cuteafd-coordinator-dev)"
  release_ensure_dev_image "$coordinator_image"
  if ((dry_run)); then
    release_stage_wip_ephemeral "$wip_coordinator_container" "$wip_slot" coordinator
    wip_layout="$RELEASE_WIP_LAYOUT"
    wip_ephemeral_dirs+=("$wip_layout")
  else
    wip_layout_base="$(cuteafd_cache_root)/wip-run/$WIP_LAYOUT_SLOT"
    release_stage_wip_layout "$wip_coordinator_container" "$wip_slot" coordinator "$wip_layout_base"
    wip_layout="$RELEASE_WIP_LAYOUT"
  fi
  wip_mount_args=(-v "$wip_layout/bin:/opt/cuteafd/bin:ro" -v "$wip_layout/lib:/opt/cuteafd/lib:ro"
    -v "$wip_layout/share:/opt/cuteafd/share:ro"
    -v "$wip_layout/source:/source:ro" -e PYTHONPATH=/source/third_party/sparkinfer
    -e "PATH=/opt/cuteafd/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    -e CUTEAFD_NATIVE_LIB=/opt/cuteafd/lib/libcuteafd_native.so
    --entrypoint /opt/cuteafd/share/release-entrypoint.sh)
  # Settings, placement and serving must all opt in on the same WIP binary.
  if [[ "$family" == inkling2_mini && "${CUTEAFD_PRIVATE_MINI_G9:-}" == 1 ]]; then
    wip_mount_args+=(-e CUTEAFD_PRIVATE_MINI_G9=1)
  fi
fi
# Settings-only probes use the coordinator's checkpoint and binary, without
# network or GPU access. KV checks also bind a temporary config read-only.
release_plan_settings_only() {
  local -a mounts=()
  if [[ "${1:-}" == --mount-config ]]; then
    local target="$3"
    mounts=(-v "$2:$target:ro")
    shift 3
    set -- "$@" --config "$target"
  fi
  docker run --rm --network none -e "HF_HOME=$container_hf_home" \
    "${generic_worker_mounts[@]}" "${wip_mount_args[@]}" "${mounts[@]}" \
    "$coordinator_image" cuteafd plan "$snapshot" --checkpoint-model-id "$model" --resolve-settings-only "$@"
}

# Any non-default P3-D record is validated by the actual Rust resolver before
# restart. The registry supplies defaults; this does not duplicate the serving gate.
p3_candidate=0
p3_check_phase=
case "$family" in
  qwen4|qwen4_moe|qwen3_5|inkling2|inkling2_mini|minimax_m3) p3_check_phase=p3d; p3_check_label=P3-D ;;
esac
if [[ -n "$p3_check_phase" ]]; then
  p3_check_settings=()
  p3_check_rtx_needed=0
  while read -r key default _; do
    [[ -z "$(get "$key")" ]] && continue
    release_kv_cache p3_check_value "$key"
    p3_check_settings+=("$key=$p3_check_value")
    [[ "$p3_check_value" == "$default" ]] || p3_candidate=1
    if [[ ( "$family" == qwen3_5 && "$key" == GQA_KV_CACHE && "$p3_check_value" == i4mr ) \
        || ( "$family" == qwen4_moe && "$key" == GQA_KV_CACHE && "$p3_check_value" == *i4m* ) ]]; then
      p3_check_rtx_needed=1
    fi
    if [[ "$family" == qwen3_5 && "$key" == DRAFT_KV_CACHE && "$(get SPECULATOR)" == mtp && "$p3_check_value" != bf16 ]]; then
      p3_candidate=1
    fi
  done < <(family_kv_caches "$family" "$checkpoint_family")
  # Mini's explicit BMS opt-in needs the real launch tuple before any
  # restart. Plain P3-D record checks remain unchanged.
  if [[ "$family" == inkling2_mini ]]; then
    release_kv_cache mini_p3_kv GQA_KV_CACHE
    if [[ "$mini_p3_kv" == i4m || "$mini_p3_kv" == i8:i4m ]]; then
      for key in DECODE_ROWS DECODE_GRAPHS PREFILL_ROWS PREFILL_WAVES VISION HOST_CACHE_BYTES; do
        [[ -z "$(get "$key")" ]] || p3_check_settings+=("$key=$(get "$key")")
      done
    fi
  fi
  if [[ "$family" == minimax_m3 ]]; then
    release_kv_cache minimax_p3_kv GQA_KV_CACHE
    if [[ "$minimax_p3_kv" == i4m || "$minimax_p3_kv" == i8:i4m || "$minimax_p3_kv" == i4mr ]]; then
      [[ -z "$(get DECODE_ROWS)" ]] || p3_check_settings+=("DECODE_ROWS=$(get DECODE_ROWS)")
    fi
  fi
  if ((p3_check_rtx_needed)); then
    p3_qwen_rtx="$(get RTX_GPUS auto)"
    p3_qwen_split="$(get COORDINATOR_SPLIT auto)"
    p3_qwen_gpus="$(get COORDINATOR_GPUS)"
    if [[ "$p3_qwen_split" != off && ( "$p3_qwen_rtx" == 2 || "$p3_qwen_split" == heads || "$p3_qwen_gpus" == *,* ) ]]; then
      p3_check_settings+=("RTX_GPUS=2")
    elif [[ "$p3_qwen_rtx" =~ ^[0-9]+$ ]]; then
      p3_check_settings+=("RTX_GPUS=$p3_qwen_rtx")
    fi
    if [[ -n "$(get DECODE_ROWS)" ]]; then
      p3_check_settings+=("DECODE_ROWS=$(get DECODE_ROWS)")
    fi
    if [[ "$family" == qwen4_moe ]]; then
      p3_check_settings+=("SPARK_COUNT=$ranks")
      for key in DECODE_GRAPH_BUCKETS VISION SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION; do
        [[ -z "$(get "$key")" ]] || p3_check_settings+=("$key=$(get "$key")")
      done
    fi
  fi
fi
if ((p3_candidate)); then
  kv_check_dir="$(cuteafd_cache_root)/run-config"
  mkdir -p "$kv_check_dir"
  kv_check_config="$(mktemp "$kv_check_dir/${p3_check_phase}-kv-check-XXXXXX.config")"
  printf '%s\n' "${p3_check_settings[@]}" >"$kv_check_config"
  p3_check_speculator=off
  if [[ "$family" == inkling2_mini && ( "$mini_p3_kv" == i4m || "$mini_p3_kv" == i8:i4m ) ]]; then
    p3_check_speculator="$(get SPECULATOR auto)"
  fi
  if [[ "$family" == qwen3_5 && "$(get SPECULATOR)" == mtp ]]; then p3_check_speculator=mtp; fi
  if ((p3_check_rtx_needed)) && [[ "$family" == qwen4_moe ]]; then
    p3_qwen4_spec="$(get SPECULATOR)"
    if [[ -z "$p3_qwen4_spec" || "$p3_qwen4_spec" == auto || "$p3_qwen4_spec" == mtp || "$p3_qwen4_spec" == dflash2 ]]; then
      p3_check_speculator="${p3_qwen4_spec:-auto}"
    fi
  fi
  kv_check_rc=0
  release_plan_settings_only --mount-config "$kv_check_config" "/run/cuteafd-${p3_check_phase}-kv-check.config" \
    --speculator "$p3_check_speculator" >/dev/null || kv_check_rc=$?
  rm -f "$kv_check_config"
  ((kv_check_rc == 0)) || release_die "$p3_check_label KV cache selection refused by the plan above; nothing was stopped"
fi
if [[ "$family" == step5 ]]; then
  release_kv_cache step5_kv_cache GQA_KV_CACHE
  release_kv_cache step5_swa_kv SWA_KV_CACHE
fi
# Families with their own serve command: refuse a WIP slot whose binary
# predates it before planning or touching any service.
if ((standalone_family)) && [[ -n "$wip_slot" ]]; then
  docker run --rm --network none --mount "type=bind,src=$wip_layout/bin/cuteafd,dst=/opt/cuteafd-serve-probe,readonly" \
    --entrypoint /opt/cuteafd-serve-probe "$coordinator_image" "$serve" --help >/dev/null ||
    release_die "WIP slot $wip_slot has no '$serve' command; build the slot from a commit that serves $family"
fi

# GQA_KV_CACHE: fp8 (default), bf16, K1 integer records, opt-in unrotated BMS pages
# (i4m, i8:i4m), or opt-in rotated BMS i4mr on Qwen4 MoE (1..=2 RTX, 0..=8 Sparks;
# qwen4 FlashNext i4mr and i8:i4mr stay refused).
if [[ "$family" == qwen4 || "$family" == qwen4_moe ]]; then
  release_kv_cache kv_cache GQA_KV_CACHE
fi
# Docker options only the Spark expert workers take (their environment and mounts).
spark_worker_env=""
# Options only the Spark expert workers take.
spark_worker_args=""
# Snapshot of a model id (and optional revision) inside the containers.
snapshot_of() {
  local id="$1" rev="$2" dir="$hub/models--${1//\//--}"
  if [[ -z "$rev" ]]; then
    [[ -r "$dir/refs/main" ]] || { echo "missing snapshot $id (no refs/main under $dir)" >&2; return 1; }
    rev="$(<"$dir/refs/main")"
  fi
  [[ -d "$dir/snapshots/$rev" ]] || { echo "missing snapshot $id@$rev" >&2; return 1; }
  readlink -f "$dir/snapshots/$rev"
}
spark_worker_args+=" ${serve_core_view_args[*]}"
# SPECULATOR picks the drafter. Unset, each family takes the speculator its
# release card ran (examples/configs/*.config; scripts/tests/test_example_configs.py
# keeps the two in step): GLM 5.3 DFlash2; GLM 5.3 Flash its measured best;
# MiMo V2.6 Flash/Pro MOPD the bundled DFlash; DeepSeek V4 dSpark when the
# checkpoint carries it; Qwen checkpoint-native MTP3; otherwise off.
#   dflash2  GLM 5.x / GLM 5.3 Flash: the DFlash2 checkpoint SPECULATOR_MODEL_ID
#            (e.g. incoai/GLM-5.3-DFlash2, incoai/GLM-5.3-Flash-DFlash2);
#            MiMo V2.6 Flash/Pro: the snapshot's own dflash/ drafter unless
#            SPECULATOR_MODEL_ID names one (Pro needs SPARK_COUNT=6)
#   mtp      MiMo V2 Flash, Qwen 3.8, Step-5, Ling (opt-in): the checkpoint's native MTP layers,
#            SPECULATOR_DEPTH drafts (Qwen, Step-5 and Ling default 3; otherwise 1)
#   dspark   DeepSeek V4 (its own drafter); GLM 5.3 Flash: the dSpark
#            checkpoint SPECULATOR_MODEL_ID (RedHatAI/GLM-5.3-Flash-speculator.dspark-preview)
# Official Flash MOPD's bundled drafter defaults to single-copy FP8 (measured
# separately from its checkpoint BF16 target head/O); other MiMo defaults follow
# runtime weight policy. SPECULATOR_FP8=auto keeps drafter checkpoint format. GLM auto/unset
# drafts in single-copy FP8. on converts, off selects BF16.
# GLM 5.3 Flash always drafts with an external speculator: the one measured
# fastest (emitted tok/s: C1/C4 code and an agentic reasoning session, 1 RTX +
# 2 Sparks and 2 RTX + 4 Sparks) for each checkpoint. DFlash2 led on every one
# measured (2026-10-04: wrldsuksgo2mars EXL3 K3.25, nvidia NVFP4, brandonmusic
# tr3 4bpw; agentic 1.3-1.5x dSpark); SPECULATOR=dspark selects the RedHat dSpark.
# DeepSeek V4 checkpoints carry their dSpark drafter beside the target (mtp.0.*,
# dspark_block_size in config.json); one without it serves without speculation.
dsv4_dspark=0
if [[ $family == deepseek_v4 ]]; then
  dsv4_dspark="$(python3 -c 'import json,sys; print(int(int(json.load(open(sys.argv[1])).get("dspark_block_size") or 0) > 0))' "$root/snapshots/$revision/$selected_config")"
fi
speculator="$(get SPECULATOR)"
if [[ "$family" == kimi_k3 ]]; then kimi_requested_speculator="$speculator"; speculator=off; fi
# MiniMax uses its bundled native drafter on whole, Layers and Heads placements.
if [[ ( "$family" == minimax_m3 || "$family" == inkling2 ) && ( -z "$speculator" || "$speculator" == auto ) ]]; then speculator=dspark; fi
if [[ "$family" == ernie55_flash && ( -z "$speculator" || "$speculator" == auto ) ]]; then
  speculator=off
  if python3 -c 'import json,sys; sys.exit(not bool(json.load(open(sys.argv[1])).get("dspark_target_layer_ids")))' "$snapshot/$selected_config"; then
    speculator=dspark
  fi
fi
# Ergo drafts with the external Amazon-FMR/Ergo-dspark block drafter by default (#530);
# SPECULATOR=off serves without it.
if [[ "$family" == ergo && ( -z "$speculator" || "$speculator" == auto ) ]]; then speculator=dspark; fi
# Ling-3.3 drafts with its own pinned dSpark checkpoint on every layout (#1396). The plan resolves auto the same way
# (resolve_speculator in rust/crates/cuteafd-daemon/src/commands/plan.rs).
if [[ "$family" == ling33 && ( -z "$speculator" || "$speculator" == auto ) ]]; then
  speculator=dspark
  echo "note: Ling-3.3 drafts with dSpark (inclusionAI/Ling-3.3-flash-dspark); SPECULATOR=off disables it" >&2
fi
if [[ "$family" == inkling2_mini && ( -z "$speculator" || "$speculator" == auto ) ]]; then speculator=dflash2; fi
if [[ "$family" == muse_glimmer && ( -z "$speculator" || "$speculator" == auto ) ]]; then
  speculator=dflash2
  echo "note: Muse-Glimmer drafts with DFlash-2 (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant); SPECULATOR=off disables it" >&2
fi
if [[ "$family" == glm54 && ( -z "$speculator" || "$speculator" == auto ) ]]; then
  speculator=dflash2
  echo "note: GLM-5.4 drafts with DFlash2 (Inferact/GLM-5.4-DFlash2); SPECULATOR=off disables it" >&2
fi
# LFM3 resolves auto after the coordinator GPUs are known: its DFlash2 drafter needs one RTX (#1581).
if [[ "$family" == lfm3 && ( -z "$speculator" || "$speculator" == auto ) ]]; then speculator=auto; fi
if [[ "$family" == nemochonk && ( -z "$speculator" || "$speculator" == auto ) ]]; then speculator=auto; fi
# Qwen resolves auto in the planner: dense Qwen4 after expert admission, Qwen4 MoE to
# native MTP on qualified non-BMS FP8 layouts unless the launcher selects DFlash2 below.
if [[ ( "$family" == qwen4 || "$family" == qwen4_moe ) && ( -z "$speculator" || "$speculator" == auto ) ]]; then speculator=auto; fi
if [[ "$family" == hy4_flash && ( -z "$speculator" || "$speculator" == auto ) ]]; then
  speculator=off
  if python3 -c 'import json,sys; n=json.load(open(sys.argv[1])).get("dfly_num_hidden_layers"); sys.exit(type(n) is not int or n != 5)' "$snapshot/$selected_config"; then
    speculator=dfly2
  fi
fi
if [[ "$family" == hy4 && ( -z "$speculator" || "$speculator" == auto ) ]]; then
  speculator=off
  if python3 -c 'import json,sys; n=json.load(open(sys.argv[1])).get("dfly_num_hidden_layers"); sys.exit(type(n) is not int or n != 5)' "$snapshot/$selected_config"; then
    speculator=dfly2
  fi
fi
default_drafter=""
[[ "$family:$speculator" != ling33:dspark ]] || default_drafter=inclusionAI/Ling-3.3-flash-dspark
[[ "$family" != muse_spark ]] || default_drafter=nvidia/Muse-Spark-Open-816B-A42B-DFlash2
[[ "$family" != muse_glimmer ]] || default_drafter=meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant
[[ "$family" != inkling2_mini ]] || default_drafter=incoai/Inkling-2-Mini-DFlash2
[[ "$family" != lfm3 ]] || default_drafter=LiquidAI/LFM3-1.7B-DFlash2
[[ "$family" != glm54 ]] || default_drafter=Inferact/GLM-5.4-DFlash2
[[ "$family" != qwen4_moe ]] || default_drafter=RadixArk/Qwen4-35B-A3B-Dflash2
[[ "$family:$speculator" != ergo:dspark ]] || default_drafter=Amazon-FMR/Ergo-dspark

if [[ -z "$speculator" ]]; then
  speculator=off
  if [[ $speculator == off && $family == glm5 && -z ${cfg[SPECULATOR]+set} ]]; then
    speculator=dflash2 default_drafter=incoai/GLM-5.3-DFlash2
    echo "note: GLM 5.3 drafts with DFlash2 ($default_drafter); SPECULATOR=off disables it" >&2
  fi
  if [[ $speculator == off && $family == glm5_flash ]]; then
    # Rust owns the conditional missing-default-drafter fallback. This header-only
    # query uses the same resolver as placement, before any drafter is fetched.
    glmf_defaults="$(release_plan_settings_only)"
    speculator="$(jq -er '.speculator' <<<"$glmf_defaults")"
    default_drafter="$(jq -er '.default_drafter' <<<"$glmf_defaults")"
    if [[ "$speculator" == off ]]; then
      echo "warning: default drafter is unavailable (hf download $default_drafter); serving without a drafter" >&2
    else
      echo "note: GLM Flash drafts with $speculator ($default_drafter)" >&2
    fi
  fi
  if [[ $speculator == off && $family == mimo_v2 ]]; then
    mimo_defaults="$(release_plan_settings_only)"
    speculator="$(jq -er '.speculator' <<<"$mimo_defaults")"
  fi
  if [[ $speculator == off && $dsv4_dspark == 1 ]]; then
    speculator=dspark
    echo "note: DeepSeek V4 drafts with its bundled dSpark; SPECULATOR=off disables it" >&2
  fi
  if [[ $speculator == off && $family == qwen3_5 ]] &&
      python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); sys.exit(c.get("text_config",c).get("hidden_size") != 5120)' "$root/snapshots/$revision/$selected_config"; then
    speculator=dspark default_drafter=RadixArk/Qwen3.8-27B-DSpark
  fi
  if [[ $speculator == off && $family == muse_spark ]]; then
    speculator=dflash2
    echo "note: Muse Spark drafts with DFlash2 ($default_drafter); SPECULATOR=off disables it" >&2
  fi
  if [[ $speculator == off && $family == step5 ]]; then
    speculator=mtp
    echo "note: Step-5 drafts with native MTP (default depth 3); SPECULATOR=off disables it" >&2
  fi

fi
case "$family:$speculator" in
  ernie55_flash:dspark|minimax_m3:dspark|inkling2:dspark|inkling2_mini:dspark|inkling2_mini:dflash2|hy4_flash:dfly2|hy4:dfly2) ;;
  qwen4:mtp|qwen4:auto|qwen4_moe:mtp|qwen4_moe:auto|qwen4_moe:dflash2) ;;
  glm5:dspark) [[ "$checkpoint_family" == mistral_large4 ]] ||
    { echo "SPECULATOR=dspark does not apply to $family" >&2; exit 2; } ;; # The MTP layer's experts stay local even with Spark backbone experts.
  *:off|ling33:dspark|ergo:dspark|qwen3_5:dspark|qwen3_5:mtp|nemochonk:auto|nemochonk:mtp|glm5:dflash2|glm54:dflash2|glm5_flash:dflash2|glm5_flash:dspark|mimo_v2:dflash2|mimo_v2:mtp|kimi_k3:dflash2|kimi_k3:dspark|step5:mtp|muse_spark:dflash2|muse_glimmer:dflash2|deepseek_v4:dspark|lfm3:auto|lfm3:dflash2) ;;
  *) echo "SPECULATOR=$speculator does not apply to $family" >&2; exit 2 ;;
esac
draft_args=()
embedding="$(get EMBEDDING gpu)"
# Coordinator GPUs (the shared resolution V4.1 uses too): COORDINATOR_GPUS names
# one or two, primary first; unset takes the lowest-index GPU, plus the next for a
# two-GPU layout. RTX_GPUS and COORDINATOR_SPLIT say how many a launch asks for;
# COORDINATOR_SPLIT=off serves from the first alone.
rtx_gpus="$(get RTX_GPUS auto)"
case "$rtx_gpus" in auto|1|2) ;; *) echo "RTX_GPUS must be auto, 1 or 2" >&2; exit 2 ;; esac
split="$(get COORDINATOR_SPLIT auto)"
case "$split" in auto|heads|off) ;; *) echo "COORDINATOR_SPLIT must be auto, heads or off" >&2; exit 2 ;; esac
explicit_coordinator_gpus="$(get COORDINATOR_GPUS)"
coordinator_gpu_count=auto
if [[ "$split" != off ]]; then
  if [[ "$rtx_gpus" == 2 || "$split" == heads ]]; then coordinator_gpu_count=2
  elif [[ "$rtx_gpus" == 1 ]]; then coordinator_gpu_count=1
  elif [[ ( "$family" == qwen3_5 || "$family" == lfm3 || "$family" == muse_glimmer ) && "$explicit_coordinator_gpus" != *,* ]]; then coordinator_gpu_count=1
  fi
fi
if [[ ( "$family" == inkling2 || "$family" == inkling2_mini ) && "$coordinator_gpu_count" == auto && "$explicit_coordinator_gpus" != *,* ]]; then
  # Preserve the one-card automatic layout. Explicit pairs use head splitting (inkling2 only).
  coordinator_gpu_count=1
fi
if [[ "$family" == ernie55_flash && "$coordinator_gpu_count" == auto && "$explicit_coordinator_gpus" != *,* ]]; then
  if ((ranks == 0)); then coordinator_gpu_count=2; else coordinator_gpu_count=1; fi
fi
operator_coordinator_gpus="$explicit_coordinator_gpus"
if ((RELEASE_MANAGED_LEASE)); then
  if ((${#RELEASE_LEASE_GPUS[@]} == 0)); then
    release_die "managed PeerSwarm lease grants no coordinator GPU (PEERSWARM_LOCKS_HELD=${PEERSWARM_LOCKS_HELD:-})"
  fi
  if [[ -z "$explicit_coordinator_gpus" ]]; then
    if [[ "$coordinator_gpu_count" == 2 ]] && ((${#RELEASE_LEASE_GPUS[@]} < 2)); then
      release_die "RTX_GPUS/COORDINATOR_SPLIT asks for 2 coordinator GPUs, but managed lease only grants GPU(s): $(IFS=,; echo "${RELEASE_LEASE_GPUS[*]}")"
    fi
    if [[ "$coordinator_gpu_count" == 1 || "$split" == off ]]; then
      explicit_coordinator_gpus="${RELEASE_LEASE_GPUS[0]}"
    else
      explicit_coordinator_gpus="$(IFS=,; echo "${RELEASE_LEASE_GPUS[*]}")"
    fi
  fi
fi
release_resolve_coordinator_gpus "$explicit_coordinator_gpus" "$coordinator_gpu_count"
# Resolve the serving split once, before any topology-dependent drafter
# choice. A second visible card is insufficient for opt-in splits (Ling),
# while Qwen uses both by default. COORDINATOR_SPLIT=off always keeps one.
gpu="${RELEASE_COORDINATOR_GPU_INDICES[0]}"
second=""
((${#RELEASE_COORDINATOR_GPU_INDICES[@]} < 2)) || second="${RELEASE_COORDINATOR_GPU_INDICES[1]}"
explicit_split=0
if [[ "$rtx_gpus" == 2 || "$operator_coordinator_gpus" == *,* || "$split" == heads ]]; then
  explicit_split=1
fi
split_hint=""
case "$family:$model_type" in
  deepseek_v4:*|glm5:*|glm5_flash:*|glm54:*|mimo_v2:mimo_v2|mimo_v2:mimo_v2_flash|kimi_k3:*|step5:*|muse_spark:*|minimax_m3:*|inkling2:*|hy4_flash:*|hy4:*|ernie55_flash:*|lfm3:*|muse_glimmer:*|ergo:*|ling33:*|nemochonk:*) ;;
  qwen4:*|qwen4_moe:*|qwen3_5:*) ;; # Shared admission checks the requested attention layout.
  mimo_v2:*) split_hint="add MiMo head-split attention/projection kernels for $model_type" ;;
  *) split_hint="add coordinator head-split kernels for $model_type" ;;
esac
if [[ "$split" != off && "$explicit_split" == 1 ]]; then
  [[ -z "$split_hint" ]] ||
    echo "note: $family ($model_type) has no head split yet ($split_hint); serving from GPU $gpu alone" >&2
  [[ -n "$second" ]] ||
    { echo "RTX_GPUS=2 requires two physical coordinator GPUs; only GPU $gpu was selected" >&2; exit 2; }
fi
coordinator_uuids=("$RELEASE_COORDINATOR_GPU_UUID")
head_split=0
if [[ -n "$second" && "$split" != off ]]; then
  if [[ -z "$split_hint" ]]; then
    coordinator_uuids=("${RELEASE_COORDINATOR_GPU_UUIDS[@]:0:2}")
    head_split=1
  elif [[ "$explicit_split" != 1 ]]; then
    echo "note: $family ($model_type) has no head split; auto selected GPU $gpu alone" >&2
  fi
fi
generic_gpu_indices=("${RELEASE_COORDINATOR_GPU_INDICES[@]:0:${#coordinator_uuids[@]}}")
generic_gpu_csv="$(IFS=,; echo "${generic_gpu_indices[*]}")"
plan_rtx=${#coordinator_uuids[@]}
if [[ "$family" == qwen4_moe && "$attention_placement" == heads && "$plan_rtx" != 2 ]]; then
  release_die "Qwen4 MoE ATTENTION_PLACEMENT=heads requires two RTX coordinator GPUs"
fi
# The plan resolves auto the same way (auto_without in rust/crates/cuteafd-loader-lfm3/src/families/lfm3/draft.rs).
if [[ "$family:$speculator" == lfm3:auto ]]; then
  speculator=off
  if ((plan_rtx != 1)); then
    echo "note: LFM3 serves without a drafter: the drafter runs on one RTX" >&2
  elif [[ "$(get GQA_KV_CACHE)" == *i4m* ]]; then
    echo "note: LFM3 serves without a drafter: the drafter does not run over BMS KV pages (GQA_KV_CACHE=i4m, i8:i4m)" >&2
  else
    speculator=dflash2
    echo "note: LFM3 drafts with DFlash2 ($(get SPECULATOR_MODEL_ID "$default_drafter")); SPECULATOR=off disables it" >&2
  fi
elif [[ "$family:$speculator" == lfm3:dflash2 ]] && ((plan_rtx != 1)); then
  release_die "SPECULATOR=dflash2 serves LFM3 from one RTX: on two, the tied embedding and output head are split by vocabulary rows between the cards, and the drafter reads both whole on its own card. Use one RTX, or SPECULATOR=off on two"
fi

# With the coordinator cards resolved: Qwen4 MoE's qualified 0-Spark layouts (one or two RTX coordinators,
# no Spark experts) default to their fastest drafter by delivered tokens, the external DFlash2 (#551, #788;
# on 2 RTX it drafts beside the head on the first card) for both non-BMS and BMS (`i4m`, `i8:i4m`, `i4mr`)
# KV caches; a missing drafter checkpoint fails launch with its download command rather than silently serving
# without speculation. With Spark experts, use the planner's checkpoint-qualified
# choice of DFlash2 (#732), native MTP (#557) or off. Explicit SPECULATOR=dflash2 is accepted on 1..=2 RTX
# and 0..=8 Sparks across both non-BMS and BMS KV (native MTP stays refused on BMS per RFC #402 C2).
if [[ "$family" == qwen4_moe && "$speculator" == auto && "$ranks" == 0 ]]; then
  speculator=dflash2
  if [[ "$kv_cache" == *i4m* ]]; then
    qwen4_bms_drafter="$(get SPECULATOR_MODEL_ID)"
    [[ -n "$qwen4_bms_drafter" ]] || qwen4_bms_drafter="$default_drafter"
    echo "note: Qwen4 MoE on $plan_rtx RTX with no Spark experts and BMS $kv_cache drafts with DFlash2 ($qwen4_bms_drafter); SPECULATOR=off overrides it" >&2
  else
    echo "note: Qwen4 MoE on $plan_rtx RTX with no Spark experts drafts with DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2); SPECULATOR=mtp or off overrides it" >&2
  fi
fi
# Check KEY=VALUE settings this build may not serve with the launch plan's own Rust resolver
# (the settings-only plan, the records in --config, --speculator off unless the caller sets
# RELEASE_KV_CHECK_SPECULATOR) now, before --restart stops any service; a refusal names the
# kernels and stops nothing.
release_kv_record_check() {
  local dir config rc=0 speculator_arg="${RELEASE_KV_CHECK_SPECULATOR:-off}"
  local -a extra_args=()
  [[ -z "${RELEASE_KV_CHECK_DRAFTER_SNAPSHOT:-}" ]] || extra_args+=(--drafter-snapshot "$RELEASE_KV_CHECK_DRAFTER_SNAPSHOT")
  dir="$(cuteafd_cache_root)/run-config"
  mkdir -p "$dir"
  config="$(mktemp "$dir/kv-check-XXXXXX.config")"
  printf '%s\n' "$@" >"$config"
  release_plan_settings_only --mount-config "$config" /run/cuteafd-kv-check.config \
    --speculator "$speculator_arg" "${extra_args[@]}" >/dev/null || rc=$?
  rm -f "$config"
  ((rc == 0)) || release_die "$*: refused by the plan above; nothing was stopped"
}
if [[ "$family" == kimi_k3 ]]; then
  release_kv_cache kv_cache MLA_KV_CACHE
  release_kv_cache kimi_draft_kv DRAFT_KV_CACHE
  kimi_defaults="$(release_plan_settings_only --rtx "$plan_rtx" --core-view "$core_view" --attention-placement "$attention_placement" \
    --mla-kv-cache "$kv_cache" --draft-kv-cache "$kimi_draft_kv" --speculator "${kimi_requested_speculator:-auto}")" \
    || release_die "Kimi launch settings refused by the plan above; nothing was stopped"
  speculator="$(jq -er '.speculator' <<<"$kimi_defaults")"
  if [[ "$speculator" == dspark ]]; then default_drafter="$(jq -er '.default_drafter' <<<"$kimi_defaults")"; fi
fi
profile_bytes="$(release_cuda_total_bytes "$RELEASE_COORDINATOR_GPU_UUID")" || release_die "cannot query coordinator CUDA capacity"
profile="$(release_coordinator_profile "$profile_bytes" "$coordinator_budget")" || release_die "cannot resolve coordinator capacity profile"
read -r profile_cap default_concurrency <<<"$profile"
[[ "$family" != qwen3_5 ]] || default_concurrency=4
[[ "$family" != muse_glimmer ]] || default_concurrency=16
effective_concurrency="$(get CONCURRENCY "$default_concurrency")"
[[ "$effective_concurrency" =~ ^[0-9]+$ ]] && ((effective_concurrency >= 1 && effective_concurrency <= 64)) || release_die "CONCURRENCY must be an integer in 1..=64"
effective_prefix_entries="$(get PREFIX_CACHE_ENTRIES auto)"
[[ "$effective_prefix_entries" != auto ]] || effective_prefix_entries=$((effective_concurrency <= 16 ? 20 : (5 * effective_concurrency + 3) / 4))
if [[ "$family" == mimo_v2 ]]; then
  if ((profile_cap <= 32 << 30)); then
    [[ -n "${cfg[EMBEDDING]:-}" ]] || embedding=host
    echo "MiMo 32 GB profile: logical GPU $(release_gib "$profile_cap") GiB, embedding=$embedding (EMBEDDING overrides), i8 KV, checkpoint-full context unless MAX_CONTEXT_TOKENS overrides" >&2
  fi
fi
case "$embedding" in host|gpu) ;; *) echo "EMBEDDING must be host or gpu" >&2; exit 2 ;; esac
[[ "$family" != qwen3_5 || "$embedding" == gpu ]] || release_die "dense Qwen requires device token embedding"
[[ "$family" != qwen4_moe || "$embedding" == gpu ]] || release_die "Qwen4 MoE requires device token embedding"
[[ "$family" == ergo ]] || ((standalone_family == 0)) || [[ "$embedding" == gpu ]] || release_die "$family serves GPU token embeddings only (EMBEDDING=gpu)"
decode_lanes="$(get DECODE_LANES)"
if [[ -n "$decode_lanes" ]]; then
  [[ "$decode_lanes" =~ ^[12]$ ]] || release_die "DECODE_LANES must be 1 or 2"
fi
decode_rows="$(get DECODE_ROWS)"
if [[ -n "$decode_rows" ]]; then
  [[ "$decode_rows" == auto || "$decode_rows" =~ ^[1-9][0-9]*$ ]] ||
    release_die "DECODE_ROWS must be auto or a positive integer"
fi
embedding_args=()
case "$family" in
  ling33|nemochonk) ;;
  ergo) [[ -z "${cfg_file[EMBEDDING]:-}" ]] || embedding_args=(--embedding-placement "$embedding") ;;
  *) embedding_args=(--embedding-placement "$embedding") ;;
esac
family_args=("${attention_precision_args[@]}" "${embedding_args[@]}" "${serve_core_view_args[@]}" "${fitq2_native_non128_args[@]}" "${expert_swap_boundary_args[@]}")
case "$(get EXPERT_USAGE on)" in
  on|off) ;;
  *) release_die "EXPERT_USAGE must be on or off" ;;
esac
if [[ $family == deepseek_v4 || $family == mimo_v2 || $family == glm5 || $family == kimi_k3 || $family == minimax_m3 || $family == hy4_flash || $family == hy4 || $family == glm54 || $family == ling33 ]]; then
  case "$(get EXPERT_USAGE on)" in
    on) family_args+=(--expert-usage) ;;
    off) family_args+=(--expert-usage=false) ;;
    *) release_die "EXPERT_USAGE must be on or off" ;;
  esac
fi
tp2_dflash_default=off
tp2_dflash_supported=0
if [[ ( "$family" == hy4_flash || "$family" == hy4 ) && "$speculator" == dfly2 ]]; then
  tp2_dflash_supported=1
elif [[ ( "$family" == glm5 || "$family" == mimo_v2 || "$family" == kimi_k3 || "$family" == glm5_flash || "$family" == muse_spark || "$family" == muse_glimmer ) && "$speculator" == dflash2 ]]; then
  tp2_dflash_supported=1
elif [[ ( "$family" == glm5 || "$family" == ernie55_flash ) && "$speculator" == dspark ]]; then
  tp2_dflash_supported=1
fi
if [[ "$tp2_dflash_supported" == 1 && ${#RELEASE_COORDINATOR_GPU_INDICES[@]} == 2 && "$split" != off ]]; then
  tp2_dflash_default=on
  [[ "$family" != kimi_k3 ]] || tp2_dflash_default=auto
  [[ "$family" != muse_glimmer ]] || tp2_dflash_default=off
fi
tp2_dflash="$(get TP2_DFLASH "$tp2_dflash_default")"
case "$tp2_dflash" in on|off) ;; auto) [[ "$family" == kimi_k3 && -z "$(get TP2_DFLASH)" ]] || release_die "TP2_DFLASH must be on or off" ;; *) release_die "TP2_DFLASH must be on or off" ;; esac
[[ "$tp2_dflash" != on || ( "$tp2_dflash_supported" == 1 && ${#RELEASE_COORDINATOR_GPU_INDICES[@]} == 2 ) ]] ||
  release_die "TP2_DFLASH requires GLM 5.3/MiMo/Kimi/GLM Flash/Muse with DFlash2, Mistral Large 4/ERNIE with dSpark, or Hy4/Hy4-flash with DFly2 and two selected RTX GPUs"
if [[ ( "$family" == glm5 || "$family" == mimo_v2 || "$family" == kimi_k3 || "$family" == glm5_flash || "$family" == muse_spark || "$family" == muse_glimmer || "$family" == hy4_flash || "$family" == hy4 || "$family" == ernie55_flash ) && "$tp2_dflash" != auto ]]; then
  # Forward false as well: an explicit off must survive future default changes.
  tp2_dflash_bool="$([[ "$tp2_dflash" == on ]] && echo true || echo false)"
  family_args+=(--tp2-dflash "$tp2_dflash_bool")
fi
# Loop abort (boot-time only): unset keeps the daemon's shipped defaults.
for pair in 'LOOP_ABORT_RUN:--loop-abort-run' 'LOOP_ABORT_COPIES:--loop-abort-copies' \
  'LOOP_FAST_SPAN:--loop-fast-span' 'LOOP_FAST_COPIES:--loop-fast-copies'; do
  key_name="${pair%%:*}"; flag="${pair#*:}"
  value="$(get "$key_name")"
  [[ -z "$value" ]] || family_args+=("$flag" "$value")
done
chat_template_mounts=()
# Vision-only override: no template inference and no changes to text-only prompts.
# Without it, VISION=auto serves a GLM Flash checkpoint whose own chat template cannot mark images
# as text: the encoder plan below turns vision off and says so. An explicit placement still fails.
chat_template_from="$(get CHAT_TEMPLATE_FROM)"
if [[ -n "$chat_template_from" && "$vision" != off ]]; then
  [[ "$family" == glm5_flash ]] || release_die "CHAT_TEMPLATE_FROM currently applies only to GLM Flash vision"
  if [[ -d "$chat_template_from" ]]; then
    chat_template_from="$(readlink -f "$chat_template_from")"
    release_validate_path_setting CHAT_TEMPLATE_FROM "$chat_template_from"
    if ! release_path_within "$chat_template_from" "$namespace_root"; then
      if [[ "$chat_template_from" == */snapshots/* ]]; then
        template_repo="${chat_template_from%/snapshots/*}"
        chat_template_mounts=(-v "$template_repo:$template_repo:ro")
      else
        chat_template_mounts=(-v "$chat_template_from:$chat_template_from:ro")
      fi
    fi
  else
    [[ "$chat_template_from" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] &&
      release_path_has_no_dot_segment "$chat_template_from" || release_die "CHAT_TEMPLATE_FROM must be an existing snapshot or ORG/MODEL HF id"
    snapshot_of "$chat_template_from" "" >/dev/null || exit 2
  fi
  family_args+=(--chat-template-from "$chat_template_from")
fi
# Still towers use the shared media options and the admitted encoder owner.
family_args+=(--vision "$vision" --audio "$audio")
if [[ "$family" == inkling2 || "$family" == inkling2_mini || "$family" == step5 || "$family" == kimi_k3 || "$family" == muse_glimmer || "$family" == minimax_m3 || "$family" == hy4_flash || "$family" == hy4 || "$family" == nemochonk || "$family" == glm54 || "$family" == ling33 ]]; then
  family_args+=(--vision-replicas "$vision_replicas")
fi

dspark_args=()
if [[ $family == mimo_v2 ]]; then
  case "$(get MIMO_WEIGHT_POLICY auto)" in
    auto) ;; # The runtime and planner share the metadata qualifier.
    checkpoint) family_args+=(--weight-policy checkpoint) ;;
    *) echo "MIMO_WEIGHT_POLICY must be auto or checkpoint" >&2; exit 2 ;;
  esac
  for projection in HEAD O_PROJ; do
    mode="$(get "MIMO_FP8_$projection")"
    option=--fp8-head
    [[ $projection != O_PROJ ]] || option=--fp8-o-proj
    case "$mode" in
      ""|auto) ;;
      on) family_args+=("$option" true) ;;
      off) family_args+=("$option" false) ;;
      *) echo "MIMO_FP8_$projection must be auto, on or off" >&2; exit 2 ;;
    esac
  done
fi
# Explicit and planner-selected Qwen4 MoE drafters share the same snapshot and ring.
qwen4_moe_dflash2_args() {
  local drafter draft_revision
  drafter="$(get SPECULATOR_MODEL_ID)"
  drafter="${drafter:-$default_drafter}"
  draft_revision="$(get SPECULATOR_MODEL_REVISION)"
  if [[ -z "$draft_revision" && "$drafter" == "$default_drafter" ]]; then
    draft_revision=162f0a55c9d0649a91eaf7d4514df15f6c5c95c8
  fi
  if ! draft_snapshot="$(snapshot_of "$drafter" "$draft_revision")" || [[ ! -f "$draft_snapshot/config.json" ]]; then
    echo "missing config.json in drafter snapshot $drafter${draft_revision:+@$draft_revision} ($draft_snapshot)" >&2
    echo "download it (hf download $drafter${draft_revision:+ --revision $draft_revision}) or set SPECULATOR=off" >&2
    exit 1
  fi
  draft_args+=(--draft "$draft_snapshot" --draft-kv-cache "$qwen4_draft_kv")
}
mtp_depth=1
[[ "$family" != step5 && "$family" != nemochonk ]] || mtp_depth=3
case "$speculator" in
  off)
    [[ "$family" != step5 ]] || family_args+=(--mtp 0) ;;
  dflash2|dspark)
    drafter="$(get SPECULATOR_MODEL_ID)"
    [[ -n "$drafter" ]] || drafter="$default_drafter"
    [[ "$family:$speculator" != qwen3_5:dspark || -n "$drafter" ]] || drafter=RadixArk/Qwen3.8-27B-DSpark
    if [[ "$speculator" == dspark && ( "$family" == minimax_m3 || "$family" == inkling2 || "$family" == inkling2_mini || "$family" == ernie55_flash ) ]]; then
      : # Bundled native drafter; --dspark is supplied with family args.
    elif [[ $speculator == dspark && ( $family == deepseek_v4 || $checkpoint_family == mistral_large4 ) ]]; then
      dspark_args=(--dspark)
    elif [[ "$family" == qwen4_moe ]]; then
      qwen4_moe_dflash2_args
    elif [[ -n "$drafter" ]]; then
      draft_revision="$(get SPECULATOR_MODEL_REVISION)"
      if [[ -z "$draft_revision" && "$family:$speculator" == kimi_k3:dspark && "$drafter" == "$default_drafter" ]]; then
        draft_revision="$(jq -er '.default_drafter_revision' <<<"$kimi_defaults")"
      fi
      if [[ -z "$draft_revision" && $family == inkling2_mini && $drafter == incoai/Inkling-2-Mini-DFlash2 ]]; then
        draft_revision=4f9088ea66c21f2b99ed657d1941c306b03e84d2
      fi
      if [[ -z "$draft_revision" && $family == lfm3 && $drafter == LiquidAI/LFM3-1.7B-DFlash2 ]]; then
        draft_revision="$lfm3_draft_revision"
      fi
      if [[ -z "$draft_revision" && $family == glm54 && $drafter == Inferact/GLM-5.4-DFlash2 ]]; then
        draft_revision=428b793910c9be5b32fe2113d88fd7c65943a44d
      fi
      if [[ -z "$draft_revision" && $family == muse_spark && $drafter == nvidia/Muse-Spark-Open-816B-A42B-DFlash2 ]]; then
        draft_revision=22e2669e4c60689f9bff0749a34d9d8e59ce7cd6
      fi
      if [[ -z "$draft_revision" && $family == muse_glimmer && $drafter == meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant ]]; then
        draft_revision=29586efd3008f8df8f0c6fd573ec283e3cd85e43
      fi
      if [[ -z "$draft_revision" && $family:$speculator == qwen3_5:dspark && $drafter == RadixArk/Qwen3.8-27B-DSpark ]]; then
        draft_revision=85ef153be924f17ce4bf62726954eeaa4a73e854
      fi
      if [[ -z "$draft_revision" && $family:$speculator == ergo:dspark && $drafter == Amazon-FMR/Ergo-dspark ]]; then
        draft_revision=dd6ea892381880c614a3b6167efb37ebd6dc781f
      fi
      if [[ -z "$draft_revision" && "$family:$speculator" == ling33:dspark && "$drafter" == "$default_drafter" ]]; then
        draft_revision=75169994ab632375fed7c84011b090390ab04abc
      fi
      draft_snapshot="$(snapshot_of "$drafter" "$draft_revision")" ||
        { [[ -z "$default_drafter" ]] || echo "download it (hf download $drafter${draft_revision:+ --revision $draft_revision}) or set SPECULATOR=off" >&2; exit 1; }
      draft_args=(--draft "$draft_snapshot")
      [[ "$family" != ling33 ]] || draft_args+=(--draft-kv-cache "$ling_draft_kv")
      if [[ "$family" == muse_spark || "$family" == muse_glimmer || "$family" == kimi_k3 ]]; then
        [[ "$family" != kimi_k3 ]] || muse_draft_kv="$kimi_draft_kv"
        draft_args+=(--draft-kv-cache "$muse_draft_kv")
      fi
    elif [[ $family == mimo_v2 ]]; then
      draft_args=(--draft "$snapshot")
    else
      echo "SPECULATOR=$speculator needs SPECULATOR_MODEL_ID (a ${speculator/dflash2/DFlash2} checkpoint)" >&2; exit 2
    fi ;;
  mtp)
    [[ "$family" == mimo_v2 || "$family" == qwen4 || "$family" == qwen4_moe || "$family" == nemochonk ]] || family_args+=(--mtp "$(get SPECULATOR_DEPTH "$mtp_depth")") ;;
esac
draft_model_args=${#draft_args[@]}
draft_context_window="$(get DRAFT_CONTEXT_WINDOW 0)"
[[ "$draft_context_window" =~ ^[0-9]+$ ]] || release_die "DRAFT_CONTEXT_WINDOW must be a nonnegative integer"
if ((draft_context_window > 0)); then
  [[ "$family:$speculator" == kimi_k3:dspark ]] || release_die "DRAFT_CONTEXT_WINDOW currently requires Kimi block DSpark"
  draft_args+=(--draft-context-window "$draft_context_window")
fi
# One fixed-length override for every family and speculator.
draft_length="$(get DRAFT_LENGTH)"
if [[ -n "$draft_length" ]]; then
  [[ "$draft_length" =~ ^[1-9][0-9]*$ ]] || release_die "DRAFT_LENGTH must be a positive integer"
  draft_args+=(--draft-length "$draft_length")
fi
draft_block="$(get DRAFT_BLOCK)"
if [[ -n "$draft_block" && "$draft_block" != auto ]]; then
  [[ "$draft_block" =~ ^[1-9][0-9]*$ ]] && ((draft_block >= 2 && draft_block <= 128)) ||
    release_die "DRAFT_BLOCK must be auto or an integer in 2..=128"
  [[ "$family" == muse_glimmer ]] || release_die "DRAFT_BLOCK is currently supported for Muse-Glimmer only"
  [[ "$speculator" != dflash2 ]] || draft_args+=(--draft-block "$draft_block")
fi
if [[ "$family" == kimi_k3 ]]; then
  # Kimi serves BF16/FP8 records unconditionally, and opt-in integer records (i8, i8:i8,
  # i4, i4:i8; active MLA DFlash2 i8) on qualified setups. Check against the FINAL resolved
  # speculator and actual resolved drafter snapshot (including SPECULATOR_MODEL_ID overrides)
  # before --restart stops any service. When speculator=off, a supported DRAFT_KV_CACHE is
  # ignored (matching Muse).
  if [[ "$kv_cache" != fp8 && "$kv_cache" != bf16 ]] || [[ "$speculator" != off && "$kimi_draft_kv" != fp8 && "$kimi_draft_kv" != bf16 ]]; then
    kimi_kv_check=(
      "MLA_KV_CACHE=$kv_cache"
      "DRAFT_KV_CACHE=$kimi_draft_kv"
      "RTX_GPUS=$plan_rtx"
      "CORE_VIEW=$core_view"
      "ATTENTION_PLACEMENT=$attention_placement"
    )
    [[ -z "$decode_rows" ]] || kimi_kv_check+=("DECODE_ROWS=$decode_rows")
    [[ -z "$(get CONCURRENCY)" ]] || kimi_kv_check+=("CONCURRENCY=$(get CONCURRENCY)")
    [[ -z "$draft_length" ]] || kimi_kv_check+=("DRAFT_LENGTH=$draft_length")
    RELEASE_KV_CHECK_SPECULATOR="$speculator" \
      RELEASE_KV_CHECK_DRAFTER_SNAPSHOT="${draft_snapshot:-}" \
      release_kv_record_check "${kimi_kv_check[@]}"
  fi
fi
shared_draft_policy_args
draft_args+=("${draft_policy_args[@]}")
# Prefix cache (MiMo, GLM 5.3, GLM 5.3 Flash, Qwen 3.8, DeepSeek V4): PREFIX_CACHE_ENTRIES
# snapshots per bank (prompts, turns; 0 = off), HOST_CACHE_BYTES of pinned host memory for
# retention (auto by default, e.g. 64GiB explicitly; 0 = off). POOL_TOKENS: paged KV tokens shared by
# live sequences and retained snapshots.
# KV reservation by decode chunks (every family): KV_DECODE_RESERVE_CHUNK tokens per top-up,
# KV_RESERVE_DRAIN_BUFFER (0 = the whole remaining output), KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS.
kv_reserve_args=()
[[ -z "$(get KV_DECODE_RESERVE_CHUNK)" ]] || kv_reserve_args+=(--kv-decode-reserve-chunk "$(get KV_DECODE_RESERVE_CHUNK)")
[[ -z "$(get KV_RESERVE_DRAIN_BUFFER)" ]] || kv_reserve_args+=(--kv-reserve-drain-buffer "$(get KV_RESERVE_DRAIN_BUFFER)")
[[ -z "$(get KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS)" ]] ||
  kv_reserve_args+=(--kv-early-termination-min-output-tokens "$(get KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS)")
case $family in
  mimo_v2|glm5|glm5_flash|glm54|qwen4|qwen4_moe|qwen3_5|deepseek_v4|kimi_k3|step5|muse_spark|minimax_m3|inkling2|inkling2_mini|hy4_flash|hy4|lfm3|muse_glimmer|ernie55_flash|ergo|ling33|nemochonk)
    # DeepSeek V4.1 validates and forwards HOST_CACHE_PLACEMENT (including `spark`) in
    # `launch_deepseek_v41` above; every other family is local-only and fails closed on `spark`.
    family_host_cache_placement="$(get HOST_CACHE_PLACEMENT auto)"
    case "$family_host_cache_placement" in
      auto|local) ;;
      spark) release_die "HOST_CACHE_PLACEMENT=spark is only supported for DeepSeek V4.1" ;;
      *) release_die "HOST_CACHE_PLACEMENT must be auto, local or spark" ;;
    esac
    host_cache_default=auto
    [[ "$family" != nemochonk ]] || host_cache_default=0
    # The plan sizes marks for the automatic number. The server gets only a set one: without it, its table may hold more.
    prefix_entries_set="$(get PREFIX_CACHE_ENTRIES auto)"
    [[ "$prefix_entries_set" == auto ]] || family_args+=(--prefix-cache-entries "$effective_prefix_entries")
    family_args+=(--host-cache-bytes "$(get HOST_CACHE_BYTES "$host_cache_default")")
    # A set mark budget is served and planned as it is; without one the plan below decides.
    release_mark_args mark_args "$(get PREFIX_CACHE_MARK_MIB)"
    family_args+=("${mark_args[@]}")
    [[ "$family_host_cache_placement" == auto ]] || family_args+=(--host-cache-placement "$family_host_cache_placement")
    release_kv_tier_normalize "$(get KV_TIER off)" family_kv_tier
    if [[ "$family_kv_tier" == spark || "$family_kv_tier" == spark-ddr5 ]]; then
      ((ranks > 0)) || release_die "KV_TIER=$family_kv_tier requires at least one Spark peer"
    fi
    [[ "$family_kv_tier" == off ]] || family_args+=(--kv-tier "$family_kv_tier") ;;
esac
# PREFIX_DRAFT: whether prefix marks hold the DFlash2 drafter's context (auto: with a host tier).
prefix_draft_args=()
case "$(get PREFIX_DRAFT auto)" in
  auto) ;;
  on|off) prefix_draft_args=(--prefix-draft "$(get PREFIX_DRAFT)") ;;
  *) release_die "PREFIX_DRAFT must be auto, on or off" ;;
esac
family_args+=("${prefix_draft_args[@]}")
if [[ $family == mimo_v2 || $family == glm5 ]]; then
  [[ -z "$(get HTTP_QUEUE_DEPTH)" ]] || family_args+=(--http-queue-depth "$(get HTTP_QUEUE_DEPTH)")
  [[ -z "$(get HTTP_QUEUE_WAIT_MS)" ]] || family_args+=(--http-queue-wait-ms "$(get HTTP_QUEUE_WAIT_MS)")
fi
# Coordinator decode/verify graphs: one typed engine flag, default on. The plan
# below admits the same setting.
decode_graphs_default=on
[[ "$family" != glm54 && "$family" != ling33 ]] || decode_graphs_default=off # Until a run with real weights has shown the gain.
if [[ "$family" == ernie55_flash ]]; then
  if [[ ( ${#RELEASE_COORDINATOR_GPU_INDICES[@]} == 1 && "$ranks" != 2 ) ||
        ( ${#RELEASE_COORDINATOR_GPU_INDICES[@]} == 2 && ( "$ranks" != 0 || ( "$speculator" == dspark && "$tp2_dflash" != on ) ) ) ]]; then
    decode_graphs_default=off
  fi
fi
decode_graphs="$(get DECODE_GRAPHS "$decode_graphs_default")"
if [[ "$family" == ernie55_flash && ${#RELEASE_COORDINATOR_GPU_INDICES[@]} == 2 && "$ranks" != 0 && "$decode_graphs" == on ]]; then
  release_die "ERNIE mixed TP2 + Sparks requires DECODE_GRAPHS=off until mixed target graphs are qualified"
fi
# Ling-3.3's server settles auto itself: on, but off with BMS pages, whose programs take no row buckets.
decode_graphs_flag=""
if [[ "$family" == ling33 && "$decode_graphs" == auto ]]; then
  decode_graphs_flag=auto
  case "$(get MLA_KV_CACHE)" in i4m*) decode_graphs=off ;; *) decode_graphs=on ;; esac
fi
case "$decode_graphs" in
  on|off) ;;
  *) release_die "DECODE_GRAPHS must be on or off" ;;
esac
case $family in
  ling33)
    if [[ -n "$decode_graphs_flag" ]]; then family_args+=(--decode-graphs "$decode_graphs_flag")
    elif [[ $decode_graphs == on ]]; then family_args+=(--decode-graphs true); else family_args+=(--decode-graphs false); fi ;;
  glm5|glm5_flash|glm54|qwen4|qwen4_moe|qwen3_5|mimo_v2|step5|muse_spark|inkling2|inkling2_mini|deepseek_v4|kimi_k3|minimax_m3|hy4|hy4_flash|ernie55_flash|lfm3|muse_glimmer|ergo|nemochonk)
    if [[ $decode_graphs == on ]]; then family_args+=(--decode-graphs true); else family_args+=(--decode-graphs false); fi ;;
esac
decode_graph_buckets="$(get DECODE_GRAPH_BUCKETS)"
release_check_decode_graph_buckets "$family" "$decode_graphs" "$decode_graph_buckets"
# Keep the original bucket and vision policy. The planner can resolve Auto
# vision to Off, but Qwen4 MoE's live census still needs explicit VISION=off.
requested_vision="$vision"
if [[ $family == glm54 ]]; then
  case "$(get VIDEO_BURST off)" in
    on) family_args+=(--video-burst) ;;
    off) ;;
    *) release_die "VIDEO_BURST must be on or off" ;;
  esac
fi
if [[ "$family" == qwen4_moe && "$vision" != off && "$decode_graph_buckets" == on ]]; then
  release_die "Qwen4 MoE live decode requires VISION=off"
fi
if [[ -n "$decode_graph_buckets" ]] && family_wires_decode_graph_buckets "$family"; then
  family_args+=(--decode-graph-buckets "$decode_graph_buckets")
fi
if [[ ( $family == mimo_v2 || $family == qwen4 || $family == qwen4_moe || $family == glm5_flash || $family == inkling2 || $family == inkling2_mini || $family == step5 || $family == kimi_k3 || $family == muse_glimmer || $family == muse_spark || $family == minimax_m3 || $family == hy4_flash || $family == hy4 || $family == nemochonk || $family == glm54 || $family == ling33 || $checkpoint_family == mistral_large4 ) && $vision != off ]]; then
  # Text-only frozen daemons can predate the optional media-cache flag.
  [[ -z "$(get MEDIA_CACHE_BYTES)" ]] || family_args+=(--media-cache-bytes "$(get MEDIA_CACHE_BYTES)")
fi
if [[ $family == mimo_v2 ]]; then
  # POOL_TOKENS=auto: the largest pool every GPU admits after all fixed costs (up to 2M tokens).
  # Default auto (measured 2026-10-03, MiMo V2.6 Pro 2 RTX + 6: 131072 -> 2,097,152 tokens, C1/C4/8K
  # prefill unchanged); a number pins the pool.
  mimo_pool="$(get POOL_TOKENS auto)"; [[ "$mimo_pool" != auto ]] || mimo_pool=0
  family_args+=(--pool-tokens "$mimo_pool")
  # PREFIX_PARTIAL=on: V4.1-style partial reuse (approximate; off = exact restores only).
  family_args+=(--prefix-partial "$(get PREFIX_PARTIAL off)")
  # GQA_KV_CACHE: i8 (the engine default: 8-bit full-attention records with FP32 scales per 32
  # dims) or another family_kv_caches value (the K1 records, unrotated BMS pages i4m / i8:i4m,
  # and opt-in V-only rotated BMS i8:i4mr; i4mr stays refused). SWA_KV_CACHE selects the
  # sliding and native-MTP rings separately. Unset omits --gqa-kv-cache so the default (i8) applies.
  release_kv_cache mimo_kv GQA_KV_CACHE
  [[ -z "$(get GQA_KV_CACHE)" ]] || family_args+=(--gqa-kv-cache "$mimo_kv")
  release_kv_cache mimo_swa_kv SWA_KV_CACHE
  family_args+=(--swa-kv-cache "$mimo_swa_kv")
fi
if [[ "$family" == muse_spark ]]; then
  release_kv_cache muse_kv_cache GQA_KV_CACHE
  release_kv_cache muse_swa_kv SWA_KV_CACHE
  family_args+=(--gqa-kv-cache "$muse_kv_cache" --swa-kv-cache "$muse_swa_kv")
fi
# GQA_KV_CACHE: i8 (default), bf16, fp8, K1 integer records, opt-in unrotated BMS pages
# (i4m, i8:i4m), or opt-in rotated BMS i4mr (1x RTX Qwen3.8-27B and Qwen3.5-9B only;
# 2x RTX, other dense widths, and i8:i4mr stay refused). DRAFT_KV_CACHE stays independent.
if [[ "$family" == qwen3_5 ]]; then
  release_kv_cache dense_qwen_kv_cache GQA_KV_CACHE
  if [[ "$speculator" == mtp && -z "$(get DRAFT_KV_CACHE)" ]]; then
    dense_qwen_draft_kv=bf16
  else
    release_kv_cache dense_qwen_draft_kv DRAFT_KV_CACHE
  fi
  family_args+=(--gqa-kv-cache "$dense_qwen_kv_cache" --draft-kv-cache "$dense_qwen_draft_kv")
fi
[[ "$family" != glm54 ]] || family_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)")
prefix_points="$(family_prefix_points "$family")"
if [[ -n "$prefix_points" ]]; then
  [[ "$prefix_points" != auto ]] || prefix_points="" # the server's own default
  prefix_points="$(get PREFIX_POINT_BOUNDARIES "$prefix_points")"
  [[ -z "$prefix_points" ]] || family_args+=(--prefix-point-boundaries "$prefix_points")
fi
if [[ "$family" == lfm3 || "$family" == muse_glimmer ]]; then
  release_kv_cache dense_gqa_kv GQA_KV_CACHE
  release_kv_cache dense_swa_kv SWA_KV_CACHE
  family_args+=(--gqa-kv-cache "$dense_gqa_kv" --swa-kv-cache "$dense_swa_kv")
fi
prefill_packing="$(get PREFILL_PACKING)"
if [[ -n "$prefill_packing" ]]; then
  [[ "$family" == mimo_v2 || "$family" == glm5_flash || "$family" == glm54 || "$family" == ling33 || "$family" == step5 || "$family" == qwen4 || "$family" == qwen4_moe || "$family" == qwen3_5 || "$family" == kimi_k3 || "$family" == deepseek_v4 || "$family" == glm5 || "$family" == deepseek_v41 || "$family" == muse_spark || "$family" == minimax_m3 || "$family" == inkling2 || "$family" == inkling2_mini || "$family" == hy4_flash || "$family" == hy4 || "$family" == ernie55_flash || "$family" == lfm3 || "$family" == muse_glimmer || "$family" == ergo || "$family" == nemochonk ]] || { echo "PREFILL_PACKING is unsupported for $family" >&2; exit 2; }
  case "$prefill_packing" in
    unrestricted|exact) family_args+=(--prefill-packing "$prefill_packing") ;;
    *) echo "PREFILL_PACKING must be unrestricted or exact" >&2; exit 2 ;;
  esac
fi
# EXPERT_INPUT is opt-in for MiMo's Spark exchange; unset preserves image defaults.
expert_input="$(get EXPERT_INPUT)"
if [[ -n "$expert_input" ]]; then
  [[ "$family" == mimo_v2 ]] || { echo "EXPERT_INPUT applies to MiMo checkpoints" >&2; exit 2; }
  case "$expert_input" in
    fp8|bf16|bf16-decode) family_args+=(--expert-input "$expert_input") ;;
    *) echo "EXPERT_INPUT must be fp8, bf16 or bf16-decode" >&2; exit 2 ;;
  esac
fi
# Qwen 3.8: QWEN_FP8_DECODE=on|off converts the GDN/attention projections to one
# resident E4M3 copy; QWEN_FP8_HEAD=on|off does the same for the head target and
# MTP share. Unset keeps the engine defaults.
if [[ $family == qwen4 ]]; then
  family_args+=(--gqa-kv-cache "$kv_cache")
  for key in FP8_DECODE:--fp8-decode FP8_HEAD:--mtp-fp8-head; do
    mode="$(get "QWEN_${key%%:*}")"
    case "$mode" in
      "") ;;
      on) family_args+=("${key#*:}" true) ;;
      off) family_args+=("${key#*:}" false) ;;
      *) echo "QWEN_${key%%:*} must be on or off" >&2; exit 2 ;;
    esac
  done
fi
if [[ $family == qwen4_moe ]]; then
  family_args+=(--gqa-kv-cache "$kv_cache")
fi
# POOL_TOKENS=auto (GLM 5.3, GLM 5.3 Flash, MiMo, Qwen, DeepSeek V4): the largest pool the GPUs hold after the
# planner's remaining costs (up to 2M tokens). Every family defaults to auto,
# as its release cards ran; a number pins the pool. Qwen's former 32768-token
# pool admitted only seven 4096-output requests, below the default eight
# serving lanes; DeepSeek V4's former engine default was 262144 tokens (v2.0.0
# cards: 650K-1.3M tokens with auto).
if [[ $family =~ ^(glm5|qwen4|qwen4_moe|qwen3_5|deepseek_v4)$ ]]; then
  pool="$(get POOL_TOKENS auto)"
  if [[ "$pool" == auto ]]; then
    pool=0
  fi
  family_args+=(--pool-tokens "$pool")
fi
# Kimi K3 and Step-5: unset or auto POOL_TOKENS leaves the KV pool to the serve
# command's own automatic admission (no --pool-tokens). Kimi's RTX_EXPERT_LAYERS
# is auto (default: the planner picks the RTX-onboarded routed layers and marks)
# or a fixed count, which admission must then fit.
if [[ "$family" == step5 ]]; then
  family_args+=(--gqa-kv-cache "$step5_kv_cache" --swa-kv-cache "$step5_swa_kv")
  # Pool-first EXL3 onboarding uses whole layers on one RTX or TP2 halves on
  # two. FP8 supports TP2 onboarding; NVFP4 is deprecated. Select auto, all or N.
  local_layers="$(get RTX_EXPERT_LAYERS auto)"
  [[ "$local_layers" == auto || "$local_layers" == all || "$local_layers" =~ ^[0-9]+$ ]] ||
    release_die "Step-5 RTX_EXPERT_LAYERS is auto, all or a fixed routed-layer count, not $local_layers"
  [[ "$local_layers" == auto ]] || family_args+=(--rtx-expert-layers "$local_layers")
fi
if [[ "$family" == qwen4 || "$family" == qwen4_moe ]]; then
  local_layers="$(get RTX_EXPERT_LAYERS auto)"
  [[ "$local_layers" == auto ]] || family_args+=(--rtx-expert-layers "$local_layers")
  qwen4_engram_warm="$(get ENGRAM_WARM off)"
  case "$qwen4_engram_warm" in on|off) ;; *) release_die "ENGRAM_WARM must be on or off" ;; esac
  qwen4_engram_placement="$(get ENGRAM_PLACEMENT auto)"
  case "$qwen4_engram_placement" in auto|local|spark) ;; *) release_die "ENGRAM_PLACEMENT must be auto, local or spark" ;; esac
  [[ "$qwen4_engram_placement" != spark || "$qwen4_engram_warm" != on ]] ||
    release_die "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
  [[ "$qwen4_engram_placement" != spark || "$ranks" -gt 0 ]] ||
    release_die "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
  [[ "$qwen4_engram_placement" == auto ]] || family_args+=(--engram-placement "$qwen4_engram_placement")
  [[ "$qwen4_engram_warm" != on ]] || family_args+=(--engram-warm)
fi
if ((standalone_family)); then
  pool="$(get POOL_TOKENS auto)"
  [[ "$pool" == auto ]] || family_args+=(--pool-tokens "$pool")
fi
# Muse Spark: RTX expert onboarding (normalized above; an image without its
# coordinator EXL3 package refuses rather than serving them from the Sparks),
# the partial-reply cutoff and wide format (the prefill unit shape comes from the
# deployment plan, as for every units family).
if [[ $family == muse_spark ]]; then
  local_layers="$(get RTX_EXPERT_LAYERS auto)"
  family_args+=(--rtx-expert-layers "$local_layers")
  [[ -z "$(get EXPERT_PARTIAL_BF16_MAX_ROWS)" ]] || family_args+=(--expert-partial-bf16-max-rows "$(get EXPERT_PARTIAL_BF16_MAX_ROWS)")
fi
if [[ $family == inkling2 ]]; then
  release_kv_cache inkling_kv GQA_KV_CACHE
  release_kv_cache inkling_swa_kv SWA_KV_CACHE
  family_args+=(--gqa-kv-cache "$inkling_kv" --swa-kv-cache "$inkling_swa_kv")
  family_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)")
  release_kv_cache inkling_draft_kv DRAFT_KV_CACHE
  case "$(get SPECULATOR_FP8 auto)" in
    auto|off) ;;
    *) release_die "Inkling SPECULATOR_FP8 must be auto or off (checkpoint-native drafter)" ;;
  esac
  if [[ "$speculator" == dspark ]]; then
    family_args+=(--dspark --draft-kv-cache "$inkling_draft_kv")
  else
    family_args+=(--dspark=false)
  fi
fi
if [[ $family == inkling2_mini ]]; then
  release_kv_cache inkling_kv GQA_KV_CACHE
  release_kv_cache inkling_swa_kv SWA_KV_CACHE
  family_args+=(--gqa-kv-cache "$inkling_kv" --swa-kv-cache "$inkling_swa_kv")
  release_kv_cache inkling_draft_kv DRAFT_KV_CACHE
  if [[ "$speculator" == dspark ]]; then
    family_args+=(--dspark --draft-kv-cache "$inkling_draft_kv")
  elif [[ "$speculator" == dflash2 ]]; then
    family_args+=(--dspark=false --draft-kv-cache "$inkling_draft_kv")
  else
    family_args+=(--dspark=false)
  fi
fi
# Hy4 serves fp8 (default), bf16, and opt-in integer records (i8, i8:i8, i4, i4:i8;
# cuteafd_core::HY4_K2_MLA_KV_SERVING). Hy4-flash defaults to i8/i8 and serves the 4
# GPU-qualified integer pairs (MLA_KV_CACHE=i8|i8:i8|i4|i4:i8 with SWA_KV_CACHE=i8;
# HY4_FLASH_K2_MLA_KV_SERVING) plus matched fp8/fp8 and bf16/bf16. Both also take the opt-in
# BMS pages (MLA_KV_CACHE=i4m, i4m:i8) on one GPU; Hy4-flash pairs them with SWA_KV_CACHE=i8.
# Both families validate
# launch regime (placement, decode width, bundled DFly2 / TP2_DFLASH, and installed
# PROGRAMS.json coverage) below once coordinator split is resolved, before --restart stops
# any running service.
if [[ $family == hy4_flash ]]; then
  release_kv_cache hy4_kv MLA_KV_CACHE
  release_kv_cache hy4_swa_kv SWA_KV_CACHE
  family_args+=(--mla-kv-cache "$hy4_kv" --swa-kv-cache "$hy4_swa_kv")
  family_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)")
  if [[ "$speculator" == dfly2 ]]; then family_args+=(--dfly2); else family_args+=(--dfly2=false); fi
  hy4f_engram_warm="$(get ENGRAM_WARM off)"
  case "$hy4f_engram_warm" in on|off) ;; *) release_die "ENGRAM_WARM must be on or off" ;; esac
  hy4f_engram_placement="$(get ENGRAM_PLACEMENT auto)"
  case "$hy4f_engram_placement" in auto|local|spark) ;; *) release_die "ENGRAM_PLACEMENT must be auto, local or spark" ;; esac
  [[ "$hy4f_engram_placement" != spark || "$hy4f_engram_warm" != on ]] ||
    release_die "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
  [[ "$hy4f_engram_placement" != spark || "$ranks" -gt 0 ]] ||
    release_die "ENGRAM_PLACEMENT=spark requires at least one Spark rank"
  [[ "$hy4f_engram_placement" == auto ]] || family_args+=(--engram-placement "$hy4f_engram_placement")
  [[ "$hy4f_engram_warm" != on ]] || family_args+=(--engram-warm)
  family_args+=(${engram_args[@]+"${engram_args[@]}"})
fi
if [[ $family == hy4 ]]; then
  release_kv_cache hy4_kv MLA_KV_CACHE
  family_args+=(--mla-kv-cache "$hy4_kv")
  family_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)")
  if [[ "$speculator" == dfly2 ]]; then family_args+=(--dfly2); else family_args+=(--dfly2=false); fi
fi
if [[ $family == ernie55_flash ]]; then
  release_kv_cache ernie_kv MLA_KV_CACHE
  release_kv_cache ernie_draft_kv DRAFT_KV_CACHE
  family_args+=(--mla-kv-cache "$ernie_kv" --draft-kv-cache "$ernie_draft_kv"
    --rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)" --prefix-partial off)
  if [[ "$speculator" == dspark ]]; then family_args+=(--dspark=true); else family_args+=(--dspark=false); fi
fi
if [[ $family == ergo ]]; then
  release_kv_cache ergo_kv GQA_KV_CACHE
  release_kv_cache ergo_swa_kv SWA_KV_CACHE
  # DRAFT_KV_CACHE (fp8 default, bf16, i8) is the dSpark drafter's paged K/V planes; it is
  # always validated, and with SPECULATOR=off there is no drafter to send it to.
  release_kv_cache ergo_draft_kv DRAFT_KV_CACHE
  family_args+=(--gqa-kv-cache "$ergo_kv" --swa-kv-cache "$ergo_swa_kv")
  if [[ "$speculator" == dspark ]]; then
    family_args+=(--draft-kv-cache "$ergo_draft_kv")
  elif [[ -n "$(get DRAFT_KV_CACHE)" ]]; then
    echo "note: DRAFT_KV_CACHE=$ergo_draft_kv is ignored with SPECULATOR=off" >&2
  fi
fi
if [[ $family == ling33 ]]; then
  release_kv_cache ling_kv MLA_KV_CACHE
  family_args+=(--mla-kv-cache "$ling_kv")
  if [[ "$speculator" != dspark && -n "$(get DRAFT_KV_CACHE)" ]]; then
    echo "note: DRAFT_KV_CACHE=$ling_draft_kv is ignored with SPECULATOR=off" >&2
  fi
fi
if [[ $family == nemochonk ]]; then
  release_kv_cache nemochonk_kv GQA_KV_CACHE
  release_kv_cache nemochonk_draft_kv DRAFT_KV_CACHE
  if [[ "$nemochonk_kv" == i8 || "$nemochonk_kv" == i8:i4 || "$nemochonk_kv" == i4 || ( "$nemochonk_draft_kv" == i8 && "$speculator" != off ) ]]; then
    RELEASE_KV_CHECK_SPECULATOR="$speculator" release_kv_record_check \
      "GQA_KV_CACHE=$nemochonk_kv" "DRAFT_KV_CACHE=$nemochonk_draft_kv" "DECODE_ROWS=${decode_rows:-auto}"
  fi
  family_args+=(--gqa-kv-cache "$nemochonk_kv" --draft-kv-cache "$nemochonk_draft_kv")
fi
if [[ -n "$exact_routed_name" ]]; then
  # release_onboard already validated and normalized the checkpoint layer count.
  family_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)" --prefix-partial off)
fi
if [[ $family == minimax_m3 ]]; then
  release_kv_cache minimax_kv GQA_KV_CACHE
  release_kv_cache minimax_draft_kv DRAFT_KV_CACHE
  local_layers="$(get RTX_EXPERT_LAYERS auto)"
  family_args+=(--rtx-expert-layers "$local_layers" --split-wire fp32 --gqa-kv-cache "$minimax_kv" --draft-kv-cache "$minimax_draft_kv")
  if [[ "$speculator" == dspark ]]; then family_args+=(--dspark); else family_args+=(--dspark=false); fi
fi
if [[ $family == kimi_k3 ]]; then
  family_args+=(--mla-kv-cache "$kv_cache")
  local_layers="$(get RTX_EXPERT_LAYERS auto)"
  [[ "$local_layers" == auto || "$local_layers" == all || "$local_layers" =~ ^[0-9]+$ ]] ||
    release_die "Kimi K3 RTX_EXPERT_LAYERS is auto, all or a fixed routed-layer count, not $local_layers"
  family_args+=(--rtx-expert-layers "$local_layers")
  # Header-native EXL3 K6 core tensors are served natively (Kimi slots always
  # package the K6 programs).
fi
# DECODE_SHARE: the share of the time running requests keep while prompts
# prefill (the engine's default 0.2; 0 prefills whole prompts before the next
# step). Keys left unset pass nothing (images older than the options run).
[[ -z "$(get DECODE_SHARE)" ]] || family_args+=(--decode-share "$(get DECODE_SHARE)")
# RTX_EXPERT_LAYERS (DeepSeek V4, GLM 5.3 and MiMo): unset is uniformly pool-first
# auto; all pins every routed-expert layer of the target model and refuses (naming
# the count) when it does not fit. N fixes exactly N RTX-resident routed layers,
# then the KV pool fills the remaining budget up to its target (refused below its
# floor). 0 leaves the backbone experts on the Sparks. With two RTX every onboard
# mode uses TP2 halves; GPU1 whole-layer expert ranges are no longer supported.
if [[ $serve == serve-dsv4 || $serve == serve-glm || $serve == serve-mimo ]]; then
  local_layers="$(get RTX_EXPERT_LAYERS)"
  onboard_flag=--rtx-expert-layers
  if [[ $serve == serve-mimo ]]; then
    onboard_flag=--onboard
  fi
  case "$(get RTX_EXPERT_PEER off)" in
    on) echo "GPU1 whole-layer expert ranges were replaced by TP2 halves (v3 P4); remove RTX_EXPERT_PEER" >&2; exit 2 ;;
    off) ;;
    *) echo "RTX_EXPERT_PEER must be on or off" >&2; exit 2 ;;
  esac
  case "$local_layers" in
    "") ;;
    *) family_args+=("$onboard_flag" "$local_layers") ;;
  esac
fi
# GLM 5.3 / ML4, GLM-5.4 and GLM Flash MLA records: Rust resolves MLA_KV_CACHE. GLM Flash serves fp8
# (default), bf16, i8, i4 and the opt-in BMS pages i4m (MlaKvLayout::glm_flash). GLM 5.3 / ML4 and GLM-5.4
# serve fp8 (default), bf16, i8, i8:i8, i4, i4:i8 and the opt-in BMS pages i4m, i4m:i8
# (MlaKvLayout::glm). Serve takes
# the record the deployment plan names (below). ML4's mtp_dspark ring (an MLA drafter,
# DRAFT_KV_CACHE, MlaKvLayout::ml4_draft) has its own record. It reaches the plan through its
# config channel (below), and must match the plan's too.
if [[ "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 ]]; then
  release_kv_cache glm_mla_kv MLA_KV_CACHE
fi
if [[ "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 || "$family" == mimo_v2 ]]; then
  release_kv_cache draft_kv_cache DRAFT_KV_CACHE
  # The drafter record this launch serves. As for Muse, ML4's value is always validated, but with
  # SPECULATOR=off there is no ring: the plan names no record and serve isn't sent bf16 or i8.
  served_draft_kv="$draft_kv_cache"
  if [[ "$checkpoint_family" == mistral_large4 && "$speculator" == off ]]; then served_draft_kv=fp8; fi
  if [[ "$served_draft_kv" == "$draft_kv_cache" ]]; then
    family_args+=(--draft-kv-cache "$draft_kv_cache")
  else
    echo "note: DRAFT_KV_CACHE=$draft_kv_cache is ignored with SPECULATOR=off" >&2
  fi
fi
# A non-default GLM-family record is checked by the launch plan's own Rust resolver now.
if [[ "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 ]] &&
  [[ "$glm_mla_kv" != fp8 || ( "$checkpoint_family" == mistral_large4 && "$served_draft_kv" != fp8 ) ]]; then
  glm_kv_check=("MLA_KV_CACHE=$glm_mla_kv")
  glm_kv_speculator=off
  # GLM 5.3's record writer depends on the core view, so the check needs the launch's own.
  [[ "$family" != glm5 ]] || glm_kv_check+=("CORE_VIEW=$core_view")
  if [[ "$checkpoint_family" == mistral_large4 ]]; then
    # Both final by now. The check reads the real drafter only if the launch drafts with bf16 or i8.
    glm_kv_check+=("DRAFT_KV_CACHE=$draft_kv_cache" "TP2_DFLASH=$tp2_dflash")
    glm_kv_speculator="$speculator"
  fi
  RELEASE_KV_CHECK_SPECULATOR="$glm_kv_speculator" release_kv_record_check "${glm_kv_check[@]}"
fi
# GLM, GLM Flash, Hy4, Hy4-flash, MiMo, Qwen: L2_PREFETCH (off, auto = 3/4 of
# the L2, or MiB; unset: auto for GLM 5.3, GLM 5.3 Flash, Hy4 and Hy4-flash,
# off for MiMo and Qwen) pulls the next layer's weights into L2 during each
# one-lane decode step's Spark exchange; FP8_SCALES (amax, pow2, best) is the
# scale rule of the FP8 copies made from BF16 weights at load.
if [[ $serve != serve-dsv4 ]]; then
  [[ -z "$(get L2_PREFETCH)" ]] || family_args+=(--l2-prefetch "$(get L2_PREFETCH)")
  [[ -z "$(get FP8_SCALES)" ]] || family_args+=(--fp8-scales "$(get FP8_SCALES)")
  if ((draft_model_args > 0)); then
    if [[ $family == mimo_v2 ]]; then
      [[ -z "$(get DRAFT_CONTEXT_SLOTS)" ]] || family_args+=(--draft-context-slots "$(get DRAFT_CONTEXT_SLOTS)")
      [[ -z "$(get DRAFT_SEQUENCES)" ]] || family_args+=(--draft-sequences "$(get DRAFT_SEQUENCES)")
      case "$(get SPECULATOR_FP8)" in
        ""|auto|on|off) ;; # Rust emits the one precision choice after admission.
        *) echo "MiMo SPECULATOR_FP8 must be auto, on or off" >&2; exit 2 ;;
      esac
    elif [[ $family == kimi_k3 ]]; then
      case "$(get SPECULATOR_FP8 auto)" in
        auto|on|off) ;; # Planner resolves this key and emits the sole serve flag below.
        *) release_die "Kimi SPECULATOR_FP8 must be auto, on or off" ;;
      esac
    elif [[ $family == ergo ]]; then
      # Unset/auto/on draft with FP8 body projections (#598); off keeps the checkpoint BF16 body.
      case "$(get SPECULATOR_FP8 auto)" in
        auto|on) family_args+=(--draft-fp8 true) ;;
        off) ;;
        *) release_die "Ergo SPECULATOR_FP8 must be auto, on or off" ;;
      esac
    elif [[ $family == glm5 || $family == glm5_flash || $family == glm54 ]]; then
      case "$(get SPECULATOR_FP8 auto)" in
        auto) ;; # The engine default: single-copy FP8 drafter weights.
        on) family_args+=(--draft-fp8 true) ;;
        off) family_args+=(--draft-fp8 false) ;;
        *) echo "SPECULATOR_FP8 must be auto, on or off" >&2; exit 2 ;;
      esac
      [[ -z "$(get DRAFT_CONTEXT_SLOTS)" ]] || family_args+=(--draft-context-slots "$(get DRAFT_CONTEXT_SLOTS)")
      [[ -z "$(get DRAFT_SEQUENCES)" ]] || family_args+=(--draft-sequences "$(get DRAFT_SEQUENCES)")
    elif [[ $family == lfm3 ]]; then
      case "$(get SPECULATOR_FP8 auto)" in
        auto) ;; # The engine default: FP8 at load.
        on) family_args+=(--draft-fp8 true) ;;
        off) family_args+=(--draft-fp8 false) ;;
        *) release_die "LFM3 SPECULATOR_FP8 must be auto, on or off" ;;
      esac
      [[ -z "$(get DRAFT_KV_CACHE)" ]] || family_args+=(--draft-kv-cache "$lfm3_draft_kv")
    elif [[ "$(get SPECULATOR_FP8 on)" == off ]]; then
      family_args+=(--draft-fp8 false)
    fi
  fi
fi
# SERVED_MODEL_ID: the public model id (default: the checkpoint's Hugging Face id).
served_args=()
served="$(get SERVED_MODEL_ID)"
[[ -z "$served" ]] || served_args=(--model-id "$served")
shared_probe_args
shared_trace_args
spark_image="$(get SPARK_EXPERT_DOCKER_INFERENCE)"
[[ -z "$wip_slot" ]] || spark_image="$(get SPARK_EXPERT_DOCKER_DEV cuteafd-spark-expert-dev)"
port="$(get EXPERT_PORT 19441)"
if [[ "$family" == ergo ]]; then addr="$(get ADDR 127.0.0.1:8000)"; else addr="$(get ADDR 0.0.0.0:8000)"; fi
# Leave automatic weight/device budgets to the planner; an explicit
# SPARK_MEMORY_CAP applies to the full device layout (plan and serve receive it
# with the other memory policy flags) and is forwarded to every worker.
if ((head_split)); then
  if [[ "$family" == qwen3_5 ]]; then
    attention_placement=layers
  fi
  if [[ "$family" == qwen4 && "$attention_placement" == heads ]]; then
    echo "note: Qwen 3.8 Flash Next ATTENTION_PLACEMENT=heads splits every layer across both GPUs (measured faster than whole layers, #863); auto keeps whole layers" >&2
  elif [[ ( "$family" == qwen4 || "$family" == qwen4_moe ) && "$attention_placement" == auto ]]; then
    attention_placement=layers
  fi
  if [[ "$family" == ling33 ]]; then
    [[ "$attention_placement" != heads ]] || release_die "Ling on two RTX places MLA in alternating whole layers; ATTENTION_PLACEMENT=heads is unsupported (leave auto or use layers)"
    attention_placement=layers
  fi
  if [[ "$family" == nemochonk ]]; then
    [[ "$attention_placement" != heads ]] || release_die "NemoChonk on two RTX places DSA in alternating whole layers; ATTENTION_PLACEMENT=heads is unsupported (leave auto or use layers)"
    attention_placement=layers
  fi
  family_args+=(--device 0 --split-device 1)
fi
if [[ "$family" == ernie55_flash ]]; then
  [[ ( "$head_split" == 0 && "$ranks" -ge 1 && "$ranks" -le 8 ) || "$head_split" == 1 ]] ||
    release_die "ERNIE requires 1 RTX + 1–8 Sparks or 2 RTX + 0–8 Sparks"
  [[ "$attention_placement" != context || "$head_split" == 1 ]] ||
    release_die "ERNIE attention placement context requires two RTX GPUs"
  [[ -z "$decode_lanes" || "$decode_lanes" == 1 ]] || release_die "ERNIE supports one decode lane"
fi
if [[ "$family" == muse_glimmer ]]; then
  [[ -z "$decode_lanes" || "$decode_lanes" == 1 ]] || release_die "Muse-Glimmer supports one decode lane"
fi
if [[ "$family" == lfm3 ]]; then
  [[ -z "$decode_lanes" || "$decode_lanes" == 1 ]] || release_die "LFM3 supports one decode lane"
  # Check the requested width and both DFlash2 replay kernels before stopping the old coordinator.
  if ((restart && !dry_run)) && [[ -n "$decode_rows" && "$decode_rows" != auto ]]; then
    lfm3_check_cfg=("RTX_GPUS=$plan_rtx" "CONCURRENCY=$effective_concurrency" "DECODE_ROWS=$decode_rows"
      "GQA_KV_CACHE=$dense_gqa_kv" "SWA_KV_CACHE=$dense_swa_kv")
    [[ -z "${draft_length:-}" ]] || lfm3_check_cfg+=("DRAFT_LENGTH=$draft_length")
    RELEASE_KV_CHECK_SPECULATOR="$speculator" release_kv_record_check "${lfm3_check_cfg[@]}"
  fi
  if [[ "$speculator" != dflash2 && -n "$(get DRAFT_KV_CACHE)" ]]; then
    echo "note: DRAFT_KV_CACHE=$lfm3_draft_kv is ignored with SPECULATOR=off" >&2
  fi
fi
if [[ "$family" == ling33 ]]; then
  [[ "$attention_placement" != layers || "$head_split" == 1 ]] ||
    release_die "Ling ATTENTION_PLACEMENT=layers requires two RTX coordinator GPUs (use auto or heads on one RTX)"
  [[ -z "$decode_lanes" || "$decode_lanes" == 1 ]] || release_die "Ling supports one decode lane"
fi
if [[ "$family" == nemochonk ]]; then
  [[ "$attention_placement" != layers || "$head_split" == 1 ]] ||
    release_die "NemoChonk ATTENTION_PLACEMENT=layers requires two RTX coordinator GPUs (use auto or heads on one RTX)"
  if [[ "$speculator" == mtp ]]; then
    [[ "$(get SPECULATOR_DEPTH "$mtp_depth")" =~ ^[1-3]$ ]] || release_die "NemoChonk SPECULATOR_DEPTH must be 1 to 3"
  elif [[ "$speculator" == auto && -n "$(get SPECULATOR_DEPTH)" ]]; then
    [[ "$(get SPECULATOR_DEPTH)" =~ ^[1-3]$ ]] || release_die "NemoChonk SPECULATOR_DEPTH must be 1 to 3"
  fi
  [[ -z "$decode_lanes" || "$decode_lanes" == 1 ]] || release_die "NemoChonk supports one decode lane"
fi
if [[ "$family" == ergo ]]; then
  [[ -z "$decode_lanes" || "$decode_lanes" == 1 ]] || release_die "Ergo supports one decode lane"
fi
[[ "$tp2_dflash" != on || "$head_split" == 1 ]] ||
  release_die "TP2_DFLASH requires an active two-GPU target split"
if [[ "$family" == hy4_flash ]]; then
  hy4_check_rtx=$((1 + head_split))
  hy4_kv_int=0
  case "$hy4_kv" in i8|i8:i8|i4|i4:i8|i4m|i4m:i8) hy4_kv_int=1 ;; esac
  hy4_swa_int=0
  [[ "$hy4_swa_kv" != i8 ]] || hy4_swa_int=1
  if [[ "$hy4_swa_kv" == fp8 && "$hy4_kv" != fp8 ]]; then
    hy4_expected_swa=bf16
    ((hy4_kv_int == 0)) || hy4_expected_swa=i8
    release_die "hy4_flash SWA_KV_CACHE=fp8 is only the MLA layers' own FP8 record (set SWA_KV_CACHE=$hy4_expected_swa with MLA_KV_CACHE=$hy4_kv); nothing was stopped"
  fi
  if ((hy4_kv_int != hy4_swa_int)); then
    release_die "hy4_flash integer KV requires integer records on both MLA and SWA layers (qualified integer pairs: MLA_KV_CACHE=i8|i8:i8|i4|i4:i8|i4m|i4m:i8 with SWA_KV_CACHE=i8; got MLA_KV_CACHE=$hy4_kv, SWA_KV_CACHE=$hy4_swa_kv); nothing was stopped"
  fi
  if ((!hy4_kv_int && !hy4_swa_int)) && [[ "$hy4_swa_kv" != "$hy4_kv" ]]; then
    release_die "hy4_flash non-integer sliding-window layers must match MLA_KV_CACHE: SWA_KV_CACHE=$hy4_swa_kv and MLA_KV_CACHE=$hy4_kv must match (allowed non-integer pairs: fp8/fp8, bf16/bf16); nothing was stopped"
  fi
  if ((hy4_kv_int || hy4_swa_int)); then
    if ((hy4_check_rtx == 2)); then
      [[ "$speculator" != dfly2 || "$tp2_dflash" != off ]] ||
        release_die "hy4_flash 2-GPU integer KV (MLA_KV_CACHE=$hy4_kv, SWA_KV_CACHE=$hy4_swa_kv) with DFly2 does not support TP2_DFLASH=off; use default TP2_DFLASH=on, SPECULATOR=off, or fp8/bf16 KV; nothing was stopped"
    fi
    hy4_check_cfg=(
      "MLA_KV_CACHE=$hy4_kv"
      "SWA_KV_CACHE=$hy4_swa_kv"
      "RTX_GPUS=$hy4_check_rtx"
      "CORE_VIEW=$core_view"
      "ATTENTION_PLACEMENT=$attention_placement"
      "CONCURRENCY=$effective_concurrency"
    )
    [[ "$speculator" != dfly2 || "$hy4_check_rtx" != 2 ]] || hy4_check_cfg+=("TP2_DFLASH=$tp2_dflash")
    [[ -z "$decode_rows" ]] || hy4_check_cfg+=("DECODE_ROWS=$decode_rows")
    [[ -z "$draft_length" ]] || hy4_check_cfg+=("DRAFT_LENGTH=$draft_length")
    RELEASE_KV_CHECK_SPECULATOR="$speculator" release_kv_record_check "${hy4_check_cfg[@]}"
  else
    if ((hy4_check_rtx == 1)) && [[ "$attention_placement" == context ]]; then
      release_die "Hy4-flash single-GPU serving does not support ATTENTION_PLACEMENT=context; use auto or heads; nothing was stopped"
    fi
    if [[ "$decode_rows" =~ ^[0-9]+$ ]] && ((decode_rows > 128)); then
      release_die "Hy4-flash split-K decode exports cover at most 128 rows; got DECODE_ROWS=$decode_rows; nothing was stopped"
    fi
    if [[ "$speculator" == dfly2 ]] && ! python3 -c 'import json,sys; n=json.load(open(sys.argv[1])).get("dfly_num_hidden_layers"); sys.exit(type(n) is not int or n != 5)' "$snapshot/$selected_config"; then
      release_die "Hy4-flash SPECULATOR=dfly2 requires a bundled DFly2 drafter in config.json; nothing was stopped"
    fi
  fi
fi
if [[ "$family" == hy4 ]]; then
  hy4_check_rtx=$((1 + head_split))
  if [[ "$hy4_kv" != fp8 && "$hy4_kv" != bf16 ]]; then
    if ((hy4_check_rtx == 2)); then
      [[ "$attention_placement" != heads || "$hy4_kv" != i4m* ]] ||
        release_die "Hy4 2-GPU BMS MLA_KV_CACHE=$hy4_kv does not support ATTENTION_PLACEMENT=heads; use ATTENTION_PLACEMENT=auto or context; nothing was stopped"
      [[ "$speculator" != dfly2 || "$tp2_dflash" != off ]] ||
        release_die "Hy4 2-GPU integer MLA_KV_CACHE=$hy4_kv with DFly2 does not support TP2_DFLASH=off; use default TP2_DFLASH=on, SPECULATOR=off, or MLA_KV_CACHE=fp8 or bf16; nothing was stopped"
    fi
    hy4_check_cfg=(
      "MLA_KV_CACHE=$hy4_kv"
      "RTX_GPUS=$hy4_check_rtx"
      "CORE_VIEW=$core_view"
      "ATTENTION_PLACEMENT=$attention_placement"
      "CONCURRENCY=$effective_concurrency"
    )
    [[ "$speculator" != dfly2 || "$hy4_check_rtx" != 2 ]] || hy4_check_cfg+=("TP2_DFLASH=$tp2_dflash")
    [[ -z "$decode_rows" ]] || hy4_check_cfg+=("DECODE_ROWS=$decode_rows")
    [[ -z "$draft_length" ]] || hy4_check_cfg+=("DRAFT_LENGTH=$draft_length")
    RELEASE_KV_CHECK_SPECULATOR="$speculator" release_kv_record_check "${hy4_check_cfg[@]}"
  else
    if ((hy4_check_rtx == 1)) && [[ "$attention_placement" == context ]]; then
      release_die "Hy4 single-GPU serving does not support ATTENTION_PLACEMENT=context; use auto or heads; nothing was stopped"
    fi
    if [[ "$decode_rows" =~ ^[0-9]+$ ]] && ((decode_rows > 128)); then
      release_die "Hy4 split-K decode exports cover at most 128 rows; got DECODE_ROWS=$decode_rows; nothing was stopped"
    fi
    if [[ "$speculator" == dfly2 ]] && ! python3 -c 'import json,sys; n=json.load(open(sys.argv[1])).get("dfly_num_hidden_layers"); sys.exit(type(n) is not int or n != 5)' "$snapshot/$selected_config"; then
      release_die "Hy4 SPECULATOR=dfly2 requires a bundled DFly2 drafter in config.json; nothing was stopped"
    fi
  fi
fi
if [[ ( "$family" == qwen4 || "$family" == qwen3_5 ) && "$attention_placement" == layers && "$head_split" != 1 ]]; then
  release_die "Qwen whole-layer attention requires a coordinator pair"
fi
if [[ "$family" == deepseek_v4 ]]; then
  TP2_DSPARK_EXPERTS="$(get TP2_DSPARK_EXPERTS)"
  SPECULATOR="$speculator"
  release_resolve_tp2_dspark_experts "$family" "$((1 + head_split))"
  [[ "$TP2_DSPARK_EXPERTS" != on ]] || dspark_args+=(--tp2-dspark-experts)
fi
# GLM 5.3 Flash: BF16 target MLA/FFNs and KDA stay BF16 by default; native
# FP8/NVFP4 checkpoint weights retain their format. Explicit row128/channel
# KDA conversion on the two-GPU head split adds
# token-row KDA output ownership (--kda-output-shard --kda-prefill-expanded),
# which avoids rounding half-K BF16 partials (2026-10-05: C1 +7.6%, paired
# top-1 453 -> 460/512, KL +0.0008). GLM5_FLASH_KDA_SPLIT=partials keeps the
# old split path. Explicit keys override either default.
# Each weight has one resident copy; the DFlash2 drafter stays FP8 by default.
# Its MLA pools hold POOL_TOKENS tokens (a key every
# family with a paged KV pool reads). FP8 weights (a vendor FP8 checkpoint or
# CORE_VIEW=fp8-compact) are an explicit choice of FP8 numerics, so prefill over
# them runs W8A8 (E4M3 activations per 128-K block) by default:
# FP8_PREFILL auto preserves W8A8 MLA+FFN; KDA groups stay explicit-only.
if [[ $family == glm5_flash ]]; then
  local_layers="$(get RTX_EXPERT_LAYERS)"
  [[ -z "$local_layers" ]] || family_args+=(--rtx-expert-layers "$local_layers")
  kda_fp8="$(get GLM5_FLASH_KDA_FP8 auto)"
  case "$kda_fp8" in
    ""|auto) kda_fp8=off ;;
    off|row128|channel) ;;
    *) echo "GLM5_FLASH_KDA_FP8 must be auto, off, row128 or channel" >&2; exit 2 ;;
  esac
  # Default auto (GLM 5.3 Flash 1 RTX + 2: 65536 -> 2,097,152 tokens, 44 GiB still free, speed unchanged).
  glmf_pool="$(get POOL_TOKENS auto)"; [[ "$glmf_pool" != auto ]] || glmf_pool=0
  family_args+=(--kda-fp8 "$kda_fp8" --pool-tokens "$glmf_pool")
  kda_split="$(get GLM5_FLASH_KDA_SPLIT auto)"
  case "$kda_split" in
    ""|auto) [[ $head_split == 0 || $kda_fp8 == off ]] || family_args+=(--kda-output-shard --kda-prefill-expanded) ;;
    partials) ;;
    *) echo "GLM5_FLASH_KDA_SPLIT must be auto or partials" >&2; exit 2 ;;
  esac
  # Index cache is resolved by Rust with the admitted topology below.
  # Continuous row units share one Spark link; every in-flight wave owns an intake plane.
  prefill_waves="$(get PREFILL_WAVES)"
  if [[ -n "$prefill_waves" ]]; then
    [[ "$prefill_waves" =~ ^[1-4]$ ]] || { echo "PREFILL_WAVES must be 1 to 4" >&2; exit 2; }
  fi
  unit_rows="$(get PREFILL_ROWS)"
  if [[ -n "$unit_rows" ]]; then
    if ! [[ "$unit_rows" =~ ^[1-9][0-9]*$ ]] || ((unit_rows > 4096 || unit_rows % 64 != 0)); then
      echo "PREFILL_ROWS must be a multiple of 64 up to 4096" >&2; exit 2
    fi
  fi
  # GLM5_FLASH_FP8_HEAD: auto preserves the checkpoint BF16 head on every topology.
  # Native heads stay unchanged. on selects E4M3; off keeps BF16; packed keeps exact 12-bit BF16
  # (mirroring V41_FP8_HEAD=packed): target logits exact, drafts through its coarse plane, about
  # three quarters of the BF16 bytes. The daemon checks packed split support after normalizing
  # native K6 heads, which ignore this conversion setting.
  fp8_head="$(get GLM5_FLASH_FP8_HEAD auto)"
  case "$fp8_head" in
    ""|auto) fp8_head=auto ;;
    on|off|packed) ;;
    *) echo "GLM5_FLASH_FP8_HEAD must be auto, on, off or packed" >&2; exit 2 ;;
  esac
  case "$fp8_head" in
    on) family_args+=(--fp8-head true) ;;
    off) family_args+=(--fp8-head false) ;;
    auto|packed) family_args+=(--fp8-head "$fp8_head") ;;
  esac
  # Draft GEMM mode is resolved by Rust with the drafter policy below.
  # GLM5_FLASH_TARGET_HEAD: GLM 5.3 Flash's own spelling of TARGET_HEAD (--target-head). auto
  # (default) forwards nothing: the shared setting applies (tensor cores at every row count over the
  # BF16 head; the FP8 and packed heads run their own GEMVs). exact (diagnostic) keeps the pedantic
  # GEMM; an explicit tensor with the FP8 or packed head is refused.
  target_head="$(get GLM5_FLASH_TARGET_HEAD auto)"
  case "$target_head" in
    ""|auto) ;;
    exact) family_args+=(--target-head exact) ;;
    tensor)
      if [[ $fp8_head != off ]]; then
        echo "GLM5_FLASH_TARGET_HEAD=tensor runs the BF16 head; set GLM5_FLASH_FP8_HEAD=off" >&2
        exit 2
      fi
      family_args+=(--target-head tensor) ;;
    *) echo "GLM5_FLASH_TARGET_HEAD must be auto, exact or tensor" >&2; exit 2 ;;
  esac
  attention_prefill="$(get FP8_PREFILL auto)"
  if [[ " ${family_args[*]} " == *" --kda-output-shard "* && ",$attention_prefill," == *,kda-o,* ]]; then
    release_die "FP8_PREFILL=$attention_prefill (KDA output W8A8) does not combine with the split's token-row KDA output; set GLM5_FLASH_KDA_SPLIT=partials or drop kda-o"
  fi
  # GLM5_FLASH_EXL3_WORKER_PATH: how a Spark EXL3 worker uploads a call's inputs and waits for its
  # GPU work. async (the default): pinned staging, one batched asynchronous copy, the hidden rows
  # decoded in place and a polled stream; blocking: the earlier copies and a blocking synchronize.
  # Same bits.
  exl3_worker_path="$(get GLM5_FLASH_EXL3_WORKER_PATH async)"
  case "$exl3_worker_path" in
    async) ;;
    blocking) spark_worker_env+=" -e CUTEAFD_EXL3_WORKER_PATH=blocking" ;;
    *) echo "GLM5_FLASH_EXL3_WORKER_PATH must be async or blocking" >&2; exit 2 ;;
  esac
  # GLM5_FLASH_EXL3_ROUTE_DUMP: an absolute directory on every Spark. Each worker appends its
  # calls' routes to DIR/routes.<executor>.bin, which SparkInfer's GLM Flash decode benchmark
  # replays (--routes file:PATH); GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS caps the calls (default 200000).
  exl3_route_dump="$(get GLM5_FLASH_EXL3_ROUTE_DUMP "")"
  exl3_route_dump_calls="$(get GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS 200000)"
  if [[ -n "$exl3_route_dump" ]]; then
    [[ "$exl3_route_dump" =~ ^/[A-Za-z0-9._/-]+$ ]] ||
      { echo "GLM5_FLASH_EXL3_ROUTE_DUMP must be an absolute directory" >&2; exit 2; }
    [[ "$exl3_route_dump_calls" =~ ^[1-9][0-9]{0,8}$ ]] ||
      { echo "GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS must be a positive call count" >&2; exit 2; }
    [[ "$ranks" != 0 ]] || { echo "GLM5_FLASH_EXL3_ROUTE_DUMP records Spark expert calls; SPARK_COUNT=0 runs none" >&2; exit 2; }
    spark_worker_env+=" -v $exl3_route_dump:$exl3_route_dump -e CUTEAFD_EXL3_ROUTE_DUMP=$exl3_route_dump/routes"
    spark_worker_env+=" -e CUTEAFD_EXL3_ROUTE_DUMP_CALLS=$exl3_route_dump_calls"
  fi
  # GLM5_FLASH_KDA_STATE: the KDA recurrent state, f32 (default) or bf16: half the state and
  # prefix-mark bytes, computed in FP32 and rounded after every decode/verify/commit row and at
  # each chunked-prefill window end (bf16-tile: after every 16-row prefill tile). It runs the
  # BF16 or single-copy FP8 KDA projections on one GPU (no head split).
  kda_state="$(get GLM5_FLASH_KDA_STATE f32)"
  case "$kda_state" in
    ""|f32) ;;
    bf16|bf16-tile)
      if [[ $head_split != 0 ]]; then
        echo "GLM5_FLASH_KDA_STATE=$kda_state runs on one GPU, without a head split" >&2
        exit 2
      fi
      family_args+=(--kda-state "$kda_state") ;;
    *) echo "GLM5_FLASH_KDA_STATE must be f32, bf16 or bf16-tile" >&2; exit 2 ;;
  esac
  # GLM5_FLASH_EXL3_SCHEDULE: the Spark EXL3 decode schedule, default or gb10. gb10 runs the
  # m1-gb10/m80-gb10 TP4 exports: the same products and sums (the same bits), with the weight
  # words staged evict-first in L2, and at m80 64x128 tiles at two CTAs per SM.
  exl3_schedule="$(get GLM5_FLASH_EXL3_SCHEDULE default)"
  case "$exl3_schedule" in
    default) ;;
    gb10)
      [[ "$ranks" != 0 ]] || { echo "GLM5_FLASH_EXL3_SCHEDULE=gb10 is a Spark expert schedule; SPARK_COUNT=0 runs none" >&2; exit 2; }
      spark_worker_args+=" --exl3-schedule gb10" ;;
    *) echo "GLM5_FLASH_EXL3_SCHEDULE must be default or gb10" >&2; exit 2 ;;
  esac
  # GLM5_FLASH_PREFIX_MARKS: where prefix-cache snapshots keep their KDA state marks: unset or
  # arena (two staging marks with host retention, legacy counts with host off) or pool (units
  # of the KV pool itself, unit 0 reserved; no separate arena). Both use the shared host default.
  prefix_marks="$(get GLM5_FLASH_PREFIX_MARKS)"
  case "$prefix_marks" in
    "") ;;
    arena|pool) family_args+=(--prefix-marks "$prefix_marks") ;;
    *) echo "GLM5_FLASH_PREFIX_MARKS must be arena or pool" >&2; exit 2 ;;
  esac
  # Replay ownership is resolved alongside expert admission in Rust.
fi
# INSTANCE names a launch that runs beside others on disjoint hardware
# (`cuteafd bench smoke` sets it): its coordinator container is
# cuteafd-coordinator-INSTANCE; empty keeps the one cuteafd-coordinator.
# Local-expert argv follows deployment admission, not the physical Spark count.
# Match persistent connections owned by the selected family's transport, not
# the Spark world size. Forward the resolved lane policy to the coordinator.
lane_env_args=()
case "$family" in
  deepseek_v4)
    [[ -z "$(get PREFILL_SPAN_ROWS)" ]] || lane_env_args+=(-e "CUTEAFD_PREFILL_SPAN_ROWS=$(get PREFILL_SPAN_ROWS)")
    ;;
  glm5|glm5_flash|glm54|qwen4|qwen4_moe|qwen3_5|kimi_k3|step5|muse_spark|mimo_v2|minimax_m3|inkling2|inkling2_mini|hy4_flash|hy4|ernie55_flash|lfm3|muse_glimmer|ergo|ling33|nemochonk) ;;
  *) echo "missing worker endpoint geometry for $family" >&2; exit 2 ;;
esac
if [[ -n "$expert_input" && "$expert_input" != fp8 && "$ranks" == 0 ]]; then
  echo "EXPERT_INPUT=$expert_input requires Spark experts" >&2
  exit 2
fi
# Resolve the count and cold placement before starting or removing containers.
# Media off still requires the shared expert and memory admission.
vision_peers=()
encoder_ranks=()
encoder_hash=""
encoder_max_tokens=4096
encoder_port=$((port + 1))
audio_encoder_port=$((port + 2))
audio_encoder_ranks=()
audio_peers=()
audio_encoder_hash=""
  plan_pool="$(get POOL_TOKENS auto)"; [[ "$plan_pool" != auto ]] || plan_pool=0
  plan_cap="$profile_cap"
  if [[ "$family" == qwen4 ]] && ((!dry_run_total_capacity)) && [[ -z "$dry_run_card_memory_sample_abs" ]]; then
    total_mib="$(nvidia-smi --id="$gpu" --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' ')"
    free_mib="$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d ' ')"
    if ((restart)); then
      own_pids="$(docker top "$coordinator_name" -eo pid 2>/dev/null | python3 -c 'import sys; print(" ".join(x.strip() for x in sys.stdin if x.strip().isdigit()))' || true)"
      if [[ -n "$own_pids" ]]; then
        own_mib="$(nvidia-smi --id="$gpu" --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits \
          | python3 -c 'import csv,sys;p=set(sys.argv[1].split());print(sum(int(r[1].strip()) for r in csv.reader(sys.stdin) if len(r)==2 and r[0].strip() in p and r[1].strip().isdigit()))' "$own_pids")"
        free_mib=$((free_mib + own_mib))
      fi
    fi
    # Occupancy stays wholly NVML-derived, including our restart PID credit.
    # Subtract that explicit used-memory term from the CUDA/logical capacity.
    plan_cap="$(python3 -c 'import sys;f,t,b=map(int,sys.argv[1:]);print(max(1,b-(t-f)*2**20))' "$free_mib" "$total_mib" "$profile_cap")"
  fi
  mapped_scale_preload_gib="$(get MAPPED_SCALE_PRELOAD_GIB auto)"
  [[ "$mapped_scale_preload_gib" == auto || "$mapped_scale_preload_gib" =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)$ ]] ||
    release_die "MAPPED_SCALE_PRELOAD_GIB must be auto or a non-negative number ($mapped_scale_preload_gib)"
  plan_draft_args=(--draft-context-window "$draft_context_window" --concurrency "$effective_concurrency" --mapped-scale-preload-gib "$mapped_scale_preload_gib")
  if [[ ( "$family" == glm5 || "$family" == mimo_v2 || "$family" == kimi_k3 || "$family" == glm5_flash || "$family" == muse_spark || "$family" == muse_glimmer || "$family" == hy4_flash || "$family" == hy4 || "$family" == ernie55_flash ) && "$tp2_dflash" != auto ]]; then
    plan_draft_args+=(--tp2-dflash "$tp2_dflash_bool")
  fi
  [[ -z "$decode_lanes" ]] || plan_draft_args+=(--decode-lanes "$decode_lanes")
  [[ -z "$decode_rows" ]] || plan_draft_args+=(--decode-rows "$decode_rows")
  if [[ -n "${draft_length:-}" ]] && [[ ( -n "$decode_rows" && "$decode_rows" != auto ) || "$family" == muse_glimmer ]]; then
    plan_draft_args+=(--draft-length "$draft_length")
  fi
  plan_draft_args+=("${attention_precision_args[@]}")
  if [[ "$family:$speculator" == qwen3_5:dspark || "$family:$speculator" == ergo:dspark || "$family:$speculator" == ling33:dspark ]] || [[ ( "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 ) && $draft_model_args -gt 0 ]]; then
    plan_draft_args+=(--drafter-snapshot "$draft_snapshot")
  fi
  if [[ "$family" == kimi_k3 && ( "$speculator" == dflash2 || "$speculator" == dspark ) ]]; then
    plan_draft_args+=(--drafter-snapshot "$draft_snapshot")
  fi
  if [[ "$family:$speculator" == muse_spark:dflash2 || "$family:$speculator" == muse_glimmer:dflash2 || "$family:$speculator" == inkling2_mini:dflash2 || "$family:$speculator" == lfm3:dflash2 ]]; then
    plan_draft_args+=(--drafter-snapshot "$draft_snapshot")
    [[ "$family" != lfm3 || -z "$(get DRAFT_KV_CACHE)" ]] || plan_draft_args+=(--draft-kv-cache "$lfm3_draft_kv")
  fi
  if [[ "$family:$speculator" == qwen4_moe:dflash2 ]]; then
    plan_draft_args+=(--drafter-snapshot "$draft_snapshot")
  fi
  if [[ "$family:$speculator" == qwen4_moe:dflash2 || "$family:$speculator" == qwen4_moe:auto ]]; then
    plan_draft_args+=(--draft-kv-cache "$qwen4_draft_kv")
  fi
  # Read the effective serve argv, including family modes that enable auto.
  plan_host_cache=0
  for ((i=0; i<${#family_args[@]}; i++)); do
    [[ "${family_args[i]}" != --host-cache-bytes ]] || plan_host_cache="${family_args[i+1]}"
    [[ "${family_args[i]}" != --kv-tier ]] || plan_draft_args+=(--kv-tier "${family_args[i+1]}")
    [[ "${family_args[i]}" != --media-cache-bytes ]] || plan_draft_args+=(--media-cache-bytes "${family_args[i+1]}")
    if [[ ( "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 || "$family" == kimi_k3 ) && ( "${family_args[i]}" == --draft-fp8 || "${family_args[i]}" == --draft-linear ) ]] ||
       [[ ( "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 ) && ( "${family_args[i]}" == --draft-context-slots || "${family_args[i]}" == --draft-sequences ) ]]; then
      plan_draft_args+=("${family_args[i]}" "${family_args[i+1]}")
    fi
  done
  plan_draft_args+=(--host-cache-bytes "$plan_host_cache" "${prefix_draft_args[@]}")
  if [[ "$family" != ernie55_flash ]]; then
    case "$(get EXPERT_USAGE on)" in
      on) plan_draft_args+=(--expert-usage) ;;
      off) plan_draft_args+=(--expert-usage=false) ;;
    esac
  fi
  if [[ ( "$family" == qwen4 || "$family" == qwen4_moe ) && -n "$(get SPECULATOR_DEPTH)" ]]; then
    plan_draft_args+=(--native-mtp-layers "$(get SPECULATOR_DEPTH)")
  fi
  if [[ "$family" == qwen3_5 ]]; then
    plan_draft_args+=(--gqa-kv-cache "$dense_qwen_kv_cache" --draft-kv-cache "$dense_qwen_draft_kv" --prefill-rows 4096
      --prefix-cache-entries "$effective_prefix_entries")
  fi
  if [[ "$family" == mimo_v2 ]]; then
    plan_draft_args+=(--gqa-kv-cache "$mimo_kv" --swa-kv-cache "$mimo_swa_kv")
    plan_draft_args+=(--prefix-cache-entries "$effective_prefix_entries")
    plan_draft_args+=(--expert-input "${expert_input:-fp8}")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "${local_layers:-}" ]] || plan_draft_args+=(--rtx-expert-layers "$local_layers")
    [[ -z "$(get DRAFT_CONTEXT_SLOTS)" ]] || plan_draft_args+=(--draft-context-slots "$(get DRAFT_CONTEXT_SLOTS)")
    [[ -z "$(get DRAFT_SEQUENCES)" ]] || plan_draft_args+=(--draft-sequences "$(get DRAFT_SEQUENCES)")
  fi
  # Rust resolves recurrent storage and prefix defaults from the same concurrency.
  if [[ "$family" == glm5_flash ]]; then
    plan_draft_args+=(--embedding-placement "$embedding")
    plan_draft_args+=(--prefix-cache-entries "$effective_prefix_entries")
    # The plan resolves VISION=auto as serve-glmf would serve it: with the template source serving
    # gets, vision stays on; without one, a checkpoint template that cannot mark images plans text.
    [[ -z "$chat_template_from" || "$vision" == off ]] || plan_draft_args+=(--chat-template-from "$chat_template_from")
  fi
  if [[ "$family" == glm5_flash ]]; then
    case "$fp8_head" in on) plan_head=true ;; off) plan_head=false ;; auto|packed) plan_head="$fp8_head" ;; esac
    plan_draft_args+=(--kda-fp8 "$kda_fp8" --kda-state "${kda_state:-f32}" --fp8-head "$plan_head")
    [[ "${target_head:-auto}" == auto || -z "${target_head:-}" ]] || plan_draft_args+=(--target-head "$target_head")
    # Draft-head arithmetic borrows the same target weight, not a second resident head.
    plan_draft_args+=(--draft-head exact)
  fi
  # GLM 5.3 Flash: the server's prefix-mark store, so the plan reserves an arena only when serve-glmf allocates one.
  [[ "$family" != glm5_flash || -z "${prefix_marks:-}" ]] || plan_draft_args+=(--prefix-marks "$prefix_marks")
  if [[ "$family" == kimi_k3 ]]; then
    plan_draft_args+=(--mla-kv-cache "$kv_cache")
    if [[ "$speculator" == dflash2 || "$speculator" == dspark ]]; then
      plan_draft_args+=(--draft-kv-cache "$kimi_draft_kv")
    fi
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
  fi
  [[ -z "$(get SPARK_PREFILL_REPLY_FORMAT)" ]] || plan_draft_args+=(--spark-prefill-reply-format "$(get SPARK_PREFILL_REPLY_FORMAT)")
  [[ -z "$(get SPARK_DECODE_REPLY_FORMAT)" ]] || plan_draft_args+=(--spark-decode-reply-format "$(get SPARK_DECODE_REPLY_FORMAT)")
  [[ -z "$(get SPARK_REPLY_TRANSFORM)" ]] || plan_draft_args+=(--spark-reply-transform "$(get SPARK_REPLY_TRANSFORM)")
  if [[ "$family" == inkling2 || "$family" == inkling2_mini ]]; then
    plan_draft_args+=(--gqa-kv-cache "$inkling_kv")
    [[ -z "$(get SWA_KV_CACHE)" ]] || plan_draft_args+=(--swa-kv-cache "$inkling_swa_kv")
    if [[ "$speculator" == dspark || "$speculator" == dflash2 ]]; then plan_draft_args+=(--draft-kv-cache "$inkling_draft_kv"); fi
  fi
  if [[ "$family" == hy4_flash || "$family" == hy4 ]]; then
    plan_draft_args+=(--mla-kv-cache "$hy4_kv")
    [[ "$family" != hy4_flash || -z "$(get SWA_KV_CACHE)" ]] || plan_draft_args+=(--swa-kv-cache "$hy4_swa_kv")
    if [[ "$family" == hy4_flash ]]; then
      [[ "${hy4f_engram_placement:-auto}" == auto ]] || plan_draft_args+=(--engram-placement "$hy4f_engram_placement")
      [[ "${hy4f_engram_warm:-off}" != on ]] || plan_draft_args+=(--engram-warm)
      plan_draft_args+=(${engram_args[@]+"${engram_args[@]}"})
    fi
  fi
  if [[ "$family" == minimax_m3 || "$family" == inkling2 || "$family" == inkling2_mini || "$family" == hy4_flash || "$family" == hy4 ]]; then
    plan_draft_args+=(--prefix-cache-entries "$effective_prefix_entries")
    [[ "$family" != minimax_m3 ]] || plan_draft_args+=(--gqa-kv-cache "$minimax_kv" --draft-kv-cache "$minimax_draft_kv")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
  fi
  if [[ "$family" == ernie55_flash ]]; then
    plan_draft_args+=(--mla-kv-cache "$ernie_kv" --draft-kv-cache "$ernie_draft_kv"
      --prefix-cache-entries "$effective_prefix_entries")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    [[ -z "$(get PREFILL_SPAN_ROWS)" ]] || plan_draft_args+=(--prefill-span-rows "$(get PREFILL_SPAN_ROWS)")
  fi
  if [[ "$family" == lfm3 || "$family" == muse_glimmer ]]; then
    plan_draft_args+=(--gqa-kv-cache "$dense_gqa_kv" --swa-kv-cache "$dense_swa_kv"
      --prefix-cache-entries "$effective_prefix_entries")
    [[ "$family:$speculator" != muse_glimmer:dflash2 ]] || plan_draft_args+=(--draft-kv-cache "$muse_draft_kv")
    [[ "$family:$speculator" != muse_glimmer:dflash2 || -z "${draft_block:-}" || "$draft_block" == auto ]] ||
      plan_draft_args+=(--draft-block "$draft_block")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
  fi
  if [[ "$family" == nemochonk ]]; then
    if [[ "$speculator" == off ]]; then
      plan_draft_args+=(--native-mtp-layers 0)
    elif [[ "$speculator" == mtp ]]; then
      plan_draft_args+=(--native-mtp-layers "$(get SPECULATOR_DEPTH "$mtp_depth")")
    elif [[ -n "$(get SPECULATOR_DEPTH)" ]]; then
      plan_draft_args+=(--native-mtp-layers "$(get SPECULATOR_DEPTH)")
    fi
    plan_draft_args+=(--gqa-kv-cache "$nemochonk_kv" --draft-kv-cache "$nemochonk_draft_kv" --prefix-cache-entries "$effective_prefix_entries")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
  fi
  if [[ "$family" == ergo ]]; then
    plan_draft_args+=(--gqa-kv-cache "$ergo_kv" --swa-kv-cache "$ergo_swa_kv"
      --prefix-cache-entries "$effective_prefix_entries")
    # The server's and the workers' own keys that change memory or the Spark backend.
    for pair in ERGO_SPARK_EXL3:--ergo-spark-exl3 ERGO_EXPERT_INPUT:--ergo-expert-input ERGO_EXPERT_ACTIVATIONS:--ergo-expert-activations; do
      [[ -z "$(get "${pair%%:*}")" ]] || plan_draft_args+=("${pair#*:}" "$(get "${pair%%:*}")")
    done
    [[ "$speculator" != dspark ]] || plan_draft_args+=(--draft-kv-cache "$ergo_draft_kv")
    [[ -z "${cfg_file[EMBEDDING]:-}" ]] || plan_draft_args+=(--embedding-placement "$embedding")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    [[ -z "$(get PREFILL_SPAN_ROWS)" ]] || plan_draft_args+=(--prefill-span-rows "$(get PREFILL_SPAN_ROWS)")
  fi
  if [[ "$family" == muse_spark ]]; then
    plan_draft_args+=(--gqa-kv-cache "$muse_kv_cache")
    [[ -z "$(get SWA_KV_CACHE)" ]] || plan_draft_args+=(--swa-kv-cache "$muse_swa_kv")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    # The serve command's partial-reply overrides and drafter rings, so plan == serve admission.
    [[ -z "$(get EXPERT_PARTIAL_BF16_MAX_ROWS)" ]] || plan_draft_args+=(--expert-partial-bf16-max-rows "$(get EXPERT_PARTIAL_BF16_MAX_ROWS)")
    [[ "$speculator" != dflash2 ]] || plan_draft_args+=(--draft-kv-cache "$muse_draft_kv")
  fi
  if [[ "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 || "$family" == mimo_v2 ]]; then
    if [[ "$checkpoint_family" != mistral_large4 ]]; then
      plan_draft_args+=(--draft-kv-cache "$draft_kv_cache")
    fi
  fi
  [[ "$family" != glm5 && "$family" != glm5_flash && "$family" != glm54 ]] || plan_draft_args+=(--mla-kv-cache "$glm_mla_kv")
  [[ "$family" != ling33 ]] || plan_draft_args+=(--mla-kv-cache "$ling_kv")
  [[ "$family:$speculator" != ling33:dspark ]] || plan_draft_args+=(--draft-kv-cache "$ling_draft_kv")
  if [[ "$family" == glm54 || "$family" == ling33 ]]; then
    plan_draft_args+=(--prefix-cache-entries "$effective_prefix_entries")
  fi
  if [[ "$family" == glm5 || "$family" == glm54 || "$family" == ling33 ]]; then
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    [[ -z "$(get PREFILL_SPAN_ROWS)" ]] || plan_draft_args+=(--prefill-span-rows "$(get PREFILL_SPAN_ROWS)")
  fi
  if [[ "$family" == qwen4 || "$family" == qwen4_moe ]]; then
    if [[ "$family" == qwen4_moe ]]; then plan_draft_args+=(--embedding-placement "$embedding"); fi
    [[ -z "$prefill_packing" ]] || plan_draft_args+=(--prefill-packing "$prefill_packing")
    [[ "${qwen4_engram_placement:-auto}" == auto ]] || plan_draft_args+=(--engram-placement "$qwen4_engram_placement")
    [[ "${qwen4_engram_warm:-off}" != on ]] || plan_draft_args+=(--engram-warm)
  fi
  if [[ "$family" == qwen4 ]]; then
    plan_draft_args+=(--gqa-kv-cache "$kv_cache")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    for key in FP8_DECODE:--fp8-decode FP8_HEAD:--mtp-fp8-head; do
      case "$(get "QWEN_${key%%:*}")" in
        on) plan_draft_args+=("${key#*:}" true) ;;
        off) plan_draft_args+=("${key#*:}" false) ;;
      esac
    done
    [[ "$(get RTX_EXPERT_LAYERS auto)" == auto ]] || plan_draft_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)")
  fi
  if [[ "$family" == qwen4_moe ]]; then
    plan_draft_args+=(--gqa-kv-cache "$kv_cache" --prefix-cache-entries "$effective_prefix_entries")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    [[ "$(get RTX_EXPERT_LAYERS auto)" == auto ]] || plan_draft_args+=(--rtx-expert-layers "$(get RTX_EXPERT_LAYERS auto)")
  fi
  count_args=(--available-sparks "$available_sparks")
  if ((count_explicit)) || [[ "$backend" == local ]]; then count_args+=(--spark-ranks "$ranks"); fi
  # The plan charges the drafter this launch actually serves (SPECULATOR=off charges none).
  count_args+=(--speculator "$speculator")
  if [[ "$family" == glm5_flash ]]; then
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_SPAN_ROWS)" ]] || plan_draft_args+=(--prefill-span-rows "$(get PREFILL_SPAN_ROWS)")
  fi
  if [[ "$family" == deepseek_v4 ]]; then
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
  fi
  if [[ "$family" == step5 || "$family" == mimo_v2 ]]; then
    [[ -z "$(get PREFILL_WAVES)" ]] || plan_draft_args+=(--prefill-waves "$(get PREFILL_WAVES)")
  fi
  if [[ "$family" == step5 ]]; then
    [[ -z "$(get PREFILL_ROWS)" ]] || plan_draft_args+=(--prefill-rows "$(get PREFILL_ROWS)")
  fi
  if [[ "$family" == step5 ]]; then
    plan_mtp_depth=0
    [[ "$speculator" != mtp ]] || plan_mtp_depth="$(get SPECULATOR_DEPTH "$mtp_depth")"
    plan_draft_args+=(--native-mtp-layers "$plan_mtp_depth" --gqa-kv-cache "$step5_kv_cache")
    # Sliding-window layers store the GQA format today; the plan checks the same pair.
    [[ -z "$(get SWA_KV_CACHE)" ]] || plan_draft_args+=(--swa-kv-cache "$step5_swa_kv")
  fi
  plan_draft_args+=(--decode-graphs "$decode_graphs" --max-context-tokens "$(get MAX_CONTEXT_TOKENS auto)")
  [[ -z "$decode_graph_buckets" ]] || plan_draft_args+=(--decode-graph-buckets "$decode_graph_buckets")
  for pair in 'CONCURRENCY:--concurrency' 'PREFIX_CACHE_ENTRIES:--prefix-cache-entries' \
    'PREFIX_CACHE_MARK_MIB:--prefix-cache-mark-mib' 'PREFILL_BATCH_TOKENS:--prefill-rows' \
    'RTX_EXPERT_LAYERS:--rtx-expert-layers'; do
    key_name="${pair%%:*}"; flag="${pair#*:}"
    [[ "$key_name" != PREFILL_BATCH_TOKENS || ( "$family" != mimo_v2 && "$family" != glm5 ) ]] || continue
    value="$(get "$key_name")"
    if [[ -n "$value" && "$value" != auto && " ${plan_draft_args[*]} " != *" $flag "* ]]; then
      plan_draft_args+=("$flag" "$value")
    fi
  done
  release_reject_unused_keys "$family" $(_family_allowed_keys "$family" "$detected_family")
  shared_module_loading_args
  shared_deployment_args "$family" "${coordinator_uuids[@]}"
  deployment_args=()
  deployment_peers=()
  for ((rank = 0; rank < available_sparks; rank++)); do
    deployment_peers+=("$(get "SPARK_${rank}_LANE_A"):$port")
  done
  ((${#deployment_peers[@]} == 0)) || deployment_args+=(--deployment-peers "$(IFS=,; printf '%s' "${deployment_peers[*]}")")
  restart_stopped=""
  previous_csv=""
  # Check the checkpoint and part syntax without probing worker memory.
  if ((restart)) && [[ "$fitq_prefill$fitq_decode" == *int8* || "$fitq_prefill$fitq_decode" == *:* ]]; then release_kv_record_check "${exl3_request[@]}"; fi
  restart_generic_services() {
    if ((configured_ranks > 0)); then
      # Capture the previous coordinator's workers BEFORE removing the
      # container so switching to local experts or a 0-selected-rank plan can still discover
      # and stop this instance's old Spark workers without touching another instance.
      previous_csv="$(previous_worker_endpoints)"
    fi
    if ((RELEASE_MANAGED_LEASE)); then
      release_stop_local_container "$coordinator_name" ||
        release_die "$coordinator_name belongs to another managed PeerSwarm lease; use a distinct INSTANCE"
      release_stop_leased_coordinator_leftovers "$coordinator_name" "$generic_gpu_csv" "${instance:-default}" || true
    else
      _c_lease="$(release_container_peerswarm_lease_desc "$coordinator_name")"
      if [[ -n "$_c_lease" ]]; then
        release_die "$coordinator_name is owned by a PeerSwarm lease ($_c_lease); use a distinct INSTANCE or stop it under its lease (or if the ticket is gone, acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE)"
      fi
      # In order, before the plan: a server saves its experts' use when it ends, and the plan reads that.
      release_stop_local_container "$coordinator_name" || true
    fi
    for ((rank = 0; rank < ranks; rank++)); do
      host="$(get "SPARK_${rank}_HOST")"
      if ((RELEASE_MANAGED_LEASE)); then
        if release_host_allowed_by_lease "$host"; then
          if release_host_shared_seed_lease "$host"; then
            release_stop_remote_containers "$host" "cuteafd-spark-expert-$host-$port" "cuteafd-phase0-tcp-expertd-$host-$port"
          else
            release_stop_remote_leased_workers "$host" "${instance:-default}"
          fi
        fi
      else
        release_stop_remote_containers "$host" "cuteafd-spark-expert-$host-$port" "cuteafd-phase0-tcp-expertd-$host-$port"
      fi
    done
    if [[ -n "$previous_csv" ]] && { ((!RELEASE_MANAGED_LEASE)) || ((${#RELEASE_LEASE_SPARKS[@]} > 0)); }; then
      IFS=, read -r -a previous_peers <<<"$previous_csv"
      for ((rank = 0; rank < configured_ranks; rank++)); do
        host="$(get "SPARK_${rank}_HOST")"; lane="$(get "SPARK_${rank}_LANE_A")"
        if ((RELEASE_MANAGED_LEASE)) && ! release_host_in_leased_sparks "$host"; then continue; fi
        for peer in "${previous_peers[@]}"; do
          old_port="${peer##*:}"
          if [[ "${peer%:*}" == "$lane" && "$old_port" =~ ^[0-9]+$ ]] && ! { ((rank < ranks)) && [[ "$old_port" == "$port" ]]; }; then
            release_stop_remote_containers "$host" "cuteafd-spark-expert-$host-$old_port" "cuteafd-phase0-tcp-expertd-$host-$old_port"
          fi
        done
      done
    fi
    restart_stopped=1
  }
  sample_generic_spark_memory() {
    spark_memory_samples=""
    if ((dry_run == 0 && ranks > 0)) && [[ "$backend" != local && ( -z "$(get SPARK_MEMORY_CAP)" || "$family" == ernie55_flash ) ]]; then
      sample_hosts=()
      for ((rank = 0; rank < ranks; rank++)); do sample_hosts+=("$(get "SPARK_${rank}_HOST")"); done
      spark_memory_samples="$(release_spark_memory_samples "${sample_hosts[@]}")" || exit 1
      deployment_args+=(--spark-memory-samples "$spark_memory_samples")
      family_args+=(--spark-memory-samples "$spark_memory_samples")
    fi
  }
  # Only the deployment plan sees the selected MC view, dense programs and
  # actual expert layout. Check those before stopping a working deployment (#912).
  check_restart_layout=0
  if ((restart && !dry_run)) && [[ "$family" == glm5_flash || "$family" == qwen4_moe ]] && [[ "$fitq_prefill" == *int8* ]]; then
    check_restart_layout=1
  else
    if ((restart && !dry_run)); then restart_generic_services; fi
    sample_generic_spark_memory
  fi
  [[ -z "$(get KV_POOL_SIZE)" ]] || deployment_args+=(--kv-pool-size "$(get KV_POOL_SIZE)")
  [[ -z "$(get KV_DECODE_RESERVE_CHUNK)" ]] || deployment_args+=(--kv-decode-reserve-chunk "$(get KV_DECODE_RESERVE_CHUNK)")
  # Only unresolved settings enter the config channel. Every other serving
  # choice is already represented by the composed argv above.
  plan_config_dir="$(cuteafd_cache_root)/run-config"
  mkdir -p "$plan_config_dir"
  plan_config_text="$(for key in MODEL_ID MODEL_REVISION SPECULATOR_MODEL_ID SPECULATOR_MODEL_REVISION \
      GLM5_FLASH_INDEX_CACHE GLM5_FLASH_REPLAY_RECORDS GLM5_FLASH_DRAFT_LINEAR SPECULATOR_FP8 \
      SPECULATOR_DEPTH TP2_DFLASH TP2_DSPARK_EXPERTS; do
      value="$(get "$key")"
      [[ -z "$value" ]] || printf '%s=%s\n' "$key" "$value"
    done
    for ((rank = 0; rank < available_sparks; rank++)); do
      printf '%s=%s\n' "SPARK_${rank}_HOST" "$(get "SPARK_${rank}_HOST")"
    done
    # ML4's mtp_dspark ring is an MLA drafter: the plan resolves its DRAFT_KV_CACHE here.
    if [[ "$checkpoint_family" == mistral_large4 ]]; then
      printf 'DRAFT_KV_CACHE=%s\n' "$draft_kv_cache"
    fi
    [[ "$family" != deepseek_v4 ]] || printf 'TP2_DSPARK_EXPERTS=%s\n' "$TP2_DSPARK_EXPERTS")"
  plan_config="$plan_config_dir/plan-$(printf '%s\n' "$plan_config_text" | sha256sum | cut -c1-16).config"
  printf '%s\n' "$plan_config_text" >"$plan_config.tmp.$$" && mv "$plan_config.tmp.$$" "$plan_config"
  count_args+=(--config /run/cuteafd-plan.config)
  plan_config_mounts=(-v "$plan_config:/run/cuteafd-plan.config:ro")
  if [[ -n "$dry_run_card_memory_sample_abs" ]]; then
    sample_card_totals=()
    for uuid in "${coordinator_uuids[@]}"; do
      if [[ "$uuid" == "$RELEASE_COORDINATOR_GPU_UUID" ]]; then
        sample_card_totals+=("$profile_bytes")
      else
        card_total="$(release_cuda_total_bytes "$uuid")" || release_die "cannot query coordinator CUDA capacity"
        sample_card_totals+=("$card_total")
      fi
    done
    plan_config_mounts+=(-v "$dry_run_card_memory_sample_abs:/run/cuteafd-card-memory-sample:ro")
    count_args+=(--card-memory-sample /run/cuteafd-card-memory-sample --card-memory-sample-label "$dry_run_card_memory_sample"
      --card-memory-sample-total-bytes "$(IFS=,; echo "${sample_card_totals[*]}")")
  fi
  # Keep checkpoint paths unchanged inside the full namespace mount. The plan
  # admits under the same instrumentation the server will launch with, so a
  # profiled run (e.g. PROFILE=census) plans what that server actually charges.
  # Only the environment switches are forwarded: the plan writes no reports, so
  # it neither needs nor creates PROFILE_DIR (shared_profile_args owns that, and
  # it still runs after the Spark profile validation below).
  shared_graph_reserve_args
  plan_profile_env+=("${ring_profile_env[@]}")
  release_profile_docker_args "$(get PROFILE)" "$(get PROFILE_DIR)" "$(hostname -s)" "$(get PROFILE_SPARK)"
  plan_profile_mount=0
  for arg in ${RELEASE_PROFILE_ARGS[@]+"${RELEASE_PROFILE_ARGS[@]}"}; do
    if ((plan_profile_mount)); then plan_profile_mount=0; continue; fi
    [[ "$arg" != -v ]] || { plan_profile_mount=1; continue; }
    plan_profile_env+=("$arg")
  done
  if [[ "$family" == lfm3 ]]; then
    # Keep the CPU planner's peer-hook selection aligned with the coordinator.
    while IFS= read -r key; do
      case "$key" in
        CUTEAFD_DIAG_PEER_WAIT|CUTEAFD_DIAG_FAULT_DROP_PEER_PUSH)
          plan_profile_env+=(-e "$key=${!key}")
          ;;
      esac
    done < <(compgen -e CUTEAFD_DIAG_)
  fi
  nest_snapshots_available "$snapshot" ${draft_snapshot:+"$draft_snapshot"}
  generic_cap_args=(--gpu-memory-cap "$plan_cap")
  if [[ -n "$dry_run_card_memory_sample_abs" && -z "$coordinator_budget" ]]; then
    generic_cap_args=()
  fi
  saved_use_plan_args "$expert_swap_boundary" "${instance:-default}"
  deployment_plan() {
    docker run --rm --network none ${plan_profile_env[@]+"${plan_profile_env[@]}"} "${lane_env_args[@]}" -e "HF_HOME=$container_hf_home" "${generic_worker_mounts[@]}" "${chat_template_mounts[@]}" "${wip_mount_args[@]}" "${plan_config_mounts[@]}" ${saved_use_mounts[@]+"${saved_use_mounts[@]}"} "${lfm3_mount_args[@]}" \
      "$coordinator_image" cuteafd plan "$snapshot" --fp8-prefill "$(get FP8_PREFILL auto)" --attention-placement "$attention_placement" --vision "$vision" --audio "$audio" --deployment "${readiness_args[@]}" \
      "${deployment_args[@]}" "${count_args[@]}" "${exl3_plan_args[@]}" "${core_view_args[@]}" "${fitq2_native_non128_args[@]}" "${expert_swap_boundary_args[@]}" "${plan_memory_args[@]}" \
      --checkpoint-model-id "$model" --rtx "$plan_rtx" ${generic_cap_args[@]+"${generic_cap_args[@]}"} --pool-tokens "$plan_pool" --vision-replicas "$vision_replicas" "${plan_draft_args[@]}"
  }
  if ((check_restart_layout)); then
    # The old coordinator still holds host memory. Neither fits nor the exit
    # status determines admission here. Read only program refusals, including
    # errors emitted before the planner can produce a deployment report.
    preflight_err="$(mktemp "$plan_config_dir/int8-check-XXXXXX")"
    preflight_json="$(deployment_plan 2>"$preflight_err")" || :
    preflight_hints="$(jq -r '.report.hints[]? | if type == "object" then .what else . end' \
      <<<"$preflight_json" 2>/dev/null || :)"
    preflight_stderr="$(<"$preflight_err")"
    rm -f "$preflight_err"
    [[ -z "$preflight_stderr" ]] || printf '%s\n' "$preflight_stderr" >&2
    if refusal="$(grep -F -e 'EXL3_PREFILL=int8 needs int8 prefill programs' \
        -e 'needs an int8 dense core' \
        -e 'MUL1 dense INT8 prefill requires CORE_VIEW=' -e 'the dense trellis package has no MUL1 A8 prefill programs' \
        -e 'int8 prefill needs this export' -e 'only some of the INT8 prefill programs' \
        -e 'MUL1 int8 prefill runs programs of the form' -e 'export activations differ from routed prefill int8' \
        <<<"$preflight_hints"$'\n'"$preflight_stderr")"; then
      release_die "$refusal; nothing was stopped"
    fi
    restart_generic_services
    # The old server may have saved its first use only now.
    saved_use_plan_args "$expert_swap_boundary" "${instance:-default}"
    # Admission still uses fresh samples after the old workers release memory.
    sample_generic_spark_memory
  fi
  plan_json="$(deployment_plan)"
  release_validate_deployment "$plan_json" "$checkpoint_family" ||
    { [[ -z "${restart_stopped:-}" ]] || echo "old workers were stopped; fix the reported admission constraint before restarting" >&2; exit 1; }
  RELEASE_RECLAIM_ARGS=()
  ((restart == 0)) || release_coordinator_reclaim_args "$coordinator_name"
  release_admit_coordinator_gpus "$(IFS=,; printf '%s' "${coordinator_uuids[*]}")" "$plan_json" \
    ${RELEASE_RECLAIM_ARGS[@]+"${RELEASE_RECLAIM_ARGS[@]}"}
  sidecar_configured_sparks="$ranks"
  if ((count_explicit == 0 && ranks == 0 && configured_ranks > 0)); then
    sidecar_configured_sparks="$configured_ranks"
  fi
  shared_sidecar_args "$family" "$plan_json" "$(IFS=,; printf '%s' "${coordinator_uuids[*]}")" "$sidecar_configured_sparks" "$port" "${spark_memory_samples:-}"
  selected_ranks="$(python3 -c 'import json,sys; print(json.load(sys.stdin)["spark_ranks"])' <<<"$plan_json")"
  if ((count_explicit)) || [[ "$backend" == local ]]; then
    ((selected_ranks <= ranks)) || release_die "planner requested more Spark ranks than configured: $selected_ranks > $ranks"
    [[ "$selected_ranks" == "$ranks" ]] || echo "Spark roles use $selected_ranks of $ranks configured ranks"
  fi
  deployment_peer_csv="$(jq -er '.peers | join(",")' <<<"$plan_json")"
  if [[ "$speculator" != auto ]]; then
    [[ "$(jq -r '.speculator' <<<"$plan_json")" == "$speculator" ]] || release_die "deployment changed resolved speculator"
  fi
  # Media still reads the complete report's capability diagnostics. Launch roles,
  # admission policy and endpoints come from the typed deployment above.
  deployment_json="$plan_json"
  release_deployment_spark_roles "$deployment_json" "$ranks"
  if [[ -n "$sidecar_spark_asr_rank" ]] && [[ " ${spark_worker_ranks[*]} " != *" $sidecar_spark_asr_rank "* ]]; then
    spark_worker_ranks+=("$sidecar_spark_asr_rank")
  fi
  if [[ -n "$sidecar_spark_tts_rank" ]] && [[ " ${spark_worker_ranks[*]} " != *" $sidecar_spark_tts_rank "* ]]; then
    spark_worker_ranks+=("$sidecar_spark_tts_rank")
  fi
  if ((spark_engram_world > 0)) && ! family_supports_engram_peers "$family"; then
    release_die "deployment plan requested Spark Remote Engram roles for $family, but its serve CLI does not accept --engram-peers in this build"
  fi
  if [[ "$family:$speculator" == qwen4:auto || "$family:$speculator" == qwen4_moe:auto ]]; then
    speculator="$(jq -er --arg family "$family" '.speculator | select(. == "mtp" or . == "off" or ($family == "qwen4_moe" and . == "dflash2"))' <<<"$deployment_json")" ||
      release_die "Qwen deployment does not name a resolved speculator"
    if [[ "$speculator" == dflash2 ]]; then
      qwen4_moe_dflash2_args
      nest_snapshots_available "$draft_snapshot"
    fi
    echo "Qwen planner selected SPECULATOR=$speculator (admitted Spark expert world $spark_expert_world)"
  fi
  if [[ "$family:$speculator" == qwen4:mtp || "$family:$speculator" == qwen4_moe:mtp ]]; then
    family_args+=(--mtp "$(jq -er '.resolved_settings.native_mtp_layers.value' <<<"$deployment_json")")
  fi
  if [[ "$family" == nemochonk ]]; then
    if [[ "$speculator" == auto ]]; then
      speculator="$(jq -er '.speculator | select(. == "mtp" or . == "off")' <<<"$deployment_json")" ||
        release_die "NemoChonk deployment does not name a resolved speculator"
      echo "NemoChonk planner selected SPECULATOR=$speculator"
    fi
    nemochonk_mtp_depth="$(jq -er '.resolved_settings.native_mtp_layers.value | select(type == "number" and . >= 0 and . <= 3)' <<<"$deployment_json")" ||
      release_die "NemoChonk deployment does not name resolved native_mtp_layers"
    if [[ "$speculator" == off ]]; then
      [[ "$nemochonk_mtp_depth" == 0 ]] || release_die "NemoChonk deployment resolved SPECULATOR=off with native_mtp_layers=$nemochonk_mtp_depth"
    else
      [[ "$nemochonk_mtp_depth" =~ ^[1-3]$ ]] || release_die "NemoChonk deployment resolved SPECULATOR=$speculator with native_mtp_layers=$nemochonk_mtp_depth"
    fi
    family_args+=(--mtp "$nemochonk_mtp_depth")
  fi
  resolve_exl3_decode "$deployment_json"
  # Without PREFIX_CACHE_MARK_MIB the plan may give prefix marks a part of the pool: serve the budget it priced.
  planned_mark_mib="$(jq -r '.resolved_settings.prefix_cache_mark_mib.value // empty' <<<"$deployment_json")"
  if [[ -n "$planned_mark_mib" && -z "$(get PREFIX_CACHE_MARK_MIB)" ]]; then
    family_args+=(--prefix-cache-mark-mib "$planned_mark_mib")
    echo "PREFIX_CACHE_MARK_MIB=auto -> $planned_mark_mib ($(jq -r '.resolved_settings.prefix_cache_mark_mib.provenance' <<<"$deployment_json"))" >&2
  fi
  weight_budget_args=(--coordinator-weight-budget-gib "$(jq -er '.resolved_settings.coordinator_weight_budget_gib.value' <<<"$deployment_json")")
  if [[ "$family" == ernie55_flash ]]; then
    [[ "$(jq -er '.resolved_settings.mla_kv_cache.value' <<<"$deployment_json")" == "$ernie_kv" ]] ||
      release_die "ERNIE deployment MLA record differs from requested record"
    if [[ "$speculator" == dspark ]]; then
      [[ "$(jq -er '.resolved_settings.draft_kv_cache.value' <<<"$deployment_json")" == "$ernie_draft_kv" ]] ||
        release_die "ERNIE deployment draft record differs from requested record"
    fi
  fi
  if [[ "$family" == kimi_k3 ]]; then
    # Serve stores the records the plan sized, and only those (default fp8 plans name none;
    # SPECULATOR=off sizes no drafter ring and ignores any supported DRAFT_KV_CACHE).
    planned_mla_kv="$(jq -r '.resolved_settings.mla_kv_cache.value // "fp8"' <<<"$deployment_json")"
    [[ "$planned_mla_kv" == "$kv_cache" ]] ||
      release_die "the deployment plan sizes $planned_mla_kv MLA KV records, not MLA_KV_CACHE=$kv_cache"
    if [[ "$speculator" == dflash2 || "$speculator" == dspark ]]; then
      planned_draft_kv="$(jq -r '.resolved_settings.draft_kv_cache.value // "fp8"' <<<"$deployment_json")"
      [[ "$planned_draft_kv" == "$kimi_draft_kv" ]] ||
        release_die "the deployment plan sizes $planned_draft_kv drafter KV records, not DRAFT_KV_CACHE=$kimi_draft_kv"
      draft_args+=(--draft-fp8 "$(jq -er '.resolved_settings.draft_fp8.value | tostring' <<<"$deployment_json")")
    else
      planned_draft_kv="$(jq -r '.resolved_settings.draft_kv_cache.value // ""' <<<"$deployment_json")"
      [[ -z "$planned_draft_kv" ]] ||
        release_die "the deployment plan sizes $planned_draft_kv drafter KV records with SPECULATOR=off"
    fi
  fi
  if [[ "$family" == hy4_flash ]]; then
    planned_mla_kv="$(jq -r '.resolved_settings.mla_kv_cache.value // "i8"' <<<"$deployment_json")"
    [[ "$planned_mla_kv" == "$hy4_kv" ]] ||
      release_die "the deployment plan sizes $planned_mla_kv MLA KV records, not MLA_KV_CACHE=$hy4_kv"
    planned_swa_kv="$(jq -r '.resolved_settings.swa_kv_cache.value // "i8"' <<<"$deployment_json")"
    [[ "$planned_swa_kv" == "$hy4_swa_kv" ]] ||
      release_die "the deployment plan sizes $planned_swa_kv SWA KV records, not SWA_KV_CACHE=$hy4_swa_kv"
  fi
  if [[ "$family:$speculator" == mimo_v2:dflash2 ]]; then
    draft_args+=(--draft-fp8 "$(jq -er '.resolved_settings.draft_fp8.value | tostring' <<<"$deployment_json")")
  fi
  if [[ "$family:$speculator" == mimo_v2:mtp ]]; then
    family_args+=(--mtp "$(jq -er '.resolved_settings.native_mtp_layers.value' <<<"$deployment_json")")
  fi
  if [[ "$family" == glm5_flash ]]; then
    resolved_replay_records="$(jq -er '.replay_records | select(. == "own" or . == "shared")' <<<"$deployment_json")" ||
      release_die "GLM Flash deployment does not name resolved replay records"
    for setting in index_cache draft_linear replay_records; do
      resolved="$(jq -er --arg key "$setting" '.resolved_settings[$key].value' <<<"$deployment_json")"
      case "$setting:$resolved" in index_cache:keys|draft_linear:w8a16|replay_records:own) ;;
        *) family_args+=("--${setting//_/-}" "$resolved") ;; esac
      echo "GLM5_FLASH_${setting^^}=$(jq -r --arg key "$setting" '.resolved_settings[$key].provenance' <<<"$deployment_json") -> $resolved" >&2
    done
  fi
  if [[ "$family" == glm5 || "$family" == glm5_flash || "$family" == glm54 ]]; then
    # Serve stores the record the plan sized, and only that one (an fp8 plan names none).
    planned_mla_kv="$(jq -r '.resolved_settings.mla_kv_cache.value // "fp8"' <<<"$deployment_json")"
    [[ "$planned_mla_kv" == "$glm_mla_kv" ]] ||
      release_die "the deployment plan sizes $planned_mla_kv MLA KV records, not MLA_KV_CACHE=$glm_mla_kv"
    [[ "$planned_mla_kv" == fp8 ]] || family_args+=(--mla-kv-cache "$planned_mla_kv")
  fi
  if [[ "$family" == hy4 || "$family" == ling33 ]]; then
    if [[ "$family" == hy4 ]]; then served_mla_kv="$hy4_kv"; else served_mla_kv="$ling_kv"; fi
    planned_mla_kv="$(jq -r '.resolved_settings.mla_kv_cache.value // "fp8"' <<<"$deployment_json")"
    [[ "$planned_mla_kv" == "$served_mla_kv" ]] ||
      release_die "the deployment plan sizes $planned_mla_kv MLA KV records, not MLA_KV_CACHE=$served_mla_kv"
  fi
  if [[ "$family:$speculator" == ling33:dspark ]]; then
    planned_draft_kv="$(jq -r '.resolved_settings.draft_kv_cache.value // "fp8"' <<<"$deployment_json")"
    [[ "$planned_draft_kv" == "$ling_draft_kv" ]] ||
      release_die "the deployment plan sizes $planned_draft_kv drafter records, not DRAFT_KV_CACHE=$ling_draft_kv"
  fi
  if [[ "$checkpoint_family" == mistral_large4 ]]; then
    planned_draft_kv="$(jq -r '.resolved_settings.draft_kv_cache.value // "fp8"' <<<"$deployment_json")"
    [[ "$planned_draft_kv" == "$served_draft_kv" ]] ||
      release_die "the deployment plan sizes $planned_draft_kv drafter records, not DRAFT_KV_CACHE=$served_draft_kv"
  fi
  if ((spark_expert_world == 0)); then
    case "$family" in
      glm5_flash|mimo_v2|qwen4|qwen4_moe) family_args+=(--local-experts) ;;
    esac
  fi
  plan_json="$(jq -c '.report' <<<"$deployment_json")"
  if [[ "$family" == kimi_k3 && "$tp2_dflash" == auto ]]; then
    tp2_dflash_bool="$(jq -er '.tp2_dflash | if . == true then "true" elif . == false then "false" else error("missing drafter choice") end' <<<"$plan_json")"
    family_args+=(--tp2-dflash "$tp2_dflash_bool")
    echo "$family planner selected TP2_DFLASH=$tp2_dflash_bool"
  fi
  release_prefill_shape "$deployment_json" "$family"
  resolved_decode_lanes="$(jq -er '.decode_lanes | select(. == 1 or . == 2)' <<<"$deployment_json")" ||
    release_die "deployment does not name a supported decode lane count"
  if [[ -n "$decode_lanes" ]]; then
    case "$family" in
      deepseek_v41|mimo_v2) family_args+=(--decode-lanes "$resolved_decode_lanes") ;;
    esac
  fi
  resolved_decode_rows="$(jq -er '.decode_rows | select(type == "number" and . >= 1)' <<<"$deployment_json")" ||
    release_die "deployment does not name a supported verify-row budget"
  if [[ ( -n "$decode_rows" && "$decode_rows" != auto ) || "$resolved_decode_rows" != 64 ]]; then
    case "$family" in
      glm5_flash|glm5|glm54|mistral_large4|deepseek_v4|hy4_flash|hy4|minimax_m3|inkling2|inkling2_mini|kimi_k3|qwen4|qwen4_moe|muse_spark|mimo_v2|ernie55_flash|lfm3|muse_glimmer|ergo|ling33|nemochonk|step5|qwen3_5) family_args+=(--decode-rows "$resolved_decode_rows") ;;
    esac
  fi
  case "$(family_prefill_mode "$family")" in
    units|units-span) family_args+=(--prefill-rows "$PREFILL_ROWS" --prefill-waves "$PREFILL_WAVES") ;;
  esac
  if [[ "$(family_prefill_mode "$family")" == units-span ]]; then
    family_args+=(--prefill-span-rows "$PREFILL_SPAN_ROWS")
  fi
  if ((spark_expert_world > 0)); then
    budget="$(release_spark_worker_budget "$deployment_json" "$spark_expert_world")" || exit 1
  fi
# Check the admitted count's images before --restart or weight loading. The worker's
# resident admission validates the sibling for its full 4096-row workspace even
# when only decode requests use BF16, so this preflight requires the same coverage.
if [[ -n "$expert_input" && "$expert_input" != fp8 ]]; then
  [[ "$spark_expert_world" != 0 ]] || { echo "EXPERT_INPUT=$expert_input requires Spark experts" >&2; exit 2; }
  store_dtype="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("quantization_config", {}).get("store_dtype", "fp8"))' "$root/snapshots/$revision/$selected_config")"
  case "$store_dtype" in
    fp8) expert_geometry=mimo ;;
    mxfp4)
      hidden="$(python3 -c 'import json,sys; c=json.load(open(sys.argv[1])); print(c.get("text_config", c).get("hidden_size", 0))' "$root/snapshots/$revision/$selected_config")"
      case "$hidden" in
        4096) expert_geometry=mimof ;;
        6144) expert_geometry=mimop ;;
        *) echo "EXPERT_INPUT=$expert_input has no MXFP4 MiMo package for hidden_size=$hidden" >&2; exit 2 ;;
      esac ;;
    *) echo "EXPERT_INPUT=$expert_input has no package for store_dtype=$store_dtype" >&2; exit 2 ;;
  esac
  printf -v preflight_command '%q ' docker run --rm -i --entrypoint python3 "$spark_image" - "$expert_geometry" "tp$spark_expert_world" 4096
  for rank in "${spark_expert_ranks[@]}"; do
    host="$(get "SPARK_${rank}_HOST")"
    if ! ssh "$host" "$preflight_command" < "$repo_root/scripts/launch/preflight-fp8-bf16.py"; then
      echo "$host cannot serve EXPERT_INPUT=$expert_input; build $expert_geometry:fp8 with CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES=$expert_geometry (or its WIP equivalent)" >&2
      exit 2
    fi
  done
fi
if { [[ ( "$family" == mimo_v2 || "$family" == qwen4 || "$family" == qwen4_moe || "$family" == glm5_flash
          || "$family" == muse_spark || "$family" == muse_glimmer || "$family" == minimax_m3 || "$family" == kimi_k3 || "$family" == inkling2 || "$family" == inkling2_mini || "$family" == step5 || "$family" == hy4_flash || "$family" == hy4 || "$family" == nemochonk || "$family" == glm54 || "$family" == ling33 || "$checkpoint_family" == mistral_large4 ) && "$vision" != off ]] &&
   python3 -c 'import runpy,sys; d=runpy.run_path(sys.argv[1])["load_config"](sys.argv[2]); sys.exit(0 if (d.get("vision_config") or d.get("vision_encoder")) else 1)' "$repo_root/scripts/lib/checkpoint-family.py" "$root/snapshots/$revision/$selected_config"; } ||
   [[ "$audio" != off ]]; then
  selected="$(python3 -c '
import json,sys
deployment=json.load(sys.stdin); p=deployment["report"]; e=p.get("encoder")
assert p["placement_supported"] and p["fits"], "encoder deployment cannot fit: "+str(p.get("hints"))
k=e["kind"] if e else {"kind":"off"}; kind=k["kind"]; h=p["encoder_plan_hash"]
if sys.argv[1]=="qwen4_moe":
    cap=p.get("max_image_tokens")
    assert cap==1024, f"qwen4_moe encoder plan requires exact max_image_tokens=1024, got {cap!r}"
else:
    cap=p.get("max_image_tokens") or ({"qwen4":1024,"minimax_m3":576,"kimi_k3":16698,"inkling2":4096,"inkling2_mini":4096,"step5":4096,"hy4_flash":4160,"hy4":4160,"nemochonk":3080,"glm54":8000}.get(sys.argv[1],4096))
assert type(cap) is int and 1<=cap<=16698, "invalid encoder image cap"
assert len(h)==64 and all(c in "0123456789abcdef" for c in h), "invalid encoder plan hash"
if kind=="spark":
    ranks=[k["rank"]]+e["replicas"]
    assert len(ranks)==len(set(ranks)) and all(r in json.loads(sys.argv[2]) for r in ranks)
    print("spark:"+str(k["rank"]),h,",".join(map(str,ranks)),cap)
elif kind=="rtx": print("rtx:"+str(k["gpu"]),h,"-",cap)
elif kind=="off":
    if sys.argv[3]=="auto" and e and e.get("reason"):
        ways=[h["how"] for h in p.get("hints") or [] if isinstance(h,dict) and h["what"].startswith("VISION=auto turned")]
        print("vision auto disabled: "+". ".join([e["reason"]]+ways[:1]),file=sys.stderr)
    print("off",h,"-",cap)
else: raise ValueError("idle-host launch needs an explicit inventory")
' "$family" "$(printf '%s\n' "${spark_vision_ranks[@]}" | jq -sc '[.[] | select(. != null)]')" "$vision" <<<"$deployment_json")"
  read -r vision encoder_hash rank_csv encoder_max_tokens <<<"$selected"
  if [[ "$vision" == spark:* ]]; then
    IFS=, read -r -a encoder_ranks <<<"$rank_csv"
    for encoder_rank in "${encoder_ranks[@]}"; do
      vision_peers+=("$(get "SPARK_${encoder_rank}_LANE_A"):$encoder_port")
    done
    family_args+=(--vision-peers "$(IFS=,; printf '%s' "${vision_peers[*]}")" --encoder-plan-hash "$encoder_hash" --encoder-revision "$revision")
    if [[ "$family" == glm5_flash || "$family" == glm54 || "$family" == qwen4_moe || "$family" == qwen4 || "$family" == nemochonk ]]; then
      # Internal plan-derived physical identities, never a user configuration key.
      family_args+=(--vision-peer-ranks "$(IFS=,; printf '%s' "${encoder_ranks[*]}")")
    fi
  fi
  if [[ "$audio" != off ]]; then
    selected_audio="$(python3 -c '
import json,sys
p=json.load(sys.stdin); e=p.get("audio_encoder")
k=e["kind"] if e else {"kind":"off"}; kind=k["kind"]; h=p["encoder_plan_hash"]
assert len(h)==64 and all(c in "0123456789abcdef" for c in h), "invalid audio plan hash"
if kind=="spark":
    ranks=[k["rank"]]+e["replicas"]
    assert len(ranks)==len(set(ranks)) and all(r in json.loads(sys.argv[2]) for r in ranks)
    print("spark:"+str(k["rank"]),h,",".join(map(str,ranks)))
elif kind=="rtx": print("rtx:"+str(k["gpu"]),h,"-")
elif kind=="off" and sys.argv[1]=="auto":
    if e and e.get("reason"):
        ways=[h["how"] for h in p.get("hints") or [] if isinstance(h,dict) and h["what"].startswith("AUDIO=auto turned")]
        print("audio auto disabled: "+". ".join([e["reason"]]+ways[:1]),file=sys.stderr)
    print("off",h,"-")
else: raise ValueError("enabled audio has no launchable admitted owner")
' "$audio" "$(printf '%s\n' "${spark_audio_ranks[@]}" | jq -sc '[.[] | select(. != null)]')" <<<"$plan_json")"
    read -r audio audio_encoder_hash audio_rank_csv <<<"$selected_audio"
    if [[ "$audio" == spark:* ]]; then
      audio_encoder_ranks=("${spark_audio_ranks[@]}")
      for audio_rank in "${audio_encoder_ranks[@]}"; do
        audio_peers+=("$(get "SPARK_${audio_rank}_LANE_A"):$audio_encoder_port")
      done
      family_args+=(--audio-peers "$(IFS=,; printf '%s' "${audio_peers[*]}")" --audio-encoder-plan-hash "$audio_encoder_hash" --audio-encoder-revision "$revision")
    fi
  fi
elif [[ "$vision" == spark* || "$vision" == rtx* || "$audio" != off ]]; then
  release_die "explicit media placement requires a supported bundled vision/audio checkpoint"
fi
# The Qwen4 MoE and Hy4-flash daemons must distinguish an Auto request from explicit Off
# after the launcher selected a concrete encoder. This is internal plan intent.
if [[ ( "$family" == qwen4_moe || "$family" == hy4_flash ) && "$requested_vision" != "$vision" ]]; then
  family_args+=(--requested-vision "$requested_vision")
fi
effective_vision_replicas="$vision_replicas"
if [[ "$vision" == rtx:* || "$vision" == off ]]; then
  effective_vision_replicas=1
elif [[ "$vision" == spark:* ]]; then
  effective_vision_replicas="${#encoder_ranks[@]}"
fi
# Replace the original policy with the selected placement, without duplicated flags.
for ((arg = 0; arg < ${#family_args[@]}; arg++)); do
  [[ "${family_args[arg]}" != --vision ]] || family_args[arg+1]="$vision"
  [[ "${family_args[arg]}" != --vision-replicas ]] || family_args[arg+1]="$effective_vision_replicas"
  [[ "${family_args[arg]}" != --audio ]] || family_args[arg+1]="$audio"
done
peers=()
[[ -z "$deployment_peer_csv" ]] || IFS=, read -r -a peers <<<"$deployment_peer_csv"
# Recipe registration is not proof that this seal/image contains its TP variants.
package_requirements="$(jq -c '.artifact_requirements.spark_packages // {}' <<<"$deployment_json")"
if [[ "$package_requirements" != '{}' ]]; then
  for rank in "${spark_expert_ranks[@]}"; do
    host="$(get "SPARK_${rank}_HOST")"
    identity="$checkpoint_family $host image $spark_image"
    if [[ -n "$wip_slot" ]]; then
      # Each Spark resolves its own root: its container's /wip mount (running or
      # stopped, so a slot sealed before the move still resolves), else WIP_ROOT or
      # the default under its own cache root; the coordinator's HOME need not be the Spark's.
      printf -v package_command 'root=$(docker inspect -f %q %q 2>/dev/null || true); exec python3 - %q %q "${root:-%s}/slots/%s/spark-expert/workspace/.cuteafd-wip"' \
        '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}' "$wip_spark_container" \
        "$package_requirements" "$identity slot $wip_slot" "$wip_remote_root_default" "$wip_slot"
    else
      printf -v package_command '%q ' docker run --rm --network none -i --entrypoint python3 "$spark_image" - "$package_requirements" "$identity"
    fi
    timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$package_command" < "$repo_root/scripts/launch/preflight-spark-packages.py" ||
      release_die "$host is missing deployment Spark packages (before startup)"
  done
fi
# Check the exact owners selected by the CPU planner, including replicas.
# WIP uses the sealed file; release probes run in the selected image without GPUs.
media_check="$repo_root/scripts/launch/preflight-native-media.py"
media_capabilities() {
  local wants_vision="$1" wants_audio="$2"
  media_caps=()
  if [[ "$wants_vision" == true ]]; then
    case "$checkpoint_family" in
      qwen4|qwen4_moe|glm5_flash|glm54|muse_glimmer|muse_spark|mistral_large4|minimax_m3|kimi_k3|inkling2|inkling2_mini|step5|hy4_flash|hy4|nemochonk|ling33) media_caps+=(vision) ;;
    esac
  fi
  if [[ "$wants_audio" == true ]]; then
    case "$checkpoint_family" in
      mimo_v2) media_caps+=(mimo-audio) ;;
      muse_spark) media_caps+=(pcm-audio) ;;
    esac
  fi
  return 0
}
media_capabilities "$([[ "$vision" == rtx:* ]] && echo true || echo false)" "$([[ "$audio" == rtx:* ]] && echo true || echo false)"
if ((${#media_caps[@]})); then
  if [[ -n "$wip_slot" ]]; then
    python3 "$media_check" "$wip_layout/lib/libcuteafd_native.so" WIP "${media_caps[@]}"
  else
    timeout 120 docker run --rm --network none -i --entrypoint python3 "$coordinator_image" \
      - /opt/cuteafd/lib/libcuteafd_native.so RELEASE "${media_caps[@]}" <"$media_check"
  fi
fi
for rank in "${spark_worker_ranks[@]}"; do
  media_capabilities "$([[ " ${encoder_ranks[*]} " == *" $rank "* ]] && echo true || echo false)" \
    "$([[ " ${audio_encoder_ranks[*]} " == *" $rank "* ]] && echo true || echo false)"
  [[ "$rank" != "$sidecar_spark_asr_rank" ]] || media_caps+=(qwen3-asr)
  [[ "$rank" != "$sidecar_spark_tts_rank" ]] || media_caps+=(qwen3-tts)
  ((${#media_caps[@]})) || continue
  host="$(get "SPARK_${rank}_HOST")"
  if [[ -n "$wip_slot" ]]; then
    # Resolve the remote home (or actual container mount) on its owner, not here.
    slot_path="slots/$wip_slot/spark-expert/workspace/.cuteafd-wip/libcuteafd_native.so"
    printf -v media_args '%q ' WIP "${media_caps[@]}"
    printf -v media_command 'root=$(docker inspect -f %q %q 2>/dev/null || true); exec python3 - "${root:-%s}/%s" %s' \
      '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}' "$wip_spark_container" \
      "$wip_remote_root_default" "$slot_path" "$media_args"
  else
    printf -v media_command '%q ' docker run --rm --network none -i --entrypoint python3 "$spark_image" \
      - /opt/cuteafd/lib/libcuteafd_native.so RELEASE "${media_caps[@]}"
  fi
  timeout 120 ssh -T -o BatchMode=yes -o ConnectTimeout=10 "$host" "$media_command" <"$media_check" ||
    release_die "$host cannot supply deployment media capabilities (before startup)"
done
if ((dry_run)); then
  # No serving container, restart or remote staging below this point is allowed
  # during validation. Native media exports were checked on the planned owners.
  generic_card_memory="$(jq -r '.report.card_memory_sample // empty' <<<"$deployment_json" 2>/dev/null || true)"
  echo "card memory: ${generic_card_memory:-planning tables}" >&2
  printf '%s\n' "$deployment_json"
  exit 0
fi
# --restart removes only this coordinator and its host-port workers. Broad
# cleanup is opt-in (--all); shared hosts may hold another instance's workers.
if [[ "$restart" == 1 ]]; then
  if [[ -z "$previous_csv" && -z "${restart_stopped:-}" && "$configured_ranks" != 0 ]]; then
    # Switching to local experts must release this coordinator's old workers.
    # A new local launch must not stop another instance's Spark workers.
    previous_csv="$(previous_worker_endpoints)"
  fi
  if ((RELEASE_MANAGED_LEASE)); then
    release_stop_local_container "$coordinator_name" ||
      release_die "$coordinator_name belongs to another managed PeerSwarm lease; use a distinct INSTANCE"
    release_stop_leased_coordinator_leftovers "$coordinator_name" "$generic_gpu_csv" "${instance:-default}" || true
  else
    _c_lease="$(release_container_peerswarm_lease_desc "$coordinator_name")"
    if [[ -n "$_c_lease" ]]; then
      echo "  coordinator: skipping PeerSwarm-leased container $coordinator_name ($_c_lease)"
      release_die "$coordinator_name is owned by a PeerSwarm lease ($_c_lease); use a distinct INSTANCE or stop it under its lease (or if the ticket is gone, acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE)"
    fi
    release_stop_local_container "$coordinator_name" || true
  fi
  if [[ -z "${restart_stopped:-}" && -n "$previous_csv" ]] && { ((!RELEASE_MANAGED_LEASE)) || ((${#RELEASE_LEASE_SPARKS[@]} > 0)); }; then
    IFS=, read -r -a previous_peers <<<"$previous_csv"
    for ((rank = 0; rank < configured_ranks; rank++)); do
      host="$(get "SPARK_${rank}_HOST")"; lane="$(get "SPARK_${rank}_LANE_A")"
      if ((RELEASE_MANAGED_LEASE)) && ! release_host_allowed_by_lease "$host"; then continue; fi
      for peer in "${previous_peers[@]}"; do
        old_port="${peer##*:}"
        if [[ "${peer%:*}" == "$lane" && "$old_port" =~ ^[0-9]+$ ]]; then
          release_rm_remote_container_and_auth "$host" "cuteafd-spark-expert-$host-$old_port" || true
        fi
      done
    done
  fi
  if ((RELEASE_MANAGED_LEASE)); then
    if ((restart_all)); then
      for host in ${RELEASE_LEASE_SPARKS[@]+"${RELEASE_LEASE_SPARKS[@]}"}; do
        if release_host_shared_seed_lease "$host"; then
          ssh "$host" bash -s -- "$host" "${RELEASE_LEASE_TICKET:-}" <<'REMOTE'
set -euo pipefail
host="$1"; my_ticket="$2"
ids="$(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-spark-expert-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true)"
for c in $ids; do
  tseq="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}' "$c" 2>/dev/null || true)"
  [[ "$tseq" != "<no value>" ]] || tseq=""
  if [[ -n "$my_ticket" && "$tseq" == "$my_ticket" ]]; then
    sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$c" 2>/dev/null || true)"
    if docker rm -f "$c" >/dev/null 2>&1 && [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
      rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
    fi
  else
    echo "  $host: skipping shared-seed container $c (ticket=${tseq:-none})"
  fi
done
REMOTE
        else
          release_stop_remote_leased_workers "$host"
        fi
      done
    else
      for rank in "${spark_worker_ranks[@]}"; do
        host="$(get "SPARK_${rank}_HOST")"
        if release_host_allowed_by_lease "$host"; then
          if release_host_shared_seed_lease "$host"; then
            release_rm_remote_container_and_auth "$host" "cuteafd-spark-expert-$host-$port" || true
          else
            release_stop_remote_leased_workers "$host" "${instance:-default}"
          fi
        fi
      done
    fi
  else
    cleanup_ranks=("${spark_worker_ranks[@]}")
    if ((restart_all)); then mapfile -t cleanup_ranks < <(seq 0 $((configured_ranks - 1))); fi
    for rank in "${cleanup_ranks[@]}"; do
      host="$(get "SPARK_${rank}_HOST")"
      if ((restart_all)); then
        ssh "$host" bash -s -- "$host" <<'REMOTE'
set -euo pipefail
host="$1"
ids="$(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-spark-expert-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true)"
for c in $ids; do
  meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}|{{index .Config.Labels "io.peerswarm.spark_host"}}' "$c" 2>/dev/null || true)"
  tseq="" cgpus="" cspark=""
  if [[ "$meta" == *'|'*'|'* ]]; then
    IFS='|' read -r tseq cgpus cspark <<<"$meta"
    [[ "$tseq" != "<no value>" ]] || tseq=""
    [[ "$cgpus" != "<no value>" ]] || cgpus=""
    [[ "$cspark" != "<no value>" ]] || cspark=""
  fi
  if [[ -n "$tseq$cgpus$cspark" ]]; then
    desc="$(printf '%s' "${tseq:+ticket=$tseq}" "${cgpus:+ gpus=$cgpus}" "${cspark:+ spark=$cspark}" | sed 's/^ //; s/ /,/g')"
    echo "  $host: skipping PeerSwarm-leased container $c ($desc)"
  else
    sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$c" 2>/dev/null || true)"
    if docker rm -f "$c" >/dev/null 2>&1 && [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
      rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
    fi
  fi
done
REMOTE
      else
        ssh "$host" "c='cuteafd-spark-expert-$host-$port'; \
          m=\$(docker inspect -f '{{index .Config.Labels \"io.peerswarm.ticket_seq\"}}|{{index .Config.Labels \"io.peerswarm.gpu_devices\"}}|{{index .Config.Labels \"io.peerswarm.spark_host\"}}' \"\$c\" 2>/dev/null || true); \
          case \"\$m\" in *'|'*'|'*) IFS='|' read -r t g s <<<\"\$m\"; [ \"\$t\" != '<no value>' ] || t=''; [ \"\$g\" != '<no value>' ] || g=''; [ \"\$s\" != '<no value>' ] || s=''; \
          if [ -n \"\$t\$g\$s\" ]; then echo \"  $host: refusing to stop PeerSwarm-leased container \$c (ticket=\${t:-none},gpus=\${g:-none},spark=\${s:-none}) from an unmanaged shell; stop it under its lease (or if the ticket is gone, acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE)\" >&2; exit 1; fi ;; esac; \
          a=\$(docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/run/cuteafd/sidecar/auth.key\"}}{{.Source}}{{end}}{{end}}' \"\$c\" 2>/dev/null || true); \
          if docker rm -f cuteafd-spark-expert-$host-$port >/dev/null 2>&1; then \
            case \"\$a\" in /tmp/cuteafd-sidecar-auth-*/auth.key) \
              d=\"\${a%/auth.key}\"; b=\"\${d#/tmp/cuteafd-sidecar-auth-}\"; \
              if [ \"\${#b}\" -eq 32 ] && [ -z \"\${b//[0-9a-f]/}\" ]; then rm -rf -- \"\$d\" 2>/dev/null || true; fi ;; esac; \
          fi" ||
          release_die "$host: refused to remove PeerSwarm-leased container cuteafd-spark-expert-$host-$port from an unmanaged shell"
      fi
    done
  fi
else
  [[ -z "$(docker ps -aq --filter "name=^${coordinator_name}$" 2>/dev/null || true)" ]] ||
    release_die "$coordinator_name already exists; use --restart"
  for rank in ${spark_worker_ranks[@]+"${spark_worker_ranks[@]}"}; do
    host="$(get "SPARK_${rank}_HOST")"
    [[ -z "$(ssh "$host" "docker ps -aq --filter 'name=^cuteafd-spark-expert-$host-$port$'" 2>/dev/null || true)" ]] ||
      release_die "cuteafd-spark-expert-$host-$port already exists; use --restart"
    if ((RELEASE_MANAGED_LEASE)) && ! release_host_shared_seed_lease "$host"; then
      existing_workers="$(release_remote_foreign_serving_workers "$host" "${instance:-default}" "$port")"
      [[ -z "$existing_workers" ]] ||
        release_die "$host already has serving worker container(s): $(tr '\n' ' ' <<<"$existing_workers"); use --restart"
    fi
  done
fi
shared_coordinator_env_args
shared_worker_env_args+=("${ring_profile_env[@]}")
shared_env_args+=("${ring_profile_env[@]}")
shared_thermal_args
# CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP (local-ip=device,...; each process picks the entry
# for its own fabric address) reaches the coordinator and every worker when it is set. Without
# it each opens its first RDMA device, which need not carry the fabric address (GB10 exposes
# several RDMA functions per port).
device_map="${CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP:-}"
device_map_env="" device_map_args=()
if [[ -n "$device_map" ]]; then
  [[ "$device_map" =~ ^[A-Za-z0-9.:=,_-]+$ ]] ||
    { echo "CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP must be local-ip=device[,local-ip=device...]" >&2; exit 2; }
  device_map_env="-e CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP=$device_map"
  device_map_args=(-e "CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP=$device_map")
fi
declare -A spark_wip_layout_slot=()
if [[ -n "$wip_slot" ]]; then
  # The slot must exist everywhere before anything starts, and the development images must
  # carry the SparkInfer revision this checkout pins.
  pinned_sparkinfer="$(python3 "$repo_root/scripts/build/verify-sparkinfer-source.py" --source "$repo_root/third_party/sparkinfer" \
    --lock "$repo_root/third_party/sparkinfer.lock.json" --print-revision)"
  spark_stage_script="$(declare -f release_wip_tree_digest release_publish_wip_layout; cat <<'STAGE'
set -euo pipefail
slot="$1" image="$2" pinned="$3"
container="$4" layout_slot="$5"
wip_root_arg="${6:-__default__}"; wip_instance_arg="${7:-__none__}"
# This Spark's canonical cache root, expanded from its own $HOME by the ssh login shell.
cache_root="${8:?missing remote cache root}"
[[ "$wip_instance_arg" != __none__ ]] || wip_instance_arg=
[[ "$wip_root_arg" != __default__ ]] || wip_root_arg="$cache_root/builds/wip${wip_instance_arg:+-$wip_instance_arg}"
wip_cp() { # slot files come from the container when it exists, else from the WIP root
  if docker container inspect "$container" >/dev/null 2>&1; then docker cp "$container:/wip/$1" "$2"
  else [[ -e "$wip_root_arg/${1%/.}" ]] && cp -a "$wip_root_arg/$1" "$2"; fi
}
if ! docker image inspect "$image" >/dev/null 2>&1; then
  registry="${image%%/*}"
  [[ "$image" == */* && ( "$registry" == *.* || "$registry" == *:* || "$registry" == localhost ) ]] || { echo "missing local dev image $image" >&2; exit 1; }
  docker pull "$image" >&2
fi
layout_base="$cache_root/wip-run/$layout_slot"
parent="$(dirname "$layout_base")"
base="$(basename "$layout_base")"
mkdir -p "$parent"
tmp_dir="$(mktemp -d --suffix=.tmp "$parent/.${base}.stage-XXXXXX")"
chmod 0755 "$tmp_dir"
trap '[[ -z "${tmp_dir:-}" ]] || rm -rf "$tmp_dir"' EXIT
raw="$tmp_dir/.raw"
mkdir -p "$raw" "$tmp_dir/bin" "$tmp_dir/lib" "$tmp_dir/share"
wip_cp "slots/$slot/spark-expert/workspace/.cuteafd-wip/." "$raw/"
wip_cp "slots/$slot/spark-expert/workspace/docker/release-entrypoint.sh" "$raw/"
mv "$raw/cuteafd" "$tmp_dir/bin/cuteafd"
mv "$raw/libcuteafd_native.so" "$tmp_dir/lib/"
[[ ! -f "$raw/libcuteafd_kernels.so" ]] || mv "$raw/libcuteafd_kernels.so" "$tmp_dir/lib/"
if [[ -d "$raw/bin-variants" ]]; then cp -a "$raw/bin-variants/." "$tmp_dir/bin/"; rm -rf "$raw/bin-variants"; fi
if [[ -d "$raw/lib-variants" ]]; then cp -a "$raw/lib-variants/." "$tmp_dir/lib/"; rm -rf "$raw/lib-variants"; fi
[[ ! -d "$raw/exl3" ]] || mv "$raw/exl3" "$tmp_dir/lib/exl3"
[[ ! -d "$raw/fp8" ]] || mv "$raw/fp8" "$tmp_dir/lib/fp8"
mv "$raw/"* "$tmp_dir/share/"
mkdir -p "$tmp_dir/source/third_party" "$tmp_dir/source/scripts/build"
slot_source="slots/$slot/spark-expert/workspace"
wip_cp "$slot_source/third_party/sparkinfer" "$tmp_dir/source/third_party/"
wip_cp "$slot_source/third_party/sparkinfer.lock.json" "$tmp_dir/source/third_party/"
wip_cp "$slot_source/scripts/build/verify-sparkinfer-source.py" "$tmp_dir/source/scripts/build/"
PYTHONDONTWRITEBYTECODE=1 python3 "$tmp_dir/source/scripts/build/verify-sparkinfer-source.py" \
  --source "$tmp_dir/source/third_party/sparkinfer" --lock "$tmp_dir/source/third_party/sparkinfer.lock.json" >&2
rm -rf "$raw"
digest="$(release_wip_tree_digest "$tmp_dir")"
target="${layout_base}@${digest}"
release_publish_wip_layout "$tmp_dir" "$target" "$digest"
tmp_dir=""
printf 'WIP_STAGED_LAYOUT_SLOT=%s\n' "${layout_slot}@${digest}"
STAGE
)"
  for rank in "${spark_worker_ranks[@]}"; do
    host="$(get "SPARK_${rank}_HOST")"
    stage_out="$(ssh "$host" bash -s -- "$wip_slot" "$spark_image" "$pinned_sparkinfer" "$wip_spark_container" "$WIP_LAYOUT_SLOT" "$wip_remote_wip_root" "${WIP_INSTANCE:-__none__}" "$(release_remote_cache_root)" <<<"$spark_stage_script")" ||
      { echo "$host: WIP slot $wip_slot is not staged (build it with ./wip.sh --slot $wip_slot)" >&2; exit 1; }
    mapfile -t staged_receipts < <(printf '%s\n' "$stage_out" | sed -n 's/^WIP_STAGED_LAYOUT_SLOT=//p')
    ((${#staged_receipts[@]} == 1)) ||
      { echo "$host: WIP staging for slot $wip_slot did not report a single WIP_STAGED_LAYOUT_SLOT receipt (got ${#staged_receipts[@]})" >&2; exit 1; }
    staged_slot="${staged_receipts[0]}"
    staged_suffix="${staged_slot#"${WIP_LAYOUT_SLOT}@"}"
    [[ "$staged_slot" == "${WIP_LAYOUT_SLOT}@"* && "$staged_suffix" =~ ^[0-9a-f]{16}$ ]] ||
      { echo "$host: unexpected WIP staged layout: $staged_slot" >&2; exit 1; }
    spark_wip_layout_slot[$rank]="$staged_slot"
  done
fi
generic_launched_sparks=()
for rank in "${spark_worker_ranks[@]}"; do generic_launched_sparks+=("$(get "SPARK_${rank}_HOST")"); done
if command -v ss >/dev/null 2>&1; then
  ss -ltn "sport = :${addr##*:}" 2>/dev/null | tail -n +2 | grep -q . &&
    release_die "API port ${addr##*:} is already in use"
  for rank in "${spark_worker_ranks[@]}"; do
    host="$(get "SPARK_${rank}_HOST")"
    worker_ports=()
    if release_spark_role_has_transport_worker "$deployment_json" "$rank"; then
      worker_ports+=("$port")
    fi
    if [[ " ${encoder_ranks[*]-} " == *" $rank "* ]]; then
      worker_ports+=("$encoder_port")
    fi
    if [[ " ${audio_encoder_ranks[*]-} " == *" $rank "* ]]; then
      worker_ports+=("$audio_encoder_port")
    fi
    if [[ "$rank" == "$sidecar_spark_asr_rank" ]]; then
      worker_ports+=("$sidecar_spark_asr_port")
    elif [[ "$rank" == "$sidecar_spark_tts_rank" ]]; then
      worker_ports+=("$sidecar_spark_tts_port")
    fi
    for worker_port in ${worker_ports[@]+"${worker_ports[@]}"}; do
      ssh "$host" "! ss -ltn 'sport = :$worker_port' 2>/dev/null | tail -n +2 | grep -q ." ||
        release_die "${host}:${worker_port} is already in use"
    done
  done
fi
generic_saved_identity=0
generic_worker_start_pids=()
generic_started_dir="$(mktemp -d "${TMPDIR:-/tmp}/cuteafd-started-XXXXXX")"
generic_coordinator_cidfile="$generic_started_dir/coordinator.cid"
wip_ephemeral_dirs+=("$generic_started_dir")
generic_startup_cleanup() {
  local cid="" _rk _h
  if ((${#generic_worker_start_pids[@]} > 0)); then
    drain_worker_start_pids "${generic_worker_start_pids[@]}"
    generic_worker_start_pids=()
  fi
  if [[ -s "$generic_coordinator_cidfile" ]]; then
    cid="$(tr -d '[:space:]' <"$generic_coordinator_cidfile" 2>/dev/null || true)"
    if [[ -n "$cid" && "$cid" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]]; then
      docker rm -f "$cid" >/dev/null 2>&1 || true
    fi
  fi
  for _rk in ${spark_worker_ranks[@]+"${spark_worker_ranks[@]}"}; do
    _h="$(get "SPARK_${_rk}_HOST")"
    [[ -n "$_h" ]] || continue
    cid="$(sed -n 's/^CUTEAFD_CID=//p' "$generic_started_dir/rank-${_rk}-${_h}.cid" 2>/dev/null | tail -n 1 | tr -d '[:space:]' || true)"
    if [[ -n "$cid" && "$cid" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] && { ((!RELEASE_MANAGED_LEASE)) || release_host_allowed_by_lease "$_h"; }; then
      ssh "$_h" "docker rm -f '$cid' >/dev/null 2>&1 || true" || true
    fi
  done
  if ((generic_saved_identity)); then
    generic_saved_identity=0
    release_clear_launch_identity "$instance"
  fi
  shared_sidecar_cleanup_auth_files
  cleanup_wip_ephemeral_dirs
}
trap generic_startup_cleanup EXIT
trap 'generic_startup_cleanup; trap - EXIT; trap - INT; kill -INT $$' INT
trap 'generic_startup_cleanup; trap - EXIT; trap - TERM; kill -TERM $$' TERM
shared_sidecar_prepare_auth_file
for rank in "${spark_worker_ranks[@]}"; do
  host="$(get "SPARK_${rank}_HOST")"
  encoder_args=""
  sidecar_worker_args=""
  sidecar_worker_mounts=""
  sidecar_worker_prep=""
  encoder_flag=--encoder audio_encoder_flag=--audio-encoder
  if ! worker_budget="$(release_spark_role_budget "$deployment_json" "$rank" 2>/dev/null)"; then
    worker_budget=$((120 * 1024 * 1024 * 1024))
  fi
  expert_args="--rank $rank --device-budget-bytes $worker_budget"
  if release_spark_role_has_transport_worker "$deployment_json" "$rank"; then
    expert_args="--rank $rank --world $spark_transport_world --device-budget-bytes $worker_budget $spark_worker_args --listen 0.0.0.0:$port"
  else
    encoder_flag=--encoder-only audio_encoder_flag=--audio-encoder-only
  fi
  for encoder_rank in "${encoder_ranks[@]}"; do
    if [[ "$rank" == "$encoder_rank" ]]; then
      encoder_args="$encoder_flag --encoder-listen 0.0.0.0:$encoder_port --encoder-plan-hash $encoder_hash --encoder-revision $revision --encoder-max-tokens $encoder_max_tokens"
    fi
  done
  for audio_rank in "${audio_encoder_ranks[@]}"; do
    if [[ "$rank" == "$audio_rank" ]]; then
      encoder_args+=" $audio_encoder_flag --audio-encoder-listen 0.0.0.0:$audio_encoder_port --audio-encoder-plan-hash $audio_encoder_hash --audio-encoder-revision $revision"
    fi
  done
  if [[ "$rank" == "$sidecar_spark_asr_rank" || "$rank" == "$sidecar_spark_tts_rank" ]]; then
    local_sc_only=""
    release_spark_role_has_transport_worker "$deployment_json" "$rank" || local_sc_only="--sidecar-only"
    gen_sc_lane="$sidecar_spark_asr_lane"
    gen_sc_port="$sidecar_spark_asr_port"
    if [[ "$rank" == "$sidecar_spark_tts_rank" ]]; then
      gen_sc_lane="$sidecar_spark_tts_lane"
      gen_sc_port="$sidecar_spark_tts_port"
    fi
    sidecar_worker_prep="_append_unique_mount $(printf '%q' "$sidecar_spark_remote_auth_file:/run/cuteafd/sidecar/auth.key:ro"); "
    sidecar_worker_args="$local_sc_only --sidecar-listen ${gen_sc_lane}:${gen_sc_port} --sidecar-auth-file /run/cuteafd/sidecar/auth.key --sidecar-plan-hash $sidecar_spark_plan_hash"
    if [[ "$rank" == "$sidecar_spark_asr_rank" ]]; then
      if [[ -n "$sidecar_spark_asr_snapshot_rel" ]]; then
        sidecar_worker_prep+="release_hub_mounts $(printf '%q ' "$namespace_root" "$site_hub" "$hf_home" "$sidecar_spark_asr_snapshot_rel"); SIDECAR_ASR_SNAP=\"\$RELEASE_HUB_SNAPSHOT\"; for ((_mi=0; _mi+1<\${#RELEASE_HUB_MOUNTS[@]}; _mi+=2)); do _append_unique_mount \"\${RELEASE_HUB_MOUNTS[_mi+1]}\"; done; "
        sidecar_worker_args+=" --sidecar-asr-snapshot \"\$SIDECAR_ASR_SNAP\" --sidecar-asr-model-id $(printf '%q' "$sidecar_spark_asr_model_id") --sidecar-asr-pool-tokens $sidecar_spark_asr_pool --sidecar-asr-max-new-tokens $sidecar_spark_asr_max_new"
      else
        sidecar_worker_prep+="_append_unique_mount $(printf '%q' "$sidecar_spark_asr_snapshot:$sidecar_spark_asr_snapshot:ro"); "
        sidecar_worker_args+=" --sidecar-asr-snapshot $(printf '%q' "$sidecar_spark_asr_snapshot") --sidecar-asr-model-id $(printf '%q' "$sidecar_spark_asr_model_id") --sidecar-asr-pool-tokens $sidecar_spark_asr_pool --sidecar-asr-max-new-tokens $sidecar_spark_asr_max_new"
      fi
    fi
    if [[ "$rank" == "$sidecar_spark_tts_rank" ]]; then
      if [[ -n "$sidecar_spark_tts_snapshot_rel" ]]; then
        sidecar_worker_prep+="release_hub_mounts $(printf '%q ' "$namespace_root" "$site_hub" "$hf_home" "$sidecar_spark_tts_snapshot_rel"); SIDECAR_TTS_SNAP=\"\$RELEASE_HUB_SNAPSHOT\"; for ((_mi=0; _mi+1<\${#RELEASE_HUB_MOUNTS[@]}; _mi+=2)); do _append_unique_mount \"\${RELEASE_HUB_MOUNTS[_mi+1]}\"; done; "
        sidecar_worker_args+=" --sidecar-tts-snapshot \"\$SIDECAR_TTS_SNAP\" --sidecar-tts-model-id $(printf '%q' "$sidecar_spark_tts_model_id") --sidecar-tts-default-voice $(printf '%q' "$sidecar_spark_tts_default_voice")"
      else
        sidecar_worker_prep+="_append_unique_mount $(printf '%q' "$sidecar_spark_tts_snapshot:$sidecar_spark_tts_snapshot:ro"); "
        sidecar_worker_args+=" --sidecar-tts-snapshot $(printf '%q' "$sidecar_spark_tts_snapshot") --sidecar-tts-model-id $(printf '%q' "$sidecar_spark_tts_model_id") --sidecar-tts-default-voice $(printf '%q' "$sidecar_spark_tts_default_voice")"
      fi
    fi
  fi
  release_profile_docker_args "$(get PROFILE)" "$(get PROFILE_DIR)" "$host" "$(get PROFILE_SPARK)"
  spark_profile_wrapper_for "$host" "$rank" "$ranks"
  RELEASE_PROFILE_ARGS+=(${spark_profile_wrapper_args[@]+"${spark_profile_wrapper_args[@]}"})
  worker_profile="" worker_prep="" worker_wrapper="" worker_memory_args=""
  # SPARK_MEMORY_CAP / SPARK_RESERVE: the worker's own reserve components follow the policy too.
  [[ -z "${spark_memory_args[*]-}" ]] || worker_memory_args="$(printf '%q ' "${spark_memory_args[@]}")"
  ((${#RELEASE_PROFILE_ARGS[@]} == 0)) || worker_profile=" $(printf '%q ' "${RELEASE_PROFILE_ARGS[@]}")"
  ((${#spark_profile_wrapper[@]} == 0)) || worker_wrapper="$(printf '%q ' "${spark_profile_wrapper[@]}")"
  [[ -z "$(get PROFILE_DIR)" ]] || worker_prep="mkdir -p $(printf '%q' "$(get PROFILE_DIR)") && release_require_writable_state $(printf '%q' "$(get PROFILE_DIR)") && "
  rank_wip_worker_args=""
  if [[ -n "$wip_slot" ]]; then
    rank_layout_slot="${spark_wip_layout_slot[$rank]:-}"
    [[ -n "$rank_layout_slot" ]] || release_die "missing staged WIP layout receipt for Spark rank $rank ($host)"
    rank_wip_worker_args="--label io.cuteafd.serving.instance=${instance:-default} \
      -v $(release_remote_cache_root)/wip-run/$rank_layout_slot/bin:/opt/cuteafd/bin:ro \
      -v $(release_remote_cache_root)/wip-run/$rank_layout_slot/lib:/opt/cuteafd/lib:ro \
      -v $(release_remote_cache_root)/wip-run/$rank_layout_slot/share:/opt/cuteafd/share:ro \
      -v $(release_remote_cache_root)/wip-run/$rank_layout_slot/source:/source:ro -e PYTHONPATH=/source/third_party/sparkinfer \
      -e PATH=/opt/cuteafd/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
      -e CUTEAFD_NATIVE_LIB=/opt/cuteafd/lib/libcuteafd_native.so --entrypoint /opt/cuteafd/share/release-entrypoint.sh"
  fi
  release_managed_docker_labels "$instance" "$addr" "$port" "" "$host"
  worker_managed_labels_str=""
  ((${#RELEASE_MANAGED_LABELS[@]} == 0)) || worker_managed_labels_str=" $(printf '%q ' "${RELEASE_MANAGED_LABELS[@]}")"
  ssh "$host" "$(declare -f release_die release_hub_mounts release_serving_docker_args release_kernel_cache release_require_owned_state release_require_writable_state cuteafd_cdi_require cuteafd_cdi_gpu_args); set -euo pipefail; export CUTEAFD_KERNEL_CACHE_DIR=$(printf %q "${CUTEAFD_KERNEL_CACHE_DIR:-}") HF_HOME=$(printf %q "$hf_home"); release_hub_mounts $(printf '%q ' "$namespace_root" "$site_hub" "$hf_home" "$snapshot_rel"); PRIMARY_SNAP=\"\$RELEASE_HUB_SNAPSHOT\"; WORKER_MOUNTS=(\"\${RELEASE_HUB_MOUNTS[@]}\"); _append_unique_mount() { local _s=\"\$1\" _d _e _ed; _d=\"\${_s#*:}\"; _d=\"\${_d%%:*}\"; for _e in \"\${WORKER_MOUNTS[@]}\"; do [[ \"\$_e\" != -v ]] || continue; _ed=\"\${_e#*:}\"; _ed=\"\${_ed%%:*}\"; [[ \"\$_ed\" != \"\$_d\" ]] || return 0; done; WORKER_MOUNTS+=(-v \"\$_s\"); }; ${sidecar_worker_prep}release_serving_docker_args; cuteafd_cdi_gpu_args all || exit 2; _cid_dir=\$(mktemp -d \"\${TMPDIR:-/tmp}/cuteafd-worker-cid-XXXXXX\"); _cid_file=\"\$_cid_dir/cid\"; _rm_cid() { if [[ -s \"\$_cid_file\" ]]; then local _c; _c=\$(tr -d \"[:space:]\" <\"\$_cid_file\" 2>/dev/null || true); [[ -z \"\$_c\" ]] || docker rm -f \"\$_c\" >/dev/null 2>&1 || true; fi; rm -rf \"\$_cid_dir\"; }; trap 'rm -rf \"\$_cid_dir\"' EXIT; trap '_rm_cid; exit 143' HUP INT TERM; trap '_rm_cid; exit 141' PIPE; _run_rc=0; ${worker_prep}docker run -d --cidfile \"\$_cid_file\" --name cuteafd-spark-expert-$host-$port --restart no${worker_managed_labels_str} \"\${CUTEAFD_CDI_ARGS[@]}\" --network host \
    --ipc host --ulimit memlock=-1:-1 --device=/dev/infiniband \"\${RELEASE_SERVING_ARGS[@]}\" -e $(printf '%q' "RUST_LOG=${RUST_LOG:-info}") $(printf '%q ' "${shared_worker_env_args[@]}")$spark_worker_env $rank_wip_worker_args $device_map_env$worker_profile \
    \"\${WORKER_MOUNTS[@]}\" '$spark_image' \
    ${worker_wrapper}cuteafd ${worker_memory_args}expertd-native --snapshot \"\$PRIMARY_SNAP\" --native-lib /opt/cuteafd/lib/libcuteafd_native.so${fitq2_native_non128_worker_args} \
    $expert_args $encoder_args $sidecar_worker_args >/dev/null || _run_rc=\$?; if [[ -s \"\$_cid_file\" ]]; then if ! printf 'CUTEAFD_CID=%s\\n' \"\$(tr -d '[:space:]' <\"\$_cid_file\")\"; then _rm_cid; exit 141; fi; fi; exit \"\$_run_rc\"" >"$generic_started_dir/rank-${rank}-${host}.cid" &
  generic_worker_start_pids+=("$!")
done
generic_worker_start_failed=0
for pid in ${generic_worker_start_pids[@]+"${generic_worker_start_pids[@]}"}; do wait "$pid" || generic_worker_start_failed=1; done
generic_worker_start_pids=()
((generic_worker_start_failed == 0)) || exit 1
for rank in "${spark_worker_ranks[@]}"; do
  host="$(get "SPARK_${rank}_HOST")"
  # A placement worker bootstraps after media admission and waits for the
  # coordinator solve before expert weights load.
  if [[ "$rank" == "$sidecar_spark_asr_rank" || "$rank" == "$sidecar_spark_tts_rank" ]] && ! release_spark_role_has_transport_worker "$deployment_json" "$rank"; then
    ready_marker='sidecar-only worker ready'
  else
    ready_marker="$(release_spark_role_ready_marker "$deployment_json" "$rank")"
  fi
  ready_deadline=$((SECONDS + 900))
  until ssh "$host" "docker logs cuteafd-spark-expert-$host-$port 2>&1 | grep -q '$ready_marker'"; do
    ((SECONDS < ready_deadline)) || { echo "$host readiness timed out" >&2; exit 1; }
    ssh "$host" "docker ps -q -f name=cuteafd-spark-expert-$host-$port | grep -q ." ||
      { echo "$host expert worker exited:" >&2; ssh "$host" "docker logs --tail 20 cuteafd-spark-expert-$host-$port" >&2; exit 1; }
    sleep 2
  done
done
# Bind cache identity to the actual SM121 export, never the coordinator's SM120
# backend. The worker publishes this only after native admission and owner readiness.
if ((${#audio_encoder_ranks[@]})); then
  audio_backend=""
  for audio_rank in "${audio_encoder_ranks[@]}"; do
    host="$(get "SPARK_${audio_rank}_HOST")"
    backend="$(ssh "$host" "docker logs cuteafd-spark-expert-$host-$port 2>&1" | python3 -c '
import re,sys
text=re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", sys.stdin.read())
matches=[backend for line in text.splitlines() if "audio encoder ready" in line
    for backend in re.findall(r"\bbackend=\"?([^\s\"]+)", line)]
assert matches and len(set(matches))==1, "missing or conflicting ready audio backend identity"
backend=matches[0]
assert re.fullmatch(r"(?:mimo_audio_fp32_v1/cuda[0-9]+/cufft[0-9]+/cublas[0-9.]+/cute_aot_sm121/export[0-9a-f]{64}|pcm-bf16-aot-v1)", backend), "invalid ready audio backend identity"
print(backend)')"
    [[ -z "$audio_backend" || "$audio_backend" == "$backend" ]] || release_die "audio replicas have different backend exports"
    audio_backend="$backend"
  done
  # RVQ backends identify architecture-specific exports; PCM has a fixed protocol identity.
  if [[ "$family" == mimo_v2 ]]; then
    family_args+=(--audio-encoder-backend "$audio_backend")
  else
    [[ "$audio_backend" == pcm-bf16-aot-v1 ]] || release_die "unexpected PCM audio backend: $audio_backend"
  fi
fi
peer_csv="$(IFS=,; echo "${peers[*]}")"
peer_args=()
[[ -z "$peer_csv" ]] || peer_args=(--peers "$peer_csv")
engram_peers=()
if family_supports_engram_peers "$family"; then
  for engram_rank in ${spark_engram_ranks[@]+"${spark_engram_ranks[@]}"}; do
    engram_peers+=("$(get "SPARK_${engram_rank}_LANE_A"):$port")
  done
fi
engram_peer_csv="$(IFS=,; echo "${engram_peers[*]}")"
engram_peer_args=()
[[ -z "$engram_peer_csv" ]] || engram_peer_args=(--engram-peers "$engram_peer_csv")
shared_api_state "$coordinator_image" "${instance:-default}"
family_args+=("${api_args[@]}")
shared_profile_args "$deployment_json" "$coordinator_image"
shared_graph_census_args
shared_bench_nonce_args
tp2_env_args=()
for key in CUTEAFD_TP2_EXCHANGE CUTEAFD_ROUTE_CHECK; do
  [[ -z "${!key:-}" ]] || tp2_env_args+=(-e "$key=${!key}")
done
release_serving_docker_args
release_coordinator_device_args "${coordinator_uuids[@]}"
# Automatic context passes unchanged through planner and serve admission.
context_args=(--max-context-tokens "$(get MAX_CONTEXT_TOKENS auto)")
# `coordinator_module_loading_args` was resolved and validated by
# `shared_module_loading_args` above (before restart/dry-run): reaches the
# coordinator container only, auto-enabling EAGER whenever any in-process
# sidecar (`SIDECAR_LFM3`, `SIDECAR_ASR`, or `SIDECAR_TTS`) or `ELASTIC_VMM=on`
# is active.
release_managed_docker_labels "$instance" "$addr" "$port" "$generic_gpu_csv"
docker run -d --cidfile "$generic_coordinator_cidfile" "${RELEASE_SERVING_ARGS[@]}" --name "$coordinator_name" --restart no "${RELEASE_COORDINATOR_DEVICE_ARGS[@]}" ${RELEASE_MANAGED_LABELS[@]+"${RELEASE_MANAGED_LABELS[@]}"} --network host --ipc host \
  --security-opt "seccomp=$repo_root/docker/seccomp-code-bench.json" \
  --ulimit memlock=-1:-1 --device=/dev/infiniband -e "RUST_LOG=${RUST_LOG:-info}" "${shared_env_args[@]:0:4}" \
  "${bond_args[@]}" "${bench_nonce_env_args[@]}" "${tp2_env_args[@]}" "${graph_census_args[@]}" "${lane_env_args[@]}" "${thermal_args[@]}" \
  "${shared_env_args[@]:4}" ${coordinator_module_loading_args[@]+"${coordinator_module_loading_args[@]}"} -e "CUTEAFD_IMAGE=$coordinator_image" "${wip_mount_args[@]}" "${device_map_args[@]}" \
  "${generic_worker_mounts[@]}" -v "$bench_dir:/run/cuteafd/bench" -v "$fidelity_cache:/run/cuteafd/fidelity" -e CUTEAFD_FIDELITY_CACHE=/run/cuteafd/fidelity \
  "${api_mount_args[@]}" ${sidecar_auth_mount_args[@]+"${sidecar_auth_mount_args[@]}"} "${chat_template_mounts[@]}" "${trace_args[@]}" "${probe_args[@]}" ${profile_args[@]+"${profile_args[@]}"} ${profile_wrapper_args[@]+"${profile_wrapper_args[@]}"} "$coordinator_image" ${profile_wrapper[@]+"${profile_wrapper[@]}"} cuteafd "${graph_policy_args[@]}" "${memory_policy_args[@]}" $serve --snapshot "$snapshot" "${weight_budget_args[@]}" \
  --native-lib /opt/cuteafd/lib/libcuteafd_native.so "${peer_args[@]}" ${engram_peer_args[@]+"${engram_peer_args[@]}"} --listen "$addr" \
  --max-sequences "$effective_concurrency" "${context_args[@]}" \
  --max-output-tokens "$(get MAX_OUTPUT_TOKENS 131072)" "${kv_reserve_args[@]}" "${dspark_args[@]}" \
  "${family_args[@]}" "${draft_args[@]}" "${served_args[@]}" >/dev/null
release_save_launch_identity "$instance" "$addr" "$port" \
  "$(IFS=,; echo "${generic_launched_sparks[*]}")" \
  "$generic_gpu_csv" "$family" "$config"
generic_saved_identity=1
url="$(release_probe_url "$addr")"
ready_deadline=$((SECONDS + 900))
until coordinator_healthy "$url" "$generic_coordinator_cidfile"; do
  if (( SECONDS >= ready_deadline )); then
    echo "coordinator readiness timed out: $(curl --max-time 5 -s "$url/health" || true)" >&2
    docker logs --tail 30 "$coordinator_name" >&2
    exit 1
  fi
  docker ps -q -f "name=^$coordinator_name\$" | grep -q . ||
    { echo "coordinator exited:" >&2; docker logs --tail 30 "$coordinator_name" >&2; exit 1; }
  sleep 2
done
check_started_coordinator "${generic_coordinator_cidfile}"
# Keep host-side sidecar auth bind-mount files for the container lifetime (so restarts
# preserve `/run/cuteafd/sidecar/auth.key`); teardown/stop paths remove them alongside the containers.
trap cleanup_wip_ephemeral_dirs EXIT
trap 'cleanup_wip_ephemeral_dirs; trap - INT; kill -INT $$' INT
trap 'cleanup_wip_ephemeral_dirs; trap - TERM; kill -TERM $$' TERM
echo "API ready at $url/v1/ ($(release_api_curl -s "$url/v1/models" | python3 -c 'import json,sys;print(json.load(sys.stdin)["data"][0]["id"])'))"
((${#engram_args[@]} == 0)) || echo "  Engram tables: $engram_model@$engram_revision"

if ((console_supported)); then release_print_console_link "http://$(hostname):${addr##*:}"; fi
shared_surface_unqualified_work_warnings "$coordinator_name"
