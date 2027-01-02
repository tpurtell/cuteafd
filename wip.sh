#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" != --wip-supervised ]]; then
  exec python3 "$repo_root/scripts/build/build-process.py" --grace 85 -- bash "$0" --wip-supervised "$@"
fi
shift
source "$repo_root/scripts/lib/release-common.sh"
source "$repo_root/scripts/lib/cdi-gpus.sh"
source "$repo_root/scripts/build/compiler-cache.sh"
source "$repo_root/scripts/build/build-caches.sh"
cuteafd_build_cache_defaults
wip_resolve_peerswarm_item_id() {
  if [[ -n "${PEERSWARM_ITEM_ID:-}" || -n "${PEERSWARM_ITEM:-}" ]]; then
    return 0
  fi
  local resolved=""
  if declare -F peerswarm_worktree_item_id >/dev/null 2>&1; then
    resolved="$(peerswarm_worktree_item_id "$repo_root" 2>/dev/null || true)"
  fi
  if [[ "$resolved" =~ ^[1-9][0-9]*$ ]]; then
    export PEERSWARM_ITEM_ID="$resolved"
  fi
}
wip_resolve_peerswarm_item_id
wip_toolchain_hash="$(python3 "$repo_root/scripts/build/dev-toolchain.py")"
audio_aot="${CUTEAFD_WIP_AUDIO_AOT:-OFF}"
case "$audio_aot" in ON|OFF) ;; *) release_die "CUTEAFD_WIP_AUDIO_AOT must be ON or OFF, got: $audio_aot" ;; esac
bf16_families="${CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES:-}"
bf16_family_pattern='^(mimo|mimop|mimof|glm|glmf|qwen4|step5)(;(mimo|mimop|mimof|glm|glmf|qwen4|step5))*$'
[[ -z "$bf16_families" || "$bf16_families" =~ $bf16_family_pattern ]] ||
  release_die "CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES must be a semicolon list of mimo, mimop, mimof, glm, glmf, qwen4 or step5"
wip_build_max_run_s="${CUTEAFD_WIP_BUILD_MAX_RUN_S:-7500}"
[[ "$wip_build_max_run_s" =~ ^[1-9][0-9]*$ ]] ||
  release_die "CUTEAFD_WIP_BUILD_MAX_RUN_S must be positive integer seconds, got: $wip_build_max_run_s"
wip_seed_max_run_s="${CUTEAFD_WIP_SEED_MAX_RUN_S:-9000}"
[[ "$wip_seed_max_run_s" =~ ^[1-9][0-9]*$ ]] ||
  release_die "CUTEAFD_WIP_SEED_MAX_RUN_S must be positive integer seconds, got: $wip_seed_max_run_s"

usage() {
  cat <<'EOF'
Usage: ./wip.sh [--slot NAME] [--role coordinator|expert|both]
                [--from-slot NAME] [--auto-name] [--result-json FILE]
                [--config FILE] [--seed HOST]
                [--recreate|--refresh-containers] [--dry-run]

Synchronizes the current checkout into persistent development containers and
incrementally builds a named WIP slot. The coordinator container builds and
runs coordinator slots. A seed host builds Spark slots, which are copied to
every configured Spark's persistent WIP container. --seed HOST names the seed
and is a placement request; it need not be a configured Spark (the dual-use
3-slot build seeds kakapo and cassowary can serve in SPARK_*_HOST and also build
under the lan_seeds pool), and the config's SPARK_*_HOST list
stays the serving Sparks that receive the slot. Automatic builds request
sparks:1 from the eight RoCE hosts. The granted host builds the slot even when
outside the serving list. Set CUTEAFD_WIP_SPARK_PREFER=kakapo,cassowary to opt
into preferred member ordering on automatic sparks:1 grants without changing
the default pool order. Set WIP_SEED_HOST or WIP_BUILD_SEED to kakapo or
cassowary to use the 3-slot lan_seeds build pool with rhea/moa fallback. A
dedicated fabric name in either variable selects the RoCE pool without
preferring that host. --seed pins a host.
No seed SSH occurs before its actual lease grant; an unreachable
granted seed fails rather than silently running on another host. Builds on one LAN-only seed share its CPU slots for
both Cargo and CPU-only AOT exports (no GPU export lock). On any Spark seed with remote serving targets and SparkNest available (unless
CUTEAFD_WIP_SEED_TRANSFER=stream), the finished Spark half is staged and sealed
on SparkNest, replicated to the local fabric host, and recorded in
slots/NAME/spark-nest.json before releasing the build seed lease, so
distribution reads from SparkNest and locks one serving Spark at a time
(greedy free-first pass, then single-host wait) with full exclusive member and
companion locks. When SparkNest is unavailable or stream mode is selected,
distribution streams from the seed one target Spark at a time. WIP_SEED_ADDR
optionally gives a seed without RDMA its bulk-transfer address (default: its
LANE_A when it is a configured Spark, else its directly attached LAN address).
The default builds the shared release Spark role set alongside historical TP4,
independent of the serving topology. CUTEAFD_WIP_SPARK_TP_ROLES selects an
explicit subset (empty keeps only TP4).
Set CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES=mimo to add BF16-input Spark siblings
for selected FAMILY:fp8 packages. This does not change serving defaults.
Set CUTEAFD_WIP_AUDIO_AOT=ON to build the optional audio tower on both SM120
and SM121. Audio serving remains separately opt-in.
AOT exports come from each host's export cache (<cache root>/export-cache,
keyed by what each export read); CUTEAFD_WIP_EXPORT_CACHE=off exports everything.
CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT sets the coordinator WIP container's Docker
--memory and --memory-swap cap (canonical integer bytes, no extra swap, min 10.5g;
default: min(96g, floor(host_total * 0.55)), leaving >= 85 GiB on 183 GiB hosts).
Existing containers keep their settings on reuse; rerun --refresh-containers to
apply a new memory cap. Startup validates the cap and computes an advisory
CUTEAFD_EXPORT_JOBS preview without aborting --dry-run, cache-hit/slot-reuse,
or lock-queued builds; fail-closed export admission runs at lease grant on native
export miss (30 GiB/worker + 32 GiB host reserve, fail-closed < 36 GiB host
allocatable RAM or < 34 GiB effective container cap, default cap 2, explicit
values clamped to safe host and container bounds) and acquires build,export-mem
when CUTEAFD_WIP_BUILD_SLOT=on and peerswarm.toml defines export-mem.
CUTEAFD_WIP_EXPORT_WAIT_S sets how long WIP build/export-mem/seed lease waits
queue before giving up (default 14400 s = 4 h; raise when queueing behind a
longer cold placement export).
CUTEAFD_WIP_BUILD_MAX_RUN_S sets the --max-run lease bound in seconds for
single-step WIP coordinator build leases (default 7500 s, covering the
7200 s inner build timeout plus headroom).
CUTEAFD_WIP_SEED_MAX_RUN_S sets the --max-run lease bound in seconds for
the whole-lifecycle Spark seed hold (default 9000 s = 2.5 h, covering
image/container setup, expert build, and SparkNest staging while enabling
bounded backfill into idle Spark gaps behind multi-resource jobs).
CUTEAFD_WIP_EXPORT_LINEINFO=ON keeps Triton/CuTe DSL source line info for
source-level profiling (SASS-level profiling needs neither).
CUTEAFD_WIP_LIVE_ROW_FAMILIES=glmf,dsv4 (comma-separated) selects the coordinator
namespaces that export zero-waste *_live decode programs for bucketed decode
graphs; unset keeps the default (the qualified glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33)
and empty exports none.
CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT=ON adds the qwen4moe2 programs for
ATTENTION_PLACEMENT=heads to a Qwen4 MoE coordinator build (default OFF).
CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE=ON selects persistent SM120 routed decode
for ERNIE-5.5 Flash K4/K5 MUL1 coordinator packages (default OFF).
CUTEAFD_WIP_V41_MUL1_A8_DECODE=ON adds V4.1 MUL1 routed INT8 decode
programs to the selected RTX and Spark builds (default OFF).
CUTEAFD_WIP_FITQ_DENSE_CODES="fq5p5;fq5" adds the dense core programs of these FITQ
codes (fq0p5..fq1p75, fq2..fq5p5) to a Hy4-flash, GLM Flash, GLM-5.4, Ling-3.3, Qwen4 MoE, NemoChonk or Muse-Glimmer coordinator.
Each code must apply to a selected family.
Unset builds fq6 and plain8 alone.
CUTEAFD_WIP_FITQ_RAGGED="nemochonk_flash" packages ragged (-ragged) routed-expert
sibling exports for the named FITQ 2.0 slot geometries (#1537); unset builds none.
--dry-run prints the resolved hosts, role plan and build invocations without
touching Docker, SSH or any container.

--from-slot NAME first clones an existing slot into a fresh destination slot,
then rebuilds the selected role. For --role coordinator, when
slots/NAME/spark-nest.json points to an existing sealed SparkNest archive, the
clone re-seals and stages it via SparkNest without locking the original build
host; slots without spark-nest.json reuse the source slot's recorded seed
(bounded seed probes find older slots), and a conflicting explicit --seed fails
before cloning. For --role expert or --role both, the Spark half is rebuilt on
any free build host from the pool (or explicit --seed) without touching the
source slot's build host.
This is useful for coordinator-only or expert-only A/B candidates.
For a coordinator-only clone, wip.sh stops only the coordinator process and
keeps resident Spark experts available for fingerprint-checked reuse.
Sealed slots and --from-slot clone targets are immutable per commit:
- Rebuilding the exact same clean commit and build options for the same owner/item
  (or hand-run without PEERSWARM_PEER/PEERSWARM_ITEM_ID, or legacy slot matching
  item_id without a recorded owner) without --from-slot reuses the slot idempotently.
  Clean commits also compare build_key / build options so different families or
  Cargo features on the same HEAD do not silently swap the slot.
- Dirty working trees (<sha> dirty) remain mutable across edit loops (wip.sh prints
  a notice). --recreate checks the named slot's owner/peer (refusing foreign peers
  and refusing unowned slots when PEERSWARM_PEER or PEERSWARM_ITEM_ID is set) before
  clearing this instance's slots/ directory and build caches.
- Building a different commit or clean build options into an existing slot, or
  cloning into an existing destination, fails closed by default and prints the
  deterministic <slot>-<sha8> name. Pass --auto-name to opt in to deriving a fresh
  immutable name (clones still target only a destination that does not exist yet;
  if a --from-slot compile fails before sealing, wip.sh rolls back the newly created
  clone destination). Foreign owners/items always fail closed even with --auto-name.
- --result-json FILE atomically records the resolved slot JSON (slot,
  requested_slot, instance, state_dir, revision, action, auto_named, redirected,
  sealed); live builds also write <state_dir>/slot-resolve-<requested>.json after
  sealing and print a stable WIP_RESOLVED_SLOT=... line. --dry-run uses the exact
  same pure slot resolver and never writes into <state_dir>.
WIP_INSTANCE (environment or config key) isolates containers and caches; unset
keeps the legacy names. WIP_ROOT (environment or config) optionally puts /wip
and source-staging under <cache root>/builds/ on each host; the default is
<cache root>/builds/wip[-WIP_INSTANCE]. Locally the cache root is the PeerSwarm
repository's peerswarm.state/caches; on every Spark and build seed it is that
host's own ~/Developer/cuteafd/peerswarm.state/caches.
--recreate discards only this instance before
creating them again from the configured development images.
--refresh-containers recreates this instance's containers from the configured
development images so bind mounts are re-resolved, while preserving /wip/slots,
/wip/build, /wip/output and /wip/cache.
EOF
}

config="$repo_root/cuteafd.config"
slot=current
role=both
from_slot=
auto_name=0
result_json=
seed_option="${WIP_SEED_HOST:-${WIP_BUILD_SEED:-}}"
seed_explicit=0
recreate=0
refresh_containers=0
dry_run=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --slot)
      slot="${2:?--slot requires a name}"
      shift 2
      ;;
    --role)
      role="${2:?--role requires coordinator, expert, or both}"
      shift 2
      ;;
    --from-slot)
      from_slot="${2:?--from-slot requires a name}"
      shift 2
      ;;
    --auto-name)
      auto_name=1
      shift
      ;;
    --result-json)
      result_json="${2:?--result-json requires a file path}"
      shift 2
      ;;
    --config)
      config="${2:?$1 requires a configuration file}"
      shift 2
      ;;
    --seed)
      seed_option="${2:?--seed requires a host}"
      seed_explicit=1
      shift 2
      ;;
    --recreate)
      recreate=1
      shift
      ;;
    --refresh-containers)
      refresh_containers=1
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      release_die "unknown WIP argument: $1"
      ;;
  esac
done

[[ "$slot" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] ||
  release_die "invalid WIP slot name: $slot"
[[ -z "$from_slot" || "$from_slot" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] ||
  release_die "invalid source WIP slot name: $from_slot"
[[ "$slot" != "$from_slot" ]] || release_die "--from-slot must differ from --slot"
[[ -z "$seed_option" || "$seed_option" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
  release_die "invalid WIP seed host: $seed_option"
release_validate_host_value "WIP_SEED_HOST" "$seed_option"
case "$role" in coordinator|expert|both) ;; *) release_die "--role must be coordinator, expert, or both" ;; esac
((!recreate || !refresh_containers)) ||
  release_die "--recreate and --refresh-containers cannot be combined"
# A fresh coordinator-only slot (0-Spark cards) touches no Spark: no Spark dev
# image, container, process check, build or distribution.
wip_spark_leg=1
[[ "$role" != coordinator || -n "$from_slot" ]] || wip_spark_leg=0

release_load_config "$config"
# Resolve once for direct builds too; explicit card/environment scopes win,
# including an empty expert list or Spark role override.
# Only fixed diagnostics leave the subshell; helper errors may contain Hub/proxy
# details. Disabling tracing prevents Bash from exposing the captured stderr.
wip_config_scopes() (
  { set +x; } 2>/dev/null
  local error reason status=0 scope_spark_count="$SPARK_COUNT"
  local -a scope_sets=()
  # When the caller (e.g. wip-cards.py) already derived every Spark-dependent
  # scope from its cards, the staging config's SPARK_COUNT is the target host
  # union, not a serving TP world; derive family/checkpoint scopes at count 0
  # so a valid multi-card host union never fails single-config TP validation
  # or adds unintended Spark-world variables.
  if [[ -v CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES \
     && -v CUTEAFD_WIP_EXPERT_FAMILIES \
     && -v CUTEAFD_WIP_GENERIC_SPARK_COUNTS \
     && -v CUTEAFD_WIP_SPARK_TP_ROLES ]]; then
    scope_spark_count=0
    scope_sets+=(--set "SPARK_COUNT=0" --set "ERGO_SPARK_EXL3=")
  elif ((RELEASE_SPARK_COUNT_EXPLICIT == 0)); then
    # Automatic Spark selection (#1505): pass available host count instead of an
    # explicit SPARK_COUNT so FITQ 2.0 slot builds follow the same default auto
    # world table as launch-time plan_spark_count (e.g. 6 hosts -> tp4).
    scope_sets+=(--available-sparks "$RELEASE_AVAILABLE_SPARKS")
  else
    scope_sets+=(--set "SPARK_COUNT=$scope_spark_count")
  fi
  { error="$(python3 "$repo_root/scripts/lib/wip_aot_scopes.py" --config "$config" \
    --set "RTX_GPUS=$RTX_GPUS" \
    ${scope_sets[@]+"${scope_sets[@]}"} 2>&1 >&3)"; } 3>&1 || status=$?
  ((status != 0)) || return 0
  case "${error##*$'\n'}" in
    "WIP AOT: CUTEAFD_TEST_PYTHON is set, but its Python is not a file that can be run"|\
    "WIP AOT: "*": CUTEAFD_TEST_PYTHON is set, but its Python is not a file that can be run")
      reason="CUTEAFD_TEST_PYTHON is set, but its Python is not a file that can be run" ;;
    "WIP AOT: CUTEAFD_GATE_VENV is set, but its Python is not a file that can be run"|\
    "WIP AOT: "*": CUTEAFD_GATE_VENV is set, but its Python is not a file that can be run")
      reason="CUTEAFD_GATE_VENV is set, but its Python is not a file that can be run" ;;
    "WIP AOT: ModuleNotFoundError: No module named 'huggingface_hub'"|\
    "WIP AOT: "*": ModuleNotFoundError: No module named 'huggingface_hub'")
      reason="huggingface_hub is missing; set CUTEAFD_TEST_PYTHON to a Python that has it" ;;
    "WIP AOT: no WIP AOT scope mapping for "*)
      reason="unsupported FAMILY in the build config" ;;
    "WIP AOT: FAMILY="*" does not match checkpoint family "*)
      reason="FAMILY in the build config does not match checkpoint metadata" ;;
    "WIP AOT: cannot derive WIP AOT family for "*": checkpoint config.json is missing; download its metadata or set FAMILY in the build config")
      reason="checkpoint config.json is missing; download its metadata or set FAMILY in the build config" ;;
    "WIP AOT: cannot derive WIP AOT expert format for "*)
      reason="cannot derive expert format; download checkpoint config.json with supported quantization metadata" ;;
    "WIP AOT: unsupported checkpoint quantization_config:"*)
      reason="unsupported checkpoint quantization_config in checkpoint metadata" ;;
    "WIP AOT: cannot derive WIP AOT EXL3 codebook for "*)
      reason="cannot derive the EXL3 codebook; check checkpoint metadata and index" ;;
    "WIP AOT: EXPERT_CODEBOOK override is not supported for "*)
      reason="EXPERT_CODEBOOK override is not supported; EXL3 codebook is derived from checkpoint tensor inventory" ;;
    "WIP AOT: unsupported routed EXL3 codebook marker in "*)
      reason="unsupported routed EXL3 codebook marker in checkpoint metadata" ;;
    "WIP AOT: mixed routed EXL3 codebooks "*)
      reason="mixed routed EXL3 codebooks in checkpoint metadata" ;;
    "WIP AOT: incomplete routed EXL3 codebook markers in "*)
      reason="incomplete routed EXL3 codebook markers in checkpoint metadata" ;;
    "WIP AOT: routed EXL3 FITQ experts run on GLM 5.3 Flash and Qwen4 MoE only"*)
      reason="routed EXL3 FITQ experts run on GLM 5.3 Flash and Qwen4 MoE only" ;;
    "WIP AOT: Qwen4 MoE MC EXL3 Spark experts need 1, 2 or 4 Sparks, not "*)
      reason="Qwen4 MoE MC EXL3 Spark experts need 1, 2 or 4 Sparks (got SPARK_COUNT=$scope_spark_count)" ;;
    "WIP AOT: Qwen4 MoE MC "*" experts have no Spark layout yet"*)
      reason="Qwen4 MoE MC routed experts have no Spark layout yet for this package (use SPARK_COUNT=0)" ;;
    "WIP AOT: cannot derive Qwen4 MoE EXL3 width for "*": checkpoint config.json is missing; download its metadata")
      reason="cannot derive Qwen4 MoE EXL3 width: checkpoint config.json is missing; download its metadata" ;;
    "WIP AOT: Qwen4 MoE MC EXL3 experts are K2, K3 or K4, not bits="*)
      reason="Qwen4 MoE MC EXL3 experts must be K2, K3 or K4" ;;
    "WIP AOT: dense Qwen has no Spark layout or dense-FFN offboarding")
      reason="dense Qwen has no Spark layout or dense-FFN offboarding" ;;
    "WIP AOT: dense Qwen WIP AOT scopes require checkpoint config.json")
      reason="dense Qwen WIP AOT scopes require checkpoint config.json" ;;
    "WIP AOT: dense Qwen WIP AOT scopes require qwen3_5 checkpoint geometry")
      reason="dense Qwen WIP AOT scopes require qwen3_5 checkpoint geometry" ;;
    "WIP AOT: unsupported dense Qwen WIP AOT checkpoint geometry "*)
      reason="unsupported dense Qwen WIP AOT checkpoint geometry" ;;
    "WIP AOT: LFM3 is RTX-only and has no Spark layout")
      reason="LFM3 is RTX-only and has no Spark layout" ;;
    "WIP AOT: invalid Spark TP "*)
      reason="invalid Spark TP count (got SPARK_COUNT=$scope_spark_count)" ;;
    "WIP AOT: one WIP slot packages Ling class banks for one Spark count"*)
      reason="one WIP slot packages Ling class banks for one Spark count; build a slot per count" ;;
    "WIP AOT: ERGO_SPARK_EXL3 must be rank or grouped"*)
      reason="ERGO_SPARK_EXL3 must be rank or grouped" ;;
    "WIP AOT: ERGO_SPARK_EXL3=grouped requires an EXL3 Ergo checkpoint")
      reason="ERGO_SPARK_EXL3=grouped requires an EXL3 Ergo checkpoint" ;;
    "WIP AOT: ERGO_SPARK_EXL3=grouped qualifies TP6 only"*)
      reason="ERGO_SPARK_EXL3=grouped qualifies TP6 only (got SPARK_COUNT=$scope_spark_count)" ;;
    "WIP AOT: hy4_flash routed EXL3 checkpoints ship MUL1 only")
      reason="hy4_flash routed EXL3 checkpoints ship MUL1 only" ;;
    "WIP AOT: hy4 routed EXL3 checkpoints ship MUL1 only")
      reason="hy4 routed EXL3 checkpoints ship MUL1 only" ;;
    "WIP AOT: ernie55_flash target AOT requires published EXL3 K4 expert metadata")
      reason="ernie55_flash target AOT requires published EXL3 K4 expert metadata" ;;
    "WIP AOT: ernie55_flash target routed EXL3 checkpoints ship MUL1 only")
      reason="ernie55_flash target routed EXL3 checkpoints ship MUL1 only" ;;
    "WIP AOT: MiMo V2 ("*") routed EXL3 AOT scopes are not supported")
      reason="MiMo V2 routed EXL3 AOT scopes are not supported" ;;
    "WIP AOT: cannot seal coordinator slot for "*)
      reason="cannot seal coordinator slot; check the program manifest and required AOT exports" ;;
    "WIP AOT: cannot seal Spark expert slot for "*)
      reason="cannot seal Spark expert slot; check the program manifest and required AOT exports" ;;
    "WIP AOT: [Errno "*)
      reason="could not read config or checkpoint metadata; check paths and permissions" ;;
    *)
      reason="helper diagnostic withheld; run scripts/lib/wip_aot_scopes.py --config CONFIG_PATH --set SPARK_COUNT=N --set RTX_GPUS=N locally for details (its output may contain private values)" ;;
  esac
  release_die "could not derive WIP AOT scopes: $reason"
)
wip_scopes="$(wip_config_scopes)" || exit

wip_scope_summary=()
while IFS='=' read -r key value; do
  if [[ "$key" == CUTEAFD_WIP_PROGRAM_FAMILY ]]; then
    wip_program_family="$value"
    continue
  fi
  [[ -v "$key" ]] || printf -v "$key" '%s' "$value"
  export "$key"
  wip_scope_summary+=("$key=${!key}")
done <<<"$wip_scopes"
audio_aot="${CUTEAFD_WIP_AUDIO_AOT:-OFF}"
case "$audio_aot" in ON|OFF) ;; *) release_die "CUTEAFD_WIP_AUDIO_AOT must be ON or OFF, got: $audio_aot" ;; esac
# Re-read after scope resolution, which derives it for families whose cards need
# BF16-input FP8 siblings (#516); an explicit value set before resolution wins.
bf16_families="${CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES:-}"
[[ -z "$bf16_families" || "$bf16_families" =~ $bf16_family_pattern ]] ||
  release_die "CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES must be a semicolon list of mimo, mimop, mimof, glm, glmf, qwen4 or step5"
case "${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}" in
  OFF) ;;
  ON)
    [[ "${CUTEAFD_WIP_EXL3_AOT:-ON}" == ON ]] ||
      release_die "CUTEAFD_WIP_V41_MUL1_A8_DECODE=ON requires EXL3 AOT"
    ;;
  *) release_die "CUTEAFD_WIP_V41_MUL1_A8_DECODE must be ON or OFF" ;;
esac
case "${CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT:-OFF}" in
  OFF) ;;
  ON)
    [[ "$role" != expert && "${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}" == ON ]] ||
      release_die "CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT=ON requires a coordinator build with CUTEAFD_WIP_QWEN4_MOE_AOT=ON"
    wip_scope_summary+=("CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT=ON")
    ;;
  *) release_die "CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT must be ON or OFF" ;;
esac
case "${CUTEAFD_WIP_NANO_REPLY:-OFF}" in
  OFF) ;;
  ON)
    [[ "$role" != coordinator && -z "$from_slot" && "${CUTEAFD_WIP_EXPERT_FAMILIES:-}" == nemochonk_nano:mxfp4 ]] ||
      release_die "CUTEAFD_WIP_NANO_REPLY requires a fresh Nano MXFP4 expert or both build"
    ;;
  *) release_die "CUTEAFD_WIP_NANO_REPLY must be ON or OFF" ;;
esac
# Private qualification is an addition to the full coordinator table, never a slot copy.
case "${CUTEAFD_WIP_ERGO_BMS:-OFF}" in
  OFF) ;;
  ON)
    [[ ( "$role" == coordinator || "$role" == both ) && -z "$from_slot" && "${wip_program_family:-}" == ergo &&
       "$RTX_GPUS" == 1 && "${CUTEAFD_WIP_ERGO_AOT:-OFF}" == ON ]] ||
      release_die "CUTEAFD_WIP_ERGO_BMS requires a TP1 Ergo --role coordinator or both build without --from-slot"
    ;;
  *) release_die "CUTEAFD_WIP_ERGO_BMS must be ON or OFF" ;;
esac
case "${CUTEAFD_WIP_FITQ2_NON128_AOT:-OFF}" in
  ON|OFF) ;;
  *) release_die "CUTEAFD_WIP_FITQ2_NON128_AOT must be ON or OFF" ;;
esac
case "${CUTEAFD_WIP_FITQ2_VISION_AOT:-OFF}" in
  OFF) ;;
  ON)
    [[ "${CUTEAFD_WIP_VISION_ATTENTION_AOT:-OFF}" == ON ]] ||
      release_die "CUTEAFD_WIP_FITQ2_VISION_AOT=ON requires CUTEAFD_WIP_VISION_ATTENTION_AOT=ON"
    ;;
  *) release_die "CUTEAFD_WIP_FITQ2_VISION_AOT must be ON or OFF" ;;
esac
# Live-row namespaces (*_live decode programs, #300): forwarded to the coordinator
# leg only when set, so an unset build's environment, slot key and native key
# are unchanged (the build then passes CMake its default, glmf).
wip_live_row_env=()
if [[ -v CUTEAFD_WIP_LIVE_ROW_FAMILIES ]]; then
  [[ "$CUTEAFD_WIP_LIVE_ROW_FAMILIES" =~ ^([a-z][a-z0-9_]*([,;][a-z][a-z0-9_]*)*)?$ ]] ||
    release_die "CUTEAFD_WIP_LIVE_ROW_FAMILIES must be a comma-separated list of live-row namespaces, got: $CUTEAFD_WIP_LIVE_ROW_FAMILIES"
  wip_live_row_env=(-e "CUTEAFD_WIP_LIVE_ROW_FAMILIES=$CUTEAFD_WIP_LIVE_ROW_FAMILIES")
fi
echo "WIP AOT scopes ($wip_program_family): ${wip_scope_summary[*]}"
case "${CUTEAFD_RELEASE_DEV_IMAGE_SOURCE:-registry}" in registry|build) ;; *) release_die "CUTEAFD_RELEASE_DEV_IMAGE_SOURCE must be registry or build" ;; esac
release_validate_wip_instance
release_need docker
release_need ssh
release_need rsync
release_need python3
release_need sha256sum
release_need install
release_need nvidia-smi

mapfile -t wip_hosts < <(release_spark_values HOST)
# A coordinator-only clone of a config with no active Sparks (0-Spark cards)
# also skips the Spark leg: nothing to clone, rebuild or reach.
((${#wip_hosts[@]})) || [[ "$role" != coordinator ]] || wip_spark_leg=0
((${#wip_hosts[@]} || !wip_spark_leg)) || release_die "configuration has no active Spark hosts"
[[ "${#wip_hosts[@]}" == "$SPARK_COUNT" ]] ||
  release_die "SPARK_COUNT=$SPARK_COUNT does not match ${#wip_hosts[@]} configured Spark hosts"
# The seed builds the Spark slot; the configured Sparks (wip_hosts) serve it.
# A seed outside them is a build host only: it gets the build
# container, never a serving one, and is never a distribution target. Every
# host that holds this instance's Spark WIP container is wip_container_hosts.
if ((RELEASE_WIP_BUILD_SEED_EXPLICIT)); then seed_option="${seed_option:-$WIP_BUILD_SEED}"; fi
wip_seed_from_option=0
[[ -z "$seed_option" ]] || wip_seed_from_option=1
# The first serving host is only a hint for legacy slot probes. A new build
# without a site override requests a counted Spark, even on a custom topology.
seed_host="${seed_option:-${wip_hosts[0]:-}}"
if [[ "$role" == coordinator ]]; then
  # Preserve legacy probes for a retained expert half without a seed record.
  seed_host="${seed_option:-$WIP_BUILD_SEED}"
fi
wip_target_hosts=()
wip_seed_serves=0
for host in "${wip_hosts[@]}"; do
  if [[ "$host" == "$seed_host" ]]; then wip_seed_serves=1; else wip_target_hosts+=("$host"); fi
done
wip_container_hosts=("${wip_hosts[@]}")
((wip_seed_serves)) || wip_container_hosts=("$seed_host" "${wip_hosts[@]}")

# Opt-in Spark expert roles for the WIP slot. Shared slots
# derive coverage from the release role configuration; an explicit empty
# override keeps the legacy TP4-only escape hatch.
wip_spark_tp_roles="$(release_spark_tp_roles_canonical \
  "${CUTEAFD_WIP_SPARK_TP_ROLES-$(release_spark_tp_roles_default)}" \
  CUTEAFD_WIP_SPARK_TP_ROLES)"

# wip-coordinator-memory-budget:start
wip_coordinator_native_locks() {
  if [[ "${CUTEAFD_WIP_BUILD_SLOT:-off}" != on ]]; then
    return 0
  fi
  local ps_root
  ps_root="$(peerswarm_repo_root)"
  if python3 "$repo_root/scripts/lib/wip_export_memory.py" has-resource "$ps_root" export-mem; then
    printf 'build,export-mem\n'
  else
    printf 'build\n'
  fi
}

wip_resolve_coordinator_memory_budget() {
  local existing_mem="${1:-}"
  local -a budget_args=(
    "--memory-limit=${CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT:-}"
    "--export-jobs=${CUTEAFD_EXPORT_JOBS:-}"
    "--container-memory-bytes=$existing_mem"
    --no-export-admission
  )
  local plan_line status=0
  plan_line="$(python3 "$repo_root/scripts/lib/wip_export_memory.py" plan "${budget_args[@]}")" || status=$?
  ((status == 0)) || exit "$status"
  IFS='|' read -r \
    wip_coordinator_memory_limit_bytes \
    wip_coordinator_memory_limit_gib \
    wip_coordinator_memory_limit_source \
    wip_host_total_gib \
    wip_host_allocatable_gib \
    wip_coordinator_export_jobs \
    wip_coordinator_export_max_safe \
    wip_coordinator_export_clamped \
    wip_coordinator_export_clamp_reason \
    wip_coordinator_export_blocked_reason <<<"$plan_line"
  wip_coordinator_memory_args=(
    --memory "$wip_coordinator_memory_limit_bytes"
    --memory-swap "$wip_coordinator_memory_limit_bytes"
  )
}
# wip-coordinator-memory-budget:end

wip_resolve_coordinator_memory_budget

wip_requested_slot="$slot"
wip_slot_action="fresh"
wip_slot_auto_named=0
wip_slot_redirected=0
wip_slot_resolution_note=""
wip_target_revision=""
wip_options_build_key=""
# An explicit empty list leaves Spark-only packages out of the coordinator.
# Resolve once so slot reuse and the Docker build see the same family list.
wip_coordinator_expert_families="${CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES-${CUTEAFD_WIP_EXPERT_FAMILIES:-}}"

case "${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}" in
  OFF) ;;
  ON)
    [[ "$role" != expert && "${CUTEAFD_WIP_EXL3_AOT:-ON}" == ON && ";${wip_coordinator_expert_families//,/;};" == *";ernie55f:exl3-k45-mul1;"* ]] ||
      release_die "CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE=ON requires an ERNIE K4/K5 MUL1 coordinator package"
    ;;
  *) release_die "CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE must be ON or OFF" ;;
esac

wip_print_build_key_inputs() {
  local rev="$1" cfg_path="$2" host_isa="$3" key local_name
  # The commit, not only its tree: the slot's BUILD_IDENTITY.json and source
  # revision stamp name it (report footers, console). Gitlinks pin submodules.
  printf 'schema 1\ncommit %s\ntree %s\n' "$rev" "$(git -C "$repo_root" rev-parse 'HEAD^{tree}')"
  git -C "$repo_root" ls-tree -r HEAD | awk '$2 == "commit" {print $3, $4}'
  printf 'config %s\n' "$(sha256sum "$cfg_path" | awk '{print $1}')"
  printf 'toolchain %s caches %s\n' "$wip_toolchain_hash" "${CUTEAFD_BUILD_CACHES:-on}"
  # Host CPU targets: the coordinator slot builds the ISA this host runs, so a
  # slot built on an AVX-512 host is never adopted by an AVX2-only one.
  printf 'host-isa coordinator %s spark grace\n' "$host_isa"
  printf 'spark-tp-roles %s\nbf16 %s\naudio %s\n' "$wip_spark_tp_roles" "$bf16_families" "$audio_aot"
  printf 'CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES=%s\n' "$wip_coordinator_expert_families"
  for key in EXL3_AOT NVFP4_AOT DSV4_MAX_CONTEXT DSV4_AOT GLM_AOT GLM54_AOT CONTEXT_SPLIT_AOT MIMO_AOT MIMO_GEOMETRIES \
    GLMF_AOT GLMF_WIDE_DECODE_ROWS QWEN4_AOT QWEN_DENSE_AOT STEP5_AOT KIMIK3_AOT ML4_AOT MINIMAX_AOT INKLING2_AOT INKLING2_MINI_AOT HY4F_AOT HY4_AOT ERNIE55F_AOT LFM3_AOT LING33_AOT ERGO_AOT QWEN4_MOE_AOT NEMOCHONK_AOT MUSE_GLIMMER_AOT EXPERT_FAMILIES GENERIC_SPARK_COUNTS \
    VISION_ATTENTION_AOT V41_AOT CARGO_FEATURES; do
    [[ "$key" != GLM54_AOT || "${CUTEAFD_WIP_GLM54_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != LING33_AOT || "${CUTEAFD_WIP_LING33_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != KIMIK3_AOT || "${CUTEAFD_WIP_KIMIK3_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != ML4_AOT || "${CUTEAFD_WIP_ML4_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != INKLING2_AOT || "${CUTEAFD_WIP_INKLING2_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != INKLING2_MINI_AOT || "${CUTEAFD_WIP_INKLING2_MINI_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != HY4F_AOT || "${CUTEAFD_WIP_HY4F_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != HY4_AOT || "${CUTEAFD_WIP_HY4_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != ERNIE55F_AOT || "${CUTEAFD_WIP_ERNIE55F_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != LFM3_AOT || "${CUTEAFD_WIP_LFM3_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != ERGO_AOT || "${CUTEAFD_WIP_ERGO_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != QWEN4_MOE_AOT || "${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != NEMOCHONK_AOT || "${CUTEAFD_WIP_NEMOCHONK_AOT:-OFF}" != OFF ]] || continue
    [[ "$key" != MUSE_GLIMMER_AOT || "${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF}" != OFF ]] || continue
    local_name="CUTEAFD_WIP_$key"
    printf '%s=%s\n' "$local_name" "${!local_name:-<default>}"
  done
  # Keyed only when set away from its default, so every existing slot keeps its build key.
  [[ "${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}" != ON ]] || printf 'CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE=ON\n'
  [[ "${CUTEAFD_WIP_HY4F_LIVE_CORE:-OFF}" == OFF ]] || printf 'CUTEAFD_WIP_HY4F_LIVE_CORE=%s\n' "$CUTEAFD_WIP_HY4F_LIVE_CORE"
  [[ "${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}" != ON ]] || printf 'CUTEAFD_WIP_V41_MUL1_A8_DECODE=ON\n'
  [[ "${CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT:-OFF}" != ON ]] || printf 'CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT=ON\n'
  local default_fitq_a8_decode="qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33;v41_fitq"
  [[ "${CUTEAFD_WIP_FITQ_A8_DECODE-$default_fitq_a8_decode}" == "$default_fitq_a8_decode" ]] || printf 'CUTEAFD_WIP_FITQ_A8_DECODE=%s\n' "$CUTEAFD_WIP_FITQ_A8_DECODE"
  [[ -z "${CUTEAFD_WIP_FITQ_RAGGED:-}" ]] || printf 'CUTEAFD_WIP_FITQ_RAGGED=%s\n' "$CUTEAFD_WIP_FITQ_RAGGED"
  [[ -z "${CUTEAFD_WIP_FITQ_DENSE_CODES:-}" ]] || printf 'CUTEAFD_WIP_FITQ_DENSE_CODES=%s\n' "$CUTEAFD_WIP_FITQ_DENSE_CODES"
  # The immutable slot identifies the pair. Toggling BMS requires a fresh
  # slot even though the Spark role can reuse its ordinary native cache.
  [[ "${CUTEAFD_WIP_NANO_REPLY:-OFF}" != ON ]] || printf 'CUTEAFD_WIP_NANO_REPLY=ON\n'
  [[ "${CUTEAFD_WIP_ERGO_BMS:-OFF}" != ON ]] || printf 'CUTEAFD_WIP_ERGO_BMS=ON\n'
  [[ "${CUTEAFD_WIP_FITQ2_NON128_AOT:-OFF}" != ON ]] || printf 'CUTEAFD_WIP_FITQ2_NON128_AOT=ON\n'
  [[ "${CUTEAFD_WIP_FITQ2_VISION_AOT:-OFF}" != ON ]] || printf 'CUTEAFD_WIP_FITQ2_VISION_AOT=ON\n'
  [[ ! -v CUTEAFD_WIP_LIVE_ROW_FAMILIES ]] || printf 'CUTEAFD_WIP_LIVE_ROW_FAMILIES=%s\n' "$CUTEAFD_WIP_LIVE_ROW_FAMILIES"
}

wip_compute_options_build_key() {
  local rev="$1" cfg_path="$2" host_isa=""
  wip_options_build_key=""
  [[ "$rev" != *dirty* && "$rev" != unknown && -z "$from_slot" ]] || return 0
  git -C "$repo_root" rev-parse 'HEAD^{tree}' >/dev/null 2>&1 || return 0
  [[ -f "$cfg_path" ]] || return 0
  if ! declare -F cuteafd_host_isa_list >/dev/null 2>&1 && [[ -f "$repo_root/scripts/build/host-isa.sh" ]]; then
    source "$repo_root/scripts/build/host-isa.sh"
  fi
  if declare -F cuteafd_host_isa_list >/dev/null 2>&1; then
    host_isa="$(cuteafd_host_isa_list wip "${CUTEAFD_WIP_HOST_ISA:-}" 2>/dev/null || true)"
    host_isa="${host_isa//$'\n'/ }"
  fi
  [[ -n "$host_isa" ]] || return 0
  wip_options_build_key="$(wip_print_build_key_inputs "$rev" "$cfg_path" "$host_isa" | sha256sum | awk '{print $1}')"
}

wip_resolve_slot_target() {
  local target_state_dir="$1" res status=0
  wip_target_revision="$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || echo unknown)"
  [[ -z "$(git -C "$repo_root" status --porcelain --untracked-files=no 2>/dev/null || true)" ]] || wip_target_revision+=" dirty"
  wip_compute_options_build_key "$wip_target_revision" "$RELEASE_CONFIG"
  local -a args=(
    "$repo_root/scripts/lib/wip_slot_lifecycle.py" resolve-slot
    --state-dir "$target_state_dir"
    --cache-root "$(cuteafd_cache_root)"
    --instance "${WIP_INSTANCE:-}"
    --slot "$wip_requested_slot"
    --from-slot "${from_slot:-}"
    --revision "$wip_target_revision"
    --role "$role"
    --base-build-key "${wip_options_build_key:-}"
    --owner "${PEERSWARM_PEER:-}"
    --item-id "${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}"
    --task "${CUTEAFD_WIP_TASK:-}"
  )
  if ((auto_name)); then
    args+=(--auto-name)
  fi
  if ((recreate)); then
    args+=(--recreate)
  fi
  res="$(python3 "${args[@]}")" || status=$?
  ((status == 0)) || exit "$status"
  local parsed resolved_slot action is_auto_named redirected reason
  parsed="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); r=" ".join(str(d.get("reason") or "").split()); print("\t".join([d["slot"], d["action"], str(int(bool(d["auto_named"]))), str(int(bool(d["redirected"]))), r]))' "$res")"
  IFS=$'\t' read -r resolved_slot action is_auto_named redirected reason <<<"$parsed"
  slot="$resolved_slot"
  wip_slot_action="$action"
  wip_slot_auto_named="$is_auto_named"
  wip_slot_redirected="$redirected"
  if [[ -n "$from_slot" ]]; then
    if ((redirected)); then
      wip_slot_resolution_note="clone from $from_slot -> $action (from $wip_requested_slot${reason:+; $reason})"
    else
      wip_slot_resolution_note="clone from $from_slot -> $action"
    fi
  elif ((redirected)); then
    wip_slot_resolution_note="$action (from $wip_requested_slot${reason:+; $reason})"
  else
    wip_slot_resolution_note="$action"
  fi
  if [[ "$wip_target_revision" == *" dirty" ]]; then
    echo "# note: dirty working tree — slot $slot is mutable across edit loops"
  fi
}

wip_write_slot_result_file() {
  local out_path="$1" target_state_dir="$2" is_dry="$3" is_sealed="$4"
  local -a args=(
    "$repo_root/scripts/lib/wip_slot_lifecycle.py" write-slot-result
    --output "$out_path"
    --state-dir "$target_state_dir"
    --instance "${WIP_INSTANCE:-}"
    --slot "$slot"
    --requested-slot "${CUTEAFD_WIP_REQUESTED_SLOT:-$wip_requested_slot}"
    --from-slot "${from_slot:-}"
    --role "$role"
    --revision "${source_revision:-$wip_target_revision}"
    --action "$wip_slot_action"
    --owner "${PEERSWARM_PEER:-}"
    --item-id "${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}"
    --task "${CUTEAFD_WIP_TASK:-}"
  )
  ((wip_slot_auto_named)) && args+=(--auto-named)
  ((wip_slot_redirected)) && args+=(--redirected)
  ((is_dry)) && args+=(--dry-run)
  ((is_sealed)) && args+=(--sealed)
  python3 "${args[@]}"
}

wip_spark_prefer=""
wip_spark_prefer_resolved=0
wip_resolve_spark_prefer() {
  wip_spark_prefer=""
  wip_spark_prefer_resolved=1
  [[ -n "${CUTEAFD_WIP_SPARK_PREFER:-}" ]] || return 0
  local ps_root ps_toml
  ps_root="$(peerswarm_repo_root 2>/dev/null || true)"
  ps_toml="${ps_root:+$ps_root/peerswarm.toml}"
  [[ -n "$ps_toml" && -f "$ps_toml" ]] || ps_toml="${repo_root:+$repo_root/peerswarm.toml}"
  wip_spark_prefer="$(python3 "$repo_root/scripts/build/spark-seed-schedule.py" resolve-wip-prefer \
    --peerswarm-toml="${ps_toml:-}" --prefer="$CUTEAFD_WIP_SPARK_PREFER")" || return 2
}
wip_resolve_spark_prefer || exit 2

if ((dry_run)); then
  wip_dry_root="${WIP_ROOT:-$(cuteafd_cache_root)/builds/wip${WIP_INSTANCE:+-$WIP_INSTANCE}}"
  wip_resolve_slot_target "$wip_dry_root"
  if [[ -n "$result_json" ]]; then
    wip_write_slot_result_file "$result_json" "$wip_dry_root" 1 0
  fi
  echo "WIP dry-run passed; no container, image, SSH or build operation was performed."
  echo "  config: $RELEASE_CONFIG"
  echo "  slot: $slot (role $role${wip_slot_resolution_note:+; $wip_slot_resolution_note})"
  echo "WIP_RESOLVED_SLOT=$slot requested=$wip_requested_slot instance=${WIP_INSTANCE:-} action=$wip_slot_action auto_named=$wip_slot_auto_named revision=$wip_target_revision"
  echo "  PeerSwarm item: ${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-<unset>}}"
  echo "  containers: $(release_wip_container coordinator), $(release_wip_container spark-expert)"
  echo "  WIP root: ${WIP_ROOT:-$(cuteafd_cache_root)/builds/wip${WIP_INSTANCE:+-$WIP_INSTANCE}}"
  echo "  coordinator memory limit: ${wip_coordinator_memory_limit_gib} GiB (--memory ${wip_coordinator_memory_limit_bytes} --memory-swap ${wip_coordinator_memory_limit_bytes}; ${wip_coordinator_memory_limit_source}, host total ${wip_host_total_gib} GiB)"
  if [[ "$role" != expert ]]; then
    wip_dry_native_locks="$(wip_coordinator_native_locks)"
    if [[ -n "${wip_coordinator_export_blocked_reason:-}" ]]; then
      echo "  coordinator export jobs (advisory preview; enforced at native export lease grant): blocked at current budget (host allocatable ${wip_host_allocatable_gib} GiB; native export miss would fail closed: ${wip_coordinator_export_blocked_reason})"
    else
      wip_dry_clamp_note=""
      [[ "${wip_coordinator_export_clamped:-0}" != 1 ]] ||
        wip_dry_clamp_note="; clamped from ${CUTEAFD_EXPORT_JOBS}: ${wip_coordinator_export_clamp_reason}"
      echo "  coordinator export jobs (advisory preview; enforced at native export lease grant): ${wip_coordinator_export_jobs} (max safe ${wip_coordinator_export_max_safe}, host allocatable ${wip_host_allocatable_gib} GiB${wip_dry_clamp_note})"
    fi
    echo "  coordinator native export locks: ${wip_dry_native_locks:-<none (CUTEAFD_WIP_BUILD_SLOT=off)>}"
  fi
  echo "  Spark leg: $( ((wip_spark_leg)) && echo on || echo off)"
  echo "  Spark hosts (${#wip_hosts[@]}): $(IFS=,; echo "${wip_hosts[*]}")"
  if ((wip_spark_leg && !seed_explicit)) && [[ "$role" != coordinator ]] &&
     { (( ${wip_seed_from_option:-1} == 0 )) || ! release_is_lan_seed "$seed_host"; }; then
    echo "  seed host: sparks:1 (assigned at grant)"
    [[ -z "$wip_spark_prefer" ]] || echo "  seed preference: $wip_spark_prefer"
    echo "  Spark targets: serving hosts excluding the granted seed"
  else
    echo "  seed host: $seed_host ($( ((wip_seed_serves)) && echo serving || echo build-only), transfer ${CUTEAFD_WIP_SEED_TRANSFER:-auto}${WIP_SEED_ADDR:+ via $WIP_SEED_ADDR})"
    echo "  Spark targets (${#wip_target_hosts[@]}): $(IFS=,; echo "${wip_target_hosts[*]}")"
  fi
  echo "  V41 Spark expert roles: ${wip_spark_tp_roles:-<legacy TP4 only>}"
  echo "  EXL3 AOT: ${CUTEAFD_WIP_EXL3_AOT:-ON}; NVFP4 AOT: ${CUTEAFD_WIP_NVFP4_AOT:-ON}"
  echo "  V4.1 AOT: ${CUTEAFD_WIP_V41_AOT:-OFF}; vision attention AOT: ${CUTEAFD_WIP_VISION_ATTENTION_AOT:-OFF}"
  [[ "${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}" != ON ]] || echo "  ERNIE persistent decode enabled"
  echo "  V4.1 MUL1 INT8 decode: ${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}"
  echo "  Audio AOT: $audio_aot"
  echo "  FP8 BF16-input siblings: ${bf16_families:-<none>}"
  echo "  Live-row families: ${CUTEAFD_WIP_LIVE_ROW_FAMILIES-<default glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33>}"
  cuteafd_build_cache_docker_args "${WIP_ROOT:-$(cuteafd_cache_root)/builds/wip${WIP_INSTANCE:+-$WIP_INSTANCE}}" /wip/home "$wip_toolchain_hash" dry >/dev/null
  echo "  Spark cache plan (host HOME template; states/admission and uid rechecked on each Spark, no SSH):"
  cuteafd_build_cache_docker_args "${WIP_ROOT:-$(cuteafd_cache_root)/builds/wip${WIP_INSTANCE:+-$WIP_INSTANCE}}" /wip/home "$wip_toolchain_hash" dry aarch64 >/dev/null
  exit 0
fi

# The seed Spark's lock: rhea, moa and the LAN-only build seeds have their own;
# a pool Spark uses its concrete lock once peerswarm.toml defines it, else sparks.
wip_seed_lock() {
  if [[ -n "${wip_counted_seed:-}" ]]; then
    # An automatic build or its recorded source requires concrete fabric locks.
    printf '%s\n' "$1"
    return
  fi
  case "$1" in
    rhea|moa) printf '%s\n' "$1" ;;
    *)
      if release_is_lan_seed "$1"; then
        printf '%s\n' "$1"
      elif [[ -n "${repo_root:-}" && -f "$repo_root/scripts/lib/wip_export_memory.py" ]] &&
           python3 "$repo_root/scripts/lib/wip_export_memory.py" has-resource "$(peerswarm_repo_root)" "$1" 2>/dev/null; then
        printf '%s\n' "$1"
      else
        printf 'sparks\n'
      fi
      ;;
  esac
}

# Concrete resource tokens for a full exclusive Spark lock (member plus any
# companion locks such as kakapo-gpu / cassowary-gpu). Reads
# resources.pools.sparks.member_companions from peerswarm.toml when present,
# falling back to ${host}-gpu for dual-use lan_seeds (kakapo/cassowary).
wip_spark_lock_tokens() {
  local host="$1" lock comp
  lock="$(wip_seed_lock "$host")"
  printf '%s\n' "$lock"
  if [[ "$lock" == "$host" ]]; then
    local ps_root toml comps=""
    ps_root="$(peerswarm_repo_root 2>/dev/null || true)"
    toml="${ps_root:+$ps_root/peerswarm.toml}"
    if [[ -n "$toml" && -f "$toml" ]]; then
      comps="$(python3 - "$toml" "$host" <<'PYCOMP' 2>/dev/null || true
import sys, tomllib
with open(sys.argv[1], "rb") as fh:
    cfg = tomllib.loads(fh.read().decode("utf-8"))
comps = cfg.get("resources", {}).get("pools", {}).get("sparks", {}).get("member_companions", {}).get(sys.argv[2], [])
for c in comps:
    if isinstance(c, str) and c:
        print(c)
PYCOMP
      )"
    elif release_is_lan_seed "$host"; then
      comps="${host}-gpu"
    fi
    while IFS= read -r comp; do
      [[ -n "$comp" ]] && printf '%s\n' "$comp"
    done <<<"$comps"
  fi
}

# Canonical comma-separated full member+companion lock list for one or more Sparks.
wip_spark_full_lock_csv() {
  local host tok
  local -a tokens=()
  for host in "$@"; do
    [[ -n "$host" ]] || continue
    while IFS= read -r tok; do
      [[ -n "$tok" ]] && tokens+=("$tok")
    done < <(wip_spark_lock_tokens "$host")
  done
  ((${#tokens[@]})) || return 0
  printf '%s\n' "${tokens[@]}" | sort -u | paste -sd, -
}

# Full exclusive member+companion arguments for `peerswarm resource exec` on one
# or more Sparks (`--locks`, `<csv>`, `--exclusive`, one token per line).
wip_spark_full_lock_args() {
  local csv
  csv="$(wip_spark_full_lock_csv "$@")"
  [[ -n "$csv" ]] || return 1
  printf '%s\n' --locks "$csv" --exclusive
}

# Only fresh expert builds can move. Coordinator retries and retained
# --from-slot halves have a specific source, even without an explicit --seed.
wip_auto_fabric_seed() {
  ((seed_explicit == 0)) && [[ "${role:-}" != coordinator ]] &&
    { (( ${wip_seed_from_option:-1} == 0 )) || ! release_is_lan_seed "$1"; }
}

wip_seed_needs_lease() {
  release_is_lan_seed "$1" || [[ "$1" == "${wip_counted_seed:-}" ]]
}

wip_host_is_serving_spark() {
  local target="$1" h
  for h in ${wip_hosts[@]+"${wip_hosts[@]}"}; do
    [[ "$h" != "$target" ]] || return 0
  done
  return 1
}

# A host in wip_container_hosts / wip_image_host requires the active build-seed
# lease whenever it is acting as a leased build seed (or is not a configured
# serving Spark). Dual-use serving Sparks (kakapo/cassowary in wip_hosts) that
# are not the active build seed — or when wip_from_slot_nest_source=1 skips the
# build seed entirely — follow the same serving-target contract as ostrich..moa.
wip_container_host_needs_seed_lease() {
  local host="$1"
  wip_seed_needs_lease "$host" || return 1
  if wip_host_is_serving_spark "$host" &&
     { (( ${wip_from_slot_nest_source:-0} == 1 )) || [[ "$host" != "${seed_host:-}" ]]; }; then
    return 1
  fi
  return 0
}

# The requested seed is only a placement preference until a grant is published.
# No pool pick or SSH probe precedes the grant. The actual winner is frozen
# before computing any remote path, image ID, transport or container list.
wip_set_seed_host() {
  local selected="$1" host
  [[ "$selected" == "$seed_host" ]] || unset WIP_SEED_ADDR
  seed_host="$selected"
  wip_seed_serves=0
  wip_target_hosts=()
  for host in "${wip_hosts[@]}"; do
    if [[ "$host" == "$seed_host" ]]; then wip_seed_serves=1; else wip_target_hosts+=("$host"); fi
  done
  wip_container_hosts=("${wip_hosts[@]}")
  ((wip_seed_serves)) || wip_container_hosts=("$seed_host" "${wip_hosts[@]}")
}

wip_clone_created_slot=0
wip_clone_created_remote_hosts=()
wip_clone_created_remote_roots=()
wip_clone_created_nest_archive=""
wip_build_sealed=0

wip_rollback_failed_clone() {
  local skip_remote="${1:-0}"
  (( ${wip_clone_created_slot:-0} == 1 && ${wip_build_sealed:-0} == 0 )) || return 0
  wip_clone_created_slot=0
  if [[ -n "${state_dir:-}" && "${state_dir:-}" != / && "${slot:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; then
    local owner_file="$state_dir/slot-owners/$slot" recorded_gen=""
    if [[ -f "$owner_file" && ! -L "$owner_file" ]]; then
      IFS= read -r recorded_gen <"$owner_file" || true
      recorded_gen="${recorded_gen%$'\r'}"
    fi
    if [[ -z "${wip_generation:-}" || "$recorded_gen" != "$wip_generation" ]]; then
      echo "WIP: skipped local rollback of $state_dir/slots/$slot (slot-owners generation '${recorded_gen:-<missing>}' != '${wip_generation:-<unset>}')" >&2
    else
      if [[ -d "$state_dir/slots/$slot" && ! -L "$state_dir/slots/$slot" ]]; then
        rm -rf -- "$state_dir/slots/$slot" 2>/dev/null || true
      fi
      if [[ -n "${wip_clone_created_nest_archive:-}" || "${wip_nest_staged:-0}" == 1 ]]; then
        if declare -F wip_nest_rm_path >/dev/null 2>&1; then
          wip_nest_rm_path "$(wip_nest_slot_dir "$slot")" || true
        fi
        wip_clone_created_nest_archive=""
      fi
      rm -f -- "$owner_file" "$state_dir/slot-owners/$slot.meta.json" 2>/dev/null || true
      echo "WIP: rolled back failed --from-slot clone destination $state_dir/slots/$slot" >&2
    fi
  fi
  local idx host rroot rb_out rb_rc remote_gen
  for idx in "${!wip_clone_created_remote_hosts[@]}"; do
    host="${wip_clone_created_remote_hosts[$idx]}"
    rroot="${wip_clone_created_remote_roots[$idx]}"
    [[ -n "$host" && -n "$rroot" && "$rroot" != / && "${slot:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || continue
    if ((skip_remote != 0)) ||
       { [[ "$host" == "${wip_counted_seed:-}" && -z "${wip_build_resource_pid:-}" ]]; } ||
       { [[ -n "${wip_build_resource_dir:-}" ]] &&
         { [[ -f "$wip_build_resource_dir/expired" || -f "$wip_build_resource_dir/lost" || -f "$wip_build_resource_dir/exit-code" ]] ||
           { [[ -n "${wip_build_resource_pid:-}" ]] && ! kill -0 "$wip_build_resource_pid" 2>/dev/null; }; }; }; then
      echo "WIP: skipped remote rollback of $host:$rroot/slots/$slot (lease expired/released; deferring remote clone cleanup to leased GC)" >&2
      continue
    fi
    if [[ -z "${wip_generation:-}" ]]; then
      echo "WIP: skipped remote rollback of $host:$rroot/slots/$slot (wip_generation is unset)" >&2
      continue
    fi
    rb_rc=0
    rb_out="$(
      timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" bash -s -- "$rroot" "$slot" "$wip_generation" <<'ROLLBACK' 2>&1
set -euo pipefail
rroot="$1"; slot="$2"; expected_gen="$3"
[[ -n "$rroot" && "$rroot" != / && "$slot" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ && -n "$expected_gen" ]] || exit 0
owner_file="$rroot/slot-owners/$slot"
recorded_gen=""
if [[ -f "$owner_file" && ! -L "$owner_file" ]]; then
  IFS= read -r recorded_gen <"$owner_file" || true
  recorded_gen="${recorded_gen%$'\r'}"
fi
if [[ "$recorded_gen" != "$expected_gen" ]]; then
  echo "SKIP_GEN:${recorded_gen:-<missing>}"
  exit 0
fi
if [[ -d "$rroot/slots/$slot" && ! -L "$rroot/slots/$slot" ]]; then
  rm -rf -- "$rroot/slots/$slot"
fi
rm -f -- "$owner_file" "$rroot/slot-owners/$slot.meta.json"
echo "ROLLED_BACK"
ROLLBACK
    )" || rb_rc=$?
    if (( rb_rc != 0 )); then
      echo "WIP: WARNING: remote rollback of failed --from-slot clone destination $host:$rroot/slots/$slot failed (ssh exit $rb_rc${rb_out:+: ${rb_out//$'\n'/ | }}); leftover Spark folder may block retries until removed" >&2
    elif [[ "$rb_out" == *SKIP_GEN:* ]]; then
      remote_gen="${rb_out##*SKIP_GEN:}"
      remote_gen="${remote_gen%%$'\n'*}"
      echo "WIP: skipped remote rollback of $host:$rroot/slots/$slot (slot-owners generation '${remote_gen:-<missing>}' != '$wip_generation')" >&2
    elif [[ "$rb_out" == *ROLLED_BACK* ]]; then
      echo "WIP: rolled back failed --from-slot clone destination $host:$rroot/slots/$slot" >&2
    fi
  done
  wip_clone_created_remote_hosts=()
  wip_clone_created_remote_roots=()
}

wip_cleanup_transport_images() {
  local after_expiry="${1:-0}" expired_seed="${2:-}" host
  [[ -n "${wip_transport_image:-}" ]] || return 0
  for host in "${wip_transport_hosts[@]}"; do
    # Never contact an ungranted or expired/released LAN seed (or the expired
    # seed host itself) to clean a tag: on --max-run expiry the seed lease is
    # released first so any transport alias left there is deferred to leased GC
    # rather than running unleased SSH.
    if ((after_expiry != 0)) && [[ -n "$expired_seed" && "$host" == "$expired_seed" ]]; then
      continue
    fi
    if wip_container_host_needs_seed_lease "$host"; then
      if ((after_expiry != 0)) ||
         [[ "${wip_granted_seed:-}" != "$host" || -z "${wip_build_resource_pid:-}" ]] ||
         [[ -f "${wip_build_resource_dir:-/nonexistent}/exit-code" ]] ||
         ! kill -0 "$wip_build_resource_pid" 2>/dev/null; then
        continue
      fi
    fi
    timeout 30 ssh -o BatchMode=yes -o ConnectTimeout=5 "$host" docker image rm "$wip_transport_image" >/dev/null 2>&1 || true
  done
  unset wip_transport_image
}

wip_build_resource_release() {
  local exit_code=$? mode="${1:-exit}"
  [[ "$mode" == explicit ]] || trap '' TERM
  local holder_expired=0 holder_rc=0 already_reported=0 expired_seed="${wip_granted_seed:-}"
  if [[ -n "${wip_build_resource_dir:-}" ]]; then
    if [[ -f "$wip_build_resource_dir/expired" ]]; then
      holder_expired=1
      already_reported=1
    elif [[ -f "$wip_build_resource_dir/exit-code" ]] && [[ "$(<"$wip_build_resource_dir/exit-code")" == 124 ]]; then
      holder_expired=1
    fi
  fi
  if [[ -n "${wip_spark_exl3_tmp:-}" ]]; then
    rm -f "$wip_spark_exl3_tmp"
    wip_spark_exl3_tmp=""
  fi
  if [[ -n "${wip_qwen4_spark_receipt_tmp:-}" ]]; then
    rm -f "$wip_qwen4_spark_receipt_tmp" "${wip_qwen4_spark_receipt_tmp}.tmp"
    wip_qwen4_spark_receipt_tmp=""
  fi
  # When the lease already overran --max-run, release the holder immediately so
  # peerswarm receives TERM well inside --stop-grace (avoiding SQLite fencing)
  # before any slow remote cleanup runs.
  if ((holder_expired == 0)); then
    if [[ "$mode" != explicit ]] && (( exit_code != 0 && ${wip_clone_created_slot:-0} == 1 && ${wip_build_sealed:-0} == 0 )); then
      wip_rollback_failed_clone 0
    fi
    wip_cleanup_transport_images 0
  fi
  if [[ -n "${wip_build_resource_dir:-}" ]]; then
    rm -f "$wip_build_resource_dir/active"
  fi
  if [[ -n "${wip_build_resource_pid:-}" ]]; then
    local holder_alive=0
    if [[ -z "${wip_build_resource_dir:-}" || ! -f "$wip_build_resource_dir/exit-code" ]]; then
      kill -0 "$wip_build_resource_pid" 2>/dev/null && holder_alive=1 || true
    fi
    kill -TERM "$wip_build_resource_pid" 2>/dev/null || true
    wait "$wip_build_resource_pid" 2>/dev/null || holder_rc=$?
    if [[ -n "${wip_build_resource_dir:-}" && -f "$wip_build_resource_dir/expired" ]]; then
      holder_expired=1
      already_reported=1
    elif ((holder_expired == 0 && holder_alive == 0 && holder_rc == 124)); then
      holder_expired=1
    fi
    unset wip_build_resource_pid
  fi
  if ((holder_expired && already_reported == 0)); then
    echo "WIP Spark build lease on ${wip_granted_seed:-${seed_host:-unknown}} overran its ${wip_seed_max_run_s:-${CUTEAFD_WIP_SEED_MAX_RUN_S:-9000}}s --max-run bound (set CUTEAFD_WIP_SEED_MAX_RUN_S to raise it); stopping build" >&2
  fi
  [[ -z "${wip_build_resource_dir:-}" ]] || rm -rf "$wip_build_resource_dir"
  unset wip_build_resource_dir wip_granted_seed
  if ((holder_expired)); then
    # Expiry is always a build failure (exit 124): roll back any unsealed local
    # --from-slot clone (keeping generation/seal guards) while skipping remote
    # SSH/delete on the now-released seed (deferring remote clone cleanup to
    # leased GC).
    if [[ "$mode" != explicit ]] && (( ${wip_clone_created_slot:-0} == 1 && ${wip_build_sealed:-0} == 0 )); then
      wip_rollback_failed_clone 1
    fi
    wip_cleanup_transport_images 1 "$expired_seed"
    exit 124
  fi
}

# wip-cards bounds a build with build-process.py --timeout; the bound covers work,
# not lease queueing. CUTEAFD_BUILD_PAUSE_FILE exists while a request is queued;
# scripts/build/clock-resume, the first command under each grant, removes it.
wip_clock_pause() { [[ -z "${CUTEAFD_BUILD_PAUSE_FILE:-}" ]] || : >"$CUTEAFD_BUILD_PAUSE_FILE"; }
wip_clock_resume() { [[ -z "${CUTEAFD_BUILD_PAUSE_FILE:-}" ]] || rm -f -- "$CUTEAFD_BUILD_PAUSE_FILE"; }
# peerswarm resource exec whose queue wait does not count against the build timer.
# Usage: wip_lease_exec <resource exec args> -- "$repo_root/scripts/build/clock-resume" CMD...
wip_lease_exec() {
  local status=0
  wip_clock_pause
  "$(peerswarm_bin)" --root "$(peerswarm_repo_root)" resource exec "$@" || status=$?
  wip_clock_resume
  return "$status"
}

wip_validate_build_max_run() {
  local build_val="${CUTEAFD_WIP_BUILD_MAX_RUN_S:-7500}"
  [[ "$build_val" =~ ^[1-9][0-9]*$ ]] ||
    release_die "CUTEAFD_WIP_BUILD_MAX_RUN_S must be positive integer seconds, got: $build_val"
  local seed_val="${CUTEAFD_WIP_SEED_MAX_RUN_S:-9000}"
  [[ "$seed_val" =~ ^[1-9][0-9]*$ ]] ||
    release_die "CUTEAFD_WIP_SEED_MAX_RUN_S must be positive integer seconds, got: $seed_val"
  wip_build_max_run_s="$build_val"
  wip_seed_max_run_s="$seed_val"
}

wip_build_resource_acquire() {
  [[ -z "${wip_build_resource_pid:-}" ]] || release_die "Spark build resource already held"
  wip_validate_build_max_run
  # Multiple instances have disjoint containers, source trees and Cargo targets.
  # The unsuffixed legacy container takes an exclusive seed lease.
  [[ -n "${WIP_INSTANCE:-}" ]] || CUTEAFD_SEED_BUILD_SLOTS=1
  local wait_seconds="${1:-${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}}" requested="$seed_host"
  local ps_bin lock selected pool=exact wip_parent_pid="$BASHPID"
  ps_bin="$(peerswarm_bin)" || release_die "peerswarm binary unavailable"
  lock="$(wip_seed_lock "$requested")"
  wip_build_resource_dir="$(mktemp -d "${TMPDIR:-/tmp}/wip-build-resource.XXXXXXXX")" || return 1
  local -a resource_args=(--root "$(peerswarm_repo_root)" resource hold
    --owner "wip-$wip_parent_pid"
    --ready-file "$wip_build_resource_dir/granted" --wait "$wait_seconds"
    --max-run "$wip_seed_max_run_s" --stop-grace 80)
  if [[ -n "${spark_container:-}" ]]; then
    resource_args+=(--container "$spark_container")
  fi
  if wip_auto_fabric_seed "$requested"; then
    # Counted Spark grants already own the whole member. PeerSwarm rejects
    # --exclusive on a counted pool, even for the unsuffixed container.
    pool=fabric
    resource_args+=(--locks sparks:1)
    if (( ${wip_spark_prefer_resolved:-0} == 0 )) && [[ -n "${CUTEAFD_WIP_SPARK_PREFER:-}" ]]; then
      wip_resolve_spark_prefer || return 1
    fi
    [[ -z "${wip_spark_prefer:-}" ]] || resource_args+=(--prefer "$wip_spark_prefer")
  else
    if ! release_is_lan_seed "$requested" || [[ "${CUTEAFD_SEED_BUILD_SLOTS:-}" == 1 ]]; then
      resource_args+=(--exclusive)
    fi
    if release_is_lan_seed "$requested" && ((seed_explicit == 0)); then
      pool=lan
      resource_args+=(--pool lan_seeds --prefer "$requested" --fallback "${CUTEAFD_WIP_SEED_FALLBACK:-rhea,moa}")
    else
      resource_args+=(--locks "$lock")
    fi
  fi
  wip_clock_pause
  python3 - "$wip_parent_pid" "$wip_build_resource_dir" "$wip_seed_max_run_s" "$requested" "$ps_bin" "${resource_args[@]}" <<'PYHOLD' &
import ctypes, os, pathlib, signal, subprocess, sys, threading, time

parent_pid = int(sys.argv[1])
state_dir = pathlib.Path(sys.argv[2])
max_run_s = int(sys.argv[3])
default_host = sys.argv[4]
cmd = sys.argv[5:]

# Ensure abrupt parent death (even SIGKILL) sends SIGTERM to this wrapper so we
# forward SIGTERM to `peerswarm resource hold` and release the lease cleanly.
PR_SET_PDEATHSIG = 1
try:
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
except OSError:
    pass
if os.getppid() != parent_pid:
    sys.exit(143)

releasing = False
proc = None
overran_event = threading.Event()
wake_event = threading.Event()

def _forward_stop(_signum, _frame):
    global releasing
    releasing = True
    wake_event.set()
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except OSError:
            pass

for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(sig, _forward_stop)

if releasing:
    sys.exit(143)

proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stderr=subprocess.PIPE)
if releasing and proc.poll() is None:
    try:
        proc.terminate()
    except OSError:
        pass

def _pump_stderr(pipe):
    try:
        for raw in iter(pipe.readline, b""):
            try:
                sys.stderr.buffer.write(raw)
                sys.stderr.buffer.flush()
            except OSError:
                pass
            text = raw.decode("utf-8", errors="replace")
            if "peerswarm resource: --max-run " in text and " exceeded" in text:
                overran_event.set()
                wake_event.set()
    finally:
        try:
            pipe.close()
        except OSError:
            pass

stderr_thread = threading.Thread(target=_pump_stderr, args=(proc.stderr,), daemon=True)
stderr_thread.start()

granted_path = state_dir / "granted"
active_path = state_dir / "active"
notified = False
grant_since = None

# Reserve a bounded drain window inside `--max-run` so build-process.py --pipe/--channel
# finishes draining remote compilers BEFORE `peerswarm resource hold` hits its hard
# `--max-run` deadline (pinned PeerSwarm releases immediately at `--max-run` with no
# advance warning; newer PeerSwarm enters stop-grace and fences if caller doesn't release).
if max_run_s > 70:
    drain_reserve_s = 35.0
elif max_run_s >= 4:
    drain_reserve_s = float(min(35, max_run_s // 2))
elif max_run_s >= 2:
    drain_reserve_s = 1.0
else:
    drain_reserve_s = 0.0
soft_deadline_s = max(0.0, max_run_s - drain_reserve_s)

def _is_build_supervisor(pid):
    try:
        raw = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False
    args = [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]
    if not args:
        return False
    head = os.path.basename(args[0])
    if head == "build-process.py":
        return True
    if head.startswith("python"):
        idx = 1
        while idx < len(args):
            arg = args[idx]
            if arg in ("--", "-", "-c", "-m") or arg.startswith(("-c", "-m")):
                return False
            if arg in ("-W", "-X", "--check-hash-based-pycs"):
                idx += 2
                continue
            if arg.startswith("-"):
                idx += 1
                continue
            return os.path.basename(arg) == "build-process.py"
    return False

def _signal_parent_and_descendants():
    # Signal wip.sh first so its pending TERM trap prevents starting any follow-on
    # command while waiting for active foreground work to finish draining.
    try:
        os.kill(parent_pid, signal.SIGTERM)
    except OSError:
        pass
    my_pid = os.getpid()
    my_pgrp = os.getpgrp()

    def _children_of(pid):
        out = []
        task_dir = pathlib.Path(f"/proc/{pid}/task")
        try:
            tasks = list(task_dir.iterdir())
        except OSError:
            return out
        for tid in tasks:
            try:
                raw = (tid / "children").read_text(encoding="utf-8")
            except OSError:
                continue
            for tok in raw.split():
                try:
                    c = int(tok)
                except ValueError:
                    continue
                if c != my_pid:
                    out.append(c)
        return out

    seen = {parent_pid, my_pid}
    parent_of = {}
    supervisors = []
    other_order = []

    def _walk(cur):
        for child in _children_of(cur):
            if child in seen:
                continue
            seen.add(child)
            parent_of[child] = cur
            if _is_build_supervisor(child):
                # Stop at build-process.py: signal the supervisor itself so its
                # --pipe/--channel drain protocol runs cleanly; never kill its
                # ssh/docker children directly.
                supervisors.append(child)
                continue
            other_order.append(child)
            _walk(child)

    _walk(parent_pid)

    # Protect every intermediate ancestor (e.g. a build_expert bash subshell)
    # sitting between wip.sh and a build-process.py supervisor so wip.sh keeps waiting
    # until the supervisor finishes draining before releasing the seed lease.
    protected = set()
    for sup in supervisors:
        anc = parent_of.get(sup)
        while anc is not None and anc != parent_pid:
            protected.add(anc)
            anc = parent_of.get(anc)

    for sup in supervisors:
        try:
            os.kill(sup, signal.SIGTERM)
        except OSError:
            pass

    for pid in reversed(other_order):
        if pid in protected:
            continue
        try:
            pg = os.getpgid(pid)
            if pg == pid and pg != my_pgrp:
                os.killpg(pg, signal.SIGTERM)
            else:
                os.kill(pid, signal.SIGTERM)
        except OSError:
            pass

def _notify_parent(reason_code):
    global notified
    if notified or releasing or not active_path.exists():
        return
    notified = True
    try:
        host = active_path.read_text(encoding="utf-8").strip() or default_host
    except OSError:
        host = default_host
    marker = "expired" if reason_code == 124 else "lost"
    try:
        (state_dir / marker).write_text(f"{reason_code}\n", encoding="utf-8")
    except OSError:
        pass
    if reason_code == 124:
        print(
            f"WIP Spark build lease on {host} overran its {max_run_s}s --max-run bound "
            f"(set CUTEAFD_WIP_SEED_MAX_RUN_S to raise it); stopping build",
            file=sys.stderr,
            flush=True,
        )
    else:
        print(
            f"WIP Spark build lease on {host} exited unexpectedly (exit {reason_code}) while build was active; stopping build",
            file=sys.stderr,
            flush=True,
        )
    _signal_parent_and_descendants()

# Monitor peerswarm resource hold:
# - Start soft-drain BEFORE hard `--max-run` (`grant_since + max_run_s - drain_reserve_s`)
#   so `build-process.py --pipe`/`--channel` finishes draining remote compilers while the
#   SQLite lease is still held (works identically on pinned PeerSwarm 947c759, which releases
#   immediately at `--max-run` with no advance warning, AND newer PeerSwarm with stop-grace).
# - Also watch stderr for `--max-run ... exceeded` and direct child exit as fallbacks.
while True:
    wake_event.clear()
    rc = proc.poll()
    if rc is not None:
        break
    if grant_since is None and granted_path.exists():
        grant_since = time.monotonic()
    if not releasing and not notified and active_path.exists():
        if grant_since is None:
            grant_since = time.monotonic()
        if overran_event.is_set() or (time.monotonic() - grant_since) >= soft_deadline_s:
            _notify_parent(124)
    wake_event.wait(0.05)

stderr_thread.join(timeout=2.0)
code = rc if rc >= 0 else 128 - rc
try:
    (state_dir / "exit-code").write_text(f"{code}\n", encoding="utf-8")
except OSError:
    pass

if not releasing and not notified and active_path.exists():
    _notify_parent(124 if (code == 124 or overran_event.is_set()) else code)

sys.exit(code)
PYHOLD
  wip_build_resource_pid=$!
  trap wip_build_resource_release EXIT
  [[ -n "$(trap -p TERM)" ]] || trap 'exit 143' TERM
  while [[ ! -s "$wip_build_resource_dir/granted" ]]; do
    if ! kill -0 "$wip_build_resource_pid" 2>/dev/null; then
      wip_clock_resume
      wip_build_resource_release explicit
      return 1
    fi
    sleep 1
  done
  wip_clock_resume
  # For an explicit fabric seed the resource is "sparks", not its hostname.
  # For a pool grant require exactly the winning resource and its host identity.
  selected="$(python3 - "$wip_build_resource_dir/granted" "$requested" "$lock" "$pool" "${release_lan_seed_hosts[*]}" "${CUTEAFD_WIP_SEED_FALLBACK:-rhea,moa}" "$(peerswarm_repo_root)" <<'PYGRANT'
import json, pathlib, sys, tomllib
path, requested, lock, pool, lan_seeds, fallback, ps_root = sys.argv[1:]
grant = json.load(open(path))
resources = grant.get("resources")
host = grant.get("host")
ticket = grant.get("ticket_seq")
if not isinstance(ticket, int) or isinstance(ticket, bool) or ticket <= 0:
    raise SystemExit("invalid Spark grant ticket")
if pool == "fabric":
    fabric = {"ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "kakapo", "cassowary"}
    seed_set = set(lan_seeds.split())
    expected_resources = [host, f"{host}-gpu"] if host in seed_set else [host]
    def _cap(name, default):
        cfg = pathlib.Path(ps_root) / "peerswarm.toml"
        if cfg.is_file():
            try:
                defs = tomllib.loads(cfg.read_text(encoding="utf-8")).get("resources", {}).get("definitions", {})
                cap = defs.get(name, {}).get("capacity")
                if isinstance(cap, int) and not isinstance(cap, bool) and cap >= 1:
                    return cap
            except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError, AttributeError):
                pass
        return default
    def _exact_slots(val, cap):
        return (
            isinstance(val, list)
            and all(isinstance(x, int) and not isinstance(x, bool) for x in val)
            and sorted(val) == list(range(cap))
        )
    slots = grant.get("slots")
    slots_ok = True
    if host in seed_set:
        if not isinstance(slots, dict):
            slots_ok = False
        else:
            host_cap = _cap(host, 3)
            gpu_cap = _cap(f"{host}-gpu", 1)
            slots_ok = (
                _exact_slots(slots.get(host), host_cap)
                and _exact_slots(slots.get(f"{host}-gpu"), gpu_cap)
            )
    if (host not in fabric
            or resources != expected_resources
            or not slots_ok
            or grant.get("granted_locks", resources) != resources
            or grant.get("pool_grants", {}).get("sparks", [host]) != [host]):
        raise SystemExit("invalid counted Spark grant")
    print(host)
elif pool == "lan":
    allowed = {*lan_seeds.split(), *fallback.split(",")}
    if not isinstance(resources, list) or len(resources) != 1 or resources[0] not in allowed or host != resources[0]:
        raise SystemExit("invalid Spark pool grant")
    print(resources[0])
else:
    expected_hosts = (None, "sparks", requested) if lock == "sparks" else (requested,)
    legacy_concrete = lock == "sparks" and isinstance(resources, list) and (
        requested in resources or {"ostrich", "dodo", "emu", "kiwi"}.issubset(set(resources))
    )
    if (resources != [lock] and not legacy_concrete) or host not in expected_hosts:
        raise SystemExit("invalid explicit Spark grant")
    print(requested)
PYGRANT
)" || { wip_build_resource_release explicit; return 1; }
  release_validate_host_value "granted WIP seed" "$selected"
  if [[ -f "$wip_build_resource_dir/exit-code" ]] || ! kill -0 "$wip_build_resource_pid" 2>/dev/null; then
    wip_build_resource_release explicit
    return 1
  fi
  # An automatic candidate may have been unreachable during card ownership
  # checks. A scheduler grant alone cannot authorize writes to its WIP root.
  if [[ -v CUTEAFD_WIP_CARD_CLAIMED_HOSTS && ",${CUTEAFD_WIP_CARD_CLAIMED_HOSTS:-}," != *",$selected,"* ]]; then
    wip_build_resource_release explicit
    release_die "$selected: card build has no confirmed WIP root claim"
  fi
  wip_set_seed_host "$selected"
  wip_granted_seed="$seed_host"
  # A sealed slot lives on this exact host. Subsequent distribution and
  # receipt reads must never ask for a new fungible member.
  if [[ "$pool" == fabric ]]; then wip_counted_seed="$seed_host"; fi
  echo "WIP Spark build resource: $seed_host"
  printf '%s\n' "$seed_host" >"$wip_build_resource_dir/active.tmp"
  mv -f "$wip_build_resource_dir/active.tmp" "$wip_build_resource_dir/active"
  if [[ -f "$wip_build_resource_dir/exit-code" ]] || ! kill -0 "$wip_build_resource_pid" 2>/dev/null; then
    wip_build_resource_release explicit
    return 1
  fi
}

# Fail closed if the holder disappears; never start another seed operation
# based merely on the requested seed or a previously observed grant.
wip_require_lan_seed_lease() {
  local host="$1"
  if wip_seed_needs_lease "$host"; then
    [[ "${wip_granted_seed:-}" == "$host" && -n "${wip_build_resource_pid:-}" ]] &&
      [[ ! -f "${wip_build_resource_dir:-/nonexistent}/exit-code" ]] &&
      kill -0 "$wip_build_resource_pid" 2>/dev/null ||
      release_die "$host: seed lease not held"
  fi
}

wip_require_container_seed_lease() {
  local host="$1"
  if wip_container_host_needs_seed_lease "$host"; then
    wip_require_lan_seed_lease "$host"
  fi
}

wip_counted_seed=""
wip_nest_staged=0
wip_nest_archive=""
wip_nest_fingerprint=""
wip_nest_archive_bytes=""
wip_from_slot_nest_source=0
wip_from_slot_nest_archive=""
wip_from_slot_nest_fingerprint=""
wip_image_host=""

wip_nest_mountpoint() {
  printf '/mnt/sparknest\n'
}

# The slot's sparknest build area; slot cleanup removes it with the slot.
wip_nest_slot_dir() {
  local target_slot="${1:-$slot}"
  printf '%s/build-cache/wip/%s/%s\n' "$(wip_nest_mountpoint)" "${WIP_INSTANCE:-_default}" "$target_slot"
}

# Require an explicit positive sentinel ("nest-ok") so non-SparkNest hosts or
# minimal stubs never pass accidentally on silent exit 0.
wip_host_has_nest() {
  local host="$1" mount
  mount="$(wip_nest_mountpoint)"
  if [[ -z "$host" ]]; then
    [[ "$(mountpoint -q "$mount" 2>/dev/null && command -v nest >/dev/null 2>&1 && printf 'nest-ok\n' || true)" == "nest-ok" ]]
  else
    wip_require_lan_seed_lease "$host"
    [[ "$(ssh -o BatchMode=yes "$host" "mountpoint -q '$mount' && command -v nest >/dev/null 2>&1 && printf 'nest-ok\n'" 2>/dev/null || true)" == "nest-ok" ]]
  fi
}

# Remove a slot or instance folder strictly under SparkNest's wip build area,
# and prune an emptied instance parent folder.
wip_nest_rm_path() {
  wip_host_has_nest "" || return 0
  local target="$1" base rel parent
  base="$(wip_nest_mountpoint)/build-cache/wip"
  if [[ -z "$target" || "$target" != "$base/"?* ]]; then
    echo "WIP: refusing unsafe SparkNest removal path: ${target:-<empty>}" >&2
    return 1
  fi
  rel="${target#"$base/"}"
  if [[ ! "$rel" =~ ^(_default|[A-Za-z0-9][A-Za-z0-9._-]*)(/[A-Za-z0-9][A-Za-z0-9._-]*)?$ ]]; then
    echo "WIP: refusing unsafe SparkNest removal path: $target" >&2
    return 1
  fi
  [[ -e "$target" || -L "$target" ]] || return 0
  nest rm -r "$target" >/dev/null 2>&1 || rm -rf -- "$target" 2>/dev/null || true
  if [[ "$rel" == */* ]]; then
    parent="$(dirname "$target")"
    if [[ "$parent" != "$base" && -d "$parent" && -z "$(ls -A "$parent" 2>/dev/null)" ]]; then
      rmdir "$parent" 2>/dev/null || true
    fi
  fi
}

wip_nest_settle_script='
nest_settle() {
  # A file written through the mount commits shortly after close; seal and
  # replicate need the committed object.
  local i writing
  for ((i = 0; i < 600; i++)); do
    writing="$(nest where --json "$1" | python3 -c "import json,sys; print(json.load(sys.stdin)[\"writing\"])")"
    [[ "$writing" == 0 ]] && return 0
    sleep 0.5
  done
  echo "sparknest never committed $1" >&2
  return 1
}
'

wip_nest_is_sealed() {
  local archive="$1"
  [[ -f "$archive" ]] || return 1
  nest ls --json "$archive" 2>/dev/null | python3 -c '
import json, sys
entries = (json.load(sys.stdin) or {}).get("entries") or []
e = entries[0] if len(entries) == 1 else {}
sys.exit(0 if e.get("kind") == "regular" and e.get("sealed") is True and e.get("writing_on") is None and (e.get("size") or 0) > 0 and bool(e.get("hosts")) else 1)
'
}

# Atomically pack, settle, and seal a Spark slot archive into SparkNest on HOST
# ("" for this host, else over SSH under an active LAN seed lease). Prints
# "<bytes>\t<wrote_new>" on stdout.
wip_nest_pack_and_seal() {
  local host="$1" dir="$2" archive="$3" src_dir="$4" container="${5:-}"
  local script="$wip_nest_settle_script"'
set -euo pipefail
dir="$1"; archive="$2"; src_dir="$3"; container="$4"
mkdir -p "$dir"
partial=""
created_unsealed=""
cleanup_stage() {
  local rc=$?
  [[ -z "$partial" ]] || rm -f "$partial" 2>/dev/null || true
  if (( rc != 0 )) && [[ -n "$created_unsealed" ]]; then
    nest rm "$created_unsealed" >/dev/null 2>&1 || rm -f "$created_unsealed" 2>/dev/null || true
  fi
  if (( rc != 0 )); then
    rmdir "$dir" 2>/dev/null || true
  fi
}
trap cleanup_stage EXIT
need_write=1
if [[ -f "$archive" ]]; then
  if nest ls --json "$archive" 2>/dev/null | python3 -c "
import json, sys
entries = (json.load(sys.stdin) or {}).get(\"entries\") or []
e = entries[0] if len(entries) == 1 else {}
sys.exit(0 if e.get(\"kind\") == \"regular\" and e.get(\"sealed\") is True and e.get(\"writing_on\") is None and (e.get(\"size\") or 0) > 0 and bool(e.get(\"hosts\")) else 1)
"; then
    need_write=0
  else
    nest rm "$archive" >/dev/null 2>&1 || rm -f "$archive" 2>/dev/null || true
  fi
fi
if (( need_write )); then
  partial="$dir/.$(basename "$archive").partial-$$"
  if [[ -n "$container" ]]; then
    docker exec "$container" tar -C "$src_dir" -cf - . | zstd -T0 -1 -q >"$partial"
  else
    tar -C "$src_dir" -cf - . | zstd -T0 -1 -q >"$partial"
  fi
  mv -T "$partial" "$archive"
  partial=""
  created_unsealed="$archive"
  nest_settle "$archive"
  nest seal "$archive" >/dev/null
  created_unsealed=""
fi
for old in "$dir"/*.tar.zst; do
  [[ -e "$old" && "$old" != "$archive" ]] || continue
  nest rm "$old" >/dev/null 2>&1 || true
done
rm -f "$dir"/.*.partial-* 2>/dev/null || true
printf "%s\t%s\n" "$(stat -c %s "$archive")" "$need_write"
'
  if [[ -z "$host" ]]; then
    timeout --kill-after=10 1800 bash -s -- "$dir" "$archive" "$src_dir" "$container" <<<"$script"
  else
    wip_require_lan_seed_lease "$host"
    timeout --kill-after=10 1800 ssh -o BatchMode=yes "$host" \
      bash -s -- "$dir" "$archive" "$src_dir" "$container" <<<"$script"
  fi
}

# Resolve a staged SparkNest archive for TARGET_SLOT solely from its
# slots/TARGET_SLOT/spark-nest.json record. Prints "<archive>\t<fingerprint>\t<bytes>".
wip_resolve_slot_nest() {
  local target_slot="$1"
  local transfer_mode="${wip_seed_transfer:-${CUTEAFD_WIP_SEED_TRANSFER:-auto}}"
  [[ "$transfer_mode" != stream ]] || return 1
  wip_host_has_nest "" || return 1
  local record="$state_dir/slots/$target_slot/spark-nest.json"
  [[ -e "$record" || -L "$record" ]] || return 1
  local parsed rec_archive rec_fp rec_bytes
  parsed="$(python3 - "$record" <<'PYREC'
import json, pathlib, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
archive = data["archive"]
fp = data["fingerprint"]
size = data.get("archive_bytes") or ""
if not isinstance(archive, str) or not archive or not isinstance(fp, str) or not fp:
    raise SystemExit("missing archive or fingerprint")
print(f"{archive}\t{fp}\t{size}")
PYREC
  )" || release_die "invalid SparkNest metadata in $record"
  IFS=$'\t' read -r rec_archive rec_fp rec_bytes <<<"$parsed"
  if [[ ! -e "$rec_archive" && ! -L "$rec_archive" ]]; then
    echo "WIP slot $target_slot: staged SparkNest archive absent ($rec_archive); falling back to seed host" >&2
    return 1
  fi
  wip_nest_is_sealed "$rec_archive" ||
    release_die "SparkNest archive is not sealed for $target_slot ($rec_archive)"
  [[ "$rec_bytes" =~ ^[1-9][0-9]*$ ]] || rec_bytes="$(stat -c %s "$rec_archive" 2>/dev/null || true)"
  printf '%s\t%s\t%s\n' "$rec_archive" "$rec_fp" "$rec_bytes"
}

wip_write_slot_seed_record() {
  mkdir -p "$state_dir/slots/$slot"
  printf '%s\n' "$seed_host" >"$state_dir/slots/$slot/seed-host.tmp"
  mv -f "$state_dir/slots/$slot/seed-host.tmp" "$state_dir/slots/$slot/seed-host"
}

wip_write_slot_nest_record() {
  local out_path="$1"
  python3 - "$out_path" "${WIP_INSTANCE:-_default}" "$slot" "$wip_nest_fingerprint" \
    "$wip_nest_archive" "${wip_nest_archive_bytes:-}" "$seed_host" <<'PYNESTREC'
import json, os, pathlib, sys, tempfile
out = pathlib.Path(sys.argv[1])
inst, slot_name, fp, archive, size_raw, seed = sys.argv[2:8]
payload = {
    "instance": inst,
    "slot": slot_name,
    "fingerprint": fp,
    "archive": archive,
    "seed_host": seed,
}
if size_raw.isdigit() and int(size_raw) > 0:
    payload["archive_bytes"] = int(size_raw)
out.parent.mkdir(parents=True, exist_ok=True)
fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", dir=out.parent)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, out)
except BaseException:
    pathlib.Path(tmp).unlink(missing_ok=True)
    raise
PYNESTREC
}

wip_write_slot_records() {
  ((wip_spark_leg)) || return 0
  wip_write_slot_seed_record
  if (( ${wip_nest_staged:-0} == 1 )); then
    wip_write_slot_nest_record "$state_dir/slots/$slot/spark-nest.json"
  else
    rm -f "$state_dir/slots/$slot/spark-nest.json"
  fi
}

# wip-from-slot-seed:start
wip_resolve_from_slot_seed() {
  local record="$state_dir/slots/$from_slot/seed-host" recorded="" host resolved="" initial="$seed_host" initial_addr="${WIP_SEED_ADDR:-}"
  local explicit="$seed_explicit" path="/wip/slots/$from_slot/spark-expert"
  if [[ -f "$record" ]]; then
    recorded="$(<"$record")"
    [[ "$recorded" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
      release_die "invalid source seed host in $record: $recorded"
    release_validate_host_value "recorded WIP source seed" "$recorded"
  fi
  if ((explicit)) && [[ -n "$recorded" && "$recorded" != "$initial" ]]; then
    release_die "--seed $initial conflicts with --from-slot $from_slot: recorded source is on $recorded"
  fi
  local nest_info="" nest_rc=0
  nest_info="$(wip_resolve_slot_nest "$from_slot")" || nest_rc=$?
  (( nest_rc <= 1 )) || exit "$nest_rc"
  if (( nest_rc == 0 )); then
    IFS=$'\t' read -r wip_from_slot_nest_archive wip_from_slot_nest_fingerprint _ <<<"$nest_info"
    wip_from_slot_nest_source=1
    [[ -z "$recorded" ]] || seed_host="$recorded"
    wip_seed_serves=0
    wip_target_hosts=("${wip_hosts[@]}")
    wip_container_hosts=("${wip_hosts[@]}")
    wip_image_host="${wip_hosts[0]:-}"
    echo "WIP source slot $from_slot: SparkNest archive $wip_from_slot_nest_archive (no build seed lock required)"
    return 0
  fi
  # Only a host-backed source needs a lease. A recorded fabric winner
  # must be re-acquired by name through probe, clone and sealing.
  if [[ -n "$recorded" ]] && ! release_is_lan_seed "$recorded"; then
    wip_counted_seed="$recorded"
  fi
  local -a candidates=("${release_lan_seed_hosts[@]}" "$initial" rhea moa "${wip_hosts[@]}")
  # A recorded source is authoritative; another host can contain a stale
  # same-name slot or a serving replica, neither of which is its substitute.
  if [[ -n "$recorded" ]]; then
    candidates=("$recorded")
  elif ((explicit)); then
    candidates=("$initial")
  fi
  local -A seen=()
  for host in "${candidates[@]}"; do
    [[ -n "$host" && -z "${seen[$host]:-}" ]] || continue
    seen[$host]=1
    if wip_seed_needs_lease "$host"; then
      wip_set_seed_host "$host"
      seed_explicit=1
      # Recorded/explicit source queues on its exact host. Older slots without
      # a record may probe only an immediately granted candidate.
      local wait_seconds=0
      if [[ "$host" == "$recorded" ]] || ((explicit)); then
        wait_seconds="${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}"
      fi
      if ! wip_build_resource_acquire "$wait_seconds"; then
        if [[ "$host" == "$recorded" ]] || ((explicit)); then
          release_die "$host: required source WIP seed lease unavailable"
        fi
        continue
      fi
    fi
    # Probe the bind mount without starting its (possibly stopped) container.
    wip_require_lan_seed_lease "$host"
    if timeout --kill-after=1 8 ssh -o BatchMode=yes -o ConnectTimeout=3 "$host" \
      "root=\$(docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container') && test -n \"\$root\" && test -d \"\$root/slots/$from_slot/spark-expert\"" 2>/dev/null; then
      resolved="$host"
      break
    fi
    wip_seed_needs_lease "$host" && wip_build_resource_release explicit
  done
  [[ -n "$resolved" ]] || release_die "source WIP slot missing or seed lease unavailable: $path on hosts ${!seen[*]} (instance ${WIP_INSTANCE:-default})"
  wip_set_seed_host "$resolved"
  if [[ "$resolved" == "$initial" && -n "$initial_addr" ]]; then WIP_SEED_ADDR="$initial_addr"; fi
  seed_explicit=1
  echo "WIP source slot $from_slot: seed $seed_host ($path in $spark_container)"
}
# wip-from-slot-seed:end

# Initial seed admission precedes all remote image/transport/slot operations.
# Once a LAN candidate wins, remain on that exact host until the expert phase
# is sealed. No speculative pick, unleased fallback or migration at build time.
wip_prepare_seed_access() {
  if [[ -n "$from_slot" && "$role" == coordinator ]] && ((wip_spark_leg)); then
    wip_resolve_from_slot_seed
  fi
  # Coordinator-only retry of a previously sealed expert slot: prefer a verified
  # SparkNest archive when available; fresh local builds do not queue on an
  # unavailable speculative LAN source.
  if [[ "$role" == coordinator && -z "$from_slot" ]] && (("${#wip_hosts[@]}")); then
    local probe=1 original_explicit="$seed_explicit" recorded="" nest_info=""
    if [[ -f "$state_dir/slots/$slot/seed-host" ]]; then
      recorded="$(<"$state_dir/slots/$slot/seed-host")"
      [[ "$recorded" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
        release_die "invalid recorded WIP seed: $recorded"
      release_validate_host_value "recorded WIP seed" "$recorded"
      if ((seed_explicit)) && [[ "$seed_host" != "$recorded" ]]; then
        release_die "--seed $seed_host conflicts with recorded slot seed $recorded"
      fi
      wip_set_seed_host "$recorded"
    fi
    local nest_rc=0
    nest_info="$(wip_resolve_slot_nest "$slot")" || nest_rc=$?
    (( nest_rc <= 1 )) || exit "$nest_rc"
    if (( nest_rc == 0 )); then
      IFS=$'\t' read -r wip_nest_archive wip_nest_fingerprint wip_nest_archive_bytes <<<"$nest_info"
      wip_spark_leg=1
      wip_nest_staged=1
      wip_from_slot_nest_source=1
      wip_seed_serves=0
      wip_target_hosts=("${wip_hosts[@]}")
      wip_container_hosts=("${wip_hosts[@]}")
      wip_image_host="${wip_hosts[0]:-}"
      echo "WIP slot $slot: reusing staged SparkNest archive $wip_nest_archive (no build seed lock required)"
    else
      if [[ -n "$recorded" ]] && ! release_is_lan_seed "$recorded"; then
        wip_counted_seed="$recorded"
      fi
      if wip_seed_needs_lease "$seed_host"; then
        seed_explicit=1
        local wait_seconds=0
        [[ -z "$recorded" ]] || wait_seconds="${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}"
        if ! wip_build_resource_acquire "$wait_seconds"; then
          [[ -z "$recorded" ]] || release_die "recorded Spark source seed lease unavailable"
          probe=0
        fi
      fi
      if ((probe)); then wip_require_lan_seed_lease "$seed_host"; fi
      if ((probe)) && timeout 30 ssh -o BatchMode=yes "$seed_host" \
        "root=\$(docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container') && test -n \"\$root\" && test -s \"\$root/slots/$slot/spark-expert/FINGERPRINT\""; then
        wip_spark_leg=1
      else
        if [[ -n "${wip_build_resource_pid:-}" ]]; then wip_build_resource_release explicit; fi
        wip_counted_seed=""
        seed_explicit="$original_explicit"
      fi
    fi
  fi
  if ((wip_spark_leg && !wip_from_slot_nest_source)) && [[ -z "${wip_build_resource_pid:-}" ]] &&
     { release_is_lan_seed "$seed_host" || wip_auto_fabric_seed "$seed_host"; }; then
    wip_build_resource_acquire || release_die "no Spark build resource available"
  fi
  if ((wip_spark_leg && !wip_from_slot_nest_source)); then
    wip_image_host="$seed_host"
  fi
}


docker info >/dev/null 2>&1 || release_die "local Docker daemon is unavailable"
# The persistent WIP container binds the primary coordinator GPU for serving
# (run.sh --wip); builds and AOT exports themselves run on CPU.
release_resolve_coordinator_gpus "$COORDINATOR_GPUS" auto

coordinator_container="$(release_wip_container coordinator)"
spark_container="$(release_wip_container spark-expert)"
wip_builds_parent="$(cuteafd_cache_root)/builds"
state_dir="${WIP_ROOT:-$wip_builds_parent/wip${WIP_INSTANCE:+-$WIP_INSTANCE}}"
wip_mount_root="$state_dir"
python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$state_dir"
if [[ -n "${WIP_ROOT:-}" ]]; then
  python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$WIP_ROOT"
fi
staging_dir="$state_dir/source-staging"
hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
release_register_wip_slots "$wip_requested_slot" "$from_slot"
mkdir -p "$state_dir" "$hf_home" "$wip_builds_parent"

# The persistent source, build and output paths are shared by all slots in
# this instance. Serialize their writers, not independent WIP instances.
exec {wip_instance_lock}>"$wip_builds_parent/.${coordinator_container}.lock"
flock -w 14400 "$wip_instance_lock" || release_die "timed out waiting for $coordinator_container build lock"
exec {wip_root_lock}>"$state_dir/.build.lock"
flock -w 14400 "$wip_root_lock" || release_die "timed out waiting for $state_dir build lock"
wip_resolve_slot_target "$state_dir"
if [[ "$slot" != "$wip_requested_slot" ]]; then
  release_register_wip_slots "$slot"
fi
echo "WIP_RESOLVED_SLOT=$slot requested=$wip_requested_slot instance=${WIP_INSTANCE:-} action=$wip_slot_action auto_named=$wip_slot_auto_named revision=$wip_target_revision"
wip_generation="$(</proc/sys/kernel/random/uuid)"
wip_slot_writer() {
  local host="$1"; shift
  if [[ -n "$host" ]]; then
    ssh -o BatchMode=yes "$host" "$(printf '%q ' python3 - "$@")" <"$repo_root/scripts/build/wip-slot-reuse.py"
  else
    python3 "$repo_root/scripts/build/wip-slot-reuse.py" "$@"
  fi
}
wip_spark_mount() {
  local root
  root="$(ssh -o BatchMode=yes "$1" "docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container'")"
  [[ -n "$root" ]] || release_die "$1: cannot resolve WIP mount"
  printf '%s\n' "$root"
}
wip_claim_spark() {
  local host="$1" root
  root="$(wip_spark_mount "$host")"
  wip_slot_writer "$host" claim --root "$root" --slot "$slot" --generation "$wip_generation"
}
wip_publish_expert() {
  local host="$1" root="$2" incoming="$3" status=0
  wip_slot_writer "$host" publish --root "$root" --slot "$slot" --generation "$wip_generation" \
    --role spark-expert --incoming "$incoming" || status=$?
  ssh -o BatchMode=yes "$host" "rm -rf '$incoming'"
  return "$status"
}
wip_slot_writer '' claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"
python3 "$repo_root/scripts/lib/wip_slot_lifecycle.py" record-slot-owner \
  --state-dir "$state_dir" --instance "${WIP_INSTANCE:-}" --slot "$slot" \
  --requested-slot "${CUTEAFD_WIP_REQUESTED_SLOT:-$wip_requested_slot}" \
  --from-slot "${from_slot:-}" --revision "$wip_target_revision" \
  --base-build-key "${wip_options_build_key:-}" \
  --owner "${PEERSWARM_PEER:-}" --item-id "${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}" \
  --task "${CUTEAFD_WIP_TASK:-}"

snapshot_args=(
  -a --delete --delete-excluded
  --exclude .git --exclude '.venv*/' --exclude .mypy_cache/
  --exclude .pytest_cache/ --exclude .ruff_cache/ --exclude __pycache__/
  --exclude '*.pyc' --exclude '*.pyo' --exclude .cuteafd-cache/
  --exclude .cuteafd-release/ --exclude .cuteafd-release-image/
  --exclude '.cuteafd-wip*' --exclude peerswarm.state/ --exclude peerswarm/target/
  --exclude dist/ --exclude rust/target/
  --exclude 'native/build*/'
  --filter 'P .cuteafd-source-revision'
)

echo "== freezing current checkout for WIP slot $slot =="
mkdir -p "$staging_dir"
rsync "${snapshot_args[@]}" "$repo_root/" "$staging_dir/"
# The selected complete configuration is part of the slot, even when the
# caller chose a file other than the repository's default cuteafd.config.
install -m 0644 "$RELEASE_CONFIG" "$staging_dir/cuteafd.config"
# The live console names the source revision; slots carry no .git, so the
# daemon's build script reads it from this stamp (rewritten only on change).
source_revision="$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || echo unknown)"
[[ -z "$(git -C "$repo_root" status --porcelain --untracked-files=no 2>/dev/null || true)" ]] ||
  source_revision+=" dirty"
[[ "$(cat "$staging_dir/.cuteafd-source-revision" 2>/dev/null || true)" == "$source_revision" ]] ||
  printf '%s\n' "$source_revision" >"$staging_dir/.cuteafd-source-revision"
# The frozen tree has no .git: its identity goes in BUILD_IDENTITY.json for report footers.
"$repo_root/scripts/build/write-build-identity.sh" "$repo_root" "$staging_dir/BUILD_IDENTITY.json"
python3 "$staging_dir/scripts/build/verify-sparkinfer-source.py" \
  --source "$staging_dir/third_party/sparkinfer" \
  --lock "$staging_dir/third_party/sparkinfer.lock.json"
python3 "$staging_dir/scripts/build/verify-xgrammar-source.py" \
  --source "$staging_dir/third_party/xgrammar" \
  --lock "$staging_dir/third_party/xgrammar.lock.json"
python3 "$staging_dir/scripts/build/verify-transformers-source.py" \
  --source "$staging_dir/third_party/transformers" \
  --lock "$staging_dir/third_party/transformers.lock.json"

sparkinfer_revision="$(python3 "$staging_dir/scripts/build/verify-sparkinfer-source.py" \
  --source "$staging_dir/third_party/sparkinfer" \
  --lock "$staging_dir/third_party/sparkinfer.lock.json" \
  --print-revision)"

# Explicit registry refs retain pull-if-missing behavior. Missing default local
# tags prefer the checkout-matched published toolchain, then build on that host.
ensure_local_image() {
  if [[ "$COORDINATOR_DOCKER_DEV" == */* ]] || docker image inspect "$COORDINATOR_DOCKER_DEV" >/dev/null 2>&1; then
    release_ensure_dev_image "$COORDINATOR_DOCKER_DEV"
  else
    local admitted
    admitted="$(python3 "$staging_dir/scripts/build/select-dev-image.py" select \
      --source "$staging_dir" --arch amd64 \
      --engine-commit "$source_revision" --mode "${CUTEAFD_RELEASE_DEV_IMAGE_SOURCE:-registry}" \
      --output "$dev_image_logs/coordinator.json")"
    docker tag "$admitted" "$COORDINATOR_DOCKER_DEV"
  fi
}
ensure_seed_image() (
  local image_host="${wip_image_host:-$seed_host}"
  wip_require_container_seed_lease "$image_host"
  if [[ "$SPARK_EXPERT_DOCKER_DEV" == */* ]] || release_ssh "$image_host" docker image inspect "$SPARK_EXPERT_DOCKER_DEV" >/dev/null 2>&1; then
    release_ensure_dev_image "$SPARK_EXPERT_DOCKER_DEV" "$image_host"
  else
    # Only these immutable toolchain inputs are needed for a fallback dev build.
    local remote_source
    remote_source="$(release_ssh "$image_host" "mkdir -p \"$(release_remote_cache_root)/builds/wip-dev-image\" && mktemp -d \"$(release_remote_cache_root)/builds/wip-dev-image/source.XXXXXXXX\"")"
    release_validate_path_setting remote_source "$remote_source"
    trap 'wip_require_container_seed_lease "$image_host"; release_ssh "$image_host" "rm -rf $remote_source" >/dev/null 2>&1 || true' EXIT
    tar -C "$staging_dir" -cf - docker/Dockerfile.dev docker/entrypoint.sh \
      scripts/build/install-dev-cache-tools.sh scripts/build/install-nsys.sh scripts/build/dev-toolchain.py \
      scripts/build/select-dev-image.py scripts/build/assert-build-filesystem.py .dockerignore |
      release_ssh "$image_host" "tar -C $remote_source -xf -"
    release_ssh "$image_host" setsid --wait bash -s -- "$remote_source" "$SPARK_EXPERT_DOCKER_DEV" \
      "$(printf '%q' "$source_revision")" "${CUTEAFD_RELEASE_DEV_IMAGE_SOURCE:-registry}" "$dev_image_run_id" <<'REMOTE'
set -euo pipefail
source_dir="$1"
# Beside the staged source: <cache root>/builds/wip-dev-image/processes.
process_dir="$(dirname "$source_dir")/processes"
mkdir -p "$process_dir"
process_file="$process_dir/$5.pid"
cancel_file="$process_dir/$5.cancel"
[[ ! -e "$cancel_file" ]] || exit 143
printf '%s\n' "$$" >"$process_file"
cleanup_dev_phase() {
  trap '' HUP INT TERM
  kill -TERM -- "-$$" 2>/dev/null || true
  rm -f "$process_file"
  rm -rf "$source_dir"
}
trap cleanup_dev_phase EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
[[ ! -e "$cancel_file" ]] || exit 143
python3 "$source_dir/scripts/build/assert-build-filesystem.py" "$source_dir"
admitted="$(python3 "$source_dir/scripts/build/select-dev-image.py" select \
  --source "$source_dir" --arch arm64 --engine-commit "$3" \
  --mode "$4" --output "$source_dir/DEV_IMAGE_REUSE.json")"
docker tag "$admitted" "$2"
REMOTE
  trap - EXIT
  fi
)

source "$repo_root/scripts/lib/build-supervision.sh"
dev_image_log_root="$(cuteafd_cache_root)/builds/wip-dev-image"
python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$dev_image_log_root"
mkdir -p "$dev_image_log_root"
dev_image_logs="$(mktemp -d "$dev_image_log_root/legs.XXXXXXXX")"
dev_image_run_id="wip-dev-$(basename "$dev_image_logs")"
cancel_local_dev_image() { :; }
cancel_seed_dev_image() {
  local image_host="${wip_image_host:-$seed_host}"
  wip_require_container_seed_lease "$image_host"
  timeout 30 ssh "${release_ssh_opts[@]}" -o ConnectTimeout=5 "$image_host" bash -s -- "$dev_image_run_id" "$(release_remote_cache_root)" <<'CANCEL'
set -euo pipefail
process_dir="${2:?cache root}/builds/wip-dev-image/processes"
mkdir -p "$process_dir"
: >"$process_dir/$1.cancel"
pid=""
[[ ! -f "$process_dir/$1.pid" ]] || read -r pid <"$process_dir/$1.pid" || true
if [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/cmdline" ]] &&
   grep -zFq -- "$1" "/proc/$pid/cmdline"; then
  kill -TERM -- "-$pid" 2>/dev/null || true
  for ((i=0; i<5; i++)); do
    kill -0 -- "-$pid" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
fi
rm -f "$process_dir/$1.pid"
CANCEL
}
wip_seed_transfer="${CUTEAFD_WIP_SEED_TRANSFER:-auto}"
case "$wip_seed_transfer" in auto|nest|stream) ;; *) release_die "CUTEAFD_WIP_SEED_TRANSFER must be auto, nest or stream" ;; esac
trap wip_build_resource_release EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
trap 'exit 131' QUIT
wip_prepare_seed_access
if ((wip_spark_leg && !wip_from_slot_nest_source)); then wip_require_lan_seed_lease "$seed_host"; fi
release_configure_ssh_transport
# The seed's transport. A seed on the RoCE fabric streams directly (rdmasync,
# rdmapipe). A seed without RDMA (a 10 GbE LAN-only build seed) moves bulk
# data over WIP_SEED_ADDR (default: its LANE_A when it is a configured Spark,
# else its directly attached LAN address from scripts/build/seed-transfer.py;
# not a slower name route) with release_bulk_ssh, compresses what
# crosses that link, and hands sealed slots to the serving Sparks through
# sparknest (CUTEAFD_WIP_SEED_TRANSFER: auto, nest or stream; see
# wip_slot_transfer_mode).
wip_seed_rdma=1
wip_seed_addr=""
if ((wip_spark_leg && !wip_from_slot_nest_source)) && ! release_host_has_rdma "$seed_host"; then
  wip_seed_rdma=0
  wip_seed_addr="${WIP_SEED_ADDR:-}"
  if [[ -z "$wip_seed_addr" ]]; then
    for ((wip_rank = 0; wip_rank < SPARK_COUNT; wip_rank++)); do
      wip_key="SPARK_${wip_rank}_HOST"
      [[ "${!wip_key}" != "$seed_host" ]] || { wip_key="SPARK_${wip_rank}_LANE_A"; wip_seed_addr="${!wip_key}"; }
    done
  fi
  [[ -n "$wip_seed_addr" ]] ||
    wip_seed_addr="$(python3 "$repo_root/scripts/build/seed-transfer.py" lan-addr "$seed_host")" ||
    release_die "WIP seed $seed_host has no RDMA and no reachable LAN address; set WIP_SEED_ADDR"
  echo "WIP seed $seed_host has no RDMA: bulk transfers over $wip_seed_addr"
fi
if ((wip_spark_leg)); then
  ( build_supervise 'WIP dev image' "$dev_image_logs" 0 \
    coordinator ensure_local_image cancel_local_dev_image coordinator.log \
    expert ensure_seed_image cancel_seed_dev_image expert.log )
else
  ( build_supervise 'WIP dev image' "$dev_image_logs" 0 \
    coordinator ensure_local_image cancel_local_dev_image coordinator.log )
fi
# A local dev-image rebuild moves the shared default tags immediately. Freeze
# this invocation before container checks or cache keys can observe a retag.
wip_pin_dev_images() {
  COORDINATOR_DOCKER_DEV="$(docker image inspect -f '{{.Id}}' "$COORDINATOR_DOCKER_DEV")"
  [[ "$COORDINATOR_DOCKER_DEV" =~ ^sha256:[0-9a-f]{64}$ ]] || release_die 'invalid coordinator development image ID'
  ((wip_spark_leg)) || return 0
  local image_host="${wip_image_host:-$seed_host}"
  wip_require_container_seed_lease "$image_host"
  local image_id
  wip_spark_image_ref="$SPARK_EXPERT_DOCKER_DEV"
  image_id="$(ssh -o BatchMode=yes "$image_host" "docker image inspect -f '{{.Id}}' '$SPARK_EXPERT_DOCKER_DEV'")"
  [[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]] || release_die 'invalid Spark development image ID'
  wip_spark_image_layers="$(spark_image_layers "$image_host" "$image_id")"
  [[ -n "$wip_spark_image_layers" ]] || release_die 'missing Spark development image layers'
  # docker save by ID loses tags; use a content-addressed transport tag, then
  # resolve a local immutable ID on each receiver (image stores can differ).
  SPARK_EXPERT_DOCKER_DEV="cuteafd-spark-expert-dev:pinned-${image_id#sha256:}-$BASHPID"
  wip_transport_image="$SPARK_EXPERT_DOCKER_DEV"
  wip_transport_hosts=("${wip_container_hosts[@]}")
  ssh -o BatchMode=yes "$image_host" docker tag "$image_id" "$SPARK_EXPERT_DOCKER_DEV"
}

declare -A wip_spark_image_ids=()
wip_pin_spark_host() {
  local host="$1" image_id layers
  wip_require_container_seed_lease "$host"
  image_id="$(ssh -o BatchMode=yes "$host" "docker image inspect -f '{{.Id}}' '$SPARK_EXPERT_DOCKER_DEV'")"
  [[ "$image_id" =~ ^sha256:[0-9a-f]{64}$ ]] || release_die "invalid development image ID on $host"
  layers="$(spark_image_layers "$host" "$image_id")"
  [[ "$layers" == "$wip_spark_image_layers" ]] || release_die "development image changed on $host during this build"
  wip_spark_image_ids["$host"]="$image_id"
}

# stream_between_hosts SRC SRC_CMD DST DST_CMD: SRC_CMD's stdout into DST_CMD's stdin, over
# rdmapipe when both hosts have it, otherwise a plain ssh pipe relayed through this host (the
# fallback scripts/build/build-dev-images.sh uses for the development images).
stream_between_hosts() {
  local src="$1" src_cmd="$2" dst="$3" dst_cmd="$4"
  if [[ "$src" == "$seed_host" && "${wip_seed_rdma:-1}" == 0 ]]; then
    # The seed's leg crosses 10 GbE: compress it, fast cipher, LAN address.
    release_bulk_ssh "$src" "$wip_seed_addr" "$src_cmd | zstd -T8 -3 -q" |
      ssh -o BatchMode=yes "$dst" "zstd -d -q | $dst_cmd"
  elif ssh -o BatchMode=yes "$src" 'command -v rdmapipe >/dev/null' &&
    ssh -o BatchMode=yes "$dst" 'command -v rdmapipe >/dev/null'; then
    ssh -o BatchMode=yes "$src" "$src_cmd | rdmapipe --send" | ssh -o BatchMode=yes "$dst" "rdmapipe --recv | $dst_cmd"
  else
    ssh -o BatchMode=yes "$src" "$src_cmd" | ssh -o BatchMode=yes "$dst" "$dst_cmd"
  fi
}

# spark_image_layers HOST IMAGE: the image's layer digests on HOST, empty when it
# is absent. Unlike .Id, they are the same on Docker's classic and containerd
# image stores: after `docker image save | docker image load` across stores the
# same image has different IDs, so Sparks on mixed stores would never match.
spark_image_layers() {
  ssh -o BatchMode=yes "$1" "docker image inspect -f '{{json .RootFS.Layers}}' '$2' 2>/dev/null || true"
}

distribute_spark_dev_image() {
  local image_host="${wip_image_host:-$seed_host}"
  wip_require_container_seed_lease "$image_host"
  local seed_id
  seed_id="$(spark_image_layers "$image_host" "$SPARK_EXPERT_DOCKER_DEV")"
  [[ -n "$seed_id" ]] || release_die "$image_host has no $SPARK_EXPERT_DOCKER_DEV"
  local -a targets=()
  local host remote_id
  for host in "${wip_container_hosts[@]}"; do
    [[ "$host" != "$image_host" ]] || continue
    remote_id="$(ssh -o BatchMode=yes "$host" "docker image inspect -f '{{.Id}}' '$wip_spark_image_ref' 2>/dev/null || true")"
    if [[ -n "$remote_id" && "$(spark_image_layers "$host" "$remote_id")" == "$seed_id" ]]; then
      ssh -o BatchMode=yes "$host" docker tag "$remote_id" "$SPARK_EXPERT_DOCKER_DEV"
    else
      targets+=("$host")
    fi
  done
  ((${#targets[@]})) || return 0
  local source="$image_host"
  if [[ "$image_host" == "$seed_host" && "$wip_seed_rdma" == 0 ]]; then
    # One compressed crossing of the seed's 10 GbE link, then fan out on RoCE.
    echo "== distributing Spark development image from $image_host to ${targets[0]} =="
    (
      set -o pipefail
      stream_between_hosts "$image_host" "docker image save '$SPARK_EXPERT_DOCKER_DEV'" "${targets[0]}" 'docker image load'
    ) || release_die "Spark development image distribution to ${targets[0]} failed"
    source="${targets[0]}"
    targets=("${targets[@]:1}")
    ((${#targets[@]})) || return 0
  fi
  echo "== concurrently distributing Spark development image from $source =="
  local -a pids=()
  for host in "${targets[@]}"; do
    (
      set -o pipefail
      stream_between_hosts "$source" "docker image save '$SPARK_EXPERT_DOCKER_DEV'" "$host" 'docker image load'
    ) &
    pids+=("$!")
  done
  local failed=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  ((failed == 0)) || release_die "Spark development image distribution failed"
}

# --recreate follows --role: coordinator touches only raptor's container and
# state, expert only the Spark legs, both everything. A leg the role does not
# name keeps its containers and sealed slot outputs.
recreate_local=1 recreate_remote=1
[[ "$role" != expert ]] || recreate_local=0
[[ "$role" != coordinator ]] || recreate_remote=0
remove_wip_containers() {
  ((recreate_local == 0)) || docker rm -f "$coordinator_container" >/dev/null 2>&1 || true
  local host
  local -a pids=()
  ((recreate_remote == 0)) || for host in "${wip_container_hosts[@]}"; do
    ssh -o BatchMode=yes "$host" "docker rm -f '$spark_container' >/dev/null 2>&1 || true" &
    pids+=("$!")
  done
  # Only the removals: a bare wait would also wait for the holder of the build seed's lease, which lives as long as this script.
  ((${#pids[@]} == 0)) || wait "${pids[@]}" || true
}

# Refuse root-owned trees before removing containers: normal builds never repair
# permissions, and legacy slots remain runnable via run.sh --wip unchanged.
bad_owner="$(find "$state_dir" -maxdepth 2 ! -user "$(id -u)" -print -quit)"
if [[ ! -w "$state_dir" || -n "$bad_owner" ]]; then
  release_die "WIP path ${bad_owner:-$state_dir} is not owned/writable by host uid $(id -u); choose a fresh WIP instance with --recreate, or have the user run agent-sudo chown -R $(id -u):$(id -g) -- '${bad_owner:-$state_dir}' (no automatic chown or deletion)"
fi
# The remote half of --recreate and --refresh-containers runs on each Spark from
# that host's own $HOME (uids differ between hosts). The root is WIP_ROOT when
# given, else the source of the existing container's /wip mount, else the
# canonical default <cache root>/builds/wip[-WIP_INSTANCE], the same default
# ensure_remote_container creates. Only a root strictly under <cache root>/builds/
# is checked or cleared; anything else is refused before a container or file is
# touched. A container created before the PeerSwarm move may still mount
# the pre-PeerSwarm builds tree under ~/.cache. --recreate accepts that mounted root for cleanup
# only (the new container then takes the canonical default); --refresh-containers
# refuses it, because the payload it preserves would not be mounted again.
# The case stays while exited pre-move containers remain (78 on cassowary on
# 2026-11-30); it goes once Council #36
# Phase E/GC removes them. `check-recreate`/`check-refresh` print
# the resolved root; `clear` takes it back explicitly, because the container that
# named it is gone by then.
# WIP_ROOT as the Spark legs resolve it: the same <rel> under each host's own
# cache root (release_remote_wip_rel), unexpanded for that host's shell.
wip_remote_wip_root=__default__
((wip_spark_leg == 0)) || wip_remote_wip_root="$(release_remote_wip_root)" || exit 2
wip_remote_root_script="$(cat <<'ROOT'
set -euo pipefail
action="$1" root="$2" instance="$3" container="$4" cache_root="$5"
shift 5
[[ "$instance" != __none__ ]] || instance=
[[ "$cache_root" == /?* ]] || { echo "$(hostname): unresolved cache root '$cache_root'" >&2; exit 2; }
source=explicit
if [[ "$root" == __default__ ]]; then
  source=mount
  root="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}' "$container" 2>/dev/null || true)"
  [[ -n "$root" ]] || { source=default; root="$cache_root/builds/wip${instance:+-$instance}"; }
fi
resolved="$(realpath -m -- "$root")"
case "$resolved" in
  "$(realpath -m -- "$cache_root/builds")"/?*) ;;
  "$(realpath -m -- "$HOME/.cache/cuteafd/builds")"/?*)
    if [[ "$action" == clear || ( "$action" == check-recreate && "$source" == mount ) ]]; then
      echo "$(hostname): $root is a pre-PeerSwarm WIP root, accepted for cleanup only" >&2
    else
      echo "$(hostname): refusing WIP root $root: a pre-PeerSwarm root under ~/.cache/cuteafd is only retired by --recreate of the container that mounts it; new roots go under $cache_root/builds/" >&2
      exit 2
    fi ;;
  *) echo "$(hostname): refusing WIP root $root: not under $cache_root/builds/" >&2; exit 2 ;;
esac
case "$action" in
  check-recreate|check-refresh)
    bad_owner=
    [[ ! -e "$resolved" ]] || bad_owner="$(find "$resolved" -maxdepth 2 ! -user "$(id -u)" -print -quit)"
    if [[ -e "$resolved" && ( ! -w "$resolved" || -n "$bad_owner" ) ]]; then
      echo "WIP path ${bad_owner:-$resolved} is not owned/writable by host uid $(id -u); choose a fresh WIP instance with --recreate, or have the user run agent-sudo chown -R $(id -u):$(id -g) -- '${bad_owner:-$resolved}' (no automatic chown or deletion)" >&2
      exit 2
    fi
    printf '%s\n' "$resolved" ;;
  clear)
    for part in "$@"; do
      case "$part" in
        build|output|slots|incoming|run|cache) rm -rf -- "${resolved:?}/$part" ;;
        *) echo "$(hostname): refusing to clear WIP part $part" >&2; exit 2 ;;
      esac
    done ;;
  *) echo "$(hostname): unknown WIP root action $action" >&2; exit 2 ;;
esac
ROOT
)"
declare -A wip_remote_roots=()
wip_remote_root() { # ACTION HOST ROOT [PART...]
  local action="$1" host="$2" root="$3"
  wip_require_container_seed_lease "$host"
  shift 3
  ssh -o BatchMode=yes "$host" bash -s -- "$action" "$root" "${WIP_INSTANCE:-__none__}" "$spark_container" \
    "$(release_remote_cache_root)" "$@" <<<"$wip_remote_root_script"
}
check_remote_wip_root_ownership() { # recreate|refresh
  local host root
  # Refuse before removing any container or payload, including remote uid-1001
  # trees. Legacy root slots stay available until an operator chooses a new root.
  ((recreate_remote == 0)) || for host in "${wip_container_hosts[@]}"; do
    root="$(wip_remote_root "check-$1" "$host" "$wip_remote_wip_root")" ||
      release_die "$host: refusing to touch its WIP containers or root (see above)"
    wip_remote_roots[$host]="$root"
  done
}
if ((recreate)); then
  check_remote_wip_root_ownership recreate
  echo "== discarding persistent WIP containers and build caches =="
  remove_wip_containers
  # The frozen source and global stores survive. --recreate clears this
  # instance's build payloads even when its host-backed root was implicit.
  wip_recreate_parts=(build output slots incoming run cache)
  for part in "${wip_recreate_parts[@]}"; do
    ((recreate_local == 0)) || rm -rf "$state_dir/$part"
  done
  ((recreate_remote == 0)) || wip_nest_rm_path "$(wip_nest_mountpoint)/build-cache/wip/${WIP_INSTANCE:-_default}"
  ((recreate_remote == 0)) || for host in "${wip_container_hosts[@]}"; do
    wip_remote_root clear "$host" "${wip_remote_roots[$host]:?unchecked WIP root on $host}" "${wip_recreate_parts[@]}" ||
      release_die "$host: clearing its WIP root failed"
  done
fi
if ((refresh_containers)); then
  check_remote_wip_root_ownership refresh
  echo "== refreshing persistent WIP containers (preserving slots and build caches) =="
  remove_wip_containers
fi

preflight_existing_container_images() {
  local expected actual host coordinator_device
  expected="$(docker image inspect -f '{{.Id}}' "$COORDINATOR_DOCKER_DEV")"
  if docker container inspect "$coordinator_container" >/dev/null 2>&1; then
    actual="$(docker inspect -f '{{.Image}}' "$coordinator_container")"
    [[ "$actual" == "$expected" ]] ||
      release_die "$coordinator_container uses an old development image; rerun ./wip.sh --recreate"
    coordinator_device="$(
      docker inspect -f \
        '{{range .HostConfig.DeviceRequests}}{{range .DeviceIDs}}{{println .}}{{end}}{{end}}' \
        "$coordinator_container"
    )"
    # CDI records the request as nvidia.com/gpu=UUID; containers made with --gpus record the bare UUID.
    coordinator_device="${coordinator_device#nvidia.com/gpu=}"
    [[ "$coordinator_device" == "$RELEASE_COORDINATOR_GPU_UUID" ]] ||
      release_die "$coordinator_container is not bound to the configured physical GPU; rerun ./wip.sh --recreate"
  fi
  ((wip_spark_leg)) || return 0
  local image_host="${wip_image_host:-$seed_host}"
  expected="$(spark_image_layers "$image_host" "$SPARK_EXPERT_DOCKER_DEV")"
  for host in "${wip_container_hosts[@]}"; do
    actual="$(ssh -o BatchMode=yes "$host" "id=\$(docker inspect -f '{{.Image}}' '$spark_container' 2>/dev/null) && docker image inspect -f '{{json .RootFS.Layers}}' \"\$id\" 2>/dev/null || true")"
    [[ -z "$actual" || "$actual" == "$expected" ]] ||
      release_die "$host $spark_container uses an old development image; rerun ./wip.sh --recreate"
  done
}

wip_pin_dev_images
preflight_existing_container_images
if ((wip_spark_leg)); then
  distribute_spark_dev_image
  for host in "${wip_container_hosts[@]}"; do wip_pin_spark_host "$host"; done
fi

# wip_kache_cap HOST CONTAINER ARCH: the kache size cap for this build of
# CONTAINER: this run's CUTEAFD_KACHE_MAX_SIZE (validated), else sized on HOST
# (empty: this host) from the free space of the store CONTAINER mounts at
# /opt/cuteafd-kache-cache/ARCH (scripts/build/kache-max-size.py). Resolved for
# every build and passed on its docker exec, so a reused container never keeps
# the cap it was created with. Empty when the store cannot be located: the
# container then sizes it from its view of the same bind mount.
wip_kache_cap() {
  local host="$1" container="$2" arch="$3" helper="$repo_root/scripts/build/kache-max-size.py" format store
  if [[ -n "${CUTEAFD_KACHE_MAX_SIZE:-}" ]]; then
    python3 "$helper" / || release_die "invalid CUTEAFD_KACHE_MAX_SIZE=${CUTEAFD_KACHE_MAX_SIZE}"
    return 0
  fi
  format="{{range .Mounts}}{{if eq .Destination \"/opt/cuteafd-kache-cache/$arch\"}}{{.Source}}{{end}}{{end}}"
  if [[ -z "$host" ]]; then
    store="$(docker inspect -f "$format" "$container" 2>/dev/null)" && [[ -n "$store" ]] &&
      env -u CUTEAFD_KACHE_MAX_SIZE python3 "$helper" "$store" && return 0
  else
    ssh -o BatchMode=yes "$host" "store=\$(docker inspect -f '$format' '$container' 2>/dev/null) && [ -n \"\$store\" ] && env -u CUTEAFD_KACHE_MAX_SIZE python3 - \"\$store\"" <"$helper" &&
      return 0
  fi
  cuteafd_compiler_cache_warn "cannot size the kache store of $container${host:+ on $host}; the container sizes it"
  printf '\n'
}

# wip_kache_max_size_arg: this run's CUTEAFD_KACHE_MAX_SIZE for a remote leg,
# validated here, or __unset__.
wip_kache_max_size_arg() {
  if [[ -z "${CUTEAFD_KACHE_MAX_SIZE:-}" ]]; then printf '__unset__\n'; return 0; fi
  python3 "$repo_root/scripts/build/kache-max-size.py" / || release_die "invalid CUTEAFD_KACHE_MAX_SIZE=${CUTEAFD_KACHE_MAX_SIZE}"
}

# wip_container_gpu_ok CONTAINER: its GPU still answers NVML.
wip_container_gpu_ok() {
  timeout 60 docker exec "$1" nvidia-smi -L >/dev/null 2>&1
}

ensure_local_container() {
  local image_id container_id
  image_id="$(docker image inspect -f '{{.Id}}' "$COORDINATOR_DOCKER_DEV")"
  if docker container inspect "$coordinator_container" >/dev/null 2>&1; then
    [[ "$(docker inspect -f '{{.Config.User}}' "$coordinator_container")" == "$(id -u):$(id -g)" ]] ||
      release_die "$coordinator_container is a legacy root WIP container; run.sh --wip still works, but rebuilding requires --recreate with a fresh writable WIP_ROOT"
    [[ "$(docker inspect -f '{{index .Config.Labels "io.cuteafd.build-caches"}}' "$coordinator_container")" == "${CUTEAFD_BUILD_CACHES:-on}:$wip_toolchain_hash" ]] ||
      release_die "$coordinator_container cache plan changed; rerun ./wip.sh --recreate"
    container_id="$(docker inspect -f '{{.Image}}' "$coordinator_container")"
    [[ "$container_id" == "$image_id" ]] ||
      release_die "$coordinator_container uses an old development image; rerun ./wip.sh --recreate"
    if [[ -n "$wip_mount_root" ]]; then
      [[ "$(realpath -m "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}' "$coordinator_container")")" == "$(realpath "$wip_mount_root")" ]] ||
        release_die "$coordinator_container has a different /wip build mount; rerun ./wip.sh --recreate"
    fi
    # A stopped container still binds its recorded host directories and docker start
    # fails if one has vanished. Re-create exactly those sources (not a fresh plan,
    # which differs under other CUTEAFD_* settings) with the plan's ownership checks.
    docker inspect -f '{{range .Mounts}}{{if eq .Type "bind"}}{{println .Source}}{{end}}{{end}}' "$coordinator_container" |
      python3 "$repo_root/scripts/build/precreate-binds.py" "$(cuteafd_cache_root)" "$wip_mount_root" ||
      release_die "$coordinator_container bind sources cannot be prepared; rerun ./wip.sh --recreate"
    [[ "$(docker inspect -f '{{.State.Running}}' "$coordinator_container")" == true ]] ||
      docker start "$coordinator_container" >/dev/null
    docker exec "$coordinator_container" test -d /export-slots ||
      release_die "$coordinator_container lacks host worker admission; rerun ./wip.sh --recreate"
    # A container can outlive its GPU access (a host daemon-reload drops NVML in
    # running containers). Its state is all on the /wip bind mount, so recreate it
    # rather than fail later in the export.
    if wip_container_gpu_ok "$coordinator_container"; then
      local existing_mem=""
      existing_mem="$(docker inspect -f '{{.HostConfig.Memory}}' "$coordinator_container" 2>/dev/null || true)"
      if [[ "$existing_mem" == 0 ]]; then
        echo "WIP: $coordinator_container has no Docker memory cap; rerun ./wip.sh --refresh-containers to apply the coordinator memory limit" >&2
      fi
      docker exec "$coordinator_container" mkdir -p /wip/build /wip/output /wip/slots /wip/incoming /wip/run /wip/cache
      return
    fi
    echo "WIP: $coordinator_container lost GPU access (nvidia-smi -L failed); recreating it" >&2
    docker rm -f "$coordinator_container" >/dev/null
  fi
  if [[ ! -v wip_coordinator_memory_args ]] && declare -F wip_resolve_coordinator_memory_budget >/dev/null 2>&1; then
    wip_resolve_coordinator_memory_budget
  fi
  cuteafd_cdi_gpu_args "$RELEASE_COORDINATOR_GPU_UUID" || exit 2
  local -a args=(
    run -d --name "$coordinator_container" --restart no
    ${wip_coordinator_memory_args[@]+"${wip_coordinator_memory_args[@]}"}
    --label "io.cuteafd.build-caches=${CUTEAFD_BUILD_CACHES:-on}:$wip_toolchain_hash"
    --user "$(id -u):$(id -g)"
    -e HOME=/wip/home -e "USER=$(id -un)" -e "LOGNAME=$(id -un)"
    "${CUTEAFD_CDI_ARGS[@]}"
    --net=host --ipc=host --security-opt seccomp=unconfined
    --ulimit memlock=-1:-1 --cap-add IPC_LOCK
    -v "$hf_home:$hf_home:ro" -v "$hf_home:/root/.cache/huggingface:ro"
    -e "WIP_INSTANCE=${WIP_INSTANCE:-}" -e "WIP_ROOT=${WIP_ROOT:-}"
    -e HF_HOME="$hf_home"
    -e CUDA_VISIBLE_DEVICES="$RELEASE_COORDINATOR_GPU_UUID"
    -e NVIDIA_VISIBLE_DEVICES="$RELEASE_COORDINATOR_GPU_UUID"
  )
  local -a cache_args=()
  local cache_plan
  cache_plan="$(cuteafd_build_cache_docker_args "$wip_mount_root" /wip/home "$wip_toolchain_hash")" || release_die "WIP cache plan failed"
  mapfile -t cache_args <<<"$cache_plan"
  args+=("${cache_args[@]}")
  mkdir -p "$wip_mount_root/home"
  args+=(-v "$wip_mount_root:/wip")
  [[ ! -e /dev/infiniband ]] || args+=(--device=/dev/infiniband)
  # sparknest keeps hub/ as a symlink into its mount; expose it at the same path.
  [[ ! -d /mnt/sparknest ]] || args+=(-v /mnt/sparknest:/mnt/sparknest:ro)
  docker "${args[@]}" "$COORDINATOR_DOCKER_DEV" sleep infinity >/dev/null
  docker exec "$coordinator_container" mkdir -p /wip/build /wip/output /wip/slots /wip/incoming /wip/run /wip/cache
}

ensure_remote_container() {
  local host="$1" cache_staging= cache_helper_dir cpu_only=0
  wip_require_container_seed_lease "$host"
  # Dual-use 3-slot seeds (kakapo/cassowary) keep CPU-only WIP containers even
  # when serving in SPARK_HOSTS; serving launches separate GPU-bound inference
  # containers and only stages artifacts from /wip.
  release_is_lan_seed "$host" && cpu_only=1
  {
    if cache_staging="$(release_remote_cache_path "$host" "kache-helper${WIP_INSTANCE:+-$WIP_INSTANCE}")"; then
      printf -v cache_helper_dir '%q' "$cache_staging/scripts/build"
      if ! ssh -o BatchMode=yes "$host" "mkdir -p $cache_helper_dir" ||
         ! scp -q "$repo_root/scripts/build/compiler-cache.sh" "$repo_root/scripts/build/assert-build-filesystem.py" "$repo_root/scripts/build/build-caches.sh" "$repo_root/scripts/build/build-cache-plan.py" "$repo_root/scripts/build/kache-max-size.py" "$host:$cache_staging/scripts/build/" ||
         ! ssh -o BatchMode=yes "$host" "mkdir -p ${cache_helper_dir%/build}/lib" ||
         ! scp -q "$repo_root/scripts/lib/cdi-gpus.sh" "$repo_root/scripts/lib/cuteafd_paths.py" "$host:$cache_staging/scripts/lib/"; then
        cuteafd_compiler_cache_warn 'cannot stage Spark cache helper'
        cache_staging=
      fi
    else
      cuteafd_compiler_cache_warn 'cannot stage Spark cache helper'
      cache_staging=
    fi
  }
  local kache_max_size
  kache_max_size="$(wip_kache_max_size_arg)" || exit 2
  ssh -o BatchMode=yes "$host" bash -s -- \
    "$spark_container" "${wip_spark_image_ids[$host]}" \
    "$(printf '%q' "${CUTEAFD_KACHE_SPARK-__unset__}")" \
    "$(printf '%q' "${CUTEAFD_KACHE_REMOTE-__unset__}")" \
    "$(printf '%q' "${CUTEAFD_KACHE_SPARK_CACHE_DIR:-__unset__}")" \
    "$(printf '%q' "${cache_staging:-__unset__}")" "${WIP_INSTANCE:-__none__}" "$wip_remote_wip_root" \
    "$(base64 -w0 "$repo_root/scripts/build/assert-build-filesystem.py")" "${CUTEAFD_SCCACHE_CUDA:-0}" "${CUTEAFD_BUILD_CACHES:-on}" "$wip_toolchain_hash" \
    "$(release_remote_cache_root)" "$kache_max_size" "$cpu_only" <<'REMOTE'
set -euo pipefail
container="$1"
image="$2"
cpu_only="${15:?missing LAN build-only flag}"
instance="${7:-__none__}"
[[ "$instance" != __none__ ]] || instance=
root="${8:-__default__}"
# This host's canonical cache root, expanded from its own $HOME by the ssh login shell.
cache_root="${13:?missing remote cache root}"
[[ "$cache_root" == /?* ]] || { echo "unresolved remote cache root: $cache_root" >&2; exit 2; }
[[ "$root" != __default__ ]] || root="$cache_root/builds/wip${instance:+-$instance}"
# The staged helpers have no checkout to resolve from, so they get the cache root
# explicitly. A new or reused WIP root lives strictly under <cache root>/builds/
# (nested custom roots such as builds/configured/wip included); a pre-PeerSwarm
# root (cuteafd_paths.LEGACY_REMOTE_CACHE_ROOT) is retired with --recreate or --refresh-containers.
case "$(realpath -m -- "$root")" in
  "$(realpath -m -- "$cache_root/builds")"/?*) export CUTEAFD_CACHE_ROOT="$cache_root" ;;
  *) echo "WIP_ROOT $root is outside $cache_root/builds/ on $(hostname); new WIP roots go under the host's peerswarm.state/caches" >&2; exit 2 ;;
esac
printf '%s' "$9" | base64 -d | python3 - "$root"
mkdir -p "$root"
cache_args=()
export CUTEAFD_BUILD_CACHES="${11:-on}" CUTEAFD_SCCACHE_CUDA="${10:-1}"
[[ "$3" == __unset__ ]] || export CUTEAFD_KACHE="$3"
if [[ "$4" == __unset__ ]]; then unset CUTEAFD_KACHE_REMOTE
else export CUTEAFD_KACHE_REMOTE="$4"; fi
[[ "${5:-__unset__}" == __unset__ ]] || export CUTEAFD_KACHE_CACHE_DIR="$5"
# The operator's override (validated before it left raptor). Without one, drop any
# value inherited from this host's shell: the plan sizes the store from its disk.
if [[ "${14:-__unset__}" == __unset__ ]]; then unset CUTEAFD_KACHE_MAX_SIZE
else export CUTEAFD_KACHE_MAX_SIZE="${14}"; fi
[[ -f "$6/scripts/build/build-caches.sh" ]] || { echo "Spark cache helper not staged" >&2; exit 2; }
source "$6/scripts/build/build-caches.sh"
[[ -f "$6/scripts/lib/cdi-gpus.sh" ]] || { echo "Spark CDI helper not staged" >&2; exit 2; }
source "$6/scripts/lib/cdi-gpus.sh"
cuteafd_build_cache_defaults
cache_plan="$(cuteafd_build_cache_docker_args "$root" /wip/home "${12:?}" prepare "$(uname -m)" --spark-wip)" || exit 2
# A stopped container keeps its bind sources and environment across docker start.
l2= deferred_l2=
while IFS= read -r arg; do
  case "$arg" in
    CUTEAFD_KACHE_IMMUTABLE_SHA256=*) l2="${arg#*=}" ;;
    io.cuteafd.kache-l2-deferred=*) deferred_l2="${arg#*=}" ;;
  esac
done <<<"$cache_plan"
mapfile -t cache_args <<<"$cache_plan"
image_id="$(docker image inspect -f '{{.Id}}' "$image")"
if docker container inspect "$container" >/dev/null 2>&1; then
  existing_l2="$(docker inspect -f '{{index .Config.Labels "io.cuteafd.kache-l2"}}' "$container")"
  # A temporary outage may keep an already mounted, matching binary. The
  # in-container check revalidates the bind before configuring the daemon.
  if [[ "$existing_l2" != "$l2" ]]; then
    if [[ -n "$deferred_l2" && "$existing_l2" == "$deferred_l2" ]]; then
      if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" != true ]]; then
        echo "$container cannot restart with its Spark kache L2 bind while SparkNest is unavailable; retry after recovery or rerun ./wip.sh --recreate for L1" >&2
        exit 2
      fi
      echo "$container keeping existing Spark kache bind during outage" >&2
    elif [[ -z "$existing_l2" && -n "$l2" &&
            "$(docker inspect -f '{{index .Config.Labels "io.cuteafd.kache-l2-deferred"}}' "$container")" == "$l2" ]]; then
      echo "$container keeping L1 after recovery; use --recreate to enable L2" >&2
    else
      echo "$container Spark kache L2 changed; rerun ./wip.sh --recreate" >&2
      exit 2
    fi
  fi
  if [[ "$cpu_only" == 1 ]]; then
    # Docker device requests may be CDI or legacy --gpus; fail closed even
    # for a stopped old GPU-bound seed container before docker start.
    [[ "$(docker inspect -f '{{index .Config.Labels "io.cuteafd.wip-cpu-seed"}}' "$container")" == 1 &&
       "$(docker inspect -f '{{len .HostConfig.DeviceRequests}}' "$container")" == 0 ]] ||
      { echo "$container is not a verified CPU-only seed container; rerun ./wip.sh --seed $(hostname -s) --role expert --refresh-containers (or --role both)" >&2; exit 2; }
  fi
  [[ "$(docker inspect -f '{{.Config.User}}' "$container")" == "$(id -u):$(id -g)" ]] ||
    { echo "$container is a legacy root WIP container; run.sh --wip still works, but rebuilding requires --recreate with a fresh writable WIP_ROOT" >&2; exit 2; }
  [[ "$(docker inspect -f '{{index .Config.Labels "io.cuteafd.build-caches"}}' "$container")" == "${CUTEAFD_BUILD_CACHES:-on}:${12:?}" ]] ||
    { echo "$container cache plan changed; rerun ./wip.sh --recreate" >&2; exit 2; }
  container_id="$(docker inspect -f '{{.Image}}' "$container")"
  if [ "$container_id" != "$image_id" ]; then
    echo "$container uses an old development image; rerun ./wip.sh --recreate" >&2
    exit 2
  fi
  if [[ -n "$root" ]]; then
    [[ "$(realpath -m "$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/wip"}}{{.Source}}{{end}}{{end}}' "$container")")" == "$(realpath "$root")" ]] ||
      { echo "$container has a different /wip build mount; rerun ./wip.sh --recreate" >&2; exit 2; }
  fi
  [ "$(docker inspect -f '{{.State.Running}}' "$container")" = true ] || docker start "$container" >/dev/null
  docker exec "$container" test -d /export-slots || { echo "$container lacks host worker admission; rerun ./wip.sh --recreate" >&2; exit 2; }
  docker exec "$container" mkdir -p /wip/build /wip/output /wip/slots /wip/incoming /wip/run /wip/cache
  exit 0
fi
bad_owner="$(find "$root" -maxdepth 2 ! -user "$(id -u)" -print -quit)"
if [[ ! -w "$root" || -n "$bad_owner" ]]; then
  echo "WIP path ${bad_owner:-$root} is not owned/writable by host uid $(id -u); choose a fresh WIP instance with --recreate, or have the user run agent-sudo chown -R $(id -u):$(id -g) -- '${bad_owner:-$root}' (no automatic chown or deletion)" >&2
  exit 2
fi
mkdir -p "$root/home"
hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
gpu_args=()
if [[ "$cpu_only" == 1 ]]; then
  gpu_args=(--label io.cuteafd.wip-cpu-seed=1 -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void)
else
  cuteafd_cdi_gpu_args all || exit 2
  gpu_args=("${CUTEAFD_CDI_ARGS[@]}")
fi
args=(
  run -d --init --name "$container" --restart no
  --label "io.cuteafd.build-caches=${CUTEAFD_BUILD_CACHES:-on}:${12:?}"
  --label "io.cuteafd.kache-l2=$l2"
  --user "$(id -u):$(id -g)"
  -e HOME=/wip/home -e "USER=$(id -un)" -e "LOGNAME=$(id -un)"
  "${gpu_args[@]}" --net=host --ipc=host --security-opt seccomp=unconfined
  --ulimit memlock=-1:-1 --cap-add IPC_LOCK
  -v "$hf_home:$hf_home:ro" -v "$hf_home:/root/.cache/huggingface:ro"
  -e "WIP_INSTANCE=$instance" -e "WIP_ROOT=$root"
  -e HF_HOME="$hf_home"
)
args+=("${cache_args[@]}")
[[ -z "$root" ]] || args+=(-v "$root:/wip")
[ ! -e /dev/infiniband ] || args+=(--device=/dev/infiniband)
[ ! -d /mnt/sparknest ] || args+=(-v /mnt/sparknest:/mnt/sparknest:ro)
docker "${args[@]}" "$image" sleep infinity >/dev/null
docker exec "$container" mkdir -p /wip/build /wip/output /wip/slots /wip/incoming /wip/run /wip/cache
REMOTE
}

# Content-keyed slot reuse. The build key is the committed source tree (with
# each submodule's pinned commit, as gitlinks in the tree), the slot's config,
# every resolved build scope, the Spark role set and both dev images. A clean
# checkout whose key matches a sealed slot elsewhere on these hosts adopts that
# slot (hardlinks, seal verified, identity resealed) instead of rebuilding.
# Dirty trees, --from-slot clones and CUTEAFD_WIP_REUSE=off always build.
# Host CPU targets of the coordinator slot (scripts/build/host-isa.sh): this
# host's own ISA unless CUTEAFD_WIP_HOST_ISA names a list (base first). The
# Spark leg always builds its one GB10 target.
source "$repo_root/scripts/build/host-isa.sh"
wip_coordinator_host_isa="$(cuteafd_host_isa_list wip "${CUTEAFD_WIP_HOST_ISA:-}")" ||
  release_die "CUTEAFD_WIP_HOST_ISA: ${CUTEAFD_WIP_HOST_ISA:-}"
wip_coordinator_host_isa="${wip_coordinator_host_isa//$'\n'/ }"
# Coordinator Cargo features, keyed into the build and recorded in the slot's
# build phases. jemalloc is opt-in for the same allocator A/B as release builds.
wip_cargo_features="${CUTEAFD_WIP_CARGO_FEATURES:-}"
wip_cargo_features="${wip_cargo_features//,/ }"
for feature in $wip_cargo_features; do
  [[ "$feature" == jemalloc || "$feature" =~ ^dev-[a-z0-9-]+$ ]] || release_die "CUTEAFD_WIP_CARGO_FEATURES: expected jemalloc or dev-* features ($feature)"
done
wip_cargo_features="$(echo $wip_cargo_features)"
wip_build_key=""
wip_coordinator_key=""
wip_expert_key=""
wip_reuse_mode="${CUTEAFD_WIP_REUSE:-on}"
case "$wip_reuse_mode" in on|off) ;; *) release_die "CUTEAFD_WIP_REUSE must be on or off" ;; esac
if [[ "$source_revision" != *dirty* && "$source_revision" != unknown && -z "$from_slot" ]]; then
  wip_build_key="$(
    wip_print_build_key_inputs "$source_revision" "$staging_dir/cuteafd.config" "$wip_coordinator_host_isa" |
      sha256sum | awk '{print $1}'
  )"
  # Each role's key adds the dev image that builds it.
  wip_coordinator_key="$(printf '%s coordinator %s\n' "$wip_build_key" \
    "$(docker image inspect -f '{{.Id}}' "$COORDINATOR_DOCKER_DEV")" | sha256sum | awk '{print $1}')"
  if ((wip_spark_leg && !wip_from_slot_nest_source)); then
    wip_expert_key="$(printf '%s spark-expert %s\n' "$wip_build_key" \
      "${wip_spark_image_ids[$seed_host]}" | sha256sum | awk '{print $1}')"
  fi
  echo "WIP build key: $wip_build_key (coordinator $wip_coordinator_key${wip_expert_key:+, expert $wip_expert_key})"
  if ((!recreate)) && [[ "$role" != expert && -f "$state_dir/slots/$slot/coordinator/META.json" ]]; then
    wip_bk_resolve_args=(
      "$repo_root/scripts/lib/wip_slot_lifecycle.py" resolve-slot
      --state-dir "$state_dir" --cache-root "$(cuteafd_cache_root)"
      --instance "${WIP_INSTANCE:-}" --slot "$slot"
      --revision "$source_revision" --role coordinator
      --build-key "$wip_coordinator_key" --base-build-key "$wip_build_key"
      --owner "${PEERSWARM_PEER:-}" --item-id "${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}"
      --task "${CUTEAFD_WIP_TASK:-}"
    )
    ((auto_name)) && wip_bk_resolve_args+=(--auto-name)
    wip_bk_res="$(python3 "${wip_bk_resolve_args[@]}")"
    wip_bk_parsed="$(python3 -c 'import json,sys; d=json.loads(sys.argv[1]); print("\t".join([d["slot"], d["action"], str(int(bool(d["auto_named"]))), str(int(bool(d["redirected"])))]))' "$wip_bk_res")"
    IFS=$'\t' read -r wip_bk_slot wip_bk_action wip_bk_auto wip_bk_redir <<<"$wip_bk_parsed"
    if [[ "$wip_bk_slot" != "$slot" ]]; then
      slot="$wip_bk_slot"
      release_register_wip_slots "$slot"
      wip_slot_action="$wip_bk_action"
      wip_slot_auto_named="$wip_bk_auto"
      wip_slot_redirected=1
      echo "WIP_RESOLVED_SLOT=$slot requested=$wip_requested_slot instance=${WIP_INSTANCE:-} action=$wip_slot_action auto_named=$wip_slot_auto_named revision=$source_revision"
      wip_slot_writer '' claim --root "$state_dir" --slot "$slot" --generation "$wip_generation"
      python3 "$repo_root/scripts/lib/wip_slot_lifecycle.py" record-slot-owner \
        --state-dir "$state_dir" --instance "${WIP_INSTANCE:-}" --slot "$slot" \
        --requested-slot "${CUTEAFD_WIP_REQUESTED_SLOT:-$wip_requested_slot}" \
        --from-slot "${from_slot:-}" --revision "$source_revision" \
        --base-build-key "${wip_build_key:-}" \
        --owner "${PEERSWARM_PEER:-}" --item-id "${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}" \
        --task "${CUTEAFD_WIP_TASK:-}"
    fi
  fi
fi

# wip_reuse_role ROLE HOST ROOT: adopt a verified slot with this key on HOST.
wip_reuse_role() {
  local role="$1" host="$2" root="$3" key="$4" found builds wip_root_record="${WIP_ROOT:-}"
  [[ -n "$key" ]] || return 1
  # A Spark's slot records its own host's WIP root (its container mount), not raptor's.
  [[ -z "$host" || -z "$wip_root_record" ]] || wip_root_record="$root"
  # Locally the shared builds root; on a Spark, the canonical builds directory
  # holding its WIP roots (ensure_remote_container admits no other root).
  if [[ -z "$host" ]]; then
    builds="$(cuteafd_cache_root)/builds"
  else
    local rel
    rel="$(release_remote_cache_rel)"
    case "$root" in
      */"$rel"/builds/?*) builds="${root%/"$rel"/builds/*}/$rel/builds" ;;
      *) return 1 ;;
    esac
  fi
  local -a find_cmd=(python3 - find --key "$key" --role "$role" --slot "$slot" --builds "$builds" --exclude-root "$root")
  local -a adopt_cmd=(python3 - adopt --key "$key" --role "$role" --root "$root"
    --slot "$slot" --generation "$wip_generation" --instance "${WIP_INSTANCE:-}" --wip-root "$wip_root_record")
  if [[ -z "$host" ]]; then
    found="$("${find_cmd[@]}" <"$repo_root/scripts/build/wip-slot-reuse.py")" || return 1
  else
    found="$(ssh -o BatchMode=yes "$host" "$(printf '%q ' "${find_cmd[@]}")" <"$repo_root/scripts/build/wip-slot-reuse.py")" || return 1
  fi
  # find returns ROOT/slots/SLOT/ROLE. Protect a different instance's
  # verified source before adopt reads it, including on a remote seed.
  if [[ "$found" != "$root/slots/$slot/$role" ]]; then
    local source_root="${found%/slots/*}" source_name="${found%/*}"
    local source_instance=
    if [[ "${source_root##*/}" =~ ^wip-([A-Za-z0-9][A-Za-z0-9._-]{0,40})$ ]]; then
      source_instance="${BASH_REMATCH[1]}"
    fi
    WIP_INSTANCE="$source_instance" WIP_ROOT="$source_root" \
      release_register_wip_slots "${source_name##*/}"
  fi
  if [[ -z "$host" ]]; then
    "${adopt_cmd[@]}" --source "$found" <"$repo_root/scripts/build/wip-slot-reuse.py"
  else
    ssh -o BatchMode=yes "$host" "$(printf '%q ' "${adopt_cmd[@]}" --source "$found")" <"$repo_root/scripts/build/wip-slot-reuse.py"
  fi
}

echo "== ensuring persistent WIP development containers =="
# The serving Sparks' containers, plus the build-only seed's own build container.
wip_hosts_for_containers=("${wip_container_hosts[@]}")
ensure_local_container
remote_pids=()
((wip_spark_leg)) || wip_hosts_for_containers=()
for host in "${wip_hosts_for_containers[@]}"; do
  ensure_remote_container "$host" &
  remote_pids+=("$!")
done
remote_failed=0
for pid in "${remote_pids[@]}"; do wait "$pid" || remote_failed=1; done
((remote_failed == 0)) || release_die "one or more Spark WIP containers could not be prepared"
for host in "${wip_hosts_for_containers[@]}"; do wip_claim_spark "$host"; done

wip_coordinator_processes_active() {
  docker exec "$coordinator_container" bash -lc '
for pid_file in /wip/run/*.pid; do
  [ -f "$pid_file" ] || continue
  pid="$(<"$pid_file")"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && exit 0
done
exit 1
'
}

wip_expert_processes_active() {
  local host
  ((wip_spark_leg)) || return 1
  for host in "${wip_container_hosts[@]}"; do
    if ssh -o BatchMode=yes "$host" docker exec -i "$spark_container" bash -s <<'CONTAINER'
for pid_file in /wip/run/*.pid; do
  [ -f "$pid_file" ] || continue
  pid="$(<"$pid_file")"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null && exit 0
done
exit 1
CONTAINER
    then
      return 0
    fi
  done
  return 1
}

if [[ "$role" == coordinator && -n "$from_slot" ]]; then
  release_stop_wip_coordinator
  wip_coordinator_processes_active &&
    release_die "a coordinator WIP process remains active; stop it before building"
  if wip_expert_processes_active; then
    echo "== preserving resident Spark experts during coordinator-only build =="
  fi
elif wip_coordinator_processes_active || wip_expert_processes_active; then
  release_die "a WIP CUTEAFD process is active; stop it before synchronizing or building"
fi

wip_clone_role() {
  local host="$1" role="$2" root="$state_dir"
  if [[ -n "$host" ]]; then
    root="$(wip_spark_mount "$host")"
  fi
  wip_slot_writer "$host" clone --root "$root" --slot "$slot" --generation "$wip_generation" \
    --role "$role" --source "$root/slots/$from_slot/$role"
  if [[ -n "$host" ]]; then
    wip_clone_created_remote_hosts+=("$host")
    wip_clone_created_remote_roots+=("$root")
  fi
}

# Re-seal $from_slot's SparkNest archive under $slot locally on this host
# and stage it atomically onto SparkNest without contacting the build host.
wip_clone_expert_via_nest() {
  local work="$state_dir/incoming/nest-clone.$slot.$wip_generation.$$"
  local dir new_fp new_archive stage_out bytes wrote_new
  dir="$(wip_nest_slot_dir "$slot")"
  rm -rf "$work"
  mkdir -p "$work"
  if ! (
    set -euo pipefail
    zstd -d -q <"$wip_from_slot_nest_archive" | tar -C "$work" -xf -
  ); then
    chmod -R u+w "$work" 2>/dev/null || true
    rm -rf "$work"
    release_die "could not extract source SparkNest archive $wip_from_slot_nest_archive for clone $slot"
  fi
  new_fp="$(python3 - "$work" "$slot" <<'PYCLONE'
import hashlib, json, pathlib, sys
work, target_slot = pathlib.Path(sys.argv[1]), sys.argv[2]
meta = json.loads((work / "META.json").read_bytes())
meta.update(cloned_from=meta.get("cloned_from") or meta["slot"], slot=target_slot)
meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
new_fp = hashlib.sha256(meta_bytes).hexdigest()
(work / "META.json").write_bytes(meta_bytes)
(work / "FINGERPRINT").write_text(new_fp + "\n", encoding="utf-8")
print(new_fp)
PYCLONE
  )" || { chmod -R u+w "$work" 2>/dev/null || true; rm -rf "$work"; release_die "failed to re-seal SparkNest clone $from_slot -> $slot"; }
  new_archive="$dir/$new_fp.tar.zst"
  stage_out="$(wip_nest_pack_and_seal "" "$dir" "$new_archive" "$work")" || {
    chmod -R u+w "$work" 2>/dev/null || true
    rm -rf "$work"
    release_die "could not stage cloned SparkNest archive $new_archive"
  }
  chmod -R u+w "$work" 2>/dev/null || true
  rm -rf "$work"
  IFS=$'\t' read -r bytes wrote_new <<<"$stage_out"
  [[ "$bytes" =~ ^[1-9][0-9]*$ ]] ||
    release_die "invalid SparkNest clone staging metadata for $new_archive"
  wip_nest_staged=1
  wip_nest_archive="$new_archive"
  wip_nest_fingerprint="$new_fp"
  wip_nest_archive_bytes="$bytes"
  [[ "$wrote_new" != 1 ]] || wip_clone_created_nest_archive="$new_archive"
  echo "WIP slot cloned via SparkNest: $from_slot -> $slot ($new_archive, $bytes bytes)"
}

if [[ -n "$from_slot" ]]; then
  echo "== cloning WIP slot $from_slot -> $slot =="
  [[ ! -e "$state_dir/slots/$slot" && ! -L "$state_dir/slots/$slot" ]] || release_die "destination already exists: $state_dir/slots/$slot"
  wip_clone_created_slot=1
  wip_clone_role '' coordinator
  if ((wip_spark_leg)); then
    if ((wip_from_slot_nest_source)); then
      wip_clone_expert_via_nest
    elif [[ "$role" == coordinator ]]; then
      wip_clone_role "$seed_host" spark-expert
    fi
  fi
fi

# Reuse needs each role's slot on the host that builds it: raptor and the seed.
wip_reused_coordinator=0
wip_reused_expert=0
if [[ -n "$wip_build_key" && "$wip_reuse_mode" == on ]]; then
  reuse_started=$SECONDS
  seed_wip_root=""
  ((wip_spark_leg == 0 || wip_from_slot_nest_source == 1)) ||
    seed_wip_root="$(ssh -o BatchMode=yes "$seed_host" "docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container'")"
  if [[ "$role" != expert ]] && wip_reuse_role coordinator "" "$(realpath "$state_dir")" "$wip_coordinator_key"; then
    wip_reused_coordinator=1
  fi
  if [[ "$role" != coordinator && -n "$seed_wip_root" ]]; then
    rm -f "$state_dir/slots/$slot/spark-nest.json"
    if wip_reuse_role spark-expert "$seed_host" "$seed_wip_root" "$wip_expert_key"; then
      wip_reused_expert=1
    fi
  fi
  echo "WIP phase reuse: $((SECONDS - reuse_started))s (coordinator $wip_reused_coordinator, expert $wip_reused_expert)"
fi

sync_local_source() {
  docker exec "$coordinator_container" rm -rf /wip/source.next
  docker cp -a "$staging_dir/." "$coordinator_container:/wip/source.next"
  docker exec "$coordinator_container" bash -lc 'rm -rf /wip/source && mv /wip/source.next /wip/source'
}

sync_seed_source() {
  wip_require_lan_seed_lease "$seed_host"
  local remote_staging
  # Inside the seed's WIP root, as on raptor: the WIP_ROOT (or default) that
  # ensure_remote_container created there, under the seed's own cache root.
  remote_staging="$(release_remote_cache_path "$seed_host" "builds/$(release_remote_wip_rel)/source-staging")"
  local sync=rsync started=$SECONDS
  if [[ "$wip_seed_rdma" == 1 ]] && command -v rdmasync >/dev/null 2>&1 && ssh -o BatchMode=yes "$seed_host" 'command -v rdmasync >/dev/null'; then
    sync=rdmasync
  fi
  ssh -o BatchMode=yes "$seed_host" "mkdir -p '$remote_staging'"
  if [[ "$sync" == rdmasync ]]; then
    rdmasync -a --delete --rdma=required --rdma-show-config "$staging_dir/" "$seed_host:$remote_staging/"
  elif [[ "$wip_seed_rdma" == 0 ]]; then
    # 10 GbE seed: its LAN address, AES-GCM and no ssh compression.
    rsync -a --delete -e "$release_rsh ${release_bulk_ssh_opts[*]} -o HostName=$wip_seed_addr -o HostKeyAlias=$seed_host" \
      "$staging_dir/" "$seed_host:$remote_staging/"
  else
    rsync -a --delete "$staging_dir/" "$seed_host:$remote_staging/"
  fi
  echo "WIP phase expert source-sync: $((SECONDS - started))s ($sync${wip_seed_addr:+ via $wip_seed_addr})"
  ssh -o BatchMode=yes "$seed_host" \
    "docker exec '$spark_container' rm -rf /wip/source.next && docker cp -a '$remote_staging/.' '$spark_container:/wip/source.next' && docker exec '$spark_container' bash -lc 'rm -rf /wip/source && mv /wip/source.next /wip/source'"
}

# Native/AOT outputs are cached by input key (build-wip-artifacts.sh). The
# per-instance store is <root>/cache/native-store; the host-wide store is
# <cache root>/native-store/<arch> (on a Spark or seed, that host's canonical
# root from release_remote_cache_root). Entries move between them as hardlinks
# (same NVMe filesystem; immutable once published) and are verified against
# their NATIVE_SHA256SUMS by the build before reuse.
# native_store_sync HOST ROOT ARCH KEYFILE import|publish (HOST "" = local)
native_store_sync() {
  local host="$1" root="$2" arch="$3" output="$4" direction="$5"
  local script='
set -euo pipefail
root="$1"; arch="$2"; output="$3"; direction="$4"; cache_root="${5:?missing cache root}"
[[ "$cache_root" == /?* ]] || { echo "native cache: unresolved cache root $cache_root" >&2; exit 2; }
[[ -s "$root/output/$output/.native-cache-key" ]] || exit 0
read -r scope key <"$root/output/$output/.native-cache-key"
[[ "$scope" =~ ^[a-z-]+-[0-9]+$ && "$key" =~ ^[0-9a-f]{64}$ ]] || exit 0
local_entry="$root/cache/native-store/$scope/$key"
global_root="$cache_root/native-store/$arch/$scope"
global_entry="$global_root/$key"
if [[ "$direction" == import ]]; then
  [[ -f "$global_entry/COMPLETE" && ! -e "$local_entry" ]] || exit 0
  mkdir -p "$(dirname "$local_entry")"
  stage="$local_entry.import-$$"
  cp -al "$global_entry" "$stage" 2>/dev/null || cp -a "$global_entry" "$stage"
  mv -T "$stage" "$local_entry" 2>/dev/null || rm -rf "$stage"
  echo "native cache: imported $scope/$key from the host store"
else
  [[ -f "$local_entry/COMPLETE" && ! -e "$global_entry" ]] || exit 0
  mkdir -p "$global_root"
  stage="$global_root/.publish-$key-$$"
  cp -al "$local_entry" "$stage" 2>/dev/null || cp -a "$local_entry" "$stage"
  mv -T "$stage" "$global_entry" 2>/dev/null || rm -rf "$stage"
  echo "native cache: published $scope/$key to the host store"
  # Bound the host store: the most recently used entries per scope.
  find "$global_root" -mindepth 2 -maxdepth 2 -name COMPLETE -printf "%T@ %h\n" |
    sort -rn | tail -n +"$((${CUTEAFD_WIP_NATIVE_KEEP:-16} + 1))" | cut -d" " -f2- |
    while IFS= read -r stale; do rm -rf "$stale"; done
fi
'
  if [[ -z "$host" ]]; then
    bash -c "$script" native-store "$root" "$arch" "$output" "$direction" "$(cuteafd_cache_root)" || true
  else
    ssh -o BatchMode=yes "$host" bash -s -- "$root" "$arch" "$output" "$direction" "$(release_remote_cache_root)" <<<"$script" || true
  fi
}

# A cluster tier for Spark native entries on sparknest, so every seed (and a
# fresh LAN-only seed) reuses an export any seed already built: one sealed
# zstd tar per key at build-cache/wip-native/<arch>/<scope>/<key>.tar.zst,
# imported into the host store before the host-to-instance import and published
# after the host publish. The newest CUTEAFD_WIP_NEST_NATIVE_KEEP (8) per scope
# survive (CUTEAFD_WIP_NEST_NATIVE=off skips the tier). Entries are re-verified
# against NATIVE_SHA256SUMS before reuse.
# native_store_nest HOST ARCH ROOT OUTPUT import|publish
native_store_nest() {
  local host="$1" arch="$2" root="$3" output="$4" direction="$5"
  [[ "${CUTEAFD_WIP_NEST_NATIVE:-on}" == on ]] || return 0
  local script="$wip_nest_settle_script"'
set -euo pipefail
arch="$1"; root="$2"; output="$3"; direction="$4"; keep="$5"; cache_root="${6:?missing cache root}"
[[ "$cache_root" == /?* ]] || { echo "native cache: unresolved cache root $cache_root" >&2; exit 2; }
mountpoint -q /mnt/sparknest && command -v nest >/dev/null || exit 0
[[ -s "$root/output/$output/.native-cache-key" ]] || exit 0
read -r scope key <"$root/output/$output/.native-cache-key"
[[ "$scope" =~ ^[a-z-]+-[0-9]+$ && "$key" =~ ^[0-9a-f]{64}$ ]] || exit 0
nest_root="/mnt/sparknest/build-cache/wip-native/$arch/$scope"
archive="$nest_root/$key.tar.zst"
global_root="$cache_root/native-store/$arch/$scope"
global_entry="$global_root/$key"
if [[ "$direction" == import ]]; then
  [[ -f "$archive" && ! -f "$global_entry/COMPLETE" && ! -f "$root/cache/native-store/$scope/$key/COMPLETE" ]] || exit 0
  mkdir -p "$global_root"
  stage="$global_root/.nest-$key-$$"
  rm -rf "$stage"; mkdir -p "$stage"
  if zstd -d -q <"$archive" | tar -C "$stage" -xf - && [[ -f "$stage/COMPLETE" ]]; then
    mv -T "$stage" "$global_entry" 2>/dev/null || rm -rf "$stage"
    touch "$archive" 2>/dev/null || true
    echo "native cache: imported $scope/$key from sparknest"
  else
    rm -rf "$stage"
  fi
else
  [[ -f "$global_entry/COMPLETE" ]] || exit 0
  if [[ -f "$archive" ]]; then touch "$archive" 2>/dev/null || true; exit 0; fi
  mkdir -p "$nest_root"
  partial="$nest_root/.$key.partial-$$"
  tar -C "$global_entry" -cf - . | zstd -T0 -3 -q >"$partial"
  mv -T "$partial" "$archive"
  nest_settle "$archive" && nest seal "$archive" >/dev/null
  echo "native cache: published $scope/$key to sparknest"
  # Bound the tier: the most recently used entries per scope.
  ls -1t "$nest_root"/*.tar.zst 2>/dev/null | tail -n +"$((keep + 1))" |
    while IFS= read -r stale; do nest rm "$stale" >/dev/null || true; done
  rm -f "$nest_root"/.*.partial-* 2>/dev/null || true
fi
'
  timeout --kill-after=10 900 ssh -o BatchMode=yes "$host" bash -s -- "$arch" "$root" "$output" "$direction" \
    "${CUTEAFD_WIP_NEST_NATIVE_KEEP:-8}" "$(release_remote_cache_root)" <<<"$script" || true
}

# native_store_has HOST ROOT OUTPUT: the per-instance store holds a complete entry
# for the key the rust phase recorded.
native_store_has() {
  local probe
  probe="$(cat "$repo_root/scripts/build/wip-native-store.sh")"'
read -r scope key <"$1/output/$2/.native-cache-key" &&
  wip_native_store_valid "$1/cache/native-store/$scope/$key" "$1/output/$2/.native-cache-required"
'
  if [[ -z "$1" ]]; then
    bash -c "$probe" native-store "$2" "$3"
  else
    ssh -o BatchMode=yes "$1" bash -c "$(printf '%q' "$probe")" native-store "$2" "$3"
  fi
}

# Docker exec and SSH do not forward client's signals to the actual build.
# Leave stdin open until cancellation, then wait for the remote supervisor to
# close the channel after its process group (including exporters) has drained.
wip_pipe() {
  python3 "$repo_root/scripts/build/build-process.py" --pipe --grace 20 "$@"
}
wip_exec() {
  local docker_cli="$1" verb="$2"
  shift 2
  wip_pipe -- "$docker_cli" "$verb" -i "$@"
}

# Read one sealed bind-mounted artifact. When the Spark half was staged onto
# SparkNest, read directly from the verified local archive without contacting or
# locking the build host. Otherwise, LAN and counted seed reads after the expert lease require a
# fresh exact seed lease, including the mount inspection itself.
# The child writes the artifact directly; resource logs cannot pollute bytes.
wip_read_seed_artifact() {
  local rel="$1" dest="$2" command
  if (( ${wip_nest_staged:-0} == 1 )) && [[ -n "${wip_nest_archive:-}" && -f "$wip_nest_archive" && "$rel" == "slots/$slot/spark-expert/"* ]]; then
    local member="${rel#slots/$slot/spark-expert/}"
    python3 - "$wip_nest_archive" "$member" "$dest" <<'PYREAD'
import pathlib, subprocess, sys, tarfile
archive, member, dest = sys.argv[1:4]
target = member.lstrip("./")
proc = subprocess.Popen(["zstd", "-d", "-q", "-c", archive], stdout=subprocess.PIPE)
found = False
try:
    assert proc.stdout is not None
    with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
        for info in tf:
            name = info.name.lstrip("./")
            if name == target:
                if not info.isfile():
                    raise SystemExit(f"non-regular archive member: {info.name}")
                fh = tf.extractfile(info)
                if fh is None:
                    raise SystemExit(f"unreadable archive member: {info.name}")
                data = fh.read()
                if not data:
                    raise SystemExit(f"empty archive member: {info.name}")
                pathlib.Path(dest).write_bytes(data)
                found = True
                break
finally:
    if proc.stdout is not None:
        proc.stdout.close()
    if found:
        proc.terminate()
        proc.wait()
    else:
        rc = proc.wait()
        if rc != 0:
            raise SystemExit(f"zstd failed ({rc}) reading {archive}")
if not found:
    raise SystemExit(f"missing archive member {target} in {archive}")
PYREAD
    return $?
  fi
  command="root=\$(docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container') && test -n \"\$root\" && test -s \"\$root/$rel\""
  if [[ -n "${wip_counted_seed:-}" ]]; then
    command+=" && grep -Fxq '$wip_seed_fingerprint' \"\$root/slots/$slot/spark-expert/FINGERPRINT\""
  fi
  command+=" && cat \"\$root/$rel\""
  if wip_seed_needs_lease "$seed_host"; then
    local seed_locks
    seed_locks="$(wip_spark_full_lock_csv "$seed_host")"
    local -a args=(--locks "$seed_locks" --exclusive
      --wait "${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}" --max-run 150 --owner wip-seed-artifact)
    wip_lease_exec "${args[@]}" -- "$repo_root/scripts/build/clock-resume" bash -c 'timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=10 "$1" "$2" >"$3"' read-seed "$seed_host" "$command" "$dest"
  else
    timeout 120 ssh -o BatchMode=yes -o ConnectTimeout=10 "$seed_host" "$command" >"$dest"
  fi
}

# Fetch the verified SM121 Spark role receipt from the sealed spark-expert slot on the seed host.
wip_fetch_qwen4_moe_spark_receipt() {
  local dest="$1" remote_path
  remote_path="slots/$slot/spark-expert/workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json"
  mkdir -p "$(dirname "$dest")"
  rm -f "$dest" "$dest.tmp"
  if ! wip_read_seed_artifact "$remote_path" "$dest.tmp" || [[ ! -s "$dest.tmp" ]]; then
    rm -f "$dest.tmp"
    release_die "$seed_host: missing or empty Spark Qwen4 MoE role receipt at $remote_path"
  fi
  mv "$dest.tmp" "$dest"
}

build_coordinator() {
  echo "== incrementally building coordinator slot $slot =="
  local phase="${1:-all}"
  local export_source="${2:?build_coordinator requires frozen source directory}"
  [[ "$phase" == native ]] || sync_local_source
  local image_id image_layers
  image_id="$(docker image inspect -f '{{.Id}}' "$COORDINATOR_DOCKER_DEV")"
  image_layers="$(docker image inspect -f '{{json .RootFS.Layers}}' "$COORDINATOR_DOCKER_DEV")"
  local -a cache_env=(-e CUTEAFD_KACHE= -e CUTEAFD_SCCACHE_CUDA=0 -e "CUTEAFD_BUILD_CACHES=${CUTEAFD_BUILD_CACHES:-on}")
  if [[ "${CUTEAFD_SCCACHE_CUDA:-0}" == 1 ]]; then
    if docker exec "$coordinator_container" test -d /opt/cuteafd-sccache-cache; then
      cache_env+=(-e CUTEAFD_SCCACHE_CUDA=1)
    else
      cuteafd_compiler_cache_warn 'WIP sccache mount absent; --recreate to enable CUDA caching'
    fi
  fi
  if [[ -n "${CUTEAFD_KACHE:-}" ]]; then
    if docker exec "$coordinator_container" test -x /opt/cuteafd-kache; then
      local kache_cap
      kache_cap="$(wip_kache_cap '' "$coordinator_container" "$(uname -m)")" || exit 2
      cache_env+=(-e CUTEAFD_KACHE=/opt/cuteafd-kache -e "CUTEAFD_KACHE_MAX_SIZE=$kache_cap")
    else
      cuteafd_compiler_cache_warn 'WIP cache mounts absent; --recreate to enable caching'
    fi
  fi
  local -a coordinator_build=(docker exec \
    "${cache_env[@]}" \
    -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void \
    -e "CUTEAFD_WIP_DEV_IMAGE_ID=$image_id" -e "CUTEAFD_WIP_NATIVE_CACHE=${CUTEAFD_WIP_NATIVE_CACHE:-on}" -e "CUTEAFD_WIP_EXPORT_CACHE=${CUTEAFD_WIP_EXPORT_CACHE:-on}" -e "CUTEAFD_WIP_EXPORT_LINEINFO=${CUTEAFD_WIP_EXPORT_LINEINFO:-OFF}" \
    -e "CUTEAFD_WIP_HOST_ISA=${wip_coordinator_host_isa:-${CUTEAFD_WIP_HOST_ISA:-}}" \
    -e "CUTEAFD_WIP_CARGO_FEATURES=${wip_cargo_features:-}" \
    -e "CUTEAFD_EXPORT_JOBS=${wip_coordinator_export_jobs:-${CUTEAFD_EXPORT_JOBS:-}}" -e "CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-}" -e "RUST_TEST_THREADS=${RUST_TEST_THREADS:-}" -e "CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-}" \
    -e "CUTEAFD_WIP_EXL3_AOT=${CUTEAFD_WIP_EXL3_AOT:-ON}" \
    -e "CUTEAFD_WIP_VISION_ATTENTION_AOT=${CUTEAFD_WIP_VISION_ATTENTION_AOT:-OFF}" \
    -e "CUTEAFD_WIP_FITQ2_NON128_AOT=${CUTEAFD_WIP_FITQ2_NON128_AOT:-OFF}" \
    -e "CUTEAFD_WIP_FITQ2_VISION_AOT=${CUTEAFD_WIP_FITQ2_VISION_AOT:-OFF}" \
    -e "CUTEAFD_WIP_V41_AOT=${CUTEAFD_WIP_V41_AOT:-OFF}" \
    -e "CUTEAFD_WIP_NVFP4_AOT=${CUTEAFD_WIP_NVFP4_AOT:-ON}" \
    -e "CUTEAFD_WIP_AUDIO_AOT=$audio_aot" \
    -e "CUTEAFD_WIP_DSV4_MAX_CONTEXT=${CUTEAFD_WIP_DSV4_MAX_CONTEXT:-1048576}" \
    -e "CUTEAFD_WIP_DSV4_AOT=${CUTEAFD_WIP_DSV4_AOT:-OFF}" \
    -e "CUTEAFD_WIP_GLM_AOT=${CUTEAFD_WIP_GLM_AOT:-OFF}" \
    -e "CUTEAFD_WIP_GLM54_AOT=${CUTEAFD_WIP_GLM54_AOT:-OFF}" \
    -e "CUTEAFD_WIP_LING33_AOT=${CUTEAFD_WIP_LING33_AOT:-OFF}" \
    -e "CUTEAFD_WIP_CONTEXT_SPLIT_AOT=${CUTEAFD_WIP_CONTEXT_SPLIT_AOT:-ON}" \
    -e "CUTEAFD_WIP_MIMO_AOT=${CUTEAFD_WIP_MIMO_AOT:-OFF}" \
    -e "CUTEAFD_WIP_MIMO_GEOMETRIES=${CUTEAFD_WIP_MIMO_GEOMETRIES:-mimo}" \
    -e "CUTEAFD_WIP_GLMF_AOT=${CUTEAFD_WIP_GLMF_AOT:-OFF}" \
    -e "CUTEAFD_WIP_GLMF_WIDE_DECODE_ROWS=${CUTEAFD_WIP_GLMF_WIDE_DECODE_ROWS:-128}" \
    -e "CUTEAFD_WIP_QWEN4_AOT=${CUTEAFD_WIP_QWEN4_AOT:-OFF}" \
    -e "CUTEAFD_WIP_QWEN_DENSE_AOT=${CUTEAFD_WIP_QWEN_DENSE_AOT:-OFF}" \
    -e "CUTEAFD_WIP_STEP5_AOT=${CUTEAFD_WIP_STEP5_AOT:-OFF}" \
    -e "CUTEAFD_WIP_KIMIK3_AOT=${CUTEAFD_WIP_KIMIK3_AOT:-OFF}" \
    -e "CUTEAFD_WIP_MUSE_AOT=${CUTEAFD_WIP_MUSE_AOT:-OFF}" \
    -e "CUTEAFD_WIP_ML4_AOT=${CUTEAFD_WIP_ML4_AOT:-OFF}" \
    -e "CUTEAFD_WIP_MINIMAX_AOT=${CUTEAFD_WIP_MINIMAX_AOT:-OFF}" \
    -e "CUTEAFD_WIP_INKLING2_AOT=${CUTEAFD_WIP_INKLING2_AOT:-OFF}" \
    -e "CUTEAFD_WIP_INKLING2_MINI_AOT=${CUTEAFD_WIP_INKLING2_MINI_AOT:-OFF}" \
    -e "CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE=${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}" \
    -e "CUTEAFD_WIP_HY4F_LIVE_CORE=${CUTEAFD_WIP_HY4F_LIVE_CORE:-OFF}" \
    -e "CUTEAFD_WIP_V41_MUL1_A8_DECODE=${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}" \
    -e "CUTEAFD_WIP_FITQ_A8_DECODE=${CUTEAFD_WIP_FITQ_A8_DECODE-qwen4moe;glmf;nemochonk;nemochonk_nano;nemochonk_flash;glimmer;hy4f;glm54;ling33;v41_fitq}" \
    -e "CUTEAFD_WIP_FITQ_RAGGED=${CUTEAFD_WIP_FITQ_RAGGED:-}" \
    -e "CUTEAFD_WIP_FITQ_DENSE_CODES=${CUTEAFD_WIP_FITQ_DENSE_CODES:-}" \
    -e "CUTEAFD_WIP_HY4F_AOT=${CUTEAFD_WIP_HY4F_AOT:-OFF}" \
    -e "CUTEAFD_WIP_HY4_AOT=${CUTEAFD_WIP_HY4_AOT:-OFF}" \
    -e "CUTEAFD_WIP_ERNIE55F_AOT=${CUTEAFD_WIP_ERNIE55F_AOT:-OFF}" \
    -e "CUTEAFD_WIP_LFM3_AOT=${CUTEAFD_WIP_LFM3_AOT:-OFF}" \
    -e "CUTEAFD_WIP_ERGO_AOT=${CUTEAFD_WIP_ERGO_AOT:-OFF}" \
    -e "CUTEAFD_WIP_ERGO_BMS=${CUTEAFD_WIP_ERGO_BMS:-OFF}" \
    -e "CUTEAFD_WIP_QWEN4_MOE_AOT=${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}" \
    -e "CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT=${CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT:-OFF}" \
    -e "CUTEAFD_WIP_NEMOCHONK_AOT=${CUTEAFD_WIP_NEMOCHONK_AOT:-OFF}" \
    -e "CUTEAFD_WIP_MUSE_GLIMMER_AOT=${CUTEAFD_WIP_MUSE_GLIMMER_AOT:-OFF}" \
    ${wip_live_row_env[@]+"${wip_live_row_env[@]}"} \
    -e "CUTEAFD_WIP_EXPERT_FAMILIES=$wip_coordinator_expert_families" \
    -e "CUTEAFD_WIP_GENERIC_SPARK_COUNTS=${CUTEAFD_WIP_GENERIC_SPARK_COUNTS:-}" \
    -e "CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES=$bf16_families" \
    "$coordinator_container" \
    python3 /wip/source/scripts/build/build-process.py --channel --timeout 7200 -- \
    /wip/source/scripts/build/build-wip-artifacts.sh \
    /wip/source coordinator 120 /wip/build/coordinator /wip/output/coordinator)
  # Cargo and CPU-only AOT exports both run without hardware GPU locks.
  # When CUTEAFD_WIP_BUILD_SLOT=on (e.g. wip-cards), each phase runs niced
  # inside a counting CPU build slot (scripts/build/build-slot.sh).
  local rust_status=0 attempt
  # One retry: a coordinator Rust exec has twice reported 127 although the phase
  # inside the container completed (open issue). The phase is idempotent and a
  # retry over a fresh Cargo target takes seconds; a real compile error fails twice.
  if [[ "$phase" != native ]]; then
    for attempt in 1 2; do
      rust_status=0
      if [[ "${CUTEAFD_WIP_BUILD_SLOT:-off}" == on ]]; then
        wip_validate_build_max_run
        wip_lease_exec --locks build --wait "${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}" --max-run "$wip_build_max_run_s" --nice 19 --stop-grace 25 --owner "wip-rust" -- \
          "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/build/build-process.py" --pipe --grace 15 -- "${coordinator_build[@]:0:2}" -i "${coordinator_build[@]:2}" rust || rust_status=$?
      else
        wip_exec "${coordinator_build[@]}" rust || rust_status=$?
      fi
      ((rust_status != 0 && rust_status != 124 && attempt == 1)) || break
      echo "WIP coordinator Rust phase exited $rust_status; retrying once" >&2
      # The retry appends to the phase table, so the first attempt's time stays recorded.
      coordinator_build=("${coordinator_build[@]:0:2}" -e CUTEAFD_WIP_PHASE_APPEND=1 "${coordinator_build[@]:2}")
    done
    if ((rust_status == 124)) && [[ "${CUTEAFD_WIP_BUILD_SLOT:-off}" == on ]]; then
      release_die "coordinator WIP Rust phase timed out (exit 124: either the ${wip_build_max_run_s}s --max-run lease bound was exceeded — raise CUTEAFD_WIP_BUILD_MAX_RUN_S — or the inner 7200s build-process.py timeout expired)"
    fi
    ((rust_status == 0)) || release_die "coordinator WIP Rust phase failed (exit $rust_status)"
  fi
  [[ "$phase" != rust ]] || return 0
  local -a coordinator_finalize_env=()
  if [[ -n "${wip_spark_exl3_tmp:-}" ]]; then
    coordinator_finalize_env+=(-e "CUTEAFD_WIP_SPARK_EXL3_RECEIPT=/wip/${wip_spark_exl3_tmp#"$state_dir"/}")
  fi
  local qwen4_spark_receipt_host=""
  if [[ "${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}" == ON ]]; then
    coordinator_finalize_env+=(-e CUTEAFD_WIP_QWEN4_MOE_AOT=ON)
    if [[ "${wip_spark_leg:-0}" == 1 ]]; then
      local qwen4_spark_receipt_rel="incoming/qwen4moe-spark-role-receipt.${slot}.${wip_generation:-$$}.json"
      qwen4_spark_receipt_host="$state_dir/$qwen4_spark_receipt_rel"
      wip_qwen4_spark_receipt_tmp="$qwen4_spark_receipt_host"
      wip_fetch_qwen4_moe_spark_receipt "$qwen4_spark_receipt_host"
      coordinator_build=("${coordinator_build[@]:0:2}" -e "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT=/wip/$qwen4_spark_receipt_rel" "${coordinator_build[@]:2}")
      coordinator_finalize_env+=(-e CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK=ON)
    fi
  fi
  native_store_sync "" "${state_dir:-/nonexistent}" "$(uname -m)" coordinator import
  if native_store_has "" "${state_dir:-/nonexistent}" coordinator; then
    echo "WIP coordinator export: native cache hit"
    wip_exec docker exec -e CUTEAFD_WIP_NATIVE_REQUIRE_HIT=1 "${coordinator_build[@]:2}" native ||
      release_die "coordinator WIP native restore failed"
  else
    local container_mem_bytes=""
    container_mem_bytes="$(docker inspect -f '{{.HostConfig.Memory}}' "$coordinator_container" 2>/dev/null || true)"
    [[ "$container_mem_bytes" =~ ^[1-9][0-9]*$ ]] || container_mem_bytes=""
    if [[ "${CUTEAFD_WIP_BUILD_SLOT:-off}" == on ]]; then
      wip_validate_build_max_run
      local native_locks native_status=0
      native_locks="$(wip_coordinator_native_locks)"
      echo "WIP coordinator export: CPU export inside a build slot ($native_locks)"
      wip_lease_exec --locks "$native_locks" --wait "${CUTEAFD_WIP_EXPORT_WAIT_S:-14400}" --max-run "$wip_build_max_run_s" --nice 19 --stop-grace 25 --owner "wip-native" -- \
        "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/lib/wip_export_memory.py" exec-with-budget \
          "--memory-limit=${CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT:-}" \
          "--export-jobs=${CUTEAFD_EXPORT_JOBS:-}" \
          "--container-memory-bytes=$container_mem_bytes" -- \
        python3 "$repo_root/scripts/build/build-process.py" --pipe --grace 15 -- "${coordinator_build[@]:0:2}" -i "${coordinator_build[@]:2}" native || native_status=$?
      case "$native_status" in
        0) ;;
        77) release_die "peerswarm refused nested locks ($native_locks) for coordinator WIP CPU export; run without outer --locks or include $native_locks in the outer --locks" ;;
        124) release_die "coordinator WIP CPU export timed out on $native_locks (exit 124: either the ${wip_build_max_run_s}s --max-run lease bound was exceeded — raise CUTEAFD_WIP_BUILD_MAX_RUN_S — or the inner 7200s build-process.py timeout expired)" ;;
        *) release_die "coordinator WIP CPU export failed (exit $native_status)" ;;
      esac
    else
      echo "WIP coordinator export: CPU export"
      python3 "$repo_root/scripts/lib/wip_export_memory.py" exec-with-budget \
        "--memory-limit=${CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT:-}" \
        "--export-jobs=${CUTEAFD_EXPORT_JOBS:-}" \
        "--container-memory-bytes=$container_mem_bytes" -- \
        python3 "$repo_root/scripts/build/build-process.py" --pipe --grace 20 -- "${coordinator_build[@]:0:2}" -i "${coordinator_build[@]:2}" native ||
        release_die "coordinator WIP CPU export failed"
    fi
  fi
  native_store_sync "" "${state_dir:-/nonexistent}" "$(uname -m)" coordinator publish
  wip_exec docker exec -e "CUTEAFD_WIP_SLOT_GENERATION=${wip_generation:-}" -e "CUTEAFD_WIP_BUILD_KEY=${wip_coordinator_key:-}" \
    ${coordinator_finalize_env[@]+"${coordinator_finalize_env[@]}"} \
    -e "CUTEAFD_WIP_PROGRAM_FAMILY=${wip_program_family:-}" \
    -e "CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES=$wip_coordinator_expert_families" "$coordinator_container" \
    python3 /wip/source/scripts/build/build-process.py --channel --timeout 300 -- \
    /wip/source/scripts/build/finalize-wip-slot.sh \
    /wip/source coordinator "$slot" /wip/output/coordinator \
    "$COORDINATOR_DOCKER_DEV" "$image_id" "$image_layers"
  if [[ -n "$qwen4_spark_receipt_host" ]]; then
    rm -f "$qwen4_spark_receipt_host"
    wip_qwen4_spark_receipt_tmp=""
  fi
}

build_expert() (
  wip_require_lan_seed_lease "$seed_host"
  echo "== incrementally building Spark expert slot $slot on $seed_host =="
  sync_seed_source
  local image_id image_layers
  image_id="${wip_spark_image_ids[$seed_host]}"
  image_layers="$wip_spark_image_layers"
  local cache_wrapper= cuda_cache=0 kache_cap=
  if [[ "${CUTEAFD_SCCACHE_CUDA:-0}" == 1 ]]; then
    if ssh -o BatchMode=yes "$seed_host" docker exec "$spark_container" test -d /opt/cuteafd-sccache-cache; then
      cuda_cache=1
    else
      cuteafd_compiler_cache_warn 'Spark WIP sccache mount absent; --recreate to enable CUDA caching'
    fi
  fi
  if [[ -n "${CUTEAFD_KACHE_SPARK:-}" ]]; then
    if ssh -o BatchMode=yes "$seed_host" docker exec "$spark_container" test -x /opt/cuteafd-kache; then
      cache_wrapper=/opt/cuteafd-kache
      kache_cap="$(wip_kache_cap "$seed_host" "$spark_container" aarch64)" || exit 2
    else
      cuteafd_compiler_cache_warn 'Spark WIP cache mounts absent; --recreate to enable caching'
    fi
  fi
  # The role list and build-scope opt-ins travel inside a single quoted remote
  # command so a `tp2;tp3` value is never split by the remote shell.
  local build_command
  # Only the SM120 coordinator exports BMS. Override any persistent
  # container setting for the SM121 expert, including in a paired build.
  build_command="docker exec -i -e 'CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE=OFF' -e 'CUTEAFD_WIP_ERGO_BMS=OFF' -e 'CUTEAFD_WIP_FITQ2_NON128_AOT=OFF' -e 'CUTEAFD_WIP_FITQ2_VISION_AOT=${CUTEAFD_WIP_FITQ2_VISION_AOT:-OFF}' -e 'CUTEAFD_WIP_NANO_REPLY=${CUTEAFD_WIP_NANO_REPLY:-OFF}' -e 'CUDA_VISIBLE_DEVICES=' -e 'NVIDIA_VISIBLE_DEVICES=void' -e 'CUTEAFD_WIP_DEV_IMAGE_ID=$image_id' -e 'CUTEAFD_WIP_NATIVE_CACHE=${CUTEAFD_WIP_NATIVE_CACHE:-on}' -e 'CUTEAFD_WIP_EXPORT_CACHE=${CUTEAFD_WIP_EXPORT_CACHE:-on}' -e 'CUTEAFD_WIP_EXPORT_LINEINFO=${CUTEAFD_WIP_EXPORT_LINEINFO:-OFF}' -e 'CUTEAFD_EXPORT_JOBS=${CUTEAFD_EXPORT_JOBS:-}' -e 'CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-}' -e 'RUST_TEST_THREADS=${RUST_TEST_THREADS:-}' -e 'CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-}' -e 'CUTEAFD_BUILD_CACHES=${CUTEAFD_BUILD_CACHES:-on}' -e 'CUTEAFD_SCCACHE_CUDA=$cuda_cache' -e 'CUTEAFD_KACHE=$cache_wrapper' -e 'CUTEAFD_KACHE_MAX_SIZE=$kache_cap' -e 'CUTEAFD_WIP_SPARK_TP_ROLES=$wip_spark_tp_roles' -e 'CUTEAFD_WIP_EXPERT_FAMILIES=${CUTEAFD_WIP_EXPERT_FAMILIES:-}' -e 'CUTEAFD_WIP_GENERIC_SPARK_COUNTS=${CUTEAFD_WIP_GENERIC_SPARK_COUNTS:-}' -e 'CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES=$bf16_families' -e 'CUTEAFD_WIP_EXL3_AOT=${CUTEAFD_WIP_EXL3_AOT:-ON}' -e 'CUTEAFD_WIP_NVFP4_AOT=${CUTEAFD_WIP_NVFP4_AOT:-ON}' -e 'CUTEAFD_WIP_V41_MUL1_A8_DECODE=${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}' -e 'CUTEAFD_WIP_V41_AOT=${CUTEAFD_WIP_V41_AOT:-OFF}' -e 'CUTEAFD_WIP_VISION_ATTENTION_AOT=${CUTEAFD_WIP_VISION_ATTENTION_AOT:-OFF}' -e 'CUTEAFD_WIP_AUDIO_AOT=$audio_aot' -e 'CUTEAFD_WIP_ERGO_AOT=${CUTEAFD_WIP_ERGO_AOT:-OFF}' -e 'CUTEAFD_WIP_QWEN4_MOE_AOT=${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}'${CUTEAFD_WIP_FITQ_RAGGED:+ -e 'CUTEAFD_WIP_FITQ_RAGGED=$CUTEAFD_WIP_FITQ_RAGGED'} '$spark_container' python3 /wip/source/scripts/build/build-process.py --channel --grace 45 --timeout 7200 -- /wip/source/scripts/build/build-wip-artifacts.sh /wip/source expert 121 /wip/build/expert /wip/output/expert"

  wip_pipe --timeout 7260 -- ssh -T -o BatchMode=yes "$seed_host" "$build_command rust" ||
    release_die "Spark WIP Rust phase on $seed_host failed (exit $?)"
  local seed_root
  seed_root="$(ssh -o BatchMode=yes "$seed_host" "docker inspect -f '{{range .Mounts}}{{if eq .Destination \"/wip\"}}{{.Source}}{{end}}{{end}}' '$spark_container'")"
  native_store_nest "$seed_host" aarch64 "$seed_root" expert import
  native_store_sync "$seed_host" "$seed_root" aarch64 expert import
  local restore_command="${build_command/docker exec /docker exec -e CUTEAFD_WIP_NATIVE_REQUIRE_HIT=1 } native"
  if native_store_has "$seed_host" "$seed_root" expert; then
    echo "WIP Spark export: native cache hit"
    wip_pipe --timeout 7260 -- ssh -T -o BatchMode=yes "$seed_host" "$restore_command" ||
      release_die "Spark WIP native restore on $seed_host failed"
  else
    # Both Cargo and CPU-only AOT exports share the seed's counting build lease.
    echo "WIP Spark export: CPU export on $seed_host"
    wip_pipe --timeout 7260 -- ssh -T -o BatchMode=yes "$seed_host" "$build_command native" ||
      release_die "Spark WIP export on $seed_host failed"
  fi
  native_store_sync "$seed_host" "$seed_root" aarch64 expert publish
  native_store_nest "$seed_host" aarch64 "$seed_root" expert publish
  # The slot stores each expert library once; tar, `cp -a` and `docker cp` carry
  # the hard links on to the Sparks.
  wip_pipe --timeout 330 -- ssh -T -o BatchMode=yes "$seed_host" docker exec -i "$spark_container" \
    python3 /wip/source/scripts/lib/link_identical_files.py /wip/output/expert/exl3 /wip/output/expert/fp8 ||
    release_die "Spark WIP library linking on $seed_host failed"
  local qwen4_remote=()
  [[ "${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}" != ON ]] || qwen4_remote=(-e CUTEAFD_WIP_QWEN4_MOE_AOT=ON)
  wip_pipe --timeout 330 -- ssh -T -o BatchMode=yes "$seed_host" docker exec -i -e "CUTEAFD_WIP_SLOT_GENERATION=${wip_generation:-}" -e "CUTEAFD_WIP_BUILD_KEY=${wip_expert_key:-}" ${qwen4_remote[@]+"${qwen4_remote[@]}"} -e "CUTEAFD_WIP_V41_MUL1_A8_DECODE=${CUTEAFD_WIP_V41_MUL1_A8_DECODE:-OFF}" -e "CUTEAFD_WIP_PROGRAM_FAMILY=${wip_program_family:-}" "$spark_container" \
    python3 /wip/source/scripts/build/build-process.py --channel --timeout 300 -- \
    /wip/source/scripts/build/finalize-wip-slot.sh \
    /wip/source spark-expert "$slot" /wip/output/expert \
    "$image_id" "$image_id" "$(printf '%q' "$image_layers")"
  wip_pipe --timeout 330 -- ssh -T -o BatchMode=yes "$seed_host" docker exec -i "$spark_container" \
    python3 /wip/source/scripts/lib/link_identical_files.py --check \
      "/wip/slots/$slot/spark-expert/workspace/.cuteafd-wip/exl3" \
      "/wip/slots/$slot/spark-expert/workspace/.cuteafd-wip/fp8" ||
    release_die "Spark WIP slot library link check on $seed_host failed"
)

# Role builders end here.
wip_retain_counterpart() {
  # Ensure the counterpart remains available on the exact selected source seed,
  # unless the counterpart was already cloned and staged via SparkNest.
  if (( ${wip_from_slot_nest_source:-0} == 1 && ${wip_nest_staged:-0} == 1 )); then
    return 0
  fi
  if [[ -n "$from_slot" && "$role" == coordinator ]] && ((wip_spark_leg)); then
    if ! ssh -o BatchMode=yes "$seed_host" docker exec "$spark_container" test -d "/wip/slots/$slot/spark-expert"; then
      wip_clone_role "$seed_host" spark-expert
    fi
  fi
}

# Attach the sealed Spark SM121 role receipt into an existing/reused/cloned
# coordinator slot when build_coordinator did not run (e.g. --role expert into
# an existing coordinator slot, --from-slot --role expert, or coordinator slot reuse).
wip_sync_qwen4_moe_spark_receipt() {
  local coord_slot="$state_dir/slots/$slot/coordinator"
  if [[ ! -s "$coord_slot/FINGERPRINT" ]]; then
    return 0
  fi
  if [[ "$role" == expert && -z "${from_slot:-}" && ! -f "$coord_slot/workspace/.cuteafd-wip/qwen4moe/kit.json" ]]; then
    return 0
  fi
  local receipt_rel="incoming/qwen4moe-spark-role-receipt.${slot}.${wip_generation:-$$}.json"
  local receipt_host="$state_dir/$receipt_rel"
  wip_qwen4_spark_receipt_tmp="$receipt_host"
  wip_fetch_qwen4_moe_spark_receipt "$receipt_host"
  wip_slot_writer '' attach-qwen4moe-spark \
    --root "$state_dir" --slot "$slot" --generation "$wip_generation" \
    --spark-receipt "$receipt_host" \
    --sparkinfer-lock "$staging_dir/third_party/sparkinfer.lock.json" \
    --kit-helper "$staging_dir/scripts/build/package-qwen4moe-program-kit.py" \
    --expected-build-key "${wip_coordinator_key:-}"
  rm -f "$receipt_host"
  wip_qwen4_spark_receipt_tmp=""
}

# How a sealed Spark slot reaches the serving Sparks. A seed on the RoCE fabric
# streams directly (rdmapipe). A LAN-only seed stages one sealed zstd tar to
# sparknest before releasing its build lease (wip_stage_expert_to_nest); with
# sparknest unmounted (or CUTEAFD_WIP_SEED_TRANSFER=stream) it relays one
# compressed stream to the first target, which fans out.
# distribute_expert_slot_from SRC HOST...: stream SRC's sealed slot to each HOST.
distribute_expert_slot_from() {
  local src="$1" host
  shift
  local -a pids=()
  for host in "$@"; do
    (
      set -o pipefail
      local root incoming
      root="$(wip_spark_mount "$host")"
      incoming="$root/incoming/$slot.spark-expert.$wip_generation"
      ssh -o BatchMode=yes "$host" "mkdir -p '$incoming'"
      stream_between_hosts "$src" "docker exec '$spark_container' tar -C '/wip/slots/$slot/spark-expert' -cf - ." \
        "$host" "tar -C '$incoming' -xf -"
      wip_publish_expert "$host" "$root" "$incoming"
    ) &
    pids+=("$!")
  done
  local failed=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  ((failed == 0)) || release_die "Spark WIP slot distribution from $src failed"
}

distribute_expert_slot() {
  ssh -o BatchMode=yes "$seed_host" \
    "docker exec '$spark_container' test -s '/wip/slots/$slot/spark-expert/FINGERPRINT'" ||
    return 0
  local seed_fingerprint host
  local -a all_targets=() targets=()
  if (($# > 0)); then
    all_targets=("$@")
  else
    all_targets=("${wip_target_hosts[@]}")
  fi
  ((${#all_targets[@]})) || { echo "Spark WIP slot $slot has no remote distribution targets"; return 0; }
  seed_fingerprint="$(ssh -o BatchMode=yes "$seed_host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")"
  for host in "${all_targets[@]}"; do
    [[ "$(ssh -o BatchMode=yes "$host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT' 2>/dev/null" || true)" == "$seed_fingerprint" ]] ||
      targets+=("$host")
  done
  if ((${#targets[@]} == 0)); then
    if (($# > 0)); then
      echo "Spark WIP slot $slot is already on ${all_targets[*]}"
    else
      echo "Spark WIP slot $slot is already on every target host"
    fi
    return 0
  fi
  local started=$SECONDS mode=stream
  [[ "${wip_seed_rdma:-1}" == 1 ]] || mode=relay
  echo "== distributing Spark WIP slot $slot from $seed_host to ${targets[*]} ($mode) =="
  if [[ "$mode" == relay ]]; then
    # One compressed crossing of the seed's 10 GbE link, then fan out on RoCE.
    distribute_expert_slot_from "$seed_host" "${targets[0]}"
    ((${#targets[@]} == 1)) || distribute_expert_slot_from "${targets[0]}" "${targets[@]:1}"
  else
    distribute_expert_slot_from "$seed_host" "${targets[@]}"
  fi
  echo "WIP phase expert distribute: $((SECONDS - started))s ($mode, ${#targets[@]} hosts)"
  local expected actual
  expected="$(ssh -o BatchMode=yes "$seed_host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")"
  for host in "${all_targets[@]}"; do
    actual="$(ssh -o BatchMode=yes "$host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")"
    [[ "$actual" == "$expected" ]] || release_die "$host received a mismatched WIP slot fingerprint"
  done
}

wip_check_expert_readiness() {
if ((wip_spark_leg)) && [[ "$role" != coordinator || -n "$from_slot" ]]; then
ssh -o BatchMode=yes "$seed_host" docker exec -i "$spark_container" bash -s -- "$slot" "$seed_host" <<'CONTAINER'
set -euo pipefail
slot="$1"
test -s "/wip/slots/$slot/spark-expert/FINGERPRINT" || { echo "$2: missing or empty /wip/slots/$slot/spark-expert/FINGERPRINT" >&2; exit 1; }
test -s "/wip/slots/$slot/spark-expert/workspace/cuteafd.config" || { echo "$2: missing or empty /wip/slots/$slot/spark-expert/workspace/cuteafd.config" >&2; exit 1; }
CONTAINER
fi
}

# wip_distribute_locks: full member+companion locks of the distribution targets,
# plus the LAN or counted build seed ONLY when the Spark half is not staged on
# SparkNest; even seed reads must not cross another job's exclusive lease.
wip_distribute_locks() {
  local host
  local -a hosts=() targets=()
  mapfile -t targets < <(wip_distribute_target_hosts)
  for host in "${targets[@]}"; do
    [[ -n "$host" ]] || continue
    hosts+=("$host")
  done
  if (( ${wip_nest_staged:-0} == 0 )) && wip_seed_needs_lease "$seed_host"; then
    hosts+=("$seed_host")
  fi
  ((${#hosts[@]})) || return 0
  wip_spark_full_lock_csv "${hosts[@]}"
}

wip_distribute_target_hosts() {
  if (( ${wip_from_slot_nest_source:-0} == 1 )); then
    ((${#wip_hosts[@]})) || return 0
    printf '%s\n' "${wip_hosts[@]}"
  else
    ((${#wip_target_hosts[@]})) || return 0
    printf '%s\n' "${wip_target_hosts[@]}"
  fi
}

# wip_distribute_bound BYTES: the enforced hold bound (seconds) for distributing a
# sealed Spark slot of BYTES: 300 s of fixed cost (SSH, fingerprints, sparknest
# seal and replicate) plus BYTES at a conservative 50 MB/s (5% of the seed's
# 10 GbE link), within [600, 3600]; an unknown size takes the ceiling. Measured
# distributions take 9-22 s to 3-6 hosts for ~0.3 GB archives, so the floor
# leaves a wide margin while staying short enough to backfill (hwlock.py).
wip_distribute_bound() {
  local bytes="$1" bound=3600
  [[ "$bytes" =~ ^[0-9]+$ ]] && bound=$((300 + bytes / 50000000))
  ((bound >= 600)) || bound=600
  ((bound <= 3600)) || bound=3600
  printf '%s\n' "$bound"
}

# wip_write_distribute_job FILE: a standalone script that runs
# distribute_expert_slot with this shell's functions and plain variables, for
# hwlock to run as its child. Exported scalars come from the environment, so
# hwlock's CUTEAFD_HW_LOCKS_HELD reaches the job; read-only and Bash's own
# dynamic variables are not replayed.
wip_write_distribute_job() (
  set +u
  local file="$1" command="${2:-distribute_expert_slot}" name attrs arg
  shift 2 || true
  {
    printf 'set -euo pipefail\n'
    declare -f
    for name in $(compgen -v); do
      case "$name" in
        BASH*|COPROC*|COMP_*|EPOCH*|CUTEAFD_HW_LOCKS_HELD|PEERSWARM_LOCKS_HELD|PEERSWARM_SPARK_HOSTS|PEERSWARM_GPU_DEVICES|PEERSWARM_GPU_LOCKS|PEERSWARM_RESOURCE_TICKET|DIRSTACK|EUID|FUNCNAME|GROUPS|HISTCMD|LINENO|OLDPWD|OPTARG|OPTIND|PIPESTATUS|PPID|PWD|RANDOM|SECONDS|SHELLOPTS|SHLVL|SRANDOM|UID|_) continue ;;
      esac
      attrs="${!name@a}"
      [[ "$attrs" != *r* ]] || continue
      [[ "$attrs" != *x* || "$attrs" == *[aA]* ]] || continue
      declare -p "$name"
    done
    printf '%s' "$command"
    for arg in "$@"; do
      printf ' %q' "$arg"
    done
    printf '\n'
  } >"$file"
)

# Stage the sealed Spark expert half onto SparkNest BEFORE releasing the seed
# Spark lease (from any Spark seed -- LAN or RoCE counted/explicit -- whenever
# SparkNest is mounted and stream mode is not selected), replicating onto this
# host so per-host distribution reads from SparkNest and locks one serving
# Spark at a time without re-locking or touching the build seed.
wip_stage_expert_to_nest() {
  ((wip_spark_leg)) || return 0
  (( ${wip_nest_staged:-0} == 0 )) || return 0
  (( ${#wip_target_hosts[@]} )) || return 0
  local transfer_mode="${wip_seed_transfer:-${CUTEAFD_WIP_SEED_TRANSFER:-auto}}"
  [[ "$transfer_mode" != stream ]] || return 0
  wip_require_lan_seed_lease "$seed_host"
  if ! wip_host_has_nest "" || ! wip_host_has_nest "$seed_host"; then
    if [[ "$transfer_mode" == nest ]]; then
      release_die "CUTEAFD_WIP_SEED_TRANSFER=nest requires /mnt/sparknest and nest on $(hostname -s) and $seed_host"
    fi
    return 0
  fi
  if ! ssh -o BatchMode=yes "$seed_host" \
    "docker exec '$spark_container' test -s '/wip/slots/$slot/spark-expert/FINGERPRINT'" 2>/dev/null; then
    return 0
  fi
  if declare -F wip_check_expert_readiness >/dev/null 2>&1; then
    wip_check_expert_readiness
  fi
  local seed_fingerprint dir archive started=$SECONDS meta_out bytes local_host
  seed_fingerprint="$(ssh -o BatchMode=yes "$seed_host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")"
  [[ "$seed_fingerprint" =~ ^[0-9a-f]{64}$ ]] ||
    release_die "$seed_host: invalid Spark WIP slot fingerprint for $slot: $seed_fingerprint"
  dir="$(wip_nest_slot_dir "$slot")"
  archive="$dir/$seed_fingerprint.tar.zst"
  meta_out="$(wip_nest_pack_and_seal "$seed_host" "$dir" "$archive" "/wip/slots/$slot/spark-expert" "$spark_container")" ||
    release_die "could not stage Spark WIP slot $slot to SparkNest from $seed_host"
  IFS=$'\t' read -r bytes _ <<<"$meta_out"
  [[ "$bytes" =~ ^[1-9][0-9]*$ ]] ||
    release_die "SparkNest staging returned invalid metadata for $archive: $meta_out"
  (( ${wip_clone_created_slot:-0} == 0 )) || wip_clone_created_nest_archive="$archive"
  local_host="$(hostname -s)"
  timeout --kill-after=10 1800 nest replicate --hosts "$local_host" --wait "$archive" >/dev/null ||
    release_die "sparknest could not replicate staged Spark WIP slot $archive to $local_host"
  wip_nest_staged=1
  wip_nest_archive="$archive"
  wip_nest_fingerprint="$seed_fingerprint"
  wip_nest_archive_bytes="$bytes"
  echo "WIP phase expert nest-stage: $((SECONDS - started))s ($archive, $bytes bytes, replicated to $local_host)"
}

# Distribute a SparkNest-staged sealed slot to serving Sparks without touching
# or locking the build host. Accepts optional explicit target hosts (defaults
# to wip_distribute_target_hosts).
distribute_expert_slot_from_nest() {
  local -a all_targets=() targets=()
  if (($# > 0)); then
    all_targets=("$@")
  else
    mapfile -t all_targets < <(wip_distribute_target_hosts)
  fi
  ((${#all_targets[@]})) || { echo "Spark WIP slot $slot has no remote distribution targets"; return 0; }
  [[ -n "${wip_nest_archive:-}" && "${wip_nest_fingerprint:-}" =~ ^[0-9a-f]{64}$ ]] ||
    release_die "SparkNest staged archive metadata is incomplete for slot $slot"
  local host
  for host in "${all_targets[@]}"; do
    [[ "$(ssh -o BatchMode=yes "$host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT' 2>/dev/null" || true)" == "$wip_nest_fingerprint" ]] ||
      targets+=("$host")
  done
  if ((${#targets[@]} == 0)); then
    if (($# > 0)); then
      echo "Spark WIP slot $slot is already on ${all_targets[*]}"
    else
      echo "Spark WIP slot $slot is already on every target host"
    fi
    return 0
  fi
  local started=$SECONDS archive="$wip_nest_archive" expected="$wip_nest_fingerprint"
  echo "== distributing Spark WIP slot $slot from SparkNest ($archive) to ${targets[*]} =="
  wip_nest_is_sealed "$archive" || release_die "SparkNest archive is missing or unsealed: $archive"
  local extract_started=$SECONDS
  local -a pids=()
  for host in "${targets[@]}"; do
    (
      set -o pipefail
      local root incoming
      root="$(wip_spark_mount "$host")"
      incoming="$root/incoming/$slot.spark-expert.$wip_generation"
      if ! ssh -o BatchMode=yes "$host" "set -o pipefail; rm -rf '$incoming' && mkdir -p '$incoming' && zstd -d -q <'$archive' | tar -C '$incoming' -xf -"; then
        ssh -o BatchMode=yes "$host" "rm -rf '$incoming'" 2>/dev/null || true
        exit 1
      fi
      wip_publish_expert "$host" "$root" "$incoming"
    ) &
    pids+=("$!")
  done
  local failed=0 pid
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  ((failed == 0)) || release_die "Spark WIP slot extraction from SparkNest failed"
  echo "WIP phase expert nest-extract: $((SECONDS - extract_started))s"
  echo "WIP phase expert distribute: $((SECONDS - started))s (nest-staged, ${#targets[@]} hosts)"
  local actual
  for host in "${all_targets[@]}"; do
    actual="$(ssh -o BatchMode=yes "$host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")"
    [[ "$actual" == "$expected" ]] || release_die "$host received a mismatched WIP slot fingerprint"
  done
}

wip_host_lock_covered() {
  local host="$1" held_csv=",${PEERSWARM_LOCKS_HELD:-},${CUTEAFD_HW_LOCKS_HELD:-}," tok
  # Every concrete Spark lock for distribution or seed reads requires all slots
  # of HOST plus every companion lock (e.g. kakapo + kakapo-gpu), verified
  # all-slot exclusive via release_host_shared_seed_lease -- failing closed on
  # missing/incomplete ticket status, never accepting a 1/3 shared slot.
  if [[ "$held_csv" != *",$host,"* ]]; then
    case "$host" in
      ostrich|dodo|emu|kiwi)
        [[ "$held_csv" == *",sparks,"* ]] || return 1
        ;;
      *) return 1 ;;
    esac
  fi
  while IFS= read -r tok; do
    [[ -n "$tok" && "$tok" != "$host" && "$tok" != sparks ]] || continue
    [[ "$held_csv" == *",$tok,"* ]] || return 1
  done < <(wip_spark_lock_tokens "$host")
  if release_is_lan_seed "$host"; then
    if declare -F release_resolve_managed_lease >/dev/null 2>&1 &&
       declare -F release_host_shared_seed_lease >/dev/null 2>&1; then
      ( release_resolve_managed_lease >/dev/null 2>&1 && ! release_host_shared_seed_lease "$host" ) || return 1
    fi
  fi
  return 0
}

wip_distribute_handle_lease_status() {
  local status="$1" host_locks="$2" wait_seconds="$3" bound="$4" all_locks
  case "$status" in
    0) return 0 ;;
    75) release_die "no fair turn on $host_locks for Spark WIP slot distribution within ${wait_seconds}s" ;;
    77)
      all_locks="$(wip_distribute_locks)"
      release_die "hwlock refused a nested turn on $host_locks for Spark WIP slot distribution; run wip.sh under one hwlock call covering $all_locks"
      ;;
    124) release_die "Spark WIP slot distribution overran its ${bound}s bound on $host_locks and was stopped" ;;
    *) release_die "Spark WIP slot distribution on $host_locks failed (exit $status)" ;;
  esac
}

wip_run_distribute_under_locks() (
  local cmd="$1" bytes="${2:-}" label="${3:-WIP Spark distribution}"
  local -a targets=() uncovered=() busy_targets=()
  mapfile -t targets < <(wip_distribute_target_hosts)
  local need_seed=0
  if (( ${wip_nest_staged:-0} == 0 )) && wip_seed_needs_lease "$seed_host"; then
    need_seed=1
  fi
  if ((${#targets[@]} == 0)); then
    if ((need_seed == 0)) || wip_host_lock_covered "$seed_host"; then
      "$cmd"
      return
    fi
  fi
  # Fast path: when an enclosing outer lease already covers every required
  # host with full member+companion exclusivity, run directly once.
  local all_covered=1 host
  if ((need_seed)) && ! wip_host_lock_covered "$seed_host"; then
    all_covered=0
  fi
  for host in ${targets[@]+"${targets[@]}"}; do
    [[ -n "$host" ]] || continue
    if ! wip_host_lock_covered "$host"; then
      all_covered=0
      break
    fi
  done
  if ((all_covered)); then
    "$cmd"
    return
  fi
  local wait_seconds="${CUTEAFD_WIP_DISTRIBUTE_WAIT_S:-14400}" bound job
  [[ "$wait_seconds" =~ ^[1-9][0-9]*$ ]] || release_die "CUTEAFD_WIP_DISTRIBUTE_WAIT_S must be positive seconds"
  bound="$(wip_distribute_bound "$bytes")"
  job="$(mktemp -t cuteafd-wip-distribute.XXXXXX)"
  trap 'rm -f "$job"' EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  trap 'exit 129' HUP

  # Distribute any already-covered target directly; queue uncovered targets
  # through the two-pass per-host lock loop so a single busy Spark never
  # HOL-blocks free Sparks or serving jobs.
  for host in ${targets[@]+"${targets[@]}"}; do
    [[ -n "$host" ]] || continue
    local -a req_hosts=()
    ((need_seed == 0)) || wip_host_lock_covered "$seed_host" || req_hosts+=("$seed_host")
    wip_host_lock_covered "$host" || req_hosts+=("$host")
    if ((${#req_hosts[@]} == 0)); then
      "$cmd" "$host"
      continue
    fi
    uncovered+=("$host")
  done

  local host_locks status
  if ((${#uncovered[@]} == 0 && need_seed == 1)); then
    host_locks="$(wip_spark_full_lock_csv "$seed_host")"
    wip_write_distribute_job "$job" "$cmd"
    echo "$label: waiting for a fair turn on $seed_host ($host_locks, wait ${wait_seconds}s; hold bounded at ${bound}s for ${bytes:-unknown} bytes)"
    status=0
    wip_lease_exec --locks "$host_locks" --exclusive --wait "$wait_seconds" --max-run "$bound" --owner "wip-distribute" -- \
      "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/build/build-process.py" --grace 60 -- bash "$job" || status=$?
    wip_distribute_handle_lease_status "$status" "$host_locks" "$wait_seconds" "$bound"
    return
  fi

  # Pass 1 (greedy free-first, --wait 0): free targets extract and release
  # immediately without waiting behind any busy Spark.
  if ((${#uncovered[@]} > 1)); then
    for host in "${uncovered[@]}"; do
      local -a req_hosts=()
      ((need_seed == 0)) || wip_host_lock_covered "$seed_host" || req_hosts+=("$seed_host")
      wip_host_lock_covered "$host" || req_hosts+=("$host")
      host_locks="$(wip_spark_full_lock_csv "${req_hosts[@]}")"
      wip_write_distribute_job "$job" "$cmd" "$host"
      echo "$label: greedy free-first probe on $host ($host_locks, wait 0s; hold bounded at ${bound}s)"
      # build-process.py owns the transfer's process group, so the bound's SIGTERM
      # stops every SSH stream before peerswarm releases the locks.
      status=0
      wip_lease_exec --locks "$host_locks" --exclusive --wait 0 --max-run "$bound" --owner "wip-distribute" -- \
        "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/build/build-process.py" --grace 60 -- bash "$job" || status=$?
      case "$status" in
        0) ;;
        75)
          echo "$label: $host ($host_locks) is busy; deferring to single-host wait pass"
          busy_targets+=("$host")
          ;;
        *)
          wip_distribute_handle_lease_status "$status" "$host_locks" 0 "$bound"
          ;;
      esac
    done
  else
    busy_targets=("${uncovered[@]}")
  fi

  # Pass 2 (single-host wait): acquire remaining busy targets one host at a
  # time, holding zero locks on any other target Spark.
  for host in ${busy_targets[@]+"${busy_targets[@]}"}; do
    local -a req_hosts=()
    ((need_seed == 0)) || wip_host_lock_covered "$seed_host" || req_hosts+=("$seed_host")
    wip_host_lock_covered "$host" || req_hosts+=("$host")
    host_locks="$(wip_spark_full_lock_csv "${req_hosts[@]}")"
    wip_write_distribute_job "$job" "$cmd" "$host"
    echo "$label: waiting for a fair turn on $host ($host_locks, wait ${wait_seconds}s; hold bounded at ${bound}s for ${bytes:-unknown} bytes)"
    status=0
    wip_lease_exec --locks "$host_locks" --exclusive --wait "$wait_seconds" --max-run "$bound" --owner "wip-distribute" -- \
      "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/build/build-process.py" --grace 60 -- bash "$job" || status=$?
    wip_distribute_handle_lease_status "$status" "$host_locks" "$wait_seconds" "$bound"
  done
)

wip_distribute_from_nest() {
  local -a all_targets=()
  mapfile -t all_targets < <(wip_distribute_target_hosts)
  ((${#all_targets[@]})) || return 0
  wip_run_distribute_under_locks distribute_expert_slot_from_nest "${wip_nest_archive_bytes:-}" "WIP Spark distribution (from SparkNest)"
}

# The seed container was stopped when its lease ended. Distribution uses only
# tar/file operations; stop the seed again even when transfer fails. Unless the
# caller already holds the targets' serving locks (PEERSWARM_LOCKS_HELD /
# CUTEAFD_HW_LOCKS_HELD), stream fallback runs under peerswarm resource exec
# locking the seed plus ONE target Spark at a time (full exclusive member +
# companion locks, greedy free-first --wait 0 pass then single-host --wait),
# bounded by --max-run (wip_distribute_bound). Start/inspect/read/stop occurs
# only inside resource exec after each per-target grant.
wip_distribute_seed_child() (
  local running
  wip_stop_seed=0
  trap '((wip_stop_seed == 0)) || timeout --kill-after=2 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$seed_host" "docker stop -t 10 \"$spark_container\" >/dev/null"' EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  trap 'exit 129' HUP
  running="$(ssh -o BatchMode=yes "$seed_host" "docker inspect -f '{{.State.Running}}' '$spark_container'")"
  # 3-slot build seeds (kakapo/cassowary) keep CPU-only WIP containers even
  # when also serving Sparks (serving uses separate GPU inference containers).
  if release_is_lan_seed "$seed_host"; then
    [[ "$(ssh -o BatchMode=yes "$seed_host" "docker inspect -f '{{index .Config.Labels \"io.cuteafd.wip-cpu-seed\"}}:{{len .HostConfig.DeviceRequests}}' '$spark_container'")" == 1:0 ]] ||
      release_die "$seed_host: refusing to use a non-CPU seed container"
  fi
  wip_stop_seed=1
  if [[ "$running" != true ]]; then
    ssh -o BatchMode=yes "$seed_host" "docker start '$spark_container' >/dev/null"
  fi
  wip_check_expert_readiness
  if [[ -n "${wip_counted_seed:-}" ]]; then
    [[ "$(ssh -o BatchMode=yes "$seed_host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")" == "$wip_seed_fingerprint" ]] ||
      release_die "$seed_host: sealed Spark slot changed before distribution"
  fi
  distribute_expert_slot "$@"
)

wip_distribute_leased_seed() (
  local -a targets=() uncovered=() busy_targets=()
  mapfile -t targets < <(wip_distribute_target_hosts)
  ((${#targets[@]})) || return 0
  local all_covered=1 host
  wip_host_lock_covered "$seed_host" || all_covered=0
  for host in "${targets[@]}"; do
    [[ -n "$host" ]] || continue
    if ! wip_host_lock_covered "$host"; then
      all_covered=0
      break
    fi
  done
  if ((all_covered)); then
    wip_distribute_seed_child
    return
  fi
  local wait_seconds="${CUTEAFD_WIP_DISTRIBUTE_WAIT_S:-14400}" bound job
  [[ "$wait_seconds" =~ ^[1-9][0-9]*$ ]] || release_die "CUTEAFD_WIP_DISTRIBUTE_WAIT_S must be positive seconds"
  bound="$(wip_distribute_bound "${wip_seed_slot_bytes:-}")"
  job="$(mktemp -t cuteafd-wip-distribute.XXXXXX)"
  trap 'rm -f "$job"' EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  trap 'exit 129' HUP

  for host in "${targets[@]}"; do
    [[ -n "$host" ]] || continue
    local -a req_hosts=()
    wip_host_lock_covered "$seed_host" || req_hosts+=("$seed_host")
    wip_host_lock_covered "$host" || req_hosts+=("$host")
    if ((${#req_hosts[@]} == 0)); then
      wip_distribute_seed_child "$host"
      continue
    fi
    uncovered+=("$host")
  done
  ((${#uncovered[@]})) || return 0

  local pair_locks status
  # Pass 1 (greedy free-first, --wait 0): stream from $seed_host to one free
  # target Spark at a time without waiting behind busy targets.
  if ((${#uncovered[@]} > 1)); then
    for host in "${uncovered[@]}"; do
      local -a req_hosts=()
      wip_host_lock_covered "$seed_host" || req_hosts+=("$seed_host")
      wip_host_lock_covered "$host" || req_hosts+=("$host")
      pair_locks="$(wip_spark_full_lock_csv "${req_hosts[@]}")"
      wip_write_distribute_job "$job" wip_distribute_seed_child "$host"
      # No size probe or seed startup before this grant. Do not hold the
      # expert lease while requesting target serving locks, and never request
      # all target Sparks in one ticket.
      status=0
      wip_lease_exec --locks "$pair_locks" --exclusive --wait 0 --max-run "$bound" --owner wip-distribute -- \
        "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/build/build-process.py" --grace 60 -- bash "$job" || status=$?
      case "$status" in
        0) ;;
        75)
          echo "WIP Spark distribution (stream): $host ($pair_locks) is busy; deferring to single-host wait pass"
          busy_targets+=("$host")
          ;;
        *)
          wip_distribute_handle_lease_status "$status" "$pair_locks" 0 "$bound"
          ;;
      esac
    done
  else
    busy_targets=("${uncovered[@]}")
  fi

  # Pass 2 (single-host wait): acquire $seed_host + one remaining target at a time.
  for host in ${busy_targets[@]+"${busy_targets[@]}"}; do
    local -a req_hosts=()
    wip_host_lock_covered "$seed_host" || req_hosts+=("$seed_host")
    wip_host_lock_covered "$host" || req_hosts+=("$host")
    pair_locks="$(wip_spark_full_lock_csv "${req_hosts[@]}")"
    wip_write_distribute_job "$job" wip_distribute_seed_child "$host"
    status=0
    wip_lease_exec --locks "$pair_locks" --exclusive --wait "$wait_seconds" --max-run "$bound" --owner wip-distribute -- \
      "$repo_root/scripts/build/clock-resume" python3 "$repo_root/scripts/build/build-process.py" --grace 60 -- bash "$job" || status=$?
    wip_distribute_handle_lease_status "$status" "$pair_locks" "$wait_seconds" "$bound"
  done
)

wip_distribute_sealed_expert() (
  ((wip_spark_leg)) || return 0
  if (( ${wip_nest_staged:-0} == 1 )); then
    wip_distribute_from_nest
    return
  fi
  if wip_seed_needs_lease "$seed_host"; then
    wip_distribute_leased_seed
    return
  fi
  wip_distribute_restarted=0
  trap '((wip_distribute_restarted == 0)) || ssh -o BatchMode=yes "$seed_host" "docker stop -t 10 \"$spark_container\" >/dev/null"' EXIT
  local running bytes=""
  running="$(ssh -o BatchMode=yes "$seed_host" "docker inspect -f '{{.State.Running}}' '$spark_container'")"
  if [[ "$running" != true ]]; then
    ssh -o BatchMode=yes "$seed_host" "docker start '$spark_container' >/dev/null"
    wip_distribute_restarted=1
  fi
  wip_check_expert_readiness
  bytes="$(ssh -o BatchMode=yes "$seed_host" \
    "docker exec '$spark_container' du -sb '/wip/slots/$slot/spark-expert'" 2>/dev/null | cut -f1)" || bytes=""
  wip_run_distribute_under_locks distribute_expert_slot "$bytes" "WIP Spark distribution"
)

# Require the worker receipt only for opt-in builds with configured Spark hosts.
# The seed probe also covers coordinator-only retries and --from-slot clones.
wip_prepare_spark_exl3() {
  local coord="$state_dir/slots/$slot/coordinator"
  ((SPARK_COUNT > 0)) || return 0
  ((wip_spark_leg)) || release_die "V4.1 MUL1 INT8 requires a sealed Spark counterpart for $slot; rebuild --role both"
  # A fresh expert-only slot has no coordinator to update.
  if [[ "$role" == expert && -z "$from_slot" && ! -e "$coord" ]]; then
    return 0
  fi
  mkdir -p "$state_dir/incoming"
  wip_spark_exl3_tmp="$state_dir/incoming/spark-exl3.$slot.$wip_generation.json"
  wip_read_seed_artifact "slots/$slot/spark-expert/workspace/.cuteafd-wip/spark-exl3.json" "$wip_spark_exl3_tmp" ||
    release_die "missing Spark EXL3 planning receipt for $slot; rebuild --role both"
  if ((!wip_build_coordinator)); then
    wip_slot_writer '' attach-spark-exl3 --root "$state_dir" --slot "$slot" --generation "$wip_generation" \
      --spark-receipt "$wip_spark_exl3_tmp" --kit-helper "$staging_dir/scripts/build/spark-exl3-metadata.py" \
      --expected-build-key "${wip_coordinator_key:-}" || release_die "cannot refresh Spark EXL3 receipt for $slot"
  fi
}

wip_build_selected_roles() {
  wip_build_coordinator=0
  wip_build_expert=0
  [[ "$role" == expert || "$wip_reused_coordinator" == 1 ]] || wip_build_coordinator=1
  [[ "$role" == coordinator || "$wip_reused_expert" == 1 ]] || wip_build_expert=1
  # Explicit serving seed keeps its historical coordinator Rust-first path.
  # LAN setup/reuse already owns the winning seed, so seal expert first and
  # release before any coordinator build-slot or target distribution request.
  local early_seed=0
  [[ -z "${wip_build_resource_pid:-}" ]] || early_seed=1
  if ((early_seed == 0)); then
    ((wip_build_coordinator == 0)) || build_coordinator rust "$staging_dir"
  fi
  [[ "$role" == coordinator ]] || rm -f "$state_dir/slots/$slot/spark-nest.json"
  if ((wip_build_expert)); then
    if ((early_seed == 0)); then
      wip_build_resource_acquire || release_die "no Spark build resource available"
    fi
    build_expert
  fi
  wip_retain_counterpart
  wip_stage_expert_to_nest
  if [[ "$role" != coordinator ]] && ((!wip_nest_staged)); then
    wip_nest_rm_path "$(wip_nest_slot_dir "$slot")"
  fi
  if [[ -n "${wip_counted_seed:-}" ]]; then
    wip_require_lan_seed_lease "$seed_host"
    wip_seed_fingerprint="$(ssh -o BatchMode=yes "$seed_host" "docker exec '$spark_container' cat '/wip/slots/$slot/spark-expert/FINGERPRINT'")" ||
      release_die "$seed_host: cannot read sealed Spark slot fingerprint"
    [[ "$wip_seed_fingerprint" =~ ^[0-9a-f]{64}$ ]] || release_die "$seed_host: invalid Spark slot fingerprint"
  fi
  wip_write_slot_records
  wip_seed_slot_bytes=""
  if ((wip_spark_leg && !wip_nest_staged)) && wip_seed_needs_lease "$seed_host"; then
    wip_require_lan_seed_lease "$seed_host"
    wip_seed_slot_bytes="$(ssh -o BatchMode=yes "$seed_host" \
      "docker exec '$spark_container' du -sb '/wip/slots/$slot/spark-expert'" 2>/dev/null | cut -f1)" || wip_seed_slot_bytes=""
  fi
  wip_resource_complete=1
  wip_build_resource_release explicit
  if ((early_seed)); then
    ((wip_build_coordinator == 0)) || build_coordinator rust "$staging_dir"
  fi
  echo "WIP build resources released before Spark distribution and coordinator export"
  if [[ "${CUTEAFD_WIP_V41_MUL1_A8_DECODE:-OFF}" == ON ]]; then
    wip_prepare_spark_exl3
  fi
  wip_distribute_sealed_expert
  if ((wip_build_coordinator)); then
    build_coordinator native "$staging_dir"
  elif [[ "${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}" == ON && "${wip_spark_leg:-0}" == 1 ]]; then
    wip_sync_qwen4_moe_spark_receipt
  fi
}

wip_build_selected_roles

# wip-slot-readiness:start
# A fresh role-only build succeeds with its own artifacts. Clones still require
# the retained counterpart, and a both-role build must prove the complete pair.
if [[ "$role" != expert || -n "$from_slot" ]]; then
docker exec -i "$coordinator_container" bash -s -- "$slot" "$(hostname -s)" <<'CONTAINER'
set -euo pipefail
slot="$1"
test -s "/wip/slots/$slot/coordinator/FINGERPRINT" || { echo "$2: missing or empty /wip/slots/$slot/coordinator/FINGERPRINT" >&2; exit 1; }
test -s "/wip/slots/$slot/coordinator/workspace/cuteafd.config" || { echo "$2: missing or empty /wip/slots/$slot/coordinator/workspace/cuteafd.config" >&2; exit 1; }
CONTAINER
fi
# wip-slot-readiness:end

CUTEAFD_WIP_REQUESTED_SLOT="${CUTEAFD_WIP_REQUESTED_SLOT:-$wip_requested_slot}" release_record_wip_slot "$slot"
wip_build_sealed=1
if ((wip_slot_redirected)) || [[ "$slot" != "${CUTEAFD_WIP_REQUESTED_SLOT:-$wip_requested_slot}" ]]; then
  python3 "$repo_root/scripts/lib/wip_slot_lifecycle.py" mark-superseded-slots \
    --state-dir "$state_dir" --cache-root "$(cuteafd_cache_root)" \
    --instance "${WIP_INSTANCE:-}" --slot "$slot" \
    --requested-slot "${CUTEAFD_WIP_REQUESTED_SLOT:-$wip_requested_slot}" \
    --revision "${source_revision:-$wip_target_revision}" \
    --owner "${PEERSWARM_PEER:-}" --item-id "${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}" >/dev/null || true
fi
wip_write_slot_result_file "$state_dir/slot-resolve-${wip_requested_slot}.json" "$state_dir" 0 1
if [[ -n "$result_json" ]]; then
  wip_write_slot_result_file "$result_json" "$state_dir" 0 1
fi
echo "WIP_RESOLVED_SLOT=$slot requested=$wip_requested_slot instance=${WIP_INSTANCE:-} action=$wip_slot_action auto_named=$wip_slot_auto_named revision=${source_revision:-$wip_target_revision}"
if [[ "$role" == both || -n "$from_slot" ]]; then
  echo "WIP slot '$slot' is ready. Launch it with: ./run.sh --wip '$slot' --restart"
else
  echo "WIP slot '$slot': $role artifacts built. Build the other role before launching a new slot."
fi
