#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$repo_root/scripts/lib/release-common.sh"

usage() {
  cat <<'EOF'
Usage: ./run.sh [OPTIONS]

Starts the checkpoint named by MODEL_ID on the RTX coordinator and configured
Spark ranks. Every family (DeepSeek V4.1, the default, and DeepSeek V4, GLM
5.x, GLM 5.3 Flash, MiMo V2 and Qwen 3.8) is recognized from its config.json
and started by scripts/launch/run-family.sh, which reads the configuration
keys (see cuteafd.config, examples/configs/ and the family docs).
FULL_PREFILL_LOGITS=on (off by default) admits probe-only all-row prefill logits
at launch for these five families (--full-prefill-logits in the daemon). Fidelity
score_path=prefill requires this option; ordinary serving still uses last-row logits.
The CPU planner counts this workspace with plan --layout --full-prefill-logits.
Unspecified Spark count makes all configured hosts available to the planner.
SPARK_COUNT or SPARK_HOSTS bounds the available Sparks; the plan may use fewer,
including 0, and refuses only when the requested deployment cannot fit.
INSTANCE (configuration key, empty by default) names a launch that runs beside
others on disjoint hardware: its coordinator container is
cuteafd-coordinator-INSTANCE instead of the one shared cuteafd-coordinator, and
./stop.sh with the same configuration stops only that one. Accepts Docker's
container-name characters, [A-Za-z0-9_.-].

  --config FILE                 alternate complete configuration
  --set KEY=VALUE               override one configuration key for this launch
                                (repeatable; e.g. --set RTX_GPUS=2,
                                --set CONCURRENCY=8, --set DRAFT_LENGTH=7,
                                --set TP2_ATTENTION=on, --set ADDR=0.0.0.0:8001)
  --embedding-placement host|gpu  token embedding residency (EMBEDDING)
  --wip SLOT                     serve a ./wip.sh slot's artifacts in the dev images
  --restart                     replace this instance's deployment
  --all                         with --restart, sweep worker ports on selected hosts
  --dry-run                     validate a launch without changing services
  --total-capacity              with --dry-run, plan against total GPU capacity (or GPU_MEMORY_CAP) without reading live free memory
  --card-memory-sample FILE     with --dry-run, plan with the pre-weight card memory and pending code sampled by an earlier start's log or JSON memory record

DeepSeek V4.1 keys (cuteafd.config documents each): RTX_GPUS, RTX_EXPERT_LAYERS,
CONCURRENCY, HTTP_QUEUE_DEPTH, HTTP_QUEUE_WAIT_MS, POOL_TOKENS, EMBEDDING,
KV_POOL_SIZE, HOST_CACHE_BYTES, GPU_MEMORY_CAP, PREFIX_CACHE_ENTRIES,
MAX_CONTEXT_TOKENS, MAX_OUTPUT_TOKENS, PREFILL_BATCH_TOKENS, SPECULATOR (dspark|off),
DRAFT_LENGTH (positive integer), TP2_ATTENTION, TP2_QUERY_PROJECTION,
TP2_OUTPUT_PROJECTION, TP2_DSPARK_EXPERTS. The former command-line spellings
(--listen, --rtx-gpus, --concurrency, --kv-pool-size,
--prefix-cache-entries, --draft-length, --tp2-*, ...) are these keys.

Optional RDMA tuning env values are forwarded to both roles only when set:
  CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP (local-ip=device,...),
  CUTEAFD_PROTOCOL_V2_VERBS_HOST_EXECUTION_LANES. The RDMA port and source GID
  always follow the address that reaches each peer.
This is how a multi-homed six-rank launch pins the rail per host.

Every remote step shares one SSH option set with the release build scripts:
  CUTEAFD_RELEASE_SSH_CONFIG       ssh config file to use (default empty: stock
                                  OpenSSH resolution; BatchMode is always forced so
                                  a poll or cleanup can never wait on a prompt).
                                  /dev/null discards a broken system include but
                                  also drops your ~/.ssh/config host aliases, so
                                  prefer a file containing 'Include ~/.ssh/config'.
EOF
}

config="$repo_root/cuteafd.config"
family_args=()
# The --set values, so family detection sees the MODEL_ID, MODEL_REVISION and
# CORE_VIEW this launch uses.
family_sets=()
# The former DeepSeek V4.1 options, as the configuration keys they set.
legacy_key() {
  case "$1" in
    --listen) printf ADDR ;; --rtx-gpus) printf RTX_GPUS ;; --http-queue-depth) printf HTTP_QUEUE_DEPTH ;;
    --http-queue-wait-ms) printf HTTP_QUEUE_WAIT_MS ;; --rtx-expert-layers) printf RTX_EXPERT_LAYERS ;;
    --concurrency) printf CONCURRENCY ;; --host-cache-bytes) printf HOST_CACHE_BYTES ;;
    --pool-tokens) printf POOL_TOKENS ;; --kv-pool-size) printf KV_POOL_SIZE ;;
    --prefix-cache-entries) printf PREFIX_CACHE_ENTRIES ;;
    --max-context-tokens) printf MAX_CONTEXT_TOKENS ;; --max-output-tokens) printf MAX_OUTPUT_TOKENS ;;
    --prefill-batch-tokens) printf PREFILL_BATCH_TOKENS ;; --draft-length) printf DRAFT_LENGTH ;;
    *) return 1 ;;
  esac
}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) config="${2:?$1 requires FILE}"; shift 2 ;;
    --set)
      family_args+=(--set "${2:?$1 requires KEY=VALUE}")
      family_sets+=("$2")
      shift 2 ;;
    --embedding-placement) family_args+=(--embedding-placement "${2:?$1 requires host or gpu}"); shift 2 ;;
    --wip) family_args+=(--wip "${2:?$1 requires SLOT}"); shift 2 ;;
    --card-memory-sample) family_args+=(--card-memory-sample "${2:?$1 requires FILE}"); shift 2 ;;
    --rotate-console-secret) exec "$repo_root/scripts/launch/console-secret.sh" rotate ;;
    --restart|--all|--dry-run|--total-capacity) family_args+=("$1"); shift ;;
    -h|--help) usage; exit 0 ;;
    --dspark|--no-dspark|--tp2-*|--no-tp2-*)
      release_die "$1 was removed: set the configuration key instead (--set SPECULATOR=dspark|off, --set TP2_<OPTION>=on|off)" ;;
    *)
      legacy="$(legacy_key "$1")" || release_die "unknown run argument: $1"
      release_die "$1 was removed: use --set $legacy=VALUE (or $legacy in the configuration)" ;;
  esac
done

# Every family launches through scripts/launch/run-family.sh (same config file,
# same container names, so ./stop.sh stops it); the family comes from the
# checkpoint's config.json.
if [[ -n "${CUTEAFD_NAMESPACE_ROOT:-}" && -d "$CUTEAFD_NAMESPACE_ROOT/hf-home" ]]; then
  export HF_HOME="$(readlink -f "$CUTEAFD_NAMESPACE_ROOT")/hf-home"
fi
family="$(release_config_family "$config" ${family_sets[@]+"${family_sets[@]}"})"
exec "$repo_root/scripts/launch/run-family.sh" --config "$config" --family "$family" ${family_args[@]+"${family_args[@]}"}
