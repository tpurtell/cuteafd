#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$repo_root/scripts/lib/release-common.sh"
source "$repo_root/scripts/build/compiler-cache.sh"
source "$repo_root/scripts/build/build-caches.sh"
source "$repo_root/scripts/build/release-export-memory.sh"
source "$repo_root/scripts/lib/peerswarm-ephemeral.sh"
peerswarm_ephemeral_prepare v2 || exit 2
cuteafd_build_cache_defaults
native_build_jobs="${CUTEAFD_RELEASE_NATIVE_BUILD_JOBS:-}"
[[ -z "$native_build_jobs" || "$native_build_jobs" =~ ^[1-9][0-9]*$ ]] ||
  release_die "CUTEAFD_RELEASE_NATIVE_BUILD_JOBS must be a positive integer"
remote_min_free_gib="${CUTEAFD_RELEASE_REMOTE_MIN_FREE_GIB-60}"
[[ "$remote_min_free_gib" =~ ^[1-9][0-9]*$ ]] ||
  release_die "CUTEAFD_RELEASE_REMOTE_MIN_FREE_GIB must be a positive integer"
# Keep the GiB-to-KiB comparison inside Bash's signed integer range.
((${#remote_min_free_gib} <= 9)) ||
  release_die "CUTEAFD_RELEASE_REMOTE_MIN_FREE_GIB is too large"

usage() {
  cat <<'EOF'
Usage: ./build.sh [--config FILE] [--spark-hosts HOST,...] [--seed HOST] [--scope SCOPE] [--dry-run]

The coordinator and Spark legs build concurrently: the coordinator image locally
and the Spark image natively over SSH on a dynamically granted ARM64 Spark seed
host (selected from the peerswarm sparks:1 pool with --prefer kakapo,cassowary
by default). Set CUTEAFD_RELEASE_SEQUENTIAL=1 to build coordinator then Spark
for debugging. Each leg has its own log file; both must finish before artifacts
are exported. It exports both release artifact sets to dist/ and distributes
the Spark inference image to all other configured Spark hosts.
Use --spark-hosts ostrich,dodo to restrict both the sparks:1 seed allowlist
(--pool-allow sparks=ostrich,dodo) and distribution/promotion targets to
available hosts; this does not change the serving topology.
Use --seed HOST (or CUTEAFD_RELEASE_SEED_HOST) to pin the sparks:1 seed host
via --pool-allow sparks=HOST (intersected fail-closed with --spark-hosts when
combined). The default --prefer kakapo,cassowary ordering is filtered to the
active allowlist (and omitted when pinned to a single seed host).
Release images derive the Spark TP roles required by the shipping matrix.
CUTEAFD_RELEASE_SPARK_TP_ROLES adds extra roles; --scope selects a smaller
family/card set or explicit for a raw-knob experimental build.
--dry-run validates the configuration, host set and role plan without touching
Docker, SSH, submodules, hardware locks or any image.
The build acquires the canonical peerswarm lease
(release-build,export-mem,build,sparks:1 with --prefer and optional
--pool-allow; no --exclusive and no legacy fallback)
and drops export-mem, the granted seed Spark, and build as each phase completes,
retaining only release-build across per-host Spark distribution and tag
promotion. CUTEAFD_RELEASE_LOCK_TIMEOUT_SECONDS bounds the outer lease wait
(default 1200); CUTEAFD_RELEASE_DROP_RETRY_SECONDS bounds pre-Phase-5 Option Z
retries (default 120, 0 disables retry);
CUTEAFD_RELEASE_DIST_LOCK_TIMEOUT_SECONDS bounds each Phase 5 busy-Spark lock
wait (default 14400; exit-75 timeouts preserve pending artifacts and print
continuation instructions). Start ./build.sh without --locks. Promotion updates
all Spark hosts first and moves the coordinator tag last. Neither leg touches a
GPU: both coordinator (SM120) and Spark (SM121)
AOT exports run CPU-only (CUDA_VISIBLE_DEVICES empty). Set
CUTEAFD_RELEASE_EXPORT_TIMEOUT_SECONDS (default 7200) to bound each export.
Set CUTEAFD_RELEASE_NATIVE_BUILD_JOBS to a positive integer to bound concurrent
native compile/export jobs on both hosts (e.g. 1 for the full family matrix on
unified-memory Sparks). Unset keeps the build tool's existing concurrency.
Set CUTEAFD_EXPORT_MEMORY to a docker size (e.g. 16g, 16G, 16384m or 10.5g;
minimum 10.5g) to cap the coordinator AOT export container with --memory and
--memory-swap in canonical integer bytes (no additional swap) and apply a
conservative heuristic per-phase job throttle: serialized x86 host-ISA Cargo
builds with CARGO_BUILD_JOBS, a single CMAKE_BUILD_PARALLEL_LEVEL honoring any
tighter CUTEAFD_RELEASE_NATIVE_BUILD_JOBS, and CUTEAFD_EXPORT_JOBS honoring any
tighter explicit CUTEAFD_EXPORT_JOBS with a per-build export slot directory
(retaining host-wide /export-slots admission). This is a hard container ceiling
and heuristic throttle, not a host RAM reservation or OOM guarantee for
unrelated host workloads; two cooperating release builds already serialize on
the peerswarm release-build lock. Unset changes nothing; the Spark leg is
controlled separately by CUTEAFD_SPARK_EXPORT_MEMORY.
Set CUTEAFD_SPARK_EXPORT_MEMORY to auto (default: MemAvailable - 8 GiB at
launch on the granted exclusive Spark, no extra swap), an explicit docker size
(clamped to MemAvailable, minimum 6m), or off. Regardless of setting, the build
fails closed if MemAvailable < 32 GiB on the granted exclusive Spark.
Set CUTEAFD_RELEASE_SSH_CONFIG to an ssh config file that every remote step should
use (default empty: stock OpenSSH resolution, so a build host's ~/.ssh/config keeps
working, with BatchMode forced either way). Pass /dev/null to discard a system
ssh_config that OpenSSH refuses to read - but -F replaces the whole config chain, so
that also drops your own host aliases; prefer a file containing just
    Include ~/.ssh/config
and pass that instead. The setting reaches ssh, rsync and rdmasync alike, and is
exported to child build scripts.
Set CUTEAFD_RELEASE_BUILD_ROOT to one unique absolute path, on a real writable
filesystem with room for a source copy plus objects, to hold the container build
roots of both roles instead of their default /tmp scratch. The same path is bound
into each container, created and filesystem-guarded on the coordinator host and the
seed Spark before any compile, and it is per-task: never share one between builds.
CUTEAFD_RELEASE_REMOTE_BUILD_DIR selects where the Spark seed host stages the source
tree and builds the expert images (default: builds/release-source-<tag> under the
seed host's own ~/Developer/cuteafd/peerswarm.state/caches, one per release tag, so
a previous release's staging tree is never reused).
CUTEAFD_RELEASE_SSH_CONFIG, CUTEAFD_RELEASE_BUILD_ROOT and
CUTEAFD_RELEASE_REMOTE_BUILD_DIR must each be a canonical absolute path built from
letters, digits, dot, underscore, plus and minus - no spaces, dot segments, trailing
slashes or shell metacharacters - because they reach remote shells and bind mounts.
Both artifact containers run as the invoking user (--user UID:GID) with USER,
LOGNAME, HOME and the Cargo/TorchInductor caches supplied explicitly, so their
Cargo target dirs and staging stay deletable without sudo. The home is
BUILD_ROOT/container-home when a build root is set and /tmp/cuteafd-home inside
the container otherwise.

Release exports derive from CUTEAFD_RELEASE_MATRIX (default: the shipping matrix
reported by scripts/build/release-scope.py default-matrix). --scope / CUTEAFD_RELEASE_SCOPE selects all
(default), comma-separated family or entry names, or explicit (raw knobs only).
Raw CUTEAFD_RELEASE_* export knobs add to selected cards; OFF/empty cannot remove
required exports. Narrow or explicit builds are for development, not release tags.
Both image inventories must cover the selected cards before complete tags update.


Images are labelled with the checkout's Git revision (HEAD), even when the
tree has local changes. Dirty checkouts still get an automatic source manifest
under .cuteafd-release/ so local and remote inventories can be verified; keep
source files unchanged during the build, including when building from a Git
worktree. The compiler receives a copy without Git metadata after host-side
submodule verification; Docker image assembly still reads the live checkout. CUTEAFD_RELEASE_SOURCE_MANIFEST can
supply an existing manifest. Source archives without .git must provide
CUTEAFD_RELEASE_ENGINE_REVISION (a 40-hex Git revision).

Development images default to ghcr.io/tpurtell/cuteafd-dev:tc-<hash>-<arch>,
where dev-toolchain.py hashes the checkout's exact toolchain inputs. Both hosts
use a cached matching image or pull it, verifying its hash, architecture and
pinned base-digest label. Missing images, pull failures and mismatches fall back
to Dockerfile.dev locally, with the reason logged. Set
CUTEAFD_RELEASE_DEV_IMAGE_SOURCE=build to force local dev builds on both hosts
(default registry). Compilation uses the admitted immutable image ID.
CUTEAFD_RELEASE_DEV_IMAGE=sha256:ID overrides only the coordinator, keeping its
existing live toolchain/source checks and image-ID-bound provenance proof.
Missing proof or mismatches refuse this explicit override rather than falling back.
Both legs' exact image IDs, registry references/digests and toolchain hashes ship
in dist/DEV_IMAGE_REUSE.json (checksummed by dist/SHA256SUMS) and image labels.
EOF
}

config="$repo_root/cuteafd.config"
build_hosts_csv=""
seed_host_override="${CUTEAFD_RELEASE_SEED_HOST:-}"
dry_run=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      config="${2:?$1 requires a configuration file}"
      shift 2
      ;;
    --spark-hosts)
      build_hosts_csv="${2:?--spark-hosts requires a comma-separated host list}"
      shift 2
      ;;
    --seed)
      seed_host_override="${2:?--seed requires a Spark host name}"
      shift 2
      ;;
    --scope)
      export CUTEAFD_RELEASE_SCOPE="${2:?--scope requires all, explicit, families or entry names}"
      shift 2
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
      release_die "unknown build argument: $1"
      ;;
  esac
done

release_scope="${CUTEAFD_RELEASE_SCOPE:-all}"
release_matrix="${CUTEAFD_RELEASE_MATRIX:-$repo_root/$(python3 "$repo_root/scripts/build/release-scope.py" default-matrix)}"
release_matrix_sha256="$(sha256sum "$release_matrix" | awk '{print $1}')"
release_scope_exports="$(python3 "$repo_root/scripts/build/release-scope.py" derive \
  --matrix "$release_matrix" --scope "$release_scope" --shell)"
eval "$release_scope_exports"
printf -v release_scope_assignment 'export CUTEAFD_RELEASE_SCOPE=%q' "$release_scope"
release_scope_exports+=$'\n'"$release_scope_assignment"
printf -v release_matrix_assignment 'export CUTEAFD_RELEASE_MATRIX_SHA256=%q' "$release_matrix_sha256"
release_scope_exports+=$'\n'"$release_matrix_assignment"
release_scope_requirements="$(python3 "$repo_root/scripts/build/release-scope.py" requirements \
  --matrix "$release_matrix" --scope "$release_scope")"
bf16_families="${CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES:-}"
audio_aot="${CUTEAFD_RELEASE_AUDIO_AOT:-ON}"
case "$audio_aot" in ON|OFF) ;; *) release_die "CUTEAFD_RELEASE_AUDIO_AOT must be ON or OFF, got: $audio_aot" ;; esac
bf16_family_pattern='^(mimo|mimop|mimof|glm|glmf|qwen4)(;(mimo|mimop|mimof|glm|glmf|qwen4))*$'
[[ -z "$bf16_families" || "$bf16_families" =~ $bf16_family_pattern ]] ||
  release_die "CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES must be a semicolon list of mimo, mimop, mimof, glm, glmf or qwen4"
# Default FITQ ragged routed-expert packages when NemoChonk-Flash FITQ experts
# are in scope (both coordinator and Spark). `${VAR-default}` preserves an
# explicitly empty override (`CUTEAFD_RELEASE_FITQ_RAGGED=""`) and leaves
# scopes without NemoChonk-Flash FITQ experts empty.
default_fitq_ragged=""
all_release_experts="${CUTEAFD_RELEASE_EXPERT_FAMILIES:-}"
if [[ -n "${CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES:-}" ]]; then
  all_release_experts+="${all_release_experts:+;}$CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"
fi
nemochonk_fitq_pattern=';nemochonk_flash:exl3-k[^;]*-fitq;'
if [[ ";$all_release_experts;" =~ $nemochonk_fitq_pattern ]]; then
  default_fitq_ragged="nemochonk_flash"
fi
fitq_ragged="${CUTEAFD_RELEASE_FITQ_RAGGED-$default_fitq_ragged}"
fitq_ragged="${fitq_ragged//,/;}"
fitq_ragged_pattern='^(glm|glmf|qwen4moe|hy4f|v41|nemochonk_nano|nemochonk_flash|ling33_unclamped|ling33_clamp10)(;(glm|glmf|qwen4moe|hy4f|v41|nemochonk_nano|nemochonk_flash|ling33_unclamped|ling33_clamp10))*$'
[[ -z "$fitq_ragged" || "$fitq_ragged" =~ $fitq_ragged_pattern ]] ||
  release_die "CUTEAFD_RELEASE_FITQ_RAGGED must be a semicolon or comma list of FITQ 2.0 routed geometries (glm, glmf, qwen4moe, hy4f, v41, nemochonk_nano, nemochonk_flash, ling33_unclamped, ling33_clamp10), got: $fitq_ragged"
export CUTEAFD_RELEASE_FITQ_RAGGED="$fitq_ragged"
printf -v release_fitq_ragged_assignment 'export CUTEAFD_RELEASE_FITQ_RAGGED=%q' "$fitq_ragged"
release_scope_exports+=$'\n'"$release_fitq_ragged_assignment"
# Default native FITQ 2.0 fq6 vision AOT (fitq2_{hy4f,glm54,ling33,nemochonk} in
# libcuteafd_native.so) when Hy4-flash, GLM-5.4, Ling-3.3 or NemoChonk FITQ 2.0 experts
# are in scope and vision attention AOT is enabled (both coordinator and Spark,
# since 1 RTX + 1 Spark can place the vision tower on a Spark). `${VAR-default}`
# preserves explicit caller overrides (`ON`, `OFF`, or empty `""` normalized to
# `OFF`).
vision_attention_aot="${CUTEAFD_RELEASE_VISION_ATTENTION_AOT:-ON}"
case "$vision_attention_aot" in
  ON|OFF) ;;
  *) release_die "CUTEAFD_RELEASE_VISION_ATTENTION_AOT must be ON or OFF, got: $vision_attention_aot" ;;
esac
default_fitq2_vision_aot="OFF"
fitq2_vision_pattern=';(hy4f|glm|ling33_unclamped|ling33_clamp10|nemochonk_nano|nemochonk_flash):exl3-k[^;]*-fitq;'
if [[ "$vision_attention_aot" == ON && ";$all_release_experts;" =~ $fitq2_vision_pattern ]]; then
  default_fitq2_vision_aot="ON"
fi
fitq2_vision_aot="${CUTEAFD_RELEASE_FITQ2_VISION_AOT-$default_fitq2_vision_aot}"
[[ -n "$fitq2_vision_aot" ]] || fitq2_vision_aot="OFF"
case "$fitq2_vision_aot" in
  ON|OFF) ;;
  *) release_die "CUTEAFD_RELEASE_FITQ2_VISION_AOT must be ON, OFF or empty, got: $fitq2_vision_aot" ;;
esac
if [[ "$fitq2_vision_aot" == ON && "$vision_attention_aot" != ON ]]; then
  release_die "CUTEAFD_RELEASE_FITQ2_VISION_AOT=ON requires CUTEAFD_RELEASE_VISION_ATTENTION_AOT=ON"
fi
export CUTEAFD_RELEASE_VISION_ATTENTION_AOT="$vision_attention_aot"
export CUTEAFD_RELEASE_FITQ2_VISION_AOT="$fitq2_vision_aot"
printf -v release_vision_attention_assignment 'export CUTEAFD_RELEASE_VISION_ATTENTION_AOT=%q' "$vision_attention_aot"
release_scope_exports+=$'\n'"$release_vision_attention_assignment"
printf -v release_fitq2_vision_assignment 'export CUTEAFD_RELEASE_FITQ2_VISION_AOT=%q' "$fitq2_vision_aot"
release_scope_exports+=$'\n'"$release_fitq2_vision_assignment"


release_load_config "$config"
release_select_build_hosts "$build_hosts_csv"
release_need docker
release_need ssh
release_need rsync
release_need sha256sum
release_need python3
release_need install

release_version="${COORDINATOR_DOCKER_INFERENCE##*:}"
spark_release_version="${SPARK_EXPERT_DOCKER_INFERENCE##*:}"
[[ "$release_version" != "$COORDINATOR_DOCKER_INFERENCE" &&
  "$release_version" =~ ^[A-Za-z0-9_][A-Za-z0-9._-]{0,127}$ ]] ||
  release_die "coordinator inference image must use a valid release tag"
[[ "$spark_release_version" == "$release_version" ]] ||
  release_die "coordinator and Spark inference image release tags must match"

# Spark expert roles are universal by default: the ARM64 (SM121) image carries
# every other native Spark TP shard on top of the always-built TP4 shard, so one
# published pair serves every planned Spark count and ./run.sh requires the role
# the plan names. The x86_64 coordinator needs no Spark role: roles are
# expert-only. CUTEAFD_RELEASE_SPARK_TP_ROLES is an explicit SUBSET override for
# a bounded A/B or a legacy TP4-only rebuild (empty).
# release-spark-tp-roles:start
release_universal_spark_tp_roles="$(release_spark_tp_roles_default)"
# `${VAR-default}`, not `:-`, so an explicitly empty override stays the legacy
# TP4-only request rather than falling back to the universal set.
spark_tp_roles="$(release_spark_tp_roles_canonical \
  "${CUTEAFD_RELEASE_SPARK_TP_ROLES-$release_universal_spark_tp_roles}")"
[[ "$spark_tp_roles" == "$release_universal_spark_tp_roles" ]] ||
  echo "== NON-UNIVERSAL expert role subset '${spark_tp_roles:-<none>}'; this pair cannot serve every planned Spark count =="
# Repeated by --dry-run and the build summary so a subset build is never mistaken
# for the universal default.
spark_tp_roles_note='universal, covers every planned Spark count'
[[ "$spark_tp_roles" == "$release_universal_spark_tp_roles" ]] ||
  spark_tp_roles_note='explicit subset, not universal'
# release-spark-tp-roles:end

# release-build-transport:start
# The SSH option set and the canonical-path validator live in
# scripts/lib/release-common.sh, so a release build and the Spark-facing helpers cannot
# drift apart: stock resolution unless CUTEAFD_RELEASE_SSH_CONFIG names a config file,
# BatchMode forced always, and a bad value refused here before any host is reached.
# What stays here is the release-only setting: where a container leg keeps its
# writable build root.
release_configure_ssh_transport

# Optional unique writable build root for the release container legs. Unset keeps
# the historical in-container /tmp scratch; a set value must be the identical path
# inside the container and on the host, because the artifact compiler guards the
# path it writes and that guard resolves the filesystem behind the string it is
# given. It is per-task: two concurrent builds must never share one root.
release_build_root="${CUTEAFD_RELEASE_BUILD_ROOT:-}"
release_validate_path_setting CUTEAFD_RELEASE_BUILD_ROOT "$release_build_root"
if [[ -n "$release_build_root" ]]; then
  # A root inside the source tree would be staged into its own copy and then
  # guarded as if it were the source, so the two must stay disjoint. The remote
  # value is still unknown here; the leg that knows it repeats this check.
  release_path_within "$release_build_root" "$repo_root" &&
    release_die "CUTEAFD_RELEASE_BUILD_ROOT must not be $repo_root or inside it"
  release_build_root_args=(
    -v "$release_build_root:$release_build_root"
    -e "CUTEAFD_RELEASE_BUILD_ROOT=$release_build_root"
  )
else
  release_build_root_args=()
fi

# Create and probe the build root on the machine that will run the container.
# HOST is empty for the local leg; SCRIPT_DIR is the tree holding
# assert-build-filesystem.py there (the local checkout or the staged remote copy).
# Both operands are %q-quoted, so a validated path cannot be reinterpreted by the
# shell that runs the command.
release_prepare_build_root() {
  [[ -n "$release_build_root" ]] || return 0
  local host="$1" script_dir="$2" quoted_root quoted_dir command
  printf -v quoted_root '%q' "$release_build_root"
  printf -v quoted_dir '%q' "$script_dir"
  command="mkdir -p $quoted_root && python3 $quoted_dir/scripts/build/assert-build-filesystem.py $quoted_root"
  if [[ -n "$host" ]]; then
    release_ssh "$host" "$command" ||
      release_die "$host release build root is not a safe writable filesystem: $release_build_root"
  else
    bash -c "$command" ||
      release_die "release build root is not a safe writable filesystem: $release_build_root"
  fi
}
# release-build-transport:end

# release-build-container-user:start
# Every build container that compiles into a bind-mounted host directory runs as
# the invoking user, so its Cargo target dirs and staging stay deletable without
# sudo. UIDs differ per host (raptor 1000, the Sparks 1001), so the identity is
# taken on the machine that runs docker: here for the coordinator leg, and inside
# the remote heredoc for the Spark leg.
#
# `--user` bypasses the image's passwd lookup, so the env a non-passwd UID needs
# is supplied explicitly: USER/LOGNAME for getpass and Torch Dynamo, a writable
# HOME, and the two cache roots. The image's CARGO_HOME (/opt/cargo) is
# root-owned and therefore not writable by that UID, and the dev image ships no
# warm crate registry for the export, so the build's cargo home is relocated
# under the writable home. With a relocated build root the home lives inside it,
# which keeps the caches on the task's fast build filesystem and inside the
# directory the build already owns and cleans up; otherwise it is the
# container's own /tmp.
release_build_container_home() {
  local build_root="${1:-}"
  if [[ -n "$build_root" ]]; then
    printf '%s\n' "$build_root/container-home"
  else
    printf '%s\n' "/tmp/cuteafd-home"
  fi
}

# One argument per line so a call site can mapfile the group into its own array.
release_build_container_user_args_render() {
  local container_home
  container_home="$(release_build_container_home "${1:-}")"
  printf '%s\n' \
    --user "$(id -u):$(id -g)" \
    -e "HOME=$container_home" \
    -e "USER=$(id -un)" \
    -e "LOGNAME=$(id -un)" \
    -e "TORCHINDUCTOR_CACHE_DIR=$container_home/torchinductor" \
    -e "CARGO_HOME=$container_home/cargo"
}
# release-build-container-user:end

# release-build-budget:start
# Settings that only size waits and budgets, resolved before the dry-run so
# --dry-run reports the plan this build would follow. Nothing here takes a lock,
# a device or a container.
release_build_lock_timeout="${CUTEAFD_RELEASE_LOCK_TIMEOUT_SECONDS:-1200}"
[[ "$release_build_lock_timeout" =~ ^[1-9][0-9]*$ ]] ||
  release_die "CUTEAFD_RELEASE_LOCK_TIMEOUT_SECONDS must be positive seconds"
# CUTEAFD_EXPORT_MEMORY is validated and canonicalized before --dry-run or staging.
# Unset leaves release_export_memory_args and release_export_jobs_env_args empty
# and keeps coordinator_native_build_env_args equal to CUTEAFD_RELEASE_NATIVE_BUILD_JOBS.
release_export_memory_resolve "${CUTEAFD_EXPORT_MEMORY:-}" "$native_build_jobs" "${CUTEAFD_EXPORT_JOBS:-}" || exit 2
# release-build-budget:end
spark_export_memory_spec="$(python3 "$repo_root/scripts/build/spark-export-memory.py" validate --spec "${CUTEAFD_SPARK_EXPORT_MEMORY:-auto}")" || exit 2
release_drop_retry_seconds="${CUTEAFD_RELEASE_DROP_RETRY_SECONDS:-120}"
[[ "$release_drop_retry_seconds" =~ ^[0-9]+$ ]] ||
  release_die "CUTEAFD_RELEASE_DROP_RETRY_SECONDS must be non-negative seconds"
release_drop_retry_interval=2
release_dist_lock_timeout="${CUTEAFD_RELEASE_DIST_LOCK_TIMEOUT_SECONDS:-14400}"
[[ "$release_dist_lock_timeout" =~ ^[1-9][0-9]*$ ]] ||
  release_die "CUTEAFD_RELEASE_DIST_LOCK_TIMEOUT_SECONDS must be positive seconds"

release_sequential="${CUTEAFD_RELEASE_SEQUENTIAL:-0}"
[[ "$release_sequential" == 0 || "$release_sequential" == 1 ]] ||
  release_die "CUTEAFD_RELEASE_SEQUENTIAL must be 0 or 1"
release_leg_plan="coordinator and Spark legs build concurrently; shared export/distribution waits for both"
[[ "$release_sequential" == 0 ]] ||
  release_leg_plan="sequential: coordinator then Spark (CUTEAFD_RELEASE_SEQUENTIAL=1)"

release_dev_image_source="${CUTEAFD_RELEASE_DEV_IMAGE_SOURCE:-registry}"
case "$release_dev_image_source" in registry|build) ;; *) release_die "CUTEAFD_RELEASE_DEV_IMAGE_SOURCE must be registry or build" ;; esac

release_resolve_spark_scheduling_options() {
  local ps_root ps_toml default_prefer_csv sched_resolved
  ps_root="$(peerswarm_repo_root 2>/dev/null || true)"
  ps_toml="${ps_root:+$ps_root/peerswarm.toml}"
  default_prefer_csv="$(IFS=,; echo "${release_lan_seed_hosts[*]}")"
  local -a sched_args=(
    "$repo_root/scripts/build/spark-seed-schedule.py"
    resolve-release
    --peerswarm-toml="${ps_toml:-}"
    --release-build-hosts="$(IFS=,; echo "${RELEASE_BUILD_HOSTS[*]}")"
    --seed="$seed_host_override"
    --default-prefer="$default_prefer_csv"
  )
  [[ -z "$build_hosts_csv" ]] || sched_args+=(--spark-hosts-constrained)
  sched_resolved="$(python3 "${sched_args[@]}")" || exit 2
  IFS='|' read -r release_spark_prefer_csv release_spark_pool_allow_csv <<<"$sched_resolved"
  release_hold_pool_args=()
  release_hold_spec_desc="release-build,export-mem,build,sparks:1"
  if [[ -n "$release_spark_prefer_csv" ]]; then
    release_hold_pool_args+=(--prefer "$release_spark_prefer_csv")
    release_hold_spec_desc+=" --prefer $release_spark_prefer_csv"
  fi
  if [[ -n "$release_spark_pool_allow_csv" ]]; then
    release_hold_pool_args+=(--pool-allow "sparks=$release_spark_pool_allow_csv")
    release_hold_spec_desc+=" --pool-allow sparks=$release_spark_pool_allow_csv"
  fi
}

release_spark_prefer_csv=""
release_spark_pool_allow_csv=""
release_hold_pool_args=()
release_hold_spec_desc="release-build,export-mem,build,sparks:1"
release_resolve_spark_scheduling_options

if ((dry_run)); then
  release_toolchain_hash="$(python3 "$repo_root/scripts/build/dev-toolchain.py")"
  echo "  release scope: $release_scope"
  echo "  release matrix: $release_matrix"
  printf '%s\n' "$release_scope_exports"
  echo "Build dry-run passed; no image, container, SSH or submodule was touched."
  echo "  config: $RELEASE_CONFIG"
  echo "  build hosts (${#RELEASE_BUILD_HOSTS[@]}): $(IFS=,; echo "${RELEASE_BUILD_HOSTS[*]}")"
  if [[ -n "$release_spark_pool_allow_csv" && "$release_spark_pool_allow_csv" != *,* ]]; then
    echo "  seed host: sparks:1 (assigned at grant; pinned to $release_spark_pool_allow_csv)"
  else
    echo "  seed host: sparks:1 (assigned at grant)"
  fi
  [[ -z "$release_spark_prefer_csv" ]] || echo "  seed preference: $release_spark_prefer_csv"
  [[ -z "$release_spark_pool_allow_csv" ]] || echo "  seed allowlist: sparks=$release_spark_pool_allow_csv"
  echo "  distribution targets: $(IFS=,; echo "${RELEASE_BUILD_HOSTS[*]}") (excluding granted seed host)"
  if [[ -n "${CUTEAFD_RELEASE_DEV_IMAGE:-}" ]]; then
    echo "  coordinator dev image: verify explicit override $CUTEAFD_RELEASE_DEV_IMAGE"
  elif [[ "$release_dev_image_source" == registry ]]; then
    echo "  coordinator dev image: pull ghcr.io/tpurtell/cuteafd-dev:tc-$release_toolchain_hash-amd64 on $(hostname) if missing; verify or build locally"
  else
    echo "  coordinator dev image: build Dockerfile.dev locally on $(hostname)"
  fi
  if [[ "$release_dev_image_source" == registry ]]; then
    echo "  Spark dev image: pull ghcr.io/tpurtell/cuteafd-dev:tc-$release_toolchain_hash-arm64 on granted sparks:1 seed host if missing; verify or build locally"
  else
    echo "  Spark dev image: build Dockerfile.dev locally on granted sparks:1 seed host"
  fi
  echo "  build legs: $release_leg_plan"
  echo "  coordinator export cache container args (ID resolved at image admission):"
  cuteafd_export_cache_docker_args '${COORDINATOR_DOCKER_DEV}' /output/EXPORT_CACHE_STATS.jsonl
  echo "  Spark export cache container args (ID resolved on seed at image admission):"
  cuteafd_export_cache_docker_args '${dev_image}' /output/EXPORT_CACHE_STATS.jsonl
  echo "  release tag: $release_version"
  echo "  V41 Spark expert roles: ${spark_tp_roles:-<legacy TP4 only>} ($spark_tp_roles_note)"
  echo "  coordinator image: $COORDINATOR_DOCKER_INFERENCE"
  echo "  spark image: $SPARK_EXPERT_DOCKER_INFERENCE"
  echo "  ssh config: ${release_ssh_config:-<stock>}"
  echo "  release build root: ${release_build_root:-<container /tmp>}"
  echo "  build container user: $(id -un) ($(id -u):$(id -g))"
  echo "  build container home: $(release_build_container_home "$release_build_root")"
  echo "  build lock: peerswarm resource $release_hold_spec_desc (waited up to ${release_build_lock_timeout}s; no --exclusive, no legacy fallback; phased resource drop)"
  echo "  pre-Phase-5 Option Z drop retry: up to ${release_drop_retry_seconds}s (CUTEAFD_RELEASE_DROP_RETRY_SECONDS)"
  echo "  Phase 5 Spark lock wait: ${release_dist_lock_timeout}s (CUTEAFD_RELEASE_DIST_LOCK_TIMEOUT_SECONDS)"
  echo "  AOT exports: CPU-only (CUDA_VISIBLE_DEVICES empty; no GPU required)"
  if [[ -n "$release_export_memory_cap_bytes" ]]; then
    echo "  coordinator export memory cap: $release_export_memory_cap_bytes bytes (${release_export_memory_cap_mib} MiB from ${CUTEAFD_EXPORT_MEMORY}; hard --memory/--memory-swap ceiling, heuristic throttle only)"
    echo "  coordinator export job plan: cargo=$release_export_cargo_jobs (host ISAs serialized), cmake=$release_export_cmake_jobs, export_jobs=$release_export_export_jobs (budget=${release_export_memory_budget_mib} MiB, cpus=${release_export_memory_avail_cpus})"
  fi
  echo "  Spark export memory cap: $(python3 "$repo_root/scripts/build/spark-export-memory.py" describe --spec "$spark_export_memory_spec")"
  cuteafd_build_cache_docker_args "${release_build_root:-$(cuteafd_cache_root)/builds/release-cache-fallback}" "$(release_build_container_home "$release_build_root")" "$release_toolchain_hash" dry >/dev/null
  echo "  Spark cache plan (host HOME shown as template; states/admission rechecked on Spark, no SSH):"
  cuteafd_build_cache_docker_args "${release_build_root:-$(cuteafd_cache_root)/builds/release-cache-fallback}" "$(release_build_container_home "$release_build_root")" "$release_toolchain_hash" dry aarch64 --spark-wip >/dev/null
  exit 0
fi

# Build under temporary tags; a failed inventory never replaces a complete pair.
complete_coordinator_image="$COORDINATOR_DOCKER_INFERENCE"
complete_spark_image="$SPARK_EXPERT_DOCKER_INFERENCE"
COORDINATOR_DOCKER_INFERENCE+="-pending-$$"
SPARK_EXPERT_DOCKER_INFERENCE+="-pending-$$"

# Parent-owned lease and staging state (#1719 PR 1a Part 2 / PR 1b Part 2).
# Child subshells never call `peerswarm resource drop` and never mutate these flags.
release_peerswarm_bin=""
release_build_lock_pid=""
release_build_lock_dir=""
release_build_granted=0
release_build_ticket_seq=""
release_build_borrowed=0
export_mem_lease_active=0
export_mem_drop_deferred=0
build_lease_active=0
seed_lease_active=0
release_drop_last_reason=""
release_preserve_pending=0
seed_host=""
seed_serves=0
seed_lock_tokens_csv=""
dist_targets=()
touched_dist_hosts=()
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir=""
release_host_op_script=""
release_spark_stage_nest_dir="/mnt/sparknest/build-cache/release-stage"
# Unique container prefix and remote staging dir initialized before EXIT trap
# so early post-grant failures (e.g. < 32 GiB seed memory guard) tear down cleanly.
export_container="cuteafd-release-export-$(hostname)-$$"
remote_dir=""

release_spark_lock_tokens() {
  local host="$1" ps_root toml comps=""
  printf '%s\n' "$host"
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
  local comp
  while IFS= read -r comp; do
    [[ -n "$comp" ]] && printf '%s\n' "$comp"
  done <<<"$comps"
}

release_spark_full_lock_csv() {
  local host tok
  local -a tokens=()
  for host in "$@"; do
    [[ -n "$host" ]] || continue
    while IFS= read -r tok; do
      [[ -n "$tok" ]] && tokens+=("$tok")
    done < <(release_spark_lock_tokens "$host")
  done
  ((${#tokens[@]})) || return 1
  printf '%s\n' "${tokens[@]}" | sort -u | paste -sd, -
}

release_record_touched_host() {
  local target="$1" h
  [[ -n "$target" ]] || return 0
  for h in ${touched_dist_hosts[@]+"${touched_dist_hosts[@]}"}; do
    [[ "$h" != "$target" ]] || return 0
  done
  touched_dist_hosts+=("$target")
}

release_remove_touched_host() {
  local target="$1" h
  local -a kept=()
  for h in ${touched_dist_hosts[@]+"${touched_dist_hosts[@]}"}; do
    [[ "$h" == "$target" ]] || kept+=("$h")
  done
  touched_dist_hosts=("${kept[@]+"${kept[@]}"}")
}

release_load_staged_archive_marker() {
  [[ -z "$release_staged_archive" ]] || return 0
  local marker="${release_leg_log_dir:+$release_leg_log_dir/spark-staged-archive.path}"
  [[ -n "$marker" && -f "$marker" ]] || return 0
  local line
  IFS= read -r line <"$marker" || return 0
  IFS=$'\t' read -r release_staged_mode release_staged_archive release_staged_partial <<<"$line"
}

release_cleanup_staged_archive() {
  release_load_staged_archive_marker
  local marker="${release_leg_log_dir:+$release_leg_log_dir/spark-staged-archive.path}"
  if [[ -n "$release_staged_archive" ]]; then
    if [[ "$release_staged_mode" == sparknest ]]; then
      if command -v nest >/dev/null 2>&1; then
        timeout -k 1 15 nest rm "$release_staged_archive" >/dev/null 2>&1 ||
          timeout -k 1 10 rm -f "$release_staged_archive" >/dev/null 2>&1 || true
      else
        timeout -k 1 10 rm -f "$release_staged_archive" >/dev/null 2>&1 || true
      fi
      [[ -z "$release_staged_partial" ]] ||
        timeout -k 1 10 rm -f "$release_staged_partial" >/dev/null 2>&1 || true
    else
      rm -f "$release_staged_archive" ${release_staged_partial:+"$release_staged_partial"} 2>/dev/null || true
    fi
  elif [[ -n "$release_staged_partial" ]]; then
    if [[ "$release_staged_mode" == sparknest ]]; then
      timeout -k 1 10 rm -f "$release_staged_partial" >/dev/null 2>&1 || true
    else
      rm -f "$release_staged_partial" 2>/dev/null || true
    fi
  fi
  release_staged_mode=""
  release_staged_archive=""
  release_staged_partial=""
  [[ -z "$marker" ]] || rm -f "$marker" 2>/dev/null || true
}

release_parse_grant_json() {
  local grant_file="$1" ps_toml="$2" allowed_csv="${3:-}"
  python3 - "$grant_file" "$ps_toml" "$allowed_csv" <<'PYGRANT'
import json, re, sys, tomllib
from pathlib import Path

grant = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
ps_toml = Path(sys.argv[2])
allowed_csv = sys.argv[3]
companions_map = {}
caps_map = {}
pool_members = None
if ps_toml.is_file():
    res_cfg = tomllib.loads(ps_toml.read_text(encoding="utf-8")).get("resources", {})
    sparks_pool = res_cfg.get("pools", {}).get("sparks", {}) or {}
    companions_map = sparks_pool.get("member_companions", {}) or {}
    raw_members = sparks_pool.get("members")
    if isinstance(raw_members, list) and raw_members:
        pool_members = {str(m).strip() for m in raw_members if isinstance(m, str) and m.strip()}
    for name, defn in (res_cfg.get("definitions", {}) or {}).items():
        if isinstance(defn, dict) and isinstance(defn.get("capacity"), int):
            caps_map[name] = defn["capacity"]

seq = grant.get("ticket_seq")
if not isinstance(seq, int) or isinstance(seq, bool) or seq <= 0:
    raise SystemExit(f"invalid ticket_seq in grant JSON: {seq!r}")
borrowed = 1 if bool(grant.get("borrowed", False)) else 0

env = grant.get("env") or {}
pool_grants = grant.get("pool_grants") or {}
spark_hosts_raw = env.get("PEERSWARM_SPARK_HOSTS") or ""
if spark_hosts_raw:
    sparks = [h.strip() for h in spark_hosts_raw.split(",") if h.strip()]
else:
    sparks = [str(h).strip() for h in (pool_grants.get("sparks") or []) if str(h).strip()]
if len(sparks) != 1 or not re.fullmatch(r"[A-Za-z0-9._-]+", sparks[0]):
    raise SystemExit(f"expected exactly 1 granted sparks:1 seed host, got: {sparks!r}")
seed = sparks[0]
if pool_members is not None and seed not in pool_members:
    raise SystemExit(f"granted seed host {seed!r} is not a member of peerswarm sparks pool")
if allowed_csv:
    allowed_set = {h.strip() for h in allowed_csv.split(",") if h.strip()}
    if seed not in allowed_set:
        raise SystemExit(
            f"granted seed host {seed!r} is outside requested --pool-allow sparks={allowed_csv}"
        )

granted_locks = {str(x) for x in (grant.get("granted_locks") or []) if x}
required_locks = {"release-build", "export-mem", "build", seed}
req_companions = [c for c in companions_map.get(seed, []) if isinstance(c, str) and c]
if not companions_map and seed in ("kakapo", "cassowary"):
    req_companions = [f"{seed}-gpu"]
required_locks.update(req_companions)
missing = sorted(required_locks - granted_locks)
if missing:
    raise SystemExit(f"canonical grant missing required lock(s): {', '.join(missing)}")

slots_map = grant.get("slots")
if not isinstance(slots_map, dict) or not slots_map:
    raise SystemExit(
        f"canonical grant ticket #{seq} is a nested pass-through ticket with no owned allocations (empty slots); "
        "./build.sh must own its canonical lease to run phased resource drops; start ./build.sh without --locks"
    )
for lock_name in sorted(required_locks):
    held_slots = slots_map.get(lock_name)
    if (
        not isinstance(held_slots, list)
        or len(held_slots) == 0
        or not all(isinstance(s, int) and not isinstance(s, bool) for s in held_slots)
    ):
        raise SystemExit(
            f"canonical grant ticket #{seq} owns no valid slots for required lock {lock_name}; "
            "start ./build.sh without --locks"
        )
for lock_name in sorted({seed, *req_companions}):
    cap = caps_map.get(lock_name)
    held_slots = slots_map.get(lock_name)
    if cap is not None and sorted(held_slots) != list(range(cap)):
        raise SystemExit(
            f"canonical grant holds {held_slots!r} (need 0..{cap - 1}) on {lock_name}; full exclusive lease required"
        )

print(f"{seq}\t{borrowed}\t{seed}")
PYGRANT
}

release_verify_seed_lease_held() {
  (( release_build_granted == 1 && seed_lease_active == 1 )) || return 1
  [[ -n "$seed_host" && -n "$release_build_ticket_seq" && -n "$release_peerswarm_bin" ]] || return 1
  if (( release_build_borrowed == 1 )); then
    [[ -n "$release_build_lock_pid" ]] && kill -0 "$release_build_lock_pid" 2>/dev/null
    return $?
  fi
  local status_json
  status_json="$(timeout -k 1 15 "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" --json resource status 2>/dev/null)" ||
    return 1
  python3 -c '
import json, sys

ticket_seq = int(sys.argv[1])
required = [t for t in sys.argv[2].split(",") if t]
data = json.load(sys.stdin)
resources = {
    entry["name"]: entry
    for entry in (data.get("resources") or [])
    if isinstance(entry, dict) and "name" in entry
}
for name in required:
    entry = resources.get(name)
    if entry is None:
        raise SystemExit(1)
    cap = entry.get("capacity")
    if not isinstance(cap, int) or cap <= 0:
        raise SystemExit(1)
    matched = [
        holder
        for holder in (entry.get("holders") or [])
        if isinstance(holder, dict) and holder.get("seq") == ticket_seq
    ]
    if not matched:
        raise SystemExit(1)
    held_slots = set()
    for holder in matched:
        for slot in (holder.get("slots") or []):
            held_slots.add(slot)
    if len(held_slots) != cap:
        raise SystemExit(1)
' "$release_build_ticket_seq" "${seed_lock_tokens_csv:-$seed_host}" <<<"$status_json"
}

# Parent-only partial release helper. Always authorizes via --ready-file and
# never uses blind --surrender. Keeps *_lease_active=1 on any refusal so
# Option Z (#876 handoff credit) and transient refusals continue safely.
release_drop_locks() {
  local container=""
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --container)
        container="${2:?--container requires a name}"
        shift 2
        ;;
      --)
        shift
        break
        ;;
      *)
        break
        ;;
    esac
  done
  (($# > 0)) || return 0
  (( release_build_granted == 1 )) || return 0
  [[ -n "$release_build_ticket_seq" && -n "$release_peerswarm_bin" ]] || return 1
  local locks_csv out="" status=0 lock
  locks_csv="$(IFS=,; echo "$*")"
  if (( release_build_borrowed == 1 )); then
    release_drop_last_reason=borrowed
    echo "== skipping partial release of [$locks_csv] on borrowed worker ticket #$release_build_ticket_seq; keeping lock(s) held until exit ==" >&2
    return 2
  fi
  local -a cmd=(
    "$release_peerswarm_bin" --root "$(peerswarm_repo_root)"
    resource drop "$release_build_ticket_seq"
    --locks "$locks_csv"
    --ready-file "$release_build_lock_dir/granted.json"
    --json
  )
  [[ -z "$container" ]] || cmd+=(--container "$container")
  local prev_int_trap="" prev_term_trap="" drop_got_sig=""
  local defer_int=0 defer_term=0
  if [[ "$BASHPID" == "$$" ]]; then
    prev_int_trap="$(trap -p INT)"
    prev_term_trap="$(trap -p TERM)"
    if [[ "$prev_int_trap" != "trap -- '' SIGINT" ]]; then
      defer_int=1
      trap 'drop_got_sig=INT' INT
    fi
    if [[ "$prev_term_trap" != "trap -- '' SIGTERM" ]]; then
      defer_term=1
      trap 'drop_got_sig=TERM' TERM
    fi
  fi
  # Isolate `peerswarm resource drop` in its own session so foreground Ctrl-C
  # (process-group SIGINT) cannot interrupt the partial release mid-transaction
  # and fence the ticket; defer INT/TERM until lease flags update.
  out="$(setsid --wait "${cmd[@]}" 2>&1)" || status=$?
  if (( status == 0 )); then
    release_drop_last_reason=ok
    for lock in "$@"; do
      case "$lock" in
        export-mem)
          export_mem_lease_active=0
          export_mem_drop_deferred=0
          ;;
        build)
          build_lease_active=0
          ;;
        "$seed_host")
          seed_lease_active=0
          ;;
      esac
    done
    echo "== released [$locks_csv] from ticket #$release_build_ticket_seq =="
  elif [[ "$out" == *"handoff credit"* || "$out" == *"#876"* ]]; then
    release_drop_last_reason=option_z
    echo "== keeping [$locks_csv] held on ticket #$release_build_ticket_seq (Option Z handoff-credit refusal; build continues): $out ==" >&2
  else
    release_drop_last_reason=refused
    echo "== partial release of [$locks_csv] refused on ticket #$release_build_ticket_seq; keeping lock(s) held: $out ==" >&2
  fi
  if (( defer_int == 1 )); then
    if [[ -n "$prev_int_trap" ]]; then eval "$prev_int_trap"; else trap - INT; fi
  fi
  if (( defer_term == 1 )); then
    if [[ -n "$prev_term_trap" ]]; then eval "$prev_term_trap"; else trap - TERM; fi
  fi
  if [[ -n "$drop_got_sig" ]]; then
    kill -"$drop_got_sig" $$
  fi
  (( status == 0 )) && return 0 || return 1
}

release_verify_seed_memory() {
  local meminfo
  echo "== checking exclusive Spark memory on $seed_host (fail closed < 32 GiB) =="
  meminfo="$(release_ssh "$seed_host" "cat /proc/meminfo")" ||
    release_die "cannot read /proc/meminfo on granted seed host $seed_host"
  python3 "$repo_root/scripts/build/spark-export-memory.py" check \
    --spec "$spark_export_memory_spec" --meminfo - <<<"$meminfo" >/dev/null ||
    release_die "memory check failed on granted seed host $seed_host"
}

# Keep a single parent EXIT cleanup through export, verification and promotion.
# Leases stay held through cleanup; zero remote SSH runs before a verified grant.
release_pending_cleanup() {
  local rc=$?
  trap - EXIT
  trap '' INT TERM
  [[ -z "${coordinator_container:-}" ]] || timeout -k 2 30 docker rm -f "$coordinator_container" >/dev/null 2>&1 || true
  if (( release_build_granted == 1 && ${release_preserve_pending:-0} == 0 )); then
    timeout -k 2 30 docker image rm "$COORDINATOR_DOCKER_INFERENCE" >/dev/null 2>&1 || true
    release_cleanup_staged_archive
  fi
  if (( release_build_granted == 1 )); then
    local seed_cleaned_under_lease=0
    if (( seed_lease_active == 1 )); then
      if release_verify_seed_lease_held; then
        if [[ -n "${remote_dir:-}" ]]; then
          release_cancel_remote_build || true
          timeout -k 2 30 ssh "${release_ssh_opts[@]}" "$seed_host" docker image rm "$SPARK_EXPERT_DOCKER_INFERENCE" >/dev/null 2>&1 || true
          seed_cleaned_under_lease=1
        fi
      else
        echo "WARNING: refusing remote cleanup on $seed_host: ticket #${release_build_ticket_seq:-?} no longer owns full lease" >&2
      fi
    elif (( ${release_preserve_pending:-0} == 0 )) && [[ -n "$release_leg_log_dir" && -f "$release_leg_log_dir/spark-seed-has-pending-tag" && -n "$seed_host" ]]; then
      release_record_touched_host "$seed_host"
    fi
    if (( release_build_borrowed == 0 )); then
      if (( seed_lease_active == 1 )); then
        release_drop_locks --container "$export_container-expert" -- "$seed_host" || true
      fi
      local -a remaining_local=()
      (( build_lease_active == 0 )) || remaining_local+=(build)
      (( export_mem_lease_active == 0 )) || remaining_local+=(export-mem)
      if (( ${#remaining_local[@]} > 0 )); then
        if (( export_mem_lease_active == 1 )); then
          release_drop_locks --container "$export_container-coordinator" -- "${remaining_local[@]}" || true
        else
          release_drop_locks -- "${remaining_local[@]}" || true
        fi
      fi
    fi
    if (( ${release_preserve_pending:-0} == 0 )); then
      local host host_locks
      for host in ${touched_dist_hosts[@]+"${touched_dist_hosts[@]}"}; do
        if (( seed_cleaned_under_lease == 1 )) && [[ "$host" == "$seed_host" ]]; then
          continue
        fi
        if (( seed_lease_active == 1 || build_lease_active == 1 || export_mem_lease_active == 1 )); then
          echo "WARNING: skipping per-host pending Spark tag cleanup on $host: non-release-build lock(s) still held on ticket #${release_build_ticket_seq:-?}" >&2
          continue
        fi
        host_locks="$(release_spark_full_lock_csv "$host" 2>/dev/null || true)"
        if [[ -z "$host_locks" ]]; then
          echo "WARNING: skipping pending Spark tag cleanup on $host: cannot resolve full lock list" >&2
          continue
        fi
        timeout -k 2 90 "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" resource exec \
          --locks "$host_locks" --exclusive --wait 60 --max-run 60 \
          --owner "release-build-cleanup" -- \
          ssh "${release_ssh_opts[@]}" "$host" docker image rm "$SPARK_EXPERT_DOCKER_INFERENCE" >/dev/null 2>&1 ||
          echo "WARNING: skipped pending Spark tag cleanup on $host (lock unavailable or ssh failed)" >&2
      done
    fi
  fi
  if [[ -n "${release_build_lock_pid:-}" ]]; then
    kill "$release_build_lock_pid" 2>/dev/null || true
    wait "$release_build_lock_pid" 2>/dev/null || true
  fi
  [[ -z "${release_build_lock_dir:-}" ]] || rm -rf "$release_build_lock_dir" 2>/dev/null || true
  exit "$rc"
}
trap release_pending_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
release_toolchain_hash="$(python3 "$repo_root/scripts/build/dev-toolchain.py")"

prepare_pinned_source_dependencies() {
  local git_root=""
  if command -v git >/dev/null 2>&1; then
    git_root="$(git -C "$repo_root" rev-parse --show-toplevel 2>/dev/null || true)"
  fi

  if [[ -n "$git_root" &&
    "$(cd "$git_root" && pwd -P)" == "$(cd "$repo_root" && pwd -P)" ]]; then
    echo "== preparing pinned source dependencies =="
    git -C "$repo_root" submodule sync -- \
      third_party/sparkinfer third_party/xgrammar \
      third_party/transformers third_party/tool-eval-bench
    git -C "$repo_root" submodule update --init --checkout -- \
      third_party/sparkinfer third_party/xgrammar \
      third_party/transformers third_party/tool-eval-bench
    git -C "$repo_root/third_party/xgrammar" submodule sync -- \
      3rdparty/dlpack
    git -C "$repo_root/third_party/xgrammar" submodule update --init --checkout -- \
      3rdparty/dlpack
  fi

  [[ -f "$repo_root/third_party/sparkinfer/b12x/__init__.py" ]] ||
    release_die "SparkInfer source is missing; initialize third_party/sparkinfer"
  [[ -f "$repo_root/third_party/xgrammar/include/xgrammar/compiler.h" ]] ||
    release_die "XGrammar source is missing; initialize third_party/xgrammar"
  [[ -f "$repo_root/third_party/xgrammar/3rdparty/dlpack/include/dlpack/dlpack.h" ]] ||
    release_die "XGrammar DLPack source is missing; initialize third_party/xgrammar/3rdparty/dlpack"
  [[ -f "$repo_root/third_party/transformers/src/transformers/__init__.py" &&
    -f "$repo_root/third_party/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py" &&
    -f "$repo_root/third_party/transformers/src/transformers/models/glm5_next/image_processing_pil_glm5_next.py" ]] ||
    release_die "Transformers source is missing; initialize third_party/transformers"
  [[ -f "$repo_root/third_party/tool-eval-bench/pyproject.toml" &&
    -f "$repo_root/third_party/tool-eval-bench/src/tool_eval_bench/__init__.py" ]] ||
    release_die "tool-eval-bench source is missing; initialize third_party/tool-eval-bench"
}

release_need timeout
release_need mkfifo
release_need setsid
release_need setpriv

# Acquire the canonical release lease atomically (no --exclusive, no legacy fallback)
# and drop export-mem, the granted seed Spark, and build as each phase completes.
if [[ -n "${PEERSWARM_LOCKS_HELD:-}" || -n "${CUTEAFD_HW_LOCKS_HELD:-}" ]]; then
  release_die "refusing to run ./build.sh inside an enclosing lease (PEERSWARM_LOCKS_HELD=${PEERSWARM_LOCKS_HELD:-${CUTEAFD_HW_LOCKS_HELD:-}}); ./build.sh must own its canonical lease to run phased resource drops; start ./build.sh without --locks"
fi
release_peerswarm_bin="$(peerswarm_bin)" || release_die "peerswarm binary unavailable"
release_build_lock_dir="$(mktemp -d "${TMPDIR:-/tmp}/cuteafd-release-lock.XXXXXXXX")"
echo "== waiting for canonical release build lease (${release_build_lock_timeout}s): $release_hold_spec_desc =="
# Isolate the holder in its own session so foreground Ctrl-C (SIGINT to our
# process group) does not free the Spark lease while remote cancellation and
# pending-tag cleanup are still running; setpriv --pdeathsig TERM ensures a
# hard kill (SIGKILL) of build.sh while queued or held still terminates the
# holder immediately instead of orphaning a queued/granted lease.
setsid setpriv --pdeathsig TERM "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" resource hold \
  --locks release-build,export-mem,build,sparks:1 \
  ${release_hold_pool_args[@]+"${release_hold_pool_args[@]}"} \
  --wait "$release_build_lock_timeout" \
  --owner "release-build" \
  --ready-file "$release_build_lock_dir/granted.json" &
release_build_lock_pid=$!
while [[ ! -s "$release_build_lock_dir/granted.json" ]]; do
  kill -0 "$release_build_lock_pid" 2>/dev/null ||
    release_die "timed out or failed waiting for canonical peerswarm lease $release_hold_spec_desc"
  sleep 0.5
done
kill -0 "$release_build_lock_pid" 2>/dev/null ||
  release_die "canonical peerswarm lease holder exited unexpectedly after writing grant ($release_hold_spec_desc)"
grant_parsed="$(release_parse_grant_json "$release_build_lock_dir/granted.json" "$(peerswarm_repo_root)/peerswarm.toml" "$release_spark_pool_allow_csv")" ||
  release_die "invalid or incomplete canonical peerswarm grant"
IFS=$'\t' read -r release_build_ticket_seq release_build_borrowed seed_host <<<"$grant_parsed"
if (( release_build_borrowed == 1 )); then
  release_die "refusing borrowed worker ticket #$release_build_ticket_seq: ./build.sh must own its canonical lease to run phased resource drops; start ./build.sh without --locks"
fi
seed_lock_tokens_csv="$(release_spark_full_lock_csv "$seed_host")" ||
  release_die "cannot resolve full lock tokens for granted seed host $seed_host"
release_build_granted=1
export_mem_lease_active=1
build_lease_active=1
seed_lease_active=1
seed_serves=0
dist_targets=()
for host in "${RELEASE_BUILD_HOSTS[@]}"; do
  if [[ "$host" == "$seed_host" ]]; then
    seed_serves=1
  else
    dist_targets+=("$host")
  fi
done
echo "== canonical release build lease held: ticket #$release_build_ticket_seq seed=$seed_host locks=$seed_lock_tokens_csv borrowed=$release_build_borrowed ($(date -Is)) =="

prepare_pinned_source_dependencies

export_timeout="${CUTEAFD_RELEASE_EXPORT_TIMEOUT_SECONDS:-7200}"
[[ "$export_timeout" =~ ^[1-9][0-9]*$ ]] || release_die "CUTEAFD_RELEASE_EXPORT_TIMEOUT_SECONDS must be positive seconds"

docker info >/dev/null 2>&1 || release_die "local Docker daemon is unavailable"
detected_engine_commit="$(git -C "$repo_root" rev-parse HEAD 2>/dev/null || true)"
engine_source_dirty=0
if [[ -n "$detected_engine_commit" &&
  -n "$(git -C "$repo_root" status --porcelain 2>/dev/null || true)" ]]; then
  engine_source_dirty=1
fi
source_manifest="${CUTEAFD_RELEASE_SOURCE_MANIFEST:-}"
source_manifest_sha256=""
if [[ -z "$source_manifest" ]] && ((engine_source_dirty)); then
  # Build provenance is generated by the build, not an extra manual prerequisite.
  # This directory is excluded from both the inventory and remote source sync.
  mkdir -p "$repo_root/.cuteafd-release/source-manifests"
  source_manifest="$(mktemp "$repo_root/.cuteafd-release/source-manifests/source.XXXXXXXX.sha256")"
  python3 "$repo_root/scripts/build/verify-release-source-manifest.py" \
    --source "$repo_root" --write "$source_manifest"
  echo "== recorded current checkout: $source_manifest =="
fi
if [[ -n "$source_manifest" ]]; then
  source_manifest="$(
    python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' \
      "$source_manifest"
  )"
  [[ -f "$source_manifest" ]] ||
    release_die "release source manifest not found: $source_manifest"
  source_manifest_sha256="$(sha256sum "$source_manifest" | awk '{print $1}')"
fi

verify_local_source_manifest() {
  [[ -n "$source_manifest" ]] || return 0
  local current_source_manifest_sha256
  current_source_manifest_sha256="$(
    sha256sum "$source_manifest" | awk '{print $1}'
  )"
  [[ "$current_source_manifest_sha256" == "$source_manifest_sha256" ]] ||
    release_die "release source manifest changed during the build"
  python3 "$repo_root/scripts/build/verify-release-source-manifest.py" \
    --source "$repo_root" \
    --manifest "$source_manifest" ||
    release_die "release source differs from $source_manifest"
}

verify_remote_source_manifest() {
  [[ -n "$source_manifest" ]] || return 0
  local current_source_manifest_sha256
  current_source_manifest_sha256="$(
    sha256sum "$source_manifest" | awk '{print $1}'
  )"
  [[ "$current_source_manifest_sha256" == "$source_manifest_sha256" ]] ||
    release_die "release source manifest changed during the build"
  local remote_dir_quoted
  printf -v remote_dir_quoted '%q' "$remote_dir"
  release_ssh "$seed_host" \
    "cd $remote_dir_quoted && python3 scripts/build/verify-release-source-manifest.py --source . --manifest -" \
    <"$source_manifest" ||
    release_die "$seed_host staged source differs from $source_manifest"
}

verify_local_source_manifest
sparkinfer_commit="$(
  python3 "$repo_root/scripts/build/verify-sparkinfer-source.py" \
    --source "$repo_root/third_party/sparkinfer" \
    --lock "$repo_root/third_party/sparkinfer.lock.json" \
    --print-revision
)"
python3 "$repo_root/scripts/build/verify-xgrammar-source.py" \
  --source "$repo_root/third_party/xgrammar" \
  --lock "$repo_root/third_party/xgrammar.lock.json"
python3 "$repo_root/scripts/build/verify-transformers-source.py" \
  --source "$repo_root/third_party/transformers" \
  --lock "$repo_root/third_party/transformers.lock.json"
python3 "$repo_root/scripts/build/verify-tool-eval-source.py" \
  --source "$repo_root/third_party/tool-eval-bench" \
  --lock "$repo_root/third_party/tool-eval-bench.lock.json"
engine_revision_override="${CUTEAFD_RELEASE_ENGINE_REVISION:-}"
if [[ -n "$engine_revision_override" ]]; then
  [[ "$engine_revision_override" =~ ^[0-9a-f]{40}(-dirty-[0-9a-f]{12})?$ ]] ||
    release_die "CUTEAFD_RELEASE_ENGINE_REVISION must be REVISION or REVISION-dirty-MANIFEST12"
  [[ -n "$source_manifest_sha256" ]] ||
    release_die "CUTEAFD_RELEASE_ENGINE_REVISION requires CUTEAFD_RELEASE_SOURCE_MANIFEST"
  engine_commit="$engine_revision_override"
elif [[ -z "$detected_engine_commit" ]]; then
  release_die "source snapshot has no Git metadata; set CUTEAFD_RELEASE_ENGINE_REVISION and CUTEAFD_RELEASE_SOURCE_MANIFEST"
elif ((engine_source_dirty)); then
  # Label the Git revision; the build does not encode local changes.
  echo "== note: building $detected_engine_commit with uncommitted local changes =="
  engine_commit="$detected_engine_commit"
else
  engine_commit="$detected_engine_commit"
fi
if [[ "$engine_commit" == *-dirty-* ]]; then
  [[ -n "$source_manifest_sha256" ]] ||
    release_die "dirty engine revision requires CUTEAFD_RELEASE_SOURCE_MANIFEST"
  [[ "$engine_commit" == *"-dirty-${source_manifest_sha256:0:12}" ]] ||
    release_die "dirty engine revision suffix does not match the source manifest"
fi
release_source_label_args=()
if [[ -n "$source_manifest_sha256" ]]; then
  release_source_label_args+=(
    --label "io.cuteafd.source-manifest.sha256=$source_manifest_sha256"
  )
fi

hosts_csv="$(IFS=,; echo "${RELEASE_BUILD_HOSTS[*]}")"
remote_dir="${CUTEAFD_RELEASE_REMOTE_BUILD_DIR:-}"
artifact_dir="$repo_root/.cuteafd-release-image"

echo "== validating granted native Spark seed host ($seed_host) =="
release_ssh -o ConnectTimeout=10 "$seed_host" bash -s <<'REMOTE'
set -euo pipefail
command -v docker >/dev/null
command -v setsid >/dev/null
docker info >/dev/null
test "$(uname -m)" = "aarch64"
REMOTE
echo "  $seed_host: ssh/docker/aarch64 ready"
release_verify_seed_memory

release_sync_program=rsync
if command -v rdmasync >/dev/null 2>&1 &&
  release_ssh "$seed_host" "command -v rdmasync >/dev/null 2>&1"; then
  release_sync_program=rdmasync
  echo "== using RDMA source/artifact synchronization =="
fi

release_sync() {
  # Transport options live in one place: rsync and rdmasync both accept the
  # remote shell as a single --rsh value, so the ssh config override reaches the
  # source and artifact copies as well as the explicit ssh calls above. A bare
  # "-F" argument here would instead be their own --filter=dir-merge option.
  if [[ "$release_sync_program" == rdmasync ]]; then
    rdmasync -a --rdma=required --rdma-show-config --rsh="$release_rsh" "$@"
  else
    rsync -a --rsh="$release_rsh" "$@"
  fi
}

if [[ -z "$remote_dir" ]]; then
  remote_dir="$(release_remote_cache_path "$seed_host" "builds/release-source-$release_version")"
fi

# The Spark staging directory is embedded in remote shell command strings and in
# Docker bind sources, so it gets the same canonical treatment as every other
# setting; the default derived from the seed host's own $HOME is checked too rather
# than assumed to be simple.
release_validate_path_setting CUTEAFD_RELEASE_REMOTE_BUILD_DIR "$remote_dir"
if [[ -n "$release_build_root" ]]; then
  # The remote source tree and the remote scratch must stay disjoint: a build root
  # inside the staged source would be copied into its own build directory, and a
  # source tree inside the scratch would be deleted with it.
  release_path_within "$release_build_root" "$remote_dir" &&
    release_die "CUTEAFD_RELEASE_BUILD_ROOT must not be $remote_dir or inside it"
  release_path_within "$remote_dir" "$release_build_root" &&
    release_die "the Spark staging directory must not be inside CUTEAFD_RELEASE_BUILD_ROOT"
fi

local_free_kib="$(df -Pk "$repo_root" | awk 'NR==2 {print $4}')"
((local_free_kib >= 60 * 1024 * 1024)) || release_die "local build needs at least 60 GiB free"
# Measure the filesystem that really holds the Spark staging directory (it may
# resolve off a small $HOME, e.g. a symlink onto the Spark /scratch).
remote_free_kib="$(
  release_ssh "$seed_host" bash -s -- "$remote_dir" <<'REMOTE'
p="$(readlink -m "$1")"
while [ ! -e "$p" ]; do p="$(dirname "$p")"; done
df -Pk "$(readlink -f "$p")" | awk 'NR == 2 { print $4 }'
REMOTE
)"
((remote_free_kib >= $remote_min_free_gib * 1024 * 1024)) || release_die "$seed_host build needs at least $remote_min_free_gib GiB free"

# A relocated build root is its own filesystem decision: the two checks above
# cover the source tree and the Spark home, not the scratch the container writes.
# The remote mkdir is where the directory starts to exist, so the same path can be
# bind-mounted into the container without Docker creating it as root-owned later.
if [[ -n "$release_build_root" ]]; then
  # Create first: `df` on a path that does not exist yields no capacity, which an
  # arithmetic comparison would silently read as zero and report as a space problem.
  mkdir -p "$release_build_root" ||
    release_die "cannot create release build root: $release_build_root"
  local_root_free_kib="$(df -Pk "$release_build_root" | awk 'NR==2 {print $4}')"
  ((local_root_free_kib >= 60 * 1024 * 1024)) ||
    release_die "release build root $release_build_root needs at least 60 GiB free"
  printf -v release_build_root_quoted '%q' "$release_build_root"
  remote_root_free_kib="$(
    release_ssh "$seed_host" \
      "mkdir -p $release_build_root_quoted && df -Pk $release_build_root_quoted | awk 'NR == 2 { print \$4 }'"
  )"
  ((remote_root_free_kib >= $remote_min_free_gib * 1024 * 1024)) ||
    release_die "$seed_host release build root $release_build_root needs at least $remote_min_free_gib GiB free"
fi

# Only the coordinator writes local artifacts/reuse proof. Allocate the proof path
# before forking so the shared tail can read it without importing worker variables.
release_log_root="${release_build_root:-$(cuteafd_cache_root)/builds/release-source}"
python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$release_log_root"
mkdir -p "$release_log_root"
release_leg_log_dir="$(mktemp -d "$release_log_root/build-legs.XXXXXXXX")"
release_dev_reuse_manifest="$release_leg_log_dir/coordinator-dev-image.json"
release_build_identity="$release_leg_log_dir/BUILD_IDENTITY.json"
release_identity_dirty=false
if ((engine_source_dirty)) || [[ "$engine_commit" == *-dirty-* ]]; then release_identity_dirty=true; fi
printf '{"commit": "%s", "dirty": %s}\n' "${engine_commit%%-dirty-*}" "$release_identity_dirty" >"$release_build_identity"

build_coordinator_image() (
mapfile -t release_dev_reuse_label_args <"$release_leg_log_dir/coordinator-dev-labels"
echo "== building coordinator inference image: $COORDINATOR_DOCKER_INFERENCE =="
DOCKER_BUILDKIT=1 docker build \
  "${release_source_label_args[@]}" \
  "${release_dev_reuse_label_args[@]}" \
  --label "io.cuteafd.release.scope=$release_scope" \
  --label "io.cuteafd.release.matrix.sha256=$release_matrix_sha256" \
  --build-arg CUTEAFD_ROLE=coordinator \
  --build-arg CUDA_ARCH=120 \
  --build-arg CUTEAFD_ENGINE_COMMIT="$engine_commit" \
  --build-arg CUTEAFD_SPARKINFER_COMMIT="$sparkinfer_commit" \
  --build-arg CUTEAFD_RELEASE_VERSION="$release_version" \
  --build-arg CUTEAFD_SPARK_TP_ROLES= \
  -f "$repo_root/docker/Dockerfile.release" \
  -t "$COORDINATOR_DOCKER_INFERENCE" \
  "$repo_root"
)

build_coordinator_release() (
release_source_dir=""
coordinator_export_container="$export_container-coordinator"
release_export_cleanup() {
  docker rm -f "$coordinator_export_container" >/dev/null 2>&1 || true
}
trap 'release_export_cleanup; rm -rf "$release_source_dir"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ -n "${CUTEAFD_RELEASE_DEV_IMAGE:-}" ]]; then
  echo "== verifying reused coordinator development image: $CUTEAFD_RELEASE_DEV_IMAGE =="
  COORDINATOR_DOCKER_DEV="$(python3 "$repo_root/scripts/build/verify-release-dev-image.py" \
    --source "$repo_root" --image "$CUTEAFD_RELEASE_DEV_IMAGE" \
    --output "$release_dev_reuse_manifest")" || release_die "coordinator dev image reuse verification failed"
  python3 "$repo_root/scripts/build/select-dev-image.py" record-override \
    --source "$repo_root" --manifest "$release_dev_reuse_manifest"
else
  COORDINATOR_DOCKER_DEV="$(python3 "$repo_root/scripts/build/select-dev-image.py" select \
    --source "$repo_root" --arch amd64 \
    --engine-commit "$engine_commit" --mode "$release_dev_image_source" \
    --output "$release_dev_reuse_manifest")"
fi
python3 "$repo_root/scripts/build/select-dev-image.py" labels --manifest "$release_dev_reuse_manifest" >"$release_leg_log_dir/coordinator-dev-labels"

echo "== compiling coordinator release artifacts in CPU-only development container =="
mkdir -p "$artifact_dir"
release_prepare_build_root "" "$repo_root"
# Git worktree submodule gitfiles refer outside /source. Verify them on the host
# above, then give the compiler a clean copy whose tree locks remain authoritative.
release_source_parent="${release_build_root:-$(cuteafd_cache_root)/builds/release-source}"
python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$release_source_parent"
mkdir -p "$release_source_parent"
release_source_dir="$(mktemp -d "$release_source_parent/coordinator-source.XXXXXXXX")"
"$repo_root/scripts/build/stage-release-source.sh" "$repo_root" "$release_source_dir"
install -D -m 0644 "$release_build_identity" "$release_source_dir/.cuteafd-release/BUILD_IDENTITY.json"
coordinator_export_container="$export_container-coordinator"
echo "== coordinator AOT export on $(hostname) at $(date -Is): CPU-only, no hardware lock =="
release_build_user_args=()
mapfile -t release_build_user_args < <(release_build_container_user_args_render "$release_build_root")
# Killing a docker client does not stop its container; the leg's EXIT trap owns
# the named export container, including failures before docker run.
# --foreground keeps timeout and its client inside the cancellable leg group.
coordinator_export_status=0
coordinator_experts="${CUTEAFD_RELEASE_EXPERT_FAMILIES:-}"
if [[ -n "${CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES:-}" ]]; then
  coordinator_experts+="${coordinator_experts:+;}$CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"
fi
compiler_cache_args=()
cache_plan="$(cuteafd_build_cache_docker_args "${release_build_root:-$release_source_parent}" "$(release_build_container_home "$release_build_root")" "$release_toolchain_hash")" || release_die "cache plan failed"
mapfile -t compiler_cache_args <<<"$cache_plan"
mapfile -t export_cache_args < <(cuteafd_export_cache_docker_args "$COORDINATOR_DOCKER_DEV" /output/EXPORT_CACHE_STATS.jsonl)
# Coordinator-only enrollment. Nested remote Spark export has a different
# physical endpoint and is not enrolled by this caller's local job generation.
if [[ -n "${PEERSWARM_JOB_GEN:-}" ]]; then
  managed_export_cap="$(peerswarm_ephemeral_memory_cap "$repo_root" "${CUTEAFD_EXPORT_MEMORY:-}")" || exit 2
  peerswarm_ephemeral_admit "$managed_export_cap" "${CUTEAFD_EXPORT_MEMORY:-}" || exit 2
  PEERSWARM_EPHEMERAL_ARGS+=("${PEERSWARM_RECEIPT_ARGS[@]}")
  release_export_memory_resolve "$PEERSWARM_ADMITTED_CAP" "$native_build_jobs" "${CUTEAFD_EXPORT_JOBS:-}" || exit 2
fi
timeout --foreground "$export_timeout" docker run --rm --name "$coordinator_export_container" \
  "${PEERSWARM_EPHEMERAL_ARGS[@]}" \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  ${release_export_memory_args[@]+"${release_export_memory_args[@]}"} \
  -e "CUDA_VISIBLE_DEVICES=" \
  -e "NVIDIA_VISIBLE_DEVICES=void" \
  "${release_build_user_args[@]}" \
  "${compiler_cache_args[@]}" \
  "${export_cache_args[@]}" \
  -e "CUTEAFD_RELEASE_COORDINATOR_FEATURES=${CUTEAFD_RELEASE_COORDINATOR_FEATURES:-}" \
  -e "CUTEAFD_RELEASE_EXPERT_FAMILIES=$coordinator_experts" \
  -e "CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS=${CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS:-}" \
  -e "CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES=$bf16_families" \
  -e "CUTEAFD_RELEASE_AUDIO_AOT=$audio_aot" \
  -e "CUTEAFD_RELEASE_VISION_ATTENTION_AOT=${CUTEAFD_RELEASE_VISION_ATTENTION_AOT:-ON}" \
  -e "CUTEAFD_RELEASE_FITQ2_VISION_AOT=${CUTEAFD_RELEASE_FITQ2_VISION_AOT:-OFF}" \
  ${coordinator_native_build_env_args[@]+"${coordinator_native_build_env_args[@]}"} \
  ${release_export_jobs_env_args[@]+"${release_export_jobs_env_args[@]}"} \
  -e "CUTEAFD_RELEASE_DSV4_AOT=${CUTEAFD_RELEASE_DSV4_AOT:-ON}" \
  -e "CUTEAFD_RELEASE_DSV4_MAX_CONTEXT=${CUTEAFD_RELEASE_DSV4_MAX_CONTEXT:-1048576}" \
  -e "CUTEAFD_RELEASE_GLM_AOT=${CUTEAFD_RELEASE_GLM_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_GLM54_AOT=${CUTEAFD_RELEASE_GLM54_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_LING33_AOT=${CUTEAFD_RELEASE_LING33_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_FITQ_DENSE_CODES=${CUTEAFD_RELEASE_FITQ_DENSE_CODES:-}" \
  -e "CUTEAFD_RELEASE_FITQ_RAGGED=${CUTEAFD_RELEASE_FITQ_RAGGED:-}" \
  -e "CUTEAFD_RELEASE_CONTEXT_SPLIT_AOT=${CUTEAFD_RELEASE_CONTEXT_SPLIT_AOT:-ON}" \
  -e "CUTEAFD_RELEASE_MIMO_AOT=${CUTEAFD_RELEASE_MIMO_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_MIMO_GEOMETRIES=${CUTEAFD_RELEASE_MIMO_GEOMETRIES:-mimo,mimo2,mimop,mimop2}" \
  -e "CUTEAFD_RELEASE_GLMF_AOT=${CUTEAFD_RELEASE_GLMF_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_QWEN4_AOT=${CUTEAFD_RELEASE_QWEN4_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_QWEN_DENSE_AOT=${CUTEAFD_RELEASE_QWEN_DENSE_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_STEP5_AOT=${CUTEAFD_RELEASE_STEP5_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_KIMIK3_AOT=${CUTEAFD_RELEASE_KIMIK3_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_MUSE_AOT=${CUTEAFD_RELEASE_MUSE_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_ML4_AOT=${CUTEAFD_RELEASE_ML4_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_MINIMAX_AOT=${CUTEAFD_RELEASE_MINIMAX_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_INKLING2_AOT=${CUTEAFD_RELEASE_INKLING2_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_INKLING2_MINI_AOT=${CUTEAFD_RELEASE_INKLING2_MINI_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_HY4F_AOT=${CUTEAFD_RELEASE_HY4F_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_HY4_AOT=${CUTEAFD_RELEASE_HY4_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_ERNIE55F_AOT=${CUTEAFD_RELEASE_ERNIE55F_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_LFM3_AOT=${CUTEAFD_RELEASE_LFM3_AOT:-ON}" \
  -e "CUTEAFD_RELEASE_ERGO_AOT=${CUTEAFD_RELEASE_ERGO_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_QWEN4_MOE_AOT=${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_NEMOCHONK_AOT=${CUTEAFD_RELEASE_NEMOCHONK_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_MUSE_GLIMMER_AOT=${CUTEAFD_RELEASE_MUSE_GLIMMER_AOT:-OFF}" \
  ${release_build_root_args[@]+"${release_build_root_args[@]}"} \
  -v "$release_source_dir:/source:ro" \
  -v "$artifact_dir:/output" \
  "$COORDINATOR_DOCKER_DEV" \
  /source/scripts/build/build-release-artifacts.sh /source coordinator 120 /output ||
  coordinator_export_status=$?
(( coordinator_export_status == 0 )) ||
  release_die "coordinator AOT export failed (exit $coordinator_export_status) on $(hostname) at $(date -Is)"
: >"$release_leg_log_dir/coord-export.done"
rm -rf "$release_source_dir"
release_source_dir=""

if [[ "${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" != ON ]]; then
  build_coordinator_image
fi
)

release_verify_spark_image_on_host() {
  local host="$1" revision spark_version spark_sparkinfer_revision spark_source_manifest spark_role_label
  revision="$(
    release_ssh "$host" \
      "docker image inspect -f '{{index .Config.Labels \"org.opencontainers.image.revision\"}}' '$SPARK_EXPERT_DOCKER_INFERENCE'"
  )"
  [[ "$revision" == "$engine_commit" ]] || release_die "$host Spark image revision mismatch: $revision"
  spark_version="$(
    release_ssh "$host" \
      "docker image inspect -f '{{index .Config.Labels \"org.opencontainers.image.version\"}}' '$SPARK_EXPERT_DOCKER_INFERENCE'"
  )"
  [[ "$spark_version" == "$release_version" ]] ||
    release_die "$host Spark image version mismatch: $spark_version"
  spark_sparkinfer_revision="$(
    release_ssh "$host" \
      "docker image inspect -f '{{index .Config.Labels \"io.cuteafd.sparkinfer.revision\"}}' '$SPARK_EXPERT_DOCKER_INFERENCE'"
  )"
  [[ "$spark_sparkinfer_revision" == "$sparkinfer_commit" ]] ||
    release_die "$host Spark image SparkInfer revision mismatch: $spark_sparkinfer_revision"
  if [[ -n "$source_manifest_sha256" ]]; then
    spark_source_manifest="$(
      release_ssh "$host" \
        "docker image inspect -f '{{index .Config.Labels \"io.cuteafd.source-manifest.sha256\"}}' '$SPARK_EXPERT_DOCKER_INFERENCE'"
    )"
    [[ "$spark_source_manifest" == "$source_manifest_sha256" ]] ||
      release_die "$host Spark image source manifest mismatch: $spark_source_manifest"
  fi
  spark_role_label="$(
    release_ssh "$host" \
      "docker image inspect -f '{{or (index .Config.Labels \"io.cuteafd.spark_tp_roles\") (index .Config.Labels \"io.cuteafd.v41.spark_tp_roles\")}}' '$SPARK_EXPERT_DOCKER_INFERENCE'"
  )"
  [[ "$spark_role_label" != "<no value>" ]] || spark_role_label=
  # release-spark-tp-roles-postcheck:start
  # One canonicalizer for both sides of the comparison, so a permutation or a
  # stray separator cannot make an equal set look unequal (or the reverse).
  [[ "$(release_spark_tp_roles_canonical "$spark_role_label" \
    "io.cuteafd.spark_tp_roles")" == "$spark_tp_roles" ]] ||
    release_die "$host Spark image advertises expert roles '$spark_role_label', expected exactly '$spark_tp_roles'"
  # release-spark-tp-roles-postcheck:end
}

release_stage_spark_image_from_seed() {
  (( ${#dist_targets[@]} > 0 )) || return 0
  local archive partial marker="$release_leg_log_dir/spark-staged-archive.path"
  local spark_image_quoted
  printf -v spark_image_quoted '%q' "$SPARK_EXPERT_DOCKER_INFERENCE"
  if release_ssh "$seed_host" "timeout -k 1 3 bash -ec 'command -v nest >/dev/null && command -v zstd >/dev/null && base=/mnt/sparknest/build-cache && [[ -d \"\$base\" && -w \"\$base\" && \"\$(realpath \"\$base\")\" == \"\$base\" && \"\$(findmnt -no FSTYPE -T \"\$base\")\" == fuse.sparknest ]]'" >/dev/null 2>&1; then
    archive="$release_spark_stage_nest_dir/${release_version}-$$.tar.zst"
    partial="$release_spark_stage_nest_dir/.${release_version}-$$.tar.zst.partial-$$"
    printf 'sparknest\t%s\t%s\n' "$archive" "$partial" >"$marker"
    echo "== staging Spark image from $seed_host to SparkNest ($archive) =="
    release_ssh "$seed_host" bash -s -- "$release_spark_stage_nest_dir" "$archive" "$partial" "$SPARK_EXPERT_DOCKER_INFERENCE" <<'STAGE'
set -euo pipefail
stage_dir="$1"
archive="$2"
partial="$3"
image="$4"
mkdir -p "$stage_dir"
created_unsealed=""
cleanup_stage() {
  local rc=$?
  rm -f "$partial" 2>/dev/null || true
  if (( rc != 0 )) && [[ -n "$created_unsealed" ]]; then
    nest rm "$created_unsealed" >/dev/null 2>&1 || rm -f "$created_unsealed" 2>/dev/null || true
  fi
}
trap cleanup_stage EXIT
nest_settle() {
  local i writing
  for ((i = 0; i < 600; i++)); do
    writing="$(nest where --json "$1" | python3 -c 'import json,sys; print(json.load(sys.stdin)["writing"])')"
    [[ "$writing" == 0 ]] && return 0
    sleep 0.5
  done
  echo "sparknest never committed $1" >&2
  return 1
}
docker image save "$image" | zstd -T0 -1 -q >"$partial"
mv -T "$partial" "$archive"
created_unsealed="$archive"
nest_settle "$archive"
nest seal "$archive" >/dev/null
created_unsealed=""
STAGE
  else
    local local_stage_dir="$release_log_root/release-stage"
    python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$release_log_root"
    mkdir -p "$local_stage_dir"
    archive="$local_stage_dir/${release_version}-$$.tar.zst"
    partial="$local_stage_dir/.${release_version}-$$.tar.zst.partial-$$"
    printf 'local\t%s\t%s\n' "$archive" "$partial" >"$marker"
    echo "== SparkNest unavailable on $seed_host; staging Spark image to local NVMe ($archive) =="
    (
      set -o pipefail
      release_ssh "$seed_host" "set -o pipefail; docker image save $spark_image_quoted | zstd -T0 -1 -q" >"$partial"
      mv -T "$partial" "$archive"
    )
  fi
}

build_spark_release() (
echo "== staging native Spark build on $seed_host:$remote_dir =="
printf -v remote_dir_quoted '%q' "$remote_dir"
release_ssh "$seed_host" "mkdir -p $remote_dir_quoted"
release_sync --delete \
  --exclude '.git' \
  --exclude '.venv*/' \
  --exclude '.mypy_cache/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.pyo' \
  --exclude '.cuteafd-cache/' \
  --exclude '.cuteafd-release/' \
  --exclude '.cuteafd-release-image/' \
  --exclude '.cuteafd-wip/' \
  --exclude 'peerswarm.state/' \
  --exclude 'peerswarm/target/' \
  --exclude 'dist/' \
  --exclude 'rust/target/' \
  --exclude 'native/build*/' \
  "$repo_root/" "$seed_host:$remote_dir/"
# The broad staging sync protects excluded paths from deletion. Reconcile the
# pinned source separately so bytecode left by an earlier build cannot survive
# merely because it is now excluded.
release_sync --delete --delete-excluded \
  --exclude '.git' \
  --exclude '.venv*/' \
  --exclude '.mypy_cache/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.pyo' \
  "$repo_root/third_party/sparkinfer/" \
  "$seed_host:$remote_dir/third_party/sparkinfer/"
release_sync --delete --delete-excluded \
  --exclude '.git' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.pyo' \
  "$repo_root/third_party/xgrammar/" \
  "$seed_host:$remote_dir/third_party/xgrammar/"
release_sync --delete --delete-excluded \
  --exclude '.git' \
  --exclude '.venv*/' \
  --exclude '.mypy_cache/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.pyo' \
  "$repo_root/third_party/transformers/" \
  "$seed_host:$remote_dir/third_party/transformers/"
release_sync --delete --delete-excluded \
  --exclude '.git' \
  --exclude '.venv*/' \
  --exclude '.mypy_cache/' \
  --exclude '.pytest_cache/' \
  --exclude '.ruff_cache/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  --exclude '*.pyo' \
  "$repo_root/third_party/tool-eval-bench/" \
  "$seed_host:$remote_dir/third_party/tool-eval-bench/"
verify_remote_source_manifest
release_ssh "$seed_host" "mkdir -p $(printf '%q' "$remote_dir/.cuteafd-release") && cat >$(printf '%q' "$remote_dir/.cuteafd-release/BUILD_IDENTITY.json")" <"$release_build_identity"

# Prepared before the leg below so the quoted heredoc region stays exactly the
# argument transport it is tested as: creating and probing the root is a host-side
# step, not part of what the remote shell receives.
release_prepare_build_root "$seed_host" "$remote_dir"
echo "== building Spark development and inference images natively on $seed_host =="
build_spark_release_leg() {
  local phase="$1"
  timeout --foreground "$export_timeout" ssh "${release_ssh_opts[@]}" "$seed_host" setsid --wait bash -s -- \
  "$remote_dir" "$SPARK_EXPERT_DOCKER_DEV" "$SPARK_EXPERT_DOCKER_INFERENCE" \
  "$engine_commit" "$sparkinfer_commit" "$release_version" \
  "${source_manifest_sha256:-__legacy__}" "$(r="${spark_tp_roles//;/,}"; echo "${r:-__legacy__}")" \
  "${release_build_root:-__legacy__}" \
  "$(f="${CUTEAFD_RELEASE_EXPERT_FAMILIES:-}"; f="${f//;/,}"; echo "${f:-__legacy__}")" \
  "$(f="${bf16_families//;/,}"; echo "${f:-__legacy__}")" \
  "$phase" "$export_container-expert" "${native_build_jobs:-__legacy__}" \
  "$(printf '%q' "${CUTEAFD_KACHE_SPARK:-__legacy__}")" \
  "$(printf '%q' "${CUTEAFD_KACHE_REMOTE:-__legacy__}")" \
  "$(printf '%q' "${CUTEAFD_KACHE_SPARK_CACHE_DIR:-__legacy__}")" "${CUTEAFD_SCCACHE_CUDA:-0}" "${release_dev_image_source:-registry}" "$audio_aot" "${CUTEAFD_BUILD_CACHES:-on}" \
  "$(printf '%s' "$release_scope_exports" | base64 -w0)" "$(release_remote_cache_root)" "${spark_export_memory_spec:-auto}" <<'REMOTE'
set -euo pipefail
remote_dir="$1"
dev_image="$2"
inference_image="$3"
engine_commit="$4"
sparkinfer_commit="$5"
release_version="$6"
# SSH reconstructs a shell command and can omit an empty argument, so every
# optional trailing value is passed as a non-empty sentinel and decoded here.
# Both source_manifest_sha256 and spark_tp_roles are optional: sentinels keep
# the two from shifting into each other's position.
source_manifest_sha256="${7-__legacy__}"
# The role list travels as a comma list so a remote shell cannot split it at a
# semicolon; it is restored to the CMake semicolon list here.
spark_tp_roles="${8-__legacy__}"
# The relocated build root is optional and uses the same sentinel convention.
# It is already created and filesystem-guarded by the caller, on this host.
release_build_root="${9-__legacy__}"
# Extra routed-expert kernel families (FAMILY:ROLE), comma-encoded like the roles.
expert_families="${10-__legacy__}"
[[ "$expert_families" != "__legacy__" ]] || expert_families=
expert_families="${expert_families//,/;}"
# Optional BF16-input siblings travel with a sentinel and the same comma encoding.
bf16_families="${11-__legacy__}"
[[ "$bf16_families" != "__legacy__" ]] || bf16_families=
bf16_families="${bf16_families//,/;}"
[[ "$source_manifest_sha256" != "__legacy__" ]] || source_manifest_sha256=
[[ "$spark_tp_roles" != "__legacy__" ]] || spark_tp_roles=
[[ "$release_build_root" != "__legacy__" ]] || release_build_root=
spark_tp_roles="${spark_tp_roles//,/;}"
release_build_root_args=()
if [[ -n "$release_build_root" ]]; then
  release_build_root_args=(
    -v "$release_build_root:$release_build_root"
    -e "CUTEAFD_RELEASE_BUILD_ROOT=$release_build_root"
  )
fi
release_source_label_args=()
if [[ -n "$source_manifest_sha256" ]]; then
  release_source_label_args+=(
    --label "io.cuteafd.source-manifest.sha256=$source_manifest_sha256"
  )
fi
cd "$remote_dir"
compiler_cache_args=()
export CUTEAFD_BUILD_CACHES="${21:-on}"
eval "$(printf '%s' "${22:?}" | base64 -d)"
release_scope="$CUTEAFD_RELEASE_SCOPE"
release_matrix_sha256="$CUTEAFD_RELEASE_MATRIX_SHA256"
[[ "${15:-__legacy__}" == __legacy__ ]] || export CUTEAFD_KACHE="${15}"
[[ "${17:-__legacy__}" == __legacy__ ]] || export CUTEAFD_KACHE_CACHE_DIR="${17}"
export CUTEAFD_SCCACHE_CUDA="${18:-1}"
source scripts/build/build-caches.sh
# This shell sources no release-common.sh (no cuteafd_cache_root). Pin this host's
# canonical cache root (release_remote_cache_root, expanded from this host's $HOME,
# as the WIP Spark legs do): the staged tree carries its own peerswarm.toml, so a
# repository walk could resolve a root inside the staging tree.
export CUTEAFD_CACHE_ROOT="${23:?}"
cuteafd_build_cache_defaults
phase="${12:?}"
# The audio tower switch reaches the remote leg as its own argument (ON/OFF).
audio_aot="${20:-ON}"
export_container="${13:?}"
native_build_jobs="${14-__legacy__}"
[[ "$native_build_jobs" != "__legacy__" ]] || native_build_jobs=
native_build_env_args=()
[[ -z "$native_build_jobs" ]] || native_build_env_args=(-e "CMAKE_BUILD_PARALLEL_LEVEL=$native_build_jobs")
# release-spark-process-group:start
# Each SSH phase has its own session. A separate cancellation SSH can stop its
# docker clients/children even when closing the original SSH did not deliver HUP.
process_dir="$remote_dir/.cuteafd-release"
process_file="$process_dir/$export_container.pid"
cancel_file="$process_dir/$export_container.cancel"
mkdir -p "$process_dir"
[[ ! -e "$cancel_file" ]] || exit 143
printf '%s\n' "$$" >"$process_file"
cleanup_spark_phase() {
  trap '' HUP INT TERM
  kill -TERM -- "-$$" 2>/dev/null || true
  docker rm -f "$export_container" >/dev/null 2>&1 || true
  rm -f "$process_file"
}
trap cleanup_spark_phase EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
[[ ! -e "$cancel_file" ]] || exit 143
# release-spark-process-group:end
dev_manifest="$process_dir/$export_container.dev-image.json"
if [[ "$phase" == dev ]]; then
python3 scripts/build/verify-sparkinfer-source.py \
  --source third_party/sparkinfer \
  --lock third_party/sparkinfer.lock.json \
  --require-no-python-cache
python3 scripts/build/verify-transformers-source.py \
  --source third_party/transformers \
  --lock third_party/transformers.lock.json
python3 scripts/build/verify-tool-eval-source.py \
  --source third_party/tool-eval-bench \
  --lock third_party/tool-eval-bench.lock.json \
  --require-no-python-cache
python3 scripts/build/select-dev-image.py select \
  --source "$remote_dir" --arch arm64 \
  --engine-commit "$engine_commit" --mode "${19:-registry}" --output "$dev_manifest"
else
dev_image="$(python3 scripts/build/select-dev-image.py image --manifest "$dev_manifest")"
fi
if [[ "$phase" == export ]]; then
echo "== Spark AOT export on $(hostname) at $(date -Is): CPU-only, no hardware lock =="
mkdir -p .cuteafd-release-image
# This host's invoking user, not root: the container writes a Cargo target dir
# and staging into bind-mounted host paths (see the coordinator note in build.sh).
# A --user UID has no passwd entry here, so the identity and the cache roots are
# passed explicitly; the artifact compiler creates them before Cargo runs.
container_home=/tmp/cuteafd-home
[[ -z "$release_build_root" ]] || container_home="$release_build_root/container-home"
spark_export_memory_spec="${24-__legacy__}"
spark_mem_docker_args=()
if [[ "$spark_export_memory_spec" != "__legacy__" ]]; then
  mapfile -t spark_mem_docker_args < <(python3 scripts/build/spark-export-memory.py docker-args --spec "$spark_export_memory_spec")
fi
cache_plan="$(cuteafd_build_cache_docker_args "${release_build_root:-$CUTEAFD_CACHE_ROOT/builds/release-cache-fallback}" "$container_home" "$(python3 scripts/build/dev-toolchain.py)" prepare aarch64 --spark-wip)" || exit 2
mapfile -t compiler_cache_args <<<"$cache_plan"
mapfile -t export_cache_args < <(cuteafd_export_cache_docker_args "$dev_image" /output/EXPORT_CACHE_STATS.jsonl)
spark_export_status=0
docker run --rm --name "$export_container" \
  "${compiler_cache_args[@]}" \
  "${export_cache_args[@]}" \
  ${spark_mem_docker_args[@]+"${spark_mem_docker_args[@]}"} \
  --user "$(id -u):$(id -g)" \
  -e "HOME=$container_home" \
  -e "USER=$(id -un)" \
  -e "LOGNAME=$(id -un)" \
  -e "TORCHINDUCTOR_CACHE_DIR=$container_home/torchinductor" \
  -e "CARGO_HOME=$container_home/cargo" \
  -e "CUDA_VISIBLE_DEVICES=" \
  -e "NVIDIA_VISIBLE_DEVICES=void" \
  --ipc=host \
  --ulimit memlock=-1:-1 \
  -e "CUTEAFD_RELEASE_SPARK_TP_ROLES=$spark_tp_roles" \
  -e "CUTEAFD_RELEASE_EXPERT_FAMILIES=$expert_families" \
  -e "CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS=${CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS:-}" \
  -e "CUTEAFD_RELEASE_FP8_MOE_BF16_FAMILIES=$bf16_families" \
  -e "CUTEAFD_RELEASE_AUDIO_AOT=$audio_aot" \
  -e "CUTEAFD_RELEASE_VISION_ATTENTION_AOT=${CUTEAFD_RELEASE_VISION_ATTENTION_AOT:-ON}" \
  -e "CUTEAFD_RELEASE_FITQ2_VISION_AOT=${CUTEAFD_RELEASE_FITQ2_VISION_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_ERGO_AOT=${CUTEAFD_RELEASE_ERGO_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_QWEN4_MOE_AOT=${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_NEMOCHONK_AOT=${CUTEAFD_RELEASE_NEMOCHONK_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_MUSE_GLIMMER_AOT=${CUTEAFD_RELEASE_MUSE_GLIMMER_AOT:-OFF}" \
  -e "CUTEAFD_RELEASE_FITQ_RAGGED=${CUTEAFD_RELEASE_FITQ_RAGGED:-}" \
  ${native_build_env_args[@]+"${native_build_env_args[@]}"} \
  ${release_build_root_args[@]+"${release_build_root_args[@]}"} \
  -v "$remote_dir:/source:ro" \
  -v "$remote_dir/.cuteafd-release-image:/output" \
  "$dev_image" \
  /source/scripts/build/build-release-artifacts.sh /source expert 121 /output ||
  spark_export_status=$?
(( spark_export_status == 0 )) ||
  { echo "$(hostname): the Spark AOT export failed (exit $spark_export_status) at $(date -Is)" >&2; exit "$spark_export_status"; }
fi
if [[ "$phase" == image ]]; then
python3 scripts/build/select-dev-image.py labels --manifest "$dev_manifest" >"$dev_manifest.labels"
mapfile -t release_dev_reuse_label_args <"$dev_manifest.labels"
# Every rank of every cluster size names its own copy of the expert libraries.
# One COPY keeps hard links, so the image stores each library once.
python3 scripts/lib/link_identical_files.py .cuteafd-release-image/exl3 .cuteafd-release-image/fp8
DOCKER_BUILDKIT=1 docker build \
  "${release_source_label_args[@]}" \
  "${release_dev_reuse_label_args[@]}" \
  --label "io.cuteafd.release.scope=$release_scope" \
  --label "io.cuteafd.release.matrix.sha256=$release_matrix_sha256" \
  --build-arg CUTEAFD_ROLE=expert \
  --build-arg CUDA_ARCH=121 \
  --build-arg CUTEAFD_ENGINE_COMMIT="$engine_commit" \
  --build-arg CUTEAFD_SPARKINFER_COMMIT="$sparkinfer_commit" \
  --build-arg CUTEAFD_RELEASE_VERSION="$release_version" \
  --build-arg CUTEAFD_SPARK_TP_ROLES="$spark_tp_roles" \
  -f docker/Dockerfile.release \
  -t "$inference_image" .
fi
REMOTE
}
if (( seed_serves == 1 )); then
  : >"$release_leg_log_dir/spark-seed-has-pending-tag"
fi
build_spark_release_leg dev
build_spark_release_leg export
if [[ "${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" == ON ]]; then
  release_sync "$seed_host:$remote_dir/.cuteafd-release-image/qwen4moe/roles/spark/role-receipt.json" \
    "$release_leg_log_dir/qwen4moe-spark-role-receipt.json"
fi
build_spark_release_leg image
verify_remote_source_manifest
# Finish every operation that reads from $seed_host while $seed_host is still held
# (the parent drops $seed_host right after reaping this subshell cleanly).
echo "== checking Spark image inventory on $seed_host =="
release_check_image_inventory_spark "$seed_host"
mkdir -p "$repo_root/dist/spark-expert"
find "$repo_root/dist/spark-expert" -mindepth 1 -delete
release_ssh "$seed_host" bash -s -- \
  "$SPARK_EXPERT_DOCKER_INFERENCE" "$remote_dir/dist/spark-expert" <<'REMOTE'
set -euo pipefail
image="$1"
destination="$2"
mkdir -p "$destination"
find "$destination" -mindepth 1 -delete
container="$(docker create "$image")"
trap 'docker rm -f "$container" >/dev/null 2>&1 || true' EXIT
docker cp "$container:/opt/cuteafd/bin/cuteafd" "$destination/cuteafd"
docker cp "$container:/opt/cuteafd/lib/libcuteafd_native.so" "$destination/libcuteafd_native.so"
docker cp "$container:/opt/cuteafd/lib/libcuteafd_kernels.so" "$destination/libcuteafd_kernels.so"
docker cp "$container:/opt/cuteafd/lib/exl3" "$destination/exl3"
docker cp "$container:/opt/cuteafd/lib/fp8" "$destination/fp8"
docker cp "$container:/opt/cuteafd/share/V41_EXPERT_AOT.json" "$destination/V41_EXPERT_AOT.json"
docker cp "$container:/opt/cuteafd/share/V41_EXPERT_WORKSPACES" "$destination/V41_EXPERT_WORKSPACES"
docker cp "$container:/opt/cuteafd/share/V41_EXPERT_TP_AOT.json" "$destination/V41_EXPERT_TP_AOT.json"
docker cp "$container:/opt/cuteafd/share/V41_FP8_AOT.json" "$destination/V41_FP8_AOT.json"
docker cp \
  "$container:/opt/cuteafd/share/THIRD_PARTY_NOTICES.md" \
  "$destination/THIRD_PARTY_NOTICES.md"
docker cp \
  "$container:/opt/cuteafd/share/SPARKINFER_PROVENANCE.json" \
  "$destination/SPARKINFER_PROVENANCE.json"
docker cp \
  "$container:/opt/cuteafd/share/licenses/sparkinfer/LICENSE" \
  "$destination/SPARKINFER_LICENSE"
docker cp \
  "$container:/opt/cuteafd/share/SPARKINFER_SHA256SUMS" \
  "$destination/SPARKINFER_SHA256SUMS"
docker cp \
  "$container:/opt/cuteafd/share/XGRAMMAR_PROVENANCE.json" \
  "$destination/XGRAMMAR_PROVENANCE.json"
docker cp \
  "$container:/opt/cuteafd/share/licenses/xgrammar/LICENSE" \
  "$destination/XGRAMMAR_LICENSE"
docker cp \
  "$container:/opt/cuteafd/share/XGRAMMAR_SHA256SUMS" \
  "$destination/XGRAMMAR_SHA256SUMS"
docker rm "$container" >/dev/null
trap - EXIT
REMOTE
release_sync --delete -H \
  "$seed_host:$remote_dir/dist/spark-expert/" \
  "$repo_root/dist/spark-expert/"
python3 "$repo_root/scripts/lib/link_identical_files.py" --check \
  "$repo_root/dist/spark-expert/exl3" "$repo_root/dist/spark-expert/fp8"
release_sync "$seed_host:$remote_dir/.cuteafd-release/$export_container-expert.dev-image.json" \
  "$release_leg_log_dir/spark-dev-image.json"
rm -f "$repo_root/dist/EXPORT_CACHE_STATS.spark.jsonl"
if ! release_sync "$seed_host:$remote_dir/.cuteafd-release-image/EXPORT_CACHE_STATS.jsonl" \
  "$repo_root/dist/EXPORT_CACHE_STATS.spark.jsonl"; then
  rm -f "$repo_root/dist/EXPORT_CACHE_STATS.spark.jsonl"
  echo "WARNING: Spark export cache receipt unavailable" >&2
fi
release_verify_spark_image_on_host "$seed_host"
release_stage_spark_image_from_seed
if (( seed_serves == 0 )); then
  echo "== removing pending Spark image tag on build-only seed $seed_host =="
  release_ssh "$seed_host" "docker image rm '$SPARK_EXPERT_DOCKER_INFERENCE' >/dev/null 2>&1 || true"
fi
)

# release-build-cancellation:start
release_cancel_coordinator_build() {
  # Also clean from the supervisor, outside the killed group: a worker trap may
  # itself have been terminated or a Docker client may have hung during cleanup.
  timeout -k 2 20 docker rm -f "$export_container-coordinator" >/dev/null 2>&1 || true
}

release_cancel_remote_build() {
  # Fail-closed lease ownership verification before any remote cancellation SSH.
  if ! release_verify_seed_lease_held; then
    echo "WARNING: refusing remote cancellation on ${seed_host:-<unset>}: ticket #${release_build_ticket_seq:-?} no longer owns full lease" >&2
    return 1
  fi
  [[ -n "${remote_dir:-}" ]] || return 0
  # A new bounded SSH owns cancellation; killing an SSH client alone is not a
  # reliable remote process/container cleanup. Only this build's names are used.
  timeout -k 2 30 ssh "${release_ssh_opts[@]}" -o ConnectTimeout=5 "$seed_host" bash -s -- \
    "$remote_dir" "$export_container-expert" <<'CANCEL'
set -euo pipefail
process_dir="$1/.cuteafd-release"
container="$2"
mkdir -p "$process_dir"
# Close the race with a phase whose SSH arrived just as cancellation began.
: >"$process_dir/$container.cancel"
pid=""
[[ ! -f "$process_dir/$container.pid" ]] || read -r pid <"$process_dir/$container.pid" || true
if [[ "$pid" =~ ^[1-9][0-9]*$ && -r "/proc/$pid/cmdline" ]] &&
   grep -zFq -- "$container" "/proc/$pid/cmdline"; then
  kill -TERM -- "-$pid" 2>/dev/null || true
  for ((i=0; i<5; i++)); do
    kill -0 -- "-$pid" 2>/dev/null || break
    sleep 1
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
fi
docker rm -f "$container" >/dev/null 2>&1 || true
rm -f "$process_dir/$container.pid"
CANCEL
}
# release-build-cancellation:end

# release-build-supervision:start
source "$repo_root/scripts/lib/build-supervision.sh"
release_on_supervise_tick() {
  if (( export_mem_lease_active == 1 && export_mem_drop_deferred == 0 )) &&
     [[ -f "$release_leg_log_dir/coord-export.done" ]]; then
    release_drop_locks --container "$export_container-coordinator" -- export-mem ||
      export_mem_drop_deferred=1
  fi
}

release_on_supervise_complete() {
  local leg="$1" status="$2"
  (( status == 0 )) || return 0
  if [[ "$leg" == coord ]]; then
    if (( export_mem_lease_active == 1 && export_mem_drop_deferred == 0 )); then
      release_drop_locks --container "$export_container-coordinator" -- export-mem ||
        export_mem_drop_deferred=1
    fi
  elif [[ "$leg" == spark ]]; then
    release_load_staged_archive_marker
    if [[ -f "$release_leg_log_dir/spark-seed-has-pending-tag" ]]; then
      release_record_touched_host "$seed_host"
    fi
    if (( seed_lease_active == 1 )); then
      release_drop_locks --container "$export_container-expert" -- "$seed_host" || true
    fi
  fi
}

release_build_legs() {
  echo "== $release_leg_plan =="
  BUILD_SUPERVISE_ON_TICK=release_on_supervise_tick \
  BUILD_SUPERVISE_ON_COMPLETE=release_on_supervise_complete \
  build_supervise 'release build' "$release_leg_log_dir" "$release_sequential" \
    coord build_coordinator_release release_cancel_coordinator_build coordinator.log \
    spark build_spark_release release_cancel_remote_build spark.log
}
# release-build-supervision:end

release_build_legs
# Qwen4 MoE FP8 experts on a Spark need the Spark's role receipt in the coordinator's kit.
if [[ "${CUTEAFD_RELEASE_QWEN4_MOE_AOT:-OFF}" == ON ]]; then
  python3 "$repo_root/scripts/build/package-qwen4moe-program-kit.py" attach-spark \
    --kit "$artifact_dir/qwen4moe" \
    --spark-receipt "$release_leg_log_dir/qwen4moe-spark-role-receipt.json"
  python3 "$repo_root/scripts/build/package-qwen4moe-program-kit.py" verify \
    --role coordinator \
    --manifest "$artifact_dir/PROGRAMS.json" \
    --native-lib "$artifact_dir/libcuteafd_native.so" \
    --sparkinfer-lock "$repo_root/third_party/sparkinfer.lock.json" \
    --kit "$artifact_dir/qwen4moe" \
    --require-spark
  build_coordinator_image
fi

echo "== exporting release binaries =="
mkdir -p "$repo_root/dist/coordinator" "$repo_root/dist/spark-expert"
find "$repo_root/dist/coordinator" -mindepth 1 -delete
echo "== checking selected release matrix against coordinator image inventory =="
release_check_image_inventory_coordinator

coordinator_container="$(docker create "$COORDINATOR_DOCKER_INFERENCE")"

docker cp "$coordinator_container:/opt/cuteafd/bin/cuteafd" "$repo_root/dist/coordinator/cuteafd"
docker cp "$coordinator_container:/opt/cuteafd/lib/libcuteafd_native.so" "$repo_root/dist/coordinator/libcuteafd_native.so"
docker cp "$coordinator_container:/opt/cuteafd/lib/libcuteafd_kernels.so" "$repo_root/dist/coordinator/libcuteafd_kernels.so"
# Host-ISA variants (scripts/build/host-isa.sh): dist/coordinator/x86-64-v4/{cuteafd,libcuteafd_native.so}.
# Both variants share the single baseline dist/coordinator/libcuteafd_kernels.so.
for host_isa in x86-64-v4; do
  mkdir -p "$repo_root/dist/coordinator/$host_isa"
  docker cp "$coordinator_container:/opt/cuteafd/bin/$host_isa/cuteafd" "$repo_root/dist/coordinator/$host_isa/cuteafd"
  docker cp "$coordinator_container:/opt/cuteafd/lib/$host_isa/libcuteafd_native.so" "$repo_root/dist/coordinator/$host_isa/libcuteafd_native.so"
done
docker cp "$coordinator_container:/opt/cuteafd/lib/exl3" "$repo_root/dist/coordinator/exl3"
docker cp "$coordinator_container:/opt/cuteafd/lib/fp8" "$repo_root/dist/coordinator/fp8"
dist_unions=()
docker cp "$coordinator_container:/opt/cuteafd/share/V41_EXPERT_AOT.json" "$repo_root/dist/coordinator/V41_EXPERT_AOT.json"
docker cp "$coordinator_container:/opt/cuteafd/share/V41_EXPERT_WORKSPACES" "$repo_root/dist/coordinator/V41_EXPERT_WORKSPACES"
docker cp "$coordinator_container:/opt/cuteafd/share/V41_EXPERT_TP_AOT.json" "$repo_root/dist/coordinator/V41_EXPERT_TP_AOT.json"
docker cp "$coordinator_container:/opt/cuteafd/share/V41_FP8_AOT.json" "$repo_root/dist/coordinator/V41_FP8_AOT.json"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/THIRD_PARTY_NOTICES.md" \
  "$repo_root/dist/coordinator/THIRD_PARTY_NOTICES.md"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/SPARKINFER_PROVENANCE.json" \
  "$repo_root/dist/coordinator/SPARKINFER_PROVENANCE.json"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/licenses/sparkinfer/LICENSE" \
  "$repo_root/dist/coordinator/SPARKINFER_LICENSE"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/SPARKINFER_SHA256SUMS" \
  "$repo_root/dist/coordinator/SPARKINFER_SHA256SUMS"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/XGRAMMAR_PROVENANCE.json" \
  "$repo_root/dist/coordinator/XGRAMMAR_PROVENANCE.json"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/licenses/xgrammar/LICENSE" \
  "$repo_root/dist/coordinator/XGRAMMAR_LICENSE"
docker cp \
  "$coordinator_container:/opt/cuteafd/share/XGRAMMAR_SHA256SUMS" \
  "$repo_root/dist/coordinator/XGRAMMAR_SHA256SUMS"
docker rm "$coordinator_container" >/dev/null
coordinator_container=""

dist_source_manifest=()
python3 "$repo_root/scripts/build/select-dev-image.py" merge \
  --coordinator "$release_dev_reuse_manifest" --spark "$release_leg_log_dir/spark-dev-image.json" \
  --output "$repo_root/dist/DEV_IMAGE_REUSE.json"
dist_source_manifest+=(DEV_IMAGE_REUSE.json)
# Receipts are informational: never retain a stale prior build's coordinator stats.
rm -f "$repo_root/dist/EXPORT_CACHE_STATS.coordinator.jsonl"
if install -m 0644 "$artifact_dir/EXPORT_CACHE_STATS.jsonl" "$repo_root/dist/EXPORT_CACHE_STATS.coordinator.jsonl"; then
  dist_source_manifest+=(EXPORT_CACHE_STATS.coordinator.jsonl)
else
  echo "WARNING: coordinator export cache receipt unavailable" >&2
fi
if [[ -f "$repo_root/dist/EXPORT_CACHE_STATS.spark.jsonl" ]]; then
  dist_source_manifest+=(EXPORT_CACHE_STATS.spark.jsonl)
fi
if [[ -n "$source_manifest" ]]; then
  install -m 0644 "$source_manifest" "$repo_root/dist/SOURCE_SHA256SUMS"
  dist_source_manifest+=(SOURCE_SHA256SUMS)
fi
for role in coordinator spark-expert; do
  python3 "$repo_root/scripts/build/sparkinfer-release-provenance.py" \
    --source "$repo_root/third_party/sparkinfer" \
    --lock "$repo_root/third_party/sparkinfer.lock.json" \
    --license "$repo_root/dist/$role/SPARKINFER_LICENSE" \
    --notices "$repo_root/dist/$role/THIRD_PARTY_NOTICES.md" \
    --verify "$repo_root/dist/$role/SPARKINFER_PROVENANCE.json"
  (
    # A scope with no EXL3 family ships an empty exl3/ (see build-release-artifacts.sh).
    if compgen -G "$repo_root/dist/$role/exl3/*" >/dev/null; then
      python3 "$repo_root/python/tools/aot/package_exl3_aot.py" verify --package "$repo_root/dist/$role/exl3" --sparkinfer-revision "$sparkinfer_commit"
    fi
    cd "$repo_root/dist/$role"
    sha256sum -c SPARKINFER_SHA256SUMS
    sha256sum -c XGRAMMAR_SHA256SUMS
  )
done
# EXL3 manifests live either flat in the exl3 root (legacy single family) or
# nested per decoder-tier family (multi-family release images). Collect whichever
# layout the build produced so the checksum list never names a missing path.
dist_exl3_manifests=()
for role in coordinator spark-expert; do
  if [[ -f "$repo_root/dist/$role/exl3/manifest.json" ]]; then
    dist_exl3_manifests+=("$role/exl3/manifest.json")
  else
    for manifest in "$repo_root/dist/$role"/exl3/exl3-*/manifest.json; do
      [[ -f "$manifest" ]] || continue
      dist_exl3_manifests+=("${manifest#"$repo_root/dist/"}")
    done
  fi
done
(
  cd "$repo_root/dist"
  sha256sum \
    coordinator/cuteafd coordinator/libcuteafd_native.so coordinator/libcuteafd_kernels.so coordinator/x86-64-v4/cuteafd coordinator/x86-64-v4/libcuteafd_native.so coordinator/V41_EXPERT_AOT.json coordinator/V41_EXPERT_TP_AOT.json coordinator/V41_FP8_AOT.json \
    coordinator/THIRD_PARTY_NOTICES.md \
    coordinator/SPARKINFER_PROVENANCE.json \
    coordinator/SPARKINFER_LICENSE \
    coordinator/SPARKINFER_SHA256SUMS \
    coordinator/XGRAMMAR_PROVENANCE.json \
    coordinator/XGRAMMAR_LICENSE \
    coordinator/XGRAMMAR_SHA256SUMS \
    spark-expert/cuteafd spark-expert/libcuteafd_native.so spark-expert/libcuteafd_kernels.so spark-expert/V41_EXPERT_AOT.json spark-expert/V41_EXPERT_TP_AOT.json spark-expert/V41_FP8_AOT.json \
    spark-expert/THIRD_PARTY_NOTICES.md \
    spark-expert/SPARKINFER_PROVENANCE.json \
    spark-expert/SPARKINFER_LICENSE \
    spark-expert/SPARKINFER_SHA256SUMS \
    spark-expert/XGRAMMAR_PROVENANCE.json \
    spark-expert/XGRAMMAR_LICENSE \
    spark-expert/XGRAMMAR_SHA256SUMS \
    $(find coordinator/V41_EXPERT_WORKSPACES spark-expert/V41_EXPERT_WORKSPACES -type f | LC_ALL=C sort) \
    "${dist_exl3_manifests[@]}" \
    "${dist_source_manifest[@]}" >SHA256SUMS
  if (( ${#dist_unions[@]} )); then
    sha256sum "${dist_unions[@]}" >>SHA256SUMS
  fi
  sha256sum -c SHA256SUMS
)
verify_local_source_manifest

coordinator_revision="$(
  docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' \
    "$COORDINATOR_DOCKER_INFERENCE"
)"
[[ "$coordinator_revision" == "$engine_commit" ]] || release_die "coordinator image revision mismatch"
coordinator_version="$(
  docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.version"}}' \
    "$COORDINATOR_DOCKER_INFERENCE"
)"
[[ "$coordinator_version" == "$release_version" ]] || release_die "coordinator image version mismatch"
coordinator_sparkinfer_revision="$(
  docker image inspect -f '{{index .Config.Labels "io.cuteafd.sparkinfer.revision"}}' \
    "$COORDINATOR_DOCKER_INFERENCE"
)"
[[ "$coordinator_sparkinfer_revision" == "$sparkinfer_commit" ]] ||
  release_die "coordinator image SparkInfer revision mismatch"
if [[ -n "$source_manifest_sha256" ]]; then
  coordinator_source_manifest="$(
    docker image inspect -f '{{index .Config.Labels "io.cuteafd.source-manifest.sha256"}}' \
      "$COORDINATOR_DOCKER_INFERENCE"
  )"
  [[ "$coordinator_source_manifest" == "$source_manifest_sha256" ]] ||
    release_die "coordinator image source manifest mismatch"
fi

# Phase 4 complete: drop any still-held seed/export-mem/build locks so ONLY
# release-build remains held across Phase 5 per-host distribution & promotion.
# Option Z (#876 handoff-credit) refusals retry with bounded backoff before failing.
release_drop_remaining_before_phase5() {
  local deadline=$((SECONDS + ${release_drop_retry_seconds:-120}))
  local attempt=0 sleep_secs=0 remaining_secs=0 saw_option_z=0 saw_other_refusal=0
  local -a remaining_local=()
  while :; do
    saw_option_z=0
    saw_other_refusal=0
    if (( seed_lease_active == 1 )); then
      if ! release_drop_locks --container "$export_container-expert" -- "$seed_host"; then
        if [[ "${release_drop_last_reason:-}" == option_z ]]; then
          saw_option_z=1
        else
          saw_other_refusal=1
        fi
      fi
    fi
    remaining_local=()
    (( build_lease_active == 0 )) || remaining_local+=(build)
    (( export_mem_lease_active == 0 )) || remaining_local+=(export-mem)
    if (( ${#remaining_local[@]} > 0 )); then
      if (( export_mem_lease_active == 1 )); then
        if ! release_drop_locks --container "$export_container-coordinator" -- "${remaining_local[@]}"; then
          if [[ "${release_drop_last_reason:-}" == option_z ]]; then
            saw_option_z=1
          else
            saw_other_refusal=1
          fi
        fi
      else
        if ! release_drop_locks -- "${remaining_local[@]}"; then
          if [[ "${release_drop_last_reason:-}" == option_z ]]; then
            saw_option_z=1
          else
            saw_other_refusal=1
          fi
        fi
      fi
    fi
    if (( seed_lease_active == 0 && build_lease_active == 0 && export_mem_lease_active == 0 )); then
      return 0
    fi
    if (( saw_option_z == 0 || saw_other_refusal == 1 || SECONDS >= deadline )); then
      break
    fi
    attempt=$((attempt + 1))
    remaining_secs=$((deadline - SECONDS))
    sleep_secs="${release_drop_retry_interval:-2}"
    (( sleep_secs <= remaining_secs )) || sleep_secs=$remaining_secs
    echo "== retrying pre-Phase-5 release after Option Z refusal (attempt $attempt, sleeping ${sleep_secs}s; ${remaining_secs}s remaining) ==" >&2
    sleep "$sleep_secs"
  done
  release_die "cannot enter Phase 5 per-host Spark distribution while non-release-build lock(s) remain held on ticket #${release_build_ticket_seq:-?} (seed=$seed_lease_active build=$build_lease_active export-mem=$export_mem_lease_active last_reason=${release_drop_last_reason:-unknown})"
}
release_drop_remaining_before_phase5

release_write_host_op_script() {
  release_host_op_script="$release_leg_log_dir/spark-host-op.sh"
  cat >"$release_host_op_script" <<'HOSTOP'
#!/usr/bin/env bash
set -euo pipefail
op="$1"
host="$2"
repo_root="$3"
pending_image="$4"
complete_image="$5"
engine_commit="$6"
release_version="$7"
sparkinfer_commit="$8"
source_manifest_sha256="$9"
spark_tp_roles="${10}"
staged_mode="${11}"
staged_archive="${12}"
source "$repo_root/scripts/lib/release-common.sh"
release_configure_ssh_transport

verify_host_labels() {
  local revision spark_version spark_sparkinfer_revision spark_source_manifest spark_role_label
  revision="$(
    release_ssh "$host" \
      "docker image inspect -f '{{index .Config.Labels \"org.opencontainers.image.revision\"}}' '$pending_image'"
  )"
  [[ "$revision" == "$engine_commit" ]] || { echo "$host Spark image revision mismatch: $revision" >&2; return 1; }
  spark_version="$(
    release_ssh "$host" \
      "docker image inspect -f '{{index .Config.Labels \"org.opencontainers.image.version\"}}' '$pending_image'"
  )"
  [[ "$spark_version" == "$release_version" ]] || { echo "$host Spark image version mismatch: $spark_version" >&2; return 1; }
  spark_sparkinfer_revision="$(
    release_ssh "$host" \
      "docker image inspect -f '{{index .Config.Labels \"io.cuteafd.sparkinfer.revision\"}}' '$pending_image'"
  )"
  [[ "$spark_sparkinfer_revision" == "$sparkinfer_commit" ]] || { echo "$host Spark image SparkInfer revision mismatch: $spark_sparkinfer_revision" >&2; return 1; }
  if [[ -n "$source_manifest_sha256" ]]; then
    spark_source_manifest="$(
      release_ssh "$host" \
        "docker image inspect -f '{{index .Config.Labels \"io.cuteafd.source-manifest.sha256\"}}' '$pending_image'"
    )"
    [[ "$spark_source_manifest" == "$source_manifest_sha256" ]] || { echo "$host Spark image source manifest mismatch: $spark_source_manifest" >&2; return 1; }
  fi
  spark_role_label="$(
    release_ssh "$host" \
      "docker image inspect -f '{{or (index .Config.Labels \"io.cuteafd.spark_tp_roles\") (index .Config.Labels \"io.cuteafd.v41.spark_tp_roles\")}}' '$pending_image'"
  )"
  [[ "$spark_role_label" != "<no value>" ]] || spark_role_label=
  [[ "$(release_spark_tp_roles_canonical "$spark_role_label" "io.cuteafd.spark_tp_roles")" == "$spark_tp_roles" ]] || {
    echo "$host Spark image advertises expert roles '$spark_role_label', expected exactly '$spark_tp_roles'" >&2
    return 1
  }
}

cleanup_pending_on_failure() {
  timeout -k 2 30 ssh "${release_ssh_opts[@]}" "$host" docker image rm "$pending_image" >/dev/null 2>&1 || true
}

case "$op" in
  load)
    trap 'rc=$?; (( rc == 0 )) || cleanup_pending_on_failure; exit "$rc"' EXIT
    release_ssh "$host" "docker image rm --force '$pending_image' >/dev/null 2>&1 || true"
    if [[ "$staged_mode" == sparknest ]]; then
      load_rc=0
      release_ssh "$host" bash -s -- "$staged_archive" <<'LOAD' || load_rc=$?
set -euo pipefail
archive="$1"
if ! timeout -k 1 3 bash -ec 'base=/mnt/sparknest/build-cache; [[ -d "$base" && "$(findmnt -no FSTYPE -T "$base")" == fuse.sparknest && -f "$1" ]]' bash "$archive" >/dev/null 2>&1; then
  exit 42
fi
zstd -d -c "$archive" | docker image load
LOAD
      if (( load_rc == 42 )); then
        (
          set -o pipefail
          zstd -d -c "$staged_archive" | release_ssh "$host" "docker image load"
        )
      elif (( load_rc != 0 )); then
        exit "$load_rc"
      fi
    else
      (
        set -o pipefail
        zstd -d -c "$staged_archive" | release_ssh "$host" "docker image load"
      )
    fi
    verify_host_labels
    trap - EXIT
    ;;
  promote)
    release_ssh "$host" "docker tag '$pending_image' '$complete_image' && { docker image rm '$pending_image' >/dev/null 2>&1 || true; }"
    ;;
  *)
    echo "unknown spark-host-op: $op" >&2
    exit 2
    ;;
esac
HOSTOP
  chmod 0755 "$release_host_op_script"
}

release_phase5_report_state() {
  local op="$1" timed_out="$2" failed_host="$3" status="$4"
  shift 4
  local -a completed=() remaining=()
  local in_rem=0 tok
  for tok in "$@"; do
    if [[ "$tok" == "--" ]]; then
      in_rem=1
    elif (( in_rem == 0 )); then
      completed+=("$tok")
    else
      remaining+=("$tok")
    fi
  done
  local completed_csv="<none>" remaining_csv="<none>"
  (( ${#completed[@]} == 0 )) || completed_csv="$(IFS=,; echo "${completed[*]}")"
  (( ${#remaining[@]} == 0 )) || remaining_csv="$(IFS=,; echo "${remaining[*]}")"

  if [[ "$op" == promote ]]; then
    {
      echo "== Phase 5 promotion stopped on $failed_host (exit $status) =="
      echo "  ALREADY promoted Spark host(s): $completed_csv"
      echo "  Remaining Spark host(s) still on old tag: $remaining_csv"
      echo "  Coordinator (raptor) tag has NOT been moved yet (still pending: ${COORDINATOR_DOCKER_INFERENCE:-<unset>}; target: ${complete_coordinator_image:-<unset>})."
    } >&2
  fi
  if (( timed_out == 1 )); then
    {
      echo "== Phase 5 $op timed out waiting for Spark lock on $failed_host (exit 75); preserving pending artifacts =="
      if [[ -n "${release_staged_archive:-}" ]]; then
        echo "  retained staged archive: $release_staged_archive (mode=${release_staged_mode:-unknown}, marker=${release_leg_log_dir:-<unset>}/spark-staged-archive.path)"
      else
        echo "  retained staged archive: <none or already deleted after load>"
      fi
      echo "  retained pending coordinator image: ${COORDINATOR_DOCKER_INFERENCE:-<unset>} (target: ${complete_coordinator_image:-<unset>})"
      echo "  retained pending Spark image: ${SPARK_EXPERT_DOCKER_INFERENCE:-<unset>} (target: ${complete_spark_image:-<unset>})"
      echo "  completed $op host(s): $completed_csv"
      echo "  remaining $op host(s): $remaining_csv"
      echo "  continue manually once Spark host(s) are free:"
      echo "  WARNING: continuing manually no longer holds release-build; start no other release build until this is done."
      if [[ "$op" == load ]]; then
        echo "    1. For each remaining host in [$remaining_csv] (resolve full locks including dual-use companions):"
        echo "       peerswarm resource exec --locks <host_locks> --exclusive -- bash ${release_host_op_script:-spark-host-op.sh} load <host> $repo_root $SPARK_EXPERT_DOCKER_INFERENCE $complete_spark_image $engine_commit $release_version $sparkinfer_commit '${source_manifest_sha256:-}' '${spark_tp_roles:-}' '${release_staged_mode:-}' '${release_staged_archive:-}'"
        echo "    2. Promote ALL Spark hosts under full exclusive member+companion locks:"
        echo "       peerswarm resource exec --locks <host_locks> --exclusive -- bash ${release_host_op_script:-spark-host-op.sh} promote <host> $repo_root $SPARK_EXPERT_DOCKER_INFERENCE $complete_spark_image $engine_commit $release_version $sparkinfer_commit '${source_manifest_sha256:-}' '${spark_tp_roles:-}' '${release_staged_mode:-}' '${release_staged_archive:-}'"
        echo "    3. Move coordinator tag LAST: docker tag '${COORDINATOR_DOCKER_INFERENCE:-<pending>}' '${complete_coordinator_image:-<target>}'"
        if [[ "${release_staged_mode:-}" == sparknest ]]; then
          echo "    4. Delete staged archive after final load verifies: { nest rm '${release_staged_archive:-<archive>}' || rm -f '${release_staged_archive:-<archive>}'; } && rm -f '${release_leg_log_dir:-<log_dir>}/spark-staged-archive.path'"
        else
          echo "    4. Delete staged archive after final load verifies: rm -f '${release_staged_archive:-<archive>}' '${release_leg_log_dir:-<log_dir>}/spark-staged-archive.path'"
        fi
      else
        echo "    1. For each remaining host in [$remaining_csv] (resolve full locks including dual-use companions):"
        echo "       peerswarm resource exec --locks <host_locks> --exclusive -- bash ${release_host_op_script:-spark-host-op.sh} promote <host> $repo_root $SPARK_EXPERT_DOCKER_INFERENCE $complete_spark_image $engine_commit $release_version $sparkinfer_commit '${source_manifest_sha256:-}' '${spark_tp_roles:-}' '${release_staged_mode:-}' '${release_staged_archive:-}'"
        echo "    2. Move coordinator tag LAST (after ALL Spark hosts promote): docker tag '${COORDINATOR_DOCKER_INFERENCE:-<pending>}' '${complete_coordinator_image:-<target>}'"
      fi
    } >&2
  elif [[ "$op" == promote ]]; then
    {
      echo "  retained pending coordinator image: ${COORDINATOR_DOCKER_INFERENCE:-<unset>} (target: ${complete_coordinator_image:-<unset>})"
      echo "  retained pending Spark image: ${SPARK_EXPERT_DOCKER_INFERENCE:-<unset>} (target: ${complete_spark_image:-<unset>})"
      echo "  continue manually once $failed_host is healthy:"
      echo "  WARNING: continuing manually no longer holds release-build; start no other release build until this is done."
      echo "    1. For each remaining host in [$remaining_csv] (resolve full locks including dual-use companions):"
      echo "       peerswarm resource exec --locks <host_locks> --exclusive -- bash ${release_host_op_script:-spark-host-op.sh} promote <host> $repo_root $SPARK_EXPERT_DOCKER_INFERENCE $complete_spark_image $engine_commit $release_version $sparkinfer_commit '${source_manifest_sha256:-}' '${spark_tp_roles:-}' '${release_staged_mode:-}' '${release_staged_archive:-}'"
      echo "    2. Move coordinator tag LAST (after ALL Spark hosts promote): docker tag '${COORDINATOR_DOCKER_INFERENCE:-<pending>}' '${complete_coordinator_image:-<target>}' && docker image rm '${COORDINATOR_DOCKER_INFERENCE:-<pending>}'"
    } >&2
  elif [[ "$op" == load ]]; then
    {
      echo "== Phase 5 load failed on $failed_host (exit $status); rolling back pending release artifacts =="
      echo "  completed load host(s) before failure: $completed_csv"
      echo "  remaining load host(s): $remaining_csv"
      echo "  No complete image tags were moved; pending coordinator/Spark images and the staged archive will be removed on exit, and a new build is needed."
    } >&2
  fi
}

release_run_per_host_exclusive() {
  local op="$1" max_run="$2" owner="$3"
  shift 3
  local -a targets=("$@")
  local -a busy_targets=() completed_hosts=() remaining_hosts=()
  local host host_locks status cand done_h is_done
  local wait_timeout="${release_dist_lock_timeout:-14400}"
  ((${#targets[@]} > 0)) || return 0
  release_load_staged_archive_marker

  if ((${#targets[@]} > 1)); then
    # Pass 1: greedy free-first (--wait 0) so free Sparks never queue behind busy ones.
    for host in "${targets[@]}"; do
      host_locks="$(release_spark_full_lock_csv "$host")" ||
        release_die "cannot resolve full lock tokens for Spark host $host"
      echo "== $op probe on $host ($host_locks, --exclusive --wait 0 --max-run ${max_run}s) =="
      status=0
      "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" resource exec \
        --locks "$host_locks" --exclusive --wait 0 --max-run "$max_run" \
        --owner "$owner" -- \
        bash "$release_host_op_script" "$op" "$host" "$repo_root" \
        "$SPARK_EXPERT_DOCKER_INFERENCE" "$complete_spark_image" \
        "$engine_commit" "$release_version" "$sparkinfer_commit" \
        "$source_manifest_sha256" "$spark_tp_roles" \
        "$release_staged_mode" "$release_staged_archive" || status=$?
      case "$status" in
        0)
          completed_hosts+=("$host")
          if [[ "$op" == load ]]; then
            release_record_touched_host "$host"
          elif [[ "$op" == promote ]]; then
            release_remove_touched_host "$host"
          fi
          ;;
        75)
          echo "== $op on $host ($host_locks) busy; deferring to single-host wait pass =="
          busy_targets+=("$host")
          ;;
        *)
          remaining_hosts=()
          for cand in "${targets[@]}"; do
            is_done=0
            for done_h in ${completed_hosts[@]+"${completed_hosts[@]}"}; do
              [[ "$cand" == "$done_h" ]] && { is_done=1; break; }
            done
            (( is_done == 1 )) || remaining_hosts+=("$cand")
          done
          release_phase5_report_state "$op" 0 "$host" "$status" \
            ${completed_hosts[@]+"${completed_hosts[@]}"} -- ${remaining_hosts[@]+"${remaining_hosts[@]}"}
          release_die "$op failed on $host (exit $status)"
          ;;
      esac
    done
  else
    busy_targets=("${targets[@]}")
  fi

  # Pass 2: single-host wait pass (never holds locks on other Sparks).
  for host in ${busy_targets[@]+"${busy_targets[@]}"}; do
    host_locks="$(release_spark_full_lock_csv "$host")" ||
      release_die "cannot resolve full lock tokens for Spark host $host"
    echo "== $op waiting on $host ($host_locks, --exclusive --wait ${wait_timeout}s --max-run ${max_run}s) =="
    status=0
    "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" resource exec \
      --locks "$host_locks" --exclusive --wait "$wait_timeout" --max-run "$max_run" \
      --owner "$owner" -- \
      bash "$release_host_op_script" "$op" "$host" "$repo_root" \
      "$SPARK_EXPERT_DOCKER_INFERENCE" "$complete_spark_image" \
      "$engine_commit" "$release_version" "$sparkinfer_commit" \
      "$source_manifest_sha256" "$spark_tp_roles" \
      "$release_staged_mode" "$release_staged_archive" || status=$?
    if (( status != 0 )); then
      remaining_hosts=()
      for cand in "${targets[@]}"; do
        is_done=0
        for done_h in ${completed_hosts[@]+"${completed_hosts[@]}"}; do
          [[ "$cand" == "$done_h" ]] && { is_done=1; break; }
        done
        (( is_done == 1 )) || remaining_hosts+=("$cand")
      done
      if (( status == 75 )); then
        release_preserve_pending=1
        release_phase5_report_state "$op" 1 "$host" "$status" \
          ${completed_hosts[@]+"${completed_hosts[@]}"} -- ${remaining_hosts[@]+"${remaining_hosts[@]}"}
        release_die "$op timed out waiting for Spark lock on $host after ${wait_timeout}s (exit 75); pending artifacts preserved"
      fi
      release_phase5_report_state "$op" 0 "$host" "$status" \
        ${completed_hosts[@]+"${completed_hosts[@]}"} -- ${remaining_hosts[@]+"${remaining_hosts[@]}"}
      release_die "$op failed on $host (exit $status)"
    fi
    completed_hosts+=("$host")
    if [[ "$op" == load ]]; then
      release_record_touched_host "$host"
    elif [[ "$op" == promote ]]; then
      release_remove_touched_host "$host"
    fi
  done
}

release_write_host_op_script
echo "== distributing fresh Spark inference image per host (excluding seed $seed_host) =="
if ((${#dist_targets[@]} == 0)); then
  echo "== no remote Spark distribution targets beyond seed $seed_host =="
else
  release_run_per_host_exclusive load 600 release-build-dist "${dist_targets[@]}"
  # Delete the staged archive immediately after the final target loads and verifies.
  release_cleanup_staged_archive
fi

echo "Build complete."
echo "  revision:    $engine_commit"
echo "  SparkInfer:  $sparkinfer_commit"
if [[ -n "$source_manifest_sha256" ]]; then
  echo "  source:      $source_manifest_sha256"
fi
echo "  seed host:   $seed_host"
echo "  expert roles: ${spark_tp_roles:-<none>} ($spark_tp_roles_note)"
echo "  coordinator: $COORDINATOR_DOCKER_INFERENCE"
echo "  spark:       $SPARK_EXPERT_DOCKER_INFERENCE"
echo "  artifacts:   $repo_root/dist"
for leg in coordinator spark; do
  echo "  $leg export cache (hits, misses, bypassed; invocation and program layers):"
  if [[ -f "$repo_root/dist/EXPORT_CACHE_STATS.$leg.jsonl" ]]; then
    python3 "$repo_root/scripts/build/export-cache.py" stats "$repo_root/dist/EXPORT_CACHE_STATS.$leg.jsonl"
  else
    echo "WARNING: $leg export cache receipt unavailable" >&2
  fi
done
if [[ -f "$repo_root/dist/EXPORT_CACHE_STATS.spark.jsonl" ]]; then
  python3 "$repo_root/scripts/build/spark-export-telemetry.py" summarize \
    --stats "$repo_root/dist/EXPORT_CACHE_STATS.spark.jsonl" \
    --seed-host "$seed_host" \
    --release-hosts "$hosts_csv" \
    --release-version "$release_version" \
    --engine-commit "$engine_commit" \
    --sparkinfer-commit "$sparkinfer_commit" \
    --output "$release_leg_log_dir/spark-export-telemetry.json"
fi

# Publish the requested local tags only after both inventories and identity gates pass.
# Promote ALL Spark hosts FIRST and move the coordinator tag LAST.
# Preserve pending images once promotion starts (unlike Phase 5 `load` non-75
# failures, where zero complete tags have moved and EXIT rolls back pending tags
# and staged archives): a failed SSH mid-promotion must never delete the finished
# release images on the coordinator or remaining Spark hosts.
release_preserve_pending=1
release_run_per_host_exclusive promote 60 release-build-promote "${RELEASE_BUILD_HOSTS[@]}"
docker tag "$COORDINATOR_DOCKER_INFERENCE" "$complete_coordinator_image"
docker image rm "$COORDINATOR_DOCKER_INFERENCE" >/dev/null 2>&1 || true
echo "Release scope $release_scope verified; complete image tags updated."
