#!/usr/bin/env bash
set -euo pipefail

role="${1:-coordinator}"
if [[ $# -gt 0 ]]; then
  shift
fi
if [[ "${1:-}" == "--" ]]; then
  shift
fi

case "$role" in
  coordinator)
    image="${CUTEAFD_COORDINATOR_DOCKER_DEV:-cuteafd-coordinator-dev}"
    ;;
  expert|spark)
    image="${CUTEAFD_SPARK_EXPERT_DOCKER_DEV:-cuteafd-spark-expert-dev}"
    ;;
  dev|cpu)
    image="${CUTEAFD_COORDINATOR_DOCKER_DEV:-cuteafd-coordinator-dev}"
    ;;
  *)
    echo "unknown role: $role" >&2
    exit 2
    ;;
esac

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
hf_home="${HF_HOME:-$HOME/.cache/huggingface}"
source "$repo_root/scripts/lib/release-common.sh"
source "$repo_root/scripts/lib/peerswarm-ephemeral.sh"
peerswarm_ephemeral_prepare v2 || exit 2
placement_export="${CUTEAFD_PLACEMENT_EXPORT:-0}"
if [[ "$placement_export" == 1 ]]; then
  if [[ "$role" != cpu || -z "${PEERSWARM_JOB_GEN:-}" ||
        ! "${PEERSWARM_RESOURCE_TICKET:-}" =~ ^[1-9][0-9]*$ ||
        ",${PEERSWARM_LOCKS_HELD:-}," != *,build,* ||
        ",${PEERSWARM_LOCKS_HELD:-}," != *,export-mem,* ]]; then
    echo 'placement export requires a managed CPU job with build,export-mem lease' >&2
    exit 2
  fi
  placement_name="cuteafd-placement-${PEERSWARM_JOB_ID}-${PEERSWARM_JOB_GEN}"
  if [[ -n "${CUTEAFD_DEV_CONTAINER_NAME:-}" && "$CUTEAFD_DEV_CONTAINER_NAME" != "$placement_name" ]]; then
    echo 'placement export requires its unique job-generation container name' >&2
    exit 2
  fi
  CUTEAFD_DEV_CONTAINER_NAME="$placement_name"
  placement_requested="$(peerswarm_ephemeral_memory_cap "$repo_root" "${CUTEAFD_DEV_MEMORY:-}")" || exit 2
  placement_plan="$(python3 "$repo_root/scripts/build/export-placement-inputs.py" --placement-admission-plan \
    --placement-cap "$placement_requested" --placement-policy-workers "${CUTEAFD_PLACEMENT_POLICY_WORKERS:-1}")" || exit 2
  IFS='|' read -r placement_cap placement_workers placement_receipt <<< "$placement_plan"
  [[ "$placement_cap" =~ ^[1-9][0-9]*$ && "$placement_workers" =~ ^[12]$ && -n "$placement_receipt" ]] || exit 2
  if [[ -n "${CUTEAFD_PLACEMENT_PROGRAM_WORKERS:-}" && ! "${CUTEAFD_PLACEMENT_PROGRAM_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo 'CUTEAFD_PLACEMENT_PROGRAM_WORKERS must be a positive integer' >&2
    exit 2
  fi
elif [[ "$placement_export" != 0 ]]; then
  echo 'CUTEAFD_PLACEMENT_EXPORT must be 0 or 1' >&2
  exit 2
fi
release_ensure_dev_image "$image"
python3 "$repo_root/scripts/build/verify-sparkinfer-source.py" \
  --source "$repo_root/third_party/sparkinfer" --lock "$repo_root/third_party/sparkinfer.lock.json"

docker_args=(
  run --rm --init
  "${PEERSWARM_EPHEMERAL_ARGS[@]}"
  "${CUTEAFD_CONTAINER_ARGS[@]}"
  -v "$repo_root:/workspace/cuteafd"
  -v "$hf_home:$hf_home:ro"
  -v "$hf_home:/root/.cache/huggingface:ro"
  -e HF_HOME="$hf_home"
  # The NVIDIA base image otherwise enables TF32 in fresh PyTorch processes.
  -e TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0
  -e "CUTEAFD_EXPORT_IMAGE_ID=$(docker image inspect "$image" --format '{{.Id}}')"
)
# The host hub is usually a symlink into the shared store; mount its target too,
# or the link dangles inside the container.
if [[ -L "$hf_home/hub" ]]; then
  hub_target="$(readlink -f "$hf_home/hub")"
  [[ -d "$hub_target" ]] && docker_args+=(-v "$hub_target:$hub_target:ro")
fi
docker_args+=(
  -e HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  -e TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
  -e CUTEAFD_MODEL_ID="${CUTEAFD_MODEL_ID:-deepseek-ai/DeepSeek-V4.1-Flash}"
  -e CUTEAFD_MODEL_REVISION="${CUTEAFD_MODEL_REVISION:-}"
)

# Non-root container (scripts/agents/codex-preamble.md): this container compiles
# into the bind-mounted checkout, so it runs as the invoking user and its output
# -- Cargo target dirs, build trees -- is deletable without sudo. `--user`
# bypasses the image's passwd lookup, so the identity and the caches are passed
# explicitly: the image's CARGO_HOME (/opt/cargo) is root-owned and not writable
# by that UID, and a Spark UID has no passwd entry for getpass or Torch Dynamo to
# find. Tools create the home and their cache leaves on demand.
container_home="${CUTEAFD_DEV_CONTAINER_HOME:-/tmp/cuteafd-dev-home}"
docker_args+=(
  --user "$(id -u):$(id -g)"
  -e "HOME=$container_home"
  -e "USER=$(id -un)"
  -e "LOGNAME=$(id -un)"
  -e "TORCHINDUCTOR_CACHE_DIR=$container_home/torchinductor"
  -e "TRITON_CACHE_DIR=$container_home/triton"
  -e "TORCH_EXTENSIONS_DIR=$container_home/torch-extensions"
  -e "XDG_CACHE_HOME=$container_home/.cache"
  -e "B12X_ROCE_CACHE_DIR=$container_home/roce"
  # Only SparkInfer imports must use the verifier's canonical bind mount.
  # Keep the image's /workspace/cuteafd cwd and reference paths stable for builds.
  -e "PYTHONPATH=$repo_root/third_party/sparkinfer:/workspace/cuteafd/python/reference/cuteafd_reference:/workspace/cuteafd/python/reference"
  -e "CARGO_HOME=$container_home/cargo"
)

source "$repo_root/scripts/lib/peerswarm.sh"
cache_root="$(cuteafd_cache_root)"
ps_root="$(peerswarm_repo_root)"
# Mount peerswarm.state/work when present so container commands share PeerSwarm's
# SQLite resource/build-slot scheduler instead of legacy flock files.
if [[ -d "$ps_root/peerswarm.state/work" ]]; then
  docker_args+=(
    -e "PEERSWARM_ROOT=$ps_root"
    -e "CUTEAFD_CACHE_ROOT=$cache_root"
    --mount "type=bind,src=$ps_root/peerswarm.state/work,dst=$ps_root/peerswarm.state/work"
  )
fi
source "$repo_root/scripts/build/compiler-cache.sh"
source "$repo_root/scripts/build/build-caches.sh"
export CUTEAFD_KACHE="${CUTEAFD_KACHE-}" CUTEAFD_SCCACHE_CUDA="${CUTEAFD_SCCACHE_CUDA-0}"
cuteafd_build_cache_defaults

dev_target_dir="${CUTEAFD_DEV_TARGET_DIR:-}"
if [[ "$role" == cpu && -z "$dev_target_dir" ]]; then
  # Keep ad-hoc unit-test builds out of the source tree and distinct across
  # worktrees and requested compiler cache modes.
  checkout_key="$(printf '%s' "$repo_root" | sha256sum)"
  checkout_key="${checkout_key%% *}"
  target_mode=plain
  [[ -z "$CUTEAFD_KACHE" ]] || target_mode=kache
  dev_target_dir="$cache_root/builds/dev-targets/$checkout_key/$target_mode"
fi
if [[ -n "$dev_target_dir" ]]; then
  python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$dev_target_dir"
  mkdir -p "$dev_target_dir"
  dev_target_dir="$(cd "$dev_target_dir" && pwd -P)"
  python3 "$repo_root/scripts/build/assert-build-filesystem.py" "$dev_target_dir"
  docker_args+=(--mount "type=bind,src=$dev_target_dir,dst=/opt/cuteafd-target"
                -e CARGO_TARGET_DIR=/opt/cuteafd-target)
  if [[ "$role" == cpu ]]; then
    # The host builds root does not name the target's container mount.
    # Anchor CPU fixtures to this checked bind mount, not the host path or /tmp;
    # fixture-side canonical path and filesystem checks still apply.
    docker_args+=(-e CUTEAFD_BUILD_ROOT=/opt/cuteafd-target)
  fi
fi
# Sealed WIP artifacts for tests that need a built native library and packages:
# mounted read-only at the same absolute path, so package paths resolve unchanged.
if [[ -n "${CUTEAFD_PMUL_AOT_ROOT:-}" ]]; then
  pmul_root="$(realpath "$CUTEAFD_PMUL_AOT_ROOT")"
  [[ -d "$pmul_root" ]] || { echo "missing PMUL export root: $pmul_root" >&2; exit 2; }
  docker_args+=(--mount "type=bind,src=$pmul_root,dst=/pmul-aot,readonly" -e CUTEAFD_PMUL_AOT_ROOT=/pmul-aot)
fi
if [[ -n "${CUTEAFD_PMUL_SPARK_PROGRAMS:-}" ]]; then
  pmul_source="$(realpath "$CUTEAFD_PMUL_SPARK_PROGRAMS")"
  [[ -f "$pmul_source" ]] || { echo "missing PMUL worker union: $pmul_source" >&2; exit 2; }
  docker_args+=(--mount "type=bind,src=$pmul_source,dst=/pmul-worker.json,readonly"
                -e CUTEAFD_PMUL_SPARK_PROGRAMS=/pmul-worker.json)
fi
if [[ -n "${CUTEAFD_DEV_ARTIFACTS:-}" ]]; then
  [[ -d "$CUTEAFD_DEV_ARTIFACTS" ]] || { echo "CUTEAFD_DEV_ARTIFACTS is not a directory: $CUTEAFD_DEV_ARTIFACTS" >&2; exit 2; }
  artifacts="$(cd "$CUTEAFD_DEV_ARTIFACTS" && pwd -P)"
  docker_args+=(--mount "type=bind,src=$artifacts,dst=$artifacts,readonly"
                -e CUTEAFD_DEV_ARTIFACTS="$artifacts")
fi
# A second engine checkout for baseline comparisons (compare-sm-exports.py
# --baseline-source): mounted read-only at the same absolute path, with its Git
# metadata, so its pinned SparkInfer tree verifies against its own lock file.
if [[ -n "${CUTEAFD_DEV_BASELINE_SOURCE:-}" ]]; then
  [[ -f "$CUTEAFD_DEV_BASELINE_SOURCE/third_party/sparkinfer.lock.json" ]] \
    || { echo "CUTEAFD_DEV_BASELINE_SOURCE is not an engine checkout with a pinned SparkInfer tree: $CUTEAFD_DEV_BASELINE_SOURCE" >&2; exit 2; }
  baseline_source="$(cd "$CUTEAFD_DEV_BASELINE_SOURCE" && pwd -P)"
  docker_args+=(--mount "type=bind,src=$baseline_source,dst=$baseline_source,readonly"
                -e CUTEAFD_DEV_BASELINE_SOURCE="$baseline_source")
  if baseline_git="$(git -C "$baseline_source" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" \
      && [[ "$baseline_git" != "$baseline_source/.git" ]]; then
    docker_args+=(-v "$baseline_git:$baseline_git:ro")
  fi
fi
# Memory cap for the whole container (e.g. 16g), so a test on a shared host or
# Spark cannot crowd out services; swap is capped equally. Outside peerswarm job
# run, unset CUTEAFD_DEV_MEMORY defaults to CUTEAFD_CONTAINER_MEMORY_DEFAULT (#1259).
if [[ "$placement_export" == 1 ]]; then
  docker_args+=(
    -e "PEERSWARM_PLACEMENT_ADMISSION=$placement_receipt"
    -e CUDA_VISIBLE_DEVICES= -e NVIDIA_VISIBLE_DEVICES=void)
  if [[ -n "${CUTEAFD_PLACEMENT_PROGRAM_WORKERS:-}" ]]; then
    docker_args+=(-e "CUTEAFD_PLACEMENT_PROGRAM_WORKERS=$CUTEAFD_PLACEMENT_PROGRAM_WORKERS")
  fi
elif [[ -n "${PEERSWARM_JOB_GEN:-}" ]]; then
  dev_memory_cap="$(peerswarm_ephemeral_memory_cap "$repo_root" "${CUTEAFD_DEV_MEMORY:-}")" || exit 2
else
  dev_memory_cap="$(cuteafd_unmanaged_container_memory "${CUTEAFD_DEV_MEMORY:-}")" || exit 2
  docker_args+=(--memory "$dev_memory_cap" --memory-swap "$dev_memory_cap")
fi
# Name the container so a lease holder (build-resource.py --container) can stop
# it by name before releasing the hardware mutex it runs under.
if [[ -n "${CUTEAFD_DEV_CONTAINER_NAME:-}" ]]; then
  [[ "$CUTEAFD_DEV_CONTAINER_NAME" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo "CUTEAFD_DEV_CONTAINER_NAME must be a docker container name: $CUTEAFD_DEV_CONTAINER_NAME" >&2; exit 2; }
  docker_args+=(--name "$CUTEAFD_DEV_CONTAINER_NAME")
fi
compiler_cache_args=()
cache_build_root="${dev_target_dir:-$cache_root/builds/dev-cache-fallback}"
cache_plan="$(cuteafd_build_cache_docker_args "$cache_build_root" "$container_home" "$(python3 "$repo_root/scripts/build/dev-toolchain.py")")" || exit 2
mapfile -t compiler_cache_args <<<"$cache_plan"
docker_args+=("${compiler_cache_args[@]}")
if [[ "$placement_export" == 1 ]]; then
  # This value must follow generic cache-plan env arguments.
  docker_args+=(-e "CUTEAFD_EXPORT_JOBS=$placement_workers")
fi
# With caches off the plan binds a per-run cold-<pid> tree, used by this --rm
# container only. Take it from the plan, and only when it is exactly
# <build root>/cache/cold-<digits>: it is deleted once docker has exited.
cold_cache_dir=
if [[ "${CUTEAFD_BUILD_CACHES:-on}" == off ]]; then
  cold_cache_dir="$(sed -n 's#^type=bind,src=\(/.*/cache/cold-[0-9][0-9]*\)/.*#\1#p' <<<"$cache_plan" | head -n 1)"
  [[ "${cold_cache_dir%/*}" == "$(realpath -m -- "$cache_build_root")/cache" &&
     "${cold_cache_dir##*/}" =~ ^cold-[0-9]+$ ]] || cold_cache_dir=
fi

if [[ "$role" == "expert" || "$role" == "spark" ]]; then
  source "$repo_root/scripts/lib/cdi-gpus.sh"
  cuteafd_cdi_gpu_args all || exit 2
  docker_args+=("${CUTEAFD_CDI_ARGS[@]}")
elif [[ "$role" != cpu ]]; then
  source "$repo_root/scripts/lib/release-common.sh"
  release_load_config "${CUTEAFD_CONFIG:-$repo_root/cuteafd.config}"
  release_need nvidia-smi
  release_resolve_coordinator_gpus "$COORDINATOR_GPUS" auto
  # Under hwlock, the GPU this container gets must be one the caller holds: the
  # config (not the environment) selects it, so a mismatch is a wrong config. A
  # single-GPU host other than raptor (maxq) is locked by its host name.
  if [[ -n "${CUTEAFD_HW_LOCKS_HELD:-}" && ",$CUTEAFD_HW_LOCKS_HELD," != *",gpu$RELEASE_COORDINATOR_GPU_HOST_INDEX,"* \
      && ",$CUTEAFD_HW_LOCKS_HELD," != *",$(hostname -s),"* ]]; then
    echo "coordinator GPU $RELEASE_COORDINATOR_GPU_HOST_INDEX is not among held locks ($CUTEAFD_HW_LOCKS_HELD); set COORDINATOR_GPUS in CUTEAFD_CONFIG" >&2
    exit 2
  fi
  source "$repo_root/scripts/lib/cdi-gpus.sh"
  cuteafd_cdi_gpu_args "$RELEASE_COORDINATOR_GPU_UUID" || exit 2
  docker_args+=(
    "${CUTEAFD_CDI_ARGS[@]}"
    -e CUDA_VISIBLE_DEVICES="$RELEASE_COORDINATOR_GPU_UUID"
    -e NVIDIA_VISIBLE_DEVICES="$RELEASE_COORDINATOR_GPU_UUID"
  )
fi

if [[ "$repo_root" != "/workspace/cuteafd" ]]; then
  docker_args+=(-v "$repo_root:$repo_root")
fi
# Worktree and submodule gitfiles resolve through the original checkout's metadata.
# A staged copy without Git metadata (verified against the lock above) mounts as is.
if git_common_dir="$(git -C "$repo_root" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)" \
    && [[ "$git_common_dir" != "$repo_root/.git" ]]; then
  docker_args+=(-v "$git_common_dir:$git_common_dir:ro")
fi
# scripts/dev/submodule-init-local backs submodules with the local mirror store
# through objects/info/alternates; mount each alternate object store read-only
# at its own path so git (and the pinned-source verifier) can read those objects.
mounted_alternates=()
while IFS= read -r alternates_file; do
  while IFS= read -r store; do
    [[ "$store" == /* && -d "$store" ]] || continue
    [[ " ${mounted_alternates[*]} " == *" $store "* ]] && continue
    case "$store" in "$repo_root"/*|"${git_common_dir:-/nonexistent}"/*) continue ;; esac
    mounted_alternates+=("$store")
    docker_args+=(-v "$store:$store:ro")
  done < "$alternates_file"
done < <(find "${git_common_dir:-$repo_root/.git}" -path '*/objects/info/alternates' -type f 2>/dev/null)
# Relative gitfiles (worktrees, submodules) resolve only from the checkout's real
# path, not the /workspace/cuteafd alias: point the pinned SparkInfer tools at the
# real-path copy (mounted above), still verified against the lock file.
if [[ "$repo_root" != "/workspace/cuteafd" ]]; then
  docker_args+=(-e "CUTEAFD_SPARKINFER_SOURCE_DIR=$repo_root/third_party/sparkinfer"
                -e "CUTEAFD_SPARKINFER_LOCK_FILE=$repo_root/third_party/sparkinfer.lock.json")
fi

if [[ -t 0 && -t 1 ]]; then
  docker_args+=(-it)
fi

if [[ "$role" == "expert" || "$role" == "spark" ]]; then
  docker_args+=(--net=host --ipc=host --ulimit memlock=-1:-1 --cap-add IPC_LOCK)
  if [[ -e /dev/infiniband ]]; then
    docker_args+=(--device=/dev/infiniband)
  fi
fi

if [[ "$role" == "coordinator" || "$role" == "dev" ]]; then
  if [[ "${CUTEAFD_DOCKER_HOST_NETWORK:-0}" == "1" ]]; then
    docker_args+=(--net=host --ipc=host --ulimit memlock=-1:-1 --cap-add IPC_LOCK)
    if [[ -e /dev/infiniband ]]; then
      docker_args+=(--device=/dev/infiniband)
    fi
  fi
fi

if [[ $# -eq 0 ]]; then
  set -- bash
fi

if [[ -n "${CUTEAFD_KACHE:-}" || "${CUTEAFD_SCCACHE_CUDA:-0}" == 1 ]]; then
  # Apply inside the matching toolchain, then preserve the caller's argv exactly.
  set -- bash -c 'source /workspace/cuteafd/scripts/build/compiler-cache.sh;
    cuteafd_compiler_cache_setup "${CARGO_TARGET_DIR:-$HOME/compiler-cache-build}";
    exec "$@"' cuteafd-cache "$@"
fi
if [[ -n "${PEERSWARM_JOB_GEN:-}" ]]; then
  if [[ "$placement_export" == 1 ]]; then
    peerswarm_ephemeral_admit "$placement_cap" "$placement_cap" || exit 2
  else
    peerswarm_ephemeral_admit "$dev_memory_cap" "${CUTEAFD_DEV_MEMORY:-}" || exit 2
  fi
  docker_args+=("${PEERSWARM_RECEIPT_ARGS[@]}" --memory "$PEERSWARM_ADMITTED_CAP" --memory-swap "$PEERSWARM_ADMITTED_CAP")
fi
if [[ -n "$cold_cache_dir" ]]; then
  # Without exec, docker would not see a signal sent to this shell: the container
  # would outlive its caller's lease. Pass signals on, and remove the mounted tree
  # only after docker has exited (a SIGKILL of this shell leaves it behind).
  docker_pid= signaled=
  forward_signal() {
    signaled="$1"
    [[ -z "$docker_pid" ]] || kill -s "$1" "$docker_pid" 2>/dev/null || true
  }
  for signal in HUP INT TERM; do trap "forward_signal $signal" "$signal"; done
  docker "${docker_args[@]}" "$image" "$@" <&0 &
  docker_pid=$!
  [[ -z "$signaled" ]] || kill -s "$signaled" "$docker_pid" 2>/dev/null || true
  # A trapped signal interrupts wait; wait again for docker's own exit status.
  while :; do
    signaled= status=0
    wait "$docker_pid" || status=$?
    [[ -n "$signaled" ]] || break
  done
  rm -rf -- "${cold_cache_dir:?}"
  exit "$status"
fi
exec docker "${docker_args[@]}" "$image" "$@"
