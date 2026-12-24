#!/usr/bin/env bash
# Enroll only newly-created --rm containers in the durable-job cleanup contract.
# Generic commands, persistent WIP and serving wrappers must not source this.
# No cleanup authority is inferred from a container name. New job generations
# are emitted by the PeerSwarm launcher; legacy job ID/unit env alone is inert.

# Processes and threads one test or build container may hold. Without a limit, one looping
# test used up maxq's roughly 32,000 threads and nothing on that machine could start a
# process (#1250). All containers on raptor together peaked at 2,916 from 2026-12-22 to 12-24.
# scripts/dev/cpu-gate reads this line for its MCQ container.
CUTEAFD_CONTAINER_PIDS_LIMIT=8192

# Default hard memory cap ceiling (RAM + swap) for test containers started outside
# peerswarm job run (#1259). Unmanaged defaults resolve to min(24g, floor(MemTotal / 2))
# clamped >= 6 MiB (exact 24g on hosts with >= 48 GiB RAM). Without a limit, one buggy
# test container on raptor grew to 107 GiB at 1.3 GB/s. Managed durable jobs
# (PEERSWARM_JOB_GEN) still admit against measured MemAvailable; explicit CUTEAFD_DEV_MEMORY
# overrides this default in unmanaged cuteafd-dev.sh and sparkinfer-suite.
# scripts/dev/cpu-gate reads this line for its MCQ container.
CUTEAFD_CONTAINER_MEMORY_DEFAULT=24g

# Docker arguments of every container cuteafd-dev.sh and sparkinfer-suite start.
# MKL 2021.1 in the amd64 dev image fills in its vector-math function pointers without
# a lock: the first exp, log or cos from several PyTorch threads can jump to address 0
# (#825, #1249). One MKL thread per call skips that code. PyTorch keeps its own threads
# and the results keep their bits. Remove the -e with #1107, which brings MKL 2021.4 into the image.
CUTEAFD_CONTAINER_ARGS=(--pids-limit "$CUTEAFD_CONTAINER_PIDS_LIMIT" -e MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_VML=1)

# Parse a positive Docker size ([1-9][0-9]*[bBkKmMgG]?) into signed 64-bit integer bytes.
_cuteafd_docker_size_bytes() {
  local size="$1"
  [[ "$size" =~ ^([1-9][0-9]*)([bBkKmMgG]?)$ ]] || return 1
  local num="${BASH_REMATCH[1]}" unit="${BASH_REMATCH[2],,}" mult=1
  case "$unit" in
    ''|b) mult=1 ;;
    k) mult=1024 ;;
    m) mult=1048576 ;;
    g) mult=1073741824 ;;
  esac
  (( ${#num} <= 18 )) || return 1
  local max_num=$(( 9223372036854775807 / mult ))
  (( num <= max_num )) || return 1
  printf '%s\n' "$(( num * mult ))"
}

# Resolve the hard Docker memory cap for an unmanaged container (outside peerswarm job run).
# When requested is empty, uses min(CUTEAFD_CONTAINER_MEMORY_DEFAULT, floor(MemTotal / 2))
# clamped >= 6 MiB (falling back to CUTEAFD_CONTAINER_MEMORY_DEFAULT if meminfo is unreadable).
# Otherwise validates an explicit positive Docker size >= 6 MiB (e.g. 16g, 48g, 16384m).
# Rejects zero, negative, sub-6m, overflowing, and malformed sizes so --memory 0 can never
# silently disable the cap. The optional second argument (meminfo path) is for fixtures only.
cuteafd_unmanaged_container_memory() {
  local requested="${1:-}" meminfo="${2:-/proc/meminfo}"
  local min_bytes=6291456
  if [[ -z "$requested" ]]; then
    local default_bytes
    if ! default_bytes="$(_cuteafd_docker_size_bytes "$CUTEAFD_CONTAINER_MEMORY_DEFAULT")" || (( default_bytes < min_bytes )); then
      echo "invalid CUTEAFD_CONTAINER_MEMORY_DEFAULT: $CUTEAFD_CONTAINER_MEMORY_DEFAULT" >&2
      return 2
    fi
    if [[ -f "$meminfo" && -r "$meminfo" ]]; then
      local line mem_kb='' count=0
      while IFS= read -r line || [[ -n "$line" ]]; do
        if [[ "$line" =~ ^MemTotal:[[:space:]]+([0-9]+)[[:space:]]+kB[[:space:]]*$ ]]; then
          mem_kb="${BASH_REMATCH[1]}"
          count=$((count + 1))
        fi
      done < "$meminfo"
      if (( count == 1 )) && [[ "$mem_kb" =~ ^[1-9][0-9]{0,15}$ ]]; then
        # floor(MemTotal_bytes / 2) = floor(mem_kb * 1024 / 2) = mem_kb * 512.
        local half_bytes=$(( mem_kb * 512 ))
        if (( half_bytes < default_bytes )); then
          if (( half_bytes < min_bytes )); then
            printf '%s\n' "$min_bytes"
          else
            printf '%s\n' "$half_bytes"
          fi
          return 0
        fi
      fi
    fi
    printf '%s\n' "$CUTEAFD_CONTAINER_MEMORY_DEFAULT"
    return 0
  fi
  if [[ ! "$requested" =~ ^[1-9][0-9]*[bBkKmMgG]?$ ]]; then
    echo "CUTEAFD_DEV_MEMORY must be a positive docker size such as 16g: $requested" >&2
    return 2
  fi
  local bytes
  if ! bytes="$(_cuteafd_docker_size_bytes "$requested")" || (( bytes < min_bytes )); then
    echo "CUTEAFD_DEV_MEMORY must be at least 6m and a valid docker size: $requested" >&2
    return 2
  fi
  printf '%s\n' "$requested"
}

peerswarm_ephemeral_prepare() {
  PEERSWARM_EPHEMERAL_ARGS=()
  [[ -n "${PEERSWARM_JOB_GEN:-}" ]] || return 0
  # A v2 launch cannot go through a PR1 caller (no pre-dispatch mark) or
  # library (strict 64-hex validation). Keep the raw digest in Docker labels.
  local workspace="${PEERSWARM_JOB_WORKSPACE:-}"
  if [[ "$workspace" == v2:* ]]; then
    [[ "${1:-}" == v2 ]] || { echo 'PeerSwarm admission requires updated wrapper scripts' >&2; return 2; }
    workspace="${workspace#v2:}"
    if [[ -n "${PEERSWARM_EPHEMERAL_REMOTE:-}" ]]; then
      [[ "$PEERSWARM_EPHEMERAL_REMOTE" == "${PEERSWARM_REMOTE_EXIT:?}.launches" &&
         "$PEERSWARM_REMOTE_EXIT" == */"${PEERSWARM_JOB_UNIT%.service}".exit ]] || return 2
    else
      [[ "${PEERSWARM_EPHEMERAL_CLI:-}" == /* ]] || return 2
    fi
  fi
  if [[ ! "$PEERSWARM_JOB_GEN" =~ ^[0-9a-f]{32}$ ||
      ! "$workspace" =~ ^[0-9a-f]{64}$ ||
      ! "${PEERSWARM_JOB_ID:-}" =~ ^[1-9][0-9]*$ ||
      ! "${PEERSWARM_JOB_UNIT:-}" =~ ^[a-zA-Z0-9_.-]+-r1-${PEERSWARM_JOB_GEN}\.service$ ]]; then
    echo 'PeerSwarm ephemeral enrollment: incomplete or invalid job identity' >&2
    return 2
  fi
  # Endpoint is deliberately the host-local Docker socket. Do not enroll a
  # context whose physical daemon is different from the durable job host.
  case "${DOCKER_CONTEXT:-}" in ''|default) ;; *) echo 'PeerSwarm ephemeral enrollment requires the local Docker context' >&2; return 2 ;; esac
  case "${DOCKER_HOST:-}" in ''|unix:///var/run/docker.sock|unix:///run/docker.sock) ;; *) echo 'PeerSwarm ephemeral enrollment requires the local Docker socket' >&2; return 2 ;; esac
  if [[ -n "${DOCKER_TLS_VERIFY:-}" || -n "${DOCKER_CERT_PATH:-}" ]]; then
    echo 'PeerSwarm ephemeral enrollment refuses Docker TLS overrides' >&2
    return 2
  fi
  unset DOCKER_CONTEXT
  export DOCKER_HOST=unix:///var/run/docker.sock
  PEERSWARM_EPHEMERAL_ARGS=(--restart=no
    --label io.peerswarm.managed=ephemeral-job
    --label "io.peerswarm.workspace=$workspace"
    --label "io.peerswarm.job_id=$PEERSWARM_JOB_ID"
    --label "io.peerswarm.unit=$PEERSWARM_JOB_UNIT"
    --label "io.peerswarm.generation=$PEERSWARM_JOB_GEN")
  if [[ -n "${PEERSWARM_RESOURCE_TICKET:-}" ]]; then
    [[ "$PEERSWARM_RESOURCE_TICKET" =~ ^[1-9][0-9]*$ ]] || { echo 'invalid resource ticket for ephemeral enrollment' >&2; return 2; }
    PEERSWARM_EPHEMERAL_ARGS+=(--label "io.peerswarm.ticket_seq=$PEERSWARM_RESOURCE_TICKET")
  fi
}

# Canonical hard cap at launch from MemAvailable. An explicit tighter cap is
# preserved; a requested cap over measured headroom is refused, never widened.
# Without an explicit cap use the measured available bytes, not a fabricated
# constant. This bounds one container only, NOT an aggregate memory reservation.
# The production caller does not supply the optional meminfo path (fixtures only).
peerswarm_ephemeral_memory_cap() {
  local repo_root="$1" requested="${2:-}" meminfo="${3:-/proc/meminfo}"
  python3 "$repo_root/scripts/lib/peerswarm-ephemeral-memory.py" "$requested" "$meminfo"
}

# Called once immediately before a managed docker run. Each attempt has a
# unique cidfile. A crash before Docker writes it leaves the obligation open.
peerswarm_ephemeral_admit() {
  local cap="$1" requested="${2:-}" reply attempt cid
  local -a flags=()
  PEERSWARM_ADMITTED_CAP="$cap"
  PEERSWARM_RECEIPT_ARGS=()
  [[ -n "${PEERSWARM_JOB_GEN:-}" ]] || return 0
  if [[ -n "${PEERSWARM_EPHEMERAL_REMOTE:-}" ]]; then
    [[ "$PEERSWARM_EPHEMERAL_REMOTE" == "${PEERSWARM_REMOTE_EXIT:?}.launches" ]] || return 2
    attempt="$(mktemp -d -- "$PEERSWARM_EPHEMERAL_REMOTE/attempt.XXXXXXXX")" || return 2
    cid="$attempt/cid"
  elif [[ -n "${PEERSWARM_EPHEMERAL_CLI:-}" ]]; then
    [[ -n "$requested" ]] || flags+=(--auto)
    reply="$("$PEERSWARM_EPHEMERAL_CLI" --root "${PEERSWARM_ROOT:?}" resource ephemeral-admit --cap "$cap" "${flags[@]}")" || return 2
    [[ "$reply" =~ ^([1-9][0-9]*)\ (/.*)$ && "$reply" != *$'\n'* ]] || return 2
    PEERSWARM_ADMITTED_CAP="${BASH_REMATCH[1]}"
    cid="${BASH_REMATCH[2]}"
  else
    # PR1 launchers have no pre-dispatch protocol or CPU grace exception.
    [[ "${PEERSWARM_JOB_WORKSPACE:-}" != v2:* ]] || return 2
    return 0
  fi
  PEERSWARM_RECEIPT_ARGS=(--cidfile "$cid")
}
