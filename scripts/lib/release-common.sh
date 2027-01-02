#!/usr/bin/env bash

if [[ -f "$(dirname "${BASH_SOURCE[0]}")/peerswarm.sh" ]]; then
  source "$(dirname "${BASH_SOURCE[0]}")/peerswarm.sh"
else
  # A staged copy without its checkout: the canonical root every host shares.
  cuteafd_cache_root() { printf '%s\n' "${CUTEAFD_CACHE_ROOT:-$HOME/$(release_remote_cache_rel)}"; }
fi

RELEASE_COORDINATOR_CONTAINER_NAME=cuteafd-coordinator
RELEASE_SPARK_CONTAINER_PREFIX=cuteafd-spark-expert

release_die() {
  echo "cuteafd release: $*" >&2
  exit 2
}

# Resolve on the host that will run Docker. Mount the whole hub so snapshot
# files' ../../blobs links and companion repositories remain visible. Every
# filesystem step (resolving and checking the snapshot, its links and the hub)
# runs in one probe bounded by CUTEAFD_NEST_CHECK_SECONDS (default 60, the
# SparkNest availability check's deadline): a SparkNest mount that stops
# answering names the mount instead of hanging the launch (#692).
# RELEASE_HUB_SNAPSHOT is the resolved snapshot; callers reuse it rather than
# resolve it again.
release_hub_mounts() {
  local namespace="$1" site="$2" hf="$3" relative="$4" hub probe status=0
  probe="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" bash -c '
    snapshot="$(readlink -f "$1")" && [[ -d "$snapshot" ]] || exit 3
    links="$(find "$snapshot" -xtype l -print -quit)" || exit 7
    [[ -z "$links" ]] || exit 4
    if (($3)); then
      hub="$(readlink -f "$2/hub")" && [[ -d "$hub" ]] || exit 5
    else
      [[ -d "$4/hf-home" ]] || exit 6
      hub=""
    fi
    printf "%s\n%s\n" "$snapshot" "$hub"' release-hub-probe "$hf/$relative" "$hf" "$site" "$namespace")" || status=$?
  case "$status" in
    0) ;;
    3) release_die "missing snapshot: $hf/$relative" ;;
    4) release_die "model snapshot has dangling links: $hf/$relative" ;;
    5) release_die "missing hub: $hf/hub" ;;
    6) release_die "missing namespace hub: $namespace/hf-home" ;;
    7) release_die "cannot check links of snapshot $hf/$relative: the walk failed" ;;
    124|137) release_die "checkpoint unavailable: checking $hf/$relative did not answer in time (SparkNest mount)" ;;
    *) release_die "checking $hf/$relative failed (status $status)" ;;
  esac
  RELEASE_HUB_SNAPSHOT="${probe%%$'\n'*}"
  if ((site)); then
    hub="${probe#*$'\n'}"
    RELEASE_HUB_MOUNTS=(-v "$hub:$hub:ro")
    [[ "$hf/hub" == "$hub" ]] || RELEASE_HUB_MOUNTS+=(-v "$hub:$hf/hub:ro")
  else
    RELEASE_HUB_MOUNTS=(-v "$namespace:$namespace:ro")
  fi
}

# A path resolved under the same bound as release_hub_mounts (#692). Prints it;
# exits 2 naming the mount when it does not answer (callers add || exit 2).
release_resolve_bounded() {
  local resolved status=0
  resolved="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" readlink -f "$1")" || status=$?
  case "$status" in
    0) printf '%s\n' "$resolved" ;;
    124|137) release_die "checkpoint unavailable: resolving $1 did not answer in time (SparkNest mount)" ;;
    *) release_die "cannot resolve $1 (status $status)" ;;
  esac
}

# CUDA and NVML can enumerate cards differently. UUID is the only join key;
# querying the driver here creates no context or device allocation.
release_cuda_total_bytes() {
  release_cuda_device_values bytes "$1"
}

# Print one value per UUID in the requested logical order.
release_cuda_device_values() {
  python3 - "$@" <<'PYCAPACITY'
import ctypes, sys, uuid
try:
    field = sys.argv[1]
    wanted = [uuid.UUID(arg.removeprefix('GPU-')).bytes for arg in sys.argv[2:]]
    if field not in ('bytes', 'sms') or not wanted:
        raise ValueError('expected bytes or sms and at least one coordinator UUID')
    values = {}
    cuda = ctypes.CDLL('libcuda.so.1')
    def checked(name, *args):
        function = getattr(cuda, name)
        function.restype = ctypes.c_int
        code = function(*args)
        if code:
            raise ValueError(f'{name} failed with CUDA error {code}')
    checked('cuInit', ctypes.c_uint(0))
    count = ctypes.c_int()
    checked('cuDeviceGetCount', ctypes.byref(count))
    for ordinal in range(count.value):
        device = ctypes.c_int()
        checked('cuDeviceGet', ctypes.byref(device), ctypes.c_int(ordinal))
        identity = (ctypes.c_ubyte * 16)()
        checked('cuDeviceGetUuid_v2', ctypes.byref(identity), device)
        key = bytes(identity)
        if key not in wanted:
            continue
        if field == 'sms':
            value = ctypes.c_int()
            # CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
            checked('cuDeviceGetAttribute', ctypes.byref(value), ctypes.c_int(16), device)
        else:
            value = ctypes.c_size_t()
            checked('cuDeviceTotalMem_v2', ctypes.byref(value), device)
        if value.value <= 0:
            raise ValueError(f'CUDA reported invalid device {field}')
        values[key] = value.value
        if len(values) == len(wanted):
            break
    for key, arg in zip(wanted, sys.argv[2:]):
        if key not in values:
            raise ValueError(f'no CUDA device matches UUID {arg}')
    print(','.join(str(values[key]) for key in wanted))
except (OSError, AttributeError, ValueError) as error:
    sys.exit(f'coordinator CUDA capacity: {error}')
PYCAPACITY
}

# Resolve total capacity in bytes, never free memory. Rust owns the default rule.
# release_coordinator_profile PHYSICAL_BYTES [GPU_MEMORY_CAP]: prints the
# logical per-GPU cap in bytes (the smaller of the device and the cap) and the
# default concurrency for it.
release_coordinator_profile() {
  local registry="${repo_root:?}/rust/crates/cuteafd-core/src/serving_capacity.rs"
  python3 - "$registry" "$1" "${2:-}" <<'PYPROFILE'
import pathlib, re, sys
from decimal import Decimal
try:
    source = pathlib.Path(sys.argv[1]).read_text()
    def literal(name):
        declarations = re.findall(r'^pub const ' + name + r':.*$', source, re.M)
        if len(declarations) != 1:
            raise ValueError(f'missing or duplicate capacity registry constant {name}')
        match = re.fullmatch(r'pub const ' + name + r': u64 = ([0-9]+);', declarations[0])
        if match is None:
            raise ValueError(f'nonliteral capacity registry constant {name}')
        return int(match.group(1))
    threshold, small, large = (literal(name) for name in (
        'SMALL_CARD_CONCURRENCY_THRESHOLD_BYTES', 'SMALL_CARD_DEFAULT_CONCURRENCY',
        'LARGE_CARD_DEFAULT_CONCURRENCY'))
    if not (0 < threshold < 2**64 and 0 < small <= large <= 0xffffffff):
        raise ValueError('invalid capacity registry geometry')
    physical = Decimal(sys.argv[2].strip())
    def size(text):
        match = re.fullmatch(r'([0-9]+(?:\.[0-9]{1,6})?)(B|MB|GB|MiB|GiB)?', text.strip())
        if match is None:
            raise ValueError(f'invalid GPU_MEMORY_CAP {text!r}: use B, MB, GB, MiB or GiB')
        return Decimal(match.group(1)) * {None: 1, 'B': 1, 'MB': 10**6, 'GB': 10**9,
            'MiB': 2**20, 'GiB': 2**30}[match.group(2)]
    cap = size(sys.argv[3]) if sys.argv[3] else physical
    if not all(value.is_finite() and 1 <= value < 2**64 for value in (physical, cap)):
        raise ValueError('GPU capacity must be finite, positive and representable in bytes')
    logical = int(min(physical, cap))
    print(logical, small if logical <= threshold else large)
except (OSError, ValueError, ArithmeticError) as error:
    sys.exit(f'coordinator capacity registry: {error}')
PYPROFILE
}

# The one device memory policy (rust/crates/cuteafd-core/src/memory_policy.rs):
# launch keys and the global cuteafd flags they become, in one order.
RELEASE_MEMORY_KEYS=(GPU_MEMORY_CAP SPARK_MEMORY_CAP GPU_RESERVE SPARK_RESERVE FAMILY_RESERVE MEMORY_PADDING GRAPH_DISABLE_LOW_MEM GRAPH_NODE_PADDING
  KV_TARGET_TOKENS KV_MIN_TOKENS KV_MAX_TOKENS SPARK_CARVEOUT)
release_memory_flag() {
  case "$1" in
    GPU_MEMORY_CAP) printf -- --gpu-memory-cap ;; SPARK_MEMORY_CAP) printf -- --spark-memory-cap ;;
    GPU_RESERVE) printf -- --gpu-reserve ;; SPARK_RESERVE) printf -- --spark-reserve ;;
    FAMILY_RESERVE) printf -- --family-reserve ;; MEMORY_PADDING) printf -- --memory-padding ;; GRAPH_DISABLE_LOW_MEM) printf -- --graph-disable-low-mem ;; GRAPH_NODE_PADDING) printf -- --graph-node-padding ;; KV_TARGET_TOKENS) printf -- --kv-target-tokens ;;
    KV_MIN_TOKENS) printf -- --kv-min-tokens ;; KV_MAX_TOKENS) printf -- --kv-max-tokens ;;
    SPARK_CARVEOUT) printf -- --spark-carveout ;;
    *) return 1 ;;
  esac
}
# release_validate_memory_value KEY VALUE: sizes take B, MB, GB, MiB or GiB (a
# bare number is bytes, no percentages); token counts are positive integers.
release_validate_memory_value() {
  local key="$1" value="$2" graph_value='[0-9]+([.][0-9]{1,2})?%|[0-9]+'
  [[ -z "$value" ]] && return 0
  case "$key" in
    KV_TARGET_TOKENS|KV_MIN_TOKENS|KV_MAX_TOKENS)
      [[ "$value" =~ ^[1-9][0-9]*$ ]] || release_die "$key must be a positive token count" ;;
    GPU_MEMORY_CAP|SPARK_MEMORY_CAP)
      [[ "$value" =~ ^[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?$ && "$value" =~ [1-9] ]] ||
        release_die "$key must be a positive size in B, MB, GB, MiB or GiB" ;;
    GRAPH_DISABLE_LOW_MEM)
      local size='[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?'
      [[ "$value" =~ ^($size)$ || "$value" =~ ^gpu[0-9]+=($size)(,gpu[0-9]+=($size))*$ ]] ||
        release_die "$key must be a size or gpuN=size list" ;;
    GRAPH_NODE_PADDING)
      [[ "$value" =~ ^($graph_value)$ || "$value" =~ ^rtx=($graph_value),spark=($graph_value)$ || "$value" =~ ^spark=($graph_value),rtx=($graph_value)$ ]] ||
        release_die "$key must be a percentage, integer bytes/node or rtx=VALUE,spark=VALUE" ;;
    GPU_RESERVE|SPARK_RESERVE|FAMILY_RESERVE|MEMORY_PADDING)
      [[ "$value" =~ ^[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?$ ]] ||
        release_die "$key must be a size in B, MB, GB, MiB or GiB" ;;
    SPARK_CARVEOUT)
      [[ "$value" == auto || "$value" == off ]] || release_die "SPARK_CARVEOUT must be auto or off" ;;
    *) release_die "unknown memory policy key: $key" ;;
  esac
}
# release_size_bytes SIZE: the byte count of a validated size.
release_size_bytes() {
  python3 -c '
import re, sys
from decimal import Decimal
match = re.fullmatch(r"([0-9]+(?:\.[0-9]{1,6})?)(B|MB|GB|MiB|GiB)?", sys.argv[1])
if match is None: sys.exit(f"invalid size {sys.argv[1]!r}: use B, MB, GB, MiB or GiB")
print(int(Decimal(match.group(1)) * {None: 1, "B": 1, "MB": 10**6, "GB": 10**9, "MiB": 2**20, "GiB": 2**30}[match.group(2)]))
' "$1"
}
# release_memory_args NAME GETTER [SKIP_KEY...]: fill array NAME with the global
# flags for every memory policy key GETTER KEY prints non-empty, minus SKIP_KEYs.
release_memory_args() {
  local -n release_memory_out="$1"
  local getter="$2" key value skip
  shift 2
  release_memory_out=()
  for key in "${RELEASE_MEMORY_KEYS[@]}"; do
    for skip in "$@"; do [[ "$key" != "$skip" ]] || continue 2; done
    value="$("$getter" "$key")"
    release_validate_memory_value "$key" "$value"
    [[ -z "$value" ]] || release_memory_out+=("$(release_memory_flag "$key")" "$value")
  done
}
release_memory_variable() { printf '%s' "${!1:-}"; }
# release_gib BYTES: the same value in GiB, for GiB-valued flags.
release_gib() { python3 -c 'import sys; print(int(sys.argv[1]) / 2**30)' "$1"; }

# The Engram source of a V4.1 checkpoint without its own tables (V41_ENGRAM in launch_settings.rs).
V41_ENGRAM_MODEL=deepseek-ai/DeepSeek-V4.1-Flash-1214
V41_ENGRAM_MODEL_REVISION=8108c1f477ea07125394e8be834696f6f9b13cfe
# The dSpark source of a V4.1 FITQ 2.0 package (V41_FITQ_DSPARK in launch_settings.rs) and the shards that hold it
# (v41_catalog/drafter.rs).
V41_FITQ_DSPARK_MODEL=$V41_ENGRAM_MODEL
V41_FITQ_DSPARK_MODEL_REVISION=$V41_ENGRAM_MODEL_REVISION
V41_FITQ_DSPARK_SHARDS=(model-000{44,45,46}-of-00048.safetensors)
# The same for a Hy4-flash FITQ 2.0 checkpoint (HY4_FLASH_ENGRAM).
HY4_FLASH_ENGRAM_MODEL=wrldsuksgo2mars/Hy4-flash-EXL3-K4-MC
HY4_FLASH_ENGRAM_MODEL_REVISION=cc72179113573d751ed3245e3e58d3640694378d

# The worker and coordinator must admit the same live rows, including decoder
# replay. Fail closed if the Rust registry stops being literal declarations.
release_v41_expert_capacity() {
  local registry="${repo_root:?}/rust/crates/cuteafd-core/src/coordinator_programs.rs"
  python3 - "$registry" "$@" <<'PYROWS'
import pathlib, re, sys
source = pathlib.Path(sys.argv[1]).read_text()
def literal(name, shape):
    declarations = re.findall(r'^pub const ' + name + r':.*$', source, re.M)
    if len(declarations) != 1:
        raise ValueError(f'missing or duplicate row registry constant {name}')
    match = re.fullmatch(r'pub const ' + name + shape, declarations[0])
    if match is None:
        raise ValueError(f'nonliteral row registry constant {name}')
    return match.group(1)
try:
    names = ('PREFILL_MIN_ROWS', 'PREFILL_MAX_ROWS', 'LIVE_MIN_ROWS', 'DECODER_REPLAY_ROWS')
    low, high, floor, replay = (int(literal('V41_' + name, r': u32 = ([0-9]+);')) for name in names)
    capacities = [int(x) for x in literal('V41_SERVING_AOT_ROWS',
        r': \[u32; 3\] = \[([0-9]+, [0-9]+, [0-9]+)\];').split(', ')]
    if not (0 < low <= floor <= high and 0 < replay <= high
            and capacities == sorted(set(capacities)) and capacities[-1] >= high
            and all(0 < x <= 0xffffffff for x in [low, high, floor, replay, *capacities])):
        raise ValueError('invalid row registry geometry')
    if not sys.argv[2:]:
        raise ValueError('missing prefill chunk')
    for text in sys.argv[2:]:
        if not re.fullmatch(r'[0-9]+', text) or not low <= int(text) <= high:
            raise ValueError(f'prefill chunk must be in {low}..{high}: {text}')
        required = max(int(text), floor, replay)
        print(next(rows for rows in capacities if rows >= required))
except (ValueError, StopIteration) as error:
    sys.exit(f'V4.1 row registry: {error}')
PYROWS
}

release_validate_wip_instance() {
  [[ -z "${WIP_INSTANCE:-}" || "$WIP_INSTANCE" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$ ]] ||
    release_die "WIP_INSTANCE must be [A-Za-z0-9_.-], starting with a letter or digit (max 41 characters)"
}

release_validate_wip_root() {
  [[ -n "${WIP_ROOT:-}" ]] || return 0
  release_validate_path_setting WIP_ROOT "$WIP_ROOT"
  local parent resolved
  parent="$(cuteafd_cache_root)/builds"
  resolved="$(realpath -m "$WIP_ROOT")"
  if [[ "$WIP_ROOT" == "$parent/"* && "$resolved" == "$(realpath -m "$parent")/"* ]]; then
    return 0
  fi
  release_die "WIP_ROOT must be under $parent/"
}

release_wip_container() {
  release_validate_wip_instance
  case "$1" in coordinator|spark-expert) ;; *) release_die "invalid WIP container role: $1" ;; esac
  printf 'cuteafd-%s-wip%s' "$1" "${WIP_INSTANCE:+-$WIP_INSTANCE}"
}

# New coordinator jobs export the exact CLI that launched them. Legacy jobs
# and workers (no coordinator DB) retain existing GC checks. For remote jobs
# declare each slot with job run --wip-slot before dispatch.
release_register_wip_slots() {
  [[ -n "${PEERSWARM_WIP_REGISTRAR:-}" && "${dry_run:-0}" == 0 ]] || return 0
  local name
  local -a args=() slots=()
  if [[ -n "${WIP_ROOT:-}" ]]; then
    args+=(--root-path "$WIP_ROOT")
  fi
  for name in "$@"; do
    [[ -z "$name" ]] || slots+=("${WIP_INSTANCE:+$WIP_INSTANCE/}$name")
  done
  ((${#slots[@]})) || return 0
  "$PEERSWARM_WIP_REGISTRAR" --root "${PEERSWARM_ROOT:?}" job register-wip "${args[@]}" -- "${slots[@]}" ||
    release_die "failed to register WIP slots for job ${PEERSWARM_JOB_ID:-unknown}"
}

# The host slot index finds the producing instance even when the launch config
# omits it. Old slots without an index retain the legacy unnamed container.
release_wip_slot_instance() {
  local slot="$1" slots_dir="$(cuteafd_cache_root)/wip-slots" metadata recorded
  metadata="$slots_dir/$1.json"
  [[ "$slot" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]] || release_die "invalid WIP slot: $slot"
  release_validate_wip_instance
  if [[ -n "${WIP_INSTANCE:-}" ]]; then
    metadata="$slots_dir/$WIP_INSTANCE/$slot.json"
  fi
  if [[ -f "$metadata" ]]; then
    recorded="$(python3 - "$metadata" "$slot" <<'PYMETA'
import json, sys
m = json.load(open(sys.argv[1]))
assert m['slot'] == sys.argv[2] and isinstance(m['wip_instance'], str)
print(m['wip_instance'])
PYMETA
)" || release_die "invalid WIP slot metadata: $metadata"
    [[ -z "${WIP_INSTANCE:-}" || "$WIP_INSTANCE" == "$recorded" ]] ||
      release_die "WIP slot $slot belongs to instance $recorded, not $WIP_INSTANCE"
    WIP_INSTANCE="$recorded"
    release_validate_wip_instance
  fi
  release_register_wip_slots "$slot"
  WIP_LAYOUT_SLOT="${WIP_INSTANCE:+$WIP_INSTANCE/}$slot"
}

# One staged run layout prefix per serving instance: each launch publishes an
# immutable content-addressed directory (serve-<serving>@<digest>) so staging
# never deletes or replaces files under a live container. Launchers call this
# after release_wip_slot_instance.
release_wip_serving_layout() {
  local serving="${1:-}"
  [[ -z "$serving" || "$serving" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || release_die "invalid serving instance: $serving"
  WIP_LAYOUT_SLOT="$WIP_LAYOUT_SLOT/serve-${serving:-default}"
}

release_record_wip_slot() {
  release_validate_wip_instance
  local item_id="${PEERSWARM_ITEM_ID:-${PEERSWARM_ITEM:-}}"
  local owner="${PEERSWARM_PEER:-}"
  local task="${CUTEAFD_WIP_TASK:-}"
  local revision="${CUTEAFD_WIP_REVISION:-${source_revision:-}}"
  local cloned_from="${CUTEAFD_WIP_CLONED_FROM:-${from_slot:-}}"
  local req_instance="${CUTEAFD_WIP_REQUESTED_INSTANCE:-}"
  local req_slot="${CUTEAFD_WIP_REQUESTED_SLOT:-}"
  local workdir="${repo_root:-$PWD}"
  local branch=""
  if [[ -n "$workdir" && -d "$workdir" ]]; then
    branch="$(git -C "$workdir" symbolic-ref --short HEAD 2>/dev/null || true)"
  fi
  python3 - "$(cuteafd_cache_root)/wip-slots" "$1" "${WIP_INSTANCE:-}" "$item_id" "$workdir" "$branch" \
    "$owner" "$task" "$revision" "$cloned_from" "$req_instance" "$req_slot" <<'PYMETA'
import json, os, pathlib, sys, tempfile
root = pathlib.Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
payload = {'slot': sys.argv[2], 'wip_instance': sys.argv[3]}
raw_item = sys.argv[4].strip()
if raw_item.isdigit():
    payload['item_id'] = int(raw_item)
raw_workdir = sys.argv[5].strip()
if raw_workdir:
    try:
        payload['workdir'] = os.path.realpath(raw_workdir)
    except OSError:
        payload['workdir'] = raw_workdir
raw_branch = sys.argv[6].strip()
if raw_branch:
    payload['branch'] = raw_branch
for idx, key in (
    (7, 'owner'),
    (8, 'task'),
    (9, 'revision'),
    (10, 'cloned_from'),
    (11, 'requested_instance'),
    (12, 'requested_slot'),
):
    val = sys.argv[idx].strip() if len(sys.argv) > idx else ''
    if val and not (key == 'revision' and val == 'unknown'):
        payload[key] = val
with tempfile.NamedTemporaryFile(mode='w', dir=root, delete=False) as f:
    json.dump(payload, f)
    name = f.name
os.replace(name, root / (sys.argv[2] + '.json'))
if sys.argv[3]:
    instance_root = root / sys.argv[3]; instance_root.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=instance_root, delete=False) as f:
        json.dump(payload, f)
        name = f.name
    os.replace(name, instance_root / (sys.argv[2] + '.json'))
PYMETA
}

release_need() {
  command -v "$1" >/dev/null 2>&1 || release_die "required command not found: $1"
}

# --------------------------------------------------------------------------- #
# One SSH option set for the scripted calls to a Spark made by the production
# release paths.
#
# A wrong-owner or world-writable drop-in under /etc/ssh/ssh_config.d/ makes
# OpenSSH abort with "Bad owner or permissions" before any host is contacted, and
# an operator cannot fix that by wrapping only their own interactive ssh: the
# internal calls are made by these scripts. CUTEAFD_RELEASE_SSH_CONFIG therefore
# resolves one option set that every site shares. Stock resolution is the default
# because a build or serving host's ~/.ssh/config legitimately carries the host
# aliases and identity files that reach the Sparks; BatchMode is always forced so a
# prompt can never stall an unattended build or a readiness poll.
#
# The contract covers the release pipeline end to end, so that one setting cannot
# be honored on the way in and ignored on the way out:
#   ./build.sh                        build, sync and the remote expert legs
#   ./run.sh                          preflight, launch, readiness, EXIT teardown
#   ./stop.sh, release_stop_*         container teardown
#   ./push-containers.sh              publishing the Spark image from SPARK_0_HOST
# The standalone NOT-LAUNCH-READY harness wip.sh is deliberately outside this
# contract. It keeps its own ssh forms (per-host bind addresses, argv rendered
# into a command string) and is not release-pipeline-verified.
#
# These are declarations only: nothing here changes behavior until a script calls
# release_configure_ssh_transport or release_ssh, so a script that keeps its own
# ssh calls is untouched by sourcing this file.
# --------------------------------------------------------------------------- #

# A setting that reaches a remote shell command string, a Docker bind source or an
# rsync `host:path` spec is accepted only as a canonical absolute path over this
# small conservative alphabet: a whitelist rather than a metacharacter blacklist, so
# a quote, backslash, tilde, colon or brace is refused outright instead of being
# trusted to survive one more layer of quoting. Colon matters twice - it also
# splits an rsync remote spec, so allowing it would let a value name another host.
# Dot segments are rejected separately, because the alphabet allows dots and
# `/a/../b` is a traversal. Values are refused, never rewritten: the path a build
# reports must be the path it mounts.
release_canonical_path='^/[A-Za-z0-9._+-]+(/[A-Za-z0-9._+-]+)*$'

release_path_has_no_dot_segment() {
  local segment
  local -a parts
  IFS='/' read -ra parts <<<"$1"
  for segment in ${parts[@]+"${parts[@]}"}; do
    [[ "$segment" != "." && "$segment" != ".." ]] || return 1
  done
  return 0
}

# Validate one setting. NAME is the variable as the operator wrote it. An empty
# value is always acceptable: each caller decides what its own default is.
release_validate_path_setting() {
  local name="$1" value="$2"
  [[ -n "$value" ]] || return 0
  if [[ ! "$value" =~ $release_canonical_path ]] || ! release_path_has_no_dot_segment "$value"; then
    release_die "$name must be a canonical absolute path over letters, digits, dot, underscore, plus and minus - no spaces, dot segments, trailing slashes, . or .. segments or shell metacharacters - got: $value"
  fi
}

# True when CHILD is `path` itself or below it, compared a component at a time.
release_path_within() {
  local child="$1" parent="$2"
  [[ "$child" == "$parent" || "$child" == "$parent"/* ]]
}

# Declared empty up front so a `set -u` caller can read them while building its own
# rsync or docker arguments; they only carry real values after
# release_configure_ssh_transport has run. Sourcing this file still changes no
# behavior: nothing is resolved and nothing is exported here.
release_ssh_config=''
release_rsh=''
release_ssh_opts=()
_release_ssh_transport_configured=''

# Resolve the transport once per process. Idempotent, because a script may call it
# at start-up to fail early on a bad value and still be reached through a helper
# that guards itself. The first resolution wins on purpose: switching option sets
# halfway through a build or a readiness poll would send later calls somewhere else.
release_configure_ssh_transport() {
  [[ -z "$_release_ssh_transport_configured" ]] || return 0
  release_ssh_config="${CUTEAFD_RELEASE_SSH_CONFIG-}"
  release_validate_path_setting CUTEAFD_RELEASE_SSH_CONFIG "$release_ssh_config"
  release_ssh_opts=(-o BatchMode=yes)
  if [[ -n "$release_ssh_config" ]]; then
    release_ssh_opts+=(-F "$release_ssh_config")
    release_rsh="ssh -o BatchMode=yes -F $release_ssh_config"
  else
    release_rsh='ssh -o BatchMode=yes'
  fi
  # rsync and rdmasync read this natively, so child scripts inherit the transport
  # without being rewritten. Note that "-F" inside an rsh string is an ssh option:
  # as a bare rsync argument it would mean --filter=dir-merge instead.
  export RSYNC_RSH="$release_rsh"
  _release_ssh_transport_configured=1
}

# The canonical cache root on a Spark, build seed or maxq, relative to that host's
# own $HOME: the same <checkout>/peerswarm.state/caches layout as raptor's
# (scripts/lib/cuteafd_paths.py REMOTE_CACHE_ROOT is the Python twin). Every
# remote default path derives from it.
release_remote_cache_rel() {
  printf '%s\n' 'Developer/cuteafd/peerswarm.state/caches'
}

# The same root as unexpanded shell text, so the remote shell expands $HOME: pass
# it as an ssh argument or embed it in a remote command string, never expand it here.
release_remote_cache_root() {
  printf '%s\n' "\$HOME/$(release_remote_cache_rel)"
}

# release_remote_cache_path HOST [RELATIVE]: the canonical cache root, or a path
# under it, as an absolute path resolved on HOST from HOST's own $HOME (uids and
# homes differ between hosts). Fails closed when HOST cannot answer.
release_remote_cache_path() {
  local host="$1" relative="${2:-}" path
  path="$(release_ssh "$host" "printf '%s\\n' \"$(release_remote_cache_root)${relative:+/$relative}\"")" ||
    release_die "$host: cannot resolve the remote cache root"
  [[ "$path" == /*"/$(release_remote_cache_rel)${relative:+/$relative}" ]] ||
    release_die "$host: unexpected remote cache path: ${path:-<empty>}"
  printf '%s\n' "$path"
}

# release_remote_wip_rel: this instance's WIP root relative to <cache root>/builds,
# the part every host shares. WIP_ROOT names <this host's cache root>/builds/<rel>
# (as release_validate_wip_root admits); on a Spark or seed the same <rel> sits
# under that host's own canonical root, whatever its HOME. Any other WIP_ROOT has
# no remote counterpart and is refused. Unset, the default wip[-WIP_INSTANCE].
# cuteafd_paths.py builds_rel is the Python twin.
release_remote_wip_rel() {
  if [[ -z "${WIP_ROOT:-}" ]]; then
    printf '%s\n' "wip${WIP_INSTANCE:+-$WIP_INSTANCE}"
    return 0
  fi
  local parent
  parent="$(cuteafd_cache_root)/builds"
  if [[ "$WIP_ROOT" == "$parent"/?* ]]; then
    printf '%s\n' "${WIP_ROOT#"$parent"/}"
    return 0
  fi
  release_die "WIP_ROOT $WIP_ROOT is not under $(cuteafd_cache_root)/builds/, so it names no WIP root on a Spark or seed"
}

# release_remote_wip_root: WIP_ROOT as a Spark or seed resolves it, as unexpanded
# shell text for that host's shell (see release_remote_cache_root); __default__
# when no WIP_ROOT is set, so the host applies its own default (an existing
# container's mount, else the canonical default).
release_remote_wip_root() {
  if [[ -z "${WIP_ROOT:-}" ]]; then
    printf '%s\n' __default__
    return 0
  fi
  local rel
  rel="$(release_remote_wip_rel)" || exit 2
  printf '%s\n' "$(release_remote_cache_root)/builds/$rel"
}

release_ssh() {
  release_configure_ssh_transport
  # The guarded expansion is deliberate: on bash 4.2 an empty "${array[@]}" aborts
  # under `set -u`, and this function is reached from EXIT traps and readiness polls
  # where dying silently would hide a real failure.
  ssh ${release_ssh_opts[@]+"${release_ssh_opts[@]}"} "$@"
}

# Build and publication check the same frozen requirements on both hosts.
# Keep them out of argv, including the command string assembled by ssh. The
# Spark may have no checkout, so send the checker first, separated from its
# JSON input by a NUL (never valid Python source). Both callers set pipefail.
release_check_image_inventory_coordinator() {
  local checker="$repo_root/scripts/build/release-scope.py"
  python3 "$checker" check-image --role coordinator \
    --image "$COORDINATOR_DOCKER_INFERENCE" --requirements - \
    --scratch "$(cuteafd_cache_root)/builds/release-inventory" <<<"$release_scope_requirements"
}

release_check_image_inventory_spark() {
  local host="$1" checker="$repo_root/scripts/build/release-scope.py"
  { cat "$checker" && printf '\0%s\n' "$release_scope_requirements"; } |
    release_ssh "$host" python3 -c "'import io, sys
source, payload = sys.stdin.buffer.read().split(bytes(1), 1)
sys.stdin = io.StringIO(payload.decode())
exec(source)'" check-image --role expert \
      --image "$SPARK_EXPERT_DOCKER_INFERENCE" --requirements - \
      --scratch "$(release_remote_cache_root)/builds/release-inventory"
}

release_check_image_inventories() {
  local host="$1"
  release_check_image_inventory_coordinator || return
  release_check_image_inventory_spark "$host"
}

# One boot-keyed idle sample per configured rank. Dry-run is an offline plan.
release_spark_memory_samples() {
  local host sample rows='[]'
  local -A measured=()
  for host in "$@"; do
    [[ -n "$host" ]] || release_die "missing Spark host entry while probing live Spark memory samples"
    if [[ -n "${measured[$host]-}" ]]; then
      sample="${measured[$host]}"
    else
      sample="$(release_ssh -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 "$host" python3 -I - \
        < "$(dirname "${BASH_SOURCE[0]}")/../launch/spark-memory-probe.py")" ||
        { release_die "cannot measure idle Spark memory on $host; ${restart_stopped:+old workers were stopped; }stop workers first"; return 1; }
      measured[$host]="$sample"
    fi
    rows="$(jq -cer --arg host "$host" --argjson sample "$sample" \
      '. + [$sample + {host: $host}]' <<<"$rows")" || return 1
  done
  printf '%s\n' "$rows"
}

# Bulk transfers that touch a host without RoCE (a build seed on 10 GbE only)
# use AES-GCM (hardware-accelerated on x86-64 and GB10), no ssh compression
# (zstd compresses the payload where it pays) and, when ADDR is given, the
# host's directly attached LAN address instead of a slower name route; the
# host key is still checked under HOST's own name.
release_bulk_ssh_opts=(-c aes128-gcm@openssh.com -o Compression=no)
# release_gpu_device_args UUID: the docker run arguments that expose one GPU.
# The one place a container's GPU binding is spelled; it is CDI (see cdi-gpus.sh).
source "$(dirname "${BASH_SOURCE[0]}")/cdi-gpus.sh"
release_gpu_device_args() {
  cuteafd_cdi_gpu_args "$1" || return 1
  printf '%s\n' "${CUTEAFD_CDI_ARGS[@]}"
}
# Dual-use GB10 build seeds (`capacity = 3` counting build slots + companion
# `HOST-gpu` lock): kakapo and cassowary are on the 200G RoCE fabric as full
# serving Sparks (ranks 6–7) and remain preferred 3-slot build seeds for
# `wip.sh --seed kakapo|cassowary` (`--pool lan_seeds`).
# Keep in sync with scripts/hw/peerswarm_resource.py LAN_SEEDS and
# scripts/bench/wip-cards.py SEED_HOSTS (a script test checks).
release_lan_seed_hosts=(kakapo cassowary)
release_is_lan_seed() {
  [[ " ${release_lan_seed_hosts[*]} " == *" $1 "* ]]
}
# release_host_has_rdma HOST: HOST is on the RoCE fabric: at least one RDMA port
# is ACTIVE.
release_host_has_rdma() {
  release_ssh "$1" 'grep -qsx "4: ACTIVE" /sys/class/infiniband/*/ports/*/state'
}
# release_bulk_ssh HOST ADDR ARGS...: one bulk ssh leg (ADDR may be empty).
release_bulk_ssh() {
  local host="$1" addr="$2"
  shift 2
  local -a route=()
  [[ -z "$addr" || "$addr" == "$host" ]] || route=(-o "HostName=$addr" -o "HostKeyAlias=$host")
  release_ssh "${release_bulk_ssh_opts[@]}" ${route[@]+"${route[@]}"} "$host" "$@"
}

release_model_list_matches() {
  local model_id="$1"
  local full_model_id="${model_id}-full"
  jq -e \
    --arg model_id "$model_id" \
    --arg full_model_id "$full_model_id" \
    '.object == "list"
      and (.data | type == "array")
      and ([.data[]? | select(.id == $model_id)] | length == 1)
      and ([.data[]? | select(.id == $full_model_id)] | length == 1)' \
    >/dev/null 2>&1
}

# Provision a reusable owned 0600 secret without putting its value in argv.
release_prepare_secret() {
  python3 - "$1" "$2" "${3:-reuse}" <<'PYSECRET'
import os
from pathlib import Path
import secrets
import stat
import sys
import tempfile
root = Path(sys.argv[1])
root.mkdir(mode=0o700, parents=True, exist_ok=True)
if root.is_symlink() or root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o022:
    raise SystemExit('secret directory must be owned by this user and not writable by others')
if sys.argv[2] == 'secret' and stat.S_IMODE(root.stat().st_mode) != 0o700:
    raise SystemExit('console secret directory must have mode 0700')
path = root / sys.argv[2]
if path.exists() or path.is_symlink():
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, 'r') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o600:
            raise SystemExit('secret must be an owned regular file with mode 0600')
        key = stream.read().rstrip('\r\n')
        if not key or any(not 33 <= ord(c) <= 126 for c in key):
            raise SystemExit('secret file is invalid')
        if sys.argv[2] == 'secret' and (len(key) != 64 or any(c not in '0123456789abcdef' for c in key)):
            raise SystemExit('console secret must be 32 random bytes encoded as hex')
fd, temporary = tempfile.mkstemp(prefix='.' + sys.argv[2] + '-', dir=root)
try:
    with os.fdopen(fd, 'w') as stream:
        stream.write(secrets.token_hex(32) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    if sys.argv[3] == 'rotate':
        # Preserve the inode: a running container's read-only bind mount sees rotation.
        fd = os.open(path, os.O_WRONLY | os.O_TRUNC | os.O_NOFOLLOW)
        with os.fdopen(fd, 'w') as stream:
            stream.write(Path(temporary).read_text())
            stream.truncate()
            stream.flush()
            os.fsync(stream.fileno())
    else:
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
finally:
    os.unlink(temporary)
print(path)
PYSECRET
}
release_console_supported() {
  local image="$1" wip_binary="${2:-}"
  if [[ -n "$wip_binary" ]]; then
    docker run --rm --network none --mount "type=bind,src=$wip_binary,dst=/opt/cuteafd-console-probe,readonly" \
      --entrypoint /opt/cuteafd-console-probe "$image" serve-native --help 2>/dev/null | grep -q -- '--console-secret-file'
  else
    [[ "$(docker image inspect --format '{{index .Config.Labels "org.cuteafd.console-gate"}}' "$image" 2>/dev/null)" == 1 ]]
  fi
}
# The coordinator's usage folder. CUTEAFD_USAGE_DIR names another one, such as a new one per benchmark run.
release_usage_dir() {
  local dir="${CUTEAFD_USAGE_DIR:-$HOME/.cache/cuteafd/instances/${1:-default}/usage}"
  [[ "$dir" == /* && "$dir" != *[:,]* ]] || release_die "CUTEAFD_USAGE_DIR must be an absolute path without ':' and ','"
  printf '%s' "$dir"
}
release_prepare_console() {
  CONSOLE_SECRET_FILE="$(release_prepare_secret "$HOME/.cache/cuteafd/console" secret)" || release_die "could not provision console secret"
  USAGE_DIR="$(release_usage_dir "${1:-}")" || exit 2
  mkdir -p "$USAGE_DIR"
  chmod 700 "$USAGE_DIR"
}
release_print_console_link() {
  # The only intentional disclosure is an interactive terminal, never a
  # redirected log (bench harnesses and agents capture launcher stdout).
  local base="${CONSOLE_URL:-$1}"
  if [[ -t 1 || "${CUTEAFD_PRINT_CONSOLE_LINK:-}" == 1 ]]; then
    printf 'console unlock: %s/console/unlock?token=%s\n' "${base%/}" "$(tr -d '\r\n' <"$CONSOLE_SECRET_FILE")"
  else
    printf 'console unlock: %s/console/unlock?token=<contents of %s>\n' "${base%/}" "$CONSOLE_SECRET_FILE"
  fi
}

# The shell line that prints this host's console unlock link, for pages and logs
# (never the secret itself): run it on the host that launched the server.
release_console_link_command() {
  local base="${CONSOLE_URL:-$1}" file="${CONSOLE_SECRET_FILE/#$HOME/\~}"
  printf 'echo "%s/console/unlock?token=$(cat %s)"' "${base%/}" "$file"
}

# API keys are opt-in (API_KEY_FILE); the benchmark runs on the console cookie.
release_prepare_api_key() {
  local enabled="${1:-off}" instance="${2:-default}"
  case "$enabled" in
    on|off) ;;
    *) release_die "ENABLE_BENCH must be on or off" ;;
  esac
  if [[ -n "${API_KEY_FILE:-}" ]]; then
    [[ -f "$API_KEY_FILE" && -r "$API_KEY_FILE" ]] || release_die "API_KEY_FILE must name a readable file"
  fi
}

# release_probe_url ADDR: the URL readiness probes reach a server listening on
# ADDR (HOST:PORT). A wildcard or empty host is reached on loopback; any other
# host is the only address the server binds, so loopback would never answer.
release_probe_url() {
  local addr="$1" host
  host="${addr%:*}"
  case "$host" in ""|0.0.0.0|"::"|"[::]") host=127.0.0.1 ;; esac
  printf 'http://%s:%s' "$host" "${addr##*:}"
}

release_api_curl() {
  if [[ -n "${API_KEY_FILE:-}" ]]; then
    # Keep the key out of argv/process listings. Health probes do not need it.
    printf 'Authorization: Bearer %s\n' "$(tr -d '\r\n' <"$API_KEY_FILE")" |
      curl --header @- "$@"
  else
    curl "$@"
  fi
}

release_api_advertises_model() {
  local url="$1"
  local model_id="$2"
  release_api_curl -fsS "$url/v1/models" 2>/dev/null |
    release_model_list_matches "$model_id"
}

release_native_model_list_matches() {
  local model_id="$1"
  jq -e \
    --arg model_id "$model_id" \
    '.object == "list"
      and (.data | type == "array")
      and ([.data[]? | select(.id == $model_id)] | length == 1)' \
    >/dev/null 2>&1
}

release_api_advertises_native_model() {
  local url="$1"
  local model_id="$2"
  release_api_curl -fsS "$url/v1/models" 2>/dev/null |
    release_native_model_list_matches "$model_id"
}

release_validate_model_list_file() {
  local path="$1"
  local model_id="$2"
  release_model_list_matches "$model_id" <"$path" ||
    release_die "API model list does not advertise exact configured identities: $model_id and ${model_id}-full"
}

release_trim() {
  local value="$1"
  value="${value#"${value%%[![:space:]]*}"}"
  value="${value%"${value##*[![:space:]]}"}"
  printf '%s' "$value"
}

# Resolve independently on each Docker host. Dry runs check syntax only.
release_kernel_cache() {
  local cache="${CUTEAFD_KERNEL_CACHE_DIR:-}"
  if [[ -z "$cache" ]]; then
    if [[ "${XDG_CACHE_HOME:-}" == /* ]]; then
      cache="$XDG_CACHE_HOME/cuteafd/kernels"
    elif [[ "${HOME:-}" == /* ]]; then
      cache="$HOME/.cache/cuteafd/kernels"
    else
      release_die "set an absolute HOME, XDG_CACHE_HOME or CUTEAFD_KERNEL_CACHE_DIR for the kernel cache"
    fi
  fi
  # --mount must name one existing directory. Never let Docker create the
  # source as root. Keep this independent of instances, slots and releases.
  while [[ "$cache" == */ ]]; do cache="${cache%/}"; done
  [[ "$cache" == /* && "$cache" != *,* && "$cache" != *'"'* &&
     "$cache" != *$'\n'* && "$cache" != *$'\r'* &&
     "$cache/" != */./* && "$cache/" != */../* ]] ||
    release_die "CUTEAFD_KERNEL_CACHE_DIR must be an absolute directory without dot segments, commas, quotes or line breaks"
  if [[ "${1:-}" == --prepare ]]; then
    [[ ! -L "$cache" ]] || release_die "kernel cache must be a directory, not a symlink: $cache"
    (umask 077; mkdir -p -- "$cache") || release_die "cannot create kernel cache $cache"
    release_require_owned_state "$cache"
    release_require_writable_state --allow-read-only-files "$cache" || release_die "cannot use kernel cache $cache"
  fi
  printf '%s\n' "$cache"
}

# Evaluate on the host that starts the container: Spark and coordinator UIDs
# can differ. Ship the cache helper and both state guards to worker shells.
release_serving_docker_args() {
  local user group primary_group cache target=/var/cache/cuteafd/kernels
  cache="$(release_kernel_cache --prepare)" || exit 2
  local sparknest_run="${CUTEAFD_SPARKNEST_RUN_DIR:-/srv/sparknest/run}"
  local fuse_root="${CUTEAFD_FUSE_SYSFS_ROOT:-/sys/fs/fuse/connections}"
  local -a groups=()
  user="$(id -un)"
  primary_group="$(id -g)"
  read -ra groups <<<"$(id -G)"
  RELEASE_SERVING_ARGS=(--init --user "$(id -u):$(id -g)"
    -e "USER=$user" -e "LOGNAME=$user" -e HOME=/tmp/cuteafd-home
    --mount "type=bind,src=$cache,dst=$target" -e "CUTEAFD_KERNEL_CACHE_DIR=$target"
    -e HF_HOME=/hf -e CUTEAFD_BENCH_DIR=/run/cuteafd/bench
    -e TORCH_EXTENSIONS_DIR=/tmp/cuteafd-home/torch-extensions
    -e XDG_CACHE_HOME=/tmp/cuteafd-home/.cache
    -e TRITON_CACHE_DIR=/tmp/cuteafd-home/triton
    -e TORCHINDUCTOR_CACHE_DIR=/tmp/cuteafd-home/torchinductor)
  # ADR-052's dedicated directory survives socket replacement on daemon restart.
  # Never create it here: absent storage stays unknown without root-owned state.
  if [[ -d "$sparknest_run" ]]; then
    RELEASE_SERVING_ARGS+=(--mount type=bind,src="$sparknest_run",dst=/srv/sparknest/run,readonly)
  fi
  # FUSE connection limits (max_background): mapped tables read from a remote
  # FUSE copy keep at most that many reads in flight. Read-only, host uid owned.
  if [[ -d "$fuse_root" ]]; then
    RELEASE_SERVING_ARGS+=(--mount type=bind,src="$fuse_root",dst=/sys/fs/fuse/connections,readonly)
  fi
  # Docker's numeric --user otherwise drops groups used by host access checks.
  for group in "${groups[@]}"; do
    [[ "$group" == "$primary_group" ]] || RELEASE_SERVING_ARGS+=(--group-add "$group")
  done
  # spark-attic (GB10 display carveout, #2546), the project's stock interface:
  # its socket directory and key read-only at their own paths (or the documented
  # SPARK_ATTIC_SOCK / SPARK_ATTIC_KEY_FILE overrides), plus the socket's own
  # group, so a non-root container connects where the operator applied the
  # documented --socket-group step. A root-only install still mounts; the
  # worker then refuses with one line naming that step and runs without it.
  local attic_sock="${SPARK_ATTIC_SOCK:-/run/spark-attic/attic.sock}"
  local attic_key="${SPARK_ATTIC_KEY_FILE:-/etc/spark-attic/key}" attic_gid
  if [[ "${SPARK_CARVEOUT:-auto}" != off && -S "$attic_sock" && -f "$attic_key" ]]; then
    RELEASE_SERVING_ARGS+=(--mount "type=bind,src=$(dirname "$attic_sock"),dst=$(dirname "$attic_sock"),readonly"
      --mount "type=bind,src=$attic_key,dst=$attic_key,readonly"
      -e "SPARK_ATTIC_SOCK=$attic_sock" -e "SPARK_ATTIC_KEY_FILE=$attic_key")
    attic_gid="$(stat -c %g "$attic_sock" 2>/dev/null || true)"
    if [[ "$attic_gid" =~ ^[0-9]+$ && "$attic_gid" != 0 && "$attic_gid" != "$primary_group" ]] &&
        [[ " ${groups[*]} " != *" $attic_gid "* ]]; then
      RELEASE_SERVING_ARGS+=(--group-add "$attic_gid")
    fi
  fi
}

# Shared host stores mounted into the coordinator must be ours: a missing bind
# source is recreated by Docker as root, which a non-root server cannot write.
release_require_owned_state() {
  local path owner
  for path in "$@"; do
    [[ -e "$path" || -L "$path" ]] || continue
    owner="$(stat -c %u "$path")"
    [[ "$owner" == "$(id -u)" && ! -L "$path" ]] || release_die "$path is owned by uid $owner, not $(id -u) (Docker recreates a deleted bind-mount source as root); fix with: sudo chown -R $(id -u):$(id -g) $(printf %q "$path")"
  done
}

# Fail before serving when the server could not update its state. Checks every
# directory descendant, or with --file only that file and its parent (not
# siblings); never changes modes or owners. With --allow-read-only-files a regular
# file we own and can read may be read-only: only for stores whose files are read,
# created or replaced by rename, never updated in place (fidelity references, row
# dumps; not SQLite or appended logs). Shipped to worker shells; no repo dependencies.
release_require_writable_state() {
  python3 - "$@" <<'PYSTATE'
import os
from pathlib import Path
import shlex
import stat
import sys
values = sys.argv[1:]
mode = values.pop(0) if values and values[0] in ('--file', '--allow-read-only-files') else ''
uid = os.getuid()
def refuse(path):
    if not os.path.lexists(path):
        return  # inaccessible child: the state check will flag its parent
    try:
        state, name = os.lstat(path), shlex.quote(str(path))
        target = os.readlink(path) if stat.S_ISLNK(state.st_mode) else None
    except FileNotFoundError:
        return  # removed since it was listed
    if target is not None:
        problem, fix = f'is a symlink to {target}, which is missing or not writable', f'rm {name}'
    else:
        problem = f'is not usable (owner uid {state.st_uid}, mode {stat.S_IMODE(state.st_mode):04o})'
        fix = f'chmod -R u+rwX {name}' if state.st_uid == uid else f'sudo chown -R {uid}:{os.getgid()} {name}'
    raise SystemExit(f'refusing to launch: serving state {path} {problem} by uid {uid}; fix with: {fix}')
def usable(path):
    if os.access(path, os.W_OK | (os.X_OK if path.is_dir() else 0)):
        return True
    try:
        state = path.lstat()
    except FileNotFoundError:
        return True  # another launcher removed a temporary file or pin
    return (mode == '--allow-read-only-files' and stat.S_ISREG(state.st_mode)
            and state.st_uid == uid and os.access(path, os.R_OK))
for value in values:
    root = Path(value)
    paths = [root, root.parent] if mode == '--file' else [root]
    if root.is_dir() and mode != '--file':
        for directory, dirs, files in os.walk(root, onerror=lambda error: refuse(error.filename)):
            paths.extend(Path(directory) / name for name in dirs + files)
    for path in paths:
        if (path.exists() or path.is_symlink()) and not usable(path):
            refuse(path)
PYSTATE
}

# PROFILE / PROFILE_DIR / PROFILE_NCU_*: the switches are documented once, at
# the PROFILE comment in scripts/launch/run-family.sh.
# release_profile_docker_args sets RELEASE_PROFILE_ARGS (docker environment and
# mount arguments, for the coordinator and every Spark worker) in the caller's
# shell, so a bad value stops the launch. Arguments: PROFILE PROFILE_DIR HOST
# [PROFILE_SPARK].
release_profile_switches='census ernie-startup-attribution transport-timing expert-timing expert-routes draft-timing nsys ncu'
# nsys sessions are per container; the window is opened and closed with
# `docker exec <coordinator> nsys start|stop --session=$RELEASE_NSYS_SESSION`.
RELEASE_NSYS_SESSION=cuteafd-profile
release_profile_docker_args() {
  local profile="$1" dir="$2" host="$3" spark="${4-}" switch
  local -a switches=()
  RELEASE_PROFILE_ARGS=()
  if [[ -z "$profile" && -z "$spark" ]]; then
    if [[ -n "$dir" ]]; then
      [[ "$dir" =~ ^/[A-Za-z0-9._/-]+$ && -f "$dir/observer-context.json" ]] || release_die "PROFILE_DIR needs PROFILE, PROFILE_SPARK or a memory observer"
      RELEASE_PROFILE_ARGS+=(-v "$dir:$dir" -e "CUTEAFD_PROFILE_DIR=$dir")
    fi
    return 0
  fi
  if [[ -z "$profile" ]]; then
    # PROFILE_SPARK alone: every container still gets the host name and the
    # shared PROFILE_DIR mount (release_profile_spark_wrapper checks the rest).
    [[ "$dir" =~ ^/[A-Za-z0-9._/-]+$ ]] || release_die "PROFILE_SPARK=$spark needs an absolute PROFILE_DIR (the report goes there)"
    [[ "$host" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || release_die "invalid profile host: $host"
    RELEASE_PROFILE_ARGS+=(-e "CUTEAFD_PROFILE_HOST=$host" -v "$dir:$dir" -e "CUTEAFD_PROFILE_DIR=$dir")
    return 0
  fi
  [[ "$profile" =~ ^[a-z-]+(,[a-z-]+)*$ ]] ||
    release_die "PROFILE must be a comma list of: ${release_profile_switches// /, }"
  IFS=, read -ra switches <<<"$profile"
  for switch in "${switches[@]}"; do
    case "$switch" in
      census) RELEASE_PROFILE_ARGS+=(-e CUTEAFD_GRAPH_CENSUS=1 -e 'RUST_LOG=info,cuteafd::graph_capture=debug'
        -e CUTEAFD_STARTUP_MEMORY_PROBE=1) ;;
      ernie-startup-attribution) RELEASE_PROFILE_ARGS+=(-e CUTEAFD_ERNIE_STARTUP_ATTRIBUTION=1) ;;
      transport-timing) RELEASE_PROFILE_ARGS+=(-e CUTEAFD_PROTOCOL_V2_TCP_TIMING=1) ;;
      expert-timing) RELEASE_PROFILE_ARGS+=(-e CUTEAFD_EXPERT_TIMING=1) ;;
      expert-routes) [[ -n "$dir" ]] || release_die "PROFILE=expert-routes needs PROFILE_DIR (the route log goes there)"
        RELEASE_PROFILE_ARGS+=(-e CUTEAFD_EXPERT_ROUTES=1) ;;
      draft-timing) RELEASE_PROFILE_ARGS+=(-e CUTEAFD_DRAFT_TIMING=1) ;;
      # Process wrappers (release_profile_wrapper); Spark workers take PROFILE_SPARK.
      nsys|ncu) [[ -n "$dir" ]] || release_die "PROFILE=$switch needs PROFILE_DIR (the report goes there)" ;;
      *) release_die "unknown PROFILE switch $switch (known: ${release_profile_switches// /, })" ;;
    esac
  done
  [[ ",$profile," != *,nsys,* || ",$profile," != *,ncu,* ]] || release_die "PROFILE takes nsys or ncu, not both"
  [[ "$host" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || release_die "invalid profile host: $host"
  RELEASE_PROFILE_ARGS+=(-e "CUTEAFD_PROFILE_HOST=$host")
  if [[ -n "$dir" ]]; then
    [[ "$dir" =~ ^/[A-Za-z0-9._/-]+$ ]] || release_die "PROFILE_DIR must be an absolute directory"
    RELEASE_PROFILE_ARGS+=(-v "$dir:$dir" -e "CUTEAFD_PROFILE_DIR=$dir")
  fi
}

# With PROFILE=expert-routes, coordinator only: PROFILE_EXPERT_INPUT_SAMPLE=N
# saves the MoE input rows of the first N serving layer-steps (default 64, 0 =
# none); PROFILE_EXPERT_ROUTE_WEIGHTS=on also logs the gate weights of each
# narrow wave (off by default). Sets RELEASE_PROFILE_SAMPLE_ARGS (coordinator
# docker environment). Arguments: PROFILE SAMPLE WEIGHTS.
release_profile_sample_args() {
  local profile="$1" sample="$2" weights="${3-}"
  RELEASE_PROFILE_SAMPLE_ARGS=()
  if [[ -n "$sample" ]]; then
    [[ ",$profile," == *,expert-routes,* ]] || release_die "PROFILE_EXPERT_INPUT_SAMPLE needs PROFILE=expert-routes"
    [[ "$sample" =~ ^(0|[1-9][0-9]{0,5})$ ]] || release_die "PROFILE_EXPERT_INPUT_SAMPLE must be 0..999999 layer-steps"
    RELEASE_PROFILE_SAMPLE_ARGS+=(-e "CUTEAFD_EXPERT_INPUT_SAMPLE=$sample")
  fi
  case "$weights" in
    ""|off) ;;
    on) [[ ",$profile," == *,expert-routes,* ]] || release_die "PROFILE_EXPERT_ROUTE_WEIGHTS needs PROFILE=expert-routes"
      RELEASE_PROFILE_SAMPLE_ARGS+=(-e CUTEAFD_EXPERT_ROUTES_WEIGHTS=1) ;;
    *) release_die "PROFILE_EXPERT_ROUTE_WEIGHTS must be on or off" ;;
  esac
}

# Print the profiler to exec. The container calls this with the tool name only,
# so the search is the image's own files. Tests pass a fixture root as $2.
# ncu: /usr/local/bin/ncu, else the newest /opt/nvidia/nsight-compute/*/ncu.
# nsys: /usr/local/bin/nsys, else /usr/local/cuda/bin/nsys, else the newest
# /opt/nvidia/nsight-systems/*/nsys. Version names are dotted numbers, so
# 2026.1.10 beats 2026.1.9.
release_profile_resolve_tool() {
  local tool="$1" root="${2-}" candidate version best="" best_version=""
  local restore_nullglob=0
  local -a stable=() found=()
  case "$tool" in
    ncu) stable=("$root/usr/local/bin/ncu") ;;
    nsys) stable=("$root/usr/local/bin/nsys" "$root/usr/local/cuda/bin/nsys") ;;
    *) printf 'unknown profiler %s\n' "$tool" >&2; return 127 ;;
  esac
  for candidate in "${stable[@]}"; do
    if [[ -f "$candidate" && -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  shopt -q nullglob && restore_nullglob=1
  shopt -s nullglob
  if [[ "$tool" == ncu ]]; then
    found=("$root"/opt/nvidia/nsight-compute/*/ncu)
  else
    found=("$root"/opt/nvidia/nsight-systems/*/nsys)
  fi
  ((restore_nullglob)) || shopt -u nullglob
  for candidate in "${found[@]}"; do
    [[ -f "$candidate" && -x "$candidate" ]] || continue
    version="$(basename "$(dirname "$candidate")")"
    [[ "$version" =~ ^[0-9]+([.][0-9]+)+$ ]] || continue
    if [[ -z "$best" ]]; then
      best="$candidate"
      best_version="$version"
      continue
    fi
    [[ "$version" == "$best_version" ]] && continue
    if [[ "$(printf '%s\n%s\n' "$best_version" "$version" | LC_ALL=C sort -V | tail -n 1)" == "$version" ]]; then
      best="$candidate"
      best_version="$version"
    fi
  done
  if [[ -n "$best" ]]; then
    printf '%s\n' "$best"
    return 0
  fi
  if [[ "$tool" == ncu ]]; then
    printf 'ncu not found: looked for /usr/local/bin/ncu and /opt/nvidia/nsight-compute/*/ncu\n' >&2
  else
    printf 'nsys not found: looked for /usr/local/bin/nsys, /usr/local/cuda/bin/nsys, and /opt/nvidia/nsight-systems/*/nsys\n' >&2
  fi
  return 127
}

# TOOL, then the profiler's arguments, then the served command. exec replaces
# this shell so the profiler receives docker stop's SIGINT.
release_profile_exec() {
  local tool="$1" bin
  shift
  bin="$(release_profile_resolve_tool "$tool")" || exit 127
  exec "$bin" "$@"
}

# Container command for PROFILE_NSYS_CPU=on: BIN is the nsys to run, or - to
# resolve the image's. nsys writes a report without CPU samples and exits 0
# when it cannot open perf events (#1700), so the container refuses to start
# unless nsys's own environment check passes for process-tree sampling.
release_profile_exec_cpu_sampled() {
  local bin="$1" report
  shift
  if [[ "$bin" == - ]]; then bin="$(release_profile_resolve_tool nsys)" || exit 127; fi
  mkdir -p "${HOME:-/tmp}" 2>/dev/null || true
  report="$("$bin" status --environment 2>&1)" || true
  if ! grep -q 'CPU Profiling Environment (process-tree): OK' <<<"$report"; then
    printf '%s\n' "$report" >&2
    printf '%s\n' 'PROFILE_NSYS_CPU=on: nsys cannot sample CPU in this container (the environment check above; perf_event_open needs CAP_PERFMON and kernel.perf_event_paranoid <= 2). Refusing to serve under a profile that would silently have no CPU samples.' >&2
    exit 126
  fi
  exec "$bin" "$@"
}

# Container command: resolve TOOL at start, then exec it with the remaining
# arguments. The caller appends the served command after this argv.
release_profile_container_wrapper() {
  local tool="$1" script
  shift
  script="$(declare -f release_profile_resolve_tool; declare -f release_profile_exec)"
  script+=$'\nrelease_profile_exec "$@"'
  RELEASE_PROFILE_WRAPPER=(/bin/bash -c "$script" release-profile-resolve "$tool" "$@")
}

# First Nsight Systems version measured to trace graph nodes when one graph's
# kernels run on two GPUs (#2094): 2026.2.1 and 2026.3.2 fault, 2026.5.2 passes.
RELEASE_NSYS_CROSS_DEVICE_NODES=2026.5.2
# True when nsys VERSION (X.Y.Z; empty means unknown) is at least that version.
release_nsys_traces_cross_device_nodes() {
  [[ "$1" =~ ^[0-9]+[.][0-9]+[.][0-9]+$ ]] || return 1
  [[ "$(printf '%s\n%s\n' "$RELEASE_NSYS_CROSS_DEVICE_NODES" "$1" | LC_ALL=C sort -V | head -n 1)" == "$RELEASE_NSYS_CROSS_DEVICE_NODES" ]]
}

# Prints the X.Y.Z version of the nsys a profiled coordinator will run: ROOT/nsys
# when PROFILE_NSYS_ROOT is set, otherwise the one IMAGE resolves at start.
# Prints nothing when it cannot be read; callers treat that as unknown.
# Arguments: IMAGE [ROOT].
release_profile_nsys_version() {
  local image="$1" root="${2:-}" script text=""
  if [[ -n "$root" ]]; then
    text="$("$root/nsys" --version 2>/dev/null)" || text=""
  else
    script="$(declare -f release_profile_resolve_tool)"
    script+=$'\nbin="$(release_profile_resolve_tool nsys)" && "$bin" --version'
    text="$(docker run --rm --network none --entrypoint /bin/bash "$image" -c "$script" 2>/dev/null)" || text=""
  fi
  sed -n 's/.*Nsight Systems version \([0-9][0-9]*[.][0-9][0-9]*[.][0-9][0-9]*\).*/\1/p' <<<"$text" | head -n 1
}

# Sets RELEASE_PROFILE_WRAPPER: the argv that goes between the image and the
# served command (`docker run ... IMAGE "${RELEASE_PROFILE_WRAPPER[@]}" cuteafd
# ...`), and RELEASE_PROFILE_WRAPPER_DOCKER_ARGS (docker arguments before the
# image: the profiler replaces the wrapper shell before serving, so `docker stop`
# sends it SIGINT and waits up to 300 s for the report; the cuteafd.graceful-stop
# label makes smoke teardown, release_stop_local_container and
# release_stop_remote_containers use that stop before removing), both empty
# unless PROFILE names nsys or ncu. This is the coordinator's wrapper: a Spark
# role fails closed here (Spark workers take PROFILE_SPARK through
# release_profile_spark_wrapper, and the environment switches from
# release_profile_docker_args). Call after that helper, which has validated
# PROFILE and PROFILE_DIR.
# The profiler binary is not chosen here. The host install and the image install
# differ (the dev image has ncu at /opt/nvidia/nsight-compute/<version>/ncu, which
# may or may not be linked from /usr/local/bin/ncu). The wrapper command resolves
# it when the container starts.
# PROFILE_NSYS_GPU_METRICS adds nsys GPU metrics sampling (clocks, power, DRAM
# and SM activity): `all` samples every GPU the container sees (use this), or an
# index list in nsys's own device order, which is not CUDA's or nvidia-smi's
# (`nsys profile --gpu-metrics-devices=help` lists it).
# PROFILE_NCU_SKIP=N skips the first N launches that match PROFILE_NCU_KERNEL
# (`ncu --launch-skip`), so the replayed ones are past readiness.
# Arguments: PROFILE PROFILE_DIR HOST ROLE NCU_KERNEL NCU_COUNT NCU_SET NSYS_GPU_METRICS NCU_SKIP.
release_profile_wrapper() {
  local profile="$1" dir="$2" host="$3" role="$4" kernel="${5:-}" count="${6:-}" set="${7:-}" metrics="${8:-}" skip="${9:-}"
  RELEASE_PROFILE_WRAPPER=() RELEASE_PROFILE_WRAPPER_DOCKER_ARGS=()
  local wrapped=
  [[ ",$profile," == *,nsys,* ]] && wrapped=nsys
  [[ ",$profile," == *,ncu,* ]] && wrapped=ncu
  if [[ -z "$wrapped" ]]; then
    [[ -z "$kernel$count$set$skip" ]] || release_die "PROFILE_NCU_KERNEL/COUNT/SET/SKIP need PROFILE=ncu"
    [[ -z "$metrics" ]] || release_die "PROFILE_NSYS_GPU_METRICS needs PROFILE=nsys"
    return 0
  fi
  [[ "$role" == coordinator ]] ||
    release_die "PROFILE=$wrapped wraps the coordinator only; a Spark worker takes PROFILE_SPARK (role $role)"
  [[ "$dir" =~ ^/[A-Za-z0-9._/-]+$ ]] || release_die "PROFILE=$wrapped needs an absolute PROFILE_DIR"
  [[ "$host" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || release_die "invalid profile host: $host"
  _release_profile_tool_wrapper PROFILE "$wrapped" "$dir/$wrapped-$host" "$kernel" "$count" "$set" "$skip" "$metrics"
}

# Builds RELEASE_PROFILE_WRAPPER(_DOCKER_ARGS) for one container. KEY is the
# setting family the messages name (PROFILE or PROFILE_SPARK); OUTPUT is the
# report path without its suffix. Arguments: KEY TOOL OUTPUT NCU_KERNEL NCU_COUNT
# NCU_SET NCU_SKIP NSYS_GPU_METRICS.
_release_profile_tool_wrapper() {
  local key="$1" tool="$2" output="$3" kernel="$4" count="$5" set="$6" skip="$7" metrics="$8"
  RELEASE_PROFILE_WRAPPER_DOCKER_ARGS=(--stop-signal SIGINT --stop-timeout 300 --label cuteafd.graceful-stop=1)
  if [[ "$tool" == nsys ]]; then
    [[ -z "$kernel$count$set$skip" ]] || release_die "${key}_NCU_KERNEL/COUNT/SET/SKIP need $key=ncu"
    # Collection starts paused (nsys start/stop through docker exec open and
    # close the window); stopping the session or the container writes the report.
    # PROFILE_NSYS_CPU=on adds CPU call-stack sampling and context switches
    # (host-side stalls: reactor, gather and copy threads); off by default
    # because sampling perturbs host timing.
    # nsys node-level graph tracing faults cudaGraphInstantiate (Xid 31, MMU
    # write fault) on a graph whose kernel nodes run on a second GPU (#2094;
    # oracle: native/tests/v41_cross_device_graph_selftest.py). Measured: 2026.2.1
    # and 2026.3.2 fault, 2026.5.2 passes. A layout that captures such graphs
    # says so in its deployment plan (cross_device_graph_kernels); under an nsys
    # older than RELEASE_NSYS_CROSS_DEVICE_NODES (or of unknown version) it is
    # traced per graph, and an explicit node is refused rather than left to
    # crash at startup.
    local graph_trace="${RELEASE_PROFILE_NSYS_GRAPH_TRACE:-}"
    case "$graph_trace" in
      ''|node|graph) ;;
      *) release_die "${key}_NSYS_GRAPH_TRACE must be node or graph" ;;
    esac
    if [[ "${RELEASE_PROFILE_CROSS_DEVICE_GRAPHS:-}" == true ]]; then
      local nsys_version="${RELEASE_PROFILE_NSYS_VERSION:-}"
      if release_nsys_traces_cross_device_nodes "$nsys_version"; then
        echo "nsys $nsys_version traces graph nodes across coordinator GPUs (fixed in $RELEASE_NSYS_CROSS_DEVICE_NODES, #2094); ${key}_NSYS_GRAPH_TRACE=${graph_trace:-node}" >&2
      else
        local found="nsys ${nsys_version:-of unknown version}"
        [[ "$graph_trace" != node ]] ||
          release_die "${key}_NSYS_GRAPH_TRACE=node is refused: this layout captures CUDA graphs with kernels on both coordinator GPUs, and $found faults when node-level graph tracing instantiates such a graph (#2094; fixed in nsys $RELEASE_NSYS_CROSS_DEVICE_NODES); use graph"
        [[ -n "$graph_trace" ]] ||
          echo "${key}_NSYS_GRAPH_TRACE resolved to graph: this layout captures CUDA graphs with kernels on both coordinator GPUs, which $found faults on under node-level graph tracing (#2094; fixed in nsys $RELEASE_NSYS_CROSS_DEVICE_NODES); graph replays appear as one span each" >&2
        graph_trace=graph
      fi
    fi
    graph_trace="${graph_trace:-node}"
    # CPU sampling opens perf events. The serving seccomp profile and Docker's
    # default both allow perf_event_open only with CAP_PERFMON (or SYS_ADMIN),
    # so the profiled container gets that one capability, and its start command
    # checks that nsys can sample before serving (#1700).
    local cpu=(--sample=none --cpuctxsw=none) cpu_sampled=0
    case "${RELEASE_PROFILE_NSYS_CPU:-}" in
      ''|off) ;;
      on) cpu=(--sample=process-tree --cpuctxsw=process-tree --backtrace=dwarf) cpu_sampled=1 ;;
      *) release_die "${key}_NSYS_CPU must be on or off" ;;
    esac
    local -a nsys_args=(profile --trace=cuda,nvtx,osrt "--cuda-graph-trace=$graph_trace"
      "${cpu[@]}" --start-later=true "--session-new=$RELEASE_NSYS_SESSION"
      "--output=$output" --force-overwrite=true)
    # PROFILE_NSYS_ROOT (dev and profiling only): a host directory holding an
    # `nsys` executable, mounted read-only at its own path and run instead of
    # the image's install (trying a newer Nsight Systems without an image rebuild).
    local nsys_root="${RELEASE_PROFILE_NSYS_ROOT:-}"
    if [[ -n "$nsys_root" ]]; then
      [[ "$nsys_root" =~ ^/[A-Za-z0-9._/-]+$ && -f "$nsys_root/nsys" && -x "$nsys_root/nsys" ]] ||
        release_die "${key}_NSYS_ROOT must be an absolute directory holding an nsys executable"
      RELEASE_PROFILE_WRAPPER=("$nsys_root/nsys" "${nsys_args[@]}")
      RELEASE_PROFILE_WRAPPER_DOCKER_ARGS+=(-v "$nsys_root:$nsys_root:ro")
    else
      release_profile_container_wrapper nsys "${nsys_args[@]}"
    fi
    if ((cpu_sampled)); then
      local cpu_script
      cpu_script="$(declare -f release_profile_resolve_tool; declare -f release_profile_exec_cpu_sampled)"
      cpu_script+=$'\nrelease_profile_exec_cpu_sampled "$@"'
      local cpu_bin=-
      [[ -z "$nsys_root" ]] || cpu_bin="$nsys_root/nsys"
      RELEASE_PROFILE_WRAPPER=(/bin/bash -c "$cpu_script" release-profile-cpu "$cpu_bin" "${nsys_args[@]}")
      RELEASE_PROFILE_WRAPPER_DOCKER_ARGS+=(--cap-add PERFMON)
    fi
    if [[ -n "$metrics" ]]; then
      [[ "$metrics" == all || "$metrics" =~ ^[0-9]+(,[0-9]+)*$ ]] ||
        release_die "${key}_NSYS_GPU_METRICS must be all or an nsys GPU index list (e.g. 0 or 0,1)"
      RELEASE_PROFILE_WRAPPER+=("--gpu-metrics-devices=$metrics")
    fi
    return 0
  fi
  [[ -z "$metrics" ]] || release_die "${key}_NSYS_GPU_METRICS needs $key=nsys"
  [[ -z "${RELEASE_PROFILE_NSYS_CPU:-}" ]] || release_die "${key}_NSYS_CPU needs $key=nsys"
  [[ -z "${RELEASE_PROFILE_NSYS_GRAPH_TRACE:-}" ]] || release_die "${key}_NSYS_GRAPH_TRACE needs $key=nsys"
  [[ -z "${RELEASE_PROFILE_NSYS_ROOT:-}" ]] || release_die "${key}_NSYS_ROOT needs $key=nsys"
  [[ -n "$kernel" ]] || release_die "$key=ncu needs ${key}_NCU_KERNEL (a kernel-name regex); it replays every matched launch"
  [[ "$kernel" != *[[:space:]]* ]] || release_die "${key}_NCU_KERNEL must not contain whitespace"
  count="${count:-20}" set="${set:-full}" skip="${skip:-0}"
  [[ "$count" =~ ^[1-9][0-9]{0,3}$ ]] || release_die "${key}_NCU_COUNT must be 1..9999"
  [[ "$set" =~ ^[a-z_]+$ ]] || release_die "${key}_NCU_SET must be an ncu section set name (e.g. full, basic)"
  [[ "$skip" =~ ^(0|[1-9][0-9]{0,8})$ ]] || release_die "${key}_NCU_SKIP must be 0..999999999 matched launches"
  local -a skip_args=()
  [[ "$skip" == 0 ]] || skip_args=(--launch-skip "$skip")
  release_profile_container_wrapper ncu --kernel-name "regex:$kernel" ${skip_args[@]+"${skip_args[@]}"} \
    --launch-count "$count" --set "$set" \
    --graph-profiling node --target-processes all --export "$output" --force-overwrite
}

# PROFILE_SPARK=nsys|ncu wraps the expert worker of each Spark rank listed in
# PROFILE_SPARK_RANKS (comma list, default 0: every profiled rank perturbs the
# exchange) the way PROFILE wraps the coordinator, independently of it: same
# in-container binary resolution, host user, no capabilities, graceful-stop
# label. Reports are PROFILE_DIR/<tool>-HOST-rankR.<nsys-rep|ncu-rep> on the
# Spark. nsys starts paused under session cuteafd-profile in the worker container
# (`ssh HOST docker exec WORKER nsys start|stop --session=cuteafd-profile`);
# PROFILE_SPARK_NSYS_GPU_METRICS samples the GB10 (all, or nsys's index list).
# ncu replays PROFILE_SPARK_NCU_COUNT (default 20) launches matching the required
# regex PROFILE_SPARK_NCU_KERNEL after skipping PROFILE_SPARK_NCU_SKIP matching
# launches (default 0), collecting PROFILE_SPARK_NCU_SET (default full); its
# report is written when the worker stops (`docker stop`, never `rm -f`).
# Sets RELEASE_PROFILE_WRAPPER(_DOCKER_ARGS) for RANK, empty when RANK is not
# selected; an empty RANK only validates. Every value is checked on every call,
# so the first call stops a bad launch before any worker starts.
# Arguments: PROFILE_SPARK RANKS PROFILE_DIR HOST RANK WORLD NCU_KERNEL NCU_COUNT
# NCU_SET NCU_SKIP NSYS_GPU_METRICS.
release_profile_spark_wrapper() {
  local tool="$1" ranks="$2" dir="$3" host="$4" rank="$5" world="$6"
  local kernel="${7:-}" count="${8:-}" set="${9:-}" skip="${10:-}" metrics="${11:-}" selected listed
  local -a listed_ranks=()
  local -A seen=()
  RELEASE_PROFILE_WRAPPER=() RELEASE_PROFILE_WRAPPER_DOCKER_ARGS=()
  if [[ -z "$tool" ]]; then
    [[ -z "$ranks$kernel$count$set$skip$metrics" ]] ||
      release_die "PROFILE_SPARK_RANKS/NCU_*/NSYS_GPU_METRICS need PROFILE_SPARK"
    return 0
  fi
  [[ "$tool" == nsys || "$tool" == ncu ]] || release_die "PROFILE_SPARK must be nsys or ncu"
  [[ "$dir" =~ ^/[A-Za-z0-9._/-]+$ ]] || release_die "PROFILE_SPARK=$tool needs an absolute PROFILE_DIR (the report goes there)"
  [[ "$world" =~ ^[0-9]+$ ]] && ((world > 0)) || release_die "PROFILE_SPARK=$tool needs Spark expert workers (SPARK_COUNT=$world)"
  ranks="${ranks:-0}"
  [[ "$ranks" =~ ^[0-9]{1,2}(,[0-9]{1,2})*$ ]] || release_die "PROFILE_SPARK_RANKS must be a comma list of Spark ranks (e.g. 0 or 0,3)"
  IFS=, read -ra listed_ranks <<<"$ranks"
  selected=0
  for listed in "${listed_ranks[@]}"; do
    [[ "$listed" == 0 || "$listed" != 0* ]] || release_die "PROFILE_SPARK_RANKS must be a comma list of Spark ranks (e.g. 0 or 0,3)"
    ((10#$listed < world)) || release_die "PROFILE_SPARK_RANKS names rank $listed; this launch has ranks 0..$((world - 1))"
    [[ -z "${seen[$listed]:-}" ]] || release_die "PROFILE_SPARK_RANKS lists rank $listed twice"
    seen[$listed]=1
    [[ "$listed" != "$rank" ]] || selected=1
  done
  # Validate the tool's own settings even when this rank is not profiled.
  _release_profile_tool_wrapper PROFILE_SPARK "$tool" "$dir/$tool-x" "$kernel" "$count" "$set" "$skip" "$metrics"
  RELEASE_PROFILE_WRAPPER=() RELEASE_PROFILE_WRAPPER_DOCKER_ARGS=()
  ((selected)) || return 0
  [[ "$host" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || release_die "invalid profile host: $host"
  _release_profile_tool_wrapper PROFILE_SPARK "$tool" "$dir/$tool-$host-rank$rank" "$kernel" "$count" "$set" "$skip" "$metrics"
}

# Shared key grammar for release lifecycle scripts and the family launcher.
release_known_key() {
  case "$1" in
    FAMILY) return 0 ;; # Optional build family when checkpoint metadata is not local.
    EXL3_DECODE) return 0 ;; # FITQ 2.0 decode precision. The planner resolves auto by family and installed programs. Also accepts int8, exact or part:mode items.
    EXL3_PREFILL) return 0 ;; # Int8 prefill of GLM Flash, Qwen4 MoE and V4.1 EXL3 checkpoints: auto (default), int8, exact, or part:mode items (core:int8,rtx:exact).
    FITQ2_NATIVE_NON128) return 0 ;; # Opt-in #1405 native packed GPU kv_a (plain8 rot_out=64) and fq6 vision GEMMs for Ling-3.3 and GLM-5.4: off (default) or on.
    EXPERT_SWAP_BOUNDARY) return 0 ;; # Opt-in #1520 partial/online RTX expert cache swap boundary for FITQ 2.0 paging families: off (default), static, or on.
    EXPERT_PREFILL_ON_CARD) return 0 ;; # Test switch (#1645): who prefills a cached expert that the Sparks hold too, none (default) or all.
    ERGO_EXPERT_ACTIVATIONS) return 0 ;; # Ergo MXFP4 expert activations: a8 (default) or a4.
    ERGO_EXPERT_INPUT) return 0 ;; # Ergo Spark request rows: fp8 (default) or bf16 (EXL3 only).
    ERGO_SPARK_EXL3) return 0 ;; # Ergo Spark EXL3 backend: grouped (default at TP6 EXL3 MUL1 K45) or rank (opt-out / non-TP6).
    SPECULATOR|SPECULATOR_MODEL_ID|SPECULATOR_MODEL_REVISION|SPECULATOR_DEPTH|DRAFT_LENGTH|DRAFT_BLOCK|SPECULATOR_FP8|SPECULATION_TRACE|TP2_DFLASH) return 0 ;;
    DRAFT_POLICY) return 0 ;;
    CUDA_MODULE_LOADING) return 0 ;; # V4.1 and GLM Flash coordinator CUDA module loading (LAZY or EAGER).
    MAPPED_SCALE_PRELOAD_GIB|ENGRAM_WARM|ENGRAM_PLACEMENT|ENGRAM_MODEL_ID|ENGRAM_MODEL_REVISION|PREFIX_CACHE_MARK_MIB|PREFIX_DRAFT|PREFIX_POINT_BOUNDARIES|API_KEY_FILE|ENABLE_BENCH|CONSOLE_ASSETS|USAGE|EXPERT_USAGE|GATEWAY|SIDECAR_DEVICE|SIDECAR_LFM3|SIDECAR_LFM3_REVISION|SIDECAR_LFM3_SPECULATOR|SIDECAR_LFM3_POOL_TOKENS|SIDECAR_LFM3_MAX_CONCURRENT|SIDECAR_LFM3_PREFILL_CHUNK|SIDECAR_LFM3_GPU|SIDECAR_LFM3_ALIAS|SIDECAR_ASR|SIDECAR_ASR_REVISION|SIDECAR_ASR_POOL_TOKENS|SIDECAR_ASR_MAX_NEW_TOKENS|SIDECAR_ASR_GPU|SIDECAR_ASR_ALIAS|SIDECAR_TTS|SIDECAR_TTS_REVISION|SIDECAR_TTS_GPU|SIDECAR_TTS_DEFAULT_VOICE|SIDECAR_TTS_ALIAS|ELASTIC_VMM|ELASTIC_VMM_SLAB_MIB|SIDECAR_PREFIX_FLOOR|SIDECAR_STAGE_TIMEOUT_MS|ELASTIC_VMM_MIN_DWELL_MS|ELASTIC_VMM_IDLE_EVICT_MS) return 0 ;;
    GLM5_FLASH_KDA_FP8|GLM5_FLASH_FP8_HEAD|GLM5_FLASH_KDA_SPLIT|GLM5_FLASH_PREFILL_LANES|GLM5_FLASH_PREFILL_LANE_ROWS|GLM5_FLASH_EXL3_WORKER_PATH|GLM5_FLASH_EXL3_ROUTE_DUMP|GLM5_FLASH_EXL3_ROUTE_DUMP_CALLS|GLM5_FLASH_INDEX_CACHE) return 0 ;;
    MIMO_WEIGHT_POLICY|MIMO_FP8_HEAD|MIMO_FP8_O_PROJ|QWEN_FP8_DECODE|QWEN_FP8_HEAD|POOL_TOKENS|PREFIX_PARTIAL|MLA_KV_CACHE|GQA_KV_CACHE|SWA_KV_CACHE|DECODE_GRAPHS|DECODE_GRAPH_BUCKETS|EXPERT_INPUT|DECODE_SHARE|L2_PREFETCH|FP8_SCALES|DRAFT_CONTEXT_WINDOW|DRAFT_CONTEXT_SLOTS|DRAFT_SEQUENCES|DRAFT_KV_CACHE|SERVED_MODEL_ID|COORDINATOR_GPUS|COORDINATOR_SPLIT|INSTANCE|WIP_INSTANCE|WIP_ROOT|FP8_PREFILL|SPARK_INTAKE|CONSOLE_TEXT|THERMAL|EXPERT_BACKEND) return 0 ;;
    HOST_WAIT|IDLE_PARK_SECONDS) return 0 ;;
    GPU_GRAPH_RESERVE|GPU_GRAPH_RESERVE_EXTRA|GPU_GRAPH_RESERVE_EXTRA_CAP|SPARK_GRAPH_RESERVE|GRAPH_TRACE|GRAPH_PREWARM|GRAPH_DONOR_ALWAYS|GRAPH_DONOR_COLD_LAG) return 0 ;; # Bounded graph cache.
    GPU_MEMORY_CAP|SPARK_MEMORY_CAP|GPU_RESERVE|SPARK_RESERVE|FAMILY_RESERVE|MEMORY_PADDING|GRAPH_DISABLE_LOW_MEM|GRAPH_NODE_PADDING|KV_TARGET_TOKENS|KV_MIN_TOKENS|KV_MAX_TOKENS|SPARK_CARVEOUT) return 0 ;; # One device memory policy (docs/options.md).
    EXPERT_PARTIAL_BF16_MAX_ROWS|SPARK_PREFILL_REPLY_FORMAT|SPARK_DECODE_REPLY_FORMAT|SPARK_REPLY_TRANSFORM) return 0 ;; # Partial-reply cutoff and shared Spark reply format/transform.
    VISION|VISION_REPLICAS|AUDIO|EMBEDDING|VIDEO_BURST|MEDIA_CACHE_BYTES|CHAT_TEMPLATE_FROM|TP2_ATTENTION|TP2_QUERY_PROJECTION|TP2_OUTPUT_PROJECTION|TP2_DSPARK_EXPERTS|TP2_DFLASH) return 0 ;;
    GLM5_FLASH_DRAFT_HEAD) return 0 ;;
    GLM5_FLASH_DRAFT_LINEAR) return 0 ;;
    GLM5_FLASH_TARGET_HEAD) return 0 ;;
    TARGET_HEAD) return 0 ;;
    GLM5_FLASH_EXL3_SCHEDULE) return 0 ;;
    RDMA_BOND_BALANCE|HOST_ISA) return 0 ;;
    GLM5_FLASH_KDA_STATE) return 0 ;;
    GLM5_FLASH_PREFIX_MARKS) return 0 ;;
    GLM5_FLASH_REPLAY_RECORDS) return 0 ;;
    PREFILL_PACKING) return 0 ;;
    PROBE_DUMP_ROOT|MEDIA_FEATURES_DIR|AUDIO_FEATURES_DIR|CORE_VIEW|ATTENTION_PLACEMENT|ATTENTION_PLAN_ROWS|ATTENTION_PRECISION) return 0 ;;
    DECODE_LANES|DECODE_ROWS|PREFILL_ROWS|PREFILL_WAVES|PREFILL_SPAN_ROWS) return 0 ;; # Shared prefill units & decode/verify row budget (PLAN "Prefill contract").
    PROFILE|PROFILE_DIR|PROFILE_NCU_KERNEL|PROFILE_NCU_COUNT|PROFILE_NCU_SET|PROFILE_NCU_SKIP|PROFILE_NSYS_GPU_METRICS|PROFILE_NSYS_CPU|PROFILE_NSYS_GRAPH_TRACE|PROFILE_NSYS_ROOT|PROFILE_EXPERT_INPUT_SAMPLE|PROFILE_EXPERT_ROUTE_WEIGHTS) return 0 ;;
    PROFILE_SPARK|PROFILE_SPARK_RANKS|PROFILE_SPARK_NCU_KERNEL|PROFILE_SPARK_NCU_COUNT|PROFILE_SPARK_NCU_SET|PROFILE_SPARK_NCU_SKIP|PROFILE_SPARK_NSYS_GPU_METRICS) return 0 ;;
    HTTP_QUEUE_DEPTH|HTTP_QUEUE_WAIT_MS|MODEL_ID|MODEL_REVISION|V41_FP8_HEAD|RTX_GPUS|RTX_EXPERT_LAYERS|RTX_EXPERT_PEER|KV_POOL_SIZE|HOST_CACHE_BYTES|HOST_CACHE_PLACEMENT|KV_TIER|MAX_CONTEXT_TOKENS|MAX_OUTPUT_TOKENS|KV_DECODE_RESERVE_CHUNK|KV_RESERVE_DRAIN_BUFFER|KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS|LOOP_ABORT_RUN|LOOP_ABORT_COPIES|LOOP_FAST_SPAN|LOOP_FAST_COPIES|CONCURRENCY|PREFIX_CACHE_ENTRIES|PREFILL_BATCH_TOKENS|SPARK_COUNT|ADDR|EXPERT_PORT|SPARK_[0-7]_HOST|SPARK_[0-7]_LANE_A|SPARK_[0-7]_LANE_B|WIP_BUILD_SEED|COORDINATOR_DOCKER_DEV|COORDINATOR_DOCKER_INFERENCE|SPARK_EXPERT_DOCKER_DEV|SPARK_EXPERT_DOCKER_INFERENCE|SPARK_HOSTS)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

# Resolve an explicit pool-host order into rank/host/rail rows. Nothing changes
# unless SPARK_HOSTS is set; legacy SPARK_<rank>_* configurations remain verbatim.
release_spark_host_rows() {
  local csv="$1" count="$2" mode="${3:-launch}" host index rank=0 seen=,
  local key configured_host lane_a lane_b
  local -a hosts
  [[ "$csv" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*(,[A-Za-z0-9][A-Za-z0-9._-]*)*$ ]] ||
    release_die "SPARK_HOSTS must be a comma-separated Spark pool host list"
  IFS=, read -r -a hosts <<<"$csv"
  if [[ "$mode" != stop ]]; then
    [[ "$count" =~ ^[0-8]$ && "${#hosts[@]}" == "$count" ]] ||
      release_die "SPARK_HOSTS must name exactly SPARK_COUNT=$count hosts"
  fi
  for host in "${hosts[@]}"; do
    [[ "$seen" != *",$host,"* ]] || release_die "SPARK_HOSTS contains duplicate host $host"
    seen+="$host,"
    case "$host" in
      ostrich) index=1 ;; dodo) index=2 ;; emu) index=3 ;;
      kiwi) index=4 ;; rhea) index=5 ;; moa) index=6 ;;
      kakapo) index=7 ;; cassowary) index=8 ;;
      *)
        lane_a= lane_b=
        for index in {0..7}; do
          key="SPARK_${index}_HOST"
          configured_host="${!key:-}"
          if [[ "$configured_host" == "$host" ]]; then
            key="SPARK_${index}_LANE_A"; lane_a="${!key:-}"
            key="SPARK_${index}_LANE_B"; lane_b="${!key:-}"
            break
          fi
        done
        [[ -n "$lane_a" ]] ||
          release_die "SPARK_HOSTS names unknown Spark pool host $host; configure SPARK_<rank>_HOST and LANE_A for this custom host"
        printf '%s %s %s %s\n' "$rank" "$host" "$lane_a" "$lane_b"
        rank=$((rank + 1))
        continue ;;
    esac
    printf '%s %s 10.55.0.%s 10.55.1.%s\n' "$rank" "$host" "$index" "$index"
    rank=$((rank + 1))
  done
}

release_hf_home() {
  local helper
  helper="$(dirname "${BASH_SOURCE[0]}")/wip_aot_scopes.py"
  if [[ -f "$helper" ]]; then
    python3 "$helper" --print-hf-home
    return
  fi
  printf '%s\n' "${HF_HOME:-$HOME/.cache/huggingface}"
}

# A fixed command: it takes no value from this launch, and names the Python as launches do.
release_revision_check_hint() {
  cat <<'TXT'
To see it, replace MODEL_ID and HF_HOME_DIR with the model and launch cache path, then run this read-only check from the checkout; do not save or share its output:
  bash -c '. scripts/lib/release-common.sh && python3 scripts/lib/wip_aot_scopes.py --resolve-revision --model "$1" --hf-home "$2"' check MODEL_ID HF_HOME_DIR
TXT
}

# Print MODEL's revision. On failure, print one fixed reason and return the helper's
# status; callers must not discard it. The helper's own text is never shown: it can hold
# tokens, private addresses or settings, and launcher output is often saved. A reason is
# named only when the last line matches exactly. Success prints no warnings.
#
# An explicit revision or local refs/main needs only the standard library. Asking the
# Hub for main needs huggingface_hub: the helper uses python3's own, else
# a configured or shared gate interpreter, selected only if Hub access is needed.
release_resolve_model_revision() (
  # Never trace captured helper diagnostics. The subshell preserves the caller's tracing state.
  { set +x; } 2>/dev/null
  local model="$1" explicit="${2:-}" hf_home="${3:-}" helper error reason status=0
  helper="$(dirname "${BASH_SOURCE[0]}")/wip_aot_scopes.py"
  if [[ -f "$helper" ]]; then
    local -a cmd=(python3 "$helper" --resolve-revision --model "$model")
    [[ -z "$explicit" ]] || cmd+=(--revision "$explicit")
    [[ -z "$hf_home" ]] || cmd+=(--hf-home "$hf_home")
    # The lookup reads the cache's refs/main (possibly on SparkNest): bounded
    # like release_hub_mounts' probe (#692).
    { error="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" "${cmd[@]}" 2>&1 >&3)"; } 3>&1 || status=$?
    ((status != 0)) || return 0
    if ((status == 124 || status == 137)); then
      printf 'cuteafd release: checkpoint unavailable: resolving the revision of %s in %s did not answer in time (SparkNest mount)\n' \
        "$model" "${hf_home:-${HF_HOME:-$HOME/.cache/huggingface}}/hub" >&2
      return "$status"
    fi
    case "${error##*$'\n'}" in
      "WIP AOT: CUTEAFD_TEST_PYTHON is set, but its Python is not a file that can be run"|"WIP AOT: CUTEAFD_GATE_VENV is set, but its Python is not a file that can be run")
        printf 'cuteafd release: %s\n' "${error##*$'\n'}" | sed 's/WIP AOT: //' >&2
        return "$status" ;;
      "WIP AOT: ModuleNotFoundError: No module named 'huggingface_hub'")
        reason="huggingface_hub is not installed in python3 or in the Python for Hub lookups; set CUTEAFD_TEST_PYTHON to a Python that has it" ;;
      "WIP AOT: no local refs/main for $model and HF_HUB_OFFLINE is enabled")
        reason="there is no local refs/main and HF_HUB_OFFLINE is enabled" ;;
      *)
        if python3 -I -c pass >/dev/null 2>&1; then
          reason="the lookup failed. Its output can hold private values, so it is not shown. $(release_revision_check_hint)"
        else
          reason="python3 cannot start"
        fi ;;
    esac
    printf 'cuteafd release: cannot resolve the revision of %s (exit %s): %s\n' "$model" "$status" "$reason" >&2
    return "$status"
  fi
  if [[ -n "$explicit" ]]; then
    printf '%s\n' "$explicit"
    return
  fi
  local root="${hf_home:-${HF_HOME:-$HOME/.cache/huggingface}}/hub/models--${model//\//--}"
  local rev="" status=0
  rev="$(timeout -k 5 "${CUTEAFD_NEST_CHECK_SECONDS:-60}" bash -c '[[ ! -s "$1" ]] || cat "$1"' release-ref "$root/refs/main" 2>/dev/null)" ||
    status=$?
  if ((status == 124 || status == 137)); then
    echo "cuteafd release: checkpoint unavailable: reading $root/refs/main did not answer in time (SparkNest mount)" >&2
    return "$status"
  fi
  ((status == 0)) || { echo "cuteafd release: cannot read local refs/main" >&2; return 1; }
  rev="$(release_trim "$rev")"
  [[ -n "$rev" ]] || { echo "cuteafd release: local refs/main is missing or empty for $model" >&2; return 1; }
  printf '%s\n' "$rev"
)

# The checkpoint a config without MODEL_ID serves, and its pinned revision.
RELEASE_DEFAULT_MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1017
RELEASE_DEFAULT_MODEL_REVISION=1bae0e1088993b9b82de08f59de5be5a34e42170

# release_config_family CONFIG [KEY=VALUE]...: the family of the checkpoint CONFIG
# names (scripts/lib/checkpoint-family.py on the snapshot's config file for the
# selected CORE_VIEW). KEY=VALUE arguments override MODEL_ID, MODEL_REVISION and
# CORE_VIEW as a launch's --set does; other keys are ignored. A config without
# MODEL_ID names the release default checkpoint, as release_load_config does.
# Fails closed: a missing config, an unresolvable revision, a snapshot or config
# file absent from the cache, or an unrecognized checkpoint dies naming what is
# missing. It never guesses a family.
release_config_family() {
  local config="$1" model="" revision="" revision_set=0 attention="original" line key value hf_home dir
  shift
  [[ -f "$config" ]] || release_die "configuration file not found: $config"
  # Overrides follow the file as later lines; the separator keeps the first one off a
  # last line that has no newline.
  while IFS= read -r line || [[ -n "$line" ]]; do
    line="$(release_trim "${line%%#*}")"
    [[ "$line" == *=* ]] || continue
    key="${line%%=*}"; value="${line#*=}"
    case "$key" in
      MODEL_ID) model="$value" ;;
      MODEL_REVISION) revision="$value"; revision_set=1 ;;
      CORE_VIEW) attention="$value" ;;
    esac
  done < <(cat "$config"; printf '\n'; [[ $# -eq 0 ]] || printf '%s\n' "$@")
  # As release_load_config: the release pin applies to the default checkpoint only
  # when MODEL_REVISION is omitted; an explicit empty value resolves from the cache.
  if [[ -z "$model" || "$model" == "$RELEASE_DEFAULT_MODEL_ID" ]]; then
    model="$RELEASE_DEFAULT_MODEL_ID"
    ((revision_set)) || revision="$RELEASE_DEFAULT_MODEL_REVISION"
  fi
  hf_home="$(release_hf_home)"
  dir="$hf_home/hub/models--${model//\//--}"
  if [[ -z "$revision" ]]; then
    revision="$(release_resolve_model_revision "$model" "" "$hf_home")" ||
      release_die "cannot determine the family of $model: MODEL_REVISION is empty and its revision could not be resolved in $dir (error above); set MODEL_REVISION, or fetch it with: nest hf download $model"
  fi
  local selected_config=config.json
  case "$attention" in
    k6-compact) selected_config=config.k6.json ;;
    k8-compact) selected_config=config.k8.json ;;
  esac
  local snapshot="$dir/snapshots/$revision"
  [[ -d "$snapshot" ]] ||
    release_die "model snapshot is missing: $model@$revision is not in the cache (looked for $snapshot); fetch it with: nest hf download $model --revision $revision"
  if [[ "$selected_config" == config.json && ! -f "$snapshot/config.json" && -f "$snapshot/params.json" ]]; then
    selected_config=params.json
  fi
  [[ -f "$snapshot/$selected_config" ]] ||
    release_die "$model@$revision has no $selected_config for CORE_VIEW=$attention (looked for $snapshot/$selected_config); the snapshot is incomplete or the checkpoint has no such view: re-fetch it with nest hf download $model --revision $revision, or choose another CORE_VIEW"
  local described
  described="$(python3 "$(dirname "${BASH_SOURCE[0]}")/checkpoint-family.py" "$snapshot/$selected_config")" ||
    release_die "cannot determine the family of $model@$revision from $snapshot/$selected_config (error above)"
  printf '%s\n' "${described%% *}"
}

# Resolve launcher-only GLM Flash defaults; explicit old values keep the old argv.
release_glmf_auto() {
  local key="$1" value="$2" preferred="$3" fallback="$4" eligible="$5" reason="$6"
  if [[ "$value" == auto ]]; then
    value="$fallback"
    [[ "$eligible" != 1 ]] || value="$preferred"
    printf '%s=auto -> %s (%s)\n' "$key" "$value" "$reason" >&2
  fi
  printf '%s' "$value"
}

# Inspect the selected image's program metadata without exposing GPUs. A missing
# manifest or incomplete set must keep the old 64-row path, not break auto.
release_glmf_wide_decode_available() {
  local snapshot="$1" index="$2" state="$3" kda="$4" image="$5"
  shift 5
  local geometry
  geometry="$(python3 - "$snapshot/config.json" <<'PY'
import json, sys
try:
    c = json.load(open(sys.argv[1]))
    c = c.get("text_config", c)
    print(c["moe_intermediate_size"], c["intermediate_size"])
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
PY
)" || return 1
  docker run --rm --network none "$@" --entrypoint python3 "$image" -c '
import json, sys
try:
    programs = {p["name"] for p in json.load(open("/opt/cuteafd/share/PROGRAMS.json"))["programs"]}
    moe, dense = sys.argv[4].split()
    names = ["mhc_post_pre", "mla_producer", "o", "sparse_mla_decode",
             "index_producer", "index_topk_decode", "ffn_i"+moe, "ffn_i"+dense]
    names += ["kda" if sys.argv[2] == "f32" else "kda_s16"]
    if sys.argv[3] != "off": names += ["kda_w8"]
    compact = sys.argv[1] == "compact"
    if compact: names += ["index_producer_c"]
    names += ["kda_commit" + ("_c" if compact else "") + ("_s16" if sys.argv[2] != "f32" else "")]
    sys.exit(0 if all("glmf_"+n+"_m128" in programs for n in names) else 1)
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
' "$index" "$state" "$kda" "$geometry" >/dev/null 2>&1
}

# Absence alone disables auto. The planner maps the checkpoint's declared tower
# kind and refuses unsupported config, headers or geometry rather than hiding it.
release_resolve_audio_mode() {
  local mode="$1" snapshot="$2"
  [[ "$mode" == auto ]] || { printf '%s' "$mode"; return; }
  python3 -I - "$snapshot" <<'PY'
import json, pathlib, sys
snap = pathlib.Path(sys.argv[1])
cfg = snap / "config.json"
if not cfg.is_file() and (snap / "params.json").is_file():
    cfg = snap / "params.json"
c = json.loads(cfg.read_text())
print("auto" if c.get("audio_config") is not None else "off")
PY
}

# Resolve fixed onboarding from the checkpoint's sparse layers.
release_onboard() {
  local value="$1" model="$2" revision="${3:-}" hf_home hub snapshot
  hf_home="$(release_hf_home)"
  hub="$hf_home/hub/models--${model//\//--}"
  [[ -n "$revision" ]] || revision="$(release_resolve_model_revision "$model" "" "$hf_home")" || revision=""
  snapshot="$hub/snapshots/$revision/config.json"
  [[ -f "$snapshot" || ! -f "$hub/snapshots/$revision/params.json" ]] || snapshot="$hub/snapshots/$revision/params.json"
  local -a args=(--onboard "$value")
  [[ ! -f "$snapshot" ]] || args+=("$snapshot")
  python3 "$(dirname "${BASH_SOURCE[0]}")/checkpoint-family.py" "${args[@]}"
}

release_validate_host_value() {
  local key="$1" value="$2"
  [[ -n "$value" ]] || return 0
  if [[ "${value,,}" == *replace-me* ]]; then
    release_die "$key contains placeholder host '$value'; replace REPLACE-ME values with real hostnames"
  fi
}

# Shared VISION / AUDIO placement grammar used by release_load_config (launch
# and stop) and scripts/launch/run-family.sh so every valid launcher config is
# stoppable while invalid forms (such as auto:0 or off:0) remain refused.
release_validate_media_placement() {
  local key="$1" value="$2"
  [[ "$value" =~ ^(auto|off|(rtx|spark)(:[0-9]+)?)$ ]] ||
    release_die "$key must be auto, off, rtx[:gpu] or spark[:rank]"
}

# Load and validate a configuration file.
#
# mode defaults to "launch" and keeps the full strict launch contract,
# including serving topology, GPU layout, model-format and reduction-rail
# requirements. stop.sh passes "stop": cleanup only needs the Spark host keys
# and the port/address values, so parsing, known-key, quoting and every
# value-safety check stay in force while launch-only topology/readiness
# requirements are skipped. A launch-incomplete but syntactically valid file
# can therefore clean every host it names.
# Shared validation for SIDECAR_DEVICE (`auto`, `rtx`, `spark`, `spark-idle`).
release_validate_sidecar_device_value() {
  local dev="${1:-}"
  [[ -z "$dev" || "$dev" =~ ^(auto|rtx|spark|spark-idle)$ ]] ||
    release_die "SIDECAR_DEVICE must be auto, rtx, spark, or spark-idle (got $dev)"
}

# Shared bounded numeric & syntax validation for SIDECAR_LFM3* keys.
# Caps decimal digit counts BEFORE Bash arithmetic so oversized values such as
# 18446744073709551680 cannot wrap mod 2^64 into an accepted range.
release_validate_sidecar_lfm3_values() {
  local rev="$1" pool_tokens="$2" max_concurrent="$3" prefill_chunk="$4" gpu_sel="$5" aliases="$6" speculator="${7:-auto}"
  [[ "$speculator" =~ ^(auto|off|dflash2)$ ]] ||
    release_die "SIDECAR_LFM3_SPECULATOR must be auto, off or dflash2"
  [[ -z "$rev" || "$rev" =~ ^[0-9a-f]{40,64}$ ]] ||
    release_die "SIDECAR_LFM3_REVISION must be empty or a 40..64 lowercase hex revision"
  [[ -z "$pool_tokens" || ( "$pool_tokens" =~ ^[1-9][0-9]{0,17}$ && $((pool_tokens % 64)) -eq 0 ) ]] ||
    release_die "SIDECAR_LFM3_POOL_TOKENS must be a positive multiple of 64"
  [[ -z "$max_concurrent" || ( "$max_concurrent" =~ ^[1-9][0-9]{0,1}$ && max_concurrent -le 64 ) ]] ||
    release_die "SIDECAR_LFM3_MAX_CONCURRENT must be in 1..64"
  [[ -z "$prefill_chunk" || ( "$prefill_chunk" =~ ^[1-9][0-9]{0,3}$ && prefill_chunk -ge 64 && prefill_chunk -le 4096 ) ]] ||
    release_die "SIDECAR_LFM3_PREFILL_CHUNK must be in 64..4096"
  if [[ -n "$gpu_sel" ]]; then
    if [[ "$gpu_sel" == spark* ]]; then
      release_die "SIDECAR_LFM3_GPU=$gpu_sel is unsupported: LFM3 has no SM121 Spark kernels yet (Phase B / PR 2c); use auto, rtx, rtx:0 or rtx:1"
    fi
    [[ "$gpu_sel" =~ ^(auto|rtx(:[01])?)$ ]] ||
      release_die "SIDECAR_LFM3_GPU must be auto, rtx, rtx:0 or rtx:1"
  fi
  [[ -z "$aliases" || "$aliases" != *[[:space:]]* ]] ||
    release_die "SIDECAR_LFM3_ALIAS must not contain whitespace"
}

# Shared bounded numeric & syntax validation for SIDECAR_ASR* keys.
release_validate_sidecar_asr_values() {
  local rev="$1" pool_tokens="$2" max_new_tokens="$3" gpu_sel="$4" aliases="$5"
  [[ -z "$rev" || "$rev" =~ ^[0-9a-f]{40,64}$ ]] ||
    release_die "SIDECAR_ASR_REVISION must be empty or a 40..64 lowercase hex revision"
  [[ -z "$pool_tokens" || ( "$pool_tokens" =~ ^[1-9][0-9]{0,5}$ && pool_tokens -ge 4096 && pool_tokens -le 65536 && $((pool_tokens % 64)) -eq 0 ) ]] ||
    release_die "SIDECAR_ASR_POOL_TOKENS must be a multiple of 64 in 4096..65536"
  [[ -z "$max_new_tokens" || ( "$max_new_tokens" =~ ^[1-9][0-9]{0,3}$ && max_new_tokens -ge 1 && max_new_tokens -le 4096 ) ]] ||
    release_die "SIDECAR_ASR_MAX_NEW_TOKENS must be in 1..4096"
  if [[ -n "$gpu_sel" ]]; then
    [[ "$gpu_sel" =~ ^(auto|rtx(:[01])?|spark(:[0-7])?)$ ]] ||
      release_die "SIDECAR_ASR_GPU must be auto, rtx, rtx:0, rtx:1, spark, or spark:0..7"
  fi
  [[ -z "$aliases" || "$aliases" != *[[:space:]]* ]] ||
    release_die "SIDECAR_ASR_ALIAS must not contain whitespace"
}

# Shared syntax validation for SIDECAR_TTS* keys.
release_validate_sidecar_tts_values() {
  local rev="$1" gpu_sel="$2" default_voice="$3" aliases="$4"
  [[ -z "$rev" || "$rev" =~ ^[0-9a-f]{40,64}$ ]] ||
    release_die "SIDECAR_TTS_REVISION must be empty or a 40..64 lowercase hex revision"
  if [[ -n "$gpu_sel" ]]; then
    [[ "$gpu_sel" =~ ^(auto|rtx(:[01])?|spark(:[0-7])?)$ ]] ||
      release_die "SIDECAR_TTS_GPU must be auto, rtx, rtx:0, rtx:1, spark, or spark:0..7"
  fi
  if [[ -n "$default_voice" ]]; then
    local lower_voice="${default_voice,,}"
    case "$lower_voice" in
      serena|vivian|uncle_fu|ryan|aiden|ono_anna|sohee|eric|dylan|alloy|ash|ballad|cedar|coral|echo|fable|marin|nova|onyx|sage|shimmer|verse) ;;
      *) release_die "SIDECAR_TTS_DEFAULT_VOICE=$default_voice is invalid; expected a built-in speaker (serena, vivian, uncle_fu, ryan, aiden, ono_anna, sohee, eric, dylan) or OpenAI alias (alloy, ash, ballad, cedar, coral, echo, fable, marin, nova, onyx, sage, shimmer, verse)" ;;
    esac
  fi
  [[ -z "$aliases" || "$aliases" != *[[:space:]]* ]] ||
    release_die "SIDECAR_TTS_ALIAS must not contain whitespace"
}

# Shared bounded numeric & syntax validation for ELASTIC_VMM* keys (#1290 Track 5).
# Caps decimal digit counts BEFORE Bash arithmetic so oversized values cannot
# wrap mod 2^64 into an accepted range.
release_validate_elastic_vmm_values() {
  local enabled="$1" slab_mib="$2" prefix_floor="$3" stage_timeout_ms="$4" min_dwell_ms="$5" idle_evict_ms="$6"
  [[ -z "$enabled" || "$enabled" == off || "$enabled" == on ]] ||
    release_die "ELASTIC_VMM must be off or on"
  [[ -z "$slab_mib" || ( "$slab_mib" =~ ^[1-9][0-9]{0,5}$ && slab_mib -ge 16 && $((slab_mib % 16)) -eq 0 ) ]] ||
    release_die "ELASTIC_VMM_SLAB_MIB must be a multiple of 16 MiB (>= 16)"
  if [[ -n "$prefix_floor" ]]; then
    [[ "$prefix_floor" =~ ^0\.[0-9]{1,6}$ ]] ||
      release_die "SIDECAR_PREFIX_FLOOR must be a decimal fraction in 0.05..0.80"
    local frac="${prefix_floor#0.}"
    while ((${#frac} < 6)); do frac="${frac}0"; done
    local scaled=$((10#$frac))
    ((scaled >= 50000 && scaled <= 800000)) ||
      release_die "SIDECAR_PREFIX_FLOOR must be a decimal fraction in 0.05..0.80"
  fi
  [[ -z "$stage_timeout_ms" || ( "$stage_timeout_ms" =~ ^[1-9][0-9]{0,5}$ && stage_timeout_ms -ge 50 && stage_timeout_ms -le 30000 ) ]] ||
    release_die "SIDECAR_STAGE_TIMEOUT_MS must be in 50..30000 ms"
  [[ -z "$min_dwell_ms" || ( "$min_dwell_ms" =~ ^[1-9][0-9]{0,6}$ && min_dwell_ms -ge 500 && min_dwell_ms -le 300000 ) ]] ||
    release_die "ELASTIC_VMM_MIN_DWELL_MS must be in 500..300000 ms"
  [[ -z "$idle_evict_ms" || "$idle_evict_ms" == 0 || ( "$idle_evict_ms" =~ ^[1-9][0-9]{0,11}$ && idle_evict_ms -ge 1000 ) ]] ||
    release_die "ELASTIC_VMM_IDLE_EVICT_MS must be 0 (hold) or >= 1000 ms"
}

release_kv_tier_normalize() {
  local raw="${1:-off}"
  local out_var="$2"
  case "$raw" in
    off) printf -v "$out_var" '%s' "off" ;;
    spark) printf -v "$out_var" '%s' "spark" ;;
    spark-ddr5|spark_ddr5) printf -v "$out_var" '%s' "spark-ddr5" ;;
    host-ddr5|host_ddr5|ddr5) printf -v "$out_var" '%s' "host-ddr5" ;;
    *) release_die "KV_TIER must be off, spark, spark-ddr5, or host-ddr5" ;;
  esac
}

release_validate_expert_swap_boundary() {
  case "${1:-off}" in
    off|static|on) ;;
    *) release_die "EXPERT_SWAP_BOUNDARY must be off, static, or on" ;;
  esac
}

release_validate_expert_prefill_on_card() {
  case "${1:-none}" in
    none|all) ;;
    *) release_die "EXPERT_PREFILL_ON_CARD must be none or all" ;;
  esac
}

release_load_config() {
  local config="$1"
  local mode="${2:-launch}"
  case "$mode" in
    launch|serve|dry-run|stop) ;;
    *) release_die "unknown release_load_config mode: $mode (expected launch, serve, dry-run or stop)" ;;
  esac
  [[ -f "$config" ]] || release_die "configuration file not found: $config"

  local default_model_id="$RELEASE_DEFAULT_MODEL_ID"
  MODEL_ID="$default_model_id"
  VISION=auto
  AUDIO=auto
  MODEL_REVISION="$RELEASE_DEFAULT_MODEL_REVISION"
  SERVED_MODEL_ID=
  SPECULATOR=dspark
  TP2_ATTENTION=off
  TP2_QUERY_PROJECTION=off
  TP2_OUTPUT_PROJECTION=off
  # Resolve the implicit default once the actual RTX count is selected.
  TP2_DSPARK_EXPERTS=
  DRAFT_LENGTH=
  V41_FP8_HEAD=
  RTX_EXPERT_LAYERS=auto
  RTX_GPUS=auto
  COORDINATOR_GPUS=
  POOL_TOKENS=
  EMBEDDING=gpu
  KV_POOL_SIZE=
  HOST_CACHE_BYTES=auto
  HOST_CACHE_PLACEMENT=auto
  KV_TIER=off
  EXPERT_SWAP_BOUNDARY=off
  EXPERT_PREFILL_ON_CARD=none
  API_KEY_FILE="${API_KEY_FILE:-}"
  ENABLE_BENCH=on
  SIDECAR_DEVICE=
  SIDECAR_LFM3=
  SIDECAR_LFM3_REVISION=
  SIDECAR_LFM3_SPECULATOR=
  SIDECAR_LFM3_POOL_TOKENS=
  SIDECAR_LFM3_MAX_CONCURRENT=
  SIDECAR_LFM3_PREFILL_CHUNK=
  SIDECAR_LFM3_GPU=
  SIDECAR_LFM3_ALIAS=
  SIDECAR_ASR=
  SIDECAR_ASR_REVISION=
  SIDECAR_ASR_POOL_TOKENS=
  SIDECAR_ASR_MAX_NEW_TOKENS=
  SIDECAR_ASR_GPU=
  SIDECAR_ASR_ALIAS=
  SIDECAR_TTS=
  SIDECAR_TTS_REVISION=
  SIDECAR_TTS_GPU=
  SIDECAR_TTS_DEFAULT_VOICE=
  SIDECAR_TTS_ALIAS=
  ELASTIC_VMM=
  ELASTIC_VMM_SLAB_MIB=
  SIDECAR_PREFIX_FLOOR=
  SIDECAR_STAGE_TIMEOUT_MS=
  ELASTIC_VMM_MIN_DWELL_MS=
  ELASTIC_VMM_IDLE_EVICT_MS=
  MAX_CONTEXT_TOKENS=auto
  MAX_OUTPUT_TOKENS=131072
  KV_DECODE_RESERVE_CHUNK=
  KV_RESERVE_DRAIN_BUFFER=
  KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS=
  LOOP_ABORT_RUN=
  LOOP_ABORT_COPIES=
  LOOP_FAST_SPAN=
  LOOP_FAST_COPIES=
  HTTP_QUEUE_DEPTH=
  HTTP_QUEUE_WAIT_MS=25000
  CONCURRENCY=
  RELEASE_CONCURRENCY_EXPLICIT=0
  PREFIX_CACHE_ENTRIES=auto
  PREFILL_BATCH_TOKENS=2048
  RELEASE_PREFILL_EXPLICIT=0
  for release_memory_key in "${RELEASE_MEMORY_KEYS[@]}"; do printf -v "$release_memory_key" '%s' ""; done
  if [[ -z "${_release_count_env_saved:-}" ]]; then
    _release_count_env="${SPARK_COUNT-}" _release_hosts_env="${SPARK_HOSTS-}"
    _release_count_env_saved=1
  fi
  local count_env="$_release_count_env" hosts_env="$_release_hosts_env"
  SPARK_COUNT=
  RELEASE_SPARK_COUNT_EXPLICIT=0
  SPARK_HOSTS=
  PROFILE=
  PROFILE_DIR=
  PROFILE_NCU_KERNEL=
  PROFILE_NCU_COUNT=
  PROFILE_NCU_SET=
  PROFILE_NCU_SKIP=
  PROFILE_NSYS_GPU_METRICS=
  PROFILE_SPARK=
  PROFILE_SPARK_RANKS=
  PROFILE_SPARK_NCU_KERNEL=
  PROFILE_SPARK_NCU_COUNT=
  PROFILE_SPARK_NCU_SET=
  PROFILE_SPARK_NCU_SKIP=
  PROFILE_SPARK_NSYS_GPU_METRICS=
  PROFILE_EXPERT_INPUT_SAMPLE=
  PROFILE_EXPERT_ROUTE_WEIGHTS=
  ADDR=0.0.0.0:8000
  EXPERT_PORT=19441
  RELEASE_WIP_BUILD_SEED_EXPLICIT=0
  WIP_BUILD_SEED=kakapo
  COORDINATOR_DOCKER_DEV=cuteafd-coordinator-dev
  COORDINATOR_DOCKER_INFERENCE=cuteafd-coordinator
  SPARK_EXPERT_DOCKER_DEV=cuteafd-spark-expert-dev
  SPARK_EXPERT_DOCKER_INFERENCE=cuteafd-spark-expert
  # Reset on every load: the coordinator container name is derived from the
  # constant at the top of this file plus INSTANCE at the end of the function,
  # so a second load in one process must not suffix an already-suffixed name.
  RELEASE_COORDINATOR_CONTAINER_NAME=cuteafd-coordinator
  RELEASE_COORDINATOR_GPUS_EXPLICIT=0
  RELEASE_INSTANCE_EXPLICIT=0
  RELEASE_STOP_HOSTS=()
  RELEASE_STOP_HOSTS_SELECTED=0
  INSTANCE=
  local instance_in_file=0 addr_in_file=0 expert_port_in_file=0
  local explicit_spark_count_raw="" explicit_spark_hosts_raw=""
  local wip_env="${WIP_INSTANCE-}" wip_root_env="${WIP_ROOT-}"
  WIP_ROOT=
  WIP_INSTANCE=
  for release_i in {0..7}; do
    printf -v "SPARK_${release_i}_HOST" '%s' ""
    printf -v "SPARK_${release_i}_LANE_A" '%s' ""
    printf -v "SPARK_${release_i}_LANE_B" '%s' ""
  done

  local raw line key value model_id_explicit=0 model_revision_explicit=0
  while IFS= read -r raw || [[ -n "$raw" ]]; do
    line="$(release_trim "${raw%%#*}")"
    [[ -n "$line" ]] || continue
    [[ "$line" == *=* ]] || release_die "invalid configuration line: $raw"
    key="$(release_trim "${line%%=*}")"
    value="$(release_trim "${line#*=}")"
    release_known_key "$key" || release_die "unknown configuration key: $key"
    if [[ "$value" == \"*\" && "$value" == *\" ]]; then
      value="${value:1:${#value}-2}"
    elif [[ "$value" == \'*\' && "$value" == *\' ]]; then
      value="${value:1:${#value}-2}"
    elif [[ "$value" == *[[:space:]]* ]]; then
      release_die "unquoted whitespace is not allowed for $key"
    fi
    printf -v "$key" '%s' "$value"
    [[ "$key" != WIP_BUILD_SEED ]] || RELEASE_WIP_BUILD_SEED_EXPLICIT=1
    [[ "$key" != CONCURRENCY ]] || RELEASE_CONCURRENCY_EXPLICIT=1
    [[ "$key" != PREFILL_BATCH_TOKENS || -z "$value" ]] || RELEASE_PREFILL_EXPLICIT=1
    if [[ ( "$key" == SPARK_COUNT || "$key" == SPARK_HOSTS ) && -n "$value" ]]; then
      RELEASE_SPARK_COUNT_EXPLICIT=1
    fi
    [[ "$key" != SPARK_COUNT ]] || explicit_spark_count_raw="$value"
    [[ "$key" != SPARK_HOSTS ]] || explicit_spark_hosts_raw="$value"
    [[ "$key" != INSTANCE || -z "$value" ]] || instance_in_file=1
    [[ "$key" != ADDR || -z "$value" ]] || addr_in_file=1
    [[ "$key" != EXPERT_PORT || -z "$value" ]] || expert_port_in_file=1
    [[ "$key" != COORDINATOR_GPUS || -z "$value" ]] || RELEASE_COORDINATOR_GPUS_EXPLICIT=1
    [[ "$key" != MODEL_ID ]] || model_id_explicit=1
    [[ "$key" != MODEL_REVISION ]] || model_revision_explicit=1
  done <"$config"

  WIP_INSTANCE="${wip_env:-$WIP_INSTANCE}"
  WIP_ROOT="${wip_root_env:-$WIP_ROOT}"
  release_validate_wip_root
  release_validate_wip_instance

  [[ -z "$count_env" ]] || { SPARK_COUNT="$count_env"; explicit_spark_count_raw="$count_env"; }
  [[ -z "$hosts_env" ]] || { SPARK_HOSTS="$hosts_env"; explicit_spark_hosts_raw="$hosts_env"; }
  [[ -z "$SPARK_COUNT$SPARK_HOSTS" ]] || RELEASE_SPARK_COUNT_EXPLICIT=1
  release_validate_host_value WIP_BUILD_SEED "$WIP_BUILD_SEED"
  release_validate_host_value SPARK_HOSTS "$SPARK_HOSTS"
  for release_i in {0..7}; do
    local host_key="SPARK_${release_i}_HOST"
    release_validate_host_value "$host_key" "${!host_key:-}"
  done

  # Non-serving config reads (`mode=launch`, used by build.sh, wip.sh,
  # cuteafd-dev.sh, build-dev-images.sh, release-digests.sh, etc.) must work
  # under CPU-only leases such as `--locks build` / `cpu-gate` without
  # requiring a GPU or blanking configured SPARK_*_HOST inventory. Managed-lease
  # GPU/Spark enforcement and port rewriting apply strictly to serving (`serve`)
  # and teardown (`stop`).
  if [[ "$mode" == serve || "$mode" == dry-run || "$mode" == stop ]]; then
    release_resolve_managed_lease
  else
    RELEASE_MANAGED_LEASE=0
  fi
  if ((RELEASE_MANAGED_LEASE)) && [[ "$mode" == dry-run ]] && ((${#RELEASE_LEASE_GPUS[@]} == 0)); then
    # Allow --dry-run under non-GPU leases (e.g. --locks build / cpu-gate).
    RELEASE_MANAGED_LEASE=0
  fi
  local explicit_overrides="${_RELEASE_EXPLICIT_OVERRIDE_KEYS:-}"
  if ((instance_in_file)) || [[ ",$explicit_overrides," == *,INSTANCE,* ]]; then
    RELEASE_INSTANCE_EXPLICIT=1
  fi
  if ((RELEASE_MANAGED_LEASE)); then
    release_validate_spark_hosts_against_lease "$SPARK_HOSTS"
    release_validate_coordinator_gpu_selectors_against_lease "$COORDINATOR_GPUS"

    if [[ "$mode" == stop ]]; then
      local persisted_addr_loaded=0 persisted_port_loaded=0
      if [[ ",$explicit_overrides," != *,INSTANCE,* ]] && release_load_launch_identity; then
        if ((!instance_in_file)); then
          [[ -z "${RELEASE_PERSISTED_INSTANCE:-}" ]] || INSTANCE="$RELEASE_PERSISTED_INSTANCE"
        fi
        if ((!instance_in_file)) || [[ -z "${RELEASE_PERSISTED_INSTANCE:-}" || "${RELEASE_PERSISTED_INSTANCE}" == "$INSTANCE" ]]; then
          if [[ ",$explicit_overrides," != *,ADDR,* ]] && { ((!addr_in_file)) || [[ "${ADDR##*:}" == 8000 ]]; }; then
            if [[ -n "${RELEASE_PERSISTED_ADDR:-}" ]]; then
              ADDR="$RELEASE_PERSISTED_ADDR"
              persisted_addr_loaded=1
            fi
          fi
          if [[ ",$explicit_overrides," != *,EXPERT_PORT,* ]] && { ((!expert_port_in_file)) || [[ "$EXPERT_PORT" == 19441 ]]; }; then
            if [[ -n "${RELEASE_PERSISTED_EXPERT_PORT:-}" ]]; then
              EXPERT_PORT="$RELEASE_PERSISTED_EXPERT_PORT"
              persisted_port_loaded=1
            fi
          fi
        fi
      fi
      if [[ -z "$INSTANCE" ]]; then
        INSTANCE="$RELEASE_LEASE_INSTANCE"
      fi
      if ((!persisted_addr_loaded)) && [[ ",$explicit_overrides," != *,ADDR,* ]] && { ((!addr_in_file)) || [[ "${ADDR##*:}" == 8000 ]]; }; then
        ADDR="${ADDR%:*}:$RELEASE_LEASE_API_PORT"
      fi
      if ((!persisted_port_loaded)) && [[ ",$explicit_overrides," != *,EXPERT_PORT,* ]] && { ((!expert_port_in_file)) || [[ "$EXPERT_PORT" == 19441 ]]; }; then
        EXPERT_PORT="$RELEASE_LEASE_EXPERT_PORT"
      fi
    elif [[ "$mode" == serve || "$mode" == dry-run ]]; then
      # Managed launch: inherit COORDINATOR_GPUS & SPARK_HOSTS from lease when unset;
      # empty leased Spark set -> 0 Sparks, never widening to SPARK_0..7_HOST.
      if ((${#RELEASE_LEASE_GPUS[@]} == 0)); then
        release_die "managed PeerSwarm lease grants no coordinator GPU (PEERSWARM_LOCKS_HELD=${PEERSWARM_LOCKS_HELD:-})"
      fi
      if [[ -z "$COORDINATOR_GPUS" ]]; then
        if [[ "$RTX_GPUS" == 2 ]] && ((${#RELEASE_LEASE_GPUS[@]} < 2)); then
          release_die "RTX_GPUS=2 requires 2 coordinator GPUs, but managed lease only grants GPU(s): $(IFS=,; echo "${RELEASE_LEASE_GPUS[*]}")"
        fi
        if [[ "$RTX_GPUS" == 1 ]]; then
          COORDINATOR_GPUS="${RELEASE_LEASE_GPUS[0]}"
        else
          COORDINATOR_GPUS="$(IFS=,; echo "${RELEASE_LEASE_GPUS[*]}")"
        fi
      fi

      if [[ -z "$explicit_spark_hosts_raw" ]]; then
        if ((${#RELEASE_LEASE_SPARKS[@]} == 0)); then
          if [[ -n "$explicit_spark_count_raw" ]]; then
            [[ "$explicit_spark_count_raw" =~ ^[0-9]+$ ]] || release_die "SPARK_COUNT must be a non-negative integer"
            ((explicit_spark_count_raw == 0)) ||
              release_die "SPARK_COUNT=$explicit_spark_count_raw requires Spark hosts, but managed lease grants no Sparks"
          fi
          SPARK_COUNT=0
          SPARK_HOSTS=""
          for release_i in {0..7}; do
            printf -v "SPARK_${release_i}_HOST" '%s' ""
            printf -v "SPARK_${release_i}_LANE_A" '%s' ""
            printf -v "SPARK_${release_i}_LANE_B" '%s' ""
          done
        else
          if [[ -n "$explicit_spark_count_raw" && "$explicit_spark_count_raw" =~ ^[0-9]+$ && "$explicit_spark_count_raw" == 0 ]]; then
            SPARK_COUNT=0
            SPARK_HOSTS=""
            for release_i in {0..7}; do
              printf -v "SPARK_${release_i}_HOST" '%s' ""
              printf -v "SPARK_${release_i}_LANE_A" '%s' ""
              printf -v "SPARK_${release_i}_LANE_B" '%s' ""
            done
          else
            local want_n="${#RELEASE_LEASE_SPARKS[@]}"
            if [[ -n "$explicit_spark_count_raw" ]]; then
              [[ "$explicit_spark_count_raw" =~ ^[0-9]+$ ]] || release_die "SPARK_COUNT must be a non-negative integer"
              ((explicit_spark_count_raw <= ${#RELEASE_LEASE_SPARKS[@]})) ||
                release_die "SPARK_COUNT=$explicit_spark_count_raw exceeds leased Spark count ${#RELEASE_LEASE_SPARKS[@]} ($(IFS=,; echo "${RELEASE_LEASE_SPARKS[*]}"))"
              want_n="$explicit_spark_count_raw"
            fi
            local all_cfg_leased=1 cfg_h
            for ((release_i = 0; release_i < want_n; release_i++)); do
              local host_key="SPARK_${release_i}_HOST"
              cfg_h="${!host_key:-}"
              if [[ -z "$cfg_h" ]] || ! release_host_in_leased_sparks "$cfg_h"; then
                all_cfg_leased=0
                break
              fi
            done
            if ((!all_cfg_leased)); then
              SPARK_HOSTS="$(IFS=,; echo "${RELEASE_LEASE_SPARKS[*]:0:want_n}")"
              SPARK_COUNT="$want_n"
            else
              SPARK_COUNT="$want_n"
              for ((release_i = want_n; release_i < 8; release_i++)); do
                printf -v "SPARK_${release_i}_HOST" '%s' ""
                printf -v "SPARK_${release_i}_LANE_A" '%s' ""
                printf -v "SPARK_${release_i}_LANE_B" '%s' ""
              done
            fi
          fi
        fi
      fi

      if [[ -z "$INSTANCE" ]]; then
        INSTANCE="$RELEASE_LEASE_INSTANCE"
      fi
      if [[ ",$explicit_overrides," != *,ADDR,* ]] && { ((!addr_in_file)) || [[ "${ADDR##*:}" == 8000 ]]; }; then
        ADDR="${ADDR%:*}:$RELEASE_LEASE_API_PORT"
      fi
      if [[ ",$explicit_overrides," != *,EXPERT_PORT,* ]] && { ((!expert_port_in_file)) || [[ "$EXPERT_PORT" == 19441 ]]; }; then
        EXPERT_PORT="$RELEASE_LEASE_EXPERT_PORT"
      fi
    fi
  fi

  RELEASE_AVAILABLE_SPARKS=0
  for release_i in {0..7}; do
    local host_key="SPARK_${release_i}_HOST"
    [[ -n "${!host_key:-}" ]] || break
    RELEASE_AVAILABLE_SPARKS=$((RELEASE_AVAILABLE_SPARKS + 1))
  done
  if [[ -z "$SPARK_COUNT" ]]; then
    if [[ -n "$SPARK_HOSTS" ]]; then
      local -a count_hosts
      IFS=, read -r -a count_hosts <<<"$SPARK_HOSTS"
      SPARK_COUNT="${#count_hosts[@]}"
    else
      SPARK_COUNT="$RELEASE_AVAILABLE_SPARKS"
    fi
  fi
  if [[ -n "$SPARK_HOSTS" ]]; then
    local host_rows rank host lane_a lane_b
    host_rows="$(release_spark_host_rows "$SPARK_HOSTS" "$SPARK_COUNT" "$mode")" || return 2
    # Stop preserves legacy host names too: cleanup is the union of both lists.
    if [[ "$mode" != stop ]]; then
      while read -r rank host lane_a lane_b; do
        printf -v "SPARK_${rank}_HOST" '%s' "$host"
        printf -v "SPARK_${rank}_LANE_A" '%s' "$lane_a"
        printf -v "SPARK_${rank}_LANE_B" '%s' "$lane_b"
      done <<<"$host_rows"
      if ((RELEASE_MANAGED_LEASE)); then
        for ((rank = SPARK_COUNT; rank < 8; rank++)); do
          printf -v "SPARK_${rank}_HOST" '%s' ""
          printf -v "SPARK_${rank}_LANE_A" '%s' ""
          printf -v "SPARK_${rank}_LANE_B" '%s' ""
        done
        RELEASE_AVAILABLE_SPARKS="$SPARK_COUNT"
      fi
    fi
  fi

  # A model override without its own revision must never inherit the pinned
  # calibrated-release commit from the defaults.
  if ((model_id_explicit && !model_revision_explicit)) &&
    [[ "$MODEL_ID" != "$default_model_id" ]]; then
    MODEL_REVISION=
  fi

  release_validate_media_placement VISION "$VISION"
  release_validate_media_placement AUDIO "$AUDIO"
  release_validate_sidecar_device_value "$SIDECAR_DEVICE"
  release_validate_sidecar_lfm3_values \
    "$SIDECAR_LFM3_REVISION" "$SIDECAR_LFM3_POOL_TOKENS" \
    "$SIDECAR_LFM3_MAX_CONCURRENT" "$SIDECAR_LFM3_PREFILL_CHUNK" \
    "$SIDECAR_LFM3_GPU" "$SIDECAR_LFM3_ALIAS" "$SIDECAR_LFM3_SPECULATOR"
  release_validate_sidecar_asr_values \
    "$SIDECAR_ASR_REVISION" "$SIDECAR_ASR_POOL_TOKENS" \
    "$SIDECAR_ASR_MAX_NEW_TOKENS" "$SIDECAR_ASR_GPU" "$SIDECAR_ASR_ALIAS"
  release_validate_sidecar_tts_values \
    "$SIDECAR_TTS_REVISION" "$SIDECAR_TTS_GPU" \
    "$SIDECAR_TTS_DEFAULT_VOICE" "$SIDECAR_TTS_ALIAS"
  release_validate_elastic_vmm_values \
    "$ELASTIC_VMM" "$ELASTIC_VMM_SLAB_MIB" "$SIDECAR_PREFIX_FLOOR" \
    "$SIDECAR_STAGE_TIMEOUT_MS" "$ELASTIC_VMM_MIN_DWELL_MS" "$ELASTIC_VMM_IDLE_EVICT_MS"
  [[ -z "$DRAFT_LENGTH" || "$DRAFT_LENGTH" =~ ^[1-9][0-9]*$ ]] ||
    release_die "DRAFT_LENGTH must be a positive integer"
  if [[ "$mode" == stop ]]; then
    RTX_EXPERT_LAYERS="$(python3 "$(dirname "${BASH_SOURCE[0]}")/checkpoint-family.py" --onboard "$RTX_EXPERT_LAYERS")" || return 2
  else
    RTX_EXPERT_LAYERS="$(release_onboard "$RTX_EXPERT_LAYERS" "$MODEL_ID" "$MODEL_REVISION")" || return 2
  fi
  case "$RTX_GPUS" in auto|1|2) ;; *) release_die "RTX_GPUS must be auto, 1, or 2" ;; esac
  if ((RELEASE_CONCURRENCY_EXPLICIT)); then
    if [[ "$mode" == stop ]]; then
      [[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || release_die "CONCURRENCY must be positive"
    else
      [[ "$CONCURRENCY" =~ ^([1-9]|[1-5][0-9]|6[0-4])$ ]] || release_die "CONCURRENCY must be in 1..64"
    fi
  fi
  [[ "$PREFIX_CACHE_ENTRIES" == auto || "$PREFIX_CACHE_ENTRIES" =~ ^[0-9]+$ ]] ||
    release_die "PREFIX_CACHE_ENTRIES must be auto or non-negative"
  [[ "$PREFILL_BATCH_TOKENS" =~ ^[0-9]+$ ]] || release_die "PREFILL_BATCH_TOKENS must be non-negative"
  if [[ "$mode" != stop ]]; then
    ((PREFILL_BATCH_TOKENS >= 80 && PREFILL_BATCH_TOKENS <= 4096)) ||
      release_die "PREFILL_BATCH_TOKENS must be in 80..4096"
  fi
  for release_memory_key in "${RELEASE_MEMORY_KEYS[@]}"; do
    release_validate_memory_value "$release_memory_key" "${!release_memory_key}"
  done
  [[ "$EXPERT_PORT" =~ ^[0-9]+$ ]] && ((EXPERT_PORT >= 1 && EXPERT_PORT <= 65535)) || release_die "EXPERT_PORT must be in 1..65535"
  # The same shape scripts/launch/run-family.sh accepts, so one key means one
  # container name in the family launcher and the production launcher alike.
  [[ -z "$INSTANCE" || "$INSTANCE" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$ ]] ||
    release_die "INSTANCE must be [A-Za-z0-9_.-]"
  [[ -z "$POOL_TOKENS" || "$POOL_TOKENS" == auto || "$POOL_TOKENS" =~ ^[0-9]+$ ]] || release_die "POOL_TOKENS must be auto or a non-negative integer"
  [[ -z "$POOL_TOKENS" || -z "$KV_POOL_SIZE" ]] || release_die "POOL_TOKENS conflicts with KV_POOL_SIZE"
  for release_integer_name in KV_DECODE_RESERVE_CHUNK; do
    value="${!release_integer_name}"
    [[ -z "$value" || "$value" =~ ^[1-9][0-9]*$ ]] || release_die "$release_integer_name must be a positive integer"
  done
  # MAX_OUTPUT_TOKENS <= 0: output is bounded only by the context left after the prompt.
  [[ -z "$MAX_OUTPUT_TOKENS" || "$MAX_OUTPUT_TOKENS" =~ ^-?[0-9]+$ ]] || release_die "MAX_OUTPUT_TOKENS must be an integer"
  [[ -z "$KV_RESERVE_DRAIN_BUFFER" || "$KV_RESERVE_DRAIN_BUFFER" =~ ^[0-9]+$ ]] ||
    release_die "KV_RESERVE_DRAIN_BUFFER must be a non-negative integer"
  [[ -z "$KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS" || "$KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS" =~ ^(-1|[0-9]+)$ ]] ||
    release_die "KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS must be -1 or a non-negative integer"
  MAX_CONTEXT_TOKENS="${MAX_CONTEXT_TOKENS:-auto}"
  if [[ "$mode" != stop ]]; then
    [[ "$MAX_CONTEXT_TOKENS" == auto ]] || { [[ "$MAX_CONTEXT_TOKENS" =~ ^[1-9][0-9]{0,6}$ ]] && ((MAX_CONTEXT_TOKENS <= 1048576)); } ||
      release_die "MAX_CONTEXT_TOKENS must be auto or in 1..1048576"
  fi
  [[ -z "$KV_POOL_SIZE" || "$KV_POOL_SIZE" =~ ^[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?$ ]] ||
    release_die "KV_POOL_SIZE must use B, MB, GB, MiB or GiB"
  [[ "$HOST_CACHE_BYTES" == auto || "$HOST_CACHE_BYTES" =~ ^[0-9]+([.][0-9]{1,6})?(B|MB|GB|MiB|GiB)?$ ]] ||
    release_die "HOST_CACHE_BYTES must be auto, 0, or a byte size"
  case "${HOST_CACHE_PLACEMENT:-auto}" in auto|local|spark) ;; *) release_die "HOST_CACHE_PLACEMENT must be auto, local or spark" ;; esac
  release_kv_tier_normalize "${KV_TIER:-off}" KV_TIER
  release_validate_expert_swap_boundary "${EXPERT_SWAP_BOUNDARY:-off}"
  release_validate_expert_prefill_on_card "${EXPERT_PREFILL_ON_CARD:-none}"
  [[ "$ADDR" == *:* ]] || release_die "ADDR must be HOST:PORT"
  [[ -n "$MODEL_ID" && "$MODEL_ID" == */* && "$MODEL_ID" != *[[:space:]]* ]] ||
    release_die "MODEL_ID must be a Hugging Face repository ID"
  # The generic family launcher can serve a named local snapshot. Stop never
  # opens the checkpoint, so its revision cannot affect cleanup scope.
  if [[ "$mode" != stop ]]; then
    [[ -z "$MODEL_REVISION" || "$MODEL_REVISION" =~ ^[0-9a-f]{40,64}$ ]] ||
      release_die "MODEL_REVISION must be empty or a 40..64 lowercase hex revision"
  fi

  release_validate_tp2_options
  if [[ "$mode" != stop ]]; then
    release_validate_spark_count

    local missing_b=0 present_b=0 spark_required="$SPARK_COUNT"
    for ((release_i = 0; release_i < spark_required; release_i++)); do
      local host_name="SPARK_${release_i}_HOST"
      local lane_a_name="SPARK_${release_i}_LANE_A"
      local lane_b_name="SPARK_${release_i}_LANE_B"
      if ((release_i < spark_required)); then
        [[ -n "${!host_name}" ]] || release_die "$host_name must not be empty"
        [[ "${!lane_a_name}" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]] || release_die "$lane_a_name must be an IPv4 address"
      fi
      if [[ -n "${!lane_b_name}" ]]; then
        ((present_b += 1))
      else
        ((missing_b += 1))
      fi
    done
    ((present_b == 0 || missing_b == 0)) || release_die "secondary Spark rail must provide all $SPARK_COUNT active LANE_B values or none"
  else
    # Cleanup discovers the hosts itself; serving topology, GPU layout, model
    # format and the reduction rail are launch requirements, not stop safety.
    release_validate_stop_config
  fi

  for release_image_name in COORDINATOR_DOCKER_DEV COORDINATOR_DOCKER_INFERENCE SPARK_EXPERT_DOCKER_DEV SPARK_EXPERT_DOCKER_INFERENCE; do
    [[ -n "${!release_image_name}" && "${!release_image_name}" != *[[:space:]]* ]] || release_die "$release_image_name must be a Docker image reference"
  done

  RELEASE_CONFIG="$(realpath "$config")"
  RELEASE_MODEL_ID="$MODEL_ID"
  RELEASE_MODEL_REVISION="$MODEL_REVISION"
  # The native API advertises the launched checkpoint's id (the daemon derives
  # it from the snapshot path), or SERVED_MODEL_ID when the config names one.
  RELEASE_NATIVE_API_MODEL_ID="${SERVED_MODEL_ID:-$MODEL_ID}"
  # INSTANCE names a launch that runs beside others on disjoint hardware: its
  # coordinator container is cuteafd-coordinator-INSTANCE, exactly the suffix
  # scripts/launch/run-family.sh derives from the same key, so pickers and stops
  # can never touch another agent's server. Empty keeps the single shared
  # cuteafd-coordinator. Derived here, from the constant, so every caller
  # (run.sh, stop.sh, build.sh) uses the same name and a repeated load cannot
  # double-suffix it. Spark workers stay host+port keyed: their names already
  # carry the host and the expert port, so two launches on that host would
  # collide on the port regardless of INSTANCE.
  RELEASE_COORDINATOR_CONTAINER_NAME="${RELEASE_COORDINATOR_CONTAINER_NAME}${INSTANCE:+-$INSTANCE}"
}

# Stop-only configuration validation.
#
# Cleanup launches nothing, so an incomplete or unsupported serving topology
# must not block it. SPARK_COUNT is launch topology: stop accepts any
# non-negative integer count, or its absence, and cleans every Spark host the
# file names. LANE_A/B, GPU layout,
# model variant/format and EXL3 combination rules are also launch-only. What
# remains is the safety contract: the parser, known-key, quoting and every
# value-domain check above already ran, and a named Spark host must be a safe
# token because cleanup interpolates it into SSH arguments and container names.
# The accepted shape is Docker's own container-name rule
# ([A-Za-z0-9][A-Za-z0-9_.-]*): it preserves every alias the launcher can
# already use, including a trailing separator, while rejecting whitespace,
# shell metacharacters, `user@host` and IPv6 literals.
release_validate_stop_config() {
  local name value
  [[ -z "$SPARK_COUNT" || "$SPARK_COUNT" =~ ^[0-9]+$ ]] ||
    release_die "SPARK_COUNT must be a non-negative integer"
  for name in $(compgen -v SPARK_ 2>/dev/null || true); do
    [[ "$name" =~ ^SPARK_[0-9]+_HOST$ ]] || continue
    value="${!name:-}"
    [[ -n "$value" ]] || continue
    [[ "$value" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
      release_die "$name is not a safe host token: $value"
  done
}

# release_resolve_coordinator_gpus SELECTORS COUNT: the coordinator GPUs a
# launch uses, primary first, for every family and ./wip.sh. SELECTORS is
# COORDINATOR_GPUS (one or two host indices, PCI bus ids or GPU UUIDs; empty
# selects by index); COUNT is auto, 1 or 2, and an explicit list must name that
# many. Each named GPU must exist and the two must differ. Sets the
# RELEASE_COORDINATOR_GPU_{INDICES,UUIDS} arrays (logical order) and the
# primary's RELEASE_COORDINATOR_GPU_{UUID,HOST_INDEX}.
release_resolve_coordinator_gpus() {
  local resolved index uuid pci
  local -a extra=()
  if ((${dry_run_total_capacity:-0} != 0)) || [[ -n "${dry_run_card_memory_sample:-}" ]]; then
    extra=(--total-capacity)
  fi
  resolved="$(python3 "$(dirname "${BASH_SOURCE[0]}")/coordinator-gpus.py" resolve --selectors "$1" --count "$2" ${extra[@]+"${extra[@]}"})" ||
    exit 2
  RELEASE_COORDINATOR_GPU_INDICES=() RELEASE_COORDINATOR_GPU_UUIDS=()
  while read -r index uuid pci; do
    RELEASE_COORDINATOR_GPU_INDICES+=("$index")
    RELEASE_COORDINATOR_GPU_UUIDS+=("$uuid")
  done <<<"$resolved"
  ((${#RELEASE_COORDINATOR_GPU_UUIDS[@]})) || release_die "nvidia-smi reported no coordinator GPU"
  RELEASE_COORDINATOR_GPU_UUID="${RELEASE_COORDINATOR_GPU_UUIDS[0]}"
  RELEASE_COORDINATOR_GPU_HOST_INDEX="${RELEASE_COORDINATOR_GPU_INDICES[0]}"
  release_validate_resolved_coordinator_gpus
}

# release_admit_coordinator_gpus UUID_CSV DEPLOYMENT_JSON [--reclaim-pid PID]...:
# each selected GPU holds its logical device's planned fixed owners (the KV pool
# sizes itself), crediting memory the container being replaced holds. Fails
# before any container starts.
release_admit_coordinator_gpus() {
  local uuids="$1" deployment="$2"
  shift 2
  local -a extra=()
  if ((${dry_run_total_capacity:-0} != 0)) || [[ -n "${dry_run_card_memory_sample:-}" ]]; then
    extra=(--total-capacity)
  fi
  python3 "$(dirname "${BASH_SOURCE[0]}")/coordinator-gpus.py" admit --uuids "$uuids" --deployment /dev/stdin ${extra[@]+"${extra[@]}"} "$@" \
    <<<"$deployment" || exit 2
}

# release_coordinator_reclaim_args CONTAINER: --reclaim-pid for each process of
# the coordinator a --restart replaces, so GPU memory it holds counts as free.
release_coordinator_reclaim_args() {
  local pid
  RELEASE_RECLAIM_ARGS=()
  docker container inspect "$1" >/dev/null 2>&1 || return 0
  while IFS= read -r pid; do
    pid="$(release_trim "$pid")"
    [[ "$pid" =~ ^[0-9]+$ ]] && RELEASE_RECLAIM_ARGS+=(--reclaim-pid "$pid")
  done < <(docker top "$1" -eo pid 2>/dev/null | tail -n +2 || true)
  return 0
}

release_resolve_local_model_revision() {
  local hf_home="$1"
  local model_root="$hf_home/hub/models--${RELEASE_MODEL_ID//\//--}"
  if [[ -z "$RELEASE_MODEL_REVISION" ]]; then
    RELEASE_MODEL_REVISION="$(release_resolve_model_revision "$RELEASE_MODEL_ID" "" "$hf_home")" ||
      release_die "MODEL_REVISION is empty and the revision of $RELEASE_MODEL_ID could not be resolved (error above); fix that, or set MODEL_REVISION"
  fi
  [[ "$RELEASE_MODEL_REVISION" =~ ^[0-9a-f]{40,64}$ ]] ||
    release_die "resolved model revision is not 40..64 lowercase hex: $RELEASE_MODEL_REVISION"
  [[ -d "$model_root/snapshots/$RELEASE_MODEL_REVISION" ]] ||
    release_die "model snapshot is missing: $RELEASE_MODEL_ID@$RELEASE_MODEL_REVISION"
}

# Two or three Spark ranks form the compact EXL3 topology (TP2 or TP3), not
# RTX tensor parallelism. Keep the coordinator ceiling explicit; never raise it
# to fit.
release_spark_compact_active() {
  case "$SPARK_COUNT" in
    2|3) return 0 ;;
    *) return 1 ;;
  esac
}


release_spark_values() {
  local field="$1" i name
  for ((i = 0; i < SPARK_COUNT; i++)); do
    name="SPARK_${i}_${field}"
    printf '%s\n' "${!name}"
  done
}

# Release and WIP must advertise the same compiled extra Spark roles. TP4 is
# built separately; unequal worlds select deduplicated width artifacts.
release_spark_tp_roles_default() {
  printf '%s\n' 'tp2;tp3;tp5;tp6;tp7;tp8'
}

release_spark_tp_roles_canonical() {
  local raw="$1" source_name="${2:-CUTEAFD_RELEASE_SPARK_TP_ROLES}"
  local entry prior
  local -a parts=() selected=()
  [[ -n "$raw" ]] || return 0
  [[ "$raw" != *";;"* && "$raw" != ";"* && "$raw" != *";" && "$raw" != *$'\n'* ]] ||
    release_die "$source_name is not a ';'-separated role list: $raw"
  IFS=';' read -ra parts <<<"$raw"
  for entry in "${parts[@]}"; do
    case "$entry" in
      tp2|tp3|tp5|tp6|tp7|tp8) ;;
      *) release_die "$source_name accepts only tp2, tp3, tp5, tp6, tp7 and tp8, got: $entry" ;;
    esac
    for prior in ${selected[@]+"${selected[@]}"}; do
      [[ "$prior" != "$entry" ]] ||
        release_die "$source_name lists $entry more than once"
    done
    selected+=("$entry")
  done
  printf '%s\n' "${selected[@]}" | sort | paste -sd';' -
}

release_validate_spark_count() {
  [[ "$SPARK_COUNT" =~ ^[0-8]$ ]] || release_die "SPARK_COUNT must be in 0..8"
}

release_hosts_csv() { release_spark_values HOST | paste -sd, -; }
release_lane_a_csv() { release_spark_values LANE_A | paste -sd, -; }
release_lane_b_csv() {
  [[ -n "$SPARK_0_LANE_B" ]] || return 0
  release_spark_values LANE_B | paste -sd, -
}

# Optional RDMA/verbs tuning values shared by run.sh and the isolated candidate
# launcher. They are forwarded to both roles only when the operator sets them;
# an empty value keeps the transport's own device selection. The device map is
# `local-ip=device` comma-separated and must name unique IPv4 sources, which is
# what multi-homed six-rank hosts (rhea/moa) need to pin a rail.
release_validate_verbs_device_map() {
  local map="${CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP:-}"
  [[ -n "$map" ]] || return 0
  local -a entries=() seen_ips=()
  local entry ip dev prior
  IFS=',' read -ra entries <<<"$map"
  for entry in "${entries[@]}"; do
    [[ "$entry" == *=* ]] ||
      release_die "invalid CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP entry: '$entry' (expected local-ip=device)"
    ip="${entry%%=*}"
    dev="${entry#*=}"
    [[ "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ && "$dev" =~ ^[A-Za-z0-9_.:-]+$ ]] ||
      release_die "invalid CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP entry: '$entry' (expected local-ip=device)"
    for prior in ${seen_ips[@]+"${seen_ips[@]}"}; do
      [[ "$ip" != "$prior" ]] ||
        release_die "duplicate CUTEAFD_PROTOCOL_V2_VERBS_HOST_DEVICE_MAP ip: $ip"
    done
    seen_ips+=("$ip")
  done
}

release_expert_hosts_csv() {
  local i lane separator=
  for ((i = 0; i < SPARK_COUNT; i++)); do
    lane="SPARK_${i}_LANE_A"
    printf '%sspark-%s=%s:%s' "$separator" "$i" "${!lane}" "$EXPERT_PORT"
    separator=,
  done
}

# ---------------------------------------------------------------------------
# Managed PeerSwarm lease resolution, port/instance derivation & persistence.
#
# Under managed PeerSwarm execution (PEERSWARM_RESOURCE_TICKET /
# PEERSWARM_LOCKS_HELD / PEERSWARM_SPARK_HOSTS / PEERSWARM_GPU_DEVICES /
# PEERSWARM_GPU_LOCKS set):
# - Leased Sparks come from PEERSWARM_SPARK_HOSTS when set (including explicit
#   empty ""), else derived from PEERSWARM_LOCKS_HELD (`sparks` ->
#   ostrich,dodo,emu,kiwi; concrete Spark names verbatim; no Spark locks ->
#   empty leased Spark set).
# - Leased GPUs come from PEERSWARM_GPU_DEVICES when set, else
#   PEERSWARM_GPU_LOCKS, else `gpu<N>` entries in PEERSWARM_LOCKS_HELD.
# - Missing/invalid PEERSWARM_LOCKS_HELD when PEERSWARM_RESOURCE_TICKET is set,
#   or explicit SPARK_HOSTS / COORDINATOR_GPUS outside the lease, fail closed.
# - Unset/default INSTANCE, ADDR, and EXPERT_PORT derive deterministically from
#   the ticket/lease (EXPERT_PORT spaced >= 200 to clear V4.1's +100 encoder).
# ---------------------------------------------------------------------------
RELEASE_MANAGED_LEASE=0
RELEASE_LEASE_TICKET=""
RELEASE_LEASE_KEY=""
RELEASE_LEASE_LOCKS=()
RELEASE_LEASE_SPARKS=()
RELEASE_LEASE_SEED_LOCKS=()
RELEASE_LEASE_NON_EXCLUSIVE_SEEDS=()
RELEASE_LEASE_GPUS=()
RELEASE_LEASE_INSTANCE=""
RELEASE_LEASE_API_PORT=""
RELEASE_LEASE_EXPERT_PORT=""
RELEASE_STOP_HOSTS_SELECTED=0
RELEASE_MANAGED_LABELS=()
RELEASE_PERSISTED_INSTANCE=""
RELEASE_PERSISTED_ADDR=""
RELEASE_PERSISTED_EXPERT_PORT=""

_release_valid_lock_token() {
  case "$1" in
    sparks|ostrich|dodo|emu|kiwi|rhea|moa|kakapo|cassowary|kakapo-gpu|cassowary-gpu|maxq|maxq-build|build|export-mem|cpu-gate)
      return 0 ;;
    *)
      [[ "$1" =~ ^gpu[0-9]+$ ]]
      ;;
  esac
}

RELEASE_STOP_SKIPPED_FOREIGN=()

_release_append_unique() {
  local -n _arr="$1"
  local item="$2" existing
  for existing in ${_arr[@]+"${_arr[@]}"}; do
    [[ "$existing" != "$item" ]] || return 0
  done
  _arr+=("$item")
}

release_host_in_leased_sparks() {
  local target="$1" item
  for item in ${RELEASE_LEASE_SPARKS[@]+"${RELEASE_LEASE_SPARKS[@]}"}; do
    [[ "$item" != "$target" ]] || return 0
  done
  return 1
}

release_host_in_leased_seed_locks() {
  local target="$1" item
  for item in ${RELEASE_LEASE_SEED_LOCKS[@]+"${RELEASE_LEASE_SEED_LOCKS[@]}"}; do
    [[ "$item" != "$target" ]] || return 0
  done
  return 1
}

release_host_allowed_by_lease() {
  release_host_in_leased_sparks "$1" || release_host_in_leased_seed_locks "$1"
}

release_lock_in_lease() {
  local target="$1" item
  for item in ${RELEASE_LEASE_LOCKS[@]+"${RELEASE_LEASE_LOCKS[@]}"}; do
    [[ "$item" != "$target" ]] || return 0
  done
  return 1
}

# True when HOST is a dual-use 3-slot build seed (kakapo/cassowary) held WITHOUT
# an exclusive all-slot serving lease (either missing its companion `HOST-gpu`
# lock, or live PeerSwarm status confirms the ticket holds fewer than all slots
# of `HOST` / `HOST-gpu`). Exclusive serving leases from `sparks:N` or
# `--exclusive HOST,HOST-gpu` get full leased-worker ownership checks/cleanup
# just like ostrich..moa.
release_host_shared_seed_lease() {
  release_is_lan_seed "$1" || return 1
  if ! release_lock_in_lease "${1}-gpu"; then
    return 0
  fi
  local s
  for s in ${RELEASE_LEASE_NON_EXCLUSIVE_SEEDS[@]+"${RELEASE_LEASE_NON_EXCLUSIVE_SEEDS[@]}"}; do
    [[ "$s" != "$1" ]] || return 0
  done
  return 1
}

# Inspect live PeerSwarm resource status (only when a dual-use seed + companion
# `-gpu` lock is present) to verify all-slot exclusive ownership of both `seed`
# and `seed-gpu`. Fails closed by classifying a candidate seed as non-exclusive
# (shared) whenever ticket metadata, `peerswarm --json resource status`, JSON
# payload, resource rows, or matching holder/slot data is unavailable or
# incomplete.
_release_detect_non_exclusive_seeds() {
  RELEASE_LEASE_NON_EXCLUSIVE_SEEDS=()
  local -a candidates=()
  local seed_host
  for seed_host in ${RELEASE_LEASE_SEED_LOCKS[@]+"${RELEASE_LEASE_SEED_LOCKS[@]}"}; do
    if release_lock_in_lease "${seed_host}-gpu"; then
      candidates+=("$seed_host")
    fi
  done
  ((${#candidates[@]} > 0)) || return 0

  local mark_all_shared=0
  local ps_bin="${PEERSWARM_BIN:-}"
  if [[ -z "${RELEASE_LEASE_TICKET:-}" ]]; then
    mark_all_shared=1
  elif [[ -z "$ps_bin" || ! -x "$ps_bin" ]]; then
    if [[ -n "${PEERSWARM_ROOT:-}" && -x "${PEERSWARM_ROOT}/peerswarm/target/release/peerswarm" ]]; then
      ps_bin="${PEERSWARM_ROOT}/peerswarm/target/release/peerswarm"
    elif command -v peerswarm >/dev/null 2>&1; then
      ps_bin="$(command -v peerswarm)"
    else
      mark_all_shared=1
    fi
  fi

  local status_json=""
  if ((!mark_all_shared)); then
    local ps_root="${PEERSWARM_ROOT:-}"
    if [[ -z "$ps_root" && -n "${repo_root:-}" && -f "${repo_root}/peerswarm.toml" ]]; then
      ps_root="$repo_root"
    fi
    local -a ps_cmd=("$ps_bin")
    [[ -z "$ps_root" ]] || ps_cmd+=(--root "$ps_root")
    ps_cmd+=(--json resource status)
    if ! status_json="$("${ps_cmd[@]}" 2>/dev/null)" || [[ -z "$status_json" ]]; then
      mark_all_shared=1
    fi
  fi

  if ((mark_all_shared)); then
    for seed_host in "${candidates[@]}"; do
      _release_append_unique RELEASE_LEASE_NON_EXCLUSIVE_SEEDS "$seed_host"
    done
    return 0
  fi

  local shared_list=""
  if ! shared_list="$(python3 -c '
import json, sys
ticket = sys.argv[1]
seeds = sys.argv[2:]
data = json.load(sys.stdin)
if not isinstance(data, dict) or not isinstance(data.get("resources"), list):
    for seed in seeds:
        print(seed)
    raise SystemExit(0)
rows = {r.get("name"): r for r in data["resources"] if isinstance(r, dict)}

def _exclusive_row(row, expected_ticket):
    if not isinstance(row, dict):
        return False
    cap = row.get("capacity")
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        return False
    holders = row.get("holders")
    if not isinstance(holders, list) or len(holders) != 1:
        return False
    holder = holders[0]
    if not isinstance(holder, dict) or str(holder.get("seq")) != expected_ticket:
        return False
    slots = holder.get("slots")
    return (
        isinstance(slots, list)
        and all(isinstance(x, int) and not isinstance(x, bool) for x in slots)
        and sorted(slots) == list(range(cap))
    )

for seed in seeds:
    if not (_exclusive_row(rows.get(seed), ticket) and _exclusive_row(rows.get(f"{seed}-gpu"), ticket)):
        print(seed)
' "$RELEASE_LEASE_TICKET" "${candidates[@]}" <<<"$status_json" 2>/dev/null
  )"; then
    for seed_host in "${candidates[@]}"; do
      _release_append_unique RELEASE_LEASE_NON_EXCLUSIVE_SEEDS "$seed_host"
    done
    return 0
  fi

  local s
  while IFS= read -r s; do
    [[ -n "$s" ]] || continue
    _release_append_unique RELEASE_LEASE_NON_EXCLUSIVE_SEEDS "$s"
  done <<<"$shared_list"
}

release_gpu_in_leased_gpus() {
  local target="$1" item
  for item in ${RELEASE_LEASE_GPUS[@]+"${RELEASE_LEASE_GPUS[@]}"}; do
    [[ "$item" != "$target" ]] || return 0
  done
  return 1
}

release_resolve_managed_lease() {
  RELEASE_MANAGED_LEASE=0
  RELEASE_LEASE_TICKET=""
  RELEASE_LEASE_KEY=""
  RELEASE_LEASE_LOCKS=()
  RELEASE_LEASE_SPARKS=()
  RELEASE_LEASE_SEED_LOCKS=()
  RELEASE_LEASE_NON_EXCLUSIVE_SEEDS=()
  RELEASE_LEASE_GPUS=()
  RELEASE_LEASE_INSTANCE=""
  RELEASE_LEASE_API_PORT=""
  RELEASE_LEASE_EXPERT_PORT=""

  local ticket="${PEERSWARM_RESOURCE_TICKET:-}"
  local locks_raw="${PEERSWARM_LOCKS_HELD:-}"
  local has_spark_env=0 has_gpu_dev_env=0 has_gpu_lock_env=0
  [[ ! -v PEERSWARM_SPARK_HOSTS ]] || has_spark_env=1
  [[ ! -v PEERSWARM_GPU_DEVICES ]] || has_gpu_dev_env=1
  [[ ! -v PEERSWARM_GPU_LOCKS ]] || has_gpu_lock_env=1

  if [[ -z "$ticket" && -z "$locks_raw" && "$has_spark_env" == 0 && "$has_gpu_dev_env" == 0 && "$has_gpu_lock_env" == 0 ]]; then
    return 0
  fi

  RELEASE_MANAGED_LEASE=1
  if [[ -n "$ticket" ]]; then
    [[ "$ticket" =~ ^[1-9][0-9]*$ ]] ||
      release_die "invalid PEERSWARM_RESOURCE_TICKET: $ticket (expected positive integer)"
    [[ -n "$locks_raw" ]] ||
      release_die "PEERSWARM_RESOURCE_TICKET=$ticket is set without PEERSWARM_LOCKS_HELD; refusing unmanaged fallback"
    RELEASE_LEASE_TICKET="$ticket"
  fi

  local -a derived_sparks=() derived_gpus=()
  if [[ -n "$locks_raw" ]]; then
    [[ "$locks_raw" != ,* && "$locks_raw" != *, && "$locks_raw" != *,,* && "$locks_raw" != *[[:space:]]* ]] ||
      release_die "invalid PEERSWARM_LOCKS_HELD: $locks_raw"
    local -a raw_tokens=()
    local tok
    IFS=, read -r -a raw_tokens <<<"$locks_raw"
    for tok in "${raw_tokens[@]}"; do
      _release_valid_lock_token "$tok" ||
        release_die "invalid lock token '$tok' in PEERSWARM_LOCKS_HELD=$locks_raw"
      _release_append_unique RELEASE_LEASE_LOCKS "$tok"
      case "$tok" in
        sparks)
          _release_append_unique derived_sparks ostrich
          _release_append_unique derived_sparks dodo
          _release_append_unique derived_sparks emu
          _release_append_unique derived_sparks kiwi
          ;;
        ostrich|dodo|emu|kiwi|rhea|moa)
          _release_append_unique derived_sparks "$tok"
          ;;
        kakapo|cassowary)
          # Dual-use build seeds (capacity=3) are NOT implicitly owned serving
          # Sparks unless PeerSwarm grants them in PEERSWARM_SPARK_HOSTS, their
          # companion GPU lock (`HOST-gpu`) is also held, or the config
          # explicitly names them in SPARK_HOSTS.
          _release_append_unique RELEASE_LEASE_SEED_LOCKS "$tok"
          ;;
        gpu[0-9]*)
          _release_append_unique derived_gpus "${tok#gpu}"
          ;;
      esac
    done
    _release_detect_non_exclusive_seeds
    local seed_host
    for seed_host in ${RELEASE_LEASE_SEED_LOCKS[@]+"${RELEASE_LEASE_SEED_LOCKS[@]}"}; do
      if ! release_host_shared_seed_lease "$seed_host"; then
        _release_append_unique derived_sparks "$seed_host"
      fi
    done
  fi

  if ((has_spark_env)); then
    local sh_raw="${PEERSWARM_SPARK_HOSTS}"
    if [[ -n "$sh_raw" ]]; then
      [[ "$sh_raw" != ,* && "$sh_raw" != *, && "$sh_raw" != *,,* && "$sh_raw" != *[[:space:]]* ]] ||
        release_die "invalid PEERSWARM_SPARK_HOSTS: $sh_raw"
      local -a env_sparks=()
      local h d seen_h=","
      IFS=, read -r -a env_sparks <<<"$sh_raw"
      for h in "${env_sparks[@]}"; do
        [[ "$h" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] ||
          release_die "invalid host '$h' in PEERSWARM_SPARK_HOSTS=$sh_raw"
        [[ "$seen_h" != *",$h,"* ]] ||
          release_die "duplicate host '$h' in PEERSWARM_SPARK_HOSTS=$sh_raw"
        seen_h+="$h,"
        if [[ -n "$locks_raw" ]]; then
          local covered=0
          for d in ${derived_sparks[@]+"${derived_sparks[@]}"} ${RELEASE_LEASE_SEED_LOCKS[@]+"${RELEASE_LEASE_SEED_LOCKS[@]}"}; do
            [[ "$d" != "$h" ]] || { covered=1; break; }
          done
          ((covered)) ||
            release_die "PEERSWARM_SPARK_HOSTS=$sh_raw names host '$h' outside PEERSWARM_LOCKS_HELD=$locks_raw"
        fi
        RELEASE_LEASE_SPARKS+=("$h")
      done
    fi
  else
    RELEASE_LEASE_SPARKS=(${derived_sparks[@]+"${derived_sparks[@]}"})
  fi

  if ((has_gpu_dev_env)); then
    local gd_raw="${PEERSWARM_GPU_DEVICES}"
    if [[ -n "$gd_raw" ]]; then
      [[ "$gd_raw" =~ ^[0-9]+(,[0-9]+)*$ ]] ||
        release_die "invalid PEERSWARM_GPU_DEVICES: $gd_raw"
      local -a env_gpus=()
      local g dg seen_g=","
      IFS=, read -r -a env_gpus <<<"$gd_raw"
      for g in "${env_gpus[@]}"; do
        [[ "$seen_g" != *",$g,"* ]] ||
          release_die "duplicate GPU '$g' in PEERSWARM_GPU_DEVICES=$gd_raw"
        seen_g+="$g,"
        if [[ -n "$locks_raw" ]]; then
          local gcov=0
          for dg in ${derived_gpus[@]+"${derived_gpus[@]}"}; do
            [[ "$dg" != "$g" ]] || { gcov=1; break; }
          done
          ((gcov)) ||
            release_die "PEERSWARM_GPU_DEVICES=$gd_raw names GPU '$g' outside PEERSWARM_LOCKS_HELD=$locks_raw"
        fi
        RELEASE_LEASE_GPUS+=("$g")
      done
    fi
  elif ((has_gpu_lock_env)); then
    local gl_raw="${PEERSWARM_GPU_LOCKS}"
    if [[ -n "$gl_raw" ]]; then
      [[ "$gl_raw" =~ ^gpu[0-9]+(,gpu[0-9]+)*$ ]] ||
        release_die "invalid PEERSWARM_GPU_LOCKS: $gl_raw"
      local -a env_glocks=()
      local gl g dg seen_g=","
      IFS=, read -r -a env_glocks <<<"$gl_raw"
      for gl in "${env_glocks[@]}"; do
        g="${gl#gpu}"
        [[ "$seen_g" != *",$g,"* ]] ||
          release_die "duplicate GPU lock '$gl' in PEERSWARM_GPU_LOCKS=$gl_raw"
        seen_g+="$g,"
        if [[ -n "$locks_raw" ]]; then
          local gcov=0
          for dg in ${derived_gpus[@]+"${derived_gpus[@]}"}; do
            [[ "$dg" != "$g" ]] || { gcov=1; break; }
          done
          ((gcov)) ||
            release_die "PEERSWARM_GPU_LOCKS=$gl_raw names '$gl' outside PEERSWARM_LOCKS_HELD=$locks_raw"
        fi
        RELEASE_LEASE_GPUS+=("$g")
      done
    fi
  else
    RELEASE_LEASE_GPUS=(${derived_gpus[@]+"${derived_gpus[@]}"})
  fi

  local slot=0
  if [[ -n "$RELEASE_LEASE_TICKET" ]]; then
    RELEASE_LEASE_KEY="t${RELEASE_LEASE_TICKET}"
    RELEASE_LEASE_INSTANCE="ps-t${RELEASE_LEASE_TICKET}"
    slot=$((10#$RELEASE_LEASE_TICKET % 200))
  else
    local -a sorted_gpus=() sorted_sparks=()
    if ((${#RELEASE_LEASE_GPUS[@]})); then
      mapfile -t sorted_gpus < <(printf '%s\n' "${RELEASE_LEASE_GPUS[@]}" | sort -n)
    fi
    if ((${#RELEASE_LEASE_SPARKS[@]})); then
      mapfile -t sorted_sparks < <(printf '%s\n' "${RELEASE_LEASE_SPARKS[@]}" | LC_ALL=C sort)
    fi
    local spec="g=$(IFS=,; printf '%s' "${sorted_gpus[*]}");s=$(IFS=,; printf '%s' "${sorted_sparks[*]}")"
    local h8 h_int
    h8="$(printf '%s' "$spec" | sha256sum | cut -c1-8)"
    h_int=$((16#$h8))
    RELEASE_LEASE_KEY="l-${h8}"
    RELEASE_LEASE_INSTANCE="ps-${h8}"
    if ((${#sorted_gpus[@]} == 1)) && [[ "${sorted_gpus[0]}" == 0 ]]; then
      slot=$((h_int % 64))
    elif ((${#sorted_gpus[@]} == 1)) && [[ "${sorted_gpus[0]}" == 1 ]]; then
      slot=$((64 + (h_int % 64)))
    elif ((${#sorted_gpus[@]} >= 2)); then
      slot=$((128 + (h_int % 32)))
    else
      slot=$((160 + (h_int % 40)))
    fi
  fi
  RELEASE_LEASE_API_PORT=$((18000 + slot))
  RELEASE_LEASE_EXPERT_PORT=$((20000 + slot * 200))
}

release_validate_spark_hosts_against_lease() {
  local csv="${1:-}"
  ((RELEASE_MANAGED_LEASE)) || return 0
  [[ -n "$csv" ]] || return 0
  local -a requested=()
  local host
  IFS=, read -r -a requested <<<"$csv"
  for host in "${requested[@]}"; do
    [[ -n "$host" ]] || continue
    if ! release_host_allowed_by_lease "$host"; then
      local leased_desc="<none>"
      ((${#RELEASE_LEASE_SPARKS[@]} == 0)) || leased_desc="$(IFS=,; echo "${RELEASE_LEASE_SPARKS[*]}")"
      release_die "SPARK_HOSTS=$csv requests Spark host '$host' outside managed lease Spark set ($leased_desc)"
    fi
  done
}

release_validate_coordinator_gpu_selectors_against_lease() {
  local selectors="${1:-}"
  ((RELEASE_MANAGED_LEASE)) || return 0
  [[ -n "$selectors" ]] || return 0
  local -a entries=()
  local entry
  IFS=, read -r -a entries <<<"$selectors"
  for entry in "${entries[@]}"; do
    entry="$(release_trim "$entry")"
    [[ "$entry" =~ ^[0-9]+$ ]] || continue
    if ! release_gpu_in_leased_gpus "$entry"; then
      local leased_desc="<none>"
      ((${#RELEASE_LEASE_GPUS[@]} == 0)) || leased_desc="$(IFS=,; echo "${RELEASE_LEASE_GPUS[*]}")"
      release_die "COORDINATOR_GPUS=$selectors requests GPU $entry outside managed lease GPU set ($leased_desc)"
    fi
  done
}

release_validate_resolved_coordinator_gpus() {
  ((${RELEASE_MANAGED_LEASE:-0})) || return 0
  local idx
  for idx in ${RELEASE_COORDINATOR_GPU_INDICES[@]+"${RELEASE_COORDINATOR_GPU_INDICES[@]}"}; do
    if ! release_gpu_in_leased_gpus "$idx"; then
      local leased_desc="<none>"
      ((${#RELEASE_LEASE_GPUS[@]} == 0)) || leased_desc="$(IFS=,; echo "${RELEASE_LEASE_GPUS[*]}")"
      release_die "selected coordinator GPU $idx is outside managed lease GPU set ($leased_desc)"
    fi
  done
}

release_managed_docker_labels() {
  local inst="$1" addr="$2" expert_port="$3" gpu_csv="${4:-}" spark_host="${5:-}"
  RELEASE_MANAGED_LABELS=()
  ((${RELEASE_MANAGED_LEASE:-0})) || return 0
  RELEASE_MANAGED_LABELS=(
    --label "io.cuteafd.serving.instance=${inst:-default}"
    --label "io.cuteafd.serving.addr=$addr"
    --label "io.cuteafd.serving.expert_port=$expert_port"
  )
  [[ -z "${RELEASE_LEASE_TICKET:-}" ]] ||
    RELEASE_MANAGED_LABELS+=(--label "io.peerswarm.ticket_seq=$RELEASE_LEASE_TICKET")
  [[ -z "$gpu_csv" ]] ||
    RELEASE_MANAGED_LABELS+=(--label "io.peerswarm.gpu_devices=$gpu_csv")
  [[ -z "$spark_host" ]] ||
    RELEASE_MANAGED_LABELS+=(--label "io.peerswarm.spark_host=$spark_host")
}

# Verify whether a local coordinator container belongs to the current managed
# PeerSwarm lease (same ticket_seq OR all its labeled GPU devices are held
# exclusively by this lease). Returns 0 when owned, 1 when owned by another
# lease or unverifiable under a partial GPU lease.
release_local_container_owned_by_lease() {
  local container="$1"
  ((${RELEASE_MANAGED_LEASE:-0})) || return 0
  local meta="" c_ticket="" c_gpus=""
  meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}' "$container" 2>/dev/null || true)"
  IFS='|' read -r c_ticket c_gpus <<<"$meta"
  [[ "$c_ticket" != "<no value>" ]] || c_ticket=""
  [[ "$c_gpus" != "<no value>" ]] || c_gpus=""
  if [[ -n "$c_ticket" && -n "${RELEASE_LEASE_TICKET:-}" && "$c_ticket" == "$RELEASE_LEASE_TICKET" ]]; then
    return 0
  fi
  if [[ -n "$c_gpus" ]]; then
    local -a cg_arr=()
    local g
    IFS=, read -r -a cg_arr <<<"$c_gpus"
    ((${#cg_arr[@]} > 0)) || return 1
    for g in "${cg_arr[@]}"; do
      [[ -n "$g" ]] || continue
      if ! release_gpu_in_leased_gpus "$g"; then
        return 1
      fi
    done
    return 0
  fi
  if [[ -n "$c_ticket" ]]; then
    return 1
  fi
  # Unlabeled container: safe only if this lease owns all coordinator GPUs or
  # the container carries our own ticket-derived unique name.
  if ((${#RELEASE_LEASE_GPUS[@]} >= 2)) || [[ -n "${RELEASE_LEASE_INSTANCE:-}" && "$container" == "cuteafd-coordinator-${RELEASE_LEASE_INSTANCE}" ]]; then
    return 0
  fi
  return 1
}

# Describe any PeerSwarm lease labels (`io.peerswarm.ticket_seq`,
# `io.peerswarm.gpu_devices`, `io.peerswarm.spark_host`) carried by a local
# container. Prints empty string when unlabeled or unreadable.
release_container_peerswarm_lease_desc() {
  local container="$1" meta="" c_ticket="" c_gpus="" c_spark=""
  meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}|{{index .Config.Labels "io.peerswarm.spark_host"}}' "$container" 2>/dev/null || true)"
  [[ "$meta" == *'|'*'|'* ]] || return 0
  IFS='|' read -r c_ticket c_gpus c_spark <<<"$meta"
  [[ "$c_ticket" != "<no value>" ]] || c_ticket=""
  [[ "$c_gpus" != "<no value>" ]] || c_gpus=""
  [[ "$c_spark" != "<no value>" ]] || c_spark=""
  local -a parts=()
  [[ -z "$c_ticket" ]] || parts+=("ticket=$c_ticket")
  [[ -z "$c_gpus" ]] || parts+=("gpus=$c_gpus")
  [[ -z "$c_spark" ]] || parts+=("spark=$c_spark")
  ((${#parts[@]} == 0)) || printf '%s\n' "$(IFS=,; echo "${parts[*]}")"
}

# Clean any leftover local serving coordinator containers whose labeled GPUs
# lie exclusively inside the allowed GPU set (`target_gpu_csv` when scoped to a
# specific launch's GPUs, otherwise the whole managed lease `RELEASE_LEASE_GPUS`).
# When `own_instance` is non-empty (launch `--restart`), containers carrying our
# own `io.peerswarm.ticket_seq` and a DIFFERENT `io.cuteafd.serving.instance`
# are spared so two servers can share a card inside one lease.
release_stop_leased_coordinator_leftovers() {
  local skip_container="${1:-}" target_gpu_csv="${2:-}" own_instance="${3:-}"
  ((${RELEASE_MANAGED_LEASE:-0})) || return 0
  ((${#RELEASE_LEASE_GPUS[@]} > 0)) || return 0
  local -a allowed_gpus=()
  if [[ -n "$target_gpu_csv" ]]; then
    local tg
    IFS=, read -r -a allowed_gpus <<<"$target_gpu_csv"
    local -a filtered_gpus=()
    for tg in "${allowed_gpus[@]}"; do
      [[ -n "$tg" ]] || continue
      if release_gpu_in_leased_gpus "$tg"; then
        filtered_gpus+=("$tg")
      fi
    done
    allowed_gpus=("${filtered_gpus[@]}")
  else
    allowed_gpus=("${RELEASE_LEASE_GPUS[@]}")
  fi
  ((${#allowed_gpus[@]} > 0)) || return 0
  local -a candidates=()
  mapfile -t candidates < <(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-coordinator' 2>/dev/null || true)
  local cname meta c_ticket c_gpus c_inst failed=0 g ag in_scope all_leased
  for cname in ${candidates[@]+"${candidates[@]}"}; do
    [[ -n "$cname" && "$cname" != "$skip_container" ]] || continue
    [[ "$cname" != cuteafd-coordinator-wip && "$cname" != cuteafd-coordinator-wip-* ]] || continue
    meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}|{{index .Config.Labels "io.cuteafd.serving.instance"}}' "$cname" 2>/dev/null || true)"
    [[ "$meta" == *'|'*'|'* ]] || continue
    IFS='|' read -r c_ticket c_gpus c_inst <<<"$meta"
    [[ "$c_ticket" != "<no value>" ]] || c_ticket=""
    [[ "$c_gpus" != "<no value>" ]] || c_gpus=""
    [[ "$c_inst" != "<no value>" ]] || c_inst=""
    [[ -n "$c_gpus" ]] || continue
    all_leased=1
    local -a cg_arr=()
    IFS=, read -r -a cg_arr <<<"$c_gpus"
    for g in "${cg_arr[@]}"; do
      [[ -n "$g" ]] || continue
      in_scope=0
      for ag in "${allowed_gpus[@]}"; do
        if [[ "$ag" == "$g" ]]; then
          in_scope=1
          break
        fi
      done
      if ((!in_scope)); then
        all_leased=0
        break
      fi
    done
    if ((all_leased)); then
      if [[ -n "$own_instance" && -n "${RELEASE_LEASE_TICKET:-}" && "$c_ticket" == "$RELEASE_LEASE_TICKET" && -n "$c_inst" && "$c_inst" != "$own_instance" ]]; then
        echo "  coordinator: sparing same-lease sibling container $cname (ticket=$RELEASE_LEASE_TICKET, instance=$c_inst)"
        continue
      fi
      echo "  coordinator: cleaning leftover leased container $cname (ticket=${c_ticket:-none}, gpus=$c_gpus)"
      release_stop_local_container "$cname" || failed=1
      if [[ -n "$c_ticket" && "$c_ticket" =~ ^[1-9][0-9]*$ && "$c_ticket" != "${RELEASE_LEASE_TICKET:-}" ]]; then
        rm -f "$(release_launch_identity_dir)/t${c_ticket}.json" 2>/dev/null || true
      fi
    fi
  done
  ((failed == 0))
}

release_launch_identity_dir() {
  if [[ -n "${CUTEAFD_LAUNCH_IDENTITY_DIR:-}" ]]; then
    printf '%s\n' "$CUTEAFD_LAUNCH_IDENTITY_DIR"
  else
    printf '%s/launch-identities\n' "$(cuteafd_cache_root)"
  fi
}

release_save_launch_identity() {
  local instance="$1" addr="$2" expert_port="$3" spark_csv="$4" gpu_csv="$5" family="${6:-}" config_path="${7:-}"
  ((${RELEASE_MANAGED_LEASE:-0})) || return 0
  [[ -n "${RELEASE_LEASE_KEY:-}" ]] || return 0
  local dir probe_url
  dir="$(release_launch_identity_dir)"
  probe_url="$(release_probe_url "$addr")"
  mkdir -p "$dir"
  python3 - "$dir/${RELEASE_LEASE_KEY}.json" "$RELEASE_LEASE_KEY" "${RELEASE_LEASE_TICKET:-}" \
    "$instance" "cuteafd-coordinator${instance:+-$instance}" "$addr" "$probe_url" \
    "$expert_port" "$spark_csv" "$gpu_csv" "$family" "$config_path" <<'PYIDENT'
import json, os, pathlib, sys, tempfile

path = pathlib.Path(sys.argv[1])
ticket_raw = sys.argv[3].strip()
payload = {
    "schema": 1,
    "lease_key": sys.argv[2],
    "ticket_seq": int(ticket_raw) if ticket_raw.isdigit() else None,
    "instance": sys.argv[4],
    "coordinator": sys.argv[5],
    "addr": sys.argv[6],
    "probe_url": sys.argv[7],
    "expert_port": int(sys.argv[8]),
    "spark_hosts": [h for h in sys.argv[9].split(",") if h],
    "coordinator_gpus": [int(g) for g in sys.argv[10].split(",") if g.isdigit()],
    "family": sys.argv[11],
    "config": sys.argv[12],
}
path.parent.mkdir(parents=True, exist_ok=True)
fd, tmp = tempfile.mkstemp(prefix=".launch-id-", dir=path.parent)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)
except BaseException:
    try:
        os.unlink(tmp)
    except OSError:
        pass
    raise
PYIDENT
}

release_load_launch_identity() {
  RELEASE_PERSISTED_INSTANCE=""
  RELEASE_PERSISTED_ADDR=""
  RELEASE_PERSISTED_EXPERT_PORT=""
  ((${RELEASE_MANAGED_LEASE:-0})) || return 1
  [[ -n "${RELEASE_LEASE_KEY:-}" ]] || return 1
  local path
  path="$(release_launch_identity_dir)/${RELEASE_LEASE_KEY}.json"
  [[ -f "$path" ]] || return 1
  local parsed
  parsed="$(python3 - "$path" "$RELEASE_LEASE_KEY" <<'PYLOAD' 2>/dev/null || true
import json, sys
try:
    data = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError):
    sys.exit(1)
if not isinstance(data, dict) or data.get("lease_key") != sys.argv[2]:
    sys.exit(1)
inst = str(data.get("instance") or "")
addr = str(data.get("addr") or "")
port = str(data.get("expert_port") or "")
if any("\t" in v or "\n" in v for v in (inst, addr, port)):
    sys.exit(1)
print(f"{inst}\t{addr}\t{port}")
PYLOAD
)"
  [[ -n "$parsed" ]] || return 1
  IFS=$'\t' read -r RELEASE_PERSISTED_INSTANCE RELEASE_PERSISTED_ADDR RELEASE_PERSISTED_EXPERT_PORT <<<"$parsed"
  return 0
}

release_clear_launch_identity() {
  local expected_instance="${1:-}"
  ((${RELEASE_MANAGED_LEASE:-0})) || return 0
  [[ -n "${RELEASE_LEASE_KEY:-}" ]] || return 0
  local path
  path="$(release_launch_identity_dir)/${RELEASE_LEASE_KEY}.json"
  [[ -f "$path" ]] || return 0
  python3 - "$path" "$RELEASE_LEASE_KEY" "$expected_instance" <<'PYCLR' 2>/dev/null || true
import json, os, sys
path, key, expected = sys.argv[1:4]
try:
    data = json.load(open(path, encoding="utf-8"))
except (OSError, ValueError):
    sys.exit(0)
if isinstance(data, dict) and data.get("lease_key") == key:
    if not expected or str(data.get("instance") or "") == expected:
        os.unlink(path)
PYCLR
}

# ---------------------------------------------------------------------------
# Stop-side Spark host scope.
#
# Launch and topology helpers (release_spark_values) enumerate exactly the
# active SPARK_COUNT ranks. Cleanup must be a superset of that: a previous
# six-rank run can leave release or WIP containers on the fifth/sixth hosts
# even when the configuration currently selects a smaller serving set, and the
# default configuration names those hosts. stop.sh therefore selects every
# Spark host the configuration names, independent of SPARK_COUNT, before
# calling any stop helper. Duplicate names collapse to one host so a repeated
# name is not contacted twice. Launch/restart callers leave RELEASE_STOP_HOSTS
# unset and keep cleaning only the active ranks.
#
# Under managed PeerSwarm execution, cleanup scope is strictly bounded to the
# leased Spark set (empty leased Spark set = ZERO remote Spark actions; never
# widens to unleased SPARK_0..7_HOST ranks). Without an explicit INSTANCE
# (unscoped lease teardown), always stop on ALL leased Sparks even if
# SPARK_HOSTS names a narrower subset.
release_select_stop_hosts() {
  local name host seen_host index
  local -a indices=() seen=()
  RELEASE_STOP_HOSTS=()
  RELEASE_STOP_HOSTS_SELECTED=1
  release_resolve_managed_lease
  if ((RELEASE_MANAGED_LEASE)); then
    release_validate_spark_hosts_against_lease "${SPARK_HOSTS:-}"
    if ((!${RELEASE_INSTANCE_EXPLICIT:-0})); then
      for host in ${RELEASE_LEASE_SPARKS[@]+"${RELEASE_LEASE_SPARKS[@]}"}; do
        [[ -n "$host" ]] || continue
        _release_append_unique RELEASE_STOP_HOSTS "$host"
      done
    fi
    if [[ -n "${SPARK_HOSTS:-}" ]]; then
      local -a explicit_hosts=()
      IFS=, read -r -a explicit_hosts <<<"$SPARK_HOSTS"
      for host in "${explicit_hosts[@]}"; do
        [[ -n "$host" ]] || continue
        _release_append_unique RELEASE_STOP_HOSTS "$host"
      done
    elif ((${#RELEASE_LEASE_SPARKS[@]} > 0)); then
      for host in "${RELEASE_LEASE_SPARKS[@]}"; do
        [[ -n "$host" ]] || continue
        _release_append_unique RELEASE_STOP_HOSTS "$host"
      done
    fi
    return 0
  fi

  if [[ -n "${SPARK_HOSTS:-}" ]]; then
    local -a explicit_hosts=()
    IFS=, read -r -a explicit_hosts <<<"$SPARK_HOSTS"
    RELEASE_STOP_HOSTS+=("${explicit_hosts[@]}")
    seen+=("${explicit_hosts[@]}")
  fi

  # Enumerate every configured SPARK_<rank>_HOST variable, whatever its index.
  # The configuration grammar (release_known_key) is the single authority on
  # which ranks exist, so an out-of-grammar key is reported rather than
  # skipped, and a future added rank needs no second hard-coded bound here.
  for name in $(compgen -v SPARK_ 2>/dev/null || true); do
    [[ "$name" =~ ^SPARK_[0-9]+_HOST$ ]] || continue
    index="${name#SPARK_}"
    index="${index%_HOST}"
    [[ "$index" =~ ^(0|[1-9][0-9]*)$ ]] &&
      release_known_key "$name" ||
      release_die "unsupported Spark host key $name; stop cleanup follows the configured SPARK_<rank>_HOST grammar"
    [[ -n "${!name:-}" ]] || continue
    indices+=("$index")
  done
  ((${#indices[@]})) || return 0

  while IFS= read -r index; do
    name="SPARK_${index}_HOST"
    host="${!name:-}"
    for seen_host in ${seen[@]+"${seen[@]}"}; do
      [[ "$host" != "$seen_host" ]] || { host=""; break; }
    done
    [[ -n "$host" ]] || continue
    seen+=("$host")
    RELEASE_STOP_HOSTS+=("$host")
  done < <(printf '%s\n' "${indices[@]}" | sort -n)
}

# Emit the cleanup host set: every configured host once release_select_stop_hosts
# has run, otherwise the active ranks for launch/restart callers.
release_stop_hosts() {
  if ((${RELEASE_STOP_HOSTS_SELECTED:-0})); then
    ((${#RELEASE_STOP_HOSTS[@]} == 0)) || printf '%s\n' "${RELEASE_STOP_HOSTS[@]}"
  elif ((${RELEASE_MANAGED_LEASE:-0})); then
    ((${#RELEASE_LEASE_SPARKS[@]} > 0 || ${#RELEASE_LEASE_SEED_LOCKS[@]} > 0)) || return 0
    local host
    while IFS= read -r host; do
      [[ -n "$host" ]] || continue
      if release_host_allowed_by_lease "$host"; then
        printf '%s\n' "$host"
      fi
    done < <(release_spark_values HOST)
  elif [[ -n "${RELEASE_STOP_HOSTS+x}" && "${#RELEASE_STOP_HOSTS[@]}" -gt 0 ]]; then
    printf '%s\n' "${RELEASE_STOP_HOSTS[@]}"
  else
    release_spark_values HOST
  fi
}

release_sidecar_auth_dir_for_local_container() {
  local container="$1" src="" dir="" parent="" base="" allowed_root="${TMPDIR:-/tmp}"
  allowed_root="${allowed_root%/}"
  [[ -n "$allowed_root" ]] || allowed_root="/tmp"
  src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$container" 2>/dev/null || true)"
  if [[ -n "$src" && "$(basename "$src")" == auth.key ]]; then
    dir="$(dirname "$src")"
    parent="$(dirname "$dir")"
    base="$(basename "$dir")"
    if [[ ( "$parent" == "/tmp" || "$parent" == "$allowed_root" ) && "$base" =~ ^cuteafd-sidecar-auth-[0-9a-f]{32}$ ]]; then
      printf '%s\n' "$dir"
    fi
  fi
}

release_rm_remote_container_and_auth() {
  local host="$1" container="$2"
  release_ssh "$host" bash -s -- "$host" "$container" "${RELEASE_MANAGED_LEASE:-0}" <<'REMOTE'
set -euo pipefail
host="$1"
container="$2"
managed="${3:-0}"
is_confirmed_absent() {
  local err="$1"
  if [[ "$err" == *"No such object"* || "$err" == *"No such container"* ]]; then
    return 0
  fi
  local listed="" grep_rc=0
  if listed="$(docker ps -a --format '{{.Names}}' 2>/dev/null)"; then
    if grep -Fqx -- "$container" <<<"$listed"; then
      return 1
    else
      grep_rc=$?
      if ((grep_rc == 1)); then
        return 0
      fi
    fi
  fi
  return 1
}
if ! inspect_out="$(docker container inspect "$container" 2>&1)"; then
  if is_confirmed_absent "$inspect_out"; then
    exit 0
  fi
  echo "  $host: refusing to remove $container: failed to inspect container${inspect_out:+ ($inspect_out)}" >&2
  exit 1
fi
if ((!managed)); then
  if ! meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}|{{index .Config.Labels "io.peerswarm.spark_host"}}' "$container" 2>&1)"; then
    if is_confirmed_absent "$meta"; then
      exit 0
    fi
    echo "  $host: refusing to remove $container: failed to inspect PeerSwarm lease labels${meta:+ ($meta)}" >&2
    exit 1
  fi
  if [[ "$meta" != *'|'*'|'* ]]; then
    echo "  $host: refusing to remove $container: unexpected PeerSwarm lease label format: $meta" >&2
    exit 1
  fi
  tseq="" cgpus="" cspark=""
  IFS='|' read -r tseq cgpus cspark <<<"$meta"
  [[ "$tseq" != "<no value>" ]] || tseq=""
  [[ "$cgpus" != "<no value>" ]] || cgpus=""
  [[ "$cspark" != "<no value>" ]] || cspark=""
  if [[ -n "$tseq$cgpus$cspark" ]]; then
    desc="$(printf '%s' "${tseq:+ticket=$tseq}" "${cgpus:+ gpus=$cgpus}" "${cspark:+ spark=$cspark}" | sed 's/^ //; s/ /,/g')"
    echo "  $host: refusing to stop PeerSwarm-leased container $container ($desc) from an unmanaged shell; stop it under its lease (or if the ticket is gone, acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE)" >&2
    exit 1
  fi
fi
sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$container" 2>/dev/null || true)"
docker rm -f "$container" >/dev/null 2>&1 || exit $?
if [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
  rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
fi
REMOTE
}

release_stop_local_container() {
  local container="$1"
  if ! docker container inspect "$container" >/dev/null 2>&1; then
    return 0
  fi
  if ((!${RELEASE_MANAGED_LEASE:-0})); then
    local lease_desc=""
    lease_desc="$(release_container_peerswarm_lease_desc "$container")"
    if [[ -n "$lease_desc" ]]; then
      if ((${RELEASE_UNMANAGED_ALL:-0})); then
        echo "  coordinator: skipping PeerSwarm-leased container $container ($lease_desc)"
        _release_append_unique RELEASE_STOP_SKIPPED_FOREIGN "$container($lease_desc)"
        return 0
      fi
      echo "  coordinator: refusing to stop PeerSwarm-leased container $container ($lease_desc) from an unmanaged shell; stop it under its lease (or if the ticket is gone, acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE)" >&2
      return 1
    fi
  fi
  if ((${RELEASE_MANAGED_LEASE:-0})) && ! release_local_container_owned_by_lease "$container"; then
    local meta="" c_ticket="" c_gpus=""
    meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}' "$container" 2>/dev/null || true)"
    IFS='|' read -r c_ticket c_gpus <<<"$meta"
    echo "  coordinator: refusing to stop $container (owned by ticket=${c_ticket:-none}, gpus=${c_gpus:-unknown}, outside current managed lease)" >&2
    return 1
  fi
  local sidecar_auth_dir=""
  sidecar_auth_dir="$(release_sidecar_auth_dir_for_local_container "$container")"
  if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
    echo "  coordinator: stopping $container"
    # A profiled coordinator (release_profile_wrapper) keeps its own stop timeout.
    if [[ "$(docker inspect -f '{{index .Config.Labels "cuteafd.graceful-stop"}}' "$container")" == 1 ]]; then
      docker stop "$container" >/dev/null
    else
      docker stop -t 30 "$container" >/dev/null
    fi
  else
    echo "  coordinator: removing stopped $container"
  fi
  docker rm -f "$container" >/dev/null || return $?
  if [[ -n "$sidecar_auth_dir" ]]; then
    rm -rf -- "$sidecar_auth_dir" 2>/dev/null || true
  fi
}

# Identify the running Docker container owning host PID, if any. Prints the
# container name (without leading '/') or empty string.
release_pid_container_owner() {
  local pid="$1" cid="" cname="" cpid="" line top_pid
  if [[ -r "/proc/$pid/cgroup" ]]; then
    cid="$(sed -nE 's/.*docker-([0-9a-f]{64})\.scope.*/\1/p; s#.*/docker/([0-9a-f]{64}).*#\1#p' "/proc/$pid/cgroup" 2>/dev/null | head -n 1 || true)"
  fi
  local -a running_ids=()
  mapfile -t running_ids < <(docker ps -q 2>/dev/null || true)
  ((${#running_ids[@]})) || return 0
  local inspected
  inspected="$(docker inspect -f '{{.Name}}|{{.Id}}|{{.State.Pid}}' "${running_ids[@]}" 2>/dev/null || true)"
  while IFS='|' read -r cname cfull cpid; do
    cname="${cname#/}"
    [[ -n "$cname" ]] || continue
    if [[ -n "$cid" && "$cfull" == "$cid"* ]]; then
      printf '%s\n' "$cname"
      return 0
    fi
    if [[ "$cpid" == "$pid" ]]; then
      printf '%s\n' "$cname"
      return 0
    fi
  done <<<"$inspected"
  while IFS='|' read -r cname _ _; do
    cname="${cname#/}"
    [[ -n "$cname" ]] || continue
    while IFS= read -r top_pid; do
      top_pid="$(release_trim "$top_pid")"
      if [[ "$top_pid" == "$pid" ]]; then
        printf '%s\n' "$cname"
        return 0
      fi
    done < <(docker top "$cname" -eo pid 2>/dev/null | tail -n +2 || true)
  done <<<"$inspected"
  return 0
}

# Check whether a non-container host PID positively belongs to this instance /
# ticket (returns 0), belongs to another instance / ticket (returns 1), or is
# unverified (returns 2).
release_host_pid_ownership() {
  local pid="$1" expected_container="$2" command="$3"
  local expected_inst="${INSTANCE:-}" expected_ticket="${RELEASE_LEASE_TICKET:-}"
  local env_ticket="" env_inst=""
  if [[ -r "/proc/$pid/environ" ]]; then
    env_ticket="$(tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null | sed -n 's/^PEERSWARM_RESOURCE_TICKET=//p' | head -n 1 || true)"
    env_inst="$(tr '\0' '\n' <"/proc/$pid/environ" 2>/dev/null | sed -n 's/^INSTANCE=//p' | head -n 1 || true)"
  fi
  if [[ -n "$expected_ticket" ]]; then
    if [[ -n "$env_ticket" ]]; then
      [[ "$env_ticket" == "$expected_ticket" ]] && return 0 || return 1
    fi
  elif [[ -n "$env_ticket" ]]; then
    return 1
  fi
  if [[ -n "$expected_inst" ]]; then
    if [[ -n "$env_inst" ]]; then
      [[ "$env_inst" == "$expected_inst" ]] && return 0 || return 1
    fi
    if [[ "$command" == *"$expected_container"* || "$command" == *"--instance $expected_inst"* || "$command" == *"--instance=$expected_inst"* ]]; then
      return 0
    fi
    return 2
  fi
  if [[ -n "$env_inst" ]]; then
    return 1
  fi
  return 2
}

release_stop_host_api() {
  local addr="$1"
  local expected_container="${2:-${RELEASE_COORDINATOR_CONTAINER_NAME:-cuteafd-coordinator}}"
  local port="${addr##*:}"
  local pids
  pids="$(
    ss -ltnp "sport = :$port" 2>/dev/null |
      sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' |
      sort -u
  )"
  [[ -n "$pids" ]] || return 0
  local pid command owner_container ownership stopped_any=0 skipped_foreign=0 unverified_failed=0
  local -a stopped_pids=()
  for pid in $pids; do
    owner_container="$(release_pid_container_owner "$pid")"
    if [[ -n "$owner_container" && "$owner_container" != "$expected_container" ]]; then
      echo "  coordinator: leaving port $port untouched (owned by container $owner_container, not $expected_container)"
      _release_append_unique RELEASE_STOP_SKIPPED_FOREIGN "$owner_container(port=$port)"
      skipped_foreign=1
      continue
    fi
    command="$(ps -p "$pid" -o args= 2>/dev/null || true)"
    if [[ -z "$command" ]] && ! kill -0 "$pid" 2>/dev/null; then
      continue
    fi
    if [[ "$command" != *cuteafd* ]]; then
      release_die "port $port is owned by a non-CUTEAFD process: pid=$pid $command"
    fi
    if [[ -z "$owner_container" ]]; then
      ownership=0
      release_host_pid_ownership "$pid" "$expected_container" "$command" || ownership=$?
      if ((ownership == 1)); then
        echo "  coordinator: leaving port $port untouched (pid=$pid belongs to another instance or ticket)"
        _release_append_unique RELEASE_STOP_SKIPPED_FOREIGN "host-pid=$pid(port=$port)"
        skipped_foreign=1
        continue
      fi
      if ((${RELEASE_MANAGED_LEASE:-0})) && ((ownership != 0)); then
        echo "  coordinator: refusing to stop unverified host process pid=$pid on port $port (cannot verify ownership by $expected_container)" >&2
        unverified_failed=1
        continue
      fi
      if [[ "$command" != *cuteafd*coordinator* ]] && ((ownership != 0)); then
        echo "  coordinator: refusing to stop unverified CUTEAFD process pid=$pid on port $port ($command)" >&2
        unverified_failed=1
        continue
      fi
    fi
    echo "  coordinator: stopping host API pid=$pid"
    kill -TERM "$pid"
    stopped_any=1
    stopped_pids+=("$pid")
  done
  if ((stopped_any)); then
    local waited=0 sp still_alive
    for _ in $(seq 1 300); do
      if ((!skipped_foreign && !unverified_failed)); then
        ss -ltn "sport = :$port" 2>/dev/null | tail -n +2 | grep -q . || { waited=1; break; }
      else
        still_alive=0
        for sp in "${stopped_pids[@]}"; do
          kill -0 "$sp" 2>/dev/null && { still_alive=1; break; }
        done
        ((still_alive)) || { waited=1; break; }
      fi
      sleep 0.1
    done
    ((waited)) || release_die "host API did not exit within 30 seconds"
  fi
  ((unverified_failed == 0)) || return 1
}

release_stop_remote_containers() {
  local host="$1"
  local release_container="$2"
  local legacy_container="$3"
  release_ssh "$host" bash -s -- \
    "$host" "$release_container" "$legacy_container" "${RELEASE_MANAGED_LEASE:-0}" "${RELEASE_UNMANAGED_ALL:-0}" <<'REMOTE'
set -euo pipefail
host="$1"
release_c="$2"
legacy_c="$3"
managed="${4:-0}"
unmanaged_all="${5:-0}"
refused=0
for container in "$release_c" "$legacy_c"; do
  if ! docker container inspect "$container" >/dev/null 2>&1; then
    continue
  fi
  if ((!managed)); then
    meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.peerswarm.gpu_devices"}}|{{index .Config.Labels "io.peerswarm.spark_host"}}' "$container" 2>/dev/null || true)"
    tseq="" cgpus="" cspark=""
    if [[ "$meta" == *'|'*'|'* ]]; then
      IFS='|' read -r tseq cgpus cspark <<<"$meta"
      [[ "$tseq" != "<no value>" ]] || tseq=""
      [[ "$cgpus" != "<no value>" ]] || cgpus=""
      [[ "$cspark" != "<no value>" ]] || cspark=""
    fi
    if [[ -n "$tseq$cgpus$cspark" ]]; then
      desc="$(printf '%s' "${tseq:+ticket=$tseq}" "${cgpus:+ gpus=$cgpus}" "${cspark:+ spark=$cspark}" | sed 's/^ //; s/ /,/g')"
      if ((unmanaged_all)); then
        echo "  $host: skipping PeerSwarm-leased container $container ($desc)"
        continue
      fi
      echo "  $host: refusing to stop PeerSwarm-leased container $container ($desc) from an unmanaged shell; stop it under its lease (or if the ticket is gone, acquire a new lease on the same cards/Sparks and run stop.sh without INSTANCE)" >&2
      refused=1
      continue
    fi
  fi
  sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$container" 2>/dev/null || true)"
  if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
    echo "  $host: stopping $container"
    # A profiled worker (PROFILE_SPARK) keeps its own stop signal and timeout.
    if [[ "$(docker inspect -f '{{index .Config.Labels "cuteafd.graceful-stop"}}' "$container")" == 1 ]]; then
      docker stop "$container" >/dev/null
    else
      docker stop -t 30 "$container" >/dev/null
    fi
  else
    echo "  $host: removing stopped $container"
  fi
  docker rm -f "$container" >/dev/null || exit $?
  if [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
    rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
  fi
done
((refused == 0))
REMOTE
}

release_stop_remote_leased_workers() {
  local host="$1" own_instance="${2:-}"
  release_ssh "$host" bash -s -- "$host" "${RELEASE_LEASE_TICKET:-}" "$own_instance" <<'REMOTE'
set -euo pipefail
host="$1"
my_ticket="${2:-}"
own_instance="${3:-}"
ids="$(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-(spark-expert|phase0-tcp-expertd)-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true)"
[[ -n "$ids" ]] || exit 0
for container in $ids; do
  if [[ -n "$my_ticket" && -n "$own_instance" ]]; then
    meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.cuteafd.serving.instance"}}' "$container" 2>/dev/null || true)"
    c_ticket="" c_inst=""
    if [[ "$meta" == *'|'* ]]; then
      IFS='|' read -r c_ticket c_inst <<<"$meta"
      [[ "$c_ticket" != "<no value>" ]] || c_ticket=""
      [[ "$c_inst" != "<no value>" ]] || c_inst=""
    fi
    if [[ "$c_ticket" == "$my_ticket" && -n "$c_inst" && "$c_inst" != "$own_instance" ]]; then
      echo "  $host: sparing same-lease sibling worker $container (ticket=$my_ticket, instance=$c_inst)"
      continue
    fi
  fi
  sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$container" 2>/dev/null || true)"
  if [[ "$(docker inspect -f '{{.State.Running}}' "$container" 2>/dev/null || true)" == true ]]; then
    echo "  $host: stopping $container"
    if [[ "$(docker inspect -f '{{index .Config.Labels "cuteafd.graceful-stop"}}' "$container" 2>/dev/null || true)" == 1 ]]; then
      docker stop "$container" >/dev/null
    else
      docker stop -t 30 "$container" >/dev/null
    fi
  else
    echo "  $host: removing stopped $container"
  fi
  docker rm -f "$container" >/dev/null || exit $?
  if [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
    rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
  fi
done
REMOTE
}

# List serving worker containers on `host` that would conflict with a managed
# non-`--restart` launch: any serving worker from a DIFFERENT ticket (or
# unlabeled), matching our own instance, or colliding with our target port
# container name. Sibling servers carrying our own `io.peerswarm.ticket_seq`
# with a distinct `io.cuteafd.serving.instance` are spared and reported on
# stderr.
release_remote_foreign_serving_workers() {
  local host="$1" own_instance="${2:-}" own_port="${3:-}"
  release_ssh "$host" bash -s -- "$host" "${RELEASE_LEASE_TICKET:-}" "$own_instance" "$own_port" <<'REMOTE'
set -euo pipefail
host="$1"
my_ticket="${2:-}"
own_instance="${3:-}"
own_port="${4:-}"
ids="$(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-(spark-expert|phase0-tcp-expertd)-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true)"
[[ -n "$ids" ]] || exit 0
for container in $ids; do
  if [[ -n "$my_ticket" && -n "$own_instance" ]]; then
    if [[ -z "$own_port" || ( "$container" != "cuteafd-spark-expert-$host-$own_port" && "$container" != "cuteafd-phase0-tcp-expertd-$host-$own_port" ) ]]; then
      meta="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}|{{index .Config.Labels "io.cuteafd.serving.instance"}}' "$container" 2>/dev/null || true)"
      c_ticket="" c_inst=""
      if [[ "$meta" == *'|'* ]]; then
        IFS='|' read -r c_ticket c_inst <<<"$meta"
        [[ "$c_ticket" != "<no value>" ]] || c_ticket=""
        [[ "$c_inst" != "<no value>" ]] || c_inst=""
      fi
      if [[ "$c_ticket" == "$my_ticket" && -n "$c_inst" && "$c_inst" != "$own_instance" ]]; then
        echo "  $host: sparing same-lease sibling worker $container (ticket=$my_ticket, instance=$c_inst)" >&2
        continue
      fi
    fi
  fi
  printf '%s\n' "$container"
done
REMOTE
}

# Explicit --all cleanup only: never sweep worker ports during normal restart.
# Under unmanaged execution (no PeerSwarm lease), skip and list containers
# carrying `io.peerswarm.ticket_seq` so manual `--all` never kills active jobs.
release_stop_all_worker_containers() {
  local host failed=0 managed="${RELEASE_MANAGED_LEASE:-0}"
  local -a pids=()
  while IFS= read -r host; do
    [[ -n "$host" ]] || continue
    if ((managed)); then
      if release_host_shared_seed_lease "$host"; then
        # Background the group so declare -f emits valid Bash for WIP distribution.
        {
          release_ssh "$host" bash -s -- "$host" "${RELEASE_LEASE_TICKET:-}" <<'REMOTE'
set -euo pipefail
host="$1"; my_ticket="$2"
ids="$(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-spark-expert-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true)"
for c in $ids; do
  tseq="$(docker inspect -f '{{index .Config.Labels "io.peerswarm.ticket_seq"}}' "$c" 2>/dev/null || true)"
  [[ "$tseq" != "<no value>" ]] || tseq=""
  if [[ -n "$my_ticket" && "$tseq" == "$my_ticket" ]]; then
    sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$c" 2>/dev/null || true)"
    docker rm -f "$c" >/dev/null || exit $?
    if [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
      rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
    fi
  else
    echo "  $host: skipping shared-seed container $c (ticket=${tseq:-none})"
  fi
done
REMOTE
        } &
      else
        {
          release_ssh "$host" bash -s <<'REMOTE'
set -euo pipefail
ids="$(docker ps -a --format '{{.Names}}' --filter 'name=^cuteafd-spark-expert-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true)"
for c in $ids; do
  sidecar_auth_src="$(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/run/cuteafd/sidecar/auth.key"}}{{.Source}}{{end}}{{end}}' "$c" 2>/dev/null || true)"
  docker rm -f "$c" >/dev/null || exit $?
  if [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
    rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
  fi
done
REMOTE
        } &
      fi
    else
      {
        release_ssh "$host" bash -s -- "$host" <<'REMOTE'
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
    docker rm -f "$c" >/dev/null || exit $?
    if [[ "$sidecar_auth_src" =~ ^(/tmp/cuteafd-sidecar-auth-[0-9a-f]{32})/auth\.key$ ]]; then
      rm -rf -- "${BASH_REMATCH[1]}" 2>/dev/null || true
    fi
  fi
done
REMOTE
      } &
    fi
    pids+=("$!")
  done < <(release_stop_hosts)
  local pid
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  ((failed == 0))
}

release_stop_services() {
  local coordinator_container="$1"
  local spark_container_prefix="$2"
  local target_gpu_csv="${3:-}"
  local own_instance="${4:-}"
  local failed=0
  local sweep_leased_leftovers=0
  if ((${RELEASE_MANAGED_LEASE:-0})) && { [[ -n "$target_gpu_csv" ]] || ((!${RELEASE_INSTANCE_EXPLICIT:-0})); }; then
    sweep_leased_leftovers=1
  fi
  release_stop_local_container "$coordinator_container" || failed=1
  if ((sweep_leased_leftovers)); then
    release_stop_leased_coordinator_leftovers "$coordinator_container" "$target_gpu_csv" "$own_instance" || failed=1
  fi
  release_stop_host_api "$ADDR" "$coordinator_container" || failed=1

  local host release_container legacy_container
  local -a stop_hosts=()
  local -a stop_pids=()
  local -a active_hosts=()
  mapfile -t active_hosts < <(release_stop_hosts)
  for host in "${active_hosts[@]}"; do
    [[ -n "$host" ]] || continue
    if ((sweep_leased_leftovers)) && ! release_host_shared_seed_lease "$host"; then
      # Exclusively leased fabric Spark (capacity=1, or dual-use seed with
      # exclusive all-slot + companion GPU lease): remove serving worker
      # containers on this host when sweeping the whole lease (no explicit
      # INSTANCE) or restarting THIS launch's Sparks (sparing same-ticket
      # sibling servers on a distinct INSTANCE).
      release_stop_remote_leased_workers "$host" "$own_instance" &
    else
      release_container="${spark_container_prefix}-${host}-${EXPERT_PORT}"
      legacy_container="cuteafd-phase0-tcp-expertd-${host}-${EXPERT_PORT}"
      release_stop_remote_containers \
        "$host" "$release_container" "$legacy_container" &
    fi
    stop_hosts+=("$host")
    stop_pids+=("$!")
  done
  local index
  for index in "${!stop_pids[@]}"; do
    if ! wait "${stop_pids[$index]}"; then
      echo "  ${stop_hosts[$index]}: failed to stop one or more CUTEAFD containers" >&2
      failed=1
    fi
  done
  ((failed == 0))
}

release_stop_persistent_local_container() {
  local container="$1"
  if ! docker container inspect "$container" >/dev/null 2>&1; then
    return
  fi
  if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
    echo "  coordinator: stopping persistent $container"
    docker stop -t 30 "$container" >/dev/null
  else
    echo "  coordinator: persistent $container is already stopped"
  fi
}

release_stop_persistent_remote_container() {
  local host="$1"
  local container="$2"
  release_ssh "$host" bash -s -- "$host" "$container" <<'REMOTE'
set -euo pipefail
host="$1"
container="$2"
if ! docker container inspect "$container" >/dev/null 2>&1; then
  exit 0
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
  echo "  $host: stopping persistent $container"
  docker stop -t 30 "$container" >/dev/null
else
  echo "  $host: persistent $container is already stopped"
fi
REMOTE
}

release_stop_wip_containers() {
  local coordinator_container="${1:-$(release_wip_container coordinator)}"
  local spark_container="${2:-$(release_wip_container spark-expert)}"
  local failed=0

  # Under a partial managed GPU lease with no explicit WIP_INSTANCE, leave the
  # shared unnamed coordinator WIP container running so sibling leases survive;
  # our own port-scoped WIP process was already stopped by release_stop_wip_services.
  if ((${RELEASE_MANAGED_LEASE:-0})) && [[ -z "${WIP_INSTANCE:-}" ]] && ((${#RELEASE_LEASE_GPUS[@]} < 2)); then
    echo "  coordinator: leaving shared persistent $coordinator_container untouched under partial managed GPU lease"
  elif ((!${RELEASE_MANAGED_LEASE:-0})); then
    local -a active_leased=()
    local c_name c_desc
    while IFS= read -r c_name; do
      [[ -n "$c_name" && "$c_name" != cuteafd-coordinator-wip && "$c_name" != cuteafd-coordinator-wip-* ]] || continue
      c_desc="$(release_container_peerswarm_lease_desc "$c_name")"
      [[ -z "$c_desc" ]] || active_leased+=("$c_name($c_desc)")
    done < <(docker ps --format '{{.Names}}' --filter 'name=^cuteafd-coordinator' 2>/dev/null || true)
    if ((${#active_leased[@]})); then
      echo "  coordinator: skipping shared persistent $coordinator_container while PeerSwarm-leased coordinator(s) run: ${active_leased[*]}"
      local _al
      for _al in "${active_leased[@]}"; do
        _release_append_unique RELEASE_STOP_SKIPPED_FOREIGN "$_al"
      done
    else
      release_stop_persistent_local_container "$coordinator_container" || failed=1
    fi
  else
    release_stop_persistent_local_container "$coordinator_container" || failed=1
  fi

  local host
  local -a hosts=() pids=()
  local -a active_hosts=()
  mapfile -t active_hosts < <(release_stop_hosts)
  for host in "${active_hosts[@]}"; do
    [[ -n "$host" ]] || continue
    if ((${RELEASE_MANAGED_LEASE:-0})) && release_host_shared_seed_lease "$host"; then
      echo "  $host: leaving shared build-seed WIP container $spark_container untouched"
      continue
    fi
    if ((!${RELEASE_MANAGED_LEASE:-0})); then
      {
        release_ssh "$host" bash -s -- "$host" "$spark_container" <<'REMOTE'
set -euo pipefail
host="$1"
container="$2"
active=""
for c in $(docker ps --format '{{.Names}}' --filter 'name=^cuteafd-spark-expert-.+-[0-9]+$' 2>/dev/null | grep -vE '^cuteafd-spark-expert-wip($|-)' || true); do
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
    active+="${active:+ }$c($desc)"
  fi
done
if [[ -n "$active" ]]; then
  echo "  $host: skipping shared persistent $container while PeerSwarm-leased worker(s) run: $active"
  exit 0
fi
if ! docker container inspect "$container" >/dev/null 2>&1; then
  exit 0
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == true ]]; then
  echo "  $host: stopping persistent $container"
  docker stop -t 30 "$container" >/dev/null
else
  echo "  $host: persistent $container is already stopped"
fi
REMOTE
      } &
    else
      release_stop_persistent_remote_container "$host" "$spark_container" &
    fi
    hosts+=("$host")
    pids+=("$!")
  done
  local index
  for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then
      echo "  ${hosts[$index]}: failed to stop persistent $spark_container" >&2
      failed=1
    fi
  done
  ((failed == 0))
}

release_stop_wip_process_in_container() {
  local container="$1"
  local process_name="$2"
  docker exec -i "$container" bash -s -- "$process_name" <<'CONTAINER'
set -euo pipefail
name="$1"
pid_file="/wip/run/$name.pid"
identity_file="/wip/run/$name.identity"
[ -f "$pid_file" ] || exit 0
pid="$(<"$pid_file")"
if ! [[ "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
  rm -f "$pid_file" "$identity_file"
  exit 0
fi
command_line="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
case "$command_line" in
  *wip-process.sh*run*"$name"*) ;;
  *) echo "refusing to stop stale WIP pid $pid for $name: $command_line" >&2; exit 2 ;;
esac
kill -TERM "$pid"
for _ in $(seq 1 300); do
  kill -0 "$pid" 2>/dev/null || { rm -f "$pid_file" "$identity_file"; exit 0; }
  sleep 0.1
done
echo "WIP process did not stop within 30 seconds: $name pid=$pid" >&2
exit 2
CONTAINER
}

release_stop_wip_coordinator() {
  local coordinator_process="${1:-coordinator-${ADDR##*:}}"
  local coordinator_container="$(release_wip_container coordinator)"

  if docker container inspect "$coordinator_container" >/dev/null 2>&1 &&
    [[ "$(docker inspect -f '{{.State.Running}}' "$coordinator_container")" == true ]]; then
    echo "  coordinator: stopping WIP process $coordinator_process"
    release_stop_wip_process_in_container \
      "$coordinator_container" "$coordinator_process"
  fi
}

release_stop_wip_services() {
  local coordinator_process="${1:-coordinator-${ADDR##*:}}"
  local expert_process="${2:-expert-$EXPERT_PORT}"
  local coordinator_container="$(release_wip_container coordinator)"
  local spark_container="$(release_wip_container spark-expert)"
  local failed=0

  release_stop_wip_coordinator "$coordinator_process" || failed=1

  local host
  local -a hosts=() pids=()
  local -a active_hosts=()
  mapfile -t active_hosts < <(release_stop_hosts)
  for host in "${active_hosts[@]}"; do
    [[ -n "$host" ]] || continue
    (
      # Distinguish an unreachable host from one that simply has no running
      # WIP container. The remote command always exits 0 because of `|| true`,
      # so a nonzero ssh status is a transport/remote-shell failure that must
      # be reported instead of being swallowed as "nothing to stop".
      state="$(release_ssh "$host" \
        "docker inspect -f '{{.State.Running}}' '$spark_container' 2>/dev/null || true")" ||
        exit 1
      [[ "$state" == true ]] || exit 0
      release_ssh "$host" docker exec -i "$spark_container" \
        bash -s -- "$expert_process" <<'CONTAINER'
set -euo pipefail
name="$1"
pid_file="/wip/run/$name.pid"
identity_file="/wip/run/$name.identity"
[ -f "$pid_file" ] || exit 0
pid="$(<"$pid_file")"
if ! [[ "$pid" =~ ^[0-9]+$ ]] || ! kill -0 "$pid" 2>/dev/null; then
  rm -f "$pid_file" "$identity_file"
  exit 0
fi
command_line="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
case "$command_line" in
  *wip-process.sh*run*"$name"*) ;;
  *) echo "refusing to stop stale WIP pid $pid for $name: $command_line" >&2; exit 2 ;;
esac
kill -TERM "$pid"
for _ in $(seq 1 300); do
  kill -0 "$pid" 2>/dev/null || { rm -f "$pid_file" "$identity_file"; exit 0; }
  sleep 0.1
done
echo "WIP process did not stop within 30 seconds: $name pid=$pid" >&2
exit 2
CONTAINER
    ) &
    hosts+=("$host")
    pids+=("$!")
  done
  local index
  for index in "${!pids[@]}"; do
    if ! wait "${pids[$index]}"; then
      echo "  ${hosts[$index]}: failed to stop WIP process $expert_process" >&2
      failed=1
    fi
  done
  ((failed == 0))
}

# Build availability is independent of the four-rank runtime topology.
release_select_build_hosts() {
  local requested="${1:-}" host configured found prior name rank
  local -a configured_hosts=()
  if [[ -n "${SPARK_COUNT:-}" ]]; then
    mapfile -t configured_hosts < <(release_spark_values HOST)
  else
    # Callers that have not loaded a configuration may still set the host keys
    # directly; fall back to the bounded rank keys and keep only filled ones.
    for ((rank = 0; rank < 8; rank++)); do
      name="SPARK_${rank}_HOST"
      [[ -n "${!name:-}" ]] && configured_hosts+=("${!name}")
    done
  fi
  RELEASE_BUILD_HOSTS=()
  if [[ -z "$requested" ]]; then
    RELEASE_BUILD_HOSTS=("${configured_hosts[@]}")
    return 0
  fi
  [[ "$requested" != ,* && "$requested" != *, && "$requested" != *,,* ]] ||
    release_die "--spark-hosts contains an empty host"
  local -a requested_hosts
  IFS=, read -r -a requested_hosts <<< "$requested"
  for host in "${requested_hosts[@]}"; do
    found=0
    for configured in "${configured_hosts[@]}"; do
      [[ "$host" != "$configured" ]] || found=1
    done
    ((found)) || release_die "build host is not configured: $host"
    for prior in "${RELEASE_BUILD_HOSTS[@]}"; do
      [[ "$host" != "$prior" ]] || release_die "duplicate build host: $host"
    done
    RELEASE_BUILD_HOSTS+=("$host")
  done
}

# V4.1 routed weight per layer and rank, excluding runtime headroom.
# Native payload and coded scales use the actual artifact resident extents.
# Unequal worlds return the largest per-layer rank allocation for this bound.
release_spark_layer_bytes() {
  local tp="$1" format="${2:-native}"
  if [[ "$format" == nvfp4 ]]; then
    local intermediate stored fc1_rows down_scale_cols
    case "$tp" in 3|4|6) ;; *) release_die "NVFP4 Spark weights require TP3, TP4 or TP6" ;; esac
    intermediate=$((2304 / tp))
    stored=$(((intermediate + 127) / 128 * 128))
    fc1_rows=$(((2 * stored + 127) / 128 * 128))
    down_scale_cols=$(((stored / 16 + 3) / 4 * 4))
    # Mirror Nvfp4Side::plane_sizes plus its four per-expert FP32 vectors.
    printf '%s\n' "$((384 * (3 * 5120 * stored / 2 + fc1_rows * 320 + 5120 * down_scale_cols + 16)))"
    return
  fi
  [[ "$format" == native ]] || release_die "unsupported Spark weight format: $format"
  local packages="$(dirname "${BASH_SOURCE[0]}")/../../python/tools/lib/spark_packages.py"
  python3 -I - "$packages" "$tp" <<'PYWEIGHTS' || release_die "unsupported native Spark TP degree: $tp"
import importlib.util, sys
spec = importlib.util.spec_from_file_location('spark_packages', sys.argv[1])
packages = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packages)
def layer_bytes(artifact):
    hidden, experts = 5120, 384
    logical, stored = artifact.logical, artifact.stored
    planes = (hidden * stored, 2 * stored * (2 * ((hidden // 32 + 3) // 4) + 1),
              hidden * stored // 2, hidden * (2 * ((logical // 32 + 3) // 4) + 1))
    return experts * sum(planes)
print(max(map(layer_bytes, packages.native_spark_artifacts()[int(sys.argv[2])])))
PYWEIGHTS
}

# Validate booleans independently of resolved GPU selection. Called again after
# command-line overrides, before launcher operations that change services.
release_validate_tp2_options() {
  local name
  for name in TP2_ATTENTION TP2_QUERY_PROJECTION TP2_OUTPUT_PROJECTION; do
    case "${!name}" in on|off) ;; *) release_die "$name must be on or off" ;; esac
  done
  case "$TP2_DSPARK_EXPERTS" in ''|on|off) ;; *) release_die "TP2_DSPARK_EXPERTS must be on or off" ;; esac
}

release_resolve_tp2_dspark_experts() {
  local family="$1" rtx_gpus="$2"
  if [[ -z "$TP2_DSPARK_EXPERTS" ]]; then
    TP2_DSPARK_EXPERTS=off
    if [[ ( "$family" == deepseek_v41 || "$family" == deepseek_v4 ) && "$rtx_gpus" == 2 && "$SPECULATOR" == dspark ]]; then
      TP2_DSPARK_EXPERTS=on
    fi
  fi
  [[ "$TP2_DSPARK_EXPERTS" != on || ( ( "$family" == deepseek_v41 || "$family" == deepseek_v4 ) && "$rtx_gpus" == 2 && "$SPECULATOR" == dspark ) ]] ||
    release_die "TP2_DSPARK_EXPERTS requires V4/V4.1, two selected RTX GPUs and dSpark"
}

release_tp2_enabled() {
  [[ "$TP2_ATTENTION" == on || "$TP2_QUERY_PROJECTION" == on ||
     "$TP2_OUTPUT_PROJECTION" == on || "$TP2_DSPARK_EXPERTS" == on ]]
}

# Registry dev references are pulled only when absent; local campaign tags remain valid.
release_ensure_dev_image() {
  local image="$1" host="${2:-}"
  if [[ -n "$host" ]]; then
    release_ssh "$host" bash -s -- "$image" <<'REMOTE'
set -euo pipefail
image="$1"
docker image inspect "$image" >/dev/null 2>&1 && exit 0
registry="${image%%/*}"
[[ "$image" == */* && ( "$registry" == *.* || "$registry" == *:* || "$registry" == localhost ) ]] || {
  printf 'missing local development image %s; rebuild with scripts/build/build-dev-images.sh\n' "$image" >&2; exit 1;
}
docker pull "$image"
REMOTE
  else
    docker image inspect "$image" >/dev/null 2>&1 && return 0
    local registry="${image%%/*}"
    [[ "$image" == */* && ( "$registry" == *.* || "$registry" == *:* || "$registry" == localhost ) ]] ||
      release_die "missing local development image $image; rebuild with scripts/build/build-dev-images.sh"
    docker pull "$image"
  fi
}

# A sealed slot is files under the WIP root (the persistent container only bind-mounts
# it at /wip), so staging reads the root directly when the builder container is gone.
release_wip_host_root() {
  printf '%s' "${WIP_ROOT:-$(cuteafd_cache_root)/builds/wip${WIP_INSTANCE:+-$WIP_INSTANCE}}"
}

# release_wip_cp CONTAINER HOST_ROOT PATH_UNDER_/wip DEST: docker cp while the builder
# container exists, else a plain copy from the same path under HOST_ROOT.
release_wip_cp() {
  local container="$1" root="$2" rel="$3" dest="$4"
  if docker container inspect "$container" >/dev/null 2>&1; then
    docker cp "$container:/wip/$rel" "$dest"
  else
    [[ -e "$root/${rel%/.}" ]] || return 1
    cp -a "$root/$rel" "$dest"
  fi
}

# Deterministic 16-hex SHA-256 digest of a staged WIP layout tree (directory and
# file modes, paths, symlink targets and file bytes; independent of mtimes and
# directory entry order).
release_wip_tree_digest() {
  local root="$1"
  python3 - "$root" <<'PYDIGEST'
import hashlib, os, stat, sys

root = sys.argv[1]
try:
    st_root = os.lstat(root)
except OSError as exc:
    sys.stderr.write(f"cannot stat WIP layout root {root}: {exc}\n")
    sys.exit(1)
if not stat.S_ISDIR(st_root.st_mode):
    sys.stderr.write(f"WIP layout root is not a directory: {root}\n")
    sys.exit(1)

def on_walk_error(exc: OSError) -> None:
    raise exc

outer = hashlib.sha256()
for dirpath, dirnames, filenames in os.walk(root, onerror=on_walk_error):
    dirnames.sort()
    filenames.sort()
    rel_dir = os.path.relpath(dirpath, root)
    st_dir = os.lstat(dirpath)
    dir_mode = f"{stat.S_IMODE(st_dir.st_mode):o}".encode("ascii")
    if rel_dir == ".":
        outer.update(b"R\0" + dir_mode + b"\0")
    else:
        outer.update(
            b"D\0"
            + rel_dir.encode("utf-8", "surrogateescape")
            + b"\0"
            + dir_mode
            + b"\0"
        )
    kept_dirs = []
    for name in dirnames:
        full = os.path.join(dirpath, name)
        rel = os.path.relpath(full, root)
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(full)
            outer.update(
                b"L\0"
                + rel.encode("utf-8", "surrogateescape")
                + b"\0"
                + target.encode("utf-8", "surrogateescape")
                + b"\0"
            )
        else:
            kept_dirs.append(name)
    dirnames[:] = kept_dirs
    for name in filenames:
        full = os.path.join(dirpath, name)
        rel = os.path.relpath(full, root)
        st = os.lstat(full)
        if stat.S_ISLNK(st.st_mode):
            target = os.readlink(full)
            outer.update(
                b"L\0"
                + rel.encode("utf-8", "surrogateescape")
                + b"\0"
                + target.encode("utf-8", "surrogateescape")
                + b"\0"
            )
        elif stat.S_ISREG(st.st_mode):
            h = hashlib.sha256()
            with open(full, "rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    h.update(chunk)
            outer.update(
                b"F\0"
                + rel.encode("utf-8", "surrogateescape")
                + b"\0"
                + f"{stat.S_IMODE(st.st_mode):o}:{st.st_size}:".encode("ascii")
                + h.digest()
                + b"\0"
            )
        else:
            sys.stderr.write(f"unsupported file type in WIP layout: {rel}\n")
            sys.exit(1)
print(outer.hexdigest()[:16])
PYDIGEST
}

# Atomically publish a staged tree TMP_DIR to immutable content-addressed TARGET
# with expected 16-hex tree digest EXPECTED_DIGEST. Never deletes or replaces an
# existing TARGET directory in place: if TARGET already exists (initially or via
# concurrent-publish EEXIST/ENOTEMPTY), verifies sentinel paths AND recomputes
# the full tree digest of TARGET against EXPECTED_DIGEST before refreshing its
# mtime for cache-gc and reusing it with every existing inode untouched. Fails
# closed without modifying or deleting TARGET on any sentinel or digest mismatch.
release_publish_wip_layout() {
  local tmp_dir="$1" target="$2" expected_digest="$3"
  [[ "$expected_digest" =~ ^[0-9a-f]{16}$ ]] || {
    echo "invalid expected WIP layout digest for $target: $expected_digest" >&2
    return 1
  }
  local rc=0 need_verify=0
  python3 - "$tmp_dir" "$target" <<'PYREN' || rc=$?
import ctypes, errno, os, sys

tmp_dir, target = sys.argv[1], sys.argv[2]
# Require Linux renameat2(RENAME_NOREPLACE) so even a racing empty directory at
# target returns EEXIST rather than being silently overwritten by POSIX rename.
AT_FDCWD = -100
RENAME_NOREPLACE = 1
try:
    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = libc.renameat2
except (AttributeError, OSError) as exc:
    sys.stderr.write(
        f"failed to publish WIP layout {target}: renameat2(RENAME_NOREPLACE) unavailable ({exc}); refusing unsafe rename\n"
    )
    sys.exit(1)
renameat2.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
renameat2.restype = ctypes.c_int
ctypes.set_errno(0)
res = renameat2(AT_FDCWD, os.fsencode(tmp_dir), AT_FDCWD, os.fsencode(target), RENAME_NOREPLACE)
if res == 0:
    sys.exit(0)
err = ctypes.get_errno()
if err in (errno.EEXIST, errno.ENOTEMPTY):
    sys.exit(17)
if err in (errno.ENOSYS, errno.EINVAL, errno.EOPNOTSUPP):
    sys.stderr.write(
        f"failed to publish WIP layout {target}: renameat2(RENAME_NOREPLACE) unsupported ({os.strerror(err)}); refusing unsafe rename\n"
    )
    sys.exit(1)
sys.stderr.write(f"failed to publish WIP layout {target}: {os.strerror(err)}\n")
sys.exit(1)
PYREN
  if ((rc == 0)); then
    return 0
  elif ((rc == 17)); then
    need_verify=1
  else
    return 1
  fi
  if ((need_verify)); then
    python3 - "$target" <<'PYCHK' || return 1
import os, stat, sys

path = sys.argv[1]
try:
    st = os.lstat(path)
except OSError as exc:
    sys.stderr.write(f"existing WIP layout {path} is not accessible: {exc}\n")
    sys.exit(1)
if not stat.S_ISDIR(st.st_mode):
    sys.stderr.write(f"existing WIP layout {path} is not a directory\n")
    sys.exit(1)
for rel in ("bin", "lib", "share", "source"):
    try:
        if not stat.S_ISDIR(os.lstat(os.path.join(path, rel)).st_mode):
            sys.stderr.write(f"existing WIP layout {path} is missing directory {rel}\n")
            sys.exit(1)
    except OSError:
        sys.stderr.write(f"existing WIP layout {path} is missing directory {rel}\n")
        sys.exit(1)
for rel in ("bin/cuteafd", "lib/libcuteafd_native.so", "share/release-entrypoint.sh"):
    try:
        if not stat.S_ISREG(os.lstat(os.path.join(path, rel)).st_mode):
            sys.stderr.write(f"existing WIP layout {path} is missing file {rel}\n")
            sys.exit(1)
    except OSError:
        sys.stderr.write(f"existing WIP layout {path} is missing file {rel}\n")
        sys.exit(1)
PYCHK
    local actual_digest
    actual_digest="$(release_wip_tree_digest "$target")" || {
      echo "failed to hash existing WIP layout $target" >&2
      return 1
    }
    if [[ "$actual_digest" != "$expected_digest" ]]; then
      echo "existing WIP layout $target digest mismatch: expected $expected_digest, got $actual_digest" >&2
      return 1
    fi
    # Refresh mtime for cache-gc only after full verification succeeds, without following symlinks.
    python3 - "$target" <<'PYTOUCH'
import os, sys

path = sys.argv[1]
try:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.utime(fd, None)
    finally:
        os.close(fd)
except OSError:
    pass
PYTOUCH
    rm -rf "$tmp_dir"
  fi
}

# Populate an already-created empty staging directory DEST with bin/, lib/,
# share/ and verified source/ from CONTAINER or the WIP host root.
release_stage_wip_tree() {
  local container="$1" slot="$2" role="$3" dest="$4"
  local raw="$dest/.raw" root slot_source
  RELEASE_WIP_STAGE_ERROR=""
  root="$(release_wip_host_root)"
  if [[ ! -d "$root/slots/$slot/$role" ]] && ! docker container inspect "$container" >/dev/null 2>&1; then
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot is not under $root and $container is missing; build the slot with ./wip.sh first"
    return 1
  fi
  mkdir -p "$raw" "$dest/bin" "$dest/lib" "$dest/share" || {
    RELEASE_WIP_STAGE_ERROR="failed to create staging directories under $dest"
    return 1
  }
  release_wip_cp "$container" "$root" "slots/$slot/$role/workspace/.cuteafd-wip/." "$raw/" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot has no $role artifacts in $container or $root"
    return 1
  }
  release_wip_cp "$container" "$root" "slots/$slot/$role/workspace/docker/release-entrypoint.sh" "$raw/" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot lacks docker/release-entrypoint.sh"
    return 1
  }
  mv "$raw/cuteafd" "$dest/bin/cuteafd" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot lacks $role binary cuteafd"
    return 1
  }
  mv "$raw/libcuteafd_native.so" "$dest/lib/" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot lacks $role library libcuteafd_native.so"
    return 1
  }
  if [[ -f "$raw/libcuteafd_kernels.so" ]]; then
    mv "$raw/libcuteafd_kernels.so" "$dest/lib/" || {
      RELEASE_WIP_STAGE_ERROR="failed to stage libcuteafd_kernels.so for WIP slot $slot ($role)"
      return 1
    }
  fi
  # Host-ISA variants (scripts/build/host-isa.sh): bin/<isa>/cuteafd, lib/<isa>/libcuteafd_native.so.
  if [[ -d "$raw/bin-variants" ]]; then
    cp -a "$raw/bin-variants/." "$dest/bin/" && rm -rf "$raw/bin-variants" || {
      RELEASE_WIP_STAGE_ERROR="failed to stage bin-variants for WIP slot $slot ($role)"
      return 1
    }
  fi
  if [[ -d "$raw/lib-variants" ]]; then
    cp -a "$raw/lib-variants/." "$dest/lib/" && rm -rf "$raw/lib-variants" || {
      RELEASE_WIP_STAGE_ERROR="failed to stage lib-variants for WIP slot $slot ($role)"
      return 1
    }
  fi
  if [[ -d "$raw/exl3" ]]; then
    mv "$raw/exl3" "$dest/lib/exl3" || {
      RELEASE_WIP_STAGE_ERROR="failed to stage exl3 libraries for WIP slot $slot ($role)"
      return 1
    }
  fi
  if [[ -d "$raw/spark-exl3" ]]; then
    mv "$raw/spark-exl3" "$dest/share/exl3" || {
      RELEASE_WIP_STAGE_ERROR="failed to stage Spark EXL3 planning metadata for WIP slot $slot"
      return 1
    }
  fi
  if [[ -d "$raw/fp8" ]]; then
    mv "$raw/fp8" "$dest/lib/fp8" || {
      RELEASE_WIP_STAGE_ERROR="failed to stage fp8 libraries for WIP slot $slot ($role)"
      return 1
    }
  fi
  mv "$raw/"* "$dest/share/" || {
    RELEASE_WIP_STAGE_ERROR="failed to stage share artifacts for WIP slot $slot ($role)"
    return 1
  }
  mkdir -p "$dest/source/third_party" "$dest/source/scripts/build" || {
    RELEASE_WIP_STAGE_ERROR="failed to create source staging directories under $dest"
    return 1
  }
  slot_source="slots/$slot/$role/workspace"
  release_wip_cp "$container" "$root" "$slot_source/third_party/sparkinfer" "$dest/source/third_party/" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot lacks $role third_party/sparkinfer"
    return 1
  }
  release_wip_cp "$container" "$root" "$slot_source/third_party/sparkinfer.lock.json" "$dest/source/third_party/" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot lacks $role third_party/sparkinfer.lock.json"
    return 1
  }
  release_wip_cp "$container" "$root" "$slot_source/scripts/build/verify-sparkinfer-source.py" "$dest/source/scripts/build/" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot lacks $role scripts/build/verify-sparkinfer-source.py"
    return 1
  }
  PYTHONDONTWRITEBYTECODE=1 python3 "$dest/source/scripts/build/verify-sparkinfer-source.py" \
    --source "$dest/source/third_party/sparkinfer" --lock "$dest/source/third_party/sparkinfer.lock.json" || {
    RELEASE_WIP_STAGE_ERROR="WIP slot $slot ($role) SparkInfer source verification failed"
    return 1
  }
  rm -rf "$raw"
}

# Stage a WIP slot into a private ephemeral directory (for --dry-run), leaving
# shared caches/wip-run/ completely untouched. Caller must remove RELEASE_WIP_LAYOUT
# on exit.
release_stage_wip_ephemeral() {
  local container="$1" slot="$2" role="$3"
  local tmp_dir
  RELEASE_WIP_LAYOUT=""
  RELEASE_WIP_LAYOUT_DIGEST=""
  tmp_dir="$(mktemp -d "${TMPDIR:-/tmp}/cuteafd-wip-dryrun-XXXXXX")"
  RELEASE_WIP_ACTIVE_TMP="$tmp_dir"
  chmod 0755 "$tmp_dir"
  if ! release_stage_wip_tree "$container" "$slot" "$role" "$tmp_dir"; then
    rm -rf "$tmp_dir"
    RELEASE_WIP_ACTIVE_TMP=""
    release_die "${RELEASE_WIP_STAGE_ERROR:-failed to stage WIP slot $slot ($role)}"
  fi
  RELEASE_WIP_LAYOUT="$tmp_dir"
  RELEASE_WIP_ACTIVE_TMP=""
}

# Stage a WIP slot into an immutable content-addressed directory
# LAYOUT_BASE@<16hex>, setting RELEASE_WIP_LAYOUT and RELEASE_WIP_LAYOUT_DIGEST.
# Never deletes or replaces existing or sibling staged directories in place;
# idle layout cleanup is owned solely by scripts/dev/cache-gc.
release_stage_wip_layout() {
  local container="$1" slot="$2" role="$3" layout_base="$4"
  local parent base tmp_dir digest target
  RELEASE_WIP_LAYOUT=""
  RELEASE_WIP_LAYOUT_DIGEST=""
  parent="$(dirname "$layout_base")"
  base="$(basename "$layout_base")"
  mkdir -p "$parent"
  tmp_dir="$(mktemp -d --suffix=.tmp "$parent/.${base}.stage-XXXXXX")"
  RELEASE_WIP_ACTIVE_TMP="$tmp_dir"
  chmod 0755 "$tmp_dir"
  if ! release_stage_wip_tree "$container" "$slot" "$role" "$tmp_dir"; then
    rm -rf "$tmp_dir"
    RELEASE_WIP_ACTIVE_TMP=""
    release_die "${RELEASE_WIP_STAGE_ERROR:-failed to stage WIP slot $slot ($role)}"
  fi
  digest="$(release_wip_tree_digest "$tmp_dir")" || {
    rm -rf "$tmp_dir"
    RELEASE_WIP_ACTIVE_TMP=""
    release_die "failed to hash staged WIP layout for slot $slot ($role)"
  }
  target="${layout_base}@${digest}"
  if ! release_publish_wip_layout "$tmp_dir" "$target" "$digest"; then
    rm -rf "$tmp_dir"
    RELEASE_WIP_ACTIVE_TMP=""
    release_die "failed to publish staged WIP layout $target"
  fi
  RELEASE_WIP_ACTIVE_TMP=""
  RELEASE_WIP_LAYOUT="$target"
  RELEASE_WIP_LAYOUT_DIGEST="$digest"
}


# The mark budget flag for a set PREFIX_CACHE_MARK_MIB, the same for the plan and the server.
release_mark_args() {
  local -n release_marks_out="$1"
  release_marks_out=()
  [[ -n "$2" ]] || return 0
  [[ "$2" =~ ^[0-9]{1,9}$ ]] || release_die "PREFIX_CACHE_MARK_MIB must be a number of MiB (unset: the plan decides)"
  release_marks_out=(--prefix-cache-mark-mib "$2")
}

# The shared KV reservation flags for whichever keys the configuration sets (issue #951).
release_kv_reserve_args() {
  local -n release_kv_out="$1"
  release_kv_out=()
  [[ -z "${KV_DECODE_RESERVE_CHUNK:-}" ]] || release_kv_out+=(--kv-decode-reserve-chunk "$KV_DECODE_RESERVE_CHUNK")
  [[ -z "${KV_RESERVE_DRAIN_BUFFER:-}" ]] || release_kv_out+=(--kv-reserve-drain-buffer "$KV_RESERVE_DRAIN_BUFFER")
  [[ -z "${KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS:-}" ]] ||
    release_kv_out+=(--kv-early-termination-min-output-tokens "$KV_EARLY_TERMINATION_MIN_OUTPUT_TOKENS")
}
