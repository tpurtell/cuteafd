#!/usr/bin/env bash
# GLM-5.4 F32 golden on one Spark, one lease at a time. Every logical layer is a resume
# point: the same command continues after a lease that ended early (exit 3).
#
#   spark_golden.sh MODE --source DIR [--snapshot DIR] [--windows JSON] --out DIR [--taps ID,ID]
#                       [--lease SECONDS] [--dry-run]
#
#   rehearse  the adapter's tests in the same container, CPU only
#   gpu-tests the tests that need a card: selection and all layers for texts of unequal length
#   verify    SHA256 of every shard against the name its snapshot link carries, CPU only
#   check     pins and all tensor headers, CPU only
#   pilot     times the first 8 logical layers (3 dense, 5 MoE); golden with the same OUT continues after them
#   cross-check the pilot's layers through transformers' own untiled code, --taps texts only, into OUT-official,
#             and their difference from the pilot's values
#   check-layers single layers on the same inputs, looped ones included: tiles against the untiled code, planted
#             mistakes, bits that must not change, and the reply sizes of the pilot's layers; into OUT-layers
#   loop-probe the first looped layer in both passes, into OUT-loop-probe; after a pilot, the full run's estimate
#   route-check a failed prefix proof's short text again: ours, the untiled code, and that code with our experts;
#             a tipped choice or a fault (route_check.py); into OUT-route-check
#   layers    the panel's layers and their reply sizes (replies.py), without the prefix qualification
#   prefix    the prefix qualification alone; it cannot be resumed
#   golden    prefix qualification if it is still missing, then the panel
#
# --source holds transformers-253bd4a7 (the pinned PR checkout) and hub2-<arch> (its huggingface-hub).
set -euo pipefail

MODE="${1:?mode}"; shift
TAPS="" SOURCE="" SNAPSHOT="" WINDOWS="" OUT="" LEASE=14400 DRY=0
IMAGE="${CUTEAFD_SPARK_DEV_IMAGE:-cuteafd-spark-expert-dev:latest}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2 ;;
    --snapshot) SNAPSHOT="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --taps) TAPS="$2"; shift 2 ;;
    --lease) LEASE="$2"; shift 2 ;;
    --dry-run) DRY=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
HUB="$SOURCE/hub2-$(uname -m)"
[[ -d "$SOURCE/transformers-253bd4a7/src" && -d "$HUB" ]] || { echo "--source lacks transformers-253bd4a7 or $HUB" >&2; exit 2; }
(( LEASE > 120 )) || { echo "--lease must exceed 120 s" >&2; exit 2; }

NAME="claude-glm54-1211-$MODE"
# Runs by its ID, so a tag moved in between cannot start another image than the one recorded.
IMAGE_ID="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
# 16 GB for the host side; CUDA memory does not count here, golden.py caps it through torch.
ARGS=(docker run --rm --init --name "$NAME" --memory 16g --memory-swap 16g --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e USER=runner -e LOGNAME=runner -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1
  -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=0 -e PYTHONPATH=/tf/src:/hub2:/src/python/reference
  -e CUTEAFD_GLM54_REFERENCE_PATH=/tf/src:/hub2
  -e CUTEAFD_REFERENCE_HARNESS_COMMIT="$(git -C "$REPO" rev-parse HEAD)"
  -e CUTEAFD_REFERENCE_IMAGE="$IMAGE" -e CUTEAFD_REFERENCE_IMAGE_SHA256="$IMAGE_ID"
  -e "CUTEAFD_REFERENCE_DEPENDENCY_INSTALL=transformers PR 52355 at 253bd4a7, huggingface-hub 2.8.0"
  -v "$REPO:/src:ro" -v "$SOURCE/transformers-253bd4a7:/tf:ro" -v "$HUB:/hub2:ro" --workdir /src --entrypoint "")
TESTS=(python3 -m pytest -q -p no:cacheprovider --basetemp=/tmp/pt -rs python/reference/tests/test_glm54_ref.py)
if [[ "$MODE" != rehearse && "$MODE" != gpu-tests ]]; then
  [[ "$(basename "$(dirname "$SNAPSHOT")")" == snapshots ]] || { echo "--snapshot must be .../models--*/snapshots/<revision>" >&2; exit 2; }
  # The hub root, so that repo-level and hub-level blob links both resolve.
  HUBROOT="$(cd "$SNAPSHOT/../../.." && pwd)"
  SNAP="/hf-hub/${SNAPSHOT#"$HUBROOT"/}"
  ARGS+=(-v "$HUBROOT:/hf-hub:ro")
fi
GOLDEN=(python3 python/reference/families/glm54/golden.py --snapshot "${SNAP:-}")
CPU=(--cpus 4 -e OMP_NUM_THREADS=4 -e CUDA_VISIBLE_DEVICES=)
GPU=(--gpus all --ulimit memlock=-1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True)
panel() {  # OUT: the runner keeps its state beside it, so mount the parent
  [[ -n "$WINDOWS" && -n "$OUT" ]] || { echo "$MODE needs --windows and --out" >&2; exit 2; }
  mkdir -p "$(dirname "$OUT")"
  ARGS+=("${GPU[@]}" -v "$(realpath "$WINDOWS"):/windows.json:ro" -v "$(realpath "$(dirname "$OUT")"):/out")
  CMD=("${GOLDEN[@]}" --windows /windows.json --out "/out/$(basename "$OUT")" --gpu-memory-gib 76
    ${TAPS:+--taps ${TAPS//,/ }} "$@")
}
case "$MODE" in
  rehearse) ARGS+=("${CPU[@]}"); CMD=("${TESTS[@]}") ;;
  gpu-tests) ARGS+=("${GPU[@]}"); CMD=("${TESTS[@]}" -s -k cuda) ;;
  verify) ARGS+=("${CPU[@]}"); CMD=(bash -c 'set -euo pipefail; cd "$1"; ls model-*.safetensors | wc -l | grep -qx 282
    for f in model-*.safetensors; do printf "%s  %s\n" "$(basename "$(readlink "$f")")" "$f"; done > /tmp/sums
    grep -vqE "^[0-9a-f]{64}  " /tmp/sums && { echo "blob names are not SHA256" >&2; exit 1; }
    xargs -P 4 -d "\n" -I{} sh -c "printf \"%s\n\" \"\$1\" | sha256sum -c -" _ {} < /tmp/sums' _ "$SNAP") ;;
  check) ARGS+=("${CPU[@]}"); CMD=("${GOLDEN[@]}" --check-only --media) ;;
  pilot) panel --pilot-layers 8 ;;
  cross-check)
    [[ -n "$TAPS" ]] || { echo "cross-check needs the pilot's --taps" >&2; exit 2; }
    panel --pilot-layers 8 --geometry official-full
    P=python/reference/families/glm54/pilot.py O="/out/$(basename "$OUT")"
    CMD=(bash -c 'set -euo pipefail; p=$1 o=$2 snap=$3 taps=$4; shift 4
      python3 "$p" subset /windows.json /tmp/subset.json ${taps//,/ }
      "$@" --windows /tmp/subset.json --out "$o-official"
      python3 "$p" compare "$snap" "$o" "$o-official"' _ "$P" "$O" "$SNAP" "$TAPS" "${CMD[@]}") ;;
  check-layers)
    [[ -n "$TAPS" ]] || { echo "check-layers needs the pilot's --taps" >&2; exit 2; }
    panel
    O="/out/$(basename "$OUT")"
    CMD=(python3 python/reference/families/glm54/check_layers.py --snapshot "$SNAP" --windows /windows.json --pilot "$O"
      --out "$O-layers" --texts ${TAPS//,/ } --gpu-memory-gib 76) ;;
  route-check)
    TAPS=""; panel
    PROOF=("$OUT"/prefix-gate-*/input.json); [[ ${#PROOF[@]} == 1 && -f "${PROOF[0]}" ]] || { echo "no single failed proof in $OUT" >&2; exit 2; }
    O="/out/$(basename "$OUT")"
    CMD=(python3 python/reference/families/glm54/route_check.py --snapshot "$SNAP" --proof "$O/$(basename "$(dirname "${PROOF[0]}")")"
      --out "$O-route-check" --gpu-memory-gib 76) ;;
  loop-probe) TAPS=""; panel --loop-probe ;;
  layers|prefix|golden)
    GOLDEN[1]=python/reference/families/glm54/replies.py
    case "$MODE" in layers) panel --pilot-layers 106 ;; prefix) panel --prefix-only ;; golden) panel ;; esac ;;
  *) echo "unknown mode: $MODE" >&2; exit 2 ;;
esac
if (( DRY )); then printf '%q ' "${ARGS[@]}" "$IMAGE_ID" "${CMD[@]}"; echo; exit 0; fi

echo "$MODE on $(hostname), commit $(git -C "$REPO" rev-parse HEAD), $(date -Is)"
stop() { docker stop -t 10 "$NAME" >/dev/null 2>&1 || true; }
trap stop EXIT
trap 'exit 143' INT TERM
"${ARGS[@]}" "$IMAGE_ID" "${CMD[@]}" &
RUN=$!
# Two minutes of the lease stay free for stopping.
( sleep "$((LEASE - 120))"; touch "/tmp/$NAME-$$.late"; docker stop -t 10 "$NAME" >/dev/null 2>&1 ) &
TIMER=$!
CODE=0; wait "$RUN" || CODE=$?
pkill -P "$TIMER" 2>/dev/null || true; kill "$TIMER" 2>/dev/null || true
if [[ -e "/tmp/$NAME-$$.late" ]]; then
  rm -f "/tmp/$NAME-$$.late"; echo "lease ended; run the same command again to continue" >&2; exit 3
fi
exit "$CODE"
