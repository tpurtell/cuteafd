#!/usr/bin/env bash
# Staged Spark (GB10 / 121 GiB) launcher for Muse-Glimmer-1.5-30B own-text
# fidelity window generation and strict IEEE F32 layer-major golden scoring.
#
# Usage:
#   spark_golden.sh --mode check --snapshot DIR --image IMG
#   spark_golden.sh --mode generate-text --snapshot DIR --work-dir DIR \
#       --legacy-reference FILE --version VER --out WINDOWS_JSON --image IMG \
#       [--template-date YYYY-MM-DD]
#   spark_golden.sh --mode prefix-only|golden --snapshot DIR --windows JSON \
#       --out OUT_DIR --image IMG [--media --media-root DIR --media-features-out DIR] \
#       [--full-weights] [--geometry auto|tiled|official-full]
set -euo pipefail

MODE=""
SNAPSHOT=""
WINDOWS=""
OUT=""
WORK_DIR=""
LEGACY_REF=""
VERSION=""
TEMPLATE_DATE="2026-04-01"
IMAGE="${CUTEAFD_SPARK_DEV_IMAGE:-cuteafd-spark-expert-dev:latest}"
MEMORY="${CUTEAFD_SPARK_GOLDEN_MEMORY:-112g}"
TIMEOUT_SECS="${GOLDEN_TIMEOUT:-172800}"
GEOMETRY="auto"
FULL_WEIGHTS=0
MEDIA=0
MEDIA_ROOT=""
MEDIA_FEATURES_OUT=""
TOWER_DTYPE="bf16"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --snapshot) SNAPSHOT="$2"; shift 2 ;;
    --windows) WINDOWS="$2"; shift 2 ;;
    --out) OUT="$2"; shift 2 ;;
    --work-dir) WORK_DIR="$2"; shift 2 ;;
    --legacy-reference) LEGACY_REF="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --template-date) TEMPLATE_DATE="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --memory) MEMORY="$2"; shift 2 ;;
    --timeout) TIMEOUT_SECS="$2"; shift 2 ;;
    --geometry) GEOMETRY="$2"; shift 2 ;;
    --full-weights) FULL_WEIGHTS=1; shift ;;
    --media) MEDIA=1; shift ;;
    --media-root) MEDIA_ROOT="$2"; shift 2 ;;
    --media-features-out) MEDIA_FEATURES_OUT="$2"; shift 2 ;;
    --tower-dtype) TOWER_DTYPE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  check|generate-text|prefix-only|golden) ;;
  *) echo "Unsupported --mode: ${MODE:-<empty>} (expected check|generate-text|prefix-only|golden)" >&2; exit 2 ;;
esac

[[ -n "$SNAPSHOT" ]] || { echo "--snapshot is required" >&2; exit 2; }
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
SNAP_ABS="$(readlink -f "$SNAPSHOT" 2>/dev/null || realpath "$SNAPSHOT")"
# Mount the HF hub root if SNAPSHOT is under .../models--*/snapshots/<rev> so both
# repo-level ../../blobs and shared hub-level ../../blobs/<xx>/... symlinks resolve.
if [[ "$(basename "$(dirname "$SNAPSHOT")")" == "snapshots" ]]; then
  REPO_DIR_NAME="$(basename "$(cd "$(dirname "$SNAPSHOT")/.." && pwd)")"
  HF_MOUNT_SRC="$(cd "$(dirname "$SNAPSHOT")/../.." && pwd)"
  HF_MOUNT_DST="/hf-hub"
  SNAP_IN_CTR="${HF_MOUNT_DST}/${REPO_DIR_NAME}/snapshots/$(basename "$SNAPSHOT")"
else
  HF_MOUNT_SRC="$SNAP_ABS"
  HF_MOUNT_DST="/snap"
  SNAP_IN_CTR="/snap"
fi

HARNESS_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo "")"
CONTAINER="muse-glimmer-${MODE}-$$"

cleanup() {
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

if [[ "$DRY_RUN" -eq 1 ]]; then
  IMAGE_SHA="sha256:dry-run"
else
  IMAGE_SHA="$(docker image inspect "$IMAGE" --format '{{.Id}}')"
fi

DOCKER_ARGS=(
  docker run --rm --name "$CONTAINER"
  --user "$(id -u):$(id -g)"
  -e HOME=/tmp
  -e "USER=${USER:-runner}"
  -e "LOGNAME=${USER:-runner}"
  -e TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
  -e PYTHONDONTWRITEBYTECODE=1
  -e PYTHONPATH=/src/third_party/transformers/src:/src/python:/src/python/reference
  -e CUTEAFD_REFERENCE_HARNESS_COMMIT="$HARNESS_COMMIT"
  -e CUTEAFD_REFERENCE_IMAGE="$IMAGE"
  -e CUTEAFD_REFERENCE_IMAGE_SHA256="$IMAGE_SHA"
  -e "CUTEAFD_REFERENCE_DEPENDENCY_INSTALL=Pinned third_party/transformers 62d7ebd7de49 (5.18.0.dev0); Spark dev image torch/tokenizers"
  -v "${REPO_ROOT}:/src:ro"
  -v "${HF_MOUNT_SRC}:${HF_MOUNT_DST}:ro"
)

if [[ "$MODE" != "check" ]]; then
  DOCKER_ARGS+=(
    --gpus all
    --ipc host
    --ulimit memlock=-1
    --memory "$MEMORY"
    --memory-swap "$MEMORY"
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  )
fi

PY_CMD=()
case "$MODE" in
  check)
    PY_CMD=(
      python3 /src/python/reference/families/muse_glimmer/golden.py
      --snapshot "$SNAP_IN_CTR"
      --check-only
    )
    [[ "$FULL_WEIGHTS" -eq 1 ]] && PY_CMD+=(--full-weights)
    ;;

  generate-text)
    [[ -n "$WORK_DIR" && -n "$LEGACY_REF" && -n "$VERSION" && -n "$OUT" ]] || {
      echo "generate-text requires --work-dir, --legacy-reference, --version, and --out" >&2
      exit 2
    }
    mkdir -p "$WORK_DIR/cache" "$(dirname "$OUT")"
    ARM_FILE="$WORK_DIR/arm.json"
    [[ -f "$ARM_FILE" ]] || printf '{}\n' > "$ARM_FILE"
    LEGACY_ABS="$(realpath "$LEGACY_REF")"
    OUT_DIR_ABS="$(realpath "$(dirname "$OUT")")"
    OUT_BASE="$(basename "$OUT")"
    WORK_ABS="$(realpath "$WORK_DIR")"
    DOCKER_ARGS+=(
      -v "${WORK_ABS}:/work"
      -v "${OUT_DIR_ABS}:/out"
      -v "${LEGACY_ABS}:/legacy.json:ro"
    )
    PY_CMD=(
      timeout "$TIMEOUT_SECS"
      python3 /src/scripts/bench/fidelity-set.py
      --family muse_glimmer
      --version "$VERSION"
      --recipe v2
      --model meta-models/Muse-Glimmer-1.5-30B
      --checkpoint meta-models/Muse-Glimmer-1.5-30B
      --tokenizer "${SNAP_IN_CTR}/tokenizer.json"
      --snapshot "$SNAP_IN_CTR"
      --arm-manifest /work/arm.json
      --legacy-reference /legacy.json
      --backend hf
      --template-date "$TEMPLATE_DATE"
      --response-cache /work/cache
      --out "/out/${OUT_BASE}"
    )
    ;;

  prefix-only|golden)
    [[ -n "$WINDOWS" && -n "$OUT" ]] || {
      echo "$MODE requires --windows and --out" >&2
      exit 2
    }
    mkdir -p "$(dirname "$OUT")"
    WIN_ABS="$(realpath "$WINDOWS")"
    OUT_PARENT_ABS="$(realpath "$(dirname "$OUT")")"
    OUT_BASE="$(basename "$OUT")"
    DOCKER_ARGS+=(
      -v "${WIN_ABS}:/windows.json:ro"
      -v "${OUT_PARENT_ABS}:/out"
    )
    PY_CMD=(
      timeout "$TIMEOUT_SECS"
      python3 /src/python/reference/families/muse_glimmer/golden.py
      --snapshot "$SNAP_IN_CTR"
      --windows /windows.json
      --out "/out/${OUT_BASE}"
      --geometry "$GEOMETRY"
    )
    [[ "$MODE" == "prefix-only" ]] && PY_CMD+=(--prefix-only)
    [[ "$FULL_WEIGHTS" -eq 1 ]] && PY_CMD+=(--full-weights)
    if [[ "$MEDIA" -eq 1 ]]; then
      PY_CMD+=(--media --tower-dtype "$TOWER_DTYPE")
      if [[ -n "$MEDIA_ROOT" ]]; then
        DOCKER_ARGS+=(-v "$(realpath "$MEDIA_ROOT"):/media-root:ro")
        PY_CMD+=(--media-root /media-root)
      fi
      if [[ -n "$MEDIA_FEATURES_OUT" ]]; then
        mkdir -p "$MEDIA_FEATURES_OUT"
        DOCKER_ARGS+=(-v "$(realpath "$MEDIA_FEATURES_OUT"):/media-features")
        PY_CMD+=(--media-features-out /media-features)
      fi
    fi
    ;;
esac

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf '%q ' "${DOCKER_ARGS[@]}" "$IMAGE" "${PY_CMD[@]}"
  printf '\n'
  exit 0
fi

"${DOCKER_ARGS[@]}" "$IMAGE" "${PY_CMD[@]}"
