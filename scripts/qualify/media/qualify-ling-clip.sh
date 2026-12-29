#!/usr/bin/env bash
# Run from the checkout under a durable gpu0 or gpu1 lease. The build directory
# contains the full native runtime with Ling d72 and paired vision, DSL runtime,
# clip_oracle test executable (`cargo test --manifest-path rust/Cargo.toml --locked
# -p cuteafd-family-ling33 --test clip_oracle --no-run`), diagnostic CPU clip.rgb
# and clip.json, build commit (HEAD) and SHA256SUMS, prepared without GPU locks.
set -euo pipefail
[[ $# == 3 || $# == 4 ]] || { echo "usage: $0 GPU_INDEX BUILD_DIR NEW_WORK_OUTPUT [3.3]" >&2; exit 2; }
version=${4:-3.3}
case "$version" in
  3.3) revision=dc830a57e4d00d675978946b7a48f33115a6af6c ;;
  3.2) echo "Ling-3.2-flash is no longer supported; qualify Ling-3.3-flash (3.3)" >&2; exit 2 ;;
  *) echo "Unsupported Ling version $version" >&2; exit 2 ;;
esac
gpu=$1
build=$(realpath "$2")
out=$(realpath -m "$3")
[[ $gpu =~ ^[01]$ && -n ${PEERSWARM_JOB_GEN:-} && ${PEERSWARM_RESOURCE_TICKET:-} =~ ^[1-9][0-9]*$ &&
   ,${PEERSWARM_LOCKS_HELD:-}, == *,gpu"$gpu",* ]] || { echo 'Missing durable GPU lease' >&2; exit 2; }
[[ $(git rev-parse HEAD) == "$(cat "$build/HEAD")" ]]
git diff --exit-code HEAD
(cd "$build" && sha256sum --check SHA256SUMS)
mkdir "$out"
export CUTEAFD_CONFIG="$out/gpu.config"
echo "COORDINATOR_GPUS=$gpu" >"$CUTEAFD_CONFIG"
uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == GPU-* && $(nvidia-smi --id="$uuid" --query-gpu=compute_cap --format=csv,noheader) == 12.0 ]]
export CUTEAFD_COORDINATOR_DOCKER_DEV=sha256:5a98151f7dfb4b161ec045313305fb93ecdc49e053eef9d8a8d7d92c603787b4
export CUTEAFD_DEV_CONTAINER_NAME="ling-clip-$PEERSWARM_JOB_ID-$PEERSWARM_JOB_GEN"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export CUTEAFD_LING_CLIP_ORACLE="$out/reference"
cleanup() {
    if docker container inspect "$CUTEAFD_DEV_CONTAINER_NAME" >/dev/null 2>&1; then
        docker stop --timeout 15 "$CUTEAFD_DEV_CONTAINER_NAME" >/dev/null
    fi
}
trap cleanup EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
echo "Commit $(git rev-parse HEAD), SM120 $uuid, image $CUTEAFD_COORDINATOR_DOCKER_DEV"
echo "CPU diagnostic #30525 failed grid 0 (0.99790927 / 0.06606093). #30615 was a replay."
echo "One fresh CUDA eager BF16 clip and native run. Both grids need cosine >0.999 and relative L2 <0.05."
scripts/build/cuteafd-dev.sh coordinator -- env LING_CLIP_VERSION="$version" python3 -u scripts/qualify/media/ling-clip.py \
    "$CUTEAFD_LING_CLIP_ORACLE" --backend cuda
(cd "$CUTEAFD_LING_CLIP_ORACLE" && sha256sum clip.rgb clip.json projected.bf16 | tee SHA256SUMS)
cmp "$build/clip.rgb" "$CUTEAFD_LING_CLIP_ORACLE/clip.rgb"
python3 - "$build/clip.json" "$CUTEAFD_LING_CLIP_ORACLE/clip.json" <<'PYTHON'
import json
import sys
from pathlib import Path
cpu, cuda = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
if cpu.pop("backend") != "cpu" or cuda.pop("backend") != "cuda" or cpu != cuda:
    raise ValueError("vendor patches or processor metadata differ from CPU diagnostic")
PYTHON
export CUDA_VISIBLE_DEVICES="$uuid" LD_LIBRARY_PATH="$build" RUST_MIN_STACK=33554432
export CUTEAFD_LING_VISION_SNAPSHOT="$HF_HOME/hub/models--inclusionAI--Ling-$version-flash/snapshots/$revision"
export CUTEAFD_VISION_LIBRARY="$build/libcuteafd_native.so"
"$build/clip_oracle" --exact paired_clip_matches_vendor --ignored --nocapture --test-threads=1 2>&1 | tee "$out/native.log"
# libtest exits successfully if a stale filter selects zero tests.
grep -q '^test result: ok\. 1 passed;' "$out/native.log"
