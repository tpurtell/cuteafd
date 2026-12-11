#!/usr/bin/env bash
# Install the qwen4_moe adapter's vendor overlay into TARGET (run inside the dev container, with network):
#   quantization/mcq/adapters/qwen4_moe_vendor.sh TARGET
# then run MCQ with PYTHONPATH=TARGET:<the container's PYTHONPATH>, without third_party/transformers/src.
# Builds causal-conv1d (CUDA extension) for TORCH_CUDA_ARCH_LIST (default 12.0, SM120) from its pinned
# sdist with the image's torch; QWEN4_MOE_SKIP_CUDA_BUILD=1 skips it (CPU-only overlays, e.g. tests).
set -euo pipefail
target="${1:?usage: qwen4_moe_vendor.sh TARGET}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -m pip install --quiet --no-compile --no-deps --require-hashes --target "$target" \
  -r "$here/qwen4_moe.requirements.txt"
if [[ "${QWEN4_MOE_SKIP_CUDA_BUILD:-0}" != 1 ]]; then
  build="$(mktemp -d)"
  trap 'rm -rf "$build"' EXIT
  printf '%s\n' "causal-conv1d==1.7.0 --hash=sha256:3202758494eaa7b597ce1c282dfa188889506bfcb92cad3c407d26736bfcd32b" \
    > "$build/requirements.txt"
  TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" CAUSAL_CONV1D_FORCE_BUILD=TRUE CAUSAL_CONV1D_FORCE_CXX11_ABI=TRUE \
    MAX_JOBS="${MAX_JOBS:-16}" python3 -m pip install --quiet --no-compile --no-deps --no-build-isolation \
    --no-binary causal-conv1d --require-hashes --target "$target" -r "$build/requirements.txt"
fi
