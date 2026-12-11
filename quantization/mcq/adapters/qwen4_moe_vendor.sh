#!/usr/bin/env bash
# Install the qwen4_moe adapter's vendor overlay into TARGET (run inside the dev container, with network):
#   quantization/mcq/adapters/qwen4_moe_vendor.sh TARGET
# then run MCQ with PYTHONPATH=TARGET:<the container's PYTHONPATH>, without third_party/transformers/src.
set -euo pipefail
target="${1:?usage: qwen4_moe_vendor.sh TARGET}"
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -m pip install --quiet --no-compile --no-deps --require-hashes --target "$target" \
  -r "$here/qwen4_moe.requirements.txt"
