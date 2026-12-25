#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${1:-}" ]]; then
  url="$1"
else
  _ps_helper="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)/scripts/hw/peerswarm_resource.py"
  if [[ -f "$_ps_helper" ]] && command -v python3 >/dev/null 2>&1; then
    url="$(python3 "$_ps_helper" resolve-base-url)"
  else
    url="http://127.0.0.1:8000"
  fi
fi

curl -fsS "$url/health" | jq .
models="$(curl -fsS "$url/v1/models")"
printf '%s\n' "$models" | jq .
model="${2:-$(printf '%s\n' "$models" | jq -er '.data[0].id')}"
curl -fsS "$url/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello in five words.\"}],\"max_tokens\":16}" | jq .
