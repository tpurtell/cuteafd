#!/usr/bin/env bash
# Resolve the PeerSwarm binary and repo-contained cache root for CuteAFD scripts.
# Handles nested peer/task worktrees under `<root>/peerswarm.state/peers/<peer>/...`
# so every worktree shares one `<root>/peerswarm.state/caches` tree.

peerswarm_repo_root() {
  if [[ -n "${PEERSWARM_ROOT:-}" && -f "$PEERSWARM_ROOT/peerswarm.toml" ]]; then
    printf '%s\n' "$PEERSWARM_ROOT"
    return 0
  fi
  local start dir outer="" inner=""
  start="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
  dir="$start"
  while [[ "$dir" != "/" ]]; do
    if [[ -f "$dir/peerswarm.toml" ]]; then
      [[ -n "$inner" ]] || inner="$dir"
      if [[ "$start" == "$dir/peerswarm.state/"* || "$start" == "$dir/peerswarm.state" ]]; then
        outer="$dir"
      fi
    fi
    dir="$(dirname "$dir")"
  done
  if [[ -n "$outer" ]]; then
    printf '%s\n' "$outer"
  elif [[ -n "$inner" ]]; then
    printf '%s\n' "$inner"
  else
    printf '%s\n' "$start"
  fi
}

peerswarm_bin() {
  if [[ -n "${PEERSWARM_BIN:-}" && -x "$PEERSWARM_BIN" ]]; then
    printf '%s\n' "$PEERSWARM_BIN"
    return 0
  fi
  local root
  root="$(peerswarm_repo_root)"
  if [[ -x "$root/peerswarm/target/release/peerswarm" ]]; then
    printf '%s\n' "$root/peerswarm/target/release/peerswarm"
    return 0
  fi
  if command -v peerswarm >/dev/null 2>&1; then
    command -v peerswarm
    return 0
  fi
  echo "peerswarm binary not found; build it with: cargo build --release --manifest-path $root/peerswarm/Cargo.toml" >&2
  return 1
}

# Same resolution order as scripts/lib/cuteafd_paths.py cache_root: explicit
# override, PeerSwarm's exported caches, the owning PeerSwarm repository's
# peerswarm.state/caches when that repository lives under $HOME, else ~/.cache/cuteafd.
cuteafd_cache_root() {
  if [[ -n "${CUTEAFD_CACHE_ROOT:-}" ]]; then
    printf '%s\n' "$CUTEAFD_CACHE_ROOT"
    return 0
  fi
  if [[ -n "${PEERSWARM_CACHES:-}" ]]; then
    printf '%s\n' "$PEERSWARM_CACHES"
    return 0
  fi
  local root home_real
  root="$(peerswarm_repo_root)"
  home_real="$(cd "${HOME:-/}" 2>/dev/null && pwd -P)"
  if [[ -f "$root/peerswarm.toml" && -n "$home_real" && "$root/" == "${home_real%/}/"* ]]; then
    printf '%s\n' "$root/peerswarm.state/caches"
    return 0
  fi
  printf '%s\n' "$HOME/.cache/cuteafd"
}
