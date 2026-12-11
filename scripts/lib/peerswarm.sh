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
# peerswarm.state/caches when that repository lives under $HOME, else the canonical
# $HOME/Developer/cuteafd/peerswarm.state/caches every host shares.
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
  printf '%s\n' "$HOME/Developer/cuteafd/peerswarm.state/caches"
}

# Resolve the PeerSwarm item_id bound to a managed worktree via a strictly
# read-only lookup against the owning workspace's peerswarm.db worktrees table.
# Prints a positive integer item_id when unambiguous, else prints nothing and
# exits 0 (fail-closed: never guesses, never writes, never fails the caller).
peerswarm_worktree_item_id() {
  local workdir="${1:-${repo_root:-$PWD}}"
  [[ -n "$workdir" ]] || return 0
  command -v python3 >/dev/null 2>&1 || return 0
  local fallback_root=""
  fallback_root="$(peerswarm_repo_root 2>/dev/null || true)"
  python3 - "$workdir" "$fallback_root" <<'PYITEM' 2>/dev/null || true
import os
import pathlib
import sqlite3
import sys
import tomllib


def parse_positive_item_id(raw):
    if raw is None or isinstance(raw, bool):
        return None
    text = str(raw).strip()
    if text.isdigit():
        val = int(text)
        if val > 0:
            return val
    return None


def norm_abs_keys(raw):
    cleaned = str(raw or "").strip()
    if not cleaned or not os.path.isabs(cleaned):
        return set()
    keys = {os.path.normpath(cleaned)}
    try:
        keys.add(os.path.realpath(cleaned))
    except OSError:
        pass
    return keys


def read_state_dir(ps_root):
    cfg = ps_root / "peerswarm.toml"
    if not cfg.is_file():
        return None
    try:
        data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project") if isinstance(data, dict) else None
    state_rel = str((project or {}).get("state_dir") or "peerswarm.state")
    return (ps_root / state_rel).resolve()


def find_workspace(workdir_path, fallback_root):
    explicit = (os.environ.get("PEERSWARM_ROOT") or "").strip()
    if explicit:
        root = pathlib.Path(explicit).expanduser().resolve()
        state_dir = read_state_dir(root)
        if state_dir is not None:
            return root, state_dir
        return None, None

    seen_starts = []
    for raw in (os.path.normpath(workdir_path), os.path.realpath(workdir_path)):
        p = pathlib.Path(raw)
        if p not in seen_starts:
            seen_starts.append(p)
    for start in seen_starts:
        outer = None
        for probe in (start, *start.parents):
            state_dir = read_state_dir(probe)
            if state_dir is None:
                continue
            try:
                if start != state_dir and start.is_relative_to(state_dir):
                    outer = (probe.resolve(), state_dir)
            except ValueError:
                pass
        if outer is not None:
            return outer

    if fallback_root:
        root = pathlib.Path(fallback_root).expanduser().resolve()
        state_dir = read_state_dir(root)
        if state_dir is not None:
            return root, state_dir
    return None, None


try:
    raw_workdir = sys.argv[1].strip()
    fallback_root = sys.argv[2].strip() if len(sys.argv) > 2 else ""
    wd_keys = norm_abs_keys(raw_workdir)
    if not wd_keys:
        sys.exit(0)

    ps_root, state_dir = find_workspace(raw_workdir, fallback_root)
    if ps_root is None or state_dir is None:
        sys.exit(0)

    if wd_keys & norm_abs_keys(str(ps_root)):
        sys.exit(0)

    db_path = state_dir / "work" / "peerswarm.db"
    if not db_path.is_file():
        sys.exit(0)

    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=1.0)
    try:
        rows = conn.execute("SELECT path, item_id FROM worktrees").fetchall()
    finally:
        conn.close()

    raw_map = {}
    for wt_path, wt_item in rows:
        keys = norm_abs_keys(wt_path)
        if not keys:
            continue
        parsed = parse_positive_item_id(wt_item)
        for k in keys:
            raw_map.setdefault(k, set()).add(parsed)

    matched = set()
    for k in wd_keys:
        if k in raw_map:
            matched.update(raw_map[k])

    if len(matched) == 1:
        only = next(iter(matched))
        if only is not None:
            print(only)
except Exception:
    sys.exit(0)
PYITEM
}
