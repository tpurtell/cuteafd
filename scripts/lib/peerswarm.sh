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
  python3 - "$workdir" <<'PYITEM' 2>/dev/null || true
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


def read_state_dirs(ps_root):
    cfg = ps_root / "peerswarm.toml"
    if not cfg.is_file():
        return None
    try:
        data = tomllib.loads(cfg.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    project = data.get("project") if isinstance(data, dict) else None
    state_rel = str((project or {}).get("state_dir") or "peerswarm.state")
    raw_state = pathlib.Path(os.path.normpath(str(ps_root / state_rel)))
    return raw_state, (ps_root / state_rel).resolve()


def is_inside_peers_dir(start, state_dir):
    peers_dir = state_dir / "peers"
    return start != peers_dir and start.is_relative_to(peers_dir)


def owner_root_for_state_dir(logical_state, resolved_state):
    seen = set()
    for base in (logical_state, resolved_state):
        for anc in base.parents:
            if anc in seen:
                continue
            seen.add(anc)
            anc_pair = read_state_dirs(anc)
            if anc_pair is not None and anc_pair[1] == resolved_state:
                return anc.resolve()
    return None


def find_enclosing_workspace(start):
    """Walk upward from `start` to locate the innermost workspace/state_dir owning it."""
    for probe in (start, *start.parents):
        # If `start` itself is a workspace root with its own DB, stop immediately so a
        # main checkout never attributes (even when nested inside another workspace).
        if probe == start:
            state_pair = read_state_dirs(probe)
            if state_pair is not None and (state_pair[1] / "work" / "peerswarm.db").is_file():
                return probe.resolve(), state_pair[1]
            continue

        resolved_probe = probe.resolve()
        if (resolved_probe / "work" / "peerswarm.db").is_file() and (
            is_inside_peers_dir(start, probe) or is_inside_peers_dir(start, resolved_probe)
        ):
            return owner_root_for_state_dir(probe, resolved_probe), resolved_probe

        state_pair = read_state_dirs(probe)
        if state_pair is not None:
            raw_state, resolved_state = state_pair
            if is_inside_peers_dir(start, raw_state) or is_inside_peers_dir(start, resolved_state):
                return probe.resolve(), resolved_state

    return None, None


def find_workspace(workdir_path):
    seen_starts = []
    for raw in (os.path.realpath(workdir_path), os.path.normpath(workdir_path)):
        p = pathlib.Path(raw)
        if p not in seen_starts:
            seen_starts.append(p)

    # Prefer the innermost (deepest state_dir) enclosing workspace for `workdir`,
    # breaking ties in favor of realpath over normpath.
    best = None
    best_depth = -1
    for start in seen_starts:
        ps_root, state_dir = find_enclosing_workspace(start)
        if state_dir is not None:
            depth = len(state_dir.parts)
            if depth > best_depth:
                best = (ps_root, state_dir)
                best_depth = depth
    if best is not None:
        return best

    # Only when `workdir` does not reside inside any enclosing workspace on disk,
    # fall back to explicit PEERSWARM_STATE_DIR / PEERSWARM_ROOT.
    explicit_root = (os.environ.get("PEERSWARM_ROOT") or "").strip()
    explicit_state = (os.environ.get("PEERSWARM_STATE_DIR") or "").strip()
    ps_root = None
    if explicit_root:
        cand_root = pathlib.Path(explicit_root).expanduser().resolve()
        if (cand_root / "peerswarm.toml").is_file():
            ps_root = cand_root
    if explicit_state:
        state_path = pathlib.Path(explicit_state).expanduser()
        if state_path.is_absolute():
            state_dir = state_path.resolve()
        elif ps_root is not None:
            state_dir = (ps_root / state_path).resolve()
        else:
            # Reject relative PEERSWARM_STATE_DIR when no PEERSWARM_ROOT is set
            # so resolution never depends on the caller's working directory.
            return None, None
        if ps_root is None:
            ps_root = owner_root_for_state_dir(state_path, state_dir)
        return ps_root, state_dir
    if ps_root is not None:
        state_pair = read_state_dirs(ps_root)
        if state_pair is not None:
            return ps_root, state_pair[1]
    return None, None


try:
    raw_workdir = sys.argv[1].strip()
    wd_keys = norm_abs_keys(raw_workdir)
    if not wd_keys:
        sys.exit(0)

    ps_root, state_dir = find_workspace(raw_workdir)
    if state_dir is None:
        sys.exit(0)

    # Main-checkout fail-closed guard: never attribute the workspace root,
    # state_dir itself, the state_dir's parent when no peerswarm.toml root is
    # known, or an external main git checkout (outside `<state_dir>/peers/`
    # where `.git` is a directory rather than a worktree `.git` file).
    excluded_keys = set(norm_abs_keys(str(state_dir)))
    if ps_root is not None:
        excluded_keys.update(norm_abs_keys(str(ps_root)))
    elif state_dir.parent != state_dir:
        excluded_keys.update(norm_abs_keys(str(state_dir.parent)))
    if wd_keys & excluded_keys:
        sys.exit(0)
    in_peers_dir = any(is_inside_peers_dir(pathlib.Path(k), state_dir) for k in wd_keys)
    if not in_peers_dir and any((pathlib.Path(k) / ".git").is_dir() for k in wd_keys):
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
