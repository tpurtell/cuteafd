"""Cache and build root resolution shared by CuteAFD scripts.

Resolution order for the ephemeral cache root (builds, WIP slots, compiler
caches, placement inputs, gate venv, git mirrors):

1. ``CUTEAFD_CACHE_ROOT`` (explicit override; containers receive it from
   ``cuteafd-dev.sh``),
2. ``PEERSWARM_CACHES`` (exported by PeerSwarm jobs and sessions),
3. ``<swarm root>/peerswarm.state/caches`` when the checkout lives inside a
   PeerSwarm repository under ``$HOME`` (nested peer/task worktrees share the
   outermost repository's caches),
4. ``$HOME/.cache/cuteafd``.

A checkout outside ``$HOME`` never resolves into a repository's shared caches,
so relocating ``HOME`` (as script tests do) relocates every derived path.
Persistent stores (``fidelity``, ``bench``, ``console``, ``instances``) stay in
``~/.cache/cuteafd`` and are not resolved here. ``scripts/lib/peerswarm.sh``
``cuteafd_cache_root`` implements the same order for shell scripts.
"""
from __future__ import annotations

import os
from pathlib import Path

_THIS_REPO = Path(__file__).resolve().parents[2]

# The canonical cache root on every remote host (Sparks, LAN seeds, maxq),
# relative to that host's own $HOME: the same <checkout>/peerswarm.state/caches
# layout as the coordinator's. Remote scripts derive it from their host's home,
# never from this host's. scripts/lib/release-common.sh
# release_remote_cache_root is the shell twin.
REMOTE_CHECKOUT = 'Developer/cuteafd'
REMOTE_CACHE_ROOT = f'{REMOTE_CHECKOUT}/peerswarm.state/caches'
# The pre-PeerSwarm remote root. WIP teardown and ownership checks read it, so
# slots, markers and containers made before the move are still found and removed,
# and land-pr keeps promoting a host's placement inputs there until that host's
# checkout carries peerswarm.toml (the Phase E cutover). No other default writes
# there. Removed in Council #36 Phase F.
LEGACY_REMOTE_CACHE_ROOT = '.cache/cuteafd'


def _home(env: dict[str, str] | None) -> Path:
    raw = None if env is None else env.get('HOME')
    return (Path(raw) if raw else Path.home()).expanduser().resolve()


def swarm_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path | None:
    """The PeerSwarm repository that owns `start` (default: this checkout)."""
    environ = os.environ if env is None else env
    explicit = environ.get('PEERSWARM_ROOT')
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if (p / 'peerswarm.toml').is_file():
            return p

    cur = (start or _THIS_REPO).resolve()
    candidates = [probe for probe in (cur, *cur.parents) if (probe / 'peerswarm.toml').is_file()]
    if not candidates:
        return None
    # A nested worktree under <outer>/peerswarm.state/ belongs to the outer repository.
    for outer in reversed(candidates):
        if cur.is_relative_to(outer / 'peerswarm.state'):
            return outer
    return candidates[0]


def cache_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    for key in ('CUTEAFD_CACHE_ROOT', 'PEERSWARM_CACHES'):
        val = environ.get(key)
        if val:
            return Path(val).expanduser()
    home = _home(env)
    root = swarm_root(start=start, env=environ)
    if root is not None and root.is_relative_to(home):
        return root / 'peerswarm.state' / 'caches'
    return home / '.cache/cuteafd'


def builds_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    val = environ.get('CUTEAFD_BUILD_ROOT')
    if val:
        return Path(val).expanduser()
    return cache_root(start=start, env=env) / 'builds'
