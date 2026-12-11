"""Cache and build root resolution shared by CuteAFD scripts.

Resolution order for the ephemeral cache root (builds, WIP slots, compiler
caches, placement inputs, gate venv, git mirrors):

1. ``CUTEAFD_CACHE_ROOT`` (explicit override; containers receive it from
   ``cuteafd-dev.sh``),
2. ``PEERSWARM_CACHES`` (exported by PeerSwarm jobs and sessions),
3. ``<swarm root>/peerswarm.state/caches`` when the checkout lives inside a
   PeerSwarm repository under ``$HOME`` (nested peer/task worktrees share the
   outermost repository's caches),
4. ``$HOME/REMOTE_CACHE_ROOT`` (``~/Developer/cuteafd/peerswarm.state/caches``),
   the canonical layout every host shares.

A checkout outside ``$HOME`` never resolves into a repository's shared caches,
so relocating ``HOME`` (as script tests do) relocates every derived path.
Persistent stores stay in ``~/.cache/cuteafd/{fidelity,bench,console,instances}``
and are not resolved here. ``scripts/lib/peerswarm.sh``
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
# The pre-PeerSwarm root, relative to a host's home. Only wip-cards teardown reads
# it: WIP owner markers and serve overlays (wip-run) that predate the move still
# live there on raptor and the Sparks (Council #36 Phase E migrates or retires
# them). Nothing resolves to it and nothing writes there.
LEGACY_REMOTE_CACHE_ROOT = '.cache/cuteafd'


def gitdir_from_file(dot_git: Path) -> Path | None:
    if not dot_git.is_file():
        return None
    for line in dot_git.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("gitdir:"):
            return (dot_git.parent / line.partition(":")[2].strip()).resolve()
    return None


def linked_worktree_root(root: Path) -> Path | None:
    """Resolve a linked checkout's real path from its superproject gitdir.

    A container bind-mount alias does not preserve the relative paths in
    submodule gitfiles. The linked worktree metadata carries a backlink to
    the real checkout, which the dev wrapper also mounts at its host path.
    Return None when there is no usable backlink (e.g. primary checkout or
    metadata-free source archive).
    """
    gitdir = gitdir_from_file(root / ".git")
    if gitdir is not None and (gitdir / "gitdir").is_file():
        worktree_git = (gitdir / (gitdir / "gitdir").read_text(encoding="utf-8").strip()).resolve()
        if worktree_git.parent.is_dir():
            return worktree_git.parent
    return None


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
    return home / REMOTE_CACHE_ROOT


def builds_root(start: Path | None = None, env: dict[str, str] | None = None) -> Path:
    environ = os.environ if env is None else env
    val = environ.get('CUTEAFD_BUILD_ROOT')
    if val:
        return Path(val).expanduser()
    return cache_root(start=start, env=env) / 'builds'


def builds_anchor(root: Path | str, start: Path | None = None, env: dict[str, str] | None = None) -> tuple[Path, str] | None:
    """This host's builds_root, and ROOT relative to it (as
    release_validate_wip_root admits). The anchor always comes from configuration,
    never from ROOT itself. None when ROOT is not under it."""
    base = builds_root(start=start, env=env)
    try:
        rel = Path(root).relative_to(base)
    except ValueError:
        return None
    if rel.parts and '..' not in rel.parts:
        return base, rel.as_posix()
    return None


def builds_rel(root: Path | str, start: Path | None = None, env: dict[str, str] | None = None) -> str | None:
    """ROOT relative to this host's builds tree (builds_anchor), the part a WIP root
    shares with its counterpart on every other host (release-common.sh
    release_remote_wip_rel). None when ROOT is in no configured builds tree."""
    found = builds_anchor(root, start=start, env=env)
    return found[1] if found else None


def remote_wip_root(root: Path | str, start: Path | None = None, env: dict[str, str] | None = None) -> str:
    """ROOT as a Spark or seed names it, ``~/<REMOTE_CACHE_ROOT>/builds/<rel>`` for
    that host to expand against its own home. ValueError when ROOT has no remote
    counterpart."""
    rel = builds_rel(root, start=start, env=env)
    if rel is None:
        raise ValueError(f'WIP root {root} is not under {builds_root(start=start, env=env)}, so it names no root on a Spark or seed')
    return f'~/{REMOTE_CACHE_ROOT}/builds/{rel}'
