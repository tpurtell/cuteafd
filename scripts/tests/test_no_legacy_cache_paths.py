"""No tracked file names ~/.cache/cuteafd outside the persistent-store allowlist
(Council #36 Phase F).

Ephemeral state (builds, WIP roots and overlays, build-time compiler caches, gate venv, git
mirrors, tools, placement inputs) lives in peerswarm.state/caches. Only the
persistent stores stay in ~/.cache/cuteafd: fidelity, bench, console, instances,
and the serving kernel cache at the specific launch sites listed below.
Every other mention must be listed below with the reason it remains.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
LEGACY = re.compile(r"\.cache/cuteafd(?!/(?:fidelity|bench|console|instances)\b|/\{fidelity,bench,console,instances\})")
# The same path spelled as separate components ('.cache' / 'cuteafd', join(".cache")...).
SPLIT = re.compile(r"""["']\.cache["']\s*\)?\s*(?:/|,|\.join\()\s*["']cuteafd\b""")
GUARD = "scripts/tests/test_no_legacy_cache_paths.py"

# Recorded data, not code: published benchmark receipts, golden dataset records and
# prompt-corpus transcripts quote the paths that were current when they were made.
DATA_PREFIXES = ("benchmarks/", "set/", "rust/crates/cuteafd-bench/assets/corpus/")

# file -> line fragments that may still name the pre-PeerSwarm root, and why.
ALLOWED = {
    # The serving cache survives image changes. Keep the exception local to
    # its documented HOME fallback and tests, never build or WIP cache roots.
    "docs/options.md": ["`$HOME/.cache/cuteafd/kernels`"],
    "scripts/lib/release-common.sh": ['cache="$HOME/.cache/cuteafd/kernels"'],
    "scripts/tests/test_kernel_cache_mount.py": ['tmp_path / ".cache/cuteafd/kernels"'],
    "scripts/tests/test_run_family_dispatch.py": [
        'tmp_path / "home/.cache/cuteafd/kernels"',
        'tmp_path / "spark/.cache/cuteafd/kernels"',
    ],
    # The single name of the pre-move root. wip-cards teardown reads owner markers
    # and wip-run overlays that pre-move WIP slots left there on raptor and the
    # Sparks (Council #36 Phase E migrates or retires them).
    "scripts/lib/cuteafd_paths.py": ["LEGACY_REMOTE_CACHE_ROOT = '.cache/cuteafd'"],
    # Disk monitoring of pre-move leftovers. `peerswarm gc --remotes --targets --apply`
    # also deletes idle target/ dirs under every watch path, so never repoint a
    # serving Spark's entry at peerswarm.state; drop these lines only once Council #36
    # Phase E has emptied the old trees.
    "peerswarm.toml": ['extra_paths = ["~/.cache/cuteafd/builds"]', 'watch_paths = ["~/.cache/cuteafd/builds"]',
                       'watch_paths = ["~/Developer/cuteafd/peerswarm.state", "~/.cache/cuteafd/builds"]'],
    # --recreate retires a stopped pre-move container that still mounts its old /wip
    # root (78 on cassowary on 2026-11-30); everything else refuses that root.
    "wip.sh": ['"$(realpath -m -- "$HOME/.cache/cuteafd/builds")"/?*)',
               "a pre-PeerSwarm root under ~/.cache/cuteafd is only retired by --recreate"],
    # Read-only fallback to a busy Spark's pre-move idle-memory sample; boot-keyed,
    # so it goes stale at the next reboot or idle measurement.
    "scripts/launch/spark-memory-probe.py": ["PRE_MOVE_CACHE = Path('.cache/cuteafd/spark-idle-memory.json')"],
    # Proves the pre-move builds tree is never admitted as a build root.
    "rust/crates/cuteafd-core/src/paths.rs": ['let safe_legacy = home.join(".cache/cuteafd/builds");'],
    # Multi-host cache GC (#1048) sweeps pre-move legacy ~/.cache/cuteafd scraps
    # (G5/G8) while preserving fidelity, bench, console, and instances.
    "scripts/lib/cache_gc_host_agent.py": [
        "# 10. G5 / G6 / G8: Strictly guarded secondary roots (legacy ~/.cache/cuteafd, remote work/scratch,",
        "# 10a. G8a: Legacy ~/.cache/cuteafd/{builds,wip-run} (NEVER fidelity/ or builds/wip-* owner dirs).",
    ],
    "scripts/lib/cache_gc_multihost.py": [
        "DEFAULT_LEGACY_CACHE_ROOT = '~/.cache/cuteafd'",
    ],
    "scripts/tests/test_cache_gc_multihost.py": [
        "`~/.cache/cuteafd/{builds,wip-run}` even under Clean All (`older_than_hours=3`).",
        "# G8a: legacy ~/.cache/cuteafd/{builds,wip-run} (NEVER fidelity/, NEVER builds/wip-*, >=72h!)",
        '"""Review #3633 NIT 10: `/tmp` and `~/.cache/cuteafd` defaults apply for remote hosts even',
        "monkeypatch.setattr(mh, 'DEFAULT_LEGACY_CACHE_ROOT', '~/.cache/cuteafd')",
        "assert captured['cassowary']['legacy_cache_root'] == '~/.cache/cuteafd'",
    ],
}


def tracked_text_files():
    names = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True,
                           capture_output=True).stdout.decode().split("\0")
    for name in filter(None, names):
        path = ROOT / name
        if name.startswith(DATA_PREFIXES) or name == GUARD or not path.is_file() or path.is_symlink():
            continue  # data, or a submodule gitlink
        try:
            yield name, path.read_text()
        except UnicodeDecodeError:
            continue


def test_no_legacy_cache_root_outside_the_allowlist():
    stray = []
    for name, text in tracked_text_files():
        if ".cache" not in text:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if (LEGACY.search(line) or SPLIT.search(line)) and not any(fragment in line for fragment in ALLOWED.get(name, [])):
                stray.append(f"{name}:{number}: {line.strip()[:160]}")
    assert not stray, ("~/.cache/cuteafd holds only fidelity, bench, console and instances; "
                       "use peerswarm.state/caches (cuteafd_paths.cache_root, cuteafd_cache_root):\n"
                       + "\n".join(stray))


def test_allowlist_has_no_stale_entries():
    texts = dict(tracked_text_files())
    for name, fragments in ALLOWED.items():
        assert name in texts, name  # tracked, and not data
        for fragment in fragments:
            assert fragment in texts[name], f"{name}: allowlisted line is gone: {fragment}"
