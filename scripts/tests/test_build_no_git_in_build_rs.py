"""Regression guard for #744: keep git and commit identity out of Rust build scripts.

No `rust/**/build.rs` may shell out to `git`, watch `.git` paths, read
`BUILD_IDENTITY.json` / `.cuteafd-source-revision`, or bake `CUTEAFD_BUILD_COMMIT`,
`CUTEAFD_BUILD_DIRTY`, or `CUTEAFD_BUILD_REMOTE` into compiled artifacts.
Packaging writes `COMPILER_PROVENANCE.json` unconditionally beside WIP artifacts,
and runtime code reads it via `cuteafd_core::build_identity()`.
"""
from __future__ import annotations

from pathlib import Path
import json
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RUST_ROOT = ROOT / "rust"

FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("git invocation", re.compile(r'["\']git["\']|Command::new\(\s*"git"')),
    ("git subcommand or flag", re.compile(r"--git-path|rev-parse|--porcelain")),
    (".git path reference", re.compile(r"(?:/\.git\b|\.git/|\b\.git\b)")),
    ("rerun-if-changed on .git", re.compile(r"cargo:rerun-if-changed=[^\n]*\.git")),
    ("baked build commit/dirty/remote", re.compile(r"CUTEAFD_BUILD_(?:COMMIT|DIRTY|REMOTE)")),
    ("checkout identity file read", re.compile(r"BUILD_IDENTITY\.json|\.cuteafd-source-revision")),
)


def strip_rust_comments(source: str) -> str:
    """Remove Rust line and (nested) block comments while preserving string literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    block_depth = 0
    while i < n:
        if block_depth > 0:
            if source.startswith("/*", i):
                block_depth += 1
                i += 2
            elif source.startswith("*/", i):
                block_depth -= 1
                i += 2
            else:
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        if source.startswith("//", i):
            nl = source.find("\n", i)
            if nl == -1:
                break
            out.append("\n")
            i = nl + 1
            continue
        if source.startswith("/*", i):
            block_depth = 1
            i += 2
            continue
        if source[i] == "'":
            if i + 2 < n and source[i + 1] != "\\" and source[i + 2] == "'":
                out.append(source[i : i + 3])
                i += 3
                continue
            if i + 3 < n and source[i + 1] == "\\" and source[i + 3] == "'":
                out.append(source[i : i + 4])
                i += 4
                continue
        if source[i] == '"':
            out.append('"')
            i += 1
            while i < n:
                ch = source[i]
                out.append(ch)
                i += 1
                if ch == "\\" and i < n:
                    out.append(source[i])
                    i += 1
                elif ch == '"':
                    break
            continue
        if source[i] == "r":
            j = i + 1
            while j < n and source[j] == "#":
                j += 1
            if j < n and source[j] == '"':
                hashes = j - (i + 1)
                out.append(source[i : j + 1])
                i = j + 1
                closer = '"' + "#" * hashes
                end = source.find(closer, i)
                if end == -1:
                    out.append(source[i:])
                    break
                out.append(source[i : end + len(closer)])
                i = end + len(closer)
                continue
        out.append(source[i])
        i += 1
    return "".join(out)


def find_violations(source: str) -> list[str]:
    code = strip_rust_comments(source)
    return [label for label, pattern in FORBIDDEN_PATTERNS if pattern.search(code)]


def test_no_build_rs_reads_git_or_bakes_commit_identity() -> None:
    scripts = sorted(
        path for path in RUST_ROOT.rglob("build.rs")
        if "target" not in path.relative_to(RUST_ROOT).parts
    )
    rel_paths = [path.relative_to(ROOT).as_posix() for path in scripts]
    for expected in (
        "rust/crates/cuteafd-daemon/build.rs",
        "rust/crates/cuteafd-bench/build.rs",
        "rust/crates/cuteafd-ffi/build.rs",
    ):
        assert expected in rel_paths, f"missing expected build script {expected}; saw {rel_paths}"

    for path in scripts:
        violations = find_violations(path.read_text(encoding="utf-8"))
        assert not violations, (
            f"{path.relative_to(ROOT)} violates #744 (no git or baked commit/dirty in build.rs): "
            f"{violations}"
        )


def test_scanner_catches_every_forbidden_build_rs_pattern() -> None:
    bad_cases = [
        ('fn main() { Command::new("git").args(["rev-parse", "HEAD"]); }', "git invocation"),
        ('fn main() { println!("cargo:rerun-if-changed=../../.git/HEAD"); }', "rerun-if-changed on .git"),
        ('fn main() { println!("cargo:rustc-env=CUTEAFD_BUILD_COMMIT=deadbeef"); }', "baked build commit/dirty/remote"),
        ('fn main() { println!("cargo:rustc-env=CUTEAFD_BUILD_DIRTY=0"); }', "baked build commit/dirty/remote"),
        ('fn main() { println!("cargo:rustc-env=CUTEAFD_BUILD_REMOTE=origin"); }', "baked build commit/dirty/remote"),
        ('fn main() { let _ = std::fs::read_to_string("BUILD_IDENTITY.json"); }', "checkout identity file read"),
        ('fn main() { let _ = std::fs::read_to_string(".cuteafd-source-revision"); }', "checkout identity file read"),
        ('fn main() { let _ = Command::new("x").arg("--git-path"); }', "git subcommand or flag"),
    ]
    for snippet, expected in bad_cases:
        hits = find_violations(snippet)
        assert expected in hits, f"expected {expected!r} for {snippet!r}, got {hits!r}"

    clean = (
        '// Never invoke "git" or emit CUTEAFD_BUILD_COMMIT or watch .git/HEAD.\n'
        '/* Also ignore nested /* CUTEAFD_BUILD_DIRTY */ comments. */\n'
        'fn main() {\n'
        '    println!("cargo:rerun-if-changed=build.rs");\n'
        '    println!("cargo:rustc-env=CUTEAFD_BUILD_TOOLCHAIN=rustc 1.98.1");\n'
        '}\n'
    )
    assert find_violations(clean) == []


def test_wip_artifacts_write_compiler_provenance_unconditionally(tmp_path: Path) -> None:
    script = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text(encoding="utf-8")
    assert "write-compiler-provenance.py" in script
    assert 'rm -f "$output_dir/COMPILER_PROVENANCE.json"' not in script
    # The provenance writer must run for every non-export phase and replace atomically
    # via a sibling temp file + mv (never in-place overwrite over a cp -al hardlink).
    match = re.search(
        r'if \[\[ "\$\{phase:-all\}" != export \]\]; then\n'
        r'(?:\s*#[^\n]*\n)*'
        r'\s*prov_tmp="\$\(mktemp "\$output_dir/\.COMPILER_PROVENANCE\.json\.XXXXXX"\)"\n'
        r'\s*if ! python3 "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)/write-compiler-provenance\.py" \\\n'
        r'\s*"\$source_dir" "\$output_dir/cuteafd" "\$prov_tmp"; then\n'
        r'\s*rm -f "\$prov_tmp"\n'
        r'\s*exit 1\n'
        r'\s*fi\n'
        r'\s*chmod 0644 "\$prov_tmp"\n'
        r'\s*mv -f "\$prov_tmp" "\$output_dir/COMPILER_PROVENANCE\.json"\n'
        r'fi',
        script,
    )
    assert match is not None, (
        "build-wip-artifacts.sh must write COMPILER_PROVENANCE.json unconditionally and atomically "
        "(sibling mktemp + mv -f) when phase != export"
    )

    # Execute the exact atomic replacement sequence with kache unset and a pre-existing
    # hardlinked sibling slot file: the sibling must stay untouched and the new file must
    # carry the fresh source identity with kache_mode=disabled.
    source_dir = tmp_path / "src"
    output_dir = tmp_path / "out"
    sibling_dir = tmp_path / "sibling"
    source_dir.mkdir()
    output_dir.mkdir()
    sibling_dir.mkdir()
    (source_dir / "BUILD_IDENTITY.json").write_text(
        json.dumps({"remote": "https://example.invalid/cuteafd", "commit": "b" * 40, "dirty": False}) + "\n",
        encoding="utf-8",
    )
    fake_bin = output_dir / "cuteafd"
    fake_bin.write_bytes(b"fake-elf")
    sibling_prov = sibling_dir / "COMPILER_PROVENANCE.json"
    sibling_prov.write_text('{"schema":1,"source":{"commit":"old","dirty":false}}\n', encoding="utf-8")
    target_prov = output_dir / "COMPILER_PROVENANCE.json"
    os.link(sibling_prov, target_prov)
    old_ino = sibling_prov.stat().st_ino

    clean_env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("CUTEAFD_KACHE")
    }
    proc = subprocess.run(
        [
            "bash", "-euo", "pipefail", "-c",
            'prov_tmp="$(mktemp "$2/.COMPILER_PROVENANCE.json.XXXXXX")"\n'
            'if ! "$4" "$3" "$1" "$2/cuteafd" "$prov_tmp"; then rm -f "$prov_tmp"; exit 1; fi\n'
            'chmod 0644 "$prov_tmp"\n'
            'mv -f "$prov_tmp" "$2/COMPILER_PROVENANCE.json"\n',
            "_",
            str(source_dir),
            str(output_dir),
            str(ROOT / "scripts/build/write-compiler-provenance.py"),
            sys.executable,
        ],
        env=clean_env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert sibling_prov.stat().st_ino == old_ino
    assert json.loads(sibling_prov.read_text(encoding="utf-8"))["source"]["commit"] == "old"
    assert target_prov.stat().st_ino != old_ino
    written = json.loads(target_prov.read_text(encoding="utf-8"))
    assert written["schema"] == 1
    assert written["kache_mode"] == "disabled"
    assert written["source"] == {"remote": "https://example.invalid/cuteafd", "commit": "b" * 40, "dirty": False}
