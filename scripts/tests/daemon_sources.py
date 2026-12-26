"""Helpers locating Rust sources across the split cuteafd-daemon workspace crates."""
from __future__ import annotations

from pathlib import Path

FAMILY_CRATES: dict[str, str] = {
    "deepseek_v4": "cuteafd-family-deepseek-v4",
    "deepseek_v41": "cuteafd-family-deepseek-v41",
    "ergo": "cuteafd-family-ergo",
    "ernie55_flash": "cuteafd-family-ernie55-flash",
    "glm5": "cuteafd-family-glm5",
    "glm5_flash": "cuteafd-family-glm5-flash",
    "hy4": "cuteafd-family-hy4",
    "hy4_common": "cuteafd-family-hy4",
    "hy4_flash": "cuteafd-family-hy4",
    "inkling2": "cuteafd-family-inkling2",
    "inkling2_mini": "cuteafd-family-inkling2",
    "kimi_k3": "cuteafd-family-kimi-k3",
    "lfm3": "cuteafd-family-lfm3",
    "ling3": "cuteafd-family-ling3",
    "ling33": "cuteafd-family-ling33",
    "mimo_v2": "cuteafd-family-mimo-v2",
    "minimax_m3": "cuteafd-family-minimax-m3",
    "muse_spark": "cuteafd-family-muse-spark",
    "qwen3_5": "cuteafd-family-qwen3-5",
    "qwen4": "cuteafd-family-qwen4",
    "step5": "cuteafd-family-step5",
}


def shared_dir(root: Path) -> Path:
    return root / "rust/crates/cuteafd-daemon-shared/src/shared"


def family_dir(root: Path, family: str) -> Path:
    return root / "rust/crates" / FAMILY_CRATES[family] / "src/families" / family


def all_family_dirs(root: Path) -> list[Path]:
    return [family_dir(root, family) for family in sorted(FAMILY_CRATES)]


def daemon_src_roots(root: Path) -> list[Path]:
    crates = root / "rust/crates"
    roots = [
        crates / "cuteafd-daemon/src",
        crates / "cuteafd-daemon-shared/src",
    ]
    for crate_name in sorted(set(FAMILY_CRATES.values())):
        roots.append(crates / crate_name / "src")
    return roots


def daemon_rs_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for src_root in daemon_src_roots(root):
        files.extend(sorted(src_root.rglob("*.rs")))
    return files
