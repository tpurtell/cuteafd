"""Helpers locating Rust sources across the split cuteafd-loader workspace crates."""
from __future__ import annotations

from pathlib import Path

FOUNDATION_CRATES: tuple[str, ...] = (
    "cuteafd-loader-io",
    "cuteafd-loader-placement",
    "cuteafd-loader-plan",
)

FAMILY_CRATES: dict[str, str] = {
    "deepseek": "cuteafd-loader-deepseek",
    "deepseek_v4": "cuteafd-loader-deepseek",
    "deepseek_v41": "cuteafd-loader-deepseek",
    "ergo": "cuteafd-loader-ergo",
    "ernie55_flash": "cuteafd-loader-ernie55-flash",
    "glm5": "cuteafd-loader-glm5",
    "mistral_large4": "cuteafd-loader-glm5",
    "glm5_flash": "cuteafd-loader-glm5-flash",
    "glm54": "cuteafd-loader-glm54",
    "hy4": "cuteafd-loader-hy4",
    "hy4_common": "cuteafd-loader-hy4",
    "hy4_flash": "cuteafd-loader-hy4",
    "inkling2": "cuteafd-loader-inkling2",
    "inkling2_mini": "cuteafd-loader-inkling2",
    "kimi_k3": "cuteafd-loader-kimi-k3",
    "lfm3": "cuteafd-loader-lfm3",
    "ling3": "cuteafd-loader-ling3",
    "ling33": "cuteafd-loader-ling33",
    "mimo_v2": "cuteafd-loader-mimo-v2",
    "minimax_m3": "cuteafd-loader-minimax-m3",
    "muse_glimmer": "cuteafd-loader-muse-glimmer",
    "muse_spark": "cuteafd-loader-muse-spark",
    "qwen3_5": "cuteafd-loader-qwen3-5",
    "qwen4": "cuteafd-loader-qwen4",
    "step5": "cuteafd-loader-step5",
}


def loader_crate_src(root: Path, crate_name: str) -> Path:
    return root / "rust/crates" / crate_name / "src"


def loader_family_src(root: Path, family: str) -> Path:
    return loader_crate_src(root, FAMILY_CRATES[family])


def loader_src_roots(root: Path) -> list[Path]:
    crates = root / "rust/crates"
    roots = [crates / "cuteafd-loader/src"]
    for crate_name in FOUNDATION_CRATES:
        roots.append(crates / crate_name / "src")
    for crate_name in sorted(set(FAMILY_CRATES.values())):
        roots.append(crates / crate_name / "src")
    return roots


def loader_rs_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for src_root in loader_src_roots(root):
        files.extend(sorted(src_root.rglob("*.rs")))
    return files


def loader_plan_rs_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for src_root in loader_src_roots(root):
        plan_dir = src_root / "plan"
        if plan_dir.is_dir():
            files.extend(sorted(plan_dir.rglob("*.rs")))
    return files
