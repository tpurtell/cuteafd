//! Runtime source-tree locators for cross-crate contract tests.
//!
//! Uses runtime `std::fs::read_to_string` instead of cross-crate `include_str!`
//! so edits to one family crate never enter another crate's rustc `dep-info`.
use std::path::PathBuf;

/// All model family module directories and their owning workspace crate names.
pub const FAMILY_CRATES: &[(&str, &str)] = &[
    ("deepseek_v4", "cuteafd-family-deepseek-v4"),
    ("deepseek_v41", "cuteafd-family-deepseek-v41"),
    ("ergo", "cuteafd-family-ergo"),
    ("ernie55_flash", "cuteafd-family-ernie55-flash"),
    ("glm5", "cuteafd-family-glm5"),
    ("glm5_flash", "cuteafd-family-glm5-flash"),
    ("glm54", "cuteafd-family-glm54"),
    ("hy4", "cuteafd-family-hy4"),
    ("hy4_common", "cuteafd-family-hy4"),
    ("hy4_flash", "cuteafd-family-hy4"),
    ("inkling2", "cuteafd-family-inkling2"),
    ("inkling2_mini", "cuteafd-family-inkling2"),
    ("kimi_k3", "cuteafd-family-kimi-k3"),
    ("lfm3", "cuteafd-family-lfm3"),
    ("ling3", "cuteafd-family-ling3"),
    ("ling33", "cuteafd-family-ling33"),
    ("mimo_v2", "cuteafd-family-mimo-v2"),
    ("minimax_m3", "cuteafd-family-minimax-m3"),
    ("muse_glimmer", "cuteafd-family-muse-glimmer"),
    ("muse_spark", "cuteafd-family-muse-spark"),
    ("nemochonk", "cuteafd-family-nemochonk"),
    ("qwen3_5", "cuteafd-family-qwen3-5"),
    ("qwen4", "cuteafd-family-qwen4"),
    ("step5", "cuteafd-family-step5"),
];

/// The `rust/crates` directory containing every workspace crate.
pub fn crates_dir() -> PathBuf {
    cuteafd_core::paths::repo_root().join("rust/crates")
}

/// Owning workspace crate directory name for a family module id.
pub fn family_crate_name(family: &str) -> &'static str {
    FAMILY_CRATES
        .iter()
        .find(|(id, _)| *id == family)
        .map(|(_, krate)| *krate)
        .unwrap_or_else(|| panic!("unknown family crate for {family:?}"))
}

/// Source directory for a family (`rust/crates/cuteafd-family-*/src/families/<family>`).
pub fn family_src_dir(family: &str) -> PathBuf {
    crates_dir()
        .join(family_crate_name(family))
        .join("src/families")
        .join(family)
}

/// Source directory for `cuteafd-daemon-shared/src/shared`.
pub fn shared_src_dir() -> PathBuf {
    crates_dir().join("cuteafd-daemon-shared/src/shared")
}

/// Source directory for `cuteafd-daemon/tests/fixtures`.
pub fn daemon_fixtures_dir() -> PathBuf {
    crates_dir().join("cuteafd-daemon/tests/fixtures")
}

/// Read a Rust source file inside a family module at test runtime.
pub fn read_family_source(family: &str, relative: &str) -> String {
    let path = family_src_dir(family).join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Read a Rust source file inside `shared/` at test runtime.
pub fn read_shared_source(relative: &str) -> String {
    let path = shared_src_dir().join(relative);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// Every `(family_id, src_dir)` pair across all family crates.
pub fn all_family_src_dirs() -> Vec<(&'static str, PathBuf)> {
    FAMILY_CRATES
        .iter()
        .map(|&(id, krate)| (id, crates_dir().join(krate).join("src/families").join(id)))
        .collect()
}
