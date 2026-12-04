//! Export offline per-object source tables for the shared native launcher.
use anyhow::{ensure, Context, Result};
use cuteafd_loader::placement::families::qwen4::moe_experts::programs::OfflinePrograms;
use rustix::fs::{renameat_with, RenameFlags, CWD};
use std::path::{Path, PathBuf};

fn main() -> Result<()> {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [index, root, dest] = args.as_slice() else {
        anyhow::bail!("usage: qwen4_moe_declare_aot NATIVE_INDEX OBJECT_ROOT NEW_OUTPUT_DIR")
    };
    ensure!(!dest.exists(), "{} already exists", dest.display());
    let parent = dest.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let staging = tempfile::tempdir_in(parent)?;
    let package = staging.path().join("declarations");
    std::fs::create_dir(&package)?;
    OfflinePrograms::open(index, root)?.write_source_declarations(&package)?;
    renameat_with(CWD, &package, CWD, dest, RenameFlags::NOREPLACE).context("publish source declarations")?;
    Ok(())
}
