//! Private BF16 qualification only: require a real paired native artifact
//! and its matching program manifest, not a config/env capability assertion.
use anyhow::{Context, Result, ensure};
use cuteafd_core::DsparkRingKvLayout;
use cuteafd_ffi::NativeLibrary;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::{Path, PathBuf}};

pub struct Bundle {
    pub native: PathBuf,
    pub manifest: PathBuf,
}

fn sealed_file(root: &Path, seal: &str, path: &Path) -> Result<PathBuf> {
    let canonical = path.canonicalize().with_context(|| format!("qualification artifact {}", path.display()))?;
    let relative = canonical.strip_prefix(root).context("qualification artifact escaped its bundle")?;
    // The WIP builder seals canonical relative filenames with sha256sum.
    let relative = relative.to_str().context("non-UTF8 qualification artifact path")?;
    let mut records = seal.lines().filter_map(|line| line.split_once("  ")).filter(|(_, name)| *name == relative);
    let (expected, _) = records.next().context("qualification artifact absent from ARTIFACT_SHA256SUMS")?;
    ensure!(records.next().is_none() && expected.len() == 64, "invalid or duplicate qualification seal entry");
    let mut file = File::open(&canonical)?;
    let mut hash = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 { break; }
        hash.update(&buf[..n]);
    }
    ensure!(format!("{:x}", hash.finalize()) == expected, "qualification artifact hash mismatch: {}", relative);
    Ok(canonical)
}

impl Bundle {
    /// Verify the local trusted build bundle, actual host-ISA-selected DSO
    /// and linked static program table. No CUDA launch or device query.
    pub fn verify(root: &Path) -> Result<Self> {
        let root = root.canonicalize().context("private ERNIE qualification bundle")?;
        let seal = std::fs::read_to_string(root.join("ARTIFACT_SHA256SUMS")).context("private ERNIE qualification seal")?;
        let native = sealed_file(&root, &seal, &root.join("libcuteafd_native.so"))?;
        let manifest = sealed_file(&root, &seal, &root.join("PROGRAMS.json"))?;
        let actual = cuteafd_ffi::host_isa::native_library(&native);
        let actual = if actual == native { native.clone() } else { sealed_file(&root, &seal, &actual)? };
        let header: serde_json::Value = serde_json::from_reader(File::open(&manifest)?)?;
        cuteafd_loader::families::ernie55_flash::programs::validate_coordinator_source(&header)?;
        let names = header["programs"].as_array().context("qualification program inventory")?.iter()
            .filter_map(|p| p["name"].as_str().filter(|name| name.starts_with("ernie55")).map(str::to_owned))
            .collect::<Vec<_>>();
        ensure!(!names.is_empty(), "qualification manifest has no ERNIE programs");
        // SAFETY: explicit local private build artifacts, verified against their
        // exact seal before loading. Program table inspection is host-only.
        let library = unsafe { NativeLibrary::load_for_experts(&native, cuteafd_core::ExpertGeometry::ERNIE55_FLASH)? };
        ensure!(library.loaded_path().canonicalize()? == actual, "qualification native selection changed");
        library.require_ernie_draft_ring(DsparkRingKvLayout::Fp8)?;
        library.require_ernie_draft_ring(DsparkRingKvLayout::Bf16)?;
        library.programs()?.with_selected_manifest_value(header, &names)?;
        Ok(Self { native, manifest })
    }

    pub fn require_paths(&self, native: &Path, manifest: &Path) -> Result<()> {
        ensure!(native.canonicalize()? == self.native && manifest.canonicalize()? == self.manifest,
            "ERNIE qualification launcher must use the exact sealed native library and manifest");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seal_must_cover_exact_file_and_content() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().canonicalize()?;
        let path = root.join("PROGRAMS.json");
        std::fs::write(&path, b"header bytes")?;
        let hash = format!("{:x}", Sha256::digest(b"header bytes"));
        let seal = format!("{hash}  PROGRAMS.json\n");
        assert_eq!(sealed_file(&root, &seal, &path)?, path);
        assert!(sealed_file(&root, "", &path).is_err());
        assert!(sealed_file(&root, &format!("{seal}{seal}"), &path).is_err());
        std::fs::write(&path, b"changed header")?;
        assert!(sealed_file(&root, &seal, &path).is_err());
        assert!(Bundle::verify(&root).is_err());
        Ok(())
    }
}
