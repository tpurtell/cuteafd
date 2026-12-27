//! Startup identity from the checkpoint's own inventories, never local paths.
use super::{CheckpointFormat, MAX_JSON_BYTES};
use anyhow::{ensure, Context, Result};
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointIdentity {
    pub fingerprint: String,
}

fn hash_file(hash: &mut Sha256, snapshot: &Path, name: &str, header_only: bool) -> Result<()> {
    let mut file =
        File::open(snapshot.join(name)).with_context(|| format!("checkpoint identity {name}"))?;
    let length = if header_only {
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let length = u64::from_le_bytes(size);
        ensure!(
            length
                .checked_add(8)
                .is_some_and(|end| end <= file.metadata().map(|m| m.len()).unwrap_or(0)),
            "truncated checkpoint identity header {name}"
        );
        length
    } else {
        file.metadata()?.len()
    };
    ensure!(
        length <= MAX_JSON_BYTES,
        "checkpoint identity {name} exceeds header limit"
    );
    hash.update((name.len() as u64).to_le_bytes());
    hash.update(name.as_bytes());
    hash.update(length.to_le_bytes());
    let mut limited = (&mut file).take(length);
    let mut buffer = [0; 64 * 1024];
    let mut read = 0;
    loop {
        let count = limited.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        read += count as u64;
        hash.update(&buffer[..count]);
    }
    ensure!(
        read == length,
        "checkpoint identity {name} changed while reading"
    );
    if !header_only {
        ensure!(
            file.metadata()?.len() == length,
            "checkpoint identity {name} changed while reading"
        );
    }
    Ok(())
}

impl CheckpointIdentity {
    /// Compute a stable identity from the checkpoint's configuration and index headers.
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        Self::from_view(&super::CheckpointView::select(snapshot, super::CoreView::Original)?)
    }

    pub fn from_view(view: &super::CheckpointView) -> Result<Self> {
        let snapshot = view.snapshot();
        let format = CheckpointFormat::detect_view(view)?;
        let mut hash = Sha256::new();
        hash.update(view.fingerprint().as_bytes());
        hash.update(b"cuteafd-checkpoint-identity-v2\0");

        if format == CheckpointFormat::HfSingle {
            hash_file(&mut hash, snapshot, "model.safetensors", true)?;
        }
        Ok(Self {
            fingerprint: format!("{:x}", hash.finalize()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn hf_single_identity_reads_header_not_payload() {
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("config.json"), b"{}").unwrap();
        crate::plan::testing::write_safetensors(
            &root.path().join("model.safetensors"),
            &[crate::plan::testing::t("weight", "BF16", &[2])],
        );
        let first = CheckpointIdentity::from_snapshot(root.path()).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(root.path().join("model.safetensors"))
            .unwrap();
        file.write_all(&[1; 8]).unwrap();
        assert_eq!(
            first,
            CheckpointIdentity::from_snapshot(root.path()).unwrap()
        );
        crate::plan::testing::write_safetensors(
            &root.path().join("model.safetensors"),
            &[crate::plan::testing::t("weight", "BF16", &[4])],
        );
        assert_ne!(
            first,
            CheckpointIdentity::from_snapshot(root.path()).unwrap()
        );
    }
}
