//! Coordinator tensor reads through the standard checkpoint inventory: one
//! header-located positional read per tensor, checked against the index.
//! Routed expert payloads stay on the Spark loading path.
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::LoadedTensor;
use cuteafd_loader_placement::plan::{checkpoint::CheckpointTensor, Checkpoint};
use std::{os::unix::fs::FileExt, path::Path};

fn lookup<'a>(checkpoint: &'a Checkpoint, name: &str) -> Result<&'a CheckpointTensor> {
    let at = checkpoint.tensors.binary_search_by(|tensor| tensor.meta.name.as_str().cmp(name))
        .map_err(|_| anyhow::anyhow!("coordinator checkpoint lacks {name}"))?;
    let tensor = &checkpoint.tensors[at];
    ensure!(checkpoint.weight_map.get(name) == Some(&tensor.shard),
        "tensor header differs from checkpoint index: {name}");
    Ok(tensor)
}

/// Read a BF16 tensor directly into its exact packed arena slot.
pub(crate) fn read_bf16_into(checkpoint: &Checkpoint, name: &str, dst: &mut [u8]) -> Result<()> {
    let tensor = lookup(checkpoint, name)?;
    ensure!(tensor.meta.dtype == cuteafd_core::DType::Bf16,
        "tensor {name:?} has dtype {:?}, expected BF16", tensor.meta.dtype);
    read_into(checkpoint, tensor, &checkpoint.snapshot.join(&tensor.shard), dst)
}

fn read_into(checkpoint: &Checkpoint, tensor: &CheckpointTensor, path: &Path, dst: &mut [u8]) -> Result<()> {
    let name = tensor.meta.name.as_str();
    ensure!(tensor.meta.byte_length == dst.len() as u64,
        "tensor {name:?} has {} bytes, expected {}", tensor.meta.byte_length, dst.len());
    std::fs::File::open(path)?.read_exact_at(dst, tensor.meta.byte_offset)
        .with_context(|| format!("reading coordinator tensor {name}"))?;
    if let Some(checksums) = checkpoint.dense_block_checksums(name)? {
        checksums.verify_rows(0, dst)?;
    }
    Ok(())
}

pub fn read_tensor(checkpoint: &Checkpoint, name: &str) -> Result<LoadedTensor> {
    let tensor = lookup(checkpoint, name)?;
    let metadata = &tensor.meta;
    let bytes = usize::try_from(metadata.byte_length).context("tensor extent exceeds host address space")?;
    let source_path = checkpoint.snapshot.join(&tensor.shard);
    // Only the allocating path owns a new tensor. Arena reads retain their caller’s label.
    cuteafd_ffi::memory_ledger::tensor(name);
    let mut bytes = vec![0; bytes];
    let started = std::time::Instant::now();
    read_into(checkpoint, tensor, &source_path, &mut bytes)?;
    Ok(LoadedTensor { info: cuteafd_core::TensorInfo { name: name.into(), file: tensor.shard.clone(),
        dtype: metadata.dtype.clone(), shape: metadata.shape.clone(), byte_offset: metadata.byte_offset,
        byte_length: metadata.byte_length, role: cuteafd_core::TensorRole::Other, layer_id: None,
        expert_id: None, is_quantization_metadata: false }, source_path, bytes,
        elapsed_micros: started.elapsed().as_micros(), sha256: String::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::testing::{t, write_safetensors};

    #[test]
    fn packed_bf16_requires_exact_indexed_tensor() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        std::fs::write(root.join("config.json"), r#"{"model_type":"qwen3_asr"}"#)?;
        write_safetensors(&root.join("model.safetensors"), &[
            t("a.weight", "F32", &[2]), t("b.weight", "BF16", &[4]),
        ]);
        let mut src = Checkpoint::open(root)?;
        let mut slot = [0xff; 8];
        read_bf16_into(&src, "b.weight", &mut slot)?;
        assert_eq!(slot.as_slice(), read_tensor(&src, "b.weight")?.bytes);
        assert!(read_bf16_into(&src, "a.weight", &mut slot).is_err());
        assert!(read_bf16_into(&src, "b.weight", &mut slot[..6]).is_err());
        assert!(read_bf16_into(&src, "missing", &mut slot).is_err());
        src.weight_map.insert("b.weight".into(), "other.safetensors".into());
        assert!(read_bf16_into(&src, "b.weight", &mut slot).is_err());
        Ok(())
    }
}
