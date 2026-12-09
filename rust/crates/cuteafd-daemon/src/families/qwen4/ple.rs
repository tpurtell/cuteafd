//! The PLE n-gram table (`ple.ple_embedding.ngram_embedding.shard_*`): 128
//! shards per publication, BF16 or E4M3 with one BF16 scale. The payload
//! extent comes from stored headers (not the hash range). Token ids hash to
//! rows on the host (`NgramHasher`), 16
//! per token; the `qwen4_ple_*` program gathers `table[ids]`.
//!
//! Shards stay mapped; each step gathers rows into a shared pinned token-table pipeline.
use crate::shared::mapped_table::MappedTableDevice;
use anyhow::{ensure, Result};
use cuteafd_core::DType;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader::plan::checkpoint::Checkpoint;
use cuteafd_loader::families::qwen4::{NgramHasher, Qwen4Config};
use std::time::Instant;

pub(crate) struct PleTable<'a> {
    mapped: MappedTableDevice<'a>,
    /// The table pipeline and its layer's target-arena scale share this device.
    pub device: i32,
    pub fp8: bool,
    pub rows: usize,
    pub row_bytes: usize,
    pub hasher: NgramHasher,
}

impl<'a> PleTable<'a> {
    pub fn mapped(&self) -> &MappedTableDevice<'a> {
        &self.mapped
    }

    /// Token rows per admitted prefill wave and per decode/verify step.
    pub fn load(library: &'a NativeLibrary, checkpoint: &Checkpoint, cfg: &Qwen4Config, layer: usize,
        prefill_rows: usize, prefill_slots: usize, decode_rows: usize,
        admitted: Option<&cuteafd_loader::formats::mapped_preload::MappedPlacement>) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("ple");
        let _operation = cuteafd_ffi::memory_ledger::load_diagnostic::operation("ple-mapping");
        let loader = super::weights::Qwen4Loader { library, checkpoint,
            fp8_projections: cuteafd_loader::families::qwen4::resident::Fp8Projections::NONE,
            fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax, stream: std::ptr::null_mut(),
            dense: std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::mount(library)), arenas: None };
        let prefix = format!("{}layers.{layer}.ple.ple_embedding.", super::weights::PREFIX);
        let hasher = NgramHasher::from_checkpoint(checkpoint, cfg, layer)?;
        // The shards, in row order.
        let mut shards = Vec::new();
        for shard in 0.. {
            let name = format!("{prefix}ngram_embedding.shard_{shard}.weight");
            let Ok(tensor) = loader.tensor(&name) else { break };
            shards.push(tensor);
        }
        ensure!(!shards.is_empty(), "no PLE table shards under {prefix}");
        let dtype = shards[0].meta.dtype.clone();
        let fp8 = match dtype {
            DType::Bf16 => false,
            DType::F8E4M3 => true,
            other => anyhow::bail!("PLE table dtype {other:?} is not BF16 or E4M3"),
        };
        ensure!(shards[0].meta.shape.len() == 2, "PLE table requires rank-two shards");
        let width = shards[0].meta.shape[1];
        ensure!(width * cfg.ple_rows() == cfg.ple_dim, "PLE rows of {width} do not tile {}", cfg.ple_dim);
        ensure!(shards.iter().all(|s| s.meta.dtype == dtype && s.meta.shape.len() == 2 && s.meta.shape[1] == width),
            "PLE shards disagree on dtype or width");
        let rows: usize = shards.iter().map(|s| s.meta.shape[0]).sum();
        ensure!(rows as i64 >= hasher.rows(), "PLE table has {rows} rows, the hash addresses {}", hasher.rows());
        let row_bytes = width * if fp8 { 1 } else { 2 };
        let total = rows * row_bytes;
        let device = library.cuda_get_device()?;
        let started = Instant::now();
        let tensors: Vec<_> = shards.iter().map(|s| (s.shard.as_str(), &s.meta)).collect();
        // SAFETY: checkpoint snapshots are immutable while the server runs.
        let mapped = unsafe { cuteafd_loader::MappedTable::from_tensors(&checkpoint.snapshot, &tensors)? };
        ensure!(mapped.row_bytes() == row_bytes && mapped.rows() as usize == rows, "mapped PLE table geometry");
        if let Some(admitted) = admitted {
            ensure!(admitted.mapped == 1 && admitted.preloaded == 0
                && admitted.preloaded_bytes == 0 && admitted.table_bytes == mapped.bytes(),
                "mapped PLE extent disagrees with admission");
        }
        let mapped = MappedTableDevice::new(library, "ple", mapped, prefill_rows * cfg.ple_rows(),
            prefill_slots, decode_rows * cfg.ple_rows(), cfg.ple_rows())?;
        tracing::info!(gib = total as f64 / (1u64 << 30) as f64, fp8, parts = shards.len(),
            elapsed_ms = started.elapsed().as_millis() as u64, "PLE n-gram table ready");
        cuteafd_bench::context::set_mapped_placement(admitted.cloned().unwrap_or_else(||
            cuteafd_loader::formats::mapped_preload::MappedPlacement::resolve(
                cfg.ple_layers.len(), 0, 0, cuteafd_loader::formats::mapped_preload::DEFAULT_CAP_BYTES, 0)));
        Ok(Self { mapped, device, fp8, rows, row_bytes, hasher })
    }
}
