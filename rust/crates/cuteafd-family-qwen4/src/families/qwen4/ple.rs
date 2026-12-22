//! The PLE n-gram table (`ple.ple_embedding.ngram_embedding.shard_*`): 128
//! shards per publication, BF16 or E4M3 with one BF16 scale. The payload
//! extent comes from stored headers (not the hash range). Token ids hash to
//! rows on the host (`NgramHasher`), 16
//! per token; the `qwen4_ple_*` program gathers `table[ids]`.
//!
//! Shards stay mapped locally (locked in memory after readiness while the host has room, with
//! optional `ENGRAM_WARM=on` background page-cache warm) or are
//! served over RDMA READ from Spark RemoteArenas (`ENGRAM_PLACEMENT=spark` / `auto`); each step
//! gathers rows into a shared pinned token-table pipeline.
use crate::shared::mapped_table::{MappedTableDevice, MappedTableSparkOptions};
use crate::shared::remote_arena_session::SparkEngramServingSession;
use anyhow::{ensure, Result};
use cuteafd_core::DType;
use cuteafd_core::memory_layout::{MemoryKind, Tag};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_io::formats::{mapped_lock::TableLock, mapped_warm::TableWarm};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_qwen4::placement::families::qwen4::host::{PleHost, QWEN4_ENGRAM_DECODE_LANES};
use cuteafd_loader_qwen4::{families::qwen4::NgramHasher, families::qwen4::Qwen4Config};
use std::sync::Arc;
use std::time::Instant;

/// Background page-cache warm reader threads for `ENGRAM_WARM=on` on local PLE placement.
pub const ENGRAM_WARM_READERS: usize = 8;

pub struct PleTable<'a> {
    mapped: MappedTableDevice<'a>,
    warm: Option<TableWarm>,
    /// Keeps a coordinator-served table in memory while the host has room.
    lock: Option<TableLock>,
    /// The table pipeline and its layer's target-arena scale share this device.
    pub device: i32,
    pub fp8: bool,
    pub rows: usize,
    pub row_bytes: usize,
    pub hasher: NgramHasher,
    engram_scratch_bytes: u64,
}

impl Drop for PleTable<'_> {
    fn drop(&mut self) {
        self.warm.take();
        self.lock.take();
        self.mapped.fail_and_drain_spark_reader("PleTable drop");
    }
}

impl<'a> PleTable<'a> {
    pub fn mapped(&self) -> &MappedTableDevice<'a> {
        &self.mapped
    }

    pub fn is_spark_backed(&self) -> bool {
        self.mapped.is_spark_backed()
    }

    pub fn has_warm(&self) -> bool {
        self.warm.is_some()
    }

    pub fn engram_scratch_bytes(&self) -> u64 {
        self.engram_scratch_bytes
    }

    pub fn fail_and_drain_spark_reader(&self, reason: &str) {
        self.mapped.fail_and_drain_spark_reader(reason);
    }

    /// Starts the background page-cache warm (`ENGRAM_WARM=on`) once `ready` holds.
    /// Fails closed if the table is Spark-backed or already warming.
    pub fn start_warm_with_ready(&mut self, ready: impl Fn() -> bool + Send + 'static) -> Result<()> {
        ensure!(
            !self.is_spark_backed(),
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        ensure!(self.warm.is_none(), "Qwen PLE warm already started");
        self.warm = Some(TableWarm::start(
            "qwen-ple",
            Arc::clone(self.mapped.token_table()),
            |table| vec![table.table()],
            ENGRAM_WARM_READERS,
            ready,
        )?);
        Ok(())
    }

    /// Token rows per admitted prefill wave and per decode/verify step (local placement, warm off).
    pub fn load(library: &'a NativeLibrary, checkpoint: &Checkpoint, cfg: &Qwen4Config, layer: usize,
        prefill_rows: usize, prefill_slots: usize, decode_rows: usize,
        admitted: Option<&cuteafd_loader_io::formats::mapped_preload::MappedPlacement>) -> Result<Self> {
        Self::load_with_options(
            library,
            checkpoint,
            cfg,
            layer,
            prefill_rows,
            prefill_slots,
            decode_rows,
            admitted,
            None,
            false,
        )
    }

    /// Loads the Qwen PLE table with optional Spark RemoteArena serving session (THP `RowCache` +
    /// registered uncached-read scratch pool) OR optional local `ENGRAM_WARM=on` page-cache warm.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_options(
        library: &'a NativeLibrary,
        checkpoint: &Checkpoint,
        cfg: &Qwen4Config,
        layer: usize,
        prefill_rows: usize,
        prefill_slots: usize,
        decode_rows: usize,
        admitted: Option<&cuteafd_loader_io::formats::mapped_preload::MappedPlacement>,
        spark_session: Option<SparkEngramServingSession>,
        engram_warm: bool,
    ) -> Result<Self> {
        ensure!(
            !(spark_session.is_some() && engram_warm),
            "ENGRAM_PLACEMENT=spark cannot be combined with ENGRAM_WARM=on"
        );
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("ple");
        let _operation = cuteafd_ffi::memory_ledger::load_diagnostic::operation("ple-mapping");
        let loader = super::weights::Qwen4Loader { library, checkpoint, fp8_decode: false,
            fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax, stream: std::ptr::null_mut(),
            dense: std::rc::Rc::new(crate::shared::experts::rtx::dense::DenseLoad::mount(library)), arenas: None, half: None };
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
        let mapped = unsafe { cuteafd_loader_io::MappedTable::from_tensors(&checkpoint.snapshot, &tensors)? };
        ensure!(mapped.row_bytes() == row_bytes && mapped.rows() as usize == rows, "mapped PLE table geometry");
        if let Some(admitted) = admitted {
            ensure!(admitted.mapped == 1 && admitted.preloaded == 0
                && admitted.preloaded_bytes == 0 && admitted.table_bytes == mapped.bytes(),
                "mapped PLE extent disagrees with admission");
        }
        let mut engram_scratch_bytes = 0u64;
        let spark_opts = match spark_session {
            Some(session) => {
                let (scratch_lanes, scratch_slot_bytes) = PleHost::spark_scratch_geometry(
                    cfg,
                    prefill_rows as u64,
                    row_bytes as u64,
                    decode_rows,
                    QWEN4_ENGRAM_DECODE_LANES,
                )?;
                let total_scratch = scratch_lanes
                    .checked_mul(scratch_slot_bytes)
                    .ok_or_else(|| anyhow::anyhow!("Qwen PLE Engram scratch size overflow"))?;
                engram_scratch_bytes = total_scratch as u64;
                if cuteafd_ffi::memory_ledger::load_diagnostic::active() {
                    cuteafd_ffi::memory_ledger::load_diagnostic::reserve_untracked_host_envelope(
                        total_scratch,
                        Tag::new(MemoryKind::Transport, "remote-arena/engram-scratch"),
                    )?;
                }
                crate::shared::memory::budget::admit_host_memory(
                    0,
                    &[("remote-arena/engram-scratch", engram_scratch_bytes)],
                    0,
                    0,
                )?;
                let factory = session.into_table_reader_factory(scratch_lanes, scratch_slot_bytes);
                Some(MappedTableSparkOptions {
                    cache_tag: Tag::staging("mapped-table/row-cache"),
                    reader_factory: Box::new(move |token_table| {
                        let tables: [&dyn cuteafd_loader_io::SpotCheckTable; 1] = [token_table];
                        let mut readers = factory(&tables)?;
                        ensure!(
                            readers.len() == 1,
                            "expected 1 Qwen PLE Spark reader, got {}",
                            readers.len()
                        );
                        Ok(readers.pop().expect("validated single reader"))
                    }),
                })
            }
            None => None,
        };
        let mapped = MappedTableDevice::new_with_spark(
            library,
            "ple",
            mapped,
            prefill_rows * cfg.ple_rows(),
            prefill_slots,
            decode_rows * cfg.ple_rows(),
            cfg.ple_rows(),
            spark_opts,
        )?;
        tracing::info!(
            gib = total as f64 / (1u64 << 30) as f64,
            fp8,
            parts = shards.len(),
            spark = mapped.is_spark_backed(),
            engram_warm,
            elapsed_ms = started.elapsed().as_millis() as u64,
            "PLE n-gram table ready"
        );
        cuteafd_bench::context::set_mapped_placement(admitted.cloned().unwrap_or_else(||
            cuteafd_loader_io::formats::mapped_preload::MappedPlacement::resolve(
                cfg.ple_layers.len(), 0, 0, cuteafd_loader_io::formats::mapped_preload::DEFAULT_CAP_BYTES, 0)));
        let mut ple = Self {
            mapped,
            warm: None,
            lock: None,
            device,
            fp8,
            rows,
            row_bytes,
            hasher,
            engram_scratch_bytes,
        };
        if engram_warm {
            ple.start_warm_with_ready(|| cuteafd_bench::context::readiness_s().is_some())?;
        }
        if !ple.is_spark_backed() {
            ple.lock = Some(TableLock::start("ple", Arc::clone(ple.mapped.token_table()), |table| table.table(),
                || cuteafd_bench::context::readiness_s().is_some(), || crate::shared::console::totals::active() > 0,
                crate::shared::memory::budget::unfilled_host_prefix_bytes)?);
        }
        Ok(ple)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn engram_warm_starts_table_warm_on_ple_table_and_stops_cleanly_on_drop() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let layer_types: Vec<&str> = (0..40)
            .map(|l| if l % 4 == 3 { "full_attention" } else { "linear_attention" })
            .collect();
        let cfg_json = serde_json::json!({
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "text_config": {
                "model_type": "qwen4_moe_text",
                "vocab_size": 248320,
                "hidden_size": 2048,
                "num_hidden_layers": 40,
                "layer_types": layer_types,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512,
                "rms_norm_eps": 1e-6,
                "hc_count": 4,
                "hc_lowrank": 256,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": {
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                    "rope_type": "default"
                },
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_conv_kernel_dim": 4,
                "ple_layer_ids": [2],
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "ple_embed_dim": 2048,
                "ple_conv_kernel_size": 4,
                "ngram_vocab_size_base": 100,
                "seed": 1234,
                "eos_token_id": 248044,
                "output_gate_type": "sigmoid",
                "mtp_num_hidden_layers": 1
            }
        });
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec_pretty(&cfg_json)?)?;
        let hasher = NgramHasher::from_config(248_320, 100, 3, 8, 0, 1234, 248_044);
        let stored_rows = usize::try_from(hasher.rows())? + 8;
        let row_bytes = 128usize;
        let table = vec![0x5Au8; stored_rows * row_bytes];
        let prefix = "model.language_model.layers.1.ple.ple_embedding.";
        let m_bytes: Vec<u8> = hasher.multipliers.iter().flat_map(|v| v.to_le_bytes()).collect();
        let s_bytes: Vec<u8> = hasher.sizes.iter().flat_map(|v| v.to_le_bytes()).collect();
        let o_bytes: Vec<u8> = hasher.offsets.iter().flat_map(|v| v.to_le_bytes()).collect();
        let tensors: [(&str, &str, &[usize], &[u8]); 4] = [
            (&format!("{prefix}layer_multipliers"), "I64", &[3], &m_bytes),
            (&format!("{prefix}ngram_heads_vocab_sizes"), "I64", &[16], &s_bytes),
            (&format!("{prefix}ngram_heads_offsets"), "I64", &[16], &o_bytes),
            (&format!("{prefix}ngram_embedding.shard_0.weight"), "F8_E4M3", &[stored_rows, 128], &table),
        ];
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, data) in &tensors {
            let end = offset + data.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        let hbytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut f = std::fs::File::create(dir.path().join("model.safetensors"))?;
        f.write_all(&(hbytes.len() as u64).to_le_bytes())?;
        f.write_all(&hbytes)?;
        for &(_, _, _, data) in &tensors {
            f.write_all(data)?;
        }
        f.flush()?;

        let ckpt = Checkpoint::open(dir.path())?;
        let cfg = Qwen4Config::from_config(&ckpt.config)?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;

        // 1. `engram_warm = true` starts `TableWarm` on `PleTable` and stops cleanly on drop.
        let mut ple = PleTable::load_with_options(&library, &ckpt, &cfg, 1, 64, 1, 64, None, None, true)?;
        assert!(ple.has_warm());
        assert!(!ple.is_spark_backed());
        assert_eq!(ple.engram_scratch_bytes(), 0);
        assert!(ple.start_warm_with_ready(|| true).is_err(), "duplicate start_warm must fail closed");
        drop(ple);

        // 2. Explicit readiness gate triggers warm pass cleanly and stops on drop.
        let ready = Arc::new(AtomicBool::new(false));
        let mut ple2 = PleTable::load(&library, &ckpt, &cfg, 1, 64, 1, 64, None)?;
        assert!(!ple2.has_warm());
        assert!(ple2.lock.is_some(), "a coordinator-served table is locked without an option");
        let flag = Arc::clone(&ready);
        ple2.start_warm_with_ready(move || flag.load(Ordering::Relaxed))?;
        assert!(ple2.has_warm());
        ready.store(true, Ordering::Relaxed);
        drop(ple2);
        Ok(())
    }
}

#[cfg(test)]
impl<'a> PleTable<'a> {
    /// A 16-row FP8 table of zeros at `path`, one row per head.
    pub(super) fn stand_in(library: &'a NativeLibrary, path: std::path::PathBuf, cfg: &Qwen4Config, prefill_rows: usize, prefill_slots: usize,
        decode_rows: usize) -> Result<Self> {
        let (heads, row_bytes) = (cfg.ple_rows(), cfg.ple_dim / cfg.ple_rows());
        std::fs::write(&path, vec![0; heads * row_bytes])?;
        let part = cuteafd_loader_io::formats::mapped_table::TablePart { path, offset: 0, rows: heads as u64 };
        // SAFETY: the test keeps the file unchanged while the table is mapped.
        let table = unsafe { cuteafd_loader_io::MappedTable::open(&[part], cuteafd_loader_io::formats::mapped_table::RowFormat::of(DType::F8E4M3, row_bytes)?)? };
        Ok(Self { mapped: MappedTableDevice::new(library, "ple", table, prefill_rows * heads, prefill_slots, decode_rows * heads, heads)?,
            warm: None, lock: None, device: library.cuda_get_device()?, fp8: true, rows: heads, row_bytes,
            hasher: NgramHasher { multipliers: vec![1; cfg.ngram_size], sizes: vec![1; heads], offsets: (0..heads as i64).collect(),
                heads_per_ngram: cfg.heads_per_ngram, eos: cfg.eos }, engram_scratch_bytes: 0 })
    }
}
